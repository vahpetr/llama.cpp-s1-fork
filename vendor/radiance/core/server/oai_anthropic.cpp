#include "oai_priv.h"
#include "http.h"
#include "json_partial.h"
#include "rad_internal.h"
#include "util/json.h"

#include <algorithm>
#include <cstring>
#include <string>

namespace rad {
namespace server {

/* ================================================================== Anthropic's Messages API */

namespace {

/* Claude Code's system prompt opens with
 * `x-anthropic-billing-header: cc_version=...; cc_entrypoint=cli; cch=a5145;` where cch changes
 * per request, so the prompt's first tokens differ every turn and defeat the prefix cache. It is
 * a billing stamp meaningless to the model, held constant as in llama-server. */
void hold_billing_stamp(std::string& s) {
    static const char kHead[] = "x-anthropic-billing-header:";
    if (!s.starts_with(kHead)) return;
    const size_t at = s.find("cch=", sizeof kHead - 1);
    if (at == std::string::npos) return;
    const size_t end = s.find(';', at + 4);
    if (end == std::string::npos) return;
    for (size_t i = at + 4; i < end; ++i) s[i] = 'f';
}

/* An image block's source as a chat content part. A URL source stays a URL, which the chat path
 * refuses like every remote fetch (decode_media_url). `at` names the block in a refusal. */
int anthropic_image(const json& block, const std::string& at, json* out, ApiError* err) {
    auto sit = block.find("source");
    if (sit == block.end() || !sit->is_object()) {
        *err = err_bad(at + ".source", "expected an object");
        return RAD_E_INVAL;
    }
    const json& src = *sit;
    std::string type, url;
    if (!member_str(src, "type", (at + ".source.type").c_str(), &type, err)) return RAD_E_INVAL;
    if (type == "base64") {
        std::string media = "image/jpeg", data;
        if (!member_str(src, "media_type", (at + ".source.media_type").c_str(), &media, err) ||
            !member_str(src, "data", (at + ".source.data").c_str(), &data, err))
            return RAD_E_INVAL;
        url = "data:" + media + ";base64," + data;
    } else if (!member_str(src, "url", (at + ".source.url").c_str(), &url, err)) {
        return RAD_E_INVAL;
    }
    *out = json{ { "type", "image_url" }, { "image_url", { { "url", url } } } };
    return RAD_OK;
}

/* A document block as chat parts appended to `parts`: a base64 or text source becomes the chat
 * path's file part (documents.h), titled by `title`, after its `context` as text; a content
 * source's own text and image blocks go in as they are. URL and Files-API sources would need a
 * fetch, and citations a reply format this server does not write, so both are refused. */
int anthropic_document(const json& block, const std::string& at, json* parts, ApiError* err) {
    auto cit = block.find("citations");
    if (cit != block.end() && !cit->is_null()) {
        if (!cit->is_object()) {
            *err = err_bad(at + ".citations", "expected an object");
            return RAD_E_INVAL;
        }
        bool cit_on = false;
        if (!get_bool(*cit, "enabled", &cit_on, err)) return RAD_E_INVAL;
        if (cit_on) {
            *err = err_unsupported(at + ".citations", "citations are not served");
            return RAD_E_UNSUPPORTED;
        }
    }
    auto sit = block.find("source");
    if (sit == block.end() || !sit->is_object()) {
        *err = err_bad(at + ".source", "expected an object");
        return RAD_E_INVAL;
    }
    const json& src = *sit;
    std::string type;
    if (!member_str(src, "type", (at + ".source.type").c_str(), &type, err)) return RAD_E_INVAL;
    if (block.contains("context") && block.at("context").is_string())
        parts->push_back(json{ { "type", "text" }, { "text", block.at("context") } });
    json file = json::object();
    if (block.contains("title") && block.at("title").is_string()) file["filename"] = block.at("title");
    if (type == "base64") {
        std::string media = "application/pdf", data;
        if (!member_str(src, "media_type", (at + ".source.media_type").c_str(), &media, err) ||
            !member_str(src, "data", (at + ".source.data").c_str(), &data, err))
            return RAD_E_INVAL;
        file["file_data"] = "data:" + media + ";base64," + data;
    } else if (type == "text") {
        std::string data;
        if (!member_str(src, "data", (at + ".source.data").c_str(), &data, err)) return RAD_E_INVAL;
        file["text"] = data;
    } else if (type == "content") {
        const json c = src.contains("content") ? src.at("content") : json();
        if (c.is_string()) {
            parts->push_back(json{ { "type", "text" }, { "text", c } });
            return RAD_OK;
        }
        if (!c.is_array()) {
            *err = err_bad(at + ".source.content", "expected a string or content blocks");
            return RAD_E_INVAL;
        }
        for (const json& b : c) {
            std::string bt;
            if (!b.is_object() || !member_str(b, "type", (at + ".source.content[].type").c_str(), &bt, err))
                return RAD_E_INVAL;
            if (bt == "text") {
                std::string t;
                if (!member_str(b, "text", (at + ".source.content[].text").c_str(), &t, err))
                    return RAD_E_INVAL;
                parts->push_back(json{ { "type", "text" }, { "text", t } });
            } else if (bt == "image") {
                json part;
                RAD_TRY(anthropic_image(b, at + ".source.content[]", &part, err));
                parts->push_back(std::move(part));
            } else {
                *err = err_unsupported(at + ".source.content[].type",
                                       "a block of type \"" + bt + "\" is not served");
                return RAD_E_UNSUPPORTED;
            }
        }
        return RAD_OK;
    } else {
        *err = err_unsupported(at + ".source.type", "a document source of type \"" + type +
                                                        "\" is not served; send the file as base64");
        return RAD_E_UNSUPPORTED;
    }
    parts->push_back(json{ { "type", "file" }, { "file", std::move(file) } });
    return RAD_OK;
}

/* The top-level fields of a Messages request. Anthropic's API refuses a field it does not
 * define, and its clients send beta fields that change what the request means (a `thread`
 * continuation sends only the tail of the conversation), so a field outside these lists is
 * refused by name rather than ignored. The refusal says "Extra inputs are not permitted", as
 * Anthropic's does; Claude Code matches those words to retry without a beta field it can
 * drop.
 *
 * The last row is not Anthropic's: the chat path's history penalties and min-p, under the chat
 * path's names, ranges and meaning, for clients that speak only this format to a model whose
 * card asks for them (Qwen's presence_penalty), and the chat path's scheduling `priority`, so a
 * client on this format can rank its requests as one on the chat path does. */
const char* kAnthropicFields[] = {
    "model", "messages", "system", "max_tokens", "temperature", "top_p", "top_k", "stream",
    "stop_sequences", "tools", "tool_choice", "thinking", "metadata", "output_config",
    "output_format", "context_management", "thread",
    "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "repeat_last_n",
    "priority",
};

/* Accepted and not acted on: none of them can change the answer here. Capacity and placement
 * (`service_tier`, `inference_geo`, `speed`), prompt-cache control (`cache_control`,
 * `diagnostics`; the prefix cache is the server's own), and the inputs of Anthropic's
 * classifiers and refusal fallbacks (`safeguards`, `fallbacks`, `context_hint`), which do not
 * run here. */
const char* kAnthropicInert[] = {
    "service_tier", "inference_geo", "speed", "cache_control", "diagnostics",
    "safeguards", "fallbacks", "context_hint",
};

struct AnthropicRefusal {
    const char* key;
    const char* why;
};
/* Known, not served, and able to change the answer. */
const AnthropicRefusal kAnthropicRefused[] = {
    { "mcp_servers", "remote MCP servers are not connected from here; send their tools in "
                     "`tools` and their results back as tool_result blocks" },
    { "container", "code execution containers are not served" },
};

int vet_anthropic_fields(const json& b, ApiError* err) {
    for (auto it = b.begin(); it != b.end(); ++it) {
        const std::string& k = it.key();
        if (in_list(kAnthropicFields, k) || in_list(kAnthropicInert, k)) continue;
        for (const AnthropicRefusal& r : kAnthropicRefused) {
            if (k != r.key) continue;
            *err = err_unsupported(k, r.why);
            return RAD_E_UNSUPPORTED;
        }
        *err = err_unsupported(k, "Extra inputs are not permitted: this server does not serve "
                                  "the field, and one it does not know could change the answer");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

/* Anthropic's effort levels. */
bool anthropic_effort(const json& v) {
    if (!v.is_string()) return false;
    const std::string& s = v.get_ref<const std::string&>();
    return s == "low" || s == "medium" || s == "high" || s == "xhigh" || s == "max";
}

/* `output_config` (or the deprecated top-level `output_format`, the same schema): `effort`
 * becomes the chat request's `reasoning_effort`, which the chat template takes as its own level
 * names (a level it does not take is refused there, and --reasoning-effort-map renames them);
 * `format` becomes `response_format`. `task_budget` is a pacing hint the model is shown on
 * Anthropic's side; nothing here shows it, so it is accepted and not acted on. */
int anthropic_output_config(const json& b, json* o, ApiError* err) {
    auto put_format = [o, err](const json& f, const std::string& at) {
        std::string type;
        if (!f.is_object() || !member_str(f, "type", (at + ".type").c_str(), &type, err)) {
            if (!f.is_object()) *err = err_bad(at, "expected an object");
            return false;
        }
        auto s = f.find("schema");
        if (type != "json_schema" || s == f.end() || !s->is_object()) {
            *err = err_bad(at, "expected {\"type\":\"json_schema\",\"schema\":{...}}");
            return false;
        }
        (*o)["response_format"] = json{ { "type", "json_schema" },
                                        { "json_schema", { { "name", "output" },
                                                           { "schema", *s } } } };
        return true;
    };
    auto of = b.find("output_format");
    const bool legacy = of != b.end() && !of->is_null();
    auto oc = b.find("output_config");
    if (oc == b.end() || oc->is_null()) {
        if (legacy && !put_format(*of, "output_format")) return RAD_E_INVAL;
        return RAD_OK;
    }
    if (!oc->is_object()) { *err = err_bad("output_config", "expected an object"); return RAD_E_INVAL; }
    for (auto it = oc->begin(); it != oc->end(); ++it) {
        const std::string& k = it.key();
        const json& v = it.value();
        if (k == "effort") {
            if (!anthropic_effort(v)) {
                *err = err_bad("output_config.effort",
                               "must be \"low\", \"medium\", \"high\", \"xhigh\" or \"max\"");
                return RAD_E_INVAL;
            }
            (*o)["reasoning_effort"] = v;
        } else if (k == "format") {
            if (legacy) {
                *err = err_bad("output_format", "cannot be combined with output_config.format");
                return RAD_E_INVAL;
            }
            if (!put_format(v, "output_config.format")) return RAD_E_INVAL;
        } else if (k == "task_budget") {
            if (!v.is_object()) {
                *err = err_bad("output_config.task_budget", "expected an object");
                return RAD_E_INVAL;
            }
        } else {
            *err = err_unsupported("output_config." + k, "Extra inputs are not permitted");
            return RAD_E_UNSUPPORTED;
        }
    }
    if (legacy && !o->contains("response_format") && !put_format(*of, "output_format"))
        return RAD_E_INVAL;
    return RAD_OK;
}

/* `context_management` asks for edits of the conversation's history (clearing old tool uses or
 * thinking) before the model reads it. The conversation is served as sent, so the request is
 * taken and its answer reports that no edit was applied (`applied_edits: []`), which is
 * Anthropic's own report for a request no edit triggered on. */
int anthropic_context_management(const json& b, bool* sent, ApiError* err) {
    auto cm = b.find("context_management");
    if (cm == b.end() || cm->is_null()) return RAD_OK;
    if (!cm->is_object()) {
        *err = err_bad("context_management", "expected an object");
        return RAD_E_INVAL;
    }
    auto ed = cm->find("edits");
    if (ed != cm->end() && !ed->is_null()) {
        if (!ed->is_array()) {
            *err = err_bad("context_management.edits", "expected an array");
            return RAD_E_INVAL;
        }
        for (const json& e : *ed)
            if (!e.is_object() || !e.contains("type") || !e.at("type").is_string()) {
                *err = err_bad("context_management.edits[]", "expected an object with a `type`");
                return RAD_E_INVAL;
            }
    }
    if (sent) *sent = true;
    return RAD_OK;
}

/* `thread` asks Anthropic to keep the conversation server-side. `create` sends the whole
 * conversation and is served as any request; `continue` sends only what follows a stored
 * message, and nothing is stored here. */
int anthropic_thread(const json& b, ApiError* err) {
    auto th = b.find("thread");
    if (th == b.end() || th->is_null()) return RAD_OK;
    std::string type;
    if (!th->is_object() || !member_str(*th, "type", "thread.type", &type, err)) {
        if (!th->is_object()) *err = err_bad("thread", "expected an object");
        return RAD_E_INVAL;
    }
    if (type == "create") return RAD_OK;
    if (type == "continue") {
        *err = err_unsupported("thread", "conversations are not stored here, so a thread cannot "
                               "be continued; send the whole conversation in `messages`");
        return RAD_E_UNSUPPORTED;
    }
    *err = err_bad("thread.type", "must be \"create\" or \"continue\", got \"" + type + "\"");
    return RAD_E_INVAL;
}

/* A system message's text: a string or text blocks, joined with newlines. An effort-only
 * message (no text beside an `output_config`) yields "" and sets `*effort`. */
int system_message(const json& m, std::string* out, json* effort, ApiError* err) {
    for (auto it = m.begin(); it != m.end(); ++it)
        if (it.key() != "role" && it.key() != "content" && it.key() != "clear_at" &&
            it.key() != "output_config") {
            *err = err_unsupported("messages[]." + it.key(), "Extra inputs are not permitted "
                                   "on a system message");
            return RAD_E_UNSUPPORTED;
        }
    auto oc = m.find("output_config");
    if (oc != m.end() && !oc->is_null()) {
        if (!oc->is_object() || oc->size() != 1 || !oc->contains("effort") ||
            !anthropic_effort(oc->at("effort"))) {
            *err = err_bad("messages[].output_config",
                           "expected {\"effort\": \"low\"|\"medium\"|\"high\"|\"xhigh\"|\"max\"}");
            return RAD_E_INVAL;
        }
        *effort = oc->at("effort");
    }
    auto c = m.find("content");
    std::string t;
    if (c == m.end() || c->is_null()) {
    } else if (c->is_string()) {
        t = c->get<std::string>();
    } else if (c->is_array()) {
        for (const json& blk : *c) {
            const std::string type = str_or(blk, "type");
            if (type != "text") {
                *err = err_unsupported("messages[].content[].type", "a system message carries "
                                       "text blocks only, not \"" + type + "\"");
                return RAD_E_UNSUPPORTED;
            }
            std::string bt;
            if (!member_str(blk, "text", "messages[].content[].text", &bt, err)) return RAD_E_INVAL;
            if (!t.empty()) t += "\n";
            t += bt;
        }
    } else {
        *err = err_bad("messages[].content", "expected a string or text blocks");
        return RAD_E_INVAL;
    }
    if (t.empty() && effort->is_null()) {
        *err = err_bad("messages[].content", "must not be empty");
        return RAD_E_INVAL;
    }
    *out = std::move(t);
    return RAD_OK;
}

bool user_after(const json& msgs, size_t at) {
    for (size_t j = at + 1; j < msgs.size(); ++j)
        if (msgs[j].is_object() && str_or(msgs[j], "role") == "user") return true;
    return false;
}

/* A system message as the conversation reads it: its text, "" when there is none to render,
 * and the effort it sets. `clear_at: "next_user_message"` renders the text until a later user
 * message (a tool_result-only one included) exists, then never again. An effort applies from
 * the next user message on, so one after the last user message does not apply to this reply. */
int system_turn(const json& msgs, size_t at, std::string* text, json* effort, ApiError* err) {
    json e;
    RAD_TRY(system_message(msgs[at], text, &e, err));
    std::string when = "never";
    if (!member_str(msgs[at], "clear_at", "messages[].clear_at", &when, err)) return RAD_E_INVAL;
    if (when != "never" && when != "next_user_message") {
        *err = err_bad("messages[].clear_at",
                       "must be \"never\" or \"next_user_message\", got \"" + when + "\"");
        return RAD_E_INVAL;
    }
    const bool later = user_after(msgs, at);
    if (when == "next_user_message" && later) text->clear();
    if (!e.is_null() && later) *effort = std::move(e);
    return RAD_OK;
}

/* Marks, while the conversation is lowered, a user message that holds a system message's text. */
const char kLowered[] = "rad_lowered_system";

/* Each run of system texts lowered from later system messages joins a neighbouring user message
 * as text blocks, in order: the user message right after the run, else the one right before
 * it, else one user message of their own. A user message of its own beside another would be
 * two user turns in a row, which templates that enforce alternation refuse. A newline sits
 * between a folded text and the user's own, since some templates join text blocks with
 * nothing. */
json fold_lowered_system(json msgs) {
    json out = json::array();
    auto blocks = [](json& m) {
        if (m["content"].is_string())
            m["content"] = json::array({ json{ { "type", "text" }, { "text", m["content"] } } });
    };
    auto text = [](std::string t) { return json{ { "type", "text" }, { "text", std::move(t) } }; };
    for (size_t k = 0; k < msgs.size();) {
        if (!msgs[k].contains(kLowered)) {
            out.push_back(std::move(msgs[k++]));
            continue;
        }
        std::vector<std::string> run;
        for (; k < msgs.size() && msgs[k].contains(kLowered); ++k)
            run.push_back(msgs[k]["content"].get<std::string>());
        if (k < msgs.size() && str_or(msgs[k], "role") == "user") {
            json& next = msgs[k];
            blocks(next);
            json parts = json::array();
            for (std::string& t : run) parts.push_back(text(std::move(t) + "\n"));
            for (json& p : next["content"]) parts.push_back(std::move(p));
            next["content"] = std::move(parts);
        } else if (!out.empty() && str_or(out.back(), "role") == "user") {
            blocks(out.back());
            for (std::string& t : run) out.back()["content"].push_back(text("\n" + t));
        } else {
            std::string joined;
            for (const std::string& t : run) joined += (joined.empty() ? "" : "\n") + t;
            out.push_back(json{ { "role", "user" }, { "content", joined } });
        }
    }
    return out;
}

}  /* namespace */

int anthropic_to_chat_json(const json& b, const OaiLimits& lim, json* chat,
                           std::string* label, ApiError* err, bool* context_management) {
    (void)lim;
    RAD_TRY(vet_anthropic_fields(b, err));
    RAD_TRY(anthropic_thread(b, err));
    RAD_TRY(anthropic_context_management(b, context_management, err));
    json o = json::object();
    json msgs = json::array();

    /* The system prompt: the `system` field (a string or text blocks) and the system messages
     * at the head of the conversation, as one system message. The templates read a system
     * message only where it leads, so the text of a later one joins a user message at its
     * position (fold_lowered_system). */
    std::string sys_text;
    bool has_system = false;
    auto sys = b.find("system");
    if (sys != b.end() && !sys->is_null()) {
        has_system = true;
        if (sys->is_string()) {
            sys_text = sys->get<std::string>();
            hold_billing_stamp(sys_text);
        } else if (sys->is_array()) {
            for (const json& blk : *sys) {
                if (str_or(blk, "type") != "text") {
                    *err = err_bad("system", "expected a string or text blocks");
                    return RAD_E_INVAL;
                }
                std::string t;
                if (!member_str(blk, "text", "system[].text", &t, err)) return RAD_E_INVAL;
                hold_billing_stamp(t);
                if (!sys_text.empty()) sys_text += "\n";
                sys_text += t;
            }
        } else {
            *err = err_bad("system", "expected a string or text blocks");
            return RAD_E_INVAL;
        }
    }

    auto mit = b.find("messages");
    if (mit == b.end() || !mit->is_array()) {
        *err = err_bad("messages", "is required, as an array");
        return RAD_E_INVAL;
    }
    /* The effort a system message sets, which overrides the top-level one. */
    json effort;
    size_t i = 0;
    for (; i < mit->size(); ++i) {
        const json& m = (*mit)[i];
        if (!m.is_object() || str_or(m, "role") != "system") break;
        std::string t;
        RAD_TRY(system_turn(*mit, i, &t, &effort, err));
        if (t.empty()) continue;
        hold_billing_stamp(t);
        if (!sys_text.empty()) sys_text += "\n\n";
        sys_text += t;
        has_system = true;
    }
    if (has_system) msgs.push_back(json{ { "role", "system" }, { "content", sys_text } });

    for (; i < mit->size(); ++i) {
        const json& m = (*mit)[i];
        if (!m.is_object()) { *err = err_bad("messages[]", "expected an object"); return RAD_E_INVAL; }
        std::string role;
        if (!member_str(m, "role", "messages[].role", &role, err)) return RAD_E_INVAL;
        if (role == "system") {
            std::string t;
            RAD_TRY(system_turn(*mit, i, &t, &effort, err));
            if (!t.empty())
                msgs.push_back(json{ { "role", "user" }, { "content", t }, { kLowered, true } });
            continue;
        }
        if (role != "user" && role != "assistant") {
            *err = err_bad("messages[].role",
                           "must be \"user\", \"assistant\" or \"system\", got \"" + role + "\"");
            return RAD_E_INVAL;
        }
        const json content = m.contains("content") ? m.at("content") : json();
        if (content.is_string()) {
            msgs.push_back(json{ { "role", role }, { "content", content } });
            continue;
        }
        if (!content.is_array()) {
            *err = err_bad("messages[].content", "expected a string or content blocks");
            return RAD_E_INVAL;
        }
        /* Tool results go first. Anthropic puts them in the user turn after the calls, beside the
         * user's next words; the chat format wants each as a tool message right after the calling
         * assistant turn, with the user's words after them. */
        json parts = json::array(), calls = json::array(), results = json::array();
        std::string reasoning;
        for (const json& blk : content) {
            if (!blk.is_object()) {
                *err = err_bad("messages[].content[]", "expected an object");
                return RAD_E_INVAL;
            }
            std::string type;
            if (!member_str(blk, "type", "messages[].content[].type", &type, err)) return RAD_E_INVAL;
            if (type == "text") {
                std::string t;
                if (!member_str(blk, "text", "messages[].content[].text", &t, err)) return RAD_E_INVAL;
                parts.push_back(json{ { "type", "text" }, { "text", t } });
            } else if (type == "image") {
                json part;
                RAD_TRY(anthropic_image(blk, "messages[].content[]", &part, err));
                parts.push_back(std::move(part));
            } else if (type == "document") {
                RAD_TRY(anthropic_document(blk, "messages[].content[]", &parts, err));
            } else if (type == "thinking") {
                std::string t;
                if (!member_str(blk, "thinking", "messages[].content[].thinking", &t, err))
                    return RAD_E_INVAL;
                reasoning += t;
            } else if (type == "redacted_thinking") {
                /* Encrypted for Anthropic's own models; nothing here can read it. */
            } else if (type == "tool_use") {
                std::string id, name;
                if (!member_str(blk, "id", "messages[].content[].id", &id, err) ||
                    !member_str(blk, "name", "messages[].content[].name", &name, err))
                    return RAD_E_INVAL;
                const json input = blk.value("input", json::object());
                if (!input.is_object()) {
                    *err = err_bad("messages[].content[].input", "expected an object");
                    return RAD_E_INVAL;
                }
                calls.push_back(json{ { "id", id },
                                      { "type", "function" },
                                      { "function", { { "name", name },
                                                      { "arguments", input.dump() } } } });
            } else if (type == "tool_result") {
                std::string use_id;
                if (!member_str(blk, "tool_use_id", "messages[].content[].tool_use_id", &use_id, err))
                    return RAD_E_INVAL;
                json rc = blk.contains("content") ? blk.at("content") : json("");
                json tc;
                if (rc.is_string()) {
                    tc = rc;
                } else if (rc.is_array()) {
                    json rp = json::array();
                    bool media = false;
                    std::string flat;
                    for (const json& c : rc) {
                        if (!c.is_object()) {
                            *err = err_bad("messages[].content[].content[]", "expected an object");
                            return RAD_E_INVAL;
                        }
                        std::string ct;
                        if (!member_str(c, "type", "messages[].content[].content[].type", &ct, err))
                            return RAD_E_INVAL;
                        if (ct == "text") {
                            std::string t;
                            if (!member_str(c, "text", "messages[].content[].content[].text", &t, err))
                                return RAD_E_INVAL;
                            flat += t;
                            rp.push_back(json{ { "type", "text" }, { "text", t } });
                        } else if (ct == "image") {
                            json part;
                            RAD_TRY(anthropic_image(c, "messages[].content[].content[]", &part, err));
                            media = true;
                            rp.push_back(std::move(part));
                        } else {
                            *err = err_unsupported("messages[].content[].content", "a tool result "
                                                   "block of type \"" + ct + "\" is not served");
                            return RAD_E_UNSUPPORTED;
                        }
                    }
                    tc = media ? rp : json(flat);
                } else {
                    tc = "";
                }
                results.push_back(json{ { "role", "tool" },
                                        { "tool_call_id", use_id },
                                        { "content", tc } });
            } else {
                /* Unservable blocks that would change the answer (server tool results) are
                 * refused by name, not dropped. */
                *err = err_unsupported("messages[].content[].type",
                                       "a content block of type \"" + type + "\" is not served");
                return RAD_E_UNSUPPORTED;
            }
        }
        for (json& t : results) msgs.push_back(std::move(t));
        if (parts.empty() && calls.empty() && reasoning.empty()) continue;
        json nm = { { "role", role } };
        if (role == "assistant") {
            /* An assistant turn's text is one string, as every template renders it. */
            std::string text;
            for (const json& p : parts)
                if (p.at("type") == "text") text += p.at("text").get<std::string>();
            nm["content"] = text;
        } else {
            nm["content"] = parts.empty() ? json("") : parts;
        }
        if (!calls.empty()) nm["tool_calls"] = calls;
        if (!reasoning.empty()) nm["reasoning_content"] = reasoning;
        msgs.push_back(std::move(nm));
    }
    o["messages"] = fold_lowered_system(std::move(msgs));

    /* Client tools become functions. Server tools (Anthropic's web search, code execution,
     * named by `type`) run on Anthropic's side and are refused. */
    auto tit = b.find("tools");
    if (tit != b.end() && !tit->is_null() && !tit->is_array()) {
        *err = err_bad("tools", "expected an array");
        return RAD_E_INVAL;
    }
    if (tit != b.end() && tit->is_array() && !tit->empty()) {
        json tools = json::array();
        for (const json& t : *tit) {
            std::string type = "custom", name;
            if (t.is_object() && (!member_str(t, "type", "tools[].type", &type, err) ||
                                  !member_str(t, "name", "tools[].name", &name, err)))
                return RAD_E_INVAL;
            if (!t.is_object() || (type != "custom" && !t.contains("input_schema"))) {
                *err = err_unsupported("tools", "the server tool \"" + type + "\" runs on "
                                       "Anthropic's side and is not served; send client tools");
                return RAD_E_UNSUPPORTED;
            }
            json fn = { { "name", name },
                        { "parameters", t.contains("input_schema") ? t.at("input_schema") : json::object() } };
            if (t.contains("description")) fn["description"] = t.at("description");
            tools.push_back(json{ { "type", "function" }, { "function", fn } });
        }
        o["tools"] = std::move(tools);
    }
    auto tc = b.find("tool_choice");
    if (tc != b.end() && tc->is_string()) {
        /* The string form: "auto" and "none" as the chat path takes them, "any" as its
         * "required". Naming a tool takes the object form. */
        const std::string v = tc->get<std::string>();
        if (v == "auto" || v == "none") o["tool_choice"] = v;
        else if (v == "any") o["tool_choice"] = "required";
        else {
            *err = err_bad("tool_choice", "must be \"auto\", \"any\", \"none\" or an object, got "
                                           "\"" + v + "\"");
            return RAD_E_INVAL;
        }
    } else if (tc != b.end() && !tc->is_null() && !tc->is_object()) {
        *err = err_bad("tool_choice", "expected a string or an object");
        return RAD_E_INVAL;
    } else if (tc != b.end() && tc->is_object()) {
        std::string type = "auto", name;
        if (!member_str(*tc, "type", "tool_choice.type", &type, err) ||
            !member_str(*tc, "name", "tool_choice.name", &name, err))
            return RAD_E_INVAL;
        if (type == "auto" || type == "none") o["tool_choice"] = type;
        else if (type == "any") o["tool_choice"] = "required";
        else if (type == "tool") {
            if (name.empty()) {
                *err = err_bad("tool_choice.name", "is required when tool_choice.type is \"tool\"");
                return RAD_E_INVAL;
            }
            o["tool_choice"] = json{ { "type", "function" }, { "function", { { "name", name } } } };
        } else {
            *err = err_bad("tool_choice.type", "must be auto, any, tool or none");
            return RAD_E_INVAL;
        }
        bool one = false;
        if (!get_bool(*tc, "disable_parallel_tool_use", &one, err)) return RAD_E_INVAL;
        if (one) o["parallel_tool_calls"] = false;
    }

    /* `model` included, since the reply names it back as Anthropic's does. The penalties,
     * min-p and priority are the chat path's own fields, checked there. */
    for (const char* k : { "model", "max_tokens", "temperature", "top_p", "top_k", "stream",
                           "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty",
                           "repeat_last_n", "priority" })
        if (b.contains(k)) o[k] = b.at(k);
    if (b.contains("stop_sequences")) o["stop"] = b.at("stop_sequences");

    /* Extended thinking: on with a budget, off, or on with the template's own judgement;
     * `between_tools` is how the newest models turn it off. `display` and `block_binding` are
     * about how Anthropic returns and checks its signed thinking blocks; a local model's
     * reasoning comes back whole and unsigned, so they change nothing here. */
    auto th = b.find("thinking");
    if (th != b.end() && !th->is_null()) {
        if (!th->is_object()) { *err = err_bad("thinking", "expected an object"); return RAD_E_INVAL; }
        for (auto it = th->begin(); it != th->end(); ++it)
            if (it.key() != "type" && it.key() != "budget_tokens" && it.key() != "display" &&
                it.key() != "block_binding") {
                *err = err_unsupported("thinking." + it.key(), "Extra inputs are not permitted");
                return RAD_E_UNSUPPORTED;
            }
        std::string type;
        if (!member_str(*th, "type", "thinking.type", &type, err)) return RAD_E_INVAL;
        if (type == "disabled" || type == "between_tools") {
            o["enable_thinking"] = false;
        } else if (type == "enabled" || type == "adaptive") {
            o["enable_thinking"] = true;
            if (th->contains("budget_tokens")) o["thinking_token_budget"] = th->at("budget_tokens");
        } else {
            *err = err_bad("thinking.type", "must be \"enabled\", \"adaptive\", \"disabled\" or "
                                            "\"between_tools\", got \"" + type + "\"");
            return RAD_E_INVAL;
        }
    }

    RAD_TRY(anthropic_output_config(b, &o, err));
    if (!effort.is_null()) o["reasoning_effort"] = effort;

    /* metadata.user_id labels the conversation (Claude Code puts its session there). */
    auto md = b.find("metadata");
    if (md != b.end() && !md->is_null()) {
        if (!md->is_object()) { *err = err_bad("metadata", "expected an object"); return RAD_E_INVAL; }
        std::string uid;
        if (!member_str(*md, "user_id", "metadata.user_id", &uid, err)) return RAD_E_INVAL;
        if (label && !uid.empty()) *label = session_label_of(uid);
    }

    *chat = std::move(o);
    return RAD_OK;
}

int anthropic_to_chat(const std::string& body, const OaiLimits& lim, std::string* chat,
                      std::string* label, ApiError* err, bool* context_management) {
    json b, o;
    RAD_TRY(parse_request_object(body, lim, &b, err));
    RAD_TRY(anthropic_to_chat_json(b, lim, &o, label, err, context_management));
    *chat = o.dump();
    return RAD_OK;
}

const char* anthropic_stop_reason(const OaiRequest& r, Finish f, const std::string& stop_word) {
    switch (f) {
        case Finish::ToolCalls: return "tool_use";
        case Finish::Length:    return "max_tokens";
        case Finish::StopString: {
            /* A client stop sequence is stop_sequence; the format's end-of-turn marker is
             * end_turn. */
            const auto end = r.stop.begin() + (long)std::min(r.n_client_stops, r.stop.size());
            if (!stop_word.empty() && std::find(r.stop.begin(), end, stop_word) != end)
                return "stop_sequence";
            return "end_turn";
        }
        default: return "end_turn";
    }
}

static json anthropic_usage(const UsageOut& u) {
    return json{ { "input_tokens", u.prompt - u.cached },
                 { "output_tokens", u.completion },
                 { "cache_read_input_tokens", u.cached },
                 { "cache_creation_input_tokens", 0 } };
}

std::string anthropic_message_body(const OaiRequest& r, const ChoiceOut& c, const UsageOut& u) {
    json blocks = json::array();
    if (!c.msg.reasoning.empty())
        blocks.push_back(json{ { "type", "thinking" }, { "thinking", c.msg.reasoning },
                               { "signature", "" } });
    std::string text = c.msg.content;
    if (!r.continued.empty() && text.starts_with(r.continued)) text.erase(0, r.continued.size());
    if (!text.empty()) blocks.push_back(json{ { "type", "text" }, { "text", text } });
    for (const ToolCall& tc : c.msg.tool_calls) {
        /* The same bound the streaming path applies: `arguments` is model output, and
         * json_complete's depth-capped scan must run before the DOM's teardown, which does
         * not bound depth on its own. Too deep or incomplete reads as
         * an empty input, as a discarded parse did. */
        json in = json::object();
        if (json_complete(tc.arguments)) {
            json v = json::parse(tc.arguments, nullptr, false);
            if (!v.is_discarded() && v.is_object()) in = std::move(v);
        }
        blocks.push_back(json{ { "type", "tool_use" }, { "id", tc.id }, { "name", tc.name },
                               { "input", in } });
    }
    const char* sr = anthropic_stop_reason(r, c.finish, c.stop_word);
    json o;
    o["id"] = r.id;
    o["type"] = "message";
    o["role"] = "assistant";
    o["model"] = r.model;
    o["content"] = std::move(blocks);
    o["stop_reason"] = sr;
    o["stop_sequence"] = std::strcmp(sr, "stop_sequence") == 0 ? json(c.stop_word) : json(nullptr);
    o["usage"] = anthropic_usage(u);
    if (r.context_management)
        o["context_management"] = json{ { "applied_edits", json::array() } };
    return o.dump();
}

std::string anthropic_error_body(const ApiError& e) {
    json o;
    o["type"] = "error";
    o["error"] = json{ { "type", anthropic_error_type(e.status) }, { "message", e.message } };
    return o.dump(-1, ' ', false, json::error_handler_t::replace);  /* see ApiError::dump */
}

AnthropicStream::AnthropicStream(const OaiRequest& r, int index, const IReplyParser* parser)
    : ReplyStream(r, index, parser), r_(&r), skip_(r.continued) {
    for (const PromptInput& p : r.prompts) n_input_ += (int64_t)p.tokens.size();
}

void AnthropicStream::event(std::string& out, const char* type, const json& data) {
    out += "event: ";
    out += type;
    out += "\ndata: ";
    out += data.dump();
    out += "\n\n";
}

/* The bytes event() writes for a content_block_delta, without the DOM: this is the per-token
 * event, and building and dumping a four-level object for one short string costs an order of
 * magnitude more than the hand-written path. */
void AnthropicStream::delta(std::string& out, const char* dtype, const char* field,
                             std::string_view text) {
    out += "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":";
    out += std::to_string(n_blocks_ - 1);
    out += ",\"delta\":{\"type\":\"";
    out += dtype;
    out += "\",\"";
    out += field;
    out += "\":";
    quote(out, text);
    out += "}}\n\n";
}

std::string AnthropicStream::first_chunk() { return std::string(); }

std::string AnthropicStream::started() {
    if (started_) return std::string();
    started_ = true;
    json m;
    m["id"] = id_;
    m["type"] = "message";
    m["role"] = "assistant";
    m["model"] = model_;
    m["content"] = json::array();
    m["stop_reason"] = nullptr;
    m["stop_sequence"] = nullptr;
    m["usage"] = json{ { "input_tokens", n_input_ }, { "output_tokens", 0 } };
    std::string out;
    event(out, "message_start", json{ { "type", "message_start" }, { "message", m } });
    return out;
}

void AnthropicStream::open(std::string& out, Block b, const ToolCall* tc) {
    close(out);
    out += "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":";
    out += std::to_string(n_blocks_);
    out += ",\"content_block\":";
    if (b == Block::Thinking) out += "{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}";
    else if (b == Block::Text) out += "{\"type\":\"text\",\"text\":\"\"}";
    else {
        out += "{\"type\":\"tool_use\",\"id\":";
        quote(out, tc->id);
        out += ",\"name\":";
        quote(out, tc->name);
        out += ",\"input\":{}}";
    }
    out += "}\n\n";
    ++n_blocks_;
    block_ = b;
}

void AnthropicStream::close(std::string& out) {
    if (block_ == Block::None) return;
    /* A thinking block ends with its signature, which clients send back next turn. A local model
     * has none; the empty one matches llama-server. */
    if (block_ == Block::Thinking) delta(out, "signature_delta", "signature", std::string_view());
    out += "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":";
    out += std::to_string(n_blocks_ - 1);
    out += "}\n\n";
    block_ = Block::None;
}

std::string AnthropicStream::emit(const std::vector<ReplyDelta>& ev) {
    std::string out = ev.empty() ? std::string() : started();
    for (const ReplyDelta& d : ev) {
        if (!absorb(d)) continue;
        switch (d.kind) {
        case ReplyDelta::Reasoning:
            if (block_ != Block::Thinking) open(out, Block::Thinking, nullptr);
            delta(out, "thinking_delta", "thinking", d.text);
            break;
        case ReplyDelta::Content: {
            /* The prefill is the caller's own text; Anthropic's API answers what follows it, and
             * the buffered body drops it when the reply repeats the whole of it. A start that
             * matches the prefill so far is held until the reply completes the prefill (dropped)
             * or departs from it (sent whole). */
            std::string text = d.text;
            if (!skip_.empty()) {
                held_ += text;
                const size_t n = std::min(held_.size(), skip_.size());
                const bool same = held_.compare(0, n, skip_, 0, n) == 0;
                if (same && held_.size() < skip_.size()) break;
                text = same ? held_.substr(skip_.size()) : held_;
                held_.clear();
                skip_.clear();
            }
            text_delta(out, text);
            break;
        }
        case ReplyDelta::CallBegin:
            release_held(out);
            open(out, Block::Tool, &last_.tool_calls.back());
            break;
        case ReplyDelta::CallArgs:
            delta(out, "input_json_delta", "partial_json", d.text);
            break;
        case ReplyDelta::CallEnd:
            close(out);
            break;
        }
    }
    return out;
}

void AnthropicStream::text_delta(std::string& out, const std::string& text) {
    if (text.empty()) return;
    if (block_ != Block::Text) open(out, Block::Text, nullptr);
    delta(out, "text_delta", "text", text);
}

/* Content held against the prefill is the reply's own text once nothing more can complete the
 * prefill: the reply ended, or moved on to a call. */
void AnthropicStream::release_held(std::string& out) {
    if (held_.empty()) return;
    std::string text;
    text.swap(held_);
    skip_.clear();
    text_delta(out, text);
}

std::string AnthropicStream::final_chunk(Finish f, const TimingsOut&, const UsageOut& u) {
    std::string out = started();
    out += push(std::string_view(), true);
    release_held(out);
    close(out);
    const char* sr = anthropic_stop_reason(*r_, adjusted_finish(f), stop_word_);
    json delta = { { "stop_reason", sr },
                   { "stop_sequence", std::strcmp(sr, "stop_sequence") == 0 ? json(stop_word_)
                                                                             : json(nullptr) } };
    json md = { { "type", "message_delta" }, { "delta", delta }, { "usage", anthropic_usage(u) } };
    if (r_->context_management)
        md["context_management"] = json{ { "applied_edits", json::array() } };
    event(out, "message_delta", md);
    event(out, "message_stop", json{ { "type", "message_stop" } });
    return out;
}

std::string AnthropicStream::error_chunk(const ApiError& e, const TimingsOut&, const UsageOut&) {
    return started() + "event: error\ndata: " + anthropic_error_body(e) + "\n\n";
}


}  /* namespace server */
}  /* namespace rad */
