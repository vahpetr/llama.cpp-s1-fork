#include "oai_priv.h"
#include "rad_internal.h"
#include "util/json.h"

#include <algorithm>
#include <cstring>
#include <set>
#include <string>

namespace rad {
namespace server {

/* ================================================================== OpenAI's Responses API */

namespace {

/* An input content part as the chat path's: text, or an image as an image_url. */
int responses_part(const json& p, json* out, ApiError* err) {
    if (!p.is_object()) { *err = err_bad("input[].content[]", "expected an object"); return RAD_E_INVAL; }
    std::string type;
    if (!member_str(p, "type", "input[].content[].type", &type, err)) return RAD_E_INVAL;
    if (type == "input_text" || type == "output_text" || type == "text") {
        std::string text;
        if (!member_str(p, "text", "input[].content[].text", &text, err)) return RAD_E_INVAL;
        *out = json{ { "type", "text" }, { "text", text } };
        return RAD_OK;
    }
    if (type == "input_image") {
        const json u = p.contains("image_url") ? p.at("image_url") : json();
        std::string url;
        if (u.is_string()) url = u.get<std::string>();
        else if (u.is_object() && !member_str(u, "url", "input[].content[].image_url.url", &url, err))
            return RAD_E_INVAL;
        *out = json{ { "type", "image_url" }, { "image_url", { { "url", url } } } };
        return RAD_OK;
    }
    /* A file goes on as it is; the chat path reads it (documents.h). */
    if (type == "input_file") {
        *out = p;
        return RAD_OK;
    }
    *err = err_unsupported("input[].content[].type",
                           "a content part of type \"" + type + "\" is not served");
    return RAD_E_UNSUPPORTED;
}

/* The id a response item carries for a call, from the call id this server minted ("call_..."). */
std::string fc_id(const std::string& call_id) {
    return "fc_" + (call_id.starts_with("call_") ? call_id.substr(5) : call_id);
}

json response_usage(const UsageOut& u) {
    return json{ { "input_tokens", u.prompt },
                 { "input_tokens_details", { { "cached_tokens", u.cached } } },
                 { "output_tokens", u.completion },
                 { "output_tokens_details", { { "reasoning_tokens", std::max<int64_t>(u.reasoning, 0) } } },
                 { "total_tokens", u.prompt + u.completion } };
}

json reasoning_item(const std::string& id, const std::string& text, const char* status) {
    return json{ { "id", id }, { "type", "reasoning" }, { "summary", json::array() },
                 { "content", json::array({ json{ { "type", "reasoning_text" }, { "text", text } } }) },
                 { "status", status } };
}
json text_part(const std::string& text) {
    return json{ { "type", "output_text" }, { "text", text }, { "annotations", json::array() },
                 { "logprobs", json::array() } };
}
json message_item(const std::string& id, const std::string& text, const char* status) {
    return json{ { "id", id }, { "type", "message" }, { "role", "assistant" }, { "status", status },
                 { "content", text.empty() && std::strcmp(status, "in_progress") == 0
                                  ? json::array() : json::array({ text_part(text) }) } };
}
/* A call to a flattened namespace tool reports its namespace and its own name apart, as the
 * Responses API's function_call item does. */
json call_item(const OaiRequest& r, const ToolCall& tc, const char* status) {
    json it = { { "id", fc_id(tc.id) }, { "type", "function_call" }, { "call_id", tc.id },
                { "name", tc.name }, { "arguments", tc.arguments }, { "status", status } };
    auto ns = r.tool_namespace.find(tc.name);
    if (ns != r.tool_namespace.end()) {
        it["namespace"] = ns->second.first;
        it["name"] = ns->second.second;
    }
    return it;
}

/* The response object, around its output items, with the request fields it echoes. */
json response_object(const OaiRequest& r, const char* status, const json& output,
                     const UsageOut* u, const char* incomplete) {
    json o = r.echo_json.empty() ? json::object() : json::parse(r.echo_json, nullptr, false);
    if (!o.is_object()) o = json::object();
    o["id"] = r.id;
    o["object"] = "response";
    o["created_at"] = r.created;
    o["status"] = status;
    o["model"] = r.model;
    o["output"] = output;
    o["error"] = nullptr;
    o["incomplete_details"] = incomplete ? json{ { "reason", incomplete } } : json(nullptr);
    if (u) o["usage"] = response_usage(*u);
    else o["usage"] = nullptr;
    return o;
}

}  /* namespace */

int responses_to_chat_json(const json& b, const OaiLimits& lim, json* chat,
                           std::string* echo, ApiError* err,
                           std::map<std::string, std::pair<std::string, std::string>>* ns) {
    auto prev = b.find("previous_response_id");
    if (prev != b.end() && prev->is_string() && !prev->get<std::string>().empty()) {
        *err = err_unsupported("previous_response_id", "responses are not stored on this server; "
                               "send the conversation as `input`");
        return RAD_E_UNSUPPORTED;
    }
    /* Refuse unsupported stateful / server-side features rather than silently erasing them. */
    {
        bool bg = false;
        if (!get_bool(b, "background", &bg, err)) return RAD_E_INVAL;
        if (bg) {
            *err = err_unsupported("background", "background responses are not stored on this server");
            return RAD_E_UNSUPPORTED;
        }
        if (auto c = b.find("conversation"); c != b.end() && !c->is_null()) {
            *err = err_unsupported("conversation", "conversations are not stored on this server; "
                                                   "send the history in `input`");
            return RAD_E_UNSUPPORTED;
        }
        if (auto pr = b.find("prompt"); pr != b.end() && !pr->is_null()) {
            *err = err_unsupported("prompt", "reusable prompt templates are not stored on this server");
            return RAD_E_UNSUPPORTED;
        }
        std::string trunc = "disabled";
        if (!opt_str(b, "truncation", &trunc, err)) return RAD_E_INVAL;
        if (!trunc.empty() && trunc != "disabled") {
            *err = err_unsupported("truncation", "automatic truncation is not served; send "
                                                 "`truncation: \"disabled\"`");
            return RAD_E_UNSUPPORTED;
        }
    }
    /* Refused rather than computed and dropped: several choices (a response is one reply), and
     * logprobs, which the Responses API reports per output_text part, a token split this server
     * does not make. */
    {
        int64_t n = 1;
        if (!get_int(b, "n", &n, err)) return RAD_E_INVAL;
        if (n != 1) {
            *err = err_unsupported("n", "a response is one reply; send one request a reply");
            return RAD_E_UNSUPPORTED;
        }
        bool lp = false;
        int64_t top = 0, np = -1;
        if (!get_bool(b, "logprobs", &lp, err) || !get_int(b, "top_logprobs", &top, err) ||
            !get_int(b, "n_probs", &np, err))
            return RAD_E_INVAL;
        const char* asked = lp ? "logprobs" : top > 0 ? "top_logprobs" : np > 0 ? "n_probs" : nullptr;
        auto inc = b.find("include");
        if (inc != b.end() && inc->is_array())
            for (const json& i : *inc)
                if (i == "message.output_text.logprobs") asked = "include";
        if (asked) {
            *err = err_unsupported(asked, "logprobs are not served on /v1/responses; "
                                          "/v1/chat/completions serves them");
            return RAD_E_UNSUPPORTED;
        }
    }
    /* Fields the Responses API does not define pass through to the chat request, as in
     * llama-server (e.g. chat_template_kwargs, top_k). Its own fields are translated below. The
     * chat stream's usage and progress chunks have no Responses frame and are dropped;
     * response.completed carries the usage. */
    json o = b;
    for (const char* k : { "input", "instructions", "tools", "tool_choice", "max_output_tokens",
                           "reasoning", "text", "previous_response_id", "store", "metadata",
                           "include", "truncation", "background", "conversation", "prompt",
                           "stream_options", "usage", "return_progress", "logprobs", "top_logprobs",
                           "n_probs" })
        o.erase(k);
    json msgs = json::array();
    if (b.contains("instructions") && b.at("instructions").is_string())
        msgs.push_back(json{ { "role", "system" }, { "content", b.at("instructions") } });

    auto in = b.find("input");
    if (in == b.end()) { *err = err_bad("input", "is required"); return RAD_E_INVAL; }
    auto last_assistant = [&]() -> json* {
        return !msgs.empty() && msgs.back().at("role") == "assistant" ? &msgs.back() : nullptr;
    };
    if (in->is_string()) {
        msgs.push_back(json{ { "role", "user" }, { "content", *in } });
    } else if (in->is_array()) {
        for (const json& item : *in) {
            if (!item.is_object()) { *err = err_bad("input[]", "expected an object"); return RAD_E_INVAL; }
            std::string type = item.contains("role") ? "message" : "";
            if (!member_str(item, "type", "input[].type", &type, err)) return RAD_E_INVAL;
            if (type == "message") {
                std::string role;
                if (!member_str(item, "role", "input[].role", &role, err)) return RAD_E_INVAL;
                const json content = item.contains("content") ? item.at("content") : json("");
                if (role == "assistant") {
                    /* An earlier model turn: its text joins any preceding reasoning item or call
                     * of the same turn. */
                    std::string text;
                    if (content.is_string()) {
                        text = content.get<std::string>();
                    } else if (content.is_array()) {
                        for (const json& p : content) {
                            std::string t;
                            if (!member_str(p, "text", "input[].content[].text", &t, err))
                                return RAD_E_INVAL;
                            text += t;
                        }
                    }
                    if (json* prev = last_assistant()) {
                        (*prev)["content"] = prev->at("content").get<std::string>() + text;
                    } else {
                        msgs.push_back(json{ { "role", "assistant" }, { "content", text } });
                    }
                    continue;
                }
                if (role != "user" && role != "system" && role != "developer") {
                    *err = err_bad("input[].role", "must be user, system, developer or assistant");
                    return RAD_E_INVAL;
                }
                json parts = json::array();
                if (content.is_string()) {
                    parts = content;
                } else if (content.is_array()) {
                    for (const json& p : content) {
                        json part;
                        RAD_TRY(responses_part(p, &part, err));
                        parts.push_back(std::move(part));
                    }
                }
                msgs.push_back(json{ { "role", role }, { "content", parts } });
            } else if (type == "function_call") {
                std::string id, name, args = "{}", space;
                if (!member_str(item, "call_id", "input[].call_id", &id, err) ||
                    !member_str(item, "name", "input[].name", &name, err) ||
                    !member_str(item, "arguments", "input[].arguments", &args, err) ||
                    !member_str(item, "namespace", "input[].namespace", &space, err))
                    return RAD_E_INVAL;
                /* A namespaced call, under the name its tool was flattened to below. */
                if (!space.empty()) name = space + "__" + name;
                /* Historical function_call items may carry malformed/truncated JSON from an
                 * earlier model turn that the client already rejected. Wrap syntactically invalid
                 * strings (never over-budget/over-deep payloads) as a JSON object preserving the
                 * raw text so Jinja templates calling `fromjson` do not permanently block replay. */
                if (!args.empty()) {
                    bool over = false, deep = false;
                    const json probe = parse_json_bounded(args, lim.max_ctx, &over, &deep);
                    if (probe.is_discarded() && !over && !deep)
                        args = json{ { "_raw", args } }.dump();
                }
                json call = { { "id", id }, { "type", "function" },
                              { "function", { { "name", name }, { "arguments", args } } } };
                json* prev = last_assistant();
                if (!prev) {
                    msgs.push_back(json{ { "role", "assistant" }, { "content", "" } });
                    prev = &msgs.back();
                }
                (*prev)["tool_calls"].push_back(std::move(call));
            } else if (type == "function_call_output") {
                const json out = item.contains("output") ? item.at("output") : json("");
                json content;
                if (out.is_string()) {
                    content = out;
                } else if (out.is_array()) {
                    content = json::array();
                    for (const json& p : out) {
                        json part;
                        RAD_TRY(responses_part(p, &part, err));
                        content.push_back(std::move(part));
                    }
                } else {
                    content = "";
                }
                std::string id;
                if (!member_str(item, "call_id", "input[].call_id", &id, err)) return RAD_E_INVAL;
                msgs.push_back(json{ { "role", "tool" }, { "tool_call_id", id }, { "content", content } });
            } else if (type == "reasoning") {
                /* An earlier turn's reasoning, for templates that keep it across turns: the
                 * content's text, else the summary's. Merge into an adjacent assistant turn so
                 * multi-item turns never emit consecutive assistant messages. */
                std::string text;
                for (const char* k : { "content", "summary" }) {
                    if (!text.empty() || !item.contains(k) || !item.at(k).is_array()) continue;
                    for (const json& p : item.at(k)) {
                        std::string t;
                        if (!member_str(p, "text", "input[].content[].text", &t, err)) return RAD_E_INVAL;
                        text += t;
                    }
                }
                if (json* prev = last_assistant()) {
                    const std::string cur =
                        prev->contains("reasoning_content") && prev->at("reasoning_content").is_string()
                            ? prev->at("reasoning_content").get<std::string>()
                            : std::string();
                    if (!text.empty())
                        (*prev)["reasoning_content"] = cur.empty() ? text : (cur + "\n" + text);
                } else {
                    msgs.push_back(json{ { "role", "assistant" }, { "content", "" },
                                         { "reasoning_content", text } });
                }
            } else {
                *err = err_unsupported("input[].type",
                                       "an input item of type \"" + type + "\" is not served");
                return RAD_E_UNSUPPORTED;
            }
        }
    } else {
        *err = err_bad("input", "expected a string or an array of items");
        return RAD_E_INVAL;
    }
    o["messages"] = std::move(msgs);

    /* Function tools, and the function tools a namespace groups (Codex sends every MCP server's
     * tools that way), flattened to "<namespace>__<name>": the chat path has one flat list, and
     * the reply's function_call items report the two apart again (OaiRequest::tool_namespace).
     * Unsupported tool types (such as tool_search, web_search, or freeform custom tools) are
     * refused with 400 instead of dropped silently, matching the Messages API. */
    json echo_tools = json::array();
    auto tit = b.find("tools");
    if (tit != b.end() && tit->is_array()) {
        json tools = json::array();
        std::set<std::string> names;
        auto add = [&](const json& t, const std::string& space) -> int {
            std::string name;
            if (!member_str(t, "name", space.empty() ? "tools[].name" : "tools[].tools[].name",
                            &name, err))
                return RAD_E_INVAL;
            const std::string flat = space.empty() ? name : space + "__" + name;
            if (!names.insert(flat).second) {
                *err = err_bad("tools", "two tools are named \"" + flat + "\" (a namespace's tools "
                               "are offered to the model as <namespace>__<name>)");
                return RAD_E_INVAL;
            }
            json fn = { { "name", flat },
                        { "parameters", t.contains("parameters") ? t.at("parameters") : json::object() } };
            if (t.contains("description")) fn["description"] = t.at("description");
            tools.push_back(json{ { "type", "function" }, { "function", fn } });
            if (!space.empty() && ns) (*ns)[flat] = { space, name };
            return RAD_OK;
        };
        for (const json& t : *tit) {
            const std::string type = str_or(t, "type");
            if (type == "namespace") {
                std::string space;
                if (!member_str(t, "name", "tools[].name", &space, err)) return RAD_E_INVAL;
                if (space.empty()) {
                    *err = err_bad("tools[].name", "a namespace needs a name");
                    return RAD_E_INVAL;
                }
                auto inner = t.find("tools");
                if (inner == t.end() || !inner->is_array()) {
                    *err = err_bad("tools[].tools", "a namespace holds an array of tools");
                    return RAD_E_INVAL;
                }
                for (const json& f : *inner) {
                    const std::string ftype = str_or(f, "type");
                    if (ftype != "function") {
                        *err = err_unsupported("tools[].tools", "tool of type \"" +
                                               (ftype.empty() ? std::string("?") : ftype) +
                                               "\" in namespace \"" + space +
                                               "\" is not served; send function tools");
                        return RAD_E_UNSUPPORTED;
                    }
                    RAD_TRY(add(f, space));
                }
                echo_tools.push_back(t);
                continue;
            }
            if (type != "function") {
                *err = err_unsupported("tools", "tool of type \"" +
                                       (type.empty() ? std::string("?") : type) +
                                       "\" is not served; send function tools");
                return RAD_E_UNSUPPORTED;
            }
            RAD_TRY(add(t, ""));
            echo_tools.push_back(t);
        }
        if (!tools.empty()) o["tools"] = std::move(tools);
    }
    auto tc = b.find("tool_choice");
    if (tc != b.end() && !tc->is_null()) {
        std::string type = "auto", name, space;
        if (tc->is_object() && (!member_str(*tc, "type", "tool_choice.type", &type, err) ||
                                !member_str(*tc, "name", "tool_choice.name", &name, err) ||
                                !member_str(*tc, "namespace", "tool_choice.namespace", &space, err)))
            return RAD_E_INVAL;
        if (!tc->is_object()) {
            o["tool_choice"] = *tc;
        } else if (type == "function") {
            if (name.empty()) {
                *err = err_bad("tool_choice.name", "is required when tool_choice.type is \"function\"");
                return RAD_E_INVAL;
            }
            if (!space.empty()) name = space + "__" + name;
            o["tool_choice"] = json{ { "type", "function" }, { "function", { { "name", name } } } };
        } else {
            o["tool_choice"] = type;
        }
    }
    if (b.contains("max_output_tokens")) o["max_tokens"] = b.at("max_output_tokens");
    auto re = b.find("reasoning");
    if (re != b.end() && !re->is_null()) {
        if (!re->is_object()) { *err = err_bad("reasoning", "expected an object"); return RAD_E_INVAL; }
        std::string eff;
        if (!member_str(*re, "effort", "reasoning.effort", &eff, err)) return RAD_E_INVAL;
        if (!eff.empty()) o["reasoning_effort"] = eff;
    }
    /* Structured output: text.format is response_format under another name. */
    auto tx = b.find("text");
    if (tx != b.end() && !tx->is_null()) {
        if (!tx->is_object()) { *err = err_bad("text", "expected an object"); return RAD_E_INVAL; }
        auto tf = tx->find("format");
        if (tf != tx->end() && !tf->is_null()) {
            if (!tf->is_object()) { *err = err_bad("text.format", "expected an object"); return RAD_E_INVAL; }
            const json& f = *tf;
            std::string type = "text", name = "schema";
            if (!member_str(f, "type", "text.format.type", &type, err) ||
                !member_str(f, "name", "text.format.name", &name, err))
                return RAD_E_INVAL;
            if (type == "json_schema")
                o["response_format"] = json{ { "type", "json_schema" },
                                              { "json_schema", { { "name", name },
                                                                 { "schema", f.contains("schema") ? f.at("schema") : json::object() } } } };
            else if (type == "json_object")
                o["response_format"] = json{ { "type", "json_object" } };
            else if (type != "text") {
                *err = err_bad("text.format.type",
                               "must be \"text\", \"json_object\" or \"json_schema\", got \"" +
                                   type + "\"");
                return RAD_E_INVAL;
            }
        }
    }
    *chat = std::move(o);

    json e;
    e["instructions"] = b.contains("instructions") ? b.at("instructions") : json(nullptr);
    e["tools"] = echo_tools;
    e["tool_choice"] = b.contains("tool_choice") ? b.at("tool_choice") : json("auto");
    e["parallel_tool_calls"] = !b.contains("parallel_tool_calls") || b.at("parallel_tool_calls") != false;
    e["temperature"] = b.contains("temperature") ? b.at("temperature") : json(nullptr);
    e["top_p"] = b.contains("top_p") ? b.at("top_p") : json(nullptr);
    e["max_output_tokens"] = b.contains("max_output_tokens") ? b.at("max_output_tokens") : json(nullptr);
    e["text"] = b.contains("text") ? b.at("text") : json{ { "format", { { "type", "text" } } } };
    e["reasoning"] = b.contains("reasoning") ? b.at("reasoning")
                                             : json{ { "effort", nullptr }, { "summary", nullptr } };
    e["metadata"] = b.contains("metadata") ? b.at("metadata") : json::object();
    e["previous_response_id"] = nullptr;
    e["store"] = false;
    e["truncation"] = "disabled";
    if (echo) *echo = e.dump();
    return RAD_OK;
}

int responses_to_chat(const std::string& body, const OaiLimits& lim, std::string* chat,
                      std::string* echo, ApiError* err,
                      std::map<std::string, std::pair<std::string, std::string>>* ns) {
    json b, o;
    RAD_TRY(parse_request_object(body, lim, &b, err));
    RAD_TRY(responses_to_chat_json(b, lim, &o, echo, err, ns));
    *chat = o.dump();
    return RAD_OK;
}

std::string responses_body(const OaiRequest& r, const ChoiceOut& c, const UsageOut& u) {
    json out = json::array();
    if (!c.msg.reasoning.empty())
        out.push_back(reasoning_item(random_id("rs_"), c.msg.reasoning, "completed"));
    if (!c.msg.content.empty())
        out.push_back(message_item(random_id("msg_"), c.msg.content, "completed"));
    for (const ToolCall& tc : c.msg.tool_calls) out.push_back(call_item(r, tc, "completed"));
    const bool cut = c.finish == Finish::Length;
    return response_object(r, cut ? "incomplete" : "completed", out, &u,
                           cut ? "max_output_tokens" : nullptr).dump();
}

ResponsesStream::ResponsesStream(const OaiRequest& r, int index, const IReplyParser* parser)
    : ReplyStream(r, index, parser), r_(&r) {}

void ResponsesStream::event(std::string& out, const char* type, json data) {
    data["type"] = type;
    data["sequence_number"] = seq_++;
    out += "event: ";
    out += type;
    out += "\ndata: ";
    out += data.dump();
    out += "\n\n";
}

/* The bytes event() writes for a delta, without the DOM: `type` and `sequence_number` come last,
 * as event() appends them. As with Anthropic's, the per-token DOM dump cost an order of
 * magnitude more than the hand-written chunk. */
void ResponsesStream::delta_event(std::string& out, const char* type, bool content_index,
                                  bool logprobs, std::string_view text) {
    out += "event: ";
    out += type;
    out += "\ndata: {\"item_id\":";
    quote(out, item_id_);
    out += ",\"output_index\":";
    out += std::to_string((int64_t)items_.size());
    if (content_index) out += ",\"content_index\":0";
    out += ",\"delta\":";
    quote(out, text);
    if (logprobs) out += ",\"logprobs\":[]";
    out += ",\"type\":\"";
    out += type;
    out += "\",\"sequence_number\":";
    out += std::to_string(seq_++);
    out += "}\n\n";
}

json ResponsesStream::response(const char* status) const {
    const bool done = std::strcmp(status, "in_progress") != 0;
    return response_object(*r_, status, json(items_), done ? &usage_ : nullptr, incomplete_);
}

std::string ResponsesStream::first_chunk() {
    std::string out;
    event(out, "response.created", json{ { "response", response("in_progress") } });
    event(out, "response.in_progress", json{ { "response", response("in_progress") } });
    return out;
}

void ResponsesStream::open(std::string& out, Item k, size_t call) {
    close(out);
    item_ = k;
    text_.clear();
    const int64_t at = (int64_t)items_.size();
    if (k == Item::Reasoning) {
        item_id_ = random_id("rs_");
        json it = reasoning_item(item_id_, "", "in_progress");
        it["content"] = json::array();
        event(out, "response.output_item.added", json{ { "output_index", at }, { "item", it } });
        event(out, "response.content_part.added",
              json{ { "item_id", item_id_ }, { "output_index", at }, { "content_index", 0 },
                    { "part", { { "type", "reasoning_text" }, { "text", "" } } } });
    } else if (k == Item::Message) {
        item_id_ = random_id("msg_");
        event(out, "response.output_item.added",
              json{ { "output_index", at }, { "item", message_item(item_id_, "", "in_progress") } });
        event(out, "response.content_part.added",
              json{ { "item_id", item_id_ }, { "output_index", at }, { "content_index", 0 },
                    { "part", text_part("") } });
    } else {
        call_ = call;
        const ToolCall& tc = last_.tool_calls[call];
        item_id_ = fc_id(tc.id);
        event(out, "response.output_item.added",
              json{ { "output_index", at }, { "item", call_item(*r_, tc, "in_progress") } });
    }
}

void ResponsesStream::close(std::string& out) {
    if (item_ == Item::None) return;
    const int64_t at = (int64_t)items_.size();
    json item;
    if (item_ == Item::Reasoning) {
        event(out, "response.reasoning_text.done",
              json{ { "item_id", item_id_ }, { "output_index", at }, { "content_index", 0 },
                    { "text", text_ } });
        event(out, "response.content_part.done",
              json{ { "item_id", item_id_ }, { "output_index", at }, { "content_index", 0 },
                    { "part", { { "type", "reasoning_text" }, { "text", text_ } } } });
        item = reasoning_item(item_id_, text_, "completed");
    } else if (item_ == Item::Message) {
        event(out, "response.output_text.done",
              json{ { "item_id", item_id_ }, { "output_index", at }, { "content_index", 0 },
                    { "text", text_ }, { "logprobs", json::array() } });
        event(out, "response.content_part.done",
              json{ { "item_id", item_id_ }, { "output_index", at }, { "content_index", 0 },
                    { "part", text_part(text_) } });
        item = message_item(item_id_, text_, "completed");
    } else {
        /* A call the reply ended inside was announced but never closed. Its item is
         * "incomplete", the Responses API's status for an item cut short, so a client acting on
         * the terminal response does not run it with truncated arguments. */
        const ToolCall& tc = last_.tool_calls[call_];
        const bool cut = finished_ && last_.open_call && call_ + 1 == last_.tool_calls.size();
        event(out, "response.function_call_arguments.done",
              json{ { "item_id", item_id_ }, { "output_index", at }, { "arguments", tc.arguments } });
        item = call_item(*r_, tc, cut ? "incomplete" : "completed");
    }
    event(out, "response.output_item.done", json{ { "output_index", at }, { "item", item } });
    items_.push_back(std::move(item));
    item_ = Item::None;
}

std::string ResponsesStream::emit(const std::vector<ReplyDelta>& ev) {
    std::string out;
    for (const ReplyDelta& d : ev) {
        if (!absorb(d)) continue;
        switch (d.kind) {
        case ReplyDelta::Reasoning:
            if (item_ != Item::Reasoning) open(out, Item::Reasoning, 0);
            text_ += d.text;
            delta_event(out, "response.reasoning_text.delta", true, false, d.text);
            break;
        case ReplyDelta::Content:
            if (item_ != Item::Message) open(out, Item::Message, 0);
            text_ += d.text;
            delta_event(out, "response.output_text.delta", true, true, d.text);
            break;
        case ReplyDelta::CallBegin:
            open(out, Item::Call, last_.tool_calls.size() - 1);
            break;
        case ReplyDelta::CallArgs:
            delta_event(out, "response.function_call_arguments.delta", false, false, d.text);
            break;
        case ReplyDelta::CallEnd:
            close(out);
            break;
        }
    }
    return out;
}

std::string ResponsesStream::final_chunk(Finish f, const TimingsOut&, const UsageOut& u) {
    std::string out = push(std::string_view(), true);
    close(out);
    usage_ = u;
    const bool cut = adjusted_finish(f) == Finish::Length;
    incomplete_ = cut ? "max_output_tokens" : nullptr;
    event(out, cut ? "response.incomplete" : "response.completed",
          json{ { "response", response(cut ? "incomplete" : "completed") } });
    return out;
}

std::string ResponsesStream::error_chunk(const ApiError& e, const TimingsOut&, const UsageOut& u) {
    std::string out;
    usage_ = u;
    json resp = response("failed");
    resp["error"] = json{ { "code", "server_error" }, { "message", e.message } };
    event(out, "response.failed", json{ { "response", std::move(resp) } });
    return out;
}


}  /* namespace server */
}  /* namespace rad */
