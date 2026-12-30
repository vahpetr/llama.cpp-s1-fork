#include "text/chat.h"
#include "text/tokenizer.h"

/* Lifted headers: only this file, chatfmt.cpp and chatparse.cpp include them (see chat.h). */
#include "llama/common/chat.h"
/* For jinja::enable_debug (RADIANCE_DEBUG_JINJA). */
#include "llama/common/jinja/runtime.h"
#include "shim/log.h"

#include "util/json.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <initializer_list>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace rad {

using ojson = Json;

struct ChatTemplate::Impl {
    common_chat_templates_ptr tmpls;
    ChatCaps                  caps;
    std::string               src;
    bool                      add_bos = false, add_eos = false;
    bool                      names_results = false;   /* finds_result_names() */
};

/* The template's own words: the lifted autoparser wraps whatever the render threw in a sentence
 * about parser generation, which the render's failure is not. */
static std::string template_words(const char* what) {
    static const char kWrap[] = "Unable to generate parser for this template. Automatic parser "
                                "generation failed: ";
    std::string w = what ? what : "";
    if (w.compare(0, sizeof kWrap - 1, kWrap) == 0) w.erase(0, sizeof kWrap - 1);
    return w;
}

/* Give each tool result the name of the call it answers, where the client sent only the call's
 * id. A result is left alone when no earlier call has its id, when more than one call has it (some
 * clients count from zero every turn), or when its call is not on an assistant's message. What a
 * template prints then is its own business: Muse Glimmer's takes the last such call's name,
 * Inkling's joins the names of them all. */
static void name_tool_results(std::vector<common_chat_msg>* msgs) {
    std::unordered_map<std::string, const std::string*> name_of;   /* null: leave it */
    for (const common_chat_msg& m : *msgs)
        for (const common_chat_tool_call& tc : m.tool_calls) {
            if (tc.id.empty()) continue;
            const auto [it, fresh] =
                name_of.emplace(tc.id, m.role == "assistant" ? &tc.name : nullptr);
            if (!fresh) it->second = nullptr;
        }
    if (name_of.empty()) return;
    std::unordered_set<std::string> made;
    for (common_chat_msg& m : *msgs) {
        for (const common_chat_tool_call& tc : m.tool_calls) made.insert(tc.id);
        if (m.role != "tool" || !m.tool_name.empty() || !made.count(m.tool_call_id)) continue;
        const auto it = name_of.find(m.tool_call_id);
        if (it != name_of.end() && it->second) m.tool_name = *it->second;
    }
}

/* Whether the template prints a tool result's name and, for a result without one, finds the same
 * name by the call's id. Muse Glimmer's does, by a loop over the whole conversation per result:
 * its cost grows with the square of the number of calls, to seconds a request at a few hundred
 * and past the renderer's step budget soon after. For such a template name_tool_results() changes
 * the cost and not one byte of the prompt. Probed: without names, with the right ones, and with
 * wrong ones, which a template that never reads the name ignores. */
static bool finds_result_names(const common_chat_templates* tmpls, const std::string& src) {
    if (src.find("tool_call_id") == std::string::npos) return false;
    auto say = [](const char* role, const char* text) {
        common_chat_msg m;
        m.role = role;
        m.content = text;
        return m;
    };
    auto call = [&](std::initializer_list<std::pair<const char*, const char*>> calls) {
        common_chat_msg m = say("assistant", "");
        for (const auto& [id, name] : calls) {
            common_chat_tool_call tc;
            tc.id = id;
            tc.name = name;
            tc.arguments = "{}";
            m.tool_calls.push_back(std::move(tc));
        }
        return m;
    };
    auto result = [&](const char* id, const char* text) {
        common_chat_msg m = say("tool", text);
        m.tool_call_id = id;
        return m;
    };
    common_chat_templates_inputs in;
    in.messages = { say("user", "q"),
                    call({ { "probe0001", "first_tool" }, { "probe0002", "second_tool" } }),
                    result("probe0001", "r1"), result("probe0002", "r2"),
                    call({ { "probe0003", "third_tool" } }), result("probe0003", "r3"),
                    say("assistant", "a"), say("user", "q2") };
    try {
        const common_chat_params bare = common_chat_templates_apply(tmpls, in);
        name_tool_results(&in.messages);
        const common_chat_params named = common_chat_templates_apply(tmpls, in);
        if (bare.prompt != named.prompt || bare.input_spans != named.input_spans) return false;
        for (common_chat_msg& m : in.messages)
            if (m.role == "tool") m.tool_name = "another_tool";
        return common_chat_templates_apply(tmpls, in).prompt != bare.prompt;
    } catch (const std::exception&) {
        return false;   /* it refuses one of the three: leave its input as the client sent it */
    }
}

ChatTemplate::ChatTemplate() : impl_(std::make_unique<Impl>()) {}
ChatTemplate::~ChatTemplate() = default;

const char* ChatTemplate::chatml_source() {
    /* Byte-identical to CHATML_TEMPLATE_SRC in the lift, copied so the lifted header stays
     * unedited. Keep in sync on a vendor refresh. */
    return
        "{%- for message in messages -%}\n"
        "  {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' -}}\n"
        "{%- endfor -%}\n"
        "{%- if add_generation_prompt -%}\n"
        "  {{- '<|im_start|>assistant\n' -}}\n"
        "{%- endif -%}";
}

int ChatTemplate::load(const std::string& jinja_source, const std::string& bos,
                       const std::string& eos, bool add_bos, bool add_eos) {
    /* Gates the vendored LOG_DBG to stderr. Set here, where the template is first touched,
     * because the auto-parser analyses it in apply() and again in chatfmt.cpp; any later is too
     * late to trace a format the analyzer could not handle. */
    rad_vendor_log::verbose() = (int)log_level() >= (int)Log::Debug;

    /* The template engine's own trace. The capability probe in common_chat_templates_init
     * swallows every exception, so a template without tool support and one that throws on the
     * probe both report tools=0; this trace tells them apart. Very verbose: it logs every
     * statement of every render, serving ones included. */
    if (const char* dbg = std::getenv("RADIANCE_DEBUG_JINJA"); dbg && *dbg && *dbg != '0')
        jinja::enable_debug(true);

    const bool fallback = jinja_source.empty();
    if (fallback) {
        /* ChatML is only a guess at the prompt format, so warn once. */
        RAD_WARN("chat: the model declares no chat template; falling back to ChatML. "
                 "If the model was not trained on ChatML its replies will be subtly wrong.");
    }
    const std::string src = fallback ? std::string(chatml_source()) : jinja_source;

    try {
        /* model = nullptr: what would be read off a llama_model is passed in as overrides
         * (vendor/shim/llama.h). */
        impl_->tmpls = common_chat_templates_init(nullptr, src, bos, eos);
    } catch (const std::exception& e) {
        RAD_ERR("chat: template did not compile: %s", e.what());
        impl_->tmpls.reset();
        return RAD_E_FORMAT;
    }
    if (!impl_->tmpls) return RAD_E_FORMAT;

    impl_->src = src;
    impl_->add_bos = add_bos;
    impl_->add_eos = add_eos;

    const std::map<std::string, bool> m = common_chat_templates_get_caps(impl_->tmpls.get());
    auto get = [&](const char* k, bool dflt) {
        auto it = m.find(k);
        return it == m.end() ? dflt : it->second;
    };
    impl_->caps.tools               = get("supports_tools", true);
    impl_->caps.tool_calls          = get("supports_tool_calls", true);
    impl_->caps.system_role         = get("supports_system_role", true);
    impl_->caps.parallel_tool_calls = get("supports_parallel_tool_calls", true);
    impl_->caps.preserve_reasoning  = get("supports_preserve_reasoning", false);
    impl_->caps.string_content      = get("supports_string_content", true);
    impl_->caps.typed_content       = get("supports_typed_content", false);
    impl_->caps.object_arguments    = get("supports_object_arguments", false);
    impl_->caps.probe_error         = common_chat_templates_get_probe_error(impl_->tmpls.get());
    if (!impl_->caps.tools && !impl_->caps.probe_error.empty())
        RAD_WARN("chat: the template's tool capability probe failed (%s), so tools are off. A "
                 "template that declares tools and fails here calls something this engine lacks",
                 impl_->caps.probe_error.c_str());

    /* The thinking probe is the first full render, through the reply-format analysis every render
     * runs. A template that compiles but cannot render a one-message conversation there (it calls
     * a function this engine lacks, or the analysis cannot generate its parser) would fail every
     * request the same way; it is refused here as a value, since the throw would end the
     * process. */
    bool thinking = false;
    try {
        thinking = common_chat_templates_support_enable_thinking(impl_->tmpls.get());
    } catch (const std::exception& e) {
        RAD_ERR("chat: the template compiles but does not render a conversation: %s",
                template_words(e.what()).c_str());
        impl_->tmpls.reset();
        return RAD_E_FORMAT;
    }
    impl_->names_results =
        impl_->caps.tool_calls && finds_result_names(impl_->tmpls.get(), impl_->src);
    RAD_INFO("chat: template loaded (%zu bytes)%s; tools=%d tool_calls=%d system=%d thinking=%d "
             "names_results=%d",
             src.size(), fallback ? " [ChatML fallback]" : "",
             (int)impl_->caps.tools, (int)impl_->caps.tool_calls,
             (int)impl_->caps.system_role, (int)thinking, (int)impl_->names_results);
    return RAD_OK;
}

int ChatTemplate::load_from_vocab(const Vocab& v) {
    /* Templates reference bos_token/eos_token by text; Vocab::text() returns a control token's
     * literal spelling. */
    const std::string bos = v.bos() >= 0 ? v.text(v.bos()) : std::string();
    const std::string eos = v.eos() >= 0 ? v.text(v.eos()) : std::string();
    return load(v.chat_template(), bos, eos, v.add_bos(), v.add_eos());
}

bool ChatTemplate::ready() const { return impl_ && impl_->tmpls != nullptr; }
const ChatCaps& ChatTemplate::caps() const { return impl_->caps; }
const std::string& ChatTemplate::source() const { return impl_->src; }

/* Maximum nesting (objects and arrays) of a client's tool or response schema. The JSON-schema
 * converter recurses once per level and names each rule after its full path, so its output grows
 * with the square of the depth; a few thousand levels exhaust memory or the rendering thread's
 * stack. 512 still converts in tens of milliseconds. grammar.cpp bounds the same converter on the
 * path that bypasses the template. */
static constexpr size_t kMaxSchemaDepth = 512;

/* Iterative, because the values it must catch are too deep to recurse over. */
static size_t json_depth(const ojson& root) {
    std::vector<std::pair<const ojson*, size_t>> todo{ { &root, 1 } };
    size_t deepest = 0;
    while (!todo.empty()) {
        const auto [j, d] = todo.back();
        todo.pop_back();
        if (!j->is_structured()) continue;
        deepest = std::max(deepest, d);
        for (const auto& c : *j) todo.push_back({ &c, d + 1 });
    }
    return deepest;
}

/* The conversation with every system message merged, in order, into one at its head, or false
 * when that is the conversation already (none, or one leading) or a system message carries more
 * than text. The Chat Completions API places no constraint on system messages, while many
 * templates raise unless there is exactly one, first. */
static bool lead_system(const ojson& messages, ojson* out) {
    if (!messages.is_array()) return false;
    std::string text;
    size_t n_sys = 0;
    bool first = false;
    for (size_t i = 0; i < messages.size(); ++i) {
        const ojson& m = messages[i];
        if (!m.is_object() || m.value("role", "") != "system") continue;
        if (i == 0) first = true;
        std::string t;
        const auto c = m.find("content");
        if (c != m.end() && c->is_string()) {
            t = c->get<std::string>();
        } else if (c != m.end() && c->is_array()) {
            for (const ojson& part : *c) {
                if (!part.is_object() || part.value("type", "") != "text" ||
                    !part.contains("text") || !part.at("text").is_string())
                    return false;
                t += part.at("text").get<std::string>();
            }
        } else if (c != m.end() && !c->is_null()) {
            return false;
        }
        if (n_sys++ && !text.empty() && !t.empty()) text += "\n\n";
        text += t;
    }
    if (n_sys == 0 || (n_sys == 1 && first)) return false;
    *out = ojson::array();
    out->push_back(ojson{ { "role", "system" }, { "content", text } });
    for (const ojson& m : messages)
        if (!m.is_object() || m.value("role", "") != "system") out->push_back(m);
    return true;
}

/* One thing, several names: an assistant turn's reasoning, replayed with the history.
 * The templates (and the lifted parser) read `reasoning_content`; vLLM and its router
 * canonicalise it to `reasoning`, OpenRouter may carry it only in `reasoning_details`,
 * and Anthropic-shaped histories use a `thinking` field or content part. Fill the
 * canonical field from whichever spelling a message carries -- with the details' text
 * preferred over their summary, never both, and encrypted details unrecoverable -- so
 * the reasoning is rendered (and tokenised) exactly as the turn was generated. Dropped,
 * the history would differ from the cached prefix at every reasoning turn and the model
 * would not see its own earlier reasoning. A null `reasoning_content` is absent (the
 * serializers beside a router emit one routinely), and a non-string alias is not
 * reasoning text (other APIs use the names for a flag or an effort object) and is left
 * alone. The same pass rewrites the other spellings the lifted parser refuses: text
 * parts named for the Responses API, and replayed tool calls left flat or without their
 * defaults. Returns false when nothing needed changing. */
static bool alias_reasoning(const ojson& messages, ojson* out) {
    if (!messages.is_array()) return false;
    auto str_view_of = [](const ojson& o, const char* k) -> std::string_view {
        if (!o.is_object()) return {};
        const auto it = o.find(k);
        return it != o.end() && it->is_string()
                   ? std::string_view(it->get_ref<const std::string&>())
                   : std::string_view{};
    };
    auto details_text = [&](const ojson& m) -> std::string {
        const auto it = m.find("reasoning_details");
        if (it == m.end()) return "";
        std::string text, summary;
        auto take = [&](const ojson& d) {
            if (!d.is_object()) return;
            const std::string_view type = str_view_of(d, "type");
            if (type.find("summary") != std::string_view::npos) summary.append(str_view_of(d, "summary"));
            else if (type.find("encrypted") == std::string_view::npos) text.append(str_view_of(d, "text"));
        };
        if (it->is_array()) for (const ojson& d : *it) take(d);
        else take(*it);
        return !text.empty() ? text : summary;
    };
    auto has_details_text = [&](const ojson& m) -> bool {
        const auto it = m.find("reasoning_details");
        if (it == m.end()) return false;
        auto has = [&](const ojson& d) -> bool {
            if (!d.is_object()) return false;
            const std::string_view type = str_view_of(d, "type");
            if (type.find("summary") != std::string_view::npos) return !str_view_of(d, "summary").empty();
            if (type.find("encrypted") == std::string_view::npos) return !str_view_of(d, "text").empty();
            return false;
        };
        if (it->is_array()) {
            for (const ojson& d : *it)
                if (has(d)) return true;
            return false;
        }
        return has(*it);
    };
    auto is_reasoning_part = [](std::string_view type) {
        return type == "thinking" || type == "reasoning" || type == "reasoning_text" ||
               type == "redacted_thinking";
    };
    auto part_text = [&](const ojson& p) -> std::string {
        for (const char* k : { "thinking", "text", "reasoning", "reasoning_content", "summary" }) {
            const std::string_view v = str_view_of(p, k);
            if (!v.empty()) return std::string(v);
        }
        const auto c = p.find("content");
        if (c != p.end() && c->is_string()) return c->get<std::string>();
        if (c != p.end() && c->is_array()) {
            std::string t;
            for (const ojson& q : *c) t.append(str_view_of(q, "text"));
            return t;
        }
        return "";
    };
    auto has_part_text = [&](const ojson& p) -> bool {
        for (const char* k : { "thinking", "text", "reasoning", "reasoning_content", "summary" })
            if (!str_view_of(p, k).empty()) return true;
        const auto c = p.find("content");
        if (c != p.end() && c->is_string()) return !c->get_ref<const std::string&>().empty();
        if (c != p.end() && c->is_array())
            for (const ojson& q : *c)
                if (!str_view_of(q, "text").empty()) return true;
        return false;
    };
    auto alias_of = [&](const ojson& m) -> std::string {
        if (!m.is_object()) return "";
        if (const std::string_view v = str_view_of(m, "reasoning"); !v.empty()) return std::string(v);
        if (const std::string_view v = str_view_of(m, "thinking"); !v.empty()) return std::string(v);
        std::string v = details_text(m);
        if (v.empty()) {
            const auto c = m.find("content");
            if (c != m.end() && c->is_array())
                for (const ojson& p : *c)
                    if (is_reasoning_part(str_view_of(p, "type"))) v += part_text(p);
        }
        return v;
    };
    auto has_alias = [&](const ojson& m) -> bool {
        if (!m.is_object()) return false;
        if (!str_view_of(m, "reasoning").empty() || !str_view_of(m, "thinking").empty()) return true;
        if (has_details_text(m)) return true;
        const auto c = m.find("content");
        if (c != m.end() && c->is_array())
            for (const ojson& p : *c)
                if (is_reasoning_part(str_view_of(p, "type")) && has_part_text(p)) return true;
        return false;
    };
    /* A call that takes no arguments, as clients replay it: null, or the empty or blank string a
     * client stores from a stream that sent none. */
    auto no_arguments = [](const ojson& a) {
        return a.is_null() ||
               (a.is_string() && a.get_ref<const std::string&>().find_first_not_of(" \t\r\n") ==
                                     std::string::npos);
    };
    auto needs = [&](const ojson& m) {
        if (!m.is_object()) return false;
        const auto rc = m.find("reasoning_content");
        const bool canonical = rc != m.end() && rc->is_string() &&
                               !rc->get_ref<const std::string&>().empty();
        if (rc != m.end() && rc->is_null()) return true;
        if (!canonical && has_alias(m)) return true;
        const auto c = m.find("content");
        if (c != m.end() && c->is_array())
            for (const ojson& p : *c) {
                const std::string_view type = str_view_of(p, "type");
                if (type == "input_text" || type == "output_text" || is_reasoning_part(type))
                    return true;
            }
        const auto tc = m.find("tool_calls");
        if (tc != m.end() && tc->is_array())
            for (const ojson& call : *tc) {
                if (!call.is_object()) continue;
                const auto fn = call.find("function");
                if (!call.contains("type") || fn == call.end() || !fn->is_object() ||
                    !fn->contains("arguments") || no_arguments(fn->at("arguments")))
                    return true;
            }
        return false;
    };
    size_t first_dirty = messages.size();
    for (size_t i = 0; i < messages.size(); ++i) {
        if (needs(messages[i])) { first_dirty = i; break; }
    }
    if (first_dirty == messages.size()) return false;
    *out = messages;
    for (size_t i = first_dirty; i < out->size(); ++i) {
        ojson& m = (*out)[i];
        if (!m.is_object() || (i > first_dirty && !needs(m))) continue;
        std::string extracted;
        if (auto c = m.find("content"); c != m.end() && c->is_array()) {
            ojson parts = ojson::array();
            for (const ojson& p : *c) {
                const std::string_view type = str_view_of(p, "type");
                if (is_reasoning_part(type)) {
                    extracted += part_text(p);
                    continue;
                }
                ojson part = p;
                if (type == "input_text" || type == "output_text") part["type"] = "text";
                parts.push_back(std::move(part));
            }
            m["content"] = parts.empty() ? ojson("") : std::move(parts);
        }
        const auto rc = m.find("reasoning_content");
        const bool canonical = rc != m.end() && rc->is_string() &&
                               !rc->get_ref<const std::string&>().empty();
        if (rc != m.end() && rc->is_null()) m.erase("reasoning_content");
        if (!canonical) {
            std::string v = alias_of(m);
            if (v.empty()) v = std::move(extracted);
            if (!v.empty()) m["reasoning_content"] = std::move(v);
        }
        if (auto tc = m.find("tool_calls"); tc != m.end() && tc->is_array())
            for (ojson& call : *tc) {
                if (!call.is_object()) continue;
                if (!call.contains("type") || call.at("type").is_null())
                    call["type"] = "function";
                auto fn = call.find("function");
                if (fn == call.end() || !fn->is_object()) {
                    if (call.contains("name") && call.at("name").is_string()) {
                        ojson f = ojson::object();
                        f["name"] = call.at("name");
                        const auto a = call.find("arguments");
                        f["arguments"] = (a != call.end() && !no_arguments(*a)) ? *a : ojson("{}");
                        call["function"] = std::move(f);
                        call.erase("name");
                        call.erase("arguments");
                    }
                } else if (!fn->contains("arguments") || no_arguments(fn->at("arguments"))) {
                    (*fn)["arguments"] = "{}";
                }
            }
    }
    return true;
}

/* The first replayed call whose arguments are a string that is not JSON, as
 * "messages[i].tool_calls[j].function.arguments is not JSON: <why>", or empty when every call's
 * arguments parse. The template refuses such a conversation with the parser's words alone, which reads as
 * the template's fault; this names the call. */
/* What one `arguments` string may be: the same value floor a request body gets and the depth the
 * server's edge already caps these strings at (oai.h's kJsonMaxDepth; core/text cannot include
 * the server header, so the number is mirrored -- a request that passed the edge must pass here
 * too). The edge caps depth only, so without these bounds a client could hand the parse below a
 * few hundred MB of flat JSON and watch it grow a DOM the request itself never needed. */
constexpr int64_t kArgumentsValueBudget = 1LL << 20;
constexpr int     kArgumentsMaxDepth    = 1024;

static std::string bad_arguments(const ojson& messages) {
    if (!messages.is_array()) return "";
    for (size_t i = 0; i < messages.size(); ++i) {
        const ojson& m = messages[i];
        const auto tcs = m.is_object() ? m.find("tool_calls") : m.end();
        if (!m.is_object() || tcs == m.end() || !tcs->is_array()) continue;
        for (size_t j = 0; j < tcs->size(); ++j) {
            const ojson& tc = (*tcs)[j];
            const auto fn = tc.is_object() ? tc.find("function") : tc.end();
            if (!tc.is_object() || fn == tc.end() || !fn->is_object()) continue;
            const auto args = fn->find("arguments");
            if (args == fn->end() || !args->is_string()) continue;
            bool over = false, deep = false;
            const ojson probe = ojson::parse_bounded(args->get_ref<const std::string&>(),
                                                     kArgumentsValueBudget, kArgumentsMaxDepth,
                                                     &over, &deep);
            if (probe.is_discarded() || over || deep) {
                const char* why = over ? " carries far more values than a tool call takes"
                                  : deep ? " nests far deeper than a tool call nests"
                                         : " is not JSON";
                return "messages[" + std::to_string(i) + "].tool_calls[" + std::to_string(j) +
                       "].function.arguments" + why;
            }
        }
    }
    return "";
}

/* Inkling 2's template writes a block per content part, <|message_ROLE|><|content_KIND|>...
 * <|end_message|>, and spells a picture as its own block. The chat layer joins a message's parts
 * into one text with the media marker where each picture was, so the template wraps the marker
 * inside a text block. Each such block is cut at its markers: the text on either side keeps a text
 * block of its own (an empty side none) and the marker gets `<header>MARKER<|end_message|>`, whose
 * <|content_image|> the processor's run supplies (llama.cpp's inkling_split_media, the same cut).
 * The marker's spelling is the server's RAD_MEDIA_MARKER. Returns whether anything moved. */
static bool split_inkling_media(std::string* prompt,
                                std::vector<std::pair<size_t, size_t>>* spans = nullptr) {
    static const std::string kText = "<|content_text|>", kEnd = "<|end_message|>",
                             kHead = "<|message_", kMarker = "<__media__>";
    /* Normalize spans to sorted, disjoint, non-empty intervals so binary search is exact and
     * O(log |spans|). */
    if (spans && !spans->empty()) {
        std::sort(spans->begin(), spans->end());
        size_t w = 0;
        for (const auto& s : *spans) {
            if (s.first >= s.second) continue;
            if (w > 0 && s.first <= (*spans)[w - 1].second)
                (*spans)[w - 1].second = std::max((*spans)[w - 1].second, s.second);
            else
                (*spans)[w++] = s;
        }
        spans->resize(w);
    }
    /* Returns pointer to a span overlapping [off, off + len), or nullptr if none. */
    auto overlapping_span = [&](size_t off, size_t len) -> const std::pair<size_t, size_t>* {
        if (!spans || spans->empty() || len == 0) return nullptr;
        const size_t end = off + len;
        auto it = std::lower_bound(
            spans->begin(), spans->end(), end,
            [](const std::pair<size_t, size_t>& s, size_t v) { return s.first < v; });
        if (it != spans->begin()) {
            --it;
            if (it->second > off) return &*it;
        }
        return nullptr;
    };
    auto find_outside = [&](const std::string& needle, size_t from) -> size_t {
        size_t cur = from;
        for (;;) {
            const size_t p = prompt->find(needle, cur);
            if (p == std::string::npos) return std::string::npos;
            const auto* hit = overlapping_span(p, needle.size());
            if (!hit) return p;
            cur = std::max(p + 1, hit->second);
        }
    };
    auto rfind_outside = [&](const std::string& needle, size_t from) -> size_t {
        size_t cur = from;
        for (;;) {
            const size_t p = prompt->rfind(needle, cur);
            if (p == std::string::npos) return std::string::npos;
            const auto* hit = overlapping_span(p, needle.size());
            if (!hit) return p;
            const size_t next = std::min(p, hit->first);
            if (next == 0) return std::string::npos;
            cur = next - 1;
        }
    };
    bool moved = false;
    size_t pos = 0;
    for (;;) {
        const size_t m = prompt->find(kMarker, pos);
        if (m == std::string::npos) break;
        const size_t t = rfind_outside(kText, m);
        const size_t e = find_outside(kEnd, m + kMarker.size());
        const size_t h = t == std::string::npos ? t : rfind_outside(kHead, t);
        const size_t prev_end = rfind_outside(kEnd, m);
        /* Only a marker inside one text block: its template header, its text opener, no close
         * between. Delimiters inside caller-supplied input_spans are ignored so user text cannot
         * forge a block boundary and drop trailing spans. */
        if (t == std::string::npos || e == std::string::npos || h == std::string::npos ||
            (prev_end != std::string::npos && prev_end > h)) {
            pos = m + kMarker.size();
            continue;
        }
        const size_t old_end = e + kEnd.size();
        const size_t body_off = t + kText.size();
        const std::string header = prompt->substr(h, t - h);
        const std::string body = prompt->substr(body_off, e - body_off);
        std::string out;
        std::vector<std::pair<size_t, size_t>> piece_spans;
        auto map_spans = [&](size_t orig_lo, size_t orig_hi, size_t out_lo) {
            if (!spans || spans->empty() || orig_lo >= orig_hi) return;
            auto it = std::lower_bound(
                spans->begin(), spans->end(), orig_lo,
                [](const std::pair<size_t, size_t>& s, size_t v) { return s.second <= v; });
            for (; it != spans->end() && it->first < orig_hi; ++it) {
                if (it->second <= orig_lo) continue;
                const size_t a = std::max(it->first, orig_lo);
                const size_t z = std::min(it->second, orig_hi);
                if (a < z) piece_spans.emplace_back(out_lo + (a - orig_lo), out_lo + (z - orig_lo));
            }
        };
        size_t b = 0;
        for (;;) {
            const size_t k = body.find(kMarker, b);
            const std::string text = body.substr(b, k == std::string::npos ? std::string::npos : k - b);
            if (!text.empty()) {
                const size_t hdr_lo = h + out.size();
                out += header;
                map_spans(h, t, hdr_lo);
                out += kText;
                const size_t lo = h + out.size();
                out += text;
                map_spans(body_off + b, body_off + b + text.size(), lo);
                out += kEnd;
            }
            if (k == std::string::npos) break;
            const size_t hdr_lo = h + out.size();
            out += header;
            map_spans(h, t, hdr_lo);
            out += kMarker + kEnd;
            b = k + kMarker.size();
        }
        prompt->replace(h, old_end - h, out);
        if (spans && !spans->empty()) {
            const std::ptrdiff_t delta = (std::ptrdiff_t)out.size() - (std::ptrdiff_t)(old_end - h);
            std::vector<std::pair<size_t, size_t>> next;
            next.reserve(spans->size() + piece_spans.size());
            bool inserted = false;
            for (const auto& s : *spans) {
                if (s.second <= h) {
                    next.push_back(s);
                } else if (s.first >= old_end) {
                    if (!inserted) {
                        next.insert(next.end(), piece_spans.begin(), piece_spans.end());
                        inserted = true;
                    }
                    next.emplace_back((size_t)((std::ptrdiff_t)s.first + delta),
                                      (size_t)((std::ptrdiff_t)s.second + delta));
                } else {
                    if (s.first < h) next.emplace_back(s.first, h);
                    if (!inserted) {
                        next.insert(next.end(), piece_spans.begin(), piece_spans.end());
                        inserted = true;
                    }
                    if (s.second > old_end)
                        next.emplace_back((size_t)((std::ptrdiff_t)old_end + delta),
                                          (size_t)((std::ptrdiff_t)s.second + delta));
                }
            }
            if (!inserted) next.insert(next.end(), piece_spans.begin(), piece_spans.end());
            *spans = std::move(next);
        }
        pos = h + out.size();
        moved = true;
    }
    return moved;
}

int ChatTemplate::apply(const ojson& messages, const ojson& tools, const ChatOptions& opt,
                        ChatPrompt* out) const {
    if (!ready()) {
        RAD_ERR("chat: apply() before load()");
        return RAD_E_STATE;
    }
    if (!out) return RAD_E_INVAL;

    /* Checked before either schema reaches the converter. A response format that does not parse
     * is left for the template to refuse. */
    {
        constexpr int64_t kMaxSchemaValues = 1LL << 20;
        constexpr size_t  kMaxSchemaBytes  = 16ULL << 20;
        if (!opt.json_schema.empty()) {
            if (opt.json_schema.size() > kMaxSchemaBytes) {
                out->error = "a response schema exceeds the maximum size";
                RAD_WARN("chat: %s", out->error.c_str());
                return RAD_E_INVAL;
            }
            bool over = false, deep = false;
            const ojson schema = ojson::parse_bounded(
                opt.json_schema, kMaxSchemaValues, (int)kMaxSchemaDepth, &over, &deep);
            if (deep || json_depth(schema) > kMaxSchemaDepth) {
                out->error = "a tool or response schema nests more than " +
                             std::to_string(kMaxSchemaDepth) + " levels deep";
                RAD_WARN("chat: %s", out->error.c_str());
                return RAD_E_INVAL;
            }
            if (over) {
                out->error = "a response schema carries more than " +
                             std::to_string(kMaxSchemaValues) + " values";
                RAD_WARN("chat: %s", out->error.c_str());
                return RAD_E_INVAL;
            }
            if (!schema.is_discarded()) {
                auto validate_refs = [&](const ojson& root, std::string* rerr) -> bool {
                    constexpr size_t kMaxTotalRefs = 4096;
                    constexpr size_t kMaxDistinctRefs = 512;
                    constexpr size_t kMaxRefNodes = 262144;
                    size_t total_refs = 0, copied_nodes = 0;
                    std::unordered_set<std::string> seen;
                    auto count_nodes = [&](const ojson& sub) -> bool {
                        std::vector<const ojson*> q{ &sub };
                        while (!q.empty()) {
                            const ojson* cur = q.back();
                            q.pop_back();
                            if (++copied_nodes > kMaxRefNodes) return false;
                            if (cur->is_object()) {
                                for (auto it = cur->begin(); it != cur->end(); ++it)
                                    q.push_back(&it.value());
                            } else if (cur->is_array()) {
                                for (const auto& c : *cur) q.push_back(&c);
                            }
                        }
                        return true;
                    };
                    std::vector<const ojson*> st{ &root };
                    while (!st.empty()) {
                        const ojson* n = st.back();
                        st.pop_back();
                        if (n->is_object()) {
                            auto rit = n->find("$ref");
                            if (rit != n->end() && rit->is_string()) {
                                if (++total_refs > kMaxTotalRefs) {
                                    *rerr = "the schema contains too many $ref entries";
                                    return false;
                                }
                                const std::string& ref = rit->get_ref<const std::string&>();
                                if (ref.size() >= 2 && ref[0] == '#' && ref[1] == '/') {
                                    if (seen.insert(ref).second) {
                                        if (seen.size() > kMaxDistinctRefs) {
                                            *rerr = "the schema contains too many distinct $ref targets";
                                            return false;
                                        }
                                        const ojson* target = &root;
                                        size_t pos = 2;
                                        for (;;) {
                                            const size_t slash = ref.find('/', pos);
                                            const std::string sel =
                                                slash == std::string::npos
                                                    ? ref.substr(pos)
                                                    : ref.substr(pos, slash - pos);
                                            if (target->is_object()) {
                                                auto tit = target->find(sel);
                                                if (tit == target->end()) {
                                                    *rerr = "unresolved schema $ref: " + ref;
                                                    return false;
                                                }
                                                target = &tit.value();
                                            } else if (target->is_array()) {
                                                if (sel.empty()) {
                                                    *rerr = "unresolved schema $ref: " + ref;
                                                    return false;
                                                }
                                                size_t idx = 0;
                                                bool ok = true;
                                                for (char ch : sel) {
                                                    if (ch < '0' || ch > '9') { ok = false; break; }
                                                    const size_t digit = (size_t)(ch - '0');
                                                    if (idx > (~size_t(0) - digit) / 10) {
                                                        ok = false;
                                                        break;
                                                    }
                                                    idx = idx * 10 + digit;
                                                    if (idx >= target->size()) {
                                                        ok = false;
                                                        break;
                                                    }
                                                }
                                                if (!ok || idx >= target->size()) {
                                                    *rerr = "unresolved schema $ref: " + ref;
                                                    return false;
                                                }
                                                target = &(*target)[idx];
                                            } else {
                                                *rerr = "unresolved schema $ref: " + ref;
                                                return false;
                                            }
                                            if (slash == std::string::npos) break;
                                            pos = slash + 1;
                                        }
                                        if (!count_nodes(*target)) {
                                            *rerr = "schema $ref expansion exceeds node limit";
                                            return false;
                                        }
                                    }
                                }
                            } else {
                                for (auto it = n->begin(); it != n->end(); ++it)
                                    st.push_back(&it.value());
                            }
                        } else if (n->is_array()) {
                            for (const auto& c : *n) st.push_back(&c);
                        }
                    }
                    return true;
                };
                if (!validate_refs(schema, &out->error)) {
                    RAD_WARN("chat: %s", out->error.c_str());
                    return RAD_E_INVAL;
                }
            }
        }
        if (json_depth(tools) > kMaxSchemaDepth) {
            out->error = "a tool or response schema nests more than " +
                         std::to_string(kMaxSchemaDepth) + " levels deep";
            RAD_WARN("chat: %s", out->error.c_str());
            return RAD_E_INVAL;
        }
        if (tools.is_array()) {
            for (const auto& tool : tools) {
                if (!tool.is_object() || !tool.contains("function")) continue;
                const auto& fn = tool.at("function");
                if (!fn.is_object() || !fn.contains("parameters")) continue;
                const ojson& params = fn.at("parameters");
                if (!params.is_object()) continue;
                constexpr size_t kMaxTotalRefs = 4096;
                constexpr size_t kMaxDistinctRefs = 512;
                constexpr size_t kMaxRefNodes = 262144;
                size_t total_refs = 0, copied_nodes = 0;
                std::unordered_set<std::string> seen;
                auto count_nodes = [&](const ojson& sub) -> bool {
                    std::vector<const ojson*> q{ &sub };
                    while (!q.empty()) {
                        const ojson* cur = q.back();
                        q.pop_back();
                        if (++copied_nodes > kMaxRefNodes) return false;
                        if (cur->is_object()) {
                            for (auto it = cur->begin(); it != cur->end(); ++it)
                                q.push_back(&it.value());
                        } else if (cur->is_array()) {
                            for (const auto& c : *cur) q.push_back(&c);
                        }
                    }
                    return true;
                };
                std::vector<const ojson*> st{ &params };
                while (!st.empty()) {
                    const ojson* n = st.back();
                    st.pop_back();
                    if (n->is_object()) {
                        auto rit = n->find("$ref");
                        if (rit != n->end() && rit->is_string()) {
                            if (++total_refs > kMaxTotalRefs) {
                                out->error = "a tool schema contains too many $ref entries";
                                RAD_WARN("chat: %s", out->error.c_str());
                                return RAD_E_INVAL;
                            }
                            const std::string& ref = rit->get_ref<const std::string&>();
                            if (ref.size() >= 2 && ref[0] == '#' && ref[1] == '/') {
                                if (seen.insert(ref).second) {
                                    if (seen.size() > kMaxDistinctRefs) {
                                        out->error = "a tool schema contains too many distinct $ref targets";
                                        RAD_WARN("chat: %s", out->error.c_str());
                                        return RAD_E_INVAL;
                                    }
                                    const ojson* target = &params;
                                    size_t pos = 2;
                                    for (;;) {
                                        const size_t slash = ref.find('/', pos);
                                        const std::string sel =
                                            slash == std::string::npos
                                                ? ref.substr(pos)
                                                : ref.substr(pos, slash - pos);
                                        if (target->is_object()) {
                                            auto tit = target->find(sel);
                                            if (tit == target->end()) {
                                                out->error = "unresolved schema $ref: " + ref;
                                                RAD_WARN("chat: %s", out->error.c_str());
                                                return RAD_E_INVAL;
                                            }
                                            target = &tit.value();
                                        } else if (target->is_array()) {
                                            if (sel.empty()) {
                                                out->error = "unresolved schema $ref: " + ref;
                                                RAD_WARN("chat: %s", out->error.c_str());
                                                return RAD_E_INVAL;
                                            }
                                            size_t idx = 0;
                                            bool ok = true;
                                            for (char ch : sel) {
                                                if (ch < '0' || ch > '9') { ok = false; break; }
                                                const size_t digit = (size_t)(ch - '0');
                                                if (idx > (~size_t(0) - digit) / 10) {
                                                    ok = false;
                                                    break;
                                                }
                                                idx = idx * 10 + digit;
                                                if (idx >= target->size()) {
                                                    ok = false;
                                                    break;
                                                }
                                            }
                                            if (!ok || idx >= target->size()) {
                                                out->error = "unresolved schema $ref: " + ref;
                                                RAD_WARN("chat: %s", out->error.c_str());
                                                return RAD_E_INVAL;
                                            }
                                            target = &(*target)[idx];
                                        } else {
                                            out->error = "unresolved schema $ref: " + ref;
                                            RAD_WARN("chat: %s", out->error.c_str());
                                            return RAD_E_INVAL;
                                        }
                                        if (slash == std::string::npos) break;
                                        pos = slash + 1;
                                    }
                                    if (!count_nodes(*target)) {
                                        out->error = "schema $ref expansion exceeds node limit";
                                        RAD_WARN("chat: %s", out->error.c_str());
                                        return RAD_E_INVAL;
                                    }
                                }
                            }
                        } else {
                            for (auto it = n->begin(); it != n->end(); ++it)
                                st.push_back(&it.value());
                        }
                    } else if (n->is_array()) {
                        for (const auto& c : *n) st.push_back(&c);
                    }
                }
            }
        }
    }

    ojson aliased;
    const ojson& msgs = alias_reasoning(messages, &aliased) ? aliased : messages;

    common_chat_templates_inputs in;
    auto parse_messages = [&](const ojson& input) {
        auto parsed = common_chat_msgs_parse_oaicompat(input);
        if (impl_->names_results) name_tool_results(&parsed);
        // The DeepSeek template reserves IMG for structured image blocks.
        // Preserve quoted diagnostics in history without creating media slots.
        static const std::string marker = "<｜deepseek_image｜>";
        if (impl_->src.find(marker) != std::string::npos &&
            impl_->src.find("Message content contains image special token") != std::string::npos) {
            auto escape = [](std::string& text) {
                auto pos = text.find(marker);
                if (pos == std::string::npos) return;
                std::string out;
                size_t start = 0;
                do {
                    out.append(text, start, pos - start);
                    out += R"(\u003c)";
                    start = pos + 1;
                    pos = text.find(marker, start);
                } while (pos != std::string::npos);
                out.append(text, start);
                text.swap(out);
            };
            for (auto& msg : parsed) {
                escape(msg.content);
                escape(msg.reasoning_content);
                for (auto& part : msg.content_parts)
                    if (part.type == "text") escape(part.text);
            }
        }
        return parsed;
    };
    try {
        in.messages = parse_messages(msgs);
        if (tools.is_array() && !tools.empty())
            in.tools = common_chat_tools_parse_oaicompat(tools);
        in.tool_choice = common_chat_tool_choice_parse_oaicompat(opt.tool_choice);
    } catch (const std::exception& e) {
        /* A malformed request: return a 400, never throw through the request loop. */
        RAD_WARN("chat: request did not parse: %s", e.what());
        out->error = e.what();
        return RAD_E_INVAL;
    }
    if (!in.tools.empty() && !impl_->caps.tools) {
        RAD_WARN("chat: the model's template declares no tool support; request refused");
        out->error = impl_->caps.probe_error.empty()
                         ? "this model's chat template declares no tool support"
                         : "this model's chat template failed the tool capability probe: " +
                               impl_->caps.probe_error;
        return RAD_E_UNSUPPORTED;
    }

    in.grammar               = opt.grammar;
    in.json_schema           = opt.json_schema;
    in.add_generation_prompt = opt.add_generation_prompt;
    in.use_jinja             = true;
    in.parallel_tool_calls   = opt.parallel_tool_calls;
    in.enable_thinking       = opt.enable_thinking;
    in.chat_template_kwargs  = opt.template_kwargs;
    in.add_bos               = opt.add_bos || impl_->add_bos;
    in.add_eos               = opt.add_eos || impl_->add_eos;
    in.reasoning_format      = common_reasoning_format_from_name(opt.reasoning_format);
    in.continue_final_message =
        opt.continue_final.empty()          ? COMMON_CHAT_CONTINUATION_NONE
        : opt.continue_final == "content"   ? COMMON_CHAT_CONTINUATION_CONTENT
        : opt.continue_final == "reasoning_content" ? COMMON_CHAT_CONTINUATION_REASONING
                                            : COMMON_CHAT_CONTINUATION_AUTO;

    common_chat_params p;
    try {
        p = common_chat_templates_apply(impl_->tmpls.get(), in);
    } catch (const std::exception& e) {
        /* A template that takes one system message, first, refuses a conversation that has
         * another or has it later, which the API allows: it is rendered once more with them
         * merged into one at the head. Anything else the template refuses is the request's. */
        ojson merged;
        bool served = false;
        if (lead_system(msgs, &merged)) {
            try {
                in.messages = parse_messages(merged);
                p = common_chat_templates_apply(impl_->tmpls.get(), in);
                served = true;
                static std::atomic<bool> said{ false };
                if (!opt.quiet && !said.exchange(true))
                    RAD_WARN("chat: the model's chat template refuses system messages after the "
                             "first (%s); such a conversation is rendered with its system "
                             "messages merged, in order, into one at the head. Said once.",
                             template_words(e.what()).c_str());
            } catch (const std::exception&) {
            }
        }
        if (!served) {
            if (const std::string bad = bad_arguments(msgs); !bad.empty()) {
                if (!opt.quiet) RAD_WARN("chat: request did not parse: %s", bad.c_str());
                out->error = bad;
                return RAD_E_INVAL;
            }
            const std::string w = template_words(e.what());
            if (!opt.quiet) RAD_WARN("chat: the model's chat template refused the request: %s",
                                     w.c_str());
            out->error = "the model's chat template refused this conversation: " + w;
            return RAD_E_INVAL;
        }
    }

    out->prompt            = std::move(p.prompt);
    out->input_spans       = std::move(p.input_spans);
    if (opt.split_media &&
        impl_->src.find("<|message_user|>") != std::string::npos &&
        impl_->src.find("<|content_image|>") != std::string::npos)
        split_inkling_media(&out->prompt, &out->input_spans);
    out->generation_prompt = std::move(p.generation_prompt);
    out->grammar           = std::move(p.grammar);
    out->grammar_lazy      = p.grammar_lazy;
    out->preserved_tokens  = std::move(p.preserved_tokens);
    out->additional_stops  = std::move(p.additional_stops);
    out->supports_thinking = p.supports_thinking;
    out->thinking_start_tag = std::move(p.thinking_start_tag);
    out->thinking_end_tag   = std::move(p.thinking_end_tag);
    out->format            = (int)p.format;
    out->parser            = std::move(p.parser);
    out->grammar_triggers.clear();
    for (const common_grammar_trigger& t : p.grammar_triggers)
        out->grammar_triggers.push_back({ (int)t.type, t.value });

    RAD_DEBUG("chat: rendered %zu bytes, format %s, grammar %zu bytes%s, %zu extra stop(s)",
              out->prompt.size(), common_chat_format_name(p.format),
              out->grammar.size(), out->grammar_lazy ? " (lazy)" : "",
              out->additional_stops.size());
    if ((int)log_level() >= (int)Log::Trace) {
        /* The rendered prompt as raw bytes, control tokens included, for checking the template's
         * output format. Trace only, because it is user content. */
        RAD_TRACE("chat: prompt <<<%s>>>", out->prompt.c_str());
        if (!out->grammar.empty()) RAD_TRACE("chat: grammar <<<%s>>>", out->grammar.c_str());
        for (const auto& s : out->additional_stops) RAD_TRACE("chat: extra stop <<<%s>>>", s.c_str());
    }
    return RAD_OK;
}

}  /* namespace rad */
