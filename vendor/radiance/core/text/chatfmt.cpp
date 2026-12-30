#include "text/chatfmt.h"
#include "text/chat.h"

#include "rad_builder.h"

/* The analyser and grammar builder, used at load and admission only, never while reading a
 * reply. */
#include "llama/common/chat.h"
#include "llama/common/chat-auto-parser.h"
#include "llama/common/chat-auto-parser-helpers.h"
#include "llama/common/json-schema-to-grammar.h"

#include "util/json.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <unordered_set>

namespace rad {

using ojson = Json;

namespace {

std::string trim_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && is_ws((unsigned char)s[a])) ++a;
    while (b > a && is_ws((unsigned char)s[b - 1])) --b;
    return s.substr(a, b - a);
}

/* `inner` occurs inside `outer` somewhere other than at its start. */
bool occurs_inside(const std::string& inner, const std::string& outer) {
    return !inner.empty() && outer.size() > inner.size() && outer.find(inner, 1) != std::string::npos;
}

/* Pre-flight validation for JSON Schema depth and local `#/...` `$ref` expansion before calling
 * vendor resolve_refs(), avoiding unbounded error target dumps and deep-copy fanout. */
bool validate_schema_refs(const ojson& schema, std::string* err) {
    constexpr size_t kMaxSchemaDepth = 512;
    constexpr size_t kMaxTotalRefs = 4096;
    constexpr size_t kMaxDistinctRefs = 512;
    constexpr size_t kMaxRefNodes = 262144;
    size_t total_refs = 0;
    size_t copied_nodes = 0;
    std::unordered_set<std::string> seen;

    auto count_nodes = [&](const ojson& root) -> bool {
        std::vector<const ojson*> q{ &root };
        while (!q.empty()) {
            const ojson* cur = q.back();
            q.pop_back();
            if (++copied_nodes > kMaxRefNodes) return false;
            if (cur->is_object()) {
                for (auto it = cur->begin(); it != cur->end(); ++it) q.push_back(&it.value());
            } else if (cur->is_array()) {
                for (const auto& c : *cur) q.push_back(&c);
            }
        }
        return true;
    };

    std::vector<std::pair<const ojson*, size_t>> st{ { &schema, 1 } };
    while (!st.empty()) {
        const auto [n, d] = st.back();
        st.pop_back();
        if (d > kMaxSchemaDepth) {
            if (err) *err = "the schema nests more than " + std::to_string(kMaxSchemaDepth) +
                            " levels deep";
            return false;
        }
        if (n->is_object()) {
            auto rit = n->find("$ref");
            if (rit != n->end() && rit->is_string()) {
                if (++total_refs > kMaxTotalRefs) {
                    if (err) *err = "the schema contains too many $ref entries";
                    return false;
                }
                const std::string& ref = rit->get_ref<const std::string&>();
                if (ref.size() >= 2 && ref[0] == '#' && ref[1] == '/') {
                    if (seen.insert(ref).second) {
                        if (seen.size() > kMaxDistinctRefs) {
                            if (err) *err = "the schema contains too many distinct $ref targets";
                            return false;
                        }
                        const ojson* target = &schema;
                        size_t pos = 2;
                        for (;;) {
                            const size_t slash = ref.find('/', pos);
                            const std::string sel =
                                slash == std::string::npos ? ref.substr(pos)
                                                           : ref.substr(pos, slash - pos);
                            if (target->is_object()) {
                                auto tit = target->find(sel);
                                if (tit == target->end()) {
                                    if (err) *err = "unresolved schema $ref: " + ref;
                                    return false;
                                }
                                target = &tit.value();
                            } else if (target->is_array()) {
                                if (sel.empty()) {
                                    if (err) *err = "unresolved schema $ref: " + ref;
                                    return false;
                                }
                                size_t idx = 0;
                                bool ok = true;
                                for (char ch : sel) {
                                    if (ch < '0' || ch > '9') { ok = false; break; }
                                    const size_t digit = (size_t)(ch - '0');
                                    if (idx > (~size_t(0) - digit) / 10) { ok = false; break; }
                                    idx = idx * 10 + digit;
                                    if (idx >= target->size()) { ok = false; break; }
                                }
                                if (!ok || idx >= target->size()) {
                                    if (err) *err = "unresolved schema $ref: " + ref;
                                    return false;
                                }
                                target = &(*target)[idx];
                            } else {
                                if (err) *err = "unresolved schema $ref: " + ref;
                                return false;
                            }
                            if (slash == std::string::npos) break;
                            pos = slash + 1;
                        }
                        if (!count_nodes(*target)) {
                            if (err) *err = "schema $ref expansion exceeds node limit";
                            return false;
                        }
                    }
                }
            } else {
                for (auto it = n->begin(); it != n->end(); ++it) st.push_back({ &it.value(), d + 1 });
            }
        } else if (n->is_array()) {
            for (const auto& c : *n) st.push_back({ &c, d + 1 });
        }
    }
    return true;
}

/* Two delimiters an automaton scanning for both cannot report in start order: one begins or
 * occurs inside the other. */
bool confusable(const std::string& a, const std::string& b) {
    return a.starts_with(b) || b.starts_with(a) || occurs_inside(a, b) || occurs_inside(b, a);
}

std::string show(const std::string& s) { return Json(s).dump(); }

int refuse(std::string* why, const std::string& s) {
    if (why) *why = s;
    return RAD_E_UNSUPPORTED;
}

/* A byte that begins a bare word or a JSON value, or is the object's own punctuation. */
bool object_byte(unsigned char c) {
    return c == 0 || std::isalnum(c) || is_ws(c) || std::strchr("-+._'\"{}[],:", (int)c) != nullptr;
}

/* A call that is itself a JSON object, `{"name": "NAME", "arguments": {...}}`: its own brace ends
 * it, and is looked for only once the argument object has closed. */
bool outer_brace_ends_call(const ChatFormat& f) {
    return f.name_prefix[0] == '{' && trim_ws(f.call_end) == "}";
}

/* Checks an argument object against how chatparse.cpp reads it. Where a key or value may begin,
 * the parser tells three literals apart by their first bytes: the dialect's string opener, and
 * the call's close and end (a reply that leaves its object unclosed writes them there). None may
 * begin another. A bare word ends at the object's punctuation or the call's close; one automaton
 * reports both in start order only if the close contains no punctuation. */
int object_check(const ChatFormat& f, std::string* why) {
    const std::string& so = f.object_string_open;
    const std::string& sc = f.object_string_close;
    if (so.empty() != sc.empty())
        return refuse(why, "object_string_open and object_string_close are set together or not "
                           "at all");
    if (!so.empty()) {
        if (trim_ws(so) != so || trim_ws(sc) != sc)
            return refuse(why, "an object string delimiter may not begin or end with "
                               "whitespace");
        if (object_byte((unsigned char)so[0]))
            return refuse(why, "object_string_open " + show(so) + " begins with a byte that also "
                               "begins a bare word, a JSON value or the object's punctuation");
    }
    std::vector<std::string> lits;
    if (!so.empty()) lits.push_back(so);
    const std::string cc = trim_ws(f.call_close), ce = trim_ws(f.call_end);
    for (const std::string* s : { &cc, &ce }) {
        if (s->empty()) continue;
        if (s == &ce && outer_brace_ends_call(f)) continue;
        for (char c : *s)
            if (std::strchr(",:{}[]\"", c))
                return refuse(why, "the call's close " + show(*s) + " holds " +
                                   show(std::string(1, c)) + ", which is the argument object's "
                                   "punctuation");
        if (std::find(lits.begin(), lits.end(), *s) == lits.end()) lits.push_back(*s);
        else if (!so.empty() && *s == so)
            return refuse(why, show(*s) + " both opens an object string and closes the call");
    }
    for (size_t i = 0; i < lits.size(); ++i)
        for (size_t j = i + 1; j < lits.size(); ++j)
            if (confusable(lits[i], lits[j]))
                return refuse(why, show(lits[i]) + " and " + show(lits[j]) + " cannot be told "
                                   "apart inside an argument object");
    return RAD_OK;
}

/* Content is scanned for a later reasoning opener, a stray close and the call openers in one
 * automaton, which reports them in start order only if none begins or occurs inside another. */
int reasoning_anywhere_check(const ChatFormat& f, std::string* why) {
    if (!f.reasoning_anywhere) return RAD_OK;
    std::vector<std::string> d = { trim_ws(f.reasoning_open), trim_ws(f.reasoning_close) };
    if (f.has_tools()) {
        if (!f.call_open.empty()) d.push_back(trim_ws(f.call_open));
        d.push_back(f.name_prefix);
    }
    for (size_t i = 0; i < d.size(); ++i)
        for (size_t j = i + 1; j < d.size(); ++j)
            if (confusable(d[i], d[j]))
                return refuse(why, show(d[i]) + " and " + show(d[j]) + " cannot be told apart in "
                                   "content, which a reasoning block may open anywhere in");
    return RAD_OK;
}

/* A message header is told from what follows it by the opener after it, so it may not be
 * confused with either opener, and the two openers not with each other. A call is the header
 * followed by anything else, so it is the call's opener. */
int message_open_check(const ChatFormat& f, std::string* why) {
    const std::string& m = f.message_open;
    if (m.empty()) return RAD_OK;
    if (trim_ws(m) != m) return refuse(why, "message_open may not begin or end with whitespace");
    const std::string ro = trim_ws(f.reasoning_open), co = f.content_open;
    if (ro.empty() && co.empty())
        return refuse(why, "message_open needs reasoning_open or content_open to follow it");
    for (const std::string* s : { &ro, &co })
        if (!s->empty() && confusable(m, *s))
            return refuse(why, "message_open " + show(m) + " and " + show(*s) + " cannot be told "
                               "apart");
    if (!ro.empty() && !co.empty() && confusable(ro, co))
        return refuse(why, "reasoning_open " + show(ro) + " and content_open " + show(co) +
                           " cannot be told apart after message_open");
    if (f.has_tools() && (f.name_prefix != m || !f.call_open.empty() || !f.section_open.empty()))
        return refuse(why, "with message_open, a call opens with it: name_prefix must be " +
                           show(m) + ", and call_open and section_open empty");
    /* The envelope is found where name_suffix ends, by the reader that also finds the header. */
    if (f.has_tools() && f.args_envelope() && confusable(m, f.name_suffix))
        return refuse(why, "message_open " + show(m) + " and name_suffix " + show(f.name_suffix) +
                           " cannot be told apart");
    return RAD_OK;
}

/* The answer's close is matched where the parser already looks for a reasoning close in content,
 * so it is read only as that close, in a format whose answer has a header and is scanned for it. */
int content_close_check(const ChatFormat& f, std::string* why) {
    const std::string& cc = f.content_close;
    if (cc.empty()) return RAD_OK;
    if (trim_ws(cc) != cc) return refuse(why, "content_close may not begin or end with whitespace");
    if (f.content_open.empty())
        return refuse(why, "content_close " + show(cc) + " needs content_open to open the answer");
    if (!f.reasoning_anywhere)
        return refuse(why, "content_close " + show(cc) + " needs reasoning_anywhere: only then is "
                           "the answer scanned for a close");
    if (cc != trim_ws(f.reasoning_close))
        return refuse(why, "content_close " + show(cc) + " other than reasoning_close " +
                           show(f.reasoning_close) + " is not read yet");
    return RAD_OK;
}

constexpr const char* kProbeValue = "RADIANCE_VALUE_PROBE";

/* A conversation that ends in `n` calls, each probe(arg=kProbeValue), as the template writes it. */
std::string render_probe_calls(const common_chat_template& tmpl, int n) {
    ojson call = { { "id", "call_0" }, { "type", "function" } };
    call["function"] = { { "name", "probe" }, { "arguments", { { "arg", kProbeValue } } } };
    ojson reply = { { "role", "assistant" }, { "content", "" } };
    reply["tool_calls"] = ojson::array();
    for (int i = 0; i < n; ++i) reply["tool_calls"].push_back(call);
    ojson params = { { "type", "object" } };
    params["properties"]["arg"]["type"] = "string";
    ojson tool = { { "type", "function" } };
    tool["function"] = { { "name", "probe" }, { "description", "probe" } };
    tool["function"]["parameters"] = params;
    template_params tp;
    tp.messages = ojson::array({ ojson{ { "role", "user" }, { "content", "hi" } }, reply });
    tp.tools = ojson::array({ tool });
    return autoparser::apply_template(tmpl, tp);
}

/* Does the template write an argument's value on lines of its own? Then one newline at each end
 * is the tags' (ChatFormat::value_newlines). A template that writes it flush against its tags
 * (`<arg_value>VALUE</arg_value>`) leaves those newlines to the value; reading them as the tags'
 * would drop a written file's last line break. A render that fails counts as own lines. */
bool value_on_own_lines(const common_chat_template& tmpl, const ChatFormat& c) {
    const std::string r = render_probe_calls(tmpl, 1);
    const std::string flush = c.arg_name_suffix + c.arg_value_prefix + kProbeValue +
                              c.arg_value_suffix;
    return r.find(flush) == std::string::npos;
}

std::string without_ws(std::string s) {
    s.erase(std::remove_if(s.begin(), s.end(), [](char c) { return is_ws((unsigned char)c); }),
            s.end());
    return s;
}

/* A call written as one JSON object, `{"name": "NAME", "arguments": {...}}` (Hermes and Qwen3
 * inside `<tool_call>` tags, Llama 3 with none), is a call of the object family: the text around
 * the name up to the arguments is its name tag, and the outer object's brace closes it. The
 * analysis finds the fields but not how they are spelled, and the grammar writes them as the
 * template does, so they are read from a rendered call. `c` has call_open and call_close; sets
 * the rest. Returns why not, or empty. */
std::string json_object_call(const common_chat_template& tmpl, ChatFormat* c) {
    static const std::string kName = "probe", kValue = kProbeValue;
    std::string r = render_probe_calls(tmpl, 1);
    const std::string shape = "the template writes each call as a JSON object other than "
                              "{\"name\": NAME, KEY: {arguments}}";
    const size_t v = r.rfind(kValue);
    const size_t n = v == std::string::npos ? v : r.rfind(kName, v);
    const size_t o = n == std::string::npos ? n : r.rfind('{', n);
    if (o == std::string::npos) return shape;
    const size_t a = r.find('{', n);
    if (a >= v) return shape;
    c->name_prefix = r.substr(o, n - o);
    c->name_suffix = r.substr(n + kName.size(), a - n - kName.size());
    const std::string key = without_ws(c->name_suffix);   /* `","KEY":` */
    if (without_ws(c->name_prefix) != "{\"name\":\"" || key.size() < 6 ||
        key.compare(0, 3, "\",\"") != 0 || key.compare(key.size() - 2, 2, "\":") != 0 ||
        key.substr(3, key.size() - 5).find_first_of("\"\\,:") != std::string::npos ||
        without_ws(r.substr(a, v - a)) != "{\"arg\":\"")
        return shape;
    size_t at = v + kValue.size();
    auto next = [&] {
        while (at < r.size() && is_ws((unsigned char)r[at])) ++at;
        return at < r.size() ? r[at++] : '\0';
    };
    if (next() != '"' || next() != '}' || next() != '}') return shape;
    c->call_end = "}";
    if (!c->call_open.empty()) {
        const char tail_ch = next();
        const size_t close_pos = tail_ch ? at - 1 : r.size();
        c->call_close = trim_ws(c->call_close);
        if (!trim_ws(r.substr(0, o)).ends_with(trim_ws(c->call_open)) ||
            close_pos + c->call_close.size() > r.size() ||
            r.compare(close_pos, c->call_close.size(), c->call_close) != 0)
            return "the template writes more than " + show(c->call_open) + " and " +
                   show(c->call_close) + " around a call";
        return {};
    }
    /* Without tags, calls must follow each other with nothing between them. A template that
     * takes one call at a time refuses two, or renders the first. */
    r = render_probe_calls(tmpl, 2);
    const size_t first_v = r.find(kValue);
    const size_t second = r.rfind(kValue);
    if (first_v == std::string::npos || second == std::string::npos || second <= first_v)
        return {};
    size_t first_end = first_v + kValue.size();
    auto next2 = [&] {
        while (first_end < r.size() && is_ws((unsigned char)r[first_end])) ++first_end;
        return first_end < r.size() ? r[first_end++] : '\0';
    };
    if (next2() != '"' || next2() != '}' || next2() != '}') return shape;
    const size_t n2 = r.rfind(kName, second);
    const size_t o2 = n2 == std::string::npos ? n2 : r.rfind('{', n2);
    if (o2 == std::string::npos || o2 < first_end) return shape;
    const std::string between = r.substr(first_end, o2 - first_end);
    if (!trim_ws(between).empty())
        return "the template writes " + show(between) + " between two calls";
    return {};
}

}  /* namespace */

/* ================================================================== validity */

int chat_format_check(const ChatFormat& f, std::string* why) {
    auto no = [why](const std::string& s) { return refuse(why, s); };

    if (!f.reasoning_open.empty() && f.reasoning_close.empty())
        return no("reasoning_open " + show(f.reasoning_open) + " has no reasoning_close");
    if (f.has_reasoning() && trim_ws(f.reasoning_close).empty())
        return no("reasoning_close is only whitespace");
    if ((uint32_t)f.reasoning_in_prompt > (uint32_t)ChatThink::Never)
        return no("reasoning_in_prompt is not a RAD_CHAT_THINK_* value");
    if ((uint32_t)f.args_form > (uint32_t)ChatArgs::Harmony)
        return no("args_form is not a RAD_CHAT_ARGS_* value");
    if (f.harmony())
        return RAD_OK;
    /* A block that opens later in the reply is found by its opener, in content. */
    if (f.reasoning_anywhere && (!f.has_reasoning() || trim_ws(f.reasoning_open).empty()))
        return no("reasoning_anywhere needs a reasoning block with an opener");
    {
        const int st = message_open_check(f, why);
        if (st < 0) return st;
    }
    {
        const int st = content_close_check(f, why);
        if (st < 0) return st;
    }

    if (!f.has_tools()) {
        if (!f.object_args_key.empty())
            return no("object_args_key describes a call's arguments but name_prefix is empty");
        for (const std::string* s : { &f.section_open, &f.section_close, &f.call_separator,
                                      &f.call_open, &f.call_close, &f.name_suffix, &f.call_end,
                                      &f.arg_prefix, &f.arg_name_suffix, &f.arg_value_prefix,
                                      &f.arg_json_value_prefix, &f.arg_value_suffix,
                                      &f.object_string_open, &f.object_string_close })
            if (!s->empty()) return no("tool-call delimiters are set but name_prefix is empty");
        if (f.object_args() || f.object_bare_keys)
            return no("an argument object is described but name_prefix is empty");
        if (!f.reasoning_breaks.empty()) return no("reasoning_breaks without tool calls");
        if (!f.triggers.empty()) return no("grammar triggers without tool calls");
        return reasoning_anywhere_check(f, why);
    }

    if (f.section_open.empty() != f.section_close.empty())
        return no("section_open and section_close must be set together");
    if (!f.call_channel_open.empty() || !f.call_channel_close.empty()) {
        if (f.call_channel_open.empty() || f.call_channel_close.empty())
            return no("call_channel_open and call_channel_close must be set together");
        if (f.section_open.empty())
            return no("call channels need a call section (section_open)");
        if (f.content_open.empty() || f.reasoning_close.size() <= f.content_open.size() ||
            f.reasoning_close.compare(f.reasoning_close.size() - f.content_open.size(),
                                      f.content_open.size(), f.content_open) != 0)
            return no("call channels need a reasoning_close that ends in content_open (the "
                      "boundary between messages is what precedes it)");
    }
    if (!f.section_open.empty()) {
        const std::string so = trim_ws(f.section_open), sc = trim_ws(f.section_close);
        if (so.empty() || sc.empty()) return no("section_open/section_close may not be whitespace");
        if (so != f.section_open || sc != f.section_close)
            return no("section_open/section_close must not have surrounding whitespace");
        if (confusable(so, sc))
            return no("section_open " + show(so) + " and section_close " + show(sc) +
                      " cannot be told apart");
        for (const std::string* d : { &f.reasoning_open, &f.reasoning_close, &f.call_open,
                                      &f.call_close, &f.name_prefix, &f.name_suffix,
                                      &f.call_end, &f.arg_prefix, &f.arg_name_suffix,
                                      &f.arg_value_prefix, &f.arg_value_suffix }) {
            const std::string td = trim_ws(*d);
            if (td.empty()) continue;
            if (confusable(so, td))
                return no("section_open " + show(so) + " overlaps delimiter " + show(*d));
            if (confusable(sc, td))
                return no("section_close " + show(sc) + " overlaps delimiter " + show(*d));
        }
    }
    if (!f.call_separator.empty())
        return no("a separator between calls (call_separator " + show(f.call_separator) +
                  ") is not read by the streaming parser; tagged calls separate on whitespace");
    if (f.call_open.empty() && !f.call_close.empty())
        return no("call_close without call_open");
    const bool object = f.object_args();
    if (object && !f.section_open.empty())
        return no("section-wrapped object arguments are not supported");
    /* Without a suffix the name ends at what follows it: the object's `{`, or a tagged call's
     * first argument or close. A suffix of nothing but whitespace is that same ending, written
     * out: the name stops at the whitespace (Ling 3.0's `<tool_call>NAME\n<arg_key>`), so the
     * reader treats it as a suffixless name, while the grammar still writes the template's
     * newline. The object family has no such terminator -- its `{` ends the name -- and keeps
     * the refusal. */
    const bool name_by_ws = !object && !f.name_suffix.empty() && trim_ws(f.name_suffix).empty();
    if (!f.name_suffix.empty() && !name_by_ws) {
        if (is_ws((unsigned char)f.name_suffix[0]))
            return no("name_suffix " + show(f.name_suffix) + " may not begin with whitespace");
    }
    if (!object) {
        if (f.call_end.empty()) return no("call_end is empty: a call must close with its own tag");
        if (f.arg_prefix.empty()) return no("arg_prefix is empty");
        if (trim_ws(f.arg_value_suffix).empty())
            return no(f.arg_value_suffix.empty() ? "arg_value_suffix is empty"
                                                 : "arg_value_suffix is only whitespace");
        if (f.arg_name_suffix.empty() && f.arg_value_prefix.empty())
            return no("nothing ends an argument name: arg_name_suffix and arg_value_prefix are "
                      "empty");
        if (f.name_suffix.empty() || name_by_ws) {
            /* The name runs to the first arg_prefix or call_end, written either with no suffix
             * or with the whitespace that ends it. A wrapped format also reads name_prefix
             * alone as a call, told from prose only by its closed name tag, and without a
             * suffix there is none. */
            if (!f.call_open.empty())
                return no("name_suffix is empty, which a tagged call allows only when name_prefix "
                          "opens it, and call_open is set");
            if (is_ws((unsigned char)f.arg_prefix[0]))
                return no("arg_prefix " + show(f.arg_prefix) + " may not begin with whitespace "
                          "when it is what ends the function name");
        }
        if (f.string_value != ChatValue::Raw && f.string_value != ChatValue::Cdata)
            return no("string_value must be RAD_CHAT_VALUE_RAW or RAD_CHAT_VALUE_CDATA");
        if ((uint32_t)f.other_value > (uint32_t)ChatValue::Json)
            return no("other_value is not a RAD_CHAT_VALUE_* value");
        if (!f.object_string_open.empty() || !f.object_string_close.empty() ||
            f.object_bare_keys || !f.object_args_key.empty())
            return no("the object_* fields describe an argument object, and args_form is "
                      "RAD_CHAT_ARGS_TAGGED");
        if (f.typed_tags()) {
            /* The two tags are told apart where the name ends: one may not begin the other. */
            if (f.arg_value_prefix.empty())
                return no("arg_json_value_prefix is set and arg_value_prefix, the string tag, is "
                          "empty");
            const std::string s = f.arg_name_suffix + f.arg_value_prefix;
            const std::string j = f.arg_name_suffix + f.arg_json_value_prefix;
            if (confusable(s, j))
                return no("arg_value_prefix " + show(f.arg_value_prefix) +
                          " and arg_json_value_prefix " + show(f.arg_json_value_prefix) +
                          " cannot be told apart");
            if (f.other_value != ChatValue::Json)
                return no("arg_json_value_prefix opens a JSON value, and other_value is not "
                          "RAD_CHAT_VALUE_JSON");
        }
    } else {
        for (const std::string* s : { &f.arg_prefix, &f.arg_name_suffix, &f.arg_value_prefix,
                                      &f.arg_json_value_prefix, &f.arg_value_suffix })
            if (!s->empty())
                return no("the arg_* fields describe tagged arguments, and args_form is "
                          "RAD_CHAT_ARGS_OBJECT");
        if (!f.call_end.empty() && trim_ws(f.call_end).empty())
            return no("call_end is only whitespace");
        if (!f.object_args_key.empty()) {
            /* The envelope is read as JSON, before the arguments' own reader sees them. */
            if (!f.object_string_open.empty() || f.object_bare_keys)
                return no("object_args_key reads a JSON envelope, and the object is written in a "
                          "dialect (object_string_open or object_bare_keys)");
            if (f.object_args_key.find_first_of("\"\\") != std::string::npos)
                return no("object_args_key " + show(f.object_args_key) + " holds a quote or a "
                          "backslash");
            if (f.name_suffix.empty())
                return no("object_args_key needs a name_suffix: the envelope begins after it");
        }
        const int st = object_check(f, why);
        if (st < 0) return st;
    }

    /* A wrapped format's content is scanned for the wrapper's core and for name_prefix alone,
     * which opens a call written without its wrapper; the two must not be confusable. */
    if (!f.call_open.empty()) {
        const std::string co = trim_ws(f.call_open);
        if (co.empty()) return no("call_open is only whitespace");
        if (confusable(co, f.name_prefix))
            return no("call_open " + show(f.call_open) + " and name_prefix " +
                      show(f.name_prefix) + " cannot be told apart");
    }
    const std::string opener = f.call_open.empty() ? f.name_prefix : f.call_open;
    const std::string section_opener = trim_ws(f.section_open);
    for (const std::string& b : f.reasoning_breaks)
        if (b != opener && (section_opener.empty() || b != section_opener))
            return no("reasoning break " + show(b) + " is not a call or section opener");
    if (!f.reasoning_breaks.empty() && !f.has_reasoning())
        return no("reasoning_breaks without a reasoning block");
    for (const std::string& t : f.triggers)
        if (t.empty()) return no("an empty grammar trigger");

    /* Delimiters scanned together must be reported in start order, which an automaton does only
     * when no delimiter occurs inside another. */
    if (f.has_reasoning()) {
        const std::string close = trim_ws(f.reasoning_close);
        for (const std::string& b : f.reasoning_breaks)
            if (confusable(close, b))
                return no("reasoning break " + show(b) + " overlaps reasoning_close " +
                          show(close));
    }
    if (!object) {
        /* Inside a call the next tag is an argument or the close. The close also matches by its
         * trimmed core, since a reply that strays from the format may drop its whitespace. */
        const std::string end = trim_ws(f.call_end);
        if (end.empty()) return no("call_end is only whitespace");
        for (const std::string* e : { &f.call_end, &end })
            if (confusable(f.arg_prefix, *e))
                return no("arg_prefix " + show(f.arg_prefix) + " and call_end " +
                          show(f.call_end) + " cannot be told apart");
    }
    return reasoning_anywhere_check(f, why);
}

/* ================================================================== the plugin's declaration */

int chat_format_from_abi(const RadChatFormat* in, ChatFormat* out, std::string* why) {
    if (!in || !out) {
        if (why) *why = "no format";
        return RAD_E_INVAL;
    }
    if (in->struct_size < offsetof(RadChatFormat, name) + sizeof(in->name)) {
        if (why) *why = "struct_size " + std::to_string(in->struct_size) + " is too small";
        return RAD_E_INVAL;
    }
    RadChatFormat c;
    std::memset(&c, 0, sizeof c);
    std::memcpy(&c, in, std::min<size_t>(in->struct_size, sizeof c));

    auto s = [](const char* p) { return p ? std::string(p) : std::string(); };
    auto list = [](const char* const* v, uint32_t n, std::vector<std::string>* o) {
        o->clear();
        for (uint32_t i = 0; v && i < n; ++i)
            if (v[i]) o->emplace_back(v[i]);
    };

    ChatFormat f;
    f.name            = s(c.name);
    f.reasoning_open  = s(c.reasoning_open);
    f.reasoning_close = s(c.reasoning_close);
    list(c.reasoning_breaks, c.n_reasoning_breaks, &f.reasoning_breaks);
    f.reasoning_in_prompt = (ChatThink)c.reasoning_in_prompt;
    f.section_open    = s(c.section_open);
    f.section_close   = s(c.section_close);
    f.call_separator  = s(c.call_separator);
    f.call_open       = s(c.call_open);
    f.call_close      = s(c.call_close);
    f.name_prefix     = s(c.name_prefix);
    f.name_suffix     = s(c.name_suffix);
    f.call_end        = s(c.call_end);
    f.arg_prefix      = s(c.arg_prefix);
    f.arg_name_suffix = s(c.arg_name_suffix);
    f.arg_value_prefix = s(c.arg_value_prefix);
    f.arg_value_suffix = s(c.arg_value_suffix);
    f.string_value    = (ChatValue)c.string_value;
    f.other_value     = (ChatValue)c.other_value;
    f.value_newlines  = c.value_newlines != 0;
    list(c.triggers, c.n_triggers, &f.triggers);
    f.args_form       = (ChatArgs)c.args_form;
    f.object_string_open  = s(c.object_string_open);
    f.object_string_close = s(c.object_string_close);
    f.object_bare_keys    = c.object_bare_keys != 0;
    f.reasoning_anywhere  = c.reasoning_anywhere != 0;
    f.arg_json_value_prefix = s(c.arg_json_value_prefix);
    f.content_open        = s(c.content_open);
    f.object_args_key     = s(c.object_args_key);
    f.message_open        = s(c.message_open);
    f.content_close       = s(c.content_close);
    f.call_channel_open   = s(c.call_channel_open);
    f.call_channel_close  = s(c.call_channel_close);
    *out = std::move(f);
    return RAD_OK;
}

/* ================================================================== the template's format */

int chat_format_from_template(const std::string& jinja, const std::string& bos,
                              const std::string& eos, ChatFormat* out,
                              std::string* tools_refused, std::string* why) {
    std::string refused_unused, why_unused;
    if (!tools_refused) tools_refused = &refused_unused;
    if (!why) why = &why_unused;
    tools_refused->clear();
    const std::string src = jinja.empty() ? std::string(ChatTemplate::chatml_source()) : jinja;

    ChatFormat f;
    f.name = "template";
    try {
        common_chat_template tmpl(src, bos, eos);

        /* A template llama.cpp reads with a hand-written handler is one the analysis never
         * describes, and its markers would be read as if it had. */
        autoparser::generation_params probe;
        probe.messages = ojson::array({ ojson{ { "role", "user" }, { "content", "hi" } } });
        probe.add_generation_prompt = true;
        if (common_chat_try_specialized_template(tmpl, src, probe)) {
            *why = "the chat template is one llama.cpp reads with a hand-written handler, whose "
                   "reply format the template analysis does not describe";
            return RAD_E_UNSUPPORTED;
        }

        autoparser::autoparser a;
        a.analyze_template(tmpl);

        if (a.reasoning.mode != autoparser::reasoning_mode::NONE && !a.reasoning.end.empty()) {
            f.reasoning_open  = a.reasoning.start;
            f.reasoning_close = a.reasoning.end;
        }
        if (a.content.mode != autoparser::content_mode::PLAIN) {
            *why = "the template wraps its answer in content markers, which the streaming parser "
                   "does not read";
            return RAD_E_UNSUPPORTED;
        }

        const auto& t = a.tools;
        const bool calls = t.format.mode != autoparser::tool_format::NONE &&
                           a.jinja_caps.supports_tool_calls;
        std::string refuse;
        const bool json_calls = calls && t.format.mode == autoparser::tool_format::JSON_NATIVE;
        if (calls) {
            if (json_calls && t.format.tools_array_wrapped)
                refuse = "the template writes its calls as a JSON array";
            else if (json_calls && !t.format.section_start.empty())
                refuse = "the template writes its calls, each a JSON object, in one section " +
                         show(t.format.section_start);
            else if (json_calls && !t.format.id_field.empty())
                refuse = "the template writes a call id";
            else if (t.format.mode == autoparser::tool_format::TAG_WITH_JSON)
                refuse = "the template writes a call's arguments as one JSON object inside a tag";
            else if (t.call_id.pos != autoparser::call_id_position::NONE)
                refuse = "the template writes a call id";
            else if (!t.arguments.start.empty() || !t.arguments.end.empty())
                refuse = "the template wraps a call's arguments in " + show(t.arguments.start) +
                         " .. " + show(t.arguments.end);
            else if (!t.arguments.separator.empty())
                refuse = "the template separates arguments with " + show(t.arguments.separator);
        }
        if (calls && refuse.empty()) {
            ChatFormat c = f;
            c.section_open     = t.format.section_start;
            c.section_close    = t.format.section_end;
            c.call_open        = t.format.per_call_start;
            c.call_close       = t.format.per_call_end;
            c.name_prefix      = t.function.name_prefix;
            c.name_suffix      = t.function.name_suffix;
            c.call_end         = t.function.close;
            c.arg_prefix       = t.arguments.name_prefix;
            c.arg_name_suffix  = t.arguments.name_suffix;
            c.arg_value_prefix = t.arguments.value_prefix;
            c.arg_value_suffix = t.arguments.value_suffix;
            if (json_calls) {
                c.args_form = ChatArgs::Object;
                refuse = json_object_call(tmpl, &c);
            }
            /* A name the per-call opener itself opens, with no tag of its own around it
             * (GLM's `<tool_call>NAME<arg_key>`): the opener is the name's prefix and the
             * per-call close the call's own, so the name ends at the first argument or close. */
            if (c.name_prefix.empty() && !c.call_open.empty() && c.call_end.empty()) {
                c.name_prefix = c.call_open;
                c.call_end    = c.call_close;
                c.call_open.clear();
                c.call_close.clear();
            }
            c.string_value     = ChatValue::Cdata;
            c.other_value      = ChatValue::Json;
            c.value_newlines   = !json_calls && value_on_own_lines(tmpl, c);
            /* The section or per-call opener both triggers the lazy grammar and ends an
             * unclosed reasoning block. A format with neither gets no grammar and no break,
             * since its calls open with the name prefix, which a model also writes in prose. */
            const std::string& marker = !t.format.section_start.empty() ? t.format.section_start
                                                                         : t.format.per_call_start;
            if (!marker.empty()) {
                c.triggers.push_back(marker);
                if (c.has_reasoning()) c.reasoning_breaks.push_back(marker);
            }
            if (refuse.empty()) {
                std::string bad;
                if (chat_format_check(c, &bad) == RAD_OK) f = std::move(c);
                else refuse = bad;
            }
        }
        if (!refuse.empty()) *tools_refused = refuse;
    } catch (const std::exception& e) {
        *why = std::string("the chat template could not be analysed: ") + e.what();
        return RAD_E_FORMAT;
    }
    *out = std::move(f);
    return RAD_OK;
}

std::string chat_format_describe(const ChatFormat& f) {
    std::string s = f.name + ":";
    if (f.harmony()) {
        s += " harmony channels (analysis, commentary, final; functions.* JSON tool calls)";
        return s;
    }
    if (f.has_reasoning())
        s += " reasoning " + show(f.reasoning_open) + ".." + show(f.reasoning_close) +
             (f.reasoning_anywhere ? " anywhere" : "");
    else
        s += " no reasoning";
    if (!f.content_open.empty())
        s += "; content " + show(f.content_open) +
             (f.content_close.empty() ? std::string() : ".." + show(f.content_close));
    if (!f.message_open.empty()) s += "; messages open with " + show(f.message_open);
    if (f.has_tools() && !f.section_open.empty())
        s += "; section " + show(f.section_open) + ".." + show(f.section_close);
    if (f.has_tools() && !f.call_channel_open.empty())
        s += "; each call its own message " + show(f.call_channel_open) + "NAME" +
             show(f.call_channel_close);
    if (f.has_tools() && f.object_args()) {
        s += "; calls " + show(f.call_open) + show(f.name_prefix) + "NAME" + show(f.name_suffix) +
             " {OBJECT";
        if (!f.object_string_open.empty())
            s += ", strings " + show(f.object_string_open) + ".." + show(f.object_string_close);
        if (f.object_bare_keys) s += ", bare keys";
        s += "}";
        if (f.args_envelope())
            s += " in the envelope {\"name\":NAME,\"" + f.object_args_key + "\":OBJECT}";
        s += " " + show(f.call_end) + show(f.call_close);
    } else if (f.has_tools()) {
        s += "; calls " + show(f.call_open) + show(f.name_prefix) + "NAME" + show(f.name_suffix) +
             " " + show(f.arg_prefix) + "ARG" + show(f.arg_name_suffix) + show(f.arg_value_prefix) +
             (f.typed_tags() ? "|" + show(f.arg_json_value_prefix) : std::string()) +
             "VALUE" + show(f.arg_value_suffix) + " " + show(f.call_end) + show(f.call_close);
    }
    if (f.has_tools()) {
        if (!f.triggers.empty()) {
            s += "; grammar on";
            for (const std::string& t : f.triggers) s += " " + show(t);
        } else {
            s += "; no grammar triggers (a required or named tool_choice still constrains the reply)";
        }
    } else {
        s += "; no tool calls";
    }
    return s;
}

std::vector<std::string> chat_format_markers(const ChatFormat& f) {
    if (f.harmony()) {
        /* Preserve the channel and message framing tokens so the Harmony parser sees them.
         * Intentionally omit `<|call|>` and `<|return|>` so they remain EOG stop tokens. */
        return { "<|start|>", "<|channel|>", "<|constrain|>", "<|message|>", "<|end|>" };
    }
    std::vector<std::string> out;
    for (const std::string* s : { &f.reasoning_open, &f.reasoning_close, &f.content_open,
                                  &f.section_open,
                                  &f.section_close, &f.call_open, &f.call_close, &f.name_prefix,
                                  &f.name_suffix, &f.call_end, &f.arg_prefix, &f.arg_name_suffix,
                                  &f.arg_value_prefix, &f.arg_json_value_prefix,
                                  &f.arg_value_suffix, &f.object_string_open,
                                  &f.object_string_close, &f.message_open,
                                  &f.content_close, &f.call_channel_open,
                                  &f.call_channel_close }) {
        const std::string t = trim_ws(*s);
        if (!t.empty() && std::find(out.begin(), out.end(), t) == out.end()) out.push_back(t);
    }
    return out;
}

/* ================================================================== grammar
 *
 * The grammar is an expression tree rendered by the vendored PEG-to-GBNF rules, so a
 * template-derived format yields the same text as the vendored generator. Sequences and
 * alternations flatten as they are built. Parentheses go around a sequence or alternation inside
 * a sequence, an alternation inside an alternation, and a repeated sequence or alternation. */
namespace {

struct G {
    enum K : uint8_t { Eps, Lit, Seq, Alt, Rep, Leaf, Wrap } k = Eps;
    std::string s;               /* Lit: the text; Leaf: rendered GBNF */
    std::vector<G> kids;
    int min = 0, max = -1;
};

G eps() { return G{}; }
G lit(const std::string& s) { G g; g.k = G::Lit; g.s = s; return g; }
G leaf(const std::string& s) { G g; g.k = G::Leaf; g.s = s; return g; }
G space() { return leaf("space"); }
G rule_ref(const std::string& name) { return leaf(name); }

/* A tag or atomic around a node: renders and parenthesises as the node, but an enclosing
 * sequence does not flatten into it. */
G wrap(G inner) { G g; g.k = G::Wrap; g.kids.push_back(std::move(inner)); return g; }

/* A sequence or alternation of `parts`, a part of the same kind spliced in flat. */
G flat(G::K k, std::vector<G> parts) {
    G g; g.k = k;
    for (G& p : parts) {
        if (p.k == k) for (G& c : p.kids) g.kids.push_back(std::move(c));
        else g.kids.push_back(std::move(p));
    }
    return g;
}
G seq(std::vector<G> parts) { return flat(G::Seq, std::move(parts)); }
G alt(std::vector<G> parts) { return flat(G::Alt, std::move(parts)); }
G rep(G child, int min, int max) {
    G g; g.k = G::Rep; g.min = min; g.max = max; g.kids.push_back(std::move(child)); return g;
}
G opt(G child) { return rep(std::move(child), 0, 1); }

const G& effective(const G& g) { return g.k == G::Wrap ? effective(g.kids[0]) : g; }

std::string render(const G& g);

std::string render_rep_suffix(int min, int max) {
    if (min == 0 && max == 1) return "?";
    if (min == 0 && max == -1) return "*";
    if (min == 1 && max == -1) return "+";
    if (max == -1) return "{" + std::to_string(min) + ",}";
    if (min == max) return min == 1 ? "" : "{" + std::to_string(min) + "}";
    return "{" + std::to_string(min) + "," + std::to_string(max) + "}";
}

std::string render(const G& g) {
    switch (g.k) {
    case G::Eps: return "";
    case G::Lit: return gbnf_format_literal(g.s);
    case G::Leaf: return g.s;
    case G::Wrap: return render(g.kids[0]);
    case G::Seq: {
        std::string s;
        for (const G& c : g.kids) {
            const std::string r = render(c);
            if (r.empty()) continue;
            if (!s.empty()) s += " ";
            const G& e = effective(c);
            if (e.k == G::Seq || e.k == G::Alt) s += "(" + r + ")";
            else s += r;
        }
        return s;
    }
    case G::Alt: {
        std::string s;
        for (const G& c : g.kids) {
            if (!s.empty()) s += " | ";
            const std::string r = render(c);
            if (effective(c).k == G::Alt) s += "(" + r + ")";
            else s += r;
        }
        return s;
    }
    case G::Rep: {
        std::string r = render(g.kids[0]);
        const G& e = effective(g.kids[0]);
        if (e.k == G::Seq || e.k == G::Alt) r = "(" + r + ")";
        return r + render_rep_suffix(g.min, g.max);
    }
    }
    return "";
}

/* A character in a GBNF class, escaped as the vendored generator escapes it. */
std::string class_char(uint32_t c) {
    if (c == '-' || c == ']' || c == '[' || c == '\\') return std::string("\\") + (char)c;
    if (c == '\n') return "\\n";
    if (c == '\t') return "\\t";
    if (c == '\r') return "\\r";
    if (c >= 0x20 && c <= 0x7E) return std::string(1, (char)c);
    static const char* hex = "0123456789ABCDEF";
    const int digits = c <= 0xFF ? 2 : c <= 0xFFFF ? 4 : 8;
    std::string s = digits == 2 ? "\\x" : digits == 4 ? "\\u" : "\\U";
    for (int i = digits - 1; i >= 0; --i) s += hex[(c >> (4 * i)) & 15];
    return s;
}

std::vector<uint32_t> codepoints(const std::string& s) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char)s[i];
        uint32_t cp = c;
        size_t   n = 1;
        if (c >= 0xF0)      { cp = c & 0x07; n = 4; }
        else if (c >= 0xE0) { cp = c & 0x0F; n = 3; }
        else if (c >= 0xC0) { cp = c & 0x1F; n = 2; }
        if (i + n > s.size()) break;
        for (size_t k = 1; k < n; ++k) cp = (cp << 6) | ((unsigned char)s[i + k] & 0x3F);
        out.push_back(cp);
        i += n;
    }
    return out;
}

std::string utf8(const std::vector<uint32_t>& cps) {
    std::string s;
    for (uint32_t c : cps) {
        if (c < 0x80) s += (char)c;
        else if (c < 0x800) { s += (char)(0xC0 | (c >> 6)); s += (char)(0x80 | (c & 0x3F)); }
        else if (c < 0x10000) {
            s += (char)(0xE0 | (c >> 12)); s += (char)(0x80 | ((c >> 6) & 0x3F));
            s += (char)(0x80 | (c & 0x3F));
        } else {
            s += (char)(0xF0 | (c >> 18)); s += (char)(0x80 | ((c >> 12) & 0x3F));
            s += (char)(0x80 | ((c >> 6) & 0x3F)); s += (char)(0x80 | (c & 0x3F));
        }
    }
    return s;
}

/* "Any text not containing one of these", as a repetition over the trie of the delimiters:
 * for each proper prefix, that prefix followed by a character that does not continue it. */
std::string until_pattern(const std::vector<std::string>& delims) {
    if (delims.empty()) return ".*";
    struct Node { std::map<uint32_t, size_t> kids; bool word = false; };
    std::vector<Node> t(1);
    for (const std::string& d : delims) {
        size_t cur = 0;
        for (uint32_t c : codepoints(d)) {
            auto it = t[cur].kids.find(c);
            if (it == t[cur].kids.end()) {
                t.emplace_back();
                t[cur].kids[c] = t.size() - 1;
                cur = t.size() - 1;
            } else {
                cur = it->second;
            }
        }
        t[cur].word = true;
    }
    std::string pattern;
    std::vector<uint32_t> prefix;
    std::function<void(size_t)> walk = [&](size_t n) {
        if (!t[n].word && !t[n].kids.empty()) {
            std::string cls;
            for (const auto& kv : t[n].kids) cls += class_char(kv.first);
            if (!pattern.empty()) pattern += " | ";
            if (!prefix.empty()) pattern += gbnf_format_literal(utf8(prefix)) + " [^" + cls + "]";
            else pattern += "[^" + cls + "]";
        }
        for (const auto& kv : t[n].kids) {
            prefix.push_back(kv.first);
            walk(kv.second);
            prefix.pop_back();
        }
    };
    walk(0);
    return "(" + pattern + ")*";
}

/* The generic JSON rules the vendored generator emits whenever a schema types an argument or
 * document. Nothing references them (the schema's own rules constrain), but they are emitted so
 * the output compares byte for byte with the vendored grammar. */
void add_json_rules(const common_grammar_builder& b, uint8_t mask = COMMON_SCHEMA_TYPE_ALL) {
    static constexpr const char* kJsonBool   = "(\"true\" | \"false\") space";
    static constexpr const char* kJsonNull   = "\"null\" space";
    static constexpr const char* kJsonNumber =
        "\"-\"? (\"0\" | [1-9] [0-9]*) (\".\" [0-9]+)? ((\"e\" | \"E\") [+-]? [0-9]+)? space";
    /* json-object and json-array reference json-value, which pulls in every json-* rule. */
    const bool structured =
        mask == COMMON_SCHEMA_TYPE_ALL ||
        (mask & (COMMON_SCHEMA_TYPE_OBJECT | COMMON_SCHEMA_TYPE_ARRAY)) != 0;
    if (structured) {
        b.add_rule("json-array", "\"[\" space (\"]\" | json-value (\",\" space json-value)* space "
                                 "\"]\") space");
        b.add_rule("json-bool", kJsonBool);
        b.add_rule("json-null", kJsonNull);
        b.add_rule("json-number", kJsonNumber);
        b.add_rule("json-object", "\"{\" space (\"}\" | json-string space \":\" space json-value "
                                  "(space \",\" space json-string space \":\" space json-value)* "
                                  "space \"}\") space");
        b.add_rule("json-string", "\"\\\"\" ( [^\"\\\\] | \"\\\\\" ( [\"\\\\/ bfnrt] | \"u\" "
                                  "[0-9a-fA-F]{4} ) )* \"\\\"\" space");
        b.add_rule("json-value", "json-object | json-array | json-string | json-number | json-bool | "
                                 "json-null");
        return;
    }
    if (mask & COMMON_SCHEMA_TYPE_BOOLEAN) b.add_rule("json-bool", kJsonBool);
    if (mask & COMMON_SCHEMA_TYPE_NULL)    b.add_rule("json-null", kJsonNull);
    if (mask & COMMON_SCHEMA_TYPE_NUMBER)  b.add_rule("json-number", kJsonNumber);
    /* COMMON_SCHEMA_TYPE_INTEGER alone adds no named rule: the vendored generator writes it inline. */
}

/* The object family's argument object in its dialect: JSON, or strings between the declared
 * delimiters and bare keys. Like llama.cpp's Gemma 4 grammar, it fixes the syntax and leaves
 * values unconstrained, since a tool's schema describes JSON and the dialect is not JSON.
 * Whitespace is allowed only after a separator and inside the brackets. */
void add_object_rules(const common_grammar_builder& b, const ChatFormat& f) {
    const std::string& so = f.object_string_open;
    if (!so.empty())
        b.add_rule("obj-string", gbnf_format_literal(so) + " " +
                                 until_pattern({ f.object_string_close }) + " " +
                                 gbnf_format_literal(f.object_string_close));
    else
        b.add_rule("obj-string", "\"\\\"\" ( [^\"\\\\\\x00-\\x1F] | \"\\\\\" ( [\"\\\\/bfnrt] | "
                                 "\"u\" [0-9a-fA-F]{4} ) )* \"\\\"\"");
    b.add_rule("obj-number", "\"-\"? (\"0\" | [1-9] [0-9]*) (\".\" [0-9]+)? ([eE] [+-]? [0-9]+)?");
    /* A dialect with its own strings also admits Python-quoted `'...'` values, which Gemma 4
     * writes for arguments it was given as JSON. Without this the model takes the next allowed
     * token, `-`, and the string becomes a number. The parser reads the quoted text verbatim
     * except for an escaped quote. */
    const char* sq = so.empty() ? "" : " | obj-sqstring";
    if (!so.empty()) b.add_rule("obj-sqstring", "\"'\" ( [^'\\\\] | \"\\\\\" [^\\x00] )* \"'\"");
    b.add_rule("obj-value", std::string("obj-object | obj-array | obj-string") + sq +
                            " | obj-number | \"true\" | \"false\" | \"null\"");
    b.add_rule("obj-array", "\"[\" space (\"]\" | obj-value (\",\" space obj-value)* space "
                            "\"]\")");
    if (f.object_bare_keys) {
        /* A bare key: no whitespace, no punctuation, and not the string opener's first byte. */
        std::string cls = "[^ \\t\\n\\r:,{}\\[\\]\"";
        if (!so.empty()) cls += class_char((unsigned char)so[0]);
        cls += "]+";
        b.add_rule("obj-key", cls + " | obj-string");
    } else {
        b.add_rule("obj-key", "obj-string");
    }
    b.add_rule("obj-member", "obj-key \":\" space obj-value");
    b.add_rule("obj-object", "\"{\" space (\"}\" | obj-member (\",\" space obj-member)* space "
                             "\"}\")");
}

G optspace(const std::string& tag) {
    size_t a = 0, b = tag.size();
    while (a < b && is_ws((unsigned char)tag[a])) ++a;
    while (b > a && is_ws((unsigned char)tag[b - 1])) --b;
    std::vector<G> parts{ eps() };
    for (size_t i = 0; i < a; ++i) parts.push_back(opt(lit(std::string(1, tag[i]))));
    parts.push_back(lit(tag.substr(a, b - a)));
    for (size_t i = b; i < tag.size(); ++i) parts.push_back(opt(lit(std::string(1, tag[i]))));
    return seq(std::move(parts));
}

/* The reasoning block as the vendored generator builds it. */
G reasoning_expr(const ChatFormat& f, const std::vector<std::string>& breaks) {
    const std::string end = trim_ws(f.reasoning_close);
    if (!breaks.empty()) {
        std::vector<std::string> stops{ end };
        stops.insert(stops.end(), breaks.begin(), breaks.end());
        G unclosed = seq({ wrap(leaf(until_pattern(stops))), eps() });
        G closed = seq({ wrap(leaf(until_pattern({ end }))), optspace(f.reasoning_close) });
        if (!f.reasoning_open.empty())
            return opt(alt({ seq({ optspace(f.reasoning_open), unclosed }),
                             seq({ optspace(f.reasoning_open), closed }) }));
        return opt(alt({ unclosed, closed }));
    }
    if (!f.reasoning_open.empty())
        return opt(seq({ optspace(f.reasoning_open), wrap(leaf(until_pattern({ end }))),
                         optspace(f.reasoning_close) }));
    return opt(seq({ wrap(leaf(until_pattern({ end }))), optspace(f.reasoning_close) }));
}

}  /* namespace */

bool chat_function_tool(const ojson& tool) {
    return tool.is_object() && tool.contains("type") && tool.at("type") == "function" &&
           tool.contains("function");
}

int chat_format_grammar(const ChatFormat& f, const ChatGrammarRequest& req, ChatGrammar* out,
                        std::string* why) {
    *out = ChatGrammar{};
    const ojson none;
    const ojson& tools = req.tools ? *req.tools : none;
    const bool has_tools = f.has_tools() && tools.is_array() && !tools.empty();
    const bool has_rf = req.json_schema && req.json_schema->is_object() && !req.json_schema->empty();
    if (req.require_call && (has_rf || !has_tools)) {
        if (why)
            *why = has_rf ? "a required tool call and a response format cannot both be the "
                            "whole reply"
                          : "a tool call is required, but there are no tools this format can call";
        return RAD_E_INVAL;
    }
    if (has_tools) {
        for (const auto& tool : tools) {
            if (!chat_function_tool(tool)) continue;
            const auto& fn = tool.at("function");
            if (fn.contains("parameters") && !validate_schema_refs(fn.at("parameters"), why))
                return RAD_E_INVAL;
        }
    }
    if (has_rf && !validate_schema_refs(*req.json_schema, why)) return RAD_E_INVAL;
    auto resolve_all_refs = [&](const common_grammar_builder& b) {
        for (const auto& tool : tools) {
            if (!chat_function_tool(tool)) continue;
            const auto& fn = tool.at("function");
            auto schema = fn.contains("parameters") ? fn.at("parameters") : ojson::object();
            b.resolve_refs(schema);
        }
        if (has_rf) {
            auto schema = *req.json_schema;
            b.resolve_refs(schema);
        }
    };
    if (f.harmony()) {
        if (!has_rf && !req.require_call) return RAD_OK;
        try {
            if (!has_rf) {
                bool any_tool = false;
                for (const auto& tool : tools) {
                    if (!chat_function_tool(tool)) continue;
                    const auto& fn = tool.at("function");
                    const std::string name = fn.at("name");
                    if (!req.only_tool.empty() && name != req.only_tool) continue;
                    any_tool = true;
                    break;
                }
                if (!any_tool) {
                    out->text.clear();
                    if (why)
                        *why = req.only_tool.empty()
                                   ? "a tool call is required, but there are no callable tools"
                                   : "the requested tool '" + req.only_tool +
                                         "' is not among the declared tools";
                    return RAD_E_INVAL;
                }
            }
            out->text = build_grammar([&](const common_grammar_builder& b) {
                resolve_all_refs(b);
                add_json_rules(b);
                G until_end = leaf(until_pattern({ "<|end|>" }));
                G analysis = seq({ lit("<|channel|>analysis<|message|>"), until_end, lit("<|end|>"),
                                   lit("<|start|>assistant") });
                G prefix = rep(analysis, 0, -1);
                G constraint = opt(alt({ seq({ opt(lit(" ")), lit("<|constrain|>json") }),
                                         lit(" json") }));
                if (has_rf) {
                    b.add_rule("response-format",
                               b.add_schema("response-format-schema", *req.json_schema));
                    G final_rf = seq({ lit("<|channel|>final"), constraint, lit("<|message|>"),
                                       rule_ref("response-format") });
                    b.add_rule("root", render(seq({ prefix, final_rf })));
                    return;
                }
                std::vector<G> choices;
                G chan = seq({ lit("<|channel|>"), alt({ lit("commentary"), lit("analysis") }) });
                for (const auto& tool : tools) {
                    if (!chat_function_tool(tool)) continue;
                    const auto& fn = tool.at("function");
                    const std::string name = fn.at("name");
                    if (!req.only_tool.empty() && name != req.only_tool) continue;
                    auto params = fn.contains("parameters") ? fn.at("parameters") : ojson::object();
                    const std::string sch = b.add_schema("tool-" + name + "-schema", params);
                    G fn_to = lit(" to=functions." + name);
                    G hdr_role = seq({ fn_to, chan, constraint, lit("<|message|>") });
                    G hdr_chan = seq({ chan, fn_to, constraint, lit("<|message|>") });
                    G call = seq({ alt({ hdr_role, hdr_chan }), leaf(sch) });
                    choices.push_back(rule_ref(b.add_rule("tool-" + name, render(call))));
                }
                if (choices.empty()) throw std::runtime_error("no callable tools match the request");
                b.add_rule("root", render(seq({ prefix, alt(std::move(choices)) })));
            });
        } catch (const std::exception& e) {
            out->text.clear();
            if (why) *why = std::string("the request's schema cannot be constrained: ") + e.what();
            return RAD_E_INVAL;
        }
        out->lazy = false;
        return RAD_OK;
    }
    /* Unconstrained: no response format, no call required, and no trigger to arm a lazy call
     * grammar. A format without triggers (a plugin that runs unconstrained, or a template whose
     * calls open with a bare name) still gets the whole-reply grammar when tool_choice requires a
     * call or names a tool, or when tools are declared on a call-channel format (call_channel_open
     * with no lazy triggers): that grammar is active from the first token (non-lazy), so nothing
     * has to find a trigger in the model's text, and tool channels and invoke names stay bound to
     * declared tools. */
    const bool auto_channels = has_tools && !has_rf && !req.require_call &&
                               !f.call_channel_open.empty() && f.triggers.empty();
    if (!has_rf && !req.require_call && !(has_tools && !f.triggers.empty()) && !auto_channels)
        return RAD_OK;

    const std::string opener = f.call_open.empty() ? f.name_prefix : f.call_open;
    std::vector<std::string> breaks;
    if (has_tools && req.extract_reasoning && f.has_reasoning()) breaks = f.reasoning_breaks;

    try {
        out->text = build_grammar([&](const common_grammar_builder& b) {
            resolve_all_refs(b);

            auto prompt_prefix = [&]() {
                std::string gp = req.generation_prompt;
                if (f.has_reasoning() && !f.reasoning_open.empty()) {
                    const std::string open = f.message_open + f.reasoning_open;
                    const size_t at = gp.find(open);
                    if (at != std::string::npos) gp = gp.substr(0, at);
                }
                return gp;
            };
            /* A grammar that is the whole reply starts where the generation prompt does, so the
             * prompt's assistant prefix and the reasoning block come first. */
            auto whole_reply = [&]() {
                const std::string gp = prompt_prefix();
                std::vector<G> root{ gp.empty() ? eps() : lit(gp), space() };
                /* A reasoning block's message opens with the format's message header. */
                ChatFormat rf = f;
                if (!f.message_open.empty() && !f.reasoning_open.empty())
                    rf.reasoning_open = f.message_open + f.reasoning_open;
                if (f.has_reasoning() && req.extract_reasoning) root.push_back(reasoning_expr(rf, breaks));
                root.push_back(space());
                return root;
            };
            if (has_rf) {
                /* The whole reply: what follows the generation prompt, the reasoning block, and
                 * the document, fenced or not. */
                b.add_rule("response-format", b.add_schema("response-format-schema",
                                                           *req.json_schema));
                add_json_rules(b);
                std::vector<G> root = whole_reply();
                root.push_back(alt({ seq({ lit("```json"), space(), rule_ref("response-format"), space(),
                                           lit("```") }),
                                     rule_ref("response-format") }));
                b.add_rule("root", render(seq(std::move(root))));
                return;
            }

            /* The lazy call grammar: only what follows a trigger. */
            std::vector<std::string> name_ends;
            if (!f.arg_name_suffix.empty()) {
                name_ends.push_back(f.arg_name_suffix);
            } else {
                name_ends.push_back(f.arg_value_prefix);
                if (f.typed_tags()) name_ends.push_back(f.arg_json_value_prefix);
            }
            /* A text value: to its suffix, or, where values sit on lines of their own (Qwen's
             * format) and the request takes several calls, over any suffix too (value-text,
             * below). With one call allowed, a value that could run on over its suffix could
             * also take in a second call as text, which that grammar exists to refuse. A forced
             * call (required, or a named function) is the same: a value read on over its
             * suffix could take in a call to another tool, prose, or the answer's channel,
             * and end at a later call's closer, so the grammar would admit what it exists to
             * refuse and the parser would read it back as such. */
            /* A named function is one call, as the harmony grammar above makes every forced
             * call: the client asked for that call, and a model steered off the tool it meant
             * to call otherwise repeats the named one (Muse Glimmer, named get_time and asked
             * for the weather, called it for up to a dozen made-up time zones). */
            const bool parallel = req.parallel_tool_calls && req.only_tool.empty();
            const bool widen = f.value_newlines && parallel && !req.require_call && !auto_channels;
            const std::string value_text = widen ? "value-text" : "until-suffix";
            std::vector<G> choices;
            std::vector<std::string> names;   /* the tools a call may name, in order */
            uint8_t json_rules = COMMON_SCHEMA_TYPE_NONE;
            for (const auto& tool : tools) {
                if (!chat_function_tool(tool)) continue;
                const auto& fn = tool.at("function");
                const std::string name = fn.at("name");
                if (!req.only_tool.empty() && name != req.only_tool) continue;
                names.push_back(name);
                if (f.object_args()) {
                    /* The name, then the object; the object's own closing brace may be all
                     * that ends the call. */
                    G open = wrap(seq({ lit(f.name_prefix), wrap(lit(name)), lit(f.name_suffix) }));
                    /* An envelope names the call again and holds the object under its key,
                     * written compactly as the template writes it. */
                    G args = rule_ref("obj-object");
                    if (f.args_envelope())
                        args = seq({ lit("{\"name\":" + Json(name).dump() + ",\"" +
                                         f.object_args_key + "\":"),
                                     rule_ref("obj-object"), lit("}") });
                    G func = f.call_end.empty()
                                 ? seq({ open, args })
                                 : seq({ open, args, space(), wrap(lit(f.call_end)) });
                    choices.push_back(rule_ref(b.add_rule("tool-" + name, render(func))));
                    continue;
                }
                auto params = fn.contains("parameters") ? fn.at("parameters") : ojson::object();
                const auto properties = params.contains("properties") ? params.at("properties")
                                                                     : ojson::object();
                std::set<std::string> required;
                if (params.contains("required")) params.at("required").get_to(required);
                common_schema_info info;
                info.resolve_refs(params);

                std::vector<G> req_arms, opt_arms;
                for (const auto& [pname, pschema] : properties.items()) {
                    /* An optional argument no value satisfies (`false`, or the `not` of an
                     * always-true schema, e.g. Arktype or TypeBox `never`) gets no arm; a model
                     * that writes it reaches the undeclared arm, matching the template path. A
                     * required one goes through the schema and is refused there by name. */
                    if (!required.count(pname) && info.unsatisfiable(pschema)) continue;
                    const uint8_t types = f.other_value == ChatValue::Json
                                              ? info.allowed_types(pschema)
                                              : uint8_t(COMMON_SCHEMA_TYPE_STRING);
                    const bool can_string = (types & COMMON_SCHEMA_TYPE_STRING) != 0;
                    const uint8_t non_string = types & ~COMMON_SCHEMA_TYPE_STRING;
                    G open_arg = wrap(seq({ lit(f.arg_prefix), wrap(lit(pname)),
                                            lit(f.arg_name_suffix) }));
                    G arm;
                    if (f.other_value != ChatValue::Json ||
                        (can_string && non_string == COMMON_SCHEMA_TYPE_NONE)) {
                        arm = wrap(seq({ open_arg, lit(f.arg_value_prefix),
                                         wrap(rule_ref(value_text)),
                                         wrap(lit(f.arg_value_suffix)) }));
                    } else {
                        const std::string sch = b.add_schema(
                            "tool-" + name + "-arg-" + pname + "-schema", pschema);
                        G json_val = alt({ seq({ wrap(leaf(sch)), space() }),
                                           wrap(rule_ref(value_text)) });
                        if (!can_string || types == COMMON_SCHEMA_TYPE_ALL) {
                            json_rules = COMMON_SCHEMA_TYPE_ALL;
                            const std::string& vprefix = f.typed_tags() ? f.arg_json_value_prefix
                                                                        : f.arg_value_prefix;
                            arm = wrap(seq({ open_arg, lit(vprefix), json_val,
                                             wrap(lit(f.arg_value_suffix)) }));
                        } else if (f.typed_tags()) {
                            json_rules = COMMON_SCHEMA_TYPE_ALL;
                            /* A mixed union under typed tags may carry either tag: the string tag
                             * for raw text, or the JSON tag for a typed value. */
                            G str_branch = seq({ lit(f.arg_value_prefix),
                                                 wrap(rule_ref(value_text)) });
                            G json_branch = seq({ lit(f.arg_json_value_prefix), json_val });
                            arm = wrap(seq({ open_arg, alt({ str_branch, json_branch }),
                                             wrap(lit(f.arg_value_suffix)) }));
                        } else {
                            json_rules |= (non_string & (COMMON_SCHEMA_TYPE_OBJECT |
                                                         COMMON_SCHEMA_TYPE_ARRAY))
                                              ? uint8_t(COMMON_SCHEMA_TYPE_ALL)
                                              : non_string;
                            arm = wrap(seq({ open_arg, lit(f.arg_value_prefix), json_val,
                                             wrap(lit(f.arg_value_suffix)) }));
                        }
                    }
                    /* The builder numbers a name taken by a different rule (tools or arguments
                     * whose names differ only in punctuation), so every reference uses the name
                     * it returns. */
                    const std::string rule =
                        b.add_rule("tool-" + name + "-arg-" + pname, render(arm));
                    (required.count(pname) ? req_arms : opt_arms).push_back(rule_ref(rule));
                }
                std::vector<G> any = req_arms;
                any.insert(any.end(), opt_arms.begin(), opt_arms.end());
                /* The generic arm for an undeclared name; not emitted for a tool that declares
                 * no parameters, since it takes no arguments. */
                if (!any.empty()) {
                    G tag = f.typed_tags() ? alt({ lit(f.arg_value_prefix),
                                                   lit(f.arg_json_value_prefix) })
                                           : lit(f.arg_value_prefix);
                    G arm = wrap(seq({ wrap(seq({ lit(f.arg_prefix),
                                                  wrap(leaf(until_pattern(name_ends))),
                                                  lit(f.arg_name_suffix) })),
                                       tag, wrap(rule_ref(value_text)),
                                       wrap(lit(f.arg_value_suffix)) }));
                    const std::string rule =
                        b.add_rule("tool-" + name + "-arg-undeclared", render(arm));
                    any.push_back(rule_ref(rule));
                }
                G any_arg = alt(any);
                G args = eps();
                if (!req_arms.empty()) args = seq({ any_arg, rep(seq({ space(), any_arg }), 0, -1) });
                else if (!opt_arms.empty()) args = seq({ eps(), rep(seq({ space(), any_arg }), 0, -1) });

                /* Without a suffix the name ends where its arguments or close begin. */
                G open = wrap(seq({ lit(f.name_prefix), wrap(lit(name)),
                                    f.name_suffix.empty() ? eps() : lit(f.name_suffix) }));
                G func = seq({ open, eps(), space(), args, space(), wrap(lit(f.call_end)) });
                choices.push_back(rule_ref(b.add_rule("tool-" + name, render(func))));
            }
            if (choices.empty()) {
                if (!req.only_tool.empty())
                    throw std::invalid_argument("no tool named \"" + req.only_tool + "\" to call");
                if (req.require_call)
                    throw std::invalid_argument("tool_choice requires a tool call, but no function tools were declared");
                return;
            }
            if (json_rules != COMMON_SCHEMA_TYPE_NONE) add_json_rules(b, json_rules);
            if (f.object_args()) {
                add_object_rules(b, f);
            } else {
                std::string value = until_pattern({ f.arg_value_suffix });
                if (f.string_value == ChatValue::Cdata && f.value_newlines) {
                    const bool separator =
                        f.arg_value_suffix.front() != '\n' &&
                        f.arg_value_suffix.compare(0, 2, "\r\n") != 0;
                    value = "(\"<![CDATA[\" " + until_pattern({ "]]>" }) +
                            " \"]]>\"" + (separator ? " (\"\\r\\n\" | \"\\n\")?" : "") +
                            ") | (" + value + ")";
                }
                b.add_rule("until-suffix", value);
                /* A text value may hold its own suffix: a file written through a tool can quote
                 * the format (a chat template, a parser's tests, XML with the same tag). The
                 * grammar admits both readings of each suffix, so the model is never steered out
                 * of such a value into calls it did not mean; the parser decides by what follows
                 * (chatparse.cpp, St::ValClose). This is where the grammar differs from the
                 * vendored one. */
                if (widen)
                    b.add_rule("value-text", "until-suffix (" +
                                                 gbnf_format_literal(f.arg_value_suffix) +
                                                 " until-suffix)*");
            }

            G choice = alt(choices);
            G calls;
            if (!f.call_open.empty()) {
                G wrapped = seq({ lit(f.call_open), space(), choice, space(), lit(f.call_close) });
                calls = parallel
                            ? seq({ wrapped, rep(seq({ space(), wrapped }), 0, -1), space() })
                            : seq({ wrapped, space() });
            } else {
                /* Section-wrapped dialects contain only calls and whitespace. In particular,
                 * inter-call prose must not consume a section close and admit later calls. */
                G next = f.section_open.empty()
                             ? seq({ space(), opt(wrap(leaf(until_pattern({ opener })))), choice })
                             : seq({ space(), choice });
                calls = parallel
                            ? seq({ choice, rep(next, 0, -1), space() })
                            : seq({ choice, space() });
            }
            if (!f.section_open.empty())
                calls = seq({ lit(f.section_open), space(), calls, space(), lit(f.section_close) });
            /* Calls that are messages of their own, in a reply that must call or on a call-channel
             * format under tool_choice "auto": each tool call runs on a declared tool's channel
             * header followed by its call section, and for parallel calls more of the same, one
             * message each. */
            const bool channels = (req.require_call || auto_channels) && !f.call_channel_open.empty();
            std::string boundary;
            if (channels) {
                boundary = f.reasoning_close.substr(0, f.reasoning_close.size() -
                                                           f.content_open.size());
                /* Pair each tool's channel header with its own invoke rule so a declared channel
                 * header cannot smuggle a different tool's invoke body. */
                std::vector<G> paired;
                paired.reserve(names.size());
                for (size_t i = 0; i < names.size(); ++i) {
                    G body = choices[i];
                    if (!f.call_open.empty())
                        body = seq({ lit(f.call_open), space(), body, space(), lit(f.call_close) });
                    if (!f.section_open.empty())
                        body = seq({ lit(f.section_open), space(), body, space(),
                                     lit(f.section_close) });
                    paired.push_back(seq({ lit(f.call_channel_open + names[i] + f.call_channel_close),
                                           space(), body }));
                }
                const G one_msg = alt(paired);
                calls = parallel
                            ? seq({ one_msg,
                                    rep(seq({ space(), lit(boundary), one_msg }), 0, -1) })
                            : one_msg;
            }
            b.add_rule("tool-call", render(calls));
            if (req.require_call) {
                /* Nothing after the calls: a complete grammar admits only the end of the turn,
                 * so the reply stops at the last call's closer. */
                std::vector<G> root;
                if (channels) {
                    const std::string gp = prompt_prefix();
                    root = { gp.empty() ? eps() : lit(gp), space() };
                    if (f.has_reasoning() && req.extract_reasoning && !f.reasoning_open.empty())
                        root.push_back(opt(seq({ optspace(f.reasoning_open),
                                                 wrap(leaf(until_pattern({ boundary }))),
                                                 lit(boundary) })));
                } else {
                    root = whole_reply();
                }
                root.push_back(rule_ref("tool-call"));
                b.add_rule("root", render(seq(std::move(root))));
            } else if (auto_channels) {
                /* Whole-reply non-lazy grammar for call-channel formats under tool_choice "auto":
                 * optional reasoning / commentary channels followed by either an unconstrained
                 * user reply on content_open or declared tool call(s) on their own channels. */
                const std::string gp = prompt_prefix();
                std::vector<G> root{ gp.empty() ? eps() : lit(gp), space() };
                std::vector<G> pre_heads;
                if (!f.reasoning_open.empty()) pre_heads.push_back(optspace(f.reasoning_open));
                const std::string commentary =
                    f.call_channel_open + "commentary" + f.call_channel_close;
                if (commentary != f.reasoning_open && commentary != f.content_open)
                    pre_heads.push_back(optspace(commentary));
                if (!pre_heads.empty()) {
                    G pre_msg = seq({ alt(std::move(pre_heads)),
                                      wrap(leaf(until_pattern({ boundary }))),
                                      lit(boundary), space() });
                    root.push_back(rep(pre_msg, 0, -1));
                }
                G user_reply = seq({ optspace(f.content_open),
                                     wrap(leaf(until_pattern({ boundary }))) });
                root.push_back(alt({ user_reply, rule_ref("tool-call") }));
                b.add_rule("root", render(seq(std::move(root))));
            } else {
                b.add_rule("root", "tool-call");
            }
        });
    } catch (const std::exception& e) {
        if (why) *why = e.what();
        return RAD_E_INVAL;
    }
    out->lazy = !has_rf && !req.require_call && !auto_channels;
    if (out->lazy) out->trigger_words = f.triggers;
    return RAD_OK;
}

}  /* namespace rad */
