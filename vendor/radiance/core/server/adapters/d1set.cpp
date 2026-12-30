/* d1set.cpp -- d1-2B's prompt, packing and answers (d1set.h).
 *
 * Every prompt string below is d1's own, from prompt.py in the model's repository: the user turn,
 * the state block, the question blocks, the option codes and their fallback pool, the yes/no
 * spellings and the estimate's text. That text is Liquid AI's, under the LFM Open License v1.0
 * (core/server/adapters/LICENSE.lfm, and NOTICE). This file is a C++ rewrite of prompt.py's,
 * attention.py's, runner.py's, api.py's, calibration.py's and grid.py's logic, modified from them,
 * with their strings kept as they are.
 */
#include "d1set.h"

#include "systemone.h"
#include "text/utf8_unicode.h"
#include "util/json.h"

#include <rad_d1set.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace rad {
namespace server {

namespace {

const char* const kImStart = "<|im_start|>";
const char* const kImEnd   = "<|im_end|>";
const char* const kBreak   = "\xE2\x80\x8B";   /* U+200B, prompt.py's BREAK */

/* Python's str() of a JSON scalar as an f-string writes it: None, True and False spelled as
 * Python spells them. */
std::string py_str(const json& v) {
    if (v.is_string()) return v.get<std::string>();
    if (v.is_null()) return "None";
    if (v.is_boolean()) return v.get<bool>() ? "True" : "False";
    return v.dump();
}

/* Python truthiness of a JSON value: `x or y`. */
bool truthy(const json& v) {
    if (v.is_null()) return false;
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_string()) return !v.get<std::string>().empty();
    if (v.is_number_integer()) return v.get<int64_t>() != 0;
    if (v.is_number()) return v.get<double>() != 0.0;
    return !v.empty();
}

bool is_num(const json& v) { return v.is_number() && !v.is_boolean(); }

std::vector<int32_t> enc(const ITokenizer& tok, const std::string& text) {
    return tok.encode(text, /*add_special=*/false, /*parse_special=*/true);
}

/* prompt.py _ids: the distinct single-token encodings among `texts`, in order. */
std::vector<int32_t> single_ids(const ITokenizer& tok, const std::vector<std::string>& texts) {
    std::vector<int32_t> out;
    for (const std::string& t : texts) {
        const std::vector<int32_t> e = enc(tok, t);
        if (e.size() == 1 && std::find(out.begin(), out.end(), e[0]) == out.end())
            out.push_back(e[0]);
    }
    return out;
}

/* prompt.py option_codes. */
std::vector<std::string> option_codes(const std::vector<std::string>& labels, int scheme) {
    std::vector<std::string> labs;
    bool letters = !labels.empty();
    for (const std::string& l : labels) {
        labs.push_back(utf8_trim_unicode(l));
        letters = letters && utf8_is_single_letter(labs.back());
    }
    if (letters) return labs;
    std::vector<std::string> out;
    for (size_t i = 0; i < labs.size(); ++i) {
        if (labs.size() <= 26) {
            out.emplace_back(1, (char)('A' + i));
        } else if (scheme == 2 && i < 26 + 26 * 26) {
            if (i < 26) out.emplace_back(1, (char)('A' + i));
            else out.push_back(std::string{ (char)('A' + (i - 26) / 26), (char)('A' + (i - 26) % 26) });
        } else {
            char b[32];
            std::snprintf(b, sizeof b, "%02zu", i);
            out.push_back(b);
        }
    }
    return out;
}

/* prompt.py aliases: every label's distinct single-token code, (code, id). Empty when the pool
 * runs out. */
std::vector<std::pair<std::string, int32_t>> aliases(const ITokenizer& tok,
                                                     const std::vector<std::string>& labels,
                                                     int scheme) {
    std::vector<std::pair<std::string, int32_t>> out;
    std::unordered_set<int32_t> used;
    auto take = [&](const std::string& raw) {
        const std::vector<int32_t> e = enc(tok, raw);
        if (e.size() != 1 || used.count(e[0])) return false;
        out.emplace_back(raw, e[0]);
        used.insert(e[0]);
        return true;
    };
    for (const std::string& code : option_codes(labels, scheme)) {
        if (take(code)) continue;
        bool got = false;
        for (const std::string& raw : d1_fallback_pool())
            if (take(raw)) { got = true; break; }
        if (!got) return {};
    }
    return out;
}

/* calibration.py bucket. */
std::string bucket(const std::string& kind, size_t k) {
    if (kind == "noul") return "noul";
    if (kind == "score") return "score:" + std::to_string(k);
    if (k <= 3) return "choice:small";
    if (k <= 8) return "choice:mid";
    if (k <= 26) return "choice:large";
    return "choice:inventory";
}

double temperature_of(const D1SetSettings& s, const std::string& kind, size_t k) {
    auto it = s.temperatures.find(bucket(kind, k));
    return it != s.temperatures.end() && is_num(*it) ? it->get<double>() : s.default_temperature;
}

/* calibration.py through: increasing (raw, calibrated) knots, linear between, flat past them. */
double through(double v, const json* knots) {
    if (!knots || !knots->is_array() || knots->empty()) return v;
    std::vector<std::pair<double, double>> k;
    for (const json& p : *knots) k.emplace_back(p[0].get<double>(), p[1].get<double>());
    size_t i = 0;
    while (i < k.size() && k[i].first < v) ++i;      /* bisect_left */
    if (i == 0) return k[0].second;
    if (i == k.size()) return k.back().second;
    const auto [a, pa] = k[i - 1];
    const auto [b, pb] = k[i];
    return pa + (v - a) * (pb - pa) / (b - a);
}

const json* table(const D1SetSettings& s, const std::string& name) {
    auto it = s.tables.find(name);
    return it == s.tables.end() ? nullptr : &*it;
}

/* calibration.py level: the table read backwards. */
double level(const D1SetSettings& s, const std::string& name, double share) {
    const json* t = table(s, name);
    if (!t || !t->is_array() || t->empty()) return share;
    json rev = json::array();
    for (const json& p : *t) rev.push_back(json::array({ p[1], p[0] }));
    return through(share, &rev);
}

/* A code slot from its options' forms: the distinct ids, and each option's forms among them. */
D1Slot code_slot(const std::vector<std::vector<int32_t>>& groups, double temperature) {
    D1Slot s;
    s.temperature = temperature;
    for (const auto& g : groups) {
        std::vector<size_t> f;
        for (int32_t id : g) {
            size_t at = std::find(s.cands.begin(), s.cands.end(), id) - s.cands.begin();
            if (at == s.cands.size()) s.cands.push_back(id);
            f.push_back(at);
        }
        s.forms.push_back(std::move(f));
    }
    return s;
}

bool noul_groups(const ITokenizer& tok, std::vector<std::vector<int32_t>>* g) {
    *g = { single_ids(tok, { "yes", "Yes", "YES" }), single_ids(tok, { "no", "No", "NO" }) };
    return !(*g)[0].empty() && !(*g)[1].empty();
}

/* Python's round(): half to even. */
double py_round(double x) { return std::nearbyint(x); }

bool isclose(double a, double b, double abs_tol = 0.0) {
    return std::fabs(a - b) <= std::max(1e-9 * std::max(std::fabs(a), std::fabs(b)), abs_tol);
}

/* grid.py Grid.values. */
std::vector<double> grid_values(double low, double high, int64_t size) {
    const double step = (high - low) / (double)(size - 1);
    std::vector<double> v;
    for (int64_t i = 0; i + 1 < size; ++i) v.push_back(low + (double)i * step);
    v.push_back(high);
    return v;
}

/* prompt.py number_ids at scale 1: each value as the tokenizer writes it, plain and after a space;
 * empty when a value is no integer or takes more than one token. */
std::vector<std::vector<int32_t>> number_groups(const ITokenizer& tok, const std::vector<double>& vals) {
    std::vector<std::vector<int32_t>> out;
    for (double v : vals) {
        const double n = py_round(v);
        if (!isclose(n, v, 1e-6)) return {};
        char b[64];
        std::snprintf(b, sizeof b, "%.0f", n);
        const std::string s = b;
        std::vector<int32_t> g = single_ids(tok, { s, " " + s });
        if (g.empty() || enc(tok, s).size() != 1) return {};
        out.push_back(std::move(g));
    }
    return out;
}

/* One question: checked as check_question and as_question check it, its block, suffix and slots. */
int build_question(const std::string& name, const json& q, const ITokenizer& tok,
                   const D1SetSettings& s, D1Question* out, ApiError* err) {
    const std::string path = "questions." + name;
    auto bad = [&](const std::string& why) { *err = err_bad(path, why); return RAD_E_INVAL; };
    if (!q.is_object())
        return bad("a question is an object such as {\"type\": \"noul\", \"instructions\": \"Is it "
                   "urgent?\"}");
    const json kind = q.contains("type") ? q.at("type") : json();
    const json said = q.contains("instructions") ? q.at("instructions") : json();
    const json criteria = q.contains("criteria") ? q.at("criteria") : json();
    static const char* const kTypes[] = { "noul", "choice", "score", "text", "number", "date",
                                          "box", "boxes" };
    bool known = false;
    for (const char* t : kTypes) known = known || (kind.is_string() && kind.get<std::string>() == t);
    if (!known)
        return bad("\"type\" is one of noul, choice, score, text, number, date, box, boxes, not " +
                   kind.dump());
    out->name = name;
    out->type = kind.get<std::string>();
    if (said.is_object() && said.contains("type"))
        return *err = err_not_implemented("spoken instructions (a media item): this server reads "
                                          "text only"),
               RAD_E_UNSUPPORTED;
    if (!said.is_string() || blank_text(said.get<std::string>()))
        return bad("\"instructions\" is the question as text");
    const std::string instr = said.get<std::string>();
    const std::string& t = out->type;
    if (t == "choice") {
        if (!criteria.is_object() || criteria.empty())
            return bad("a choice's \"criteria\" names the options: {\"billing\": \"Charges and "
                       "refunds\", \"shipping\": \"Delivery\"}" +
                       std::string(criteria.is_array() ? "; a list of levels is a score" : ""));
    }
    if (t == "score") {
        bool ok = criteria.is_array() && criteria.size() >= 2 && criteria.size() <= 10;
        for (size_t i = 0; ok && i < criteria.size(); ++i) ok = criteria[i].is_string();
        if (!ok)
            return bad("a score's \"criteria\" lists 2 to 10 levels, lowest first: [\"Can wait\", "
                       "\"Today\", \"Now\"]");
    }
    if (t == "noul" && !criteria.is_null() && !criteria.is_object())
        return bad("a noul's \"criteria\", when given, is {\"true\": \"what yes means\", \"false\": "
                   "\"what no means\"}");
    const bool multiple = q.contains("multiple") && truthy(q.at("multiple"));
    if (multiple && t != "choice")
        return bad("\"multiple\" belongs to a choice: {\"type\": \"choice\", \"multiple\": true, "
                   "\"criteria\": {...}}");
    if (q.contains("max"))
        return bad("\"max\" belongs to boxes, which this server does not read");
    if (q.contains("step") && !q.contains("range"))
        return bad("\"step\" needs a \"range\": {\"type\": \"number\", \"range\": [0, 10], \"step\": 1}");
    if (q.contains("range")) {
        const json& r = q.at("range");
        if (t != "number" || !r.is_array() || r.size() != 2 || !is_num(r[0]) || !is_num(r[1]))
            return bad("an estimate is {\"type\": \"number\", \"range\": [low, high]}, with an "
                       "optional \"step\"");
    }
    if (t == "box" || t == "boxes")
        return *err = err_not_implemented("box questions read a picture through d1's vision "
                                          "tower, which this server does not serve"),
               RAD_E_UNSUPPORTED;
    if ((t == "text" || t == "date" || t == "number") && !q.contains("range"))
        return *err = err_not_implemented("a read of a span (text, number or date without a "
                                          "range) is not served yet"),
               RAD_E_UNSUPPORTED;

    const json unit = q.contains("unit") ? q.at("unit") : json();
    out->multiple = multiple;
    auto check_temp = [&](double temp) -> bool {
        if (temp > 0.0 && std::isfinite(temp)) return true;
        *err = err_internal("d1set: calibration temperature must be positive and finite");
        return false;
    };
    std::string block;
    std::vector<std::string> marks;   /* marked slots' names, in order */
    if (t == "number") {                                    /* an estimate (as_question) */
        const double low = q.at("range")[0].get<double>(), high = q.at("range")[1].get<double>();
        const json stepj = q.contains("step") ? q.at("step") : json();
        if (!stepj.is_null() && !is_num(stepj)) return bad("\"step\" is a number above 0");
        const bool has_step = !stepj.is_null();
        const double step = has_step ? stepj.get<double>() : 0.0;
        if (!(low < high) || !std::isfinite(high - low) ||
            (has_step && !(step > 0 && std::isfinite(step) &&
                           std::isfinite((high - low) / step) &&
                           isclose((high - low) / step, py_round((high - low) / step))))) {
            char b[160];
            std::snprintf(b, sizeof b, "an estimate's range runs low to high and its step, above 0, "
                                       "divides it: not [%s, %s] in steps of %s",
                          q.at("range")[0].dump().c_str(), q.at("range")[1].dump().c_str(),
                          has_step ? stepj.dump().c_str() : "None");
            return bad(b);
        }
        const double n_steps = has_step ? py_round((high - low) / step) : 127.0;
        const int64_t size = (n_steps >= 127.0) ? 128 : (int64_t)n_steps + 1;
        if (size < 2) return bad("an estimate's grid needs two values or more");
        out->values = grid_values(low, high, size);
        out->unit = unit;
        const std::string u = unit.is_null() ? "" : " " + py_str(unit);
        const double gstep = (high - low) / (double)(size - 1);
        std::vector<std::vector<int32_t>> groups = s.numbers ? number_groups(tok, out->values)
                                                             : std::vector<std::vector<int32_t>>{};
        if (!groups.empty()) {
            block = instr + "\n\nEstimate from " + d1set_fmt_g(low) + " to " + d1set_fmt_g(high) + u +
                    ", in steps of " + d1set_fmt_g(gstep) + ". Reply with the number only.";
        } else {                                                      /* grid_question */
            std::vector<std::string> codes;
            if (size <= 10) {
                for (int64_t i = 0; i < size; ++i) {
                    codes.push_back(std::to_string(i));
                    std::vector<int32_t> g = single_ids(tok, { codes.back() });
                    if (g.empty()) return *err = err_not_implemented("no single-token digit"), RAD_E_UNSUPPORTED;
                    groups.push_back(std::move(g));
                }
            } else {
                std::vector<std::string> labels;
                for (int64_t i = 0; i < size; ++i) labels.push_back(std::to_string(i));
                for (const auto& [code, tid] : aliases(tok, labels, s.codes)) {
                    codes.push_back(code);
                    std::vector<int32_t> g{ tid };
                    for (int32_t i : single_ids(tok, { " " + code }))
                        if (i != tid) g.push_back(i);
                    groups.push_back(std::move(g));
                }
                if ((int64_t)codes.size() != size)
                    return *err = err_not_implemented("no single-token alias left for the grid"),
                           RAD_E_UNSUPPORTED;
            }
            block = instr + "\n\nEstimate from " + d1set_fmt_g(low) + " to " + d1set_fmt_g(high) + u +
                    " on " + std::to_string(size) + " equally spaced values, step " +
                    d1set_fmt_g(gstep) + ": " + codes.front() + " is " + d1set_fmt_g(low) + ", " +
                    codes.back() + " is " + d1set_fmt_g(high) + ". Reply with the code only.";
        }
        out->slots.push_back(code_slot(groups, 1.0));                  /* typed: untempered */
    } else if (t == "choice") {
        for (const auto& kv : criteria.items()) out->names.push_back(kv.key());
        if (multiple) {
            if ((int64_t)criteria.size() > RAD_D1SET_MAX_SLOTS)
                return bad("a multiple-choice question has at most " +
                           std::to_string(RAD_D1SET_MAX_SLOTS) + " options");
            std::string lines;
            std::vector<std::vector<int32_t>> yn;
            if (!noul_groups(tok, &yn))
                return *err = err_not_implemented("this vocabulary has no single-token yes or no"),
                       RAD_E_UNSUPPORTED;
            for (const auto& kv : criteria.items()) {
                const std::string jn = json(kv.key()).dump(-1, ' ', false, json::error_handler_t::replace);
                lines += (lines.empty() ? "" : "\n") + jn + ": " +
                         (truthy(kv.value()) ? py_str(kv.value()) : kv.key());
                marks.push_back(jn);
                out->slots.push_back(code_slot(yn, 1.0));             /* typed: untempered */
            }
            block = instr + "\n\nOptions:\n" + lines + "\n\nReply with yes or no for each option.";
        } else {
            const auto al = aliases(tok, out->names, s.codes);
            if (al.size() != out->names.size())
                return bad("more options than this vocabulary has distinct single-token codes for");
            std::string lines;
            std::vector<std::vector<int32_t>> groups;
            size_t i = 0;
            for (const auto& kv : criteria.items()) {
                const auto& [code, tid] = al[i++];
                std::string text;
                if (truthy(kv.value())) text = py_str(kv.value());
                else {
                    text = kv.key();
                    std::replace(text.begin(), text.end(), '_', ' ');
                }
                lines += (lines.empty() ? "" : "\n") + code + " " + text;
                std::vector<int32_t> g{ tid };
                for (int32_t id : single_ids(tok, { " " + code }))
                    if (id != tid) g.push_back(id);
                groups.push_back(std::move(g));
            }
            block = instr + "\n\nOptions:\n" + lines + "\n\nReply with the option code only.";
            const double temp = temperature_of(s, "choice", groups.size());
            if (!check_temp(temp)) return RAD_E_STATE;
            out->slots.push_back(code_slot(groups, temp));
        }
    } else if (t == "noul") {
        block = instr;
        if (criteria.is_object() && !criteria.empty())
            block += "\nYes: " + py_str(criteria.contains("true") ? criteria.at("true") : json()) +
                     "\nNo: " + py_str(criteria.contains("false") ? criteria.at("false") : json());
        block += "\n\nReply with yes or no only.";
        std::vector<std::vector<int32_t>> yn;
        if (!noul_groups(tok, &yn))
            return *err = err_not_implemented("this vocabulary has no single-token yes or no"),
                   RAD_E_UNSUPPORTED;
        const double temp = temperature_of(s, "noul", 2);
        if (!check_temp(temp)) return RAD_E_STATE;
        out->slots.push_back(code_slot(yn, temp));
    } else {                                                            /* score */
        std::string legend;
        std::vector<std::vector<int32_t>> groups;
        for (size_t i = 0; i < criteria.size(); ++i) {
            out->names.push_back(criteria[i].get<std::string>());
            legend += (i ? "\n" : "") + std::to_string(i) + " " + out->names.back();
            std::vector<int32_t> g = single_ids(tok, { std::to_string(i) });
            if (g.empty()) return *err = err_not_implemented("no single-token digit"), RAD_E_UNSUPPORTED;
            groups.push_back(std::move(g));
        }
        block = instr + "\n\n" + legend + "\n\nReply with a single digit 0-" +
                std::to_string(criteria.size() - 1) + " only.";
        const double temp = temperature_of(s, "score", groups.size());
        if (!check_temp(temp)) return RAD_E_STATE;
        out->slots.push_back(code_slot(groups, temp));
    }

    /* suffix_layout / marked_suffix */
    std::string text = d1set_plain(s.specials, block) + kImEnd + "\n" + kImStart + "assistant\n" + s.lead;
    if (marks.empty()) {
        out->suffix = text;
        out->offsets = { 0 };
        return RAD_OK;
    }
    std::vector<size_t> ends;   /* byte just past each marker's colon */
    for (size_t i = 0; i < marks.size(); ++i) {
        text += (i ? "\n" : "") + d1set_plain(s.specials, marks[i]) + ":";
        ends.push_back(text.size());
    }
    const std::vector<int32_t> ids = enc(tok, text);
    std::vector<size_t> at(ids.size() + 1, 0);     /* each token's first byte */
    std::string joined;
    for (size_t i = 0; i < ids.size(); ++i) {
        joined += tok.token_bytes(ids[i]);
        at[i + 1] = joined.size();
    }
    if (joined != text)
        return *err = err_internal("d1set: the tokenizer's pieces do not spell the question"),
               RAD_E_STATE;
    size_t k = 0;
    for (size_t e : ends) {
        while (k < ids.size() && !(at[k] <= e - 1 && e - 1 < at[k + 1])) ++k;
        if (k == ids.size()) return *err = err_internal("d1set: a slot marker has no token"), RAD_E_STATE;
        for (size_t b = e; b < at[k + 1]; ++b)
            if (!std::isspace((unsigned char)text[b]))
                return bad("a slot marker must end its token with its colon");
        out->offsets.push_back((int32_t)k - (int32_t)ids.size() + 1);
    }
    out->suffix = text;
    return RAD_OK;
}

/* f32 rounded to bf16 (nearest even), back to f32: the release's bf16 head. */
float bf16_round(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return x;
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    std::memcpy(&x, &u, 4);
    return x;
}

/* prompt.py readouts: each option's best form, through the slot's temperature, as a softmax. */
std::vector<double> slot_probs(const D1Slot& sl, const std::vector<float>& row) {
    std::vector<float> v(sl.cands.size());
    for (size_t i = 0; i < v.size(); ++i) v[i] = bf16_round(row[(size_t)sl.col + i]);
    std::vector<double> sc;
    for (const auto& f : sl.forms) {
        float best = -std::numeric_limits<float>::infinity();
        for (size_t i : f) best = std::max(best, v[i]);
        sc.push_back((double)best / sl.temperature);
    }
    const double mx = *std::max_element(sc.begin(), sc.end());
    double tot = 0.0;
    for (double& x : sc) tot += (x = std::exp(x - mx));
    for (double& x : sc) x /= tot;
    return sc;
}

size_t argmax(const std::vector<double>& p) {
    return (size_t)(std::max_element(p.begin(), p.end()) - p.begin());   /* the first maximum */
}

}  /* namespace */

std::string d1set_plain(const std::vector<std::string>& specials, const std::string& text) {
    const size_t klen = std::strlen(kBreak);
    std::array<std::vector<std::pair<const std::string*, size_t>>, 256> by_first;
    bool any = false;
    for (const std::string& sp : specials) {
        if (sp.empty()) continue;
        size_t first = 1;                                   /* the first code point */
        while (first < sp.size() && ((unsigned char)sp[first] & 0xC0) == 0x80) ++first;
        /* A single-code-point special, a special starting with kBreak, or one whose remainder is
         * solely kBreak copies would re-match itself after inserting kBreak. */
        if (first >= sp.size()) continue;
        if (first == klen && sp.compare(0, klen, kBreak) == 0) continue;
        size_t rest = first;
        while (rest + klen <= sp.size() && sp.compare(rest, klen, kBreak) == 0) rest += klen;
        if (rest == sp.size()) continue;
        by_first[(unsigned char)sp[0]].emplace_back(&sp, first);
        any = true;
    }
    if (!any) return text;
    std::string s = text;
    const size_t max_passes = std::max<size_t>(64, specials.size() + 1);
    for (size_t pass = 0; pass < max_passes; ++pass) {
        std::string o;
        size_t copied = 0, n = 0;
        for (size_t i = 0; i < s.size();) {
            const auto& cand = by_first[(unsigned char)s[i]];
            const std::string* hit = nullptr;
            size_t hit_first = 0;
            for (const auto& [sp, first] : cand) {
                if (s.compare(i, sp->size(), *sp) == 0) {
                    hit = sp;
                    hit_first = first;
                    break;
                }
            }
            if (!hit) { ++i; continue; }
            if (o.empty()) o.reserve(s.size() + klen * 4);
            o.append(s, copied, i - copied);
            o.append(*hit, 0, hit_first);
            o.append(kBreak, klen);
            o.append(*hit, hit_first, std::string::npos);
            i += hit->size();
            copied = i;
            ++n;
        }
        if (!n) return s;
        o.append(s, copied, std::string::npos);
        s = std::move(o);
    }
    return s;
}

std::string d1set_fmt_g(double x) {
    if (std::isinf(x)) return x > 0 ? "inf" : "-inf";
    if (std::isnan(x)) return "nan";
    char b[64];
    std::snprintf(b, sizeof b, "%g", x);
    return b;
}

int parse_d1set_request(const std::string& body, const ITokenizer& tok, const OaiLimits& lim,
                        const D1SetSettings& s, D1SetRequest* out, ApiError* err) {
    *out = D1SetRequest{};
    if (!s.ok()) {
        *err = err_internal("d1set: container calibration settings are incomplete");
        return RAD_E_STATE;
    }
    json b;
    if (parse_request_object(body, lim, &b, err) < 0) return RAD_E_INVAL;
    if (!only_keys(b, { "model", "state", "questions", "score_readout", "media", "images" }, "", err))
        return RAD_E_INVAL;
    if ((b.contains("media") && !b["media"].is_null() && !b["media"].empty()) ||
        (b.contains("images") && !b["images"].is_null() && !b["images"].empty())) {
        *err = err_not_implemented("media: d1's vision tower is not served here; send text states");
        return RAD_E_UNSUPPORTED;
    }
    if (b.contains("score_readout")) {
        const json& r = b["score_readout"];
        const std::string v = r.is_string() ? r.get<std::string>() : "";
        if (v != "mean" && v != "median" && v != "argmax") {
            *err = err_bad("score_readout", "one of mean, median, argmax");
            return RAD_E_INVAL;
        }
        out->score_readout = v;
    }
    if (!b.contains("state")) {
        *err = err_bad("state", "required: a string, any JSON value, or null");
        return RAD_E_INVAL;
    }
    const json& state = b["state"];
    const json* qs = b.contains("questions") ? &b["questions"] : nullptr;
    if (!qs || !qs->is_object() || qs->empty()) {
        *err = err_bad("questions", "questions are an object of name to question, {\"refund\": "
                                    "{\"type\": \"noul\", \"instructions\": \"Is it a refund request?\"}}");
        return RAD_E_INVAL;
    }
    if (qs->size() > kMaxDecisionQuestions) {
        *err = err_bad("questions", "at most " + std::to_string(kMaxDecisionQuestions) +
                                    " questions a request");
        return RAD_E_INVAL;
    }
    for (const auto& kv : qs->items()) {
        D1Question q;
        if (int rc = build_question(kv.key(), kv.value(), tok, s, &q, err); rc < 0) return rc;
        out->questions.push_back(std::move(q));
    }

    /* prefix_text, then runner._sequences / attention.pack_set in groups of set_size. */
    std::string prefix = s.bos + kImStart + "user\n";
    std::string header;
    if (!state.is_null()) {
        const std::string sb = (state.is_string() ? state.get<std::string>()
                                                  : state.dump(2, ' ', false, json::error_handler_t::replace)) +
                               "\n\n";
        header = "QUESTION:\n";
        prefix += d1set_plain(s.specials, sb) + "\n" + header;
    }
    const size_t nq = out->questions.size(), step = (size_t)s.set_size;
    for (size_t k0 = 0; k0 < nq; k0 += step) {
        const size_t k1 = std::min(nq, k0 + step);
        D1Sequence seq;
        std::vector<int32_t> qstart, qend;   /* each question's rows */
        seq.ids = enc(tok, prefix + out->questions[k0].suffix);
        const int64_t st = (int64_t)seq.ids.size() - (int64_t)enc(tok, out->questions[k0].suffix).size();
        if (st < 0) { *err = err_internal("d1set: the state length is negative"); return RAD_E_STATE; }
        qstart.push_back((int32_t)st);
        qend.push_back((int32_t)seq.ids.size());
        for (size_t k = k0 + 1; k < k1; ++k) {
            const std::vector<int32_t> own = enc(tok, header + out->questions[k].suffix);
            qstart.push_back((int32_t)seq.ids.size());
            seq.ids.insert(seq.ids.end(), own.begin(), own.end());
            qend.push_back((int32_t)seq.ids.size());
        }
        const int64_t len = (int64_t)seq.ids.size();
        if (len > s.max_tokens) {
            *err = err_bad("state", "a group of questions reads " + std::to_string(len) +
                                    " tokens; this server reads at most " +
                                    std::to_string(s.max_tokens) + " in one pass");
            err->status = 413;
            return RAD_E_INVAL;
        }
        /* The full-attention runs (attention.Sees._plan): a lone question is one run over the row;
         * else the state over the row, and each question over the state and itself. */
        std::vector<int32_t> cuq{ 0 }, cuk{ 0 }, keys;
        auto run = [&](int32_t q1, std::initializer_list<std::pair<int32_t, int32_t>> kr) {
            cuq.push_back(q1);
            for (const auto& [a, e] : kr)
                for (int32_t r = a; r < e; ++r) keys.push_back(r);
            cuk.push_back((int32_t)keys.size());
        };
        if (k1 - k0 == 1) {
            run((int32_t)len, { { 0, (int32_t)len } });
        } else {
            run((int32_t)st, { { 0, (int32_t)len } });
            for (size_t i = 0; i < qstart.size(); ++i)
                run(qend[i], { { 0, (int32_t)st }, { qstart[i], qend[i] } });
        }
        /* The slots: each question's, at its last token plus its offsets. */
        std::vector<int32_t> slots, codes, cands;
        int32_t col = 0;
        for (size_t k = k0; k < k1; ++k) {
            D1Question& q = out->questions[k];
            const int32_t last = qend[k - k0] - 1;
            for (size_t j = 0; j < q.slots.size(); ++j) {
                D1Slot& sl = q.slots[j];
                sl.row = last + q.offsets[j < q.offsets.size() ? j : 0];
                sl.seq = (int32_t)out->sequences.size();
                sl.col = col;
                slots.push_back(sl.row);
                codes.push_back((int32_t)sl.cands.size());
                codes.push_back((int32_t)cands.size());
                codes.push_back(col);
                cands.insert(cands.end(), sl.cands.begin(), sl.cands.end());
                col += (int32_t)rad_d1set_pad((long long)sl.cands.size());
            }
        }
        const int64_t K = (int64_t)slots.size();
        if (K > RAD_D1SET_MAX_SLOTS || (int64_t)cands.size() > RAD_D1SET_MAX_CANDS ||
            col > RAD_D1SET_POOLED) {
            *err = err_bad("questions", "a group of questions reads more answer codes than one "
                                        "sequence holds; ask fewer options at once");
            return RAD_E_INVAL;
        }
        std::vector<int32_t>& w = seq.words;
        w = { 0, (int32_t)len, (int32_t)(cuq.size() - 1), (int32_t)keys.size(), (int32_t)K, 0, 0,
              (int32_t)cands.size() };
        w.insert(w.end(), cuq.begin(), cuq.end());
        w.insert(w.end(), cuk.begin(), cuk.end());
        w.insert(w.end(), keys.begin(), keys.end());
        w.insert(w.end(), slots.begin(), slots.end());
        w.insert(w.end(), codes.begin(), codes.end());
        w.insert(w.end(), cands.begin(), cands.end());
        w.push_back(0);
        if ((int64_t)w.size() > s.max_words) {
            *err = err_bad("questions", "a group of questions over this state needs more words than "
                                        "the plugin holds; send a shorter state or fewer questions");
            err->status = 413;
            return RAD_E_INVAL;
        }
        out->input_tokens += len;
        out->sequences.push_back(std::move(seq));
    }
    return RAD_OK;
}

int d1set_answers(const D1SetRequest& r, const std::vector<std::vector<float>>& pooled,
                  const D1SetSettings& s, json* out, ApiError* err) {
    if (pooled.size() != r.sequences.size()) {
        *err = err_internal("d1set: a sequence came back without its pooled row");
        return RAD_E_STATE;
    }
    *out = json::object();
    for (const D1Question& q : r.questions) {
        std::vector<std::vector<double>> ps;
        for (const D1Slot& sl : q.slots) {
            if (!(sl.temperature > 0.0) || !std::isfinite(sl.temperature)) {
                *err = err_internal("d1set: non-positive or non-finite temperature at question " +
                                    q.name);
                return RAD_E_STATE;
            }
            if (sl.seq < 0 || (size_t)sl.seq >= pooled.size() || sl.col < 0) {
                *err = err_internal("d1set: a slot references an out-of-range pooled row");
                return RAD_E_STATE;
            }
            const std::vector<float>& row = pooled[(size_t)sl.seq];
            if ((size_t)sl.col + sl.cands.size() > row.size()) {
                *err = err_internal("d1set: a pooled row is shorter than its slots");
                return RAD_E_STATE;
            }
            for (size_t i = 0; i < sl.cands.size(); ++i)
                if (!std::isfinite(row[(size_t)sl.col + i])) {
                    *err = err_internal("d1set: a non-finite logit at question " + q.name);
                    return RAD_E_STATE;
                }
            ps.push_back(slot_probs(sl, row));
        }
        json a;
        if (q.type == "number") {                              /* Estimate: grid.py Grid.read */
            const std::vector<double>& p = ps[0];
            double total = 0.0;
            for (double x : p) total += x;
            const double lv[3] = { level(s, "estimate", 0.1), level(s, "estimate", 0.5),
                                   level(s, "estimate", 0.9) };
            double got[3];
            bool have[3] = { false, false, false };
            double mass = 0.0;
            for (size_t i = 0; i < p.size(); ++i) {
                mass += p[i] / total;
                for (int k = 0; k < 3; ++k)
                    if (!have[k] && mass >= lv[k]) { got[k] = q.values[i]; have[k] = true; }
            }
            for (int k = 0; k < 3; ++k) if (!have[k]) got[k] = q.values.back();
            a = { { "type", "number" }, { "number", got[1] }, { "interval", json::array({ got[0], got[2] }) },
                  { "unit", q.unit } };
        } else if (q.type == "noul") {
            a = { { "type", "noul" }, { "noul", ps[0][0] } };
        } else if (q.type == "choice" && q.multiple) {
            json chosen = json::array(), probs = json::object();
            for (size_t i = 0; i < q.names.size(); ++i) {
                const double p = through(ps[i][0], table(s, "multiple"));
                if (p >= 0.5) chosen.push_back(q.names[i]);
                probs[q.names[i]] = p;
            }
            a = { { "type", "choice" }, { "choices", chosen }, { "probabilities", probs } };
        } else if (q.type == "choice") {
            const std::vector<double>& p = ps[0];
            const size_t best = argmax(p);
            json probs = json::object();
            for (size_t i = 0; i < q.names.size(); ++i) probs[q.names[i]] = p[i];
            a = { { "type", "choice" }, { "choice", q.names[best] }, { "confidence", p[best] },
                  { "probabilities", probs } };
        } else {                                               /* score: api.py score_level */
            const std::vector<double>& p = ps[0];
            double total = 0.0;
            for (double x : p) total += x;
            if (total == 0.0) total = 1.0;
            double lvl;
            if (r.score_readout == "mean") {
                lvl = 0.0;
                for (size_t i = 0; i < p.size(); ++i) lvl += (double)i * p[i];
            } else if (r.score_readout == "argmax") {
                lvl = (double)argmax(p);
            } else {
                double mass = 0.0;
                lvl = (double)(p.size() - 1);
                for (size_t i = 0; i < p.size(); ++i) {
                    mass += p[i] / total;
                    if (mass >= 0.5) { lvl = (double)i; break; }
                }
            }
            json probs = json::object(), legend = json::object();
            for (size_t i = 0; i < p.size(); ++i) {
                probs[std::to_string(i)] = p[i];
                legend[std::to_string(i)] = q.names[i];
            }
            a = { { "type", "score" }, { "score", lvl }, { "confidence", p[argmax(p)] },
                  { "probabilities", probs }, { "legend", legend } };
        }
        (*out)[q.name] = std::move(a);
    }
    return RAD_OK;
}

}  /* namespace server */
}  /* namespace rad */
