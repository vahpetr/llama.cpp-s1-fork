/* decider.cpp -- see decider.h. Each function names the release code it rewrites. */
#include "decider.h"

#include "systemone.h"
#include "util/json.h"

#include <rad_decider.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace rad {
namespace server {

namespace {

/* server.py prepare's and encode()'s bounds. */
constexpr size_t  kMaxQuestions = 16;
constexpr int64_t kMaxState     = 8192;      /* encode(max_state=8192): <state> plus its tokens */
constexpr int64_t kMaxRow       = RAD_DECIDER_MAX_PROMPT;   /* encode(max_branch=12288), max_model_len */
constexpr int64_t kMaxExpanded  = 32768;     /* "Expanded input exceeds 32768 tokens" */

/* The delimiters (model.py SPECIAL): state, question, option, end of option, decide. */
const char* const kSpecial[5] = { "<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>",
                                  "<|box_end|>", "<|fim_suffix|>" };

ApiError unprocessable(const std::string& why) {
    ApiError e;
    e.status  = 422;
    e.message = why;
    return e;
}

/* Python's repr() of a float (what str() gives since 3.2): the shortest digits that round-trip,
 * in fixed notation for a decimal exponent in [-4, 16), otherwise d[.ddd]e+XX. */
std::string py_float(double v) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
    if (v == 0.0) return std::signbit(v) ? "-0.0" : "0.0";
    char buf[64];
    int prec = 1;
    for (; prec <= 17; ++prec) {
        std::snprintf(buf, sizeof buf, "%.*e", prec - 1, v);
        if (std::strtod(buf, nullptr) == v) break;
    }
    /* buf: [-]d[.ddd]e[+-]XX */
    std::string s(buf);
    const bool neg = s[0] == '-';
    if (neg) s.erase(0, 1);
    const size_t epos = s.find('e');
    std::string mant = s.substr(0, epos);
    const int exp10 = std::atoi(s.c_str() + epos + 1);
    std::string digits;
    for (char ch : mant) if (ch != '.') digits += ch;
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
    std::string out;
    if (exp10 >= -4 && exp10 < 16) {
        if (exp10 >= 0) {
            const size_t ip = (size_t)exp10 + 1;
            std::string ints = digits.substr(0, std::min(ip, digits.size()));
            while (ints.size() < ip) ints += '0';
            std::string frac = digits.size() > ip ? digits.substr(ip) : "0";
            out = ints + "." + frac;
        } else {
            out = "0." + std::string((size_t)(-exp10 - 1), '0') + digits;
        }
    } else {
        out = digits.substr(0, 1);
        if (digits.size() > 1) out += "." + digits.substr(1);
        char e[16];
        std::snprintf(e, sizeof e, "e%c%02d", exp10 < 0 ? '-' : '+', std::abs(exp10));
        out += e;
    }
    return neg ? "-" + out : out;
}

/* str.lstrip(): Python's whitespace (str.isspace) off the front of UTF-8 text. */
std::string py_lstrip(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = (unsigned char)s[i];
        if (c == ' ' || (c >= 0x09 && c <= 0x0d) || (c >= 0x1c && c <= 0x1f)) { ++i; continue; }
        /* Two- and three-byte whitespace: U+0085, U+00A0, U+1680, U+2000..U+200A, U+2028,
         * U+2029, U+202F, U+205F, U+3000. */
        if (c == 0xc2 && i + 1 < s.size()) {
            const unsigned char d = (unsigned char)s[i + 1];
            if (d == 0x85 || d == 0xa0) { i += 2; continue; }
        }
        if (c == 0xe1 && i + 2 < s.size() && (unsigned char)s[i + 1] == 0x9a &&
            (unsigned char)s[i + 2] == 0x80) { i += 3; continue; }
        if (c == 0xe2 && i + 2 < s.size()) {
            const unsigned char d = (unsigned char)s[i + 1], e = (unsigned char)s[i + 2];
            if (d == 0x80 && (e <= 0x8a || e == 0xa8 || e == 0xa9 || e == 0xaf)) { i += 3; continue; }
            if (d == 0x81 && e == 0x9f) { i += 3; continue; }
        }
        if (c == 0xe3 && i + 2 < s.size() && (unsigned char)s[i + 1] == 0x80 &&
            (unsigned char)s[i + 2] == 0x80) { i += 3; continue; }
        break;
    }
    return s.substr(i);
}

/* model.py user_tokens: `<|name|>` (name [A-Za-z0-9_]+) becomes `<¦name¦>` before tokenising, so
 * caller text can never produce a delimiter or control token. */
std::string escape_specials(const std::string& s) {
    static const char kBar[] = "\xc2\xa6";   /* U+00A6 */
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] == '<' && i + 1 < s.size() && s[i + 1] == '|') {
            size_t j = i + 2;
            while (j < s.size() && (std::isalnum((unsigned char)s[j]) || s[j] == '_')) ++j;
            if (j > i + 2 && j + 1 < s.size() && s[j] == '|' && s[j + 1] == '>') {
                out += '<';
                out += kBar;
                out.append(s, i + 2, j - (i + 2));
                out += kBar;
                out += '>';
                i = j + 2;
                continue;
            }
        }
        out += s[i++];
    }
    return out;
}

/* tok(text, add_special_tokens=False).input_ids on the escaped text: the fast tokenizer still
 * matches the vocabulary's added tokens (<think>, <tool_call>, ...) in text, so parse_special. */
std::vector<int32_t> user_tokens(const ITokenizer& tok, const std::string& text) {
    if (text.empty()) return {};
    return tok.encode(escape_specials(text), /*add_special=*/false, /*parse_special=*/true);
}

/* schema.py option_text. */
std::string option_text(const std::string& name, const json* desc) {
    if (!desc || desc->is_null() || (desc->is_string() && desc->get<std::string>().empty()))
        return name;
    return name + ": " + decider_render(*desc);
}

}  /* namespace */

bool DeciderSettings::ok() const {
    return temperature > 0.0 && std::isfinite(temperature) &&
           q_bias.size() == RAD_DECIDER_DIM && k_bias.size() == RAD_DECIDER_DIM;
}

std::string decider_py_str(const json& v) {
    if (v.is_null()) return "None";
    if (v.is_boolean()) return v.get<bool>() ? "True" : "False";
    if (v.is_number_unsigned()) return std::to_string(v.get<uint64_t>());
    if (v.is_number_integer()) return std::to_string(v.get<int64_t>());
    if (v.is_number_float()) return py_float(v.get<double>());
    if (v.is_string()) return v.get<std::string>();
    return v.dump();
}

/* schema.py render. */
std::string decider_render(const json& v, int indent) {
    const std::string pad((size_t)(2 * indent), ' ');
    if (v.is_null()) return "";
    if (!v.is_structured()) return decider_py_str(v);
    std::string out;
    bool first = true;
    if (v.is_array()) {
        for (const json& x : v) {
            if (!first) out += '\n';
            first = false;
            out += pad + "- " + py_lstrip(decider_render(x, indent + 1));
        }
        return out;
    }
    for (const auto& kv : v.items()) {
        if (!first) out += '\n';
        first = false;
        const json& x = kv.value();
        if (x.is_structured()) out += pad + kv.key() + ":\n" + decider_render(x, indent + 1);
        else                   out += pad + kv.key() + ": " + decider_render(x);
    }
    return out;
}

int parse_decider_request(const std::string& body, const ITokenizer& tok, const OaiLimits& lim,
                          const std::string& model_id, DeciderRequest* out, ApiError* err) {
    *out = DeciderRequest{};
    json b;
    if (parse_request_object(body, lim, &b, err) < 0) {
        err->status = 422;
        return RAD_E_INVAL;
    }
    /* server.py prepare. */
    {
        std::vector<std::string> unknown;
        for (const auto& kv : b.items())
            if (kv.key() != "model" && kv.key() != "state" && kv.key() != "questions" &&
                kv.key() != "image")
                unknown.push_back(kv.key());
        if (!unknown.empty()) {
            std::sort(unknown.begin(), unknown.end());
            std::string s;
            for (const auto& u : unknown) s += (s.empty() ? "" : ", ") + u;
            *err = unprocessable("Unknown request fields: " + s);
            return RAD_E_INVAL;
        }
    }
    if (b.contains("model")) {
        const json& m = b["model"];
        const std::string name = m.is_string() ? m.get<std::string>() : std::string();
        if (name != "neohorse-jev" && name != "NeoHorse-Jev-4B" && name != model_id) {
            *err = unprocessable("Unknown model; use NeoHorse-Jev-4B");
            return RAD_E_INVAL;
        }
    }
    const json* qs = b.contains("questions") ? &b["questions"] : nullptr;
    if (!qs || !qs->is_object() || qs->size() < 1 || qs->size() > kMaxQuestions) {
        *err = unprocessable("Expected 1..16 questions");
        return RAD_E_INVAL;
    }
    for (const auto& kv : qs->items()) {
        const json& q = kv.value();
        bool bad = !q.is_object();
        if (!bad)
            for (const auto& f : q.items())
                if (f.key() != "type" && f.key() != "instructions" && f.key() != "criteria") bad = true;
        if (bad) { *err = unprocessable("Unknown or invalid question fields"); return RAD_E_INVAL; }
        if (q.contains("type") && q["type"].is_string() && q["type"].get<std::string>() == "noul" &&
            q.contains("criteria") && q["criteria"].is_object())
            for (const auto& c : q["criteria"].items())
                if (c.key() != "false" && c.key() != "true") {
                    *err = unprocessable("Noul criteria keys must be false and/or true");
                    return RAD_E_INVAL;
                }
    }
    if (b.contains("image") && !b["image"].is_null()) {
        *err = unprocessable("Image requests are not yet supported in vllm-fast; use "
                             "infer/vllm/systemone_server.py instead");
        return RAD_E_INVAL;
    }
    /* SystemOneRequest(**request): pydantic's checks. */
    if (!b.contains("state")) { *err = unprocessable("state: Field required"); return RAD_E_INVAL; }
    struct Q { std::string name, type, instr; std::vector<std::string> opts, keys; json legend; };
    std::vector<Q> parsed;
    for (const auto& kv : qs->items()) {
        const json& q = kv.value();
        const std::string path = "questions." + kv.key();
        if (!q.contains("type") || !q["type"].is_string()) {
            *err = unprocessable(path + ": Input tag not found or not one of 'noul', 'choice', 'score'");
            return RAD_E_INVAL;
        }
        const std::string type = q["type"].get<std::string>();
        if (type != "noul" && type != "choice" && type != "score") {
            *err = unprocessable(path + ": type must be 'noul', 'choice' or 'score'");
            return RAD_E_INVAL;
        }
        if (!q.contains("instructions")) {
            *err = unprocessable(path + ".instructions: Field required");
            return RAD_E_INVAL;
        }
        Q o;
        o.name  = kv.key();
        o.type  = type;
        o.instr = decider_render(q["instructions"]);
        const json* crit = q.contains("criteria") ? &q["criteria"] : nullptr;
        if (type == "noul") {
            if (crit && !crit->is_null() && !crit->is_object()) {
                *err = unprocessable(path + ".criteria: Input should be a valid dictionary");
                return RAD_E_INVAL;
            }
            const json* f = nullptr;
            const json* t = nullptr;
            if (crit && crit->is_object()) {
                if (crit->contains("false")) f = &(*crit)["false"];
                if (crit->contains("true"))  t = &(*crit)["true"];
            }
            o.opts = { option_text("no", f), option_text("yes", t) };
        } else if (type == "choice") {
            if (!crit || !crit->is_object()) {
                *err = unprocessable(path + ".criteria: Input should be a valid dictionary");
                return RAD_E_INVAL;
            }
            if (crit->size() < 1 || crit->size() > RAD_DECIDER_MAX_OPTIONS) {
                *err = unprocessable(path + ": criteria must have 1..255 options");
                return RAD_E_INVAL;
            }
            for (const auto& c : crit->items()) {
                o.opts.push_back(option_text(c.key(), &c.value()));
                o.keys.push_back(c.key());
            }
        } else {
            if (!crit || !crit->is_array() || crit->size() < 2 ||
                crit->size() > RAD_DECIDER_MAX_OPTIONS) {
                *err = unprocessable(path + ".criteria: a list of 2..255 levels");
                return RAD_E_INVAL;
            }
            o.legend = json::object();
            size_t i = 0;
            for (const json& x : *crit) {
                const std::string t = decider_render(x);
                o.opts.push_back(t);
                o.legend[std::to_string(i++)] = t;
            }
        }
        parsed.push_back(std::move(o));
    }

    /* model.py encode(strict=True, max_state=8192, max_branch=12288) and rows_of. */
    int32_t sp[5];
    for (int i = 0; i < 5; ++i) {
        const std::vector<int32_t> t = tok.encode(kSpecial[i], false, true);
        if (t.size() != 1) {
            *err = err_internal(std::string("this tokenizer has no single token for ") + kSpecial[i]);
            return RAD_E_STATE;
        }
        sp[i] = t[0];
    }
    const std::vector<int32_t> state = user_tokens(tok, decider_render(b["state"]));
    if ((int64_t)state.size() + 1 > kMaxState) {
        *err = unprocessable("state exceeds " + std::to_string(kMaxState) + " tokens: " +
                             std::to_string(state.size() + 1));
        return RAD_E_INVAL;
    }
    std::vector<int32_t> head;
    head.reserve(state.size() + 1);
    head.push_back(sp[0]);
    head.insert(head.end(), state.begin(), state.end());
    int64_t total = 0;
    for (Q& o : parsed) {
        DeciderQuestion dq;
        dq.name = o.name;
        dq.type = o.type;
        dq.keys = std::move(o.keys);
        dq.legend = std::move(o.legend);
        dq.ids = head;
        dq.ids.push_back(sp[1]);
        const std::vector<int32_t> instr = user_tokens(tok, o.instr);
        dq.ids.insert(dq.ids.end(), instr.begin(), instr.end());
        for (const std::string& opt : o.opts) {
            dq.ids.push_back(sp[2]);
            const std::vector<int32_t> t = user_tokens(tok, opt);
            dq.ids.insert(dq.ids.end(), t.begin(), t.end());
            dq.ids.push_back(sp[3]);
            dq.options.push_back((int32_t)dq.ids.size() - 1);
        }
        dq.ids.push_back(sp[4]);
        dq.decide = (int32_t)dq.ids.size() - 1;
        const int64_t branch = (int64_t)(dq.ids.size() - head.size());
        if (branch > kMaxRow - (int64_t)head.size()) {
            *err = unprocessable("branch too long: " + std::to_string(branch));
            return RAD_E_INVAL;
        }
        total += (int64_t)dq.ids.size();
        out->questions.push_back(std::move(dq));
    }
    if (total > kMaxExpanded) {
        *err = unprocessable("Expanded input exceeds 32768 tokens");
        return RAD_E_INVAL;
    }
    /* One position stays free for the token each sequence samples and discards. */
    if (lim.max_ctx > 0)
        for (const DeciderQuestion& q : out->questions)
            if ((int64_t)q.ids.size() + 1 > lim.max_ctx) {
                *err = unprocessable("question too long for this deployment's context (" +
                                     std::to_string(lim.max_ctx) + ")");
                return RAD_E_INVAL;
            }
    out->expanded_tokens = total;
    return RAD_OK;
}

std::vector<int32_t> decider_words(const DeciderQuestion& q) {
    std::vector<int32_t> w;
    w.reserve(RAD_DECIDER_W_POS + 1 + q.options.size());
    w.push_back(0);
    w.push_back((int32_t)q.ids.size());
    w.push_back((int32_t)q.options.size());
    w.push_back(q.decide);
    w.insert(w.end(), q.options.begin(), q.options.end());
    return w;
}

std::vector<int32_t> decider_score_ids(const DeciderQuestion& q) {
    const int32_t n = (int32_t)(RAD_DECIDER_DIM * (q.options.size() + 1));
    std::vector<int32_t> ids((size_t)n);
    for (int32_t i = 0; i < n; ++i) ids[(size_t)i] = i;
    return ids;
}

/* server.py readout: the pointer logits, softmax(logits / T), and the answer. */
int decider_answer(const DeciderQuestion& q, const std::vector<float>& cols,
                   const DeciderSettings& s, json* out, ApiError* err) {
    const size_t D = RAD_DECIDER_DIM, K = q.options.size();
    if (cols.size() != D * (K + 1) || !s.ok()) {
        *err = err_internal("NeoHorse inference failed");
        return RAD_E_STATE;
    }
    double qv[RAD_DECIDER_DIM];
    for (size_t i = 0; i < D; ++i) qv[i] = (double)cols[i] + s.q_bias[i];
    std::vector<double> logit(K);
    double mx = -std::numeric_limits<double>::infinity();
    for (size_t j = 0; j < K; ++j) {
        double acc = 0.0;
        const float* kr = cols.data() + D * (j + 1);
        for (size_t i = 0; i < D; ++i) acc += ((double)kr[i] + s.k_bias[i]) * qv[i];
        logit[j] = acc / std::sqrt((double)D) / s.temperature;
        if (!std::isfinite(logit[j])) {
            *err = err_internal("NeoHorse inference failed: non-finite pointer logits");
            return RAD_E_STATE;
        }
        mx = std::max(mx, logit[j]);
    }
    std::vector<double> p(K);
    double sum = 0.0;
    for (size_t j = 0; j < K; ++j) sum += (p[j] = std::exp(logit[j] - mx));
    for (double& x : p) x /= sum;

    json a = json::object();
    a["type"] = q.type;
    if (q.type == "choice") {
        size_t best = 0;
        for (size_t j = 1; j < K; ++j) if (p[j] > p[best]) best = j;
        a["choice"] = q.keys[best];
        json probs = json::object();
        for (size_t j = 0; j < K; ++j) probs[q.keys[j]] = p[j];
        a["probabilities"] = std::move(probs);
    } else if (q.type == "noul") {
        if (K != 2) { *err = err_internal("Noul must have two candidates"); return RAD_E_STATE; }
        a["noul"] = p[1];
        a["probabilities"] = json{ { "false", p[0] }, { "true", p[1] } };
    } else {
        double score = 0.0;
        json probs = json::object();
        for (size_t j = 0; j < K; ++j) {
            score += (double)j * p[j];
            probs[std::to_string(j)] = p[j];
        }
        a["score"] = score;
        a["legend"] = q.legend;
        a["probabilities"] = std::move(probs);
    }
    *out = std::move(a);
    return RAD_OK;
}

}  /* namespace server */
}  /* namespace rad */
