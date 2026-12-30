/* hsdecide.cpp -- hs-decide-1-flash's prompt and answers (hsdecide.h). Every prompt string below is
 * the release's own, from typed_render.py in its repository's serving/ folder (Apache-2.0; NOTICE):
 * the model was trained on exactly these pieces, each encoded on its own. */
#include "hsdecide.h"

#include "systemone.h"

#include "util/json.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>

namespace rad {
namespace server {

namespace {

const char* const kImStart = "<|im_start|>";
const char* const kImEnd   = "<|im_end|>";
constexpr size_t kMaxChoice = 255, kMinScore = 2, kMaxScore = 10;

/* typed_render.py, single_token. */
int32_t one_token(const ITokenizer& tok, const std::string& text) {
    const std::vector<int32_t> ids = tok.encode(text, false, /*parse_special=*/true);
    return ids.size() == 1 ? ids[0] : -1;
}

/* schema.py, Content: text, or structured content. */
bool content_ok(const json& v) { return v.is_string() || v.is_object() || v.is_array(); }
/* schema.py, content_text: text as is, structure as json.dumps(ensure_ascii=False), None as "". */
std::string content_text(const json& v) {
    if (v.is_null()) return "";
    return v.is_string() ? v.get<std::string>() : py_json_dumps(v);
}

ApiError unanswerable(const std::string& param, const std::string& why) {
    ApiError e = err_bad(param, why);
    e.status = 422;
    return e;
}

/* typed_render.py, spellings. */
std::vector<std::string> spellings(const std::string& code) {
    if (code == "no" || code == "yes") {
        std::string cap = code;
        cap[0] = (char)std::toupper((unsigned char)cap[0]);
        return { code, cap, " " + code, " " + cap };
    }
    return { code, " " + code };
}

/* typed_render.py, alias_groups: one option's code, read at its distinct single-token spellings. */
bool add_group(HsDecideQuestion* q, const ITokenizer& tok, const std::string& code) {
    std::vector<size_t> group;
    for (const std::string& form : spellings(code)) {
        const int32_t id = one_token(tok, form);
        if (id < 0) continue;
        size_t at = 0;
        while (at < q->candidates.size() && q->candidates[at] != id) ++at;
        if (at == q->candidates.size()) q->candidates.push_back(id);
        if (std::find(group.begin(), group.end(), at) == group.end()) group.push_back(at);
    }
    q->groups.push_back(group);
    return !group.empty();
}

}  /* namespace */

ApiError hsdecide_overflow(const std::string& why) {
    ApiError e = err_bad("questions", why);
    e.code = "max_tokens_exceeded";
    return e;
}

int hsdecide_codes(const ITokenizer& tok, std::vector<std::string>* out) {
    out->clear();
    for (char c = 'A'; c <= 'Z'; ++c) out->emplace_back(1, c);
    for (char a = 'A'; a <= 'Z'; ++a)
        for (char b = 'A'; b <= 'Z'; ++b) {
            const std::string code{ a, b };
            if (one_token(tok, code) >= 0 && one_token(tok, " " + code) >= 0) out->push_back(code);
        }
    if (out->size() < kMaxChoice) return RAD_E_UNSUPPORTED;
    out->resize(kMaxChoice);
    return RAD_OK;
}

int parse_hsdecide_request(const std::string& body, const ITokenizer& tok, const OaiLimits& lim,
                           const std::string& model_id, const std::vector<std::string>& codes,
                           int64_t max_request_tokens, HsDecideRequest* out, ApiError* err) {
    *out = HsDecideRequest{};
    json b;
    RAD_TRY(parse_request_object(body, lim, &b, err));
    if (!names_loaded_model(b, model_id, err)) return RAD_E_INVAL;
    auto bad = [&](const std::string& param, const std::string& why) {
        *err = err_bad(param, why);
        return RAD_E_INVAL;
    };
    /* The release ignores fields it does not know; pictures it answers only on its vLLM route. */
    if (b.contains("assets") && !b["assets"].is_null() && !b["assets"].empty()) {
        *err = unanswerable("assets", "this server reads text only");
        return RAD_E_UNSUPPORTED;
    }
    if (!b.contains("state") || !content_ok(b["state"]))
        return bad("state", "required: a string, an object or an array");
    const json qs = b.contains("questions") ? b["questions"] : json();
    if (!qs.is_object() || qs.empty())
        return bad("questions", "must be a non-empty object of named questions");
    if (qs.size() > kMaxDecisionQuestions) {
        *err = hsdecide_overflow(std::to_string(qs.size()) + " questions; this server reads at most " +
                                 std::to_string(kMaxDecisionQuestions) + " a request");
        return RAD_E_INVAL;
    }

    std::vector<int32_t>& ids = out->ids;
    auto enc  = [&](const std::string& t) { const auto v = tok.encode(t, false, /*parse_special=*/true);
                                            ids.insert(ids.end(), v.begin(), v.end()); };
    auto user = [&](const std::string& t) { const auto v = tok.encode(t, false, /*parse_special=*/false);
                                            ids.insert(ids.end(), v.begin(), v.end()); };

    enc(std::string(kImStart) + "user\n");
    enc("State:\n");
    user(content_text(b["state"]));
    enc("\n\n");
    enc("Questions:\n");
    size_t n = 0;
    for (const auto& kv : qs.items()) {
        const json& src = kv.value();
        const std::string path = "questions." + kv.key();
        if (!src.is_object()) return bad(path, "must be an object");
        HsDecideQuestion q;
        q.name = kv.key();
        q.type = src.contains("type") && src["type"].is_string() ? src["type"].get<std::string>() : "";
        const json ins = src.contains("instructions") ? src["instructions"] : json();
        if (!ins.is_null() && !content_ok(ins))
            return bad(path + ".instructions", "must be a string, an object, an array or null");
        const json crit = src.contains("criteria") ? src["criteria"] : json();
        std::vector<std::string> opt, descs;
        if (q.type == "noul") {
            if (!crit.is_null() && !crit.is_object())
                return bad(path + ".criteria", "must be an object with `true` and `false`, or absent");
            q.keys = { "false", "true" };
            opt = { "no", "yes" };
            for (const char* k : { "false", "true" }) {
                const json v = crit.is_object() && crit.contains(k) ? crit[k] : json();
                if (!v.is_null() && !content_ok(v)) return bad(path + ".criteria." + k, "must be text or null");
                descs.push_back(content_text(v));
            }
        } else if (q.type == "score") {
            if (!crit.is_array() || crit.empty())
                return bad(path + ".criteria", "must be an array of level descriptions, lowest first");
            if (crit.size() < kMinScore || crit.size() > kMaxScore) {
                *err = unanswerable(path + ".criteria", kv.key() + ": " + std::to_string(crit.size()) +
                                    " levels; a score takes 2 to 10 levels");
                return RAD_E_INVAL;
            }
            for (size_t i = 0; i < crit.size(); ++i) {
                if (!content_ok(crit[i])) return bad(path + ".criteria", "each level must be text");
                q.keys.push_back(std::to_string(i));
                opt.push_back(std::to_string(i));
                descs.push_back(content_text(crit[i]));
            }
            q.criteria = crit;
        } else if (q.type == "choice") {
            if (!crit.is_object() || crit.empty())
                return bad(path + ".criteria", "must be a non-empty object of option names to descriptions");
            if (crit.size() < 2 || crit.size() > kMaxChoice) {
                *err = unanswerable(path + ".criteria", kv.key() + ": " + std::to_string(crit.size()) +
                                    " options; a choice takes 2 to 255 options");
                return RAD_E_INVAL;
            }
            for (const auto& o : crit.items()) {
                if (!o.value().is_null() && !content_ok(o.value()))
                    return bad(path + ".criteria." + o.key(), "must be text or null");
                opt.push_back(codes[q.keys.size()]);
                q.keys.push_back(o.key());
                descs.push_back(content_text(o.value()));
            }
        } else {
            return bad(path + ".type", "must be noul, score or choice");
        }
        for (const std::string& c : opt)
            if (!add_group(&q, tok, c)) {
                *err = err_not_implemented("code '" + c + "' is not a single token in this tokenizer");
                return RAD_E_UNSUPPORTED;
            }
        /* typed_render.py, block. */
        user("[Q" + std::to_string(++n) + "] (" + q.type + ") ");
        user(content_text(ins));
        enc("\n");
        for (size_t i = 0; i < opt.size(); ++i) {
            enc("  " + opt[i]);
            if (q.type == "noul") {
                if (!descs[i].empty()) { enc(": "); user(descs[i]); }
            } else if (q.type == "score") {
                enc(": ");
                user(descs[i]);
            } else {
                enc(": ");
                user(q.keys[i]);
                if (!descs[i].empty() && descs[i] != q.keys[i]) { enc(": "); user(descs[i]); }
            }
            enc("\n");
        }
        enc("\n");
        out->questions.push_back(std::move(q));
    }
    enc(std::string(kImEnd) + "\n" + kImStart + "assistant\n");
    out->trunk = (int32_t)ids.size();
    for (size_t i = 0; i < out->questions.size(); ++i) {
        user("Q" + std::to_string(i + 1));
        enc(":");
        out->questions[i].slot = (int32_t)ids.size() - 1;
        enc("\n");
    }
    if ((int64_t)ids.size() > max_request_tokens) {
        *err = hsdecide_overflow(std::to_string(ids.size()) + " tokens is over this model's context window of " +
                                 std::to_string(max_request_tokens) + " tokens");
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

int hsdecide_answer(const HsDecideQuestion& q, const std::vector<double>& logits, json* out,
                    ApiError* err) {
    if (logits.size() != q.candidates.size() || q.groups.size() != q.keys.size() || q.keys.empty()) {
        *err = err_internal("the engine returned no scores for question " + q.name);
        return RAD_E_STATE;
    }
    /* typed.py, question_logits and schema.softmax: an option scores as its best spelling. */
    std::vector<double> p;
    for (const std::vector<size_t>& g : q.groups) {
        double best = -std::numeric_limits<double>::infinity();
        for (size_t i : g) {
            if (!std::isfinite(logits[i])) {
                *err = err_internal("question " + q.name + " scored a non-finite logit");
                return RAD_E_STATE;
            }
            best = std::max(best, (double)logits[i]);
        }
        if (!std::isfinite(best)) {
            *err = err_internal("question " + q.name + " scored a non-finite logit");
            return RAD_E_STATE;
        }
        p.push_back(best);
    }
    const double peak = *std::max_element(p.begin(), p.end());
    double total = 0.0;
    for (double& v : p) total += (v = std::exp(v - peak));
    for (double& v : p) v /= total;
    total = 0.0;                                    /* schema.answer divides by the sum again */
    for (double v : p) total += v;
    for (double& v : p) v /= total;

    const size_t n = p.size();
    const size_t top = (size_t)(std::max_element(p.begin(), p.end()) - p.begin());   /* the first maximum */
    json a = json::object();
    a["type"] = q.type;
    if (q.type == "noul") {
        a["noul"] = p[1];                           /* keys are false, true */
        *out = std::move(a);
        return RAD_OK;
    }
    json probs = json::object();
    for (size_t i = 0; i < n; ++i) probs[q.keys[i]] = p[i];
    if (q.type == "choice") {
        /* schema.choice_confidence: how far the top option stands above a uniform guess. */
        a["choice"] = q.keys[top];
        a["confidence"] = n == 1 ? 1.0 : std::min(1.0, std::max(0.0, ((double)n * p[top] - 1.0) / (double)(n - 1)));
    } else {
        /* schema.expected and score_confidence: one minus the spread around the top level, relative
         * to a uniform distribution's. */
        double expected = 0.0, spread = 0.0, uniform = 0.0;
        for (size_t i = 0; i < n; ++i) {
            expected += (double)i * p[i];
            spread += p[i] * std::fabs((double)i - (double)top);
            uniform += std::fabs((double)i - (double)(n - 1) / 2.0);
        }
        uniform /= (double)n;
        a["score"] = expected;
        a["confidence"] = n == 1 ? 1.0 : std::max(0.0, 1.0 - spread / uniform);
        json legend = json::object();
        for (size_t i = 0; i < n; ++i) legend[std::to_string(i)] = q.criteria[i];
        a["legend"] = std::move(legend);
    }
    a["probabilities"] = std::move(probs);
    *out = std::move(a);
    return RAD_OK;
}

}  /* namespace server */
}  /* namespace rad */
