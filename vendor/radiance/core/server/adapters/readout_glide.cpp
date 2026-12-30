/* readout_glide.cpp -- fastino's GLiDE: its prompt and answer (readout_template.h).
 *
 * A C++ rewrite of glide/prompt.py (options_for, as_text, Prompter.body and text) and
 * glide/model.py (_answer), their strings kept as they are; the chat wrapper is what GLiDE's
 * tokenizer's template renders at enable_thinking, reasoning_effort medium, and the readout is
 * read at the final "(" of "Answer: (".
 */
#include "readout_template.h"
#include "systemone.h"

#include "util/json.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>

namespace rad {
namespace server {

namespace {

/* The chat template around the body, as GLiDE's Prompter renders it once (a user turn, the
 * assistant's empty thought) and the answer cue: the readout is read at the final "(". */
const char* const kGlidePre  = "<|im_start|>user\n";
const char* const kGlidePost = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer: (";
const char* const kGlideTail = "\n\nThink it through briefly, then answer with the option letter only.";
/* glide/model.py: a prompt of n tokens is refused when n + 8 exceeds it. */
constexpr int64_t kGlideMaxLen = 40000;

/* as_text: instructions that are not a string, as readable text. */
std::string glide_as_text(const json& x) {
    if (x.is_string()) return x.get<std::string>();
    if (x.is_object()) {
        std::string s;
        bool first = true;
        for (const auto& kv : x.items()) {
            if (!first) s += "\n";
            first = false;
            s += kv.key() + ": " +
                 (kv.value().is_string() ? kv.value().get<std::string>() : py_json_dumps(kv.value()));
        }
        return s;
    }
    return py_json_dumps(x);
}

/* options_for. */
int glide_options(const std::string& path, const std::string& type, const json& crit, ReadoutOptions* o,
                  ApiError* err) {
    auto text_or_default = [&](const json& v, const char* dflt, std::string* out) {
        /* `c.get(k) or default`: a falsy value takes the default; another kind of value would be
         * printed by Python's str(), which is not served. */
        if (v.is_null() || (v.is_string() && v.get<std::string>().empty()) ||
            (v.is_boolean() && !v.get<bool>())) { *out = dflt; return true; }
        if (!v.is_string()) return false;
        *out = v.get<std::string>();
        return true;
    };
    if (type == "noul") {
        const json c = crit.is_object() ? crit : json::object();
        std::string t, f;
        if (!text_or_default(c.contains("true") ? c["true"] : json(), "Yes", &t) ||
            !text_or_default(c.contains("false") ? c["false"] : json(), "No", &f)) {
            *err = err_bad(path + ".criteria", "true and false must be strings");
            return RAD_E_INVAL;
        }
        o->keys = { "true", "false" };
        o->descs = { t, f };
        return RAD_OK;
    }
    if (type == "score") {
        std::vector<json> levels;
        if (crit.is_array()) {
            for (const json& v : crit) levels.push_back(v);
        } else if (crit.is_object()) {
            std::vector<std::pair<double, json>> byk;
            for (const auto& kv : crit.items()) {
                const std::string& key = kv.key();
                char* end = nullptr;
                const double k = std::strtod(key.c_str(), &end);
                if (key.empty() || !end || *end || !std::isfinite(k)) {
                    *err = err_bad(path + ".criteria", "score criteria keys must be numeric levels");
                    return RAD_E_INVAL;
                }
                byk.push_back({ k, kv.value() });
            }
            std::stable_sort(byk.begin(), byk.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
            for (auto& p : byk) levels.push_back(p.second);
        } else {
            *err = err_bad(path + ".criteria", "score criteria must be a list or an object keyed by "
                                               "numeric level");
            return RAD_E_INVAL;
        }
        if (levels.empty()) {
            *err = err_bad(path + ".criteria", "a score question needs at least one level");
            return RAD_E_INVAL;
        }
        for (size_t i = 0; i < levels.size(); ++i) {
            if (!levels[i].is_string()) {
                *err = err_bad(path + ".criteria", "each level must be a string");
                return RAD_E_INVAL;
            }
            o->keys.push_back(std::to_string(i));
            o->descs.push_back(levels[i].get<std::string>());
            o->legend.push_back(levels[i]);
        }
        return RAD_OK;
    }
    if (!crit.is_object() || crit.empty()) {
        *err = err_bad(path + ".criteria", "a choice question needs a non-empty criteria object");
        return RAD_E_INVAL;
    }
    for (const auto& kv : crit.items()) {
        const json& v = kv.value();
        o->keys.push_back(kv.key());
        if (v.is_string() && !v.get<std::string>().empty()) o->descs.push_back(v.get<std::string>());
        else if (v.is_null() || (v.is_string() && v.get<std::string>().empty())) o->descs.push_back(kv.key());
        else o->descs.push_back(py_json_dumps(v));
    }
    return RAD_OK;
}

/* Prompter.body and text: each picture as <|vision_start|><|image_pad|> x n<|vision_end|> (the
 * marker the media processor expands so), all before the state text. */
ReadoutChunk glide_prompt(const json& state, const json& instructions, const ReadoutOptions& o,
                          const std::vector<std::string>& codes, size_t n_images) {
    ReadoutChunk body;
    body.append("Context:\n");
    if (n_images) {
        for (size_t i = 0; i < n_images; ++i) body.append(RAD_MEDIA_MARKER);
        body.append("\n");
    }
    body.append_user(state.is_string() ? state.get<std::string>() : py_json_dumps(state));
    body.append("\n\nQuestion: ");
    body.append_user(glide_as_text(instructions));
    body.append("\n\nOptions:\n");
    for (size_t i = 0; i < o.keys.size(); ++i) {
        if (i) body.append("\n");
        body.append("(" + codes[i] + ") ");
        body.append_user(o.keys[i]);
        if (o.descs[i] != o.keys[i]) {
            body.append(": ");
            body.append_user(o.descs[i]);
        }
    }
    /* text.rstrip(): Python strips every whitespace code point; the ASCII ones are what a body
     * can end with short of exotic descriptions. */
    while (!body.text.empty() && std::isspace((unsigned char)body.text.back()))
        body.text.pop_back();
    while (!body.input_spans.empty() && body.input_spans.back().first >= body.text.size())
        body.input_spans.pop_back();
    if (!body.input_spans.empty() && body.input_spans.back().second > body.text.size())
        body.input_spans.back().second = body.text.size();

    ReadoutChunk out;
    out.append(kGlidePre);
    const size_t shift = out.text.size();
    out.append(body.text);
    out.input_spans.reserve(body.input_spans.size());
    for (const auto& sp : body.input_spans)
        out.input_spans.emplace_back(sp.first + shift, sp.second + shift);
    out.append(kGlideTail);
    out.append(kGlidePost);
    return out;
}

/* _answer. */
json glide_answer(const ReadoutQuestion& q, const std::vector<double>& p) {
    size_t top = 0;
    for (size_t i = 1; i < p.size(); ++i) if (p[i] > p[top]) top = i;
    double second = 0.0;
    bool have_second = false;
    for (size_t i = 0; i < p.size(); ++i)
        if (i != top && (!have_second || p[i] > second)) { second = p[i]; have_second = true; }
    const double conf = p.size() > 1 ? p[top] - second : p[top];
    json probs = json::object();
    for (size_t i = 0; i < p.size(); ++i) probs[q.keys[i]] = p[i];
    json a = json::object();
    if (q.type == "noul") {
        a["type"] = "noul";
        a["noul"] = p[0];
        a["confidence"] = std::fabs(p[0] - 0.5) * 2.0;
        return a;
    }
    if (q.type == "score") {
        double expected = 0.0;
        for (size_t i = 0; i < p.size(); ++i) expected += (double)i * p[i];
        a["type"] = "score";
        a["score"] = (int64_t)top;
        a["expected_level"] = expected;
        a["confidence"] = conf;
        a["probabilities"] = std::move(probs);
        return a;
    }
    a["type"] = "choice";
    a["choice"] = q.keys[top];
    a["confidence"] = conf;
    a["probabilities"] = std::move(probs);
    return a;
}

int glide_question_options(const std::string& path, const std::string& type, const json& q,
                           ReadoutOptions* o, ApiError* err) {
    return glide_options(path, type, q.contains("criteria") ? q["criteria"] : json(), o, err);
}

std::vector<ReadoutChunk> glide_chunks(const json& state, const json& q, const ReadoutOptions& o,
                                       const std::vector<std::string>& codes, size_t n_images) {
    const json ins = q.contains("instructions") ? q["instructions"] : json("");
    return { glide_prompt(state, ins, o, codes, n_images) };
}

}  /* namespace */

extern const ReadoutTemplate kReadoutGlide = {
    "glide", glide_question_options, glide_chunks, ReadoutTemplate::kImagesInState, 64,
    kGlideMaxLen - 8, glide_answer };
static const bool kGlideAdded = readout_template_add(&kReadoutGlide);

}  /* namespace server */
}  /* namespace rad */
