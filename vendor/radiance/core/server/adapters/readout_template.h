/* readout_template.h -- one release family's prompt and answer form, for the readout models
 * (readout.h).
 *
 * Each template is a file of its own (readout_glide.cpp, ...): a C++ rewrite of that release's
 * prompt and answer code, its strings kept as they are. It defines its ReadoutTemplate and adds it
 * with readout_template_add at static initialisation; readout.cpp finds it by the container's
 * `decision.readout.template`. The engine links rad_core whole, so every template file is in the
 * binary; a test names its template's object (e.g. kReadoutGlide) to link it.
 */
#pragma once

#include "readout.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace rad {
namespace server {

/* A question's options before its prompt, in readout order: the keys its answer names, the text
 * each shows after its code, and a score's levels as its answer's `legend` shows them. */
struct ReadoutOptions {
    std::vector<std::string> keys, descs;
    json legend = json::array();
};

/* One rendered prompt piece, with byte ranges holding untrusted request text (state,
 * instructions, criteria) whose special-token spellings must be tokenised as literal text
 * rather than control tokens. */
struct ReadoutChunk {
    std::string text;
    std::vector<std::pair<size_t, size_t>> input_spans;

    void append(const std::string& s) { text += s; }
    void append(const char* s) { text += s; }
    void append_user(const std::string& s) {
        if (s.empty()) return;
        const size_t lo = text.size();
        text += s;
        input_spans.emplace_back(lo, text.size());
    }
};

struct ReadoutTemplate {
    const char* name;
    /* The release's checks of one question and its options; 400 for what it refuses. */
    int (*options)(const std::string& path, const std::string& type, const json& question,
                   ReadoutOptions* o, ApiError* err);
    /* The question's whole prompt as text, in the chunks the release tokenizes one by one (most
     * have one), with untrusted user text marked in `input_spans`; RAD_MEDIA_MARKER, once a
     * picture, where the release places `n_images` pictures. */
    std::vector<ReadoutChunk> (*prompt)(const json& state, const json& question,
                                        const ReadoutOptions& o,
                                        const std::vector<std::string>& codes, size_t n_images);
    /* Where a request's pictures are: none (a release that reads text only), the state's image
     * parts (GLiDE's split_state), or a top-level `images` array of data: URLs; and how many. */
    enum Images { kNoImages, kImagesInState, kImagesArray } images;
    size_t max_images;
    /* The longest prompt the release reads; a longer one is refused, never cut. */
    int64_t max_tokens;
    /* The answer from the question's distribution over its options. */
    json (*answer)(const ReadoutQuestion& q, const std::vector<double>& p);
};

/* Adds `t` to the templates readout.cpp finds by name; true, for a static initialiser. */
bool readout_template_add(const ReadoutTemplate* t);

/* Python's truth of a JSON value. */
inline bool py_truthy(const json& v) {
    if (v.is_null()) return false;
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_number()) return v.get<double>() != 0.0;
    if (v.is_string()) return !v.get<std::string>().empty();
    return !v.empty();
}

/* Shared answer arithmetic for distance-confidence readout families (Adjudex, pplx-decider):
 * P(true) for noul; top probability rescaled above uniform for choice; one minus expected distance
 * from the top level over uniform's baseline for score. */
inline json readout_distance_answer(const ReadoutQuestion& q, const std::vector<double>& p) {
    json a = json::object();
    a["type"] = q.type;
    if (q.type == "noul") {
        a["noul"] = p[1];
        return a;
    }
    const size_t n = p.size();
    size_t best = 0;
    for (size_t i = 1; i < n; ++i) if (p[i] > p[best]) best = i;
    json probs = json::object();
    for (size_t i = 0; i < n; ++i) probs[q.keys[i]] = p[i];
    a["probabilities"] = std::move(probs);
    if (q.type == "choice") {
        const double c = n == 1 ? 1.0 : (p[best] - 1.0 / n) / (1.0 - 1.0 / n);
        a["choice"] = q.keys[best];
        a["confidence"] = std::max(0.0, std::min(1.0, c));
        return a;
    }
    json legend = json::object();
    for (size_t i = 0; i < n; ++i) legend[q.keys[i]] = q.legend[i];
    a["legend"] = std::move(legend);
    double expected = 0.0, distance = 0.0, baseline = 0.0;
    const double mid = (double)(n - 1) / 2.0;
    for (size_t i = 0; i < n; ++i) {
        expected += (double)i * p[i];
        distance += p[i] * std::fabs((double)i - (double)best);
        baseline += std::fabs((double)i - mid);
    }
    baseline /= (double)n;
    a["score"] = expected;
    a["confidence"] = std::max(0.0, 1.0 - distance / baseline);
    return a;
}

}  /* namespace server */
}  /* namespace rad */
