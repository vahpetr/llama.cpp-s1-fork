/* readout.h -- POST /v1/systemone for the 255-code decision readout models (GLiDE, PKU-KCL-Meteor,
 * Adjudex, pplx-decider): each question's prompt, and its answer from the plugin's readout row.
 *
 * Every question is its own prompt, the state in it, read whole in one step by the readout plugin
 * (arch/readout_bf16, arch/readout_w8a8), which returns the 255 readout values of the prompt's
 * last token as the request's pooled row. The question's first k values (k its option count) over
 * the release's temperature, softmaxed, are its distribution. The prompt and the answer's form are
 * each release's own, by its template (`decision.readout.template`, readout_template.h): a C++
 * rewrite of the release's prompt and answer code, its strings kept as they are, since the model
 * was trained on exactly that text.
 *
 * Served only when the container declares the readout (`decision.type` = `readout`, which
 * rad-convert writes from decision_config.json with --arch readout).
 */
#pragma once

#include "server/oai.h"

#include <memory>
#include <string>
#include <vector>

namespace rad {
namespace server {

/* The container's readout settings (decision.readout.*; the engine copies them here). */
struct ReadoutSettings {
    std::string              tmpl;          /* the template's name (readout_template.h) */
    double                   temperature = 1.0;
    std::vector<std::string> codes;         /* the 255 answer codes, in readout order */
    bool ok() const { return !tmpl.empty() && codes.size() == 255 && temperature > 0.0; }
};

struct ReadoutQuestion {
    std::string name, type;                 /* type: choice | noul | score */
    /* The options in prompt (readout) order, as the template orders them: a choice's keys, a
     * noul's "true" and "false", a score's levels "0".."n-1"; and a score's levels as its answer's
     * `legend` shows them. */
    std::vector<std::string> keys;
    json                     legend = json::array();
    std::vector<int32_t>     tokens;        /* the whole prompt */
    /* Its pictures, processed and placed (Request::media); null for a text prompt. */
    std::shared_ptr<mm::PromptMedia> media;
};

struct ReadoutRequest {
    std::vector<ReadoutQuestion> questions;
    int64_t input_tokens = 0;
};

/* Parse, validate and build every question's prompt by the container's template. 400 for what the
 * release refuses, and for a prompt longer than its limit or this deployment's step. */
int parse_readout_request(const std::string& body, const OaiDeps& d, const OaiLimits& lim,
                          const std::string& model_id, const ReadoutSettings& s,
                          int64_t max_tokens, ReadoutRequest* out, ApiError* err);

/* One question's answer from its readout row (the plugin's pooled row of 255 values): a softmax
 * over its first k at the temperature, in the release's answer form. A non-finite value is an
 * error. */
int readout_answer(const ReadoutQuestion& q, const std::vector<float>& row,
                   const ReadoutSettings& s, json* out, ApiError* err);

}  /* namespace server */
}  /* namespace rad */
