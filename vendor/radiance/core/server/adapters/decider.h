/* decider.h -- POST /v1/systemone for roudone/Decider-4B (the JEV pointer-readout models), served
 * by arch/decider: a Qwen3.5 trunk with the pointer head on the card (abi/rad_decider.h).
 *
 * This file is a C++ rewrite of the release's own request handling, kept to its behaviour since the
 * model was trained on exactly that text and the clients read exactly those answers:
 *   jev_runtime/schema.py   render, option_text, to_record (the text), the answer forms
 *   jev_runtime/model.py    user_tokens (the `<|name|>` escape), encode, rows_of (the token rows)
 *   vllm-fast-text/server.py  prepare (the request checks and limits), readout (the answers)
 * Every refusal the release answers 422 is a 422 here, which System One clients read as "the
 * request itself is invalid", not "the endpoint is down".
 *
 * Each question is its own causal sequence, the state first; the server submits the first alone
 * so the rest find the state in the prefix cache.
 */
#pragma once

#include "server/oai.h"

#include <string>
#include <vector>

namespace rad {
namespace server {

/* The container's head settings (decision.decider.*; the engine copies them here). */
struct DeciderSettings {
    double              temperature = 1.0;
    std::vector<double> q_bias, k_bias;    /* the pointer head's biases, RAD_DECIDER_DIM each */
    bool ok() const;
};

struct DeciderQuestion {
    std::string name, type;                /* type: noul | choice | score */
    std::vector<std::string> keys;         /* choice: its keys, in the request's order */
    json legend = json::object();          /* score: "0".."n-1" -> the level's text */
    std::vector<int32_t> ids;              /* the whole sequence: state, then this question */
    int32_t decide = 0;                    /* the decide token's position (the last) */
    std::vector<int32_t> options;          /* each option's </opt> position */
};

struct DeciderRequest {
    std::vector<DeciderQuestion> questions;
    int64_t expanded_tokens = 0;           /* every sequence's length together */
};

/* Parse, check and build every question's sequence as server.py's prepare does. 422 for what the
 * release refuses. */
int parse_decider_request(const std::string& body, const ITokenizer& tok, const OaiLimits& lim,
                          const std::string& model_id, DeciderRequest* out, ApiError* err);

/* The words the plugin reads for one question (abi/rad_decider.h), word 0 left to the engine. */
std::vector<int32_t> decider_words(const DeciderQuestion& q);

/* The logits-row columns the answer reads: the q row and one k row an option. */
std::vector<int32_t> decider_score_ids(const DeciderQuestion& q);

/* One question's answer from the columns above (in that order): biases, the scaled dot products
 * and the softmax at the temperature, in double, in server.py readout()'s form. */
int decider_answer(const DeciderQuestion& q, const std::vector<float>& cols,
                   const DeciderSettings& s, json* out, ApiError* err);

/* Python's str() of a JSON scalar, and schema.py render() of any JSON value. Exposed for tests. */
std::string decider_py_str(const json& v);
std::string decider_render(const json& v, int indent = 0);

}  /* namespace server */
}  /* namespace rad */
