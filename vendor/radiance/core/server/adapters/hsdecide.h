/* hsdecide.h -- POST /v1/systemone for hs-decide-1-flash (hindsight-ai), a decision model
 * fine-tuned from Qwen3.5-0.8B and served by the qwen35 plugins as they are.
 *
 * The model reads one prompt a request: the state and every question's block in one user turn, and
 * an assistant turn of one line a question, `Q1:`, `Q2:`, ...; each question is answered at the
 * colon that ends its line, a softmax over its options' code tokens. Attention is causal and the
 * lines before a question's colon are fixed text, so that colon's logits are the last position's
 * of the prompt cut there. That is d1's readout (systemone.h): one engine request a question, the
 * prompt up to its colon, the turn before the answer lines shared through the prefix cache, each
 * reading its codes' logits (Request::token_scores).
 *
 * This file is a C++ rewrite of the release's own typed_render.py (the prompt, the codes, the
 * slots), typed.py and schema.py (the answers), the `serving/` folder of its repository, checked
 * against tests/data/golden/hsdecide_cases.json, which tests/mkhsdecidegolden.py makes from that
 * package: every token id and every answer value.
 *
 * Served only when the container declares it (`--set decision.type=hsdecide` at convert, which
 * reads decision.json beside the checkpoint).
 */
#pragma once

#include "server/oai.h"

#include <string>
#include <vector>

namespace rad {
namespace server {

struct HsDecideQuestion {
    std::string name, type;                     /* type: noul | score | choice */
    /* The answer's probability keys in the release's order: "false","true"; "0".."n-1"; the
     * option names as the request gave them. */
    std::vector<std::string> keys;
    json criteria = json::array();              /* score: the levels as sent, the answer's legend */
    int32_t slot = 0;                           /* this question's colon, an index into ids */
    /* The ids read at the slot, and per key the indices of its code's spellings among them. */
    std::vector<int32_t>             candidates;
    std::vector<std::vector<size_t>> groups;
};

struct HsDecideRequest {
    std::vector<int32_t>          ids;          /* the whole prompt */
    std::vector<HsDecideQuestion> questions;
    int32_t trunk = 0;                          /* ids before the first answer line */
};

/* The 255 choice codes of this tokenizer: A..Z, then the two-letter uppercase codes that are one
 * token both bare and after a space, in alphabetical order. RAD_E_UNSUPPORTED with fewer. */
int hsdecide_codes(const ITokenizer& tok, std::vector<std::string>* out);

/* Parse and render. A request over `max_request_tokens` or kMaxDecisionQuestions is refused with
 * the code `max_tokens_exceeded`, the one refusal System One clients answer by sending less. */
int parse_hsdecide_request(const std::string& body, const ITokenizer& tok, const OaiLimits& lim,
                           const std::string& model_id, const std::vector<std::string>& codes,
                           int64_t max_request_tokens, HsDecideRequest* out, ApiError* err);

/* The refusal above, for a limit the server finds after parsing (admission places). */
ApiError hsdecide_overflow(const std::string& why);

/* One question's answer from its candidates' raw logits. A non-finite logit is an error. */
int hsdecide_answer(const HsDecideQuestion& q, const std::vector<double>& logits, json* out,
                    ApiError* err);

}  /* namespace server */
}  /* namespace rad */
