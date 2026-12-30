/* rad_decider.h -- the words a Decider request hands its plugin (RadBatch::plugin_words), and the
 * logits row the plugin answers in.
 *
 * roudone/Decider-4B (the JEV "pointer readout" family) reads one causal sequence a question,
 * `<|fim_prefix|> state <|fim_middle|> instructions (<|box_start|> option <|box_end|>)* <|fim_suffix|>`,
 * and scores option j from the backbone's final-norm rows at the question's `<|fim_suffix|>` (the
 * decide token) and at option j's `<|box_end|>`:
 *
 *     logit_j = (Wk h[opt_j] + bk) . (Wq h[decide] + bq) / sqrt(D)
 *
 * The server builds the sequence (core/server/adapters/decider.cpp) and hands the plugin the
 * positions. The plugin (arch/decider) writes the bias-free projections into the sequence's logits
 * row as f32: Wq h[decide] in columns [0, D), and Wk h[opt_j] in [(j + 1) D, (j + 2) D). The
 * server reads them back (Request::token_scores) and adds the biases, the dot products and the
 * softmax in double, so nothing on the answer's path is rounded to bf16 after the backbone.
 *
 * Plain C, like every abi/ header: the plugin is built apart from the engine.
 */
#ifndef RAD_DECIDER_H
#define RAD_DECIDER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    RAD_DECIDER_DIM         = 256,     /* the pointer head's width (the release's dp) */
    RAD_DECIDER_MAX_OPTIONS = 255,     /* schema.py's MAX_OPTIONS */
    /* The longest sequence: the bundle server's max_model_len, and the head's gather bound. */
    RAD_DECIDER_MAX_PROMPT  = 12288,
    /* Logits-row columns the answer takes at most: the q row and one k row an option. */
    RAD_DECIDER_MAX_COLS    = RAD_DECIDER_DIM * (RAD_DECIDER_MAX_OPTIONS + 1)
};

/* A sequence's words. Word 0 is the engine's (RadBatch::plugin_words). */
enum {
    RAD_DECIDER_W_ROW    = 0,   /* the sequence's logits row this step, written by the engine */
    RAD_DECIDER_W_N      = 1,   /* the sequence's tokens */
    RAD_DECIDER_W_K      = 2,   /* options */
    RAD_DECIDER_W_POS    = 3,   /* [k + 1]: the decide position, then each option's </opt> */
    RAD_DECIDER_MAX_WORDS = RAD_DECIDER_W_POS + 1 + RAD_DECIDER_MAX_OPTIONS
};

#ifdef __cplusplus
}
#endif

#endif /* RAD_DECIDER_H */
