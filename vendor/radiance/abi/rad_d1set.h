/* rad_d1set.h -- the words a d1 `set` request hands its plugin (RadBatch::plugin_words), and the
 * pooled row the plugin answers in.
 *
 * LiquidAI's d1-2B (arch/d1set) reads one sequence a group of questions: the state, then up to
 * d1_set_size questions packed after it, `[state][q1]..[qN]`, each ending at its answer slots. On
 * the full-attention layers the state reads the whole row and every question reads the state and
 * itself, both ways; the sliding-window and convolution layers stay causal over the packed row.
 * The server (core/server/adapters/d1set.cpp) builds the row and hands the plugin what the tokens
 * do not say: the full-attention layers' runs, where the answer slots sit, which vocabulary ids each
 * code slot is read at, and how wide each read's pointer is.
 *
 * The plugin answers in the sequence's pooled row, f32, at offsets the words name:
 *   - a code slot's raw logits at its candidate ids: the final-normed slot row dotted with the tied
 *     embedding's rows, summed in f32 (the server rounds them to bf16, as the release's bf16 head
 *     does). The log-normaliser is not needed: every option of a slot shares it, so it cancels in
 *     the softmax over the options;
 *   - a read slot's pointer logits: the final-normed slot row dotted with the final-normed rows of
 *     the state positions [0, width), in f32, unscaled (the server divides by sqrt(hidden)).
 *
 * Plain C, like every abi/ header: the plugin is built apart from the engine.
 */
#ifndef RAD_D1SET_H
#define RAD_D1SET_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    /* The pooled row's width in floats: what one sequence's code candidates and pointer rows may
     * fill together. The server splits nothing to fit; a group that would pass it is refused. */
    RAD_D1SET_POOLED = 1 << 18,
    /* Words a sequence, past the header: the gathered key rows dominate, (questions + 2) x the
     * sequence's length at most, at 16 questions. The plugin declares this times its max_tok
     * plus a fixed reserve; the server refuses a group past it. */
    RAD_D1SET_KEY_FACTOR = 18,
    RAD_D1SET_WORD_RESERVE = 1 << 16,
    /* A sequence's answer slots, and its candidate ids all slots together. */
    RAD_D1SET_MAX_SLOTS = 4096,
    RAD_D1SET_MAX_CANDS = 1 << 15,
    /* A slot's dot products run at a fixed width (a kernel sees its ranged parameter at the
     * band's upper bound, never the issued value): 8, 64, or 512-wide chunks. A slot holds
     * rad_d1set_pad(n) pooled columns; the columns past n are scratch the server never reads. */
    RAD_D1SET_CHUNK = 512
};

/* The pooled columns a slot of n candidates (or n pointer rows) holds. */
static inline long long rad_d1set_pad(long long n) {
    return n <= 8 ? 8 : n <= 64 ? 64
                      : (n + RAD_D1SET_CHUNK - 1) / RAD_D1SET_CHUNK * RAD_D1SET_CHUNK;
}

/* A sequence's header. Word 0 is the engine's (its row in `out_ids`, RadBatch::plugin_words). */
enum {
    RAD_D1SET_W_ROW     = 0,  /* written by the engine */
    RAD_D1SET_W_LEN     = 1,  /* the sequence's tokens */
    RAD_D1SET_W_ENTRIES = 2,  /* E: full-attention runs (attn_cross entries) */
    RAD_D1SET_W_KROWS   = 3,  /* NK: key rows gathered for them */
    RAD_D1SET_W_CODES   = 4,  /* K: code slots */
    RAD_D1SET_W_READS   = 5,  /* R: read slots */
    RAD_D1SET_W_WIDTH   = 6,  /* W: state positions a read's pointer scores, from 0 */
    RAD_D1SET_W_CANDS   = 7,  /* NC: candidate ids, all code slots together */
    RAD_D1SET_W_HEADER  = 8
};

/* The body, in order, every index relative to the sequence's first row:
 *   cu_q    [E + 1]   each run's query rows, [cu_q[e], cu_q[e + 1]), increasing and covering
 *                     [0, LEN) in order (a run's output lands in place)
 *   cu_k    [E + 1]   each run's rows of the gathered keys, [cu_k[e], cu_k[e + 1])
 *   keys    [NK]      the sequence rows the gathered keys are taken from
 *   slots   [K + R]   the code slots' rows, then the read slots'
 *   codes   [3 K]     per code slot: its candidate count, its first candidate in `cands`, and its
 *                     first column in the pooled row
 *   reads   [R]       per read slot: its first column in the pooled row (W columns)
 *   cands   [NC]      the candidate ids
 *   zero    [1]       0: lora_expand's slot index */

#ifdef __cplusplus
}
#endif

#endif /* RAD_D1SET_H */
