/* rad_align.h -- the words a forced-alignment request hands its plugin (RadBatch::plugin_words),
 * and the pooled row the plugin answers in.
 *
 * An aligner (RadAudioFormat::align_prompt; arch/qwen3asr_bf16 for Qwen3-ForcedAligner) reads one
 * sequence a clip: the clip, then each word of its transcript followed by two markers. The server
 * builds the sequence (core/server/speech_align.cpp) and hands the plugin where the markers are;
 * the plugin answers, in marker order, each marker's class, which the server turns into time.
 *
 * The pooled row holds RAD_ALIGN_MAX_MARKERS (class, logit) pairs, the int32 class in the first
 * float's bits and its logit in the second: the (id, value) plane row_topk writes, copied byte for
 * byte. The server reads the bits back; nothing converts them.
 *
 * Plain C, like every abi/ header: the plugin is built apart from the engine.
 */
#ifndef RAD_ALIGN_H
#define RAD_ALIGN_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    /* Markers a sequence: two a word, so 2048 words, past what five minutes of speech holds. */
    RAD_ALIGN_MAX_MARKERS = 4096,
    RAD_ALIGN_POOLED      = 2 * RAD_ALIGN_MAX_MARKERS
};

/* A sequence's words. Word 0 is the engine's (RadBatch::plugin_words). */
enum {
    RAD_ALIGN_W_ROW     = 0,   /* written by the engine */
    RAD_ALIGN_W_N       = 1,   /* the sequence's tokens */
    RAD_ALIGN_W_K       = 2,   /* markers */
    RAD_ALIGN_W_MARKERS = 3,   /* [k]: each marker's position in the sequence, in order */
    RAD_ALIGN_MAX_WORDS = RAD_ALIGN_W_MARKERS + RAD_ALIGN_MAX_MARKERS
};

#ifdef __cplusplus
}
#endif

#endif /* RAD_ALIGN_H */
