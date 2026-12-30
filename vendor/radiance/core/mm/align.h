/* align.h -- a transcript's word times, from the two heads an audio encoder leaves behind.
 *
 * An encoder whose decoder cross-attends over the clip generates the transcript and times it in
 * the same pass: the word-timestamp head's CTC logits per encoder row and the word-boundary head's
 * logit pair per spectrogram frame ride back on the item (RadEncoderDecl::align_out / bound_out,
 * read into Item::align / Item::bound by core/engine_mm.cpp), because the transcript they time is
 * the decoder's and does not exist until after them. This file is the other half: given the text
 * and those logits, the words and the seconds each one covers, as the reference processor's
 * align_word_timestamps computes them.
 *
 * The shape of it, and what is easy to get wrong:
 *
 *   The words are cut first and each is mapped to the alignment vocabulary's ids, which is not the
 *   text model's: a word the alignment vocabulary cannot spell contributes no label and is left
 *   out of the times (a punctuation-only "word", most often). Blanks are dropped, so a word's
 *   labels are the ones between its blanks.
 *
 *   A frame carries one label, or two when the same label repeats -- so a text too long for the
 *   clip's rows is aligned with every frame split in two, which is what `split` below is. The
 *   split is the reference's: the first of 1 and 2 that fits `rows * split >= labels + repeats`,
 *   and a refusal when neither does.
 *
 *   The CTC alignment is torchaudio's forced_align, whose dynamic program is ported cell for cell
 *   in align.cpp: the expanded lattice of blanks and labels, the band that only the reachable
 *   states enter, the optional blank skip between two *different* labels, and the choice between
 *   the last two states at the end. Its paths are then merged into one span per run of equal
 *   labels (merge_tokens), which is where a word's time comes from: its first label's span's start
 *   and its last label's span's end.
 *
 *   Those are the word-timestamp head's times, in encoder rows scaled back to spectrogram frames.
 *   The word-boundary head refines each boundary to the frame it places it at, by a dynamic program
 *   that keeps every word in order, at least `min_duration` frames long and within `window` frames
 *   of its CTC anchor, charging `penalty` per frame away from the anchor. When no placement
 *   satisfies that (very fast speech), the CTC times stand and `why` says so.
 *
 *   Seconds are whole frames times the extractor's hop over its rate, rounded to two decimals, so
 *   a time is a 10 ms frame and the rounding only removes float noise.
 */
#ifndef RAD_MM_ALIGN_H
#define RAD_MM_ALIGN_H

#include <cstdint>
#include <string>
#include <vector>

namespace rad {

class Tokenizer;

namespace mm {

struct Item;

/* One timed word: its text as the transcript spells it, and its start and end in seconds. */
struct AlignWord {
    std::string text;
    double start = 0, end = 0;
};

/* What an encoder's alignment needs to know, all of it from the container: the feature extractor's
 * hop and rate, the encoder's subsampling factor, the alignment vocabulary's blank and the three
 * constants the reference processor states (its word-boundary window in frames, the penalty per
 * frame away from the CTC anchor, and a word's minimum length). */
struct AlignConfig {
    int64_t hop = 160, rate = 16000;
    int64_t merge = 8;
    int32_t blank = -1;
    double  window = 48, penalty = 0.05;
    int64_t min_duration = 6;
    /* AlignConfig::alignable: every number the alignment needs is present. */
    bool alignable() const { return blank >= 0 && merge > 0 && hop > 0 && rate > 0; }
};

/* The words of `text` with their times, timed on `item`'s alignment logits.
 *
 * `split` is the architecture plugin's rad_arch_align_words answer for the language and `text`
 * (RAD_ALIGN_WORDS_SPACE or RAD_ALIGN_WORDS_TOKEN): where the words are cut. The language itself
 * is the caller's, not this function's -- it has already been spent on choosing `split`. `at` is a `Tokenizer`
 * over the ALIGNMENT vocabulary, which spells the labels, and `tok` the text model's, whose pieces
 * are the words of a language written without spaces.
 *
 * `frames` is the clip's real spectrogram frames -- the attention mask's sum -- and the rows the
 * alignment runs over are `ceil(frames / cfg.merge)`, which is the reference's own count and not
 * the encoder's: the two differ when the frame count is a whole number of rows.
 *
 * Returns RAD_OK with the words it could time in `out` (empty when the text has no label at all).
 * A placement the boundaries cannot satisfy is NOT an error: `why` says what could not be done and
 * the CTC times stand, still returned. Only a missing input -- no alignment logits, no alignment
 * vocabulary -- is a negative status. */
int align_words(const Item& item, const std::string& text, int split,
                int64_t frames, const AlignConfig& cfg, const Tokenizer* at, const Tokenizer* tok,
                std::vector<AlignWord>* out, std::string* why);

}  /* namespace mm */
}  /* namespace rad */

#endif /* RAD_MM_ALIGN_H */