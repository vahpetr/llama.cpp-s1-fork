/* speech_align.h -- the text side of forced alignment (POST /v1/audio/align): a transcript's words
 * as the aligner reads them, the prompt that carries them, and the times its answer becomes.
 *
 * The model side is the plugin's (RadAudioFormat::align_*, abi/rad_align.h). What is here is
 * Qwen3-ASR's reference processor (transformers' processing_qwen3_asr: split_words_for_alignment's
 * default tokenizer and _fix_timestamps), so a word list and its times are the reference's own.
 */
#pragma once

#include "server/iface.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace rad {
namespace mm { struct Item; }
namespace server {

struct PromptInput;

/* The transcript's words: a CJK ideograph is a word of its own, whitespace ends a word, and of
 * everything else only letters, numbers and the apostrophe are kept (punctuation is dropped, not
 * a break: "U.S." is "US"). */
std::vector<std::string> align_words(std::string_view text);

/* The markers' times made non-decreasing as the reference does: the longest non-decreasing run
 * stands, and each block of the rest is snapped to its nearer neighbour (two or fewer) or
 * interpolated between its neighbours (more), truncated to whole milliseconds. */
std::vector<int64_t> align_fix_times(const std::vector<int64_t>& raw_ms);

/* The alignment prompt: `f.align_prompt` with {audio} the clip's placeholder run and {words}
 * each word (tokenised as text, no control tokens parsed) followed by two markers. `markers`
 * gets each marker's position in the prompt, in order. RAD_E_INVAL when the template has no
 * {audio} slot. */
int align_prompt(const SpeechFormat& f, ITokenizer& tok, const std::shared_ptr<mm::Item>& item,
                 const std::vector<std::string>& words, PromptInput* out,
                 std::vector<int32_t>* markers);

}  /* namespace server */
}  /* namespace rad */
