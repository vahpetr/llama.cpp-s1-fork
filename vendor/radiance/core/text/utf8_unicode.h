/* utf8_unicode.h -- small UTF-8 Unicode classification/trim helpers backed by core/text/tokenizer.cpp.
 *
 * Quarantines vendor/llama/src/unicode.h behind a clean header so callers outside core/text/
 * (such as core/server/) never include llama.cpp's unicode header directly or transitively.
 */
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace rad {

/* Trim leading and trailing Unicode whitespace (matching Python's str.strip(), including
 * ASCII 0x1C..0x1F) from a UTF-8 string. */
std::string utf8_trim_unicode(std::string_view s);

/* True iff `s` decodes to exactly one Unicode letter codepoint (Python's len(s) == 1 && s.isalpha()). */
bool utf8_is_single_letter(std::string_view s);

/* A codepoint of a UTF-8 string, its UTF-8 spelling, and two of its classes: whitespace as
 * Python's str.isspace() has it (utf8_trim_unicode's), and a letter or number (general category
 * L* or N*). */
struct Utf8Cp {
    uint32_t    cp = 0;
    std::string text;
    bool        space = false;
    bool        letter_or_number = false;
};
std::vector<Utf8Cp> utf8_codepoints(std::string_view s);

}  /* namespace rad */
