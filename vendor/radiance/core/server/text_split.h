/* text_split.h -- text that arrives in pieces, cut into the units a speech model reads one at a
 * time: sentences, or clauses (text_split.cpp).
 *
 * The realtime speech session (speech_stream.cpp) is sent text as a client produces it, a language
 * model's tokens or a typist's keystrokes, and speaks each unit as soon as it is complete, so the
 * first audio does not wait for the whole text. A unit is complete once the text after its closing
 * punctuation shows that it ended; the end of the input ends the last one.
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace rad {
namespace server {

enum class TextSplit {
    None,       /* no cutting: the whole input is one unit */
    Sentence,   /* after . ! ? and their CJK, Indic and Arabic forms */
    Clause,     /* also after , ; and their full-width and Arabic forms */
};

/* The complete units at the front of `*pending`, trimmed, in order; `*pending` keeps the rest.
 * With `final` (the input has ended) the rest is a unit too and `*pending` is left empty.
 *
 * A unit ends at its closing punctuation together with any run of punctuation and closing quotes
 * or brackets after it ("Really?!", "he said.”"). After ASCII punctuation the end needs
 * whitespace to follow, so "3.14" and "a.b" do not end one; after full-width, CJK, Indic or Arabic
 * punctuation any next character does, since those scripts put no space there. A full stop after a
 * common abbreviation (Dr., Mr., e.g., etc.) or an initial (J., J.R.) ends nothing. A unit with
 * nothing to say (only punctuation) is dropped. */
std::vector<std::string> take_text_units(std::string* pending, TextSplit mode, bool final);

/* A text's length in words as Ming-3.0-tts's frontend counts it (get_semantic_length): a run of
 * Latin letters, apostrophes inside it, is one; so is each CJK ideograph, kana and Hangul
 * syllable; digits, punctuation and every other script count nothing. */
int64_t text_words(const std::string& text);

/* `units` in order as pieces of at most `budget` words (text_words): a unit joins the piece before
 * it while the two together stay within the budget, and a unit longer than the budget is a piece
 * of its own, never cut. Joined with a space before a unit that starts with a Latin letter or a
 * digit, and nothing otherwise (Ming's append_text_fragment). `budget` <= 0: each unit its own
 * piece. */
std::vector<std::string> pack_text_units(const std::vector<std::string>& units, int64_t budget);

}  /* namespace server */
}  /* namespace rad */
