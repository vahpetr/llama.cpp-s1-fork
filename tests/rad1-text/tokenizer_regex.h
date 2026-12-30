// [TAG_RAD1_TEXT] DIAG 0618. Adapted from Radiance 9de96b5f, core/text/tokenizer_regex.h.
// Copyright 2026 Deadcode and the radiance contributors, Apache-2.0.
// Only expose compilation, matching and UTF-8 validation. See README.md for sources and notices.
/* tokenizer_regex.h -- the pre-tokeniser pattern compiler.
 *
 * A tokenizer.json `Split` carries a regex in Oniguruma's Ruby syntax, and HuggingFace tokenizers
 * runs it through Oniguruma's backtracking matcher. This compiles the same pattern into a DFA over
 * codepoint classes that reports the same matches:
 *
 *   - Unicode properties are Oniguruma's own (tokenizer_ucd.h), so `\p{L}`, `\s`, `\w` and the
 *     `(?i)` orbits mean what they mean there.
 *   - Alternation is leftmost-first, not leftmost-longest: the DFA carries its NFA threads in
 *     priority order and a match cuts every lower thread, giving backtracking order without
 *     backtracking (the RE2 / regex-automata construction). Lazy quantifiers reverse the priority.
 *   - One-codepoint lookaround (`\s+(?!\S)`, `(?=[\p{L}])`, `(?<=x)`), `^`, `$`, `\A`, `\z`, `\b`
 *     and `\B` are assertions on the neighbouring codepoints. The state carries what it needs of
 *     the previous codepoint, and a lookahead is decided on the transition that reads the next
 *     one, so a match is reported one transition late.
 *   - find_iter follows Oniguruma's iteration, empty matches included: each match is the leftmost
 *     one, and an empty match at the end of the previous match is skipped by one codepoint, as
 *     the `onig` crate does.
 *
 * Anything else is refused at compile time with the construct named: backreferences, atomic
 * groups, possessive quantifiers except where the greedy reading provably matches the same (one
 * class at the top level, followed only by classes it shares no codepoint with, as in Ling-3.0's
 * pattern), lookaround wider than one codepoint, unbounded repetition of
 * something that can match empty, `(?i)` over a character that folds to several (U+00DF vs "ss"),
 * and properties the tables do not carry. There is no fallback matcher; a pattern that does not
 * compile fails the vocabulary load.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace rad1_text_impl {

/* [begin, end) in bytes. */
struct TokSpan { uint32_t begin, end; };

class TokRegex {
public:
    ~TokRegex();

    /* Zero on success, -1 with `why` saying which construct at which byte. */
    static int compile(std::string_view pattern, std::unique_ptr<TokRegex>* out, std::string* why);

    /* Every match Oniguruma's find_iter reports over `text`, appended in order. `text` must be
     * canonical UTF-8 (utf8_is_canonical); the tokeniser validates before it splits. */
    void find_iter(std::string_view text, std::vector<TokSpan>& out) const;

    const std::string& pattern() const { return pattern_; }
    size_t n_states() const;
    size_t n_classes() const;

private:
    TokRegex() = default;
    struct Dfa;
    std::string          pattern_;
    std::unique_ptr<Dfa> dfa_;
};

/* Reject invalid, overlong and surrogate sequences before splitting. */
bool utf8_is_canonical(std::string_view s);

}  /* namespace rad1_text_impl */
