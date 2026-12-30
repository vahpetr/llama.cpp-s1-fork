/* tokenizer_util.h -- shared byte-level, string-replace and metaspace helpers for
 * core/text/tokenizer.cpp and tools/tokref.cpp. Not regex or BPE (which tokref keeps independent).
 */
#pragma once
#include "text/tokenizer.h"
#include "llama/src/unicode.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace rad {
namespace tokutil {

struct ByteLevelAlphabet {
    std::string to_utf8[256];                         /* byte -> its 1-2 byte UTF-8 spelling */
    std::unordered_map<std::string, uint8_t> from;    /* and back */
    int16_t  byte_of_cpt[0x144];                      /* codepoint -> byte, or -1 */

    ByteLevelAlphabet() {
        bool taken[256] = { false };
        for (int16_t& b : byte_of_cpt) b = -1;
        auto give = [&](int b, uint32_t cpt) {
            to_utf8[b] = unicode_cpt_to_utf8(cpt);
            from[to_utf8[b]] = (uint8_t)b;
            byte_of_cpt[cpt] = (int16_t)b;
            taken[b] = true;
        };
        for (int b = 0x21; b <= 0x7E; ++b) give(b, (uint32_t)b);   /* '!' .. '~'  */
        for (int b = 0xA1; b <= 0xAC; ++b) give(b, (uint32_t)b);   /* U+00A1..AC  */
        for (int b = 0xAE; b <= 0xFF; ++b) give(b, (uint32_t)b);   /* U+00AE..FF  */
        uint32_t n = 0;
        for (int b = 0; b < 256; ++b) if (!taken[b]) give(b, 256 + n++);
    }
};

inline const ByteLevelAlphabet& alphabet() {
    static const ByteLevelAlphabet a;
    return a;
}

inline std::string byte_encode(std::string_view raw) {
    const ByteLevelAlphabet& a = alphabet();
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char c : raw) out += a.to_utf8[c];
    return out;
}

inline constexpr const char* k_metaspace = "\xe2\x96\x81";   /* U+2581 LOWER ONE EIGHTH BLOCK */

inline void replace_all(std::string& s, std::string_view from, std::string_view to) {
    if (from.empty()) return;
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    for (;;) {
        size_t j = s.find(from, i);
        if (j == std::string::npos) { out.append(s, i, std::string::npos); break; }
        out.append(s, i, j - i);
        out.append(to);
        i = j + from.size();
    }
    s.swap(out);
}

/* `at_start`: the words are the text's first segment. HuggingFace's "first" scheme prepends only
 * there (a segment after a special token has a non-zero original offset); "always" prepends to
 * every segment. Either prepends only to a word that does not already start with a space, or (when
 * `check_rep` is set) the replacement itself, which an earlier normaliser (Replace " " -> U+2581)
 * may have already written. */
inline void apply_metaspace(std::vector<std::string>& words, const VocabStep& s, bool at_start,
                            bool check_rep = true) {
    const std::string rep = s.arg0.empty() ? std::string(k_metaspace) : s.arg0;
    const int64_t prepend = s.iarg;            /* 0 never, 1 first, 2 always */
    const bool    split   = (s.flags & 1) != 0;

    for (size_t i = 0; i < words.size(); ++i) {
        std::string& w = words[i];
        if (prepend == 2 || (prepend == 1 && i == 0 && at_start)) {
            if (w.empty() ||
                (w.compare(0, 1, " ") != 0 && (!check_rep || w.compare(0, rep.size(), rep) != 0)))
                w.insert(0, " ");
        }
        replace_all(w, " ", rep);
    }
    if (!split) return;
    std::vector<std::string> out;
    for (const std::string& w : words) {
        size_t i = 0;
        while (i < w.size()) {
            size_t j = w.find(rep, i + (w.compare(i, rep.size(), rep) == 0 ? rep.size() : 0));
            if (j == std::string::npos) { out.push_back(w.substr(i)); break; }
            out.push_back(w.substr(i, j - i));
            i = j;
        }
        if (w.empty()) out.push_back(w);
    }
    words.swap(out);
}

}  /* namespace tokutil */
}  /* namespace rad */
