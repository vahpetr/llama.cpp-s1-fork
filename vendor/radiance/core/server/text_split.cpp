/* text_split.cpp -- sentence and clause units of text that arrives in pieces (text_split.h). */
#include "text_split.h"
#include "rad_internal.h"

#include <cctype>
#include <cstdint>

namespace rad {
namespace server {

namespace {

/* The code point at `i` and its length in bytes; a byte that starts no valid sequence is read as
 * itself, one byte long, so malformed text still advances. */
uint32_t cp_at(const std::string& s, size_t i, size_t* len) {
    const unsigned char c = (unsigned char)s[i];
    auto cont = [&](size_t k) {
        return i + k < s.size() && ((unsigned char)s[i + k] & 0xC0) == 0x80;
    };
    if (c < 0x80) { *len = 1; return c; }
    if ((c & 0xE0) == 0xC0 && cont(1)) {
        *len = 2;
        return ((uint32_t)(c & 0x1F) << 6) | ((unsigned char)s[i + 1] & 0x3F);
    }
    if ((c & 0xF0) == 0xE0 && cont(1) && cont(2)) {
        *len = 3;
        return ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 6) |
               ((unsigned char)s[i + 2] & 0x3F);
    }
    if ((c & 0xF8) == 0xF0 && cont(1) && cont(2) && cont(3)) {
        *len = 4;
        return ((uint32_t)(c & 0x07) << 18) | ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 12) |
               ((uint32_t)((unsigned char)s[i + 2] & 0x3F) << 6) | ((unsigned char)s[i + 3] & 0x3F);
    }
    *len = 1;
    return c;
}

bool ends_sentence(uint32_t c) {
    switch (c) {
    case '.': case '!': case '?':
    case 0x3002:   /* 。 */
    case 0xFF01:   /* ！ */
    case 0xFF1F:   /* ？ */
    case 0xFF0E:   /* ． */
    case 0x2026:   /* … */
    case 0x0964:   /* । */
    case 0x0965:   /* ॥ */
    case 0x061F:   /* ؟ */
        return true;
    default:
        return false;
    }
}

bool ends_clause(uint32_t c) {
    switch (c) {
    case ',': case ';':
    case 0xFF0C:   /* ， */
    case 0xFF1B:   /* ； */
    case 0x060C:   /* ، */
    case 0x061B:   /* ؛ */
        return true;
    default:
        return false;
    }
}

/* What may follow a unit's closing punctuation and still belong to it. */
bool closes(uint32_t c) {
    switch (c) {
    case ')': case ']': case '}': case '"': case '\'':
    case 0x201D: case 0x2019: case 0x00BB:              /* ” ’ » */
    case 0x300D: case 0x300F: case 0xFF09: case 0x3011:  /* 」 』 ） 】 */
    case 0x300B: case 0x3009: case 0x3015: case 0xFF3D:  /* 》 〉 〕 ］ */
    case 0xFF5D:                                          /* ｝ */
        return true;
    default:
        return false;
    }
}

bool space_cp(uint32_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v' ||
           c == 0x00A0 || c == 0x3000;
}

/* A full stop that ends no sentence: one closing a common abbreviation or an initial. `word` is
 * the text from the last whitespace to the stop, the stop included. */
bool no_stop(std::string word) {
    while (!word.empty() && (word[0] == '(' || word[0] == '"' || word[0] == '\'' ||
                             word[0] == '['))
        word.erase(0, 1);
    const std::string low = ascii_lower(word);
    static const char* const kAbbrev[] = {
        "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "mt.", "vs.", "etc.", "e.g.",
        "i.e.", "inc.", "ltd.", "co.", "no.", "fig.", "approx.", "dept.", "est.",
    };
    for (const char* a : kAbbrev)
        if (low == a) return true;
    /* An initial or a run of them: "J." or "J.R.", each an upper-case letter and a stop. */
    if (word.size() >= 2 && word.size() % 2 == 0 && std::isupper((unsigned char)word[0])) {
        bool initials = true;
        for (size_t k = 0; k < word.size(); k += 2)
            initials = initials && std::isalpha((unsigned char)word[k]) && word[k + 1] == '.';
        if (initials) return true;
    }
    return false;
}

/* Step backward one UTF-8 code point before `pos` (bounded below by `lo`), returning its byte
 * offset and decoded value. An isolated continuation or invalid sequence steps back one byte. */
size_t prev_cp(const std::string& s, size_t lo, size_t pos, uint32_t* cp) {
    size_t p = pos - 1;
    size_t back = 0;
    while (p > lo && back < 3 && ((unsigned char)s[p] & 0xC0) == 0x80) {
        --p;
        ++back;
    }
    size_t len = 1;
    const uint32_t c = cp_at(s, p, &len);
    if (p + len == pos) {
        *cp = c;
        return p;
    }
    *cp = (unsigned char)s[pos - 1];
    return pos - 1;
}

std::string trim(const std::string& s, size_t a, size_t b) {
    while (a < b) {
        size_t n = 1;
        if (!space_cp(cp_at(s, a, &n))) break;
        a += n;
    }
    while (b > a) {
        uint32_t cp = 0;
        const size_t p = prev_cp(s, a, b, &cp);
        if (!space_cp(cp)) break;
        b = p;
    }
    return s.substr(a, b - a);
}

/* Whether a unit carries anything to say: some character that is no punctuation or space. */
bool says_something(const std::string& u) {
    for (size_t i = 0; i < u.size();) {
        size_t n = 1;
        const uint32_t c = cp_at(u, i, &n);
        i += n;
        if (space_cp(c) || ends_sentence(c) || ends_clause(c) || closes(c)) continue;
        if (c < 0x80 && std::ispunct((int)c)) continue;
        return true;
    }
    return false;
}

}  /* namespace */

std::vector<std::string> take_text_units(std::string* pending, TextSplit mode, bool final) {
    std::vector<std::string> out;
    std::string& s = *pending;
    auto push = [&](std::string u) {
        if (says_something(u)) out.push_back(std::move(u));
    };
    size_t start = 0;
    if (mode != TextSplit::None) {
        size_t i = 0;
        while (i < s.size()) {
            size_t n = 1;
            const uint32_t c = cp_at(s, i, &n);
            const bool term = ends_sentence(c) || (mode == TextSplit::Clause && ends_clause(c));
            if (!term) { i += n; continue; }
            /* The punctuation run: further stops and closing quotes or brackets. */
            size_t j = i + n;
            while (j < s.size()) {
                size_t m = 1;
                const uint32_t d = cp_at(s, j, &m);
                if (!(ends_sentence(d) || ends_clause(d) || closes(d))) break;
                j += m;
            }
            if (j == s.size()) {
                /* Whether the unit ended shows only in what comes next. */
                if (!final) break;
                i = j;
                continue;
            }
            size_t m = 1;
            const uint32_t next = cp_at(s, j, &m);
            const bool ascii = c < 0x80;
            bool boundary = ascii ? space_cp(next) : true;
            if (boundary && c == '.') {
                size_t w = i;
                while (w > start) {
                    uint32_t prev = 0;
                    const size_t p = prev_cp(s, start, w, &prev);
                    if (space_cp(prev)) break;
                    w = p;
                }
                boundary = !no_stop(s.substr(w, i + 1 - w));
            }
            if (!boundary) { i = j; continue; }
            push(trim(s, start, j));
            /* The next unit starts at its first character. */
            while (j < s.size()) {
                size_t k = 1;
                if (!space_cp(cp_at(s, j, &k))) break;
                j += k;
            }
            start = j;
            i = j;
        }
    }
    if (final) {
        push(trim(s, start, s.size()));
        s.clear();
    } else {
        s.erase(0, start);
    }
    return out;
}

namespace {

bool latin_letter(uint32_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= 0xC0 && c <= 0xD6) ||
           (c >= 0xD8 && c <= 0xF6) || (c >= 0xF8 && c <= 0x24F) || (c >= 0x1E00 && c <= 0x1EFF);
}

/* An ideograph, a kana or a Hangul syllable: a word each. */
bool cjk_word(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3041 && c <= 0x3096) ||
           (c >= 0x309D && c <= 0x309F) || (c >= 0x30A1 && c <= 0x30FA) ||
           (c >= 0x30FC && c <= 0x30FF) || (c >= 0xAC00 && c <= 0xD7A3);
}

}  /* namespace */

int64_t text_words(const std::string& text) {
    int64_t n = 0;
    bool in_word = false;
    for (size_t i = 0; i < text.size();) {
        size_t len = 1;
        const uint32_t c = cp_at(text, i, &len);
        if (latin_letter(c)) {
            if (!in_word) ++n;
            in_word = true;
        } else if ((c == '\'' || c == 0x2019) && in_word) {
            /* Inside a word only when a letter follows ("don't"); a closing quote ends it. */
            size_t m = 1;
            in_word = i + len < text.size() && latin_letter(cp_at(text, i + len, &m));
        } else {
            in_word = false;
            if (cjk_word(c)) ++n;
        }
        i += len;
    }
    return n;
}

std::vector<std::string> pack_text_units(const std::vector<std::string>& units, int64_t budget) {
    std::vector<std::string> out;
    int64_t words = 0;
    for (const std::string& u : units) {
        const int64_t w = text_words(u);
        if (!out.empty() && budget > 0 && words + w <= budget) {
            if (!u.empty() && !out.back().empty() && out.back().back() != ' ') {
                size_t len = 1;
                const uint32_t cp = cp_at(u, 0, &len);
                const unsigned char c = (unsigned char)u[0];
                const bool need_space =
                    !space_cp(cp) && !cjk_word(cp) && !ends_sentence(cp) && !ends_clause(cp) &&
                    (std::isalnum(c) || c == '"' || c == '\'' || c == '(' || c == '[' || c == '{' ||
                     (cp >= 0x80 && !closes(cp)));
                if (need_space) out.back() += ' ';
            }
            out.back() += u;
            words += w;
            continue;
        }
        out.push_back(u);
        words = w;
    }
    return out;
}

}  /* namespace server */
}  /* namespace rad */
