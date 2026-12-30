// [TAG_RAD1_TEXT] DIAG 0618. Adapted from Radiance 9de96b5f,
// core/text/tokenizer.cpp and core/text/tokenizer_util.h.
// Copyright 2026 Deadcode and the radiance contributors, Apache-2.0.
// Byte mapping and BPE also credit the ggml authors. See README.md.
// Keep the two plain-text chains. The caller supplies parsed vocabulary
// records. No runtime, chat rendering, template markers or request cache.
#include "tokenizer.h"
#include "../rad1-catalog.h"
#include "tokenizer_nfc.h"
#include "tokenizer_ucd.h"
#include "utf8.h"

#include <algorithm>
#include <stdexcept>

namespace rad1_text_impl {
namespace {

enum : uint8_t { normal = 1, unknown = 2, control = 3, user_defined = 4 };

void require(bool valid, const char * why) {
    if (!valid) {
        throw std::invalid_argument(why);
    }
}

bool step(const rad1_vocab_step & s, uint32_t kind, const char * pattern = "", int64_t arg = 0) {
    return s.kind == kind && s.flags == 0 && s.arg0 == pattern && s.arg1.empty() && s.iarg == arg;
}

// The baked Split and DigitGroups3 rows identify distinct input rules.
// Never run a guessed regex or substitute one for an unsupported step.
const std::string & split_pattern(const rad1_vocab & v) {
    const auto & s = v.steps;
    const bool flash = !v.add_bos && v.bos == -1 && v.unk == -1 && !v.ignore_merges &&
                       s.size() == 4 && step(s[0], 1) && step(s[1], 33, qwen_split, 1);
    const bool nano = v.add_bos && v.bos >= 0 && v.unk >= 0 && v.ignore_merges &&
                      s.size() == 3 && step(s[0], 41, tekken_split);
    require((flash || nano) && !v.add_eos && v.sep == -1 &&
            step(s[s.size()-2], 32) && step(s.back(), 64), "unsupported RAD1 tokenizer chain");
    return s[flash ? 1 : 0].arg0;
}

// Invert ByteLevel once at load. Every mapped character stands for exactly
// one raw byte. A complete byte alphabet makes missing input bytes an error.
struct alphabet {
    std::array<int, 324> inverse;

    alphabet() {
        inverse.fill(-1);
        size_t next = 256;
        for (int b = 0; b < 256; ++b) {
            const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
            inverse[direct ? size_t(b) : next++] = b;
        }
    }

    std::string convert(const std::string & token) const {
        std::string result;
        const auto * src = reinterpret_cast<const uint8_t *>(token.data());
        for (size_t i = 0; i < token.size();) {
            uint32_t n;
            const auto c = decode_canon(src+i, token.size()-i, &n);
            require(c < inverse.size() && inverse[c] >= 0, "invalid ByteLevel spelling");
            result += char(inverse[c]);
            i += n;
        }
        return result;
    }
};

// Plain text keeps user-defined additions, such as a literal <think>. Control
// spellings have no priority here. As in SpecialMatcher, longer matches claim
// their spans first. Equal lengths use the lower token ID first.
struct fragment {
    std::string_view text;
    int32_t id;
};

std::vector<fragment> split_added(std::string_view input,
                                 const std::vector<std::pair<int32_t, std::string>> & added) {
    std::vector<fragment> current{{input, -1}}, next;
    for (const auto & token : added) {
        next.clear();
        for (const auto & part : current) {
            if (part.id >= 0) {
                next.push_back(part);
                continue;
            }
            auto text = part.text;
            size_t pos;
            while ((pos = text.find(token.second)) != std::string_view::npos) {
                if (pos) {
                    next.push_back({text.substr(0, pos), -1});
                }
                next.push_back({{}, token.first});
                text.remove_prefix(pos + token.second.size());
            }
            if (!text.empty()) {
                next.push_back({text, -1});
            }
        }
        current.swap(next);
    }
    return current;
}

// Tekken v15 splits the non-numeric matches with its DFA. A gap containing
// only Unicode numbers is grouped from the right, independently of UTF-8
// byte widths. The category table must match the one used by the DFA.
bool numbers(std::string_view gap, std::vector<size_t> & positions) {
    positions.clear();
    const auto * src = reinterpret_cast<const uint8_t *>(gap.data());
    for (size_t i = 0; i < gap.size();) {
        uint32_t n;
        const auto c = decode_canon(src+i, gap.size()-i, &n);
        if (c < 128) {
            if (c < '0' || c > '9') {
                return false;
            }
        } else {
            const auto * first = ucd::k_gc_runs;
            const auto * end = first + ucd::k_gc_runs_n;
            const auto * it = std::upper_bound(first, end, c, [](uint32_t key, const ucd::GcRun & r) {
                return key < r.first;
            });
            const auto g = it[-1].gc;
            if (g != ucd::Nd && g != ucd::Nl && g != ucd::No) {
                return false;
            }
        }
        positions.push_back(i);
        i += n;
    }
    return !positions.empty();
}

} // namespace

tokenizer::tokenizer(const rad1_vocab & v, const std::vector<std::string> & tokens,
                     const std::vector<std::pair<uint32_t, uint32_t>> & merges) : bos(v.bos) {
    const auto & split = split_pattern(v);
    const size_t n = tokens.size();
    require(n >= 256 && n <= 262144 && v.types.size() == n && merges.size() <= 532391,
            "unsupported RAD1 vocabulary dimensions");
    auto valid = [&](int32_t id) { return id >= 0 && size_t(id) < n; };
    auto marker = [&](int32_t id) { return valid(id) && v.types[id] == control; };
    require(marker(v.eos) && v.eos == v.eot && marker(v.pad) && v.pad != v.eos, "bad EOS, EOT or PAD");
    if (v.add_bos) {
        require(marker(bos) && valid(v.unk) && (marker(v.unk) || v.types[v.unk] == unknown) &&
                bos != v.eos && bos != v.pad && v.unk != bos && v.unk != v.pad && v.unk != v.eos,
                "bad BOS or UNK");
    }
    eog.assign(n, 0);
    eog[v.eos] = 1;
    for (int32_t id : v.eos_ids) {
        require(marker(id) && id != bos && id != v.unk, "invalid generation EOS");
        eog[id] = 1;
    }

    const alphabet bytes;
    TokTable by_name;
    by_name.reserve(n);
    raw.reserve(n);
    pieces.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const auto & name = tokens[i];
        const auto type = v.types[i];
        const int32_t id = int32_t(i);
        require(!name.empty() && name.size() <= 2048 && utf8_is_canonical(name) &&
                by_name.insert(name, id), "invalid or duplicate token spelling");
        if (type == control || (type == unknown && id == v.unk)) {
            if (name == "<|endoftext|>" || name == "<|im_end|>" || name == "</s>") {
                eog[i] = 1;
            }
            continue;
        }
        require(type == normal || type == user_defined, "unsupported RAD1 token role");
        pieces[i] = bytes.convert(name);
        require(raw.insert(pieces[i], id), "duplicate ByteLevel piece");
        if (type == user_defined) {
            added.emplace_back(id, name);
        }
    }
    std::stable_sort(added.begin(), added.end(), [](const auto & a, const auto & b) {
        return a.second.size() > b.second.size();
    });
    for (size_t b = 0; b < byte_ids.size(); ++b) {
        const char c = char(b);
        byte_ids[b] = raw.find(std::string_view(&c, 1));
        require(valid(byte_ids[b]) && v.types[byte_ids[b]] == normal, "missing normal byte token");
    }

    // RAD1 stores input IDs in rank order. Resolve each concatenation once.
    ranks.reserve(merges.size());
    std::string name;
    for (size_t r = 0; r < merges.size(); ++r) {
        const auto l = merges[r].first, h = merges[r].second;
        require(l < n && h < n && v.types[l] == normal && v.types[h] == normal,
                "invalid BPE merge operands");
        name.assign(tokens[l]);
        name += tokens[h];
        const auto result = by_name.find(name);
        require(valid(result) && v.types[result] == normal, "invalid BPE merge result");
        ranks.insert(int32_t(l), int32_t(h), uint32_t(r), result);
    }
    std::string why;
    if (TokRegex::compile(split, &pattern, &why) != 0) {
        throw std::runtime_error("RAD1 tokenizer split failed: " + why);
    }
}

std::vector<int32_t> tokenizer::encode(std::string_view input) const {
    require(input.size() <= UINT32_MAX/8 && utf8_is_canonical(input), "invalid or oversized UTF-8 input");
    std::vector<int32_t> result;
    const bool tekken = bos >= 0;
    if (tekken) {
        result.push_back(bos);
    }
    std::vector<BpeSym> symbols;
    BpeMergeScratch scratch;
    auto word = [&](std::string_view bytes) {
        // The raw byte table excludes control and unknown tokens, even if
        // their exact spellings occur in the input.
        const int32_t whole = raw.find(bytes);
        if (whole >= 0 && (tekken || std::any_of(added.begin(), added.end(),
                        [whole](const auto & t) { return t.first == whole; }))) {
            result.push_back(whole);
            return;
        }
        symbols.clear();
        for (size_t i = 0; i < bytes.size(); ++i) {
            symbols.push_back({uint32_t(i), 1, byte_ids[uint8_t(bytes[i])]});
        }
        bpe_merge(symbols, ranks, scratch);
        for (const auto & sym : symbols) {
            result.push_back(sym.id);
        }
    };

    std::vector<TokSpan> matches;
    std::vector<size_t> positions;
    for (const auto & part : split_added(input, added)) {
        if (part.id >= 0) {
            result.push_back(part.id);
            continue;
        }
        if (part.text.empty()) {
            continue;
        }
        std::string norm;
        auto text = part.text;
        if (!tekken) {
            norm = std::string(text);
            tok_nfc(norm);
            text = norm;
        }
        require(text.size() <= UINT32_MAX/8, "normalized input exceeds tokenizer index range");
        auto gap = [&](std::string_view s) {
            if (tekken && numbers(s, positions)) {
                const size_t n = positions.size();
                const size_t first = n % 3 ? n % 3 : 3;
                for (size_t i = 0, step = first; i < n; i += step, step = 3) {
                    const size_t end = i+step == n ? s.size() : positions[i+step];
                    word(s.substr(positions[i], end-positions[i]));
                }
            } else {
                word(s);
            }
        };
        matches.clear();
        pattern->find_iter(text, matches);
        size_t last = 0;
        for (const auto & match : matches) {
            if (last < match.begin) {
                gap(text.substr(last, match.begin-last));
            }
            if (match.end > match.begin) {
                word(text.substr(match.begin, match.end-match.begin));
            }
            last = match.end;
        }
        if (last < text.size()) {
            gap(text.substr(last));
        }
    }
    return result;
}

bool tokenizer::is_eog(int32_t id) const {
    require(id >= 0 && size_t(id) < eog.size(), "invalid RAD1 output ID");
    return eog[id] != 0;
}

const std::string & tokenizer::piece(int32_t id) const {
    return pieces.at(size_t(id));
}

/* Replacement follows WHATWG, as browsers do: one U+FFFD per maximal subpart, so a truncated
 * three-byte character becomes one replacement character, not three.
 *
 * The well-formed sequence at s[i], a non-ASCII byte: its length, or 0 with `*part` the length
 * of the ill-formed one's maximal subpart (never zero). The second byte's range rejects overlong
 * encodings, surrogates and anything past U+10FFFF without decoding. */
static inline size_t utf8_seq(std::string_view s, size_t i, size_t* part) {
    const unsigned char c = (unsigned char)s[i];
    size_t len; unsigned char lo, hi;
    if      (c >= 0xC2 && c <= 0xDF) { len = 2; lo = 0x80; hi = 0xBF; }
    else if (c == 0xE0)              { len = 3; lo = 0xA0; hi = 0xBF; }
    else if (c >= 0xE1 && c <= 0xEC) { len = 3; lo = 0x80; hi = 0xBF; }
    else if (c == 0xED)              { len = 3; lo = 0x80; hi = 0x9F; }  /* no surrogates */
    else if (c >= 0xEE && c <= 0xEF) { len = 3; lo = 0x80; hi = 0xBF; }
    else if (c == 0xF0)              { len = 4; lo = 0x90; hi = 0xBF; }
    else if (c >= 0xF1 && c <= 0xF3) { len = 4; lo = 0x80; hi = 0xBF; }
    else if (c == 0xF4)              { len = 4; lo = 0x80; hi = 0x8F; }  /* <= U+10FFFF */
    else                             { len = 0; lo = 0; hi = 0; }        /* 0x80-0xC1, 0xF5+ */

    size_t k = 1;
    if (len) {
        for (; k < len && i + k < s.size(); ++k) {
            const unsigned char d = (unsigned char)s[i + k];
            const unsigned char l = (k == 1) ? lo : 0x80, h = (k == 1) ? hi : 0xBF;
            if (d < l || d > h) break;
        }
    }
    if (len && k == len) return len;
    *part = k;
    return 0;
}

static std::string utf8_sanitize(std::string_view s) {
    /* Valid runs are appended in bulk, not byte by byte. */
    std::string out;
    size_t i = 0, good = 0;                  /* [good, i) is verified and not yet appended */
    const size_t n = s.size();
    auto flush_good = [&] { out.append(s.data() + good, i - good); good = i; };

    while (i < n) {
        /* ASCII is copied verbatim either way, so jump straight to the next non-ASCII byte
         * (simd::first_non_ascii) instead of testing bytes one at a time. */
        if ((unsigned char)s[i] < 0x80) { i += first_non_ascii(s.data() + i, n - i); continue; }
        size_t part = 0;
        const size_t len = utf8_seq(s, i, &part);
        if (len) { i += len; continue; }

        flush_good();
        out += "\xEF\xBF\xBD";               /* U+FFFD */
        i += part;                           /* the maximal subpart, never zero */
        good = i;
    }
    flush_good();
    return out;
}

// Hold an unfinished trailing sequence until the next token or the final
// flush. Only complete UTF-8 reaches the caller, even at a token limit.
std::string emit_utf8(std::string & pending, bool final) {
    size_t cut = pending.size();
    if (!final) {
        for (size_t back = 1; back <= 4 && back <= pending.size(); ++back) {
            const auto c = uint8_t(pending[pending.size()-back]);
            if ((c & 0xC0) == 0x80) {
                continue;
            }
            const size_t need = c < 0xC0 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
            if (need > back) {
                cut -= back;
            }
            break;
        }
    }
    if (!cut) {
        return {};
    }
    std::string out = utf8_sanitize(std::string_view(pending).substr(0, cut));
    pending.erase(0, cut);
    return out;
}

} // namespace rad1_text_impl
