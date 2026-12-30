/* tokenizer_json.cpp -- reading a vocab in, and writing it into the .rad.
 *
 * Three sources and one sink:
 *   parse_tokenizer_json()  the HuggingFace file, interpreted rather than hashed; the preferred
 *                           path (spec §12).
 *   vocab_from_gguf()       GGUF metadata, where the chain is lost and is reconstructed from
 *                           `tokenizer.ggml.pre`, a name llama.cpp derived by hashing the
 *                           original tokenizer.json.
 *   vocab_serialize()       into the .rad's vocab section, and back.
 */
#include "text/tokenizer.h"
#include "text/tokenizer_grapheme.h"
#include "text/tokenizer_regex.h"
#include "text/gguf.h"

#include "util/json.h"
#include "rad_internal.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <new>
#include <string_view>
#include <unordered_map>

namespace rad {

using json = Json;

namespace {

/* HuggingFace's SplitDelimiterBehavior, in the order our iarg encodes; -1 for another name. */
int behavior_from_name(const std::string& s) {
    if (s == "Removed")            return 0;
    if (s == "Isolated")           return 1;
    if (s == "MergedWithPrevious") return 2;
    if (s == "MergedWithNext")     return 3;
    if (s == "Contiguous")         return 4;
    return -1;
}

/* Metaspace's prepend scheme, in the order our iarg encodes; -1 for another name. */
int prepend_scheme_from_name(const std::string& s) {
    if (s == "never")  return 0;
    if (s == "first")  return 1;
    if (s == "always") return 2;
    return -1;
}

/* A field value the tokenizer has no encoding for: guessing one would change the token
 * boundaries, so the vocabulary is refused like an unknown step. */
int refuse_value(const char* origin, const char* field, const std::string& v) {
    RAD_ERR("%s: %s '%s' is not supported", origin, field, v.c_str());
    return RAD_E_UNSUPPORTED;
}

/* Merges read by token text into ids: a pair naming a text that is not a token is dropped and
 * counted, since some vocabs ship merges over strings that are not tokens. */
struct MergeIds {
    std::unordered_map<std::string, uint32_t> id_of;
    size_t dropped = 0;

    explicit MergeIds(const std::vector<std::string>& tokens) {
        id_of.reserve(tokens.size() * 2);
        for (size_t i = 0; i < tokens.size(); ++i) id_of.emplace(tokens[i], (uint32_t)i);
    }
    void add(const std::string& l, const std::string& r, VocabBuild& out) {
        auto li = id_of.find(l), ri = id_of.find(r);
        if (li == id_of.end() || ri == id_of.end()) { ++dropped; return; }
        out.merges.emplace_back(li->second, ri->second);
    }
    /* The "a b" spelling, split at the first space. */
    void add_spaced(const std::string& s, VocabBuild& out) {
        const size_t sp = s.find(' ');
        if (sp == std::string::npos) { ++dropped; return; }
        add(s.substr(0, sp), s.substr(sp + 1), out);
    }
};

/* A SentencePiece BPE vocab's merges from its pieces' scores, as transformers' converter derives a
 * tokenizer.json from a .model file (SentencePieceExtractor.extract with scores): for every piece,
 * in id order, each split into two pieces of the vocab, at a character boundary, those of one
 * piece ordered by the ids of the left and then the right half; then all of them by the piece's
 * score, highest first, keeping that order among equal scores. Merging by that rank joins the
 * adjacent pair whose union is the highest-scoring piece, which is SentencePiece's (and
 * llama.cpp's) bigram rule. Appended to `out.merges`. */
void spm_merges_from_scores(VocabBuild& out) {
    std::unordered_map<std::string_view, uint32_t> id_of;
    id_of.reserve(out.tokens.size() * 2);
    for (size_t i = 0; i < out.tokens.size(); ++i) id_of.emplace(out.tokens[i], (uint32_t)i);
    struct M { uint32_t l, r; float score; };
    std::vector<M> all;
    std::vector<M> local;
    for (size_t p = 0; p < out.tokens.size(); ++p) {
        const std::string_view piece = out.tokens[p];
        local.clear();
        for (size_t at = 1; at < piece.size(); ++at) {
            if (((unsigned char)piece[at] & 0xC0) == 0x80) continue;   /* inside a character */
            const auto l = id_of.find(piece.substr(0, at));
            if (l == id_of.end()) continue;
            const auto r = id_of.find(piece.substr(at));
            if (r == id_of.end()) continue;
            local.push_back({ l->second, r->second, out.scores[p] });
        }
        std::sort(local.begin(), local.end(), [](const M& a, const M& b) {
            return a.l != b.l ? a.l < b.l : a.r < b.r;
        });
        all.insert(all.end(), local.begin(), local.end());
    }
    std::stable_sort(all.begin(), all.end(), [](const M& a, const M& b) {
        const bool an = std::isnan(a.score), bn = std::isnan(b.score);
        if (an != bn) return !an;
        return a.score > b.score;
    });
    out.merges.reserve(out.merges.size() + all.size());
    for (const M& m : all) out.merges.emplace_back(m.l, m.r);
}

/* A Metaspace step over U+2581 that always prepends it, as a SentencePiece vocab reads. */
VocabStep metaspace(uint32_t kind) {
    VocabStep s;
    s.kind = kind;
    s.arg0 = "\xe2\x96\x81";
    s.iarg = 2;
    return s;
}

const json* get(const json& o, const char* k) {
    if (!o.is_object()) return nullptr;
    auto it = o.find(k);
    return it == o.end() || it->is_null() ? nullptr : &*it;
}

std::string str_or(const json& o, const char* k, const char* dflt) {
    const json* v = get(o, k);
    return v && v->is_string() ? v->get<std::string>() : std::string(dflt);
}

bool bool_or(const json& o, const char* k, bool dflt) {
    const json* v = get(o, k);
    return v && v->is_boolean() ? v->get<bool>() : dflt;
}

/* A step's regex is compiled here as well as at vocab load, so rad-convert refuses an
 * unsupported pattern with the construct named instead of writing a container that cannot
 * load. */
int check_regex(const std::string& pat, const char* what, const char* origin) {
    std::unique_ptr<TokRegex> re;
    std::string why;
    if (TokRegex::compile(pat, &re, &why) < 0) {
        RAD_ERR("%s: the %s pattern '%s' is outside the supported regex dialect: %s", origin, what,
                pat.c_str(), why.c_str());
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

/* HuggingFace's pattern field is either {"String": "..."} (a literal) or {"Regex": "..."}. */
bool read_pattern(const json& o, std::string* pat, bool* is_regex) {
    const json* p = get(o, "pattern");
    if (!p) return false;
    if (p->is_string()) { *pat = p->get<std::string>(); *is_regex = false; return true; }
    const json* s = get(*p, "String");
    if (s && s->is_string()) { *pat = s->get<std::string>(); *is_regex = false; return true; }
    const json* r = get(*p, "Regex");
    if (r && r->is_string()) { *pat = r->get<std::string>(); *is_regex = true;  return true; }
    return false;
}

/* A token id from the file. It indexes the token table as soon as it is read, so a negative or
 * non-integer id would write outside it and a huge one would size it. `limit` is one past the
 * largest id accepted (see parse_tokenizer_json_buf). */
bool read_id(const json& v, uint64_t limit, int32_t* out) {
    if (!v.is_number_integer()) return false;
    if (!v.is_number_unsigned() && v.get<int64_t>() < 0) return false;
    const uint64_t id = v.is_number_unsigned() ? v.get<uint64_t>() : (uint64_t)v.get<int64_t>();
    if (id >= limit || id > (uint64_t)INT32_MAX) return false;
    *out = (int32_t)id;
    return true;
}

/* --- the digit-groups3 shape (RAD_PRE_DIGIT_GROUPS3) -------------------------------------- */

/* The digit-groups3 rule, in the two spellings the shape matcher accepts, byte for byte:
 * \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) and its \d form \d{1,3}(?=(?:\d{3})*(?!\d)). The rule
 * is the one the llama-3 / o200k and the tiktoken cl100k pre-tokenizers ship: a digit run cut
 * into a first group of N mod 3 digits (3 when N is a multiple of 3), then groups of three --
 * the runs grouped from the right, what the positive lookahead says under leftmost-first. The
 * other spellings of the rule are not accepted: the GPT-2-family negative form
 * (?!(?:[0-9]{3})+(?![0-9])) and the GLM-family \D-anchored (?:\d{3})*\D are not proven
 * equivalent to that cut by this matcher, and a pattern carrying one keeps the plain Split and
 * the compiler's refusal of the wide lookahead, rather than an approximation. HuggingFace's
 * converters (llama-3's, DeepSeek-V3's) strip the lookahead to the plain \p{N}{1,3}, a
 * different shape that loads as an ordinary pattern; the unstripped rule appears in the wild
 * only when a vendor publishes it, Raon-1-mini being the first seen. */
constexpr std::string_view kDigitGroups3Pn = "\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))";
constexpr std::string_view kDigitGroups3D  = "\\d{1,3}(?=(?:\\d{3})*(?!\\d))";

/* Whether `a` is exactly `cls` repeated at least once: `cls`, `cls+`, `cls{n}` or `cls{n,m}` /
 * `cls{n,}` with n >= 1. Such an alternative matches only a non-empty run of `cls`, starting at
 * one. */
bool digit_run_only(std::string_view a, std::string_view cls) {
    if (a.substr(0, cls.size()) != cls) return false;
    std::string_view q = a.substr(cls.size());
    if (q.empty() || q == "+") return true;
    if (q.size() < 3 || q.front() != '{' || q.back() != '}') return false;
    q = q.substr(1, q.size() - 2);
    const size_t comma = q.find(',');
    const std::string_view lo = q.substr(0, comma);
    const std::string_view hi = comma == std::string_view::npos ? std::string_view() : q.substr(comma + 1);
    auto digits = [](std::string_view d) {
        return !d.empty() && std::all_of(d.begin(), d.end(), [](char c) { return c >= '0' && c <= '9'; });
    };
    if (!digits(lo) || lo.find_first_not_of('0') == std::string_view::npos) return false;  /* n >= 1 */
    return hi.empty() || digits(hi);
}

/* Top-level alternatives of `pat`, split at the `|`s outside any group and any character
 * class (a class runs to its unescaped `]; a POSIX class's `[:...:]` closes one bracket early
 * and leaves exactly its final `]` outside, which no splitter cares about). When one or more
 * of the alternatives is one of the accepted spellings, `rest` gets the pattern without them,
 * the remaining alternatives joined back by `|`, and true is returned. The alternatives keep
 * their order, which is the leftmost-first priority the split runs them in. */
bool strip_digit_groups3(const std::string& pat, std::string* rest, uint32_t* flags) {
    std::vector<std::string> alts;
    std::string cur;
    int depth = 0;
    bool in_class = false;
    for (size_t i = 0; i < pat.size(); ) {
        const char c = pat[i];
        if (c == '\\') {
            cur.append(pat, i, i + 1 < pat.size() ? 2 : 1);
            i += 2;
            continue;
        }
        if (in_class) {
            if (c == ']') in_class = false;
            cur += c;
            ++i;
            continue;
        }
        if (c == '[') in_class = true;
        else if (c == '(') ++depth;
        else if (c == ')') { if (depth) --depth; }
        else if (c == '|' && depth == 0) { alts.push_back(std::move(cur)); cur.clear(); ++i; continue; }
        cur += c;
        ++i;
    }
    alts.push_back(std::move(cur));
    std::string out;
    size_t found = 0;
    bool saw_pn = false, saw_d = false;
    std::string_view cls;   /* the rule's digit class once it has been seen: \p{N} or \d */
    for (const std::string& a : alts) {
        if (a == kDigitGroups3Pn || a == kDigitGroups3D) {
            ++found;
            if (a == kDigitGroups3Pn) {
                saw_pn = true;
                cls = std::string_view("\\p{N}");
            } else {
                saw_d = true;
                cls = std::string_view("\\d");
            }
            continue;
        }
        /* An alternative after the rule that can only match a run of the rule's own digit class
         * never matches: the rule matches at every digit, and leftmost-first takes it first.
         * Mistral's Tekken v15 pattern carries one (`...(?!\p{N}))|\p{N}{1,2}|...`). Kept, it
         * would be a remaining alternative that matches digits, which the step's cut assumes
         * there is none of; dropped, the split is the same. */
        if (!cls.empty() && digit_run_only(a, cls)) continue;
        if (!out.empty()) out += '|';
        out += a;
    }
    if (!found) return false;
    rest->swap(out);
    if (flags) *flags = (saw_d && !saw_pn) ? 1u : 0u;
    return true;
}

/* --- the three chains ---------------------------------------------------------------------- */

constexpr int    kMaxChainDepth = 32;
constexpr size_t kMaxChainSteps = 64;

int read_normalizer(const json& n, std::vector<VocabStep>& out, const char* origin, int depth = 0);
int read_pretok(const json& n, std::vector<VocabStep>& out, const char* origin, int depth = 0);
int read_decoder(const json& n, std::vector<VocabStep>& out, const char* origin, int depth = 0);

int read_normalizer(const json& n, std::vector<VocabStep>& out, const char* origin, int depth) {
    if (n.is_null()) return RAD_OK;
    if (depth > kMaxChainDepth) {
        RAD_ERR("%s: normalizer Sequence nests deeper than %d", origin, kMaxChainDepth);
        return RAD_E_FORMAT;
    }
    const std::string t = str_or(n, "type", "");
    VocabStep s;
    if (t == "Sequence") {
        const json* seq = get(n, "normalizers");
        if (!seq || !seq->is_array()) return RAD_OK;
        for (const json& c : *seq) RAD_TRY(read_normalizer(c, out, origin, depth + 1));
        return RAD_OK;
    }
    if (out.size() >= kMaxChainSteps) {
        RAD_ERR("%s: normalizer chain exceeds %zu steps", origin, kMaxChainSteps);
        return RAD_E_FORMAT;
    }
    if (t == "NFC")  { s.kind = RAD_NORM_NFC;  out.push_back(s); return RAD_OK; }
    if (t == "NFKC") { s.kind = RAD_NORM_NFKC; out.push_back(s); return RAD_OK; }
    if (t == "NFD")  { s.kind = RAD_NORM_NFD;  out.push_back(s); return RAD_OK; }
    if (t == "NFKD") { s.kind = RAD_NORM_NFKD; out.push_back(s); return RAD_OK; }
    if (t == "Lowercase") { s.kind = RAD_NORM_LOWERCASE; out.push_back(s); return RAD_OK; }
    if (t == "Strip") {
        s.kind  = RAD_NORM_STRIP;
        s.flags = (bool_or(n, "strip_left", true) ? 1u : 0u) |
                  (bool_or(n, "strip_right", true) ? 2u : 0u);
        out.push_back(s);
        return RAD_OK;
    }
    if (t == "Precompiled") {
        /* SentencePiece's precompiled character map (T5's), kept base64 as the file carries it
         * and decoded at load (tokenizer_grapheme.h). */
        s.kind = RAD_NORM_PRECOMPILED;
        s.arg0 = str_or(n, "precompiled_charsmap", "");
        PrecompiledMap pm;
        std::string why;
        if (s.arg0.empty() || pm.load(s.arg0, &why) < 0) {
            RAD_ERR("%s: Precompiled normalizer: %s", origin,
                    s.arg0.empty() ? "no precompiled_charsmap" : why.c_str());
            return RAD_E_FORMAT;
        }
        out.push_back(s);
        return RAD_OK;
    }
    if (t == "Prepend") {
        s.kind = RAD_NORM_PREPEND;
        s.arg0 = str_or(n, "prepend", "");
        out.push_back(s);
        return RAD_OK;
    }
    if (t == "Replace") {
        bool is_regex = false;
        if (!read_pattern(n, &s.arg0, &is_regex)) {
            RAD_ERR("%s: Replace normalizer has no readable pattern", origin);
            return RAD_E_FORMAT;
        }
        s.kind  = RAD_NORM_REPLACE;
        s.flags = is_regex ? 1u : 0u;
        s.arg1  = str_or(n, "content", "");
        if (is_regex) RAD_TRY(check_regex(s.arg0, "Replace", origin));
        out.push_back(s);
        return RAD_OK;
    }
    /* Anything else is refused by name: ignoring a normaliser silently changes token boundaries
     * (spec §12). */
    RAD_ERR("%s: normalizer '%s' has no RadVocabStep. Refusing rather than approximating it; "
            "add a RAD_NORM_* for it if a model needs it.", origin, t.c_str());
    return RAD_E_UNSUPPORTED;
}

int read_pretok(const json& n, std::vector<VocabStep>& out, const char* origin, int depth) {
    if (n.is_null()) return RAD_OK;
    if (depth > kMaxChainDepth) {
        RAD_ERR("%s: pre_tokenizer Sequence nests deeper than %d", origin, kMaxChainDepth);
        return RAD_E_FORMAT;
    }
    const std::string t = str_or(n, "type", "");
    VocabStep s;
    if (t == "Sequence") {
        const json* seq = get(n, "pretokenizers");
        if (!seq) seq = get(n, "pre_tokenizers");
        if (!seq || !seq->is_array()) return RAD_OK;
        for (const json& c : *seq) RAD_TRY(read_pretok(c, out, origin, depth + 1));
        return RAD_OK;
    }
    if (out.size() >= kMaxChainSteps) {
        RAD_ERR("%s: pre_tokenizer chain exceeds %zu steps", origin, kMaxChainSteps);
        return RAD_E_FORMAT;
    }
    if (t == "ByteLevel") {
        s.kind  = RAD_PRE_BYTELEVEL;
        s.flags = (bool_or(n, "add_prefix_space", false) ? 1u : 0u) |
                  (bool_or(n, "use_regex", true) ? 2u : 0u);
        out.push_back(s);
        return RAD_OK;
    }
    if (t == "Split") {
        bool is_regex = false;
        if (!read_pattern(n, &s.arg0, &is_regex)) {
            RAD_ERR("%s: Split pre-tokenizer has no readable pattern", origin);
            return RAD_E_FORMAT;
        }
        /* The digit-groups3 rule, recognized by shape rather than by the whole pattern: the
         * exact alternative (one of the two accepted spellings above) as a top-level
         * alternative of the Split. The step carries the remaining alternatives -- passed to
         * the ordinary Split handling, including its compile refusal -- and cuts the digit
         * runs the gaps they leave into the rule's groups. That cut is exact when no
         * remaining alternative matches a digit, the property of every pattern that ships the
         * rule: the digit runs are then exactly the gaps and no match can contain one, which
         * is what the pass re-groups (a pure \p{N} span, nothing else). Isolated and
         * non-inverted only: the step always runs the split that way. */
        if (is_regex && !bool_or(n, "invert", false) &&
            str_or(n, "behavior", "Isolated") == "Isolated") {
            std::string rest;
            uint32_t dflags = 0;
            if (strip_digit_groups3(s.arg0, &rest, &dflags)) {
                if (rest.empty()) {
                    RAD_ERR("%s: a Split that is only the digit-groups3 alternative has no "
                            "pattern to split by; refusing rather than inventing one", origin);
                    return RAD_E_UNSUPPORTED;
                }
                s.kind  = RAD_PRE_DIGIT_GROUPS3;
                s.arg0  = std::move(rest);
                s.flags = dflags;
                s.iarg  = 0;
                RAD_TRY(check_regex(s.arg0, "Split", origin));
                out.push_back(s);
                return RAD_OK;
            }
        }
        if (!is_regex) {
            /* A literal delimiter becomes a regex with every metacharacter escaped, so the
             * runtime has one kind of Split. */
            std::string q;
            for (char c : s.arg0) {
                if (std::strchr("\\^$.|?*+()[]{}", c)) q += '\\';
                q += c;
            }
            s.arg0.swap(q);
        }
        s.kind  = RAD_PRE_SPLIT;
        s.flags = bool_or(n, "invert", false) ? 1u : 0u;
        const std::string bh = str_or(n, "behavior", "Isolated");
        s.iarg  = behavior_from_name(bh);
        if (s.iarg < 0) return refuse_value(origin, "Split behavior", bh);
        /* ERNIE-5.5 digit-grouping Split patterns use `\G` or `\A`/`\z` anchors not in TokRegex;
         * translate them to dedicated RAD_PRE_DIGITS variants rather than relaxing `\G` refusal. */
        if (is_regex && s.iarg == TOK_SPLIT_ISOLATED && s.flags == 0) {
            if (s.arg0 == R"(\p{Nd}{1,510}(?=(?>\p{Nd}{510})*(?:\P{Nd}|$))|\G\p{Nd}{510})") {
                s.kind = RAD_PRE_DIGITS;
                s.flags = 2;
                s.iarg = 510;
                s.arg0.clear();
                out.push_back(s);
                return RAD_OK;
            }
            if (s.arg0 == R"(\A\p{Nd}{1,2}(?=\p{Nd}{3}+\z))") {
                s.kind = RAD_PRE_DIGITS;
                s.flags = 3;
                s.iarg = 3;
                s.arg0.clear();
                out.push_back(s);
                return RAD_OK;
            }
            if (s.arg0 == R"(\A\p{Nd}{3}|\G\p{Nd}{3})") {
                s.kind = RAD_PRE_DIGITS;
                s.flags = 4;
                s.iarg = 3;
                s.arg0.clear();
                out.push_back(s);
                return RAD_OK;
            }
        }
        RAD_TRY(check_regex(s.arg0, "Split", origin));
        out.push_back(s);
        return RAD_OK;
    }
    if (t == "Metaspace") {
        s.kind  = RAD_PRE_METASPACE;
        s.arg0  = str_or(n, "replacement", "\xe2\x96\x81");
        const std::string ps = str_or(n, "prepend_scheme", "always");
        s.iarg  = prepend_scheme_from_name(ps);
        if (s.iarg < 0) return refuse_value(origin, "Metaspace prepend_scheme", ps);
        s.flags = bool_or(n, "split", true) ? 1u : 0u;
        /* The pre-0.14 spelling: add_prefix_space instead of prepend_scheme. */
        if (!get(n, "prepend_scheme")) s.iarg = bool_or(n, "add_prefix_space", true) ? 2 : 0;
        out.push_back(s);
        return RAD_OK;
    }
    if (t == "Whitespace" || t == "WhitespaceSplit" || t == "BertPreTokenizer") {
        s.kind  = RAD_PRE_WHITESPACE;
        s.flags = t == "Whitespace" ? kPreWhitespace
                : t == "WhitespaceSplit" ? kPreWhitespaceSplit : kPreBert;
        out.push_back(s);
        return RAD_OK;
    }
    if (t == "Punctuation") {
        s.kind = RAD_PRE_PUNCTUATION;
        const std::string bh = str_or(n, "behavior", "Isolated");
        s.iarg = behavior_from_name(bh);
        if (s.iarg < 0) return refuse_value(origin, "Punctuation behavior", bh);
        out.push_back(s);
        return RAD_OK;
    }
    if (t == "Digits") {
        s.kind  = RAD_PRE_DIGITS;
        s.flags = bool_or(n, "individual_digits", false) ? 1u : 0u;
        out.push_back(s);
        return RAD_OK;
    }
    RAD_ERR("%s: pre_tokenizer '%s' is not supported; no RAD_PRE_* step implements it",
            origin, t.c_str());
    return RAD_E_UNSUPPORTED;
}

int read_decoder(const json& n, std::vector<VocabStep>& out, const char* origin, int depth) {
    if (n.is_null()) return RAD_OK;
    if (depth > kMaxChainDepth) {
        RAD_ERR("%s: decoder Sequence nests deeper than %d", origin, kMaxChainDepth);
        return RAD_E_FORMAT;
    }
    const std::string t = str_or(n, "type", "");
    VocabStep s;
    if (t == "Sequence") {
        const json* seq = get(n, "decoders");
        if (!seq || !seq->is_array()) return RAD_OK;
        for (const json& c : *seq) RAD_TRY(read_decoder(c, out, origin, depth + 1));
        return RAD_OK;
    }
    if (out.size() >= kMaxChainSteps) {
        RAD_ERR("%s: decoder chain exceeds %zu steps", origin, kMaxChainSteps);
        return RAD_E_FORMAT;
    }
    if (t == "ByteLevel")    { s.kind = RAD_DEC_BYTELEVEL; out.push_back(s); return RAD_OK; }
    if (t == "Fuse")         { s.kind = RAD_DEC_FUSE; out.push_back(s); return RAD_OK; }
    if (t == "ByteFallback") { s.kind = RAD_DEC_BYTE_FALLBACK; out.push_back(s); return RAD_OK; }
    if (t == "Metaspace") {
        s.kind = RAD_DEC_METASPACE;
        s.arg0 = str_or(n, "replacement", "\xe2\x96\x81");
        const std::string ps = str_or(n, "prepend_scheme", "always");
        s.iarg = prepend_scheme_from_name(ps);
        if (s.iarg < 0) return refuse_value(origin, "Metaspace prepend_scheme", ps);
        if (!get(n, "prepend_scheme")) s.iarg = bool_or(n, "add_prefix_space", true) ? 2 : 0;
        out.push_back(s);
        return RAD_OK;
    }
    if (t == "Replace") {
        bool is_regex = false;
        if (!read_pattern(n, &s.arg0, &is_regex)) {
            RAD_ERR("%s: Replace decoder has no readable pattern", origin);
            return RAD_E_FORMAT;
        }
        if (is_regex) {
            RAD_ERR("%s: a regex Replace decoder is not implemented; the decoder runs per token "
                    "on the streaming path and a regex there is a per-token allocation", origin);
            return RAD_E_UNSUPPORTED;
        }
        s.kind = RAD_DEC_REPLACE;
        s.arg1 = str_or(n, "content", "");
        out.push_back(s);
        return RAD_OK;
    }
    if (t == "Strip") {
        s.kind = RAD_DEC_STRIP;
        s.arg0 = str_or(n, "content", " ");
        auto strip_count = [&](const char* k, uint32_t* dst) -> bool {
            const json* v = get(n, k);
            if (!v || v->is_null()) { *dst = 0; return true; }
            if (!v->is_number_integer()) return false;
            const int64_t x = v->get<int64_t>();
            if (x < 0 || x > INT32_MAX) return false;
            *dst = (uint32_t)x;
            return true;
        };
        uint32_t st = 0, sp = 0;
        if (!strip_count("start", &st) || !strip_count("stop", &sp)) {
            RAD_ERR("%s: Strip decoder start/stop must be non-negative 32-bit integers", origin);
            return RAD_E_FORMAT;
        }
        s.iarg = (int64_t)(((uint64_t)sp << 32) | (uint64_t)st);
        out.push_back(s);
        return RAD_OK;
    }
    if (t == "WordPiece") {
        /* A Replace of the continuation prefix that also joins words with a space, as
         * HuggingFace's WordPiece decoder does (kDecWordPiece). `cleanup` defaults to true. */
        VocabStep r;
        r.kind  = RAD_DEC_REPLACE;
        r.arg0  = str_or(n, "prefix", "##");
        r.flags = kDecWordPiece | (bool_or(n, "cleanup", true) ? kDecWordPieceCleanup : 0u);
        out.push_back(r);
        return RAD_OK;
    }
    if (t == "BPEDecoder") {
        /* The end-of-word suffix becomes a space, except on the last token (kDecBpeSuffix). */
        VocabStep r;
        r.kind  = RAD_DEC_REPLACE;
        r.arg0  = str_or(n, "suffix", "</w>");
        r.arg1  = " ";
        r.flags = kDecBpeSuffix;
        out.push_back(r);
        return RAD_OK;
    }
    RAD_ERR("%s: decoder '%s' has no RadVocabStep", origin, t.c_str());
    return RAD_E_UNSUPPORTED;
}

/* --- the model section --------------------------------------------------------------------- */

int read_model(const json& m, VocabBuild& out, const char* origin, uint64_t id_limit) {
    const std::string type = str_or(m, "type", "");
    const json* vocab = get(m, "vocab");
    if (!vocab) {
        RAD_ERR("%s: model has no vocab", origin);
        return RAD_E_FORMAT;
    }

    /* {text: id}, the BPE and WordPiece shape. JSON order need not match id order, so each
     * entry is placed by id; every id is checked before the table is sized from them. */
    auto read_text_to_id = [&](const char* kind) -> int {
        if (!vocab->is_object()) {
            RAD_ERR("%s: %s vocab is not an object of {text: id}", origin, kind);
            return RAD_E_FORMAT;
        }
        /* Bound sparse token ids relative to actual entry count so a tiny vocab cannot allocate
         * a multi-GiB sparse table up to raw file byte size. */
        const uint64_t dense_cap = std::min<uint64_t>(
            id_limit, std::min<uint64_t>(4194304ull,
                                         std::max<uint64_t>((uint64_t)vocab->size() * 4, 262144ull)));
        int32_t max_id = -1;
        for (auto it = vocab->begin(); it != vocab->end(); ++it) {
            int32_t id = 0;
            if (!read_id(it.value(), dense_cap, &id)) {
                RAD_ERR("%s: %s vocab entry '%s' has id %.64s, which is not a token id",
                        origin, kind, it.key().c_str(), it.value().dump().c_str());
                return RAD_E_FORMAT;
            }
            max_id = std::max(max_id, id);
        }
        /* Two texts on one id: the byte-greatest one holds it, whatever the file's order, as when
         * the vocab was read through a key-sorted map. */
        out.tokens.assign((size_t)max_id + 1, std::string());
        std::vector<bool> taken((size_t)max_id + 1, false);
        for (auto it = vocab->begin(); it != vocab->end(); ++it) {
            int32_t id = 0;
            read_id(it.value(), dense_cap, &id);
            std::string& slot = out.tokens[(size_t)id];
            if (!taken[(size_t)id] || slot < it.key()) slot = it.key();
            taken[(size_t)id] = true;
        }
        out.types.assign(out.tokens.size(), (uint8_t)RAD_TT_NORMAL);
        return RAD_OK;
    };

    if (type == "BPE") {
        out.kind = RAD_TOK_BPE;
        out.ignore_merges = bool_or(m, "ignore_merges", false);
        /* A continuation prefix changes what every merge produces, and dropout makes encoding
         * random; the encoder implements neither. */
        const std::string prefix = str_or(m, "continuing_subword_prefix", "");
        if (!prefix.empty()) return refuse_value(origin, "BPE continuing_subword_prefix", prefix);
        if (const json* d = get(m, "dropout"); d && d->is_number() && d->get<double>() > 0.0)
            return refuse_value(origin, "BPE dropout", d->dump());
        RAD_TRY(read_text_to_id("BPE"));
    } else if (type == "Unigram") {
        out.kind = RAD_TOK_UNIGRAM;
        if (!vocab->is_array()) {
            RAD_ERR("%s: Unigram vocab is not an array", origin);
            return RAD_E_FORMAT;
        }
        out.tokens.reserve(vocab->size());
        out.scores.reserve(vocab->size());
        for (const json& e : *vocab) {
            if (!e.is_array() || e.size() != 2 || !e[0].is_string() || !e[1].is_number()) {
                RAD_ERR("%s: Unigram vocab entry is not [text, score]", origin);
                return RAD_E_FORMAT;
            }
            const float sc = e[1].get<float>();
            if (!std::isfinite(sc)) {
                RAD_ERR("%s: Unigram vocab entry has non-finite score", origin);
                return RAD_E_FORMAT;
            }
            out.tokens.push_back(e[0].get<std::string>());
            out.scores.push_back(sc);
        }
        out.types.assign(out.tokens.size(), (uint8_t)RAD_TT_NORMAL);
        /* The encoder emits this id for uncovered text, so it must name a token. */
        const json* u = get(m, "unk_id");
        if (u && !read_id(*u, out.tokens.size(), &out.unk)) {
            RAD_ERR("%s: Unigram unk_id %.64s is not an id in its %zu-token vocab", origin,
                    u->dump().c_str(), out.tokens.size());
            return RAD_E_FORMAT;
        }
    } else if (type == "WordPiece") {
        out.kind = RAD_TOK_WORDPIECE;
        /* The encoder spells continuations "##" and takes words of up to 100 characters,
         * HuggingFace's defaults. */
        const std::string prefix = str_or(m, "continuing_subword_prefix", "##");
        if (prefix != "##") return refuse_value(origin, "WordPiece continuing_subword_prefix", prefix);
        if (const json* mc = get(m, "max_input_chars_per_word");
            mc && !(mc->is_number_integer() && mc->get<int64_t>() == 100))
            return refuse_value(origin, "WordPiece max_input_chars_per_word", mc->dump());
        RAD_TRY(read_text_to_id("WordPiece"));
    } else {
        RAD_ERR("%s: model type '%s' is not implemented (BPE, Unigram and WordPiece are)",
                origin, type.c_str());
        return RAD_E_UNSUPPORTED;
    }

    /* The end-of-word suffix (CLIP's "</w>") is a model property in tokenizer.json but a step
     * here, as byte fallback is below: it changes the symbols a word starts as. */
    if (type == "BPE") {
        const std::string eow = str_or(m, "end_of_word_suffix", "");
        if (!eow.empty()) {
            VocabStep s;
            s.kind = RAD_PRE_END_OF_WORD;
            s.arg0 = eow;
            out.steps.push_back(s);
        }
    }

    /* Byte fallback is a model property in tokenizer.json but a step here: it changes what the
     * encoder does on a miss. */
    if (bool_or(m, "byte_fallback", false)) {
        VocabStep s;
        s.kind = RAD_PRE_BYTE_FALLBACK;
        out.steps.push_back(s);
    }

    if (type != "BPE") return RAD_OK;

    /* Merges come as ["a b", ...] or, since a token can contain a space, [["a","b"], ...]. */
    const json* merges = get(m, "merges");
    if (!merges || !merges->is_array()) return RAD_OK;

    MergeIds ids(out.tokens);
    out.merges.reserve(merges->size());
    for (const json& e : *merges) {
        if (e.is_array() && e.size() == 2 && e[0].is_string() && e[1].is_string())
            ids.add(e[0].get<std::string>(), e[1].get<std::string>(), out);
        else if (e.is_string())
            ids.add_spaced(e.get<std::string>(), out);
        else
            ++ids.dropped;
    }
    /* A dropped merge moves token boundaries; only a warning, as MergeIds says why. */
    if (ids.dropped)
        RAD_WARN("%s: %zu of %zu merges reference text that is not in the vocab and were "
                 "dropped; token boundaries may differ from the reference tokeniser",
                 origin, ids.dropped, merges->size());
    return RAD_OK;
}

/* Added tokens override the model vocab and may extend past it. `special` makes a token control
 * (isolated only when parse_special is on; see Tokenizer::encode) rather than user-defined.
 *
 * The encoder matches an added token against the raw text, exactly as written. HuggingFace's
 * AddedToken flags each change that: `single_word` matches only between word boundaries,
 * `normalized` matches against the normalised text (the same thing when there is no normaliser),
 * and `lstrip` / `rstrip` take the whitespace beside a match into it. A normalised token becomes a
 * RAD_PRE_ADDED_NORMALIZED step, placed first among the pre-tokenisers (so `<|StartOfText|>` under
 * a Lowercase is CLIP's `<|startoftext|>`); one whose spelling the normaliser itself changes would
 * be matched by that changed spelling, which is refused. Most files spell out every
 * flag, so a flag is refused only at a value that changes the result. lstrip and rstrip would
 * also refuse released models (Phi-3's chat markers carry rstrip), and the container has no field
 * to carry them, so they are warned about instead. */
int read_added(const json& arr, VocabBuild& out, const char* origin, uint64_t id_limit,
               const std::vector<VocabStep>& norm) {
    const bool has_normalizer = !norm.empty();
    std::vector<VocabStep> matched_normalized;
    if (!arr.is_array()) return RAD_OK;
    std::string stripped;
    for (const json& e : arr) {
        const json* idv = get(e, "id");
        const json* cv  = get(e, "content");
        if (!idv || !cv) continue;
        int32_t sid = 0;
        if (!read_id(*idv, id_limit, &sid) || !cv->is_string()) {
            RAD_ERR("%s: added token %.64s is not {id, content} with an id and a string",
                    origin, e.dump().c_str());
            return RAD_E_FORMAT;
        }
        const size_t id = (size_t)sid;
        if (id >= out.tokens.size()) {
            out.tokens.resize(id + 1);
            out.types.resize(id + 1, (uint8_t)RAD_TT_NORMAL);
            if (out.kind == RAD_TOK_UNIGRAM) out.scores.resize(id + 1, 0.0f);
        }
        const std::string content = cv->get<std::string>();
        const bool special = bool_or(e, "special", false);
        if (bool_or(e, "single_word", false))
            return refuse_value(origin, "added token single_word=true on", content);
        if (has_normalizer && bool_or(e, "normalized", false)) {
            std::string n = content;
            if (vocab_normalize(norm, &n) != RAD_OK || n != content)
                return refuse_value(origin, "added token normalized=true (under a normalizer that "
                                            "changes its spelling) on", content);
            if (!content.empty()) {
                VocabStep st;
                st.kind = RAD_PRE_ADDED_NORMALIZED;
                st.arg0 = content;
                st.iarg = (int64_t)id;
                matched_normalized.push_back(st);
            }
        }
        if (bool_or(e, "lstrip", false) || bool_or(e, "rstrip", false))
            stripped += (stripped.empty() ? "" : " ") + content;
        out.tokens[id] = content;
        out.types[id]  = special ? (uint8_t)RAD_TT_CONTROL : (uint8_t)RAD_TT_USER_DEFINED;
    }
    /* Ahead of the other pre-tokenisers, after the normalisers. */
    out.steps.insert(out.steps.begin() + (std::ptrdiff_t)norm.size(), matched_normalized.begin(),
                     matched_normalized.end());
    if (!stripped.empty())
        RAD_WARN("%s: added tokens %s take the whitespace beside them in HuggingFace (lstrip / "
                 "rstrip); this tokenizer keeps it as text, so prompts with whitespace next to "
                 "them tokenise differently", origin, stripped.c_str());
    return RAD_OK;
}

/* tokenizer_config.json names the special tokens; tokenizer.json does not say which is BOS.
 * The sibling is optional: when it is absent the ids stay -1 and rad-convert can fill them from
 * elsewhere. */
void read_config_json(const std::string& dir, VocabBuild& out, bool use_post_processor_ids) {
    const std::string path = dir + "tokenizer_config.json";
    /* Container bytes: size-screened and parsed with the container's bounds, like every other
     * file a checkpoint carries. (Streaming with operator>> meant an unbounded DOM.) */
    std::string text;
    const int rst = read_text_file(path, text, kMaxContainerFile);
    if (rst == RAD_E_IO) {
        RAD_INFO("tokenizer: no %s; bos/eos ids and the chat template are unset", path.c_str());
        return;
    }
    if (rst != RAD_OK) {
        RAD_ERR("tokenizer: %s is larger than the 256 MiB a container file may be; ids left unset",
                path.c_str());
        return;
    }
    bool over = false, deep = false;
    json c = json::parse_container(text, &over, &deep);
    if (over || deep || c.is_discarded()) {
        RAD_WARN("tokenizer: %s did not read as a bounded JSON document (%s); ids left unset",
                 path.c_str(), json::bound_why(over, deep));
        return;
    }
    std::unordered_map<std::string, int32_t> id_of;
    for (size_t i = 0; i < out.tokens.size(); ++i) id_of.emplace(out.tokens[i], (int32_t)i);

    auto token_id = [&](const char* key) -> int32_t {
        const json* v = get(c, key);
        if (!v) return -1;
        std::string text;
        const json* t = v->is_string() ? v : get(*v, "content");
        if (!t || !t->is_string()) return -1;
        text = t->get<std::string>();
        auto it = id_of.find(text);
        return it == id_of.end() ? -1 : it->second;
    };
    /* Qwen3 embeddings pool over the post-processor's final token. Other models' chat
     * templates use the configured BOS/EOS spellings, so keep their existing precedence. */
    const int32_t bos = token_id("bos_token"), eos = token_id("eos_token");
    if (out.bos < 0 || (!use_post_processor_ids && bos >= 0)) out.bos = bos;
    if (out.eos < 0 || (!use_post_processor_ids && eos >= 0)) out.eos = eos;
    out.pad = token_id("pad_token");
    out.unk = out.unk >= 0 ? out.unk : token_id("unk_token");
    out.sep = token_id("sep_token");
    out.eot = eos >= 0 ? eos : out.eos;
    /* The default is what tokenizer.json's post-processor already said (interpret_tokenizer_json). */
    out.add_bos = bool_or(c, "add_bos_token", out.add_bos);
    out.add_eos = bool_or(c, "add_eos_token", out.add_eos);

    const json* ct = get(c, "chat_template");
    if (ct && ct->is_string()) out.chat_template = ct->get<std::string>();
    else if (ct && ct->is_array() && !ct->empty()) {
        /* The multi-template form, a list of {name, template}: "default" wins, else the first,
         * as renderers do. */
        for (const json& e : *ct) {
            if (str_or(e, "name", "") == "default") { out.chat_template = str_or(e, "template", ""); break; }
        }
        if (out.chat_template.empty()) out.chat_template = str_or((*ct)[0], "template", "");
    }
}


/* Recent transformers versions write the template to a standalone chat_template.jinja and omit
 * the config key; without it, /v1/chat/completions answers 501. The file wins over the config
 * key, as in transformers. */
void read_chat_template_file(const std::string& dir, VocabBuild& out) {
    const std::string path = dir + "chat_template.jinja";
    std::string t;
    const int rst = read_text_file(path, t, kMaxContainerFile);
    if (rst == RAD_E_IO) return;
    if (rst != RAD_OK) {
        RAD_ERR("tokenizer: %s is larger than the 256 MiB a container file may be; template left "
                "unset",
                path.c_str());
        return;
    }
    while (!t.empty() && (t.back() == '\n' || t.back() == '\r')) t.pop_back();
    if (t.empty()) return;
    RAD_INFO("tokenizer: chat template from %s (%zu bytes)%s", path.c_str(), t.size(),
             out.chat_template.empty() ? "" : ", overriding the tokenizer_config.json key");
    out.chat_template = std::move(t);
}

void read_config(const std::string& dir, VocabBuild& out, bool use_post_processor_ids) {
    read_config_json(dir, out, use_post_processor_ids);
    read_chat_template_file(dir, out);
}

}  /* namespace */

int read_chat_template_path(const char* path, VocabBuild& out) {
    if (!path) return RAD_E_INVAL;
    std::string t;
    const int rrc = read_text_file(path, t, (size_t)16 << 20);
    if (rrc != RAD_OK) {
        RAD_ERR("tokenizer: cannot read chat template %s%s", path,
                rrc == RAD_E_FORMAT ? " (exceeds 16 MiB limit)" : "");
        return rrc == RAD_E_FORMAT ? RAD_E_FORMAT : RAD_E_IO;
    }
    while (!t.empty() && (t.back() == '\n' || t.back() == '\r')) t.pop_back();
    if (t.empty()) {
        RAD_ERR("tokenizer: chat template %s is empty", path);
        return RAD_E_IO;
    }
    RAD_INFO("tokenizer: chat template from %s (%zu bytes), overriding the checkpoint's",
             path, t.size());
    out.chat_template = std::move(t);
    return RAD_OK;
}

/* ================================================================== parse_tokenizer_json */

namespace {

int interpret_tokenizer_json(const json& j, uint64_t id_limit, const char* origin,
                             VocabBuild& out, bool use_post_processor_ids) {
    const json* model = get(j, "model");
    if (!model) {
        RAD_ERR("%s: no \"model\" section", origin);
        return RAD_E_FORMAT;
    }
    RAD_TRY(read_model(*model, out, origin, id_limit));

    /* One list, as RadVocabHeader holds it: normaliser, pre-tokeniser, then decoder steps, each
     * in file order; the kind ranges keep them separable. A ByteFallback step pushed by
     * read_model belongs with the pre-tokenisers and is moved there. */
    std::vector<VocabStep> pre_from_model;
    pre_from_model.swap(out.steps);

    std::vector<VocabStep> norm, pre, dec;
    if (const json* n = get(j, "normalizer"))     RAD_TRY(read_normalizer(*n, norm, origin));
    if (const json* p = get(j, "pre_tokenizer"))  RAD_TRY(read_pretok(*p, pre, origin));
    if (const json* d = get(j, "decoder"))        RAD_TRY(read_decoder(*d, dec, origin));
    for (VocabStep& s : pre_from_model) pre.push_back(std::move(s));

    out.steps.clear();
    out.steps.insert(out.steps.end(), norm.begin(), norm.end());
    out.steps.insert(out.steps.end(), pre.begin(),  pre.end());
    out.steps.insert(out.steps.end(), dec.begin(),  dec.end());

    if (const json* a = get(j, "added_tokens"))
        RAD_TRY(read_added(*a, out, origin, id_limit, norm));

    /* The model's unknown token, by text. The encoder emits it for text no token covers, which
     * HuggingFace does too; tokenizer_config.json's unk_token, read later, agrees or is absent. */
    if (out.unk < 0) {
        const std::string unk = str_or(*model, "unk_token", "");
        for (size_t i = 0; !unk.empty() && i < out.tokens.size(); ++i)
            if (out.tokens[i] == unk) { out.unk = (int32_t)i; break; }
    }

    /* A Strip after Fuse strips the decoded text as a whole. Its start can be stripped as text
     * streams; its end cannot be taken back once streamed, and two of them would interleave. */
    {
        bool fused = false, stripped = false;
        for (const VocabStep& s : dec) {
            if (s.kind == RAD_DEC_FUSE) fused = true;
            if (s.kind != RAD_DEC_STRIP || !fused) continue;
            if ((s.iarg >> 32) != 0 || stripped) {
                RAD_ERR("%s: a Strip decoder after Fuse that strips the end of the text, or a "
                        "second one, is not supported", origin);
                return RAD_E_UNSUPPORTED;
            }
            stripped = true;
        }
    }

    /* What `add_special_tokens` adds, when the post-processor says it. HuggingFace's encode runs
     * the post-processor, so a TemplateProcessing single template `<bos> $A <eos>` is the model's
     * add-BOS/EOS rule, and the tokens it names are the ids it appends; Gemma states the rule
     * only there, and an embedding model pools over that <eos>. Only a special token before
     * and/or after the sequence is read. The config's add_bos_token / add_eos_token, read later,
     * win over the flags where present; read_config_json keeps the ids. */
    const json* pp = get(j, "post_processor");
    if (use_post_processor_ids && pp && str_or(*pp, "type", "") == "Sequence") {
        /* Newer transformers dumps wrap the real processor in a Sequence ([ByteLevel, ...,
         * TemplateProcessing]); unwrap it so the rules below see the same form as an unwrapped
         * dump, where they were written. */
        const json* seq = pp;
        pp = nullptr;
        if (const json* procs = get(*seq, "processors"); procs && procs->is_array())
            for (const json& e : *procs) {
                const std::string t = str_or(e, "type", "");
                if (t == "TemplateProcessing" || t == "RobertaProcessing" || t == "BertProcessing") {
                    pp = &e;
                    break;
                }
            }
    }
    if (pp) {
        const std::string ppt = str_or(*pp, "type", "");
        /* RobertaProcessing and BertProcessing frame a sequence as `cls $A sep`; they name the
         * two tokens, which stand for BOS and EOS where the config names none (CLIP's). */
        if (ppt == "RobertaProcessing" || ppt == "BertProcessing") {
            auto framing = [&](const char* k) -> int32_t {
                const json* v = get(*pp, k);
                int32_t id = -1;
                if (!v || !v->is_array() || v->size() != 2 || !read_id((*v)[1], out.tokens.size(), &id))
                    return -1;
                return id;
            };
            const int32_t cls = framing("cls"), sep = framing("sep");
            if (cls < 0 || sep < 0) {
                RAD_ERR("%s: %s names no [token, id] cls and sep in the vocabulary", origin,
                        ppt.c_str());
                return RAD_E_FORMAT;
            }
            out.bos = cls;
            out.eos = sep;
            out.add_bos = out.add_eos = true;
        }
        if (ppt == "TemplateProcessing") {
            const json* single = get(*pp, "single");
            if (single && single->is_array() && !single->empty()) {
                auto special = [](const json& e) -> bool { return e.is_object() && e.contains("SpecialToken"); };
                const bool seq_in_middle = single->size() >= 2;
                /* The id the post-processor appends is the token HuggingFace's encode ends on;
                 * record it because the config may name a different eos. */
                auto id_of = [&](const json& e) -> int32_t {
                    const json* st = get(e, "SpecialToken");
                    if (!st) return -1;
                    const json* idt = get(*st, "id");
                    if (!idt || !idt->is_string()) return -1;
                    const auto& token = idt->get_ref<const std::string&>();
                    for (size_t i = 0; i < out.tokens.size(); ++i)
                        if (out.tokens[i] == token) return (int32_t)i;
                    return -1;
                };
                if (special(single->front()) && seq_in_middle) {
                    out.add_bos = true;
                    const int32_t id = use_post_processor_ids ? id_of(single->front()) : -1;
                    if (id >= 0) out.bos = id;
                }
                if (special(single->back()) && seq_in_middle) {
                    out.add_eos = true;
                    const int32_t id = use_post_processor_ids ? id_of(single->back()) : -1;
                    if (id >= 0) out.eos = id;
                }
            }
        }
    }

    if (pre.empty() && out.kind == RAD_TOK_BPE) {
        RAD_ERR("%s: a BPE model with no pre_tokenizer would tokenise the whole prompt as one "
                "word. Refusing.", origin);
        return RAD_E_FORMAT;
    }
    return RAD_OK;
}

}  /* namespace */

int parse_tokenizer_json_buf(std::string_view text, const char* origin, VocabBuild& out,
                             bool use_post_processor_ids) {
    /* A container-supplied file. It legitimately carries hundreds of thousands of FLAT values
     * (a vocabulary, the merges), so it reads under the container's generous bounds rather than
     * the wire's: a hostile one is refused during the read instead of becoming a tree whose
     * walk or destruction overflows this process's stack. */
    bool over = false, deep = false;
    json j = json::parse_container(text, &over, &deep);
    if (over || deep) {
        RAD_ERR("%s: %s; a tokenizer file may not carry more than %lld values or nest more "
                "than %d levels",
                origin, json::bound_why(over, deep),
                (long long)json::kContainerBudget, json::kContainerDepth);
        return RAD_E_FORMAT;
    }
    if (j.is_discarded()) {
        RAD_ERR("%s: not valid JSON", origin);
        return RAD_E_FORMAT;
    }
    out = VocabBuild{};
    out.source = origin;

    /* No id may exceed the file size in bytes. Ids are dense, so a valid file never needs a
     * larger one, and the bound keeps the token table proportional to the input. */
    const uint64_t id_limit = text.size();

    /* Json throws on the first get<>() of a value with the wrong JSON type. The reader checks
     * the shapes that decide where things are written; this turns any other mismatch into a
     * format error instead of std::terminate. */
    try {
        return interpret_tokenizer_json(j, id_limit, origin, out, use_post_processor_ids);
    } catch (const json::exception& e) {
        RAD_ERR("%s: a value has the wrong type: %s", origin, e.what());
        return RAD_E_FORMAT;
    } catch (const std::bad_alloc&) {
        RAD_ERR("%s: out of memory reading the vocabulary", origin);
        return RAD_E_NOMEM;
    }
}

int parse_tokenizer_json(const char* path, VocabBuild& out, bool use_post_processor_ids) {
    if (!path) return RAD_E_INVAL;
    std::string text;
    const int rst = read_text_file(path, text, kMaxContainerFile);
    if (rst == RAD_E_IO) {
        RAD_ERR("tokenizer: cannot open %s", path);
        return RAD_E_IO;
    }
    if (rst != RAD_OK) {
        RAD_ERR("tokenizer: %s is larger than the 256 MiB a container file may be", path);
        return RAD_E_FORMAT;
    }

    RAD_TRY(parse_tokenizer_json_buf(text, path, out, use_post_processor_ids));

    /* The sibling config carries the ids and the chat template. */
    const std::string p(path);
    const size_t slash = p.find_last_of('/');
    read_config(slash == std::string::npos ? std::string() : p.substr(0, slash + 1),
                out, use_post_processor_ids);

    RAD_INFO("tokenizer: %s -> %zu tokens, %zu merges, %zu chain steps",
             path, out.tokens.size(), out.merges.size(), out.steps.size());
    for (const VocabStep& s : out.steps) RAD_INFO("tokenizer:   %s", step_describe(s).c_str());
    return RAD_OK;
}

/* ================================================================== vocab_from_gguf */

namespace {

/* `tokenizer.ggml.pre` -> the pre-tokeniser regex list.
 *
 * llama.cpp's adapted patterns, copied verbatim from llm_tokenizer_bpe's constructor
 * (06938ac12). They are copied, not derived, because a GGUF tokenises the way llama.cpp runs
 * it: gpt-4o's `((?=[\p{L}])([^a-z]))*` is not o200k's `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*`. They
 * go through the same compiler as a tokenizer.json pattern.
 *
 * Exception: kimi-k2. llama.cpp's `\p{Han}+` is only the key of a hand-written splitter that
 * approximates Kimi-K2's pattern; as a regex it would split only Han runs. The entry here is the
 * real pattern from the model's tokenization_kimi.py.
 *
 * The list is not exhaustive. A GGUF whose `pre` is missing is refused, with the advice to
 * convert from tokenizer.json. */
struct PreEntry { const char* name; const char* regex[4]; bool byte_encode; bool ignore_merges = false; };

/* The patterns several entries share. */
constexpr const char* kGpt2 =
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)";
constexpr const char* kLlama3 =
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
constexpr const char* kQwen2 =
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
constexpr const char* kQwen35 =
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
constexpr const char* kGpt4o =
    "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}])([^a-z]))*((?=[\\p{L}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}])([^a-z]))+((?=[\\p{L}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
constexpr const char* kLines = "[^\\n]+|[\\n]+";

const PreEntry k_pre[] = {
    { "default", { "[\\p{P}\\$\\+<=>\\^~\\|]+", kGpt2, "\\p{N}+", "[0-9][0-9][0-9]" }, true },
    { "llama3", { kLlama3 }, true },
    { "llama-bpe", { kLlama3 }, true },
    { "llama-v3", { kLlama3 }, true },
    { "falcon3", { kLlama3 }, true },
    { "pixtral", { kLlama3 }, true },
    { "lfm2", { kLlama3 }, true },
    { "dbrx", { kLlama3 }, true },
    { "smaug-bpe", { kLlama3 }, true },
    { "glm4", { kLlama3 }, true },
    { "chatglm-bpe", { kLlama3 }, true },
    { "gpt-2", { kGpt2 }, true },
    { "phi-2", { kGpt2 }, true },
    { "mpt", { kGpt2 }, true },
    { "olmo", { kGpt2 }, true },
    { "jais", { kGpt2 }, true },
    { "trillion", { kGpt2 }, true },
    { "granite-docling", { kGpt2 }, true },
    { "starcoder", { "\\p{N}", kGpt2 }, true },
    { "refact", { "\\p{N}", kGpt2 }, true },
    { "command-r", { "\\p{N}", kGpt2 }, true },
    { "smollm", { "\\p{N}", kGpt2 }, true },
    { "codeshell", { "\\p{N}", kGpt2 }, true },
    { "exaone", { "\\p{N}", kGpt2 }, true },
    { "minerva-7b", { "\\p{N}", kGpt2 }, true },
    { "qwen2", { kQwen2 }, true },
    { "stablelm2", { kQwen2 }, true },
    { "deepseek-r1-qwen", { kQwen2 }, true },
    { "hunyuan", { kQwen2 }, true },
    { "solar-open", { kQwen2 }, true },
    { "grok-2", { kQwen2 }, true },
    { "qwen35", { kQwen35 }, true },
    { "qwen4", { kQwen35 }, true, true },
    { "gpt-4o", { kGpt4o }, true },
    { "llama4", { kGpt4o }, true },
    { "inkling2", { kGpt4o }, true, true },   /* Muse Glimmer */
    { "tekken", { "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}])([^a-z]))*((?=[\\p{L}])([^A-Z]))+|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}])([^a-z]))+((?=[\\p{L}])([^A-Z]))*|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" }, true },
    { "seed-coder", { "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1}| ?[^\\s\\p{L}\\p{N}\\r\\n]+|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" }, true },
    { "kimi-k2", { "[\\p{Han}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}&&[^\\p{Han}]]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}&&[^\\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}&&[^\\p{Han}]]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}&&[^\\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" }, true },
    { "whitespace", { "\\S+" }, false },
    { "gemma4", { kLines }, false },
    { "sarvam-moe", { kLines }, false },
};

}  /* namespace */

void vocab_textless(VocabBuild& out) {
    out = VocabBuild{};
    out.kind = RAD_TOK_BPE;
    out.tokens = { "<|no-text|>" };
    out.types = { RAD_TT_CONTROL };
    out.source = "none: the model reads no text";
}

int vocab_from_gguf(const GgufFile& g, VocabBuild& out) {
    out = VocabBuild{};
    out.source = g.path();

    std::string model;
    if (!g.get_str("tokenizer.ggml.model", &model)) {
        RAD_ERR("gguf: %s has no tokenizer.ggml.model", g.path().c_str());
        return RAD_E_FORMAT;
    }
    if (!g.get_strs("tokenizer.ggml.tokens", &out.tokens) || out.tokens.empty()) {
        RAD_ERR("gguf: %s has no tokenizer.ggml.tokens", g.path().c_str());
        return RAD_E_FORMAT;
    }

    std::vector<int64_t> types;
    if (g.get_i64s("tokenizer.ggml.token_type", &types) && types.size() == out.tokens.size()) {
        out.types.resize(types.size());
        for (size_t i = 0; i < types.size(); ++i) out.types[i] = (uint8_t)types[i];
    } else {
        out.types.assign(out.tokens.size(), (uint8_t)RAD_TT_NORMAL);
    }
    if (!g.get_f32s("tokenizer.ggml.scores", &out.scores) || out.scores.size() != out.tokens.size())
        out.scores.clear();

    auto id = [&](const char* k, int32_t* dst) {
        int64_t v = 0;
        if (g.get_i64(k, &v) && v >= -1 && v <= (int64_t)INT32_MAX) *dst = (int32_t)v;
    };
    id("tokenizer.ggml.bos_token_id", &out.bos);
    id("tokenizer.ggml.eos_token_id", &out.eos);
    id("tokenizer.ggml.eot_token_id", &out.eot);
    id("tokenizer.ggml.padding_token_id", &out.pad);
    id("tokenizer.ggml.unknown_token_id", &out.unk);
    id("tokenizer.ggml.seperator_token_id", &out.sep);
    if (out.eot < 0) out.eot = out.eos;
    int64_t b = 0;
    if (g.get_i64("tokenizer.ggml.add_bos_token", &b)) out.add_bos = b != 0;
    if (g.get_i64("tokenizer.ggml.add_eos_token", &b)) out.add_eos = b != 0;
    g.get_str("tokenizer.chat_template", &out.chat_template);

    auto load_gguf_merges = [&](const std::vector<std::string>& merges) {
        MergeIds ids(out.tokens);
        out.merges.reserve(merges.size());
        for (const std::string& m : merges) ids.add_spaced(m, out);
        if (ids.dropped)
            RAD_WARN("gguf: %zu of %zu merges dropped (one side of the merge is not a token); "
                     "token boundaries may differ from the reference tokeniser",
                     ids.dropped, merges.size());
    };

    if (model == "gpt2") {
        out.kind = RAD_TOK_BPE;
        std::string pre;
        if (!g.get_str("tokenizer.ggml.pre", &pre)) pre = "default";

        const PreEntry* e = nullptr;
        for (const PreEntry& p : k_pre) if (pre == p.name) { e = &p; break; }
        if (!e) {
            /* Refused per spec §12; llama.cpp falls back to `default` and splits wrongly. */
            RAD_ERR("gguf: tokenizer.ggml.pre = '%s' is not in this build's table, and guessing "
                    "would give a silently different split. Convert from the model's "
                    "tokenizer.json instead, which needs no table.", pre.c_str());
            return RAD_E_UNSUPPORTED;
        }
        out.ignore_merges = e->ignore_merges;
        for (const char* r : e->regex) {
            if (!r) break;
            VocabStep s;
            s.kind = RAD_PRE_SPLIT;
            s.arg0 = r;
            s.iarg = 1;   /* Isolated */
            out.steps.push_back(s);
        }
        if (e->byte_encode) {
            VocabStep s;
            s.kind  = RAD_PRE_BYTELEVEL;
            s.flags = 0;   /* the split above already carries the regex */
            out.steps.push_back(s);
            VocabStep d;
            d.kind = RAD_DEC_BYTELEVEL;
            out.steps.push_back(d);
        } else {
            /* SPM-shaped BPE: the vocab is raw UTF-8 with U+2581 for space. */
            out.steps.push_back(metaspace(RAD_PRE_METASPACE));
            out.steps.push_back(metaspace(RAD_DEC_METASPACE));
        }

        std::vector<std::string> merges;
        g.get_strs("tokenizer.ggml.merges", &merges);
        load_gguf_merges(merges);
    } else if (model == "llama") {
        out.kind = RAD_TOK_BPE;
        /* SPM: whitespace escaped to U+2581, byte fallback for the rest, expressed as steps so
         * the runtime has no per-model branch. llama.cpp puts U+2581 before the text (and after
         * each special token) unless the file says add_space_prefix false (Gemma's). */
        bool prefix = true;
        if (int64_t v = 0; g.get_i64("tokenizer.ggml.add_space_prefix", &v)) prefix = v != 0;
        VocabStep pre = metaspace(RAD_PRE_METASPACE), dec = metaspace(RAD_DEC_METASPACE);
        if (!prefix) pre.iarg = dec.iarg = 0;
        out.steps.push_back(pre);
        VocabStep bf;
        bf.kind = RAD_PRE_BYTE_FALLBACK;
        out.steps.push_back(bf);
        out.steps.push_back(dec);
        /* The pieces' merges: the file's when it has them, else derived from the scores. */
        std::vector<std::string> merges;
        if (g.get_strs("tokenizer.ggml.merges", &merges) && !merges.empty()) {
            load_gguf_merges(merges);
        } else if (!out.scores.empty()) {
            spm_merges_from_scores(out);
            RAD_INFO("gguf: SentencePiece vocab: %zu merges derived from the pieces' scores, as "
                     "transformers derives a tokenizer.json from a SentencePiece model, so BPE "
                     "over them splits text as SentencePiece's highest-score-first merging does",
                     out.merges.size());
        } else {
            RAD_WARN("gguf: '%s' is a SentencePiece vocab with neither merges nor scores, so text "
                     "is cut into single characters (and bytes), not the model's pieces; convert "
                     "with --tokenizer tokenizer.json for the model's split", model.c_str());
        }
    } else if (model == "t5") {
        out.kind = RAD_TOK_UNIGRAM;
        out.steps.push_back(metaspace(RAD_PRE_METASPACE));
        out.steps.push_back(metaspace(RAD_DEC_METASPACE));
    } else if (model == "bert") {
        out.kind = RAD_TOK_WORDPIECE;
        VocabStep n;
        n.kind = RAD_NORM_LOWERCASE;
        out.steps.push_back(n);
        /* BertPreTokenizer and the WordPiece decoder, as a BERT tokenizer.json declares them. */
        VocabStep w;
        w.kind  = RAD_PRE_WHITESPACE;
        w.flags = kPreBert;
        out.steps.push_back(w);
        VocabStep d;
        d.kind  = RAD_DEC_REPLACE;
        d.arg0  = "##";
        d.flags = kDecWordPiece | kDecWordPieceCleanup;
        out.steps.push_back(d);
    } else {
        RAD_ERR("gguf: tokenizer.ggml.model = '%s' is not implemented", model.c_str());
        return RAD_E_UNSUPPORTED;
    }

    RAD_INFO("gguf: vocab %zu tokens, %zu merges, %zu chain steps",
             out.tokens.size(), out.merges.size(), out.steps.size());
    for (const VocabStep& s : out.steps) RAD_INFO("gguf:   %s", step_describe(s).c_str());
    return RAD_OK;
}

/* ================================================================== serialise */

namespace {
void pad_to(std::vector<uint8_t>& b, size_t base, size_t align) {
    while ((base + b.size()) % align) b.push_back(0);
}
}  /* namespace */

int vocab_serialize(const VocabBuild& in, StringSink& strings, uint64_t off,
                    std::vector<uint8_t>& out) {
    if (in.tokens.empty()) return RAD_E_INVAL;
    if (in.tokens.size() > UINT32_MAX || in.merges.size() > UINT32_MAX ||
        in.steps.size() > UINT32_MAX) return RAD_E_INVAL;

    /* Strings go into the file's one blob and only their offsets are stored here (rad_format.h),
     * so the section is fixed-stride and mmap-walkable. */
    std::vector<rad_stroff> tok_off(in.tokens.size());
    for (size_t i = 0; i < in.tokens.size(); ++i) tok_off[i] = strings.intern(in.tokens[i]);

    std::vector<RadVocabStep> steps(in.steps.size());
    for (size_t i = 0; i < in.steps.size(); ++i) {
        steps[i].kind  = in.steps[i].kind;
        steps[i].flags = in.steps[i].flags;
        steps[i].arg0  = strings.intern(in.steps[i].arg0);
        steps[i].arg1  = strings.intern(in.steps[i].arg1);
        steps[i].iarg  = in.steps[i].iarg;
    }
    const rad_stroff tmpl = strings.intern(in.chat_template);

    out.clear();
    RadVocabHeader h{};
    h.kind     = in.kind;
    h.n_tokens = (uint32_t)in.tokens.size();
    h.n_merges = (uint32_t)in.merges.size();
    h.n_steps  = (uint32_t)in.steps.size();
    h.bos = in.bos; h.eos = in.eos; h.eot = in.eot;
    h.pad_id = in.pad; h.unk = in.unk; h.sep = in.sep;
    h.add_bos = in.add_bos ? 1u : 0u;
    h.add_eos = in.add_eos ? 1u : 0u;
    h.chat_template = tmpl;
    h.flags = in.ignore_merges ? RAD_VOCAB_IGNORE_MERGES : 0;
    out.resize(sizeof(RadVocabHeader), 0);

    /* Each array is aligned to its element type so a mapped reader can use a typed pointer.
     * The largest alignment needed is 8; the container's own rule would only require
     * RAD_ALIGN_SUB. */
    auto place = [&](size_t align, const void* p, size_t bytes) -> uint64_t {
        pad_to(out, (size_t)off, align);
        const uint64_t at = off + out.size();
        const uint8_t* s = static_cast<const uint8_t*>(p);
        out.insert(out.end(), s, s + bytes);
        return at;
    };

    if ((!in.scores.empty() && in.scores.size() != in.tokens.size()) ||
        (!in.types.empty() && in.types.size() != in.tokens.size())) {
        RAD_ERR("vocab_serialize: scores (%zu) or types (%zu) length differs from tokens (%zu)",
                in.scores.size(), in.types.size(), in.tokens.size());
        return RAD_E_INVAL;
    }

    h.tok_text_off = place(8, tok_off.data(), tok_off.size() * sizeof(rad_stroff));
    if (!in.scores.empty())
        h.tok_score_off = place(4, in.scores.data(), in.scores.size() * sizeof(float));
    if (!in.types.empty())
        h.tok_type_off = place(1, in.types.data(), in.types.size());
    if (!in.merges.empty()) {
        std::vector<uint32_t> flat(in.merges.size() * 2);
        for (size_t i = 0; i < in.merges.size(); ++i) {
            flat[i * 2 + 0] = in.merges[i].first;
            flat[i * 2 + 1] = in.merges[i].second;
        }
        h.merge_off = place(4, flat.data(), flat.size() * sizeof(uint32_t));
    }
    if (!steps.empty())
        h.step_off = place(8, steps.data(), steps.size() * sizeof(RadVocabStep));

    std::memcpy(out.data(), &h, sizeof h);
    return RAD_OK;
}

int vocab_deserialize(const void* file_base, uint64_t file_bytes, const RadVocabHeader* h,
                      VocabBuild& out) {
    if (!file_base || !h) return RAD_E_INVAL;
    const uint8_t* base = static_cast<const uint8_t*>(file_base);
    const char* strs = nullptr;
    uint64_t str_bytes = 0;
    {
        /* The string blob's extent is read from the file header at offset 0 rather than passed
         * in, so the caller cannot pass a mismatched one. */
        if (file_bytes < sizeof(RadFileHeader)) return RAD_E_FORMAT;
        RadFileHeader fh{};
        std::memcpy(&fh, base, sizeof fh);
        if (fh.str_off > file_bytes || fh.str_bytes > file_bytes - fh.str_off)
            return RAD_E_FORMAT;
        strs = reinterpret_cast<const char*>(base + fh.str_off);
        str_bytes = fh.str_bytes;
    }
    /* Guard against offset-aliasing OOM bombs where millions of entries share one large string. */
    const size_t max_decoded = std::max<size_t>((size_t)str_bytes * 4, 256ull << 20);
    size_t decoded_bytes = 0;
    bool decoded_over = false;
    auto S = [&](rad_stroff o) -> std::string {
        if (o >= str_bytes) {
            decoded_over = true;
            return {};
        }
        const char* p = strs + o;
        const size_t max = (size_t)(str_bytes - o);
        const size_t len = strnlen(p, max);
        if (len > max_decoded - decoded_bytes) {
            decoded_over = true;
            return {};
        }
        decoded_bytes += len;
        return std::string(p, len);
    };
    auto in_file = [&](uint64_t o, uint64_t n) { return o <= file_bytes && n <= file_bytes - o; };

    out = VocabBuild{};
    out.kind = h->kind;
    out.bos = h->bos; out.eos = h->eos; out.eot = h->eot;
    out.pad = h->pad_id; out.unk = h->unk; out.sep = h->sep;
    out.add_bos = h->add_bos != 0;
    out.add_eos = h->add_eos != 0;
    out.ignore_merges = (h->flags & RAD_VOCAB_IGNORE_MERGES) != 0;
    out.chat_template = S(h->chat_template);
    if (decoded_over) return RAD_E_FORMAT;

    if ((h->n_tokens && !h->tok_text_off) ||
        !in_file(h->tok_text_off, (uint64_t)h->n_tokens * sizeof(rad_stroff)))
        return RAD_E_FORMAT;
    out.tokens.resize(h->n_tokens);
    for (uint32_t i = 0; i < h->n_tokens; ++i) {
        rad_stroff o = 0;
        std::memcpy(&o, base + h->tok_text_off + (uint64_t)i * sizeof(rad_stroff), sizeof o);
        out.tokens[i] = S(o);
        if (decoded_over) return RAD_E_FORMAT;
    }

    if (h->tok_score_off) {
        if (!in_file(h->tok_score_off, (uint64_t)h->n_tokens * sizeof(float))) return RAD_E_FORMAT;
        out.scores.resize(h->n_tokens);
        if (h->n_tokens)
            std::memcpy(out.scores.data(), base + h->tok_score_off,
                        (size_t)h->n_tokens * sizeof(float));
    }
    if (h->tok_type_off) {
        if (!in_file(h->tok_type_off, h->n_tokens)) return RAD_E_FORMAT;
        const uint8_t* p = base + h->tok_type_off;
        out.types.assign(p, p + h->n_tokens);
    }
    if (h->merge_off) {
        if (!in_file(h->merge_off, (uint64_t)h->n_merges * 2 * sizeof(uint32_t)))
            return RAD_E_FORMAT;
        out.merges.resize(h->n_merges);
        for (uint32_t i = 0; i < h->n_merges; ++i) {
            uint32_t pair[2];
            std::memcpy(pair, base + h->merge_off + (uint64_t)i * sizeof pair, sizeof pair);
            out.merges[i] = { pair[0], pair[1] };
        }
    }
    if (h->step_off) {
        if (!in_file(h->step_off, (uint64_t)h->n_steps * sizeof(RadVocabStep)))
            return RAD_E_FORMAT;
        out.steps.resize(h->n_steps);
        for (uint32_t i = 0; i < h->n_steps; ++i) {
            RadVocabStep rs{};
            std::memcpy(&rs, base + h->step_off + (uint64_t)i * sizeof rs, sizeof rs);
            out.steps[i].kind  = rs.kind;
            out.steps[i].flags = rs.flags;
            out.steps[i].arg0  = S(rs.arg0);
            out.steps[i].arg1  = S(rs.arg1);
            if (decoded_over) return RAD_E_FORMAT;
            out.steps[i].iarg  = rs.iarg;
        }
    }
    return RAD_OK;
}

}  /* namespace rad */
