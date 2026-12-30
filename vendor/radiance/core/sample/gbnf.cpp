/* gbnf.cpp -- the GBNF grammar state machine, lifted from llama.cpp `src/llama-grammar.cpp` at
 * upstream commit 06938ac12 (MIT). See gbnf.h for the list of changes, and gbnf_mask.cpp for how a
 * token mask is produced.
 */
#include "gbnf.h"
#include "gbnf_internal.h"
#include "rad_internal.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <list>
#include <mutex>
#include <new>
#include <unordered_map>
#include <stdexcept>

namespace rad {

using gbnf::GbnfLimit;
using gbnf::GbnfRuleSet;
using gbnf::OpWork;
using gbnf::SetBuild;
using gbnf::advance_stack;
using gbnf::decode_utf8;
using gbnf::is_end_of_sequence;
using gbnf::match_char;
using gbnf::match_token;
using gbnf::kMaxCompileBytes;
using gbnf::kMaxNesting;

namespace gbnf {

void throw_set_limit() {
    throw GbnfLimit("the grammar's parse forks into more than " + std::to_string(kMaxStacks) +
                    " stacks or " + std::to_string(kMaxSetElems) +
                    " stack elements at one position");
}

std::string mask_limit_hint(size_t plan_bytes) {
    return " (--grammar-mask-mib, currently " + std::to_string(plan_bytes >> 20) +
           " MiB; raise it to serve this grammar)";
}

void OpWork::over() const {
    if (compile)
        throw GbnfLimit("compiling the grammar's token mask plan needs more than " +
                        std::to_string(limit) + " units of work" + mask_limit_hint(plan_bytes));
    throw GbnfLimit("the grammar needs more than " + std::to_string(limit) +
                    " units of stack work at one position");
}

uint64_t stack_hash(const GbnfStack& s) {
    uint64_t h = kFnv1a64Basis;
    for (const GbnfElement* e : s) { h ^= (uint64_t)(uintptr_t)e; h *= kFnv1a64Prime; }
    return h ^ s.size();
}

void SetBuild::insert(GbnfStacks& out, GbnfStack s) {
    work.add(s.size() + kStackCost / 4);
    if (index.empty() && out.size() < kIndexFrom) {
        if (std::find(out.begin(), out.end(), s) != out.end()) return;
    } else {
        if (index.empty())
            for (size_t i = 0; i < out.size(); ++i) index.emplace(stack_hash(out[i]), i);
        const uint64_t h = stack_hash(s);
        const auto range = index.equal_range(h);
        for (auto it = range.first; it != range.second; ++it)
            if (out[it->second] == s) return;
        index.emplace(h, out.size());
    }
    add(s.size());
    out.push_back(std::move(s));
}

/* ================================================================== UTF-8 */

/* Called after consuming one continuation byte into `value`, leaving `n_remain_after` bytes
 * still needed. A valid lead (C2..DF, E0..EF, F0..F4) has already been checked, so:
 *   n_remain_after == 2: byte 2 of a 4-byte sequence (F0..F4); must yield 0x10..0x10F.
 *   n_remain_after == 1: byte 2 of a 3-byte sequence (E0..EF) or byte 3 of a 4-byte sequence;
 *                        must be >= 0x20 (not E0 80..9F) and not 0x360..0x37F (not ED A0..BF).
 *   n_remain_after == 0: final continuation byte of an already-validated prefix. */
static inline bool utf8_step_ok(uint32_t value, int n_remain_after) {
    if (n_remain_after == 2) return value >= 0x10u && value <= 0x10Fu;
    if (n_remain_after == 1) return value >= 0x20u && (value < 0x360u || value > 0x37Fu);
    return true;
}

std::pair<uint32_t, const char*> decode_utf8(const char* src) {
    const uint8_t first_byte = (uint8_t)*src;
    int           n_remain   = 0;
    uint32_t      value      = 0;
    if (first_byte < 0x80) {
        return { first_byte, src + 1 };
    } else if (first_byte >= 0xC2 && first_byte <= 0xDF) {
        n_remain = 1;
        value    = first_byte & 0x1Fu;
    } else if (first_byte >= 0xE0 && first_byte <= 0xEF) {
        n_remain = 2;
        value    = first_byte & 0x0Fu;
    } else if (first_byte >= 0xF0 && first_byte <= 0xF4) {
        n_remain = 3;
        value    = first_byte & 0x07u;
    } else {
        throw std::runtime_error("invalid UTF-8 lead byte in grammar");
    }
    const char* pos = src + 1;
    while (n_remain > 0) {
        const uint8_t next_byte = (uint8_t)*pos;
        if ((next_byte >> 6) != 2)
            throw std::runtime_error("invalid UTF-8 continuation byte in grammar");
        value = (value << 6) + (next_byte & 0x3Fu);
        ++pos;
        --n_remain;
        if (!utf8_step_ok(value, n_remain))
            throw std::runtime_error("invalid UTF-8 code point in grammar");
    }
    return { value, pos };
}

std::pair<std::vector<uint32_t>, PartialUtf8> decode_utf8(const std::string& src,
                                                         PartialUtf8 partial_start) {
    std::vector<uint32_t> cps;
    const PartialUtf8 p = decode_utf8(src, partial_start, &cps);
    return { std::move(cps), p };
}

PartialUtf8 decode_utf8(const std::string& src, PartialUtf8 partial_start,
                        std::vector<uint32_t>* out) {
    const char* pos = src.data();
    const char* const end = pos + src.size();
    std::vector<uint32_t>& cps = *out;
    cps.clear();
    cps.reserve(src.size() + 1);

    auto fail = [&]() -> PartialUtf8 {
        cps.clear();
        cps.push_back(0);
        return PartialUtf8{ 0, -1 };
    };

    uint32_t value    = partial_start.value;
    int      n_remain = partial_start.n_remain;

    auto consume_cont = [&]() -> bool {
        while (pos < end && n_remain > 0) {
            const uint8_t next_byte = (uint8_t)*pos;
            if ((next_byte >> 6) != 2) return false;
            value = (value << 6) + (next_byte & 0x3F);
            ++pos;
            --n_remain;
            if (!utf8_step_ok(value, n_remain)) return false;
        }
        return true;
    };

    if (n_remain < 0 || !consume_cont()) return fail();
    if (partial_start.n_remain > 0 && n_remain == 0) cps.push_back(value);

    while (pos < end) {
        const uint8_t first_byte = (uint8_t)*pos;
        /* NUL cannot be represented in the 0-terminated codepoint buffer or matched by GBNF;
         * reject any embedded or leading NUL rather than silently truncating the piece. */
        if (first_byte == 0) return fail();
        if (first_byte < 0x80) {
            n_remain = 0;
            value    = first_byte;
        } else if (first_byte >= 0xC2 && first_byte <= 0xDF) {
            n_remain = 1;
            value    = first_byte & 0x1Fu;
        } else if (first_byte >= 0xE0 && first_byte <= 0xEF) {
            n_remain = 2;
            value    = first_byte & 0x0Fu;
        } else if (first_byte >= 0xF0 && first_byte <= 0xF4) {
            n_remain = 3;
            value    = first_byte & 0x07u;
        } else {
            return fail();
        }
        ++pos;
        if (!consume_cont()) return fail();
        if (n_remain == 0) cps.push_back(value);
    }
    cps.push_back(0);
    return PartialUtf8{ value, n_remain };
}

}  /* namespace gbnf */

/* ================================================================== the per-vocabulary cache
 *
 * Everything GBNF derives from a vocabulary (the vocabulary index and the programs compiled
 * against it) lives on the VocabView itself, with the vocabulary's lifetime. A global table keyed
 * on the view's pointer would serve a stale index or program to a new view allocated at the same
 * address, silently admitting the wrong token set. It also makes the program cap per vocabulary.
 */
namespace {

constexpr const char* kLazyNoTrigger =
    "a lazy grammar needs at least one word or token trigger; without one it never constrains";

const std::string& effective_root(const std::string& root) {
    static const std::string kDefaultRoot = "root";
    return root.empty() ? kDefaultRoot : root;
}

inline uint64_t mix64(uint64_t x) { return rad::splitmix64(x); }

inline uint64_t fnv1a_bytes(uint64_t h, const void* data, size_t n) {
    return rad::fnv1a64(data, n, h);
}

uint64_t compute_vocab_fingerprint(const VocabView& v) {
    const int32_t n = v.n_tokens();
    uint64_t h = kFnv1a64Basis;
    h = mix64(h ^ (uint64_t)(uint32_t)n);
    for (int32_t id = 0; id < n; ++id) {
        const std::string& piece = v.token_piece(id);
        const uint8_t eog = v.is_eog(id) ? 1u : 0u;
        h ^= (uint64_t)piece.size() ^ ((uint64_t)eog << 56);
        h *= kFnv1a64Prime;
        if (!piece.empty()) h = fnv1a_bytes(h, piece.data(), piece.size());
    }
    h = mix64(h);
    return h ? h : 1ull;
}

void compute_program_hashes(uint64_t fp, const std::string& r, const std::string& t,
                            uint64_t* out_h1, uint64_t* out_h2) {
    uint64_t h1 = mix64(fp ^ 0x517cc1b727220a95ull);
    h1 = fnv1a_bytes(h1, r.data(), r.size());
    h1 = mix64(h1 ^ (uint64_t)r.size());
    h1 = fnv1a_bytes(h1, t.data(), t.size());
    *out_h1 = mix64(h1 ^ (uint64_t)t.size());

    uint64_t h2 = mix64(fp ^ 0x9e3779b97f4a7c15ull);
    h2 = fnv1a_bytes(h2 ^ 0xa0761d6478bd642full, t.data(), t.size());
    h2 = mix64(h2 ^ (uint64_t)t.size());
    h2 = fnv1a_bytes(h2 ^ 0xe7037ed1a0b428dbull, r.data(), r.size());
    *out_h2 = mix64(h2 ^ (uint64_t)r.size());
}

struct ProgramKey {
    uint64_t    vocab_fp = 0;
    std::string root;
    std::string text;
    uint64_t    hash  = 0;
    uint64_t    hash2 = 0;

    static ProgramKey make(uint64_t fp, const std::string& r, const std::string& t) {
        ProgramKey k;
        k.vocab_fp = fp;
        k.root = r;
        k.text = t;
        compute_program_hashes(fp, r, t, &k.hash, &k.hash2);
        return k;
    }

    bool operator==(const ProgramKey& o) const {
        if (this == &o) return true;
        return hash == o.hash && hash2 == o.hash2 && vocab_fp == o.vocab_fp &&
               root == o.root && text == o.text;
    }
};

struct ProgramKeyHash {
    size_t operator()(const ProgramKey& k) const noexcept { return (size_t)k.hash; }
};

struct VocabGbnf {
    static constexpr size_t kDefaultMaxPrograms = 256;

    std::mutex mu;
    std::shared_ptr<const gbnf::VocabIndex> index;
    double   index_ms = 0.0;
    std::atomic<uint64_t> vocab_fp{0};

    /* One compiled immutable program per (vocab_fingerprint, root, text). The LRU list pins up to
     * `max_entries` / `max_bytes` most recently used programs with O(1) hit promotion while
     * keeping weak references to any evicted program still held by an in-flight request, so active
     * requests always share one compiled program and the scheduler thread never recompiles. Both
     * pointers refer into node-stable `std::unordered_map` entries. */
    struct Cached;
    using LruList = std::list<std::pair<const ProgramKey*, Cached*>>;

    struct Cached {
        std::shared_ptr<const GbnfProgram> pinned;
        std::weak_ptr<const GbnfProgram>   alive;
        size_t                             bytes  = 0;
        bool                               in_lru = false;
        LruList::iterator                  lru_it;
    };

    using ProgramMap = std::unordered_map<ProgramKey, Cached, ProgramKeyHash>;

    ProgramMap programs;
    LruList    lru;
    size_t     max_entries  = kDefaultMaxPrograms;
    size_t     max_bytes    = gbnf::kMaxPinnedBytes;
    gbnf::PlanLimits plan_limits;
    size_t     pinned_bytes = 0;
    uint64_t   hits         = 0;
    uint64_t   misses       = 0;
    uint64_t   evictions    = 0;
    /* Incremented whenever any compiled program for this vocabulary updates its mask memo, so
     * cache_refresh_bytes skips O(N) LRU scans on hits when no memo has changed. */
    std::shared_ptr<std::atomic<uint64_t>> memo_gen = std::make_shared<std::atomic<uint64_t>>(0);
    uint64_t                               last_memo_gen = 0;
};

}  /* namespace */

/* Created on first use under a process-wide lock; contents are guarded by the cache's own lock,
 * which is held for a whole vocabulary index build (slow on a quarter-million-piece vocabulary). */
static VocabGbnf& gbnf_cache_for(const VocabView* v) {
    static std::mutex m;
    std::lock_guard<std::mutex> lk(m);
    if (!v->gbnf_cache) v->gbnf_cache = std::make_shared<VocabGbnf>();
    return *static_cast<VocabGbnf*>(v->gbnf_cache.get());
}

static uint64_t vocab_fp_locked(VocabGbnf& C, const VocabView* v) {
    uint64_t fp = C.vocab_fp.load(std::memory_order_acquire);
    if (fp == 0) {
        fp = compute_vocab_fingerprint(*v);
        C.vocab_fp.store(fp, std::memory_order_release);
    }
    return fp;
}

uint64_t gbnf_vocab_fingerprint(const VocabView* vocab) {
    if (!vocab) return 0;
    VocabGbnf& C = gbnf_cache_for(vocab);
    const uint64_t fast = C.vocab_fp.load(std::memory_order_acquire);
    if (fast != 0) return fast;
    std::lock_guard<std::mutex> lk(C.mu);
    return vocab_fp_locked(C, vocab);
}

static std::shared_ptr<const gbnf::VocabIndex> vocab_index_for(const VocabView* v) {
    VocabGbnf& C = gbnf_cache_for(v);
    std::lock_guard<std::mutex> lk(C.mu);
    if (!C.index) {
        const auto t0 = std::chrono::steady_clock::now();
        C.index = gbnf::vocab_index_build(*v);
        C.index_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0).count();
    }
    return C.index;
}

int gbnf_prepare_vocab(const VocabView* vocab, GbnfVocabInfo* info) {
    if (!vocab) return RAD_E_INVAL;
    try {
        const auto x = vocab_index_for(vocab);
        VocabGbnf& C = gbnf_cache_for(vocab);
        std::lock_guard<std::mutex> lk(C.mu);
        (void)vocab_fp_locked(C, vocab);
        if (info) {
            info->build_ms = C.index_ms;
            info->bytes    = gbnf::vocab_index_bytes(*x);
        }
    } catch (const std::bad_alloc&) {
        return RAD_E_NOMEM;
    }
    return RAD_OK;
}

/* ================================================================== lexing helpers */

/* Where a parse error is, for its message: the rest of the line, at most 40 bytes. Not the rest
 * of the grammar, which can be megabytes for a generated one. The cut backs up to a character
 * boundary: the message reaches a JSON error body, whose encoder refuses broken UTF-8. */
static std::string where(const char* p) {
    size_t n = 0;
    while (p[n] && p[n] != '\n' && p[n] != '\r' && n < 40) ++n;
    const bool cut = p[n] && p[n] != '\n' && p[n] != '\r';
    if (cut)
        while (n > 0 && ((unsigned char)p[n] & 0xC0u) == 0x80u) --n;
    std::string s(p, n);
    if (cut) s += "...";
    return s;
}

static bool is_digit_char(char c) { return '0' <= c && c <= '9'; }
static bool is_word_char(char c) {
    return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') || c == '-' || is_digit_char(c);
}

static std::pair<uint32_t, const char*> parse_hex(const char* src, int size) {
    const char* pos = src;
    const char* end = src + size;
    uint32_t value = 0;
    for (; pos < end && *pos; pos++) {
        value <<= 4;
        const char c = *pos;
        if      ('a' <= c && c <= 'f') value += (uint32_t)(c - 'a' + 10);
        else if ('A' <= c && c <= 'F') value += (uint32_t)(c - 'A' + 10);
        else if ('0' <= c && c <= '9') value += (uint32_t)(c - '0');
        else break;
    }
    if (pos != end)
        throw std::runtime_error("expecting " + std::to_string(size) + " hex chars at " + where(src));
    return { value, pos };
}

static const char* parse_space(const char* src, bool newline_ok) {
    const char* pos = src;
    while (*pos == ' ' || *pos == '\t' || *pos == '#' ||
           (newline_ok && (*pos == '\r' || *pos == '\n'))) {
        if (*pos == '#') { while (*pos && *pos != '\r' && *pos != '\n') pos++; }
        else pos++;
    }
    return pos;
}

static const char* parse_name(const char* src) {
    const char* pos = src;
    while (is_word_char(*pos)) pos++;
    if (pos == src) throw std::runtime_error(std::string("expecting name at ") + where(src));
    return pos;
}

static const char* parse_int(const char* src) {
    const char* pos = src;
    while (is_digit_char(*pos)) pos++;
    if (pos == src) throw std::runtime_error(std::string("expecting integer at ") + where(src));
    return pos;
}

/* The repetition count in [src, end), already checked to be digits. A count past 2^64 - 2 is
 * refused here (UINT64_MAX means "no maximum"); smaller ones are judged by the compile budget in
 * handle_repetitions. */
static uint64_t parse_count(const char* src, const char* end) {
    uint64_t v = 0;
    for (const char* p = src; p < end; ++p)
        if (__builtin_mul_overflow(v, 10u, &v) ||
            __builtin_add_overflow(v, (uint64_t)(*p - '0'), &v) || v == UINT64_MAX)
            throw std::runtime_error("repetition count " + std::string(src, (size_t)(end - src)) +
                                     " is past what any grammar can expand to");
    return v;
}

static std::pair<uint32_t, const char*> parse_char(const char* src) {
    if (*src == '\\') {
        switch (src[1]) {
            case 'x': return parse_hex(src + 2, 2);
            case 'u': return parse_hex(src + 2, 4);
            case 'U': return parse_hex(src + 2, 8);
            case 't': return { (uint32_t)'\t', src + 2 };
            case 'r': return { (uint32_t)'\r', src + 2 };
            case 'n': return { (uint32_t)'\n', src + 2 };
            case '\\': case '"': case '[': case ']':
                return { (uint32_t)(uint8_t)src[1], src + 2 };
            default:
                throw std::runtime_error(std::string("unknown escape at ") + where(src));
        }
    } else if (*src) {
        return decode_utf8(src);
    }
    throw std::runtime_error("unexpected end of input");
}

/* `<[id]>` is a literal token id; `<text>` resolves through the vocabulary and must tokenise to
 * exactly one token, since a rule element is one terminal. */
static std::pair<uint32_t, const char*> parse_token(const VocabView* vocab, const char* src) {
    const char* pos = src;
    if (*pos != '<') throw std::runtime_error(std::string("expecting '<' at ") + where(pos));
    pos++;

    if (*pos == '[') {
        pos++;
        const char* int_end = parse_int(pos);
        uint64_t raw = 0;
        for (const char* p = pos; p < int_end; ++p) {
            if (__builtin_mul_overflow(raw, 10u, &raw) ||
                __builtin_add_overflow(raw, (uint64_t)(*p - '0'), &raw) ||
                raw > UINT32_MAX) {
                throw std::runtime_error("token id " + std::string(pos, (size_t)(int_end - pos)) +
                                         " is out of range");
            }
        }
        if (vocab && raw >= (uint64_t)std::max<int32_t>(0, vocab->n_tokens())) {
            throw std::runtime_error("token id " + std::string(pos, (size_t)(int_end - pos)) +
                                     " is outside the vocabulary of " +
                                     std::to_string(vocab->n_tokens()) + " tokens");
        }
        const uint32_t id = (uint32_t)raw;
        pos = int_end;
        if (*pos != ']') throw std::runtime_error(std::string("expecting ']' at ") + where(pos));
        pos++;
        if (*pos != '>') throw std::runtime_error(std::string("expecting '>' at ") + where(pos));
        pos++;
        return { id, pos };
    }

    if (!vocab) throw std::runtime_error(std::string("no vocabulary to parse token at ") + where(src));

    while (*pos != 0 && *pos != '>') pos++;
    if (*pos != '>') throw std::runtime_error(std::string("expecting '>' at ") + where(pos));
    pos++;

    std::vector<int32_t> toks;
    const std::string text(src, (size_t)(pos - src));
    if (vocab->tokenize_special(text, &toks) < 0 || toks.size() != 1 ||
        toks[0] < 0 || toks[0] >= vocab->n_tokens())
        throw std::runtime_error("invalid token '" + text + "' (must be exactly one token)");
    return { (uint32_t)toks[0], pos };
}

/* ================================================================== the parser */

/* Bytes a symbol costs beyond its name: its map node and its rule slot. */
static constexpr uint64_t kSymbolOverhead = 64 + sizeof(GbnfRule);

/* Written as a subtraction so a huge `bytes` (a client count times a size) cannot wrap the sum;
 * budget_used_ never exceeds the budget, so the subtraction cannot underflow. */
void GbnfParser::charge(uint64_t bytes) {
    if (bytes > kMaxCompileBytes - budget_used_)
        throw std::runtime_error("the grammar expands past " +
                                 std::to_string(kMaxCompileBytes >> 20) + " MiB when compiled; "
                                 "reduce its repetition counts or the size of what they repeat");
    budget_used_ += bytes;
}

uint32_t GbnfParser::get_symbol_id(const char* src, size_t len) {
    const uint32_t next_id = (uint32_t)symbol_ids_.size();
    auto r = symbol_ids_.emplace(std::string(src, len), next_id);
    if (r.second) charge(len + kSymbolOverhead);
    return r.first->second;
}

/* A generated name repeats its base, so many generated rules under a long name amplify the text;
 * charged accordingly. */
uint32_t GbnfParser::generate_symbol_id(const std::string& base) {
    charge(base.size() + 12 + kSymbolOverhead);
    const uint32_t next_id = (uint32_t)symbol_ids_.size();
    symbol_ids_[base + '_' + std::to_string(next_id)] = next_id;
    return next_id;
}

void GbnfParser::add_rule(uint32_t id, const GbnfRule& rule) {
    if (rules_.size() <= id) rules_.resize(id + 1);
    rules_[id] = rule;
}

const char* GbnfParser::parse_alternates(const char* src, const std::string& rule_name,
                                         uint32_t rule_id, bool is_nested) {
    GbnfRule rule;
    const char* pos = parse_sequence(src, rule_name, rule, is_nested);
    while (*pos == '|') {
        rule.push_back({ GRE_ALT, 0 });
        pos = parse_space(pos + 1, true);
        pos = parse_sequence(pos, rule_name, rule, is_nested);
    }
    rule.push_back({ GRE_END, 0 });
    add_rule(rule_id, rule);
    return pos;
}

const char* GbnfParser::parse_sequence(const char* src, const std::string& rule_name,
                                       GbnfRule& rule, bool is_nested) {
    size_t last_sym_start = rule.size();
    const char* pos = src;

    /* S{m,n} is rewritten into rules rather than counted at match time, so the machine stays a
     * pushdown automaton without counters:
     *   S{m,n} -> S S ... (m times) S'(n-m),  S'(x) ::= S S'(x-1) |
     *   S{m,}  -> S S ... (m times) S',       S'    ::= S S' |
     *   S*     -> S{0,}     S+ -> S{1,}       S? -> S{0,1}
     *
     * The expansion is bounded by its size, charged to the compile budget before it is built, not
     * by a repetition count (upstream's cap of 2000 rejects ordinary schemas such as
     * `maxLength: 8000`). It is linear in the count, and nothing after the parse is worse than
     * linear in the rules; the mask plan gives every link past the longest token one class. So
     * `[^"]{0,8000}` costs about a megabyte and yields the same plan as `[^"]{0,1999}`.
     *
     * S'(x) depends only on S and x, so the links are shared: every bounded repetition of the same
     * operand points into one chain (rep_links_), and S{0,2000} after S{0,4000} builds nothing. */
    auto handle_repetitions = [&](uint64_t min_times, uint64_t max_times) {
        const bool no_max = max_times == UINT64_MAX;
        if (last_sym_start == rule.size())
            throw std::runtime_error(std::string("expecting preceding item to */+/?/{ at ") + where(pos));

        /* `n_opt` below is max - min, which a reversed range would wrap to ~1.8e19 rules. */
        if (!no_max && max_times < min_times)
            throw std::runtime_error("repetition {" + std::to_string(min_times) + "," +
                                     std::to_string(max_times) + "} has its minimum above its "
                                     "maximum");

        const GbnfRule prev_rule(rule.begin() + (std::ptrdiff_t)last_sym_start, rule.end());

        /* A refusal names the repetition the client wrote. */
        try {
            const uint64_t n_opt = no_max ? 1 : max_times - min_times;

            /* A bounded repetition's chain of links for this operand, shared with every earlier
             * bounded repetition of it; only the links it lacks are built. */
            std::vector<uint32_t>* links = nullptr;
            uint64_t n_new = n_opt;
            if (!no_max && n_opt > 0) {
                std::vector<std::pair<uint32_t, uint32_t>> key;
                key.reserve(prev_rule.size());
                for (const auto& e : prev_rule) key.emplace_back((uint32_t)e.type, e.value);
                links = &rep_links_[std::move(key)];
                n_new = n_opt > links->size() ? n_opt - links->size() : 0;
            }

            /* Charge the copies up front: the operand once per required count beyond the first,
             * and once per optional rule built plus its reference, ALT and END. Counts reach
             * 2^64 - 2, so overflow saturates and is refused before the loops run. Each generated
             * rule's name and slot are charged again in generate_symbol_id. */
            {
                const uint64_t w      = prev_rule.size();
                uint64_t req = 0, opt = 0, copies = 0, bytes = 0;
                const bool wraps =
                    __builtin_mul_overflow(min_times > 1 ? min_times - 1 : 0, w, &req) ||
                    __builtin_mul_overflow(n_new, w + 3, &opt) ||
                    __builtin_add_overflow(req, opt, &copies) ||
                    __builtin_mul_overflow(copies, (uint64_t)sizeof(GbnfElement), &bytes);
                charge(wraps ? UINT64_MAX : bytes);
            }

            if (min_times == 0) {
                rule.resize(last_sym_start);
            } else {
                for (uint64_t i = 1; i < min_times; i++)
                    rule.insert(rule.end(), prev_rule.begin(), prev_rule.end());
            }

            GbnfRule rec_rule(prev_rule);
            if (no_max) {
                const uint32_t rec_rule_id = generate_symbol_id(rule_name);
                rec_rule.push_back({ GRE_RULE_REF, rec_rule_id });
                rec_rule.push_back({ GRE_ALT, 0 });
                rec_rule.push_back({ GRE_END, 0 });
                add_rule(rec_rule_id, rec_rule);
                rule.push_back({ GRE_RULE_REF, rec_rule_id });
            } else if (n_opt > 0) {
                while (links->size() < n_opt) {
                    rec_rule.resize(prev_rule.size());
                    const uint32_t rec_rule_id = generate_symbol_id(rule_name);
                    if (!links->empty()) rec_rule.push_back({ GRE_RULE_REF, links->back() });
                    rec_rule.push_back({ GRE_ALT, 0 });
                    rec_rule.push_back({ GRE_END, 0 });
                    add_rule(rec_rule_id, rec_rule);
                    links->push_back(rec_rule_id);
                }
                rule.push_back({ GRE_RULE_REF, (*links)[n_opt - 1] });
            }
        } catch (const std::runtime_error& ex) {
            throw std::runtime_error("the repetition {" + std::to_string(min_times) + "," +
                                     (no_max ? std::string() : std::to_string(max_times)) + "}: " +
                                     ex.what());
        }
    };

    while (*pos) {
        if (*pos == '"') {                                   /* literal string */
            pos++;
            last_sym_start = rule.size();
            while (*pos != '"') {
                if (!*pos) throw std::runtime_error("unexpected end of input");
                auto cp = parse_char(pos);
                pos = cp.second;
                rule.push_back({ GRE_CHAR, cp.first });
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '[') {                            /* char range(s) */
            pos++;
            GreType start_type = GRE_CHAR;
            if (*pos == '^') { pos++; start_type = GRE_CHAR_NOT; }
            last_sym_start = rule.size();
            while (*pos != ']') {
                if (!*pos) throw std::runtime_error("unexpected end of input");
                auto cp = parse_char(pos);
                pos = cp.second;
                const GreType type = last_sym_start < rule.size() ? GRE_CHAR_ALT : start_type;
                rule.push_back({ type, cp.first });
                if (pos[0] == '-' && pos[1] != ']') {
                    if (!pos[1]) throw std::runtime_error("unexpected end of input");
                    auto hi = parse_char(pos + 1);
                    pos = hi.second;
                    rule.push_back({ GRE_CHAR_RNG_UPPER, hi.first });
                }
            }
            if (last_sym_start == rule.size())
                throw std::runtime_error("empty character class");
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '<' || *pos == '!') {             /* token terminal */
            GreType type = GRE_TOKEN;
            if (*pos == '!') { type = GRE_TOKEN_NOT; pos++; }
            auto tp = parse_token(vocab_, pos);
            last_sym_start = rule.size();
            rule.push_back({ type, tp.first });
            pos = parse_space(tp.second, is_nested);
        } else if (is_word_char(*pos)) {                     /* rule reference */
            const char* name_end = parse_name(pos);
            const uint32_t ref = get_symbol_id(pos, (size_t)(name_end - pos));
            pos = parse_space(name_end, is_nested);
            last_sym_start = rule.size();
            rule.push_back({ GRE_RULE_REF, ref });
        } else if (*pos == '(') {                            /* grouping */
            if (++depth_ > kMaxNesting)
                throw std::runtime_error("parentheses nest more than " +
                                         std::to_string(kMaxNesting) + " deep");
            pos = parse_space(pos + 1, true);
            const uint32_t sub_rule_id = generate_symbol_id(rule_name);
            pos = parse_alternates(pos, rule_name, sub_rule_id, true);
            --depth_;
            last_sym_start = rule.size();
            rule.push_back({ GRE_RULE_REF, sub_rule_id });
            if (*pos != ')') throw std::runtime_error(std::string("expecting ')' at ") + where(pos));
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '.') {                            /* any char */
            last_sym_start = rule.size();
            rule.push_back({ GRE_CHAR_ANY, 0 });
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '*') {
            pos = parse_space(pos + 1, is_nested);
            handle_repetitions(0, UINT64_MAX);
        } else if (*pos == '+') {
            pos = parse_space(pos + 1, is_nested);
            handle_repetitions(1, UINT64_MAX);
        } else if (*pos == '?') {
            pos = parse_space(pos + 1, is_nested);
            handle_repetitions(0, 1);
        } else if (*pos == '{') {
            pos = parse_space(pos + 1, is_nested);
            if (!is_digit_char(*pos))
                throw std::runtime_error(std::string("expecting an int at ") + where(pos));
            const char* int_end = parse_int(pos);
            const uint64_t min_times = parse_count(pos, int_end);
            pos = parse_space(int_end, is_nested);

            uint64_t max_times = UINT64_MAX;
            if (*pos == '}') {
                max_times = min_times;
                pos = parse_space(pos + 1, is_nested);
            } else if (*pos == ',') {
                pos = parse_space(pos + 1, is_nested);
                if (is_digit_char(*pos)) {
                    const char* e = parse_int(pos);
                    max_times = parse_count(pos, e);
                    pos = parse_space(e, is_nested);
                }
                if (*pos != '}') throw std::runtime_error(std::string("expecting '}' at ") + where(pos));
                pos = parse_space(pos + 1, is_nested);
            } else {
                throw std::runtime_error(std::string("expecting ',' at ") + where(pos));
            }
            handle_repetitions(min_times, max_times);
        } else {
            break;
        }
    }
    return pos;
}

const char* GbnfParser::parse_rule(const char* src) {
    const char* name_end = parse_name(src);
    const char* pos      = parse_space(name_end, false);
    const size_t name_len = (size_t)(name_end - src);
    const uint32_t rule_id = get_symbol_id(src, name_len);
    const std::string name(src, name_len);

    if (!(pos[0] == ':' && pos[1] == ':' && pos[2] == '='))
        throw std::runtime_error(std::string("expecting ::= at ") + where(pos));
    pos = parse_space(pos + 3, true);

    /* An error inside a rule names the rule. Grammars generated from a schema or tool list name
     * rules after the tool and property, so this points the client at the failing part. */
    try {
        pos = parse_alternates(pos, name, rule_id, false);
    } catch (const std::runtime_error& ex) {
        throw std::runtime_error("rule '" + name + "': " + ex.what());
    }

    if (*pos == '\r')      pos += pos[1] == '\n' ? 2 : 1;
    else if (*pos == '\n') pos++;
    else if (*pos)         throw std::runtime_error(std::string("expecting newline or end at ") + where(pos));
    return parse_space(pos, true);
}

int GbnfParser::parse(const char* src, std::string* err) {
    if (!src) return RAD_E_INVAL;
    symbol_ids_.clear();
    rules_.clear();
    budget_used_ = 0;
    rep_links_.clear();
    depth_       = 0;
    try {
        const char* pos = parse_space(src, true);
        while (*pos) pos = parse_rule(pos);

        /* Every referenced rule must exist; report the missing rule by name, as upstream does. */
        for (const auto& rule : rules_) {
            if (rule.empty()) throw std::runtime_error("undefined rule");
            for (const auto& e : rule) {
                if (e.type != GRE_RULE_REF) continue;
                if (e.value < rules_.size() && !rules_[e.value].empty()) continue;
                for (const auto& kv : symbol_ids_)
                    if (kv.second == e.value)
                        throw std::runtime_error("undefined rule identifier '" + kv.first + "'");
                throw std::runtime_error("undefined rule " + std::to_string(e.value));
            }
        }
    } catch (const std::exception& ex) {
        /* The parser throws internally, as upstream's does; a failure leaves as a status and
         * message. */
        if (err) *err = ex.what();
        symbol_ids_.clear();
        rules_.clear();
        return RAD_E_FORMAT;
    }
    return RAD_OK;
}

/* ================================================================== stack machinery */

namespace gbnf {

/* Each bound is an O(1) check on the existing path; a grammar that reaches one throws GbnfLimit
 * ("what a grammar may cost", gbnf_internal.h). */
void advance_stack(const GbnfRuleSet& rules, const GbnfStack& stack, GbnfStacks& out,
                   SetBuild& build) {
    auto too_wide = [] {
        return GbnfLimit("the grammar's rule references expand past " +
                         std::to_string(kMaxClosureWork) + " stack elements at one position");
    };
    std::vector<GbnfStack> todo;
    todo.push_back(stack);
    size_t pushed = stack.size() + 1;
    build.work.add(stack.size() + kStackCost);

    while (!todo.empty()) {
        GbnfStack curr = std::move(todo.back());
        todo.pop_back();
        if (!build.seen.insert(curr).second) continue;
        build.seen_elems += curr.size() + 1;
        if (build.seen_elems > kMaxClosureWork) throw too_wide();

        if (curr.empty()) {
            build.insert(out, std::move(curr));
            continue;
        }

        const GbnfElement* pos = curr.back();
        switch (pos->type) {
            case GRE_RULE_REF: {
                const size_t rule_id = (size_t)pos->value;
                const GbnfElement* subpos = rules.rule(rule_id);
                for (;;) {
                    pushed += curr.size() + 1;
                    if (pushed > kMaxClosureWork) throw too_wide();
                    build.work.add(curr.size() + kStackCost);
                    GbnfStack next(curr.begin(), curr.end() - 1);
                    if (!is_end_of_sequence(pos + 1)) next.push_back(pos + 1);
                    if (!is_end_of_sequence(subpos))  next.push_back(subpos);
                    todo.push_back(std::move(next));
                    while (!is_end_of_sequence(subpos)) subpos++;
                    if (subpos->type == GRE_ALT) subpos++;
                    else break;
                }
                break;
            }
            case GRE_CHAR: case GRE_CHAR_NOT: case GRE_CHAR_ANY:
            case GRE_TOKEN: case GRE_TOKEN_NOT:
                build.insert(out, std::move(curr));
                break;
            default:
                /* END, ALT, CHAR_ALT and CHAR_RNG_UPPER are never a stack top; reaching one is a
                 * broken invariant, so abort. */
                fatal("gbnf: stack left on element type %d, which cannot be a stack top",
                      (int)pos->type);
        }
    }
}

}  /* namespace gbnf */

/* Left recursion makes advance_stack grow a stack forever, so it is detected up front. Returns
 * the index of a rule on such a cycle, or -1.
 *
 * A reference is in a rule's left corner if everything before it in its alternative is nullable.
 * Expanding it also pushes what follows it, so it grows the stack exactly when it is not in tail
 * position. A cycle of left-corner references therefore diverges iff one of its references is not
 * in tail position; a cycle of tail references only revisits stacks the closure's `seen` set
 * already stops (`S ::= ("a"?)*` runs).
 *
 * Nullability is a fixed point (`e ::= f` is nullable because `f ::= "b" |` is; checking only for
 * an empty alternative misses `root ::= e root "c" | "a"`). It uses a worklist and the cycle search
 * an iterative SCC pass, so both are linear and non-recursive (a 100,000-rule chain would
 * otherwise recurse 100,000 frames deep). */
static int64_t find_left_recursion(const GbnfRules& rules) {
    const size_t n = rules.size();

    /* 1. Which rules can match the empty string. An alternative with a terminal never can; one of
     *    only rule references can once all of them can, tracked by a pending count. */
    std::vector<char>     nullable(n, 0);
    std::vector<uint32_t> alt_owner, alt_pending, work;
    std::vector<std::vector<uint32_t>> waiting(n);     /* rule -> alternatives it holds up */
    for (size_t r = 0; r < n; ++r) {
        const GbnfRule& rule = rules[r];
        for (size_t i = 0; i < rule.size(); ) {
            bool     terminal = false;
            uint32_t refs     = 0;
            size_t   j        = i;
            for (; !is_end_of_sequence(&rule[j]); ++j) {
                if (rule[j].type == GRE_RULE_REF) ++refs;
                else                              terminal = true;
            }
            if (!terminal) {
                if (refs == 0) {
                    if (!nullable[r]) { nullable[r] = 1; work.push_back((uint32_t)r); }
                } else {
                    const uint32_t a = (uint32_t)alt_owner.size();
                    alt_owner.push_back((uint32_t)r);
                    alt_pending.push_back(refs);
                    for (size_t k = i; k < j; ++k) waiting[rule[k].value].push_back(a);
                }
            }
            i = j + 1;
            if (rule[j].type == GRE_END) break;
        }
    }
    while (!work.empty()) {
        const uint32_t s = work.back();
        work.pop_back();
        for (uint32_t a : waiting[s]) {
            if (--alt_pending[a] != 0) continue;
            const uint32_t r = alt_owner[a];
            if (!nullable[r]) { nullable[r] = 1; work.push_back(r); }
        }
    }
    waiting = {};

    /* 2. The left-corner graph: one edge per reference that can come first, marked `grows` when
     *    not in tail position. */
    struct Edge { uint32_t to; bool grows; };
    std::vector<size_t> edge_off(n + 1, 0);
    std::vector<Edge>   edges;
    for (size_t r = 0; r < n; ++r) {
        const GbnfRule& rule = rules[r];
        bool open = true;
        for (size_t i = 0; i < rule.size(); ++i) {
            const GbnfElement& e = rule[i];
            if (is_end_of_sequence(&e)) { open = true; continue; }
            if (!open) continue;
            if (e.type != GRE_RULE_REF) { open = false; continue; }
            edges.push_back({ e.value, !is_end_of_sequence(&rule[i + 1]) });
            if (!nullable[e.value]) open = false;
        }
        edge_off[r + 1] = edges.size();
    }

    /* 3. Strongly connected components (Tarjan's, explicit call stack). A growing edge within one
     *    component, self-loops included, is the cycle. */
    std::vector<int32_t>  idx(n, -1), low(n, 0), comp(n, -1);
    std::vector<char>     on_stack(n, 0);
    std::vector<uint32_t> scc;
    struct Frame { uint32_t v; size_t e; };
    std::vector<Frame> call;
    int32_t counter = 0, n_comp = 0;
    for (size_t root = 0; root < n; ++root) {
        if (idx[root] >= 0) continue;
        idx[root] = low[root] = counter++;
        scc.push_back((uint32_t)root);
        on_stack[root] = 1;
        call.push_back({ (uint32_t)root, edge_off[root] });
        while (!call.empty()) {
            const uint32_t v = call.back().v;
            if (call.back().e < edge_off[v + 1]) {
                const uint32_t w = edges[call.back().e++].to;
                if (idx[w] < 0) {
                    idx[w] = low[w] = counter++;
                    scc.push_back(w);
                    on_stack[w] = 1;
                    call.push_back({ w, edge_off[w] });
                } else if (on_stack[w]) {
                    low[v] = std::min(low[v], idx[w]);
                }
                continue;
            }
            call.pop_back();
            if (!call.empty()) low[call.back().v] = std::min(low[call.back().v], low[v]);
            if (low[v] == idx[v]) {
                uint32_t w;
                do {
                    w = scc.back();
                    scc.pop_back();
                    on_stack[w] = 0;
                    comp[w] = n_comp;
                } while (w != v);
                ++n_comp;
            }
        }
    }

    for (size_t r = 0; r < n; ++r)
        for (size_t k = edge_off[r]; k < edge_off[r + 1]; ++k)
            if (edges[k].grows && comp[edges[k].to] == comp[r]) return (int64_t)r;
    return -1;
}

/* ================================================================== the compiled program */

/* The compiled program is shared, not per request. Its rules, initial stack set, mask plan and
 * the mask of each reachable state are a pure function of (text, root, vocabulary). A
 * GbnfGrammar per request holds only the position in it. Sharing means:
 *   - repeated calls with the same grammar parse and plan it once;
 *   - tensor-parallel ranks share one plan and mask cache, so every rank past the first hits;
 *   - a state one request reached is never recomputed by a later one;
 *   - the plan is built on the admitting thread, never the scheduler thread.
 *
 * Stacks point into `rules`, so `rules` is immutable after publication and the program is held by
 * shared_ptr: a live grammar keeps it alive after the cache unpins it. Those pointers are also
 * what makes a state comparable across requests. */
struct GbnfState {
    GbnfStacks  stacks;      /* sorted, so the key does not depend on the order a walk produced */
    PartialUtf8 partial;
    bool        allow_eog = false;
    int64_t     words     = 0;

    bool operator==(const GbnfState& o) const {
        return allow_eog == o.allow_eog && words == o.words &&
               partial.value == o.partial.value && partial.n_remain == o.partial.n_remain &&
               stacks == o.stacks;
    }
};

/* A state as fill_mask holds it, uncopied: the stacks through pointers, in the key's sorted
 * order. It hashes and compares like the GbnfState it would become, so a probe copies no stacks;
 * a key is built only to store a mask. */
struct GbnfStateView {
    const std::vector<const GbnfStack*>* stacks;
    PartialUtf8                          partial;
    bool                                 allow_eog;
    int64_t                              words;
};

struct GbnfStateHash {
    using is_transparent = void;

    template <class Stacks, class Deref>
    static size_t hash(const Stacks& stacks, Deref deref, PartialUtf8 partial, bool allow_eog,
                       int64_t words) {
        size_t h = kFnv1a64Basis;
        auto mix = [&h](size_t v) { h ^= v; h *= kFnv1a64Prime; };
        for (const auto& x : stacks) {
            const GbnfStack& s = deref(x);
            mix(s.size());
            for (const GbnfElement* e : s) mix((size_t)e);
        }
        mix(partial.value);
        mix((size_t)(partial.n_remain + 1));
        mix(allow_eog ? 1u : 0u);
        mix((size_t)words);
        return h;
    }
    size_t operator()(const GbnfState& k) const {
        return hash(k.stacks, [](const GbnfStack& s) -> const GbnfStack& { return s; },
                    k.partial, k.allow_eog, k.words);
    }
    size_t operator()(const GbnfStateView& k) const {
        return hash(*k.stacks, [](const GbnfStack* s) -> const GbnfStack& { return *s; },
                    k.partial, k.allow_eog, k.words);
    }
};

struct GbnfStateEq {
    using is_transparent = void;

    bool operator()(const GbnfState& a, const GbnfState& b) const { return a == b; }
    bool operator()(const GbnfStateView& v, const GbnfState& k) const {
        if (k.allow_eog != v.allow_eog || k.words != v.words ||
            k.partial.value != v.partial.value || k.partial.n_remain != v.partial.n_remain ||
            k.stacks.size() != v.stacks->size())
            return false;
        for (size_t i = 0; i < k.stacks.size(); ++i)
            if (k.stacks[i] != *(*v.stacks)[i]) return false;
        return true;
    }
    bool operator()(const GbnfState& k, const GbnfStateView& v) const { return (*this)(v, k); }
};

/* The key a view becomes, for storing. */
static GbnfState state_of(const GbnfStateView& v) {
    GbnfState k;
    k.stacks.reserve(v.stacks->size());
    for (const GbnfStack* s : *v.stacks) k.stacks.push_back(*s);
    k.partial   = v.partial;
    k.allow_eog = v.allow_eog;
    k.words     = v.words;
    return k;
}

/* O(1) lookup key for states named by the mask plan's automaton (`At{gen, id}` with id >= 0):
 * uniquely identifies a sorted stack set with no empty stack (so allow_eog is false) and lets
 * fill_mask skip sorting, hashing and comparing every stack element on hits. */
struct DfaMaskKey {
    uint64_t gen         = 0;
    int32_t  state_id    = -1;
    uint32_t partial_val = 0;
    int32_t  partial_rem = 0;
    int64_t  words       = 0;

    bool operator==(const DfaMaskKey& o) const {
        return gen == o.gen && state_id == o.state_id &&
               partial_val == o.partial_val && partial_rem == o.partial_rem &&
               words == o.words;
    }
};

struct DfaMaskKeyHash {
    size_t operator()(const DfaMaskKey& k) const noexcept {
        uint64_t h = kFnv1a64Basis;
        auto mix = [&h](uint64_t v) { h ^= v; h *= kFnv1a64Prime; };
        mix(k.gen);
        mix((uint64_t)(uint32_t)k.state_id);
        mix(k.partial_val);
        mix((uint64_t)(uint32_t)(k.partial_rem + 1));
        mix((uint64_t)k.words);
        return (size_t)h;
    }
};

struct GbnfProgram {
    GbnfRuleSet        rules;
    GbnfStacks         start;                /* the root's alternates, advanced once */
    gbnf::MaskPlanPtr  plan;                 /* see gbnf_mask.cpp */
    GbnfProgramInfo    info;
    int32_t            vocab_n_tokens    = 0;
    uint64_t           vocab_fingerprint = 0;
    std::string        source_root;
    size_t             source_len   = 0;
    uint64_t           source_hash1 = 0;
    uint64_t           source_hash2 = 0;

    /* Masks computed rather than served from the memo below (the sampler's instrument), and total
     * byte footprint of the mask memo (so the LRU cache byte bound covers runtime mask growth).
     * Atomic because both are read outside `mu`. */
    mutable std::atomic<uint64_t>          computed{0};
    mutable std::atomic<size_t>            memo_bytes{0};
    std::shared_ptr<std::atomic<uint64_t>> memo_gen;

    /* The mask cache is shared by every rank's thread. Masks are a few KiB, copied out under the
     * lock and computed outside it; two threads racing on one state both compute the same mask,
     * which only wastes work. O(1) LRU via list splice, with a secondary index keyed by
     * DfaMaskKey for O(1) lookups when the automaton state id is known. */
    mutable std::mutex mu;
    using MaskLru = std::list<const GbnfState*>;
    struct Entry {
        std::vector<uint32_t>   mask;
        size_t                  bytes = 0;
        MaskLru::iterator       lru_it;
        std::vector<DfaMaskKey> dfa_keys;
    };
    using MaskMap = std::unordered_map<GbnfState, Entry, GbnfStateHash, GbnfStateEq>;
    using DfaMap  = std::unordered_map<DfaMaskKey, Entry*, DfaMaskKeyHash>;

    mutable MaskMap masks;
    mutable MaskLru lru;
    mutable DfaMap  dfa_masks;

    /* A tool-calling schema's working set is about a hundred states; 512 leaves room for one
     * several times larger, at a few MB of host memory for a large vocabulary. */
    static constexpr size_t kMaxMasks             = 512;
    static constexpr size_t kMaxDfaAliasesPerEntry = 4;

    static size_t state_bytes(const GbnfState& k) {
        size_t b = sizeof(GbnfState) + k.stacks.size() * sizeof(GbnfStack);
        for (const GbnfStack& s : k.stacks) b += s.size() * sizeof(const GbnfElement*);
        return b;
    }

    void bind_dfa_locked(Entry& e, const DfaMaskKey* dk) const {
        if (!dk || dk->state_id < 0 || e.dfa_keys.size() >= kMaxDfaAliasesPerEntry) return;
        for (const DfaMaskKey& have : e.dfa_keys)
            if (have == *dk) return;
        if (dfa_masks.find(*dk) != dfa_masks.end()) return;
        e.dfa_keys.reserve(e.dfa_keys.size() + 1);
        dfa_masks.emplace(*dk, &e);
        e.dfa_keys.push_back(*dk);
    }

    bool lookup_dfa(const DfaMaskKey& dk, uint32_t* dst, int64_t n_words) const {
        std::lock_guard<std::mutex> lk(mu);
        auto it = dfa_masks.find(dk);
        if (it == dfa_masks.end()) return false;
        Entry* e = it->second;
        lru.splice(lru.begin(), lru, e->lru_it);
        std::memcpy(dst, e->mask.data(), (size_t)n_words * sizeof(uint32_t));
        return true;
    }

    bool lookup(const GbnfStateView& k, uint32_t* dst, int64_t n_words,
                const DfaMaskKey* dk = nullptr) const {
        std::lock_guard<std::mutex> lk(mu);
        auto it = masks.find(k);
        if (it == masks.end()) return false;
        Entry& e = it->second;
        lru.splice(lru.begin(), lru, e.lru_it);
        std::memcpy(dst, e.mask.data(), (size_t)n_words * sizeof(uint32_t));
        if (dk) {
            try { bind_dfa_locked(e, dk); } catch (const std::bad_alloc&) {}
        }
        return true;
    }

    void store(GbnfState k, const uint32_t* src, int64_t n_words,
               const DfaMaskKey* dk = nullptr) const {
        std::vector<uint32_t> copy(src, src + n_words);  /* allocate before mutating cache */
        const size_t next_bytes = state_bytes(k) + copy.size() * sizeof(uint32_t);
        std::lock_guard<std::mutex> lk(mu);
        size_t cur = memo_bytes.load(std::memory_order_relaxed);
        auto it = masks.find(k);
        if (it != masks.end()) {
            Entry& e = it->second;
            const size_t prev_bytes = e.bytes;
            e.mask  = std::move(copy);
            e.bytes = next_bytes;
            lru.splice(lru.begin(), lru, e.lru_it);
            cur = (cur >= prev_bytes ? cur - prev_bytes : 0) + next_bytes;
            memo_bytes.store(cur, std::memory_order_relaxed);
            if (memo_gen) memo_gen->fetch_add(1, std::memory_order_release);
            try { bind_dfa_locked(e, dk); } catch (const std::bad_alloc&) {}
            return;
        }
        /* Pre-allocate LRU node before mutating maps for strong exception safety. */
        MaskLru node(1, nullptr);
        auto ins = masks.emplace(std::move(k), Entry{});
        Entry& e = ins.first->second;
        e.mask  = std::move(copy);
        e.bytes = next_bytes;
        *node.begin() = &ins.first->first;
        lru.splice(lru.begin(), node);
        e.lru_it = lru.begin();
        cur += next_bytes;
        while (lru.size() > kMaxMasks) {
            const GbnfState* vkey = lru.back();
            lru.pop_back();
            auto vit = masks.find(*vkey);
            if (vit == masks.end()) continue;
            for (const DfaMaskKey& old_dk : vit->second.dfa_keys) dfa_masks.erase(old_dk);
            const size_t vbytes = vit->second.bytes;
            cur = cur >= vbytes ? cur - vbytes : 0;
            masks.erase(vit);
        }
        memo_bytes.store(cur, std::memory_order_relaxed);
        if (memo_gen) memo_gen->fetch_add(1, std::memory_order_release);
        try { bind_dfa_locked(e, dk); } catch (const std::bad_alloc&) {}
    }
};

const GbnfRuleSet& gbnf::program_rules(const GbnfProgram& p) { return p.rules; }

GbnfProgramInfo gbnf_program_info(const GbnfProgram& p) { return p.info; }
uint64_t gbnf_program_vocab_fingerprint(const GbnfProgram& p) { return p.vocab_fingerprint; }

bool gbnf_program_matches(const GbnfProgram& p, const VocabView* vocab,
                          const std::string& root, const std::string& text) {
    if (!vocab) return false;
    if (p.vocab_n_tokens != vocab->n_tokens()) return false;
    const uint64_t fp = gbnf_vocab_fingerprint(vocab);
    if (p.vocab_fingerprint != fp) return false;
    const std::string& eff_root = effective_root(root);
    if (p.source_root != eff_root || p.source_len != text.size()) return false;
    uint64_t h1 = 0, h2 = 0;
    compute_program_hashes(fp, eff_root, text, &h1, &h2);
    return p.source_hash1 == h1 && p.source_hash2 == h2;
}

namespace {

size_t cache_entry_bytes(const ProgramKey& k, const GbnfProgram& p) {
    return k.root.size() + k.text.size() + p.info.bytes +
           p.memo_bytes.load(std::memory_order_relaxed);
}

/* Recompute `C.pinned_bytes` directly via node pointers (zero hash lookups or string compares)
 * so mask-memo growth after pinning is accounted for against `C.max_bytes`. Skipped in O(1) when
 * no program has updated its mask memo since the last refresh. Caller holds C.mu. */
void cache_refresh_bytes(VocabGbnf& C) {
    const uint64_t g = C.memo_gen->load(std::memory_order_acquire);
    if (g == C.last_memo_gen) return;
    size_t total = 0;
    for (const auto& node : C.lru) {
        VocabGbnf::Cached* e = node.second;
        if (!e || !e->pinned) continue;
        const size_t b = cache_entry_bytes(*node.first, *e->pinned);
        e->bytes = b;
        total += b;
    }
    C.pinned_bytes = total;
    C.last_memo_gen = g;
}

void sub_sat(size_t& acc, size_t n) { acc = acc >= n ? acc - n : 0; }

/* Pin `it` as most recently used in O(1) with strong exception safety. Caller holds C.mu. */
void cache_pin(VocabGbnf& C, VocabGbnf::ProgramMap::iterator it,
               const std::shared_ptr<const GbnfProgram>& p) {
    VocabGbnf::Cached& e = it->second;
    const size_t bytes = cache_entry_bytes(it->first, *p);
    if (e.in_lru) {
        sub_sat(C.pinned_bytes, e.bytes);
        e.bytes = bytes;
        C.pinned_bytes += bytes;
        C.lru.splice(C.lru.begin(), C.lru, e.lru_it);
        return;
    }
    /* Allocate the list node before mutating cache state so bad_alloc leaves state unchanged. */
    VocabGbnf::LruList node(1, std::make_pair(&it->first, &e));
    C.lru.splice(C.lru.begin(), node);
    e.lru_it = C.lru.begin();
    e.in_lru = true;
    e.pinned = p;
    e.bytes  = bytes;
    C.pinned_bytes += bytes;
}

/* Unpin least recently used programs past either cap in O(1) per victim, and reap expired weak
 * entries so unpinned grammar texts do not linger past expiry. Caller holds C.mu. */
void cache_trim(VocabGbnf& C) {
    if (!C.lru.empty()) cache_refresh_bytes(C);
    while (!C.lru.empty() &&
           (C.lru.size() > C.max_entries ||
            (C.pinned_bytes > C.max_bytes && (C.max_bytes == 0 || C.lru.size() > 1)))) {
        const auto victim = C.lru.back();
        C.lru.pop_back();
        VocabGbnf::Cached& e = *victim.second;
        e.in_lru = false;
        sub_sat(C.pinned_bytes, e.bytes);
        e.pinned.reset();
        ++C.evictions;
        if (e.alive.expired()) {
            auto vit = C.programs.find(*victim.first);
            if (vit != C.programs.end()) C.programs.erase(vit);
        }
    }
    if (C.programs.size() > C.lru.size()) {
        for (auto it = C.programs.begin(); it != C.programs.end();) {
            if (!it->second.in_lru && it->second.alive.expired()) it = C.programs.erase(it);
            else ++it;
        }
    }
}

/* The program for `key` if pinned or still alive, promoted to MRU in O(1). Caller holds C.mu. */
std::shared_ptr<const GbnfProgram> cache_find(VocabGbnf& C, const ProgramKey& key) {
    auto it = C.programs.find(key);
    if (it == C.programs.end()) return nullptr;
    VocabGbnf::Cached& e = it->second;
    std::shared_ptr<const GbnfProgram> p = e.pinned ? e.pinned : e.alive.lock();
    if (!p) {
        if (e.in_lru) {
            C.lru.erase(e.lru_it);
            sub_sat(C.pinned_bytes, e.bytes);
            e.in_lru = false;
        }
        C.programs.erase(it);
        return nullptr;
    }
    if (C.max_entries > 0 && C.max_bytes > 0) {
        const bool was_pinned = e.in_lru;
        cache_pin(C, it, p);
        cache_refresh_bytes(C);
        if (!was_pinned || C.pinned_bytes > C.max_bytes) cache_trim(C);
    }
    return p;
}

}  /* namespace */

GbnfCacheStats gbnf_cache_stats(const VocabView* vocab) {
    GbnfCacheStats st;
    if (!vocab) return st;
    VocabGbnf& C = gbnf_cache_for(vocab);
    std::lock_guard<std::mutex> lk(C.mu);
    if (!C.lru.empty()) cache_refresh_bytes(C);
    st.hits           = C.hits;
    st.misses         = C.misses;
    st.evictions      = C.evictions;
    st.pinned_entries = C.lru.size();
    st.pinned_bytes   = C.pinned_bytes;
    st.max_entries    = C.max_entries;
    st.max_bytes      = C.max_bytes;
    return st;
}

void gbnf_cache_configure(const VocabView* vocab, size_t max_entries, size_t max_bytes) {
    if (!vocab) return;
    VocabGbnf& C = gbnf_cache_for(vocab);
    std::lock_guard<std::mutex> lk(C.mu);
    C.max_entries = max_entries;
    C.max_bytes   = max_bytes;
    cache_trim(C);
}

void gbnf_limits_configure(const VocabView* vocab, size_t max_plan_bytes) {
    if (!vocab) return;
    VocabGbnf& C = gbnf_cache_for(vocab);
    std::lock_guard<std::mutex> lk(C.mu);
    C.plan_limits = gbnf::PlanLimits::for_bytes(max_plan_bytes);
    C.max_bytes   = std::max(gbnf::kMaxPinnedBytes, 4 * max_plan_bytes);
    cache_trim(C);
}

void gbnf_cache_clear(const VocabView* vocab) {
    if (!vocab) return;
    VocabGbnf& C = gbnf_cache_for(vocab);
    std::lock_guard<std::mutex> lk(C.mu);
    C.lru.clear();
    C.pinned_bytes = 0;
    C.last_memo_gen = C.memo_gen->load(std::memory_order_acquire);
    C.hits = 0;
    C.misses = 0;
    C.evictions = 0;
    for (auto it = C.programs.begin(); it != C.programs.end();) {
        it->second.in_lru = false;
        it->second.pinned.reset();
        if (it->second.alive.expired()) it = C.programs.erase(it);
        else ++it;
    }
}

static int program_for_impl(const std::string& text, const std::string& root,
                            const VocabView* vocab, std::shared_ptr<const GbnfProgram>* out,
                            std::string* err) {
    /* Keyed on (vocab_fingerprint, eff_root, text) inside the vocabulary's own bounded LRU cache.
     * Compute the key outside `C.mu` so large grammar texts do not contend on the cache lock. */
    const std::string& eff_root = effective_root(root);
    VocabGbnf& C = gbnf_cache_for(vocab);
    uint64_t fp = C.vocab_fp.load(std::memory_order_acquire);
    if (fp == 0) {
        std::lock_guard<std::mutex> lk(C.mu);
        fp = vocab_fp_locked(C, vocab);
    }
    ProgramKey key = ProgramKey::make(fp, eff_root, text);
    {
        std::lock_guard<std::mutex> lk(C.mu);
        if (auto hit = cache_find(C, key)) {
            ++C.hits;
            *out = std::move(hit);
            return RAD_OK;
        }
        ++C.misses;
    }

    /* Compiled outside the lock so callers do not serialise behind a plan build. If two race on
     * the same grammar, the loser's copy is dropped on insert. */
    const auto t0 = std::chrono::steady_clock::now();
    GbnfParser parser(vocab);
    std::string perr;
    const int st = parser.parse(text.c_str(), &perr);
    if (st < 0) {
        if (err) *err = "grammar parse failed: " + perr;
        return st;
    }
    if (parser.rules().empty()) {
        if (err) *err = "grammar is empty";
        return RAD_E_FORMAT;
    }

    auto sym = parser.symbol_ids().find(eff_root);
    if (sym == parser.symbol_ids().end()) {
        if (err) *err = "grammar does not contain a '" + eff_root + "' symbol";
        return RAD_E_NOTFOUND;
    }

    std::vector<std::string> names(parser.rules().size());
    for (const auto& kv : parser.symbol_ids())
        if (kv.second < names.size()) names[kv.second] = kv.first;

    const int64_t lr = find_left_recursion(parser.rules());
    if (lr >= 0) {
        if (err) {
            const std::string name = names[(size_t)lr].empty()
                                         ? "#" + std::to_string(lr)
                                         : "'" + names[(size_t)lr] + "'";
            *err = "left recursion through rule " + name + "; this state machine is a pushdown "
                   "automaton and cannot run one";
        }
        return RAD_E_UNSUPPORTED;
    }

    /* `rules` is final from here: stacks point into it, so a later reallocation would dangle
     * them. */
    auto p = std::make_shared<GbnfProgram>();
    p->memo_gen          = C.memo_gen;
    p->vocab_n_tokens    = vocab->n_tokens();
    p->vocab_fingerprint = fp;
    p->source_root       = eff_root;
    p->source_len        = text.size();
    p->source_hash1      = key.hash;
    p->source_hash2      = key.hash2;
    for (const GbnfRule& r : parser.rules()) {
        p->rules.start.push_back((uint32_t)p->rules.elems.size());
        p->rules.elems.insert(p->rules.elems.end(), r.begin(), r.end());
    }

    const GbnfElement* pos = p->rules.rule(sym->second);
    OpWork    start_work;
    SetBuild start_set(start_work);
    for (;;) {
        GbnfStack stack;
        if (!is_end_of_sequence(pos)) stack.push_back(pos);
        advance_stack(p->rules, stack, p->start, start_set);
        while (!is_end_of_sequence(pos)) pos++;
        if (pos->type == GRE_ALT) pos++;
        else break;
    }

    gbnf::PlanStats ps;
    gbnf::PlanLimits limits;
    {
        std::lock_guard<std::mutex> lk(C.mu);
        limits = C.plan_limits;
    }
    const int bs = gbnf::plan_build(p->rules, sym->second, vocab_index_for(vocab), &names,
                                    limits, &p->plan, &ps, err);
    if (bs < 0) return bs;

    GbnfProgramInfo& info = p->info;
    info.rules         = p->rules.n_rules();
    info.elements      = p->rules.elems.size();
    info.plan_ms       = ps.ms;
    info.plan_work     = ps.work;
    info.keys          = ps.keys;
    info.dense_masks   = ps.dense;
    info.max_key_depth = ps.max_depth;
    info.rem_nodes     = ps.rem_nodes;
    info.max_rem_nodes = ps.max_rem;
    info.bytes         = ps.bytes + p->rules.elems.size() * sizeof(GbnfElement);
    info.compile_ms    = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0).count();
    RAD_INFO("gbnf: compiled a grammar of %zu rules in %.1f ms: %zu mask keys (%zu dense, %zu "
             "deep at most), %zu remainder nodes, %.1f MiB", info.rules, info.compile_ms,
             info.keys, info.dense_masks, info.max_key_depth, info.rem_nodes,
             (double)info.bytes / (1024.0 * 1024.0));

    std::lock_guard<std::mutex> lk(C.mu);
    if (auto hit = cache_find(C, key)) {       /* another thread won the race; use its copy */
        *out = std::move(hit);
        return RAD_OK;
    }
    auto ins = C.programs.emplace(std::move(key), VocabGbnf::Cached{});
    ins.first->second.alive = p;
    if (C.max_entries > 0 && C.max_bytes > 0) cache_pin(C, ins.first, p);
    cache_trim(C);
    *out = std::move(p);
    return RAD_OK;
}

/* No exception escapes compiling. The stack machinery throws GbnfLimit and any step can throw
 * bad_alloc; this runs on the admitting thread, where an escaping exception would terminate the
 * server. */
static int program_for(const std::string& text, const std::string& root, const VocabView* vocab,
                       std::shared_ptr<const GbnfProgram>* out, std::string* err) {
    try {
        return program_for_impl(text, root, vocab, out, err);
    } catch (const GbnfLimit& e) {
        if (err) *err = std::string("the grammar cannot be run within its bounds: ") + e.what();
        return RAD_E_UNSUPPORTED;
    } catch (const std::bad_alloc&) {
        if (err) *err = "out of memory compiling the grammar";
        return RAD_E_NOMEM;
    } catch (const std::exception& e) {
        if (err) *err = std::string("the grammar could not be compiled: ") + e.what();
        return RAD_E_FORMAT;
    }
}

int gbnf_compile(const std::string& text, const std::string& root, const VocabView* vocab,
                 std::shared_ptr<const GbnfProgram>* out, std::string* err) {
    if (!vocab || !out) return RAD_E_INVAL;
    return program_for(text, root, vocab, out, err);
}

/* ================================================================== the grammar */

int GbnfGrammar::create_from_program(const std::shared_ptr<const GbnfProgram>& prog,
                                     const VocabView* vocab, bool lazy,
                                     const std::vector<std::string>& trigger_words,
                                     const std::vector<int32_t>& trigger_tokens,
                                     std::unique_ptr<GbnfGrammar>* out, std::string* err) {
    if (!out || !prog || !vocab) return RAD_E_INVAL;
    try {
        if (lazy && trigger_words.empty() && trigger_tokens.empty()) {
            if (err) *err = kLazyNoTrigger;
            return RAD_E_INVAL;
        }
        if (prog->vocab_n_tokens != vocab->n_tokens() ||
            prog->vocab_fingerprint != gbnf_vocab_fingerprint(vocab)) {
            if (err) *err = "compiled grammar program does not match the active vocabulary";
            return RAD_E_STATE;
        }

        auto g = std::unique_ptr<GbnfGrammar>(new GbnfGrammar());
        g->vocab_  = vocab;
        g->prog_   = prog;
        g->stacks_ = prog->start;

        g->awaiting_trigger_ = lazy;
        g->trigger_tokens_   = trigger_tokens;
        if (!trigger_words.empty()) {
            auto sc = std::make_shared<WordScanner>();
            const int bs = sc->build(trigger_words, err);
            if (bs < 0) return bs;
            g->scanner_ = std::move(sc);
        }

        *out = std::move(g);
    } catch (const std::bad_alloc&) {
        if (err) *err = "out of memory creating the grammar";
        return RAD_E_NOMEM;
    }
    return RAD_OK;
}

int GbnfGrammar::create(const std::string& text, const std::string& root, const VocabView* vocab,
                        bool lazy,
                        const std::vector<std::string>& trigger_words,
                        const std::vector<int32_t>& trigger_tokens,
                        std::unique_ptr<GbnfGrammar>* out, std::string* err) {
    if (!out || !vocab) return RAD_E_INVAL;
    /* A lazy grammar constrains nothing until a trigger fires, so without one it never would. */
    if (lazy && trigger_words.empty() && trigger_tokens.empty()) {
        if (err) *err = kLazyNoTrigger;
        return RAD_E_INVAL;
    }

    /* The compiled program is shared, so a repeated grammar is a cache lookup. Only the position
     * in the program and the triggers are per request. */
    std::shared_ptr<const GbnfProgram> prog;
    const int st = program_for(text, root, vocab, &prog, err);
    if (st < 0) return st;

    return create_from_program(prog, vocab, lazy, trigger_words, trigger_tokens, out, err);
}

uint64_t GbnfGrammar::masks_walked() const {
    return prog_ ? prog_->computed.load(std::memory_order_relaxed) : 0;
}

bool GbnfGrammar::complete() const {
    if (partial_utf8_.n_remain > 0) return false;
    for (const auto& s : stacks_) if (s.empty()) return true;
    return false;
}

static void accept_chr(const GbnfRuleSet& rules, const GbnfStack& stack, uint32_t chr,
                       GbnfStacks& out, SetBuild& build) {
    if (stack.empty()) return;
    const GbnfElement* pos = stack.back();
    if (pos->type == GRE_TOKEN || pos->type == GRE_TOKEN_NOT) return;

    auto m = match_char(pos, chr);
    build.work.add((size_t)(m.second - pos));
    if (!m.first) return;

    GbnfStack next(stack.begin(), stack.end() - 1);
    if (!is_end_of_sequence(m.second)) next.push_back(m.second);
    advance_stack(rules, next, out, build);
}

/* A grammar that outgrows its bounds while accepting cannot continue, since its next state was
 * never built. It is left with no live stack, so the next mask fails the request; the status says
 * which bound was hit. A speculative walk rewinds over it like any other refusal. */
int GbnfGrammar::accept_token_piece(int32_t token, const std::string& piece) {
    try {
        return accept_token_piece_impl(token, piece);
    } catch (const GbnfLimit& e) {
        RAD_WARN("gbnf: token %d cannot be accepted: %s; the request cannot be continued",
                 token, e.what());
        stacks_.clear();
        at_ = At{};
        return RAD_E_FULL;
    } catch (const std::bad_alloc&) {
        RAD_ERR("gbnf: out of memory accepting token %d; the request cannot be continued", token);
        stacks_.clear();
        at_ = At{};
        return RAD_E_NOMEM;
    }
}

int GbnfGrammar::accept_token_piece_impl(int32_t token, const std::string& piece) {
    const PartialUtf8 partial = decode_utf8(piece, partial_utf8_, &cps_);
    const size_t      n_cps   = cps_.size() - 1;     /* the terminating 0 is not a code point */

    OpWork     work;
    GbnfStacks new_stacks;
    SetBuild   new_set(work);

    /* Code-point stacks advance together, one code point at a time, as in accept_str. Advancing
     * each through the whole piece alone gives the same set, but stacks converging on one
     * continuation (e.g. the alternatives of a wide rule) would each re-expand it, quadratic in
     * the width.
     *
     * They step through the mask plan's automaton (plan_step), which memoises each state's
     * successors per code-point interval, so a seen state costs a lookup per code point instead
     * of rebuilding closures. The result equals what accept_chr builds; its sorted order is
     * incidental (the mask cache sorts its own key).
     *
     * The new set overwrites the previous token's (`spare_`) and the two are swapped, so a
     * steady-state set allocates nothing; when the state is unchanged the set is not touched. */
    current_.clear();
    for (const auto& stack : stacks_) {
        if (stack.empty()) continue;
        const GbnfElement* pos = stack.back();

        if (pos->type == GRE_TOKEN || pos->type == GRE_TOKEN_NOT) {
            if (!match_token(pos, token)) continue;
            GbnfStack next(stack.begin(), stack.end() - 1);
            if (!is_end_of_sequence(pos + 1)) next.push_back(pos + 1);
            advance_stack(prog_->rules, next, new_stacks, new_set);
        } else {
            current_.push_back(&stack);
        }
    }
    GbnfStacks& out = spare_;
    if (partial.n_remain < 0) {
        out.clear();
        at_ = At{};
    } else if (n_cps > 0 && !current_.empty()) {
        /* `at_` names a state only when every stack steps over code points, so when it is known no
         * stack matched a token terminal above and the set is the stepped stacks alone. */
        gbnf::PlanState at{ at_.gen, at_.id };
        const bool same = gbnf::plan_step(*prog_->plan, current_, &at, cps_.data(), n_cps, &out,
                                          work);
        at_ = At{ at.gen, at.id };
        if (same) {
            partial_utf8_ = partial;
            return RAD_OK;
        }
    } else {
        out.resize(current_.size());
        for (size_t i = 0; i < current_.size(); ++i) out[i].assign(current_[i]->begin(),
                                                                   current_[i]->end());
        at_ = At{};
    }
    /* Stacks from token terminals go first, then the rest, de-duplicated against them. With no
     * token match, `out` is already duplicate-free (an automaton state, or a subset of the
     * previous set). */
    if (!new_stacks.empty()) {
        for (auto& s : out) new_set.insert(new_stacks, std::move(s));
        out.swap(new_stacks);
        at_ = At{};
    }
    stacks_.swap(out);
    partial_utf8_ = partial;

    if (stacks_.empty()) {
        /* Debug level: the speculative walk (Sampler::build_step) reaches this routinely when a
         * drafter proposes a forbidden token, and handles it by setting `dead`. An emitted token
         * that is forbidden is a defect, but only Engine::step can tell, so it reports this
         * status on the post-verification accept; the status must not be dropped. */
        RAD_DEBUG("gbnf: token %d (\"%s\") left no live stack", token, piece.c_str());
        return RAD_E_STATE;
    }
    return RAD_OK;
}

int GbnfGrammar::accept_token(int32_t token) {
    if (!vocab_) return RAD_E_STATE;
    const std::string& piece = vocab_->token_piece(token);

    if (awaiting_trigger_) {
        if (std::find(trigger_tokens_.begin(), trigger_tokens_.end(), token)
            != trigger_tokens_.end()) {
            awaiting_trigger_ = false;
            recent_.clear();
            return accept_token_piece(token, piece);
        }
        if (!scanner_) return RAD_OK;

        try {
            recent_.push_back(Recent{ token, scan_.off });
            const uint64_t start = scanner_->feed(scan_, piece.data(), piece.size());
            if (start == WordScanner::npos) {
                /* Keep only tokens a later word could begin in: one ending at or before
                 * (fed - longest + 1) cannot hold the first byte of a word still to come. */
                const uint64_t reach = scanner_->max_len() - 1;
                const uint64_t keep  = scan_.off > reach ? scan_.off - reach : 0;
                while (!recent_.empty()) {
                    const uint64_t end = recent_.size() > 1 ? recent_[1].start : scan_.off;
                    if (end > keep) break;
                    recent_.pop_front();
                }
                return RAD_OK;
            }

            /* Replay from the word's first byte, splitting the token it begins in; the bytes before
             * it are free-form output outside the grammar. */
            awaiting_trigger_ = false;
            std::deque<Recent> replay;
            replay.swap(recent_);
            for (size_t i = 0; i < replay.size(); ++i) {
                const uint64_t ts = replay[i].start;
                const uint64_t te = i + 1 < replay.size() ? replay[i + 1].start : scan_.off;
                if (te <= start) continue;
                const std::string& pc = vocab_->token_piece(replay[i].token);
                if (ts >= start) {
                    RAD_TRY(accept_token_piece(replay[i].token, pc));
                } else {
                    RAD_TRY(accept_token_piece(replay[i].token, pc.substr((size_t)(start - ts))));
                }
            }
            return RAD_OK;
        } catch (const std::bad_alloc&) {
            RAD_ERR("gbnf: out of memory handling trigger for token %d", token);
            awaiting_trigger_ = false;
            stacks_.clear();
            at_ = At{};
            return RAD_E_NOMEM;
        }
    }

    if (vocab_->is_eog(token)) {
        if (complete()) return RAD_OK;
        /* Debug level, as for "left no live stack" in accept_token_piece. The mask admits EOG
         * only once a stack has completed, so this is normally a drafter's proposal in the
         * speculative walk; an emitted one is a defect that Engine::step reports from this
         * status. */
        RAD_DEBUG("gbnf: end-of-generation token %d offered while no stack had completed", token);
        return RAD_E_STATE;
    }

    return accept_token_piece(token, piece);
}

int GbnfGrammar::accept_str(const std::string& piece) {
    try {
        const auto decoded = decode_utf8(piece, partial_utf8_);
        if (decoded.second.n_remain < 0) {
            stacks_.clear();
            at_ = At{};
            return RAD_E_STATE;
        }
        const auto& cps = decoded.first;
        at_ = At{};

        OpWork work;
        for (auto it = cps.begin(), end = cps.end() - 1; it != end; ++it) {
            GbnfStacks next;
            SetBuild  next_set(work);
            for (const auto& s : stacks_) accept_chr(prog_->rules, s, *it, next, next_set);
            stacks_ = std::move(next);
            if (stacks_.empty()) {
                RAD_ERR("gbnf: the string \"%s\" is not admitted by the grammar", piece.c_str());
                return RAD_E_STATE;
            }
        }
        partial_utf8_ = decoded.second;
        return RAD_OK;
    } catch (const GbnfLimit& e) {
        RAD_ERR("gbnf: the string \"%s\" cannot be accepted: %s", piece.c_str(), e.what());
        stacks_.clear();
        at_ = At{};
        return RAD_E_FULL;
    } catch (const std::bad_alloc&) {
        RAD_ERR("gbnf: out of memory accepting the string \"%s\"", piece.c_str());
        stacks_.clear();
        at_ = At{};
        return RAD_E_NOMEM;
    }
}

int GbnfGrammar::push_state() {
    try {
        saved_.push_back(Snapshot{ stacks_, partial_utf8_, awaiting_trigger_, scan_, recent_, at_ });
        return RAD_OK;
    } catch (const std::bad_alloc&) {
        RAD_ERR("gbnf: out of memory snapshotting grammar state");
        return RAD_E_NOMEM;
    }
}

int GbnfGrammar::rollback() {
    if (saved_.empty()) {
        RAD_ERR("gbnf: rollback with nothing pushed");
        return RAD_E_STATE;
    }
    Snapshot& s = saved_.back();
    stacks_                   = std::move(s.stacks);
    partial_utf8_             = s.partial;
    awaiting_trigger_         = s.awaiting_trigger;
    scan_                     = s.scan;
    recent_                   = std::move(s.recent);
    at_                       = s.at;
    saved_.pop_back();
    return RAD_OK;
}

/* The mask for the current state, with no memo. */
int GbnfGrammar::mask_compute(uint32_t* bitmask, int64_t n_words) const {
    std::fill(bitmask, bitmask + n_words, 0u);

    /* A dead (empty) stack set admits nothing. accept_token_piece leaves one after a failure, so
     * a later mask request gets a status here, not a mask. */
    if (stacks_.empty()) {
        RAD_ERR("gbnf: the grammar has no live parse left; the request cannot be continued");
        return RAD_E_STATE;
    }

    /* On the scheduler thread, so a mask past the bounds in "what a grammar may cost" becomes a
     * status that fails the request, never an escaping exception. */
    try {
        return gbnf::plan_fill(*prog_->plan, stacks_, partial_utf8_, complete(), bitmask, n_words);
    } catch (const GbnfLimit& e) {
        RAD_ERR("gbnf: no mask for this position: %s; the request cannot be continued", e.what());
        return RAD_E_FULL;
    } catch (const std::bad_alloc&) {
        RAD_ERR("gbnf: out of memory building a mask; the request cannot be continued");
        return RAD_E_NOMEM;
    }
}

int GbnfGrammar::fill_mask(uint32_t* bitmask, int64_t n_words) const {
    if (!bitmask || !vocab_) return RAD_E_INVAL;
    const int64_t n_tok = vocab_->n_tokens();
    if (n_words < bitmask_words(n_tok)) return RAD_E_SHAPE;

    /* An untriggered lazy grammar admits every token. The sampler skips the mask op for it anyway;
     * all ones keeps the driver to one code path. */
    if (awaiting_trigger_) {
        std::fill(bitmask, bitmask + n_words, 0xFFFFFFFFu);
        return RAD_OK;
    }

    /* Fast path: when `at_` names a state in the mask plan's automaton, it uniquely identifies
     * the stack set and guarantees no empty stack (so allow_eog is false), skipping sorting,
     * hashing and comparing every stack element. */
    const bool has_dfa_key = at_.id >= 0 && at_.gen != 0;
    const DfaMaskKey dfa_key{ at_.gen, at_.id, partial_utf8_.value, partial_utf8_.n_remain,
                              n_words };
    if (has_dfa_key && prog_->lookup_dfa(dfa_key, bitmask, n_words)) return RAD_OK;

    /* The state cache, ahead of the plan. Keyed on everything fill_mask reads that can change
     * (stack set, carried partial, allow_eog) and compared exactly after hashing, since a hash
     * collision would return the wrong mask. Stacks are sorted so equal sets give equal keys. The
     * probe sorts pointers in thread-local storage and copies stacks only to store. */
    thread_local std::vector<const GbnfStack*> sorted;
    const bool allow_eog = has_dfa_key ? false : complete();
    const DfaMaskKey* dk_ptr = has_dfa_key ? &dfa_key : nullptr;
    try {
        sorted.clear();
        bool is_sorted = true;
        for (const GbnfStack& s : stacks_) {
            if (is_sorted && !sorted.empty() && s < *sorted.back()) is_sorted = false;
            sorted.push_back(&s);
        }
        if (!is_sorted) {
            std::sort(sorted.begin(), sorted.end(),
                      [](const GbnfStack* a, const GbnfStack* b) { return *a < *b; });
        }
    } catch (const std::bad_alloc&) {
        RAD_ERR("gbnf: out of memory preparing mask lookup; the request cannot be continued");
        return RAD_E_NOMEM;
    }
    const GbnfStateView key{ &sorted, partial_utf8_, allow_eog, n_words };
    if (prog_->lookup(key, bitmask, n_words, dk_ptr)) return RAD_OK;

    prog_->computed.fetch_add(1, std::memory_order_relaxed);
    const int st = mask_compute(bitmask, n_words);
    if (st < 0) return st;

    /* A failed state returned above and is not cached. If caching fails on OOM, bitmask is
     * already filled and valid, so return RAD_OK without failing the request. */
    try {
        prog_->store(state_of(key), bitmask, n_words, dk_ptr);
    } catch (const std::bad_alloc&) {}
    return RAD_OK;
}

}  /* namespace rad */
