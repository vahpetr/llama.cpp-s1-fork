// [TAG_RAD1_TEXT] DIAG 0618. Adapted from Radiance 9de96b5f,
// core/text/tokenizer.cpp and core/text/tokenizer_util.h.
// Copyright 2026 Deadcode and the radiance contributors, Apache-2.0.
// Byte mapping and BPE also credit the ggml authors. See README.md.
// [TAG_RAD1_VOCAB] Reuse the donor special matcher and per-call word cache.
// The caller supplies already validated RAD1 v2 vocabulary records.
#include "tokenizer.h"
#include "../rad1-catalog.h"
#include "tokenizer_nfc.h"
#include "tokenizer_ucd.h"
#include "utf8.h"

#include <algorithm>
#include <cstring>
#include <iterator>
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
void check_chain(const rad1_vocab & v) {
    const auto & s = v.steps;
    const bool flash = !v.add_bos && v.bos == -1 && v.unk == -1 && !v.ignore_merges &&
                       s.size() == 4 && step(s[0], 1) && step(s[1], 33, qwen_split, 1);
    const bool qwen4 = !v.add_bos && v.bos == -1 && v.unk == -1 && v.ignore_merges &&
                       s.size() == 3 && step(s[0], 33, qwen_split, 1);
    const bool muse = v.add_bos && v.bos >= 0 && v.unk == -1 && v.ignore_merges &&
                      s.size() == 3 && step(s[0], 33, muse_split, 1);
    const bool deepseek_or_hy = !v.add_bos && v.bos >= 0 && v.unk == -1 && !v.ignore_merges &&
            s.size() == 5 && step(s[0], 33, digits_split, 1) && step(s[1], 33, cjk_split, 1) &&
            step(s[2], 33, deepseek_split, 1);
    const bool nano = v.add_bos && v.bos >= 0 && v.unk >= 0 && v.ignore_merges &&
                      s.size() == 3 && step(s[0], 41, tekken_split);
    require((flash || nano || qwen4 || muse || deepseek_or_hy) && !v.add_eos && v.sep == -1 &&
            step(s[s.size()-2], 32) && step(s.back(), 64), "unsupported RAD1 tokenizer chain");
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

    // User-defined additions may carry literal Unicode outside ByteLevel.
    // Such tokens decode literally but cannot be a byte-level merge target.
    bool convert(const std::string & token, std::string & piece) const {
        bool strict = true;
        const auto * src = reinterpret_cast<const uint8_t *>(token.data());
        for (size_t i = 0; i < token.size();) {
            uint32_t n;
            const auto c = decode_canon(src+i, token.size()-i, &n);
            if (c < inverse.size() && inverse[c] >= 0) {
                piece += char(inverse[c]);
            } else {
                strict = false;
                piece.append(token, i, n);
            }
            i += n;
        }
        return strict;
    }
};

} // namespace

struct SpecialFrag { int32_t id; uint32_t off, len; };

/* The text is cut at every special token before any other step sees it. Occurrences are claimed
 * by priority, not position: longest token first (then lowest id), and a token claims only
 * occurrences that overlap neither a higher-priority claim nor one of its own claims to the
 * left. This equals splitting once per token, longest first, so "<|im_start|>" is never cut by a
 * shorter token that is its prefix. Occurrences are found in one pass with a trie of all special
 * tokens, started only at bytes some token begins with. */
struct tokenizer::matcher {
public:
    void build(const std::vector<int32_t>& special, const std::vector<std::string>& tokens,
               const std::vector<uint8_t>& types) {
        toks_.clear();
        nodes_.clear();
        labels_.clear();
        next_.clear();
        ends_.clear();
        fail_.clear();
        out_next_.clear();
        std::fill(std::begin(root_next_), std::end(root_next_), -1);
        std::fill(std::begin(first_), std::end(first_), false);
        only_first_ = -1;

        struct BuildNode {
            std::vector<std::pair<uint8_t, uint32_t>> kids;
            std::vector<uint32_t> ends;
        };
        std::vector<BuildNode> bn(1);
        for (int32_t id : special) {
            const std::string& t = tokens[(size_t)id];
            if (t.empty()) continue;
            const uint32_t prio = (uint32_t)toks_.size();
            toks_.push_back({ id, (uint32_t)t.size(),
                              types[(size_t)id] == control || types[(size_t)id] == unknown });
            uint32_t n = 0;
            for (unsigned char c : t) {
                uint32_t nxt = UINT32_MAX;
                for (const auto& k : bn[n].kids) if (k.first == c) { nxt = k.second; break; }
                if (nxt == UINT32_MAX) {
                    nxt = (uint32_t)bn.size();
                    bn[n].kids.push_back({ c, nxt });
                    bn.push_back(BuildNode{});
                }
                n = nxt;
            }
            bn[n].ends.push_back(prio);
            first_[(unsigned char)t[0]] = true;
        }
        int n_first = 0;
        for (int c = 0; c < 256; ++c) if (first_[c]) { ++n_first; only_first_ = c; }
        if (n_first != 1) only_first_ = -1;

        nodes_.resize(bn.size());
        size_t total_edges = 0, total_ends = 0;
        for (const BuildNode& n : bn) {
            total_edges += n.kids.size();
            total_ends += n.ends.size();
        }
        labels_.reserve(total_edges);
        next_.reserve(total_edges);
        ends_.reserve(total_ends);
        for (size_t u = 0; u < bn.size(); ++u) {
            auto& kids = bn[u].kids;
            std::sort(kids.begin(), kids.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            nodes_[u].edge_off = (uint32_t)labels_.size();
            nodes_[u].edge_n   = (uint16_t)kids.size();
            nodes_[u].end_off  = (uint32_t)ends_.size();
            nodes_[u].end_n    = (uint16_t)bn[u].ends.size();
            for (const auto& kv : kids) {
                labels_.push_back(kv.first);
                next_.push_back(kv.second);
                if (u == 0) root_next_[kv.first] = (int32_t)kv.second;
            }
            for (uint32_t p : bn[u].ends) ends_.push_back(p);
        }

        fail_.assign(nodes_.size(), 0);
        out_next_.assign(nodes_.size(), 0);
        std::vector<uint32_t> q;
        q.reserve(nodes_.size());
        for (int c = 0; c < 256; ++c)
            if (root_next_[c] > 0) q.push_back((uint32_t)root_next_[c]);
        for (size_t qi = 0; qi < q.size(); ++qi) {
            const uint32_t u = q[qi];
            const Node& nd = nodes_[u];
            for (uint32_t k = 0; k < nd.edge_n; ++k) {
                const uint8_t c = labels_[nd.edge_off + k];
                const uint32_t v = next_[nd.edge_off + k];
                uint32_t f = fail_[u];
                int32_t fv = (f == 0) ? root_next_[c] : step(f, c);
                while (fv < 0 && f != 0) {
                    f = fail_[f];
                    fv = (f == 0) ? root_next_[c] : step(f, c);
                }
                fail_[v] = fv > 0 ? (uint32_t)fv : 0;
                out_next_[v] = nodes_[fail_[v]].end_n ? fail_[v] : out_next_[fail_[v]];
                q.push_back(v);
            }
        }
    }

    void split(std::string_view text, bool parse_special, std::vector<SpecialFrag>& out) const {
        out.clear();
        const uint8_t* s = (const uint8_t*)text.data();
        const size_t n = text.size();
        if (toks_.empty() || n == 0) {
            out.push_back({ -1, 0, (uint32_t)n });
            return;
        }
        struct Occ { uint32_t prio, at; };
        std::vector<Occ> occ;
        uint32_t cur = 0;
        for (size_t i = 0; i < n; ) {
            if (cur == 0) {
                if (only_first_ >= 0) {
                    const uint8_t* p = (const uint8_t*)std::memchr(s + i, only_first_, n - i);
                    if (!p) break;
                    i = (size_t)(p - s);
                } else {
                    while (i < n && !first_[s[i]]) ++i;
                    if (i == n) break;
                }
                cur = (uint32_t)root_next_[s[i]];
            } else {
                int32_t nxt = step(cur, s[i]);
                while (nxt < 0 && cur != 0) {
                    cur = fail_[cur];
                    nxt = (cur == 0) ? root_next_[s[i]] : step(cur, s[i]);
                }
                cur = nxt > 0 ? (uint32_t)nxt : 0;
            }
            for (uint32_t u = nodes_[cur].end_n ? cur : out_next_[cur]; u != 0; u = out_next_[u]) {
                const Node& nd = nodes_[u];
                for (uint32_t k = 0; k < nd.end_n; ++k) {
                    const uint32_t prio = ends_[nd.end_off + k];
                    const Tok& tk = toks_[prio];
                    if (!parse_special && tk.control) continue;
                    const size_t start = i + 1 - tk.len;
                    if (occ.size() >= (1u << 24)) {
                        throw std::length_error("excessive RAD1 special token matches");
                    }
                    occ.push_back({ prio, (uint32_t)start });
                }
            }
            ++i;
        }
        if (occ.empty()) {
            out.push_back({ -1, 0, (uint32_t)n });
            return;
        }
        bool disjoint = true;
        uint32_t prev_end = 0;
        for (const Occ& o : occ) {
            if (o.at < prev_end) { disjoint = false; break; }
            prev_end = o.at + toks_[o.prio].len;
        }
        if (disjoint) {
            uint32_t pos = 0;
            for (const Occ& o : occ) {
                const Tok& tk = toks_[o.prio];
                if (o.at > pos) out.push_back({ -1, pos, o.at - pos });
                out.push_back({ tk.id, o.at, tk.len });
                pos = o.at + tk.len;
            }
            if (pos < n) out.push_back({ -1, pos, (uint32_t)n - pos });
            return;
        }
        std::sort(occ.begin(), occ.end(), [](const Occ& a, const Occ& b) {
            return a.prio != b.prio ? a.prio < b.prio : a.at < b.at;
        });
        uint32_t min_b = UINT32_MAX, max_e = 0;
        for (const Occ& o : occ) {
            if (o.at < min_b) min_b = o.at;
            const uint32_t oe = o.at + toks_[o.prio].len;
            if (oe > max_e) max_e = oe;
        }
        std::vector<uint64_t> used(((size_t)(max_e - min_b) + 63) / 64, 0);
        auto range_free = [&](uint32_t b, uint32_t e) -> bool {
            const size_t wi = (size_t)b >> 6, we = (size_t)(e - 1) >> 6;
            const uint64_t lo = ~0ull << (b & 63);
            const uint64_t hi = (e & 63) ? ((1ull << (e & 63)) - 1) : ~0ull;
            if (wi == we) return (used[wi] & (lo & hi)) == 0;
            if (used[wi] & lo) return false;
            for (size_t w = wi + 1; w < we; ++w) if (used[w]) return false;
            return (used[we] & hi) == 0;
        };
        auto range_mark = [&](uint32_t b, uint32_t e) {
            const size_t wi = (size_t)b >> 6, we = (size_t)(e - 1) >> 6;
            const uint64_t lo = ~0ull << (b & 63);
            const uint64_t hi = (e & 63) ? ((1ull << (e & 63)) - 1) : ~0ull;
            if (wi == we) { used[wi] |= (lo & hi); return; }
            used[wi] |= lo;
            for (size_t w = wi + 1; w < we; ++w) used[w] = ~0ull;
            used[we] |= hi;
        };
        struct Taken { uint32_t b, e; int32_t id; };
        std::vector<Taken> taken;
        taken.reserve(occ.size());
        for (const Occ& o : occ) {
            const uint32_t b = o.at - min_b, e = b + toks_[o.prio].len;
            if (!range_free(b, e)) continue;
            range_mark(b, e);
            taken.push_back({ o.at, o.at + toks_[o.prio].len, toks_[o.prio].id });
        }
        std::sort(taken.begin(), taken.end(),
                  [](const Taken& a, const Taken& b) { return a.b < b.b; });
        uint32_t pos = 0;
        for (const Taken& t : taken) {
            if (t.b > pos) out.push_back({ -1, pos, t.b - pos });
            out.push_back({ t.id, t.b, t.e - t.b });
            pos = t.e;
        }
        if (pos < n) out.push_back({ -1, pos, (uint32_t)n - pos });
    }

private:
    struct Tok { int32_t id; uint32_t len; bool control; };
    struct Node {
        uint32_t edge_off = 0;
        uint32_t end_off  = 0;
        uint16_t edge_n   = 0;
        uint16_t end_n    = 0;
    };
    int32_t step(uint32_t u, uint8_t c) const {
        const Node& nd = nodes_[u];
        const uint32_t n = nd.edge_n;
        if (n == 0) return -1;
        const uint8_t* p = labels_.data() + nd.edge_off;
        if (n <= 8) {
            for (uint32_t i = 0; i < n; ++i)
                if (p[i] == c) return (int32_t)next_[nd.edge_off + i];
            return -1;
        }
        const uint8_t* it = std::lower_bound(p, p + n, c);
        if (it != p + n && *it == c) return (int32_t)next_[nd.edge_off + (uint32_t)(it - p)];
        return -1;
    }
    std::vector<Tok>      toks_;       /* in priority order */
    std::vector<Node>     nodes_;
    std::vector<uint8_t>  labels_;
    std::vector<uint32_t> next_;
    std::vector<uint32_t> ends_;
    std::vector<uint32_t> fail_;
    std::vector<uint32_t> out_next_;
    int32_t root_next_[256] = {};
    bool    first_[256] = {};
    int     only_first_ = -1;
};

namespace {

/* Word -> ids within one encode() call. Prose and code repeat words heavily, so most words are
 * merged once per call and then copied; ids depend only on the word, so the copy is exact. */
class WordCache {
public:
    static constexpr size_t kMaxKey = 128;

    bool find(std::string_view w, uint64_t h, std::vector<int32_t>& out) const {
        if (slots_.empty()) return false;
        for (size_t i = h & mask_;; i = (i + 1) & mask_) {
            const Slot& s = slots_[i];
            if (s.klen == kEmpty) return false;
            if (s.hash == h && s.klen == w.size() &&
                std::memcmp(keys_.data() + s.koff, w.data(), w.size()) == 0) {
                out.insert(out.end(), ids_.begin() + s.ioff, ids_.begin() + s.ioff + s.ilen);
                return true;
            }
        }
    }

    void insert(std::string_view w, uint64_t h, const int32_t* ids, size_t n) {
        if (n_ >= 65536) return; // bound scratch for long, diverse inputs
        if ((n_ + 1) * 2 > slots_.size()) grow();
        for (size_t i = h & mask_;; i = (i + 1) & mask_) {
            Slot& s = slots_[i];
            if (s.klen != kEmpty) continue;
            s = { h, (uint32_t)keys_.size(), (uint32_t)w.size(), (uint32_t)ids_.size(), (uint32_t)n };
            keys_.append(w.data(), w.size());
            ids_.insert(ids_.end(), ids, ids + n);
            ++n_;
            return;
        }
    }

private:
    static constexpr uint32_t kEmpty = UINT32_MAX;
    struct Slot { uint64_t hash; uint32_t koff, klen, ioff, ilen; };
    std::vector<Slot>    slots_;
    std::string          keys_;
    std::vector<int32_t> ids_;
    size_t n_ = 0, mask_ = 0;

    void grow() {
        std::vector<Slot> old;
        old.swap(slots_);
        const size_t cap = old.empty() ? 1024 : old.size() * 2;
        slots_.assign(cap, Slot{ 0, 0, kEmpty, 0, 0 });
        mask_ = cap - 1;
        for (const Slot& s : old) {
            if (s.klen == kEmpty) continue;
            size_t i = s.hash & mask_;
            while (slots_[i].klen != kEmpty) i = (i + 1) & mask_;
            slots_[i] = s;
        }
    }
};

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

tokenizer::~tokenizer() = default;

tokenizer::tokenizer(const rad1_vocab & v, const std::vector<std::string> & tokens,
                     const std::vector<std::pair<uint32_t, uint32_t>> & merges) :
    specials(std::make_unique<matcher>()), types(v.types), bos(v.bos),
    add_bos(v.add_bos), ignore_merges(v.ignore_merges) {
    check_chain(v);
    nfc = v.steps.front().kind == 1;
    tekken = v.steps.front().kind == 41;
    const size_t n = tokens.size();
    require(n >= 256 && n <= 262144 && v.types.size() == n && merges.size() <= 532391,
            "unsupported RAD1 vocabulary dimensions");
    auto valid = [&](int32_t id) { return id >= 0 && size_t(id) < n; };
    auto marker = [&](int32_t id) { return valid(id) && v.types[id] == control; };
    // DeepSeek uses EOS for padding. BOS can be present without auto-insertion.
    require(marker(v.eos) && v.eos == v.eot && marker(v.pad), "bad EOS, EOT or PAD");
    if (bos >= 0) {
        require(marker(bos) && bos != v.eos && bos != v.pad, "bad BOS");
    }
    if (v.unk >= 0) {
        require(valid(v.unk) && (marker(v.unk) || v.types[v.unk] == unknown) &&
                v.unk != bos && v.unk != v.pad && v.unk != v.eos, "bad UNK");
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
    std::vector<int32_t> added;
    size_t special_bytes = 0;
    for (size_t i = 0; i < n; ++i) {
        const auto & name = tokens[i];
        const auto type = v.types[i];
        const int32_t id = int32_t(i);
        require(!name.empty() && name.size() <= 2048 && utf8_is_canonical(name) &&
                by_name.insert(name, id), "invalid or duplicate token spelling");
        if (type != normal) {
            special_bytes += name.size();
            require(added.size() < 8192 && special_bytes <= (256u << 10), "excessive RAD1 special tokens");
            added.push_back(id);
        }
        if (type == control || (type == unknown && id == v.unk)) {
            continue;
        }
        require(type == normal || type == user_defined, "unsupported RAD1 token role");
        if (bytes.convert(name, pieces[i])) {
            require(raw.insert(pieces[i], id), "duplicate ByteLevel piece");
        } else {
            require(type == user_defined, "invalid ByteLevel spelling");
        }
    }
    std::stable_sort(added.begin(), added.end(), [&](int32_t a, int32_t b) {
        return tokens[a].size() > tokens[b].size();
    });
    specials->build(added, tokens, types);
    // Keep Vocab::load's exact control-only EOG rules (RAD1 v2.14.0).
    static constexpr std::string_view turns[] = {
        "<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end|>", "<|EOT|>", "<turn|>",
    };
    bool has_turn_end = false;
    for (const int32_t id : added) {
        if (marker(id) && std::find(std::begin(turns), std::end(turns), tokens[id]) != std::end(turns)) {
            eog[id] = 1;
            has_turn_end = true;
        }
    }
    for (const int32_t id : added) {
        const auto & t = tokens[id];
        if (marker(id) && (t == "<|endoftext|>" || t == "<|end_of_text|>" || t == "<|eom_id|>" ||
                           t == "<|return|>" || t == "<eos>" || t == "<|tool_response>" ||
                           (!has_turn_end && t == "</s>"))) {
            eog[id] = 1;
        }
    }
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
    for (const auto & s : v.steps) {
        if (s.kind == 33 || s.kind == 41) {
            std::string why;
            if (TokRegex::compile(s.arg0, &patterns.emplace_back(), &why) != 0) {
                throw std::runtime_error("RAD1 tokenizer split failed: " + why);
            }
        }
    }
}

std::vector<int32_t> tokenizer::encode(std::string_view input, bool add_special, bool parse_special) const {
    require(input.size() <= UINT32_MAX/8 && utf8_is_canonical(input), "invalid or oversized UTF-8 input");
    std::vector<SpecialFrag> parts;
    specials->split(input, parse_special, parts);
    std::vector<int32_t> result;
    if (add_special && add_bos && (parts.empty() || parts.front().id != bos)) {
        result.push_back(bos);
    }
    std::vector<BpeSym> symbols;
    BpeMergeScratch scratch;
    WordCache words;
    auto word = [&](std::string_view bytes) {
        if (bytes.size() == 1) {
            result.push_back(byte_ids[uint8_t(bytes[0])]);
            return;
        }
        // Whole-token shortcuts are only valid for a declared ignore_merges
        // tokenizer or an added spelling, never for arbitrary vocabulary hits.
        const int32_t whole = raw.find(bytes);
        if (whole >= 0 && (ignore_merges || types[whole] == user_defined)) {
            result.push_back(whole);
            return;
        }
        const bool cache = input.size() >= 256 && bytes.size() <= WordCache::kMaxKey;
        const uint64_t hash = cache ? tok_hash(bytes) : 0;
        if (cache && words.find(bytes, hash, result)) {
            return;
        }
        const size_t start = result.size();
        symbols.clear();
        for (size_t i = 0; i < bytes.size(); ++i) {
            symbols.push_back({uint32_t(i), 1, byte_ids[uint8_t(bytes[i])]});
        }
        bpe_merge(symbols, ranks, scratch);
        for (const auto & sym : symbols) {
            result.push_back(sym.id);
        }
        if (cache) {
            words.insert(bytes, hash, result.data() + start, result.size() - start);
        }
    };

    std::vector<TokSpan> matches, spans, next;
    std::vector<size_t> positions;
    for (const auto & part : parts) {
        if (part.id >= 0) {
            result.push_back(part.id);
            continue;
        }
        if (!part.len) {
            continue;
        }
        std::string norm;
        auto text = input.substr(part.off, part.len);
        if (nfc) {
            norm = std::string(text);
            tok_nfc(norm);
            text = norm;
        }
        require(text.size() <= UINT32_MAX/8, "normalized input exceeds tokenizer index range");
        // Apply each isolated Split to each span left by the preceding one.
        // On the last pass emit directly, avoiding a second long span table.
        spans.assign(1, TokSpan{0, uint32_t(text.size())});
        for (size_t k = 0; k < patterns.size(); ++k) {
            next.clear();
            auto emit = [&](uint32_t begin, uint32_t end) {
                if (begin == end) {
                    return;
                }
                if (k + 1 < patterns.size()) {
                    next.push_back({begin, end});
                    return;
                }
                const auto s = text.substr(begin, end - begin);
                if (tekken && numbers(s, positions)) {
                    const size_t n = positions.size();
                    const size_t first = n % 3 ? n % 3 : 3;
                    for (size_t i = 0, step = first; i < n; i += step, step = 3) {
                        const size_t stop = i + step == n ? s.size() : positions[i + step];
                        word(s.substr(positions[i], stop - positions[i]));
                    }
                } else {
                    word(s);
                }
            };
            for (const auto span : spans) {
                matches.clear();
                patterns[k]->find_iter(text.substr(span.begin, span.end - span.begin), matches);
                uint32_t last = span.begin;
                for (const auto match : matches) {
                    emit(last, span.begin + match.begin);
                    emit(span.begin + match.begin, span.begin + match.end);
                    last = span.begin + match.end;
                }
                emit(last, span.end);
            }
            spans.swap(next);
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
