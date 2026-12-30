/* prefix.cpp -- see prefix.h. */
#include "mem/prefix.h"

#include "mem/kvtier.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <unordered_map>
#include <unordered_set>

namespace rad {

/* ------------------------------------------------------------------ hashing */
/* A 128-bit chained mix, not a cryptographic hash: every entry stores its block's token ids and
 * compares them on a hit, so a collision is a miss, and the hash only needs to keep buckets short.
 *
 * Four independent lanes fold token pairs in position order. Each lane update is a bijection for
 * a fixed pair, so no lane loses earlier bits before the final compression; splitmix64 then gives
 * the two outputs their avalanche. This keeps the serial dependency to one multiply-rotate step
 * per eight tokens instead of two full splitmix steps per token. */
namespace {

inline uint64_t rotl64(uint64_t x, unsigned r) { return (x << r) | (x >> (64 - r)); }

inline uint64_t lane_update(uint64_t s, uint64_t w, uint64_t add, uint64_t mul,
                            unsigned rot) {
    return rotl64((s ^ (w + add)) * mul, rot);
}

}  /* namespace */

std::string BlockHash::str() const { return fmt("%016llx%016llx", (unsigned long long)hi,
                                                (unsigned long long)lo); }

BlockHash chain_block_hash(const BlockHash& parent, const int32_t* toks, int32_t n,
                           const MMContentKey* mm, int32_t n_mm, int64_t block_begin) {
    constexpr uint64_t PHI = 0x9e3779b97f4a7c15ull;
    const uint64_t bb = static_cast<uint64_t>(block_begin);
    const uint64_t z = parent.lo ^ rotl64(parent.hi, 27);
    uint64_t s0 = z + 0x243f6a8885a308d3ull + bb;
    uint64_t s1 = parent.hi + 0x13198a2e03707344ull + (bb << 1);
    uint64_t s2 = rotl64(z, 19) ^
                  (static_cast<uint64_t>(static_cast<uint32_t>(n)) * PHI) ^
                  0xa4093822299f31d0ull;
    uint64_t s3 = rotl64(parent.hi ^ 0x082efa98ec4e6c89ull, 43) +
                  bb * 0xc2b2ae3d27d4eb4full;

    uint64_t salt = 0x452821e638d01377ull;
    uint64_t pair_idx = 0;
    auto fold = [&](uint64_t w) {
        salt += PHI;
        switch (pair_idx++ & 3u) {
            case 0: s0 = lane_update(s0, w, salt, 0xbf58476d1ce4e5b9ull, 23); break;
            case 1: s1 = lane_update(s1, w, salt, 0x94d049bb133111ebull, 41); break;
            case 2: s2 = lane_update(s2, w, salt, 0xff51afd7ed558ccdull, 31); break;
            default: s3 = lane_update(s3, w, salt, 0xc4ceb9fe1a85ec53ull, 53); break;
        }
    };
    auto pack = [&](int32_t i) -> uint64_t {
        const uint64_t lo = static_cast<uint32_t>(toks[i]);
        const uint64_t hi = i + 1 < n ? static_cast<uint32_t>(toks[i + 1]) : 0;
        return lo | (hi << 32);
    };

    int32_t i = 0;
    for (; n - i >= 8; i += 8) {
        salt += PHI;
        s0 = lane_update(s0, pack(i), salt, 0xbf58476d1ce4e5b9ull, 23);
        salt += PHI;
        s1 = lane_update(s1, pack(i + 2), salt, 0x94d049bb133111ebull, 41);
        salt += PHI;
        s2 = lane_update(s2, pack(i + 4), salt, 0xff51afd7ed558ccdull, 31);
        salt += PHI;
        s3 = lane_update(s3, pack(i + 6), salt, 0xc4ceb9fe1a85ec53ull, 53);
        pair_idx += 4;
    }
    for (; i < n; i += 2) fold(pack(i));

    /* Fold in overlapping multimodal spans by content hash plus offsets, so different images
     * behind identical placeholder ids never alias (spec §11). */
    const int64_t lo_pos = block_begin, hi_pos = block_begin + n;
    for (int32_t j = 0; j < n_mm; ++j) {
        const MMContentKey& m = mm[j];
        if (m.tok_end <= lo_pos || m.tok_begin >= hi_pos) continue;
        uint64_t w = m.hash + 0x4d4d000000000000ull;
        w ^= static_cast<uint64_t>(m.tok_begin - lo_pos) * 0xbf58476d1ce4e5b9ull;
        w = rotl64(w, 29);
        w ^= static_cast<uint64_t>(m.tok_end - lo_pos) * 0x94d049bb133111ebull;
        fold(w);
    }

    BlockHash h;
    const uint64_t a = (s0 ^ rotl64(s1, 17)) + (s2 ^ rotl64(s3, 41));
    const uint64_t b = (s3 ^ rotl64(s2, 29)) + (s1 ^ rotl64(s0, 53));
    h.lo = splitmix64(a ^ bb);
    h.hi = splitmix64(b ^ (static_cast<uint64_t>(static_cast<uint32_t>(n)) << 32) ^ pair_idx);
    /* Never let a block hash to zero: a zeroed BlockHash is the chain root and must be unique. */
    if (!h.valid()) h.lo = 1;
    return h;
}

/* ------------------------------------------------------------------ retention policies */

void GeometricBackoff::select(const std::vector<int64_t>& pos, std::vector<int64_t>* keep) const {
    keep->clear();
    if (pos.empty()) return;
    const int64_t tip = pos.back();
    std::vector<char> mark(pos.size(), 0);
    mark.back() = 1;                          /* the tip is always kept */
    for (int64_t s = interval_;; s *= 2) {
        const int64_t b = tip / s;
        for (int64_t j = b > 0 ? b - 1 : 0; j <= b; ++j) {
            const auto it = std::lower_bound(pos.begin(), pos.end(), j * s);
            if (it != pos.end() && *it < (j + 1) * s) mark[(size_t)(it - pos.begin())] = 1;
        }
        /* At this scale every position is in bucket 0, and so at every larger one. */
        if (b == 0 || s > INT64_MAX / 4) break;
    }
    for (size_t i = 0; i < pos.size(); ++i) if (mark[i]) keep->push_back(pos[i]);
}

void KeepTipOnly::select(const std::vector<int64_t>& pos, std::vector<int64_t>* keep) const {
    keep->clear();
    if (pos.empty()) return;
    const int64_t tip = pos.back();
    if (floor_ > 0) {
        const auto it = std::upper_bound(pos.begin(), pos.end(), tip - floor_);
        if (it != pos.begin()) keep->push_back(*(it - 1));
    }
    keep->push_back(tip);
}

void KeepAll::select(const std::vector<int64_t>& pos, std::vector<int64_t>* keep) const {
    *keep = pos;
}

/* A session's tip is usually a prompt's tail between two interval checkpoints, so each step also
 * counts the ladder with a tail half an interval on as its tip. */
int64_t CheckpointPolicy::held(int64_t ctx, int64_t interval) const {
    if (interval <= 0 || ctx < interval) return 1;
    std::vector<int64_t> kept, keep;
    size_t most = 0;
    for (int64_t p = interval; p <= ctx; p += interval) {
        kept.push_back(p);
        select(kept, &keep);
        std::sort(keep.begin(), keep.end());
        kept.swap(keep);
        most = std::max(most, kept.size());
        if (p + interval / 2 <= ctx) {
            std::vector<int64_t> tipped = kept;
            tipped.push_back(p + interval / 2);
            select(tipped, &keep);
            most = std::max(most, keep.size());
        }
    }
    return (int64_t)most;
}

int64_t KeepAll::held(int64_t ctx, int64_t interval) const {
    return interval > 0 && ctx >= interval ? ctx / interval : 1;
}

std::unique_ptr<CheckpointPolicy> make_checkpoint_policy(const std::string& name,
                                                         int64_t interval) {
    if (name == "tip-only") return std::make_unique<KeepTipOnly>();
    if (name == "keep-all") return std::make_unique<KeepAll>();
    return std::make_unique<GeometricBackoff>(interval);
}

CheckpointSlots checkpoint_slots_auto(const CheckpointPolicy& policy, int64_t max_seqs,
                                      int64_t ctx, int64_t interval, int64_t slot_bytes,
                                      int64_t share_bytes, int64_t room_bytes) {
    CheckpointSlots c;
    c.per_seq = policy.held(ctx, interval) + 1;
    c.want = checkpoint_slots_want(policy, max_seqs, ctx, interval);
    if (slot_bytes <= 0) return c;
    const int64_t share = std::max<int64_t>(share_bytes, 0) / slot_bytes;
    const int64_t room = std::max<int64_t>(room_bytes, 0) / slot_bytes;
    c.slots = std::min(c.want, std::max(share, std::min(c.want, kCheckpointSlotsFloor)));
    if (c.slots < c.want) c.bound = CheckpointSlots::Bound::Share;
    if (room < c.slots) {
        c.slots = room;
        c.bound = CheckpointSlots::Bound::Room;
    }
    return c;
}

int64_t checkpoint_slots_want(const CheckpointPolicy& policy, int64_t max_seqs, int64_t ctx,
                              int64_t interval) {
    const int64_t per = policy.held(ctx, interval) + 1;
    const int64_t seqs = std::max<int64_t>(max_seqs, 1);
    return seqs > INT64_MAX / per ? INT64_MAX : seqs * per;
}

int64_t host_reserve_for_floor(int64_t need_bytes, int64_t room_bytes, int64_t margin_bytes) {
    if (need_bytes <= 0 || margin_bytes <= 0 || room_bytes >= need_bytes) return margin_bytes;
    /* Whole MiB, the unit --host-headroom-mib takes, and the shortfall rounding up: the reserve
     * gives back at least what the floor asked for, so the store is never a byte short of it. */
    const int64_t mib = (int64_t)1 << 20;
    const int64_t shortfall = (need_bytes - room_bytes + mib - 1) / mib;
    const int64_t margin = margin_bytes / mib;
    const int64_t keep = margin - shortfall;
    return std::min(margin, std::max(kHostReserveFloor / mib, keep)) * mib;
}

/* ------------------------------------------------------------------ configure */

int PrefixCache::configure(const Config& cfg, KVManager* kv, int64_t checkpoint_interval) {
    kv_ = kv;
    enabled_ = false;
    has_linear_ = false;
    block_size_ = 0;
    interval_ = 0;
    groups_.clear();
    per_.clear();
    entry_groups_.clear();
    map_.clear(); lru_.clear();
    ck_by_prefix_.clear(); ck_by_session_.clear(); ck_positions_.clear();
    dead_roots_.clear();
    dead_root_pos_ = 0;
    dead_root_.reset();
    dead_pending_ = false;
    dead_swept_ns_ = 0;
    dead_interval_ns_ = kDeadSweepMinNs;
    /* set_policy() may override this afterwards. */
    policy_ = make_checkpoint_policy(cfg.checkpoint_policy, checkpoint_interval);
    policy_->set_floor(drafter_floor_);
    report_.clear();

    if (!kv) return RAD_E_INVAL;
    if (!cfg.prefix_cache) {
        report_ = "prefix cache: disabled by --no-prefix-cache\n";
        return RAD_OK;
    }

    /* Every paged group but a windowed one is cached. An entry covers the lcm of their block
     * sizes and holds lcm / B blocks of a group with B-token blocks, so a hit ends on a block of
     * every group, which adopt() needs. The chunk quantum is a multiple of every paged group's
     * block (core/sched/geometry.cpp), so the lcm divides every checkpoint position. */
    for (const auto& p : kv->plans()) {
        if (p.stateful()) has_linear_ = true;
        if (p.paged() && p.kind != RAD_KV_WINDOW && p.block_size > 0)
            block_size_ = block_size_ > 0 ? std::lcm(block_size_, p.block_size) : p.block_size;
    }
    /* With only windowed groups, nothing is indexed and a hit is a window snapshot alone, keyed
     * on the chain at the first group's block. */
    if (block_size_ == 0) {
        for (const auto& p : kv->plans()) if (p.paged()) { block_size_ = p.block_size; break; }
    }
    if (block_size_ <= 0) {
        report_ = "prefix cache: no paged KV group to cache; disabled\n";
        RAD_WARN("%s", report_.c_str());
        return RAD_OK;
    }
    std::string skipped, split;
    for (const auto& p : kv->plans()) {
        if (!p.paged()) continue;
        /* A window group is not prefix-cached. Its blocks below the window are recycled, adopt()
         * would overfill a table capped at window_blocks, and a hit does not set first_block_pos.
         * A checkpoint slot can carry a trunk's window instead (KVManager::has_window_snapshot);
         * a drafter or a windowed layer without one starts its cache where the hit ended. */
        if (p.kind == RAD_KV_WINDOW) {
            skipped += fmt("  group '%s' is windowed (%lld blocks): not cached%s\n",
                           p.name.c_str(), (long long)p.window_blocks,
                           p.win_snap ? "; a checkpoint slot carries its window" : "");
            continue;
        }
        groups_.push_back(p.index);
        per_.push_back((int32_t)(block_size_ / p.block_size));
        for (int64_t k = 0; k < block_size_ / p.block_size; ++k) entry_groups_.push_back(p.index);
        if (p.block_size != block_size_)
            split += fmt("  group '%s' block %lld: %lld blocks an entry\n", p.name.c_str(),
                         (long long)p.block_size, (long long)(block_size_ / p.block_size));
    }

    /* An entry can be demoted only when the host tier can hold every group in it. A streamed
     * group's rows are its pinned mirror, addressed by the block id the sequence used, so an entry
     * holding one stays in VRAM and is evicted whole (docs/KV-STREAMING.md §4.1). */
    demotable_ = true;
    for (int32_t g : groups_) {
        const KVGroupPlan* p = kv->plan(g);
        if (p && p->streamed()) demotable_ = false;
    }

    interval_ = checkpoint_interval;
    /* A window snapshot is state too: a hit is reusable only at a checkpoint, whose slot carries
     * the window behind it (KVManager::has_window_snapshot). */
    if (kv->has_window_snapshot() && interval_ > 0) has_linear_ = true;
    if (has_linear_) {
        if (interval_ <= 0) {
            RAD_ERR("checkpoint_interval is %lld but the model has linear-attention state, which "
                    "needs a checkpoint for a hit to be usable", (long long)interval_);
            return RAD_E_INVAL;
        }
        if (interval_ % block_size_ != 0) {
            /* A checkpoint is found by the chained hash at its position, which exists only on
             * block boundaries, so an interval off the block grid would never hit. */
            RAD_ERR("the checkpoint interval resolves to %lld (from --checkpoint-interval %lld, "
                    "rounded up to the chunk quantum), which is not a multiple of the cache's "
                    "%lld-token entry, so no checkpoint would ever hit (spec §7.3)",
                    (long long)interval_, (long long)cfg.checkpoint_interval,
                    (long long)block_size_);
            return RAD_E_INVAL;
        }
    }

    enabled_ = true;
    report_ = fmt("prefix cache: %zu paged group(s) in %lld-token entries; checkpoints "
                  "every %lld tokens (%lld slots of %s a rank%s%s, pinned host memory), "
                  "retention '%s'\n",
                  groups_.size(), (long long)block_size_,
                  (long long)(has_linear_ ? interval_ : 0),
                  (long long)kv->checkpoint_slots(), humanb(kv->checkpoint_bytes()).c_str(),
                  kv->checkpoint_dtype() ? ", f32 state as " : "",
                  kv->checkpoint_dtype() ? rad_dtype_name(kv->checkpoint_dtype()) : "",
                  policy_->name());
    report_ += split;
    report_ += skipped;
    if (!demotable_) {
        /* Stated whether or not a host tier is configured. */
        report_ += "  a streamed group is cached, so no entry can be demoted to the host tier: a "
                   "streamed group's rows are its pinned mirror, addressed by block id\n";
    }
    return RAD_OK;
}

void PrefixCache::set_policy(std::unique_ptr<CheckpointPolicy> p) {
    if (p) policy_ = std::move(p);
    if (policy_) policy_->set_floor(drafter_floor_);
}

void PrefixCache::set_drafter_floor(int64_t tokens) {
    drafter_floor_ = tokens > 0 ? tokens : 0;
    if (policy_) policy_->set_floor(drafter_floor_);
}

std::string PrefixCache::report() const { return report_; }

/* ------------------------------------------------------------------ full attention */

std::vector<BlockHash> PrefixCache::chain_all(const std::vector<int32_t>& tokens,
                                              const std::vector<MMContentKey>& mm,
                                              int64_t n_blocks) const {
    std::vector<BlockHash> hs;
    hs.reserve((size_t)n_blocks);
    BlockHash parent;
    /* Use a two-pointer cursor when multimodal spans are monotonic in (tok_begin, tok_end) so
     * long multimodal prompts hash in O(n_blocks + n_mm) instead of O(n_blocks * n_mm). */
    bool mm_sorted = !mm.empty();
    for (size_t j = 1; mm_sorted && j < mm.size(); ++j) {
        if (mm[j].tok_begin < mm[j - 1].tok_begin || mm[j].tok_end < mm[j - 1].tok_end)
            mm_sorted = false;
    }
    if (mm_sorted) {
        size_t lo = 0, hi = 0;
        const size_t n_mm = mm.size();
        for (int64_t b = 0; b < n_blocks; ++b) {
            const int64_t lo_pos = b * block_size_;
            const int64_t hi_pos = lo_pos + block_size_;
            while (lo < n_mm && mm[lo].tok_end <= lo_pos) ++lo;
            if (hi < lo) hi = lo;
            while (hi < n_mm && mm[hi].tok_begin < hi_pos) ++hi;
            parent = chain_block_hash(parent, tokens.data() + lo_pos, (int32_t)block_size_,
                                      mm.data() + lo, (int32_t)(hi - lo), lo_pos);
            hs.push_back(parent);
        }
        return hs;
    }
    for (int64_t b = 0; b < n_blocks; ++b) {
        parent = chain_block_hash(parent, tokens.data() + b * block_size_, (int32_t)block_size_,
                                  mm.data(), (int32_t)mm.size(), b * block_size_);
        hs.push_back(parent);
    }
    return hs;
}

/* A snapshot is on the chain when its key equals the chain hash at its position. Probe the
 * positions that hold snapshots, deepest first, and stop at the first chain match: positions are
 * few (the checkpoint interval's multiples and prompt tails) beside either the snapshot count or
 * a long chain's blocks, and the resumed snapshot is normally at or near the limit. */
std::unordered_map<BlockHash, PrefixCache::Ckpt, BlockHashHash>::iterator
PrefixCache::deepest_ckpt(const std::vector<BlockHash>& hs, int64_t limit) const {
    if (block_size_ <= 0 || limit <= 0 || hs.empty() || ck_positions_.empty())
        return ck_by_prefix_.end();
    const int64_t max_pos = std::min(limit, (int64_t)hs.size() * block_size_);
    for (auto pit = ck_positions_.upper_bound(max_pos); pit != ck_positions_.begin();) {
        --pit;
        const int64_t pos = pit->first;
        if (pos <= 0 || pos % block_size_ != 0) continue;
        auto it = ck_by_prefix_.find(hs[(size_t)(pos / block_size_ - 1)]);
        if (it == ck_by_prefix_.end()) continue;
        const Ckpt& c = it->second;
        if (!c.doomed && c.valid && c.slot >= 0 && c.pos == pos && (!kv_ || kv_->checkpoint_held(c.slot)))
            return it;
    }
    return ck_by_prefix_.end();
}

void PrefixCache::touch(Entry& e, uint64_t now_ns) const {
    if (!e.in_lru) return;
    lru_.splice(lru_.end(), lru_, e.lru);
    e.used_ns = now_ns;
}

void PrefixCache::touch(const BlockHash& h, uint64_t now_ns) const {
    auto it = map_.find(h);
    if (it != map_.end()) touch(it->second, now_ns);
}

CacheHit PrefixCache::lookup(const std::vector<int32_t>& tokens,
                             const std::vector<MMContentKey>& mm,
                             std::vector<std::vector<int32_t>>* blocks_out,
                             const HitCap* cap, uint64_t session) const {
    CacheHit hit;
    if (blocks_out) { blocks_out->assign(groups_.size(), {}); }
    if (!enabled_ || tokens.empty()) return hit;
    ++stats_.lookups;

    const int64_t n_full = (int64_t)tokens.size() / block_size_;
    std::vector<BlockHash> hs = chain_all(tokens, mm, n_full);

    int64_t matched = 0;
    bool departed = false;              /* the prompt goes on where nothing is cached */
    /* Entries are node-stable in the map and lookup inserts nothing, so retain the matched ones:
     * the LRU touch and block copy below would otherwise re-find every block of a long hit. */
    std::vector<Entry*> matched_entries;
    matched_entries.reserve((size_t)std::min<int64_t>(n_full, 256));
    for (; matched < n_full; ++matched) {
        auto it = map_.find(hs[(size_t)matched]);
        if (it == map_.end()) { departed = true; break; }
        /* An off-device entry is not a hit: demotion released its blocks and its recorded ids now
         * belong to other sequences. The prefix stops here (also while a promotion is in flight);
         * the caller may promote and look up again (restorable_from). */
        if (!it->second.in_lru) break;
        if (!same_tokens(it->second, tokens.data() + matched * block_size_)) break;
        matched_entries.push_back(&it->second);
    }

    if (departed && matched > 0 && matched_entries[(size_t)matched - 1]->n_children >= 2)
        hit.branch_at = (int32_t)(matched * block_size_);

    /* Back a full hit off by one entry so one token remains to compute a logit from. */
    if (matched * block_size_ >= (int64_t)tokens.size() && matched > 0) --matched;

    auto deepest = [&](int64_t limit) { return deepest_ckpt(hs, limit); };
    /* Tokens a hit of `m` blocks lets a sequence skip: all of them, or with recurrent state only
     * up to the deepest checkpoint (Scheduler::admit_one resumes there). */
    auto reusable = [&](int64_t m) -> int64_t {
        if (!has_linear_) return m * block_size_;
        const auto b = deepest(m * block_size_);
        return b == ck_by_prefix_.end() ? 0 : b->second.pos;
    };
    if (cap && matched > cap->tokens / block_size_) {
        const int64_t whole = reusable(matched);
        if (whole > cap->tokens) {
            const int64_t m = cap->tokens > 0 ? cap->tokens / block_size_ : 0;
            const int64_t lost = whole - reusable(m);
            if (lost <= cap->max_give_back) {
                matched = m;
                hit.given_back = (int32_t)lost;
            }
        }
    }

    const uint64_t now = rad_mono_ns();
    /* Deepest first, so the chain's first block is the most recent: under pressure a conversation
     * loses its end before its start, and what is left still hits. */
    for (int64_t b = matched - 1; b >= 0; --b) touch(*matched_entries[(size_t)b], now);
    if (blocks_out)
        for (int64_t b = 0; b < matched; ++b) {
            const Entry& e = *matched_entries[(size_t)b];
            for (size_t k = 0, g = 0; g < groups_.size(); ++g)
                for (int32_t j = 0; j < per_[g]; ++j, ++k)
                    (*blocks_out)[g].push_back(e.blocks[k]);
        }
    /* A hit is a use for the tiers' idle clock too; otherwise a prefix hit every turn, or one just
     * promoted for this lookup, would look idle since its publish. */
    if (tiers_ && matched > 0) tiers_->note_hits(hs.data(), matched, now);
    hit.n_attn_tokens = (int32_t)(matched * block_size_);
    stats_.block_hits += matched;
    stats_.block_misses += n_full - matched;

    /* ---- the split: how far the linear state can be reused ----
     * Recurrent state is reusable only at the deepest snapshot at or below n_attn_tokens; the
     * scheduler resumes there (Scheduler::admit_one) and recomputes the tokens in between. */
    if (!has_linear_) {
        hit.n_linear_tokens = hit.n_attn_tokens;
        return hit;
    }
    const auto best = deepest(hit.n_attn_tokens);
    if (best == ck_by_prefix_.end()) {
        ++stats_.ckpt_misses;
        return hit;
    }
    hit.n_linear_tokens = (int32_t)best->second.pos;
    hit.checkpoint_slot = best->second.slot;
    if (session != 0) take_over(session, hs, hit.n_attn_tokens, now);
    stamp_chain(hs, best->second.pos, now);
    best->second.used = best->second.resumed = ++clock_;
    best->second.used_ns = now;
    handed_.push_back(best->first);
    ++stats_.ckpt_hits;
    return hit;
}

CacheHit PrefixCache::probe_hit(const std::vector<int32_t>& tokens,
                                const std::vector<MMContentKey>& mm,
                                const HitCap* cap, bool include_host) const {
    CacheHit hit;
    if (!enabled_ || tokens.empty()) return hit;

    const int64_t n_full = (int64_t)tokens.size() / block_size_;
    const std::vector<BlockHash> hs = chain_all(tokens, mm, n_full);

    int64_t matched = 0;
    bool departed = false;
    const Entry* last_entry = nullptr;
    for (; matched < n_full; ++matched) {
        auto it = map_.find(hs[(size_t)matched]);
        if (it == map_.end()) { departed = true; break; }
        if (!it->second.in_lru) {
            /* A host-only entry is still a hit for a read-only coverage probe: restore() would
             * bring it back before lookup() in admission. Keep it out of the default probe, whose
             * callers act on VRAM-resident chains. */
            if (!include_host || !tiers_ || !tiers_->host_on() ||
                !tiers_->resident_off_device(hs[(size_t)matched]))
                break;
        }
        if (!same_tokens(it->second, tokens.data() + matched * block_size_)) break;
        last_entry = &it->second;
    }

    if (departed && matched > 0 && last_entry && last_entry->n_children >= 2)
        hit.branch_at = (int32_t)(matched * block_size_);

    if (matched * block_size_ >= (int64_t)tokens.size() && matched > 0) --matched;

    auto reusable = [&](int64_t m) -> int64_t {
        if (!has_linear_) return m * block_size_;
        const auto b = deepest_ckpt(hs, m * block_size_);
        return b == ck_by_prefix_.end() ? 0 : b->second.pos;
    };
    if (cap && matched > cap->tokens / block_size_) {
        const int64_t whole = reusable(matched);
        if (whole > cap->tokens) {
            const int64_t m = cap->tokens > 0 ? cap->tokens / block_size_ : 0;
            const int64_t lost = whole - reusable(m);
            if (lost <= cap->max_give_back) {
                matched = m;
                hit.given_back = (int32_t)lost;
            }
        }
    }

    hit.n_attn_tokens = (int32_t)(matched * block_size_);
    if (!has_linear_) {
        hit.n_linear_tokens = hit.n_attn_tokens;
        return hit;
    }
    const auto best = deepest_ckpt(hs, hit.n_attn_tokens);
    if (best == ck_by_prefix_.end()) return hit;
    hit.n_linear_tokens = (int32_t)best->second.pos;
    hit.checkpoint_slot = best->second.slot;
    return hit;
}

bool PrefixCache::retain_entry(const std::vector<std::vector<int32_t>>& bt, int64_t b,
                               std::vector<int32_t>* out) {
    out->assign(entry_groups_.size(), -1);
    size_t k = 0;
    for (size_t g = 0; g < groups_.size(); ++g)
        for (int32_t j = 0; j < per_[g]; ++j, ++k) {
            const int32_t blk = bt[g][(size_t)(b * per_[g] + j)];
            if (kv_->retain_block(groups_[g], blk) >= 0) { (*out)[k] = blk; continue; }
            /* Unwind exactly what was retained: anything else leaks a block or frees one under a
             * live sequence. */
            for (size_t i = 0; i < k; ++i) kv_->release_block(entry_groups_[i], (*out)[i]);
            out->clear();
            return false;
        }
    return true;
}

int PrefixCache::insert(uint64_t session,
                        const std::vector<int32_t>& tokens,
                        const std::vector<MMContentKey>& mm,
                        const std::vector<std::vector<int32_t>>& blocks,
                        int64_t n_tokens, const std::string& label, int32_t lora_slot) {
    if (!enabled_) return RAD_OK;
    if (blocks.size() != groups_.size()) return RAD_E_INVAL;
    if (n_tokens > (int64_t)tokens.size()) return RAD_E_INVAL;

    const int64_t n_full = n_tokens / block_size_;
    if (n_full <= 0) return RAD_OK;
    for (size_t g = 0; g < blocks.size(); ++g)
        if ((int64_t)blocks[g].size() < n_full * per_[g]) return RAD_E_INVAL;

    std::vector<BlockHash> hs = chain_all(tokens, mm, n_full);
    const uint64_t now = rad_mono_ns();
    /* The chain's entries, retained as the loop finds or makes them: map nodes are stable
     * across inserts, so the touch and tier passes below need no second and third find per
     * block of a long publish. */
    std::vector<Entry*> entries;
    entries.reserve((size_t)n_full);
    for (int64_t b = 0; b < n_full; ++b) {
        const BlockHash& h = hs[(size_t)b];
        auto it = map_.find(h);
        /* With snapshots (recurrent state or a sliding window) an existing entry keeps the bytes
         * it was published with, wherever it is held: a snapshot deeper in the chain was computed
         * from them, and a recompute in another step shape can round the KV differently. The
         * recomputed blocks go with the request's sequence; a later hit restores the tier copy. */
        if (it != map_.end() && (it->second.in_lru || has_linear_)) {
            entries.push_back(&it->second);
            continue;   /* touched below */
        }
        if (it != map_.end()) {
            /* Without snapshots, an off-device entry this request recomputed (a restore that did
             * not fit, or a chain cut short): its blocks become the entry's device copy and the
             * tier copy goes (IdleTiers::rebound). An entry with a promotion in flight is left
             * alone. */
            entries.push_back(&it->second);
            if (!tiers_ || !tiers_->resident_off_device(h)) continue;
            std::vector<int32_t> mine;
            if (!retain_entry(blocks, b, &mine)) return RAD_E_STATE;
            Entry& e = it->second;
            e.blocks = std::move(mine);
            e.used_ns = now;
            lru_.push_back(h);
            e.lru = std::prev(lru_.end());
            e.in_lru = true;
            tiers_->rebound(h, e.blocks, now, b);
            continue;
        }

        Entry e;
        if (!retain_entry(blocks, b, &e.blocks)) return RAD_E_STATE;
        e.tokens.assign(tokens.begin() + b * block_size_,
                        tokens.begin() + (b + 1) * block_size_);
        e.used_ns = now;
        lru_.push_back(h);
        e.lru = std::prev(lru_.end());
        e.in_lru = true;
        auto ins = map_.emplace(h, std::move(e));
        entries.push_back(&ins.first->second);
        if (b > 0) {
            Entry* p = entries[(size_t)b - 1];
            if (p->n_children < 255) ++p->n_children;
        }
    }
    /* Deepest first, as in lookup: the first block ends most recent. */
    for (int64_t b = n_full - 1; b >= 0; --b) touch(*entries[(size_t)b], now);

    /* The tiers learn the chain only here: insert() is the one call that knows a chain was
     * completed, and the only place every entry's block ids are in hand.
     *
     * The ids come from the map, not from `blocks`. For an entry that already existed the loop
     * above kept the cache's blocks, and `blocks` belongs to a sequence about to be freed; the
     * tiers would copy from blocks reassigned to another sequence. */
    if (tiers_ && demotable_) {
        std::vector<const std::vector<int32_t>*> blk_ptrs((size_t)n_full);
        for (int64_t b = 0; b < n_full; ++b) blk_ptrs[(size_t)b] = &entries[(size_t)b]->blocks;
        tiers_->note_used_batch(hs.data(), blk_ptrs.data(), n_full, now);
    }
    /* The session index names no blocks, so it is kept with or without a host copy. */
    if (tiers_) tiers_->note_session(session, hs, n_tokens, now, label, lora_slot);

    take_over(session, hs, n_full * block_size_, now);
    stamp_chain(hs, n_full * block_size_, now);
    return RAD_OK;
}

/* ------------------------------------------------------------------ a handoff's parcel */

void PrefixCache::absent(const std::vector<int32_t>& tokens, const std::vector<MMContentKey>& mm,
                         int64_t n_entries, std::vector<int64_t>* out) const {
    out->clear();
    if (!enabled_ || block_size_ <= 0) return;
    n_entries = std::min(n_entries, (int64_t)tokens.size() / block_size_);
    if (n_entries <= 0) return;
    const std::vector<BlockHash> hs = chain_all(tokens, mm, n_entries);
    for (int64_t b = 0; b < n_entries; ++b)
        if (map_.find(hs[(size_t)b]) == map_.end()) out->push_back(b);
}

int64_t PrefixCache::import_entries(const std::vector<int32_t>& tokens,
                                    const std::vector<MMContentKey>& mm,
                                    const std::vector<int64_t>& at,
                                    const std::vector<std::vector<int32_t>>& blocks) {
    auto give_back = [&](const std::vector<int32_t>& ids) {
        if (!kv_) return;
        for (size_t k = 0; k < entry_groups_.size() && k < ids.size(); ++k)
            if (ids[k] >= 0) kv_->release_block(entry_groups_[k], ids[k]);
    };
    auto give_back_all = [&]() {
        for (const auto& ids : blocks) give_back(ids);
    };
    if (!enabled_ || block_size_ <= 0 || at.empty() || at.size() != blocks.size()) {
        give_back_all();
        return 0;
    }
    const int64_t max_entries = (int64_t)tokens.size() / block_size_;
    int64_t max_b = -1;
    for (int64_t b : at) {
        if (b < 0 || b >= max_entries) {
            give_back_all();
            return 0;
        }
        if (b > max_b) max_b = b;
    }
    const int64_t n_chain = max_b + 1;
    const std::vector<BlockHash> hs = chain_all(tokens, mm, n_chain);
    const uint64_t now = rad_mono_ns();
    int64_t took = 0;
    std::vector<Entry*> made;
    made.reserve(at.size());
    for (size_t i = 0; i < at.size(); ++i) {
        const int64_t b = at[i];
        const std::vector<int32_t>& ids = blocks[i];
        if (ids.empty()) continue;                      /* a job the transfer did not finish */
        bool whole = b >= 0 && b < n_chain && ids.size() == entry_groups_.size();
        for (size_t k = 0; whole && k < ids.size(); ++k) whole = ids[k] >= 0;
        if (!whole || map_.find(hs[(size_t)b]) != map_.end()) { give_back(ids); continue; }
        Entry e;
        e.blocks = ids;
        /* The reservation's reference becomes the cache's, as in rebind(). */
        for (size_t k = 0; k < entry_groups_.size(); ++k)
            kv_->cache_reserved_block(entry_groups_[k], ids[k]);
        e.tokens.assign(tokens.begin() + b * block_size_, tokens.begin() + (b + 1) * block_size_);
        e.used_ns = now;
        lru_.push_back(hs[(size_t)b]);
        e.lru = std::prev(lru_.end());
        e.in_lru = true;
        auto ins = map_.emplace(hs[(size_t)b], std::move(e));
        made.push_back(&ins.first->second);
        if (b > 0) {
            auto p = map_.find(hs[(size_t)b - 1]);
            if (p != map_.end() && p->second.n_children < 255) ++p->second.n_children;
        }
        ++took;
    }
    /* Deepest first, as a publish leaves a chain: its first block ends most recent. */
    for (size_t i = made.size(); i-- > 0;) touch(*made[i], now);
    return took;
}

int64_t PrefixCache::probe(const std::vector<int32_t>& tokens,
                           const std::vector<MMContentKey>& mm, int64_t upto,
                           int64_t* held) const {
    if (held) *held = 0;
    if (!enabled_ || block_size_ <= 0 || tokens.empty()) return 0;
    /* One token is always computed, as in lookup. */
    const int64_t n_full = std::min(upto, (int64_t)tokens.size() - 1) / block_size_;
    if (n_full <= 0) return 0;
    const std::vector<BlockHash> hs = chain_all(tokens, mm, n_full);
    int64_t m = 0;
    for (; m < n_full; ++m) {
        auto it = map_.find(hs[(size_t)m]);
        if (it == map_.end() || !same_tokens(it->second, tokens.data() + m * block_size_)) break;
    }
    if (held) *held = m * block_size_;
    if (!has_linear_) return m * block_size_;
    const auto best = deepest_ckpt(hs, m * block_size_);
    return best == ck_by_prefix_.end() ? 0 : best->second.pos;
}

int64_t PrefixCache::evict_for(const std::vector<int32_t>& tokens,
                               const std::vector<MMContentKey>& mm, int64_t n_entries) {
    if (!enabled_ || n_entries <= 0 || block_size_ <= 0) return 0;
    const std::vector<BlockHash> hs = chain_all(tokens, mm, (int64_t)tokens.size() / block_size_);
    const uint64_t now = rad_mono_ns();
    /* Deepest first, as a lookup leaves a chain: its first block ends most recent. */
    for (size_t b = hs.size(); b-- > 0;) touch(hs[b], now);
    return evict_lru(n_entries);
}

bool PrefixCache::has_checkpoint(const BlockHash& prefix) const {
    auto it = ck_by_prefix_.find(prefix);
    return it != ck_by_prefix_.end() && it->second.valid && it->second.slot >= 0;
}

BlockHash PrefixCache::prefix_key(const std::vector<int32_t>& tokens,
                                  const std::vector<MMContentKey>& mm, int64_t pos) const {
    BlockHash h{};
    if (block_size_ <= 0 || pos <= 0) return h;
    const int64_t n = std::min(pos, (int64_t)tokens.size()) / block_size_;
    for (int64_t b = 0; b < n; ++b)
        h = chain_block_hash(h, tokens.data() + b * block_size_, (int32_t)block_size_,
                             mm.data(), (int32_t)mm.size(), b * block_size_);
    return h;
}

void PrefixCache::take_over(uint64_t session, const std::vector<BlockHash>& hs,
                            int64_t upto, uint64_t now) const {
    if (block_size_ <= 0 || upto <= 0 || hs.empty() || ck_positions_.empty()) return;
    const int64_t max_pos = std::min(upto, (int64_t)hs.size() * block_size_);
    /* Only the snapshot whose key is the chain hash at its position is on this chain; probe the
     * positions that hold snapshots instead of walking every snapshot of every session. */
    for (auto pit = ck_positions_.begin(); pit != ck_positions_.upper_bound(max_pos); ++pit) {
        const int64_t pos = pit->first;
        if (pos <= 0 || pos % block_size_ != 0) continue;
        auto it = ck_by_prefix_.find(hs[(size_t)(pos / block_size_ - 1)]);
        if (it == ck_by_prefix_.end()) continue;
        Ckpt& c = it->second;
        if (c.doomed || c.session == session || c.pos != pos) continue;
        auto old = ck_by_session_.find(c.session);
        if (old != ck_by_session_.end()) {
            old->second.erase(std::remove(old->second.begin(), old->second.end(), it->first),
                              old->second.end());
            if (old->second.empty()) ck_by_session_.erase(old);
        }
        c.session = session;
        c.used_ns = now;
        ck_by_session_[session].push_back(it->first);
    }
}

void PrefixCache::stamp_chain(const std::vector<BlockHash>& hs, int64_t upto,
                              uint64_t now) const {
    if (block_size_ <= 0 || upto <= 0 || hs.empty() || ck_positions_.empty()) return;
    const int64_t max_pos = std::min(upto, (int64_t)hs.size() * block_size_);
    Ckpt* deepest = nullptr;
    for (auto pit = ck_positions_.begin(); pit != ck_positions_.upper_bound(max_pos); ++pit) {
        const int64_t pos = pit->first;
        if (pos <= 0 || pos % block_size_ != 0) continue;
        auto it = ck_by_prefix_.find(hs[(size_t)(pos / block_size_ - 1)]);
        if (it == ck_by_prefix_.end()) continue;
        Ckpt& c = it->second;
        if (c.doomed || !c.valid || c.pos != pos) continue;
        /* Keep every ancestor checkpoint on the active chain fresh for wall-clock TTL expiry
         * without lifting non-tip ladder steps above waiting sessions' tip checkpoints in LRU. */
        c.used_ns = now;
        deepest = &c;
    }
    if (deepest) deepest->used = ++clock_;
}


/* ------------------------------------------------------------------ idle session tiers */

std::vector<BlockHash> PrefixCache::restorable_from(const std::vector<int32_t>& tokens,
                                                    const std::vector<MMContentKey>& mm,
                                                    int64_t fit, bool* cut) const {
    std::vector<BlockHash> out;
    if (cut) *cut = false;
    if (!enabled_ || !tiers_ || tokens.empty()) return out;

    /* Only blocks a hit can use: one token must remain, so a prompt ending on a block boundary
     * never reuses its last block (lookup backs off by one). */
    const int64_t n_full = ((int64_t)tokens.size() - 1) / block_size_;
    std::vector<BlockHash> hs = chain_all(tokens, mm, n_full);

    /* Walk as lookup does, past where it stopped, and collect every off-device block on the
     * chain, not just the first run. Stopping at the first gap would make the hit length depend on
     * how far the maintenance pass had got; the scheduler chunks the rest of the prefill against
     * that length, and greedy output is tie-level sensitive to the GEMM shapes (§19). Restoring
     * the whole chain makes the hit length a function of the prompt. */
    int64_t matched = 0;
    for (; matched < n_full; ++matched) {
        auto it = map_.find(hs[(size_t)matched]);
        if (it == map_.end()) break;
        if (!same_tokens(it->second, tokens.data() + matched * block_size_)) break;
    }
    std::vector<int64_t> at;     /* each entry's block on the chain */
    tiers_->filter_off_device(hs.data(), matched, &out, &at);
    if (out.empty() || (int64_t)out.size() <= fit) return out;

    /* Restored up to `fit`, the hit ends at the first entry left behind. */
    if (cut) *cut = true;
    int64_t keep = std::max<int64_t>(0, fit);
    if (has_linear_) {
        const auto best = deepest_ckpt(hs, at[(size_t)keep] * block_size_);
        const int64_t upto = best == ck_by_prefix_.end() ? 0 : best->second.pos / block_size_;
        keep = std::lower_bound(at.begin(), at.begin() + keep, upto) - at.begin();
    }
    const int64_t dropped = (int64_t)out.size() - keep;
    if (dropped > 0 && dropped * 2 >= (int64_t)out.size()) {
        RAD_WARN("prefix cache: restore of %zu entries cut to %lld: the pool holds %lld of them, "
                 "so the hit ends at token %lld", out.size(), (long long)keep,
                 (long long)std::max<int64_t>(0, fit), (long long)(at[(size_t)keep] * block_size_));
    } else {
        RAD_DEBUG("prefix cache: restore of %zu entries cut to %lld: the pool holds %lld of them, "
                  "and the hit ends at token %lld", out.size(), (long long)keep,
                  (long long)std::max<int64_t>(0, fit), (long long)(at[(size_t)keep] * block_size_));
    }
    out.resize((size_t)keep);
    return out;
}

int64_t PrefixCache::restore_room() const {
    if (!kv_ || groups_.empty()) return 0;
    int64_t room = INT64_MAX;
    for (size_t i = 0; i < groups_.size(); ++i)
        room = std::min(room, (kv_->total_blocks(groups_[i]) - kv_->held_blocks(groups_[i])) /
                                  std::max<int32_t>(per_[i], 1));
    return std::max<int64_t>(0, room);
}

int64_t PrefixCache::trim_for(const std::vector<int32_t>& tokens,
                              const std::vector<MMContentKey>& mm, int64_t n_entries) {
    /* Without a host tier a trim erases, and making room for a restore must lose nothing. */
    if (!enabled_ || n_entries <= 0 || !tiers_ || !tiers_->host_on()) return 0;
    const std::vector<BlockHash> hs = chain_all(tokens, mm, (int64_t)tokens.size() / block_size_);
    std::unordered_set<BlockHash, BlockHashHash> spare(hs.begin(), hs.end());
    for (const auto& h : held_) spare.insert(h.first);
    return trim_sparing(n_entries, &spare, /*lossless=*/true);
}

void PrefixCache::drop_offdevice(const BlockHash& key) {
    auto it = map_.find(key);
    if (it == map_.end()) return;
    /* No release_block: the ids name blocks the pool has reassigned (see the declaration). */
    if (it->second.in_lru) lru_.erase(it->second.lru);
    map_.erase(it);
    ++stats_.evictions;
    ++stats_.drop[kDropHost][kDropPressure];
    /* A snapshot under the same key stays: no lookup reaches it past the missing block, and
     * retention or expiry retires it via retire_ckpt. It cannot be retired here because the tiers
     * call this holding their lock; sweep_dead retires it at the next step. */
    dead_pending_ = true;
}

void PrefixCache::begin_step() {
    handed_.clear();
    reserved_.clear();
    retire_doomed();
    if (!enabled_ || !has_linear_ || !tiers_ || block_size_ <= 0) return;
    /* Continue an in-flight incremental sweep with a bounded per-step hash budget so the step
     * loop never stalls for seconds on a full host tier. */
    if (dead_root_.phase != DeadRootState::Phase::Idle || dead_root_pos_ < dead_roots_.size()) {
        (void)sweep_dead_budget(kDeadSweepStepBudget);
        return;
    }
    if (dead_pending_) {
        const uint64_t now = rad_mono_ns();
        if (now - dead_swept_ns_ >= dead_interval_ns_) {
            dead_swept_ns_ = now;
            dead_pending_ = false;
            tiers_->session_roots(&dead_roots_);
            dead_root_pos_ = 0;
            dead_root_.reset();
            dead_pass_freed_ = 0;
            dead_pass_deferred_ = false;
            (void)sweep_dead_budget(kDeadSweepStepBudget);
        }
    }
}

int64_t PrefixCache::sweep_dead() {
    dead_pending_ = false;
    dead_roots_.clear();
    dead_root_pos_ = 0;
    dead_root_.reset();
    if (!enabled_ || !has_linear_ || !tiers_ || block_size_ <= 0) return 0;
    tiers_->session_roots(&dead_roots_);
    dead_pass_freed_ = 0;
    dead_pass_deferred_ = false;
    return sweep_dead_budget(0);
}

int64_t PrefixCache::sweep_dead_budget(int64_t hash_budget) {
    if (!enabled_ || !has_linear_ || !tiers_ || block_size_ <= 0) {
        dead_roots_.clear();
        dead_root_pos_ = 0;
        dead_root_.reset();
        return 0;
    }
    auto entry_pinned = [&](const BlockHash& h, const Entry& e) -> bool {
        return held_.count(h) > 0 || handed(h) || reserved(h) ||
               (e.in_lru && shared_with_live(e)) ||
               (!e.in_lru && !tiers_->resident_off_device(h));
    };
    DeadRootState& st = dead_root_;
    auto mark_prefix = [&](const std::vector<BlockHash>& ch, int64_t last_idx) {
        for (int64_t i = last_idx; i >= static_cast<int64_t>(st.min_resume); --i) {
            auto it = st.owners.find(ch[static_cast<size_t>(i)]);
            if (it == st.owners.end() || it->second > 0) break;
            it->second = 2;
        }
    };

    int64_t gone = 0;
    int64_t hashes_done = 0;
    std::vector<BlockHash> chain;

    /* Because block hashes are prefix-chained from block 0, two sessions can share a block if and
     * only if they share a root. Stepping one root at a time across stateful phases bounds step
     * latency even when many long sessions share a common system-prompt root. */
    while (st.phase != DeadRootState::Phase::Idle || dead_root_pos_ < dead_roots_.size()) {
        if (hash_budget > 0 && hashes_done >= hash_budget) break;

        if (st.phase == DeadRootState::Phase::Idle) {
            const BlockHash root = dead_roots_[dead_root_pos_++];
            st.reset();
            tiers_->session_ids_with_root(root, &st.sids);
            if (st.sids.empty()) {
                ++hashes_done;
                continue;
            }
            st.start_ns = rad_mono_ns();
            st.pos = 0;
            st.phase = DeadRootState::Phase::Scan;
            continue;
        }

        if (st.phase == DeadRootState::Phase::Scan) {
            while (st.pos < st.sids.size()) {
                const uint64_t sid = st.sids[st.pos++];
                if (!tiers_->session_chain(sid, &chain) || chain.empty()) {
                    ++hashes_done;
                    if (hash_budget > 0 && hashes_done >= hash_budget) break;
                    continue;
                }
                size_t reach = 0;
                while (reach < chain.size() && map_.count(chain[reach])) ++reach;
                hashes_done += static_cast<int64_t>(reach + 1);
                if (reach == chain.size()) {
                    auto ck = ck_by_prefix_.find(chain.back());
                    if (ck != ck_by_prefix_.end() && ck->second.valid && ck->second.slot >= 0 &&
                        ck->second.pos == static_cast<int64_t>(chain.size()) * block_size_) {
                        if (hash_budget > 0 && hashes_done >= hash_budget) break;
                        continue;
                    }
                }
                int64_t resume = 0;
                if (!ck_by_prefix_.empty()) {
                    for (size_t i = 0; i < reach; ++i) {
                        auto ck = ck_by_prefix_.find(chain[i]);
                        if (ck != ck_by_prefix_.end() && ck->second.valid &&
                            ck->second.slot >= 0 &&
                            ck->second.pos == static_cast<int64_t>(i + 1) * block_size_)
                            resume = static_cast<int64_t>(i + 1);
                    }
                }
                for (size_t i = static_cast<size_t>(resume); i < reach; ++i)
                    st.owners.emplace(chain[i], 0);
                st.min_resume = std::min(st.min_resume, static_cast<size_t>(resume));
                st.damaged.push_back({ sid, chain, static_cast<int64_t>(reach), resume, false });
                st.damaged_need.emplace(sid, static_cast<size_t>(resume));
                if (hash_budget > 0 && hashes_done >= hash_budget) break;
            }
            if (st.pos >= st.sids.size()) {
                if (st.damaged.empty()) {
                    st.reset();
                } else if (st.owners.empty()) {
                    st.pos = 0;
                    st.phase = DeadRootState::Phase::ReclaimA;
                } else {
                    st.pos = 0;
                    st.phase = DeadRootState::Phase::MarkOwners;
                }
            }
            continue;
        }

        if (st.phase == DeadRootState::Phase::MarkOwners) {
            while (st.pos < st.sids.size()) {
                const uint64_t sid = st.sids[st.pos++];
                if (!tiers_->session_chain(sid, &chain)) {
                    ++hashes_done;
                    if (hash_budget > 0 && hashes_done >= hash_budget) break;
                    continue;
                }
                size_t limit = chain.size();
                auto dit = st.damaged_need.find(sid);
                if (dit != st.damaged_need.end()) limit = std::min(limit, dit->second);
                for (size_t i = st.min_resume; i < limit; ++i) {
                    auto it = st.owners.find(chain[i]);
                    if (it != st.owners.end()) it->second = 1;
                }
                hashes_done += limit > st.min_resume
                                   ? static_cast<int64_t>(limit - st.min_resume)
                                   : 1;
                if (hash_budget > 0 && hashes_done >= hash_budget) break;
            }
            if (st.pos >= st.sids.size()) {
                st.pos = 0;
                st.phase = DeadRootState::Phase::ReclaimA;
            }
            continue;
        }

        if (st.phase == DeadRootState::Phase::ReclaimA) {
            /* Sub-pass A: retire/reclaim past-reach entries and mark all pinned/anchored prefixes
             * across every damaged row before reclaiming any [resume, reach) blocks so no sibling
             * damaged row can erase a block under another row's pin or drop_rooted a row with a
             * deferred tail. */
            while (st.pos < st.damaged.size()) {
                DeadDamagedRow& row = st.damaged[st.pos++];
                const int64_t n = static_cast<int64_t>(row.chain.size());
                const int64_t reach = row.reach;
                const int64_t resume = row.resume;
                int64_t row_work = 1;
                if (!ck_by_prefix_.empty()) {
                    for (int64_t i = reach; i < n; ++i) {
                        ++row_work;
                        const BlockHash& h = row.chain[static_cast<size_t>(i)];
                        auto ck = ck_by_prefix_.find(h);
                        if (ck == ck_by_prefix_.end() || !ck->second.valid ||
                            ck->second.slot < 0 || ck->second.pos != (i + 1) * block_size_)
                            continue;
                        if (held_.count(h) > 0 || handed(h) || reserved(h) ||
                            kv_->has_sequence(ck->second.session) ||
                            (st.yielded && ck->second.used_ns >= st.start_ns)) {
                            row.deferred_past_reach = true;
                            continue;
                        }
                        const uint64_t session = ck->second.session;
                        retire_ckpt(ck);
                        unindex_ckpt(session, h);
                        ++stats_.ckpt_dead;
                        ++dead_pass_freed_;
                        ++st.root_ck_gone;
                    }
                }
                for (int64_t b = n - 1; b > reach; --b) {
                    ++row_work;
                    const BlockHash& h = row.chain[static_cast<size_t>(b)];
                    auto it = map_.find(h);
                    if (it == map_.end()) continue;
                    if (entry_pinned(h, it->second) ||
                        (st.yielded && it->second.used_ns >= st.start_ns)) {
                        row.deferred_past_reach = true;
                        continue;
                    }
                    Entry& e = it->second;
                    ++stats_.drop[e.in_lru ? kDropVram : kDropHost][kDropDead];
                    if (e.in_lru) {
                        lru_.erase(e.lru);
                        e.in_lru = false;
                        release_blocks(e);
                    }
                    tiers_->forget(h);
                    map_.erase(it);
                    ++stats_.dead;
                    ++dead_pass_freed_;
                    ++st.root_gone;
                    ++gone;
                }
                if (row.deferred_past_reach && reach > 0 && resume == 0)
                    mark_prefix(row.chain, 0);
                for (int64_t b = reach; b > resume;) {
                    --b;
                    ++row_work;
                    const BlockHash& h = row.chain[static_cast<size_t>(b)];
                    auto oit = st.owners.find(h);
                    if (oit != st.owners.end() && oit->second == 1) break;
                    if (!ck_by_prefix_.empty()) {
                        auto ck = ck_by_prefix_.find(h);
                        if (ck != ck_by_prefix_.end() && ck->second.valid &&
                            ck->second.slot >= 0 && ck->second.pos == (b + 1) * block_size_) {
                            mark_prefix(row.chain, b);
                            break;
                        }
                    }
                    auto it = map_.find(h);
                    if (it != map_.end() &&
                        (entry_pinned(h, it->second) ||
                         (st.yielded && it->second.used_ns >= st.start_ns))) {
                        mark_prefix(row.chain, b);
                        break;
                    }
                }
                hashes_done += row_work;
                if (hash_budget > 0 && hashes_done >= hash_budget) break;
            }
            if (st.pos >= st.damaged.size()) {
                st.pos = 0;
                st.phase = DeadRootState::Phase::ReclaimB;
            }
            continue;
        }

        if (st.phase == DeadRootState::Phase::ReclaimB) {
            /* Sub-pass B: reclaim unowned, unpinned [resume, reach) blocks and cut/re-arm rows.
             * Blocks touched or inserted since st.start_ns are skipped across incremental steps. */
            while (st.pos < st.damaged.size()) {
                const DeadDamagedRow& row = st.damaged[st.pos++];
                const int64_t n = static_cast<int64_t>(row.chain.size());
                const int64_t reach = row.reach;
                const int64_t resume = row.resume;
                int64_t row_work = 1;
                bool deferred_in_reach = false;
                for (int64_t b = reach; b > resume;) {
                    --b;
                    ++row_work;
                    const BlockHash& h = row.chain[static_cast<size_t>(b)];
                    auto oit = st.owners.find(h);
                    if (oit != st.owners.end() && oit->second == 1) break;
                    if (!ck_by_prefix_.empty()) {
                        auto ck = ck_by_prefix_.find(h);
                        if (ck != ck_by_prefix_.end() && ck->second.valid &&
                            ck->second.slot >= 0 && ck->second.pos == (b + 1) * block_size_) {
                            deferred_in_reach = true;
                            break;
                        }
                    }
                    auto it = map_.find(h);
                    if (it == map_.end()) continue;
                    Entry& e = it->second;
                    if (entry_pinned(h, e) || (st.yielded && e.used_ns >= st.start_ns)) {
                        deferred_in_reach = true;
                        break;
                    }
                    if (oit != st.owners.end() && oit->second > 0) {
                        if (oit->second > 1) deferred_in_reach = true;
                        break;
                    }
                    ++stats_.drop[e.in_lru ? kDropVram : kDropHost][kDropDead];
                    if (e.in_lru) {
                        lru_.erase(e.lru);
                        e.in_lru = false;
                        release_blocks(e);
                    }
                    tiers_->forget(h);
                    map_.erase(it);
                    ++stats_.dead;
                    ++dead_pass_freed_;
                    ++st.root_gone;
                    ++gone;
                }
                if (st.yielded && !row.deferred_past_reach && !deferred_in_reach && resume < n) {
                    std::vector<BlockHash> cur;
                    if (!tiers_->session_chain(row.id, &cur) || cur.size() != row.chain.size() ||
                        (reach < n && map_.find(row.chain[static_cast<size_t>(reach)]) != map_.end()))
                        deferred_in_reach = true;
                }
                if (row.deferred_past_reach || deferred_in_reach) dead_pass_deferred_ = true;
                if (!row.deferred_past_reach && !deferred_in_reach && resume < n) {
                    tiers_->cut_session(row.id, resume, resume * block_size_);
                }
                hashes_done += row_work;
                if (hash_budget > 0 && hashes_done >= hash_budget) break;
            }
            if (st.pos >= st.damaged.size()) {
                if (st.root_gone || st.root_ck_gone)
                    RAD_DEBUG("prefix cache: %lld entr%s and %lld snapshot(s) nothing could hit "
                              "given up",
                              (long long)st.root_gone, st.root_gone == 1 ? "y" : "ies",
                              (long long)st.root_ck_gone);
                st.reset();
            }
            continue;
        }
    }

    if (st.phase != DeadRootState::Phase::Idle) {
        st.yielded = true;
    } else if (dead_root_pos_ >= dead_roots_.size()) {
        dead_roots_.clear();
        dead_root_pos_ = 0;
        if (dead_pass_deferred_) dead_pending_ = true;
        if (dead_pass_freed_ > 0) dead_interval_ns_ = kDeadSweepMinNs;
        else dead_interval_ns_ = std::min<uint64_t>(dead_interval_ns_ * 2, kDeadSweepMaxNs);
        dead_swept_ns_ = rad_mono_ns();
    }
    return gone;
}

int PrefixCache::rebind(const BlockHash& key, const std::vector<int32_t>& blocks) {
    auto it = map_.find(key);
    if (it == map_.end()) return RAD_E_NOTFOUND;
    if (blocks.size() != entry_groups_.size()) return RAD_E_SHAPE;
    for (int32_t b : blocks) if (b < 0) return RAD_E_INVAL;
    /* The reservation's reference becomes the cache's: KVManager::reserve_block left each block at
     * refcount one with no sequence attached, and the cache's release path frees it from now on.
     * No extra retain. */
    Entry& e = it->second;
    if (e.in_lru) release_blocks(e);
    e.blocks = blocks;
    for (size_t k = 0; k < entry_groups_.size(); ++k)
        kv_->cache_reserved_block(entry_groups_[k], blocks[k]);
    if (!e.in_lru) {
        /* A restore is a use: a request is about to hit it. */
        e.used_ns = rad_mono_ns();
        lru_.push_back(key);
        e.lru = std::prev(lru_.end());
        e.in_lru = true;
    }
    return RAD_OK;
}

bool PrefixCache::shared_with_live(const Entry& e) const {
    for (size_t k = 0; k < entry_groups_.size() && k < e.blocks.size(); ++k)
        if (kv_->block_refcount(entry_groups_[k], e.blocks[k]) > 1) return true;
    return false;
}

/* Token ids are compared too, so a hash collision is a miss rather than another conversation's
 * context. */
bool PrefixCache::same_tokens(const Entry& e, const int32_t* src) const {
    return (int64_t)e.tokens.size() == block_size_ &&
           std::memcmp(e.tokens.data(), src, (size_t)block_size_ * sizeof(int32_t)) == 0;
}

void PrefixCache::release_blocks(const Entry& e) {
    for (size_t k = 0; k < entry_groups_.size() && k < e.blocks.size(); ++k)
        kv_->release_block(entry_groups_[k], e.blocks[k]);
}

int64_t PrefixCache::evict_lru(int64_t n) {
    int64_t done = 0;
    /* One pass over the list as it was on entry. An entry a live sequence also holds is in use:
     * it moves to the back, stamped, so the list stays in clock order and the next call does not
     * walk the same shared run. */
    const uint64_t now = rad_mono_ns();
    std::vector<BlockHash> evicted;
    if (tiers_ && n > 0) evicted.reserve((size_t)std::min<int64_t>(n, (int64_t)lru_.size()));
    for (int64_t seen = (int64_t)lru_.size(); done < n && seen > 0 && !lru_.empty(); --seen) {
        const BlockHash h = lru_.front();
        auto it = map_.find(h);
        if (it == map_.end()) { lru_.pop_front(); continue; }
        Entry& e = it->second;
        if (shared_with_live(e)) {
            lru_.splice(lru_.end(), lru_, lru_.begin());
            e.used_ns = now;
            continue;
        }
        lru_.pop_front();
        e.in_lru = false;
        release_blocks(e);
        if (tiers_) {
            evicted.push_back(h);
            ++done;
            continue;
        }
        map_.erase(it);
        ++done;
        ++stats_.evictions;
        ++stats_.drop[kDropVram][kDropPressure];
        dead_pending_ = true;
    }
    if (!evicted.empty()) {
        std::vector<uint8_t> dropped;
        tiers_->drop_or_forget_batch(evicted.data(), evicted.size(), &dropped);
        for (size_t i = 0; i < evicted.size(); ++i) {
            if (dropped[i]) {
                ++stats_.drops;
                ++stats_.drop[kDropToHost][kDropPressure];
            } else {
                map_.erase(evicted[i]);
                ++stats_.evictions;
                ++stats_.drop[kDropVram][kDropPressure];
                dead_pending_ = true;
            }
        }
    }
    return done;
}

int64_t PrefixCache::trim(int64_t n_entries) { return trim_sparing(n_entries, nullptr); }

int64_t PrefixCache::trim_sparing(const std::vector<int32_t>& tokens,
                                  const std::vector<MMContentKey>& mm,
                                  int64_t n_tokens, int64_t n_entries) {
    if (!enabled_ || n_entries <= 0 || block_size_ <= 0) return 0;
    const int64_t lim = std::min<int64_t>(n_tokens, (int64_t)tokens.size());
    const int64_t n_full = lim > 0 ? lim / block_size_ : 0;
    if (n_full <= 0 && held_.empty()) return trim_sparing(n_entries, nullptr);
    std::unordered_set<BlockHash, BlockHashHash> spare;
    if (n_full > 0) {
        const std::vector<BlockHash> hs = chain_all(tokens, mm, n_full);
        spare.insert(hs.begin(), hs.end());
    }
    for (const auto& h : held_) spare.insert(h.first);
    return trim_sparing(n_entries, &spare, /*lossless=*/false);
}

int64_t PrefixCache::trim_sparing(int64_t n_entries,
                                  const std::unordered_set<BlockHash, BlockHashHash>* spare,
                                  bool lossless) {
    /* Tiers attached but off count as no tiers: no copy will ever land, so do not wait for one. */
    const bool keep = tiers_ && tiers_->host_on();
    const uint64_t now = rad_mono_ns();
    int64_t done = 0;
    /* Pass 0: drop host-backed entries (or evict directly without a host tier).
     * Pass 1 (only when !lossless and the host tier is active): if droppable entries fell short,
     * evict VRAM-only entries that the full host tier already refused (no_copy_coming), while
     * still sparing entries whose host copy is queued or in flight. */
    const int n_passes = (keep && demotable_ && !lossless) ? 2 : 1;
    const size_t chunk = (size_t)std::max<int64_t>(n_entries * 2, 256);
    std::vector<BlockHash> lru_keys, acted;
    std::vector<uint8_t> mask;
    for (int pass = 0; pass < n_passes && done < n_entries; ++pass) {
        const bool to_host = keep && demotable_ && pass == 0;
        const bool check_tiers = to_host || pass == 1;
        acted.clear();
        auto it = lru_.begin();
        int64_t seen = (int64_t)lru_.size();
        while (it != lru_.end() && done < n_entries && seen > 0) {
            const size_t take = (size_t)std::min<int64_t>(seen, (int64_t)chunk);
            size_t count = take;
            if (check_tiers) {
                lru_keys.clear();
                lru_keys.reserve(take);
                auto scan = it;
                for (size_t k = 0; k < take && scan != lru_.end(); ++k, ++scan)
                    lru_keys.push_back(*scan);
                count = lru_keys.size();
                if (to_host) tiers_->filter_droppable(lru_keys.data(), count, &mask);
                else         tiers_->filter_no_copy_coming(lru_keys.data(), count, &mask);
            }
            for (size_t k = 0; k < count && it != lru_.end() && done < n_entries && seen > 0;
                 ++k, --seen) {
                const BlockHash h = *it;
                auto m = map_.find(h);
                if (m == map_.end()) { it = lru_.erase(it); continue; }
                Entry& e = m->second;
                if (spare && spare->count(h)) { ++it; continue; }
                if (shared_with_live(e)) {
                    /* In use: to the back, as in evict_lru. */
                    auto next = std::next(it);
                    lru_.splice(lru_.end(), lru_, it);
                    e.used_ns = now;
                    it = next;
                    continue;
                }
                if (check_tiers && !mask[k]) { ++it; continue; }
                it = lru_.erase(it);
                e.in_lru = false;
                release_blocks(e);
                if (to_host) {
                    acted.push_back(h);
                    ++stats_.drops;
                    ++stats_.drop[kDropToHost][kDropReserve];
                } else {
                    if (tiers_) acted.push_back(h);
                    map_.erase(m);
                    ++stats_.evictions;
                    ++stats_.drop[kDropVram][kDropReserve];
                    dead_pending_ = true;
                }
                ++done;
            }
        }
        if (!acted.empty() && tiers_) {
            if (to_host) tiers_->drop_commit_batch(acted.data(), acted.size());
            else         tiers_->forget_batch(acted.data(), acted.size());
        }
    }
    return done;
}

int64_t PrefixCache::drop_clean(int64_t loan_goal) {
    if (!tiers_ || !kv_) return 0;
    drop_scratch_.clear();
    tiers_->take_clean(&drop_scratch_);
    const uint64_t frees = kv_->seq_frees();
    const bool recheck = frees != frees_seen_ || released_;
    if (recheck) {
        frees_seen_ = frees;
        released_ = false;
        for (const BlockHash& h : drop_wait_) {
            auto it = map_.find(h);
            if (it != map_.end()) it->second.drop_wait = false;
        }
        drop_scratch_.insert(drop_scratch_.end(), drop_wait_.begin(), drop_wait_.end());
        drop_wait_.clear();
    }
    int64_t n = 0;
    if (!drop_scratch_.empty()) {
        std::vector<uint8_t> drop_mask;
        tiers_->filter_droppable(drop_scratch_.data(), drop_scratch_.size(), &drop_mask);
        std::vector<BlockHash> committed;
        committed.reserve(drop_scratch_.size());
        for (size_t i = 0; i < drop_scratch_.size(); ++i) {
            if (!drop_mask[i]) continue;
            const BlockHash& h = drop_scratch_[i];
            auto it = map_.find(h);
            if (it == map_.end()) continue;
            Entry& e = it->second;
            if (!e.in_lru) continue;
            /* Skip held entries and blocks a running sequence also holds: dropping would free
             * nothing, and the next lookup would restore a second copy beside the one still in
             * VRAM. */
            if (held_.count(h) > 0 || shared_with_live(e)) {
                if (!e.drop_wait) { e.drop_wait = true; drop_wait_.push_back(h); }
                continue;
            }
            release_blocks(e);
            lru_.erase(e.lru);
            e.in_lru = false;
            ++stats_.drops;
            ++stats_.drop[kDropToHost][kDropReserve];
            committed.push_back(h);
            ++n;
        }
        if (!committed.empty()) tiers_->drop_commit_batch(committed.data(), committed.size());
    }
    return n + drop_stragglers(loan_goal, recheck);
}

/* drop_clean's second half: resident entries with no host copy coming that are stragglers inside
 * a loan of `loan_goal` tokens. One walk of the resident list, taken only while something is held
 * above a group's mark, and then when a sequence has freed blocks (`recheck`) or the marks have
 * moved since the last walk, a second or more ago. */
int64_t PrefixCache::drop_stragglers(int64_t loan_goal, bool recheck) {
    if (loan_goal <= 0 || !tiers_->host_on()) return 0;
    const size_t ng = entry_groups_.size();
    strag_mark_.assign(2 * ng, 0);
    bool any = false;
    for (size_t k = 0; k < ng; ++k) {
        const int32_t g = entry_groups_[k];
        const int64_t top = kv_->held_top_blocks(g);
        const int64_t mark = !kv_->lendable(g) ? INT64_MAX
                           : std::max(kv_->straggler_mark(g), kv_->live_blocks_at(g, loan_goal));
        strag_mark_[k] = mark;
        strag_mark_[ng + k] = top;
        any = any || top > mark;
    }
    if (!any) return 0;
    const uint64_t now = rad_mono_ns();
    if (!recheck && (strag_mark_ == strag_seen_ || now - strag_ns_ < 1000000000ull)) return 0;
    strag_seen_ = strag_mark_;
    strag_ns_ = now;

    std::vector<BlockHash> cands;
    for (const BlockHash& h : lru_) {
        auto m = map_.find(h);
        if (m == map_.end()) continue;
        Entry& e = m->second;
        bool above = false;
        for (size_t k = 0; k < ng && k < e.blocks.size(); ++k)
            above = above || e.blocks[k] >= strag_mark_[k];
        if (above && held_.count(h) == 0 && !shared_with_live(e)) cands.push_back(h);
    }
    if (cands.empty()) return 0;
    std::vector<uint8_t> mask;
    tiers_->filter_no_copy_coming(cands.data(), cands.size(), &mask);
    std::vector<BlockHash> forgotten;
    int64_t n = 0;
    for (size_t i = 0; i < cands.size(); ++i) {
        if (!mask[i]) continue;
        auto m = map_.find(cands[i]);
        if (m == map_.end() || !m->second.in_lru) continue;
        release_blocks(m->second);
        lru_.erase(m->second.lru);
        m->second.in_lru = false;
        forgotten.push_back(cands[i]);
        map_.erase(m);
        ++stats_.evictions;
        ++stats_.drop[kDropVram][kDropReserve];
        dead_pending_ = true;
        ++n;
    }
    if (!forgotten.empty()) tiers_->forget_batch(forgotten.data(), forgotten.size());
    return n;
}

/* The KV manager tracks how many cache-held blocks are at refcount one. One group only: the paged
 * groups share a token axis and an entry is blocks_per_entry() blocks in each, so summing groups
 * would multiply the answer. Off-device entries hold no blocks and count for nothing. */
int64_t PrefixCache::unshared_tokens() const {
    if (!kv_ || groups_.empty() || block_size_ <= 0 || per_.empty() || per_[0] <= 0) return 0;
    return kv_->cache_only_blocks(groups_[0]) * (block_size_ / per_[0]);
}

void PrefixCache::clear() {
    for (auto& kv : map_) {
        if (kv.second.in_lru) release_blocks(kv.second);
        if (tiers_) tiers_->forget(kv.first);
        ++stats_.evictions;
        ++stats_.drop[kv.second.in_lru ? kDropVram : kDropHost][kDropReset];
    }
    map_.clear();
    lru_.clear();
    drop_wait_.clear();
    dead_roots_.clear();
    dead_root_pos_ = 0;
    dead_root_.reset();
    dead_pending_ = false;

    std::vector<std::pair<uint64_t, BlockHash>> ckpts;
    ckpts.reserve(ck_by_prefix_.size());
    for (auto& kvp : ck_by_prefix_) {
        if (handed(kvp.first) || reserved(kvp.first)) {
            /* A live step is still reading or saving into this slot: keep the slot alive until
             * the step completes, but doom it so it can never be resurrected on a later publish
             * and is retired as soon as its pin clears (commit/abort or begin_step). */
            kvp.second.doomed = true;
            continue;
        }
        ckpts.emplace_back(kvp.second.session, kvp.first);
    }
    for (const auto& [sess, h] : ckpts) {
        auto it = ck_by_prefix_.find(h);
        if (it == ck_by_prefix_.end()) continue;
        retire_ckpt(it);
        ++stats_.ckpt_evictions;
        unindex_ckpt(sess, h);
    }
}

void PrefixCache::retire_doomed() {
    if (ck_by_prefix_.empty()) return;
    std::vector<std::pair<uint64_t, BlockHash>> doomed;
    for (const auto& kvp : ck_by_prefix_) {
        if (!kvp.second.doomed || handed(kvp.first) || reserved(kvp.first)) continue;
        doomed.emplace_back(kvp.second.session, kvp.first);
    }
    for (const auto& [sess, h] : doomed) {
        auto it = ck_by_prefix_.find(h);
        if (it == ck_by_prefix_.end()) continue;
        retire_ckpt(it);
        ++stats_.ckpt_evictions;
        unindex_ckpt(sess, h);
    }
}

int64_t PrefixCache::drop_vram() {
    if (!tiers_ || !tiers_->host_on() || !demotable_) {
        const int64_t n = size();
        clear();
        return n;
    }
    int64_t dropped = 0;
    for (const BlockHash& h : lru_) {
        auto it = map_.find(h);
        if (it == map_.end()) continue;
        Entry& e = it->second;
        e.in_lru = false;
        e.drop_wait = false;
        release_blocks(e);
        if (tiers_->droppable(h)) {
            tiers_->drop_commit(h);
            ++stats_.drops;
            ++stats_.drop[kDropToHost][kDropReset];
        } else {
            tiers_->forget(h);
            map_.erase(it);
            ++stats_.evictions;
            ++stats_.drop[kDropVram][kDropReset];
            dead_pending_ = true;
        }
        ++dropped;
    }
    lru_.clear();
    drop_wait_.clear();
    dead_roots_.clear();
    dead_root_pos_ = 0;
    dead_root_.reset();
    if (dead_pending_) (void)sweep_dead();
    /* Also retire any unpinned checkpoint whose prefix block is no longer in map_ (e.g. a
     * session whose root block had no host copy and was removed by IdleTiers::forget). */
    std::vector<std::pair<uint64_t, BlockHash>> orphaned;
    for (auto& kvp : ck_by_prefix_) {
        if (map_.count(kvp.first)) continue;
        if (handed(kvp.first) || reserved(kvp.first)) {
            kvp.second.doomed = true;
            continue;
        }
        orphaned.emplace_back(kvp.second.session, kvp.first);
    }
    for (const auto& [sess, h] : orphaned) {
        auto it = ck_by_prefix_.find(h);
        if (it == ck_by_prefix_.end()) continue;
        retire_ckpt(it);
        ++stats_.ckpt_evictions;
        unindex_ckpt(sess, h);
    }
    return dropped;
}

std::vector<BlockHash> PrefixCache::lru_order() const {
    return std::vector<BlockHash>(lru_.begin(), lru_.end());
}

/* ------------------------------------------------------------------ checkpoints */

int64_t PrefixCache::next_checkpoint_after(int64_t pos) const {
    if (interval_ <= 0) return -1;
    if (pos < 0) pos = 0;
    return (pos / interval_ + 1) * interval_;
}

std::vector<int64_t> PrefixCache::checkpoints(uint64_t session) const {
    std::vector<int64_t> out;
    auto it = ck_by_session_.find(session);
    if (it == ck_by_session_.end()) return out;
    for (const BlockHash& h : it->second) {
        auto e = ck_by_prefix_.find(h);
        if (e != ck_by_prefix_.end() && !e->second.doomed) out.push_back(e->second.pos);
    }
    std::sort(out.begin(), out.end());
    return out;
}

int64_t PrefixCache::retain(uint64_t session) {
    auto it = ck_by_session_.find(session);
    if (it == ck_by_session_.end()) return 0;

    std::vector<std::pair<int64_t, BlockHash>> all;
    std::vector<BlockHash> kept;
    for (const BlockHash& h : it->second) {
        auto e = ck_by_prefix_.find(h);
        if (e == ck_by_prefix_.end()) continue;
        all.push_back({e->second.pos, h});
    }
    std::sort(all.begin(), all.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<int64_t> pos;
    for (const auto& a : all) pos.push_back(a.first);
    std::vector<int64_t> keep;
    policy_->select(pos, &keep);
    /* A policy may return its keep set in any order; the lookup below needs it sorted. */
    std::sort(keep.begin(), keep.end());
    const uint64_t tip_made = all.empty() ? 0 : ck_by_prefix_.find(all.back().second)->second.made;

    int64_t freed = 0;
    for (const auto& a : all) {
        if (std::binary_search(keep.begin(), keep.end(), a.first)) { kept.push_back(a.second); continue; }
        /* Keep one handed out this step or reserved and not yet committed regardless of policy:
         * its admission restores from the slot ahead of the step, or the step's save lands in it. */
        if (handed(a.second) || reserved(a.second)) { kept.push_back(a.second); continue; }
        auto e = ck_by_prefix_.find(a.second);
        if (e == ck_by_prefix_.end()) continue;
        /* Keep slots pinned by an in-progress off-lock prefix-cache save so retention does not
         * drop snapshots whose memory cannot be reclaimed until the write finishes. */
        if (kv_ && kv_->checkpoint_pinned(e->second.slot)) { kept.push_back(a.second); continue; }
        /* And one a lookup resumed from since the session's tip was written. The policy places
         * its ladder from the tip, but a later turn that resumed below the tip has left this
         * chain there (a rewritten last message), and its next turn most likely resumes there
         * again. */
        if (e->second.resumed > tip_made) { kept.push_back(a.second); continue; }
        RAD_DEBUG("prefix cache: snapshot at %lld of session %llu released by retention '%s' "
                  "(unused for %.1f s)", (long long)e->second.pos,
                  (unsigned long long)e->second.session, policy_->name(),
                  idle_s(e->second.used_ns));
        retire_ckpt(e);
        ++freed;
        ++stats_.ckpt_evictions;
        ++stats_.ckpt_retired;
    }
    /* Erase an emptied session. Sessions are request ids, so otherwise the map grows by one key
     * per request that ever checkpointed, and reserve_checkpoint walks every key on each
     * allocation failure. */
    if (kept.empty()) { ck_by_session_.erase(it); return freed; }
    it->second = std::move(kept);
    return freed;
}

int PrefixCache::reserve_checkpoint(uint64_t session, int64_t pos, const BlockHash& prefix,
                                    int32_t* slot_out) {
    if (!enabled_ || !has_linear_) return RAD_E_UNSUPPORTED;
    if (!slot_out) return RAD_E_INVAL;
    /* The key is the chained hash of whole blocks, so `pos` must be on a block boundary. The
     * scheduler places checkpoints on its chunk quantum, a multiple of the block. */
    if (interval_ <= 0 || pos <= 0 || pos % block_size_ != 0) {
        RAD_ERR("checkpoint at %lld is not on a %lld-token block boundary, which the scheduler's "
                "chunk quantum rules out (spec §7.3)",
                (long long)pos, (long long)block_size_);
        return RAD_E_INVAL;
    }
    auto existing = ck_by_prefix_.find(prefix);
    if (existing != ck_by_prefix_.end()) {
        /* Another entry in this step already reserved this prefix, or a reset doomed it while a
         * live step still holds its slot: do not alias or revive the slot until it retires. */
        if (reserved(prefix) || existing->second.doomed) return RAD_E_STATE;
        /* Never overwrite a slot in-place while an off-lock prefix-cache save is reading it. */
        if (kv_->checkpoint_pinned(existing->second.slot)) {
            ++stats_.ckpt_refused;
            return RAD_E_FULL;
        }
        existing->second.used = ++clock_;
        existing->second.used_ns = rad_mono_ns();
        /* Another session's snapshot, this step's save target: retention run by a later
         * reservation in this step places its ladder from THAT session's tip and may not keep
         * this position. Held until the save is committed. */
        reserved_.push_back(prefix);
        *slot_out = existing->second.slot;
        return RAD_OK;
    }

    int32_t slot = -1;
    if (kv_->alloc_checkpoint(&slot) < 0) {
        /* Run retention over every session. Iterate a copy of the keys: retain() erases sessions
         * it empties. */
        std::vector<uint64_t> sessions;
        sessions.reserve(ck_by_session_.size());
        for (const auto& s : ck_by_session_) sessions.push_back(s.first);
        for (uint64_t s : sessions) retain(s);
        if (kv_->alloc_checkpoint(&slot) < 0) {
            /* Evict the least recently used snapshot, where a use is its reservation or a lookup
             * resuming from it, and never one handed out or reserved this step (its admission
             * restores from the slot ahead of the step; the save lands in it after). A tip gets
             * no protection beyond its recency: sessions are request ids, and a client that
             * rewrites its last message leaves one tip per turn that no later turn reaches, while
             * the anchor every turn resumes from is used each turn. */
            const Ckpt* victim = nullptr;
            for (const auto& kvp : ck_by_prefix_) {
                if (handed(kvp.first) || reserved(kvp.first) ||
                    kv_->checkpoint_pinned(kvp.second.slot))
                    continue;
                if (!victim || kvp.second.used < victim->used) victim = &kvp.second;
            }
            if (!victim) {
                ++stats_.ckpt_refused;
                RAD_DEBUG("prefix cache: no snapshot at %lld for session %llu: every one of the "
                          "%lld slots was handed out this step or awaits its save", (long long)pos,
                          (unsigned long long)session, (long long)ck_by_prefix_.size());
                return RAD_E_FULL;
            }
            RAD_DEBUG("prefix cache: store full, snapshot at %lld of session %llu (%s) evicted "
                      "as the least recently used, unused for %.1f s", (long long)victim->pos,
                      (unsigned long long)victim->session,
                      is_tip(*victim) ? "its tip" : "below its tip", idle_s(victim->used_ns));
            const BlockHash vh = victim->prefix;
            const uint64_t vs = victim->session;
            retire_ckpt(ck_by_prefix_.find(vh));
            ++stats_.ckpt_evictions;
            ++stats_.ckpt_lru;
            unindex_ckpt(vs, vh);
            if (kv_->alloc_checkpoint(&slot) < 0) { ++stats_.ckpt_refused; return RAD_E_FULL; }
        }
    }

    Ckpt c;
    c.session = session; c.pos = pos; c.prefix = prefix; c.slot = slot;
    c.used = c.made = ++clock_;
    c.used_ns = rad_mono_ns();
    ck_by_prefix_.emplace(prefix, c);
    ++ck_positions_[pos];
    ck_by_session_[session].push_back(prefix);
    /* A save target until committed: a lookup's take_over may index it under another session
     * before the save, where retention run by a later reservation in this step would weigh it by
     * that session's ladder. */
    reserved_.push_back(prefix);
    *slot_out = slot;
    return RAD_OK;
}

int PrefixCache::reserve_reply_checkpoint(uint64_t session, int64_t pos, const BlockHash& prefix,
                                          int32_t* slot_out) {
    /* The deepest snapshot below the reply's is the prompt's own. It counts as resumed from: ahead
     * of the reservation, which may evict the least recently used one, and again behind it, so that
     * retention, which now places its ladder from the reply's, keeps it until a newer tip. */
    auto use_own = [&] {
        const auto it = ck_by_session_.find(session);
        if (it == ck_by_session_.end()) return;
        Ckpt* own = nullptr;
        for (const BlockHash& h : it->second) {
            const auto e = ck_by_prefix_.find(h);
            if (e == ck_by_prefix_.end() || e->second.pos >= pos) continue;
            if (!own || e->second.pos > own->pos) own = &e->second;
        }
        if (!own) return;
        own->used = own->resumed = ++clock_;
        own->used_ns = rad_mono_ns();
    };
    use_own();
    const int rc = reserve_checkpoint(session, pos, prefix, slot_out);
    if (rc >= 0) use_own();
    return rc;
}

void PrefixCache::commit_checkpoint(const BlockHash& prefix) {
    /* The save has landed: the slot is a snapshot like any other from here. */
    reserved_.erase(std::remove(reserved_.begin(), reserved_.end(), prefix), reserved_.end());
    auto it = ck_by_prefix_.find(prefix);
    if (it == ck_by_prefix_.end()) return;
    /* A clear() or drop_vram() ran while the save was in flight: retire instead of publishing. */
    if (it->second.doomed) {
        if (!handed(prefix)) {
            const uint64_t session = it->second.session;
            retire_ckpt(it);
            ++stats_.ckpt_evictions;
            unindex_ckpt(session, prefix);
        }
        return;
    }
    /* One that lost its slot since the reservation holds nothing to serve. */
    if (it->second.slot < 0) return;
    it->second.valid = true;
    /* Tell the tiers (for the session view) only now that the slot holds this state. */
    if (tiers_) tiers_->note_snapshot(prefix, it->second.slot, it->second.pos);
}

void PrefixCache::abort_checkpoint(const BlockHash& prefix) {
    reserved_.erase(std::remove(reserved_.begin(), reserved_.end(), prefix), reserved_.end());
    auto it = ck_by_prefix_.find(prefix);
    if (it == ck_by_prefix_.end()) return;
    if (it->second.doomed) {
        if (!handed(prefix)) {
            const uint64_t session = it->second.session;
            retire_ckpt(it);
            ++stats_.ckpt_evictions;
            unindex_ckpt(session, prefix);
        }
        return;
    }
    if (it->second.valid) return;
    const uint64_t session = it->second.session;
    retire_ckpt(it);
    unindex_ckpt(session, prefix);
}


/* ------------------------------------------------------------------ the linear half of a session */

void PrefixCache::retire_ckpt(std::unordered_map<BlockHash, Ckpt, BlockHashHash>::iterator it,
                              bool free_slot) {
    if (it == ck_by_prefix_.end()) return;
    /* The tiers record the slot for the session view and must stop naming it before it is reused. */
    if (tiers_) tiers_->release_snapshot(it->first);
    if (free_slot && it->second.slot >= 0) kv_->free_checkpoint(it->second.slot);
    const auto pit = ck_positions_.find(it->second.pos);
    if (pit != ck_positions_.end() && --pit->second <= 0) ck_positions_.erase(pit);
    ck_by_prefix_.erase(it);
}

void PrefixCache::retire_ckpt_slot(int32_t slot, bool free_slot) {
    if (slot < 0) return;
    for (auto it = ck_by_prefix_.begin(); it != ck_by_prefix_.end(); ) {
        if (it->second.slot == slot) {
            auto cur = it++;
            unindex_ckpt(cur->second.session, cur->first);
            retire_ckpt(cur, free_slot);
        } else {
            ++it;
        }
    }
}

bool PrefixCache::is_tip(const Ckpt& c) const {
    auto s = ck_by_session_.find(c.session);
    if (s == ck_by_session_.end()) return false;
    for (const BlockHash& h : s->second) {
        auto e = ck_by_prefix_.find(h);
        if (e != ck_by_prefix_.end() && e->second.pos > c.pos) return false;
    }
    return true;
}

double PrefixCache::idle_s(uint64_t used_ns) {
    const uint64_t now = rad_mono_ns();
    return now > used_ns ? (double)(now - used_ns) * 1e-9 : 0.0;
}

void PrefixCache::unindex_ckpt(uint64_t session, const BlockHash& key) {
    auto sit = ck_by_session_.find(session);
    if (sit == ck_by_session_.end()) return;
    sit->second.erase(std::remove(sit->second.begin(), sit->second.end(), key), sit->second.end());
    if (sit->second.empty()) ck_by_session_.erase(sit);
}

void PrefixCache::hold(uint64_t req, const std::vector<int32_t>& tokens,
                       const std::vector<MMContentKey>& mm) {
    if (!enabled_ || !tiers_ || tokens.empty() || holds_.count(req)) return;
    const int64_t n_full = ((int64_t)tokens.size() - 1) / block_size_;
    const std::vector<BlockHash> hs = chain_all(tokens, mm, n_full);
    std::vector<BlockHash>& mine = holds_[req];
    for (int64_t b = 0; b < n_full; ++b) {
        auto it = map_.find(hs[(size_t)b]);
        if (it == map_.end()) break;
        if (!same_tokens(it->second, tokens.data() + b * block_size_)) break;
        mine.push_back(hs[(size_t)b]);
        ++held_[hs[(size_t)b]];
    }
}

void PrefixCache::release(uint64_t req) {
    auto it = holds_.find(req);
    if (it == holds_.end()) return;
    for (const BlockHash& h : it->second) {
        auto k = held_.find(h);
        if (k != held_.end() && --k->second <= 0) held_.erase(k);
    }
    holds_.erase(it);
    released_ = true;
}

/* ------------------------------------------------------------------ expiry */

int64_t PrefixCache::expire(uint64_t now_ns, uint64_t ttl_ns, bool keep_last, bool* stopped) {
    if (stopped) *stopped = false;
    if (!enabled_ || ttl_ns == 0 || now_ns <= ttl_ns) return 0;
    const uint64_t cutoff = now_ns - ttl_ns;
    int64_t n = 0;
    /* The last conversation is the unit to preserve: protect the entire block chain (and any
     * snapshots) of the newest session rather than counting root removals, so shared system
     * prompts cannot strip all non-root blocks of the surviving conversation. */
    std::unordered_set<BlockHash, BlockHashHash> keep_set;
    if (keep_last && tiers_) {
        std::vector<BlockHash> chain;
        if (tiers_->newest_session_chain(&chain))
            keep_set.insert(chain.begin(), chain.end());
    }
    bool hit_keep = false;
    auto is_protected = [&](const BlockHash& h) {
        if (!keep_last) return false;
        if (!keep_set.empty()) return keep_set.count(h) > 0;
        return map_.size() <= 1;
    };

    /* ---- in VRAM: the LRU is in clock order, so stop at the first entry kept. A block a running
     * sequence also holds stays allocated; that sequence republishes it when it ends. */
    std::vector<BlockHash> forgotten;
    for (auto lit = lru_.begin(); lit != lru_.end();) {
        const BlockHash h = *lit;
        auto it = map_.find(h);
        if (it == map_.end()) { lit = lru_.erase(lit); continue; }
        Entry& e = it->second;
        if (e.used_ns >= cutoff) break;
        if (is_protected(h)) {
            hit_keep = true;
            ++lit;
            continue;
        }
        lit = lru_.erase(lit);
        e.in_lru = false;
        release_blocks(e);
        /* The host copy goes with it: an expired entry is not demoted. */
        if (tiers_) forgotten.push_back(h);
        map_.erase(it);
        ++stats_.drop[kDropVram][kDropTtl];
        ++n;
    }
    if (tiers_ && !forgotten.empty()) tiers_->forget_batch(forgotten.data(), forgotten.size());

    /* ---- only in host memory: the tiers keep these in clock order too. */
    if (tiers_) {
        std::vector<BlockHash> keys;
        tiers_->expired(cutoff, (size_t)-1, &keys);
        forgotten.clear();
        for (const BlockHash& h : keys) {
            auto it = map_.find(h);
            if (it == map_.end() || it->second.in_lru) { forgotten.push_back(h); continue; }
            if (is_protected(h)) {
                hit_keep = true;
                continue;
            }
            forgotten.push_back(h);
            map_.erase(it);
            ++stats_.drop[kDropHost][kDropTtl];
            ++n;
        }
        if (!forgotten.empty()) tiers_->forget_batch(forgotten.data(), forgotten.size());
    }

    /* ---- snapshots: skip uncommitted reservations, ones handed out this step, ones a save
     * is pending on, and snapshots belonging to the preserved conversation. */
    std::vector<BlockHash> gone;
    for (const auto& kvp : ck_by_prefix_) {
        const Ckpt& c = kvp.second;
        if (!c.valid || handed(kvp.first) || reserved(kvp.first)) continue;
        if (!keep_set.empty() && keep_set.count(kvp.first) > 0) continue;
        auto e = map_.find(kvp.first);
        const uint64_t used = std::max(c.used_ns, e == map_.end() ? 0 : e->second.used_ns);
        if (used < cutoff) gone.push_back(kvp.first);
    }
    for (const BlockHash& h : gone) {
        auto it = ck_by_prefix_.find(h);
        const uint64_t session = it->second.session;
        retire_ckpt(it);
        unindex_ckpt(session, h);
    }
    if (hit_keep && stopped) *stopped = true;
    stats_.expired += n;
    stats_.ckpt_expired += (int64_t)gone.size();
    if (n > 0 || !gone.empty()) dead_pending_ = true;
    return n;
}

/* ------------------------------------------------------------------ release on request */

int PrefixCache::release_session(const std::string& label, uint64_t id, int64_t keep_tokens,
                                 SessionRelease* out) {
    if (!out) return RAD_E_INVAL;
    *out = SessionRelease{};
    if (!enabled_ || !tiers_ || block_size_ <= 0) return RAD_E_UNSUPPORTED;
    if (label.empty() && id == 0) return RAD_E_INVAL;
    if (keep_tokens < 0) return RAD_E_INVAL;

    std::vector<IdleTiers::SessionChain> rows;
    tiers_->find_sessions(label, id, &rows);
    if (rows.empty()) return RAD_E_NOTFOUND;
    std::vector<uint64_t> ids;
    for (const IdleTiers::SessionChain& r : rows) ids.push_back(r.id);

    /* A kept token keeps its whole block: the block holding it is what the next turn hits. */
    const int64_t keep_blocks = (keep_tokens + block_size_ - 1) / block_size_;
    int64_t entry_bytes = 0;
    for (int32_t g : entry_groups_) {
        const KVGroupPlan* p = kv_->plan(g);
        if (p) entry_bytes += p->bytes_per_block;
    }

    for (const IdleTiers::SessionChain& row : rows) {
        const int64_t n = (int64_t)row.chain.size();
        const int64_t shared = tiers_->shared_prefix_blocks(row.chain, ids);
        const int64_t floor = std::max(keep_blocks, shared);
        ++out->sessions;
        out->kept_tokens += std::min(keep_blocks, n) * block_size_;
        out->kept_shared += std::max<int64_t>(0, std::min(shared, n) - keep_blocks);

        /* Tip inwards, as expire() and the host tier's pressure do: what is left is still a
         * prefix a lookup reaches. `live_upto` is one past the deepest block a request kept:
         * the row is cut there, not at the kept prefix, so a later release reaches it. */
        int64_t live_upto = 0;
        for (int64_t b = n - 1; b >= floor; --b) {
            const BlockHash& h = row.chain[(size_t)b];
            auto it = map_.find(h);
            if (it != map_.end()) {
                Entry& e = it->second;
                /* A sequence reads it, or a waiting request restored it and holds it against
                 * drop_clean: releasing would free nothing and lose the entry under them. Its
                 * snapshot stays with it; that request most likely resumes from it. */
                if ((e.in_lru && shared_with_live(e)) || held_.count(h) > 0) {
                    ++out->kept_live;
                    if (live_upto == 0) live_upto = b + 1;
                    continue;
                }
                ++stats_.drop[e.in_lru ? kDropVram : kDropHost][kDropRelease];
                if (e.in_lru) {
                    lru_.erase(e.lru);
                    e.in_lru = false;
                    release_blocks(e);
                    out->device_bytes += entry_bytes;
                }
                /* The host copy goes with the entry (forget), so count it before. */
                if (tiers_->resident_off_device(h) || tiers_->droppable(h))
                    out->host_bytes += tiers_->entry_bytes();
                tiers_->forget(h);
                map_.erase(it);
                ++out->entries;
            }
            auto ck = ck_by_prefix_.find(h);
            if (ck != ck_by_prefix_.end() && ck->second.valid && !handed(h) && !reserved(h)) {
                const uint64_t session = ck->second.session;
                retire_ckpt(ck);
                unindex_ckpt(session, h);
                ++out->snapshots;
            }
        }
        const int64_t cut = std::min(n, std::max(keep_blocks, live_upto));
        tiers_->cut_session(row.id, cut, cut * block_size_);
    }
    out->tokens = out->entries * block_size_;
    stats_.released += out->entries;
    stats_.ckpt_released += out->snapshots;
    if (out->entries > 0 || out->snapshots > 0) dead_pending_ = true;
    return RAD_OK;
}
}  /* namespace rad */
