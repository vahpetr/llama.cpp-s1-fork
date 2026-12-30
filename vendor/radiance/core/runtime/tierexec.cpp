#include "runtime/tierexec.h"

#include "device/device.h"
#include "mem/parcel.h"
#include "rad_internal.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace rad {

TierExec::~TierExec() { close(); }

/* gather_rows and scatter_rows are resolved once here, at the width they are called at (`n` is the
 * per-group fragment in bytes). Nothing re-resolves on the maintenance path, so the kernel serving
 * a transfer cannot change in the middle of a batch. */
int TierExec::configure(Registry* reg, KVManager* kv, IdleTiers* tiers,
                        const std::vector<int32_t>& groups, int max_batch, int64_t max_copy,
                        int64_t max_chain, bool leader, int device, int64_t slot_off,
                        RadStream shared) {
    close();
    if (!reg || !kv || !tiers || groups.empty() || max_batch <= 0 || max_copy <= 0 ||
        max_chain <= 0)
        return RAD_E_INVAL;
    reg_ = reg; kv_ = kv; tiers_ = tiers; leader_ = leader; device_ = device;
    max_batch_ = max_batch; max_copy_ = max_copy; max_chain_ = max_chain;
    slot_off_ = slot_off;
    slot_bytes_    = tiers->entry_bytes();
    shared_        = shared;
    RAD_TRY(rad_dev_set(device_));

    for (int32_t g : groups) {
        const KVGroupPlan* p = kv->plan(g);
        if (!p || !p->paged()) continue;
        /* A streamed group's host mirror is its tier (docs/KV-STREAMING.md §4.1). */
        if (p->streamed()) continue;
        GroupInfo gi;
        gi.g = g;
        gi.n_layers = p->n_layers;
        gi.frag = p->layer_bytes_per_block();
        gi.layer_stride = p->layer_stride();
        gi.n_blocks = p->pool_blocks();
        gi.base = p->base;
        gi.replicated = p->replicated;
        if (p->zero) {
            gi.zero = true;
            gi_.push_back(gi);
            continue;
        }
        /* The kernel is picked on the fragment width (libr4d's byte-row pair needs n % 4 == 0).
         * An unsupported width fails here rather than at launch inside a batch. */
        Geometry q;
        q.set_s("dtype", "u8");
        q.set_i("n", gi.frag);
        q.set_i("M", max_batch);
        gi.gather  = reg->resolve("gather_rows",  q, RAD_DOMAIN_DEVICE);
        gi.scatter = reg->resolve("scatter_rows", q, RAD_DOMAIN_DEVICE);
        /* On the host backend "device" memory is host memory, so a host library's rows are the
         * device's, as Ctx takes them for a step's ops where no device kernel serves one
         * (Ctx::bind_ops). Without this a served engine there has no transfer at all, and
         * nothing built on it (the tiers, a handoff's parcel) can be tested without a card. */
        if ((!gi.gather || !gi.scatter) && device_is_host()) {
            gi.gather  = reg->resolve("gather_rows",  q, RAD_DOMAIN_HOST);
            gi.scatter = reg->resolve("scatter_rows", q, RAD_DOMAIN_HOST);
            host_rows_ = gi.gather && gi.scatter;
        }
        if (!gi.gather || !gi.scatter) {
            RAD_WARN("kv tiers: no device gather/scatter for group %d at a %lld-byte fragment, "
                     "so a finished conversation cannot leave VRAM. The tiers are off.",
                     (int)g, (long long)gi.frag);
            close();
            return RAD_E_UNSUPPORTED;
        }
        gi_.push_back(gi);
    }
    if (gi_.empty()) return RAD_E_UNSUPPORTED;
    /* The staging entry is the replicated groups first, then this rank's own, each in cached-group
     * order, so the two windows of the slot are each one contiguous run of the entry. */
    int64_t off = 0;
    for (GroupInfo& gi : gi_)
        if (gi.replicated && !gi.zero) { gi.off = off; off += gi.n_layers * gi.frag; }
    rep_bytes_ = off;
    for (GroupInfo& gi : gi_)
        if (!gi.replicated && !gi.zero) { gi.off = off; off += gi.n_layers * gi.frag; }
    own_bytes_ = off - rep_bytes_;
    /* Only a follower with an explicit zero declaration for every block can
     * take part without a local shard. The leader still owns the logical ids.
     * Do not treat omitted, streamed or invalid groups as zero declarations. */
    if (off == 0) {
        if (leader_ || slot_bytes_ <= 0 || gi_.size() != groups.size() ||
            !std::all_of(gi_.begin(), gi_.end(), [](const GroupInfo& g) { return g.zero; })) {
            close();
            return RAD_E_UNSUPPORTED;
        }
        enabled_ = true;
        report_ = "kv tier transfer: no local cache blocks on this follower";
        return RAD_OK;
    }
    entry_bytes_ = off;

    verify_ = std::getenv("RADIANCE_DEBUG_TIER_VERIFY") != nullptr;
    verify_rep_ = verify_ && !leader_ && rep_bytes_ > 0;

    /* Pre-allocate staging and index buffers at bring-up so VRAM is claimed before the card fills,
     * while leaving stream/event creation lazy in device_init() so no extra hardware queue slows
     * decode until a transfer actually runs. */
    if (const int brc = alloc_buffers(); brc != RAD_OK) {
        RAD_WARN("kv tiers: could not allocate transfer staging buffers (%s); the tiers are off.",
                 rad_strerror(brc));
        close();
        return brc;
    }

    /* A group whose blocks are shorter than an entry is listed once per block it holds there. */
    size_t n_groups = 0;
    for (size_t i = 0; i < gi_.size(); ++i) {
        bool seen = false;
        for (size_t j = 0; j < i && !seen; ++j) seen = gi_[j].g == gi_[i].g;
        if (!seen) ++n_groups;
    }
    const std::string blocks =
        n_groups != gi_.size() ? fmt(" in %zu blocks", gi_.size()) : std::string();
    char buf[400];
    std::snprintf(buf, sizeof buf,
                  "kv tier transfer: %zu paged group(s), %s an entry%s%s%s%s, batches of %d "
                  "through gather_rows/scatter_rows at u8",
                  n_groups, humanb(entry_bytes_).c_str(), blocks.c_str(),
                  rep_bytes_ > 0 ? " (" : "",
                  rep_bytes_ > 0 ? humanb(rep_bytes_).c_str() : "",
                  rep_bytes_ > 0 ? " of it replicated on every rank and held once a slot)" : "",
                  max_batch_);
    report_ = buf;
    enabled_ = true;
    return RAD_OK;
}

int TierExec::slot_layout(const std::vector<const KVManager*>& ranks,
                          const std::vector<int32_t>& groups, SlotLayout* out) {
    if (!out || ranks.empty()) return RAD_E_INVAL;
    for (const KVManager* kv : ranks) if (!kv) return RAD_E_INVAL;
    SlotLayout L;
    L.own_off.assign(ranks.size(), 0);
    L.own_bytes.assign(ranks.size(), 0);
    for (int32_t g : groups) {
        const KVGroupPlan* p0 = ranks[0]->plan(g);
        if (!p0 || !p0->paged()) continue;
        /* Skipped as in configure(), so the slot layout and the gather offsets agree. */
        if (p0->streamed()) continue;
        bool replicated = false;
        for (size_t i = 0; i < ranks.size(); ++i) {
            const KVGroupPlan* p = ranks[i]->plan(g);
            replicated = replicated || (p && p->replicated);
        }
        if (!replicated) {
            for (size_t i = 0; i < ranks.size(); ++i) {
                const KVGroupPlan* p = ranks[i]->plan(g);
                if (p && p->paged()) L.own_bytes[i] += p->bytes_per_block;
            }
            continue;
        }
        /* Every rank reads the one window back into its own pool, so the group must be the same
         * width everywhere, declared replicated everywhere and carved everywhere. */
        for (size_t i = 0; i < ranks.size(); ++i) {
            const KVGroupPlan* p = ranks[i]->plan(g);
            const char* why = !p || !p->paged()        ? "does not hold it as a paged group"
                              : p->zero                ? "declares it zero (rad_kv_group_zero)"
                              : !p->replicated         ? "does not declare it replicated"
                              : p->bytes_per_block != p0->bytes_per_block
                                                       ? "holds it at another width"
                                                       : nullptr;
            if (!why) continue;
            RAD_ERR("kv tiers: KV group '%s' is declared replicated (rad_kv_group_replicated) on "
                    "one rank, but rank %zu %s. A replicated group is held whole and alike on "
                    "every rank, since every rank restores it from the one copy a slot holds.",
                    p0->name.c_str(), i, why);
            return RAD_E_STATE;
        }
        L.rep_bytes += p0->bytes_per_block;
        if (std::find(L.replicated.begin(), L.replicated.end(), p0->name) == L.replicated.end())
            L.replicated.push_back(p0->name);
    }
    int64_t slot = L.rep_bytes;
    for (size_t i = 0; i < ranks.size(); ++i) {
        L.own_off[i] = slot;
        slot += L.own_bytes[i];
        L.entry_bytes = std::max(L.entry_bytes, L.rep_bytes + L.own_bytes[i]);
    }
    L.slot_bytes = slot;
    *out = std::move(L);
    return RAD_OK;
}

TierExec::Sizes TierExec::sizes(int64_t entry_bytes, int64_t max_ctx, int64_t block_size,
                                bool whole_copy) {
    Sizes s;
    if (entry_bytes <= 0) return s;
    /* 16 MiB of staging per rank, clamped to 64..4096 entries (rationale at the bringup call site).
     * A copy out is four batches; a restore is a whole chain as long as the longest context. */
    s.max_batch = (int)std::min<int64_t>(4096, std::max<int64_t>(64, (16ll << 20) / entry_bytes));
    s.max_copy  = kBatchesPerCopy * s.max_batch;
    const int64_t bs = std::max<int64_t>(1, block_size);
    s.max_chain = (std::max<int64_t>(1, max_ctx) + bs - 1) / bs + 1;
    if (whole_copy) s.max_copy = std::max(s.max_copy, s.max_chain);
    return s;
}

/* What alloc_buffers() allocates, each allocation rounded to the VRAM pool granule. */
int64_t TierExec::device_bytes(int64_t entry_bytes, int n_groups, const Sizes& s) {
    if (entry_bytes <= 0 || n_groups <= 0 || s.max_batch <= 0) return 0;
    const int64_t idx_n = (int64_t)n_groups * (s.max_copy + (int64_t)kRing * s.max_chain);
    return align_up((int64_t)s.max_batch * entry_bytes, (int64_t)RAD_ALIGN_POOL) +
           align_up(idx_n * (int64_t)sizeof(int32_t), (int64_t)RAD_ALIGN_POOL);
}

void TierExec::close() {
    /* Drain before freeing buffers the stream may still read. */
    if (stream_ && rad_stream_sync(stream_) < 0)
        fatal("refusing to free KV transfer buffers after an unsuccessful device fence");
    if (stream_ && own_stream_) rad_stream_destroy(stream_);
    stream_ = nullptr; shared_ = nullptr; own_stream_ = false;
    release_device();
    copy_out_ = false;
    gi_.clear();
    host_rows_ = false;
    order_.clear();
    verify_pending_.clear();
    entry_bytes_ = 0;
    rep_bytes_ = own_bytes_ = 0;
    verify_ = verify_rep_ = false;
    out_sum_.clear();
    rep_sum_.clear();
    enabled_ = false;
    leader_ = false;
    reg_ = nullptr; kv_ = nullptr; tiers_ = nullptr;
    report_.clear();
}

void TierExec::release_events() {
    for (int i = 0; i < kRing; ++i) {
        if (ring_ev_[i]) rad_event_destroy(ring_ev_[i]);
        ring_ev_[i] = nullptr;
        ring_used_[i] = false;
    }
    if (ev_compute_) { rad_event_destroy(ev_compute_); ev_compute_ = nullptr; }
    if (ev_copy_)    { rad_event_destroy(ev_copy_);    ev_copy_ = nullptr; }
    if (ev_restore_) { rad_event_destroy(ev_restore_); ev_restore_ = nullptr; }
}

void TierExec::release_device() {
    if (stage_)    { rad_dev_free(stage_, RAD_MEM_DEVICE); stage_ = nullptr; }
    if (idx_dev_)  { rad_dev_free(idx_dev_, RAD_MEM_DEVICE); idx_dev_ = nullptr; }
    if (idx_host_) { rad_dev_free(idx_host_, RAD_MEM_HOST_PINNED); idx_host_ = nullptr; }
    if (vrep_)     { rad_dev_free(vrep_, RAD_MEM_HOST_PINNED); vrep_ = nullptr; }
    release_events();
}

void TierExec::release_job_blocks(TierJob& j) {
    for (size_t k = 0; k < gi_.size() && k < j.blocks.size(); ++k)
        if (j.blocks[k] >= 0) kv_->release_block(gi_[k].g, j.blocks[k]);
    j.blocks.clear();
}

int TierExec::alloc_buffers() {
    if (stage_) return RAD_OK;
    RAD_TRY(rad_dev_set(device_));
    const int64_t ng = (int64_t)gi_.size();
    copy_idx_  = max_copy_;
    chain_idx_ = max_chain_;
    const int64_t idx_n = ng * (copy_idx_ + (int64_t)kRing * chain_idx_);
    stage_    = rad_dev_alloc((int64_t)max_batch_ * entry_bytes_, RAD_MEM_DEVICE);
    idx_dev_  = (int32_t*)rad_dev_alloc(idx_n * (int64_t)sizeof(int32_t), RAD_MEM_DEVICE);
    idx_host_ = (int32_t*)rad_dev_alloc(idx_n * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED);
    /* The verify scratch is a diagnostic's: without it the replicated groups go unchecked, and
     * the tiers run as they would without RADIANCE_DEBUG_TIER_VERIFY. */
    if (verify_rep_) {
        vrep_ = (char*)rad_dev_alloc(copy_idx_ * rep_bytes_, RAD_MEM_HOST_PINNED);
        if (!vrep_) {
            RAD_WARN("kv tiers: RADIANCE_DEBUG_TIER_VERIFY: no pinned host memory (%s) for this "
                     "rank's copy of the replicated groups, so they are not compared",
                     humanb(copy_idx_ * rep_bytes_).c_str());
            verify_rep_ = false;
        }
    }
    if (!stage_ || !idx_dev_ || !idx_host_) {
        release_device();
        return RAD_E_NOMEM;
    }
    return RAD_OK;
}

/* Builds the events and transfer stream on first use, never at bringup (same rule as
 * Ctx::lane_init()). Creating the extra hardware queue eagerly slows decode even when nothing ever
 * moves; staging VRAM and host index buffers are already pre-allocated in alloc_buffers(). */
int TierExec::device_init() {
    if (stream_) return RAD_OK;
    RAD_TRY(alloc_buffers());
    RAD_TRY(rad_dev_set(device_));
    bool ev = rad_event_create(&ev_compute_) == RAD_OK && rad_event_create(&ev_copy_) == RAD_OK &&
              rad_event_create(&ev_restore_) == RAD_OK;
    for (int i = 0; i < kRing && ev; ++i) ev = rad_event_create(&ring_ev_[i]) == RAD_OK;
    if (!ev) {
        release_events();
        return RAD_E_NOMEM;
    }
    /* Borrow the mover's maintenance stream if there is one; both move bytes nobody waits for,
     * and a fourth hardware queue costs about 13 ms per decode step. Never the step's own
     * stream, or a copy out would become a dependency of the next token. */
    if (shared_) {
        stream_ = shared_;
        own_stream_ = false;
    } else if (rad_stream_create(&stream_, /*high_priority=*/0) == RAD_OK) {
        own_stream_ = true;
    } else {
        stream_ = nullptr;
        release_events();
        return RAD_E_DEVICE;
    }
    return RAD_OK;
}

/* One (group, layer) launch. Staging rows are at stride entry_bytes_ from `stage_base` (the first
 * entry's slot), so each fragment lands inside its own contiguous staging entry. */
int TierExec::run_rows(const Resolved& r, bool scatter, const GroupInfo& gi, int64_t layer,
                       void* stage_base, const int32_t* d_idx, int64_t n_jobs) {
    RadTensor pool{};
    pool.dtype = RAD_U8;
    pool.rank = 2;
    pool.shape[0] = gi.n_blocks;  pool.shape[1] = gi.frag;
    pool.stride[0] = gi.frag;     pool.stride[1] = 1;
    pool.data = (char*)gi.base + layer * gi.layer_stride;

    RadTensor idx{};
    idx.dtype = RAD_I32; idx.rank = 1;
    idx.shape[0] = n_jobs; idx.stride[0] = 1;
    idx.data = (void*)d_idx;

    RadTensor pack{};
    pack.dtype = RAD_U8;
    pack.rank = 2;
    pack.shape[0] = n_jobs;      pack.shape[1] = gi.frag;
    pack.stride[0] = entry_bytes_;   /* one entry's stride, not one row's */
    pack.stride[1] = 1;
    pack.data = (char*)stage_base + gi.off + layer * gi.frag;

    RadTensor t3[3];
    if (scatter) { t3[0] = pack; t3[1] = idx; t3[2] = pool; }
    else         { t3[0] = pool; t3[1] = idx; t3[2] = pack; }

    /* Pass the resolved geometry, which carries the winning kernel's derived keys. Its M is the
     * band's upper bound; kernels take the row count from the operand extent. */
    RadArgs a{};
    a.t = t3; a.n_t = 3;
    a.p = r.geom.params(); a.n_p = r.geom.n_params();
    a.instance = r.instance;
    /* A host library's kernel runs here and now, not in stream order: everything queued ahead of
     * it (the copy that fills the staging it reads, the copy that still reads the staging it is
     * about to overwrite, the wait for the step that wrote the blocks) has to have run, as Ctx
     * joins the stream before a host op. What is queued after it follows by itself. */
    if (host_rows_) RAD_TRY(rad_stream_sync(stream_));
    return r.row->info->launch(&a, stream_);
}

/* ------------------------------------------------------------------ RADIANCE_DEBUG_TIER_VERIFY */

/* One sum over the entry as the slot holds it: the replicated window, then this rank's own. */
uint64_t TierExec::entry_sum(const char* slot) const {
    const uint64_t h = fnv1a64(slot, (size_t)rep_bytes_);
    return fnv1a64(slot + slot_off_, (size_t)own_bytes_, h);
}

void TierExec::verify_note(const BlockHash& key, const char* slot) {
    if (!verify_ || !leader_ || !slot) return;
    out_sum_[key] = entry_sum(slot);
}

void TierExec::verify_check(const BlockHash& key, const char* slot) {
    if (!verify_ || !leader_ || !slot) return;
    auto it = out_sum_.find(key);
    if (it == out_sum_.end()) return;               /* never went out through this process */
    const uint64_t back = entry_sum(slot);
    if (back == it->second) return;
    RAD_ERR("kv tiers: the attention blocks for %s came back different (%016llx out, %016llx in); "
            "the tier moved the wrong bytes",
            key.str().c_str(), (unsigned long long)it->second, (unsigned long long)back);
}

bool TierExec::take_replicated_sum(const BlockHash& key, uint64_t* sum) {
    auto it = rep_sum_.find(key);
    if (it == rep_sum_.end()) return false;
    if (sum) *sum = it->second;
    rep_sum_.erase(it);
    return true;
}

bool TierExec::verify_replicated(const TierJob& j, int rank, uint64_t follower_sum) {
    if (!verify_ || !leader_ || rep_bytes_ <= 0 || !tiers_ || j.host_slot < 0) return false;
    const char* slot = (const char*)tiers_->arena().at(j.host_slot);
    if (!slot) return false;
    ++st_.rep_checked;
    const uint64_t mine = fnv1a64(slot, (size_t)rep_bytes_);
    if (mine == follower_sum) return true;
    ++st_.rep_mismatch;
    RAD_ERR("kv tiers: the replicated groups of %s differ between rank 0 (%016llx) and rank %d "
            "(%016llx). The plugin declared them replicated (rad_kv_group_replicated) and rank %d "
            "holds other bytes; its restore would read rank 0's.",
            j.key.str().c_str(), (unsigned long long)mine, rank, (unsigned long long)follower_sum,
            rank);
    return false;
}

/* ------------------------------------------------------------------ helpers */

/* Like RAD_TRY, but the first failure is logged with the call it came from. A failing tier is
 * otherwise invisible: entries stay put and the server only gets slower. */
#define TIER_TRY(call, what)                                                                  \
    do { const int _s = (call);                                                               \
         if (_s != RAD_OK) { warn_once(what, _s); return _s; } } while (0)

void TierExec::warn_once(const char* what, int st) {
    if (warned_.exchange(true, std::memory_order_relaxed)) return;
    RAD_WARN("kv tiers: %s failed with %s. The entry stays where it was; this is said once, and "
             "the running failure count is in /sessions.", what, rad_strerror(st));
}

bool TierExec::blocks_backed(const std::vector<int32_t>& blocks, const char* what) {
    if (!kv_) return false;
    for (size_t k = 0; k < gi_.size(); ++k) {
        if (k >= blocks.size()) continue;          /* an absent group is the gather's -1 row */
        const int32_t b = blocks[k];
        if (b < 0 || gi_[k].zero) continue;
        const int64_t live = kv_->live_blocks(gi_[k].g);
        if (b < live) continue;
        if (warned_unbacked_.exchange(true, std::memory_order_relaxed)) return false;
        RAD_ERR("kv tier %s: block %d of group %d is at or past this rank's live mark of %lld, so "
                "it is lent to the expert slab and holds weights. The transfer is refused; the "
                "entry stays where it is.", what, (int)b, (int)gi_[k].g, (long long)live);
        return false;
    }
    return true;
}

int TierExec::copy_runs(const std::vector<TierJob*>& order, size_t first, int64_t n, bool out,
                        const HostArena* arena, const SliceMap* slice,
                        const P2PPush* p2p_out,
                        const P2PParcelArena* p2p_in, int p2p_rank) {
    if (!p2p_out && !p2p_in && (out || !slice)) {
        /* Route bulk host <-> staging transfers through SDMA (rad_memcpy_list_async with
         * RAD_COPY_YIELD) instead of 2048-block compute blits (rad_memcpy_2d_async), avoiding
         * compute CU starvation during host KV tiering while yielding to TP collectives. */
        copy_segs_.clear();
        auto push_seg = [&](const void* src, void* dst, int64_t bytes) {
            if (bytes <= 0) return;
            if (!copy_segs_.empty()) {
                RadCopySeg& prev = copy_segs_.back();
                if (static_cast<const char*>(prev.src) + prev.bytes == static_cast<const char*>(src) &&
                    static_cast<char*>(prev.dst) + prev.bytes == static_cast<char*>(dst)) {
                    prev.bytes += bytes;
                    return;
                }
            }
            copy_segs_.push_back(RadCopySeg{ src, dst, bytes });
        };

        for (int64_t k = 0; k < n; ++k) {
            const int32_t s0 = order[first + (size_t)k]->host_slot;
            char* host = arena ? (char*)arena->at(s0) : nullptr;
            if (!host) return RAD_E_STATE;
            char* dev = (char*)stage_ + k * entry_bytes_;
            if (out) {
                /* The replicated window is the leader's to write; a verifying follower keeps its
                 * own gather beside the copy only for tier writebacks (parcel exports are not
                 * hashed and may exceed max_copy_). */
                if (rep_bytes_ > 0 && leader_) push_seg(dev, host, rep_bytes_);
                if (verify_rep_ && vrep_ && tiers_ && arena == &tiers_->arena())
                    push_seg(dev, vrep_ + (int64_t)(first + (size_t)k) * rep_bytes_, rep_bytes_);
                if (own_bytes_ > 0) push_seg(dev + rep_bytes_, host + slot_off_, own_bytes_);
            } else {
                if (rep_bytes_ > 0) push_seg(host, dev, rep_bytes_);
                if (own_bytes_ > 0) push_seg(host + slot_off_, dev + rep_bytes_, own_bytes_);
            }
        }
        if (copy_segs_.empty()) return RAD_OK;
        return rad_memcpy_list_async(copy_segs_.data(), (int)copy_segs_.size(), RAD_COPY_YIELD,
                                     stream_);
    }

    int64_t k = 0;
    while (k < n) {
        const int32_t s0 = order[first + (size_t)k]->host_slot;
        int64_t run = 1;
        while (k + run < n && order[first + (size_t)(k + run)]->host_slot == s0 + run) ++run;
        char* dev = (char*)stage_ + k * entry_bytes_;
        int st = RAD_OK;
        if (out && p2p_out) {
            /* Direct GPU-to-GPU P2P posted-write push into each decode rank's VRAM slab. */
            for (const P2PPush::Target& t : p2p_out->targets) {
                if (!t.arena) return RAD_E_STATE;
                char* dst = (char*)t.arena->rank_at(t.dec_rank, s0);
                if (!dst) return RAD_E_STATE;
                if (t.groups.empty()) {
                    if (entry_bytes_ > 0)
                        st = rad_memcpy_async(dst, dev, run * entry_bytes_, stream_);
                } else {
                    for (const P2PPush::Group& g : t.groups) {
                        const int64_t width = g.slice_bytes > 0 ? g.slice_bytes : g.dec_layer_bytes;
                        if (width <= 0 || g.n_layers <= 0) continue;
                        for (int64_t l = 0; l < g.n_layers && st == RAD_OK; ++l) {
                            const int64_t src_off = g.pre_group_off + l * g.pre_layer_bytes +
                                                    g.pre_slice_off;
                            const int64_t dst_off = g.dec_group_off + l * g.dec_layer_bytes +
                                                    g.dec_slice_off;
                            st = rad_memcpy_2d_async(dst + dst_off, t.dec_entry_bytes,
                                                     dev + src_off, entry_bytes_,
                                                     width, run, stream_);
                        }
                        if (st != RAD_OK) break;
                    }
                }
                if (st != RAD_OK) break;
            }
        } else if (!out && p2p_in) {
            /* Local HBM VRAM-to-VRAM copy from this decode rank's P2P staging slab into stage_. */
            char* src = (char*)p2p_in->rank_at(p2p_rank, s0);
            if (!src) return RAD_E_STATE;
            if (entry_bytes_ > 0)
                st = rad_memcpy_async(dev, src, run * entry_bytes_, stream_);
        } else {
            char* host = arena ? (char*)arena->at(s0) : nullptr;
            if (!host) return RAD_E_STATE;
            /* Asymmetric TP restore (arbitrary M -> N parcel -> decode): copy this rank's
             * head sub-slices of every (group, layer) directly from the host slot into staging. */
            for (size_t gidx = 0; gidx < gi_.size() && st == RAD_OK; ++gidx) {
                const GroupInfo& gi = gi_[gidx];
                if (gi.zero) continue;
                const SliceMap::Group& sg = slice->groups[gidx];
                for (const SliceMap::Piece& pc : sg.pieces) {
                    if (pc.bytes <= 0) continue;
                    for (int64_t l = 0; l < gi.n_layers && st == RAD_OK; ++l) {
                        const int64_t src_off = pc.pre_group_off + l * pc.pre_layer_bytes +
                                                pc.pre_slice_off;
                        const int64_t dst_off = gi.off + l * gi.frag + pc.dec_slice_off;
                        st = rad_memcpy_2d_async(dev + dst_off, entry_bytes_,
                                                 host + src_off, slice->pre_slot_bytes,
                                                 pc.bytes, run, stream_);
                    }
                }
            }
        }
        if (st != RAD_OK) return st;
        k += run;
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ copy on idle */

int TierExec::issue_copy(std::vector<TierJob>& jobs, RadStream compute, HostArena* into,
                         const P2PPush* p2p_out, RadEvent compute_ev) {
    if (!enabled_ || jobs.empty()) return RAD_OK;
    // A normal prefix writeback has nothing to gather here. Parcel and
    // peer transfers require a real payload and keep their own checks.
    if (entry_bytes_ == 0) return (p2p_out || into) ? RAD_E_UNSUPPORTED : RAD_OK;
    if (p2p_out) {
        if (p2p_out->targets.empty()) return RAD_E_INVAL;
        for (const P2PPush::Target& t : p2p_out->targets)
            if (!t.arena || !t.arena->enabled()) return RAD_E_SHAPE;
    } else if (into && (!into->enabled() || into->slot_bytes() != slot_bytes_)) {
        return RAD_E_SHAPE;
    }
    TIER_TRY(rad_dev_set(device_), "selecting the rank device");
    TIER_TRY(device_init(), "building the transfer staging");
    /* Drain any still-active copy out before overwriting idx_host_, stage_, and ev_copy_. */
    if (copy_out_) {
        const int ws = wait_copy();
        if (ws < 0) return ws;
    }
    const int st = enqueue_copy(jobs, compute, into, p2p_out, compute_ev);
    /* Drain a partly enqueued copy before its host slots are freed by the report, or a queued
     * transfer would land on the slot's next owner. */
    if (st != RAD_OK) (void)rad_stream_sync(stream_);
    return st;
}

int TierExec::enqueue_copy(std::vector<TierJob>& jobs, RadStream compute, HostArena* into,
                           const P2PPush* p2p_out, RadEvent compute_ev) {
    const HostArena* arena = p2p_out ? nullptr : (into ? into : &tiers_->arena());
    order_.clear();
    for (TierJob& j : jobs) if (!j.blocks.empty()) order_.push_back(&j);
    const int64_t n = (int64_t)order_.size();
    if (n > copy_idx_) return RAD_E_INVAL;
    /* Check every id before any launch: a gather over an unbacked id faults the whole card. */
    for (TierJob* j : order_)
        if (!blocks_backed(j->blocks, p2p_out ? "P2P copy to decode" : "copy to host"))
            return RAD_E_STATE;

    /* Stream-ordered after everything given to compute, including the step that wrote these.
     * When `compute_ev` was pre-recorded on the step thread, wait on it directly so an async
     * export pump thread never touches the compute stream. */
    if (compute_ev) {
        TIER_TRY(rad_event_wait(stream_, compute_ev), "ordering the copy after the step");
    } else {
        TIER_TRY(rad_event_record(ev_compute_, compute), "ordering the copy after the step");
        TIER_TRY(rad_event_wait(stream_, ev_compute_), "ordering the copy after the step");
    }

    if (n > 0) {
        const int64_t ng = (int64_t)gi_.size();
        int32_t* h = idx_host_;                           /* the copy region */
        for (int64_t g = 0; g < ng; ++g)
            for (int64_t k = 0; k < n; ++k) {
                const std::vector<int32_t>& b = order_[(size_t)k]->blocks;
                h[g * n + k] = (size_t)g < b.size() ? b[(size_t)g] : -1;
            }
        TIER_TRY(rad_memcpy_async(idx_dev_, h, ng * n * (int64_t)sizeof(int32_t), stream_),
                 "the block-index upload");
        for (int64_t s = 0; s < n; s += max_batch_) {
            const int64_t c = std::min<int64_t>(max_batch_, n - s);
            for (size_t gidx = 0; gidx < gi_.size(); ++gidx) {
                const bool do_gather = p2p_out ? !gi_[gidx].zero : gathers(gi_[gidx]);
                for (int64_t l = 0; l < gi_[gidx].n_layers && do_gather; ++l)
                    TIER_TRY(run_rows(gi_[gidx].gather, /*scatter=*/false, gi_[gidx], l, stage_,
                                      idx_dev_ + (int64_t)gidx * n + s, c),
                             "the gather out of the pool");
            }
            TIER_TRY(copy_runs(order_, (size_t)s, c, /*out=*/true, arena, nullptr, p2p_out),
                     p2p_out ? "the P2P copy to decode VRAM" : "the copy to host memory");
        }
        st_.bytes_out += n * ((p2p_out || leader_) ? entry_bytes_ : own_bytes_);
    }

    TIER_TRY(rad_event_record(ev_copy_, stream_), "marking the copy");
    copy_out_ = true;
    ++st_.passes;
    st_.jobs += (int64_t)jobs.size();
    /* A parcel's slots are not the tiers': copy_state would hash the wrong arena. */
    if (verify_ && !into && !p2p_out) {
        int64_t ord = 0;
        for (const TierJob& j : jobs) {
            const bool moved = !j.blocks.empty();
            verify_pending_.push_back({j.key, moved ? j.host_slot : -1, moved ? ord : -1});
            if (moved) ++ord;
        }
    }
    return RAD_OK;
}

int TierExec::copy_state() {
    if (!copy_out_) return 1;
    (void)rad_dev_set(device_);
    const int q = rad_event_query(ev_copy_);
    if (q == 0) return 0;
    copy_out_ = false;
    if (q > 0 && verify_) {
        for (const VerifyNote& v : verify_pending_) {
            if (v.host_slot < 0) continue;
            if (leader_)
                verify_note(v.key, (const char*)tiers_->arena().at(v.host_slot));
            else if (verify_rep_ && vrep_ && v.ord >= 0)
                rep_sum_[v.key] = fnv1a64(vrep_ + v.ord * rep_bytes_, (size_t)rep_bytes_);
        }
    }
    verify_pending_.clear();
    if (q < 0) warn_once("the copy to host memory", q);
    return q > 0 ? 1 : q;
}

int TierExec::wait_copy() {
    if (!copy_out_) return 1;
    (void)rad_dev_set(device_);
    const int st = rad_event_sync(ev_copy_);
    if (st != RAD_OK) {
        warn_once("waiting for the copy to host memory", st);
        copy_out_ = false;
        verify_pending_.clear();
        return st;
    }
    return copy_state();
}

/* ------------------------------------------------------------------ restore */

int TierExec::quiesce() {
    if (!enabled_ || !stream_) return RAD_OK;
    RAD_TRY(rad_dev_set(device_));
    return rad_stream_sync(stream_);
}

int TierExec::quiesce_restore() {
    if (!enabled_ || !ev_restore_) return RAD_OK;
    RAD_TRY(rad_dev_set(device_));
    return rad_event_sync(ev_restore_);
}

/* Block ids are shared across ranks (one block table indexes every shard), so only the leader
 * chooses and reserves them; its allocator is the one the prefix cache (rank 0's) references.
 * Followers write into the ids they are handed.
 *
 * The whole chain is reserved before anything moves, with one loan recall. If the pool runs short
 * the chain is cut there: a hit needs a contiguous prefix, so entries past a gap are useless. */
void TierExec::reserve_restore(std::vector<TierJob>& jobs) {
    if (!enabled_ || !leader_ || jobs.empty()) return;
    const size_t ng = gi_.size();
    const int64_t n = (int64_t)jobs.size();
    std::vector<std::vector<int32_t>> ids(ng);
    int64_t m = n;
    for (size_t k = 0; k < ng; ++k) {
        ids[k].reserve((size_t)n);
        m = std::min(m, kv_->reserve_blocks(gi_[k].g, m, &ids[k]));
    }
    for (size_t k = 0; k < ng; ++k)
        for (size_t i = (size_t)m; i < ids[k].size(); ++i) kv_->release_block(gi_[k].g, ids[k][i]);
    for (size_t i = 0; i < jobs.size(); ++i) {
        jobs[i].blocks.clear();
        if ((int64_t)i >= m) continue;
        jobs[i].blocks.resize(ng);
        for (size_t k = 0; k < ng; ++k) jobs[i].blocks[k] = ids[k][i];
    }
}

void TierExec::unreserve(std::vector<TierJob>& jobs) {
    if (!enabled_ || !leader_) return;
    for (TierJob& j : jobs) release_job_blocks(j);
}

int TierExec::issue_restore(std::vector<TierJob>& jobs, RadStream compute,
                            std::vector<char>* ok, HostArena* from, bool reserved,
                            const SliceMap* slice,
                            const P2PParcelArena* p2p_in, int p2p_rank) {
    ok->assign(jobs.size(), 0);
    if (!enabled_ || jobs.empty()) return RAD_OK;
    if (entry_bytes_ == 0) {
        if (p2p_in || from || slice) return RAD_E_UNSUPPORTED;
        // Mirror the contiguous chain reserved by the leader, including
        // a short reservation. No events, staging buffers or stream waits.
        for (size_t i = 0; i < jobs.size() && jobs[i].blocks.size() == gi_.size(); ++i)
            (*ok)[i] = 1;
        return RAD_OK;
    }
    if (p2p_in) {
        if (!p2p_in->enabled() || p2p_rank < 0 || p2p_rank >= p2p_in->tp() ||
            p2p_in->rank_entry_bytes(p2p_rank) != entry_bytes_)
            return RAD_E_SHAPE;
    } else {
        if (slice && (!from || slice->groups.size() != gi_.size() || slice->pre_slot_bytes <= 0))
            return RAD_E_SHAPE;
        const int64_t want_slot = slice ? slice->pre_slot_bytes : slot_bytes_;
        if (from && (!from->enabled() || from->slot_bytes() != want_slot)) return RAD_E_SHAPE;
    }
    const HostArena* arena = p2p_in ? nullptr : (from ? from : &tiers_->arena());
    TIER_TRY(rad_dev_set(device_), "selecting the rank device");
    TIER_TRY(device_init(), "building the transfer staging");
    const size_t ng = gi_.size();

    if (leader_ && !reserved) reserve_restore(jobs);
    size_t m = 0;
    while (m < jobs.size() && jobs[m].blocks.size() == ng) ++m;
    /* The leader chose ids against its own live mark and the recall should have moved every
     * follower's with it; verify that here. */
    for (size_t i = 0; i < m; ++i)
        if (!blocks_backed(jobs[i].blocks, "restore")) { m = i; break; }

    /* Followers find the chain by which jobs carry block ids, so when this call owns the
     * reservation (!reserved) every job past the cut releases its ids and carries none; otherwise
     * a follower would copy into blocks the cache does not own. When reserved == true the caller
     * may run followers concurrently on copies of `jobs`, so it drains every rank's transfer
     * stream before releasing any block ids via release_jobs(). */
    if (leader_ && !reserved) {
        for (size_t i = m; i < jobs.size(); ++i) release_job_blocks(jobs[i]);
    }
    if (m == 0) return RAD_OK;

    order_.clear();
    for (size_t i = 0; i < m; ++i) order_.push_back(&jobs[i]);
    if (!from && !p2p_in && arena)
        for (size_t i = 0; i < m; ++i)
            verify_check(jobs[i].key, (const char*)arena->at(jobs[i].host_slot));

    /* Order restores on `stream_` after prior work on `compute` (e.g. a non-final prefill chunk
     * whose window/cancelled blocks were just recycled) so scatter writes cannot race in-flight
     * reads or writes on `compute`. */
    if (compute && compute != stream_) {
        if (rad_event_record(ev_compute_, compute) != RAD_OK ||
            rad_event_wait(stream_, ev_compute_) != RAD_OK) {
            const int fence = rad_stream_sync(compute);
            if (fence < 0) {
                warn_once("ordering the restore after the step", fence);
                if (leader_ && !reserved) unreserve(jobs);
                return fence;
            }
        }
    }

    /* From here a failure leaves blocks partly overwritten. Mark jobs started first, so report()
     * drops a failed started job instead of trusting its host copy. The compute stream waits on
     * whatever was enqueued, success or not, because a failed job's blocks return to the pool and
     * must not be reused before the queued transfers into them. */
    for (size_t i = 0; i < m; ++i) jobs[i].started = true;
    const int ri = ring_next_;
    ring_next_ = (ring_next_ + 1) % kRing;
    int32_t* h = idx_host_ + ng * copy_idx_ + (int64_t)ri * (int64_t)ng * chain_idx_;
    int32_t* d = idx_dev_  + ng * copy_idx_ + (int64_t)ri * (int64_t)ng * chain_idx_;
    int st = RAD_OK;
    size_t done = 0;
    for (size_t s = 0; s < m && st == RAD_OK; s += (size_t)chain_idx_) {
        const int64_t c = std::min<int64_t>(chain_idx_, (int64_t)(m - s));
        if (ring_used_[ri] && (st = rad_event_sync(ring_ev_[ri])) != RAD_OK) break;
        for (size_t g = 0; g < ng; ++g)
            for (int64_t k = 0; k < c; ++k) h[(int64_t)g * c + k] = jobs[s + (size_t)k].blocks[g];
        if ((st = rad_memcpy_async(d, h, (int64_t)ng * c * (int64_t)sizeof(int32_t), stream_)) != RAD_OK)
            break;
        if ((st = rad_event_record(ring_ev_[ri], stream_)) != RAD_OK) break;
        ring_used_[ri] = true;
        /* Peer PCIe posted writes land in decode VRAM bypassing decode's L2; bump the host epoch
         * explicitly so the upcoming blit from p2p_in always acquires at system scope. */
        if (p2p_in) rad_dev_host_wrote();
        for (int64_t b = 0; b < c && st == RAD_OK; b += max_batch_) {
            const int64_t cc = std::min<int64_t>(max_batch_, c - b);
            if (p2p_in) {
                /* Direct zero-bounce scatter from p2p_in into decode's KV pool when slots form
                 * <=4 contiguous runs (normal sequential or single-wraparound allocation), cutting
                 * decode HBM traffic in half compared to bouncing through stage_. */
                struct P2PRun { int64_t k, len; int32_t s0; };
                P2PRun runs[4];
                int n_runs = 0;
                for (int64_t k = 0; k < cc && n_runs <= 4; ) {
                    const int32_t s0 = order_[s + (size_t)(b + k)]->host_slot;
                    int64_t r = 1;
                    while (k + r < cc &&
                           order_[s + (size_t)(b + k + r)]->host_slot == s0 + (int32_t)r)
                        ++r;
                    if (n_runs < 4) runs[n_runs] = { k, r, s0 };
                    ++n_runs;
                    k += r;
                }
                if (n_runs <= 4) {
                    for (int rr = 0; rr < n_runs && st == RAD_OK; ++rr) {
                        void* p2p_base = p2p_in->rank_at(p2p_rank, runs[rr].s0);
                        if (!p2p_base) { st = RAD_E_INVAL; break; }
                        for (size_t gidx = 0; gidx < ng && st == RAD_OK; ++gidx)
                            for (int64_t l = 0; l < gi_[gidx].n_layers && st == RAD_OK && !gi_[gidx].zero; ++l)
                                st = run_rows(gi_[gidx].scatter, /*scatter=*/true, gi_[gidx], l,
                                              p2p_base, d + (int64_t)gidx * c + b + runs[rr].k,
                                              runs[rr].len);
                    }
                    continue;
                }
            }
            if ((st = copy_runs(order_, s + (size_t)b, cc, /*out=*/false, arena, slice,
                                nullptr, p2p_in, p2p_rank)) != RAD_OK)
                break;
            for (size_t gidx = 0; gidx < ng && st == RAD_OK; ++gidx)
                for (int64_t l = 0; l < gi_[gidx].n_layers && st == RAD_OK && !gi_[gidx].zero; ++l)
                    st = run_rows(gi_[gidx].scatter, /*scatter=*/true, gi_[gidx], l, stage_,
                                  d + (int64_t)gidx * c + b, cc);
        }
        if (st == RAD_OK) done = s + (size_t)c;
    }
    if (st != RAD_OK) warn_once("the restore into the pool", st);
    for (size_t i = 0; i < done; ++i) (*ok)[i] = 1;
    st_.bytes_in += (int64_t)done * entry_bytes_;

    /* The reading step waits on the device when a compute stream is provided; if recording or
     * waiting fails, fall back to a host wait on the transfer stream. */
    if (rad_event_record(ev_restore_, stream_) != RAD_OK ||
        (compute && rad_event_wait(compute, ev_restore_) != RAD_OK)) {
        const int fence = rad_stream_sync(stream_);
        if (fence < 0) {
            std::fill(ok->begin(), ok->end(), 0);
            return fence;
        }
    }
    ++st_.passes;
    st_.jobs += (int64_t)m;
    return st;
}

/* ------------------------------------------------------------------ the report */

int TierExec::report_pass(std::vector<TierJob>& jobs, const std::vector<char>& ok,
                          uint64_t now_ns) {
    if (!enabled_ || !leader_) return RAD_OK;
    bool quiet = false;
    int qst = RAD_OK;
    for (size_t i = 0; i < jobs.size(); ++i) {
        TierJob& j = jobs[i];
        const bool good = i < ok.size() && ok[i];
        /* A failed promotion releases the leader's blocks once nothing queued against them can
         * still land; after report() nothing names them again. If quiesce() fails, leave the
         * blocks unreleased (in-flight DMAs may still target them) but still report every job so
         * no record stays stuck pending in IdleTiers. */
        if (j.kind == TierJob::Kind::ToDevice && !good) {
            if (!quiet && qst == RAD_OK) {
                qst = quiesce();
                if (qst == RAD_OK) quiet = true;
            }
            if (quiet) release_job_blocks(j);
        }
        tiers_->report(j, qst == RAD_OK && good, now_ns);
    }
    return qst;
}

int TierExec::release_jobs(std::vector<TierJob>& jobs, const std::vector<char>& ok) {
    if (!enabled_ || !leader_) return RAD_OK;
    bool quiet = false;
    for (size_t i = 0; i < jobs.size(); ++i) {
        TierJob& j = jobs[i];
        if ((i < ok.size() && ok[i]) || j.blocks.empty()) continue;
        if (!quiet) { RAD_TRY(quiesce()); quiet = true; }
        release_job_blocks(j);
    }
    return RAD_OK;
}

int TierExec::copy_d2h_async(void* host_dst, const void* dev_src, int64_t bytes, RadEvent done_ev) {
    if (!enabled_ || !host_dst || !dev_src || bytes <= 0 || !done_ev) return RAD_E_INVAL;
    TIER_TRY(rad_dev_set(device_), "selecting the rank device");
    TIER_TRY(device_init(), "building the transfer staging");
    rad_dev_host_wrote();
    TIER_TRY(rad_memcpy_async(host_dst, dev_src, bytes, stream_), "persisting P2P snapshot to host");
    TIER_TRY(rad_event_record(done_ev, stream_), "marking P2P snapshot persistence");
    return RAD_OK;
}

bool TierExec::plan_promote(const BlockHash& key, TierJob* out) {
    if (!enabled_ || !leader_) return false;
    return tiers_->plan_promote(key, out);
}

}  /* namespace rad */
