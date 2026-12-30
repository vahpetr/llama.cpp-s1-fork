/* engine_kv.cpp -- Engine::configure_kv(): KV pool sizing, chunk geometry and prefix cache setup. */
#include "engine_priv.h"
#include "rad_internal.h"
#include "engine_hostmem.h"
#include "device/device.h"
#include "format/rope_override.h"
#include "kvstream/bringup.h"
#include "kvstream/plan.h"
#include "runtime/xprefetch.h"
#include "sched/scheduler.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace rad {

int Engine::configure_kv() {
    /* Resolved once, for the cache below and Scheduler::init later (see Engine::geo_). */
    RAD_TRY(chunk_geometry_resolve(ranks_[0]->program, cfg_, &geo_));
    if (geo_.checkpoint_interval != cfg_.checkpoint_interval)
        decide("--checkpoint-interval",
               geo_.checkpoint_interval ? std::to_string(geo_.checkpoint_interval) : "0 (none)",
               geo_.checkpoint_interval
                   ? fmt("rounded up to a multiple of %lld tokens, the step quantum (the attention "
                         "block and the linear-state chunk), so a checkpoint is a legal chunk split",
                         (long long)geo_.quantum)
                   : std::string("the model keeps no linear state to checkpoint"));
    /* KV streaming's policy, refusals and ring (kvstream/bringup.h), decided once from rank 0's
     * declarations: a streamed group must be the same group on every rank. */
    KVStreamSetup stream;
    if (!ranks_.empty())
        RAD_TRY(kvstream_configure(cfg_, cfg_.max_ctx ? cfg_.max_ctx : meta_.n_ctx_train,
                                   ranks_[0]->program.kv_groups, ranks_[0]->program, &stream));
    if (stream.group >= 0)
        for (auto& r : ranks_) r->kv.cap_resident_tokens(stream.group, stream.ring_tokens);
    /* One block table serves every rank (serve() checks it), so every rank carves the same number
     * of paged blocks. Under an uneven split the pools differ (more delta-net heads, or zero
     * attention weights), so each rank is planned first and all are capped at the least before
     * any carves. */
    int64_t least = -1;
    for (size_t i = 0; i < ranks_.size(); ++i) {
        auto& r = ranks_[i];
        LogRank lr(r->index);
        RAD_TRY(declare_ring_windows(r->kv, r->program));
        r->kv.set_drafter_window_snapshot(drafter_window_snap(r->program));
        RAD_TRY(r->kv.plan_groups(r->program.kv_groups, cfg_));
        if (i == 0) drafter_snap_ = r->kv.drafter_window_snapshot();
        const int64_t t = r->kv.paged_tokens(r->pools.kv().avail());
        /* A rank plan() re-sized for the common token count must page at least that count (same
         * plan, same bytes); anything less is a broken invariant. */
        if (rank_cfg_[i].vram_kv_mib < cfg_.vram_kv_mib && t < kv_planned_tokens_) {
            RAD_ERR("kv: rank %d's KV pool was sized at %lld MiB to page the common %lld tokens "
                    "and pages %lld: the pool and the plan that sized it disagree", r->index,
                    (long long)rank_cfg_[i].vram_kv_mib, (long long)kv_planned_tokens_,
                    (long long)t);
            return RAD_E_STATE;
        }
        if (t == KVManager::kUnboundedTokens) continue;   /* holds no cache; limits nobody */
        if (least < 0 || t < least) least = t;
    }
    /* The mirrors are checked once, before any rank pins one, against the host tiers still to be
     * pinned after them: the prefix cache's, the activation arenas and, when sized already, the
     * checkpoint store. */
    KVStreamHostUse stream_host;
    for (auto& r : ranks_) kvstream_host_add(&stream_host, r->kv);
    if (stream_host.sum.host_bytes > 0) {
        const int64_t MiB = (int64_t)1 << 20;
        int64_t still = cfg_.prefix_cache_mib * MiB;
        for (auto& r : ranks_) still += arena_host_bytes(r->program);
        if (cfg_.checkpoint_slots > 0) {
            int64_t slot = 0;
            for (auto& r : ranks_) slot += r->kv.checkpoint_bytes();
            still += slot * cfg_.checkpoint_slots;
        }
        /* The handoff pool is pinned in the next block; reserve its configured room here so a
         * mirror gate cannot hand that memory to the mirror only for the pool to fail later. */
        if (cfg_.handoff_pool_mib > 0) still += (int64_t)cfg_.handoff_pool_mib << 20;
        RAD_TRY(kvstream_host_gate(stream_host, (int)ranks_.size(), still, host_headroom_bytes()));
    }
    for (auto& r : ranks_) {
        LogRank lr(r->index);
        RAD_TRY(rad_dev_set(r->device));   /* allocates on the current device; see plan() */
        if (ranks_.size() > 1) {
            const int64_t own = r->kv.paged_tokens(r->pools.kv().avail());
            if (own > least && own != KVManager::kUnboundedTokens)
                RAD_INFO("kv: rank %d could page %lld tokens and carves %lld, the least rank's, so "
                         "that one block table serves every rank", r->index, (long long)own,
                         (long long)least);
            r->kv.cap_paged_tokens(least);
        }
        /* Before the carve, which refuses a streamed plan with no mirror and maps. The maps come out
         * of this rank's KV pool, so the paged split sees them taken. */
        const KVManager::StreamCost sc = r->kv.stream_cost();
        if (sc.groups > 0)
            RAD_TRY(r->kv.alloc_stream(rad_device_allocator(), r->pools.kv()));
        if (cfg_.kv_reserve > 0)
            r->kv.set_flex(rank_cfg_[(size_t)r->index].vram_kv_mib * ((int64_t)1 << 20));
        RAD_TRY(r->kv.carve(r->pools.kv()));
        if (r->index == 0) flex_floor_bytes_ = r->pools.kv().committed();
        if (sc.groups > 0) RAD_TRY(kvstream_fill(r->kv));   /* the maps, after the elastic pool */
        /* Without virtual memory management the cache cannot lend: everything still works, but
         * the expert slab never grows, which no counter shows, so log it once. */
        if (r->index == 0 && !r->pools.kv().elastic())
            RAD_WARN("this device has no virtual memory management, so the KV cache holds its "
                     "whole carve and the expert slab has nothing to grow into. The experts were "
                     "given the card first and the cache one full-length sequence.");
        if (cfg_.debug_placement) fputs(r->kv.report().c_str(), stderr);
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);

    /* ---------------- the linear-state snapshot store ---------------- */
    /* Pinned host memory, not VRAM: no kernel reads a snapshot; it is copied out after the step
     * that produced it and back before a resume, a few milliseconds over the link each. One slot
     * holds every rank's shard at its own offset; rank 0's manager hands out ids. Opened only when
     * there is state to snapshot and a prefix cache. */
    {
        /* Shards can differ in size (heads need not divide evenly), so a slot is the sum of the
         * ranks' shards, each starting where the previous ends. */
        std::vector<int64_t> shard_off(ranks_.size(), 0);
        int64_t slot = 0;
        for (size_t i = 0; i < ranks_.size(); ++i) {
            shard_off[i] = slot;
            slot += ranks_[i]->kv.checkpoint_bytes();
        }
        /* A slot holds linear state, a trunk's window (KVGroupPlan::win_snap), or both; a block
         * drafter's window rides beside a trunk's window where the engine snapshots it. */
        bool linear = false;
        for (const KVGroupPlan& p : ranks_[0]->kv.plans()) linear = linear || p.stateful();
        const char* what = !ranks_[0]->kv.has_window_snapshot() ? "linear-state"
                           : linear ? "linear-state + sliding-window" : "sliding-window";
        /* The drafter's window in the slot (--checkpoint-draft-window, or a model with no linear
         * state): say what it costs, and when the flag asked for it and nothing carries it. */
        {
            int64_t dwin = 0;
            for (const KVGroupPlan& p : ranks_[0]->kv.plans())
                if (p.win_snap && p.drafter && !p.zero && p.n_layers > 0)
                    dwin += p.window_blocks * p.bytes_per_block;
            /* The flag changed something only where the model has no window snapshot of its own
             * to carry the drafter's window. */
            const bool flag_changed = cfg_.checkpoint_draft_window &&
                                      !window_snapshots(ranks_[0]->program, cfg_);
            if (drafter_snap_)
                RAD_INFO("checkpoint slots: the drafter's sliding window rides in each slot "
                         "(%s of the %s a slot, per rank 0)%s; a prefix hit restores it and needs "
                         "no draft refill", humanb(dwin).c_str(),
                         humanb(ranks_[0]->kv.checkpoint_bytes()).c_str(),
                         flag_changed ? " (--checkpoint-draft-window)" : "");
            else if (cfg_.checkpoint_draft_window)
                RAD_WARN("--checkpoint-draft-window has no effect here: it needs a block drafter with a "
                         "window KV group of its own, speculation on, the prefix cache on and "
                         "--checkpoint-interval above 0");
        }
        /* --checkpoint-dtype: what a slot stores narrower than the live state, and what the slot
         * would take without it. Every rank plans from the same flag, so rank 0 speaks for all. */
        std::string stored;
        if (const uint32_t dt = ranks_[0]->kv.checkpoint_dtype()) {
            int64_t live = 0;
            for (const auto& r : ranks_) live += r->kv.checkpoint_live_bytes();
            stored = fmt(", the f32 recurrent state stored as %s (--checkpoint-dtype; %s a "
                         "snapshot at f32)", rad_dtype_name(dt), humanb(live).c_str());
            decide("--checkpoint-dtype", cfg_.checkpoint_dtype,
                   fmt("snapshots store the f32 recurrent state as %s: %s a slot instead of %s; "
                       "the live state stays f32 and a resume rounds it once",
                       rad_dtype_name(dt), humanb(slot).c_str(), humanb(live).c_str()));
        } else if (cfg_.checkpoint_dtype != "f32" && slot > 0) {
            decide("--checkpoint-dtype", "f32",
                   fmt("%s asked, and this model's snapshots hold no f32 state to narrow; they "
                       "are stored as the model keeps them", cfg_.checkpoint_dtype.c_str()));
        }
        const bool sized_auto = cfg_.checkpoint_slots < 0;
        if (sized_auto) RAD_TRY(size_checkpoint_store(slot, what, stored));
        const int64_t n = cfg_.checkpoint_slots > 0 ? cfg_.checkpoint_slots : 0;
        if (slot > 0 && n > 0 && cfg_.prefix_cache) {
            /* Pinned all at once and outside every pool. A store larger than the memory left would
             * push the process into reclaim, which stalls it without a word; one that cannot be had
             * would leave every prefix hit on this model prefilling from the start, which no counter
             * makes visible. Either stops startup. */
            const bool sized = n <= INT64_MAX / slot;
            auto refuse = [&](const std::string& reason) {
                RAD_ERR("checkpoint slots: %lld %s snapshot(s)%s of %s are %s of pinned host "
                        "memory, which %s. Lower --checkpoint-slots (a larger "
                        "--checkpoint-interval needs fewer for the same context), or pass "
                        "--checkpoint-slots 0 to serve with no %s snapshot, every prefix hit on "
                        "this model then prefilling from the start", (long long)n, what,
                        sized_auto ? " (auto)" : "",
                        humanb(slot).c_str(), sized ? humanb(slot * n).c_str() : "more than 8 EiB",
                        reason.c_str(), what);
                return RAD_E_NOMEM;
            };
            if (!sized) return refuse("no host has");
            std::string why;
            /* The same reserve rule the sizing used, or a count that auto could fit by giving the
             * reserve back would be refused a few lines after it was chosen. */
            std::string guard_why;
            const int64_t want_bytes = slot * n;
            const int64_t marg = host_reserve_for_floor(
                want_bytes, lockable_bytes(0, host_headroom_bytes(), &guard_why),
                host_headroom_bytes());
            if (!lockable_room(want_bytes, 0, marg, false, &why))
                return refuse("does not fit: " + why);
            if (ck_store_.open(slot, slot * n) != RAD_OK)
                return refuse(std::string("the host did not pin: ") + rad_dev_last_error());
            if (!sized_auto)
                RAD_INFO("checkpoint slots: %lld %s snapshot(s) of %s in pinned host memory (%s), "
                         "none of it on the card%s", (long long)n, what, humanb(slot).c_str(),
                         humanb(ck_store_.cap_bytes()).c_str(), stored.c_str());
        } else if (slot > 0 && cfg_.prefix_cache && !sized_auto) {
            RAD_INFO("checkpoint slots: --checkpoint-slots 0 keeps no %s snapshot, so every "
                     "prefix hit on this model prefills from the start", what);
        }
        for (auto& r : ranks_)
            r->kv.set_checkpoint_store(&ck_store_, shard_off[(size_t)(&r - &ranks_[0])]);
    }
    for (auto& r : ranks_) {
        LogRank lr(r->index);
        RAD_TRY(r->prefix.configure(cfg_, &r->kv, geo_.checkpoint_interval));
    }

    /* ---------------- the idle session tiers (spec §7.3) ---------------- */
    /* After the prefix cache, since the tiers are sized in cache entries and only the configured
     * cache knows which groups an entry covers. No memory is committed unless the host tier has a
     * size, but the tiers are configured anyway because they also hold the session record the
     * sessions view reads. The flags gate only the mover, below. */
    {
        const bool tier_asked = cfg_.prefix_cache_mib > 0;
        /* An entry's blocks, one group per block: a cached group whose blocks are shorter than
         * the entry appears once for each of its blocks (PrefixCache::entry_groups). */
        const std::vector<int32_t>& cg = ranks_[0]->prefix.entry_groups();
        /* One slot holds the whole engine's entry: the groups every rank holds alike
         * (rad_kv_group_replicated) once, at the front, then every rank's own shard in its own
         * window. Shards can differ or be empty (uneven heads, rad_kv_group_zero). The layout is
         * TierExec's, so the arithmetic here and the copies agree; TierExec::sizes takes the
         * largest rank's entry, since the staging ring is per rank. */
        std::vector<const KVManager*> rank_kv;
        for (auto& r : ranks_) rank_kv.push_back(&r->kv);
        TierExec::SlotLayout layout;
        RAD_TRY(TierExec::slot_layout(rank_kv, cg, &layout));
        const std::vector<int64_t>& entry_off = layout.own_off;
        const int64_t entry_bytes = layout.entry_bytes, slot_bytes = layout.slot_bytes;

        /* Snapshots live in the checkpoint store (--checkpoint-slots); --prefix-cache-mib is for
         * blocks only. */
        const int64_t ck_slot_bytes = ck_store_.enabled() ? ck_store_.slot_bytes() : 0;
        if (cg.empty() || entry_bytes <= 0) {
            /* Warn only when a tier was asked for. */
            if (tier_asked)
                RAD_WARN("kv tiers: the prefix cache indexes no paged group, so there is nothing "
                         "to move. --prefix-cache-mib does nothing here.");
        } else {
            IdleTiers::Config tc;
            /* Unified memory: the host tier is the same RAM as the device tier, so collapse it
             * unless disk persistence (--prefix-cache-save) or disaggregated handoff needs it. */
            RadDeviceProps tprops{};
            rad_dev_props(ranks_[0]->device, &tprops);
            const bool need_host_tier = !cfg_.prefix_cache_save.empty() || cfg_.handoff_pool_mib > 0;
            const bool unified_collapse = tprops.unified && !need_host_tier;
            tc.host_cap_bytes  = unified_collapse ? 0 : (cfg_.prefix_cache_mib << 20);
            tc.unified_off     = unified_collapse && cfg_.prefix_cache_mib > 0;
            tc.entry_bytes     = slot_bytes;
            tc.ckpt_bytes      = ck_slot_bytes;
            tc.ckpt_slots      = ck_store_.capacity();
            tc.block_tokens    = ranks_[0]->prefix.block_size();

            /* Policy on rank 0 (a session is not sharded); every rank moves its own shard. */
            IdleTiers& T = ranks_[0]->tiers;
            RAD_TRY(T.configure(tc));
            T.set_model(meta_.name && meta_.name[0] ? meta_.name : "(unnamed)");
            if (T.host_on()) {
                /* A conversation longer than the tier keeps only its start on the host; the rest
                 * is prefilled again once VRAM gives it up, which on a card whose experts do not
                 * fit is right after the turn. */
                const int64_t held = T.arena().capacity() * tc.block_tokens;
                const int64_t ctx = cfg_.max_ctx > 0 ? cfg_.max_ctx : meta_.n_ctx_train;
                if (layout.rep_bytes > 0 && ranks_.size() > 1) {
                    /* What the slot would be with every rank's copy of the replicated groups. */
                    const int64_t each = slot_bytes + layout.rep_bytes * (int64_t)(ranks_.size() - 1);
                    std::string names;
                    for (const std::string& n : layout.replicated)
                        names += (names.empty() ? "" : ", ") + n;
                    RAD_INFO("kv tiers: %s (%s of each entry) is the same on every rank and held "
                             "once a slot: %s a slot rather than %s, so --prefix-cache-mib %lld "
                             "holds %lld tokens rather than %lld",
                             names.c_str(), humanb(layout.rep_bytes).c_str(),
                             humanb(slot_bytes).c_str(), humanb(each).c_str(),
                             (long long)cfg_.prefix_cache_mib, (long long)held,
                             (long long)(tc.host_cap_bytes / each * tc.block_tokens));
                }
                if (held < ctx)
                    RAD_WARN("kv tiers: --prefix-cache-mib %lld holds %lld tokens of context (%s "
                             "per %lld-token block), less than one --max-model-len %lld "
                             "conversation: a longer one keeps its first %lld tokens in host "
                             "memory and is prefilled again past them once VRAM gives it up. "
                             "%lld MiB would hold one.",
                             (long long)cfg_.prefix_cache_mib, (long long)held,
                             humanb(slot_bytes).c_str(), (long long)tc.block_tokens,
                             (long long)ctx, (long long)held,
                             (long long)((ctx + tc.block_tokens - 1) / tc.block_tokens *
                                         slot_bytes / (1 << 20) + 1));
                /* Pass sizes are in bytes, not entries: an entry (one block per cached group) is
                 * 29 KiB on a 4-token-block hybrid and 4x that at 16 tokens, and a fixed 64-entry
                 * batch would take ~13 minutes to move a 200K session. A batch is 16 MiB of device
                 * staging per rank (about 1 ms of PCIe per pass), one gather per (group, layer)
                 * regardless of entry count. A copy out is four batches (~64 MiB per rank); it
                 * shares the transfer stream with the expert mover, so promotions wait at most a
                 * few milliseconds behind it. A restore is a whole chain up to the longest
                 * context. TierExec::sizes holds the arithmetic, which the VRAM budget uses. */
                const TierExec::Sizes tz = TierExec::sizes(
                    entry_bytes, cfg_.max_ctx > 0 ? cfg_.max_ctx : meta_.n_ctx_train,
                    ranks_[0]->prefix.block_size(), /*whole_copy=*/cfg_.handoff_pool_mib > 0);
                const int max_batch = tz.max_batch;
                const int64_t max_copy = tz.max_copy, max_chain = tz.max_chain;
                bool all = true;
                for (auto& r : ranks_) {
                    /* Configure on the rank's own device (rad_dev_alloc uses the current one; a
                     * cross-card pointer fails as an opaque device error). When the card has a
                     * prefetch DMA queue, the mover drops its own compute stream when start()
                     * binds it to the compute stream, so the tier opens its own in the queue
                     * slot the mover gives up. */
                    RAD_TRY(rad_dev_set(r->device));
                    if (r->tierx.configure(reg_.get(), &r->kv, &T, cg,
                                           max_batch, max_copy, max_chain,
                                           /*leader=*/&r == &ranks_[0],
                                           r->device,
                                           entry_off[(size_t)(&r - &ranks_[0])],
                                           /*shared=*/rad_xp_supported(r->device)
                                               ? nullptr
                                               : r->mover.transfer_stream())
                            != RAD_OK) {
                        all = false;
                        break;
                    }
                }
                RAD_TRY(rad_dev_set(ranks_[0]->device));
                if (!all) {
                    /* Close any ranks that succeeded before the failed rank so rank 0's
                     * `tierx.enabled()` does not remain true with unconfigured follower ranks. */
                    for (auto& r : ranks_) {
                        (void)rad_dev_set(r->device);
                        r->tierx.close();
                    }
                    (void)rad_dev_set(ranks_[0]->device);
                    /* The mover is off but the bookkeeping stays: close() forgets the entry and
                     * snapshot sizes that session sizes are computed from, so re-configure with
                     * zero caps. */
                    T.close();
                    tc.host_cap_bytes = 0;
                    RAD_TRY(T.configure(tc));
                } else {
                    /* The tiers can drop an entry on their own (capacity drop, failed promotion);
                     * the cache must hear of it or it would serve block ids it no longer owns. */
                    T.set_drop_sink([this](const BlockHash& h) {
                        ranks_[0]->prefix.drop_offdevice(h);
                    });
                    /* A capacity plan drops up to 512 MiB of the oldest host-only entries. */
                    pump_ = std::make_unique<TierPump>();
                    /* The tiers' own copies stay four batches whatever a handoff's may be. */
                    pump_->max_copy = std::min<int64_t>(
                        max_copy, TierExec::kBatchesPerCopy * (int64_t)max_batch);
                    pump_->slow_budget = (int)std::min<int64_t>(
                        1 << 20, std::max<int64_t>(64, (512ll << 20) / std::max<int64_t>(1, slot_bytes)));
                    RAD_INFO("%s", ranks_[0]->tierx.report().c_str());

                    /* ---- disaggregated prefill (docs/DISAGG.md) ----
                     * A parcel is this transfer's slots and the snapshot store's, so its layout
                     * is theirs. `sig` folds in strict byte and model compatibility: architecture,
                     * dimensions, vocabulary, resolved rotary scaling, each rank's window in a
                     * slot, each cached group's fragment on each rank, both cache dtypes, and
                     * the stateful/windowed checkpoint layout on each rank.
                     * `container_sig` folds in the container path and name so different containers
                     * (disaggregated quantization) only pair with --handoff-mixed-quant. */
                    auto mix_into = [](uint64_t& h, const void* p, size_t n) {
                        h = fnv1a64(p, n, h);
                    };
                    uint64_t sig = kFnv1a64Basis;
                    auto mix_i = [&](int64_t v) { mix_into(sig, &v, sizeof v); };
                    auto mix_d = [&](double v) { mix_into(sig, &v, sizeof v); };
                    auto mix_s = [&](const std::string& v) {
                        mix_into(sig, v.data(), v.size()); mix_i(-1);
                    };
                    mix_s(meta_.arch_id ? meta_.arch_id : "");
                    mix_i(meta_.n_layers);
                    mix_i(meta_.n_embd);
                    mix_i(meta_.n_head);
                    mix_i(meta_.n_head_kv);
                    mix_i(meta_.head_dim);
                    mix_i(meta_.n_vocab);
                    if (vocab_ && vocab_->ready()) {
                        mix_i(vocab_->n_tokens());
                        mix_i(vocab_->bos());
                        mix_i(vocab_->eos());
                        for (int32_t tid = 0; tid < vocab_->n_tokens(); ++tid)
                            mix_s(vocab_->text(tid));
                    } else {
                        mix_i(-2);
                    }
                    mix_s(cfg_.kv_cache_dtype);
                    mix_s(cfg_.state_cache_dtype);
                    mix_s(cfg_.checkpoint_dtype);
                    const RopeResolved rope = rope_resolve(meta_kv_k_, meta_kv_v_, "");
                    mix_s(rope.type);
                    mix_d(rope.factor);
                    mix_d(rope.orig);
                    /* TP- and conv_slots-invariant base signature for asymmetric TP slicing
                     * (TP=1 prefill -> TP=W decode) and prefill n_spec=0 -> decode n_spec>0. */
                    uint64_t base_sig = sig;
                    auto mix_bi = [&](int64_t v) { mix_into(base_sig, &v, sizeof v); };
                    mix_bi(tc.block_tokens);
                    mix_i((int64_t)ranks_.size());
                    mix_i(layout.rep_bytes);
                    for (size_t i = 0; i < ranks_.size(); ++i) {
                        mix_i(layout.own_off[i]);
                        mix_i(layout.own_bytes[i]);
                        mix_i(ranks_[i]->kv.checkpoint_bytes());
                        mix_i(ranks_[i]->kv.checkpoint_rank_off());
                        for (const KVGroupPlan& p : ranks_[i]->kv.plans()) {
                            if (!p.stateful() && !p.win_snap) continue;
                            mix_i((int64_t)p.kind);
                            mix_i((int64_t)p.dtype);
                            mix_i((int64_t)p.ck_dtype);
                            mix_i(p.n_layers);
                            mix_i(p.conv_slots);
                            mix_i(p.bytes_per_state);
                            mix_i(p.win_snap ? 1 : 0);
                            mix_i(p.window_blocks);
                            mix_i(p.bytes_per_block);
                            mix_i(p.drafter ? 1 : 0);
                        }
                        for (int32_t g : cg) {
                            const KVGroupPlan* gp = ranks_[i]->kv.plan(g);
                            mix_i(gp ? gp->n_layers : -1);
                            mix_i(gp ? gp->layer_bytes_per_block() : -1);
                            mix_i(gp ? gp->block_size : -1);
                            mix_i(gp ? (gp->zero ? 1 : 0) + (gp->replicated ? 2 : 0) : -1);
                        }
                    }

                    /* Build structured per-group descriptors (parallel to TierExec::gi_ and
                     * KVManager::checkpoint_copy_at) for TP=1 -> TP=W slicing. */
                    parcel_layout_ = ParcelLayout{};
                    parcel_layout_.tp = (int32_t)ranks_.size();
                    parcel_layout_.devices.resize(ranks_.size());
                    parcel_layout_.rank_ck_off.resize(ranks_.size());
                    parcel_layout_.rank_ck_bytes.resize(ranks_.size());
                    for (size_t i = 0; i < ranks_.size(); ++i) {
                        parcel_layout_.devices[i]       = ranks_[i]->device;
                        parcel_layout_.rank_ck_off[i]   = ranks_[i]->kv.checkpoint_rank_off();
                        parcel_layout_.rank_ck_bytes[i] = ranks_[i]->kv.checkpoint_bytes();
                    }
                    /* 1. Cached paged groups (same filter & order as TierExec::configure). */
                    std::vector<int32_t> paged_cg;
                    for (int32_t g : cg) {
                        const KVGroupPlan* p0 = ranks_[0]->kv.plan(g);
                        if (!p0 || !p0->paged() || p0->streamed()) continue;
                        paged_cg.push_back(g);
                    }
                    /* Pre-compute per-rank TierExec staging offsets (replicated first, then own). */
                    std::vector<std::vector<int64_t>> rk_g_off(
                        ranks_.size(), std::vector<int64_t>(paged_cg.size(), 0));
                    for (size_t r = 0; r < ranks_.size(); ++r) {
                        int64_t off = 0;
                        for (size_t idx = 0; idx < paged_cg.size(); ++idx) {
                            const KVGroupPlan* pr = ranks_[r]->kv.plan(paged_cg[idx]);
                            if (pr && pr->replicated && !pr->zero) {
                                rk_g_off[r][idx] = off;
                                off += pr->n_layers * pr->layer_bytes_per_block();
                            }
                        }
                        for (size_t idx = 0; idx < paged_cg.size(); ++idx) {
                            const KVGroupPlan* pr = ranks_[r]->kv.plan(paged_cg[idx]);
                            if (pr && !pr->replicated && !pr->zero) {
                                rk_g_off[r][idx] = off;
                                off += pr->n_layers * pr->layer_bytes_per_block();
                            }
                        }
                    }
                    /* Shared head-span resolution for PagedGroup, RAD_KV_LINEAR, and RAD_KV_WINDOW:
                     * fills per-rank byte offsets and total_layer_bytes when every rank declares
                     * rad_kv_group_head_span; returns false to fall back to contiguous/replicated. */
                    auto resolve_head_span = [&](int32_t g, const std::vector<int64_t>& rlb,
                                                 bool rep, std::vector<int64_t>* rlo,
                                                 int64_t* per_h_out, int64_t* total_out) -> bool {
                        bool all_span = true;
                        int64_t per_h = 0, nh_all = -1;
                        for (size_t r = 0; r < ranks_.size(); ++r) {
                            const KVGroupPlan* pr = ranks_[r]->kv.plan(g);
                            if (!pr || pr->head_off < 0 || pr->n_head_all <= 0) all_span = false;
                            else if (nh_all < 0) nh_all = pr->n_head_all;
                            else if (nh_all != pr->n_head_all) all_span = false;
                            if (per_h == 0 && rlb[r] > 0 &&
                                (size_t)g < ranks_[r]->program.kv_groups.size()) {
                                const int64_t nh = ranks_[r]->program.kv_groups[(size_t)g].decl.n_head_kv;
                                if (nh > 0 && rlb[r] % nh == 0) per_h = rlb[r] / nh;
                            }
                        }
                        if (per_h_out) *per_h_out = per_h;
                        if (!all_span || per_h <= 0 || nh_all <= 0) return false;
                        rlo->assign(ranks_.size(), 0);
                        for (size_t r = 0; r < ranks_.size(); ++r)
                            (*rlo)[r] = rep ? 0 : ranks_[r]->kv.plan(g)->head_off * per_h;
                        *total_out = nh_all * per_h;
                        return true;
                    };
                    for (size_t idx = 0; idx < paged_cg.size(); ++idx) {
                        const int32_t g = paged_cg[idx];
                        const KVGroupPlan* p0 = ranks_[0]->kv.plan(g);
                        ParcelLayout::PagedGroup pg;
                        pg.n_layers = p0->n_layers;
                        pg.block_size = p0->block_size;
                        bool rep = false;
                        for (size_t r = 0; r < ranks_.size(); ++r) {
                            const KVGroupPlan* pr = ranks_[r]->kv.plan(g);
                            if (pr && pr->replicated) rep = true;
                        }
                        pg.replicated = rep;
                        pg.rank_group_off.resize(ranks_.size(), 0);
                        pg.rank_host_off.resize(ranks_.size(), 0);
                        pg.rank_layer_off.assign(ranks_.size(), 0);
                        pg.rank_layer_bytes.assign(ranks_.size(), 0);
                        for (size_t r = 0; r < ranks_.size(); ++r) {
                            pg.rank_group_off[r] = rk_g_off[r][idx];
                            pg.rank_host_off[r] = rep
                                ? rk_g_off[0][idx]
                                : layout.own_off[r] + (rk_g_off[r][idx] - layout.rep_bytes);
                            const KVGroupPlan* pr = ranks_[r]->kv.plan(g);
                            pg.rank_layer_bytes[r] = (pr && !pr->zero) ? pr->layer_bytes_per_block() : 0;
                        }
                        pg.pre_group_off = pg.rank_host_off[0];
                        if (!resolve_head_span(g, pg.rank_layer_bytes, rep, &pg.rank_layer_off,
                                               &pg.per_head_bytes, &pg.total_layer_bytes)) {
                            int64_t run_off = 0;
                            for (size_t r = 0; r < ranks_.size(); ++r) {
                                pg.rank_layer_off[r] = rep ? 0 : run_off;
                                if (!rep) run_off += pg.rank_layer_bytes[r];
                            }
                            pg.total_layer_bytes = rep ? pg.rank_layer_bytes[0] : run_off;
                        }
                        mix_bi(pg.n_layers);
                        mix_bi(pg.block_size);
                        mix_bi(pg.per_head_bytes);
                        mix_bi(pg.total_layer_bytes);
                        parcel_layout_.paged_groups.push_back(std::move(pg));
                    }
                    /* 2. Snapshot groups (stateful first, then win_snap; matches KVManager::checkpoint_copy_at). */
                    if (ck_slot_bytes > 0) {
                        std::vector<int64_t> rk_off(ranks_.size(), 0);
                        const size_t np = ranks_[0]->kv.plans().size();
                        for (size_t g = 1; g < np; ++g) {
                            const KVGroupPlan& p0 = ranks_[0]->kv.plans()[g];
                            if (!p0.stateful()) continue;
                            ParcelLayout::SnapGroup sg;
                            sg.kind = p0.kind;
                            sg.ck_dtype = p0.ck_dtype;
                            sg.n_layers = p0.n_layers;
                            sg.conv_slots = p0.conv_slots;
                            sg.drafter = p0.drafter;
                            sg.rank_off.assign(ranks_.size(), 0);
                            sg.rank_layer_bytes.assign(ranks_.size(), 0);
                            int64_t sum_lb = 0;
                            for (size_t r = 0; r < ranks_.size(); ++r) {
                                const KVGroupPlan& pr = ranks_[r]->kv.plans()[g];
                                const int64_t lb = pr.ck_layer_bytes_per_state();
                                sg.rank_off[r] = rk_off[r];
                                sg.rank_layer_bytes[r] = lb;
                                rk_off[r] += pr.n_layers * lb;
                                sum_lb += lb;
                            }
                            if (p0.kind == RAD_KV_CONV &&
                                g < ranks_[0]->program.kv_groups.size()) {
                                const KVGroupInfo& ki0 = ranks_[0]->program.kv_groups[g];
                                sg.conv_width = ki0.decl.conv_width;
                                sg.elem_bytes = rad_dtype_bytes(
                                    p0.ck_dtype ? p0.ck_dtype : ki0.decl.dtype, 1);
                                const int layer0 = ki0.layers.empty() ? -1 : ki0.layers[0];
                                std::vector<std::vector<int64_t>> rk_parts(ranks_.size());
                                /* A window every rank declares whole (head span [0, all)) is
                                 * replicated, with no conv weight to read that from. */
                                bool whole = true;
                                for (size_t r = 0; r < ranks_.size(); ++r) {
                                    const KVGroupPlan* pr = ranks_[r]->kv.plan((int32_t)g);
                                    if (!pr || pr->head_off != 0 || pr->n_head_all <= 0 ||
                                        g >= ranks_[r]->program.kv_groups.size() ||
                                        ranks_[r]->program.kv_groups[g].decl.n_head_kv !=
                                            pr->n_head_all)
                                        whole = false;
                                }
                                if (whole) sg.replicated = true;
                                bool all_parts_ok = !whole && (layer0 >= 0 && sg.conv_width > 0);
                                for (size_t r = 0; r < ranks_.size() && all_parts_ok; ++r) {
                                    if (g >= ranks_[r]->program.kv_groups.size()) {
                                        all_parts_ok = false;
                                        break;
                                    }
                                    const KVGroupInfo& kir = ranks_[r]->program.kv_groups[g];
                                    const int64_t r_ch = kir.decl.n_head_kv * kir.decl.head_dim;
                                    bool found = false;
                                    for (size_t wi = 1; wi < ranks_[r]->program.weights.size(); ++wi) {
                                        const WeightInfo& w = ranks_[r]->program.weights[wi];
                                        if (w.decl.group.layer != layer0 ||
                                            w.decl.group.expert >= 0 ||
                                            w.decl.rank != 2 ||
                                            w.decl.shape[0] != r_ch ||
                                            w.decl.shape[1] != sg.conv_width)
                                            continue;
                                        found = true;
                                        if (w.decl.shard == RAD_SHARD_NONE) {
                                            sg.replicated = true;
                                        } else if (w.decl.shard == RAD_SHARD_ROW) {
                                            std::vector<int64_t> parts;
                                            if (w.decl.n_row_parts > 0) {
                                                for (int pi = 0; pi < w.decl.n_row_parts; ++pi)
                                                    parts.push_back(w.decl.row_parts[pi]);
                                            } else {
                                                parts.push_back(r_ch);
                                            }
                                            int64_t psum = 0;
                                            for (int64_t c : parts) psum += c;
                                            if (psum == r_ch) rk_parts[r] = std::move(parts);
                                            else all_parts_ok = false;
                                        } else {
                                            all_parts_ok = false;
                                        }
                                        break;
                                    }
                                    if (!found) all_parts_ok = false;
                                }
                                if (all_parts_ok && !sg.replicated && !rk_parts[0].empty()) {
                                    sg.rank_conv_parts = rk_parts;
                                    bool all_eq = true;
                                    for (size_t r = 1; r < ranks_.size(); ++r)
                                        if (rk_parts[r] != rk_parts[0]) all_eq = false;
                                    if (all_eq) sg.conv_parts = rk_parts[0];
                                }
                                sg.total_layer_bytes = sg.replicated ? sg.rank_layer_bytes[0] : sum_lb;
                            } else {
                                if (!resolve_head_span((int32_t)g, sg.rank_layer_bytes, false,
                                                       &sg.rank_layer_off, nullptr,
                                                       &sg.total_layer_bytes))
                                    sg.total_layer_bytes = sum_lb;
                            }
                            mix_bi((int64_t)sg.kind);
                            mix_bi((int64_t)sg.ck_dtype);
                            mix_bi(sg.n_layers);
                            mix_bi(sg.conv_width);
                            mix_bi(sg.elem_bytes);
                            mix_bi(sg.drafter ? 1 : 0);
                            parcel_layout_.snap_groups.push_back(std::move(sg));
                        }
                        for (size_t g = 1; g < np; ++g) {
                            const KVGroupPlan& p0 = ranks_[0]->kv.plans()[g];
                            bool any_win = false;
                            bool rep = false;
                            for (size_t r = 0; r < ranks_.size(); ++r) {
                                const KVGroupPlan& pr = ranks_[r]->kv.plans()[g];
                                if (pr.win_snap && !pr.zero && pr.n_layers > 0) any_win = true;
                                if (pr.replicated) rep = true;
                            }
                            if (!any_win) continue;
                            ParcelLayout::SnapGroup sg;
                            sg.kind = RAD_KV_WINDOW;
                            sg.group_idx = (int32_t)g;
                            sg.ck_dtype = p0.ck_dtype;
                            sg.n_layers = p0.n_layers;
                            sg.window_blocks = p0.window_blocks;
                            sg.drafter = p0.drafter;
                            sg.replicated = rep;
                            sg.rank_off.assign(ranks_.size(), 0);
                            sg.rank_layer_bytes.assign(ranks_.size(), 0);
                            int64_t sum_lb = 0;
                            for (size_t r = 0; r < ranks_.size(); ++r) {
                                const KVGroupPlan& pr = ranks_[r]->kv.plans()[g];
                                const int64_t lb = (pr.win_snap && !pr.zero) ? pr.layer_bytes_per_block() : 0;
                                sg.rank_off[r] = rk_off[r];
                                sg.rank_layer_bytes[r] = lb;
                                rk_off[r] += pr.window_blocks * pr.n_layers * lb;
                                sum_lb += lb;
                            }
                            if (!resolve_head_span((int32_t)g, sg.rank_layer_bytes, rep,
                                                   &sg.rank_layer_off, nullptr,
                                                   &sg.total_layer_bytes))
                                sg.total_layer_bytes = sg.replicated ? sg.rank_layer_bytes[0] : sum_lb;
                            mix_bi((int64_t)sg.kind);
                            mix_bi((int64_t)sg.ck_dtype);
                            mix_bi(sg.n_layers);
                            mix_bi(sg.window_blocks);
                            mix_bi(sg.total_layer_bytes);
                            mix_bi(sg.drafter ? 1 : 0);
                            parcel_layout_.snap_groups.push_back(std::move(sg));
                        }
                    }

                    uint64_t c_sig = kFnv1a64Basis;
                    auto mix_cs = [&](const std::string& v) {
                        mix_into(c_sig, v.data(), v.size());
                        const int64_t sep = -1;
                        mix_into(c_sig, &sep, sizeof sep);
                    };
                    mix_cs(cfg_.model);
                    mix_cs(meta_.name ? meta_.name : "");
                    parcel_layout_.slot_bytes    = slot_bytes;
                    parcel_layout_.block_tokens  = tc.block_tokens;
                    parcel_layout_.snap_bytes    = ck_slot_bytes;
                    parcel_layout_.sig           = sig;
                    parcel_layout_.base_sig      = base_sig;
                    parcel_layout_.container_sig = c_sig;
                    parcel_layout_.mixed_quant   = cfg_.handoff_mixed_quant;
                    if (cfg_.handoff_pool_mib > 0) {
                        auto pool = std::make_shared<ParcelPool>();
                        const int64_t parcels = ParcelPool::parcels_for(cfg_.max_seqs);
                        const int ps = pool->open(parcel_layout_, cfg_.handoff_pool_mib << 20, parcels);
                        if (ps != RAD_OK) {
                            RAD_ERR("--handoff-pool-mib %lld: the host did not pin %s for computed "
                                    "prompts on their way out (%s)", (long long)cfg_.handoff_pool_mib,
                                    humanb(cfg_.handoff_pool_mib << 20).c_str(), rad_strerror(ps));
                            return ps;
                        }
                        parcel_pool_ = std::move(pool);
                        handoff_host_bytes_ = parcel_pool_->stats().cap_bytes;
                        RAD_INFO("handoff: this engine prefills for another -- %s of pinned host "
                                 "memory holds computed prompts on their way out (%lld tokens of "
                                 "%s a %lld-token block, and %lld snapshot(s) of %s)",
                                 humanb(parcel_pool_->stats().cap_bytes).c_str(),
                                 (long long)(parcel_pool_->blocks().capacity() * tc.block_tokens),
                                 humanb(slot_bytes).c_str(), (long long)tc.block_tokens,
                                 (long long)(ck_slot_bytes > 0 ? parcels : 0),
                                 humanb(ck_slot_bytes).c_str());
                    }
                    if (!cfg_.prefill_model.empty() && cfg_.handoff_p2p_mib > 0) {
                        std::vector<int64_t> rk_eb(ranks_.size(), 0);
                        for (size_t i = 0; i < ranks_.size(); ++i)
                            rk_eb[i] = ranks_[i]->tierx.entry_bytes();
                        auto p2p = std::make_shared<P2PParcelArena>();
                        const int ps = p2p->open(parcel_layout_.devices, rk_eb,
                                                 cfg_.handoff_p2p_mib << 20);
                        if (ps != RAD_OK) {
                            RAD_WARN("--handoff-p2p-mib %lld: could not open P2P VRAM staging "
                                     "(%s); falling back to pinned host parcels",
                                     (long long)cfg_.handoff_p2p_mib, rad_strerror(ps));
                        } else {
                            p2p_parcel_arena_ = p2p;
                            const bool stream_ok = p2p->capacity_slots() >= 2;
                            if (stream_ok)
                                p2p_stream_sink_ = std::make_shared<P2PStreamSink>([this] { sched_.wake(); });
                            if (cfg_.handoff_p2p_mib >= 16 && parcel_layout_.snap_bytes > 0) {
                                std::vector<int64_t> rk_ck(ranks_.size(), 0);
                                std::vector<RadStream> rk_st(ranks_.size(), nullptr);
                                int64_t max_ck = 0;
                                for (size_t i = 0; i < ranks_.size(); ++i) {
                                    rk_ck[i] = ranks_[i]->kv.checkpoint_bytes();
                                    rk_st[i] = ranks_[i]->ctx.stream();
                                    if (rk_ck[i] > max_ck) max_ck = rk_ck[i];
                                }
                                if (max_ck > 0) {
                                    int64_t want_snaps = std::min<int64_t>(
                                        4, std::max<int64_t>(2, (128LL << 20) / max_ck));
                                    int ss = p2p->open_snaps(rk_ck, want_snaps, rk_st);
                                    if (ss == RAD_E_NOMEM && want_snaps > 1)
                                        ss = p2p->open_snaps(rk_ck, 1, rk_st);
                                    if (ss == RAD_OK) {
                                        RAD_INFO("handoff: P2P VRAM snapshot staging opened on "
                                                 "decode card(s) -- %s a card (%lld slot(s) of %s "
                                                 "a rank; direct GPU-to-GPU GDN/window handoff)",
                                                 humanb(p2p->snap_bytes_per_card()).c_str(),
                                                 (long long)p2p->capacity_snaps(),
                                                 humanb(rk_ck[0]).c_str());
                                    } else {
                                        RAD_WARN("handoff: could not open P2P VRAM snapshot "
                                                 "staging (%s); snapshots will cross via host RAM",
                                                 rad_strerror(ss));
                                    }
                                }
                            }
                            parcel_layout_.p2p_arena = p2p;
                            parcel_layout_.p2p_stream_sink = p2p_stream_sink_;
                            RAD_INFO("handoff: P2P VRAM staging opened on decode card(s) -- %s a "
                                     "card (%lld tokens in %lld slots of %s a rank; %s)",
                                     humanb(p2p->cap_bytes_per_card()).c_str(),
                                     (long long)(p2p->capacity_slots() * tc.block_tokens),
                                     (long long)p2p->capacity_slots(),
                                     humanb(rk_eb.empty() ? 0 : rk_eb[0]).c_str(),
                                     stream_ok ? "chunk streaming enabled"
                                               : "non-streaming, <2 slots");
                        }
                    }
                }
            }
            if ((cfg_.handoff_pool_mib > 0 || !cfg_.prefill_model.empty()) &&
                !parcel_layout_.valid())
                RAD_WARN("handoff: %s needs the host tier's transfer, which is off here "
                         "(--prefix-cache-mib sizes it): a handoff is its gather on the prefill "
                         "end and its scatter on the decode end. Prompts are computed where they "
                         "are generated.",
                         cfg_.handoff_pool_mib > 0 ? "--handoff-pool-mib" : "--prefill-model");
            /* Attached even when nothing moves: a null `tiers_` would also disable the session
             * record. With zero caps every call is bookkeeping only. */
            ranks_[0]->prefix.set_tiers(&T);
            /* Logged whether the tiers are on or off. */
            RAD_INFO("%s", T.report().c_str());
        }
    }

    RAD_INFO("kv: %s", ranks_[0]->kv.report().c_str());
    kvstream_report(stream, stream_host, (int)ranks_.size());
    /* The prefix cache's report: on or off, groups covered and skipped. It names the two things
     * that silently disable caching on a hybrid model: a windowed group cannot be served a prefix,
     * and a linear model with no checkpoint interval replays from zero. */
    RAD_INFO("%s", ranks_[0]->prefix.report().c_str());

    /* Can the pool hold one max-length sequence? The context limit and KV pool come from unrelated
     * flags; otherwise such a request is accepted and then refused at admission with a message
     * about blocks. Only full paged groups apply: a window group costs the window, and a linear
     * group is O(1) in context. A runtime-window (RAD_KV_RING) group is not checked here either:
     * it is sized for the whole context plus one ring a sequence and its tokens are a per-sequence
     * reference rather than the pool's capacity, so the comparison would be about the wrong
     * number. */
    {
        const int64_t want = cfg_.max_ctx ? cfg_.max_ctx : meta_.n_ctx_train;
        const KVManager& kv = ranks_[0]->kv;
        for (int32_t g = 0; g < kv.n_groups(); ++g) {
            const KVGroupPlan* p = kv.plan(g);
            if (!p || !p->paged() || p->window_blocks > 0 || p->runtime_win) continue;
            const int64_t cap = p->n_blocks * p->block_size;
            if (cap >= want) continue;
            /* A hard limit, unlike the backing ratio (how much of every-sequence-at-max_ctx the
             * pool backs, a provisioning choice reported in vram_budget.cpp): a pool that cannot
             * hold one max-length sequence accepts requests that can never complete.
             *
             * For an image generator the sequence is a conditioning, which its driver refuses at
             * admission; warn in those terms. */
            if (ranks_[0]->program.is_audio_generator()) {
                RAD_WARN("kv group '%s' holds %lld rows: a request needs its prompt and every "
                         "frame it may make, both branches, up to %lld rows a branch, so a long "
                         "piece is refused at once rather than cut short. Ask for shorter "
                         "pieces, use --kv-cache-dtype i8, or add ranks.",
                         p->name.c_str(), (long long)cap, (long long)want);
                continue;
            }
            if (ranks_[0]->program.is_generator()) {
                RAD_WARN("kv group '%s' holds %lld rows: a conditioning longer than that -- a "
                         "prompt with its pictures, up to %lld rows -- is refused. A picture "
                         "costs a latent row per 16x16 pixels of the reference area; more ranks "
                         "give the cache more room.",
                         p->name.c_str(), (long long)cap, (long long)want);
                continue;
            }
            RAD_WARN("kv group '%s' holds %lld tokens but the context limit is %lld, so a "
                     "prompt longer than %lld tokens is refused (400) and a reply that grows past "
                     "it fails (kv_exhausted). Give the cache about %lld MiB "
                     "more (a larger --host-pool-mib takes experts off the card), use "
                     "--kv-cache-dtype i8, or lower --max-model-len to %lld",
                     p->name.c_str(), (long long)cap, (long long)want, (long long)cap,
                     (long long)(((want - cap) / p->block_size * p->bytes_per_block) >> 20),
                     (long long)cap);
        }
    }
    return RAD_OK;
}

}  /* namespace rad */
