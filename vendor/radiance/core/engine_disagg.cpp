/* engine_disagg.cpp -- disaggregated prefill handoff, export pump, and stream import.
 *
 * Extracted from core/engine.cpp; shares only Engine's fields and engine_priv.h.
 */
#include "engine_priv.h"
#include "device/device.h"
#include "sched/scheduler.h"
#include "util/rowpool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

namespace rad {

/* ------------------------------------------------------------------ disaggregated prefill */
/* docs/DISAGG.md. The prefill end's half is a copy out that belongs to a request instead of to the
 * idle tiers; the decode end's half is a restore whose bytes come from a parcel instead of the
 * tiers' arena. Both run on the step thread through the tiers' own TierExec, so they inherit its
 * ordering: a copy out waits for everything the compute stream had been given, and the step that
 * reads restored blocks waits for the restore. */

int64_t Engine::handoff_point(int64_t n_prompt) const {
    if (!parcel_layout_.valid() || !cfg_.prefix_cache || ranks_.empty()) return 0;
    /* State with no snapshot store: a hit resumes nowhere, with or without a parcel. */
    if (ranks_[0]->kv.checkpoint_bytes() > 0 && parcel_layout_.snap_bytes <= 0) return 0;
    /* --prefix-resume exact with nothing to snapshot: a hit steps back to the cold run's chunk
     * grid (Scheduler::admit_one), so this engine would compute up to a chunk again. */
    if (geo_.exact && parcel_layout_.snap_bytes <= 0) return 0;
    const int64_t q = std::lcm(std::max<int64_t>(geo_.quantum, 1), parcel_layout_.block_tokens);
    const int64_t own = std::max<int64_t>(1, sched_.draft_refill());
    const int64_t h = (n_prompt - own) / q * q;
    return h >= std::max<int64_t>(cfg_.handoff_min_tokens, q) ? h : 0;
}

bool Engine::handoff_range(const std::vector<int32_t>& prompt, int64_t* from, int64_t* to) {
    const int64_t h = handoff_point((int64_t)prompt.size());
    if (h <= 0) return false;
    static const std::vector<MMContentKey> kNoMedia;
    int64_t held = 0, reuse = 0;
    {
        const auto lk = sched_.hold();
        reuse = ranks_[0]->prefix.probe(prompt, kNoMedia, h, &held);
    }
    if (h - reuse < cfg_.handoff_min_tokens) return false;
    *from = std::min(held, h);
    *to = h;
    return true;
}

bool Engine::enable_handoff_p2p(const ParcelLayout& want) {
    if (!want.p2p_arena || !want.p2p_arena->enabled()) return false;
    if ((int32_t)parcel_layout_.devices.size() != parcel_layout_.tp ||
        (int32_t)want.devices.size() != want.tp ||
        want.p2p_arena->tp() != want.tp)
        return false;
    bool exact_paged = parcel_layout_.paged_exact_match(want);
    if (exact_paged) {
        for (int32_t r = 0; r < want.tp; ++r) {
            if ((size_t)r >= ranks_.size() ||
                want.p2p_arena->rank_entry_bytes(r) != ranks_[(size_t)r]->tierx.entry_bytes()) {
                exact_paged = false;
                break;
            }
        }
    }
    if (!exact_paged) {
        if (parcel_layout_.paged_groups.size() != want.paged_groups.size()) return false;
        for (size_t gi = 0; gi < want.paged_groups.size(); ++gi) {
            if ((int32_t)parcel_layout_.paged_groups[gi].rank_group_off.size() != parcel_layout_.tp ||
                (int32_t)want.paged_groups[gi].rank_group_off.size() != want.tp ||
                (int32_t)want.paged_groups[gi].rank_layer_off.size() != want.tp ||
                (int32_t)want.paged_groups[gi].rank_layer_bytes.size() != want.tp)
                return false;
        }
    }

    std::lock_guard<std::mutex> lk(p2p_peers_mu_);
    auto ensure_pair = [&](int pre_dev, int dec_dev) -> bool {
        if (pre_dev < 0 || dec_dev < 0 || pre_dev == dec_dev) return false;
        for (const auto& pr : p2p_peers_ok_)
            if (pr.first == pre_dev && pr.second == dec_dev) return true;
        if (dev_peer_access(pre_dev, dec_dev) != 1) return false;
        if (rad_dev_enable_peer(pre_dev, dec_dev) != RAD_OK) return false;
        p2p_peers_ok_.emplace_back(pre_dev, dec_dev);
        return true;
    };
    const bool exact_snap = parcel_layout_.geom_matches(want);
    std::vector<std::pair<int32_t, int32_t>> needed;
    auto add_pair = [&](int32_t pr, int32_t dr) {
        for (const auto& kv : needed) if (kv.first == pr && kv.second == dr) return;
        needed.emplace_back(pr, dr);
    };
    std::vector<ParcelSliceSpan> spans;
    if (exact_paged) {
        for (int32_t r = 0; r < want.tp; ++r) add_pair(r, r);
    } else {
        for (size_t gi = 0; gi < want.paged_groups.size(); ++gi) {
            const auto& pg = parcel_layout_.paged_groups[gi];
            const auto& dg = want.paged_groups[gi];
            for (int32_t dr = 0; dr < want.tp; ++dr) {
                if (!parcel_intersect_intervals(pg.rank_layer_off, pg.rank_layer_bytes,
                                                dg.rank_layer_off[(size_t)dr],
                                                dg.rank_layer_bytes[(size_t)dr], &spans))
                    return false;
                for (const ParcelSliceSpan& sp : spans) add_pair(sp.pre_rank, dr);
            }
        }
    }
    /* Whenever snapshots take the sliced P2P path (!geom_matches, including same-TP conv padding
     * where replicated snap groups are pushed by rank 0 to all decode ranks), enable every
     * (pre_rank, dec_rank) pair that exchanges snapshot bytes. */
    if (!exact_snap && parcel_layout_.snap_groups.size() == want.snap_groups.size()) {
        std::vector<ParcelSnapSpan> s_spans;
        for (size_t gi = 0; gi < want.snap_groups.size(); ++gi) {
            const auto& pg = parcel_layout_.snap_groups[gi];
            const auto& dg = want.snap_groups[gi];
            const bool ok = dg.kind == RAD_KV_CONV
                ? ParcelLayout::conv_slice_spans(pg, parcel_layout_.tp, dg, want.tp, &s_spans)
                : ParcelLayout::snap_slice_spans(pg, parcel_layout_.tp, dg, want.tp, &s_spans);
            if (ok)
                for (const ParcelSnapSpan& sp : s_spans) add_pair(sp.pre_rank, sp.dec_rank);
        }
    }
    if (needed.empty()) return false;
    for (const auto& kv : needed)
        if (!ensure_pair(parcel_layout_.devices[(size_t)kv.first],
                         want.devices[(size_t)kv.second]))
            return false;
    /* Register a wake callback on decode's P2P arena once so prefill wakes immediately when
     * decode recycles staging slots instead of polling under backpressure. Unregistered in
     * ~Engine() before sched_ is destroyed. */
    bool have_wake = false;
    for (auto it = p2p_arena_wakes_.begin(); it != p2p_arena_wakes_.end(); ) {
        auto a = it->first.lock();
        if (!a) { it = p2p_arena_wakes_.erase(it); continue; }
        if (a.get() == want.p2p_arena.get()) { have_wake = true; break; }
        ++it;
    }
    if (!have_wake) {
        const uint64_t wid = want.p2p_arena->add_wake([this] {
            notify_export_pump();
            sched_.wake();
        });
        if (wid != 0) p2p_arena_wakes_.emplace_back(want.p2p_arena, wid);
    }
    return true;
}

std::shared_ptr<KVParcel> Engine::parcel_take(int64_t first_token, int64_t n_tokens,
                                              const ParcelLayout& want) {
    if (!parcel_pool_ || !parcel_layout_.valid()) return nullptr;
    if (!parcel_layout_.matches(want, want.mixed_quant)) {
        hand_.import_refused.fetch_add(1);
        if (parcel_layout_.compatible_with(want)) {
            if (!take_mixed_warned_.exchange(true)) {
                RAD_WARN("handoff: the prefill and decode ends serve different containers with the "
                         "same architecture, vocabulary and KV/state layout; set --handoff-mixed-quant "
                         "(handoff-mixed-quant: true) on the decode end to enable disaggregated "
                         "quantization across containers. Prompts are computed on the decode end. "
                         "Said once.");
            }
        } else if (!take_warned_.exchange(true)) {
            std::string why;
            (void)parcel_layout_.can_slice_to(want, &why);
            RAD_WARN("handoff: a decode end asked for a parcel of another layout than this "
                     "prefill end's (TP=%d %s a slot for %lld tokens and %s of state, here TP=%d "
                     "%s, %lld and %s): the two ends must match on architecture, vocabulary, "
                     "cache dtypes, rotary scaling and state layout (same --tp, or TP=1 prefill "
                     "-> TP=N decode). Refused: %s. Its prompts are computed on the decode end. "
                     "Said once.",
                     (int)want.tp,
                     humanb(want.slot_bytes).c_str(), (long long)want.block_tokens,
                     humanb(want.snap_bytes).c_str(),
                     (int)parcel_layout_.tp,
                     humanb(parcel_layout_.slot_bytes).c_str(),
                     (long long)parcel_layout_.block_tokens,
                     humanb(parcel_layout_.snap_bytes).c_str(), why.c_str());
        }
        return nullptr;
    }
    if (enable_handoff_p2p(want)) {
        if (auto p = parcel_pool_->take_p2p(want, first_token, n_tokens)) {
            if (!take_p2p_noted_.exchange(true)) {
                RAD_INFO("handoff: direct GPU-to-GPU P2P VRAM push active (TP=%d prefill -> "
                         "TP=%d decode, %s/card decode staging)",
                         (int)parcel_layout_.tp, (int)want.tp,
                         humanb(want.p2p_arena->cap_bytes_per_card()).c_str());
            }
            return p;
        }
    }
    return parcel_pool_->take(first_token, n_tokens);
}

Engine::HandoffStats Engine::handoff_stats() const {
    HandoffStats s;
    s.exports = hand_.exports.load();
    s.export_failed = hand_.export_failed.load();
    s.export_bytes = hand_.export_bytes.load();
    s.export_ns = hand_.export_ns.load();
    s.imports = hand_.imports.load();
    s.import_entries = hand_.import_entries.load();
    s.import_bytes = hand_.import_bytes.load();
    s.import_ns = hand_.import_ns.load();
    s.import_refused = hand_.import_refused.load();
    s.import_short = hand_.import_short.load();
    s.import_failed = hand_.import_failed.load();
    s.p2p_stream_chunks_out = hand_.p2p_stream_chunks_out.load();
    s.p2p_stream_chunks_in = hand_.p2p_stream_chunks_in.load();
    s.p2p_backpressure_ns = hand_.p2p_backpressure_ns.load();
    if (p2p_parcel_arena_ && p2p_parcel_arena_->enabled()) {
        s.p2p_ring_cap_slots = p2p_parcel_arena_->capacity_slots();
        s.p2p_ring_free_slots = p2p_parcel_arena_->free_slots_count();
    }
    if (parcel_pool_) s.pool = parcel_pool_->stats();
    return s;
}

void Engine::export_pump_start() {
    if (export_thread_.joinable()) return;
    {
        std::lock_guard<std::mutex> qlk(export_q_mu_);
        export_stop_ = false;
    }
    export_thread_ = std::thread([this] { export_pump_loop(); });
}

void Engine::export_pump_stop() {
    if (!export_thread_.joinable()) return;
    {
        std::lock_guard<std::mutex> qlk(export_q_mu_);
        export_stop_ = true;
    }
    export_q_cv_.notify_all();
    export_thread_.join();
}

void Engine::drain_export_pump() {
    if (!export_thread_.joinable()) return;
    std::unique_lock<std::mutex> qlk(export_q_mu_);
    export_done_cv_.wait(qlk, [&] {
        return export_inflight_.load(std::memory_order_acquire) == 0;
    });
}

void Engine::notify_export_pump() {
    {
        std::lock_guard<std::mutex> qlk(export_q_mu_);
    }
    export_q_cv_.notify_all();
}

void Engine::export_pump_loop() {
    EngineScope es(owner_, cfg_.served_model_name.c_str());
    for (;;) {
        Export x;
        {
            std::unique_lock<std::mutex> qlk(export_q_mu_);
            export_q_cv_.wait(qlk, [&] { return export_stop_ || !export_q_.empty(); });
            if (export_q_.empty()) {
                if (export_stop_) break;
                continue;
            }
            x = std::move(export_q_.front());
            export_q_.pop_front();
        }
        export_run_one(x);
        /* Recycle ExportEvents once this is the final sub-chunk holding it (FIFO single worker). */
        if (x.ready_ev && x.ready_ev.use_count() == 1) {
            std::lock_guard<std::mutex> qlk(export_q_mu_);
            if (export_ev_pool_.size() < 16)
                export_ev_pool_.push_back(std::move(x.ready_ev));
        }
        x.ready_ev.reset();
        const int64_t rem = export_inflight_.fetch_sub(1, std::memory_order_acq_rel) - 1;
        if (rem == 0) {
            {
                std::lock_guard<std::mutex> qlk(export_q_mu_);
            }
            export_done_cv_.notify_all();
            sched_.wake();
        }
    }
}

int Engine::export_plan_kv_locked(const Export& x, std::vector<TierJob>* jobs) {
    KVParcel& p = *x.parcel;
    Rank& lead = *ranks_[0];
    const PrefixCache& pc = lead.prefix;
    if (p.layout != parcel_layout_ || (!p.arena() && !p.p2p_arena)) return RAD_E_SHAPE;
    const std::vector<int32_t>& cg = pc.cached_groups();
    const int64_t from_e = x.from_entry, to_e = x.to_entry;
    const int64_t n = to_e - from_e;
    if (n < 0 || cg.empty() || from_e < p.first_entry() || to_e > p.end_entry() ||
        p.end_entry() * pc.block_size() != p.n_tokens)
        return RAD_E_INVAL;
    if (p.p2p_streaming) {
        if ((int64_t)x.chunk_slots.size() != n) return RAD_E_STATE;
    } else {
        if ((int64_t)p.slots.size() < (to_e - p.first_entry())) return RAD_E_STATE;
    }

    /* The chunk's entries from the sequence's own tables, in the entry's block order
     * (PrefixCache::entry_groups). The sequence holds these blocks until the copy has landed, so
     * nothing is asked of the cache: it may not have published the prompt yet. */
    jobs->assign((size_t)n, TierJob{});
    for (int64_t e = 0; e < n; ++e) {
        TierJob& j = (*jobs)[(size_t)e];
        j.kind = TierJob::Kind::WriteBack;
        j.host_slot = p.p2p_streaming
            ? x.chunk_slots[(size_t)e]
            : p.slots[(size_t)((from_e - p.first_entry()) + e)];
        j.bytes = p.layout.slot_bytes;
    }
    for (size_t g = 0; g < cg.size(); ++g) {
        const int64_t per = pc.blocks_per_entry(g);
        if (lead.kv.first_block_pos(x.id, cg[g]) != 0) { jobs->clear(); return RAD_E_STATE; }
        const std::vector<int32_t>& bt = lead.kv.block_table(x.id, cg[g]);
        if ((int64_t)bt.size() < to_e * per) { jobs->clear(); return RAD_E_STATE; }
        for (int64_t e = 0; e < n; ++e)
            for (int64_t k = 0; k < per; ++k)
                (*jobs)[(size_t)e].blocks.push_back(bt[(size_t)((from_e + e) * per + k)]);
    }
    return RAD_OK;
}

bool Engine::export_fence_async(const Export& x, bool wait_snap) {
    int st = RAD_OK;
    if (wait_snap && x.ready_ev) {
        st = sync_dev_events(x.ready_ev->ev, x.ready_ev->dev);
        if (x.ready_ev->incomplete && st >= 0) st = RAD_E_DEVICE;
    }
    const int ts = drain_tier_streams();
    if (ts < 0 && st >= 0) st = ts;
    if (st >= 0) return true;
    RAD_ERR("handoff: a failed copy out could not be stopped (%s); its parcel of %s stays out of "
            "the pool", rad_strerror(st),
            x.parcel ? humanb(x.parcel->bytes()).c_str() : "0 B");
    if (x.parcel) {
        std::lock_guard<std::mutex> qlk(export_q_mu_);
        parcel_kept_.push_back(x.parcel);
    }
    return false;
}

void Engine::export_run_one(Export& x) {
    auto count_export_fail = [&](KVParcel* p) {
        if (!p || !p->export_failed_counted.exchange(true, std::memory_order_acq_rel))
            hand_.export_failed.fetch_add(1);
    };
    auto sync_ready_events = [&]() -> int {
        return x.ready_ev ? sync_dev_events(x.ready_ev->ev, x.ready_ev->dev) : RAD_OK;
    };

    const bool snap_active = x.is_final && (x.snap_queued || (x.parcel && x.parcel->has_snapshot));

    if (x.parcel && x.parcel->p2p_streaming) {
        if (x.parcel->stream_failed.load(std::memory_order_acquire)) {
            const bool f = snap_active ? export_fence_async(x, /*wait_snap=*/true) : true;
            if (!x.chunk_slots.empty() && x.parcel->p2p_arena) {
                x.parcel->p2p_arena->free_slots(x.chunk_slots);
                x.chunk_slots.clear();
            }
            count_export_fail(x.parcel.get());
            sched_.finish_export(x.id, x.gen, RAD_E_FULL, /*fenced=*/f, x.is_final,
                                 /*copy_owned=*/false);
            return;
        }
        const int64_t n_chunk = x.to_entry - x.from_entry;
        if (n_chunk > 0 && x.chunk_slots.empty()) {
            uint64_t wait_t0 = 0;
            for (;;) {
                if (x.parcel->p2p_arena &&
                    x.parcel->p2p_arena->alloc_runs(n_chunk, &x.chunk_slots))
                    break;
                bool still_live = true;
                {
                    const auto lk = sched_.hold();
                    still_live = sched_.export_live_locked(x.id, x.gen, x.is_final);
                }
                if (!still_live) {
                    const bool f = (snap_active || x.snap_queued)
                                       ? export_fence_async(x, /*wait_snap=*/true)
                                       : true;
                    if (x.is_final && x.snap_queued)
                        sched_.finish_export_snap(x.id, x.gen, /*fenced=*/f);
                    return;
                }
                if (x.parcel->stream_failed.load(std::memory_order_acquire)) {
                    const bool f = snap_active ? export_fence_async(x, /*wait_snap=*/true) : true;
                    count_export_fail(x.parcel.get());
                    sched_.finish_export(x.id, x.gen, RAD_E_FULL, /*fenced=*/f, x.is_final,
                                         /*copy_owned=*/false);
                    return;
                }
                bool stopped = stopping_.load(std::memory_order_acquire);
                if (!stopped) {
                    std::lock_guard<std::mutex> qlk(export_q_mu_);
                    stopped = export_stop_;
                }
                const uint64_t now = rad_mono_ns();
                if (wait_t0 == 0) wait_t0 = now;
                if (stopped || now - wait_t0 >= 5000000000ull) {
                    if (!stopped) {
                        RAD_WARN("handoff: P2P streaming timed out waiting for %lld staging slot(s) "
                                 "on decode card(s)", (long long)n_chunk);
                    }
                    const bool f = snap_active ? export_fence_async(x, /*wait_snap=*/true) : true;
                    x.parcel->stream_failed.store(true, std::memory_order_release);
                    count_export_fail(x.parcel.get());
                    sched_.finish_export(x.id, x.gen, stopped ? RAD_E_CANCELLED : RAD_E_FULL,
                                         /*fenced=*/f, x.is_final, /*copy_owned=*/false);
                    return;
                }
                const uint64_t w0 = rad_mono_ns();
                {
                    std::unique_lock<std::mutex> qlk(export_q_mu_);
                    export_q_cv_.wait_for(qlk, std::chrono::milliseconds(10));
                }
                hand_.p2p_backpressure_ns.fetch_add((int64_t)(rad_mono_ns() - w0),
                                                    std::memory_order_relaxed);
            }
        }
    }

    std::vector<TierJob> jobs;
    int st = RAD_OK;
    bool live = true;
    {
        const auto lk = sched_.hold();
        live = sched_.begin_export_locked(x.id, x.gen, x.is_final);
        if (live) {
            if (x.snap_err < 0) st = x.snap_err;
            else st = export_plan_kv_locked(x, &jobs);
        }
    }
    if (!live) {
        const bool f = (snap_active || x.snap_queued)
                           ? export_fence_async(x, /*wait_snap=*/true)
                           : true;
        if (!x.chunk_slots.empty() && x.parcel && x.parcel->p2p_arena) {
            x.parcel->p2p_arena->free_slots(x.chunk_slots);
            x.chunk_slots.clear();
        }
        if (x.is_final && x.snap_queued)
            sched_.finish_export_snap(x.id, x.gen, /*fenced=*/f);
        return; /* preempted or closed meanwhile */
    }

    int res = 0;
    bool fenced = true;
    bool snap_fenced = !snap_active;
    if (st == RAD_OK && jobs.empty()) {
        if (snap_active) {
            st = sync_ready_events();
            if (x.ready_ev && x.ready_ev->incomplete && st >= 0) st = RAD_E_DEVICE;
            if (st == RAD_OK) snap_fenced = true;
        }
        if (st == RAD_OK) {
            res = 1;
            fenced = true;
        }
    } else if (st == RAD_OK) {
        std::vector<TierExec::P2PPush> p2p_push;
        if (x.parcel->is_p2p()) {
            const ParcelLayout& dec = x.parcel->p2p_target_layout;
            P2PParcelArena* pa = x.parcel->p2p_arena.get();
            p2p_push.resize(ranks_.size());
            bool exact_push = parcel_layout_.paged_exact_match(dec);
            if (exact_push) {
                for (int32_t r = 0; r < dec.tp; ++r) {
                    if ((size_t)r >= ranks_.size() ||
                        pa->rank_entry_bytes(r) != ranks_[(size_t)r]->tierx.entry_bytes()) {
                        exact_push = false;
                        break;
                    }
                }
            }
            if (exact_push) {
                for (size_t i = 0; i < ranks_.size(); ++i) {
                    TierExec::P2PPush::Target t;
                    t.arena = pa;
                    t.dec_rank = (int)i;
                    t.dec_entry_bytes = pa->rank_entry_bytes((int)i);
                    p2p_push[i].targets.push_back(std::move(t));
                }
            } else {
                /* Arbitrary heterogeneous M -> N TP slicing: each prefill rank `pr` pushes its
                 * exact disjoint byte intervals directly into each overlapping decode rank `dr`'s
                 * VRAM staging slab via 2D strided P2P posted writes. */
                std::vector<ParcelSliceSpan> spans;
                for (size_t pr = 0; pr < ranks_.size(); ++pr) {
                    for (int32_t dr = 0; dr < dec.tp; ++dr) {
                        TierExec::P2PPush::Target t;
                        t.arena = pa;
                        t.dec_rank = dr;
                        t.dec_entry_bytes = pa->rank_entry_bytes(dr);
                        for (size_t gi = 0; gi < dec.paged_groups.size(); ++gi) {
                            const ParcelLayout::PagedGroup& pg = parcel_layout_.paged_groups[gi];
                            const ParcelLayout::PagedGroup& dg = dec.paged_groups[gi];
                            const int64_t dlb = dg.rank_layer_bytes[(size_t)dr];
                            if (dlb <= 0) continue;
                            if (!parcel_intersect_intervals(pg.rank_layer_off, pg.rank_layer_bytes,
                                                            dg.rank_layer_off[(size_t)dr], dlb,
                                                            &spans))
                                continue;
                            for (const ParcelSliceSpan& sp : spans) {
                                if (sp.pre_rank != (int32_t)pr) continue;
                                TierExec::P2PPush::Group g;
                                g.pre_group_off   = pg.rank_group_off[pr];
                                g.pre_layer_bytes = pg.rank_layer_bytes[pr];
                                g.pre_slice_off   = sp.pre_off;
                                g.dec_group_off   = dg.rank_group_off[(size_t)dr];
                                g.dec_layer_bytes = dlb;
                                g.dec_slice_off   = sp.dec_off;
                                g.slice_bytes     = sp.len;
                                g.n_layers        = dg.n_layers;
                                t.groups.push_back(g);
                            }
                        }
                        if (!t.groups.empty()) p2p_push[pr].targets.push_back(std::move(t));
                    }
                }
            }
        }
        std::vector<int> copy_st(ranks_.size(), 0);
        {
            std::lock_guard<std::mutex> tlk(tierx_mu_);
            for (size_t i = 0; i < ranks_.size(); ++i) {
                if (!p2p_push.empty() && p2p_push[i].targets.empty()) {
                    copy_st[i] = 2;
                    continue;
                }
                const TierExec::P2PPush* pp = p2p_push.empty() ? nullptr : &p2p_push[i];
                RadEvent cev = (x.ready_ev && i < x.ready_ev->ev.size()) ? x.ready_ev->ev[i] : nullptr;
                const int cs = ranks_[i]->tierx.issue_copy(jobs, nullptr, x.parcel->arena(), pp, cev);
                if (cs < 0) copy_st[i] = cs;
            }
        }
        bool good = true;
        for (size_t i = 0; i < ranks_.size(); ++i) {
            if (copy_st[i] == 2) {
                if (snap_active && x.ready_ev && i < x.ready_ev->ev.size() && x.ready_ev->ev[i]) {
                    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[i]->device);
                    const int es = rad_event_sync(x.ready_ev->ev[i]);
                    copy_st[i] = es < 0 ? es : 1;
                } else {
                    copy_st[i] = 1;
                }
            } else if (copy_st[i] == 0) {
                copy_st[i] = ranks_[i]->tierx.wait_copy();
            }
            if (copy_st[i] < 0) good = false;
        }
        if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
        if (good && !(snap_active && x.ready_ev && x.ready_ev->incomplete)) {
            res = 1;
            fenced = true;
            snap_fenced = true;
        } else {
            st = RAD_E_DEVICE;
            fenced = export_fence_async(x, /*wait_snap=*/snap_active);
            snap_fenced = true;
        }
    }

    if (res <= 0 && st != RAD_OK) {
        RAD_WARN("handoff: request %llu's %s of %lld tokens could not be copied out: %s",
                 (unsigned long long)x.id, x.is_final ? "prefix" : "streamed chunk",
                 (long long)x.parcel->n_tokens, rad_strerror(st));
        if (snap_active && !snap_fenced)
            fenced = export_fence_async(x, /*wait_snap=*/true);
        res = st;
    }

    const int64_t chunk_n = std::max<int64_t>(0, x.to_entry - x.from_entry);
    if (!x.is_final) {
        int fin_st = res > 0 ? RAD_OK : (res < 0 ? res : RAD_E_DEVICE);
        if (res > 0 && x.parcel && x.parcel->p2p_stream_sink && !x.chunk_slots.empty()) {
            hand_.export_bytes.fetch_add(chunk_n * x.parcel->layout.slot_bytes);
            hand_.p2p_stream_chunks_out.fetch_add(1, std::memory_order_relaxed);
            x.parcel->streamed_entries.fetch_add(chunk_n, std::memory_order_relaxed);
            x.parcel->streamed_chunks.fetch_add(1, std::memory_order_relaxed);
            P2PStreamChunk sc;
            sc.parcel = x.parcel;
            sc.from_entry = x.from_entry;
            sc.to_entry = x.to_entry;
            sc.slots = std::move(x.chunk_slots);
            sc.prompt = x.parcel->stream_prompt;
            if (!x.parcel->p2p_stream_sink->push(std::move(sc))) {
                x.parcel->stream_failed.store(true, std::memory_order_release);
                count_export_fail(x.parcel.get());
                fin_st = RAD_E_FULL;
            }
        } else {
            if (fenced && !x.chunk_slots.empty() && x.parcel && x.parcel->p2p_arena) {
                x.parcel->p2p_arena->free_slots(x.chunk_slots);
                x.chunk_slots.clear();
            }
            if (res <= 0 && x.parcel) {
                x.parcel->stream_failed.store(true, std::memory_order_release);
                count_export_fail(x.parcel.get());
            }
        }
        sched_.finish_export(x.id, x.gen, fin_st, fenced, /*is_final=*/false);
        return;
    }

    if (x.parcel->p2p_streaming) {
        x.parcel->tail_first_entry = x.from_entry;
        x.parcel->slots = std::move(x.chunk_slots);
    }
    x.parcel->export_ns = rad_mono_ns() - x.t0;
    if (res > 0) {
        hand_.exports.fetch_add(1);
        const int64_t tail_bytes = chunk_n * x.parcel->layout.slot_bytes +
                                   (x.parcel->has_snapshot ? x.parcel->layout.snap_bytes : 0);
        hand_.export_bytes.fetch_add(tail_bytes);
        hand_.export_ns.fetch_add((int64_t)x.parcel->export_ns);
    } else {
        count_export_fail(x.parcel.get());
    }
    sched_.finish_export(x.id, x.gen, res > 0 ? RAD_OK : res, fenced, /*is_final=*/true);
}

/* A snapshot is hundreds of MiB (409 on the Gemma 4 31B at two ranks), and this copy runs on the
 * step thread under the scheduler's lock, where every sequence decoding on this engine waits for
 * it. One thread took about 30 ms over the 31B's (21 handoffs that brought the snapshot alone,
 * 0.66 s, on an EPYC 7543P). The pieces are disjoint and the memory channels carry several, so a
 * few short-lived threads cut it by their number, up to where the channels are the bound. Not
 * yet timed on that host. */
static void copy_wide(void* dst, const void* src, size_t n) {
    constexpr size_t kPiece = (size_t)32 << 20;
    const size_t want = std::min<size_t>({ (size_t)8, (size_t)row_pool_workers() + 1, n / kPiece });
    if (want <= 1) {
        std::memcpy(dst, src, n);
        return;
    }
    const size_t each = n / want;
    row_pool_run((int64_t)want, (int)want, [&](int64_t i) {
        const size_t idx = (size_t)i;
        const size_t off = idx * each;
        const size_t len = idx + 1 == want ? n - off : each;
        std::memcpy(static_cast<char*>(dst) + off, static_cast<const char*>(src) + off, len);
    });
}

/* Reserve all KV block ids for an imported chunk/parcel, or none: a cut reservation is given back
 * and retried after trimming/evicting idle cache entries (up to 3 rounds). Returns false if
 * `rescan()` reports the prompt's own chain was broken; otherwise sets `*got_out` to the reserved
 * count (equals `jobs->size()` on success). */
static bool reserve_import_jobs(TierExec& tierx, PrefixCache& pc,
                                const std::vector<int32_t>& prompt,
                                const std::vector<MMContentKey>& no_media,
                                const std::vector<int32_t>& slots, int64_t base_entry,
                                int64_t slot_bytes, std::vector<int64_t>& at,
                                std::vector<TierJob>* jobs, size_t* got_out,
                                const std::function<bool()>& rescan) {
    constexpr int kRounds = 3;
    size_t got = 0;
    for (int round = 0; round < kRounds; ++round) {
        jobs->assign(at.size(), TierJob{});
        for (size_t i = 0; i < at.size(); ++i) {
            (*jobs)[i].kind = TierJob::Kind::ToDevice;
            (*jobs)[i].host_slot = slots[(size_t)(at[i] - base_entry)];
            (*jobs)[i].bytes = slot_bytes;
        }
        tierx.reserve_restore(*jobs);
        got = 0;
        while (got < jobs->size() && !(*jobs)[got].blocks.empty()) ++got;
        if (got == jobs->size()) break;
        const int64_t lack = (int64_t)(jobs->size() - got);
        tierx.unreserve(*jobs);
        if (round + 1 == kRounds) break;
        int64_t freed = pc.trim_for(prompt, no_media, lack);
        if (freed < lack) freed += pc.evict_for(prompt, no_media, lack - freed);
        if (freed <= 0) break;
        if (!rescan()) return false;
        if (at.empty()) { got = 0; jobs->clear(); break; }
    }
    *got_out = got;
    return true;
}

void Engine::drain_stream_imports() {
    if (!p2p_stream_sink_ || !p2p_stream_sink_->pending()) return;
    const auto lk = sched_.hold();
    drain_stream_imports_locked();
}

void Engine::drain_stream_imports_locked() {
    if (!p2p_stream_sink_ || !p2p_stream_sink_->pending()) return;
    std::vector<P2PStreamChunk> chunks;
    p2p_stream_sink_->take_all(&chunks);
    if (chunks.empty()) return;

    Rank& lead = *ranks_[0];
    PrefixCache& pc = lead.prefix;
    static const std::vector<MMContentKey> kNoMedia;

    struct LaunchedChunk {
        P2PStreamChunk ch;
        std::vector<int64_t> at;
        std::vector<TierJob> jobs;
        std::vector<std::vector<char>> mine;
    };
    std::vector<LaunchedChunk> launched;
    launched.reserve(chunks.size());
    /* Earliest from_entry already launched in this batch per parcel (not yet indexed in pc). */
    std::vector<std::pair<const KVParcel*, int64_t>> batch_from;
    auto floor_for = [&](const KVParcel* p, int64_t from_e) {
        for (const auto& pr : batch_from)
            if (pr.first == p) return std::min(pr.second, from_e);
        return from_e;
    };
    auto note_batch = [&](const KVParcel* p, int64_t from_e) {
        for (auto& pr : batch_from)
            if (pr.first == p) { pr.second = std::min(pr.second, from_e); return; }
        batch_from.emplace_back(p, from_e);
    };
    auto recycle_chunk = [](P2PStreamChunk& c) {
        if (c.parcel && c.parcel->p2p_arena && !c.slots.empty()) {
            c.parcel->p2p_arena->free_slots(c.slots);
            c.slots.clear();
        }
    };

    for (P2PStreamChunk& ch : chunks) {
        if (!ch.parcel || !ch.parcel->p2p_arena || !ch.prompt || ch.slots.empty()) {
            recycle_chunk(ch);
            continue;
        }
        KVParcel& p = *ch.parcel;
        if (p.stream_failed.load(std::memory_order_acquire) ||
            !lead.tierx.enabled() || !pc.enabled() ||
            !p.layout.matches(parcel_layout_, cfg_.handoff_mixed_quant) ||
            ch.to_entry <= ch.from_entry ||
            (int64_t)ch.slots.size() != (ch.to_entry - ch.from_entry) ||
            ch.to_entry * pc.block_size() > (int64_t)ch.prompt->size()) {
            p.stream_failed.store(true, std::memory_order_release);
            recycle_chunk(ch);
            continue;
        }
        if (!import_stream_noted_) {
            import_stream_noted_ = true;
            RAD_INFO("handoff: chunk-level P2P KV streaming active (local HBM scatter + immediate "
                     "staging recycle on %zu decode rank(s), %s/card ring)", ranks_.size(),
                     humanb(p.p2p_arena->cap_bytes_per_card()).c_str());
        }

        const int64_t chain_floor = floor_for(&p, ch.from_entry);
        std::vector<int64_t> all_at, at;
        auto scan_absent = [&]() -> bool {
            all_at.clear();
            at.clear();
            pc.absent(*ch.prompt, kNoMedia, ch.to_entry, &all_at);
            if (!all_at.empty() && all_at.front() < chain_floor) return false;
            for (int64_t b : all_at)
                if (b >= ch.from_entry && b < ch.to_entry) at.push_back(b);
            return true;
        };
        if (!scan_absent()) {
            p.stream_failed.store(true, std::memory_order_release);
            recycle_chunk(ch);
            continue;
        }
        if (at.empty()) {
            recycle_chunk(ch);
            continue;
        }

        int64_t need = (int64_t)at.size() - pc.restore_room();
        if (need > 0) {
            const int64_t k = pc.trim_for(*ch.prompt, kNoMedia, need);
            if (k < need && flush_copies()) (void)pc.trim_for(*ch.prompt, kNoMedia, need - k);
            need = (int64_t)at.size() - pc.restore_room();
        }
        if (need > 0) {
            (void)pc.evict_for(*ch.prompt, kNoMedia, need);
            if (!scan_absent()) {
                p.stream_failed.store(true, std::memory_order_release);
                recycle_chunk(ch);
                continue;
            }
            if (at.empty()) {
                recycle_chunk(ch);
                continue;
            }
            need = (int64_t)at.size() - pc.restore_room();
        }
        if (need > 0) {
            p.stream_failed.store(true, std::memory_order_release);
            recycle_chunk(ch);
            continue;
        }

        std::vector<TierJob> jobs;
        size_t got = 0;
        const bool chain_ok = reserve_import_jobs(lead.tierx, pc, *ch.prompt, kNoMedia, ch.slots,
                                                  ch.from_entry, p.layout.slot_bytes, at, &jobs,
                                                  &got, scan_absent);
        if (!chain_ok || (!jobs.empty() && got < jobs.size())) {
            p.stream_failed.store(true, std::memory_order_release);
            recycle_chunk(ch);
            continue;
        }
        if (jobs.empty()) {
            recycle_chunk(ch);
            continue;
        }

        /* Enqueue fast local HBM scatter on each decode rank without spawning per-chunk OS
         * threads; all chunks in this batch share one ev_restore_ sync below. */
        const P2PParcelArena* p2p_in = p.p2p_arena.get();
        std::vector<std::vector<char>> mine(ranks_.size());
        {
            std::lock_guard<std::mutex> tlk(tierx_mu_);
            (void)lead.tierx.issue_restore(jobs, lead.ctx.stream(), &mine[0], nullptr,
                                           /*reserved=*/true, nullptr, p2p_in, 0);
            for (size_t i = 1; i < ranks_.size(); ++i) {
                std::vector<TierJob> copy_jobs = jobs;
                (void)ranks_[i]->tierx.issue_restore(copy_jobs, ranks_[i]->ctx.stream(), &mine[i],
                                                     nullptr, /*reserved=*/true, nullptr,
                                                     p2p_in, (int)i);
            }
            if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
        }

        note_batch(&p, ch.from_entry);
        LaunchedChunk lc;
        lc.ch = std::move(ch);
        lc.at = std::move(at);
        lc.jobs = std::move(jobs);
        lc.mine = std::move(mine);
        launched.push_back(std::move(lc));
    }

    if (launched.empty()) return;

    /* Wait once for ev_restore_ across all decode ranks (~0.1 ms, independent of unrelated
     * Mover / writeback transfers on the shared stream) before indexing and recycling slots. */
    const int ds = drain_restore_events();
    bool streams_drained = false;
    bool streams_fenced = false;
    for (LaunchedChunk& lc : launched) {
        KVParcel& p = *lc.ch.parcel;
        if (ds < 0) {
            /* Unfenced GPU scatter: never free reserved blocks or staging slots while any rank's
             * transfer might still read/write them. */
            p.stream_failed.store(true, std::memory_order_release);
            continue;
        }
        if (streams_drained && !streams_fenced) {
            p.stream_failed.store(true, std::memory_order_release);
            continue;
        }
        bool failed = false;
        for (size_t r = 0; r < ranks_.size() && !failed; ++r) {
            for (size_t i = 0; i < lc.jobs.size(); ++i) {
                if (i >= lc.mine[r].size() || !lc.mine[r][i]) { failed = true; break; }
            }
        }
        if (failed) {
            /* A failed issue_restore() may have returned before recording ev_restore_, so sync all
             * transfer streams explicitly before recycling KV blocks or P2P staging slots. */
            if (!streams_drained) {
                streams_fenced = drain_tier_streams() >= 0;
                streams_drained = true;
            }
            p.stream_failed.store(true, std::memory_order_release);
            if (streams_fenced) {
                lead.tierx.unreserve(lc.jobs);
                recycle_chunk(lc.ch);
            }
            continue;
        }
        std::vector<std::vector<int32_t>> blocks(lc.at.size());
        for (size_t i = 0; i < lc.jobs.size(); ++i) blocks[i] = std::move(lc.jobs[i].blocks);
        const int64_t took = pc.import_entries(*lc.ch.prompt, kNoMedia, lc.at, blocks);
        hand_.import_entries.fetch_add(took);
        hand_.import_bytes.fetch_add(took * parcel_layout_.slot_bytes);
        hand_.p2p_stream_chunks_in.fetch_add(1);
        recycle_chunk(lc.ch);
    }
}

void Engine::handoff_import(const Request& req) {
    KVParcel& p = *req.parcel_in;
    /* One attempt, whatever it brings: a refused admission asks again, and so does a second choice
     * of the same prompt. */
    if (p.imported) return;
    if (p.state.load(std::memory_order_acquire) != KVParcel::Ready) return;
    if (p2p_stream_sink_ && p2p_stream_sink_->pending()) drain_stream_imports_locked();
    p.imported = true;
    if (p.stream_failed.load(std::memory_order_acquire)) {
        hand_.import_failed.fetch_add(1);
        return;
    }
    const uint64_t t0 = rad_mono_ns();
    Rank& lead = *ranks_[0];
    PrefixCache& pc = lead.prefix;
    if (!lead.tierx.enabled() || !pc.enabled() ||
        !p.layout.matches(parcel_layout_, cfg_.handoff_mixed_quant) ||
        (!p.arena() && !p.p2p_arena)) {
        hand_.import_refused.fetch_add(1);
        if (!import_warned_) {
            import_warned_ = true;
            RAD_WARN("handoff: a parcel of another layout than this engine's was not taken in "
                     "(TP=%d %s a slot for %lld tokens and %s of state, here TP=%d %s, %lld and "
                     "%s): the two ends must match on architecture, vocabulary, cache dtypes and "
                     "state layout (same --tp, or heterogeneous TP=M prefill -> TP=N decode, and the "
                     "same container unless --handoff-mixed-quant is set). Its prompt is computed here. "
                     "Said once.",
                     (int)p.layout.tp,
                     humanb(p.layout.slot_bytes).c_str(), (long long)p.layout.block_tokens,
                     humanb(p.layout.snap_bytes).c_str(),
                     (int)parcel_layout_.tp,
                     humanb(parcel_layout_.slot_bytes).c_str(),
                     (long long)parcel_layout_.block_tokens,
                     humanb(parcel_layout_.snap_bytes).c_str());
        }
        return;
    }
    if (p.layout.container_sig != parcel_layout_.container_sig && !import_mixed_noted_) {
        import_mixed_noted_ = true;
        RAD_INFO("handoff: disaggregated quantization active -- taking prefixes from another "
                 "container with matching architecture, vocabulary and KV/state layout");
    }
    if (!p.layout.geom_matches(parcel_layout_) && !import_asym_noted_) {
        import_asym_noted_ = true;
        RAD_INFO("handoff: asymmetric parcel slicing active (TP=%d prefill -> TP=%d decode, "
                 "slot %s -> %s, snap %s -> %s)",
                 (int)p.layout.tp, (int)parcel_layout_.tp,
                 humanb(p.layout.slot_bytes).c_str(), humanb(parcel_layout_.slot_bytes).c_str(),
                 humanb(p.layout.snap_bytes).c_str(), humanb(parcel_layout_.snap_bytes).c_str());
    }
    if (p.is_p2p() && !import_p2p_noted_) {
        import_p2p_noted_ = true;
        RAD_INFO("handoff: direct P2P VRAM import active (local HBM scatter on %zu decode rank(s), "
                 "%s/card staging)", ranks_.size(),
                 humanb(p.p2p_arena->cap_bytes_per_card()).c_str());
    }
    /* The chain is keyed by the tokens and by whatever else changes what a block holds (an
     * adapter, a control vector, a picture). The prefill end computed plain text. */
    if (req.lora_uid != 0 || req.media || req.sp.use_control_vector) return;
    const int64_t n = p.end_entry(), e0 = p.first_entry();
    const int64_t tail_e0 = p.p2p_streaming ? p.tail_first_entry : e0;
    if (n <= 0 || p.n_tokens != n * pc.block_size() || p.n_tokens >= (int64_t)req.prompt.size())
        return;

    static const std::vector<MMContentKey> kNoMedia;
    std::vector<int64_t> at;
    pc.absent(req.prompt, kNoMedia, n, &at);
    /* The parcel starts where this cache held the prompt when it was asked for (or at
     * tail_first_entry for streaming P2P parcels whose earlier chunks were already imported into
     * PrefixCache). Any missing entry below tail_e0 is a gap nothing here fills. */
    if (!at.empty() && at.front() < tail_e0) {
        hand_.import_short.fetch_add(1);
        return;
    }
    const BlockHash key = pc.prefix_key(req.prompt, kNoMedia, p.n_tokens);
    const bool want_snap = p.has_snapshot && p.snapshot() && ck_store_.enabled() &&
                           ck_store_.slot_bytes() == parcel_layout_.snap_bytes &&
                           !pc.has_checkpoint(key);
    if (at.empty() && !want_snap) return;          /* this engine already holds all of it */

    /* Room, first as a restore makes it: entries with a landed host copy leave VRAM, then pending
     * copies are landed and those leave too. Then as an admission makes it for a sequence it has
     * no room for: the conversations idle longest are given up (this prompt's own chain last).
     * Without the parcel the request would take that room anyway, and compute the whole prompt
     * here, chunk by chunk, in front of every sequence decoding: one such prompt of 14.5K tokens
     * was a 0.7 s gap for four streams (two R9700s, the 31B), where the host tier was full and no
     * entry could leave for free. */
    int64_t need = (int64_t)at.size() - pc.restore_room();
    if (need > 0) {
        const int64_t k = pc.trim_for(req.prompt, kNoMedia, need);
        if (k < need && flush_copies()) (void)pc.trim_for(req.prompt, kNoMedia, need - k);
        need = (int64_t)at.size() - pc.restore_room();
    }
    if (need > 0) {
        (void)pc.evict_for(req.prompt, kNoMedia, need);
        need = (int64_t)at.size() - pc.restore_room();
        /* The eviction may have reached this prompt's own entries, when nothing else was left. */
        pc.absent(req.prompt, kNoMedia, n, &at);
        if (!at.empty() && at.front() < tail_e0) {
            hand_.import_short.fetch_add(1);
            return;
        }
        need = (int64_t)at.size() - pc.restore_room();
    }
    if (need > 0) {
        /* The admission this runs in is about to be refused for the same room, and is tried
         * again next step: so is the parcel, a bounded number of times. */
        if (++p.import_tries < KVParcel::kImportTries) {
            p.imported = false;
            return;
        }
        hand_.import_short.fetch_add(1);
        RAD_DEBUG("handoff: request %llu's parcel of %lld tokens is not taken in -- the pool is "
                  "%lld entries short after %d attempts; its prompt is computed here",
                  (unsigned long long)req.id, (long long)p.n_tokens, (long long)need,
                  p.import_tries);
        return;
    }

    std::vector<std::vector<int32_t>> blocks;
    bool whole = true;
    const uint64_t t_scatter = rad_mono_ns();
    if (!at.empty()) {
        /* The ids first, and all of them or none. restore_room above counts the pool's addresses,
         * and a pool laid out for more context than its card can back (--max-num-seqs times
         * --max-model-len past the VRAM left beside the weights) hands out fewer blocks than it
         * counts: the reservation comes back cut. A regular restore keeps a cut chain, since a
         * shorter prefix still hits. A parcel's is worth nothing: its one snapshot stands at the
         * prefix's end, so the hit is cut to nothing and a prompt the prefill end computed is
         * computed here again (five of eight 48K-token prompts on two R9700s with 16 sequences
         * of 65536: 39 s to the first token against 20). So a cut reservation is given back,
         * what it was short of is taken from the idle conversations as an admission takes it,
         * and it is asked for again. */
        std::vector<TierJob> jobs;
        size_t got = 0;
        const bool chain_ok = reserve_import_jobs(
            lead.tierx, pc, req.prompt, kNoMedia, p.slots, tail_e0, p.layout.slot_bytes, at, &jobs,
            &got, [&] {
                pc.absent(req.prompt, kNoMedia, n, &at);
                return !at.empty() && at.front() >= tail_e0;
            });
        if (!chain_ok) {
            hand_.import_short.fetch_add(1);
            return;
        }
        if (got < jobs.size()) {
            /* Running sequences hold the rest. The admission this runs in takes what room it
             * needs its own way and may go ahead, so this is the parcel's last word. */
            hand_.import_short.fetch_add(1);
            if (!import_room_warned_) {
                import_room_warned_ = true;
                RAD_WARN("handoff: a parcel of %lld tokens found no room in the KV pool (%zu of "
                         "%zu blocks could be had, the idle conversations given up) and its "
                         "prompt is computed here, after the prefill end computed it. Said once; "
                         "radiance:handoff_failed_total{why=\"room\"} counts them. A smaller "
                         "--max-num-seqs or --max-model-len leaves the pool what the card can "
                         "back.",
                         (long long)p.n_tokens, got, jobs.size());
            }
            return;
        }
        blocks.resize(at.size());
        /* Then every rank's enqueue beside the others: an enqueue of this length waits on its
         * card's queue for most of the transfer, and rank after rank the wait was the sum (two
         * R9700s, 907 entries of the 31B: about 65 ms of a 98 ms import). A follower works on
         * its own copy of the jobs, since the leader's pass edits them (a cut, the started
         * marks); what is kept afterwards is the leader's. */
        std::vector<TierExec::SliceMap> slices;
        const P2PParcelArena* p2p_in = p.is_p2p() ? p.p2p_arena.get() : nullptr;
        const bool need_host_slice = !p2p_in &&
            (p.layout.slot_bytes != parcel_layout_.slot_bytes ||
             !p.layout.paged_exact_match(parcel_layout_));
        if (need_host_slice) {
            slices.resize(ranks_.size());
            std::vector<ParcelSliceSpan> spans;
            for (size_t r = 0; r < ranks_.size(); ++r) {
                slices[r].pre_slot_bytes = p.layout.slot_bytes;
                slices[r].groups.resize(parcel_layout_.paged_groups.size());
                for (size_t gi = 0; gi < parcel_layout_.paged_groups.size(); ++gi) {
                    const ParcelLayout::PagedGroup& pg = p.layout.paged_groups[gi];
                    const ParcelLayout::PagedGroup& dg = parcel_layout_.paged_groups[gi];
                    const int64_t dlb = dg.rank_layer_bytes[r];
                    if (dlb <= 0) continue;
                    if (!parcel_intersect_intervals(pg.rank_layer_off, pg.rank_layer_bytes,
                                                    dg.rank_layer_off[r], dlb, &spans))
                        continue;
                    for (const ParcelSliceSpan& sp : spans) {
                        TierExec::SliceMap::Piece pc_sp;
                        pc_sp.pre_group_off = (size_t)sp.pre_rank < pg.rank_host_off.size()
                            ? pg.rank_host_off[(size_t)sp.pre_rank]
                            : pg.pre_group_off;
                        pc_sp.pre_layer_bytes = pg.rank_layer_bytes[(size_t)sp.pre_rank];
                        pc_sp.pre_slice_off   = sp.pre_off;
                        pc_sp.dec_slice_off   = sp.dec_off;
                        pc_sp.bytes           = sp.len;
                        slices[r].groups[gi].pieces.push_back(pc_sp);
                    }
                }
            }
        }
        std::vector<std::vector<char>> mine(ranks_.size());
        std::vector<std::vector<TierJob>> theirs(ranks_.size());
        {
            std::lock_guard<std::mutex> tlk(tierx_mu_);
            std::vector<std::thread> side;
            for (size_t i = 1; i < ranks_.size(); ++i) {
                theirs[i] = jobs;
                const TierExec::SliceMap* sm = slices.empty() ? nullptr : &slices[i];
                side.emplace_back([this, i, &theirs, &mine, &p, sm, p2p_in] {
                    EngineScope es(owner_, cfg_.served_model_name.c_str());
                    (void)ranks_[i]->tierx.issue_restore(theirs[i], ranks_[i]->ctx.stream(), &mine[i],
                                                         p.arena(), /*reserved=*/true, sm,
                                                         p2p_in, p2p_in ? (int)i : -1);
                });
            }
            (void)lead.tierx.issue_restore(jobs, lead.ctx.stream(), &mine[0], p.arena(),
                                           /*reserved=*/true,
                                           slices.empty() ? nullptr : &slices[0],
                                           p2p_in, p2p_in ? 0 : -1);
            for (std::thread& t : side) t.join();
            if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
        }
        std::vector<char> ok(jobs.size(), 1);
        for (size_t r = 0; r < ranks_.size(); ++r)
            for (size_t i = 0; i < ok.size(); ++i)
                ok[i] = ok[i] && i < mine[r].size() && mine[r][i];
        /* A rank that failed may have left another's scatter queued against the same ids, so
         * none goes back before every rank's transfer has stopped (report_tier_jobs). Where one
         * does not stop, the ids stay taken and nothing of the parcel is used. */
        bool failed = false;
        for (char g : ok) failed = failed || !g;
        if (failed) {
            import_hold_.push_back(req.parcel_in);
            if (drain_tier_streams() < 0 || lead.tierx.release_jobs(jobs, ok) < 0) {
                hand_.import_failed.fetch_add(1);
                return;
            }
        } else if (p.p2p_streaming) {
            /* Streaming P2P tail: wait for the fast local HBM scatter (~0.1 ms) and immediately
             * recycle tail staging slots back to P2PParcelArena (waking prefill right away)
             * instead of pinning the ring until the decode step finishes. */
            if (drain_restore_events() >= 0) {
                p.release_p2p_slots();
            } else {
                import_hold_.push_back(req.parcel_in);
                hand_.import_failed.fetch_add(1);
                return;
            }
        } else {
            /* A scatter may be queued against this parcel's slots until the step that reads the
             * blocks has run. */
            import_hold_.push_back(req.parcel_in);
        }
        for (size_t i = 0; i < jobs.size(); ++i) {
            if (ok[i]) blocks[i] = std::move(jobs[i].blocks);
            else whole = false;
        }
        const int64_t took = pc.import_entries(req.prompt, kNoMedia, at, blocks);
        p.imported_entries = took;
        hand_.import_entries.fetch_add(took);
        hand_.import_bytes.fetch_add(took * parcel_layout_.slot_bytes);
    }

    /* The state at the prefix's end, into a slot of this engine's store: the bytes are a store
     * slot's already (KVManager::checkpoint_save_to), every rank's shard where this engine's
     * restore reads it (or sliced/adapted from a TP=1 / narrower-conv-window parcel). Without
     * every entry in front of it no hit reaches it. */
    const uint64_t t_snap = rad_mono_ns();
    bool snapped = false;
    if (want_snap && whole) {
        int32_t slot = -1;
        if (pc_iface_->reserve_checkpoint(req, p.n_tokens, &slot) == RAD_OK && slot >= 0) {
            if (!ck_store_.at(slot)) {
                ranks_[0]->prefix.retire_ckpt_slot(slot);
            } else if (fence_p2p_snap_locked(slot) < 0) {
                ranks_[0]->prefix.retire_ckpt_slot(slot, /*free_slot=*/false);
            } else {
            const int32_t ps = p.p2p_snap_ready
                ? p.p2p_snap_slot.load(std::memory_order_acquire)
                : -1;
            if (ps >= 0 && p.p2p_arena && p.p2p_arena->snaps_enabled()) {
                P2PSnapPending pend;
                pend.parcel = req.parcel_in;
                pend.d2h_ev.assign(ranks_.size(), nullptr);
                pend.d2h_dev.assign(ranks_.size(), -1);
                int dst = RAD_OK;
                {
                    std::lock_guard<std::mutex> tlk(tierx_mu_);
                    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
                        auto& rk = ranks_[ri];
                        const int64_t bytes = rk->kv.checkpoint_bytes();
                        if (bytes <= 0) continue;
                        pend.d2h_dev[ri] = rk->device;
                        if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
                        if (rad_event_create(&pend.d2h_ev[ri]) != RAD_OK) {
                            pend.d2h_ev[ri] = nullptr;
                            dst = RAD_E_DEVICE;
                            break;
                        }
                        dst = rk->tierx.copy_d2h_async(
                            (char*)ck_store_.at(slot) + rk->kv.checkpoint_rank_off(),
                            p.p2p_arena->snap_at((int)ri, ps), bytes, pend.d2h_ev[ri]);
                        if (dst < 0) break;
                    }
                    if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
                }
                if (dst == RAD_OK) {
                    if (!import_p2p_snap_noted_) {
                        import_p2p_snap_noted_ = true;
                        RAD_INFO("handoff: direct P2P VRAM snapshot active (local HBM restore + "
                                 "async host persistence on %zu decode rank(s), %s/card snap ring)",
                                 ranks_.size(),
                                 humanb(p.p2p_arena->snap_bytes_per_card()).c_str());
                    }
                    import_hold_.push_back(req.parcel_in);
                    p2p_snap_pending_[slot] = std::move(pend);
                    pc_iface_->commit_checkpoint(req, p.n_tokens);
                    hand_.import_bytes.fetch_add(parcel_layout_.snap_bytes);
                    snapped = true;
                } else {
                    const bool fenced = drain_tier_streams() >= 0;
                    ranks_[0]->prefix.retire_ckpt_slot(slot, fenced);
                    if (!fenced && pend.parcel) {
                        std::lock_guard<std::mutex> qlk(export_q_mu_);
                        parcel_kept_.push_back(pend.parcel);
                    }
                }
            } else {
                if (p.layout.geom_matches(parcel_layout_)) {
                    copy_wide(ck_store_.at(slot), p.snapshot(), (size_t)p.layout.snap_bytes);
                } else {
                    slice_parcel_snapshot(ck_store_.at(slot), parcel_layout_, p.snapshot(), p.layout);
                }
                pc_iface_->commit_checkpoint(req, p.n_tokens);
                hand_.import_bytes.fetch_add(parcel_layout_.snap_bytes);
                snapped = true;
            }
            }
        }
    }
    const uint64_t t1 = rad_mono_ns();
    p.import_ns = t1 - t0;
    hand_.import_ns.fetch_add((int64_t)p.import_ns);
    /* Taken in means the request can hit it: every entry and, where the model resumes from
     * state, the snapshot. Anything less and the prompt is computed here. */
    if (!whole) hand_.import_failed.fetch_add(1);
    else if (want_snap && !snapped) hand_.import_short.fetch_add(1);
    else hand_.imports.fetch_add(1);
    RAD_DEBUG("handoff: request %llu took in %lld of %lld entries%s in %.2f ms (room and the "
              "chain %.2f, the scatter's issue %.2f, the snapshot's copy %.2f; streamed %lld "
              "entries in %lld chunk(s))",
              (unsigned long long)req.id, (long long)p.imported_entries, (long long)(n - e0),
              snapped ? " and a snapshot" : "", (double)(t1 - t0) * 1e-6,
              (double)(t_scatter - t0) * 1e-6, (double)(t_snap - t_scatter) * 1e-6,
              (double)(t1 - t_snap) * 1e-6,
              (long long)p.streamed_entries.load(std::memory_order_relaxed),
              (long long)p.streamed_chunks.load(std::memory_order_relaxed));
}


}  /* namespace rad */
