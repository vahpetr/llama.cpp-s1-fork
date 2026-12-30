/* engine.cpp -- the step loop and the server: Engine construction, the per-rank threads, the
 * step loop and the server it runs under. Bring-up, the drafters and the buffer probe live in
 * their own files (engine_priv.h).
 */
#include "engine_priv.h"
#include "place/expert_memory.h"
#include "gen/driver.h"
#include "gen/audio_driver.h"
#include "gen/video_driver.h"
#include "gen/restoration_driver.h"
#include "gen/shape_driver.h"
#include "gen/filter_driver.h"
#include "kld.h"
#include "mm/processor.h"

#include "build/startup.h"
#include "build/rad_build.h"
#include "device/device.h"
#include "format/radfile.h"
#include "gen_config.h"
#include "kvstream/bringup.h"
#include "kvstream/stage.h"
#include "runtime/xprefetch.h"
#include "sample/accept.h"
#include "sched/scheduler.h"
#include "server/bridges.h"
#include "server/front.h"
#include "server/server.h"
#include "server/sink.h"
#include "text/tokenizer.h"
#include "util/stallwatch.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <climits>
#include <cmath>
#include <algorithm>
#include <map>
#include <functional>
#include <utility>
#include <vector>
#include <thread>

#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>

namespace rad {

/* Fair FIFO per-card step/remap gate: every GPU step (TP=1 and TP>=2) and every TpCardPause
 * acquires its cards' gates exclusively in ascending card order. Serializing per-card GPU steps
 * prevents concurrent HSA compute/copy queues on the same card from triggering MES CWSR wave
 * preemption (which exposes gfx1201 CWSR state-restore hazards) and prevents refill_weights'
 * host-pinned KFD maps from colliding with co-resident kernels. Strict FIFO tickets prevent any
 * starvation between TP=1, TP>=2, and VMem remaps, while single-model workloads stay uncontended
 * (`waiting == 0`) and keep ahead-pipelining with zero per-step lock overhead. */
struct CardGate {
    std::mutex mu;
    std::condition_variable cv;
    uint64_t next_ticket = 0;
    uint64_t serving = 0;
    std::atomic<int> waiting{0};

    void lock() {
        std::unique_lock<std::mutex> lk(mu);
        const uint64_t my = next_ticket++;
        if (my != serving) {
            waiting.fetch_add(1, std::memory_order_release);
            cv.wait(lk, [&] { return my == serving; });
            waiting.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    void unlock() {
        std::lock_guard<std::mutex> lk(mu);
        ++serving;
        cv.notify_all();
    }
};

/* Owner ids for the device layer (engine_owner), one per engine; 0 is no engine. */
namespace {
std::atomic<int> g_next_owner{1};
std::mutex                                  g_tp_mu;
std::map<int, int>                          g_card_active;
std::map<int, int>                          g_tp_active;
std::map<int, int>                          g_tp_pause;
std::map<int, std::unique_ptr<CardGate>>    g_tp_card_gate;
thread_local int                            t_tp_step_lock_depth = 0;
thread_local int                            t_tp_card_pause_depth = 0;

std::vector<int> sorted_unique_cards(const std::vector<int>& cards) {
    std::vector<int> sorted = cards;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    return sorted;
}
}

bool tp_step_lock_held() { return t_tp_step_lock_depth > 0; }

void tp_gate_add(const std::vector<int>& cards) {
    const std::vector<int> sorted = sorted_unique_cards(cards);
    if (sorted.empty()) return;
    const bool multi = sorted.size() > 1;
    std::lock_guard<std::mutex> lk(g_tp_mu);
    for (int c : sorted) {
        ++g_card_active[c];
        if (multi) ++g_tp_active[c];
        if (!g_tp_card_gate.count(c)) g_tp_card_gate[c] = std::make_unique<CardGate>();
    }
}

void tp_gate_remove(const std::vector<int>& cards) {
    const std::vector<int> sorted = sorted_unique_cards(cards);
    if (sorted.empty()) return;
    const bool multi = sorted.size() > 1;
    std::lock_guard<std::mutex> lk(g_tp_mu);
    for (int c : sorted) {
        auto cit = g_card_active.find(c);
        if (cit != g_card_active.end() && cit->second > 0) --cit->second;
        if (multi) {
            auto it = g_tp_active.find(c);
            if (it != g_tp_active.end() && it->second > 0) --it->second;
        }
    }
}

bool tp_gate_contended(const std::vector<int>& cards) {
    const std::vector<int> sorted = sorted_unique_cards(cards);
    if (sorted.empty()) return false;
    const bool multi = sorted.size() > 1;
    std::lock_guard<std::mutex> lk(g_tp_mu);
    for (int c : sorted) {
        if (multi) {
            auto it = g_tp_active.find(c);
            if (it != g_tp_active.end() && it->second > 1) return true;
        }
        auto pit = g_tp_pause.find(c);
        if (pit != g_tp_pause.end() && pit->second > 0) return true;
        auto git = g_tp_card_gate.find(c);
        if (git != g_tp_card_gate.end() && git->second &&
            git->second->waiting.load(std::memory_order_acquire) > 0)
            return true;
    }
    return false;
}

static std::vector<int> all_active_cards_locked() {
    std::vector<int> out;
    for (const auto& [card, cnt] : g_card_active)
        if (cnt > 0) out.push_back(card);
    return out;
}

TpStepLock::TpStepLock(const std::vector<int>& cards, bool acquire) {
    if (!acquire) return;
    const std::vector<int> sorted = sorted_unique_cards(cards);
    if (sorted.empty()) return;
    gates.reserve(sorted.size());
    {
        std::lock_guard<std::mutex> lk(g_tp_mu);
        for (int c : sorted) {
            auto& p = g_tp_card_gate[c];
            if (!p) p = std::make_unique<CardGate>();
            gates.push_back(p.get());
        }
    }
    for (CardGate* g : gates) g->lock();
    ++t_tp_step_lock_depth;
}

TpStepLock::~TpStepLock() {
    if (gates.empty()) return;
    for (size_t i = gates.size(); i-- > 0;) gates[i]->unlock();
    --t_tp_step_lock_depth;
}

TpCardPause::TpCardPause(const std::vector<int>& c) {
    if (t_tp_step_lock_depth > 0) {
        RAD_ERR("card gate: TpCardPause entered while holding TpStepLock on the same thread; "
                "skipping pause to avoid self-deadlock");
        return;
    }
    /* CardGate is a FIFO ticket lock and not recursive. Engine::start() holds a pause around
     * load_weights(), whose copy_table() pauses again around pinning the n-gram table, so with any
     * co-resident engine active on a card the thread waited for its own ticket. The outer pause
     * already covers every active card. */
    if (t_tp_card_pause_depth > 0) return;
    /* Pause every active card in the process (not just `c`), because dev_settle_maps() and
     * pinned host alloc/free (hsa_amd_memory_lock_to_pool / unlock) modify KFD page tables and
     * flush TLBs across all cards in G().dev. Empty `c` explicitly requests pausing all active
     * cards. Always acquired in strictly ascending card order to match TpStepLock. */
    std::vector<int> targets;
    {
        std::lock_guard<std::mutex> lk(g_tp_mu);
        targets = all_active_cards_locked();
        if (!c.empty()) {
            targets.insert(targets.end(), c.begin(), c.end());
            std::sort(targets.begin(), targets.end());
            targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
        }
        for (int card : targets) {
            ++g_tp_pause[card];
            cards.push_back(card);
            auto& p = g_tp_card_gate[card];
            if (!p) p = std::make_unique<CardGate>();
            gates.push_back(p.get());
        }
    }
    for (CardGate* g : gates) g->lock();
    /* With no active card nothing is locked, and a nested pause may find one by then. */
    if (!gates.empty()) ++t_tp_card_pause_depth;
}

TpCardPause::~TpCardPause() {
    if (!gates.empty()) --t_tp_card_pause_depth;
    for (size_t i = gates.size(); i-- > 0;) gates[i]->unlock();
    gates.clear();
    if (cards.empty()) return;
    std::lock_guard<std::mutex> lk(g_tp_mu);
    for (int card : cards) {
        auto it = g_tp_pause.find(card);
        if (it != g_tp_pause.end() && it->second > 0) --it->second;
    }
}

int run_with_card_pause(const std::vector<int>& cards, const std::function<int()>& fn) {
    TpCardPause pause(cards);
    return fn ? fn() : RAD_OK;
}

int run_with_all_cards_pause(const std::function<int()>& fn) {
    TpCardPause pause({});
    return fn ? fn() : RAD_OK;
}

int run_with_step_lock(const std::vector<int>& cards, const std::function<int()>& fn) {
    TpStepLock lock(cards, true);
    return fn ? fn() : RAD_OK;
}

/* The operator's RADIANCE_* names, captured at construction for the diagnostics report. */
Engine::Engine(Config cfg)
    : cfg_(std::move(cfg)), owner_(g_next_owner.fetch_add(1)),
      env_set_(diag::env_names(environ, "RADIANCE_")) {}

/* Every rank's compute stream, the mover's transfer stream and the KV tiers' copy stream,
 * synchronised. A tier copy reads the KV pool long after the step that issued it, and nothing on
 * the compute stream waits for it, so memory leaving the card must wait for it here: a gather over
 * a range just unbacked is a GPU memory fault. The compute stream goes first because the copy is
 * ordered after it. */
int Engine::drain_streams() {
    drain_export_pump();
    drain_p2p_snaps();
    const int device = dev_current();
    int status = RAD_OK;
    for (auto& rank : ranks_) {
        auto check = [&](int rc, const char* stream) {
            if (rc >= 0) return;
            RAD_ERR("memory handoff: rank %d %s did not drain: %s (%s)", rank->index,
                    stream, rad_strerror(rc), rad_dev_last_error());
            if (status >= 0) status = rc;
        };
        /* First: when mover copies use the DMA queue, enqueue waits on the compute stream so its
         * quiesce below covers them too. */
        check(rank->mover.drain_dma(), "mover DMA copies");
        if (rank->ctx.stream()) check(rank->ctx.quiesce(), "compute streams");
        check(rank->mover.sync_transfers(), "expert transfers");
        check(rank->tierx.quiesce(), "KV transfer stream");
    }
    if (map_fence_pending_.load(std::memory_order_acquire)) {
        const int rc = dev_settle_maps();
        if (rc >= 0) map_fence_pending_.store(false, std::memory_order_release);
        else if (status >= 0) status = rc;
    }
    if (device >= 0 && rad_dev_set(device) < 0 && status >= 0) status = RAD_E_DEVICE;
    memory_fence_status_.store(status, std::memory_order_release);
    return status;
}

int Engine::drain_tier_streams() {
    const int device = dev_current();
    int status = RAD_OK;
    for (auto& rank : ranks_) {
        const int rc = rank->tierx.quiesce();
        if (rc < 0) {
            RAD_ERR("KV ownership handoff: rank %d transfer did not drain: %s", rank->index,
                    rad_strerror(rc));
            if (status >= 0) status = rc;
        }
    }
    if (device >= 0 && rad_dev_set(device) < 0 && status >= 0) status = RAD_E_DEVICE;
    if (status < 0) memory_fence_status_.store(status, std::memory_order_release);
    return status;
}

int Engine::drain_restore_events() {
    const int device = dev_current();
    int status = RAD_OK;
    for (auto& rank : ranks_) {
        const int rc = rank->tierx.quiesce_restore();
        if (rc < 0) {
            RAD_ERR("KV handoff restore: rank %d restore event did not complete: %s", rank->index,
                    rad_strerror(rc));
            if (status >= 0) status = rc;
        }
    }
    if (device >= 0 && rad_dev_set(device) < 0 && status >= 0) status = RAD_E_DEVICE;
    if (status < 0) memory_fence_status_.store(status, std::memory_order_release);
    return status;
}

int Engine::report_tier_jobs(std::vector<TierJob>& jobs, const std::vector<char>& ok,
                             uint64_t now) {
    /* A failed restore may have written a follower's shard even when the leader failed first.
     * Shared block IDs cannot be recycled until every rank's transfer has stopped. */
    bool failed = ok.size() < jobs.size();
    for (char good : ok) failed = failed || !good;
    if (failed) RAD_TRY(drain_tier_streams());
    return ranks_[0]->tierx.report_pass(jobs, ok, now);
}

int Engine::prepare_unload() {
    if (!producers_stopped()) return RAD_E_STATE;
    return drain_streams();
}

int Engine::retry_memory_fence() {
    if (producers_stopped()) return prepare_unload();
    /* A parked loop sleeps in hold_point and cannot service a quiet callback. Refuse
     * promptly; unload can retry after an explicit producer shutdown. */
    if (parked_.load(std::memory_order_acquire)) return RAD_E_STATE;
    if (stopping_.load(std::memory_order_acquire) || !serving_.load(std::memory_order_acquire))
        return RAD_E_STATE;
    return run_quiet([] { return RAD_OK; });
}

int Engine::release_deferred_quietly() {
    RAD_TRY(drain_streams());
    sched_.release_deferred();
    return RAD_OK;
}

std::vector<int> Engine::rank_devices() const {
    std::vector<int> cards;
    cards.reserve(ranks_.size());
    for (auto& r : ranks_) cards.push_back(r->device);
    return cards;
}

/* The step loop's rest point for a park: idle, nothing issued that still runs. The streams are
 * drained before the loop answers, so the fleet may page the memory out at once. */
void Engine::hold_point(StallWatch* watch) {
    if (!hold_req_.load(std::memory_order_acquire)) return;
    if (hold_status_.load(std::memory_order_acquire) < 0) return;
    const int status = drain_streams();
    if (status < 0) {
        hold_status_.store(status, std::memory_order_release);
        hold_cv_.notify_all();
        return;
    }
    const std::vector<int> tp_cards = rank_devices();
    tp_gate_remove(tp_cards);
    hold_ack_.store(true, std::memory_order_release);
    /* Wake any run_quiet() caller so it does not wait for the duration of the park. */
    {
        std::lock_guard<std::mutex> qlk(quiet_mu_);
    }
    quiet_cv_.notify_all();
    /* A park lasts as long as the fleet keeps the model off its cards. The loop sleeps until the
     * hold clears or the engine stops, waking once a second besides to mark the step watch, so a
     * model parked for minutes is not reported as a step that stopped (and is not woken a thousand
     * times a second to look). */
    {
        std::unique_lock<std::mutex> lk(hold_mu_);
        while (hold_req_.load(std::memory_order_acquire) && !stopping_.load(std::memory_order_acquire)) {
            hold_cv_.wait_for(lk, std::chrono::seconds(1));
            if (watch) watch->progress();
        }
        lk.unlock();
        tp_gate_add(tp_cards);
    }
    hold_ack_.store(false, std::memory_order_release);
}

void Engine::hold_release() {
    {
        std::lock_guard<std::mutex> lk(hold_mu_);
        hold_req_.store(false, std::memory_order_release);
    }
    hold_cv_.notify_all();
}

void Engine::wake_hold() {
    { std::lock_guard<std::mutex> lk(hold_mu_); }
    hold_cv_.notify_all();
}

std::map<int, int64_t> Engine::parked_ar_bytes() const {
    std::map<int, int64_t> out;
    if (!ar_parked_bytes_fn_ || slot_base_ < 0) return out;
    for (int d : sorted_unique_cards(rank_devices())) {
        const long long b = ar_parked_bytes_fn_(slot_base_, d);
        if (b > 0) out[d] = b;
    }
    return out;
}

int Engine::park(int64_t drain_ms, const PageOut& req, PageResult* got, std::string* why) {
    using clk = std::chrono::steady_clock;
    const auto secs = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double>(b - a).count();
    };
    const auto t0 = clk::now();
    auto page_out = [&] {
        TpCardPause pause(rank_devices());
        PageOut r = req;
        r.discard_elastic = true;
        return dev_page_out(owner_, r, got);
    };
    /* Already parked: more of it leaves. */
    if (parked_.load()) {
        EngineScope es(owner_, cfg_.served_model_name.c_str());
        const int rc = page_out();
        got->out_s = secs(t0, clk::now());
        if (rc < 0) {
            *why = std::string("paging out failed: ") + rad_dev_last_error();
            return rc;
        }
        return RAD_OK;
    }
    if (!VMem::supported()) {
        *why = "the card has no virtual memory manager, so nothing can leave it at the same address";
        return RAD_E_UNSUPPORTED;
    }
    SrvPin srv_pin = pin_srv();
    if (!front_ || !srv_pin) {
        *why = "the engine is not serving behind a front";
        return RAD_E_STATE;
    }
    server::Server* const srv = srv_pin.srv;
    const std::string& name = cfg_.served_model_name;
    auto reattach = [&] {
        if (!srv_is_closing() && !stop_requested_.load(std::memory_order_acquire) &&
            !front_->stopping() && loop_status_.load(std::memory_order_acquire) >= 0)
            front_->attach(name, front_aliases_copy(), srv);
    };
    if (!front_->detach(name, (int)std::min<int64_t>(drain_ms, INT32_MAX))) {
        RAD_WARN("model %s: responses still open after %lld ms; ending them to park",
                 name.c_str(), (long long)drain_ms);
        srv->end_streams(true);
        const bool gone = front_->detach(name, 60000);
        srv->end_streams(false);
        if (!gone) {
            *why = "responses still held a minute after they were ended";
            reattach();
            return RAD_E_STATE;
        }
    }
    hold_status_.store(RAD_OK, std::memory_order_release);
    hold_req_.store(true, std::memory_order_release);
    sched_.wake();
    for (int i = 0; i < 60000 && !hold_ack_.load(std::memory_order_acquire); ++i) {
        if (loop_status_.load(std::memory_order_acquire) < 0 ||
            hold_status_.load(std::memory_order_acquire) < 0 ||
            stop_requested_.load(std::memory_order_acquire) ||
            front_->stopping() || srv_is_closing()) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!hold_ack_.load(std::memory_order_acquire)) {
        hold_release();
        reattach();
        const int status = hold_status_.load(std::memory_order_acquire);
        *why = status < 0 ? "the device streams did not drain; memory remains resident"
                          : "the step loop did not come to rest";
        return status < 0 ? status : RAD_E_STATE;
    }
    const auto t1 = clk::now();
    EngineScope es(owner_, name.c_str());
    /* What need not be copied: the expert slab once its units are back at their host copies
     * (the heat engine fills it again after the restore), the KV cache once its index is reset
     * (nothing runs, so no block is live), and the activation arena above its fixed region:
     * transients live within one step, and the loop rests between steps. A unit still in a slot
     * the arena lent keeps the arena copied. */
    /* Reclaim can itself submit copies. Any failure aborts the handoff before paging or
     * discarding memory, and leaves the engine owned and charged for a fenced retry. */
    auto refuse = [&](int status, const char* operation, bool fence_failed = false) {
        /* Only a failed device fence leaves the step loop unable to trust stream ordering and
         * forces a fenced retry. Recall/slab/loan errors abort before paging or discarding any
         * memory and leave the resident model serving after reattach. */
        if (fence_failed) memory_fence_status_.store(status, std::memory_order_release);
        (void)xflex_settle();
        *why = std::string(operation) + "; memory remains owned";
        hold_release();
        reattach();
        return status;
    };
    std::vector<std::pair<const void*, int64_t>> spare;
    for (auto& r : ranks_) {
        if (rad_dev_set(r->device) < 0) return refuse(RAD_E_DEVICE, "selecting the park device failed");
        if (r->mover.flex_capacity() > 0) {
            for (int lender : {Mover::kLendKV, Mover::kLendArena, Mover::kLendFleet})
                if (const int rc = r->mover.reclaim(lender, 0, &r->heat); rc < 0)
                    return refuse(rc, "recalling expert slots failed");
        }
        /* A prompt chunk cut here left the next chunk's first layers staged in the arena's top,
         * which is discarded below. */
        r->stager.forget_ring();
        if (r->heat.enabled())
            if (const int rc = r->mover.drop_slab(&r->heat, &spare); rc < 0)
                return refuse(rc, "emptying the expert slab failed");
        const int64_t fixed = r->program.arena_fixed_bytes, top = r->ctx.arena_bytes();
        if (r->ctx.arena_base() && top > fixed && r->mover.loan_held(Mover::kLendArena) == 0)
            spare.push_back({ (const char*)r->ctx.arena_base() + fixed, top - fixed });
    }
    if (const int rc = drain_streams(); rc < 0)
        return refuse(rc, "post-recall device fence failed", true);
    int unback_rc = RAD_OK;
    const char* unback_op = nullptr;
    {
        TpCardPause pause(rank_devices());
        for (auto& r : ranks_) {
            if (rad_dev_set(r->device) < 0) {
                unback_rc = RAD_E_DEVICE;
                unback_op = "selecting the park device failed";
                break;
            }
            if (r->mover.loan_held(Mover::kLendFleet) == 0) {
                if (const int rc = r->mover.set_loan(Mover::kLendFleet, 0); rc < 0) {
                    unback_rc = rc;
                    unback_op = "withdrawing the expert loan failed";
                    break;
                }
                if (const int rc = r->xflex.decommit(0, r->xflex.size()); rc < 0) {
                    unback_rc = rc;
                    unback_op = "unbacking the expert loan failed";
                    break;
                }
            }
        }
        if (unback_rc >= 0 && !spare.empty()) dev_page_discard(owner_, spare);
    }
    if (unback_rc < 0) return refuse(unback_rc, unback_op);
    xflex_restore_.clear();
    (void)xflex_settle();
    if (cfg_.prefix_cache) {
        /* Finish any in-flight or waiting VRAM->host writebacks while the VRAM KV blocks are
         * still intact, then drop only VRAM residency so host-tiered entries and reachable
         * linear-state snapshots survive across park/unpark. */
        if (pump_ && !ranks_.empty() && ranks_[0]->tierx.enabled() &&
            rad_dev_set(ranks_[0]->device) >= 0) {
            const auto lk = sched_.hold();
            while ((!pump_->copy.empty() || ranks_[0]->tiers.writeback_waiting()) && flush_copies()) {}
        }
        (void)sched_.drop_vram_prefix_cache();
    }
    {
        std::string merge_err;
        if (const int mrc = merge_before_park(&merge_err); mrc < 0)
            return refuse(mrc, ("restoring merged LoRA base weights failed: " + merge_err).c_str());
    }
    const auto t2 = clk::now();
    const int rc = page_out();
    got->quiet_s = secs(t0, t1);
    got->slab_s = secs(t1, t2);
    got->out_s = secs(t2, clk::now());
    if (rc < 0) {
        /* Whatever left comes back, and the model serves as before. */
        *why = std::string("paging out failed: ") + rad_dev_last_error();
        if (page_back_in(nullptr) < 0)
            fatal("model %s: paging rollback failed; refusing to resume with missing weights or backing",
                  name.c_str());
        hold_release();
        reattach();
        return rc;
    }
    if (ar_park_fn_ && slot_base_ >= 0) {
        /* Recorded pass tapes bake raw AR scratch pointers into AQL argument blocks, so drop
         * them before freeing the scratch; they re-record with the restored pointers after unpark. */
        for (auto& rk : ranks_)
            if (rk) rk->ctx.drop_tapes();
        long long freed = 0;
        {
            TpCardPause pause(rank_devices());
            freed = ar_park_fn_(slot_base_);
        }
        if (freed > 0) {
            for (const auto& [d, b] : parked_ar_bytes())
                got->freed[d] += b;
            RAD_INFO("model %s: parked all-reduce scratch (%s freed)",
                     name.c_str(), humanb(freed).c_str());
        }
    }
    parked_.store(true, std::memory_order_release);
    return RAD_OK;
}

int64_t Engine::flex_bytes() const {
    const int64_t x = xflex_bytes_.load(std::memory_order_acquire);
    if (ranks_.empty() || !ranks_[0]->kv.flex()) return x;
    int64_t committed = 0;
    for (const auto& r : ranks_) committed = std::max(committed, r->pools.kv().committed());
    return x + std::max<int64_t>(committed - flex_floor_bytes_, 0);
}

int64_t Engine::flex_release(int64_t bytes, bool preempt, int64_t wait_ms, bool kv) {
    if (bytes <= 0 || ranks_.empty() || parked_.load()) return 0;
    const bool has_kv = kv && ranks_[0]->kv.flex();
    if (!has_kv && xflex_bytes_.load() <= 0) return 0;
    std::unique_lock<std::mutex> lk(flex_mu_);
    if (flex_pending_.load(std::memory_order_acquire)) return RAD_E_STATE;
    flex_want_ = bytes;
    flex_preempt_ = preempt;
    flex_kv_ = has_kv;
    /* One owner holds this handoff until completion or timeout. A service that was waiting
     * on the mutex must recheck pending before touching this or a subsequent request. */
    flex_got_ = 0;
    flex_done_ = false;
    flex_status_ = RAD_OK;
    flex_pending_.store(true, std::memory_order_release);
    sched_.wake();
    flex_cv_.wait_for(lk, std::chrono::milliseconds(wait_ms), [&] {
        return flex_done_ || stopping_.load(std::memory_order_acquire);
    });
    flex_pending_.store(false, std::memory_order_release);
    return flex_done_ && flex_status_ < 0 ? flex_status_ : std::max<int64_t>(flex_got_, 0);
}

/* On the step loop's thread, between steps with nothing issued ahead: the expert slab's fleet loan
 * first, then (unless only the experts' flex was asked for) the cache's free top, the prefix
 * cache and, with `flex_preempt_`, the running requests, until `flex_want_` bytes can go; then the
 * mark moves on every rank and the stripes above it are unbacked. */
void Engine::flex_service() {
    if (!flex_pending_.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(flex_mu_);
    if (!flex_pending_.load(std::memory_order_acquire) || flex_done_) return;
    flex_status_ = drain_streams();
    if (flex_status_ < 0) {
        flex_done_ = true;
        flex_cv_.notify_all();
        return;
    }
    /* The experts' loan first: giving it back is an address change for each unit in it. */
    int64_t xgot = 0;
    {
        TpCardPause pause(rank_devices());
        xgot = xflex_give(flex_want_);
    }
    if (xgot < 0) {
        flex_status_ = (int)xgot;
        memory_fence_status_.store(flex_status_, std::memory_order_release);
        flex_done_ = true;
        flex_cv_.notify_all();
        return;
    }
    if (xgot >= flex_want_ || !flex_kv_) {
        flex_got_ = xgot;
        flex_done_ = true;
        flex_cv_.notify_all();
        return;
    }
    KVManager& k0 = ranks_[0]->kv;
    const int64_t tb = std::max<int64_t>(k0.flex_token_bytes(), 1);
    const int64_t want = (flex_want_ - xgot + tb - 1) / tb;
    const int64_t floor_loan = k0.flex_floor_loan();
    const int64_t cur = sched_.locked([&] { return k0.loan_tokens(); });
    /* spare_tokens() counts from the top of the carve, and a flex carve's top is the unbacked
     * reservation: what is free below the live mark is that less the loan. Never below the floor
     * the claim pays for. */
    auto room_locked = [&] {
        return std::max<int64_t>(std::min(k0.spare_tokens() - cur, floor_loan - cur), 0);
    };
    auto room = [&] { return sched_.locked(room_locked); };
    int64_t spare = room();
    /* What the floor lets go however empty the cache is. Past that, evicting or preempting costs
     * conversations and frees nothing the fleet can have. */
    const int64_t goal = std::min(want, std::max<int64_t>(floor_loan - cur, 0));
    if (spare < goal && cfg_.prefix_cache) {
        (void)sched_.evict_prefix_until([&] { return room_locked() >= goal; });
        spare = room();
    }
    if (spare < goal && flex_preempt_) {
        const int n = sched_.preempt_until([&] { return room_locked() >= goal; });
        if (sched_.has_deferred()) sched_.release_deferred();
        if (n > 0)
            RAD_INFO("flex: %d running request(s) go back to the queue so a higher-priority model "
                     "takes the cache", n);
        spare = room();
    }
    const int64_t take = std::min(goal, spare);
    int64_t before = 0;
    for (const auto& r : ranks_) before = std::max(before, r->pools.kv().committed());
    if (take > 0 && sched_.locked([&] { return k0.set_loan(cur + take); }) == RAD_OK) {
        for (size_t i = 1; i < ranks_.size(); ++i) (void)ranks_[i]->kv.set_loan(cur + take);
        TpCardPause pause(rank_devices());
        for (auto& r : ranks_) {
            (void)rad_dev_set(r->device);
            if (const int rc = r->kv.flex_unback_above(cur + take); rc < 0)
                RAD_WARN("flex: rank %d could not unback its cache above the new mark: %s (%s)",
                         r->index, rad_strerror(rc), rad_dev_last_error());
        }
        (void)rad_dev_set(ranks_[0]->device);
    }
    int64_t after = 0;
    for (const auto& r : ranks_) after = std::max(after, r->pools.kv().committed());
    flex_got_ = xgot + std::max<int64_t>(before - after, 0);
    RAD_INFO("flex: asked for %s, the cache could give %lld of %lld tokens, gave back %s",
             humanb(flex_want_).c_str(), (long long)take, (long long)want, humanb(flex_got_).c_str());
    flex_done_ = true;
    flex_cv_.notify_all();
}

/* The slab's backed bytes a card after a recall, the most any rank still has backed; also clears
 * what the slab asks the fleet for. */
int64_t Engine::xflex_settle() {
    int64_t left = 0;
    for (auto& r : ranks_) left = std::max(left, r->xflex.committed());
    xflex_bytes_.store(left, std::memory_order_release);
    xflex_want_.store(0, std::memory_order_release);
    return left;
}

/* On the step loop, every stream drained: the slab's units in the fleet's slots past the new loan
 * go back to their host copies (Mover::reclaim), and the granules they leave are unbacked. The
 * bytes given back on each card. The slab does not grow again for five seconds, so the model that
 * asked for the room gets it first. */
int64_t Engine::xflex_give(int64_t bytes) {
    const int64_t current = xflex_bytes_.load(std::memory_order_acquire);
    if (bytes <= 0 || current <= 0) return 0;
    const int64_t granule = std::max<int64_t>(VMem::granularity(), 1);
    const int64_t amount = bytes >= current ? current : align_up(bytes, granule);
    const int64_t target = std::max<int64_t>(current - amount, 0);
    std::vector<int64_t> keep(ranks_.size()), offer(ranks_.size());
    int64_t previous_usable = current;
    /* Physical backing can differ after a failed grow. A recall may reduce, never increase,
     * each rank's published capacity. Any still-held units remain physically backed. */
    for (size_t index = 0; index < ranks_.size(); ++index) {
        auto& rank = *ranks_[index];
        if (rad_dev_set(rank.device) < 0) return RAD_E_DEVICE;
        const int64_t suffix = rank.xflex.committed_suffix();
        const int64_t usable = std::min(rank.mover.loan_offered(Mover::kLendFleet), suffix);
        previous_usable = std::min(previous_usable, usable);
        offer[index] = std::min(target, usable);
        if (rank.mover.flex_capacity() > 0) {
            const int status = rank.mover.reclaim(Mover::kLendFleet, offer[index], &rank.heat);
            if (status < 0) return status;
        }
        const int64_t held = align_up(rank.mover.loan_held(Mover::kLendFleet), granule);
        if (held > suffix) return RAD_E_STATE;
        keep[index] = std::max(offer[index], held);
    }
    for (size_t index = 0; index < ranks_.size(); ++index)
        RAD_TRY(ranks_[index]->mover.set_loan(Mover::kLendFleet, offer[index]));
    int status = RAD_OK;
    for (size_t index = 0; index < ranks_.size(); ++index) {
        auto& rank = *ranks_[index];
        int rc = rad_dev_set(rank.device);
        if (rc >= 0) rc = rank.xflex.decommit(0, std::max<int64_t>(rank.xflex.size() - keep[index], 0));
        if (rc < 0) {
            RAD_WARN("expert flex: rank %d backing recall failed: %s (%s)", rank.index,
                     rad_strerror(rc), rad_dev_last_error());
            if (status >= 0) status = rc;
        }
    }
    (void)rad_dev_set(ranks_[0]->device);
    const int64_t remaining = xflex_settle();
    xflex_retry_ns_ = rad_mono_ns() + 5000000000ull;
    if (status < 0) return status;
    const int64_t released = std::max<int64_t>(current - remaining, 0);
    if (released > 0) xflex_restore_.recalled(previous_usable, *std::min_element(offer.begin(), offer.end()));
    if (released > 0)
        RAD_INFO("expert flex: the slab gave back %s a card, keeps %s", humanb(released).c_str(),
                 humanb(remaining).c_str());
    return released;
}

/* Full suffix commits are idempotent. In particular, a previous partial TP operation may have
 * left fewer pages on one rank than the fleet's conservative maximum reports. Never skip those
 * pages just because another rank still has them. A failed grow keeps its partial backing
 * charged and its old loans unchanged; rolling back the whole range could unmap live experts. */
int Engine::xflex_grow_to(int64_t bytes, ExpertMemoryOps& memory, const std::vector<int>& cards) {
    if (bytes <= 0 || memory.rank_count() != ranks_.size()) return RAD_E_INVAL;
    int64_t missing = 0;
    for (size_t rank = 0; rank < ranks_.size(); ++rank) {
        const VMem& range = memory.memory(rank);
        if (bytes > range.size()) return RAD_E_INVAL;
        missing = std::max(missing, bytes - range.committed_bytes(range.size() - bytes, bytes));
    }
    const bool granted = missing > 0;
    if (granted && !broker_->flex_grow(cards, missing)) return RAD_E_FULL;
    struct Reservation {
        VramBroker* broker;
        ~Reservation() { if (broker) broker->flex_done(); }
    } reservation{granted ? broker_ : nullptr};
    TpCardPause pause(cards);
    for (size_t rank = 0; rank < ranks_.size(); ++rank) {
        int status = memory.select(rank);
        if (status >= 0) {
            VMem& range = memory.memory(rank);
            status = memory.commit(rank, range.size() - bytes, bytes);
        }
        if (status < 0) {
            if (const int fence = memory.settle(); fence < 0) {
                map_fence_pending_.store(true, std::memory_order_release);
                memory_fence_status_.store(fence, std::memory_order_release);
            }
            xflex_settle();
            return status;
        }
    }
    /* A previous commit may have mapped its pages but failed the translation-settle step.
     * Even an entirely idempotent retry must complete that fence before exposing the pages. */
    const int settled = memory.settle();
    if (settled < 0) {
        map_fence_pending_.store(true, std::memory_order_release);
        memory_fence_status_.store(settled, std::memory_order_release);
        xflex_settle();
        return settled;
    }
    if (map_fence_pending_.load(std::memory_order_acquire) && drain_streams() < 0)
        return memory_fence_status();
    for (size_t rank = 0; rank < ranks_.size(); ++rank) {
        const VMem& range = memory.memory(rank);
        if (!range.is_committed(range.size() - bytes, bytes)) {
            xflex_settle();
            return RAD_E_STATE;
        }
    }
    for (auto& rank : ranks_) {
        if (rank->mover.loan_offered(Mover::kLendFleet) < bytes)
            RAD_TRY(rank->mover.set_loan(Mover::kLendFleet, bytes));
    }
    xflex_settle();
    return RAD_OK;
}

/* Every tenth of a second on the step loop. While recently busy, or restoring backing a
 * peer's recall removed, the slab grows by up to a GiB into memory the fleet says no model
 * holds. Idle restoration stops at its previous watermark and never advertises eviction demand.
 * The slab grows again only once the units fill what it already has, leaving no more than the turnover slots and
 * half a step empty (an empty slot is VRAM nothing uses). A refusal is remembered, so the fleet
 * can make room for it (expert_flex_wanted), and asked again a second later; a backing that fails
 * waits five seconds. */
void Engine::xflex_tick(bool busy, const std::vector<int>& cards) {
    if (xflex_cap_ <= 0 || !broker_) return;
    const uint64_t now = rad_mono_ns();
    if (busy) xflex_busy_ns_ = now;
    if (now - xflex_ns_ < 100000000ull) return;
    xflex_ns_ = now;
    const int64_t cur = xflex_bytes_.load(std::memory_order_acquire);
    // Physical charge is the maximum across ranks. Only a settled suffix offered on
    // every rank is usable, and can satisfy an idle restoration watermark.
    int64_t usable = map_fence_pending_.load(std::memory_order_acquire) ? 0 : cur;
    for (const auto& rank : ranks_)
        usable = std::min({usable, rank->xflex.committed_suffix(),
                           rank->mover.loan_offered(Mover::kLendFleet)});
    const bool idle_restore = now - xflex_busy_ns_ > 5000000000ull;
    const int64_t restore_limit = xflex_restore_.limit(usable, xflex_cap_);
    const int64_t limit = idle_restore ? restore_limit : xflex_cap_;
    if (idle_restore) xflex_want_.store(0, std::memory_order_release);
    if (usable >= limit) {
        xflex_want_.store(0, std::memory_order_release);
        return;
    }
    if (now < xflex_retry_ns_ || (idle_restore && !xflex_restore_.ready(now))) return;
    const Mover& m0 = ranks_[0]->mover;
    const int64_t g = std::max<int64_t>(VMem::granularity(), 1);
    int64_t step = std::min<int64_t>(((int64_t)1 << 30) / g * g, limit - usable);
    if (usable == cur) {
        const int64_t spare = m0.flex_offered_bytes() - m0.flex_used_bytes() - m0.turnover_bytes();
        if (spare > step / 2) return;
        /* Fit the tail of the tightest card without remapping for every spare page. Only
         * size ordinary growth here: a repair can need fewer pages than its loan delta.
         * Room is a hint; flex_grow still reserves the exact bytes across all ranks. */
        const int64_t chunk = align_up(int64_t{128} << 20, g);
        if (step > chunk) {
            const int64_t room = broker_->flex_room(cards);
            if (room < step) {
                step = room / chunk * chunk;
                if (step > 0 && spare > step / 2) return;
            }
        }
    }
    struct RankMemory final : ExpertMemoryOps {
        std::vector<std::unique_ptr<Rank>>& ranks;
        explicit RankMemory(std::vector<std::unique_ptr<Rank>>& r) : ranks(r) {}
        size_t rank_count() const override { return ranks.size(); }
        VMem& memory(size_t rank) override { return ranks[rank]->xflex; }
        int select(size_t rank) override { return rad_dev_set(ranks[rank]->device); }
    } memory(ranks_);
    const int64_t to = usable + step;
    const int status = step > 0 ? xflex_grow_to(to, memory, cards) : RAD_E_FULL;
    (void)rad_dev_set(ranks_[0]->device);
    if (status < 0) {
        if (status == RAD_E_FULL) {
            xflex_want_.store(xflex_restore_.refused(now, idle_restore, xflex_cap_ - usable),
                              std::memory_order_release);
            if (!idle_restore) xflex_retry_ns_ = now + 1000000000ull;
        } else {
            xflex_want_.store(0, std::memory_order_release);
            xflex_retry_ns_ = now + 5000000000ull;
            RAD_WARN("expert flex: growing to %s a card failed: %s (%s)",
                     humanb(to).c_str(), rad_strerror(status), rad_dev_last_error());
        }
        return;
    }
    xflex_want_.store(0, std::memory_order_release);
    (void)xflex_restore_.limit(to, xflex_cap_);
    if (idle_restore && to >= restore_limit)
        RAD_INFO("expert flex: restored previous %s of backing a card while idle; "
                 "cached expert fill continues", humanb(to).c_str());
    if (to >= xflex_cap_ || cur == 0)
        RAD_INFO("expert flex: the slab grows into memory no model holds: %s a card of up to %s",
                 humanb(to).c_str(), humanb(xflex_cap_).c_str());
}

/* What the fleet could still grow the cache by, for admission, every tenth of a second. */
void Engine::flex_room_tick(uint64_t now_ns) {
    if (!broker_ || ranks_.empty() || !ranks_[0]->kv.flex()) return;
    if (now_ns - flex_room_ns_ < 100000000ull) return;
    flex_room_ns_ = now_ns;
    const int64_t tb = std::max<int64_t>(ranks_[0]->kv.flex_token_bytes(), 1);
    ranks_[0]->kv.set_flex_room(broker_->flex_room(rank_devices()) / tb);
}

int64_t Engine::release_host_spare() {
    if (!parked_.load() || ck_released_.load() || !ck_store_.enabled() || ck_store_.used_slots() > 0) return 0;
    EngineScope es(owner_, cfg_.served_model_name.c_str());
    ck_slot_   = ck_store_.slot_bytes();
    ck_cap_    = ck_store_.cap_bytes();
    ck_pinned_ = ck_store_.pinned_bytes();
    {
        TpCardPause pause(rank_devices());
        ck_store_.close();
    }
    ck_released_.store(true, std::memory_order_release);
    return ck_pinned_;
}

int Engine::repin_host_spare(std::string* why) {
    if (!ck_released_.load()) return RAD_OK;
    int rc = RAD_OK;
    {
        TpCardPause pause(rank_devices());
        rc = ck_store_.open(ck_slot_, ck_cap_);
    }
    if (rc != RAD_OK) {
        *why = "the checkpoint slots' " + humanb(ck_pinned_) +
               " of pinned host memory could not be pinned again: " + rad_strerror(rc);
        return rc;
    }
    ck_released_.store(false, std::memory_order_release);
    return RAD_OK;
}

int Engine::unpark(std::string* why) { return unpark_with(why, nullptr); }

int Engine::page_back_in(int64_t* left) {
    std::vector<PageSpan> refill;
    {
        TpCardPause pause(rank_devices());
        if (const int rc = dev_page_in_begin(owner_, left, &refill); rc < 0) return rc;
    }
    /* Hold the card gate across all active cards while refill_weights() pins host staging buffers
     * and issues async GPU copy blits, so neither its KFD host-pin lock/unlock nor its GPU copy
     * stream collides with a co-resident model's active compute kernels. */
    int frc = RAD_OK;
    {
        std::vector<int> hold_cards = rank_devices();
        {
            std::lock_guard<std::mutex> lk(g_tp_mu);
            const std::vector<int> active = all_active_cards_locked();
            hold_cards.insert(hold_cards.end(), active.begin(), active.end());
        }
        TpStepLock gpu_active(hold_cards, true);
        frc = refill_weights(refill, "restore", [this] { return dev_page_in_cleared(owner_); });
    }
    int erc = RAD_OK;
    std::string elastic_why;
    int irc = RAD_OK;
    {
        TpCardPause pause(rank_devices());
        /* Drain in-flight page-in copies and swap their mappings BEFORE committing elastic VMem
         * ranges and settling page tables on the same cards. */
        irc = dev_page_in_end(owner_);
        if (frc >= 0 && irc >= 0) {
            erc = dev_page_in_elastic(owner_);
            if (erc < 0) {
                const char* w = rad_dev_last_error();
                elastic_why = w && *w ? w : rad_strerror(erc);
            }
        }
    }
    if (frc < 0) {
        device_set_error("the weights paged back empty could not be read from the container again (%s)",
                         rad_strerror(frc));
        return frc;
    }
    if (irc < 0) return irc;
    if (erc < 0) {
        device_set_error("the KV cache and expert ranges could not be backed again: %s",
                         elastic_why.c_str());
        return erc;
    }
    /* The elastic KV pool was discarded on park and re-backed with fresh, uninitialised pages.
     * Re-initialise the kvstream residency maps and control counters carved out of it on every
     * rank (as configure_kv does at bring-up) and reset stream_prev_ so cumulative counter deltas
     * start from zero again. Hold TpStepLock across rank_devices() so async GPU memsets cannot
     * overlap concurrent KFD host pinning (repin_host_spare). */
    {
        TpStepLock gpu_active(rank_devices(), true);
        const int prev_dev = dev_current();
        for (auto& r : ranks_) {
            if (r->kv.stream_cost().groups <= 0) continue;
            if (rad_dev_set(r->device) < 0) {
                (void)rad_dev_set(prev_dev);
                device_set_error("selecting rank %d device for kvstream restore failed", r->index);
                return RAD_E_DEVICE;
            }
            if (const int krc = kvstream_fill(r->kv); krc < 0) {
                (void)rad_dev_set(prev_dev);
                device_set_error("kvstream maps on rank %d could not be re-initialised after restore: %s",
                                 r->index, rad_strerror(krc));
                return krc;
            }
        }
        (void)rad_dev_set(prev_dev);
    }
    stream_prev_.clear();
    stream_pending_past_ring_ = 0;
    return RAD_OK;
}

int Engine::unpark_live(std::string* why, int64_t* left) {
    *left = 0;
    return unpark_with(why, left);
}

/* unpark() with `left` null, unpark_live() otherwise: the memory comes back (whole, or live with
 * `left` bytes still in host memory), the step loop leaves its rest, and the front routes to the
 * model again. */
int Engine::unpark_with(std::string* why, int64_t* left) {
    if (!parked_.load()) return RAD_OK;
    EngineScope es(owner_, cfg_.served_model_name.c_str());
    /* Restore parked all-reduce scratch before paging pools back in, releasing only enough VMem
     * spares on each affected card to satisfy hipExtMallocWithFlags / hipMalloc. Spares released
     * to the driver are wiped asynchronously, so retry briefly on RAD_E_NOMEM without holding
     * TpCardPause across sleeps. */
    bool ar_restored = false;
    if (ar_restore_fn_ && ar_parked_bytes_fn_ && slot_base_ >= 0) {
        const std::vector<int> devs = sorted_unique_cards(rank_devices());
        bool need_restore = false;
        for (int d : devs) {
            const long long need = ar_parked_bytes_fn_(slot_base_, d);
            if (need > 0) {
                (void)dev_vmem_trim_bytes(d, need + (128LL << 20));
                need_restore = true;
            }
        }
        if (need_restore) {
            int arc = RAD_OK;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
            for (;;) {
                {
                    TpCardPause pause(devs);
                    arc = ar_restore_fn_(slot_base_);
                }
                if (arc != RAD_E_NOMEM || std::chrono::steady_clock::now() >= deadline) break;
                for (int d : devs) {
                    const long long need = ar_parked_bytes_fn_(slot_base_, d);
                    if (need > 0) (void)dev_vmem_trim_bytes(d, need + (128LL << 20));
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            if (arc < 0) {
                *why = "restoring all-reduce scratch failed";
                return arc;
            }
            ar_restored = true;
        }
    }
    /* The snapshot store is pinned again beside the page-in (q27's 4 GiB takes 0.2-0.3 s), not
     * before it: neither waits on the other, and the step loop stays at rest until both are done.
     * On a failure of either the fleet unloads the model, so the order of the two is free. */
    std::string pin_why;
    int pin_rc = RAD_OK;
    std::thread pin;
    if (ck_released_.load())
        pin = std::thread([&] {
            EngineScope pes(owner_, cfg_.served_model_name.c_str());
            pin_rc = repin_host_spare(&pin_why);
        });
    const int prc = page_back_in(left);
    if (pin.joinable()) pin.join();
    if (prc < 0) {
        *why = std::string("paging in failed: ") + rad_dev_last_error();
        if (ar_restored && ar_park_fn_) {
            TpCardPause pause(rank_devices());
            (void)ar_park_fn_(slot_base_);
        }
        return prc;
    }
    if (pin_rc < 0) {
        *why = pin_why;
        if (ar_restored && ar_park_fn_) {
            TpCardPause pause(rank_devices());
            (void)ar_park_fn_(slot_base_);
        }
        return pin_rc;
    }
    parked_.store(false, std::memory_order_release);
    hold_release();
    while (hold_ack_.load(std::memory_order_acquire) && !stopping_.load())
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    if (SrvPin srv_pin = pin_srv()) {
        if (!stop_requested_.load(std::memory_order_acquire) && !front_->stopping() &&
            loop_status_.load(std::memory_order_acquire) >= 0)
            front_->attach(cfg_.served_model_name, front_aliases_copy(), srv_pin.srv);
    }
    return RAD_OK;
}

int Engine::run_quiet(const std::function<int()>& fn) {
    std::lock_guard<std::mutex> caller(quiet_call_mu_);
    std::unique_lock<std::mutex> lk(quiet_mu_);
    quiet_fn_ = &fn;
    quiet_done_ = false;
    quiet_pending_.store(true, std::memory_order_release);
    sched_.wake();
    /* Polled for a stop: the step loop may end without passing a step boundary again,
     * or park into hold_point() where quiet_service() does not run. */
    while (!quiet_cv_.wait_for(lk, std::chrono::milliseconds(50), [&] {
        return quiet_done_ || stopping_.load(std::memory_order_acquire) ||
               hold_ack_.load(std::memory_order_acquire) ||
               parked_.load(std::memory_order_acquire);
    })) {}
    quiet_pending_.store(false, std::memory_order_release);
    quiet_fn_ = nullptr;
    return quiet_done_ ? quiet_rc_ : RAD_E_STATE;
}

/* On the step loop's thread, with nothing issued ahead: every rank's streams drained (the compute
 * stream and the mover's, as for a park), then run_quiet's function. */
void Engine::quiet_service() {
    if (!quiet_pending_.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(quiet_mu_);
    if (quiet_done_ || !quiet_fn_) return;
    const int dev = dev_current();
    quiet_rc_ = drain_streams();
    if (quiet_rc_ >= 0) {
        for (auto& rk : ranks_) rk->mover.flush_invalidations();
        TpCardPause pause(rank_devices());
        quiet_rc_ = (*quiet_fn_)();
    }
    (void)rad_dev_set(dev);
    quiet_done_ = true;
    quiet_cv_.notify_all();
}

int32_t* Engine::Readback::reserve(int64_t count) {
    if (count <= n) return p;
    if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
    p = static_cast<int32_t*>(rad_dev_alloc(count * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED));
    n = p ? count : 0;
    return p;
}

Engine::Readback::~Readback() {
    if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
}

static void destroy_dev_events(const std::vector<RadEvent>& ev, const std::vector<int>& dev) {
    const int prev = dev_current();
    bool switched = false;
    for (size_t i = 0; i < ev.size(); ++i) {
        if (!ev[i]) continue;
        if (i < dev.size() && dev[i] >= 0) { (void)rad_dev_set(dev[i]); switched = true; }
        rad_event_destroy(ev[i]);
    }
    if (switched && prev >= 0) (void)rad_dev_set(prev);
}

int sync_dev_events(const std::vector<RadEvent>& ev, const std::vector<int>& dev) {
    const int prev = dev_current();
    bool switched = false;
    int st = RAD_OK;
    for (size_t i = 0; i < ev.size(); ++i) {
        if (!ev[i]) continue;
        if (i < dev.size() && dev[i] >= 0) { (void)rad_dev_set(dev[i]); switched = true; }
        const int es = rad_event_sync(ev[i]);
        if (es < 0 && st >= 0) st = es;
    }
    if (switched && prev >= 0) (void)rad_dev_set(prev);
    return st;
}

Engine::ExportEvents::~ExportEvents() { destroy_dev_events(ev, dev); }

Engine::P2PSnapPending::~P2PSnapPending() { destroy_dev_events(d2h_ev, d2h_dev); }

void Engine::poll_p2p_snaps_locked() {
    if (p2p_snap_pending_.empty()) return;
    const int prev = dev_current();
    bool switched = false;
    for (auto it = p2p_snap_pending_.begin(); it != p2p_snap_pending_.end(); ) {
        bool all_done = true;
        bool err = false;
        for (size_t i = 0; i < it->second.d2h_ev.size(); ++i) {
            if (!it->second.d2h_ev[i]) continue;
            if (i < it->second.d2h_dev.size() && it->second.d2h_dev[i] >= 0) {
                (void)rad_dev_set(it->second.d2h_dev[i]);
                switched = true;
            }
            const int q = rad_event_query(it->second.d2h_ev[i]);
            if (q == 0) { all_done = false; break; }
            if (q < 0) { err = true; break; }
        }
        if (err) {
            /* Fence all ranks before deciding whether either the destination ck_store_ slot or
             * the source P2P snapshot slot is safe to recycle. */
            const bool fenced = sync_dev_events(it->second.d2h_ev, it->second.d2h_dev) >= 0 &&
                                drain_tier_streams() >= 0;
            RAD_ERR("handoff: P2P snapshot D2H persistence failed on checkpoint slot %d; retiring "
                    "slot%s", it->first, fenced ? "" : " (keeping slot and parcel pinned)");
            if (!ranks_.empty()) ranks_[0]->prefix.retire_ckpt_slot(it->first, fenced);
            if (!fenced && it->second.parcel) {
                std::lock_guard<std::mutex> qlk(export_q_mu_);
                parcel_kept_.push_back(it->second.parcel);
            }
            it = p2p_snap_pending_.erase(it);
        } else if (all_done) {
            it = p2p_snap_pending_.erase(it);
        } else {
            ++it;
        }
    }
    if (switched && prev >= 0) (void)rad_dev_set(prev);
}

int Engine::fence_p2p_snap_locked(int32_t ck_slot) {
    auto it = p2p_snap_pending_.find(ck_slot);
    if (it == p2p_snap_pending_.end()) return RAD_OK;
    const int st = sync_dev_events(it->second.d2h_ev, it->second.d2h_dev);
    if (st < 0) {
        if (it->second.parcel) {
            std::lock_guard<std::mutex> qlk(export_q_mu_);
            parcel_kept_.push_back(it->second.parcel);
        }
        p2p_snap_pending_.erase(it);
        return st;
    }
    p2p_snap_pending_.erase(it);
    return RAD_OK;
}

void Engine::drain_p2p_snaps() {
    std::unordered_map<int32_t, P2PSnapPending> pending;
    {
        const auto lk = sched_.hold();
        pending.swap(p2p_snap_pending_);
    }
    for (auto& kv : pending) (void)sync_dev_events(kv.second.d2h_ev, kv.second.d2h_dev);
}

Engine::~Engine() {
    export_pump_stop();
    if (p2p_stream_sink_) p2p_stream_sink_->close();
    {
        std::lock_guard<std::mutex> lk(p2p_peers_mu_);
        for (auto& pr : p2p_arena_wakes_)
            if (auto a = pr.first.lock()) a->remove_wake(pr.second);
        p2p_arena_wakes_.clear();
    }
    /* A destructor cannot retain ownership for a retry. Do not unwind through allocations
     * the device might still use: the established device-fault policy is a process restart. */
    if (!producers_stopped() || drain_streams() < 0)
        fatal("model %s: refusing to free memory after a failed device fence; exiting for restart",
              cfg_.served_model_name.c_str());
    export_ev_pool_.clear();
    depth_log_stats("final");
    /* The control vector's per-rank direction copies. Uploaded at declare, outside any arena, so
     * nothing else frees them; each rank's copy is freed with that rank's device bound, since the
     * allocator is per device. */
    for (const auto& r : ranks_) {
        if (!r || (size_t) r->index >= cvec_views_.size()) continue;
        const float* d = cvec_views_[(size_t) r->index].dir;
        if (!d) continue;
        if (rad_dev_set(r->device) < 0) continue;
        rad_dev_free((void*) d, RAD_MEM_DEVICE);
        cvec_views_[(size_t) r->index].dir = nullptr;
    }
    cvec_views_.clear();
    merge_release();
    /* --profile-ops prints its final table here, the last point where the program still holds
     * the op table the rows name. */
    if (cfg_.profile_ops) for (auto& r : ranks_) r->ctx.dump_profile();
    if (stream_ctl_p_) rad_dev_free(stream_ctl_p_, RAD_MEM_HOST_PINNED);
    for (int k = 0; k < 2; ++k)
        if (tgate_pid_host_[k]) rad_dev_free(tgate_pid_host_[k], RAD_MEM_HOST_PINNED);
    for (float* p : kld_host_) if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
    if (pooled_host_) rad_dev_free(pooled_host_, RAD_MEM_HOST_PINNED);
    for (auto& r : ranks_) {
        if (r->score_host) rad_dev_free(r->score_host, RAD_MEM_HOST_PINNED);
        for (int k = 0; k < 2; ++k) {
            if (r->te_cols_stage[k])   rad_dev_free(r->te_cols_stage[k], RAD_MEM_HOST_PINNED);
            if (r->te_boosts_stage[k]) rad_dev_free(r->te_boosts_stage[k], RAD_MEM_HOST_PINNED);
        }
    }
    /* The tiering summary, here for the same reason, and only for a dynamic plan. Its per-layer
     * residency histogram shows whether the global ranking starved a layer, which a hit rate
     * cannot. */
    for (auto& r : ranks_) {
        if (!r->heat.enabled()) continue;
        LogRank lr(r->index);
        RAD_INFO("%s", r->heat.report().c_str());
        RAD_INFO("  routing evidence: %llu layer-histograms credited, %llu layer-sweeps found "
                 "nothing new, %llu dropped by a ring shallower than the run-ahead",
                 (unsigned long long)r->heat_credited, (unsigned long long)r->heat_idle,
                 (unsigned long long)r->ctx.route_dropped());
        RAD_INFO("%s", r->mover.report().c_str());
    }
    /* Drain the transfer streams before the contexts. Ctx::shutdown drains the compute streams
     * and frees the arena, but the mover's stream also copies into the arena (the prefill
     * stager's ring, lent slab slots) and would otherwise drain only later, with the mover. A fill
     * landing in a freed arena is a GPU memory fault. */
    for (auto& r : ranks_) {
        (void)r->mover.sync_transfers();
        r->tierx.quiesce();
    }
    /* Pause co-resident GPU steps on our cards while tearing down streams, pinned pools, and
     * VMem weight/KV/arena mappings so KFD never sends REMOVE_QUEUE mid-kernel on another model. */
    const std::vector<int> teardown_cards = rank_devices();
    {
        TpCardPause pause(teardown_cards);
        /* The step batch's staging, events and media buffers (BatchBuilder), freed BEFORE ctx.shutdown()
         * destroys the rank streams that BatchBuilder::free_media() may sync, and while the ranks' KV
         * managers the scheduler releases sequences into still exist. */
        sched_.fini();
        /* Drain and close the checkpoint store before destroying rank streams/contexts so any
         * in-flight disk writes and RadEvents complete cleanly while the device layer is alive. */
        ck_store_.close();
        for (auto& r : ranks_) {
            /* Detach the mover before ctx.shutdown() destroys the compute stream and frees the arena:
             * unissued copies are dropped and any DMA or stream copy already in flight drains first. */
            if (r->mover.detach_compute() < 0)
                fatal("rank %d: refusing to free memory after the mover's copies did not drain: %s",
                      r->index, rad_dev_last_error());
            r->ctx.shutdown();
        }
        if (cards_claimed_) {
            const std::vector<int> cards = rank_devices();
            (void)rad_dev_cards_claim(cards.data(), (int)cards.size(), 0);
            cards_claimed_ = false;
        }
        /* The streamed groups' host mirrors are pinned outside every pool; freed after the contexts,
         * since a pass reads them. Safe after a failed bring-up. */
        for (auto& r : ranks_) r->kv.free_stream(rad_device_allocator());
        step_state_fini();
        ranks_.clear();
        for (TableCopy& c : table_copies_) table_copy_free(&c);
        table_copies_.clear();
        for (TableCopy& c : table_files_) ::munmap(c.base, c.bytes);
        table_files_.clear();
        for (void* p : card_copies_) rad_dev_free(p, RAD_MEM_HOST_MAPPED);
        card_copies_.clear();
    }
    for (TableShare& t : table_shares_) table_share_close(&t);
    table_shares_.clear();
    if (reg_) reg_->close();
    if (slot_base_ >= 0) rad_engine_release(plugins_.arch_plugin, slot_base_, cfg_.tp);
}

/* ================================================================== 7. serve */
/* The step loop, where every component meets. Threading per spec §1: HTTP threads feed a request
 * queue, one scheduler thread produces one step, and one thread per tensor-parallel rank owns one
 * device.
 *
 * The batch is shared by pointer and the handoff is a barrier (rank_barrier.h), entered twice per
 * step: to release the ranks against the batch, and to join them before the sampler's answer is
 * read. The scheduler thread takes part, so the width is tp + 1.
 */

int Engine::declare_sampler(int rank, RadBuilder* b, int64_t logits_width, bool sizing) {
    Rank& r = *ranks_[(size_t)rank];
    /* A sizing declare uses a throwaway sampler: the chain must be in the Program so the buffer
     * list matches, but the rank's sampler keeps the real declare's handles. */
    Sampler scratch;
    Sampler& smp = sizing ? scratch : r.sampler;
    rad_buf scratch_tok = 0;
    rad_buf& tok = sizing ? scratch_tok : r.tok_buf;

    SamplerConfig sc{};
    sc.n_vocab       = meta_.n_vocab;
    /* This rank's vocabulary width, from the declared logits buffer (see rad_tools_declare).
     * meta_.n_vocab is the whole model's on every rank. */
    sc.n_vocab_local = logits_width > 0 ? logits_width : meta_.n_vocab;
    /* This rank's first vocabulary row, which the width cannot tell. The rule restates
     * arch/common/rad_arch.h's shard_begin rather than passing through the ABI, and is checked
     * against the declared width, so a plugin that shards differently is refused at startup
     * instead of sampling with the wrong ids. */
    sc.vocab_off = 0;
    if (sc.n_vocab_local < sc.n_vocab) {
        /* rad_arch.h vocab_per_rank: the even share when tp divides the vocabulary, otherwise
         * ceil(n / tp) rounded up to a 128-row block so a block-scaled head can be cut there; the
         * last rank is short. */
        const int64_t ceil_per = (sc.n_vocab + cfg_.tp - 1) / cfg_.tp;
        const int64_t per = (sc.n_vocab % cfg_.tp == 0) ? sc.n_vocab / cfg_.tp
                                                        : (ceil_per + 127) / 128 * 128;
        sc.vocab_off = per * rank;
        const int64_t want = std::min<int64_t>(per, sc.n_vocab - sc.vocab_off);
        if (sc.vocab_off >= sc.n_vocab || want != sc.n_vocab_local) {
            RAD_ERR("rank %d declared %lld logits columns of a %lld-token vocabulary at --tp %d; "
                    "the contiguous equal split this sampler assumes wants %lld. The plugin and "
                    "core/engine.cpp disagree about which rows this rank owns.",
                    rank, (long long)sc.n_vocab_local, (long long)sc.n_vocab, cfg_.tp,
                    (long long)want);
            return RAD_E_INVAL;
        }
    }
    sc.max_seqs      = cfg_.max_seqs;
    sc.max_spec      = cfg_.n_spec;
    /* The real step bound, not the sizing declare's level: the sampler's planes must be the same
     * buffers in every declare of the program (plan_level compares them), and a step can sample
     * no more rows than the real bound lets it carry tokens. */
    sc.max_tok       = cfg_.max_tok;
    sc.rank          = rank;
    sc.world_size    = cfg_.tp;
    sc.draft_coupling = cfg_.draft_coupling;
    sc.draft_verify_block = cfg_.draft_verify_block;
    sc.draft_verify_traversal = cfg_.draft_verify_traversal;
    RAD_TRY(smp.declare(b, sc));

    /* Where the chain writes the sampled ids. The engine declares it because rad-kbench drives the
     * same chain against its own buffer. PERSIST, since the step loop copies it back after the
     * step, when a transient's storage may belong to another buffer. One id per sampler row,
     * capped as the rows are (SamplerConfig::max_tok). */
    RadBufDecl d{};
    d.dtype    = RAD_I32;
    d.rank     = 1;
    d.shape[0] = cfg_.max_seqs * (cfg_.n_spec > 0 ? cfg_.n_spec + 1 : 1);
    if (cfg_.max_tok > 0)
        d.shape[0] = std::min<int64_t>(d.shape[0], std::max<int64_t>(cfg_.max_tok, cfg_.max_seqs));
    d.kind     = RAD_BUF_PERSIST;
    tok = rad_decl_buffer(b, "sampler.tokens", &d);
    if (!tok) return RAD_E_STATE;

    if (!cvec_.has_think_exit() && cfg_.control_vector_slots <= 0) return RAD_OK;

    /* CAST think_exit single-token logit bias (op `sample_logit_bias`): declared beside the
     * sampler when think-exit steering or slotted control vectors are active. */
    rad_op  scratch_te_op = 0;
    rad_buf scratch_te_cols = 0, scratch_te_boosts = 0;
    rad_op&  te_op     = sizing ? scratch_te_op     : r.op_think_exit_bias;
    rad_buf& te_cols   = sizing ? scratch_te_cols   : r.buf_te_cols;
    rad_buf& te_boosts = sizing ? scratch_te_boosts : r.buf_te_boosts;
    const int64_t te_rows = d.shape[0];
    RadParam tep[2] = {
        RadParam{ "M", RAD_P_RANGE, 1, te_rows, nullptr },
        RadParam{ "n_vocab", RAD_P_INT, (long long)sc.n_vocab_local, 0, nullptr },
    };
    te_op = rad_decl_op(b, "sample_logit_bias", tep, 2, nullptr, 0);
    RadBufDecl tdb{};
    tdb.dtype = RAD_I32; tdb.rank = 1; tdb.shape[0] = te_rows; tdb.kind = RAD_BUF_PERSIST;
    te_cols = rad_decl_buffer(b, "cast.think_exit_cols", &tdb);
    tdb.dtype = RAD_F32;
    te_boosts = rad_decl_buffer(b, "cast.think_exit_boosts", &tdb);
    if (!sizing) r.te_rows_cap = te_rows;
    return (te_cols && te_boosts) ? RAD_OK : RAD_E_STATE;
}

/* ------------------------------------------------------------------ the tiering seam
 *
 * The heat engine dispatches per step, not per layer: the mover relocates only between steps
 * (Ctx::run_step syncs the residency table once at its top), so a mid-step table edit would be
 * seen by some issues and not others.
 *
 * It runs once per step, after the step's forward pass is queued:
 *
 *   - After, so it runs under the pass instead of in front of it (ahead of a draft pass the
 *     device is idle). Its changes cannot reach the pass just issued: table edits apply at the
 *     next run_step, and a freed slot is quarantined behind an event recorded after this pass.
 *   - On the trunk pass only, since a swap rarely clears the hysteresis between passes of one
 *     step and each call ranks the whole movable set. Draft-pass histograms accumulate in the
 *     step's bank and are credited next step, weighted by pass count.
 *   - `begin_dispatch` only retires; the issue call below is the other half. Retiring without
 *     issuing stalls the mover (mover.h).
 *   - It credits the previous step's histograms, whose copies land asynchronously while that step
 *     runs (spec §5.5); `histogram_ready` says which have landed.
 *
 * On long prefill chunks the host runs many steps ahead of the card, so most histograms have not
 * landed and are skipped (about 2% credited with 2048-token chunks, nearly all at decode shapes).
 * The counters report this, and the link panel's expert-streaming share reads near zero for the
 * same reason.
 *
 * `heat_seen` prevents crediting a bank twice: a bank keeps its counts until the next report, so a
 * step where a layer did not route (a drafter pass) would re-credit the stale plane.
 */
/* Every landed histogram of a step before `before_step`, oldest first per layer, into
 * `r.heat_rows`; nothing is credited yet. */
void Engine::find_histograms(Rank& r, int before_step) {
    const int n_layer = r.ctx.n_route_layers();
    if ((int)r.heat_seen.size() != n_layer) r.heat_seen.assign((size_t)n_layer, -1);
    /* Find all histograms first, then credit them in order. Each is a card-written row in host
     * memory (every line a cache miss), and one credit is too little work to hide the next fetch.
     * Prefetching two rows ahead keeps 32 lines in flight, about what one core sustains. */
    int8_t landed[kRouteBanks];
    std::memset(landed, -1, sizeof landed);
    std::vector<Rank::HeatRow>& rows = r.heat_rows;
    rows.clear();
    for (int l = 0; l < n_layer; ++l) {
        /* Drain every landed histogram for the layer. The host runs this once per issued step,
         * possibly far ahead of the card, so several may have landed since the last visit, and the
         * newest is often still in flight. */
        int seen = r.heat_seen[(size_t)l];
        bool any = false;
        for (;;) {
            const int bank = r.ctx.next_histogram(l, seen, before_step, landed);
            if (bank < 0) break;
            const int32_t* h = r.ctx.last_histogram(l, bank);
            if (!h) break;
            rows.push_back({l, bank, h});
            seen = r.ctx.last_histogram_step(l, bank);
            any = true;
        }
        if (!any) ++r.heat_idle;
    }
}

/* --expert-stats: one found histogram into the rank's tally (place/xstats.h), from the same row
 * the heat engine reads. The caller holds the tally. */
static void xstats_credit(XsTally* xs, Ctx& ctx, int layer, int bank, const int32_t* h) {
    const RadRouting* rt = ctx.last_routing(layer);
    const int64_t n = rt ? std::min<int64_t>(rt->n_expert, ctx.route_n_expert()) : 0;
    xs->credit(layer, ctx.last_histogram_step(layer, bank), h, n,
               ctx.last_histogram_reports(layer, bank), rt ? rt->top_k : 0);
}

/* The drain alone, for the tally, where the heat engine is off or the engine is stopping
 * (`before_step` INT_MAX once the streams are drained). */
void Engine::xstats_drain(Rank& r, XsTally* xs, int before_step) {
    find_histograms(r, before_step);
    std::lock_guard<std::mutex> lk(xs->mutex());
    for (const Rank::HeatRow& hr : r.heat_rows) {
        xstats_credit(xs, r.ctx, hr.layer, hr.bank, hr.h);
        r.heat_seen[(size_t)hr.layer] = r.ctx.last_histogram_step(hr.layer, hr.bank);
        r.ctx.mark_credited(hr.layer, hr.bank);
        ++r.heat_credited;
    }
    xs->note_dropped(r.ctx.route_dropped());
}

void Engine::tiering_dispatch(Rank& r, int step) {
    XsTally* const xs = xstats_ ? xstats_->tally(r.index) : nullptr;
    if (!r.heat.enabled()) {
        if (xs) xstats_drain(r, xs, step);
        return;
    }

    r.mover.begin_dispatch(step, &r.heat);

    find_histograms(r, step);
    std::vector<Rank::HeatRow>& rows = r.heat_rows;
    const int32_t n_ex = (int32_t)r.ctx.route_n_expert();
    constexpr size_t kAhead = 2;
    std::unique_lock<std::mutex> xl;
    if (xs) xl = std::unique_lock<std::mutex>(xs->mutex());
    for (size_t i = 0; i < rows.size() && i < kAhead; ++i) r.heat.prefetch(rows[i].h, n_ex);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (i + kAhead < rows.size()) r.heat.prefetch(rows[i + kAhead].h, n_ex);
        const Rank::HeatRow& hr = rows[i];
        /* A bank can hold several passes (a draft head reports once per pass into one bank), so
         * weight it by the report count, or the layer's experts are underpriced and drained. */
        const int reps = r.ctx.last_histogram_reports(hr.layer, hr.bank);
        const bool pf = r.ctx.last_histogram_prefill(hr.layer, hr.bank);
        r.heat.observe(hr.layer, hr.h, n_ex, reps > 1 ? (float)reps : 1.0f, pf);
        /* The row is in cache now. */
        if (xs) xstats_credit(xs, r.ctx, hr.layer, hr.bank, hr.h);
        r.heat_seen[(size_t)hr.layer] = r.ctx.last_histogram_step(hr.layer, hr.bank);
        r.ctx.mark_credited(hr.layer, hr.bank);
        ++r.heat_credited;
    }
    if (xs) {
        xs->note_dropped(r.ctx.route_dropped());
        xl.unlock();
    }

    /* Swaps go behind every trunk pass, one the prefill stager armed included, so the residency
     * follows a long prompt's routing as it does when nothing is staged. They share the transfer
     * stream with the stager's copies, but each promotion is a unit the stager no longer copies
     * in later passes, so long prompts stay flat while follow-up turns on the cached context hit
     * VRAM more and run faster.
     *
     * Fill after the swaps: swaps are the policy's decisions, fills only use spare memory, and a
     * fill must not take a move record the next swap needs. The turnover slots stay free behind
     * a staged pass as behind any other, since its swaps use them. */
    std::vector<Swap> swaps;
    if (r.heat.step(&swaps) < 0) return;
    /* What the turnover slots follow (MoverConfig::turnover_adaptive). */
    r.mover.swap_demand(swaps);
    for (const Swap& s : swaps) {
        /* Contract: every proposed unit is busy until `issue` takes it or `abandon` returns it;
         * a dropped proposal stays busy forever. */
        if (r.mover.issue(s, &r.heat) < 0) r.heat.abandon(s);
    }
    (void)r.mover.balance(&r.heat);
}

/* ------------------------------------------------------------------ --expert-stats
 *
 * Which model-wide expert each index of each rank's histogram is (place/xstats.h, XsMap): index e
 * is the rank's unit with group expert e, and the container's directory entry for that unit's
 * weight names the expert in the model's numbering. A checkpoint served directly has no such entry
 * and the map falls back to rank order. */
int Engine::xstats_open() {
    if (cfg_.expert_stats.empty()) return RAD_OK;
    const int n_layer = ranks_[0]->ctx.n_route_layers();
    if (n_layer <= 0) {
        RAD_WARN("--expert-stats: '%s' routes no experts; there is nothing to count and %s is not "
                 "written", meta_.name ? meta_.name : "the model", cfg_.expert_stats.c_str());
        return RAD_OK;
    }
    constexpr int32_t kUnset = INT32_MIN, kClash = -3;
    std::vector<std::vector<std::vector<int32_t>>> ids(ranks_.size());
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        const Program& P = ranks_[ri]->program;
        auto& layers = ids[ri];
        layers.assign((size_t)n_layer, {});
        for (size_t w = 1; w < P.weights.size(); ++w) {
            const WeightInfo& wi = P.weights[w];
            const int32_t l = wi.decl.group.layer, e = wi.decl.group.expert;
            if (l < 0 || l >= n_layer || e < 0) continue;
            std::vector<int32_t>& row = layers[(size_t)l];
            if ((size_t)e >= row.size()) row.resize((size_t)e + 1, kUnset);
            const RadFileEntry* fe = file_ ? file_->find(wi.source) : nullptr;
            const int32_t g = fe && fe->layer == l && fe->expert >= 0 ? fe->expert : -1;
            int32_t& at = row[(size_t)e];
            /* Every weight of one unit must name the same expert. */
            at = at == kUnset ? g : at == g ? at : kClash;
        }
        for (auto& row : layers)
            for (int32_t& v : row) if (v == kUnset || v < 0) v = -1;
    }
    std::vector<int32_t> n_model((size_t)n_layer, 0);
    for (int l = 0; l < n_layer && l < meta_.n_layers; ++l) n_model[(size_t)l] = (int32_t)meta_.n_expert;
    XsMap map;
    RAD_TRY(xs_map_build(ids, n_model, (int32_t)meta_.n_layers, &map));

    XsSnapshot info;
    info.model = meta_.name ? meta_.name : "";
    info.arch = meta_.arch_id ? meta_.arch_id : "";
    info.container = cfg_.model;
    xstats_ = std::make_unique<ExpertStats>();
    if (const int st = xstats_->init(cfg_.expert_stats, map, std::move(info)); st < 0) {
        RAD_ERR("--expert-stats: cannot write %s", cfg_.expert_stats.c_str());
        xstats_.reset();
        return st;
    }
    std::map<std::string, int> how;
    int32_t mx = 0;
    for (int l = 0; l < n_layer; ++l) {
        if (map.n_expert[(size_t)l] <= 0) continue;
        ++how[map.how[(size_t)l]];
        mx = std::max(mx, map.n_expert[(size_t)l]);
    }
    std::string hs;
    for (const auto& [k, v] : how) hs += fmt("%s%d by %s", hs.empty() ? "" : ", ", v, k.c_str());
    int counting = 0;
    for (size_t ri = 0; ri < ranks_.size(); ++ri) counting += xstats_->tally((int)ri) != nullptr;
    RAD_INFO("expert stats: %d routed layers (up to %d experts; ids %s), counted on %d of %d "
             "rank%s, written to %s every 30 s and at shutdown",
             n_layer, (int)mx, hs.c_str(), counting, cfg_.tp, cfg_.tp == 1 ? "" : "s",
             cfg_.expert_stats.c_str());
    xstats_->start();
    return RAD_OK;
}

void Engine::xstats_close() {
    if (!xstats_) return;
    xstats_->stop();
    /* The banks of the last steps are still in the ring: drain each counting rank's stream, then
     * credit them. Not after a step-loop error, where a stream may never drain. */
    if (loop_status_.load(std::memory_order_acquire) >= 0) {
        for (auto& r : ranks_) {
            XsTally* xs = xstats_->tally(r->index);
            if (!xs) continue;
            if (rad_dev_set(r->device) < 0 || rad_stream_sync(r->ctx.stream()) < 0) continue;
            xstats_drain(*r, xs, INT_MAX);
        }
        if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    }
    (void)xstats_->write(true);
}

/* ------------------------------------------------------------------ the rank thread */
void Engine::rank_loop(int index) {
    Rank& r = *ranks_[(size_t)index];
    if (r.ctx.bind_thread() < 0) {
        RAD_ERR("rank %d: could not bind its device", index);
        step_status_.store(RAD_E_DEVICE, std::memory_order_release);
    }

    for (;;) {
        barrier_->arrive_and_wait();                    /* released against this step's batch */
        if (ranks_stopping_.load(std::memory_order_acquire)) break;

        const RadBatch* b = step_batch_.load(std::memory_order_acquire);
        if (b) {
            /* This rank's view of the step, pointing at this card's staging. Its upload was issued
             * on this rank's stream, so no cross-rank fence is needed. */
            const bool multi = ranks_.size() > 1;
            auto note_fwd_done = [&]() {
                if (!multi) return;
                bool last = false;
                {
                    std::lock_guard<std::mutex> lk(build_mu_);
                    last = (++fwd_done_ >= (int)ranks_.size());
                }
                if (last) build_cv_.notify_all();
            };
            const RadBatch* mine = gen_ ? gen_->batch_for(index) : sched_.batch_for(index);
            if (!mine) {
                RAD_ERR("rank %d: the builder has no batch for this rank", index);
                step_status_.store(RAD_E_STATE, std::memory_order_release);
                note_fwd_done();
                barrier_->arrive_and_wait();
                continue;
            }
            b = mine;
            const int what = issue_what_.load(std::memory_order_acquire);
            /* --expert-stats files each pass's step kind for the drain, which reads it a step or
             * more later. An encoder pass is not a step of the token stream. */
            if (xstats_ && what != kIssueSampler && b->enc == 0)
                if (XsTally* xs = xstats_->tally(index)) xs->issued(*b);
            if (what != kIssueSampler && r.ctx.xp_on()) {
                const uint64_t ep = r.mover.pool_ranges_epoch();
                if (ep != r.xp_pool_epoch) {
                    uint64_t lo[kXpMaxPools], hi[kXpMaxPools], st[kXpMaxPools];
                    const int n = r.mover.pool_ranges(lo, hi, st, kXpMaxPools);
                    r.ctx.xp_update_pools(lo, hi, st, n);
                    r.xp_pool_epoch = ep;
                }
            }
            int s = what == kIssueSampler ? RAD_OK : r.ctx.run_step(b);
            if (s < 0) {
                RAD_ERR("rank %d step %d: %s", index, b->step, r.ctx.step_error());
                step_status_.store(s, std::memory_order_release);
                note_fwd_done();
            } else {
                note_fwd_done();
                if (b->n_out > 0 && what != kIssueModel) {
                    /* Wait for the scheduler's sampler staging (and, for TP>=2, for every peer
                     * rank to finish issuing its forward pass) so a single-rank forward failure
                     * never leaves peers issuing orphaned vocab-parallel sampler collectives. */
                    int bst = RAD_OK;
                    {
                        std::unique_lock<std::mutex> lk(build_mu_);
                        build_cv_.wait(lk, [this, multi] {
                            return build_ready_ && (!multi || fwd_done_ >= (int)ranks_.size());
                        });
                        bst = build_status_;
                    }
                    /* The sampler chain goes on the same stream behind the model with no host sync
                     * (spec §13). */
                    if (bst >= 0 && step_status_.load(std::memory_order_acquire) >= 0) {
                        /* The scored rows first: the sampler may rewrite a row in place. */
                        if (b->draft_pass == 0 && !score_rows_.empty()) s = issue_scored_rows(r);
                        if (s >= 0 && b->draft_pass == 0 && !think_exit_rows_.empty())
                            s = issue_think_exit_rows(r);
                        if (s >= 0) s = r.sampler.run(&r.ctx, r.program.logits_buf, r.tok_buf);
                        if (s < 0) {
                            RAD_ERR("rank %d step %d: sampler: %s", index, b->step, rad_strerror(s));
                            step_status_.store(s, std::memory_order_release);
                        }
                    }
                }
            }
            /* Behind the pass, once a step: see tiering_dispatch. */
            if (s >= 0 && b->draft_pass == 0 && what != kIssueModel)
                tiering_dispatch(r, b->step);

        }
        barrier_->arrive_and_wait();                    /* joined; the scheduler may read */
    }
}

/* ------------------------------------------------------------------ the scheduler thread */
int Engine::prepare_release(const RadBatch* b) {
    /* The arena level, recalling lent arena memory if this step needs it. Every rank thread is
     * parked, so the level can change and a recall can drain both streams. */
    if (const int as = arena_step(b); as < 0) return as;
    /* Grow the followers' pools to match rank 0's before the step's block table is used:
     * admission grew rank 0's cache and the new ids are already in the table. Done here, not on
     * the 100 ms arbiter tick, because the step is about to run; safe because every rank thread is
     * parked. */
    for (size_t i = 1; i < ranks_.size(); ++i) {
        if (rad_dev_set(ranks_[i]->device) < 0) {
            (void)rad_dev_set(ranks_[0]->device);
            return RAD_E_DEVICE;
        }
        if (ranks_[i]->kv.follow(ranks_[0]->kv) < 0) {
            (void)rad_dev_set(ranks_[0]->device);
            return RAD_E_NOMEM;
        }
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    /* The stage's ranges for every rank (kvstream/stage.h, "Volume"): the blocks the step's own
     * tables name. Rank 0's allocator hands out the block ids every rank uses, and the ranks are
     * parked, so no allocation races the read. Skip encoder passes, which touch no KV groups. */
    if (!b || b->enc == 0) {
        kvstream_step_runs(ranks_[0]->kv, b, sched_.step_seqs(b), &stage_runs_,
                           sched_.step_seq_ctx(b), &stage_copy_runs_);
        kvstream_bound_live(&ranks_[0]->ctx, stage_runs_, &stage_copy_runs_);
        for (size_t i = 1; i < ranks_.size(); ++i) {
            bool differ = false;
            for (size_t g = 0; g < stage_runs_.size(); ++g) {
                const RadKVStream* s0 = ranks_[0]->kv.stream_view((int)g);
                const RadKVStream* si = ranks_[i]->kv.stream_view((int)g);
                if (s0 && si && s0->block_bytes > 0 && si->block_bytes > 0 &&
                    si->block_bytes != s0->block_bytes) {
                    differ = true;
                    break;
                }
            }
            if (!differ) {
                kvstream_bound_live(&ranks_[i]->ctx, stage_runs_, &stage_copy_runs_);
            } else {
                auto scale_vec = [&](const std::vector<std::vector<KVStageRun>>& src) {
                    std::vector<std::vector<KVStageRun>> scaled = src;
                    for (size_t g = 0; g < scaled.size(); ++g) {
                        const RadKVStream* s0 = ranks_[0]->kv.stream_view((int)g);
                        const RadKVStream* si = ranks_[i]->kv.stream_view((int)g);
                        if (!s0 || !si || s0->block_bytes <= 0 || si->block_bytes <= 0 ||
                            si->block_bytes == s0->block_bytes)
                            continue;
                        for (KVStageRun& r : scaled[g]) {
                            r.off   = (r.off   / s0->block_bytes) * si->block_bytes;
                            r.bytes = (r.bytes / s0->block_bytes) * si->block_bytes;
                        }
                    }
                    return scaled;
                };
                const auto scaled_runs = scale_vec(stage_runs_);
                const auto scaled_copy = scale_vec(stage_copy_runs_);
                kvstream_bound_live(&ranks_[i]->ctx, scaled_runs, &scaled_copy);
            }
        }
    }
    /* A checkpoint inside the step: every rank's Ctx copies into its stage (Ctx::set_ckpt_snap). */
    return ckpt_stage_arm(b);
}

int Engine::issue_ahead(const RadBatch** out) {
    *out = nullptr;
    if (!pipelining_) return RAD_OK;
    /* A flex release or a quiet window waits for a step boundary with nothing in flight. */
    if (flex_pending_.load(std::memory_order_acquire) || quiet_pending_.load(std::memory_order_acquire))
        return RAD_OK;
    for (int i = 0; i < serial_rows_ && serial_done_ > 0; ++i)
        /* --draft-depth adaptive: the row's own chain (Engine::depth_row_nodes); else the rounds
         * every row ran. */
        sched_.expect_draft(serial_row_[(size_t)i].seq, depth_row_nodes(i));
    for (int i = 0; i < block_rows_; ++i) {
        const int k_exp = (depth_cfg_.on && !tree_ && (size_t)i < depth_of_.size() && depth_of_[(size_t)i] > 0)
                              ? std::min(depth_of_[(size_t)i], block_steps_)
                              : block_steps_;
        sched_.expect_draft(block_row_[(size_t)i].seq, k_exp);
    }
    const RadBatch* nb = sched_.step_next();
    if (!nb) return RAD_OK;
    /* Its rows' tokens, positions and slots, advanced on the card behind this step's acceptance
     * and drafts. */
    RAD_TRY(advance_all(ADV_TRUNK, 0, false));
    RAD_TRY(prepare_release(nb));
    issue_what_.store(kIssueModel, std::memory_order_release);
    step_batch_.store(nb, std::memory_order_release);
    barrier_->arrive_and_wait();
    barrier_->arrive_and_wait();
    const int st = step_status_.load(std::memory_order_acquire);
    if (st < 0) {
        RAD_ERR("step %d, issued ahead, failed: %s -- the engine cannot continue", nb->step,
                rad_strerror(st));
        return st;
    }
    *out = nb;
    return RAD_OK;
}

void Engine::phase_mark(int p) {
    const auto now = std::chrono::steady_clock::now();
    phase_us_[p] += std::chrono::duration<double, std::micro>(now - phase_t_).count();
    phase_t_ = now;
}

/* Every error exit from the step loop goes through here, which does three things:
 *
 *   - aborts the barrier, so the parked rank threads see `stopping_`;
 *   - fails every queued or running request and answers its connection; the scheduler then
 *     refuses new submissions;
 *   - sets `loop_status_`, which run_server watches to stop HTTP, so the process exits with the
 *     error instead of queueing requests nothing will drain (spec §17). */
int Engine::fail_loop(int st) {
    stopping_.store(true, std::memory_order_release);
    ranks_stopping_.store(true, std::memory_order_release);
    wake_hold();
    if (barrier_) barrier_->abort();
    sched_.shutdown("the engine stopped on an error and is not serving", st < 0 ? st : RAD_E_STATE);
    if (cvec_slots_) cvec_slots_->close();
    loop_status_.store(st < 0 ? st : RAD_E_STATE, std::memory_order_release);
    return st;
}

int Engine::step_loop() {
    /* The batch is built on rank 0's stream into rank 0's memory, so this thread binds rank 0's
     * device; the backend's current device is thread-local and starts at device 0. */
    if (rad_dev_set(ranks_[0]->device) < 0)
        RAD_ERR("step loop: could not bind rank 0's device");
    const std::vector<int> tp_cards = rank_devices();
    const TpGateActive tp_active(tp_cards);
    StepOut so;
    int idle = 0;
    std::vector<uint64_t> cancel;
    /* Not in KL mode: its scored rows are copied out of the logits buffer after collection, and a
     * pass issued ahead would overwrite them. */
    pipelining_ = !cfg_.kld() && !cfg_.calib() && !embedding_ &&
                  (serial_drafting() || block_drafting() || cfg_.n_spec <= 0);
    early_ids_ = !cfg_.kld() && !embedding_;
    /* A tree's acceptance moves K and V on the card behind the step issued ahead. The KL mode
     * drafts nothing and an embedding model declares no drafter, so no server reaches this today;
     * it keeps a tree from running unverified should another path turn pipelining off. */
    if (tree_ && !pipelining_) {
        RAD_ERR("speculation: drafter '%s' proposes trees, which are verified only on steps issued "
                "ahead, and this server issues none; ask the plugin for a chain", drafter_.name);
        return fail_loop(RAD_E_UNSUPPORTED);
    }
    const bool t_on = (int)log_level() >= (int)Log::Debug;
    /* The next step's forward pass when already issued behind the previous step, before its
     * readback (Scheduler::step_next). */
    const RadBatch* ahead = nullptr;
    /* Held across every GPU-active TP>=2 window (including an in-flight `ahead` step) so a newly
     * woken TP>=2 engine on overlapping cards can never launch while a prior `ahead` step is still
     * executing on the GPUs. Uncontended cost when alone is a single mutex lock per active burst. */
    std::optional<TpStepLock> tp_lock;
    /* Tracks whether a GPU step has been launched without a confirmed full drain yet, so
     * lora_epoch_ only advances on real GPU completions rather than host loop iterations. */
    bool gpu_work_pending = false;
    /* Declared after `so` and `tp_lock` so any exit (error or shutdown) drains every rank's GPU
     * stream before releasing `tp_lock` or unwinding stack buffers such as `so.lg`. */
    struct StepExitGuard {
        Engine* self;
        std::optional<TpStepLock>& tp_lock;
        bool& gpu_work_pending;
        ~StepExitGuard() {
            if (gpu_work_pending || tp_lock) {
                /* If a TP>=2 rank failed asymmetrically on a real card, a peer rank's stream may
                 * be blocked inside a GPU collective that will never finish. Bound the drain so
                 * the process exits cleanly instead of wedging under TpStepLock. */
                const bool asym_tp = self->ranks_.size() > 1 &&
                                     self->step_status_.load(std::memory_order_acquire) < 0 &&
                                     !device_is_host();
                std::mutex wmu;
                std::condition_variable wcv;
                bool drained = false;
                std::thread wd;
                if (asym_tp) {
                    wd = std::thread([&]() {
                        std::unique_lock<std::mutex> lk(wmu);
                        if (!wcv.wait_for(lk, std::chrono::seconds(15), [&]() { return drained; }))
                            fatal("step loop: TP>=2 drain timed out after an asymmetric rank "
                                  "failure; exiting rather than deadlocking under TpStepLock");
                    });
                }
                const int drc = self->drain_streams();
                if (wd.joinable()) {
                    {
                        std::lock_guard<std::mutex> lk(wmu);
                        drained = true;
                    }
                    wcv.notify_one();
                    wd.join();
                }
                if (drc < 0)
                    fatal("step loop: refusing to unwind stack buffers or release TP gate after "
                          "a failed device drain");
                gpu_work_pending = false;
                self->sched_.flush_tps_pending();
                self->reclaim_tps_events();
            }
            tp_lock.reset();
        }
    } step_exit_guard{ this, tp_lock, gpu_work_pending };
    /* A step that runs for 20 s reports where the step loop waits: its syscall and its stack.
     * Every iteration, idle or not, marks progress, so only a stuck step is reported. */
    rad::StallWatch step_watch("step", 20000);
    while (!stopping_.load(std::memory_order_acquire)) {
        step_watch.progress();
        phase_t_ = std::chrono::steady_clock::now();
        /* Release tp_lock before host/fleet boundary operations that acquire their own TpStepLock
         * (run_encodes) or TpCardPause (flex_service, quiet_service, KV flex grow), or when
         * another thread is waiting to pause the card for VMem remaps. */
        if (!ahead && tp_lock &&
            (sched_.encode_due() ||
             flex_pending_.load(std::memory_order_acquire) ||
             quiet_pending_.load(std::memory_order_acquire) ||
             tp_gate_contended(tp_cards) ||
             tower_hold_expired() ||
             (broker_ && !ranks_.empty() && ranks_[0]->kv.flex()))) {
            if (gpu_work_pending) {
                const int drc = drain_streams();
                if (drc < 0)
                    fatal("step loop: refusing to release card gate after a failed device drain (%s)",
                          rad_strerror(drc));
                gpu_work_pending = false;
                sched_.flush_tps_pending();
                reclaim_tps_events();
            }
            tp_lock.reset();
        }
        /* Encode at most one pass of media for waiting requests while nothing is in flight and
         * decode interleave is not holding prefill/encode work back. */
        if (!ahead && sched_.encode_due()) {
            if (const int es = run_encodes(); es < 0) return fail_loop(es);
        }
        if (!ahead) {
            tower_idle_tick();
            flex_service();
            quiet_service();
            flex_room_tick(rad_mono_ns());
        }
        const bool issued = ahead != nullptr;
        const RadBatch* b = ahead;
        ahead = nullptr;
        /* Read before the step looks for work, so a request added after it found none still wakes
         * the idle wait below. */
        const uint64_t woke = issued ? 0 : sched_.wake_seq();
        /* The replies that ended in the last step or were cancelled since, before a new step or an
         * admission wants their pages. Hold TpStepLock around the GPU copy so a concurrent
         * TpCardPause cannot remap/unmap VMem while checkpoint_save executes on the card. */
        if (sched_.replies_due()) {
            if (!tp_lock) tp_lock.emplace(tp_cards, true);
            if (const int rs = save_replies(&gpu_work_pending); rs < 0) return fail_loop(rs);
        }
        int step_st = RAD_OK;
        if (issued) sched_.promote_next();
        else        b = sched_.step(&step_st);
        if (step_st < 0) return fail_loop(step_st);
        if (memory_fence_status() < 0) return fail_loop(memory_fence_status());
        if (!b) {
            if (gpu_work_pending) {
                if (const int rc = drain_streams(); rc < 0) return fail_loop(rc);
                gpu_work_pending = false;
                sched_.flush_tps_pending();
                reclaim_tps_events();
            }
            tp_lock.reset();
            /* Streams are confirmed drained; any cooling LoRA slot is now safe to reuse. */
            lora_epoch_.fetch_add(lora::kSlotCoolRounds, std::memory_order_acq_rel);
            /* Idle: back off in small steps instead of spinning; the first wait is short so a new
             * request into an empty engine is not delayed. */
            step_batch_.store(nullptr, std::memory_order_release);
            drain_completed();
            sched_.publish(/*idle=*/true);
            for (auto& rk : ranks_) rk->ctx.ct_idle();   /* the CPU tail's workers may sleep */
            /* Work is waiting only on the encoder: loop immediately. */
            if (sched_.encodes_pending()) { idle = 0; continue; }
            /* Release deferred by the last step. A request cancelled while a drafter pass was being
             * built keeps its blocks until the passes naming them run (Scheduler::cancel), and
             * commit() normally releases them; an idle engine makes no commit, and those blocks
             * may be what blocks the next admission. Drain the streams first so no in-flight pass
             * still reads them. */
            if (sched_.has_deferred()) {
                if (const int rc = release_deferred_quietly(); rc < 0) return fail_loop(rc);
            }
            /* Parcels imported on a step that did not wait on the device (e.g. a non-final prefill
             * chunk or a refused admission) may still be read by either transfer streams or
             * ctx.stream() (checkpoint_restore_from_raw on a pending P2P snapshot). Drain all
             * streams before dropping the holds. */
            if (!import_hold_.empty()) {
                if (const int rc = drain_streams(); rc < 0) return fail_loop(rc);
                import_hold_.clear();
            }
            tier_tick();
            /* A handoff's copy out is in flight or waiting (or a streamed P2P chunk arrived on
             * decode): look again at the transfer's pace, not the idle wait's (up to 20 ms). */
            if (p2p_stream_sink_ && p2p_stream_sink_->pending()) {
                idle = 0;
                continue;
            }
            if (sched_.exports_pending() > 0) {
                idle = 0;
                continue;
            }
            if (!p2p_snap_pending_.empty() && idle > 20) idle = 20;
            /* A park waits here once the tiers' copies have landed, before the idle work that
             * would touch the card (the loan's fills). Release any disk-backed encoder towers
             * first so their pinned host RAM does not stay locked while parked. */
            if (hold_req_.load(std::memory_order_acquire) && !(pump_ && !pump_->copy.empty())) {
                release_towers();
                hold_point(&step_watch);
                continue;
            }
            expire_tick(rad_mono_ns());
            loan_tick(/*idle=*/true);
            xflex_tick(/*busy=*/false, tp_cards);
            /* A request (or a cancel, a park, a quiet call) wakes the wait at once; otherwise it
             * lengthens, up to 20 ms, which the periodic idle work above tolerates. Polling at
             * 1 ms woke an idle engine a thousand times a second. */
            if (idle < 200) ++idle;
            sched_.wait_idle(woke, std::chrono::microseconds(idle * 100));
            continue;
        }
        idle = 0;
        if (t_on) phase_mark(PH_PLAN);

        clear_fresh_states();

        /* Entries that want logits rows, in BatchBuilder's out_ids order: those with
         * produces_token, 1 + n_spec rows each. Row and sequence indices differ (a mid-prompt
         * chunk produces no row). */
        const StepPlan& plan = sched_.plan();
        /* One entry per request; Sampler::build_step expands each into 1 + n_draft rows itself
         * (giving each position its RNG coordinate), so one push per row would stage (1+n)^2 rows.
         * `first_row` indexes sampled tokens, so it counts rows. */
        so.reqs.clear();
        so.first_row.assign(plan.e.size(), -1);
        int32_t logit_row = 0;
        for (size_t i = 0; i < plan.e.size(); ++i) {
            const StepEntry& e = plan.e[i];
            if (!e.produces_token) continue;
            so.first_row[i] = logit_row;
            logit_row += 1 + e.n_spec;
            so.reqs.push_back(const_cast<Request*>(e.req));
        }
        so.n_rows = logit_row;
        if (const int ss = stage_scored_rows(plan, so, cancel); ss < 0) return fail_loop(ss);
        stage_think_exit_rows(plan, so);

        /* The sampler's host work, run while the ranks enqueue (see build_mu_ in engine.h). It
         * touches only request state and host grammar automata; Sampler::run issues the uploads
         * after the gate opens.
         *
         * Cancellations are collected, not applied: the rank threads read scheduler state through
         * batch_for() meanwhile. They are applied after the join, before collect_step. */
        auto stage_sampler = [&]() -> int {
        if (!so.reqs.empty() && !embedding_) {
            /* Per-request sampler state is built on first sight: the grammar (compiled at
             * admission) is positioned and DRY sequence breakers are resolved against the
             * vocabulary. Without this, `grammar` and `dry_sequence_breakers` would silently do
             * nothing. Every rank does it, since each masks its own vocabulary shard.
             *
             * A failure (e.g. a left-recursive grammar) cancels the request, not the engine. The
             * server compiles at admission, so this should be unreachable. */
            for (Request* rq : so.reqs) {
                if (!rq) continue;
                bool failed = false;
                for (auto& rk : ranks_) {
                    if (rk->sampler.has_request(rq->id)) continue;
                    std::string err;
                    if (rk->sampler.begin_request(rq->id, rq->sp, &err) < 0) {
                        RAD_ERR("sampler: request %llu could not be started: %s; cancelling it",
                                (unsigned long long)rq->id, err.c_str());
                        failed = true;
                        break;
                    }
                }
                if (failed) {
                    for (auto& rk : ranks_) rk->sampler.end_request(rq->id);
                    cancel.push_back(rq->id);
                    continue;
                }
                rq->speculation_fixed = ranks_[0]->sampler.speculation_fixed(rq->id);
            }
            if (t_on) phase_mark(PH_BEGIN);
            for (auto& rk : ranks_) {
                const int s = rk->sampler.build_step(so.reqs, b->step);
                if (s < 0) { RAD_ERR("sampler build_step: %s", rad_strerror(s)); return s; }
                /* A request the sampler could not serve is cancelled; the step goes on. */
                for (uint64_t id : rk->sampler.take_failed()) cancel.push_back(id);
            }
            if (t_on) phase_mark(PH_BUILD);
        }
        return RAD_OK;
        };

        /* No clear here: `cancel` is empty when the step's staging begins (applied and cleared at
         * the join below), and stage_scored_rows may already have filled it — a scored request
         * whose pinned rows could not be allocated rides the same deferred path. */
        int bst = RAD_OK;

        /* RADIANCE_LOG_STEPS: one line per step with its phase and each sequence's slot, query
         * length and context. Off by default (one line per decode step). */
        static const bool log_steps = std::getenv("RADIANCE_LOG_STEPS") != nullptr;
        if (log_steps) {
            std::string s = fmt("step %d %s n_seq=%lld n_tok=%lld", b->step,
                                b->phase == RAD_PHASE_PREFILL ? "prefill" :
                                b->phase == RAD_PHASE_DECODE  ? "decode"  : "MIXED",
                                (long long)b->n_seq, (long long)b->n_tok);
            for (int i = 0; i < b->n_seq && i < 8; ++i)
                s += fmt("  [%d] slot=%d q=%d ctx=%d", i, plan.e[(size_t)i].slot,
                         plan.e[(size_t)i].n_tokens, plan.e[(size_t)i].ctx_len);
            RAD_INFO("%s", s.c_str());
        }

        /* Restore the recurrent half of a prefix hit before the step that reads it (the adopted
         * blocks carry the attention layers), copying from the snapshot's host slot. Enqueued on
         * each rank's stream before the release, so no synchronisation is needed.
         *
         * Under the scheduler's lock, because an HTTP thread's cancel mutates the sequence table.
         * Taken only when the step has a restore. */
        bool any_restore = false;
        for (const StepEntry& e : plan.e) if (e.ckpt_restore >= 0) { any_restore = true; break; }
        if (any_restore) {
            const int rs = sched_.locked([&]() -> int {
                for (const StepEntry& e : plan.e) {
                    if (e.ckpt_restore < 0) continue;
                    if (!state_slots_of(e.seq, &ckpt_slots_)) continue;
                    /* The window behind the hit, in the blocks admit_one seeded. */
                    if (ranks_[0]->kv.has_window_snapshot() &&
                        !ranks_[0]->kv.window_rows(e.seq, e.ctx_len, &ckpt_win_)) {
                        RAD_ERR("sequence %llu: no window rows at %d to restore into",
                                (unsigned long long)e.seq, (int)e.ctx_len);
                        return RAD_E_STATE;
                    }
                    auto pit = p2p_snap_pending_.find(e.ckpt_restore);
                    const bool use_p2p_snap =
                        pit != p2p_snap_pending_.end() && pit->second.parcel &&
                        pit->second.parcel->p2p_arena &&
                        pit->second.parcel->p2p_snap_slot.load(std::memory_order_acquire) >= 0;
                    const int32_t p2p_slot = use_p2p_snap
                        ? pit->second.parcel->p2p_snap_slot.load(std::memory_order_acquire)
                        : -1;
                    if (use_p2p_snap) import_hold_.push_back(pit->second.parcel);
                    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
                        auto& rk = ranks_[ri];
                        if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
                        if (use_p2p_snap) rad_dev_host_wrote();
                        const int s = use_p2p_snap
                            ? rk->kv.checkpoint_restore_from_raw(
                                  ckpt_slots_.data(), (int)ckpt_slots_.size(),
                                  pit->second.parcel->p2p_arena->snap_at((int)ri, p2p_slot),
                                  rk->ctx.stream(), &ckpt_win_)
                            : rk->kv.checkpoint_restore(ckpt_slots_.data(), (int)ckpt_slots_.size(),
                                                        e.ckpt_restore, rk->ctx.stream(), &ckpt_win_);
                        if (s < 0) {
                            RAD_ERR("could not restore sequence %llu from checkpoint slot %d on "
                                    "rank %d: %s", (unsigned long long)e.seq,
                                    (int)e.ckpt_restore, (int)ri, rad_strerror(s));
                            if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
                            return s;
                        }
                    }
                    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
                }
                return RAD_OK;
            });
            if (rs < 0) return fail_loop(rs);
        }

        /* Host time before the release, with the device idle; time between the two arrivals is
         * the ranks enqueueing. The split separates host-bound from device-bound steps. */
        if (t_on) phase_mark(PH_PRE);

        /* Acquire the per-card step gate before launching GPU work: exclusive for TP>=2 (so two
         * TP>=2 engines never enter cross-GPU spin-wait all-reduce kernels simultaneously), shared
         * for TP=1 (so concurrent single-card models run in parallel while still pausing cleanly
         * for TpCardPause around KFD page-table remaps and teardown). When uncontended, tp_lock
         * stays held across pipelined `ahead` steps with zero per-step lock overhead. */
        if (!tp_cards.empty() && !tp_lock) {
            tp_lock.emplace(tp_cards, true);
            step_watch.progress();
        }
        const bool tp_shared = tp_gate_contended(tp_cards);

        gpu_work_pending = true;
        if (!issued) {
            /* Reset the gate while every rank is parked, so none sees a stale ready flag. */
            {
                std::lock_guard<std::mutex> lk(build_mu_);
                build_ready_  = false;
                build_status_ = RAD_OK;
                fwd_done_     = 0;
            }
            if (const int ps = prepare_release(b); ps < 0) return fail_loop(ps);
            /* An embedding program has no sampler to issue behind its pass. */
            issue_what_.store(embedding_ ? kIssueModel : kIssueAll, std::memory_order_release);
            step_batch_.store(b, std::memory_order_release);
            barrier_->arrive_and_wait();      /* release the ranks */
            {
                /* Stage the sampler while the ranks enqueue and the device runs the pass. */
                bst = stage_sampler();
                {
                    std::lock_guard<std::mutex> lk(build_mu_);
                    build_ready_  = true;
                    build_status_ = bst;
                }
                build_cv_.notify_all();
            }
            barrier_->arrive_and_wait();      /* wait for them */
        } else {
            /* The forward pass was issued ahead and the previous step has now committed, so the
             * sampler is staged from the correct state and its chain queued behind the running
             * pass. */
            bst = stage_sampler();
            {
                std::lock_guard<std::mutex> lk(build_mu_);
                build_ready_  = true;
                build_status_ = bst;
                fwd_done_     = 0;
            }
            issue_what_.store(kIssueSampler, std::memory_order_release);
            step_batch_.store(b, std::memory_order_release);
            barrier_->arrive_and_wait();
            barrier_->arrive_and_wait();
        }
        if (t_on) phase_mark(PH_RANKS);

        /* Deferred out of the staging, where the rank threads were reading the scheduler. */
        for (uint64_t id : cancel) sched_.cancel(id);
        cancel.clear();

        /* A staging failure is known only after the ranks were released; the gate passed it to
         * them, so they skipped the sampler and reached the join. */
        if (bst < 0) return fail_loop(bst);

        int st = step_status_.load(std::memory_order_acquire);
        if (st < 0) {
            /* A device fault is not recoverable in-process (spec §17). */
            RAD_ERR("step %d failed: %s -- the engine cannot continue", b->step, rad_strerror(st));
            return fail_loop(st);
        }

        /* Snapshot after the step that produced the state (save_checkpoints). Where a block
         * drafter's window rides in the snapshot, its context pass must store the step's rows
         * first, so the card's driver saves right behind that pass instead. */
        if (!(block_drafting() && drafter_snap_)) {
            const int ss = save_checkpoints();
            if (ss < 0) return fail_loop(ss);
        }

        if (t_on) phase_mark(PH_SAVE);
        /* Queue the drafter's passes behind the step before waiting: the card computes acceptance
         * itself and every pass reads it there (sched/advance.h), so one wait covers the whole
         * step. */
        st = block_drafting() ? issue_block_drafter(b->step, so)
                              : issue_serial_drafter(b->step, so);
        if (st < 0) return fail_loop(st);
        /* Behind the step's last resolve and before its end event, so collect_step's wait covers it.
         * Non-final prefill chunks (so.n_rows == 0) do not wait or call stream_probe_take(), so
         * leave the sticky overflow latch untouched on the card until a synced step reads and
         * clears it, and remember any past-ring group observed on skipped chunks. */
        if (so.n_rows > 0) {
            st = stream_probe_issue(b);
            if (st < 0) return fail_loop(st);
        } else if (b && b->kv && !ranks_.empty()) {
            for (int i = 0; i < b->n_kv_groups; ++i) {
                const int32_t g = (int32_t)b->kv[i].group;
                if (b->kv[i].stream && g >= 0 && g < 32 &&
                    ranks_[0]->kv.stream_past_ring(g, b->step & 1))
                    stream_pending_past_ring_ |= (1u << g);
            }
        }
        st = tgate_pid_probe_issue(b, so);
        if (st < 0) return fail_loop(st);
        /* For a non-final prefill chunk (no sampled row, so collect_step will not wait on
         * step_end_), arm a local event on rank 0's stream so Scheduler::step_finished can credit
         * its tokens when the GPU finishes the chunk rather than at enqueue time. */
        RadEvent step_tps_ev = nullptr;
        if (!embedding_ && so.n_rows <= 0) {
            reclaim_tps_events();
            if (prefill_ev_free_n_ == 0) {
                sched_.poll_tps_pending();
                reclaim_tps_events();
            }
            if (prefill_ev_free_n_ > 0)
                step_tps_ev = prefill_ev_free_[--prefill_ev_free_n_];
        }
        st = mark_step_end(b, so);
        if (st < 0) return fail_loop(st);
        if (step_tps_ev) {
            st = rad_event_record(step_tps_ev, ranks_[0]->ctx.stream());
            if (st < 0) return fail_loop(st);
        }
        /* Then the next step's forward pass, before this step is read back. Its rows continue from
         * the card's acceptance and verify the new drafts; its sampler waits for this step's
         * commit. The card runs straight on while the host waits, commits and stages.
         * Skipped while another TP>=2 engine shares our cards so the GPUs drain before releasing
         * tp_lock. */
        if (!tp_shared) {
            st = issue_ahead(&ahead);
            if (st < 0) return fail_loop(st);
        }
        st = embedding_ ? collect_pooled(b, so) : collect_step(b, so);
        /* Release tp_lock only once every rank's GPU work for this step has actually drained.
         * Non-final prefill chunks (so.n_rows <= 0) skip waiting in collect_step(), and early-ID
         * draft steps (so.early) leave drafter collectives running until rad_event_sync(step_end_)
         * below, so keep tp_lock held across so.early or drain explicitly before releasing. */
        if (tp_lock && !ahead && !so.early &&
            (tp_cards.size() > 1 || tp_gate_contended(tp_cards))) {
            const int drc = drain_streams();
            if (drc < 0)
                fatal("step loop: refusing to release TP gate after a failed device drain (%s)",
                      rad_strerror(drc));
            tp_lock.reset();
            gpu_work_pending = false;
        }
        /* The CPU tail (core/runtime/cputail.h): merges that ran past their limit and the
         * switch-off, logged. Where the card recomputed the rows the output is correct; where it
         * cannot, nobody computed them. */
        bool rows_lost = false;
        for (auto& rk : ranks_) rows_lost = rk->ctx.ct_poll() || rows_lost;
        if (t_on) phase_mark(PH_COLLECT);
        if (st < 0) return fail_loop(st);
        if (rows_lost) {
            /* The step's tokens, or those of the step issued behind it, were computed without those
             * rows, and so was K and V: every running request fails before the commit below could
             * send or cache any of it. A run that scores or calibrates has no client to tell. */
            if (cfg_.kld() || cfg_.calib() || cfg_.diagnose_mode() || cfg_.autodiagnose_mode())
                return fail_loop(RAD_E_DEVICE);
            const int n = sched_.fail_running(
                RAD_E_DEVICE, "the CPU tail answered too late and the card cannot recompute this "
                              "model's experts, so the answer would be wrong; send the request again "
                              "(RADIANCE_CPU_TAIL_RESCUE_MS is the limit)");
            RAD_ERR("step %d: %d running request(s) failed and the prefix cache dropped: the CPU "
                    "tail lost rows; the engine keeps serving", b->step, n);
        }
        /* The step's sampler chain, verify op included, has returned: one line at the first
         * coupled verify that actually completed. */
        couple_verify_evidence(b->step);
        if (cfg_.kld()) {
            st = score_rows(b, so);
            if (st < 0) return fail_loop(st);
        }

        /* Buffer probe after the trunk step; drafters dump after their own passes. */
        dump_buffers(ranks_[0]->ctx, b->step);

        /* Optional CAST route trace (RADIANCE_CAST_TRACE=1): read back latched routes and scores. */
        if (cvec_.is_cast() && !cvec_views_.empty() && cvec_views_[0].cast_seq_route &&
            cvec_views_[0].cast_route_trace) {
            auto routed = cvec_take_cast_route_slots(&cvec_cast_, b->step);
            if (!routed.empty()) {
                const int64_t ms = cvec_views_[0].cast_max_slots;
                std::vector<int32_t> h_routes((size_t)ms, -99);
                std::vector<float> h_trace((size_t)(ms * 6), 0.0f);
                const RadStream st0 = ranks_[0]->ctx.stream();
                if (rad_memcpy_async(h_trace.data(), cvec_views_[0].cast_route_trace,
                                     ms * 6 * 4, st0) >= 0 &&
                    rad_memcpy_async(h_routes.data(), cvec_views_[0].cast_seq_route,
                                     ms * 4, st0) >= 0 &&
                    rad_stream_sync(st0) >= 0) {
                    for (int32_t sl : routed) {
                        const int32_t rt = (sl >= 0 && sl < ms) ? h_routes[(size_t)sl] : -99;
                        const char* rname = (rt >= 0 && (size_t)rt < cvec_.cast_route_names.size())
                                                ? cvec_.cast_route_names[(size_t)rt].c_str()
                                                : (rt == -1 ? "abstained" : "?");
                        if (sl >= 0 && sl < ms) {
                            const float* tr = &h_trace[(size_t)sl * 6];
                            RAD_INFO("cast: latched slot=%d route=%d (%s) step=%d "
                                     "top1=%.4f top2=%.4f margin=%.4f ood_dist=%.4f abstained=%d",
                                     (int)sl, (int)rt, rname, b->step, tr[1], tr[2], tr[3], tr[4],
                                     (int)tr[5]);
                        }
                    }
                }
            }
        }

        /* --profile-ops also prints during the run. Counters are cumulative, so each dump covers
         * the run so far. Every 32 steps by default (RADIANCE_PROFILE_EVERY): per-op timing
         * synchronises around every launch (over a thousand per step on a large model), so a
         * profiled step is several times slower. */
        static const int prof_every = [] {
            const char* v = std::getenv("RADIANCE_PROFILE_EVERY");
            const int n = (v && *v) ? (int)std::strtol(v, nullptr, 10) : 32;
            return n > 0 ? n : 32;
        }();
        if (cfg_.profile_ops && b->step > 0 && (b->step % prof_every) == 0)
            for (auto& rk : ranks_) rk->ctx.dump_profile();

        /* One line per step at -vv, the only log view of the loop itself. */
        RAD_TRACE("step %d: %lld tok / %lld seq, %lld logit row(s) -> tokens %s", b->step,
                  (long long)b->n_tok, (long long)b->n_seq, (long long)b->n_out,
                  so.token.empty() ? "(none)" : fmt("%d%s", so.token[0],
                                                    so.token.size() > 1 ? " ..." : "").c_str());
        /* And the input ids (first 32): wrong ids look like a wrong forward pass from the logits
         * alone. */
        if ((int)log_level() >= (int)Log::Trace && b->n_tok > 0 && b->token_ids) {
            std::string ids;
            const int64_t n = std::min<int64_t>(b->n_tok, 32);
            std::vector<int32_t> host((size_t)n);
            if (rad_memcpy_async(host.data(), b->token_ids, n * 4, ranks_[0]->ctx.stream()) >= 0 &&
                rad_stream_sync(ranks_[0]->ctx.stream()) >= 0) {
                for (int64_t i = 0; i < n; ++i) ids += fmt("%s%d", i ? " " : "", host[(size_t)i]);
                RAD_TRACE("step %d in: [%s%s]", b->step, ids.c_str(),
                          b->n_tok > n ? " ..." : "");
            }
        }

        Scheduler::StepResult res{};
        res.n_seq      = (int)plan.e.size();
        res.n_accepted = so.accepted.data();
        res.token      = so.token.data();
        res.eos        = so.eos.data();
        if (!so.lp.empty()) {
            res.lp        = so.lp.data();
            res.first_row = so.first_row.data();
        }
        res.path = so.path.empty() ? nullptr : so.path.data();
        /* Snapshot the fields tgate_pid_probe_take reads from plan.e[].req before commit():
         * commit may finish/cancel and release Requests, and the probe runs after it. */
        tgate_pid_rows_.clear();
        tgate_pid_rows_.reserve(plan.e.size());
        for (const StepEntry& e : plan.e) {
            TgatePidRow row{};
            row.slot = e.card >= 0 ? e.card : (e.slot >= 0 ? e.slot : -1);
            row.id = e.req ? e.req->id : 0;
            row.use_control_vector = e.req && e.req->sp.use_control_vector;
            row.is_prefill = e.is_prefill;
            tgate_pid_rows_.push_back(row);
        }
        st = sched_.commit(res);
        if (t_on) phase_mark(PH_COMMIT);
        if (st < 0) { RAD_ERR("commit: %s", rad_strerror(st)); return fail_loop(st); }
        /* With the ids read ahead of the drafter's passes, the commit streamed the tokens while
         * the card ran them. Wait for the passes now, before reading stream_ctl_p_ (copied behind
         * tok_end_ by stream_probe_issue), before the slots below are read, and before anything
         * reuses what the commit released. */
        bool draft_rows_lost = false;
        if (so.early) {
            st = rad_event_sync(step_end_);
            if (st < 0) { RAD_ERR("step %d: waiting for its draft passes: %s", b->step,
                                  rad_strerror(st)); return fail_loop(st); }
            so.early = false;
            for (auto& rk : ranks_) draft_rows_lost = rk->ctx.ct_poll() || draft_rows_lost;
            if (tp_lock && !ahead &&
                (tp_cards.size() > 1 || tp_gate_contended(tp_cards))) {
                const int drc = drain_streams();
                if (drc < 0)
                    fatal("step loop: refusing to release TP gate after a failed device drain (%s)",
                          rad_strerror(drc));
                tp_lock.reset();
                gpu_work_pending = false;
            }
            if (draft_rows_lost) {
                if (cfg_.kld() || cfg_.calib() || cfg_.diagnose_mode() || cfg_.autodiagnose_mode())
                    return fail_loop(RAD_E_DEVICE);
                const int n = sched_.fail_running(
                    RAD_E_DEVICE, "the CPU tail answered too late during draft passes and the card "
                                  "cannot recompute this model's experts; send the request again "
                                  "(RADIANCE_CPU_TAIL_RESCUE_MS is the limit)");
                RAD_ERR("step %d: %d running request(s) failed and the prefix cache dropped: the "
                        "CPU tail lost rows in draft passes; the engine keeps serving", b->step, n);
            }
        }
        /* Advance LoRA slot cooling epoch only once this step actually synced on the GPU. */
        if (embedding_ || so.n_rows > 0) {
            lora_epoch_.fetch_add(1, std::memory_order_acq_rel);
            if (!ahead) gpu_work_pending = false;
        }
        /* The step has drained, so its counters are readable. A chunk that produced no row did not
         * wait, so its copy is read on a later step; a finished prompt or request always produced
         * a row. */
        if (so.n_rows > 0) {
            st = stream_probe_take(b, res.n_prefill_done > 0, res.n_finished > 0);
            if (st < 0) return fail_loop(st);
        }
        tgate_pid_probe_take(plan, so);
        /* Every scatter out of a parcel an admission took in ran ahead of this step, so once a
         * step has actually waited on the device (so.n_rows > 0 or embedding_) those host slots
         * are no longer read. A chunk that produced no row did not wait; keep holding until a
         * later step drains or the idle loop drains the transfer streams. */
        if (so.n_rows > 0 || embedding_) import_hold_.clear();

        /* The drafter for the next step already ran on the card; what remains is to check its
         * acceptance against the host's and publish its proposals. Each driver returns
         * immediately for a kind that is not its own. Skip publishing if draft CPU-tail lost rows. */
        if (!draft_rows_lost) {
            st = block_drafting() ? finish_block_drafter(so) : finish_serial_drafter(so);
            if (st < 0) return fail_loop(st);
        }
        /* --draft-depth-load: the step's time and tokens, for the rule's rate and prices. */
        if (depth_load_on_) depth_step_note(b, so);
        /* The step ends here, after its draft rounds, so step timing includes them
         * (Scheduler::step_finished). Non-final prefill chunks that did not sync with the device
         * pass their completion event so prefill_tps credits them on real GPU completion. */
        const bool step_synced = embedding_ || so.n_rows > 0 || !gpu_work_pending;
        if (step_synced) {
            if (step_tps_ev) prefill_ev_free_[prefill_ev_free_n_++] = step_tps_ev;
            sched_.step_finished();
        } else {
            sched_.step_finished(step_tps_ev, /*synced=*/false);
        }
        reclaim_tps_events();
        tier_tick();
        loan_tick(/*idle=*/false);
        if (xflex_cap_ > 0 && broker_ && !ahead) {
            if (tp_lock) {
                if (gpu_work_pending) {
                    const int drc = drain_streams();
                    if (drc < 0)
                        fatal("step loop: refusing to release card gate after a failed device drain (%s)",
                              rad_strerror(drc));
                    gpu_work_pending = false;
                    sched_.flush_tps_pending();
                    reclaim_tps_events();
                }
                tp_lock.reset();
            }
            xflex_tick(/*busy=*/true, tp_cards);
        }
        const uint64_t now = rad_mono_ns();
        arena_tick(now);
        expire_tick(now);
        drain_completed();
        sched_.publish(/*idle=*/false);

        /* One line every 128 steps; the phases sum to the step. `ranks` is the enqueue; device time
         * shows up in `collect`, the step's only host synchronisation. */
        if (t_on) {
            phase_mark(PH_DRAFT);
            if (++phase_n_ == 128) {
                double tot = 0;
                for (int i = 0; i < PH_N; ++i) tot += phase_us_[i];
                RAD_DEBUG("step %s: %.2f ms = plan %.2f begin %.2f build %.2f pre %.2f "
                          "ranks %.2f save %.2f collect %.2f commit %.2f draft %.2f (mean/128)",
                          b->phase == RAD_PHASE_DECODE ? "decode" : "other", tot / 128000.0,
                          phase_us_[PH_PLAN] / 128000.0,  phase_us_[PH_BEGIN] / 128000.0,
                          phase_us_[PH_BUILD] / 128000.0, phase_us_[PH_PRE] / 128000.0,
                          phase_us_[PH_RANKS] / 128000.0, phase_us_[PH_SAVE] / 128000.0,
                          phase_us_[PH_COLLECT] / 128000.0, phase_us_[PH_COMMIT] / 128000.0,
                          phase_us_[PH_DRAFT] / 128000.0);
                for (int i = 0; i < PH_N; ++i) phase_us_[i] = 0;
                phase_n_ = 0;
            }
        }
    }
    return RAD_OK;
}

/* Issue the copy of the sampled ids into pinned memory behind the sampler, without waiting.
 * Issued by a drafter before its passes (a head sampling through the sampler's buffer overwrites
 * the ids), otherwise just before the wait.
 *
 * With `fence` (a drafter queueing its passes behind the step) the copy records tok_end_, so
 * collect_step waits for the ids alone (StepOut::early). Not at -vv, whose logits row is a
 * pageable copy read in collect_step. */
int Engine::collect_issue(StepOut& so, bool fence) {
    so.rb = nullptr;
    so.lg.clear();
    so.early = false;
    if (so.n_rows <= 0) return RAD_OK;
    Rank& r0 = *ranks_[0];
    void* src = r0.ctx.buf_ptr(r0.tok_buf);
    if (!src) {
        RAD_ERR("the sampler's token buffer has no address -- it was declared but never planned");
        return RAD_E_STATE;
    }
    so.rb = readback_.reserve(so.n_rows);
    if (!so.rb) return RAD_E_NOMEM;
    RAD_TRY(rad_memcpy_async(so.rb, src, (int64_t)so.n_rows * 4, r0.ctx.stream()));

    /* The first logits row at -vv, the only direct view of the forward pass's output (rad-kbench
     * checks single ops, not whole layers). Clamp to rank 0's local vocab shard so TP>=2 never
     * reads past logits_buf. */
    int64_t nv = r0.sampler.config().n_vocab_local;
    if (r0.program.logits_buf < r0.program.buffers.size()) {
        const RadBufDecl& ld = r0.program.buffers[r0.program.logits_buf].decl;
        if (ld.rank >= 2 && ld.shape[1] > 0 && (nv <= 0 || nv > ld.shape[1]))
            nv = ld.shape[1];
    }
    if (nv <= 0) nv = meta_.n_vocab;
    if ((int)log_level() >= (int)Log::Trace && nv > 0) {
        void* lp = r0.ctx.buf_ptr(r0.program.logits_buf);
        if (lp) {
            so.lg.resize((size_t)nv);
            RAD_TRY(rad_memcpy_async(so.lg.data(), lp, nv * 4, r0.ctx.stream()));
        }
        return RAD_OK;
    }
    if (fence && early_ids_) {
        RAD_TRY(rad_event_record(tok_end_, r0.ctx.stream()));
        so.early = true;
    }
    return RAD_OK;
}

/* ================================================================== KV streaming's counters
 *
 * Each streamed group's device control block holds the resolve's cumulative counters, the largest
 * union, misses and claims of one launch, and the overflow latch (libref/ref_kvstream.cpp, "The
 * control block"). They show at run time whether the ring's depth holds; a launch that overflowed
 * is failed, not served (docs/KV-STREAMING.md §3.4).
 *
 * The step path never waits on the card: the 64-byte copy per group is enqueued on rank 0's compute
 * stream behind the step's last resolve and before its end event, and the commit that already
 * waits for that event reads it. One rank's counters stand for all, since every rank resolves the
 * same block ids through identically built maps. The counters are cumulative, so the metrics are
 * charged the deltas. */
int Engine::stream_probe_issue(const RadBatch* b) {
    if (!b || b->n_kv_groups <= 0 || ranks_.empty()) return RAD_OK;
    const size_t n = (size_t)b->n_kv_groups;
    if (stream_ctl_n_ < n) {
        if (stream_ctl_p_) rad_dev_free(stream_ctl_p_, RAD_MEM_HOST_PINNED);
        stream_ctl_p_ = static_cast<int32_t*>(
            rad_dev_alloc((int64_t)n * 16 * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED));
        stream_ctl_n_ = stream_ctl_p_ ? n : 0;
        if (!stream_ctl_p_) {
            RAD_ERR("kv streaming: no pinned host memory for the resolve's counters");
            return RAD_E_NOMEM;
        }
        /* Zeroed, so a group whose first copy has not landed reads as no calls yet. */
        std::memset(stream_ctl_p_, 0, n * 16 * sizeof(int32_t));
    }
    RadStream st = ranks_[0]->ctx.stream();
    for (size_t i = 0; i < n; ++i) {
        const RadKVStream* sv = b->kv[i].stream;
        if (!sv || !sv->ctl) continue;
        if (rad_memcpy_async(stream_ctl_p_ + i * 16, sv->ctl, 16 * 4, st) < 0) {
            RAD_ERR("kv streaming: the resolve's counters could not be copied to the host: %s",
                    rad_dev_last_error());
            return RAD_E_STATE;
        }
        /* The copy above already captured this step's overflow latch. Clear it right behind the
         * copy, before issue_ahead() can enqueue the next resolve on the same stream; clearing it
         * later in stream_probe_take() would erase an ahead step's overflow before its copy. */
        if (rad_memset_async(sv->ctl + 3, 0, 4, st) < 0) {
            RAD_ERR("kv streaming: could not clear the overflow latch: %s", rad_dev_last_error());
            return RAD_E_STATE;
        }
    }
    return RAD_OK;
}

/* Read what stream_probe_issue() enqueued, charge the metrics and, at a prompt's or request's
 * end, log the group's line. A newly latched overflow fails every request prefilling in the step
 * just committed and clears the latch on the card, so the next request is measured on its own;
 * the map stays consistent, because the resolve reverts a claim it could not place. */
int Engine::stream_probe_take(const RadBatch* b, bool prefill_done, bool request_end) {
    if (!b || !stream_ctl_p_ || b->n_kv_groups <= 0) return RAD_OK;
    const size_t n = (size_t)b->n_kv_groups;
    if (stream_prev_.size() < n) stream_prev_.assign(n, StreamRead{});
    bool       overflowed = false;
    std::string overflow_why;
    for (size_t i = 0; i < n; ++i) {
        const RadKVStream* sv = b->kv[i].stream;
        if (!sv) continue;
        const int32_t* c = stream_ctl_p_ + i * 16;
        /* The counters are three u64s from ctl[4], hence the 8-byte alignment. */
        const uint64_t* ctr = (const uint64_t*)(c + 4);
        StreamRead r;
        r.group       = (int32_t)b->kv[i].group;
        r.misses      = (int64_t)ctr[0];
        r.lookups     = (int64_t)ctr[1];
        r.resolves    = (int64_t)ctr[2];
        r.overflow    = c[3] != 0;
        r.max_union   = c[10];
        r.max_misses  = c[11];
        r.max_claims  = c[12];
        r.slots       = sv->slots;
        r.block_bytes = sv->block_bytes;
        const StreamRead& p = stream_prev_[i];
        const int64_t dm = r.misses - p.misses;
        ranks_[0]->kv.note_stream_traffic(dm, dm * r.block_bytes);
        const bool pending_pr =
            r.group >= 0 && r.group < 32 && ((stream_pending_past_ring_ >> r.group) & 1u) != 0;
        if (r.group >= 0 && r.group < 32) stream_pending_past_ring_ &= ~(1u << r.group);
        if (dm > 0 && (ranks_[0]->kv.stream_past_ring(r.group, b->step & 1) || pending_pr))
            ranks_[0]->kv.break_stream_identity(r.group);
        if (request_end || prefill_done) stream_report(request_end ? "request end" : "prefill complete", r, p);
        if (r.overflow && !p.overflow && !overflowed) {
            overflowed = true;
            const KVGroupPlan* gp = ranks_[0]->kv.plan(r.group);
            const int64_t bs = gp && gp->block_size > 0 ? gp->block_size : 1;
            /* The largest union since bring-up, which for the failing request is the launch that
             * overflowed. */
            overflow_why = fmt(
                "kv streaming overflow: group '%s' ring holds %lld blocks (%lld tokens) and one "
                "resolve launch selected %lld distinct blocks, %lld of them not resident, so the "
                "request is failed; raise --kv-resident above %lld tokens",
                gp ? gp->name.c_str() : "?", (long long)r.slots, (long long)(r.slots * bs),
                (long long)r.max_union, (long long)r.max_misses,
                (long long)(r.max_union * bs));
            RAD_ERR("%s", overflow_why.c_str());
        }
        stream_prev_[i] = r;
    }
    if (overflowed) {
        (void)sched_.fail_prefilling(overflow_why.c_str());
        for (size_t i = 0; i < n; ++i) {
            const RadKVStream* sv = b->kv[i].stream;
            if (sv && sv->ctl) {
                /* The card latch was already cleared in stream_probe_issue() behind this step's
                 * copy; clear the host edge detector with it so a later overflow is reported. */
                stream_prev_[i].overflow = false;
            }
        }
    }
    return RAD_OK;
}

/* One line per group: the cumulative counters, the misses since the previous report and the three
 * largest-launch figures a ring and a claim list are sized from. A launch claims at most
 * `max_seqs * sel_pitch` blocks; a larger `largest launch claims` means that derivation is wrong. */
void Engine::stream_report(const char* when, const StreamRead& r, const StreamRead& prev) {
    const KVGroupPlan* gp = ranks_.empty() ? nullptr : ranks_[0]->kv.plan(r.group);
    RAD_INFO("kv streaming: group '%s' %s: %lld resolves, %lld lookups, %lld misses (+%lld this "
             "interval); ring %lld blocks, largest launch union %lld distinct blocks, largest "
             "launch misses %lld, largest launch claims %lld, overflow %s",
             gp ? gp->name.c_str() : "?", when, (long long)r.resolves, (long long)r.lookups,
             (long long)r.misses, (long long)(r.misses - prev.misses), (long long)r.slots,
             (long long)r.max_union, (long long)r.max_misses, (long long)r.max_claims,
             r.overflow ? "LATCHED" : "no");
}

void Engine::reclaim_tps_events() {
    const int room = Scheduler::kTpsPendingCap - prefill_ev_free_n_;
    if (room <= 0) return;
    const int n = sched_.take_retired_tps_events(prefill_ev_free_ + prefill_ev_free_n_, room);
    prefill_ev_free_n_ += n;
}

int Engine::mark_step_end(const RadBatch* b, StepOut& so) {
    if (embedding_) RAD_TRY(collect_pooled_issue(b, so));
    else if (so.n_rows > 0 && !so.rb) RAD_TRY(collect_issue(so));
    return rad_event_record(step_end_, ranks_[0]->ctx.stream());
}

/* Issue the copy of an embedding step's pooled rows (the first n_seq) into pinned memory on rank
 * 0's stream; every rank holds the same vectors. collect_pooled waits. */
int Engine::collect_pooled_issue(const RadBatch* b, StepOut& /*so*/) {
    if (b->n_seq <= 0) return RAD_OK;
    Rank& r0 = *ranks_[0];
    const void* src = r0.ctx.buf_ptr(r0.program.pooled_buf);
    if (!src) {
        RAD_ERR("the pooled output was declared but never planned");
        return RAD_E_STATE;
    }
    return rad_memcpy_async(pooled_host_, src,
                            (int64_t)b->n_seq * pooled_dim_ * (int64_t)sizeof(float),
                            r0.ctx.stream());
}

/* Hand each sequence's vector to its sink, and set eos for every sequence so the commit finishes
 * it: an embedding request is one step long. The token is never emitted (Request::embed). */
int Engine::collect_pooled(const RadBatch* b, StepOut& so) {
    const StepPlan& plan = sched_.plan();
    so.token.assign(plan.e.size(), 0);
    so.accepted.assign(plan.e.size(), 0);
    so.eos.assign(plan.e.size(), 1);
    if (plan.e.empty()) return RAD_OK;
    RAD_TRY(rad_event_sync(step_end_));
    if ((int64_t)plan.e.size() != (int64_t)b->n_seq) {
        RAD_ERR("an embedding step planned %zu sequences and its batch carries %lld",
                plan.e.size(), (long long)b->n_seq);
        return RAD_E_STATE;
    }
    for (size_t i = 0; i < plan.e.size(); ++i) {
        const StepEntry& e = plan.e[i];
        if (!e.req) continue;
        if (!e.produces_token) {
            RAD_ERR("an embedding step carried part of request %llu's input; an encoder must see "
                    "the whole of it in one step", (unsigned long long)e.req->id);
            return RAD_E_STATE;
        }
        const float* row = pooled_host_ + (int64_t)i * pooled_dim_;
        server::sink_embedding(e.req->sink, row, pooled_dim_);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ the checkpoint stage */
/* After the KV carve, the snapshot store and Scheduler::init. Every rank carved a stage or none
 * did (KVManager::plan_groups decides on the same config and plans). */
int Engine::ckpt_stage_open() {
    if (cfg_.reply_snapshot && !ranks_.empty()) reply_snapshot_open();
    bool staged = !ranks_.empty() && ck_store_.enabled();
    for (auto& rk : ranks_) staged = staged && rk->kv.ckpt_stage() != nullptr;
    if (!staged) return RAD_OK;
    ck_stage_off_.assign(ranks_.size(), {});
    ck_stage_lb_.assign(ranks_.size(), {});
    for (size_t ri = 0; ri < ranks_.size(); ++ri)
        ranks_[ri]->kv.ckpt_stage_layout(&ck_stage_off_[ri], &ck_stage_lb_[ri]);
    ckpt_inside_ = ckpt_snap_ok_;
    sched_.set_ckpt_inside(ckpt_inside_);
    RAD_INFO("checkpoint stage: %s a rank on the card; %s",
             humanb(ranks_[0]->kv.ckpt_stage_bytes()).c_str(),
             ckpt_inside_ ? "a prompt's tail snapshot is taken inside its last chunk"
                          : "every snapshot at a chunk's end");
    return RAD_OK;
}

int Engine::ckpt_stage_arm(const RadBatch* b) {
    if (ck_stage_off_.empty() || ck_stage_off_.size() != ranks_.size() || ck_stage_off_[0].empty())
        return RAD_OK;
    const StepEntry* in = nullptr;
    if (b && b->ckpt_cut > 0)
        for (const StepEntry& e : sched_.plan().e)
            if (e.ckpt_slot >= 0 && e.ckpt_tok >= 0 && e.ckpt_tok + 1 < e.n_tokens) in = &e;
    if (!in) {
        for (size_t ri = 0; ri < ranks_.size(); ++ri)
            ranks_[ri]->ctx.set_ckpt_snap(nullptr, ckpt_slots_, ck_stage_off_[ri], ck_stage_lb_[ri]);
        return RAD_OK;
    }
    if (in->ckpt_tok + 1 != b->ckpt_cut || !state_slots_of(in->seq, &ckpt_slots_)) {
        RAD_ERR("step %d: sequence %llu's checkpoint inside the step (row %d) is not the batch's "
                "(%d), or its state slots are gone", b->step, (unsigned long long)in->seq,
                (int)in->ckpt_tok, (int)b->ckpt_cut);
        return RAD_E_STATE;
    }
    /* The step writes the stage; the last snapshot left it on the same stream (save_checkpoints). */
    for (size_t ri = 0; ri < ranks_.size(); ++ri)
        ranks_[ri]->ctx.set_ckpt_snap(ranks_[ri]->kv.ckpt_stage(), ckpt_slots_,
                                      ck_stage_off_[ri], ck_stage_lb_[ri]);
    return RAD_OK;
}

/* --reply-snapshot, or why it does nothing here. */
void Engine::reply_snapshot_open() {
    const KVManager& kv = ranks_[0]->kv;
    const RadDrafterDecl& d = ranks_[0]->program.drafter;
    bool linear = false;
    for (const KVGroupPlan& p : kv.plans()) linear = linear || p.stateful();
    const char* why = nullptr;
    if (!cfg_.prefix_cache)
        why = "the prefix cache is off";
    else if (cfg_.prefix_exact)
        why = "it needs --prefix-resume nearest (exact resumes only on the prompt's grid)";
    else if (linear)
        why = "the model keeps recurrent or convolution state, which has moved past the reply's last "
              "block boundary when the reply ends";
    else if (!kv.has_window_snapshot())
        why = "the model has no sliding window: the prefix cache already resumes inside a reply";
    else if (!ck_store_.enabled())
        why = "there are no snapshot slots (--checkpoint-slots, --checkpoint-interval)";
    else if (cfg_.n_spec > 0 && d.kind != RAD_DRAFT_NONE && d.depth > 0 && !drafter_snap_)
        why = "the drafter's own cache is not in the snapshot (a block drafter's window is)";
    else if (ranks_.size() > 1)
        why = "it runs on one GPU";
    if (why) {
        RAD_WARN("--reply-snapshot on does nothing here: %s", why);
        return;
    }
    sched_.set_reply_snapshot(true);
    RAD_INFO("reply snapshot: on -- the sliding window is also kept where a reply ends, at its last "
             "%lld-token boundary, one %s copy a reply", (long long)geo_.quantum,
             humanb(kv.checkpoint_bytes()).c_str());
}

/* The window behind the end of each reply that is due one (Scheduler::close_request keeps its pages
 * until the copy is issued). Everything that wrote those pages is ahead of the copy on the rank's
 * stream -- the steps, and the drafter's context pass of the last one -- and whatever takes the
 * pages next comes behind it on the same stream, so nothing waits here. A step issued ahead for a
 * finished request writes past the reply's end only. */
int Engine::save_replies(bool* issued) {
    if (!sched_.replies_due()) return RAD_OK;
    return sched_.locked([&]() -> int {
        KVManager& kv = ranks_[0]->kv;
        for (const Scheduler::ReplyDue& d : sched_.take_replies_locked()) {
            int32_t slot = -1;
            if (!state_slots_of(d.id, &ckpt_slots_) || !kv.window_rows(d.id, d.pos, &ckpt_win_)) {
                RAD_WARN("reply snapshot: sequence %llu's at %lld is skipped, the window behind it "
                         "is not held", (unsigned long long)d.id, (long long)d.pos);
            } else if ((slot = sched_.reserve_reply_locked(d)) >= 0) {
                int rc = fence_p2p_snap_locked(slot);
                if (rc >= 0)
                    rc = kv.checkpoint_save(ckpt_slots_.data(), (int)ckpt_slots_.size(), slot,
                                            ranks_[0]->ctx.stream(), &ckpt_win_);
                if (rc < 0) {
                    RAD_ERR("could not snapshot sequence %llu at the end of its reply (%lld) into "
                            "checkpoint slot %d: %s", (unsigned long long)d.id, (long long)d.pos,
                            (int)slot, rad_strerror(rc));
                    return rc;
                }
                *issued = true;
            }
            sched_.finish_reply_locked(d, slot);
        }
        return RAD_OK;
    });
}

/* Snapshot after the step that produced the state. Linear state is what the chunk's last token
 * leaves, so the chunker ended the chunk at the checkpoint and copy 0 holds exactly that state; a
 * window snapshot is the window's rows behind the checkpoint, which may lie inside the chunk
 * (plan_chunk) and are still held when it ends. The copy to the host slot is issued before
 * collect_step's readback and before any step issued ahead, which orders the next write of the
 * state after it. Under the scheduler's lock, as the restore. A block drafter's window in the
 * snapshot (drafter_snap_) is saved behind the drafter's context pass (issue_block_drafter),
 * which writes only the drafter's groups. */
int Engine::save_checkpoints() {
    const StepPlan& plan = sched_.plan();
    bool any_save = false;
    for (const StepEntry& e : plan.e)
        if (e.ckpt_slot >= 0 && e.ckpt_tok >= 0) { any_save = true; break; }
    if (any_save) {
        const int ss = sched_.locked([&]() -> int {
            for (const StepEntry& e : plan.e) {
                if (e.ckpt_slot < 0 || e.ckpt_tok < 0) continue;
                if (ckpt_save_skip_) continue;     /* marked by the caller; nothing copied */
                /* A request cancelled while the step was in flight (including a disk checkpoint
                 * restore failure that skipped restoring its recurrent state) still holds its live
                 * state slots until commit() runs; do not overwrite the checkpoint slot with
                 * unrestored or cancelled state. */
                if (!e.req || e.req->state != ReqState::Running) {
                    sched_.skip_ckpt_commit_locked(e.seq, (int64_t)e.ctx_len + e.ckpt_tok + 1);
                    continue;
                }
                if (!state_slots_of(e.seq, &ckpt_slots_)) continue;
                /* The window behind the checkpoint position. This step's chunk reaches it, and
                 * a window slides only from a step's first query, so a miss in a trunk group is a
                 * broken invariant, and committing the slot would leave it holding another
                 * sequence's pages. */
                bool bad_drafter = false;
                if (ranks_[0]->kv.has_window_snapshot() &&
                    !ranks_[0]->kv.window_rows(e.seq, e.ctx_len + e.ckpt_tok + 1,
                                               &ckpt_win_, &bad_drafter)) {
                    /* Only the drafter's window missing: the drafter is an optimisation, so skip
                     * this checkpoint (not committed, counted) instead of failing the engine. */
                    if (bad_drafter) {
                        const int n_bad = ++ckpt_win_missing_;
                        if (n_bad <= 4 || n_bad % 64 == 0)
                            RAD_WARN("sequence %llu: the drafter's window behind checkpoint %d is "
                                     "not held; checkpoint not committed (occurrence %d; first 4, "
                                     "then every 64th)", (unsigned long long)e.seq,
                                     (int)(e.ctx_len + e.ckpt_tok + 1), n_bad);
                        sched_.skip_ckpt_commit_locked(e.seq, (int64_t)e.ctx_len + e.ckpt_tok + 1);
                        continue;
                    }
                    RAD_ERR("sequence %llu: the window behind checkpoint %d is not held",
                            (unsigned long long)e.seq, (int)(e.ctx_len + e.ckpt_tok + 1));
                    return RAD_E_STATE;
                }
                /* A checkpoint inside the step is in the stage already (rad_ckpt_snap) and goes
                 * to the host slot from there in one copy; one at the chunk's end is copied from
                 * the live slots. Fence any async P2P snapshot persistence still writing this slot. */
                if (const int fs = fence_p2p_snap_locked(e.ckpt_slot); fs < 0) {
                    RAD_ERR("sequence %llu: could not fence pending P2P snapshot on slot %d: %s",
                            (unsigned long long)e.seq, (int)e.ckpt_slot, rad_strerror(fs));
                    return fs;
                }
                const bool inside = e.ckpt_tok + 1 < e.n_tokens && !ck_stage_off_.empty();
                for (size_t ri = 0; ri < ranks_.size(); ++ri) {
                    auto& rk = ranks_[ri];
                    if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
                    int s = RAD_OK;
                    if (!inside) {
                        s = rk->kv.checkpoint_save(ckpt_slots_.data(), (int)ckpt_slots_.size(),
                                                   e.ckpt_slot, rk->ctx.stream(), &ckpt_win_);
                    } else {
                        /* The layers the step did not snapshot (rad_ckpt_snap) are the ones it did
                         * not change: a drafter head's state, which moves only in the drafter's
                         * passes behind this copy. */
                        s = rk->kv.checkpoint_stage_rest(
                            ckpt_slots_.data(), (int)ckpt_slots_.size(), rk->ctx.stream(),
                            [&](size_t g, int64_t li) { return rk->ctx.ckpt_snapped(g, li); });
                        if (s >= 0)
                            s = rk->kv.checkpoint_stage_out(e.ckpt_slot, rk->ctx.stream());
                    }
                    if (s < 0) {
                        RAD_ERR("rank %d could not snapshot sequence %llu into checkpoint slot "
                                "%d: %s", rk->index, (unsigned long long)e.seq,
                                (int)e.ckpt_slot, rad_strerror(s));
                        if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
                        return s;
                    }
                }
                if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
                /* RADIANCE_DEBUG_CKPT_HASH=1: wait for the snapshot and log a digest of each
                 * rank's shard, to compare two builds' snapshots byte for byte, and the range of
                 * each group the slot stores at f32 (the largest magnitude, and how many nonzero
                 * elements lie below f16's least normal or above its largest finite value), which
                 * says what --checkpoint-dtype f16 would do to it. A debugging aid: it drains the
                 * streams. */
                static const bool hash_on = [] {
                    const char* h = std::getenv("RADIANCE_DEBUG_CKPT_HASH");
                    return h && h[0] == '1';
                }();
                if (hash_on) {
                    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
                        auto& rk = ranks_[ri];
                        if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
                        (void)rad_stream_sync(rk->ctx.stream());
                        const unsigned char* p =
                            (const unsigned char*)rk->kv.checkpoint_ptr(e.ckpt_slot);
                        const int64_t nb = rk->kv.checkpoint_bytes();
                        const uint64_t h = p ? fnv1a64(p, (size_t)nb) : kFnv1a64Basis;
                        RAD_INFO("ckpt-hash seq=%llu pos=%lld rank=%zu inside=%d bytes=%lld %016llx",
                                 (unsigned long long)e.seq,
                                 (long long)(e.ctx_len + e.ckpt_tok + 1), ri,
                                 (int)(e.ckpt_tok + 1 < e.n_tokens), (long long)nb,
                                 (unsigned long long)h);
                        int64_t off = 0;
                        for (const KVGroupPlan& gp : rk->kv.plans()) {
                            if (!gp.stateful()) continue;
                            const int64_t gb = gp.ck_layer_bytes_per_state() * gp.n_layers;
                            if (p && gp.ck_dtype == RAD_F32 && off + gb <= nb) {
                                const float* x = (const float*)(p + off);
                                float mx = 0.0f;
                                int64_t tiny = 0, over = 0, nz = 0;
                                for (int64_t j = 0; j < gb / 4; ++j) {
                                    const float a = std::fabs(x[j]);
                                    if (a > mx) mx = a;
                                    if (a != 0.0f) ++nz;
                                    if (a != 0.0f && a < 6.103515625e-05f) ++tiny;
                                    if (a > 65504.0f) ++over;
                                }
                                RAD_INFO("ckpt-range seq=%llu rank=%zu group=%s elements=%lld "
                                         "nonzero=%lld max_abs=%g below_f16_normal=%lld "
                                         "above_f16_max=%lld", (unsigned long long)e.seq, ri,
                                         gp.name.c_str(), (long long)(gb / 4), (long long)nz,
                                         (double)mx, (long long)tiny, (long long)over);
                            }
                            off += gb;
                        }
                    }
                    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
                }
            }
            return RAD_OK;
        });
        if (ss < 0) return ss;
    }
    return RAD_OK;
}

/* Scored rows (Request::token_scores): the logits row at a scored prompt's last position, copied
 * to the host before the sampler can rewrite it in place. stage_scored_rows picks the rows while
 * every rank is parked; issue_scored_rows copies one row per rank stream ahead of its sampler;
 * collect_scored_rows reads each request's ids after the step's wait, before the commit. A whole
 * row is copied (512 KB at a 128K vocabulary), which is cheaper than one copy per id.
 *
 * The pinned host buffer is grow-only and its growth is the one part of staging that can fail
 * on resources rather than on a broken program: then the scored requests are the ones cancelled
 * (into `cancel`, applied the way the sampler's cancellations are), not the engine — a request
 * whose scores the box cannot hold is that request's failure, and every other row on this step
 * and every other connection on the server keeps running. */
int Engine::stage_scored_rows(const StepPlan& plan, const StepOut& so,
                              std::vector<uint64_t>& cancel) {
    score_rows_.clear();
    score_only_ = false;
    score_ids_.clear();
    if (embedding_) return RAD_OK;
    std::vector<uint64_t> scored;
    for (size_t i = 0; i < plan.e.size(); ++i) {
        const Request* r = plan.e[i].req;
        if (so.first_row[i] < 0 || !r || !r->token_scores || !r->output.empty()) continue;
        score_rows_.push_back({ so.first_row[i], r->token_scores.get() });
        scored.push_back(r->id);
    }
    if (score_rows_.empty()) return RAD_OK;
    const int64_t n = (int64_t)score_rows_.size();

    /* A scored step reads back the hidden rows and the candidates' table rows instead of whole
     * logits rows (BatchBuilder set the flag on the same facts). */
    const RadBatch* b0 = sched_.batch_for(0);
    score_only_ = b0 && b0->score_only;
    if (score_only_) {
        const Program& p = ranks_[0]->program;
        score_embd_ = p.buffers[p.score_hidden].decl.shape[1];
        for (const auto& sr : score_rows_)
            for (int32_t t : sr.second->tokens) score_ids_.push_back(t);
        std::sort(score_ids_.begin(), score_ids_.end());
        score_ids_.erase(std::unique(score_ids_.begin(), score_ids_.end()), score_ids_.end());
    }
    bool host_failed = false;
    /* The step-wide sibling of the scheduler's kMaxScoredCandidates. That cap bounds one
     * request's candidate list; this one bounds the step's union of them, which otherwise grows
     * toward the whole vocabulary. The readback below is pinned host memory sized by the union and
     * never shrinks, so a step is refused by its count before the allocation is tried: a
     * gigabyte-scale pin that succeeds would stay pinned. The cap is sixteen requests at the
     * per-request maximum; a scored request names a few dozen ids. A step past it is refused the
     * way an allocation failure is: the scored requests cancel and the engine goes on. */
    static const size_t kMaxScoredStepIds = 1u << 16;
    if (score_only_ && score_ids_.size() > kMaxScoredStepIds) {
        RAD_ERR("scored rows: the step names %zu candidate rows, over the step budget of %zu; "
                "cancelling the scored requests, not the engine",
                score_ids_.size(), kMaxScoredStepIds);
        cancel.insert(cancel.end(), scored.begin(), scored.end());
        score_rows_.clear();
        score_only_ = false;
        score_ids_.clear();
        return RAD_OK;
    }
    int64_t failed_rows = 0;
    for (auto& rk : ranks_) {
        const int64_t width = rk->sampler.config().n_vocab_local;
        /* In floats: n logits rows, or the bf16 hidden and table rows of a scored step. */
        int64_t rows = n;
        if (score_only_) {
            const int64_t need = ((n + (int64_t)score_ids_.size()) * score_embd_ + 1) / 2;
            rows = std::max(rows, (need + width - 1) / width);
        }
        if (rows <= rk->score_rows_cap) continue;
        if (ranks_.size() > 1) RAD_TRY(rad_dev_set(rk->device));
        if (rk->score_host) rad_dev_free(rk->score_host, RAD_MEM_HOST_PINNED);
        rk->score_host = static_cast<float*>(
            rad_dev_alloc(rows * width * (int64_t)sizeof(float), RAD_MEM_HOST_PINNED));
        rk->score_rows_cap = rk->score_host ? rows : 0;
        if (!rk->score_host) { host_failed = true; failed_rows = rows; break; }
    }
    if (ranks_.size() > 1) RAD_TRY(rad_dev_set(ranks_[0]->device));
    if (host_failed) {
        RAD_ERR("scored rows: no pinned memory for %lld logits rows; cancelling the scored "
                "requests, not the engine", (long long)failed_rows);
        cancel.insert(cancel.end(), scored.begin(), scored.end());
        score_rows_.clear();
        score_only_ = false;
        score_ids_.clear();
    }
    return RAD_OK;
}

int Engine::issue_scored_rows(Rank& r) {
    const int64_t width = r.sampler.config().n_vocab_local;
    char* const logits = static_cast<char*>(r.ctx.buf_ptr(r.program.logits_buf));
    if (!logits || !r.score_host) return RAD_E_STATE;
    if (score_only_) {
        /* The plugin left the hidden rows and ran no lm_head: read back each scored row's hidden
         * state and the table rows its candidates name, then zero the logits rows the sampler is
         * about to read, so the token it draws (and the caller discards) is drawn from defined
         * values. One rank (BatchBuilder). */
        const int64_t rb = score_embd_ * (int64_t)sizeof(uint16_t);
        const char* hid = static_cast<const char*>(r.ctx.buf_ptr(r.program.score_hidden));
        const char* tab = static_cast<const char*>(r.ctx.weight_ptr(r.program.score_table));
        if (!hid || !tab) return RAD_E_STATE;
        char* host = reinterpret_cast<char*>(r.score_host);
        const int64_t n = (int64_t)score_rows_.size();
        for (int64_t k = 0; k < n; ++k)
            RAD_TRY(rad_memcpy_async(host + k * rb, hid + (int64_t)score_rows_[(size_t)k].first * rb,
                                     rb, r.ctx.stream()));
        for (size_t j = 0; j < score_ids_.size(); ++j)
            RAD_TRY(rad_memcpy_async(host + (n + (int64_t)j) * rb, tab + (int64_t)score_ids_[j] * rb,
                                     rb, r.ctx.stream()));
        return rad_memset_async(logits, 0, n * width * (int64_t)sizeof(float), r.ctx.stream());
    }
    for (size_t k = 0; k < score_rows_.size(); ++k)
        RAD_TRY(rad_memcpy_async(r.score_host + (int64_t)k * width,
                                 logits + (int64_t)score_rows_[k].first * width * 4,
                                 width * 4, r.ctx.stream()));
    return RAD_OK;
}

bool Engine::think_exit_needs_pid() const {
    if (!cvec_.has_think_exit() || cvec_.tgate_has_pid == 0 || cvec_.tgate_n_gates <= 0)
        return false;
    if (cvec_.cast_think_exit.enabled && cvec_.cast_think_exit.pid_gate_index >= 0) return true;
    for (const auto& kv : cvec_.cast_think_exit_by_effort) {
        if (kv.second.enabled && kv.second.pid_gate_index >= 0) return true;
    }
    return false;
}

/* Async shadow copy of rank 0's tgate_pid_state into double-buffered pinned host memory, queued
 * before mark_step_end so step_end_'s existing wait covers it with zero extra sync stalls. */
int Engine::tgate_pid_probe_issue(const RadBatch* b, const StepOut& so) {
    tgate_pid_issued_ = false;
    if (so.n_rows <= 0 || !b || b->n_tok_decode <= 0) return RAD_OK;
    if (!think_exit_needs_pid() || ranks_.empty() || cvec_views_.empty()) return RAD_OK;
    const RadControlVector& v0 = cvec_views_[0];
    if (!v0.tgate_pid_state || v0.cast_max_slots <= 0 || cvec_.tgate_n_gates <= 0) return RAD_OK;
    const int64_t n_floats = v0.cast_max_slots * cvec_.tgate_n_gates *
                             (int64_t)RAD_CONTROL_VECTOR_PID_HIST * 2;
    if (n_floats <= 0) return RAD_OK;
    if (!tgate_pid_host_[0] || !tgate_pid_host_[1] || tgate_pid_floats_ < n_floats) {
        for (int k = 0; k < 2; ++k) {
            if (tgate_pid_host_[k]) rad_dev_free(tgate_pid_host_[k], RAD_MEM_HOST_PINNED);
            tgate_pid_host_[k] = static_cast<float*>(
                rad_dev_alloc(n_floats * (int64_t)sizeof(float), RAD_MEM_HOST_PINNED));
        }
        if (!tgate_pid_host_[0] || !tgate_pid_host_[1]) {
            for (int k = 0; k < 2; ++k) {
                if (tgate_pid_host_[k]) rad_dev_free(tgate_pid_host_[k], RAD_MEM_HOST_PINNED);
                tgate_pid_host_[k] = nullptr;
            }
            tgate_pid_floats_ = 0;
            tgate_pid_max_slots_ = 0;
            tgate_pid_slots_.clear();
            RAD_ERR("tgate pid probe: no pinned host memory for double-buffered PID shadow");
            return RAD_E_NOMEM;
        }
        tgate_pid_floats_ = n_floats;
        tgate_pid_max_slots_ = v0.cast_max_slots;
        tgate_pid_wr_ = 0;
        tgate_pid_slots_.assign((size_t)v0.cast_max_slots, TgatePidSlot{});
        for (int k = 0; k < 2; ++k)
            std::memset(tgate_pid_host_[k], 0, (size_t)n_floats * sizeof(float));
    }
    const int rc = rad_memcpy_async(tgate_pid_host_[tgate_pid_wr_], v0.tgate_pid_state,
                                    n_floats * (int64_t)sizeof(float), ranks_[0]->ctx.stream());
    if (rc < 0) {
        RAD_ERR("tgate pid probe: async D2H copy failed: %s", rad_dev_last_error());
        return RAD_E_STATE;
    }
    tgate_pid_issued_ = true;
    return RAD_OK;
}

/* Consume the landed PID shadow buffer after step_end_ has completed: resolves per-slot PID u
 * (including kd derivative) using the committed acceptance / tree path, keyed by request id so
 * recycled slots never leak stale state and issued-ahead (e.dev) steps never read stale n_accepted. */
void Engine::tgate_pid_probe_take(const StepPlan& plan, const StepOut& so) {
    if (!tgate_pid_issued_) return;
    tgate_pid_issued_ = false;
    const float* buf = tgate_pid_host_[tgate_pid_wr_];
    tgate_pid_wr_ ^= 1;
    if (!buf || tgate_pid_slots_.empty() || cvec_.tgate_has_pid == 0 || cvec_.tgate_n_gates <= 0)
        return;

    const int64_t n_gates = std::min<int64_t>(cvec_.tgate_n_gates, RAD_CONTROL_VECTOR_MAX_TOKEN_GATES);
    if (cvec_.tgate_pid_cfg.size() < (size_t)(n_gates * 5)) return;

    const size_t n_rows = std::min(plan.e.size(), tgate_pid_rows_.size());
    for (size_t i = 0; i < n_rows; ++i) {
        const TgatePidRow& e = tgate_pid_rows_[i];
        const int32_t slot = e.slot;
        if (slot < 0 || (int64_t)slot >= tgate_pid_max_slots_) continue;
        TgatePidSlot& ss = tgate_pid_slots_[(size_t)slot];

        if (!e.use_control_vector || e.id == 0) {
            ss = TgatePidSlot{};
            continue;
        }
        /* Clear finished/EOS requests immediately so a recycled slot starts clean. */
        if (i < so.eos.size() && so.eos[i]) {
            ss = TgatePidSlot{};
            continue;
        }
        if (ss.req_id != e.id) {
            ss = TgatePidSlot{};
            ss.req_id = e.id;
        }
        if (e.is_prefill) {
            /* Prefill chunks reset PID history; wait for the first decode step to populate u. */
            ss.valid = false;
            continue;
        }

        const int32_t acc = (i < so.accepted.size()) ? so.accepted[i] : 0;
        int32_t last_idx = 0;
        int32_t penult_idx = -1;
        if (!so.path.empty() && acc > 0) {
            /* Tree speculation: so.path[i * RAD_SCHED_MAX_SPEC + t] holds the accepted node row
             * for draft step t (1-based node index); row 0 is the root/anchor token. */
            const size_t pbase = i * (size_t)RAD_SCHED_MAX_SPEC;
            if (pbase + (size_t)(acc - 1) < so.path.size()) {
                last_idx = std::clamp<int32_t>(
                    so.path[pbase + (size_t)(acc - 1)], 0, RAD_CONTROL_VECTOR_PID_HIST - 1);
                if (acc >= 2) {
                    penult_idx = std::clamp<int32_t>(
                        so.path[pbase + (size_t)(acc - 2)], 0, RAD_CONTROL_VECTOR_PID_HIST - 1);
                } else {
                    penult_idx = 0;
                }
            }
        } else {
            /* Linear chain / DFlash2: row 0 is the anchor token and rows 1..acc are accepted
             * draft tokens, so `acc` (0..n_spec) is the last committed row index. */
            last_idx = std::clamp<int32_t>(acc, 0, RAD_CONTROL_VECTOR_PID_HIST - 1);
            if (acc >= 1) {
                penult_idx = std::clamp<int32_t>(acc - 1, 0, RAD_CONTROL_VECTOR_PID_HIST - 1);
            }
        }

        for (int64_t g = 0; g < n_gates; ++g) {
            const int64_t hist_base =
                ((int64_t)slot * cvec_.tgate_n_gates + g) * (int64_t)RAD_CONTROL_VECTOR_PID_HIST;
            const int64_t base = (hist_base + (int64_t)last_idx) * 2;
            if (base + 1 >= tgate_pid_floats_) continue;

            const float I_val = buf[base + 0];
            const float e_val = buf[base + 1];
            float e_prev = ss.valid ? ss.prev_e[(size_t)g] : 0.0f;
            if (penult_idx >= 0) {
                const int64_t pbase = (hist_base + (int64_t)penult_idx) * 2;
                if (pbase + 1 < tgate_pid_floats_ && std::isfinite(buf[pbase + 1]))
                    e_prev = buf[pbase + 1];
            }

            const float kp    = cvec_.tgate_pid_cfg[(size_t)(g * 5 + 0)];
            const float ki    = cvec_.tgate_pid_cfg[(size_t)(g * 5 + 1)];
            const float kd    = cvec_.tgate_pid_cfg[(size_t)(g * 5 + 2)];
            const float i_max = cvec_.tgate_pid_cfg[(size_t)(g * 5 + 4)];
            float pid_u = 0.0f;
            if (std::isfinite(I_val) && std::isfinite(e_val)) {
                const float de = std::isfinite(e_prev) ? (e_val - e_prev) : 0.0f;
                const float u = kp * e_val + ki * I_val + kd * de;
                if (std::isfinite(u) && u > 0.0f) pid_u = u;
                ss.prev_e[(size_t)g] = e_val;
            }
            ss.pid_u[(size_t)g] = pid_u;
            ss.u_max[(size_t)g] =
                std::max(1.0f, kp + ki * std::max(0.0f, i_max) + std::max(0.0f, kd));
        }
        ss.valid = true;
    }
}

/* Sampler </think> logit-bias exit: computes per-row boosts from committed tokens while ranks are
 * parked. Disabled by default. */
void Engine::stage_think_exit_rows(const StepPlan& plan, const StepOut& so) {
    think_exit_rows_.clear();
    if (!cvec_.has_think_exit() || so.n_rows <= 0) return;

    auto prompt_closed = [](const Request* r) -> bool {
        if (!r || !r->sp.reasoning.known() || r->sp.reasoning.starts_open ||
            r->sp.reasoning.n_close > 1)
            return false;
        const int32_t close_tok = r->sp.reasoning.close;
        const size_t n = r->prompt.size();
        const size_t start = n > 16 ? n - 16 : 0;
        for (size_t i = start; i < n; ++i)
            if (r->prompt[i] == close_tok) return true;
        return false;
    };

    for (size_t i = 0; i < plan.e.size(); ++i) {
        const StepEntry& e = plan.e[i];
        if (!e.produces_token || i >= so.first_row.size() || so.first_row[i] < 0) continue;
        const Request* r = e.req;
        if (!r || !r->sp.use_control_vector || !r->sp.reasoning.known() || prompt_closed(r)) continue;

        const std::string& effort = !r->reasoning_effort.empty()
                                        ? r->reasoning_effort
                                        : cfg_.reasoning_effort;
        const CastThinkExitConfig& cfg = cvec_.think_exit_for_effort(effort);
        if (!cfg.enabled) continue;

        const int32_t close_tok = (cfg.think_close_token >= 0)
                                      ? cfg.think_close_token
                                      : (r->sp.reasoning.n_close > 1 ? -1 : r->sp.reasoning.close);
        if (close_tok < 0 || close_tok >= meta_.n_vocab) continue;

        const ReasoningCount base_rc = r->reasoning_at(r->output.size());
        if (base_rc.st == ReasoningCount::Done) continue;

        /* Read race-free, req_id-verified PID state collected after the previous step's end event. */
        float pid_u = 0.0f;
        float pid_u_max = 1.0f;
        int   pid_pmask = 7;
        if (cfg.pid_gate_index >= 0 && !e.is_prefill && r->output.size() > 1 &&
            cvec_.tgate_has_pid != 0 && cfg.pid_gate_index < cvec_.tgate_n_gates &&
            cfg.pid_gate_index < RAD_CONTROL_VECTOR_MAX_TOKEN_GATES) {
            const int64_t g = cfg.pid_gate_index;
            if ((size_t)(g * 5 + 4) < cvec_.tgate_cfg.size())
                pid_pmask = (int)cvec_.tgate_cfg[(size_t)(g * 5 + 4)];
            const int32_t slot = e.card >= 0 ? e.card : (e.slot >= 0 ? e.slot : -1);
            if (slot >= 0 && (size_t)slot < tgate_pid_slots_.size()) {
                const TgatePidSlot& ss = tgate_pid_slots_[(size_t)slot];
                if (ss.valid && ss.req_id == r->id) {
                    pid_u     = ss.pid_u[(size_t)g];
                    pid_u_max = ss.u_max[(size_t)g];
                }
            }
        }

        const int32_t n_rows = e.is_prefill ? 1 : (1 + e.n_spec);
        for (int32_t k = 0; k < n_rows; ++k) {
            ReasoningCount cur = base_rc;
            int64_t draft_depth = 0;
            if (!e.is_prefill && k > 0 && e.draft && (k - 1) < e.n_draft) {
                if (e.draft_parent) {
                    int32_t anc[RAD_SCHED_MAX_SPEC];
                    int32_t n_anc = 0;
                    int32_t node = k;
                    while (node > 0 && n_anc < RAD_SCHED_MAX_SPEC) {
                        if (node - 1 < e.n_draft) anc[n_anc++] = node - 1;
                        int32_t p = e.draft_parent[node - 1];
                        node = (p >= 0 && p < node) ? p : (node - 1);
                    }
                    for (int32_t a = n_anc - 1; a >= 0; --a) {
                        cur.push(r->sp.reasoning, e.draft[(size_t)anc[a]]);
                        ++draft_depth;
                        if (cur.st == ReasoningCount::Done) break;
                    }
                } else {
                    for (int32_t d = 0; d < k && d < e.n_draft; ++d) {
                        cur.push(r->sp.reasoning, e.draft[(size_t) d]);
                        ++draft_depth;
                        if (cur.st == ReasoningCount::Done) break;
                    }
                }
            }
            const bool in_think = (cur.st == ReasoningCount::Think) ||
                                  (cur.st == ReasoningCount::Lead && r->output.empty() && k == 0 &&
                                   r->sp.reasoning.starts_open);
            if (!in_think) continue;
            const int64_t t_think = (cur.st == ReasoningCount::Think) ? cur.body : 0;
            const int64_t t_gen   = (int64_t) r->output.size() + draft_depth;
            const int row_phase = (t_think < cvec_.cast_think_after) ? 2 : 3;
            const bool pid_phase_ok = (pid_pmask > 0) && (((pid_pmask >> (row_phase - 2)) & 1) != 0);
            const float boost = cast_think_exit_boost(cfg, true, t_think,
                                                      pid_phase_ok ? pid_u : 0.0f, pid_u_max,
                                                      t_gen, (int64_t) r->max_tokens);
            if (boost > 0.0f)
                think_exit_rows_.push_back(ThinkExitRow{ so.first_row[i] + k, close_tok, boost });
        }
    }
}

int Engine::issue_think_exit_rows(Rank& r) {
    if (think_exit_rows_.empty() || !r.op_think_exit_bias || !r.buf_te_cols || !r.buf_te_boosts)
        return RAD_OK;
    const SamplerConfig& scfg = r.sampler.config();
    const int64_t width = scfg.n_vocab_local;
    const int64_t voff  = scfg.vocab_off;
    if (width <= 0 || r.te_rows_cap <= 0) return RAD_E_STATE;

    int32_t max_row = -1;
    for (const ThinkExitRow& tr : think_exit_rows_) {
        const int64_t tok = tr.tok;
        if (tr.row >= 0 && (int64_t)tr.row < r.te_rows_cap &&
            tok >= voff && tok < voff + width &&
            tr.boost > 0.0f && std::isfinite(tr.boost)) {
            if (tr.row > max_row) max_row = tr.row;
        }
    }
    if (max_row < 0) return RAD_OK;
    const int64_t n_rows = (int64_t)max_row + 1;

    if (!r.te_cols_stage[0] || !r.te_cols_stage[1] || !r.te_boosts_stage[0] || !r.te_boosts_stage[1]) {
        for (int k = 0; k < 2; ++k) {
            if (!r.te_cols_stage[k])
                r.te_cols_stage[k] = static_cast<int32_t*>(
                    rad_dev_alloc(r.te_rows_cap * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED));
            if (!r.te_boosts_stage[k])
                r.te_boosts_stage[k] = static_cast<float*>(
                    rad_dev_alloc(r.te_rows_cap * (int64_t)sizeof(float), RAD_MEM_HOST_PINNED));
        }
        if (!r.te_cols_stage[0] || !r.te_cols_stage[1] ||
            !r.te_boosts_stage[0] || !r.te_boosts_stage[1])
            return RAD_E_NOMEM;
    }
    const int bank = r.te_stage_wr;
    r.te_stage_wr ^= 1;
    int32_t* const cols_stage   = r.te_cols_stage[bank];
    float*   const boosts_stage = r.te_boosts_stage[bank];
    for (int64_t m = 0; m < n_rows; ++m) {
        cols_stage[m]   = -1;
        boosts_stage[m] = 0.0f;
    }
    for (const ThinkExitRow& tr : think_exit_rows_) {
        const int64_t tok = tr.tok;
        if (tr.row >= 0 && (int64_t)tr.row < n_rows &&
            tok >= voff && tok < voff + width &&
            tr.boost > 0.0f && std::isfinite(tr.boost)) {
            cols_stage[tr.row]   = (int32_t)(tok - voff);
            boosts_stage[tr.row] = tr.boost;
        }
    }

    const RadStream st = r.ctx.stream();
    void* const dev_cols   = r.ctx.buf_ptr(r.buf_te_cols);
    void* const dev_boosts = r.ctx.buf_ptr(r.buf_te_boosts);
    if (!dev_cols || !dev_boosts) return RAD_E_STATE;
    RAD_TRY(rad_memcpy_async(dev_cols, cols_stage, n_rows * (int64_t)sizeof(int32_t), st));
    RAD_TRY(rad_memcpy_async(dev_boosts, boosts_stage, n_rows * (int64_t)sizeof(float), st));

    auto make_opd = [](rad_buf h, int64_t rows) {
        RadOperand o{};
        o.kind   = RAD_OPK_BUF;
        o.handle = h;
        o.rows   = rows;
        return o;
    };
    const RadOperand ops[3] = {
        make_opd(r.program.logits_buf, n_rows),
        make_opd(r.buf_te_cols, n_rows),
        make_opd(r.buf_te_boosts, n_rows),
    };
    return rad_issue(&r.ctx, r.op_think_exit_bias, ops, 3, n_rows);
}

/* A scored step's logits: the dot product of a row's hidden state with each candidate's table row,
 * bf16 operands widened exactly and summed in f64, then rounded once to f32. */
static float score_dot(const uint16_t* h, const uint16_t* w, int64_t n) {
    double acc = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const float a = __builtin_bit_cast(float, (uint32_t)h[i] << 16);
        const float b = __builtin_bit_cast(float, (uint32_t)w[i] << 16);
        acc += (double)a * (double)b;
    }
    return (float)acc;
}

int Engine::collect_scored_rows() {
    if (score_rows_.empty()) return RAD_OK;
    /* collect_step's wait fences rank 0's stream; every other rank's copies are fenced here. */
    for (size_t i = 1; i < ranks_.size(); ++i) {
        RAD_TRY(rad_dev_set(ranks_[i]->device));
        RAD_TRY(rad_stream_sync(ranks_[i]->ctx.stream()));
    }
    if (ranks_.size() > 1) RAD_TRY(rad_dev_set(ranks_[0]->device));
    if (score_only_) {
        const uint16_t* host = reinterpret_cast<const uint16_t*>(ranks_[0]->score_host);
        const int64_t n = (int64_t)score_rows_.size();
        for (int64_t k = 0; k < n; ++k) {
            TokenScores& ts = *score_rows_[(size_t)k].second;
            ts.logits.assign(ts.tokens.size(), 0.0f);
            for (size_t j = 0; j < ts.tokens.size(); ++j) {
                const auto it = std::lower_bound(score_ids_.begin(), score_ids_.end(), ts.tokens[j]);
                const int64_t c = it - score_ids_.begin();
                ts.logits[j] = score_dot(host + k * score_embd_, host + (n + c) * score_embd_,
                                         score_embd_);
            }
        }
        score_rows_.clear();
        score_only_ = false;
        return RAD_OK;
    }
    for (size_t k = 0; k < score_rows_.size(); ++k) {
        TokenScores& ts = *score_rows_[k].second;
        ts.logits.assign(ts.tokens.size(), 0.0f);
        for (size_t j = 0; j < ts.tokens.size(); ++j) {
            const int64_t t = ts.tokens[j];
            for (auto& rk : ranks_) {
                const SamplerConfig& sc = rk->sampler.config();
                if (t < sc.vocab_off || t >= sc.vocab_off + sc.n_vocab_local) continue;
                ts.logits[j] = rk->score_host[(int64_t)k * sc.n_vocab_local + (t - sc.vocab_off)];
                break;
            }
        }
    }
    score_rows_.clear();
    return RAD_OK;
}

/* One sampled row's logprobs into the step's table, sized on first use. A non-finite row
 * (RAD_E_INVAL) is left at token -1, and the scheduler fails only that request. A row outside the
 * step, or never staged for logprobs, is an engine error. */
int Engine::row_logprobs(StepOut& so, int32_t row, int32_t token, int32_t at) {
    if (so.lp.empty()) so.lp.resize((size_t)so.n_rows);
    if (at < 0) at = row;
    if (row < 0 || row >= so.n_rows || at >= so.n_rows) return RAD_E_STATE;
    TokenLogprobs& lp = so.lp[(size_t)at];
    const int s = ranks_[0]->sampler.logprobs_for(row, token, &lp);
    if (s == RAD_E_INVAL) { lp = TokenLogprobs{}; return RAD_OK; }
    return s;
}

/* Wait for the sampled ids and build the scheduler's per-sequence arrays. The step path's only
 * host synchronisation: the host needs the tokens to commit and stream them (spec §5.4). */
int Engine::collect_step(const RadBatch* b, StepOut& so) {
    const StepPlan& plan = sched_.plan();
    so.token.assign(plan.e.size(), 0);
    so.accepted.assign(plan.e.size(), 0);
    so.eos.assign(plan.e.size(), 0);
    so.lp.clear();
    so.path.clear();
    if (so.n_rows <= 0) return RAD_OK;

    so.rows.resize((size_t)so.n_rows);
    /* Wait on an event, not the stream: a step issued ahead is queued behind it. With early ids
     * that is the ids' own copy; the step loop waits for the rest after the commit. */
    RAD_TRY(rad_event_sync(so.early ? tok_end_ : step_end_));
    std::memcpy(so.rows.data(), so.rb, (size_t)so.n_rows * sizeof(int32_t));
    so.rb = nullptr;
    RAD_TRY(collect_scored_rows());
    const std::vector<float>& lg = so.lg;
    const int64_t nv = (int64_t)lg.size();
    if (nv > 0) {
        /* Top three of the first sampled row, to tell a fixed spike in the distribution from a
         * sampler that ignores it. */
        int64_t i0 = 0, i1 = 0, i2 = 0;
        for (int64_t i = 1; i < nv; ++i) {
            if (lg[(size_t)i] > lg[(size_t)i0])      { i2 = i1; i1 = i0; i0 = i; }
            else if (lg[(size_t)i] > lg[(size_t)i1]) { i2 = i1; i1 = i; }
            else if (lg[(size_t)i] > lg[(size_t)i2]) { i2 = i; }
        }
        double sum = 0, amax = 0;
        for (int64_t i = 0; i < nv; ++i) { sum += lg[(size_t)i]; amax = std::max(amax, (double)std::fabs(lg[(size_t)i])); }
        RAD_TRACE("step %d logits: top %lld=%.4f  %lld=%.4f  %lld=%.4f   mean %.4f  amax %.4f",
                  b->step, (long long)i0, (double)lg[(size_t)i0], (long long)i1,
                  (double)lg[(size_t)i1], (long long)i2, (double)lg[(size_t)i2],
                  sum / (double)nv, amax);
    }

    for (size_t i = 0; i < plan.e.size(); ++i) {
        if (so.first_row[i] < 0) continue;
        const StepEntry& e = plan.e[i];

        if (e.n_spec > 0) {
            /* Accept draft[k] when it equals the token the target itself drew at position k. This
             * is exact at any temperature without rejection sampling or probability planes,
             * because the sampler gives every verified position its own RNG coordinate
             * (`p.pos = n_out + k`, sampler.cpp): y_k is the target's own draw at that output
             * position, and each later token is conditioned on a prefix accepted only because it
             * matched. The output is a draw from the target.
             *
             * It is not byte-identical to non-speculative decoding above temperature 0: a verify
             * step computes 1 + n_spec rows and split-K depends on M, so logits differ slightly
             * and a pick near a CDF boundary can flip. Greedy output matches exactly; both are
             * deterministic.
             *
             * The cost is a lower acceptance rate than rejection sampling (P(y == x) instead of
             * min(1, p/q)). `so.rows` holds the sampled tokens (the argmax at temperature 0). */
            if (!e.req) continue;
            int32_t out[RAD_SCHED_MAX_SPEC + 1] = { 0 };
            int32_t acc = 0;
            /* A tree step verifies every proposal as a tree (a chain one as the chain-shaped
             * tree), as the card's acceptance does; `path` names the accepted nodes. */
            int32_t path[RAD_SCHED_MAX_SPEC] = { 0 };
            const bool tree = plan.spec_is_tree;
            if (tree)
                RAD_TRY(accept_tree(e.draft, e.draft_parent, e.n_spec,
                                    &so.rows[(size_t)so.first_row[i]], out, path, &acc));
            else
                RAD_TRY(accept_greedy(e.draft, e.n_spec, &so.rows[(size_t)so.first_row[i]], out,
                                      &acc));

            /* Truncated at the first end-of-generation token, so `accepted` and `token` (which
             * drive the KV rollback, the conv cursor and the emitted text) say how far the step
             * really got. */
            acc = accept_cut_at_eog(out, acc,
                                    [&](int32_t t) { return vocab_ && vocab_->is_eog(t); });

            so.accepted[i] = acc;
            so.token[i]    = out[acc];
            so.eos[i]      = vocab_ && vocab_->is_eog(so.token[i]) ? 1 : 0;
            if (tree) {
                if (so.path.empty()) so.path.assign(plan.e.size() * RAD_SCHED_MAX_SPEC, 0);
                for (int32_t t = 0; t < acc; ++t) so.path[i * RAD_SCHED_MAX_SPEC + t] = path[t];
            }
            /* Each emitted token's logprobs come from its own row, the distribution it was drawn
             * from: on a tree, the row of the node it follows. They are filed as the entry's j-th
             * emitted token (StepResult::lp), whichever row they came from. */
            if (e.req && e.req->sp.n_probs >= 0)
                for (int32_t j = 0; j <= acc; ++j) {
                    const int32_t from = tree && j > 0 ? path[j - 1] : j;
                    RAD_TRY(row_logprobs(so, so.first_row[i] + from, out[j],
                                         so.first_row[i] + j));
                }
            /* Advance the grammar over every emitted token, accepted drafts included, up to the
             * truncated `acc`, so it sees exactly what the client sees. */
            if (e.req)
                for (auto& rk : ranks_)
                    for (int32_t j = 0; j <= acc; ++j) {
                        const int as = rk->sampler.accept_token(e.req->id, out[j]);
                        /* A parse that outgrew the grammar's bounds fails the request at its next
                         * mask; not an engine defect. */
                        if (as == RAD_E_FULL || as == RAD_E_NOMEM)
                            RAD_WARN("engine: req %llu: its grammar's parse outgrew the bounds a "
                                     "grammar may use at token %d; the request fails at its next "
                                     "step", (unsigned long long)e.req->id, out[j]);
                        else if (as < 0)
                            RAD_ERR("engine: req %llu emitted token %d (position %d of %d "
                                    "accepted, n_spec %d) that its grammar forbids -- the mask and "
                                    "the pick disagree. The same condition on the speculative WALK "
                                    "is expected and is a debug line in gbnf.cpp; only this one, "
                                    "on an ACCEPTED token, is a defect.",
                                    (unsigned long long)e.req->id, out[j], j, acc, e.n_spec);
                    }
            continue;
        }
        so.token[i] = so.rows[(size_t)so.first_row[i]];
        so.eos[i]   = vocab_ && vocab_->is_eog(so.token[i]) ? 1 : 0;
        if (e.req && e.req->sp.n_probs >= 0)
            RAD_TRY(row_logprobs(so, so.first_row[i], so.token[i]));
        /* Advance the grammar on every rank: each builds the mask for its own vocabulary shard from
         * its own automaton. */
        if (e.req)
            for (auto& rk : ranks_) rk->sampler.accept_token(e.req->id, so.token[i]);
    }

    /* Update may_speculate here, because a lazy grammar becomes constraining inside accept_token
     * above; a stale value would give a constrained request a draft the sampler refuses. */
    for (size_t i = 0; i < plan.e.size(); ++i) {
        const StepEntry& e = plan.e[i];
        if (!e.req) continue;
        Request* r = const_cast<Request*>(e.req);
        r->may_speculate = ranks_[0]->sampler.allows_speculation(r->id);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ the KV loan */
/* The only place the boundary between the KV cache and the expert slab moves.
 *
 * The budget divides the card once at startup, so an unused KV block is VRAM no expert can use.
 * The cache therefore lends what it does not hold at addresses it already owns: no allocation,
 * mapping or driver call. There is exactly one lender, so the same memory is never in two pools.
 *
 * The order is the safety argument:
 *
 *   1. the cache reports what it can spare (above its highest held block, less its buffer);
 *   2. the cache's mark is set to the larger of that and what any rank's slab actually holds, so
 *      a shrink completes only as units leave the slots;
 *   3. only then are the slabs told the offer, which they fill into or drain out of.
 *
 * A request that cannot wait for a shrink takes the blocks at once through a callback into every
 * slab (KVManager::set_reclaim, installed in start()). */
void Engine::loan_tick(bool idle) {
    if (!lending_) return;
    const uint64_t now = rad_mono_ns();
    if (now - loan_last_ns_ < 100000000ull) return;    /* 100 ms */
    loan_last_ns_ = now;

    /* Under the scheduler's lock: the loan moves rank 0's live mark and free count, which an HTTP
     * thread's cancel changes and /metrics reads under that lock. */
    const auto lk = sched_.hold();
    Rank& lead = *ranks_[0];

    /* tier_tick has already released every entry whose host copy landed, so `spare` counts
     * finished conversations. The loan grows only in steps of at least a prefill chunk, so small
     * fluctuations do not move the boundary; it shrinks at once, the cache regaining blocks as the
     * slabs vacate them. */
    const int64_t cur   = lead.kv.loan_tokens();
    const int64_t spare = lead.kv.spare_tokens();
    const int64_t chunk = std::max<int64_t>(cfg_.max_tok, 1);
    int64_t offer = cur;
    if (spare < cur || (spare >= cur + chunk && (idle || !sched_.prefill_active_locked()))) offer = spare;
    int64_t held = 0;
    for (auto& r : ranks_) held = std::max(held, r->mover.loan_held(Mover::kLendKV));

    /* The cache moves first when the loan grows, the slabs first when it shrinks, so no block is
     * ever both a cache block and a slab slot. */
    if (lead.kv.set_loan(std::max(offer, held)) < 0) {
        RAD_ERR("kv loan: the cache refused a loan of %lld tokens it said it could spare; lending "
                "stops", (long long)std::max(offer, held));
        lending_ = false;
        return;
    }
    for (size_t i = 1; i < ranks_.size(); ++i) (void)ranks_[i]->kv.follow(lead.kv);
    for (auto& r : ranks_) {
        if (rad_dev_set(r->device) < 0) continue;
        (void)r->mover.set_loan(Mover::kLendKV, offer);
        if (idle) {
            const int st = r->mover.idle_tick(&r->heat);
            if (st < 0) RAD_WARN("rank %d: filling the lent slots while idle: %s", r->index,
                                 rad_strerror(st));
        }
    }
    (void)rad_dev_set(ranks_[0]->device);
}

/* ------------------------------------------------------------------ the arena's level */
/* Pick the step's arena level and how much of the arena the slab may keep. A step's rows are its
 * tokens or, for the drafter's passes, one per drafted position per sequence; the smallest level
 * serving that many is used, else the full plan, which lends nothing.
 *
 * If the level needs memory the slab holds, it is reclaimed synchronously before the step: units
 * in those slots revert to their host copies (an address change, not a copy) and both streams
 * that can read a slot are drained. A prefill pays this on its first chunk only, since the loan
 * does not regrow until steps have been small for a while (arena_tick). */
int Engine::arena_step(const RadBatch* b) {
    if (arena_rows_.size() <= 1 || !b) return RAD_OK;
    /* An encoder pass needs the full plan: its activations are sized by the pass, and a plugin
     * declares them small under shape_probe. */
    const int64_t per_seq = std::max<int64_t>(1 + std::max(cfg_.n_spec, 0), drafter_.block);
    const int64_t need = b->enc ? INT64_MAX : std::max<int64_t>(
        b->n_tok, (int64_t)b->n_seq * per_seq);
    const int level = arena_level(need);
    const uint64_t now = rad_mono_ns();
    arena_last_ = arena_rows_[(size_t)level];
    if (arena_last_ >= arena_floor_) { arena_floor_ = arena_last_; arena_floor_ns_ = now; }
    /* Whether the next step continues a prompt, so the stager stages its first layers at this
     * step's end. Never for a step issued ahead (a decode step whose plan the scheduler does not
     * hold). */
    const bool more = b->phase != RAD_PHASE_DECODE && sched_.prefill_continues();
    for (auto& r : ranks_) {
        const int64_t allow = r->arena_lent[(size_t)level];
        if (r->mover.loan(Mover::kLendArena) > allow ||
            r->mover.loan_held(Mover::kLendArena) > allow) {
            RAD_TRY(rad_dev_set(r->device));
            const int st = r->mover.reclaim(Mover::kLendArena, allow, &r->heat);
            if (st < 0) {
                RAD_ERR("rank %d: taking the arena back from the expert slab for a %lld-token step: "
                        "%s", r->index, (long long)b->n_tok, rad_strerror(st));
                return st;
            }
        }
        RAD_TRY(r->ctx.set_level(level));
        /* The full plan lends nothing, so its top (the staging region) is the step's ring; the
         * span's shared level keeps a place of its own for it (stager.h); every other level
         * lends both. */
        char* const ring = level == 0 ? r->stager.ring_full()
                         : arena_last_ == arena_span_rows_ && r->arena_low_off >= 0
                               ? r->stager.ring_low() : nullptr;
        r->stager.set_ring(ring);
        /* The next step's first layers go ahead only from the full plan, into the region at the
         * top that no level's buffers use. At the shared level the ring is memory the full plan
         * computes in, and a copy still going there when such a step starts would race it; a
         * pass's own copies are behind its own ops, which wait for them. */
        r->stager.set_next_prefill(more && level == 0);
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    return RAD_OK;
}

/* Starts the planned tier copy on every rank's transfer stream; a rank that fails to start keeps
 * its error in copy_st. */
void Engine::issue_planned_copy(TierPump& P) {
    std::lock_guard<std::mutex> tlk(tierx_mu_);
    P.copy_st.assign(ranks_.size(), 0);
    for (size_t i = 0; i < ranks_.size(); ++i) {
        const int st = ranks_[i]->tierx.issue_copy(P.copy, ranks_[i]->ctx.stream());
        if (st < 0) P.copy_st[i] = st;
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
}

int Engine::arena_level(int64_t rows) const { return arena_level_for(arena_rows_, rows); }

/* The arena loan grows only after large steps stop. A prefill is chunks with decode steps between,
 * and lending after every chunk would refill and recall the slab each time. So the floor (the
 * largest step seen) holds for two seconds after it was last reached, then falls to the latest
 * step's size. */
void Engine::arena_tick(uint64_t now_ns) {
    if (arena_rows_.size() <= 1) return;
    if (arena_last_ < arena_floor_ && now_ns - arena_floor_ns_ > 2000000000ull) {
        arena_floor_ = arena_last_;
        arena_floor_ns_ = now_ns;
    }
    const int level = arena_level(arena_floor_);
    for (auto& r : ranks_) {
        const int64_t want = r->arena_lent[(size_t)level];
        if (want <= r->mover.loan(Mover::kLendArena)) continue;
        if (rad_dev_set(r->device) < 0) continue;
        (void)r->mover.set_loan(Mover::kLendArena, want);
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
}

/* ------------------------------------------------------------------ the idle-tier tick */
/* Runs every iteration, busy or idle. A host copy is reported once its event signals, so the
 * first tick after it lands collects it and hands out the next; a slower clock would only delay
 * releasing a finished conversation's VRAM. When the host tier has refused a copy for lack of
 * arena room, room is made at once.
 *
 * The scheduler's lock covers only the bookkeeping (planning and reporting touch rank 0's
 * manager, the prefix cache and the index an HTTP cancel changes). Issuing and polling touch none
 * of that, and a transfer's records stay pending while it is out. */
void Engine::tier_tick() {
    Rank& lead = *ranks_[0];
    if (!pump_ || !lead.tierx.enabled()) {
        /* A prefill-only request on an engine with no transfer to copy it out with: no server of
         * this tree sends one (parcel_take hands out nothing here), but one that came some other
         * way would wait for a copy that never starts. */
        if (sched_.exporting() > 0 || sched_.exports_pending() > 0) {
            export_due_.clear();
            sched_.take_exports(&export_due_);
            for (const Scheduler::ExportDue& d : export_due_)
                sched_.finish_export(d.id, d.gen, RAD_E_UNSUPPORTED, true, d.is_final,
                                     /*copy_owned=*/false);
            export_due_.clear();
        }
        return;
    }
    if (p2p_stream_sink_ && p2p_stream_sink_->pending()) drain_stream_imports();
    if (!p2p_snap_pending_.empty()) {
        const auto lk = sched_.hold();
        poll_p2p_snaps_locked();
    }

    TierPump& P = *pump_;
    const uint64_t now = rad_mono_ns();

    auto finish_idle_copy = [&](bool wait) -> int {
        if (P.copy.empty()) return RAD_OK;
        bool all = true, good = true;
        for (size_t i = 0; i < ranks_.size(); ++i) {
            if (P.copy_st[i] == 0)
                P.copy_st[i] = wait ? ranks_[i]->tierx.wait_copy() : ranks_[i]->tierx.copy_state();
            if (P.copy_st[i] == 0) all = false;
            else if (P.copy_st[i] < 0) good = false;
        }
        if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
        if (!all) return RAD_OK;
        if (lead.tierx.verifying_replicated()) {
            for (size_t i = 1; i < ranks_.size(); ++i)
                for (const TierJob& j : P.copy) {
                    uint64_t sum = 0;
                    if (ranks_[i]->tierx.take_replicated_sum(j.key, &sum) && good)
                        (void)lead.tierx.verify_replicated(j, (int)i, sum);
                }
        }
        const std::vector<char> ok(P.copy.size(), good ? 1 : 0);
        int st = RAD_OK;
        {
            const auto lk = sched_.hold();
            st = report_tier_jobs(P.copy, ok, now);
        }
        P.copy.clear();
        return st;
    };

    /* ---- prefill-only requests (and streaming chunks) handed off to async export_thread_ ---- */
    if (sched_.exports_pending() > 0) {
        /* If an idle writeback is currently using tierx, finish & report it right here so
         * export_thread_ takes exclusive ownership of tierx copy-out with zero lock contention. */
        if (export_inflight_.load(std::memory_order_acquire) == 0) (void)finish_idle_copy(true);
        export_pump_start();
        export_due_.clear();
        sched_.take_exports(&export_due_);
        std::vector<Export> batch;
        for (Scheduler::ExportDue& d : export_due_) {
            int snap_err = RAD_OK;
            bool snap_queued = false;
            if (d.is_final && d.parcel && d.parcel->snap_slot >= 0) {
                const auto lk = sched_.hold();
                if (sched_.export_live_locked(d.id, d.gen, /*is_final=*/true)) {
                    d.parcel->has_snapshot = false;
                    if (!state_slots_of(d.id, &ckpt_slots_) ||
                        (lead.kv.has_window_snapshot() &&
                         !lead.kv.window_rows(d.id, d.parcel->n_tokens, &ckpt_win_))) {
                        snap_err = RAD_E_STATE;
                    } else if (!sched_.begin_export_snap_locked(d.id, d.gen)) {
                        snap_err = RAD_E_STATE;
                    } else {
                        /* Pin live state/window slots before queuing async GPU snapshot copies on
                         * ctx.stream() so concurrent cancel/preemption cannot recycle them before
                         * export_thread_ fences the snapshot. Mark snap_queued now so every exit
                         * path in export_run_one() releases the pin cleanly. */
                        snap_queued = true;
                        int32_t ps = -1;
                        if (d.parcel->is_p2p() && d.parcel->p2p_arena &&
                            d.parcel->p2p_arena->snaps_enabled())
                            ps = d.parcel->p2p_arena->alloc_snap();
                        if (ps >= 0) {
                            d.parcel->p2p_snap_slot.store(ps, std::memory_order_release);
                            const bool exact = parcel_layout_.geom_matches(d.parcel->p2p_target_layout);
                            for (size_t ri = 0; ri < ranks_.size(); ++ri) {
                                auto& rk = ranks_[ri];
                                if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
                                snap_queued = true;
                                snap_err = exact
                                    ? rk->kv.checkpoint_save_to_raw(
                                          ckpt_slots_.data(), (int)ckpt_slots_.size(),
                                          d.parcel->p2p_arena->snap_at((int)ri, ps),
                                          rk->ctx.stream(), &ckpt_win_)
                                    : rk->kv.checkpoint_save_to_p2p_sliced(
                                          ckpt_slots_.data(), (int)ckpt_slots_.size(), (int32_t)ri,
                                          parcel_layout_, d.parcel->p2p_target_layout,
                                          *d.parcel->p2p_arena, ps, rk->ctx.stream(), &ckpt_win_);
                                if (snap_err < 0) break;
                            }
                            if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
                            if (snap_err == RAD_OK) {
                                d.parcel->has_snapshot = true;
                                d.parcel->p2p_snap_ready = true;
                            }
                        } else {
                            for (auto& rk : ranks_) {
                                if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
                                snap_queued = true;
                                snap_err = rk->kv.checkpoint_save_to(ckpt_slots_.data(),
                                                                     (int)ckpt_slots_.size(),
                                                                     d.parcel->snapshot(),
                                                                     rk->ctx.stream(), &ckpt_win_);
                                if (snap_err < 0) break;
                            }
                            if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
                            if (snap_err == RAD_OK) d.parcel->has_snapshot = true;
                        }
                    }
                }
            }
            /* Record per-rank completion events on ctx.stream() right here on step_loop (after
             * the chunk compute and any final snapshot save) so export_thread_ never touches
             * ctx.stream(). */
            std::shared_ptr<ExportEvents> evs;
            {
                std::lock_guard<std::mutex> qlk(export_q_mu_);
                if (!export_ev_pool_.empty()) {
                    evs = std::move(export_ev_pool_.back());
                    export_ev_pool_.pop_back();
                }
            }
            if (!evs) {
                evs = std::make_shared<ExportEvents>();
                evs->ev.assign(ranks_.size(), nullptr);
                evs->dev.assign(ranks_.size(), -1);
                for (size_t i = 0; i < ranks_.size(); ++i) {
                    evs->dev[i] = ranks_[i]->device;
                    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[i]->device);
                    if (rad_event_create(&evs->ev[i]) != RAD_OK) {
                        evs->ev[i] = nullptr;
                        if (snap_err == RAD_OK) snap_err = RAD_E_DEVICE;
                    }
                }
            }
            evs->incomplete = false;
            for (size_t i = 0; i < ranks_.size(); ++i) {
                if (ranks_.size() > 1) (void)rad_dev_set(ranks_[i]->device);
                if (!evs->ev[i] || rad_event_record(evs->ev[i], ranks_[i]->ctx.stream()) != RAD_OK) {
                    if (snap_err == RAD_OK) snap_err = RAD_E_DEVICE;
                    if (ranks_[i]->ctx.quiesce() < 0) evs->incomplete = true;
                }
            }
            if (ranks_.size() > 1) (void)rad_dev_set(lead.device);

            int64_t cur = d.from_entry;
            if (d.parcel && d.parcel->p2p_streaming && d.parcel->p2p_arena) {
                const int64_t cap = d.parcel->p2p_arena->capacity_slots();
                /* Cap sub-chunks at cap/4 (when cap >= 8) so multiple DP prefill producers share
                 * one decode P2P ring simultaneously without backpressure stalls. */
                const int64_t ring_share = cap >= 8 ? (cap / 4) : std::max<int64_t>(1, cap / 2);
                const int64_t max_sub = std::min<int64_t>(ring_share,
                                                          std::max<int64_t>(1, P.max_copy));
                while (d.to_entry - cur > max_sub) {
                    Export x;
                    x.id = d.id; x.gen = d.gen; x.parcel = d.parcel;
                    x.from_entry = cur; x.to_entry = cur + max_sub;
                    x.is_final = false; x.ready_ev = evs; x.t0 = now;
                    batch.push_back(std::move(x));
                    cur += max_sub;
                }
            }
            Export x;
            x.id = d.id; x.gen = d.gen; x.parcel = std::move(d.parcel);
            x.from_entry = cur; x.to_entry = d.to_entry;
            x.is_final = d.is_final; x.snap_queued = snap_queued; x.snap_err = snap_err;
            x.ready_ev = std::move(evs); x.t0 = now;
            batch.push_back(std::move(x));
        }
        if (!batch.empty()) {
            {
                std::lock_guard<std::mutex> qlk(export_q_mu_);
                export_inflight_.fetch_add((int64_t)batch.size(), std::memory_order_acq_rel);
                for (Export& x : batch) export_q_.push_back(std::move(x));
            }
            export_q_cv_.notify_one();
        }
    }

    /* While export_thread_ owns tierx for handoff exports, skip idle writebacks on step_loop. */
    if (export_inflight_.load(std::memory_order_acquire) == 0) {
        if (finish_idle_copy(false) < 0) return;

        /* ---- the next idle writeback copy -------------------------------------------------- */
        if (P.copy.empty() && lead.tiers.writeback_waiting()) {
            {
                const auto lk = sched_.hold();
                lead.tiers.plan_writeback(P.max_copy, &P.copy);
            }
            if (!P.copy.empty()) issue_planned_copy(P);
        }
    }

    /* ---- what is not live leaves VRAM -------------------------------------------------------- */
    /* Release an entry once its host copy has landed, if the expert slab can use the blocks; a
     * later turn restores it with a copy. Otherwise (no lending, or the loan already covers every
     * slab slot) it stays in VRAM, and a request needing room takes it through trim. Snapshots
     * are already in host memory. Stragglers with no host copy coming go too (PrefixCache::
     * drop_clean): a few thousand such tokens near the top of the pool would otherwise hold the
     * whole loan at zero until the server restarts. */
    if (lending_) {
        int64_t ceiling = 0;
        for (auto& r : ranks_) ceiling = std::max(ceiling, r->mover.loan_ceiling(Mover::kLendKV));
        const auto lk = sched_.hold();
        if (lead.kv.loan_tokens() < ceiling) (void)lead.prefix.drop_clean(ceiling);
    }

    /* ---- capacity ---------------------------------------------------------------------------- */
    /* When the host arena refused copies, drop host-only entries worth less than them to make
     * room (IdleTiers::plan). Drops move no bytes, so the plan is reported at once. */
    if (lead.tiers.starved()) {
        std::vector<TierJob> jobs;
        lead.tiers.plan(P.slow_budget, &jobs);
        if (!jobs.empty()) {
            const std::vector<char> ok(jobs.size(), 1);
            const auto lk = sched_.hold();
            if (report_tier_jobs(jobs, ok, now) < 0) return;
        }
    }
}

void Engine::expire_tick(uint64_t now_ns) {
    if (cfg_.prefix_cache_ttl <= 0 || now_ns - expire_last_ns_ < 1000000000ull) return;
    expire_last_ns_ = now_ns;
    /* --prefix-cache-ttl-stop: normal expiry still discards older entries; only the last cached
     * entry is kept, and the fleet stops the idle model gracefully so --prefix-cache-save keeps
     * it. Without that switch the last entry expires like every other one. */
    PrefixCache& pc = ranks_[0]->prefix;
    if (!pc.enabled()) {
        prefix_ttl_stop_pending_.store(false, std::memory_order_release);
        return;
    }
    const auto lk = sched_.hold();
    bool stopped = false;
    (void)pc.expire(now_ns, (uint64_t)cfg_.prefix_cache_ttl * 1000000000ull,
                    cfg_.prefix_cache_ttl_stop, &stopped);
    prefix_ttl_stop_pending_.store(stopped, std::memory_order_release);
}

bool Engine::flush_copies() {
    if (!pump_ || !ranks_[0]->tierx.enabled()) return false;
    if (export_inflight_.load(std::memory_order_acquire) > 0) return false;
    TierPump& P = *pump_;
    Rank& lead = *ranks_[0];
    bool landed = false;
    const uint64_t t0 = rad_mono_ns();
    /* Counted only when something was in flight or waiting. */
    struct Note {
        IdleTiers& t; uint64_t t0; bool worked = false;
        ~Note() { if (worked) t.note_flush((int64_t)(rad_mono_ns() - t0)); }
    } note{lead.tiers, t0};
    /* Bounded: each round lands one batch of P.max_copy entries; a larger shortfall cannot be
     * relieved in one step. */
    for (int round = 0; round < 64; ++round) {
        if (P.copy.empty()) {
            if (!lead.tiers.writeback_waiting()) break;
            lead.tiers.plan_writeback(P.max_copy, &P.copy);
            if (P.copy.empty()) break;
            issue_planned_copy(P);
        }
        note.worked = true;
        bool good = true;
        for (size_t i = 0; i < ranks_.size(); ++i) {
            if (P.copy_st[i] == 0) P.copy_st[i] = ranks_[i]->tierx.wait_copy();
            if (P.copy_st[i] < 0) good = false;
        }
        if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
        const std::vector<char> ok(P.copy.size(), good ? 1 : 0);
        if (report_tier_jobs(P.copy, ok, rad_mono_ns()) < 0) return false;
        P.copy.clear();
        landed = landed || good;
    }
    return landed;
}

/* ------------------------------------------------------------------ --prefix-cache-save */
/* Everything that decides whether saved bytes still mean what they meant: the container (path,
 * size and change time, as table_share keys a file), the build, and the KV layout the slots were
 * cut from. Any release starts cold: a kernel change can round the KV differently. Empty when
 * the weights are not one file this can stat (a Hugging Face directory): then nothing is saved. */
std::string Engine::prefix_file_identity() const {
    struct stat st{};
    char real[PATH_MAX];
    if (!file_ || !::realpath(file_->path(), real) || ::stat(real, &st) != 0) return std::string();
    std::string id = fmt("radiance %s; model %s %lld bytes, changed %lld.%09lld", RAD_VERSION, real,
                         (long long)st.st_size, (long long)st.st_mtim.tv_sec,
                         (long long)st.st_mtim.tv_nsec);
    if (side_) {
        struct stat sst{};
        char sreal[PATH_MAX];
        if (!::realpath(side_->path(), sreal) || ::stat(sreal, &sst) != 0) return std::string();
        id += fmt("; sidecar %s %lld bytes, changed %lld.%09lld", sreal, (long long)sst.st_size,
                  (long long)sst.st_mtim.tv_sec, (long long)sst.st_mtim.tv_nsec);
    } else {
        id += "; sidecar none";
    }
    id += fmt("; %s %s; tp %d; kv %s, state %s, ckpt %s, rope %s; interval %lld; resume %s grid %lld",
              meta_.name ? meta_.name : "", meta_.quant ? meta_.quant : "", cfg_.tp,
              cfg_.kv_cache_dtype.c_str(), cfg_.state_cache_dtype.c_str(),
              cfg_.checkpoint_dtype.c_str(), cfg_.rope_scaling.c_str(),
              (long long)geo_.checkpoint_interval, cfg_.prefix_exact ? "exact" : "nearest",
              (long long)geo_.grid);
    for (const KVGroupPlan& p : ranks_[0]->kv.plans())
        id += fmt("; %s kind %d dtype %u ck %u block %lld bytes %lld state %lld layers %lld",
                  p.name.c_str(), p.kind, (unsigned)p.dtype, (unsigned)p.ck_dtype,
                  (long long)p.block_size, (long long)p.bytes_per_block,
                  (long long)p.bytes_per_state, (long long)p.n_layers);
    return id;
}

static void note_prefix_file(const char* did, const std::string& path,
                             const PrefixCache::FileStats& st, int64_t block, uint64_t t0) {
    RAD_INFO("prefix cache: %s %lld entries (%lld tokens), %lld snapshot(s) and %lld session(s), "
             "%s in %.1f s (%s)", did, (long long)st.entries, (long long)(st.entries * block),
             (long long)st.snapshots, (long long)st.sessions, humanb(st.bytes).c_str(),
             (double)(rad_mono_ns() - t0) * 1e-9, path.c_str());
}

void Engine::prefix_file_load() {
    if (cfg_.prefix_cache_save.empty() || ranks_.empty()) return;
    const std::string id = prefix_file_identity();
    if (id.empty()) {
        RAD_WARN("prefix cache: --prefix-cache-save needs a .rad container to tell a saved cache's "
                 "model by; it is off for %s", cfg_.model.c_str());
        return;
    }
    const uint64_t t0 = rad_mono_ns();
    PrefixCache::FileStats st;
    const auto lk = sched_.hold();   /* a session release from an HTTP thread waits */
    const int rc = ranks_[0]->prefix.load(cfg_.prefix_cache_save, id, ck_store_.mem_arena(), &st);
    if (rc == RAD_E_NOTFOUND) {
        RAD_INFO("prefix cache: no %s to load, starting cold", cfg_.prefix_cache_save.c_str());
    } else if (rc == RAD_OK) {
        note_prefix_file("loaded", cfg_.prefix_cache_save, st, ranks_[0]->prefix.block_size(), t0);
    } else if (rc != RAD_E_FORMAT) {
        RAD_WARN("prefix cache: reading %s failed (%s), starting cold",
                 cfg_.prefix_cache_save.c_str(), rad_strerror(rc));
    }
}

/* After the step loop and every rank thread have stopped: what is still waiting for a host copy
 * is copied first, so the last turns served are in the file too. */
void Engine::prefix_file_save() {
    if (cfg_.prefix_cache_save.empty() || ranks_.empty()) return;
    const std::string id = prefix_file_identity();
    if (id.empty()) return;
    std::lock_guard<std::mutex> save_lk(prefix_save_mu_);
    const uint64_t t0 = rad_mono_ns();
    if (rad_dev_set(ranks_[0]->device) < 0) return;
    const auto lk = sched_.hold();
    /* flush_copies lands at most 64 batches a call. */
    while (((pump_ && !pump_->copy.empty()) || ranks_[0]->tiers.writeback_waiting()) &&
           flush_copies()) {}
    PrefixCache::FileStats st;
    const int rc = ranks_[0]->prefix.save(cfg_.prefix_cache_save, id, ck_store_.mem_arena(), &st);
    if (rc == RAD_OK)
        note_prefix_file("saved", cfg_.prefix_cache_save, st, ranks_[0]->prefix.block_size(), t0);
    else if (rc == RAD_E_UNSUPPORTED)
        RAD_WARN("prefix cache: --prefix-cache-save without a host tier (--prefix-cache-mib) "
                 "saves nothing");
}

/* On-demand save from an HTTP thread (POST /admin/prefix-cache/save). Writes strictly to
 * the operator-configured --prefix-cache-save path; snapshots metadata and pins host/checkpoint
 * slots under a brief sched_.hold(), then performs disk I/O and fsync outside the scheduler lock
 * so multi-GB saves do not stall inference. */
int Engine::save_prefix_cache(const std::string& path, PrefixSaveStats* out, std::string* why) {
    if (!path.empty()) {
        if (why) *why = "client-supplied path is not permitted; configure --prefix-cache-save";
        return RAD_E_INVAL;
    }
    const std::string& target = cfg_.prefix_cache_save;
    if (target.empty()) {
        if (why) *why = "--prefix-cache-save is not configured";
        return RAD_E_INVAL;
    }
    if (ranks_.empty()) {
        if (why) *why = "engine has no active ranks";
        return RAD_E_UNSUPPORTED;
    }
    const std::string id = prefix_file_identity();
    if (id.empty()) {
        if (why) *why = "prefix cache save requires a .rad container to identify the model";
        return RAD_E_UNSUPPORTED;
    }
    std::unique_lock<std::mutex> save_lk(prefix_save_mu_, std::try_to_lock);
    if (!save_lk.owns_lock()) {
        if (why) *why = "a prefix cache save is already in progress";
        return RAD_E_STATE;
    }
    const uint64_t t0 = rad_mono_ns();
    PrefixCache::SaveSnapshot snap;
    PrefixCache::FileStats st;
    int rc = RAD_OK;
    int64_t block = 0;
    auto prepare = [&]() -> int {
        const auto lk = sched_.hold();
        block = ranks_[0]->prefix.block_size();
        /* Skip any P2P snapshot whose async D2H copy is still in flight so we never write partial
         * snapshot bytes. */
        std::unordered_set<int32_t> pending_ck;
        for (const auto& kv : p2p_snap_pending_) pending_ck.insert(kv.first);
        return ranks_[0]->prefix.prepare_save(
            id, ck_store_.mem_arena(), &snap, pending_ck.empty() ? nullptr : &pending_ck);
    };
    /* When memory-mode checkpoints are active on a serving engine, prepare inside run_quiet() so
     * every rank's asynchronous D2H checkpoint copy into ck_store_ has completed before pinning
     * and reading the host slots off-lock. */
    if (ck_store_.mem_arena() && serving_.load(std::memory_order_acquire) &&
        !parked_.load(std::memory_order_acquire)) {
        rc = run_quiet(prepare);
        if (rc == RAD_E_STATE) {
            if (why) *why = "engine is stopping or parking";
            return rc;
        }
    } else {
        rc = prepare();
    }
    if (rc == RAD_OK) {
        struct UnpinGuard {
            Engine* eng;
            PrefixCache::SaveSnapshot* snap;
            ~UnpinGuard() {
                const auto lk = eng->sched_.hold();
                eng->ranks_[0]->prefix.finish_save(snap, eng->ck_store_.mem_arena());
            }
        } unpin{ this, &snap };
        rc = PrefixCache::write_save(target, snap, &st);
    }
    if (rc == RAD_E_UNSUPPORTED) {
        if (why) *why = "prefix cache save requires a host tier (--prefix-cache-mib)";
        return rc;
    }
    if (rc < 0) {
        if (why) *why = fmt("writing %s failed (%s)", target.c_str(), rad_strerror(rc));
        return rc;
    }
    note_prefix_file("saved", target, st, block, t0);
    if (out) {
        out->path      = target;
        out->entries   = st.entries;
        out->tokens    = st.entries * block;
        out->snapshots = st.snapshots;
        out->sessions  = st.sessions;
        out->bytes     = st.bytes;
    }
    return RAD_OK;
}

/* Drop the sampler's per-request state for requests that reached a terminal state. The server
 * drains their text through the sink and calls reap(), which releases the Request; only the HTTP
 * thread knows when it has stopped writing. */
void Engine::drain_completed() {
    /* Taken, not read: HTTP cancels append to the list, and nothing else consumes it, so each id
     * is seen exactly once. */
    sched_.take_completed(&done_);
    for (uint64_t id : done_) for (auto& rk : ranks_) rk->sampler.end_request(id);
}

/* Zero freshly assigned recurrent slots before the step that reads them. The manager records the
 * grab but cannot write (StateClear in core/mem/kv.h); the list is empty except on a sequence's
 * first step. Each rank clears by its own plan: the slot number is the scheduler's, but the state
 * size depends on the heads this rank holds, which can differ per rank (rad_arch.h
 * remainder_place). */
void Engine::clear_fresh_states() {
    for (const StateClear& c : ranks_[0]->kv.state_clears()) {
        for (auto& rk : ranks_) {
            const KVGroupPlan* gp = rk->kv.plan(c.group);
            if (!gp || !gp->stateful()) continue;
            const int64_t bytes = gp->layer_bytes_per_state();
            for (int64_t l = 0; l < gp->n_layers; ++l)
                if (void* p = rk->kv.state_ptr(c.group, (int32_t)l, c.slot))
                    rad_memset_async(p, 0, bytes, rk->ctx.stream());
        }
    }
    ranks_[0]->kv.clear_state_clears();
}

int Engine::serve(std::unique_ptr<StallWatch> watch) {
    EngineScope es(owner_, cfg_.served_model_name.c_str());
    startup_watch_ = std::move(watch);
    if (ranks_.empty() || !ranks_[0]->ctx.program()) {
        RAD_ERR("serve: start() has not run, or stopped at --debug-graph");
        return RAD_E_STATE;
    }
    embedding_ = ranks_[0]->program.pooled_buf != RAD_NULL_HANDLE;
    const bool audio_gen = ranks_[0]->program.is_audio_generator();
    const bool video_gen = ranks_[0]->program.is_video_generator();
    const bool shape_gen = ranks_[0]->program.is_shape_generator();
    const bool filter = ranks_[0]->program.is_image_filter();
    const bool restoration = ranks_[0]->program.is_restoration();
    if (restoration && ranks_.size() != 1) {
        RAD_ERR("the restoration engine requires tensor parallelism of one");
        return RAD_E_UNSUPPORTED;
    }
    const bool generator = ranks_[0]->program.is_pass_driven();
    if (ranks_[0]->program.logits_buf == RAD_NULL_HANDLE && !embedding_ && !generator) {
        RAD_ERR("the '%s' plugin declared no logits buffer (rad_declare_logits), no pooled output "
                "(rad_declare_pooled) and no generator (rad_declare_generator, "
                "rad_declare_audio_generator, rad_declare_video_generator, "
                "rad_declare_shape_generator, rad_declare_image_filter), so a step produces "
                "nothing anyone can read. An encoder-only plugin cannot serve.",
                plugins_.arch_plugin.c_str());
        return RAD_E_UNSUPPORTED;
    }
    if (generator) {
        const char* const what = audio_gen ? "audio" : video_gen ? "video"
                               : shape_gen ? "shapes" : filter ? "larger pictures"
                               : restoration ? "restorations" : "images";
        if (cfg_.kld() || cfg_.n_spec > 0) {
            RAD_ERR("the '%s' plugin makes %s: --kld and speculative decoding have no tokens to "
                    "work on", plugins_.arch_plugin.c_str(), what);
            return RAD_E_UNSUPPORTED;
        }
        for (size_t i = 1; i < ranks_.size(); ++i)
            if (ranks_[i]->program.is_audio_generator() != audio_gen ||
                ranks_[i]->program.is_video_generator() != video_gen ||
                ranks_[i]->program.is_shape_generator() != shape_gen ||
                ranks_[i]->program.is_image_filter() != filter ||
                ranks_[i]->program.is_restoration() != restoration ||
                !ranks_[i]->program.is_pass_driven()) {
                RAD_ERR("rank %zu declared a different generator from rank 0's", i);
                return RAD_E_STATE;
            }
        cfg_.prefix_cache = false;
        prefix_off_why_ = audio_gen
            ? "an audio generator: a prompt is read by its own request's frames and by nothing "
              "after them"
            : video_gen
            ? "a video generator: a prompt is read by its own request's steps and keeps no KV"
            : restoration
            ? "a restoration model: each image tile comes from the source and keeps no KV"
            : shape_gen
            ? "a shape generator: a picture is read by its own request's steps and keeps no KV"
            : filter
            ? "an image filter: a picture is read by its own request's tiles and keeps no KV"
            : "an image generator: a conditioning is read by its own request's images and by "
              "nothing after them";
        decide("--no-prefix-cache", "prefix caching off", prefix_off_why_);
    }
    if (embedding_) {
        if (cfg_.kld() || cfg_.n_spec > 0) {
            RAD_ERR("the '%s' plugin is an embedding model: it generates nothing, so --kld and "
                    "speculative decoding have nothing to work on", plugins_.arch_plugin.c_str());
            return RAD_E_UNSUPPORTED;
        }
        const Program& p0 = ranks_[0]->program;
        pooled_dim_ = p0.buffers[p0.pooled_buf].decl.shape[1];
        for (size_t i = 1; i < ranks_.size(); ++i) {
            const Program& pi = ranks_[i]->program;
            if (pi.pooled_buf == RAD_NULL_HANDLE ||
                pi.buffers[pi.pooled_buf].decl.shape[1] != pooled_dim_) {
                RAD_ERR("rank %zu declared a different pooled output from rank 0's", i);
                return RAD_E_STATE;
            }
        }
        pooled_host_ = static_cast<float*>(
            rad_dev_alloc(cfg_.max_seqs * pooled_dim_ * (int64_t)sizeof(float),
                          RAD_MEM_HOST_PINNED));
        if (!pooled_host_) {
            RAD_ERR("no pinned host memory for a step's pooled rows (%lld x %lld f32)",
                    (long long)cfg_.max_seqs, (long long)pooled_dim_);
            return RAD_E_NOMEM;
        }
        /* No prefix cache: an encoder keeps no KV, and with bidirectional attention a shared
         * prefix does not compute to the same rows. */
        cfg_.prefix_cache = false;
        prefix_off_why_ = "an embedding model: an encoder keeps no KV to reuse, and attending both "
                          "ways means a shared prefix does not compute to the same rows";
        decide("--no-prefix-cache", "prefix caching off", prefix_off_why_);
        RAD_INFO("embedding model: %lld-wide pooled vectors, one step an input, up to %lld "
                 "tokens an input", (long long)pooled_dim_, (long long)cfg_.max_tok);
    }

    /* The scheduler drives one block manager, rank 0's. Block ids are identical on every rank:
     * all carve the same block count (Engine::configure_kv caps each at the smallest rank's), even
     * where a group's share differs in bytes or is zero (rad_kv_group_zero). Only the pool base
     * differs per rank (KVPoolBinding). Check the counts, since a mismatch would make one block
     * table mean different things on different cards. */
    for (size_t i = 1; i < ranks_.size(); ++i) {
        const auto& a = ranks_[0]->kv.plans();
        const auto& c = ranks_[i]->kv.plans();
        if (a.size() != c.size()) {
            RAD_ERR("rank %zu carved %zu KV groups and rank 0 carved %zu", i, c.size(), a.size());
            return RAD_E_STATE;
        }
        for (size_t g = 0; g < a.size(); ++g) {
            if (a[g].n_blocks == c[g].n_blocks && a[g].n_states == c[g].n_states) continue;
            RAD_ERR("KV group '%s': rank 0 carved %lld blocks / %lld states, rank %zu carved "
                    "%lld / %lld. One block table serves every rank, so they must agree.",
                    a[g].name.c_str(), (long long)a[g].n_blocks, (long long)a[g].n_states,
                    i, (long long)c[g].n_blocks, (long long)c[g].n_states);
            return RAD_E_STATE;
        }
    }

    /* Back to rank 0's device before building the scheduler: the loops above left this thread on
     * the last rank's device, and the scheduler's staging buffers and event must live on rank 0,
     * whose stream it is given (spec §1). */
    RAD_TRY(rad_dev_set(ranks_[0]->device));

    kv_iface_ = std::make_unique<KVBinding<KVManager>>(&ranks_[0]->kv);
    ranks_[0]->ctx.set_kv_iface(kv_iface_.get());
    pc_iface_ = std::make_unique<PCBinding<PrefixCache>>(&ranks_[0]->prefix);
    /* The control vector's identity partitions the block cache (PCBinding::salt_id): a request
     * that runs with the projection on never adopts a block or a linear-state snapshot produced
     * without it, or the other way round. Zero with no vector loaded, and then every chain hashes
     * exactly as it did before the feature existed. */
    static_cast<PCBinding<PrefixCache>*>(pc_iface_.get())->salt_id = cvec_salt_;
    /* The restore path, installed only when the tiers are on. The scheduler calls it before the
     * admission lookup without knowing about tiers, so it is a callable rather than an include in
     * core/sched.
     *
     * Every rank restores its own shard. Rank 0's TierExec holds the policy: it allocates the
     * blocks and reports the job, and the others follow into the same block ids. A failure only
     * shortens the prefix, so no error is returned. */
    if (ranks_[0]->tierx.enabled()) {
        auto* b = static_cast<PCBinding<PrefixCache>*>(pc_iface_.get());
        /* Called inside Scheduler::step() under its lock, which makes touching the cache and rank
         * 0's manager safe; nothing here may call back into the scheduler. */
        b->restore_fn = [this, b](const Request& req, bool whole_only) -> RestoreResult {
            /* A prefix the prefill end computed comes in first (docs/DISAGG.md): what it leaves
             * in the cache is found by the restore and the lookup like anything else there. */
            if (req.parcel_in) handoff_import(req);
            const uint64_t t0 = rad_mono_ns();
            PrefixCache& pc = ranks_[0]->prefix;
            /* Room is made before anything is planned (PCBinding::restore_plan): a chain the free
             * list cannot hold would otherwise come back only as far as it reaches. One block
             * table serves every rank, so what rank 0's cache gives up is room on every rank. */
            RestoreResult res = RestoreResult::Whole;
            const std::vector<BlockHash> want = b->restore_plan(
                req, cvec_salt_for(req.sp.use_control_vector), whole_only, &res);
            if (want.empty()) return res;
            /* The whole chain in one restore. With 4-token blocks a long conversation is tens of
             * thousands of entries; batched, it is one launch per (group, layer) per staging batch
             * and one copy per run of arena slots instead of a round trip per entry. */
            std::vector<TierJob> jobs;
            jobs.reserve(want.size());
            for (const BlockHash& h : want) {
                TierJob j;
                if (!ranks_[0]->tierx.plan_promote(h, &j)) break;
                jobs.push_back(std::move(j));
            }
            /* A record still in flight ends the chain here, as a short reservation does below. */
            if (jobs.size() < want.size()) res = RestoreResult::Cut;
            if (jobs.empty()) return res;
            std::vector<char> ok(jobs.size(), 1);
            {
                std::lock_guard<std::mutex> tlk(tierx_mu_);
                for (auto& r : ranks_) {
                    std::vector<char> mine;
                    (void)r->tierx.issue_restore(jobs, r->ctx.stream(), &mine);
                    for (size_t i = 0; i < ok.size(); ++i) ok[i] = ok[i] && i < mine.size() && mine[i];
                }
                /* Back to rank 0's device: the admission continues by growing rank 0's pool. */
                if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
            }
            if (report_tier_jobs(jobs, ok, rad_mono_ns()) < 0)
                return RestoreResult::Cut;
            /* Rebind every entry that came back, not only the leading run: the tiers already
             * marked each resident at its new blocks. A job's blocks are one per entry slot. */
            const std::vector<int32_t>& cg = pc.entry_groups();
            for (size_t i = 0; i < jobs.size(); ++i) {
                TierJob& j = jobs[i];
                if (!ok[i]) { res = RestoreResult::Cut; continue; }
                const int rb = pc.rebind(j.key, j.blocks);
                if (rb != RAD_OK) {
                    /* No entry to land in: release the reserved blocks and forget the tier record,
                     * which would otherwise release them later from under their next owner. */
                    if (drain_tier_streams() < 0) return RestoreResult::Cut;
                    for (size_t k = 0; k < cg.size() && k < j.blocks.size(); ++k)
                        if (j.blocks[k] >= 0) ranks_[0]->kv.release_block(cg[k], j.blocks[k]);
                    ranks_[0]->tiers.forget(j.key);
                }
            }
            ranks_[0]->tiers.note_restore((int64_t)(rad_mono_ns() - t0));
            return res;
        };
        /* An eviction that would lose an entry waits for its copy instead. Called by the prefix
         * cache binding under the scheduler's lock when dropping already-copied entries did not
         * free enough: all waiting copies are landed now, so those entries can leave VRAM. */
        b->flush_fn = [this]() -> bool { return flush_copies(); };
    }
    /* Per-rank card, stream and program. The batch is built once and shared by pointer on the
     * host (spec §1), but its device side is staged per rank: reading another card's staging is a
     * PCIe read and unordered against the copies that fill it (see Set in batch.h). */
    std::vector<BatchBuilder::RankIO> rio;
    rio.reserve(ranks_.size());
    rank_stream_views_.assign(ranks_.size(), {});
    for (size_t r = 0; r < ranks_.size(); ++r) {
        const size_t ng = ranks_[r]->program.kv_groups.size();
        rank_stream_views_[r].resize(ng, nullptr);
        for (size_t g = 0; g < ng; ++g)
            rank_stream_views_[r][g] = ranks_[r]->kv.stream_view((int32_t)g);
    }
    for (size_t r = 0; r < ranks_.size(); ++r) {
        auto& rk = ranks_[r];
        rio.push_back({ rk->device, rk->ctx.stream(), &rk->program, rk->pools.kv().base(),
                        rank_stream_views_[r].data() });
    }
    if (filter) {
        /* As for the image generator below. */
        std::vector<gen::FilterDriver::RankIO> gio;
        for (auto& rk : ranks_) gio.push_back({ rk->device, rk->ctx.stream() });
        auto d = std::make_unique<gen::FilterDriver>();
        RAD_TRY(d->init(ranks_[0]->program, gio));
        flt_gen_ = d.get();
        gen_ = std::move(d);
        RAD_TRY(rad_dev_set(ranks_[0]->device));
    } else if (restoration) {
        auto d = std::make_unique<gen::RestorationDriver>();
        RAD_TRY(d->init(ranks_[0]->program, ranks_[0]->device, ranks_[0]->ctx.stream(),
                        rad_tools_encode_geom(plugins_)));
        restoration_ = d.get();
        gen_ = std::move(d);
    } else if (shape_gen) {
        /* As for the image generator below. */
        std::vector<gen::ShapeDriver::RankIO> gio;
        for (auto& rk : ranks_) gio.push_back({ rk->device, rk->ctx.stream() });
        auto d = std::make_unique<gen::ShapeDriver>();
        RAD_TRY(d->init(ranks_[0]->program, gio));
        shp_gen_ = d.get();
        gen_ = std::move(d);
        RAD_TRY(rad_dev_set(ranks_[0]->device));
    } else if (video_gen) {
        /* As for the image generator below; the plugin lays out each request's rows. */
        std::vector<gen::VideoDriver::RankIO> gio;
        for (auto& rk : ranks_) gio.push_back({ rk->device, rk->ctx.stream() });
        auto d = std::make_unique<gen::VideoDriver>();
        RAD_TRY(d->init(ranks_[0]->program, rad_tools_video_positions(plugins_), gio,
                        rad_tools_video_pack(plugins_), rad_tools_encode_geom(plugins_)));
        vid_gen_ = d.get();
        gen_ = std::move(d);
        RAD_TRY(rad_dev_set(ranks_[0]->device));
    } else if (audio_gen) {
        /* As for the image generator below. */
        std::vector<gen::AudioDriver::RankIO> gio;
        for (auto& rk : ranks_) gio.push_back({ rk->device, rk->ctx.stream() });
        auto d = std::make_unique<gen::AudioDriver>();
        RAD_TRY(d->init(ranks_[0]->program, kv_iface_.get(), gio));
        aud_gen_ = d.get();
        gen_ = std::move(d);
        RAD_TRY(rad_dev_set(ranks_[0]->device));
    } else if (generator) {
        /* The generator's driver replaces the scheduler, which is never initialised, so its
         * token-step staging is never allocated. */
        std::vector<gen::Driver::RankIO> gio;
        for (auto& rk : ranks_) gio.push_back({ rk->device, rk->ctx.stream() });
        auto d = std::make_unique<gen::Driver>();
        RAD_TRY(d->init(ranks_[0]->program, kv_iface_.get(), gio));
        img_gen_ = d.get();
        gen_ = std::move(d);
        RAD_TRY(rad_dev_set(ranks_[0]->device));
    } else {
        RAD_TRY(sched_.init(ranks_[0]->program, cfg_, kv_iface_.get(), pc_iface_.get(), rio, &geo_));
        sched_.set_cvec_cast(&cvec_cast_);
    }
    /* The smallest step the prefill stager overlaps. A chunk held back for other work
     * (--busy-prefill-chunk) stays at or above it; below it every routed layer reads its pooled
     * experts synchronously, which costs far more than sharing the step saves. The maximum over
     * ranks, since the step waits for the slowest. */
    {
        int64_t stage_rows = 0;
        for (auto& rk : ranks_)
            if (rk->stager.enabled()) stage_rows = std::max(stage_rows, rk->stager.min_rows());
        sched_.set_stage_rows(stage_rows);
        /* The shortest prompt a span pays for where routed experts are read from host memory: a
         * spanned step runs at the full plan, which lends the expert slab nothing, while every
         * other step runs at the span's shared level and lends it the span's extra rows. On
         * Qwen3.8-Flash-Next at TP2 (two R9700, 12 GiB host pool) the span loses to one-interval
         * steps up to 12K tokens and wins from 18K, hence eight intervals. With every expert on
         * the card there is no such cost and every lone prefill spans. */
        const int64_t span_auto = stage_rows > 0 && arena_span_rows_ > 0
                                      ? 8 * std::max<int64_t>(geo_.checkpoint_interval, 0) : 0;
        /* --prefill-span-min N says it for the deployment: where the routed pass covers the whole
         * spanned step (--prefill-span-pass step) the span pays from the second interval on. */
        sched_.set_span_min(cfg_.prefill_span_min >= 0 ? cfg_.prefill_span_min : span_auto);
    }
    RAD_TRY(ckpt_stage_open());

    for (auto& r : ranks_) r->sampler.attach_vocab(vocab_view_.get());

    if (const int xs = xstats_open(); xs < 0) return xs;

    /* Before the step loop, so no request is admitted against a half-loaded cache. */
    const bool serving = !cfg_.kld() && !cfg_.calib() && !cfg_.diagnose_mode() && !cfg_.autodiagnose_mode();
    if (serving) prefix_file_load();

    barrier_ = std::make_unique<RankBarrier>(cfg_.tp + 1);
    stopping_.store(false, std::memory_order_release);
    ranks_stopping_.store(false, std::memory_order_release);
    step_status_.store(RAD_OK, std::memory_order_release);
    loop_status_.store(RAD_OK, std::memory_order_release);
    done_.reserve((size_t)cfg_.max_seqs);

    rank_threads_.clear();
    producers_stopped_.store(false, std::memory_order_release);
    for (int i = 0; i < cfg_.tp; ++i)
        rank_threads_.emplace_back([this, i] {
            EngineScope es(owner_, cfg_.served_model_name.c_str());
            rank_loop(i);
        });
    std::atomic<bool> stepped{false};
    std::thread stepper([this, &stepped] {
        EngineScope es(owner_, cfg_.served_model_name.c_str());
        if (gen_) gen_loop(); else step_loop();
        /* Abort the barrier only after the step/gen loop has finished its last step and joined
         * all rank threads, so ranks are guaranteed parked at the release barrier rather than
         * running r.ctx.run_step() concurrently with teardown. */
        stopping_.store(true, std::memory_order_release);
        ranks_stopping_.store(true, std::memory_order_release);
        if (barrier_) barrier_->abort();
        stepped.store(true, std::memory_order_release);
    });

    if (cfg_.kld() || cfg_.calib() || cfg_.diagnose_mode() || cfg_.autodiagnose_mode()) {
        print_startup_report(RAD_OK);
        startup_watch_.reset();
    }
    int s = cfg_.autodiagnose_mode() ? run_autodiagnose()
          : cfg_.diagnose_mode()     ? run_diagnose()
          : cfg_.kld()               ? run_kld()
          : cfg_.calib()             ? run_calib()
                                     : run_server();
    startup_watch_.reset();

    /* Stop the step loop before the server's storage is destroyed: Request::sink points into it,
     * and an unfinished request still writes there (server.h). Do not abort the barrier here while
     * stepper/ranks may be mid-step; stepper aborts it once every rank is parked. */
    stopping_.store(true, std::memory_order_release);
    wake_hold();
    if (!gen_) sched_.wake();
    if (cvec_slots_) cvec_slots_->close();
    /* A step loop that does not come back holds its cards and every model waiting for them, and
     * only a restart can free them, so past five minutes the process exits as for a GPU fault. */
    for (int t = 0; !stepped.load(std::memory_order_acquire); ++t) {
        if (t == 30000)
            fatal("model %s: the step loop has not come back five minutes after it was stopped; "
                  "exiting so a restart can bring the server back", cfg_.served_model_name.c_str());
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (stepper.joinable()) stepper.join();
    for (auto& t : rank_threads_) if (t.joinable()) t.join();
    rank_threads_.clear();
    producers_stopped_.store(true, std::memory_order_release);
    xstats_close();
    /* A step-loop error takes precedence over the transport's status. */
    const int ls = loop_status_.load(std::memory_order_acquire);
    /* Only a clean stop: after an error the device or the cache may be in any state.
     * Drain all compute/copy streams, export pump, and P2P snapshots before touching host arenas. */
    if (serving && ls >= 0 && s >= 0 && drain_streams() >= 0)
        prefix_file_save();
    return ls < 0 ? ls : s;
}

/* The state slots a sequence owns, one per KV group, -1 where the group is not stateful. Read from
 * rank 0 and applied to every rank: only rank 0's KVManager tracks sequences (kv_iface_), and
 * every rank's pool has identical geometry, so a slot index means the same offset everywhere. */
bool Engine::state_slots_of(uint64_t seq, std::vector<int32_t>* out) const {
    const KVManager& kv = ranks_[0]->kv;
    out->assign((size_t)kv.n_groups(), -1);
    bool any = false;
    for (int32_t g = 0; g < kv.n_groups(); ++g) {
        const KVGroupPlan* p = kv.plan(g);
        if (!p || !p->stateful()) continue;
        const int32_t s = kv.state_slot(seq, g);
        if (s < 0) return false;      /* the sequence is gone, or holds no state to copy */
        (*out)[(size_t)g] = s;
        any = true;
    }
    /* A window snapshot is a snapshot with no state slots (KVManager::has_window_snapshot). */
    return any || (kv.has_window_snapshot() && kv.has_sequence(seq));
}

/* ----------------------------------------------------------- control vectors & status */
int Engine::cvec_acquire(const std::string& name, CvecSlots::Lease* out, std::string* err) {
    if (!cvec_slots_) {
        if (err) *err = "this deployment has no control-vector slots";
        return RAD_E_UNSUPPORTED;
    }
    return cvec_slots_->acquire(name, out, err);
}

/* One rank at a time, each on a stream of its own, as lora_copy. The host copies a park keeps of
 * the table no longer describe it once it is written, so they are dropped on both sides of the
 * write. Only RAD_OK or RAD_E_DEVICE: a failure may leave the block part written. */
int Engine::cvec_copy(int slot, const std::vector<float>& rows, std::string* err) {
    const int64_t bytes = (int64_t)rows.size() * (int64_t)sizeof(float);
    for (const auto& r : ranks_) {
        const size_t ri = (size_t)r->index;
        const float* dir = ri < cvec_views_.size() ? cvec_views_[ri].dir : nullptr;
        if (!dir || rad_dev_set(r->device) < 0) {
            *err = fmt("rank %zu: no control-vector table to write", ri);
            return RAD_E_DEVICE;
        }
        float* dst = const_cast<float*>(dir) + (size_t)slot * rows.size();
        RadStream st{};
        if (rad_stream_create(&st, 0) < 0) {
            *err = fmt("rank %zu: no copy stream", ri);
            return RAD_E_DEVICE;
        }
        dev_page_invalidate(dst, bytes);
        int rc = rad_memcpy_async(dst, rows.data(), bytes, st);
        const int sy = rad_stream_sync(st);
        rad_stream_destroy(st);
        dev_page_invalidate(dst, bytes);
        if (rc < 0 || sy < 0) {
            *err = fmt("rank %zu: the copy into control-vector slot %d failed: %s", ri, slot,
                       rad_dev_last_error());
            return RAD_E_DEVICE;
        }
    }
    std::copy(rows.begin(), rows.end(), cvec_.dir.begin() + (size_t)slot * rows.size());
    return RAD_OK;
}

int Engine::cvec_write(int slot, const std::vector<float>& rows, std::string* err) {
    /* A step loop that is parked, or resting for a park, sleeps and would never run the copy; a
     * parked model's memory is off the card too. One that is stopping may not pass another step. */
    if (parked() || hold_req_.load(std::memory_order_acquire)) {
        *err = "the model is parked or parking; retry once a request has woken it";
        return RAD_E_STATE;
    }
    if (stopping() || !serving()) {
        *err = "the engine is not serving; nothing was written";
        return RAD_E_STATE;
    }
    bool touched = false;
    const int rc = run_quiet([&]() -> int {
        touched = true;
        return cvec_copy(slot, rows, err);
    });
    if (rc < 0 && !touched) {
        *err = "the engine is stopping or its device fence failed; nothing was written";
        return RAD_E_STATE;
    }
    return rc;
}

std::string Engine::cvec_list_json() const {
    if (!cvec_slots_) return "{}";
    Json o = Json::parse(cvec_slots_->json());
    o["default"] = cvec_default_.load();
    return o.dump();
}

int Engine::cvec_upload_bytes(const std::string& name, std::vector<uint8_t> bytes,
                              const CvecTune& tune, std::string* err) {
    if (!cvec_slots_) { *err = "this deployment has no control-vector slots"; return RAD_E_UNSUPPORTED; }
    ControlVector cv;
    RAD_TRY(control_vector_load_bytes(std::move(bytes), "upload '" + name + "'",
                                      cvec_slots_->arch(), cvec_slots_->n_embd(),
                                      cvec_slots_->n_layers(), &cv, err, tune));
    const int rc = cvec_slots_->install(name, cv, cvec_writer(), err);
    if (rc == RAD_OK)
        RAD_INFO("control vectors: '%s' uploaded (%s): layers %d..%d, strength %.3f", name.c_str(),
                 control_vector_mode_name(cv.mode), cv.first, cv.last, (double)cv.user_scale);
    return rc;
}

int Engine::cvec_upload_path(const std::string& name, const std::string& path,
                             const CvecTune& tune, std::string* err) {
    if (!cvec_slots_) { *err = "this deployment has no control-vector slots"; return RAD_E_UNSUPPORTED; }
    ControlVector cv;
    RAD_TRY(control_vector_load_upload(path, cvec_slots_->arch(), cvec_slots_->n_embd(),
                                       cvec_slots_->n_layers(), &cv, err, tune));
    const int rc = cvec_slots_->install(name, cv, cvec_writer(), err);
    if (rc == RAD_OK)
        RAD_INFO("control vectors: '%s' loaded from %s (%s): layers %d..%d, strength %.3f",
                 name.c_str(), path.c_str(), control_vector_mode_name(cv.mode),
                 cv.first, cv.last, (double)cv.user_scale);
    return rc;
}

int Engine::cvec_retune(const std::string& name, const CvecTune& tune, std::string* err) {
    if (!cvec_slots_) { *err = "this deployment has no control-vector slots"; return RAD_E_UNSUPPORTED; }
    const int rc = cvec_slots_->retune(name, tune, cvec_writer(), err);
    if (rc == RAD_OK) RAD_INFO("control vectors: '%s' re-tuned", name.c_str());
    return rc;
}

int Engine::cvec_remove(const std::string& name, std::string* err) {
    if (!cvec_slots_) { *err = "this deployment has no control-vector slots"; return RAD_E_UNSUPPORTED; }
    const int rc = cvec_slots_->remove(name, err, &cvec_default_);
    if (rc == RAD_OK) RAD_INFO("control vectors: '%s' deleted", name.c_str());
    return rc;
}

/* The control vector, for /stats and /server_info. `available` is
 * what a client should test before sending the field: without a loaded vector a request that asks
 * for it is refused, so a UI can hide the control rather than offer a switch that fails. */
std::string Engine::cvec_json() const {
    Json o;
    o["available"] = cvec_.loaded();
    o["default"]   = cvec_default_.load();
    if (cvec_.loaded()) {
        /* The family the file was validated against, not a label the UI supplies: this is the same
         * `meta_.arch_id` the loader compared against the file's own model_hint. */
        o["arch"]    = meta_.arch_id ? meta_.arch_id : "";
        o["first"]   = cvec_.first;
        o["last"]    = cvec_.last;
        o["n_embd"]  = cvec_.n_embd;
        o["n_layers"] = cvec_.n_layers;
        o["scale"]   = cvec_.user_scale;
        o["file"]    = cvec_.path;
        CvecMode mode = cvec_.mode;
        if (cvec_slots_) {
            /* The range, strength and file are the default slot's; zero and "" while it holds
             * nothing, so the keys a client reads are always there. */
            o["first"] = 0;
            o["last"] = 0;
            o["scale"] = 0.0;
            o["file"] = "";
            o["slots"] = cvec_slots_->size();
            o["default_name"] = kCvecDefaultSlot;
            mode = CvecMode::Project;
            int first = 0, last = 0;
            float strength = 0.0f;
            std::string source;
            if (cvec_slots_->info(kCvecDefaultSlot, &first, &last, &strength, &source, &mode)) {
                o["first"] = first;
                o["last"] = last;
                o["scale"] = strength;
                o["file"] = source;
            }
        }
        o["mode"]    = control_vector_mode_name(mode);
        auto steer_mode_name = [](int32_t m) -> const char* {
            switch (m) {
                case RAD_STEER_NORM_PRESERVING:   return "norm_preserving";
                case RAD_STEER_CLAMPED_NORM_PROJ:
                case RAD_STEER_CLAMPED_NORM_COS:  return "clamped_norm_preserving";
                case RAD_STEER_GEODESIC_COS:      return "geodesic_cosine_clamp";
                default:                          return "additive";
            }
        };
        if (cvec_.is_cast()) {
            Json cj;
            cj["router_layer"] = cvec_.cast_router_layer;
            cj["n_routes"]     = cvec_.cast_n_routes;
            cj["n_experts"]    = cvec_.cast_n_experts;
            cj["think_after"]  = cvec_.cast_think_after;
            cj["min_margin"]   = cvec_.cast_min_margin;
            cj["ood_rank"]     = cvec_.cast_ood_rank;
            cj["ood_max_dist"] = cvec_.cast_ood_max_dist;
            cj["ood_whiten_mode"] = cvec_.cast_ood_whiten_mode == 2 ? "diag_mahalanobis"
                                  : cvec_.cast_ood_whiten_mode == 1 ? "diag_inv_std"
                                                                    : "none";
            if (!cvec_.cast_expert_mode.empty()) {
                Json em = Json::array();
                for (int32_t m : cvec_.cast_expert_mode) em.push_back(steer_mode_name(m));
                cj["expert_inject_mode"] = std::move(em);
            }
            o["cast"] = std::move(cj);
        }
        if (cvec_.has_token_gates()) {
            Json tg;
            tg["gate_layer"]  = cvec_.tgate_gate_layer;
            tg["layer_range"] = Json::array({ cvec_.tgate_first, cvec_.tgate_last });
            tg["n_gates"]     = cvec_.tgate_n_gates;
            tg["scale"]       = cvec_.tgate_scale;
            tg["gate_names"]  = cvec_.tgate_names;
            tg["has_pid"]     = cvec_.tgate_has_pid != 0;
            Json gs = Json::array();
            for (int64_t g = 0; g < cvec_.tgate_n_gates; ++g) {
                Json gj;
                gj["name"] = (size_t) g < cvec_.tgate_names.size() ? cvec_.tgate_names[(size_t) g] : "";
                gj["gate_layer"] = (size_t) g < cvec_.tgate_gate_layers.size()
                                       ? cvec_.tgate_gate_layers[(size_t) g]
                                       : cvec_.tgate_gate_layer;
                const int32_t gf = (size_t) g < cvec_.tgate_gate_first.size()
                                       ? cvec_.tgate_gate_first[(size_t) g] : cvec_.tgate_first;
                const int32_t gl = (size_t) g < cvec_.tgate_gate_last.size()
                                       ? cvec_.tgate_gate_last[(size_t) g] : cvec_.tgate_last;
                gj["layer_range"] = Json::array({ gf, gl });
                const int32_t sm = (size_t) g < cvec_.tgate_steer_mode.size()
                                       ? cvec_.tgate_steer_mode[(size_t) g] : RAD_STEER_ADDITIVE;
                gj["inject_mode"] = steer_mode_name(sm);
                if (cvec_.tgate_has_pid != 0 && (size_t) (g * 5 + 4) < cvec_.tgate_pid_cfg.size()) {
                    gj["pid"] = {
                        {"kp",    cvec_.tgate_pid_cfg[(size_t) (g * 5 + 0)]},
                        {"ki",    cvec_.tgate_pid_cfg[(size_t) (g * 5 + 1)]},
                        {"kd",    cvec_.tgate_pid_cfg[(size_t) (g * 5 + 2)]},
                        {"gamma", cvec_.tgate_pid_cfg[(size_t) (g * 5 + 3)]},
                        {"i_max", cvec_.tgate_pid_cfg[(size_t) (g * 5 + 4)]}
                    };
                }
                gs.push_back(std::move(gj));
            }
            tg["gates"] = std::move(gs);
            o["token_gates"] = std::move(tg);
        }
        if (cvec_.has_think_exit()) {
            Json te;
            te["enabled"]               = cvec_.cast_think_exit.enabled;
            te["min_think_tokens"]      = cvec_.cast_think_exit.min_think_tokens;
            te["max_think_tokens"]      = cvec_.cast_think_exit.max_think_tokens;
            te["reserve_output_tokens"] = cvec_.cast_think_exit.reserve_output_tokens;
            te["ramp_tokens"]           = cvec_.cast_think_exit.ramp_tokens;
            te["bias_start"]            = cvec_.cast_think_exit.bias_start;
            te["bias_max"]              = cvec_.cast_think_exit.bias_max;
            o["think_exit"] = std::move(te);
        }
    }
    return o.dump();
}

/* The engine's part of /server_info: model, cards, KV, drafting and wire, for a running process.
 * The server holds only interfaces, so the engine renders this object and the server splices it in
 * verbatim. */
std::string Engine::engine_info() const {
    Json e;
    e["arch"]        = meta_.arch_id ? meta_.arch_id : "";
    e["quant"]       = meta_.quant ? meta_.quant : "";
    e["n_layers"]    = meta_.n_layers;
    e["n_embd"]      = meta_.n_embd;
    e["n_vocab"]     = meta_.n_vocab;
    e["n_ctx_train"] = meta_.n_ctx_train;
    e["container"]   = cfg_.model;

    e["tensor_parallel"]        = cfg_.tp;
    e["tp_wire"]                = cfg_.tp > 1 ? (cfg_.tp_wire_exact ? "exact" : "wht6") : "n/a";
    e["tp_wire_min_kb"]         = cfg_.tp_wire_exact ? 0 : cfg_.tp_wire_min_kb;
    e["tp_attn_split"]          = cfg_.tp_attn_rows ? "rows" : "heads";
    e["weight_prefetch"]        = cfg_.weight_prefetch;
    e["max_num_batched_tokens"] = cfg_.max_tok;
    e["placement"]              = cfg_.placement;
    /* Each lookup table's requested and resolved placement. */
    e["embedding_placement"]    = { { "asked", table_placement_name(cfg_.embedding_placement) },
                                    { "resolved", table_placement_name(cfg_.embedding_resolved) } };
    e["ngram_placement"]        = { { "asked", table_placement_name(cfg_.ngram_placement) },
                                    { "resolved", table_placement_name(cfg_.ngram_resolved) } };
    e["vision_tower_placement"] = { { "asked", table_placement_name(cfg_.tower_placement) },
                                    { "resolved", table_placement_name(cfg_.tower_resolved) } };
    e["prefix_cache"]           = cfg_.prefix_cache;
    e["control_vector"]         = Json::parse(cvec_json());
    e["checkpoint_slots"]       = cfg_.checkpoint_slots;
    e["deterministic"]          = cfg_.deterministic;

    Json devs = Json::array();
    for (const auto& r : ranks_) {
        RadDeviceProps p{};
        if (rad_dev_props(r->device, &p) < 0) continue;
        Json d;
        d["rank"]       = r->index;
        d["device"]     = r->device;
        d["name"]       = p.name;
        d["arch"]       = p.arch;
        d["vram_bytes"] = p.vram_bytes;
        d["vram_free"]  = p.vram_free;
        devs.push_back(std::move(d));
    }
    e["devices"] = std::move(devs);

    /* Rank 0's; every rank declares the same graph (see the miss report in
     * engine_bringup.cpp). */
    const Program& p0 = ranks_[0]->program;
    e["ops"]     = (int64_t)p0.ops.size() - 1;
    e["weights"] = (int64_t)p0.weights.size() - 1;

    Json kvs = Json::array();
    const KVManager& kv = ranks_[0]->kv;
    for (int32_t g = 0; g < kv.n_groups(); ++g) {
        const KVGroupPlan* pl = kv.plan(g);
        /* Skip group 0, the sentinel that makes handle 0 mean "none". */
        if (!pl || pl->name.empty() || pl->n_layers <= 0) continue;
        Json k;
        k["name"]     = pl->name;
        k["kind"]     = kv_kind_name(pl->kind);
        k["n_layers"] = pl->n_layers;
        k["bytes"]    = pl->pool_bytes;
        if (pl->paged()) {
            k["block_size"] = pl->block_size;
            k["blocks"]     = pl->n_blocks;
            k["tokens"]     = pl->n_blocks * pl->block_size;
        } else {
            k["states"] = pl->n_seq_states();
        }
        kvs.push_back(std::move(k));
    }
    e["kv_groups"] = std::move(kvs);

    Json sp;
    if (drafter_.kind == RAD_DRAFT_NONE) {
        sp["enabled"] = false;
    } else {
        sp["enabled"] = true;
        sp["drafter"] = drafter_name_;
        sp["kind"]    = drafter_.kind == RAD_DRAFT_BLOCK ? "block" : "serial";
        sp["depth"]   = drafter_.depth;
    }
    e["speculation"] = std::move(sp);
    /* --expert-stats: where the counts are, for a client that reads them. */
    if (xstats_) e["expert_stats"] = { { "file", xstats_->path() }, { "interval_s", 30 } };
    return e.dump();
}

/* ================================================================== sampling defaults */
/* The sampler for a request that sends no sampler settings. Parsing and range checks live in
 * core/gen_config.h; this is the precedence order and the container lookup:
 *
 *   --temp / --top-k / --top-p / --min-p    an operator overriding, field by field, and last
 *   --generation-config PATH                a generation_config.json named outright
 *   <model>.generation.json                 one placed beside the container
 *   the model's `generation.*` metadata     generation_config.json, as the container or the
 *                                          checkpoint carries it
 *   SamplingParams' own defaults            the untruncated floor
 *
 * The flags override field by field. Of the file sources, the first that states anything is used
 * whole, never blended with a lower one.
 *
 * `stated` and `source`, when given, receive what the source in force read and its name ("" for
 * none), which gen_sampling_sources turns into a reason per field. */

SamplingParams resolve_sampling_defaults(const RadModelMeta& meta, bool container,
                                         const Config& cfg, GenSampling* stated,
                                         std::string* source) {
    GenSampling g;
    std::string src;

    if (!cfg.generation_config.empty() &&
        gen_sampling_from_file(cfg.generation_config, /*required=*/true, &g))
        src = cfg.generation_config;

    if (!g.any()) {
        const std::string side = gen_sidecar_path(cfg.model);
        if (gen_sampling_from_file(side, /*required=*/false, &g)) src = side;
    }
    if (!g.any()) {
        auto get = [&meta](const char* field) {
            return rad_meta_gets(&meta, (std::string("generation.") + field).c_str(), nullptr);
        };
        /* Its fields by top-level name, so the ones the sampler does not read are named. */
        std::vector<std::string> fields;
        for (int i = 0; i < meta.n_kv; ++i) {
            const char* k = meta.kv_key[i];
            if (std::strncmp(k, "generation.", 11) != 0) continue;
            const std::string f(k + 11, std::strcspn(k + 11, "."));
            if (std::find(fields.begin(), fields.end(), f) == fields.end()) fields.push_back(f);
        }
        if (gen_sampling_from_kv(get, &g, &fields))
            src = container ? "the container" : "the checkpoint";
    }

    SamplingParams sp = g.onto(SamplingParams{});

    std::string over;
    if (cfg.sample_temp  >= 0.0f) { sp.temp  = cfg.sample_temp;  over += " --temp"; }
    if (cfg.sample_top_p >= 0.0f) { sp.top_p = cfg.sample_top_p; over += " --top-p"; }
    if (cfg.sample_min_p >= 0.0f) { sp.min_p = cfg.sample_min_p; over += " --min-p"; }
    if (cfg.sample_top_k >= 0)    { sp.top_k = cfg.sample_top_k; over += " --top-k"; }

    /* The remaining fields have no file source (generation_config.json supplies only the four
     * above): SamplingParams' defaults unless a flag sets them; request_overrides() logs those. */
    if (cfg.sample_typical_p)          sp.typical_p          = *cfg.sample_typical_p;
    if (cfg.sample_rep_penalty)        sp.rep_penalty        = *cfg.sample_rep_penalty;
    if (cfg.sample_pres_penalty)       sp.pres_penalty       = *cfg.sample_pres_penalty;
    if (cfg.sample_freq_penalty)       sp.freq_penalty       = *cfg.sample_freq_penalty;
    if (cfg.sample_penalty_last_n)     sp.penalty_last_n     = *cfg.sample_penalty_last_n;
    if (cfg.sample_dry_multiplier)     sp.dry_multiplier     = *cfg.sample_dry_multiplier;
    if (cfg.sample_dry_base)           sp.dry_base           = *cfg.sample_dry_base;
    if (cfg.sample_dry_allowed_length) sp.dry_allowed_length = *cfg.sample_dry_allowed_length;
    if (cfg.sample_dry_penalty_last_n) sp.dry_penalty_last_n = *cfg.sample_dry_penalty_last_n;
    if (cfg.sample_dry_seq_breakers)   sp.dry_seq_breakers   = *cfg.sample_dry_seq_breakers;
    if (cfg.sample_xtc_probability)    sp.xtc_probability    = *cfg.sample_xtc_probability;
    if (cfg.sample_xtc_threshold)      sp.xtc_threshold      = *cfg.sample_xtc_threshold;

    const std::string from = src.empty() ? (over.empty() ? "nothing stated it" : "the command line")
                                         : src;
    if (stated) *stated = g;
    if (source) *source = src;
    RAD_INFO("sampling defaults for requests that send none: %s (from %s%s%s)",
             GenSampling::describe(sp).c_str(), from.c_str(),
             over.empty() || src.empty() ? "" : ", overridden by", over.c_str());
    if (src.empty() && over.empty())
        RAD_WARN("this checkpoint states no sampling of its own and none was given, so a request "
                 "that sends no sampler fields is served with the whole vocabulary live at "
                 "temperature 1 -- which ends a reply early often enough to notice. Pass "
                 "--generation-config, or put the checkpoint's generation_config.json beside the "
                 "container as %s.", gen_sidecar_path(cfg.model).c_str());
    return sp;
}

/* "presence_penalty 1.5, max_tokens auto, ...": every request default or bound the command line
 * changed, in the request's field names; "" if none. Excludes the four fields
 * resolve_sampling_defaults reports. */
std::string request_overrides(const Config& c) {
    std::string out;
    auto add = [&out](const std::string& s) { out += (out.empty() ? "" : ", ") + s; };
    char b[64];
    auto f = [&](const char* k, const std::optional<float>& v) {
        if (v) { snprintf(b, sizeof b, "%s %g", k, (double)*v); add(b); }
    };
    auto i = [&](const char* k, const std::optional<int>& v) {
        if (v) add(std::string(k) + " " + std::to_string(*v));
    };
    f("typical_p", c.sample_typical_p);
    f("presence_penalty", c.sample_pres_penalty);
    f("frequency_penalty", c.sample_freq_penalty);
    f("repetition_penalty", c.sample_rep_penalty);
    i("repeat_last_n", c.sample_penalty_last_n);
    f("dry_multiplier", c.sample_dry_multiplier);
    f("dry_base", c.sample_dry_base);
    i("dry_allowed_length", c.sample_dry_allowed_length);
    i("dry_penalty_last_n", c.sample_dry_penalty_last_n);
    if (c.sample_dry_seq_breakers)
        add("dry_sequence_breakers " + std::to_string(c.sample_dry_seq_breakers->size()) +
            " strings");
    f("xtc_probability", c.sample_xtc_probability);
    f("xtc_threshold", c.sample_xtc_threshold);
    if (c.default_max_tokens == 0) add("max_tokens auto");
    else if (c.default_max_tokens > 0) add("max_tokens " + std::to_string(c.default_max_tokens));
    if (c.max_tokens_cap > 0) add("max_tokens capped at " + std::to_string(c.max_tokens_cap));
    if (c.max_n > 0) add("n up to " + std::to_string(c.max_n));
    if (c.max_stop_strings != 64 || c.max_stop_bytes != 4096)
        add("stop up to " + std::to_string(c.max_stop_strings) + " strings of " +
            std::to_string(c.max_stop_bytes) + " bytes");
    for (const auto& [k, v] : c.chat_template_kwargs) add("template " + k + "=" + v);
    if (c.reasoning_format != "auto") add("reasoning_format " + c.reasoning_format);
    if (c.thinking_token_budget >= 0)
        add("thinking_token_budget " + std::to_string(c.thinking_token_budget));
    return out;
}

SamplingParams Engine::sampling_defaults() const {
    return resolve_sampling_defaults(meta_, file_ != nullptr, cfg_);
}

/* A token the model's chat format writes as one of its call delimiters is a call boundary, not a
 * turn's: a reply that closes a call with it must be able to write the next call and text after
 * it. A checkpoint that also lists the token in generation_config.json's eos ids would end every
 * tool-calling turn there, so the id leaves the vocabulary's end-of-generation set. This runs
 * once the vocabulary and the plugins are both loaded (the reply format can be the architecture
 * plugin's) and before anything reads the set: the scheduler and the cards' step state, which cut
 * accepted drafts at it, the grammar index and the reply parser's terminators. */
int Engine::demote_call_delimiters() {
    if (!vocab_own_ || vocab_own_->chat_template().empty()) return RAD_OK;
    const std::vector<int32_t> dropped = vocab_own_->drop_named_eog(
        server::ChatTemplateBridge::eog_call_markers(*vocab_own_,
                                                     rad_tools_chat_format(plugins_, meta_)));
    if (dropped.empty()) return RAD_OK;
    for (int32_t id : dropped)
        RAD_WARN("vocab: token %d \"%s\" is listed as end-of-generation by the checkpoint's "
                 "generation_config.json and is one of this model's tool-call delimiters; a turn "
                 "does not end on it", id, vocab_->text(id).c_str());
    return build_vocab_view();
}

}  /* namespace rad */
