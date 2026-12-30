/* xprefetch.cpp -- the expert prefetch's host half: Ctx::xp_*. See xprefetch.h for what it does. */
#include "ctx.h"
#include "xp_state.h"
#include "rad_internal.h"

#include <algorithm>
#include <chrono>
#include <cpuid.h>
#include <cstring>
#include <immintrin.h>
#include <x86intrin.h>   // Clang keeps MONITORX/MWAITX here, not in immintrin.h
#include <pthread.h>

#if !(defined(RAD_HAVE_HIP) && RAD_HAVE_HIP)
/* A build without HIP has no kernels to launch: rad_xp_supported is 0 there, so nothing calls these. */
extern "C" int rad_xp_logits_launch(const uint16_t*, const uint16_t*, float*, uint32_t, uint32_t, uint32_t, void*) {
    return -1;
}
extern "C" int rad_xp_plan_launch(const float*, uint32_t, uint32_t, uint32_t, void** const*, const int32_t*,
                                  const int32_t*, rad::XpPools, uint64_t, uint64_t, rad::XpRec*, int32_t*,
                                  rad::XpBox*, uint32_t, rad::XpStats*, int, const float*, void*) {
    return -1;
}
extern "C" int rad_xp_logits_f32_launch(const uint16_t*, const float*, float*, uint32_t, uint32_t, uint32_t, void*) {
    return -1;
}
extern "C" int rad_xp_step_launch(const rad::XpRec*, const int32_t*, const rad::XpRec*, const int32_t*,
                                  const uint32_t*, uint32_t, void*) {
    return -1;
}
#endif

namespace rad {

namespace {

/* A pool class wider than this holds whole tables (the token embedding read in place), not experts. */
constexpr uint64_t kXpMaxUnit = (uint64_t)64 << 20;
/* Lists the queue may be behind before a request is dropped. Nothing else throttles a lagging
 * queue: its copies would land too late anyway, and an ever-growing queue would end up polling
 * marks already returned to the pool. */
constexpr int64_t kXpBehind = 3;
/* Dispatches after a dropped request's mark before its signal may be reused; far more than the
 * pass that completes it. */
constexpr int64_t kXpMarkHold = 4096;
/* Payoff, on one rank (the engine opens no prefetch over several: engine_bringup.cpp). A used copy
 * saves link time under the GEMM; an unused one costs link time the GEMMs wanted, and the
 * prediction always costs a little. On Qwen3.8-Flash-Next at --tp 1 break-even is near a quarter
 * of copies used (half were, and decode was 3.6% faster). Every kXpWindow predictions the share
 * used over the last window is judged; below kXpMinUse the prefetch rests for kXpRest passes. A
 * window with fewer than kXpMinJudged copies is not judged on its share, which one sequence with
 * few misses never reaches.
 *
 * The stream costs even when it copies nothing: each routed layer parks a barrier on it until the
 * router runs, and the firmware time-slices a pipe between its queues, so a compute queue sharing
 * the prefetch's pipe starts every dispatch later behind the parked barrier. Which pipe each
 * queue gets varies from one start to the next. Qwen4-35B-A3B at --tp 1 keeps nearly every expert
 * on the card and planned 14 copies in 3700 dispatches; its decode was 4-5% slower with the
 * prefetch than without on a start with the queues on separate pipes, and 40% slower on a start
 * that shared one (each small kernel of a routed layer took ~50 us in place of ~8). So a window
 * that used fewer than kXpMinUsed copies rests too, whatever its share: at roughly 100 us of link
 * time a used copy saves, that many pays for a window of passes on separate pipes. A window that
 * passes the share test has used at least kXpMinUse * kXpMinJudged (154), so this rests only
 * windows the share test never judged. */
constexpr int64_t  kXpWindow    = 2048;
constexpr double   kXpMinUse    = 0.30;
constexpr uint32_t kXpMinJudged = 512;
constexpr uint32_t kXpMinUsed   = 128;
static_assert(kXpMinUsed <= (uint32_t)(kXpMinUse * kXpMinJudged), "would rest a window the share test passes");
constexpr int64_t  kXpRest      = 8192;
/* The serving thread's waits read the clock once every this many pauses (plus one, a mask): a
 * clock read is a system call on a host whose clocksource is not the TSC (HPET, ~1-2 us), which
 * read on every pause kept two cores in the kernel through every wait, while a timeout of 100 ms
 * or 5 s needs no finer look than ~1024 pauses (tens of microseconds). */
constexpr uint32_t kXpSpinsPerLook = 1023;
/* With MONITORX the thread sleeps until a store reaches the watched line (the plan kernel's write
 * over the link invalidates it) or this many TSC cycles pass (~25 us), and reads the clock once
 * every kXpNapsPerLook + 1 naps (a few ms). */
constexpr uint32_t kXpNapCycles   = 100000;
constexpr uint32_t kXpNapsPerLook = 63;

/* AMD's MONITORX/MWAITX run at user level (CPUID 0x80000001 ECX bit 29). */
bool xp_have_mwaitx() {
    static const bool have = [] {
        unsigned a, b, c, d;
        return __get_cpuid(0x80000001u, &a, &b, &c, &d) && ((c >> 29) & 1u);
    }();
    return have;
}

__attribute__((target("mwaitx"))) void xp_arm(const volatile void* line) {
    _mm_monitorx(const_cast<void*>(line), 0, 0);
}

__attribute__((target("mwaitx"))) void xp_nap() {
    _mm_mwaitx(2 /* timer on */, 0, kXpNapCycles);
}

/* Intel's user-level wait (WAITPKG: CPUID leaf 7 subleaf 0 ECX bit 5). */
bool xp_have_waitpkg() {
    static const bool have = [] {
        unsigned a, b, c, d;
        return __get_cpuid_count(7, 0, &a, &b, &c, &d) && ((c >> 5) & 1u);
    }();
    return have;
}

__attribute__((target("waitpkg"))) void xp_arm_u(const volatile void* line) {
    _umonitor(const_cast<void*>(line));
}

__attribute__((target("waitpkg"))) void xp_nap_u() {
    (void)_umwait(0, __rdtsc() + kXpNapCycles);
}

/* Waits until done() holds, `line` being where the awaited store lands. False once `limit` passed
 * or *stop was set first. A mailbox is waited on for as long as the host runs ahead of the GPU, a
 * pass or more: spinning on pause kept a core busy through all of it. */
template <class Done>
bool xp_wait(const volatile void* line, Done done, std::chrono::steady_clock::duration limit,
             const std::atomic<bool>* stop) {
    if (done()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const int nap = xp_have_mwaitx() ? 1 : xp_have_waitpkg() ? 2 : 0;
    const uint32_t mask = nap ? kXpNapsPerLook : kXpSpinsPerLook;
    for (uint32_t k = 1;; ++k) {
        if (nap) {
            if (nap == 1) xp_arm(line); else xp_arm_u(line);
            if (done()) return true;
            if (nap == 1) xp_nap(); else xp_nap_u();
        } else {
            _mm_pause();
        }
        if (done()) return true;
        if ((k & mask) == 0 && ((stop && stop->load(std::memory_order_relaxed)) ||
                                std::chrono::steady_clock::now() - t0 > limit))
            return false;
    }
}

}  // namespace

void Ctx::xp_free(XpState& x) {
    if (x.stream) rad_stream_sync(x.stream);
    if (x.ring) rad_dev_free_uncached(x.ring);
    for (void* p : {(void*)x.rec, (void*)x.nrec, (void*)x.stats, (void*)x.logits, (void*)x.maps,
                    (void*)x.places})
        if (p) rad_dev_free(p, RAD_MEM_DEVICE);
    for (void* p : {(void*)x.box, (void*)x.done, (void*)x.stats_h})
        if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
    if (x.tail) rad_event_destroy(x.tail);
    if (x.sync) rad_event_destroy(x.sync);
    if (x.stream) rad_stream_destroy(x.stream);
}

/* At bringup, after placement has made its pinned pools: allocates everything, or nothing and logs
 * why the prefetch is off. */
void Ctx::xp_open(const uint64_t* lo, const uint64_t* hi, const uint64_t* stride, int n) {
    if (xp_ || device_is_host() || route_.empty()) return;
    if (!rad_xp_supported(device_)) {
        RAD_INFO("rank %d: expert prefetch off: the device backend has no DMA engine to spare for it",
                 rank_);
        return;
    }
    auto x = std::make_unique<XpState>();
    x->device = device_;
    for (int i = 0; i < n && x->pools.n < kXpMaxPools; ++i) {
        if (stride[i] == 0 || stride[i] > kXpMaxUnit || hi[i] < lo[i]) continue;
        x->pools.lo[x->pools.n] = lo[i];
        x->pools.hi[x->pools.n] = hi[i];
        x->pools.stride[x->pools.n] = stride[i];
        x->slot = std::max(x->slot, stride[i]);
        ++x->pools.n;
    }
    if (x->pools.n == 0) return;
    const int64_t nl = (int64_t)route_.size();
    const int64_t ring = (int64_t)(kXpGroups * kXpSlots * x->slot);
    if (rad_dev_set(device_) < 0) return;
    x->ring   = (char*)rad_dev_alloc_uncached(ring);
    x->rec    = (XpRec*)rad_dev_alloc((int64_t)sizeof(XpRec) * kXpGroups * kXpSlots, RAD_MEM_DEVICE);
    x->nrec   = (int32_t*)rad_dev_alloc(4 * kXpGroups, RAD_MEM_DEVICE);
    x->stats  = (XpStats*)rad_dev_alloc((int64_t)sizeof(XpStats), RAD_MEM_DEVICE);
    x->logits = (float*)rad_dev_alloc(4 * (int64_t)kXpGroups * kXpMaxRows * kXpMaxNe, RAD_MEM_DEVICE);
    x->maps   = (void**)rad_dev_alloc(nl * kXpMaxNe * kXpEnts * (int64_t)sizeof(void*), RAD_MEM_DEVICE);
    x->places = (int32_t*)rad_dev_alloc(nl * kXpMaxNe * 4, RAD_MEM_DEVICE);
    x->box    = (XpBox*)rad_dev_alloc((int64_t)sizeof(XpBox) * kXpGroups, RAD_MEM_HOST_PINNED);
    x->done   = (uint32_t*)rad_dev_alloc(4 * kXpGroups, RAD_MEM_HOST_PINNED);
    x->stats_h = (XpStats*)rad_dev_alloc((int64_t)sizeof(XpStats), RAD_MEM_HOST_PINNED);
    bool ok = x->ring && x->rec && x->nrec && x->stats && x->logits && x->maps && x->places && x->box &&
              x->done && x->stats_h && rad_xp_stream_create(&x->stream) >= 0 &&
              rad_event_create_local(&x->tail) >= 0 && rad_event_create_local(&x->sync) >= 0;
    if (ok) {
        bool enqueued = false;
        if (rad_memset_async(x->nrec, 0, 4 * kXpGroups, stream_) >= 0) {
            enqueued = true;
            ok = rad_memset_async(x->stats, 0, sizeof(XpStats), stream_) >= 0;
        } else {
            ok = false;
        }
        if (enqueued && rad_stream_sync(stream_) < 0)
            fatal("rank %d: compute stream did not drain during expert prefetch init; refusing to "
                  "free its buffers", rank_);
    }
    if (!ok) {
        const char* why = rad_dev_last_error();
        RAD_WARN("rank %d: expert prefetch off: %s", rank_, why && *why ? why : "no memory for it");
        xp_free(*x);
        return;
    }
    std::memset((void*)x->box, 0, sizeof(XpBox) * kXpGroups);
    std::memset(x->done, 0, 4 * kXpGroups);
    x->layers.resize((size_t)nl);
    XpState* xs = x.get();
    x->thr = std::thread([this, xs] { xp_serve(*xs); });
    RAD_INFO("rank %d: expert prefetch on: %d copies a routed layer by DMA, ring %s", rank_, kXpSlots,
             humanb(ring).c_str());
    xp_ = std::move(x);
}

void Ctx::xp_update_pools(const uint64_t* lo, const uint64_t* hi, const uint64_t* stride, int n) {
    if (!xp_) return;
    XpPools p{};
    for (int i = 0; i < n && p.n < kXpMaxPools; ++i) {
        if (stride[i] == 0 || stride[i] > xp_->slot || hi[i] <= lo[i]) continue;
        p.lo[p.n] = lo[i];
        p.hi[p.n] = hi[i];
        p.stride[p.n] = stride[i];
        ++p.n;
    }
    xp_->pools = p;
}

void Ctx::xp_close() {
    if (!xp_) return;
    XpState& x = *xp_;
    /* Nothing may touch the ring when it is freed: issued compute work can read it through entries
     * still pointing at it, and queued DMA lists write it until they finish. */
    if (stream_ && rad_stream_sync(stream_) < 0)
        fatal("rank %d: compute stream did not drain during expert prefetch shutdown; refusing to "
              "free its ring", rank_);
    if (lane1_ && rad_stream_sync(lane1_) < 0)
        fatal("rank %d: lane 1 compute stream did not drain during expert prefetch shutdown; "
              "refusing to free its ring", rank_);
    {
        std::lock_guard<std::mutex> lk(x.mu);
        x.stop = true;
    }
    x.cv.notify_all();
    if (x.thr.joinable()) x.thr.join();
    const auto t0 = std::chrono::steady_clock::now();
    while (rad_xp_behind(x.device) > 0) {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5))
            fatal("rank %d: the prefetch DMA queue still has %lld lists after 5 s; refusing to "
                  "free its ring while DMA is still active", rank_, (long long)rad_xp_behind(x.device));
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    /* Drain and release any leftover ride signals now that streams, worker thread, and DMA lists
     * have settled so closing a Ctx never leaks HSA signals. */
    for (auto& m : x.marks)
        if (m.first) rad_ride_release(m.first, nullptr, -1);
    x.marks.clear();
    for (XpReq& r : x.q)
        if (r.mark) rad_ride_release(r.mark, nullptr, -1);
    x.q.clear();
    if (x.pend.valid) {
        if (x.pend.mark) rad_ride_release(x.pend.mark, nullptr, -1);
        x.pend.mark = nullptr;
        x.pend.ms = nullptr;
        x.pend.valid = false;
    }
    /* Summary: copies planned, and how many restored copies the step routed. */
    if (x.stream && rad_memcpy_async(x.stats_h, x.stats, sizeof(XpStats), x.stream) >= 0 &&
        rad_stream_sync(x.stream) >= 0 && x.stats_h->planned)
        RAD_INFO("rank %d: expert prefetch: %u copies planned, %u of %u looked back on routed (%.1f%%), %lld "
                 "requests dropped behind a slow queue, %lld rests", rank_, x.stats_h->planned, x.stats_h->routed,
                 x.stats_h->copied, x.stats_h->copied ? 100.0 * x.stats_h->routed / x.stats_h->copied : 0.0,
                 (long long)x.dropped.load(), (long long)x.rests);
    xp_free(x);
    xp_.reset();
}

/* Host thread: hands each request's mailbox to the DMA queue once the plan has written it. */
void Ctx::xp_serve(XpState& x) {
    pthread_setname_np(pthread_self(), "rad-xp");
    for (;;) {
        XpReq r;
        {
            std::unique_lock<std::mutex> lk(x.mu);
            x.cv.wait(lk, [&] { return x.stop.load() || !x.q.empty(); });
            if (x.stop) return;
            r = x.q.front();
            x.q.pop_front();
        }
        /* Return the marks of finished lists to the pool. */
        const int64_t behind = rad_xp_behind(x.device);
        while (!x.marks.empty() && x.marks.front().second <= x.lists - behind) {
            rad_ride_release(x.marks.front().first, nullptr, 0);
            x.marks.pop_front();
        }
        /* The mailbox reaches the request number once the plan has run; a higher number means a
         * later request overwrote it and this one is stale. */
        volatile XpBox* b = x.box + r.g;
        bool got = xp_wait(&b->seq, [&] { return (int32_t)(b->seq - r.seq) >= 0; }, std::chrono::seconds(5),
                           &x.stop);
        if (got && b->seq != r.seq) got = false;
        std::atomic_thread_fence(std::memory_order_acquire);
        uint64_t src[kXpSlots], dst[kXpSlots], bytes[kXpSlots];
        int n = 0;
        if (got) {
            n = std::min<int>((int)b->n, kXpSlots);
            for (int i = 0; i < n && got; ++i) {
                /* A job seen before its own stores landed carries an older tag. Pass &x.stop so
                 * shutdown never stalls for 100 ms per slot. */
                if (!xp_wait(&b->jobs[i].tag, [&] { return b->jobs[i].tag == r.seq; },
                             std::chrono::milliseconds(100), &x.stop)) {
                    got = false;
                    break;
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                src[i] = b->jobs[i].src;
                dst[i] = b->jobs[i].dst;
                bytes[i] = b->jobs[i].bytes;
                std::atomic_thread_fence(std::memory_order_acquire);
                if (b->seq != r.seq || b->jobs[i].tag != r.seq) {
                    got = false;
                    break;
                }
            }
        }
        if (x.stop.load(std::memory_order_relaxed)) {
            if (r.mark) rad_ride_release(r.mark, nullptr, -1);
            return;
        }
        if (!got || n == 0 || behind > kXpBehind) {
            if (got && n > 0) ++x.dropped;
            if (r.mark) rad_ride_release(r.mark, r.ms, kXpMarkHold);
            continue;
        }
        if (rad_xp_list(x.device, r.mark, n, src, dst, bytes, x.done + r.g, r.seq, 0) == RAD_OK) {
            ++x.lists;
            if (r.mark) x.marks.emplace_back(r.mark, x.lists);
        } else {
            if (r.mark) rad_ride_release(r.mark, r.ms, kXpMarkHold);
            RAD_WARN("rank %d: the prefetch DMA queue refused a list", rank_);
        }
    }
}

/* Builds the layer's expert -> table-entry map; false until all its tables are bound. A weight is
 * reached through every table that holds it (two ops may read one run: MoeQ's moe_gemm_q and the
 * fused moe_gemm_q_gated each have a table of the routed gate_up), so the map keeps each of those
 * entries and the step redirects them all. An expert with a weight in no table, or in more than
 * kXpTabs, is left out. */
bool Ctx::xp_bind(XpLayer& L, int layer) {
    const RadPrefetchNext& nx = L.next;
    std::vector<void**> hm((size_t)kXpMaxNe * kXpEnts, nullptr);
    std::vector<int32_t> hp((size_t)kXpMaxNe, -1);
    for (int64_t e = 0; e < nx.n_expert; ++e) {
        void** ent[kXpEnts] = {};
        bool usable = true;
        for (int64_t k = 0; k < nx.n_parts && usable; ++k) {
            const rad_weight w = nx.parts[e * nx.n_parts + k];
            if (!w) continue;
            if ((size_t)w >= wmemb_head_.size() || wmemb_head_[w] < 0) { usable = false; break; }
            int a = 0;
            for (int32_t mi = wmemb_head_[w]; mi >= 0; mi = wmemb_[(size_t)mi].next) {
                if (a == kXpTabs) { usable = false; break; }
                const WMemb& m = wmemb_[(size_t)mi];
                const WeightTable& t = wtabs_[(size_t)m.slot];
                if (!t.dev) return false;
                ent[k * kXpTabs + a++] = (void**)t.dev + m.entry;
            }
        }
        if (usable)
            for (int k = 0; k < kXpEnts; ++k) hm[(size_t)(e * kXpEnts + k)] = ent[k];
        hp[(size_t)e] = nx.count_at ? nx.count_at[e] : (int32_t)e;
    }
    XpState& x = *xp_;
    void** map = x.maps + (size_t)layer * kXpMaxNe * kXpEnts;
    int32_t* place = x.places + (size_t)layer * kXpMaxNe;
    /* Runs once per layer at first issue, so this host wait is off the step path. */
    if (rad_memcpy_async(map, hm.data(), (int64_t)hm.size() * (int64_t)sizeof(void*), stream_) < 0 ||
        rad_memcpy_async(place, hp.data(), (int64_t)hp.size() * 4, stream_) < 0 || rad_stream_sync(stream_) < 0)
        return false;
    L.map = map;
    L.place = place;
    L.bound = true;
    return true;
}

/* Judges the share of copies used from the counters sent to the host one window ago, then sends the
 * next window's. The first window after a rest is not judged (its counters predate the rest), so
 * each rest is followed by one full fresh window. */
void Ctx::xp_judge(XpState& x) {
    if (x.have_snap) {
        const volatile XpStats* h = x.stats_h;
        const uint32_t copied = h->copied, routed = h->routed;
        const uint32_t dc = copied - x.snap_copied, dr = routed - x.snap_routed;
        x.snap_copied = copied;
        x.snap_routed = routed;
        const bool low_share = dc >= kXpMinJudged && (double)dr < kXpMinUse * (double)dc;
        const bool few_used = dr < kXpMinUsed;
        if (x.judge && (low_share || few_used)) {
            x.rest_until = x.passes + kXpRest;
            x.judge = false;
            if (x.rests++ == 0) {
                if (low_share)
                    RAD_INFO("rank %d: expert prefetch resting: the steps used %.0f%% of its last %u copies, under "
                             "the %.0f%% that pays for them; it measures again every %lld passes", rank_,
                             100.0 * dr / dc, dc, 100.0 * kXpMinUse, (long long)kXpRest);
                else
                    RAD_INFO("rank %d: expert prefetch resting: the steps used %u of its copies in the last %lld "
                             "predictions, under the %u that pay for its stream; it measures again every %lld "
                             "passes", rank_, dr, (long long)kXpWindow, kXpMinUsed, (long long)kXpRest);
            }
        } else {
            x.judge = true;
        }
    }
    if (rad_memcpy_async(x.stats_h, x.stats, sizeof(XpStats), x.stream) >= 0) x.have_snap = true;
}

/* When recording, each of the three calls becomes its own tape step and is re-run at every play:
 * its stream work and rides are issued afresh, not recorded. */
int Ctx::xp_predict(const RadPrefetchNext* nx, rad_buf h, int64_t r0, int64_t rows, int64_t n_embd) {
    /* Too wide to predict; keep the tape free of an empty step. */
    if (!xp_ || !nx || rows <= 0 || rows > kXpMaxRows) return RAD_OK;
    if (!rec_) return xp_predict_run(*nx, h, r0, rows, n_embd);
    TapeXp p;
    p.next = *nx;
    p.h = h;
    p.r0 = r0;
    p.rows = rows;
    p.n_embd = n_embd;
    TapeStep st;
    st.kind = kTapeXp;
    st.a = (int32_t)rec_->xp.size();
    rec_->xp.push_back(p);
    return tape_host(st, [&] { return xp_predict_run(*nx, h, r0, rows, n_embd); });
}

int Ctx::xp_mark() {
    if (!xp_) return RAD_OK;
    if (!rec_) return xp_mark_run();
    TapeStep st;
    st.kind = kTapeXpMark;
    return tape_host(st, [&] { return xp_mark_run(); });
}

int Ctx::xp_step(int layer) {
    if (!xp_) return RAD_OK;
    if (!rec_) return xp_step_run(layer);
    TapeStep st;
    st.kind = kTapeXpStep;
    st.a = layer;
    return tape_host(st, [&] { return xp_step_run(layer); });
}

int Ctx::xp_predict_run(const RadPrefetchNext& nx, rad_buf h, int64_t r0, int64_t rows, int64_t n_embd) {
    XpState& x = *xp_;
    const int layer = nx.layer;
    if (rows <= 0 || rows > kXpMaxRows || nx.top_k <= 0 || nx.top_k > kXpMaxK || nx.n_expert <= 0 ||
        nx.n_expert > kXpMaxNe || nx.n_parts <= 0 || nx.n_parts > kXpParts || !nx.parts || n_embd % 256 ||
        n_embd > 4096 || layer < 0 || layer >= (int)x.layers.size())
        return RAD_OK;
    XpLayer& L = x.layers[(size_t)layer];
    if (!L.bound) {
        L.next = nx;
        if (!xp_bind(L, layer)) return RAD_OK;
    }
    const void* w = weight_ptr(nx.router);
    const float* bias = nx.score_bias ? (const float*)weight_ptr(nx.score_bias) : nullptr;
    const char* hb = (const char*)buf_ptr(h);
    if (!w || !hb || (nx.score_bias && !bias)) return RAD_OK;
    const RadStream cs = cur_stream();
    /* A new pass waits for the prefetch stream's work from the last pass, so that stream is never a
     * pass behind: the records and mailboxes a request reuses are three layers old. */
    if (layer <= x.last_layer) {
        if (x.tail_live) {
            RAD_TRY(rad_event_record(x.tail, x.stream));
            RAD_TRY(rad_event_wait(cs, x.tail));
            x.tail_live = false;
        }
        ++x.passes;
    }
    x.last_layer = layer;
    if (x.passes < x.rest_until) return RAD_OK;
    /* The router input is read in place, riding behind the next compute dispatch (the router, which
     * reads it) rather than via a barrier packet between two kernels. */
    void* rt = nullptr;
    if (rad_ride(cs, &rt) == RAD_OK) {
        RAD_TRY(rad_ride_wait(x.stream, rt));
    } else {
        RAD_TRY(rad_event_record(x.sync, cs));
        RAD_TRY(rad_event_wait(x.stream, x.sync));
    }
    /* An earlier request still waiting for its mark is sent now, unmarked. */
    if (x.pend.valid) {
        {
            std::lock_guard<std::mutex> lk(x.mu);
            x.q.push_back(x.pend);
        }
        x.cv.notify_one();
        x.pend.valid = false;
    }
    /* Choose the next group monotonically, never colliding with `restore_g` (which still holds the
     * previous layer's patched weight-table records until the next xp_step restores them, including
     * across pass wraparound when L_last % kXpGroups == 1). */
    int g = x.next_g;
    if (g == x.restore_g) g = (g + 1) % kXpGroups;
    x.next_g = (g + 1) % kXpGroups;
    for (XpLayer& other : x.layers)
        if (other.want && other.g == g) other.want = false;
    const uint32_t seq = ++x.seq[g];
    const uint16_t* hg = (const uint16_t*)(hb + r0 * n_embd * 2);
    float* lg = x.logits + (size_t)g * kXpMaxRows * kXpMaxNe;
    const int32_t* cnt = route_n_expert_ > 0 && nx.n_expert <= route_n_expert_
                             ? route_dev_ + (int64_t)layer * route_n_expert_ : nullptr;
    const uint64_t ring = (uint64_t)(uintptr_t)(x.ring + (size_t)g * kXpSlots * x.slot);
    if ((nx.router_f32 ? rad_xp_logits_f32_launch(hg, (const float*)w, lg, (uint32_t)rows, (uint32_t)n_embd,
                                                  (uint32_t)nx.n_expert, (void*)x.stream)
                       : rad_xp_logits_launch(hg, (const uint16_t*)w, lg, (uint32_t)rows, (uint32_t)n_embd,
                                              (uint32_t)nx.n_expert, (void*)x.stream)) ||
        rad_xp_plan_launch(lg, (uint32_t)rows, (uint32_t)nx.n_expert, (uint32_t)nx.top_k, (void** const*)L.map,
                           L.place, cnt, x.pools, ring, x.slot, x.rec + (size_t)g * kXpSlots, x.nrec + g,
                           (XpBox*)rad_dev_device_ptr(x.box + g), seq, x.stats, nx.sigmoid, bias, (void*)x.stream))
        return RAD_E_DEVICE;
    x.tail_live = true;
    if (++x.calls % kXpWindow == 0) xp_judge(x);
    x.pend.g = g;
    x.pend.seq = seq;
    x.pend.mark = nullptr;
    x.pend.ms = nullptr;
    x.pend.valid = true;
    L.want = true;
    L.g = g;
    L.seq = seq;
    return RAD_OK;
}

int Ctx::xp_mark_run() {
    XpState& x = *xp_;
    if (!x.pend.valid) return RAD_OK;
    /* Refused only while another ride waits on the stream; the list then starts unmarked. */
    void* mark = nullptr;
    if (rad_ride(cur_stream(), &mark) == RAD_OK) {
        x.pend.mark = mark;
        x.pend.ms = cur_stream();
    }
    {
        std::lock_guard<std::mutex> lk(x.mu);
        x.q.push_back(x.pend);
    }
    x.cv.notify_one();
    x.pend.valid = false;
    return RAD_OK;
}

int Ctx::xp_step_run(int layer) {
    XpState& x = *xp_;
    XpLayer* L = layer >= 0 && (size_t)layer < x.layers.size() ? &x.layers[(size_t)layer] : nullptr;
    const bool patch = L && L->want;
    if (!patch && x.restore_g < 0) return RAD_OK;
    const XpRec* rrec = x.restore_g >= 0 ? x.rec + (size_t)x.restore_g * kXpSlots : nullptr;
    const int32_t* rn = x.restore_g >= 0 ? x.nrec + x.restore_g : nullptr;
    const XpRec* prec = patch ? x.rec + (size_t)L->g * kXpSlots : nullptr;
    const int32_t* pn = patch ? x.nrec + L->g : nullptr;
    const uint32_t* done = patch ? (const uint32_t*)rad_dev_device_ptr(x.done + L->g) : nullptr;
    if (rad_xp_step_launch(rrec, rn, prec, pn, done, patch ? L->seq : 0, (void*)cur_stream())) return RAD_E_DEVICE;
    x.restore_g = patch ? L->g : -1;
    if (L) L->want = false;
    return RAD_OK;
}

}  /* namespace rad */
