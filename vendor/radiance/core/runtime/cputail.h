/* cputail.h -- the CPU tail: routed experts that sit in the pinned host pool computed on the CPU at
 * decode, beside the card computing the VRAM-resident ones. Off unless RADIANCE_CPU_TAIL=1. It
 * serves MoeQ's int8 rotated experts (i8a8h for both projections, two parity classes), e.g. an
 * all-int8 Qwen3.8-Flash-Next or Qwen3.6-35B-A3B under expert_tiered, and with
 * RADIANCE_CPU_TAIL_RESCUE=1 its IQR-V4 trellis and MXFP4 experts (CtFormat, cputail_state.h); every
 * other layer form stays on the card. The workers start when the first layer of a served form binds,
 * so a process serving another form never runs them. docs/CPU-TAIL.md has the measurements.
 *
 * Per routed layer and rank, for a pass of at most kCtMaxRows tokens (a served form, two parity
 * classes, no protected experts):
 *
 *   Ctx::ct_post first brings the layer's weight tables up to the mover's residency (a host step
 *     of a recorded pass, kTapeCtTable), since a table is otherwise refreshed only at its GEMM's
 *     issue, after the post;
 *   ct_post (one block, after the scatter): finds every routed expert whose four table entries all
 *     point into the host pool, rewrites `sorted` (and the inverse `inv`, when the gather reads it)
 *     and `eoff` in place so those experts' runs are empty and their rows sit past the live count
 *     (eoff[n]), and writes a mailbox in pinned host memory: the experts' weight pointers, their
 *     rows' slots, and the pass's activation rows. The mailbox number comes from a device counter,
 *     so the dispatch's arguments are the same at every play and the kernel is recorded into the
 *     pass's tape like any other.
 *   the card runs the grouped GEMMs over the VRAM experts only (their runs are what is left);
 *   a worker pool per rank (cputail.cpp) sees the number, computes gate_up -> silu*up -> FWHT128 ->
 *     int8 -> down for the tail rows (AVX-512 VNNI, AVX-VNNI or AVX2), writes bf16 rows to a pinned plane and the
 *     number to the done word;
 *   ct_merge (after the down GEMM): waits for the done word, copies the plane's rows into `edn`.
 * The gather that follows reads `sorted` and `edn`, both permuted consistently.
 *
 * RADIANCE_CPU_TAIL_CHECK=1: the card also computes the tail experts (nothing is permuted) and
 * ct_merge compares the CPU rows with the card's instead of copying them (by-value check).
 *
 * A late CPU never corrupts a subsequent layer's mailbox and never gives a client a token computed
 * without its rows. For the int8 form the merge waits for the CPU up to a watchdog
 * (RADIANCE_CPU_TAIL_WATCHDOG_MS, default 2000; the CPU normally needs ~0.35 ms), and past it the
 * card recomputes the layer's CPU jobs itself from the mailbox (one block a job, the same arithmetic
 * as the CPU), so the step's output is correct and no request fails. The trellis and MXFP4 forms
 * have no such recompute: their merge waits up to RADIANCE_CPU_TAIL_RESCUE_MS (default and ceiling
 * 5000), and past it the rows are missing (CtStats::lost). Ctx::ct_poll tells the step loop, which
 * fails every running request with that reason before the step's tokens are committed and drops the
 * prefix cache; the engine keeps serving. The late CPU rows are never read. While a timed-out
 * mailbox is still in flight on the CPU workers (`ctl->in_flight == 1`), subsequent `ct_post`
 * launches leave all experts on the card without touching `CtBox` until `*done == ctl->ctr` is observed with acquire ordering. The wait is
 * bounded so a stuck worker cannot hold a kernel past the driver's lockup timeout. After
 * RADIANCE_CPU_TAIL_MAX_TIMEOUTS events (default 3) the merge sets the sticky `dead` word and
 * ct_post hands nothing more to the CPU for this engine (pure GPU path, in stream order, recorded
 * passes included; sibling TP ranks of the same engine follow via `ct_poll`, without poisoning
 * unrelated engines in the same process). The host logs a WARN per event and an ERR at the
 * switch-off (Ctx::ct_poll, from the step loop). RADIANCE_CPU_TAIL_TEST_STALL=<layer> makes rank 0's
 * workers sleep once on that layer, half a second past the limit its merge has (after
 * RADIANCE_CPU_TAIL_TEST_STALL_AFTER layers, default 20000), to prove the path.
 */
#pragma once
#include <cstdint>

namespace rad {

constexpr int kCtMaxRows  = 16;      /* tokens a pass */
constexpr int kCtMaxSlots = 256;     /* rows * top_k */
constexpr int kCtMaxNe    = 512;     /* experts a rank's layer */
constexpr int kCtMaxJobs  = 128;
constexpr int kCtMaxEmbd  = 4096;
constexpr int kCtMaxFf    = 1024;    /* widest class slice of an expert on a rank, for a format that sets no max_ff */
constexpr int kCtWideFf   = 4096;    /* widest first-projection output a row any format asks for (buffers) */
constexpr int kCtActMulMax = 4;      /* most bytes an element of a prepared activation row (CtFormat::act_mul) */
constexpr int kCtMaxPools = 4;
constexpr int kCtMaxLayers = 128;
/* The largest layer the merge's on-card fallback serves (its LDS tile); ct_post engages only
 * layers within it, so a timeout always has the fallback. */
constexpr int kCtFbEmbd = 2560;
constexpr int kCtFbFf   = 512;
/* The widest n_embd the merge serves: the fallback's tile bounds only a merge issued with its
 * buffer, a layer of a form without one is bounded as its post is. */
constexpr int ct_merge_max_embd(bool fallback) { return fallback ? kCtFbEmbd : kCtMaxEmbd; }

struct CtJob {
    uint64_t gu, gus, dn, dns;      /* host addresses: codes [N, K] int8, scales [N, K/128] bf16 */
    int32_t  cls, row0, n, pad;     /* parity class; first `edn` row; rows */
};
/* The mailbox, pinned host memory; ct_post writes everything, then `seq`. */
struct CtBox {
    CtJob    jobs[kCtMaxJobs];
    int32_t  slot[kCtMaxSlots];     /* by edn row: the flat (token * top_k + j) slot */
    int32_t  n_jobs, rows, top_k, layer;
    int32_t  n_embd, a_group, check, pad;
    int32_t  wq0, wq1, wmax, pad3;
    alignas(64) int8_t aq[kCtMaxRows * kCtMaxEmbd];
    alignas(64) float  as[kCtMaxRows * kCtMaxEmbd / 32];   /* a 128 or 256 of K, or a 32 (MXFP4) */
    alignas(64) uint32_t seq;
    uint32_t pad2[15];
};
/* The merge's counts (check mode compares instead of copying). */
struct CtStats {
    unsigned long long timeouts;
    unsigned long long checked_rows;
    double   sum_d2, sum_r2, max_abs;
    uint32_t dead;                  /* sticky: too many timeouts, the tail is off */
    int32_t  err_layer;             /* the layer the last timeout was at */
    uint32_t fallback_jobs;         /* the jobs the card recomputed at the last timeout */
    uint32_t lost;                  /* timeouts whose rows nothing computed: a form with no on-card
                                       recompute, outside check mode; the step's output is wrong */
    unsigned long long wait_ticks;  /* how long the last timed-out merge waited (wall clock) */
    unsigned long long limit_ticks; /* and the limit it had */
};
/* Device control words: the mailbox counter, the rows the merge copies, and the merge's counts. */
struct CtCtl {
    uint32_t ctr;
    int32_t  n_list;
    int32_t  list[kCtMaxSlots];
    CtStats  st;
    uint32_t dead;                  /* sticky, read by ct_post */
    int32_t  layer;                 /* the layer ct_post last ran for */
    uint32_t verdict_seq, verdict_ok;   /* the merge's leader block tells the others */
    uint32_t in_flight;             /* 1 while mailbox `ctr` may still be in use by CPU workers */
    uint32_t verdict_claim;         /* first scheduled merge block claims leader for `ctr` */
};
struct CtPools {
    uint64_t lo[kCtMaxPools], hi[kCtMaxPools];
    int32_t  n;
};

#if defined(__HIPCC__)
#define RAD_CT_HD __host__ __device__
#else
#define RAD_CT_HD
#endif

RAD_CT_HD inline uint32_t ct_ctl_next_seq(uint32_t ctr) {
    const uint32_t s = ctr + 1u;
    return s == 0u ? 1u : s;
}

/* Returns true if `ct_post` may claim `CtBox` for the next layer. Fast path (`in_flight == 0`)
 * touches only `ctl` with zero host-memory reads. After a merge timeout (`in_flight == 1`), it
 * checks `*done == ctl->ctr` with acquire ordering so `ct_post` never overwrites `CtBox` while
 * late CPU workers may still be reading it. */
RAD_CT_HD inline bool ct_ctl_try_claim_box(CtCtl* ctl, const uint32_t* done) {
#if defined(__HIP_DEVICE_COMPILE__)
    if (__hip_atomic_load(&ctl->dead, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0)
        return false;
    if (__hip_atomic_load(&ctl->in_flight, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0) {
        const uint32_t cur = ctl->ctr;
        if (__hip_atomic_load(done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != cur)
            return false;
        __hip_atomic_store(&ctl->in_flight, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    return true;
#else
    if (__atomic_load_n(&ctl->dead, __ATOMIC_RELAXED) != 0)
        return false;
    if (__atomic_load_n(&ctl->in_flight, __ATOMIC_RELAXED) != 0) {
        const uint32_t cur = ctl->ctr;
        if (__atomic_load_n(done, __ATOMIC_ACQUIRE) != cur)
            return false;
        __atomic_store_n(&ctl->in_flight, 0u, __ATOMIC_RELAXED);
    }
    return true;
#endif
}

/* The merge gave up on mailbox `ctl->ctr` after `waited` ticks of `limit`: the counts Ctx::ct_poll
 * reads, `timeouts` last (release), so a host that sees it sees the rest. `lost` says nothing will
 * compute the rows. At `max_timeouts` the tail is switched off. `ctl->in_flight` stays 1, so ct_post
 * leaves the mailbox alone until the late workers have published it. */
RAD_CT_HD inline void ct_ctl_timeout(CtCtl* ctl, CtStats* host_st, uint32_t n_jobs,
                                     unsigned long long waited, unsigned long long limit, bool lost,
                                     int max_timeouts) {
    const unsigned long long t = ++ctl->st.timeouts;
    if (lost) ++ctl->st.lost;
    const bool off = t >= (unsigned long long)max_timeouts;
#if defined(__HIP_DEVICE_COMPILE__)
    __hip_atomic_store(&host_st->err_layer, ctl->layer, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(&host_st->fallback_jobs, n_jobs, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(&host_st->wait_ticks, waited, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(&host_st->limit_ticks, limit, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(&host_st->lost, ctl->st.lost, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(&host_st->timeouts, t, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    if (off) {
        __hip_atomic_store(&ctl->dead, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&host_st->dead, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
#else
    __atomic_store_n(&host_st->err_layer, ctl->layer, __ATOMIC_RELAXED);
    __atomic_store_n(&host_st->fallback_jobs, n_jobs, __ATOMIC_RELAXED);
    __atomic_store_n(&host_st->wait_ticks, waited, __ATOMIC_RELAXED);
    __atomic_store_n(&host_st->limit_ticks, limit, __ATOMIC_RELAXED);
    __atomic_store_n(&host_st->lost, ctl->st.lost, __ATOMIC_RELAXED);
    __atomic_store_n(&host_st->timeouts, t, __ATOMIC_RELEASE);
    if (off) {
        __atomic_store_n(&ctl->dead, 1u, __ATOMIC_RELAXED);
        __atomic_store_n(&host_st->dead, 1u, __ATOMIC_RELEASE);
    }
#endif
}

#undef RAD_CT_HD

}  /* namespace rad */

extern "C" int rad_ct_wall_clock_khz(int device);
/* The card's PCI address ("0000:05:00.0") into buf (n bytes); 0 when known, else -1. */
extern "C" int rad_ct_pci_bus_id(int device, char* buf, int n);
extern "C" int rad_ct_post_launch(int32_t* eoff, int32_t* sorted, int32_t* inv, int T,
                                  int ne, void* const* map, rad::CtPools pools, const int8_t* aq,
                                  const float* as, int rows, int n_embd, int n_as, int top_k,
                                  int cap, int check, rad::CtBox* box, const uint32_t* done,
                                  rad::CtCtl* ctl, int layer, int wq0, int wq1, int wmax,
                                  void* stream);
extern "C" int rad_ct_merge_launch(rad::CtCtl* ctl, const uint32_t* done, const uint16_t* plane,
                                   uint16_t* edn, int n_embd, int check, rad::CtStats* host_st,
                                   const rad::CtBox* box, float* fb, unsigned long long limit,
                                   int max_timeouts, void* stream);
