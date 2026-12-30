/* xprefetch.h -- next-layer expert prefetch at decode: what the host half (xprefetch.cpp) and the
 * kernels (xprefetch.hip) share.
 *
 * Under expert-tiered placement, a routed layer's GEMMs read off-card experts from the pinned host
 * pool across the link. A layer's router input predicts the next routed layer's choice well, so at
 * each routed layer the prefetch applies the next layer's router to this layer's router input,
 * copies the likeliest pinned-pool experts onto the card with the DMA engine, and points the next
 * layer's weight tables at the copies just before its GEMMs.
 *
 * Results never change: a copy holds the bytes of the pool slot it came from, and an entry is
 * redirected only where it still names that slot (compare-and-swap; a heat-engine move wins) and
 * only once the copy has landed. Late copies go unused; nothing waits for them.
 *
 * A weight two ops read is in a table of each (MoeQ declares the routed gate_up as moe_gemm_q and
 * as the fused moe_gemm_q_gated over the same run), so the map keeps an entry per table and each is
 * redirected on its own: an op refreshes only its own table, at its issue, so the other may hold an
 * older address or, never issued, none yet (xp_unit_slot).
 *
 * Pieces, per routed layer l predicting l+1:
 *   - at l's router input (Ctx::xp_predict): on its own stream, riding behind the compute dispatch
 *     that reads the input, xp_logits applies l+1's router and xp_plan writes the chosen copies to
 *     a mailbox in pinned host memory;
 *   - after l's routed down GEMM (Ctx::xp_mark): a ride on the compute stream that the DMA list
 *     polls, so the copies cross the link under l+1's attention, not under l's streamed experts;
 *   - a host thread hands each mailbox to the prefetch DMA queue: wait for the mark, copy, then
 *     write the request number to the group's done word;
 *   - before l+1's routed GEMMs (Ctx::xp_step, compute stream): restore the previous layer's
 *     entries (its GEMMs are earlier in the stream) and redirect l+1's if the done word matches.
 * The ring holds kXpGroups layers of kXpSlots copies; a group is reused three layers later, after
 * the step that restored its entries. */
#pragma once
#include <cstdint>

namespace rad {

constexpr int kXpSlots    = 2;    /* copies a layer: the link fits about two units between the marks */
constexpr int kXpGroups   = 3;
constexpr int kXpMaxRows  = 16;   /* decode passes; a wider pass makes no prediction */
constexpr int kXpMaxK     = 16;
constexpr int kXpMaxNe    = 512;
constexpr int kXpMaxPools = 4;
constexpr int kXpParts    = 4;    /* the weights one expert's unit is made of */
constexpr int kXpTabs     = 2;    /* the weight tables one weight may be read through */
constexpr int kXpEnts     = kXpParts * kXpTabs;   /* an expert's map entries, [part][table] */

/* One copied unit: its table entries, what they held and what they hold while patched, and where the
 * layer's routing counts say whether the step used it. */
struct XpRec {
    void**         ent[kXpEnts];
    void*          oldv[kXpEnts];
    void*          newv[kXpEnts];
    const int32_t* cnt;
    int32_t        place;
    int32_t        pad;
};
struct XpJob {
    uint64_t src, dst, bytes, tag;    /* tag: the request's number, written after the rest */
};
/* A group's mailbox, in pinned host memory: xp_plan writes the jobs, then `seq`. */
struct XpBox {
    XpJob             jobs[kXpSlots];
    int32_t           n;
    volatile uint32_t seq;
};
struct XpPools {
    uint64_t lo[kXpMaxPools], hi[kXpMaxPools], stride[kXpMaxPools];
    int32_t  n;
};
/* Restored records: [0] units copied, [1] of them the step routed; [2] units planned. */
struct XpStats {
    unsigned int copied, routed, planned, pad;
};

/* Device bytes the prefetch takes for `layers` routed layers with largest expert unit `unit` bytes:
 * the ring and its side buffers (exactly what Ctx::xp_open allocates), each rounded to the card's
 * 2 MiB allocation grain. */
inline int64_t xp_device_bytes(int64_t unit, int64_t layers) {
    constexpr int64_t kGrain = (int64_t)2 << 20;
    auto grains = [](int64_t b) { return (b + kGrain - 1) / kGrain * kGrain; };
    const int64_t ring  = (int64_t)kXpGroups * kXpSlots * unit;
    const int64_t small = (int64_t)sizeof(XpRec) * kXpGroups * kXpSlots + 4 * kXpGroups + (int64_t)sizeof(XpStats) +
                          4 * (int64_t)kXpGroups * kXpMaxRows * kXpMaxNe + layers * kXpMaxNe * kXpEnts * 8 +
                          layers * kXpMaxNe * 4;
    return grains(ring) + grains(small);
}

#if defined(__HIPCC__)
#define RAD_XP_HD __host__ __device__
#else
#define RAD_XP_HD
#endif

/* Whether `v` lies in the pool slot of `st` bytes at `base`. */
RAD_XP_HD inline bool xp_in_slot(uint64_t v, uint64_t base, uint64_t st) {
    return v >= base && v - base < st;
}

/* The pool slot xp_plan copies an expert's unit from, read from what its map row `m` ([kXpParts]
 * [kXpTabs] entry addresses, null where none) points at now: the slot of the first of part 0's
 * entries that points into a pool and in which every other part with an entry has one. Returns the
 * pool's index, with the slot's start in *base, or -1: the expert is not served (m[0] null), or is
 * caught between two of the mover's patches (each table is patched at its own op's issue). One
 * table's entry outside the slot does not exclude the unit while another table's entry of the same
 * weight is in it: that op has not been issued since the weight moved, or ever (the unfused gate_up
 * while the fused op serves), and it refreshes its table before it reads it. The plan redirects
 * only the entries in the slot. With one table a weight this is the rule as it always was. */
RAD_XP_HD inline int xp_unit_slot(void** const* m, const XpPools& pools, uint64_t* base) {
    if (!m[0]) return -1;
    for (int a = 0; a < kXpTabs; ++a) {
        if (!m[a]) continue;
        const uint64_t p = (uint64_t)*(void* volatile*)m[a];
        int pi = -1;
        for (int i = 0; i < pools.n; ++i)
            if (p >= pools.lo[i] && p < pools.hi[i]) { pi = i; break; }
        if (pi < 0) continue;
        const uint64_t st = pools.stride[pi], b = pools.lo[pi] + ((p - pools.lo[pi]) / st) * st;
        bool ok = true;
        for (int q = 1; q < kXpParts && ok; ++q) {
            bool any = false, in = false;
            for (int c = 0; c < kXpTabs; ++c) {
                void** e = m[q * kXpTabs + c];
                if (!e) continue;
                any = true;
                if (xp_in_slot((uint64_t)*(void* volatile*)e, b, st)) in = true;
            }
            ok = !any || in;
        }
        if (ok) {
            *base = b;
            return pi;
        }
    }
    return -1;
}

#undef RAD_XP_HD

}  /* namespace rad */

extern "C" int rad_xp_logits_launch(const uint16_t* h, const uint16_t* w, float* logits, uint32_t rows,
                                    uint32_t n_embd, uint32_t ne, void* stream);
extern "C" int rad_xp_plan_launch(const float* logits, uint32_t rows, uint32_t ne, uint32_t k,
                                  void** const* map, const int32_t* place, const int32_t* cnt,
                                  rad::XpPools pools, uint64_t ring, uint64_t ring_stride, rad::XpRec* rec,
                                  int32_t* nrec, rad::XpBox* box, uint32_t seq, rad::XpStats* stats,
                                  int sig, const float* bias, void* stream);
extern "C" int rad_xp_logits_f32_launch(const uint16_t* h, const float* w, float* logits, uint32_t rows,
                                        uint32_t n_embd, uint32_t ne, void* stream);
extern "C" int rad_xp_step_launch(const rad::XpRec* rrec, const int32_t* rn, const rad::XpRec* prec,
                                  const int32_t* pn, const uint32_t* done, uint32_t seq, void* stream);
