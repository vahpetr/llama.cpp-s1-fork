/* gen_moe_sort.h -- the routed slots' stable counting sort in one workgroup (libr2d's r2d_moe_sort.h).
 *
 *   sorted_tok[one expert's run] = token * top_k + slot, the runs in the slice's ascending expert
 *   order; expert_offset and expert_count are the run boundaries and the histogram; the tail of
 *   sorted_tok, from the live slot count to T, holds -1 for the slots this call does not own.
 *
 * What this demands beyond the counts is an ORDER: inside one expert's run the rows come in the
 * pair order, so a grouped GEMM reads the same rows in the same places on every launch, and the
 * integers have to be libref's exactly rather than approximately. An atomic that reserved a row as
 * slots arrived would decide that order by arrival. So no atomic here decides a place: the
 * histogram's atomics only count, and the placement atomics only group slots into their expert's
 * run. A slot's row is then recomputed from the slot indices themselves -- how many of that
 * expert's slots have a lower index -- which is a pure function of the slot list.
 *
 * Two callers keep one definition of that algorithm rather than two that can drift: moe_scatter
 * (gen_moe_scatter.hip), whose slot list is `expert_ids`, and router_gemm_topk_scatter
 * (libr2d/r2d_router.hip, over libr2d's copy), whose slot list is what its selection just left in
 * LDS. A slot reaches this
 * code as a functor returning the slot's PLACE in the sort -- its expert's index once the
 * protected experts are moved last -- or -1 for a slot the routing dropped, which is the only
 * thing the two callers differ in.
 *
 * `protect`, the optional comma list of local experts a layer serves with a second grouped GEMM:
 * they sort after all the others, in the listed order, so one GEMM reads [0, n - p) of the offsets
 * and the other the rest. An expert's place is therefore its local index minus the protected
 * experts below it, or n - p + its index in the list; eight are accepted, the ceiling of the LDS
 * tables this unit keeps. Everything downstream works in those places, which are the indices the
 * offsets, the counts and the weight tables use.
 */
#ifndef GEN_MOE_SORT_H
#define GEN_MOE_SORT_H

#include "gen_plugin.h"
#include "gen_common.h"

/* libr2d's helpers these kernels were written against (r2d_args.h, r2d_common.h). `kWave` is the
 * width of a lane group, not the hardware's: every cross-lane step names it as its shuffle width,
 * so on a wave64 card the two halves of a wave are two independent groups and nothing changes. */
namespace gen_moe_compat {
enum : int { kWave = 32 };
static inline int gen_is_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }
/* r2d_rows_pitch: the row pitch of a [rows, n] operand, or -1 when it is not a plain row-major
 * array of that width. */
static inline long long gen_r2d_rows_pitch(const RadTensor* t, long long n, long long* rows) {
    if (!t || t->rank < 1 || n <= 0) return -1;
    const long long nel = rad_tensor_numel(t);
    if (nel % n) return -1;
    *rows = nel / n;
    if (t->rank == 1) return n;
    if (t->shape[t->rank - 1] == n) {
        if (t->stride[t->rank - 1] != 1) return -1;
        return t->stride[t->rank - 2];
    }
    if (rad_tensor_is_contiguous(t)) return n;
    return -1;
}
}  // namespace gen_moe_compat
using namespace gen_moe_compat;

namespace gen_moe_sort {
namespace {

/* The slice ceiling, and the protected-list ceiling: n_expert + 1 counts, n_expert cursors and a
 * 32-expert step of the prefix are what the sort keeps per expert, so 512 is 6 KiB of LDS and
 * covers every routed model this library is asked for (Qwen3.6's 256, Flash-Next's 512). */
constexpr int kMaxExpert  = 512;
constexpr int kMaxProtect = 8;

/* Slots the one-workgroup form sorts. Above this the caller takes another form (moe_scatter's
 * tiled arm); router_gemm_topk_scatter refuses the geometry instead, since its slots are the
 * selection's output and cannot be tiled apart from it. */
constexpr int kSmallSlots = 2048;

/* Protected experts, as the kernels take them: the count and the local indices, ascending. */
struct Protect {
    int32_t n;
    int32_t e[kMaxProtect];
};

/* A slot's local expert, or -1 for a slot the routing sent to another rank's slice. Unsigned
 * subtraction, so an id below the slice lands well above n_expert instead of overflowing: the
 * reference subtracts in 64 bits and calls the same ids dropped. */
__device__ __forceinline__ int32_t local_expert(int32_t id, int32_t base, int32_t n_expert) {
    const uint32_t d = (uint32_t)id - (uint32_t)base;
    return d < (uint32_t)n_expert ? (int32_t)d : -1;
}

/* Local expert `e`'s place in the sort. */
__device__ __forceinline__ int32_t place_of(int32_t e, int32_t n_expert, const Protect& p) {
    int32_t below = 0;
    for (int32_t j = 0; j < p.n; ++j) {
        if (p.e[j] == e) return n_expert - p.n + j;
        below += (p.e[j] < e);
    }
    return e - below;
}

/* Inclusive prefix over a wave32's lanes. RDNA2 has no cross-lane add and its DPP row shifts stay
 * inside 16-lane rows (libr2d/r2d_common.h), so the five shfl_up steps are the scan; the lanes a step
 * shifts in from outside the wave keep their own value, hence the guard. */
__device__ __forceinline__ int32_t wave_incl_scan(int32_t x, int32_t lane) {
#pragma unroll
    for (int32_t d = 1; d < kWave; d <<= 1) {
        const int32_t y = (int32_t)__shfl_up(x, (unsigned)d, kWave);
        if (lane >= d) x += y;
    }
    return x;
}

/* The sort's LDS: the runs it groups slots into, the histogram, the exclusive prefix over the
 * places (one past the end at [n_expert], the live slot count) and the placement cursors. */
template <int SLOTS>
struct SortTables {
    int32_t run[SLOTS];           /* the slots grouped by expert, one run each */
    int32_t cnt[kMaxExpert];      /* the histogram, then the count each expert keeps */
    int32_t off[kMaxExpert + 1];  /* the exclusive prefix over the places; [n_expert] live slots */
    int32_t cur[kMaxExpert];      /* the placement cursors: off's copy, advanced by the atomics */
};

/* `protect`: a comma list of local expert indices, strictly ascending inside the slice, at most
 * kMaxProtect of them. Absent or empty is none. A list this cannot serve is refused rather than
 * sorted wrong: libref accepts a longer one, and serving it would mean widening the eight-entry
 * struct every kernel here carries, not a caller's option. */
inline int protect_of(const RadArgs* a, long long n_expert, Protect* p) {
    *p = Protect{};
    const char* s = gen_gets(a, "protect");
    if (!s) return RAD_OK;
    long long prev = -1;
    while (*s) {
        char* end = nullptr;
        const long long v = std::strtoll(s, &end, 10);
        if (end == s || v <= prev || v >= n_expert || p->n >= kMaxProtect)
            return GEN_NO(RAD_E_SHAPE);
        p->e[p->n++] = (int32_t)v;
        prev = v;
        s = end;
        if (*s == ',') ++s;
        else if (*s) return GEN_NO(RAD_E_SHAPE);
    }
    return RAD_OK;
}

/* The sort, from an empty set of tables on: histogram, offsets and counts, placement, and the
 * -1 tail. `slot(i)` is slot i's place, or -1; it is called once per pass, so a caller may compute
 * the place where it reads it. NTHREADS is the caller's workgroup (the body strides its loops by
 * it, as the barrier choreography needs a constant) and must be a multiple of kWave: the prefix
 * runs in one wave and the barrier after it waits for the rest.
 *
 * The caller writes its slot list before the call; the first barrier here orders it against the
 * histogram. */
template <int SLOTS, int NTHREADS, class Slot>
__device__ __forceinline__ void scatter_small_sort(int32_t* __restrict__ sorted,
                                                   int32_t* __restrict__ offw,
                                                   int32_t* __restrict__ cntw, int32_t T,
                                                   int32_t n_expert, SortTables<SLOTS>& l,
                                                   Slot slot) {
    const int32_t tid = (int32_t)threadIdx.x, lane = tid % kWave, wave = tid / kWave;

    for (int32_t e = tid; e < n_expert; e += NTHREADS) l.cnt[e] = 0;
    __syncthreads();
    for (int32_t i = tid; i < T; i += NTHREADS) {
        const int32_t p = slot(i);
        if (p >= 0) atomicAdd(&l.cnt[p], 1);
    }
    __syncthreads();

    /* The offsets, one wave over 32 places a step with the running total carried between steps.
     * The same pass leaves each expert's count and its cursor behind and writes the two tables
     * out; none of the four depends on the order the histogram's atomics ran in. */
    if (wave == 0) {
        int32_t carry = 0;
        for (int32_t b = 0; b < n_expert; b += kWave) {
            const int32_t e = b + lane;
            const int32_t v = (e < n_expert) ? l.cnt[e] : 0;
            const int32_t x = wave_incl_scan(v, lane);
            const int32_t o = carry + x - v;                   /* inclusive -> exclusive */
            if (e < n_expert) {
                l.off[e] = o;
                l.cur[e] = o;
                offw[e]  = o;
                cntw[e]  = v;
            }
            carry += __shfl(x, kWave - 1, kWave);               /* this step's total */
        }
        if (lane == 0) {
            l.off[n_expert] = carry;
            offw[n_expert]  = carry;
        }
    }
    __syncthreads();

    /* Group: each slot takes whichever row of its expert's run the cursor hands out. */
    for (int32_t i = tid; i < T; i += NTHREADS) {
        const int32_t p = slot(i);
        if (p < 0) continue;
        const int32_t at = atomicAdd(&l.cur[p], 1);
        l.run[at] = i;
    }
    __syncthreads();

    /* The tail -- positions from the live count to T -- is what no slot of this slice claimed, and
     * it holds -1. A slot's index and its row are different index spaces: under expert parallelism
     * half the routing is dropped while the live slots keep indices running past the live count,
     * so neither of the two loops below may be guarded by the other's bound. */
    const int32_t live = l.off[n_expert];
    for (int32_t i = live + tid; i < T; i += NTHREADS) sorted[i] = -1;

    /* Order: a slot's row is its expert's offset plus the number of that run's slots with a lower
     * index, so the run is in pair order whatever order the atomics grouped it in. */
    for (int32_t i = tid; i < T; i += NTHREADS) {
        const int32_t p = slot(i);
        if (p < 0) continue;
        const int32_t o = l.off[p], n = l.cnt[p];
        int32_t rank = 0;
        for (int32_t k = 0; k < n; ++k) rank += (l.run[o + k] < i);
        sorted[o + rank] = i;
    }
}

}  /* namespace */
}  /* namespace gen_moe_sort */

#endif /* GEN_MOE_SORT_H */
