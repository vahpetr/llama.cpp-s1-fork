/* gen_moe_scatter.hip -- the routing slots' stable counting sort (moe_scatter) on any AMD GPU.
 *
 * libr2d's r2d_moe_scatter.hip, unchanged but for its helpers' names: it has no wave-width
 * dependence (gen_moe_sort.h), so the card without a library of its own that sorts (Vega 20) runs
 * the same integers.
 *
 *   sorted_tok[expert's run] = token * top_k + slot, the runs in the slice's ascending expert
 *   order; expert_offset and expert_count are the run boundaries and the histogram; the tail of
 *   sorted_tok, from the live slot count to M * top_k, holds -1 for the slots whose expert this
 *   call does not own.
 *
 * The sort itself is gen_moe_sort.h's: router_gemm_topk_scatter ends in the same counting sort over
 * the slots its selection produced, so the algorithm -- and the rule that no atomic decides a
 * place -- lives in one header both rows include rather than in two copies that could drift. What
 * is here is the shape: this row's slot list is `expert_ids`, read three times, and the arms below.
 *
 * Two arms, split on the slot count T = M * top_k, which the geometry fixes (no parameter picks
 * an arm, so nothing about the op's cost hinges on a hidden bound):
 *
 *   T <= 2048, one launch. One workgroup sorts the lot in LDS: the run list (2048 i32, 8 KiB), the
 *   histogram, the offsets and the write cursors (3 x 513 i32, 6 KiB) -- 14 KiB of the CU's 64, so
 *   the arm leaves room for whatever else the CU is running, which is gen_moe_sort.h's SortTables
 *   and nothing else. Its critical path is a barrier chain on one CU, not work spread over 40, so
 *   what it costs is the per-slot work: one LDS atomic, one run write, and a scan of the expert's
 *   run, which a router bounds by M since a row picks an expert at most once. The arm below pays two
 *   more dispatch floors for the grid's parallelism, so the split is where one CU's serial work
 *   stops being the cheaper side of that trade; every decode step is far below it (M = 1 at top_k 8
 *   is T = 8).
 *
 *   T > 2048, three launches over kTile = 256-slot tiles. Two things bound the arm above: the run
 *   list is 4 bytes a slot, so the CU's 64 KiB of LDS holds 16384 slots and nothing else, and the
 *   sort would still be one CU of 40 at that height. So (1) each tile's
 *   histogram goes to scratch [n_tile, n_expert]; (2) one workgroup turns those columns into each
 *   expert's count and offset, rewriting the plane with the count in the tiles before each tile --
 *   integer sums, so the order the tiles are visited in cannot matter; (3) each tile places its
 *   slots at offset + count in earlier tiles + rank inside the tile, the rank being the tile's
 *   earlier slots of that expert, found by scanning the tile's places in LDS. The recorded model's
 *   largest geometry is M = 512 at top_k 8: T = 4096, 16 tiles, 16 slots an expert.
 *
 * Both arms work in the PLACES gen_moe_sort.h defines -- a local expert's index once the protected
 * experts are moved last -- because that is what the offsets, the counts and the weight tables
 * downstream are indexed by. Each arm turns `expert_ids` into them itself, with the header's
 * local_expert and place_of, so nothing here reads a place it did not compute.
 */
#include "gen_moe_sort.h"

namespace {

using namespace gen_moe_sort;

/* The one-workgroup arm's workgroup: eight waves is what a single CU runs in one go here; more
 * would only lengthen the barrier chain. Its slot count is gen_moe_sort.h's kSmallSlots. */
constexpr int kSmallThreads = 256;

/* The tiled arm: slots a block owns, and how many tiles' columns the scan loads at once (one at a
 * time would be a dependent global round trip a tile). */
constexpr int kTile      = 256;
constexpr int kScanBatch = 8;

/* ================================================================== one workgroup, one launch */

__global__ __launch_bounds__(kSmallThreads) void scatter_small_kernel(
    const int32_t* __restrict__ ids, int32_t* __restrict__ sorted, int32_t* __restrict__ off,
    int32_t* __restrict__ cnt, int32_t T, int32_t n_expert, int32_t base, Protect prot) {
    __shared__ SortTables<kSmallSlots> l;
    /* A slot's place, read where the sort needs it: the same pure function of `expert_ids` the
     * tiled arm below computes in its own kernels. */
    auto slot = [&](int32_t i) -> int32_t {
        const int32_t e = local_expert(ids[i], base, n_expert);
        return e < 0 ? -1 : place_of(e, n_expert, prot);
    };
    scatter_small_sort<kSmallSlots, kSmallThreads>(sorted, off, cnt, T, n_expert, l, slot);
}

/* ================================================================== tiles, three launches */

/* Each tile's histogram, by place, into its row of the scratch plane. */
__global__ __launch_bounds__(kTile) void scatter_hist_kernel(
    const int32_t* __restrict__ ids, int32_t* __restrict__ bcnt, int32_t T, int32_t n_expert,
    int32_t base, Protect prot) {
    __shared__ int32_t h[kMaxExpert];
    const int32_t tid = (int32_t)threadIdx.x, b = (int32_t)blockIdx.x;
    for (int32_t e = tid; e < n_expert; e += kTile) h[e] = 0;
    __syncthreads();
    const int32_t i = b * kTile + tid;
    if (i < T) {
        const int32_t e = local_expert(ids[i], base, n_expert);
        if (e >= 0) atomicAdd(&h[place_of(e, n_expert, prot)], 1);
    }
    __syncthreads();
    for (int32_t e = tid; e < n_expert; e += kTile) bcnt[(size_t)b * n_expert + e] = h[e];
}

/* One thread a place: its column of the tile plane becomes, in place, the expert's count in the
 * tiles before each tile, and the column's total is the expert's count. The prefix over the places
 * then gives the offsets, exactly as the one-workgroup arm's does. Every sum here is over integers,
 * so the tiles and the places may be visited in any order. */
__global__ __launch_bounds__(kMaxExpert) void scatter_scan_kernel(
    int32_t* __restrict__ bcnt, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    int32_t n_tile, int32_t n_expert) {
    constexpr int NW = kMaxExpert / kWave;
    __shared__ int32_t wt[NW];
    const int32_t e = (int32_t)threadIdx.x, lane = e % kWave, wave = e / kWave;
    int32_t run = 0;
    if (e < n_expert) {
        for (int32_t b0 = 0; b0 < n_tile; b0 += kScanBatch) {
            /* Every load in bounds (past the end re-reads the last tile, then discarded), so no
             * load sits in a branch. */
            int32_t v[kScanBatch];
#pragma unroll
            for (int32_t k = 0; k < kScanBatch; ++k) {
                const int32_t b = b0 + k < n_tile ? b0 + k : n_tile - 1;
                v[k] = bcnt[(size_t)b * n_expert + e];
            }
#pragma unroll
            for (int32_t k = 0; k < kScanBatch; ++k) {
                if (b0 + k >= n_tile) break;
                bcnt[(size_t)(b0 + k) * n_expert + e] = run;
                run += v[k];
            }
        }
        cnt[e] = run;
    }
    const int32_t x = wave_incl_scan(run, lane);
    if (lane == kWave - 1) wt[wave] = x;
    __syncthreads();
    int32_t below = 0, tot = 0;
#pragma unroll
    for (int32_t w = 0; w < NW; ++w) {
        const int32_t c = wt[w];
        below += (w < wave) ? c : 0;
        tot   += c;
    }
    if (e < n_expert) off[e] = below + x - run;
    if (e == 0) off[n_expert] = tot;
}

/* A tile's slots placed. The expert's offset and its count in the earlier tiles are staged once a
 * block, and the rank inside the tile is the tile's places below this thread's -- every lane reads
 * the same word of `sid`, so the scan is a broadcast a step, at most kTile - 1 of them for the
 * price of stability. No two slots of a tile can want the same row, so each writes its own. */
__global__ __launch_bounds__(kTile) void scatter_place_kernel(
    const int32_t* __restrict__ ids, const int32_t* __restrict__ bcnt,
    const int32_t* __restrict__ off, int32_t* __restrict__ sorted, int32_t T, int32_t n_expert,
    int32_t base, Protect prot) {
    __shared__ int32_t sid[kTile];
    __shared__ int32_t s_off[kMaxExpert + 1];
    __shared__ int32_t s_bc[kMaxExpert];
    const int32_t tid = (int32_t)threadIdx.x, b = (int32_t)blockIdx.x;

    for (int32_t e = tid; e < n_expert; e += kTile) {
        s_off[e] = off[e];
        s_bc[e]  = bcnt[(size_t)b * n_expert + e];
    }
    if (tid == 0) s_off[n_expert] = off[n_expert];

    const int32_t i = b * kTile + tid;
    const int32_t l = (i < T) ? local_expert(ids[i], base, n_expert) : -1;
    const int32_t p = (l >= 0) ? place_of(l, n_expert, prot) : -1;
    sid[tid] = p;
    __syncthreads();

    const int32_t live = s_off[n_expert];
    if (i >= live && i < T) sorted[i] = -1;
    if (i >= T || p < 0) return;
    int32_t rank = 0;
    for (int32_t j = 0; j < tid; ++j) rank += (sid[j] == p);
    sorted[s_off[p] + s_bc[p] + rank] = i;
}

/* ================================================================== the geometry, and `protect` */

/* The slot count and the slice's expert count. M comes from the ids' extent, as libref takes it
 * (`numel(ids) / top_k`), because the tail of sorted_tok runs to T and the two sides have to agree
 * on where it starts; the declare-time call has no tensors, so there M * top_k stands in. */
int scatter_dims(const RadArgs* a, long long* T, long long* n_expert) {
    const RadTensor* ids = gen_opt(a, 0);
    *n_expert = gen_geti_or(a, "n_expert", 0);
    const long long top_k = gen_geti_or(a, "top_k", 0);
    if (*n_expert <= 0 || *n_expert > kMaxExpert || top_k <= 0) return GEN_NO(RAD_E_SHAPE);
    const long long n_ids = (ids && ids->data) ? gen_numel(ids)
                                               : gen_geti_or(a, "M", 0) * top_k;
    const long long M = n_ids / top_k;
    if (M <= 0) return GEN_NO(RAD_E_SHAPE);
    *T = M * top_k;
    /* Slots and tile bases are i32 in the kernels, and a tile overruns the last slot by kTile - 1:
     * an extent past this is a geometry the op cannot express, not one this library declines. */
    if (*T > 0x7fffffffLL - kTile) return GEN_NO(RAD_E_SHAPE);
    return RAD_OK;
}

}  /* namespace */

/* The tiled arm's per-tile histogram plane, [n_tile, n_expert]; the one-workgroup arm needs none,
 * which is also how a caller sees which of the two a geometry gets. */
extern "C" int64_t gen_rad_moe_scatter_scratch(const RadArgs* a) {
    if (!a) return RAD_E_INVAL;
    long long T = 0, n_expert = 0;
    const int rc = scatter_dims(a, &T, &n_expert);
    if (rc != RAD_OK) return rc;
    if (T <= kSmallSlots) return 0;
    const long long n_tile = (T + kTile - 1) / kTile;
    return n_tile * n_expert * (long long)sizeof(int32_t);
}

extern "C" int gen_rad_moe_scatter(const RadArgs* a, RadStream stream) {
    if (!a) return GEN_NO(RAD_E_INVAL);
    const RadTensor* ids    = gen_opt(a, 0);
    const RadTensor* sorted = gen_opt(a, 1);
    const RadTensor* off    = gen_opt(a, 2);
    const RadTensor* cnt    = gen_opt(a, 3);
    if (!ids || !sorted || !off || !cnt) return GEN_NO(RAD_E_INVAL);
    if (!ids->data || !sorted->data || !off->data || !cnt->data) return GEN_NO(RAD_E_INVAL);
    if (ids->dtype != RAD_I32 && ids->dtype != RAD_U32) return GEN_NO(RAD_E_DTYPE);
    if (sorted->dtype != RAD_I32 || off->dtype != RAD_I32 || cnt->dtype != RAD_I32)
        return GEN_NO(RAD_E_DTYPE);
    if (!rad_tensor_is_contiguous(ids) || !rad_tensor_is_contiguous(sorted) ||
        !rad_tensor_is_contiguous(off) || !rad_tensor_is_contiguous(cnt))
        return GEN_NO(RAD_E_STRIDE);

    long long T = 0, n_expert = 0;
    const int rc = scatter_dims(a, &T, &n_expert);
    if (rc != RAD_OK) return rc;
    if (gen_numel(sorted) < T) return GEN_NO(RAD_E_SHAPE);
    if (gen_numel(off) < n_expert + 1 || gen_numel(cnt) < n_expert) return GEN_NO(RAD_E_SHAPE);

    /* This rank's first expert, subtracted from every routed id so the sort runs over local
     * indices: the offsets, the counts and the weight tables are all local. 0 without expert
     * parallelism. */
    const long long base = gen_geti_or(a, "expert_base", 0);
    if (base < 0 || base > 0x7fffffffLL) return GEN_NO(RAD_E_SHAPE);
    Protect prot{};
    const int prc = protect_of(a, n_expert, &prot);
    if (prc != RAD_OK) return prc;

    const int32_t* idp = (const int32_t*)gen_p(ids);
    int32_t* sp = (int32_t*)gen_wp(sorted);
    int32_t* op = (int32_t*)gen_wp(off);
    int32_t* cp = (int32_t*)gen_wp(cnt);
    const hipStream_t st = (hipStream_t)stream;

    if (T <= kSmallSlots) {
        scatter_small_kernel<<<1, kSmallThreads, 0, st>>>(idp, sp, op, cp, (int32_t)T,
                                                          (int32_t)n_expert, (int32_t)base, prot);
        return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
    }

    const long long n_tile = (T + kTile - 1) / kTile;
    const int64_t need = n_tile * n_expert * (long long)sizeof(int32_t);
    if (!a->scratch || a->scratch_bytes < need) return GEN_NO(RAD_E_SCRATCH);
    int32_t* bcnt = (int32_t*)a->scratch;

    scatter_hist_kernel<<<(unsigned)n_tile, kTile, 0, st>>>(idp, bcnt, (int32_t)T,
                                                            (int32_t)n_expert, (int32_t)base, prot);
    scatter_scan_kernel<<<1, kMaxExpert, 0, st>>>(bcnt, op, cp, (int32_t)n_tile,
                                                  (int32_t)n_expert);
    scatter_place_kernel<<<(unsigned)n_tile, kTile, 0, st>>>(idp, bcnt, op, sp, (int32_t)T,
                                                             (int32_t)n_expert, (int32_t)base,
                                                             prot);
    return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}
