/* r3d_ds41_walk.hip -- DeepSeek-V4.1's DSpark Markov walk over the whole vocabulary, one walk step on
 * one rank's vocabulary shard (op dspark_walk_step; specs and row in r3d_rows.cpp, operands in
 * r3d_shapes.cpp), ported verbatim from libr4d/r4d_ds41_walk.hip for RDNA3.
 *
 * The DSpark head proposes a block of `steps` tokens; position l's token is
 *
 *   tok[l] = argmax_v  logits[l][v] + sum_r pred[prev][r] * succ[v][r]       prev = anchor (l = 0), tok[l-1]
 *
 * over the WHOLE vocabulary (the reference, exllamav3 and vLLM), ties to the lower id. Under tensor
 * parallelism the head's logits are vocabulary-sharded, so each step is a per-rank partial argmax and
 * a cross-rank max: the plugin issues the all-gather of keys between steps (world > 1), and step l+1
 * reads every rank's.
 *
 * THE ARITHMETIC, fixed so a host reference reproduces it bit for bit:
 *   acc = 0; for r = 0 .. R-1: acc = fma(pred[prev][r], succ[v][r], acc)   (one thread a token, r ascending)
 *   score = logits[l][v] + acc                                            (f32, round to nearest)
 * pred / succ are bf16, widened exactly; an id outside [0, n_vocab) as predecessor contributes zeros.
 * A NaN score is never chosen; -0 counts as +0; no valid score at all gives token 0.
 *
 * THE KEY: (ordered bits of the score) << 32 | (~id), an unsigned 64-bit integer whose order is the
 * score's with ties to the lower id, so the rank-local reduction is one atomicMax per (block,
 * sequence) and the cross-rank one a max over the gathered keys: both are order-independent, so
 * every rank derives the same token from the same gathered bytes. Key 0 is "none". A key travels in
 * a 16-byte SLOT (f32: the key, then 8 bytes nobody reads), because the card's all-gather moves
 * whole 16-byte words a row; keys is [M, 4] f32 and the gathered prev [M, world * 4] f32.
 *
 * One thread a vocabulary column, 128 a block, every sequence of the call in passes of eight (their
 * predecessor rows staged in LDS as f32); form 0: a thread reads its succ row once a pass in 16-byte
 * pieces; form 1 (`form` 1): the block's rows come through LDS as whole 128-byte lines, the same
 * chain a thread. The fma chain, the key and the reduction are libr4d's own, so a row's bits do not
 * depend on the plugin; the helper renames are the library's (r4d_bf2f -> bf16_to_f32, r4d_u32x4 ->
 * r3d_u32x4, R4dV8 -> the local R3dV8 union).
 */
#include "r3d.h"
#include "r3d_args.h"
#include "r3d_codecs.h"
#include "r3d_common.h"

#include <hip/hip_runtime.h>

#include <climits>
#include <cstdint>
#include <type_traits>

namespace {

typedef unsigned short r3d_u16;

union R3dV8 { r3d_u32x4 v; r3d_u16 h[8]; };

constexpr int kWalkThreads = 128;
constexpr int kWalkWaves = kWalkThreads / 32;
constexpr int kWalkSeqs = 8;          // sequences a pass
constexpr int kWalkMaxRank = 512;

__device__ __forceinline__ unsigned walk_ord(unsigned b) {
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
/* The key of `score` at global id `gid`; 0 for a NaN score. */
__device__ __forceinline__ unsigned long long walk_key(float score, int gid) {
    unsigned b = __float_as_uint(score);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0ull;   // NaN: never chosen
    if ((b << 1) == 0u) b = 0u;                          // -0 -> +0
    return ((unsigned long long)walk_ord(b) << 32) | (unsigned long long)(~(unsigned)gid);
}
__device__ __forceinline__ int walk_token(unsigned long long k) {
    return k ? (int)(~(unsigned)(k & 0xffffffffull)) : 0;
}
__device__ __forceinline__ unsigned long long walk_umax(unsigned long long a, unsigned long long b) {
    return a > b ? a : b;
}
/* The wave's largest key (wave32), every lane. */
__device__ __forceinline__ unsigned long long walk_wave_max(unsigned long long k) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned hi = __shfl_xor((unsigned)(k >> 32), o, 32);
        const unsigned lo = __shfl_xor((unsigned)(k & 0xffffffffull), o, 32);
        k = walk_umax(k, ((unsigned long long)hi << 32) | lo);
    }
    return k;
}

/* STAGED (form 1): the block's 128 succ rows go through LDS in 64-element chunks, each chunk read from
 * global memory as whole 128-byte lines (16 bytes a lane, eight lanes a row) one chunk ahead in registers, then
 * every thread runs ITS id's fma chain over the chunk from LDS: the same chain, r ascending, as form 0 (which reads
 * its own row in 16-byte pieces, 512 bytes apart across a wave's lanes), so the same bits. The LDS rows are 33 dwords
 * apart, so a wave's 32 rows sit in 32 different banks on the reads and a piece's four dwords on the writes. */
constexpr int kStageElems = 64;                       // bf16 a row a chunk
constexpr int kStagePitch = kStageElems / 2 + 1;      // dwords a row in LDS (33: bank-free)
constexpr int kStagePieces = kWalkThreads * kStageElems / 8 / kWalkThreads;   // 16-byte pieces a thread a chunk (8)
constexpr int kStageMaxRank = 256;                    // form 1's predecessor rows in LDS (8 KB): more LDS, fewer waves

template <bool STAGED, bool HAS_MM>
__global__ __launch_bounds__(kWalkThreads) void dspark_walk_step_kernel(
    const float* __restrict__ logits, long lpitch, const int* __restrict__ anchor, long astride,
    const unsigned long long* __restrict__ prev, long ppitch, int world,
    const r3d_u16* __restrict__ pred, const r3d_u16* __restrict__ succ,
    unsigned long long* __restrict__ keys, long kpitch, int* __restrict__ tokens, long tpitch,
    int S, int step, int steps, int R, int V, int N, int voff, int succ_voff,
    const void* __restrict__ mm_r, unsigned mm_r_dt, const void* __restrict__ mm_t, unsigned mm_t_dt) {
    __shared__ float su[kWalkSeqs * (STAGED ? kStageMaxRank : kWalkMaxRank)];
    __shared__ int sprev[kWalkSeqs];
    __shared__ unsigned long long sbest[kWalkSeqs * kWalkWaves];
    __shared__ unsigned sw[STAGED ? kWalkThreads * kStagePitch : 1];
    float mr0 = 0, mr1 = 0, mr2 = 0, mr3 = 0, mt0 = 0, mt1 = 0, mt2 = 0, mt3 = 0;
    if constexpr (HAS_MM) {
        auto ld4 = [](const void* p, unsigned dt, int idx) -> float {
            return dt == RAD_F32 ? ((const float*)p)[idx] : bf16_to_f32(((const r3d_u16*)p)[idx]);
        };
        mr0 = ld4(mm_r, mm_r_dt, 0); mr1 = ld4(mm_r, mm_r_dt, 1);
        mr2 = ld4(mm_r, mm_r_dt, 2); mr3 = ld4(mm_r, mm_r_dt, 3);
        mt0 = ld4(mm_t, mm_t_dt, 0); mt1 = ld4(mm_t, mm_t_dt, 1);
        mt2 = ld4(mm_t, mm_t_dt, 2); mt3 = ld4(mm_t, mm_t_dt, 3);
    }
    const int tid = threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int j = blockIdx.x * kWalkThreads + tid;
    const bool live = step < steps && j < N;

    for (int g0 = 0; g0 < S; g0 += kWalkSeqs) {
        const int ng = S - g0 < kWalkSeqs ? S - g0 : kWalkSeqs;
        if (tid < ng) {
            const int s = g0 + tid;
            int p;
            if (step == 0) {
                p = anchor[(long)s * astride];
            } else {
                unsigned long long k = 0ull;
                for (int w = 0; w < world; ++w) k = walk_umax(k, prev[(long)s * ppitch + 2 * w]);
                p = walk_token(k);
                if (blockIdx.x == 0) tokens[(long)s * tpitch + step - 1] = p;
            }
            sprev[tid] = p;
        }
        if (step == steps) continue;   // the last merge only (one block): nothing to score
        __syncthreads();
        for (int i = tid; i < ng * R; i += kWalkThreads) {
            const int sl = i / R, r = i - sl * R;
            const int p = sprev[sl];
            su[sl * R + r] = (p >= 0 && p < V) ? bf16_to_f32(pred[(long)p * R + r]) : 0.0f;
        }
        __syncthreads();

        float acc[kWalkSeqs];
#pragma unroll
        for (int sl = 0; sl < kWalkSeqs; ++sl) acc[sl] = 0.0f;
        if constexpr (STAGED) {
            const int base = blockIdx.x * kWalkThreads;
            const int nrows = N - base < kWalkThreads ? N - base : kWalkThreads;
            const int nch = (R + kStageElems - 1) / kStageElems;
            r3d_u32x4 pre[kStagePieces];
            /* chunk c's pieces of this thread: piece q = p * 128 + tid -> row q / 8, 16-byte column q % 8, so a wave
             * reads four rows' 128-byte chunk lines whole; R a multiple of 32 makes a chunk 4 or 8 pieces a row. */
            auto load = [&](int c) {
                const int n4 = (R - c * kStageElems) / 8 < 8 ? (R - c * kStageElems) / 8 : 8;
#pragma unroll
                for (int p = 0; p < kStagePieces; ++p) {
                    const int q = p * kWalkThreads + tid, row = q >> 3, c4 = q & 7;
                    r3d_u32x4 z = { 0u, 0u, 0u, 0u };
                    if (row < nrows && c4 < n4)
                        z = *(const r3d_u32x4*)(succ + (long)(succ_voff + base + row) * R + c * kStageElems + c4 * 8);
                    pre[p] = z;
                }
            };
            load(0);
            for (int c = 0; c < nch; ++c) {
                __syncthreads();   // the previous chunk's reads are done
#pragma unroll
                for (int p = 0; p < kStagePieces; ++p) {
                    const int q = p * kWalkThreads + tid, row = q >> 3, c4 = q & 7;
                    unsigned* d = sw + row * kStagePitch + c4 * 4;
                    d[0] = pre[p].x; d[1] = pre[p].y; d[2] = pre[p].z; d[3] = pre[p].w;
                }
                if (c + 1 < nch) load(c + 1);
                __syncthreads();
                if (live) {
                    const int nd = (R - c * kStageElems) / 2 < kStageElems / 2 ? (R - c * kStageElems) / 2 : kStageElems / 2;
                    const unsigned* wr = sw + tid * kStagePitch;
                    for (int dd = 0; dd < nd; ++dd) {
                        const unsigned w2 = wr[dd];
                        const float w0 = bf16_to_f32((r3d_u16)(w2 & 0xffffu)), w1 = bf16_to_f32((r3d_u16)(w2 >> 16));
                        const int r = c * kStageElems + 2 * dd;
#pragma unroll
                        for (int sl = 0; sl < kWalkSeqs; ++sl) {
                            if (sl < ng) {
                                acc[sl] = __fmaf_rn(su[sl * R + r], w0, acc[sl]);
                                acc[sl] = __fmaf_rn(su[sl * R + r + 1], w1, acc[sl]);
                            }
                        }
                    }
                }
            }
        } else if (live) {
            const r3d_u16* __restrict__ w = succ + (long)(succ_voff + j) * R;
            /* R is a multiple of 32: four 16-byte pieces of the row in flight. */
#pragma unroll 4
            for (int r0 = 0; r0 < R; r0 += 8) {
                R3dV8 v;
                v.v = *(const r3d_u32x4*)(w + r0);
                float wf[8];
#pragma unroll
                for (int q = 0; q < 8; ++q) wf[q] = bf16_to_f32(v.h[q]);
#pragma unroll
                for (int sl = 0; sl < kWalkSeqs; ++sl) {
                    if (sl < ng) {
                        const float* u = su + sl * R + r0;
#pragma unroll
                        for (int q = 0; q < 8; ++q) acc[sl] = __fmaf_rn(u[q], wf[q], acc[sl]);
                    }
                }
            }
        }
#pragma unroll
        for (int sl = 0; sl < kWalkSeqs; ++sl) {
            if (sl < ng) {
                unsigned long long k = 0ull;
                if (live) {
                    float v = logits[(long)((g0 + sl) * steps + step) * lpitch + j] + acc[sl];
                    if constexpr (HAS_MM) {
                        const float d0 = fmaxf(0.0f, mr0 - v);
                        const float d1 = fmaxf(0.0f, v - mr1);
                        const float d2 = fmaxf(0.0f, mr2 - v);
                        const float d3 = fmaxf(0.0f, v - mr3);
                        v = v + mt0 * d0 + mt1 * d1 + mt2 * d2 * d2 + mt3 * d3 * d3;
                    }
                    k = walk_key(v, voff + j);
                }
                k = walk_wave_max(k);
                if (lane == 0) sbest[sl * kWalkWaves + wave] = k;
            }
        }
        __syncthreads();
        if (tid < ng) {
            unsigned long long k = 0ull;
            for (int w = 0; w < kWalkWaves; ++w) k = walk_umax(k, sbest[tid * kWalkWaves + w]);
            if (k) atomicMax(&keys[(long)(g0 + tid) * kpitch], k);
        }
        __syncthreads();   // sprev / su / sbest are the next pass's
    }
}

}  // namespace

/* ------------------------------------------------------------------ plugin entry */
enum { WK_LOGITS = 0, WK_ANCHOR, WK_PREV, WK_PRED, WK_SUCC, WK_KEYS, WK_TOKENS, WK_MM_R, WK_MM_T };

/* An f32 [rows, 2 * width] plane read as [rows, width] u64 (a key slot is two of them): its row pitch in u64,
 * or -1. */
static long long wk_u64_plane(const RadTensor* t, long long rows, long long width) {
    if (!t || !t->data || t->dtype != RAD_F32 || t->rank != 2) return -1;
    if (t->shape[0] < rows || t->shape[1] < 2 * width) return -1;
    const long long p = r3d_row_pitch(t);
    if (p < 2 * width || (p & 1) || ((uintptr_t)t->data & 7)) return -1;
    return p / 2;
}

extern "C" int r3d_rad_dspark_walk_step(const RadArgs* a, RadStream stream) {
    const RadTensor* logits = r3d_opt(a, WK_LOGITS);
    const RadTensor* anchor = r3d_opt(a, WK_ANCHOR);
    const RadTensor* prev = r3d_opt(a, WK_PREV);
    const RadTensor* pred = r3d_opt(a, WK_PRED);
    const RadTensor* succ = r3d_opt(a, WK_SUCC);
    const RadTensor* keys = r3d_opt(a, WK_KEYS);
    const RadTensor* tokens = r3d_opt(a, WK_TOKENS);
    const RadTensor* mm_r = r3d_opt(a, WK_MM_R);
    const RadTensor* mm_t = r3d_opt(a, WK_MM_T);
    if (!logits || !anchor || !pred || !succ || !tokens || ((mm_r == nullptr) != (mm_t == nullptr)))
        return RAD_E_INVAL;
    if (mm_r) {
        auto mm_ok = [](const RadTensor* t) {
            return (t->dtype == RAD_F32 || t->dtype == RAD_BF16) && r3d_contig(t) && r3d_numel(t) >= 4;
        };
        if (!mm_ok(mm_r) || !mm_ok(mm_t)) return RAD_E_SHAPE;
    }

    const long long step = r3d_geti_or(a, "step", -1), steps = r3d_geti_or(a, "steps", 0);
    const long long R = r3d_geti_or(a, "rank", 0), V = r3d_geti_or(a, "n_vocab", 0);
    const long long N = r3d_geti_or(a, "N", 0), voff = r3d_geti_or(a, "vocab_off", 0);
    const long long world = r3d_geti_or(a, "world", 1), astride = r3d_geti_or(a, "anchor_stride", 1);
    /* form 0: a thread reads its own succ row (16-byte pieces); 1: the block's rows staged through LDS as whole lines.
     * The same fma chain a id, the same bits. */
    const long long form = r3d_geti_or(a, "form", 0);
    const long long succ_sharded = r3d_geti_or(a, "succ_sharded", 0);
    if (form < 0 || form > 1 || succ_sharded < 0 || succ_sharded > 1) return RAD_E_INVAL;
    if (steps < 1 || steps > INT_MAX || step < 0 || step > steps || R < 32 || R > kWalkMaxRank || R % 32 ||
        V < 1 || V > INT_MAX - 1 || N < 0 || voff < 0 || voff + N > V || world < 1 || world > 64 || astride < 1)
        return RAD_E_INVAL;

    if (tokens->dtype != RAD_I32 || tokens->rank != 2 || tokens->shape[1] < steps) return RAD_E_SHAPE;
    const long long S = tokens->shape[0], tpitch = r3d_row_pitch(tokens);
    if (S < 1 || S > INT_MAX / steps || tpitch < steps) return RAD_E_SHAPE;
    if (anchor->dtype != RAD_I32 || !r3d_contig(anchor) || r3d_numel(anchor) < (S - 1) * astride + 1)
        return RAD_E_SHAPE;
    const long long succ_rows = succ_sharded ? N : V;
    if (pred->dtype != RAD_BF16 || succ->dtype != RAD_BF16 || !r3d_contig(pred) || !r3d_contig(succ) ||
        r3d_numel(pred) < V * R || r3d_numel(succ) < succ_rows * R || ((uintptr_t)succ->data & 15))
        return RAD_E_SHAPE;
    const int succ_voff = succ_sharded ? 0 : (int)voff;
    long long ppitch = 0, kpitch = 0, lpitch = 0;
    if (step > 0 && (ppitch = wk_u64_plane(prev, S, 2 * world)) < 0) return RAD_E_SHAPE;
    if (step < steps) {
        if ((kpitch = wk_u64_plane(keys, S, 2)) < 0) return RAD_E_SHAPE;
        if (logits->dtype != RAD_F32 || logits->rank != 2 || logits->shape[0] < S * steps ||
            logits->shape[1] < N || (lpitch = r3d_row_pitch(logits)) < N || lpitch < 1)
            return RAD_E_SHAPE;
    }
    /* A rank whose shard is empty still merges and writes the tokens: one block. */
    const unsigned blocks = step < steps && N > 0 ? (unsigned)((N + kWalkThreads - 1) / kWalkThreads) : 1u;
    const float* lg = (const float*)logits->data;
    const unsigned long long* pv = step > 0 ? (const unsigned long long*)prev->data : nullptr;
    unsigned long long* ks = step < steps ? (unsigned long long*)keys->data : nullptr;
    /* form 1 holds the predecessor rows of a rank up to 256 (DeepSeek-V4.1's); past it form 0 runs, the same bits */
    const bool staged = form == 1 && R <= kStageMaxRank;
    const bool has_mm = mm_r != nullptr && step < steps;
    auto launch = [&](auto st_tag, auto mm_tag) {
        constexpr bool ST = decltype(st_tag)::value;
        constexpr bool MM = decltype(mm_tag)::value;
        hipLaunchKernelGGL((dspark_walk_step_kernel<ST, MM>), dim3(blocks), dim3(kWalkThreads), 0, (hipStream_t)stream,
                           lg, (long)lpitch, (const int*)anchor->data, (long)astride, pv, (long)ppitch, (int)world,
                           (const r3d_u16*)pred->data, (const r3d_u16*)succ->data, ks, (long)kpitch,
                           (int*)tokens->data, (long)tpitch, (int)S, (int)step, (int)steps, (int)R, (int)V, (int)N,
                           (int)voff, succ_voff, mm_r ? mm_r->data : nullptr, mm_r ? mm_r->dtype : 0u,
                           mm_t ? mm_t->data : nullptr, mm_t ? mm_t->dtype : 0u);
    };
    if (staged) {
        if (has_mm) launch(std::true_type{}, std::true_type{});
        else        launch(std::true_type{}, std::false_type{});
    } else {
        if (has_mm) launch(std::false_type{}, std::true_type{});
        else        launch(std::false_type{}, std::false_type{});
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}