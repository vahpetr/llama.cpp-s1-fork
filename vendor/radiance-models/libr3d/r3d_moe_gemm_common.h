/* r3d_moe_gemm_common.h -- shared device helpers and run-walk setup for libr3d/ MoE GEMMs.
 *
 * Strictly local to libr3d/. Factors the identical per-block sorted-row gather, expert-run walk,
 * int4 nibble unpack, scale fold, and run-masked bf16 store across the r3d_moe_gemm_* kernels.
 */
#pragma once

#include <hip/hip_runtime.h>

#include "r3d.h"
#include "r3d_args.h"
#include "r3d_common.h"
#include "r3d_launch.h"
#include "r3d_codecs.h"
#include "r3d_moe_tab.h"

namespace r3d_moe {

constexpr int kGroup = 128;   // a scale block: one k tile, eight 16-wide wmma steps
constexpr int kPitch = 33;    // dwords a staged row: 33 mod 32 = 1, bank-free

__device__ __forceinline__ int32_t nib_i8(uint32_t nib)
{
    return (nib & 8u) ? (int32_t)nib - 16 : (int32_t)(nib & 7u);
}

__device__ __forceinline__ float bf16_f32(uint16_t h)
{
    return __builtin_bit_cast(float, uint32_t(h) << 16);
}

__device__ __forceinline__ _Float16 h16(uint32_t w)
{
    return __builtin_bit_cast(_Float16, (uint16_t)w);
}

/* Unpack 16 two's-complement int4 nibbles (8 bytes) into four packed i8x4 dwords for wmma_i8. */
__device__ __forceinline__ v4int unpack_i4x16(uint2 wp)
{
    int32_t v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int byt = j / 2;
        const bool high = (j & 1);
        const uint32_t byte = (byt < 4) ? ((wp.x >> (8 * byt)) & 0xFFu)
                                        : ((wp.y >> (8 * (byt - 4))) & 0xFFu);
        v[j] = nib_i8(high ? (byte >> 4) : (byte & 0xFu));
    }
    return v4int{
        (int)((uint32_t)(v[0] & 0xFF)  | (uint32_t)(v[1] & 0xFF) << 8 |
              (uint32_t)(v[2] & 0xFF) << 16 | (uint32_t)(v[3] & 0xFF) << 24),
        (int)((uint32_t)(v[4] & 0xFF)  | (uint32_t)(v[5] & 0xFF) << 8 |
              (uint32_t)(v[6] & 0xFF) << 16 | (uint32_t)(v[7] & 0xFF) << 24),
        (int)((uint32_t)(v[8] & 0xFF)  | (uint32_t)(v[9] & 0xFF) << 8 |
              (uint32_t)(v[10] & 0xFF) << 16 | (uint32_t)(v[11] & 0xFF) << 24),
        (int)((uint32_t)(v[12] & 0xFF) | (uint32_t)(v[13] & 0xFF) << 8 |
              (uint32_t)(v[14] & 0xFF) << 16 | (uint32_t)(v[15] & 0xFF) << 24)
    };
}

/* Populate the block's source-token map and contiguous expert runs in [r0, r1). */
__device__ __forceinline__ void setup_runs(
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, uint32_t r0, uint32_t r1,
    uint32_t tid, uint32_t mr, int T, int n_expert, int top_k, int a_sorted, int32_t* s_tok,
    int32_t* s_nruns, int32_t* s_rs, int32_t* s_re, int32_t* s_e)
{
    if (tid < mr) {
        const uint32_t i = r0 + tid;
        const int32_t f = (i < (uint32_t)T) ? sorted[i] : -1;
        s_tok[tid] = (f < 0) ? -1 : (a_sorted ? (int32_t)i : f / top_k);
    }
    if (tid == 0) {
        int nruns = 0, i = (int)r0 < off[0] ? off[0] : (int)r0;
        while (i < (int)r1) {
            int32_t ee = -1;
            for (int32_t x = 0; x < n_expert; ++x)
                if (off[x] <= i && i < off[x + 1]) ee = x;
            const int re = (ee < 0) ? (int)r1 : (int)(off[ee + 1] < r1 ? off[ee + 1] : r1);
            s_rs[nruns] = i; s_re[nruns] = re; s_e[nruns] = ee;
            ++nruns; i = re;
        }
        *s_nruns = nruns;
    }
    group_barrier();
}

/* Fold per-128-K-block scales: acc[g] += (float)sub[g] * sa * sw (libref's exact order). */
template <typename SubVec>
__device__ __forceinline__ void fold_scales(
    v8float& acc, const SubVec& sub, const float* __restrict__ a_scale, float sw,
    const int32_t* s_tok, uint32_t r0, int rs, int re, int as_ld, int b, uint32_t lane)
{
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int row = (int)(g * 2 + (lane >> 4));
        const int src = (rs <= (int)(r0 + row) && (int)(r0 + row) < re) ? s_tok[row]
                                                                        : s_tok[rs - (int)r0];
        const float sa = a_scale[(size_t)(src < 0 ? 0 : src) * as_ld + b];
        acc[g] += (float)sub[g] * sa * sw;
    }
}

/* Store only the run's rows, narrowed once to bf16. */
__device__ __forceinline__ void store_run(
    uint16_t* __restrict__ y, const v8float& acc, uint32_t r0, int rs, int re, uint32_t nc,
    int N, int y_ld, uint32_t lane)
{
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int row = (int)(g * 2 + (lane >> 4));
        const int m = (int)(r0 + row);
        if (rs <= m && m < re && nc < (uint32_t)N)
            y[(size_t)m * y_ld + nc] = f32_to_bf16(acc[g]);
    }
}

}  // namespace r3d_moe

#define R3D_MOE_LAUNCH_MR_WV(KERN_TMPL, grid, blk, stream, mrows, wv, ...)                         \
    do {                                                                                           \
        if ((mrows) == 8 && (wv) == 4)                                                             \
            KERN_TMPL<8, 4><<<(grid), (blk), 0, (hipStream_t)(stream)>>>(__VA_ARGS__);             \
        else if ((mrows) == 8)                                                                     \
            KERN_TMPL<8, 8><<<(grid), (blk), 0, (hipStream_t)(stream)>>>(__VA_ARGS__);             \
        else if ((wv) == 4)                                                                        \
            KERN_TMPL<16, 4><<<(grid), (blk), 0, (hipStream_t)(stream)>>>(__VA_ARGS__);            \
        else                                                                                       \
            KERN_TMPL<16, 8><<<(grid), (blk), 0, (hipStream_t)(stream)>>>(__VA_ARGS__);            \
    } while (0)
