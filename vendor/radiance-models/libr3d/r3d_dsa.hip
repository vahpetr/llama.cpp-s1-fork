/* r3d_dsa.hip -- the Lightning Indexer's block score, ported from libr4d/r4d_dsa.hip for RDNA3.
 *
 *     out[r, b] = ( sum_h relu( q[r, h, :] . k[page(r, b), :] ) * qs[r, h] * gate[r, h] )
 *                 * ks[page(r, b)] / 64          (or -INFINITY for a dead block)
 *
 * over the paged E4M3 key cache, two waves covering all 32 heads and reusing the query across
 * `kScoreTiles` 16-key tiles, one up to 32 blocks and two past them.
 *
 * RDNA4 -> RDNA3: libr4d keeps the FP8 dot products on WMMA (v_wmma 16x16x16 fp8, a gfx12 unit);
 * gfx11 has no fp8 matrix unit and no fp8 convert instruction. The dot is therefore vectorised:
 * every E4M3 code decodes exactly to its f32 value (r3d_codecs.h's software decode, the same one
 * the mla_attn E4M3 rows run), the products of two three-mantissa-bit values are exact in f32,
 * and only the accumulation order differs from the WMMA fragment's -- the row's own value checks
 * verify the result inside the family bound, as they do for every WMMA-to-vectorised port here.
 * The kernel keeps libr4d's structure whole: the query and the key tiles stage into the same
 * 136-byte-pitch LDS rows, the per-head coefficients fold only after the per-head ReLU, the two
 * waves' partials merge in wave order, and the dead-block and sequence-lookup paths are the
 * library's own. The rebase kernel (the step's cu rebased to a part's first row) is verbatim.
 */
#include "r3d.h"
#include "r3d_args.h"
#include "r3d_common.h"
#include "r3d_codecs.h"
#include "r3d_launch.h"

#include <hip/hip_runtime.h>

#include <climits>
#include <cstdint>

namespace {

struct ScoreMeta {
    long qr, qh, qsr, qsc, gr, gc, kr, ksr, btr, btc, cur, ncr, op;
    int rows, blocks, seqs, pages, row0;
};
__device__ uint32_t bytes4(const uint8_t* p) {
    if (!((uintptr_t)p & 3)) return *(const uint32_t*)p;
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
/* Two E4M3 codes in one dword (bytes 0,1, or HI, bytes 2,3) to two f32 -- mirrors
 * r3d_ds41_sparse.hip's ds_e4m3x2 (anonymous namespace, separate translation unit, no clash).
 * v_cvt_pk_f32_fp8 is exact for E4M3 (four exponent and three mantissa bits fit f32), and the
 * software fallback e4m3_to_f32 (r3d_codecs.h) is the very decode this kernel's scalar loop
 * called, bit-identical to it, so both paths give the same f32 values the per-byte software
 * decode did. */
template <bool HI>
__device__ __forceinline__ float2 ds_e4m3x2(uint32_t c) {
#if __has_builtin(__builtin_amdgcn_cvt_pk_f32_fp8)
    const auto v = __builtin_amdgcn_cvt_pk_f32_fp8((int)c, HI);
    return make_float2(v[0], v[1]);
#else
    const uint32_t s = HI ? 16u : 0u;
    return make_float2(e4m3_to_f32((uint8_t)(c >> s)), e4m3_to_f32((uint8_t)(c >> (s + 8u))));
#endif
}
/* Two waves cover all 32 heads and reuse the query across `kScoreTiles` 16-key tiles, one up to 32
 * blocks and two past them. The FP8 dot products are vectorised f32 (the header's note); scales
 * and the signed per-head gates fold only after the per-head ReLU. The query operands start at a
 * part's first row, so only the sequence lookup sees the step row (`row0 + r`). */
template <int kScoreTiles>
__global__ void dsa_score_kernel(const uint8_t* q, const float* qs, const float* gate,
                                 const uint8_t* k, const float* ks, const int* bt, const int* cu,
                                 const int* nc, float* out, ScoreMeta m) {
    constexpr int kScoreKeys = 16 * kScoreTiles;
    __shared__ __align__(16) uint8_t qa[32 * 136], kb[kScoreKeys * 136];
    __shared__ int seq, pages[kScoreKeys];
    __shared__ float scales[kScoreKeys], coefficients[32], partial[2][kScoreKeys];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int r = blockIdx.y, b0 = blockIdx.x * kScoreKeys;
    if (!tid) {
        seq = -1;
        for (int s = 0; s < m.seqs; ++s)
            if (m.row0 + r >= cu[(long)s * m.cur] && m.row0 + r < cu[(long)(s + 1) * m.cur]) {
                seq = s;
                break;
            }
    }
    __syncthreads();
    const int live = seq >= 0 ? min(nc[(long)seq * m.ncr], m.blocks) : 0;
    if (b0 >= live) {
        for (int i = tid; i < kScoreKeys; i += 64)
            if (b0 + i < m.blocks) out[(long)r * m.op + b0 + i] = -INFINITY;
        return;
    }
    for (int i = tid; i < kScoreKeys; i += 64) {
        const int b = b0 + i;
        int p = seq >= 0 && b < m.blocks && b < nc[(long)seq * m.ncr]
                    ? bt[(long)seq * m.btr + b * m.btc]
                    : -1;
        if (p >= m.pages) p = -1;
        pages[i] = p;
        scales[i] = p >= 0 ? ks[(long)p * m.ksr] : 0;
    }
    if (tid < 32)
        coefficients[tid] = qs[(long)r * m.qsr + tid * m.qsc] * gate[(long)r * m.gr + tid * m.gc];
    for (int j = tid; j < 32 * 32; j += 64) {
        const int h = j / 32, d = (j % 32) * 4;
        *(uint32_t*)(qa + h * 136 + d) = bytes4(q + (long)r * m.qr + (long)h * m.qh + d);
    }
    __syncthreads();
    for (int j = tid; j < kScoreKeys * 32; j += 64) {
        const int b = j / 32, d = (j % 32) * 4, p = pages[b];
        *(uint32_t*)(kb + b * 136 + d) = p >= 0 ? bytes4(k + (long)p * m.kr + d) : 0;
    }
    __syncthreads();
    /* The vectorised dot: one thread a (wave, key) pair, the wave's 16 heads' relu(dot)*coeff
     * summed in head order -- the same 32 terms the WMMA path's fragment exchange and the two
     * partials add, in a different f32 order. */
    for (int i = tid; i < 2 * kScoreKeys; i += 64) {
        const int w = i / kScoreKeys, t = i % kScoreKeys;
        float value = 0;
        for (int hh = 0; hh < 16; ++hh) {
            const int h = w * 16 + hh;
            float dot = 0;
            /* Dword LDS reads and the pair fp8 decode. The row pitch 136 is a multiple of four
             * and the rows are 16-aligned, so h*136 + 4*j is dword-aligned; the four adds per
             * dword run in d order -- pair 0 for d = 4j, 4j+1, pair 1 for 4j+2, 4j+3 -- so the
             * f32 add sequence is exactly the scalar loop's. The decoded values are the same
             * exact f32 the per-byte software decode produced (the pk convert is exact for
             * E4M3, and the fallback is e4m3_to_f32 itself), so the accumulation order and the
             * bits are unchanged -- only the instruction count drops. */
            for (int j = 0; j < 32; ++j) {
                const uint32_t a = *reinterpret_cast<const uint32_t*>(qa + h * 136 + 4 * j);
                const uint32_t b = *reinterpret_cast<const uint32_t*>(kb + t * 136 + 4 * j);
                const float2 a0 = ds_e4m3x2<false>(a);      /* d = 4j, 4j + 1     */
                const float2 a1 = ds_e4m3x2<true>(a);       /* d = 4j + 2, 4j + 3 */
                const float2 b0 = ds_e4m3x2<false>(b);
                const float2 b1 = ds_e4m3x2<true>(b);
                dot += a0.x * b0.x;
                dot += a0.y * b0.y;
                dot += a1.x * b1.x;
                dot += a1.y * b1.y;
            }
            value += fmaxf(dot, 0.0f) * coefficients[h];
        }
        partial[w][t] = value;
    }
    __syncthreads();
    for (int i = tid; i < kScoreKeys; i += 64)
        if (b0 + i < m.blocks)
            out[(long)r * m.op + b0 + i] =
                pages[i] >= 0 ? (partial[0][i] + partial[1][i]) * scales[i] * 0.015625f : -INFINITY;
}
/* The step's cu rebased to a part's first row: an op that reads cu over the part's own rows
 * (qsa_select) then finds each row's sequence unchanged. */
__global__ void dsa_rebase_kernel(const int* cu, int* out, long cs, long os, int n, int row0) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[(long)i * os] = cu[(long)i * cs] - row0;
}
/* The launch r4d_emit gives: status from hipGetLastError, returned straight from the body. */
#define DSA_EMIT(stream, kern, grid, block, ...)                                           \
    do {                                                                                   \
        kern<<<grid, block, 0, (hipStream_t)stream>>>(__VA_ARGS__);                        \
        if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;                          \
    } while (0)
int score_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return RAD_E_INVAL;
    RadTensor q = a->t[0], qs = a->t[1], g = a->t[2];
    RadTensor k = a->t[3], ks = a->t[4];
    const bool packed = k.dtype == RAD_U8;
    if (packed) {
        if (ks.data || k.rank != 4 || k.shape[1] != 1 || k.shape[2] != 4 || k.shape[3] != 34 ||
            k.stride[3] != 1 || k.stride[2] != 34 || k.stride[0] < 136 || k.stride[0] % 4 ||
            ((uintptr_t)k.data & 3))
            return RAD_E_SHAPE;
        ks = {};
        ks.data = k.data ? (uint8_t*)k.data + 128 : nullptr;
        ks.dtype = RAD_F32;
        ks.rank = 1;
        ks.shape[0] = k.shape[0];
        ks.stride[0] = k.stride[0] / 4;
        k.dtype = RAD_F8E4M3;
        k.rank = 2;
        k.shape[1] = 128;
        k.stride[1] = 1;
    }
    const auto &bt = a->t[5], &cu = a->t[6], &nc = a->t[7], &o = a->t[8];
    const RadTensor* cu_part = rad_arg_in(a, 9);
    const long long part = r3d_geti_or(a, "row_part", -1);
    if (q.rank == 2 && qs.rank == 2 && qs.shape[1] == 1 && g.rank == 2 &&
        q.shape[0] == g.shape[0] * 32 && qs.shape[0] == q.shape[0]) {
        q.rank = 3;
        q.shape[0] = g.shape[0];
        q.shape[2] = q.shape[1];
        q.shape[1] = 32;
        q.stride[2] = q.stride[1];
        q.stride[1] = q.stride[0];
        q.stride[0] *= 32;
        qs.shape[0] = g.shape[0];
        qs.shape[1] = 32;
        qs.stride[1] = qs.stride[0];
        qs.stride[0] *= 32;
    }
    /* A part scores o's rows from step row part * rows; the query operands span the step. */
    const long long rows = o.rank == 2 ? o.shape[0] : 0, row0 = part > 0 ? part * rows : 0;
    if (part >= 0) {
        if (q.rank != 3 || qs.rank != 2 || g.rank != 2 || rows < 1 || part > INT_MAX / rows ||
            q.shape[0] < row0 + rows || qs.shape[0] != q.shape[0] || g.shape[0] != q.shape[0])
            return RAD_E_SHAPE;
        if (q.data && qs.data && g.data) {
            q.data = (uint8_t*)q.data + row0 * q.stride[0];
            qs.data = (float*)qs.data + row0 * qs.stride[0];
            g.data = (float*)g.data + row0 * g.stride[0];
        }
        q.shape[0] = qs.shape[0] = g.shape[0] = rows;
    }
    if (cu_part) {
        if (part < 0) return RAD_E_INVAL;
        if (cu_part->dtype != RAD_I32) return RAD_E_DTYPE;
        if (cu_part->rank != 1 || cu_part->shape[0] != cu.shape[0] || cu_part->stride[0] < 1)
            return RAD_E_SHAPE;
    }
    if (q.dtype != RAD_F8E4M3 || k.dtype != RAD_F8E4M3 || qs.dtype != RAD_F32 ||
        g.dtype != RAD_F32 || ks.dtype != RAD_F32 || o.dtype != RAD_F32 || bt.dtype != RAD_I32 ||
        cu.dtype != RAD_I32 || nc.dtype != RAD_I32)
        return RAD_E_DTYPE;
    for (int i = 0; i < 9; ++i)
        if (!(packed && i == 4) && !a->t[i].data) return RAD_E_INVAL;
    if (r3d_geti_or(a, "n", 0) != 128 || r3d_geti_or(a, "heads", 0) != 32 || q.rank != 3 ||
        q.shape[0] < 1 || q.shape[0] > 65535 || q.shape[1] != 32 || q.shape[2] != 128 ||
        q.stride[2] != 1 || q.stride[1] < 128 || q.stride[0] < 32 * q.stride[1] || qs.rank != 2 ||
        g.rank != 2 || qs.shape[0] != q.shape[0] || g.shape[0] != q.shape[0] || qs.shape[1] != 32 ||
        g.shape[1] != 32 || qs.stride[1] < 1 || g.stride[1] < 1 ||
        qs.stride[0] < 32 * qs.stride[1] || g.stride[0] < 32 * g.stride[1] || k.rank != 2 ||
        k.shape[0] < 1 || k.shape[0] > INT_MAX || k.shape[1] != 128 || k.stride[1] != 1 ||
        k.stride[0] < 128 || ks.rank != 1 || ks.shape[0] != k.shape[0] || ks.stride[0] < 1 ||
        bt.rank != 2 || bt.shape[0] < 1 || bt.shape[0] > INT_MAX || bt.stride[1] < 1 ||
        cu.rank != 1 || cu.shape[0] != bt.shape[0] + 1 || nc.rank != 1 ||
        nc.shape[0] != bt.shape[0] || cu.stride[0] < 1 || nc.stride[0] < 1 || o.rank != 2 ||
        o.shape[0] != q.shape[0] || o.shape[1] < 1 || o.shape[1] > INT_MAX - 15 ||
        o.shape[1] > bt.shape[1] || o.stride[1] != 1 || o.stride[0] < o.shape[1] ||
        bt.stride[0] < bt.shape[1] * bt.stride[1])
        return RAD_E_SHAPE;
    ScoreMeta m{ q.stride[0],      q.stride[1],    qs.stride[0], qs.stride[1],    g.stride[0],
                 g.stride[1],      k.stride[0],    ks.stride[0], bt.stride[0],    bt.stride[1],
                 cu.stride[0],     nc.stride[0],   o.stride[0],  (int)q.shape[0], (int)o.shape[1],
                 (int)bt.shape[0], (int)k.shape[0], (int)row0 };
    if (cu_part)
        DSA_EMIT(stream, dsa_rebase_kernel, dim3(1), dim3(64),
                 (const int*)cu.data, (int*)cu_part->data, cu.stride[0],
                 cu_part->stride[0], (int)cu.shape[0], (int)row0);
#define SCORE(NT)                                                                                  \
    DSA_EMIT(stream, dsa_score_kernel<NT>, dim3((m.blocks + 16 * NT - 1) / (16 * NT), m.rows),     \
             dim3(64), (const uint8_t*)q.data, (const float*)qs.data, (const float*)g.data,        \
             (const uint8_t*)k.data, (const float*)ks.data, (const int*)bt.data,                    \
             (const int*)cu.data, (const int*)nc.data, (float*)o.data, m)
    if (m.blocks <= 32) {
        SCORE(1);
        return RAD_OK;
    }
    SCORE(2);
    return RAD_OK;
#undef SCORE
}

}  /* namespace */

extern "C" int r3d_rad_dsa_score(const RadArgs* a, RadStream stream) {
    return score_body(a, stream);
}