#include <hip/hip_runtime.h>
#include "halo_args.h"
#include "halo_common.h"
#include "halo_emit.h"
#include "halo_fwht.h"
#include "halo_q8.h"
#include "halo_fp8_wmma.h"
#include "halo_dt16.h"      // fp8x16_to_16x8w, the 16-wide gfx1151 fragment
#include "halo_wmma.h"
#include <climits>

namespace {
struct ScoreMeta {
    long qr, qh, qsr, qsc, gr, gc, kr, ksr, btr, btc, cur, ncr, op;
    int rows, blocks, seqs, pages, row0;
};
__device__ uint32_t bytes4(const uint8_t* p) {
    if (!((uintptr_t)p & 3)) return *(const uint32_t*)p;
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
/* The lane's sixteen E4M3 codes at `p` (dims d .. d+15 of one row), widened exactly to the 16-bit
 * operand of halo_wmma.h. The rows are 136 bytes apart, so an odd row is only 8-byte aligned: two
 * uint2 loads rather than one uint4. Exact in either format (E4M3 has 3 mantissa bits), so f16's
 * one-instruction pack is what the score path takes. */
typedef DT16<1> DsaD;
typedef DsaD::frag dsa_frag16;
__device__ __forceinline__ dsa_frag16 dsa_fp8_frag(const uint8_t* __restrict__ p) {
    const uint2 a = *(const uint2*)p, b = *(const uint2*)(p + 8);
    uint32_t w8[8];
    fp8x16_to_16x8w<DsaD>(make_uint4(a.x, a.y, b.x, b.y), w8);
    return DsaD::mk(w8);
}

/* Two waves cover all 32 heads and reuse the query across `kScoreTiles` 16-key tiles, one up to 32
 * blocks and two past them. FP8 dot products stay on WMMA; scales and the signed per-head gates
 * fold only after the per-head ReLU. The query operands start at a part's first row, so only the
 * sequence lookup sees the step row (`row0 + r`). */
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
    // gfx1151: a lane holds the WHOLE 16-wide k run of its fragment row (column), so a gather is
    // 16 consecutive E4M3 codes widened through halo_dt16.h's fp8x16_to_16x8w, not 8 codes split
    // across the lane half-pair. The A row is the head, the B column the key; the accumulator's
    // element e belongs to row 2*e + (lane>>4) (halo_wmma.h), so the gate below indexes the head
    // by 2*e + h rather than by the gfx12 form's 8*h + e.
    v8f acc[kScoreTiles];
    const int aoff = (wave * 16 + (lane & 15)) * 136;   // this lane's A row (a head)
#pragma unroll
    for (int tile = 0; tile < kScoreTiles; ++tile) acc[tile] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int d = 0; d < 128; d += 16) {
        const dsa_frag16 a = dsa_fp8_frag(qa + aoff + d);
#pragma unroll
        for (int tile = 0; tile < kScoreTiles; ++tile)
            acc[tile] = DsaD::wmma(a, dsa_fp8_frag(kb + (tile * 16 + (lane & 15)) * 136 + d), acc[tile]);
    }
#pragma unroll
    for (int tile = 0; tile < kScoreTiles; ++tile) {
        float value = 0;
#pragma unroll
        for (int e = 0; e < 8; ++e)
            value += fmaxf(acc[tile][e], 0.0f) * coefficients[wave * 16 + 2 * e + (lane >> 4)];
        value += __shfl_xor(value, 16, 32);
        if (lane < 16) partial[wave][tile * 16 + lane] = value;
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
    const long long part = halo_geti_or(a, "row_part", -1);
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
    if (halo_geti_or(a, "n", 0) != 128 || halo_geti_or(a, "heads", 0) != 32 || q.rank != 3 ||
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
    if (cu_part) {
        const int rc = HALO_EMIT(stream, dsa_rebase_kernel, dim3(1), dim3(64), 0,
                                (const int*)cu.data, (int*)cu_part->data, cu.stride[0],
                                cu_part->stride[0], (int)cu.shape[0], (int)row0);
        if (rc != RAD_OK) return rc;
    }
#define SCORE(NT)                                                                                  \
    HALO_EMIT(stream, (dsa_score_kernel<NT>), dim3((m.blocks + 16 * NT - 1) / (16 * NT), m.rows),   \
             dim3(64), 0, (const uint8_t*)q.data, (const float*)qs.data, (const float*)g.data,     \
             (const uint8_t*)k.data, (const float*)ks.data, (const int*)bt.data,                   \
             (const int*)cu.data, (const int*)nc.data, (float*)o.data, m)
    if (m.blocks <= 32) return SCORE(1);
    return SCORE(2);
#undef SCORE
}
}
extern "C" int halo_rad_dsa_score(const RadArgs* a, RadStream stream) {
    return score_body(a, stream);
}
