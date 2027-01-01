// Backend-only tails for libr4d: kv_store_fp8 (and streamed fp8), kv_store_i4r/i6r (and streamed),
// and logits_gemm_bf16. Hardware-neutral model_bf16 ops live in libgeneric/gen_model_bf16.hip and
// libgeneric/gen_model_kv_rope.hip.
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_emit.h"
#include "r4d_common.h"
#include "r4d_fp8_wmma.h"
#include "r4d_chain.h"
#include "r4d_kv_i4r.h"
#include "rad_kv_i4r.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace {

constexpr uint32_t kWave    = 32;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kWaves   = kThreads / kWave;

__global__ __launch_bounds__(kThreads) void kv_store_fp8_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    uint32_t head_dim, uint32_t kv_heads, uint32_t block_size, uint32_t n_blocks,
    uint32_t k_ld, uint32_t v_ld, float k_inv, float v_inv) {
    const uint32_t t = blockIdx.x;
    const int32_t s = slot[t];
    if (s < 0 || (uint32_t)s / block_size >= n_blocks) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    const size_t slot_base = ((size_t)blk * kv_heads * block_size + (size_t)off) * 2 * head_dim;
    const size_t head_step = (size_t)block_size * 2 * head_dim;

    for (uint32_t j = threadIdx.x * 4u; j < kv_heads * head_dim; j += kThreads * 4u) {
        const uint32_t h = j / head_dim, d = j % head_dim;
        uint8_t* __restrict__ c = kv + slot_base + (size_t)h * head_step;
        float kf[4], vf[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            kf[e] = bf16_to_f32(k[(size_t)t * k_ld + j + (uint32_t)e]) * k_inv;
            vf[e] = bf16_to_f32(v[(size_t)t * v_ld + j + (uint32_t)e]) * v_inv;
        }
        // Clamped because v_cvt_pk_fp8_f32 returns NaN for out-of-range input instead of
        // saturating (as in quant_act_fp8).
        int pk = 0, pv = 0;
        pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(kf[0], -448.0f), 448.0f),
                                             fminf(fmaxf(kf[1], -448.0f), 448.0f), pk, false);
        pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(kf[2], -448.0f), 448.0f),
                                             fminf(fmaxf(kf[3], -448.0f), 448.0f), pk, true);
        pv = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(vf[0], -448.0f), 448.0f),
                                             fminf(fmaxf(vf[1], -448.0f), 448.0f), pv, false);
        pv = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(vf[2], -448.0f), 448.0f),
                                             fminf(fmaxf(vf[3], -448.0f), 448.0f), pv, true);
        *(uint32_t*)(c + d)            = (uint32_t)pk;
        *(uint32_t*)(c + head_dim + d) = (uint32_t)pv;
    }
}

// The store of a streamed KV group (docs/OPS.md "kv_store_streamed"): kv_store into the group's
// two copies. A token's k and v go to its block's row of the host mirror always, and to the ring at
// `res[block]` only when that block is resident; both planes have the same row pitch, so one offset
// serves both. libref refuses a slot past the id space or a map entry outside [-1, slots); a kernel
// cannot return a status, so here such a token stores nothing and such an entry reads as absent
// (the mirror is still written and the resolve refuses the step). A legal call is bit-identical to
// the reference.
template <int BF16>
__global__ __launch_bounds__(kThreads) void kv_store_streamed_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    int32_t* __restrict__ res, uint8_t* __restrict__ host, int32_t* __restrict__ slot_block,
    uint32_t head_dim, uint32_t kv_heads, uint32_t block_size, uint32_t blocks, uint32_t slots,
    uint32_t k_ld, uint32_t v_ld, float k_inv, float v_inv) {
    const uint32_t t = blockIdx.x;
    const int32_t s = slot[t];
    if (s < 0) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    if (blk >= blocks) return;
    /* Both planes are byte planes of the same paged layout; a bf16 element is two bytes, so every
     * offset and pitch doubles while the row arithmetic stays one expression. */
    const size_t EB = BF16 ? 2 : 1;
    const size_t row = (size_t)kv_heads * block_size * 2 * head_dim * EB;
    const size_t so  = (size_t)off * 2 * head_dim * EB;
    uint8_t* const m = host + (size_t)blk * row + so;
    __shared__ int32_t s_sl;
    if (threadIdx.x == 0)
        s_sl = r4d_kv_stream_claim(res, slot_block, blk, slots, res[blk],
                                   r4d_kv_stream_first(slot, t, s, off));
    __syncthreads();
    const int32_t sl = s_sl;
    /* A map entry outside [-1, slots) is not an address: treat it as absent. */
    uint8_t* const c = (sl >= 0 && (uint32_t)sl < slots) ? kv + (size_t)sl * row + so : nullptr;
    const size_t head_step = (size_t)block_size * 2 * head_dim * EB;

    for (uint32_t j = threadIdx.x * 4u; j < kv_heads * head_dim; j += kThreads * 4u) {
        const uint32_t h = j / head_dim, d = j % head_dim;
        uint8_t* const mrow = m + (size_t)h * head_step;
        uint8_t* const crow = c ? c + (size_t)h * head_step : nullptr;
        float kf[4], vf[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            kf[e] = bf16_to_f32(k[(size_t)t * k_ld + j + (uint32_t)e]) * k_inv;
            vf[e] = bf16_to_f32(v[(size_t)t * v_ld + j + (uint32_t)e]) * v_inv;
        }
        if constexpr (BF16) {
            /* kv_store_bf16's bytes: the value itself, no descales (k_inv/v_inv are 1). */
            uint16_t* const mk = (uint16_t*)mrow;
            uint16_t* const mv = (uint16_t*)(mrow + (size_t)head_dim * 2);
            uint16_t* const ck = crow ? (uint16_t*)crow : nullptr;
            uint16_t* const cv = crow ? (uint16_t*)(crow + (size_t)head_dim * 2) : nullptr;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint16_t kb = f32_to_bf16(kf[e]), vb = f32_to_bf16(vf[e]);
                mk[d + e] = kb;
                mv[d + e] = vb;
                if (ck) { ck[d + e] = kb; cv[d + e] = vb; }
            }
        } else {
            int pk = 0, pv = 0;
            pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(kf[0], -448.0f), 448.0f),
                                                 fminf(fmaxf(kf[1], -448.0f), 448.0f), pk, false);
            pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(kf[2], -448.0f), 448.0f),
                                                 fminf(fmaxf(kf[3], -448.0f), 448.0f), pk, true);
            pv = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(vf[0], -448.0f), 448.0f),
                                                 fminf(fmaxf(vf[1], -448.0f), 448.0f), pv, false);
            pv = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(vf[2], -448.0f), 448.0f),
                                                 fminf(fmaxf(vf[3], -448.0f), 448.0f), pv, true);
            *(uint32_t*)(mrow + d)        = (uint32_t)pk;
            *(uint32_t*)(mrow + head_dim + d) = (uint32_t)pv;
            if (crow) {
                *(uint32_t*)(crow + d)        = (uint32_t)pk;
                *(uint32_t*)(crow + head_dim + d) = (uint32_t)pv;
            }
        }
    }
}

// The rotated int4 / int6 store (abi/rad_kv_i4r.h, r4d_kv_i4r.h; BITS 4 or 6): a workgroup of two
// waves a (token, head), wave 0 rotating and quantising the head's K, wave 1 its V, each into its
// half of the token's row (rad_kvr_row_bytes: the nibbles of K and V, at 6 bits their high pairs,
// K's f16 scale, V's). No LDS and no barrier: a wave holds its whole head, HD / 32 values a lane.
// A padding row's waves return before any exchange, uniformly. The bytes are rad_kvr_quant's.
//
// STREAMED: the row goes to the host mirror's block always and to the ring slot `res[block]` names
// when that is in [0, slots), as kv_store_streamed_i8_kernel writes it; a slot past the id space
// stores nothing.
template <int HD, int BITS, int STREAMED>
__device__ __forceinline__ void kv_store_i4r_body(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    int32_t* __restrict__ res, uint8_t* __restrict__ host, int32_t* __restrict__ slot_block,
    uint32_t kv_heads, uint32_t block_size, uint32_t blocks, uint32_t slots,
    uint32_t k_ld, uint32_t v_ld, float nrm, int rot) {
    constexpr int VPL = HD / 32;
    const uint32_t t = blockIdx.x, h = blockIdx.y;
    const int lane = (int)(threadIdx.x & 31u), half = (int)(threadIdx.x >> 5);
    const int32_t s = slot[t];
    if (s < 0 || (uint32_t)s / block_size >= blocks) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    const uint16_t* src = half ? v + (size_t)t * v_ld : k + (size_t)t * k_ld;
    src += (size_t)h * HD + (size_t)lane * VPL;
    float x[VPL];
#pragma unroll
    for (int j = 0; j < VPL; ++j) x[j] = bf16_to_f32(src[j]);
    constexpr size_t row = (size_t)HD * BITS / 4 + 4;
    const int rot_h = (rot >> half) & 1;
    if constexpr (STREAMED) {
        const size_t brow = (size_t)kv_heads * block_size * row;
        const size_t o = ((size_t)h * block_size + off) * row;
        const int32_t sl = r4d_kv_stream_claim(res, slot_block, blk, slots, res[blk],
                                           r4d_kv_stream_first(slot, t, s, off));
        r4d_i4r::store_head<HD, BITS>(x, lane, half, nrm, rot_h, host + (size_t)blk * brow + o,
                                      (sl >= 0 && (uint32_t)sl < slots) ? kv + (size_t)sl * brow + o
                                                                        : nullptr);
    } else {
        r4d_i4r::store_head<HD, BITS>(x, lane, half, nrm, rot_h,
                                      kv + (((size_t)blk * kv_heads + h) * block_size + off) * row,
                                      nullptr);
    }
}
#define R4D_KVR_PARAMS                                                                           \
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,                              \
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,                                  \
    int32_t* __restrict__ res, uint8_t* __restrict__ host, int32_t* __restrict__ slot_block,     \
    uint32_t kv_heads, uint32_t block_size, uint32_t blocks, uint32_t slots,                     \
    uint32_t k_ld, uint32_t v_ld, float nrm, int rot
#define R4D_KVR_ARGS k, v, slot, kv, res, host, slot_block, kv_heads, block_size, blocks, slots, \
                     k_ld, v_ld, nrm, rot
template <int HD, int BITS, int STREAMED>
__global__ __launch_bounds__(64) void kv_store_i4r_kernel(R4D_KVR_PARAMS) {
    kv_store_i4r_body<HD, BITS, STREAMED>(R4D_KVR_ARGS);
}
template <int HD, int BITS, int STREAMED>
__global__ __launch_bounds__(64) void r4dchain_kv_store_i4r(R4D_KVR_PARAMS) {
    r4d_chain_wait();
    kv_store_i4r_body<HD, BITS, STREAMED>(R4D_KVR_ARGS);
    r4d_chain_done();
}
#undef R4D_KVR_ARGS
#undef R4D_KVR_PARAMS

}  // namespace

static int kv_store_fp8_emit(long k, long v, long slot, long kv, int M, int head_dim,
                             int kv_heads, int block_size, int n_blocks,
                             int k_ld, int v_ld, float k_scale, float v_scale,
                             RadStream stream) {
    if (!k || !v || !slot || !kv) return -1;
    if (M <= 0 || head_dim <= 0 || kv_heads <= 0 || block_size <= 0 || n_blocks <= 0) return -2;
    // Four columns per thread, so a head must be whole groups or a group would straddle two heads.
    if (head_dim % 4) return -3;
    if (!(k_scale > 0.0f) || !(v_scale > 0.0f)) return -5;
    if (!k_ld) k_ld = kv_heads * head_dim;
    if (!v_ld) v_ld = kv_heads * head_dim;
    return R4D_EMIT(stream, kv_store_fp8_kernel, dim3((uint32_t)M), dim3(kThreads), 0,
                    (const uint16_t*)k, (const uint16_t*)v, (const int32_t*)slot,
                    (uint8_t*)kv, (uint32_t)head_dim, (uint32_t)kv_heads,
                    (uint32_t)block_size, (uint32_t)n_blocks, (uint32_t)k_ld, (uint32_t)v_ld,
                    1.0f / k_scale, 1.0f / v_scale) == RAD_OK ? 0 : -4;
}

// ================================================================================ logits_gemm
//
// The output is f32, which is why this kernel exists: `logits_gemm` is r4d_gemm_bf16_nt_m16's
// arithmetic, but that kernel writes bf16 and the engine's logits buffer is f32 (eight mantissa
// bits are too few for nucleus cuts between neighbouring probabilities).
//
// One workgroup per vocabulary column, 256 threads striding K. At n_vocab 248320 and K 5120 the
// 2.5 GiB weight read per step is the cost. Untuned: one correct variant.
//
// Rows are processed in chunks of kLgRows so accumulators stay in registers. M is one row per
// sampled position (`gather_rows` runs first), so one chunk usually covers it.

namespace {

constexpr uint32_t kLgRows = 8;    // rows held in registers at once
constexpr uint32_t kLgVec  = 8;    // bf16 per 128-bit load

// LGR rows are held at once. Every row's sum is independent of the others (the same per-thread
// 8-term chunks added in k order, the same lane butterfly, the same wave order), so LGR changes how
// many times a column's weights are re-read -- once per LGR-row chunk -- and not one output byte.
// The M > 8 head uses logits_gemm_body_wide below instead; this body stays the 8-row reference.
template <uint32_t LGR>
__device__ __forceinline__ void logits_gemm_body(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ w, float* __restrict__ c,
    uint32_t M, uint32_t K, uint32_t N, uint32_t a_ld, uint32_t c_ld) {
    __shared__ float lds[kWaves][LGR];
    const uint32_t j = blockIdx.x;
    if (j >= N) return;
    const uint16_t* __restrict__ wj = w + (size_t)j * K;

    for (uint32_t r0 = 0; r0 < M; r0 += LGR) {
        const uint32_t nr = (M - r0) < LGR ? (M - r0) : LGR;
        float acc[LGR];
#pragma unroll
        for (uint32_t i = 0; i < LGR; ++i) acc[i] = 0.0f;

        for (uint32_t k = threadIdx.x * kLgVec; k < K; k += kThreads * kLgVec) {
            uint16_t wv[kLgVec];
#pragma unroll
            for (uint32_t p = 0; p < kLgVec; ++p) wv[p] = wj[k + p];
#pragma unroll
            for (uint32_t i = 0; i < LGR; ++i) {
                if (i >= nr) break;
                const uint16_t* __restrict__ ar = a + (size_t)(r0 + i) * a_ld + k;
                float s = 0.0f;
#pragma unroll
                for (uint32_t p = 0; p < kLgVec; ++p) s += bf16_to_f32(ar[p]) * bf16_to_f32(wv[p]);
                acc[i] += s;
            }
        }

        for (uint32_t i = 0; i < nr; ++i) {
            float v = acc[i];
            v = r4d_wave_sum(v);
            const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
            if (lane == 0) lds[wave][i] = v;
        }
        __syncthreads();
        if (threadIdx.x < nr) {
            float v = 0.0f;
#pragma unroll
            for (uint32_t q = 0; q < kWaves; ++q) v += lds[q][threadIdx.x];
            c[(size_t)(r0 + threadIdx.x) * c_ld + j] = v;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kThreads) void logits_gemm_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ w, float* __restrict__ c,
    uint32_t M, uint32_t K, uint32_t N, uint32_t a_ld, uint32_t c_ld) {
    logits_gemm_body<kLgRows>(a, w, c, M, K, N, a_ld, c_ld);
}

// Wide form of the M > 8 head: a block takes LGC whole vocabulary columns and LGR rows a pass. Per
// 8-wide k chunk each weight is one 16-byte load widened once, each activation row's chunk is one
// 16-byte load widened once and shared by the LGC columns. Every (row, column) sum is formed exactly
// as logits_gemm_body forms it -- s = 0; s += a[p] * w[p] for p = 0..7; acc += s per chunk in k
// order; lane butterfly; then the eight wave partials in wave order -- so it is BYTE-IDENTICAL.
// Needs a, w 16-byte aligned and a_ld a multiple of eight (the host checks).
__device__ __forceinline__ void lg_widen8(const uint4 v, float* f) {
    f[0] = __builtin_bit_cast(float, v.x << 16); f[1] = __builtin_bit_cast(float, v.x & 0xffff0000u);
    f[2] = __builtin_bit_cast(float, v.y << 16); f[3] = __builtin_bit_cast(float, v.y & 0xffff0000u);
    f[4] = __builtin_bit_cast(float, v.z << 16); f[5] = __builtin_bit_cast(float, v.z & 0xffff0000u);
    f[6] = __builtin_bit_cast(float, v.w << 16); f[7] = __builtin_bit_cast(float, v.w & 0xffff0000u);
}
// Sixteen accumulators a lane, each wave-summed with r4d_wave_sum's exact tree (offsets 16, 8, 4, 2,
// 1; every add is commutative, so a lane holding both operands' sums in either order is bit-equal):
// after the offset-16 add both lanes of a pair hold the same sums, so one keeps the low eight values
// and the other the high eight, and so down. Lane l ends with the wave sum of value (l >> 1) & 15.
__device__ __forceinline__ float lg_wave_sum16(float (&a)[16], uint32_t lane) {
    const bool l1 = lane & 2u, l2 = lane & 4u, l4 = lane & 8u, l8 = lane & 16u;
    float b[8], c[4], d[2];
#pragma unroll
    for (uint32_t q = 0; q < 16; ++q) a[q] = a[q] + swap16(a[q]);
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) b[j] = r4d_dpp_xor_add<0x168>(r4d_pick(l8, a[8 + j], a[j]));
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) c[j] = r4d_dpp_xor_add<0x164>(r4d_pick(l4, b[4 + j], b[j]));
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) d[j] = r4d_dpp_xor_add<0x162>(r4d_pick(l2, c[2 + j], c[j]));
    return r4d_dpp_xor_add<0x161>(r4d_pick(l1, d[1], d[0]));
}
template <uint32_t LGR, uint32_t LGC>
__device__ __forceinline__ void logits_gemm_body_wide(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ w, float* __restrict__ c,
    uint32_t M, uint32_t K, uint32_t N, uint32_t a_ld, uint32_t c_ld) {
    __shared__ float lds[kWaves][LGR * LGC];
    const uint32_t j0 = blockIdx.x * LGC;
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;

    for (uint32_t r0 = 0; r0 < M; r0 += LGR) {
        const uint32_t nr = (M - r0) < LGR ? (M - r0) : LGR;
        float acc[LGR][LGC];
#pragma unroll
        for (uint32_t i = 0; i < LGR; ++i)
#pragma unroll
            for (uint32_t x = 0; x < LGC; ++x) acc[i][x] = 0.0f;

        for (uint32_t k = threadIdx.x * kLgVec; k < K; k += kThreads * kLgVec) {
            float wf[LGC][8];
#pragma unroll
            for (uint32_t x = 0; x < LGC; ++x) {
                uint4 wv = make_uint4(0, 0, 0, 0);
                if (j0 + x < N) wv = *(const uint4*)(w + (size_t)(j0 + x) * K + k);
                lg_widen8(wv, wf[x]);
            }
#pragma unroll
            for (uint32_t i = 0; i < LGR; ++i) {
                // rows past M re-read the last row (the sums are discarded): no dynamic row count
                const uint32_t ri = (r0 + i) < M ? (r0 + i) : M - 1;
                const uint4 av = *(const uint4*)(a + (size_t)ri * a_ld + k);
                float af[8];
                lg_widen8(av, af);
#pragma unroll
                for (uint32_t x = 0; x < LGC; ++x) {
                    float s = 0.0f;
#pragma unroll
                    for (uint32_t p = 0; p < kLgVec; ++p) s += af[p] * wf[x][p];
                    acc[i][x] += s;
                }
            }
        }

        static_assert((LGR * LGC) % 16 == 0, "reduce in groups of sixteen");
#pragma unroll
        for (uint32_t g = 0; g < LGR * LGC / 16; ++g) {
            float t[16];
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q) t[q] = acc[(g * 16 + q) / LGC][(g * 16 + q) % LGC];
            const float v = lg_wave_sum16(t, lane);
            if (!(lane & 1u)) lds[wave][g * 16 + ((lane >> 1) & 15u)] = v;
        }
        __syncthreads();
        for (uint32_t t = threadIdx.x; t < nr * LGC; t += kThreads) {
            float v = 0.0f;
#pragma unroll
            for (uint32_t q = 0; q < kWaves; ++q) v += lds[q][t];
            const uint32_t i = t / LGC, x = t % LGC;
            if (j0 + x < N) c[(size_t)(r0 + i) * c_ld + j0 + x] = v;
        }
        __syncthreads();
    }
}
#define LG_WIDE_KERNEL(R, C)                                                                       \
    __global__ __launch_bounds__(kThreads) void logits_gemm_wide_##R##x##C(                        \
        const uint16_t* __restrict__ a, const uint16_t* __restrict__ w, float* __restrict__ c,     \
        uint32_t M, uint32_t K, uint32_t N, uint32_t a_ld, uint32_t c_ld) {                        \
        logits_gemm_body_wide<R, C>(a, w, c, M, K, N, a_ld, c_ld);                                 \
    }
LG_WIDE_KERNEL(8, 8)

// The same projection with each wave taking four whole vocabulary columns, for a head where the
// 256-thread block per column is the cost: at n_embd 4096 a thread of that kernel makes two 16-byte
// weight loads before the block-wide sum, and each row widens both operands for its own product.
//
// BYTE-IDENTICAL to logits_gemm_kernel: lane l of a wave runs, in turn, threads 32q + l of that
// kernel's block for q = 0..7 -- the same 8-wide k chunks, each summed from 0 and added to the
// thread's accumulator in k order -- reduces each q with the same lane butterfly, and adds the
// eight wave sums in q order from 0. Only where the threads run changes, and bf16 widens to f32
// exactly, so each weight is widened once for every row and each activation once for every
// column. A q's loads (four columns and up to kLgRows rows, two chunks each) are issued before its
// arithmetic.
constexpr uint32_t kLgCols = 4, kLgKi = 2;   // columns a wave; 2048-wide chunks of n_embd 4096
__global__ __launch_bounds__(kThreads) void logits_gemm_cols_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ w, float* __restrict__ c,
    uint32_t M, uint32_t N, uint32_t a_ld, uint32_t c_ld) {
    constexpr uint32_t C = kLgCols, KI = kLgKi, K = KI * kThreads * kLgVec, V = KI * kLgVec;
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint32_t j0 = (blockIdx.x * kWaves + wave) * C;
    if (j0 >= N) return;
    for (uint32_t r0 = 0; r0 < M; r0 += kLgRows) {
        const uint32_t nr = (M - r0) < kLgRows ? (M - r0) : kLgRows;
        float v[C][kLgRows];
#pragma unroll
        for (uint32_t x = 0; x < C; ++x)
#pragma unroll
            for (uint32_t i = 0; i < kLgRows; ++i) v[x][i] = 0.0f;
#pragma unroll 1
        for (uint32_t q = 0; q < kWaves; ++q) {
            const uint32_t k0 = (q * kWave + lane) * kLgVec;
            uint4 wv[C][KI], av[kLgRows][KI];
#pragma unroll
            for (uint32_t x = 0; x < C; ++x) {
                const uint16_t* wr = w + (size_t)(j0 + x < N ? j0 + x : N - 1) * K + k0;
#pragma unroll
                for (uint32_t t = 0; t < KI; ++t)
                    wv[x][t] = *(const uint4*)(wr + t * kThreads * kLgVec);
            }
#pragma unroll
            for (uint32_t i = 0; i < kLgRows; ++i) {
                if (i >= nr) break;
                const uint16_t* ar = a + (size_t)(r0 + i) * a_ld + k0;
#pragma unroll
                for (uint32_t t = 0; t < KI; ++t)
                    av[i][t] = *(const uint4*)(ar + t * kThreads * kLgVec);
            }
            float wf[C][V];
#pragma unroll
            for (uint32_t x = 0; x < C; ++x)
#pragma unroll
                for (uint32_t t = 0; t < KI; ++t) {
                    const uint32_t ww[4] = { wv[x][t].x, wv[x][t].y, wv[x][t].z, wv[x][t].w };
#pragma unroll
                    for (uint32_t p = 0; p < kLgVec; ++p)
                        wf[x][t * kLgVec + p] = bf16_to_f32((uint16_t)(ww[p / 2] >> (16 * (p & 1))));
                }
#pragma unroll
            for (uint32_t i = 0; i < kLgRows; ++i) {
                if (i >= nr) break;
                float af[V];
#pragma unroll
                for (uint32_t t = 0; t < KI; ++t) {
                    const uint32_t aw[4] = { av[i][t].x, av[i][t].y, av[i][t].z, av[i][t].w };
#pragma unroll
                    for (uint32_t p = 0; p < kLgVec; ++p)
                        af[t * kLgVec + p] = bf16_to_f32((uint16_t)(aw[p / 2] >> (16 * (p & 1))));
                }
#pragma unroll
                for (uint32_t x = 0; x < C; ++x) {
                    float acc = 0.0f;
#pragma unroll
                    for (uint32_t t = 0; t < KI; ++t) {
                        float s = 0.0f;
#pragma unroll
                        for (uint32_t p = 0; p < kLgVec; ++p)
                            s += af[t * kLgVec + p] * wf[x][t * kLgVec + p];
                        acc += s;
                    }
                    v[x][i] += r4d_wave_sum(acc);
                }
            }
        }
#pragma unroll
        for (uint32_t x = 0; x < C; ++x) {
            float out = 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < kLgRows; ++i)
                if (i == lane) out = v[x][i];
            if (lane < nr && j0 + x < N) c[(size_t)(r0 + lane) * c_ld + j0 + x] = out;
        }
    }
}

// The column form at an n_embd that is not a multiple of 2048, such as Qwen3.8-27B's 5120. There a
// thread of logits_gemm_kernel holds KLO + 1 chunks while 32q + l < QB * 32, else KLO
// (KLO = K / 2048, QB = (K % 2048) / 256): at 5120 waves 0-3 of its block sum three chunks and
// waves 4-7 two.
//
// BYTE-IDENTICAL to logits_gemm_kernel, as logits_gemm_cols_kernel is: lane l runs thread 32q + l
// in turn for q = 0..7, with that thread's own chunk count, so every (row, column) keeps the block
// kernel's order -- each chunk an eight-term sum from 0, the thread's chunks added from 0 in k
// order, the lane butterfly per q, the wave sums added from 0 in q order. Three chunks for four
// columns and eight rows do not fit the registers (256 VGPRs, 160 spilled), so a q step works XH
// columns by RH rows at a time; which (row, column) pair is visited first changes nothing in any
// pair's sum.
//
// At 5120 the three-chunk steps take four columns by four rows and the two-chunk steps four by
// eight (256 VGPRs, no spills). Of five such shapes that compile without spills it was the fastest
// on an R9700 at Qwen3.8-27B's TP2 slice (124160 x 5120, r4d_selftest --perflogits), in us,
// against logits_gemm_kernel: 8 rows 2157.0 / 4288.6, 16 rows 3888.7 / 7997.9, 1 row 2010.1 /
// 2005.5.
constexpr uint32_t kLgSpan = kThreads * kLgVec;   // 2048: the k stride of one thread's chunks

template <uint32_t KI, uint32_t K, uint32_t C, uint32_t XH, uint32_t RH>
__device__ __forceinline__ void logits_cols_q(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ w, uint32_t q, uint32_t lane,
    uint32_t j0, uint32_t N, uint32_t r0, uint32_t nr, uint32_t a_ld, float (&v)[C][kLgRows]) {
    constexpr uint32_t V = KI * kLgVec;
    const uint32_t k0 = (q * kWave + lane) * kLgVec;
#pragma unroll
    for (uint32_t xb = 0; xb < C; xb += XH) {
        uint4 wv[XH][KI];
#pragma unroll
        for (uint32_t x = 0; x < XH; ++x) {
            const uint16_t* wr = w + (size_t)(j0 + xb + x < N ? j0 + xb + x : N - 1) * K + k0;
#pragma unroll
            for (uint32_t t = 0; t < KI; ++t) wv[x][t] = *(const uint4*)(wr + t * kLgSpan);
        }
        float wf[XH][V];
#pragma unroll
        for (uint32_t x = 0; x < XH; ++x)
#pragma unroll
            for (uint32_t t = 0; t < KI; ++t) {
                const uint32_t ww[4] = { wv[x][t].x, wv[x][t].y, wv[x][t].z, wv[x][t].w };
#pragma unroll
                for (uint32_t p = 0; p < kLgVec; ++p)
                    wf[x][t * kLgVec + p] = bf16_to_f32((uint16_t)(ww[p / 2] >> (16 * (p & 1))));
            }
#pragma unroll
        for (uint32_t rb = 0; rb < kLgRows; rb += RH) {
            if (rb >= nr) break;
            uint4 av[RH][KI];
#pragma unroll
            for (uint32_t i = 0; i < RH; ++i) {
                if (rb + i >= nr) break;
                const uint16_t* ar = a + (size_t)(r0 + rb + i) * a_ld + k0;
#pragma unroll
                for (uint32_t t = 0; t < KI; ++t) av[i][t] = *(const uint4*)(ar + t * kLgSpan);
            }
#pragma unroll
            for (uint32_t i = 0; i < RH; ++i) {
                if (rb + i >= nr) break;
                float af[V];
#pragma unroll
                for (uint32_t t = 0; t < KI; ++t) {
                    const uint32_t aw[4] = { av[i][t].x, av[i][t].y, av[i][t].z, av[i][t].w };
#pragma unroll
                    for (uint32_t p = 0; p < kLgVec; ++p)
                        af[t * kLgVec + p] = bf16_to_f32((uint16_t)(aw[p / 2] >> (16 * (p & 1))));
                }
#pragma unroll
                for (uint32_t x = 0; x < XH; ++x) {
                    float acc = 0.0f;
#pragma unroll
                    for (uint32_t t = 0; t < KI; ++t) {
                        float s = 0.0f;
#pragma unroll
                        for (uint32_t p = 0; p < kLgVec; ++p)
                            s += af[t * kLgVec + p] * wf[x][t * kLgVec + p];
                        acc += s;
                    }
                    v[xb + x][rb + i] += r4d_wave_sum(acc);
                }
            }
        }
    }
}

// C columns a wave; the steps whose threads hold KLO + 1 chunks work XH_HI columns x RH_HI rows at
// a time, the others XH_LO x RH_LO.
template <uint32_t K, uint32_t C, uint32_t XH_HI, uint32_t RH_HI, uint32_t XH_LO, uint32_t RH_LO>
__global__ __launch_bounds__(kThreads) void logits_gemm_cols_k_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ w, float* __restrict__ c,
    uint32_t M, uint32_t N, uint32_t a_ld, uint32_t c_ld) {
    static_assert(K % (kWave * kLgVec) == 0, "a wave's 32 lanes must hold the same chunk count");
    static_assert(C % XH_HI == 0 && C % XH_LO == 0 && kLgRows % RH_HI == 0 && kLgRows % RH_LO == 0,
                  "a step's columns and rows must divide the wave's");
    constexpr uint32_t KLO = K / kLgSpan, QB = (K % kLgSpan) / (kWave * kLgVec);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint32_t j0 = (blockIdx.x * kWaves + wave) * C;
    if (j0 >= N) return;
    for (uint32_t r0 = 0; r0 < M; r0 += kLgRows) {
        const uint32_t nr = (M - r0) < kLgRows ? (M - r0) : kLgRows;
        float v[C][kLgRows];
#pragma unroll
        for (uint32_t x = 0; x < C; ++x)
#pragma unroll
            for (uint32_t i = 0; i < kLgRows; ++i) v[x][i] = 0.0f;
#pragma unroll 1
        for (uint32_t q = 0; q < QB; ++q)
            logits_cols_q<KLO + 1, K, C, XH_HI, RH_HI>(a, w, q, lane, j0, N, r0, nr, a_ld, v);
#pragma unroll 1
        for (uint32_t q = QB; q < kWaves; ++q)
            logits_cols_q<KLO, K, C, XH_LO, RH_LO>(a, w, q, lane, j0, N, r0, nr, a_ld, v);
#pragma unroll
        for (uint32_t x = 0; x < C; ++x) {
            float out = 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < kLgRows; ++i)
                if (i == lane) out = v[x][i];
            if (lane < nr && j0 + x < N) c[(size_t)(r0 + lane) * c_ld + j0 + x] = out;
        }
    }
}

}  // namespace

//   a  [M][K]       bf16, `a_ld` elements a row (0 = K)
//   w  [N][K]       bf16, tight
//   c  [M][N]       f32,  `c_ld` elements a row (0 = N)
extern "C" int r4d_logits_gemm_bf16(long a, long w, long c, int M, int K, int N,
                                    int a_ld, int c_ld, long stream) {
    if (!a || !w || !c) return -1;
    if (M <= 0 || K <= 0 || N <= 0) return -2;
    if (K % (int)kLgVec) return -3;      // a thread owns eight columns; see the kernel
    if (!a_ld) a_ld = K;
    if (!c_ld) c_ld = N;
    // M > 8: eight rows by eight columns a block (logits_gemm_body_wide), 16-byte loads of both
    // operands. Byte-identical to the 8-row kernel, which stays the form for M <= 8 and for operands
    // that are not 16-byte aligned.
    if (M > (int)kLgRows && !(((uintptr_t)a | (uintptr_t)w | ((uintptr_t)a_ld * 2)) & 15))
        hipLaunchKernelGGL(logits_gemm_wide_8x8, dim3((uint32_t)(((uint32_t)N + 7) / 8)), dim3(kThreads), 0,
                           (hipStream_t)stream, (const uint16_t*)a, (const uint16_t*)w, (float*)c,
                           (uint32_t)M, (uint32_t)K, (uint32_t)N, (uint32_t)a_ld, (uint32_t)c_ld);
    else
        hipLaunchKernelGGL(logits_gemm_kernel, dim3((uint32_t)N), dim3(kThreads), 0,
                           (hipStream_t)stream, (const uint16_t*)a, (const uint16_t*)w, (float*)c,
                           (uint32_t)M, (uint32_t)K, (uint32_t)N, (uint32_t)a_ld, (uint32_t)c_ld);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// K = 256 (one 32-lane wave across 8-bf16 vectors): each wave independently sums C full
// vocabulary columns through r4d_wave_sum with zero idle waves and no LDS.
template <uint32_t C, class CH = R4dUnchained>
__global__ __launch_bounds__(kThreads) void logits_gemm_cols_k256_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ w, float* __restrict__ c,
    uint32_t M, uint32_t N, uint32_t a_ld, uint32_t c_ld) {
    if (CH::on) r4d_chain_wait();
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint32_t j0 = (blockIdx.x * kWaves + wave) * C;
    if (j0 < N) {
        const uint32_t k0 = lane * kLgVec;
        for (uint32_t r0 = 0; r0 < M; r0 += kLgRows) {
            const uint32_t nr = (M - r0) < kLgRows ? (M - r0) : kLgRows;
            uint4 wv[C];
#pragma unroll
            for (uint32_t x = 0; x < C; ++x) {
                const uint32_t col = j0 + x < N ? j0 + x : N - 1;
                wv[x] = *(const uint4*)(w + (size_t)col * 256u + k0);
            }
            float wf[C][kLgVec];
#pragma unroll
            for (uint32_t x = 0; x < C; ++x) lg_widen8(wv[x], wf[x]);
            for (uint32_t i = 0; i < nr; ++i) {
                const uint4 av = *(const uint4*)(a + (size_t)(r0 + i) * a_ld + k0);
                float af[kLgVec];
                lg_widen8(av, af);
#pragma unroll
                for (uint32_t x = 0; x < C; ++x) {
                    float s = 0.0f;
#pragma unroll
                    for (uint32_t p = 0; p < kLgVec; ++p) s += af[p] * wf[x][p];
                    const float sum = r4d_wave_sum(0.0f + s);
                    if (lane == 0 && j0 + x < N) c[(size_t)(r0 + i) * c_ld + j0 + x] = sum;
                }
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

static int logits_gemm_bf16_cols_emit(long a, long w, long c, int M, int K, int N, int a_ld,
                                       int c_ld, long stream, bool chain) {
    if (!a || !w || !c) return -1;
    if (M <= 0 || N <= 0) return -2;
    if (!a_ld) a_ld = K;
    if (!c_ld) c_ld = N;
    if (a_ld % (int)kLgVec) return -3;
    const uint32_t per = kWaves * kLgCols;
    const dim3 grid(((uint32_t)N + per - 1) / per);
    if (K == 256) {
        constexpr uint32_t C256 = 8;
        const dim3 g256(((uint32_t)N + kWaves * C256 - 1) / (kWaves * C256));
        hipLaunchKernelGGL((chain ? logits_gemm_cols_k256_kernel<C256, r4dchain>
                                  : logits_gemm_cols_k256_kernel<C256, R4dUnchained>),
                           g256, dim3(kThreads), 0, (hipStream_t)stream, (const uint16_t*)a,
                           (const uint16_t*)w, (float*)c, (uint32_t)M, (uint32_t)N,
                           (uint32_t)a_ld, (uint32_t)c_ld);
    } else if (K == (int)(kLgKi * kThreads * kLgVec)) {
        hipLaunchKernelGGL(logits_gemm_cols_kernel, grid, dim3(kThreads), 0, (hipStream_t)stream,
                           (const uint16_t*)a, (const uint16_t*)w, (float*)c, (uint32_t)M,
                           (uint32_t)N, (uint32_t)a_ld, (uint32_t)c_ld);
    } else if (K == 5120) {
        hipLaunchKernelGGL((logits_gemm_cols_k_kernel<5120, kLgCols, kLgCols, kLgRows / 2, kLgCols,
                                                       kLgRows>),
                           grid, dim3(kThreads), 0, (hipStream_t)stream, (const uint16_t*)a,
                           (const uint16_t*)w, (float*)c, (uint32_t)M, (uint32_t)N,
                           (uint32_t)a_ld, (uint32_t)c_ld);
    } else {
        return -3;
    }
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// The column form; n_embd must be 256, 4096, or 5120 and an activation row whole 16 bytes.
extern "C" int r4d_logits_gemm_bf16_cols(long a, long w, long c, int M, int K, int N, int a_ld,
                                         int c_ld, long stream) {
    return logits_gemm_bf16_cols_emit(a, w, c, M, K, N, a_ld, c_ld, stream, false);
}

/* bf16 is the only activation width these kernels read. */
static inline int dt_bf16(const RadTensor* t) {
    return (t && t->dtype == RAD_BF16) ? RAD_OK : RAD_E_DTYPE;
}
static inline int dt_i32(const RadTensor* t) {
    return (t && (t->dtype == RAD_I32 || t->dtype == RAD_U32)) ? RAD_OK : RAD_E_DTYPE;
}

#define R4D_NEED(x) do { const int _s = (x); if (_s != RAD_OK) return R4D_NO(_s); } while (0)


/* ------------------------------------------------------------------ kv_store */

enum { KS_K = 0, KS_V, KS_SLOT, KS_CACHE };

/* Geometry shared by both stores, which differ only in the cache dtype, so the paged-layout check
 * exists once. */
struct KvStoreGeom {
    const RadTensor *k, *v, *sm, *kv;
    long long head_dim, block_size, kv_heads, n_blocks, k_ld, v_ld, T;
};

/* A token's row in a (block, head) page is head_dim * row_per_hd16 / 16 + row_extra elements. */
static int kv_store_geom(const RadArgs* a, KvStoreGeom* g, long long row_per_hd16 = 32,
                         long long row_extra = 0) {
    g->k  = r4d_opt(a, KS_K);
    g->v  = r4d_opt(a, KS_V);
    g->sm = r4d_opt(a, KS_SLOT);
    g->kv = r4d_opt(a, KS_CACHE);
    if (!g->k || !g->v || !g->sm || !g->kv) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_bf16(g->k));
    R4D_NEED(dt_bf16(g->v));
    R4D_NEED(dt_i32(g->sm));
    if (!r4d_contig(g->sm) || !r4d_contig(g->kv)) return R4D_NO(RAD_E_STRIDE);

    g->head_dim   = r4d_geti_or(a, "head_dim", r4d_dim(g->k, (int)g->k->rank - 1));
    g->block_size = r4d_geti_or(a, "block_size", 0);
    g->kv_heads   = r4d_geti_or(a, "n_head_kv", g->kv->rank == 4 ? g->kv->shape[1] : 0);
    if (g->head_dim <= 0 || g->block_size <= 0 || g->kv_heads <= 0) return R4D_NO(RAD_E_SHAPE);
    /* The shared paged layout is [n_blocks, kv_heads, block_size, 2*head_dim]; refuse a cache that
     * disagrees. */
    if (g->kv->rank != 4) return R4D_NO(RAD_E_SHAPE);
    if (g->kv->shape[1] != g->kv_heads || g->kv->shape[2] != g->block_size ||
        g->kv->shape[3] != g->head_dim * row_per_hd16 / 16 + row_extra) return R4D_NO(RAD_E_SHAPE);
    g->n_blocks = g->kv->shape[0];

    const long long lane = g->kv_heads * g->head_dim;
    long long M = 0, Mv = 0;
    g->k_ld = r4d_rows_pitch(g->k, lane, &M);
    g->v_ld = r4d_rows_pitch(g->v, lane, &Mv);
    if (g->k_ld < 0 || g->v_ld < 0) return R4D_NO(RAD_E_STRIDE);
    g->T = r4d_numel(g->sm);
    if (g->T <= 0 || M < g->T || Mv < g->T) return R4D_NO(RAD_E_SHAPE);
    return RAD_OK;
}


/* The E4M3 store. `k_scale` and `v_scale` are the attention side's descales (one per sequence and
 * head there, a constant here); 1.0 is vLLM's default and the fp8kv kernels' assumption when the
 * descale operands are absent. */
extern "C" int r4d_rad_kv_store_fp8(const RadArgs* a, RadStream stream) {
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g);
    if (rc != RAD_OK) return rc;
    if (g.kv->dtype != RAD_F8E4M3) return R4D_NO(RAD_E_DTYPE);
    /* Four columns per thread, so a head must be whole groups. */
    if (g.head_dim % 4) return R4D_NO(RAD_E_SHAPE);

    const double ks = r4d_getf(a, "k_scale", 1.0);
    const double vs = r4d_getf(a, "v_scale", 1.0);
    if (!(ks > 0.0) || !(vs > 0.0)) return R4D_NO(RAD_E_INVAL);

    return kv_store_fp8_emit(r4d_addr(g.k), r4d_addr(g.v), r4d_addr(g.sm), r4d_addr(g.kv),
                             (int)g.T, (int)g.head_dim, (int)g.kv_heads, (int)g.block_size,
                             (int)g.n_blocks, (int)g.k_ld, (int)g.v_ld,
                             (float)ks, (float)vs, stream) == 0 ? RAD_OK : RAD_E_DEVICE;
}

static int kv_store_i4r_launch(const RadArgs* a, RadStream stream, bool streamed);
extern "C" int r4d_rad_kv_store_streamed(const RadArgs* a, RadStream stream) {
    const RadTensor* kvt = r4d_opt(a, 3);
    if (kvt && (kvt->dtype == RAD_I4R || kvt->dtype == RAD_I6R))
        return kv_store_i4r_launch(a, stream, true);
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g);
    if (rc != RAD_OK) return rc;
    if (g.kv->dtype != RAD_F8E4M3) return R4D_NO(RAD_E_UNSUPPORTED);
    if (g.head_dim % 4) return R4D_NO(RAD_E_SHAPE);

    const RadTensor* res  = r4d_opt(a, 4);
    const RadTensor* host = r4d_opt(a, 5);
    const RadTensor* sb   = r4d_opt(a, 6);
    if (!res || !host) return R4D_NO(RAD_E_INVAL);
    if (res->dtype != RAD_I32 || !r4d_contig(res)) return R4D_NO(RAD_E_STRIDE);
    if (host->dtype != RAD_U8 || !r4d_contig(host) || host->rank != 2)
        return R4D_NO(RAD_E_STRIDE);
    if (sb && (sb->dtype != RAD_I32 || !r4d_contig(sb))) return R4D_NO(RAD_E_STRIDE);

    const long long row    = g.kv_heads * g.block_size * 2 * g.head_dim;
    const long long blocks = host->shape[0], slots = g.kv->shape[0];
    if (blocks <= 0 || slots <= 0 || row <= 0) return R4D_NO(RAD_E_SHAPE);
    if (host->shape[1] != row || host->stride[0] != row) return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(res) < blocks) return R4D_NO(RAD_E_SHAPE);
    if (sb && r4d_numel(sb) < slots) return R4D_NO(RAD_E_SHAPE);

    const double ks = r4d_getf(a, "k_scale", 1.0);
    const double vs = r4d_getf(a, "v_scale", 1.0);
    if (!(ks > 0.0) || !(vs > 0.0)) return R4D_NO(RAD_E_INVAL);

    const long long k_ld = g.k_ld ? g.k_ld : g.kv_heads * g.head_dim;
    const long long v_ld = g.v_ld ? g.v_ld : g.kv_heads * g.head_dim;
    return R4D_EMIT(stream, kv_store_streamed_kernel<0>, dim3((uint32_t)g.T), dim3(kThreads), 0,
                    (const uint16_t*)r4d_addr(g.k), (const uint16_t*)r4d_addr(g.v),
                    (const int32_t*)r4d_addr(g.sm), (uint8_t*)r4d_addr(g.kv),
                    (int32_t*)r4d_addr(res), (uint8_t*)r4d_addr(host),
                    (int32_t*)(sb ? r4d_addr(sb) : 0),
                    (uint32_t)g.head_dim, (uint32_t)g.kv_heads, (uint32_t)g.block_size,
                    (uint32_t)blocks, (uint32_t)slots, (uint32_t)k_ld, (uint32_t)v_ld,
                    (float)(1.0 / ks), (float)(1.0 / vs)) == RAD_OK ? RAD_OK : RAD_E_DEVICE;
}

/* The rotated int4 / int6 store, plain and streamed (abi/rad_kv_i4r.h): the cache's last extent is a
 * token's row of rad_kvr_row_bytes (head_dim + 4, 1.5 head_dim + 4); head_dim 64, 128 or 256. Two
 * waves a (token, head). The streamed form takes the residency map and the host mirror as
 * kv_store_streamed_i8 does. */
static int kv_store_i4r_launch(const RadArgs* a, RadStream stream, bool streamed) {
    const RadTensor* kvt = r4d_opt(a, KS_CACHE);
    const int bits = kvt ? rad_kvr_bits(kvt->dtype) : 0;
    if (!bits) return R4D_NO(RAD_E_DTYPE);
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g, 4 * bits, 4);   /* head_dim * bits / 4 + 4 */
    if (rc != RAD_OK) return rc;
    if (g.head_dim != 64 && g.head_dim != 128 && g.head_dim != 256) return R4D_NO(RAD_E_SHAPE);
    const RadTensor* res  = streamed ? r4d_opt(a, 4) : nullptr;
    const RadTensor* host = streamed ? r4d_opt(a, 5) : nullptr;
    const RadTensor* sb   = streamed ? r4d_opt(a, 6) : nullptr;
    long long blocks = g.n_blocks;
    const long long slots = g.kv->shape[0];
    if (streamed) {
        if (!res || !host) return R4D_NO(RAD_E_INVAL);
        if (res->dtype != RAD_I32 || !r4d_contig(res)) return R4D_NO(RAD_E_STRIDE);
        if (host->dtype != RAD_U8 || !r4d_contig(host) || host->rank != 2)
            return R4D_NO(RAD_E_STRIDE);
        if (sb && (sb->dtype != RAD_I32 || !r4d_contig(sb))) return R4D_NO(RAD_E_STRIDE);
        const long long row = g.kv_heads * g.block_size * rad_kvr_row_bytes(g.head_dim, bits);
        blocks = host->shape[0];
        if (blocks <= 0 || slots <= 0 || row <= 0) return R4D_NO(RAD_E_SHAPE);
        if (host->shape[1] != row || host->stride[0] != row) return R4D_NO(RAD_E_STRIDE);
        if (r4d_numel(res) < blocks) return R4D_NO(RAD_E_SHAPE);
        if (sb && r4d_numel(sb) < slots) return R4D_NO(RAD_E_SHAPE);
    }
    const long long k_ld = g.k_ld ? g.k_ld : g.kv_heads * g.head_dim;
    const long long v_ld = g.v_ld ? g.v_ld : g.kv_heads * g.head_dim;
    /* The host's 1 / sqrtf(head_dim), so the device multiplies by the same f32 (rad_kv_i4r_norm). */
    const float nrm = 1.0f / sqrtf((float)g.head_dim);
    const bool chain = !streamed && r4d_geti_or(a, "chain", 0) != 0 && g.T <= 64;
#define R4D_KVR_E(KER, HD, ST)                                                                   \
    (bits == 6 ? R4D_KVR_E2(KER, HD, 6, ST) : R4D_KVR_E2(KER, HD, 4, ST))
#define R4D_KVR_E2(KER, HD, B, ST)                                                               \
    R4D_EMIT(stream, (KER<HD, B, ST>), dim3((uint32_t)g.T, (uint32_t)g.kv_heads), dim3(64), 0,   \
             (const uint16_t*)r4d_addr(g.k), (const uint16_t*)r4d_addr(g.v),                     \
             (const int32_t*)r4d_addr(g.sm), (uint8_t*)r4d_addr(g.kv),                           \
             (int32_t*)(res ? r4d_addr(res) : 0), (uint8_t*)(host ? r4d_addr(host) : 0),         \
             (int32_t*)(sb ? r4d_addr(sb) : 0),                                                  \
             (uint32_t)g.kv_heads, (uint32_t)g.block_size, (uint32_t)blocks, (uint32_t)slots,    \
             (uint32_t)k_ld, (uint32_t)v_ld, nrm, rad_kv_i4r_rot_mask())
#define R4D_KVR_HD(HD)                                                                           \
    (streamed ? R4D_KVR_E(kv_store_i4r_kernel, HD, 1)                                            \
              : chain ? R4D_KVR_E(r4dchain_kv_store_i4r, HD, 0) : R4D_KVR_E(kv_store_i4r_kernel, HD, 0))
    const int erc = g.head_dim == 64 ? R4D_KVR_HD(64) : g.head_dim == 128 ? R4D_KVR_HD(128)
                                                                         : R4D_KVR_HD(256);
#undef R4D_KVR_HD
#undef R4D_KVR_E2
#undef R4D_KVR_E
    return erc == RAD_OK ? RAD_OK : RAD_E_DEVICE;
}
extern "C" int r4d_rad_kv_store_i4r(const RadArgs* a, RadStream stream) {
    return kv_store_i4r_launch(a, stream, false);
}

/* ------------------------------------------------------------------ logits_gemm
 *
 * gemm_nt's arithmetic with `n_vocab`/`n_embd` for N/K, but writing f32 (see the kernel above).
 * M is one row per sampled position: `gather_rows` runs first, since ungathered logits at
 * max_tok 8192 and a 248K vocabulary would be 8 GiB. */

enum { LG_X = 0, LG_W, LG_Y };

extern "C" int r4d_rad_logits_gemm(const RadArgs* a, RadStream s) {
    const RadTensor* x = r4d_opt(a, LG_X);
    const RadTensor* w = r4d_opt(a, LG_W);
    const RadTensor* y = r4d_opt(a, LG_Y);
    if (!x || !w || !y) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_bf16(x));
    R4D_NEED(dt_bf16(w));
    /* f32 output, checked. */
    if (y->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(w)) return R4D_NO(RAD_E_STRIDE);

    const long long n_vocab = r4d_geti_or(a, "n_vocab", r4d_dim(w, 0));
    const long long n_embd  = r4d_geti_or(a, "n_embd", r4d_dim(w, 1));
    if (n_vocab <= 0 || n_embd <= 0) return R4D_NO(RAD_E_SHAPE);
    if (w->rank != 2 || w->shape[0] != n_vocab || w->shape[1] != n_embd)
        return R4D_NO(RAD_E_SHAPE);

    long long M = 0, My = 0;
    const long long x_ld = r4d_rows_pitch(x, n_embd, &M);
    const long long y_ld = r4d_rows_pitch(y, n_vocab, &My);
    if (x_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_aligned(x->data, 16) || !r4d_aligned(w->data, 16)) return R4D_NO(RAD_E_ALIGN);

    return r4d_logits_gemm_bf16(r4d_addr(x), r4d_addr(w), r4d_addr(y), (int)M, (int)n_embd,
                                (int)n_vocab, (int)x_ld, (int)y_ld,
                                (long)(uintptr_t)s) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* logits_gemm_bf16_cols: the operands and checks above, then the column form at the n_embd of its
 * row's constraint, with the activation's rows whole 16 bytes. */
extern "C" int r4d_rad_logits_gemm_cols(const RadArgs* a, RadStream s) {
    const RadTensor* x = r4d_opt(a, LG_X);
    const RadTensor* w = r4d_opt(a, LG_W);
    const RadTensor* y = r4d_opt(a, LG_Y);
    if (!x || !w || !y) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_bf16(x));
    R4D_NEED(dt_bf16(w));
    if (y->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(w)) return R4D_NO(RAD_E_STRIDE);
    const long long n_vocab = r4d_geti_or(a, "n_vocab", r4d_dim(w, 0));
    const long long n_embd  = r4d_geti_or(a, "n_embd", r4d_dim(w, 1));
    if (n_vocab <= 0 || (n_embd != 256 && n_embd != 4096 && n_embd != 5120))
        return R4D_NO(RAD_E_SHAPE);
    if (w->rank != 2 || w->shape[0] != n_vocab || w->shape[1] != n_embd)
        return R4D_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = r4d_rows_pitch(x, n_embd, &M);
    const long long y_ld = r4d_rows_pitch(y, n_vocab, &My);
    if (x_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_aligned(x->data, 16) || !r4d_aligned(w->data, 16) || x_ld % 8)
        return R4D_NO(RAD_E_ALIGN);
    const bool chain = n_embd == 256 && r4d_geti_or(a, "chain", 0) != 0 && M <= 64;
    return logits_gemm_bf16_cols_emit(r4d_addr(x), r4d_addr(w), r4d_addr(y), (int)M, (int)n_embd,
                                     (int)n_vocab, (int)x_ld, (int)y_ld,
                                     (long)(uintptr_t)s, chain) == 0 ? RAD_OK : RAD_E_DEVICE;
}
