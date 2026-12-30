/* Backend-only tails for libhalo: kv_store_fp8 (and streamed fp8), kv_store_fp8v4, kv_store_k6v4,
 * and logits_gemm_bf16. Hardware-neutral model_bf16 ops live in libgeneric/gen_model_bf16.hip and
 * libgeneric/gen_model_kv_rope.hip. */
#include "halo.h"
#include "halo_args.h"
#include "halo_emit.h"
#include "halo_common.h"
#include "halo_fp8_wmma.h"
#include "halo_chain.h"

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
        pk = halo_fp8::cvt_pk_fp8_f32(fminf(fmaxf(kf[0], -448.0f), 448.0f),
                                             fminf(fmaxf(kf[1], -448.0f), 448.0f), pk, false);
        pk = halo_fp8::cvt_pk_fp8_f32(fminf(fmaxf(kf[2], -448.0f), 448.0f),
                                             fminf(fmaxf(kf[3], -448.0f), 448.0f), pk, true);
        pv = halo_fp8::cvt_pk_fp8_f32(fminf(fmaxf(vf[0], -448.0f), 448.0f),
                                             fminf(fmaxf(vf[1], -448.0f), 448.0f), pv, false);
        pv = halo_fp8::cvt_pk_fp8_f32(fminf(fmaxf(vf[2], -448.0f), 448.0f),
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
        s_sl = halo_kv_stream_claim(res, slot_block, blk, slots, res[blk],
                                    halo_kv_stream_first(slot, t, s, off));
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
            pk = halo_fp8::cvt_pk_fp8_f32(fminf(fmaxf(kf[0], -448.0f), 448.0f),
                                                 fminf(fmaxf(kf[1], -448.0f), 448.0f), pk, false);
            pk = halo_fp8::cvt_pk_fp8_f32(fminf(fmaxf(kf[2], -448.0f), 448.0f),
                                                 fminf(fmaxf(kf[3], -448.0f), 448.0f), pk, true);
            pv = halo_fp8::cvt_pk_fp8_f32(fminf(fmaxf(vf[0], -448.0f), 448.0f),
                                                 fminf(fmaxf(vf[1], -448.0f), 448.0f), pv, false);
            pv = halo_fp8::cvt_pk_fp8_f32(fminf(fmaxf(vf[2], -448.0f), 448.0f),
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

// The fp8_v4 store: K as kv_store_fp8 writes it, V as int4 in groups of 32 with an f16 scale
// (absmax / 7). Four columns a thread as above, so a group of 32 is 8 lanes; head_dim is a multiple
// of 32, so a group never straddles two heads. A token's row is `row` bytes. K6 is the k6_v4 store:
// K as int6 in groups of 32 (absmax / 31) in the row layout of abi/rad_builder.h's RAD_KVQ_K6V4, V
// as above after it.
template <int K6>
__global__ __launch_bounds__(kThreads) void kv_store_fp8v4_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    uint32_t head_dim, uint32_t kv_heads, uint32_t block_size, uint32_t n_blocks,
    uint32_t k_ld, uint32_t v_ld, float k_inv, float v_inv, uint32_t row) {
    const uint32_t t = blockIdx.x;
    const int32_t s = slot[t];
    if (s < 0 || (uint32_t)s / block_size >= n_blocks) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    const size_t slot_base = ((size_t)blk * kv_heads * block_size + (size_t)off) * row;
    const size_t head_step = (size_t)block_size * row;

    for (uint32_t j = threadIdx.x * 4u; j < kv_heads * head_dim; j += kThreads * 4u) {
        const uint32_t h = j / head_dim, d = j % head_dim;
        uint8_t* __restrict__ c = kv + slot_base + (size_t)h * head_step;
        float kf[4], vf[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            kf[e] = bf16_to_f32(k[(size_t)t * k_ld + j + (uint32_t)e]) * k_inv;
            vf[e] = bf16_to_f32(v[(size_t)t * v_ld + j + (uint32_t)e]) * v_inv;
        }
        const uint32_t voff = K6 ? head_dim * 3 / 4 : head_dim;
        const uint32_t vsoff = K6 ? head_dim * 21 / 16 : head_dim * 3 / 2;
        if constexpr (K6) {
            // A group of 32 is 8 lanes; its scale absmax / 31 in f16, codes 6-bit two's complement.
            float kmax = fmaxf(fmaxf(fabsf(kf[0]), fabsf(kf[1])), fmaxf(fabsf(kf[2]), fabsf(kf[3])));
            for (int m = 4; m >= 1; m >>= 1) kmax = fmaxf(kmax, __shfl_xor(kmax, m, 32));
            // Clamped so 31 times it stays an f16 (65504): a group gone inf
            // or NaN decodes finite, as the E4M3 form's clamp to 448 does.
            const __fp16 k16 = (__fp16)fminf(kmax / 31.0f, 2112.0f);
            const float ksc = (float)k16;
            uint32_t q[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float r = ksc > 0.0f ? rintf(kf[e] / ksc) : 0.0f;
                q[e] = (uint32_t)((int)fminf(fmaxf(r, -31.0f), 31.0f)) & 0x3Fu;
            }
            *(uint16_t*)(c + d / 2) = (uint16_t)((q[0] & 15u) | ((q[1] & 15u) << 4) |
                                                 ((q[2] & 15u) << 8) | ((q[3] & 15u) << 12));
            // The high bits of dims x..x+3 of a 16-dim chunk (x = d % 16 in 0, 4, 8, 12): bits
            // 0-3 of bytes x/2 and x/2+1 for x < 8, bits 4-7 of bytes (x-8)/2 and (x-8)/2+1 for
            // x >= 8. The lane two over holds the dims eight on, so the lower lane writes both.
            const uint32_t hb = ((q[0] >> 4) | ((q[1] >> 4) << 2)) | ((((q[2] >> 4) | ((q[3] >> 4) << 2))) << 8);
            const uint32_t up = (uint32_t)__shfl_xor((int)hb, 2, 32);
            if ((d & 15u) < 8u)
                *(uint16_t*)(c + head_dim / 2 + (d / 16) * 4 + (d & 7u) / 2) = (uint16_t)(hb | (up << 4));
            if ((d & 31u) == 0)
                *(uint16_t*)(c + head_dim * 5 / 4 + (d / 32) * 2) = __builtin_bit_cast(uint16_t, k16);
        } else {
            int pk = 0;
            pk = halo_fp8::cvt_pk_fp8_f32(fminf(fmaxf(kf[0], -448.0f), 448.0f),
                                                 fminf(fmaxf(kf[1], -448.0f), 448.0f), pk, false);
            pk = halo_fp8::cvt_pk_fp8_f32(fminf(fmaxf(kf[2], -448.0f), 448.0f),
                                                 fminf(fmaxf(kf[3], -448.0f), 448.0f), pk, true);
            *(uint32_t*)(c + d) = (uint32_t)pk;
        }

        float amax = fmaxf(fmaxf(fabsf(vf[0]), fabsf(vf[1])), fmaxf(fabsf(vf[2]), fabsf(vf[3])));
        for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor(amax, m, 32));
        // Clamped so 7 times it stays an f16: see the K scale above.
        const __fp16 s16 = (__fp16)fminf(amax / 7.0f, 8188.0f);
        const float sc = (float)s16;
        uint32_t q[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float r = sc > 0.0f ? rintf(vf[e] / sc) : 0.0f;
            q[e] = (uint32_t)((int)fminf(fmaxf(r, -7.0f), 7.0f)) & 0xFu;
        }
        *(uint16_t*)(c + voff + d / 2) = (uint16_t)(q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12));
        if ((d & 31u) == 0)
            *(uint16_t*)(c + vsoff + (d / 32) * 2) = __builtin_bit_cast(uint16_t, s16);
    }
}

// The int8 store (abi/rad_builder.h): a head's K and its V each as int8 codes against one f16
// scale, the head's absmax / 127, written after the codes. One workgroup a (token, head) and one
// dim a lane, so the absmax is a block reduction through LDS. The scale is rounded to f16 first
// and the codes are taken against the rounded value, which is what a reader multiplies by; it is
// clamped so 127 times it stays an f16. An all-zero head stores scale 0 and codes 0.
//
// kv_i8_quant is a lane's part of that: its K and V codes and the head's two scales. It holds the
// block's barrier, so every lane of the block calls it, a padding row's included.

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
    return HALO_EMIT(stream, kv_store_fp8_kernel, dim3((uint32_t)M), dim3(kThreads), 0,
                    (const uint16_t*)k, (const uint16_t*)v, (const int32_t*)slot,
                    (uint8_t*)kv, (uint32_t)head_dim, (uint32_t)kv_heads,
                    (uint32_t)block_size, (uint32_t)n_blocks, (uint32_t)k_ld, (uint32_t)v_ld,
                    1.0f / k_scale, 1.0f / v_scale) == RAD_OK ? 0 : -4;
}

extern "C" int halo_kv_store_fp8(long k, long v, long slot, long kv, int M, int head_dim,
                                int kv_heads, int block_size, int n_blocks,
                                int k_ld, int v_ld, float k_scale, float v_scale, long stream) {
    return kv_store_fp8_emit(k, v, slot, kv, M, head_dim, kv_heads, block_size, n_blocks,
                             k_ld, v_ld, k_scale, v_scale, (RadStream)(uintptr_t)stream);
}

// ================================================================================ logits_gemm
//
// The output is f32, which is why this kernel exists: `logits_gemm` is halo_gemm_bf16_nt_m16's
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

__global__ __launch_bounds__(kThreads) void logits_gemm_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ w, float* __restrict__ c,
    uint32_t M, uint32_t K, uint32_t N, uint32_t a_ld, uint32_t c_ld) {
    __shared__ float lds[kWaves][kLgRows];
    const uint32_t j = blockIdx.x;
    if (j >= N) return;
    const uint16_t* __restrict__ wj = w + (size_t)j * K;

    for (uint32_t r0 = 0; r0 < M; r0 += kLgRows) {
        const uint32_t nr = (M - r0) < kLgRows ? (M - r0) : kLgRows;
        float acc[kLgRows];
#pragma unroll
        for (uint32_t i = 0; i < kLgRows; ++i) acc[i] = 0.0f;

        for (uint32_t k = threadIdx.x * kLgVec; k < K; k += kThreads * kLgVec) {
            uint16_t wv[kLgVec];
#pragma unroll
            for (uint32_t p = 0; p < kLgVec; ++p) wv[p] = wj[k + p];
            for (uint32_t i = 0; i < nr; ++i) {
                const uint16_t* __restrict__ ar = a + (size_t)(r0 + i) * a_ld + k;
                float s = 0.0f;
#pragma unroll
                for (uint32_t p = 0; p < kLgVec; ++p) s += bf16_to_f32(ar[p]) * bf16_to_f32(wv[p]);
                acc[i] += s;
            }
        }

        for (uint32_t i = 0; i < nr; ++i) {
            float v = acc[i];
            v = halo_wave_sum(v);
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
                    v[x][i] += halo_wave_sum(acc);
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

// The column form at an n_embd that is not a multiple of 2048, such as Gemma 4's 2816 (libr4d's
// logits_gemm_cols_k_kernel, r4d_model_bf16.hip, with libhalo's butterfly). There a thread of
// logits_gemm_kernel holds KLO + 1 chunks while 32q + l < QB * 32, else KLO (KLO = K / 2048,
// QB = (K % 2048) / 256): at 2816 waves 0-2 of its block sum two chunks and waves 3-7 one.
//
// BYTE-IDENTICAL to logits_gemm_kernel, as logits_gemm_cols_kernel is: lane l runs thread 32q + l
// in turn for q = 0..7, with that thread's own chunk count, so every (row, column) keeps the block
// kernel's order -- each chunk an eight-term sum from 0, the thread's chunks added from 0 in k
// order, the lane butterfly per q, the wave sums added from 0 in q order. A q step works XH
// columns by RH rows at a time; which (row, column) pair is visited first changes nothing in any
// pair's sum.
constexpr uint32_t kLgSpan = kThreads * kLgVec;   // 2048: the k stride of one thread's chunks

template <uint32_t KI, uint32_t K, uint32_t C, uint32_t R, uint32_t XH, uint32_t RH>
__device__ __forceinline__ void logits_cols_q(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ w, uint32_t q, uint32_t lane,
    uint32_t j0, uint32_t N, uint32_t r0, uint32_t nr, uint32_t a_ld, float (&v)[C][R]) {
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
        for (uint32_t rb = 0; rb < R; rb += RH) {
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
                    v[xb + x][rb + i] += halo_wave_sum(acc);
                }
            }
        }
    }
}

// C columns a wave, R rows a pass over the weight (R <= 32: lane i writes row i); the steps whose
// threads hold KLO + 1 chunks work XH_HI columns x RH_HI rows at a time, the others XH_LO x RH_LO.
template <uint32_t K, uint32_t C, uint32_t R, uint32_t XH_HI, uint32_t RH_HI, uint32_t XH_LO,
          uint32_t RH_LO>
__global__ __launch_bounds__(kThreads) void logits_gemm_cols_k_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ w, float* __restrict__ c,
    uint32_t M, uint32_t N, uint32_t a_ld, uint32_t c_ld) {
    static_assert(K % (kWave * kLgVec) == 0, "a wave's 32 lanes must hold the same chunk count");
    static_assert(C % XH_HI == 0 && C % XH_LO == 0 && R % RH_HI == 0 && R % RH_LO == 0 && R <= kWave,
                  "a step's columns and rows must divide the wave's");
    constexpr uint32_t KLO = K / kLgSpan, QB = (K % kLgSpan) / (kWave * kLgVec);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint32_t j0 = (blockIdx.x * kWaves + wave) * C;
    if (j0 >= N) return;
    for (uint32_t r0 = 0; r0 < M; r0 += R) {
        const uint32_t nr = (M - r0) < R ? (M - r0) : R;
        float v[C][R];
#pragma unroll
        for (uint32_t x = 0; x < C; ++x)
#pragma unroll
            for (uint32_t i = 0; i < R; ++i) v[x][i] = 0.0f;
#pragma unroll 1
        for (uint32_t q = 0; q < QB; ++q)
            logits_cols_q<KLO + 1, K, C, R, XH_HI, RH_HI>(a, w, q, lane, j0, N, r0, nr, a_ld, v);
#pragma unroll 1
        for (uint32_t q = QB; q < kWaves; ++q)
            logits_cols_q<KLO, K, C, R, XH_LO, RH_LO>(a, w, q, lane, j0, N, r0, nr, a_ld, v);
#pragma unroll
        for (uint32_t x = 0; x < C; ++x) {
            float out = 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < R; ++i)
                if (i == lane) out = v[x][i];
            if (lane < nr && j0 + x < N) c[(size_t)(r0 + lane) * c_ld + j0 + x] = out;
        }
    }
}

/* plane_copy: the first M = ref->shape[0] rows of `src` into `dst`, where either side is a rank-2
 * [rows, n] view or a rank-3 [1, rows, n] plane of a larger buffer (libr4d's plane_copy_bf16,
 * r4d_inkling.hip). The row count comes from `ref`, not from `dst`: Inkling 2 copies the step's
 * rows into one plane of its [blocks, max_tok, H] buffer, and an elementwise row that takes M from
 * its output (add, mul) can only fill the whole plane. Every element is moved as it is. */
template <bool VEC8, class CH = HaloUnchained>
__global__ __launch_bounds__(kThreads) void plane_copy_kernel(
    const uint16_t* __restrict__ src, long long s_ld, uint16_t* __restrict__ dst, long long d_ld,
    long long M, int n) {
    if constexpr (CH::on) halo_chain_wait();
    if constexpr (VEC8) {
        const int c8 = (int)(blockIdx.x * kThreads + threadIdx.x) * 8;
        if (c8 < n)
            for (long long m = (long long)blockIdx.y; m < M; m += (long long)gridDim.y)
                *(uint4*)(dst + m * d_ld + c8) = *(const uint4*)(src + m * s_ld + c8);
    } else {
        const int c = (int)(blockIdx.x * kThreads + threadIdx.x);
        if (c < n)
            for (long long m = (long long)blockIdx.y; m < M; m += (long long)gridDim.y)
                dst[m * d_ld + c] = src[m * s_ld + c];
    }
    if constexpr (CH::on) halo_chain_done();
}

/* A plane's rows and pitch: rank 2 [rows, n] or rank 3 [1, rows, n], unit stride along n. */
static bool plane_view(const RadTensor* t, long long n, long long* rows, long long* ld) {
    if (!t || !t->data || t->dtype != RAD_BF16) return false;
    if (t->rank == 2) {
        if (t->shape[1] != n || t->stride[1] != 1 || t->stride[0] < n) return false;
        *rows = t->shape[0];
        *ld = t->stride[0];
        return true;
    }
    if (t->rank == 3) {
        if (t->shape[0] != 1 || t->shape[2] != n || t->stride[2] != 1 || t->stride[1] < n) return false;
        *rows = t->shape[1];
        *ld = t->stride[1];
        return true;
    }
    return false;
}

}  // namespace

//   a  [M][K]       bf16, `a_ld` elements a row (0 = K)
//   w  [N][K]       bf16, tight
//   c  [M][N]       f32,  `c_ld` elements a row (0 = N)
extern "C" int halo_logits_gemm_bf16(long a, long w, long c, int M, int K, int N,
                                    int a_ld, int c_ld, long stream) {
    if (!a || !w || !c) return -1;
    if (M <= 0 || K <= 0 || N <= 0) return -2;
    if (K % (int)kLgVec) return -3;      // a thread owns eight columns; see the kernel
    if (!a_ld) a_ld = K;
    if (!c_ld) c_ld = N;
    hipLaunchKernelGGL(logits_gemm_kernel, dim3((uint32_t)N), dim3(kThreads), 0,
                       (hipStream_t)stream, (const uint16_t*)a, (const uint16_t*)w, (float*)c,
                       (uint32_t)M, (uint32_t)K, (uint32_t)N, (uint32_t)a_ld, (uint32_t)c_ld);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// The column form; n_embd must be 4096 or 2816 and an activation row whole 16 bytes.
extern "C" int halo_logits_gemm_bf16_cols(long a, long w, long c, int M, int K, int N, int a_ld,
                                         int c_ld, long stream) {
    if (!a || !w || !c) return -1;
    if (M <= 0 || N <= 0) return -2;
    if (!a_ld) a_ld = K;
    if (!c_ld) c_ld = N;
    if (a_ld % (int)kLgVec) return -3;
    const uint32_t per = kWaves * kLgCols;
    const dim3 grid(((uint32_t)N + per - 1) / per);
    const hipStream_t st = (hipStream_t)stream;
    const uint16_t* ap = (const uint16_t*)a;
    const uint16_t* wp = (const uint16_t*)w;
    float* cp = (float*)c;
    if (K == (int)(kLgKi * kThreads * kLgVec)) {
        hipLaunchKernelGGL(logits_gemm_cols_kernel, grid, dim3(kThreads), 0, st, ap, wp, cp,
                           (uint32_t)M, (uint32_t)N, (uint32_t)a_ld, (uint32_t)c_ld);
    } else if (K == 2816) {
        // Two columns a wave and sixteen rows a pass, so a verify step's rows (M <= 16) read the
        // weight once; four columns by eight rows reads it twice past eight rows (the second
        // pass misses the cache).
        constexpr uint32_t C = 2;
        hipLaunchKernelGGL((logits_gemm_cols_k_kernel<2816, C, 16, 2, 8, 2, 8>),
                           dim3(((uint32_t)N + kWaves * C - 1) / (kWaves * C)), dim3(kThreads), 0,
                           st, ap, wp, cp, (uint32_t)M, (uint32_t)N, (uint32_t)a_ld,
                           (uint32_t)c_ld);
    } else {
        return -3;
    }
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// ============================================================== the plugin ABI entry points
//
// Unpacking RadArgs and deriving row pitches belongs to the kernel library (libhalo/halo_args.h).
// The kernels take raw pointers and one pitch, so anything unpitched must be tight (spec 2.1).
// Before each launch an op checks:
//
//   * the dtype, from the operand itself: a row's `dtype` constraint is a necessary condition on
//     the geometry, not a promise about the tensors, and an f32 operand read as bf16 is garbage.
//   * the row pitch: halo_rows_pitch() returns elements, or -1 (RAD_E_STRIDE) for a strided inner
//     axis.
//   * the row count, from the operand, never the `M` parameter: M is ranged, so the args hold the

static inline int dt_bf16(const RadTensor* t) {
    return (t && t->dtype == RAD_BF16) ? RAD_OK : RAD_E_DTYPE;
}
static inline int dt_i32(const RadTensor* t) {
    return (t && (t->dtype == RAD_I32 || t->dtype == RAD_U32)) ? RAD_OK : RAD_E_DTYPE;
}

#define HALO_NEED(x) do { const int _s = (x); if (_s != RAD_OK) return HALO_NO(_s); } while (0)

enum { KS_K = 0, KS_V, KS_SLOT, KS_CACHE };

struct KvStoreGeom {
    const RadTensor *k, *v, *sm, *kv;
    long long head_dim, block_size, kv_heads, n_blocks, k_ld, v_ld, T;
};

/* A token's row in a (block, head) page is head_dim * row_per_hd16 / 16 + row_extra elements
 * (row_extra 4: the int8 cache's two f16 scales). */
static int kv_store_geom(const RadArgs* a, KvStoreGeom* g, long long row_per_hd16 = 32,
                         long long row_extra = 0) {
    g->k  = halo_opt(a, KS_K);
    g->v  = halo_opt(a, KS_V);
    g->sm = halo_opt(a, KS_SLOT);
    g->kv = halo_opt(a, KS_CACHE);
    if (!g->k || !g->v || !g->sm || !g->kv) return HALO_NO(RAD_E_INVAL);
    HALO_NEED(dt_bf16(g->k));
    HALO_NEED(dt_bf16(g->v));
    HALO_NEED(dt_i32(g->sm));
    if (!halo_contig(g->sm) || !halo_contig(g->kv)) return HALO_NO(RAD_E_STRIDE);

    g->head_dim   = halo_geti_or(a, "head_dim", halo_dim(g->k, (int)g->k->rank - 1));
    g->block_size = halo_geti_or(a, "block_size", 0);
    g->kv_heads   = halo_geti_or(a, "n_head_kv", g->kv->rank == 4 ? g->kv->shape[1] : 0);
    if (g->head_dim <= 0 || g->block_size <= 0 || g->kv_heads <= 0) return HALO_NO(RAD_E_SHAPE);
    /* The shared paged layout is [n_blocks, kv_heads, block_size, 2*head_dim]; refuse a cache that
     * disagrees. */
    if (g->kv->rank != 4) return HALO_NO(RAD_E_SHAPE);
    if (g->kv->shape[1] != g->kv_heads || g->kv->shape[2] != g->block_size ||
        g->kv->shape[3] != g->head_dim * row_per_hd16 / 16 + row_extra) return HALO_NO(RAD_E_SHAPE);
    g->n_blocks = g->kv->shape[0];

    const long long lane = g->kv_heads * g->head_dim;
    long long M = 0, Mv = 0;
    g->k_ld = halo_rows_pitch(g->k, lane, &M);
    g->v_ld = halo_rows_pitch(g->v, lane, &Mv);
    if (g->k_ld < 0 || g->v_ld < 0) return HALO_NO(RAD_E_STRIDE);
    g->T = halo_numel(g->sm);
    if (g->T <= 0 || M < g->T || Mv < g->T) return HALO_NO(RAD_E_SHAPE);
    return RAD_OK;
}


extern "C" int halo_rad_kv_store_fp8(const RadArgs* a, RadStream stream) {
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g);
    if (rc != RAD_OK) return rc;
    if (g.kv->dtype != RAD_F8E4M3) return HALO_NO(RAD_E_DTYPE);
    /* Four columns per thread, so a head must be whole groups. */
    if (g.head_dim % 4) return HALO_NO(RAD_E_SHAPE);

    const double ks = halo_getf(a, "k_scale", 1.0);
    const double vs = halo_getf(a, "v_scale", 1.0);
    if (!(ks > 0.0) || !(vs > 0.0)) return HALO_NO(RAD_E_INVAL);

    return kv_store_fp8_emit(halo_addr(g.k), halo_addr(g.v), halo_addr(g.sm), halo_addr(g.kv),
                             (int)g.T, (int)g.head_dim, (int)g.kv_heads, (int)g.block_size,
                             (int)g.n_blocks, (int)g.k_ld, (int)g.v_ld,
                             (float)ks, (float)vs, stream) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* The fp8_v4 and k6_v4 stores: the cache's last extent is a token's row, 25 or 22 * head_dim / 16
 * bytes. */
static int kv_store_q4(const RadArgs* a, RadStream stream, int k6) {
    const long long r16 = k6 ? 22 : 25;
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g, r16);
    if (rc != RAD_OK) return rc;
    if (g.kv->dtype != RAD_F8E4M3) return HALO_NO(RAD_E_DTYPE);
    if (g.head_dim % 32) return HALO_NO(RAD_E_SHAPE);
    const double ks = halo_getf(a, "k_scale", 1.0);
    const double vs = halo_getf(a, "v_scale", 1.0);
    if (!(ks > 0.0) || !(vs > 0.0)) return HALO_NO(RAD_E_INVAL);
    long long k_ld = g.k_ld ? g.k_ld : g.kv_heads * g.head_dim;
    long long v_ld = g.v_ld ? g.v_ld : g.kv_heads * g.head_dim;
    if (k6)
        return HALO_EMIT(stream, kv_store_fp8v4_kernel<1>, dim3((uint32_t)g.T), dim3(kThreads), 0,
                        (const uint16_t*)halo_addr(g.k), (const uint16_t*)halo_addr(g.v),
                        (const int32_t*)halo_addr(g.sm), (uint8_t*)halo_addr(g.kv),
                        (uint32_t)g.head_dim, (uint32_t)g.kv_heads, (uint32_t)g.block_size,
                        (uint32_t)g.n_blocks, (uint32_t)k_ld, (uint32_t)v_ld, (float)(1.0 / ks),
                        (float)(1.0 / vs), (uint32_t)(g.head_dim * r16 / 16)) == RAD_OK ? RAD_OK : RAD_E_DEVICE;
    return HALO_EMIT(stream, kv_store_fp8v4_kernel<0>, dim3((uint32_t)g.T), dim3(kThreads), 0,
                    (const uint16_t*)halo_addr(g.k), (const uint16_t*)halo_addr(g.v),
                    (const int32_t*)halo_addr(g.sm), (uint8_t*)halo_addr(g.kv),
                    (uint32_t)g.head_dim, (uint32_t)g.kv_heads, (uint32_t)g.block_size,
                    (uint32_t)g.n_blocks, (uint32_t)k_ld, (uint32_t)v_ld, (float)(1.0 / ks),
                    (float)(1.0 / vs), (uint32_t)(g.head_dim * r16 / 16)) == RAD_OK ? RAD_OK : RAD_E_DEVICE;
}
extern "C" int halo_rad_kv_store_fp8v4(const RadArgs* a, RadStream stream) { return kv_store_q4(a, stream, 0); }
extern "C" int halo_rad_kv_store_k6v4(const RadArgs* a, RadStream stream) { return kv_store_q4(a, stream, 1); }

extern "C" int halo_rad_kv_store_streamed(const RadArgs* a, RadStream stream) {
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g);
    if (rc != RAD_OK) return rc;
    if (g.kv->dtype != RAD_F8E4M3) return HALO_NO(RAD_E_UNSUPPORTED);
    if (g.head_dim % 4) return HALO_NO(RAD_E_SHAPE);

    const RadTensor* res  = halo_opt(a, 4);
    const RadTensor* host = halo_opt(a, 5);
    const RadTensor* sb   = halo_opt(a, 6);
    if (!res || !host) return HALO_NO(RAD_E_INVAL);
    if (res->dtype != RAD_I32 || !halo_contig(res)) return HALO_NO(RAD_E_STRIDE);
    if (host->dtype != RAD_U8 || !halo_contig(host) || host->rank != 2)
        return HALO_NO(RAD_E_STRIDE);
    if (sb && (sb->dtype != RAD_I32 || !halo_contig(sb))) return HALO_NO(RAD_E_STRIDE);

    const long long row    = g.kv_heads * g.block_size * 2 * g.head_dim;
    const long long blocks = host->shape[0], slots = g.kv->shape[0];
    if (blocks <= 0 || slots <= 0 || row <= 0) return HALO_NO(RAD_E_SHAPE);
    if (host->shape[1] != row || host->stride[0] != row) return HALO_NO(RAD_E_STRIDE);
    if (halo_numel(res) < blocks) return HALO_NO(RAD_E_SHAPE);
    if (sb && halo_numel(sb) < slots) return HALO_NO(RAD_E_SHAPE);

    const double ks = halo_getf(a, "k_scale", 1.0);
    const double vs = halo_getf(a, "v_scale", 1.0);
    if (!(ks > 0.0) || !(vs > 0.0)) return HALO_NO(RAD_E_INVAL);

    const long long k_ld = g.k_ld ? g.k_ld : g.kv_heads * g.head_dim;
    const long long v_ld = g.v_ld ? g.v_ld : g.kv_heads * g.head_dim;
    return HALO_EMIT(stream, kv_store_streamed_kernel<0>, dim3((uint32_t)g.T), dim3(kThreads), 0,
                     (const uint16_t*)halo_addr(g.k), (const uint16_t*)halo_addr(g.v),
                     (const int32_t*)halo_addr(g.sm), (uint8_t*)halo_addr(g.kv),
                     (int32_t*)halo_addr(res), (uint8_t*)halo_addr(host),
                     (int32_t*)(sb ? halo_addr(sb) : 0),
                     (uint32_t)g.head_dim, (uint32_t)g.kv_heads, (uint32_t)g.block_size,
                     (uint32_t)blocks, (uint32_t)slots, (uint32_t)k_ld, (uint32_t)v_ld,
                     (float)(1.0 / ks), (float)(1.0 / vs)) == RAD_OK ? RAD_OK : RAD_E_DEVICE;
}

/* M is one row per sampled position: `gather_rows` runs first, since ungathered logits at
 * max_tok 8192 and a 248K vocabulary would be 8 GiB. */

enum { LG_X = 0, LG_W, LG_Y };

extern "C" int halo_rad_logits_gemm(const RadArgs* a, RadStream s) {
    const RadTensor* x = halo_opt(a, LG_X);
    const RadTensor* w = halo_opt(a, LG_W);
    const RadTensor* y = halo_opt(a, LG_Y);
    if (!x || !w || !y) return HALO_NO(RAD_E_INVAL);
    HALO_NEED(dt_bf16(x));
    HALO_NEED(dt_bf16(w));
    /* f32 output, checked. */
    if (y->dtype != RAD_F32) return HALO_NO(RAD_E_DTYPE);
    if (!halo_contig(w)) return HALO_NO(RAD_E_STRIDE);

    const long long n_vocab = halo_geti_or(a, "n_vocab", halo_dim(w, 0));
    const long long n_embd  = halo_geti_or(a, "n_embd", halo_dim(w, 1));
    if (n_vocab <= 0 || n_embd <= 0) return HALO_NO(RAD_E_SHAPE);
    if (w->rank != 2 || w->shape[0] != n_vocab || w->shape[1] != n_embd)
        return HALO_NO(RAD_E_SHAPE);

    long long M = 0, My = 0;
    const long long x_ld = halo_rows_pitch(x, n_embd, &M);
    const long long y_ld = halo_rows_pitch(y, n_vocab, &My);
    if (x_ld < 0 || y_ld < 0) return HALO_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return HALO_NO(RAD_E_SHAPE);
    if (!halo_aligned(x->data, 16) || !halo_aligned(w->data, 16)) return HALO_NO(RAD_E_ALIGN);

    return halo_logits_gemm_bf16(halo_addr(x), halo_addr(w), halo_addr(y), (int)M, (int)n_embd,
                                (int)n_vocab, (int)x_ld, (int)y_ld,
                                (long)(uintptr_t)s) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* logits_gemm_bf16_cols: the operands and checks above, then the column form at the n_embd of its
 * row's constraint, with the activation's rows whole 16 bytes. */
extern "C" int halo_rad_logits_gemm_cols(const RadArgs* a, RadStream s) {
    const RadTensor* x = halo_opt(a, LG_X);
    const RadTensor* w = halo_opt(a, LG_W);
    const RadTensor* y = halo_opt(a, LG_Y);
    if (!x || !w || !y) return HALO_NO(RAD_E_INVAL);
    HALO_NEED(dt_bf16(x));
    HALO_NEED(dt_bf16(w));
    if (y->dtype != RAD_F32) return HALO_NO(RAD_E_DTYPE);
    if (!halo_contig(w)) return HALO_NO(RAD_E_STRIDE);
    const long long n_vocab = halo_geti_or(a, "n_vocab", halo_dim(w, 0));
    const long long n_embd  = halo_geti_or(a, "n_embd", halo_dim(w, 1));
    if (n_vocab <= 0 || (n_embd != 4096 && n_embd != 2816)) return HALO_NO(RAD_E_SHAPE);
    if (w->rank != 2 || w->shape[0] != n_vocab || w->shape[1] != n_embd)
        return HALO_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = halo_rows_pitch(x, n_embd, &M);
    const long long y_ld = halo_rows_pitch(y, n_vocab, &My);
    if (x_ld < 0 || y_ld < 0) return HALO_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return HALO_NO(RAD_E_SHAPE);
    if (!halo_aligned(x->data, 16) || !halo_aligned(w->data, 16) || x_ld % 8)
        return HALO_NO(RAD_E_ALIGN);
    return halo_logits_gemm_bf16_cols(halo_addr(x), halo_addr(w), halo_addr(y), (int)M, (int)n_embd,
                                     (int)n_vocab, (int)x_ld, (int)y_ld,
                                     (long)(uintptr_t)s) == 0 ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int halo_rad_plane_copy(const RadArgs* a, RadStream s) {
    const RadTensor* src = halo_opt(a, 0);
    const RadTensor* ref = halo_opt(a, 1);
    const RadTensor* dst = halo_opt(a, 2);
    if (!src || !ref || !dst || !src->data || !dst->data) return HALO_NO(RAD_E_INVAL);
    if (src->dtype != RAD_BF16 || dst->dtype != RAD_BF16) return HALO_NO(RAD_E_DTYPE);
    const long long n = halo_geti_or(a, "n", 0);
    if (n <= 0 || n > 0x7fffffffll || ref->rank < 2 || ref->shape[0] <= 0) return HALO_NO(RAD_E_SHAPE);
    const long long M = ref->shape[0];
    long long s_rows = 0, s_ld = 0, d_rows = 0, d_ld = 0;
    if (!plane_view(src, n, &s_rows, &s_ld) || !plane_view(dst, n, &d_rows, &d_ld))
        return HALO_NO(RAD_E_STRIDE);
    if (M > s_rows || M > d_rows) return HALO_NO(RAD_E_SHAPE);
    const bool vec8 = n % 8 == 0 && s_ld % 8 == 0 && d_ld % 8 == 0 &&
                      halo_aligned(src->data, 16) && halo_aligned(dst->data, 16);
    const unsigned gy = (unsigned)std::min<long long>(M, 65535);
    const unsigned nx = (unsigned)(((vec8 ? n / 8 : n) + kThreads - 1) / kThreads);
    const bool ch = halo_geti_or(a, "chain", 0) != 0 && M <= 64;
    const uint16_t* sp = (const uint16_t*)src->data;
    uint16_t* dp = (uint16_t*)dst->data;
    if (vec8) {
        if (ch) return HALO_EMIT(s, (plane_copy_kernel<true, r4dchain>), dim3(nx, gy), dim3(kThreads), 0, sp, s_ld, dp, d_ld, M, (int)n);
        return HALO_EMIT(s, (plane_copy_kernel<true, HaloUnchained>), dim3(nx, gy), dim3(kThreads), 0, sp, s_ld, dp, d_ld, M, (int)n);
    }
    if (ch) return HALO_EMIT(s, (plane_copy_kernel<false, r4dchain>), dim3(nx, gy), dim3(kThreads), 0, sp, s_ld, dp, d_ld, M, (int)n);
    return HALO_EMIT(s, (plane_copy_kernel<false, HaloUnchained>), dim3(nx, gy), dim3(kThreads), 0, sp, s_ld, dp, d_ld, M, (int)n);
}

/* `rmsnorm_rows` and `rope_rows`: libr4d's op names for the norm and the rotation whose launches
 * may take a short-row form (a wave a row at n <= 256 and 1024 rows or more; one angle a (token,
 * pair) turning every head at prefill row counts), each defined as the same bytes as the plain op.
 * libhalo runs the plain launch for both: those forms are libr4d's measurements on gfx1201, not
 * re-made here, and the schema promises only the plain op's bytes. */
