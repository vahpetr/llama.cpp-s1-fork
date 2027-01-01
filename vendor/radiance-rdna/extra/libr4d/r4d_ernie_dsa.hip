/* r4d_ernie_dsa.hip -- ERNIE-5.5 D-layer token-level Lightning Indexer & sparse Absorbed MLA:
 *   - r4d_rad_dsa_index_store: scatter token-level FP8 keys + F32 scales into paged U8 KV cache
 *   - r4d_rad_dsa_token_score: 1..64-head FP8 WMMA scoring over causal remote tokens (heads padded
 *     to a multiple of 16 with zero queries and gates: NemoChonk's indexer has 4)
 *   - r4d_rad_dsa_token_select: deterministic 4-pass radix top-k union local window -> slots
 *   - r4d_rad_mla_attn_sparse (+ scratch): sparse latent MQA over physical slots + optional rope/sink
 *     (a prefill chunk at 64 heads: the WMMA form of r4d_latent_mqa_wmma.h)
 */
#include "r4d_common.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_plugin.h"
#include "r4d_emit.h"
#include "r4d_fp8_wmma.h"
#include "r4d_latent_mqa_wmma.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace {

static inline bool is_bf16(const RadTensor* t)   { return t && t->dtype == (uint32_t)RAD_BF16; }
static inline bool is_f32(const RadTensor* t)    { return t && t->dtype == (uint32_t)RAD_F32; }
static inline bool is_i32(const RadTensor* t)    { return t && t->dtype == (uint32_t)RAD_I32; }
static inline bool is_u8(const RadTensor* t)     { return t && t->dtype == (uint32_t)RAD_U8; }
static inline bool is_f8e4m3(const RadTensor* t) { return t && t->dtype == (uint32_t)RAD_F8E4M3; }
static inline bool is_i8(const RadTensor* t)     { return t && t->dtype == (uint32_t)RAD_I8; }

static bool parse_head_mat_bf16(const RadTensor* t, long rows, long heads, long dim,
                                long* rs, long* hs) {
    if (!is_bf16(t) || t->shape[0] < rows) return false;
    if (t->rank == 3) {
        if (t->shape[1] != heads || t->shape[2] != dim) return false;
        if (t->stride[2] != 1 || t->stride[1] < dim || t->stride[0] < heads * t->stride[1])
            return false;
        *rs = (long)t->stride[0];
        *hs = (long)t->stride[1];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[1] != heads * dim) return false;
        if (t->stride[1] != 1 || t->stride[0] < heads * dim) return false;
        *rs = (long)t->stride[0];
        *hs = dim;
        return true;
    }
    return false;
}

__device__ __forceinline__ uint32_t bytes4(const uint8_t* p) {
    if (!((uintptr_t)p & 3u)) return *(const uint32_t*)p;
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

typedef r4d_u32x4 dsa_g16 __attribute__((aligned(1)));
typedef float     dsa_f4  __attribute__((ext_vector_type(4)));
typedef int       dsa_i4  __attribute__((ext_vector_type(4)));
typedef uint32_t  dsa_u2  __attribute__((ext_vector_type(2)));
__device__ __forceinline__ r4d_u32x4 dsa_ldg16(const uint8_t* p) {
    return *(const __attribute__((address_space(1))) dsa_g16*)p;
}
__device__ __forceinline__ dsa_u2 dsa_ldg_u2(const void* p) {
    return *(const __attribute__((address_space(1))) dsa_u2*)p;
}
__device__ __forceinline__ float dsa_ldg_f32(const void* p) {
    return *(const __attribute__((address_space(1))) float*)p;
}
__device__ __forceinline__ int32_t dsa_ldg_i32(const void* p) {
    return *(const __attribute__((address_space(1))) int32_t*)p;
}
__device__ __forceinline__ dsa_i4 dsa_ldg_i4(const void* p) {
    return *(const __attribute__((address_space(1))) dsa_i4*)p;
}
__device__ __forceinline__ dsa_f4 dsa_ldg_f4(const void* p) {
    return *(const __attribute__((address_space(1))) dsa_f4*)p;
}
__device__ __forceinline__ void dsa_stg_f4(void* p, dsa_f4 v) {
    *(__attribute__((address_space(1))) dsa_f4*)p = v;
}
__device__ __forceinline__ void dsa_stg_f32(void* p, float v) {
    *(__attribute__((address_space(1))) float*)p = v;
}
__device__ __forceinline__ void dsa_stg_i32(void* p, int32_t v) {
    *(__attribute__((address_space(1))) int32_t*)p = v;
}
__device__ __forceinline__ void dsa_stg_i4(void* p, dsa_i4 v) {
    *(__attribute__((address_space(1))) dsa_i4*)p = v;
}
/* Vector-cache 32-bit loads with an opaque VGPR zero offset so LLVM emits global_load_b32
 * rather than a scalar load behind r4d_chain_wait_vec(). */
__device__ __forceinline__ int32_t dsa_vldg_i32(const void* p) {
    uint32_t zv = 0u;
#if defined(__HIP_DEVICE_COMPILE__)
    asm("" : "+v"(zv));
#endif
    return *(const __attribute__((address_space(1))) int32_t*)((const uint8_t*)p + zv);
}
__device__ __forceinline__ float dsa_vldg_f32(const void* p) {
    uint32_t zv = 0u;
#if defined(__HIP_DEVICE_COMPILE__)
    asm("" : "+v"(zv));
#endif
    return *(const __attribute__((address_space(1))) float*)((const uint8_t*)p + zv);
}
__device__ __forceinline__ float dsa_pow2_rcp(float sc) {
    const uint32_t u = __float_as_uint(sc);
    if (u >= 0x00800000u && u <= 0x7E800000u) return __uint_as_float(0x7F000000u - u);
    return sc == 0.0f ? 0.0f : __fdiv_rn(1.0f, sc);
}
/* 3-bit rotation swizzle for 128-byte kb rows: conflict-free on both 64-bit stores and 128-bit
 * fragment loads across wave32. */
__device__ __forceinline__ int dsa_kb_swiz(int r) {
    return ((r & 1) << 2) | ((r >> 1) & 3);
}
__device__ __forceinline__ float dsa_relu(float x) {
#if defined(__GFX12__)
    float r;
    asm("v_max_num_f32 %0, 0, %1" : "=v"(r) : "v"(x));
    return r;
#else
    return fmaxf(x, 0.0f);
#endif
}

/* ====================================================================== dsa_index_store */

__device__ __forceinline__ void dsa_index_store_body(
    const uint8_t* __restrict__ k, const float* __restrict__ ks,
    const int32_t* __restrict__ sm, uint8_t* __restrict__ cache,
    int M, int bs, long pages, long kp, long ksp, long smp, long cp, long ct) {
    const int lane = (int)threadIdx.x & 31;
    const int m    = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (m >= M) return;

    /* Issue slot, key, and scale vector loads in parallel before checking slot bounds. */
    const int32_t  slot = __builtin_amdgcn_readfirstlane(dsa_vldg_i32(sm + (long)m * smp));
    const uint32_t w    = bytes4(k + (long)m * kp + lane * 4);
    const float    sc   = (lane == 0) ? dsa_vldg_f32(ks + (long)m * ksp) : 0.0f;
    if (slot < 0 || (long)slot >= pages * bs) return;

    const long page = (long)(bs == 16 ? (slot >> 4) : (slot / bs));
    const long off  = (long)(bs == 16 ? (slot & 15) : (slot % bs));
    uint8_t* dst    = cache + page * cp + off * ct;
    *(uint32_t*)(dst + lane * 4) = w;
    if (lane == 0) *(float*)(dst + 128) = sc;
}

template <class CH>
__global__ __launch_bounds__(128) void dsa_index_store_kernel(
    const uint8_t* __restrict__ k, const float* __restrict__ ks,
    const int32_t* __restrict__ sm, uint8_t* __restrict__ cache,
    int M, int bs, long pages, long kp, long ksp, long smp, long cp, long ct) {
    if (CH::on) r4d_chain_wait_vec();
    dsa_index_store_body(k, ks, sm, cache, M, bs, pages, kp, ksp, smp, cp, ct);
    if (CH::on) r4d_chain_done();
}

__device__ __forceinline__ float dsa_clamp448(float x) {
    return fminf(fmaxf(x, -448.0f), 448.0f);
}

__device__ __forceinline__ float dsa_ceil_pow2_bits(float x) {
    const uint32_t u = (__builtin_bit_cast(uint32_t, x) + 0x7FFFFFu) & 0x7F800000u;
    return __builtin_bit_cast(float, u);
}

template <bool ALIGNED>
__device__ __forceinline__ void dsa_load_norm_wb(
    const float* __restrict__ norm_w, const float* __restrict__ norm_b, int lane,
    float& w0, float& w1, float& w2, float& w3,
    float& b0, float& b1, float& b2, float& b3) {
    if constexpr (ALIGNED) {
        const dsa_f4 ww = dsa_ldg_f4(norm_w + lane * 4);
        w0 = ww[0]; w1 = ww[1]; w2 = ww[2]; w3 = ww[3];
        if (norm_b) {
            const dsa_f4 bw = dsa_ldg_f4(norm_b + lane * 4);
            b0 = bw[0]; b1 = bw[1]; b2 = bw[2]; b3 = bw[3];
        } else {
            b0 = 0.0f; b1 = 0.0f; b2 = 0.0f; b3 = 0.0f;
        }
    } else {
        const float* wp = norm_w + lane * 4;
        w0 = dsa_ldg_f32(wp + 0); w1 = dsa_ldg_f32(wp + 1);
        w2 = dsa_ldg_f32(wp + 2); w3 = dsa_ldg_f32(wp + 3);
        if (norm_b) {
            const float* bp = norm_b + lane * 4;
            b0 = dsa_ldg_f32(bp + 0); b1 = dsa_ldg_f32(bp + 1);
            b2 = dsa_ldg_f32(bp + 2); b3 = dsa_ldg_f32(bp + 3);
        } else {
            b0 = 0.0f; b1 = 0.0f; b2 = 0.0f; b3 = 0.0f;
        }
    }
}

template <bool ALIGNED>
__device__ __forceinline__ void dsa_index_store_fused_body(
    const uint16_t* __restrict__ k, const int32_t* __restrict__ sm, uint8_t* __restrict__ cache,
    const uint16_t* __restrict__ gate_in, float* __restrict__ gate_out,
    int M, int bs, int gate_cols, float eps, long pages, long kp, long smp, long cp, long ct,
    long gip, long gop, bool has_norm_b,
    float w0, float w1, float w2, float w3, float b0, float b1, float b2, float b3) {
    const int lane = (int)threadIdx.x & 31;
    const int m    = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (m >= M) return;

    /* Issue slot, key, and fast-path gate vector loads in parallel before any branch. */
    const int32_t slot = __builtin_amdgcn_readfirstlane(dsa_vldg_i32(sm + (long)m * smp));
    const uint16_t* xp = k + (long)m * kp + lane * 4;
    float x0, x1, x2, x3;
    if constexpr (ALIGNED) {
        const dsa_u2 xw = dsa_ldg_u2(xp);
        x0 = bf16w_lo(xw[0]);
        x1 = bf16w_hi(xw[0]);
        x2 = bf16w_lo(xw[1]);
        x3 = bf16w_hi(xw[1]);
    } else {
        x0 = bf16w_lo(ldg_u16(xp + 0));
        x1 = bf16w_lo(ldg_u16(xp + 1));
        x2 = bf16w_lo(ldg_u16(xp + 2));
        x3 = bf16w_lo(ldg_u16(xp + 3));
    }

    if (gate_in && gate_out) {
        const uint16_t* gp = gate_in + (long)m * gip;
        float* op          = gate_out + (long)m * gop;
        if (gate_cols <= 32) {
            if (lane < gate_cols) dsa_stg_f32(op + lane, bf16w_lo(ldg_u16(gp + lane)));
        } else {
            for (int j = lane; j < gate_cols; j += 32)
                dsa_stg_f32(op + j, bf16w_lo(ldg_u16(gp + j)));
        }
    }

    if (slot < 0 || (long)slot >= pages * bs) return;

    const float mean = r4d_wave_sum((x0 + x1) + (x2 + x3)) * (1.0f / 128.0f);
    const float d0 = x0 - mean, d1 = x1 - mean, d2 = x2 - mean, d3 = x3 - mean;
    const float var = r4d_wave_sum((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3)) * (1.0f / 128.0f);
    const float inv_std = rsqrtf(var + eps);

    float y0 = d0 * inv_std * w0;
    float y1 = d1 * inv_std * w1;
    float y2 = d2 * inv_std * w2;
    float y3 = d3 * inv_std * w3;
    if (has_norm_b) {
        y0 += b0;
        y1 += b1;
        y2 += b2;
        y3 += b3;
    }

    y0 = bf16w_hi(bf16_hi_rne(y0));
    y1 = bf16w_hi(bf16_hi_rne(y1));
    y2 = bf16w_hi(bf16_hi_rne(y2));
    y3 = bf16w_hi(bf16_hi_rne(y3));

    const float amax = r4d_wave_max(fmaxf(fmaxf(fabsf(y0), fabsf(y1)),
                                          fmaxf(fabsf(y2), fabsf(y3))));
    const float sc  = dsa_ceil_pow2_bits(__fdiv_rn(amax, 448.0f));
    const float inv = dsa_pow2_rcp(sc);

    int pk = __builtin_amdgcn_cvt_pk_fp8_f32(dsa_clamp448(y0 * inv), dsa_clamp448(y1 * inv), 0, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(dsa_clamp448(y2 * inv), dsa_clamp448(y3 * inv), pk, true);

    const long page = (long)(bs == 16 ? (slot >> 4) : (slot / bs));
    const long off  = (long)(bs == 16 ? (slot & 15) : (slot % bs));
    uint8_t* dst    = cache + page * cp + off * ct;
    *(uint32_t*)(dst + lane * 4) = (uint32_t)pk;
    if (lane == 0) *(float*)(dst + 128) = sc;
}

template <bool ALIGNED, class CH>
__global__ __launch_bounds__(128) void dsa_index_store_fused_kernel(
    const uint16_t* __restrict__ k, const int32_t* __restrict__ sm, uint8_t* __restrict__ cache,
    const float* __restrict__ norm_w, const float* __restrict__ norm_b,
    const uint16_t* __restrict__ gate_in, float* __restrict__ gate_out,
    int M, int bs, int gate_cols, float eps, long pages, long kp, long smp, long cp, long ct,
    long gip, long gop) {
    const int lane = (int)threadIdx.x & 31;
    float w0, w1, w2, w3, b0, b1, b2, b3;
    /* Static norm weights are never written during a pass; pre-load them ahead of r4d_chain_wait_vec
     * so their fetch overlaps the predecessor GEMM's tail. */
    dsa_load_norm_wb<ALIGNED>(norm_w, norm_b, lane, w0, w1, w2, w3, b0, b1, b2, b3);
    if (CH::on) {
        sched_barrier();
        r4d_chain_wait_vec();
    }
    dsa_index_store_fused_body<ALIGNED>(k, sm, cache, gate_in, gate_out, M, bs, gate_cols, eps,
                                        pages, kp, smp, cp, ct, gip, gop, norm_b != nullptr,
                                        w0, w1, w2, w3, b0, b1, b2, b3);
    if (CH::on) r4d_chain_done();
}

/* ====================================================================== dsa_token_score */

struct TokenScoreMeta {
    long qr, qh, qsr, qsc, gr, gc, kp, kt, btr, btc, cur, pos_s, op;
    int  rows, cols, seqs, pages, bs, window, row0;
    float norm;
    int  h;       /* live heads; HEADS - h padding heads score zero */
    int  kiter;   /* key tiles a block */
};
static_assert(sizeof(TokenScoreMeta) == 13 * 8 + 10 * 4, "TokenScoreMeta carries no padding");

template <class CH = R4dUnchained>
__global__ __launch_bounds__(64) void dsa_rebase_cu_kernel(const int32_t* __restrict__ cu,
                                                            int32_t* __restrict__ out,
                                                            long cs, long os, int n, int row0) {
    if (CH::on) r4d_chain_wait();
    for (int i = (int)threadIdx.x; i < n; i += (int)blockDim.x)
        out[(long)i * os] = cu[(long)i * cs] - row0;
    if (CH::on) r4d_chain_done();
}

/* A block takes `kiter` consecutive tiles of 16 * TILES keys of one row (1 at decode, so a short
 * row still spreads over the device); the row's queries are staged once. Each key's score is
 * computed exactly as with one tile a block. */
template <int HEADS, int TILES>
__global__ __launch_bounds__(HEADS * 2) void dsa_token_score_kernel(
    const uint8_t* __restrict__ q, const float* __restrict__ qs,
    const float* __restrict__ gate, const uint8_t* __restrict__ cache,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, float* __restrict__ out, TokenScoreMeta m) {
    constexpr int kWaves     = HEADS / 16;
    constexpr int kThreads   = kWaves * 32;
    constexpr int kScoreKeys = 16 * TILES;

    __shared__ __align__(16) uint8_t qa[HEADS * 136];
    __shared__ __align__(16) uint8_t kb[kScoreKeys * 136];
    __shared__ int   sh_seq, sh_rem, pages[kScoreKeys];
    __shared__ float scales[kScoreKeys], coeffs[HEADS], partial[kWaves][kScoreKeys];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int r    = (int)blockIdx.y;
    const int tb   = (int)blockIdx.x * m.kiter * kScoreKeys;
    if (r >= m.rows || tb >= m.cols) return;

    if (tid == 0) {
        int s = -1;
        const int sr = m.row0 + r;
        for (int i = 0; i < m.seqs; ++i) {
            if (sr >= cu[(long)i * m.cur] && sr < cu[(long)(i + 1) * m.cur]) {
                s = i;
                break;
            }
        }
        sh_seq = s;
        const int p = (s >= 0) ? pos[(long)sr * m.pos_s] : -1;
        sh_rem = (s >= 0 && p >= 0) ? max(0, p - m.window + 1) : 0;
    }
    __syncthreads();

    const int seq = sh_seq;
    const int rem = sh_rem;
    const int tend = min(m.cols, tb + m.kiter * kScoreKeys);
    if (tb >= rem) {
        for (int i = tb + tid; i < tend; i += kThreads) out[(long)r * m.op + i] = -INFINITY;
        return;
    }

    /* A padding head (h >= m.h) has a zero query and a zero coefficient: relu(0) * 0 adds an
     * exact zero to every key's sum. */
    if (tid < HEADS)
        coeffs[tid] = tid < m.h ? qs[(long)r * m.qsr + (long)tid * m.qsc] *
                                      gate[(long)r * m.gr + (long)tid * m.gc]
                                : 0.0f;

    for (int j = tid; j < HEADS * 32; j += kThreads) {
        const int h = j >> 5;
        const int d = (j & 31) * 4;
        *(uint32_t*)(qa + h * 136 + d) =
            h < m.h ? bytes4(q + (long)r * m.qr + (long)h * m.qh + d) : 0u;
    }

    for (int t0 = tb; t0 < tend; t0 += kScoreKeys) {
        if (t0 >= rem) {
            for (int i = t0 + tid; i < tend; i += kThreads) out[(long)r * m.op + i] = -INFINITY;
            break;
        }
        if (t0 != tb) __syncthreads();               /* the previous tile is consumed */
        for (int i = tid; i < kScoreKeys; i += kThreads) {
            const int tok = t0 + i;
            int p = (seq >= 0 && tok < rem && tok < m.cols)
                ? bt[(long)seq * m.btr + (long)(tok / m.bs) * m.btc]
                : -1;
            if (p < 0 || p >= m.pages) p = -1;
            pages[i]  = p;
            scales[i] = (p >= 0)
                ? *(const float*)(cache + (long)p * m.kp + (long)(tok % m.bs) * m.kt + 128)
                : 0.0f;
        }
        __syncthreads();

        for (int j = tid; j < kScoreKeys * 32; j += kThreads) {
            const int b = j >> 5;
            const int d = (j & 31) * 4;
            const int p = pages[b];
            const int tok = t0 + b;
            *(uint32_t*)(kb + b * 136 + d) = (p >= 0)
                ? bytes4(cache + (long)p * m.kp + (long)(tok % m.bs) * m.kt + d)
                : 0u;
        }
        __syncthreads();

        r4d_fp8::f8v acc[TILES];
#pragma unroll
        for (int tile = 0; tile < TILES; ++tile) acc[tile] = r4d_fp8::acc_zero();

#pragma unroll
        for (int d = 0; d < 128; d += 16) {
            const auto a = r4d_fp8::frag<128>(qa, wave * 16, d, lane);
#pragma unroll
            for (int tile = 0; tile < TILES; ++tile)
                acc[tile] = r4d_fp8::mma(a, r4d_fp8::frag<128>(kb, tile * 16, d, lane), acc[tile]);
        }

#pragma unroll
        for (int tile = 0; tile < TILES; ++tile) {
            float val = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                val += fmaxf(acc[tile][j], 0.0f) * coeffs[wave * 16 + (lane >> 4) * 8 + j];
            val += __shfl_xor(val, 16, 32);
            if (lane < 16) partial[wave][tile * 16 + lane] = val;
        }
        __syncthreads();

        for (int i = tid; i < kScoreKeys; i += kThreads) {
            if (t0 + i < m.cols) {
                float total = 0.0f;
#pragma unroll
                for (int w = 0; w < kWaves; ++w) total += partial[w][i];
                out[(long)r * m.op + t0 + i] =
                    (pages[i] >= 0) ? total * scales[i] * m.norm : -INFINITY;
            }
        }
    }
}

/* ====================================================================== dsa_token_score, 4 heads */

/* Four-head indexer scoring: a 16-row WMMA tile holds 4 query rows x 4 heads (tile row 4r + h).
 * A block takes RG tiles (4 * RG rows) and stages each 64-key tile once when all live rows in the
 * block share a sequence; a block straddling a sequence boundary iterates over each distinct
 * sequence present. Each lane sums its four heads in the padded kernel's order (h = 0..3), so the
 * scores are bit-identical to dsa_token_score_kernel. */
constexpr int kP4Threads = 128;  /* four waves; a wave scores 16 of a tile's 64 keys */
constexpr int kP4Keys    = 64;
constexpr int kP4Iter    = 16;   /* most key tiles a block walks, so its queries are staged once */

/* Packed argument record at kernarg offset 0 for dsa_token_score4_kernel. Reloading per phase
 * through score4_karg() keeps prologue-only pointers (q, qs, gate, pos, cu) out of the key-tile
 * loop's SGPR live set, avoiding SGPR spills on the register-resident RG == 8 path. */
struct TokenScore4Args {
    const uint8_t* q;
    const float*   qs;
    const float*   gate;
    const uint8_t* cache;
    const int32_t* bt;
    const int32_t* pos;
    const int32_t* cu;
    float*         out;
    long  qr, qh, qsr, qsc, gr, gc, kp, kt, btr, btc, cur, pos_s, op;
    int   rows, cols, seqs, pages, bs, window, row0, kiter;
    float norm;
};
static_assert(sizeof(TokenScore4Args) <= RAD_CHAIN_KARG_OFF,
              "TokenScore4Args overlaps chain record");

typedef const __attribute__((address_space(4))) TokenScore4Args TokenScore4ArgsKarg;
using Score4Karg = TokenScore4ArgsKarg*;
__device__ __forceinline__ Score4Karg score4_karg() {
    Score4Karg p = (Score4Karg)__builtin_amdgcn_kernarg_segment_ptr();
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+s"(p));
#endif
    return p;
}

__device__ __forceinline__ int dsa_wave_min_i32(int v) {
    v = min(v, (int)r4d_xor_lane_u32<16>((uint32_t)v));
    v = min(v, (int)r4d_xor_lane_u32<8>((uint32_t)v));
    v = min(v, (int)r4d_xor_lane_u32<4>((uint32_t)v));
    v = min(v, (int)r4d_xor_lane_u32<2>((uint32_t)v));
    v = min(v, (int)r4d_xor_lane_u32<1>((uint32_t)v));
    return v;
}

__device__ __forceinline__ int dsa_wave_max_i32(int v) {
    v = max(v, (int)r4d_xor_lane_u32<16>((uint32_t)v));
    v = max(v, (int)r4d_xor_lane_u32<8>((uint32_t)v));
    v = max(v, (int)r4d_xor_lane_u32<4>((uint32_t)v));
    v = max(v, (int)r4d_xor_lane_u32<2>((uint32_t)v));
    v = max(v, (int)r4d_xor_lane_u32<1>((uint32_t)v));
    return v;
}

template <int RG>
__device__ __forceinline__ void dsa_token_score4_body() {
    constexpr int kRpt   = 4;
    constexpr int kNr    = RG * kRpt;
    constexpr int kSlots = RG * 16;  /* WMMA rows of the block: tile * 16 + 4 * row + head */

    __shared__ __align__(16) uint8_t kb[kP4Keys * 128];
    __shared__ int   sh_seq[kNr], sh_rem[kNr];
    __shared__ int   sh_seq_min, sh_seq_max, rem_k;
    __shared__ int   sh_pages[kP4Keys];
    __shared__ float scales[kP4Keys];
    __shared__ __align__(16) float coeffs[kSlots];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lr0  = (int)blockIdx.y * kNr;                 /* its first row, local */
    int tb, tend;
    {
        const Score4Karg K0 = score4_karg();
        const int rows = K0->rows, cols = K0->cols;
        tb = (int)blockIdx.x * K0->kiter * kP4Keys;
        if (lr0 >= rows || tb >= cols) return;
        tend = min(cols, tb + K0->kiter * kP4Keys);

        if (tid < kNr) {
            const int lr = lr0 + tid, sr = K0->row0 + lr;
            int s = -1;
            if (lr < rows) {
                const int32_t* const cu = K0->cu;
                const long cur = K0->cur;
                const int seqs = K0->seqs;
                for (int i = 0; i < seqs; ++i)
                    if (sr >= dsa_ldg_i32(cu + (long)i * cur) &&
                        sr < dsa_ldg_i32(cu + (long)(i + 1) * cur)) {
                        s = i;
                        break;
                    }
            }
            const int p = (s >= 0) ? dsa_ldg_i32(K0->pos + (long)sr * K0->pos_s) : -1;
            sh_seq[tid] = (s >= 0 && p >= 0) ? s : -1;
            sh_rem[tid] = (s >= 0 && p >= 0) ? max(0, p - K0->window + 1) : 0;
        }
    }
    lds_barrier();
    if (tid == 0) {
        int smin = INT_MAX, smax = -1, rm = 0;
        for (int k = 0; k < kNr; ++k) {
            const int s = sh_seq[k];
            if (s >= 0) {
                smin = min(smin, s);
                smax = max(smax, s);
                rm   = max(rm, sh_rem[k]);
            }
        }
        sh_seq_min = smax >= 0 ? smin : -1;
        sh_seq_max = smax;
        rem_k      = rm;
    }
    lds_barrier();

    auto fill_neginf_row = [&](int r_row, int i0, int i1) __attribute__((always_inline)) {
        const Score4Karg Kf = score4_karg();
        float* dst = Kf->out + (long)r_row * Kf->op;
        if (((uintptr_t)(dst + i0) & 15u) == 0u) {
            const int n4 = (i1 - i0) >> 2;
            dsa_f4* dst4 = reinterpret_cast<dsa_f4*>(dst + i0);
            const dsa_f4 neg = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
            for (int i = tid; i < n4; i += kP4Threads) dsa_stg_f4(dst4 + i, neg);
            const int tail = i0 + (n4 << 2) + tid;
            if (tail < i1) dsa_stg_f32(dst + tail, -INFINITY);
        } else {
            for (int i = i0 + tid; i < i1; i += kP4Threads) dsa_stg_f32(dst + i, -INFINITY);
        }
    };

    const int seq_min = __builtin_amdgcn_readfirstlane(sh_seq_min);
    const int seq_max = __builtin_amdgcn_readfirstlane(sh_seq_max);
    const int rem     = __builtin_amdgcn_readfirstlane(rem_k);
    if (seq_max < 0 || rem <= 0 || tb >= rem) {
        const int rows = score4_karg()->rows;
        for (int k = 0; k < kNr; ++k)
            if (lr0 + k < rows) fill_neginf_row(lr0 + k, tb, tend);
        return;
    }

    /* Keep Q fragments register-resident across the key loop (0 qa LDS). */
    r4d_fp8::i2v af[RG][8];
    {
        const Score4Karg Kq = score4_karg();
        const int rows = Kq->rows;
        for (int s = tid; s < kSlots; s += kP4Threads) {
            const int tile = s >> 4, rr = (s & 15) >> 2, h = s & 3;
            const int k    = tile * kRpt + rr;
            const bool ok  = lr0 + k < rows && sh_seq[k] >= 0;
            coeffs[s] = ok ? dsa_ldg_f32(Kq->qs + (long)(lr0 + k) * Kq->qsr + (long)h * Kq->qsc) *
                                 dsa_ldg_f32(Kq->gate + (long)(lr0 + k) * Kq->gr + (long)h * Kq->gc)
                           : 0.0f;
        }
        const uint8_t* const q_p = Kq->q;
        const long qr = Kq->qr, qh = Kq->qh;
        const bool q_al8 = ((((uintptr_t)q_p | (uintptr_t)qr | (uintptr_t)qh) & 7u) == 0u);
        if (q_al8) {
#pragma unroll
            for (int tile = 0; tile < RG; ++tile) {
                const int arow = tile * 16 + (lane & 15);
                const int k = arow >> 2, h = arow & 3;
                const bool ok = lr0 + k < rows && sh_seq[k] >= 0;
                const uint8_t* src = q_p + (long)(lr0 + k) * qr + (long)h * qh + (lane >> 4) * 8;
                if (ok) {
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks)
                        af[tile][ks] =
                            *(const __attribute__((address_space(1))) r4d_fp8::i2v*)(src + ks * 16);
                } else {
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) { af[tile][ks][0] = 0; af[tile][ks][1] = 0; }
                }
            }
        } else {
#pragma unroll
            for (int tile = 0; tile < RG; ++tile) {
                const int arow = tile * 16 + (lane & 15);
                const int k = arow >> 2, h = arow & 3;
                const bool ok = lr0 + k < rows && sh_seq[k] >= 0;
                const uint8_t* src = q_p + (long)(lr0 + k) * qr + (long)h * qh + (lane >> 4) * 8;
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    af[tile][ks][0] = ok ? (int)bytes4(src + ks * 16) : 0;
                    af[tile][ks][1] = ok ? (int)bytes4(src + ks * 16 + 4) : 0;
                }
            }
        }
    }
    lds_barrier();

    const bool single_seq = (seq_min == seq_max);
    if (!single_seq) {
        const int rows = score4_karg()->rows;
        for (int k = 0; k < kNr; ++k)
            if (lr0 + k < rows && sh_seq[k] < 0) fill_neginf_row(lr0 + k, tb, tend);
    }

    const int  g       = lane >> 4;
    const int  col     = lane & 15;
    const int  sw_c    = dsa_kb_swiz(col & 7);
    const int  off_16  = tid >> 3;
    const int  d_idx   = tid & 7;
    const int  d_16    = d_idx * 16;
    const bool load_sc = (d_idx == 7);
    const int  sw_r    = dsa_kb_swiz(off_16 & 7);
    const uint32_t kb_we = (uint32_t)(off_16 * 128 + (((d_idx >> 1) ^ sw_r) * 16) + (d_idx & 1) * 8);
    const uint32_t kb_wo = (uint32_t)(off_16 * 128 + (((4 + (d_idx >> 1)) ^ sw_r) * 16) + (d_idx & 1) * 8);
    bool bs16_fast;
    uint32_t k_off16;
    {
        const Score4Karg Kb = score4_karg();
        const long kt = Kb->kt;
        bs16_fast = (Kb->bs == 16) && (kt <= 0x0FFFFFF0L);
        k_off16   = bs16_fast ? ((uint32_t)off_16 * (uint32_t)kt + (uint32_t)d_16) : 0u;
    }

    auto store_wave_epilogue = [&](int t0, int seq, const r4d_fp8::f8v (&acc)[RG],
                                   float sc, int p_ok) __attribute__((always_inline)) {
        const Score4Karg Ke = score4_karg();
        float* const out_p  = Ke->out;
        const long   op     = Ke->op;
        const int    rows   = Ke->rows, cols = Ke->cols;
        const float  norm   = Ke->norm;
        const int    tok    = t0 + wave * 16 + col;
#pragma unroll
        for (int tile = 0; tile < RG; ++tile)
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int rr = 2 * g + s, k = tile * kRpt + rr;
                const bool row_ok = (lr0 + k < rows) && (tok < cols) &&
                                    (single_seq || sh_seq[k] == seq);
                const float4 c4 = *(const float4*)(coeffs + tile * 16 + g * 8 + s * 4);
                float val = dsa_relu(acc[tile][s * 4 + 0]) * c4.x;
                val += dsa_relu(acc[tile][s * 4 + 1]) * c4.y;
                val += dsa_relu(acc[tile][s * 4 + 2]) * c4.z;
                val += dsa_relu(acc[tile][s * 4 + 3]) * c4.w;
                if (row_ok) {
                    dsa_stg_f32(out_p + (long)(lr0 + k) * op + tok,
                                (p_ok >= 0 && tok < sh_rem[k]) ? (val * sc) * norm : -INFINITY);
                }
            }
    };

    bool need_barrier = false;
    const int n_seq_iters = single_seq ? 1 : kNr;
    for (int k0 = 0; k0 < n_seq_iters; ++k0) {
        const int seq = single_seq ? seq_min : __builtin_amdgcn_readfirstlane(sh_seq[k0]);
        if (seq < 0) continue;
        int s_rem = rem;
        if (!single_seq) {
            bool seen = false;
            for (int j = 0; j < k0; ++j)
                if (__builtin_amdgcn_readfirstlane(sh_seq[j]) == seq) { seen = true; break; }
            if (seen) continue;
            s_rem = 0;
            for (int j = k0; j < kNr; ++j)
                if (__builtin_amdgcn_readfirstlane(sh_seq[j]) == seq)
                    s_rem = max(s_rem, __builtin_amdgcn_readfirstlane(sh_rem[j]));
        }
        if (tb >= tend) continue;
        if (tb >= s_rem) {
            const int rows = score4_karg()->rows;
            for (int k = 0; k < kNr; ++k)
                if (lr0 + k < rows && (single_seq || sh_seq[k] == seq))
                    fill_neginf_row(lr0 + k, tb, tend);
            continue;
        }
        if (bs16_fast) {
            const Score4Karg Kl = score4_karg();
            const uint8_t* const cache_p = Kl->cache;
            const int32_t* const bt_row  = Kl->bt + (long)seq * Kl->btr;
            const long kp = Kl->kp, btc = Kl->btc;
            const int  pages_n = Kl->pages, cols_n = Kl->cols;
            const bool bt_vec4 = (btc == 1 && (((uintptr_t)bt_row & 15u) == 0u));

            auto load_tile_regs = [&](int t_tile, int (&pg_out)[4], r4d_u32x4 (&v_out)[4],
                                      float (&sc_out)[4]) __attribute__((always_inline)) {
                const int  base_blk  = t_tile >> 4;
                const bool full_tile = (t_tile + kP4Keys <= s_rem) && (t_tile + kP4Keys <= cols_n);
                if (full_tile) {
                    if (bt_vec4) {
                        const dsa_i4 pv = *(const dsa_i4*)(bt_row + base_blk);
                        pg_out[0] = pv[0]; pg_out[1] = pv[1]; pg_out[2] = pv[2]; pg_out[3] = pv[3];
                    } else {
#pragma unroll
                        for (int u = 0; u < 4; ++u)
                            pg_out[u] = bt_row[(long)(base_blk + u) * btc];
                    }
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        if (pg_out[u] < 0 || pg_out[u] >= pages_n) pg_out[u] = -1;
                    if ((pg_out[0] | pg_out[1] | pg_out[2] | pg_out[3]) >= 0) {
                        const uint8_t* const pb0 = cache_p + (long)pg_out[0] * kp;
                        const uint8_t* const pb1 = cache_p + (long)pg_out[1] * kp;
                        const uint8_t* const pb2 = cache_p + (long)pg_out[2] * kp;
                        const uint8_t* const pb3 = cache_p + (long)pg_out[3] * kp;
                        v_out[0] = dsa_ldg16(pb0 + k_off16);
                        v_out[1] = dsa_ldg16(pb1 + k_off16);
                        v_out[2] = dsa_ldg16(pb2 + k_off16);
                        v_out[3] = dsa_ldg16(pb3 + k_off16);
                        if (load_sc) {
                            sc_out[0] = dsa_ldg_f32(pb0 + k_off16 + 16u);
                            sc_out[1] = dsa_ldg_f32(pb1 + k_off16 + 16u);
                            sc_out[2] = dsa_ldg_f32(pb2 + k_off16 + 16u);
                            sc_out[3] = dsa_ldg_f32(pb3 + k_off16 + 16u);
                        }
                    } else {
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const int p = pg_out[u];
                            if (p >= 0) {
                                const uint8_t* const pbase = cache_p + (long)p * kp;
                                v_out[u] = dsa_ldg16(pbase + k_off16);
                                if (load_sc) sc_out[u] = dsa_ldg_f32(pbase + k_off16 + 16u);
                            } else {
                                v_out[u] = r4d_u32x4{ 0u, 0u, 0u, 0u };
                                if (load_sc) sc_out[u] = 0.0f;
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const int tok_q = t_tile + u * 16;
                        int p = (tok_q < s_rem && tok_q < cols_n)
                            ? bt_row[(long)(base_blk + u) * btc]
                            : -1;
                        if (p < 0 || p >= pages_n) p = -1;
                        pg_out[u] = p;
                    }
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const int  tok = t_tile + u * 16 + off_16;
                        const int  p   = pg_out[u];
                        const bool ok  = (p >= 0) && (tok < s_rem) && (tok < cols_n);
                        if (ok) {
                            const uint8_t* const pbase = cache_p + (long)p * kp;
                            v_out[u] = dsa_ldg16(pbase + k_off16);
                            if (load_sc) sc_out[u] = dsa_ldg_f32(pbase + k_off16 + 16u);
                        } else {
                            v_out[u] = r4d_u32x4{ 0u, 0u, 0u, 0u };
                            if (load_sc) sc_out[u] = 0.0f;
                        }
                    }
                }
            };
            auto store_tile_lds = [&](const r4d_u32x4 (&v_in)[4],
                                      const float (&sc_in)[4]) __attribute__((always_inline)) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const uint32_t base_u = (uint32_t)(u * (16 * 128));
                    *(uint2*)(kb + base_u + kb_we) = make_uint2(v_in[u][0], v_in[u][1]);
                    *(uint2*)(kb + base_u + kb_wo) = make_uint2(v_in[u][2], v_in[u][3]);
                }
                if (load_sc) {
#pragma unroll
                    for (int u = 0; u < 4; ++u) scales[u * 16 + off_16] = sc_in[u];
                }
            };

            if (need_barrier) lds_barrier();
            need_barrier = true;
            int       pg_cur[4];
            r4d_u32x4 v_init[4];
            float     sc_init[4];
            load_tile_regs(tb, pg_cur, v_init, sc_init);
            store_tile_lds(v_init, sc_init);
            lds_barrier();

            for (int t0 = tb; t0 < tend; t0 += kP4Keys) {
                const int  t_nxt   = t0 + kP4Keys;
                const bool has_nxt = (t_nxt < tend) && (t_nxt < s_rem);
                int       pg_nxt[4];
                r4d_u32x4 v_nxt[4];
                float     sc_nxt[4];
                if (has_nxt) load_tile_regs(t_nxt, pg_nxt, v_nxt, sc_nxt);
                sched_barrier();

                r4d_fp8::f8v acc[RG];
#pragma unroll
                for (int tile = 0; tile < RG; ++tile) acc[tile] = r4d_fp8::acc_zero();
                const uint8_t* const kb_w = kb + (wave * 16 + col) * 128;
#pragma unroll
                for (int k2 = 0; k2 < 4; ++k2) {
                    const r4d_u32x4 b128 = *(const r4d_u32x4*)(kb_w + (((g * 4 + k2) ^ sw_c) * 16));
                    const r4d_fp8::i2v b_lo{ (int)b128[0], (int)b128[1] };
                    const r4d_fp8::i2v b_hi{ (int)b128[2], (int)b128[3] };
#pragma unroll
                    for (int tile = 0; tile < RG; ++tile)
                        acc[tile] = r4d_fp8::mma(af[tile][2 * k2 + 0], b_lo, acc[tile]);
#pragma unroll
                    for (int tile = 0; tile < RG; ++tile)
                        acc[tile] = r4d_fp8::mma(af[tile][2 * k2 + 1], b_hi, acc[tile]);
                }
                const float sc = scales[wave * 16 + col];
                lds_barrier();

                store_wave_epilogue(t0, seq, acc, sc, pg_cur[wave]);

                if (has_nxt) {
                    store_tile_lds(v_nxt, sc_nxt);
#pragma unroll
                    for (int u = 0; u < 4; ++u) pg_cur[u] = pg_nxt[u];
                    lds_barrier();
                } else {
                    if (t_nxt < tend) {
                        const int rows = score4_karg()->rows;
                        for (int k = 0; k < kNr; ++k)
                            if (lr0 + k < rows && (single_seq || sh_seq[k] == seq))
                                fill_neginf_row(lr0 + k, t_nxt, tend);
                    }
                    break;
                }
            }
            continue;
        }

        for (int t0 = tb; t0 < tend; t0 += kP4Keys) {
            if (t0 >= s_rem) {
                const int rows = score4_karg()->rows;
                for (int k = 0; k < kNr; ++k)
                    if (lr0 + k < rows && (single_seq || sh_seq[k] == seq))
                        fill_neginf_row(lr0 + k, t0, tend);
                break;
            }
            if (need_barrier) lds_barrier();
            need_barrier = true;
            {
                const Score4Karg Kl = score4_karg();
                const uint8_t* const cache_p = Kl->cache;
                const int32_t* const bt_row  = Kl->bt + (long)seq * Kl->btr;
                const long kp = Kl->kp, kt = Kl->kt, btc = Kl->btc;
                const int bs = Kl->bs, pages_n = Kl->pages, cols_n = Kl->cols;
                if (tid < kP4Keys) {
                    const int tok = t0 + tid;
                    int p = -1;
                    if (tok < s_rem && tok < cols_n) {
                        p = dsa_ldg_i32(bt_row + (long)(tok / bs) * btc);
                        if (p < 0 || p >= pages_n) p = -1;
                    }
                    sh_pages[tid] = p;
                    const int off = tok % bs;
                    scales[tid] = (p >= 0)
                        ? dsa_ldg_f32(cache_p + (long)p * kp + (long)off * kt + 128)
                        : 0.0f;
                }
                lds_barrier();
                for (int j = tid; j < kP4Keys * 8; j += kP4Threads) {
                    const int b = j >> 3, d_i = j & 7, d = d_i * 16;
                    const int p = sh_pages[b];
                    const int tok = t0 + b;
                    const int off = tok % bs;
                    const r4d_u32x4 v = (p >= 0)
                        ? dsa_ldg16(cache_p + (long)p * kp + (long)off * kt + d)
                        : r4d_u32x4{ 0u, 0u, 0u, 0u };
                    const int sw_b = dsa_kb_swiz(b & 7);
                    const int ce   = ((d_i >> 1) ^ sw_b) * 16 + (d_i & 1) * 8;
                    const int co   = ((4 + (d_i >> 1)) ^ sw_b) * 16 + (d_i & 1) * 8;
                    *(uint2*)(kb + b * 128 + ce) = make_uint2(v[0], v[1]);
                    *(uint2*)(kb + b * 128 + co) = make_uint2(v[2], v[3]);
                }
            }
            lds_barrier();

            r4d_fp8::f8v acc[RG];
#pragma unroll
            for (int tile = 0; tile < RG; ++tile) acc[tile] = r4d_fp8::acc_zero();
            const uint8_t* const kb_w = kb + (wave * 16 + col) * 128;
#pragma unroll
            for (int k2 = 0; k2 < 4; ++k2) {
                const r4d_u32x4 b128 = *(const r4d_u32x4*)(kb_w + (((g * 4 + k2) ^ sw_c) * 16));
                const r4d_fp8::i2v b_lo{ (int)b128[0], (int)b128[1] };
                const r4d_fp8::i2v b_hi{ (int)b128[2], (int)b128[3] };
#pragma unroll
                for (int tile = 0; tile < RG; ++tile)
                    acc[tile] = r4d_fp8::mma(af[tile][2 * k2 + 0], b_lo, acc[tile]);
#pragma unroll
                for (int tile = 0; tile < RG; ++tile)
                    acc[tile] = r4d_fp8::mma(af[tile][2 * k2 + 1], b_hi, acc[tile]);
            }
            const int i = wave * 16 + col;
            store_wave_epilogue(t0, seq, acc, scales[i], sh_pages[i]);
        }
    }
}


/* Register-resident 4-head tiled prefill body (RG == 8, 32 query rows = 128 query-head rows per
 * block): each of the 4 waves holds kRT=2 A-tiles permanently in VGPRs across the key loop, and
 * broadcasts coefficients from 16-byte aligned LDS in the epilogue. Each 136-byte row of kb[2]
 * packs the key's f32 scale into its 8-byte bank-pad tail (bytes 128..131), keeping total LDS
 * under 18.2 KiB (up to 7 WGs/WGP) while aliasing the bs != 16 page table in unused kb[1].
 * Per-phase score4_karg() reloads keep SGPR usage well below the spill limit; uniform metadata
 * promoted with readfirstlane enables 128-bit page-table loads and 32-bit SADDR key/scale loads
 * and float4 epilogue stores. */
__device__ __forceinline__ void dsa_token_score4_reg_body() {
    constexpr int kRpt   = 4;
    constexpr int kRG    = 8;
    constexpr int kRT    = 2;
    constexpr int kCT    = 4;
    constexpr int kNr    = kRG * kRpt;
    constexpr int kSlots = kRG * 16;

    __shared__ __align__(16) uint8_t kb[2][kP4Keys * 136];
    __shared__ int   sh_seq[kNr], sh_rem[kNr];
    __shared__ int   sh_seq_min, sh_seq_max, rem_k, sh_rem_min;
    __shared__ __align__(16) float coeffs[kSlots];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lr0  = (int)blockIdx.y * kNr;
    int tb, tend;
    {
        const Score4Karg K0 = score4_karg();
        const int rows = K0->rows, cols = K0->cols;
        tb = (int)blockIdx.x * K0->kiter * kP4Keys;
        if (lr0 >= rows || tb >= cols) return;
        tend = min(cols, tb + K0->kiter * kP4Keys);

        if (tid < kNr) {
            const int lr = lr0 + tid, sr = K0->row0 + lr;
            int s = -1;
            if (lr < rows) {
                const int32_t* const cu = K0->cu;
                const long cur = K0->cur;
                const int seqs = K0->seqs;
                for (int i = 0; i < seqs; ++i)
                    if (sr >= dsa_ldg_i32(cu + (long)i * cur) &&
                        sr < dsa_ldg_i32(cu + (long)(i + 1) * cur)) {
                        s = i;
                        break;
                    }
            }
            const int p      = (s >= 0) ? dsa_ldg_i32(K0->pos + (long)sr * K0->pos_s) : -1;
            const int my_seq = (s >= 0 && p >= 0) ? s : -1;
            const int my_rem = (s >= 0 && p >= 0) ? max(0, p - K0->window + 1) : 0;
            sh_seq[tid] = my_seq;
            sh_rem[tid] = my_rem;

            /* kNr == 32 is all of wave 0; reduce min/max across lanes to save one barrier. */
            const bool all_valid_32 = ((uint32_t)__ballot(my_seq >= 0) == 0xFFFFFFFFu);
            const int v_smin = dsa_wave_min_i32(my_seq >= 0 ? my_seq : INT_MAX);
            const int v_smax = dsa_wave_max_i32(my_seq);
            const int v_rmax = dsa_wave_max_i32(my_seq >= 0 ? my_rem : 0);
            const int v_rmin = dsa_wave_min_i32(my_seq >= 0 ? my_rem : INT_MAX);
            if (tid == 0) {
                sh_seq_min = v_smax >= 0 ? v_smin : -1;
                sh_seq_max = v_smax;
                rem_k      = v_rmax;
                sh_rem_min = (all_valid_32 && v_smin == v_smax) ? v_rmin : 0;
            }
        }
    }
    lds_barrier();

    auto fill_neginf_row = [&](int r_row, int i0, int i1) __attribute__((always_inline)) {
        const Score4Karg Kn = score4_karg();
        float* dst = Kn->out + (long)r_row * Kn->op;
        if (((uintptr_t)(dst + i0) & 15u) == 0u) {
            const int n4 = (i1 - i0) >> 2;
            dsa_f4* dst4 = reinterpret_cast<dsa_f4*>(dst + i0);
            const dsa_f4 neg = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
            for (int i = tid; i < n4; i += kP4Threads) dsa_stg_f4(dst4 + i, neg);
            const int tail = i0 + (n4 << 2) + tid;
            if (tail < i1) dsa_stg_f32(dst + tail, -INFINITY);
        } else {
            for (int i = i0 + tid; i < i1; i += kP4Threads) dsa_stg_f32(dst + i, -INFINITY);
        }
    };

    const int seq_min = __builtin_amdgcn_readfirstlane(sh_seq_min);
    const int seq_max = __builtin_amdgcn_readfirstlane(sh_seq_max);
    const int rem     = __builtin_amdgcn_readfirstlane(rem_k);
    const int rem_min = __builtin_amdgcn_readfirstlane(sh_rem_min);
    if (seq_max < 0 || rem <= 0 || tb >= rem) {
        const int rows = score4_karg()->rows;
        for (int k = 0; k < kNr; ++k)
            if (lr0 + k < rows) fill_neginf_row(lr0 + k, tb, tend);
        return;
    }

    r4d_fp8::i2v af[kRT][8];
    {
        const Score4Karg Kq = score4_karg();
        const int rows = Kq->rows;
        for (int s = tid; s < kSlots; s += kP4Threads) {
            const int k = s >> 2, h = s & 3;
            const bool ok = lr0 + k < rows && sh_seq[k] >= 0;
            coeffs[s] = ok ? dsa_ldg_f32(Kq->qs + (long)(lr0 + k) * Kq->qsr + (long)h * Kq->qsc) *
                                 dsa_ldg_f32(Kq->gate + (long)(lr0 + k) * Kq->gr + (long)h * Kq->gc)
                           : 0.0f;
        }
        const uint8_t* const q_p = Kq->q;
        const long qr = Kq->qr, qh = Kq->qh;
        const bool q_al8 = ((((uintptr_t)q_p | (uintptr_t)qr | (uintptr_t)qh) & 7u) == 0u);
        if (q_al8) {
#pragma unroll
            for (int rt = 0; rt < kRT; ++rt) {
                const int arow = (wave * kRT + rt) * 16 + (lane & 15);
                const int k = arow >> 2, h = arow & 3;
                const bool ok = lr0 + k < rows && sh_seq[k] >= 0;
                const uint8_t* src = q_p + (long)(lr0 + k) * qr + (long)h * qh + (lane >> 4) * 8;
                if (ok) {
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks)
                        af[rt][ks] =
                            *(const __attribute__((address_space(1))) r4d_fp8::i2v*)(src + ks * 16);
                } else {
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        af[rt][ks][0] = 0;
                        af[rt][ks][1] = 0;
                    }
                }
            }
        } else {
#pragma unroll
            for (int rt = 0; rt < kRT; ++rt) {
                const int arow = (wave * kRT + rt) * 16 + (lane & 15);
                const int k = arow >> 2, h = arow & 3;
                const bool ok = lr0 + k < rows && sh_seq[k] >= 0;
                const uint8_t* src = q_p + (long)(lr0 + k) * qr + (long)h * qh + (lane >> 4) * 8;
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    af[rt][ks][0] = ok ? (int)bytes4(src + ks * 16) : 0;
                    af[rt][ks][1] = ok ? (int)bytes4(src + ks * 16 + 4) : 0;
                }
            }
        }
    }
    lds_barrier();

    const int  g       = lane >> 4;
    const int  col     = lane & 15;
    const bool b1      = (lane & 1) != 0;
    const bool b2      = (lane & 2) != 0;
    const int  tok_off = (col & 3) * 16 + (col & 12);

    auto store_epilogue = [&](int t0, int seq, bool single_seq, bool all_pg_valid,
                              const r4d_fp8::f8v (&acc)[kRT][kCT],
                              const float (&sc_ct)[4],
                              const int (&pg_ok)[4]) __attribute__((always_inline)) {
        const Score4Karg Ke = score4_karg();
        float* const out_p  = Ke->out;
        const long   op     = Ke->op;
        const int    rows   = Ke->rows;
        const int    cols   = Ke->cols;
        const float  norm   = Ke->norm;
        const bool out_vec4 = (((uintptr_t)out_p & 15u) == 0u) && ((op & 3L) == 0L);
        const bool all_in   = all_pg_valid && out_vec4 && (op <= 0x1FFFFF00L) &&
                              (t0 + kP4Keys <= cols) && (t0 + kP4Keys <= rem_min);
        if (all_in) {
            const uint32_t lane_off = ((g ? (uint32_t)(op * 2L) : 0u) + (uint32_t)tok_off) * 4u;
            uint8_t* const base_s   = reinterpret_cast<uint8_t*>(
                out_p + (long)(lr0 + wave * 8) * op + t0);
            const long op_bytes = op * 4L;
#pragma unroll
            for (int rt = 0; rt < kRT; ++rt) {
                const int tile = wave * kRT + rt;
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const float4 c4 = *(const float4*)(coeffs + tile * 16 + g * 8 + s * 4);
                    float sv[4];
#pragma unroll
                    for (int ct = 0; ct < 4; ++ct) {
                        float val = dsa_relu(acc[rt][ct][s * 4 + 0]) * c4.x;
                        val += dsa_relu(acc[rt][ct][s * 4 + 1]) * c4.y;
                        val += dsa_relu(acc[rt][ct][s * 4 + 2]) * c4.z;
                        val += dsa_relu(acc[rt][ct][s * 4 + 3]) * c4.w;
                        sv[ct] = (val * sc_ct[ct]) * norm;
                    }
                    const float q0 = r4d_xor_lane<1>(r4d_pick(b1, sv[0], sv[1]));
                    const float q2 = r4d_xor_lane<1>(r4d_pick(b1, sv[2], sv[3]));
                    const float u0 = r4d_pick(b1, q0, sv[0]);
                    const float u1 = r4d_pick(b1, sv[1], q0);
                    const float u2 = r4d_pick(b1, q2, sv[2]);
                    const float u3 = r4d_pick(b1, sv[3], q2);
                    const float s0 = r4d_xor_lane<2>(r4d_pick(b2, u0, u2));
                    const float s1 = r4d_xor_lane<2>(r4d_pick(b2, u1, u3));
                    const float w0 = r4d_pick(b2, s0, u0);
                    const float w1 = r4d_pick(b2, s1, u1);
                    const float w2 = r4d_pick(b2, u2, s0);
                    const float w3 = r4d_pick(b2, u3, s1);
                    uint8_t* const row_s = base_s + (long)(rt * 4 + s) * op_bytes;
                    dsa_stg_f4(row_s + lane_off, dsa_f4{ w0, w1, w2, w3 });
                }
            }
            return;
        }
        const bool full_vec = out_vec4 && (t0 + kP4Keys <= cols);
        const int  tok0     = t0 + tok_off;
#pragma unroll
        for (int rt = 0; rt < kRT; ++rt) {
            const int tile = wave * kRT + rt;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int  rr      = 2 * g + s;
                const int  k       = tile * kRpt + rr;
                const bool row_ok  = (lr0 + k < rows) && (single_seq || sh_seq[k] == seq);
                const int  row_rem = (lr0 + k < rows) ? sh_rem[k] : 0;
                const float4 c4    = *(const float4*)(coeffs + tile * 16 + g * 8 + s * 4);
                float sv[4];
#pragma unroll
                for (int ct = 0; ct < 4; ++ct) {
                    const int tok = t0 + ct * 16 + col;
                    float val = dsa_relu(acc[rt][ct][s * 4 + 0]) * c4.x;
                    val += dsa_relu(acc[rt][ct][s * 4 + 1]) * c4.y;
                    val += dsa_relu(acc[rt][ct][s * 4 + 2]) * c4.z;
                    val += dsa_relu(acc[rt][ct][s * 4 + 3]) * c4.w;
                    sv[ct] = (pg_ok[ct] >= 0 && tok < row_rem) ? ((val * sc_ct[ct]) * norm)
                                                               : -INFINITY;
                }
                /* 4x4 in-register transpose across each 4-lane quad (all 32 lanes active):
                 * lane (4a + b) receives contiguous scores for tok = t0 + 16b + 4a + {0..3}. */
                const float q0 = r4d_xor_lane<1>(r4d_pick(b1, sv[0], sv[1]));
                const float q2 = r4d_xor_lane<1>(r4d_pick(b1, sv[2], sv[3]));
                const float u0 = r4d_pick(b1, q0, sv[0]);
                const float u1 = r4d_pick(b1, sv[1], q0);
                const float u2 = r4d_pick(b1, q2, sv[2]);
                const float u3 = r4d_pick(b1, sv[3], q2);
                const float s0 = r4d_xor_lane<2>(r4d_pick(b2, u0, u2));
                const float s1 = r4d_xor_lane<2>(r4d_pick(b2, u1, u3));
                const float w0 = r4d_pick(b2, s0, u0);
                const float w1 = r4d_pick(b2, s1, u1);
                const float w2 = r4d_pick(b2, u2, s0);
                const float w3 = r4d_pick(b2, u3, s1);
                if (row_ok) {
                    float* dst = out_p + (long)(lr0 + k) * op + tok0;
                    if (full_vec) {
                        dsa_stg_f4(dst, dsa_f4{ w0, w1, w2, w3 });
                    } else {
                        if (tok0     < cols) dsa_stg_f32(dst,     w0);
                        if (tok0 + 1 < cols) dsa_stg_f32(dst + 1, w1);
                        if (tok0 + 2 < cols) dsa_stg_f32(dst + 2, w2);
                        if (tok0 + 3 < cols) dsa_stg_f32(dst + 3, w3);
                    }
                }
            }
        }
    };

    const bool single_seq = (seq_min == seq_max);
    if (!single_seq) {
        const int rows = score4_karg()->rows;
        for (int k = 0; k < kNr; ++k)
            if (lr0 + k < rows && sh_seq[k] < 0) fill_neginf_row(lr0 + k, tb, tend);
    }

    const int  off_16  = tid >> 3;
    const int  d_16    = (tid & 7) * 16;
    const bool load_sc = (tid & 7) == 7;
    bool bs16_fast;
    uint32_t k_off16;
    {
        const Score4Karg Kb = score4_karg();
        const long kt = Kb->kt;
        bs16_fast = (Kb->bs == 16) && (kt <= 0x0FFFFFF0L);
        k_off16   = bs16_fast ? ((uint32_t)off_16 * (uint32_t)kt + (uint32_t)d_16) : 0u;
    }
    const uint32_t kb_w_off = (uint32_t)(off_16 * 136 + d_16);

    bool need_barrier = false;
    const int n_seq_iters = single_seq ? 1 : kNr;
    for (int k0 = 0; k0 < n_seq_iters; ++k0) {
        const int seq = single_seq ? seq_min : __builtin_amdgcn_readfirstlane(sh_seq[k0]);
        if (seq < 0) continue;
        int s_rem = rem;
        if (!single_seq) {
            bool seen = false;
            for (int j = 0; j < k0; ++j)
                if (__builtin_amdgcn_readfirstlane(sh_seq[j]) == seq) { seen = true; break; }
            if (seen) continue;
            s_rem = 0;
            for (int j = k0; j < kNr; ++j)
                if (__builtin_amdgcn_readfirstlane(sh_seq[j]) == seq)
                    s_rem = max(s_rem, __builtin_amdgcn_readfirstlane(sh_rem[j]));
        }
        if (tb >= tend) continue;
        if (tb >= s_rem) {
            const int rows = score4_karg()->rows;
            for (int k = 0; k < kNr; ++k)
                if (lr0 + k < rows && (single_seq || sh_seq[k] == seq))
                    fill_neginf_row(lr0 + k, tb, tend);
            continue;
        }
        if (bs16_fast) {
            const Score4Karg Kl = score4_karg();
            const uint8_t* const cache_p = Kl->cache;
            const int32_t* const bt_row  = Kl->bt + (long)seq * Kl->btr;
            const long kp = Kl->kp, btc = Kl->btc;
            const int  pages_n = Kl->pages, cols_n = Kl->cols;
            const bool bt_vec4 = (btc == 1 && (((uintptr_t)bt_row & 15u) == 0u));

            auto load_tile_regs = [&](int t_tile, int (&pg_out)[4], r4d_u32x4 (&v_out)[4],
                                      float (&sc_out)[4]) __attribute__((always_inline)) {
                const int  base_blk  = t_tile >> 4;
                const bool full_tile = (t_tile + kP4Keys <= s_rem) && (t_tile + kP4Keys <= cols_n);
                if (full_tile) {
                    if (bt_vec4) {
                        const dsa_i4 pv = *(const dsa_i4*)(bt_row + base_blk);
                        pg_out[0] = pv[0];
                        pg_out[1] = pv[1];
                        pg_out[2] = pv[2];
                        pg_out[3] = pv[3];
                    } else {
#pragma unroll
                        for (int u = 0; u < 4; ++u)
                            pg_out[u] = bt_row[(long)(base_blk + u) * btc];
                    }
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        if (pg_out[u] < 0 || pg_out[u] >= pages_n) pg_out[u] = -1;
                    /* Common fast path: all four pages valid -> issue all loads asynchronously
                     * with zero per-page branch/merge waits so HBM latency hides behind WMMA. */
                    if ((pg_out[0] | pg_out[1] | pg_out[2] | pg_out[3]) >= 0) {
                        const uint8_t* const pb0 = cache_p + (long)pg_out[0] * kp;
                        const uint8_t* const pb1 = cache_p + (long)pg_out[1] * kp;
                        const uint8_t* const pb2 = cache_p + (long)pg_out[2] * kp;
                        const uint8_t* const pb3 = cache_p + (long)pg_out[3] * kp;
                        v_out[0] = dsa_ldg16(pb0 + k_off16);
                        v_out[1] = dsa_ldg16(pb1 + k_off16);
                        v_out[2] = dsa_ldg16(pb2 + k_off16);
                        v_out[3] = dsa_ldg16(pb3 + k_off16);
                        if (load_sc) {
                            sc_out[0] = dsa_ldg_f32(pb0 + k_off16 + 16u);
                            sc_out[1] = dsa_ldg_f32(pb1 + k_off16 + 16u);
                            sc_out[2] = dsa_ldg_f32(pb2 + k_off16 + 16u);
                            sc_out[3] = dsa_ldg_f32(pb3 + k_off16 + 16u);
                        }
                    } else {
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const int p = pg_out[u];
                            if (p >= 0) {
                                const uint8_t* const pbase = cache_p + (long)p * kp;
                                v_out[u] = dsa_ldg16(pbase + k_off16);
                                if (load_sc) sc_out[u] = dsa_ldg_f32(pbase + k_off16 + 16u);
                            } else {
                                v_out[u] = r4d_u32x4{ 0u, 0u, 0u, 0u };
                                if (load_sc) sc_out[u] = 0.0f;
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const int tok_q = t_tile + u * 16;
                        int p = (tok_q < s_rem && tok_q < cols_n)
                            ? bt_row[(long)(base_blk + u) * btc]
                            : -1;
                        if (p < 0 || p >= pages_n) p = -1;
                        pg_out[u] = p;
                    }
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const int  tok = t_tile + u * 16 + off_16;
                        const int  p   = pg_out[u];
                        const bool ok  = (p >= 0) && (tok < s_rem) && (tok < cols_n);
                        if (ok) {
                            const uint8_t* const pbase = cache_p + (long)p * kp;
                            v_out[u] = dsa_ldg16(pbase + k_off16);
                            if (load_sc) sc_out[u] = dsa_ldg_f32(pbase + k_off16 + 16u);
                        } else {
                            v_out[u] = r4d_u32x4{ 0u, 0u, 0u, 0u };
                            if (load_sc) sc_out[u] = 0.0f;
                        }
                    }
                }
            };
            auto store_tile_lds = [&](int slot, const r4d_u32x4 (&v_in)[4],
                                      const float (&sc_in)[4]) __attribute__((always_inline)) {
                uint8_t* const dst_kb = kb[slot] + kb_w_off;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint8_t* const row = dst_kb + u * (16 * 136);
                    *(uint2*)(row)     = make_uint2(v_in[u][0], v_in[u][1]);
                    *(uint2*)(row + 8) = make_uint2(v_in[u][2], v_in[u][3]);
                }
                if (load_sc) {
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        *(float*)(dst_kb + u * (16 * 136) + 16) = sc_in[u];
                }
            };

            if (need_barrier) lds_barrier();
            need_barrier = true;
            int       pg_cur[4];
            r4d_u32x4 v_init[4];
            float     sc_init[4];
            load_tile_regs(tb, pg_cur, v_init, sc_init);
            store_tile_lds(0, v_init, sc_init);
            lds_barrier();

            for (int t0 = tb, step = 0; t0 < tend; t0 += kP4Keys, ++step) {
                const int  cur     = step & 1;
                const int  nxt     = cur ^ 1;
                const int  t_nxt   = t0 + kP4Keys;
                const bool has_nxt = (t_nxt < tend) && (t_nxt < s_rem);

                int       pg_nxt[4];
                r4d_u32x4 v_nxt[4];
                float     sc_nxt[4];
                if (has_nxt) load_tile_regs(t_nxt, pg_nxt, v_nxt, sc_nxt);
                sched_barrier();

                r4d_fp8::f8v acc[kRT][kCT];
#pragma unroll
                for (int rt = 0; rt < kRT; ++rt)
#pragma unroll
                    for (int ct = 0; ct < kCT; ++ct) acc[rt][ct] = r4d_fp8::acc_zero();
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
                    for (int ct = 0; ct < kCT; ++ct) {
                        const auto b = r4d_fp8::frag<128>(kb[cur], ct * 16, ks * 16, lane);
#pragma unroll
                        for (int rt = 0; rt < kRT; ++rt)
                            acc[rt][ct] = r4d_fp8::mma(af[rt][ks], b, acc[rt][ct]);
                    }
                }
                sched_barrier();

                float sc_ct[4];
                const uint8_t* const cur_kb = kb[cur];
#pragma unroll
                for (int ct = 0; ct < 4; ++ct)
                    sc_ct[ct] = *(const float*)(cur_kb + (ct * 16 + col) * 136 + 128);

                const bool all_pg_valid = (pg_cur[0] | pg_cur[1] | pg_cur[2] | pg_cur[3]) >= 0;
                store_epilogue(t0, seq, single_seq, all_pg_valid, acc, sc_ct, pg_cur);

                if (has_nxt) {
                    store_tile_lds(nxt, v_nxt, sc_nxt);
#pragma unroll
                    for (int u = 0; u < 4; ++u) pg_cur[u] = pg_nxt[u];
                    lds_barrier();
                } else {
                    if (t_nxt < tend) {
                        const int rows = score4_karg()->rows;
                        for (int k = 0; k < kNr; ++k)
                            if (lr0 + k < rows && (single_seq || sh_seq[k] == seq))
                                fill_neginf_row(lr0 + k, t_nxt, tend);
                    }
                    break;
                }
            }
            continue;
        }

        int* const pages = reinterpret_cast<int*>(kb[1]);
        for (int t0 = tb; t0 < tend; t0 += kP4Keys) {
            if (t0 >= s_rem) {
                const int rows = score4_karg()->rows;
                for (int k = 0; k < kNr; ++k)
                    if (lr0 + k < rows && (single_seq || sh_seq[k] == seq))
                        fill_neginf_row(lr0 + k, t0, tend);
                break;
            }
            if (need_barrier) lds_barrier();
            need_barrier = true;
            {
                const Score4Karg Kf = score4_karg();
                const uint8_t* const cache_p = Kf->cache;
                const int32_t* const bt_row  = Kf->bt + (long)seq * Kf->btr;
                const long kp = Kf->kp, kt = Kf->kt, btc = Kf->btc;
                const int bs = Kf->bs, pages_n = Kf->pages, cols_n = Kf->cols;
                if (tid < kP4Keys) {
                    const int tok = t0 + tid;
                    int p = -1;
                    if (tok < s_rem && tok < cols_n) {
                        p = dsa_ldg_i32(bt_row + (long)(tok / bs) * btc);
                        if (p < 0 || p >= pages_n) p = -1;
                    }
                    pages[tid] = p;
                    const int off = tok % bs;
                    *(float*)(kb[0] + tid * 136 + 128) = (p >= 0)
                        ? dsa_ldg_f32(cache_p + (long)p * kp + (long)off * kt + 128)
                        : 0.0f;
                }
                lds_barrier();
                for (int j = tid; j < kP4Keys * 8; j += kP4Threads) {
                    const int b = j >> 3, d = (j & 7) * 16;
                    const int p = pages[b];
                    const int tok = t0 + b;
                    const int off = tok % bs;
                    const r4d_u32x4 v = (p >= 0)
                        ? dsa_ldg16(cache_p + (long)p * kp + (long)off * kt + d)
                        : r4d_u32x4{ 0u, 0u, 0u, 0u };
                    *(uint2*)(kb[0] + b * 136 + d)     = make_uint2(v[0], v[1]);
                    *(uint2*)(kb[0] + b * 136 + d + 8) = make_uint2(v[2], v[3]);
                }
            }
            lds_barrier();

            r4d_fp8::f8v acc[kRT][kCT];
#pragma unroll
            for (int rt = 0; rt < kRT; ++rt)
#pragma unroll
                for (int ct = 0; ct < kCT; ++ct) acc[rt][ct] = r4d_fp8::acc_zero();
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
                for (int ct = 0; ct < kCT; ++ct) {
                    const auto b = r4d_fp8::frag<128>(kb[0], ct * 16, ks * 16, lane);
#pragma unroll
                    for (int rt = 0; rt < kRT; ++rt)
                        acc[rt][ct] = r4d_fp8::mma(af[rt][ks], b, acc[rt][ct]);
                }
            }

            float sc_ct[4];
            int   pg_ct[4];
#pragma unroll
            for (int ct = 0; ct < 4; ++ct) {
                sc_ct[ct] = *(const float*)(kb[0] + (ct * 16 + col) * 136 + 128);
                pg_ct[ct] = pages[ct * 16 + col];
            }
            store_epilogue(t0, seq, single_seq, false, acc, sc_ct, pg_ct);
        }
    }
}

template <int RG, class CH>
__global__ __launch_bounds__(kP4Threads)
__attribute__((amdgpu_waves_per_eu(RG == 8 ? 6 : 1, RG == 8 ? 6 : 16)))
void dsa_token_score4_kernel(TokenScore4Args a) {
    if (CH::on) r4d_chain_wait();
    (void)a;
    if constexpr (RG == 8)
        dsa_token_score4_reg_body();
    else
        dsa_token_score4_body<RG>();
    if (CH::on) r4d_chain_done();
}

/* ====================================================================== dsa_token_select */

constexpr int kSelThreads = 256;
constexpr int kSelWave    = 32;
constexpr int kSelWaves   = kSelThreads / kSelWave;
constexpr int kSelBins    = 256;
constexpr int kSelLdsCap  = 8192;
constexpr int kSelMaxM    = 64;

static inline int select_lds_cap() {
    static std::atomic<int> caps[64];
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return 0;
    int cached = caps[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached < 0 ? 0 : cached;
    hipDeviceProp_t pr{};
    int out = 0;
    if (hipGetDeviceProperties(&pr, dev) == hipSuccess && pr.sharedMemPerBlock > 4096) {
        const size_t room = (pr.sharedMemPerBlock - 4096) / sizeof(uint32_t);
        out = (int)(room < (size_t)kSelLdsCap ? room : (size_t)kSelLdsCap);
    }
    caps[dev].store(out > 0 ? out : -1, std::memory_order_release);
    return out;
}

__device__ __forceinline__ uint32_t dsa_key_from_f32(float v) {
    const uint32_t u = __float_as_uint(v);
    const uint32_t a = u & 0x7FFFFFFFu;
    if (a >= 0x7F800000u) return 0u;
    if (a == 0u) return 0x80000000u;
    return u ^ ((uint32_t)((int32_t)u >> 31) | 0x80000000u);
}

__device__ __forceinline__ uint32_t dsa_keyof(float v, int32_t slot) {
    return (slot < 0) ? 0u : dsa_key_from_f32(v);
}

/* Accumulate finite non-zero scores into the 12-bit top-radix histogram and coalesce +-0.0f
 * (key 0x80000000, bin 0x800) into a per-thread register to eliminate LDS atomic contention. */
__device__ __forceinline__ void dsa_hist12_add(float v, uint32_t* sh_buf, uint32_t& zero_cnt) {
    const uint32_t u = __float_as_uint(v);
    const uint32_t a = u & 0x7FFFFFFFu;
    if (a == 0u) {
        ++zero_cnt;
    } else if (a < 0x7F800000u) {
        const uint32_t mask = (uint32_t)((int32_t)u >> 31) | 0x80000000u;
        atomicAdd(&sh_buf[(u ^ mask) >> 20], 1u);
    }
}

/* Broadcast lane 0 of each 4-lane quad across the quad via DPP quad_perm:[0,0,0,0]. */
__device__ __forceinline__ int32_t dsa_quad_bcast0(int32_t v) {
    return (int32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0x00, 0xF, 0xF, true);
}

__device__ __forceinline__ void sel_bin_suffix(const uint32_t* hist, uint32_t* suf, uint32_t* wt) {
    const int t = (int)threadIdx.x, lane = t & 31, wave = t >> 5;
    uint32_t x = 0;
    if (t < kSelBins) {
        x = r4d_wave_suffix_u32(hist[t], lane);
        if (lane == 0) wt[wave] = x;
    }
    lds_barrier();
    if (t < kSelBins) {
        uint32_t above = 0;
        for (int w = wave + 1; w < kSelBins / kSelWave; ++w) above += wt[w];
        suf[t] = x + above;
    }
    lds_barrier();
}

__device__ __forceinline__ void sel_counts_before(const uint32_t* wsum, int lane, int wave,
                                                  uint32_t* before, uint32_t* total) {
    const uint32_t c   = lane < kSelWaves ? wsum[lane] : 0u;
    const uint32_t inc = r4d_wave_prefix_u32(c, lane);
    const int w        = __builtin_amdgcn_readfirstlane(wave);
    *before = (uint32_t)__builtin_amdgcn_readlane((int)(inc - c), w);
    *total  = (uint32_t)__builtin_amdgcn_readlane((int)inc, kSelWaves - 1);
}

/* Reduce 4 sub-chunks x 8 waves stored in c_cur[u * 8 + w] into per-wave exclusive prefixes and
 * block totals using one ds_load_b32 and three branchless DPP row_shr steps (each 8-lane group
 * stays within one 16-lane DPP row). */
__device__ __forceinline__ void sel_scan4_waves(const uint32_t* c_cur, int lane, int wave,
                                                uint32_t (&off)[4], uint32_t (&tot)[4]) {
    const uint32_t cv = c_cur[lane];
    const uint32_t l7 = (uint32_t)(lane & 7);
    uint32_t s = cv;
    {
        const uint32_t d = (uint32_t)__builtin_amdgcn_update_dpp(0, (int)s, 0x111, 0xF, 0xF, true);
        s += (uint32_t)(-(int)(l7 >= 1u)) & d;
    }
    {
        const uint32_t d = (uint32_t)__builtin_amdgcn_update_dpp(0, (int)s, 0x112, 0xF, 0xF, true);
        s += (uint32_t)(-(int)(l7 >= 2u)) & d;
    }
    {
        const uint32_t d = (uint32_t)__builtin_amdgcn_update_dpp(0, (int)s, 0x114, 0xF, 0xF, true);
        s += (uint32_t)(-(int)(l7 >= 4u)) & d;
    }
    const uint32_t ex = s - cv;
    const int w = __builtin_amdgcn_readfirstlane(wave);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        off[u] = (uint32_t)__builtin_amdgcn_readlane((int)ex, u * 8 + w);
        tot[u] = (uint32_t)__builtin_amdgcn_readlane((int)s, u * 8 + 7);
    }
}

__global__ __launch_bounds__(kSelThreads) void dsa_token_select_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    int32_t* __restrict__ slots, int32_t* __restrict__ length,
    int M, int nb, int bs, int topk, int win, int nseq, int s_cols,
    long s_ld, long bt_rs, long bt_cs, long o_ld, long pos_s, long cu_s, long len_s, int cap) {
    __shared__ uint32_t hist[kSelBins];
    __shared__ uint32_t suf[kSelBins];
    __shared__ uint32_t wsum[kSelWaves];
    __shared__ uint32_t sh_T, sh_need, sh_out;
    __shared__ int      sh_seq;
    extern __shared__ uint32_t sh_key[];

    const int m    = (int)blockIdx.x;
    if (m >= M) return;
    const int t    = (int)threadIdx.x;
    const int lane = t & 31;
    const int wave = __builtin_amdgcn_readfirstlane(t >> 5);

    if (t == 0) sh_seq = -1;
    __syncthreads();
    for (int i = t; i < nseq; i += kSelThreads)
        if (m >= cu[(long)i * cu_s] && m < cu[(long)(i + 1) * cu_s]) sh_seq = i;
    __syncthreads();

    const int seq = sh_seq;
    const int p   = (seq >= 0) ? pos[(long)m * pos_s] : -1;
    int32_t* ou   = slots + (size_t)m * o_ld;

    if (seq < 0 || p < 0) {
        for (int i = t; i < topk + win; i += kSelThreads) ou[i] = -1;
        if (t == 0) length[(long)m * len_s] = 0;
        return;
    }

    const int max_tok = nb * bs;
    const int win_lo  = max(0, p - win + 1);
    const int win_hi  = min(p + 1, max_tok);
    const int sc_lim  = scores ? min(s_cols, max_tok) : max_tok;
    const int rem_end = min(win_lo, sc_lim);

    const float*   sc = scores ? (scores + (size_t)m * s_ld) : nullptr;
    const int32_t* tb = bt + (size_t)seq * bt_rs;

    auto slot_at = [&](int tok) -> int32_t {
        const int32_t pg = tb[(long)(tok / bs) * bt_cs];
        return (pg >= 0) ? (int32_t)(pg * bs + (tok % bs)) : -1;
    };
    auto key_at = [&](int tok) -> uint32_t {
        return dsa_keyof(sc ? sc[tok] : 0.0f, slot_at(tok));
    };

    const bool cached = (cap > 0 && rem_end <= cap);
    if (cached) {
        for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
            const int b = b0 + t;
            if (b < rem_end) sh_key[b] = key_at(b);
        }
        __syncthreads();
    }

    uint32_t T = 0, need = 0;
    if (rem_end > topk) {
        uint32_t fixed = 0, want = (uint32_t)topk;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = t; i < kSelBins; i += kSelThreads) hist[i] = 0;
            __syncthreads();
            const uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
            for (int b = t; b < rem_end; b += kSelThreads) {
                const uint32_t k = cached ? sh_key[b] : key_at(b);
                if (k != 0u && (k & mask) == (fixed & mask))
                    atomicAdd(&hist[(k >> shift) & 255u], 1u);
            }
            __syncthreads();
            sel_bin_suffix(hist, suf, wsum);
            if (t == 0) { sh_T = fixed; sh_need = want - suf[0]; }
            __syncthreads();
            {
                const uint32_t after = (t + 1 < kSelBins) ? suf[t + 1] : 0u;
                if (suf[t] >= want && after < want) {
                    sh_T    = fixed | ((uint32_t)t << shift);
                    sh_need = want - after;
                }
            }
            __syncthreads();
            const bool every = (shift == 24) && (suf[0] <= want);
            fixed = every ? 0u : sh_T;
            want  = sh_need;
            if (every) break;
        }
        T    = fixed;
        need = want;
    }

    __syncthreads();
    if (t == 0) sh_out = 0;
    __syncthreads();

    uint32_t taken_eq = 0;
    for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
        const int b = b0 + t;
        uint32_t k = 0;
        if (b < rem_end) k = cached ? sh_key[b] : key_at(b);
        const bool hi = (k != 0u) && (rem_end <= topk || k > T);
        const bool eq = (k != 0u) && (rem_end > topk) && (k == T);

        const unsigned long long mh = __ballot(hi), me = __ballot(eq);
        const uint32_t rh = (uint32_t)__popcll(mh & ((1ull << lane) - 1ull));
        const uint32_t re = (uint32_t)__popcll(me & ((1ull << lane) - 1ull));
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(mh);
        __syncthreads();
        uint32_t before_h = 0, tot_h = 0;
        sel_counts_before(wsum, lane, wave, &before_h, &tot_h);
        const uint32_t base_h = sh_out + before_h;
        __syncthreads();
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(me);
        __syncthreads();
        uint32_t before_e = 0, tot_e = 0;
        sel_counts_before(wsum, lane, wave, &before_e, &tot_e);
        const uint32_t base_e = taken_eq + before_e;

        if (hi) {
            const uint32_t sl_idx = base_h + rh;
            if (sl_idx < (uint32_t)topk) ou[sl_idx] = slot_at(b);
        }
        if (eq) {
            const uint32_t rnk = base_e + re;
            if (rnk < need) {
                const uint32_t sl_idx = (uint32_t)topk - need + rnk;
                ou[sl_idx] = slot_at(b);
            }
        }
        __syncthreads();
        if (t == 0) sh_out += tot_h;
        taken_eq += tot_e;
        __syncthreads();
    }

    if (t == 0) {
        if (rem_end > topk && T != 0u) sh_out = (uint32_t)topk;
    }
    __syncthreads();

    for (int b0 = win_lo; b0 < win_hi; b0 += kSelThreads) {
        const int b = b0 + t;
        int32_t sl = -1;
        if (b < win_hi) sl = slot_at(b);
        const bool valid = (b < win_hi) && (sl >= 0);
        const unsigned long long mv = __ballot(valid);
        const uint32_t rv = (uint32_t)__popcll(mv & ((1ull << lane) - 1ull));
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(mv);
        __syncthreads();
        uint32_t before_v = 0, tot_v = 0;
        sel_counts_before(wsum, lane, wave, &before_v, &tot_v);
        const uint32_t base_v = sh_out + before_v;
        if (valid) ou[base_v + rv] = sl;
        __syncthreads();
        if (t == 0) sh_out += tot_v;
        __syncthreads();
    }

    const uint32_t total_out = sh_out;
    for (int i = t + (int)total_out; i < topk + win; i += kSelThreads) ou[i] = -1;
    if (t == 0) length[(long)m * len_s] = (int32_t)total_out;
}

/* ====================================================================== dsa_token_select, batched */

/* The selection of dsa_token_select_kernel, slot for slot: the same keys, a tie at the threshold
 * keeps the lower token, and the slots are the hi tokens ascending, then the tie tokens ascending,
 * then the window. Uses <= 31 KiB LDS (2 WGs/CU on RDNA4) with pipelined float4 score reads,
 * exact-zero threshold fast path, vectorized Pass 1b/1c sub-radix narrowing for dense threshold
 * bins, double-buffered wave counts, per-phase kernarg reloads, and R9700 cliff-padded grids. */
constexpr int kSel2U         = 8;
constexpr int kSel12Bins     = 4096;
constexpr int kSelCandCap    = 3584;
static_assert(kSelCandCap + 2 * kSelBins <= kSel12Bins, "hist8/suf8 must fit in sh_buf tail");

/* 4096-bin suffix search over sh_buf[0..4095]: each of the 256 threads sums 16 consecutive bins,
 * then a wave suffix across the 8 waves locates the unique bin containing the want-th key. When
 * allow_all_valid is true (Pass 1), total <= want sets *sh_all_valid = 1; when false (Pass 1b),
 * want <= total is guaranteed and the lowest non-empty bin satisfying the threshold is always found. */
__device__ __forceinline__ void sel_suffix4096(
    const uint32_t* sh_buf, uint32_t* wsum, uint32_t want, int t, int lane, int wave,
    bool allow_all_valid, uint32_t* sh_all_valid, uint32_t* sh_bin, uint32_t* sh_need,
    uint32_t* sh_cnt, uint32_t* sh_gt) {
    uint32_t blk_sum = 0u;
    const uint4* h4 = reinterpret_cast<const uint4*>(sh_buf + t * 16);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint4 v = h4[j];
        blk_sum += v.x + v.y + v.z + v.w;
    }
    const uint32_t w_suf = r4d_wave_suffix_u32(blk_sum, lane);
    if (lane == 0) wsum[wave] = w_suf;
    lds_barrier();
    uint32_t above_waves = 0u;
#pragma unroll
    for (int w = wave + 1; w < kSelWaves; ++w) above_waves += wsum[w];
    const uint32_t blk_suf_inc   = w_suf + above_waves;
    const uint32_t blk_suf_after = blk_suf_inc - blk_sum;
    if (t == 0) {
        *sh_all_valid = (allow_all_valid && blk_suf_inc <= want) ? 1u : 0u;
        *sh_bin       = 0u;
        *sh_need      = 0u;
        *sh_cnt       = 0u;
        *sh_gt        = 0u;
    }
    lds_barrier();
    if (!__builtin_amdgcn_readfirstlane((int)*sh_all_valid) &&
        blk_suf_inc >= want && blk_suf_after < want) {
        uint32_t running = blk_suf_after;
        for (int j = 15; j >= 0; --j) {
            const uint32_t c = sh_buf[t * 16 + j];
            if (running + c >= want) {
                *sh_bin  = (uint32_t)(t * 16 + j);
                *sh_need = want - running;
                *sh_cnt  = c;
                *sh_gt   = running;
                break;
            }
            running += c;
        }
    }
    lds_barrier();
}

struct TokenSelectArgs {
    const float*   scores;
    const int32_t* bt;
    const int32_t* pos;
    const int32_t* cu;
    int32_t*       slots;
    int32_t*       length;
    long s_ld, bt_rs, bt_cs, o_ld, pos_s, cu_s, len_s;
    int  M, nb, bs, topk, win, nseq, s_cols;
};
static_assert(sizeof(TokenSelectArgs) <= RAD_CHAIN_KARG_OFF,
              "TokenSelectArgs overlaps chain record");

typedef const __attribute__((address_space(4))) TokenSelectArgs TokenSelectArgsKarg;
using SelKarg = TokenSelectArgsKarg*;
__device__ __forceinline__ SelKarg sel_karg() {
    SelKarg p = (SelKarg)__builtin_amdgcn_kernarg_segment_ptr();
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+s"(p));
#endif
    return p;
}

__device__ __forceinline__ void dsa_token_select_batched_body() {
    struct SelLds {
        uint32_t sh_buf[kSel12Bins];
        int32_t  eq_slot[kSelCandCap];
    };
    __shared__ __align__(16) SelLds lds;
    __shared__ uint32_t wsum[kSelWaves];
    __shared__ uint32_t cnt_he[2][kSel2U * kSelWaves];
    __shared__ uint32_t sh_T, sh_need, sh_hi_bin, sh_hi_need, sh_hi_cnt, sh_gt_cnt, sh_all_valid;
    __shared__ uint32_t sh_zero_cnt;
    __shared__ int      sh_seq;

    const int m    = (int)blockIdx.x;
    const int t    = (int)threadIdx.x;
    const int lane = t & 31;
    const int wave = __builtin_amdgcn_readfirstlane(t >> 5);

    int            bs, topk, win_lo, win_hi, rem_end;
    long           bt_cs;
    const float*   sc;
    const int32_t* tb;
    {
        const SelKarg S0 = sel_karg();
        if (m >= S0->M) return;

        if (t == 0) sh_seq = -1;
        lds_barrier();
        const int nseq = S0->nseq;
        const int32_t* const cu_p = S0->cu;
        const long cu_s = S0->cu_s;
        for (int i = t; i < nseq; i += kSelThreads)
            if (m >= dsa_ldg_i32(cu_p + (long)i * cu_s) &&
                m < dsa_ldg_i32(cu_p + (long)(i + 1) * cu_s))
                sh_seq = i;
        lds_barrier();

        const int seq = __builtin_amdgcn_readfirstlane(sh_seq);
        const int p   = (seq >= 0)
            ? __builtin_amdgcn_readfirstlane(dsa_ldg_i32(S0->pos + (long)m * S0->pos_s))
            : -1;
        topk = S0->topk;
        if (seq < 0 || p < 0) {
            int32_t* const ou = S0->slots + (size_t)m * S0->o_ld;
            const int tot = topk + S0->win;
            for (int i = t; i < tot; i += kSelThreads) dsa_stg_i32(ou + i, -1);
            if (t == 0) dsa_stg_i32(S0->length + (long)m * S0->len_s, 0);
            return;
        }

        bs    = S0->bs;
        bt_cs = S0->bt_cs;
        const int max_tok = S0->nb * bs;
        win_lo  = max(0, p - S0->win + 1);
        win_hi  = min(p + 1, max_tok);
        const float* const scores_p = S0->scores;
        const int sc_lim = scores_p ? min(S0->s_cols, max_tok) : max_tok;
        rem_end = min(win_lo, sc_lim);
        sc = scores_p ? (scores_p + (size_t)m * S0->s_ld) : nullptr;
        tb = S0->bt + (size_t)seq * S0->bt_rs;
    }

    auto slot_at = [&](int tok) -> int32_t {
        const int32_t pg = dsa_ldg_i32(tb + (long)(bs == 16 ? (tok >> 4) : (tok / bs)) * bt_cs);
        return (pg >= 0) ? (int32_t)(pg * bs + (bs == 16 ? (tok & 15) : (tok % bs))) : -1;
    };
    auto key_at = [&](int tok) -> uint32_t {
        const float v = sc ? dsa_ldg_f32(sc + tok) : 0.0f;
        return dsa_keyof(v, slot_at(tok));
    };

    const uint32_t below = (1u << lane) - 1u;
    const bool vec4 = (sc != nullptr) && (((uintptr_t)sc & 15u) == 0u) && (bs == 16);
    uint32_t sh_out0 = 0u;

    auto emit_all_nonzero = [&]() -> uint32_t {
        const SelKarg Sw = sel_karg();
        int32_t* const ou = Sw->slots + (size_t)m * Sw->o_ld;
        if (sc == nullptr && bs == 16 && rem_end > 0) {
            const int n_blks = (rem_end + 15) >> 4;
            if (n_blks <= kSel12Bins) {
                uint32_t any_neg = 0u;
                for (int i = t; i < n_blks; i += kSelThreads) {
                    const int32_t pg = dsa_ldg_i32(tb + (long)i * bt_cs);
                    lds.sh_buf[i] = (uint32_t)pg;
                    any_neg |= (uint32_t)pg;
                }
                const uint32_t wneg = (uint32_t)__ballot((any_neg & 0x80000000u) != 0u);
                if (lane == 0) wsum[wave] = wneg;
                lds_barrier();
                uint32_t neg_or = 0u;
#pragma unroll
                for (int w = 0; w < kSelWaves; ++w) neg_or |= wsum[w];
                if (__builtin_amdgcn_readfirstlane((int)neg_or) == 0) {
                    const int n4 = rem_end >> 2;
                    if (((uintptr_t)ou & 15u) == 0u && n4 > 0) {
                        dsa_i4* ou4 = reinterpret_cast<dsa_i4*>(ou);
                        for (int g = t; g < n4; g += kSelThreads) {
                            const int32_t s0 = ((int32_t)lds.sh_buf[g >> 2] << 4) | ((g & 3) << 2);
                            dsa_stg_i4(ou4 + g, dsa_i4{ s0, s0 + 1, s0 + 2, s0 + 3 });
                        }
                        const int tb_i = (n4 << 2) + t;
                        if (tb_i < rem_end)
                            dsa_stg_i32(ou + tb_i, ((int32_t)lds.sh_buf[tb_i >> 4] << 4) | (tb_i & 15));
                    } else {
                        for (int b = t; b < rem_end; b += kSelThreads)
                            dsa_stg_i32(ou + b, ((int32_t)lds.sh_buf[b >> 4] << 4) | (b & 15));
                    }
                    lds_barrier();
                    return (uint32_t)rem_end;
                }
                lds_barrier();
            }
        }
        uint32_t n_h = 0u;
        if (vec4) {
            const dsa_f4* sc4 = reinterpret_cast<const dsa_f4*>(sc);
            const int n4 = rem_end >> 2;
            constexpr int kVecU = 4;
            int slot = 0;
            for (int g0 = 0; g0 < n4; g0 += kSelThreads * kVecU, slot ^= 1) {
                dsa_f4  vv[kVecU];
                int32_t pgs[kVecU];
#pragma unroll
                for (int u = 0; u < kVecU; ++u) {
                    const int g = g0 + u * kSelThreads + t;
                    int32_t pg = -1;
                    if (g < n4) {
                        vv[u] = dsa_ldg_f4(sc4 + g);
                        if ((lane & 3) == 0) pg = dsa_ldg_i32(tb + (long)(g >> 2) * bt_cs);
                    }
                    pg = dsa_quad_bcast0(pg);
                    pgs[u] = (g < n4) ? pg : -1;
                }
                int32_t  base_sl[kVecU];
                uint32_t hi_m[kVecU], pre_h[kVecU];
                uint32_t* c_cur = cnt_he[slot];
#pragma unroll
                for (int u = 0; u < kVecU; ++u) {
                    const int g = g0 + u * kSelThreads + t;
                    const int32_t pg = pgs[u];
                    uint32_t hm = 0u;
                    int32_t sl0 = -1;
                    if (pg >= 0) {
                        sl0 = (pg << 4) | ((g & 3) << 2);
                        hm = (dsa_key_from_f32(vv[u][0]) != 0u ? 1u : 0u) |
                             (dsa_key_from_f32(vv[u][1]) != 0u ? 2u : 0u) |
                             (dsa_key_from_f32(vv[u][2]) != 0u ? 4u : 0u) |
                             (dsa_key_from_f32(vv[u][3]) != 0u ? 8u : 0u);
                    }
                    base_sl[u] = sl0;
                    hi_m[u]    = hm;
                    const uint32_t ch = (uint32_t)__builtin_popcount(hm);
                    const uint32_t ih = r4d_wave_prefix_u32(ch, lane);
                    pre_h[u] = ih - ch;
                    if (lane == 31) c_cur[u * kSelWaves + wave] = ih;
                }
                lds_barrier();
                uint32_t off_h[kVecU], tot_h[kVecU];
                sel_scan4_waves(c_cur, lane, wave, off_h, tot_h);
                if ((tot_h[0] | tot_h[1] | tot_h[2] | tot_h[3]) != 0u) {
                    uint32_t run_h = n_h;
#pragma unroll
                    for (int u = 0; u < kVecU; ++u) {
                        const uint32_t hm = hi_m[u];
                        if (hm != 0u) {
                            uint32_t cur_h = run_h + off_h[u] + pre_h[u];
                            const int32_t sl0 = base_sl[u];
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                if ((hm >> j) & 1u) {
                                    if (cur_h < (uint32_t)topk) dsa_stg_i32(ou + cur_h, sl0 + j);
                                    ++cur_h;
                                }
                            }
                        }
                        run_h += tot_h[u];
                    }
                    n_h = run_h;
                }
            }
            const int tail0 = n4 << 2;
            if (tail0 < rem_end) {
                const int b = tail0 + t;
                const uint32_t k = (b < rem_end) ? key_at(b) : 0u;
                const uint32_t mh = (uint32_t)__ballot(k != 0u);
                if (wave == 0) {
                    if (k != 0u) {
                        const uint32_t rh = (uint32_t)__popc(mh & below);
                        if (n_h + rh < (uint32_t)topk) dsa_stg_i32(ou + n_h + rh, slot_at(b));
                    }
                    if (lane == 0) wsum[0] = (uint32_t)__popc(mh);
                }
                lds_barrier();
                n_h += wsum[0];
                lds_barrier();
            }
        } else {
            int slot = 0;
            for (int b0 = 0; b0 < rem_end; b0 += kSelThreads * kSel2U, slot ^= 1) {
                uint32_t kk[kSel2U];
#pragma unroll
                for (int u = 0; u < kSel2U; ++u) {
                    const int b = b0 + u * kSelThreads + t;
                    kk[u] = (b < rem_end) ? key_at(b) : 0u;
                }
                uint32_t mh[kSel2U];
                uint32_t* c_cur = cnt_he[slot];
#pragma unroll
                for (int u = 0; u < kSel2U; ++u) {
                    mh[u] = (uint32_t)__ballot(kk[u] != 0u);
                    if (lane == 0) c_cur[u * kSelWaves + wave] = (uint32_t)__popc(mh[u]);
                }
                lds_barrier();
                uint32_t run_h = n_h;
#pragma unroll
                for (int u = 0; u < kSel2U; ++u) {
                    uint32_t off_h = 0u, tot_h = 0u;
#pragma unroll
                    for (int w = 0; w < kSelWaves; ++w) {
                        const uint32_t ch = c_cur[u * kSelWaves + w];
                        if (w < wave) off_h += ch;
                        tot_h += ch;
                    }
                    const int b = b0 + u * kSelThreads + t;
                    if (kk[u] != 0u) {
                        const uint32_t rh = off_h + (uint32_t)__popc(mh[u] & below);
                        if (run_h + rh < (uint32_t)topk) dsa_stg_i32(ou + run_h + rh, slot_at(b));
                    }
                    run_h += tot_h;
                }
                n_h = run_h;
            }
        }
        return n_h;
    };

    if (rem_end <= topk) {
        /* Every nonzero key is taken directly in ascending token order. */
        sh_out0 = emit_all_nonzero();
    } else {
        uint32_t* sh_buf  = lds.sh_buf;
        int32_t*  eq_slot = lds.eq_slot;
        uint32_t* hist8   = lds.sh_buf + kSelCandCap;
        uint32_t* suf8    = lds.sh_buf + kSelCandCap + kSelBins;
        /* Pass 1: 12-bit top-radix histogram over k >> 20 in 16 KiB LDS. For bs == 16, check
         * once whether all live page table entries are valid so the streaming histogram skips
         * redundant per-token block-table lookups. */
        for (int i = t; i < kSel12Bins; i += kSelThreads) sh_buf[i] = 0u;
        if (t == 0) sh_zero_cnt = 0u;
        if (vec4) {
            const int n_blks = (rem_end + 15) >> 4;
            uint32_t any_neg = 0u;
            if (bt_cs == 1 && (((uintptr_t)tb & 15u) == 0u)) {
                const int n_b4 = n_blks >> 2;
                const dsa_i4* tb4 = reinterpret_cast<const dsa_i4*>(tb);
                for (int i = t; i < n_b4; i += kSelThreads) {
                    const dsa_i4 v = dsa_ldg_i4(tb4 + i);
                    any_neg |= (uint32_t)(v[0] | v[1] | v[2] | v[3]);
                }
                const int tail = (n_b4 << 2) + t;
                if (tail < n_blks) any_neg |= (uint32_t)dsa_ldg_i32(tb + tail);
            } else {
                for (int i = t; i < n_blks; i += kSelThreads)
                    any_neg |= (uint32_t)dsa_ldg_i32(tb + (long)i * bt_cs);
            }
            const uint32_t wneg = (uint32_t)__ballot((any_neg & 0x80000000u) != 0u);
            if (lane == 0) wsum[wave] = wneg;
        }
        lds_barrier();
        bool all_pg_ok = false;
        if (vec4) {
            uint32_t neg_or = 0u;
#pragma unroll
            for (int w = 0; w < kSelWaves; ++w) neg_or |= wsum[w];
            all_pg_ok = (__builtin_amdgcn_readfirstlane((int)neg_or) == 0);
            uint32_t zero_cnt = 0u;
            const dsa_f4* sc4 = reinterpret_cast<const dsa_f4*>(sc);
            const int n4 = rem_end >> 2;
            constexpr int kVecU = 4;
            constexpr int kStep = kSelThreads * kVecU;
            if (all_pg_ok) {
                int g0 = 0;
                if (kStep <= n4) {
                    dsa_f4 vv_cur[kVecU];
#pragma unroll
                    for (int u = 0; u < kVecU; ++u)
                        vv_cur[u] = dsa_ldg_f4(sc4 + u * kSelThreads + t);
                    for (; g0 + 2 * kStep <= n4; g0 += kStep) {
                        dsa_f4 vv_nxt[kVecU];
#pragma unroll
                        for (int u = 0; u < kVecU; ++u)
                            vv_nxt[u] = dsa_ldg_f4(sc4 + g0 + kStep + u * kSelThreads + t);
                        sched_barrier();
#pragma unroll
                        for (int u = 0; u < kVecU; ++u) {
                            dsa_hist12_add(vv_cur[u][0], sh_buf, zero_cnt);
                            dsa_hist12_add(vv_cur[u][1], sh_buf, zero_cnt);
                            dsa_hist12_add(vv_cur[u][2], sh_buf, zero_cnt);
                            dsa_hist12_add(vv_cur[u][3], sh_buf, zero_cnt);
                        }
#pragma unroll
                        for (int u = 0; u < kVecU; ++u) vv_cur[u] = vv_nxt[u];
                    }
#pragma unroll
                    for (int u = 0; u < kVecU; ++u) {
                        dsa_hist12_add(vv_cur[u][0], sh_buf, zero_cnt);
                        dsa_hist12_add(vv_cur[u][1], sh_buf, zero_cnt);
                        dsa_hist12_add(vv_cur[u][2], sh_buf, zero_cnt);
                        dsa_hist12_add(vv_cur[u][3], sh_buf, zero_cnt);
                    }
                    g0 += kStep;
                }
                for (int g = g0 + t; g < n4; g += kSelThreads) {
                    const dsa_f4 v = dsa_ldg_f4(sc4 + g);
                    dsa_hist12_add(v[0], sh_buf, zero_cnt);
                    dsa_hist12_add(v[1], sh_buf, zero_cnt);
                    dsa_hist12_add(v[2], sh_buf, zero_cnt);
                    dsa_hist12_add(v[3], sh_buf, zero_cnt);
                }
            } else {
                for (int g0 = 0; g0 < n4; g0 += kStep) {
                    dsa_f4  vv[kVecU];
                    int32_t pgs[kVecU];
#pragma unroll
                    for (int u = 0; u < kVecU; ++u) {
                        const int g = g0 + u * kSelThreads + t;
                        int32_t pg = -1;
                        if (g < n4) {
                            vv[u] = dsa_ldg_f4(sc4 + g);
                            if ((lane & 3) == 0) pg = dsa_ldg_i32(tb + (long)(g >> 2) * bt_cs);
                        }
                        pg = dsa_quad_bcast0(pg);
                        pgs[u] = (g < n4) ? pg : -1;
                    }
#pragma unroll
                    for (int u = 0; u < kVecU; ++u) {
                        if (pgs[u] >= 0) {
                            dsa_hist12_add(vv[u][0], sh_buf, zero_cnt);
                            dsa_hist12_add(vv[u][1], sh_buf, zero_cnt);
                            dsa_hist12_add(vv[u][2], sh_buf, zero_cnt);
                            dsa_hist12_add(vv[u][3], sh_buf, zero_cnt);
                        }
                    }
                }
            }
            const int tail_b = (n4 << 2) + t;
            if (tail_b < rem_end) {
                if (all_pg_ok || slot_at(tail_b) >= 0)
                    dsa_hist12_add(dsa_ldg_f32(sc + tail_b), sh_buf, zero_cnt);
            }
            const uint32_t wz = r4d_wave_prefix_u32(zero_cnt, lane);
            if (lane == 31 && wz != 0u) {
                atomicAdd(&sh_buf[0x800u], wz);
                atomicAdd(&sh_zero_cnt, wz);
            }
        } else {
            for (int b0 = t; b0 < rem_end; b0 += kSelThreads * kSel2U) {
                uint32_t kk[kSel2U];
#pragma unroll
                for (int u = 0; u < kSel2U; ++u) {
                    const int b = b0 + u * kSelThreads;
                    kk[u] = (b < rem_end) ? key_at(b) : 0u;
                }
#pragma unroll
                for (int u = 0; u < kSel2U; ++u)
                    if (kk[u] != 0u) atomicAdd(&sh_buf[kk[u] >> 20], 1u);
            }
        }
        lds_barrier();

        sel_suffix4096(sh_buf, wsum, (uint32_t)topk, t, lane, wave, true, &sh_all_valid,
                       &sh_hi_bin, &sh_hi_need, &sh_hi_cnt, &sh_gt_cnt);

        const bool     all_valid  = (__builtin_amdgcn_readfirstlane((int)sh_all_valid) != 0);
        const uint32_t T_hi       = (uint32_t)__builtin_amdgcn_readfirstlane((int)sh_hi_bin);
        const uint32_t need_hi    = (uint32_t)__builtin_amdgcn_readfirstlane((int)sh_hi_need);
        const uint32_t eq_cnt     = (uint32_t)__builtin_amdgcn_readfirstlane((int)sh_hi_cnt);
        const uint32_t gt_cnt     = (uint32_t)__builtin_amdgcn_readfirstlane((int)sh_gt_cnt);
        const uint32_t zero_exact = (uint32_t)__builtin_amdgcn_readfirstlane((int)sh_zero_cnt);

        if (all_valid) {
            /* Fewer than or equal to topk valid entries exist: take every nonzero key. */
            sh_out0 = emit_all_nonzero();
        } else {
            bool     do_exact     = false;
            bool     exact_no_sub = false;
            bool     use_lds_p2   = false;
            int      p2_shift     = 20;
            uint32_t p2_T         = T_hi;
            uint32_t p2_need      = need_hi;
            uint32_t p2_eq        = eq_cnt;
            uint32_t p2_gt        = gt_cnt;

            if (vec4) {
                if (T_hi == 0x800u && zero_exact == eq_cnt) {
                    /* All entries in the threshold bin are exact +-0.0f (key 0x80000000): the
                     * exact 32-bit threshold is already resolved with no extra histogram pass. */
                    do_exact     = true;
                    exact_no_sub = true;
                    p2_T         = 0x80000000u;
                } else if (eq_cnt <= (uint32_t)kSelCandCap && topk <= kSel12Bins) {
                    use_lds_p2 = true;
                } else {
                    /* Clustered threshold bin (> kSelCandCap entries) or topk > kSel12Bins:
                     * Pass 1b narrows bits 19..8 in one vectorized range-filtered float4 pass
                     * with per-thread run-length coalescing instead of scalar 8-bit fallback. */
                    for (int i = t; i < kSel12Bins; i += kSelThreads) sh_buf[i] = 0u;
                    lds_barrier();
                    const dsa_f4* sc4 = reinterpret_cast<const dsa_f4*>(sc);
                    const int n4 = rem_end >> 2;
                    constexpr int kVecU = 4;
                    constexpr int kStep = kSelThreads * kVecU;
                    const uint32_t k_min12 = T_hi << 20;
                    const uint32_t k_max12 = k_min12 | 0xFFFFFu;
                    const bool has_r12 = (k_min12 >= 0x80800000u && k_max12 <= 0xFF7FFFFFu) ||
                                         (k_min12 >= 0x00800000u && k_max12 <= 0x7F7FFFFFu);
                    const float f_lo12 = (k_min12 >= 0x80800000u)
                        ? __uint_as_float(k_min12 ^ 0x80000000u)
                        : __uint_as_float(~k_min12);
                    const float f_hi12 = (k_min12 >= 0x80800000u)
                        ? __uint_as_float(k_max12 ^ 0x80000000u)
                        : __uint_as_float(~k_max12);
                    uint32_t run_bin = 0u, run_cnt = 0u;
                    auto add_mid = [&](float v) __attribute__((always_inline)) {
                        const uint32_t k = dsa_key_from_f32(v);
                        if (k != 0u && (k >> 20) == T_hi) {
                            const uint32_t bin = (k >> 8) & 0xFFFu;
                            if (run_cnt == 0u) {
                                run_bin = bin;
                                run_cnt = 1u;
                            } else if (bin == run_bin) {
                                ++run_cnt;
                            } else {
                                atomicAdd(&sh_buf[run_bin], run_cnt);
                                run_bin = bin;
                                run_cnt = 1u;
                            }
                        }
                    };
                    auto scan_mid = [&](int base_g0, const dsa_f4 (&vv)[kVecU], bool check_b)
                        __attribute__((always_inline)) {
#pragma unroll
                        for (int u = 0; u < kVecU; ++u) {
                            const int g = base_g0 + u * kSelThreads + t;
                            const float mx = fmaxf(fmaxf(vv[u][0], vv[u][1]),
                                                   fmaxf(vv[u][2], vv[u][3]));
                            const float mn = fminf(fminf(vv[u][0], vv[u][1]),
                                                   fminf(vv[u][2], vv[u][3]));
                            const bool in_b  = !check_b || (g < n4);
                            const bool maybe = in_b && (!has_r12 || (mx >= f_lo12 && mn <= f_hi12));
                            if (maybe) {
                                if (all_pg_ok || dsa_ldg_i32(tb + (long)(g >> 2) * bt_cs) >= 0) {
                                    add_mid(vv[u][0]);
                                    add_mid(vv[u][1]);
                                    add_mid(vv[u][2]);
                                    add_mid(vv[u][3]);
                                }
                            }
                        }
                    };
                    int g0 = 0;
                    if (kStep <= n4) {
                        dsa_f4 vv_cur[kVecU];
#pragma unroll
                        for (int u = 0; u < kVecU; ++u)
                            vv_cur[u] = dsa_ldg_f4(sc4 + u * kSelThreads + t);
                        for (; g0 + 2 * kStep <= n4; g0 += kStep) {
                            dsa_f4 vv_nxt[kVecU];
#pragma unroll
                            for (int u = 0; u < kVecU; ++u)
                                vv_nxt[u] = dsa_ldg_f4(sc4 + g0 + kStep + u * kSelThreads + t);
                            sched_barrier();
                            scan_mid(g0, vv_cur, false);
#pragma unroll
                            for (int u = 0; u < kVecU; ++u) vv_cur[u] = vv_nxt[u];
                        }
                        scan_mid(g0, vv_cur, false);
                        g0 += kStep;
                    }
                    if (g0 < n4) {
                        dsa_f4 vv_rem[kVecU];
#pragma unroll
                        for (int u = 0; u < kVecU; ++u) {
                            const int g = g0 + u * kSelThreads + t;
                            vv_rem[u] = (g < n4)
                                ? dsa_ldg_f4(sc4 + g)
                                : dsa_f4{ -INFINITY, -INFINITY, -INFINITY, -INFINITY };
                        }
                        scan_mid(g0, vv_rem, true);
                    }
                    const int tail_b = (n4 << 2) + t;
                    if (tail_b < rem_end && (all_pg_ok || slot_at(tail_b) >= 0))
                        add_mid(dsa_ldg_f32(sc + tail_b));
                    if (run_cnt != 0u) atomicAdd(&sh_buf[run_bin], run_cnt);
                    lds_barrier();

                    sel_suffix4096(sh_buf, wsum, need_hi, t, lane, wave, false, &sh_all_valid,
                                   &sh_hi_bin, &sh_hi_need, &sh_hi_cnt, &sh_gt_cnt);
                    const uint32_t T_mid    = (uint32_t)__builtin_amdgcn_readfirstlane((int)sh_hi_bin);
                    const uint32_t need_mid = (uint32_t)__builtin_amdgcn_readfirstlane((int)sh_hi_need);
                    const uint32_t eq_cnt2  = (uint32_t)__builtin_amdgcn_readfirstlane((int)sh_hi_cnt);
                    const uint32_t gt_mid   = (uint32_t)__builtin_amdgcn_readfirstlane((int)sh_gt_cnt);
                    const uint32_t T_24     = (T_hi << 12) | T_mid;
                    const uint32_t gt_cnt2  = gt_cnt + gt_mid;

                    if (eq_cnt2 <= (uint32_t)kSelCandCap && topk <= kSel12Bins) {
                        use_lds_p2 = true;
                        p2_shift   = 8;
                        p2_T       = T_24;
                        p2_need    = need_mid;
                        p2_eq      = eq_cnt2;
                        p2_gt      = gt_cnt2;
                    } else {
                        /* Pass 1c: resolve the final 8 bits inside 24-bit bin T_24 (e.g. heavy
                         * exact non-zero ties or topk > 4096), then emit directly without LDS cap. */
                        hist8[t] = 0u;
                        lds_barrier();
                        const uint32_t k_min24 = T_24 << 8;
                        const uint32_t k_max24 = k_min24 | 0xFFu;
                        const bool has_r24 = (k_min24 >= 0x80800000u && k_max24 <= 0xFF7FFFFFu) ||
                                             (k_min24 >= 0x00800000u && k_max24 <= 0x7F7FFFFFu);
                        const float f_lo24 = (k_min24 >= 0x80800000u)
                            ? __uint_as_float(k_min24 ^ 0x80000000u)
                            : __uint_as_float(~k_min24);
                        const float f_hi24 = (k_min24 >= 0x80800000u)
                            ? __uint_as_float(k_max24 ^ 0x80000000u)
                            : __uint_as_float(~k_max24);
                        run_bin = 0u;
                        run_cnt = 0u;
                        auto add_lo8 = [&](float v) __attribute__((always_inline)) {
                            const uint32_t k = dsa_key_from_f32(v);
                            if (k != 0u && (k >> 8) == T_24) {
                                const uint32_t bin = k & 0xFFu;
                                if (run_cnt == 0u) {
                                    run_bin = bin;
                                    run_cnt = 1u;
                                } else if (bin == run_bin) {
                                    ++run_cnt;
                                } else {
                                    atomicAdd(&hist8[run_bin], run_cnt);
                                    run_bin = bin;
                                    run_cnt = 1u;
                                }
                            }
                        };
                        auto scan_lo8 = [&](int base_g0, const dsa_f4 (&vv)[kVecU], bool check_b)
                            __attribute__((always_inline)) {
#pragma unroll
                            for (int u = 0; u < kVecU; ++u) {
                                const int g = base_g0 + u * kSelThreads + t;
                                const float mx = fmaxf(fmaxf(vv[u][0], vv[u][1]),
                                                       fmaxf(vv[u][2], vv[u][3]));
                                const float mn = fminf(fminf(vv[u][0], vv[u][1]),
                                                       fminf(vv[u][2], vv[u][3]));
                                const bool in_b  = !check_b || (g < n4);
                                const bool maybe = in_b &&
                                                   (!has_r24 || (mx >= f_lo24 && mn <= f_hi24));
                                if (maybe) {
                                    if (all_pg_ok || dsa_ldg_i32(tb + (long)(g >> 2) * bt_cs) >= 0) {
                                        add_lo8(vv[u][0]);
                                        add_lo8(vv[u][1]);
                                        add_lo8(vv[u][2]);
                                        add_lo8(vv[u][3]);
                                    }
                                }
                            }
                        };
                        g0 = 0;
                        if (kStep <= n4) {
                            dsa_f4 vv_cur[kVecU];
#pragma unroll
                            for (int u = 0; u < kVecU; ++u)
                                vv_cur[u] = dsa_ldg_f4(sc4 + u * kSelThreads + t);
                            for (; g0 + 2 * kStep <= n4; g0 += kStep) {
                                dsa_f4 vv_nxt[kVecU];
#pragma unroll
                                for (int u = 0; u < kVecU; ++u)
                                    vv_nxt[u] = dsa_ldg_f4(sc4 + g0 + kStep + u * kSelThreads + t);
                                sched_barrier();
                                scan_lo8(g0, vv_cur, false);
#pragma unroll
                                for (int u = 0; u < kVecU; ++u) vv_cur[u] = vv_nxt[u];
                            }
                            scan_lo8(g0, vv_cur, false);
                            g0 += kStep;
                        }
                        if (g0 < n4) {
                            dsa_f4 vv_rem[kVecU];
#pragma unroll
                            for (int u = 0; u < kVecU; ++u) {
                                const int g = g0 + u * kSelThreads + t;
                                vv_rem[u] = (g < n4)
                                    ? dsa_ldg_f4(sc4 + g)
                                    : dsa_f4{ -INFINITY, -INFINITY, -INFINITY, -INFINITY };
                            }
                            scan_lo8(g0, vv_rem, true);
                        }
                        if (tail_b < rem_end && (all_pg_ok || slot_at(tail_b) >= 0))
                            add_lo8(dsa_ldg_f32(sc + tail_b));
                        if (run_cnt != 0u) atomicAdd(&hist8[run_bin], run_cnt);
                        lds_barrier();

                        sel_bin_suffix(hist8, suf8, wsum);
                        if (t == 0) { sh_T = T_24 << 8; sh_need = need_mid; sh_gt_cnt = gt_cnt2; }
                        lds_barrier();
                        {
                            const uint32_t after = (t + 1 < kSelBins) ? suf8[t + 1] : 0u;
                            if (suf8[t] >= need_mid && after < need_mid) {
                                sh_T      = (T_24 << 8) | (uint32_t)t;
                                sh_need   = need_mid - after;
                                sh_gt_cnt = gt_cnt2 + after;
                            }
                        }
                        lds_barrier();
                        do_exact     = true;
                        exact_no_sub = false;
                        p2_T         = (uint32_t)__builtin_amdgcn_readfirstlane((int)sh_T);
                        p2_need      = (uint32_t)__builtin_amdgcn_readfirstlane((int)sh_need);
                        p2_gt        = (uint32_t)__builtin_amdgcn_readfirstlane((int)sh_gt_cnt);
                    }
                }
            } else if (eq_cnt <= (uint32_t)kSelCandCap && topk <= kSel12Bins) {
                use_lds_p2 = true;
            }

            if (do_exact) {
                /* Direct vectorized emit for an already-exact 32-bit threshold p2_T: no LDS
                 * candidate cap and no merge; once the tie group fills, skip == p2_T chunks. */
                const SelKarg Sw = sel_karg();
                int32_t* const ou = Sw->slots + (size_t)m * Sw->o_ld;
                const uint32_t exact_T    = p2_T;
                const uint32_t exact_need = p2_need;
                const uint32_t exact_gt   = p2_gt;
                const bool has_t = (exact_T >= 0x80800000u && exact_T <= 0xFF7FFFFFu) ||
                                   (exact_T == 0x80000000u) ||
                                   (exact_T >= 0x00800000u && exact_T <= 0x7F7FFFFFu);
                const float f_t = (exact_T >= 0x80800000u && exact_T <= 0xFF7FFFFFu)
                    ? __uint_as_float(exact_T ^ 0x80000000u)
                    : ((exact_T == 0x80000000u) ? 0.0f : __uint_as_float(~exact_T));
                const dsa_f4* sc4 = reinterpret_cast<const dsa_f4*>(sc);
                const int n4 = rem_end >> 2;
                constexpr int kVecU = 4;
                constexpr int kStep = kSelThreads * kVecU;
                uint32_t n_h = 0u, n_e = 0u;
                int slot = 0, g0 = 0;

                auto process_exact_chunk = [&](int base_g0, const dsa_f4 (&vv)[kVecU],
                                               bool check_bounds) __attribute__((always_inline)) {
                    const bool need_more_eq = (n_e < exact_need);
                    const bool strict_gt    = !need_more_eq &&
                                              (exact_T != 0x80000000u || exact_no_sub);
                    int32_t  base_sl[kVecU];
                    uint32_t mask_he[kVecU], pre_he[kVecU];
                    uint32_t* c_cur = cnt_he[slot];
#pragma unroll
                    for (int u = 0; u < kVecU; ++u) {
                        const int g = base_g0 + u * kSelThreads + t;
                        const float mx = fmaxf(fmaxf(vv[u][0], vv[u][1]),
                                               fmaxf(vv[u][2], vv[u][3]));
                        const bool in_b  = !check_bounds || (g < n4);
                        const bool maybe = in_b &&
                                           (!has_t || (strict_gt ? (mx > f_t) : (mx >= f_t)));
                        const uint32_t wave_any = (uint32_t)__ballot(maybe);
                        uint32_t hm = 0u, em = 0u;
                        int32_t sl0 = -1;
                        if (wave_any != 0u) {
                            if (maybe) {
                                const uint32_t k0 = dsa_key_from_f32(vv[u][0]);
                                const uint32_t k1 = dsa_key_from_f32(vv[u][1]);
                                const uint32_t k2 = dsa_key_from_f32(vv[u][2]);
                                const uint32_t k3 = dsa_key_from_f32(vv[u][3]);
                                uint32_t hm_u = ((k0 > exact_T) ? 1u : 0u) |
                                                ((k1 > exact_T) ? 2u : 0u) |
                                                ((k2 > exact_T) ? 4u : 0u) |
                                                ((k3 > exact_T) ? 8u : 0u);
                                uint32_t em_u = 0u;
                                if (need_more_eq) {
                                    em_u = ((k0 == exact_T) ? 1u : 0u) |
                                           ((k1 == exact_T) ? 2u : 0u) |
                                           ((k2 == exact_T) ? 4u : 0u) |
                                           ((k3 == exact_T) ? 8u : 0u);
                                }
                                if ((hm_u | em_u) != 0u) {
                                    const int32_t pg = dsa_ldg_i32(tb + (long)(g >> 2) * bt_cs);
                                    if (all_pg_ok || pg >= 0) {
                                        sl0 = (pg << 4) | ((g & 3) << 2);
                                        hm = hm_u;
                                        em = em_u;
                                    }
                                }
                            }
                            const uint32_t ch  = (uint32_t)__builtin_popcount(hm);
                            const uint32_t ce  = (uint32_t)__builtin_popcount(em);
                            const uint32_t pk  = ch | (ce << 16);
                            const uint32_t ipk = r4d_wave_prefix_u32(pk, lane);
                            pre_he[u] = ipk - pk;
                            if (lane == 31) c_cur[u * kSelWaves + wave] = ipk;
                        } else {
                            pre_he[u] = 0u;
                            if (lane == 31) c_cur[u * kSelWaves + wave] = 0u;
                        }
                        base_sl[u] = sl0;
                        mask_he[u] = hm | (em << 4);
                    }
                    lds_barrier();
                    uint32_t off_he[kVecU], tot_he[kVecU];
                    sel_scan4_waves(c_cur, lane, wave, off_he, tot_he);
                    if ((tot_he[0] | tot_he[1] | tot_he[2] | tot_he[3]) != 0u) {
                        uint32_t run_h = n_h, run_e = n_e;
#pragma unroll
                        for (int u = 0; u < kVecU; ++u) {
                            const uint32_t mhe = mask_he[u];
                            if (mhe != 0u) {
                                const uint32_t hm = mhe & 15u, em = mhe >> 4;
                                uint32_t cur_h = run_h + (off_he[u] & 0xFFFFu) + (pre_he[u] & 0xFFFFu);
                                uint32_t cur_e = run_e + (off_he[u] >> 16) + (pre_he[u] >> 16);
                                const int32_t sl0 = base_sl[u];
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    if ((hm >> j) & 1u) {
                                        dsa_stg_i32(ou + cur_h, sl0 + j);
                                        ++cur_h;
                                    } else if ((em >> j) & 1u) {
                                        if (cur_e < exact_need)
                                            dsa_stg_i32(ou + (uint32_t)topk - exact_need + cur_e,
                                                        sl0 + j);
                                        ++cur_e;
                                    }
                                }
                            }
                            run_h += tot_he[u] & 0xFFFFu;
                            run_e += tot_he[u] >> 16;
                        }
                        n_h = run_h;
                        n_e = run_e;
                    }
                };

                if (kStep <= n4) {
                    dsa_f4 vv_cur[kVecU];
#pragma unroll
                    for (int u = 0; u < kVecU; ++u)
                        vv_cur[u] = dsa_ldg_f4(sc4 + u * kSelThreads + t);
                    for (; g0 + kStep <= n4; g0 += kStep, slot ^= 1) {
                        if (n_h == exact_gt && n_e >= exact_need) break;
                        const bool has_nxt = (g0 + 2 * kStep <= n4);
                        dsa_f4 vv_nxt[kVecU];
                        if (has_nxt) {
#pragma unroll
                            for (int u = 0; u < kVecU; ++u)
                                vv_nxt[u] = dsa_ldg_f4(sc4 + g0 + kStep + u * kSelThreads + t);
                        }
                        sched_barrier();
                        process_exact_chunk(g0, vv_cur, false);
                        if (has_nxt) {
#pragma unroll
                            for (int u = 0; u < kVecU; ++u) vv_cur[u] = vv_nxt[u];
                        }
                    }
                }
                if (g0 < n4 && !(n_h == exact_gt && n_e >= exact_need)) {
                    dsa_f4 vv_rem[kVecU];
#pragma unroll
                    for (int u = 0; u < kVecU; ++u) {
                        const int g = g0 + u * kSelThreads + t;
                        vv_rem[u] = (g < n4)
                            ? dsa_ldg_f4(sc4 + g)
                            : dsa_f4{ -INFINITY, -INFINITY, -INFINITY, -INFINITY };
                    }
                    process_exact_chunk(g0, vv_rem, true);
                }
                const int tail0 = n4 << 2;
                if (tail0 < rem_end && (n_h < exact_gt || n_e < exact_need)) {
                    const int b = tail0 + t;
                    const uint32_t k = (b < rem_end) ? key_at(b) : 0u;
                    const bool hi = (k > exact_T);
                    const bool eq = (k == exact_T) && (n_e < exact_need);
                    const uint32_t mh = (uint32_t)__ballot(hi), me = (uint32_t)__ballot(eq);
                    if (wave == 0) {
                        const uint32_t rh = (uint32_t)__popc(mh & below);
                        const uint32_t re = (uint32_t)__popc(me & below);
                        if (hi) dsa_stg_i32(ou + n_h + rh, slot_at(b));
                        if (eq && n_e + re < exact_need)
                            dsa_stg_i32(ou + (uint32_t)topk - exact_need + n_e + re, slot_at(b));
                    }
                    lds_barrier();
                }
                sh_out0 = (uint32_t)topk;
            } else if (use_lds_p2) {
                /* Pass 2: stream scores once; write (k >> p2_shift) > p2_T into ou[0..p2_gt) and
                 * collect (k >> p2_shift) == p2_T into LDS along with each item's preceding GT count. */
                const SelKarg Sw = sel_karg();
                int32_t* const ou = Sw->slots + (size_t)m * Sw->o_ld;
                const uint32_t p2_lo_mask = (p2_shift == 8) ? 0xFFu : 0xFFFFFu;
                uint32_t n_h = 0u, n_e = 0u;
                if (vec4) {
                    const uint32_t p2_kmin = p2_T << p2_shift;
                    const uint32_t p2_kmax = p2_kmin | p2_lo_mask;
                    const bool has_thresh = (p2_kmin >= 0x80800000u && p2_kmax <= 0xFF7FFFFFu) ||
                                            (p2_kmin == 0x80000000u) ||
                                            (p2_kmin >= 0x00800000u && p2_kmax <= 0x7F7FFFFFu);
                    const float f_thresh = (p2_kmin >= 0x80800000u && p2_kmax <= 0xFF7FFFFFu)
                        ? __uint_as_float(p2_kmin ^ 0x80000000u)
                        : ((p2_kmin == 0x80000000u) ? 0.0f : __uint_as_float(~p2_kmin));
                    const dsa_f4* sc4 = reinterpret_cast<const dsa_f4*>(sc);
                    const int n4 = rem_end >> 2;
                    constexpr int kVecU = 4;
                    constexpr int kStep = kSelThreads * kVecU;
                    int slot = 0;
                    int g0 = 0;

                    auto process_vec4_chunk = [&](int base_g0, const dsa_f4 (&vv)[kVecU],
                                                  bool check_bounds) __attribute__((always_inline)) {
                        uint32_t kk[kVecU][4];
                        int32_t  base_sl[kVecU];
                        uint32_t mask_he[kVecU], pre_he[kVecU];
                        uint32_t* c_cur = cnt_he[slot];
#pragma unroll
                        for (int u = 0; u < kVecU; ++u) {
                            const int g = base_g0 + u * kSelThreads + t;
                            const float mx = fmaxf(fmaxf(vv[u][0], vv[u][1]),
                                                   fmaxf(vv[u][2], vv[u][3]));
                            const bool in_b  = !check_bounds || (g < n4);
                            const bool maybe = in_b && (!has_thresh || mx >= f_thresh);
                            const uint32_t wave_any = (uint32_t)__ballot(maybe);
                            uint32_t hm = 0u, em = 0u;
                            int32_t sl0 = -1;
                            if (wave_any != 0u) {
                                if (maybe) {
                                    const uint32_t k0 = dsa_key_from_f32(vv[u][0]);
                                    const uint32_t k1 = dsa_key_from_f32(vv[u][1]);
                                    const uint32_t k2 = dsa_key_from_f32(vv[u][2]);
                                    const uint32_t k3 = dsa_key_from_f32(vv[u][3]);
                                    const uint32_t hm_u =
                                        ((k0 != 0u && (k0 >> p2_shift) > p2_T) ? 1u : 0u) |
                                        ((k1 != 0u && (k1 >> p2_shift) > p2_T) ? 2u : 0u) |
                                        ((k2 != 0u && (k2 >> p2_shift) > p2_T) ? 4u : 0u) |
                                        ((k3 != 0u && (k3 >> p2_shift) > p2_T) ? 8u : 0u);
                                    const uint32_t em_u =
                                        ((k0 != 0u && (k0 >> p2_shift) == p2_T) ? 1u : 0u) |
                                        ((k1 != 0u && (k1 >> p2_shift) == p2_T) ? 2u : 0u) |
                                        ((k2 != 0u && (k2 >> p2_shift) == p2_T) ? 4u : 0u) |
                                        ((k3 != 0u && (k3 >> p2_shift) == p2_T) ? 8u : 0u);
                                    if ((hm_u | em_u) != 0u) {
                                        const int32_t pg = dsa_ldg_i32(tb + (long)(g >> 2) * bt_cs);
                                        if (all_pg_ok || pg >= 0) {
                                            sl0 = (pg << 4) | ((g & 3) << 2);
                                            kk[u][0] = k0; kk[u][1] = k1; kk[u][2] = k2; kk[u][3] = k3;
                                            hm = hm_u;
                                            em = em_u;
                                        }
                                    }
                                }
                                const uint32_t ch = (uint32_t)__builtin_popcount(hm);
                                const uint32_t ce = (uint32_t)__builtin_popcount(em);
                                const uint32_t pk = ch | (ce << 16);
                                const uint32_t ipk = r4d_wave_prefix_u32(pk, lane);
                                pre_he[u] = ipk - pk;
                                if (lane == 31) c_cur[u * kSelWaves + wave] = ipk;
                            } else {
                                pre_he[u] = 0u;
                                if (lane == 31) c_cur[u * kSelWaves + wave] = 0u;
                            }
                            base_sl[u] = sl0;
                            mask_he[u] = hm | (em << 4);
                        }
                        lds_barrier();
                        uint32_t off_he[kVecU], tot_he[kVecU];
                        sel_scan4_waves(c_cur, lane, wave, off_he, tot_he);
                        if ((tot_he[0] | tot_he[1] | tot_he[2] | tot_he[3]) != 0u) {
                            uint32_t run_h = n_h, run_e = n_e;
#pragma unroll
                            for (int u = 0; u < kVecU; ++u) {
                                const uint32_t mhe = mask_he[u];
                                if (mhe != 0u) {
                                    const uint32_t hm = mhe & 15u, em = mhe >> 4;
                                    uint32_t cur_h = run_h + (off_he[u] & 0xFFFFu) + (pre_he[u] & 0xFFFFu);
                                    uint32_t cur_e = run_e + (off_he[u] >> 16) + (pre_he[u] >> 16);
                                    const int32_t sl0 = base_sl[u];
#pragma unroll
                                    for (int j = 0; j < 4; ++j) {
                                        if ((hm >> j) & 1u) {
                                            dsa_stg_i32(ou + cur_h, sl0 + j);
                                            ++cur_h;
                                        } else if ((em >> j) & 1u) {
                                            sh_buf[cur_e]  = (cur_h << 20) | (kk[u][j] & p2_lo_mask);
                                            eq_slot[cur_e] = sl0 + j;
                                            ++cur_e;
                                        }
                                    }
                                }
                                run_h += tot_he[u] & 0xFFFFu;
                                run_e += tot_he[u] >> 16;
                            }
                            n_h = run_h;
                            n_e = run_e;
                        }
                    };

                    /* Software-pipeline full 4096-token chunks so the next chunk's float4 loads
                     * overlap the current chunk's threshold filter, lds_barrier(), and scatter. */
                    if (kStep <= n4) {
                        dsa_f4 vv_cur[kVecU];
#pragma unroll
                        for (int u = 0; u < kVecU; ++u)
                            vv_cur[u] = dsa_ldg_f4(sc4 + u * kSelThreads + t);
                        for (; g0 + kStep <= n4; g0 += kStep, slot ^= 1) {
                            if (n_h == p2_gt && n_e == p2_eq) break;
                            const bool has_nxt = (g0 + 2 * kStep <= n4);
                            dsa_f4 vv_nxt[kVecU];
                            if (has_nxt) {
#pragma unroll
                                for (int u = 0; u < kVecU; ++u)
                                    vv_nxt[u] = dsa_ldg_f4(sc4 + g0 + kStep + u * kSelThreads + t);
                            }
                            sched_barrier();
                            process_vec4_chunk(g0, vv_cur, false);
                            if (has_nxt) {
#pragma unroll
                                for (int u = 0; u < kVecU; ++u) vv_cur[u] = vv_nxt[u];
                            }
                        }
                    }
                    if (g0 < n4 && !(n_h == p2_gt && n_e == p2_eq)) {
                        dsa_f4 vv_rem[kVecU];
#pragma unroll
                        for (int u = 0; u < kVecU; ++u) {
                            const int g = g0 + u * kSelThreads + t;
                            vv_rem[u] = (g < n4)
                                ? dsa_ldg_f4(sc4 + g)
                                : dsa_f4{ -INFINITY, -INFINITY, -INFINITY, -INFINITY };
                        }
                        process_vec4_chunk(g0, vv_rem, true);
                    }
                    const int tail0 = n4 << 2;
                    if (tail0 < rem_end && (n_h < p2_gt || n_e < p2_eq)) {
                        const int b = tail0 + t;
                        const uint32_t k = (b < rem_end) ? key_at(b) : 0u;
                        const bool hi = (k != 0u) && ((k >> p2_shift) > p2_T);
                        const bool eq = (k != 0u) && ((k >> p2_shift) == p2_T);
                        const uint32_t mh = (uint32_t)__ballot(hi), me = (uint32_t)__ballot(eq);
                        if (wave == 0) {
                            const uint32_t rh = (uint32_t)__popc(mh & below);
                            const uint32_t re = (uint32_t)__popc(me & below);
                            if (hi) dsa_stg_i32(ou + n_h + rh, slot_at(b));
                            if (eq) {
                                const uint32_t idx = n_e + re;
                                sh_buf[idx]  = ((n_h + rh) << 20) | (k & p2_lo_mask);
                                eq_slot[idx] = slot_at(b);
                            }
                        }
                        lds_barrier();
                    }
                } else {
                    int slot = 0;
                    for (int b0 = 0; b0 < rem_end; b0 += kSelThreads * kSel2U, slot ^= 1) {
                        if (n_h == p2_gt && n_e == p2_eq) break;
                        uint32_t kk[kSel2U];
#pragma unroll
                        for (int u = 0; u < kSel2U; ++u) {
                            const int b = b0 + u * kSelThreads + t;
                            kk[u] = (b < rem_end) ? key_at(b) : 0u;
                        }
                        uint32_t mh[kSel2U], me[kSel2U];
                        uint32_t* c_cur = cnt_he[slot];
#pragma unroll
                        for (int u = 0; u < kSel2U; ++u) {
                            const uint32_t k = kk[u];
                            const bool hi = (k != 0u) && ((k >> 20) > p2_T);
                            const bool eq = (k != 0u) && ((k >> 20) == p2_T);
                            mh[u] = (uint32_t)__ballot(hi);
                            me[u] = (uint32_t)__ballot(eq);
                            if (lane == 0)
                                c_cur[u * kSelWaves + wave] =
                                    (uint32_t)__popc(mh[u]) | ((uint32_t)__popc(me[u]) << 16);
                        }
                        lds_barrier();
                        uint32_t run_h = n_h, run_e = n_e;
#pragma unroll
                        for (int u = 0; u < kSel2U; ++u) {
                            uint32_t off_he = 0u, tot_he = 0u;
#pragma unroll
                            for (int w = 0; w < kSelWaves; ++w) {
                                const uint32_t c = c_cur[u * kSelWaves + w];
                                if (w < wave) off_he += c;
                                tot_he += c;
                            }
                            const uint32_t rh = (off_he & 0xFFFFu) + (uint32_t)__popc(mh[u] & below);
                            const uint32_t re = (off_he >> 16) + (uint32_t)__popc(me[u] & below);
                            const int b = b0 + u * kSelThreads + t;
                            const uint32_t k = kk[u];
                            const bool hi = (k != 0u) && ((k >> 20) > p2_T);
                            const bool eq = (k != 0u) && ((k >> 20) == p2_T);
                            if (hi) dsa_stg_i32(ou + run_h + rh, slot_at(b));
                            if (eq) {
                                const uint32_t idx = run_e + re;
                                sh_buf[idx] = ((run_h + rh) << 20) | (k & 0xFFFFFu);
                                eq_slot[idx] = slot_at(b);
                            }
                            run_h += tot_he & 0xFFFFu;
                            run_e += tot_he >> 16;
                        }
                        n_h = run_h;
                        n_e = run_e;
                    }
                }

                /* Resolve exact lower threshold T_lo and tie count need_eq inside LDS. */
                const int shift_start = (p2_shift == 8) ? 0 : 16;
                uint32_t fixed_lo = 0u, want_lo = p2_need;
                for (int shift = shift_start; shift >= 0; shift -= 8) {
                    hist8[t] = 0u;
                    lds_barrier();
                    const uint32_t mask = (shift == shift_start)
                        ? 0u
                        : ((0xFFFFFu << (shift + 8)) & 0xFFFFFu);
                    for (uint32_t i = (uint32_t)t; i < p2_eq; i += kSelThreads) {
                        const uint32_t lo = sh_buf[i] & 0xFFFFFu;
                        if ((lo & mask) == fixed_lo)
                            atomicAdd(&hist8[(lo >> shift) & 255u], 1u);
                    }
                    lds_barrier();
                    sel_bin_suffix(hist8, suf8, wsum);
                    const uint32_t after = (t + 1 < kSelBins) ? suf8[t + 1] : 0u;
                    if (suf8[t] >= want_lo && after < want_lo) {
                        sh_T    = fixed_lo | ((uint32_t)t << shift);
                        sh_need = want_lo - after;
                    }
                    lds_barrier();
                    fixed_lo = (uint32_t)__builtin_amdgcn_readfirstlane((int)sh_T);
                    want_lo  = (uint32_t)__builtin_amdgcn_readfirstlane((int)sh_need);
                }
                const uint32_t T_lo    = fixed_lo;
                const uint32_t need_eq = want_lo;

                /* Compact EQ_GT (lo > T_lo) in-place in LDS and emit EQ_EQ (lo == T_lo) directly to
                 * ou[topk - need_eq .. topk) in ascending token order. */
                uint32_t n_eq_gt = 0u, n_eq_eq = 0u;
                for (uint32_t i0 = 0u; i0 < p2_eq; i0 += kSelThreads) {
                    const uint32_t i    = i0 + (uint32_t)t;
                    const uint32_t pack = i < p2_eq ? sh_buf[i] : 0u;
                    const int32_t  sl   = i < p2_eq ? eq_slot[i] : -1;
                    const uint32_t lo   = pack & 0xFFFFFu;
                    const uint32_t gb   = pack >> 20;
                    const bool is_gt    = i < p2_eq && lo > T_lo;
                    const bool is_eq    = i < p2_eq && lo == T_lo;
                    const uint32_t mg = (uint32_t)__ballot(is_gt), me = (uint32_t)__ballot(is_eq);
                    const uint32_t rg = (uint32_t)__popc(mg & below);
                    const uint32_t re = (uint32_t)__popc(me & below);
                    if (lane == 0) {
                        cnt_he[0][wave] = (uint32_t)__popc(mg);
                        cnt_he[1][wave] = (uint32_t)__popc(me);
                    }
                    lds_barrier();
                    uint32_t before_g = 0u, tot_g = 0u, before_e = 0u, tot_e = 0u;
                    sel_counts_before(cnt_he[0], lane, wave, &before_g, &tot_g);
                    sel_counts_before(cnt_he[1], lane, wave, &before_e, &tot_e);
                    if (is_gt) {
                        const uint32_t q = n_eq_gt + before_g + rg;
                        sh_buf[q]  = gb;
                        eq_slot[q] = sl;
                    }
                    if (is_eq) {
                        const uint32_t rnk = n_eq_eq + before_e + re;
                        if (rnk < need_eq) dsa_stg_i32(ou + (uint32_t)topk - need_eq + rnk, sl);
                    }
                    lds_barrier();
                    n_eq_gt += tot_g;
                    n_eq_eq += tot_e;
                }

                /* Merge GT (ou[0..p2_gt)) and EQ_GT (eq_slot[0..n_eq_gt)) into ascending token order. */
                if (n_eq_gt > 0u) {
                    if (p2_gt > 0u) {
                        __syncthreads();
                        int32_t  my_gt[16];
                        uint32_t my_dst[16];
#pragma unroll
                        for (int u = 0; u < 16; ++u) {
                            const uint32_t idx = (uint32_t)t + (uint32_t)u * kSelThreads;
                            if (idx < p2_gt) {
                                my_gt[u] = dsa_ldg_i32(ou + idx);
                                uint32_t lo_b = 0u, hi_b = n_eq_gt;
                                while (lo_b < hi_b) {
                                    const uint32_t mid = (lo_b + hi_b) >> 1;
                                    if (sh_buf[mid] <= idx) lo_b = mid + 1u;
                                    else hi_b = mid;
                                }
                                my_dst[u] = idx + lo_b;
                            }
                        }
                        __syncthreads();
#pragma unroll
                        for (int u = 0; u < 16; ++u) {
                            const uint32_t idx = (uint32_t)t + (uint32_t)u * kSelThreads;
                            if (idx < p2_gt) dsa_stg_i32(ou + my_dst[u], my_gt[u]);
                        }
                    }
                    for (uint32_t q = (uint32_t)t; q < n_eq_gt; q += kSelThreads)
                        dsa_stg_i32(ou + sh_buf[q] + q, eq_slot[q]);
                }
                sh_out0 = (uint32_t)topk;
            } else {
                /* Exact non-vec4 fallback when the T_hi bin exceeds kSelCandCap or topk > kSel12Bins:
                 * 4-pass 8-bit radix followed by batched compaction. */
                const SelKarg Sw = sel_karg();
                int32_t* const ou = Sw->slots + (size_t)m * Sw->o_ld;
                uint32_t fixed = 0u, want = (uint32_t)topk;
                for (int shift = 24; shift >= 0; shift -= 8) {
                    hist8[t] = 0u;
                    lds_barrier();
                    const uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
                    for (int b0 = t; b0 < rem_end; b0 += kSelThreads * kSel2U) {
                        uint32_t kk[kSel2U];
#pragma unroll
                        for (int u = 0; u < kSel2U; ++u) {
                            const int b = b0 + u * kSelThreads;
                            kk[u] = (b < rem_end) ? key_at(b) : 0u;
                        }
#pragma unroll
                        for (int u = 0; u < kSel2U; ++u)
                            if (kk[u] != 0u && (kk[u] & mask) == (fixed & mask))
                                atomicAdd(&hist8[(kk[u] >> shift) & 255u], 1u);
                    }
                    lds_barrier();
                    sel_bin_suffix(hist8, suf8, wsum);
                    if (t == 0) { sh_T = fixed; sh_need = want - suf8[0]; }
                    lds_barrier();
                    {
                        const uint32_t after = (t + 1 < kSelBins) ? suf8[t + 1] : 0u;
                        if (suf8[t] >= want && after < want) {
                            sh_T    = fixed | ((uint32_t)t << shift);
                            sh_need = want - after;
                        }
                    }
                    lds_barrier();
                    const bool every = (shift == 24) && (suf8[0] <= want);
                    fixed = every ? 0u : sh_T;
                    want  = sh_need;
                    if (every) break;
                }
                const uint32_t T = fixed, need = want;

                uint32_t n_h = 0u, n_e = 0u;
                int slot = 0;
                for (int b0 = 0; b0 < rem_end; b0 += kSelThreads * kSel2U, slot ^= 1) {
                    uint32_t kk[kSel2U];
#pragma unroll
                    for (int u = 0; u < kSel2U; ++u) {
                        const int b = b0 + u * kSelThreads + t;
                        kk[u] = (b < rem_end) ? key_at(b) : 0u;
                    }
                    uint32_t mh[kSel2U], me[kSel2U];
                    uint32_t* c_cur = cnt_he[slot];
#pragma unroll
                    for (int u = 0; u < kSel2U; ++u) {
                        const bool hi = (kk[u] != 0u) && (kk[u] > T);
                        const bool eq = (kk[u] != 0u) && (kk[u] == T);
                        mh[u] = (uint32_t)__ballot(hi);
                        me[u] = (uint32_t)__ballot(eq);
                        if (lane == 0)
                            c_cur[u * kSelWaves + wave] =
                                (uint32_t)__popc(mh[u]) | ((uint32_t)__popc(me[u]) << 16);
                    }
                    lds_barrier();
                    uint32_t run_h = n_h, run_e = n_e;
#pragma unroll
                    for (int u = 0; u < kSel2U; ++u) {
                        uint32_t off_he = 0u, tot_he = 0u;
#pragma unroll
                        for (int w = 0; w < kSelWaves; ++w) {
                            const uint32_t c = c_cur[u * kSelWaves + w];
                            if (w < wave) off_he += c;
                            tot_he += c;
                        }
                        const uint32_t rh = (off_he & 0xFFFFu) + (uint32_t)__popc(mh[u] & below);
                        const uint32_t re = (off_he >> 16) + (uint32_t)__popc(me[u] & below);
                        const int b = b0 + u * kSelThreads + t;
                        const bool hi = (kk[u] != 0u) && (kk[u] > T);
                        const bool eq = (kk[u] != 0u) && (kk[u] == T);
                        if (hi && run_h + rh < (uint32_t)topk)
                            dsa_stg_i32(ou + run_h + rh, slot_at(b));
                        if (eq && run_e + re < need)
                            dsa_stg_i32(ou + (uint32_t)topk - need + run_e + re, slot_at(b));
                        run_h += tot_he & 0xFFFFu;
                        run_e += tot_he >> 16;
                    }
                    n_h = run_h;
                    n_e = run_e;
                }
                sh_out0 = (T != 0u) ? (uint32_t)topk : n_h;
            }
        }
    }

    /* The window: as dsa_token_select_kernel, appended after the selected slots. */
    const SelKarg Se = sel_karg();
    int32_t* const ou = Se->slots + (size_t)m * Se->o_ld;
    uint32_t wbase = sh_out0;
    for (int b0 = win_lo; b0 < win_hi; b0 += kSelThreads) {
        const int b = b0 + t;
        int32_t sl = -1;
        if (b < win_hi) sl = slot_at(b);
        const bool valid = (b < win_hi) && (sl >= 0);
        const uint32_t mv = (uint32_t)__ballot(valid);
        const uint32_t rv = (uint32_t)__popc(mv & below);
        if (lane == 0) wsum[wave] = (uint32_t)__popc(mv);
        lds_barrier();
        uint32_t before_v = 0u, tot_v = 0u;
        sel_counts_before(wsum, lane, wave, &before_v, &tot_v);
        if (valid) dsa_stg_i32(ou + wbase + before_v + rv, sl);
        lds_barrier();
        wbase += tot_v;
    }

    const uint32_t total_out = wbase;
    const int out_cap = topk + Se->win;
    {
        int i0 = (int)total_out;
        if (i0 < out_cap) {
            if (((uintptr_t)(ou + i0) & 15u) != 0u) {
                const int al = min(out_cap, i0 + (int)((16u - ((uintptr_t)(ou + i0) & 15u)) >> 2));
                if (i0 + t < al) dsa_stg_i32(ou + i0 + t, -1);
                i0 = al;
            }
            const int n4 = (out_cap - i0) >> 2;
            if (n4 > 0) {
                dsa_i4* ou4 = reinterpret_cast<dsa_i4*>(ou + i0);
                const dsa_i4 neg1 = { -1, -1, -1, -1 };
                for (int g = t; g < n4; g += kSelThreads) dsa_stg_i4(ou4 + g, neg1);
            }
            const int tail = i0 + (n4 << 2) + t;
            if (tail < out_cap) dsa_stg_i32(ou + tail, -1);
        }
    }
    if (t == 0) dsa_stg_i32(Se->length + (long)m * Se->len_s, (int32_t)total_out);
}

template <class CH>
__global__ __launch_bounds__(kSelThreads) void dsa_token_select_batched_kernel(TokenSelectArgs a) {
    if (CH::on) r4d_chain_wait();
    (void)a;
    dsa_token_select_batched_body();
    if (CH::on) r4d_chain_done();
}

/* ====================================================================== dsa_token_select, 1-pass */

/* Single-pass sample-filter-resolve top-2048 selection (win == 0, bs == 16, 16B-aligned scores):
 * uses 512 threads (16 waves = 8 waves/SIMD at 1 WG/CU) and 58.1 KiB LDS (6144 candidate cap).
 * Phase A samples 4096 evenly-spaced tokens (16 KiB = 2.4% of a 168K row) into 8 VGPRs/thread
 * and resolves a conservative threshold T_safe targeting sqrt(2048 * 6144) ~ 3547 candidates.
 * Phase B streams float4 scores ONCE with zero in-loop barriers, zero per-element LDS atomics,
 * and zero page-table lookups (when all_pg_ok), compacting passing (key, tok) pairs into LDS via
 * one wave-aggregated atomicAdd per 512 tokens. Phase C resolves the exact 32-bit threshold T*
 * and tie-break in LDS, sorts the 2048 winners by ascending token index (hi first, then eq via
 * bit-31 tag) with a pure-DPP/LDS bitonic sort, and writes coalesced slots. Rows that fall outside
 * [2048, 6144] candidates or have heavy threshold ties fall back in-kernel to exact histogram
 * selection, guaranteeing slot-for-slot identity with ref_dsa_token_select on every input. */
constexpr int kSel1Threads = 512;
constexpr int kSel1Waves   = kSel1Threads / kSelWave;
constexpr int kSel1CandCap = 6144;
constexpr int kSel1MinCols = 12288;

__device__ __forceinline__ bool sel1_key_f32(uint32_t k, float* out_f) {
    if (k >= 0x80800000u && k <= 0xFF7FFFFFu) {
        *out_f = __uint_as_float(k ^ 0x80000000u);
        return true;
    }
    if (k == 0x80000000u) {
        *out_f = 0.0f;
        return true;
    }
    if (k >= 0x00800000u && k <= 0x7F7FFFFFu) {
        *out_f = __uint_as_float(~k);
        return true;
    }
    *out_f = -INFINITY;
    return false;
}

__device__ __forceinline__ void sel1_wave_scan(const uint32_t* wsum, int lane, int wave,
                                               uint32_t* before, uint32_t* total) {
    const uint32_t c = (lane < kSel1Waves) ? wsum[lane] : 0u;
    uint32_t s = c;
    s += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)s, 0x111, 0xF, 0xF, true);
    s += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)s, 0x112, 0xF, 0xF, true);
    s += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)s, 0x114, 0xF, 0xF, true);
    s += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)s, 0x118, 0xF, 0xF, true);
    const int w = __builtin_amdgcn_readfirstlane(wave);
    *before = (uint32_t)__builtin_amdgcn_readlane((int)(s - c), w);
    *total  = (uint32_t)__builtin_amdgcn_readlane((int)s, kSel1Waves - 1);
}

__device__ __forceinline__ void sel1_suffix4096(
    const uint32_t* sh_buf, uint32_t* wsum, uint32_t want, int t, int lane, int wave,
    bool allow_all_valid, uint32_t* sh_all_valid, uint32_t* sh_bin, uint32_t* sh_need,
    uint32_t* sh_cnt, uint32_t* sh_gt) {
    const uint4* h4 = reinterpret_cast<const uint4*>(sh_buf + t * 8);
    const uint4 v0 = h4[0], v1 = h4[1];
    const uint32_t blk_sum = (v0.x + v0.y) + (v0.z + v0.w) + (v1.x + v1.y) + (v1.z + v1.w);
    const uint32_t w_suf = r4d_wave_suffix_u32(blk_sum, lane);
    if (lane == 0) wsum[wave] = w_suf;
    lds_barrier();
    const uint32_t wc = (lane < kSel1Waves) ? wsum[lane] : 0u;
    uint32_t ws = wc;
    ws += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)ws, 0x101, 0xF, 0xF, true);
    ws += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)ws, 0x102, 0xF, 0xF, true);
    ws += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)ws, 0x104, 0xF, 0xF, true);
    ws += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)ws, 0x108, 0xF, 0xF, true);
    const uint32_t above_waves =
        (uint32_t)__builtin_amdgcn_readlane((int)(ws - wc), __builtin_amdgcn_readfirstlane(wave));
    const uint32_t blk_suf_inc   = w_suf + above_waves;
    const uint32_t blk_suf_after = blk_suf_inc - blk_sum;
    if (t == 0) {
        *sh_all_valid = (allow_all_valid && blk_suf_inc <= want) ? 1u : 0u;
        *sh_bin       = 0u;
        *sh_need      = 0u;
        *sh_cnt       = 0u;
        *sh_gt        = 0u;
    }
    lds_barrier();
    if (!__builtin_amdgcn_readfirstlane((int)*sh_all_valid) &&
        blk_suf_inc >= want && blk_suf_after < want) {
        uint32_t running = blk_suf_after;
        for (int j = 7; j >= 0; --j) {
            const uint32_t c = sh_buf[t * 8 + j];
            if (running + c >= want) {
                *sh_bin  = (uint32_t)(t * 8 + j);
                *sh_need = want - running;
                *sh_cnt  = c;
                *sh_gt   = running;
                break;
            }
            running += c;
        }
    }
    lds_barrier();
}

template <int J>
__device__ __forceinline__ void sel1_bitonic_dpp(uint32_t& x, bool asc, int lane) {
    const uint32_t p  = r4d_xor_lane_u32<J>(x);
    const bool hi_s   = ((lane & J) != 0);
    const uint32_t lo = min(x, p), hi = max(x, p);
    x = (hi_s == asc) ? hi : lo;
}

__device__ __forceinline__ void sel1_bitonic_pair(uint32_t& x, uint32_t& y, bool asc) {
    const uint32_t lo = min(x, y), hi = max(x, y);
    x = asc ? lo : hi;
    y = asc ? hi : lo;
}

__device__ __forceinline__ void sel1_bitonic_sub32(uint32_t& x, bool asc, int lane) {
    sel1_bitonic_dpp<16>(x, asc, lane);
    sel1_bitonic_dpp<8>(x, asc, lane);
    sel1_bitonic_dpp<4>(x, asc, lane);
    sel1_bitonic_dpp<2>(x, asc, lane);
    sel1_bitonic_dpp<1>(x, asc, lane);
}

__device__ __forceinline__ void sel1_bitonic_sub128(uint32_t (&v)[4], bool asc, int lane) {
    sel1_bitonic_pair(v[0], v[2], asc);
    sel1_bitonic_pair(v[1], v[3], asc);
    sel1_bitonic_pair(v[0], v[1], asc);
    sel1_bitonic_pair(v[2], v[3], asc);
#pragma unroll
    for (int r = 0; r < 4; ++r) sel1_bitonic_sub32(v[r], asc, lane);
}

__device__ __forceinline__ void dsa_token_select_1pass_body() {
    struct Sel1Lds {
        union {
            struct {
                uint32_t key[kSel1CandCap];
                uint32_t tok[kSel1CandCap];
                uint32_t out[2048];
            } p1;
            struct {
                uint32_t sh_buf[kSel12Bins];
                uint32_t pad[kSel1CandCap * 2 + 2048 - kSel12Bins];
            } fb;
        };
        uint32_t hist8[kSelBins];
        uint32_t suf8[kSelBins];
        uint32_t wsum[kSel1Waves];
        uint32_t sh_n_cand, sh_T, sh_need, sh_eq_cnt, sh_gt_cnt, sh_all_valid, sh_zero_cnt;
        int      sh_seq;
    };
    static_assert(sizeof(Sel1Lds) <= 65536, "Sel1Lds exceeds 64 KiB max LDS per workgroup");
    __shared__ __align__(16) Sel1Lds lds;

    const int m    = (int)blockIdx.x;
    const int t    = (int)threadIdx.x;
    const int lane = t & 31;
    const int wave = __builtin_amdgcn_readfirstlane(t >> 5);
    const uint32_t below = (1u << lane) - 1u;

    int            rem_end;
    long           bt_cs;
    const float*   sc;
    const int32_t* tb;
    {
        const SelKarg S0 = sel_karg();
        if (m >= S0->M) return;
        if (t == 0) lds.sh_seq = -1;
        lds_barrier();
        const int nseq = S0->nseq;
        const int32_t* const cu_p = S0->cu;
        const long cu_s = S0->cu_s;
        for (int i = t; i < nseq; i += kSel1Threads)
            if (m >= dsa_ldg_i32(cu_p + (long)i * cu_s) &&
                m < dsa_ldg_i32(cu_p + (long)(i + 1) * cu_s))
                lds.sh_seq = i;
        lds_barrier();

        const int seq = __builtin_amdgcn_readfirstlane(lds.sh_seq);
        const int p   = (seq >= 0)
            ? __builtin_amdgcn_readfirstlane(dsa_ldg_i32(S0->pos + (long)m * S0->pos_s))
            : -1;
        if (seq < 0 || p < 0) {
            int32_t* const ou = S0->slots + (size_t)m * S0->o_ld;
            for (int i = t; i < 2048; i += kSel1Threads) dsa_stg_i32(ou + i, -1);
            if (t == 0) dsa_stg_i32(S0->length + (long)m * S0->len_s, 0);
            return;
        }
        bt_cs = S0->bt_cs;
        const int max_tok = S0->nb * 16;
        rem_end = min(p + 1, min(S0->s_cols, max_tok));
        sc = S0->scores + (size_t)m * S0->s_ld;
        tb = S0->bt + (size_t)seq * S0->bt_rs;
    }

    auto slot_at = [&](int tok) __attribute__((always_inline)) -> int32_t {
        const int32_t pg = dsa_ldg_i32(tb + (long)(tok >> 4) * bt_cs);
        return (pg >= 0) ? (int32_t)((pg << 4) | (tok & 15)) : -1;
    };

    /* Check once whether all live page-table entries are valid so streaming passes skip tb loads. */
    bool all_pg_ok = false;
    {
        const int n_blks = (rem_end + 15) >> 4;
        uint32_t any_neg = 0u;
        if (bt_cs == 1 && (((uintptr_t)tb & 15u) == 0u)) {
            const int n_b4 = n_blks >> 2;
            const dsa_i4* tb4 = reinterpret_cast<const dsa_i4*>(tb);
            for (int i = t; i < n_b4; i += kSel1Threads) {
                const dsa_i4 v = dsa_ldg_i4(tb4 + i);
                any_neg |= (uint32_t)(v[0] | v[1] | v[2] | v[3]);
            }
            const int tail = (n_b4 << 2) + t;
            if (tail < n_blks) any_neg |= (uint32_t)dsa_ldg_i32(tb + tail);
        } else {
            for (int i = t; i < n_blks; i += kSel1Threads)
                any_neg |= (uint32_t)dsa_ldg_i32(tb + (long)i * bt_cs);
        }
        const uint32_t wneg = (uint32_t)__ballot((any_neg & 0x80000000u) != 0u);
        if (lane == 0) lds.wsum[wave] = wneg;
        lds_barrier();
        uint32_t neg_or = 0u;
#pragma unroll
        for (int w = 0; w < kSel1Waves; ++w) neg_or |= lds.wsum[w];
        all_pg_ok = (__builtin_amdgcn_readfirstlane((int)neg_or) == 0);
    }

    const dsa_f4* const sc4 = reinterpret_cast<const dsa_f4*>(sc);
    const int n4 = rem_end >> 2;

    auto emit_all_and_return = [&]() __attribute__((always_inline)) {
        const SelKarg Sw = sel_karg();
        int32_t* const ou = Sw->slots + (size_t)m * Sw->o_ld;
        uint32_t n_h = 0u;
        for (int g0 = 0; g0 < n4; g0 += kSel1Threads) {
            const int g = g0 + t;
            uint32_t hm = 0u;
            int32_t sl0 = -1;
            if (g < n4) {
                const dsa_f4 v = dsa_ldg_f4(sc4 + g);
                const int32_t pg = dsa_ldg_i32(tb + (long)(g >> 2) * bt_cs);
                if (all_pg_ok || pg >= 0) {
                    sl0 = (pg << 4) | ((g & 3) << 2);
                    hm = (dsa_key_from_f32(v[0]) != 0u ? 1u : 0u) |
                         (dsa_key_from_f32(v[1]) != 0u ? 2u : 0u) |
                         (dsa_key_from_f32(v[2]) != 0u ? 4u : 0u) |
                         (dsa_key_from_f32(v[3]) != 0u ? 8u : 0u);
                }
            }
            const uint32_t ch = (uint32_t)__builtin_popcount(hm);
            const uint32_t ih = r4d_wave_prefix_u32(ch, lane);
            if (lane == 31) lds.wsum[wave] = ih;
            lds_barrier();
            uint32_t before_h = 0u, tot_h = 0u;
            sel1_wave_scan(lds.wsum, lane, wave, &before_h, &tot_h);
            if (hm != 0u) {
                uint32_t cur = n_h + before_h + (ih - ch);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if ((hm >> j) & 1u) {
                        if (cur < 2048u) dsa_stg_i32(ou + cur, sl0 + j);
                        ++cur;
                    }
                }
            }
            n_h += tot_h;
            lds_barrier();
        }
        const int tail0 = n4 << 2;
        if (tail0 < rem_end) {
            if (wave == 0) {
                const int b = tail0 + lane;
                int32_t sl = -1;
                uint32_t k = 0u;
                if (b < rem_end) {
                    sl = slot_at(b);
                    k  = dsa_keyof(dsa_ldg_f32(sc + b), sl);
                }
                const uint32_t mh = (uint32_t)__ballot(k != 0u);
                if (k != 0u) {
                    const uint32_t rh = (uint32_t)__popc(mh & below);
                    if (n_h + rh < 2048u) dsa_stg_i32(ou + n_h + rh, sl);
                }
                if (lane == 0) lds.wsum[0] = (uint32_t)__popc(mh);
            }
            lds_barrier();
            n_h += (uint32_t)__builtin_amdgcn_readfirstlane((int)lds.wsum[0]);
            lds_barrier();
        }
        const uint32_t total_out = min(n_h, 2048u);
        for (int i = (int)total_out + t; i < 2048; i += kSel1Threads) dsa_stg_i32(ou + i, -1);
        if (t == 0) dsa_stg_i32(Sw->length + (long)m * Sw->len_s, (int32_t)total_out);
    };

    if (rem_end <= 2048) {
        emit_all_and_return();
        return;
    }

    /* Barrier-free streaming collector: gathers all keys passing (k > thr_k) or (k >= thr_k)
     * into lds.p1.{key,tok}[0..kSel1CandCap) via one wave-aggregated atomicAdd per 512 tokens. */
    auto collect_1pass = [&](uint32_t thr_k, bool strict_k, bool use_f, float f_thr,
                             bool strict_f) __attribute__((always_inline)) -> uint32_t {
        if (t == 0) lds.sh_n_cand = 0u;
        lds_barrier();
        constexpr int kVecU = 4;
        constexpr int kStep = kSel1Threads * kVecU;
        auto filter_chunk = [&](int base_g0, const dsa_f4 (&vv)[kVecU], bool check_b)
            __attribute__((always_inline)) {
            bool mb[kVecU];
            bool any_mb = false;
#pragma unroll
            for (int u = 0; u < kVecU; ++u) {
                const int g = base_g0 + u * kSel1Threads + t;
                const float mx = fmaxf(fmaxf(vv[u][0], vv[u][1]), fmaxf(vv[u][2], vv[u][3]));
                const bool in_b = !check_b || (g < n4);
                mb[u] = in_b && (!use_f || (strict_f ? (mx > f_thr) : (mx >= f_thr)));
                any_mb = any_mb || mb[u];
            }
            if (__builtin_amdgcn_ballot_w32(any_mb) != 0u) {
                uint32_t ks[kVecU][4];
                uint32_t km[kVecU];
                uint32_t cnt = 0u;
#pragma unroll
                for (int u = 0; u < kVecU; ++u) {
                    uint32_t m_u = 0u;
                    if (mb[u]) {
                        const int g = base_g0 + u * kSel1Threads + t;
                        if (all_pg_ok || dsa_ldg_i32(tb + (long)(g >> 2) * bt_cs) >= 0) {
                            const uint32_t k0 = dsa_key_from_f32(vv[u][0]);
                            const uint32_t k1 = dsa_key_from_f32(vv[u][1]);
                            const uint32_t k2 = dsa_key_from_f32(vv[u][2]);
                            const uint32_t k3 = dsa_key_from_f32(vv[u][3]);
                            ks[u][0] = k0; ks[u][1] = k1; ks[u][2] = k2; ks[u][3] = k3;
                            if (strict_k) {
                                m_u = ((k0 > thr_k) ? 1u : 0u) | ((k1 > thr_k) ? 2u : 0u) |
                                      ((k2 > thr_k) ? 4u : 0u) | ((k3 > thr_k) ? 8u : 0u);
                            } else {
                                m_u = ((k0 >= thr_k) ? 1u : 0u) | ((k1 >= thr_k) ? 2u : 0u) |
                                      ((k2 >= thr_k) ? 4u : 0u) | ((k3 >= thr_k) ? 8u : 0u);
                            }
                        }
                    }
                    km[u] = m_u;
                    cnt += (uint32_t)__builtin_popcount(m_u);
                }
                const uint32_t inc   = r4d_wave_prefix_u32(cnt, lane);
                const uint32_t w_tot = (uint32_t)__builtin_amdgcn_readlane((int)inc, 31);
                if (w_tot != 0u) {
                    uint32_t w_base = 0u;
                    if (lane == 0) w_base = atomicAdd(&lds.sh_n_cand, w_tot);
                    w_base = (uint32_t)__builtin_amdgcn_readlane((int)w_base, 0);
                    if (cnt != 0u && w_base < (uint32_t)kSel1CandCap) {
                        uint32_t dst = w_base + (inc - cnt);
#pragma unroll
                        for (int u = 0; u < kVecU; ++u) {
                            const uint32_t m_u = km[u];
                            if (m_u != 0u) {
                                const uint32_t tok0 = (uint32_t)((base_g0 + u * kSel1Threads + t) << 2);
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    if (((m_u >> j) & 1u) && dst < (uint32_t)kSel1CandCap) {
                                        lds.p1.key[dst] = ks[u][j];
                                        lds.p1.tok[dst] = tok0 + (uint32_t)j;
                                        ++dst;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };
        int g0 = 0;
        if (kStep <= n4) {
            dsa_f4 vv_cur[kVecU];
#pragma unroll
            for (int u = 0; u < kVecU; ++u)
                vv_cur[u] = dsa_ldg_f4(sc4 + u * kSel1Threads + t);
            for (; g0 + 2 * kStep <= n4; g0 += kStep) {
                dsa_f4 vv_nxt[kVecU];
#pragma unroll
                for (int u = 0; u < kVecU; ++u)
                    vv_nxt[u] = dsa_ldg_f4(sc4 + g0 + kStep + u * kSel1Threads + t);
                sched_barrier();
                filter_chunk(g0, vv_cur, false);
#pragma unroll
                for (int u = 0; u < kVecU; ++u) vv_cur[u] = vv_nxt[u];
            }
            filter_chunk(g0, vv_cur, false);
            g0 += kStep;
        }
        if (g0 < n4) {
            dsa_f4 vv_rem[kVecU];
#pragma unroll
            for (int u = 0; u < kVecU; ++u) {
                const int g = g0 + u * kSel1Threads + t;
                vv_rem[u] = (g < n4)
                    ? dsa_ldg_f4(sc4 + g)
                    : dsa_f4{ -INFINITY, -INFINITY, -INFINITY, -INFINITY };
            }
            filter_chunk(g0, vv_rem, true);
        }
        const int tail0 = n4 << 2;
        if (tail0 < rem_end && wave == 0) {
            const int b = tail0 + lane;
            uint32_t k = 0u;
            if (b < rem_end && (all_pg_ok || dsa_ldg_i32(tb + (long)(b >> 4) * bt_cs) >= 0))
                k = dsa_key_from_f32(dsa_ldg_f32(sc + b));
            const bool pass = (k != 0u) && (strict_k ? (k > thr_k) : (k >= thr_k));
            const uint32_t mp = (uint32_t)__ballot(pass);
            const uint32_t w_tot = (uint32_t)__popc(mp);
            if (w_tot != 0u) {
                uint32_t w_base = 0u;
                if (lane == 0) w_base = atomicAdd(&lds.sh_n_cand, w_tot);
                w_base = (uint32_t)__builtin_amdgcn_readlane((int)w_base, 0);
                if (pass) {
                    const uint32_t dst = w_base + (uint32_t)__popc(mp & below);
                    if (dst < (uint32_t)kSel1CandCap) {
                        lds.p1.key[dst] = k;
                        lds.p1.tok[dst] = (uint32_t)b;
                    }
                }
            }
        }
        lds_barrier();
        return (uint32_t)__builtin_amdgcn_readfirstlane((int)lds.sh_n_cand);
    };

    /* Phase C: resolve exact top-2048 from lds.p1.{key,tok}[0..n_cand), sort winners by ascending
     * token index (hi before eq via bit-31 tag) with a 2048-element bitonic sort, and emit slots. */
    auto resolve_and_emit_p1 = [&](uint32_t n_cand) __attribute__((always_inline)) {
        uint32_t fixed = 0u, want = 2048u;
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (t < kSelBins) lds.hist8[t] = 0u;
            lds_barrier();
            const uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
            for (uint32_t i = (uint32_t)t; i < n_cand; i += kSel1Threads) {
                const uint32_t k = lds.p1.key[i];
                if ((k & mask) == fixed) atomicAdd(&lds.hist8[(k >> shift) & 255u], 1u);
            }
            lds_barrier();
            sel_bin_suffix(lds.hist8, lds.suf8, lds.wsum);
            if (t < kSelBins) {
                const uint32_t after = (t + 1 < kSelBins) ? lds.suf8[t + 1] : 0u;
                if (lds.suf8[t] >= want && after < want) {
                    lds.sh_T    = fixed | ((uint32_t)t << shift);
                    lds.sh_need = want - after;
                    if (shift == 0) lds.sh_eq_cnt = lds.hist8[t];
                }
            }
            lds_barrier();
            fixed = (uint32_t)__builtin_amdgcn_readfirstlane((int)lds.sh_T);
            want  = (uint32_t)__builtin_amdgcn_readfirstlane((int)lds.sh_need);
        }
        const uint32_t T_star    = fixed;
        const uint32_t need_star = want;
        const uint32_t eq_tot    = (uint32_t)__builtin_amdgcn_readfirstlane((int)lds.sh_eq_cnt);

        /* When multiple candidates tie at T_star, find the need_star-th smallest token index
         * by selecting the need_star-th largest bitwise-inverted token index (~tok). */
        uint32_t tok_thr = 0xFFFFFFFFu;
        if (eq_tot > need_star) {
            uint32_t fix_t = 0u, want_t = need_star;
            for (int shift = 24; shift >= 0; shift -= 8) {
                if (t < kSelBins) lds.hist8[t] = 0u;
                lds_barrier();
                const uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
                for (uint32_t i = (uint32_t)t; i < n_cand; i += kSel1Threads) {
                    if (lds.p1.key[i] == T_star) {
                        const uint32_t inv_tok = ~lds.p1.tok[i];
                        if ((inv_tok & mask) == fix_t)
                            atomicAdd(&lds.hist8[(inv_tok >> shift) & 255u], 1u);
                    }
                }
                lds_barrier();
                sel_bin_suffix(lds.hist8, lds.suf8, lds.wsum);
                if (t < kSelBins) {
                    const uint32_t after = (t + 1 < kSelBins) ? lds.suf8[t + 1] : 0u;
                    if (lds.suf8[t] >= want_t && after < want_t) {
                        lds.sh_T    = fix_t | ((uint32_t)t << shift);
                        lds.sh_need = want_t - after;
                    }
                }
                lds_barrier();
                fix_t  = (uint32_t)__builtin_amdgcn_readfirstlane((int)lds.sh_T);
                want_t = (uint32_t)__builtin_amdgcn_readfirstlane((int)lds.sh_need);
            }
            tok_thr = ~fix_t;
        }

        if (t == 0) lds.sh_n_cand = 0u;
        lds_barrier();
        for (uint32_t i0 = 0u; i0 < n_cand; i0 += kSel1Threads) {
            const uint32_t i = i0 + (uint32_t)t;
            bool take_hi = false, take_eq = false;
            uint32_t tok_i = 0u;
            if (i < n_cand) {
                const uint32_t k = lds.p1.key[i];
                tok_i   = lds.p1.tok[i];
                take_hi = (k > T_star);
                take_eq = (k == T_star) && (tok_i <= tok_thr);
            }
            const bool take = take_hi || take_eq;
            const uint32_t mt    = (uint32_t)__ballot(take);
            const uint32_t w_tot = (uint32_t)__popc(mt);
            if (w_tot != 0u) {
                uint32_t w_base = 0u;
                if (lane == 0) w_base = atomicAdd(&lds.sh_n_cand, w_tot);
                w_base = (uint32_t)__builtin_amdgcn_readlane((int)w_base, 0);
                if (take) {
                    const uint32_t dst = w_base + (uint32_t)__popc(mt & below);
                    if (dst < 2048u) lds.p1.out[dst] = take_eq ? (0x80000000u | tok_i) : tok_i;
                }
            }
        }
        lds_barrier();

        /* 2048-element ascending bitonic sort across 16 waves (128 elements/wave, 4/lane). */
        const int wbase = wave * 128;
        uint32_t v[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) v[r] = lds.p1.out[wbase + r * 32 + lane];
        /* k = 2, 4, 8, 16, 32, 64, 128 completely in registers via pure DPP. */
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            sel1_bitonic_dpp<1>(v[r], (lane & 2) == 0, lane);
            sel1_bitonic_dpp<2>(v[r], (lane & 4) == 0, lane);
            sel1_bitonic_dpp<1>(v[r], (lane & 4) == 0, lane);
            sel1_bitonic_dpp<4>(v[r], (lane & 8) == 0, lane);
            sel1_bitonic_dpp<2>(v[r], (lane & 8) == 0, lane);
            sel1_bitonic_dpp<1>(v[r], (lane & 8) == 0, lane);
            sel1_bitonic_dpp<8>(v[r], (lane & 16) == 0, lane);
            sel1_bitonic_dpp<4>(v[r], (lane & 16) == 0, lane);
            sel1_bitonic_dpp<2>(v[r], (lane & 16) == 0, lane);
            sel1_bitonic_dpp<1>(v[r], (lane & 16) == 0, lane);
            sel1_bitonic_sub32(v[r], (r & 1) == 0, lane);
        }
        sel1_bitonic_pair(v[0], v[1], true);
        sel1_bitonic_pair(v[2], v[3], false);
        sel1_bitonic_sub32(v[0], true, lane);
        sel1_bitonic_sub32(v[1], true, lane);
        sel1_bitonic_sub32(v[2], false, lane);
        sel1_bitonic_sub32(v[3], false, lane);
        sel1_bitonic_sub128(v, (wave & 1) == 0, lane);
#pragma unroll
        for (int r = 0; r < 4; ++r) lds.p1.out[wbase + r * 32 + lane] = v[r];
        lds_barrier();

        auto lds_cmp_swap = [&](int p, int k, int j) __attribute__((always_inline)) {
            const int ix = ((p & ~(j - 1)) << 1) | (p & (j - 1));
            const int iy = ix | j;
            const bool asc = ((ix & k) == 0);
            const uint32_t vx = lds.p1.out[ix], vy = lds.p1.out[iy];
            const uint32_t lo = min(vx, vy), hi = max(vx, vy);
            lds.p1.out[ix] = asc ? lo : hi;
            lds.p1.out[iy] = asc ? hi : lo;
        };
        for (int k = 256; k <= 2048; k <<= 1) {
            for (int j = k >> 1; j >= 128; j >>= 1) {
                lds_cmp_swap(t, k, j);
                lds_cmp_swap(t + kSel1Threads, k, j);
                lds_barrier();
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) v[r] = lds.p1.out[wbase + r * 32 + lane];
            const bool asc = (k == 2048) ? true : ((wbase & k) == 0);
            sel1_bitonic_sub128(v, asc, lane);
            if (k < 2048) {
#pragma unroll
                for (int r = 0; r < 4; ++r) lds.p1.out[wbase + r * 32 + lane] = v[r];
                lds_barrier();
            }
        }

        const SelKarg Se = sel_karg();
        int32_t* const ou = Se->slots + (size_t)m * Se->o_ld;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t tok = v[r] & 0x7FFFFFFFu;
            const int32_t pg   = dsa_ldg_i32(tb + (long)(tok >> 4) * bt_cs);
            dsa_stg_i32(ou + wbase + r * 32 + lane, (pg << 4) | (int32_t)(tok & 15u));
        }
        if (t == 0) dsa_stg_i32(Se->length + (long)m * Se->len_s, 2048);
    };

    /* Phase A: sample 4096 evenly-spaced tokens (512 x 32B sectors) to obtain a conservative
     * threshold T_safe, then run a single unified collect/fallback loop so collect_1pass and
     * resolve_and_emit_p1 each instantiate once (minimal code size and register pressure). */
    bool     run_collect = false;
    uint32_t col_thr_k   = 0u;
    bool     col_strict  = false;
    bool     col_use_f   = false;
    float    col_f_thr   = -INFINITY;
    bool     col_strict_f = false;

    if (rem_end >= kSel1MinCols) {
        const int n8   = rem_end >> 3;
        const int pair = t >> 1;
        const int sub  = t & 1;
        uint32_t sk[8];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int cid  = u * 256 + pair;
            const int blk8 = (int)((((uint64_t)cid * 2u + 1u) * (uint64_t)n8) >> 10);
            const int g = (blk8 << 1) + sub;
            const dsa_f4 vv = dsa_ldg_f4(sc4 + g);
            const bool ok = all_pg_ok || (dsa_ldg_i32(tb + (long)(g >> 2) * bt_cs) >= 0);
            sk[u * 4 + 0] = ok ? dsa_key_from_f32(vv[0]) : 0u;
            sk[u * 4 + 1] = ok ? dsa_key_from_f32(vv[1]) : 0u;
            sk[u * 4 + 2] = ok ? dsa_key_from_f32(vv[2]) : 0u;
            sk[u * 4 + 3] = ok ? dsa_key_from_f32(vv[3]) : 0u;
        }
        uint32_t r_target = (uint32_t)(((uint64_t)4096u * 3547u + (uint64_t)(rem_end >> 1)) /
                                       (uint64_t)rem_end);
        if (r_target < 1u) r_target = 1u;
        if (r_target > 4096u) r_target = 4096u;

        bool sample_ok = true;
        uint32_t fixed = 0u, want = r_target;
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (t < kSelBins) lds.hist8[t] = 0u;
            lds_barrier();
            const uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t k = sk[j];
                if (k != 0u && (k & mask) == fixed)
                    atomicAdd(&lds.hist8[(k >> shift) & 255u], 1u);
            }
            lds_barrier();
            sel_bin_suffix(lds.hist8, lds.suf8, lds.wsum);
            if (shift == 24 && __builtin_amdgcn_readfirstlane((int)lds.suf8[0]) < (int)r_target) {
                sample_ok = false;
                break;
            }
            if (t < kSelBins) {
                const uint32_t after = (t + 1 < kSelBins) ? lds.suf8[t + 1] : 0u;
                if (lds.suf8[t] >= want && after < want) {
                    lds.sh_T    = fixed | ((uint32_t)t << shift);
                    lds.sh_need = want - after;
                    if (shift == 0) lds.sh_eq_cnt = lds.hist8[t];
                }
            }
            lds_barrier();
            fixed = (uint32_t)__builtin_amdgcn_readfirstlane((int)lds.sh_T);
            want  = (uint32_t)__builtin_amdgcn_readfirstlane((int)lds.sh_need);
        }
        if (sample_ok) {
            const uint32_t T_safe      = fixed;
            const uint32_t sample_need = want;
            const uint32_t sample_eq   = (uint32_t)__builtin_amdgcn_readfirstlane((int)lds.sh_eq_cnt);
            const uint32_t sample_gt   = r_target - sample_need;
            float f_safe = -INFINITY;
            bool try_1pass     = sel1_key_f32(T_safe, &f_safe);
            bool strict_filter = false;
            if (try_1pass) {
                const uint64_t est_ge = (uint64_t)(sample_gt + sample_eq) * (uint64_t)rem_end;
                const uint64_t est_gt = (uint64_t)sample_gt * (uint64_t)rem_end;
                if (est_ge > 5200ull * 4096ull) {
                    if (est_gt >= 2500ull * 4096ull) strict_filter = true;
                    else try_1pass = false;
                }
            }
            if (try_1pass) {
                run_collect  = true;
                col_thr_k    = T_safe;
                col_strict   = strict_filter;
                col_use_f    = true;
                col_f_thr    = f_safe;
                col_strict_f = strict_filter && (T_safe != 0x80000000u);
            }
        }
    }

    uint32_t exact_T = 0u, exact_need = 0u, exact_gt = 0u;
    bool exact_no_sub = false;
    bool have_p1 = false;
    uint32_t p1_n = 0u;

    for (int round = 0; round < 2; ++round) {
        if (run_collect) {
            const uint32_t n_cand =
                collect_1pass(col_thr_k, col_strict, col_use_f, col_f_thr, col_strict_f);
            if (n_cand >= 2048u && n_cand <= (uint32_t)kSel1CandCap) {
                have_p1 = true;
                p1_n    = n_cand;
                break;
            }
        }
        if (round == 1) break;

        /* Exact fallback (rem_end < kSel1MinCols, heavy ties, or rare sample miss): 12-bit
         * histogram in lds.fb.sh_buf[4096] -> reuse collect_1pass + resolve_and_emit_p1 whenever
         * gt + eq fits in kSel1CandCap, else exact 32-bit threshold resolution + streaming emit. */
        uint32_t* const sh_buf = lds.fb.sh_buf;
        for (int i = t; i < kSel12Bins; i += kSel1Threads) sh_buf[i] = 0u;
        if (t == 0) lds.sh_zero_cnt = 0u;
        lds_barrier();

        uint32_t zero_cnt = 0u;
        for (int g = t; g < n4; g += kSel1Threads) {
            const dsa_f4 v = dsa_ldg_f4(sc4 + g);
            if (all_pg_ok || dsa_ldg_i32(tb + (long)(g >> 2) * bt_cs) >= 0) {
                dsa_hist12_add(v[0], sh_buf, zero_cnt);
                dsa_hist12_add(v[1], sh_buf, zero_cnt);
                dsa_hist12_add(v[2], sh_buf, zero_cnt);
                dsa_hist12_add(v[3], sh_buf, zero_cnt);
            }
        }
        const int tail_b = (n4 << 2) + t;
        if (tail_b < rem_end && (all_pg_ok || slot_at(tail_b) >= 0))
            dsa_hist12_add(dsa_ldg_f32(sc + tail_b), sh_buf, zero_cnt);
        const uint32_t wz = r4d_wave_prefix_u32(zero_cnt, lane);
        if (lane == 31 && wz != 0u) {
            atomicAdd(&sh_buf[0x800u], wz);
            atomicAdd(&lds.sh_zero_cnt, wz);
        }
        lds_barrier();

        sel1_suffix4096(sh_buf, lds.wsum, 2048u, t, lane, wave, true, &lds.sh_all_valid,
                        &lds.sh_T, &lds.sh_need, &lds.sh_eq_cnt, &lds.sh_gt_cnt);
        if (__builtin_amdgcn_readfirstlane((int)lds.sh_all_valid) != 0) {
            emit_all_and_return();
            return;
        }

        const uint32_t T_hi       = (uint32_t)__builtin_amdgcn_readfirstlane((int)lds.sh_T);
        const uint32_t need_hi    = (uint32_t)__builtin_amdgcn_readfirstlane((int)lds.sh_need);
        const uint32_t eq_cnt     = (uint32_t)__builtin_amdgcn_readfirstlane((int)lds.sh_eq_cnt);
        const uint32_t gt_cnt     = (uint32_t)__builtin_amdgcn_readfirstlane((int)lds.sh_gt_cnt);
        const uint32_t zero_exact = (uint32_t)__builtin_amdgcn_readfirstlane((int)lds.sh_zero_cnt);

        if (T_hi == 0x800u && zero_exact == eq_cnt) {
            exact_T      = 0x80000000u;
            exact_need   = need_hi;
            exact_gt     = gt_cnt;
            exact_no_sub = true;
            break;
        }
        if (gt_cnt + eq_cnt <= (uint32_t)kSel1CandCap) {
            col_thr_k    = T_hi << 20;
            col_strict   = false;
            col_use_f    = sel1_key_f32(col_thr_k, &col_f_thr);
            col_strict_f = false;
            run_collect  = true;
            continue;
        }

        /* Narrow bits 19..8 (12-bit pass 1b), then either collect_1pass or 8-bit pass 1c. */
        for (int i = t; i < kSel12Bins; i += kSel1Threads) sh_buf[i] = 0u;
        lds_barrier();
        const uint32_t k_min12 = T_hi << 20;
        const uint32_t k_max12 = k_min12 | 0xFFFFFu;
        float f_lo12 = -INFINITY, f_hi12 = INFINITY;
        const bool has_r12 = sel1_key_f32(k_min12, &f_lo12) && sel1_key_f32(k_max12, &f_hi12);
        uint32_t run_bin = 0u, run_cnt = 0u;
        auto add_mid = [&](float v) __attribute__((always_inline)) {
            const uint32_t k = dsa_key_from_f32(v);
            if (k != 0u && (k >> 20) == T_hi) {
                const uint32_t bin = (k >> 8) & 0xFFFu;
                if (run_cnt == 0u) { run_bin = bin; run_cnt = 1u; }
                else if (bin == run_bin) { ++run_cnt; }
                else { atomicAdd(&sh_buf[run_bin], run_cnt); run_bin = bin; run_cnt = 1u; }
            }
        };
        for (int g = t; g < n4; g += kSel1Threads) {
            const dsa_f4 v = dsa_ldg_f4(sc4 + g);
            const float mx = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
            const float mn = fminf(fminf(v[0], v[1]), fminf(v[2], v[3]));
            if (!has_r12 || (mx >= f_lo12 && mn <= f_hi12)) {
                if (all_pg_ok || dsa_ldg_i32(tb + (long)(g >> 2) * bt_cs) >= 0) {
                    add_mid(v[0]); add_mid(v[1]); add_mid(v[2]); add_mid(v[3]);
                }
            }
        }
        if (tail_b < rem_end && (all_pg_ok || slot_at(tail_b) >= 0))
            add_mid(dsa_ldg_f32(sc + tail_b));
        if (run_cnt != 0u) atomicAdd(&sh_buf[run_bin], run_cnt);
        lds_barrier();

        sel1_suffix4096(sh_buf, lds.wsum, need_hi, t, lane, wave, false, &lds.sh_all_valid,
                        &lds.sh_T, &lds.sh_need, &lds.sh_eq_cnt, &lds.sh_gt_cnt);
        const uint32_t T_mid    = (uint32_t)__builtin_amdgcn_readfirstlane((int)lds.sh_T);
        const uint32_t need_mid = (uint32_t)__builtin_amdgcn_readfirstlane((int)lds.sh_need);
        const uint32_t eq_cnt2  = (uint32_t)__builtin_amdgcn_readfirstlane((int)lds.sh_eq_cnt);
        const uint32_t gt_cnt2  = gt_cnt + (uint32_t)__builtin_amdgcn_readfirstlane((int)lds.sh_gt_cnt);
        const uint32_t T_24     = (T_hi << 12) | T_mid;

        if (gt_cnt2 + eq_cnt2 <= (uint32_t)kSel1CandCap) {
            col_thr_k    = T_24 << 8;
            col_strict   = false;
            col_use_f    = sel1_key_f32(col_thr_k, &col_f_thr);
            col_strict_f = false;
            run_collect  = true;
            continue;
        }

        if (t < kSelBins) lds.hist8[t] = 0u;
        lds_barrier();
        const uint32_t k_min24 = T_24 << 8;
        const uint32_t k_max24 = k_min24 | 0xFFu;
        float f_lo24 = -INFINITY, f_hi24 = INFINITY;
        const bool has_r24 = sel1_key_f32(k_min24, &f_lo24) && sel1_key_f32(k_max24, &f_hi24);
        run_bin = 0u; run_cnt = 0u;
        auto add_lo8 = [&](float v) __attribute__((always_inline)) {
            const uint32_t k = dsa_key_from_f32(v);
            if (k != 0u && (k >> 8) == T_24) {
                const uint32_t bin = k & 0xFFu;
                if (run_cnt == 0u) { run_bin = bin; run_cnt = 1u; }
                else if (bin == run_bin) { ++run_cnt; }
                else { atomicAdd(&lds.hist8[run_bin], run_cnt); run_bin = bin; run_cnt = 1u; }
            }
        };
        for (int g = t; g < n4; g += kSel1Threads) {
            const dsa_f4 v = dsa_ldg_f4(sc4 + g);
            const float mx = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
            const float mn = fminf(fminf(v[0], v[1]), fminf(v[2], v[3]));
            if (!has_r24 || (mx >= f_lo24 && mn <= f_hi24)) {
                if (all_pg_ok || dsa_ldg_i32(tb + (long)(g >> 2) * bt_cs) >= 0) {
                    add_lo8(v[0]); add_lo8(v[1]); add_lo8(v[2]); add_lo8(v[3]);
                }
            }
        }
        if (tail_b < rem_end && (all_pg_ok || slot_at(tail_b) >= 0))
            add_lo8(dsa_ldg_f32(sc + tail_b));
        if (run_cnt != 0u) atomicAdd(&lds.hist8[run_bin], run_cnt);
        lds_barrier();

        sel_bin_suffix(lds.hist8, lds.suf8, lds.wsum);
        if (t < kSelBins) {
            const uint32_t after = (t + 1 < kSelBins) ? lds.suf8[t + 1] : 0u;
            if (lds.suf8[t] >= need_mid && after < need_mid) {
                lds.sh_T      = (T_24 << 8) | (uint32_t)t;
                lds.sh_need   = need_mid - after;
                lds.sh_gt_cnt = gt_cnt2 + after;
            }
        }
        lds_barrier();
        exact_T    = (uint32_t)__builtin_amdgcn_readfirstlane((int)lds.sh_T);
        exact_need = (uint32_t)__builtin_amdgcn_readfirstlane((int)lds.sh_need);
        exact_gt   = (uint32_t)__builtin_amdgcn_readfirstlane((int)lds.sh_gt_cnt);
        break;
    }

    if (have_p1) {
        resolve_and_emit_p1(p1_n);
        return;
    }

    /* Exact streaming emit for resolved 32-bit exact_T (heavy ties or exact-zero threshold). */
    const SelKarg Sw = sel_karg();
    int32_t* const ou = Sw->slots + (size_t)m * Sw->o_ld;
    float f_t = -INFINITY;
    const bool has_t = sel1_key_f32(exact_T, &f_t);
    uint32_t n_h = 0u, n_e = 0u;
    for (int g0 = 0; g0 < n4; g0 += kSel1Threads) {
        if (n_h == exact_gt && n_e >= exact_need) break;
        const bool need_more_eq = (n_e < exact_need);
        const bool strict_gt    = !need_more_eq && (exact_T != 0x80000000u || exact_no_sub);
        const int g = g0 + t;
        uint32_t hm = 0u, em = 0u;
        int32_t sl0 = -1;
        if (g < n4) {
            const dsa_f4 v = dsa_ldg_f4(sc4 + g);
            const float mx = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
            if (!has_t || (strict_gt ? (mx > f_t) : (mx >= f_t))) {
                const uint32_t k0 = dsa_key_from_f32(v[0]);
                const uint32_t k1 = dsa_key_from_f32(v[1]);
                const uint32_t k2 = dsa_key_from_f32(v[2]);
                const uint32_t k3 = dsa_key_from_f32(v[3]);
                const uint32_t hm_u = ((k0 > exact_T) ? 1u : 0u) | ((k1 > exact_T) ? 2u : 0u) |
                                      ((k2 > exact_T) ? 4u : 0u) | ((k3 > exact_T) ? 8u : 0u);
                const uint32_t em_u = need_more_eq
                    ? (((k0 == exact_T) ? 1u : 0u) | ((k1 == exact_T) ? 2u : 0u) |
                       ((k2 == exact_T) ? 4u : 0u) | ((k3 == exact_T) ? 8u : 0u))
                    : 0u;
                if ((hm_u | em_u) != 0u) {
                    const int32_t pg = dsa_ldg_i32(tb + (long)(g >> 2) * bt_cs);
                    if (all_pg_ok || pg >= 0) {
                        sl0 = (pg << 4) | ((g & 3) << 2);
                        hm  = hm_u;
                        em  = em_u;
                    }
                }
            }
        }
        const uint32_t ch  = (uint32_t)__builtin_popcount(hm);
        const uint32_t ce  = (uint32_t)__builtin_popcount(em);
        const uint32_t pk  = ch | (ce << 16);
        const uint32_t ipk = r4d_wave_prefix_u32(pk, lane);
        if (lane == 31) lds.wsum[wave] = ipk;
        lds_barrier();
        uint32_t off_he = 0u, tot_he = 0u;
        sel1_wave_scan(lds.wsum, lane, wave, &off_he, &tot_he);
        if ((hm | em) != 0u) {
            uint32_t cur_h = n_h + (off_he & 0xFFFFu) + ((ipk - pk) & 0xFFFFu);
            uint32_t cur_e = n_e + (off_he >> 16) + ((ipk - pk) >> 16);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if ((hm >> j) & 1u) {
                    dsa_stg_i32(ou + cur_h, sl0 + j);
                    ++cur_h;
                } else if ((em >> j) & 1u) {
                    if (cur_e < exact_need) dsa_stg_i32(ou + 2048u - exact_need + cur_e, sl0 + j);
                    ++cur_e;
                }
            }
        }
        n_h += tot_he & 0xFFFFu;
        n_e += tot_he >> 16;
        lds_barrier();
    }
    const int tail0 = n4 << 2;
    if (tail0 < rem_end && (n_h < exact_gt || n_e < exact_need) && wave == 0) {
        const int b = tail0 + lane;
        int32_t sl = -1;
        uint32_t k = 0u;
        if (b < rem_end) {
            sl = slot_at(b);
            k  = dsa_keyof(dsa_ldg_f32(sc + b), sl);
        }
        const bool hi = (k > exact_T);
        const bool eq = (k == exact_T) && (n_e < exact_need);
        const uint32_t mh = (uint32_t)__ballot(hi), me = (uint32_t)__ballot(eq);
        if (hi) dsa_stg_i32(ou + n_h + (uint32_t)__popc(mh & below), sl);
        if (eq) {
            const uint32_t rnk = n_e + (uint32_t)__popc(me & below);
            if (rnk < exact_need) dsa_stg_i32(ou + 2048u - exact_need + rnk, sl);
        }
    }
    if (t == 0) dsa_stg_i32(Sw->length + (long)m * Sw->len_s, 2048);
}

template <class CH>
__global__ __launch_bounds__(kSel1Threads) void dsa_token_select_1pass_kernel(TokenSelectArgs a) {
    if (CH::on) r4d_chain_wait();
    (void)a;
    dsa_token_select_1pass_body();
    if (CH::on) r4d_chain_done();
}

/* ====================================================================== mla_attn_sparse */

constexpr int kMlaD            = 512;
constexpr int kMlaRD           = 64;
constexpr int kMlaPart         = kMlaD + 2;
constexpr int kMlaSplitMaxRows = 32;

static inline int mla_sparse_splits(long heads) {
    return (int)std::min(16l, (256 + heads - 1) / heads);
}

struct MlaSparseMeta {
    const uint16_t* q;
    const uint16_t* q_rope;
    const void*     kv;
    const int32_t*  slots;
    const int32_t*  len;
    const void*     sinks;
    void*           scratch;
    uint16_t*       out;
    int  rows, heads, bs, max_sel, splits;
    float scale;
    long max_slots;
    long q_r, q_h, qr_r, qr_h, o_r, o_h, kv_p, kv_t, sl_r, sl_c, ln_s, sk_s;
};
static_assert(sizeof(MlaSparseMeta) == 8 * 8 + 6 * 4 + 13 * 8, "MlaSparseMeta carries no padding");

__device__ __forceinline__ void mla_load16(const uint16_t* p, float out[16]) {
    if (((uintptr_t)p & 15u) == 0u) {
        const uint4* v = (const uint4*)p;
        const uint4 v0 = v[0], v1 = v[1];
        const uint32_t w[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
        for (int j = 0; j < 8; ++j) {
            out[2 * j]     = bf16_to_f32((uint16_t)(w[j] & 0xffffu));
            out[2 * j + 1] = bf16_to_f32((uint16_t)(w[j] >> 16));
        }
    } else {
        for (int j = 0; j < 16; ++j) out[j] = bf16_to_f32(p[j]);
    }
}

__device__ __forceinline__ void mla_load16_i8(const int8_t* p, float scale, float out[16]) {
    if (((uintptr_t)p & 3u) == 0u) {
        const uint32_t* w = (const uint32_t*)p;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t x = w[k];
#pragma unroll
            for (int b = 0; b < 4; ++b) out[4 * k + b] = (float)(int8_t)(x >> (8 * b)) * scale;
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) out[j] = (float)p[j] * scale;
    }
}

template <typename K, bool HAS_ROPE, bool HAS_SINK, bool SINK_BF16>
__global__ __launch_bounds__(128) void attend_mla_sparse(MlaSparseMeta m) {
    const int tid   = (int)threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int r     = (int)blockIdx.x;
    const int h     = (int)blockIdx.y * 4 + wid;
    const int split = (int)blockIdx.z;
    if (r >= m.rows || h >= m.heads) return;

    const int raw_live = m.len[(long)r * m.ln_s];
    const int live     = min(max(raw_live, 0), m.max_sel);
    const int begin    = (int)((long)live * split / m.splits);
    const int end      = (int)((long)live * (split + 1) / m.splits);

    float qv[16];
    mla_load16(m.q + (long)r * m.q_r + (long)h * m.q_h + lane * 16, qv);
    float rq0 = 0.0f, rq1 = 0.0f;
    if (HAS_ROPE) {
        const uint16_t* qp = m.q_rope + (long)r * m.qr_r + (long)h * m.qr_h + lane * 2;
        rq0 = bf16_to_f32(qp[0]);
        rq1 = bf16_to_f32(qp[1]);
    }

    float max_score = -INFINITY;
    float den       = 0.0f;
    float val[16]   = {};

    const K* const kv_base = (const K*)m.kv;
    for (int k = begin; k < end; ++k) {
        const long sl = (long)m.slots[(long)r * m.sl_r + (long)k * m.sl_c];
        if (sl < 0 || sl >= m.max_slots) continue;
        const K* row = kv_base + (sl / m.bs) * m.kv_p + (sl % m.bs) * m.kv_t;
        float kv[16];
        float dot = 0.0f;
        if constexpr (std::is_same_v<K, int8_t>) {
            constexpr int kRopeCols = HAS_ROPE ? 64 : 0;
            constexpr int kHalf     = (kMlaD + kRopeCols) / 2;
            const uint8_t* sp = (const uint8_t*)(row + kMlaD + kRopeCols);
            const uint16_t b0 = (uint16_t)sp[0] | ((uint16_t)sp[1] << 8);
            const uint16_t b1 = (uint16_t)sp[2] | ((uint16_t)sp[3] << 8);
            const float ks = (float)__builtin_bit_cast(_Float16, b0);
            const float vs = (float)__builtin_bit_cast(_Float16, b1);
            mla_load16_i8(row + lane * 16, lane * 16 < kHalf ? ks : vs, kv);
            if (HAS_ROPE)
                dot = (rq0 * (float)row[kMlaD + lane * 2] +
                       rq1 * (float)row[kMlaD + lane * 2 + 1]) * vs;
        } else {
            mla_load16(row + lane * 16, kv);
            if (HAS_ROPE)
                dot = rq0 * bf16_to_f32(row[kMlaD + lane * 2]) +
                      rq1 * bf16_to_f32(row[kMlaD + lane * 2 + 1]);
        }
        for (int j = 0; j < 16; ++j) dot += qv[j] * kv[j];
        const float sc = r4d_wave_sum(dot) * m.scale;
        if (den == 0.0f) {
            max_score = sc;
            den       = 1.0f;
            for (int j = 0; j < 16; ++j) val[j] = kv[j];
        } else {
            const float nm    = fmaxf(max_score, sc);
            const float alpha = expf(max_score - nm);
            const float beta  = expf(sc - nm);
            den = den * alpha + beta;
            for (int j = 0; j < 16; ++j) val[j] = val[j] * alpha + kv[j] * beta;
            max_score = nm;
        }
    }

    if (m.splits == 1) {
        uint16_t* op = m.out + (long)r * m.o_r + (long)h * m.o_h + lane * 16;
        if (den > 0.0f) {
            if (HAS_SINK) {
                const float sk = SINK_BF16
                    ? bf16_to_f32(((const uint16_t*)m.sinks)[(long)h * m.sk_s])
                    : ((const float*)m.sinks)[(long)h * m.sk_s];
                const float mx  = fmaxf(max_score, sk);
                const float wk  = expf(max_score - mx);
                const float ws  = expf(sk - mx);
                const float inv = 1.0f / (den * wk + ws);
                for (int j = 0; j < 16; ++j) op[j] = f32_to_bf16((val[j] * wk) * inv);
            } else {
                const float inv = 1.0f / den;
                for (int j = 0; j < 16; ++j) op[j] = f32_to_bf16(val[j] * inv);
            }
        } else {
            for (int j = 0; j < 16; ++j) op[j] = 0;
        }
        return;
    }

    float* sp = (float*)m.scratch + ((long)(r * m.heads + h) * m.splits + split) * kMlaPart;
    for (int j = 0; j < 16; ++j) sp[lane * 16 + j] = val[j];
    if (lane == 0) {
        sp[kMlaD]     = max_score;
        sp[kMlaD + 1] = den;
    }
}

template <bool HAS_SINK, bool SINK_BF16>
__global__ __launch_bounds__(128) void merge_mla_sparse(MlaSparseMeta m) {
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int r    = (int)blockIdx.x;
    const int h    = (int)blockIdx.y * 4 + wid;
    if (r >= m.rows || h >= m.heads) return;

    const float* base = (const float*)m.scratch + (long)(r * m.heads + h) * m.splits * kMlaPart;
    bool any = false;
    float max_score = -INFINITY;
    for (int s = 0; s < m.splits; ++s) {
        const float* sp = base + (long)s * kMlaPart;
        const float pd  = sp[kMlaD + 1];
        if (pd > 0.0f) {
            const float pm = sp[kMlaD];
            max_score = any ? fmaxf(max_score, pm) : pm;
            any = true;
        }
    }

    uint16_t* op = m.out + (long)r * m.o_r + (long)h * m.o_h + lane * 16;
    if (!any) {
        for (int j = 0; j < 16; ++j) op[j] = 0;
        return;
    }

    float den = 0.0f;
    if (HAS_SINK) {
        const float sk = SINK_BF16
            ? bf16_to_f32(((const uint16_t*)m.sinks)[(long)h * m.sk_s])
            : ((const float*)m.sinks)[(long)h * m.sk_s];
        max_score = fmaxf(max_score, sk);
        den = expf(sk - max_score);
    }

    float acc[16] = {};
    for (int s = 0; s < m.splits; ++s) {
        const float* sp = base + (long)s * kMlaPart;
        const float pd  = sp[kMlaD + 1];
        if (pd > 0.0f) {
            const float w = expf(sp[kMlaD] - max_score);
            den += pd * w;
            for (int j = 0; j < 16; ++j) acc[j] += sp[lane * 16 + j] * w;
        }
    }

    const float inv = 1.0f / den;
    for (int j = 0; j < 16; ++j) op[j] = f32_to_bf16(acc[j] * inv);
}

/* The prefill form's key list (r4d_latent_mqa_wmma.h): the row's first `length` slots. */
template <typename K>
struct MlaSparseSrc {
    struct Meta {
        r4d_lmqa::Common c;
        const K*         kv;
        const int32_t*   slots;
        const int32_t*   len;
        int  bs, max_sel, max_slots;
        int  pad_ = 0;
        long kv_p, kv_t, sl_r, sl_c, ln_s;
    };
    static_assert(sizeof(Meta) == sizeof(r4d_lmqa::Common) + 3 * 8 + 4 * 4 + 5 * 8,
                  "MlaSparseSrc::Meta carries no padding");
    const int32_t* row = nullptr;
    __device__ int init(const Meta& M, int r) {
        row = M.slots + (long)r * M.sl_r;
        return min(max(M.len[(long)r * M.ln_s], 0), M.max_sel);
    }
    __device__ const void* key(const Meta& M, int k) const {
        const int sl = row[(long)k * M.sl_c];
        if (sl < 0 || sl >= M.max_slots) return nullptr;
        return M.kv + (long)(sl / M.bs) * M.kv_p + (long)(sl % M.bs) * M.kv_t;
    }
};

} /* namespace */

extern "C" int r4d_rad_dsa_index_store(const RadArgs* a, RadStream s) {
    const RadTensor* k     = r4d_opt(a, 0);
    const RadTensor* ks    = r4d_opt(a, 1);
    const RadTensor* sm    = r4d_opt(a, 2);
    const RadTensor* cache = r4d_opt(a, 3);
    const RadTensor* nw    = r4d_opt(a, 4);
    const RadTensor* nb    = r4d_opt(a, 5);
    const RadTensor* gin   = r4d_opt(a, 6);
    const RadTensor* gout  = r4d_opt(a, 7);
    if (!k || !sm || !cache) return R4D_NO(RAD_E_INVAL);
    if (!is_i32(sm) || !is_u8(cache)) return R4D_NO(RAD_E_DTYPE);

    const bool fused = is_bf16(k);
    if (!fused && !is_f8e4m3(k)) return R4D_NO(RAD_E_DTYPE);
    if (!fused) {
        if (!ks || nw || nb || gin || gout) return R4D_NO(RAD_E_INVAL);
        if (!is_f32(ks)) return R4D_NO(RAD_E_DTYPE);
    } else {
        if (ks || !nw || ((gin != nullptr) != (gout != nullptr))) return R4D_NO(RAD_E_INVAL);
        if (!is_f32(nw) || (nb && !is_f32(nb))) return R4D_NO(RAD_E_DTYPE);
        if (gin && (!is_bf16(gin) || !is_f32(gout))) return R4D_NO(RAD_E_DTYPE);
    }

    const long M_t = sm->rank >= 1 ? (long)sm->shape[0] : 0;
    const long M_p = (long)r4d_geti_or(a, "M", M_t);
    const long M   = std::min(M_t, M_p);
    const long n   = (long)r4d_geti_or(a, "n", 0);
    const long bs  = (long)r4d_geti_or(a, "block_size", 0);
    if (M_t < 1 || M_p < 1 || M < 1 || M > INT_MAX - 3 || n != 128 || bs < 1)
        return R4D_NO(RAD_E_SHAPE);

    if (sm->rank != 1 || sm->shape[0] < M || sm->stride[0] < 1) return R4D_NO(RAD_E_SHAPE);

    if (cache->rank != 4 || cache->shape[0] < 1 || cache->shape[1] != 1 ||
        cache->shape[2] != bs || cache->shape[3] < 132 || (cache->shape[3] % 4) != 0 ||
        cache->stride[3] != 1 || cache->stride[2] < cache->shape[3] ||
        (cache->stride[2] % 4) != 0 || cache->stride[0] < bs * cache->stride[2] ||
        (cache->stride[0] % 4) != 0 || ((uintptr_t)cache->data & 3) != 0)
        return R4D_NO(RAD_E_SHAPE);

    const long gx = (M + 3) / 4;
    const unsigned gx_u = (unsigned)gx;
    const unsigned blk_thr = (M <= 4) ? (unsigned)(M * 32) : 128u;
    const unsigned blk_w = blk_thr / 32u;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;
    const unsigned gx_launch = (chain || M <= 4) ? gx_u : r4d_cliff_rows(gx_u, 1u, blk_w);

    if (!fused) {
        if (k->rank != 2 || k->shape[0] < M || k->shape[1] != n || k->stride[1] != 1 ||
            k->stride[0] < n)
            return R4D_NO(RAD_E_SHAPE);
        if (ks->rank == 1) {
            if (ks->shape[0] < M || ks->stride[0] < 1) return R4D_NO(RAD_E_SHAPE);
        } else if (ks->rank == 2) {
            if (ks->shape[0] < M || ks->shape[1] != 1 || ks->stride[0] < 1)
                return R4D_NO(RAD_E_SHAPE);
        } else {
            return R4D_NO(RAD_E_SHAPE);
        }

        if (chain)
            return R4D_EMIT(s, dsa_index_store_kernel<r4dchain>, dim3(gx_u), dim3(blk_thr), 0,
                            (const uint8_t*)k->data, (const float*)ks->data,
                            (const int32_t*)sm->data, (uint8_t*)cache->data, (int)M, (int)bs,
                            (long)cache->shape[0], (long)k->stride[0], (long)ks->stride[0],
                            (long)sm->stride[0], (long)cache->stride[0], (long)cache->stride[2]);
        return R4D_EMIT(s, dsa_index_store_kernel<R4dUnchained>, dim3(gx_launch), dim3(blk_thr), 0,
                        (const uint8_t*)k->data, (const float*)ks->data, (const int32_t*)sm->data,
                        (uint8_t*)cache->data, (int)M, (int)bs, (long)cache->shape[0],
                        (long)k->stride[0], (long)ks->stride[0], (long)sm->stride[0],
                        (long)cache->stride[0], (long)cache->stride[2]);
    }

    const double eps_d = r4d_getf(a, "eps", 1e-6);
    if (!std::isfinite(eps_d) || eps_d < 0.0) return R4D_NO(RAD_E_SHAPE);
    const float eps = (float)eps_d;
    if (k->rank != 2 || k->shape[0] < M || k->shape[1] < n || k->stride[1] != 1 ||
        k->stride[0] < k->shape[1])
        return R4D_NO(RAD_E_SHAPE);
    if (nw->rank != 1 || nw->shape[0] < n || nw->stride[0] != 1) return R4D_NO(RAD_E_SHAPE);
    if (nb && (nb->rank != 1 || nb->shape[0] < n || nb->stride[0] != 1)) return R4D_NO(RAD_E_SHAPE);

    int gate_cols = 0;
    long gip = 0, gop = 0;
    if (gin) {
        if (gin->rank != 2 || gout->rank != 2 || gin->shape[0] < M || gout->shape[0] < M ||
            gin->shape[1] < 1 || gin->shape[1] > INT_MAX || gout->shape[1] != gin->shape[1] ||
            gin->stride[1] != 1 || gin->stride[0] < gin->shape[1] || gout->stride[1] != 1 ||
            gout->stride[0] < gout->shape[1])
            return R4D_NO(RAD_E_SHAPE);
        gate_cols = (int)gin->shape[1];
        gip = (long)gin->stride[0];
        gop = (long)gout->stride[0];
    }

    const bool aligned = ((uintptr_t)k->data & 7u) == 0 && (k->stride[0] & 3) == 0 &&
                         ((uintptr_t)nw->data & 15u) == 0 &&
                         (!nb || ((uintptr_t)nb->data & 15u) == 0);
    const uint16_t* k_p   = (const uint16_t*)k->data;
    const int32_t*  sm_p  = (const int32_t*)sm->data;
    uint8_t*        c_p   = (uint8_t*)cache->data;
    const float*    nw_p  = (const float*)nw->data;
    const float*    nb_p  = nb ? (const float*)nb->data : nullptr;
    const uint16_t* gin_p = gin ? (const uint16_t*)gin->data : nullptr;
    float*          go_p  = gout ? (float*)gout->data : nullptr;

    if (aligned) {
        if (chain)
            return R4D_EMIT(s, (dsa_index_store_fused_kernel<true, r4dchain>), dim3(gx_u),
                            dim3(blk_thr), 0, k_p, sm_p, c_p, nw_p, nb_p, gin_p, go_p, (int)M,
                            (int)bs, gate_cols, eps, (long)cache->shape[0], (long)k->stride[0],
                            (long)sm->stride[0], (long)cache->stride[0], (long)cache->stride[2],
                            gip, gop);
        return R4D_EMIT(s, (dsa_index_store_fused_kernel<true, R4dUnchained>), dim3(gx_launch),
                        dim3(blk_thr), 0, k_p, sm_p, c_p, nw_p, nb_p, gin_p, go_p, (int)M, (int)bs,
                        gate_cols, eps, (long)cache->shape[0], (long)k->stride[0],
                        (long)sm->stride[0], (long)cache->stride[0], (long)cache->stride[2],
                        gip, gop);
    }
    if (chain)
        return R4D_EMIT(s, (dsa_index_store_fused_kernel<false, r4dchain>), dim3(gx_u),
                        dim3(blk_thr), 0, k_p, sm_p, c_p, nw_p, nb_p, gin_p, go_p, (int)M, (int)bs,
                        gate_cols, eps, (long)cache->shape[0], (long)k->stride[0],
                        (long)sm->stride[0], (long)cache->stride[0], (long)cache->stride[2],
                        gip, gop);
    return R4D_EMIT(s, (dsa_index_store_fused_kernel<false, R4dUnchained>), dim3(gx_launch),
                    dim3(blk_thr), 0, k_p, sm_p, c_p, nw_p, nb_p, gin_p, go_p, (int)M, (int)bs,
                    gate_cols, eps, (long)cache->shape[0], (long)k->stride[0],
                    (long)sm->stride[0], (long)cache->stride[0], (long)cache->stride[2], gip, gop);
}

namespace tscore {
constexpr int kWaves = 4, kRT = 2, kRows = kWaves * kRT * 16, kNK = 64, kCT = kNK / 16;
}

template <int H>
__global__ __launch_bounds__(tscore::kWaves * 32) void dsa_token_score_tiled_kernel(
    const uint8_t* __restrict__ q, const float* __restrict__ qs,
    const float* __restrict__ gate, const uint8_t* __restrict__ cache,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, float* __restrict__ out, TokenScoreMeta m) {
    using namespace tscore;
    static_assert(H == 4 || H == 8 || H == 16, "tiled indexer score: 4, 8 or 16 heads");
    constexpr int TOK = kRows / H;
    constexpr int kThreads = kWaves * 32;

    __shared__ __align__(16) uint8_t kb[kNK * 136];
    __shared__ int   row_seq[TOK], row_rem[TOK], pages[kNK];
    __shared__ float scales[kNK], coeffs[kRows];
    __shared__ int   sh_lo, sh_hi;

    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int r0 = (int)blockIdx.y * TOK;
    const int kb0 = (int)blockIdx.x * m.kiter * kNK;
    const int kend = min(m.cols, kb0 + m.kiter * kNK);
    if (kb0 >= m.cols) return;

    /* -2: no row (past the chunk); -1: a row in no sequence, scored -inf like the per-row form */
    if (tid < TOK) {
        const int r = r0 + tid;
        int sq = -2, rem = 0;
        if (r < m.rows) {
            sq = -1;
            const int sr = m.row0 + r;
            for (int i = 0; i < m.seqs; ++i)
                if (sr >= cu[(long)i * m.cur] && sr < cu[(long)(i + 1) * m.cur]) { sq = i; break; }
            const int p = sq >= 0 ? pos[(long)sr * m.pos_s] : -1;
            rem = (sq >= 0 && p >= 0) ? max(0, p - m.window + 1) : 0;
            if (rem == 0) sq = -1;          /* nothing to score: the row is -inf throughout */
        }
        row_seq[tid] = sq;
        row_rem[tid] = rem;
    }
    for (int i = tid; i < kRows; i += kThreads) {
        const int r = r0 + i / H, h = i % H;
        coeffs[i] = r < m.rows ? qs[(long)r * m.qsr + (long)h * m.qsc] *
                                     gate[(long)r * m.gr + (long)h * m.gc]
                               : 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        int lo = INT_MAX, hi = -1;
        for (int t = 0; t < TOK; ++t)
            if (row_seq[t] >= 0) { lo = min(lo, row_seq[t]); hi = max(hi, row_seq[t]); }
        sh_lo = lo;
        sh_hi = hi;
    }
    for (int i = tid; i < TOK * (kend - kb0); i += kThreads) {
        const int t = i / (kend - kb0), col = kb0 + i % (kend - kb0);
        if (row_seq[t] == -1) out[(long)(r0 + t) * m.op + col] = -INFINITY;
    }
    __syncthreads();
    const int s_lo = sh_lo, s_hi = sh_hi;
    if (s_hi < 0) return;

    /* The wave's operand rows, in registers for the whole key range: row = token * H + head. */
    r4d_fp8::i2v af[kRT][8];
    float cf[kRT][8];
#pragma unroll
    for (int rt = 0; rt < kRT; ++rt) {
        const int arow = (wave * kRT + rt) * 16 + (lane & 15);
        const int r = r0 + arow / H, h = arow % H;
        const uint8_t* src = q + (long)r * m.qr + (long)h * m.qh + (lane >> 4) * 8;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            af[rt][ks][0] = r < m.rows ? (int)bytes4(src + ks * 16) : 0;
            af[rt][ks][1] = r < m.rows ? (int)bytes4(src + ks * 16 + 4) : 0;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) cf[rt][j] = coeffs[(wave * kRT + rt) * 16 + (lane >> 4) * 8 + j];
    }

    for (int sq = s_lo; sq <= s_hi; ++sq) {
        int remmax = 0;
        for (int t = 0; t < TOK; ++t) if (row_seq[t] == sq) remmax = max(remmax, row_rem[t]);
        if (remmax == 0) continue;          /* a sequence between two of the block's, absent */

        for (int t0 = kb0; t0 < kend; t0 += kNK) {
            if (t0 >= remmax) {
                for (int i = tid; i < TOK * (kend - t0); i += kThreads) {
                    const int t = i / (kend - t0), col = t0 + i % (kend - t0);
                    if (row_seq[t] == sq) out[(long)(r0 + t) * m.op + col] = -INFINITY;
                }
                break;
            }
            for (int i = tid; i < kNK; i += kThreads) {
                const int tok = t0 + i;
                int p = (tok < remmax && tok < m.cols)
                    ? bt[(long)sq * m.btr + (long)(tok / m.bs) * m.btc] : -1;
                if (p < 0 || p >= m.pages) p = -1;
                pages[i]  = p;
                scales[i] = p >= 0
                    ? *(const float*)(cache + (long)p * m.kp + (long)(tok % m.bs) * m.kt + 128)
                    : 0.0f;
            }
            __syncthreads();
            for (int j = tid; j < kNK * 32; j += kThreads) {
                const int b = j >> 5, d = (j & 31) * 4, p = pages[b], tok = t0 + b;
                *(uint32_t*)(kb + b * 136 + d) = p >= 0
                    ? bytes4(cache + (long)p * m.kp + (long)(tok % m.bs) * m.kt + d) : 0u;
            }
            __syncthreads();

            r4d_fp8::f8v acc[kRT][kCT];
#pragma unroll
            for (int rt = 0; rt < kRT; ++rt)
#pragma unroll
                for (int ct = 0; ct < kCT; ++ct) acc[rt][ct] = r4d_fp8::acc_zero();
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
                for (int ct = 0; ct < kCT; ++ct) {
                    const auto b = r4d_fp8::frag<128>(kb, ct * 16, ks * 16, lane);
#pragma unroll
                    for (int rt = 0; rt < kRT; ++rt)
                        acc[rt][ct] = r4d_fp8::mma(af[rt][ks], b, acc[rt][ct]);
                }
            }
            /* Keep every wave-wide WMMA above the divergent causal-mask epilogue: at H == 8 each
             * acc[rt][ct] has one consumer, and ROCm 7.2 LLVM otherwise sinks v_wmma inside
             * `col < row_rem[t]`, clobbering masked lanes' -inf register and zeroing fragments. */
#pragma unroll
            for (int rt = 0; rt < kRT; ++rt)
#pragma unroll
                for (int ct = 0; ct < kCT; ++ct)
                    asm volatile("" : "+v"(acc[rt][ct]));

#pragma unroll
            for (int rt = 0; rt < kRT; ++rt) {
#pragma unroll
                for (int ct = 0; ct < kCT; ++ct) {
                    const int kc = ct * 16 + (lane & 15), col = t0 + kc;
                    const int abase = (wave * kRT + rt) * 16 + (lane >> 4) * 8;
                    if constexpr (H == 16) {
                        float val = 0.0f;
#pragma unroll
                        for (int j = 0; j < 8; ++j) val += fmaxf(acc[rt][ct][j], 0.0f) * cf[rt][j];
                        val += __shfl_xor(val, 16, 32);
                        const int t = abase / H;
                        if (lane < 16 && col < kend && row_seq[t] == sq) {
                            const float total = 0.0f + val;
                            out[(long)(r0 + t) * m.op + col] =
                                (pages[kc] >= 0 && col < row_rem[t])
                                    ? total * scales[kc] * m.norm : -INFINITY;
                        }
                    } else {
#pragma unroll
                        for (int g = 0; g < 8 / H; ++g) {
                            float val = 0.0f;
#pragma unroll
                            for (int hh = 0; hh < H; ++hh)
                                val += fmaxf(acc[rt][ct][g * H + hh], 0.0f) * cf[rt][g * H + hh];
                            const int t = (abase + g * H) / H;
                            if (col < kend && row_seq[t] == sq) {
                                const float total = 0.0f + val;
                                out[(long)(r0 + t) * m.op + col] =
                                    (pages[kc] >= 0 && col < row_rem[t])
                                        ? total * scales[kc] * m.norm : -INFINITY;
                            }
                        }
                    }
                }
            }
            __syncthreads();                /* the tile is consumed */
        }
    }
}


static int token_score_impl(const RadArgs* a, RadStream s, bool packed) {

    if (!a || !a->t || a->n_t < 8) return R4D_NO(RAD_E_INVAL);
    RadTensor q = a->t[0], qs = a->t[1], gate = a->t[2];
    const RadTensor &cache = a->t[3], &bt = a->t[4], &pos = a->t[5],
                    &cu = a->t[6], &out = a->t[7];
    const RadTensor* cu_part = r4d_opt(a, 8);
    for (int i = 0; i < 8; ++i)
        if (!a->t[i].data) return R4D_NO(RAD_E_INVAL);

    const long n      = (long)r4d_geti_or(a, "n", 0);
    const long h      = (long)r4d_geti_or(a, "heads", 0);
    const long win    = (long)r4d_geti_or(a, "window", -1);
    const long bs     = (long)r4d_geti_or(a, "block_size", 0);
    const long seqs_p = (long)r4d_geti_or(a, "seqs", 0);
    const long part   = (long)r4d_geti_or(a, "row_part", -1);
    const long M_t    = out.rank == 2 ? (long)out.shape[0]
                                      : (out.rank == 1 && gate.rank >= 1 ? (long)gate.shape[0] : 0);
    const long M_b    = (long)r4d_geti_or(a, "M", M_t);
    const long M_p    = std::min(M_t, M_b);

    if (h > 0 && q.rank == 2 && qs.rank == 2 && qs.shape[1] == 1 && gate.rank == 2 &&
        q.shape[0] == gate.shape[0] * h && qs.shape[0] == q.shape[0]) {
        q.rank = 3;
        q.shape[0] = gate.shape[0];
        q.shape[2] = q.shape[1];
        q.shape[1] = h;
        q.stride[2] = q.stride[1];
        q.stride[1] = q.stride[0];
        q.stride[0] *= h;
        qs.shape[0] = gate.shape[0];
        qs.shape[1] = h;
        qs.stride[1] = qs.stride[0];
        qs.stride[0] *= h;
    }

    if (M_t < 1 || M_b < 1 || M_p < 1 || M_p > 65535 || n != 128 || h < 1 || h > 64 || win < 0 ||
        bs < 1 || seqs_p < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (!is_f8e4m3(&q) || !is_f32(&qs) || !is_f32(&gate) || !is_u8(&cache) ||
        !is_i32(&bt) || !is_i32(&pos) || !is_i32(&cu) || !is_f32(&out))
        return R4D_NO(RAD_E_DTYPE);
    if (cu_part && part < 0) return R4D_NO(RAD_E_INVAL);
    if (cu_part && !is_i32(cu_part)) return R4D_NO(RAD_E_DTYPE);

    const long rows = M_p;
    if (part > 0 && part > INT_MAX / rows) return R4D_NO(RAD_E_SHAPE);
    const long row0 = part > 0 ? part * rows : 0;

    if (bt.rank != 2 || bt.shape[0] < 1 || bt.shape[0] > INT_MAX || bt.shape[1] < 1 ||
        bt.stride[1] < 1 || bt.stride[0] < bt.shape[1] * bt.stride[1])
        return R4D_NO(RAD_E_SHAPE);
    long out_cols = 0, out_stride = 0;
    if (out.rank == 2) {
        if (out.shape[0] < rows || out.shape[1] < 1 || out.shape[1] > INT_MAX - 31 ||
            out.stride[1] != 1 || out.stride[0] < out.shape[1] ||
            out.shape[1] > bt.shape[1] * bs)
            return R4D_NO(RAD_E_SHAPE);
        out_cols   = (long)out.shape[1];
        out_stride = (long)out.stride[0];
    } else if (out.rank == 1) {
        if (bt.shape[1] > (INT_MAX - 31) / bs) return R4D_NO(RAD_E_SHAPE);
        const long live_cols = (long)bt.shape[1] * bs;
        if (live_cols < 1 || out.stride[0] != 1 || (long)out.shape[0] < rows * live_cols)
            return R4D_NO(RAD_E_SHAPE);
        out_cols   = live_cols;
        out_stride = live_cols;
    } else {
        return R4D_NO(RAD_E_SHAPE);
    }
    if (q.rank != 3 || q.shape[0] < row0 + rows || q.shape[1] != h || q.shape[2] != n ||
        q.stride[2] != 1 || q.stride[1] < n || q.stride[0] < h * q.stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (qs.rank != 2 || qs.shape[0] < row0 + rows || qs.shape[1] != h || qs.stride[1] < 1 ||
        qs.stride[0] < h * qs.stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (gate.rank != 2 || gate.shape[0] < row0 + rows || gate.shape[1] != h ||
        gate.stride[1] < 1 || gate.stride[0] < h * gate.stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (pos.rank != 1 || pos.shape[0] < row0 + rows || pos.stride[0] < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (cache.rank != 4 || cache.shape[0] < 1 || cache.shape[0] > INT_MAX ||
        cache.shape[1] != 1 || cache.shape[2] != bs || cache.shape[3] < 132 ||
        (cache.shape[3] % 4) != 0 || cache.stride[3] != 1 || cache.stride[2] < cache.shape[3] ||
        (cache.stride[2] % 4) != 0 || cache.stride[0] < bs * cache.stride[2] ||
        (cache.stride[0] % 4) != 0 || ((uintptr_t)cache.data & 3) != 0)
        return R4D_NO(RAD_E_SHAPE);
    if (cu.rank != 1 || cu.shape[0] != bt.shape[0] + 1 || cu.stride[0] < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (cu_part && (cu_part->rank != 1 || cu_part->shape[0] != cu.shape[0] || cu_part->stride[0] < 1))
        return R4D_NO(RAD_E_SHAPE);

    if (part > 0) {
        q.data    = (uint8_t*)q.data + row0 * q.stride[0];
        qs.data   = (float*)qs.data + row0 * qs.stride[0];
        gate.data = (float*)gate.data + row0 * gate.stride[0];
    }

    const float norm = 1.0f / std::sqrt((float)(h * n));
    TokenScoreMeta m{
        (long)q.stride[0], (long)q.stride[1], (long)qs.stride[0], (long)qs.stride[1],
        (long)gate.stride[0], (long)gate.stride[1], (long)cache.stride[0], (long)cache.stride[2],
        (long)bt.stride[0], (long)bt.stride[1], (long)cu.stride[0], (long)pos.stride[0],
        out_stride, (int)rows, (int)out_cols, (int)bt.shape[0], (int)cache.shape[0],
        (int)bs, (int)win, (int)row0, norm, (int)h, 1
    };
    /* A prefill chunk: 16 tiles a block, so the row's queries are staged once a 512 keys. */
    if (rows >= 64) m.kiter = 16;

    if (packed) {
        if (h != 4) return R4D_NO(RAD_E_SHAPE);
        /* Pack four query rows per WMMA tile even when m.seqs > 1; cap RG by rows per sequence so
         * decode/verify blocks stay single-sequence while multi-seq prefill keeps high tile reuse. */
        constexpr int rpt = 4;
        const long tiles = m.seqs == 1 ? (rows + rpt - 1) / rpt : std::max(1L, (rows / m.seqs) / rpt);
        const int rg    = tiles >= 8 ? 8 : tiles >= 4 ? 4 : tiles >= 2 ? 2 : 1;
        /* Few rows (decode) at a short context: walk fewer key tiles a block, so the grid still
         * fills the device (about 512 blocks) instead of one long block per row. */
        const long nt    = (m.cols + kP4Keys - 1) / kP4Keys;
        const long gy    = (rows + rg * rpt - 1) / (rg * rpt);
        const long want  = std::max(1L, 512L / gy);
        const int kiter  = (int)std::min<long>(kP4Iter, std::max(1L, (nt + want - 1) / want));
        const unsigned gx = (unsigned)((nt + kiter - 1) / kiter);
        const unsigned gy_u = (unsigned)gy;
        const bool chain_p4 = r4d_geti_or(a, "chain", 0) != 0 && rows <= 64;
        const unsigned gy_launch = chain_p4
            ? gy_u
            : r4d_cliff_rows(gy_u, gx, (uint32_t)(kP4Threads / 32));
        if (cu_part) {
            const int rc = chain_p4
                ? R4D_EMIT(s, dsa_rebase_cu_kernel<r4dchain>, dim3(1), dim3(64), 0,
                           (const int32_t*)cu.data, (int32_t*)cu_part->data,
                           (long)cu.stride[0], (long)cu_part->stride[0],
                           (int)cu.shape[0], (int)row0)
                : R4D_EMIT(s, dsa_rebase_cu_kernel<R4dUnchained>, dim3(1), dim3(64), 0,
                           (const int32_t*)cu.data, (int32_t*)cu_part->data,
                           (long)cu.stride[0], (long)cu_part->stride[0],
                           (int)cu.shape[0], (int)row0);
            if (rc != RAD_OK) return rc;
        }
        const TokenScore4Args a4{
            (const uint8_t*)q.data, (const float*)qs.data, (const float*)gate.data,
            (const uint8_t*)cache.data, (const int32_t*)bt.data, (const int32_t*)pos.data,
            (const int32_t*)cu.data, (float*)out.data,
            m.qr, m.qh, m.qsr, m.qsc, m.gr, m.gc, m.kp, m.kt, m.btr, m.btc, m.cur, m.pos_s, m.op,
            m.rows, m.cols, m.seqs, m.pages, m.bs, m.window, m.row0, kiter, m.norm
        };
#define DSA_SCORE4_LAUNCH(RR)                                                                    \
    (chain_p4                                                                                    \
         ? R4D_EMIT(s, (dsa_token_score4_kernel<RR, r4dchain>), dim3(gx, gy_u), dim3(kP4Threads),\
                    0, a4)                                                                       \
         : R4D_EMIT(s, (dsa_token_score4_kernel<RR, R4dUnchained>), dim3(gx, gy_launch),         \
                    dim3(kP4Threads), 0, a4))
        if (rg == 8) return DSA_SCORE4_LAUNCH(8);
        if (rg == 4) return DSA_SCORE4_LAUNCH(4);
        if (rg == 2) return DSA_SCORE4_LAUNCH(2);
        return DSA_SCORE4_LAUNCH(1);
#undef DSA_SCORE4_LAUNCH
    }

    if (cu_part) {
        const int rc = R4D_EMIT(s, dsa_rebase_cu_kernel<R4dUnchained>, dim3(1), dim3(64), 0,
                                (const int32_t*)cu.data, (int32_t*)cu_part->data,
                                (long)cu.stride[0], (long)cu_part->stride[0],
                                (int)cu.shape[0], (int)row0);
        if (rc != RAD_OK) return rc;
    }

    /* A prefill chunk at 4, 8 or 16 heads: the tiled form, 1024 keys a block. */
    if (!packed && rows >= 64 && (h == 4 || h == 8 || h == 16)) {
        m.kiter = 16;
        const int tok = tscore::kRows / (int)h;
        const dim3 grid((unsigned)((m.cols + tscore::kNK * m.kiter - 1) / (tscore::kNK * m.kiter)),
                        (unsigned)((rows + tok - 1) / tok));
#define TILED_EMIT(HH)                                                                           \
    R4D_EMIT(s, dsa_token_score_tiled_kernel<HH>, grid, dim3(tscore::kWaves * 32), 0,             \
             (const uint8_t*)q.data, (const float*)qs.data, (const float*)gate.data,             \
             (const uint8_t*)cache.data, (const int32_t*)bt.data, (const int32_t*)pos.data,      \
             (const int32_t*)cu.data, (float*)out.data, m)
        if (h == 4) return TILED_EMIT(4);
        if (h == 8) return TILED_EMIT(8);
        return TILED_EMIT(16);
#undef TILED_EMIT
    }
#define TOKEN_SCORE_LAUNCH(HH, TT)                                                               \
    ([&]() -> int {                                                                              \
        const unsigned tgx =                                                                     \
            (unsigned)((m.cols + 16 * TT * m.kiter - 1) / (16 * TT * m.kiter));                  \
        const unsigned tgy = r4d_cliff_rows((uint32_t)m.rows, tgx, (uint32_t)(HH / 16));         \
        return R4D_EMIT(s, (dsa_token_score_kernel<HH, TT>), dim3(tgx, tgy),                     \
                        dim3((unsigned)(HH * 2)), 0, (const uint8_t*)q.data,                     \
                        (const float*)qs.data, (const float*)gate.data,                          \
                        (const uint8_t*)cache.data, (const int32_t*)bt.data,                     \
                        (const int32_t*)pos.data, (const int32_t*)cu.data, (float*)out.data, m); \
    }())
#define TOKEN_SCORE_TILES(HH)                                                                    \
    do {                                                                                         \
        if (m.cols <= 32) return TOKEN_SCORE_LAUNCH(HH, 1);                                      \
        return TOKEN_SCORE_LAUNCH(HH, 2);                                                        \
    } while (0)

    if (h <= 16) TOKEN_SCORE_TILES(16);
    if (h <= 32) TOKEN_SCORE_TILES(32);
    if (h <= 48) TOKEN_SCORE_TILES(48);
    TOKEN_SCORE_TILES(64);
#undef TOKEN_SCORE_TILES
#undef TOKEN_SCORE_LAUNCH
}

extern "C" int r4d_rad_dsa_token_score(const RadArgs* a, RadStream s) {
    return token_score_impl(a, s, false);
}

extern "C" int r4d_rad_dsa_token_score_h4(const RadArgs* a, RadStream s) {
    return token_score_impl(a, s, true);
}

/* ====================================================================== dsa_token_select, split */

/* The selection of dsa_token_select_batched_kernel with one row over many blocks. A row's keys
 * are cut into chunks of kSpChunk; a block owns one chunk, so a 1M-key row fills the device. The
 * threshold comes from four 8-bit radix passes: each pass writes one histogram per chunk, one
 * block picks the bin that holds the topk-th key, and the next pass narrows to it. Then one pass
 * counts the hi and tie keys per chunk, a scan gives each chunk its offsets, and one pass writes
 * the slots. Same tie rule and slot order as the single-block kernel; everything is in order of
 * token, so the result is deterministic. Scratch per row: the state, the chunk histograms, and
 * the chunk counts. */
constexpr int kSpThreads = 256;
constexpr int kSpChunk   = 4096;
constexpr int kSpItems   = kSpChunk / kSpThreads;   /* keys a thread takes in a chunk */
constexpr int kSpState   = 8;                       /* seq, rem_end, fixed, want, -, -, done, n_hi */

static inline long sp_stride(long cmax) { return kSpState + 256 * cmax + 2 * cmax; }
static inline long sp_cmax(long nb, long bs) { return (nb * bs + kSpChunk - 1) / kSpChunk; }
/* The split pipeline pays off for decode-sized batches over long rows. Measured on prefill
 * chunks (M = 2048, run in groups of kSpGroup rows) it is about 1.5x slower than the batched
 * single-block kernel, so those keep the batched kernel. */
constexpr int kSpGroup = 64;   /* rows per split group: scratch is per group, not per batch */
static inline bool sel_split(long M, long nb, long bs, long win) {
    return win == 0 && M <= 32 && sp_cmax(nb, bs) >= 4;
}

__device__ __forceinline__ uint32_t sp_key(const float* sc, const int32_t* tb, int bs, long bt_cs,
                                           int tok) {
    const int32_t pg = tb[(long)(bs == 16 ? (tok >> 4) : (tok / bs)) * bt_cs];
    const int32_t slot = (pg >= 0)
        ? (int32_t)(pg * bs + (bs == 16 ? (tok & 15) : (tok % bs)))
        : -1;
    return dsa_keyof(sc ? sc[tok] : 0.0f, slot);
}

__global__ __launch_bounds__(kSpThreads) void dsa_sel_init_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, uint32_t* __restrict__ ws, long stride,
    int nb, int bs, int topk, int win, int nseq, int s_cols, long pos_s, long cu_s, int row0) {
    const int m  = (int)blockIdx.x;   /* row within the group; cu and pos use the batch row */
    const int mg = m + row0;
    if (threadIdx.x != 0) return;
    uint32_t* st = ws + (long)m * stride;
    int seq = -1;
    for (int i = 0; i < nseq; ++i)
        if (mg >= cu[(long)i * cu_s] && mg < cu[(long)(i + 1) * cu_s]) seq = i;
    const int p = (seq >= 0) ? pos[(long)mg * pos_s] : -1;
    int rem = 0;
    if (seq >= 0 && p >= 0) {
        const int max_tok = nb * bs;
        const int win_lo  = max(0, p - win + 1);
        const int sc_lim  = scores ? min(s_cols, max_tok) : max_tok;
        rem = min(win_lo, sc_lim);
    }
    st[0] = (uint32_t)seq;
    st[1] = (uint32_t)rem;
    st[2] = 0u;
    st[3] = (uint32_t)topk;
    st[6] = (rem <= topk) ? 1u : 0u;   /* no threshold needed: every nonzero key is hi */
    st[7] = 0u;
}

/* Pass `sh` of the radix: this chunk's histogram of the digit, over the keys that match the
 * threshold prefix found so far. */
__global__ __launch_bounds__(kSpThreads) void dsa_sel_hist_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt, uint32_t* __restrict__ ws,
    long stride, long cmax, int bs, long bt_rs, long bt_cs, long s_ld, int sh) {
    __shared__ uint32_t h[256];
    const int c = (int)blockIdx.x, m = (int)blockIdx.y, t = (int)threadIdx.x;
    if ((long)c >= cmax) return;
    const int lane = t & 31;
    uint32_t* st = ws + (long)m * stride;
    const int rem = __builtin_amdgcn_readfirstlane((int)st[1]);
    const uint32_t done = (uint32_t)__builtin_amdgcn_readfirstlane((int)st[6]);
    if (done || c * kSpChunk >= rem) return;
    const int seq = __builtin_amdgcn_readfirstlane((int)st[0]);
    const uint32_t fixed = (uint32_t)__builtin_amdgcn_readfirstlane((int)st[2]);
    const uint32_t mask  = (sh == 24) ? 0u : (0xFFFFFFFFu << (sh + 8));
    const float* sc = scores ? scores + (long)m * s_ld : nullptr;
    const int32_t* tb = bt + (long)seq * bt_rs;
    const int b_lo = c * kSpChunk, b_hi = min(rem, b_lo + kSpChunk);

    h[t] = 0u;
    lds_barrier();
    if (sc != nullptr && (((uintptr_t)sc & 15u) == 0u) && bs == 16 && b_lo + kSpChunk <= rem) {
        const dsa_f4* sc4 = reinterpret_cast<const dsa_f4*>(sc);
        const int g_lo = b_lo >> 2;
        constexpr int kVecU = 4;
        dsa_f4  vv[kVecU];
        int32_t pgs[kVecU];
#pragma unroll
        for (int u = 0; u < kVecU; ++u) {
            const int g = g_lo + u * kSpThreads + t;
            vv[u] = dsa_ldg_f4(sc4 + g);
            int32_t pg = 0;
            if ((lane & 3) == 0) pg = dsa_ldg_i32(tb + (long)(g >> 2) * bt_cs);
            pgs[u] = dsa_quad_bcast0(pg);
        }
        if (sh == 24) {
            uint32_t zero_cnt = 0u;
            auto add_top = [&](float v) __attribute__((always_inline)) {
                const uint32_t u32 = __float_as_uint(v);
                const uint32_t a   = u32 & 0x7FFFFFFFu;
                if (a == 0u) {
                    ++zero_cnt;
                } else if (a < 0x7F800000u) {
                    const uint32_t xm = (uint32_t)((int32_t)u32 >> 31) | 0x80000000u;
                    atomicAdd(&h[(u32 ^ xm) >> 24], 1u);
                }
            };
#pragma unroll
            for (int u = 0; u < kVecU; ++u) {
                if (pgs[u] >= 0) {
                    add_top(vv[u][0]);
                    add_top(vv[u][1]);
                    add_top(vv[u][2]);
                    add_top(vv[u][3]);
                }
            }
            const uint32_t wz = r4d_wave_prefix_u32(zero_cnt, lane);
            if (lane == 31 && wz != 0u) atomicAdd(&h[0x80u], wz);
        } else {
            auto add_sub = [&](float v) __attribute__((always_inline)) {
                const uint32_t k = dsa_key_from_f32(v);
                if (k != 0u && (k & mask) == (fixed & mask))
                    atomicAdd(&h[(k >> sh) & 255u], 1u);
            };
#pragma unroll
            for (int u = 0; u < kVecU; ++u) {
                if (pgs[u] >= 0) {
                    add_sub(vv[u][0]);
                    add_sub(vv[u][1]);
                    add_sub(vv[u][2]);
                    add_sub(vv[u][3]);
                }
            }
        }
    } else {
#pragma unroll
        for (int u = 0; u < kSpItems; ++u) {
            const int b = b_lo + u * kSpThreads + t;
            if (b < b_hi) {
                const uint32_t k = sp_key(sc, tb, bs, bt_cs, b);
                if (k != 0u && (k & mask) == (fixed & mask)) atomicAdd(&h[(k >> sh) & 255u], 1u);
            }
        }
    }
    lds_barrier();
    ws[(long)m * stride + kSpState + (long)c * 256 + t] = h[t];
}

/* The bin of pass `sh` that holds the topk-th key, from the chunk histograms. */
__global__ __launch_bounds__(kSpThreads) void dsa_sel_choose_kernel(
    uint32_t* __restrict__ ws, long stride, int sh) {
    __shared__ uint32_t tot[256], suf[256], wsum[kSelWaves];
    const int m = (int)blockIdx.x, t = (int)threadIdx.x;
    uint32_t* st = ws + (long)m * stride;
    const bool done = st[6] != 0u;   /* uniform across the block */
    if (done) return;
    const int nch = ((int)st[1] + kSpChunk - 1) / kSpChunk;
    uint32_t s = 0;
    for (int c = 0; c < nch; ++c) s += ws[(long)m * stride + kSpState + (long)c * 256 + t];
    tot[t] = s;
    /* Read this pass's state before sel_bin_suffix's barriers: the winning thread below rewrites
     * st[2] / st[3], and a wave reading them after that write would act on the next pass's state. */
    const uint32_t want = st[3], fixed = st[2];
    lds_barrier();
    sel_bin_suffix(tot, suf, wsum);
    if (sh == 24 && suf[0] <= want) {   /* every nonzero key is taken */
        if (t == 0) { st[2] = 0u; st[6] = 1u; }
        return;
    }
    const uint32_t after = (t + 1 < 256) ? suf[t + 1] : 0u;
    if (suf[t] >= want && after < want) {
        st[2] = fixed | ((uint32_t)t << sh);
        st[3] = want - after;
    }
}

/* Hi and tie counts per chunk. */
__global__ __launch_bounds__(kSpThreads) void dsa_sel_cnt_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt, uint32_t* __restrict__ ws,
    long stride, long cmax, int topk, int bs, long bt_rs, long bt_cs, long s_ld) {
    __shared__ uint32_t ch_h, ch_e;
    const int c = (int)blockIdx.x, m = (int)blockIdx.y, t = (int)threadIdx.x;
    if ((long)c >= cmax) return;
    const int lane = t & 31;
    uint32_t* st = ws + (long)m * stride;
    uint32_t* cnt_h = st + kSpState + 256 * cmax;
    uint32_t* cnt_e = cnt_h + cmax;
    const int rem = __builtin_amdgcn_readfirstlane((int)st[1]);
    if (c * kSpChunk >= rem) {
        if (t == 0) { cnt_h[c] = 0u; cnt_e[c] = 0u; }
        return;
    }
    const int seq = __builtin_amdgcn_readfirstlane((int)st[0]);
    const uint32_t T = (uint32_t)__builtin_amdgcn_readfirstlane((int)st[2]);
    const float* sc = scores ? scores + (long)m * s_ld : nullptr;
    const int32_t* tb = bt + (long)seq * bt_rs;
    const int b_lo = c * kSpChunk, b_hi = min(rem, b_lo + kSpChunk);
    const bool all = rem <= topk;
    if (t == 0) { ch_h = 0u; ch_e = 0u; }
    lds_barrier();
    uint32_t lh = 0u, le = 0u;
    if (sc != nullptr && (((uintptr_t)sc & 15u) == 0u) && bs == 16 && b_lo + kSpChunk <= rem) {
        const dsa_f4* sc4 = reinterpret_cast<const dsa_f4*>(sc);
        const int g_lo = b_lo >> 2;
        constexpr int kVecU = 4;
        dsa_f4  vv[kVecU];
        int32_t pgs[kVecU];
#pragma unroll
        for (int u = 0; u < kVecU; ++u) {
            const int g = g_lo + u * kSpThreads + t;
            vv[u] = dsa_ldg_f4(sc4 + g);
            int32_t pg = 0;
            if ((lane & 3) == 0) pg = dsa_ldg_i32(tb + (long)(g >> 2) * bt_cs);
            pgs[u] = dsa_quad_bcast0(pg);
        }
#pragma unroll
        for (int u = 0; u < kVecU; ++u) {
            if (pgs[u] >= 0) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t k = dsa_key_from_f32(vv[u][j]);
                    lh += (k != 0u && (all || k > T)) ? 1u : 0u;
                    le += (k != 0u && !all && k == T) ? 1u : 0u;
                }
            }
        }
    } else {
#pragma unroll
        for (int u = 0; u < kSpItems; ++u) {
            const int b = b_lo + u * kSpThreads + t;
            if (b < b_hi) {
                const uint32_t k = sp_key(sc, tb, bs, bt_cs, b);
                lh += (k != 0u && (all || k > T)) ? 1u : 0u;
                le += (k != 0u && !all && k == T) ? 1u : 0u;
            }
        }
    }
    const uint32_t wh = r4d_wave_prefix_u32(lh, lane);
    const uint32_t we = r4d_wave_prefix_u32(le, lane);
    if (lane == 31) {
        if (wh != 0u) atomicAdd(&ch_h, wh);
        if (we != 0u) atomicAdd(&ch_e, we);
    }
    lds_barrier();
    if (t == 0) { cnt_h[c] = ch_h; cnt_e[c] = ch_e; }
}

/* Exclusive scan of the chunk counts, output tail -1 fill, and length store (fused to avoid a
 * separate finalize kernel launch per decode call). */
__global__ __launch_bounds__(kSpThreads) void dsa_sel_scan_kernel(
    uint32_t* __restrict__ ws, long stride, long cmax, int topk,
    int32_t* __restrict__ slots, int32_t* __restrict__ length, long o_ld, long len_s) {
    __shared__ uint32_t sh_ah;
    const int m = (int)blockIdx.x, t = (int)threadIdx.x;
    uint32_t* st = ws + (long)m * stride;
    if (t == 0) {
        uint32_t* cnt_h = st + kSpState + 256 * cmax;
        uint32_t* cnt_e = cnt_h + cmax;
        uint32_t ah = 0, ae = 0;
        for (long c = 0; c < cmax; ++c) {
            const uint32_t h = cnt_h[c], e = cnt_e[c];
            cnt_h[c] = ah;
            cnt_e[c] = ae;
            ah += h;
            ae += e;
        }
        st[7] = ah;
        sh_ah = ah;
    }
    lds_barrier();
    const int rem = __builtin_amdgcn_readfirstlane((int)st[1]);
    const uint32_t T = (uint32_t)__builtin_amdgcn_readfirstlane((int)st[2]);
    const uint32_t ah = (uint32_t)__builtin_amdgcn_readfirstlane((int)sh_ah);
    const uint32_t total = (rem > topk && T != 0u) ? (uint32_t)topk : ah;
    int32_t* ou = slots + (long)m * o_ld;
    for (int i = (int)total + t; i < topk; i += kSpThreads) ou[i] = -1;
    if (t == 0) length[(long)m * len_s] = (int32_t)total;
}

/* Slots: the chunk's hi keys at its offset, its tie keys at the offset within the tie group. */
__global__ __launch_bounds__(kSpThreads) void dsa_sel_write_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt, uint32_t* __restrict__ ws,
    long stride, long cmax, int topk, int bs, long bt_rs, long bt_cs, long s_ld,
    int32_t* __restrict__ slots, long o_ld) {
    __shared__ uint32_t w_he[kSpItems * kSelWaves];
    const int c = (int)blockIdx.x, m = (int)blockIdx.y, t = (int)threadIdx.x;
    if ((long)c >= cmax) return;
    const int lane = t & 31, wave = __builtin_amdgcn_readfirstlane(t >> 5);
    uint32_t* st = ws + (long)m * stride;
    const int rem = __builtin_amdgcn_readfirstlane((int)st[1]);
    if (c * kSpChunk >= rem) return;
    uint32_t* cnt_h = st + kSpState + 256 * cmax;
    uint32_t* cnt_e = cnt_h + cmax;
    const int seq = __builtin_amdgcn_readfirstlane((int)st[0]);
    const uint32_t T    = (uint32_t)__builtin_amdgcn_readfirstlane((int)st[2]);
    const uint32_t need = (uint32_t)__builtin_amdgcn_readfirstlane((int)st[3]);
    const bool all = rem <= topk;
    const float* sc = scores ? scores + (long)m * s_ld : nullptr;
    const int32_t* tb = bt + (long)seq * bt_rs;
    int32_t* ou = slots + (long)m * o_ld;
    const int b_lo = c * kSpChunk, b_hi = min(rem, b_lo + kSpChunk);

    if (sc != nullptr && (((uintptr_t)sc & 15u) == 0u) && bs == 16 && b_lo + kSpChunk <= rem) {
        const dsa_f4* sc4 = reinterpret_cast<const dsa_f4*>(sc);
        const int g_lo = b_lo >> 2;
        constexpr int kVecU = 4;
        dsa_f4  vv[kVecU];
        int32_t pgs[kVecU];
#pragma unroll
        for (int u = 0; u < kVecU; ++u) {
            const int g = g_lo + u * kSpThreads + t;
            vv[u] = dsa_ldg_f4(sc4 + g);
            int32_t pg = 0;
            if ((lane & 3) == 0) pg = dsa_ldg_i32(tb + (long)(g >> 2) * bt_cs);
            pgs[u] = dsa_quad_bcast0(pg);
        }
        int32_t  base_sl[kVecU];
        uint32_t mask_he[kVecU], pre_he[kVecU];
#pragma unroll
        for (int u = 0; u < kVecU; ++u) {
            const int g = g_lo + u * kSpThreads + t;
            const int32_t pg = pgs[u];
            uint32_t hm = 0u, em = 0u;
            int32_t sl0 = -1;
            if (pg >= 0) {
                sl0 = (pg << 4) | ((g & 3) << 2);
                const uint32_t k0 = dsa_key_from_f32(vv[u][0]);
                const uint32_t k1 = dsa_key_from_f32(vv[u][1]);
                const uint32_t k2 = dsa_key_from_f32(vv[u][2]);
                const uint32_t k3 = dsa_key_from_f32(vv[u][3]);
                hm = ((k0 != 0u && (all || k0 > T)) ? 1u : 0u) |
                     ((k1 != 0u && (all || k1 > T)) ? 2u : 0u) |
                     ((k2 != 0u && (all || k2 > T)) ? 4u : 0u) |
                     ((k3 != 0u && (all || k3 > T)) ? 8u : 0u);
                em = ((k0 != 0u && !all && k0 == T) ? 1u : 0u) |
                     ((k1 != 0u && !all && k1 == T) ? 2u : 0u) |
                     ((k2 != 0u && !all && k2 == T) ? 4u : 0u) |
                     ((k3 != 0u && !all && k3 == T) ? 8u : 0u);
            }
            const uint32_t ch = (uint32_t)__builtin_popcount(hm);
            const uint32_t ce = (uint32_t)__builtin_popcount(em);
            const uint32_t pk = ch | (ce << 16);
            const uint32_t ipk = r4d_wave_prefix_u32(pk, lane);
            pre_he[u] = ipk - pk;
            if (lane == 31) w_he[u * kSelWaves + wave] = ipk;
            base_sl[u] = sl0;
            mask_he[u] = hm | (em << 4);
        }
        lds_barrier();
        uint32_t off_he[kVecU], tot_he[kVecU];
        sel_scan4_waves(w_he, lane, wave, off_he, tot_he);
        if ((tot_he[0] | tot_he[1] | tot_he[2] | tot_he[3]) != 0u) {
            uint32_t run_h = (uint32_t)__builtin_amdgcn_readfirstlane((int)cnt_h[c]);
            uint32_t run_e = (uint32_t)__builtin_amdgcn_readfirstlane((int)cnt_e[c]);
#pragma unroll
            for (int u = 0; u < kVecU; ++u) {
                const uint32_t mhe = mask_he[u];
                if (mhe != 0u) {
                    const uint32_t hm = mhe & 15u, em = mhe >> 4;
                    uint32_t cur_h = run_h + (off_he[u] & 0xFFFFu) + (pre_he[u] & 0xFFFFu);
                    uint32_t cur_e = run_e + (off_he[u] >> 16) + (pre_he[u] >> 16);
                    const int32_t sl0 = base_sl[u];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if ((hm >> j) & 1u) {
                            if (cur_h < (uint32_t)topk) ou[cur_h] = sl0 + j;
                            ++cur_h;
                        } else if ((em >> j) & 1u) {
                            if (cur_e < need) ou[(uint32_t)topk - need + cur_e] = sl0 + j;
                            ++cur_e;
                        }
                    }
                }
                run_h += tot_he[u] & 0xFFFFu;
                run_e += tot_he[u] >> 16;
            }
        }
        return;
    }

    uint32_t mh[kSpItems], me[kSpItems];
#pragma unroll
    for (int u = 0; u < kSpItems; ++u) {
        const int b = b_lo + u * kSpThreads + t;
        uint32_t k = 0u;
        if (b < b_hi) k = sp_key(sc, tb, bs, bt_cs, b);
        const bool hi = (k != 0u) && (all || k > T);
        const bool eq = (k != 0u) && !all && (k == T);
        mh[u] = (uint32_t)__ballot(hi);
        me[u] = (uint32_t)__ballot(eq);
        if (lane == 0)
            w_he[u * kSelWaves + wave] = (uint32_t)__popc(mh[u]) | ((uint32_t)__popc(me[u]) << 16);
    }
    lds_barrier();
    uint32_t run_h = (uint32_t)__builtin_amdgcn_readfirstlane((int)cnt_h[c]);
    uint32_t run_e = (uint32_t)__builtin_amdgcn_readfirstlane((int)cnt_e[c]);
    const uint32_t below = (1u << lane) - 1u;
#pragma unroll
    for (int u = 0; u < kSpItems; ++u) {
        uint32_t off_he = 0u, tot_he = 0u;
#pragma unroll
        for (int w = 0; w < kSelWaves; ++w) {
            const uint32_t ch = w_he[u * kSelWaves + w];
            if (w < wave) off_he += ch;
            tot_he += ch;
        }
        const int b = b_lo + u * kSpThreads + t;
        if (b < b_hi) {
            const bool hi = (mh[u] >> lane) & 1u;
            const bool eq = (me[u] >> lane) & 1u;
            const uint32_t rh = run_h + (off_he & 0xFFFFu) + (uint32_t)__popc(mh[u] & below);
            const uint32_t re = run_e + (off_he >> 16) + (uint32_t)__popc(me[u] & below);
            if (hi && rh < (uint32_t)topk) {
                const int32_t pg = tb[(long)(bs == 16 ? (b >> 4) : (b / bs)) * bt_cs];
                ou[rh] = (pg >= 0) ? (int32_t)(pg * bs + (bs == 16 ? (b & 15) : (b % bs))) : -1;
            }
            if (eq && re < need) {
                const int32_t pg = tb[(long)(bs == 16 ? (b >> 4) : (b / bs)) * bt_cs];
                ou[(uint32_t)topk - need + re] =
                    (pg >= 0) ? (int32_t)(pg * bs + (bs == 16 ? (b & 15) : (b % bs))) : -1;
            }
        }
        run_h += tot_he & 0xFFFFu;
        run_e += tot_he >> 16;
    }
}

/* The split pipeline (dsa_sel_*_kernel) for one batch of rows; see the kernels above. */
static int select_split_launch(const RadArgs* a, RadStream s, const float* scores,
                               const int32_t* bt, const int32_t* pos, const int32_t* cu,
                               int32_t* slots, int32_t* length, int nb, int bs, int topk, int win,
                               int nseq, int s_cols, long s_ld, long bt_rs, long bt_cs, long o_ld,
                               long pos_s, long cu_s, long len_s, long M, int row0) {
    const long cmax   = sp_cmax(nb, bs);
    const long stride = sp_stride(cmax);
    const unsigned cx = r4d_cliff_rows((uint32_t)cmax, (uint32_t)M, (uint32_t)(kSpThreads / 32));
    uint32_t* ws      = (uint32_t*)a->scratch;
    int rc = R4D_EMIT(s, dsa_sel_init_kernel, dim3((unsigned)M), dim3(kSpThreads), 0, scores,
                      pos, cu, ws, stride, nb, bs, topk, win, nseq, s_cols, pos_s, cu_s, row0);
    if (rc != RAD_OK) return rc;
    for (int sh = 24; sh >= 0; sh -= 8) {
        rc = R4D_EMIT(s, dsa_sel_hist_kernel, dim3(cx, (unsigned)M), dim3(kSpThreads),
                      0, scores, bt, ws, stride, cmax, bs, bt_rs, bt_cs, s_ld, sh);
        if (rc != RAD_OK) return rc;
        rc = R4D_EMIT(s, dsa_sel_choose_kernel, dim3((unsigned)M), dim3(kSpThreads), 0, ws, stride,
                      sh);
        if (rc != RAD_OK) return rc;
    }
    rc = R4D_EMIT(s, dsa_sel_cnt_kernel, dim3(cx, (unsigned)M), dim3(kSpThreads), 0,
                  scores, bt, ws, stride, cmax, topk, bs, bt_rs, bt_cs, s_ld);
    if (rc != RAD_OK) return rc;
    rc = R4D_EMIT(s, dsa_sel_scan_kernel, dim3((unsigned)M), dim3(kSpThreads), 0, ws, stride, cmax,
                  topk, slots, length, o_ld, len_s);
    if (rc != RAD_OK) return rc;
    return R4D_EMIT(s, dsa_sel_write_kernel, dim3(cx, (unsigned)M), dim3(kSpThreads), 0,
                    scores, bt, ws, stride, cmax, topk, bs, bt_rs, bt_cs, s_ld, slots, o_ld);
}

/* The engine sizes scratch from the op's params alone (no tensors), so this is sized for the
 * largest table the split serves: kSpMaxChunks chunks, 1M tokens. The launch takes the split only
 * when the scratch it got covers the table's own chunk count; a longer table takes the batched
 * kernel. */
constexpr long kSpMaxChunks = (1l << 20) / kSpChunk;
extern "C" int64_t r4d_rad_dsa_token_select_nemo_scratch(const RadArgs* a) {
    const long M = (long)r4d_geti_or(a, "M", 0);
    if (M < 1 || M > 32) return 0;
    return (int64_t)M * sp_stride(kSpMaxChunks) * 4;
}

static int token_select_impl(const RadArgs* a, RadStream s, bool batched) {
    if (!a || !a->t || a->n_t < 6) return R4D_NO(RAD_E_INVAL);
    const RadTensor* scores = r4d_opt(a, 0);
    const RadTensor* bt     = r4d_opt(a, 1);
    const RadTensor* pos    = r4d_opt(a, 2);
    const RadTensor* cu     = r4d_opt(a, 3);
    const RadTensor* slots  = r4d_opt(a, 4);
    const RadTensor* length = r4d_opt(a, 5);
    if (!bt || !pos || !cu || !slots || !length) return R4D_NO(RAD_E_INVAL);

    if ((scores && !is_f32(scores)) || !is_i32(bt) || !is_i32(pos) || !is_i32(cu) ||
        !is_i32(slots) || !is_i32(length))
        return R4D_NO(RAD_E_DTYPE);

    const long M_t    = pos->rank >= 1 ? (long)pos->shape[0] : 0;
    const long M_p    = (long)r4d_geti_or(a, "M", M_t);
    const long M      = std::min(M_t, M_p);
    const long topk   = (long)r4d_geti_or(a, "topk", 0);
    const long win    = (long)r4d_geti_or(a, "window", -1);
    const long bs     = (long)r4d_geti_or(a, "block_size", 0);
    const long seqs_p = (long)r4d_geti_or(a, "seqs", 0);
    if (M_t < 1 || M_p < 1 || M < 1 || M > 65535 || topk < 1 || win < 0 || bs < 1 || seqs_p < 1)
        return R4D_NO(RAD_E_SHAPE);

    if (bt->rank != 2 || bt->shape[0] < 1 || bt->shape[0] > INT_MAX || bt->shape[1] < 1 ||
        bt->stride[1] < 1 || bt->stride[0] < bt->shape[1] * bt->stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (cu->rank != 1 || cu->shape[0] != bt->shape[0] + 1 || cu->stride[0] < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (pos->rank != 1 || pos->shape[0] < M || pos->stride[0] < 1) return R4D_NO(RAD_E_SHAPE);
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < topk + win ||
        slots->stride[1] != 1 || slots->stride[0] < topk + win)
        return R4D_NO(RAD_E_SHAPE);
    if (length->rank != 1 || length->shape[0] < M || length->stride[0] < 1)
        return R4D_NO(RAD_E_SHAPE);
    const long max_tok = (long)bt->shape[1] * bs;
    long s_cols = 0, s_ld = 0;
    if (scores) {
        if (scores->rank == 2) {
            if (scores->shape[0] < M || scores->shape[1] < 1 ||
                scores->stride[1] != 1 || scores->stride[0] < scores->shape[1])
                return R4D_NO(RAD_E_SHAPE);
            s_cols = (long)scores->shape[1];
            s_ld   = (long)scores->stride[0];
        } else if (scores->rank == 1) {
            if (bt->shape[1] > INT_MAX / bs || max_tok < 1 ||
                scores->stride[0] != 1 || (long)scores->shape[0] < M * max_tok)
                return R4D_NO(RAD_E_SHAPE);
            s_cols = max_tok;
            s_ld   = max_tok;
        } else {
            return R4D_NO(RAD_E_SHAPE);
        }
    }

    const long sc_lim  = scores ? std::min<long>(s_cols, max_tok) : max_tok;
    int cap = (M <= kSelMaxM) ? select_lds_cap() : 0;
    if ((long)cap > sc_lim) cap = (int)sc_lim;

    /* NemoChonk with scratch: the row over many blocks; without, the single-block kernel */
    if (batched && sel_split(M, (long)bt->shape[1], bs, win) && a->scratch &&
        a->scratch_bytes >= M * sp_stride(sp_cmax((long)bt->shape[1], bs)) * 4) {
        for (long g0 = 0; g0 < M; g0 += kSpGroup) {
            const long gm = std::min(M - g0, (long)kSpGroup);
            const int rc = select_split_launch(
                a, s, scores ? (const float*)scores->data + g0 * s_ld : nullptr,
                (const int32_t*)bt->data, (const int32_t*)pos->data, (const int32_t*)cu->data,
                (int32_t*)slots->data + g0 * (long)slots->stride[0],
                (int32_t*)length->data + g0 * (long)length->stride[0], (int)bt->shape[1], (int)bs,
                (int)topk, (int)win, (int)bt->shape[0], (int)s_cols, s_ld, (long)bt->stride[0],
                (long)bt->stride[1], (long)slots->stride[0], (long)pos->stride[0],
                (long)cu->stride[0], (long)length->stride[0], gm, (int)g0);
            if (rc != RAD_OK) return rc;
        }
        return RAD_OK;
    }
    if (batched) {
        const TokenSelectArgs sargs{
            scores ? (const float*)scores->data : nullptr,
            (const int32_t*)bt->data, (const int32_t*)pos->data,
            (const int32_t*)cu->data, (int32_t*)slots->data,
            (int32_t*)length->data,
            s_ld, (long)bt->stride[0], (long)bt->stride[1], (long)slots->stride[0],
            (long)pos->stride[0], (long)cu->stride[0], (long)length->stride[0],
            (int)M, (int)bt->shape[1], (int)bs, (int)topk, (int)win, (int)bt->shape[0],
            (int)s_cols
        };
        const bool chain = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;
        const bool one_pass = scores != nullptr && topk == 2048 && win == 0 && bs == 16 &&
                              (((uintptr_t)scores->data & 15u) == 0u) && ((s_ld & 3L) == 0L) &&
                              sc_lim >= kSel1MinCols;
        if (chain && one_pass)
            return R4D_EMIT(s, dsa_token_select_1pass_kernel<r4dchain>, dim3((unsigned)M),
                            dim3(kSel1Threads), 0, sargs);
        if (chain)
            return R4D_EMIT(s, dsa_token_select_batched_kernel<r4dchain>, dim3((unsigned)M),
                            dim3(kSelThreads), 0, sargs);
        if (one_pass) {
            const unsigned gx1 = r4d_cliff_rows((uint32_t)M, 1u, (uint32_t)(kSel1Threads / 32));
            return R4D_EMIT(s, dsa_token_select_1pass_kernel<R4dUnchained>, dim3(gx1),
                            dim3(kSel1Threads), 0, sargs);
        }
        const unsigned gx = r4d_cliff_rows((uint32_t)M, 1u, (uint32_t)(kSelThreads / 32));
        return R4D_EMIT(s, dsa_token_select_batched_kernel<R4dUnchained>, dim3(gx),
                        dim3(kSelThreads), 0, sargs);
    }
    const unsigned gx = r4d_cliff_rows((uint32_t)M, 1u, (uint32_t)(kSelThreads / 32));
    return R4D_EMIT(s, dsa_token_select_kernel, dim3(gx), dim3(kSelThreads),
                    (size_t)cap * sizeof(uint32_t),
                    scores ? (const float*)scores->data : nullptr,
                    (const int32_t*)bt->data, (const int32_t*)pos->data,
                    (const int32_t*)cu->data, (int32_t*)slots->data, (int32_t*)length->data,
                    (int)M, (int)bt->shape[1], (int)bs, (int)topk, (int)win, (int)bt->shape[0],
                    (int)s_cols, s_ld, (long)bt->stride[0], (long)bt->stride[1],
                    (long)slots->stride[0], (long)pos->stride[0], (long)cu->stride[0],
                    (long)length->stride[0], cap);
}

extern "C" int r4d_rad_dsa_token_select(const RadArgs* a, RadStream s) {
    return token_select_impl(a, s, false);
}

extern "C" int r4d_rad_dsa_token_select_nemo(const RadArgs* a, RadStream s) {
    return token_select_impl(a, s, true);
}

extern "C" int64_t r4d_rad_mla_attn_sparse_scratch(const RadArgs* a) {
    const long heads = (long)r4d_geti_or(a, "heads", 0);
    long rows        = (long)r4d_geti_or(a, "M", 0);
    if (rows <= 0 && r4d_opt(a, 0)) rows = (long)r4d_opt(a, 0)->shape[0];
    if (heads < 1 || heads > 64 || rows < 1) return 0;
    const long cap = std::min(rows, (long)kMlaSplitMaxRows);
    return (int64_t)cap * heads * mla_sparse_splits(heads) * kMlaPart * 4;
}

extern "C" int r4d_rad_mla_attn_sparse(const RadArgs* a, RadStream s) {
    const RadTensor* q     = r4d_opt(a, 0);
    const RadTensor* qr    = r4d_opt(a, 1);
    const RadTensor* kv    = r4d_opt(a, 2);
    const RadTensor* slots = r4d_opt(a, 3);
    const RadTensor* len   = r4d_opt(a, 4);
    const RadTensor* sinks = r4d_opt(a, 5);
    const RadTensor* out   = r4d_opt(a, 6);
    if (!q || !kv || !slots || !len || !out) return R4D_NO(RAD_E_INVAL);

    const long M_t   = q->rank >= 2 ? (long)q->shape[0] : 0;
    const long M_p   = (long)r4d_geti_or(a, "M", M_t);
    const long M     = std::min(M_t, M_p);
    const long heads = (long)r4d_geti_or(a, "heads", 0);
    const long L     = (long)r4d_geti_or(a, "latent_dim", 0);
    const long R     = (long)r4d_geti_or(a, "rope_dim", 0);
    const long bs    = (long)r4d_geti_or(a, "block_size", 0);
    const float scale = (float)r4d_getf(a, "scale", 0.0);
    const char* kvd   = r4d_gets(a, "kv_dtype");

    const bool i8_kv = kvd && !std::strcmp(kvd, "i8");
    if (kvd && *kvd && !i8_kv && std::strcmp(kvd, "bf16"))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (R > 0 && !qr) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(q) || !(i8_kv ? is_i8(kv) : is_bf16(kv)) ||
        !is_bf16(out) || (R > 0 && !is_bf16(qr)) || !is_i32(slots) || !is_i32(len) ||
        (sinks && !is_f32(sinks) && !is_bf16(sinks)))
        return R4D_NO(RAD_E_DTYPE);

    if (M_t < 1 || M_p < 1 || M < 1 || M > 65535 || heads < 1 || heads > 64 || L != kMlaD ||
        (R != 0 && R != kMlaRD) || bs < 1 || bs > 256)
        return R4D_NO(RAD_E_SHAPE);
    if (!std::isfinite(scale) || scale <= 0.0f) return R4D_NO(RAD_E_INVAL);

    long q_r = 0, q_h = 0, qr_r = 0, qr_h = 0, o_r = 0, o_h = 0;
    if (!parse_head_mat_bf16(q, M, heads, L, &q_r, &q_h)) return R4D_NO(RAD_E_SHAPE);
    if (R > 0 && !parse_head_mat_bf16(qr, M, heads, R, &qr_r, &qr_h)) return R4D_NO(RAD_E_SHAPE);
    if (!parse_head_mat_bf16(out, M, heads, L, &o_r, &o_h)) return R4D_NO(RAD_E_SHAPE);

    const long row_elems = L + R + (i8_kv ? 4 : 0);
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] < row_elems || kv->stride[3] != 1 || kv->stride[2] < row_elems ||
        kv->stride[0] < bs * kv->stride[2])
        return R4D_NO(RAD_E_SHAPE);
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < 1 ||
        slots->stride[1] < 1 || slots->stride[0] < slots->shape[1] * slots->stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (len->rank != 1 || len->shape[0] < M || len->stride[0] < 1) return R4D_NO(RAD_E_SHAPE);
    if (sinks && (sinks->rank != 1 || sinks->shape[0] < heads || sinks->stride[0] < 1))
        return R4D_NO(RAD_E_SHAPE);

    const long sc_slots = (a && a->scratch) ? (long)(a->scratch_bytes / (kMlaPart * 4)) : 0;
    int splits = mla_sparse_splits(heads);
    if (M * heads * splits > sc_slots) splits = (int)std::max(1l, sc_slots / (M * heads));

    MlaSparseMeta m{};
    m.q         = (const uint16_t*)q->data;
    m.q_rope    = (R > 0) ? (const uint16_t*)qr->data : nullptr;
    m.kv        = kv->data;
    m.slots     = (const int32_t*)slots->data;
    m.len       = (const int32_t*)len->data;
    m.sinks     = sinks ? sinks->data : nullptr;
    m.scratch   = splits > 1 ? a->scratch : nullptr;
    m.out       = (uint16_t*)out->data;
    m.rows      = (int)M;
    m.heads     = (int)heads;
    m.bs        = (int)bs;
    m.max_sel   = (int)slots->shape[1];
    m.splits    = splits;
    m.max_slots = (long)kv->shape[0] * bs;
    m.q_r       = q_r;
    m.q_h       = q_h;
    m.qr_r      = qr_r;
    m.qr_h      = qr_h;
    m.o_r       = o_r;
    m.o_h       = o_h;
    m.kv_p      = (long)kv->stride[0];
    m.kv_t      = (long)kv->stride[2];
    m.sl_r      = (long)slots->stride[0];
    m.sl_c      = (long)slots->stride[1];
    m.ln_s      = (long)len->stride[0];
    m.sk_s      = sinks ? (long)sinks->stride[0] : 0l;
    m.scale     = scale;

    const bool has_rope  = R > 0;
    const bool has_sink  = sinks != nullptr;
    const bool sink_bf16 = sinks && is_bf16(sinks);

    /* A prefill chunk: one 16/32/48/64-head WMMA workgroup a row (r4d_latent_mqa_wmma.h). */
    const bool kv_ok = i8_kv
        ? r4d_lmqa::aligned4_b(kv->data, (long)kv->stride[0], (long)kv->stride[2])
        : r4d_lmqa::aligned16(kv->data, (long)kv->stride[0], (long)kv->stride[2]);
    if (M >= r4d_lmqa::kMinRows && r4d_lmqa::heads_ok(heads) &&
        (long)kv->shape[0] * bs <= INT_MAX &&
        r4d_lmqa::aligned16(q->data, q_r, q_h) && r4d_lmqa::aligned16(out->data, o_r, o_h) &&
        kv_ok && (!has_rope || r4d_lmqa::aligned16(qr->data, qr_r, qr_h))) {
        auto launch_wmma = [&](auto kv_t) -> int {
            using K = decltype(kv_t);
            constexpr bool kI8 = std::is_same_v<K, int8_t>;
            typename MlaSparseSrc<K>::Meta w{};
            w.c.q      = m.q;
            w.c.q_rope = m.q_rope;
            w.c.out    = m.out;
            w.c.sinks  = m.sinks;
            w.c.q_r    = q_r;  w.c.q_h  = q_h;
            w.c.qr_r   = qr_r; w.c.qr_h = qr_h;
            w.c.o_r    = o_r;  w.c.o_h  = o_h;
            w.c.sk_s   = m.sk_s;
            w.c.scale  = scale;
            w.kv        = (const K*)m.kv;
            w.slots     = m.slots;
            w.len       = m.len;
            w.bs        = (int)bs;
            w.max_sel   = m.max_sel;
            w.max_slots = (int)m.max_slots;
            w.kv_p = m.kv_p; w.kv_t = m.kv_t; w.sl_r = m.sl_r; w.sl_c = m.sl_c; w.ln_s = m.ln_s;
            auto wl = [&](auto hh, auto rp, auto sk) -> int {
                constexpr int HH = decltype(hh)::value, RP = decltype(rp)::value, SK = decltype(sk)::value;
                return R4D_EMIT(s, (r4d_lmqa::latent_mqa_wmma<MlaSparseSrc<K>, HH, RP, SK, kI8>),
                                dim3((unsigned)M), dim3(r4d_lmqa::wmma_threads(HH)), 0, w);
            };
            auto wh = [&](auto rp, auto sk) -> int {
                if (heads == 16) return wl(std::integral_constant<int, 16>{}, rp, sk);
                if (heads == 32) return wl(std::integral_constant<int, 32>{}, rp, sk);
                if (heads == 48) return wl(std::integral_constant<int, 48>{}, rp, sk);
                return wl(std::integral_constant<int, 64>{}, rp, sk);
            };
            using R0 = std::integral_constant<int, 0>;
            using R64 = std::integral_constant<int, 64>;
            using S0 = std::integral_constant<int, 0>;
            using S1 = std::integral_constant<int, 1>;
            using S2 = std::integral_constant<int, 2>;
            if (has_rope) return !has_sink ? wh(R64{}, S0{}) : sink_bf16 ? wh(R64{}, S2{}) : wh(R64{}, S1{});
            return !has_sink ? wh(R0{}, S0{}) : sink_bf16 ? wh(R0{}, S2{}) : wh(R0{}, S1{});
        };
        if (i8_kv) return launch_wmma(int8_t{});
        return launch_wmma(uint16_t{});
    }

    const unsigned hg  = (unsigned)((heads + 3) / 4);
    const unsigned agx = r4d_cliff_rows((uint32_t)M, hg * (unsigned)splits, 4u);
    const unsigned mgx = r4d_cliff_rows((uint32_t)M, hg, 4u);
    const dim3 agrid(agx, hg, (unsigned)splits);
    const dim3 mgrid(mgx, hg);

    auto launch = [&](auto kv_t, auto rp, auto hs, auto sb) -> int {
        using K = decltype(kv_t);
        constexpr bool HR = decltype(rp)::value;
        constexpr bool HS = decltype(hs)::value;
        constexpr bool SB = decltype(sb)::value;
        const int rc = R4D_EMIT(s, (attend_mla_sparse<K, HR, HS, SB>), agrid, dim3(128), 0, m);
        if (rc != RAD_OK || splits <= 1) return rc;
        return R4D_EMIT(s, (merge_mla_sparse<HS, SB>), mgrid, dim3(128), 0, m);
    };

    auto dispatch = [&](auto kv_t) -> int {
        if (has_rope) {
            if (!has_sink) return launch(kv_t, std::true_type{}, std::false_type{}, std::false_type{});
            if (sink_bf16) return launch(kv_t, std::true_type{}, std::true_type{}, std::true_type{});
            return launch(kv_t, std::true_type{}, std::true_type{}, std::false_type{});
        } else {
            if (!has_sink) return launch(kv_t, std::false_type{}, std::false_type{}, std::false_type{});
            if (sink_bf16) return launch(kv_t, std::false_type{}, std::true_type{}, std::true_type{});
            return launch(kv_t, std::false_type{}, std::true_type{}, std::false_type{});
        }
    };
    if (i8_kv) return dispatch(int8_t{});
    return dispatch(uint16_t{});
}
