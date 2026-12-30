/* r3d_ernie_dsa.hip -- ERNIE-5.5 D-layer token-level Lightning Indexer & sparse Absorbed MLA,
 * ported from libr4d/r4d_ernie_dsa.hip for RDNA3:
 *   - r3d_rad_dsa_index_store: scatter token-level FP8 keys + F32 scales into paged U8 KV cache,
 *     or, given a BF16 key and norm_w, normalise and quantise it first (the fused mode)
 *   - r3d_rad_dsa_token_score: 16/32/48/64-head FP8 token indexer scoring over causal remote
 *     tokens
 *   - r3d_rad_dsa_token_select: deterministic 4-pass radix top-k union local window -> slots
 *   - r3d_rad_mla_attn_sparse (+ scratch): sparse latent MQA over physical slots + optional
 *     rope/sink
 *
 * RDNA4 -> RDNA3, and what this unit does NOT carry:
 *
 *   - dsa_token_score's FP8 dot products ride WMMA in libr4d (v_wmma 16x16x16 fp8, a gfx12
 *     unit); gfx11 has no fp8 matrix unit. The dot is vectorised as in r3d_dsa.hip: every E4M3
 *     code decodes exactly to f32 (r3d_codecs.h), the products are exact, only the accumulation
 *     order differs. The kernel keeps libr4d's structure: the query and key tiles stage into the
 *     same 136-byte-pitch LDS rows, per-head ReLU then the gate fold, the waves' partials merge
 *     in wave order, the causal-remote window and the dead-key -INFINITY paths are the library's
 *     own, and the rebase kernel is verbatim.
 *   - mla_attn_sparse's prefill fast path (M >= 64 at an aligned 16/32/48/64-head geometry) is
 *     libr4d's WMMA form of r4d_latent_mqa_wmma.h -- the same fragment-rewrite wall as mla_attn's
 *     matrix/rows rows (r3d_mla.hip's header says why). The wave kernel below is libr4d's own
 *     fallback at every other geometry and serves all of them here, at the row's band: same
 *     online softmax, same f32 partials and split merge, same arithmetic the oracle checks.
 *
 * dsa_index_store, dsa_token_select (single-block radix top-k plus the split long-context path)
 * and the sparse wave kernels
 * port verbatim but for the launch path (r4d_emit -> DSA_EMIT), the helper renames (r4d_wave_sum
 * -> wave_sum, r4d_wave_prefix_u32 -> wave_prefix_u32) and the wave suffix scan, which libr3d
 * keeps in its halo header and is restated here as a local helper (the same DPP butterflies).
 */
#include "r3d.h"
#include "r3d_args.h"
#include "r3d_common.h"
#include "r3d_codecs.h"
#include "r3d_launch.h"
#include "r3d_plugin.h"

#include <hip/hip_runtime.h>

#include <algorithm>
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
/* A wave's inclusive suffix sum in registers (libr4d's r4d_wave_suffix_u32, the same DPP
 * row_shl butterflies; libr3d keeps its copy in the halo header, which this unit does not pull
 * in). Lane L ends with the sum over lanes L..31. Integer sums, so combine order is free. */
__device__ __forceinline__ uint32_t wave_suffix_u32(uint32_t x, int lane) {
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x101, 0xF, 0xF, true);   /* row_shl:1 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x102, 0xF, 0xF, true);   /* row_shl:2 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x104, 0xF, 0xF, true);   /* row_shl:4 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x108, 0xF, 0xF, true);   /* row_shl:8 */
    const uint32_t hi = (uint32_t)__builtin_amdgcn_readlane((int)x, 16);
    return lane < 16 ? x + hi : x;
}
/* The launch r4d_emit gives: status from hipGetLastError, returned straight from the body. */
#define DSA_EMIT(stream, kern, grid, block, ...)                                           \
    do {                                                                                   \
        kern<<<grid, block, 0, (hipStream_t)stream>>>(__VA_ARGS__);                        \
        if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;                          \
    } while (0)
/* The launch with a dynamic-LDS byte count, for the radix select's stage. */
#define DSA_EMIT_S(stream, kern, grid, block, smem, ...)                                   \
    do {                                                                                   \
        kern<<<grid, block, smem, (hipStream_t)stream>>>(__VA_ARGS__);                     \
        if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;                          \
    } while (0)

/* ====================================================================== dsa_index_store */

__global__ __launch_bounds__(128) void dsa_index_store_kernel(
    const uint8_t* __restrict__ k, const float* __restrict__ ks,
    const int32_t* __restrict__ sm, uint8_t* __restrict__ cache,
    int M, int bs, long pages, long kp, long ksp, long smp, long cp, long ct) {
    const int lane = (int)threadIdx.x & 31;
    const int m    = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (m >= M) return;

    const int32_t slot = sm[(long)m * smp];
    if (slot < 0 || (long)slot >= pages * bs) return;

    const long page = (long)(slot / bs), off = (long)(slot % bs);
    uint8_t* dst    = cache + page * cp + off * ct;
    const uint32_t w = bytes4(k + (long)m * kp + lane * 4);
    *(uint32_t*)(dst + lane * 4) = w;
    if (lane == 0) *(float*)(dst + 128) = ks[(long)m * ksp];
}

/* The fused BF16 mode (a BF16 key with norm_w; libr4d's dsa_index_store_fused_kernel, unchained):
 * LayerNorm over the 128 columns, a BF16 rounding, one power-of-two scale a row with E4M3 codes,
 * the paged scatter, and an optional BF16-to-F32 cast of the gate. A row whose slot is out of
 * range still casts its gate. */
__global__ __launch_bounds__(128) void dsa_index_store_fused_kernel(
    const uint16_t* __restrict__ k, const int32_t* __restrict__ sm, uint8_t* __restrict__ cache,
    const float* __restrict__ norm_w, const float* __restrict__ norm_b,
    const uint16_t* __restrict__ gate_in, float* __restrict__ gate_out,
    int M, int bs, int gate_cols, float eps, long pages, long kp, long smp, long cp, long ct,
    long gip, long gop) {
    const int lane = (int)threadIdx.x & 31;
    const int m    = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (m >= M) return;

    if (gate_in && gate_out)
        for (int j = lane; j < gate_cols; j += 32)
            gate_out[(long)m * gop + j] = bf16w_lo(ldg_u16(gate_in + (long)m * gip + j));

    const int32_t slot = sm[(long)m * smp];
    if (slot < 0 || (long)slot >= pages * bs) return;

    const uint16_t* xp = k + (long)m * kp + lane * 4;
    float x[4], y[4];
    for (int j = 0; j < 4; ++j) x[j] = bf16w_lo(ldg_u16(xp + j));
    const float mean = wave_sum((x[0] + x[1]) + (x[2] + x[3])) * (1.0f / 128.0f);
    for (int j = 0; j < 4; ++j) x[j] -= mean;
    const float var =
        wave_sum((x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3])) * (1.0f / 128.0f);
    const float inv_std = rsqrtf(var + eps);
    float amax = 0.0f;
    for (int j = 0; j < 4; ++j) {
        float v = x[j] * inv_std * norm_w[lane * 4 + j];
        if (norm_b) v += norm_b[lane * 4 + j];
        y[j] = bf16w_hi(bf16_hi_rne(v));
        amax = fmaxf(amax, fabsf(y[j]));
    }
    amax = wave_max(amax);
    /* ceil to a power of two on the exponent bits, as the reference does */
    const float sc = __uint_as_float((__float_as_uint(amax / 448.0f) + 0x7FFFFFu) & 0x7F800000u);
    const float inv = sc == 0.0f ? 0.0f : 1.0f / sc;
    uint32_t w = 0;
    for (int j = 0; j < 4; ++j)
        w |= (uint32_t)f32_to_e4m3(fminf(fmaxf(y[j] * inv, -448.0f), 448.0f)) << (8 * j);

    const long page = (long)(slot / bs), off = (long)(slot % bs);
    uint8_t* dst    = cache + page * cp + off * ct;
    *(uint32_t*)(dst + lane * 4) = w;
    if (lane == 0) *(float*)(dst + 128) = sc;
}

/* ====================================================================== dsa_token_score */

struct TokenScoreMeta {
    long qr, qh, qsr, qsc, gr, gc, kp, kt, btr, btc, cur, pos_s, op;
    int  rows, cols, seqs, pages, bs, window, row0;
    float norm;
    int  kiter;   /* key tiles a block */
};

__global__ __launch_bounds__(64) void dsa_rebase_cu_kernel(const int32_t* __restrict__ cu,
                                                            int32_t* __restrict__ out,
                                                            long cs, long os, int n, int row0) {
    for (int i = (int)threadIdx.x; i < n; i += (int)blockDim.x)
        out[(long)i * os] = cu[(long)i * cs] - row0;
}

/* A block takes `kiter` consecutive tiles of 16 * TILES keys of one row (1 at decode, so a short
 * row still spreads over the device); the row's queries are staged once. Each key's score is
 * computed exactly as with one tile a block, with the vectorised FP8 dot of this unit's header. */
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
    const int wave = tid >> 5;
    const int r    = (int)blockIdx.y;
    const int tb   = (int)blockIdx.x * m.kiter * kScoreKeys;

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

    if (tid < HEADS)
        coeffs[tid] = qs[(long)r * m.qsr + (long)tid * m.qsc] *
                      gate[(long)r * m.gr + (long)tid * m.gc];

    for (int j = tid; j < HEADS * 32; j += kThreads) {
        const int h = j >> 5;
        const int d = (j & 31) * 4;
        *(uint32_t*)(qa + h * 136 + d) = bytes4(q + (long)r * m.qr + (long)h * m.qh + d);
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

        /* The vectorised dot: one thread a (wave, key) pair, the wave's 16 heads' relu(dot)*coeff
         * summed in head order -- the same terms the WMMA fragment exchange added, in a different
         * f32 order. */
        for (int i = tid; i < kWaves * kScoreKeys; i += kThreads) {
            const int w = i / kScoreKeys, t = i % kScoreKeys;
            float val = 0.0f;
            for (int hh = 0; hh < 16; ++hh) {
                const int h = w * 16 + hh;
                float dot = 0.0f;
                /* Dword LDS reads and the pair fp8 decode. The row pitch 136 is a multiple of
                 * four and the rows are 16-aligned, so h*136 + 4*j is dword-aligned; the four
                 * adds per dword run in d order -- pair 0 for d = 4j, 4j+1, pair 1 for 4j+2,
                 * 4j+3 -- so the f32 add sequence is exactly the scalar loop's. The decoded
                 * values are the same exact f32 the per-byte software decode produced (the pk
                 * convert is exact for E4M3, and the fallback is e4m3_to_f32 itself), so the
                 * accumulation order and the bits are unchanged -- only the instruction count
                 * drops. */
                for (int j = 0; j < 32; ++j) {
                    const uint32_t a = *reinterpret_cast<const uint32_t*>(qa + h * 136 + 4 * j);
                    const uint32_t b = *reinterpret_cast<const uint32_t*>(kb + t * 136 + 4 * j);
                    const float2 a0 = ds_e4m3x2<false>(a);    /* d = 4j, 4j + 1     */
                    const float2 a1 = ds_e4m3x2<true>(a);     /* d = 4j + 2, 4j + 3 */
                    const float2 b0 = ds_e4m3x2<false>(b);
                    const float2 b1 = ds_e4m3x2<true>(b);
                    dot += a0.x * b0.x;
                    dot += a0.y * b0.y;
                    dot += a1.x * b1.x;
                    dot += a1.y * b1.y;
                }
                val += fmaxf(dot, 0.0f) * coeffs[h];
            }
            partial[w][t] = val;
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

/* ====================================================================== dsa_token_select */

constexpr int kSelThreads = 256;
constexpr int kSelWave    = 32;
constexpr int kSelWaves   = kSelThreads / kSelWave;
constexpr int kSelBins    = 256;
constexpr int kSelLdsCap  = 8192;
constexpr int kSelMaxM    = 64;

static int select_lds_cap() {
    static const int cap = [] {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) return 0;
        hipDeviceProp_t pr{};
        if (hipGetDeviceProperties(&pr, dev) != hipSuccess) return 0;
        const size_t stat = 4096;
        if (pr.sharedMemPerBlock <= stat) return 0;
        const size_t room = (pr.sharedMemPerBlock - stat) / sizeof(uint32_t);
        return (int)(room < (size_t)kSelLdsCap ? room : (size_t)kSelLdsCap);
    }();
    return cap;
}

__device__ __forceinline__ uint32_t dsa_keyof(float v, int32_t slot) {
    if (slot < 0 || !__builtin_isfinite(v)) return 0u;
    const uint32_t bits = (v == 0.0f) ? 0u : __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ void sel_bin_suffix(const uint32_t* hist, uint32_t* suf, uint32_t* wt) {
    const int t = (int)threadIdx.x, lane = t & 31, wave = t >> 5;
    uint32_t x = 0;
    if (t < kSelBins) {
        x = wave_suffix_u32(hist[t], lane);
        if (lane == 0) wt[wave] = x;
    }
    __syncthreads();
    if (t < kSelBins) {
        uint32_t above = 0;
        for (int w = wave + 1; w < kSelBins / kSelWave; ++w) above += wt[w];
        suf[t] = x + above;
    }
    __syncthreads();
}

__device__ __forceinline__ void sel_counts_before(const uint32_t* wsum, int lane, int wave,
                                                  uint32_t* before, uint32_t* total) {
    const uint32_t c   = lane < kSelWaves ? wsum[lane] : 0u;
    const uint32_t inc = wave_prefix_u32(c, lane);
    const int w        = __builtin_amdgcn_readfirstlane(wave);
    *before = (uint32_t)__builtin_amdgcn_readlane((int)(inc - c), w);
    *total  = (uint32_t)__builtin_amdgcn_readlane((int)inc, kSelWaves - 1);
}

/* Long-context split radix selection (4096-token chunks).
 * Each row's workspace holds pass state, one 256-bin histogram per chunk,
 * then counts above and at the threshold. Scanning the counts in chunk
 * order keeps the same causal tie break as the single-block path. */
constexpr int kSpThreads = 256;
constexpr int kSpChunk   = 4096;
constexpr int kSpItems   = kSpChunk / kSpThreads;
constexpr int kSpState   = 8;
constexpr int kSpGroup   = 64;
constexpr long kSpMaxChunks = (1l << 20) / kSpChunk;

static inline long sp_stride(long cmax) { return kSpState + 256 * cmax + 2 * cmax; }
static inline long sp_cmax(long nb, long bs) { return (nb * bs + kSpChunk - 1) / kSpChunk; }
static inline bool sel_split(long M, long nb, long bs, long win) {
    return win == 0 && M <= kSpGroup && sp_cmax(nb, bs) >= 4;
}

__device__ __forceinline__ uint32_t sp_key(const float* sc, const int32_t* tb, int bs, long bt_cs,
                                           int tok) {
    const int32_t pg = tb[(long)(tok / bs) * bt_cs];
    const int32_t slot = (pg >= 0) ? (int32_t)((long)pg * bs + (tok % bs)) : -1;
    return dsa_keyof(sc ? sc[tok] : 0.0f, slot);
}

__global__ __launch_bounds__(kSpThreads) void dsa_sel_init_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, uint32_t* __restrict__ ws, long stride,
    int nb, int bs, int topk, int win, int nseq, int s_cols, long pos_s, long cu_s) {
    const int m  = (int)blockIdx.x;
    if (threadIdx.x != 0) return;
    uint32_t* st = ws + (long)m * stride;
    int seq = -1;
    for (int i = 0; i < nseq; ++i)
        if (m >= cu[(long)i * cu_s] && m < cu[(long)(i + 1) * cu_s]) seq = i;
    const int p = (seq >= 0) ? pos[(long)m * pos_s] : -1;
    int rem = 0;
    if (seq >= 0 && p >= 0) {
        const long max_tok = (long)nb * bs;
        const long win_lo  = max(0L, (long)p - win + 1);
        const long sc_lim  = scores ? min((long)s_cols, max_tok) : max_tok;
        rem = (int)min(min(win_lo, sc_lim), (long)INT_MAX);
    }
    st[0] = (uint32_t)seq;
    st[1] = (uint32_t)rem;
    st[2] = 0u;
    st[3] = (uint32_t)topk;
    st[6] = (rem <= topk) ? 1u : 0u;
    st[7] = 0u;
}

__global__ __launch_bounds__(kSpThreads) void dsa_sel_hist_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt, uint32_t* __restrict__ ws,
    long stride, long cmax, int bs, long bt_rs, long bt_cs, long s_ld, int sh) {
    __shared__ uint32_t h[256];
    const int c = (int)blockIdx.x, m = (int)blockIdx.y, t = (int)threadIdx.x;
    uint32_t* st = ws + (long)m * stride;
    const int rem = (int)st[1];
    if (st[6] || c * kSpChunk >= rem) return;
    const int seq = (int)st[0];
    const uint32_t fixed = st[2];
    const uint32_t mask  = (sh == 24) ? 0u : (0xFFFFFFFFu << (sh + 8));
    const float* sc = scores ? scores + (long)m * s_ld : nullptr;
    const int32_t* tb = bt + (long)seq * bt_rs;
    const int b_lo = c * kSpChunk, b_hi = min(rem, b_lo + kSpChunk);

    h[t] = 0u;
    __syncthreads();
#pragma unroll
    for (int u = 0; u < kSpItems; ++u) {
        const int b = b_lo + u * kSpThreads + t;
        if (b < b_hi) {
            const uint32_t k = sp_key(sc, tb, bs, bt_cs, b);
            if (k != 0u && (k & mask) == (fixed & mask)) atomicAdd(&h[(k >> sh) & 255u], 1u);
        }
    }
    __syncthreads();
    ws[(long)m * stride + kSpState + (long)c * 256 + t] = h[t];
}

__global__ __launch_bounds__(kSpThreads) void dsa_sel_choose_kernel(
    uint32_t* __restrict__ ws, long stride, int sh) {
    __shared__ uint32_t tot[256], suf[256], wsum[kSelWaves];
    const int m = (int)blockIdx.x, t = (int)threadIdx.x;
    uint32_t* st = ws + (long)m * stride;
    // Only lane zero reads the mutable pass state. Publish a snapshot in
    // LDS before any wave can win and replace the global state for the next byte.
    __shared__ uint32_t want, fixed, done;
    if (t == 0) {
        fixed = st[2];
        want = st[3];
        done = st[6];
    }
    __syncthreads();
    if (done) return;
    const int nch = ((int)st[1] + kSpChunk - 1) / kSpChunk;
    uint32_t s = 0;
    for (int c = 0; c < nch; ++c) s += ws[(long)m * stride + kSpState + (long)c * 256 + t];
    tot[t] = s;
    __syncthreads();
    sel_bin_suffix(tot, suf, wsum);
    if (sh == 24 && suf[0] <= want) {
        if (t == 0) { st[2] = 0u; st[6] = 1u; }
        return;
    }
    const uint32_t after = (t + 1 < 256) ? suf[t + 1] : 0u;
    if (suf[t] >= want && after < want) {
        st[2] = fixed | ((uint32_t)t << sh);
        st[3] = want - after;
    }
}

__global__ __launch_bounds__(kSpThreads) void dsa_sel_cnt_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt, uint32_t* __restrict__ ws,
    long stride, long cmax, int topk, int bs, long bt_rs, long bt_cs, long s_ld) {
    __shared__ uint32_t ch_h, ch_e;
    const int c = (int)blockIdx.x, m = (int)blockIdx.y, t = (int)threadIdx.x;
    uint32_t* st = ws + (long)m * stride;
    uint32_t* cnt_h = st + kSpState + 256 * cmax;
    uint32_t* cnt_e = cnt_h + cmax;
    const int rem = (int)st[1];
    if (c * kSpChunk >= rem) {
        if (t == 0) { cnt_h[c] = 0u; cnt_e[c] = 0u; }
        return;
    }
    const int seq = (int)st[0];
    const uint32_t T = st[2];
    const float* sc = scores ? scores + (long)m * s_ld : nullptr;
    const int32_t* tb = bt + (long)seq * bt_rs;
    const int b_lo = c * kSpChunk, b_hi = min(rem, b_lo + kSpChunk);
    const bool all = rem <= topk;
    if (t == 0) { ch_h = 0u; ch_e = 0u; }
    __syncthreads();
    uint32_t lh = 0, le = 0;
#pragma unroll
    for (int u = 0; u < kSpItems; ++u) {
        const int b = b_lo + u * kSpThreads + t;
        if (b < b_hi) {
            const uint32_t k = sp_key(sc, tb, bs, bt_cs, b);
            lh += (k != 0u && (all || k > T)) ? 1u : 0u;
            le += (k != 0u && !all && k == T) ? 1u : 0u;
        }
    }
    atomicAdd(&ch_h, lh);
    atomicAdd(&ch_e, le);
    __syncthreads();
    if (t == 0) { cnt_h[c] = ch_h; cnt_e[c] = ch_e; }
}

__global__ __launch_bounds__(kSpThreads) void dsa_sel_scan_kernel(
    uint32_t* __restrict__ ws, long stride, long cmax) {
    const int m = (int)blockIdx.x;
    if (threadIdx.x != 0) return;
    uint32_t* st = ws + (long)m * stride;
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
}

__global__ __launch_bounds__(kSpThreads) void dsa_sel_write_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt, uint32_t* __restrict__ ws,
    long stride, long cmax, int topk, int bs, long bt_rs, long bt_cs, long s_ld,
    int32_t* __restrict__ slots, long o_ld) {
    __shared__ uint32_t wh[kSpItems * kSelWaves], we[kSpItems * kSelWaves];
    const int c = (int)blockIdx.x, m = (int)blockIdx.y, t = (int)threadIdx.x;
    const int lane = t & 31, wave = t >> 5;
    uint32_t* st = ws + (long)m * stride;
    const int rem = (int)st[1];
    if (c * kSpChunk >= rem) return;
    uint32_t* cnt_h = st + kSpState + 256 * cmax;
    uint32_t* cnt_e = cnt_h + cmax;
    const int seq = (int)st[0];
    const uint32_t T = st[2], need = st[3];
    const bool all = rem <= topk;
    const float* sc = scores ? scores + (long)m * s_ld : nullptr;
    const int32_t* ptb = bt + (long)seq * bt_rs;
    int32_t* ou = slots + (long)m * o_ld;
    const int b_lo = c * kSpChunk, b_hi = min(rem, b_lo + kSpChunk);

    uint32_t mh[kSpItems], me[kSpItems];
#pragma unroll
    for (int u = 0; u < kSpItems; ++u) {
        const int b = b_lo + u * kSpThreads + t;
        uint32_t k = 0u;
        if (b < b_hi) k = sp_key(sc, ptb, bs, bt_cs, b);
        const bool hi = (k != 0u) && (all || k > T);
        const bool eq = (k != 0u) && !all && (k == T);
        mh[u] = (uint32_t)__ballot(hi);
        me[u] = (uint32_t)__ballot(eq);
        if (lane == 0) {
            wh[u * kSelWaves + wave] = (uint32_t)__popc(mh[u]);
            we[u * kSelWaves + wave] = (uint32_t)__popc(me[u]);
        }
    }
    __syncthreads();
    uint32_t run_h = cnt_h[c], run_e = cnt_e[c];
    const uint32_t below = (1u << lane) - 1u;
#pragma unroll
    for (int u = 0; u < kSpItems; ++u) {
        uint32_t off_h = 0, off_e = 0, tot_h = 0, tot_e = 0;
        for (int w = 0; w < kSelWaves; ++w) {
            const uint32_t ch = wh[u * kSelWaves + w], ce = we[u * kSelWaves + w];
            if (w < wave) { off_h += ch; off_e += ce; }
            tot_h += ch;
            tot_e += ce;
        }
        const int b = b_lo + u * kSpThreads + t;
        if (b < b_hi) {
            const bool hi = (mh[u] >> lane) & 1u;
            const bool eq = (me[u] >> lane) & 1u;
            const uint32_t rh = run_h + off_h + (uint32_t)__popc(mh[u] & below);
            const uint32_t re = run_e + off_e + (uint32_t)__popc(me[u] & below);
            if (hi && rh < (uint32_t)topk) {
                const int32_t pg = ptb[(long)(b / bs) * bt_cs];
                ou[rh] = (pg >= 0) ? (int32_t)((long)pg * bs + (b % bs)) : -1;
            }
            if (eq && re < need) {
                const int32_t pg = ptb[(long)(b / bs) * bt_cs];
                ou[(uint32_t)topk - need + re] = (pg >= 0) ? (int32_t)((long)pg * bs + (b % bs)) : -1;
            }
        }
        run_h += tot_h;
        run_e += tot_e;
    }
}

__global__ __launch_bounds__(kSpThreads) void dsa_sel_fin_kernel(
    uint32_t* __restrict__ ws, long stride, int topk, int32_t* __restrict__ slots,
    int32_t* __restrict__ length, long o_ld, long len_s) {
    const int m = (int)blockIdx.x, t = (int)threadIdx.x;
    uint32_t* st = ws + (long)m * stride;
    const int rem = (int)st[1];
    const uint32_t T = st[2];
    const uint32_t total = (rem > topk && T != 0u) ? (uint32_t)topk : st[7];
    int32_t* ou = slots + (long)m * o_ld;
    for (long i = (long)total + t; i < (long)topk; i += kSpThreads) ou[i] = -1;
    if (t == 0) length[(long)m * len_s] = (int32_t)total;
}

__global__ __launch_bounds__(kSelThreads) void dsa_token_select_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    int32_t* __restrict__ slots, int32_t* __restrict__ length,
    int nb, int bs, int topk, int win, int nseq, int s_cols,
    long s_ld, long bt_rs, long bt_cs, long o_ld, long pos_s, long cu_s, long len_s, int cap) {
    __shared__ uint32_t hist[kSelBins];
    __shared__ uint32_t suf[kSelBins];
    __shared__ uint32_t wsum[kSelWaves];
    __shared__ uint32_t sh_T, sh_need, sh_out;
    __shared__ int      sh_seq;
    extern __shared__ uint32_t sh_key[];

    const int m    = (int)blockIdx.x;
    const int t    = (int)threadIdx.x;
    const int lane = t & 31;
    const int wave = t >> 5;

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
    long max_slots;
    long q_r, q_h, qr_r, qr_h, o_r, o_h, kv_p, kv_t, sl_r, sl_c, ln_s, sk_s;
    float scale;
};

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
        const float sc = wave_sum(dot) * m.scale;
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

} /* namespace */

extern "C" int r3d_rad_dsa_index_store(const RadArgs* a, RadStream s) {
    const RadTensor* k     = r3d_opt(a, 0);
    const RadTensor* ks    = r3d_opt(a, 1);
    const RadTensor* sm    = r3d_opt(a, 2);
    const RadTensor* cache = r3d_opt(a, 3);
    const RadTensor* nw    = r3d_opt(a, 4);
    const RadTensor* nb    = r3d_opt(a, 5);
    const RadTensor* gin   = r3d_opt(a, 6);
    const RadTensor* gout  = r3d_opt(a, 7);
    if (!k || !sm || !cache) return RAD_E_INVAL;
    if (!is_i32(sm) || !is_u8(cache)) return RAD_E_DTYPE;
    const bool fused = is_bf16(k);
    if (!fused) {
        if (!is_f8e4m3(k)) return RAD_E_DTYPE;
        if (!ks || nw || nb || gin || gout) return RAD_E_INVAL;
        if (!is_f32(ks)) return RAD_E_DTYPE;
    } else {
        if (ks || !nw || (gin != nullptr) != (gout != nullptr)) return RAD_E_INVAL;
        if (!is_f32(nw) || (nb && !is_f32(nb))) return RAD_E_DTYPE;
        if (gin && (!is_bf16(gin) || !is_f32(gout))) return RAD_E_DTYPE;
    }

    const long M_t = sm->rank >= 1 ? (long)sm->shape[0] : 0;
    const long M_p = (long)r3d_geti_or(a, "M", M_t);
    const long M   = std::min(M_t, M_p);
    const long n   = (long)r3d_geti_or(a, "n", 0);
    const long bs  = (long)r3d_geti_or(a, "block_size", 0);
    if (M_t < 1 || M_p < 1 || M < 1 || M > INT_MAX - 3 || n != 128 || bs < 1)
        return RAD_E_SHAPE;

    if (k->rank != 2 || k->shape[0] < M || k->shape[1] < n || (!fused && k->shape[1] != n) ||
        k->stride[1] != 1 || k->stride[0] < k->shape[1])
        return RAD_E_SHAPE;
    if (!fused) {
        if (ks->rank == 1) {
            if (ks->shape[0] < M || ks->stride[0] < 1) return RAD_E_SHAPE;
        } else if (ks->rank == 2) {
            if (ks->shape[0] < M || ks->shape[1] != 1 || ks->stride[0] < 1)
                return RAD_E_SHAPE;
        } else {
            return RAD_E_SHAPE;
        }
    }
    if (sm->rank != 1 || sm->shape[0] < M || sm->stride[0] < 1) return RAD_E_SHAPE;

    if (cache->rank != 4 || cache->shape[0] < 1 || cache->shape[1] != 1 ||
        cache->shape[2] != bs || cache->shape[3] < 132 || (cache->shape[3] % 4) != 0 ||
        cache->stride[3] != 1 || cache->stride[2] < cache->shape[3] ||
        (cache->stride[2] % 4) != 0 || cache->stride[0] < bs * cache->stride[2] ||
        (cache->stride[0] % 4) != 0 || ((uintptr_t)cache->data & 3) != 0)
        return RAD_E_SHAPE;

    if (fused) {
        const double eps = r3d_getf(a, "eps", 1e-6);
        if (!std::isfinite(eps) || eps < 0.0) return RAD_E_SHAPE;
        if (nw->rank != 1 || nw->shape[0] < n || nw->stride[0] != 1) return RAD_E_SHAPE;
        if (nb && (nb->rank != 1 || nb->shape[0] < n || nb->stride[0] != 1)) return RAD_E_SHAPE;
        if (gin && (gin->rank != 2 || gout->rank != 2 || gin->shape[0] < M || gout->shape[0] < M ||
                    gin->shape[1] < 1 || gin->shape[1] > INT_MAX - 32 ||
                    gout->shape[1] != gin->shape[1] || gin->stride[1] != 1 ||
                    gin->stride[0] < gin->shape[1] || gout->stride[1] != 1 ||
                    gout->stride[0] < gout->shape[1]))
            return RAD_E_SHAPE;
        DSA_EMIT(s, dsa_index_store_fused_kernel, dim3((unsigned)((M + 3) / 4)), dim3(128),
                 (const uint16_t*)k->data, (const int32_t*)sm->data, (uint8_t*)cache->data,
                 (const float*)nw->data, nb ? (const float*)nb->data : nullptr,
                 gin ? (const uint16_t*)gin->data : nullptr, gout ? (float*)gout->data : nullptr,
                 (int)M, (int)bs, gin ? (int)gin->shape[1] : 0, (float)eps, (long)cache->shape[0],
                 (long)k->stride[0], (long)sm->stride[0], (long)cache->stride[0],
                 (long)cache->stride[2], gin ? (long)gin->stride[0] : 0L,
                 gout ? (long)gout->stride[0] : 0L);
        return RAD_OK;
    }

    DSA_EMIT(s, dsa_index_store_kernel, dim3((unsigned)((M + 3) / 4)), dim3(128),
             (const uint8_t*)k->data, (const float*)ks->data, (const int32_t*)sm->data,
             (uint8_t*)cache->data, (int)M, (int)bs, (long)cache->shape[0],
             (long)k->stride[0], (long)ks->stride[0], (long)sm->stride[0],
             (long)cache->stride[0], (long)cache->stride[2]);
    return RAD_OK;
}

extern "C" int r3d_rad_dsa_token_score(const RadArgs* a, RadStream s) {
    if (!a || !a->t || a->n_t < 8) return RAD_E_INVAL;
    RadTensor q = a->t[0], qs = a->t[1], gate = a->t[2], out = a->t[7];
    const RadTensor &cache = a->t[3], &bt = a->t[4], &pos = a->t[5],
                    &cu = a->t[6];
    const RadTensor* cu_part = r3d_opt(a, 8);
    for (int i = 0; i < 8; ++i)
        if (!a->t[i].data) return RAD_E_INVAL;

    const long n      = (long)r3d_geti_or(a, "n", 0);
    const long h      = (long)r3d_geti_or(a, "heads", 0);
    const long win    = (long)r3d_geti_or(a, "window", -1);
    const long bs     = (long)r3d_geti_or(a, "block_size", 0);
    const long seqs_p = (long)r3d_geti_or(a, "seqs", 0);
    const long part   = (long)r3d_geti_or(a, "row_part", -1);
    /* A flat plane holds rows packed at the table's live columns: read it as [rows, live]. */
    if (out.rank == 1 && bt.rank == 2 && gate.rank >= 1) {
        const long live = (long)bt.shape[1] * bs, r = std::min<long>((long)gate.shape[0],
                                                                     (long)r3d_geti_or(a, "M", gate.shape[0]));
        if (bs < 1 || live < 1 || live > INT_MAX - 31 || r < 1 || out.stride[0] != 1 ||
            (long)out.shape[0] < r * live)
            return RAD_E_SHAPE;
        out.rank = 2;
        out.shape[0] = r; out.shape[1] = live;
        out.stride[0] = live; out.stride[1] = 1;
    }
    const long M_t    = out.rank >= 2 ? (long)out.shape[0] : 0;
    const long M_b    = (long)r3d_geti_or(a, "M", M_t);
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

    if (M_t < 1 || M_b < 1 || M_p < 1 || M_p > 65535 || n != 128 ||
        (h != 16 && h != 32 && h != 48 && h != 64) || win < 0 || bs < 1 || seqs_p < 1)
        return RAD_E_SHAPE;
    if (!is_f8e4m3(&q) || !is_f32(&qs) || !is_f32(&gate) || !is_u8(&cache) ||
        !is_i32(&bt) || !is_i32(&pos) || !is_i32(&cu) || !is_f32(&out))
        return RAD_E_DTYPE;
    if (cu_part && part < 0) return RAD_E_INVAL;
    if (cu_part && !is_i32(cu_part)) return RAD_E_DTYPE;

    const long rows = M_p;
    if (part > 0 && part > INT_MAX / rows) return RAD_E_SHAPE;
    const long row0 = part > 0 ? part * rows : 0;

    if (out.rank != 2 || out.shape[0] < rows || out.shape[1] < 1 ||
        out.shape[1] > INT_MAX - 31 || out.stride[1] != 1 || out.stride[0] < out.shape[1])
        return RAD_E_SHAPE;
    if (q.rank != 3 || q.shape[0] < row0 + rows || q.shape[1] != h || q.shape[2] != n ||
        q.stride[2] != 1 || q.stride[1] < n || q.stride[0] < h * q.stride[1])
        return RAD_E_SHAPE;
    if (qs.rank != 2 || qs.shape[0] < row0 + rows || qs.shape[1] != h || qs.stride[1] < 1 ||
        qs.stride[0] < h * qs.stride[1])
        return RAD_E_SHAPE;
    if (gate.rank != 2 || gate.shape[0] < row0 + rows || gate.shape[1] != h ||
        gate.stride[1] < 1 || gate.stride[0] < h * gate.stride[1])
        return RAD_E_SHAPE;
    if (pos.rank != 1 || pos.shape[0] < row0 + rows || pos.stride[0] < 1)
        return RAD_E_SHAPE;
    if (cache.rank != 4 || cache.shape[0] < 1 || cache.shape[0] > INT_MAX ||
        cache.shape[1] != 1 || cache.shape[2] != bs || cache.shape[3] < 132 ||
        (cache.shape[3] % 4) != 0 || cache.stride[3] != 1 || cache.stride[2] < cache.shape[3] ||
        (cache.stride[2] % 4) != 0 || cache.stride[0] < bs * cache.stride[2] ||
        (cache.stride[0] % 4) != 0 || ((uintptr_t)cache.data & 3) != 0)
        return RAD_E_SHAPE;
    if (bt.rank != 2 || bt.shape[0] < 1 || bt.shape[0] > INT_MAX || bt.shape[1] < 1 ||
        bt.stride[1] < 1 || bt.stride[0] < bt.shape[1] * bt.stride[1])
        return RAD_E_SHAPE;
    if (cu.rank != 1 || cu.shape[0] != bt.shape[0] + 1 || cu.stride[0] < 1)
        return RAD_E_SHAPE;
    if (out.shape[1] > bt.shape[1] * bs) return RAD_E_SHAPE;
    if (cu_part && (cu_part->rank != 1 || cu_part->shape[0] != cu.shape[0] || cu_part->stride[0] < 1))
        return RAD_E_SHAPE;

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
        (long)out.stride[0], (int)rows, (int)out.shape[1], (int)bt.shape[0], (int)cache.shape[0],
        (int)bs, (int)win, (int)row0, norm, 1
    };
    /* A prefill chunk: 16 tiles a block, so the row's queries are staged once a 512 keys. */
    if (rows >= 64) m.kiter = 16;

    if (cu_part)
        DSA_EMIT(s, dsa_rebase_cu_kernel, dim3(1), dim3(64),
                 (const int32_t*)cu.data, (int32_t*)cu_part->data,
                 (long)cu.stride[0], (long)cu_part->stride[0],
                 (int)cu.shape[0], (int)row0);

/* The launch, spelled out: the kernel's template arguments carry commas, which a macro
 * argument cannot carry through. */
#define TOKEN_SCORE_LAUNCH(HH, TT)                                                         \
    do {                                                                                   \
        dsa_token_score_kernel<HH, TT>                                                     \
            <<<dim3((unsigned)((m.cols + 16 * TT * m.kiter - 1) / (16 * TT * m.kiter)),    \
                 (unsigned)m.rows),                                                        \
               dim3((unsigned)(HH * 2)), 0, (hipStream_t)s>>>(                             \
               (const uint8_t*)q.data, (const float*)qs.data,                              \
               (const float*)gate.data, (const uint8_t*)cache.data,                        \
               (const int32_t*)bt.data, (const int32_t*)pos.data,                          \
               (const int32_t*)cu.data, (float*)out.data, m);                              \
        if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;                          \
    } while (0)
#define TOKEN_SCORE_TILES(HH)                                                                    \
    do {                                                                                         \
        if (m.cols <= 32) {                                                                      \
            TOKEN_SCORE_LAUNCH(HH, 1);                                                           \
            return RAD_OK;                                                                       \
        }                                                                                         \
        TOKEN_SCORE_LAUNCH(HH, 2);                                                               \
        return RAD_OK;                                                                           \
    } while (0)

    if (h == 16) TOKEN_SCORE_TILES(16);
    if (h == 32) TOKEN_SCORE_TILES(32);
    if (h == 48) TOKEN_SCORE_TILES(48);
    TOKEN_SCORE_TILES(64);
#undef TOKEN_SCORE_TILES
#undef TOKEN_SCORE_LAUNCH
}

extern "C" int64_t r3d_rad_dsa_token_select_scratch(const RadArgs* a) {
    const long M   = (long)r3d_geti_or(a, "M", 0);
    const long win = (long)r3d_geti_or(a, "window", -1);
    // The engine sizes at the prefill bound (e.g. 256 rows at 262K), while
    // individual decode launches use the split path for at most kSpGroup rows.
    if (win != 0 || M < 1) return 0;
    return (int64_t)std::min<long>(M, kSpGroup) * sp_stride(kSpMaxChunks) * 4;
}

extern "C" int r3d_rad_dsa_token_select(const RadArgs* a, RadStream s) {
    if (!a || !a->t || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor* scores = r3d_opt(a, 0);
    const RadTensor* bt     = r3d_opt(a, 1);
    const RadTensor* pos    = r3d_opt(a, 2);
    const RadTensor* cu     = r3d_opt(a, 3);
    const RadTensor* slots  = r3d_opt(a, 4);
    const RadTensor* length = r3d_opt(a, 5);
    if (!bt || !pos || !cu || !slots || !length) return RAD_E_INVAL;

    if ((scores && !is_f32(scores)) || !is_i32(bt) || !is_i32(pos) || !is_i32(cu) ||
        !is_i32(slots) || !is_i32(length))
        return RAD_E_DTYPE;

    const long M_t    = pos->rank >= 1 ? (long)pos->shape[0] : 0;
    const long M_p    = (long)r3d_geti_or(a, "M", M_t);
    const long M      = std::min(M_t, M_p);
    const long topk   = (long)r3d_geti_or(a, "topk", 0);
    const long win    = (long)r3d_geti_or(a, "window", -1);
    const long bs     = (long)r3d_geti_or(a, "block_size", 0);
    const long seqs_p = (long)r3d_geti_or(a, "seqs", 0);
    if (M_t < 1 || M_p < 1 || M < 1 || M > 65535 || topk < 1 || topk > INT_MAX || win < 0 || bs < 1 || seqs_p < 1)
        return RAD_E_SHAPE;

    if (bt->rank != 2 || bt->shape[0] < 1 || bt->shape[0] > INT_MAX || bt->shape[1] < 1 ||
        bt->stride[1] < 1 || bt->stride[0] < bt->shape[1] * bt->stride[1])
        return RAD_E_SHAPE;
    if (cu->rank != 1 || cu->shape[0] != bt->shape[0] + 1 || cu->stride[0] < 1)
        return RAD_E_SHAPE;
    if (pos->rank != 1 || pos->shape[0] < M || pos->stride[0] < 1) return RAD_E_SHAPE;
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < topk + win ||
        slots->stride[1] != 1 || slots->stride[0] < topk + win)
        return RAD_E_SHAPE;
    if (length->rank != 1 || length->shape[0] < M || length->stride[0] < 1)
        return RAD_E_SHAPE;
    /* A flat plane holds rows packed at the table's live columns, as dsa_token_score wrote it. */
    RadTensor flat;
    if (scores && scores->rank == 1) {
        const long live = (long)bt->shape[1] * bs;
        if (bt->shape[1] > INT_MAX / bs || scores->stride[0] != 1 || (long)scores->shape[0] < M * live)
            return RAD_E_SHAPE;
        flat = *scores;
        flat.rank = 2;
        flat.shape[0] = M; flat.shape[1] = live;
        flat.stride[0] = live; flat.stride[1] = 1;
        scores = &flat;
    }
    if (scores && (scores->rank != 2 || scores->shape[0] < M || scores->shape[1] < 1 ||
                   scores->stride[1] != 1 || scores->stride[0] < scores->shape[1]))
        return RAD_E_SHAPE;

    if (bt->shape[1] > INT_MAX / bs) return RAD_E_SHAPE;
    const long max_tok = bt->shape[1] * bs;
    const long sc_lim  = scores ? std::min<long>(scores->shape[1], max_tok) : max_tok;
    int cap = (M <= kSelMaxM) ? select_lds_cap() : 0;
    if ((long)cap > sc_lim) cap = (int)sc_lim;

    const long nb = (long)bt->shape[1];
    const long chunks = sp_cmax(nb, bs);
    const long stride = sp_stride(chunks);
    if (sel_split(M, nb, bs, win) && chunks <= kSpMaxChunks && a->scratch &&
        a->scratch_bytes >= M * stride * 4) {
        auto* ws = (uint32_t*)a->scratch;
        const auto* sc = scores ? (const float*)scores->data : nullptr;
        const long ld = scores ? (long)scores->stride[0] : 0;
        const auto* table = (const int32_t*)bt->data;
        const long rs = bt->stride[0], cs = bt->stride[1];
        const dim3 rows((unsigned)M), grid((unsigned)chunks, (unsigned)M), block(kSpThreads);
        DSA_EMIT(s, dsa_sel_init_kernel, rows, block, sc, (const int32_t*)pos->data,
                 (const int32_t*)cu->data, ws, stride, (int)nb, (int)bs, (int)topk, (int)win,
                 (int)bt->shape[0], (int)sc_lim, pos->stride[0], cu->stride[0]);
        for (int sh = 24; sh >= 0; sh -= 8) {
            DSA_EMIT(s, dsa_sel_hist_kernel, grid, block, sc, table, ws, stride, chunks,
                     (int)bs, rs, cs, ld, sh);
            DSA_EMIT(s, dsa_sel_choose_kernel, rows, block, ws, stride, sh);
        }
        DSA_EMIT(s, dsa_sel_cnt_kernel, grid, block, sc, table, ws, stride, chunks,
                 (int)topk, (int)bs, rs, cs, ld);
        DSA_EMIT(s, dsa_sel_scan_kernel, rows, block, ws, stride, chunks);
        DSA_EMIT(s, dsa_sel_write_kernel, grid, block, sc, table, ws, stride, chunks,
                 (int)topk, (int)bs, rs, cs, ld, (int32_t*)slots->data, slots->stride[0]);
        DSA_EMIT(s, dsa_sel_fin_kernel, rows, block, ws, stride, (int)topk,
                 (int32_t*)slots->data, (int32_t*)length->data, slots->stride[0], length->stride[0]);
        return RAD_OK;
    }

    DSA_EMIT_S(s, dsa_token_select_kernel, dim3((unsigned)M), dim3(kSelThreads),
               (size_t)cap * sizeof(uint32_t),
               scores ? (const float*)scores->data : nullptr,
               (const int32_t*)bt->data, (const int32_t*)pos->data,
               (const int32_t*)cu->data, (int32_t*)slots->data, (int32_t*)length->data,
               (int)bt->shape[1], (int)bs, (int)topk, (int)win, (int)bt->shape[0],
               scores ? (int)scores->shape[1] : 0,
               scores ? (long)scores->stride[0] : 0l,
               (long)bt->stride[0], (long)bt->stride[1], (long)slots->stride[0],
               (long)pos->stride[0], (long)cu->stride[0], (long)length->stride[0], cap);
    return RAD_OK;
}

extern "C" int64_t r3d_rad_mla_attn_sparse_scratch(const RadArgs* a) {
    const long heads = (long)r3d_geti_or(a, "heads", 0);
    long rows        = (long)r3d_geti_or(a, "M", 0);
    if (rows <= 0 && r3d_opt(a, 0)) rows = (long)r3d_opt(a, 0)->shape[0];
    if (heads < 1 || heads > 64 || rows < 1) return 0;
    const long cap = std::min(rows, (long)kMlaSplitMaxRows);
    return (int64_t)cap * heads * mla_sparse_splits(heads) * kMlaPart * 4;
}

extern "C" int r3d_rad_mla_attn_sparse(const RadArgs* a, RadStream s) {
    const RadTensor* q     = r3d_opt(a, 0);
    const RadTensor* qr    = r3d_opt(a, 1);
    const RadTensor* kv    = r3d_opt(a, 2);
    const RadTensor* slots = r3d_opt(a, 3);
    const RadTensor* len   = r3d_opt(a, 4);
    const RadTensor* sinks = r3d_opt(a, 5);
    const RadTensor* out   = r3d_opt(a, 6);
    if (!q || !kv || !slots || !len || !out) return RAD_E_INVAL;

    const long M_t   = q->rank >= 2 ? (long)q->shape[0] : 0;
    const long M_p   = (long)r3d_geti_or(a, "M", M_t);
    const long M     = std::min(M_t, M_p);
    const long heads = (long)r3d_geti_or(a, "heads", 0);
    const long L     = (long)r3d_geti_or(a, "latent_dim", 0);
    const long R     = (long)r3d_geti_or(a, "rope_dim", 0);
    const long bs    = (long)r3d_geti_or(a, "block_size", 0);
    const float scale = (float)r3d_getf(a, "scale", 0.0);
    const char* kvd   = r3d_gets(a, "kv_dtype");

    const bool i8_kv = kvd && !std::strcmp(kvd, "i8");
    if (kvd && *kvd && !i8_kv && std::strcmp(kvd, "bf16"))
        return RAD_E_UNSUPPORTED;
    if (R > 0 && !qr) return RAD_E_INVAL;
    if (!is_bf16(q) || !(i8_kv ? is_i8(kv) : is_bf16(kv)) ||
        !is_bf16(out) || (R > 0 && !is_bf16(qr)) || !is_i32(slots) || !is_i32(len) ||
        (sinks && !is_f32(sinks) && !is_bf16(sinks)))
        return RAD_E_DTYPE;

    if (M_t < 1 || M_p < 1 || M < 1 || M > 65535 || heads < 1 || heads > 64 || L != kMlaD ||
        (R != 0 && R != kMlaRD) || bs < 1 || bs > 256)
        return RAD_E_SHAPE;
    if (!std::isfinite(scale) || scale <= 0.0f) return RAD_E_INVAL;

    long q_r = 0, q_h = 0, qr_r = 0, qr_h = 0, o_r = 0, o_h = 0;
    if (!parse_head_mat_bf16(q, M, heads, L, &q_r, &q_h)) return RAD_E_SHAPE;
    if (R > 0 && !parse_head_mat_bf16(qr, M, heads, R, &qr_r, &qr_h)) return RAD_E_SHAPE;
    if (!parse_head_mat_bf16(out, M, heads, L, &o_r, &o_h)) return RAD_E_SHAPE;

    const long row_elems = L + R + (i8_kv ? 4 : 0);
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] < row_elems || kv->stride[3] != 1 || kv->stride[2] < row_elems ||
        kv->stride[0] < bs * kv->stride[2])
        return RAD_E_SHAPE;
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < 1 ||
        slots->stride[1] < 1 || slots->stride[0] < slots->shape[1] * slots->stride[1])
        return RAD_E_SHAPE;
    if (len->rank != 1 || len->shape[0] < M || len->stride[0] < 1) return RAD_E_SHAPE;
    if (sinks && (sinks->rank != 1 || sinks->shape[0] < heads || sinks->stride[0] < 1))
        return RAD_E_SHAPE;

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

    /* libr4d's prefill fast path (M >= 64 at an aligned 16/32/48/64-head geometry) is its WMMA
     * form, deferred with the fragment rewrite (this unit's header); the wave kernel below is
     * libr4d's own fallback and serves every geometry here. */
    const dim3 agrid((unsigned)M, (unsigned)((heads + 3) / 4), (unsigned)splits);
    const dim3 mgrid((unsigned)M, (unsigned)((heads + 3) / 4));

/* The two wave kernels' instantiations, spelled out for the same comma reason. */
#define SPARSE_LAUNCH(HH, HS2, SB2)                                                    \
    do {                                                                               \
        attend_mla_sparse<K, HH, HS2, SB2>                                             \
            <<<agrid, dim3(128), 0, (hipStream_t)s>>>(m);                              \
        if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;                      \
        if (splits <= 1) return RAD_OK;                                                \
        merge_mla_sparse<HS2, SB2>                                                     \
            <<<mgrid, dim3(128), 0, (hipStream_t)s>>>(m);                              \
        if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;                      \
        return RAD_OK;                                                                 \
    } while (0)

    auto dispatch = [&](auto kv_t) -> int {
        using K = decltype(kv_t);
        if (has_rope) {
            if (!has_sink) { SPARSE_LAUNCH(true, false, false); }
            else if (sink_bf16) { SPARSE_LAUNCH(true, true, true); }
            else { SPARSE_LAUNCH(true, true, false); }
        } else {
            if (!has_sink) { SPARSE_LAUNCH(false, false, false); }
            else if (sink_bf16) { SPARSE_LAUNCH(false, true, true); }
            else { SPARSE_LAUNCH(false, true, false); }
        }
        return RAD_OK;   /* unreachable: every expansion returns */
    };
#undef SPARSE_LAUNCH
    if (i8_kv) return dispatch(int8_t{});
    return dispatch(uint16_t{});
}