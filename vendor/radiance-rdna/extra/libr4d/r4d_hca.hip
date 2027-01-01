/* r4d_hca.hip -- ERNIE-5.5 Hierarchical Context Attention (HCA) & Value-Head Attention (VHA):
 *   - r4d_rad_vha_postmix: low-rank per-head post-attention mix (I + bf16(V @ U^T))
 *   - r4d_rad_hca_compress: per-block channel softmax pooling + RMSNorm + GPT-J YaRN RoPE
 *   - r4d_rad_hca_attn (+ scratch): causal latent MQA over compressed blocks union raw window + sink
 *     (ratio 0: the window alone; anchor 1: a block drafter's shared anchor window)
 *   A prefill chunk at 64 heads takes WMMA forms: vha_postmix_wmma below, hca_attn through
 *   r4d_latent_mqa_wmma.h (anchor 0).
 */
#include "r4d_common.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_plugin.h"
#include "rad_yarn.h"
#include "r4d_emit.h"
#include "r4d_latent_mqa_wmma.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdint>
#include <type_traits>

namespace {

static inline bool is_bf16(const RadTensor* t) { return t && t->dtype == (uint32_t)RAD_BF16; }
static inline bool is_f32(const RadTensor* t)  { return t && t->dtype == (uint32_t)RAD_F32; }
static inline bool is_i32(const RadTensor* t)  { return t && t->dtype == (uint32_t)RAD_I32; }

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

static bool parse_inner_contig_bf16(const RadTensor* t, long min_rows, long width, long* ps) {
    if (!is_bf16(t) || t->rank < 2 || t->shape[0] < min_rows) return false;
    long long prod = 1;
    long long expected = 1;
    for (int d = (int)t->rank - 1; d >= 1; --d) {
        if (t->shape[d] <= 0 || t->stride[d] != expected) return false;
        prod *= t->shape[d];
        expected *= t->shape[d];
    }
    if (prod != width || t->stride[0] < width) return false;
    *ps = (long)t->stride[0];
    return true;
}

/* ============================================================================ vha_postmix */

/* 16 columns a block over 256 threads: a decode row (M = 1) at head_dim 512 spreads over 32 blocks.
 * u and v are staged in LDS before the mix is formed; the mix and the output keep the reference's
 * operation order (mix = I + V U^T rounded to bf16, then a j-ordered f32 sum), so the bits match. */
constexpr int kVhaTile = 16;
constexpr int kVhaRows = 8;      /* rows a block at prefill: the mix is formed once for them */
constexpr int kVhaRowsSmall = 1; /* a verify or decode step (M <= 16): a block a row */
constexpr int kVhaThreads = 256;
constexpr int kVhaRK = 17;       /* the f32 u/v stage's padded row stride: rank <= 16 */
constexpr int kVhaXJ = 65;       /* the f32 x stage's row stride, one x column a row: head_dim's j */

/* The decode form's kernel: the same block tiling as above, but every stage is f32 and converted
 * ONCE on load, the mix widened back out of bf16 after the reference's rounding (lossless, so the
 * bits are the block form's), and `x` staged transposed so both operands of the output's j-loop
 * stream forward through LDS. HEADS/RANK are template parameters at the served shape (64/16 - the
 * entry dispatches it there and nowhere else): with them runtime values, neither the rank-16 mix
 * dot nor the 64-term output sum unrolls and every thread walks ~1000 DEPENDENT LDS loads (~65
 * cycles each) - 43.7 us at M = 1, on 132 KB of traffic. Templatized, the loads overlap: 8.9 us
 * (kbench, real weights, 2026-12-02; M = 2/4/8: 11.1/16.3/43.2 vs 50.3/59.3/89.1). The order of
 * the arithmetic is untouched, so the bits are the block form's - selftest and libref agree. */
template <int HEADS, int RANK, class CH = R4dUnchained>
__global__ __launch_bounds__(kVhaThreads) void vha_postmix_f32(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ u,
    const uint16_t* __restrict__ v, uint16_t* __restrict__ out,
    int M, int rows_per_block, int heads, int hd, int rank,
    long x_rs, long x_hs, long u_rs, long u_ds, long v_rs, long v_ds,
    long o_rs, long o_hs) {
    const int m0   = (int)blockIdx.y * rows_per_block;
    const int col0 = (int)blockIdx.x * kVhaTile;
    const int tid  = (int)threadIdx.x;
    if (CH::on) r4d_chain_wait();

    const int nh = HEADS > 0 ? HEADS : heads;   /* folded away when templated */
    const int nr = RANK  > 0 ? RANK  : rank;

    __shared__ float sm_u[64 * kVhaRK], sm_v[64 * kVhaRK];
    __shared__ float sm_mix[64 * 64];
    __shared__ float sm_x[kVhaTile * kVhaXJ];

    const int n_uv = nh * nr;
    for (int idx = tid; idx < n_uv; idx += kVhaThreads) {
        const int h = idx / nr;
        const int k = idx % nr;
        sm_u[h * kVhaRK + k] = bf16_to_f32(u[(long)h * u_rs + (long)k * u_ds]);
        sm_v[h * kVhaRK + k] = bf16_to_f32(v[(long)h * v_rs + (long)k * v_ds]);
    }
    __syncthreads();

    const int n_mix = nh * nh;
    for (int idx = tid; idx < n_mix; idx += kVhaThreads) {
        const int i = idx / nh;
        const int j = idx % nh;
        float acc = (i == j) ? 1.0f : 0.0f;
        const float* vp = sm_v + i * kVhaRK;
        const float* up = sm_u + j * kVhaRK;
#pragma unroll
        for (int k = 0; k < nr; ++k)
            acc += vp[k] * up[k];
        sm_mix[idx] = bf16_to_f32(f32_to_bf16(acc)); /* the reference's rounding, kept */
    }

    const int n_x = nh * kVhaTile;
    const int m_end = min(M, m0 + rows_per_block);
    for (int m = m0; m < m_end; ++m) {
        for (int idx = tid; idx < n_x; idx += kVhaThreads) {
            const int j = idx / kVhaTile;
            const int c = idx % kVhaTile;
            sm_x[c * kVhaXJ + j] = (col0 + c < hd)
                ? bf16_to_f32(x[(long)m * x_rs + (long)j * x_hs + col0 + c])
                : 0.0f;
        }

        __syncthreads();

        for (int idx = tid; idx < n_x; idx += kVhaThreads) {
            const int i = idx / kVhaTile;
            const int c = idx % kVhaTile;
            if (col0 + c >= hd) continue;
            const float* mp = sm_mix + i * nh;
            const float* xp = sm_x + c * kVhaXJ;
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < nh; ++j)
                acc += mp[j] * xp[j];
            out[(long)m * o_rs + (long)i * o_hs + col0 + c] = f32_to_bf16(acc);
        }

        __syncthreads();
    }
    if (CH::on) r4d_chain_done();
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kVhaThreads) void vha_postmix_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ u,
    const uint16_t* __restrict__ v, uint16_t* __restrict__ out,
    int M, int rows_per_block, int heads, int hd, int rank,
    long x_rs, long x_hs, long u_rs, long u_ds, long v_rs, long v_ds,
    long o_rs, long o_hs) {
    if (CH::on) r4d_chain_wait();
    const int m0   = (int)blockIdx.y * rows_per_block;
    const int col0 = (int)blockIdx.x * kVhaTile;
    const int tid  = (int)threadIdx.x;

    __shared__ uint16_t sm_u[64 * 64], sm_v[64 * 64];
    __shared__ uint16_t sm_mix[64 * 64];
    __shared__ uint16_t sm_x[64 * kVhaTile];

    const int n_uv = heads * rank;
    for (int idx = tid; idx < n_uv; idx += kVhaThreads) {
        const int h = idx / rank;
        const int k = idx % rank;
        sm_u[idx] = u[(long)h * u_rs + (long)k * u_ds];
        sm_v[idx] = v[(long)h * v_rs + (long)k * v_ds];
    }
    __syncthreads();

    const int n_mix = heads * heads;
    for (int idx = tid; idx < n_mix; idx += kVhaThreads) {
        const int i = idx / heads;
        const int j = idx % heads;
        float acc = (i == j) ? 1.0f : 0.0f;
        const uint16_t* vp = sm_v + i * rank;
        const uint16_t* up = sm_u + j * rank;
        for (int k = 0; k < rank; ++k)
            acc += bf16_to_f32(vp[k]) * bf16_to_f32(up[k]);
        sm_mix[idx] = f32_to_bf16(acc);
    }

    const int n_x = heads * kVhaTile;
    const int m_end = min(M, m0 + rows_per_block);
    for (int m = m0; m < m_end; ++m) {
        for (int idx = tid; idx < n_x; idx += kVhaThreads) {
            const int j = idx / kVhaTile;
            const int c = idx % kVhaTile;
            sm_x[idx] = (col0 + c < hd)
                ? x[(long)m * x_rs + (long)j * x_hs + col0 + c]
                : 0;
        }

        __syncthreads();

        for (int idx = tid; idx < n_x; idx += kVhaThreads) {
            const int i = idx / kVhaTile;
            const int c = idx % kVhaTile;
            if (col0 + c >= hd) continue;
            float acc = 0.0f;
            const int mbase = i * heads;
            for (int j = 0; j < heads; ++j)
                acc += bf16_to_f32(sm_mix[mbase + j]) * bf16_to_f32(sm_x[j * kVhaTile + c]);
            out[(long)m * o_rs + (long)i * o_hs + col0 + c] = f32_to_bf16(acc);
        }

        __syncthreads();
    }
    if (CH::on) r4d_chain_done();
}

/* The prefill form (M >= kVhaWmmaMinRows, 16/32/64 heads, head_dim a multiple of 64): out^T = x^T mix^T
 * a row on v_wmma_f32_16x16x16_bf16, the same bf16 mix (formed as above) and f32 sums, in the
 * WMMA's order instead of j order, so not bit-identical to the kernel above (which keeps decode
 * and verify steps). A block: 64 columns of 16 rows, a wave 16 columns; the mix^T fragments stay in
 * registers, each row's x tile goes through LDS transposed ([column][head], two heads a dword). */
constexpr int kVhaWmmaMinRows = 64;
constexpr int kVhaWRows = 16;
constexpr int kVhaWCols = 64;
constexpr int kVhaWPitch = 72;   /* bf16 an LDS row: up to 64 heads + pad, rows 16-byte aligned */

typedef short vha_v8s __attribute__((ext_vector_type(8)));
typedef float vha_v8f __attribute__((ext_vector_type(8)));

template <int H>
__global__ __launch_bounds__(128) void vha_postmix_wmma(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ u,
    const uint16_t* __restrict__ v, uint16_t* __restrict__ out,
    int M, int hd, int rank, long x_rs, long x_hs, long u_rs, long u_ds, long v_rs, long v_ds,
    long o_rs, long o_hs) {
    static_assert(H == 16 || H == 32 || H == 64, "H must be 16, 32 or 64");
    constexpr int kHG = H / 16;
    constexpr int kIt = (4 * H + 127) / 128;
    const int m0   = (int)blockIdx.y * kVhaWRows;
    const int col0 = (int)blockIdx.x * kVhaWCols;
    const int tid  = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int n = lane & 15, hh = lane >> 4;

    __shared__ uint16_t sm_u[H * 64], sm_v[H * 64];
    __shared__ __align__(16) uint16_t s_mix[H * kVhaWPitch];
    __shared__ __align__(16) uint16_t s_xt[kVhaWCols * kVhaWPitch];

    const int n_uv = H * rank;
    for (int idx = tid; idx < n_uv; idx += 128) {
        const int h = idx / rank;
        const int k = idx % rank;
        sm_u[idx] = u[(long)h * u_rs + (long)k * u_ds];
        sm_v[idx] = v[(long)h * v_rs + (long)k * v_ds];
    }
    __syncthreads();
    for (int idx = tid; idx < H * H; idx += 128) {
        const int i = idx / H;
        const int j = idx % H;
        float acc = (i == j) ? 1.0f : 0.0f;
        const uint16_t* vp = sm_v + i * rank;
        const uint16_t* up = sm_u + j * rank;
        for (int k = 0; k < rank; ++k)
            acc += bf16_to_f32(vp[k]) * bf16_to_f32(up[k]);
        s_mix[i * kVhaWPitch + j] = f32_to_bf16(acc);
    }
    __syncthreads();

    /* B = mix^T [j][i]: lane L column i = 16 ic + L % 16, heads j = 16 kc + 8 (L / 16) .. + 7 */
    vha_v8s mf[kHG][kHG];
#pragma unroll
    for (int ic = 0; ic < kHG; ++ic)
#pragma unroll
        for (int kc = 0; kc < kHG; ++kc)
            mf[ic][kc] = __builtin_bit_cast(
                vha_v8s, *(const uint4*)(s_mix + (ic * 16 + n) * kVhaWPitch + kc * 16 + 8 * hh));

    /* x items: (head pair jp, 8-column chunk q), q fastest so 8 lanes read a head's 128 bytes */
    const int m_end = min(M, m0 + kVhaWRows);
    uint4 pa[kIt], pb[kIt];
    auto fetch = [&](int m) __attribute__((always_inline)) {
#pragma unroll
        for (int it = 0; it < kIt; ++it) {
            const int idx = tid + it * 128;
            if (idx < 4 * H) {
                const int q = idx & 7, jp = idx >> 3;
                const uint16_t* xp = x + (long)m * x_rs + (long)(2 * jp) * x_hs + col0 + 8 * q;
                pa[it] = *(const uint4*)xp;
                pb[it] = *(const uint4*)(xp + x_hs);
            }
        }
    };
    if (m0 < m_end) fetch(m0);
    for (int m = m0; m < m_end; ++m) {
        __syncthreads();                     /* the previous row's tile is consumed */
#pragma unroll
        for (int it = 0; it < kIt; ++it) {
            const int idx = tid + it * 128;
            if (idx < 4 * H) {
                const int q = idx & 7, jp = idx >> 3;
                const unsigned a4[4] = {pa[it].x, pa[it].y, pa[it].z, pa[it].w};
                const unsigned b4[4] = {pb[it].x, pb[it].y, pb[it].z, pb[it].w};
                unsigned* col = (unsigned*)s_xt + (8 * q) * (kVhaWPitch / 2) + jp;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    col[(2 * w) * (kVhaWPitch / 2)]     = (a4[w] & 0xffffu) | (b4[w] << 16);
                    col[(2 * w + 1) * (kVhaWPitch / 2)] = (a4[w] >> 16) | (b4[w] & 0xffff0000u);
                }
            }
        }
        __syncthreads();
        if (m + 1 < m_end) fetch(m + 1);

        /* A = x^T [column][head]: lane L column 16 wave + L % 16, heads 16 kc + 8 (L / 16) .. */
        vha_v8s xf[kHG];
#pragma unroll
        for (int kc = 0; kc < kHG; ++kc)
            xf[kc] = __builtin_bit_cast(
                vha_v8s, *(const uint4*)(s_xt + (wave * 16 + n) * kVhaWPitch + kc * 16 + 8 * hh));
#pragma unroll
        for (int ic = 0; ic < kHG; ++ic) {
            vha_v8f acc;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
#pragma unroll
            for (int kc = 0; kc < kHG; ++kc)
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xf[kc], mf[ic][kc], acc);
            /* lane L: head 16 ic + L % 16, columns 16 wave + 8 (L / 16) .. + 7 */
            uint16_t* op = out + (long)m * o_rs + (long)(ic * 16 + n) * o_hs + col0 + wave * 16 + 8 * hh;
            *(uint4*)op = make_uint4(
                (unsigned)f32_to_bf16(acc[0]) | (unsigned)f32_to_bf16(acc[1]) << 16,
                (unsigned)f32_to_bf16(acc[2]) | (unsigned)f32_to_bf16(acc[3]) << 16,
                (unsigned)f32_to_bf16(acc[4]) | (unsigned)f32_to_bf16(acc[5]) << 16,
                (unsigned)f32_to_bf16(acc[6]) | (unsigned)f32_to_bf16(acc[7]) << 16);
        }
    }
}

/* ============================================================================ hca_compress */

template <bool W_BF16>
__global__ __launch_bounds__(512) void hca_compress_kernel(
    const uint16_t* __restrict__ kg, const float* __restrict__ ape,
    const void* __restrict__ w, const int32_t* __restrict__ page,
    const int32_t* __restrict__ pos, uint16_t* __restrict__ out,
    int n, int ratio, int rot, int rot_off,
    long kg_rs, long ape_rs, long w_ds, long pos_step, long out_ps, long out_pages,
    float eps, float theta, float rscale, RadYarn yarn) {
    const int b    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int nthr = (int)blockDim.x;

    const long orow = page ? (long)page[b] : (long)b;
    if (orow < 0 || orow >= out_pages) return;

    __shared__ float    sh_red[16];
    __shared__ uint16_t sh_norm[1024];

    float pv[2] = { 0.0f, 0.0f };
    float ss = 0.0f;
    const uint16_t* kg_b = kg + (long)b * ratio * kg_rs;

    for (int it = 0; it < 2; ++it) {
        const int c = tid + it * nthr;
        if (c >= n) continue;
        float mx = -INFINITY;
        for (int j = 0; j < ratio; ++j) {
            const float g = bf16_to_f32(kg_b[(long)j * kg_rs + n + c]) +
                            ape[(long)j * ape_rs + c];
            if (g > mx) mx = g;
        }
        float num = 0.0f, den = 0.0f;
        for (int j = 0; j < ratio; ++j) {
            const float g = bf16_to_f32(kg_b[(long)j * kg_rs + n + c]) +
                            ape[(long)j * ape_rs + c];
            const float ew = expf(g - mx);
            den += ew;
            num += ew * bf16_to_f32(kg_b[(long)j * kg_rs + c]);
        }
        const float p = bf16_to_f32(f32_to_bf16(num / den));
        pv[it] = p;
        ss += p * p;
    }

    const float wsum = r4d_wave_sum(ss);
    const int wid = tid >> 5, lane = tid & 31, nwaves = nthr >> 5;
    if (lane == 0) sh_red[wid] = wsum;
    __syncthreads();

    if (tid < 32) {
        const float x = (tid < nwaves) ? sh_red[tid] : 0.0f;
        const float tot = r4d_wave_sum(x);
        if (tid == 0) sh_red[0] = tot;
    }
    __syncthreads();

    const float inv_rms = 1.0f / sqrtf(sh_red[0] / (float)n + eps);

    for (int it = 0; it < 2; ++it) {
        const int c = tid + it * nthr;
        if (c >= n) continue;
        const float wv = W_BF16
            ? bf16_to_f32(((const uint16_t*)w)[(long)c * w_ds])
            : ((const float*)w)[(long)c * w_ds];
        sh_norm[c] = f32_to_bf16(pv[it] * inv_rms * wv);
    }
    __syncthreads();

    uint16_t* dst = out + orow * out_ps;
    for (int it = 0; it < 2; ++it) {
        const int c = tid + it * nthr;
        if (c >= n) continue;
        if (c < rot_off || c >= rot_off + rot) dst[c] = sh_norm[c];
    }

    const int half = rot / 2;
    const float ppos = (float)pos[(long)b * pos_step] / rscale;
    for (int i = tid; i < half; i += nthr) {
        const float base = 1.0f / powf(theta, (float)(2 * i) / (float)rot);
        const float iv = yarn.frequency(base, i);
        float cs = 0.0f, sn = 0.0f;
        sincosf(ppos * iv, &sn, &cs);
        if (yarn.factor != 0.0f) { cs *= yarn.magnitude; sn *= yarn.magnitude; }
        const float x0 = bf16_to_f32(sh_norm[rot_off + 2 * i]);
        const float x1 = bf16_to_f32(sh_norm[rot_off + 2 * i + 1]);
        dst[rot_off + 2 * i]     = f32_to_bf16(x0 * cs - x1 * sn);
        dst[rot_off + 2 * i + 1] = f32_to_bf16(x0 * sn + x1 * cs);
    }
}

/* ============================================================================ hca_attn */

constexpr int kHcaD            = 512;
constexpr int kHcaPart         = kHcaD + 2;
constexpr int kHcaSplitMaxRows = 32;

static int hca_splits(long heads) {
    return (int)std::min(16l, (256 + heads - 1) / heads);
}

struct HcaAttnMeta {
    const uint16_t* q;
    const uint16_t* comp_kv;
    const int32_t*  comp_bt;
    const uint16_t* raw_kv;
    const int32_t*  raw_bt;
    /* The raw window group's seqused, or null for a table that starts at position 0. */
    const int32_t*  raw_used;
    const int32_t*  pos;
    const int32_t*  cu;
    const void*     sinks;
    void*           out_or_scratch;
    uint16_t*       out;
    /* ratio 0: no compressed entries. anchor 1: a sequence's rows share its first row's window
     * and see up to its last row (a block drafter's non-causal block). */
    int rows, heads, ratio, window, bs, seqs, splits, anchor;
    int comp_blocks, raw_blocks;
    long comp_pages, raw_pages;
    long q_r, q_h, o_r, o_h, comp_p, raw_p, raw_t;
    long cbt_r, cbt_c, rbt_r, rbt_c, pos_s, sink_s, used_s;
    float scale;
    uint32_t pad_ = 0;
};
static_assert(sizeof(HcaAttnMeta) == 11 * 8 + 10 * 4 + 16 * 8 + 2 * 4,
              "HcaAttnMeta carries no padding");

__device__ __forceinline__ void load16_bf16(const uint16_t* p, float out[16]) {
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

template <bool SINK_BF16>
__global__ __launch_bounds__(128) void attend_hca(HcaAttnMeta m) {
    const int tid   = (int)threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int r     = (int)blockIdx.x;
    const int h     = (int)blockIdx.y * 4 + wid;
    const int split = (int)blockIdx.z;
    if (r >= m.rows || h >= m.heads) return;

    int s = 0;
    while (s + 1 < m.seqs && m.cu[s + 1] <= r) ++s;
    const bool valid_seq = (r >= m.cu[s] && r < m.cu[s + 1]);
    const int pos = valid_seq ? m.pos[(long)r * m.pos_s] : -1;
    /* A window group's table starts at its first held block: the core's seqused counts from
     * there to the step's end, so first = (the sequence's first row's position + its rows) -
     * seqused (libref/ref_hca.cpp). */
    const int first = (valid_seq && m.raw_used)
        ? m.pos[(long)m.cu[s] * m.pos_s] + (m.cu[s + 1] - m.cu[s]) - m.raw_used[(long)s * m.used_s]
        : 0;

    /* The lower bound's position (the anchor in block form) and the upper bound's. */
    const int lo_pos = (valid_seq && m.anchor) ? m.pos[(long)m.cu[s] * m.pos_s] : pos;
    const int hi_pos = (valid_seq && m.anchor)
        ? m.pos[(long)(min(m.cu[s + 1], m.rows) - 1) * m.pos_s] : pos;
    const int n_c   = lo_pos >= 0 && m.ratio > 0 ? min((lo_pos + 1) / m.ratio, m.comp_blocks) : 0;
    const int w_lo  = lo_pos >= 0 ? max(max(0, lo_pos - m.window + 1), first) : 0;
    const int w_hi  = lo_pos >= 0 ? min(hi_pos + 1, first + m.raw_blocks * m.bs) : 0;
    const int n_w   = max(0, w_hi - w_lo);
    const int total = n_c + n_w;

    const int begin = (int)((long)total * split / m.splits);
    const int end   = (int)((long)total * (split + 1) / m.splits);

    float qv[16];
    load16_bf16(m.q + (long)r * m.q_r + (long)h * m.q_h + lane * 16, qv);

    float max_score = -INFINITY;
    float den       = 0.0f;
    float val[16]   = {};

    for (int k = begin; k < end; ++k) {
        const uint16_t* kptr = nullptr;
        if (k < n_c) {
            const long p = (long)m.comp_bt[(long)s * m.cbt_r + (long)k * m.cbt_c];
            if (p < 0 || p >= m.comp_pages) continue;
            kptr = m.comp_kv + p * m.comp_p + lane * 16;
        } else {
            const int tok = w_lo + (k - n_c) - first;
            const long p  = (long)m.raw_bt[(long)s * m.rbt_r + (long)(tok / m.bs) * m.rbt_c];
            if (p < 0 || p >= m.raw_pages) continue;
            kptr = m.raw_kv + p * m.raw_p + (long)(tok % m.bs) * m.raw_t + lane * 16;
        }
        float kv[16];
        load16_bf16(kptr, kv);
        float dot = 0.0f;
        for (int j = 0; j < 16; ++j) dot += qv[j] * kv[j];
        const float sc = r4d_wave_sum(dot) * m.scale;
        if (den == 0.0f) {
            max_score = sc;
            den = 1.0f;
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
            const float sk = SINK_BF16
                ? bf16_to_f32(((const uint16_t*)m.sinks)[(long)h * m.sink_s])
                : ((const float*)m.sinks)[(long)h * m.sink_s];
            const float mx  = fmaxf(max_score, sk);
            const float wk  = expf(max_score - mx);
            const float ws  = expf(sk - mx);
            const float inv = 1.0f / (den * wk + ws);
            for (int j = 0; j < 16; ++j)
                op[j] = f32_to_bf16((val[j] * wk) * inv);
        } else {
            for (int j = 0; j < 16; ++j) op[j] = 0;
        }
        return;
    }

    float* sp = (float*)m.out_or_scratch +
                ((long)(r * m.heads + h) * m.splits + split) * kHcaPart;
    for (int j = 0; j < 16; ++j) sp[lane * 16 + j] = val[j];
    if (lane == 0) {
        sp[kHcaD]     = max_score;
        sp[kHcaD + 1] = den;
    }
}

template <bool SINK_BF16>
__global__ __launch_bounds__(128) void merge_hca(HcaAttnMeta m) {
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int r    = (int)blockIdx.x;
    const int h    = (int)blockIdx.y * 4 + wid;
    if (r >= m.rows || h >= m.heads) return;

    const float* base = (const float*)m.out_or_scratch +
                        (long)(r * m.heads + h) * m.splits * kHcaPart;
    bool any = false;
    float max_score = -INFINITY;
    for (int s = 0; s < m.splits; ++s) {
        const float* sp = base + (long)s * kHcaPart;
        const float pd  = sp[kHcaD + 1];
        if (pd > 0.0f) {
            const float pm = sp[kHcaD];
            max_score = any ? fmaxf(max_score, pm) : pm;
            any = true;
        }
    }

    uint16_t* op = m.out + (long)r * m.o_r + (long)h * m.o_h + lane * 16;
    if (!any) {
        for (int j = 0; j < 16; ++j) op[j] = 0;
        return;
    }

    const float sk = SINK_BF16
        ? bf16_to_f32(((const uint16_t*)m.sinks)[(long)h * m.sink_s])
        : ((const float*)m.sinks)[(long)h * m.sink_s];
    max_score = fmaxf(max_score, sk);
    float den = expf(sk - max_score);
    float acc[16] = {};
    for (int s = 0; s < m.splits; ++s) {
        const float* sp = base + (long)s * kHcaPart;
        const float pd  = sp[kHcaD + 1];
        if (pd > 0.0f) {
            const float w = expf(sp[kHcaD] - max_score);
            den += pd * w;
            for (int j = 0; j < 16; ++j) acc[j] += sp[lane * 16 + j] * w;
        }
    }

    const float inv = 1.0f / den;
    for (int j = 0; j < 16; ++j)
        op[j] = f32_to_bf16(acc[j] * inv);
}

/* The prefill form's key list (r4d_latent_mqa_wmma.h): the scalar kernel's compressed blocks
 * then window tokens, `anchor` 0. */
struct HcaSrc {
    struct Meta {
        r4d_lmqa::Common c;
        const uint16_t*  comp_kv;
        const int32_t*   comp_bt;
        const uint16_t*  raw_kv;
        const int32_t*   raw_bt;
        const int32_t*   raw_used;
        const int32_t*   pos;
        const int32_t*   cu;
        int  rows, ratio, window, bs, seqs, comp_blocks, raw_blocks;
        int  pad_ = 0;
        long comp_pages, raw_pages, comp_p, raw_p, raw_t, cbt_r, cbt_c, rbt_r, rbt_c, pos_s, used_s;
    };
    static_assert(sizeof(Meta) == sizeof(r4d_lmqa::Common) + 7 * 8 + 8 * 4 + 11 * 8,
                  "HcaSrc::Meta carries no padding");
    int s = 0, n_c = 0, w_lo = 0, first = 0;
    __device__ int init(const Meta& m, int r) {
        while (s + 1 < m.seqs && m.cu[s + 1] <= r) ++s;
        const bool valid_seq = (r >= m.cu[s] && r < m.cu[s + 1]);
        const int pos = valid_seq ? m.pos[(long)r * m.pos_s] : -1;
        first = (valid_seq && m.raw_used)
            ? m.pos[(long)m.cu[s] * m.pos_s] + (m.cu[s + 1] - m.cu[s]) - m.raw_used[(long)s * m.used_s]
            : 0;
        n_c = pos >= 0 && m.ratio > 0 ? min((pos + 1) / m.ratio, m.comp_blocks) : 0;
        w_lo = pos >= 0 ? max(max(0, pos - m.window + 1), first) : 0;
        const int w_hi = pos >= 0 ? min(pos + 1, first + m.raw_blocks * m.bs) : 0;
        return n_c + max(0, w_hi - w_lo);
    }
    __device__ const uint16_t* key(const Meta& m, int k) const {
        if (k < n_c) {
            const long p = (long)m.comp_bt[(long)s * m.cbt_r + (long)k * m.cbt_c];
            if (p < 0 || p >= m.comp_pages) return nullptr;
            return m.comp_kv + p * m.comp_p;
        }
        const int tok = w_lo + (k - n_c) - first;
        const long p  = (long)m.raw_bt[(long)s * m.rbt_r + (long)(tok / m.bs) * m.rbt_c];
        if (p < 0 || p >= m.raw_pages) return nullptr;
        return m.raw_kv + p * m.raw_p + (long)(tok % m.bs) * m.raw_t;
    }
};

} /* namespace */

static int vha_rows_per_block(long M, long hd) {
    if (M <= 2) return kVhaRowsSmall;
    return (M <= 16 && hd < 512) ? 4 : kVhaRows;
}

extern "C" int r4d_rad_vha_postmix(const RadArgs* a, RadStream s) {
    const RadTensor* x   = r4d_opt(a, 0);
    const RadTensor* u   = r4d_opt(a, 1);
    const RadTensor* v   = r4d_opt(a, 2);
    const RadTensor* out = r4d_opt(a, 3);
    if (!x || !u || !v || !out) return R4D_NO(RAD_E_INVAL);
    if (x->data == out->data) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(u) || !is_bf16(v) || !is_bf16(out))
        return R4D_NO(RAD_E_DTYPE);

    const long M_t   = x->rank >= 2 ? (long)x->shape[0] : 0;
    const long M_p   = (long)r4d_geti_or(a, "M", M_t);
    const long M     = std::min(M_t, M_p);
    const long heads = (long)r4d_geti_or(a, "heads", 0);
    const long hd    = (long)r4d_geti_or(a, "head_dim", 0);
    const long rank  = (long)r4d_geti_or(a, "rank", 0);
    if (M_t < 1 || M_p < 1 || M < 1 || M > 65535 || heads < 1 || heads > 64 || hd < 1 ||
        rank < 1 || rank > 64)
        return R4D_NO(RAD_E_SHAPE);

    long x_rs = 0, x_hs = 0, o_rs = 0, o_hs = 0;
    if (!parse_head_mat_bf16(x, M, heads, hd, &x_rs, &x_hs)) return R4D_NO(RAD_E_SHAPE);
    if (!parse_head_mat_bf16(out, M, heads, hd, &o_rs, &o_hs)) return R4D_NO(RAD_E_SHAPE);

    if (u->rank != 2 || u->shape[0] != heads || u->shape[1] != rank || u->stride[1] < 1 ||
        u->stride[0] < rank * u->stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (v->rank != 2 || v->shape[0] != heads || v->shape[1] != rank || v->stride[1] < 1 ||
        v->stride[0] < rank * v->stride[1])
        return R4D_NO(RAD_E_SHAPE);

    if (M >= kVhaWmmaMinRows && (heads == 16 || heads == 32 || heads == 64) &&
        hd % kVhaWCols == 0 && r4d_lmqa::aligned16(x->data, x_rs, x_hs) &&
        r4d_lmqa::aligned16(out->data, o_rs, o_hs)) {
        const dim3 wgrid((unsigned)(hd / kVhaWCols), (unsigned)((M + kVhaWRows - 1) / kVhaWRows));
        auto wl = [&](auto hh) {
            constexpr int HH = decltype(hh)::value;
            return R4D_EMIT(s, (vha_postmix_wmma<HH>), wgrid, dim3(128), 0,
                            (const uint16_t*)x->data, (const uint16_t*)u->data,
                            (const uint16_t*)v->data, (uint16_t*)out->data, (int)M, (int)hd,
                            (int)rank, x_rs, x_hs, (long)u->stride[0], (long)u->stride[1],
                            (long)v->stride[0], (long)v->stride[1], o_rs, o_hs);
        };
        if (heads == 16) return wl(std::integral_constant<int, 16>{});
        if (heads == 32) return wl(std::integral_constant<int, 32>{});
        return wl(std::integral_constant<int, 64>{});
    }

    const int rows_per_block = vha_rows_per_block(M, hd);
    const dim3 grid((unsigned)((hd + kVhaTile - 1) / kVhaTile),
                    (unsigned)((M + rows_per_block - 1) / rows_per_block));
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
#define R4D_VHA_L(K_)                                                                             \
    hipLaunchKernelGGL(K_, grid, dim3(kVhaThreads), 0, (hipStream_t)s,                            \
                       (const uint16_t*)x->data, (const uint16_t*)u->data,                        \
                       (const uint16_t*)v->data, (uint16_t*)out->data,                            \
                       (int)M, rows_per_block, (int)heads, (int)hd, (int)rank,                    \
                       x_rs, x_hs, (long)u->stride[0], (long)u->stride[1],                        \
                       (long)v->stride[0], (long)v->stride[1], o_rs, o_hs)
    /* The served shape (64 heads, rank 16) takes the templated f32 form, chained or not: the
     * mix dots and the 64-term output sums unroll (kbench: 8.9 us vs 43.7 at M=1) and the CH
     * parameter brackets that with the chain wait and completion like every other decode row. */
    if (chain && heads == 64 && rank == 16)     R4D_VHA_L((vha_postmix_f32<64, 16, r4dchain>));
    else if (chain)                             R4D_VHA_L(vha_postmix_kernel<r4dchain>);
    else if (heads == 64 && rank == 16)         R4D_VHA_L((vha_postmix_f32<64, 16>));
    else                                        R4D_VHA_L(vha_postmix_kernel<R4dUnchained>);
#undef R4D_VHA_L
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

/* Split value-head mix across attention ranks: partial outputs f32 for exact world reduce. */
constexpr int kVhaHalf = 16;
constexpr int kVhaHalfThreads = 256;

static bool parse_head_mat_f32(const RadTensor* t, long rows, long heads, long dim,
                               long* rs, long* hs) {
    if (!is_f32(t) || t->shape[0] < rows) return false;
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

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kVhaHalfThreads) void vha_postmix_partial_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ u, float* __restrict__ part,
    int M, int rows_per_block, int heads, int hd, int rank,
    long x_rs, long x_hs, long u_rs, long u_ds, long p_rs, long p_hs) {
    if (CH::on) r4d_chain_wait();
    const int m0   = (int)blockIdx.y * rows_per_block;
    const int col0 = (int)blockIdx.x * kVhaHalf;
    const int tid  = (int)threadIdx.x;
    __shared__ uint16_t sm_x[64 * kVhaHalf];
    __shared__ uint16_t sm_u[64 * 64];
    for (int idx = tid; idx < heads * rank; idx += kVhaHalfThreads) {
        const int h = idx / rank, k = idx % rank;
        sm_u[idx] = u[(long)h * u_rs + (long)k * u_ds];
    }
    const int m_end = min(M, m0 + rows_per_block);
    const int n_out = rank * kVhaHalf;
    for (int m = m0; m < m_end; ++m) {
        for (int idx = tid; idx < heads * kVhaHalf; idx += kVhaHalfThreads) {
            const int j = idx / kVhaHalf, c = idx % kVhaHalf, d = col0 + c;
            sm_x[idx] = d < hd ? x[(long)m * x_rs + (long)j * x_hs + d] : (uint16_t)0;
        }
        __syncthreads();
        for (int idx = tid; idx < n_out; idx += kVhaHalfThreads) {
            const int k = idx / kVhaHalf, c = idx % kVhaHalf, d = col0 + c;
            if (d >= hd) continue;
            float acc = 0.0f;
            for (int j = 0; j < heads; ++j)
                acc += bf16_to_f32(sm_x[j * kVhaHalf + c]) * bf16_to_f32(sm_u[j * rank + k]);
            part[(long)m * p_rs + (long)k * p_hs + d] = acc;
        }
        if (m + 1 < m_end) __syncthreads();
    }
    if (CH::on) r4d_chain_done();
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kVhaHalfThreads) void vha_postmix_finish_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ v, const float* __restrict__ part,
    uint16_t* __restrict__ out, int M, int rows_per_block, int heads, int hd, int rank,
    long x_rs, long x_hs, long v_rs, long v_ds, long p_rs, long p_hs, long o_rs, long o_hs) {
    if (CH::on) r4d_chain_wait();
    const int m0   = (int)blockIdx.y * rows_per_block;
    const int col0 = (int)blockIdx.x * kVhaHalf;
    const int tid  = (int)threadIdx.x;
    __shared__ float sm_p[64 * kVhaHalf];
    __shared__ uint16_t sm_v[64 * 64];
    for (int idx = tid; idx < heads * rank; idx += kVhaHalfThreads) {
        const int h = idx / rank, k = idx % rank;
        sm_v[idx] = v[(long)h * v_rs + (long)k * v_ds];
    }
    const int m_end = min(M, m0 + rows_per_block);
    const int n_out = heads * kVhaHalf;
    for (int m = m0; m < m_end; ++m) {
        for (int idx = tid; idx < rank * kVhaHalf; idx += kVhaHalfThreads) {
            const int k = idx / kVhaHalf, c = idx % kVhaHalf, d = col0 + c;
            sm_p[idx] = d < hd ? part[(long)m * p_rs + (long)k * p_hs + d] : 0.0f;
        }
        __syncthreads();
        for (int idx = tid; idx < n_out; idx += kVhaHalfThreads) {
            const int i = idx / kVhaHalf, c = idx % kVhaHalf, d = col0 + c;
            if (d >= hd) continue;
            float acc = bf16_to_f32(x[(long)m * x_rs + (long)i * x_hs + d]);
            const uint16_t* vp = sm_v + i * rank;
            for (int k = 0; k < rank; ++k)
                acc += bf16_to_f32(vp[k]) * sm_p[k * kVhaHalf + c];
            out[(long)m * o_rs + (long)i * o_hs + d] = f32_to_bf16(acc);
        }
        if (m + 1 < m_end) __syncthreads();
    }
    if (CH::on) r4d_chain_done();
}

/* Both forms share the geometry checks; `part` is the f32 slab the world adds. */
static int vha_split_geom(const RadArgs* a, const RadTensor* x, const RadTensor* uv,
                          const RadTensor* part, bool out_bf16, const RadTensor* out,
                          long* M, long x_rs[2], long x_hs[2], long uv_rs[2], long uv_ds[2],
                          long p_rs[2], long p_hs[2], long o_rs[2], long o_hs[2]) {
    const long M_t = x->rank >= 2 ? (long)x->shape[0] : 0;
    const long M_p = (long)r4d_geti_or(a, "M", M_t);
    const long heads = (long)r4d_geti_or(a, "heads", 0);
    const long hd    = (long)r4d_geti_or(a, "head_dim", 0);
    const long rank  = (long)r4d_geti_or(a, "rank", 0);
    *M = std::min(M_t, M_p);
    if (M_t < 1 || M_p < 1 || *M < 1 || *M > 65535 || heads < 1 || heads > 64 || hd < 1 ||
        rank < 1 || rank > 64)
        return R4D_NO(RAD_E_SHAPE);
    if (!parse_head_mat_bf16(x, *M, heads, hd, x_rs, x_hs)) return R4D_NO(RAD_E_SHAPE);
    if (!parse_head_mat_f32(part, *M, rank, hd, p_rs, p_hs)) return R4D_NO(RAD_E_SHAPE);
    if (uv->rank != 2 || uv->shape[0] != heads || uv->shape[1] != rank || uv->stride[1] < 1 ||
        uv->stride[0] < rank * uv->stride[1])
        return R4D_NO(RAD_E_SHAPE);
    *uv_rs = (long)uv->stride[0];
    *uv_ds = (long)uv->stride[1];
    if (out_bf16) {
        if (!parse_head_mat_bf16(out, *M, heads, hd, o_rs, o_hs)) return R4D_NO(RAD_E_SHAPE);
        if (x->data == out->data) return R4D_NO(RAD_E_INVAL);
    }
    (void)heads; (void)hd;
    return RAD_OK;
}

extern "C" int r4d_rad_vha_postmix_partial(const RadArgs* a, RadStream s) {
    const RadTensor* x    = r4d_opt(a, 0);
    const RadTensor* u    = r4d_opt(a, 1);
    const RadTensor* part = r4d_opt(a, 2);
    if (!x || !u || !part) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(u) || !is_f32(part)) return R4D_NO(RAD_E_DTYPE);
    long M, x_rs, x_hs, u_rs, u_ds, p_rs, p_hs, o_rs, o_hs;
    const int st = vha_split_geom(a, x, u, part, false, nullptr, &M, &x_rs, &x_hs, &u_rs, &u_ds,
                                  &p_rs, &p_hs, &o_rs, &o_hs);
    if (st != RAD_OK) return st;
    const long hd = (long)r4d_geti_or(a, "head_dim", 0);
    const int rows_per_block = vha_rows_per_block(M, hd);
    const dim3 grid((unsigned)((hd + kVhaHalf - 1) / kVhaHalf),
                    (unsigned)((M + rows_per_block - 1) / rows_per_block));
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
#define R4D_VHAP_L(K_)                                                       \
    hipLaunchKernelGGL(K_, grid, dim3(kVhaHalfThreads), 0, (hipStream_t)s,     \
                       (const uint16_t*)x->data, (const uint16_t*)u->data,     \
                       (float*)part->data, (int)M, rows_per_block,             \
                       (int)r4d_geti_or(a, "heads", 0),                        \
                       (int)r4d_geti_or(a, "head_dim", 0),                      \
                       (int)r4d_geti_or(a, "rank", 0), x_rs, x_hs, u_rs, u_ds, p_rs, p_hs)
    if (chain) R4D_VHAP_L(vha_postmix_partial_kernel<r4dchain>);
    else       R4D_VHAP_L(vha_postmix_partial_kernel<R4dUnchained>);
#undef R4D_VHAP_L
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

extern "C" int r4d_rad_vha_postmix_finish(const RadArgs* a, RadStream s) {
    const RadTensor* x    = r4d_opt(a, 0);
    const RadTensor* v    = r4d_opt(a, 1);
    const RadTensor* part = r4d_opt(a, 2);
    const RadTensor* out  = r4d_opt(a, 3);
    if (!x || !v || !part || !out) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(v) || !is_bf16(out) || !is_f32(part))
        return R4D_NO(RAD_E_DTYPE);
    long M, x_rs, x_hs, v_rs, v_ds, p_rs, p_hs, o_rs, o_hs;
    const int st = vha_split_geom(a, x, v, part, true, out, &M, &x_rs, &x_hs, &v_rs, &v_ds,
                                  &p_rs, &p_hs, &o_rs, &o_hs);
    if (st != RAD_OK) return st;
    const long hd = (long)r4d_geti_or(a, "head_dim", 0);
    const int rows_per_block = vha_rows_per_block(M, hd);
    const dim3 grid((unsigned)((hd + kVhaHalf - 1) / kVhaHalf),
                    (unsigned)((M + rows_per_block - 1) / rows_per_block));
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
#define R4D_VHAF_L(K_)                                                       \
    hipLaunchKernelGGL(K_, grid, dim3(kVhaHalfThreads), 0, (hipStream_t)s,     \
                       (const uint16_t*)x->data, (const uint16_t*)v->data,     \
                       (const float*)part->data, (uint16_t*)out->data, (int)M,  \
                       rows_per_block, (int)r4d_geti_or(a, "heads", 0),        \
                       (int)r4d_geti_or(a, "head_dim", 0),                      \
                       (int)r4d_geti_or(a, "rank", 0), x_rs, x_hs, v_rs, v_ds,  \
                       p_rs, p_hs, o_rs, o_hs)
    if (chain) R4D_VHAF_L(vha_postmix_finish_kernel<r4dchain>);
    else       R4D_VHAF_L(vha_postmix_finish_kernel<R4dUnchained>);
#undef R4D_VHAF_L
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

extern "C" int r4d_rad_hca_compress(const RadArgs* a, RadStream s) {
    const RadTensor* kg   = r4d_opt(a, 0);
    const RadTensor* ape  = r4d_opt(a, 1);
    const RadTensor* w    = r4d_opt(a, 2);
    const RadTensor* page = r4d_opt(a, 3);
    const RadTensor* pos  = r4d_opt(a, 4);
    const RadTensor* out  = r4d_opt(a, 5);
    if (!kg || !ape || !w || !pos || !out) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(kg) || !is_f32(ape) || (!is_f32(w) && !is_bf16(w)) ||
        (page && !is_i32(page)) || !is_i32(pos) || !is_bf16(out))
        return R4D_NO(RAD_E_DTYPE);

    const long n       = (long)r4d_geti_or(a, "n", 0);
    const long ratio   = (long)r4d_geti_or(a, "ratio", 0);
    const long rot     = (long)r4d_geti_or(a, "rotary_dim", 0);
    const long rot_off = (long)r4d_geti_or(a, "rotary_offset", 0);
    if (n < 32 || n > 1024 || ratio < 1 || rot < 0 || rot > n || (rot & 1) ||
        rot_off < 0 || rot_off + rot > n)
        return R4D_NO(RAD_E_SHAPE);
    if ((long)r4d_geti_or(a, "block_size", ratio) != ratio) return R4D_NO(RAD_E_SHAPE);

    const float eps    = (float)r4d_getf(a, "eps", 1e-6);
    const float theta  = (float)r4d_getf(a, "theta", 160000.0);
    const float rscale = (float)r4d_getf(a, "scale", 1.0);
    if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(theta) || theta <= 0.0f ||
        !std::isfinite(rscale) || rscale <= 0.0f)
        return R4D_NO(RAD_E_INVAL);

    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return R4D_NO(RAD_E_INVAL);
    if (yarn.factor != 0.0f && (rot <= 0 || rscale != 1.0f)) return R4D_NO(RAD_E_UNSUPPORTED);

    long out_ps = 0;
    if (!parse_inner_contig_bf16(out, 1, n, &out_ps)) return R4D_NO(RAD_E_SHAPE);
    const long M_t = page ? (long)r4d_numel(page) : (long)out->shape[0];
    const long M_p = (long)r4d_geti_or(a, "M", M_t);
    const long M   = std::min(M_t, M_p);
    if (M_t < 1 || M_p < 1 || M < 1) return R4D_NO(RAD_E_SHAPE);
    if (page && (long)r4d_numel(page) < M) return R4D_NO(RAD_E_SHAPE);
    if (page && !r4d_contig(page)) return R4D_NO(RAD_E_STRIDE);
    if (!page && out->shape[0] < M) return R4D_NO(RAD_E_SHAPE);

    if (kg->rank != 2 || kg->shape[0] < M * ratio || kg->shape[1] != 2 * n ||
        kg->stride[1] != 1 || kg->stride[0] < 2 * n)
        return R4D_NO(RAD_E_SHAPE);
    if (ape->rank != 2 || ape->shape[0] != ratio || ape->shape[1] != n ||
        ape->stride[1] != 1 || ape->stride[0] < n)
        return R4D_NO(RAD_E_SHAPE);
    if ((long)r4d_numel(w) < n || w->rank != 1) return R4D_NO(RAD_E_SHAPE);

    long pos_step = 0;
    if (pos->rank == 2) {
        if (pos->shape[0] < M || pos->shape[1] < 1 || pos->stride[1] != 1)
            return R4D_NO(RAD_E_SHAPE);
        pos_step = (long)pos->stride[0];
    } else if (pos->rank == 1 && pos->shape[0] >= M) {
        pos_step = (long)pos->stride[0];
    } else {
        return R4D_NO(RAD_E_SHAPE);
    }

    const int thr = (int)std::min(512l, ((n + 31) / 32) * 32);
    const bool w_bf16 = is_bf16(w);
    if (w_bf16) {
        hipLaunchKernelGGL(hca_compress_kernel<true>, dim3((unsigned)M), dim3((unsigned)thr), 0,
                           (hipStream_t)s, (const uint16_t*)kg->data,
                           (const float*)ape->data, w->data,
                           page ? (const int32_t*)page->data : nullptr,
                           (const int32_t*)pos->data, (uint16_t*)out->data,
                           (int)n, (int)ratio, (int)rot, (int)rot_off,
                           (long)kg->stride[0], (long)ape->stride[0], (long)w->stride[0],
                           pos_step, out_ps, (long)out->shape[0], eps, theta, rscale, yarn);
    } else {
        hipLaunchKernelGGL(hca_compress_kernel<false>, dim3((unsigned)M), dim3((unsigned)thr), 0,
                           (hipStream_t)s, (const uint16_t*)kg->data,
                           (const float*)ape->data, w->data,
                           page ? (const int32_t*)page->data : nullptr,
                           (const int32_t*)pos->data, (uint16_t*)out->data,
                           (int)n, (int)ratio, (int)rot, (int)rot_off,
                           (long)kg->stride[0], (long)ape->stride[0], (long)w->stride[0],
                           pos_step, out_ps, (long)out->shape[0], eps, theta, rscale, yarn);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

extern "C" int64_t r4d_rad_hca_attn_scratch(const RadArgs* a) {
    const long heads = (long)r4d_geti_or(a, "heads", 0);
    long rows = (long)r4d_geti_or(a, "M", 0);
    if (rows <= 0 && r4d_opt(a, 0)) rows = (long)r4d_opt(a, 0)->shape[0];
    if (heads < 1 || heads > 64 || rows < 1) return 0;
    const long cap = std::min(rows, (long)kHcaSplitMaxRows);
    return (int64_t)cap * heads * hca_splits(heads) * kHcaPart * 4;
}

extern "C" int r4d_rad_hca_attn(const RadArgs* a, RadStream s) {
    const RadTensor* q         = r4d_opt(a, 0);
    const RadTensor* comp_kv   = r4d_opt(a, 1);
    const RadTensor* comp_bt   = r4d_opt(a, 2);
    const RadTensor* raw_kv    = r4d_opt(a, 3);
    const RadTensor* raw_bt    = r4d_opt(a, 4);
    const RadTensor* raw_used  = r4d_opt(a, 5);   /* optional: the window group's seqused */
    const RadTensor* positions = r4d_opt(a, 6);
    const RadTensor* cu        = r4d_opt(a, 7);
    const RadTensor* sinks     = r4d_opt(a, 8);
    const RadTensor* out       = r4d_opt(a, 9);
    const long ratio  = (long)r4d_geti_or(a, "ratio", 0);
    const long anchor = (long)r4d_geti_or(a, "anchor", 0);
    const bool comp   = ratio > 0;
    if (!q || !raw_kv || !raw_bt || !positions || !cu || !sinks || !out)
        return R4D_NO(RAD_E_INVAL);
    if (comp && (!comp_kv || !comp_bt)) return R4D_NO(RAD_E_INVAL);

    if (!is_bf16(q) || (comp && (!is_bf16(comp_kv) || !is_i32(comp_bt))) || !is_bf16(raw_kv) ||
        !is_i32(raw_bt) || !is_i32(positions) || !is_i32(cu) ||
        (!is_f32(sinks) && !is_bf16(sinks)) || !is_bf16(out) || (raw_used && !is_i32(raw_used)))
        return R4D_NO(RAD_E_DTYPE);

    const long M_t   = q->rank >= 2 ? (long)q->shape[0] : 0;
    const long M_p   = (long)r4d_geti_or(a, "M", M_t);
    const long M     = std::min(M_t, M_p);
    const long heads = (long)r4d_geti_or(a, "heads", 0);
    const long D     = (long)r4d_geti_or(a, "latent_dim", 0);
    const long win   = (long)r4d_geti_or(a, "window", 0);
    const long bs    = (long)r4d_geti_or(a, "block_size", 0);
    const float scale = (float)r4d_getf(a, "scale", 0.0);
    if (M_t < 1 || M_p < 1 || M < 1 || M > 65535 || heads < 1 || heads > 64 || D != kHcaD ||
        ratio < 0 || win < 1 || bs < 1 || bs > 256)
        return R4D_NO(RAD_E_SHAPE);
    if (anchor != 0 && anchor != 1) return R4D_NO(RAD_E_INVAL);
    if (!std::isfinite(scale) || scale <= 0.0f) return R4D_NO(RAD_E_INVAL);

    long q_r = 0, q_h = 0, o_r = 0, o_h = 0;
    if (!parse_head_mat_bf16(q, M, heads, D, &q_r, &q_h)) return R4D_NO(RAD_E_SHAPE);
    if (!parse_head_mat_bf16(out, M, heads, D, &o_r, &o_h)) return R4D_NO(RAD_E_SHAPE);

    long comp_p = 0;
    if (comp && !parse_inner_contig_bf16(comp_kv, 1, D, &comp_p)) return R4D_NO(RAD_E_SHAPE);

    if (raw_kv->rank != 4 || raw_kv->shape[0] < 1 || raw_kv->shape[1] != 1 ||
        raw_kv->shape[2] != bs || raw_kv->shape[3] < D ||
        raw_kv->stride[3] != 1 || raw_kv->stride[2] < D ||
        raw_kv->stride[0] < bs * raw_kv->stride[2])
        return R4D_NO(RAD_E_SHAPE);

    if (cu->rank != 1 || !r4d_contig(cu) || cu->shape[0] < 2) return R4D_NO(RAD_E_SHAPE);
    const long seqs = (long)cu->shape[0] - 1;

    if (comp && (comp_bt->rank != 2 || comp_bt->shape[0] < seqs || comp_bt->shape[1] < 1 ||
                 comp_bt->stride[1] < 1 ||
                 comp_bt->stride[0] < comp_bt->shape[1] * comp_bt->stride[1]))
        return R4D_NO(RAD_E_SHAPE);
    if (raw_bt->rank != 2 || raw_bt->shape[0] < seqs || raw_bt->shape[1] < 1 ||
        raw_bt->stride[1] < 1 || raw_bt->stride[0] < raw_bt->shape[1] * raw_bt->stride[1])
        return R4D_NO(RAD_E_SHAPE);

    if (positions->rank != 1 || positions->shape[0] < M) return R4D_NO(RAD_E_SHAPE);
    if (sinks->rank != 1 || sinks->shape[0] < heads) return R4D_NO(RAD_E_SHAPE);
    if (raw_used && (raw_used->rank != 1 || raw_used->shape[0] < seqs)) return R4D_NO(RAD_E_SHAPE);

    const long slots = (a && a->scratch) ? (long)(a->scratch_bytes / (kHcaPart * 4)) : 0;
    int splits = (M >= 16) ? 1 : hca_splits(heads);
    if (M * heads * splits > slots) splits = (int)std::max(1l, slots / (M * heads));

    HcaAttnMeta m{};
    m.q              = (const uint16_t*)q->data;
    m.comp_kv        = comp ? (const uint16_t*)comp_kv->data : nullptr;
    m.comp_bt        = comp ? (const int32_t*)comp_bt->data : nullptr;
    m.raw_kv         = (const uint16_t*)raw_kv->data;
    m.raw_bt         = (const int32_t*)raw_bt->data;
    m.raw_used       = raw_used ? (const int32_t*)raw_used->data : nullptr;
    m.used_s         = raw_used ? (long)raw_used->stride[0] : 0;
    m.pos            = (const int32_t*)positions->data;
    m.cu             = (const int32_t*)cu->data;
    m.sinks          = sinks->data;
    m.out_or_scratch = splits > 1 ? a->scratch : nullptr;
    m.out            = (uint16_t*)out->data;
    m.rows           = (int)M;
    m.heads          = (int)heads;
    m.ratio          = (int)ratio;
    m.window         = (int)win;
    m.bs             = (int)bs;
    m.seqs           = (int)seqs;
    m.splits         = splits;
    m.anchor         = (int)anchor;
    m.comp_blocks    = comp ? (int)comp_bt->shape[1] : 0;
    m.raw_blocks     = (int)raw_bt->shape[1];
    m.comp_pages     = comp ? (long)comp_kv->shape[0] : 0;
    m.raw_pages      = (long)raw_kv->shape[0];
    m.q_r            = q_r;
    m.q_h            = q_h;
    m.o_r            = o_r;
    m.o_h            = o_h;
    m.comp_p         = comp_p;
    m.raw_p          = (long)raw_kv->stride[0];
    m.raw_t          = (long)raw_kv->stride[2];
    m.cbt_r          = comp ? (long)comp_bt->stride[0] : 0;
    m.cbt_c          = comp ? (long)comp_bt->stride[1] : 0;
    m.rbt_r          = (long)raw_bt->stride[0];
    m.rbt_c          = (long)raw_bt->stride[1];
    m.pos_s          = (long)positions->stride[0];
    m.sink_s         = (long)sinks->stride[0];
    m.scale          = scale;

    const bool sink_bf16 = is_bf16(sinks);

    /* A prefill chunk: one 16/32/48/64-head WMMA workgroup a row (r4d_latent_mqa_wmma.h). */
    if (M >= r4d_lmqa::kMinRows && r4d_lmqa::heads_ok(heads) && anchor == 0 &&
        r4d_lmqa::aligned16(q->data, q_r, q_h) && r4d_lmqa::aligned16(out->data, o_r, o_h) &&
        r4d_lmqa::aligned16(raw_kv->data, m.raw_p, m.raw_t) &&
        (!comp || r4d_lmqa::aligned16(comp_kv->data, comp_p))) {
        HcaSrc::Meta w{};
        w.c.q     = m.q;
        w.c.out   = m.out;
        w.c.sinks = m.sinks;
        w.c.q_r   = q_r; w.c.q_h = q_h;
        w.c.o_r   = o_r; w.c.o_h = o_h;
        w.c.sk_s  = m.sink_s;
        w.c.scale = scale;
        w.comp_kv = m.comp_kv; w.comp_bt = m.comp_bt; w.raw_kv = m.raw_kv; w.raw_bt = m.raw_bt;
        w.raw_used = m.raw_used; w.pos = m.pos; w.cu = m.cu;
        w.rows = m.rows; w.ratio = m.ratio; w.window = m.window; w.bs = m.bs; w.seqs = m.seqs;
        w.comp_blocks = m.comp_blocks; w.raw_blocks = m.raw_blocks;
        w.comp_pages = m.comp_pages; w.raw_pages = m.raw_pages; w.comp_p = m.comp_p;
        w.raw_p = m.raw_p; w.raw_t = m.raw_t; w.cbt_r = m.cbt_r; w.cbt_c = m.cbt_c;
        w.rbt_r = m.rbt_r; w.rbt_c = m.rbt_c; w.pos_s = m.pos_s; w.used_s = m.used_s;
        auto wl = [&](auto hh, auto sk) {
            constexpr int HH = decltype(hh)::value, SK = decltype(sk)::value;
            return R4D_EMIT(s, (r4d_lmqa::latent_mqa_wmma<HcaSrc, HH, 0, SK>), dim3((unsigned)M),
                            dim3(r4d_lmqa::wmma_threads(HH)), 0, w);
        };
        auto wh = [&](auto sk) {
            if (heads == 16) return wl(std::integral_constant<int, 16>{}, sk);
            if (heads == 32) return wl(std::integral_constant<int, 32>{}, sk);
            if (heads == 48) return wl(std::integral_constant<int, 48>{}, sk);
            return wl(std::integral_constant<int, 64>{}, sk);
        };
        if (sink_bf16) return wh(std::integral_constant<int, 2>{});
        return wh(std::integral_constant<int, 1>{});
    }

    const dim3 agrid((unsigned)M, (unsigned)((heads + 3) / 4), (unsigned)splits);
    if (sink_bf16) {
        hipLaunchKernelGGL(attend_hca<true>, agrid, dim3(128), 0, (hipStream_t)s, m);
        if (splits > 1)
            hipLaunchKernelGGL(merge_hca<true>, dim3((unsigned)M, (unsigned)((heads + 3) / 4)),
                               dim3(128), 0, (hipStream_t)s, m);
    } else {
        hipLaunchKernelGGL(attend_hca<false>, agrid, dim3(128), 0, (hipStream_t)s, m);
        if (splits > 1)
            hipLaunchKernelGGL(merge_hca<false>, dim3((unsigned)M, (unsigned)((heads + 3) / 4)),
                               dim3(128), 0, (hipStream_t)s, m);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}
