/* Ported from libr4d/r4d_hca.hip, verbatim but for the r4d_ -> r3dh_ rename, with the two
 * gfx12 WMMA fast paths surgically removed (wave 2, worker F):
 *   - vha_postmix_wmma (M >= 64 at 16/32/64 heads) and the r4d_lmqa::latent_mqa_wmma prefill
 *     form of hca_attn both compile only for RDNA4's wmma intrinsics and fragment layout;
 *     libr3d serves RDNA3, where the wave-matrix fragment layout differs (r3dh_wmma.h), and
 *     libhalo never ported these two kernels.
 *   - The scalar kernels that remain (vha_postmix_kernel / vha_postmix_f32, hca_compress_kernel,
 *     attend_hca / merge_hca) cover every geometry the rows' constraint bands declare -- the
 *     WMMA forms are large-M optimizations computing the same arithmetic (vha_postmix_wmma
 *     differs only in summation order, which the row's own prose already discloses). The
 *     entries fall through to the scalar kernels at every M; the cost is prefill throughput at
 *     16/32/64 heads and large M, not coverage. libr4d is the control for the rows. */
/* r3dh_hca.hip -- ERNIE-5.5 Hierarchical Context Attention (HCA) & Value-Head Attention (VHA):
 *   - r3dh_rad_vha_postmix: low-rank per-head post-attention mix (I + bf16(V @ U^T))
 *   - r3dh_rad_hca_compress: per-block channel softmax pooling + RMSNorm + GPT-J YaRN RoPE
 *   - r3dh_rad_hca_attn (+ scratch): causal latent MQA over compressed blocks union raw window + sink
 *     (ratio 0: the window alone; anchor 1: a block drafter's shared anchor window)
 */
#include "r3dh_common.h"
#include "r3dh_args.h"
#include "r3dh_chain.h"
#include "rad_yarn.h"
#include "r3dh_emit.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdint>
#include <type_traits>

/* A chained launch only at steps of up to 32 token rows, mirroring r4d_chain.h's bound:
 * r3dh_chain.h has no twin of r4d_chain_rows_ok, and the vha/hca entries gate `chain` on it. */
constexpr long long kR3DHChainMaxRows = 32;
inline bool r3dh_chain_rows_ok(long long rows) { return rows <= kR3DHChainMaxRows; }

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
template <int HEADS, int RANK, class CH = HaloUnchained>
__global__ __launch_bounds__(kVhaThreads) void vha_postmix_f32(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ u,
    const uint16_t* __restrict__ v, uint16_t* __restrict__ out,
    int M, int rows_per_block, int heads, int hd, int rank,
    long x_rs, long x_hs, long u_rs, long u_ds, long v_rs, long v_ds,
    long o_rs, long o_hs) {
    const int m0   = (int)blockIdx.y * rows_per_block;
    const int col0 = (int)blockIdx.x * kVhaTile;
    const int tid  = (int)threadIdx.x;
    if (CH::on) r3dh_chain_wait();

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
    if (CH::on) r3dh_chain_done();
}

template <class CH = HaloUnchained>
__global__ __launch_bounds__(kVhaThreads) void vha_postmix_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ u,
    const uint16_t* __restrict__ v, uint16_t* __restrict__ out,
    int M, int rows_per_block, int heads, int hd, int rank,
    long x_rs, long x_hs, long u_rs, long u_ds, long v_rs, long v_ds,
    long o_rs, long o_hs) {
    if (CH::on) r3dh_chain_wait();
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
    if (CH::on) r3dh_chain_done();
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

    const float wsum = r3dh_wave_sum(ss);
    const int wid = tid >> 5, lane = tid & 31, nwaves = nthr >> 5;
    if (lane == 0) sh_red[wid] = wsum;
    __syncthreads();

    if (tid < 32) {
        const float x = (tid < nwaves) ? sh_red[tid] : 0.0f;
        const float tot = r3dh_wave_sum(x);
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
};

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
        const float sc = r3dh_wave_sum(dot) * m.scale;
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

} /* namespace */

static int vha_rows_per_block(long M, long hd) {
    if (M <= 2) return kVhaRowsSmall;
    return (M <= 16 && hd < 512) ? 4 : kVhaRows;
}

extern "C" int r3dh_rad_vha_postmix(const RadArgs* a, RadStream s) {
    const RadTensor* x   = r3dh_opt(a, 0);
    const RadTensor* u   = r3dh_opt(a, 1);
    const RadTensor* v   = r3dh_opt(a, 2);
    const RadTensor* out = r3dh_opt(a, 3);
    if (!x || !u || !v || !out) return R3DH_NO(RAD_E_INVAL);
    if (x->data == out->data) return R3DH_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(u) || !is_bf16(v) || !is_bf16(out))
        return R3DH_NO(RAD_E_DTYPE);

    const long M_t   = x->rank >= 2 ? (long)x->shape[0] : 0;
    const long M_p   = (long)r3dh_geti_or(a, "M", M_t);
    const long M     = std::min(M_t, M_p);
    const long heads = (long)r3dh_geti_or(a, "heads", 0);
    const long hd    = (long)r3dh_geti_or(a, "head_dim", 0);
    const long rank  = (long)r3dh_geti_or(a, "rank", 0);
    if (M_t < 1 || M_p < 1 || M < 1 || M > 65535 || heads < 1 || heads > 64 || hd < 1 ||
        rank < 1 || rank > 64)
        return R3DH_NO(RAD_E_SHAPE);

    long x_rs = 0, x_hs = 0, o_rs = 0, o_hs = 0;
    if (!parse_head_mat_bf16(x, M, heads, hd, &x_rs, &x_hs)) return R3DH_NO(RAD_E_SHAPE);
    if (!parse_head_mat_bf16(out, M, heads, hd, &o_rs, &o_hs)) return R3DH_NO(RAD_E_SHAPE);

    if (u->rank != 2 || u->shape[0] != heads || u->shape[1] != rank || u->stride[1] < 1 ||
        u->stride[0] < rank * u->stride[1])
        return R3DH_NO(RAD_E_SHAPE);
    if (v->rank != 2 || v->shape[0] != heads || v->shape[1] != rank || v->stride[1] < 1 ||
        v->stride[0] < rank * v->stride[1])
        return R3DH_NO(RAD_E_SHAPE);

    const int rows_per_block = vha_rows_per_block(M, hd);
    const dim3 grid((unsigned)((hd + kVhaTile - 1) / kVhaTile),
                    (unsigned)((M + rows_per_block - 1) / rows_per_block));
    const bool chain = r3dh_geti_or(a, "chain", 0) != 0 && r3dh_chain_rows_ok(M);
#define R3DH_VHA_L(K_)                                                                             \
    hipLaunchKernelGGL(K_, grid, dim3(kVhaThreads), 0, (hipStream_t)s,                            \
                       (const uint16_t*)x->data, (const uint16_t*)u->data,                        \
                       (const uint16_t*)v->data, (uint16_t*)out->data,                            \
                       (int)M, rows_per_block, (int)heads, (int)hd, (int)rank,                    \
                       x_rs, x_hs, (long)u->stride[0], (long)u->stride[1],                        \
                       (long)v->stride[0], (long)v->stride[1], o_rs, o_hs)
    /* The served shape (64 heads, rank 16) takes the templated f32 form, chained or not: the
     * mix dots and the 64-term output sums unroll (kbench: 8.9 us vs 43.7 at M=1) and the CH
     * parameter brackets that with the chain wait and completion like every other decode row. */
    if (chain && heads == 64 && rank == 16)     R3DH_VHA_L((vha_postmix_f32<64, 16, r4dchain>));
    else if (chain)                             R3DH_VHA_L(vha_postmix_kernel<r4dchain>);
    else if (heads == 64 && rank == 16)         R3DH_VHA_L((vha_postmix_f32<64, 16>));
    else                                        R3DH_VHA_L(vha_postmix_kernel<HaloUnchained>);
#undef R3DH_VHA_L
    return hipGetLastError() == hipSuccess ? RAD_OK : R3DH_NO(RAD_E_DEVICE);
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

template <class CH = HaloUnchained>
__global__ __launch_bounds__(kVhaHalfThreads) void vha_postmix_partial_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ u, float* __restrict__ part,
    int M, int rows_per_block, int heads, int hd, int rank,
    long x_rs, long x_hs, long u_rs, long u_ds, long p_rs, long p_hs) {
    if (CH::on) r3dh_chain_wait();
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
    if (CH::on) r3dh_chain_done();
}

template <class CH = HaloUnchained>
__global__ __launch_bounds__(kVhaHalfThreads) void vha_postmix_finish_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ v, const float* __restrict__ part,
    uint16_t* __restrict__ out, int M, int rows_per_block, int heads, int hd, int rank,
    long x_rs, long x_hs, long v_rs, long v_ds, long p_rs, long p_hs, long o_rs, long o_hs) {
    if (CH::on) r3dh_chain_wait();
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
    if (CH::on) r3dh_chain_done();
}

/* Both forms share the geometry checks; `part` is the f32 slab the world adds. */
static int vha_split_geom(const RadArgs* a, const RadTensor* x, const RadTensor* uv,
                          const RadTensor* part, bool out_bf16, const RadTensor* out,
                          long* M, long x_rs[2], long x_hs[2], long uv_rs[2], long uv_ds[2],
                          long p_rs[2], long p_hs[2], long o_rs[2], long o_hs[2]) {
    const long M_t = x->rank >= 2 ? (long)x->shape[0] : 0;
    const long M_p = (long)r3dh_geti_or(a, "M", M_t);
    const long heads = (long)r3dh_geti_or(a, "heads", 0);
    const long hd    = (long)r3dh_geti_or(a, "head_dim", 0);
    const long rank  = (long)r3dh_geti_or(a, "rank", 0);
    *M = std::min(M_t, M_p);
    if (M_t < 1 || M_p < 1 || *M < 1 || *M > 65535 || heads < 1 || heads > 64 || hd < 1 ||
        rank < 1 || rank > 64)
        return R3DH_NO(RAD_E_SHAPE);
    if (!parse_head_mat_bf16(x, *M, heads, hd, x_rs, x_hs)) return R3DH_NO(RAD_E_SHAPE);
    if (!parse_head_mat_f32(part, *M, rank, hd, p_rs, p_hs)) return R3DH_NO(RAD_E_SHAPE);
    if (uv->rank != 2 || uv->shape[0] != heads || uv->shape[1] != rank || uv->stride[1] < 1 ||
        uv->stride[0] < rank * uv->stride[1])
        return R3DH_NO(RAD_E_SHAPE);
    *uv_rs = (long)uv->stride[0];
    *uv_ds = (long)uv->stride[1];
    if (out_bf16) {
        if (!parse_head_mat_bf16(out, *M, heads, hd, o_rs, o_hs)) return R3DH_NO(RAD_E_SHAPE);
        if (x->data == out->data) return R3DH_NO(RAD_E_INVAL);
    }
    (void)heads; (void)hd;
    return RAD_OK;
}

extern "C" int r3dh_rad_vha_postmix_partial(const RadArgs* a, RadStream s) {
    const RadTensor* x    = r3dh_opt(a, 0);
    const RadTensor* u    = r3dh_opt(a, 1);
    const RadTensor* part = r3dh_opt(a, 2);
    if (!x || !u || !part) return R3DH_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(u) || !is_f32(part)) return R3DH_NO(RAD_E_DTYPE);
    long M, x_rs, x_hs, u_rs, u_ds, p_rs, p_hs, o_rs, o_hs;
    const int st = vha_split_geom(a, x, u, part, false, nullptr, &M, &x_rs, &x_hs, &u_rs, &u_ds,
                                  &p_rs, &p_hs, &o_rs, &o_hs);
    if (st != RAD_OK) return st;
    const long hd = (long)r3dh_geti_or(a, "head_dim", 0);
    const int rows_per_block = vha_rows_per_block(M, hd);
    const dim3 grid((unsigned)((hd + kVhaHalf - 1) / kVhaHalf),
                    (unsigned)((M + rows_per_block - 1) / rows_per_block));
    const bool chain = r3dh_geti_or(a, "chain", 0) != 0 && r3dh_chain_rows_ok(M);
#define R3DH_VHAP_L(K_)                                                       \
    hipLaunchKernelGGL(K_, grid, dim3(kVhaHalfThreads), 0, (hipStream_t)s,     \
                       (const uint16_t*)x->data, (const uint16_t*)u->data,     \
                       (float*)part->data, (int)M, rows_per_block,             \
                       (int)r3dh_geti_or(a, "heads", 0),                        \
                       (int)r3dh_geti_or(a, "head_dim", 0),                      \
                       (int)r3dh_geti_or(a, "rank", 0), x_rs, x_hs, u_rs, u_ds, p_rs, p_hs)
    if (chain) R3DH_VHAP_L(vha_postmix_partial_kernel<r4dchain>);
    else       R3DH_VHAP_L(vha_postmix_partial_kernel<HaloUnchained>);
#undef R3DH_VHAP_L
    return hipGetLastError() == hipSuccess ? RAD_OK : R3DH_NO(RAD_E_DEVICE);
}

extern "C" int r3dh_rad_vha_postmix_finish(const RadArgs* a, RadStream s) {
    const RadTensor* x    = r3dh_opt(a, 0);
    const RadTensor* v    = r3dh_opt(a, 1);
    const RadTensor* part = r3dh_opt(a, 2);
    const RadTensor* out  = r3dh_opt(a, 3);
    if (!x || !v || !part || !out) return R3DH_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(v) || !is_bf16(out) || !is_f32(part))
        return R3DH_NO(RAD_E_DTYPE);
    long M, x_rs, x_hs, v_rs, v_ds, p_rs, p_hs, o_rs, o_hs;
    const int st = vha_split_geom(a, x, v, part, true, out, &M, &x_rs, &x_hs, &v_rs, &v_ds,
                                  &p_rs, &p_hs, &o_rs, &o_hs);
    if (st != RAD_OK) return st;
    const long hd = (long)r3dh_geti_or(a, "head_dim", 0);
    const int rows_per_block = vha_rows_per_block(M, hd);
    const dim3 grid((unsigned)((hd + kVhaHalf - 1) / kVhaHalf),
                    (unsigned)((M + rows_per_block - 1) / rows_per_block));
    const bool chain = r3dh_geti_or(a, "chain", 0) != 0 && r3dh_chain_rows_ok(M);
#define R3DH_VHAF_L(K_)                                                       \
    hipLaunchKernelGGL(K_, grid, dim3(kVhaHalfThreads), 0, (hipStream_t)s,     \
                       (const uint16_t*)x->data, (const uint16_t*)v->data,     \
                       (const float*)part->data, (uint16_t*)out->data, (int)M,  \
                       rows_per_block, (int)r3dh_geti_or(a, "heads", 0),        \
                       (int)r3dh_geti_or(a, "head_dim", 0),                      \
                       (int)r3dh_geti_or(a, "rank", 0), x_rs, x_hs, v_rs, v_ds,  \
                       p_rs, p_hs, o_rs, o_hs)
    if (chain) R3DH_VHAF_L(vha_postmix_finish_kernel<r4dchain>);
    else       R3DH_VHAF_L(vha_postmix_finish_kernel<HaloUnchained>);
#undef R3DH_VHAF_L
    return hipGetLastError() == hipSuccess ? RAD_OK : R3DH_NO(RAD_E_DEVICE);
}

extern "C" int r3dh_rad_hca_compress(const RadArgs* a, RadStream s) {
    const RadTensor* kg   = r3dh_opt(a, 0);
    const RadTensor* ape  = r3dh_opt(a, 1);
    const RadTensor* w    = r3dh_opt(a, 2);
    const RadTensor* page = r3dh_opt(a, 3);
    const RadTensor* pos  = r3dh_opt(a, 4);
    const RadTensor* out  = r3dh_opt(a, 5);
    if (!kg || !ape || !w || !pos || !out) return R3DH_NO(RAD_E_INVAL);
    if (!is_bf16(kg) || !is_f32(ape) || (!is_f32(w) && !is_bf16(w)) ||
        (page && !is_i32(page)) || !is_i32(pos) || !is_bf16(out))
        return R3DH_NO(RAD_E_DTYPE);

    const long n       = (long)r3dh_geti_or(a, "n", 0);
    const long ratio   = (long)r3dh_geti_or(a, "ratio", 0);
    const long rot     = (long)r3dh_geti_or(a, "rotary_dim", 0);
    const long rot_off = (long)r3dh_geti_or(a, "rotary_offset", 0);
    if (n < 32 || n > 1024 || ratio < 1 || rot < 0 || rot > n || (rot & 1) ||
        rot_off < 0 || rot_off + rot > n)
        return R3DH_NO(RAD_E_SHAPE);
    if ((long)r3dh_geti_or(a, "block_size", ratio) != ratio) return R3DH_NO(RAD_E_SHAPE);

    const float eps    = (float)r3dh_getf(a, "eps", 1e-6);
    const float theta  = (float)r3dh_getf(a, "theta", 160000.0);
    const float rscale = (float)r3dh_getf(a, "scale", 1.0);
    if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(theta) || theta <= 0.0f ||
        !std::isfinite(rscale) || rscale <= 0.0f)
        return R3DH_NO(RAD_E_INVAL);

    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return R3DH_NO(RAD_E_INVAL);
    if (yarn.factor != 0.0f && (rot <= 0 || rscale != 1.0f)) return R3DH_NO(RAD_E_UNSUPPORTED);

    long out_ps = 0;
    if (!parse_inner_contig_bf16(out, 1, n, &out_ps)) return R3DH_NO(RAD_E_SHAPE);
    const long M_t = page ? (long)r3dh_numel(page) : (long)out->shape[0];
    const long M_p = (long)r3dh_geti_or(a, "M", M_t);
    const long M   = std::min(M_t, M_p);
    if (M_t < 1 || M_p < 1 || M < 1) return R3DH_NO(RAD_E_SHAPE);
    if (page && (long)r3dh_numel(page) < M) return R3DH_NO(RAD_E_SHAPE);
    if (page && !r3dh_contig(page)) return R3DH_NO(RAD_E_STRIDE);
    if (!page && out->shape[0] < M) return R3DH_NO(RAD_E_SHAPE);

    if (kg->rank != 2 || kg->shape[0] < M * ratio || kg->shape[1] != 2 * n ||
        kg->stride[1] != 1 || kg->stride[0] < 2 * n)
        return R3DH_NO(RAD_E_SHAPE);
    if (ape->rank != 2 || ape->shape[0] != ratio || ape->shape[1] != n ||
        ape->stride[1] != 1 || ape->stride[0] < n)
        return R3DH_NO(RAD_E_SHAPE);
    if ((long)r3dh_numel(w) < n || w->rank != 1) return R3DH_NO(RAD_E_SHAPE);

    long pos_step = 0;
    if (pos->rank == 2) {
        if (pos->shape[0] < M || pos->shape[1] < 1 || pos->stride[1] != 1)
            return R3DH_NO(RAD_E_SHAPE);
        pos_step = (long)pos->stride[0];
    } else if (pos->rank == 1 && pos->shape[0] >= M) {
        pos_step = (long)pos->stride[0];
    } else {
        return R3DH_NO(RAD_E_SHAPE);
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
    return hipGetLastError() == hipSuccess ? RAD_OK : R3DH_NO(RAD_E_DEVICE);
}

extern "C" int64_t r3dh_rad_hca_attn_scratch(const RadArgs* a) {
    const long heads = (long)r3dh_geti_or(a, "heads", 0);
    long rows = (long)r3dh_geti_or(a, "M", 0);
    if (rows <= 0 && r3dh_opt(a, 0)) rows = (long)r3dh_opt(a, 0)->shape[0];
    if (heads < 1 || heads > 64 || rows < 1) return 0;
    const long cap = std::min(rows, (long)kHcaSplitMaxRows);
    return (int64_t)cap * heads * hca_splits(heads) * kHcaPart * 4;
}

extern "C" int r3dh_rad_hca_attn(const RadArgs* a, RadStream s) {
    const RadTensor* q         = r3dh_opt(a, 0);
    const RadTensor* comp_kv   = r3dh_opt(a, 1);
    const RadTensor* comp_bt   = r3dh_opt(a, 2);
    const RadTensor* raw_kv    = r3dh_opt(a, 3);
    const RadTensor* raw_bt    = r3dh_opt(a, 4);
    const RadTensor* raw_used  = r3dh_opt(a, 5);   /* optional: the window group's seqused */
    const RadTensor* positions = r3dh_opt(a, 6);
    const RadTensor* cu        = r3dh_opt(a, 7);
    const RadTensor* sinks     = r3dh_opt(a, 8);
    const RadTensor* out       = r3dh_opt(a, 9);
    const long ratio  = (long)r3dh_geti_or(a, "ratio", 0);
    const long anchor = (long)r3dh_geti_or(a, "anchor", 0);
    const bool comp   = ratio > 0;
    if (!q || !raw_kv || !raw_bt || !positions || !cu || !sinks || !out)
        return R3DH_NO(RAD_E_INVAL);
    if (comp && (!comp_kv || !comp_bt)) return R3DH_NO(RAD_E_INVAL);

    if (!is_bf16(q) || (comp && (!is_bf16(comp_kv) || !is_i32(comp_bt))) || !is_bf16(raw_kv) ||
        !is_i32(raw_bt) || !is_i32(positions) || !is_i32(cu) ||
        (!is_f32(sinks) && !is_bf16(sinks)) || !is_bf16(out) || (raw_used && !is_i32(raw_used)))
        return R3DH_NO(RAD_E_DTYPE);

    const long M_t   = q->rank >= 2 ? (long)q->shape[0] : 0;
    const long M_p   = (long)r3dh_geti_or(a, "M", M_t);
    const long M     = std::min(M_t, M_p);
    const long heads = (long)r3dh_geti_or(a, "heads", 0);
    const long D     = (long)r3dh_geti_or(a, "latent_dim", 0);
    const long win   = (long)r3dh_geti_or(a, "window", 0);
    const long bs    = (long)r3dh_geti_or(a, "block_size", 0);
    const float scale = (float)r3dh_getf(a, "scale", 0.0);
    if (M_t < 1 || M_p < 1 || M < 1 || M > 65535 || heads < 1 || heads > 64 || D != kHcaD ||
        ratio < 0 || win < 1 || bs < 1 || bs > 256)
        return R3DH_NO(RAD_E_SHAPE);
    if (anchor != 0 && anchor != 1) return R3DH_NO(RAD_E_INVAL);
    if (!std::isfinite(scale) || scale <= 0.0f) return R3DH_NO(RAD_E_INVAL);

    long q_r = 0, q_h = 0, o_r = 0, o_h = 0;
    if (!parse_head_mat_bf16(q, M, heads, D, &q_r, &q_h)) return R3DH_NO(RAD_E_SHAPE);
    if (!parse_head_mat_bf16(out, M, heads, D, &o_r, &o_h)) return R3DH_NO(RAD_E_SHAPE);

    long comp_p = 0;
    if (comp && !parse_inner_contig_bf16(comp_kv, 1, D, &comp_p)) return R3DH_NO(RAD_E_SHAPE);

    if (raw_kv->rank != 4 || raw_kv->shape[0] < 1 || raw_kv->shape[1] != 1 ||
        raw_kv->shape[2] != bs || raw_kv->shape[3] < D ||
        raw_kv->stride[3] != 1 || raw_kv->stride[2] < D ||
        raw_kv->stride[0] < bs * raw_kv->stride[2])
        return R3DH_NO(RAD_E_SHAPE);

    if (cu->rank != 1 || !r3dh_contig(cu) || cu->shape[0] < 2) return R3DH_NO(RAD_E_SHAPE);
    const long seqs = (long)cu->shape[0] - 1;

    if (comp && (comp_bt->rank != 2 || comp_bt->shape[0] < seqs || comp_bt->shape[1] < 1 ||
                 comp_bt->stride[1] < 1 ||
                 comp_bt->stride[0] < comp_bt->shape[1] * comp_bt->stride[1]))
        return R3DH_NO(RAD_E_SHAPE);
    if (raw_bt->rank != 2 || raw_bt->shape[0] < seqs || raw_bt->shape[1] < 1 ||
        raw_bt->stride[1] < 1 || raw_bt->stride[0] < raw_bt->shape[1] * raw_bt->stride[1])
        return R3DH_NO(RAD_E_SHAPE);

    if (positions->rank != 1 || positions->shape[0] < M) return R3DH_NO(RAD_E_SHAPE);
    if (sinks->rank != 1 || sinks->shape[0] < heads) return R3DH_NO(RAD_E_SHAPE);
    if (raw_used && (raw_used->rank != 1 || raw_used->shape[0] < seqs)) return R3DH_NO(RAD_E_SHAPE);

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
    return hipGetLastError() == hipSuccess ? RAD_OK : R3DH_NO(RAD_E_DEVICE);
}
