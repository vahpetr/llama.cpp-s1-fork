// r4d_engram_bf16.hip -- Hy4-flash's Engram: engram_ids, engram_norm, engram_gate.
//
//   engram_ids   c_k = map[t_k] (the pad id before the document start, and for an id outside the
//                map), m_k = c_k * mult[k] in wrapping int64, mix_g = m_0 ^ .. ^ m_{g-1}, head i of
//                order g: floor_mod(mix_g, vocab_sizes[i]) + offsets[i]; mask = tok not in
//                {pad, image, video}. `state` is ngram_ids' window of committed ids. With
//                `ahead_ids`, `tok` runs on past the step's rows into the last sequence's following
//                prompt, whose ids (no mask) go there: the read-ahead hint of a host gather. The
//                caller's cu ends at the step's last row, the last sequence's (the host libraries
//                check it; here it is the contract).
//   engram_norm  y[i] = bf16(gain[i] * x[i] * rsqrt(mean_head(x^2) + eps)), one rms a head
//   engram_gate  main = w_val * val * rsqrt(mean(val^2) + eps); per stream c:
//                kn = w_key*key*rsqrt(..), qn = w_query*h_c*rsqrt(..), d = (sum kn*qn) n^-0.5,
//                g = sigmoid(sign(d) sqrt(max(|d|, 1e-6))), h_c += bf16(g*main + w_branch*main);
//                rows with mask 0 are untouched
//
// libref/ref_hy4.cpp is the oracle, kernels/engram.md the design; written for this repository.
//
// engram_ids is two launches. The first, one thread a (row, head), reads the window `state` as it
// was before the step and writes ids and mask. The second, one thread a sequence, rewrites the
// window by ple_conv's rule (a decode step, `num_accepted` present: the old ids shift down one and
// every id of the step is appended; otherwise the last ngram-1 ids land at offset zero). Integer
// results are exact: ids and masks are byte-identical to libref's.
//
// engram_gate: one workgroup of 256 threads a token row, every reduction a workgroup sum; three
// phases (the squares of val, key and h per stream; the dots; the update), each reading its
// operands again from the cache. The sums are f32 (libref's are double), so the gate agrees to
// rounding: d to 1e-5 relative, h within one bf16 ulp of the update's size. LDS under 1 KiB.
#include <hip/hip_runtime.h>
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_ihc.h"
#include "r4d_launch.h"
#include <cmath>
#include <cstdint>

namespace {

enum { kEgThreads = 256, kEgWaves = kEgThreads / 32 };

__device__ __forceinline__ float eg_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ int64_t eg_floor_mod(int64_t a, int64_t b) {
    const int64_t r = a % b;
    return r < 0 ? r + b : r;
}

// The sequence a row belongs to: the last s with cu[s] <= m. -1 past the last row.
__device__ __forceinline__ int32_t eg_seq_of(const int32_t* __restrict__ cu, int32_t n_seq,
                                             int32_t m) {
    if (m < cu[0] || m >= cu[n_seq]) return -1;
    int32_t lo = 0, hi = n_seq;  // cu[lo] <= m < cu[hi]
    while (hi - lo > 1) {
        const int32_t mid = (lo + hi) >> 1;
        if (cu[mid] <= m) lo = mid;
        else hi = mid;
    }
    return lo;
}

struct EngramIds {
    const int32_t* tok;
    const int32_t* state;
    const int32_t* cu;
    const int32_t* pos;
    const int32_t* map;
    const int64_t* mult;
    const int64_t* vsz;
    const int64_t* off;
    const int32_t* nacc;   // may be null
    const int32_t* sidx;   // may be null
    int32_t* ahead;        // may be null: the following prompt's ids, A rows past the step's M
    int32_t M, A, heads, ngram, pad, msize, image, video, n_seq, W;
    uint64_t sp, ip, ap;   // the window's row pitch, ids' and ahead's row pitch
};

template <bool I64>
__device__ __forceinline__ void engram_ids_body(EngramIds p, void* __restrict__ ids_,
                                                int32_t* __restrict__ mask) {
    const uint64_t g = (uint64_t)blockIdx.x * 256u + threadIdx.x;
    if (g >= (uint64_t)(p.M + p.A) * (uint64_t)p.heads) return;
    const int32_t m = (int32_t)(g / (uint32_t)p.heads), head = (int32_t)(g % (uint32_t)p.heads);
    // A row past the step's is the last sequence's following prompt (`ahead`).
    const bool ah = m >= p.M;
    const int32_t s = ah ? p.n_seq - 1 : eg_seq_of(p.cu, p.n_seq, m);
    if (s < 0) return;
    const int32_t slot = p.sidx ? p.sidx[s] : s;
    if (slot < 0) return;
    const int32_t ctx = p.ngram - 1, per = p.heads / ctx;
    const int32_t o = p.nacc ? p.nacc[s] - 1 : 0;
    if (o < 0 || o + ctx > p.W) return;
    const int32_t bos = p.cu[s], t = m - bos;
    const int32_t* __restrict__ st = p.state + (uint64_t)slot * p.sp + o;
    const int32_t order = head / per + 1;   // the head's mix XORs shifts 0 .. order
    const int32_t pm = ah ? p.pos[p.M - 1] + 1 + (m - p.M) : p.pos[m];
    const int64_t map_pad = p.map[p.pad];
    int64_t mix = 0;
    for (int32_t k = 0; k <= order; ++k) {
        int64_t c = map_pad;
        if (pm >= k) {
            const int32_t q = ctx + t - k;
            const int32_t tk = q < ctx ? st[q] : p.tok[bos + q - ctx];
            if (tk >= 0 && tk < p.msize) c = p.map[tk];
        }
        const int64_t x = (int64_t)((uint64_t)c * (uint64_t)p.mult[k]);
        mix = k == 0 ? x : (mix ^ x);
    }
    const int64_t vs = p.vsz[head];
    const int64_t id = (vs > 0 ? eg_floor_mod(mix, vs) : 0) + p.off[head];
    if (ah) {
        p.ahead[(uint64_t)(m - p.M) * p.ap + head] = (int32_t)id;
        return;
    }
    if (I64) ((int64_t*)ids_)[(uint64_t)m * p.ip + head] = id;
    else     ((int32_t*)ids_)[(uint64_t)m * p.ip + head] = (int32_t)id;
    if (head == 0) {
        const int32_t t0 = p.tok[m];
        mask[m] = t0 != p.pad && t0 != p.image && t0 != p.video ? 1 : 0;
    }
}

// CH `r4dchain`: the chained form (r4d_chain.h). Each kernel of this file keeps its body (early
// returns and all) in a device function and the wrapper brackets it, so every block counts once.
template <bool I64, class CH>
__global__ __launch_bounds__(256) void engram_ids_kernel(EngramIds p, void* __restrict__ ids_,
                                                         int32_t* __restrict__ mask) {
    if (CH::on) r4d_chain_wait();
    engram_ids_body<I64>(p, ids_, mask);
    if (CH::on) r4d_chain_done();
}

// The window after the step; one thread a sequence, the old ids copied out before any is written.
__device__ __forceinline__ void engram_state_body(EngramIds p) {
    const int32_t s = (int32_t)(blockIdx.x * 64u + threadIdx.x);
    if (s >= p.n_seq) return;
    const int32_t bos = p.cu[s], T = p.cu[s + 1] - bos;
    if (T <= 0) return;
    const int32_t slot = p.sidx ? p.sidx[s] : s;
    if (slot < 0) return;
    const int32_t ctx = p.ngram - 1;
    const int32_t o = p.nacc ? p.nacc[s] - 1 : 0;
    if (o < 0 || o + ctx > p.W || (p.nacc && ctx - 1 + T > p.W)) return;
    int32_t* __restrict__ sb = const_cast<int32_t*>(p.state) + (uint64_t)slot * p.sp;
    /* The new window's first ctx entries, every old id read before any is written. Constant
     * indices only, so they stay in registers (a dynamic index would spill them to scratch). */
    int32_t nv[7];
#pragma unroll
    for (int32_t i = 0; i < 7; ++i) {
        nv[i] = 0;
        if (i < ctx) {
            if (p.nacc) {   // the old ids shifted down one; the last entry is the step's first id
                nv[i] = i + 1 < ctx ? sb[o + i + 1] : p.tok[bos];
            } else {        // the last ctx ids of (old window, step)
                const int32_t src = T - ctx + i;
                nv[i] = src >= 0 ? p.tok[bos + src] : sb[o + T + i];
            }
        }
    }
#pragma unroll
    for (int32_t i = 0; i < 7; ++i)
        if (i < ctx) sb[i] = nv[i];
    if (p.nacc)
        for (int32_t t = 1; t < T; ++t) sb[ctx - 1 + t] = p.tok[bos + t];
}

template <class CH>
__global__ __launch_bounds__(64) void engram_state_kernel(EngramIds p) {
    if (CH::on) r4d_chain_wait();
    engram_state_body(p);
    if (CH::on) r4d_chain_done();
}

__device__ __forceinline__ const uint8_t* eg_wtab_at(const void* const* tab, size_t stride0,
                                                     uint32_t e) {
    if (stride0 == 0) return (const uint8_t*)tab[e];
    return (const uint8_t*)tab + (size_t)e * stride0;
}

struct EngramIdsMulti {
    const int32_t* tok;
    const int32_t* state;
    const int32_t* cu;
    const int32_t* pos;
    const void* const* maps;
    const void* const* mults;
    const void* const* vszs;
    const void* const* offs;
    size_t map_s0, mult_s0, vsz_s0, off_s0;
    const int32_t* nacc;   // may be null
    const int32_t* sidx;   // may be null
    int32_t* ahead;        // may be null: [n_layers * A, heads]
    int32_t M, A, heads, ngram, pad, msize, image, video, n_seq, W, n_layers;
    uint64_t sp, ip, ap;
};
static_assert(sizeof(EngramIdsMulti) + 2 * sizeof(void*) <= 768, "EngramIdsMulti chain karg limit");

template <bool I64>
__device__ __forceinline__ void engram_ids_multi_body(EngramIdsMulti p, void* __restrict__ ids_,
                                                      int32_t* __restrict__ mask) {
    const int32_t layer = (int32_t)blockIdx.y;
    if (layer >= p.n_layers) return;
    const uint64_t g = (uint64_t)blockIdx.x * 256u + threadIdx.x;
    if (g >= (uint64_t)(p.M + p.A) * (uint64_t)p.heads) return;
    const int32_t m = (int32_t)(g / (uint32_t)p.heads), head = (int32_t)(g % (uint32_t)p.heads);
    const bool ah = m >= p.M;
    const int32_t s = ah ? p.n_seq - 1 : eg_seq_of(p.cu, p.n_seq, m);
    if (s < 0) return;
    const int32_t slot = p.sidx ? p.sidx[s] : s;
    if (slot < 0) return;
    const int32_t ctx = p.ngram - 1, per = p.heads / ctx;
    const int32_t o = p.nacc ? p.nacc[s] - 1 : 0;
    if (o < 0 || o + ctx > p.W) return;
    const int32_t* __restrict__ map  = (const int32_t*)eg_wtab_at(p.maps,  p.map_s0,  (uint32_t)layer);
    const int64_t* __restrict__ mult = (const int64_t*)eg_wtab_at(p.mults, p.mult_s0, (uint32_t)layer);
    const int64_t* __restrict__ vsz  = (const int64_t*)eg_wtab_at(p.vszs,  p.vsz_s0,  (uint32_t)layer);
    const int64_t* __restrict__ off  = (const int64_t*)eg_wtab_at(p.offs,  p.off_s0,  (uint32_t)layer);
    const int32_t bos = p.cu[s], t = m - bos;
    const int32_t* __restrict__ st = p.state + (uint64_t)slot * p.sp + o;
    const int32_t order = head / per + 1;
    const int32_t pm = ah ? p.pos[p.M - 1] + 1 + (m - p.M) : p.pos[m];
    const int64_t map_pad = map[p.pad];
    int64_t mix = 0;
    for (int32_t k = 0; k <= order; ++k) {
        int64_t c = map_pad;
        if (pm >= k) {
            const int32_t q = ctx + t - k;
            const int32_t tk = q < ctx ? st[q] : p.tok[bos + q - ctx];
            if (tk >= 0 && tk < p.msize) c = map[tk];
        }
        const int64_t x = (int64_t)((uint64_t)c * (uint64_t)mult[k]);
        mix = k == 0 ? x : (mix ^ x);
    }
    const int64_t vs = vsz[head];
    const int64_t id = (vs > 0 ? eg_floor_mod(mix, vs) : 0) + off[head];
    if (ah) {
        p.ahead[((uint64_t)layer * (uint64_t)p.A + (uint64_t)(m - p.M)) * p.ap + head] = (int32_t)id;
        return;
    }
    const uint64_t row = (uint64_t)layer * (uint64_t)p.M + (uint64_t)m;
    if (I64) ((int64_t*)ids_)[row * p.ip + head] = id;
    else     ((int32_t*)ids_)[row * p.ip + head] = (int32_t)id;
    if (layer == 0 && head == 0) {
        const int32_t t0 = p.tok[m];
        mask[m] = t0 != p.pad && t0 != p.image && t0 != p.video ? 1 : 0;
    }
}

template <bool I64, class CH>
__global__ __launch_bounds__(256) void engram_ids_multi_kernel(EngramIdsMulti p,
                                                               void* __restrict__ ids_,
                                                               int32_t* __restrict__ mask) {
    if (CH::on) r4d_chain_wait();
    engram_ids_multi_body<I64>(p, ids_, mask);
    if (CH::on) r4d_chain_done();
}

// A gain or gate weight as f32: bf16 (the checkpoint's) or f32 (the plugin's declared form).
__device__ __forceinline__ float eg_w(const uint16_t* p, uint32_t i) { return bf16_to_f32(p[i]); }
__device__ __forceinline__ float eg_w(const float* p, uint32_t i) { return p[i]; }

// Eight bf16 as one 16-byte register.
union EgV8 { r4d_u32x4 v; uint16_t h[8]; };

// Eight weights at i as 16-byte accesses: two of f32, one of bf16. The same values, bit for bit,
// as eg_w at i .. i+7.
template <typename WT>
__device__ __forceinline__ void eg_w8(const WT* __restrict__ p, uint32_t i, float (&w)[8]) {
    if constexpr (sizeof(WT) == 4) {
        const r4d_u32x4 a = *(const r4d_u32x4*)(p + i), b = *(const r4d_u32x4*)(p + i + 4);
        w[0] = __uint_as_float(a[0]);
        w[1] = __uint_as_float(a[1]);
        w[2] = __uint_as_float(a[2]);
        w[3] = __uint_as_float(a[3]);
        w[4] = __uint_as_float(b[0]);
        w[5] = __uint_as_float(b[1]);
        w[6] = __uint_as_float(b[2]);
        w[7] = __uint_as_float(b[3]);
    } else {
        EgV8 x;
        x.v = *(const r4d_u32x4*)(p + i);
#pragma unroll
        for (int e = 0; e < 8; ++e) w[e] = bf16_to_f32(x.h[e]);
    }
}

// One wave a (row, head), eight to a workgroup.
// Cache the row's elements in registers on pass 1 (up to 512 elements/head) so host-PCIe Engram
// buffers are read only once instead of twice.
template <typename WT>
__device__ __forceinline__ void engram_norm_body(
    const uint16_t* __restrict__ e, const WT* __restrict__ gain, uint16_t* __restrict__ y,
    uint32_t M, uint32_t heads, uint32_t n, float eps, uint64_t ep, uint64_t yp) {
    const uint64_t job = (uint64_t)blockIdx.x * 8u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31;
    if (job >= (uint64_t)M * heads) return;
    const uint64_t m = job / heads, hd = job % heads;
    const uint16_t* __restrict__ er = e + m * ep + hd * n;
    constexpr uint32_t kNormReg = 16;
    float ev[kNormReg];
    float sq = 0.0f;
    uint32_t k = 0;
    for (uint32_t i = lane; i < n; i += 32, ++k) {
        const float v = bf16_to_f32(er[i]);
        if (k < kNormReg) ev[k] = v;
        sq += v * v;
    }
    sq = r4d_xor_sum<32>(sq);
    const float inv = 1.0f / sqrtf(sq / (float)n + eps);
    uint16_t* __restrict__ yr = y + m * yp + hd * n;
    const WT* __restrict__ gr = gain + hd * n;
    k = 0;
    for (uint32_t i = lane; i < n; i += 32, ++k) {
        const float v = (k < kNormReg) ? ev[k] : bf16_to_f32(er[i]);
        yr[i] = f32_to_bf16(eg_w(gr, i) * v * inv);
    }
}

template <typename WT, class CH>
__global__ __launch_bounds__(256) void engram_norm_kernel(
    const uint16_t* __restrict__ e, const WT* __restrict__ gain, uint16_t* __restrict__ y,
    uint32_t M, uint32_t heads, uint32_t n, float eps, uint64_t ep, uint64_t yp) {
    if (CH::on) r4d_chain_wait();
    engram_norm_body<WT>(e, gain, y, M, heads, n, eps, ep, yp);
    if (CH::on) r4d_chain_done();
}

// A workgroup-wide sum of K values: lanes through r4d_xor_sum, waves through LDS in wave order.
// Every thread returns the totals. `Reuse` keeps the trailing barrier that lets the same array be
// summed into again; the gate's two reductions use two arrays, so its two barriers are the
// write-to-read ones alone.
template <int K, bool Reuse>
__device__ __forceinline__ void eg_block_sum(float (&v)[K], float (*part)[K]) {
    const uint32_t lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const float s = r4d_xor_sum<32>(v[k]);
        if (lane == 0) part[wave][k] = s;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < K; ++k) {
        float s = 0.0f;
        for (int w = 0; w < kEgWaves; ++w) s += part[w][k];
        v[k] = s;
    }
    if constexpr (Reuse) __syncthreads();
}

template <int HC, typename WT>
__device__ __forceinline__ void engram_gate_body(
    const uint16_t* __restrict__ key, const uint16_t* __restrict__ val,
    const int32_t* __restrict__ mask, const WT* __restrict__ wk,
    const WT* __restrict__ wq, const WT* __restrict__ wv,
    const WT* __restrict__ wb, uint16_t* __restrict__ h, uint32_t n, float eps,
    float inv_sqrt_n, uint64_t kp, uint64_t vp, uint64_t hp, uint32_t vec) {
    constexpr int K1 = 1 + 2 * HC;
    __shared__ float part1[kEgWaves][K1];
    __shared__ float part2[kEgWaves][HC];
    const uint64_t row = blockIdx.x;
    if (!mask[row]) return;
    const uint32_t t = threadIdx.x;
    const uint16_t* __restrict__ kr = key + row * kp;
    const uint16_t* __restrict__ vr = val + row * vp;
    uint16_t* __restrict__ hr = h + row * hp;

    // The squares: val, then key and h of each stream.
    float s1[K1];
#pragma unroll
    for (int k = 0; k < K1; ++k) s1[k] = 0.0f;
    for (uint32_t i = t; i < n; i += kEgThreads) {
        const float v = bf16_to_f32(vr[i]);
        s1[0] += v * v;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const float kv = bf16_to_f32(kr[(uint32_t)c * n + i]);
            const float hv = bf16_to_f32(hr[(uint32_t)c * n + i]);
            s1[1 + 2 * c] += kv * kv;
            s1[2 + 2 * c] += hv * hv;
        }
    }
    eg_block_sum<K1, false>(s1, part1);
    const float inv_val = 1.0f / sqrtf(s1[0] / (float)n + eps);
    float ik[HC], iq[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        ik[c] = 1.0f / sqrtf(s1[1 + 2 * c] / (float)n + eps);
        iq[c] = 1.0f / sqrtf(s1[2 + 2 * c] / (float)n + eps);
    }

    // The dots of the normed key and query.
    float dot[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) dot[c] = 0.0f;
    for (uint32_t i = t; i < n; i += kEgThreads) {
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const uint32_t j = (uint32_t)c * n + i;
            const float kn = eg_w(wk, j) * bf16_to_f32(kr[j]) * ik[c];
            const float qn = eg_w(wq, j) * bf16_to_f32(hr[j]) * iq[c];
            dot[c] += kn * qn;
        }
    }
    eg_block_sum<HC, false>(dot, part2);
    float gate[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float d = dot[c] * inv_sqrt_n;
        const float sgn = d > 0.0f ? 1.0f : (d < 0.0f ? -1.0f : 0.0f);
        gate[c] = eg_sigmoid(sgn * sqrtf(fmaxf(fabsf(d), 1e-6f)));
    }

    // The update, rounded once to bf16 and added to the stream, which rounds again. An element's
    // arithmetic does not depend on the thread that runs it, so eight elements a thread through
    // 16-byte accesses give the same bits as the scalar loop (`vec`, host-checked); the tail below
    // the last whole eight stays scalar.
    const uint32_t n8 = vec ? (n & ~7u) : 0u;
    for (uint32_t i = 8u * t; i < n8; i += 8u * kEgThreads) {
        EgV8 vv;
        vv.v = *(const r4d_u32x4*)(vr + i);
        float mw[8], mn[8];
        eg_w8(wv, i, mw);
#pragma unroll
        for (int e = 0; e < 8; ++e)
            mn[e] = __fmul_rn(__fmul_rn(mw[e], bf16_to_f32(vv.h[e])), inv_val);
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const uint32_t j = (uint32_t)c * n + i;
            EgV8 hv;
            hv.v = *(const r4d_u32x4*)(hr + j);
            float bw[8];
            eg_w8(wb, j, bw);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float upd = bf16_to_f32(f32_to_bf16(
                    __fadd_rn(__fmul_rn(gate[c], mn[e]), __fmul_rn(bw[e], mn[e]))));
                hv.h[e] = f32_to_bf16(__fadd_rn(bf16_to_f32(hv.h[e]), upd));
            }
            *(r4d_u32x4*)(hr + j) = hv.v;
        }
    }
    for (uint32_t i = n8 + t; i < n; i += kEgThreads) {
        const float mn = eg_w(wv, i) * bf16_to_f32(vr[i]) * inv_val;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const uint32_t j = (uint32_t)c * n + i;
            const float upd = bf16_to_f32(f32_to_bf16(
                __fadd_rn(__fmul_rn(gate[c], mn), __fmul_rn(eg_w(wb, j), mn))));
            hr[j] = f32_to_bf16(__fadd_rn(bf16_to_f32(hr[j]), upd));
        }
    }
}

template <int HC, typename WT, class CH>
__global__ __launch_bounds__(kEgThreads) void engram_gate_kernel(
    const uint16_t* __restrict__ key, const uint16_t* __restrict__ val,
    const int32_t* __restrict__ mask, const WT* __restrict__ wk,
    const WT* __restrict__ wq, const WT* __restrict__ wv,
    const WT* __restrict__ wb, uint16_t* __restrict__ h, uint32_t n, float eps,
    float inv_sqrt_n, uint64_t kp, uint64_t vp, uint64_t hp, uint32_t vec) {
    if (CH::on) r4d_chain_wait();
    engram_gate_body<HC, WT>(key, val, mask, wk, wq, wv, wb, h, n, eps, inv_sqrt_n, kp, vp, hp,
                             vec);
    if (CH::on) r4d_chain_done();
}

// engram_gate -> ihc_pre -> rmsnorm [-> had_quant_act_i8g] in one 512-thread workgroup/row.
// All barriers are executed unconditionally by all 512 threads; waves 0..7 (t < 256) run the
// engram_gate reductions in exact wave/lane order so the result is bit-identical to the unfused
// sequence.
template <typename WT>
struct EngramGateRow {
    const uint16_t* key;
    const uint16_t* val;
    const int32_t* mask;
    const WT* wk;
    const WT* wq;
    const WT* wv;
    const WT* wb;
    uint64_t kp, vp, hp, pp, xnp, xp;
    float eps, inv_sqrt_n;
    uint32_t vec_w, pad_ = 0;
};
static_assert(sizeof(EngramGateRow<float>) == 7 * 8 + 6 * 8 + 4 * 4, "EngramGateRow padding");
static_assert(sizeof(EngramGateRow<uint16_t>) == 7 * 8 + 6 * 8 + 4 * 4, "EngramGateRow padding");

template <int HC, bool POST, typename WT>
__device__ __forceinline__ void engram_gate_ihc_attn_body(EngramGateRow<WT> eg,
                                                          r4d_ihc::JuncRow jr) {
    constexpr int K1 = 1 + 2 * HC;
    constexpr int R = POST ? 2 * HC : HC;
    R4D_DYN_LDS(uint4, jbuf);
    __shared__ float part1[kEgWaves][K1];
    __shared__ float part2[kEgWaves][HC];
    __shared__ r4d_ihc::JuncLds<HC, POST> L;
    uint16_t* const ybuf = (uint16_t*)jbuf;

    const uint64_t row = blockIdx.x;
    const uint32_t t = threadIdx.x, n = jr.n;
    const bool active = eg.mask[row] != 0;

    if constexpr (POST) jr.post_row += row * eg.pp;
    jr.hr += row * eg.hp;
    jr.xnr += row * eg.xnp;
    if (jr.xr) jr.xr += row * eg.xp;
    if (jr.cq) { jr.cq += row * jr.cqp; jr.cs += row * jr.csp; }

    const uint16_t* __restrict__ kr = eg.key + row * eg.kp;
    const uint16_t* __restrict__ vr = eg.val + row * eg.vp;
    uint16_t* __restrict__ hr = jr.hr;

    if (active && t < kEgThreads) {
        float s1[K1];
#pragma unroll
        for (int k = 0; k < K1; ++k) s1[k] = 0.0f;
        for (uint32_t i = t; i < n; i += kEgThreads) {
            const float v = bf16_to_f32(vr[i]);
            s1[0] += v * v;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const float kv = bf16_to_f32(kr[(uint32_t)c * n + i]);
                const float hv = bf16_to_f32(hr[(uint32_t)c * n + i]);
                s1[1 + 2 * c] += kv * kv;
                s1[2 + 2 * c] += hv * hv;
            }
        }
        const uint32_t lane = t & 31u, wave = t >> 5;
#pragma unroll
        for (int k = 0; k < K1; ++k) {
            const float s = r4d_xor_sum<32>(s1[k]);
            if (lane == 0) part1[wave][k] = s;
        }
    }
    __syncthreads();

    if (active && t < kEgThreads) {
        float ik[HC], iq[HC];
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float sk = 0.0f, sh = 0.0f;
            for (int w = 0; w < kEgWaves; ++w) {
                sk += part1[w][1 + 2 * c];
                sh += part1[w][2 + 2 * c];
            }
            ik[c] = 1.0f / sqrtf(sk / (float)n + eg.eps);
            iq[c] = 1.0f / sqrtf(sh / (float)n + eg.eps);
        }
        float dot[HC];
#pragma unroll
        for (int c = 0; c < HC; ++c) dot[c] = 0.0f;
        for (uint32_t i = t; i < n; i += kEgThreads) {
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const uint32_t j = (uint32_t)c * n + i;
                const float kn = eg_w(eg.wk, j) * bf16_to_f32(kr[j]) * ik[c];
                const float qn = eg_w(eg.wq, j) * bf16_to_f32(hr[j]) * iq[c];
                dot[c] += kn * qn;
            }
        }
        const uint32_t lane = t & 31u, wave = t >> 5;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const float s = r4d_xor_sum<32>(dot[c]);
            if (lane == 0) part2[wave][c] = s;
        }
    }
    __syncthreads();

    float inv_val = 0.0f;
    float gate[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gate[c] = 0.0f;
    if (active) {
        float s0 = 0.0f;
        for (int w = 0; w < kEgWaves; ++w) s0 += part1[w][0];
        inv_val = 1.0f / sqrtf(s0 / (float)n + eg.eps);
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float ds = 0.0f;
            for (int w = 0; w < kEgWaves; ++w) ds += part2[w][c];
            const float d = ds * eg.inv_sqrt_n;
            const float sgn = d > 0.0f ? 1.0f : (d < 0.0f ? -1.0f : 0.0f);
            gate[c] = eg_sigmoid(sgn * sqrtf(fmaxf(fabsf(d), 1e-6f)));
        }
    }

    float acc[R + 1];
#pragma unroll
    for (int k = 0; k <= R; ++k) acc[k] = 0.0f;
    const uint32_t pieces = (uint32_t)HC * n / 8u;
    for (uint32_t p = t; p < pieces; p += r4d_ihc::kThreads) {
        const uint32_t c0 = 8u * p;
        const uint32_t c = c0 / n, i0 = c0 - c * n;
        EgV8 hv;
        hv.v = *(const r4d_u32x4*)(hr + c0);
        if (active) {
            EgV8 vv;
            vv.v = *(const r4d_u32x4*)(vr + i0);
            float mw[8], bw[8];
            if (eg.vec_w) {
                eg_w8(eg.wv, i0, mw);
                eg_w8(eg.wb, c0, bw);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    mw[e] = eg_w(eg.wv, i0 + (uint32_t)e);
                    bw[e] = eg_w(eg.wb, c0 + (uint32_t)e);
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float mn = __fmul_rn(__fmul_rn(mw[e], bf16_to_f32(vv.h[e])), inv_val);
                const float upd = bf16_to_f32(f32_to_bf16(
                    __fadd_rn(__fmul_rn(gate[c], mn), __fmul_rn(bw[e], mn))));
                hv.h[e] = f32_to_bf16(__fadd_rn(bf16_to_f32(hv.h[e]), upd));
            }
            *(r4d_u32x4*)(hr + c0) = hv.v;
        }
        float f[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) f[e] = bf16_to_f32(hv.h[e]);
        r4d_ihc::acc_piece<R, true>(acc, f, 8u, jr.fn, jr.fp, c0);
    }

    r4d_ihc::finish<HC, POST>(acc, L.part, L.gate, jr.scale, jr.base, jr.post_row,
                              (uint32_t)HC * n, jr.ieps, jr.heps, jr.pmag);
    r4d_ihc::junction_tail<HC, POST>(L, ybuf, jr);
}

template <int HC, bool POST, typename WT, class CH>
__global__ __launch_bounds__(r4d_ihc::kThreads) void engram_gate_ihc_attn_kernel(
    EngramGateRow<WT> eg, r4d_ihc::JuncRow jr, uint32_t M) {
    if (CH::on) r4d_chain_wait();
    if (blockIdx.x < M) engram_gate_ihc_attn_body<HC, POST, WT>(eg, jr);
    if (CH::on) r4d_chain_done();
}

bool eg_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }
bool eg_f32(const RadTensor* t) { return t && t->dtype == RAD_F32; }
bool eg_i32(const RadTensor* t) { return t && t->dtype == RAD_I32; }
bool eg_i64(const RadTensor* t) { return t && t->dtype == RAD_I64; }

}  // namespace

extern "C" int r4d_rad_engram_ids(const RadArgs* a, RadStream s) {
    enum { TOK = 0, STATE, CU, POS, MAP, MULT, VSZ, OFF, NACC, SIDX, IDS, MASK, AHEAD };
    const RadTensor *tok = r4d_opt(a, TOK), *st = r4d_opt(a, STATE), *cu = r4d_opt(a, CU),
                    *pos = r4d_opt(a, POS), *map = r4d_opt(a, MAP), *mult = r4d_opt(a, MULT),
                    *vsz = r4d_opt(a, VSZ), *off = r4d_opt(a, OFF), *nacc = r4d_opt(a, NACC),
                    *sidx = r4d_opt(a, SIDX), *ids = r4d_opt(a, IDS), *mask = r4d_opt(a, MASK),
                    *ahead = a->n_t > AHEAD ? r4d_opt(a, AHEAD) : nullptr;
    if (!tok || !st || !cu || !pos || !map || !mult || !vsz || !off || !ids || !mask)
        return R4D_NO(RAD_E_INVAL);
    if (!eg_i32(tok) || !eg_i32(st) || !eg_i32(cu) || !eg_i32(pos) || !eg_i32(map) ||
        !eg_i32(mask) || (nacc && !eg_i32(nacc)) || (sidx && !eg_i32(sidx)) || !eg_i64(mult) ||
        !eg_i64(vsz) || !eg_i64(off) || (ids->dtype != RAD_I32 && ids->dtype != RAD_I64))
        return R4D_NO(RAD_E_DTYPE);
    const long long heads = r4d_geti_or(a, "heads", 0), ngram = r4d_geti_or(a, "ngram", 0),
                    pad = r4d_geti_or(a, "pad", -1), msize = r4d_geti_or(a, "map_size", 0),
                    image = r4d_geti_or(a, "image", -1), video = r4d_geti_or(a, "video", -1);
    if (heads < 1 || ngram < 2 || ngram > 8 || heads % (ngram - 1) || msize < 1 ||
        msize > INT32_MAX)
        return R4D_NO(RAD_E_SHAPE);
    if (pad < 0 || pad >= msize) return R4D_NO(RAD_E_INVAL);
    const long long ctx = ngram - 1;
    /* `tok` holds the step's rows, then the A tokens whose ids go to `ahead` (i32 [A, heads]). */
    if (ahead && (!eg_i32(ahead) || ahead->rank != 2 || ahead->shape[0] < 1 ||
                  ahead->shape[1] != heads || ahead->stride[1] != 1 ||
                  ahead->stride[0] < heads))
        return R4D_NO(RAD_E_SHAPE);
    const long long A = ahead ? ahead->shape[0] : 0;
    if (tok->rank < 1 || tok->rank > RAD_MAX_RANK || !r4d_contig(tok) || !r4d_contig(cu) ||
        cu->rank != 1 || cu->shape[0] < 2 || cu->shape[0] - 1 > INT32_MAX)
        return R4D_NO(RAD_E_SHAPE);
    const long long M = r4d_numel(tok) - A;
    if (M < 1 || M > INT32_MAX / 64 || r4d_numel(pos) < M || r4d_numel(map) < msize ||
        r4d_numel(mult) < ngram || r4d_numel(vsz) < heads || r4d_numel(off) < heads ||
        r4d_numel(mask) < M || st->rank < 2 || st->rank > 3 || st->shape[0] < 1 ||
        (st->rank == 3 && (st->shape[1] != 1 || st->stride[1] < 0)) ||
        st->shape[st->rank - 1] < ctx || st->stride[st->rank - 1] != 1 ||
        st->stride[0] < st->shape[st->rank - 1] || !r4d_i32_ok(st->shape[st->rank - 1]) ||
        ids->rank != 2 || ids->shape[0] < M || ids->shape[1] != heads || ids->stride[1] != 1 ||
        ids->stride[0] < heads)
        return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(pos) || !r4d_contig(map) || !r4d_contig(mult) || !r4d_contig(vsz) ||
        !r4d_contig(off) || !r4d_contig(mask) || (nacc && !r4d_contig(nacc)) ||
        (sidx && !r4d_contig(sidx)))
        return R4D_NO(RAD_E_STRIDE);
    EngramIds p{};
    p.tok = (const int32_t*)tok->data;
    p.state = (const int32_t*)st->data;
    p.cu = (const int32_t*)cu->data;
    p.pos = (const int32_t*)pos->data;
    p.map = (const int32_t*)map->data;
    p.mult = (const int64_t*)mult->data;
    p.vsz = (const int64_t*)vsz->data;
    p.off = (const int64_t*)off->data;
    p.nacc = nacc ? (const int32_t*)nacc->data : nullptr;
    p.sidx = sidx ? (const int32_t*)sidx->data : nullptr;
    p.ahead = A > 0 ? (int32_t*)ahead->data : nullptr;
    p.A = A > 0 ? (int32_t)A : 0;
    p.ap = A > 0 ? (uint64_t)ahead->stride[0] : 0;
    p.M = (int32_t)M;
    p.heads = (int32_t)heads;
    p.ngram = (int32_t)ngram;
    p.pad = (int32_t)pad;
    p.msize = (int32_t)msize;
    p.image = (int32_t)image;
    p.video = (int32_t)video;
    p.n_seq = (int32_t)(cu->shape[0] - 1);
    /* [slots, W], or [slots, 1, W] as the engine hands a CONV group's state. */
    p.W = (int32_t)st->shape[st->rank - 1];
    p.sp = (uint64_t)st->stride[0];
    p.ip = (uint64_t)ids->stride[0];
    if (A > 0 && M + A > INT32_MAX / 64) return R4D_NO(RAD_E_SHAPE);
    const uint32_t blocks = (uint32_t)(((M + A) * heads + 255) / 256);
    const bool ch = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;   /* decode heights */
#define R4D_EGI_K(I_, C_) R4D_EMIT(s, (engram_ids_kernel<I_, C_>), dim3(blocks), dim3(256), 0, p, \
                                   ids->data, (int32_t*)mask->data)
    int rc = ch ? (ids->dtype == RAD_I64 ? R4D_EGI_K(true, r4dchain) : R4D_EGI_K(false, r4dchain))
                : (ids->dtype == RAD_I64 ? R4D_EGI_K(true, R4dUnchained)
                                         : R4D_EGI_K(false, R4dUnchained));
#undef R4D_EGI_K
    if (rc != RAD_OK) return rc;
    /* `advance` 0: the window was read, not moved on -- an Engram layer that shares another's
     * history and is not the last of the step's. */
    if (r4d_geti_or(a, "advance", 1) == 0) return RAD_OK;
    const dim3 sg((uint32_t)((p.n_seq + 63) / 64));
    return ch ? R4D_EMIT(s, (engram_state_kernel<r4dchain>), sg, dim3(64), 0, p)
              : R4D_EMIT(s, (engram_state_kernel<R4dUnchained>), sg, dim3(64), 0, p);
}

extern "C" int r4d_rad_engram_ids_multi(const RadArgs* a, RadStream s) {
    enum { TOK = 0, STATE, CU, POS, MAP, MULT, VSZ, OFF, NACC, SIDX, IDS, MASK, AHEAD };
    const RadTensor *tok = r4d_opt(a, TOK), *st = r4d_opt(a, STATE), *cu = r4d_opt(a, CU),
                    *pos = r4d_opt(a, POS), *map = r4d_opt(a, MAP), *mult = r4d_opt(a, MULT),
                    *vsz = r4d_opt(a, VSZ), *off = r4d_opt(a, OFF), *nacc = r4d_opt(a, NACC),
                    *sidx = r4d_opt(a, SIDX), *ids = r4d_opt(a, IDS), *mask = r4d_opt(a, MASK),
                    *ahead = a->n_t > AHEAD ? r4d_opt(a, AHEAD) : nullptr;
    if (!tok || !st || !cu || !pos || !map || !mult || !vsz || !off || !ids || !mask)
        return R4D_NO(RAD_E_INVAL);
    if (!eg_i32(tok) || !eg_i32(st) || !eg_i32(cu) || !eg_i32(pos) || !eg_i32(map) ||
        !eg_i32(mask) || (nacc && !eg_i32(nacc)) || (sidx && !eg_i32(sidx)) || !eg_i64(mult) ||
        !eg_i64(vsz) || !eg_i64(off) || (ids->dtype != RAD_I32 && ids->dtype != RAD_I64) ||
        (ahead && !eg_i32(ahead)))
        return R4D_NO(RAD_E_DTYPE);
    const long long heads = r4d_geti_or(a, "heads", 0), ngram = r4d_geti_or(a, "ngram", 0),
                    pad = r4d_geti_or(a, "pad", -1), msize = r4d_geti_or(a, "map_size", 0),
                    n_layers = r4d_geti_or(a, "n_layers", 0),
                    image = r4d_geti_or(a, "image", -1), video = r4d_geti_or(a, "video", -1);
    if (heads < 1 || ngram < 2 || ngram > 8 || heads % (ngram - 1) || msize < 1 ||
        msize > INT32_MAX || n_layers < 1 || n_layers > 65535)
        return R4D_NO(RAD_E_SHAPE);
    if (pad < 0 || pad >= msize) return R4D_NO(RAD_E_INVAL);
    const long long ctx = ngram - 1;
    if (ahead && (ahead->rank != 2 || ahead->shape[0] < n_layers ||
                  (ahead->shape[0] % n_layers) != 0 || ahead->shape[1] != heads ||
                  ahead->stride[1] != 1))
        return R4D_NO(RAD_E_SHAPE);
    const long long A = ahead ? ahead->shape[0] / n_layers : 0;
    const long long M = r4d_numel(tok) - A;
    if (tok->rank < 1 || M < 1 || M > INT32_MAX / 64 || n_layers > INT32_MAX / M ||
        (A > 0 && (M + A > INT32_MAX / 64 || n_layers > INT32_MAX / A)) ||
        !r4d_contig(tok) || !r4d_contig(cu) || cu->rank != 1 || cu->shape[0] < 2 ||
        r4d_numel(pos) < M || r4d_numel(mask) < M ||
        map->rank != 2 || map->shape[0] < n_layers || map->shape[1] < msize || map->stride[1] != 1 ||
        mult->rank != 2 || mult->shape[0] < n_layers || mult->shape[1] < ngram || mult->stride[1] != 1 ||
        vsz->rank != 2 || vsz->shape[0] < n_layers || vsz->shape[1] < heads || vsz->stride[1] != 1 ||
        off->rank != 2 || off->shape[0] < n_layers || off->shape[1] < heads || off->stride[1] != 1 ||
        st->rank < 2 || st->rank > 3 || (st->rank == 3 && st->shape[1] != 1) ||
        st->shape[st->rank - 1] < ctx || st->stride[st->rank - 1] != 1 ||
        ids->rank != 2 || ids->shape[0] < n_layers * M || ids->shape[1] != heads || ids->stride[1] != 1)
        return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(pos) || !r4d_contig(mask) || (nacc && !r4d_contig(nacc)) ||
        (sidx && !r4d_contig(sidx)) ||
        (map->stride[0] != 0 && map->stride[0] < map->shape[1]) ||
        (mult->stride[0] != 0 && mult->stride[0] < mult->shape[1]) ||
        (vsz->stride[0] != 0 && vsz->stride[0] < vsz->shape[1]) ||
        (off->stride[0] != 0 && off->stride[0] < off->shape[1]))
        return R4D_NO(RAD_E_STRIDE);
    EngramIdsMulti p{};
    p.tok = (const int32_t*)tok->data;
    p.state = (const int32_t*)st->data;
    p.cu = (const int32_t*)cu->data;
    p.pos = (const int32_t*)pos->data;
    p.maps = (const void* const*)map->data;
    p.mults = (const void* const*)mult->data;
    p.vszs = (const void* const*)vsz->data;
    p.offs = (const void* const*)off->data;
    p.map_s0 = map->stride[0] == 0 ? 0 : (size_t)map->stride[0] * sizeof(int32_t);
    p.mult_s0 = mult->stride[0] == 0 ? 0 : (size_t)mult->stride[0] * sizeof(int64_t);
    p.vsz_s0 = vsz->stride[0] == 0 ? 0 : (size_t)vsz->stride[0] * sizeof(int64_t);
    p.off_s0 = off->stride[0] == 0 ? 0 : (size_t)off->stride[0] * sizeof(int64_t);
    p.nacc = nacc ? (const int32_t*)nacc->data : nullptr;
    p.sidx = sidx ? (const int32_t*)sidx->data : nullptr;
    p.ahead = A > 0 ? (int32_t*)ahead->data : nullptr;
    p.M = (int32_t)M;
    p.A = A > 0 ? (int32_t)A : 0;
    p.heads = (int32_t)heads;
    p.ngram = (int32_t)ngram;
    p.pad = (int32_t)pad;
    p.msize = (int32_t)msize;
    p.image = (int32_t)image;
    p.video = (int32_t)video;
    p.n_seq = (int32_t)(cu->shape[0] - 1);
    p.W = (int32_t)st->shape[st->rank - 1];
    p.n_layers = (int32_t)n_layers;
    p.sp = (uint64_t)st->stride[0];
    p.ip = (uint64_t)ids->stride[0];
    p.ap = A > 0 ? (uint64_t)ahead->stride[0] : 0;
    const uint32_t blocks = (uint32_t)(((M + A) * heads + 255) / 256);
    const dim3 grid(blocks, (uint32_t)n_layers);
    const bool ch = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;
#define R4D_EGIM_K(I_, C_)                                                                       \
    R4D_EMIT(s, (engram_ids_multi_kernel<I_, C_>), grid, dim3(256), 0, p, ids->data,             \
             (int32_t*)mask->data)
    int rc = ch ? (ids->dtype == RAD_I64 ? R4D_EGIM_K(true, r4dchain) : R4D_EGIM_K(false, r4dchain))
                : (ids->dtype == RAD_I64 ? R4D_EGIM_K(true, R4dUnchained)
                                         : R4D_EGIM_K(false, R4dUnchained));
#undef R4D_EGIM_K
    if (rc != RAD_OK) return rc;
    if (r4d_geti_or(a, "advance", 1) == 0) return RAD_OK;
    EngramIds sp{};
    sp.tok = p.tok;
    sp.state = p.state;
    sp.cu = p.cu;
    sp.nacc = p.nacc;
    sp.sidx = p.sidx;
    sp.ngram = p.ngram;
    sp.n_seq = p.n_seq;
    sp.W = p.W;
    sp.sp = p.sp;
    const dim3 sg((uint32_t)((p.n_seq + 63) / 64));
    return ch ? R4D_EMIT(s, (engram_state_kernel<r4dchain>), sg, dim3(64), 0, sp)
              : R4D_EMIT(s, (engram_state_kernel<R4dUnchained>), sg, dim3(64), 0, sp);
}

extern "C" int r4d_rad_engram_norm(const RadArgs* a, RadStream s) {
    const RadTensor *e = r4d_opt(a, 0), *gain = r4d_opt(a, 1), *y = r4d_opt(a, 2);
    if (!e || !gain || !y) return R4D_NO(RAD_E_INVAL);
    if (!eg_bf16(e) || (!eg_bf16(gain) && !eg_f32(gain)) || !eg_bf16(y)) return R4D_NO(RAD_E_DTYPE);
    const long long H = r4d_geti_or(a, "heads", 0), n = r4d_geti_or(a, "n", 0);
    const float eps = (float)r4d_getf(a, "eps", -1.0);
    long long hn = 0;
    if (H < 1 || n < 1 || !std::isfinite(eps) || eps < 0 || !r4d_mul_ok(H, n, &hn))
        return R4D_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long ep = r4d_rows_pitch(e, hn, &M), yp = r4d_rows_pitch(y, hn, &My);
    if (ep < 0 || yp < 0) return R4D_NO(RAD_E_STRIDE);
    long long mh = 0;
    if (M < 1 || My != M || !r4d_mul_ok(M, H, &mh) || 1 + (mh - 1) / 8 > INT32_MAX ||
        r4d_numel(gain) != hn || !r4d_u32_ok(M) || !r4d_u32_ok(H) || !r4d_u32_ok(n))
        return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(gain)) return R4D_NO(RAD_E_STRIDE);
    const bool ch = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;
#define R4D_EGN_K(W_, C_)                                                                        \
    R4D_EMIT(s, (engram_norm_kernel<W_, C_>), dim3((uint32_t)(1 + (mh - 1) / 8)), dim3(256), 0,  \
             (const uint16_t*)e->data, (const W_*)gain->data, (uint16_t*)y->data, (uint32_t)M,   \
             (uint32_t)H, (uint32_t)n, eps, (uint64_t)ep, (uint64_t)yp)
    if (eg_f32(gain)) return ch ? R4D_EGN_K(float, r4dchain) : R4D_EGN_K(float, R4dUnchained);
    return ch ? R4D_EGN_K(uint16_t, r4dchain) : R4D_EGN_K(uint16_t, R4dUnchained);
#undef R4D_EGN_K
}

extern "C" int r4d_rad_engram_gate(const RadArgs* a, RadStream s) {
    enum { KEY = 0, VAL, MASK, WK, WQ, WV, WB, H };
    const RadTensor *key = r4d_opt(a, KEY), *val = r4d_opt(a, VAL), *mask = r4d_opt(a, MASK),
                    *wk = r4d_opt(a, WK), *wq = r4d_opt(a, WQ), *wv = r4d_opt(a, WV),
                    *wb = r4d_opt(a, WB), *h = r4d_opt(a, H);
    if (!key || !val || !mask || !wk || !wq || !wv || !wb || !h) return R4D_NO(RAD_E_INVAL);
    /* The four weights bf16 (the checkpoint's) or all four f32 (the plugin's declared form). */
    const bool wf32 = eg_f32(wk);
    auto wok = [&](const RadTensor* t) { return wf32 ? eg_f32(t) : eg_bf16(t); };
    if (!eg_bf16(key) || !eg_bf16(val) || !eg_bf16(h) || !wok(wk) || !wok(wq) || !wok(wv) ||
        !wok(wb) || !eg_i32(mask))
        return R4D_NO(RAD_E_DTYPE);
    const long long n = r4d_geti_or(a, "n", 0), hc = r4d_geti_or(a, "hc", 0);
    const float eps = (float)r4d_getf(a, "eps", -1.0);
    long long W = 0;
    if (n < 1 || hc < 1 || hc > 8 || !std::isfinite(eps) || eps < 0 || !r4d_mul_ok(hc, n, &W))
        return R4D_NO(RAD_E_SHAPE);
    long long M = 0, Mk = 0, Mv = 0;
    const long long hp = r4d_rows_pitch(h, W, &M), kp = r4d_rows_pitch(key, W, &Mk),
                    vp = r4d_rows_pitch(val, n, &Mv);
    if (hp < 0 || kp < 0 || vp < 0) return R4D_NO(RAD_E_STRIDE);
    if (M < 1 || Mk != M || Mv != M || r4d_numel(mask) < M || r4d_numel(wk) != W ||
        r4d_numel(wq) != W || r4d_numel(wv) != n || r4d_numel(wb) != W || !r4d_u32_ok(M))
        return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(mask) || !r4d_contig(wk) || !r4d_contig(wq) || !r4d_contig(wv) ||
        !r4d_contig(wb))
        return R4D_NO(RAD_E_STRIDE);
    const float inv_sqrt_n = (float)std::pow((double)n, -0.5);
    /* The update's 16-byte accesses: whole rows of eight at every boundary. */
    const uint32_t vec = (uint32_t)((n % 8) == 0 && (hp % 8) == 0 && (vp % 8) == 0 &&
                                    r4d_aligned(h->data, 16) && r4d_aligned(val->data, 16) &&
                                    r4d_aligned(wv->data, 16) && r4d_aligned(wb->data, 16));
    const bool ch = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;
#define R4D_EGT_K(HC_, WT_, C_)                                                                  \
    R4D_EMIT(s, (engram_gate_kernel<HC_, WT_, C_>), dim3((uint32_t)M), dim3(kEgThreads), 0,      \
                    (const uint16_t*)key->data, (const uint16_t*)val->data,                      \
                    (const int32_t*)mask->data, (const WT_*)wk->data,                            \
                    (const WT_*)wq->data, (const WT_*)wv->data,                                  \
                    (const WT_*)wb->data, (uint16_t*)h->data, (uint32_t)n, eps, inv_sqrt_n,      \
                    (uint64_t)kp, (uint64_t)vp, (uint64_t)hp, vec)
#define R4D_EGT(HC_, WT_)                                                                        \
    return ch ? R4D_EGT_K(HC_, WT_, r4dchain) : R4D_EGT_K(HC_, WT_, R4dUnchained)
#define R4D_EG(HC_) do { if (wf32) R4D_EGT(HC_, float); R4D_EGT(HC_, uint16_t); } while (0)
    switch (hc) {
        case 1: R4D_EG(1);
        case 2: R4D_EG(2);
        case 3: R4D_EG(3);
        case 4: R4D_EG(4);
        case 5: R4D_EG(5);
        case 6: R4D_EG(6);
        case 7: R4D_EG(7);
        default: R4D_EG(8);
    }
#undef R4D_EG
#undef R4D_EGT
#undef R4D_EGT_K
}

extern "C" int r4d_rad_engram_gate_ihc_attn(const RadArgs* a, RadStream s) {
    enum {
        EG_KEY = 0, EG_VAL, EG_MASK, EG_WK, EG_WQ, EG_WV, EG_WB, EG_H,
        EG_FN, EG_SC, EG_BS, EG_WN, EG_XN, EG_POST, EG_X, EG_XQ, EG_XS
    };
    const RadTensor *key = r4d_opt(a, EG_KEY), *val = r4d_opt(a, EG_VAL),
                    *mask = r4d_opt(a, EG_MASK), *wk = r4d_opt(a, EG_WK),
                    *wq = r4d_opt(a, EG_WQ), *wv = r4d_opt(a, EG_WV),
                    *wb = r4d_opt(a, EG_WB), *h = r4d_opt(a, EG_H),
                    *fn = r4d_opt(a, EG_FN), *sc = r4d_opt(a, EG_SC),
                    *bs = r4d_opt(a, EG_BS), *wn = r4d_opt(a, EG_WN),
                    *xn = r4d_opt(a, EG_XN),
                    *post = a->n_t > EG_POST ? r4d_opt(a, EG_POST) : nullptr,
                    *x = a->n_t > EG_X ? r4d_opt(a, EG_X) : nullptr,
                    *xq = a->n_t > EG_XQ ? r4d_opt(a, EG_XQ) : nullptr,
                    *xs = a->n_t > EG_XS ? r4d_opt(a, EG_XS) : nullptr;
    if (!key || !val || !mask || !wk || !wq || !wv || !wb || !h ||
        !fn || !sc || !bs || !wn || !xn)
        return R4D_NO(RAD_E_INVAL);
    const bool wf32 = eg_f32(wk);
    auto wok = [&](const RadTensor* t) { return wf32 ? eg_f32(t) : eg_bf16(t); };
    if (!eg_bf16(key) || !eg_bf16(val) || !eg_bf16(h) || !eg_bf16(xn) ||
        (x && !eg_bf16(x)) || !eg_i32(mask) || !wok(wk) || !wok(wq) || !wok(wv) || !wok(wb) ||
        !eg_f32(fn) || !eg_f32(sc) || !eg_f32(bs) || !eg_f32(wn) || (post && !eg_f32(post)))
        return R4D_NO(RAD_E_DTYPE);
    const bool codes = xq != nullptr;
    if (codes) {
        if (!xs) return R4D_NO(RAD_E_INVAL);
        if (xq->dtype != RAD_I8 || !eg_f32(xs)) return R4D_NO(RAD_E_DTYPE);
    } else if (xs) {
        return R4D_NO(RAD_E_INVAL);
    }
    const long long n = r4d_geti_or(a, "n", 0), hc = r4d_geti_or(a, "hc", 0),
                    rows = r4d_geti_or(a, "rows", 0);
    if (n < 8 || n > 16384 || (n % 8) != 0 || hc < 2 || hc > 8) return R4D_NO(RAD_E_SHAPE);
    if (codes && (n % 128 != 0 || r4d_geti_or(a, "group", 128) != 128)) return R4D_NO(RAD_E_SHAPE);
    const bool has_post = post != nullptr;
    if (rows != (has_post ? 2 * hc : hc)) return R4D_NO(RAD_E_SHAPE);
    const float eg_eps = (float)r4d_getf(a, "engram_eps", -1.0);
    const float eps = (float)r4d_getf(a, "eps", -1.0);
    const float ieps = (float)r4d_getf(a, "ihc_eps", (double)eps);
    const float heps = (float)r4d_getf(a, "hc_eps", -1.0);
    if (!std::isfinite(eg_eps) || eg_eps < 0 || !std::isfinite(eps) || eps <= 0 ||
        !std::isfinite(ieps) || ieps <= 0 || !std::isfinite(heps) || heps < 0)
        return R4D_NO(RAD_E_SHAPE);
    float pmag = 0.0f;
    if (has_post) {
        if (r4d_getf(a, "post_mag", -1e30) == -1e30) return R4D_NO(RAD_E_INVAL);
        pmag = (float)r4d_getf(a, "post_mag", 0);
        if (!std::isfinite(pmag)) return R4D_NO(RAD_E_SHAPE);
    }
    const long long W = hc * n;
    long long M = 0, mk = 0, mv = 0, mxn = 0, mp = 0, mx = 0;
    const long long hp = r4d_rows_pitch(h, W, &M), kp = r4d_rows_pitch(key, W, &mk),
                    vp = r4d_rows_pitch(val, n, &mv), xnp = r4d_rows_pitch(xn, n, &mxn);
    if (hp < 0 || kp < 0 || vp < 0 || xnp < 0) return R4D_NO(RAD_E_STRIDE);
    if (M < 1 || M > 65535 || mk != M || mv != M || mxn != M || r4d_numel(mask) < M ||
        r4d_numel(wk) != W || r4d_numel(wq) != W || r4d_numel(wv) != n || r4d_numel(wb) != W)
        return R4D_NO(RAD_E_SHAPE);
    if (fn->rank != 2 || fn->shape[0] != rows || fn->shape[1] != W || fn->stride[1] != 1)
        return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(sc) != (has_post ? 2 : 1) || r4d_numel(bs) != rows || r4d_numel(wn) != n)
        return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(mask) || !r4d_contig(wk) || !r4d_contig(wq) || !r4d_contig(wv) ||
        !r4d_contig(wb) || !r4d_contig(sc) || !r4d_contig(bs) || !r4d_contig(wn))
        return R4D_NO(RAD_E_STRIDE);
    long long pp = 0, xp = 0, cqp = 0, csp = 0;
    if (has_post) {
        pp = r4d_rows_pitch(post, hc, &mp);
        if (pp < 0) return R4D_NO(RAD_E_STRIDE);
        if (mp != M) return R4D_NO(RAD_E_SHAPE);
    }
    if (x) {
        xp = r4d_rows_pitch(x, n, &mx);
        if (xp < 0) return R4D_NO(RAD_E_STRIDE);
        if (mx != M) return R4D_NO(RAD_E_SHAPE);
    }
    if (codes) {
        long long mq = 0, ms = 0;
        cqp = r4d_rows_pitch(xq, n, &mq);
        csp = r4d_rows_pitch(xs, n / 128, &ms);
        if (cqp < 0 || csp < 0) return R4D_NO(RAD_E_STRIDE);
        if (mq != M || ms != M) return R4D_NO(RAD_E_SHAPE);
        if ((cqp % 4) != 0 || ((uintptr_t)xq->data & 3)) return R4D_NO(RAD_E_ALIGN);
    }
    auto vec16 = [](const void* p, long long pitch) {
        return ((uintptr_t)p & 15) == 0 && (pitch % 8) == 0;
    };
    if (!vec16(h->data, hp) || !vec16(key->data, kp) || !vec16(val->data, vp) ||
        !vec16(xn->data, xnp) || (x && !vec16(x->data, xp)))
        return R4D_NO(RAD_E_ALIGN);
    if (((uintptr_t)fn->data & 15) != 0 || (fn->stride[0] % 4) != 0 ||
        ((uintptr_t)wn->data & 15) != 0)
        return R4D_NO(RAD_E_ALIGN);

    r4d_ihc::JuncRow jr{};
    jr.hr = (uint16_t*)h->data;
    jr.fn = (const float*)fn->data;
    jr.fp = (uint64_t)fn->stride[0];
    jr.scale = (const float*)sc->data;
    jr.base = (const float*)bs->data;
    jr.w_next = (const float*)wn->data;
    jr.xnr = (uint16_t*)xn->data;
    jr.post_row = has_post ? (float*)post->data : nullptr;
    jr.xr = x ? (uint16_t*)x->data : nullptr;
    jr.cq = codes ? (signed char*)xq->data : nullptr;
    jr.cs = codes ? (float*)xs->data : nullptr;
    jr.cqp = (uint64_t)cqp;
    jr.csp = (uint64_t)csp;
    jr.n = (uint32_t)n;
    jr.eps = eps;
    jr.ieps = ieps;
    jr.heps = heps;
    jr.pmag = pmag;
    jr.wadd = 0.0f;
    jr.mult = 1.0f;

    const uint32_t vec_w = (uint32_t)(r4d_aligned(wv->data, 16) && r4d_aligned(wb->data, 16));
    const float inv_sqrt_n = (float)std::pow((double)n, -0.5);
    const bool ch = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;
    const uint32_t grid = r4d_cliff_rows((uint32_t)M, 1, r4d_ihc::kWaves);
    const uint32_t lds = (uint32_t)n * 2u;

    auto launch = [&](auto wt_tag) {
        using WT = decltype(wt_tag);
        EngramGateRow<WT> eg{};
        eg.key = (const uint16_t*)key->data;
        eg.val = (const uint16_t*)val->data;
        eg.mask = (const int32_t*)mask->data;
        eg.wk = (const WT*)wk->data;
        eg.wq = (const WT*)wq->data;
        eg.wv = (const WT*)wv->data;
        eg.wb = (const WT*)wb->data;
        eg.kp = (uint64_t)kp;
        eg.vp = (uint64_t)vp;
        eg.hp = (uint64_t)hp;
        eg.pp = (uint64_t)pp;
        eg.xnp = (uint64_t)xnp;
        eg.xp = (uint64_t)xp;
        eg.eps = eg_eps;
        eg.inv_sqrt_n = inv_sqrt_n;
        eg.vec_w = vec_w;
        static_assert(sizeof(eg) + sizeof(jr) + sizeof(uint32_t) <= 768, "chain karg limit");
#define R4D_EGIA_K(HC_, PO_, C_)                                                                 \
    R4D_EMIT(s, (engram_gate_ihc_attn_kernel<HC_, PO_, WT, C_>), dim3(grid),                     \
             dim3(r4d_ihc::kThreads), lds, eg, jr, (uint32_t)M)
#define R4D_EGIA_P(HC_, PO_)                                                                     \
    (ch ? R4D_EGIA_K(HC_, PO_, r4dchain) : R4D_EGIA_K(HC_, PO_, R4dUnchained))
#define R4D_EGIA_HC(HC_) return has_post ? R4D_EGIA_P(HC_, true) : R4D_EGIA_P(HC_, false)
        switch (hc) {
            case 2: R4D_EGIA_HC(2);
            case 3: R4D_EGIA_HC(3);
            case 4: R4D_EGIA_HC(4);
            case 5: R4D_EGIA_HC(5);
            case 6: R4D_EGIA_HC(6);
            case 7: R4D_EGIA_HC(7);
            default: R4D_EGIA_HC(8);
        }
#undef R4D_EGIA_HC
#undef R4D_EGIA_P
#undef R4D_EGIA_K
    };
    return wf32 ? launch(float{}) : launch(uint16_t{});
}
