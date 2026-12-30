// libgeneric -- FlashVSR's block-sparse attention (docs/OPS.md, "Video generation"): the block
// selection over pooled query and key blocks, and the attention it masks.
//
// attn_block_select runs as two kernels: a workgroup a (query block, head) writes its row of
// probabilities, then a workgroup a head finds the threshold by a radix select over the head's
// candidates and writes the mask, a thread a row. The row's sums are block sums here and sequential
// ones in libref (libref/ref_block_sparse.cpp), so a probability can differ in its last bits and a
// selection at the threshold can flip.
//
// attn_block_sparse is a flash-attention loop: a workgroup a (64 query rows, head), two threads a
// row each holding half of the head, the kept keys staged through LDS 32 at a time in f32 with an
// online softmax. libref normalises once at the end of two passes, so the output is within a few
// bf16 steps of it.
#include "gen_plugin.h"
#include "gen_common.h"

#include <cmath>

namespace {

constexpr int kSelT = 256;
constexpr int kSelMaxHd = 256;
constexpr int kPickT = 1024;

__device__ __forceinline__ bool block_near(int i, int j, int grid, int gw, int radius) {
    const int si = i % grid, sj = j % grid;
    return abs(si / gw - sj / gw) <= radius && abs(si % gw - sj % gw) <= radius;
}

template <class Op>
__device__ __forceinline__ float block_reduce(float v, float* red, Op op) {
    const int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] = op(red[tid], red[tid + s]);
        __syncthreads();
    }
    const float r = red[0];
    __syncthreads();
    return r;
}

// One (query block, head): the candidates' logits into p, then their probabilities.
__global__ __launch_bounds__(kSelT) void block_prob_kernel(
    const float* __restrict__ q, const float* __restrict__ k, float* __restrict__ p, int nq, int nk,
    int hd, int gh, int gw, int radius, const int* __restrict__ geom,
    long long ql, long long kl, long long pl) {
    const int g_h = geom ? geom[0] : gh;
    const int g_w = geom ? geom[1] : gw;
    const int grid = g_h * g_w;
    if (grid <= 0 || g_w <= 0) return;
    __shared__ float qs[kSelMaxHd];
    __shared__ float red[kSelT];
    const int bid = (int)blockIdx.x;
    const int h = bid / nq, i = bid - h * nq, tid = threadIdx.x;
    for (int d = tid; d < hd; d += kSelT) qs[d] = q[(long long)i * ql + h * hd + d];
    __syncthreads();
    float* row = p + ((long long)h * nq + i) * pl;
    const float root = sqrtf((float)hd);
    float peak = -INFINITY;
    for (int j = tid; j < nk; j += kSelT) {
        if (!block_near(i, j, grid, g_w, radius)) continue;
        const float* kr = k + (long long)j * kl + h * hd;
        float dot = 0.0f;
        for (int d = 0; d < hd; ++d) dot += qs[d] * kr[d];
        row[j] = dot / root;
        peak = fmaxf(peak, row[j]);
    }
    peak = block_reduce(peak, red, [](float a, float b) { return fmaxf(a, b); });
    float sum = 0.0f;
    for (int j = tid; j < nk; j += kSelT)
        if (block_near(i, j, grid, g_w, radius)) sum += expf(row[j] - peak);
    sum = block_reduce(sum, red, [](float a, float b) { return a + b; });
    const float norm = peak + logf(sum);
    for (int j = tid; j < nk; j += kSelT)
        row[j] = block_near(i, j, grid, g_w, radius) ? expf(row[j] - norm) : -1.0f;
}

// One head: the (topk + 1)-th largest candidate probability by an 8-bit radix select over the
// probabilities' bits (non-negative floats order as their bits do), then the mask a row a thread.
__global__ __launch_bounds__(kPickT) void block_pick_kernel(
    const float* __restrict__ p, uint8_t* __restrict__ mask, int nq, int nk, long long topk,
    const int* __restrict__ geom, long long pl, long long ml) {
    const long long tk = geom ? (long long)geom[2] : topk;
    __shared__ unsigned int hist[256];
    __shared__ unsigned int pick[2];
    __shared__ unsigned long long count;
    const int h = blockIdx.x, tid = threadIdx.x;
    const float* hp = p + (long long)h * nq * pl;
    const long long n = (long long)nq * nk;
    if (tid == 0) count = 0;
    __syncthreads();
    unsigned long long mine = 0;
    for (long long e = tid; e < n; e += kPickT) mine += hp[(e / nk) * pl + e % nk] >= 0.0f;
    atomicAdd(&count, mine);
    __syncthreads();
    float threshold = -INFINITY;
    if (tk >= 0 && tk < (long long)count) {
        unsigned int prefix = 0, high = 0;
        unsigned long long want = (unsigned long long)tk + 1;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int b = tid; b < 256; b += kPickT) hist[b] = 0;
            __syncthreads();
            for (long long e = tid; e < n; e += kPickT) {
                const float v = hp[(e / nk) * pl + e % nk];
                const unsigned int u = __float_as_uint(v);
                if (v >= 0.0f && (u & high) == prefix) atomicAdd(&hist[(u >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                unsigned long long above = 0;
                int b = 255;
                for (; b > 0 && above + hist[b] < want; --b) above += hist[b];
                pick[0] = (unsigned int)b;
                pick[1] = (unsigned int)above;
            }
            __syncthreads();
            want -= pick[1];
            prefix |= pick[0] << shift;
            high |= 255u << shift;
            __syncthreads();
        }
        threshold = __uint_as_float(prefix);
    }
    for (int i = tid; i < nq; i += kPickT) {
        const float* row = hp + (long long)i * pl;
        uint8_t* out = mask + ((long long)h * nq + i) * ml;
        int first = -1, kept = 0;
        for (int j = 0; j < nk; ++j) {
            const bool cand = row[j] >= 0.0f, on = cand && row[j] > threshold;
            if (cand && first < 0) first = j;
            kept += on;
            out[j] = on;
        }
        if (!kept && first >= 0) out[first] = 1;
    }
}

constexpr int kAttRows = 64;
constexpr int kAttT = 2 * kAttRows;
constexpr int kAttKeys = 32;
constexpr int kHalf = 64;

__device__ __forceinline__ void unpack8(uint4 u, float* f) {
    f[0] = bf16w_lo(u.x); f[1] = bf16w_hi(u.x); f[2] = bf16w_lo(u.y); f[3] = bf16w_hi(u.y);
    f[4] = bf16w_lo(u.z); f[5] = bf16w_hi(u.z); f[6] = bf16w_lo(u.w); f[7] = bf16w_hi(u.w);
}

// A (64 query rows, head) of a 128-wide head: thread 2r + half holds row r's dimensions
// [64 half, 64 half + 64). Key blocks the mask drops are skipped whole.
__global__ __launch_bounds__(kAttT) void block_attn_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint8_t* __restrict__ mask, uint16_t* __restrict__ out, int M, int N, int block, int nq,
    int nk, long long ql, long long kl, long long vl, long long ol, long long ml) {
    __shared__ float ks[kAttKeys][2 * kHalf];
    __shared__ float vs[kAttKeys][2 * kHalf];
    const int nb_q = (M + kAttRows - 1) / kAttRows;
    const int bid = (int)blockIdx.x;
    const int h = bid / nb_q, bx = bid - h * nb_q, tid = threadIdx.x, half = tid & 1;
    const int row0 = bx * kAttRows, row = row0 + tid / 2;
    const bool live = row < M;
    float qr[kHalf] = {}, acc[kHalf] = {};
    if (live) {
        const uint16_t* src = q + (long long)row * ql + h * 2 * kHalf + half * kHalf;
        for (int d = 0; d < kHalf; d += 8) unpack8(*(const uint4*)(src + d), qr + d);
    }
    const float inv_root = 1.0f / sqrtf((float)(2 * kHalf));
    float peak = -INFINITY, sum = 0.0f;
    const uint8_t* keep = mask ? mask + ((long long)h * nq + row0 / block) * ml : nullptr;
    const int spans = mask ? nk : 1;
    for (int b = 0; b < spans; ++b) {
        if (keep && !keep[b]) continue;
        const int k0 = mask ? b * block : 0, k1 = mask ? k0 + block : N;
        for (int c = k0; c < k1; c += kAttKeys) {
            const int n = min(kAttKeys, k1 - c);
            __syncthreads();
            for (int e = tid; e < kAttKeys * 16; e += kAttT) {
                const int j = e / 16, d = (e % 16) * 8;
                if (j < n) {
                    unpack8(*(const uint4*)(k + (long long)(c + j) * kl + h * 2 * kHalf + d), &ks[j][d]);
                    unpack8(*(const uint4*)(v + (long long)(c + j) * vl + h * 2 * kHalf + d), &vs[j][d]);
                }
            }
            __syncthreads();
            float s[kAttKeys];
            float top = peak;
#pragma unroll
            for (int j = 0; j < kAttKeys; ++j) {
                float part = 0.0f;
                if (j < n)
                    for (int d = 0; d < kHalf; ++d) part = fmaf(qr[d], ks[j][half * kHalf + d], part);
                part += __shfl_xor(part, 1, 32);
                s[j] = j < n ? part * inv_root : -INFINITY;
                top = fmaxf(top, s[j]);
            }
            const float rescale = expf(peak - top);
            sum *= rescale;
            for (int d = 0; d < kHalf; ++d) acc[d] *= rescale;
            peak = top;
#pragma unroll
            for (int j = 0; j < kAttKeys; ++j) {
                if (j >= n) break;
                const float w = expf(s[j] - peak);
                sum += w;
                for (int d = 0; d < kHalf; ++d) acc[d] = fmaf(w, vs[j][half * kHalf + d], acc[d]);
            }
        }
    }
    if (!live) return;
    uint16_t* dst = out + (long long)row * ol + h * 2 * kHalf + half * kHalf;
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (int d = 0; d < kHalf; d += 2)
        *(uint32_t*)(dst + d) = bf16x2_rne(acc[d] * inv, acc[d + 1] * inv);
}

}  // namespace

extern "C" int gen_rad_attn_block_select(const RadArgs* a, RadStream s) {
    const RadTensor *q = gen_opt(a, 0), *k = gen_opt(a, 1), *p = gen_opt(a, 2), *m = gen_opt(a, 3);
    const RadTensor* geom = gen_opt(a, 4);
    if (!q || !k || !p || !m) return GEN_NO(RAD_E_INVAL);
    if (q->dtype != RAD_F32 || k->dtype != RAD_F32 || p->dtype != RAD_F32 || m->dtype != RAD_U8)
        return GEN_NO(RAD_E_DTYPE);
    if (geom && geom->dtype != RAD_I32) return GEN_NO(RAD_E_DTYPE);
    if (geom && gen_numel(geom) < 3) return GEN_NO(RAD_E_SHAPE);
    const long long heads = gen_geti_or(a, "heads", 0), hd = gen_geti_or(a, "head_dim", 0);
    const long long gh = gen_geti_or(a, "grid_h", 0), gw = gen_geti_or(a, "grid_w", 0);
    const long long radius = gen_geti_or(a, "radius", -1), topk = gen_geti_or(a, "topk", -1);
    if (heads <= 0 || hd <= 0 || hd > kSelMaxHd || gh <= 0 || gw <= 0 || radius < 0 || topk < 0)
        return GEN_NO(RAD_E_SHAPE);
    long long nq = 0, nk = 0, pr = 0, mr = 0;
    const long long ql = gen_rows_pitch(q, heads * hd, &nq), kl = gen_rows_pitch(k, heads * hd, &nk);
    if (ql < 0 || kl < 0) return GEN_NO(RAD_E_STRIDE);
    if (nq <= 0 || nk <= 0 || nq > INT32_MAX || nk > INT32_MAX) return GEN_NO(RAD_E_SHAPE);
    const long long pl = gen_rows_pitch(p, nk, &pr), ml = gen_rows_pitch(m, nk, &mr);
    if (pl < 0 || ml < 0) return GEN_NO(RAD_E_STRIDE);
    if (pr < heads * nq || mr < heads * nq) return GEN_NO(RAD_E_SHAPE);
    const int* gp = geom ? (const int*)geom->data : nullptr;
    hipLaunchKernelGGL(block_prob_kernel, dim3((unsigned)(nq * heads)), dim3(kSelT), 0,
                       (hipStream_t)s, (const float*)q->data, (const float*)k->data,
                       (float*)p->data, (int)nq, (int)nk, (int)hd, (int)gh, (int)gw,
                       (int)radius, gp, ql, kl, pl);
    hipLaunchKernelGGL(block_pick_kernel, dim3((unsigned)heads), dim3(kPickT), 0, (hipStream_t)s,
                       (const float*)p->data, (uint8_t*)m->data, (int)nq, (int)nk, topk, gp, pl, ml);
    return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}

extern "C" int gen_rad_attn_block_sparse(const RadArgs* a, RadStream s) {
    const RadTensor *q = gen_opt(a, 0), *k = gen_opt(a, 1), *v = gen_opt(a, 2);
    const RadTensor *m = gen_opt(a, 3), *o = gen_opt(a, 4);
    if (!q || !k || !v || !o) return GEN_NO(RAD_E_INVAL);
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16 ||
        o->dtype != RAD_BF16 || (m && m->dtype != RAD_U8))
        return GEN_NO(RAD_E_DTYPE);
    const long long heads = gen_geti_or(a, "heads", 0), hd = gen_geti_or(a, "head_dim", 0);
    const long long block = gen_geti_or(a, "block", 0);
    if (heads <= 0 || hd != 2 * kHalf || block <= 0) return GEN_NO(RAD_E_SHAPE);
    long long M = 0, N = 0, rq = 0, rv = 0;
    const long long ol = gen_rows_pitch(o, heads * hd, &M), kl = gen_rows_pitch(k, heads * hd, &N);
    const long long ql = gen_rows_pitch(q, heads * hd, &rq), vl = gen_rows_pitch(v, heads * hd, &rv);
    if (ol < 0 || kl < 0 || ql < 0 || vl < 0 || ((ol | kl | ql | vl) & 7)) return GEN_NO(RAD_E_STRIDE);
    if (M <= 0 || N <= 0 || rq < M || rv < N || M > INT32_MAX || N > INT32_MAX)
        return GEN_NO(RAD_E_SHAPE);
    long long ml = 0;
    const long long nq = M / block, nk = N / block;
    if (m) {
        long long mr = 0;
        ml = gen_rows_pitch(m, nk, &mr);
        if (ml < 0) return GEN_NO(RAD_E_STRIDE);
        if (block % kAttRows || M % block || N % block || mr < heads * nq) return GEN_NO(RAD_E_SHAPE);
    }
    if (((uintptr_t)q->data | (uintptr_t)k->data | (uintptr_t)v->data | (uintptr_t)o->data) % 16)
        return GEN_NO(RAD_E_STRIDE);
    const unsigned nb_q = (unsigned)((M + kAttRows - 1) / kAttRows);
    hipLaunchKernelGGL(block_attn_kernel, dim3(nb_q * (unsigned)heads),
                       dim3(kAttT), 0, (hipStream_t)s, (const uint16_t*)q->data,
                       (const uint16_t*)k->data, (const uint16_t*)v->data,
                       m ? (const uint8_t*)m->data : nullptr, (uint16_t*)o->data, (int)M, (int)N,
                       (int)block, (int)nq, (int)nk, ql, kl, vl, ol, ml);
    return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}
