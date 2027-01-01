// r4d_hc_bf16.hip -- the gated residual (hyper-connections): hc_enter, hc_read,
// hc_write, hc_project and hc_project_mean.
//
// Qwen4-Exp carries a residual stream `hc` times the model width, with no pre-norm and no residual
// add: every block reads a data-dependent mix of the hc sub-streams and writes its output back into
// all of them with hc data-dependent gains. Schema: docs/OPS.md; composition:
// arch/common/rad_block_hc.h.
//
// ============================== hc_read is two kernels ==============================
//
// The read is
//
//     N   = grouped_rmsnorm(h)                     [HN]   HN = hc * n
//     d   = silu(W_down @ N / hc)                  [LR]   LR = lowrank
//     x   = mean_c( sigmoid(W_up @ d)[c] * N[c] )  [n]
//     inj = 2 * sigmoid(W_inj @ N / hc)            [hc]
//
// `x` depends on all of `d`, so no workgroup can produce a channel of `x` before every column of
// `d` exists. The kernel boundary serves as the grid-wide barrier, without cooperative launch.
// For a small decode step (E4M3, hc 4, n 2560, up to eight rows), hc_read_fused_kernel runs A and
// B as one grid instead, its B blocks waiting on a ticket-ordered counter (see that kernel's note).
//
// Weight traffic, not arithmetic, decides the decomposition. At Qwen3.8-Flash-Next's shape
// (n 2560, hc 4, LR 320) each mixing matrix is 6.55 MB and there are 96 connections: 1.27 GB per
// step, a 2.1 ms floor at ~600 GB/s, against a negligible 6.6M MACs per token. So each weight byte
// must be read once per step:
//
//   kernel A   grid (ceil(LR/64), T). A workgroup owns 64 columns of W_down and reads all of h
//              for the norm, so W_down is read once and h ceil(LR/64) times per row (100 KB
//              against 1.3 MB of W_down per workgroup).
//   kernel B   grid (n/128, T). A workgroup owns 128 channels (hc*128 rows of W_up), so W_up is
//              read once, and `u` is never materialised because the workgroup holds all hc rows of
//              a channel and does the mean itself.
//
// 128 channels are exactly one fp8 scale group, so kernel B also quantises `x` to fp8 with no
// extra pass or launch (a separate quant_act_fp8 at 96 connections would cost ~0.43 ms of launch
// overhead).
//
// Tiled path: above ~8 rows the per-row kernels would re-read both matrices per row, so the
// products run tiled. A tile over the flattened channel index (64 consecutive `j`) covers one
// sub-stream, putting a channel's hc terms in different workgroups; `u` must then go through
// `ubuf` and a third kernel (`hc_mix`), costing a launch and a 1.28 MB round trip per connection.
//
// `hc_up_mix_tiled_kernel` instead tiles over (sub-stream, channel) pairs: the same W_up bytes in
// hc runs of NT/hc rows, with all hc terms of a channel in one workgroup. A workgroup then owns
// NT/hc = 16 channels of a 128-wide scale group, so an arrival counter lets the last of the eight
// workgroups covering a group quantise it (1-2% of the step at multi-sequence decode, same
// output). At the 128-row prefill tile the same pairing is `hc_up_mix_wide_kernel`, which keeps a
// channel's sub-streams in one lane's accumulators instead of LDS.
//
// ============================== matching the reference ==============================
//
// libref/ref_hc.cpp is the oracle. torch's grouped norm returns `.type_as(x)`, so the reference
// model reads a bf16 N in both matrix products and the final multiply. This kernel narrows N, `d`
// and sigmoid(u) in the same places. Sums of squares are f32 here and f64 there, within bf16
// tolerance.
#include "r4d_hc_bf16_common.h"


namespace {
using namespace r4d_hc;
static int g_hc_prefill_form = 0;

constexpr int kDownTAMax = 64;   // columns of W_down a workgroup owns, at most
constexpr int kUpRows  = 64;     // rows of W_up a workgroup owns
constexpr int kWantWG  = 64;     // workgroups worth launching, when the CU count cannot be read

/* Returns WGPs, not CUs: `hipDeviceProp_t::multiProcessorCount` reports WGPs on RDNA, two CUs
 * each (the R9700 has 64 CUs in 32 WGPs). Left as is on purpose: it is a floor on workgroups worth
 * launching, and here grids of 40, 80 and 160 perform the same. Halving `ta` only doubles redundant
 * work, since each workgroup re-reads all of `h` and the norm weight (60 KiB here) before its own
 * W_down columns (4.8 MB of re-read at ta=4, 2.4 MB at ta=8). A kernel short of blocks should
 * double the number at its own call site. */
static inline int want_wg() {
    static const int v = [] {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) return kWantWG;
        hipDeviceProp_t pr{};
        if (hipGetDeviceProperties(&pr, dev) != hipSuccess) return kWantWG;
        return pr.multiProcessorCount > 0 ? pr.multiProcessorCount : kWantWG;
    }();
    return v;
}

constexpr int kDotU    = 4;      // 512-byte loads a wave keeps in flight over a long weight row


/* A wave's dot of the natural-order LDS vector with one E4M3 row of mix_down. A lane takes sixteen
 * consecutive codes of every 512-element step (one 16-byte load, so a wave requests 512 bytes like
 * the bf16 dots). The sixteen share one 128-group, whose scale multiplies the lane's partial sum
 * for the step. kU steps are loaded before the first is summed. K is a multiple of 512. */
constexpr long kHc8Step = kWave * 16;

__device__ __forceinline__ float hc8_dot16(const unsigned short* __restrict__ sv, uint4 c) {
    float wf[16], nf[16];
    e4m3x8(c.x, c.y, wf);
    e4m3x8(c.z, c.w, wf + 8);
    bf16x8(*(const uint4*)sv, nf);
    bf16x8(*(const uint4*)(sv + 8), nf + 8);
    float p = 0.0f;
#pragma unroll
    for (int t = 0; t < 16; ++t) p = fmaf(wf[t], nf[t], p);
    return p;
}

template <int kU>
__device__ __forceinline__ float hc8_dot_down(const unsigned short* __restrict__ sv,
                                              const unsigned char* __restrict__ wr, long K,
                                              int lane) {
    const float* __restrict__ sr = (const float*)(wr + K);
    float acc = 0.0f;
    long  j = 0;
    for (; j + kHc8Step * kU <= K; j += kHc8Step * kU) {
        uint4 c[kU];
        float s[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            const long e = j + (long)u * kHc8Step + lane * 16;
            c[u] = *(const uint4*)(wr + e);
            s[u] = sr[e / r4d_hc8::kDownGroup];
        }
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            const long e = j + (long)u * kHc8Step + lane * 16;
            acc = fmaf(hc8_dot16(sv + e, c[u]), s[u], acc);
        }
    }
    for (; j < K; j += kHc8Step) {
        const long e = j + lane * 16;
        acc = fmaf(hc8_dot16(sv + e, *(const uint4*)(wr + e)), sr[e / r4d_hc8::kDownGroup], acc);
    }
    return acc;
}

/* hc8_dot_down for two rows of W_down at once, one read of N from LDS feeding both, so a wave
 * owning two columns (four rows of a decode step) reads the 20 KB vector once rather than once per
 * column; kernel A's dots are LDS-bound. Each row's sum is the same fmaf sequence as
 * hc8_dot_down's. */
__device__ __forceinline__ float hc8_dot16n(const float* nf, uint4 c) {
    float wf[16];
    e4m3x8(c.x, c.y, wf);
    e4m3x8(c.z, c.w, wf + 8);
    float p = 0.0f;
#pragma unroll
    for (int t = 0; t < 16; ++t) p = fmaf(wf[t], nf[t], p);
    return p;
}

template <int kU>
__device__ __forceinline__ void hc8_dot_down2(const unsigned short* __restrict__ sv,
                                              const unsigned char* __restrict__ wr0,
                                              const unsigned char* __restrict__ wr1, long K,
                                              int lane, float& out0, float& out1) {
    const float* __restrict__ sr0 = (const float*)(wr0 + K);
    const float* __restrict__ sr1 = (const float*)(wr1 + K);
    float acc0 = 0.0f, acc1 = 0.0f;
    long  j = 0;
    for (; j + kHc8Step * kU <= K; j += kHc8Step * kU) {
        uint4 c0[kU], c1[kU];
        float s0[kU], s1[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            const long e = j + (long)u * kHc8Step + lane * 16;
            c0[u] = *(const uint4*)(wr0 + e);
            c1[u] = *(const uint4*)(wr1 + e);
            s0[u] = sr0[e / r4d_hc8::kDownGroup];
            s1[u] = sr1[e / r4d_hc8::kDownGroup];
        }
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            const long e = j + (long)u * kHc8Step + lane * 16;
            float nf[16];
            bf16x8(*(const uint4*)(sv + e), nf);
            bf16x8(*(const uint4*)(sv + e + 8), nf + 8);
            acc0 = fmaf(hc8_dot16n(nf, c0[u]), s0[u], acc0);
            acc1 = fmaf(hc8_dot16n(nf, c1[u]), s1[u], acc1);
        }
    }
    for (; j < K; j += kHc8Step) {
        const long e = j + lane * 16;
        float nf[16];
        bf16x8(*(const uint4*)(sv + e), nf);
        bf16x8(*(const uint4*)(sv + e + 8), nf + 8);
        acc0 = fmaf(hc8_dot16n(nf, *(const uint4*)(wr0 + e)), sr0[e / r4d_hc8::kDownGroup], acc0);
        acc1 = fmaf(hc8_dot16n(nf, *(const uint4*)(wr1 + e)), sr1[e / r4d_hc8::kDownGroup], acc1);
    }
    out0 = acc0;
    out1 = acc1;
}

/* One thread's quarter of an E4M3 row of mix_up against RG rows of `d` in LDS. The quarter is the
 * row's scale group (r4d_hc8::up_group), so its partial sums are complete before scaling, and four
 * threads' sums make the row. All of a quarter's sixteen-code loads issue before the first is used
 * (five at lowrank 320); kUpMaxQ bounds lowrank at 512. */
constexpr int kUpMaxQ = 8;
template <int RG>
__device__ __forceinline__ void hc8_dot_up(const float* __restrict__ sd, long lr,
                                           const unsigned char* __restrict__ wr, int q4,
                                           float* acc) {
    const long G = lr / 4, k0 = (long)q4 * G;
    const int  nq = (int)(G / 16);
    uint4 c[kUpMaxQ];
#pragma unroll
    for (int i = 0; i < kUpMaxQ; ++i)
        if (i < nq) c[i] = *(const uint4*)(wr + k0 + 16 * i);
#pragma unroll
    for (int r = 0; r < RG; ++r) acc[r] = 0.0f;
#pragma unroll
    for (int i = 0; i < kUpMaxQ; ++i) {
        if (i >= nq) break;
        float wf[16];
        e4m3x8(c[i].x, c[i].y, wf);
        e4m3x8(c[i].z, c[i].w, wf + 8);
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const float* dr = sd + (long)r * lr + k0 + 16 * i;
#pragma unroll
            for (int t = 0; t < 16; ++t) acc[r] = fmaf(wf[t], dr[t], acc[r]);
        }
    }
    const float sc = ((const float*)(wr + lr))[q4];
#pragma unroll
    for (int r = 0; r < RG; ++r) {
        float a = acc[r] * sc;
        a += __shfl_xor(a, 1);
        a += __shfl_xor(a, 2);
        acc[r] = a;
    }
}

/* hc8_dot_up split at its loads, so a kernel can issue them before `d` exists: a
 * quarter's codes and its group scale, then the same arithmetic in the same order. */
struct Hc8UpQuarter {
    uint4 c[kUpMaxQ];
    float sc;
};
__device__ __forceinline__ void hc8_up_load(const unsigned char* __restrict__ wr, long lr,
                                            int q4, Hc8UpQuarter& o) {
    const long G = lr / 4, k0 = (long)q4 * G;
    const int  nq = (int)(G / 16);
#pragma unroll
    for (int i = 0; i < kUpMaxQ; ++i)
        if (i < nq) o.c[i] = *(const uint4*)(wr + k0 + 16 * i);
    o.sc = ((const float*)(wr + lr))[q4];
}
/* RPT rows of W_up with the same quarter against RG rows of `d`: each value of `d` read from LDS
 * feeds RPT products, and `d` sits in LDS as the bf16 it is, sixteen values in two 16-byte reads
 * (the quarter, its group and lr are multiples of 16 by r4d_hc8::group_ok, and the base is aligned).
 * Read as floats a value at a time, the dot would be a chain of LDS round trips. Each (row, r)
 * accumulates the same fmaf sequence on the same values as hc8_dot_up. */
template <int RG, int RPT>
__device__ __forceinline__ void hc8_up_dot_rows(const unsigned short* __restrict__ sdh, long lr,
                                                const Hc8UpQuarter* o, int q4,
                                                float (*acc)[RG]) {
    const long G = lr / 4, k0 = (long)q4 * G;
    const int  nq = (int)(G / 16);
#pragma unroll
    for (int m = 0; m < RPT; ++m)
#pragma unroll
        for (int r = 0; r < RG; ++r) acc[m][r] = 0.0f;
#pragma unroll
    for (int i = 0; i < kUpMaxQ; ++i) {
        if (i >= nq) break;
        float wf[RPT][16];
#pragma unroll
        for (int m = 0; m < RPT; ++m) {
            e4m3x8(o[m].c[i].x, o[m].c[i].y, wf[m]);
            e4m3x8(o[m].c[i].z, o[m].c[i].w, wf[m] + 8);
        }
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const unsigned short* dr = sdh + (long)r * lr + k0 + 16 * i;
            float dv[16];
            bf8_f(*(const uint4*)dr, *(float(*)[8])dv);
            bf8_f(*(const uint4*)(dr + 8), *(float(*)[8])(dv + 8));
#pragma unroll
            for (int t = 0; t < 16; ++t) {
#pragma unroll
                for (int m = 0; m < RPT; ++m) acc[m][r] = fmaf(wf[m][t], dv[t], acc[m][r]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < RPT; ++m)
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            float a = acc[m][r] * o[m].sc;
            a += __shfl_xor(a, 1);
            a += __shfl_xor(a, 2);
            acc[m][r] = a;
        }
}

/* On the VALU, not the LDS crossbar (r4d_common.h). The norm prologue reduces `hc + 1`
 * accumulators back to back with a runtime `hc`, so the exchanges form one long dependency chain.
 * Bit-identical: same lanes, same order. */

/* ============================================================== hc_enter
 *
 * h[c][i] = x[i] for every stream. One launch per step; its own op because the embedding lookup's
 * weight is [vocab, n] and a wide output would need a different weight shape. */
#define HC_ENTER_PARAMS                                                                         \
    const unsigned short* __restrict__ x, unsigned short* __restrict__ h, long rows, long n,    \
    int hc, long xrow, long hrow
__device__ __forceinline__ void hc_enter_body(HC_ENTER_PARAMS) {
    const long r = blockIdx.x;
    if (r >= rows) return;
    const unsigned short* xp = x + r * xrow;
    unsigned short*       hp = h + r * hrow;
    if ((n & 7) == 0 && (xrow & 7) == 0 && (hrow & 7) == 0
        && (((uintptr_t)x & 15u) == 0u) && (((uintptr_t)h & 15u) == 0u)) {
        for (long i8 = ((long)blockIdx.y * kThreads + threadIdx.x) * 8;
             i8 < n; i8 += (long)gridDim.y * kThreads * 8) {
            const uint4 v = *(const uint4*)(xp + i8);
            if (hc == 4) {
                *(uint4*)(hp + i8)         = v;
                *(uint4*)(hp + n + i8)     = v;
                *(uint4*)(hp + 2 * n + i8) = v;
                *(uint4*)(hp + 3 * n + i8) = v;
            } else if (hc == 3) {
                *(uint4*)(hp + i8)         = v;
                *(uint4*)(hp + n + i8)     = v;
                *(uint4*)(hp + 2 * n + i8) = v;
            } else {
                for (int c = 0; c < hc; ++c) *(uint4*)(hp + (long)c * n + i8) = v;
            }
        }
        return;
    }
    for (long i = (long)blockIdx.y * kThreads + threadIdx.x; i < n; i += (long)gridDim.y * kThreads) {
        const unsigned short v = xp[i];
        for (int c = 0; c < hc; ++c) hp[(long)c * n + i] = v;
    }
}

/* The kernel around the body, whose blocks return where their work ends: CH `r4dchain` is the
 * chained form (r4d_chain.h). */
template <class CH>
__global__ __launch_bounds__(kThreads)
void hc_enter_kernel(HC_ENTER_PARAMS) {
    if (CH::on) r4d_chain_wait_vec();
    hc_enter_body(x, h, rows, n, hc, xrow, hrow);
    if (CH::on) r4d_chain_done();
}
#undef HC_ENTER_PARAMS

/* ============================================================== hc_write
 *
 * h[c][i] += inj[c] * y[i], in place on the unnormed stream: the read's normalisation feeds the
 * block input and gates only, never the residual. */

#define HC_WRITE_PARAMS                                                                          \
    const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,                \
    unsigned short* __restrict__ h, long rows, long n, int hc, long yrow, long irow, long hrow
__device__ __forceinline__ void hc_write_body(HC_WRITE_PARAMS) {
    const long r = blockIdx.x;
    if (r >= rows) return;
    const unsigned short* yp = y + r * yrow;
    unsigned short*       hp = h + r * hrow;
    if (hc == 4 && (n & 7) == 0 && (yrow & 7) == 0 && (hrow & 7) == 0
        && (((uintptr_t)y & 15u) == 0u) && (((uintptr_t)h & 15u) == 0u)) {
        const unsigned short* ir = inj + r * irow;
        const float g0 = bf2f(ir[0]), g1 = bf2f(ir[1]), g2 = bf2f(ir[2]), g3 = bf2f(ir[3]);
        const bool nt = rows >= 256;
        for (long i8 = ((long)blockIdx.y * kThreads + threadIdx.x) * 8;
             i8 < n; i8 += (long)gridDim.y * kThreads * 8) {
            const uint4 yv  = *(const uint4*)(yp + i8);
            const uint4 hv0 = nt ? hc_nt_load_u4(hp + i8)         : *(const uint4*)(hp + i8);
            const uint4 hv1 = nt ? hc_nt_load_u4(hp + n + i8)     : *(const uint4*)(hp + n + i8);
            const uint4 hv2 = nt ? hc_nt_load_u4(hp + 2 * n + i8) : *(const uint4*)(hp + 2 * n + i8);
            const uint4 hv3 = nt ? hc_nt_load_u4(hp + 3 * n + i8) : *(const uint4*)(hp + 3 * n + i8);
            float vf[8], h0[8], h1[8], h2[8], h3[8];
            bf8_f(yv, vf);
            bf8_f(hv0, h0); bf8_f(hv1, h1); bf8_f(hv2, h2); bf8_f(hv3, h3);
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                h0[q] = h0[q] + g0 * vf[q];
                h1[q] = h1[q] + g1 * vf[q];
                h2[q] = h2[q] + g2 * vf[q];
                h3[q] = h3[q] + g3 * vf[q];
            }
            const uint4 o0 = f2bf8(h0), o1 = f2bf8(h1), o2 = f2bf8(h2), o3 = f2bf8(h3);
            if (nt) {
                hc_nt_store_u4(hp + i8, o0);
                hc_nt_store_u4(hp + n + i8, o1);
                hc_nt_store_u4(hp + 2 * n + i8, o2);
                hc_nt_store_u4(hp + 3 * n + i8, o3);
            } else {
                *(uint4*)(hp + i8)         = o0;
                *(uint4*)(hp + n + i8)     = o1;
                *(uint4*)(hp + 2 * n + i8) = o2;
                *(uint4*)(hp + 3 * n + i8) = o3;
            }
        }
        return;
    }
    /* Gains go through LDS, not a register array: with a runtime `hc`, `g[c]` would be a dynamic
     * private index, which the compiler spills to scratch. */
    __shared__ float s_g[kHcMax];
    if ((int)threadIdx.x < hc) s_g[threadIdx.x] = bf2f(inj[r * irow + threadIdx.x]);
    __syncthreads();
    if ((n & 7) == 0 && (yrow & 7) == 0 && (hrow & 7) == 0
        && (((uintptr_t)y & 15u) == 0u) && (((uintptr_t)h & 15u) == 0u)) {
        for (long i8 = ((long)blockIdx.y * kThreads + threadIdx.x) * 8;
             i8 < n; i8 += (long)gridDim.y * kThreads * 8) {
            const uint4 yv = *(const uint4*)(yp + i8);
            float vf[8];
            bf8_f(yv, vf);
            for (int c = 0; c < hc; ++c) {
                uint4* p4 = (uint4*)(hp + (long)c * n + i8);
                float hf[8];
                bf8_f(*p4, hf);
                const float gc = s_g[c];
#pragma unroll
                for (int q = 0; q < 8; ++q) hf[q] = hf[q] + gc * vf[q];
                *p4 = f2bf8(hf);
            }
        }
        return;
    }
    for (long i = (long)blockIdx.y * kThreads + threadIdx.x; i < n; i += (long)gridDim.y * kThreads) {
        const float v = bf2f(yp[i]);
        for (int c = 0; c < hc; ++c) {
            unsigned short* p = hp + (long)c * n + i;
            *p = f2bf(bf2f(*p) + s_g[c] * v);
        }
    }
}

/* The kernel around the body, whose blocks return where their work ends: CH `r4dchain` is the
 * chained form (r4d_chain.h). */
template <class CH = R4dUnchained>
__global__ __launch_bounds__(kThreads)
void hc_write_kernel(HC_WRITE_PARAMS) {
    if (CH::on) r4d_chain_wait();
    hc_write_body(y, inj, h, rows, n, hc, yrow, irow, hrow);
    if (CH::on) r4d_chain_done();
}
#undef HC_WRITE_PARAMS

/* ============================================================== hc_project
 *
 * The control vector (core/cvec.h): h[s] -= scale * (h[s] . v) * v for each of the hc streams of a
 * row whose `on` flag is 1 -- llama.cpp's `--cvec-mode project`, issued after a layer's write into
 * the stream. ONE direction for every stream: the dot is per stream, against the same v. One
 * workgroup per (row, stream), and a zero flag is not read and not written, so an unprojected
 * request's stream is the stock model's.
 *
 * A nonzero flag also names the row's direction and mode: positive `sw` projects along the n
 * floats at `v + (sw - 1)` (1 is `v` itself), negative `sw` adds `scale * d` with `d` at
 * `v + (-sw - 1)` (-1 is `v` itself). With control-vector slots each row of one launch reads its
 * own slot's block of the table, and projection and additive rows may share one launch. */
__global__ __launch_bounds__(kThreads)
void hc_project_kernel(unsigned short* __restrict__ h, const float* __restrict__ v,
                       const int32_t* __restrict__ on, long rows, long n, long hrow, long vsep,
                       float scale) {
    const long r = blockIdx.x;
    if (r >= rows) return;
    const int32_t sw = on[r];
    if (sw == 0) return;                   /* a row's switch: the whole workgroup takes it */
    unsigned short* hp = h + r * hrow + (long)blockIdx.y * n;
    if (sw < 0) {
        const float* __restrict__ d = v + (-(long)sw - 1) + (long)blockIdx.y * vsep;
        for (long i = threadIdx.x; i < n; i += kThreads)
            hp[i] = f2bf(bf2f(hp[i]) + scale * d[i]);
        return;
    }
    const float* __restrict__ d = v + ((long)sw - 1) + (long)blockIdx.y * vsep; /* this row's direction */

    float acc = 0.0f;
    for (long i = threadIdx.x; i < n; i += kThreads) acc += bf2f(hp[i]) * d[i];
    /* A wave sums itself and the waves meet in LDS, at kWave 32: the shuttle is the wave's own
     * width here, not the 64 a 64-wide __shfl_down would assume but gfx12 does not run. */
    __shared__ float s_g[kWaves];
    const float w = r4d_wave_sum(acc);
    if ((threadIdx.x % kWave) == 0) s_g[threadIdx.x / kWave] = w;
    __syncthreads();
    if (threadIdx.x == 0) {
        float g = 0.0f;
        for (int k = 0; k < kWaves; ++k) g += s_g[k];
        s_g[0] = g * scale;
    }
    __syncthreads();

    const float g = s_g[0];
    for (long i = threadIdx.x; i < n; i += kThreads) hp[i] = f2bf(bf2f(hp[i]) - g * d[i]);
}

/* ============================================================== hc_project_mean
 *
 * GLP's fold-site control vector (core/cvec.cpp, read_glp): with m the mean of a row's hc streams,
 * h[s] -= scale * (m . v) * v for every stream s of a row whose `on` flag is nonzero. Subtracting
 * the one term from every stream moves the mean by exactly that projection, which is the format's
 * operation; hc_project's per-stream dot would remove each stream's own component instead. So the
 * workgroup is the whole row, and the mean, the dot and the subtraction stay in f32 until each
 * stream is rounded once. A zero flag is not read and not written. */
__global__ __launch_bounds__(kThreads)
void hc_project_mean_kernel(unsigned short* __restrict__ h, const float* __restrict__ v,
                            const int32_t* __restrict__ on, long rows, long n, int hc, long hrow,
                            float scale) {
    const long r = blockIdx.x;
    if (r >= rows || on[r] == 0) return;
    unsigned short* hp = h + r * hrow;

    float acc = 0.0f;
    for (long i = threadIdx.x; i < n; i += kThreads) {
        float m = 0.0f;
        for (int c = 0; c < hc; ++c) m += bf2f(hp[(long)c * n + i]);
        acc += (m / (float)hc) * v[i];
    }
    __shared__ float s_g[kWaves];
    const float w = r4d_wave_sum(acc);
    if ((threadIdx.x % kWave) == 0) s_g[threadIdx.x / kWave] = w;
    __syncthreads();
    if (threadIdx.x == 0) {
        float g = 0.0f;
        for (int k = 0; k < kWaves; ++k) g += s_g[k];
        s_g[0] = g * scale;
    }
    __syncthreads();

    const float g = s_g[0];
    for (long i = threadIdx.x; i < n; i += kThreads) {
        const float t = g * v[i];
        for (int c = 0; c < hc; ++c) {
            unsigned short* p = hp + (long)c * n + i;
            *p = f2bf(bf2f(*p) - t);
        }
    }
}

/* A wave's dot product of the LDS vector with a contiguous bf16 row, using 512-byte loads but
 * summing in the scalar form's order.
 *
 * A strided `j = lane` loop issues 64-byte loads per wave instruction (219 GB/s here, against 631
 * for the lm head). Eight contiguous bf16 per lane (512 bytes) reaches 554 but changes which j a
 * lane owns, and so the last bit of every output. So the wide load is staged through LDS and each
 * lane reads back its strided subset, ascending (lane L sums j = L, L+32, ...). This is also
 * faster than reordering j (8.9 us vs 9.0, scalar 29.9), whose lanes conflict on `sN`'s banks.
 * `stage` is this wave's own 256-entry slot, so no barrier is needed: a wave's LDS operations
 * complete in order.
 *
 * An unaligned row (base or `HN % 8`) falls back to the scalar loop. */
__device__ __forceinline__ float sv_at(const unsigned short* p, long i) { return bf2f(p[i]); }
__device__ __forceinline__ float sv_at(const float* p, long i) { return p[i]; }

/* `kU` is how many loads a wave keeps in flight, which sets kernel A's speed. With one load per
 * iteration the global latency is fully exposed: 40 workgroups of 8 waves keep only 320 x 512 B in
 * flight, 258 GB/s, while kernel B reaches 504 GB/s on the same bytes because each wave owns eight
 * rows. Block count (40 to 160) makes no difference; depth does. So kU loads are issued into
 * registers first (back-to-back global_load_dwordx4), then walked through LDS one at a time.
 *
 * Bit-identical: the summation order is unchanged, only arrival time moves. The staging slot is
 * reused kU times (kU ordered LDS round trips, ~100 cycles each) rather than replicated, which
 * would raise kernel A's LDS from 25 to 37 KiB and halve its occupancy. */
template <int kU, typename SV>
__device__ __forceinline__ float wave_dot_lds(const SV* __restrict__ sv,
                                              const unsigned short* __restrict__ wr, long HN,
                                              int lane, unsigned short* stage) {
    constexpr long kPer = kWave * 8;
    float acc = 0.0f;
    long  j = 0;
    if (((uintptr_t)wr & 15u) == 0u) {
        if (kU > 1) {
            for (; j + kPer * kU <= HN; j += kPer * kU) {
                uint4 v[kU > 1 ? kU : 1];
#pragma unroll
                for (int u = 0; u < kU; ++u)
                    v[u] = *(const uint4*)(wr + j + (long)u * kPer + lane * 8);
#pragma unroll
                for (int u = 0; u < kU; ++u) {
                    *(uint4*)(stage + lane * 8) = v[u];
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const int jj = lane + t * kWave;
                        acc += sv_at(sv, j + (long)u * kPer + jj) * bf2f(stage[jj]);
                    }
                }
            }
        }
        for (; j + kPer <= HN; j += kPer) {
            *(uint4*)(stage + lane * 8) = *(const uint4*)(wr + j + lane * 8);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int jj = lane + t * kWave;
                acc += sv_at(sv, j + jj) * bf2f(stage[jj]);
            }
        }
    }
    for (long i = j + lane; i < HN; i += kWave) acc += sv_at(sv, i) * bf2f(wr[i]);
    return acc;
}

/* Swizzled form: N is held in LDS transposed within each 256-element chunk, and the weight is
 * transposed by the load.
 *
 * wave_dot_lds reads N at strided addresses (lane L takes L, L+32, ...). A strided 16-bit LDS read
 * puts 32 lanes on 16 banks, two cycles for half a cycle's bytes; with the weight's matching reads
 * the inner loop is 228 instructions for 32 lane-FMAs, and the kernel is issue-bound (M=1 at
 * 6.55 MB and M=4 at 26.2 MB both take 18.7 us).
 *
 * N layout: within a 256-element chunk, logical p is stored at physical (p % 32) * 8 + (p / 32),
 * so lane L's eight elements are one conflict-free ds_load_b128. Requires n % 256 == 0 so a chunk
 * never straddles a sub-stream; otherwise the plain layout and loop are used (the `swz` flag).
 * Whoever writes N pays: a plain staged copy transposed in LDS would be an 8-way conflict, so
 * staging and rescale are one pass in which a thread reads its eight `h` and `w` from global and
 * writes one ds_store_b128. The sum of squares then reads `h` from global (20 KiB a block against
 * 320 KiB of W_down). Its order is unchanged: thread tid accumulates i = tid, tid + 256, ...
 *
 * Weight: `global_load_tr_b128` (r4d_common.h) gives lane j of each 8-lane group element j from
 * all eight lanes' addresses. With L = 8g + i naming `wr + j + 8g + 32i`, lane L receives elements
 * L, L+32, ... L+224 in ascending order, all 16-byte aligned (`swz` requires `down` aligned). This
 * removes the staging store and eight conflicting ds_load_u16 per chunk; no `stage` slot is used.
 *
 * Bit-identical: lane L multiplies the same elements in the same order; only addresses move. */
template <int kU>
__device__ __forceinline__ float wave_dot_swz(const unsigned short* __restrict__ sv,
                                              const unsigned short* __restrict__ wr, long HN,
                                              int lane) {
    constexpr long kPer = kWave * 8;
    const long woff = 8 * (long)(lane / 8) + 32 * (long)(lane % 8);
    float acc = 0.0f;
    long  j = 0;
    for (; j + kPer * kU <= HN; j += kPer * kU) {
        uint4 v[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u)
            v[u] = __builtin_bit_cast(uint4, load_tr_b128(wr + j + (long)u * kPer + woff));
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            const uint4 g = *(const uint4*)(sv + j + (long)u * kPer + lane * 8);
            const unsigned short* gp = (const unsigned short*)&g;
            const unsigned short* wp = (const unsigned short*)&v[u];
#pragma unroll
            for (int t = 0; t < 8; ++t) acc += bf2f(gp[t]) * bf2f(wp[t]);
        }
    }
    for (; j + kPer <= HN; j += kPer) {
        const uint4 g = *(const uint4*)(sv + j + lane * 8);
        const unsigned short* gp = (const unsigned short*)&g;
        const uint4 w = __builtin_bit_cast(uint4, load_tr_b128(wr + j + woff));
        const unsigned short* wp = (const unsigned short*)&w;
#pragma unroll
        for (int t = 0; t < 8; ++t) acc += bf2f(gp[t]) * bf2f(wp[t]);
    }
    return acc;
}

__device__ __forceinline__ float hc_red1(float v, float s_buf[kWaves]) {
    const float w = r4d_wave_sum(v);
    if ((threadIdx.x % kWave) == 0) s_buf[threadIdx.x / kWave] = w;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < kWaves; ++k) tot += s_buf[k];
        s_buf[0] = tot;
    }
    __syncthreads();
    const float res = s_buf[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void hc_red3(float v0, float v1, float v2, float s_buf[3][kWaves],
                                        float* o0, float* o1, float* o2) {
    const float w0 = r4d_wave_sum(v0);
    const float w1 = r4d_wave_sum(v1);
    const float w2 = r4d_wave_sum(v2);
    if ((threadIdx.x % kWave) == 0) {
        const int wid = threadIdx.x / kWave;
        s_buf[0][wid] = w0;
        s_buf[1][wid] = w1;
        s_buf[2][wid] = w2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
        for (int k = 0; k < kWaves; ++k) {
            t0 += s_buf[0][k];
            t1 += s_buf[1][k];
            t2 += s_buf[2][k];
        }
        s_buf[0][0] = t0;
        s_buf[1][0] = t1;
        s_buf[2][0] = t2;
    }
    __syncthreads();
    *o0 = s_buf[0][0];
    *o1 = s_buf[1][0];
    *o2 = s_buf[2][0];
    __syncthreads();
}

/* Exact scale-invariant geodesic cosine rotation coefficients in span(h, d):
 *   h' = a * h + b * d, with ||h'|| == ||h|| and cos(h', d_hat) == cos(theta').
 * Uses scale-invariant angular interpolation toward acos(c_star) weighted by t = min(1, ||d||),
 * avoiding 1/||h|| underdosing and FP32 1 - c*c cancellation near +/-1. */
__device__ __forceinline__ bool hc_geodesic_coeffs(float tot_h, float tot_d, float tot_dot,
                                                   float target, int is_cos,
                                                   float* out_a, float* out_b) {
    if (!isfinite(tot_h) || !isfinite(tot_d) || !isfinite(tot_dot) || !isfinite(target))
        return false;
    if (tot_h <= 1e-24f || tot_d <= 1e-24f) return false;
    const float L_h = sqrtf(tot_h);
    const float L_d = sqrtf(tot_d);
    const float denom = L_h * L_d;
    if (!isfinite(L_h) || !isfinite(L_d) || !isfinite(denom) || denom <= 0.0f) return false;
    const float c = fminf(1.0f, fmaxf(-1.0f, tot_dot / denom));
    const float c_raw = (is_cos != 0) ? target : (target / L_h);
    if (!isfinite(c) || !isfinite(c_raw)) return false;
    const float c_star = fminf(0.999999f, fmaxf(-0.999999f, c_raw));
    if (c >= c_star) return false;
    /* Factored (1 - c)*(1 + c) avoids catastrophic FP32 cancellation near c = +/-1. */
    const float sin_theta = sqrtf(fmaxf(0.0f, (1.0f - c) * (1.0f + c)));
    if (sin_theta <= 1e-4f) return false;
    const float theta = atan2f(sin_theta, c);
    const float sin_star = sqrtf(fmaxf(0.0f, (1.0f - c_star) * (1.0f + c_star)));
    const float theta_star = atan2f(sin_star, c_star);
    /* Scale-invariant angular interpolation toward theta_star (independent of ||h||). */
    const float t = fminf(1.0f, L_d);
    const float dtheta = t * (theta - theta_star);
    if (dtheta <= 1e-7f) return false;
    const float theta_p = theta - dtheta;
    const float a = sinf(theta_p) / sin_theta;
    const float b = (L_h / L_d) * (sinf(dtheta) / sin_theta);
    if (!isfinite(a) || !isfinite(b)) return false;
    *out_a = a;
    *out_b = b;
    return true;
}

template <int kMaxReg>
__device__ __forceinline__ void hc_steer_reg(float hr[kMaxReg], int cnt,
                                             const float* __restrict__ vs, float eff_scale,
                                             int mode, float target, int is_cos,
                                             float s_red[3][kWaves], bool* modified) {
    if (mode == 0) {
        for (int k = 0; k < cnt; ++k)
            hr[k] += eff_scale * vs[(long)k * kThreads + threadIdx.x];
        *modified = true;
        return;
    }
    float dr[kMaxReg];
    float ss_h = 0.0f, ss_d = 0.0f, dot_hd = 0.0f;
    for (int k = 0; k < cnt; ++k) {
        const float hv = hr[k];
        const float dv = eff_scale * vs[(long)k * kThreads + threadIdx.x];
        dr[k] = dv;
        ss_h += hv * hv;
        ss_d += dv * dv;
        dot_hd += hv * dv;
    }
    float tot_h = 0.0f, tot_d = 0.0f, tot_dot = 0.0f;
    hc_red3(ss_h, ss_d, dot_hd, s_red, &tot_h, &tot_d, &tot_dot);
    if (tot_h <= 1e-24f || tot_d <= 1e-24f) return;
    if (mode == 3) {
        float ga = 1.0f, gb = 0.0f;
        if (!hc_geodesic_coeffs(tot_h, tot_d, tot_dot, target, is_cos, &ga, &gb)) return;
        for (int k = 0; k < cnt; ++k) hr[k] = ga * hr[k] + gb * dr[k];
        *modified = true;
        return;
    }
    const float L_h = sqrtf(tot_h);
    float frac = 1.0f;
    if (mode == 2) {
        const float L_d = sqrtf(tot_d);
        const float p = tot_dot / L_d;
        const float t_star = (is_cos != 0) ? (target * L_h) : target;
        frac = fminf(1.0f, fmaxf(0.0f, (t_star - p) / L_d));
        if (frac <= 1e-12f) return;
    }
    float tot_u = tot_h + 2.0f * frac * tot_dot + frac * frac * tot_d;
    if (tot_u <= 1e-4f * fmaxf(tot_h, frac * frac * tot_d)) {
        float ss_u = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            const float u = hr[k] + frac * dr[k];
            ss_u += u * u;
        }
        tot_u = hc_red1(ss_u, s_red[0]);
    }
    if (tot_u <= 1e-24f) return;
    const float g_scale = L_h * rsqrtf(tot_u);
    for (int k = 0; k < cnt; ++k) hr[k] = (hr[k] + frac * dr[k]) * g_scale;
    *modified = true;
}

__device__ __forceinline__ void hc_steer_mem(unsigned short* __restrict__ hp, long n,
                                             const float* __restrict__ vs, float eff_scale,
                                             int mode, float target, int is_cos,
                                             float s_red[3][kWaves]) {
    if (mode == 0) {
        for (long i = threadIdx.x; i < n; i += kThreads)
            hp[i] = f2bf(bf2f(hp[i]) + eff_scale * vs[i]);
        return;
    }
    float ss_h = 0.0f, ss_d = 0.0f, dot_hd = 0.0f;
    for (long i = threadIdx.x; i < n; i += kThreads) {
        const float hv = bf2f(hp[i]);
        const float dv = eff_scale * vs[i];
        ss_h += hv * hv;
        ss_d += dv * dv;
        dot_hd += hv * dv;
    }
    float tot_h = 0.0f, tot_d = 0.0f, tot_dot = 0.0f;
    hc_red3(ss_h, ss_d, dot_hd, s_red, &tot_h, &tot_d, &tot_dot);
    if (tot_h <= 1e-24f || tot_d <= 1e-24f) return;
    if (mode == 3) {
        float ga = 1.0f, gb = 0.0f;
        if (!hc_geodesic_coeffs(tot_h, tot_d, tot_dot, target, is_cos, &ga, &gb)) return;
        for (long i = threadIdx.x; i < n; i += kThreads)
            hp[i] = f2bf(ga * bf2f(hp[i]) + gb * eff_scale * vs[i]);
        return;
    }
    const float L_h = sqrtf(tot_h);
    float frac = 1.0f;
    if (mode == 2) {
        const float L_d = sqrtf(tot_d);
        const float p = tot_dot / L_d;
        const float t_star = (is_cos != 0) ? (target * L_h) : target;
        frac = fminf(1.0f, fmaxf(0.0f, (t_star - p) / L_d));
        if (frac <= 1e-12f) return;
    }
    float tot_u = tot_h + 2.0f * frac * tot_dot + frac * frac * tot_d;
    if (tot_u <= 1e-4f * fmaxf(tot_h, frac * frac * tot_d)) {
        float ss_u = 0.0f;
        for (long i = threadIdx.x; i < n; i += kThreads) {
            const float u = bf2f(hp[i]) + frac * eff_scale * vs[i];
            ss_u += u * u;
        }
        tot_u = hc_red1(ss_u, s_red[0]);
    }
    if (tot_u <= 1e-24f) return;
    const float g_scale = L_h * rsqrtf(tot_u);
    for (long i = threadIdx.x; i < n; i += kThreads)
        hp[i] = f2bf((bf2f(hp[i]) + frac * eff_scale * vs[i]) * g_scale);
}

/* Sequence-latched CAST activation router with optional OOD abstention and trace output. */
__global__ __launch_bounds__(kThreads)
void hc_cast_route_kernel(const unsigned short* __restrict__ h,
                          const float* __restrict__ rtbl,
                          const int32_t* __restrict__ on,
                          int32_t* __restrict__ seq_route,
                          const float* __restrict__ ood_basis,
                          const float* __restrict__ ood_inv_std,
                          float* __restrict__ trace_out,
                          long rows, long n, int hc, long hrow,
                          int n_routes, int max_slots, float min_margin,
                          int ood_rank, float ood_max_dist, int ood_norm) {
    const long r = blockIdx.x;
    if (r >= rows) return;
    const int32_t flag = on[r];
    if ((flag & 0xF) != 1) return;
    const int slot = (flag >> 8) & 0xFFF;
    if (slot < 0 || slot >= max_slots) return;

    /* Deterministic last-row-wins when multiple batch rows target the same slot: if any later
     * row r2 > r also latches this slot, exit before computing or writing seq_route/trace_out. */
    __shared__ int s_superseded;
    if (threadIdx.x == 0) s_superseded = 0;
    __syncthreads();
    for (long r2 = r + 1 + threadIdx.x; r2 < rows; r2 += kThreads) {
        const int32_t f2 = on[r2];
        if ((f2 & 0xF) == 1 && ((f2 >> 8) & 0xFFF) == slot) {
            atomicOr(&s_superseded, 1);
            break;
        }
    }
    __syncthreads();
    if (s_superseded) return;

    const long hn = (long)hc * n;
    const unsigned short* hp = h + r * hrow;
    const float* mu = rtbl;

    float ss = 0.0f, ss_w = 0.0f;
    for (long j = threadIdx.x; j < hn; j += kThreads) {
        const float d = bf2f(hp[j]) - mu[j];
        ss += d * d;
        if (ood_inv_std) {
            const float wd = d * ood_inv_std[j];
            ss_w += wd * wd;
        }
    }
    __shared__ float s_red[4][kWaves];
    float tot_ss = 0.0f, tot_ss_w = 0.0f, dummy = 0.0f;
    if (ood_inv_std) {
        hc_red3(ss, ss_w, 0.0f, s_red, &tot_ss, &tot_ss_w, &dummy);
    } else {
        tot_ss = hc_red1(ss, s_red[0]);
    }
    const float inv_norm = rsqrtf(tot_ss + 1e-12f);

    const float* bias = rtbl + (long)(1 + n_routes) * hn;
    __shared__ float s_scores[16];
    for (int c = 0; c < n_routes && c < 16; ++c) {
        const float* wc = rtbl + (long)(1 + c) * hn;
        float acc = 0.0f;
        for (long j = threadIdx.x; j < hn; j += kThreads)
            acc += (bf2f(hp[j]) - mu[j]) * wc[j];
        const float tot = hc_red1(acc, s_red[0]);
        if (threadIdx.x == 0) s_scores[c] = bias[c] + tot * inv_norm;
    }

    const bool eval_ood = (ood_rank > 0 && ood_basis != nullptr) || (ood_inv_std != nullptr);
    const bool check_ood = eval_ood && (ood_max_dist > 0.0f);
    float ood_dist = 0.0f;
    if (eval_ood) {
        const float norm_sq = ood_inv_std ? tot_ss_w : tot_ss;
        const float s_ood = ood_norm ? rsqrtf(norm_sq + 1e-12f) : 1.0f;
        const float z_sq = ood_norm ? (norm_sq * s_ood * s_ood) : norm_sq;
        float proj_sq = 0.0f;
        if (ood_basis && ood_rank > 0) {
            int k = 0;
            for (; k + 3 < ood_rank; k += 4) {
                const float* u0 = ood_basis + (long)(k + 0) * hn;
                const float* u1 = ood_basis + (long)(k + 1) * hn;
                const float* u2 = ood_basis + (long)(k + 2) * hn;
                const float* u3 = ood_basis + (long)(k + 3) * hn;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (long j = threadIdx.x; j < hn; j += kThreads) {
                    const float d = bf2f(hp[j]) - mu[j];
                    const float z = (ood_inv_std ? d * ood_inv_std[j] : d) * s_ood;
                    a0 += z * u0[j];
                    a1 += z * u1[j];
                    a2 += z * u2[j];
                    a3 += z * u3[j];
                }
                const float w0 = r4d_wave_sum(a0);
                const float w1 = r4d_wave_sum(a1);
                const float w2 = r4d_wave_sum(a2);
                const float w3 = r4d_wave_sum(a3);
                if ((threadIdx.x % kWave) == 0) {
                    const int wid = threadIdx.x / kWave;
                    s_red[0][wid] = w0; s_red[1][wid] = w1;
                    s_red[2][wid] = w2; s_red[3][wid] = w3;
                }
                __syncthreads();
                if (threadIdx.x == 0) {
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    for (int q = 0; q < kWaves; ++q) {
                        t0 += s_red[0][q]; t1 += s_red[1][q];
                        t2 += s_red[2][q]; t3 += s_red[3][q];
                    }
                    proj_sq += t0 * t0 + t1 * t1 + t2 * t2 + t3 * t3;
                }
                __syncthreads();
            }
            for (; k < ood_rank; ++k) {
                const float* uk = ood_basis + (long)k * hn;
                float acc = 0.0f;
                for (long j = threadIdx.x; j < hn; j += kThreads) {
                    const float d = bf2f(hp[j]) - mu[j];
                    const float z = (ood_inv_std ? d * ood_inv_std[j] : d) * s_ood;
                    acc += z * uk[j];
                }
                const float pk = hc_red1(acc, s_red[0]);
                if (threadIdx.x == 0) proj_sq += pk * pk;
            }
        }
        if (threadIdx.x == 0) ood_dist = sqrtf(fmaxf(0.0f, z_sq - proj_sq));
    } else {
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        int best = -1;
        float best_s = -1e30f, second_s = -1e30f;
        for (int c = 0; c < n_routes && c < 16; ++c) {
            const float sc = s_scores[c];
            if (sc > best_s) { second_s = best_s; best_s = sc; best = c; }
            else if (sc > second_s) { second_s = sc; }
        }
        int abstained = 0;
        const float margin = (n_routes > 1) ? (best_s - second_s) : 0.0f;
        if (n_routes > 1 && margin < min_margin) { best = -1; abstained = 1; }
        if (check_ood && ood_dist > ood_max_dist) { best = -1; abstained = 2; }
        seq_route[slot] = best;
        if (trace_out) {
            float* tr = trace_out + (long)slot * 6;
            tr[0] = (float)best;
            tr[1] = best_s;
            tr[2] = (n_routes > 1) ? second_s : 0.0f;
            tr[3] = margin;
            tr[4] = ood_dist;
            tr[5] = (float)abstained;
        }
    }
}

/* Sequence-latched CAST expert steering (register-cached for n <= 4096). */
__global__ __launch_bounds__(kThreads)
void hc_cast_add_kernel(unsigned short* __restrict__ h,
                        const float* __restrict__ v,
                        const int32_t* __restrict__ on,
                        const int32_t* __restrict__ seq_route,
                        const int32_t* __restrict__ rmap,
                        const float* __restrict__ ecfg,
                        long rows, long n, int hc, long hrow,
                        int n_routes, int n_experts, int max_slots, float scale) {
    const long r = blockIdx.x;
    if (r >= rows) return;
    const int32_t flag = on[r];
    const int phase = flag & 0xF;
    if (phase < 2 || phase > 4) return;
    const int slot = (flag >> 8) & 0xFFF;
    if (slot < 0 || slot >= max_slots) return;
    const int route = seq_route[slot];
    if (route < 0 || route >= n_routes) return;
    const int expert = rmap[route * 3 + (phase - 2)];
    if (expert < 0 || expert >= n_experts) return;

    int mode = 0, is_cos = 0;
    float target = 0.0f;
    if (ecfg) {
        if (ecfg[expert * 4 + 3] == 0.0f) return;
        mode   = (int)ecfg[expert * 4 + 0];
        target = ecfg[expert * 4 + 1];
        is_cos = (int)ecfg[expert * 4 + 2];
    }

    const long s = (long)blockIdx.y;
    const float* vs = v + ((long)expert * hc + s) * n;
    unsigned short* hp = h + r * hrow + s * n;

    if (mode == 0) {
        for (long i = threadIdx.x; i < n; i += kThreads)
            hp[i] = f2bf(bf2f(hp[i]) + scale * vs[i]);
        return;
    }

    __shared__ float s_red[3][kWaves];
    constexpr int kMaxReg = 16;
    if (n <= (long)kMaxReg * kThreads) {
        float hr[kMaxReg];
        int cnt = 0;
        for (long i = threadIdx.x; i < n; i += kThreads, ++cnt) hr[cnt] = bf2f(hp[i]);
        bool modified = false;
        hc_steer_reg<kMaxReg>(hr, cnt, vs, scale, mode, target, is_cos, s_red, &modified);
        if (modified) {
            cnt = 0;
            for (long i = threadIdx.x; i < n; i += kThreads, ++cnt) hp[i] = f2bf(hr[cnt]);
        }
    } else {
        hc_steer_mem(hp, n, vs, scale, mode, target, is_cos, s_red);
    }
}

/* Per-token multi-gate cosine soft-ramp evaluator. */
__global__ __launch_bounds__(kThreads)
void hc_token_gate_eval_kernel(const unsigned short* __restrict__ h,
                               const float* __restrict__ gtbl,
                               const float* __restrict__ gcfg,
                               const int32_t* __restrict__ on,
                               float* __restrict__ row_gates,
                               long rows, long n, int hc, long hrow,
                               int n_gates, long rgrow,
                               int eval_mask, int raw_mode) {
    const long r = (long)blockIdx.x;
    const int g = (int)blockIdx.y;
    if (g >= n_gates || r >= rows) return;
    if (((eval_mask >> g) & 1) == 0) return;

    const int32_t flag = on[r];
    const int phase = flag & 0xF;
    const float* cfg = gcfg + (long)g * 5;
    const int pmask = (int)cfg[4];
    if (phase < 2 || phase > 4) {
        if (threadIdx.x == 0) row_gates[r * rgrow + g] = 0.0f;
        return;
    }
    if (pmask <= 0 || ((pmask >> (phase - 2)) & 1) == 0) {
        if (threadIdx.x == 0) row_gates[r * rgrow + g] = raw_mode ? -1.0f : 0.0f;
        return;
    }

    const long hn = (long)hc * n;
    const unsigned short* hp = h + r * hrow;
    const float* mu = gtbl + (long)g * hn;
    const float* c  = gtbl + (long)(n_gates + g) * hn;

    float ss = 0.0f, dot = 0.0f;
    for (long j = threadIdx.x; j < hn; j += kThreads) {
        const float d = bf2f(hp[j]) - mu[j];
        ss  += d * d;
        dot += d * c[j];
    }
    __shared__ float s_ss[kWaves];
    __shared__ float s_dot[kWaves];
    const float wss  = r4d_wave_sum(ss);
    const float wdot = r4d_wave_sum(dot);
    if ((threadIdx.x % kWave) == 0) {
        const int wid = threadIdx.x / kWave;
        s_ss[wid]  = wss;
        s_dot[wid] = wdot;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot_ss = 0.0f, tot_dot = 0.0f;
        for (int k = 0; k < kWaves; ++k) {
            tot_ss  += s_ss[k];
            tot_dot += s_dot[k];
        }
        const float inv_norm = rsqrtf(tot_ss + 1e-12f);
        const float s      = tot_dot * inv_norm;
        const float tau_lo = cfg[0];
        const float tau_hi = cfg[1];
        const float gscale = cfg[2];
        const float gsign  = cfg[3];
        const float v      = gsign * s;
        float e_t;
        if (tau_hi > tau_lo) {
            const float t = (v - tau_lo) / (tau_hi - tau_lo);
            e_t = fminf(fmaxf(t, 0.0f), 1.0f);
        } else {
            e_t = (v >= tau_lo) ? 1.0f : 0.0f;
        }
        row_gates[r * rgrow + g] = raw_mode ? e_t : (e_t * gscale);
    }
}

/* Rollback-exact card-side rolling-window leaky-PID scan over row_gates. */
__global__ __launch_bounds__(1)
void hc_token_gate_pid_kernel(float* __restrict__ row_gates,
                              const float* __restrict__ pid_cfg,
                              const float* __restrict__ gcfg,
                              const int32_t* __restrict__ on,
                              const int32_t* __restrict__ cu,
                              const int32_t* __restrict__ num_accepted,
                              float* __restrict__ pid_state,
                              long rows, long rgrow, int n_seq,
                              int n_gates, int max_slots, int pid_hist,
                              int eval_mask) {
    const int g = (int)blockIdx.x;
    const int i = (int)blockIdx.y;
    if (g >= n_gates || i >= n_seq || ((eval_mask >> g) & 1) == 0) return;

    const int32_t row0 = cu[i], row1 = cu[i + 1];
    if (row0 < 0 || row0 >= row1 || row0 >= rows) return;
    const int32_t rend = (row1 < rows) ? row1 : (int32_t)rows;
    const int32_t f0 = on[row0], fl = on[rend - 1];
    if ((f0 & 0xF) < 2 && (fl & 0xF) < 2) return;
    const int32_t active_flag = ((f0 & 0xF) >= 2) ? f0 : fl;
    if ((active_flag & 0xF) > 4) return;
    const int32_t slot = (active_flag >> 8) & 0xFFF;
    if (slot < 0 || slot >= max_slots) return;

    const int32_t n_acc = num_accepted ? num_accepted[i] : 1;
    int32_t prev_idx = n_acc - 1;
    if (prev_idx < 0) prev_idx = 0;
    if (prev_idx >= pid_hist) prev_idx = pid_hist - 1;
    float* hist = pid_state + (((long)slot * n_gates + g) * pid_hist) * 2;
    float I_prev = hist[prev_idx * 2 + 0];
    float e_prev = hist[prev_idx * 2 + 1];

    const float kp = pid_cfg[g * 5 + 0], ki = pid_cfg[g * 5 + 1], kd = pid_cfg[g * 5 + 2];
    const float gamma = pid_cfg[g * 5 + 3], i_max = pid_cfg[g * 5 + 4];
    const float gscale = gcfg[g * 5 + 2];
    const int32_t q_len = rend - row0;
    const bool is_prefill_chunk = ((f0 & 0x20) != 0) || ((fl & 0x20) != 0) ||
                                  ((f0 & 0xF) < 2) || (q_len > pid_hist);

    for (int32_t j = 0; j < q_len; ++j) {
        const int32_t r = row0 + j;
        const int32_t flg = on[r];
        if (flg & 0x10) { I_prev = 0.0f; e_prev = 0.0f; }
        const int32_t ph = flg & 0xF;
        float* cell = row_gates + (long)r * rgrow + g;
        const float e_t = *cell;
        if (ph < 2 || ph > 4 || e_t < 0.0f) {
            *cell = 0.0f;
            if (!is_prefill_chunk && j < pid_hist) {
                hist[j * 2 + 0] = I_prev;
                hist[j * 2 + 1] = e_prev;
            }
            continue;
        }
        const float u_t = kp * e_t + ki * I_prev + kd * (e_t - e_prev);
        const float I_next = fminf(fmaxf(gamma * I_prev + e_t, 0.0f), i_max);
        const float alpha = fminf(fmaxf(u_t, 0.0f), 1.0f) * gscale;
        *cell = alpha;
        I_prev = I_next;
        e_prev = e_t;
        if (!is_prefill_chunk && j < pid_hist) {
            hist[j * 2 + 0] = I_next;
            hist[j * 2 + 1] = e_t;
        }
    }
    if (is_prefill_chunk) {
        hist[0] = I_prev;
        hist[1] = e_prev;
    }
}

/* Per-token multi-gate steering (register-cached for n <= 4096). */
__global__ __launch_bounds__(kThreads)
void hc_token_gate_add_kernel(unsigned short* __restrict__ h,
                              const float* __restrict__ v,
                              const float* __restrict__ row_gates,
                              const float* __restrict__ gsteer,
                              long rows, long n, int hc, long hrow,
                              int n_gates, long rgrow, float scale, int gate_mask) {
    const long r = (long)blockIdx.x;
    if (r >= rows) return;
    const float* rg = row_gates + r * rgrow;
    float alpha[RAD_CONTROL_VECTOR_MAX_TOKEN_GATES];
    bool any = false, all_mode0 = true;
    #pragma unroll
    for (int g = 0; g < RAD_CONTROL_VECTOR_MAX_TOKEN_GATES; ++g) {
        const bool active = (g < n_gates) && (((gate_mask >> g) & 1) != 0) &&
                            (!gsteer || gsteer[g * 4 + 0] != 0.0f);
        const float ag = active ? rg[g] : 0.0f;
        alpha[g] = ag;
        if (ag != 0.0f) {
            any = true;
            if (gsteer && (int)gsteer[g * 4 + 1] != 0) all_mode0 = false;
        }
    }
    if (!any) return;

    const long s = (long)blockIdx.y;
    unsigned short* hp = h + r * hrow + s * n;
    if (all_mode0) {
        for (long i = threadIdx.x; i < n; i += kThreads) {
            float delta = 0.0f;
            #pragma unroll
            for (int g = 0; g < RAD_CONTROL_VECTOR_MAX_TOKEN_GATES; ++g) {
                if (g < n_gates && alpha[g] != 0.0f)
                    delta += alpha[g] * v[((long)g * hc + s) * n + i];
            }
            hp[i] = f2bf(bf2f(hp[i]) + scale * delta);
        }
        return;
    }

    __shared__ float s_red[3][kWaves];
    constexpr int kMaxReg = 16;
    if (n <= (long)kMaxReg * kThreads) {
        float hr[kMaxReg];
        int cnt = 0;
        for (long i = threadIdx.x; i < n; i += kThreads, ++cnt) hr[cnt] = bf2f(hp[i]);
        bool modified = false;
        for (int g = 0; g < n_gates; ++g) {
            if (alpha[g] == 0.0f) continue;
            const int mode     = gsteer ? (int)gsteer[g * 4 + 1] : 0;
            const float target = gsteer ? gsteer[g * 4 + 2] : 0.0f;
            const int is_cos   = gsteer ? (int)gsteer[g * 4 + 3] : 0;
            const float* vg    = v + ((long)g * hc + s) * n;
            hc_steer_reg<kMaxReg>(hr, cnt, vg, scale * alpha[g], mode, target, is_cos, s_red,
                                  &modified);
        }
        if (modified) {
            cnt = 0;
            for (long i = threadIdx.x; i < n; i += kThreads, ++cnt) hp[i] = f2bf(hr[cnt]);
        }
    } else {
        for (int g = 0; g < n_gates; ++g) {
            if (alpha[g] == 0.0f) continue;
            const int mode     = gsteer ? (int)gsteer[g * 4 + 1] : 0;
            const float target = gsteer ? gsteer[g * 4 + 2] : 0.0f;
            const int is_cos   = gsteer ? (int)gsteer[g * 4 + 3] : 0;
            const float* vg    = v + ((long)g * hc + s) * n;
            hc_steer_mem(hp, n, vg, scale * alpha[g], mode, target, is_cos, s_red);
        }
    }
}

/* Fused CAST sequence-latched and per-token multi-gate steering on shared layers. */
__global__ __launch_bounds__(kThreads)
void hc_cast_tgate_add_kernel(unsigned short* __restrict__ h,
                              const float* __restrict__ v,
                              const int32_t* __restrict__ on,
                              const int32_t* __restrict__ seq_route,
                              const int32_t* __restrict__ rmap,
                              const float* __restrict__ tv,
                              const float* __restrict__ row_gates,
                              const float* __restrict__ ecfg,
                              const float* __restrict__ gsteer,
                              long rows, long n, int hc, long hrow,
                              int n_routes, int n_experts, int max_slots,
                              int n_gates, long rgrow,
                              float scale, float tscale, int gate_mask) {
    const long r = blockIdx.x;
    if (r >= rows) return;

    int expert = -1;
    if (scale != 0.0f) {
        const int32_t flag = on[r];
        const int phase = flag & 0xF;
        const int slot = (flag >> 8) & 0xFFF;
        if (phase >= 2 && phase <= 4 && slot >= 0 && slot < max_slots) {
            const int route = seq_route[slot];
            if (route >= 0 && route < n_routes) {
                const int cand = rmap[route * 3 + (phase - 2)];
                if (cand >= 0 && cand < n_experts && (!ecfg || ecfg[cand * 4 + 3] != 0.0f))
                    expert = cand;
            }
        }
    }

    float alpha[RAD_CONTROL_VECTOR_MAX_TOKEN_GATES];
    bool any_tg = false;
    if (tscale != 0.0f) {
        const float* rg = row_gates + r * rgrow;
        for (int g = 0; g < n_gates; ++g) {
            const bool active = (((gate_mask >> g) & 1) != 0) && (!gsteer || gsteer[g * 4 + 0] != 0.0f);
            const float ag = active ? rg[g] : 0.0f;
            alpha[g] = ag;
            if (ag != 0.0f) any_tg = true;
        }
    }
    if (expert < 0 && !any_tg) return;

    const long s = (long)blockIdx.y;
    unsigned short* hp = h + r * hrow + s * n;
    __shared__ float s_red[3][kWaves];
    constexpr int kMaxReg = 16;

    if (n <= (long)kMaxReg * kThreads) {
        float hr[kMaxReg];
        int cnt = 0;
        for (long i = threadIdx.x; i < n; i += kThreads, ++cnt) hr[cnt] = bf2f(hp[i]);
        bool modified = false;
        if (expert >= 0) {
            const int mode     = ecfg ? (int)ecfg[expert * 4 + 0] : 0;
            const float target = ecfg ? ecfg[expert * 4 + 1] : 0.0f;
            const int is_cos   = ecfg ? (int)ecfg[expert * 4 + 2] : 0;
            const float* vs    = v + ((long)expert * hc + s) * n;
            hc_steer_reg<kMaxReg>(hr, cnt, vs, scale, mode, target, is_cos, s_red, &modified);
        }
        if (any_tg) {
            for (int g = 0; g < n_gates; ++g) {
                if (alpha[g] == 0.0f) continue;
                const int mode     = gsteer ? (int)gsteer[g * 4 + 1] : 0;
                const float target = gsteer ? gsteer[g * 4 + 2] : 0.0f;
                const int is_cos   = gsteer ? (int)gsteer[g * 4 + 3] : 0;
                const float* vg    = tv + ((long)g * hc + s) * n;
                hc_steer_reg<kMaxReg>(hr, cnt, vg, tscale * alpha[g], mode, target, is_cos, s_red,
                                      &modified);
            }
        }
        if (modified) {
            cnt = 0;
            for (long i = threadIdx.x; i < n; i += kThreads, ++cnt) hp[i] = f2bf(hr[cnt]);
        }
    } else {
        if (expert >= 0) {
            const int mode     = ecfg ? (int)ecfg[expert * 4 + 0] : 0;
            const float target = ecfg ? ecfg[expert * 4 + 1] : 0.0f;
            const int is_cos   = ecfg ? (int)ecfg[expert * 4 + 2] : 0;
            const float* vs    = v + ((long)expert * hc + s) * n;
            hc_steer_mem(hp, n, vs, scale, mode, target, is_cos, s_red);
        }
        if (any_tg) {
            for (int g = 0; g < n_gates; ++g) {
                if (alpha[g] == 0.0f) continue;
                const int mode     = gsteer ? (int)gsteer[g * 4 + 1] : 0;
                const float target = gsteer ? gsteer[g * 4 + 2] : 0.0f;
                const int is_cos   = gsteer ? (int)gsteer[g * 4 + 3] : 0;
                const float* vg    = tv + ((long)g * hc + s) * n;
                hc_steer_mem(hp, n, vg, tscale * alpha[g], mode, target, is_cos, s_red);
            }
        }
    }
}

/* ============================================================== mtp_enter
 *
 * The multi-token-prediction head's entry. It lives here because it has hc_read's shape: a wide
 * stream, a grouped norm over it, and a matvec whose weight dominates traffic.
 *
 *     ne[j]    = e[j] * rsqrt(mean(e^2) + eps) * (w_e[j] + wadd)
 *     fe[i]    = fc_e[i] . ne
 *     nh[k][j] = h[k*n+j] * rs[k] * (w_h[k*n+j] + wadd)          rs[k] over sub-stream k
 *     x[k*n+i] = fc_h[i] . nh[k] + fe[i]                         for each of the hc sub-streams
 *
 * fc_h[i] is read once and used hc times. The two square matrices are 13.1 MB here and the
 * arithmetic is negligible, so a workgroup owns kMtpOutTB output channels, stages `nh` and `ne` in
 * LDS, and walks each weight row once with hc accumulators live (hc separate dots would read fc_h
 * hc times).
 *
 * Every workgroup recomputes the norms: 25 KB of `h` and `e` against its 327 KB of weights,
 * cheaper than a second launch and a scratch buffer for five scalars. */
constexpr int kMtpOutTB = 32;    // output channels a workgroup owns: 80 blocks at n = 2560
/* From this many rows the tiled form is used: at one row the per-row kernel reads the weight once
 * and is the floor; from two rows the tiled form is never worse per step and up to 2.7x faster per
 * call. */
[[maybe_unused]] constexpr long kMtpTileMinRows = 2;
/* `nh` + `ne` in LDS, in elements: 64 KiB less the staging slots and reduction planes. */
constexpr long kMtpLdsMaxN = 28672;

/* One pass over a weight row with hc accumulators live, staged through LDS as in wave_dot_lds to
 * keep the summation order (lane L sums j = L, L+32, ...). */
template <int kU>
__device__ __forceinline__ void wave_dot_hc(const unsigned short* __restrict__ sv, long svstride,
                                            int hc, const unsigned short* __restrict__ wr, long n,
                                            int lane, unsigned short* stage, float* acc) {
    constexpr long kPer = kWave * 8;
    long j = 0;
    if (((uintptr_t)wr & 15u) == 0u && (n % 8) == 0) {
        if (kU > 1) {
            for (; j + kPer * kU <= n; j += kPer * kU) {
                uint4 v[kU > 1 ? kU : 1];
#pragma unroll
                for (int u = 0; u < kU; ++u)
                    v[u] = *(const uint4*)(wr + j + (long)u * kPer + lane * 8);
#pragma unroll
                for (int u = 0; u < kU; ++u) {
                    *(uint4*)(stage + lane * 8) = v[u];
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const int  jj = lane + t * kWave;
                        const long jg = j + (long)u * kPer + jj;
                        const float wv = bf2f(stage[jj]);
                        for (int c = 0; c < hc; ++c)
                            acc[c] += bf2f(sv[(long)c * svstride + jg]) * wv;
                    }
                }
            }
        }
        for (; j + kPer <= n; j += kPer) {
            *(uint4*)(stage + lane * 8) = *(const uint4*)(wr + j + lane * 8);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int  jj = lane + t * kWave;
                const long jg = j + jj;
                const float wv = bf2f(stage[jj]);
                for (int c = 0; c < hc; ++c)
                    acc[c] += bf2f(sv[(long)c * svstride + jg]) * wv;
            }
        }
    }
    for (long i = j + lane; i < n; i += kWave) {
        const float wv = bf2f(wr[i]);
        for (int c = 0; c < hc; ++c) acc[c] += bf2f(sv[(long)c * svstride + i]) * wv;
    }
}

/* Both weight rows of one output channel in one pass, over `nh` and `ne` held transposed per
 * 256-element chunk as in wave_dot_swz: a lane's eight elements are one ds_load_b128 per stream,
 * and each weight row arrives transposed by global_load_tr_b128. The fc_h row feeds the hc stream
 * accumulators, the fc_e row feeds `ae`; all 2*kU loads of an iteration issue before the first is
 * read.
 *
 * The plain-layout pair (wave_dot_hc, wave_dot_lds) uses conflicting strided 16-bit LDS reads and
 * an accumulator array indexed by runtime `hc` (private memory). Here a chunk is hc + 1
 * conflict-free loads and the accumulators are unrolled over kHcMax with a guard, so they stay in
 * registers. Bit-identical to that pair: each accumulator's summation order is unchanged. */
template <int kU>
__device__ __forceinline__ void wave_dot_mtp_swz(const unsigned short* __restrict__ snh,
                                                 const unsigned short* __restrict__ sne,
                                                 const unsigned short* __restrict__ wh_row,
                                                 const unsigned short* __restrict__ we_row,
                                                 long n, int hc, int lane, float* acc, float& ae) {
    constexpr long kPer = kWave * 8;
    const long woff = 8 * (long)(lane / 8) + 32 * (long)(lane % 8);
    auto chunk = [&](long jc, const uint4& vh, const uint4& ve) {
        const unsigned short* wp = (const unsigned short*)&vh;
#pragma unroll
        for (int c = 0; c < kHcMax; ++c) {
            if (c < hc) {
                const uint4 g = *(const uint4*)(snh + (long)c * n + jc);
                const unsigned short* gp = (const unsigned short*)&g;
#pragma unroll
                for (int t = 0; t < 8; ++t) acc[c] += bf2f(gp[t]) * bf2f(wp[t]);
            }
        }
        const uint4 g = *(const uint4*)(sne + jc);
        const unsigned short* gp = (const unsigned short*)&g;
        const unsigned short* ep = (const unsigned short*)&ve;
#pragma unroll
        for (int t = 0; t < 8; ++t) ae += bf2f(gp[t]) * bf2f(ep[t]);
    };
    long j = 0;
    for (; j + kPer * kU <= n; j += kPer * kU) {
        uint4 vh[kU], ve[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            vh[u] = __builtin_bit_cast(uint4, load_tr_b128(wh_row + j + (long)u * kPer + woff));
            ve[u] = __builtin_bit_cast(uint4, load_tr_b128(we_row + j + (long)u * kPer + woff));
        }
#pragma unroll
        for (int u = 0; u < kU; ++u) chunk(j + (long)u * kPer + lane * 8, vh[u], ve[u]);
    }
    for (; j + kPer <= n; j += kPer) {
        const uint4 vh = __builtin_bit_cast(uint4, load_tr_b128(wh_row + j + woff));
        const uint4 ve = __builtin_bit_cast(uint4, load_tr_b128(we_row + j + woff));
        chunk(j + lane * 8, vh, ve);
    }
}

__global__ __launch_bounds__(kThreads)
void mtp_enter_kernel(const unsigned short* __restrict__ h, const unsigned short* __restrict__ e,
                      const float* __restrict__ wh, const float* __restrict__ we,
                      const unsigned short* __restrict__ fch,
                      const unsigned short* __restrict__ fce,
                      unsigned short* __restrict__ x,
                      long rows, long n, int hc, int flat, float eps, float wadd,
                      long hrow, long erow, long xrow) {
    extern __shared__ unsigned short sM[];        /* [hc * n] nh, then [n] ne */
    __shared__ float s_part[kWaves][kHcMax];
    __shared__ float s_pe[kWaves];
    __shared__ float s_scale[kHcMax];
    __shared__ float s_rse;
    __shared__ unsigned short s_stage[kWaves][kWave * 8];

    const long r = blockIdx.x;
    if (r >= rows) return;
    const long HN = (long)hc * n;
    unsigned short* s_nh = sM;
    unsigned short* s_ne = sM + HN;

    const unsigned short* hp = h + r * hrow;
    const unsigned short* ep = e + r * erow;
    unsigned short*       xp = x + r * xrow;

    const int tid  = (int)threadIdx.x;
    const int wave = tid / kWave;
    const int lane = tid % kWave;

    /* ---- sums of squares: one partial per sub-stream plus the embedding's, in one pass. The
     * `flat` norm adds the same partials together. */
    float part[kHcMax];
#pragma unroll
    for (int c = 0; c < kHcMax; ++c) part[c] = 0.0f;
    float pe = 0.0f;
    /* kSsIter iterations' loads issue before the first is summed, so a thread's ten iterations
     * wait out two load latencies instead of ten. Same elements, same order. */
    constexpr int kSsIter = 5;
    long i = tid;
    for (; i + (long)(kSsIter - 1) * kThreads < n; i += (long)kSsIter * kThreads) {
        uint32_t ev[kSsIter], hv[kSsIter][kHcMax];
#pragma unroll
        for (int q = 0; q < kSsIter; ++q) {
            const long iq = i + (long)q * kThreads;
            ev[q] = bfw(ep + iq);
#pragma unroll
            for (int c = 0; c < kHcMax; ++c)
                if (c < hc) hv[q][c] = bfw(hp + (long)c * n + iq);
        }
#pragma unroll
        for (int q = 0; q < kSsIter; ++q) {
            const float evf = bfw_f(ev[q]);
            pe += evf * evf;
#pragma unroll
            for (int c = 0; c < kHcMax; ++c)
                if (c < hc) { const float v = bfw_f(hv[q][c]); part[c] += v * v; }
        }
    }
    for (; i < n; i += kThreads) {
        const float ev = bf2f(ep[i]);
        pe += ev * ev;
        for (int c = 0; c < hc; ++c) {
            const float v = bf2f(hp[(long)c * n + i]);
            part[c] += v * v;
        }
    }
    for (int c = 0; c < hc; ++c) part[c] = wave_sum(part[c]);
    pe = wave_sum(pe);
    if (lane == 0) {
        for (int c = 0; c < hc; ++c) s_part[wave][c] = part[c];
        s_pe[wave] = pe;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int c = 0; c < hc; ++c) {
            float v = 0.0f;
            for (int w = 0; w < kWaves; ++w) v += s_part[w][c];
            s_scale[c] = v;
            tot += v;
        }
        if (flat) {
            const float sc = 1.0f / sqrtf(tot / (float)HN + eps);
            for (int c = 0; c < hc; ++c) s_scale[c] = sc;
        } else {
            for (int c = 0; c < hc; ++c)
                s_scale[c] = 1.0f / sqrtf(s_scale[c] / (float)n + eps);
        }
        float ve = 0.0f;
        for (int w = 0; w < kWaves; ++w) ve += s_pe[w];
        s_rse = 1.0f / sqrtf(ve / (float)n + eps);
    }
    __syncthreads();

    /* Transposed layout when the shape allows (as in hc_read_a): every 256-element chunk inside
     * one stream and every weight row 16-byte aligned. Otherwise the plain layout; both write the
     * same values. */
    constexpr long kPer = kWave * 8;
    const bool swz = (n % kPer == 0) && (((uintptr_t)fch & 15u) == 0u)
                  && (((uintptr_t)fce & 15u) == 0u);

    /* ---- the normed vectors, staged bf16, so one pass over each weight row suffices. */
    {
        const float rse = s_rse;
        if (swz) {
            /* A thread owns one (chunk, lane) group: logical elements lane + 32t of its chunk,
             * written as one 16-byte store at physical lane * 8 (see wave_dot_swz). */
            const int lane8 = tid & (kWave - 1);
            for (int c = -1; c < hc; ++c) {
                const unsigned short* src = c < 0 ? ep : hp + (long)c * n;
                const float* wv = c < 0 ? we : wh + (long)c * n;
                const float sc  = c < 0 ? rse : s_scale[c];
                unsigned short* dst = c < 0 ? s_ne : s_nh + (long)c * n;
                for (long base = 0; base < n; base += (long)kThreads * 8) {
                    const long q = base + (long)tid * 8;
                    if (q >= n) break;
                    const long ch = q & ~(kPer - 1);
                    float out[8];
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const long li = ch + lane8 + (long)t * kWave;
                        out[t] = bfw_f(bfw(src + li)) * sc * (wv[li] + wadd);
                    }
                    *(uint4*)(dst + q) = f2bf8(out);
                }
            }
        } else {
            for (long i = tid; i < n; i += kThreads)
                s_ne[i] = f2bf(bf2f(ep[i]) * rse * (we[i] + wadd));
            for (int c = 0; c < hc; ++c) {
                const float sc  = s_scale[c];
                const long  base = (long)c * n;
                for (long i = tid; i < n; i += kThreads)
                    s_nh[base + i] = f2bf(bf2f(hp[base + i]) * sc * (wh[base + i] + wadd));
            }
        }
    }
    __syncthreads();

    /* ---- this workgroup's output channels: one weight row read, hc + 1 dots from it. */
    const long i0 = (long)blockIdx.y * kMtpOutTB;
    for (int t = wave; t < kMtpOutTB; t += kWaves) {
        const long i = i0 + t;
        if (i >= n) break;
        float acc[kHcMax];
#pragma unroll
        for (int c = 0; c < kHcMax; ++c) acc[c] = 0.0f;
        float ae = 0.0f;
        if (swz) {
            wave_dot_mtp_swz<kDotU>(s_nh, s_ne, fch + i * n, fce + i * n, n, hc, lane, acc, ae);
        } else {
            wave_dot_hc<kDotU>(s_nh, n, hc, fch + i * n, n, lane, s_stage[wave], acc);
            ae = wave_dot_lds<kDotU>(s_ne, fce + i * n, n, lane, s_stage[wave]);
        }
        ae = wave_sum(ae);
        for (int c = 0; c < hc; ++c) {
            const float v = wave_sum(acc[c]);
            if (lane == 0) xp[(long)c * n + i] = f2bf(v + ae);
        }
    }
}

/* Kernel A's static LDS beside N (reduction planes and staging slots). N's dynamic allocation must
 * fit in the rest of 64 KiB, so the launcher bounds hc * n with this; the kernel asserts it. */
constexpr long kHcReadAStaticLds = (long)(kWaves * kHcMax + kHcMax) * (long)sizeof(float)
                                 + (long)kWaves * kWave * 8 * (long)sizeof(unsigned short);

/* ============================================================== hc_read, kernel A
 *
 * The grouped norm, then `d = silu(W_down @ N / hc)` for this workgroup's `ta` columns. One
 * workgroup also produces the hc inject gains and publishes the per-stream norm scales for kernel
 * B, which reads only its own 128 channels of `h` and so cannot recompute them.
 *
 * LDS holds N as bf16 (HN * 2 bytes, 20 KiB here), so the columns share one pass over `h` and one
 * grouped reduction. It is transposed per 256-element chunk; see wave_dot_swz. */
/* Waves per SIMD: nine for the E4M3 dot, as tuned. Unconstrained, LLVM 24 builds it at 120 VGPRs
 * for twelve waves, 11-20% slower at the 4-7 rows of a speculative decode step. The bf16 form keeps
 * the full range; pinning it would change its code.
 *
 * HCP and PER, when nonzero, are hc and n / kThreads known at compile time (4 and 10 at
 * Flash-Next's shape). Thread t's elements of `h` are then t + e * kThreads for e < HCP * PER, the
 * stream being e / PER, so every one of them and of the norm weight can be loaded before the first
 * is used: one round trip from the cache instead of one per stream for the sums of squares and
 * again for N. Those ten-odd dependent latencies, not bytes, set the kernel's time at decode. The
 * sums and N take the same values in the same order, so the output is bit-identical to the loops
 * below. */
template <bool F8, int HCP = 0, int PER = 0, bool WR = false>
__device__ __forceinline__ void hc_read_a_body(const unsigned short* __restrict__ h, const float* __restrict__ w,
                      const void* __restrict__ downv, long dld,
                      const unsigned short* __restrict__ injw,
                      unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                      float* __restrict__ scaleout,
                      long rows, long n, int hc, long lr, long ta, long hrow, long irow,
                      float eps, float wadd, unsigned bx, unsigned by,
                      unsigned xpub,
                      const unsigned short* yv = nullptr, const unsigned short* injp = nullptr,
                      unsigned short* hw = nullptr, long yrow = 0, long iprow = 0) {
    /* 16-byte aligned, for the 16-byte LDS reads of the dots. The dynamic region starts
     * after the kernel's static LDS, which in hc_read_fused_kernel is not a multiple of 16; a
     * misaligned base makes the fused form's A blocks three times slower at four rows. */
    extern __shared__ __attribute__((aligned(16))) unsigned short sN[];   /* [hc * n], transposed per 256-element chunk */
    __shared__ float s_part[kWaves][kHcMax];
    __shared__ float s_scale[kHcMax];
    /* One 256-entry staging slot per wave (4 KiB); no barrier, a wave uses only its own. */
    __shared__ unsigned short s_stage[kWaves][kWave * 8];
    static_assert(sizeof(s_part) + sizeof(s_scale) + sizeof(s_stage) == kHcReadAStaticLds,
                  "the launcher sizes N's allocation against this kernel's static LDS");

    constexpr long kPer = kWave * 8;

    const long r  = by;
    if (r >= rows) return;
    const long HN = (long)hc * n;
    /* The inject gains get a block of their own for load balance. With ta = kWaves every wave does
     * one dot over HN; adding the gains to a column-owning block would give its waves a second
     * one, and that slowest block would set the kernel's duration. So the grid is one wider and
     * the last block owns no columns. */
    const bool pub = (bx == xpub);
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const unsigned short* hp = h + r * hrow;
    const unsigned short* __restrict__ down = (const unsigned short*)downv;

    /* The transposed layout follows from the shape: the chunk must sit inside one sub-stream
     * (n % 256) and every 16-byte group be aligned in LDS and in `h`; otherwise the plain layout,
     * with the same N. The E4M3 dot reads N in natural order, so only the bf16 form transposes. */
    const bool swz = !F8 && (n % kPer == 0) && (((uintptr_t)hp   & 15u) == 0u)
                  && (((uintptr_t)down & 15u) == 0u)
                  && (!injw || ((uintptr_t)injw & 15u) == 0u);

    /* ---- sums of squares, one stream at a time, straight from `h`. One stream at a time keeps
     * the accumulator a scalar; an array indexed by runtime `hc` would live in scratch.
     *
     * This prologue is latency-bound, not traffic-bound: 20 KiB against the block's 320 KiB of
     * W_down, yet 6.7 of the kernel's 18.7 us at the decode grid, because ten dependent iterations
     * wait on loads with nothing else resident. Issuing kPreSs iterations' loads first turns eight
     * serial latencies into one, bit-identically. Wider loads (these bytes are served from the
     * 64 MB last-level cache, not DRAM), reading `h` once instead of twice, and deeper prefetch
     * were all measured as no gain. */
    if constexpr (HCP > 0 && WR) {
        /* hc_write_read, preloaded: the WR prologue below with every load of h, y and the gain
         * issued at once. Same expressions in the same per-thread order, so bit-identical to it. */
        static_assert(F8, "only the E4M3 dot reads N in natural order");
        constexpr int kE = HCP * PER;
        if (tid < HCP) s_scale[tid] = bf2f(injp[r * iprow + tid]);
        const unsigned short* yp = yv + r * yrow;
        unsigned short* hs = hw + r * HN;
        uint32_t hv[kE], yw[PER];
        float    wv[kE];
#pragma unroll
        for (int p = 0; p < PER; ++p) yw[p] = bfw(yp + tid + (long)p * kThreads);
#pragma unroll
        for (int e = 0; e < kE; ++e) {
            hv[e] = bfw(hp + tid + (long)e * kThreads);
            wv[e] = w[tid + (long)e * kThreads];
        }
        __syncthreads();
        float g[HCP];
#pragma unroll
        for (int c = 0; c < HCP; ++c) g[c] = s_scale[c];
#pragma unroll
        for (int c = 0; c < HCP; ++c) {
            float acc = 0.0f;
#pragma unroll
            for (int p = 0; p < PER; ++p) {
                const int e = c * PER + p;
                const unsigned short hb = f2bf(bfw_f(hv[e]) + g[c] * bfw_f(yw[p]));
                hv[e] = hb;
                if (pub) hs[tid + (long)e * kThreads] = hb;
                const float v = bf2f(hb);
                acc += v * v;
            }
            acc = wave_sum(acc);
            if (lane == 0) s_part[wave][c] = acc;
        }
        __syncthreads();
        if (tid < HCP) {
            float ss = 0.0f;
            for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
            s_scale[tid] = __frsqrt_rn(ss / (float)n + eps);
            if (pub && scaleout) scaleout[r * kHcMax + tid] = s_scale[tid];
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < HCP; ++c) {
            const float sc = s_scale[c];
#pragma unroll
            for (int p = 0; p < PER; ++p) {
                const int e = c * PER + p;
                sN[tid + (long)e * kThreads] = f2bf(bf2f((unsigned short)hv[e]) * sc * (wv[e] + wadd));
            }
        }
        __syncthreads();
    } else if constexpr (HCP > 0) {
        /* The preloaded form (see the kernel's note): N stays the natural-order E4M3 layout. */
        static_assert(F8, "only the E4M3 dot reads N in natural order");
        constexpr int kE = HCP * PER;
        uint32_t hv[kE];
        float    wv[kE];
#pragma unroll
        for (int e = 0; e < kE; ++e) {
            hv[e] = bfw(hp + tid + (long)e * kThreads);
            wv[e] = w[tid + (long)e * kThreads];
        }
#pragma unroll
        for (int c = 0; c < HCP; ++c) {
            float acc = 0.0f;
#pragma unroll
            for (int p = 0; p < PER; ++p) { const float v = bfw_f(hv[c * PER + p]); acc += v * v; }
            acc = wave_sum(acc);
            if (lane == 0) s_part[wave][c] = acc;
        }
        __syncthreads();
        if (tid < HCP) {
            float ss = 0.0f;
            for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
            s_scale[tid] = __frsqrt_rn(ss / (float)n + eps);
            if (pub && scaleout) scaleout[r * kHcMax + tid] = s_scale[tid];
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < HCP; ++c) {
            const float sc = s_scale[c];
#pragma unroll
            for (int p = 0; p < PER; ++p) {
                const int e = c * PER + p;
                sN[tid + (long)e * kThreads] = f2bf(bfw_f(hv[e]) * sc * (wv[e] + wadd));
            }
        }
        __syncthreads();
    } else if constexpr (WR) {
    /* hc_write_read: the previous connection's write, h' = h + inj_prev * y rounded as
     * hc_write_kernel rounds it, staged in sN; the sums of squares come from h' in the plain
     * prologue's per-thread order and N from sN in place, so N is bit-identical to a separate write
     * and read. `h` is only read in this grid: the publishing block also stores h' to `hw` (the
     * read's `u` scratch), and kernel B, whose blocks partition the stream, reads h' there and
     * writes it to `h`. The gains borrow s_scale, rewritten only after a barrier. */
    if (tid < hc) s_scale[tid] = bf2f(injp[r * iprow + tid]);
    __syncthreads();
    const unsigned short* yp = yv + r * yrow;
    unsigned short* hs = hw + r * HN;
    constexpr int kPreW = 8;
    for (int c = 0; c < hc; ++c) {
        const long  cb = (long)c * n;
        const float gc = s_scale[c];
        float acc = 0.0f;
        long  i = tid;
        for (; i + (long)(kPreW - 1) * kThreads < n; i += (long)kPreW * kThreads) {
            uint32_t hv[kPreW], yw[kPreW];
#pragma unroll
            for (int p = 0; p < kPreW; ++p) {
                hv[p] = bfw(hp + cb + i + (long)p * kThreads);
                yw[p] = bfw(yp + i + (long)p * kThreads);
            }
#pragma unroll
            for (int p = 0; p < kPreW; ++p) {
                const unsigned short hb = f2bf(bfw_f(hv[p]) + gc * bfw_f(yw[p]));
                sN[cb + i + (long)p * kThreads] = hb;
                if (pub) hs[cb + i + (long)p * kThreads] = hb;
                const float v = bf2f(hb);
                acc += v * v;
            }
        }
        for (; i < n; i += kThreads) {
            const unsigned short hb = f2bf(bf2f(hp[cb + i]) + gc * bf2f(yp[i]));
            sN[cb + i] = hb;
            if (pub) hs[cb + i] = hb;
            const float v = bf2f(hb);
            acc += v * v;
        }
        acc = wave_sum(acc);
        if (lane == 0) s_part[wave][c] = acc;
    }
    __syncthreads();
    if (tid < hc) {
        float ss = 0.0f;
        for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
        s_scale[tid] = __frsqrt_rn(ss / (float)n + eps);
        if (pub && scaleout) scaleout[r * kHcMax + tid] = s_scale[tid];
    }
    __syncthreads();
    /* N in place: transposed per 256-element chunk when `swz` holds for bf16, natural order
     * otherwise. In the swizzled path, each iteration covers disjoint 256-element chunks and the
     * LDS barrier separates every lane's natural-order reads from the swizzled 16-byte stores. */
    for (int c = 0; c < hc; ++c) {
        const long  cb = (long)c * n;
        const float sc = s_scale[c];
        if (swz) {
            for (long base = 0; base < n; base += (long)kThreads * 8) {
                const long q = base + (long)tid * 8;
                uint4 packed = make_uint4(0u, 0u, 0u, 0u);
                if (q < n) {
                    const long ch = cb + (q & ~(kPer - 1));
                    float out[8];
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const long li = ch + lane + (long)t * kWave;
                        out[t] = bf2f(sN[li]) * sc * (w[li] + wadd);
                    }
                    packed = f2bf8(out);
                }
                hc_lds_barrier();
                if (q < n) *(uint4*)(sN + cb + q) = packed;
            }
        } else {
            long i = tid;
            for (; i + (long)(kPreW - 1) * kThreads < n; i += (long)kPreW * kThreads) {
                float wv[kPreW];
#pragma unroll
                for (int p = 0; p < kPreW; ++p) wv[p] = w[cb + i + (long)p * kThreads];
#pragma unroll
                for (int p = 0; p < kPreW; ++p) {
                    const long e = cb + i + (long)p * kThreads;
                    sN[e] = f2bf(bf2f(sN[e]) * sc * (wv[p] + wadd));
                }
            }
            for (; i < n; i += kThreads)
                sN[cb + i] = f2bf(bf2f(sN[cb + i]) * sc * (w[cb + i] + wadd));
        }
    }
    __syncthreads();
    } else {
    constexpr int kPreSs = 8;      // n / kThreads is 10 a stream at this shape, and 12 spills
    for (int c = 0; c < hc; ++c) {
        const long cb = (long)c * n;
        float acc = 0.0f;
        long  i = tid;
        for (; i + (long)(kPreSs - 1) * kThreads < n; i += (long)kPreSs * kThreads) {
            uint32_t hv[kPreSs];
#pragma unroll
            for (int p = 0; p < kPreSs; ++p) hv[p] = bfw(hp + cb + i + (long)p * kThreads);
#pragma unroll
            for (int p = 0; p < kPreSs; ++p) { const float v = bfw_f(hv[p]); acc += v * v; }
        }
        for (; i < n; i += kThreads) { const float v = bf2f(hp[cb + i]); acc += v * v; }
        acc = wave_sum(acc);
        if (lane == 0) s_part[wave][c] = acc;
    }
    __syncthreads();
    if (tid < hc) {
        float ss = 0.0f;
        for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
        s_scale[tid] = __frsqrt_rn(ss / (float)n + eps);
        /* One workgroup publishes; the others compute the identical value. */
        if (pub && scaleout) scaleout[r * kHcMax + tid] = s_scale[tid];
    }
    __syncthreads();

    /* ---- N into LDS, narrowed to bf16 where the reference narrows it. Looped per stream rather
     * than computing `j / n`, a 64-bit integer division per element (a software sequence here). */
    for (int c = 0; c < hc; ++c) {
        const long  cb = (long)c * n;
        const float sc = s_scale[c];
        if (swz) {
            /* A thread owns one (chunk, lane) group: logical elements `lane + 32t`, one 16-byte
             * store at physical `q`. A wave covers one chunk, so `ch` is wave-uniform and the
             * `h` and `w` reads stay coalesced. */
            for (long base = 0; base < n; base += (long)kThreads * 8) {
                const long q = base + (long)tid * 8;
                if (q >= n) break;
                const long ch = cb + (q & ~(kPer - 1));
                float out[8];
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const long li = ch + lane + (long)t * kWave;
                    out[t] = bfw_f(bfw(hp + li)) * sc * (w[li] + wadd);
                }
                *(uint4*)(sN + cb + q) = f2bf8(out);
            }
        } else {
            constexpr int kPreScale = 8;
            long i = tid;
            for (; i + (long)(kPreScale - 1) * kThreads < n; i += (long)kPreScale * kThreads) {
                float          wv[kPreScale];
                uint32_t       hv[kPreScale];
#pragma unroll
                for (int p = 0; p < kPreScale; ++p) {
                    wv[p] = w[cb + i + (long)p * kThreads];
                    hv[p] = bfw(hp + cb + i + (long)p * kThreads);
                }
#pragma unroll
                for (int p = 0; p < kPreScale; ++p)
                    sN[cb + i + (long)p * kThreads] = f2bf(bfw_f(hv[p]) * sc * (wv[p] + wadd));
            }
            for (; i < n; i += kThreads)
                sN[cb + i] = f2bf(bf2f(hp[cb + i]) * sc * (w[cb + i] + wadd));
        }
    }
    __syncthreads();
    }

    /* ---- this workgroup's columns of W_down, one wave per column. */
    const float inv_hc = 1.0f / (float)hc;
    const long  k0 = (long)bx * ta;
    for (long k = k0 + wave; k < k0 + ta && k < lr; k += kWaves) {
        float acc;
        if constexpr (F8) {
            /* This wave's next column too, when it has one (hc8_dot_down2). */
            const long k2 = k + kWaves;
            if (k2 < k0 + ta && k2 < lr) {
                float acc2;
                hc8_dot_down2<kDotU>(sN, (const unsigned char*)downv + k * dld,
                                     (const unsigned char*)downv + k2 * dld, HN, lane, acc, acc2);
                acc  = wave_sum(acc);
                acc2 = wave_sum(acc2);
                if (lane == 0) {
                    dout[r * lr + k]  = f2bf(siluf_(acc * inv_hc));
                    dout[r * lr + k2] = f2bf(siluf_(acc2 * inv_hc));
                }
                k = k2;
                continue;
            }
            acc = hc8_dot_down<kDotU>(sN, (const unsigned char*)downv + k * dld, HN, lane);
        } else {
            const unsigned short* wr = down + k * HN;
            acc = swz ? wave_dot_swz<kDotU>(sN, wr, HN, lane)
                      : wave_dot_lds<kDotU>(sN, wr, HN, lane, s_stage[wave]);
        }
        acc = wave_sum(acc);
        if (lane == 0) dout[r * lr + k] = f2bf(siluf_(acc * inv_hc));
    }

    /* ---- the inject gains, on the block that owns no columns and already holds N. */
    if (pub && injw && inj) {
        for (int c = wave; c < hc; c += kWaves) {
            const unsigned short* wr = injw + (long)c * HN;
            float acc = swz ? wave_dot_swz<kDotU>(sN, wr, HN, lane)
                            : wave_dot_lds<kDotU>(sN, wr, HN, lane, s_stage[wave]);
            acc = wave_sum(acc);
            if (lane == 0) inj[r * irow + c] = f2bf(2.0f * sigmoidf_(acc * inv_hc));
        }
    }
}

template <bool F8, int HCP = 0, int PER = 0, class CH = R4dUnchained>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(F8 ? 9 : 1, F8 ? 9 : 16)))
void hc_read_a_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                      const void* __restrict__ downv, long dld,
                      const unsigned short* __restrict__ injw,
                      unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                      float* __restrict__ scaleout,
                      long rows, long n, int hc, long lr, long ta, long hrow, long irow,
                      float eps, float wadd) {
    if (CH::on) r4d_chain_wait();
    hc_read_a_body<F8, HCP, PER>(h, w, downv, dld, injw, dout, inj, scaleout, rows, n, hc, lr, ta,
                                 hrow, irow, eps, wadd, blockIdx.y, blockIdx.x, gridDim.y - 1u);
    if (CH::on) r4d_chain_done();
}

/* Kernel A with the previous connection's hc_write in front (hc_write_read): reads `h`, stores
 * h' to `hstash` [rows, hc * n] for kernel B. */
template <bool F8 = true, int HCP = 0, int PER = 0, class CH = R4dUnchained>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(F8 ? 9 : 1, F8 ? 9 : 16)))
void hc_read_aw_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                       const void* __restrict__ downv, long dld,
                       const unsigned short* __restrict__ injw,
                       unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                       float* __restrict__ scaleout,
                       long rows, long n, int hc, long lr, long ta, long hrow, long irow,
                       float eps, float wadd, const unsigned short* yv,
                       const unsigned short* __restrict__ injp, unsigned short* hstash, long yrow,
                       long iprow) {
    if (CH::on) r4d_chain_wait();
    hc_read_a_body<F8, HCP, PER, true>(h, w, downv, dld, injw, dout, inj, scaleout, rows, n, hc, lr,
                                       ta, hrow, irow, eps, wadd, blockIdx.y, blockIdx.x,
                                       gridDim.y - 1u, yv, injp, hstash, yrow, iprow);
    if (CH::on) r4d_chain_done();
}

/* ============================================================== hc_read, kernel B1
 *
 * `u = sigmoid(W_up @ d)`, one wave per row of W_up. Separate from the mix for occupancy: the mix
 * owns 128 channels (hc*128 rows of W_up), only twenty workgroups at width 2560 on 64 CUs, while
 * this kernel runs HN/64 = 160 workgroups on the same bytes. `u` costs a 20 KiB-per-row round trip
 * through scratch against 6.55 MiB of weight.
 *
 * RG rows share one block and one pass over the weight. With the row on blockIdx.y, a depth-3 MTP
 * verify (four rows) streams W_up four times; the last-level cache absorbs most of it (1.4x, not
 * 4x), but needlessly. `d` is 320 floats per row, so RG rows fit in LDS and a wave takes RG dots
 * from each weight row it loads (~3% of a multi-row step, same output). RG=1 is the one-row case.
 *
 * At the decode grid this moves 6.55 MB in 14.9 us (440 GB/s; the part reads 621 cold). Measured
 * slower: four rows in flight per wave (+16%); kUpRows 16 or 128; staging the 64-element tail as
 * one wide load (+4.6%; both narrow loads hit one 128-byte line); eight consecutive rows per wave
 * instead of strided (+9.9%; strided rows make a block's eight waves read one contiguous burst);
 * and register-staging the tail (+13.1%; the compiler hoists the wait in front of the chunk load).
 * A block-cooperative stage of the span would take 40 KiB of LDS (1 block per CU instead of 7).
 *
 * Bit-identical to wave_dot_lds: only the loop nest changes (rows move innermost), and `acc[]` is
 * indexed by an unrolled constant so it stays in registers; a runtime `rows` bound would put it in
 * scratch. */

/* RG rows of the LDS vector against one contiguous bf16 weight row, read once. `sv_ld` is the row
 * pitch of `sv`. */
template <int RG>
__device__ __forceinline__ void wave_dot_lds_rows(const float* __restrict__ sv, long sv_ld,
                                                  const unsigned short* __restrict__ wr, long HN,
                                                  int lane, unsigned short* stage,
                                                  float* __restrict__ acc) {
    constexpr long kPer = kWave * 8;
#pragma unroll
    for (int r = 0; r < RG; ++r) acc[r] = 0.0f;
    long j = 0;
    if (((uintptr_t)wr & 15u) == 0u) {
        for (; j + kPer <= HN; j += kPer) {
            *(uint4*)(stage + lane * 8) = *(const uint4*)(wr + j + lane * 8);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int   jj = lane + t * kWave;
                const float wv = bf2f(stage[jj]);
#pragma unroll
                for (int r = 0; r < RG; ++r) acc[r] += sv_at(sv, (long)r * sv_ld + j + jj) * wv;
            }
        }
    }
    for (long i = j + lane; i < HN; i += kWave) {
        const float wv = bf2f(wr[i]);
#pragma unroll
        for (int r = 0; r < RG; ++r) acc[r] += sv_at(sv, (long)r * sv_ld + i) * wv;
    }
}

template <int RG, bool F8>
__global__ __launch_bounds__(kThreads)
void hc_up_kernel(const void* __restrict__ upv, long uld, const unsigned short* __restrict__ dbuf,
                  unsigned short* __restrict__ ubuf, long rows, long hn, long lr) {
    const unsigned short* __restrict__ up = (const unsigned short*)upv;
    extern __shared__ __attribute__((aligned(16))) float sd[];   /* [RG * lr] */
    __shared__ unsigned short s_stage[kWaves][kWave * 8];   /* wave_dot_lds, one slot a wave */
    const long r0 = (long)blockIdx.y * RG;
    if (r0 >= rows) return;
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;

    /* A dead row of the tail group is zero-filled, so its dot is defined; its store is dropped. */
    for (long k = tid; k < (long)RG * lr; k += kThreads) {
        const long r = k / lr;
        sd[k] = (r0 + r < rows) ? bf2f(dbuf[(r0 + r) * lr + (k - r * lr)]) : 0.0f;
    }
    __syncthreads();

    const long j0 = (long)blockIdx.x * kUpRows;
    /* The E4M3 form takes a row four threads at a time, a quarter (one scale group) each, so 256
     * threads cover the block's 64 rows in one pass. */
    if constexpr (F8) {
        static_assert(kUpRows * 4 == kThreads, "four threads a row of W_up");
        const int  tr = tid >> 2, q4 = tid & 3;
        const long j  = j0 + tr;
        float acc[RG];
        hc8_dot_up<RG>(sd, lr, (const unsigned char*)upv + (j < hn ? j : hn - 1) * uld, q4, acc);
#pragma unroll
        for (int r = 0; r < RG; ++r)
            if (q4 == 0 && j < hn && r0 + r < rows) ubuf[(r0 + r) * hn + j] = f2bf(sigmoidf_(acc[r]));
        return;
    }
    for (long t = wave; t < kUpRows; t += kWaves) {
        const long j = j0 + t;
        if (j >= hn) break;
        float acc[RG];
        wave_dot_lds_rows<RG>(sd, lr, up + j * lr, lr, lane, s_stage[wave], acc);
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const float a = wave_sum(acc[r]);
            /* Narrowed as in the reference, where the sigmoid output is bf16 before the multiply. */
            if (lane == 0 && r0 + r < rows) ubuf[(r0 + r) * hn + j] = f2bf(sigmoidf_(a));
        }
    }
}

/* Rotated codes of one 128-channel group, for a consumer whose weight carries a 128-wide Hadamard
 * (the rotated expert planes). A wave holds the group four consecutive values per lane (the
 * r4d_fwht_wave<128> layout), loaded by the caller from the stored bf16, and quantises exactly as
 * the rotated quant_act_fp8 kernel does (transform, absmax, scale, clamp, packing), so no separate
 * launch over `x` is needed. I8: had_quant_act_i8g's codes instead (scale amax / 127, round to
 * nearest-even into -127..127), which a read whose plain codes are int8 writes: the rotated pair
 * takes the plain pair's dtype. */

/* The fused form's wait (hc_read_fused_kernel, below): its B blocks hold here until every A
 * block has published `d` and the scales (hc_role_wait lives in r4d_hc_bf16_common.h). */

/* ============================================================== hc_read, kernels B and B2 as one
 *
 * hc_up tiles the flattened index, so a channel's hc terms land in different workgroups and `u`
 * round-trips through `ubuf` into hc_mix, a dependent launch that costs more than either kernel's
 * work at one row.
 *
 * This workgroup instead owns 64 / hc channels in all hc sub-streams (the same 64 rows of W_up and
 * grid, as hc runs of 64 / hc rows), so `u` stays in LDS. An arrival counter replaces the whole
 * 128-channel scale group, as in hc_up_mix_tiled: the last workgroup covering a group of a row
 * group quantises it from the bf16 `x` the others wrote.
 *
 * Bit-identical to the pair: the same per-row dots and narrowing as hc_up, the mean over c
 * ascending as in hc_mix, and codes from the same bf16 values and amax. */
/* RPT > 1 (E4M3 only) gives the workgroup RPT * 64 rows of W_up, RPT a thread with one
 * quarter each (hc8_up_dot_rows), and 1 / RPT the grid (kUpRpt). WAIT is the fused form's
 * (hc_read_fused_kernel): `d` and kernel A's scales are read only after hc_role_wait. */
template <int RG, bool F8, bool I8 = false, int RPT = 1, bool WAIT = false>
__device__ __forceinline__ void hc_up_mix_body(const void* __restrict__ upv, long uld,
                      const unsigned short* __restrict__ dbuf,
                      const unsigned short* __restrict__ h, const float* __restrict__ w,
                      const float* __restrict__ scalein,
                      unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                      float* __restrict__ qs, unsigned char* __restrict__ rq,
                      float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                      long rows, long n, int hc, long lr, long hrow, long xrow,
                      long qrow, long srow, long rqrow, long rsrow, float wadd, unsigned bx, unsigned by,
                      unsigned int* __restrict__ sync = nullptr, unsigned na = 0, unsigned nb_all = 0,
                      unsigned short* __restrict__ hout = nullptr, long horow = 0) {
    static_assert(RPT == 1 || F8, "several rows a thread is the E4M3 form's");
    constexpr int kBR = kUpRows * RPT;              /* rows of W_up this workgroup owns */
    extern __shared__ __attribute__((aligned(16))) float sd[];   /* [RG * lr] */
    __shared__ unsigned short s_stage[kWaves][kWave * 8];   /* wave_dot_lds, one slot a wave */
    __shared__ unsigned short s_u[RG * kBR];
    const unsigned short* __restrict__ up = (const unsigned short*)upv;
    const long r0 = (long)by * RG;
    if (r0 >= rows) return;
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int  ipb = kBR / hc;                      /* channels this workgroup owns */
    const long i0  = (long)bx * ipb;

    /* Every load this kernel makes before its first barrier, issued together: at decode the
     * kernel is a chain of dependent latencies, not a stream of bytes. `d` goes first, all of a
     * thread's share at once (lr is at most two thread strides here), since loads return in order
     * and `d` is what the barrier waits on; then this thread's quarter row of W_up, which does not
     * depend on `d`; then, when one mix item a thread covers the block's (RG * ipb <= the thread
     * count, always at hc 4), the hc values N of its channel from `h`, the norm gain and kernel
     * A's scales. Only the issue order moves; the arithmetic sees the same values in the same
     * order, so the result is bit-identical. */
    constexpr int kDStage = 2;
    const bool dpre = lr <= (long)kDStage * kThreads;
    unsigned short dv[RG][kDStage];                 /* bf16 bits; the E4M3 dot keeps them as is */
    if (dpre && !WAIT) {
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const bool live = r0 + r < rows;
#pragma unroll
            for (int s = 0; s < kDStage; ++s) {
                const long k = tid + (long)s * kThreads;
                dv[r][s] = (live && k < lr) ? dbuf[(r0 + r) * lr + k] : (unsigned short)0;
            }
        }
    }
    const int  t = tid >> 2, q4 = tid & 3;
    Hc8UpQuarter wq[RPT];
    if constexpr (F8) {
        static_assert(kUpRows * 4 == kThreads, "four threads a row of W_up");
#pragma unroll
        for (int m = 0; m < RPT; ++m) {
            const int  tt = t + kUpRows * m;
            const long j = (long)(tt / ipb) * n + i0 + tt % ipb;
            hc8_up_load((const unsigned char*)upv + j * uld, lr, q4, wq[m]);
        }
    }
    const bool one = RG * ipb <= kThreads;
    float Npre[kHcMax];
    if constexpr (WAIT) {
        /* The fused form (hc_read_fused_kernel): `h` and the gain here, kernel A's half after it. */
        float hv[kHcMax], wv[kHcMax];
        const int  rl = one && tid < RG * ipb ? tid / ipb : 0, ii = tid - rl * ipb;
        const long r  = r0 + rl < rows ? r0 + rl : rows - 1;
        if (one && tid < RG * ipb) {
#pragma unroll
            for (int c = 0; c < kHcMax; ++c) {
                if (c >= hc) break;
                const long j = (long)c * n + i0 + ii;
                if (!hout) hv[c] = bf2f(h[r * hrow + j]);
                wv[c] = w[j];
            }
        }
        hc_role_wait(sync, na, nb_all);
        /* hc_write_read: `h` is the stash, written by kernel A, so it is read past the wait. */
        if (hout && one && tid < RG * ipb) {
#pragma unroll
            for (int c = 0; c < kHcMax; ++c) {
                if (c >= hc) break;
                const long j = (long)c * n + i0 + ii;
                const unsigned short hb = h[r * hrow + j];
                if (r0 + rl < rows) hout[r * horow + j] = hb;
                hv[c] = bf2f(hb);
            }
        }
        if (dpre) {
#pragma unroll
            for (int rr = 0; rr < RG; ++rr) {
                const bool live = r0 + rr < rows;
#pragma unroll
                for (int s2 = 0; s2 < kDStage; ++s2) {
                    const long k = tid + (long)s2 * kThreads;
                    dv[rr][s2] = (live && k < lr) ? dbuf[(r0 + rr) * lr + k] : (unsigned short)0;
                }
            }
        }
        if (one && tid < RG * ipb) {
#pragma unroll
            for (int c = 0; c < kHcMax; ++c) {
                if (c >= hc) break;
                Npre[c] = nbf(hv[c] * scalein[r * kHcMax + c] * (wv[c] + wadd));
            }
        }
    } else if (one && tid < RG * ipb) {
        const int  rl = tid / ipb, ii = tid - rl * ipb;
        const long r  = r0 + rl < rows ? r0 + rl : rows - 1;
        const long i  = i0 + ii;
#pragma unroll
        for (int c = 0; c < kHcMax; ++c) {
            if (c >= hc) break;
            const long j = (long)c * n + i;
            const unsigned short hb = h[r * hrow + j];
            /* hc_write_read: `h` is kernel A's h', and this block is the one reading this element. */
            if (hout && r0 + rl < rows) hout[r * horow + j] = hb;
            Npre[c] = nbf(bf2f(hb) * scalein[r * kHcMax + c] * (w[j] + wadd));
        }
    }

    /* `d` as bf16 for the E4M3 dot (hc8_up_dot_rows), as floats for the bf16 one. */
    unsigned short* const sdh = (unsigned short*)sd;
    if (dpre) {
#pragma unroll
        for (int r = 0; r < RG; ++r)
#pragma unroll
            for (int s = 0; s < kDStage; ++s) {
                const long k = tid + (long)s * kThreads;
                if (k >= lr) continue;
                if constexpr (F8) sdh[(long)r * lr + k] = dv[r][s];
                else              sd[(long)r * lr + k] = bf2f(dv[r][s]);
            }
    } else {
        /* Row by row rather than `k / lr`, a 64-bit division per element. */
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const bool live = r0 + r < rows;
            for (long k = tid; k < lr; k += kThreads) {
                const unsigned short v = live ? dbuf[(r0 + r) * lr + k] : (unsigned short)0;
                if constexpr (F8) sdh[(long)r * lr + k] = v;
                else              sd[(long)r * lr + k] = bf2f(v);
            }
        }
    }
    __syncthreads();

    /* Row t of this workgroup's slice of W_up is sub-stream t / ipb of channel i0 + t % ipb. The
     * E4M3 form takes each row four threads at a time, as in hc_up_kernel. */
    if constexpr (F8) {
        float acc[RPT][RG];
        hc8_up_dot_rows<RG, RPT>(sdh, lr, wq, q4, acc);
#pragma unroll
        for (int m = 0; m < RPT; ++m)
#pragma unroll
            for (int r = 0; r < RG; ++r)
                if (q4 == 0) s_u[r * kBR + t + kUpRows * m] = f2bf(sigmoidf_(acc[m][r]));
    } else {
        for (int t = wave; t < kUpRows; t += kWaves) {
            const long j = (long)(t / ipb) * n + i0 + t % ipb;
            float acc[RG];
            wave_dot_lds_rows<RG>(sd, lr, up + j * lr, lr, lane, s_stage[wave], acc);
#pragma unroll
            for (int r = 0; r < RG; ++r) {
                const float a = wave_sum(acc[r]);
                if (lane == 0) s_u[r * kBR + t] = f2bf(sigmoidf_(a));
            }
        }
    }
    __syncthreads();

    const float inv_hc = 1.0f / (float)hc;
    if (one) {
        if (tid < RG * ipb) {
            const int  rl = tid / ipb, ii = tid - rl * ipb;
            const long r  = r0 + rl;
            if (r < rows) {
                float acc = 0.0f;
#pragma unroll
                for (int c = 0; c < kHcMax; ++c) {
                    if (c >= hc) break;
                    acc += bf2f(s_u[rl * kBR + c * ipb + ii]) * Npre[c];
                }
                acc *= inv_hc;
                x[r * xrow + i0 + ii] = f2bf(acc);
            }
        }
    } else
    for (int idx = tid; idx < RG * ipb; idx += kThreads) {
        const int  rl = idx / ipb, ii = idx - rl * ipb;
        const long r  = r0 + rl;
        if (r >= rows) continue;
        const long i = i0 + ii;
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const long j = (long)c * n + i;
            const unsigned short hb = h[r * hrow + j];
            if (hout) hout[r * horow + j] = hb;
            const float Nv = nbf(bf2f(hb) * scalein[r * kHcMax + c]
                                 * (w[j] + wadd));
            acc += bf2f(s_u[rl * kBR + c * ipb + ii]) * Nv;
        }
        acc *= inv_hc;
        x[r * xrow + i] = f2bf(acc);
    }
    if ((!q && !rq) || !ctr) return;

    /* The group's last workgroup quantises it: kUpTB / ipb of them cover one group of a row group. */
    const int nb = kUpTB / ipb;
    __threadfence();
    __syncthreads();
    __shared__ unsigned int s_arrived;
    const unsigned slot = by * (unsigned)(n / kUpTB) + (unsigned)(i0 / kUpTB);
    if (tid == 0)
        s_arrived = __hip_atomic_fetch_add(&ctr[slot], 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (s_arrived + 1u != (unsigned)nb) return;
    if (tid == 0)
        __hip_atomic_store(&ctr[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();

    /* One wave per row (RG <= wave count); a lane takes four of the group's 128 channels, one
     * packed dword of codes. */
    if (wave >= RG) return;
    const long r = r0 + wave;
    if (r >= rows) return;
    const long base = (i0 / kUpTB) * kUpTB;
    const unsigned short* const xr = x + r * xrow + base;
    /* A lane's four channels, read once for the amax, the codes and the rotation; separate reads
     * would each be a dependent round trip at the end of the step's chain. The amax is over the
     * same 128 values and max is exact, so the result is bit-identical. */
    static_assert(kUpTB == 4 * kWave, "a lane holds four channels of the group");
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = bf2f(xr[lane * 4 + j]);
    if (q) {
        float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        m = r4d_wave_max(m);
        const float sc  = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
        const float inv = 1.0f / sc;
        if (lane == 0) qs[r * srow + base / kUpTB] = sc;
        const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
        *(unsigned*)(q + r * qrow + base + lane * 4) = (unsigned)pk;
    }
    if (rq) hc_rot_group<I8>(v, lane, rq + r * rqrow + base, rqs + r * rsrow + base / kUpTB);
}

template <int RG, bool F8, bool I8 = false, int RPT = 1, class CH = R4dUnchained>
__global__ __launch_bounds__(kThreads)
void hc_up_mix_kernel(const void* __restrict__ upv, long uld,
                      const unsigned short* __restrict__ dbuf,
                      const unsigned short* __restrict__ h, const float* __restrict__ w,
                      const float* __restrict__ scalein,
                      unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                      float* __restrict__ qs, unsigned char* __restrict__ rq,
                      float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                      long rows, long n, int hc, long lr, long hrow, long xrow,
                      long qrow, long srow, long rqrow, long rsrow, float wadd,
                      unsigned short* __restrict__ hout, long horow) {
    if (CH::on) r4d_chain_wait();
    hc_up_mix_body<RG, F8, I8, RPT>(upv, uld, dbuf, h, w, scalein, x, q, qs, rq, rqs, ctr, rows, n,
                                    hc, lr, hrow, xrow, qrow, srow, rqrow, rsrow, wadd, blockIdx.x,
                                    blockIdx.y, nullptr, 0u, 0u, hout, horow);
    if (CH::on) r4d_chain_done();
}

/* ============================================================== hc_read, decode form G (A')
 *
 * Kernel A for one to eight decode rows at Flash-Next's shape as
 * (16-column tile, sub-stream c) blocks plus one inject tile: the grouped norm of stream c needs
 * only h[r, c, :], so a block holds every row of the step and reads its W_down slice once. The
 * slice and the norm gain are constant and load before the chain wait; everything after it is one
 * round trip for h, the norm (hc_read_a_body's arithmetic: same scales, same N), bf16 WMMA dots
 * and a deterministic finisher: the last of a tile's hc blocks sums their partials in ascending c.
 *
 * WMMA operand order (r4d_gdn_wmma.h): lane half hh of a 32-wide K chunk takes 16 contiguous
 * elements, the first eight in one step and the last eight in the next, for N and for W alike, so
 * both operands map every K slot to the same element and each chunk's 32 products are summed. A
 * chunk lies in one 128-wide scale group; a wave's 320-wide slice spans at most three, and the
 * accumulator is scaled and folded into P at each group change. */
constexpr long kHcGN      = 2560;                   /* default n; templated for 2560 and 2048 */

__device__ __forceinline__ v8bf hcg_e4m3_v8bf(uint32_t lo, uint32_t hi) {
    float f[8];
    e4m3x8(lo, hi, f);
    union { unsigned u[4]; v8bf v; } r;
#pragma unroll
    for (int i = 0; i < 4; ++i)       /* exact: an E4M3 value has three mantissa bits */
        r.u[i] = __builtin_amdgcn_perm(__float_as_uint(f[2 * i + 1]), __float_as_uint(f[2 * i]),
                                       0x07060302u);
    return r.v;
}
__device__ __forceinline__ v8bf hcg_v8bf(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    union { uint4 u; v8bf v; } r;
    r.u = make_uint4(a, b, c, d);
    return r.v;
}

struct HcU2 { uint32_t x, y; };
struct HcU4 { uint32_t x, y, z, w; };

template <int RG, bool CH, long HCGN = kHcGN, bool F8 = true>
__device__ __forceinline__ void hc_read_g_down_body(
    const unsigned short* __restrict__ h, const float* __restrict__ w,
    const unsigned char* __restrict__ downv, long dld, const unsigned short* __restrict__ injw,
    unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
    float* __restrict__ scaleout, float* __restrict__ part, unsigned int* __restrict__ tctr,
    long lr, long hrow, long irow, float eps, float wadd, int ntd, long rows) {
    constexpr int  kSlice  = (int)HCGN / kWaves;
    constexpr int  kChunks = kSlice / 32;
    constexpr int  kPer    = (int)HCGN / kThreads;
    extern __shared__ __attribute__((aligned(16))) unsigned short sN[];   /* [RG][HCGN] */
    __shared__ float s_red[kWaves][16][16];
    __shared__ float s_part[kWaves][RG];
    __shared__ float s_scale[RG];
    __shared__ unsigned s_last;
    constexpr int  hc = 4;
    constexpr long HN = hc * HCGN;
    constexpr long NG = HN / r4d_hc8::kDownGroup;
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int t = (int)blockIdx.x / hc, c = (int)blockIdx.x % hc;
    /* This block's row group: rows r0 .. r0 + rr - 1 of the step (RG a group, the last may be short). */
    const long r0 = (long)blockIdx.y * RG;
    const int  rr = (int)(rows - r0 < RG ? rows - r0 : RG);
    h += r0 * hrow;
    dout += r0 * lr;
    if (inj) inj += r0 * irow;
    if (scaleout) scaleout += r0 * kHcMax;
    part += (long)blockIdx.y * (ntd + 1) * hc * RG * kHcGTile;
    tctr += (long)blockIdx.y * (ntd + 1);
    const int col = lane & 15, hh = lane >> 4;
    const long kslice = (long)c * HCGN + (long)wave * kSlice;        /* the wave's first K */
    const long kl = kslice + 16 * hh;                                /* the lane half's */

    /* ---- constant operands, before the chain wait */
    HcU4 wc[kChunks];
    float wsc[3] = { 0.0f, 0.0f, 0.0f };
    const long g0 = kslice / r4d_hc8::kDownGroup;
    long k_col = (long)t * kHcGTile + col;
    if (k_col >= lr) k_col = lr - 1;
    if constexpr (F8) {
        const unsigned char* row = downv + k_col * dld;
#pragma unroll
        for (int j = 0; j < kChunks; ++j) wc[j] = *(const HcU4*)(row + kl + 32 * j);
        const float* sr = (const float*)(row + HN);
#pragma unroll
        for (int i = 0; i < 3; ++i) wsc[i] = sr[g0 + i < NG ? g0 + i : NG - 1];
    } else {
        /* BF16 mixing rows: the slice's first half (two loads per chunk) now. */
        const unsigned short* row = (const unsigned short*)downv + k_col * dld;
#pragma unroll
        for (int j = 0; j < kChunks / 2; ++j) {
            wc[2 * j]     = *(const HcU4*)(row + kl + 32 * j);
            wc[2 * j + 1] = *(const HcU4*)(row + kl + 32 * j + 8);
        }
    }
    float wv[kPer];
#pragma unroll
    for (int p = 0; p < kPer; ++p) wv[p] = w[(long)c * HCGN + tid + (long)p * kThreads];
    if constexpr (CH) r4d_chain_wait();

    /* ---- the grouped norm of stream c for every row, as hc_read_a_body's preloaded form */
    uint32_t hv[RG][kPer];
#pragma unroll
    for (int r = 0; r < RG; ++r)
#pragma unroll
        for (int p = 0; p < kPer; ++p)
            hv[r][p] = bfw(h + (long)(r < rr ? r : rr - 1) * hrow + (long)c * HCGN + tid + (long)p * kThreads);
#pragma unroll
    for (int r = 0; r < RG; ++r) {
        float acc = 0.0f;
#pragma unroll
        for (int p = 0; p < kPer; ++p) { const float v = bfw_f(hv[r][p]); acc += v * v; }
        acc = wave_sum(acc);
        if (lane == 0) s_part[wave][r] = acc;
    }
    lds_barrier();
    if (tid < RG) {
        float ss = 0.0f;
        for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
        s_scale[tid] = __frsqrt_rn(ss / (float)HCGN + eps);
        if (t == 0 && scaleout && tid < rr) scaleout[(long)tid * kHcMax + c] = s_scale[tid];
    }
    lds_barrier();
#pragma unroll
    for (int r = 0; r < RG; ++r) {
        const float sc = s_scale[r];
#pragma unroll
        for (int p = 0; p < kPer; ++p)
            sN[(long)r * HCGN + tid + (long)p * kThreads] = f2bf(bfw_f(hv[r][p]) * sc * (wv[p] + wadd));
    }
    lds_barrier();

    /* ---- the dots: rows of N as A (rows past RG repeat the last; their D rows are dropped) */
    const unsigned short* nr = sN + (long)(col < rr ? col : rr - 1) * HCGN + (kl - (long)c * HCGN);
    float P[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) P[e] = 0.0f;
    v8f D = {};
    if constexpr (F8) {
        int gi = 0;
#pragma unroll
        for (int j = 0; j < kChunks; ++j) {
            const int g = (int)((kslice + 32 * j) / r4d_hc8::kDownGroup - g0);
            if (g != gi) {
#pragma unroll
                for (int e = 0; e < 8; ++e) { P[e] = fmaf(D[e], wsc[gi], P[e]); D[e] = 0.0f; }
                gi = g;
            }
            const uint4 a0 = *(const uint4*)(nr + 32 * j);
            const uint4 a1 = *(const uint4*)(nr + 32 * j + 8);
            D = mma(hcg_v8bf(a0.x, a0.y, a0.z, a0.w), hcg_e4m3_v8bf(wc[j].x, wc[j].y), D);
            D = mma(hcg_v8bf(a1.x, a1.y, a1.z, a1.w), hcg_e4m3_v8bf(wc[j].z, wc[j].w), D);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) P[e] = fmaf(D[e], wsc[gi], P[e]);
    } else {
        const unsigned short* row = (const unsigned short*)downv + k_col * dld;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (half == 1) {
#pragma unroll
                for (int j = 0; j < kChunks / 2; ++j) {
                    const long o = kl + 32 * (j + kChunks / 2);
                    wc[2 * j]     = *(const HcU4*)(row + o);
                    wc[2 * j + 1] = *(const HcU4*)(row + o + 8);
                }
            }
#pragma unroll
            for (int j = 0; j < kChunks / 2; ++j) {
                const int jj = j + half * (kChunks / 2);
                const uint4 a0 = *(const uint4*)(nr + 32 * jj);
                const uint4 a1 = *(const uint4*)(nr + 32 * jj + 8);
                D = mma(hcg_v8bf(a0.x, a0.y, a0.z, a0.w),
                        hcg_v8bf(wc[2 * j].x, wc[2 * j].y, wc[2 * j].z, wc[2 * j].w), D);
                D = mma(hcg_v8bf(a1.x, a1.y, a1.z, a1.w),
                        hcg_v8bf(wc[2 * j + 1].x, wc[2 * j + 1].y, wc[2 * j + 1].z, wc[2 * j + 1].w), D);
            }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) P[e] = D[e];
    }

    /* ---- the waves' partials, summed in ascending wave order; this block's into scratch */
#pragma unroll
    for (int e = 0; e < 8; ++e) s_red[wave][col][8 * hh + e] = P[e];
    lds_barrier();
    const long pstride = (long)RG * kHcGTile;                 /* one stream's partials of a tile */
    float* const pt = part + (long)t * hc * pstride;
    if (tid < RG * kHcGTile) {
        const int r = tid / kHcGTile, n = tid % kHcGTile;
        float v = 0.0f;
        for (int k = 0; k < kWaves; ++k) v += s_red[k][n][r];
        pt[(long)c * pstride + r * kHcGTile + n] = v;
    }

    /* ---- fold the 4-row inject projection into tile 0 (68 -> 64 WGs on 64-CU RDNA4).
     * Batch each half's injw loads (4x2 uint4 = 8 loads in flight) instead of serialising
     * load->mma per chunk; reuses the now-dead wc[] registers so VGPRs do not grow. */
    if (t == 0 && inj && injw) {
        const unsigned short* irow_w = injw + (long)(col < hc ? col : hc - 1) * HN;
        constexpr int kHalfC = kChunks / 2;
        HcU4 iw0[kHalfC], iw1[kHalfC];
#pragma unroll
        for (int j = 0; j < kHalfC; ++j) {
            const long o = kl + 32 * j;
            iw0[j] = *(const HcU4*)(irow_w + o);
            iw1[j] = *(const HcU4*)(irow_w + o + 8);
        }
        lds_barrier();
        v8f Di = {};
#pragma unroll
        for (int j = 0; j < kHalfC; ++j) {
            const uint4 a0 = *(const uint4*)(nr + 32 * j);
            const uint4 a1 = *(const uint4*)(nr + 32 * j + 8);
            Di = mma(hcg_v8bf(a0.x, a0.y, a0.z, a0.w),
                     hcg_v8bf(iw0[j].x, iw0[j].y, iw0[j].z, iw0[j].w), Di);
            Di = mma(hcg_v8bf(a1.x, a1.y, a1.z, a1.w),
                     hcg_v8bf(iw1[j].x, iw1[j].y, iw1[j].z, iw1[j].w), Di);
        }
#pragma unroll
        for (int j = 0; j < kHalfC; ++j) {
            const long o = kl + 32 * (j + kHalfC);
            iw0[j] = *(const HcU4*)(irow_w + o);
            iw1[j] = *(const HcU4*)(irow_w + o + 8);
        }
#pragma unroll
        for (int j = 0; j < kHalfC; ++j) {
            const int jj = j + kHalfC;
            const uint4 a0 = *(const uint4*)(nr + 32 * jj);
            const uint4 a1 = *(const uint4*)(nr + 32 * jj + 8);
            Di = mma(hcg_v8bf(a0.x, a0.y, a0.z, a0.w),
                     hcg_v8bf(iw0[j].x, iw0[j].y, iw0[j].z, iw0[j].w), Di);
            Di = mma(hcg_v8bf(a1.x, a1.y, a1.z, a1.w),
                     hcg_v8bf(iw1[j].x, iw1[j].y, iw1[j].z, iw1[j].w), Di);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) s_red[wave][col][8 * hh + e] = Di[e];
        lds_barrier();
        if (tid < RG * hc) {
            const int r = tid / hc, n = tid % hc;
            float v = 0.0f;
            for (int k = 0; k < kWaves; ++k) v += s_red[k][n][r];
            float* const pti = part + (long)ntd * hc * pstride;
            pti[(long)c * pstride + r * kHcGTile + n] = v;
        }
    }

    /* ---- the tile's last block finishes: c ascending, then silu (and doubled sigmoid on t==0) */
    __threadfence();
    __syncthreads();
    if (tid == 0)
        s_last = __hip_atomic_fetch_add(&tctr[t], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT)
                 + 1u == (unsigned)hc;
    lds_barrier();
    if (!s_last) return;
    /* Every wave: a workgroup's waves may sit on both CUs of a WGP, each with its own cache. The
     * reset goes after the payload, so this acquire waits for no store. */
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    struct ResetAtEnd {
        unsigned int* c;
        bool on;
        __device__ ~ResetAtEnd() { if (on) __hip_atomic_store(c, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
    } reset_at_end{ &tctr[t], tid == 0 };
    const float inv_hc = 1.0f / (float)hc;
    if (tid < RG * kHcGTile) {
        const int r = tid / kHcGTile, n = tid % kHcGTile;
        if (r < rr) {
            const float* pp = pt + r * kHcGTile + n;
            float acc = pp[0];
            acc += pp[pstride];
            acc += pp[2 * pstride];
            acc += pp[3 * pstride];
            const long k = (long)t * kHcGTile + n;
            if (k < lr) dout[(long)r * lr + k] = f2bf(siluf_(acc * inv_hc));
        }
    }
    if (t == 0 && inj && injw && tid < RG * hc) {
        const int r = tid / hc, n = tid % hc;
        if (r < rr) {
            const float* pp = part + (long)ntd * hc * pstride + r * kHcGTile + n;
            float acc = pp[0];
            acc += pp[pstride];
            acc += pp[2 * pstride];
            acc += pp[3 * pstride];
            inj[(long)r * irow + n] = f2bf(2.0f * sigmoidf_(acc * inv_hc));
        }
    }
}

/* ============================================================== hc_read, decode form S (A' for 9..16 rows)
 *
 * As form G's kernel A', but the norm's scale is applied after the dot:
 * the A operand bf16(h * (w + wadd)) is formed from h in global memory per WMMA fragment, so nothing of N sits in
 * LDS and one block takes every row of the step (MT m-tiles). A lane's squares of h ride along; the block sums
 * them per row in a fixed order (a whole stream a block: every tile gets the same scale). P = sum over the
 * stream's groups of D_g * w_scale_g is multiplied by s[r, c] after the waves' fixed-order sum. */
template <int MT, bool CH, long HCGN = kHcGN, bool F8 = true>
__device__ __forceinline__ void hc_read_s_down_body(
    const unsigned short* __restrict__ h, const float* __restrict__ w,
    const unsigned char* __restrict__ downv, long dld, const unsigned short* __restrict__ injw,
    unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
    float* __restrict__ scaleout, float* __restrict__ part, unsigned int* __restrict__ tctr,
    long lr, long hrow, long irow, float eps, float wadd, int ntd, long rows) {
    constexpr int  kSlice  = (int)HCGN / kWaves;
    constexpr int  kChunks = kSlice / 32;
    constexpr int  kPer    = (int)HCGN / kThreads;
    constexpr int RM = 16 * MT;                      /* rows the m-tiles hold */
    __shared__ float s_red[kWaves][16][RM];
    __shared__ __attribute__((aligned(16))) float s_w[HCGN];   /* this stream's w + wadd */
    __shared__ float s_ss[kWaves][2][RM];
    __shared__ float s_sc[RM];
    __shared__ unsigned s_last;
    constexpr int  hc = 4;
    constexpr long HN = hc * HCGN;
    constexpr long NG = HN / r4d_hc8::kDownGroup;
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int t = (int)blockIdx.x / hc, c = (int)blockIdx.x % hc;
    const bool itile = t == ntd;
    const int col = lane & 15, hh = lane >> 4;
    const long kslice = (long)c * HCGN + (long)wave * kSlice;
    const long kl = kslice + 16 * hh;
    /* This block's row group (RM rows a group; the last may be short). */
    {
        const long r0 = (long)blockIdx.y * RM;
        h += r0 * hrow;
        dout += r0 * lr;
        if (inj) inj += r0 * irow;
        if (scaleout) scaleout += r0 * kHcMax;
        part += (long)blockIdx.y * (ntd + 1) * hc * RM * kHcGTile;
        tctr += (long)blockIdx.y * (ntd + 1);
        rows = rows - r0 < RM ? rows - r0 : RM;
    }

    /* ---- constant operands, before the chain wait (form G's) */
    HcU4 wc[kChunks];
    float wsc[3] = { 0.0f, 0.0f, 0.0f };
    const long g0 = kslice / r4d_hc8::kDownGroup;
    long k_col = (long)t * kHcGTile + col;
    if (k_col >= lr) k_col = lr - 1;
    const unsigned short* b16_row = itile
        ? (injw + (long)(col < hc ? col : hc - 1) * HN)
        : ((const unsigned short*)downv + k_col * dld);
    if (F8 && !itile) {
        const unsigned char* row = downv + k_col * dld;
#pragma unroll
        for (int j = 0; j < kChunks; ++j) wc[j] = *(const HcU4*)(row + kl + 32 * j);
        const float* sr = (const float*)(row + HN);
#pragma unroll
        for (int i = 0; i < 3; ++i) wsc[i] = sr[g0 + i < NG ? g0 + i : NG - 1];
    } else {
#pragma unroll
        for (int j = 0; j < kChunks / 2; ++j) {
            wc[2 * j]     = *(const HcU4*)(b16_row + kl + 32 * j);
            wc[2 * j + 1] = *(const HcU4*)(b16_row + kl + 32 * j + 8);
        }
    }
#pragma unroll
    for (int p = 0; p < kPer; ++p) {
        const long i = tid + (long)p * kThreads;
        s_w[i] = w[(long)c * HCGN + i] + wadd;
    }
    if constexpr (CH) r4d_chain_wait();
    lds_barrier();

    /* ---- the dots, A = bf16(h * (w + wadd)) per fragment, squares alongside */
    const float* wl = s_w + (kl - (long)c * HCGN);
    float ss[MT];
    float P[MT][8];
#pragma unroll 1
    for (int mt = 0; mt < MT; ++mt) {
        const long r = 16 * mt + col;
        const unsigned short* hrp = h + (r < rows ? r : rows - 1) * hrow + kl;
        if ((!F8 || itile) && mt > 0) {
#pragma unroll
            for (int jj = 0; jj < kChunks / 2; ++jj) {
                wc[2 * jj]     = *(const HcU4*)(b16_row + kl + 32 * jj);
                wc[2 * jj + 1] = *(const HcU4*)(b16_row + kl + 32 * jj + 8);
            }
        }
        float ssm = 0.0f, Pm[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) Pm[e] = 0.0f;
        v8f D = {};
        int gi = 0;
#pragma unroll
        for (int j = 0; j < kChunks; ++j) {
            if (F8 && !itile) {
                const int g = (int)((kslice + 32 * j) / r4d_hc8::kDownGroup - g0);
                if (g != gi) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) { Pm[e] = fmaf(D[e], wsc[gi], Pm[e]); D[e] = 0.0f; }
                    gi = g;
                }
            } else if (j == kChunks / 2) {
#pragma unroll
                for (int jj = 0; jj < kChunks / 2; ++jj) {
                    const long o = kl + 32 * (jj + kChunks / 2);
                    wc[2 * jj]     = *(const HcU4*)(b16_row + o);
                    wc[2 * jj + 1] = *(const HcU4*)(b16_row + o + 8);
                }
            }
            v8bf bA, bB;
            if (F8 && !itile) {
                bA = hcg_e4m3_v8bf(wc[j].x, wc[j].y);
                bB = hcg_e4m3_v8bf(wc[j].z, wc[j].w);
            } else {
                const int q = 2 * (j % (kChunks / 2));
                bA = hcg_v8bf(wc[q].x, wc[q].y, wc[q].z, wc[q].w);
                bB = hcg_v8bf(wc[q + 1].x, wc[q + 1].y, wc[q + 1].z, wc[q + 1].w);
            }
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const uint4 hv4 = *(const uint4*)(hrp + 32 * j + 8 * hf);
                const float4 wa = *(const float4*)(wl + 32 * j + 8 * hf), wb = *(const float4*)(wl + 32 * j + 8 * hf + 4);
                const float wf[8] = { wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w };
                float v[8];
                bf8_f(hv4, v);
                float av[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) { ssm = fmaf(v[e], v[e], ssm); av[e] = v[e] * wf[e]; }
                const uint4 pa = f2bf8(av);
                D = mma(hcg_v8bf(pa.x, pa.y, pa.z, pa.w), hf ? bB : bA, D);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) Pm[e] = (!F8 || itile) ? D[e] : fmaf(D[e], wsc[gi], Pm[e]);
        /* MT is 1 or 2: select into the per-m-tile arrays without a dynamic register index */
#pragma unroll
        for (int q = 0; q < MT; ++q)
            if (q == mt) {
                ss[q] = ssm;
#pragma unroll
                for (int e = 0; e < 8; ++e) P[q][e] = Pm[e];
            }
    }

    /* ---- the stream's scale for every row: lanes l and l + 16 hold the same row's two halves */
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const float v = ss[mt] + swap16_fi(ss[mt]);
        s_ss[wave][hh][16 * mt + col] = v;
#pragma unroll
        for (int e = 0; e < 8; ++e) s_red[wave][col][16 * mt + 8 * hh + e] = P[mt][e];
    }
    lds_barrier();
    if (tid < RM) {
        float q = 0.0f;
        for (int k = 0; k < kWaves; ++k) q += s_ss[k][0][tid];
        s_sc[tid] = __frsqrt_rn(q / (float)HCGN + eps);
        if (t == 0 && scaleout && tid < rows) scaleout[(long)tid * kHcMax + c] = s_sc[tid];
    }
    lds_barrier();
    const long pstride = (long)rows * kHcGTile;
    float* const pt = part + (long)t * hc * pstride;
    for (int i = tid; i < rows * kHcGTile; i += kThreads) {
        const int r = i / kHcGTile, n = i % kHcGTile;
        float v = 0.0f;
        for (int k = 0; k < kWaves; ++k) v += s_red[k][n][r];
        pt[(long)c * pstride + i] = v * s_sc[r];
    }

    /* ---- the tile's last block finishes, as form G's */
    __threadfence();
    __syncthreads();
    if (tid == 0)
        s_last = __hip_atomic_fetch_add(&tctr[t], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT)
                 + 1u == (unsigned)hc;
    lds_barrier();
    if (!s_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    struct ResetAtEnd {
        unsigned int* c;
        bool on;
        __device__ ~ResetAtEnd() { if (on) __hip_atomic_store(c, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
    } reset_at_end{ &tctr[t], tid == 0 };
    const float inv_hc = 1.0f / (float)hc;
    for (int i = tid; i < rows * kHcGTile; i += kThreads) {
        const int r = i / kHcGTile, n = i % kHcGTile;
        const float* pp = pt + i;
        float acc = pp[0];
        acc += pp[pstride];
        acc += pp[2 * pstride];
        acc += pp[3 * pstride];
        if (!itile) {
            const long k = (long)t * kHcGTile + n;
            if (k < lr) dout[(long)r * lr + k] = f2bf(siluf_(acc * inv_hc));
        } else if (n < hc && inj) {
            inj[(long)r * irow + n] = f2bf(2.0f * sigmoidf_(acc * inv_hc));
        }
    }
}

/* ============================================================== hc_read, kernel B3 (forms G and S)
 * Kernel B for forms G and S at lr 320: the up product as WMMA over d with W_up's exact quarter
 * scales, then the mix in each lane. Block b: channels 32b .. 32b + 31 of all streams; wave w:
 * channels 32b + 4w .. + 3 (16 W_up rows). RG: the step's rows (1..16). W_up and its scales load
 * before the chain wait. */
constexpr int kHcBCh = 32;                         /* channels a block */
template <int RG, bool CH, bool I8, int kLr = 320, bool F8 = true>
__device__ __forceinline__ void hc_up_w_body(
    const unsigned char* __restrict__ upv, long uld, const unsigned short* __restrict__ dbuf,
    const unsigned short* __restrict__ h, const float* __restrict__ w, const float* __restrict__ scalein,
    unsigned short* __restrict__ x, unsigned char* __restrict__ q, float* __restrict__ qs,
    unsigned char* __restrict__ rq, float* __restrict__ rqs, unsigned int* __restrict__ ctr,
    long rows, long n, long lr, long hrow, long xrow, long qrow, long srow, long rqrow, long rsrow,
    float wadd) {
    constexpr int hc = 4;
    constexpr int kQ = kLr / 4, kStepsQ = kQ / 16, kHalfQ = kQ / 2;
    __shared__ __attribute__((aligned(16))) unsigned short sd[RG * kLr];  /* d [RG][lr] */
    __shared__ float s_usc[F8 ? kWaves : 1][F8 ? 16 : 1][F8 ? 4 : 1];
    __shared__ unsigned s_arrived;
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int col = lane & 15, hh = lane >> 4;
    const long i0 = (long)blockIdx.x * kHcBCh;
    const long iw = i0 + 4 * wave;

    /* ---- constant operands before the chain wait: this lane's W_up row (m = col), its half of every quarter */
    [[maybe_unused]] HcU2 wc[F8 ? 4 : 1][F8 ? kStepsQ : 1];
    [[maybe_unused]] HcU4 wc16[!F8 ? 4 : 1][!F8 ? kStepsQ : 1];
    if constexpr (F8) {
        const unsigned char* wr = upv + ((long)(col & 3) * n + iw + (col >> 2)) * uld;
        if constexpr ((kStepsQ & 1) == 0 && (kHalfQ & 15) == 0) {
#pragma unroll
            for (int qq = 0; qq < 4; ++qq)
#pragma unroll
                for (int st = 0; st < kStepsQ; st += 2) {
                    const HcU4 q4 = *(const HcU4*)(wr + qq * kQ + kHalfQ * hh + 8 * st);
                    wc[qq][st]     = HcU2{ q4.x, q4.y };
                    wc[qq][st + 1] = HcU2{ q4.z, q4.w };
                }
        } else {
#pragma unroll
            for (int qq = 0; qq < 4; ++qq)
#pragma unroll
                for (int st = 0; st < kStepsQ; ++st) wc[qq][st] = *(const HcU2*)(wr + qq * kQ + kHalfQ * hh + 8 * st);
        }
        if (hh == 0) {
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) s_usc[wave][col][qq] = ((const float*)(wr + kLr))[qq];
        }
    } else {
        const unsigned short* wr16 = (const unsigned short*)upv + ((long)(col & 3) * n + iw + (col >> 2)) * uld;
#pragma unroll
        for (int qq = 0; qq < 4; ++qq)
#pragma unroll
            for (int st = 0; st < kStepsQ; ++st) wc16[qq][st] = *(const HcU4*)(wr16 + qq * kQ + kHalfQ * hh + 8 * st);
    }
    float wv[2][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int c = 0; c < hc; ++c) wv[a][c] = w[(long)c * n + iw + 2 * hh + a] + wadd;
    if constexpr (CH) r4d_chain_wait();

    /* ---- one batch: d (uint4, contiguous rows), the mix items' h and scales */
    constexpr int kD8 = RG * kLr / 8;
    constexpr int kMT = (RG + 15) / 16;
    const int rlim = (int)(rows < RG ? rows : RG);
    const int d8_live = rlim * (kLr / 8);
    uint4 dq[(kD8 + kThreads - 1) / kThreads];
#pragma unroll
    for (int i = 0; i < (kD8 + kThreads - 1) / kThreads; ++i) {
        const int k = tid + i * kThreads;
        dq[i] = k < d8_live ? ((const uint4*)dbuf)[k] : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int i = 0; i < (kD8 + kThreads - 1) / kThreads; ++i) {
        const int k = tid + i * kThreads;
        if (k < kD8) ((uint4*)sd)[k] = dq[i];
    }
    lds_barrier();

    /* Lanes past the step's rows take its last row, so every lane computes a real row and the
     * mix below needs no branch (see the store). */
    const float inv_hc = 1.0f / (float)hc;
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        const int r_cand = 16 * mt + col;
        const int rr = r_cand < rlim ? r_cand : rlim - 1;
        float sc[4];
        uint32_t hv2[4];
#pragma unroll
        for (int c = 0; c < hc; ++c) {
            sc[c] = scalein[(long)rr * kHcMax + c];
            hv2[c] = *(const uint32_t*)(h + (long)rr * hrow + (long)c * n + iw + 2 * hh);
        }
        float Npre[2][4];
#pragma unroll
        for (int c = 0; c < hc; ++c)
#pragma unroll
            for (int a = 0; a < 2; ++a)
                Npre[a][c] = nbf(bfw_f(a ? (hv2[c] >> 16) : (hv2[c] & 0xffffu)) * sc[c] * wv[a][c]);

        /* ---- the up product: per quarter five WMMA steps, folded with the quarter's scale */
        float U[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) U[e] = 0.0f;
        const unsigned short* dr = sd + (long)rr * kLr + kHalfQ * hh;
        if constexpr (F8) {
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                v8f D = {};
#pragma unroll
                for (int st = 0; st < kStepsQ; ++st) {
                    const uint4 b = *(const uint4*)(dr + qq * kQ + 8 * st);
                    D = mma(hcg_e4m3_v8bf(wc[qq][st].x, wc[qq][st].y), hcg_v8bf(b.x, b.y, b.z, b.w), D);
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) U[e] = fmaf(D[e], s_usc[wave][8 * hh + e][qq], U[e]);
            }
        } else {
            v8f D = {};
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
#pragma unroll
                for (int st = 0; st < kStepsQ; ++st) {
                    const uint4 b = *(const uint4*)(dr + qq * kQ + 8 * st);
                    D = mma(hcg_v8bf(wc16[qq][st].x, wc16[qq][st].y, wc16[qq][st].z, wc16[qq][st].w),
                            hcg_v8bf(b.x, b.y, b.z, b.w), D);
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) U[e] = D[e];
        }

        /* No branch on the lane between the WMMA and this store: ROCm 7.2's compiler (clang 22)
         * sinks the up product into a lane-divergent `if` around the store, where the WMMA runs
         * with part of EXEC off and returns garbage (NaN in x at one to twelve rows). Every lane
         * stores; a lane past the step's rows repeats its last row, bit for bit the value that
         * row's own lane stores. */
        float acc[2];
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            float d[hc], qv[hc];
            unsigned tie = 0xffffu;
            float dsum = 0.0f;
#pragma unroll
            for (int c = 0; c < hc; ++c) {
                d[c]  = 1.0f + __expf(-U[4 * a + c]);
                qv[c] = __builtin_amdgcn_rcpf(d[c]);
                const unsigned td = rcp_tie_dist(qv[c]);
                tie = td < tie ? td : tie;
                dsum += d[c];
            }
            if (__builtin_amdgcn_ballot_w32(tie < 3u || !(dsum < kRcpTop))) {
#pragma unroll
                for (int c = 0; c < hc; ++c) qv[c] = 1.0f / d[c];
            }
            acc[a] = 0.0f;
#pragma unroll
            for (int c = 0; c < hc; ++c) acc[a] += nbf(qv[c]) * Npre[a][c];
            acc[a] *= inv_hc;
        }
        *(uint32_t*)(x + (long)rr * xrow + iw + 2 * hh) = f2bf2(acc[0], acc[1]);
    }
    if ((!q && !rq) || !ctr) return;

    /* ---- the 128-channel group's last block quantises it */
    const int nb = kUpTB / kHcBCh;
    __threadfence();
    __syncthreads();
    const unsigned slot = (unsigned)(i0 / kUpTB);
    if (tid == 0)
        s_arrived = __hip_atomic_fetch_add(&ctr[slot], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    lds_barrier();
    if (s_arrived + 1u != (unsigned)nb) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const long base = (i0 / kUpTB) * kUpTB;
    for (int r = wave; r < RG && r < rows; r += kWaves) {
        const unsigned short* const xr = x + (long)r * xrow + base;
        const uint2 raw = *(const uint2*)(xr + lane * 4);
        const unsigned short* xs = reinterpret_cast<const unsigned short*>(&raw);
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = bf2f(xs[j]);
        if (q) {
            float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            m = r4d_wave_max(m);
            const float scq = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
            const float inv = 1.0f / scq;
            if (lane == 0) qs[(long)r * srow + base / kUpTB] = scq;
            const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
            *(unsigned*)(q + (long)r * qrow + base + lane * 4) = (unsigned)pk;
        }
        if (rq) hc_rot_group<I8>(v, lane, rq + (long)r * rqrow + base, rqs + (long)r * rsrow + base / kUpTB);
    }
    if (tid == 0) __hip_atomic_store(&ctr[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

#define R4D_HCW_PARAMS                                                                            \
    const unsigned char* __restrict__ upv, long uld, const unsigned short* __restrict__ dbuf,       \
    const unsigned short* __restrict__ h, const float* __restrict__ w,                            \
    const float* __restrict__ scalein, unsigned short* __restrict__ x, unsigned char* __restrict__ q, \
    float* __restrict__ qs, unsigned char* __restrict__ rq, float* __restrict__ rqs,              \
    unsigned int* __restrict__ ctr, long rows, long n, long lr, long hrow, long xrow, long qrow,  \
    long srow, long rqrow, long rsrow, float wadd
#define R4D_HCW_ARGS upv, uld, dbuf, h, w, scalein, x, q, qs, rq, rqs, ctr, rows, n, lr, hrow, xrow, \
    qrow, srow, rqrow, rsrow, wadd
/* The chained forms (r4dchain) wait inside the body, after the constant loads. */
template <int RG, bool I8, typename CH_, int LR = 320, bool F8 = true>
__global__ __launch_bounds__(kThreads) void hc_up_w_kernel(R4D_HCW_PARAMS) {
    hc_up_w_body<RG, CH_::on, I8, LR, F8>(R4D_HCW_ARGS);
    if constexpr (CH_::on) r4d_chain_done();
}
#undef R4D_HCW_ARGS
#undef R4D_HCW_PARAMS

#define R4D_HCG_PARAMS                                                                            \
    const unsigned short* __restrict__ h, const float* __restrict__ w,                            \
    const unsigned char* __restrict__ downv, long dld, const unsigned short* __restrict__ injw,   \
    unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,                          \
    float* __restrict__ scaleout, float* __restrict__ part, unsigned int* __restrict__ tctr,      \
    long lr, long hrow, long irow, float eps, float wadd, int ntd, long rows
#define R4D_HCG_ARGS h, w, downv, dld, injw, dout, inj, scaleout, part, tctr, lr, hrow, irow, eps,  \
    wadd, ntd, rows
template <int MT, typename CH_, long HCGN = kHcGN, bool F8 = true>
__global__ __launch_bounds__(kThreads) void hc_read_s_down_kernel(R4D_HCG_PARAMS) {
    hc_read_s_down_body<MT, CH_::on, HCGN, F8>(R4D_HCG_ARGS);
    if constexpr (CH_::on) r4d_chain_done();
}
template <int RG, typename CH_, long HCGN = kHcGN, bool F8 = true>
__global__ __launch_bounds__(kThreads) void hc_read_g_down_kernel(R4D_HCG_PARAMS) {
    hc_read_g_down_body<RG, CH_::on, HCGN, F8>(R4D_HCG_ARGS);
    if constexpr (CH_::on) r4d_chain_done();
}
#undef R4D_HCG_ARGS
#undef R4D_HCG_PARAMS

/* ============================================================== hc_read, A and B in one grid
 *
 * At decode, kernel A is mostly latency (its norm prologue and the L2 round trips around
 * its dots) with memory idle meanwhile, and kernel B cannot ask for W_up until A has ended. Run
 * together, B's 3.4 MB of W_up is read while A's prologue waits, and B's work after it is short.
 *
 * Roles are handed out by ticket, not block index: a block's first act is an atomic increment of
 * sync[0], and tickets below `na` run kernel A's body (then add one to sync[1]), the rest kernel
 * B's. A B block loads its W_up rows, then waits for sync[1] to reach `na`. Every block holding a
 * smaller ticket has already started, so the blocks it waits on are resident and finish whatever
 * the waiters do: no co-residency is assumed and none can deadlock. The last B block past the
 * wait clears the three counters for the next launch on this stream (stream order publishes it).
 * A wait that runs past half a second traps rather than hang the card or read a stale `d`; it
 * cannot happen with the counters in order.
 *
 * Bit-identical to the two launches: the same bodies, the same per-block work. */
template <int RG, bool I8, int RPT, int HCP, int PER, class CH, bool WR = false>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(9, 9)))
void hc_read_fused_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                          const void* __restrict__ downv, long dld,
                          const unsigned short* __restrict__ injw,
                          unsigned short* __restrict__ dbuf, unsigned short* __restrict__ inj,
                          float* __restrict__ scale, long ta, long irow, float eps,
                          const void* __restrict__ upv, long uld,
                          unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                          float* __restrict__ qs, unsigned char* __restrict__ rq,
                          float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                          long rows, long n, int hc, long lr, long hrow, long xrow,
                          long qrow, long srow, long rqrow, long rsrow, float wadd,
                          unsigned int* __restrict__ sync,
                          unsigned na, unsigned gxa, unsigned gxb, unsigned nb_all,
                          const unsigned short* yv = nullptr,
                          const unsigned short* injp = nullptr,
                          unsigned short* hstash = nullptr, long yrow = 0, long iprow = 0) {
    if (CH::on) r4d_chain_wait_vec();
    __shared__ unsigned s_ticket;
    if (threadIdx.x == 0)
        s_ticket = __hip_atomic_fetch_add(&sync[0], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    const unsigned tk = s_ticket;
    if (tk < na) {
        hc_read_a_body<true, HCP, PER, WR>(h, w, downv, dld, injw, dbuf, inj, scale, rows, n, hc,
                                           lr, ta, hrow, irow, eps, wadd, tk % gxa, tk / gxa,
                                           gxa - 1u, yv, injp, hstash, yrow, iprow);
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0)
            __hip_atomic_fetch_add(&sync[1], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
        const unsigned b = tk - na;
        /* hc_write_read: h' is in the stash (kernel A's publishing block wrote it before the
         * wait releases); this block reads its partition there and writes it back to `h`. */
        hc_up_mix_body<RG, true, I8, RPT, true>(upv, uld, dbuf, WR ? hstash : h, w, scale, x, q, qs,
                                                rq, rqs, ctr, rows, n, hc, lr,
                                                WR ? (long)hc * n : hrow, xrow, qrow, srow, rqrow,
                                                rsrow, wadd, b % gxb, b / gxb, sync, na, nb_all,
                                                WR ? (unsigned short*)h : nullptr, hrow);
    }
    if (CH::on) r4d_chain_done();
}

/* Row group size: the row count, up to eight. RG is a template parameter so `acc[RG]` stays in
 * registers. Every size from 1 to 8 is instantiated, so up to eight rows read the weight once
 * (a five-row verify split 4 + 1 would read W_up twice). Output bytes do not depend on RG.
 *
 * LDS bounds it: RG rows of `d` are RG*lr floats beside 4 KiB of staging, so a wide low rank gets
 * the largest group that fits rather than a launch failure. */
static inline long hc_up_rg(long long rows, long long lr) {
    constexpr long kLdsCap = 60 * 1024;          /* leave the 4 KiB of staging slots room */
    long rg = rows < 8 ? (rows > 1 ? (long)rows : 1) : 8;
    while (rg > 1 && (long long)rg * lr * (long long)sizeof(float) > kLdsCap) --rg;
    return rg;
}

static inline int hc_up_launch(const RadTensor* up, long uld, bool f8, const unsigned short* dbuf,
                               unsigned short* ubuf, long long rows, long long HN, long long lr,
                               RadStream stream) {
    int emit_rc = RAD_OK;
    const long rg = hc_up_rg(rows, lr);
    const dim3 grid((unsigned)((HN + kUpRows - 1) / kUpRows),
                    (unsigned)((rows + rg - 1) / rg));
    const unsigned lds = (unsigned)(rg * lr * sizeof(float));
    const void* upp = up->data;
#define HC_UP1_CASE(RG_, F8_)                                                                    \
    emit_rc = R4D_EMIT(stream, (hc_up_kernel<RG_, F8_>), grid, dim3(kThreads), lds, upp, uld,    \
                       dbuf, ubuf, (long)rows, (long)HN, (long)lr)
    switch (rg) {
        case 8:  if (f8) HC_UP1_CASE(8, true); else HC_UP1_CASE(8, false); break;
        case 7:  if (f8) HC_UP1_CASE(7, true); else HC_UP1_CASE(7, false); break;
        case 6:  if (f8) HC_UP1_CASE(6, true); else HC_UP1_CASE(6, false); break;
        case 5:  if (f8) HC_UP1_CASE(5, true); else HC_UP1_CASE(5, false); break;
        case 4:  if (f8) HC_UP1_CASE(4, true); else HC_UP1_CASE(4, false); break;
        case 3:  if (f8) HC_UP1_CASE(3, true); else HC_UP1_CASE(3, false); break;
        case 2:  if (f8) HC_UP1_CASE(2, true); else HC_UP1_CASE(2, false); break;
        default: if (f8) HC_UP1_CASE(1, true); else HC_UP1_CASE(1, false); break;
    }
#undef HC_UP1_CASE
    return emit_rc;
}

/* Rows of W_up a thread (hc_up_mix_kernel's RPT), where the wider workgroup's channels
 * still divide a scale group and the width. Two: at Flash-Next's shape (cold caches, the fused
 * form at one, two and four rows) two beats one at every row count, and four runs past the
 * register budget and loses to two. */
constexpr int kUpRpt = 2;
static inline int hc_up_rpt(bool f8, int hc, long n) {
    int rpt = f8 ? kUpRpt : 1;
    while (rpt > 1 && ((kUpRows * rpt) % hc || kUpTB % ((kUpRows * rpt) / hc) ||
                       n % ((kUpRows * rpt) / hc)))
        rpt >>= 1;
    return rpt;
}

/* ============================================================== the two-grid decode kernels
 *
 * hc_read's decode path as two launches: kernel A, then the up-mix kernel in a second launch, and
 * the tiled up-mix with its K passes unpipelined. r4d_hc_read_pin_decode(1) selects them, so
 * r4d_selftest can compare the served forms against them byte for byte and --perfhc can time both
 * from one build. They are the reference for that comparison; keep them as they are. */
static int g_hc_decode_form = 0;

template <bool F8>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(F8 ? 9 : 1, F8 ? 9 : 16)))
void hc_read_a_2grid_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                      const void* __restrict__ downv, long dld,
                      const unsigned short* __restrict__ injw,
                      unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                      float* __restrict__ scaleout,
                      long rows, long n, int hc, long lr, long ta, long hrow, long irow,
                      float eps, float wadd) {
    extern __shared__ unsigned short sN[];          /* [hc * n], transposed per 256-element chunk */
    __shared__ float s_part[kWaves][kHcMax];
    __shared__ float s_scale[kHcMax];
    /* One 256-entry staging slot per wave (4 KiB); no barrier, a wave uses only its own. */
    __shared__ unsigned short s_stage[kWaves][kWave * 8];
    static_assert(sizeof(s_part) + sizeof(s_scale) + sizeof(s_stage) == kHcReadAStaticLds,
                  "the launcher sizes N's allocation against this kernel's static LDS");

    constexpr long kPer = kWave * 8;

    const long r  = blockIdx.x;
    if (r >= rows) return;
    const long HN = (long)hc * n;
    /* The inject gains get a block of their own for load balance. With ta = kWaves every wave does
     * one dot over HN; adding the gains to a column-owning block would give its waves a second
     * one, and that slowest block would set the kernel's duration. So the grid is one wider and
     * the last block owns no columns. */
    const bool pub = (blockIdx.y == gridDim.y - 1);
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const unsigned short* hp = h + r * hrow;
    const unsigned short* __restrict__ down = (const unsigned short*)downv;

    /* The transposed layout follows from the shape: the chunk must sit inside one sub-stream
     * (n % 256) and every 16-byte group be aligned in LDS and in `h`; otherwise the plain layout,
     * with the same N. The E4M3 dot reads N in natural order, so only the bf16 form transposes. */
    const bool swz = !F8 && (n % kPer == 0) && (((uintptr_t)hp   & 15u) == 0u)
                  && (((uintptr_t)down & 15u) == 0u)
                  && (!injw || ((uintptr_t)injw & 15u) == 0u);

    /* ---- sums of squares, one stream at a time, straight from `h`. One stream at a time keeps
     * the accumulator a scalar; an array indexed by runtime `hc` would live in scratch.
     *
     * This prologue is latency-bound, not traffic-bound: 20 KiB against the block's 320 KiB of
     * W_down, yet 6.7 of the kernel's 18.7 us at the decode grid, because ten dependent iterations
     * wait on loads with nothing else resident. Issuing kPreSs iterations' loads first turns eight
     * serial latencies into one, bit-identically. Wider loads (these bytes are served from the
     * 64 MB last-level cache, not DRAM), reading `h` once instead of twice, and deeper prefetch
     * were all measured as no gain. */
    constexpr int kPreSs = 8;      // n / kThreads is 10 a stream at this shape, and 12 spills
    for (int c = 0; c < hc; ++c) {
        const long cb = (long)c * n;
        float acc = 0.0f;
        long  i = tid;
        for (; i + (long)(kPreSs - 1) * kThreads < n; i += (long)kPreSs * kThreads) {
            uint32_t hv[kPreSs];
#pragma unroll
            for (int p = 0; p < kPreSs; ++p) hv[p] = bfw(hp + cb + i + (long)p * kThreads);
#pragma unroll
            for (int p = 0; p < kPreSs; ++p) { const float v = bfw_f(hv[p]); acc += v * v; }
        }
        for (; i < n; i += kThreads) { const float v = bf2f(hp[cb + i]); acc += v * v; }
        acc = wave_sum(acc);
        if (lane == 0) s_part[wave][c] = acc;
    }
    __syncthreads();
    if (tid < hc) {
        float ss = 0.0f;
        for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
        s_scale[tid] = __frsqrt_rn(ss / (float)n + eps);
        /* One workgroup publishes; the others compute the identical value. */
        if (pub && scaleout) scaleout[r * kHcMax + tid] = s_scale[tid];
    }
    __syncthreads();

    /* ---- N into LDS, narrowed to bf16 where the reference narrows it. Looped per stream rather
     * than computing `j / n`, a 64-bit integer division per element (a software sequence here). */
    for (int c = 0; c < hc; ++c) {
        const long  cb = (long)c * n;
        const float sc = s_scale[c];
        if (swz) {
            /* A thread owns one (chunk, lane) group: logical elements `lane + 32t`, one 16-byte
             * store at physical `q`. A wave covers one chunk, so `ch` is wave-uniform and the
             * `h` and `w` reads stay coalesced. */
            for (long base = 0; base < n; base += (long)kThreads * 8) {
                const long q = base + (long)tid * 8;
                if (q >= n) break;
                const long ch = cb + (q & ~(kPer - 1));
                float out[8];
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const long li = ch + lane + (long)t * kWave;
                    out[t] = bfw_f(bfw(hp + li)) * sc * (w[li] + wadd);
                }
                *(uint4*)(sN + cb + q) = f2bf8(out);
            }
        } else {
            constexpr int kPreScale = 8;
            long i = tid;
            for (; i + (long)(kPreScale - 1) * kThreads < n; i += (long)kPreScale * kThreads) {
                float          wv[kPreScale];
                uint32_t       hv[kPreScale];
#pragma unroll
                for (int p = 0; p < kPreScale; ++p) {
                    wv[p] = w[cb + i + (long)p * kThreads];
                    hv[p] = bfw(hp + cb + i + (long)p * kThreads);
                }
#pragma unroll
                for (int p = 0; p < kPreScale; ++p)
                    sN[cb + i + (long)p * kThreads] = f2bf(bfw_f(hv[p]) * sc * (wv[p] + wadd));
            }
            for (; i < n; i += kThreads)
                sN[cb + i] = f2bf(bf2f(hp[cb + i]) * sc * (w[cb + i] + wadd));
        }
    }
    __syncthreads();

    /* ---- this workgroup's columns of W_down, one wave per column. */
    const float inv_hc = 1.0f / (float)hc;
    const long  k0 = (long)blockIdx.y * ta;
    for (long k = k0 + wave; k < k0 + ta && k < lr; k += kWaves) {
        float acc;
        if constexpr (F8) {
            acc = hc8_dot_down<kDotU>(sN, (const unsigned char*)downv + k * dld, HN, lane);
        } else {
            const unsigned short* wr = down + k * HN;
            acc = swz ? wave_dot_swz<kDotU>(sN, wr, HN, lane)
                      : wave_dot_lds<kDotU>(sN, wr, HN, lane, s_stage[wave]);
        }
        acc = wave_sum(acc);
        if (lane == 0) dout[r * lr + k] = f2bf(siluf_(acc * inv_hc));
    }

    /* ---- the inject gains, on the block that owns no columns and already holds N. */
    if (pub && injw && inj) {
        for (int c = wave; c < hc; c += kWaves) {
            const unsigned short* wr = injw + (long)c * HN;
            float acc = swz ? wave_dot_swz<kDotU>(sN, wr, HN, lane)
                            : wave_dot_lds<kDotU>(sN, wr, HN, lane, s_stage[wave]);
            acc = wave_sum(acc);
            if (lane == 0) inj[r * irow + c] = f2bf(2.0f * sigmoidf_(acc * inv_hc));
        }
    }
}

template <int RG, bool F8, bool I8 = false>
__global__ __launch_bounds__(kThreads)
void hc_up_mix_2grid_kernel(const void* __restrict__ upv, long uld,
                      const unsigned short* __restrict__ dbuf,
                      const unsigned short* __restrict__ h, const float* __restrict__ w,
                      const float* __restrict__ scalein,
                      unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                      float* __restrict__ qs, unsigned char* __restrict__ rq,
                      float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                      long rows, long n, int hc, long lr, long hrow, long xrow,
                      long qrow, long srow, long rqrow, long rsrow, float wadd) {
    extern __shared__ float sd[];                   /* [RG * lr] */
    __shared__ unsigned short s_stage[kWaves][kWave * 8];   /* wave_dot_lds, one slot a wave */
    __shared__ unsigned short s_u[RG * kUpRows];
    const unsigned short* __restrict__ up = (const unsigned short*)upv;
    const long r0 = (long)blockIdx.y * RG;
    if (r0 >= rows) return;
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int  ipb = kUpRows / hc;                  /* channels this workgroup owns */
    const long i0  = (long)blockIdx.x * ipb;

    for (long k = tid; k < (long)RG * lr; k += kThreads) {
        const long r = k / lr;
        sd[k] = (r0 + r < rows) ? bf2f(dbuf[(r0 + r) * lr + (k - r * lr)]) : 0.0f;
    }
    __syncthreads();

    /* Row t of this workgroup's slice of W_up is sub-stream t / ipb of channel i0 + t % ipb. The
     * E4M3 form takes each row four threads at a time, as in hc_up_kernel. */
    if constexpr (F8) {
        static_assert(kUpRows * 4 == kThreads, "four threads a row of W_up");
        const int  t = tid >> 2, q4 = tid & 3;
        const long j = (long)(t / ipb) * n + i0 + t % ipb;
        float acc[RG];
        hc8_dot_up<RG>(sd, lr, (const unsigned char*)upv + j * uld, q4, acc);
#pragma unroll
        for (int r = 0; r < RG; ++r)
            if (q4 == 0) s_u[r * kUpRows + t] = f2bf(sigmoidf_(acc[r]));
    } else {
        for (int t = wave; t < kUpRows; t += kWaves) {
            const long j = (long)(t / ipb) * n + i0 + t % ipb;
            float acc[RG];
            wave_dot_lds_rows<RG>(sd, lr, up + j * lr, lr, lane, s_stage[wave], acc);
#pragma unroll
            for (int r = 0; r < RG; ++r) {
                const float a = wave_sum(acc[r]);
                if (lane == 0) s_u[r * kUpRows + t] = f2bf(sigmoidf_(a));
            }
        }
    }
    __syncthreads();

    const float inv_hc = 1.0f / (float)hc;
    for (int idx = tid; idx < RG * ipb; idx += kThreads) {
        const int  rl = idx / ipb, ii = idx - rl * ipb;
        const long r  = r0 + rl;
        if (r >= rows) continue;
        const long i = i0 + ii;
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const long j = (long)c * n + i;
            const float Nv = nbf(bf2f(h[r * hrow + j]) * scalein[r * kHcMax + c]
                                 * (w[j] + wadd));
            acc += bf2f(s_u[rl * kUpRows + c * ipb + ii]) * Nv;
        }
        acc *= inv_hc;
        x[r * xrow + i] = f2bf(acc);
    }
    if ((!q && !rq) || !ctr) return;

    /* The group's last workgroup quantises it: kUpTB / ipb of them cover one group of a row group. */
    const int nb = kUpTB / ipb;
    __threadfence();
    __syncthreads();
    __shared__ unsigned int s_arrived;
    const unsigned slot = blockIdx.y * (unsigned)(n / kUpTB) + (unsigned)(i0 / kUpTB);
    if (tid == 0)
        s_arrived = __hip_atomic_fetch_add(&ctr[slot], 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (s_arrived + 1u != (unsigned)nb) return;
    if (tid == 0)
        __hip_atomic_store(&ctr[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();

    /* One wave per row (RG <= wave count); a lane takes four of the group's 128 channels, one
     * packed dword of codes. */
    if (wave >= RG) return;
    const long r = r0 + wave;
    if (r >= rows) return;
    const long base = (i0 / kUpTB) * kUpTB;
    const unsigned short* const xr = x + r * xrow + base;
    if (q) {
        float m = 0.0f;
        for (int t = lane; t < kUpTB; t += kWave) m = fmaxf(m, fabsf(bf2f(xr[t])));
        m = r4d_wave_max(m);
        const float sc  = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
        const float inv = 1.0f / sc;
        if (lane == 0) qs[r * srow + base / kUpTB] = sc;
        for (int d = lane; d < kUpTB / 4; d += kWave) {
            const int c4 = d * 4;
            const uint32_t pk = q8_pack4<I8>(bf2f(xr[c4 + 0]), bf2f(xr[c4 + 1]), bf2f(xr[c4 + 2]),
                                             bf2f(xr[c4 + 3]), inv);
            *(unsigned*)(q + r * qrow + base + c4) = (unsigned)pk;
        }
    }
    if (rq) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = bf2f(xr[lane * 4 + j]);
        hc_rot_group<I8>(v, lane, rq + r * rqrow + base, rqs + r * rsrow + base / kUpTB);
    }
}

static inline int hc_up_mix_2grid_launch(const RadTensor* up, long uld, bool f8, bool i8,
                                        const unsigned short* dbuf,
                                        const unsigned short* h, const float* w, const float* scale,
                                        unsigned short* x, unsigned char* q, float* qs,
                                        unsigned char* rq, float* rqs,
                                        unsigned int* ctr, long long rows, long long n, int hc,
                                        long long lr, long long hrow, long long xrow, long long qrow,
                                        long long srow, long long rqrow, long long rsrow, float wadd,
                                        RadStream stream) {
    int emit_rc = RAD_OK;
    const long rg = hc_up_rg(rows, lr);
    const dim3 grid((unsigned)(n / (kUpRows / hc)), (unsigned)((rows + rg - 1) / rg));
    const unsigned lds = (unsigned)(rg * lr * sizeof(float));
    const void* upp = up->data;
#define HC_UPMIX_CASE3(RG_, F8_, I8_)                                                            \
    emit_rc = R4D_EMIT(stream, (hc_up_mix_2grid_kernel<RG_, F8_, I8_>), grid, dim3(kThreads), lds,     \
                       upp, uld, dbuf, h, w, scale, x, q, qs, rq, rqs, ctr, (long)rows, (long)n,  \
                       hc,                                                                        \
                       (long)lr, (long)hrow, (long)xrow, (long)qrow, (long)srow, (long)rqrow,     \
                       (long)rsrow, wadd)
#define HC_UPMIX_CASE(RG_, F8_)                                                                  \
    do { if (i8) HC_UPMIX_CASE3(RG_, F8_, true); else HC_UPMIX_CASE3(RG_, F8_, false); } while (0)
    switch (rg) {
        case 8:  if (f8) HC_UPMIX_CASE(8, true); else HC_UPMIX_CASE(8, false); break;
        case 7:  if (f8) HC_UPMIX_CASE(7, true); else HC_UPMIX_CASE(7, false); break;
        case 6:  if (f8) HC_UPMIX_CASE(6, true); else HC_UPMIX_CASE(6, false); break;
        case 5:  if (f8) HC_UPMIX_CASE(5, true); else HC_UPMIX_CASE(5, false); break;
        case 4:  if (f8) HC_UPMIX_CASE(4, true); else HC_UPMIX_CASE(4, false); break;
        case 3:  if (f8) HC_UPMIX_CASE(3, true); else HC_UPMIX_CASE(3, false); break;
        case 2:  if (f8) HC_UPMIX_CASE(2, true); else HC_UPMIX_CASE(2, false); break;
        default: if (f8) HC_UPMIX_CASE(1, true); else HC_UPMIX_CASE(1, false); break;
    }
#undef HC_UPMIX_CASE
#undef HC_UPMIX_CASE3
    return emit_rc;
}

/* hc_up_mix_kernel's launch: hc_up's row group; counter slots are (rows / rg) row groups of
 * n / kUpTB scale groups. */
static inline int hc_up_mix_launch(const RadTensor* up, long uld, bool f8, bool i8,
                                   const unsigned short* dbuf,
                                   const unsigned short* h, const float* w, const float* scale,
                                   unsigned short* x, unsigned char* q, float* qs,
                                   unsigned char* rq, float* rqs,
                                   unsigned int* ctr, long long rows, long long n, int hc,
                                   long long lr, long long hrow, long long xrow, long long qrow,
                                   long long srow, long long rqrow, long long rsrow, float wadd,
                                   RadStream stream, unsigned short* hout = nullptr,
                                   long long horow = 0, bool chain = false) {
    if (g_hc_decode_form == 1)
        return hc_up_mix_2grid_launch(up, uld, f8, i8, dbuf, h, w, scale, x, q, qs, rq, rqs, ctr,
                                     rows, n, hc, lr, hrow, xrow, qrow, srow, rqrow, rsrow, wadd,
                                     stream);
    int emit_rc = RAD_OK;
    const long rg = hc_up_rg(rows, lr);
    const int rpt = hc_up_rpt(f8, hc, n);
    const dim3 grid((unsigned)(n / (kUpRows * rpt / hc)), (unsigned)((rows + rg - 1) / rg));
    const unsigned lds = (unsigned)(rg * lr * sizeof(float));
    const void* upp = up->data;
#define HC_UPMIX_E(RG_, F8_, I8_, RPT_, CH_)                                                     \
    emit_rc = R4D_EMIT(stream, (hc_up_mix_kernel<RG_, F8_, I8_, RPT_, CH_>), grid,               \
                       dim3(kThreads), lds, upp, uld, dbuf, h, w, scale, x, q, qs, rq, rqs, ctr, \
                       (long)rows, (long)n, hc, (long)lr, (long)hrow, (long)xrow, (long)qrow,    \
                       (long)srow, (long)rqrow, (long)rsrow, wadd, hout, (long)horow)
#define HC_UPMIX_K(RG_, F8_, I8_, RPT_)                                                          \
    do {                                                                                         \
        if (chain) HC_UPMIX_E(RG_, F8_, I8_, RPT_, r4dchain);                                    \
        else       HC_UPMIX_E(RG_, F8_, I8_, RPT_, R4dUnchained);                                \
    } while (0)
#define HC_UPMIX_F8(RG_, I8_)                                                                    \
    do { if (rpt == 2) HC_UPMIX_K(RG_, true, I8_, 2); else HC_UPMIX_K(RG_, true, I8_, 1); } while (0)
#define HC_UPMIX_CASE(RG_)                                                                       \
    do { if (f8) { if (i8) HC_UPMIX_F8(RG_, true); else HC_UPMIX_F8(RG_, false); }               \
         else if (i8) HC_UPMIX_K(RG_, false, true, 1); else HC_UPMIX_K(RG_, false, false, 1); } while (0)
    switch (rg) {
        case 8:  HC_UPMIX_CASE(8); break;
        case 7:  HC_UPMIX_CASE(7); break;
        case 6:  HC_UPMIX_CASE(6); break;
        case 5:  HC_UPMIX_CASE(5); break;
        case 4:  HC_UPMIX_CASE(4); break;
        case 3:  HC_UPMIX_CASE(3); break;
        case 2:  HC_UPMIX_CASE(2); break;
        default: HC_UPMIX_CASE(1); break;
    }
#undef HC_UPMIX_CASE
#undef HC_UPMIX_F8
#undef HC_UPMIX_K
#undef HC_UPMIX_E
    return emit_rc;
}

/* ============================================================== hc_read, kernel B2
 *
 * `x = mean_c( u[c] * N[c] )` for this workgroup's 128 channels, plus their fp8 codes: 128 is one
 * scale group, so the amax needs no second pass.
 *
 * N is rebuilt from `h` and kernel A's published scales (512 elements here, against 20 KiB to
 * carry the whole row). */
template <bool I8 = false>
__global__ __launch_bounds__(kThreads)
void hc_mix_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                   const unsigned short* __restrict__ ubuf, const float* __restrict__ scalein,
                   unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                   float* __restrict__ qs, unsigned char* __restrict__ rq,
                   float* __restrict__ rqs,
                   long rows, long n, int hc, long hrow, long xrow,
                   long qrow, long srow, long rqrow, long rsrow, float wadd) {
    __shared__ float s_x[kUpTB];
    __shared__ float s_amax[kWaves];

    const long r = blockIdx.x;
    if (r >= rows) return;
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long i0  = (long)blockIdx.y * kUpTB;
    const long hn  = (long)hc * n;

    const float inv_hc = 1.0f / (float)hc;
    if (tid < kUpTB) {
        const long i = i0 + tid;
        float acc = 0.0f;
        if (i < n) {
            for (int c = 0; c < hc; ++c) {
                const long j = (long)c * n + i;
                const float Nv = nbf(bf2f(h[r * hrow + j]) * scalein[r * kHcMax + c]
                                     * (w[j] + wadd));
                acc += bf2f(ubuf[r * hn + j]) * Nv;
            }
            acc *= inv_hc;
            x[r * xrow + i] = f2bf(acc);
        }
        s_x[tid] = acc;
    }
    if (!q && !rq) return;
    __syncthreads();

    /* Quantise what was written: `s_x` is narrowed to bf16 first, as the reference reads it back. */
    if (q) {
        float m = 0.0f;
        for (int t = tid; t < kUpTB; t += kThreads) m = fmaxf(m, fabsf(nbf(s_x[t])));
        m = r4d_wave_max(m);
        if (lane == 0) s_amax[wave] = m;
        __syncthreads();
        float amax = 0.0f;
        for (int k = 0; k < kWaves; ++k) amax = fmaxf(amax, s_amax[k]);
        const float sc  = amax > 0.0f ? amax * (1.0f / q8_top<I8>()) : 1.0f;
        const float inv = 1.0f / sc;
        if (tid == 0) qs[r * srow + blockIdx.y] = sc;
        /* Four codes per lane packed into one dword, as in r4d_quant_act_fp8. */
        if (tid < kUpTB / 4) {
            const long c0 = i0 + (long)tid * 4;
            float v[4];
            for (int j = 0; j < 4; ++j) v[j] = (c0 + j) < n ? nbf(s_x[tid * 4 + j]) : 0.0f;
            const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
            if (c0 < n) *(unsigned*)(q + r * qrow + c0) = (unsigned)pk;
        }
    }
    /* The rotated codes from the same narrowed values; the launch requires whole groups. */
    if (rq && wave == 0) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = nbf(s_x[lane * 4 + j]);
        hc_rot_group<I8>(v, lane, rq + r * rqrow + i0, rqs + r * rsrow + blockIdx.y);
    }
}


}  // namespace

namespace r4d_hc {
__attribute__((visibility("hidden"))) unsigned int* hc_mix_ctr(RadStream s) {
    /* A lock a device: zeroing a block waits for the card, and under tensor parallelism the card
     * can be inside an all-reduce whose other half the peer rank has yet to issue, so a peer's
     * first call must not wait behind this card's (see split_ctr). */
    static std::mutex m[16];
    constexpr int kSlots = 64;
    struct Slot { std::atomic<RadStream> key{nullptr}; std::atomic<unsigned int*> ctr{nullptr}; };
    static Slot slot[16][kSlots];
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return nullptr;
    for (int i = 0; i < kSlots; ++i) {
        unsigned int* const p = slot[dev][i].ctr.load(std::memory_order_acquire);
        if (p && slot[dev][i].key.load(std::memory_order_relaxed) == s) return p;
    }
    std::lock_guard<std::mutex> lk(m[dev]);
    for (int i = 0; i < kSlots; ++i) {
        unsigned int* const p = slot[dev][i].ctr.load(std::memory_order_relaxed);
        if (p && slot[dev][i].key.load(std::memory_order_relaxed) == s) return p;
    }
    int fi = -1;
    for (int i = 0; i < kSlots; ++i)
        if (slot[dev][i].ctr.load(std::memory_order_relaxed) == nullptr) { fi = i; break; }
    if (fi < 0) return nullptr;
    void* p = nullptr;
    if (hipMalloc(&p, (size_t)(kMaxMixCtr + kHcSyncCtr) * sizeof(unsigned int)) != hipSuccess)
        return nullptr;
    /* Zero before any launch reads it. In the engine hipMemset is the AQL backend's and has
     * finished when it returns (core/device/aql.cpp); under HIP's own runtime (r4d_selftest) it
     * runs on the null stream, which a non-blocking stream does not wait for, so wait here. */
    if (hipMemset(p, 0, (size_t)(kMaxMixCtr + kHcSyncCtr) * sizeof(unsigned int)) != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess) {
        (void)hipFree(p);
        return nullptr;
    }
    slot[dev][fi].key.store(s, std::memory_order_relaxed);
    slot[dev][fi].ctr.store((unsigned int*)p, std::memory_order_release);
    return (unsigned int*)p;
}


}  // namespace r4d_hc

using namespace r4d_hc;

// ============================================================== the plugin ABI entry points

enum { HCE_X = 0, HCE_H };
enum { HCW_Y = 0, HCW_INJ, HCW_H };
enum { HCR_H = 0, HCR_W, HCR_DOWN, HCR_UP, HCR_INJW, HCR_X, HCR_INJ, HCR_Q, HCR_S, HCR_RQ, HCR_RS };

/* LDS for kernel A's bf16 N beside its static planes: gfx1201 gives a workgroup 64 KiB, so N gets
 * 64 KiB less kHcReadAStaticLds (30576 elements). The row table claims `n <= 7552` and `hc <= 4`
 * (30208); the shim refuses larger shapes instead of failing the launch. */
static const long kHcLdsMaxHN = (65536 - kHcReadAStaticLds) / (long)sizeof(unsigned short);

static int hc_common(const RadArgs* a, const RadTensor* h, long long* rows, long long* n,
                     long long* hc, long long* hrow, long long hc_min = 2) {
    *n  = r4d_geti_or(a, "n", 0);
    *hc = r4d_geti_or(a, "hc", 0);
    if (*n <= 0 || *hc < hc_min || *hc > kHcMax) return R4D_NO(RAD_E_SHAPE);
    const long long HN = *n * *hc;
    *hrow = r4d_rows_pitch(h, HN, rows);
    if (*hrow < 0 || *rows <= 0) return R4D_NO(RAD_E_STRIDE);
    return RAD_OK;
}

extern "C" int r4d_rad_hc_enter(const RadArgs* a, RadStream s) {
    const RadTensor* x = r4d_opt(a, HCE_X);
    const RadTensor* h = r4d_opt(a, HCE_H);
    if (!x || !h) return R4D_NO(RAD_E_INVAL);
    R4D_DT(x, RAD_BF16); R4D_DT(h, RAD_BF16);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    long long xrows = 0;
    const long long xrow = r4d_rows_pitch(x, n, &xrows);
    if (xrow < 0 || xrows < rows) return R4D_NO(RAD_E_STRIDE);

    const bool vec8_e = (n & 7) == 0 && (xrow & 7) == 0 && (hrow & 7) == 0
                        && (((uintptr_t)x->data & 15u) == 0u) && (((uintptr_t)h->data & 15u) == 0u);
    const unsigned blocks = (unsigned)(((vec8_e ? n / 8 : n) + kThreads - 1) / kThreads);
    const bool ch_e = r4d_geti_or(a, "chain", 0) != 0 && rows <= 64;
    const unsigned gx_e = ch_e ? (unsigned)rows
                               : r4d_cliff_rows((uint32_t)rows, blocks, (uint32_t)(kThreads / 32u));
    const int emit_rc = ch_e
        ? R4D_EMIT(s, hc_enter_kernel<r4dchain>, dim3(gx_e, blocks), dim3(kThreads), 0,
                   (const unsigned short*)x->data, (unsigned short*)h->data,
                   (long)rows, (long)n, (int)hc, (long)xrow, (long)hrow)
        : R4D_EMIT(s, hc_enter_kernel<R4dUnchained>, dim3(gx_e, blocks), dim3(kThreads), 0,
                   (const unsigned short*)x->data, (unsigned short*)h->data,
                   (long)rows, (long)n, (int)hc, (long)xrow, (long)hrow);
    if (emit_rc != RAD_OK) return R4D_NO(emit_rc);
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

extern "C" int r4d_rad_hc_write(const RadArgs* a, RadStream stream) {
    const RadTensor* y   = r4d_opt(a, HCW_Y);
    const RadTensor* inj = r4d_opt(a, HCW_INJ);
    const RadTensor* h   = r4d_opt(a, HCW_H);
    if (!y || !inj || !h) return R4D_NO(RAD_E_INVAL);
    R4D_DT(y, RAD_BF16); R4D_DT(inj, RAD_BF16); R4D_DT(h, RAD_BF16);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    long long yrows = 0, irows = 0;
    const long long yrow = r4d_rows_pitch(y, n, &yrows);
    const long long irow = r4d_rows_pitch(inj, hc, &irows);
    if (yrow < 0 || irow < 0 || yrows < rows || irows < rows) return R4D_NO(RAD_E_STRIDE);

    const bool vec8_w = (n & 7) == 0 && (yrow & 7) == 0 && (hrow & 7) == 0
                        && (((uintptr_t)y->data & 15u) == 0u) && (((uintptr_t)h->data & 15u) == 0u);
    const unsigned blocks_w = (unsigned)(((vec8_w ? n / 8 : n) + kThreads - 1) / kThreads);
#define R4D_HCW(CH_)                                                                             \
    R4D_EMIT(stream, hc_write_kernel<CH_>, dim3((unsigned)rows, blocks_w), dim3(kThreads), 0,    \
             (const unsigned short*)y->data, (const unsigned short*)inj->data,                   \
             (unsigned short*)h->data, (long)rows, (long)n, (int)hc, (long)yrow, (long)irow,     \
             (long)hrow)
    const int rc_emit = (r4d_geti_or(a, "chain", 0) != 0 && rows <= 64) ? R4D_HCW(r4dchain)
                                                                        : R4D_HCW(R4dUnchained);
#undef R4D_HCW
    return rc_emit;
}

enum { HCP_H = 0, HCP_V, HCP_ON };

/* The control vector's projection. `v` is one layer's unit direction, [n], used for EVERY stream
 * (the dot is per stream against the same direction): a [hc, n] table is refused here rather than
 * read as one direction a stream, which is what a per-stream offset would silently do. */
extern "C" int r4d_rad_hc_project(const RadArgs* a, RadStream stream) {
    const RadTensor* h  = r4d_opt(a, HCP_H);
    const RadTensor* v  = r4d_opt(a, HCP_V);
    const RadTensor* on = r4d_opt(a, HCP_ON);
    if (!h || !v || !on) return R4D_NO(RAD_E_INVAL);
    R4D_DT(h, RAD_BF16); R4D_DT(v, RAD_F32); R4D_DT(on, RAD_I32);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    /* hc_min 1, unlike every other caller: this op steers a plain residual stream (inkling2,
     * qwen35, gemma4), where the stream loop's single pass is the wanted projection/addition. */
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1);
    if (rc != RAD_OK) return rc;
    const long long vsep = r4d_geti_or(a, "vsep", 0);
    if (vsep != 0 && vsep != n) return R4D_NO(RAD_E_SHAPE);
    long long vrows = 0, onrows = 0;
    if (r4d_rows_pitch(v, n, &vrows) < 0 || (vsep == 0 ? vrows != 1 : vrows < hc))
        return R4D_NO(RAD_E_STRIDE);
    if (r4d_rows_pitch(on, 1, &onrows) < 0 || onrows < rows) return R4D_NO(RAD_E_STRIDE);

    return R4D_EMIT(stream, hc_project_kernel, dim3((unsigned)rows, (unsigned)hc), dim3(kThreads),
                    0, (unsigned short*)h->data, (const float*)v->data,
                    (const int32_t*)on->data, (long)rows, (long)n, (long)hrow, (long)vsep,
                    (float)r4d_getf(a, "scale", 1.0));
}

/* The mean form takes hc_project's operands and one direction for every stream. */
extern "C" int r4d_rad_hc_project_mean(const RadArgs* a, RadStream stream) {
    const RadTensor* h  = r4d_opt(a, HCP_H);
    const RadTensor* v  = r4d_opt(a, HCP_V);
    const RadTensor* on = r4d_opt(a, HCP_ON);
    if (!h || !v || !on) return R4D_NO(RAD_E_INVAL);
    R4D_DT(h, RAD_BF16); R4D_DT(v, RAD_F32); R4D_DT(on, RAD_I32);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1);
    if (rc != RAD_OK) return rc;
    long long vrows = 0, onrows = 0;
    if (r4d_rows_pitch(v, n, &vrows) < 0 || vrows != 1) return R4D_NO(RAD_E_STRIDE);
    if (r4d_rows_pitch(on, 1, &onrows) < 0 || onrows < rows) return R4D_NO(RAD_E_STRIDE);

    return R4D_EMIT(stream, hc_project_mean_kernel, dim3((unsigned)rows), dim3(kThreads), 0,
                    (unsigned short*)h->data, (const float*)v->data, (const int32_t*)on->data,
                    (long)rows, (long)n, (int)hc, (long)hrow, (float)r4d_getf(a, "scale", 1.0));
}

extern "C" int r4d_rad_hc_cast_route(const RadArgs* a, RadStream stream) {
    const RadTensor* h           = r4d_opt(a, 0);
    const RadTensor* rtbl        = r4d_opt(a, 1);
    const RadTensor* on          = r4d_opt(a, 2);
    const RadTensor* seq_route   = r4d_opt(a, 3);
    const RadTensor* ood_basis   = r4d_opt(a, 4);
    const RadTensor* ood_inv_std = r4d_opt(a, 5);
    const RadTensor* trace_out   = r4d_opt(a, 6);
    if (!h || !rtbl || !on || !seq_route) return R4D_NO(RAD_E_INVAL);
    R4D_DT(h, RAD_BF16); R4D_DT(rtbl, RAD_F32); R4D_DT(on, RAD_I32); R4D_DT(seq_route, RAD_I32);
    if (ood_basis)   { R4D_DT(ood_basis, RAD_F32); }
    if (ood_inv_std) { R4D_DT(ood_inv_std, RAD_F32); }
    if (trace_out)   { R4D_DT(trace_out, RAD_F32); }
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1);
    if (rc != RAD_OK) return rc;
    const int n_routes  = (int)r4d_geti_or(a, "n_routes", 0);
    const int max_slots = (int)r4d_geti_or(a, "max_slots", 0);
    const float min_margin = (float)r4d_getf(a, "min_margin", 0.0);
    const int ood_rank = (int)r4d_geti_or(a, "ood_rank", 0);
    const float ood_max_dist = (float)r4d_getf(a, "ood_max_dist", -1.0);
    const int ood_norm = (int)r4d_geti_or(a, "ood_norm", 1);
    if (n_routes < 1 || n_routes > 16 || max_slots < 1) return R4D_NO(RAD_E_INVAL);
    const long long hn = hc * n;
    if (r4d_numel(rtbl) < (long long)(1 + n_routes) * hn + n_routes ||
        r4d_numel(on) < rows || r4d_numel(seq_route) < max_slots)
        return R4D_NO(RAD_E_STRIDE);
    if (ood_basis && ood_rank > 0 && r4d_numel(ood_basis) < (long long)ood_rank * hn)
        return R4D_NO(RAD_E_STRIDE);
    if (ood_inv_std && r4d_numel(ood_inv_std) < hn) return R4D_NO(RAD_E_STRIDE);
    if (trace_out && r4d_numel(trace_out) < (long long)max_slots * 6) return R4D_NO(RAD_E_STRIDE);

    return R4D_EMIT(stream, hc_cast_route_kernel, dim3((unsigned)rows), dim3(kThreads),
                    0, (const unsigned short*)h->data, (const float*)rtbl->data,
                    (const int32_t*)on->data, (int32_t*)seq_route->data,
                    ood_basis ? (const float*)ood_basis->data : nullptr,
                    ood_inv_std ? (const float*)ood_inv_std->data : nullptr,
                    trace_out ? (float*)trace_out->data : nullptr,
                    (long)rows, (long)n, (int)hc, (long)hrow,
                    n_routes, max_slots, min_margin,
                    ood_rank, ood_max_dist, ood_norm);
}

extern "C" int r4d_rad_hc_cast_add(const RadArgs* a, RadStream stream) {
    const RadTensor* h         = r4d_opt(a, 0);
    const RadTensor* v         = r4d_opt(a, 1);
    const RadTensor* on        = r4d_opt(a, 2);
    const RadTensor* seq_route = r4d_opt(a, 3);
    const RadTensor* rmap      = r4d_opt(a, 4);
    const RadTensor* ecfg      = r4d_opt(a, 5);
    if (!h || !v || !on || !seq_route || !rmap) return R4D_NO(RAD_E_INVAL);
    R4D_DT(h, RAD_BF16); R4D_DT(v, RAD_F32); R4D_DT(on, RAD_I32);
    R4D_DT(seq_route, RAD_I32); R4D_DT(rmap, RAD_I32);
    if (ecfg) { R4D_DT(ecfg, RAD_F32); }
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1);
    if (rc != RAD_OK) return rc;
    const int n_routes  = (int)r4d_geti_or(a, "n_routes", 0);
    const int n_experts = (int)r4d_geti_or(a, "n_experts", 0);
    const int max_slots = (int)r4d_geti_or(a, "max_slots", 0);
    if (n_routes < 1 || n_routes > 16 || n_experts < 1 || n_experts > 16 || max_slots < 1)
        return R4D_NO(RAD_E_INVAL);
    if (r4d_numel(v) < (long long)n_experts * hc * n || r4d_numel(on) < rows ||
        r4d_numel(seq_route) < max_slots || r4d_numel(rmap) < (long long)n_routes * 3)
        return R4D_NO(RAD_E_STRIDE);
    if (ecfg && r4d_numel(ecfg) < (long long)n_experts * 4) return R4D_NO(RAD_E_STRIDE);

    return R4D_EMIT(stream, hc_cast_add_kernel, dim3((unsigned)rows, (unsigned)hc), dim3(kThreads),
                    0, (unsigned short*)h->data, (const float*)v->data,
                    (const int32_t*)on->data, (const int32_t*)seq_route->data,
                    (const int32_t*)rmap->data,
                    ecfg ? (const float*)ecfg->data : nullptr,
                    (long)rows, (long)n, (int)hc, (long)hrow,
                    n_routes, n_experts, max_slots, (float)r4d_getf(a, "scale", 1.0));
}

extern "C" int r4d_rad_hc_token_gate_eval(const RadArgs* a, RadStream stream) {
    const RadTensor* h         = r4d_opt(a, 0);
    const RadTensor* gtbl      = r4d_opt(a, 1);
    const RadTensor* gcfg      = r4d_opt(a, 2);
    const RadTensor* on        = r4d_opt(a, 3);
    const RadTensor* row_gates = r4d_opt(a, 4);
    if (!h || !gtbl || !gcfg || !on || !row_gates) return R4D_NO(RAD_E_INVAL);
    R4D_DT(h, RAD_BF16); R4D_DT(gtbl, RAD_F32); R4D_DT(gcfg, RAD_F32);
    R4D_DT(on, RAD_I32); R4D_DT(row_gates, RAD_F32);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1);
    if (rc != RAD_OK) return rc;
    const int n_gates   = (int)r4d_geti_or(a, "n_gates", 0);
    const int eval_mask = (int)r4d_geti_or(a, "eval_mask", -1);
    const int raw_mode  = (int)r4d_geti_or(a, "raw_mode", 0);
    if (n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES) return R4D_NO(RAD_E_INVAL);
    long long tblelems = 0, cfgrows = 0, onrows = 0, rgrows = 0;
    if (r4d_rows_pitch(gtbl, 1, &tblelems) < 0 || tblelems < 2LL * n_gates * hc * n)
        return R4D_NO(RAD_E_STRIDE);
    if (r4d_rows_pitch(gcfg, 5, &cfgrows) < 0 || cfgrows < n_gates)
        return R4D_NO(RAD_E_STRIDE);
    if (r4d_rows_pitch(on, 1, &onrows) < 0 || onrows < rows)
        return R4D_NO(RAD_E_STRIDE);
    const long long rgrow = r4d_rows_pitch(row_gates, n_gates, &rgrows);
    if (rgrow < 0 || rgrows < rows) return R4D_NO(RAD_E_STRIDE);

    return R4D_EMIT(stream, hc_token_gate_eval_kernel, dim3((unsigned)rows, (unsigned)n_gates),
                    dim3(kThreads), 0, (const unsigned short*)h->data, (const float*)gtbl->data,
                    (const float*)gcfg->data, (const int32_t*)on->data, (float*)row_gates->data,
                    (long)rows, (long)n, (int)hc, (long)hrow, n_gates, (long)rgrow,
                    eval_mask, raw_mode);
}

extern "C" int r4d_rad_hc_token_gate_pid(const RadArgs* a, RadStream stream) {
    const RadTensor* row_gates = r4d_opt(a, 0);
    const RadTensor* pid_cfg   = r4d_opt(a, 1);
    const RadTensor* gcfg      = r4d_opt(a, 2);
    const RadTensor* on        = r4d_opt(a, 3);
    const RadTensor* cu        = r4d_opt(a, 4);
    const RadTensor* num_acc   = r4d_opt(a, 5);
    const RadTensor* pid_state = r4d_opt(a, 6);
    if (!row_gates || !pid_cfg || !gcfg || !on || !cu || !pid_state) return R4D_NO(RAD_E_INVAL);
    R4D_DT(row_gates, RAD_F32); R4D_DT(pid_cfg, RAD_F32); R4D_DT(gcfg, RAD_F32);
    R4D_DT(on, RAD_I32); R4D_DT(cu, RAD_I32); R4D_DT(pid_state, RAD_F32);
    if (num_acc) { R4D_DT(num_acc, RAD_I32); }
    const int n_gates   = (int)r4d_geti_or(a, "n_gates", 0);
    const int max_slots = (int)r4d_geti_or(a, "max_slots", 0);
    const int pid_hist  = (int)r4d_geti_or(a, "pid_hist", RAD_CONTROL_VECTOR_PID_HIST);
    const int eval_mask = (int)r4d_geti_or(a, "eval_mask", -1);
    if (n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES || max_slots < 1 || pid_hist < 1)
        return R4D_NO(RAD_E_INVAL);
    long long rgrows = 0, pcrows = 0, gcrows = 0, onrows = 0;
    const long long rgrow = r4d_rows_pitch(row_gates, n_gates, &rgrows);
    if (rgrow < 0 || rgrows <= 0) return R4D_NO(RAD_E_STRIDE);
    if (r4d_rows_pitch(pid_cfg, 5, &pcrows) < 0 || pcrows < n_gates) return R4D_NO(RAD_E_STRIDE);
    if (r4d_rows_pitch(gcfg, 5, &gcrows) < 0 || gcrows < n_gates) return R4D_NO(RAD_E_STRIDE);
    if (r4d_rows_pitch(on, 1, &onrows) < 0 || onrows < rgrows) return R4D_NO(RAD_E_STRIDE);
    const long long cu_n = r4d_numel(cu);
    if (cu_n < 2) return R4D_NO(RAD_E_STRIDE);
    const int n_seq = (int)(cu_n - 1);
    if (num_acc && r4d_numel(num_acc) < n_seq) return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(pid_state) < (long long)max_slots * n_gates * pid_hist * 2)
        return R4D_NO(RAD_E_STRIDE);

    return R4D_EMIT(stream, hc_token_gate_pid_kernel, dim3((unsigned)n_gates, (unsigned)n_seq),
                    dim3(1), 0, (float*)row_gates->data, (const float*)pid_cfg->data,
                    (const float*)gcfg->data, (const int32_t*)on->data, (const int32_t*)cu->data,
                    num_acc ? (const int32_t*)num_acc->data : nullptr,
                    (float*)pid_state->data, (long)rgrows, (long)rgrow, n_seq,
                    n_gates, max_slots, pid_hist, eval_mask);
}

extern "C" int r4d_rad_hc_token_gate_add(const RadArgs* a, RadStream stream) {
    const RadTensor* h         = r4d_opt(a, 0);
    const RadTensor* v         = r4d_opt(a, 1);
    const RadTensor* row_gates = r4d_opt(a, 2);
    const RadTensor* gsteer    = r4d_opt(a, 3);
    if (!h || !v || !row_gates) return R4D_NO(RAD_E_INVAL);
    R4D_DT(h, RAD_BF16); R4D_DT(v, RAD_F32); R4D_DT(row_gates, RAD_F32);
    if (gsteer) { R4D_DT(gsteer, RAD_F32); }
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1);
    if (rc != RAD_OK) return rc;
    const int n_gates   = (int)r4d_geti_or(a, "n_gates", 0);
    const int gate_mask = (int)r4d_geti_or(a, "gate_mask", -1);
    if (n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES) return R4D_NO(RAD_E_INVAL);
    long long vrows = 0, rgrows = 0;
    if (r4d_rows_pitch(v, n, &vrows) < 0 || vrows < (long long)n_gates * hc)
        return R4D_NO(RAD_E_STRIDE);
    const long long rgrow = r4d_rows_pitch(row_gates, n_gates, &rgrows);
    if (rgrow < 0 || rgrows < rows) return R4D_NO(RAD_E_STRIDE);
    if (gsteer && r4d_numel(gsteer) < (long long)n_gates * 4) return R4D_NO(RAD_E_STRIDE);

    return R4D_EMIT(stream, hc_token_gate_add_kernel, dim3((unsigned)rows, (unsigned)hc),
                    dim3(kThreads), 0, (unsigned short*)h->data, (const float*)v->data,
                    (const float*)row_gates->data,
                    gsteer ? (const float*)gsteer->data : nullptr,
                    (long)rows, (long)n, (int)hc, (long)hrow,
                    n_gates, (long)rgrow, (float)r4d_getf(a, "scale", 1.0), gate_mask);
}

extern "C" int r4d_rad_hc_cast_tgate_add(const RadArgs* a, RadStream stream) {
    const RadTensor* h         = r4d_opt(a, 0);
    const RadTensor* v         = r4d_opt(a, 1);
    const RadTensor* on        = r4d_opt(a, 2);
    const RadTensor* seq_route = r4d_opt(a, 3);
    const RadTensor* rmap      = r4d_opt(a, 4);
    const RadTensor* tv        = r4d_opt(a, 5);
    const RadTensor* row_gates = r4d_opt(a, 6);
    const RadTensor* ecfg      = r4d_opt(a, 7);
    const RadTensor* gsteer    = r4d_opt(a, 8);
    if (!h || !v || !on || !seq_route || !rmap || !tv || !row_gates) return R4D_NO(RAD_E_INVAL);
    R4D_DT(h, RAD_BF16); R4D_DT(v, RAD_F32); R4D_DT(on, RAD_I32);
    R4D_DT(seq_route, RAD_I32); R4D_DT(rmap, RAD_I32);
    R4D_DT(tv, RAD_F32); R4D_DT(row_gates, RAD_F32);
    if (ecfg) { R4D_DT(ecfg, RAD_F32); }
    if (gsteer) { R4D_DT(gsteer, RAD_F32); }
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1);
    if (rc != RAD_OK) return rc;
    const int n_routes  = (int)r4d_geti_or(a, "n_routes", 0);
    const int n_experts = (int)r4d_geti_or(a, "n_experts", 0);
    const int max_slots = (int)r4d_geti_or(a, "max_slots", 0);
    const int n_gates   = (int)r4d_geti_or(a, "n_gates", 0);
    const int gate_mask = (int)r4d_geti_or(a, "gate_mask", -1);
    if (n_routes < 1 || n_routes > 16 || n_experts < 1 || n_experts > 16 || max_slots < 1 ||
        n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES)
        return R4D_NO(RAD_E_INVAL);
    if (r4d_numel(v) < (long long)n_experts * hc * n || r4d_numel(on) < rows ||
        r4d_numel(seq_route) < max_slots || r4d_numel(rmap) < (long long)n_routes * 3)
        return R4D_NO(RAD_E_STRIDE);
    long long tvrows = 0, rgrows = 0;
    if (r4d_rows_pitch(tv, n, &tvrows) < 0 || tvrows < (long long)n_gates * hc)
        return R4D_NO(RAD_E_STRIDE);
    const long long rgrow = r4d_rows_pitch(row_gates, n_gates, &rgrows);
    if (rgrow < 0 || rgrows < rows) return R4D_NO(RAD_E_STRIDE);
    if (ecfg && r4d_numel(ecfg) < (long long)n_experts * 4) return R4D_NO(RAD_E_STRIDE);
    if (gsteer && r4d_numel(gsteer) < (long long)n_gates * 4) return R4D_NO(RAD_E_STRIDE);

    return R4D_EMIT(stream, hc_cast_tgate_add_kernel, dim3((unsigned)rows, (unsigned)hc),
                    dim3(kThreads), 0, (unsigned short*)h->data, (const float*)v->data,
                    (const int32_t*)on->data, (const int32_t*)seq_route->data,
                    (const int32_t*)rmap->data, (const float*)tv->data,
                    (const float*)row_gates->data,
                    ecfg ? (const float*)ecfg->data : nullptr,
                    gsteer ? (const float*)gsteer->data : nullptr,
                    (long)rows, (long)n, (int)hc, (long)hrow,
                    n_routes, n_experts, max_slots, n_gates, (long)rgrow,
                    (float)r4d_getf(a, "scale", 1.0), (float)r4d_getf(a, "tscale", 1.0),
                    gate_mask);
}

enum { MTE_H = 0, MTE_E, MTE_WH, MTE_WE, MTE_FCH, MTE_FCE, MTE_X };

extern "C" int r4d_rad_mtp_enter(const RadArgs* a, RadStream stream) {
    int emit_rc = RAD_OK;
    const RadTensor* h   = r4d_opt(a, MTE_H);
    const RadTensor* e   = r4d_opt(a, MTE_E);
    const RadTensor* wh  = r4d_opt(a, MTE_WH);
    const RadTensor* we  = r4d_opt(a, MTE_WE);
    const RadTensor* fch = r4d_opt(a, MTE_FCH);
    const RadTensor* fce = r4d_opt(a, MTE_FCE);
    const RadTensor* x   = r4d_opt(a, MTE_X);
    if (!h || !e || !wh || !we || !fch || !fce || !x) return R4D_NO(RAD_E_INVAL);
    R4D_DT(h, RAD_BF16); R4D_DT(e, RAD_BF16); R4D_DT(x, RAD_BF16);
    R4D_DT(wh, RAD_F32); R4D_DT(we, RAD_F32);
    /* Both fc matrices bf16, or both E4M3 rows with f32 128-column group scales in each row's tail
     * (r4d_hc_fp8.h at K = n), per the stored dtype. */
    const bool f8 = fch->dtype == RAD_F8E4M3;
    if (f8) { R4D_DT(fce, RAD_F8E4M3); } else { R4D_DT(fch, RAD_BF16); R4D_DT(fce, RAD_BF16); }

    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    const long long HN = n * hc;
    /* `nh` and `ne` stay in LDS for the second phase, so the wide stream plus one row must fit
     * beside the staging slots and reduction planes in 64 KiB. */
    if ((HN + n) > kMtpLdsMaxN) return R4D_NO(RAD_E_SHAPE);

    long long erows = 0, xrows = 0;
    const long long erow = r4d_rows_pitch(e, n, &erows);
    const long long xrow = r4d_rows_pitch(x, HN, &xrows);
    if (erow < 0 || xrow < 0 || erows < rows || xrows < rows) return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(wh) < HN || r4d_numel(we) < n) return R4D_NO(RAD_E_SHAPE);
    /* A stored row's pitch in the stored dtype's elements. At E4M3 the declared shape ([n, n])
     * arrives, so the pitch comes from the layout rule, as in hc_read. */
    long long fld = n;
    if (f8) {
        if (!r4d_hc8::group_ok(n, r4d_hc8::kDownGroup)) return R4D_NO(RAD_E_SHAPE);
        if (fch->rank != 2 || fch->shape[0] != n || fch->shape[1] != n ||
            fce->rank != 2 || fce->shape[0] != n || fce->shape[1] != n)
            return R4D_NO(RAD_E_SHAPE);
        fld = r4d_hc8::row_bytes(n, r4d_hc8::kDownGroup);
    } else if (r4d_numel(fch) < n * n || r4d_numel(fce) < n * n) {
        return R4D_NO(RAD_E_SHAPE);
    }
    if (!r4d_contig(wh) || !r4d_contig(we) || !r4d_contig(fch) || !r4d_contig(fce))
        return R4D_NO(RAD_E_STRIDE);

    /* `ngroup` == 1 is the flat norm: one rsqrt over the whole wide row instead of one per
     * sub-stream. The checkpoint does not determine which, so it is a parameter; the default is
     * grouped, as in every gated residual of this architecture. */
    const long long ngroup = r4d_geti_or(a, "ngroup", hc);
    if (ngroup != 1 && ngroup != hc) return R4D_NO(RAD_E_SHAPE);
    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);

    const unsigned blocks = (unsigned)((n + kMtpOutTB - 1) / kMtpOutTB);
    const size_t   lds    = (size_t)(HN + n) * sizeof(unsigned short);

    /* The row count picks the form, as for the gated residual: the per-row kernel is the floor at
     * one row but re-reads the weight per row. */
    const bool tileable = (n % kTKT) == 0 && (n % 8) == 0 && (hrow % 8) == 0
        && (((uintptr_t)h->data & 15u) == 0u) && (((uintptr_t)e->data & 15u) == 0u)
        && (((uintptr_t)fch->data & 15u) == 0u) && (((uintptr_t)fce->data & 15u) == 0u)
        && (((uintptr_t)wh->data & 15u) == 0u) && (((uintptr_t)we->data & 15u) == 0u)
        && (erow % 8) == 0;
    /* E4M3 fc rows always use the tiled kernel, even at one row (46 us, against 57 for a per-row
     * E4M3 dot): the per-row kernel's advantage is its transposed LDS layout, which codes cannot
     * use. A shape the tile cannot take is refused. */
    if (f8 && !tileable) return R4D_NO(RAD_E_SHAPE);
    if (tileable) {
        return mtp_enter_tiled_run(a, stream, f8, rows, n, hc, hrow, erow, xrow, fld, ngroup,
                                   eps, wadd, h, e, wh, we, fch, fce, x);
    }

    emit_rc = R4D_EMIT(stream, mtp_enter_kernel, dim3((unsigned)rows, blocks), dim3(kThreads), lds,
                       (const unsigned short*)h->data,
                       (const unsigned short*)e->data, (const float*)wh->data,
                       (const float*)we->data, (const unsigned short*)fch->data,
                       (const unsigned short*)fce->data, (unsigned short*)x->data,
                       (long)rows, (long)n, (int)hc, ngroup == 1 ? 1 : 0, eps, wadd,
                       (long)hrow, (long)erow, (long)xrow);
    if (emit_rc != RAD_OK) return emit_rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

/* The prefill form's scratch, for a band that reaches it. The form is chosen per call, so a band
 * reaching kMtpPrefillRows is sized at its ceiling `M`. */
extern "C" int64_t r4d_rad_mtp_enter_scratch(const RadArgs* a) {
    const long long M  = r4d_geti_or(a, "M", 0);
    const long long n  = r4d_geti_or(a, "n", 0);
    const long long hc = r4d_geti_or(a, "hc", 0);
    if (M <= 0 || n <= 0 || hc <= 0) return R4D_NO(RAD_E_SHAPE);
    return M >= kMtpPrefillRows ? mtp_prefill_bytes(M, n, hc) : 0;
}
/* `d` between the two kernels, with the per-stream norm scales beside it. Sized from the band's `M`,
 * not the operand: the arena is sized once per band and the launch checks the same number. */
extern "C" int64_t r4d_rad_hc_read_scratch(const RadArgs* a) {
    const long long M  = r4d_geti_or(a, "M", 0);
    const long long lr = r4d_geti_or(a, "lowrank", 0);
    const long long n  = r4d_geti_or(a, "n", 0);
    const long long hc = r4d_geti_or(a, "hc", 0);
    if (M <= 0 || lr <= 0 || n <= 0 || hc <= 0) return R4D_NO(RAD_E_SHAPE);
    /* `d` [M, lowrank] bf16, the per-stream norm scales [M, kHcMax] f32, and `u` [M, hc*n] bf16
     * (20 KiB per row here; it gives the up matvec its own grid). At a band reaching the PF2 rule
     * `u` also holds the weight planes (hc_u_rows).
     *
     * Plus the split-K partials: every row count below a few thousand splits, so this is not
     * bounded by kTileMinRows; hc_part_bytes walks the band. */
    const long long HN   = hc * n;
    /* The split must come from the same number here and at the call site. Only the call site knows
     * whether there are inject weights, so both derive `kc` from `lr` and the buffer is sized for
     * the widest ncol; mismatched derivations overrun the partial buffer. */
    return M * ((long long)lr * 2 + (long long)kHcMax * 4) + hc_u_rows(M, lr, hc) * HN * 2
           + hc_part_bytes(M, lr, HN, g_hc_decode_form);
}

/* `injp`: hc_write_read's previous gains, with `x` holding the previous block's output on entry;
 * null for a plain read. */
static int hc_read_impl(const RadArgs* a, RadStream s, const RadTensor* injp) {
    int emit_rc = RAD_OK;
    /* The chained forms (r4d_chain.h): the fused grid of a small decode step, and the tiled
     * read's two launches to kNdFuseRows rows. */
    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    const RadTensor* h    = r4d_opt(a, HCR_H);
    const RadTensor* w    = r4d_opt(a, HCR_W);
    const RadTensor* down = r4d_opt(a, HCR_DOWN);
    const RadTensor* up   = r4d_opt(a, HCR_UP);
    const RadTensor* injw = r4d_opt(a, HCR_INJW);
    const RadTensor* x    = r4d_opt(a, HCR_X);
    const RadTensor* inj  = r4d_opt(a, HCR_INJ);
    const RadTensor* q    = r4d_opt(a, HCR_Q);
    const RadTensor* qs   = r4d_opt(a, HCR_S);
    const RadTensor* rq   = r4d_opt(a, HCR_RQ);
    const RadTensor* rqs  = r4d_opt(a, HCR_RS);
    if (!h || !w || !down || !up || !x) return R4D_NO(RAD_E_INVAL);
    R4D_DT(h, RAD_BF16); R4D_DT(w, RAD_F32);
    /* The mixing matrices are both bf16 or both E4M3 rows (r4d_hc_fp8.h), per the stored dtype
     * written by this row's layout hook. */
    const bool f8 = down->dtype == RAD_F8E4M3;
    if (f8) { R4D_DT(up, RAD_F8E4M3); } else { R4D_DT(down, RAD_BF16); R4D_DT(up, RAD_BF16); }
    R4D_DT(x, RAD_BF16);
    /* An inject weight without an `inj` output (or vice versa) is inconsistent and refused. */
    if ((injw != nullptr) != (inj != nullptr)) return R4D_NO(RAD_E_INVAL);
    if (injw) { R4D_DT(injw, RAD_BF16); R4D_DT(inj, RAD_BF16); }
    if ((q != nullptr) != (qs != nullptr)) return R4D_NO(RAD_E_INVAL);
    /* The codes' dtype is the format: E4M3 for an fp8 trunk, int8 for an int8 one (gemm_i8a8_*),
     * on the same scale grid (r4d_q8.h). The rotated codes take it too: E4M3 as had_quant_act_fp8
     * writes them, or beside int8 codes had_quant_act_i8g's, the routed experts' operand either
     * way. */
    if (q && q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    if (q) R4D_DT(qs, RAD_F32);
    if ((rq != nullptr) != (rqs != nullptr)) return R4D_NO(RAD_E_INVAL);
    if (rq && rq->dtype != RAD_F8E4M3 && rq->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    const bool i8 = q ? (q->dtype == RAD_I8) : (rq && rq->dtype == RAD_I8);
    if (rq) {
        if (q && rq->dtype != q->dtype) return R4D_NO(RAD_E_DTYPE);
        R4D_DT(rqs, RAD_F32);
    }
    const bool any_q = (q != nullptr || rq != nullptr);

    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    const long long HN = n * hc;
    if (HN > kHcLdsMaxHN) return R4D_NO(RAD_E_SHAPE);
    /* A workgroup owns 128 channels and their scale group, so n must be whole groups. */
    if (n % kUpTB) return R4D_NO(RAD_E_SHAPE);

    const long long lr = r4d_geti_or(a, "lowrank", 0);
    if (lr <= 0) return R4D_NO(RAD_E_SHAPE);
    /* Row pitch in elements of the stored dtype: HN or lr for bf16, the stored row's bytes for
     * E4M3, whose dot needs K a multiple of its 256-element step and whose up rows split into four
     * sixteen-code quarters of at most kUpMaxQ loads. */
    long long dld = HN, uld = lr;
    if (f8) {
        const long long gd = r4d_hc8::down_group(HN), gu = r4d_hc8::up_group(lr);
        if (!r4d_hc8::group_ok(HN, gd) || !r4d_hc8::group_ok(lr, gu) || HN % kHc8Step ||
            gu / 16 > kUpMaxQ)
            return R4D_NO(RAD_E_SHAPE);
        /* A weight's RadTensor carries the declared shape with the stored dtype (as for the fp8
         * lm_head), so the row pitch is derived by the layout hook's rule; the engine's layout-tag
         * check guarantees the plane matches. */
        if (down->rank != 2 || down->shape[0] != lr || down->shape[1] != HN ||
            up->rank != 2 || up->shape[0] != HN || up->shape[1] != lr)
            return R4D_NO(RAD_E_SHAPE);
        dld = r4d_hc8::row_bytes(HN, gd);
        uld = r4d_hc8::row_bytes(lr, gu);
    } else if (r4d_numel(down) < lr * HN || r4d_numel(up) < HN * lr) {
        return R4D_NO(RAD_E_SHAPE);
    }
    if (r4d_numel(w) < HN) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(w) || !r4d_contig(down) || !r4d_contig(up)) return R4D_NO(RAD_E_STRIDE);
    if (injw && (!r4d_contig(injw) || r4d_numel(injw) < hc * HN)) return R4D_NO(RAD_E_STRIDE);

    long long xrows = 0, irows = 0;
    const long long xrow = r4d_rows_pitch(x, n, &xrows);
    if (xrow < 0 || xrows < rows) return R4D_NO(RAD_E_STRIDE);
    long long irow = hc;
    if (inj) {
        irow = r4d_rows_pitch(inj, hc, &irows);
        if (irow < 0 || irows < rows) return R4D_NO(RAD_E_STRIDE);
    }

    long long qrow = 0, srow = 0;
    if (q) {
        const long long group = r4d_geti_or(a, "group", 0);
        if (group != kFp8Grp) return R4D_NO(RAD_E_SHAPE);
        long long qrows = 0, srows = 0;
        qrow = r4d_rows_pitch(q, n, &qrows);
        srow = r4d_rows_pitch(qs, n / kFp8Grp, &srows);
        if (qrow < 0 || srow < 0 || qrows < rows || srows < rows) return R4D_NO(RAD_E_STRIDE);
    }
    long long rqrow = 0, rsrow = 0;
    if (rq) {
        const long long group = r4d_geti_or(a, "group", 0);
        if (group != kFp8Grp) return R4D_NO(RAD_E_SHAPE);
        long long qrows = 0, srows = 0;
        rqrow = r4d_rows_pitch(rq, n, &qrows);
        rsrow = r4d_rows_pitch(rqs, n / kFp8Grp, &srows);
        if (rqrow < 0 || rsrow < 0 || qrows < rows || srows < rows) return R4D_NO(RAD_E_STRIDE);
        /* A lane stores its four codes as one dword. */
        if ((((uintptr_t)rq->data | (uintptr_t)rqrow) & 3u) != 0u) return R4D_NO(RAD_E_STRIDE);
    }

    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);

    /* Check what this launch touches, not the scratch hook's total: the hook walks the band, which
     * is too slow per launch. `d`, the scales and `u` sit at offsets fixed by the band's M; the
     * split-K partials are checked in the tiled branch, where the split is known. */
    const long long Mband = r4d_geti_or(a, "M", 0);
    if (Mband <= 0) return R4D_NO(RAD_E_SHAPE);
    /* `d`, the scales and `u` are sized from the band; a wider step would overrun them. */
    if (rows > Mband) return R4D_NO(RAD_E_SHAPE);
    const long long ubytes = hc_u_rows(Mband, lr, hc) * HN * 2;
    const long long fixed  = Mband * (lr * 2 + (long long)kHcMax * 4) + ubytes;
    if (!a->scratch || a->scratch_bytes < fixed) return R4D_NO(RAD_E_SCRATCH);
    unsigned short* dbuf  = (unsigned short*)a->scratch;
    float*          scale = (float*)((unsigned char*)a->scratch + Mband * lr * 2);
    unsigned short* ubuf  = (unsigned short*)((unsigned char*)a->scratch
                                              + Mband * (lr * 2 + kHcMax * 4));

    /* The column tile is chosen to fill the grid: 64 of 320 columns per workgroup would be five
     * workgroups on 64 CUs. Narrowing costs one extra pass over `h` per workgroup (20 KiB against
     * up to 1.3 MiB of weight). It only narrows; rows from kDecMinRows take the tiled path, so
     * `rows` here is a one-to-eight-row speculative window. */
    const bool can_tile = (n % kTKT) == 0 && (HN % 8) == 0 && (lr % 8) == 0 && (hrow % 8) == 0
                          && (((uintptr_t)h->data & 15u) == 0u)
                          && (((uintptr_t)down->data & 15u) == 0u)
                          && (((uintptr_t)up->data & 15u) == 0u);
    /* The row count picks the form. The per-row kernels read both mixing matrices once per row:
     * four rows is hidden by an issue-bound kernel, but 32 (eight sequences at depth 3) is 210 MB
     * per connection. So from kDecMinRows the products run tiled, 128 rows when there are enough
     * (prefill), else 32, 48 or 64 (hc_down_rt) with a K-split down product. Below kDecMinRows the
     * per-row kernels win. */
    bool fused = false;
    /* The shape the fused kernel is built for keeps its rows per-row to kFusedMaxRows, under the
     * two-grid pin too: the pinned pair is then the same bodies as the fused grid. */
    static const bool hcg_on = [] {
        const char* e = std::getenv("RADIANCE_HC_G");
        return !(e && e[0] == '0' && !e[1]);
    }();
    const bool fuses  = hc == 4 && (n == 10LL * kThreads || (hcg_on && n == 8LL * kThreads));
    /* Decode forms G (1..8) and S (9..48 at E4M3 n=2048; 9..32 at bf16; 9..16 at E4M3 n=2560):
     * kernel A' as (tile, stream) blocks, its partials after `fixed` and its tile counters behind the
     * fused form's, then kernel B3. They take these rows from the fused grid and the tiled read. */
    const long hcg_max = (f8 && n != 8LL * kThreads) ? 16 : ((f8 && n == 8LL * kThreads && lr == 256) ? 48 : 32);
    const long hcg_nt = (lr + kHcGTile - 1) / kHcGTile;
    unsigned int* hcg_ctr = nullptr;
    float* hcg_part = nullptr;
    /* Form S: one block a (tile, stream) holds every row (MT=1 for 9..16, MT=2 for 17..32, MT=3 for 33..48). */
    const bool hcs = rows > 8 && rows <= hcg_max && (hrow % 8) == 0
                     && (((uintptr_t)h->data & 15u) == 0u) && (((uintptr_t)w->data & 15u) == 0u);
    const long hcg_rg = hcs ? (rows <= 16 ? 16 : (rows <= 32 ? 32 : 48)) : (rows <= 8 ? rows : 8);
    const long hcg_gy = (rows + hcg_rg - 1) / hcg_rg;
    /* The same rule with and without `injp`: hc_write_read reads with the kernels hc_read would
     * pick, so its bytes are the pair's. Forms G, S and B3 are not byte-identical to the per-row
     * kernels (r4d_selftest's hc_decode_forms), so a write that moved the read onto the per-row
     * one-grid form at n=2048 changed `d` and `x` against hc_write + hc_read. Where G or S serves,
     * hc_write_kernel runs in front of it below, as at n=2560. */
    if (fuses
        && (((uintptr_t)down->data & 15u) == 0u) && (((uintptr_t)up->data & 15u) == 0u)
        && lr % kHcGTile == 0 && lr <= 2L * kThreads
        && (hcg_nt + 1) * hcg_gy <= (long)kHcGTilesMax
        && rows >= 1 && rows <= hcg_max && injw && inj && g_hc_decode_form == 0
        && a->scratch_bytes >= fixed + hcg_gy * (hcg_nt + 1) * hc * hcg_rg * kHcGTile * 4) {
        unsigned int* mc = hc_mix_ctr(s);
        if (mc) {
            hcg_ctr  = mc + kMaxMixCtr + 3;
            hcg_part = (float*)((unsigned char*)a->scratch + fixed);
        }
    }
    const bool hcg = hcg_ctr != nullptr;
    /* Kernel B3 for forms G and S at lr 320 or 256, a single row group; else the up-mix. */
    const bool hcw = hcg && (lr == 320 || lr == 256) && rows <= hcg_max && (rows <= 8 || hcs) && (n % 128) == 0
                     && (hrow % 2) == 0 && (xrow % 2) == 0;
    const bool tiled  = can_tile && !hcg && rows >= (fuses ? kFusedMaxRows + 1 : kDecMinRows);
    const bool ch_dec = chain && rows <= 64;
    /* hc_write_read: the write rides kernel A's per-row form where the rule picks it
     * (hc_read_fused_kernel<..., WR=true> at E4M3 n=2048 with RADIANCE_HC_G=0, or hc_read_aw_kernel
     * for bf16 and other E4M3 shapes); forms G and S, the tiled forms and the rest run
     * hc_write_kernel in front (unfused pair). */
    bool aw = false;
    long long iprow = 0;
    if (injp) {
        R4D_DT(injp, RAD_BF16);
        long long iprows = 0;
        iprow = r4d_rows_pitch(injp, hc, &iprows);
        if (iprow < 0 || iprows < rows) return R4D_NO(RAD_E_STRIDE);
        const bool pre_shape = f8 && hc == 4 && n == 10LL * kThreads && g_hc_decode_form != 1;
        /* Kernel B must be the fused up-mix (hc_up_mix_kernel), which writes h' back; h' goes
         * through `u`, unused on that path. */
        const long long ipb_ = (kUpRows % hc) == 0 ? kUpRows / hc : 0;
        const long long rg_  = hc_up_rg(rows, lr);
        aw = !tiled && !hcg && !pre_shape && g_hc_decode_form == 0
             && inj && inj->data != injp->data && x->data != h->data
             && ipb_ > 0 && (kUpTB % ipb_) == 0 && (n % ipb_) == 0
             && ((rows + rg_ - 1) / rg_) * (n / kUpTB) <= (long long)kMaxMixCtr
             && (!any_q || hc_mix_ctr(s) != nullptr) && ubytes >= rows * HN * 2;
        if (!aw) {
            const bool vec8_wr = (n & 7) == 0 && (xrow & 7) == 0 && (hrow & 7) == 0
                                 && (((uintptr_t)x->data & 15u) == 0u) && (((uintptr_t)h->data & 15u) == 0u);
            const unsigned wb = (unsigned)(((vec8_wr ? n / 8 : n) + kThreads - 1) / kThreads);
#define R4D_HCW_F(CH_)                                                                           \
            R4D_EMIT(s, hc_write_kernel<CH_>, dim3((unsigned)rows, wb), dim3(kThreads), 0,       \
                     (const unsigned short*)x->data, (const unsigned short*)injp->data,          \
                     (unsigned short*)h->data, (long)rows, (long)n, (int)hc, (long)xrow,         \
                     (long)iprow, (long)hrow)
            emit_rc = ch_dec ? R4D_HCW_F(r4dchain) : R4D_HCW_F(R4dUnchained);
#undef R4D_HCW_F
            if (emit_rc != RAD_OK) return R4D_NO(RAD_E_DEVICE);
        }
    }
    if (tiled) {
        const int trc = hc_read_tiled_run(
            a, s, chain, f8, i8, any_q, g_hc_prefill_form, g_hc_decode_form,
            rows, n, hc, lr, HN, dld, uld, hrow, xrow, irow, qrow, srow, rqrow, rsrow,
            ubytes, fixed, eps, wadd, dbuf, scale, ubuf,
            h, w, down, up, injw, x, inj, q, qs, rq, rqs, &fused);
        if (trc != RAD_OK) return trc;
    } else {
    long long ta = kDownTAMax;
    /* Target two workgroups per WGP, i.e. one per CU, since want_wg() returns WGPs (see its note).
     * A one-WGP target would accept 44 blocks at a depth-3 verify (four rows, ta = 32); the one-CU
     * target is worth ~1.3% of the step there. Below about 64 blocks the step degrades sharply.
     *
     * The ladder halves ta, landing on 44 / 84 / 164 blocks. At one row ta's floor of 4 (81 blocks,
     * 18.6 us) is a sharp optimum: ta 5 (65 blocks) is +50%, ta 3 (108) +76%, while ta 11-24 sit
     * within 1.7 us of each other. Performance is not smooth in block count, so leave ta at 4. */
    while (ta > 4 && ((lr + ta - 1) / ta) * rows < 2 * want_wg()) ta >>= 1;
    /* At 4..8 verify rows with lr <= 256 on 64-CU gfx1201, ta=16 spawns (16+1)*4=68 blocks,
     * spilling 4 blocks into a 2nd wave. ta=24 spawns (11+1)*4=48..96 blocks cleanly. */
    if (rows >= 4 && lr <= 256 && ta == 16) ta = 24;

    /* The preloaded prologue at the shapes it is instantiated for (hc 4, n 2560 -> PER 10,
     * n 2048 -> PER 8), and there kernels A and B as one grid (hc_read_fused_kernel) when the
     * row group is the whole step, the up-mix fuses (q's counters or none) and the per-stream
     * counters exist. */
    const int pre_per = (f8 && hc == 4 && g_hc_decode_form != 1)
                            ? (n == 10LL * kThreads ? 10 : (n == 8LL * kThreads ? 8 : 0))
                            : 0;
    const bool pre = pre_per > 0;
    if (pre && !hcg) {
        const long rgf = hc_up_rg(rows, lr);
        const int       rpt = hc_up_rpt(true, (int)hc, n);
        const long ipf = (long)kUpRows * rpt / hc;
        const long lds = HN * 2 > rgf * lr * 4 ? HN * 2 : rgf * lr * 4;
        unsigned int* fctr = (rgf >= rows && rows <= kFusedMaxRows && kUpTB % ipf == 0 && n % ipf == 0
                              && lds + kHcReadAStaticLds + 8 * kUpRows * 4 * 2 + 256 <= 65536
                              && (pre_per == 10 || rpt == 2))
                                 ? hc_mix_ctr(s) : nullptr;
        if (fctr) {
            const unsigned gxa = (unsigned)((lr + ta - 1) / ta) + 1u;
            const unsigned na  = gxa * (unsigned)rows;
            const unsigned gxb = (unsigned)(n / ipf);
            const unsigned nbf_ = gxb;          /* one row group */
#define HC_FUSED_E(RG_, I8_, RPT_, PER_, CH_, WR_)                                               \
            emit_rc = R4D_EMIT(s, (hc_read_fused_kernel<RG_, I8_, RPT_, 4, PER_, CH_, WR_>),     \
                dim3(na + nbf_), dim3(kThreads), (unsigned)lds,                                  \
                (const unsigned short*)h->data, (const float*)w->data, (const void*)down->data,  \
                (long)dld, injw ? (const unsigned short*)injw->data : nullptr, dbuf,             \
                inj ? (unsigned short*)inj->data : nullptr, scale, (long)ta, (long)irow, eps,    \
                (const void*)up->data, (long)uld, (unsigned short*)x->data,                      \
                q ? (unsigned char*)q->data : nullptr, q ? (float*)qs->data : nullptr,           \
                rq ? (unsigned char*)rq->data : nullptr, rq ? (float*)rqs->data : nullptr,       \
                any_q ? fctr : nullptr, (long)rows, (long)n, (int)hc, (long)lr,                  \
                (long)hrow, (long)xrow, (long)qrow, (long)srow, (long)rqrow,                     \
                (long)rsrow, wadd, fctr + kMaxMixCtr, na, gxa, gxb, nbf_,                        \
                WR_ ? (const unsigned short*)x->data : nullptr,                                  \
                WR_ ? (const unsigned short*)injp->data : nullptr, WR_ ? ubuf : nullptr,         \
                WR_ ? (long)xrow : 0L, WR_ ? (long)iprow : 0L)
#define HC_FUSED_K(RG_, I8_, RPT_)                                                               \
            do { if (chain) HC_FUSED_E(RG_, I8_, RPT_, 10, r4dchain, false);                     \
                 else       HC_FUSED_E(RG_, I8_, RPT_, 10, R4dUnchained, false); } while (0)
#define HC_FUSED_R(RG_, I8_)                                                                     \
            do { if (rpt == 2) HC_FUSED_K(RG_, I8_, 2); else HC_FUSED_K(RG_, I8_, 1); } while (0)
#define HC_FUSED8_W(RG_, I8_, CH_)                                                               \
            do { if (aw) HC_FUSED_E(RG_, I8_, 2, 8, CH_, true);                                  \
                 else    HC_FUSED_E(RG_, I8_, 2, 8, CH_, false); } while (0)
#define HC_FUSED8_K(RG_, I8_)                                                                    \
            do { if (chain) HC_FUSED8_W(RG_, I8_, r4dchain);                                     \
                 else       HC_FUSED8_W(RG_, I8_, R4dUnchained); } while (0)
#define HC_FUSED_CASE(RG_)                                                                       \
            do { if (pre_per == 8) { if (i8) HC_FUSED8_K(RG_, true); else HC_FUSED8_K(RG_, false); } \
                 else              { if (i8) HC_FUSED_R(RG_, true);  else HC_FUSED_R(RG_, false);  } } while (0)
            switch (rgf) {
                case 8:  HC_FUSED_CASE(8); break;
                case 7:  HC_FUSED_CASE(7); break;
                case 6:  HC_FUSED_CASE(6); break;
                case 5:  HC_FUSED_CASE(5); break;
                case 4:  HC_FUSED_CASE(4); break;
                case 3:  HC_FUSED_CASE(3); break;
                case 2:  HC_FUSED_CASE(2); break;
                default: HC_FUSED_CASE(1); break;
            }
#undef HC_FUSED_CASE
#undef HC_FUSED8_K
#undef HC_FUSED8_W
#undef HC_FUSED_R
#undef HC_FUSED_K
#undef HC_FUSED_E
            if (emit_rc != RAD_OK) return R4D_NO(RAD_E_DEVICE);
            return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
        }
    }

#define HC_READ_A(KERNEL_)                                                                       \
    R4D_EMIT(s, KERNEL_, dim3((unsigned)rows, (unsigned)((lr + ta - 1) / ta) + 1u),              \
             dim3(kThreads), (unsigned)(HN * sizeof(unsigned short)),                             \
             (const unsigned short*)h->data, (const float*)w->data, (const void*)down->data,       \
             (long)dld, injw ? (const unsigned short*)injw->data : nullptr, dbuf,                 \
             inj ? (unsigned short*)inj->data : nullptr, scale, (long)rows, (long)n, (int)hc,     \
             (long)lr, (long)ta, (long)hrow, (long)irow, eps, wadd)
#define HC_GS_ARGS                                                                               \
        (const unsigned short*)h->data, (const float*)w->data, (const unsigned char*)down->data,  \
        (long)dld, (const unsigned short*)injw->data, dbuf, (unsigned short*)inj->data, scale,    \
        hcg_part, hcg_ctr, (long)lr, (long)hrow, (long)irow, eps, wadd, (int)hcg_nt, (long)rows
    if (hcg && hcs) {
#define HC_S_E(MT_, CH_, GN_, F8_)                                                               \
        emit_rc = R4D_EMIT(s, (hc_read_s_down_kernel<MT_, CH_, GN_, F8_>),                       \
                           dim3((unsigned)((hcg_nt + 1) * hc), (unsigned)hcg_gy), dim3(kThreads), \
                           0, HC_GS_ARGS)
#define HC_S_F(MT_, CH_, GN_) do { if (f8) HC_S_E(MT_, CH_, GN_, true); else HC_S_E(MT_, CH_, GN_, false); } while (0)
        if (n == 8LL * kThreads) {
            if (hcg_rg == 48) {
                if (chain) HC_S_E(3, r4dchain, 2048, true);
                else       HC_S_E(3, R4dUnchained, 2048, true);
            } else if (hcg_rg == 32) {
                if (chain) HC_S_F(2, r4dchain, 2048);
                else       HC_S_F(2, R4dUnchained, 2048);
            } else {
                if (chain) HC_S_F(1, r4dchain, 2048);
                else       HC_S_F(1, R4dUnchained, 2048);
            }
        } else {
            if (hcg_rg == 32) {
                if (chain) HC_S_E(2, r4dchain, 2560, false);
                else       HC_S_E(2, R4dUnchained, 2560, false);
            } else {
                if (chain) HC_S_F(1, r4dchain, 2560);
                else       HC_S_F(1, R4dUnchained, 2560);
            }
        }
#undef HC_S_F
#undef HC_S_E
    } else if (hcg) {
#define HC_G_E(RG_, CH_, GN_, F8_)                                                               \
        emit_rc = R4D_EMIT(s, (hc_read_g_down_kernel<RG_, CH_, GN_, F8_>),                       \
                           dim3((unsigned)(hcg_nt * hc), (unsigned)hcg_gy), dim3(kThreads),      \
                           (unsigned)(RG_ * (GN_) * sizeof(unsigned short)), HC_GS_ARGS)
#define HC_G_F(RG_, CH_, GN_) do { if (f8) HC_G_E(RG_, CH_, GN_, true); else HC_G_E(RG_, CH_, GN_, false); } while (0)
#define HC_G_K(RG_, GN_) do { if (chain) HC_G_F(RG_, r4dchain, GN_); else HC_G_F(RG_, R4dUnchained, GN_); } while (0)
#define HC_G_SW(GN_)                                                                             \
        switch (hcg_rg) {                                                                        \
            case 8:  HC_G_K(8, GN_); break;                                                      \
            case 7:  HC_G_K(7, GN_); break;                                                      \
            case 6:  HC_G_K(6, GN_); break;                                                      \
            case 5:  HC_G_K(5, GN_); break;                                                      \
            case 4:  HC_G_K(4, GN_); break;                                                      \
            case 3:  HC_G_K(3, GN_); break;                                                      \
            case 2:  HC_G_K(2, GN_); break;                                                      \
            default: HC_G_K(1, GN_); break;                                                      \
        }
        if (n == 8LL * kThreads) { HC_G_SW(2048); }
        else                     { HC_G_SW(2560); }
#undef HC_G_SW
#undef HC_G_K
#undef HC_G_F
#undef HC_G_E
    } else if (g_hc_decode_form == 1)
        emit_rc = f8 ? HC_READ_A(hc_read_a_2grid_kernel<true>) : HC_READ_A(hc_read_a_2grid_kernel<false>);
    else if (aw) {
#define HC_READ_AW(KERNEL_)                                                                      \
        R4D_EMIT(s, KERNEL_, dim3((unsigned)rows, (unsigned)((lr + ta - 1) / ta) + 1u),          \
                 dim3(kThreads), (unsigned)(HN * sizeof(unsigned short)),                         \
                 (const unsigned short*)h->data, (const float*)w->data, (const void*)down->data, \
                 (long)dld, injw ? (const unsigned short*)injw->data : nullptr, dbuf,            \
                 inj ? (unsigned short*)inj->data : nullptr, scale, (long)rows, (long)n,         \
                 (int)hc, (long)lr, (long)ta, (long)hrow, (long)irow, eps, wadd,                 \
                 (const unsigned short*)x->data, (const unsigned short*)injp->data, ubuf,        \
                 (long)xrow, (long)iprow)
        if (f8) {
            if (pre_per == 8)
                emit_rc = ch_dec ? HC_READ_AW((hc_read_aw_kernel<true, 4, 8, r4dchain>))
                                 : HC_READ_AW((hc_read_aw_kernel<true, 4, 8>));
            else
                emit_rc = ch_dec ? HC_READ_AW((hc_read_aw_kernel<true, 0, 0, r4dchain>))
                                 : HC_READ_AW((hc_read_aw_kernel<true>));
        } else {
            emit_rc = ch_dec ? HC_READ_AW((hc_read_aw_kernel<false, 0, 0, r4dchain>))
                             : HC_READ_AW((hc_read_aw_kernel<false>));
        }
#undef HC_READ_AW
    } else if (pre_per == 10) emit_rc = ch_dec ? HC_READ_A((hc_read_a_kernel<true, 4, 10, r4dchain>))
                                               : HC_READ_A((hc_read_a_kernel<true, 4, 10>));
    else if (pre_per == 8)    emit_rc = ch_dec ? HC_READ_A((hc_read_a_kernel<true, 4, 8, r4dchain>))
                                               : HC_READ_A((hc_read_a_kernel<true, 4, 8>));
    else if (f8)              emit_rc = ch_dec ? HC_READ_A((hc_read_a_kernel<true, 0, 0, r4dchain>))
                                               : HC_READ_A((hc_read_a_kernel<true>));
    else                      emit_rc = ch_dec ? HC_READ_A((hc_read_a_kernel<false, 0, 0, r4dchain>))
                                               : HC_READ_A((hc_read_a_kernel<false>));
#undef HC_READ_A
#undef HC_GS_ARGS
    if (emit_rc != RAD_OK) return R4D_NO(RAD_E_DEVICE);
    if (hipGetLastError() != hipSuccess) return R4D_NO(RAD_E_DEVICE);

    /* Up product and mix in one launch whenever hc divides a workgroup's 64 rows and the
     * finisher's counters fit (always, at this model's hc 4). */
    const long long ipb   = (hc > 0 && (kUpRows % hc) == 0) ? kUpRows / hc : 0;
    const long long slots = ((rows + hc_up_rg(rows, lr) - 1) / hc_up_rg(rows, lr)) * (n / kUpTB);
    unsigned int* mctr = nullptr;
    fused = ipb > 0 && (kUpTB % ipb) == 0 && (n % ipb) == 0 && slots <= (long long)kMaxMixCtr;
    if (fused && any_q) {
        mctr = hc_mix_ctr(s);
        fused = (mctr != nullptr);
    }
    if (hcw) {
        unsigned int* const qctr = any_q ? mctr : nullptr;
#define HC_UPW_E(RG_, I8_, CH_, LR_, F8_)                                                        \
        emit_rc = R4D_EMIT(s, (hc_up_w_kernel<RG_, I8_, CH_, LR_, F8_>),                         \
                           dim3((unsigned)(n / kHcBCh)), dim3(kThreads), 0,                       \
                           (const unsigned char*)up->data, (long)uld, (const unsigned short*)dbuf, \
                           (const unsigned short*)h->data, (const float*)w->data,                \
                           (const float*)scale, (unsigned short*)x->data,                         \
                           q ? (unsigned char*)q->data : nullptr, q ? (float*)qs->data : nullptr, \
                           rq ? (unsigned char*)rq->data : nullptr,                               \
                           rq ? (float*)rqs->data : nullptr, qctr, (long)rows, (long)n, (long)lr, \
                           (long)hrow, (long)xrow, (long)qrow, (long)srow, (long)rqrow,           \
                           (long)rsrow, wadd)
#define HC_UPW_F(RG_, I8_, CH_, LR_) do { if (f8) HC_UPW_E(RG_, I8_, CH_, LR_, true); else HC_UPW_E(RG_, I8_, CH_, LR_, false); } while (0)
#define HC_UPW_K(RG_, I8_, LR_)                                                                  \
        do { if (chain) HC_UPW_F(RG_, I8_, r4dchain, LR_); else HC_UPW_F(RG_, I8_, R4dUnchained, LR_); } while (0)
#define HC_UPW_R(RG_, LR_) do { if (i8) HC_UPW_K(RG_, true, LR_); else HC_UPW_K(RG_, false, LR_); } while (0)
#define HC_UPW_SW(LR_)                                                                           \
        do { if (rows > 32) { if constexpr (LR_ == 256) { if (chain) { if (i8) HC_UPW_E(48, true, r4dchain, 256, true); else HC_UPW_E(48, false, r4dchain, 256, true); } else { if (i8) HC_UPW_E(48, true, R4dUnchained, 256, true); else HC_UPW_E(48, false, R4dUnchained, 256, true); } } } \
        else if (rows > 16) { HC_UPW_R(32, LR_); }                                               \
        else switch (rows) {                                                                     \
            case 16: HC_UPW_R(16, LR_); break; case 15: HC_UPW_R(15, LR_); break;                \
            case 14: HC_UPW_R(14, LR_); break; case 13: HC_UPW_R(13, LR_); break;                \
            case 12: HC_UPW_R(12, LR_); break; case 11: HC_UPW_R(11, LR_); break;                \
            case 10: HC_UPW_R(10, LR_); break; case 9:  HC_UPW_R(9, LR_); break;                 \
            case 8:  HC_UPW_R(8, LR_); break;  case 7:  HC_UPW_R(7, LR_); break;                 \
            case 6:  HC_UPW_R(6, LR_); break;  case 5:  HC_UPW_R(5, LR_); break;                 \
            case 4:  HC_UPW_R(4, LR_); break;  case 3:  HC_UPW_R(3, LR_); break;                 \
            case 2:  HC_UPW_R(2, LR_); break;  default: HC_UPW_R(1, LR_); break;                 \
        } } while (0)
        if (lr == 256) { HC_UPW_SW(256); }
        else           { HC_UPW_SW(320); }
#undef HC_UPW_SW
#undef HC_UPW_R
#undef HC_UPW_K
#undef HC_UPW_F
#undef HC_UPW_E
    } else if (fused)
        emit_rc = hc_up_mix_launch(up, (long)uld, f8, i8, dbuf,
                                   aw ? ubuf : (const unsigned short*)h->data,
                                   (const float*)w->data,
                                   scale, (unsigned short*)x->data,
                                   q ? (unsigned char*)q->data : nullptr,
                                   q ? (float*)qs->data : nullptr,
                                   rq ? (unsigned char*)rq->data : nullptr,
                                   rq ? (float*)rqs->data : nullptr, mctr, rows, n, (int)hc, lr,
                                   aw ? HN : hrow, xrow, qrow, srow, rqrow, rsrow, wadd, s,
                                   aw ? (unsigned short*)h->data : nullptr, hrow, ch_dec);
    else if (aw)
        return R4D_NO(RAD_E_INVAL);   /* h' would not reach `h`: the decision above is out of step */
    else
        emit_rc = hc_up_launch(up, (long)uld, f8, dbuf, ubuf, rows, HN, lr, s);
    if (emit_rc != RAD_OK) return R4D_NO(RAD_E_DEVICE);
    if (hipGetLastError() != hipSuccess) return R4D_NO(RAD_E_DEVICE);
    }

    if (!fused) {
#define HC_MIX_EMIT(I8_)                                                                         \
        R4D_EMIT(s, hc_mix_kernel<I8_>,                                                          \
                 dim3((unsigned)rows, (unsigned)(n / kUpTB)),                                    \
                 dim3(kThreads), 0,                                                              \
                 (const unsigned short*)h->data, (const float*)w->data, ubuf, scale,             \
                 (unsigned short*)x->data, q ? (unsigned char*)q->data : nullptr,                \
                 q ? (float*)qs->data : nullptr,                                                 \
                 rq ? (unsigned char*)rq->data : nullptr,                                        \
                 rq ? (float*)rqs->data : nullptr,                                               \
                 (long)rows, (long)n, (int)hc, (long)hrow, (long)xrow,                           \
                 (long)qrow, (long)srow, (long)rqrow, (long)rsrow, wadd)
        emit_rc = i8 ? HC_MIX_EMIT(true) : HC_MIX_EMIT(false);
#undef HC_MIX_EMIT
    }

    if (emit_rc != RAD_OK) return emit_rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

extern "C" int r4d_rad_hc_read(const RadArgs* a, RadStream s) { return hc_read_impl(a, s, nullptr); }

enum { HCR_INJP = HCR_RS + 1 };
extern "C" int r4d_rad_hc_write_read(const RadArgs* a, RadStream s) {
    const RadTensor* injp = r4d_opt(a, HCR_INJP);
    if (!injp) return R4D_NO(RAD_E_INVAL);
    return hc_read_impl(a, s, injp);
}

extern "C" void r4d_hc_read_pin_prefill(int form) { g_hc_prefill_form = form; }
/* 0 the launcher's rule; 1 the two-grid form (and the 64-row tile from 33 rows); 2 the rule with the
 * 64-row tile from 33 rows; 3 the rule with the 48-row tile at kTNT columns a workgroup. */
extern "C" void r4d_hc_read_pin_decode(int form) { g_hc_decode_form = form; }
