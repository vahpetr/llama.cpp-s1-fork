/* gen_hc.hip -- Qwen4-Exp's gated residual on any AMD GPU: hc_enter, hc_write, hc_read and
 * hc_write_read, for a card with no library of its own that serves them (Vega 20, RDNA2).
 *
 *   hc_enter       h[s]   = x                                  hc copies of the embedding
 *   hc_write       h[s]  += inj[s] * y
 *   hc_read        N      = grouped_rmsnorm(h)                 bf16(h * rsqrt(ss/n + eps) * (w + wadd))
 *                  d      = bf16(silu(W_down @ N / hc))        [lowrank]
 *                  x      = mean_s( bf16(sigmoid(W_up @ d))[s] * N[s] )
 *                  inj[s] = 2 * sigmoid(W_inj[s] . N / hc)
 *                  plus, optionally, x's block-scaled 8-bit codes (int8 or E4M3, one scale a
 *                  128-group) and the same codes of x's 128-wide unnormalised Hadamard rotation.
 *   hc_write_read  hc_write with the previous block's gains, then hc_read of the updated stream.
 *
 * The oracle is libref/ref_hc.cpp. None of the launches needs a wave width. Past kSmallM rows
 * (prefill), three a read:
 *
 *   norm  one workgroup a row. The previous write (hc_write_read) is applied in place, then each
 *         stream's sum of squares is accumulated in double (as the reference does), N goes to
 *         scratch rounded to bf16, and the inject gates are reduced from N in the same block.
 *   down  d = N . W_down^T: a 32-lane group two lowrank outputs, lanes along K four values at a
 *         time (one E4M3 scale group a 128-wide step), sixteen rows a workgroup sharing each
 *         weight load and each load of N serving both outputs (each sum in the same order as
 *         with one output and four rows).
 *   mix   one thread a channel, a workgroup a 128-channel group of up to sixteen rows: the up
 *         product, the gated mean, and both twins, which close inside the block because a group
 *         is the block's own 128 channels. Each W_up value a thread decodes serves sixteen rows;
 *         d sits in LDS as the bf16 it already is (8 KiB at lowrank <= 256).
 *
 * Those shapes are a decode step's worst case: at M = 1 the norm is one workgroup, the down
 * product lowrank / 8 and the mix n / 128 (1, 32 and 16 at Qwen4-Exp's n = 2048, lowrank 256),
 * and the mix's threads each walk their own mixing-matrix row four bytes at a time, 272 bytes
 * apart from their neighbours'. On a 60-CU Vega 20 that read was half of a decode step's device
 * time. Up to kSmallM rows a read is four launches shaped for the matrices instead of the rows:
 *
 *   norm   one workgroup a (stream, row): the same loops and reduction tree, so h and N are the
 *          bytes the one-a-row kernel writes.
 *   down   the lowrank outputs and the hc inject gates as one product over N: four 32-lane
 *          groups an output, each a quarter of K sixteen values a lane (one 16-byte load of
 *          E4M3 codes, two of bf16), the quarters summed in a fixed order in LDS.
 *   gate   sigmoid(W_up @ d) for every (stream, channel), a 32-lane group a mixing-matrix row
 *          read along the row, stored as the bf16 the mean rounds it to.
 *   mix    the large-M mix with the gates read instead of computed: the mean and both twins.
 *
 * The mixing matrices are bf16 [rows, K] or, at `mix` e4m3, the stored rows libr4d and libhalo
 * read (kernelcommon/rad_gpu_hc_fp8.h: K E4M3 codes, K/G f32 scales, padded to 16 bytes), laid
 * out by gen_hc_layout.cpp from the container's codes and scale planes.
 *
 * Every product is an f32 accumulation in a different order from the reference's, so results
 * agree to rounding, not bit for bit; the norm, rounding points and twin quantisers are the
 * reference's own. Compiled with fp contraction off.
 * */
#include "gen_plugin.h"
#include "gen_common.h"
#include "rad_gpu_hc_fp8.h"
#include "rad_host_common.h"

#include <cstdint>
#include <cstring>

namespace {

constexpr int kNormThr = 256;
constexpr int kDownThr = 256;     /* eight 32-lane groups: eight lowrank outputs a block */
constexpr int kDownRows = 4;      /* rows a block shares each weight load across */
constexpr int kMixThr = 128;      /* one channel a thread: one 128-group a block */
constexpr int kMixRows = 4;
/* Past kSmallM: rows down and mix share each weight load across, and lowrank outputs a down group
 * shares each load of N across. */
constexpr int kPrefillRows = 16;
constexpr int kDownOuts = 2;
constexpr int kMaxLowrank = 512;
constexpr long kSmallM = 32;      /* rows up to which a read takes the decode-shaped launches */
constexpr int kSplitThr = 256;    /* down and gate: eight 32-lane groups */
constexpr int kSplitK = 4;        /* down: groups an output, each a quarter of K */
constexpr int kGateRows = 4;      /* gate: mixing-matrix rows a group */

__device__ __forceinline__ float hc_sigmoid(float v) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-v)));
}
__device__ __forceinline__ float hc_bfr(float v) { return gen_bf2f(gen_f2bf(v)); }

/* ------------------------------------------------------------------ hc_enter / hc_write */
__global__ void hc_enter_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ h,
                                long n, int hc, long total) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const long r = t / n, i = t - r * n;
    const uint16_t v = x[t];
    for (int c = 0; c < hc; ++c) h[(r * hc + c) * n + i] = v;
}

__global__ void hc_write_kernel(const uint16_t* __restrict__ y, const uint16_t* __restrict__ inj,
                                uint16_t* __restrict__ h, long n, int hc, long total) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const long r = t / n, i = t - r * n;
    const float yv = gen_bf2f(y[t]);
    for (int c = 0; c < hc; ++c) {
        const long j = (r * hc + c) * n + i;
        const float g = gen_bf2f(inj[r * hc + c]);
        h[j] = gen_f2bf(__fadd_rn(gen_bf2f(h[j]), __fmul_rn(g, yv)));
    }
}

/* ------------------------------------------------------------------ hc_read */
struct ReadP {
    uint16_t* h;                 /* [M, hc*n], written only by the fused write */
    const float* w;              /* [hc*n] gain */
    const void* down;            /* [lr, hc*n] bf16, or stored E4M3 rows */
    const void* up;              /* [hc*n, lr] */
    const uint16_t* injw;        /* [hc, hc*n] or null */
    uint16_t* x;                 /* [M, n]: the previous block's output on entry to a fused read */
    uint16_t* inj;               /* [M, hc] or null */
    const uint16_t* inj_prev;    /* [M, hc] or null: hc_write_read's previous gains */
    void* q;  float* s;          /* plain twin, or null */
    void* rq; float* rs;         /* rotated twin, or null */
    uint16_t* N;                 /* scratch [M, hc*n] */
    float* d;                    /* scratch [M, lr] */
    uint16_t* G;                 /* scratch [M, hc*n]: the gates, up to kSmallM rows */
    long M, n, hn;
    int hc, lr;
    float eps, wadd;
    long down_rb, up_rb;         /* stored E4M3 row bytes */
    int up_g;                    /* mix_up's scale group (lr / 4) */
    int q_i8, rq_i8;
};

__global__ __launch_bounds__(kNormThr) void hc_norm_kernel(ReadP P) {
    __shared__ double red_d[kNormThr];
    __shared__ float red_f[kNormThr];
    __shared__ float scl;
    const long m = blockIdx.x;
    const int tid = threadIdx.x;
    uint16_t* hr = P.h + m * P.hn;
    uint16_t* Nr = P.N + m * P.hn;

    if (P.inj_prev) {
        const uint16_t* yr = P.x + m * P.n;
        for (long j = tid; j < P.hn; j += kNormThr) {
            const long c = j / P.n, i = j - c * P.n;
            const float g = gen_bf2f(P.inj_prev[m * P.hc + c]);
            hr[j] = gen_f2bf(__fadd_rn(gen_bf2f(hr[j]), __fmul_rn(g, gen_bf2f(yr[i]))));
        }
        __syncthreads();
    }

    for (int c = 0; c < P.hc; ++c) {
        const uint16_t* hs = hr + (long)c * P.n;
        double ss = 0.0;
        for (long i = tid; i < P.n; i += kNormThr) {
            const double v = (double)gen_bf2f(hs[i]);
            ss += v * v;
        }
        red_d[tid] = ss;
        __syncthreads();
        for (int o = kNormThr / 2; o > 0; o >>= 1) {
            if (tid < o) red_d[tid] += red_d[tid + o];
            __syncthreads();
        }
        if (tid == 0) {
            const float ms = (float)(red_d[0] / (double)P.n);
            scl = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ms, P.eps)));
        }
        __syncthreads();
        const float sc = scl;
        for (long i = tid; i < P.n; i += kNormThr) {
            const long j = (long)c * P.n + i;
            const float v = __fmul_rn(__fmul_rn(gen_bf2f(hs[i]), sc), __fadd_rn(P.w[j], P.wadd));
            Nr[j] = gen_f2bf(v);
        }
        __syncthreads();
    }

    if (!P.injw) return;
    for (int c = 0; c < P.hc; ++c) {
        const uint16_t* wr = P.injw + (long)c * P.hn;
        float acc = 0.0f;
        for (long i = tid; i < P.hn; i += kNormThr)
            acc = __fadd_rn(acc, __fmul_rn(gen_bf2f(Nr[i]), gen_bf2f(wr[i])));
        red_f[tid] = acc;
        __syncthreads();
        for (int o = kNormThr / 2; o > 0; o >>= 1) {
            if (tid < o) red_f[tid] = __fadd_rn(red_f[tid], red_f[tid + o]);
            __syncthreads();
        }
        if (tid == 0)
            P.inj[m * P.hc + c] =
                gen_f2bf(__fmul_rn(2.0f, hc_sigmoid(__fdiv_rn(red_f[0], (float)P.hc))));
        __syncthreads();
    }
}

/* Four consecutive mixing-matrix values of row `r` from column `k` (k a multiple of 4). */
template <bool E4M3>
__device__ __forceinline__ void mix4(const void* base, long rb, long r, long K, long k, int G,
                                     float o[4]) {
    if constexpr (E4M3) {
        const uint8_t* row = (const uint8_t*)base + r * rb;
        const uint32_t c = *(const uint32_t*)(row + k);
        const float sc = ((const float*)(row + K))[k / G];
#pragma unroll
        for (int t = 0; t < 4; ++t) o[t] = __fmul_rn(gen_e4m3_to_f32((c >> (8 * t)) & 0xffu), sc);
    } else {
        const uint16_t* row = (const uint16_t*)base + r * K;
        const uint2 c = *(const uint2*)(row + k);
        o[0] = bf16w_lo(c.x); o[1] = bf16w_hi(c.x); o[2] = bf16w_lo(c.y); o[3] = bf16w_hi(c.y);
    }
}

/* J lowrank outputs a 32-lane group, R rows a workgroup: each step loads the rows' N values once
 * for J outputs. With one output a group that was R 8-byte loads of N for every four weights
 * a lane, which at R = 16 is more vector-memory traffic than arithmetic. Each (output, row) sum
 * is the same sequence of operations for any J. */
template <bool E4M3, int R, int J>
__global__ __launch_bounds__(kDownThr) void hc_down_kernel(ReadP P) {
    const int lane = threadIdx.x & 31, grp = threadIdx.x >> 5;
    const long j0 = ((long)blockIdx.x * (kDownThr / 32) + grp) * J;
    const long m0 = (long)blockIdx.y * R;
    float acc[J][R];
#pragma unroll
    for (int o = 0; o < J; ++o)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[o][r] = 0.0f;
    if (j0 < P.lr) {
        for (long k = lane * 4; k < P.hn; k += 128) {
            float w[J][4];
#pragma unroll
            for (int o = 0; o < J; ++o) {
                if (j0 + o < P.lr)
                    mix4<E4M3>(P.down, P.down_rb, j0 + o, P.hn, k, (int)rad_gpu_hc8::kDownGroup,
                               w[o]);
                else
                    w[o][0] = w[o][1] = w[o][2] = w[o][3] = 0.0f;
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (m0 + r < P.M) {
                    const uint2 nv = *(const uint2*)(P.N + (m0 + r) * P.hn + k);
                    const float nn[4] = { bf16w_lo(nv.x), bf16w_hi(nv.x), bf16w_lo(nv.y),
                                          bf16w_hi(nv.y) };
#pragma unroll
                    for (int o = 0; o < J; ++o)
#pragma unroll
                        for (int t = 0; t < 4; ++t)
                            acc[o][r] = __fadd_rn(acc[o][r], __fmul_rn(nn[t], w[o][t]));
                }
            }
        }
    }
    /* Every group reaches the shuffles (none returns early), so a wave never diverges round one. */
#pragma unroll
    for (int o = 0; o < J; ++o)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float v = gen_wave_sum32(acc[o][r]);
            if (lane == 0 && m0 + r < P.M && j0 + o < P.lr) {
                const float a = __fdiv_rn(v, (float)P.hc);
                P.d[(m0 + r) * P.lr + j0 + o] = hc_bfr(__fmul_rn(a, hc_sigmoid(a)));
            }
        }
}

/* One 128-group's 8-bit codes from the block's LDS values: scale amax/top, codes v/scale
 * clamped, int8 rounded to nearest even, E4M3 by RTNE. */
__device__ __forceinline__ void hc_q8_group(const float* v, int t, float* red, void* q, float* s,
                                            long qoff, long soff, bool i8) {
    red[t] = fabsf(v[t]);
    __syncthreads();
    for (int o = kMixThr / 2; o > 0; o >>= 1) {
        if (t < o) red[t] = fmaxf(red[t], red[t + o]);
        __syncthreads();
    }
    const float amax = red[0];
    __syncthreads();
    const float top = i8 ? 127.0f : 448.0f;
    const float sc = amax > 0.0f ? __fmul_rn(amax, __fdiv_rn(1.0f, top)) : 1.0f;
    const float inv = __fdiv_rn(1.0f, sc);
    float c = __fmul_rn(v[t], inv);
    c = fminf(fmaxf(c, -top), top);
    if (i8) ((int8_t*)q)[qoff + t] = (int8_t)rintf(c);
    else ((uint8_t*)q)[qoff + t] = (uint8_t)gen_f32_to_e4m3(c);
    if (t == 0) s[soff] = sc;
}

/* PRE: the gates were computed by hc_gate_kernel (up to kSmallM rows); the mean reads them. */
/* R rows a workgroup, lowrank up to LRM. d is held in LDS as bf16: down stores it already
 * rounded to bf16 (hc_bfr), so the halfword is exact, and R = 16 rows at LRM = 256 take 8 KiB. */
template <bool E4M3, bool PRE, int R, int LRM>
__global__ __launch_bounds__(kMixThr) void hc_mix_kernel(ReadP P) {
    __shared__ uint16_t dl[PRE ? 1 : R][PRE ? 1 : LRM];
    __shared__ float xv[kMixThr];
    __shared__ float red[kMixThr];
    const int t = threadIdx.x;
    const long g = blockIdx.x, i = g * kMixThr + t;
    const long m0 = (long)blockIdx.y * R;
    const int rows = (int)((P.M - m0) < R ? (P.M - m0) : R);
    if constexpr (!PRE) {
        for (int r = 0; r < rows; ++r)
            for (int j = t; j < P.lr; j += kMixThr) dl[r][j] = gen_f2bf(P.d[(m0 + r) * P.lr + j]);
        __syncthreads();
    }

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int c = 0; c < P.hc; ++c) {
        const long row = (long)c * P.n + i;
        if constexpr (PRE) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r >= rows) break;
                const float nv = gen_bf2f(P.N[(m0 + r) * P.hn + row]);
                acc[r] = __fadd_rn(acc[r], __fmul_rn(gen_bf2f(P.G[(m0 + r) * P.hn + row]), nv));
            }
            continue;
        }
        float gv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) gv[r] = 0.0f;
        for (int j = 0; j < P.lr; j += 4) {
            float w[4];
            mix4<E4M3>(P.up, P.up_rb, row, P.lr, j, P.up_g, w);
            /* A guard, not a break: an early exit stops the sixteen-row loop unrolling. */
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r < rows) {
                    const uint2 dv = *(const uint2*)&dl[r][j];
                    const float dd[4] = { bf16w_lo(dv.x), bf16w_hi(dv.x), bf16w_lo(dv.y),
                                          bf16w_hi(dv.y) };
#pragma unroll
                    for (int u = 0; u < 4; ++u) gv[r] = __fadd_rn(gv[r], __fmul_rn(dd[u], w[u]));
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                const float nv = gen_bf2f(P.N[(m0 + r) * P.hn + row]);
                acc[r] = __fadd_rn(acc[r], __fmul_rn(hc_bfr(hc_sigmoid(gv[r])), nv));
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        const long m = m0 + r;
        const uint16_t xb = gen_f2bf(__fdiv_rn(acc[r], (float)P.hc));
        P.x[m * P.n + i] = xb;
        if (!P.q && !P.rq) continue;
        xv[t] = gen_bf2f(xb);
        __syncthreads();
        const long ngrp = P.n / kMixThr;
        if (P.q) hc_q8_group(xv, t, red, P.q, P.s, m * P.n + g * kMixThr, m * ngrp + g, P.q_i8);
        if (P.rq) {
            /* The reference's in-place butterfly, stage by stage, so each output is the same
             * sequence of f32 adds. */
            for (int hh = 1; hh < kMixThr; hh <<= 1) {
                const bool lo = (t & hh) == 0;
                const float a = xv[lo ? t : t - hh], b = xv[lo ? t + hh : t];
                __syncthreads();
                xv[t] = lo ? __fadd_rn(a, b) : __fsub_rn(a, b);
                __syncthreads();
            }
            hc_q8_group(xv, t, red, P.rq, P.rs, m * P.n + g * kMixThr, m * ngrp + g, P.rq_i8);
        }
        __syncthreads();
    }
}

/* ------------------------------------------------------------------ hc_read up to kSmallM rows */

/* hc_norm_kernel's work for one stream of one row: grid (hc, M). Each stream's write, sum of
 * squares and N touch only that stream's n values, so the streams are independent; the loops
 * and the reduction tree are the one-a-row kernel's, so the bytes are too. */
__global__ __launch_bounds__(kNormThr) void hc_norm_stream_kernel(ReadP P) {
    __shared__ double red_d[kNormThr];
    __shared__ float scl;
    const int c = (int)blockIdx.x;
    const long m = blockIdx.y;
    const int tid = threadIdx.x;
    uint16_t* hs = P.h + m * P.hn + (long)c * P.n;
    uint16_t* Ns = P.N + m * P.hn + (long)c * P.n;

    if (P.inj_prev) {
        const uint16_t* yr = P.x + m * P.n;
        const float g = gen_bf2f(P.inj_prev[m * P.hc + c]);
        for (long i = tid; i < P.n; i += kNormThr)
            hs[i] = gen_f2bf(__fadd_rn(gen_bf2f(hs[i]), __fmul_rn(g, gen_bf2f(yr[i]))));
        __syncthreads();
    }

    double ss = 0.0;
    for (long i = tid; i < P.n; i += kNormThr) {
        const double v = (double)gen_bf2f(hs[i]);
        ss += v * v;
    }
    red_d[tid] = ss;
    __syncthreads();
    for (int o = kNormThr / 2; o > 0; o >>= 1) {
        if (tid < o) red_d[tid] += red_d[tid + o];
        __syncthreads();
    }
    if (tid == 0) {
        const float ms = (float)(red_d[0] / (double)P.n);
        scl = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ms, P.eps)));
    }
    __syncthreads();
    const float sc = scl;
    const float* wc = P.w + (long)c * P.n;
    for (long i = tid; i < P.n; i += kNormThr)
        Ns[i] = gen_f2bf(__fmul_rn(__fmul_rn(gen_bf2f(hs[i]), sc), __fadd_rn(wc[i], P.wadd)));
}

/* Sixteen bf16 values from a 32-byte-aligned address. */
__device__ __forceinline__ void bf16x16(const uint16_t* p, float o[16]) {
    const uint4 a = *(const uint4*)p, b = *(const uint4*)(p + 8);
    const uint32_t w[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
#pragma unroll
    for (int t = 0; t < 8; ++t) { o[2 * t] = bf16w_lo(w[t]); o[2 * t + 1] = bf16w_hi(w[t]); }
}

/* Outputs j < lr are d (W_down's row j), j >= lr the inject gate of stream j - lr (W_inj's row,
 * always bf16). Grid ((outputs + 1) / 2, row blocks of kDownRows): a workgroup's eight groups are
 * two outputs x kSplitK quarters, and a 64-lane wave holds two groups of one output, so the
 * output kind never diverges inside a wave (lr is a multiple of 4). Quarter s of a group reads
 * the 512-value steps s, s + 4, ... of the row, lane l sixteen values at 16 l of the step; a
 * step's sixteen E4M3 codes share one scale (G = 128). */
template <bool E4M3>
__global__ __launch_bounds__(kSplitThr) void hc_down_split_kernel(ReadP P) {
    __shared__ float part[kSplitThr / 32][kDownRows];
    const int lane = threadIdx.x & 31, grp = threadIdx.x >> 5;
    const int s = grp % kSplitK;
    const long j = (long)blockIdx.x * (kSplitThr / 32 / kSplitK) + grp / kSplitK;
    const long m0 = (long)blockIdx.y * kDownRows;
    const long nout = P.lr + (P.injw ? P.hc : 0);
    const bool live = j < nout;
    const bool is_inj = j >= P.lr;
    float acc[kDownRows];
#pragma unroll
    for (int r = 0; r < kDownRows; ++r) acc[r] = 0.0f;
    if (live) {
        for (long k = ((long)s * 32 + lane) * 16; k < P.hn; k += (long)kSplitK * 512) {
            float w[16];
            if (is_inj) {
                bf16x16(P.injw + (j - P.lr) * P.hn + k, w);
            } else if constexpr (E4M3) {
                const uint8_t* row = (const uint8_t*)P.down + j * P.down_rb;
                const uint4 c = *(const uint4*)(row + k);
                const float sc = ((const float*)(row + P.hn))[k / rad_gpu_hc8::kDownGroup];
                const uint32_t cw[4] = { c.x, c.y, c.z, c.w };
#pragma unroll
                for (int t = 0; t < 16; ++t)
                    w[t] = __fmul_rn(gen_e4m3_to_f32((cw[t >> 2] >> (8 * (t & 3))) & 0xffu), sc);
            } else {
                bf16x16((const uint16_t*)P.down + j * P.hn + k, w);
            }
#pragma unroll
            for (int r = 0; r < kDownRows; ++r) {
                if (m0 + r >= P.M) break;
                float nn[16];
                bf16x16(P.N + (m0 + r) * P.hn + k, nn);
#pragma unroll
                for (int t = 0; t < 16; ++t) acc[r] = __fadd_rn(acc[r], __fmul_rn(nn[t], w[t]));
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kDownRows; ++r) {
        const float v = gen_wave_sum32(acc[r]);
        if (lane == 0) part[grp][r] = v;
    }
    __syncthreads();
    if (!live || s != 0 || lane >= kDownRows) return;
    const int r = lane;
    const long m = m0 + r;
    if (m >= P.M) return;
    float v = part[grp][r];
#pragma unroll
    for (int q = 1; q < kSplitK; ++q) v = __fadd_rn(v, part[grp + q][r]);
    const float a = __fdiv_rn(v, (float)P.hc);
    if (is_inj)
        P.inj[m * P.hc + (j - P.lr)] = gen_f2bf(__fmul_rn(2.0f, hc_sigmoid(a)));
    else
        P.d[m * P.lr + j] = hc_bfr(__fmul_rn(a, hc_sigmoid(a)));
}

/* G[m, row] = bf16(sigmoid(W_up[row] . d[m])) for every row (stream c, channel i) = c * n + i.
 * Grid (hn / (8 * kGateRows), row blocks of kMixRows): a group takes kGateRows consecutive rows,
 * lanes along the row four values at a time, so a group reads 128 contiguous bytes of E4M3 codes
 * a step (one scale each: the up group is a multiple of 16). */
template <bool E4M3>
__global__ __launch_bounds__(kSplitThr) void hc_gate_kernel(ReadP P) {
    __shared__ float dl[kMixRows][kMaxLowrank];
    const int lane = threadIdx.x & 31, grp = threadIdx.x >> 5;
    const long m0 = (long)blockIdx.y * kMixRows;
    const int rows = (int)((P.M - m0) < kMixRows ? (P.M - m0) : kMixRows);
    for (int r = 0; r < rows; ++r)
        for (int jj = threadIdx.x; jj < P.lr; jj += kSplitThr) dl[r][jj] = P.d[(m0 + r) * P.lr + jj];
    __syncthreads();

    const long row0 = ((long)blockIdx.x * (kSplitThr / 32) + grp) * kGateRows;
    float gv[kGateRows][kMixRows];
#pragma unroll
    for (int u = 0; u < kGateRows; ++u)
#pragma unroll
        for (int r = 0; r < kMixRows; ++r) gv[u][r] = 0.0f;
    for (int jj = lane * 4; jj < P.lr; jj += 128) {
#pragma unroll
        for (int u = 0; u < kGateRows; ++u) {
            float w[4];
            mix4<E4M3>(P.up, P.up_rb, row0 + u, P.lr, jj, P.up_g, w);
#pragma unroll
            for (int r = 0; r < kMixRows; ++r) {
                if (r >= rows) break;
#pragma unroll
                for (int t = 0; t < 4; ++t)
                    gv[u][r] = __fadd_rn(gv[u][r], __fmul_rn(dl[r][jj + t], w[t]));
            }
        }
    }
#pragma unroll
    for (int u = 0; u < kGateRows; ++u)
#pragma unroll
        for (int r = 0; r < kMixRows; ++r) {
            if (r >= rows) break;
            const float v = gen_wave_sum32(gv[u][r]);
            if (lane == u * kMixRows + r)
                P.G[(m0 + r) * P.hn + row0 + u] = gen_f2bf(hc_sigmoid(v));
        }
}

int64_t align256(int64_t v) { return (v + 255) & ~(int64_t)255; }

/* Scratch at M rows: N, then d, then (up to kSmallM rows) the gates. */
int64_t read_scratch(long long M, long long hn, long long lr) {
    const long long Ms = M < kSmallM ? M : kSmallM;
    return align256(M * hn * 2) + align256(M * lr * 4) + Ms * hn * 2;
}

bool contig_rows(const RadTensor* t) { return t && t->data && gen_contig(t); }

int read_launch(const RadArgs* a, RadStream stream, bool fused) {
    if (a->n_t < (fused ? 12 : 6)) return GEN_NO(RAD_E_INVAL);
    const RadTensor* h = &a->t[0];
    const RadTensor* w = &a->t[1];
    const RadTensor* down = &a->t[2];
    const RadTensor* up = &a->t[3];
    const RadTensor* injw = gen_opt(a, 4);
    const RadTensor* x = &a->t[5];
    const RadTensor* inj = gen_opt(a, 6);
    const RadTensor* q = gen_opt(a, 7);
    const RadTensor* s = gen_opt(a, 8);
    const RadTensor* rq = gen_opt(a, 9);
    const RadTensor* rs = gen_opt(a, 10);
    const RadTensor* injp = fused ? gen_opt(a, 11) : nullptr;
    if (fused && !injp) return GEN_NO(RAD_E_INVAL);

    const long long n = gen_geti_or(a, "n", 0), hc = gen_geti_or(a, "hc", 0);
    const long long lr = gen_geti_or(a, "lowrank", 0);
    const char* mix = gen_gets(a, "mix");
    const bool e4m3 = mix && !std::strcmp(mix, "e4m3");
    if (n <= 0 || n % kMixThr || hc < 2 || hc > 8 || lr <= 0 || lr % 4 || lr > kMaxLowrank)
        return GEN_NO(RAD_E_SHAPE);
    const long long hn = hc * n;
    if (!contig_rows(h) || !contig_rows(x) || h->dtype != RAD_BF16 || x->dtype != RAD_BF16 ||
        !w->data || w->dtype != RAD_F32 || gen_numel(w) < hn)
        return GEN_NO(RAD_E_DTYPE);
    const long long M = rad_host::band_rows(gen_numel(h) / hn, gen_geti_or(a, "M", 0));
    if (M <= 0 || gen_numel(x) < M * n) return GEN_NO(RAD_E_SHAPE);

    ReadP P{};
    P.h = (uint16_t*)h->data; P.w = (const float*)w->data;
    P.down = down->data; P.up = up->data;
    P.x = (uint16_t*)x->data;
    P.M = M; P.n = n; P.hn = hn; P.hc = (int)hc; P.lr = (int)lr;
    P.eps = (float)gen_getf(a, "eps", 1e-6);
    P.wadd = (float)gen_getf(a, "wadd", 0.0);
    if (e4m3) {
        const int64_t gd = rad_gpu_hc8::down_group(hn), gu = rad_gpu_hc8::up_group(lr);
        if (!rad_gpu_hc8::group_ok(hn, gd) || !rad_gpu_hc8::group_ok(lr, gu))
            return GEN_NO(RAD_E_SHAPE);
        P.down_rb = rad_gpu_hc8::row_bytes(hn, gd);
        P.up_rb = rad_gpu_hc8::row_bytes(lr, gu);
        P.up_g = (int)gu;
        if (!down->data || !up->data || down->dtype != RAD_F8E4M3 || up->dtype != RAD_F8E4M3)
            return GEN_NO(RAD_E_DTYPE);
    } else {
        if (!contig_rows(down) || !contig_rows(up) || down->dtype != RAD_BF16 ||
            up->dtype != RAD_BF16 || gen_numel(down) < lr * hn || gen_numel(up) < lr * hn)
            return GEN_NO(RAD_E_DTYPE);
        P.up_g = (int)lr;
    }
    if (injw) {
        if (!contig_rows(injw) || injw->dtype != RAD_BF16 || gen_numel(injw) < hc * hn ||
            !contig_rows(inj) || inj->dtype != RAD_BF16 || gen_numel(inj) < M * hc)
            return GEN_NO(RAD_E_SHAPE);
        P.injw = (const uint16_t*)injw->data;
        P.inj = (uint16_t*)inj->data;
    }
    if (injp) {
        if (!contig_rows(injp) || injp->dtype != RAD_BF16 || gen_numel(injp) < M * hc ||
            (inj && inj->data == injp->data))
            return GEN_NO(RAD_E_INVAL);
        P.inj_prev = (const uint16_t*)injp->data;
    }
    const long long grp = gen_geti_or(a, "group", 0);
    if (q || rq) {
        /* A twin's scale group is this block's 128 channels. */
        if (grp != kMixThr) return GEN_NO(RAD_E_SHAPE);
    }
    if (q) {
        if (!s || !contig_rows(q) || !contig_rows(s) || s->dtype != RAD_F32 ||
            (q->dtype != RAD_I8 && q->dtype != RAD_F8E4M3) || gen_numel(q) < M * n ||
            gen_numel(s) < M * (n / kMixThr))
            return GEN_NO(RAD_E_SHAPE);
        P.q = q->data; P.s = (float*)s->data; P.q_i8 = q->dtype == RAD_I8;
    }
    if (rq) {
        if (!rs || !contig_rows(rq) || !contig_rows(rs) || rs->dtype != RAD_F32 ||
            (rq->dtype != RAD_I8 && rq->dtype != RAD_F8E4M3) || gen_numel(rq) < M * n ||
            gen_numel(rs) < M * (n / kMixThr))
            return GEN_NO(RAD_E_SHAPE);
        P.rq = rq->data; P.rs = (float*)rs->data; P.rq_i8 = rq->dtype == RAD_I8;
    }

    const int64_t needN = align256(M * hn * 2), needD = align256(M * lr * 4);
    if (!a->scratch || a->scratch_bytes < read_scratch(M, hn, lr)) return GEN_NO(RAD_E_INVAL);
    P.N = (uint16_t*)a->scratch;
    P.d = (float*)((char*)a->scratch + needN);
    P.G = (uint16_t*)((char*)a->scratch + needN + needD);
    if (M > 0x7fffffffLL) return GEN_NO(RAD_E_SHAPE);

    hipStream_t st = (hipStream_t)stream;
    const unsigned rb_down = (unsigned)((M + kDownRows - 1) / kDownRows);
    const unsigned rb_mix = (unsigned)((M + kMixRows - 1) / kMixRows);
    const dim3 gm((unsigned)(n / kMixThr), rb_mix);
    if (M <= kSmallM) {
        /* hn is a multiple of 8 * kGateRows and of 16 (n is of 128). */
        const long long nout = lr + (injw ? hc : 0);
        const int per = kSplitThr / 32 / kSplitK;
        const dim3 gn((unsigned)hc, (unsigned)M);
        const dim3 gd((unsigned)((nout + per - 1) / per), rb_down);
        const dim3 gg((unsigned)(hn / ((kSplitThr / 32) * kGateRows)), rb_mix);
        GEN_KLAUNCH(GEN_KNAME(hc_norm_stream_kernel), gn, dim3(kNormThr), st, P);
        if (e4m3) {
            GEN_KLAUNCH(GEN_KNAME(hc_down_split_kernel<true>), gd, dim3(kSplitThr), st, P);
            GEN_KLAUNCH(GEN_KNAME(hc_gate_kernel<true>), gg, dim3(kSplitThr), st, P);
        } else {
            GEN_KLAUNCH(GEN_KNAME(hc_down_split_kernel<false>), gd, dim3(kSplitThr), st, P);
            GEN_KLAUNCH(GEN_KNAME(hc_gate_kernel<false>), gg, dim3(kSplitThr), st, P);
        }
        GEN_KLAUNCH(GEN_KNAME(hc_mix_kernel<false, true, kMixRows, kMaxLowrank>), gm, dim3(kMixThr),
                    st, P);
        return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
    }
    /* Past kSmallM rows: kPrefillRows rows share each mixing-matrix load in down and mix. */
    const unsigned rb_pf = (unsigned)((M + kPrefillRows - 1) / kPrefillRows);
    GEN_KLAUNCH(GEN_KNAME(hc_norm_kernel), dim3((unsigned)M), dim3(kNormThr), st, P);
    const dim3 gd((unsigned)((lr + 8 * kDownOuts - 1) / (8 * kDownOuts)), rb_pf);
    const dim3 gp((unsigned)(n / kMixThr), rb_pf);
    const bool narrow = lr <= kMaxLowrank / 2;
    if (e4m3) {
        GEN_KLAUNCH(GEN_KNAME(hc_down_kernel<true, kPrefillRows, kDownOuts>), gd, dim3(kDownThr),
                    st, P);
        if (narrow)
            GEN_KLAUNCH(GEN_KNAME(hc_mix_kernel<true, false, kPrefillRows, kMaxLowrank / 2>), gp,
                        dim3(kMixThr), st, P);
        else
            GEN_KLAUNCH(GEN_KNAME(hc_mix_kernel<true, false, kPrefillRows, kMaxLowrank>), gp,
                        dim3(kMixThr), st, P);
    } else {
        GEN_KLAUNCH(GEN_KNAME(hc_down_kernel<false, kPrefillRows, kDownOuts>), gd, dim3(kDownThr),
                    st, P);
        if (narrow)
            GEN_KLAUNCH(GEN_KNAME(hc_mix_kernel<false, false, kPrefillRows, kMaxLowrank / 2>), gp,
                        dim3(kMixThr), st, P);
        else
            GEN_KLAUNCH(GEN_KNAME(hc_mix_kernel<false, false, kPrefillRows, kMaxLowrank>), gp,
                        dim3(kMixThr), st, P);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}

}  // namespace

extern "C" int gen_rad_hc_enter(const RadArgs* a, RadStream stream) {
    if (a->n_t < 2) return GEN_NO(RAD_E_INVAL);
    const RadTensor* x = &a->t[0];
    const RadTensor* h = &a->t[1];
    const long long n = gen_geti_or(a, "n", 0), hc = gen_geti_or(a, "hc", 0);
    if (n <= 0 || hc < 2 || hc > 8) return GEN_NO(RAD_E_SHAPE);
    if (!contig_rows(x) || !contig_rows(h) || x->dtype != RAD_BF16 || h->dtype != RAD_BF16)
        return GEN_NO(RAD_E_DTYPE);
    const long long M = rad_host::band_rows(gen_numel(x) / n, gen_geti_or(a, "M", 0));
    if (M <= 0 || gen_numel(h) < M * hc * n) return GEN_NO(RAD_E_SHAPE);
    const long total = (long)(M * n);
    GEN_KLAUNCH(GEN_KNAME(hc_enter_kernel), dim3((unsigned)((total + 255) / 256)), dim3(256),
                (hipStream_t)stream, (const uint16_t*)x->data, (uint16_t*)h->data, (long)n,
                (int)hc, total);
    return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}

extern "C" int gen_rad_hc_write(const RadArgs* a, RadStream stream) {
    if (a->n_t < 3) return GEN_NO(RAD_E_INVAL);
    const RadTensor* y = &a->t[0];
    const RadTensor* inj = &a->t[1];
    const RadTensor* h = &a->t[2];
    const long long n = gen_geti_or(a, "n", 0), hc = gen_geti_or(a, "hc", 0);
    if (n <= 0 || hc < 2 || hc > 8) return GEN_NO(RAD_E_SHAPE);
    if (!contig_rows(y) || !contig_rows(inj) || !contig_rows(h) || y->dtype != RAD_BF16 ||
        inj->dtype != RAD_BF16 || h->dtype != RAD_BF16)
        return GEN_NO(RAD_E_DTYPE);
    const long long M = rad_host::band_rows(gen_numel(y) / n, gen_geti_or(a, "M", 0));
    if (M <= 0 || gen_numel(h) < M * hc * n || gen_numel(inj) < M * hc)
        return GEN_NO(RAD_E_SHAPE);
    const long total = (long)(M * n);
    GEN_KLAUNCH(GEN_KNAME(hc_write_kernel), dim3((unsigned)((total + 255) / 256)), dim3(256),
                (hipStream_t)stream, (const uint16_t*)y->data, (const uint16_t*)inj->data,
                (uint16_t*)h->data, (long)n, (int)hc, total);
    return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}

extern "C" int gen_rad_hc_read(const RadArgs* a, RadStream stream) {
    return read_launch(a, stream, false);
}

extern "C" int gen_rad_hc_write_read(const RadArgs* a, RadStream stream) {
    return read_launch(a, stream, true);
}

extern "C" int64_t gen_rad_hc_read_scratch(const RadArgs* a) {
    const long long n = gen_geti_or(a, "n", 0), hc = gen_geti_or(a, "hc", 0);
    const long long lr = gen_geti_or(a, "lowrank", 0);
    long long M = gen_geti_or(a, "M", 0);
    if (M <= 0 && a->n_t > 0 && n > 0 && hc > 0) M = gen_numel(&a->t[0]) / (hc * n);
    if (n <= 0 || hc <= 0 || lr <= 0 || M <= 0) return 0;
    return read_scratch(M, hc * n, lr);
}
