// r4d_hc_bf16_tiled.hip -- tiled and prefill kernels for hyper-connections (hc_read and mtp_enter),
// split out of r4d_hc_bf16.hip for parallel HIP compilation.
#include "r4d_hc_bf16_common.h"

namespace {
using namespace r4d_hc;

/* ==================================================== hc_read, the tiled path
 *
 * The kernels above put rows on the grid, so each token reads its whole slice of the mixing
 * matrices. Right at decode; at a 2048-token prefill chunk it is 2.5 TB of weight traffic per step
 * (56% of a Flash-Next prefill step).
 *
 * Above a row threshold the two products run as tiled GEMMs: a workgroup owns 128 rows and 64
 * output columns and reuses each weight tile across its rows, so the weight is read
 * ceil(rows/128) times. Only the summation order changes (WMMA fragments instead of lane-strided
 * partials), the same kind of reordering the per-row form already has against the reference.
 *
 * The norm moves out: N for 128 rows is 2.5 MB, too big for LDS. The scales get their own kernel
 * (one pass over `h`) and the GEMM rebuilds N while staging each A tile, which it must stage
 * anyway.
 *
 * Two GEMMs, not one: a workgroup owning a whole 128-channel scale group of the mix would own
 * hc*128 = 512 rows of W_up but only 16 rows of accumulator, re-reading the weight rows/16 times.
 * Instead a workgroup owns sixteen channels of every sub-stream with an arrival counter for the
 * scale group (hc_up_mix_tiled_kernel at decode tiles, hc_up_mix_wide_kernel at prefill).
 */
/* kTNT is fitted to decode shapes. The tiled down product's grid is (ncol/kTNT, rows/rt, HN/kc), so
 * `h` is re-read per column tile and the weight per row tile; at decode h is small, but at a
 * 2048-row chunk six reads of `h` (251 MB) outweigh the weight (105 MB). So the prefill tile uses
 * hc_down_wide_kernel with kWideNT columns per workgroup, keeping hc_down_kchunk's split counted at
 * kTNT columns (at 2048 rows, splits of 1, 3, 4, 5 and 8 are all slower than its 2; no split
 * leaves 48 workgroups on 64 CUs). */
                                    // fragment's 16 lanes hit 16 distinct bank pairs (as in the
                                    // kkt solve).
                                    // no K-split: the prefill form.
                                    // per-row kernels win or are level at eight rows, matching
                                    // kFusedMaxRows + 1 so depth-7 verify (M = 8) stays on the
                                    // same fmaf path as no-spec (M = 1) and depth-3 (M = 4); the
                                    // tiled form gains ~25% of the step by eight concurrent
                                    // sequences (#816).
/* The fused kernel (hc_read_fused_kernel, the E4M3 form at hc 4 and n 2560) takes eight rows too.
 * Alone the two forms are level there, but the tiled pair is two launches and in a step the fused
 * grid is ahead: two sequences at depth 3 (eight verify rows) 17.77 -> 17.02 ms a step. Past eight
 * rows the per-row dots lose (ten rows level, twelve +0.3 ms, sixteen +1.6 ms a step). The two
 * forms round differently (fmaf dots against WMMA tiles), each within the reference's tolerance. */

/* ==================================================== the norm scales, alone
 *
 * The inject gains ride along as extra columns of the down product (hc_down_tiled_kernel), so
 * streams are independent and the grid is (hc, rows): one rsqrt per (row, stream), no LDS copy of
 * N. Bit-identical to the fused form: same thread stride, wave_sum and ascending sum over the wave
 * partials. Removing the launch itself would need `h`'s producer (hc_write, another op with its
 * own arena) to compute the scales. */
__device__ __forceinline__ void hc_norm_scale_body(const unsigned short* __restrict__ h,
                                                   float* scaleout, long rows, long n, long hrow,
                                                   float eps, long r, long c) {
    __shared__ float s_part[kWaves];
    if (r >= rows) return;
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const unsigned short* hp = h + r * hrow + c * n;
    /* kNormPre of a thread's elements are loaded before the first is used: the loop is otherwise
     * n / kThreads dependent round trips with nothing else resident (hc_read_a_body's prologue has
     * the same note). A load past the stream's end repeats the batch's first and is not added, so
     * the sum takes the same values in the same order. */
    constexpr int kNormPre = 16;
    float acc = 0.0f;
    for (long i = tid; i < n; i += (long)kNormPre * kThreads) {
        unsigned short hv[kNormPre];
#pragma unroll
        for (int p = 0; p < kNormPre; ++p) {
            const long j = i + (long)p * kThreads;
            hv[p] = hp[j < n ? j : i];
        }
#pragma unroll
        for (int p = 0; p < kNormPre; ++p) {
            if (i + (long)p * kThreads >= n) continue;
            const float v = bf2f(hv[p]);
            acc += v * v;
        }
    }
    acc = wave_sum(acc);
    if (lane == 0) s_part[wave] = acc;
    __syncthreads();
    if (tid == 0) {
        float ss = 0.0f;
        for (int k = 0; k < kWaves; ++k) ss += s_part[k];
        scaleout[r * kHcMax + c] = __frsqrt_rn(ss / (float)n + eps);
    }
}
__global__ __launch_bounds__(kThreads)
void hc_norm_scale_kernel(const unsigned short* __restrict__ h, float* __restrict__ scaleout,
                          long rows, long n, long hrow, float eps) {
    hc_norm_scale_body(h, scaleout, rows, n, hrow, eps, (long)blockIdx.x, (long)blockIdx.y);
}

/* ==================================================== tile shape follows the row count
 *
 * RT varies with rows: 128 suits thousands of rows, but at 32 it would stage 128 rows to use 32
 * and leave the down product five workgroups on 64 CUs (the 128-row tile at decode roughly doubles
 * the step at one sequence; kTileMinRows guards it).
 *
 * Wave mapping follows RT: WM = min(MT, waves) waves across the m-tiles and WN = waves/WM across
 * the n-tiles. RT 128 gives one m-tile per wave (WM 8, WN 1).
 *
 * Only the down product splits K: its output is [rows, 320], five 64-column tiles, while the up
 * product's [rows, 10240] already fills the part. Split blocks write f32 partials over blockIdx.z
 * (ksplit * rows * lr floats, 655 KB at the decode band) and a reduce pass sums them in ascending z
 * and applies the silu.
 */
constexpr int kTKSPLIT_WANT = 128;   // workgroups the down product aims to cover the part with

/* ==================================================== d = silu(W_down @ N / hc), tiled
 *
 * C[RT rows, NT cols] over K = hc*n. The A tile is N, rebuilt from `h` while staged; the launch
 * requires n % kTKT == 0, so a K slice never straddles a stream and the scale index is one divide
 * per tile.
 *
 * `part` non-null is the split-K form: the block owns K in [z*kc, min(HN, (z+1)*kc)) and writes its
 * raw f32 accumulator; silu and /hc move to the reduce. With `part` null, z is 0 and the epilogue
 * applies them.
 *
 * The inject gains ride along as hc more columns: `inj[c] = 2 sigmoid(W_inj[c] . N / hc)` uses the
 * same staged A, and W_inj [hc, HN] is just more weight rows (a separate kernel would cost ~18 us
 * at eight sequences). `ncol` is lr + hc with gains, lr without; columns at or past lr read injw
 * and take the sigmoid epilogue. */
__device__ __forceinline__ uint4 e4m3x8_bf16v(uint2 c, float sc);
template <int RT, int NT, bool F8>
__device__ __forceinline__ void hc_down_tiled_body(
    const unsigned short* __restrict__ h, const float* __restrict__ w,
    const void* __restrict__ downv, long dld, const float* scalein,
    const unsigned short* __restrict__ injw, unsigned short* __restrict__ dout,
    unsigned short* __restrict__ inj, float* __restrict__ part,
    long rows, long n, int hc, long lr, long ncol, long hrow, long irow, long kc, float wadd,
    unsigned int* __restrict__ ctr, unsigned bx, unsigned by, unsigned bz, unsigned gdx,
    unsigned gdz) {
    __shared__ unsigned short sA[RT * kTAP];
    __shared__ unsigned short sB[NT * kTAP];

    constexpr int MT = RT / 16, NT16 = NT / 16;
    constexpr int WM = (MT < kWaves) ? MT : kWaves, WN = kWaves / WM;
    constexpr int AM = (MT + WM - 1) / WM, AN = (NT16 + WN - 1) / WN;

    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long HN = (long)hc * n;
    const long r0 = (long)by * RT;
    const long c0 = (long)bx * NT;
    const long ka = (long)bz * kc;
    const long kb = (ka + kc < HN) ? ka + kc : HN;
    if (r0 >= rows || c0 >= ncol || ka >= HN) return;

    v8f acc[AM][AN];
#pragma unroll
    for (int im = 0; im < AM; ++im)
#pragma unroll
        for (int in = 0; in < AN; ++in) acc[im][in] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    /* The WMMA of one staged pass. */
    auto mma = [&]() {
#pragma unroll
        for (int im = 0; im < AM; ++im) {
            const int mt = wave / WN + im * WM;
            if (mt >= MT) continue;
#pragma unroll
            for (int in = 0; in < AN; ++in) {
                const int nt = wave % WN + in * WN;
                if (nt >= NT16) continue;
                acc[im][in] = gemm<kTKT / 16>(sA, kTAP, mt, sB, kTAP, nt, lane, acc[im][in]);
            }
        }
    };

    /* On the decode tiles the K loop is software-pipelined, as hc_up_mix_tiled_body's is: a pass
     * issues the next pass's loads before it stages its own from registers, and the barriers order
     * LDS only (hc_lds_barrier), so those loads stay in flight across the staging and the WMMA.
     * A split block's seven passes are otherwise seven round trips to the weight with nothing else
     * resident. The staged values are the plain loop's, in its order: bit-identical. With the
     * norm's preload (hc_norm_scale_body), a cold read alone at 12 / 16 / 32 / 64 rows takes
     * 42.0 / 42.6 / 46.4 / 74.9 us against 43.8 / 44.2 / 47.9 / 77.9. */
    constexpr int  kAPer = RT * (kTKT / 8) / kThreads, kBPer = NT * (kTKT / 8) / kThreads;
    constexpr bool kPipe = RT <= 64 && kAPer >= 1 && kBPer >= 1
                           && kAPer * kThreads == RT * (kTKT / 8)
                           && kBPer * kThreads == NT * (kTKT / 8);
    if constexpr (kPipe) {
        int  rrA[kAPer], k8A[kAPer], ttB[kBPer], k8B[kBPer];
        long rA[kAPer];
        bool f8B[kBPer];
        const unsigned char* bp[kBPer];
#pragma unroll
        for (int a = 0; a < kAPer; ++a) {
            const int idx = tid + a * kThreads;
            rrA[a] = idx / (kTKT / 8);
            k8A[a] = (idx % (kTKT / 8)) * 8;
            long r = r0 + rrA[a]; if (r >= rows) r = rows - 1;
            rA[a] = r;
        }
#pragma unroll
        for (int b = 0; b < kBPer; ++b) {
            const int idx = tid + b * kThreads;
            ttB[b] = idx / (kTKT / 8);
            k8B[b] = (idx % (kTKT / 8)) * 8;
            long col = c0 + ttB[b]; if (col >= ncol) col = ncol - 1;
            f8B[b] = F8 && col < lr;
            bp[b]  = f8B[b] ? (const unsigned char*)downv + col * dld
                            : (const unsigned char*)((col < lr) ? (const unsigned short*)downv + col * HN
                                                                : injw + (col - lr) * HN);
        }
        struct Pass {
            uint4 ah[kAPer];
            float aw[kAPer][8];
            float as[kAPer];
            uint4 bv[kBPer];
            float bs[kBPer];
        };
        auto load = [&](long k0, Pass& P) {
            const int c = (int)(k0 / n);
#pragma unroll
            for (int a = 0; a < kAPer; ++a) {
                P.ah[a] = *(const uint4*)(h + rA[a] * hrow + k0 + k8A[a]);
                const float* wp = w + k0 + k8A[a];
#pragma unroll
                for (int e = 0; e < 8; ++e) P.aw[a][e] = wp[e];
                P.as[a] = scalein[rA[a] * kHcMax + c];
            }
#pragma unroll
            for (int b = 0; b < kBPer; ++b) {
                const long k = k0 + k8B[b];
                if (f8B[b]) {
                    const uint2 cc = *(const uint2*)(bp[b] + k);
                    P.bv[b] = make_uint4(cc.x, cc.y, 0u, 0u);
                    P.bs[b] = ((const float*)(bp[b] + HN))[k / r4d_hc8::kDownGroup];
                } else {
                    P.bv[b] = *(const uint4*)((const unsigned short*)bp[b] + k);
                    P.bs[b] = 0.0f;
                }
            }
        };
        Pass cur, nxt;
        load(ka, cur);
        for (long k0 = ka; k0 < kb; k0 += kTKT) {
            /* The next pass's operands; after the last pass the first's again, in bounds. */
            load(k0 + kTKT < kb ? k0 + kTKT : ka, nxt);
            hc_lds_barrier();
#pragma unroll
            for (int a = 0; a < kAPer; ++a) {
                float f8v[8];
                bf8_f(cur.ah[a], f8v);
#pragma unroll
                for (int e = 0; e < 8; ++e) f8v[e] = f8v[e] * cur.as[a] * (cur.aw[a][e] + wadd);
                *(uint4*)(sA + rrA[a] * kTAP + k8A[a]) = f2bf8(f8v);
            }
#pragma unroll
            for (int b = 0; b < kBPer; ++b)
                *(uint4*)(sB + ttB[b] * kTAP + k8B[b]) =
                    f8B[b] ? e4m3x8_bf16v(make_uint2(cur.bv[b].x, cur.bv[b].y), cur.bs[b]) : cur.bv[b];
            hc_lds_barrier();
            mma();
            cur = nxt;
        }
    } else
    for (long k0 = ka; k0 < kb; k0 += kTKT) {
        const int c = (int)(k0 / n);
        __syncthreads();
        for (int idx = tid; idx < RT * (kTKT / 8); idx += kThreads) {
            const int rr = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            long r = r0 + rr; if (r >= rows) r = rows - 1;
            const float sc = scalein[r * kHcMax + c];
            const float* wp = w + k0 + k8;
            float f8v[8];
            bf8_f(*(const uint4*)(h + r * hrow + k0 + k8), f8v);
#pragma unroll
            for (int e = 0; e < 8; ++e) f8v[e] = f8v[e] * sc * (wp[e] + wadd);
            *(uint4*)(sA + rr * kTAP + k8) = f2bf8(f8v);
        }
        for (int idx = tid; idx < NT * (kTKT / 8); idx += kThreads) {
            const int tt = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            long col = c0 + tt; if (col >= ncol) col = ncol - 1;
            if (F8 && col < lr) {
                const unsigned char* row = (const unsigned char*)downv + col * dld;
                const long k = k0 + k8;
                *(uint4*)(sB + tt * kTAP + k8) =
                    e4m3x8_bf16(row + k, ((const float*)(row + HN))[k / r4d_hc8::kDownGroup]);
            } else {
                const unsigned short* src = (col < lr) ? (const unsigned short*)downv + col * HN
                                                       : injw + (col - lr) * HN;
                *(uint4*)(sB + tt * kTAP + k8) = *(const uint4*)(src + k0 + k8);
            }
        }
        __syncthreads();
        mma();
    }

    const float inv_hc = 1.0f / (float)hc;
    const int   e0 = 8 * (lane >> 4), nn = lane & 15;
#pragma unroll
    for (int im = 0; im < AM; ++im) {
        const int mt = wave / WN + im * WM;
        if (mt >= MT) continue;
#pragma unroll
        for (int in = 0; in < AN; ++in) {
            const int nt = wave % WN + in * WN;
            if (nt >= NT16) continue;
            const long col = c0 + nt * 16 + nn;
            if (col >= ncol) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const long r = r0 + mt * 16 + e0 + e;
                if (r >= rows) continue;
                const float v = acc[im][in][e];
                if (part)          part[((long)bz * rows + r) * ncol + col] = v;
                else if (col < lr) dout[r * lr + col] = f2bf(siluf_(v * inv_hc));
                else               inj[r * irow + (col - lr)] = f2bf(2.0f * sigmoidf_(v * inv_hc));
            }
        }
    }

    /* ---- the split's finisher. With `ctr` the last K slice of a (row tile, column tile) to arrive
     * reduces it, as gemm_i8a8's split finisher does, instead of a separate hc_down_reduce launch
     * (a dependent dispatch and its ~3 us of ordering a connection). The counter resets itself,
     * sound while two launches on its block never overlap (hc_mix_ctr). Each element is summed
     * from zero in ascending z with hc_down_reduce_kernel's loads and adds, so the bytes are that
     * kernel's. */
    if (part && ctr) {
        /* every thread's partials visible device-wide before the arrival is published */
        __threadfence();
        __syncthreads();
        __shared__ unsigned int s_arrived;
        const unsigned ci = by * gdx + bx;
        if (tid == 0)
            s_arrived = __hip_atomic_fetch_add(&ctr[ci], 1u, __ATOMIC_ACQ_REL,
                                               __HIP_MEMORY_SCOPE_AGENT);
        __syncthreads();
        if (s_arrived + 1u == gdz) {
            if (tid == 0)
                __hip_atomic_store(&ctr[ci], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __threadfence();                       /* acquire the other slices' partials */
            const long nr  = (r0 + RT < rows) ? RT : rows - r0;
            const long nc  = (c0 + NT < ncol) ? NT : ncol - c0;
            const long tot = rows * ncol;
            const int  ksplit = (int)gdz;
            /* kFinE elements a thread at a time, four slices of each in flight: one block reduces
             * the whole tile, so a load a round (hc_down_reduce_kernel's pace, which a grid of
             * blocks shares) would hold the launch for a slice count of DRAM round trips. Each
             * element is still summed from zero in ascending z. */
            constexpr int kFinE = 8;
            for (long base = tid; base < nr * nc; base += (long)kThreads * kFinE) {
                long  i[kFinE];
                float sum[kFinE];
#pragma unroll
                for (int e = 0; e < kFinE; ++e) {
                    const long idx = base + (long)e * kThreads;
                    const long ix = idx < nr * nc ? idx : base;
                    i[e] = (r0 + ix / nc) * ncol + c0 + ix % nc;
                    sum[e] = 0.0f;
                }
                int z = 0;
                for (; z + 4 <= ksplit; z += 4) {
                    float v[kFinE][4];
#pragma unroll
                    for (int e = 0; e < kFinE; ++e)
#pragma unroll
                        for (int t = 0; t < 4; ++t) v[e][t] = part[(long)(z + t) * tot + i[e]];
#pragma unroll
                    for (int e = 0; e < kFinE; ++e)
#pragma unroll
                        for (int t = 0; t < 4; ++t) sum[e] += v[e][t];
                }
                for (; z < ksplit; ++z) {
#pragma unroll
                    for (int e = 0; e < kFinE; ++e) sum[e] += part[(long)z * tot + i[e]];
                }
#pragma unroll
                for (int e = 0; e < kFinE; ++e) {
                    if (base + (long)e * kThreads >= nr * nc) continue;
                    const long r = i[e] / ncol, col = i[e] - r * ncol;
                    if (col < lr) dout[r * lr + col] = f2bf(siluf_(sum[e] * inv_hc));
                    else          inj[r * irow + (col - lr)] = f2bf(2.0f * sigmoidf_(sum[e] * inv_hc));
                }
            }
        }
    }
}
template <int RT, int NT, bool F8>
__global__ __launch_bounds__(kThreads)
void hc_down_tiled_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                          const void* __restrict__ downv, long dld,
                          const float* __restrict__ scalein,
                          const unsigned short* __restrict__ injw,
                          unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                          float* __restrict__ part,
                          long rows, long n, int hc, long lr, long ncol, long hrow, long irow,
                          long kc, float wadd, unsigned int* __restrict__ ctr) {
    hc_down_tiled_body<RT, NT, F8>(h, w, downv, dld, scalein, injw, dout, inj, part, rows, n, hc,
                                   lr, ncol, hrow, irow, kc, wadd, ctr, blockIdx.x, blockIdx.y,
                                   blockIdx.z, gridDim.x, gridDim.z);
}

/* The norm scales and the tiled down product as one grid: the down blocks need every (row, stream)
 * scale, so the two were two launches, the second a dependent dispatch. Roles go by ticket as in
 * hc_read_fused_kernel: tickets below `nn` take one (row, stream) scale each and count themselves
 * done in sync[1]; the rest are the down product's blocks (x fastest, then y, then z) and hold in
 * hc_role_wait until sync[1] reaches `nn`. Every block with a smaller ticket has started, so the
 * waiters never wait on a block that is not resident. Same bodies, same bytes. */
template <int RT, int NT, bool F8, class CH>
__global__ __launch_bounds__(kThreads)
void hc_norm_down_tiled_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                               const void* __restrict__ downv, long dld, float* scale,
                               const unsigned short* __restrict__ injw,
                               unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                               float* __restrict__ part,
                               long rows, long n, int hc, long lr, long ncol, long hrow, long irow,
                               long kc, float wadd, unsigned int* __restrict__ ctr,
                               unsigned int* __restrict__ sync, float eps,
                               unsigned nn, unsigned gdx, unsigned gdy, unsigned gdz) {
    if (CH::on) r4d_chain_wait_vec();
    __shared__ unsigned s_ticket;
    if (threadIdx.x == 0)
        s_ticket = __hip_atomic_fetch_add(&sync[0], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    const unsigned tk = s_ticket;
    if (tk < nn) {
        hc_norm_scale_body(h, scale, rows, n, hrow, eps, (long)(tk / (unsigned)hc),
                           (long)(tk % (unsigned)hc));
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0)
            __hip_atomic_fetch_add(&sync[1], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
        const unsigned b = tk - nn;
        hc_role_wait(sync, nn, gdx * gdy * gdz);
        hc_down_tiled_body<RT, NT, F8>(h, w, downv, dld, scale, injw, dout, inj, part, rows, n, hc,
                                       lr, ncol, hrow, irow, kc, wadd, ctr, b % gdx,
                                       (b / gdx) % gdy, b / (gdx * gdy), gdx, gdz);
    }
    if (CH::on) r4d_chain_done();
}

/* The split-K reduce: partials summed in ascending z (reproducible), then the epilogue: silu for a
 * W_down column, doubled sigmoid for an inject column. */
__global__ __launch_bounds__(kThreads)
void hc_down_reduce_kernel(const float* __restrict__ part, unsigned short* __restrict__ dout,
                           unsigned short* __restrict__ inj, long rows, long lr, long ncol,
                           long irow, int ksplit, float inv_hc) {
    const long i   = (long)blockIdx.x * kThreads + threadIdx.x;
    const long tot = rows * ncol;
    if (i >= tot) return;
    /* Eight loads before the adds: with one `s +=` per iteration a deep split becomes a dependent
     * chain of DRAM latency. The add order is unchanged (as in gemm_i8a8's
     * splitk_reduce_kernel). */
    float s = 0.0f;
    if (ksplit == 2) {
        const float v0 = part[i];
        const float v1 = part[tot + i];
        s = v0 + v1;
    } else {
        int z = 0;
        for (; z + 8 <= ksplit; z += 8) {
            float v[8];
#pragma unroll
            for (int t = 0; t < 8; ++t) v[t] = part[(long)(z + t) * tot + i];
#pragma unroll
            for (int t = 0; t < 8; ++t) s += v[t];
        }
        for (; z < ksplit; ++z) s += part[(long)z * tot + i];
    }
    const long r = i / ncol, col = i - r * ncol;
    if (col < lr) dout[r * lr + col] = f2bf(siluf_(s * inv_hc));
    else          inj[r * irow + (col - lr)] = f2bf(2.0f * sigmoidf_(s * inv_hc));
}

/* The prefill tile: rows, down-product columns per workgroup and up-product channels per
 * workgroup. 112 columns is three tiles over 320 + 4, the fewest that fit the 128-row A tile and
 * the B tile in LDS twice per CU; faster than 64 and 128 at 129 to 4096 rows. */

/* The prefill form, pinnable for tests: 0 the launcher's rule, 1 the decode tiles' kernels at
 * RT 128 (hc_down_tiled, then hc_up_tiled into `ubuf` and hc_mix), 2 the wide kernels (refusing
 * shapes they are not built for), 3 the PF2 form with the wide kernel as its up product
 * (hc_pf2_launch; refused likewise, and below kPf2MinRows, where `u` is not sized for its weight
 * planes), 4 the PF2 form as the rule runs it, its up product hc_up_mix_pf3_kernel. */

/* ==================================================== d = silu(W_down @ N / hc) at the PREFILL tile
 *
 * hc_down_tiled_kernel at RT 128 has three costs at a 2048-row chunk: a sixth 64-column tile
 * rebuilds the whole A tile and runs every WMMA for four inject columns; every column tile rebuilds
 * the same N; and slice loads never overlap the WMMAs.
 *
 * This kernel takes NT columns per workgroup, skips n-tiles past the last real column, and issues
 * the next slice's global loads into registers before this slice's WMMAs. A thread stages one
 * fixed 8-wide column of four A rows, so the norm weight is loaded once per slice.
 *
 * Arithmetic and bytes match hc_down_tiled_kernel (same N, W_down decode, 16x16 tiles, K order and
 * hc_down_kchunk split; r4d_selftest checks). With hc_up_mix_wide_kernel, hc_read at
 * Qwen3.8-Flash-Next's shape takes 767 us against 1134 at 2048 rows. */
template <int NT, bool F8>
__global__ __launch_bounds__(kThreads)
void hc_down_wide_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                         const void* __restrict__ downv, long dld,
                         const float* __restrict__ scalein,
                         const unsigned short* __restrict__ injw,
                         unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                         float* __restrict__ part,
                         long rows, long n, int hc, long lr, long ncol, long hrow, long irow,
                         long kc, float wadd) {
    constexpr int RT = kWideRT, NT16 = NT / 16;
    constexpr int kKV = kTKT / 8;                              /* 16-byte vectors a staged row */
    constexpr int kRS = kThreads / kKV;                        /* rows between a thread's A rows */
    constexpr int kAV = RT / kRS;
    constexpr int kBV = (NT * kKV + kThreads - 1) / kThreads;
    /* Waves tile the block 4 (rows) x 2 (columns), each holding two m-tiles and up to four
     * n-tiles: six LDS fragment reads per eight WMMA instead of eight per seven, so the block's
     * reads per k step fall from 64 fragments to 44. A wave's column half is `wave / kDWM`, so
     * waves w and w + 4 (one of each half) share a SIMD. */
    constexpr int kDWM = 4, kDTM = RT / 16 / kDWM, kDTN = (NT16 + 1) / 2;
    static_assert(kDWM * 2 == kWaves && kDTM * 16 * kDWM == RT && RT % kRS == 0,
                  "the waves cover the tile, whole A rows a pass");
    __shared__ unsigned short sA[RT * kTAP];
    __shared__ unsigned short sB[NT * kTAP];

    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long HN = (long)hc * n;
    const long r0 = (long)blockIdx.y * RT;
    const long c0 = (long)blockIdx.x * NT;
    const long ka = (long)blockIdx.z * kc;
    const long kb = (ka + kc < HN) ? ka + kc : HN;
    if (r0 >= rows || c0 >= ncol || ka >= HN) return;
    const int nlive = (ncol - c0 >= NT) ? NT16 : (int)((ncol - c0 + 15) / 16);

    const int k8a = (tid % kKV) * 8, ar = tid / kKV;
    long arow[kAV];
#pragma unroll
    for (int i = 0; i < kAV; ++i) {
        const long r = r0 + ar + i * kRS;
        arow[i] = r < rows ? r : rows - 1;
    }

    /* The bf16-weight form stages through a native vector: in uint4 LLVM 24 keeps these arrays in
     * scratch. The fp8 form is promoted either way and keeps uint4, at its tuned register count. */
    using Stg = std::conditional_t<F8, uint4, r4d_u32x4>;
    Stg pa[kAV];
    float psc[kAV], pw[8];
    Stg pb[kBV];
    float pbs[kBV];
    auto fetch = [&](long k0) {
        const int c = (int)(k0 / n);
#pragma unroll
        for (int i = 0; i < kAV; ++i) {
            pa[i]  = *(const Stg*)(h + arow[i] * hrow + k0 + k8a);
            psc[i] = scalein[arow[i] * kHcMax + c];
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) pw[e] = w[k0 + k8a + e];
#pragma unroll
        for (int b = 0; b < kBV; ++b) {
            const int idx = tid + b * kThreads, tt = idx / kKV, k8 = (idx % kKV) * 8;
            if (idx >= NT * kKV || tt >= nlive * 16) continue;
            long col = c0 + tt; if (col >= ncol) col = ncol - 1;
            const long k = k0 + k8;
            if (F8 && col < lr) {
                const unsigned char* row = (const unsigned char*)downv + col * dld;
                const uint2 cc = *(const uint2*)(row + k);
                pb[b]  = Stg{cc.x, cc.y, 0u, 0u};
                pbs[b] = ((const float*)(row + HN))[k / r4d_hc8::kDownGroup];
            } else {
                const unsigned short* src = (col < lr) ? (const unsigned short*)downv + col * HN
                                                       : injw + (col - lr) * HN;
                pb[b] = *(const Stg*)(src + k);
            }
        }
    };
    auto stage = [&]() {
#pragma unroll
        for (int i = 0; i < kAV; ++i) {
            float f8v[8];
            bf8_f(pa[i], f8v);
#pragma unroll
            for (int e = 0; e < 8; ++e) f8v[e] = f8v[e] * psc[i] * (pw[e] + wadd);
            *(uint4*)(sA + (ar + i * kRS) * kTAP + k8a) = f2bf8(f8v);
        }
#pragma unroll
        for (int b = 0; b < kBV; ++b) {
            const int idx = tid + b * kThreads, tt = idx / kKV, k8 = (idx % kKV) * 8;
            if (idx >= NT * kKV || tt >= nlive * 16) continue;
            long col = c0 + tt; if (col >= ncol) col = ncol - 1;
            Stg v = pb[b];
            if constexpr (F8) {
                if (col < lr) {
                    float f[8];
                    e4m3x8(v.x, v.y, f);
#pragma unroll
                    for (int e = 0; e < 8; ++e) f[e] = f[e] * pbs[b];
                    v = f2bf8(f);
                }
            }
            *(Stg*)(sB + tt * kTAP + k8) = v;
        }
    };

    const int wm = wave % kDWM, nb = (wave / kDWM) * kDTN;     /* first m-tile / n-tile */
    v8f acc[kDTM][kDTN];
#pragma unroll
    for (int i = 0; i < kDTM; ++i)
#pragma unroll
        for (int j = 0; j < kDTN; ++j) acc[i][j] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    fetch(ka);
    for (long k0 = ka; k0 < kb; k0 += kTKT) {
        __syncthreads();
        stage();
        __syncthreads();
        if (k0 + kTKT < kb) fetch(k0 + kTKT);
        /* Each fragment is read once a k step and taken to every tile of the wave that uses it;
         * each accumulator still sees its k steps in ascending order. */
#pragma unroll
        for (int ks = 0; ks < kTKT / 16; ++ks) {
            v8bf af[kDTM];
#pragma unroll
            for (int i = 0; i < kDTM; ++i)
                af[i] = frag(sA, kTAP, (wm * kDTM + i) * 16, ks * 16, lane);
#pragma unroll
            for (int j = 0; j < kDTN; ++j) {
                if (nb + j >= nlive) continue;
                const v8bf bf = frag(sB, kTAP, (nb + j) * 16, ks * 16, lane);
#pragma unroll
                for (int i = 0; i < kDTM; ++i) acc[i][j] = mma(af[i], bf, acc[i][j]);
            }
        }
    }

    const float inv_hc = 1.0f / (float)hc;
    const int   e0 = 8 * (lane >> 4), nn = lane & 15;
#pragma unroll
    for (int j = 0; j < kDTN; ++j) {
        if (nb + j >= nlive) continue;
        const long col = c0 + (nb + j) * 16 + nn;
        if (col >= ncol) continue;
#pragma unroll
        for (int i = 0; i < kDTM; ++i)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const long r = r0 + (wm * kDTM + i) * 16 + e0 + e;
                if (r >= rows) continue;
                const float v = acc[i][j][e];
                if (part)          part[((long)blockIdx.z * rows + r) * ncol + col] = v;
                else if (col < lr) dout[r * lr + col] = f2bf(siluf_(v * inv_hc));
                else               inj[r * irow + (col - lr)] = f2bf(2.0f * sigmoidf_(v * inv_hc));
            }
    }
}

/* Eight elements of row j of W_up at k as staged bf16: the stored bf16, or eight E4M3 codes decoded
 * with their group's scale. A group is a multiple of sixteen codes, so eight aligned codes never
 * straddle two groups. */
/* e4m3x8_bf16 on codes already in registers. */
__device__ __forceinline__ uint4 e4m3x8_bf16v(uint2 c, float sc) {
    float f[8];
    e4m3x8(c.x, c.y, f);
#pragma unroll
    for (int e = 0; e < 8; ++e) f[e] *= sc;
    return f2bf8(f);
}

template <bool F8>
__device__ __forceinline__ uint4 hc_up_stage(const void* __restrict__ upv, long uld, long j, long k,
                                            long lr) {
    if constexpr (F8) {
        const unsigned char* row = (const unsigned char*)upv + j * uld;
        return e4m3x8_bf16(row + k, ((const float*)(row + lr))[k / r4d_hc8::up_group(lr)]);
    } else {
        return *(const uint4*)((const unsigned short*)upv + j * lr + k);
    }
}

/* ==================================================== u = sigmoid(W_up @ d), tiled
 *
 * C[RT rows, NT channels] over K = lowrank. Same tiling; the A tile is `d` straight from scratch
 * and the K loop is five passes. No K-split: hn/NT is already 160 workgroups. */
template <int RT, int NT, bool F8>
__global__ __launch_bounds__(kThreads)
void hc_up_tiled_kernel(const void* __restrict__ upv, long uld,
                        const unsigned short* __restrict__ dbuf,
                        unsigned short* __restrict__ ubuf, long rows, long hn, long lr) {
    __shared__ unsigned short sA[RT * kTAP];
    __shared__ unsigned short sB[NT * kTAP];

    constexpr int MT = RT / 16, NT16 = NT / 16;
    constexpr int WM = (MT < kWaves) ? MT : kWaves, WN = kWaves / WM;
    constexpr int AM = (MT + WM - 1) / WM, AN = (NT16 + WN - 1) / WN;

    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long r0 = (long)blockIdx.y * RT;
    const long j0 = (long)blockIdx.x * NT;
    if (r0 >= rows || j0 >= hn) return;

    v8f acc[AM][AN];
#pragma unroll
    for (int im = 0; im < AM; ++im)
#pragma unroll
        for (int in = 0; in < AN; ++in) acc[im][in] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (long k0 = 0; k0 < lr; k0 += kTKT) {
        __syncthreads();
        for (int idx = tid; idx < RT * (kTKT / 8); idx += kThreads) {
            const int rr = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            long r = r0 + rr; if (r >= rows) r = rows - 1;
            const long k = k0 + k8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (k + 8 <= lr) v = *(const uint4*)(dbuf + r * lr + k);
            *(uint4*)(sA + rr * kTAP + k8) = v;
        }
        for (int idx = tid; idx < NT * (kTKT / 8); idx += kThreads) {
            const int tt = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            long j = j0 + tt; if (j >= hn) j = hn - 1;
            const long k = k0 + k8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (k + 8 <= lr) v = hc_up_stage<F8>(upv, uld, j, k, lr);
            *(uint4*)(sB + tt * kTAP + k8) = v;
        }
        __syncthreads();
#pragma unroll
        for (int im = 0; im < AM; ++im) {
            const int mt = wave / WN + im * WM;
            if (mt >= MT) continue;
#pragma unroll
            for (int in = 0; in < AN; ++in) {
                const int nt = wave % WN + in * WN;
                if (nt >= NT16) continue;
                acc[im][in] = gemm<kTKT / 16>(sA, kTAP, mt, sB, kTAP, nt, lane, acc[im][in]);
            }
        }
    }

    const int e0 = 8 * (lane >> 4), nn = lane & 15;
#pragma unroll
    for (int im = 0; im < AM; ++im) {
        const int mt = wave / WN + im * WM;
        if (mt >= MT) continue;
#pragma unroll
        for (int in = 0; in < AN; ++in) {
            const int nt = wave % WN + in * WN;
            if (nt >= NT16) continue;
            const long j = j0 + nt * 16 + nn;
            if (j >= hn) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const long r = r0 + mt * 16 + e0 + e;
                if (r < rows) ubuf[r * hn + j] = f2bf(sigmoidf_(acc[im][in][e]));
            }
        }
    }
}

/* ==================================== hc_read, kernels B and B2 in one launch, tiled
 *
 * `x = mean_c( u[c] * N[c] )` without materialising `u`. The tile is over (stream, channel) pairs,
 * so all hc terms of a channel's mean are in one workgroup (see the file header).
 *
 * The B tile becomes hc runs of NT/hc rows of W_up (same bytes), and a workgroup owns only
 * NT/hc = 16 channels of a 128-wide scale group, so an arrival counter lets the last of the eight
 * covering workgroups quantise the group from the bf16 the others wrote. That tail runs on the
 * same 20 workgroups hc_mix would use, so it costs less than the launch it saves.
 *
 * Bit-identical to the unfused pair: `u` and `N` are narrowed to bf16 where hc_mix would read them
 * back, both pass through LDS as bf16, and the sum over c ascends. */
#define HC_UMT_PARAMS                                                                            \
    const void* __restrict__ upv, long uld, const unsigned short* __restrict__ dbuf,             \
    const unsigned short* __restrict__ h, const float* __restrict__ w,                           \
    const float* __restrict__ scalein, unsigned short* __restrict__ x,                           \
    unsigned char* __restrict__ q, float* __restrict__ qs, unsigned char* __restrict__ rq,       \
    float* __restrict__ rqs, unsigned int* __restrict__ ctr, long rows, long n, int hc, long lr, \
    long hrow, long xrow, long qrow, long srow, long rqrow, long rsrow, float wadd
template <int RT, int NT, bool F8, bool I8 = false>
__device__ __forceinline__ void hc_up_mix_tiled_body(HC_UMT_PARAMS) {
    __shared__ unsigned short sA[RT * kTAP];
    __shared__ unsigned short sB[NT * kTAP];
    __shared__ unsigned short s_u[RT * NT];
    __shared__ unsigned short s_N[RT * NT];
    __shared__ long           s_j[NT];

    constexpr int MT = RT / 16, NT16 = NT / 16;
    constexpr int WM = (MT < kWaves) ? MT : kWaves, WN = kWaves / WM;
    constexpr int AM = (MT + WM - 1) / WM, AN = (NT16 + WN - 1) / WN;

    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int  ipb = NT / hc;                       /* channels this workgroup owns */
    const long r0  = (long)blockIdx.y * RT;
    const long i0  = (long)blockIdx.x * ipb;
    if (r0 >= rows) return;

    /* The column map, once: tile column t is sub-stream t % hc of channel i0 + t / hc. */
    if (tid < NT) s_j[tid] = (long)(tid % hc) * n + i0 + tid / hc;
    __syncthreads();

    v8f acc[AM][AN];
#pragma unroll
    for (int im = 0; im < AM; ++im)
#pragma unroll
        for (int in = 0; in < AN; ++in) acc[im][in] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    /* The WMMA of one staged pass. */
    auto mma = [&]() {
#pragma unroll
        for (int im = 0; im < AM; ++im) {
            const int mt = wave / WN + im * WM;
            if (mt >= MT) continue;
#pragma unroll
            for (int in = 0; in < AN; ++in) {
                const int nt = wave % WN + in * WN;
                if (nt >= NT16) continue;
                acc[im][in] = gemm<kTKT / 16>(sA, kTAP, mt, sB, kTAP, nt, lane, acc[im][in]);
            }
        }
    };

    /* At the decode tile (RT 32, E4M3, lr a whole number of passes) the K loop is
     * software-pipelined: a pass issues the next pass's loads before staging its own from
     * registers, and the mix's operands are loaded with the first pass. Addresses are computed
     * once, nothing branches and the barriers order LDS only (hc_lds_barrier), so the waits stay
     * partial; the kernel is bound less by memory than by its staging, barriers and WMMA. The
     * staged values are the loop's own, in the same order: bit-identical. */
    constexpr int  kAPer = RT * (kTKT / 8) / kThreads, kBPer = NT * (kTKT / 8) / kThreads;
    constexpr int  kNPer = RT * NT / kThreads;
    constexpr bool kPipe = F8 && RT == 32 && kAPer == 1 && kBPer * kThreads == NT * (kTKT / 8)
                           && kNPer * kThreads == RT * NT;
    const bool pipe = kPipe && lr % kTKT == 0;
    float nh[kPipe ? kNPer : 1], nw[kPipe ? kNPer : 1], nsc[kPipe ? kNPer : 1];
    if constexpr (kPipe) {
        if (pipe) {
            const int nit = (int)(lr / kTKT), G = (int)r4d_hc8::up_group(lr);
            const int rrA = tid / (kTKT / 8), k8A = (tid % (kTKT / 8)) * 8;
            long rA = r0 + rrA;
            if (rA >= rows) rA = rows - 1;
            const unsigned short* const ap = dbuf + rA * lr + k8A;
            const unsigned char* bp[kBPer];
            int k8B[kBPer], ttB[kBPer];
#pragma unroll
            for (int b = 0; b < kBPer; ++b) {
                const int idx = tid + b * kThreads;
                ttB[b] = idx / (kTKT / 8);
                k8B[b] = (idx % (kTKT / 8)) * 8;
                bp[b]  = (const unsigned char*)upv + s_j[ttB[b]] * uld;
            }
            uint4 ca = *(const uint4*)ap;
            uint2 cb[kBPer];
            float cs[kBPer];
#pragma unroll
            for (int b = 0; b < kBPer; ++b) {
                cb[b] = *(const uint2*)(bp[b] + k8B[b]);
                cs[b] = ((const float*)(bp[b] + lr))[k8B[b] / G];
            }
#pragma unroll
            for (int q2 = 0; q2 < kNPer; ++q2) {
                const int  idx = tid + q2 * kThreads;
                const int  rl = idx / NT, rem = idx - rl * NT;
                const int  c  = rem / ipb, ii = rem - c * ipb;
                long r = r0 + rl;
                if (r >= rows) r = rows - 1;
                const long j = (long)c * n + i0 + ii;
                nh[q2]  = bf2f(h[r * hrow + j]);
                nsc[q2] = scalein[r * kHcMax + c];
                nw[q2]  = w[j];
            }
            for (int it = 0; it < nit; ++it) {
                /* The next pass's operands; after the last pass the first's again, in bounds. */
                const int kn = it + 1 < nit ? (it + 1) * kTKT : 0;
                const uint4 na = *(const uint4*)(ap + kn);
                uint2 nb[kBPer];
                float ns[kBPer];
#pragma unroll
                for (int b = 0; b < kBPer; ++b) {
                    nb[b] = *(const uint2*)(bp[b] + kn + k8B[b]);
                    ns[b] = ((const float*)(bp[b] + lr))[(kn + k8B[b]) / G];
                }
                hc_lds_barrier();
                *(uint4*)(sA + rrA * kTAP + k8A) = ca;
#pragma unroll
                for (int b = 0; b < kBPer; ++b)
                    *(uint4*)(sB + ttB[b] * kTAP + k8B[b]) = e4m3x8_bf16v(cb[b], cs[b]);
                hc_lds_barrier();
                mma();
                ca = na;
#pragma unroll
                for (int b = 0; b < kBPer; ++b) {
                    cb[b] = nb[b];
                    cs[b] = ns[b];
                }
            }
        }
    }

    if (!pipe)
    for (long k0 = 0; k0 < lr; k0 += kTKT) {
        __syncthreads();
        for (int idx = tid; idx < RT * (kTKT / 8); idx += kThreads) {
            const int rr = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            long r = r0 + rr; if (r >= rows) r = rows - 1;
            const long ka = k0 + k8;
            uint4 va = make_uint4(0u, 0u, 0u, 0u);
            if (ka + 8 <= lr) va = *(const uint4*)(dbuf + r * lr + ka);
            *(uint4*)(sA + rr * kTAP + k8) = va;
        }
        for (int idx = tid; idx < NT * (kTKT / 8); idx += kThreads) {
            const int tt = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            const long k = k0 + k8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (k + 8 <= lr) v = hc_up_stage<F8>(upv, uld, s_j[tt], k, lr);
            *(uint4*)(sB + tt * kTAP + k8) = v;
        }
        __syncthreads();
        mma();
    }
    /* N in a separate coalesced pass: in the WMMA epilogue consecutive lanes hold consecutive
     * sub-streams, so reading `h` there would stride n elements per lane. Here consecutive threads
     * take consecutive channels of one sub-stream, as in hc_mix. */
    if (pipe) {
#pragma unroll
        for (int q2 = 0; q2 < (kPipe ? kNPer : 1); ++q2) {
            const int  idx = tid + q2 * kThreads;
            const int  rl = idx / NT, rem = idx - rl * NT;
            const int  c  = rem / ipb, ii = rem - c * ipb;
            if (r0 + rl < rows) s_N[rl * NT + ii * hc + c] = f2bf(nh[q2] * nsc[q2] * (nw[q2] + wadd));
        }
    } else
    for (int idx = tid; idx < RT * NT; idx += kThreads) {
        const int  rl = idx / NT, rem = idx - rl * NT;
        const int  c  = rem / ipb, ii = rem - c * ipb;
        const long r  = r0 + rl;
        if (r >= rows) continue;
        const long j = (long)c * n + i0 + ii;
        s_N[rl * NT + ii * hc + c] =
            f2bf(bf2f(h[r * hrow + j]) * scalein[r * kHcMax + c] * (w[j] + wadd));
    }

    /* u from the accumulators. */
    const int e0 = 8 * (lane >> 4), nn = lane & 15;
#pragma unroll
    for (int im = 0; im < AM; ++im) {
        const int mt = wave / WN + im * WM;
        if (mt >= MT) continue;
#pragma unroll
        for (int in = 0; in < AN; ++in) {
            const int nt = wave % WN + in * WN;
            if (nt >= NT16) continue;
            const int  t = nt * 16 + nn;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const long r = r0 + mt * 16 + e0 + e;
                if (r >= rows) continue;
                s_u[(r - r0) * NT + t] = f2bf(sigmoidf_(acc[im][in][e]));
            }
        }
    }
    __syncthreads();

    const float inv_hc = 1.0f / (float)hc;
    for (int idx = tid; idx < RT * ipb; idx += kThreads) {
        const int  rl = idx / ipb, ii = idx - rl * ipb;
        const long r  = r0 + rl;
        if (r >= rows) continue;
        const unsigned short* const up_ = s_u + rl * NT + ii * hc;
        const unsigned short* const np_ = s_N + rl * NT + ii * hc;
        float a = 0.0f;
        for (int c = 0; c < hc; ++c) a += bf2f(up_[c]) * bf2f(np_[c]);
        x[r * xrow + i0 + ii] = f2bf(a * inv_hc);
    }
    if ((!q && !rq) || !ctr) return;

    /* The group's last workgroup quantises it; `nb` workgroups cover one 128-channel group. */
    const int nb = kUpTB / ipb;
    __threadfence();
    __syncthreads();
    __shared__ unsigned int s_arrived;
    const unsigned slot = blockIdx.y * (gridDim.x / nb) + (unsigned)(i0 / kUpTB);
    if (tid == 0)
        s_arrived = __hip_atomic_fetch_add(&ctr[slot], 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (s_arrived + 1u != (unsigned)nb) return;
    if (tid == 0)
        __hip_atomic_store(&ctr[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();

    /* The rotated codes need a whole wave per row, while the codes below use kThreads / RT threads
     * per row, so the rotation walks the tile's rows a wave at a time first. */
    /* Both finishers below load what they read before using any of it (the rotation every row
     * of the wave's, the codes a thread's four-channel runs) rather than one dependent load at a
     * time, since the tail of this kernel is one block's latency chain. The codes' amax is over
     * the same 128 values, so the result is bit-identical. */
    if (rq) {
        const long gb = (i0 / kUpTB) * kUpTB;
        constexpr int kRPW = (RT + kWaves - 1) / kWaves;   /* rows a wave */
        float v[kRPW][4];
#pragma unroll
        for (int i = 0; i < kRPW; ++i) {
            const long r = r0 + wave + i * kWaves;
            const unsigned short* const xr = x + (r < rows ? r : rows - 1) * xrow + gb;
#pragma unroll
            for (int j = 0; j < 4; ++j) v[i][j] = bf2f(xr[lane * 4 + j]);
        }
#pragma unroll
        for (int i = 0; i < kRPW; ++i) {
            const long r = r0 + wave + i * kWaves;
            if (wave + i * kWaves >= RT || r >= rows) break;
            hc_rot_group<I8>(v[i], lane, rq + r * rqrow + gb, rqs + r * rsrow + gb / kUpTB);
        }
    }
    if (!q) return;

    /* Threads a row: a power of two, so a row's threads are one aligned run of a wave's lanes
     * (r4d_xor_max). RT divides kThreads at the 32- and 64-row tiles; the 48-row tile takes the
     * 64-row tile's four and its last quarter of the block has no row. */
    constexpr int kTPR = RT == 48 ? kThreads / 64 : kThreads / RT;
    constexpr int kRuns = (kUpTB / 4) / kTPR;       /* a thread's four-channel runs */
    static_assert((kTPR & (kTPR - 1)) == 0 && kTPR * RT <= kThreads && kRuns * kTPR * 4 == kUpTB,
                  "a row's threads cover its scale group");
    const int  rl = tid / kTPR, lr_ = tid % kTPR;
    const long r  = r0 + rl;
    if (rl >= RT || r >= rows) return;
    const long base = (i0 / kUpTB) * kUpTB;
    const unsigned short* const xr = x + r * xrow + base;
    float xv[kRuns][4];
#pragma unroll
    for (int u = 0; u < kRuns; ++u)
#pragma unroll
        for (int j = 0; j < 4; ++j) xv[u][j] = bf2f(xr[(lr_ + u * kTPR) * 4 + j]);
    float m = 0.0f;
#pragma unroll
    for (int u = 0; u < kRuns; ++u)
#pragma unroll
        for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(xv[u][j]));
    m = r4d_xor_max<kTPR>(m);
    const float sc  = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
    const float inv = 1.0f / sc;
    if (lr_ == 0) qs[r * srow + base / kUpTB] = sc;
#pragma unroll
    for (int u = 0; u < kRuns; ++u) {
        const int c4 = (lr_ + u * kTPR) * 4;
        const uint32_t pk = q8_pack4<I8>(xv[u][0], xv[u][1], xv[u][2], xv[u][3], inv);
        *(unsigned*)(q + r * qrow + base + c4) = (unsigned)pk;
    }
}

/* The kernel around the body, whose workgroups and threads return where their work ends: CH
 * `r4dchain` is the chained form (r4d_chain.h). */
template <int RT, int NT, bool F8, bool I8, class CH>
__global__ __launch_bounds__(kThreads)
void hc_up_mix_tiled_kernel(HC_UMT_PARAMS) {
    if (CH::on) r4d_chain_wait_vec();
    hc_up_mix_tiled_body<RT, NT, F8, I8>(upv, uld, dbuf, h, w, scalein, x, q, qs, rq, rqs, ctr,
                                         rows, n, hc, lr, hrow, xrow, qrow, srow, rqrow, rsrow,
                                         wadd);
    if (CH::on) r4d_chain_done();
}
#undef HC_UMT_PARAMS

/* The tiled up-mix with its K passes unpipelined, for r4d_hc_read_pin_decode(1) (see the
 * two-grid decode kernels above). */
template <int RT, int NT, bool F8, bool I8 = false>
__global__ __launch_bounds__(kThreads)
void hc_up_mix_tiled_2grid_kernel(const void* __restrict__ upv, long uld,
                            const unsigned short* __restrict__ dbuf,
                            const unsigned short* __restrict__ h, const float* __restrict__ w,
                            const float* __restrict__ scalein,
                            unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                            float* __restrict__ qs, unsigned char* __restrict__ rq,
                            float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                            long rows, long n, int hc, long lr, long hrow, long xrow,
                            long qrow, long srow, long rqrow, long rsrow, float wadd) {
    __shared__ unsigned short sA[RT * kTAP];
    __shared__ unsigned short sB[NT * kTAP];
    __shared__ unsigned short s_u[RT * NT];
    __shared__ unsigned short s_N[RT * NT];
    __shared__ long           s_j[NT];

    constexpr int MT = RT / 16, NT16 = NT / 16;
    constexpr int WM = (MT < kWaves) ? MT : kWaves, WN = kWaves / WM;
    constexpr int AM = (MT + WM - 1) / WM, AN = (NT16 + WN - 1) / WN;

    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int  ipb = NT / hc;                       /* channels this workgroup owns */
    const long r0  = (long)blockIdx.y * RT;
    const long i0  = (long)blockIdx.x * ipb;
    if (r0 >= rows) return;

    /* The column map, once: tile column t is sub-stream t % hc of channel i0 + t / hc. */
    if (tid < NT) s_j[tid] = (long)(tid % hc) * n + i0 + tid / hc;
    __syncthreads();

    v8f acc[AM][AN];
#pragma unroll
    for (int im = 0; im < AM; ++im)
#pragma unroll
        for (int in = 0; in < AN; ++in) acc[im][in] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (long k0 = 0; k0 < lr; k0 += kTKT) {
        __syncthreads();
        for (int idx = tid; idx < RT * (kTKT / 8); idx += kThreads) {
            const int rr = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            long r = r0 + rr; if (r >= rows) r = rows - 1;
            const long ka = k0 + k8;
            uint4 va = make_uint4(0u, 0u, 0u, 0u);
            if (ka + 8 <= lr) va = *(const uint4*)(dbuf + r * lr + ka);
            *(uint4*)(sA + rr * kTAP + k8) = va;
        }
        for (int idx = tid; idx < NT * (kTKT / 8); idx += kThreads) {
            const int tt = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            const long k = k0 + k8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (k + 8 <= lr) v = hc_up_stage<F8>(upv, uld, s_j[tt], k, lr);
            *(uint4*)(sB + tt * kTAP + k8) = v;
        }
        __syncthreads();
#pragma unroll
        for (int im = 0; im < AM; ++im) {
            const int mt = wave / WN + im * WM;
            if (mt >= MT) continue;
#pragma unroll
            for (int in = 0; in < AN; ++in) {
                const int nt = wave % WN + in * WN;
                if (nt >= NT16) continue;
                acc[im][in] = gemm<kTKT / 16>(sA, kTAP, mt, sB, kTAP, nt, lane, acc[im][in]);
            }
        }
    }
    /* N in a separate coalesced pass: in the WMMA epilogue consecutive lanes hold consecutive
     * sub-streams, so reading `h` there would stride n elements per lane. Here consecutive threads
     * take consecutive channels of one sub-stream, as in hc_mix. */
    for (int idx = tid; idx < RT * NT; idx += kThreads) {
        const int  rl = idx / NT, rem = idx - rl * NT;
        const int  c  = rem / ipb, ii = rem - c * ipb;
        const long r  = r0 + rl;
        if (r >= rows) continue;
        const long j = (long)c * n + i0 + ii;
        s_N[rl * NT + ii * hc + c] =
            f2bf(bf2f(h[r * hrow + j]) * scalein[r * kHcMax + c] * (w[j] + wadd));
    }

    /* u from the accumulators. */
    const int e0 = 8 * (lane >> 4), nn = lane & 15;
#pragma unroll
    for (int im = 0; im < AM; ++im) {
        const int mt = wave / WN + im * WM;
        if (mt >= MT) continue;
#pragma unroll
        for (int in = 0; in < AN; ++in) {
            const int nt = wave % WN + in * WN;
            if (nt >= NT16) continue;
            const int  t = nt * 16 + nn;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const long r = r0 + mt * 16 + e0 + e;
                if (r >= rows) continue;
                s_u[(r - r0) * NT + t] = f2bf(sigmoidf_(acc[im][in][e]));
            }
        }
    }
    __syncthreads();

    const float inv_hc = 1.0f / (float)hc;
    for (int idx = tid; idx < RT * ipb; idx += kThreads) {
        const int  rl = idx / ipb, ii = idx - rl * ipb;
        const long r  = r0 + rl;
        if (r >= rows) continue;
        const unsigned short* const up_ = s_u + rl * NT + ii * hc;
        const unsigned short* const np_ = s_N + rl * NT + ii * hc;
        float a = 0.0f;
        for (int c = 0; c < hc; ++c) a += bf2f(up_[c]) * bf2f(np_[c]);
        x[r * xrow + i0 + ii] = f2bf(a * inv_hc);
    }
    if ((!q && !rq) || !ctr) return;

    /* The group's last workgroup quantises it; `nb` workgroups cover one 128-channel group. */
    const int nb = kUpTB / ipb;
    __threadfence();
    __syncthreads();
    __shared__ unsigned int s_arrived;
    const unsigned slot = blockIdx.y * (gridDim.x / nb) + (unsigned)(i0 / kUpTB);
    if (tid == 0)
        s_arrived = __hip_atomic_fetch_add(&ctr[slot], 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (s_arrived + 1u != (unsigned)nb) return;
    if (tid == 0)
        __hip_atomic_store(&ctr[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();

    /* The rotated codes need a whole wave per row, while the codes below use kThreads / RT threads
     * per row, so the rotation walks the tile's rows a wave at a time first. */
    if (rq) {
        const long gb = (i0 / kUpTB) * kUpTB;
        for (int rl = wave; rl < RT; rl += kWaves) {
            const long r = r0 + rl;
            if (r >= rows) break;
            const unsigned short* const xr = x + r * xrow + gb;
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = bf2f(xr[lane * 4 + j]);
            hc_rot_group<I8>(v, lane, rq + r * rqrow + gb, rqs + r * rsrow + gb / kUpTB);
        }
    }
    if (!q) return;

    constexpr int kTPR = kThreads / RT;             /* threads a row; RT divides kThreads */
    const int  rl = tid / kTPR, lr_ = tid % kTPR;
    const long r  = r0 + rl;
    if (r >= rows) return;
    const long base = (i0 / kUpTB) * kUpTB;
    const unsigned short* const xr = x + r * xrow + base;
    float m = 0.0f;
    for (int t = lr_; t < kUpTB; t += kTPR) m = fmaxf(m, fabsf(bf2f(xr[t])));
    m = r4d_xor_max<kTPR>(m);
    const float sc  = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
    const float inv = 1.0f / sc;
    if (lr_ == 0) qs[r * srow + base / kUpTB] = sc;
    for (int d = lr_; d < kUpTB / 4; d += kTPR) {
        const int c4 = d * 4;
        const uint32_t pk = q8_pack4<I8>(bf2f(xr[c4 + 0]), bf2f(xr[c4 + 1]), bf2f(xr[c4 + 2]),
                                         bf2f(xr[c4 + 3]), inv);
        *(unsigned*)(q + r * qrow + base + c4) = (unsigned)pk;
    }
}

/* ==================================== hc_read, kernels B and B2 in one launch at the prefill tile
 *
 * At RT 128 hc_up_mix_tiled_kernel's two staging planes plus the A tile take 58 KiB of LDS (one
 * workgroup per CU), and the unfused pair moves 42 MB through `ubuf` each way per call at a
 * 2048-row chunk, plus a third launch.
 *
 * Neither plane is needed when a lane holds every sub-stream of a channel: a WMMA accumulator gives
 * lane `l` column `l & 15` of each 16-column n-tile, so with n-tile `c` holding sub-stream c of the
 * workgroup's sixteen channels, a channel's hc terms are one lane's `acc[c]`. N is staged once,
 * coalesced, into the A tile's LDS after the K loop. LDS use equals the unfused up product's.
 *
 * Bit-identical to the unfused pair: `u` and N are narrowed to bf16 as hc_mix reads them, and the
 * sum over c ascends in the same `a += u * N` form. fp8 codes come via the arrival counter, as in
 * hc_up_mix_tiled_kernel.
 *
 * MW = RT / 128 m-tiles per wave: 128 here (one), 256 in the PF2 form over its decoded mix_up (two,
 * so each B fragment read feeds two WMMAs). The accumulators are one flat array, acc[mi * HC + c],
 * because an [MW][HC] array changes gfx1201's register allocation for the 128-row form. Rows keep
 * their place in a 16-row tile at either RT, so both produce the same bytes. */
template <int HC, bool F8, int RT = kWideRT>
__global__ __launch_bounds__(kThreads)
void hc_up_mix_wide_kernel(const void* __restrict__ upv, long uld,
                           const unsigned short* __restrict__ dbuf,
                           const unsigned short* __restrict__ h, const float* __restrict__ w,
                           const float* __restrict__ scalein,
                           unsigned short* __restrict__ x,
                           long rows, long n, long lr, long hrow, long xrow, float wadd) {
    constexpr int CH = kWideCH, NT = HC * CH;
    constexpr int MW = RT / 16 / kWaves;                        /* m-tiles a wave */
    static_assert(MW >= 1 && MW * 16 * kWaves == RT, "the waves cover the rows");
    static_assert(RT * NT <= RT * kTAP, "N must fit in the A tile's LDS");
    __shared__ unsigned short sA[RT * kTAP];
    __shared__ unsigned short sB[NT * kTAP];

    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long r0 = (long)blockIdx.y * RT;
    const long i0 = (long)blockIdx.x * CH;
    if (r0 >= rows) return;

    /* Every global load is issued a step early. The mix's `h` (42 MB per call at a 2048-row chunk,
     * needed only after the product) is loaded into registers before the K loop so its latency
     * hides under the matrix work, and the loop holds the next slice's A rows and weight codes in
     * registers during this slice's WMMA, as in hc_down_wide_kernel. Output is unchanged.
     *
     * A thread's slots are fixed: A and B rows `tid / 8 + 32 i` at column `(tid % 8) * 8` of a
     * slice, and for N the (row, sub-stream, eight channels) that idx `tid + 256 i` names. */
    constexpr int kKV = kTKT / 8;                               /* 16-byte vectors a staged row */
    constexpr int kRS = kThreads / kKV;                         /* rows between a thread's rows */
    constexpr int kAV = RT / kRS, kBV = NT / kRS;
    constexpr int kNV = RT * HC * (CH / 8) / kThreads;
    static_assert(RT % kRS == 0 && NT % kRS == 0 && (RT * HC * (CH / 8)) % kThreads == 0,
                  "every thread stages whole vectors");
    const int k8a = (tid % kKV) * 8, tr = tid / kKV;

    uint4 pn[kNV];
    float pns[kNV];
#pragma unroll
    for (int i = 0; i < kNV; ++i) {
        const int  idx = tid + i * kThreads;
        const int  rl = idx / (HC * CH / 8), rem = idx % (HC * CH / 8);
        const int  c  = rem / (CH / 8), i8 = (rem % (CH / 8)) * 8;
        const long r  = r0 + rl;
        pn[i] = make_uint4(0u, 0u, 0u, 0u);
        pns[i] = 0.0f;
        if (r < rows) {
            pn[i]  = hc_nt_load_u4(h + r * hrow + (long)c * n + i0 + i8);
            pns[i] = scalein[r * kHcMax + c];
        }
    }

    uint4 pa[kAV], pb[kBV];
    float pbs[kBV];
    auto fetch = [&](long k0) {
        const long k = k0 + k8a;
        const bool in = k + 8 <= lr;
#pragma unroll
        for (int i = 0; i < kAV; ++i) {
            long r = r0 + tr + i * kRS; if (r >= rows) r = rows - 1;
            pa[i] = in ? *(const uint4*)(dbuf + r * lr + k) : make_uint4(0u, 0u, 0u, 0u);
        }
        /* Tile row tt is sub-stream tt / CH of channel i0 + tt % CH. */
#pragma unroll
        for (int i = 0; i < kBV; ++i) {
            const int  tt = tr + i * kRS;
            const long j  = (long)(tt / CH) * n + i0 + tt % CH;
            pb[i] = make_uint4(0u, 0u, 0u, 0u);
            pbs[i] = 0.0f;
            if (!in) continue;
            if constexpr (F8) {
                const unsigned char* row = (const unsigned char*)upv + j * uld;
                const uint2 cc = *(const uint2*)(row + k);
                pb[i]  = make_uint4(cc.x, cc.y, 0u, 0u);
                pbs[i] = ((const float*)(row + lr))[k / r4d_hc8::up_group(lr)];
            } else {
                pb[i] = *(const uint4*)((const unsigned short*)upv + j * lr + k);
            }
        }
    };

    v8f acc[MW * HC];
#pragma unroll
    for (int c = 0; c < MW * HC; ++c) acc[c] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    fetch(0);
    for (long k0 = 0; k0 < lr; k0 += kTKT) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kAV; ++i) *(uint4*)(sA + (tr + i * kRS) * kTAP + k8a) = pa[i];
#pragma unroll
        for (int i = 0; i < kBV; ++i) {
            uint4 v = pb[i];
            if constexpr (F8) {
                float f[8];
                e4m3x8(v.x, v.y, f);
#pragma unroll
                for (int e = 0; e < 8; ++e) f[e] = f[e] * pbs[i];
                v = k0 + k8a + 8 <= lr ? f2bf8(f) : make_uint4(0u, 0u, 0u, 0u);
            }
            *(uint4*)(sB + (tr + i * kRS) * kTAP + k8a) = v;
        }
        __syncthreads();
        if (k0 + kTKT < lr) fetch(k0 + kTKT);
        /* A's fragments are read once per k step and used for every n-tile, B's for every m-tile.
         * Each accumulator still sees its k steps in ascending order. */
#pragma unroll
        for (int ks = 0; ks < kTKT / 16; ++ks) {
            v8bf af[MW];
#pragma unroll
            for (int mi = 0; mi < MW; ++mi)
                af[mi] = frag(sA, kTAP, (wave * MW + mi) * 16, ks * 16, lane);
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const v8bf bf = frag(sB, kTAP, c * 16, ks * 16, lane);
#pragma unroll
                for (int mi = 0; mi < MW; ++mi)
                    acc[mi * HC + c] = mma(af[mi], bf, acc[mi * HC + c]);
            }
        }
    }
    __syncthreads();

    /* N for the tile, [RT][HC][CH] bf16 in the A tile's LDS, from the `h` loaded before the loop. */
    unsigned short* const sN = sA;
#pragma unroll
    for (int i = 0; i < kNV; ++i) {
        const int  idx = tid + i * kThreads;
        const int  rl = idx / (HC * CH / 8), rem = idx % (HC * CH / 8);
        const int  c  = rem / (CH / 8), i8 = (rem % (CH / 8)) * 8;
        if (r0 + rl >= rows) continue;
        const long j  = (long)c * n + i0 + i8;
        float f8v[8];
        bf8_f(pn[i], f8v);
#pragma unroll
        for (int e = 0; e < 8; ++e) f8v[e] = f8v[e] * pns[i] * (w[j + e] + wadd);
        *(uint4*)(sN + (rl * HC + c) * CH + i8) = f2bf8(f8v);
    }
    __syncthreads();

    const float inv_hc = 1.0f / (float)HC;
    const int   e0 = 8 * (lane >> 4), nn = lane & 15;
#pragma unroll
    for (int mi = 0; mi < MW; ++mi)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int  rl = (wave * MW + mi) * 16 + e0 + e;
            const long r  = r0 + rl;
            float a = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c)
                a += bf2f(f2bf(sigmoidf_(acc[mi * HC + c][e]))) * bf2f(sN[(rl * HC + c) * CH + nn]);
            if (r < rows) x[r * xrow + i0 + nn] = f2bf(a * inv_hc);
        }
}

/* fp8 codes of `x` at the prefill tile, plus the rotated codes: one wave per (row, 128-channel
 * scale group), after hc_up_mix_wide_kernel. Quantising inside that kernel would leave the last of
 * eight workgroups walking the group's 128 rows alone behind a counter and fences (82 of its
 * 356 us at a 2048-row chunk); this launch streams over `x` at memory speed. Same bytes: the amax
 * is exact in any order and each code converts the same bf16 by the same scale. */
template <bool I8 = false>
__global__ __launch_bounds__(kThreads)
void hc_quant_rows_kernel(const unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                          float* __restrict__ qs, unsigned char* __restrict__ rq,
                          float* __restrict__ rqs, long rows, long ngrp, long xrow, long qrow,
                          long srow, long rqrow, long rsrow) {
    const int  lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const long item = (long)blockIdx.x * kWaves + wave;
    if (item >= rows * ngrp) return;
    const long r = item / ngrp, g = item % ngrp, base = g * kUpTB;
    const uint2 raw = *(const uint2*)(x + r * xrow + base + lane * 4);
    const unsigned short* xs = reinterpret_cast<const unsigned short*>(&raw);
    float v[4], t[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { v[j] = bf2f(xs[j]); t[j] = v[j]; }

    if (q) {
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
        m = r4d_wave_max(m);
        const float sc  = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
        const float inv = 1.0f / sc;
        if (lane == 0) qs[r * srow + g] = sc;
        const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
        *(unsigned*)(q + r * qrow + base + lane * 4) = (unsigned)pk;
    }

    if (rq) hc_rot_group<I8>(t, lane, rq + r * rqrow + base, rqs + r * rsrow + g);
}

static inline void hc_up_mix_tiled_launch(int rt, bool f8, bool i8, const void* up, long uld,
                                          const unsigned short* dbuf, const unsigned short* h,
                                          const float* w, const float* scale, unsigned short* x,
                                          unsigned char* q, float* qs, unsigned char* rq,
                                          float* rqs, unsigned int* ctr,
                                          long rows, long n, int hc, long lr, long hrow,
                                          long xrow, long qrow, long srow, long rqrow, long rsrow,
                                          float wadd, RadStream s, bool chain, int decode_form, int nt = kTNT) {
    const dim3 gm((unsigned)(n / (nt / hc)), (unsigned)((rows + rt - 1) / rt));
    /* Through r4d_emit, so r4d_record_dispatches sees which form ran. */
#define HC_UM_K(K_)                                                                               \
    (void)R4D_EMIT(s, K_, gm, dim3(kThreads), 0, up, uld, dbuf, h, w, scale, x, q, qs, rq, rqs, ctr, \
                   rows, n, hc, lr, hrow, xrow, qrow, srow, rqrow, rsrow, wadd)
#define HC_UM_CASE3(RT_, F8_, I8_)                                                               \
    do {                                                                                         \
        if (decode_form == 1) HC_UM_K((hc_up_mix_tiled_2grid_kernel<RT_, kTNT, F8_, I8_>));   \
        else if (chain) HC_UM_K((hc_up_mix_tiled_kernel<RT_, kTNT, F8_, I8_, r4dchain>));        \
        else            HC_UM_K((hc_up_mix_tiled_kernel<RT_, kTNT, F8_, I8_, R4dUnchained>));    \
    } while (0)
#define HC_UM_CASE(RT_, F8_)                                                                     \
    do { if (i8) HC_UM_CASE3(RT_, F8_, true); else HC_UM_CASE3(RT_, F8_, false); } while (0)
    /* The 48-row tile has no two-grid twin: the pin keeps the 64-row tile (hc_down_rt). */
#define HC_UM_MID(NT_, F8_, I8_)                                                                 \
    do {                                                                                         \
        if (chain) HC_UM_K((hc_up_mix_tiled_kernel<48, NT_, F8_, I8_, r4dchain>));               \
        else       HC_UM_K((hc_up_mix_tiled_kernel<48, NT_, F8_, I8_, R4dUnchained>));           \
    } while (0)
#define HC_UM_MID2(F8_, I8_)                                                                     \
    do { if (nt == kMidNT) HC_UM_MID(kMidNT, F8_, I8_); else HC_UM_MID(kTNT, F8_, I8_); } while (0)
    if (rt == 48) {
        if (f8) { if (i8) HC_UM_MID2(true, true);  else HC_UM_MID2(true, false); }
        else    { if (i8) HC_UM_MID2(false, true); else HC_UM_MID2(false, false); }
    }
    else if (f8) { if (rt == 32) HC_UM_CASE(32, true);  else HC_UM_CASE(64, true); }
    else         { if (rt == 32) HC_UM_CASE(32, false); else HC_UM_CASE(64, false); }
#undef HC_UM_MID2
#undef HC_UM_MID
#undef HC_UM_CASE
#undef HC_UM_CASE3
#undef HC_UM_K
}

/* The codes of `x` and the rotated codes, after a mix that writes only `x`: hc_quant_rows_kernel
 * over every (row, scale group). No-op without codes. */
static inline void hc_quant_rows_launch(bool i8, const unsigned short* x, unsigned char* q,
                                        float* qs, unsigned char* rq, float* rqs, long rows,
                                        long n, long xrow, long qrow, long srow, long rqrow,
                                        long rsrow, RadStream s) {
    if (!q && !rq) return;
    const long items = rows * (n / kUpTB);
    if (i8)
        hipLaunchKernelGGL(hc_quant_rows_kernel<true>, dim3((unsigned)((items + kWaves - 1) / kWaves)),
                           dim3(kThreads), 0, (hipStream_t)s, x, q, qs, rq, rqs, rows, n / kUpTB,
                           xrow, qrow, srow, rqrow, rsrow);
    else
        hipLaunchKernelGGL(hc_quant_rows_kernel<false>, dim3((unsigned)((items + kWaves - 1) / kWaves)),
                           dim3(kThreads), 0, (hipStream_t)s, x, q, qs, rq, rqs, rows, n / kUpTB,
                           xrow, qrow, srow, rqrow, rsrow);
}

static inline void hc_up_mix_wide_launch(bool f8, bool i8, const void* up, long uld,
                                         const unsigned short* dbuf, const unsigned short* h,
                                         const float* w, const float* scale, unsigned short* x,
                                         unsigned char* q, float* qs, unsigned char* rq,
                                         float* rqs,
                                         long rows, long n, long lr, long hrow, long xrow,
                                         long qrow, long srow, long rqrow, long rsrow, float wadd,
                                         RadStream s) {
    const dim3 gm((unsigned)(n / kWideCH), (unsigned)((rows + kWideRT - 1) / kWideRT));
#define HC_UMW_CASE(F8_)                                                                         \
    hipLaunchKernelGGL((hc_up_mix_wide_kernel<4, F8_>), gm, dim3(kThreads), 0, (hipStream_t)s,   \
                       up, uld, dbuf, h, w, scale, x, rows, n, lr, hrow, xrow, wadd)
    if (f8) HC_UMW_CASE(true); else HC_UMW_CASE(false);
#undef HC_UMW_CASE
    hc_quant_rows_launch(i8, x, q, qs, rq, rqs, rows, n, xrow, qrow, srow, rqrow, rsrow, s);
}

/* ==================================================== hc_read, second prefill form (PF2)
 *
 * Used for prefill chunks of at least kPf2MinRows rows whose shape fits (hc 4, n a multiple of
 * 256, at most kPf2MaxNT column n-tiles), with either mixing-matrix dtype; pinned form 3 forces it
 * at any 128-row tile of such a band. Other prefill calls use the wide form. Same steps and bytes
 * as the wide form, with the work redistributed (711 -> 611 us per call at a 2048-row chunk on
 * gfx1201, E4M3 matrices):
 *
 *   N is built once: a PF2 workgroup owns 64 rows and every column, where hc_down_wide_kernel's
 *   three column tiles each rebuild N from `h`.
 *   Weights are decoded once, in the prologue, into the `u` scratch (no fused form uses it),
 *   instead of by every row tile. At bf16 the prologue copies mix_down and mix_up is read in place.
 *   The down product's B skips LDS: each 16-column n-tile belongs to one wave, so the prologue
 *   writes the decoded matrix in WMMA fragment order and a fragment is one 512-byte load. Only N
 *   goes through LDS, double-buffered, one barrier per slice.
 *   The up product uses a 256-row tile (hc_up_mix_wide_kernel at RT 256, two m-tiles per wave),
 *   so each B fragment read feeds two WMMAs.
 *
 * Same bytes: every output element is the same chain of 16x16x16 WMMAs over the same fragments in
 * the same order (layout from r4d_gdn_wmma.h), the down product keeps hc_down_kchunk's K-split at
 * the 128-row tile with the same reduce, and the norm scales match hc_norm_scale_kernel's order.
 * r4d_selftest compares all three forms byte for byte at both dtypes.
 *
 * r4d_rad_hc_read_scratch sizes `u` for both planes at every band reaching kPf2MinRows
 * (hc_u_rows). */
constexpr int  kPf2RT      = 64;                 // down product: rows a workgroup, four m-tiles
constexpr int  kPf2NW      = 3;                  // down product: n-tiles a wave, at most
constexpr int  kPf2MaxNT   = kWaves * kPf2NW;    // ...so ceil((lr + hc) / 16) <= 24
constexpr int  kPf2UpRT    = 256;                // up product: rows a workgroup, two m-tiles a wave

/* The prologue: per-stream norm scales and the two weight planes in one launch, since the down
 * product needs all three and none depends on another.
 *
 * Blocks [0, nnb) compute the scales, one wave per (row, stream), matching hc_norm_scale_kernel
 * (a workgroup per (row, stream): thread t sums elements t, t + 256, ... ascending, waves fold with
 * r4d_wave_sum, thread 0 adds the eight wave totals). Here lane L loads elements 8L .. 8L + 7 of
 * each 256-element chunk, holding threads 8L .. 8L + 7's running sums, and a wave-private LDS slot
 * puts them back in thread order so lane L of the k-th r4d_wave_sum holds thread 32k + L's sum.
 * Same sums, same scale. No barrier: a wave's LDS operations complete in order.
 *
 * Blocks [nnb, ...) write the planes, a 16-byte vector per item:
 *
 *   `plane`, the down product's B in fragment order: [ntt][HN/16][32 lanes][8 bf16]. Lane l of the
 *   fragment for n-tile nt and k-step g holds column nt*16 + (l & 15) at k = 16g + 4(l >> 4)
 *   + {0..3, 8..11}, as frag() reads an LDS tile. Columns below lr are mix_down (decoded, or
 *   copied at bf16), the next hc the inject weights, and the pad clamps to the last real column,
 *   as the wide form's staging does.
 *   `udec`, mix_up decoded to plain [HN][lr] bf16 (E4M3 only; a bf16 mix_up is read in place).
 *
 * Every decoded element is f2bf(code * scale) as in the wide form's staging. */
__global__ __launch_bounds__(kThreads)
void hc_pf2_prep_kernel(const unsigned short* __restrict__ h, float* __restrict__ scaleout,
                        long rows, long n, int hc, long hrow, float eps, long nnb,
                        const void* __restrict__ downv, long dld, bool f8,
                        const unsigned short* __restrict__ injw,
                        const unsigned char* __restrict__ up8, long uld,
                        uint4* __restrict__ plane, unsigned short* __restrict__ udec,
                        long lr, long ncol, long ntt, int ufrag = 0) {
    __shared__ union {
        float          s_t[kWaves][kThreads];
        unsigned short s_dec[kWaves][16][32];
    } u_p;
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long HN = (long)hc * n;
    if ((long)blockIdx.x < nnb) {
        const long p = (long)blockIdx.x * kWaves + wave;
        if (p >= rows * hc) return;
        const long r = p / hc;
        const int  c = (int)(p - r * hc);
        const unsigned short* hp = h + r * hrow + (long)c * n;
        /* All 8 chunks in flight at once for n == 2048, else 4-chunk batches; exact ascending sum. */
        float acc[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
        if (n == 8L * kThreads) {
            uint4 v[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) v[u] = *(const uint4*)(hp + (long)u * kThreads + lane * 8);
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                float f[8];
                bf16x8(v[u], f);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[e] += f[e] * f[e];
            }
        } else {
            constexpr int kU = 4;
            long j0 = 0;
            for (; j0 + kU * kThreads <= n; j0 += kU * kThreads) {
                uint4 v[kU];
#pragma unroll
                for (int u = 0; u < kU; ++u) v[u] = *(const uint4*)(hp + j0 + u * kThreads + lane * 8);
#pragma unroll
                for (int u = 0; u < kU; ++u) {
                    float f[8];
                    bf16x8(v[u], f);
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[e] += f[e] * f[e];
                }
            }
            for (; j0 < n; j0 += kThreads) {
                float f[8];
                bf16x8(*(const uint4*)(hp + j0 + lane * 8), f);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[e] += f[e] * f[e];
            }
        }
        float* const st = u_p.s_t[wave];
#pragma unroll
        for (int e = 0; e < 8; ++e) st[lane * 8 + e] = acc[e];
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < kWaves; ++k) ss += wave_sum(st[k * kWave + lane]);
        if (lane == 0) scaleout[r * kHcMax + c] = __frsqrt_rn(ss / (float)n + eps);
        return;
    }

    const long KS = HN / 16;
    /* Coalesced wave-tiled decode for E4M3 fragment planes: each wave loads a contiguous [16 x 32]
     * E4M3 tile (two lanes per row x 16 contiguous bytes = 1x uint4) into the 8 KiB wave-private
     * LDS union (zero extra LDS over s_t) and emits two coalesced fragment-order uint4 stores. */
    if (f8 && ufrag == 2 && udec && (HN % 32) == 0 && (lr % 32) == 0 && (dld % 16) == 0 &&
        (uld % 16) == 0 && (r4d_hc8::up_group(lr) % 32) == 0) {
        const long g2_cnt   = HN / 32;
        const long nd_tiles = ntt * g2_cnt;
        const long ks2_cnt  = lr / 32;
        const long KSU      = lr / 16;
        const long nu_tiles = (n / 16) * 4 * ks2_cnt;
        const long wstep    = ((long)gridDim.x - nnb) * kWaves;
        const int  row_l    = lane >> 1;
        const int  half_l   = lane & 1;
        const int  fl_r     = lane & 15;
        const int  fl_k     = 4 * (lane >> 4);
        for (long w = ((long)blockIdx.x - nnb) * kWaves + wave; w < nd_tiles + nu_tiles; w += wstep) {
            if (w < nd_tiles) {
                const long nt = w / g2_cnt, g2 = w - nt * g2_cnt;
                long col = nt * 16 + row_l;
                if (col >= ncol) col = ncol - 1;
                const long k0 = g2 * 32 + half_l * 16;
                unsigned short* const dst = u_p.s_dec[wave][row_l] + half_l * 16;
                if (col < lr) {
                    const unsigned char* row = (const unsigned char*)downv + col * dld;
                    const float sc = ((const float*)(row + HN))[k0 / r4d_hc8::kDownGroup];
                    const uint4 q0 = *(const uint4*)(row + k0);
                    float fv[8];
                    e4m3x8(q0.x, q0.y, fv);
#pragma unroll
                    for (int e = 0; e < 8; ++e) fv[e] *= sc;
                    *(uint4*)(dst + 0) = f2bf8(fv);
                    e4m3x8(q0.z, q0.w, fv);
#pragma unroll
                    for (int e = 0; e < 8; ++e) fv[e] *= sc;
                    *(uint4*)(dst + 8) = f2bf8(fv);
                } else {
                    const unsigned short* src = injw + (col - lr) * HN + k0;
                    *(uint4*)(dst + 0) = *(const uint4*)(src + 0);
                    *(uint4*)(dst + 8) = *(const uint4*)(src + 8);
                }
                __builtin_amdgcn_wave_barrier();
#pragma unroll
                for (int gs = 0; gs < 2; ++gs) {
                    const unsigned short* sp = u_p.s_dec[wave][fl_r] + gs * 16 + fl_k;
                    const uint2 lo = *(const uint2*)(sp);
                    const uint2 hi = *(const uint2*)(sp + 8);
                    plane[(nt * KS + g2 * 2 + gs) * kWave + lane] = make_uint4(lo.x, lo.y, hi.x, hi.y);
                }
            } else {
                const long wu  = w - nd_tiles;
                const long tmp = wu / ks2_cnt, ks2 = wu - tmp * ks2_cnt;
                const long chb = tmp / 4, c = tmp - chb * 4;
                const long j   = c * n + chb * 16 + row_l;
                const long k0  = ks2 * 32 + half_l * 16;
                const unsigned char* row = up8 + j * uld;
                const float sc = ((const float*)(row + lr))[k0 / r4d_hc8::up_group(lr)];
                const uint4 q0 = *(const uint4*)(row + k0);
                unsigned short* const dst = u_p.s_dec[wave][row_l] + half_l * 16;
                float fv[8];
                e4m3x8(q0.x, q0.y, fv);
#pragma unroll
                for (int e = 0; e < 8; ++e) fv[e] *= sc;
                *(uint4*)(dst + 0) = f2bf8(fv);
                e4m3x8(q0.z, q0.w, fv);
#pragma unroll
                for (int e = 0; e < 8; ++e) fv[e] *= sc;
                *(uint4*)(dst + 8) = f2bf8(fv);
                __builtin_amdgcn_wave_barrier();
#pragma unroll
                for (int qs = 0; qs < 2; ++qs) {
                    const unsigned short* sp = u_p.s_dec[wave][fl_r] + qs * 16 + fl_k;
                    const uint2 lo = *(const uint2*)(sp);
                    const uint2 hi = *(const uint2*)(sp + 8);
                    ((uint4*)udec)[((chb * 4 + c) * KSU + ks2 * 2 + qs) * kWave + lane] =
                        make_uint4(lo.x, lo.y, hi.x, hi.y);
                }
            }
        }
        return;
    }

    const long nswz = ntt * KS * kWave;
    const long nup  = udec ? HN * (lr / 8) : 0;
    const long step = ((long)gridDim.x - nnb) * kThreads;
    for (long v = ((long)blockIdx.x - nnb) * kThreads + tid; v < nswz + nup; v += step) {
        if (v < nswz) {
            const long f   = v / kWave;
            const int  l   = (int)(v - f * kWave);
            const long nt  = f / KS, g = f - nt * KS;
            long col = nt * 16 + (l & 15);
            if (col >= ncol) col = ncol - 1;
            const long k = g * 16 + 4 * (l >> 4);
            uint4 o;
            if (col < lr && f8) {
                const unsigned char* row = (const unsigned char*)downv + col * dld;
                const float sc = ((const float*)(row + HN))[k / r4d_hc8::kDownGroup];
                float fv[8];
                e4m3x8(*(const uint32_t*)(row + k), *(const uint32_t*)(row + k + 8), fv);
#pragma unroll
                for (int e = 0; e < 8; ++e) fv[e] = fv[e] * sc;
                o = f2bf8(fv);
            } else {
                const unsigned short* src = (col < lr) ? (const unsigned short*)downv + col * HN
                                                       : injw + (col - lr) * HN;
                const uint2 lo = *(const uint2*)(src + k), hi = *(const uint2*)(src + k + 8);
                o = make_uint4(lo.x, lo.y, hi.x, hi.y);
            }
            plane[v] = o;
        } else if (ufrag) {
            /* Fragment-order mix_up for hc_up_mix_pf4_kernel: [n/16][4][lr/16][32 lanes][8 bf16]. */
            const long u   = v - nswz;
            const long f   = u / kWave;
            const int  l   = (int)(u - f * kWave);
            const long KSU = lr / 16;
            const long tmp = f / KSU, ks = f - tmp * KSU;
            const long chb = tmp / 4, c = tmp - chb * 4;
            const long j   = c * n + chb * 16 + (l & 15);
            const long k   = ks * 16 + 4 * (l >> 4);
            const unsigned char* row = up8 + j * uld;
            const float sc = ((const float*)(row + lr))[k / r4d_hc8::up_group(lr)];
            float fv[8];
            e4m3x8(*(const uint32_t*)(row + k), *(const uint32_t*)(row + k + 8), fv);
#pragma unroll
            for (int e = 0; e < 8; ++e) fv[e] = fv[e] * sc;
            ((uint4*)udec)[u] = f2bf8(fv);
        } else {
            const long u  = v - nswz;
            const long j  = u / (lr / 8), k8 = (u - j * (lr / 8)) * 8;
            const unsigned char* row = up8 + j * uld;
            *(uint4*)(udec + j * lr + k8) =
                e4m3x8_bf16(row + k8, ((const float*)(row + lr))[k8 / r4d_hc8::up_group(lr)]);
        }
    }
}

/* d = silu(W_down @ N / hc) and the inject gains, PF2: a workgroup owns 64 rows, every column and
 * one K chunk (hc_down_kchunk's at the 128-row tile, so partials match the wide form's).
 *
 * Wave w owns n-tiles w, w + 8 and w + 16 (those below ntt) across all four m-tiles: twelve
 * accumulators, each B fragment feeding four WMMAs and each A fragment three. B comes straight
 * from `plane` a slice ahead: the next slice's fragment for a k-step is loaded as soon as this
 * slice's has been consumed. N is built from `h` into one of two LDS tiles while the other is
 * read, one barrier per slice.
 *
 * Each accumulator sees its chunk's K steps in ascending order from zero with the wide form's
 * fragments, so partials (or the one-chunk epilogue) match. */
__global__ __launch_bounds__(kThreads)
void hc_down_pf2_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                        const uint4* __restrict__ plane, const float* __restrict__ scalein,
                        unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                        float* __restrict__ part,
                        long rows, long n, int hc, long lr, long ncol, long ntt, long hrow,
                        long irow, long kc, float wadd) {
    constexpr int RT = kPf2RT, MT = RT / 16, NW = kPf2NW;
    constexpr int kKV = kTKT / 8;                    /* 16-byte vectors a staged row */
    constexpr int kRS = kThreads / kKV;              /* rows between a thread's A rows */
    constexpr int kAV = RT / kRS;
    constexpr int KST = kTKT / 16;                   /* k-steps a slice */
    static_assert(RT % kRS == 0 && MT * 16 == RT, "whole A rows a pass");
    __shared__ unsigned short sA[2 * RT * kTAP];

    /* `wave` via readfirstlane, so skipping an n-tile is a scalar branch rather than an EXEC mask. */
    const int  tid = threadIdx.x, lane = tid & (kWave - 1);
    const int  wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    const long HN = (long)hc * n, KS = HN / 16;
    const long r0 = (long)blockIdx.x * RT;
    const long ka = (long)blockIdx.y * kc;
    const long kb = (ka + kc < HN) ? ka + kc : HN;
    if (r0 >= rows || ka >= HN) return;
    const long nsl = (kb - ka) / kTKT;

    const int k8a = (tid % kKV) * 8, ar = tid / kKV;
    long arow[kAV];
#pragma unroll
    for (int i = 0; i < kAV; ++i) {
        const long r = r0 + ar + i * kRS;
        arow[i] = r < rows ? r : rows - 1;
    }
    uint4 pa[kAV];
    float psc[kAV];
    float4 pw0, pw1;
    auto fetchA = [&](long k0) {
        const int c = (int)(k0 / n);
#pragma unroll
        for (int i = 0; i < kAV; ++i) {
            pa[i]  = *(const uint4*)(h + arow[i] * hrow + k0 + k8a);
            psc[i] = scalein[arow[i] * kHcMax + c];
        }
        pw0 = *(const float4*)(w + k0 + k8a);
        pw1 = *(const float4*)(w + k0 + k8a + 4);
    };
    auto stageA = [&](unsigned short* dst) {
        const float pw[8] = { pw0.x, pw0.y, pw0.z, pw0.w, pw1.x, pw1.y, pw1.z, pw1.w };
#pragma unroll
        for (int i = 0; i < kAV; ++i) {
            float f8v[8];
            bf8_f(pa[i], f8v);
#pragma unroll
            for (int e = 0; e < 8; ++e) f8v[e] = f8v[e] * psc[i] * (pw[e] + wadd);
            *(uint4*)(dst + (ar + i * kRS) * kTAP + k8a) = f2bf8(f8v);
        }
    };

    /* This lane's fragment stream for each of the wave's n-tiles, from the chunk's first k-step. */
    bool live[NW];
    const uint4* bp[NW];
#pragma unroll
    for (int i = 0; i < NW; ++i) {
        const long nt = wave + i * kWaves;
        live[i] = nt < ntt;
        bp[i] = plane + ((live[i] ? nt : 0) * KS + ka / 16) * kWave + lane;
    }
    uint4 rb[KST][NW];
#pragma unroll
    for (int s = 0; s < KST; ++s)
#pragma unroll
        for (int i = 0; i < NW; ++i)
            rb[s][i] = live[i] ? bp[i][(long)s * kWave] : make_uint4(0u, 0u, 0u, 0u);

    v8f acc[MT][NW];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int i = 0; i < NW; ++i) acc[m][i] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    /* No branch on the slice in the loop body: the last slice prefetches itself again into the
     * unread tile, costing one redundant slice of loads per call but keeping every wait count
     * straight-line. */
    fetchA(ka);
    stageA(sA);
    lds_barrier();
    for (long t = 0; t < nsl; ++t) {
        const long tn = (t + 1 < nsl) ? t + 1 : t;
        const unsigned short* const cur = sA + (t & 1) * (RT * kTAP);
        fetchA(ka + tn * kTKT);
#pragma unroll
        for (int s = 0; s < KST; ++s) {
            v8bf af[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) af[m] = frag(cur, kTAP, m * 16, s * 16, lane);
#pragma unroll
            for (int i = 0; i < NW; ++i) {
                if (!live[i]) continue;
                union { uint4 q; v8bf f; } bu;
                bu.q = rb[s][i];
#pragma unroll
                for (int m = 0; m < MT; ++m) acc[m][i] = mma(af[m], bu.f, acc[m][i]);
                rb[s][i] = bp[i][(tn * KST + s) * kWave];
            }
        }
        stageA(sA + ((t + 1) & 1) * (RT * kTAP));
        lds_barrier();
    }

    const float inv_hc = 1.0f / (float)hc;
    const int   e0 = 8 * (lane >> 4), nn = lane & 15;
#pragma unroll
    for (int i = 0; i < NW; ++i) {
        if (!live[i]) continue;
        const long col = (long)(wave + i * kWaves) * 16 + nn;
        if (col >= ncol) continue;
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const long r = r0 + m * 16 + e0 + e;
                if (r >= rows) continue;
                const float v = acc[m][i][e];
                if (part)          part[((long)blockIdx.y * rows + r) * ncol + col] = v;
                else if (col < lr) dout[r * lr + col] = f2bf(siluf_(v * inv_hc));
                else               inj[r * irow + (col - lr)] = f2bf(2.0f * sigmoidf_(v * inv_hc));
            }
    }
}

/* Balanced PF2 down kernel for lr=256 (16 down n-tiles + optional 17th inject tile):
 * All 8 waves own exactly 2 down n-tiles (NW=2) across MT=4 m-tiles (RT=64) or MT=2 (RT=32),
 * and waves 0..MT-1 each own 1 m-tile of the 17th inject tile (68 tiles -> 9 vs 8 per wave at
 * RT=64 instead of 12 vs 8, cutting wave-0 stall from 50% to 12.5% and shrinking VGPRs so 2 WGs/CU
 * can reside). Bit-identical to hc_down_pf2_kernel. */
template <int RT>
__global__ __launch_bounds__(kThreads)
void hc_down_pf2_bal_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                            const uint4* __restrict__ plane, const float* __restrict__ scalein,
                            unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                            float* __restrict__ part,
                            long rows, long n, int hc, long lr, long ncol, long ntt, long hrow,
                            long irow, long kc, float wadd) {
    constexpr int MT = RT / 16, NW = 2;
    constexpr int kKV = kTKT / 8;
    constexpr int kRS = kThreads / kKV;
    constexpr int kAV = RT / kRS;
    constexpr int KST = kTKT / 16;
    static_assert(RT % kRS == 0 && MT * 16 == RT && MT <= kWaves, "balanced PF2 down geometry");
    __shared__ unsigned short sA[2 * RT * kTAP];

    const int  tid  = threadIdx.x, lane = tid & (kWave - 1);
    const int  wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    const long HN = (long)hc * n, KS = HN / 16;
    const long r0 = (long)blockIdx.x * RT;
    const long ka = (long)blockIdx.y * kc;
    const long kb = (ka + kc < HN) ? ka + kc : HN;
    if (r0 >= rows || ka >= HN) return;
    const long nsl = (kb - ka) / kTKT;

    const int k8a = (tid % kKV) * 8, ar = tid / kKV;
    long arow[kAV];
#pragma unroll
    for (int i = 0; i < kAV; ++i) {
        const long r = r0 + ar + i * kRS;
        arow[i] = r < rows ? r : rows - 1;
    }
    uint4 pa[kAV];
    float psc[kAV];
    float4 pw0, pw1;
    auto fetchA = [&](long k0) {
        const int c = (int)(k0 / n);
#pragma unroll
        for (int i = 0; i < kAV; ++i) {
            pa[i]  = *(const uint4*)(h + arow[i] * hrow + k0 + k8a);
            psc[i] = scalein[arow[i] * kHcMax + c];
        }
        pw0 = *(const float4*)(w + k0 + k8a);
        pw1 = *(const float4*)(w + k0 + k8a + 4);
    };
    auto stageA = [&](unsigned short* dst) {
        const float pw[8] = { pw0.x, pw0.y, pw0.z, pw0.w, pw1.x, pw1.y, pw1.z, pw1.w };
#pragma unroll
        for (int i = 0; i < kAV; ++i) {
            float f8v[8];
            bf8_f(pa[i], f8v);
#pragma unroll
            for (int e = 0; e < 8; ++e) f8v[e] = f8v[e] * psc[i] * (pw[e] + wadd);
            *(uint4*)(dst + (ar + i * kRS) * kTAP + k8a) = f2bf8(f8v);
        }
    };

    const uint4* bp[NW];
#pragma unroll
    for (int i = 0; i < NW; ++i)
        bp[i] = plane + ((long)(wave + i * kWaves) * KS + ka / 16) * kWave + lane;

    const bool has_inj = (ntt == 17) && (wave < MT);
    const uint4* const bp_inj = has_inj ? (plane + (16L * KS + ka / 16) * kWave + lane) : nullptr;

    uint4 rb[KST][NW];
    uint4 rb_inj[KST];
#pragma unroll
    for (int s = 0; s < KST; ++s) {
#pragma unroll
        for (int i = 0; i < NW; ++i) rb[s][i] = bp[i][(long)s * kWave];
        rb_inj[s] = has_inj ? bp_inj[(long)s * kWave] : make_uint4(0u, 0u, 0u, 0u);
    }

    v8f acc[MT][NW];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int i = 0; i < NW; ++i) acc[m][i] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f acc_inj = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    fetchA(ka);
    stageA(sA);
    lds_barrier();
    for (long t = 0; t < nsl; ++t) {
        const long tn = (t + 1 < nsl) ? t + 1 : t;
        const unsigned short* const cur = sA + (t & 1) * (RT * kTAP);
        fetchA(ka + tn * kTKT);
#pragma unroll
        for (int s = 0; s < KST; ++s) {
            v8bf af[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) af[m] = frag(cur, kTAP, m * 16, s * 16, lane);
#pragma unroll
            for (int i = 0; i < NW; ++i) {
                union { uint4 q; v8bf f; } bu;
                bu.q = rb[s][i];
#pragma unroll
                for (int m = 0; m < MT; ++m) acc[m][i] = mma(af[m], bu.f, acc[m][i]);
                rb[s][i] = bp[i][(tn * KST + s) * kWave];
            }
            if (has_inj) {
                union { uint4 q; v8bf f; } bi;
                bi.q = rb_inj[s];
                acc_inj = mma(af[wave], bi.f, acc_inj);
                rb_inj[s] = bp_inj[(tn * KST + s) * kWave];
            }
        }
        stageA(sA + ((t + 1) & 1) * (RT * kTAP));
        lds_barrier();
    }

    const float inv_hc = 1.0f / (float)hc;
    const int   e0 = 8 * (lane >> 4), nn = lane & 15;
#pragma unroll
    for (int i = 0; i < NW; ++i) {
        const long col = (long)(wave + i * kWaves) * 16 + nn;
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const long r = r0 + m * 16 + e0 + e;
                if (r >= rows) continue;
                const float v = acc[m][i][e];
                if (part) part[((long)blockIdx.y * rows + r) * ncol + col] = v;
                else      dout[r * lr + col] = f2bf(siluf_(v * inv_hc));
            }
    }
    if (has_inj) {
        const long col = 256L + nn;
        if (col < ncol) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const long r = r0 + wave * 16 + e0 + e;
                if (r >= rows) continue;
                const float v = acc_inj[e];
                if (part) part[((long)blockIdx.y * rows + r) * ncol + col] = v;
                else      inj[r * irow + (col - lr)] = f2bf(2.0f * sigmoidf_(v * inv_hc));
            }
        }
    }
}

/* ==================================================== hc_read, the PF2 form's up product, two a CU
 *
 * hc_up_mix_wide_kernel at 256 rows holds 39 KiB of LDS (the 64-wide K slice of 256 rows of `d`,
 * the weight tile, and behind the product the tile's N, 32 KiB): one workgroup a CU, so eight
 * waves on two SIMDs, and a quarter of the launch's time is waves waiting with nothing else
 * resident to run. Its epilogue is a third of its arithmetic, half of that the IEEE division of
 * the sigmoid (ten instructions an element where the rest of the sigmoid is three).
 *
 * This kernel is the same product and mix in 27 KiB, so two workgroups a CU:
 *
 *   K is staged 32 wide (ten slices at lowrank 320, two k-steps each), the row pitch 36 shorts.
 *   N never goes through LDS. A lane's share of it is one channel of eight rows a (m-tile,
 *   stream): eight lanes each load eight channels of one row and global_load_tr_b128 transposes,
 *   so every lane holds its channel of the eight rows in one register pair. Only the rows' norm
 *   scales are staged (4 KiB).
 *   The sigmoid's quotient is v_rcp_f32 where that is enough: for d below 2^120 the reciprocal is
 *   within one unit in the last place of 1 / d, so its bf16 can differ from the quotient's only
 *   when its low sixteen bits are 0x7fff or 0x8000, one step from the rounding tie. A wave any of
 *   whose lanes is there divides instead (a few in a thousand times), and so does one that holds a
 *   d of 2^120 or more or a NaN: v_rcp_f32 flushes a subnormal reciprocal to zero where the
 *   division keeps it. r4d_hc_rcp_check tries every float from 1 to infinity against the
 *   division.
 *
 * Same bytes as hc_up_mix_wide_kernel: every accumulator sees the same fragments in the same
 * order (frag() reads the same elements at either pitch, and a slice boundary is between two
 * k-steps), N is (h * scale) * (w + wadd) rounded once as the staging rounds it, the sigmoid's
 * bf16 is the quotient's, and the sum over the streams ascends. r4d_selftest compares the forms. */
constexpr int kPf3KT = 32;                       // K staged a pass
constexpr int kPf3AP = kPf3KT + 4;               // LDS row pitch in shorts: sixteen lanes, sixteen bank pairs

/* kRcpTop and rcp_tie_dist are defined near sigmoidf_ at the top of this file. */

template <int HC>
__global__ __launch_bounds__(kThreads)
void hc_up_mix_pf3_kernel(const unsigned short* __restrict__ up,
                          const unsigned short* __restrict__ dbuf,
                          const unsigned short* __restrict__ h, const float* __restrict__ w,
                          const float* __restrict__ scalein,
                          unsigned short* __restrict__ x,
                          long rows, long n, long lr, long hrow, long xrow, float wadd) {
    constexpr int RT = kPf2UpRT, CH = kWideCH, NT = HC * CH;
    constexpr int MW = RT / 16 / kWaves;                        /* m-tiles a wave */
    constexpr int KT = kPf3KT, AP = kPf3AP;
    constexpr int kKV = KT / 8;                                 /* 16-byte vectors a staged row */
    constexpr int kRS = kThreads / kKV;                         /* rows between a thread's rows */
    constexpr int kAV = RT / kRS, kBV = NT / kRS;
    static_assert(MW >= 1 && MW * 16 * kWaves == RT && RT % kRS == 0 && NT % kRS == 0 &&
                  HC == 4 && RT == kThreads && CH == 16,
                  "the waves cover the rows, every thread stages whole vectors and one row's scales");
    __shared__ unsigned short sA[RT * AP];
    __shared__ unsigned short sB[NT * AP];
    __shared__ float          sS[RT * HC];

    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long r0 = (long)blockIdx.y * RT;
    const long i0 = (long)blockIdx.x * CH;
    if (r0 >= rows) return;
    const int k8a = (tid % kKV) * 8, tr = tid / kKV;
    const int half = lane >> 4, cg = (lane >> 3) & 1, vj = lane & 7, nn = lane & 15;

    /* The rows' scales, a row a thread. */
    {
        const long r = r0 + tid < rows ? r0 + tid : rows - 1;
        *(uint4*)(sS + tid * HC) = *(const uint4*)(scalein + r * kHcMax);
    }
    /* This lane's channel of the mix's `h`, eight rows a (m-tile, stream), issued before the K
     * loop like the wide kernel's so the latency hides under the product; and the channel's norm
     * weights. */
    r4d_u32x4 pn[MW * HC];
    float wv[HC];
#pragma unroll
    for (int mi = 0; mi < MW; ++mi) {
        long r = r0 + (wave * MW + mi) * 16 + 8 * half + vj;
        if (r >= rows) r = rows - 1;
#pragma unroll
        for (int c = 0; c < HC; ++c)
            pn[mi * HC + c] = __builtin_bit_cast(
                r4d_u32x4, load_tr_b128(h + r * hrow + (long)c * n + i0 + 8 * cg));
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) wv[c] = w[(long)c * n + i0 + nn] + wadd;

    uint4 pa[kAV], pb[kBV];
    auto fetch = [&](long k0) {
        const long k = k0 + k8a;
        const bool in = k + 8 <= lr;
#pragma unroll
        for (int i = 0; i < kAV; ++i) {
            long r = r0 + tr + i * kRS; if (r >= rows) r = rows - 1;
            pa[i] = in ? *(const uint4*)(dbuf + r * lr + k) : make_uint4(0u, 0u, 0u, 0u);
        }
        /* Tile row tt is sub-stream tt / CH of channel i0 + tt % CH. */
#pragma unroll
        for (int i = 0; i < kBV; ++i) {
            const int  tt = tr + i * kRS;
            const long j  = (long)(tt / CH) * n + i0 + tt % CH;
            pb[i] = in ? *(const uint4*)(up + j * lr + k) : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    v8f acc[MW * HC];
#pragma unroll
    for (int c = 0; c < MW * HC; ++c) acc[c] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    fetch(0);
    for (long k0 = 0; k0 < lr; k0 += KT) {
        lds_barrier();
#pragma unroll
        for (int i = 0; i < kAV; ++i) *(uint4*)(sA + (tr + i * kRS) * AP + k8a) = pa[i];
#pragma unroll
        for (int i = 0; i < kBV; ++i) *(uint4*)(sB + (tr + i * kRS) * AP + k8a) = pb[i];
        lds_barrier();
        if (k0 + KT < lr) fetch(k0 + KT);
#pragma unroll
        for (int ks = 0; ks < KT / 16; ++ks) {
            v8bf af[MW];
#pragma unroll
            for (int mi = 0; mi < MW; ++mi)
                af[mi] = frag(sA, AP, (wave * MW + mi) * 16, ks * 16, lane);
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const v8bf bf = frag(sB, AP, c * 16, ks * 16, lane);
#pragma unroll
                for (int mi = 0; mi < MW; ++mi)
                    acc[mi * HC + c] = mma(af[mi], bf, acc[mi * HC + c]);
            }
        }
    }

    const float inv_hc = 1.0f / (float)HC;
#pragma unroll
    for (int mi = 0; mi < MW; ++mi) {
        const int rl0 = (wave * MW + mi) * 16 + 8 * half;
        unsigned short ns[HC][8];
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const r4d_u32x4 v = pn[mi * HC + c];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                ns[c][2 * q]     = (unsigned short)(v[q] & 0xffffu);
                ns[c][2 * q + 1] = (unsigned short)(v[q] >> 16);
            }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int  rl = rl0 + e;
            const long r  = r0 + rl;
            float d[HC], q[HC];
            unsigned tie = 0xffffu;
            float dsum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                d[c] = 1.0f + __expf(-acc[mi * HC + c][e]);
                q[c] = __builtin_amdgcn_rcpf(d[c]);
                const unsigned t = rcp_tie_dist(q[c]);
                tie = t < tie ? t : tie;
                dsum += d[c];
            }
            /* One step from a rounding tie, or a d whose reciprocal is not within a unit of the
             * quotient (2^120 and up, a NaN; every d is at least 1, so the sum of the four catches
             * each): the quotient itself. */
            if (__builtin_amdgcn_ballot_w32(tie < 3u || !(dsum < kRcpTop))) {
#pragma unroll
                for (int c = 0; c < HC; ++c) q[c] = 1.0f / d[c];
            }
            float a = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const float nv = bf2f(f2bf(bf2f(ns[c][e]) * sS[rl * HC + c] * wv[c]));
                a += bf2f(f2bf(q[c])) * nv;
            }
            if (r < rows) x[r * xrow + i0 + nn] = f2bf(a * inv_hc);
        }
    }
}

/* ==================================================== hc_read, PF4 fused up-mix + quant/rot
 *
 * A workgroup owns RT=32 rows x CH=128 channels (one full FWHT-128 scale group), 8 waves:
 *   - Wave w owns 16 channels (i0 + 16*w .. +15) across all 32 rows (2 m-tiles x 4 streams = 8
 *     accumulators), streaming mix_up directly from the fragment-order `uplane` into registers
 *     (ZERO sB LDS, 8x fewer dbuf reads, ~162 VGPRs -> 2 WGs/CU, `h` preloaded before K loop).
 *   - `dbuf` is double-buffered in sA[2][32 * 36] with one lds_barrier() per 32-K slice.
 *   - Epilogue writes `x` into shared sX[32 * 128] (reusing sA's LDS), then all 8 waves store
 *     `x` coalesced as uint2 and quantise/FWHT-128 4 rows each directly from LDS.
 * Bit-identical to hc_up_mix_pf3_kernel + hc_quant_rows_kernel. */
template <bool I8>
__global__ __launch_bounds__(kThreads)
void hc_up_mix_pf4_kernel(const uint4* __restrict__ uplane,
                          const unsigned short* __restrict__ dbuf,
                          const unsigned short* __restrict__ h, const float* __restrict__ w,
                          const float* __restrict__ scalein,
                          unsigned short* __restrict__ x,
                          unsigned char* __restrict__ q, float* __restrict__ qs,
                          unsigned char* __restrict__ rq, float* __restrict__ rqs,
                          long rows, long n, long lr, long hrow, long xrow,
                          long qrow, long srow, long rqrow, long rsrow, float wadd) {
    constexpr int HC = 4, RT = 32, MW = 2, KT = kPf3KT, AP = kPf3AP, kXStride = kUpTB + 4;
    __shared__ union {
        unsigned short sA[2][RT * AP];
        unsigned short sX[RT * kXStride];
    } u_s;
    __shared__ float sS[RT * HC];

    const int  tid  = threadIdx.x, lane = tid & (kWave - 1);
    const int  wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    const long r0   = (long)blockIdx.y * RT;
    const long g    = (long)blockIdx.x;
    const long i0   = g * kUpTB;
    const long ic0  = i0 + (long)wave * 16;
    if (r0 >= rows) return;

    const int half = lane >> 4, cg = (lane >> 3) & 1, vj = lane & 7, nn = lane & 15;
    if (tid < RT) {
        const long rs = r0 + tid < rows ? r0 + tid : rows - 1;
        *(uint4*)(sS + tid * HC) = *(const uint4*)(scalein + rs * kHcMax);
    }

    /* Preload this lane's channel of `h` across 32 rows x 4 streams before the K loop. */
    r4d_u32x4 pn[MW * HC];
    float wv[HC];
#pragma unroll
    for (int mi = 0; mi < MW; ++mi) {
        long r = r0 + mi * 16 + 8 * half + vj;
        if (r >= rows) r = rows - 1;
#pragma unroll
        for (int c = 0; c < HC; ++c)
            pn[mi * HC + c] = __builtin_bit_cast(
                r4d_u32x4, load_tr_b128(h + r * hrow + (long)c * n + ic0 + 8 * cg));
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) wv[c] = w[(long)c * n + ic0 + nn] + wadd;

    /* Fragment-order mix_up pointers for this wave's 16 channels across 4 streams. */
    const long KSU = lr / 16;
    const long chb = ic0 / 16;
    const uint4* up_w[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) up_w[c] = uplane + ((chb * HC + c) * KSU) * kWave + lane;

    uint4 rb[2][HC];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int c = 0; c < HC; ++c) rb[ks][c] = up_w[c][ks * kWave];

    /* dbuf staging: 32 rows x 32 shorts = 128 uint4 vectors (tid < 128 loads 1 vector each). */
    const bool a_ld_en = (tid < 128);
    const int  tr = tid >> 2, k8a = (tid & 3) * 8;
    const long r_a = (r0 + tr < rows) ? (r0 + tr) : (rows - 1);
    uint4 pa = a_ld_en ? *(const uint4*)(dbuf + r_a * lr + k8a) : make_uint4(0u, 0u, 0u, 0u);

    v8f acc[MW * HC];
#pragma unroll
    for (int c = 0; c < MW * HC; ++c) acc[c] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const long nsl = lr / KT;
    for (long t = 0; t < nsl; ++t) {
        const int  cur_b = (int)(t & 1);
        const long tn    = (t + 1 < nsl) ? (t + 1) : t;
        if (a_ld_en) *(uint4*)(u_s.sA[cur_b] + tr * AP + k8a) = pa;
        lds_barrier();
        if (a_ld_en) pa = *(const uint4*)(dbuf + r_a * lr + tn * KT + k8a);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const v8bf af0 = frag(u_s.sA[cur_b], AP, 0,  ks * 16, lane);
            const v8bf af1 = frag(u_s.sA[cur_b], AP, 16, ks * 16, lane);
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                union { uint4 q; v8bf f; } bu;
                bu.q = rb[ks][c];
                acc[0 * HC + c] = mma(af0, bu.f, acc[0 * HC + c]);
                acc[1 * HC + c] = mma(af1, bu.f, acc[1 * HC + c]);
                rb[ks][c] = up_w[c][(tn * 2 + ks) * kWave];
            }
        }
    }

    lds_barrier();   /* all waves finished reading u_s.sA before reusing LDS as u_s.sX */

    const float inv_hc = 1.0f / (float)HC;
#pragma unroll
    for (int mi = 0; mi < MW; ++mi) {
        const int rl0 = mi * 16 + 8 * half;
        unsigned short ns[HC][8];
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const r4d_u32x4 v = pn[mi * HC + c];
#pragma unroll
            for (int qe = 0; qe < 4; ++qe) {
                ns[c][2 * qe]     = (unsigned short)(v[qe] & 0xffffu);
                ns[c][2 * qe + 1] = (unsigned short)(v[qe] >> 16);
            }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int  rl = rl0 + e;
            float d[HC], qv[HC];
            unsigned tie = 0xffffu;
            float dsum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                d[c]  = 1.0f + __expf(-acc[mi * HC + c][e]);
                qv[c] = __builtin_amdgcn_rcpf(d[c]);
                const unsigned td = rcp_tie_dist(qv[c]);
                tie = td < tie ? td : tie;
                dsum += d[c];
            }
            if (__builtin_amdgcn_ballot_w32(tie < 3u || !(dsum < kRcpTop))) {
#pragma unroll
                for (int c = 0; c < HC; ++c) qv[c] = 1.0f / d[c];
            }
            const float4 sc4 = *(const float4*)(sS + rl * HC);
            const float scv[4] = { sc4.x, sc4.y, sc4.z, sc4.w };
            float a = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const float nv = bf2f(f2bf(bf2f(ns[c][e]) * scv[c] * wv[c]));
                a += bf2f(f2bf(qv[c])) * nv;
            }
            u_s.sX[rl * kXStride + wave * 16 + nn] = f2bf(a * inv_hc);
        }
    }
    lds_barrier();

    /* Coalesced uint2 x store + fused quantisation & FWHT-128 directly from LDS (4 rows/wave). */
#pragma unroll
    for (int rk = 0; rk < 4; ++rk) {
        const int  rl = wave + rk * kWaves;
        const long r  = r0 + rl;
        if (r >= rows) continue;
        const uint2 raw = *(const uint2*)(u_s.sX + rl * kXStride + lane * 4);
        *(uint2*)(x + r * xrow + i0 + lane * 4) = raw;
        const unsigned short* xs = reinterpret_cast<const unsigned short*>(&raw);
        float v[4], t[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) { v[j] = bf2f(xs[j]); t[j] = v[j]; }
        if (q) {
            float m = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
            m = r4d_wave_max(m);
            const float sc  = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
            const float inv = 1.0f / sc;
            if (lane == 0) qs[r * srow + g] = sc;
            const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
            *(unsigned*)(q + r * qrow + i0 + lane * 4) = (unsigned)pk;
        }
        if (rq) hc_rot_group<I8>(t, lane, rq + r * rqrow + i0, rqs + r * rsrow + g);
    }
}

/* Every float d in [lo, hi] (bit patterns, so 0x3f800000 to 0x7f800000 is 1 to infinity, and
 * past that the NaNs): whether the bf16 the PF3 epilogue takes for 1 / d -- v_rcp_f32's, or the
 * quotient's where rcp_tie_dist says a unit in the last place could move it -- is the quotient's.
 * Counts the ones that are not in bad[0], and in bad[1] the reciprocals the rule keeps that lie
 * more than one unit from the quotient (none, if the rule's premise holds). */
__global__ __launch_bounds__(kThreads)
void hc_rcp_check_kernel(unsigned lo, unsigned hi, unsigned* bad) {
    const unsigned long long span = (unsigned long long)hi - lo + 1ull;
    const unsigned long long step = (unsigned long long)gridDim.x * kThreads;
    unsigned miss = 0, far = 0;
    for (unsigned long long i = (unsigned long long)blockIdx.x * kThreads + threadIdx.x; i < span;
         i += step) {
        const float d = __uint_as_float(lo + (unsigned)i);
        const float r = __builtin_amdgcn_rcpf(d), qe = 1.0f / d;
        const bool div = rcp_tie_dist(r) < 3u || !(d < kRcpTop);
        const float t = div ? qe : r;
        miss += f2bf(t) != f2bf(qe);
        const unsigned rb = __float_as_uint(r), qb = __float_as_uint(qe);
        far += !div && (rb > qb ? rb - qb : qb - rb) > 1u;
    }
    if (miss) atomicAdd(bad, miss);
    if (far)  atomicAdd(bad + 1, far);
}

/* K per down-product workgroup: enough z-blocks that lr/kTNT * z covers the part, rounded to whole
 * kTKT slices so a slice never straddles a sub-stream. Returns HN when one block covers K (the
 * prefill form, un-split epilogue). */

/* ==================================================== mtp_enter, tiled
 *
 * The per-row form reads both square matrices (26.2 MB) once per row, 210 MB per call at eight
 * concurrent sequences. As for the gated residual, the fix is a tiled GEMM.
 *
 * It is two products sharing one accumulator. With output rows (r, k), one per sub-stream of each
 * token,
 *
 *     x[(r,k)][i] = nh[(r,k)] . fc_h[i]  +  ne[r] . fc_e[i]
 *
 * is C[R, n] over K = n with R = rows*hc; the second term's A operand `ne[r]` repeats for a token's
 * hc rows. The fc_e product is computed hc times, using otherwise idle WMMA slots, so each weight
 * is read once.
 *
 * Norm scales are recomputed per block, since the op has no scratch hook: `h` and `e` (25 KiB per
 * row) stay in cache against 655 KiB of weight per block. The reduction order differs from the
 * per-row kernel's, so scales can differ in the last bit; acceptable for a draft head. */
/* The column tile follows the row tile. There is no K-split (the two products share an
 * accumulator, and a split would need a reduce launch and scratch), so the grid is n / NT
 * workgroups per row tile, each summing squares for every row of its tile first. Narrow tiles add
 * workgroups for the weight stream but repeat that prologue. At n = 2560, us per call:
 *
 *     columns   M=2   M=4   M=8   M=16   M=32
 *       16       68    70    72    124    280
 *       32       48    50    55     92    303
 *       64       60    63    69    103    189
 *
 * so 32 up to the 64-row tile and 64 at the 128-row one. The choice does not change any output. */
constexpr int kMtpTNTNarrow = 32, kMtpTNTWide = 64;
/* At a draft round's heights the E4M3 form is bound by its chain of K passes, not by bytes or
 * arithmetic (13.1 MB in ~50 us with most of the card idle): a workgroup walks K = n in passes of
 * kTKT, two barriers each, and a 32-row tile stages and multiplies 32 rows for the four to
 * sixteen a draft round has. So up to 16 output rows the tile is 16 rows, and up to 32 rows each
 * pass takes kMtpKTShort of K over kMtpTNTShort columns: half the passes on half the workgroups.
 * Cold, us a call at M = 1 / 4 / 6 / 8 tokens: 51.2 / 51.7 / 52.8 / 54.3 -> 40.0 / 40.6 / 48.0 /
 * 48.3. 256 of K a pass is slower (52.8 at M = 1: its 50 KiB of LDS leaves a workgroup a CU), and
 * the 64-row tile keeps kTKT (128 there: 85 against 70). The two products share an accumulator
 * and alternate by pass, so a longer pass changes where their partial sums meet: an output can
 * differ in its last bit from the kTKT form's, as the forms already differ from each other. */
constexpr int kMtpTNTShort = 64, kMtpKTShort = 128;

#define MTP_ENTER_TILED_PARAMS                                                                  \
    const unsigned short* __restrict__ h, const unsigned short* __restrict__ e,                 \
    const float* __restrict__ wh, const float* __restrict__ we,                                 \
    const void* __restrict__ fchv, const void* __restrict__ fcev, long fld,                     \
    unsigned short* __restrict__ x, long rows, long n, int hc, int flat, float eps,             \
    float wadd, long hrow, long erow, long xrow
template <int RT, int NT, bool F8, int KT = kTKT>
__device__ __forceinline__ void mtp_enter_tiled_body(MTP_ENTER_TILED_PARAMS) {
    constexpr int AP = KT + 4;      /* LDS row pitch in shorts, as kTAP */
    __shared__ unsigned short sAh[RT * AP];
    __shared__ unsigned short sAe[RT * AP];
    __shared__ unsigned short sBh[NT * AP];
    __shared__ unsigned short sBe[NT * AP];
    __shared__ float s_rs[RT];                 /* one per OUTPUT row (r,k) */
    __shared__ float s_re[RT];                 /* ne's scale, replicated per output row */
    __shared__ float s_et[RT + 1];             /* ne's scale, one per token of the tile */

    constexpr int MT = RT / 16, NT16 = NT / 16;
    constexpr int WM = (MT < kWaves) ? MT : kWaves, WN = kWaves / WM;
    constexpr int AM = (MT + WM - 1) / WM, AN = (NT16 + WN - 1) / WN;

    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long R    = rows * hc;
    const long r0   = (long)blockIdx.y * RT;
    const long j0   = (long)blockIdx.x * NT;
    if (r0 >= R || j0 >= n) return;

    /* ---- the scales, one output row per wave. `flat` sums the whole wide row (the same partials
     * added together).
     *
     * The sums of squares are latency chains (80 dependent loads per lane per row) and unhidden
     * they dominated (~170 us per call against ~50 for the weight stream). So a wave keeps loads in
     * flight: kSsRows rows at a time, kSsPre of each row's loads issued before the first is summed.
     * The embedding's scale is per token, since a token's hc output rows share `e`.
     *
     * Bit-identical: each row is summed by one wave, lane j = lane, lane + 32, ... ascending. */
    constexpr int kSsPre = 8, kSsRows = 4;
    auto sumsq = [&](const unsigned short* const* p, int nr, long len, float* out) {
        float acc[kSsRows];
#pragma unroll
        for (int k = 0; k < kSsRows; ++k) acc[k] = 0.0f;
        long j = lane;
        for (; j + (long)(kSsPre - 1) * kWave < len; j += (long)kSsPre * kWave) {
            uint32_t v[kSsRows][kSsPre];
#pragma unroll
            for (int k = 0; k < kSsRows; ++k)
                if (k < nr) {
#pragma unroll
                    for (int q = 0; q < kSsPre; ++q) v[k][q] = bfw(p[k] + j + (long)q * kWave);
                }
#pragma unroll
            for (int k = 0; k < kSsRows; ++k)
                if (k < nr) {
#pragma unroll
                    for (int q = 0; q < kSsPre; ++q) { const float f = bfw_f(v[k][q]); acc[k] += f * f; }
                }
        }
        for (; j < len; j += kWave)
#pragma unroll
            for (int k = 0; k < kSsRows; ++k)
                if (k < nr) { const float f = bf2f(p[k][j]); acc[k] += f * f; }
#pragma unroll
        for (int k = 0; k < kSsRows; ++k)
            if (k < nr) out[k] = wave_sum(acc[k]);
    };
    const long hlen = flat ? (long)hc * n : n;
    for (int rb = wave; rb < RT; rb += kWaves * kSsRows) {
        const unsigned short* p[kSsRows];
        int nr = 0;
        for (int rr = rb; rr < RT && nr < kSsRows; rr += kWaves, ++nr) {
            const long Ri = r0 + rr;
            const long rt = (Ri < R) ? Ri / hc : rows - 1, kt = (Ri < R) ? Ri % hc : 0;
            p[nr] = h + rt * hrow + (flat ? 0 : kt * n);
        }
        float ss[kSsRows];
        sumsq(p, nr, hlen, ss);
        if (lane == 0)
            for (int k = 0; k < nr; ++k)
                s_rs[rb + k * kWaves] = __frsqrt_rn(ss[k] / (float)hlen + eps);
    }
    /* The tile's tokens [t0, t1]: those of its real rows; padding rows past R use `rows - 1`, the
     * last real row's token. */
    const long t0 = r0 / hc;
    const long t1 = ((r0 + RT < R) ? (r0 + RT - 1) : (R - 1)) / hc;
    for (long tb = t0 + wave; tb <= t1; tb += kWaves * kSsRows) {
        const unsigned short* p[kSsRows];
        int nr = 0;
        for (long tt = tb; tt <= t1 && nr < kSsRows; tt += kWaves, ++nr) p[nr] = e + tt * erow;
        float ss[kSsRows];
        sumsq(p, nr, n, ss);
        if (lane == 0)
            for (int k = 0; k < nr; ++k)
                s_et[tb - t0 + k * kWaves] = __frsqrt_rn(ss[k] / (float)n + eps);
    }
    __syncthreads();
    for (int rr = tid; rr < RT; rr += kThreads) {
        const long Ri = r0 + rr;
        s_re[rr] = s_et[((Ri < R) ? Ri / hc : rows - 1) - t0];
    }
    __syncthreads();

    v8f acc[AM][AN];
#pragma unroll
    for (int im = 0; im < AM; ++im)
#pragma unroll
        for (int in = 0; in < AN; ++in) acc[im][in] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    /* The next K slice is loaded into registers while this one computes; otherwise each of the
     * n / KT slices exposes a full global latency, with few workgroups per CU at decode. A
     * thread's share of slice k + 1 (raw `h`, `e` and norm-weight values for its A items, weight
     * rows for its B items) is issued after slice k is written to LDS and awaited at the next
     * write; the loop's barriers order LDS only (hc_lds_barrier), so those loads stay in flight
     * across them. Values are unchanged. */
    constexpr int kAI = (RT * (KT / 8) + kThreads - 1) / kThreads;
    constexpr int kBI = (NT * (KT / 8) + kThreads - 1) / kThreads;
    struct APre { uint4 h, e; float4 wh0, wh1, we0, we1; };
    APre ap[kAI];
    /* A weight item is eight bf16 of a row, or at E4M3 its eight codes and their group's scale. */
    struct BPre16 { uint4 v; };
    struct BPre8  { uint2 c; float s; };
    using BPre = typename std::conditional<F8, BPre8, BPre16>::type;
    BPre bph[kBI], bpe[kBI];
    auto bload = [&](const void* base, long j, long k, BPre& o) {
        if constexpr (F8) {
            const unsigned char* row = (const unsigned char*)base + j * fld;
            o.c = *(const uint2*)(row + k);
            o.s = ((const float*)(row + n))[k / r4d_hc8::kDownGroup];
        } else {
            o.v = *(const uint4*)((const unsigned short*)base + j * n + k);
        }
    };
    auto bval = [&](const BPre& o) -> uint4 {
        if constexpr (F8) {
            float f[8];
            e4m3x8(o.c.x, o.c.y, f);
#pragma unroll
            for (int q = 0; q < 8; ++q) f[q] = f[q] * o.s;
            return f2bf8(f);
        } else {
            return o.v;
        }
    };
    /* An A item's rows are the same every K step: its token and sub-stream (a 64-bit division by
     * `hc`) are computed once here as element offsets. Inside the step, gfx12's compiler would
     * redo the division every slice. */
    uint32_t aoh[kAI], aoe[kAI], aow[kAI], ak8[kAI];
#pragma unroll
    for (int a = 0; a < kAI; ++a) {
        const int idx = tid + a * kThreads;
        const int rr = idx / (KT / 8), k8 = (idx % (KT / 8)) * 8;
        const long Ri = r0 + rr;
        const long rt = (Ri < R) ? Ri / hc : rows - 1, kt = (Ri < R) ? Ri % hc : 0;
        aoh[a] = (uint32_t)(rt * hrow + kt * n + k8);
        aoe[a] = (uint32_t)(rt * erow + k8);
        aow[a] = (uint32_t)(kt * n + k8);
        ak8[a] = (uint32_t)k8;
    }
    auto issue = [&](long k0) {
#pragma unroll
        for (int a = 0; a < kAI; ++a) {
            const int idx = tid + a * kThreads;
            if (idx >= RT * (KT / 8)) break;
            ap[a].h   = *(const uint4*)(h + aoh[a] + k0);
            ap[a].e   = *(const uint4*)(e + aoe[a] + k0);
            ap[a].wh0 = *(const float4*)(wh + aow[a] + k0);
            ap[a].wh1 = *(const float4*)(wh + aow[a] + k0 + 4);
            ap[a].we0 = *(const float4*)(we + ak8[a] + k0);
            ap[a].we1 = *(const float4*)(we + ak8[a] + k0 + 4);
        }
#pragma unroll
        for (int b = 0; b < kBI; ++b) {
            const int idx = tid + b * kThreads;
            if (idx >= NT * (KT / 8)) break;
            const int tt = idx / (KT / 8), k8 = (idx % (KT / 8)) * 8;
            long j = j0 + tt; if (j >= n) j = n - 1;
            bload(fchv, j, k0 + k8, bph[b]);
            bload(fcev, j, k0 + k8, bpe[b]);
        }
    };
    issue(0);

    for (long k0 = 0; k0 < n; k0 += KT) {
        hc_lds_barrier();
#pragma unroll
        for (int a = 0; a < kAI; ++a) {
            const int idx = tid + a * kThreads;
            if (idx >= RT * (KT / 8)) break;
            const int rr = idx / (KT / 8), k8 = (idx % (KT / 8)) * 8;
            const float sc = s_rs[rr], se = s_re[rr];
            const float wp[8] = { ap[a].wh0.x, ap[a].wh0.y, ap[a].wh0.z, ap[a].wh0.w,
                                  ap[a].wh1.x, ap[a].wh1.y, ap[a].wh1.z, ap[a].wh1.w };
            const float wq[8] = { ap[a].we0.x, ap[a].we0.y, ap[a].we0.z, ap[a].we0.w,
                                  ap[a].we1.x, ap[a].we1.y, ap[a].we1.z, ap[a].we1.w };
            float f8v[8];
            bf8_f(ap[a].h, f8v);
#pragma unroll
            for (int q = 0; q < 8; ++q) f8v[q] = f8v[q] * sc * (wp[q] + wadd);
            *(uint4*)(sAh + rr * AP + k8) = f2bf8(f8v);
            bf8_f(ap[a].e, f8v);
#pragma unroll
            for (int q = 0; q < 8; ++q) f8v[q] = f8v[q] * se * (wq[q] + wadd);
            *(uint4*)(sAe + rr * AP + k8) = f2bf8(f8v);
        }
#pragma unroll
        for (int b = 0; b < kBI; ++b) {
            const int idx = tid + b * kThreads;
            if (idx >= NT * (KT / 8)) break;
            const int tt = idx / (KT / 8), k8 = (idx % (KT / 8)) * 8;
            *(uint4*)(sBh + tt * AP + k8) = bval(bph[b]);
            *(uint4*)(sBe + tt * AP + k8) = bval(bpe[b]);
        }
        if (k0 + KT < n) issue(k0 + KT);
        hc_lds_barrier();
#pragma unroll
        for (int im = 0; im < AM; ++im) {
            const int mt = wave / WN + im * WM;
            if (mt >= MT) continue;
#pragma unroll
            for (int in = 0; in < AN; ++in) {
                const int nt = wave % WN + in * WN;
                if (nt >= NT16) continue;
                acc[im][in] = gemm<KT / 16>(sAh, AP, mt, sBh, AP, nt, lane, acc[im][in]);
                acc[im][in] = gemm<KT / 16>(sAe, AP, mt, sBe, AP, nt, lane, acc[im][in]);
            }
        }
    }

    const int e0 = 8 * (lane >> 4), nn = lane & 15;
#pragma unroll
    for (int im = 0; im < AM; ++im) {
        const int mt = wave / WN + im * WM;
        if (mt >= MT) continue;
#pragma unroll
        for (int in = 0; in < AN; ++in) {
            const int nt = wave % WN + in * WN;
            if (nt >= NT16) continue;
            const long j = j0 + nt * 16 + nn;
            if (j >= n) continue;
            /* The eight rows are consecutive output rows: one division for the first, then the
             * (token, sub-stream) pair is stepped. */
            const long Rq = r0 + mt * 16 + e0;
            long tq = Rq / hc, kq = Rq % hc;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                if (Rq + q < R) x[tq * xrow + kq * n + j] = f2bf(acc[im][in][q]);
                if (++kq == hc) { kq = 0; ++tq; }
            }
        }
    }
}

/* The kernel around the body, whose blocks return where their work ends: CH `r4dchain` is the
 * chained form (r4d_chain.h), taken at decode heights. */
template <int RT, int NT, bool F8, class CH, int KT = kTKT>
__global__ __launch_bounds__(kThreads)
void mtp_enter_tiled_kernel(MTP_ENTER_TILED_PARAMS) {
    if (CH::on) r4d_chain_wait_vec();
    mtp_enter_tiled_body<RT, NT, F8, KT>(h, e, wh, we, fchv, fcev, fld, x, rows, n, hc, flat, eps, wadd, hrow, erow, xrow);
    if (CH::on) r4d_chain_done();
}
#undef MTP_ENTER_TILED_PARAMS
/* ==================================================== mtp_enter from 32 tokens up
 *
 * The tiled kernel above suits a draft round's few rows; beyond that its costs grow with rows: it
 * computes the embedding term `ne[r] . fc_e[i]` once per output row, and each of its 40 column
 * blocks re-sums squares and re-stages the same A rows (6.2 ms per 2048-token chunk).
 *
 * Here the two products are separate GEMMs. Scales take one pass, a wave per row
 * (mtp_prefill_scale_kernel). The embedding term is a [rows, n] GEMM kept in f32 scratch; the
 * stream term is the [rows * hc, n] GEMM whose epilogue adds the token's embedding term before the
 * single bf16 rounding. Both use mtp_prefill_gemm_kernel: 128 x 128 tiles, eight waves of 64 x 32,
 * the next K tile in registers during compute, A normalised and weights decoded on the way to LDS.
 *
 * Bytes differ from the tiled kernel's (which accumulates both products together per K step);
 * acceptable for a draft head the trunk verifies. */
/* The form switches at 32 tokens: below, the grid is n/128 = 20 blocks and the three launches cost
 * ~100 us regardless of rows. us per call (tiled / this form), Flash-Next:
 *
 *      tokens    8        16       32        64        128       512        2048
 *              52 / 98  88 / 105  182 / 117  267 / 158  433 / 213  1540 / 627  6180 / 2430 */

/* One wave per row: rows [0, R) are the output rows (t, k) over `h` (sub-stream k of token t, or
 * the whole wide row when `flat`), rows [R, R + rows) the tokens over `e`. A lane sums j = lane,
 * lane + 32, ... in order, eight loads ahead of the adds. */
__global__ __launch_bounds__(kThreads)
void mtp_prefill_scale_kernel(const unsigned short* __restrict__ h,
                              const unsigned short* __restrict__ e,
                              float* __restrict__ rs, float* __restrict__ re,
                              long rows, long n, int hc, int flat, float eps, long hrow,
                              long erow) {
    const int  lane = threadIdx.x & (kWave - 1);
    const long row  = (long)blockIdx.x * kWaves + threadIdx.x / kWave;
    const long R    = rows * hc;
    if (row >= R + rows) return;
    const bool tok = row >= R;
    const long len = tok ? n : (flat ? (long)hc * n : n);
    const unsigned short* p = tok ? e + (row - R) * erow
                                  : h + (row / hc) * hrow + (flat ? 0 : (row % hc) * n);
    constexpr int kPre = 8;
    float acc = 0.0f;
    long j = lane;
    for (; j + (long)(kPre - 1) * kWave < len; j += (long)kPre * kWave) {
        uint32_t v[kPre];
#pragma unroll
        for (int q = 0; q < kPre; ++q) v[q] = bfw(p + j + (long)q * kWave);
#pragma unroll
        for (int q = 0; q < kPre; ++q) { const float f = bfw_f(v[q]); acc += f * f; }
    }
    for (; j < len; j += kWave) { const float f = bf2f(p[j]); acc += f * f; }
    acc = wave_sum(acc);
    if (lane == 0) {
        const float s = __frsqrt_rn(acc / (float)len + eps);
        if (tok) re[row - R] = s; else rs[row] = s;
    }
}

#define MP_BK    64                  /* K a staged tile: four WMMA k steps */
#define MP_PITCH (MP_BK + 8)         /* 144-byte LDS rows, as r4d_gemm_bf16_nt_tiled's */
#define MP_TM    4                   /* WMMA tiles a wave over M ... */
#define MP_TN    2                   /* ... and over N: 64 x 32 a wave, 128 x 128 a block */

/* C = normalise(A) @ fc^T for one of the two products. EPASS: A is `e`, one row per token, and the
 * f32 result goes to `eterm`. Otherwise A is `h` read as rows (t, k), and the result plus the
 * token's `eterm` row is rounded once into `x`. Weights are bf16 rows or, with F8, E4M3 rows with
 * f32 128-column group scales in each row's tail (r4d_hc_fp8.h), `fld` bytes apart. */
template <bool F8, bool EPASS>
__global__ __launch_bounds__(kThreads)
void mtp_prefill_gemm_kernel(const unsigned short* __restrict__ src, long srow,
                             const float* __restrict__ gain, const float* __restrict__ rscale,
                             const void* __restrict__ fcv, long fld,
                             float* __restrict__ eterm, unsigned short* __restrict__ x,
                             long rows, long n, int hc, float wadd, long xrow) {
    constexpr int BM = 2 * MP_TM * 16, BN = 4 * MP_TN * 16;
    constexpr int CPR = MP_BK / 8;                      /* 16-byte chunks a staged row */
    constexpr int AL = BM * CPR / kThreads, WL = BN * CPR / kThreads;
    static_assert(BM * CPR % kThreads == 0 && BN * CPR % kThreads == 0, "whole chunks");
    __shared__ __attribute__((aligned(16))) unsigned short sA[BM * MP_PITCH];
    __shared__ __attribute__((aligned(16))) unsigned short sW[BN * MP_PITCH];

    const int  tid = threadIdx.x, wave = tid / kWave, lane = tid & (kWave - 1);
    const int  wm = wave / 4, wn = wave % 4;
    const long Mr = EPASS ? rows : rows * (long)hc;     /* A rows of this product */
    const long m0 = (long)blockIdx.y * BM, n0 = (long)blockIdx.x * BN;

    /* A thread's staging slots: chunk c = tid + 256 i is tile row c / CPR, K offset (c % CPR) * 8.
     * Each slot's row source, gain offset and scale are fixed for the whole K loop. */
    const unsigned short* asrc[AL];
    const float* again[AL];
    float asc[AL];
    unsigned short* adst[AL];
#pragma unroll
    for (int i = 0; i < AL; ++i) {
        const int  c = tid + kThreads * i, r = c / CPR, k8 = (c % CPR) * 8;
        const long gr = m0 + r < Mr ? m0 + r : Mr - 1;
        const long t = EPASS ? gr : gr / hc, kk = EPASS ? 0 : gr % hc;
        asrc[i]  = src + t * srow + kk * n + k8;
        again[i] = gain + kk * n + k8;
        asc[i]   = rscale[gr];
        adst[i]  = sA + r * MP_PITCH + k8;
    }
    const unsigned char* wrow[WL];
    const unsigned short* wsrc[WL];
    unsigned short* wdst[WL];
    int wk8[WL];
#pragma unroll
    for (int i = 0; i < WL; ++i) {
        const int  c = tid + kThreads * i, r = c / CPR, k8 = (c % CPR) * 8;
        const long gj = n0 + r < n ? n0 + r : n - 1;
        wrow[i] = (const unsigned char*)fcv + gj * fld;
        wsrc[i] = (const unsigned short*)fcv + gj * n + k8;
        wk8[i]  = k8;
        wdst[i] = sW + r * MP_PITCH + k8;
    }

    const unsigned short* fa = sA + (wm * MP_TM * 16 + (lane & 15)) * MP_PITCH + 4 * (lane >> 4);
    const unsigned short* fw = sW + (wn * MP_TN * 16 + (lane & 15)) * MP_PITCH + 4 * (lane >> 4);

    v8f acc[MP_TM][MP_TN];
#pragma unroll
    for (int i = 0; i < MP_TM; ++i)
#pragma unroll
        for (int j = 0; j < MP_TN; ++j) acc[i][j] = (v8f)(0.f);

    /* The next K tile's raw bytes, in registers while this one computes. */
    uint4  ra[AL];
    float4 rg0[AL], rg1[AL];
    uint2  rc[WL];
    float  rsc[WL];
    r4d_u32x4 rw[WL];                               /* registers; uint4 would sit in scratch */
    auto fetch = [&](long k0) {
#pragma unroll
        for (int i = 0; i < AL; ++i) {
            ra[i]  = *(const uint4*)(asrc[i] + k0);
            rg0[i] = *(const float4*)(again[i] + k0);
            rg1[i] = *(const float4*)(again[i] + k0 + 4);
        }
#pragma unroll
        for (int i = 0; i < WL; ++i) {
            if constexpr (F8) {
                const long k = k0 + wk8[i];
                rc[i]  = *(const uint2*)(wrow[i] + k);
                rsc[i] = ((const float*)(wrow[i] + n))[k / r4d_hc8::kDownGroup];
            } else {
                rw[i] = *(const r4d_u32x4*)(wsrc[i] + k0);
            }
        }
    };
    fetch(0);

    const long nk = n / MP_BK;
    for (long kt = 0; kt < nk; ++kt) {
        __syncthreads();                                /* the previous tile's fragments are read */
#pragma unroll
        for (int i = 0; i < AL; ++i) {
            float f8v[8];
            bf8_f(ra[i], f8v);
            const float g[8] = { rg0[i].x, rg0[i].y, rg0[i].z, rg0[i].w,
                                 rg1[i].x, rg1[i].y, rg1[i].z, rg1[i].w };
#pragma unroll
            for (int q = 0; q < 8; ++q) f8v[q] = f8v[q] * asc[i] * (g[q] + wadd);
            *(uint4*)adst[i] = f2bf8(f8v);
        }
#pragma unroll
        for (int i = 0; i < WL; ++i) {
            if constexpr (F8) {
                float f[8];
                e4m3x8(rc[i].x, rc[i].y, f);
#pragma unroll
                for (int q = 0; q < 8; ++q) f[q] = f[q] * rsc[i];
                *(uint4*)wdst[i] = f2bf8(f);
            } else {
                *(r4d_u32x4*)wdst[i] = rw[i];
            }
        }
        __syncthreads();
        if (kt + 1 < nk) fetch((kt + 1) * MP_BK);
#pragma unroll
        for (int s = 0; s < MP_BK / 16; ++s) {
            v8bf af[MP_TM], bf[MP_TN];
#pragma unroll
            for (int i = 0; i < MP_TM; ++i) af[i] = fragP(fa + i * 16 * MP_PITCH + s * 16);
#pragma unroll
            for (int j = 0; j < MP_TN; ++j) bf[j] = fragP(fw + j * 16 * MP_PITCH + s * 16);
#pragma unroll
            for (int i = 0; i < MP_TM; ++i)
#pragma unroll
                for (int j = 0; j < MP_TN; ++j) acc[i][j] = mma(af[i], bf[j], acc[i][j]);
        }
    }

    /* Lane l holds column l & 15 of a tile and rows 8 (l >> 4) + e. */
#pragma unroll
    for (int i = 0; i < MP_TM; ++i)
#pragma unroll
        for (int j = 0; j < MP_TN; ++j) {
            const long col = n0 + (wn * MP_TN + j) * 16 + (lane & 15);
            const long mb  = m0 + (wm * MP_TM + i) * 16 + 8 * (lane >> 4);
            if (col >= n) continue;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const long m = mb + q;
                if (m >= Mr) continue;
                if constexpr (EPASS) {
                    eterm[m * n + col] = acc[i][j][q];
                } else {
                    const long t = m / hc, kk = m % hc;
                    x[t * xrow + kk * n + col] = f2bf(acc[i][j][q] + eterm[t * n + col]);
                }
            }
        }
}
#undef MP_BK
#undef MP_PITCH
#undef MP_TM
#undef MP_TN

/* The prefill form's scratch: the stream rows' scales, the tokens' scales, and the embedding term
 * in f32, each region 256-byte aligned. */
static inline long long mtp_prefill_bytes_impl(long long rows, long long n, long long hc) {
    auto al = [](long long b) { return (b + 255) & ~255LL; };
    return al(rows * hc * 4) + al(rows * 4) + al(rows * n * 4);
}

/* ==================================================== down-product workgroup count
 *
 * The split counts row tiles (`nrt`) as well as column tiles. Counting only ceil(ncol/kTNT) (five
 * or six workgroups), or disabling the split at rt = 128, leaves a large decode step (e.g. sixteen
 * sequences at depth 3) with six workgroups on 64 CUs, a ~25% throughput cliff. As a function of
 * the whole grid, the split turns itself off once the grid is wide enough (about 2800 rows at this
 * model's ncol). */
static inline long hc_down_kchunk(long long lr, long long HN, long long nrt) {
    const long long nb     = ((lr + kTNT - 1) / kTNT) * (nrt > 0 ? nrt : 1);
    const long long chunks = (HN + kTKT - 1) / kTKT;
    long long want = (kTKSPLIT_WANT + nb - 1) / nb;
    if (want < 1) want = 1;
    if (want > chunks) want = chunks;
    return (long)(((chunks + want - 1) / want) * kTKT);
}
/* The row tile for a row count, defined once so the planner and the call site agree.
 *
 * Strictly greater than 64: at exactly 64 rows a 128-row tile re-reads the weight just as often
 * (once) but wastes half its LDS traffic and WMMA slots on clamped duplicate rows, and its 26112 B
 * of LDS fits two workgroups per WGP instead of three. Do not change to `>=`.
 *
 * 33 to kMidRows rows (eight sequences at depth 3 to 5) take a 48-row tile of kMidNT = 32 columns
 * a workgroup. What a read of 33 rows pays for at the 64-row tile is not its rows but its wave
 * map: 4 m-tiles x 4 n-tiles over eight waves are two 16 x 16 WMMA tiles a wave, so every staged
 * K pass is a chain of eight multiplies and their fragment reads where the 32-row tile's (2 x 4,
 * one a wave) is four, and a block's passes run one after the other. A 48-row tile at kTNT
 * columns keeps the two tiles a wave and gains nothing (55 to 59 us a read at 33 to 48 rows
 * against 57 to 61; its smaller LDS, 28 KiB against 34, does not show). At 32 columns the
 * 48-row tile is 3 x 2 tiles, one a wave again, on twice the workgroups: 50 to 54 us against 57
 * to 61 (32 rows: 37.5; r4d_selftest --perfhc). Its K loops are the plain ones: pipelined as the
 * 32-row tile's are (the A tile is 384 vectors over 256 threads, so half the threads would stage
 * a second one) they measured 54 to 58 us.
 * One row tile either way, so hc_down_kchunk's K split (counted at kTNT) is the 64-row tile's and
 * every element is summed in the same order: the bytes are the same (r4d_selftest compares the
 * two; r4d_hc_read_pin_decode(2) keeps the 64-row tile, (3) the 48-row tile at kTNT columns). */
constexpr long kMidRows = 48;
static inline int hc_down_rt(long long rows, int decode_form) {
    if (rows > kTileMinRows) return 128;
    if (rows <= 32) return 32;
    return (rows <= kMidRows && (decode_form == 0 || decode_form == 3)) ? (int)kMidRows : 64;
}

/* The partial buffer for any row count up to the band's M, in bytes.
 *
 * `ks * rows` is not monotone in rows (fewer rows take a coarser tile and a deeper split), so the
 * band is walked rather than its endpoints checked. Once row tiles alone cover the part the split
 * is off and the buffer grows linearly, so the walk stops there and takes M as the last candidate.
 *
 * Invariant: derive the split from `lr` on both sides and size for the widest `ncol` a gain fold
 * can produce, or the partial buffer overruns. */
static inline long long hc_part_bytes_impl(long long M, long long lr, long long HN, int decode_form) {
    const long long ncol = lr + (long long)kHcMax;
    const long long hi   = (M < 4096) ? M : 4096;
    long long worst = 0;
    for (long long r = 1; r <= hi; ++r) {
        const long long nrt = (r + hc_down_rt(r, decode_form) - 1) / hc_down_rt(r, decode_form);
        const long long ks  = (HN + hc_down_kchunk(lr, HN, nrt) - 1) / hc_down_kchunk(lr, HN, nrt);
        const long long b   = ks * r * ncol * 4;
        if (b > worst) worst = b;
    }
    if (M > hi) {
        const long long nrt = (M + hc_down_rt(M, decode_form) - 1) / hc_down_rt(M, decode_form);
        const long long ks  = (HN + hc_down_kchunk(lr, HN, nrt) - 1) / hc_down_kchunk(lr, HN, nrt);
        const long long b   = ks * M * ncol * 4;
        if (b > worst) worst = b;
    }
    /* Ensure decode form G (1..8) and form S (9..48, hcg_rg = 16, 32 or 48) partials fit. */
    const long long hcg_nt   = (lr + kHcGTile - 1) / kHcGTile;
    const long long hcg_rows = (M > 32) ? 48 : (M > 16 ? 32 : (M > 8 ? 16 : M));
    const long long hcg_b    = (hcg_nt + 1) * (long long)kHcMax * hcg_rows * kHcGTile * 4;
    if (hcg_b > worst) worst = hcg_b;
    return worst;
}

static inline void hc_down_tiled_launch(int rt, bool f8, const unsigned short* h, const float* w,
                                        const void* down, long dld, const float* scale,
                                        const unsigned short* injw,
                                        unsigned short* dbuf, unsigned short* inj, float* part,
                                        long rows, long n, int hc, long lr, long ncol, long hrow,
                                        long irow, long kc, float wadd, RadStream s,
                                        unsigned int* ctr = nullptr, int nt = kTNT) {
    const long HN = (long)hc * n;
    const dim3 gd((unsigned)((ncol + nt - 1) / nt), (unsigned)((rows + rt - 1) / rt),
                  (unsigned)((HN + kc - 1) / kc));
#define HC_DOWN_CASE(RT_, F8_)                                                                   \
    hipLaunchKernelGGL((hc_down_tiled_kernel<RT_, kTNT, F8_>), gd, dim3(kThreads), 0,             \
                       (hipStream_t)s, h, w, down, dld, scale, injw, dbuf, inj, part, rows, n,  \
                       hc, lr, ncol, hrow, irow, kc, wadd, ctr)
    switch (rt) {
        case 32:  if (f8) HC_DOWN_CASE(32, true);  else HC_DOWN_CASE(32, false);  break;
        case 48:
            if (nt == kMidNT) {
                if (f8) hipLaunchKernelGGL((hc_down_tiled_kernel<48, kMidNT, true>), gd, dim3(kThreads), 0,
                                           (hipStream_t)s, h, w, down, dld, scale, injw, dbuf, inj, part,
                                           rows, n, hc, lr, ncol, hrow, irow, kc, wadd, ctr);
                else    hipLaunchKernelGGL((hc_down_tiled_kernel<48, kMidNT, false>), gd, dim3(kThreads), 0,
                                           (hipStream_t)s, h, w, down, dld, scale, injw, dbuf, inj, part,
                                           rows, n, hc, lr, ncol, hrow, irow, kc, wadd, ctr);
            } else if (f8) HC_DOWN_CASE(48, true); else HC_DOWN_CASE(48, false);
            break;
        case 64:  if (f8) HC_DOWN_CASE(64, true);  else HC_DOWN_CASE(64, false);  break;
        default:  if (f8) HC_DOWN_CASE(128, true); else HC_DOWN_CASE(128, false); break;
    }
#undef HC_DOWN_CASE
}

/* hc_norm_down_tiled_kernel: `sync` its three ticket counters (hc_mix_ctr's, past the finishers'). */
static inline void hc_norm_down_tiled_launch(int rt, bool f8, const unsigned short* h,
                                             const float* w, const void* down, long dld,
                                             float* scale, const unsigned short* injw,
                                             unsigned short* dbuf, unsigned short* inj,
                                             float* part, long rows, long n, int hc, long lr,
                                             long ncol, long hrow, long irow, long kc, float wadd,
                                             float eps, RadStream s, unsigned int* ctr,
                                             unsigned int* sync, bool chain, int nt = kTNT) {
    const long HN = (long)hc * n;
    const unsigned gdx = (unsigned)((ncol + nt - 1) / nt), gdy = (unsigned)((rows + rt - 1) / rt);
    const unsigned gdz = (unsigned)((HN + kc - 1) / kc), nn = (unsigned)hc * (unsigned)rows;
#define HC_ND_E(RT_, F8_, CH_) HC_ND_EN(RT_, kTNT, F8_, CH_)
#define HC_ND_EN(RT_, NT_, F8_, CH_)                                                             \
    hipLaunchKernelGGL((hc_norm_down_tiled_kernel<RT_, NT_, F8_, CH_>),                          \
                       dim3(nn + gdx * gdy * gdz),                                               \
                       dim3(kThreads), 0, (hipStream_t)s, h, w, down, dld, scale, injw, dbuf,   \
                       inj, part, rows, n, hc, lr, ncol, hrow, irow, kc, wadd, ctr, sync, eps,  \
                       nn, gdx, gdy, gdz)
#define HC_ND_CASE(RT_, F8_)                                                                     \
    do { if (chain) HC_ND_E(RT_, F8_, r4dchain); else HC_ND_E(RT_, F8_, R4dUnchained); } while (0)
    switch (rt) {
        case 32:  if (f8) HC_ND_CASE(32, true);  else HC_ND_CASE(32, false);  break;
        case 48:
            if (nt == kMidNT) {
                if (f8) { if (chain) HC_ND_EN(48, kMidNT, true, r4dchain);  else HC_ND_EN(48, kMidNT, true, R4dUnchained); }
                else    { if (chain) HC_ND_EN(48, kMidNT, false, r4dchain); else HC_ND_EN(48, kMidNT, false, R4dUnchained); }
            } else if (f8) HC_ND_CASE(48, true); else HC_ND_CASE(48, false);
            break;
        default:  if (f8) HC_ND_CASE(64, true);  else HC_ND_CASE(64, false);  break;
    }
#undef HC_ND_CASE
#undef HC_ND_EN
#undef HC_ND_E
}

static inline void hc_down_wide_launch(bool f8, const unsigned short* h, const float* w,
                                       const void* down, long dld, const float* scale,
                                       const unsigned short* injw,
                                       unsigned short* dbuf, unsigned short* inj, float* part,
                                       long rows, long n, int hc, long lr, long ncol, long hrow,
                                       long irow, long kc, float wadd, RadStream s) {
    const long HN = (long)hc * n;
    const dim3 gd((unsigned)((ncol + kWideNT - 1) / kWideNT),
                  (unsigned)((rows + kWideRT - 1) / kWideRT), (unsigned)((HN + kc - 1) / kc));
#define HC_DW_CASE(F8_)                                                                          \
    hipLaunchKernelGGL((hc_down_wide_kernel<kWideNT, F8_>), gd, dim3(kThreads), 0,               \
                       (hipStream_t)s, h, w, down, dld, scale, injw, dbuf, inj, part, rows, n,  \
                       hc, lr, ncol, hrow, irow, kc, wadd)
    if (f8) HC_DW_CASE(true); else HC_DW_CASE(false);
#undef HC_DW_CASE
}

static inline void hc_up_tiled_launch(int rt, bool f8, const void* up, long uld,
                                      const unsigned short* dbuf, unsigned short* ubuf, long rows,
                                      long hn, long lr, RadStream s) {
    const dim3 gu((unsigned)((hn + kTNT - 1) / kTNT), (unsigned)((rows + rt - 1) / rt));
#define HC_UP_CASE(RT_, F8_)                                                                     \
    hipLaunchKernelGGL((hc_up_tiled_kernel<RT_, kTNT, F8_>), gu, dim3(kThreads), 0,               \
                       (hipStream_t)s, up, uld, dbuf, ubuf, rows, hn, lr)
    switch (rt) {
        case 32:  if (f8) HC_UP_CASE(32, true);  else HC_UP_CASE(32, false);  break;
        case 48:  if (f8) HC_UP_CASE(48, true);  else HC_UP_CASE(48, false);  break;
        case 64:  if (f8) HC_UP_CASE(64, true);  else HC_UP_CASE(64, false);  break;
        default:  if (f8) HC_UP_CASE(128, true); else HC_UP_CASE(128, false); break;
    }
#undef HC_UP_CASE
}

/* The PF2 form's weight planes in the `u` scratch, in bytes: mix_down (and the inject weights) in
 * fragment order over ntt n-tiles, then (E4M3 only) mix_up decoded to [HN][lr] bf16. */
static inline long long pf2_plane_bytes(long long HN, long long lr, long long ntt, bool f8) {
    return ntt * 16 * HN * 2 + (f8 ? HN * lr * 2 : 0);
}

/* Rows of `u` in the scratch, [rows][HN] bf16: the band's M and, at a band reaching the PF2 rule,
 * at least the rows its planes need at the widest fold (ncol = lr + hc) and either dtype,
 * ceil((lr + hc) / 16) * 16 + lr. The scratch hook and the launcher both size `u` from this. */
static inline long long hc_u_rows_impl(long long M, long long lr, long long hc) {
    const long long pf2 = ((lr + hc + 15) / 16) * 16 + lr;
    return (M >= kPf2MinRows && pf2 > M) ? pf2 : M;
}

/* The PF2 form: prologue, down product, reduce, up product and mix, codes. `wsp` is the plane
 * space (the `u` buffer); the caller has checked it holds pf2_plane_bytes() and that hc is 4.
 * Returns a RAD code. */
static int hc_pf2_launch(bool f8, bool i8, const unsigned short* h, const float* w,
                         const void* down, long dld, const void* up, long uld,
                         const unsigned short* injw, unsigned short* dbuf, float* scale,
                         unsigned char* wsp, float* part, unsigned short* x,
                         unsigned short* inj, unsigned char* q, float* qs, unsigned char* rq,
                         float* rqs, long rows, long n, int hc, long lr, long ncol, long hrow,
                         long irow, long xrow, long qrow, long srow, long rqrow, long rsrow,
                         long kc, int ks, float eps, float wadd, RadStream s, bool pf3) {
    const long HN  = (long)hc * n;
    const long ntt = (ncol + 15) / 16;                        /* plane n-tiles */
    uint4* const          plane = (uint4*)wsp;
    unsigned short* const udec  = f8 ? (unsigned short*)(wsp + ntt * 16 * HN * 2) : nullptr;
    const unsigned short* ubf   = f8 ? udec : (const unsigned short*)up;

    const bool pf4 = pf3 && f8 && (q != nullptr || rq != nullptr) &&
                     (n % kUpTB) == 0 && (lr % kPf3KT) == 0 &&
                     (xrow % 4) == 0 && (((uintptr_t)x & 7u) == 0u);
    const long nnb  = (rows * hc + kWaves - 1) / kWaves;
    const bool coal_prep = f8 && pf4 && udec && (HN % 32) == 0 && (lr % 32) == 0 &&
                           (dld % 16) == 0 && (uld % 16) == 0 && (r4d_hc8::up_group(lr) % 32) == 0;
    long ndec;
    if (coal_prep) {
        const long tot_w = ntt * (HN / 32) + (n / 16) * 4 * (lr / 32);
        ndec = (tot_w + kWaves - 1) / kWaves;
        if (ndec > 512) ndec = 512;
    } else {
        const long work = ntt * (HN / 16) * kWave + (udec ? HN * (lr / 8) : 0);
        ndec = (work + kThreads - 1) / kThreads;
        if (ndec > 512) ndec = 512;
    }
    hipLaunchKernelGGL(hc_pf2_prep_kernel, dim3((unsigned)(nnb + ndec)), dim3(kThreads), 0,
                       (hipStream_t)s, h, scale, rows, n, hc, hrow, eps, nnb, down, dld, f8, injw,
                       (const unsigned char*)up, uld, plane, udec, lr, ncol, ntt,
                       pf4 ? (coal_prep ? 2 : 1) : 0);
    if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;

    float* const kpart = ks > 1 ? part : nullptr;
    if (lr == 256 && (ntt == 16 || ntt == 17) && ncol <= 260) {
        hipLaunchKernelGGL(hc_down_pf2_bal_kernel<64>,
                           dim3((unsigned)((rows + 63) / 64), (unsigned)ks),
                           dim3(kThreads), 0, (hipStream_t)s, h, w, (const uint4*)plane,
                           (const float*)scale, dbuf, inj, kpart, rows, n, hc, lr, ncol, ntt,
                           hrow, irow, kc, wadd);
    } else {
        hipLaunchKernelGGL(hc_down_pf2_kernel,
                           dim3((unsigned)((rows + kPf2RT - 1) / kPf2RT), (unsigned)ks),
                           dim3(kThreads), 0, (hipStream_t)s, h, w, (const uint4*)plane,
                           (const float*)scale, dbuf, inj, kpart, rows, n, hc, lr, ncol, ntt, hrow,
                           irow, kc, wadd);
    }
    if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;

    if (ks > 1) {
        const long tot = rows * ncol;
        hipLaunchKernelGGL(hc_down_reduce_kernel,
                           dim3((unsigned)((tot + kThreads - 1) / kThreads)), dim3(kThreads), 0,
                           (hipStream_t)s, (const float*)part, dbuf, inj, rows, lr, ncol, irow, ks,
                           1.0f / (float)hc);
        if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;
    }

    if (pf4) {
        const dim3 gu4((unsigned)(n / kUpTB), (unsigned)((rows + 31) / 32));
        if (i8)
            (void)R4D_EMIT(s, (hc_up_mix_pf4_kernel<true>), gu4, dim3(kThreads), 0,
                           (const uint4*)udec, (const unsigned short*)dbuf, h, w,
                           (const float*)scale, x, q, qs, rq, rqs, rows, n, lr, hrow, xrow,
                           qrow, srow, rqrow, rsrow, wadd);
        else
            (void)R4D_EMIT(s, (hc_up_mix_pf4_kernel<false>), gu4, dim3(kThreads), 0,
                           (const uint4*)udec, (const unsigned short*)dbuf, h, w,
                           (const float*)scale, x, q, qs, rq, rqs, rows, n, lr, hrow, xrow,
                           qrow, srow, rqrow, rsrow, wadd);
        return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    }

    /* The up product and mix over a bf16 mix_up with row pitch lr (the decoded plane, or the stored
     * matrix at bf16), 256 rows a workgroup: hc_up_mix_pf3_kernel, or under the PF2 pin the wide
     * kernel it replaces. Through r4d_emit, so r4d_record_dispatches sees which ran. */
    const dim3 gu((unsigned)(n / kWideCH), (unsigned)((rows + kPf2UpRT - 1) / kPf2UpRT));
    if (pf3)
        (void)R4D_EMIT(s, (hc_up_mix_pf3_kernel<4>), gu, dim3(kThreads), 0, ubf,
                       (const unsigned short*)dbuf, h, w, (const float*)scale, x, rows, n, lr, hrow,
                       xrow, wadd);
    else
        (void)R4D_EMIT(s, (hc_up_mix_wide_kernel<4, false, kPf2UpRT>), gu, dim3(kThreads), 0,
                       (const void*)ubf, lr, (const unsigned short*)dbuf, h, w,
                       (const float*)scale, x, rows, n, lr, hrow, xrow, wadd);
    if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;
    hc_quant_rows_launch(i8, x, q, qs, rq, rqs, rows, n, xrow, qrow, srow, rqrow, rsrow, s);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

}  // namespace

namespace r4d_hc {

__attribute__((visibility("hidden"))) long long mtp_prefill_bytes(long long rows, long long n,
                                                                  long long hc) {
    return mtp_prefill_bytes_impl(rows, n, hc);
}

__attribute__((visibility("hidden"))) long long hc_u_rows(long long M, long long lr, long long hc) {
    return hc_u_rows_impl(M, lr, hc);
}

__attribute__((visibility("hidden"))) long long hc_part_bytes(long long M, long long lr,
                                                              long long HN, int decode_form) {
    return hc_part_bytes_impl(M, lr, HN, decode_form);
}

__attribute__((visibility("hidden"))) int mtp_enter_tiled_run(
    const RadArgs* a, RadStream stream, bool f8, long long rows, long long n, long long hc,
    long long hrow, long long erow, long long xrow, long long fld, long long ngroup,
    float eps, float wadd,
    const RadTensor* h, const RadTensor* e, const RadTensor* wh, const RadTensor* we,
    const RadTensor* fch, const RadTensor* fce, const RadTensor* x) {
    int emit_rc = RAD_OK;
    const long R = rows * hc;
    if (rows >= kMtpPrefillRows) {
        if (!a->scratch || a->scratch_bytes < mtp_prefill_bytes_impl(rows, n, hc))
            return R4D_NO(RAD_E_SCRATCH);
        auto al = [](long long b) { return (b + 255) & ~255LL; };
        float* rs = (float*)a->scratch;
        float* re = (float*)((unsigned char*)a->scratch + al(R * 4));
        float* et = (float*)((unsigned char*)a->scratch + al(R * 4) + al(rows * 4));
        const unsigned sb = (unsigned)((R + rows + kWaves - 1) / kWaves);
        hipLaunchKernelGGL(mtp_prefill_scale_kernel, dim3(sb), dim3(kThreads), 0,
                           (hipStream_t)stream,
                           (const unsigned short*)h->data, (const unsigned short*)e->data, rs, re,
                           (long)rows, (long)n, (int)hc, ngroup == 1 ? 1 : 0, eps, (long)hrow,
                           (long)erow);
        const dim3 ge((unsigned)((n + 127) / 128), (unsigned)((rows + 127) / 128));
        const dim3 gh((unsigned)((n + 127) / 128), (unsigned)((R + 127) / 128));
#define MTP_PF(F8_, EP_, G_, SRC_, SROW_, GAIN_, RSC_, FC_)                                      \
        hipLaunchKernelGGL((mtp_prefill_gemm_kernel<F8_, EP_>), G_, dim3(kThreads), 0,           \
                           (hipStream_t)stream, (const unsigned short*)SRC_, (long)SROW_,       \
                           (const float*)GAIN_, RSC_, (const void*)FC_, (long)fld, et,           \
                           (unsigned short*)x->data, (long)rows, (long)n, (int)hc, wadd,         \
                           (long)xrow)
        if (f8) {
            MTP_PF(true,  true,  ge, e->data, erow, we->data, re, fce->data);
            MTP_PF(true,  false, gh, h->data, hrow, wh->data, rs, fch->data);
        } else {
            MTP_PF(false, true,  ge, e->data, erow, we->data, re, fce->data);
            MTP_PF(false, false, gh, h->data, hrow, wh->data, rs, fch->data);
        }
#undef MTP_PF
        return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
    }

    const bool shortk = R <= 32 && (n % kMtpKTShort) == 0;
    const int rt = (R > 64) ? 128 : (R > 32) ? 64 : (shortk && R <= 16) ? 16 : 32;
    const int nt = shortk ? kMtpTNTShort : rt >= 128 ? kMtpTNTWide : kMtpTNTNarrow;
    const dim3 gm((unsigned)((n + nt - 1) / nt), (unsigned)((R + rt - 1) / rt));
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && R <= 64;
#define MTP_TILE_CASE(RT_, NT_, F8_, KT_)                                                        \
    do { if (chain) MTP_TILE_CH(RT_, NT_, F8_, r4dchain, KT_);                                   \
         else       MTP_TILE_CH(RT_, NT_, F8_, R4dUnchained, KT_); } while (0)
#define MTP_TILE_CH(RT_, NT_, F8_, CH_, KT_)                                                     \
    emit_rc = R4D_EMIT(stream, (mtp_enter_tiled_kernel<RT_, NT_, F8_, CH_, KT_>), gm,            \
                       dim3(kThreads), 0,                                                        \
                       (const unsigned short*)h->data,                                           \
                       (const unsigned short*)e->data, (const float*)wh->data,                   \
                       (const float*)we->data, (const void*)fch->data,                           \
                       (const void*)fce->data, (long)fld, (unsigned short*)x->data,              \
                       (long)rows, (long)n, (int)hc, ngroup == 1 ? 1 : 0, eps, wadd,             \
                       (long)hrow, (long)erow, (long)xrow)
    switch (rt) {
        case 16:  if (f8) MTP_TILE_CASE(16, kMtpTNTShort, true, kMtpKTShort);
                  else    MTP_TILE_CASE(16, kMtpTNTShort, false, kMtpKTShort);  break;
        case 32:  if (shortk) {
                      if (f8) MTP_TILE_CASE(32, kMtpTNTShort, true, kMtpKTShort);
                      else    MTP_TILE_CASE(32, kMtpTNTShort, false, kMtpKTShort);
                  } else if (f8) MTP_TILE_CASE(32, kMtpTNTNarrow, true, kTKT);
                  else           MTP_TILE_CASE(32, kMtpTNTNarrow, false, kTKT);  break;
        case 64:  if (f8) MTP_TILE_CASE(64, kMtpTNTNarrow, true, kTKT);
                  else    MTP_TILE_CASE(64, kMtpTNTNarrow, false, kTKT);  break;
        default:  if (f8) MTP_TILE_CASE(128, kMtpTNTWide, true, kTKT);
                  else    MTP_TILE_CASE(128, kMtpTNTWide, false, kTKT);   break;
    }
#undef MTP_TILE_CASE
#undef MTP_TILE_CH
    if (emit_rc != RAD_OK) return emit_rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

__attribute__((visibility("hidden"))) int hc_read_tiled_run(
    const RadArgs* a, RadStream s, bool chain, bool f8, bool i8, bool any_q,
    int prefill_form, int decode_form,
    long long rows, long long n, long long hc, long long lr, long long HN,
    long long dld, long long uld, long long hrow, long long xrow, long long irow,
    long long qrow, long long srow, long long rqrow, long long rsrow,
    long long ubytes, long long fixed, float eps, float wadd,
    unsigned short* dbuf, float* scale, unsigned short* ubuf,
    const RadTensor* h, const RadTensor* w, const RadTensor* down, const RadTensor* up,
    const RadTensor* injw, const RadTensor* x, const RadTensor* inj,
    const RadTensor* q, const RadTensor* qs, const RadTensor* rq, const RadTensor* rqs,
    bool* out_fused) {
    const int  rt   = hc_down_rt(rows, decode_form);
    const bool fold = injw != nullptr && inj != nullptr;
    const long ncol = fold ? lr + hc : lr;
    const long nrt  = (rows + rt - 1) / rt;
    const bool wdown = rt == kWideRT && prefill_form != 1;
    const long kc   = hc_down_kchunk(lr, HN, nrt);
    const int  ks   = (int)((HN + kc - 1) / kc);
    if (ks > 1 && a->scratch_bytes < fixed + (long long)ks * rows * ncol * 4)
        return R4D_NO(RAD_E_SCRATCH);
    float* part = (ks > 1) ? (float*)((unsigned char*)a->scratch + fixed) : nullptr;

    const long ntt       = (ncol + 15) / 16;
    const bool pf2_shape = rt == kWideRT && hc == 4 && (n % kThreads) == 0
                           && ntt <= (long)kPf2MaxNT;
    const bool pf2       = prefill_form == 3 || prefill_form == 4
                           || (prefill_form == 0 && rows >= kPf2MinRows && pf2_shape);
    if (pf2) {
        if (!pf2_shape) return R4D_NO(RAD_E_SHAPE);
        if (ubytes < pf2_plane_bytes(HN, lr, ntt, f8)) return R4D_NO(RAD_E_SCRATCH);
        const int prc = hc_pf2_launch(
            f8, i8, (const unsigned short*)h->data, (const float*)w->data, down->data,
            (long)dld, up->data, (long)uld, fold ? (const unsigned short*)injw->data : nullptr,
            dbuf, scale, (unsigned char*)ubuf, part, (unsigned short*)x->data,
            fold ? (unsigned short*)inj->data : nullptr,
            q ? (unsigned char*)q->data : nullptr, q ? (float*)qs->data : nullptr,
            rq ? (unsigned char*)rq->data : nullptr, rq ? (float*)rqs->data : nullptr,
            (long)rows, (long)n, (int)hc, (long)lr, ncol, (long)hrow, (long)irow, (long)xrow,
            (long)qrow, (long)srow, (long)rqrow, (long)rsrow, kc, ks, eps, wadd, s,
            prefill_form != 3);
        *out_fused = true;
        return prc == RAD_OK ? RAD_OK : R4D_NO(prc);
    }

    const int tnt = (rt == 48 && decode_form != 3) ? kMidNT : kTNT;
    unsigned int* dctr = nullptr;
    if (rows <= kNdFuseRows && ks > 1 && !wdown && (rt == 32 || rt == 48 || rt == 64) &&
        ((ncol + tnt - 1) / tnt) * nrt <= (long)kMaxMixCtr)
        dctr = hc_mix_ctr(s);
    const bool ndfuse = dctr != nullptr;

    if (!ndfuse)
        hipLaunchKernelGGL(hc_norm_scale_kernel,
                           dim3((unsigned)rows, (unsigned)hc), dim3(kThreads), 0,
                           (hipStream_t)s, (const unsigned short*)h->data, scale,
                           (long)rows, (long)n, (long)hrow, eps);
    if (hipGetLastError() != hipSuccess) return R4D_NO(RAD_E_DEVICE);

    if (ndfuse)
        hc_norm_down_tiled_launch(rt, f8, (const unsigned short*)h->data,
                                  (const float*)w->data, down->data, (long)dld, scale,
                                  fold ? (const unsigned short*)injw->data : nullptr,
                                  dbuf, fold ? (unsigned short*)inj->data : nullptr, part,
                                  (long)rows, (long)n, (int)hc, (long)lr, ncol, (long)hrow,
                                  (long)irow, kc, wadd, eps, s, dctr, dctr + kMaxMixCtr, chain, tnt);
    else if (wdown)
        hc_down_wide_launch(f8, (const unsigned short*)h->data, (const float*)w->data,
                            down->data, (long)dld, scale,
                            fold ? (const unsigned short*)injw->data : nullptr,
                            dbuf, fold ? (unsigned short*)inj->data : nullptr, part,
                            (long)rows, (long)n, (int)hc, (long)lr, ncol, (long)hrow,
                            (long)irow, kc, wadd, s);
    else
        hc_down_tiled_launch(rt, f8, (const unsigned short*)h->data, (const float*)w->data,
                             down->data, (long)dld, scale,
                             fold ? (const unsigned short*)injw->data : nullptr,
                             dbuf, fold ? (unsigned short*)inj->data : nullptr, part,
                             (long)rows, (long)n, (int)hc, (long)lr, ncol, (long)hrow,
                             (long)irow, kc, wadd, s, dctr, tnt);
    if (hipGetLastError() != hipSuccess) return R4D_NO(RAD_E_DEVICE);

    if (ks > 1 && !dctr) {
        const long tot = (long)rows * ncol;
        hipLaunchKernelGGL(hc_down_reduce_kernel,
                           dim3((unsigned)((tot + kThreads - 1) / kThreads)), dim3(kThreads),
                           0, (hipStream_t)s,
                           part, dbuf, fold ? (unsigned short*)inj->data : nullptr,
                           (long)rows, (long)lr, ncol, (long)irow, ks, 1.0f / (float)hc);
        if (hipGetLastError() != hipSuccess) return R4D_NO(RAD_E_DEVICE);
    }

    const int ipb = (hc > 0 && (tnt % hc) == 0) ? tnt / hc : 0;
    const long ntile = (long)(n / kUpTB) * ((rows + rt - 1) / rt);
    unsigned int* mctr = nullptr;
    const bool wide = rt == kWideRT && hc == 4 && prefill_form != 1;
    if (prefill_form == 2 && !wide) return R4D_NO(RAD_E_SHAPE);
    bool fused = wide || (rt <= 64 && ipb > 0 && (kUpTB % ipb) == 0 && (n % ipb) == 0
                     && ntile <= (long)kMaxMixCtr);
    if (fused && !wide && any_q) { mctr = hc_mix_ctr(s); fused = (mctr != nullptr); }
    if (fused && wide)
        hc_up_mix_wide_launch(f8, i8, up->data, (long)uld, dbuf, (const unsigned short*)h->data,
                              (const float*)w->data, scale, (unsigned short*)x->data,
                              q ? (unsigned char*)q->data : nullptr,
                              q ? (float*)qs->data : nullptr,
                              rq ? (unsigned char*)rq->data : nullptr,
                              rq ? (float*)rqs->data : nullptr,
                              (long)rows, (long)n, (long)lr, (long)hrow, (long)xrow,
                              (long)qrow, (long)srow, (long)rqrow, (long)rsrow, wadd, s);
    else if (fused)
        hc_up_mix_tiled_launch(rt, f8, i8, up->data, (long)uld, dbuf,
                               (const unsigned short*)h->data, (const float*)w->data, scale,
                               (unsigned short*)x->data,
                               q ? (unsigned char*)q->data : nullptr,
                               q ? (float*)qs->data : nullptr,
                               rq ? (unsigned char*)rq->data : nullptr,
                               rq ? (float*)rqs->data : nullptr, mctr,
                               (long)rows, (long)n, (int)hc, (long)lr, (long)hrow,
                               (long)xrow, (long)qrow, (long)srow, (long)rqrow, (long)rsrow,
                               wadd, s, chain, decode_form, tnt);
    else
        hc_up_tiled_launch(rt, f8, up->data, (long)uld, dbuf, ubuf,
                           (long)rows, (long)HN, (long)lr, s);
    if (hipGetLastError() != hipSuccess) return R4D_NO(RAD_E_DEVICE);
    *out_fused = fused;
    return RAD_OK;
}

}  // namespace r4d_hc

/* Test hook: hc_rcp_check_kernel over the floats with bit patterns [lo, hi], on the null stream,
 * waited for. Returns how many take another bf16 from the PF3 epilogue's reciprocal rule than from
 * the division (the claim: none), -1 when the launch fails; `far` (optional) receives how many
 * reciprocals lie more than one unit in the last place from the quotient. */
extern "C" long long r4d_hc_rcp_check(unsigned lo, unsigned hi, long long* far) {
    unsigned* bad = nullptr;
    if (hipMalloc((void**)&bad, 2 * sizeof(unsigned)) != hipSuccess) return -1;
    long long out = -1;
    unsigned got[2] = { 0u, 0u };
    if (hipMemset(bad, 0, 2 * sizeof(unsigned)) == hipSuccess &&
        hipDeviceSynchronize() == hipSuccess) {
        hipLaunchKernelGGL(hc_rcp_check_kernel, dim3(16384), dim3(r4d_hc::kThreads), 0, (hipStream_t)nullptr,
                           lo, hi, bad);
        if (hipGetLastError() == hipSuccess && hipDeviceSynchronize() == hipSuccess &&
            hipMemcpy(got, bad, sizeof(got), hipMemcpyDeviceToHost) == hipSuccess) {
            out = (long long)got[0];
            if (far) *far = (long long)got[1];
        }
    }
    (void)hipFree(bad);
    return out;
}

