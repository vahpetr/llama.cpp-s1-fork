// R3D -- the mHC family (worker H's ledger): mhc_mix, mhc_collapse, mhc_collapse_rmsnorm and
// mhc_post_collapse_rmsnorm, ported from libr4d/r4d_ds41_elem.hip. Every product and sum is the
// one libref forms, unfused, in f32; stores narrow as their libref function does -- the collapse
// and mix stores as rad_f32_to_bf16 does (RNE, a NaN quieted), the fused norms' as r4d_common's
// plain f32_to_bf16 (no NaN quieting there, as in r4d).
//
// Disclosed departures from the r4d source:
//  * The chained-launch path (the CH template, R4D_CH_EMIT, r4d_chain_wait/done, the "chain"
//    arg) is dropped: the r3d plugin does not issue chained launches. Kernels' bodies unchanged.
//  * mix_finish's batched float-float exp (ds_exp_n) is the double routine rounded once per value
//    -- r4d documents its fast table bit-for-bit identical to the double routine for every input,
//    so the results are the same bits; the table is a gfx1201 FP64-rate optimisation.
//  * The rows land as plain rows: r4d's `replaces` fuse hooks (r4d_fuse.cpp) are an engine-side
//    mechanism libr3d does not carry; the fused rows compute the same op as their chain of rows.
#include "r3d.h"
#include "r3d_args.h"
#include "r3d_common.h"
#include "r3d_codecs.h"
#include "r3d_launch.h"
#include "r3d_plugin.h"

#include <hip/hip_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

/* The launch r4d_emit gives: status from hipGetLastError, returned straight from the body. */
#define MHC_EMIT(stream, kern, grid, block, ...)                                              \
    do {                                                                                      \
        kern<<<grid, block, 0, (hipStream_t)stream>>>(__VA_ARGS__);                           \
        if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;                             \
    } while (0)

/* r3dh_common.h's thread-count and grid helpers, copied here because the r3dh_* header family
 * collides with the r3d_* family in one TU (its __device__ codecs re-declare r3d_codecs.h's
 * __host__ __device__ ones). Same bodies; r3d_mhc_cliff_rows is the identity on gfx11 (no
 * full-card cliff -- measured 2026-10-26), so this is too. */
__host__ __device__ __forceinline__ int r3d_mhc_act_threads(int M, int K) {
    if (M <= 32) return 1024;
    const int lim = K >= 8192 ? (1 << 24) : (K >= 4096 ? 120 : 72);
    return M <= lim ? 512 : 256;
}
__host__ __device__ __forceinline__ uint32_t r3d_mhc_cliff_rows(uint32_t rows, uint32_t per_row,
                                                                uint32_t waves) {
    (void)per_row;
    (void)waves;
    return rows;
}

/* ==================================================================== libref's scalar rules */

// rad_f32_to_bf16 (abi/rad_plugin.h): round to nearest even, a NaN quieted rather than rounded.
__device__ __forceinline__ uint16_t mhc_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float mhc_bf(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }

// r4d_common.h's plain pair: RNE with no NaN quieting (a NaN can round to infinity, as there).
// The fused norms narrow with these.
__device__ __forceinline__ uint16_t mhc_f32_to_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float mhc_bf16_to_f32(uint16_t h) {
    return __uint_as_float((uint32_t)h << 16);
}

// std::max as libstdc++ evaluates it (a NaN `b` is dropped), which fmaxf would not reproduce.
__device__ __forceinline__ float mhc_max(float a, float b) { return (a < b) ? b : a; }

// The double routine rounded once, as libref's contract states them.
__device__ __forceinline__ float mhc_exp(float x) { return (float)exp((double)x); }

// r4d_common.h's wave butterfly, as r3d_common.h gives it.
__device__ __forceinline__ float mhc_wave_sum(float v) { return wave_sum(v); }

// [rows, cols] with a unit inner stride; the row pitch is stride[0]. [rows, cols] of any inner
// stride (the few f32 coefficients a row of mhc_mix writes).
bool mhc_mat(const RadTensor& t, uint32_t dt, long rows, long cols) {
    return t.data && t.dtype == dt && t.rank == 2 && t.shape[0] == rows && t.shape[1] == cols &&
           t.stride[1] == 1 && t.stride[0] >= cols;
}
bool mhc_mat_s(const RadTensor& t, uint32_t dt, long rows, long cols) {
    return t.data && t.dtype == dt && t.rank == 2 && t.shape[0] == rows && t.shape[1] == cols;
}
unsigned mhc_grid_rows(long rows) { return (unsigned)(rows < 65535 ? rows : 65535); }

/* ==================================================================== mhc_mix
 * The mHC projection, gates and Sinkhorn mixing: 1024-column chunk partials in scratch (a wave
 * keeps rows of one chunk's dots between them, the splits per height below), then a wave a row
 * walking the chunks without scratch -- the same partials and the same sums either way. */

constexpr int kMixCols = 1024;

struct MixOut {
    const float* scale;
    long sst;
    const float* base;
    long bst;
    float* pre;
    long prp, prs;
    float* post;
    long pop, pos;
    float* comb;
    long cp, cs;
    int width, iters;
    float eps, heps;
};

template <int HC, int R>
__device__ __forceinline__ void mix_chunk(const uint16_t* h, long hp, const float* fn, long fp,
                                          int width, long r0, int nr, int chunk, int lane,
                                          float (&acc)[HC * (HC + 2) + 1][R]) {
    constexpr int MIX = HC * (HC + 2);
#pragma unroll
    for (int j = 0; j <= MIX; ++j)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[j][r] = 0.0f;
    const int c0 = chunk * kMixCols;
    for (int t = 0; t < kMixCols / 32; ++t) {
        const int col = c0 + t * 32 + lane;
        const bool in = col < width;
        float v[R];
#pragma unroll
        for (int r = 0; r < R; ++r) v[r] = in && r < nr ? mhc_bf(h[(r0 + r) * hp + col]) : 0.0f;
#pragma unroll
        for (int j = 0; j < MIX; ++j) {
            const float w = in ? fn[(long)j * fp + col] : 0.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[j][r] += v[r] * w;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) acc[MIX][r] += v[r] * v[r];
    }
}

// The scales and biases a lane of mix_finish reads, loaded before the partials so their latencies
// overlap.
template <int HC>
struct MixPre {
    float s0, s1, s2, bpre, bpost, bc[(HC * HC + 31) / 32];
};
template <int HC>
__device__ __forceinline__ MixPre<HC> mix_pre(int lane, const MixOut& o) {
    constexpr int NN = HC * HC, NE = (NN + 31) / 32;
    MixPre<HC> p;
    p.s0 = o.scale[0];
    p.s1 = o.scale[o.sst];
    p.s2 = o.scale[2 * o.sst];
    const int jl = lane < HC ? lane : 0;
    p.bpre = o.base[(long)jl * o.bst];
    p.bpost = o.base[(long)(HC + jl) * o.bst];
#pragma unroll
    for (int u = 0; u < NE; ++u) {
        const int e = lane + 32 * u;
        p.bc[u] = o.base[(long)(2 * HC + (e < NN ? e : 0)) * o.bst];
    }
    return p;
}

// d[q] holds sum j = lane + 32q (the hc*(hc+2) dots, then the sum of squares) in every lane that
// owns one. Every lane must enter: the gathers are shuffles.
template <int HC>
__device__ __forceinline__ void mix_finish(const float (&d)[(HC * (HC + 2) + 32) / 32], int lane,
                                           long row, const MixOut& o, const MixPre<HC>& pr) {
    constexpr int MIX = HC * (HC + 2), Q = (MIX + 32) / 32, NN = HC * HC, NE = (NN + 31) / 32;
    const float sq = __shfl(d[MIX / 32], MIX % 32, 32);
    const float inv = 1.0f / sqrtf(sq / (float)o.width + o.eps);
    float cf[Q];
#pragma unroll
    for (int q = 0; q < Q; ++q) cf[q] = d[q] * inv;
    auto coeff = [&](int j) {
        float r = 0.0f;
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            const float t = __shfl(cf[q], j & 31, 32);
            if ((j >> 5) == q) r = t;
        }
        return r;
    };
    const float s0 = pr.s0, s1 = pr.s1, s2 = pr.s2;
    const int jl = lane < HC ? lane : 0;
    const float cpre = coeff(jl), cpost = coeff(HC + jl);
    const float zpre = -(cpre * s0 + pr.bpre), z = cpost * s1 + pr.bpost;
    float c[NE];
    int rb[NE], ck[NE];
#pragma unroll
    for (int u = 0; u < NE; ++u) {
        const int e = lane + 32 * u, ee = e < NN ? e : 0;
        rb[u] = ee / HC * HC;
        ck[u] = ee % HC;
        const float cq = coeff(2 * HC + ee);
        c[u] = e < NN ? cq * s2 + pr.bc[u] : 0.0f;
    }
    auto get = [&](int idx) {
        float r = 0.0f;
#pragma unroll
        for (int u = 0; u < NE; ++u) {
            const float t = __shfl(c[u], idx & 31, 32);
            if ((idx >> 5) == u) r = t;
        }
        return r;
    };
    {
        float mx[NE], sum[NE];
#pragma unroll
        for (int u = 0; u < NE; ++u) {
            mx[u] = -INFINITY;
#pragma unroll
            for (int k = 0; k < HC; ++k) mx[u] = mhc_max(mx[u], get(rb[u] + k));
        }
        float ex[2 + NE];  // every lane's three exps (pre and post kept on hc lanes)
        ex[0] = zpre;
        ex[1] = -z;
#pragma unroll
        for (int u = 0; u < NE; ++u) ex[2 + u] = c[u] - mx[u];
        // r4d batches these through its float-float fast table; the table is documented bit for
        // bit identical to the double routine, so the per-value double routine is the same bits.
        for (int u = 0; u < 2 + NE; ++u) ex[u] = mhc_exp(ex[u]);
        if (lane < HC) {
            const float pj = 1.0f / (1.0f + ex[0]) + o.heps;
            o.post[row * o.pop + lane * o.pos] = 2.0f / (1.0f + ex[1]);
            o.pre[row * o.prp + lane * o.prs] = pj;
        }
#pragma unroll
        for (int u = 0; u < NE; ++u) c[u] = ex[2 + u];
#pragma unroll
        for (int u = 0; u < NE; ++u) {
            sum[u] = 0.0f;
#pragma unroll
            for (int k = 0; k < HC; ++k) sum[u] += get(rb[u] + k);
        }
#pragma unroll
        for (int u = 0; u < NE; ++u) c[u] = c[u] / sum[u] + o.heps;
    }
    for (int it = 0; it < o.iters; ++it) {
        float sum[NE];
        if (it) {
#pragma unroll
            for (int u = 0; u < NE; ++u) {
                sum[u] = 0.0f;
#pragma unroll
                for (int k = 0; k < HC; ++k) sum[u] += get(rb[u] + k);
            }
#pragma unroll
            for (int u = 0; u < NE; ++u) c[u] /= sum[u] + o.heps;
        }
#pragma unroll
        for (int u = 0; u < NE; ++u) {
            sum[u] = 0.0f;
#pragma unroll
            for (int j = 0; j < HC; ++j) sum[u] += get(j * HC + ck[u]);
        }
#pragma unroll
        for (int u = 0; u < NE; ++u) c[u] /= sum[u] + o.heps;
    }
#pragma unroll
    for (int u = 0; u < NE; ++u) {
        const int e = lane + 32 * u;
        if (e < NN) o.comb[row * o.cp + (long)e * o.cs] = c[u];
    }
}

// The same partials at decode heights: the WV waves of a workgroup take the same R rows of one
// chunk and split its hc*(hc+2) dots between them (wave w forms dots w, w+WV, ..; wave
// hc*(hc+2) % WV also the sum of squares), each walked as mix_chunk walks it (lane L the columns
// L, L+32, .. in order, each product added unfused), so a partial is the same sum in the same
// order whichever wave forms it, for any R, WV and row count. A wave's loads for TS column steps
// go out before their adds.
constexpr int kMixSteps = 8;

template <int HC, int R, int WV, int TS>
__global__ __launch_bounds__(32 * WV) void mix_split_kernel(const uint16_t* h, long hp,
                                                            const float* fn, long fp, float* part,
                                                            int width, int chunks, long rows) {
    constexpr int MIX = HC * (HC + 2), S = MIX + 1, JW = (MIX + WV - 1) / WV;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, chunk = blockIdx.x;
    const int c0 = chunk * kMixCols;
    const float* wr[JW];  // a slot past the last dot walks row 0 and is dropped
#pragma unroll
    for (int q = 0; q < JW; ++q) {
        const int j = wave + WV * q;
        wr[q] = fn + (long)(j < MIX ? j : 0) * fp;
    }
    for (long g = blockIdx.y; g * R < rows; g += gridDim.y) {
        const long r0 = g * R;
        const int nr = (int)(rows - r0 < R ? rows - r0 : R);
        const uint16_t* hr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) hr[r] = h + (r0 + (r < nr ? r : 0)) * hp;
        float acc[JW + 1][R];  // [JW]: the sum of squares
#pragma unroll
        for (int q = 0; q <= JW; ++q)
#pragma unroll
            for (int r = 0; r < R; ++r) acc[q][r] = 0.0f;
        auto walk = [&](auto full, auto sq) {
            constexpr bool FULL = decltype(full)::value, SQ = decltype(sq)::value;
#pragma unroll 1  // unrolled, the loads of every step went up front and spilled
            for (int t0 = 0; t0 < kMixCols / 32; t0 += TS) {
                float v[TS][R], w[TS][JW];
#pragma unroll
                for (int u = 0; u < TS; ++u) {
                    const int col = c0 + (t0 + u) * 32 + lane;
                    const bool in = FULL || col < width;
                    const int cc = in ? col : 0;  // a valid address; the value is replaced by 0
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const float x = mhc_bf(hr[r][cc]);
                        v[u][r] = in && r < nr ? x : 0.0f;
                    }
#pragma unroll
                    for (int q = 0; q < JW; ++q) {
                        const float x = wr[q][cc];
                        w[u][q] = in ? x : 0.0f;
                    }
                }
#pragma unroll
                for (int u = 0; u < TS; ++u) {
#pragma unroll
                    for (int q = 0; q < JW; ++q)
#pragma unroll
                        for (int r = 0; r < R; ++r) acc[q][r] += v[u][r] * w[u][q];
                    if (SQ)
#pragma unroll
                        for (int r = 0; r < R; ++r) acc[JW][r] += v[u][r] * v[u][r];
                }
            }
        };
        const bool full = c0 + kMixCols <= width, sq = wave == MIX % WV;
        if (full) {
            if (sq) walk(std::true_type{}, std::true_type{});
            else walk(std::true_type{}, std::false_type{});
        } else {
            if (sq) walk(std::false_type{}, std::true_type{});
            else walk(std::false_type{}, std::false_type{});
        }
#pragma unroll
        for (int q = 0; q <= JW; ++q) {
            const int j = q < JW ? wave + WV * q : MIX;
            if (q < JW ? j >= MIX : !sq) continue;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float s = mhc_wave_sum(acc[q][r]);
                if (!lane && r < nr) part[((r0 + r) * S + j) * chunks + chunk] = s;
            }
        }
    }
}

template <int HC>
__device__ __forceinline__ void mix_finish_run(const float* part, int chunks, MixOut o, long rows) {
    constexpr int MIX = HC * (HC + 2), Q = (MIX + 32) / 32, CU = 32;
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const MixPre<HC> pr = mix_pre<HC>(lane, o);
    const bool vec = (chunks & 3) == 0 && ((uintptr_t)part & 15) == 0;
    float d[Q];
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        const int j = lane + 32 * q;
        const float* p = part + (row * (MIX + 1) + (j <= MIX ? j : 0)) * chunks;
        float s = 0.0f;
        if (vec) {  // CU chunks a batch as CU/4 16-byte loads, then their adds in chunk order
            for (int c = 0; c < chunks; c += CU) {
                float4 t[CU / 4];
#pragma unroll
                for (int u = 0; u < CU / 4; ++u)
                    t[u] = reinterpret_cast<const float4*>(p + c)[c + 4 * u < chunks ? u : 0];
#pragma unroll
                for (int u = 0; u < CU / 4; ++u) {
                    const float e[4] = { t[u].x, t[u].y, t[u].z, t[u].w };
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        if (c + 4 * u + k < chunks) s += e[k];
                }
            }
        } else {
            for (int c = 0; c < chunks; c += CU) {
                float t[CU];
#pragma unroll
                for (int u = 0; u < CU; ++u) t[u] = p[c + u < chunks ? c + u : c];
#pragma unroll
                for (int u = 0; u < CU; ++u)
                    if (c + u < chunks) s += t[u];
            }
        }
        d[q] = j <= MIX ? s : 0.0f;
    }
    mix_finish<HC>(d, lane, row, o, pr);
}
template <int HC>
__global__ __launch_bounds__(128) void mix_finish_kernel(const float* part, int chunks, MixOut o,
                                                         long rows) {
    mix_finish_run<HC>(part, chunks, o, rows);
}

// Without scratch: one wave a row, the chunks in order, the same partials and the same sums.
template <int HC>
__device__ __forceinline__ void mix_fused_run(const uint16_t* h, long hp, const float* fn, long fp,
                                              int chunks, MixOut o, long rows) {
    constexpr int MIX = HC * (HC + 2), Q = (MIX + 32) / 32;
    const int lane = threadIdx.x & 31;
    const long row = (long)blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const MixPre<HC> pr = mix_pre<HC>(lane, o);
    float tot[MIX + 1];
#pragma unroll
    for (int j = 0; j <= MIX; ++j) tot[j] = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        float acc[MIX + 1][1];
        mix_chunk<HC, 1>(h, hp, fn, fp, o.width, row, 1, c, lane, acc);
#pragma unroll
        for (int j = 0; j <= MIX; ++j) tot[j] += mhc_wave_sum(acc[j][0]);
    }
    float d[Q];
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        d[q] = 0.0f;
#pragma unroll
        for (int j = 0; j <= MIX; ++j)
            if (j == lane + 32 * q) d[q] = tot[j];
    }
    mix_finish<HC>(d, lane, row, o, pr);
}
template <int HC>
__global__ __launch_bounds__(128) void mix_fused_kernel(const uint16_t* h, long hp, const float* fn,
                                                        long fp, int chunks, MixOut o, long rows) {
    mix_fused_run<HC>(h, hp, fn, fp, chunks, o, rows);
}

long mix_chunks(long width) { return (width + kMixCols - 1) / kMixCols; }

template <int HC>
int mix_emit(RadStream stream, const RadTensor& h, const RadTensor& fn, const MixOut& o, long rows,
             void* scratch, int64_t scratch_bytes) {
    constexpr int MIX = HC * (HC + 2);
    const long chunks = mix_chunks(o.width);
    const int64_t need = (int64_t)rows * chunks * (MIX + 1) * (int64_t)sizeof(float);
    const unsigned fin = (unsigned)((rows + 3) / 4);
    if (scratch && scratch_bytes >= need) {
        float* part = (float*)scratch;
        // Rows a wave keeps (its sums' registers), and the fastest split per height: one row up
        // to 8, four rows 4 steps up to 24, then eight. (r4d's R4D_EMIT is an expression; this
        // unit's MHC_EMIT is a statement, so the split assigns a status instead of a ternary.)
        constexpr int RB = HC <= 4 ? 8 : HC <= 6 ? 4 : 2, RM = RB < 4 ? RB : 4;
        int rc = RAD_OK;
#define MIX_SPLIT(RS, TS)                                                                      \
    do {                                                                                       \
        mix_split_kernel<HC, RS, 8, TS>                                                       \
            <<<dim3((unsigned)chunks, mhc_grid_rows((rows + (RS) - 1) / (RS))), dim3(256),    \
              0, (hipStream_t)stream>>>((const uint16_t*)h.data, (long)h.stride[0],           \
                                        (const float*)fn.data, (long)fn.stride[0], part,      \
                                        o.width, (int)chunks, rows);                           \
        if (hipGetLastError() != hipSuccess) rc = RAD_E_DEVICE;                                \
    } while (0)
        if (rows <= 8) MIX_SPLIT(1, kMixSteps);
        else if (rows <= 24) MIX_SPLIT(RM, 4);
        else MIX_SPLIT(RB, 4);
#undef MIX_SPLIT
        if (rc < 0) return rc;
        MHC_EMIT(stream, (mix_finish_kernel<HC>), dim3(fin), dim3(128),
                 (const float*)part, (int)chunks, o, rows);
        return RAD_OK;
    }
    MHC_EMIT(stream, (mix_fused_kernel<HC>), dim3(fin), dim3(128),
             (const uint16_t*)h.data, (long)h.stride[0], (const float*)fn.data,
             (long)fn.stride[0], (int)chunks, o, rows);
    return RAD_OK;
}

bool mix_params(const RadArgs* a, long* n, long* hc, long* iters, float* eps, float* heps) {
    *n = (long)r3d_geti_or(a, "n", 0);
    *hc = (long)r3d_geti_or(a, "hc", 0);
    *iters = (long)r3d_geti_or(a, "iterations", 0);
    *eps = (float)r3d_getf(a, "eps", 0);
    *heps = (float)r3d_getf(a, "hc_eps", 0);
    return *n > 0 && *hc >= 2 && *hc <= 8 && *iters >= 1 && *iters <= 256 &&
           *hc * *n <= (1L << 30) && std::isfinite(*eps) && std::isfinite(*heps) && *eps > 0 &&
           *heps >= 0;
}

int mhc_mix_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 7) return RAD_E_INVAL;
    long n, hc, iters;
    float eps, heps;
    if (!mix_params(a, &n, &hc, &iters, &eps, &heps)) return R3D_NO(RAD_E_SHAPE);
    const RadTensor &h = a->t[0], &fn = a->t[1], &sc = a->t[2], &bs = a->t[3];
    const RadTensor &pre = a->t[4], &post = a->t[5], &comb = a->t[6];
    const long width = hc * n, mix = hc * (hc + 2);
    if (h.rank != 2 || h.shape[0] < 1) return R3D_NO(RAD_E_SHAPE);
    const long rows = h.shape[0];
    if (h.dtype != RAD_BF16 || fn.dtype != RAD_F32 || sc.dtype != RAD_F32 || bs.dtype != RAD_F32 ||
        pre.dtype != RAD_F32 || post.dtype != RAD_F32 || comb.dtype != RAD_F32)
        return R3D_NO(RAD_E_DTYPE);
    if (!mhc_mat(h, RAD_BF16, rows, width) || !mhc_mat(fn, RAD_F32, mix, width) || !sc.data ||
        sc.rank != 1 || sc.shape[0] != 3 || !bs.data || bs.rank != 1 || bs.shape[0] != mix ||
        !mhc_mat_s(pre, RAD_F32, rows, hc) || !mhc_mat_s(post, RAD_F32, rows, hc) ||
        !mhc_mat_s(comb, RAD_F32, rows, hc * hc))
        return R3D_NO(RAD_E_SHAPE);
    MixOut o;
    o.scale = (const float*)sc.data;
    o.sst = (long)sc.stride[0];
    o.base = (const float*)bs.data;
    o.bst = (long)bs.stride[0];
    o.pre = (float*)pre.data;
    o.prp = (long)pre.stride[0];
    o.prs = (long)pre.stride[1];
    o.post = (float*)post.data;
    o.pop = (long)post.stride[0];
    o.pos = (long)post.stride[1];
    o.comb = (float*)comb.data;
    o.cp = (long)comb.stride[0];
    o.cs = (long)comb.stride[1];
    o.width = (int)width;
    o.iters = (int)iters;
    o.eps = eps;
    o.heps = heps;
    switch (hc) {
        case 2: return mix_emit<2>(stream, h, fn, o, rows, a->scratch, a->scratch_bytes);
        case 3: return mix_emit<3>(stream, h, fn, o, rows, a->scratch, a->scratch_bytes);
        case 4: return mix_emit<4>(stream, h, fn, o, rows, a->scratch, a->scratch_bytes);
        case 5: return mix_emit<5>(stream, h, fn, o, rows, a->scratch, a->scratch_bytes);
        case 6: return mix_emit<6>(stream, h, fn, o, rows, a->scratch, a->scratch_bytes);
        case 7: return mix_emit<7>(stream, h, fn, o, rows, a->scratch, a->scratch_bytes);
        case 8: return mix_emit<8>(stream, h, fn, o, rows, a->scratch, a->scratch_bytes);
        default: return R3D_NO(RAD_E_SHAPE);
    }
}

/* ==================================================================== mhc_collapse
 * One column a thread (eight with 16-byte rows), the streams summed from zero in order. */

__device__ __forceinline__ void collapse_run(const uint16_t* h, long hp, const float* pre, long pp,
                                             long ps, uint16_t* x, long xp, int n,
                                             int hc, long rows) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    for (long r = blockIdx.y; r < rows; r += gridDim.y) {
        float v = 0;
        for (int j = 0; j < hc; ++j) v += pre[r * pp + j * ps] * mhc_bf(h[r * hp + (long)j * n + i]);
        x[r * xp + i] = mhc_bf16(v);
    }
}
__global__ __launch_bounds__(256) void collapse_kernel(const uint16_t* h, long hp,
                                                       const float* pre, long pp, long ps,
                                                       uint16_t* x, long xp, int n,
                                                       int hc, long rows) {
    collapse_run(h, hp, pre, pp, ps, x, xp, n, hc, rows);
}

__device__ __forceinline__ void collapse_vec_run(const uint16_t* h, long hp, const float* pre,
                                                 long pp, long ps, uint16_t* x, long xp, int n,
                                                 int hc, long rows) {
    const int i = (blockIdx.x * 256 + threadIdx.x) * 8;
    if (i >= n) return;
    for (long r = blockIdx.y; r < rows; r += gridDim.y) {
        float v[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (int j = 0; j < hc; ++j) {
            const float pj = pre[r * pp + j * ps];
            const uint4 q = *reinterpret_cast<const uint4*>(h + r * hp + (long)j * n + i);
            const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] += pj * mhc_bf((uint16_t)(w[e >> 1] >> (16 * (e & 1))));
        }
        uint32_t o[4];
#pragma unroll
        for (int e = 0; e < 4; ++e)
            o[e] = (uint32_t)mhc_bf16(v[2 * e]) | ((uint32_t)mhc_bf16(v[2 * e + 1]) << 16);
        *reinterpret_cast<uint4*>(x + r * xp + i) = uint4{ o[0], o[1], o[2], o[3] };
    }
}
__global__ __launch_bounds__(256) void collapse_vec_kernel(const uint16_t* h, long hp,
                                                           const float* pre, long pp, long ps,
                                                           uint16_t* x, long xp, int n,
                                                           int hc, long rows) {
    collapse_vec_run(h, hp, pre, pp, ps, x, xp, n, hc, rows);
}

int mhc_collapse_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const long n = (long)r3d_geti_or(a, "n", 0), hc = (long)r3d_geti_or(a, "hc", 0);
    if (n <= 0 || hc < 2 || hc > 8 || hc * n > INT_MAX) return R3D_NO(RAD_E_SHAPE);
    const RadTensor &h = a->t[0], &pre = a->t[1], &x = a->t[2];
    if (h.rank != 2 || h.shape[0] < 1) return R3D_NO(RAD_E_SHAPE);
    const long rows = h.shape[0];
    if (h.dtype != RAD_BF16 || pre.dtype != RAD_F32 || x.dtype != RAD_BF16)
        return R3D_NO(RAD_E_DTYPE);
    if (!mhc_mat(h, RAD_BF16, rows, hc * n) || !mhc_mat_s(pre, RAD_F32, rows, hc) ||
        !mhc_mat(x, RAD_BF16, rows, n))
        return R3D_NO(RAD_E_SHAPE);
    const auto al16 = [](const RadTensor& t) {
        return ((uintptr_t)t.data & 15) == 0 && t.stride[0] % 8 == 0;
    };
    if (n % 8 == 0 && al16(h) && al16(x))
        MHC_EMIT(stream, collapse_vec_kernel,
                 dim3((unsigned)((n / 8 + 255) / 256), mhc_grid_rows(rows)), dim3(256),
                 (const uint16_t*)h.data, (long)h.stride[0], (const float*)pre.data,
                 (long)pre.stride[0], (long)pre.stride[1], (uint16_t*)x.data,
                 (long)x.stride[0], (int)n, (int)hc, rows);
    else
        MHC_EMIT(stream, collapse_kernel,
                 dim3((unsigned)((n + 255) / 256), mhc_grid_rows(rows)), dim3(256),
                 (const uint16_t*)h.data, (long)h.stride[0], (const float*)pre.data,
                 (long)pre.stride[0], (long)pre.stride[1], (uint16_t*)x.data,
                 (long)x.stride[0], (int)n, (int)hc, rows);
    return RAD_OK;
}

/* ==================================================================== the fused norms
 * mhc_collapse_rmsnorm and mhc_post_collapse_rmsnorm: rmsnorm's grid and width (r3d_mhc_act_threads),
 * a thread owning columns i = tid + k*THR (the norm's own split). The norm is rmsnorm_bf16's:
 * the same block_sum, rsqrtf, product order and plain f32_to_bf16 (no NaN quieting there). */

constexpr uint32_t kFzWave = 32;
// Columns a thread loads ahead per batch in the fused norms (rows of up to kFzCols * width stay in registers).
constexpr int kFzCols = 4;

// r4d_model_bf16.hip's block_sum: the wave butterfly, then the waves' sums in order from zero.
template <uint32_t NW>
__device__ __forceinline__ float fz_block_sum(float v, float* lds) {
    v = mhc_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kFzWave - 1), wave = threadIdx.x / kFzWave;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

/* mhc_collapse_rmsnorm: a thread collapses each of its columns (the streams from zero in order,
 * collapse_kernel's sum), stores it and folds the stored bf16 into the sum of squares in that
 * order. Loads go out a batch of kFzCols columns at a time; when the row is one batch
 * (n <= kFzCols * THR) the collapsed values and gains stay in registers across the barrier, else
 * the second pass re-reads what this thread stored. HCM: streams loaded a column (4 or 8). */
template <bool WF32, uint32_t THR, int HCM>
__device__ __forceinline__ void collapse_norm_run(const uint16_t* __restrict__ h, long hp,
                                                  const float* __restrict__ pre, long pp, long pst,
                                                  uint16_t* __restrict__ x, uint32_t x_ld,
                                                  const void* __restrict__ w,
                                                  uint16_t* __restrict__ y, uint32_t y_ld,
                                                  uint32_t n, int hc, float eps, float wadd,
                                                  float mult, uint32_t M) {
    __shared__ float lds[THR / kFzWave];
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint16_t* __restrict__ hr = h + (long)m * hp;
    const float* __restrict__ pr = pre + (long)m * pp;
    uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    float pj[HCM];
#pragma unroll
    for (int j = 0; j < HCM; ++j) pj[j] = pr[(long)(j < hc ? j : hc - 1) * pst];
    const bool one = n <= (uint32_t)kFzCols * THR;
    float xv[kFzCols], gv[kFzCols];
    float ss = 0.0f;
#pragma unroll 1
    for (uint32_t i0 = threadIdx.x; i0 < n; i0 += (uint32_t)kFzCols * THR) {
        uint32_t hv[kFzCols][HCM];
#pragma unroll
        for (int c = 0; c < kFzCols; ++c) {
            const uint32_t i = min(i0 + (uint32_t)c * THR, n - 1);
#pragma unroll
            for (int j = 0; j < HCM; ++j) hv[c][j] = hr[(long)(j < hc ? j : hc - 1) * n + i];
            gv[c] = WF32 ? ((const float*)w)[i] : mhc_bf16_to_f32(((const uint16_t*)w)[i]);
        }
#pragma unroll
        for (int c = 0; c < kFzCols; ++c) {
            const uint32_t i = i0 + (uint32_t)c * THR;
            float v = 0;
#pragma unroll
            for (int j = 0; j < HCM; ++j)
                if (j < hc) v += pj[j] * mhc_bf((uint16_t)hv[c][j]);
            const uint16_t b = mhc_bf16(v);
            xv[c] = mhc_bf16_to_f32(b);
            if (i < n) {
                xr[i] = b;
                ss += xv[c] * xv[c];
            }
        }
    }
    ss = fz_block_sum<THR / kFzWave>(ss, lds);
    const float s = rsqrtf(ss / (float)n + eps);
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    if (one) {
#pragma unroll
        for (int c = 0; c < kFzCols; ++c) {
            const uint32_t i = threadIdx.x + (uint32_t)c * THR;
            if (i < n) yr[i] = mhc_f32_to_bf16(xv[c] * s * (gv[c] + wadd) * mult);
        }
        return;
    }
#pragma unroll 1
    for (uint32_t i0 = threadIdx.x; i0 < n; i0 += (uint32_t)kFzCols * THR) {
        uint16_t xb[kFzCols];
#pragma unroll
        for (int c = 0; c < kFzCols; ++c) {
            const uint32_t i = min(i0 + (uint32_t)c * THR, n - 1);
            xb[c] = xr[i];
            gv[c] = WF32 ? ((const float*)w)[i] : mhc_bf16_to_f32(((const uint16_t*)w)[i]);
        }
#pragma unroll
        for (int c = 0; c < kFzCols; ++c) {
            const uint32_t i = i0 + (uint32_t)c * THR;
            if (i < n) yr[i] = mhc_f32_to_bf16(mhc_bf16_to_f32(xb[c]) * s * (gv[c] + wadd) * mult);
        }
    }
}
template <bool WF32, uint32_t THR, int HCM>
__global__ __launch_bounds__(THR) void collapse_norm_kernel(const uint16_t* __restrict__ h, long hp,
                                                            const float* __restrict__ pre, long pp,
                                                            long pst, uint16_t* __restrict__ x,
                                                            uint32_t x_ld,
                                                            const void* __restrict__ w,
                                                            uint16_t* __restrict__ y, uint32_t y_ld,
                                                            uint32_t n, int hc, float eps,
                                                            float wadd, float mult, uint32_t M) {
    collapse_norm_run<WF32, THR, HCM>(h, hp, pre, pp, pst, x, x_ld, w, y, y_ld, n, hc, eps, wadd,
                                      mult, M);
}

/* mhc_post_collapse_rmsnorm: collapse_norm_kernel with mhc_post in front, column-local. For each
 * of its columns a thread forms every output stream k (from zero, comb[j][k] * h[j] over the
 * source streams in order, then + post[k] * x, plain f32_to_bf16), stores it, and collapses the
 * stored values; the norm is collapse_norm_kernel's. */
template <bool WF32, uint32_t THR, int HCM>
__device__ __forceinline__ void post_collapse_norm_run(
    const uint16_t* __restrict__ xin, long xp, const uint16_t* __restrict__ h, long hp,
    const float* __restrict__ post, long ptp, const float* __restrict__ comb, long cbp,
    uint16_t* __restrict__ out, long op, const float* __restrict__ pre, long pp, long pst,
    uint16_t* __restrict__ x, uint32_t x_ld, const void* __restrict__ w, uint16_t* __restrict__ y,
    uint32_t y_ld, uint32_t n, int hc, float eps, float wadd, float mult, uint32_t M) {
    __shared__ float lds[THR / kFzWave];
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint16_t* __restrict__ xir = xin + (long)m * xp;
    const uint16_t* __restrict__ hr = h + (long)m * hp;
    uint16_t* __restrict__ orow = out + (long)m * op;
    const float* __restrict__ pr = pre + (long)m * pp;
    uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    float pj[HCM], pk[HCM], cb[HCM][HCM];
#pragma unroll
    for (int k = 0; k < HCM; ++k) {
        const int kk = k < hc ? k : hc - 1;
        pj[k] = pr[(long)kk * pst];
        pk[k] = post[(long)m * ptp + kk];
#pragma unroll
        for (int j = 0; j < HCM; ++j) cb[j][k] = comb[(long)m * cbp + (j < hc ? j : hc - 1) * hc + kk];
    }
    const bool one = n <= (uint32_t)kFzCols * THR;
    float xv[kFzCols], gv[kFzCols];
    float ss = 0.0f;
#pragma unroll 1
    for (uint32_t i0 = threadIdx.x; i0 < n; i0 += (uint32_t)kFzCols * THR) {
        uint32_t hv[kFzCols][HCM], xi[kFzCols];
#pragma unroll
        for (int c = 0; c < kFzCols; ++c) {
            const uint32_t i = min(i0 + (uint32_t)c * THR, n - 1);
#pragma unroll
            for (int j = 0; j < HCM; ++j) hv[c][j] = hr[(long)(j < hc ? j : hc - 1) * n + i];
            xi[c] = xir[i];
            gv[c] = WF32 ? ((const float*)w)[i] : mhc_bf16_to_f32(((const uint16_t*)w)[i]);
        }
#pragma unroll
        for (int c = 0; c < kFzCols; ++c) {
            const uint32_t i = i0 + (uint32_t)c * THR;
            float v = 0;
#pragma unroll
            for (int k = 0; k < HCM; ++k) {
                if (k >= hc) continue;
                float u = 0;
#pragma unroll
                for (int j = 0; j < HCM; ++j)
                    if (j < hc) u += cb[j][k] * mhc_bf16_to_f32((uint16_t)hv[c][j]);
                u += pk[k] * mhc_bf16_to_f32((uint16_t)xi[c]);
                const uint16_t o = mhc_f32_to_bf16(u);
                if (i < n) orow[(long)k * n + i] = o;
                v += pj[k] * mhc_bf(o);
            }
            const uint16_t b = mhc_bf16(v);
            xv[c] = mhc_bf16_to_f32(b);
            if (i < n) {
                xr[i] = b;
                ss += xv[c] * xv[c];
            }
        }
    }
    ss = fz_block_sum<THR / kFzWave>(ss, lds);
    const float s = rsqrtf(ss / (float)n + eps);
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    if (one) {
#pragma unroll
        for (int c = 0; c < kFzCols; ++c) {
            const uint32_t i = threadIdx.x + (uint32_t)c * THR;
            if (i < n) yr[i] = mhc_f32_to_bf16(xv[c] * s * (gv[c] + wadd) * mult);
        }
        return;
    }
#pragma unroll 1
    for (uint32_t i0 = threadIdx.x; i0 < n; i0 += (uint32_t)kFzCols * THR) {
        uint16_t xb[kFzCols];
#pragma unroll
        for (int c = 0; c < kFzCols; ++c) {
            const uint32_t i = min(i0 + (uint32_t)c * THR, n - 1);
            xb[c] = xr[i];
            gv[c] = WF32 ? ((const float*)w)[i] : mhc_bf16_to_f32(((const uint16_t*)w)[i]);
        }
#pragma unroll
        for (int c = 0; c < kFzCols; ++c) {
            const uint32_t i = i0 + (uint32_t)c * THR;
            if (i < n) yr[i] = mhc_f32_to_bf16(mhc_bf16_to_f32(xb[c]) * s * (gv[c] + wadd) * mult);
        }
    }
}
template <bool WF32, uint32_t THR, int HCM>
__global__ __launch_bounds__(THR) void post_collapse_norm_kernel(
    const uint16_t* __restrict__ xin, long xp, const uint16_t* __restrict__ h, long hp,
    const float* __restrict__ post, long ptp, const float* __restrict__ comb, long cbp,
    uint16_t* __restrict__ out, long op, const float* __restrict__ pre, long pp, long pst,
    uint16_t* __restrict__ x, uint32_t x_ld, const void* __restrict__ w, uint16_t* __restrict__ y,
    uint32_t y_ld, uint32_t n, int hc, float eps, float wadd, float mult, uint32_t M) {
    post_collapse_norm_run<WF32, THR, HCM>(xin, xp, h, hp, post, ptp, comb, cbp, out, op, pre, pp,
                                           pst, x, x_ld, w, y, y_ld, n, hc, eps, wadd, mult, M);
}

// h [M, hc*n], pre [M, hc] f32, x [M, n] (the collapsed row, stored), w, y (rows as rmsnorm).
int collapse_norm_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const long n = (long)r3d_geti_or(a, "n", 0), hc = (long)r3d_geti_or(a, "hc", 0);
    if (n <= 0 || hc < 2 || hc > 8 || hc * n > INT_MAX) return R3D_NO(RAD_E_SHAPE);
    const RadTensor &h = a->t[0], &pre = a->t[1], &x = a->t[2], &w = a->t[3], &y = a->t[4];
    if (!w.data || !y.data) return R3D_NO(RAD_E_INVAL);
    if (h.rank != 2 || h.shape[0] < 1) return R3D_NO(RAD_E_SHAPE);
    const long rows = h.shape[0];
    if (h.dtype != RAD_BF16 || pre.dtype != RAD_F32 || x.dtype != RAD_BF16 || y.dtype != RAD_BF16)
        return R3D_NO(RAD_E_DTYPE);
    if (!mhc_mat(h, RAD_BF16, rows, hc * n) || !mhc_mat_s(pre, RAD_F32, rows, hc) ||
        !mhc_mat(x, RAD_BF16, rows, n))
        return R3D_NO(RAD_E_SHAPE);
    if (!r3d_contig(&w)) return R3D_NO(RAD_E_STRIDE);
    if (w.dtype != RAD_F32 && w.dtype != RAD_BF16) return R3D_NO(RAD_E_DTYPE);
    if (r3d_numel(&w) < n) return R3D_NO(RAD_E_SHAPE);
    long long My = 0;
    const long long y_ld = r3d_rows_pitch(&y, n, &My);
    if (y_ld < 0) return R3D_NO(RAD_E_STRIDE);
    if (My < rows || rows > INT_MAX) return R3D_NO(RAD_E_SHAPE);
    const float eps = (float)r3d_getf(a, "eps", 1e-6), wadd = (float)r3d_getf(a, "wadd", 0.0);
    const float mult = (float)r3d_getf(a, "mult", 1.0);
    const int thr = r3d_mhc_act_threads((int)rows, (int)n);
#define FZ_CN(WF, T, HM)                                                                        \
    MHC_EMIT(stream, (collapse_norm_kernel<WF, T, HM>),                                        \
             dim3(r3d_mhc_cliff_rows((uint32_t)rows, 1, T / kFzWave)), dim3(T),                    \
             (const uint16_t*)h.data, (long)h.stride[0], (const float*)pre.data,                \
             (long)pre.stride[0], (long)pre.stride[1], (uint16_t*)x.data,                       \
             (uint32_t)x.stride[0], (const void*)w.data, (uint16_t*)y.data, (uint32_t)y_ld,     \
             (uint32_t)n, (int)hc, eps, wadd, mult, (uint32_t)rows)
#define FZ_CN_T(WF, HM)                                                                        \
    do {                                                                                       \
        if (thr == 1024) { FZ_CN(WF, 1024, HM); return RAD_OK; }                               \
        if (thr == 512) { FZ_CN(WF, 512, HM); return RAD_OK; }                                 \
        FZ_CN(WF, 256, HM); return RAD_OK;                                                     \
    } while (0)
#define FZ_CN_W(WF)                                                                             \
    do { if (hc <= 4) FZ_CN_T(WF, 4); FZ_CN_T(WF, 8); } while (0)
    if (w.dtype == RAD_F32) FZ_CN_W(true);
    FZ_CN_W(false);
#undef FZ_CN_W
#undef FZ_CN_T
#undef FZ_CN
}

/* x [M, n], h [M, hc*n], post [M, hc], comb [M, hc*hc] f32 -> out [M, hc*n] (mhc_post_bf16's
 * checks: n <= 16384, out not h); pre, xc, w, y as mhc_collapse_rmsnorm. */
int post_collapse_norm_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return RAD_E_INVAL;
    const long n = (long)r3d_geti_or(a, "n", 0), hc = (long)r3d_geti_or(a, "hc", 0);
    if (n <= 0 || n > 16384 || hc < 2 || hc > 8) return R3D_NO(RAD_E_SHAPE);
    const RadTensor &xi = a->t[0], &h = a->t[1], &po = a->t[2], &cb = a->t[3], &o = a->t[4];
    const RadTensor &pre = a->t[5], &x = a->t[6], &w = a->t[7], &y = a->t[8];
    if (!w.data || !y.data) return R3D_NO(RAD_E_INVAL);
    if (xi.rank != 2 || xi.shape[0] < 1 || xi.shape[0] > 65535) return R3D_NO(RAD_E_SHAPE);
    const long rows = xi.shape[0];
    if (xi.dtype != RAD_BF16 || h.dtype != RAD_BF16 || po.dtype != RAD_F32 || cb.dtype != RAD_F32 ||
        o.dtype != RAD_BF16 || pre.dtype != RAD_F32 || x.dtype != RAD_BF16 || y.dtype != RAD_BF16)
        return R3D_NO(RAD_E_DTYPE);
    if (!mhc_mat(xi, RAD_BF16, rows, n) || !mhc_mat(h, RAD_BF16, rows, hc * n) ||
        !mhc_mat(po, RAD_F32, rows, hc) || !mhc_mat(cb, RAD_F32, rows, hc * hc) ||
        !mhc_mat(o, RAD_BF16, rows, hc * n) || o.data == h.data || !mhc_mat_s(pre, RAD_F32, rows, hc) ||
        !mhc_mat(x, RAD_BF16, rows, n))
        return R3D_NO(RAD_E_SHAPE);
    if (!r3d_contig(&w)) return R3D_NO(RAD_E_STRIDE);
    if (w.dtype != RAD_F32 && w.dtype != RAD_BF16) return R3D_NO(RAD_E_DTYPE);
    if (r3d_numel(&w) < n) return R3D_NO(RAD_E_SHAPE);
    long long My = 0;
    const long long y_ld = r3d_rows_pitch(&y, n, &My);
    if (y_ld < 0) return R3D_NO(RAD_E_STRIDE);
    if (My < rows) return R3D_NO(RAD_E_SHAPE);
    const float eps = (float)r3d_getf(a, "eps", 1e-6), wadd = (float)r3d_getf(a, "wadd", 0.0);
    const float mult = (float)r3d_getf(a, "mult", 1.0);
    const int thr = r3d_mhc_act_threads((int)rows, (int)n);
#define FZ_PCN(WF, T, HM)                                                                       \
    MHC_EMIT(stream, (post_collapse_norm_kernel<WF, T, HM>),                                   \
             dim3(r3d_mhc_cliff_rows((uint32_t)rows, 1, T / kFzWave)), dim3(T),                    \
             (const uint16_t*)xi.data, (long)xi.stride[0], (const uint16_t*)h.data,             \
             (long)h.stride[0], (const float*)po.data, (long)po.stride[0],                      \
             (const float*)cb.data, (long)cb.stride[0], (uint16_t*)o.data, (long)o.stride[0],   \
             (const float*)pre.data, (long)pre.stride[0], (long)pre.stride[1],                  \
             (uint16_t*)x.data, (uint32_t)x.stride[0], (const void*)w.data, (uint16_t*)y.data,  \
             (uint32_t)y_ld, (uint32_t)n, (int)hc, eps, wadd, mult, (uint32_t)rows)
#define FZ_PCN_T(WF, HM)                                                                       \
    do {                                                                                      \
        if (thr == 1024) { FZ_PCN(WF, 1024, HM); return RAD_OK; }                             \
        if (thr == 512) { FZ_PCN(WF, 512, HM); return RAD_OK; }                               \
        FZ_PCN(WF, 256, HM); return RAD_OK;                                                   \
    } while (0)
#define FZ_PCN_W(WF)                                                                            \
    do { if (hc <= 4) FZ_PCN_T(WF, 4); FZ_PCN_T(WF, 8); } while (0)
    if (w.dtype == RAD_F32) FZ_PCN_W(true);
    FZ_PCN_W(false);
#undef FZ_PCN_W
#undef FZ_PCN_T
#undef FZ_PCN
}

}  // namespace

extern "C" int r3d_rad_mhc_mix(const RadArgs* a, RadStream s) { return mhc_mix_body(a, s); }
/* Partials of every chunk of every row of the band, so the projection spreads over workgroups. */
extern "C" int64_t r3d_rad_mhc_mix_scratch(const RadArgs* a) {
    const long long M = r3d_geti_or(a, "M", 0), n = r3d_geti_or(a, "n", 0);
    const long long hc = r3d_geti_or(a, "hc", 0);
    if (M < 1 || n < 1 || hc < 2 || hc > 8 || hc * n > (1LL << 30)) return 0;
    return (int64_t)(M * mix_chunks((long)(hc * n)) * (hc * (hc + 2) + 1) * (long long)sizeof(float));
}
extern "C" int r3d_rad_mhc_collapse(const RadArgs* a, RadStream s) { return mhc_collapse_body(a, s); }
extern "C" int r3d_rad_mhc_collapse_rmsnorm(const RadArgs* a, RadStream s) {
    return collapse_norm_body(a, s);
}
extern "C" int r3d_rad_mhc_post_collapse_rmsnorm(const RadArgs* a, RadStream s) {
    return post_collapse_norm_body(a, s);
}