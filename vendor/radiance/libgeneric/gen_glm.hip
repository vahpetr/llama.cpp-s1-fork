/* gen_glm.hip -- hardware-neutral gemm_nt_f32 and clamped/step SwiGLU (+ fp8 quant) kernels.
 * Shared across gfx9/gfx11/gfx12 with portable __shfl_xor and software E4M3 conversion. */
#include "gen_common.h"
#include "gen_chain.h"
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

template <bool WBF16>
struct GemmF32W {
    using val_t = float;
    static __device__ __forceinline__ float decode(float v) { return v; }
};
template <>
struct GemmF32W<true> {
    using val_t = uint16_t;
    static __device__ __forceinline__ float decode(uint16_t v) { return bf16_to_f32(v); }
};

template <int R, int C, int U, bool WBF16 = false>
__device__ __forceinline__ void
    gemm_nt_f32_tile_body(const uint16_t* x, const void* w_raw, float* y, long xp, long wp,
                          long yp, int m, int n, int k) {
    using W = GemmF32W<WBF16>;
    using w_t = typename W::val_t;
    const int lane = threadIdx.x & 31, c0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * C,
              r0 = blockIdx.y * R;
    if (c0 >= n) return;
    const uint16_t* xr[R];
    const w_t* w = (const w_t*)w_raw;
    const w_t* wc[C];
#pragma unroll
    for (int q = 0; q < R; ++q) xr[q] = x + (long)(r0 + q < m ? r0 + q : m - 1) * xp;
#pragma unroll
    for (int c = 0; c < C; ++c) wc[c] = w + (long)(c0 + c < n ? c0 + c : n - 1) * wp;
    float sum[R][C];
#pragma unroll
    for (int q = 0; q < R; ++q)
#pragma unroll
        for (int c = 0; c < C; ++c) sum[q][c] = 0;
    int j = lane;
    for (; j + 32 * (U - 1) < k; j += 32 * U) {
        w_t weight[U][C];
        uint16_t in[U][R];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int c = 0; c < C; ++c) weight[u][c] = wc[c][j + 32 * u];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int q = 0; q < R; ++q) in[u][q] = xr[q][j + 32 * u];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int q = 0; q < R; ++q) {
                const float v = bf16_to_f32(in[u][q]);
#pragma unroll
                for (int c = 0; c < C; ++c) sum[q][c] = fmaf(v, W::decode(weight[u][c]), sum[q][c]);
            }
    }
    for (; j < k; j += 32) {
#pragma unroll
        for (int q = 0; q < R; ++q) {
            const float v = bf16_to_f32(xr[q][j]);
#pragma unroll
            for (int c = 0; c < C; ++c) sum[q][c] = fmaf(v, W::decode(wc[c][j]), sum[q][c]);
        }
    }
#pragma unroll
    for (int q = 0; q < R; ++q)
#pragma unroll
        for (int c = 0; c < C; ++c)
            sum[q][c] = gen_wave_sum32(sum[q][c]);
    if (lane) return;
#pragma unroll
    for (int q = 0; q < R; ++q)
        if (r0 + q < m)
#pragma unroll
            for (int c = 0; c < C; ++c)
                if (c0 + c < n) y[(long)(r0 + q) * yp + c0 + c] = sum[q][c];
}

template <int R, int C, int U, class CH = GenUnchained, bool WBF16 = false>
__global__ void __launch_bounds__(128)
    gemm_nt_f32_tile_kernel(const uint16_t* x, const void* w, float* y, long xp, long wp, long yp,
                            int m, int n, int k) {
    if (CH::on) gen_chain_wait();
    gemm_nt_f32_tile_body<R, C, U, WBF16>(x, w, y, xp, wp, yp, m, n, k);
    if (CH::on) gen_chain_done();
}

inline bool pf_small_on() {
    const char* v = std::getenv("RADIANCE_DS41_PF_SMALL");
    return !(v && v[0] == '0' && v[1] == '\0');
}

/* Prefill fast path for bf16 weights: 256 threads (8 warps) cover a 16x16 output tile as
 * 2 row groups x 4 col groups, each warp keeping the old 8x4 register tile and lane k order.
 * The x and bf16 w tiles for Kt=128 are staged once in LDS as float, so the four col groups
 * share x and the two row groups share w instead of every wave reloading them from global. */
template <class CH>
__global__ __launch_bounds__(256) void
    gemm_nt_f32_lds_kernel(const uint16_t* x, const void* w_raw, float* y, long xp, long wp,
                           long yp, int m, int n, int k) {
    if (CH::on) gen_chain_wait();
    (void)n;
    constexpr int BR = 16, BC = 16, BK = 128;
    __shared__ float sx[BR][BK];
    __shared__ float sw[BC][BK];
    const int tid = threadIdx.x, lane = tid & 31;
    const int n0 = blockIdx.x * BC, r0 = blockIdx.y * BR;
    const int srow = tid >> 4, soff = (tid & 15) * 8;
    int xrow = r0 + srow;
    if (xrow >= m) xrow = m - 1;
    const uint16_t* w = (const uint16_t*)w_raw;
    const int warp = tid >> 5, colg = warp & 3, rowg = warp >> 2;
    const int c0 = n0 + colg * 4, rr0 = r0 + rowg * 8;
    float sum[8][4];
#pragma unroll
    for (int q = 0; q < 8; ++q)
#pragma unroll
        for (int c = 0; c < 4; ++c) sum[q][c] = 0.0f;
    for (int kt = 0; kt < k; kt += BK) {
        const uint4 xr = *reinterpret_cast<const uint4*>(x + (long)xrow * xp + kt + soff);
        const uint4 wr = *reinterpret_cast<const uint4*>(w + (long)(n0 + srow) * wp + kt + soff);
        sx[srow][soff + 0] = bf16_to_f32((uint16_t)(xr.x & 0xffffu));
        sx[srow][soff + 1] = bf16_to_f32((uint16_t)(xr.x >> 16));
        sx[srow][soff + 2] = bf16_to_f32((uint16_t)(xr.y & 0xffffu));
        sx[srow][soff + 3] = bf16_to_f32((uint16_t)(xr.y >> 16));
        sx[srow][soff + 4] = bf16_to_f32((uint16_t)(xr.z & 0xffffu));
        sx[srow][soff + 5] = bf16_to_f32((uint16_t)(xr.z >> 16));
        sx[srow][soff + 6] = bf16_to_f32((uint16_t)(xr.w & 0xffffu));
        sx[srow][soff + 7] = bf16_to_f32((uint16_t)(xr.w >> 16));
        sw[srow][soff + 0] = bf16_to_f32((uint16_t)(wr.x & 0xffffu));
        sw[srow][soff + 1] = bf16_to_f32((uint16_t)(wr.x >> 16));
        sw[srow][soff + 2] = bf16_to_f32((uint16_t)(wr.y & 0xffffu));
        sw[srow][soff + 3] = bf16_to_f32((uint16_t)(wr.y >> 16));
        sw[srow][soff + 4] = bf16_to_f32((uint16_t)(wr.z & 0xffffu));
        sw[srow][soff + 5] = bf16_to_f32((uint16_t)(wr.z >> 16));
        sw[srow][soff + 6] = bf16_to_f32((uint16_t)(wr.w & 0xffffu));
        sw[srow][soff + 7] = bf16_to_f32((uint16_t)(wr.w >> 16));
        __syncthreads();
        const int xb = rowg * 8, wb = colg * 4;
#pragma unroll 1
        for (int t = 0; t < 4; ++t) {
            const int kk = lane + 32 * t;
            float vx[8], vw[4];
#pragma unroll
            for (int q = 0; q < 8; ++q) vx[q] = sx[xb + q][kk];
#pragma unroll
            for (int c = 0; c < 4; ++c) vw[c] = sw[wb + c][kk];
#pragma unroll
            for (int q = 0; q < 8; ++q)
#pragma unroll
                for (int c = 0; c < 4; ++c) sum[q][c] = fmaf(vx[q], vw[c], sum[q][c]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int q = 0; q < 8; ++q)
#pragma unroll
        for (int c = 0; c < 4; ++c) sum[q][c] = gen_wave_sum32(sum[q][c]);
    if (lane == 0)
#pragma unroll
        for (int q = 0; q < 8; ++q)
            if (rr0 + q < m)
#pragma unroll
                for (int c = 0; c < 4; ++c) y[(long)(rr0 + q) * yp + c0 + c] = sum[q][c];
    if (CH::on) gen_chain_done();
}

template <int R, int C, int U = 1, bool WBF16 = false>
int gemm_f32_tile(RadStream stream, const RadTensor& x, const RadTensor& w, const RadTensor& y,
                  long n, long k, bool chain) {
    const long m = x.shape[0];
    return GEN_EMIT(stream,
                    (chain ? gemm_nt_f32_tile_kernel<R, C, U, r4dchain, WBF16>
                           : gemm_nt_f32_tile_kernel<R, C, U, GenUnchained, WBF16>),
                    dim3((unsigned)((n + 4 * C - 1) / (4 * C)), (unsigned)((m + R - 1) / R)),
                    dim3(128), 0, (const uint16_t*)x.data, w.data, (float*)y.data, x.stride[0],
                    w.stride[0], y.stride[0], (int)m, (int)n, (int)k);
}

// V adjacent original lanes per physical lane. Preserve per-column,
// per-token 160-step FP32 FMA order, then use exactly the XOR tree in
// gen_wave_sum32. The final log2(V) steps use local registers.
template <int V, int R, int C, int U, class CH>
__global__ __launch_bounds__(128) void router_pair_kernel(const uint16_t* __restrict__ x,
                                                          const uint16_t* __restrict__ w,
                                                          float* __restrict__ y, int xp, int wp, int yp) {
    static_assert((V == 2 || V == 4) && 6 % R == 0 && 384 % (4 * V * C) == 0 && 160 % U == 0);
    using Vec = uint32_t __attribute__((ext_vector_type(V / 2)));
    constexpr int W = 32 / V;
    const uint32_t lane = threadIdx.x % W;
    const uint32_t c0 = (blockIdx.x * (4 * V) + threadIdx.x / W) * C;
    const uint32_t r0 = blockIdx.y * R;
    if (CH::on) gen_chain_wait();
    float out[R][C][V] = {};
#pragma unroll 1
    for (unsigned i = 0; i < 160; i += U) {
        Vec b[U][C], a[U][R];
#pragma unroll
        for (int u = 0; u < U; u++) {
#pragma unroll
            for (int c = 0; c < C; c++)
                b[u][c] = *(const Vec*)(w + (c0 + c) * wp + V * lane + 32u * (i + u));
#pragma unroll
            for (int r = 0; r < R; r++)
                a[u][r] = *(const Vec*)(x + (r0 + r) * xp + V * lane + 32u * (i + u));
        }
#pragma unroll
        for (int u = 0; u < U; u++)
#pragma unroll
            for (int j = 0; j < V; j++)
#pragma unroll
                for (int r = 0; r < R; r++)
#pragma unroll
                    for (int c = 0; c < C; c++)
                        out[r][c][j] =
                            fmaf(bf16_to_f32(uint16_t(a[u][r][j / 2] >> (16 * (j & 1)))),
                                 bf16_to_f32(uint16_t(b[u][c][j / 2] >> (16 * (j & 1)))), out[r][c][j]);
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int c = 0; c < C; c++) {
#pragma unroll
            for (int mask = W / 2; mask; mask /= 2)
#pragma unroll
                for (int j = 0; j < V; j++)
                    out[r][c][j] += __shfl_xor(out[r][c][j], mask, 32);
#pragma unroll
            for (int mask = V / 2; mask; mask /= 2)
#pragma unroll
                for (int j = 0; j < mask; j++)
                    out[r][c][j] += out[r][c][j + mask];
            if (!lane) y[(r0 + r) * yp + c0 + c] = out[r][c][0];
        }
    }
    if (CH::on) gen_chain_done();
}
template <int V, int R, int C, int U, class CH>
int router_pair(RadStream stream, const RadTensor& x, const RadTensor& w, const RadTensor& y) {
    return GEN_EMIT(stream, (router_pair_kernel<V, R, C, U, CH>), dim3(384u / (4 * V * C), 6u / R),
                    dim3(128), 0, (const uint16_t*)x.data, (const uint16_t*)w.data, (float*)y.data,
                    (int)x.stride[0], (int)w.stride[0], (int)y.stride[0]);
}

int gemm_f32_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const auto &x = a->t[0], &w = a->t[1], &y = a->t[2];
    const long n = gen_geti_or(a, "N", 0), k = gen_geti_or(a, "K", 0);
    const char* wd = gen_gets(a, "w_dtype");
    bool w_bf16 = false;
    if (wd && std::strcmp(wd, "f32") != 0) {
        if (std::strcmp(wd, "bf16") == 0) w_bf16 = true;
        else return RAD_E_DTYPE;
    }
    const uint32_t wdt = w_bf16 ? RAD_BF16 : RAD_F32;
    if (x.dtype != RAD_BF16 || w.dtype != wdt || y.dtype != RAD_F32) return RAD_E_DTYPE;
    if (!x.data || !w.data || !y.data) return RAD_E_INVAL;
    if (n < 1 || n > 65536 || k < 1 || k > 16384 || x.rank != 2 || w.rank != 2 || y.rank != 2 ||
        x.shape[0] < 1 || x.shape[0] > 65535 || x.shape[1] != k || w.shape[0] != n ||
        w.shape[1] != k || y.shape[0] != x.shape[0] || y.shape[1] != n || x.stride[1] != 1 ||
        w.stride[1] != 1 || y.stride[1] != 1 || x.stride[0] < k || w.stride[0] < k ||
        y.stride[0] < n)
        return RAD_E_SHAPE;
    const long rows = x.shape[0];
    const bool chain = gen_geti_or(a, "chain", 0) != 0;
    if (w_bf16 && rows == 6 && n == 384 && k == 5120 && x.stride[0] <= 65536 && y.stride[0] <= 65536 &&
        w.stride[0] <= 65536 && !(x.stride[0] % 4) && !(w.stride[0] % 4) && !(uintptr_t(x.data) & 7) &&
        !(uintptr_t(w.data) & 7)) {
        return chain ? router_pair<2, 2, 2, 16, r4dchain>(stream, x, w, y)
                     : router_pair<2, 2, 2, 16, GenUnchained>(stream, x, w, y);
    }
    if (w_bf16) {
        const bool pf = pf_small_on() && rows >= 64 && (n % 16) == 0 && (k % 128) == 0 &&
                        (x.stride[0] % 8) == 0 && (w.stride[0] % 8) == 0 &&
                        (((uintptr_t)x.data) & 15) == 0 && (((uintptr_t)w.data) & 15) == 0;
        if (pf)
            return GEN_EMIT(stream,
                            (chain ? gemm_nt_f32_lds_kernel<r4dchain>
                                   : gemm_nt_f32_lds_kernel<GenUnchained>),
                            dim3((unsigned)(n / 16), (unsigned)((rows + 15) / 16)), dim3(256), 0,
                            (const uint16_t*)x.data, w.data, (float*)y.data, x.stride[0],
                            w.stride[0], y.stride[0], (int)rows, (int)n, (int)k);
        if (n <= 8) return gemm_f32_tile<4, 1, 1, true>(stream, x, w, y, n, k, chain);
        if (rows <= 16 || (rows < 64 && n < 128))
            return gemm_f32_tile<2, 2, 16, true>(stream, x, w, y, n, k, chain);
        if (rows < 64) return gemm_f32_tile<8, 1, 8, true>(stream, x, w, y, n, k, chain);
        return gemm_f32_tile<8, 4, 1, true>(stream, x, w, y, n, k, chain);
    }
    if (n <= 8) return gemm_f32_tile<4, 1>(stream, x, w, y, n, k, chain);
    if (rows <= 16 || (rows < 64 && n < 128))
        return gemm_f32_tile<2, 2, 16>(stream, x, w, y, n, k, chain);
    if (rows < 64) return gemm_f32_tile<8, 1, 8>(stream, x, w, y, n, k, chain);
    return gemm_f32_tile<8, 4>(stream, x, w, y, n, k, chain);
}

constexpr long kSwiRowsGrid = 65535;
__device__ __forceinline__ float swiglu_clamped_elem(float g_in, float u_in, float limit) {
    const float g = fminf(g_in, limit);
    const float u = fminf(fmaxf(u_in, -limit), limit);
    return (g / (1.0f + expf(-g))) * u;
}

__device__ __forceinline__ void swiglu_clamped_rows(const uint16_t* gu, uint16_t* y, long gp, long yp,
                                                    int n, float limit, long rows) {
    const int i = blockIdx.y * 256 + threadIdx.x;
    if (i >= n) return;
    for (long r = blockIdx.x; r < rows; r += gridDim.x) {
        y[r * yp + i] = f32_to_bf16(
            swiglu_clamped_elem(bf16_to_f32(gu[r * gp + i]), bf16_to_f32(gu[r * gp + n + i]), limit));
    }
}

__device__ __forceinline__ void swiglu_clamped_vec8_rows(const uint16_t* __restrict__ gu,
                                                         uint16_t* __restrict__ y, long gp, long yp,
                                                         int n8, float limit, long rows) {
    const int i = blockIdx.y * 256 + threadIdx.x;
    if (i >= n8) return;
    for (long r = blockIdx.x; r < rows; r += gridDim.x) {
        const uint4* __restrict__ g_row = (const uint4*)(gu + (size_t)r * (size_t)gp);
        const uint4* __restrict__ u_row = g_row + n8;
        uint4* __restrict__ y_row = (uint4*)(y + (size_t)r * (size_t)yp);
        const uint4 vg = g_row[i];
        const uint4 vu = u_row[i];
        uint4 vy;
        vy.x = bf16x2_rne_nan(swiglu_clamped_elem(bf16w_lo(vg.x), bf16w_lo(vu.x), limit),
                              swiglu_clamped_elem(bf16w_hi(vg.x), bf16w_hi(vu.x), limit));
        vy.y = bf16x2_rne_nan(swiglu_clamped_elem(bf16w_lo(vg.y), bf16w_lo(vu.y), limit),
                              swiglu_clamped_elem(bf16w_hi(vg.y), bf16w_hi(vu.y), limit));
        vy.z = bf16x2_rne_nan(swiglu_clamped_elem(bf16w_lo(vg.z), bf16w_lo(vu.z), limit),
                              swiglu_clamped_elem(bf16w_hi(vg.z), bf16w_hi(vu.z), limit));
        vy.w = bf16x2_rne_nan(swiglu_clamped_elem(bf16w_lo(vg.w), bf16w_lo(vu.w), limit),
                              swiglu_clamped_elem(bf16w_hi(vg.w), bf16w_hi(vu.w), limit));
        y_row[i] = vy;
    }
}

/* Chained form (gen_chain.h): per-lane reads allow the vector acquire; the body is a device helper
 * so every block reaches gen_chain_done(). */
template <class CH = GenUnchained>
__global__ void swiglu_clamped_kernel(const uint16_t* gu, uint16_t* y, long gp, long yp, int n,
                                      float limit, long rows) {
    if constexpr (CH::on) gen_chain_wait_vec();
    swiglu_clamped_rows(gu, y, gp, yp, n, limit, rows);
    if constexpr (CH::on) gen_chain_done();
}

template <class CH = GenUnchained>
__global__ void swiglu_clamped_vec8_kernel(const uint16_t* __restrict__ gu,
                                           uint16_t* __restrict__ y, long gp, long yp, int n8,
                                           float limit, long rows) {
    if constexpr (CH::on) gen_chain_wait_vec();
    swiglu_clamped_vec8_rows(gu, y, gp, yp, n8, limit, rows);
    if constexpr (CH::on) gen_chain_done();
}

__global__ void swiglu_step_kernel(const uint16_t* gu, uint16_t* y, long gp, long yp, int n,
                                   float limit, long rows) {
    const int i = blockIdx.y * 256 + threadIdx.x;
    if (i >= n) return;
    for (long r = blockIdx.x; r < rows; r += gridDim.x) {
        const float x = bf16_to_f32(gu[r * gp + i]);
        const float g = fminf(x / (1.0f + expf(-x)), limit);
        const float u = fminf(fmaxf(bf16_to_f32(gu[r * gp + n + i]), -limit), limit);
        y[r * yp + i] = f32_to_bf16(g * u);
    }
}

int clamped_body(const RadArgs* a, RadStream stream, bool step = false) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const auto &gu = a->t[0], &y = a->t[1];
    const long n = gen_geti_or(a, "n", 0);
    const float limit = (float)gen_getf(a, "limit", 0);
    if (gu.dtype != RAD_BF16 || y.dtype != RAD_BF16) return RAD_E_DTYPE;
    if (n < 1 || n > INT_MAX / 2 || !std::isfinite(limit) || limit <= 0 || !gu.data || !y.data ||
        gu.rank != 2 || y.rank != 2 || y.shape[0] < 1 || y.shape[0] > INT_MAX ||
        gu.shape[0] != y.shape[0] || gu.shape[1] != 2 * n || y.shape[1] != n || gu.stride[1] != 1 ||
        y.stride[1] != 1 || gu.stride[0] < 2 * n || y.stride[0] < n || (n + 255) / 256 > 65535)
        return RAD_E_SHAPE;
    const long rows = y.shape[0];
    if (step) {
        const dim3 grid((unsigned)(rows < kSwiRowsGrid ? rows : kSwiRowsGrid),
                        (unsigned)((n + 255) / 256));
        return GEN_EMIT(stream, swiglu_step_kernel, grid, dim3(256), 0, (const uint16_t*)gu.data,
                        (uint16_t*)y.data, gu.stride[0], y.stride[0], (int)n, limit, rows);
    }
    const bool chained = gen_geti_or(a, "chain", 0) != 0 && gen_chain_rows_ok(rows);
    const bool vec8_ok = (n & 7) == 0 && (gu.stride[0] & 7) == 0 && (y.stride[0] & 7) == 0 &&
                         (((uintptr_t)gu.data | (uintptr_t)y.data) & 15u) == 0;
    if (vec8_ok) {
        const int n8 = (int)(n / 8);
        const dim3 grid((unsigned)(rows < kSwiRowsGrid ? rows : kSwiRowsGrid),
                        (unsigned)((n8 + 255) / 256));
        if (chained)
            return GEN_EMIT(stream, swiglu_clamped_vec8_kernel<r4dchain>, grid, dim3(256), 0,
                            (const uint16_t*)gu.data, (uint16_t*)y.data, gu.stride[0], y.stride[0],
                            n8, limit, rows);
        return GEN_EMIT(stream, swiglu_clamped_vec8_kernel<GenUnchained>, grid, dim3(256), 0,
                        (const uint16_t*)gu.data, (uint16_t*)y.data, gu.stride[0], y.stride[0],
                        n8, limit, rows);
    }
    const dim3 grid((unsigned)(rows < kSwiRowsGrid ? rows : kSwiRowsGrid),
                    (unsigned)((n + 255) / 256));
    if (chained)
        return GEN_EMIT(stream, swiglu_clamped_kernel<r4dchain>, grid, dim3(256), 0,
                        (const uint16_t*)gu.data, (uint16_t*)y.data, gu.stride[0], y.stride[0], (int)n,
                        limit, rows);
    return GEN_EMIT(stream, swiglu_clamped_kernel<GenUnchained>, grid, dim3(256), 0,
                    (const uint16_t*)gu.data, (uint16_t*)y.data, gu.stride[0], y.stride[0], (int)n,
                    limit, rows);
}

template <class CH = GenUnchained>
__global__ void __launch_bounds__(256)
    swiglu_clamped_quant_kernel(const uint16_t* gu, uint16_t* y, uint8_t* q, float* s, long gp,
                                long yp, long qp, long sp, int n, int nkb, float limit, long rows) {
    if constexpr (CH::on) gen_chain_wait_vec();
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    for (long r = blockIdx.x; r < rows; r += gridDim.x) {
        for (int kb = wave; kb < nkb; kb += (int)(blockDim.x >> 5)) {
            const int c0 = kb * 128 + lane * 4;
            float v[4], m = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = c0 + j;
                v[j] = 0.0f;
                if (c < n) {
                    const float g = fminf(bf16_to_f32(gu[r * gp + c]), limit);
                    const float u = fminf(fmaxf(bf16_to_f32(gu[r * gp + n + c]), -limit), limit);
                    const uint16_t h = f32_to_bf16((g / (1.0f + expf(-g))) * u);
                    if (y) y[r * yp + c] = h;
                    v[j] = bf16_to_f32(h);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
            m = gen_wave_max32(m);
            const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
            if (!lane) s[r * sp + kb] = sc;
            const float inv = 1.0f / sc;
            const uint32_t pk = gen_q8_pack4<false>(v[0], v[1], v[2], v[3], inv);
            if (c0 < n) __builtin_memcpy(q + r * qp + c0, &pk, sizeof(pk));
        }
    }
    if constexpr (CH::on) gen_chain_done();
}

int clamped_quant_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const auto &gu = a->t[0], &q = a->t[1], &sc = a->t[2];
    const RadTensor* y = a->n_t > 3 ? gen_opt(a, 3) : nullptr;
    const long n = gen_geti_or(a, "n", 0), nkb = (n + 127) / 128;
    const float limit = (float)gen_getf(a, "limit", 0);
    if (gu.dtype != RAD_BF16 || q.dtype != RAD_F8E4M3 || sc.dtype != RAD_F32 ||
        (y && y->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    if (gen_geti_or(a, "group", 128) != 128 || n < 4 || n % 4 || n > INT_MAX / 2 ||
        !std::isfinite(limit) || limit <= 0 || !gu.data || !q.data || !sc.data || gu.rank != 2 ||
        q.rank != 2 || sc.rank != 2 || gu.shape[0] < 1 || gu.shape[1] != 2 * n ||
        q.shape[0] != gu.shape[0] || q.shape[1] != n || sc.shape[0] != gu.shape[0] ||
        sc.shape[1] != nkb || gu.stride[1] != 1 || q.stride[1] != 1 || sc.stride[1] != 1 ||
        gu.stride[0] < 2 * n || q.stride[0] < n || sc.stride[0] < nkb ||
        (y && (y->rank != 2 || y->shape[0] != gu.shape[0] || y->shape[1] != n ||
               y->stride[1] != 1 || y->stride[0] < n)))
        return RAD_E_SHAPE;
    const long rows = gu.shape[0];
    const unsigned thr = (unsigned)(nkb < 8 ? nkb : 8) * 32u;
    const dim3 grid((unsigned)(rows < kSwiRowsGrid ? rows : kSwiRowsGrid));
    if (gen_geti_or(a, "chain", 0) != 0 && gen_chain_rows_ok(rows))
        return GEN_EMIT(stream, swiglu_clamped_quant_kernel<r4dchain>, grid, dim3(thr), 0,
                        (const uint16_t*)gu.data, y ? (uint16_t*)y->data : (uint16_t*)nullptr,
                        (uint8_t*)q.data, (float*)sc.data, gu.stride[0], y ? (long)y->stride[0] : 0L,
                        q.stride[0], sc.stride[0], (int)n, (int)nkb, limit, rows);
    return GEN_EMIT(stream, swiglu_clamped_quant_kernel<GenUnchained>, grid, dim3(thr), 0,
                    (const uint16_t*)gu.data, y ? (uint16_t*)y->data : (uint16_t*)nullptr,
                    (uint8_t*)q.data, (float*)sc.data, gu.stride[0], y ? (long)y->stride[0] : 0L,
                    q.stride[0], sc.stride[0], (int)n, (int)nkb, limit, rows);
}

__global__ void swiglu_oss_kernel(const uint16_t* gu, uint16_t* y, long gp, long yp, int n,
                                  float alpha, float limit, long rows) {
    const int i = blockIdx.y * 256 + threadIdx.x;
    if (i >= n) return;
    for (long r = blockIdx.x; r < rows; r += gridDim.x) {
        const float g = fminf(bf16_to_f32(gu[r * gp + i]), limit);
        const float u = fminf(fmaxf(bf16_to_f32(gu[r * gp + n + i]), -limit), limit);
        y[r * yp + i] = f32_to_bf16((g / (1.0f + expf(-alpha * g))) * (u + 1.0f));
    }
}

__device__ __forceinline__ float bias_f32(float v)    { return v; }
__device__ __forceinline__ float bias_f32(uint16_t v) { return bf16_to_f32(v); }

template <typename BiasT>
__global__ void moe_bias_add_kernel(uint16_t* y, const BiasT* bias, const int32_t* off,
                                    long yp, long bp, int N, int ne, long rows) {
    const int j = (int)blockIdx.y * 256 + (int)threadIdx.x;
    if (j >= N) return;
    const int off0 = off[0], offN = off[ne];
    for (long r = blockIdx.x; r < rows; r += gridDim.x) {
        if (r < off0 || r >= offN) continue;
        int lo = 0, hi = ne;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (off[mid] <= r) lo = mid;
            else hi = mid;
        }
        y[r * yp + j] = f32_to_bf16(bf16_to_f32(y[r * yp + j]) + bias_f32(bias[(long)lo * bp + j]));
    }
}

int swiglu_oss_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const auto &gu = a->t[0], &y = a->t[1];
    const long n = gen_geti_or(a, "n", 0);
    const float alpha = (float)gen_getf(a, "alpha", 0);
    const float limit = (float)gen_getf(a, "limit", 0);
    if (gu.dtype != RAD_BF16 || y.dtype != RAD_BF16) return RAD_E_DTYPE;
    if (n < 1 || n > INT_MAX / 2 || !std::isfinite(alpha) || alpha <= 0 || !std::isfinite(limit) ||
        limit <= 0 || !gu.data || !y.data || gu.rank != 2 || y.rank != 2 || y.shape[0] < 1 ||
        y.shape[0] > INT_MAX || gu.shape[0] != y.shape[0] || gu.shape[1] != 2 * n ||
        y.shape[1] != n || gu.stride[1] != 1 || y.stride[1] != 1 || gu.stride[0] < 2 * n ||
        y.stride[0] < n || (n + 255) / 256 > 65535)
        return RAD_E_SHAPE;
    const long rows = y.shape[0];
    const dim3 grid((unsigned)(rows < kSwiRowsGrid ? rows : kSwiRowsGrid), (unsigned)((n + 255) / 256));
    return GEN_EMIT(stream, swiglu_oss_kernel, grid, dim3(256), 0, (const uint16_t*)gu.data,
                    (uint16_t*)y.data, gu.stride[0], y.stride[0], (int)n, alpha, limit, rows);
}

int moe_bias_add_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const auto &y = a->t[0], &bias = a->t[1], &off = a->t[2];
    const long N = gen_geti_or(a, "N", 0), ne = gen_geti_or(a, "n_expert", 0);
    if (y.dtype != RAD_BF16 || (bias.dtype != RAD_F32 && bias.dtype != RAD_BF16) ||
        off.dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (N < 1 || N > INT_MAX || ne < 1 || ne > 65536 || !y.data || !bias.data || !off.data ||
        y.rank != 2 || bias.rank != 2 || y.shape[0] < 1 || y.shape[0] > INT_MAX ||
        y.shape[1] != N || bias.shape[0] != ne || bias.shape[1] != N || y.stride[1] != 1 ||
        bias.stride[1] != 1 || y.stride[0] < N || bias.stride[0] < N || off.rank != 1 ||
        off.shape[0] < ne + 1 || (N + 255) / 256 > 65535)
        return RAD_E_SHAPE;
    const long rows = y.shape[0];
    const dim3 grid((unsigned)(rows < kSwiRowsGrid ? rows : kSwiRowsGrid), (unsigned)((N + 255) / 256));
    if (bias.dtype == RAD_F32)
        return GEN_EMIT(stream, moe_bias_add_kernel<float>, grid, dim3(256), 0, (uint16_t*)y.data,
                        (const float*)bias.data, (const int32_t*)off.data, y.stride[0],
                        bias.stride[0], (int)N, (int)ne, rows);
    return GEN_EMIT(stream, moe_bias_add_kernel<uint16_t>, grid, dim3(256), 0, (uint16_t*)y.data,
                    (const uint16_t*)bias.data, (const int32_t*)off.data, y.stride[0],
                    bias.stride[0], (int)N, (int)ne, rows);
}

}  // namespace

extern "C" int gen_rad_gemm_nt_f32(const RadArgs* a, RadStream stream) {
    return gemm_f32_body(a, stream);
}
extern "C" int gen_rad_swiglu_clamped(const RadArgs* a, RadStream stream) {
    return clamped_body(a, stream);
}
extern "C" int gen_rad_swiglu_step(const RadArgs* a, RadStream stream) {
    return clamped_body(a, stream, true);
}
extern "C" int gen_rad_swiglu_oss(const RadArgs* a, RadStream stream) {
    return swiglu_oss_body(a, stream);
}
extern "C" int gen_rad_moe_bias_add(const RadArgs* a, RadStream stream) {
    return moe_bias_add_body(a, stream);
}
extern "C" int gen_rad_swiglu_clamped_quant_fp8(const RadArgs* a, RadStream stream) {
    return clamped_quant_body(a, stream);
}
