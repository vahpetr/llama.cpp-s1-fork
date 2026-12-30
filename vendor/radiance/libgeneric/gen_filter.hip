/* gen_filter.hip -- the image filters' (upscalers') ops on every GPU target: ESRGAN's scaled
 * residual (add_scaled), space to depth and back (pixel_unshuffle, pixel_shuffle), and DAT's
 * depthwise convolution with its GELU and gate (conv2d_dw), shifted-window attention (attn_swin),
 * channel attention's map and its application (attn_xca_map, attn_xca_apply), gated mix
 * (gate_mix), global pool over long windows (pool_rows_wide), SeedVR2's wavelet blur
 * (wavelet_blur) and U^2-Net's max pool (max_pool_nhwc).
 *
 * libref/ref_gen.cpp states each op; these follow it with f32 arithmetic, each product and sum
 * correctly rounded, and one rounding to the output's dtype. The elementwise and layout ops match
 * libref's bits; the reductions run in another order (a 32-lane tree, a streaming softmax), so they
 * agree with libref to rounding. Grids are one-dimensional: blockIdx.y on gfx12 can carry stale
 * upper bits when blockIdx.z is unused (gen_encoder_bf16.hip's pool_kernel).
 */
#include "gen_common.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

#pragma clang fp contract(off)

namespace {

constexpr int kFT = 256;

/* An element of a bf16 or f32 operand, read as f32; stored rounded to its dtype. */
__device__ __forceinline__ float ld1(const uint16_t* p, long long i) { return bf16_to_f32(p[i]); }
__device__ __forceinline__ float ld1(const float* p, long long i) { return p[i]; }
__device__ __forceinline__ void st1(uint16_t* p, long long i, float v) { p[i] = f32_to_bf16(v); }
__device__ __forceinline__ void st1(float* p, long long i, float v) { p[i] = v; }

/* ================================================================== add_scaled
 * y = rd(a + alpha b), the product and the sum each rounded in f32. */
template <typename T>
__global__ __launch_bounds__(kFT) void add_scaled_kernel(
    const T* __restrict__ a, const T* __restrict__ b, T* y, long long total, int n, float alpha,
    long long a_ld, long long b_ld, long long y_ld) {
    const long long i = (long long)blockIdx.x * kFT + threadIdx.x;
    if (i >= total) return;
    const long long r = i / n;
    const int c = (int)(i - r * n);
    st1(y, r * y_ld + c, __fadd_rn(ld1(a, r * a_ld + c), __fmul_rn(alpha, ld1(b, r * b_ld + c))));
}

/* ================================================================== max_pool_nhwc
 * libref's ref_max_pool_nhwc: a thread an output element, pixel (oy, ox), channel c, the maximum
 * of its window clipped to the input (ceil mode). */
template <typename T>
__global__ __launch_bounds__(kFT) void max_pool_kernel(
    const T* __restrict__ x, T* __restrict__ y, int cin, int k, int st, int Hin, int Win, int Wo,
    long long total, long long x_ld, long long y_ld) {
    const long long t = (long long)blockIdx.x * kFT + threadIdx.x;
    if (t >= total) return;
    const long long pix = t / cin;
    const int c = (int)(t - pix * cin);
    const int oy = (int)(pix / Wo), ox = (int)(pix - (long long)oy * Wo);
    const int y1 = min(oy * st + k, Hin), x1 = min(ox * st + k, Win);
    float m = -INFINITY;
    for (int iy = oy * st; iy < y1; ++iy)
        for (int ix = ox * st; ix < x1; ++ix)
            m = fmaxf(m, ld1(x, (long long)iy * x_ld + (long long)ix * cin + c));
    st1(y, pix * y_ld + c, m);
}

/* ================================================================== pixel_unshuffle
 * torch's order with channels innermost (libref's ref_pixel_unshuffle): a thread an output
 * element, pixel (oy, ox), channel (c r + i) r + j. */
template <typename TX, typename TY>
__global__ __launch_bounds__(kFT) void pixel_unshuffle_kernel(
    const TX* __restrict__ x, TY* __restrict__ y, int C, int r, int Wo, long long total,
    long long x_ld, long long y_ld) {
    const long long t = (long long)blockIdx.x * kFT + threadIdx.x;
    if (t >= total) return;
    const int Co = C * r * r;
    const long long pix = t / Co;
    const int co = (int)(t - pix * Co);
    const long long oy = pix / Wo, ox = pix - oy * Wo;
    const int c = co / (r * r), ij = co - c * r * r, i = ij / r, j = ij - i * r;
    st1(y, oy * y_ld + ox * Co + co, ld1(x, (oy * r + i) * x_ld + (ox * r + j) * C + c));
}

/* ================================================================== pixel_shuffle
 * A thread an output element (oy r + i, ox r + j, c), plus the residual's when there is one. */
template <typename TX, typename TR, typename TY>
__global__ __launch_bounds__(kFT) void pixel_shuffle_kernel(
    const TX* __restrict__ x, const TR* __restrict__ res, TY* __restrict__ y, int C, int r, int W,
    long long total, long long x_ld, long long r_ld, long long y_ld) {
    const long long t = (long long)blockIdx.x * kFT + threadIdx.x;
    if (t >= total) return;
    const long long Wo = (long long)W * r;
    const long long py = t / (Wo * C), rem = t - py * Wo * C;
    const long long px = rem / C;
    const int c = (int)(rem - px * C);
    const long long oy = py / r, ox = px / r;
    const int i = (int)(py - oy * r), j = (int)(px - ox * r);
    float v = ld1(x, oy * x_ld + ox * C * r * r + (c * r + i) * r + j);
    if (res) v = __fadd_rn(v, ld1(res, oy * r_ld + ox * C + c));
    st1(y, py * y_ld + px * C + c, v);
}

/* ================================================================== pool_rows over long windows
 * pool_rows with few, long windows (DAT's global mean): gen_encoder_bf16.hip's pool_kernel walks a
 * window a thread, so a 256 x 256 tile's mean is 65536 serial loads. Here a block takes 32 columns
 * of one window, 32 lanes of rows a column each summing a strided share, then a tree over the
 * lanes in LDS. */
__global__ __launch_bounds__(1024) void pool_rows_wide_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y, int n, int k, float mult,
    long long x_ld, long long y_ld, int ncb) {
    __shared__ float part[32][33];
    const int cx = threadIdx.x & 31, ly = threadIdx.x >> 5;
    const int r = (int)blockIdx.x / ncb;
    const int c = ((int)blockIdx.x - r * ncb) * 32 + cx;
    float acc = 0.0f;
    if (c < n)
        for (int j = ly; j < k; j += 32) acc += bf16_to_f32(x[((long long)r * k + j) * x_ld + c]);
    part[ly][cx] = acc;
    __syncthreads();
    for (int w = 16; w >= 1; w >>= 1) {
        if (ly < w) part[ly][cx] += part[ly + w][cx];
        __syncthreads();
    }
    if (ly == 0 && c < n) {
        const float mean = bf16_to_f32(f32_to_bf16(part[0][cx] * (1.0f / (float)k)));
        y[(long long)r * y_ld + c] = f32_to_bf16(mean * mult);
    }
}

/* ================================================================== wavelet_blur
 * A thread an output element, the taps in libref's order; geom (T, H, W, d) read here. */
template <typename T>
__global__ __launch_bounds__(kFT) void wavelet_blur_kernel(
    const T* __restrict__ x, const int* __restrict__ geom, T* __restrict__ y, long long rows, int n,
    long long x_ld, long long y_ld) {
    const long long t = (long long)blockIdx.x * kFT + threadIdx.x;
    const int H = geom[1], W = geom[2], d = geom[3];
    const long long plane = (long long)H * W;
    if (t >= rows * n || H <= 0 || W <= 0 || d <= 0 || (long long)geom[0] * plane != rows) return;
    const long long r = t / n;
    const int c = (int)(t - r * n);
    const long long frame = r / plane * plane;
    const int i = (int)(r % plane / W), j = (int)(r % W);
    const float tap[3] = { 0.25f, 0.5f, 0.25f };
    float acc = 0.0f;
    for (int ka = 0; ka < 3; ++ka) {
        const int si = min(max(i + (ka - 1) * d, 0), H - 1);
        for (int kb = 0; kb < 3; ++kb) {
            const int sj = min(max(j + (kb - 1) * d, 0), W - 1);
            acc = __fadd_rn(acc, __fmul_rn(tap[ka] * tap[kb], ld1(x, (frame + (long long)si * W + sj) * x_ld + c)));
        }
    }
    st1(y, r * y_ld + c, acc);
}

/* ================================================================== conv2d_dw
 * A thread an output element (pixel r, channel c): the k x k taps in libref's order (bias first,
 * then row by row), then GELU and the gate. */
template <typename TW>
__global__ __launch_bounds__(kFT) void conv2d_dw_kernel(
    const uint16_t* __restrict__ x, const TW* __restrict__ w, const TW* __restrict__ b,
    const uint16_t* __restrict__ g, uint16_t* __restrict__ y, long long total, int n, int width,
    int H, int k, int act, long long x_ld, long long g_ld, long long y_ld) {
    const long long t = (long long)blockIdx.x * kFT + threadIdx.x;
    if (t >= total) return;
    const long long r = t / n;
    const int c = (int)(t - r * n);
    const int py = (int)(r / width), px = (int)(r - (long long)py * width), pad = k / 2;
    float acc = b ? ld1(b, c) : 0.0f;
    for (int ky = 0; ky < k; ++ky) {
        const int sy = py + ky - pad;
        if (sy < 0 || sy >= H) continue;
        for (int kx = 0; kx < k; ++kx) {
            const int sx = px + kx - pad;
            if (sx < 0 || sx >= width) continue;
            acc = __fadd_rn(acc, __fmul_rn(bf16_to_f32(x[((long long)sy * width + sx) * x_ld + c]),
                                           ld1(w, (long long)c * k * k + ky * k + kx)));
        }
    }
    if (act == 1) acc = 0.5f * acc * (1.0f + erff(acc * 0.70710678118654752f));
    if (g) acc = __fmul_rn(acc, bf16_to_f32(g[r * g_ld + c]));
    y[r * y_ld + c] = f32_to_bf16(acc);
}

/* ================================================================== attn_swin
 * A block a (window, head), the window's index the faster. The window's keys and values go to LDS
 * as bf16 rows padded to HD (zero beyond head_dim, so a row reads as HD / 8 16-byte words); the
 * bias table's head column beside them. A thread a query, a streaming softmax over the window's
 * keys. The tokens are walked as (row, column) of the window so the bias index and the shift
 * regions come without divisions. */
template <int HD, typename TB>
__global__ __launch_bounds__(kFT) void attn_swin_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const TB* __restrict__ bias, uint16_t* __restrict__ out, int hd, int nh, int width, int H,
    int wh, int ww, int sh, int sw, float scale, long long q_ld, long long k_ld, long long v_ld,
    long long o_ld, int nwin) {
    GEN_DYN_LDS(uint4, swin_smem);
    const int N = wh * ww, T = (2 * wh - 1) * (2 * ww - 1);
    uint16_t* Ks = (uint16_t*)swin_smem;
    uint16_t* Vs = Ks + (size_t)N * HD;
    float* Bs = (float*)(Vs + (size_t)N * HD);
    const int h = (int)blockIdx.x / nwin, win = (int)blockIdx.x - h * nwin;
    const int nwx = width / ww;
    const int wy = win / nwx, wx = win - wy * nwx;
    const bool shifted = sh > 0 || sw > 0;
    auto row_of = [&](int t) -> long long {
        const int yr = wy * wh + t / ww, xr = wx * ww + t % ww;
        return (long long)((yr + sh) % H) * width + (xr + sw) % width;
    };
    for (int idx = threadIdx.x; idx < N * HD; idx += kFT) {
        const int t = idx / HD, e = idx - t * HD;
        uint16_t kv = 0, vv = 0;
        if (e < hd) {
            const long long r = row_of(t);
            kv = k[r * k_ld + h * hd + e];
            vv = v[r * v_ld + h * hd + e];
        }
        Ks[idx] = kv;
        Vs[idx] = vv;
    }
    for (int i = threadIdx.x; i < T; i += kFT) Bs[i] = ld1(bias, (long long)i * nh + h);
    __syncthreads();

    const int H_wh = H - wh, H_sh = H - sh, W_ww = width - ww, W_sw = width - sw;
    for (int i = threadIdx.x; i < N; i += kFT) {
        const int iy = i / ww, ix = i - iy * ww;
        const long long ri = row_of(i);
        float qv[HD], acc[HD];
#pragma unroll
        for (int e = 0; e < HD; ++e) {
            qv[e] = e < hd ? bf16_to_f32(q[ri * q_ld + h * hd + e]) : 0.0f;
            acc[e] = 0.0f;
        }
        const int yi = wy * wh + iy, xi = wx * ww + ix;
        const int regi = shifted ? (yi < H_wh ? 0 : yi < H_sh ? 1 : 2) * 3 +
                                   (xi < W_ww ? 0 : xi < W_sw ? 1 : 2) : 0;
        float m = -INFINITY, l = 0.0f;
        for (int jy = 0; jy < wh; ++jy) {
            const int yj = wy * wh + jy;
            const int ry = shifted ? (yj < H_wh ? 0 : yj < H_sh ? 1 : 2) * 3 : 0;
            const float* brow = Bs + (iy - jy + wh - 1) * (2 * ww - 1) + ix + ww - 1;
            for (int jx = 0; jx < ww; ++jx) {
                const int j = jy * ww + jx;
                const uint4* kr = (const uint4*)(Ks + (size_t)j * HD);
                float d = 0.0f;
#pragma unroll
                for (int c = 0; c < HD / 8; ++c) {
                    const uint4 wv = kr[c];
                    const uint32_t u[4] = { wv.x, wv.y, wv.z, wv.w };
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        d = __fadd_rn(d, __fmul_rn(qv[c * 8 + 2 * p], bf16w_lo(u[p])));
                        d = __fadd_rn(d, __fmul_rn(qv[c * 8 + 2 * p + 1], bf16w_hi(u[p])));
                    }
                }
                float s = __fadd_rn(__fmul_rn(d, scale), brow[-jx]);
                if (shifted) {
                    const int xj = wx * ww + jx;
                    const int regj = ry + (xj < W_ww ? 0 : xj < W_sw ? 1 : 2);
                    if (regj != regi) s = __fadd_rn(s, -100.0f);
                }
                if (s > m) {
                    const float corr = expf(m - s);
                    l = __fmul_rn(l, corr);
#pragma unroll
                    for (int e = 0; e < HD; ++e) acc[e] = __fmul_rn(acc[e], corr);
                    m = s;
                }
                const float p = expf(s - m);
                l = __fadd_rn(l, p);
                const uint4* vr = (const uint4*)(Vs + (size_t)j * HD);
#pragma unroll
                for (int c = 0; c < HD / 8; ++c) {
                    const uint4 wv = vr[c];
                    const uint32_t u[4] = { wv.x, wv.y, wv.z, wv.w };
#pragma unroll
                    for (int pp = 0; pp < 4; ++pp) {
                        acc[c * 8 + 2 * pp] =
                            __fadd_rn(acc[c * 8 + 2 * pp], __fmul_rn(p, bf16w_lo(u[pp])));
                        acc[c * 8 + 2 * pp + 1] =
                            __fadd_rn(acc[c * 8 + 2 * pp + 1], __fmul_rn(p, bf16w_hi(u[pp])));
                    }
                }
            }
        }
        const float inv = 1.0f / l;
#pragma unroll
        for (int e = 0; e < HD; ++e)
            if (e < hd) out[ri * o_ld + h * hd + e] = f32_to_bf16(__fmul_rn(acc[e], inv));
    }
}

/* ================================================================== attn_xca_map
 * A block a (head, channel i): its threads stride over the rows, each holding q_i's square sum and
 * its products and k's square sums for the head's channels; each 32-lane group sums them, the
 * groups' sums meet in LDS, then one thread makes the row of the map. 32 lanes on every target,
 * so a wave64 card sums each half-wave apart. */
constexpr int kXcaGroups = kFT / 32;
template <int HD, typename TT>
__global__ __launch_bounds__(kFT) void attn_xca_map_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const TT* __restrict__ temp,
    float* __restrict__ A, long long M, int hd, long long q_ld, long long k_ld) {
    __shared__ float red[kXcaGroups][2 * HD + 1];
    const int ci = (int)blockIdx.x;
    const int h = ci / hd;
    float g[HD], nk[HD], nq = 0.0f;
#pragma unroll
    for (int j = 0; j < HD; ++j) { g[j] = 0.0f; nk[j] = 0.0f; }
    for (long long r = threadIdx.x; r < M; r += kFT) {
        const float qi = bf16_to_f32(q[r * q_ld + ci]);
        nq = __fadd_rn(nq, __fmul_rn(qi, qi));
        const uint16_t* kr = k + r * k_ld + (long long)h * hd;
#pragma unroll
        for (int j = 0; j < HD; ++j) {
            if (j < hd) {
                const float kj = bf16_to_f32(kr[j]);
                g[j] = __fadd_rn(g[j], __fmul_rn(qi, kj));
                nk[j] = __fadd_rn(nk[j], __fmul_rn(kj, kj));
            }
        }
    }
    const int lane = threadIdx.x & 31, grp = threadIdx.x >> 5;
#pragma unroll
    for (int j = 0; j < HD; ++j) {
        const float a = gen_wave_sum32(g[j]);
        const float b = gen_wave_sum32(nk[j]);
        if (lane == 0) { red[grp][j] = a; red[grp][HD + j] = b; }
    }
    {
        const float a = gen_wave_sum32(nq);
        if (lane == 0) red[grp][2 * HD] = a;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    float qs = 0.0f;
    for (int w = 0; w < kXcaGroups; ++w) qs = __fadd_rn(qs, red[w][2 * HD]);
    const float qn = fmaxf(sqrtf(qs), 1e-12f);
    const float t = ld1(temp, h);
    float s[HD];
    float mx = -INFINITY;
    for (int j = 0; j < hd; ++j) {
        float gj = 0.0f, kj = 0.0f;
        for (int w = 0; w < kXcaGroups; ++w) {
            gj = __fadd_rn(gj, red[w][j]);
            kj = __fadd_rn(kj, red[w][HD + j]);
        }
        s[j] = __fdiv_rn(__fmul_rn(t, gj), __fmul_rn(qn, fmaxf(sqrtf(kj), 1e-12f)));
        mx = fmaxf(mx, s[j]);
    }
    float sum = 0.0f;
    for (int j = 0; j < hd; ++j) { s[j] = expf(s[j] - mx); sum = __fadd_rn(sum, s[j]); }
    for (int j = 0; j < hd; ++j) A[(long long)ci * hd + j] = __fdiv_rn(s[j], sum);
}

/* ================================================================== attn_xca_apply
 * A block 64 rows, the map in LDS; a thread an output element at a time. */
constexpr int kXcaRows = 64;
__global__ __launch_bounds__(kFT) void attn_xca_apply_kernel(
    const float* __restrict__ A, const uint16_t* __restrict__ v, uint16_t* __restrict__ out,
    long long M, int C, int hd, long long v_ld, long long o_ld) {
    GEN_DYN_LDS(float, xca_a);
    for (int i = threadIdx.x; i < C * hd; i += kFT) xca_a[i] = A[i];
    __syncthreads();
    const long long r0 = (long long)blockIdx.x * kXcaRows;
    const long long nrow = (M - r0) < kXcaRows ? (M - r0) : kXcaRows;
    for (long long idx = threadIdx.x; idx < nrow * C; idx += kFT) {
        const long long r = r0 + idx / C;
        const int c = (int)(idx % C), h = c / hd;
        const uint16_t* vr = v + r * v_ld + (long long)h * hd;
        const float* ar = xca_a + c * hd;
        float acc = 0.0f;
        for (int j = 0; j < hd; ++j) acc = __fadd_rn(acc, __fmul_rn(ar[j], bf16_to_f32(vr[j])));
        out[r * o_ld + c] = f32_to_bf16(acc);
    }
}

/* ================================================================== gate_mix
 * y = rd(a gc[col] + b gr[row]). */
__global__ __launch_bounds__(kFT) void gate_mix_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ gc, const uint16_t* __restrict__ b,
    const uint16_t* __restrict__ gr, uint16_t* __restrict__ y, long long total, int n,
    long long a_ld, long long gc_s, long long b_ld, long long gr_ld, long long y_ld) {
    const long long t = (long long)blockIdx.x * kFT + threadIdx.x;
    if (t >= total) return;
    const long long r = t / n;
    const int c = (int)(t - r * n);
    const float v = __fadd_rn(__fmul_rn(bf16_to_f32(a[r * a_ld + c]), bf16_to_f32(gc[c * gc_s])),
                              __fmul_rn(bf16_to_f32(b[r * b_ld + c]), bf16_to_f32(gr[r * gr_ld])));
    y[r * y_ld + c] = f32_to_bf16(v);
}

/* ================================================================== host helpers */
inline bool is_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }
/* bf16 or f32 */
inline bool is_fl(const RadTensor* t) { return t && (t->dtype == RAD_BF16 || t->dtype == RAD_F32); }
/* The blocks of kFT threads covering `total`, or 0 past a one-dimensional grid's reach. */
inline unsigned blocks_for(long long total) {
    const long long b = (total + kFT - 1) / kFT;
    return b > 0x7fffffffLL ? 0u : (unsigned)b;
}
/* The rows of an operand read as [rows, n] and its row pitch, or false. */
inline bool rows_of(const RadTensor* t, long long n, long long* rows, long long* ld) {
    *ld = gen_rows_pitch(t, n, rows);
    return *ld >= 0;
}
inline int done(int rc) {
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}

}  // namespace

/* add_scaled: a, b, y; all bf16 or all f32; y may be a or b. */
extern "C" int gen_rad_add_scaled(const RadArgs* a, RadStream s) {
    const RadTensor *A = gen_opt(a, 0), *B = gen_opt(a, 1), *Y = gen_opt(a, 2);
    if (!A || !B || !Y) return GEN_NO(RAD_E_INVAL);
    if (!is_fl(A) || A->dtype != B->dtype || A->dtype != Y->dtype) return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0);
    if (n <= 0 || n >= (1ll << 31)) return GEN_NO(RAD_E_SHAPE);
    long long ra = 0, al = 0, rb = 0, bl = 0, ry = 0, yl = 0;
    if (!rows_of(A, n, &ra, &al) || !rows_of(B, n, &rb, &bl) || !rows_of(Y, n, &ry, &yl))
        return GEN_NO(RAD_E_STRIDE);
    if (ry <= 0 || ra < ry || rb < ry) return GEN_NO(RAD_E_SHAPE);
    const float alpha = (float)gen_getf(a, "alpha", 1.0);
    const long long total = ry * n;
    const unsigned nb = blocks_for(total);
    if (!nb) return GEN_NO(RAD_E_SHAPE);
    if (is_bf16(A))
        return done(GEN_EMIT(s, add_scaled_kernel<uint16_t>, dim3(nb), dim3(kFT), 0,
                             (const uint16_t*)gen_addr(A), (const uint16_t*)gen_addr(B),
                             (uint16_t*)gen_addr(Y), total, (int)n, alpha, al, bl, yl));
    return done(GEN_EMIT(s, add_scaled_kernel<float>, dim3(nb), dim3(kFT), 0,
                         (const float*)gen_addr(A), (const float*)gen_addr(B), (float*)gen_addr(Y),
                         total, (int)n, alpha, al, bl, yl));
}

/* max_pool_nhwc: x [Hin, Win * cin] (rows at their pitch), y [Ho * Wo, cin] at its pitch; both bf16
 * or both f32. */
extern "C" int gen_rad_max_pool_nhwc(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *y = gen_opt(a, 1);
    if (!x || !y) return GEN_NO(RAD_E_INVAL);
    if (!is_fl(x) || x->dtype != y->dtype) return GEN_NO(RAD_E_DTYPE);
    const long long cin = gen_geti_or(a, "cin", 0), k = gen_geti_or(a, "k", 0);
    const long long st = gen_geti_or(a, "stride", 0);
    if (cin <= 0 || k <= 0 || st <= 0 || x->rank != 2 || x->shape[1] % cin)
        return GEN_NO(RAD_E_SHAPE);
    if (x->stride[1] != 1 || x->stride[0] < x->shape[1]) return GEN_NO(RAD_E_STRIDE);
    const long long Hin = x->shape[0], Win = x->shape[1] / cin;
    if (Hin < k || Win < k || Hin >= (1ll << 30) || Win >= (1ll << 30)) return GEN_NO(RAD_E_SHAPE);
    const long long Ho = (Hin - k + st - 1) / st + 1, Wo = (Win - k + st - 1) / st + 1;
    long long ry = 0, yl = 0;
    if (!rows_of(y, cin, &ry, &yl)) return GEN_NO(RAD_E_STRIDE);
    if (ry != Ho * Wo) return GEN_NO(RAD_E_SHAPE);
    const long long total = Ho * Wo * cin;
    const unsigned nb = blocks_for(total);
    if (!nb) return GEN_NO(RAD_E_SHAPE);
#define GEN_MP(T)                                                                                  \
    return done(GEN_EMIT(s, max_pool_kernel<T>, dim3(nb), dim3(kFT), 0, (const T*)gen_addr(x),     \
                         (T*)gen_addr(y), (int)cin, (int)k, (int)st, (int)Hin, (int)Win, (int)Wo,  \
                         total, (long long)x->stride[0], yl))
    if (is_bf16(x)) GEN_MP(uint16_t);
    GEN_MP(float);
#undef GEN_MP
}

/* pixel_unshuffle: x [H, W * C] bf16 or f32 (rows at their pitch), y [H / r, (W / r) C r r]
 * bf16 or f32. */
extern "C" int gen_rad_pixel_unshuffle(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *y = gen_opt(a, 1);
    if (!x || !y) return GEN_NO(RAD_E_INVAL);
    if (!is_fl(x) || !is_fl(y)) return GEN_NO(RAD_E_DTYPE);
    const long long C = gen_geti_or(a, "C", 0), r = gen_geti_or(a, "r", 0);
    if (C <= 0 || r <= 0 || x->rank != 2 || x->shape[1] % C) return GEN_NO(RAD_E_SHAPE);
    if (x->stride[1] != 1 || x->stride[0] < x->shape[1]) return GEN_NO(RAD_E_STRIDE);
    const long long H = x->shape[0], W = x->shape[1] / C;
    if (H <= 0 || W <= 0 || H % r || W % r) return GEN_NO(RAD_E_SHAPE);
    const long long Ho = H / r, Wo = W / r, Co = C * r * r;
    long long ry = 0, yl = 0;
    if (!rows_of(y, Wo * Co, &ry, &yl)) return GEN_NO(RAD_E_STRIDE);
    if (ry != Ho) return GEN_NO(RAD_E_SHAPE);
    const long long total = Ho * Wo * Co;
    const unsigned nb = blocks_for(total);
    if (!nb) return GEN_NO(RAD_E_SHAPE);
#define GEN_PU(TX, TY)                                                                             \
    return done(GEN_EMIT(s, (pixel_unshuffle_kernel<TX, TY>), dim3(nb), dim3(kFT), 0,              \
                         (const TX*)gen_addr(x), (TY*)gen_addr(y), (int)C, (int)r, (int)Wo, total,  \
                         (long long)x->stride[0], yl))
    if (is_bf16(x)) { if (is_bf16(y)) GEN_PU(uint16_t, uint16_t); GEN_PU(uint16_t, float); }
    if (is_bf16(y)) GEN_PU(float, uint16_t);
    GEN_PU(float, float);
#undef GEN_PU
}

/* pixel_shuffle: x [H, W * C r r], res [H, W * C]?, y [H r, W r C]; bf16 or f32 each. */
extern "C" int gen_rad_pixel_shuffle(const RadArgs* a, RadStream s) {
    if (a->n_t < 3) return GEN_NO(RAD_E_INVAL);
    const RadTensor *x = gen_opt(a, 0), *res = gen_opt(a, 1), *y = gen_opt(a, 2);
    if (!x || !y) return GEN_NO(RAD_E_INVAL);
    if (!is_fl(x) || !is_fl(y) || (res && !is_fl(res))) return GEN_NO(RAD_E_DTYPE);
    const long long C = gen_geti_or(a, "C", 0), r = gen_geti_or(a, "r", 0);
    if (C <= 0 || r <= 0 || x->rank != 2 || x->shape[1] % (C * r * r)) return GEN_NO(RAD_E_SHAPE);
    if (x->stride[1] != 1 || (res && (res->rank != 2 || res->stride[1] != 1)))
        return GEN_NO(RAD_E_STRIDE);
    const long long H = x->shape[0], W = x->shape[1] / (C * r * r);
    if (H <= 0 || W <= 0) return GEN_NO(RAD_E_SHAPE);
    if (res && (res->shape[0] < H || res->shape[1] < W * C)) return GEN_NO(RAD_E_SHAPE);
    long long ry = 0, yl = 0;
    if (!rows_of(y, W * r * C, &ry, &yl)) return GEN_NO(RAD_E_STRIDE);
    if (ry != H * r) return GEN_NO(RAD_E_SHAPE);
    const long long total = H * r * W * r * C;
    const long long rl = res ? res->stride[0] : 0;
    const unsigned nb = blocks_for(total);
    if (!nb) return GEN_NO(RAD_E_SHAPE);
#define GEN_PS(TX, TR, TY)                                                                         \
    return done(GEN_EMIT(s, (pixel_shuffle_kernel<TX, TR, TY>), dim3(nb), dim3(kFT), 0,            \
                         (const TX*)gen_addr(x), res ? (const TR*)gen_addr(res) : nullptr,         \
                         (TY*)gen_addr(y), (int)C, (int)r, (int)W, total,                          \
                         (long long)x->stride[0], rl, yl))
    const bool rb = res ? is_bf16(res) : is_bf16(x);
    if (is_bf16(x)) {
        if (rb) { if (is_bf16(y)) GEN_PS(uint16_t, uint16_t, uint16_t); GEN_PS(uint16_t, uint16_t, float); }
        if (is_bf16(y)) GEN_PS(uint16_t, float, uint16_t);
        GEN_PS(uint16_t, float, float);
    }
    if (rb) { if (is_bf16(y)) GEN_PS(float, uint16_t, uint16_t); GEN_PS(float, uint16_t, float); }
    if (is_bf16(y)) GEN_PS(float, float, uint16_t);
    GEN_PS(float, float, float);
#undef GEN_PS
}

/* pool_rows (k >= 1024): x [rows k, n] and y [rows, n], bf16, row pitches honoured. */
extern "C" int gen_rad_pool_rows_wide(const RadArgs* a, RadStream s) {
    const RadTensor *X = gen_opt(a, 0), *Y = gen_opt(a, 1);
    if (!X || !Y) return GEN_NO(RAD_E_INVAL);
    if (!is_bf16(X) || !is_bf16(Y)) return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), k = gen_geti_or(a, "k", 0);
    if (n <= 0 || n >= (1ll << 31) || k <= 0) return GEN_NO(RAD_E_SHAPE);
    long long Mx = 0, My = 0;
    const long long x_ld = gen_rows_pitch(X, n, &Mx), y_ld = gen_rows_pitch(Y, n, &My);
    if (x_ld < 0 || y_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (Mx <= 0 || Mx % k || My < Mx / k) return GEN_NO(RAD_E_SHAPE);
    const long long ncb = (n + 31) / 32, blocks = ncb * (Mx / k);
    if (blocks > 0x7fffffffLL) return GEN_NO(RAD_E_SHAPE);
    return done(GEN_EMIT(s, pool_rows_wide_kernel, dim3((unsigned)blocks), dim3(1024), 0,
                         (const uint16_t*)gen_addr(X), (uint16_t*)gen_addr(Y), (int)n, (int)k,
                         (float)gen_getf(a, "mult", 1.0), x_ld, y_ld, (int)ncb));
}

/* wavelet_blur: x, geom, y; x and y bf16 or f32 (one dtype, rows at their pitch), geom i32 [4]. */
extern "C" int gen_rad_wavelet_blur(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *g = gen_opt(a, 1), *y = gen_opt(a, 2);
    if (!x || !g || !y) return GEN_NO(RAD_E_INVAL);
    if (!is_fl(x) || y->dtype != x->dtype || g->dtype != RAD_I32) return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0);
    if (n <= 0 || gen_numel(g) < 4 || !gen_contig(g)) return GEN_NO(RAD_E_SHAPE);
    long long ry = 0, yl = 0, rx = 0, xl = 0;
    if (!rows_of(y, n, &ry, &yl) || !rows_of(x, n, &rx, &xl)) return GEN_NO(RAD_E_STRIDE);
    if (ry <= 0 || rx < ry) return GEN_NO(RAD_E_SHAPE);
    const unsigned nb = blocks_for(ry * n);
    if (!nb) return GEN_NO(RAD_E_SHAPE);
    if (is_bf16(x))
        return done(GEN_EMIT(s, wavelet_blur_kernel<uint16_t>, dim3(nb), dim3(kFT), 0,
                             (const uint16_t*)gen_addr(x), (const int*)gen_addr(g),
                             (uint16_t*)gen_addr(y), ry, (int)n, xl, yl));
    return done(GEN_EMIT(s, wavelet_blur_kernel<float>, dim3(nb), dim3(kFT), 0,
                         (const float*)gen_addr(x), (const int*)gen_addr(g), (float*)gen_addr(y),
                         ry, (int)n, xl, yl));
}

/* conv2d_dw: x, w, b?, g?, y; x, g, y bf16 (rows at their pitch), w and b bf16 or f32 (one dtype). */
extern "C" int gen_rad_conv2d_dw(const RadArgs* a, RadStream s) {
    if (a->n_t < 5) return GEN_NO(RAD_E_INVAL);
    const RadTensor *x = gen_opt(a, 0), *w = gen_opt(a, 1), *b = gen_opt(a, 2),
                    *g = gen_opt(a, 3), *y = gen_opt(a, 4);
    if (!x || !w || !y) return GEN_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(y) || (g && !is_bf16(g)) || !is_fl(w) ||
        (b && b->dtype != w->dtype))
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), width = gen_geti_or(a, "width", 0);
    const long long k = gen_geti_or(a, "k", 3);
    const char* act_s = gen_gets(a, "act");
    int act = 0;
    if (act_s && *act_s) {
        if (!strcmp(act_s, "gelu")) act = 1;
        else if (strcmp(act_s, "none") != 0) return GEN_NO(RAD_E_SCHEMA);
    }
    if (n <= 0 || width <= 0 || k <= 0 || k % 2 == 0) return GEN_NO(RAD_E_SHAPE);
    if (!gen_contig(w) || (b && !gen_contig(b))) return GEN_NO(RAD_E_STRIDE);
    long long ry = 0, yl = 0, rx = 0, xl = 0, rg = 0, gl = 0;
    if (!rows_of(y, n, &ry, &yl) || !rows_of(x, n, &rx, &xl) || (g && !rows_of(g, n, &rg, &gl)))
        return GEN_NO(RAD_E_STRIDE);
    if (ry <= 0 || ry % width || rx < ry || (g && rg < ry) || gen_numel(w) < n * k * k ||
        (b && gen_numel(b) < n))
        return GEN_NO(RAD_E_SHAPE);
    const long long total = ry * n;
    const unsigned nb = blocks_for(total);
    if (!nb) return GEN_NO(RAD_E_SHAPE);
    const int H = (int)(ry / width);
#define GEN_DW(TW)                                                                                 \
    return done(GEN_EMIT(s, conv2d_dw_kernel<TW>, dim3(nb), dim3(kFT), 0,                          \
                         (const uint16_t*)gen_addr(x), (const TW*)gen_addr(w),                     \
                         b ? (const TW*)gen_addr(b) : nullptr,                                     \
                         g ? (const uint16_t*)gen_addr(g) : nullptr, (uint16_t*)gen_addr(y),       \
                         total, (int)n, (int)width, H, (int)k, act, xl, gl, yl))
    if (is_bf16(w)) GEN_DW(uint16_t);
    GEN_DW(float);
#undef GEN_DW
}

/* attn_swin: q, k, v, bias, out; q/k/v/out bf16 at their pitch, bias bf16 or f32 [T, n_head]. */
extern "C" int gen_rad_attn_swin(const RadArgs* a, RadStream s) {
    const RadTensor *q = gen_opt(a, 0), *k = gen_opt(a, 1), *v = gen_opt(a, 2),
                    *bias = gen_opt(a, 3), *o = gen_opt(a, 4);
    if (!q || !k || !v || !bias || !o) return GEN_NO(RAD_E_INVAL);
    if (!is_bf16(q) || !is_bf16(k) || !is_bf16(v) || !is_bf16(o) || !is_fl(bias))
        return GEN_NO(RAD_E_DTYPE);
    const long long hd = gen_geti_or(a, "head_dim", 0), nh = gen_geti_or(a, "n_head", 0);
    const long long width = gen_geti_or(a, "width", 0);
    const long long wh = gen_geti_or(a, "win_h", 0), ww = gen_geti_or(a, "win_w", 0);
    const long long sh = gen_geti_or(a, "shift_h", 0), sw = gen_geti_or(a, "shift_w", 0);
    const float scale = (float)gen_getf(a, "scale", 1.0);
    if (hd <= 0 || hd > 64 || nh <= 0 || width <= 0 || wh <= 0 || ww <= 0 || sh < 0 || sw < 0 ||
        sh >= wh || sw >= ww)
        return GEN_NO(RAD_E_SHAPE);
    const long long C = hd * nh;
    long long ro = 0, ol = 0, rq = 0, ql = 0, rk = 0, kl = 0, rv = 0, vl = 0;
    if (!rows_of(o, C, &ro, &ol) || !rows_of(q, C, &rq, &ql) || !rows_of(k, C, &rk, &kl) ||
        !rows_of(v, C, &rv, &vl))
        return GEN_NO(RAD_E_STRIDE);
    if (!gen_contig(bias)) return GEN_NO(RAD_E_STRIDE);
    if (ro <= 0 || ro % width) return GEN_NO(RAD_E_SHAPE);
    const long long H = ro / width;
    const long long T = (2 * wh - 1) * (2 * ww - 1);
    if (H % wh || width % ww || rq < ro || rk < ro || rv < ro || gen_numel(bias) < T * nh)
        return GEN_NO(RAD_E_SHAPE);
    const int HD = hd <= 32 ? 32 : 64;
    const size_t lds = (size_t)2 * wh * ww * HD * 2 + (size_t)T * 4;
    if (lds > 65536) return GEN_NO(RAD_E_UNSUPPORTED);
    const long long nwin = (H / wh) * (width / ww);
    if (nwin * nh > 0x7fffffffLL) return GEN_NO(RAD_E_SHAPE);
#define GEN_SW(HDV, TB)                                                                            \
    return done(GEN_EMIT(s, (attn_swin_kernel<HDV, TB>), dim3((unsigned)(nwin * nh)), dim3(kFT),  \
                         lds, (const uint16_t*)gen_addr(q), (const uint16_t*)gen_addr(k),         \
                         (const uint16_t*)gen_addr(v), (const TB*)gen_addr(bias),                  \
                         (uint16_t*)gen_addr(o), (int)hd, (int)nh, (int)width, (int)H, (int)wh,    \
                         (int)ww, (int)sh, (int)sw, scale, ql, kl, vl, ol, (int)nwin))
    if (HD == 32) { if (is_bf16(bias)) GEN_SW(32, uint16_t); GEN_SW(32, float); }
    if (is_bf16(bias)) GEN_SW(64, uint16_t);
    GEN_SW(64, float);
#undef GEN_SW
}

/* attn_xca_map: q, k, temp, A; q/k bf16 at their pitch, temp bf16 or f32, A f32 [C, hd]. */
extern "C" int gen_rad_attn_xca_map(const RadArgs* a, RadStream s) {
    const RadTensor *q = gen_opt(a, 0), *k = gen_opt(a, 1), *temp = gen_opt(a, 2),
                    *A = gen_opt(a, 3);
    if (!q || !k || !temp || !A) return GEN_NO(RAD_E_INVAL);
    if (!is_bf16(q) || !is_bf16(k) || !is_fl(temp) || A->dtype != RAD_F32)
        return GEN_NO(RAD_E_DTYPE);
    const long long hd = gen_geti_or(a, "head_dim", 0), nh = gen_geti_or(a, "n_head", 0);
    if (hd <= 0 || hd > 64 || nh <= 0) return GEN_NO(RAD_E_SHAPE);
    const long long C = hd * nh;
    long long rq = 0, ql = 0, rk = 0, kl = 0;
    if (!rows_of(q, C, &rq, &ql) || !rows_of(k, C, &rk, &kl)) return GEN_NO(RAD_E_STRIDE);
    if (!gen_contig(A) || !gen_contig(temp)) return GEN_NO(RAD_E_STRIDE);
    if (rq <= 0 || rk < rq || gen_numel(temp) < nh || gen_numel(A) < C * hd || C > 0x7fffffffLL)
        return GEN_NO(RAD_E_SHAPE);
#define GEN_XM(HDV, TT)                                                                            \
    return done(GEN_EMIT(s, (attn_xca_map_kernel<HDV, TT>), dim3((unsigned)C), dim3(kFT), 0,       \
                         (const uint16_t*)gen_addr(q), (const uint16_t*)gen_addr(k),               \
                         (const TT*)gen_addr(temp), (float*)gen_addr(A), rq, (int)hd, ql, kl))
    if (hd <= 32) { if (is_bf16(temp)) GEN_XM(32, uint16_t); GEN_XM(32, float); }
    if (is_bf16(temp)) GEN_XM(64, uint16_t);
    GEN_XM(64, float);
#undef GEN_XM
}

/* attn_xca_apply: A, v, out; A f32 [C, hd], v/out bf16 at their pitch. */
extern "C" int gen_rad_attn_xca_apply(const RadArgs* a, RadStream s) {
    const RadTensor *A = gen_opt(a, 0), *v = gen_opt(a, 1), *o = gen_opt(a, 2);
    if (!A || !v || !o) return GEN_NO(RAD_E_INVAL);
    if (A->dtype != RAD_F32 || !is_bf16(v) || !is_bf16(o)) return GEN_NO(RAD_E_DTYPE);
    const long long hd = gen_geti_or(a, "head_dim", 0), nh = gen_geti_or(a, "n_head", 0);
    if (hd <= 0 || nh <= 0) return GEN_NO(RAD_E_SHAPE);
    const long long C = hd * nh;
    if (C * hd * 4 > 65536) return GEN_NO(RAD_E_UNSUPPORTED);
    long long ro = 0, ol = 0, rv = 0, vl = 0;
    if (!rows_of(o, C, &ro, &ol) || !rows_of(v, C, &rv, &vl) || !gen_contig(A))
        return GEN_NO(RAD_E_STRIDE);
    if (ro <= 0 || rv < ro || gen_numel(A) < C * hd || (ro + kXcaRows - 1) / kXcaRows > 0x7fffffffLL)
        return GEN_NO(RAD_E_SHAPE);
    return done(GEN_EMIT(s, attn_xca_apply_kernel, dim3((unsigned)((ro + kXcaRows - 1) / kXcaRows)),
                         dim3(kFT), (size_t)(C * hd * 4), (const float*)gen_addr(A),
                         (const uint16_t*)gen_addr(v), (uint16_t*)gen_addr(o), ro, (int)C,
                         (int)hd, vl, ol));
}

/* gate_mix: a, gc, b, gr, y; all bf16, gc one row [1, n], gr a column [M, 1] at its pitch. */
extern "C" int gen_rad_gate_mix(const RadArgs* a, RadStream s) {
    const RadTensor *A = gen_opt(a, 0), *gc = gen_opt(a, 1), *B = gen_opt(a, 2),
                    *gr = gen_opt(a, 3), *y = gen_opt(a, 4);
    if (!A || !gc || !B || !gr || !y) return GEN_NO(RAD_E_INVAL);
    if (!is_bf16(A) || !is_bf16(gc) || !is_bf16(B) || !is_bf16(gr) || !is_bf16(y))
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0);
    if (n <= 0) return GEN_NO(RAD_E_SHAPE);
    long long ry = 0, yl = 0, ra = 0, al = 0, rb = 0, bl = 0;
    if (!rows_of(y, n, &ry, &yl) || !rows_of(A, n, &ra, &al) || !rows_of(B, n, &rb, &bl))
        return GEN_NO(RAD_E_STRIDE);
    if (gr->rank < 1 || gc->rank < 1) return GEN_NO(RAD_E_SHAPE);
    const long long gr_ld = gr->stride[0], gc_s = gc->stride[gc->rank - 1];
    if (ry <= 0 || ra < ry || rb < ry || gr->shape[0] < ry || gen_numel(gc) < n)
        return GEN_NO(RAD_E_SHAPE);
    const long long total = ry * n;
    const unsigned nb = blocks_for(total);
    if (!nb) return GEN_NO(RAD_E_SHAPE);
    return done(GEN_EMIT(s, gate_mix_kernel, dim3(nb), dim3(kFT), 0, (const uint16_t*)gen_addr(A),
                         (const uint16_t*)gen_addr(gc), (const uint16_t*)gen_addr(B),
                         (const uint16_t*)gen_addr(gr), (uint16_t*)gen_addr(y), total, (int)n, al,
                         gc_s, bl, gr_ld, yl));
}
