/* r3d_nemochonk_elem_bf16.hip -- NemoChonk-Nano's (mistrallarge5) elementwise ops on bf16 rows,
 * the gfx11 copy of libr4d/r4d_nemochonk_elem_bf16.hip (the same kernels: nothing in them is
 * gfx12-specific, but for the fused quantiser, written here for the software E4M3 encoder):
 *
 *   relu2_clamped   y = max(limit tanh(x / limit), 0)^2, the experts' and dense FFN's activation
 *   relu2_clamped_quant_fp8   the same with quant_act_fp8 at a scale per 32 columns behind it
 *   relu2_clamped_had_quant_i8g, wres_read_had_quant_i8g   the producers of an int8 trunk's inputs:
 *                   relu2_clamped, and wres_read with the RMS norm behind it, each into
 *                   had_quant_act_i8g at a scale per 128 columns
 *   wres_read       y = sum_k round(sigmoid(r_k)) s_k over the packed wide-residual streams
 *   wres_write      s_k = round(round(s_k gamma_k) + U beta_k), in place
 *
 * The arithmetic and every rounding point are libref's (ref_elementwise.cpp ref_relu2_clamped,
 * ref_wres.cpp), in the same order: libr3d builds -ffp-contract=off, so `acc + f * s` is a multiply
 * then an add, as there. What is not bit-for-bit is the transcendental: libm's tanhf / the host
 * exp against the device's tanhf / expf, each within an ulp or two of f32. Every one of them is
 * rounded to bf16 before it is used (the wres coefficients, relu2's clamp with `round`) or feeds
 * one bf16 rounding (relu2 without `round`), so the outputs agree but for the rare value an f32
 * ulp pushes across a bf16 rounding boundary: one bf16 ulp at most, which libr4d's selftest allows.
 *
 * All three are memory-bound row ops; nothing here is worth a matrix core. Each thread owns eight
 * consecutive columns of one row when every row pitch and base allows a 16-byte access (the
 * model's widths -- 3072, 4096, 12288 -- always do), else one column. The grid is flat over
 * (row, column group) with a grid-stride loop, so a routed step's 10 x tokens rows (past
 * gridDim.y's 65535) need no second form.
 *
 * The wide-residual coefficients are per-layer constants (spec skeleton.md §3): one logit a stream,
 * at most 8 streams, read and turned into a bf16-rounded factor by each thread -- three to sixteen
 * transcendentals against a row of 3 x 3072 loads is noise, and it keeps the launch a single
 * kernel with no scratch.
 */
#include <hip/hip_runtime.h>

#include "r3d_args.h"
#include "r3d.h"
#include "r3d_common.h"
#include "r3d_codecs.h"
#include "r3d_fwht.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxStreams = 8;   /* ref_wres.cpp's kMaxStreams */

/* bf16 rounding exactly as the host's rad_f32_to_bf16 (st_dt): nearest even, a NaN kept NaN
 * (r3d_codecs.h's f32_to_bf16 quiets a NaN as libr4d's bf16_hi_rne_nan does). */
__device__ __forceinline__ uint16_t rne(float f) { return f32_to_bf16(f); }
__device__ __forceinline__ float bf(uint16_t h) { return bf16_to_f32(h); }
__device__ __forceinline__ float rnd(float f) { return bf(rne(f)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

/* A coefficient operand (logit) as f32: f32 or bf16 storage, element k at stride `st`. */
__device__ __forceinline__ float coef(const void* p, int bf16, long st, int k) {
    return bf16 ? bf(((const uint16_t*)p)[(long)k * st]) : ((const float*)p)[(long)k * st];
}

/* ================================================================== relu2_clamped */
/* `inv` is 1 / limit when that is exact (limit a power of two, the model's 16), where x * inv is
 * x / limit to the bit and a multiply instead of a correctly rounded division; 0 otherwise. */
__device__ __forceinline__ float relu2c(float v, float limit, float inv, int round) {
    float t = limit * tanhf(inv != 0.0f ? v * inv : v / limit);
    if (round) t = rnd(t);
    if (!(t >= 0.0f) && !(t != t)) t = 0.0f;   /* max(t, 0), NaN propagating (libref's) */
    return t * t;
}

template <int V>
__global__ __launch_bounds__(kThreads) void relu2_clamped_kernel(
    const uint16_t* x, uint16_t* y, long rows, long n, long xld,
    long yld, float limit, float inv, int round) {
    const long groups = n / V, total = rows * groups;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < total;
         i += (long)gridDim.x * kThreads) {
        const long r = i / groups, c = (i - r * groups) * V;
        if constexpr (V == 8) {
            const uint4 in = *(const uint4*)(x + r * xld + c);
            const uint32_t w[4] = { in.x, in.y, in.z, in.w };
            uint32_t o[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float lo = relu2c(bf((uint16_t)w[q]), limit, inv, round);
                const float hi = relu2c(bf((uint16_t)(w[q] >> 16)), limit, inv, round);
                o[q] = (uint32_t)rne(lo) | ((uint32_t)rne(hi) << 16);
            }
            *(uint4*)(y + r * yld + c) = make_uint4(o[0], o[1], o[2], o[3]);
        } else {
            y[r * yld + c] = rne(relu2c(bf(x[r * xld + c]), limit, inv, round));
        }
    }
}

/* A wave's 128 columns, four a lane, rotated and quantised to int8 at one scale: libref's
 * had_i8g_row at group 128. */
__device__ __forceinline__ void had_i8g_wave(float (&v)[4], int lane, uint8_t* q, float* s) {
    r3d_fwht_wave<128>(v, lane);
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = r3d_xor_max<32>(m);
    const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f, isc = 1.0f / sc;
    if (lane == 0) *s = sc;
    uint32_t w = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float c = v[j] * isc;
        if (c > 127.0f) c = 127.0f;
        if (c < -127.0f) c = -127.0f;
        w |= (uint32_t)(uint8_t)f32_to_i8_rtne(c) << (8 * j);
    }
    *(uint32_t*)(q + lane * 4) = w;
}

/* ================================================================== relu2_clamped_had_quant_i8g */
__global__ __launch_bounds__(kThreads) void relu2_clamped_had_quant_i8g_kernel(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint16_t* __restrict__ y, uint32_t total, uint32_t ng, long xld, long qld, long sld, long yld,
    float limit, float inv, int round) {
    const int lane = threadIdx.x & 31;
    for (uint32_t g = blockIdx.x * (kThreads / 32) + threadIdx.x / 32; g < total;
         g += gridDim.x * (kThreads / 32)) {
        const uint32_t r = g / ng, kb = g - r * ng;
        const long c0 = (long)kb * 128;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const long c = c0 + lane * 4 + j;
            const uint16_t h = rne(relu2c(bf(x[(long)r * xld + c]), limit, inv, round));
            if (y) y[(long)r * yld + c] = h;
            v[j] = bf(h);
        }
        had_i8g_wave(v, lane, q + (long)r * qld + c0, s + (long)r * sld + kb);
    }
}

/* ================================================================== wres_read_had_quant_i8g */
constexpr int kWresHadMaxN = 8192;
/* A workgroup a row. The read (bf16-rounded, as wres_read stores it) waits in LDS for the row's
 * mean square, so the streams are read once. */
__global__ __launch_bounds__(kThreads) void wres_read_had_quant_i8g_kernel(
    const uint16_t* __restrict__ st, const void* __restrict__ logit, const void* __restrict__ gain,
    uint8_t* __restrict__ q, float* __restrict__ s, uint16_t* __restrict__ y, int n, int ns, long sld,
    long qld, long scld, long yld, int lbf16, long lst, int wbf16, float eps, float wadd) {
    __shared__ uint16_t rd[kWresHadMaxN];
    __shared__ float part[kThreads / 32];
    const long row = blockIdx.x;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    float f[kMaxStreams];
#pragma unroll
    for (int k = 0; k < kMaxStreams; ++k) f[k] = k < ns ? rnd(sigm(coef(logit, lbf16, lst, k))) : 0.0f;
    const uint16_t* sr = st + row * sld;
    float ss = 0.0f;
    for (int c0 = (int)threadIdx.x * 4; c0 < n; c0 += kThreads * 4) {
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int k = 0; k < ns; ++k)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] = acc[j] + f[k] * bf(sr[(long)k * n + c0 + j]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint16_t h = rne(acc[j]);
            rd[c0 + j] = h;
            ss += bf(h) * bf(h);
        }
    }
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) ss += __shfl_xor(ss, m, 32);
    if (lane == 0) part[wave] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) tot += part[w];
    const float rs = 1.0f / sqrtf(tot / (float)n + eps);
    for (int kb = wave; kb < n / 128; kb += kThreads / 32) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = kb * 128 + lane * 4 + j;
            const uint16_t h = rne(bf(rd[c]) * rs * (coef(gain, wbf16, 1, c) + wadd));
            if (y) y[row * yld + c] = h;
            v[j] = bf(h);
        }
        had_i8g_wave(v, lane, q + row * qld + (long)kb * 128, s + row * scld + kb);
    }
}

/* ================================================================== relu2_clamped_quant_fp8 */
/* The codes are taken over the bf16-rounded output, so the pair's bits without the plane between
 * them. Eight lanes a 32-column group, four columns a lane, four groups a wave. `active` caps the
 * rows at min(rows, *active): the empty tail of a routed step. */
template <bool UE8M0>
__global__ __launch_bounds__(kThreads) void relu2_clamped_quant_fp8_g32_kernel(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint16_t* __restrict__ y, const int32_t* __restrict__ active, uint32_t rows, uint32_t ng,
    long xld, long qld, long sld, long yld, float limit, float inv, int round) {
    constexpr float kTop = 448.0f;                     /* E4M3's largest finite value */
    const uint32_t lane = threadIdx.x & 31, sl = lane & 7;
    const int act = active ? *active : (int)rows;
    const uint32_t lim = act <= 0 ? 0u : (uint32_t)act < rows ? (uint32_t)act : rows;
    const uint32_t total = lim * ng;
    for (uint32_t g = blockIdx.x * (kThreads / 8) + threadIdx.x / 8; g < total;
         g += gridDim.x * (kThreads / 8)) {
        const uint32_t r = g / ng, kb = g - r * ng;
        const long c0 = (long)kb * 32 + sl * 4;
        const uint16_t* xr = x + (long)r * xld + c0;
        float v[4], m = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint16_t h = rne(relu2c(bf(xr[j]), limit, inv, round));
            if (y) y[(long)r * yld + c0 + j] = h;
            v[j] = bf(h);
            m = fmaxf(m, fabsf(v[j]));
        }
        m = r3d_xor_max<8>(m);
        float sc = 1.0f;
        if (m > 0.0f) {
            sc = m * (1.0f / kTop);
            if constexpr (UE8M0) {                     /* libref's ue8m0_ceil (ref_common.h) */
                if (sc < 1.17549435e-38f) sc = 1.17549435e-38f;
                const uint32_t b = __float_as_uint(sc);
                uint32_t e = (b & 0x7f800000u) + ((b & 0x7fffffu) ? 0x800000u : 0u);
                sc = __uint_as_float(e > 0x7f000000u ? 0x7f000000u : e);
            }
        }
        if (sl == 0) s[(long)r * sld + kb] = sc;
        const float isc = 1.0f / sc;
#pragma unroll
        for (int j = 0; j < 4; ++j) {                  /* not fminf: a NaN stays a NaN */
            v[j] *= isc;
            if (v[j] > kTop) v[j] = kTop;
            if (v[j] < -kTop) v[j] = -kTop;
        }
        *(uint32_t*)(q + (long)r * qld + c0) = e4m3x2_pack(v[0], v[1]) | (e4m3x2_pack(v[2], v[3]) << 16);
    }
}

/* ================================================================== wres_read */
template <int V>
__global__ __launch_bounds__(kThreads) void wres_read_kernel(
    const uint16_t* __restrict__ s, const void* __restrict__ logit, uint16_t* __restrict__ y,
    long rows, long n, int ns, long sld, long yld, int lbf16, long lst) {
    float f[kMaxStreams];
#pragma unroll
    for (int k = 0; k < kMaxStreams; ++k) f[k] = k < ns ? rnd(sigm(coef(logit, lbf16, lst, k))) : 0.0f;
    const long groups = n / V, total = rows * groups;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < total;
         i += (long)gridDim.x * kThreads) {
        const long r = i / groups, c = (i - r * groups) * V;
        const uint16_t* srow = s + r * sld + c;
        float acc[V];
#pragma unroll
        for (int e = 0; e < V; ++e) acc[e] = 0.0f;
        for (int k = 0; k < ns; ++k) {
            const uint16_t* sk = srow + (long)k * n;
            if constexpr (V == 8) {
                const uint4 in = *(const uint4*)sk;
                const uint32_t w[4] = { in.x, in.y, in.z, in.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float p0 = f[k] * bf((uint16_t)w[q]);
                    const float p1 = f[k] * bf((uint16_t)(w[q] >> 16));
                    acc[2 * q] = acc[2 * q] + p0;
                    acc[2 * q + 1] = acc[2 * q + 1] + p1;
                }
            } else {
                const float p = f[k] * bf(sk[0]);
                acc[0] = acc[0] + p;
            }
        }
        if constexpr (V == 8) {
            uint32_t o[4];
#pragma unroll
            for (int q = 0; q < 4; ++q)
                o[q] = (uint32_t)rne(acc[2 * q]) | ((uint32_t)rne(acc[2 * q + 1]) << 16);
            *(uint4*)(y + r * yld + c) = make_uint4(o[0], o[1], o[2], o[3]);
        } else {
            y[r * yld + c] = rne(acc[0]);
        }
    }
}

/* ================================================================== wres_write */
template <int V>
__global__ __launch_bounds__(kThreads) void wres_write_kernel(
    const uint16_t* __restrict__ u, const uint16_t* __restrict__ u2, const void* __restrict__ wl,
    const void* __restrict__ rl, uint16_t* __restrict__ s, long rows, long n, int ns, long uld,
    long u2ld, long sld, int wbf16, long wst, int rbf16, long rst, float mf) {
    float beta[kMaxStreams], gamma[kMaxStreams];
#pragma unroll
    for (int k = 0; k < kMaxStreams; ++k) {
        if (k < ns) {
            beta[k] = rnd(2.0f * sigm(coef(wl, wbf16, wst, k)));
            const float fg = mf * sigm(-coef(rl, rbf16, rst, k));
            gamma[k] = rnd(1.0f - fg);
        } else {
            beta[k] = gamma[k] = 0.0f;
        }
    }
    const long groups = n / V, total = rows * groups;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < total;
         i += (long)gridDim.x * kThreads) {
        const long r = i / groups, c = (i - r * groups) * V;
        float uv[V];
        if constexpr (V == 8) {
            const uint4 a = *(const uint4*)(u + r * uld + c);
            const uint32_t wa[4] = { a.x, a.y, a.z, a.w };
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uv[2 * q] = bf((uint16_t)wa[q]);
                uv[2 * q + 1] = bf((uint16_t)(wa[q] >> 16));
            }
            if (u2) {
                const uint4 b = *(const uint4*)(u2 + r * u2ld + c);
                const uint32_t wb[4] = { b.x, b.y, b.z, b.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uv[2 * q] = rnd(uv[2 * q] + bf((uint16_t)wb[q]));
                    uv[2 * q + 1] = rnd(uv[2 * q + 1] + bf((uint16_t)(wb[q] >> 16)));
                }
            }
        } else {
            uv[0] = bf(u[r * uld + c]);
            if (u2) uv[0] = rnd(uv[0] + bf(u2[r * u2ld + c]));
        }
        uint16_t* srow = s + r * sld + c;
        for (int k = 0; k < ns; ++k) {
            uint16_t* sk = srow + (long)k * n;
            const float g = gamma[k], b = beta[k];
            if constexpr (V == 8) {
                const uint4 in = *(const uint4*)sk;
                const uint32_t w[4] = { in.x, in.y, in.z, in.w };
                uint32_t o[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float k0 = rnd(bf((uint16_t)w[q]) * g);
                    const float k1 = rnd(bf((uint16_t)(w[q] >> 16)) * g);
                    const float a0 = uv[2 * q] * b, a1 = uv[2 * q + 1] * b;
                    o[q] = (uint32_t)rne(k0 + a0) | ((uint32_t)rne(k1 + a1) << 16);
                }
                *(uint4*)sk = make_uint4(o[0], o[1], o[2], o[3]);
            } else {
                const float kept = rnd(bf(sk[0]) * g);
                const float add = uv[0] * b;
                sk[0] = rne(kept + add);
            }
        }
    }
}

/* A flat grid over `total` work items: enough blocks to fill the card several times over, the
 * grid-stride loop covering the rest. */
unsigned grid_for(long total) {
    const long blocks = (total + kThreads - 1) / kThreads;
    return (unsigned)(blocks < 1 ? 1 : blocks > 8192 ? 8192 : blocks);
}

bool al16(const void* p) { return ((uintptr_t)p & 15u) == 0; }

/* A one-element-per-stream coefficient operand: f32 or bf16, at least `ns` elements, its last
 * axis' stride. */
int coef_operand(const RadTensor* t, int ns, int* is_bf16, long* st) {
    if (!t || !t->data) return RAD_E_INVAL;
    if (t->dtype != RAD_F32 && t->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (r3d_numel(t) < ns) return RAD_E_SHAPE;
    *is_bf16 = t->dtype == RAD_BF16;
    *st = t->rank >= 1 && t->stride[t->rank - 1] > 0 ? t->stride[t->rank - 1] : 1;
    return RAD_OK;
}

int done() { return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE); }

}  /* namespace */

/* relu2_clamped over [M, n] bf16 rows, each operand at its own row pitch. */
extern "C" int r3d_rad_relu2_clamped(const RadArgs* a, RadStream stream) {
    const RadTensor* x = r3d_opt(a, 0);
    const RadTensor* y = r3d_opt(a, 1);
    if (!x || !y || !x->data || !y->data) return R3D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16) return R3D_NO(RAD_E_DTYPE);
    const double limit = r3d_getf(a, "limit", 0.0);
    if (!std::isfinite(limit) || !(limit > 0.0)) return R3D_NO(RAD_E_SHAPE);
    const int round = r3d_geti_or(a, "round", 0) != 0;
    const long long n = r3d_geti_or(a, "n", y->rank ? y->shape[y->rank - 1] : 0);
    if (n <= 0) return R3D_NO(RAD_E_SHAPE);
    long long rows = 0, xrows = 0;
    const long long yld = r3d_rows_pitch(y, n, &rows);
    const long long xld = r3d_rows_pitch(x, n, &xrows);
    if (yld < 0 || xld < 0) return R3D_NO(RAD_E_STRIDE);
    if (rows <= 0 || xrows < rows) return R3D_NO(RAD_E_SHAPE);
    const bool v8 = n % 8 == 0 && xld % 8 == 0 && yld % 8 == 0 && al16(x->data) && al16(y->data);
    const long total = rows * (v8 ? n / 8 : n);
    /* The reciprocal only where it is exact: a power of two whose inverse is a normal float. */
    const float lf = (float)limit;
    int ex = 0;
    const float inv = std::frexp(lf, &ex) == 0.5f && ex > -125 && ex < 126 ? std::ldexp(1.0f, 1 - ex)
                                                                         : 0.0f;
    if (v8)
        hipLaunchKernelGGL(relu2_clamped_kernel<8>, dim3(grid_for(total)), dim3(kThreads), 0,
                           (hipStream_t)stream, (const uint16_t*)x->data, (uint16_t*)y->data,
                           (long)rows, (long)n, (long)xld, (long)yld, lf, inv, round);
    else
        hipLaunchKernelGGL(relu2_clamped_kernel<1>, dim3(grid_for(total)), dim3(kThreads), 0,
                           (hipStream_t)stream, (const uint16_t*)x->data, (uint16_t*)y->data,
                           (long)rows, (long)n, (long)xld, (long)yld, lf, inv, round);
    return done();
}

/* Operands: x | q scale [out_bf16] [active_rows]. */
extern "C" int r3d_rad_relu2_clamped_quant_fp8(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return R3D_NO(RAD_E_INVAL);
    const RadTensor *x = r3d_opt(a, 0), *q = r3d_opt(a, 1), *s = r3d_opt(a, 2),
                    *y = a->n_t > 3 ? r3d_opt(a, 3) : nullptr, *ar = a->n_t > 4 ? r3d_opt(a, 4) : nullptr;
    if (!x || !q || !s || !x->data || !q->data || !s->data) return R3D_NO(RAD_E_INVAL);
    if (y && !y->data) y = nullptr;
    if (ar && !ar->data) ar = nullptr;
    if (x->dtype != RAD_BF16 || q->dtype != RAD_F8E4M3 || s->dtype != RAD_F32 ||
        (y && y->dtype != RAD_BF16) || (ar && ar->dtype != RAD_I32))
        return R3D_NO(RAD_E_DTYPE);
    const double limit = r3d_getf(a, "limit", 0.0);
    const long long n = r3d_geti_or(a, "n", 0);
    if (!std::isfinite(limit) || !(limit > 0.0) || r3d_geti_or(a, "group", 32) != 32 || n <= 0 ||
        n % 32 || (ar && r3d_numel(ar) < 1))
        return R3D_NO(RAD_E_SHAPE);
    long long rows = 0, qrows = 0, srows = 0, yrows = 0;
    const long long xld = r3d_rows_pitch(x, n, &rows), qld = r3d_rows_pitch(q, n, &qrows),
                    sld = r3d_rows_pitch(s, n / 32, &srows), yld = y ? r3d_rows_pitch(y, n, &yrows) : 0;
    if (xld < 0 || qld < 0 || sld < 0 || yld < 0 || (qld & 3) || ((uintptr_t)q->data & 3u))
        return R3D_NO(RAD_E_STRIDE);
    /* The kernel's group index is 32 bits, with a grid's stride of head room. */
    if (rows <= 0 || qrows < rows || srows < rows || (y && yrows < rows) ||
        rows > (long long)(1u << 30) / (n / 32))
        return R3D_NO(RAD_E_SHAPE);
    const float lf = (float)limit;
    int ex = 0;
    const float inv = std::frexp(lf, &ex) == 0.5f && ex > -125 && ex < 126 ? std::ldexp(1.0f, 1 - ex)
                                                                         : 0.0f;
    const int round = r3d_geti_or(a, "round", 0) != 0;
    const dim3 grid(grid_for(rows * (n / 4)));
#define R3D_RCQ(U)                                                                                 \
    hipLaunchKernelGGL(relu2_clamped_quant_fp8_g32_kernel<U>, grid, dim3(kThreads), 0,             \
                       (hipStream_t)stream, (const uint16_t*)x->data, (uint8_t*)q->data,           \
                       (float*)s->data, y ? (uint16_t*)y->data : nullptr,                          \
                       ar ? (const int32_t*)ar->data : nullptr, (uint32_t)rows, (uint32_t)(n / 32),\
                       (long)xld, (long)qld, (long)sld, (long)yld, lf, inv, round)
    if (r3d_geti_or(a, "ue8m0", 0)) R3D_RCQ(true);
    else R3D_RCQ(false);
#undef R3D_RCQ
    return done();
}

/* Operands: x | q scale [out_bf16]. */
extern "C" int r3d_rad_relu2_clamped_had_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return R3D_NO(RAD_E_INVAL);
    const RadTensor *x = r3d_opt(a, 0), *q = r3d_opt(a, 1), *s = r3d_opt(a, 2),
                    *y = a->n_t > 3 ? r3d_opt(a, 3) : nullptr;
    if (!x || !q || !s || !x->data || !q->data || !s->data) return R3D_NO(RAD_E_INVAL);
    if (y && !y->data) y = nullptr;
    if (x->dtype != RAD_BF16 || q->dtype != RAD_I8 || s->dtype != RAD_F32 || (y && y->dtype != RAD_BF16))
        return R3D_NO(RAD_E_DTYPE);
    const double limit = r3d_getf(a, "limit", 0.0);
    const long long n = r3d_geti_or(a, "n", 0);
    if (!std::isfinite(limit) || !(limit > 0.0) || r3d_geti_or(a, "group", 128) != 128 || n <= 0 || n % 128)
        return R3D_NO(RAD_E_SHAPE);
    long long rows = 0, qrows = 0, srows = 0, yrows = 0;
    const long long xld = r3d_rows_pitch(x, n, &rows), qld = r3d_rows_pitch(q, n, &qrows),
                    sld = r3d_rows_pitch(s, n / 128, &srows), yld = y ? r3d_rows_pitch(y, n, &yrows) : 0;
    if (xld < 0 || qld < 0 || sld < 0 || yld < 0 || (qld & 3) || ((uintptr_t)q->data & 3u))
        return R3D_NO(RAD_E_STRIDE);
    if (rows <= 0 || qrows < rows || srows < rows || (y && yrows < rows) ||
        rows > (long long)(1u << 30) / (n / 128))
        return R3D_NO(RAD_E_SHAPE);
    const float lf = (float)limit;
    int ex = 0;
    const float inv = std::frexp(lf, &ex) == 0.5f && ex > -125 && ex < 126 ? std::ldexp(1.0f, 1 - ex)
                                                                         : 0.0f;
    hipLaunchKernelGGL(relu2_clamped_had_quant_i8g_kernel, dim3(grid_for(rows * (n / 4))), dim3(kThreads), 0,
                       (hipStream_t)stream, (const uint16_t*)x->data, (uint8_t*)q->data, (float*)s->data,
                       y ? (uint16_t*)y->data : nullptr, (uint32_t)(rows * (n / 128)), (uint32_t)(n / 128),
                       (long)xld, (long)qld, (long)sld, (long)yld, lf, inv,
                       r3d_geti_or(a, "round", 0) != 0 ? 1 : 0);
    return done();
}

/* Operands: s r w | q scale [out_bf16]. */
extern "C" int r3d_rad_wres_read_had_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return R3D_NO(RAD_E_INVAL);
    const RadTensor *st = r3d_opt(a, 0), *r = r3d_opt(a, 1), *w = r3d_opt(a, 2), *q = r3d_opt(a, 3),
                    *sc = r3d_opt(a, 4), *y = a->n_t > 5 ? r3d_opt(a, 5) : nullptr;
    if (!st || !r || !w || !q || !sc || !st->data || !r->data || !w->data || !q->data || !sc->data)
        return R3D_NO(RAD_E_INVAL);
    if (y && !y->data) y = nullptr;
    if (st->dtype != RAD_BF16 || q->dtype != RAD_I8 || sc->dtype != RAD_F32 ||
        (w->dtype != RAD_F32 && w->dtype != RAD_BF16) || (y && y->dtype != RAD_BF16))
        return R3D_NO(RAD_E_DTYPE);
    const long long n = r3d_geti_or(a, "n", 0), ns = r3d_geti_or(a, "streams", 0);
    if (n <= 0 || n > kWresHadMaxN || n % 128 || ns < 1 || ns > kMaxStreams ||
        r3d_geti_or(a, "group", 128) != 128 || r3d_numel(w) < n)
        return R3D_NO(RAD_E_SHAPE);
    if (w->rank < 1 || w->stride[w->rank - 1] != 1) return R3D_NO(RAD_E_STRIDE);
    int rb = 0;
    long rst = 1;
    const int rc = coef_operand(r, (int)ns, &rb, &rst);
    if (rc != RAD_OK) return R3D_NO(rc);
    long long rows = 0, srows = 0, crows = 0, yrows = 0;
    const long long qld = r3d_rows_pitch(q, n, &rows), sld = r3d_rows_pitch(st, ns * n, &srows),
                    cld = r3d_rows_pitch(sc, n / 128, &crows), yld = y ? r3d_rows_pitch(y, n, &yrows) : 0;
    if (qld < 0 || sld < 0 || cld < 0 || yld < 0 || (qld & 3) || ((uintptr_t)q->data & 3u))
        return R3D_NO(RAD_E_STRIDE);
    if (rows <= 0 || rows > 0x7fffffff || srows < rows || crows < rows || (y && yrows < rows))
        return R3D_NO(RAD_E_SHAPE);
    hipLaunchKernelGGL(wres_read_had_quant_i8g_kernel, dim3((unsigned)rows), dim3(kThreads), 0,
                       (hipStream_t)stream, (const uint16_t*)st->data, r->data, w->data, (uint8_t*)q->data,
                       (float*)sc->data, y ? (uint16_t*)y->data : nullptr, (int)n, (int)ns, (long)sld,
                       (long)qld, (long)cld, (long)yld, rb, rst, w->dtype == RAD_BF16 ? 1 : 0,
                       (float)r3d_getf(a, "eps", 1e-6), (float)r3d_getf(a, "wadd", 0.0));
    return done();
}

/* wres_read: s [M, streams n], r [streams], y [M, n]. */
extern "C" int r3d_rad_wres_read(const RadArgs* a, RadStream stream) {
    if (!rad_args_have(a, 3)) return R3D_NO(RAD_E_INVAL);
    const RadTensor *s = &a->t[0], *r = &a->t[1], *y = &a->t[2];
    if (s->dtype != RAD_BF16 || y->dtype != RAD_BF16) return R3D_NO(RAD_E_DTYPE);
    const long long n = r3d_geti_or(a, "n", 0), ns = r3d_geti_or(a, "streams", 0);
    if (n <= 0 || ns < 1 || ns > kMaxStreams) return R3D_NO(RAD_E_SHAPE);
    int rb = 0;
    long rst = 1;
    const int rc = coef_operand(r, (int)ns, &rb, &rst);
    if (rc != RAD_OK) return R3D_NO(rc);
    long long rows = 0, srows = 0;
    const long long yld = r3d_rows_pitch(y, n, &rows);
    const long long sld = r3d_rows_pitch(s, ns * n, &srows);
    if (yld < 0 || sld < 0) return R3D_NO(RAD_E_STRIDE);
    if (rows <= 0 || srows < rows) return R3D_NO(RAD_E_SHAPE);
    const bool v8 = n % 8 == 0 && sld % 8 == 0 && yld % 8 == 0 && al16(s->data) && al16(y->data);
    const long total = rows * (v8 ? n / 8 : n);
#define R3D_WR(V)                                                                                  \
    hipLaunchKernelGGL(wres_read_kernel<V>, dim3(grid_for(total)), dim3(kThreads), 0,              \
                       (hipStream_t)stream, (const uint16_t*)s->data, r->data, (uint16_t*)y->data, \
                       (long)rows, (long)n, (int)ns, (long)sld, (long)yld, rb, rst)
    if (v8) R3D_WR(8);
    else    R3D_WR(1);
#undef R3D_WR
    return done();
}

/* wres_write: u [M, n], u2 [M, n] (optional), w [streams], ret [streams], s [M, streams n] in
 * place. */
extern "C" int r3d_rad_wres_write(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return R3D_NO(RAD_E_INVAL);
    const RadTensor* u  = r3d_opt(a, 0);
    const RadTensor* u2 = r3d_opt(a, 1);
    const RadTensor* wl = r3d_opt(a, 2);
    const RadTensor* rl = r3d_opt(a, 3);
    const RadTensor* s  = r3d_opt(a, 4);
    if (!u || !wl || !rl || !s || !u->data || !s->data) return R3D_NO(RAD_E_INVAL);
    if (u2 && !u2->data) u2 = nullptr;
    if (u->dtype != RAD_BF16 || s->dtype != RAD_BF16 || (u2 && u2->dtype != RAD_BF16))
        return R3D_NO(RAD_E_DTYPE);
    const long long n = r3d_geti_or(a, "n", 0), ns = r3d_geti_or(a, "streams", 0);
    if (n <= 0 || ns < 1 || ns > kMaxStreams) return R3D_NO(RAD_E_SHAPE);
    const double mf = r3d_getf(a, "max_forget", -1.0);
    if (!(mf >= 0.0 && mf <= 1.0)) return R3D_NO(RAD_E_INVAL);
    int wb = 0, rb = 0;
    long wst = 1, rst = 1;
    int rc = coef_operand(wl, (int)ns, &wb, &wst);
    if (rc == RAD_OK) rc = coef_operand(rl, (int)ns, &rb, &rst);
    if (rc != RAD_OK) return R3D_NO(rc);
    long long rows = 0, urows = 0, u2rows = 0;
    const long long sld = r3d_rows_pitch(s, ns * n, &rows);
    const long long uld = r3d_rows_pitch(u, n, &urows);
    const long long u2ld = u2 ? r3d_rows_pitch(u2, n, &u2rows) : 0;
    if (sld < 0 || uld < 0 || u2ld < 0) return R3D_NO(RAD_E_STRIDE);
    if (rows <= 0 || urows < rows || (u2 && u2rows < rows)) return R3D_NO(RAD_E_SHAPE);
    const bool v8 = n % 8 == 0 && sld % 8 == 0 && uld % 8 == 0 && u2ld % 8 == 0 &&
                    al16(s->data) && al16(u->data) && (!u2 || al16(u2->data));
    const long total = rows * (v8 ? n / 8 : n);
#define R3D_WW(V)                                                                                  \
    hipLaunchKernelGGL(wres_write_kernel<V>, dim3(grid_for(total)), dim3(kThreads), 0,             \
                       (hipStream_t)stream, (const uint16_t*)u->data,                              \
                       u2 ? (const uint16_t*)u2->data : nullptr, wl->data, rl->data,               \
                       (uint16_t*)s->data, (long)rows, (long)n, (int)ns, (long)uld, (long)u2ld,    \
                       (long)sld, wb, wst, rb, rst, (float)mf)
    if (v8) R3D_WW(8);
    else    R3D_WW(1);
#undef R3D_WW
    return done();
}
