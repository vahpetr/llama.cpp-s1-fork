/* r3d_had_quant.hip -- unified 128-wide block-Hadamard + quantisation kernels (FP8 E4M3 and I8G):
 *   - r3d_rad_gated_had_quant_fp8  (fused gate_up -> silu/sigmoid -> FWHT128 -> E4M3)
 *   - r3d_rad_gated_had_quant_i8g  (fused gate_up -> silu/sigmoid -> FWHT128 -> I8 group 128/256)
 *   - r3d_rad_had_quant_act_fp8    (x -> FWHT128 -> E4M3)
 *   - r3d_rad_had_quant_act_i8g    (x -> FWHT128 -> I8 group 128/256)
 *   - r3d_rad_gate_had_quant_i8g   (separate gate, x -> act(gate)*x -> FWHT128 -> I8 group 128/256)
 *
 * gfx1102: the FWHT's cross-lane stages are DPP, and a DPP exchange in a loop body miscompiles
 * here (a non-first wave drops out). Each kernel therefore runs the FWHT in straight-line code
 * (either single-group wave-0 or one-wave-per-(row, group) with unrolled SUB halves).
 */
#include "r3d.h"
#include "r3d_args.h"
#include "r3d_common.h"
#include "r3d_launch.h"
#include "r3d_fwht.h"
#include "r3dh_chain.h"
#include <cmath>
#include <cstring>

namespace {

constexpr uint32_t kThreads = 256;
constexpr uint32_t kWaves   = kThreads / kWave;
constexpr int      kHad     = 128;
constexpr int      kVpl     = kHad / 32;
constexpr float    kTopE4M3 = 448.0f;
constexpr float    kTopI8   = 127.0f;

enum class HadOutFmt { Fp8, I8 };
enum class HadGateMode { None, Fused };

__device__ __forceinline__ float ld_bf(const uint16_t* p, uint32_t i)
{
    return bf16_to_f32((uint16_t)ldg_u16(p + i));
}

__device__ __forceinline__ float clamp_top(float c, float top)
{
    if (c > top) c = top;
    if (c < -top) c = -top;
    return c;
}

__device__ __forceinline__ uint32_t e4m3_codes4(const float* v, float inv)
{
    const uint32_t lo = e4m3x2_pack(clamp_top(v[0] * inv, kTopE4M3),
                                    clamp_top(v[1] * inv, kTopE4M3));
    const uint32_t hi = e4m3x2_pack(clamp_top(v[2] * inv, kTopE4M3),
                                    clamp_top(v[3] * inv, kTopE4M3));
    return lo | (hi << 16);
}

__device__ __forceinline__ uint32_t i8_codes4(const float* v, float inv)
{
    const uint32_t b0 = (uint32_t)(uint8_t)f32_to_i8_rtne(clamp_top(v[0] * inv, kTopI8));
    const uint32_t b1 = (uint32_t)(uint8_t)f32_to_i8_rtne(clamp_top(v[1] * inv, kTopI8));
    const uint32_t b2 = (uint32_t)(uint8_t)f32_to_i8_rtne(clamp_top(v[2] * inv, kTopI8));
    const uint32_t b3 = (uint32_t)(uint8_t)f32_to_i8_rtne(clamp_top(v[3] * inv, kTopI8));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ float wave_max_f(float v)
{
    v = fmaxf(v, r3d_xor_lane<16>(v));
    v = fmaxf(v, r3d_xor_lane<8>(v));
    v = fmaxf(v, r3d_xor_lane<4>(v));
    v = fmaxf(v, r3d_xor_lane<2>(v));
    v = fmaxf(v, r3d_xor_lane<1>(v));
    return v;
}

template <int MODE>
__device__ __forceinline__ float gate_act(float x)
{
    const float sg = 1.0f / (1.0f + expf(-x));
    return MODE == 1 ? sg : x * sg;
}

/* Single-group (n == 128) 256-thread block kernel: covers gated_had_quant_{fp8,i8g} (group 128)
 * and had_quant_act_fp8. */
template <HadOutFmt Fmt, HadGateMode Gate, int MODE>
__global__ __launch_bounds__(kThreads) R3D_WAVES(kWaves) void had_quant_single_kernel(
    const uint16_t* __restrict__ in, uint16_t* __restrict__ yo, uint8_t* __restrict__ q,
    float* __restrict__ s, uint32_t n, uint32_t in_ld, uint32_t y_ld)
{
    __shared__ float lds[kHad];
    __shared__ float red[kWaves];
    const uint32_t row = blockIdx.x;
    const uint16_t* a  = in + (size_t)row * in_ld;
    const uint16_t* u  = a + n;
    uint8_t* qr        = q + (size_t)row * n;
    uint16_t* yop      = yo ? yo + (size_t)row * y_ld : nullptr;
    const uint32_t lane = threadIdx.x & 31, wave = threadIdx.x >> 5;

    float m = 0.0f;
    if (wave == 0) {
        const int base = (int)(lane * kVpl);
        float v[kVpl];
#pragma unroll
        for (int j = 0; j < kVpl; ++j) {
            if constexpr (Gate == HadGateMode::Fused) {
                const float xg = ld_bf(a, (uint32_t)(base + j));
                float actv;
                if constexpr (MODE == 4) {
                    const float k0 = 0.7978845608028654f, k1 = 0.044715f;
                    actv = 0.5f * xg * (1.0f + tanhf(k0 * (xg + k1 * xg * xg * xg)));
                } else {
                    const float sg = 1.0f / (1.0f + expf(-xg));
                    actv = MODE == 0 ? xg * sg : sg;
                }
                const float prod = actv * ld_bf(u, (uint32_t)(base + j));
                if constexpr (Fmt == HadOutFmt::I8) {
                    const uint16_t hb = f32_to_bf16(prod);
                    if (yop) yop[base + j] = hb;
                    v[j] = bf16_to_f32(hb);
                } else {
                    v[j] = prod;
                }
            } else {
                v[j] = (base + j < (int)n) ? ld_bf(a, (uint32_t)(base + j)) : 0.0f;
            }
        }
        r3d_fwht_wave<kHad>(v, (int)lane);
#pragma unroll
        for (int j = 0; j < kVpl; ++j) {
            lds[base + j] = v[j];
            m = fmaxf(m, fabsf(v[j]));
            if constexpr (Gate == HadGateMode::Fused && Fmt == HadOutFmt::Fp8) {
                if (yop) yop[base + j] = f32_to_bf16(v[j]);
            }
        }
    }
    m = wave_max_f(m);
    if (lane == 0) red[wave] = m;
    __syncthreads();
    m = red[0];
#pragma unroll
    for (uint32_t w = 1; w < kWaves; ++w) m = fmaxf(m, red[w]);

    float inv;
    if constexpr (Fmt == HadOutFmt::Fp8) {
        const float scale = m > 0.0f ? m * (1.0f / kTopE4M3) : 1.0f;
        inv = 1.0f / scale;
        if (threadIdx.x == 0) s[row] = scale;
    } else {
        m = m > 0.0f ? m : 1e-8f;
        inv = kTopI8 / m;
        if (threadIdx.x == 0) s[row] = m > 1e-8f ? m * (1.0f / kTopI8) : 1.0f;
    }

    if (wave == 0)
        for (uint32_t c = lane * 4; c < n; c += kWave * 4) {
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = lds[c + (uint32_t)j];
            if constexpr (Fmt == HadOutFmt::Fp8)
                *(uint32_t*)(qr + c) = e4m3_codes4(v, inv);
            else
                *(uint32_t*)(qr + c) = i8_codes4(v, inv);
        }
}

/* One-wave-per-(row, group) I8G kernel: covers had_quant_act_i8g (SUB=1,2) and
 * gated_had_quant_i8g group 256 (SUB=2). */
template <HadGateMode Gate, int MODE, int SUB>
__global__ __launch_bounds__(kWave) R3D_WAVES(8) void had_quant_wave_i8g_kernel(
    const uint16_t* __restrict__ in, uint16_t* __restrict__ yo, uint8_t* __restrict__ q,
    float* __restrict__ s, uint32_t n, uint32_t ngrp, uint32_t in_ld, uint32_t y_ld)
{
    const uint32_t row = blockIdx.x, g = blockIdx.y, lane = threadIdx.x & 31;
    const uint16_t* gr = in + (size_t)row * in_ld;
    const uint16_t* ur = gr + n;
    uint8_t* qr        = q + (size_t)row * n;
    uint16_t* yr       = yo ? yo + (size_t)row * y_ld : nullptr;
    const uint32_t c0  = g * (kHad * SUB) + lane * kVpl;

    float v[SUB][kVpl];
#pragma unroll
    for (int h = 0; h < SUB; ++h) {
#pragma unroll
        for (int j = 0; j < kVpl; ++j) {
            const uint32_t c = c0 + h * kHad + (uint32_t)j;
            if constexpr (Gate == HadGateMode::Fused) {
                const float gt = ld_bf(gr, c);
                float actv;
                if constexpr (MODE == 4) {
                    const float k0 = 0.7978845608028654f, k1 = 0.044715f;
                    actv = 0.5f * gt * (1.0f + tanhf(k0 * (gt + k1 * gt * gt * gt)));
                } else {
                    const float sg = 1.0f / (1.0f + expf(-gt));
                    actv = MODE == 0 ? gt * sg : sg;
                }
                const uint16_t hb = f32_to_bf16(actv * ld_bf(ur, c));
                if (yr) yr[c] = hb;
                v[h][j] = bf16_to_f32(hb);
            } else {
                v[h][j] = ld_bf(gr, c);
            }
        }
        r3d_fwht_wave<kHad>(v[h], (int)lane);
    }
    float m = 0.0f;
#pragma unroll
    for (int h = 0; h < SUB; ++h)
#pragma unroll
        for (int j = 0; j < kVpl; ++j) m = fmaxf(m, fabsf(v[h][j]));
    m = wave_max_f(m);
    const float sc  = m > 0.0f ? m * (1.0f / kTopI8) : 1.0f;
    const float inv = 1.0f / sc;
    if (lane == 0) s[(size_t)row * ngrp + g] = sc;
#pragma unroll
    for (int h = 0; h < SUB; ++h)
        *(uint32_t*)(qr + c0 + h * kHad) = i8_codes4(v[h], inv);
}

/* Separate-operand gate_had_quant_i8g body + chained kernel wrapper. */
template <int MODE, bool VEC, int SUB>
__device__ __forceinline__ void gate_had_quant_i8g_body(
    const uint16_t* __restrict__ g, const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    uint8_t* __restrict__ q, float* __restrict__ s, uint32_t items, uint32_t nkb, uint32_t g_ld,
    uint32_t x_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld)
{
    const uint32_t lane = threadIdx.x & (kWave - 1);
    const uint32_t item = blockIdx.x * kWaves + threadIdx.x / kWave;
    if (item >= items) return;
    const uint32_t row = item / nkb, kb = item % nkb;
    const uint32_t c0 = kb * (kHad * SUB) + lane * kVpl;
    const uint16_t* gr = g + (size_t)row * g_ld + c0;
    const uint16_t* xr = x + (size_t)row * x_ld + c0;

    uint16_t ga[SUB][kVpl], xa[SUB][kVpl], ha[SUB][kVpl];
#pragma unroll
    for (int h = 0; h < SUB; ++h) {
        if constexpr (VEC) {
            const uint2 gw = *(const uint2*)(gr + h * kHad);
            const uint2 xw = *(const uint2*)(xr + h * kHad);
            ga[h][0] = gw.x & 0xffff; ga[h][1] = gw.x >> 16;
            ga[h][2] = gw.y & 0xffff; ga[h][3] = gw.y >> 16;
            xa[h][0] = xw.x & 0xffff; xa[h][1] = xw.x >> 16;
            xa[h][2] = xw.y & 0xffff; xa[h][3] = xw.y >> 16;
        } else {
#pragma unroll
            for (int j = 0; j < kVpl; ++j) {
                ga[h][j] = (uint16_t)ldg_u16(gr + h * kHad + j);
                xa[h][j] = (uint16_t)ldg_u16(xr + h * kHad + j);
            }
        }
    }
    float v[SUB][kVpl];
#pragma unroll
    for (int h = 0; h < SUB; ++h)
#pragma unroll
        for (int j = 0; j < kVpl; ++j) {
            const uint16_t ab = f32_to_bf16(gate_act<MODE>(bf16_to_f32(ga[h][j])));
            ha[h][j] = f32_to_bf16(bf16_to_f32(ab) * bf16_to_f32(xa[h][j]));
            v[h][j] = bf16_to_f32(ha[h][j]);
        }
    if (y) {
        uint16_t* yr = y + (size_t)row * y_ld + c0;
#pragma unroll
        for (int h = 0; h < SUB; ++h) {
            if constexpr (VEC) {
                *(uint2*)(yr + h * kHad) =
                    make_uint2((uint32_t)ha[h][0] | (uint32_t)ha[h][1] << 16,
                               (uint32_t)ha[h][2] | (uint32_t)ha[h][3] << 16);
            } else {
#pragma unroll
                for (int j = 0; j < kVpl; ++j) yr[h * kHad + j] = ha[h][j];
            }
        }
    }
#pragma unroll
    for (int h = 0; h < SUB; ++h) r3d_fwht_wave<kHad>(v[h], (int)lane);
    float m = 0.0f;
#pragma unroll
    for (int h = 0; h < SUB; ++h)
#pragma unroll
        for (int j = 0; j < kVpl; ++j) m = fmaxf(m, fabsf(v[h][j]));
    m = wave_max_f(m);
    const float sc  = m > 0.0f ? m * (1.0f / kTopI8) : 1.0f;
    const float inv = 1.0f / sc;
    if (lane == 0) s[(size_t)row * s_ld + kb] = sc;
#pragma unroll
    for (int h = 0; h < SUB; ++h)
        *(uint32_t*)(q + (size_t)row * q_ld + c0 + h * kHad) = i8_codes4(v[h], inv);
}

template <int MODE, bool VEC, int SUB, class CH = HaloUnchained>
__global__ __launch_bounds__(kThreads) R3D_WAVES(kWaves) void gate_had_quant_i8g_kernel(
    const uint16_t* __restrict__ g, const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    uint8_t* __restrict__ q, float* __restrict__ s, uint32_t items, uint32_t nkb, uint32_t g_ld,
    uint32_t x_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld)
{
    if (CH::on) r3dh_chain_wait();
    gate_had_quant_i8g_body<MODE, VEC, SUB>(g, x, y, q, s, items, nkb, g_ld, x_ld, y_ld, q_ld,
                                            s_ld);
    if (CH::on) r3dh_chain_done();
}

long long row_pitch_of(const RadTensor* t, long long width)
{
    if (!t || t->rank < 1) return -1;
    if (t->shape[t->rank - 1] != width) return r3d_contig(t) ? width : -1;
    if (t->stride[t->rank - 1] != 1) return -1;
    if (t->rank == 1) return width;
    for (int i = (int)t->rank - 2; i >= 1; --i)
        if (t->stride[i - 1] != t->shape[i] * t->stride[i]) return -1;
    return t->stride[t->rank - 2];
}

template <HadOutFmt Fmt>
int rad_gated_had_quant_impl(const RadArgs* a, RadStream s)
{
    if (!a || a->n_t < 3) return R3D_NO(RAD_E_INVAL);
    const RadTensor* gu = r3d_opt(a, 0), *q = r3d_opt(a, 1), *sc = r3d_opt(a, 2),
                    *y = r3d_opt(a, 3);
    if (!r3d_p(gu) || !r3d_wp(q) || !r3d_wp(sc)) return R3D_NO(RAD_E_INVAL);
    constexpr uint8_t kQDt = Fmt == HadOutFmt::Fp8 ? RAD_F8E4M3 : RAD_I8;
    if (gu->dtype != RAD_BF16 || q->dtype != kQDt || sc->dtype != RAD_F32)
        return R3D_NO(RAD_E_DTYPE);

    long long M = 0, n = 0;
    if (r3d_rows_of_n(q, a, &M, &n) != 0) return R3D_NO(RAD_E_INVAL);
    if (n <= 0 || n % 4) return R3D_NO(RAD_E_SHAPE);
    const long long grp = r3d_geti_or(a, "group", 128);
    if constexpr (Fmt == HadOutFmt::Fp8) {
        if (grp != 128 || n != 128) return R3D_NO(RAD_E_SHAPE);
    } else {
        if (grp != 128 && grp != 256) return R3D_NO(RAD_E_SHAPE);
        if (grp == 128 && n != 128) return R3D_NO(RAD_E_SHAPE);
        if (grp == 256 && n % 256) return R3D_NO(RAD_E_SHAPE);
    }
    if (r3d_numel(gu) < M * 2 * n) return R3D_NO(RAD_E_SHAPE);
    if (r3d_numel(sc) < M * (grp == 256 ? n / 256 : 1)) return R3D_NO(RAD_E_SHAPE);
    uint32_t y_ld = (uint32_t)n;
    if (y) {
        if (y->dtype != RAD_BF16 || r3d_numel(y) < M * n) return R3D_NO(RAD_E_SHAPE);
        if (y->rank >= 2 && y->shape[1] > n) y_ld = (uint32_t)y->shape[1];
    }

    if constexpr (Fmt == HadOutFmt::I8) {
        if (r3d_getf(a, "gate_cap", 0.0) != 0.0 || r3d_getf(a, "up_cap", 0.0) != 0.0)
            return R3D_NO(RAD_E_UNSUPPORTED);
    }
    const char* act = r3d_gets(a, "act");
    long long mode = 0;
    if (act && *act) {
        if (0 == std::strcmp(act, "sigmoid")) mode = 1;
        else if (0 == std::strcmp(act, "gelu_tanh")) mode = 4;
        else if (0 != std::strcmp(act, "silu")) return R3D_NO(RAD_E_UNSUPPORTED);
    }
    if (!r3d_contig(q) || !r3d_contig(sc)) return R3D_NO(RAD_E_STRIDE);
    if (gu->rank >= 2 && gu->stride[gu->rank - 1] != 1) return R3D_NO(RAD_E_STRIDE);
    const uint32_t gu_ld = (uint32_t)(gu->rank >= 2 ? gu->stride[0] : 2 * n);
    if constexpr (Fmt == HadOutFmt::I8) {
        if (grp == 256) {
            dim3 g2((unsigned)M, (unsigned)(n / 256)), b2(kWave);
            if (mode == 0)
                R3D_KLAUNCH(R3D_KNAME((had_quant_wave_i8g_kernel<HadGateMode::Fused, 0, 2>)),
                            g2, b2, (hipStream_t)s, (const uint16_t*)r3d_p(gu),
                            (uint16_t*)(y ? r3d_wp(y) : nullptr), (uint8_t*)r3d_wp(q),
                            (float*)r3d_wp(sc), (uint32_t)n, (uint32_t)(n / 256), gu_ld, y_ld);
            else if (mode == 1)
                R3D_KLAUNCH(R3D_KNAME((had_quant_wave_i8g_kernel<HadGateMode::Fused, 1, 2>)),
                            g2, b2, (hipStream_t)s, (const uint16_t*)r3d_p(gu),
                            (uint16_t*)(y ? r3d_wp(y) : nullptr), (uint8_t*)r3d_wp(q),
                            (float*)r3d_wp(sc), (uint32_t)n, (uint32_t)(n / 256), gu_ld, y_ld);
            else
                R3D_KLAUNCH(R3D_KNAME((had_quant_wave_i8g_kernel<HadGateMode::Fused, 4, 2>)),
                            g2, b2, (hipStream_t)s, (const uint16_t*)r3d_p(gu),
                            (uint16_t*)(y ? r3d_wp(y) : nullptr), (uint8_t*)r3d_wp(q),
                            (float*)r3d_wp(sc), (uint32_t)n, (uint32_t)(n / 256), gu_ld, y_ld);
            return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
        }
    }
    dim3 grid((unsigned)M), blk(kThreads);
    if (mode == 0)
        R3D_KLAUNCH(R3D_KNAME((had_quant_single_kernel<Fmt, HadGateMode::Fused, 0>)),
                    grid, blk, (hipStream_t)s, (const uint16_t*)r3d_p(gu),
                    (uint16_t*)(y ? r3d_wp(y) : nullptr), (uint8_t*)r3d_wp(q),
                    (float*)r3d_wp(sc), (uint32_t)n, gu_ld, y_ld);
    else if (mode == 1)
        R3D_KLAUNCH(R3D_KNAME((had_quant_single_kernel<Fmt, HadGateMode::Fused, 1>)),
                    grid, blk, (hipStream_t)s, (const uint16_t*)r3d_p(gu),
                    (uint16_t*)(y ? r3d_wp(y) : nullptr), (uint8_t*)r3d_wp(q),
                    (float*)r3d_wp(sc), (uint32_t)n, gu_ld, y_ld);
    else
        R3D_KLAUNCH(R3D_KNAME((had_quant_single_kernel<Fmt, HadGateMode::Fused, 4>)),
                    grid, blk, (hipStream_t)s, (const uint16_t*)r3d_p(gu),
                    (uint16_t*)(y ? r3d_wp(y) : nullptr), (uint8_t*)r3d_wp(q),
                    (float*)r3d_wp(sc), (uint32_t)n, gu_ld, y_ld);
    return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
}

}  // namespace

extern "C" {

int r3d_rad_gated_had_quant_fp8(const RadArgs* a, RadStream s)
{
    return rad_gated_had_quant_impl<HadOutFmt::Fp8>(a, s);
}

int r3d_rad_gated_had_quant_i8g(const RadArgs* a, RadStream s)
{
    return rad_gated_had_quant_impl<HadOutFmt::I8>(a, s);
}

int r3d_rad_had_quant_act_fp8(const RadArgs* a, RadStream s)
{
    if (!a || a->n_t < 3) return R3D_NO(RAD_E_INVAL);
    const RadTensor* x = r3d_opt(a, 0), *q = r3d_opt(a, 1), *sc = r3d_opt(a, 2);
    if (!r3d_p(x) || !r3d_wp(q) || !r3d_wp(sc)) return R3D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || q->dtype != RAD_F8E4M3 || sc->dtype != RAD_F32)
        return R3D_NO(RAD_E_DTYPE);
    if (!r3d_contig(x) || !r3d_contig(q) || !r3d_contig(sc)) return R3D_NO(RAD_E_STRIDE);

    long long M = 0, K = 0;
    if (r3d_rows_of_n(x, a, &M, &K) != 0) return R3D_NO(RAD_E_INVAL);
    if (K <= 0 || K % 4) return R3D_NO(RAD_E_SHAPE);
    const long long grp = r3d_geti_or(a, "group", 128);
    if (grp != 128 || K != 128) return R3D_NO(RAD_E_SHAPE);
    if (r3d_numel(q) < M * K || r3d_numel(sc) < M) return R3D_NO(RAD_E_SHAPE);

    dim3 grid((unsigned)M), blk(kThreads);
    R3D_KLAUNCH(R3D_KNAME((had_quant_single_kernel<HadOutFmt::Fp8, HadGateMode::None, 0>)),
                grid, blk, (hipStream_t)s, (const uint16_t*)r3d_p(x), (uint16_t*)nullptr,
                (uint8_t*)r3d_wp(q), (float*)r3d_wp(sc), (uint32_t)K, (uint32_t)K, 0u);
    return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
}

int r3d_rad_had_quant_act_i8g(const RadArgs* a, RadStream s)
{
    if (!a || a->n_t < 3) return R3D_NO(RAD_E_INVAL);
    const RadTensor* x = r3d_opt(a, 0), *q = r3d_opt(a, 1), *sc = r3d_opt(a, 2);
    if (!r3d_p(x) || !r3d_wp(q) || !r3d_wp(sc)) return R3D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || q->dtype != RAD_I8 || sc->dtype != RAD_F32)
        return R3D_NO(RAD_E_DTYPE);
    if (!r3d_contig(x) || !r3d_contig(q) || !r3d_contig(sc)) return R3D_NO(RAD_E_STRIDE);

    long long M = 0, K = 0;
    if (r3d_rows_of_n(x, a, &M, &K) != 0) return R3D_NO(RAD_E_INVAL);
    if (K <= 0 || K % 4) return R3D_NO(RAD_E_SHAPE);
    const long long grp = r3d_geti_or(a, "group", 128);
    if ((grp != 128 && grp != 256) || K % grp) return R3D_NO(RAD_E_SHAPE);
    const long long G = K / grp;
    if (M <= 0 || r3d_numel(q) < M * K || r3d_numel(sc) < M * G) return R3D_NO(RAD_E_SHAPE);

    dim3 grid((unsigned)M, (unsigned)G), blk(kWave);
    if (grp == 256)
        R3D_KLAUNCH(R3D_KNAME((had_quant_wave_i8g_kernel<HadGateMode::None, 0, 2>)), grid, blk,
                    (hipStream_t)s, (const uint16_t*)r3d_p(x), (uint16_t*)nullptr,
                    (uint8_t*)r3d_wp(q), (float*)r3d_wp(sc), (uint32_t)K, (uint32_t)G,
                    (uint32_t)K, 0u);
    else
        R3D_KLAUNCH(R3D_KNAME((had_quant_wave_i8g_kernel<HadGateMode::None, 0, 1>)), grid, blk,
                    (hipStream_t)s, (const uint16_t*)r3d_p(x), (uint16_t*)nullptr,
                    (uint8_t*)r3d_wp(q), (float*)r3d_wp(sc), (uint32_t)K, (uint32_t)G,
                    (uint32_t)K, 0u);
    return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
}

int r3d_rad_gate_had_quant_i8g(const RadArgs* a, RadStream s)
{
    if (!a || a->n_t < 4) return R3D_NO(RAD_E_INVAL);
    if (r3d_geti_or(a, "x_groups", 1) != 1) return R3D_NO(RAD_E_UNSUPPORTED);
    const RadTensor* g = r3d_opt(a, 0), *x = r3d_opt(a, 1), *q = r3d_opt(a, 2), *sc = r3d_opt(a, 3);
    const RadTensor* y = r3d_has(r3d_opt(a, 4)) ? r3d_opt(a, 4) : nullptr;
    if (!r3d_p(g) || !r3d_p(x) || !r3d_wp(q) || !r3d_wp(sc)) return R3D_NO(RAD_E_INVAL);
    if (g->dtype != RAD_BF16 || x->dtype != RAD_BF16 || q->dtype != RAD_I8 || sc->dtype != RAD_F32)
        return R3D_NO(RAD_E_DTYPE);
    if (y && y->dtype != RAD_BF16) return R3D_NO(RAD_E_DTYPE);
    const long long grp = r3d_geti_or(a, "group", 128);
    if (grp != 128 && grp != 256) return R3D_NO(RAD_E_SHAPE);
    const long long n = r3d_geti_or(a, "n", 0);
    if (n <= 0 || n % grp || r3d_numel(x) % n) return R3D_NO(RAD_E_SHAPE);
    const long long M = r3d_numel(x) / n, nkb = n / grp;
    const int sub = (int)(grp / kHad);
    if (M <= 0 || M * nkb > 0x7fffffffLL) return R3D_NO(RAD_E_SHAPE);
    if (r3d_numel(g) < M * n || r3d_numel(q) < M * n || r3d_numel(sc) < M * nkb)
        return R3D_NO(RAD_E_SHAPE);
    if (y && r3d_numel(y) < M * n) return R3D_NO(RAD_E_SHAPE);
    const long long gp = row_pitch_of(g, n), xp = row_pitch_of(x, n), qp = row_pitch_of(q, n);
    const long long sp = row_pitch_of(sc, nkb), yp = y ? row_pitch_of(y, n) : 0;
    if (gp < 0 || xp < 0 || qp < 0 || sp < 0 || yp < 0) return R3D_NO(RAD_E_STRIDE);
    if (qp % 4) return R3D_NO(RAD_E_STRIDE);

    const char* actn = r3d_gets(a, "act");
    int mode = 1;
    if (actn && !std::strcmp(actn, "silu")) mode = 0;
    else if (actn && std::strcmp(actn, "sigmoid")) return R3D_NO(RAD_E_UNSUPPORTED);

    const uint32_t items = (uint32_t)(M * nkb);
    dim3 grid((items + kWaves - 1) / kWaves), blk(kThreads);
    const uint16_t* gptr = (const uint16_t*)r3d_p(g);
    const uint16_t* xptr = (const uint16_t*)r3d_p(x);
    uint16_t* yptr = y ? (uint16_t*)r3d_wp(y) : nullptr;
    uint8_t* qptr  = (uint8_t*)r3d_wp(q);
    float* sptr    = (float*)r3d_wp(sc);
    const auto a8  = [](const void* p) { return ((uintptr_t)p & 7) == 0; };
    const bool vec = a8(gptr) && a8(xptr) && gp % 4 == 0 && xp % 4 == 0 &&
                     (!yptr || (a8(yptr) && yp % 4 == 0));
    const bool chain = r3d_geti_or(a, "chain", 0) != 0 && M <= 64 * 32;
#define GHQ(MODE_, VEC_, SUB_) \
    do { if (chain) GHQC(MODE_, VEC_, SUB_, r4dchain); else GHQC(MODE_, VEC_, SUB_, HaloUnchained); } while (0)
#define GHQC(MODE_, VEC_, SUB_, CH_)                                                               \
    R3D_KLAUNCH(R3D_KNAME((gate_had_quant_i8g_kernel<MODE_, VEC_, SUB_, CH_>)), grid, blk,         \
                (hipStream_t)s, gptr, xptr, yptr, qptr, sptr, items, (uint32_t)nkb,                \
                (uint32_t)gp, (uint32_t)xp, (uint32_t)yp, (uint32_t)qp, (uint32_t)sp)
#define GHQ3(MODE_, VEC_) if (sub == 2) GHQ(MODE_, VEC_, 2); else GHQ(MODE_, VEC_, 1)
    if (mode == 1) {
        if (vec) GHQ3(1, true); else GHQ3(1, false);
    } else {
        if (vec) GHQ3(0, true); else GHQ3(0, false);
    }
#undef GHQ3
#undef GHQC
#undef GHQ
    return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
}

}  // extern "C"
