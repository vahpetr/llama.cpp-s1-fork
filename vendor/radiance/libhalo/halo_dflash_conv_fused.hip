/* halo_dflash_conv_fused.hip -- fused DFlash2 grouped depthwise conv junctions on RDNA 3.5 (gfx115x).
 *
 * Two bit-exact fusions for DFlash2 query passes:
 *   1. dflash_conv_had_quant_i8g:
 *      Fuses prepare dflash_conv (bf16-rounded conv output in registers) into had_quant_act_i8g
 *      (128-wide FWHT + symmetric int8 per-group quantisation for group 128 or 256). Eliminates
 *      the intermediate h2 HBM round-trip and saves 2 launches per DFlash2 layer.
 *   2. dflash_conv_add_rmsnorm:
 *      Fuses finish dflash_conv (bf16-rounded conv output in registers) into in-place residual
 *      addition x = bf16(x + h2) and RMSNorm y = bf16(x * rsqrt(mean(x^2) + eps) * (w + wadd) *
 *      mult), matching add_rmsnorm's kHaloSumLanes (256) reduction partition and bf16 rounding.
 *      Eliminates the intermediate h2 HBM round-trip and saves 2 launches per DFlash2 layer.
 *
 * Both kernels export level-2 kernel chaining (r4dchain / HaloUnchained) with no early-return
 * bypass of halo_chain_done() and preserve plain unchained execution when chain == 0.
 */

#include "halo.h"
#include "halo_args.h"
#include "halo_chain.h"
#include "halo_common.h"
#include "halo_emit.h"
#include "halo_fwht.h"
#include "halo_q8.h"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr uint32_t kWave   = 32;
constexpr uint32_t kQThr   = 256;
constexpr uint32_t kQWaves = kQThr / kWave;
constexpr uint32_t kHadGrp = 128;

/* Block-wide sum broadcast to all threads, matching rmsnorm / add_rmsnorm reduction order. */
template <uint32_t NW>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    v = halo_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kWave - 1u), wave = threadIdx.x >> 5;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

/* Load 4 contiguous bf16 elements from an 8-byte aligned pointer into four floats. */
__device__ __forceinline__ void load4_bf16(const uint16_t* p, float (&dst)[4]) {
    const uint2 v = *(const uint2*)p;
    dst[0] = __uint_as_float((v.x & 0xFFFFu) << 16);
    dst[1] = __uint_as_float(v.x & 0xFFFF0000u);
    dst[2] = __uint_as_float((v.y & 0xFFFFu) << 16);
    dst[3] = __uint_as_float(v.y & 0xFFFF0000u);
}

/* ============================================================ dflash_conv_had_quant_i8g */

/* One workgroup per token row t. Each wave handles 128-column (SUB=1) or 256-column (SUB=2) scale
 * groups; each lane owns 4 contiguous columns c0..c0+3. Because group_size is a power of two >= 4,
 * all 4 columns share one conv group g = c0 >> gshift and one delta load per tap. */
template <int TAPS, uint32_t SUB>
__device__ __forceinline__ void dflash_conv_had_quant_i8g_body(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ delta,
    const uint16_t* __restrict__ base, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t T, uint32_t H, uint32_t nkb, uint32_t dpitch, uint32_t NG,
    uint32_t gshift, uint32_t blockmask, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t wave = threadIdx.x >> 5;
    const uint16_t* __restrict__ xrow = x + (size_t)t * x_ld;
    const uint16_t* __restrict__ drow = delta + (size_t)t * dpitch;
    uint8_t* __restrict__ qrow        = q + (size_t)t * q_ld;
    float* __restrict__ srow          = s + (size_t)t * s_ld;
    const uint32_t pos_in_blk         = t & blockmask;

    for (uint32_t kb = wave; kb < nkb; kb += kQWaves) {
        float v[SUB][4];
        float m = 0.0f;
#pragma unroll
        for (uint32_t sub = 0; sub < SUB; ++sub) {
            const uint32_t c0 = (kb * SUB + sub) * kHadGrp + lane * 4u;
            const uint32_t g  = c0 >> gshift;

            float x0[4], b0[4];
            load4_bf16(xrow + c0, x0);
            load4_bf16(base + c0, b0);
            const float d0 = bf16_to_f32(drow[g]);

            float acc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] = (b0[j] + d0) * x0[j];

#pragma unroll
            for (int tap = 1; tap < TAPS; ++tap) {
                if (pos_in_blk >= (uint32_t)tap) {
                    float xs[4], bt[4];
                    load4_bf16(xrow - (size_t)tap * x_ld + c0, xs);
                    load4_bf16(base + (size_t)tap * H + c0, bt);
                    const float dt = bf16_to_f32(drow[(size_t)tap * NG + g]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[j] += (bt[j] + dt) * xs[j];
                }
            }

            /* Round each conv output element to bf16 before FWHT128 so output matches standalone
             * dflash_conv followed by had_quant_act_i8g bit for bit. */
#pragma unroll
            for (int j = 0; j < 4; ++j) v[sub][j] = bf16_to_f32(f32_to_bf16(acc[j]));

            halo_fwht_wave<(int)kHadGrp>(v[sub], (int)lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[sub][j]));
        }

        m = halo_wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / q8_top<true>()) : 1.0f;
        if (lane == 0) srow[kb] = sc;
        const float inv = 1.0f / sc;

#pragma unroll
        for (uint32_t sub = 0; sub < SUB; ++sub) {
            const uint32_t c0 = (kb * SUB + sub) * kHadGrp + lane * 4u;
            *(uint32_t*)(qrow + c0) =
                q8_pack4<true>(v[sub][0], v[sub][1], v[sub][2], v[sub][3], inv);
        }
    }
}

#define HALO_DFCQ_PARAMS                                                                         \
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ delta,                         \
    const uint16_t* __restrict__ base, uint8_t* __restrict__ q, float* __restrict__ s,          \
    uint32_t T, uint32_t H, uint32_t nkb, uint32_t dpitch, uint32_t NG,                         \
    uint32_t gshift, uint32_t blockmask, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld

template <int TAPS, uint32_t SUB, class CH>
__global__ __launch_bounds__(kQThr) void dflash_conv_had_quant_i8g_kernel(HALO_DFCQ_PARAMS) {
    if constexpr (CH::on) halo_chain_wait();
    dflash_conv_had_quant_i8g_body<TAPS, SUB>(x, delta, base, q, s, T, H, nkb, dpitch, NG,
                                              gshift, blockmask, x_ld, q_ld, s_ld);
    if constexpr (CH::on) halo_chain_done();
}
#undef HALO_DFCQ_PARAMS

/* ============================================================ dflash_conv_add_rmsnorm */

/* One workgroup per token row t. Evaluates dflash_conv into registers (rounded to bf16), updates
 * residual x[t] = bf16(x[t] + h2) in place, then normalises the written bf16 x[t] into y[t] using
 * add_rmsnorm's kHaloSumLanes (256) reduction partition. Requires src, x and y to be mutually
 * non-aliasing because tap > 0 reads src[t - tap] across concurrent blocks. */
template <int TAPS, bool WF32, uint32_t THR>
__device__ __forceinline__ void dflash_conv_add_rmsnorm_body(
    const uint16_t* __restrict__ src, const uint16_t* __restrict__ delta,
    const uint16_t* __restrict__ base, uint16_t* __restrict__ x,
    const void* __restrict__ w, uint16_t* __restrict__ y,
    uint32_t T, uint32_t H, uint32_t dpitch, uint32_t NG, uint32_t gshift,
    uint32_t blockmask, float eps, float wadd, float mult,
    uint32_t s_ld, uint32_t x_ld, uint32_t y_ld) {
    __shared__ float lds[THR / kWave];
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint16_t* __restrict__ srow = src + (size_t)t * s_ld;
    const uint16_t* __restrict__ drow = delta + (size_t)t * dpitch;
    uint16_t* __restrict__ xr         = x + (size_t)t * x_ld;
    uint16_t* __restrict__ yr         = y + (size_t)t * y_ld;
    const uint32_t pos_in_blk         = t & blockmask;

    auto conv_bf16 = [&](uint32_t i) -> uint16_t {
        const uint32_t g = i >> gshift;
        float acc = (bf16_to_f32(base[i]) + bf16_to_f32(drow[g])) * bf16_to_f32(srow[i]);
#pragma unroll
        for (int tap = 1; tap < TAPS; ++tap) {
            if (pos_in_blk >= (uint32_t)tap) {
                const float bt = bf16_to_f32(base[(size_t)tap * H + i]);
                const float dt = bf16_to_f32(drow[(size_t)tap * NG + g]);
                const float xs = bf16_to_f32(srow[(size_t)i - (size_t)tap * s_ld]);
                acc += (bt + dt) * xs;
            }
        }
        return f32_to_bf16(acc);
    };

    float ss = 0.0f;
    if constexpr (THR == kHaloSumLanes) {
        for (uint32_t i = threadIdx.x; i < H; i += THR) {
            const uint16_t h2 = conv_bf16(i);
            const uint16_t xn = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(h2));
            xr[i] = xn;
            const float v = bf16_to_f32(xn);
            ss += v * v;
        }
    } else {
        for (uint32_t i = threadIdx.x; i < H; i += THR) {
            const uint16_t h2 = conv_bf16(i);
            xr[i] = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(h2));
        }
        __syncthreads();
        ss = halo_lanes_sumsq(xr, H, [](uint16_t h) { return bf16_to_f32(h); });
    }

    ss = block_sum<THR / kWave>(ss, lds);
    const float inv_rms = rsqrtf(ss / (float)H + eps);
    for (uint32_t i = threadIdx.x; i < H; i += THR) {
        const float g = WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
        yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * inv_rms * (g + wadd) * mult);
    }
}

#define HALO_DFCAN_PARAMS                                                                        \
    const uint16_t* __restrict__ src, const uint16_t* __restrict__ delta,                       \
    const uint16_t* __restrict__ base, uint16_t* __restrict__ x,                                \
    const void* __restrict__ w, uint16_t* __restrict__ y,                                       \
    uint32_t T, uint32_t H, uint32_t dpitch, uint32_t NG, uint32_t gshift,                      \
    uint32_t blockmask, float eps, float wadd, float mult,                                      \
    uint32_t s_ld, uint32_t x_ld, uint32_t y_ld

template <int TAPS, bool WF32, uint32_t THR, class CH>
__global__ __launch_bounds__(THR) void dflash_conv_add_rmsnorm_kernel(HALO_DFCAN_PARAMS) {
    if constexpr (CH::on) halo_chain_wait();
    dflash_conv_add_rmsnorm_body<TAPS, WF32, THR>(src, delta, base, x, w, y, T, H, dpitch, NG,
                                                  gshift, blockmask, eps, wadd, mult,
                                                  s_ld, x_ld, y_ld);
    if constexpr (CH::on) halo_chain_done();
}
#undef HALO_DFCAN_PARAMS

}  /* namespace */

/* ============================================================ ABI entry points */

enum { DFCQ_X = 0, DFCQ_DELTA, DFCQ_BASE, DFCQ_Q, DFCQ_SCALE };

extern "C" int halo_rad_dflash_conv_had_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a) return HALO_NO(RAD_E_INVAL);
    const char* dtype = halo_gets(a, "dtype");
    if (dtype && std::strcmp(dtype, "bf16") != 0) return HALO_NO(RAD_E_DTYPE);

    const RadTensor* x  = halo_opt(a, DFCQ_X);
    const RadTensor* d  = halo_opt(a, DFCQ_DELTA);
    const RadTensor* bs = halo_opt(a, DFCQ_BASE);
    const RadTensor* q  = halo_opt(a, DFCQ_Q);
    const RadTensor* sc = halo_opt(a, DFCQ_SCALE);
    if (!x || !d || !bs || !q || !sc) return HALO_NO(RAD_E_INVAL);

    if (x->dtype != RAD_BF16 || d->dtype != RAD_BF16 || bs->dtype != RAD_BF16 ||
        q->dtype != RAD_I8 || sc->dtype != RAD_F32)
        return HALO_NO(RAD_E_DTYPE);

    if (x->rank != 2 || d->rank < 2 || q->rank != 2 || sc->rank != 2) return HALO_NO(RAD_E_SHAPE);
    if (!halo_contig(bs)) return HALO_NO(RAD_E_STRIDE);

    /* Tap > 0 reads x[t - tap] across concurrent blocks, so x, q and scale must be disjoint. */
    if (x->data == q->data || x->data == sc->data || q->data == sc->data)
        return HALO_NO(RAD_E_INVAL);

    const long long T = x->shape[0];
    const long long H = x->shape[1];
    if (T <= 0 || T > 65535 || H <= 0 || H > 0x7fffffffLL) return HALO_NO(RAD_E_SHAPE);
    if (d->shape[0] < T || q->shape[0] != T || q->shape[1] != H) return HALO_NO(RAD_E_SHAPE);

    const long long taps = halo_geti_or(a, "taps", 0);
    const long long cgrp = halo_geti_or(a, "group_size", 0);
    const long long NG   = halo_geti_or(a, "NG", 0);
    const long long bsz  = halo_geti_or(a, "block_size", 0);
    const long long qgrp = halo_geti_or(a, "group", 128);
    if ((taps != 2 && taps != 4) || cgrp < 4 || cgrp > 128 || (cgrp & (cgrp - 1)) != 0 ||
        NG <= 0 || bsz <= 0 || (bsz & (bsz - 1)) != 0)
        return HALO_NO(RAD_E_INVAL);
    if (qgrp != 128 && qgrp != 256) return HALO_NO(RAD_E_SHAPE);
    if ((H % qgrp) != 0 || (H % cgrp) != 0 || NG != H / cgrp) return HALO_NO(RAD_E_SHAPE);

    const long long nkb = H / qgrp;
    if (sc->shape[0] != T || sc->shape[1] != nkb) return HALO_NO(RAD_E_SHAPE);

    long long dwidth = 1;
    for (uint32_t i = 1; i < d->rank; ++i) dwidth *= d->shape[i];
    if (dwidth < taps * NG) return HALO_NO(RAD_E_SHAPE);
    if (halo_numel(bs) < taps * H) return HALO_NO(RAD_E_SHAPE);

    const long long xp = halo_row_pitch(x), dp = halo_row_pitch(d);
    const long long qp = halo_row_pitch(q), sp = halo_row_pitch(sc);
    if (xp < H || dp < taps * NG || qp < H || sp < nkb) return HALO_NO(RAD_E_STRIDE);
    if ((xp & 3) != 0 || (qp & 3) != 0) return HALO_NO(RAD_E_STRIDE);
    if (!halo_aligned(x->data, 8) || !halo_aligned(bs->data, 8) || !halo_aligned(q->data, 4))
        return HALO_NO(RAD_E_ALIGN);

    const uint32_t gshift    = (uint32_t)__builtin_ctz((unsigned)cgrp);
    const uint32_t blockmask = (uint32_t)(bsz - 1);
    const uint32_t rows      = halo_cliff_rows((uint32_t)T, 1u, kQWaves);
    const bool chain         = halo_geti_or(a, "chain", 0) != 0 && T <= 64;

#define HALO_DFCQ_EMIT(TAPS_, SUB_, CH_)                                                         \
    HALO_EMIT(stream, (dflash_conv_had_quant_i8g_kernel<TAPS_, SUB_, CH_>),                      \
             dim3(rows), dim3(kQThr), 0,                                                        \
             (const uint16_t*)halo_p(x), (const uint16_t*)halo_p(d),                              \
             (const uint16_t*)halo_p(bs), (uint8_t*)halo_wp(q), (float*)halo_wp(sc),               \
             (uint32_t)T, (uint32_t)H, (uint32_t)nkb, (uint32_t)dp, (uint32_t)NG,               \
             gshift, blockmask, (uint32_t)xp, (uint32_t)qp, (uint32_t)sp)
#define HALO_DFCQ_DISPATCH(TAPS_, SUB_)                                                          \
    (chain ? HALO_DFCQ_EMIT(TAPS_, SUB_, r4dchain) : HALO_DFCQ_EMIT(TAPS_, SUB_, HaloUnchained))

    if (taps == 2)
        return qgrp == 256 ? HALO_DFCQ_DISPATCH(2, 2u) : HALO_DFCQ_DISPATCH(2, 1u);
    return qgrp == 256 ? HALO_DFCQ_DISPATCH(4, 2u) : HALO_DFCQ_DISPATCH(4, 1u);
#undef HALO_DFCQ_DISPATCH
#undef HALO_DFCQ_EMIT
}

enum { DFCAN_SRC = 0, DFCAN_DELTA, DFCAN_BASE, DFCAN_X, DFCAN_W, DFCAN_Y };

extern "C" int halo_rad_dflash_conv_add_rmsnorm(const RadArgs* a, RadStream stream) {
    if (!a) return HALO_NO(RAD_E_INVAL);
    const char* dtype = halo_gets(a, "dtype");
    if (dtype && std::strcmp(dtype, "bf16") != 0) return HALO_NO(RAD_E_DTYPE);

    const RadTensor* src = halo_opt(a, DFCAN_SRC);
    const RadTensor* d   = halo_opt(a, DFCAN_DELTA);
    const RadTensor* bs  = halo_opt(a, DFCAN_BASE);
    const RadTensor* x   = halo_opt(a, DFCAN_X);
    const RadTensor* w   = halo_opt(a, DFCAN_W);
    const RadTensor* y   = halo_opt(a, DFCAN_Y);
    if (!src || !d || !bs || !x || !w || !y) return HALO_NO(RAD_E_INVAL);

    if (src->dtype != RAD_BF16 || d->dtype != RAD_BF16 || bs->dtype != RAD_BF16 ||
        x->dtype != RAD_BF16 || y->dtype != RAD_BF16)
        return HALO_NO(RAD_E_DTYPE);
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return HALO_NO(RAD_E_DTYPE);

    if (src->rank != 2 || d->rank < 2 || x->rank != 2 || y->rank != 2) return HALO_NO(RAD_E_SHAPE);
    if (!halo_contig(bs) || !halo_contig(w)) return HALO_NO(RAD_E_STRIDE);

    /* src, x and y must be disjoint because tap > 0 reads src[t - tap] across concurrent blocks. */
    if (src->data == y->data || src->data == x->data || x->data == y->data)
        return HALO_NO(RAD_E_INVAL);

    const long long T = src->shape[0];
    const long long H = src->shape[1];
    if (T <= 0 || T > 65535 || H <= 0 || H > 0x7fffffffLL) return HALO_NO(RAD_E_SHAPE);
    if (d->shape[0] < T || x->shape[0] != T || x->shape[1] != H ||
        y->shape[0] != T || y->shape[1] != H || halo_numel(w) < H)
        return HALO_NO(RAD_E_SHAPE);

    const long long taps = halo_geti_or(a, "taps", 0);
    const long long cgrp = halo_geti_or(a, "group_size", 0);
    const long long NG   = halo_geti_or(a, "NG", 0);
    const long long bsz  = halo_geti_or(a, "block_size", 0);
    if ((taps != 2 && taps != 4) || cgrp <= 0 || cgrp > 256 || (cgrp & (cgrp - 1)) != 0 ||
        NG <= 0 || bsz <= 0 || (bsz & (bsz - 1)) != 0)
        return HALO_NO(RAD_E_INVAL);
    if ((H % 32) != 0 || (H % cgrp) != 0 || NG != H / cgrp) return HALO_NO(RAD_E_SHAPE);

    long long dwidth = 1;
    for (uint32_t i = 1; i < d->rank; ++i) dwidth *= d->shape[i];
    if (dwidth < taps * NG) return HALO_NO(RAD_E_SHAPE);
    if (halo_numel(bs) < taps * H) return HALO_NO(RAD_E_SHAPE);

    const long long sp = halo_row_pitch(src), dp = halo_row_pitch(d);
    const long long xp = halo_row_pitch(x),   yp = halo_row_pitch(y);
    if (sp < H || dp < taps * NG || xp < H || yp < H) return HALO_NO(RAD_E_STRIDE);
    if (w->dtype == RAD_F32 && !halo_aligned(w->data, 4)) return HALO_NO(RAD_E_ALIGN);

    const float eps  = (float)halo_getf(a, "eps", 1e-6);
    const float wadd = (float)halo_getf(a, "wadd", 0.0);
    const float mult = (float)halo_getf(a, "mult", 1.0);
    if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(wadd) || !std::isfinite(mult))
        return HALO_NO(RAD_E_INVAL);

    const uint32_t gshift    = (uint32_t)__builtin_ctz((unsigned)cgrp);
    const uint32_t blockmask = (uint32_t)(bsz - 1);
    const int thr            = halo_act_threads((int)T, (int)H);
    const bool wf32          = w->dtype == RAD_F32;
    const bool chain         = halo_geti_or(a, "chain", 0) != 0 && T <= 64;

#define HALO_DFCAN_EMIT(TAPS_, WF_, THR_, CH_)                                                   \
    HALO_EMIT(stream, (dflash_conv_add_rmsnorm_kernel<TAPS_, WF_, THR_, CH_>),                   \
             dim3(halo_cliff_rows((uint32_t)T, 1u, (uint32_t)(THR_) / kWave)), dim3(THR_), 0,    \
             (const uint16_t*)halo_p(src), (const uint16_t*)halo_p(d),                            \
             (const uint16_t*)halo_p(bs), (uint16_t*)halo_wp(x), halo_p(w), (uint16_t*)halo_wp(y),  \
             (uint32_t)T, (uint32_t)H, (uint32_t)dp, (uint32_t)NG, gshift, blockmask,           \
             eps, wadd, mult, (uint32_t)sp, (uint32_t)xp, (uint32_t)yp)
#define HALO_DFCAN_CH(TAPS_, WF_, THR_)                                                          \
    (chain ? HALO_DFCAN_EMIT(TAPS_, WF_, THR_, r4dchain)                                         \
           : HALO_DFCAN_EMIT(TAPS_, WF_, THR_, HaloUnchained))
#define HALO_DFCAN_THR(TAPS_, WF_)                                                               \
    (thr == 1024 ? HALO_DFCAN_CH(TAPS_, WF_, 1024u)                                              \
     : thr == 512 ? HALO_DFCAN_CH(TAPS_, WF_, 512u)                                              \
                  : HALO_DFCAN_CH(TAPS_, WF_, 256u))
#define HALO_DFCAN_WF(TAPS_)                                                                     \
    (wf32 ? HALO_DFCAN_THR(TAPS_, true) : HALO_DFCAN_THR(TAPS_, false))

    return taps == 2 ? HALO_DFCAN_WF(2) : HALO_DFCAN_WF(4);
#undef HALO_DFCAN_WF
#undef HALO_DFCAN_THR
#undef HALO_DFCAN_CH
#undef HALO_DFCAN_EMIT
}
