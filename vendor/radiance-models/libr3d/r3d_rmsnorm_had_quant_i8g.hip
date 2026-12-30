/* r3d_rmsnorm_had_quant_i8g.hip -- rmsnorm_had_quant_i8g: the RMS norm, a 128-wide block Hadamard
 * and the per-(row, 128) int8 quantiser in one dispatch, optionally with the residual add in front
 * (the fused_add_rms_norm form), or IQ8R's 256 (two blocks a wave, one scale per pair).
 *
 * The norm in front of an int8 trunk linear stored rotated (i8a8h). Unfused it is rmsnorm then
 * had_quant_act_i8g, and this is byte-identical to that pair:
 *
 *   - the residual sum and the norm output are rounded to bf16 where the pair stores them, and the
 *     next stage reads the rounded value;
 *   - the sum of squares uses libr3d rmsnorm's wide-row partition (thread t folding columns t,
 *     t+256, ... in order, then block_sum<256>), and the scale is its 1 / sqrtf, not rsqrtf. A row
 *     of 256 or fewer columns, which that norm folds in one wave, is refused;
 *   - each 128-wide group runs r3d_fwht_wave's butterflies in the same order, and the scale and the
 *     codes are had_quant_act_i8g's: amax / 127 of the rotated group (1 for an all-zero group), a
 *     code clamp(v * (1 / scale), +-127) rounded to nearest even, the codes row-major.
 *
 * `out_bf16` receives the UNROTATED norm output and may alias `residual`: the group pass reads
 * the sum from LDS, never from `residual`.
 *
 * One workgroup (8 or 32 waves, see kFold) a row. Pass one stores the (rounded) residual sum in LDS and folds the
 * sum of squares (the first 256 threads, as above); wave w then takes groups w, w+NW, ...: four contiguous columns a lane, the norm
 * output, the rotation and the codes. The gain is read four columns at once, so `w` must be 16-byte
 * (f32) or 8-byte (bf16) aligned. The group loop exchanges lanes through ds_bpermute (__shfl_xor),
 * not DPP: a DPP exchange in a loop body miscompiles on gfx1102 (see r3d_had_quant_act_i8g.hip).
 * The sums are the same either way.
 */
#include "r3d.h"
#include "r3d_args.h"
#include "r3d_common.h"
#include "r3d_launch.h"
#include "r3d_fwht.h"
#include "r3dh_chain.h"
#include <cstdint>

#define R3D_BARRIER() __syncthreads(); asm volatile("" ::: "memory");

namespace {

/* kFold: libr3d rmsnorm's partition of the sum of squares (threads 0..255 fold columns t, t+256,
 * ...). The workgroup is NW waves, all of which take a share of the groups: 32 while the rows
 * do not fill the card (decode), 8 once they do, where the 24 waves idle in pass one would cost. */
constexpr uint32_t kFold = 256;
constexpr uint32_t kMaxWaves = 32;
constexpr int kHad = 128, kVpl = kHad / 32;
constexpr float kTopI8 = 127.0f;

__device__ __forceinline__ float bf2f(uint16_t h) { return bf16_to_f32(h); }

template <bool WF32>
__device__ __forceinline__ float gain(const void* w, uint32_t i) {
    return WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
}

__device__ __forceinline__ float xor_shfl(float v, int mask) { return __shfl_xor(v, mask, 32); }

/* r3d_fwht_wave<128>'s butterflies, lane exchanges through __shfl_xor so it may sit in a loop. */
__device__ __forceinline__ void fwht128(float* v, int lane) {
#pragma unroll
    for (int h = 1; h < kVpl; h <<= 1) {
#pragma unroll
        for (int j = 0; j < kVpl; ++j) {
            if ((j & h) == 0) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const unsigned int sm = (lane & mask) ? 0x80000000u : 0u;
#pragma unroll
        for (int j = 0; j < kVpl; ++j) {
            const float o = xor_shfl(v[j], mask);
            v[j] = __int_as_float(__float_as_uint(v[j]) ^ sm) + o;
        }
    }
}

__device__ __forceinline__ float clamp_top(float c) {
    if (c > kTopI8) c = kTopI8;
    if (c < -kTopI8) c = -kTopI8;
    return c;
}

template <bool WF32>
__device__ __forceinline__ void gain4(const void* w, uint32_t at, float* gw) {
    if (WF32) {
        const float4 g4 = *(const float4*)((const float*)w + at);
        gw[0] = g4.x; gw[1] = g4.y; gw[2] = g4.z; gw[3] = g4.w;
    } else {
        const uint2 g2 = *(const uint2*)((const uint16_t*)w + at);
        gw[0] = bf2f(g2.x & 0xffff); gw[1] = bf2f(g2.x >> 16);
        gw[2] = bf2f(g2.y & 0xffff); gw[3] = bf2f(g2.y >> 16);
    }
}

/* One scale group of SUB 128-wide blocks: each block's norm output (rounded to bf16 as the
 * standalone norm stores it) rotated on its own, ONE absmax over the blocks, and the codes. A lane
 * owns four contiguous columns of each block. DPP: the lane exchanges are r3d_fwht_wave's and
 * r3d_xor_lane's, for call sites that are straight-line code (no loop around them; see the top);
 * otherwise __shfl_xor. The sums are the same. */
template <bool DPP, uint32_t SUB>
__device__ __forceinline__ void norm_group(const uint16_t* ybuf, const float (*gw)[kVpl], float s2,
                                           float wadd, uint32_t g, int lane, uint16_t* yr,
                                           uint8_t* qr, float* sr) {
    uint32_t at[SUB];
    uint16_t hh[SUB][kVpl];
    float v[SUB][kVpl];
#pragma unroll
    for (uint32_t h = 0; h < SUB; ++h) {
        at[h] = (g * SUB + h) * kHad + (uint32_t)lane * kVpl;
#pragma unroll
        for (int j = 0; j < kVpl; ++j) {
            hh[h][j] = f32_to_bf16(bf2f(ybuf[at[h] + j]) * s2 * (gw[h][j] + wadd));
            v[h][j] = bf2f(hh[h][j]);
        }
        if (yr) {
#pragma unroll
            for (int j = 0; j < kVpl; ++j) yr[at[h] + j] = hh[h][j];
        }
        if (DPP) r3d_fwht_wave<kHad>(v[h], lane); else fwht128(v[h], lane);
    }
    float m = 0.0f;
#pragma unroll
    for (uint32_t h = 0; h < SUB; ++h) {
#pragma unroll
        for (int j = 0; j < kVpl; ++j) m = fmaxf(m, fabsf(v[h][j]));
    }
    if (DPP) {
        m = fmaxf(m, r3d_xor_lane<16>(m));
        m = fmaxf(m, r3d_xor_lane<8>(m));
        m = fmaxf(m, r3d_xor_lane<4>(m));
        m = fmaxf(m, r3d_xor_lane<2>(m));
        m = fmaxf(m, r3d_xor_lane<1>(m));
    } else {
#pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) m = fmaxf(m, xor_shfl(m, mask));
    }
    const float sc = m > 0.0f ? m * (1.0f / kTopI8) : 1.0f;   /* libref's q8_group */
    const float inv = 1.0f / sc;
    if (lane == 0) sr[g] = sc;
#pragma unroll
    for (uint32_t h = 0; h < SUB; ++h) {
        uint32_t word = 0;
#pragma unroll
        for (int j = 0; j < kVpl; ++j)
            word |= (uint32_t)(uint8_t)f32_to_i8_rtne(clamp_top(v[h][j] * inv)) << (8 * j);
        *(uint32_t*)(qr + at[h]) = word;   /* row-major */
    }
}

/* A wave's first kPre groups have their gains loaded before pass one, so those loads overlap it. */
constexpr uint32_t kPreCols = 8192;   // n <= 8192 is wholly prefetched

template <bool WF32, bool RES, uint32_t NW, uint32_t SUB, class CH = HaloUnchained>
__global__ __launch_bounds__(NW * kWave) R3D_WAVES(NW) void rmsnorm_had_quant_i8g_kernel(
    const uint16_t* __restrict__ x, uint16_t* res, const void* __restrict__ w,
    uint8_t* __restrict__ q, float* __restrict__ S, uint16_t* yo, uint32_t n, uint32_t ngrp,
    float eps, float wadd, uint32_t x_ld, uint32_t r_ld, uint32_t y_ld, uint32_t q_ld,
    uint32_t s_ld) {
    if (CH::on) r3dh_chain_wait();
    extern __shared__ uint16_t ybuf[];
    __shared__ float l2[NW];
    constexpr uint32_t kWaves = NW, kPre = kPreCols / (kHad * SUB) / NW;
    const uint32_t row = blockIdx.x;
    const uint16_t* __restrict__ xr = x + (size_t)row * x_ld;
    uint16_t* rr = RES ? res + (size_t)row * r_ld : nullptr;
    uint16_t* yr = yo ? yo + (size_t)row * y_ld : nullptr;
    const int lane = (int)(threadIdx.x & 31);
    const uint32_t wv = threadIdx.x >> 5;
    float gpre[kPre][SUB][kVpl];
#pragma unroll
    for (uint32_t it = 0; it < kPre; ++it) {
        const uint32_t g = wv + it * kWaves;
        if (g < ngrp) {
#pragma unroll
            for (uint32_t h = 0; h < SUB; ++h)
                gain4<WF32>(w, (g * SUB + h) * kHad + (uint32_t)lane * kVpl, gpre[it][h]);
        }
    }

    // ---- the residual sum (stored), and the norm's sum of squares over it. Four strides are
    // loaded before any is used (one memory round trip per four, not per stride); the fold order
    // is still thread t taking columns t, t+256, ... in turn. The (rounded) sum is kept in LDS, so
    // the second pass reads no global memory and `out_bf16` may alias `residual`.
    constexpr uint32_t kU = 4;
    float ss = 0.0f;
    // Waves past kFold add nothing: their zero partials land in l2 slots block_sum<kFold> never reads.
    for (uint32_t i0 = threadIdx.x; threadIdx.x < kFold && i0 < n; i0 += kU * kFold) {
        uint16_t xa[kU], ra[kU];
#pragma unroll
        for (uint32_t u = 0; u < kU; ++u) {
            const uint32_t i = i0 + u * kFold < n ? i0 + u * kFold : i0;
            xa[u] = xr[i];
            if (RES) ra[u] = rr[i];
        }
#pragma unroll
        for (uint32_t u = 0; u < kU; ++u) {
            const uint32_t i = i0 + u * kFold;
            if (i < n) {
                uint16_t v = xa[u];
                if (RES) {
                    v = f32_to_bf16(bf2f(ra[u]) + bf2f(v));
                    rr[i] = v;
                }
                ybuf[i] = v;
                const float f = bf2f(v);
                ss += f * f;
            }
        }
    }
    ss = block_sum<kFold>(ss, l2);
    const float s2 = 1.0f / sqrtf(ss / (float)n + eps);   /* r3d rmsnorm's form */

    R3D_BARRIER();   // every column's sum is in LDS before any wave reads another thread's

    // ---- per scale group (norm_group). The norm output is elementwise once the scale is known, so
    // this partition gives the same bytes as the standalone norm's.
    uint8_t* qr = q + (size_t)row * q_ld;
    float* sr = S + (size_t)row * s_ld;
#pragma unroll
    for (uint32_t it = 0; it < kPre; ++it) {
        const uint32_t g = wv + it * kWaves;
        if (g < ngrp) norm_group<true, SUB>(ybuf, gpre[it], s2, wadd, g, lane, yr, qr, sr);
    }
    for (uint32_t g = wv + kPre * kWaves; g < ngrp; g += kWaves) {
        float gw[SUB][kVpl];
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h)
            gain4<WF32>(w, (g * SUB + h) * kHad + (uint32_t)lane * kVpl, gw[h]);
        norm_group<false, SUB>(ybuf, gw, s2, wadd, g, lane, yr, qr, sr);
    }
    if (CH::on) r3dh_chain_done();
}

}  // namespace

extern "C" {

/* Operands: x, residual (optional, inout), w, q, scale, out_bf16 (optional). */
int r3d_rad_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s)
{
    if (!a || a->n_t < 5) return R3D_NO(RAD_E_INVAL);
    const RadTensor* x = r3d_opt(a, 0), *w = r3d_opt(a, 2), *q = r3d_opt(a, 3), *sc = r3d_opt(a, 4);
    /* The optional operands, null when unbound (the engine passes an empty descriptor). */
    const RadTensor* rs = r3d_has(r3d_opt(a, 1)) ? r3d_opt(a, 1) : nullptr;
    const RadTensor* y = r3d_has(r3d_opt(a, 5)) ? r3d_opt(a, 5) : nullptr;
    if (!r3d_p(x) || !r3d_p(w) || !r3d_wp(q) || !r3d_wp(sc)) return R3D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || q->dtype != RAD_I8 || sc->dtype != RAD_F32)
        return R3D_NO(RAD_E_DTYPE);
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return R3D_NO(RAD_E_DTYPE);
    if ((rs && rs->dtype != RAD_BF16) || (y && y->dtype != RAD_BF16)) return R3D_NO(RAD_E_DTYPE);
    /* Rank 2: a norm has one gain per channel, and folding trailing dims would spread it. */
    if (x->rank != 2 || q->rank != 2 || sc->rank != 2) return R3D_NO(RAD_E_SHAPE);
    if ((rs && rs->rank != 2) || (y && y->rank != 2)) return R3D_NO(RAD_E_SHAPE);

    const long long M = x->shape[0], n = x->shape[1];
    const long long grp = r3d_geti_or(a, "group", 128);
    if (grp != 128 && grp != 256) return R3D_NO(RAD_E_SHAPE);
    if (M <= 0 || n <= (long long)kFold || n % grp) return R3D_NO(RAD_E_SHAPE);   // see the top
    const long long G = n / grp;
    const bool w2 = grp == 256;
    if (r3d_numel(w) != n) return R3D_NO(RAD_E_SHAPE);
    if ((uintptr_t)r3d_p(w) & (w->dtype == RAD_F32 ? 15 : 7)) return R3D_NO(RAD_E_STRIDE);
    if (q->shape[0] != M || q->shape[1] != n) return R3D_NO(RAD_E_SHAPE);
    if (sc->shape[0] != M || sc->shape[1] != G) return R3D_NO(RAD_E_SHAPE);
    if (y && (y->shape[0] != M || y->shape[1] != n)) return R3D_NO(RAD_E_SHAPE);
    if (rs && (rs->shape[0] != M || rs->shape[1] != n)) return R3D_NO(RAD_E_SHAPE);

    const long long xp = r3d_row_pitch(x), qp = r3d_row_pitch(q), sp = r3d_row_pitch(sc);
    const long long yp = y ? r3d_row_pitch(y) : n, rp = rs ? r3d_row_pitch(rs) : n;
    if (xp < n || qp < n || sp < G || yp < n || rp < n) return R3D_NO(RAD_E_STRIDE);
    if (qp % 4) return R3D_NO(RAD_E_STRIDE);   // the codes go out as 4-byte words
    const size_t lds = (size_t)n * sizeof(uint16_t);
    if (lds > 60 * 1024) return R3D_NO(RAD_E_SHAPE);

    const float eps = (float)r3d_getf(a, "eps", 1e-6);
    const float wadd = (float)r3d_getf(a, "wadd", 0.0);
    const bool WF = w->dtype == RAD_F32, RS = rs != nullptr;

    const uint16_t* xptr = (const uint16_t*)r3d_p(x);
    uint16_t* rptr = rs ? (uint16_t*)r3d_wp(rs) : nullptr;
    const void* wv = r3d_p(w);
    uint8_t* qptr = (uint8_t*)r3d_wp(q);
    float* sptr = (float*)r3d_wp(sc);
    uint16_t* yptr = y ? (uint16_t*)r3d_wp(y) : nullptr;

    /* The wide block while the rows leave the card part idle. ROCm's count on gfx11 is of WGPs
     * (48 on a 96-CU 7900 XTX); measured there, the wide block wins to 88 rows and loses badly
     * from 95, so the switch is at 1.5x the count, short of that edge. */
    static const int ncu = [] {
        int dev = 0, cu = 0;
        if (hipGetDevice(&dev) != hipSuccess ||
            hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess)
            cu = 0;
        return cu;
    }();
    const bool wide = 2 * M <= 3LL * ncu;
    dim3 grid((unsigned)M), blk((wide ? kMaxWaves : kFold / kWave) * kWave);
    /* the chained form (r3dh_chain.h) where the row resolved with `chain`, at decode heights: libhalo's rule (`chain && hi8 && M <= 64`), every row of this op is rotated */
    const bool chain = r3d_geti_or(a, "chain", 0) != 0 && M <= 64;
#define RHQ(WF_, RS_) do { if (chain) RHQC(WF_, RS_, r4dchain); else RHQC(WF_, RS_, HaloUnchained); } while (0)
#define RHQC(WF_, RS_, CH_)                                                                           \
    do {                                                                                         \
        if (wide) {                                                                              \
            if (w2) RHQ_(WF_, RS_, kMaxWaves, 2, CH_); else RHQ_(WF_, RS_, kMaxWaves, 1, CH_);             \
        } else {                                                                                 \
            if (w2) RHQ_(WF_, RS_, kFold / kWave, 2, CH_); else RHQ_(WF_, RS_, kFold / kWave, 1, CH_);     \
        }                                                                                        \
    } while (0)
#define RHQ_(WF_, RS_, NW_, SUB_, CH_)                                                               \
    R3D_KLAUNCH_S(R3D_KNAME(rmsnorm_had_quant_i8g_kernel<WF_, RS_, NW_, SUB_, CH_>), grid, blk, lds, \
                  (hipStream_t)s, xptr, rptr, wv, qptr, sptr, yptr, (uint32_t)n, (uint32_t)G,    \
                  eps, wadd, (uint32_t)xp, (uint32_t)rp, (uint32_t)yp, (uint32_t)qp,             \
                  (uint32_t)sp)
    if (WF) {
        if (RS) RHQ(true, true); else RHQ(true, false);
    } else {
        if (RS) RHQ(false, true); else RHQ(false, false);
    }
#undef RHQ
#undef RHQC
#undef RHQ_
    return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
}

}  // extern "C"
