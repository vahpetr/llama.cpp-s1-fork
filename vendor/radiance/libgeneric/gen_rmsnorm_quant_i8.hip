/* gen_rmsnorm_quant_i8.hip -- hardware-neutral RMS norm + per-row / per-128 int8 quantiser,
 * optionally with the sandwich-norm residual junction in front of it:
 *   rmsnorm(branch; w_post) -> add(residual) -> [scale] -> rmsnorm(residual; w) -> quant
 *
 * Byte-identical to the unfused chain: every intermediate the chain stores in bf16 is rounded to
 * bf16 here, and both sums of squares fold in kGenSumLanes's 256-lane partition regardless of
 * block width. Serves both rmsnorm_quant_i8 (w4a8 fragment-order codes, one scale per row) and
 * rmsnorm_quant_i8g (row-major codes, one scale per 128 columns).
 */
#include "gen_common.h"
#include <cstdint>

namespace {

constexpr uint32_t kWave = 32;
constexpr uint32_t kGroupI8g = 128;

template <uint32_t NW>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    v = gen_wave_sum32(v);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

__device__ __forceinline__ float lanes_sumsq(const uint16_t* row, uint32_t n) {
    return gen_lanes_sumsq(row, n, [](uint16_t h) { return bf2f(h); });
}

__device__ __forceinline__ float gain(const void* w, uint32_t i, bool f32) {
    return f32 ? ((const float*)w)[i] : bf2f(((const uint16_t*)w)[i]);
}

__device__ __forceinline__ float scalar_of(const void* sc, uint32_t f32) {
    return f32 ? ((const float*)sc)[0] : bf2f(((const uint16_t*)sc)[0]);
}

template <bool GRP>
__device__ __forceinline__ uint32_t scales_a_row(uint32_t n) {
    return GRP ? n / kGroupI8g : 1u;
}

template <bool WF32, bool RES, bool POST, bool SCL, uint32_t THR, bool GRP = false>
__device__ __forceinline__ void junction_row(
    const uint16_t* __restrict__ xr, uint16_t* __restrict__ rr, const void* __restrict__ w,
    const void* __restrict__ wp, float sv, signed char* __restrict__ qr, float* __restrict__ Sr,
    uint16_t* __restrict__ yr, uint32_t n, float eps, float wadd, float s1,
    uint16_t* ybuf, float* l2, float* lm) {
    float ss2 = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += THR) {
        uint16_t v = xr[i];
        if (RES) {
            if (POST) v = f32_to_bf16(bf2f(v) * s1 * (gain(wp, i, WF32) + wadd));
            v = f32_to_bf16(bf2f(rr[i]) + bf2f(v));
            if (SCL) v = f32_to_bf16(bf2f(v) * sv);
            rr[i] = v;
        }
        if constexpr (THR == kGenSumLanes) { const float f = bf2f(v); ss2 += f * f; }
        else ybuf[i] = v;
    }
    if constexpr (THR != kGenSumLanes) { __syncthreads(); ss2 = lanes_sumsq(ybuf, n); }
    ss2 = block_sum<THR / kWave>(ss2, l2);
    const float s2 = rsqrtf(ss2 / (float)n + eps);

    const uint16_t* __restrict__ nr = RES ? rr : xr;
    float m = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += THR) {
        const uint16_t y = f32_to_bf16(bf2f(nr[i]) * s2 * (gain(w, i, WF32) + wadd));
        ybuf[i] = y;
        if (yr) yr[i] = y;
        m = fmaxf(m, fabsf(bf2f(y)));
    }
    if constexpr (GRP) {
        __syncthreads();
        gen_q8_row_i8g<THR>(ybuf, qr, Sr, n);
        return;
    }
    m = gen_wave_max32(m);
    if ((threadIdx.x & 31) == 0) lm[threadIdx.x >> 5] = m;
    __syncthreads();
    m = lm[0];
#pragma unroll
    for (uint32_t i = 1; i < THR / kWave; i++) m = fmaxf(m, lm[i]);
    const float scale = fmaxf(m, 1e-8f) / 127.f;
    const float inv = 1.f / scale;
    if (threadIdx.x == 0) *Sr = scale;

    for (uint32_t i = threadIdx.x; i < n; i += THR) {
        const uint32_t s = i >> 4, j = i & 15;
        const uint32_t src = (s << 4) + 8 * ((j & 7) >> 2) + 4 * (j >> 3) + (j & 3);
        const int t = __float2int_rn(bf2f(ybuf[src]) * inv);
        qr[i] = (signed char)(t < -128 ? -128 : (t > 127 ? 127 : t));
    }
}

template <bool WF32, bool RES, bool POST, bool SCL, uint32_t THR, bool GRP = false>
__global__ __launch_bounds__(THR) void rmsnorm_quant_i8_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ res, const void* __restrict__ w,
    const void* __restrict__ wp, const void* __restrict__ sc, uint32_t sc_f32,
    signed char* __restrict__ q, float* __restrict__ S, uint16_t* __restrict__ yo,
    uint32_t n, float eps, float wadd, uint32_t x_ld, uint32_t r_ld, uint32_t y_ld) {
    extern __shared__ uint16_t ybuf[];
    __shared__ float l1[THR / kWave], l2[THR / kWave], lm[THR / kWave];
    const uint32_t row = blockIdx.x;
    const uint16_t* __restrict__ xr = x + (size_t)row * x_ld;

    float s1 = 0.0f;
    if (POST) {
        float ss = 0.0f;
        if constexpr (THR == kGenSumLanes)
            for (uint32_t i = threadIdx.x; i < n; i += THR) { const float v = bf2f(xr[i]); ss += v * v; }
        else
            ss = lanes_sumsq(xr, n);
        ss = block_sum<THR / kWave>(ss, l1);
        s1 = rsqrtf(ss / (float)n + eps);
    }
    junction_row<WF32, RES, POST, SCL, THR, GRP>(
        xr, RES ? res + (size_t)row * r_ld : nullptr, w, wp, SCL ? scalar_of(sc, sc_f32) : 1.0f,
        q + (size_t)row * n, S + (size_t)row * scales_a_row<GRP>(n),
        yo ? yo + (size_t)row * y_ld : nullptr, n, eps, wadd, s1, ybuf, l2, lm);
}

template <bool WF32, bool RES, bool POST, bool SCL, uint32_t THR, uint32_t EPT, bool GRP = false>
__device__ __forceinline__ void junction_reg_row(
    const uint16_t* __restrict__ xr, uint16_t* __restrict__ rr, const void* __restrict__ w,
    const void* __restrict__ wp, const void* __restrict__ sc, uint32_t sc_f32,
    signed char* __restrict__ qr, float* __restrict__ Sr, uint16_t* __restrict__ yr, uint32_t n,
    float eps, float wadd, uint16_t* ybuf, float* l1, float* l2, float* lm) {
    const uint32_t tid = threadIdx.x;
    uint16_t xv[EPT], rv[EPT];
    float gp[EPT], gw[EPT];
#pragma unroll
    for (uint32_t e = 0; e < EPT; ++e) {
        const uint32_t i = tid + e * THR;
        xv[e] = 0; rv[e] = 0; gp[e] = 0.0f; gw[e] = 0.0f;
        if (i < n) {
            xv[e] = xr[i];
            if (RES) rv[e] = rr[i];
            if (POST) gp[e] = gain(wp, i, WF32) + wadd;
            gw[e] = gain(w, i, WF32) + wadd;
        }
    }
    const float sv = SCL ? scalar_of(sc, sc_f32) : 1.0f;

    float s1 = 0.0f;
    if (POST) {
        float ss = 0.0f;
#pragma unroll
        for (uint32_t e = 0; e < EPT; ++e)
            if (tid + e * THR < n) {
                if constexpr (THR == kGenSumLanes) { const float v = bf2f(xv[e]); ss += v * v; }
                else ybuf[tid + e * THR] = xv[e];
            }
        if constexpr (THR != kGenSumLanes) { __syncthreads(); ss = lanes_sumsq(ybuf, n); }
        s1 = rsqrtf(block_sum<THR / kWave>(ss, l1) / (float)n + eps);
    }

    float ss2 = 0.0f;
#pragma unroll
    for (uint32_t e = 0; e < EPT; ++e) {
        const uint32_t i = tid + e * THR;
        if (i < n) {
            uint16_t v = xv[e];
            if (RES) {
                if (POST) v = f32_to_bf16(bf2f(v) * s1 * gp[e]);
                v = f32_to_bf16(bf2f(rv[e]) + bf2f(v));
                if (SCL) v = f32_to_bf16(bf2f(v) * sv);
                rr[i] = v;
            }
            xv[e] = v;
            if constexpr (THR == kGenSumLanes) { const float f = bf2f(v); ss2 += f * f; }
            else ybuf[i] = v;
        }
    }
    if constexpr (THR != kGenSumLanes) { __syncthreads(); ss2 = lanes_sumsq(ybuf, n); }
    const float s2 = rsqrtf(block_sum<THR / kWave>(ss2, l2) / (float)n + eps);

    float m = 0.0f;
#pragma unroll
    for (uint32_t e = 0; e < EPT; ++e) {
        const uint32_t i = tid + e * THR;
        if (i < n) {
            const uint16_t y = f32_to_bf16(bf2f(xv[e]) * s2 * gw[e]);
            ybuf[i] = y;
            if (yr) yr[i] = y;
            m = fmaxf(m, fabsf(bf2f(y)));
        }
    }
    if constexpr (GRP) {
        __syncthreads();
        gen_q8_row_i8g<THR>(ybuf, qr, Sr, n);
        return;
    }
    m = gen_wave_max32(m);
    if ((tid & 31) == 0) lm[tid >> 5] = m;
    __syncthreads();
    m = lm[0];
#pragma unroll
    for (uint32_t i = 1; i < THR / kWave; i++) m = fmaxf(m, lm[i]);
    const float scale = fmaxf(m, 1e-8f) / 127.f;
    const float inv = 1.f / scale;
    if (tid == 0) *Sr = scale;

    for (uint32_t i = tid; i < n; i += THR) {
        const uint32_t s = i >> 4, j = i & 15;
        const uint32_t src = (s << 4) + 8 * ((j & 7) >> 2) + 4 * (j >> 3) + (j & 3);
        const int t = __float2int_rn(bf2f(ybuf[src]) * inv);
        qr[i] = (signed char)(t < -128 ? -128 : (t > 127 ? 127 : t));
    }
}

template <bool WF32, bool RES, bool POST, bool SCL, uint32_t THR, uint32_t EPT, bool GRP = false>
__global__ __launch_bounds__(THR) void rmsnorm_quant_i8_reg_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ res, const void* __restrict__ w,
    const void* __restrict__ wp, const void* __restrict__ sc, uint32_t sc_f32,
    signed char* __restrict__ q, float* __restrict__ S, uint16_t* __restrict__ yo,
    uint32_t n, float eps, float wadd, uint32_t x_ld, uint32_t r_ld, uint32_t y_ld) {
    extern __shared__ uint16_t ybuf[];
    __shared__ float l1[THR / kWave], l2[THR / kWave], lm[THR / kWave];
    const uint32_t row = blockIdx.x;
    junction_reg_row<WF32, RES, POST, SCL, THR, EPT, GRP>(
        x + (size_t)row * x_ld, RES ? res + (size_t)row * r_ld : nullptr, w, wp, sc, sc_f32,
        q + (size_t)row * n, S + (size_t)row * scales_a_row<GRP>(n),
        yo ? yo + (size_t)row * y_ld : nullptr, n, eps, wadd, ybuf, l1, l2, lm);
}

enum { RQ_X = 0, RQ_RES, RQ_W, RQ_Q, RQ_S, RQ_Y, RQ_WP, RQ_SC };

static int rad_rmsnorm_quant_i8(const RadArgs* a, RadStream stream, bool grp) {
    int emit_rc = RAD_OK;
    const RadTensor* x  = gen_opt(a, RQ_X);
    const RadTensor* rs = gen_opt(a, RQ_RES);
    const RadTensor* w  = gen_opt(a, RQ_W);
    const RadTensor* q  = gen_opt(a, RQ_Q);
    const RadTensor* s  = gen_opt(a, RQ_S);
    const RadTensor* y  = gen_opt(a, RQ_Y);
    const RadTensor* wp = gen_opt(a, RQ_WP);
    const RadTensor* sc = gen_opt(a, RQ_SC);
    if (!x || !w || !q || !s) return GEN_NO(RAD_E_INVAL);
    if ((wp || sc) && !rs) return GEN_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || q->dtype != RAD_I8 || s->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    long long M = 0, n = 0;
    if (gen_rows_of(x, &M, &n) != RAD_OK) return GEN_NO(RAD_E_SHAPE);
    if (n % 16) return GEN_NO(RAD_E_SHAPE);
    if (gen_numel(w) != n) return GEN_NO(RAD_E_SHAPE);
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    if (wp && (gen_numel(wp) != n || wp->dtype != w->dtype)) return GEN_NO(RAD_E_SHAPE);
    if (sc && (gen_numel(sc) != 1 || (sc->dtype != RAD_F32 && sc->dtype != RAD_BF16)))
        return GEN_NO(RAD_E_SHAPE);
    if (grp && n % kGroupI8g) return GEN_NO(RAD_E_SHAPE);
    if (gen_numel(q) != M * n || !gen_contig(q)) return GEN_NO(RAD_E_SHAPE);
    if (gen_numel(s) != M * (grp ? n / kGroupI8g : 1) || !gen_contig(s)) return GEN_NO(RAD_E_SHAPE);
    if (y && gen_numel(y) != M * n) return GEN_NO(RAD_E_SHAPE);
    if (rs && gen_numel(rs) != M * n) return GEN_NO(RAD_E_SHAPE);
    long long Mx = 0, Mr = M, My = M;
    const long long xp = gen_rows_pitch(x, n, &Mx);
    const long long rp = rs ? gen_rows_pitch(rs, n, &Mr) : n;
    const long long yp = y ? gen_rows_pitch(y, n, &My) : n;
    if (xp < 0 || rp < 0 || yp < 0) return GEN_NO(RAD_E_STRIDE);
    if (Mx < M || Mr < M || My < M) return GEN_NO(RAD_E_SHAPE);
    const size_t lds = (size_t)n * sizeof(uint16_t);
    if (lds > 60 * 1024) return GEN_NO(RAD_E_SHAPE);

    const int thr = gen_act_threads((int)M, (int)n);
    const float eps  = (float)gen_getf(a, "eps", 1e-6);
    const float wadd = (float)gen_getf(a, "wadd", 0.0);
    const uint32_t scf = sc ? (sc->dtype == RAD_F32) : 0u;
    const int use_reg = (int)gen_geti_or(a, "reg", 1);
    const int ept = !use_reg ? 0
                  : thr == 1024 ? (n <= 4096 ? 4 : n <= 6144 ? 6 : n <= 8192 ? 8 : 0)
                  : thr == 512  ? (n <= 4096 ? 8 : n <= 6144 ? 12 : n <= 8192 ? 16 : 0)
                  : 0;

#define GEN_RQI8_T(WF, RS, PO, SC, T, G) emit_rc = GEN_EMIT(stream,                              \
    (rmsnorm_quant_i8_kernel<WF, RS, PO, SC, T, G>), dim3((uint32_t)M), dim3(T), lds,            \
    (const uint16_t*)gen_p(x), (uint16_t*)gen_wp(rs), gen_p(w), gen_p(wp), gen_p(sc), scf,       \
    (signed char*)gen_wp(q), (float*)gen_wp(s), (uint16_t*)gen_wp(y), (uint32_t)n, eps, wadd,    \
    (uint32_t)xp, (uint32_t)rp, (uint32_t)yp)
#define GEN_RQI8_R(WF, RS, PO, SC, T, E, G) emit_rc = GEN_EMIT(stream,                           \
    (rmsnorm_quant_i8_reg_kernel<WF, RS, PO, SC, T, E, G>), dim3((uint32_t)M), dim3(T), lds,     \
    (const uint16_t*)gen_p(x), (uint16_t*)gen_wp(rs), gen_p(w), gen_p(wp), gen_p(sc), scf,       \
    (signed char*)gen_wp(q), (float*)gen_wp(s), (uint16_t*)gen_wp(y), (uint32_t)n, eps, wadd,    \
    (uint32_t)xp, (uint32_t)rp, (uint32_t)yp)
#define GEN_RQI8(WF, RS, PO, SC, G)                                                              \
    do { if (thr == 1024 && ept == 4)      GEN_RQI8_R(WF, RS, PO, SC, 1024, 4, G);               \
         else if (thr == 1024 && ept == 6) GEN_RQI8_R(WF, RS, PO, SC, 1024, 6, G);               \
         else if (thr == 1024 && ept == 8) GEN_RQI8_R(WF, RS, PO, SC, 1024, 8, G);               \
         else if (thr == 512 && ept == 8)  GEN_RQI8_R(WF, RS, PO, SC, 512, 8, G);                \
         else if (thr == 512 && ept == 12) GEN_RQI8_R(WF, RS, PO, SC, 512, 12, G);               \
         else if (thr == 512 && ept == 16) GEN_RQI8_R(WF, RS, PO, SC, 512, 16, G);               \
         else if (thr == 1024) GEN_RQI8_T(WF, RS, PO, SC, 1024, G);                              \
         else if (thr == 512) GEN_RQI8_T(WF, RS, PO, SC, 512, G);                                \
         else if (thr == 256) GEN_RQI8_T(WF, RS, PO, SC, 256, G);                                \
         else return GEN_NO(RAD_E_INVAL); } while (0)
#define GEN_RQI8_W(WF, G)                                                                        \
    do { if (!rs)            GEN_RQI8(WF, false, false, false, G);                               \
         else if (!wp && !sc) GEN_RQI8(WF, true, false, false, G);                               \
         else if (wp && !sc)  GEN_RQI8(WF, true, true, false, G);                                \
         else if (wp && sc)   GEN_RQI8(WF, true, true, true, G);                                 \
         else                 GEN_RQI8(WF, true, false, true, G); } while (0)
    if (grp) {
        if (w->dtype == RAD_F32) GEN_RQI8_W(true, true);
        else                     GEN_RQI8_W(false, true);
    } else {
        if (w->dtype == RAD_F32) GEN_RQI8_W(true, false);
        else                     GEN_RQI8_W(false, false);
    }
#undef GEN_RQI8_W
#undef GEN_RQI8
#undef GEN_RQI8_R
#undef GEN_RQI8_T
    return emit_rc;
}

}  // namespace

extern "C" int gen_rad_rmsnorm_quant_i8(const RadArgs* a, RadStream stream) {
    return rad_rmsnorm_quant_i8(a, stream, false);
}

extern "C" int gen_rad_rmsnorm_quant_i8g(const RadArgs* a, RadStream stream) {
    return rad_rmsnorm_quant_i8(a, stream, true);
}
