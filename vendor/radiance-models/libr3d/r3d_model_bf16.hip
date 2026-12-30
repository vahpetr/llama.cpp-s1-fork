/* r3d_model_bf16.hip -- RDNA3-specific rmsnorm_quant_fp8 (wave32 e4m3x2_pack).
 * All hardware-neutral model ops moved to libgeneric/gen_model_bf16.hip and
 * libgeneric/gen_model_kv_rope.hip.
 */

#include "r3d.h"
#include "r3d_args.h"
#include "r3d_common.h"
#include "r3d_launch.h"

#include <cmath>
#include <cstring>

namespace {

constexpr uint32_t kThreads = 256;
constexpr uint32_t kNarrow  = 32;
constexpr uint32_t kNarrowN = 256;

static inline int row_threads(int n) { return n <= (int)kNarrowN ? (int)kNarrow : (int)kThreads; }

typedef uint32_t __attribute__((address_space(1))) *r3d_gu32;
typedef float    __attribute__((address_space(1))) *r3d_gf32;

__device__ __forceinline__ void stg_u32(uint16_t* p, uint32_t v) { *(r3d_gu32)p = v; }
__device__ __forceinline__ void stg_f32(float* p, float v) { *(r3d_gf32)p = v; }
__device__ __forceinline__ void stg_code4(uint8_t* p, uint32_t v) { *(r3d_gu32)p = v; }
__device__ __forceinline__ uint16_t ldg_u16_at(const uint16_t* p, uint32_t i) {
    return (uint16_t)ldg_u16(p + i);
}

template <int THR, int GROUP, int WDT>
__global__ __launch_bounds__(THR) void rmsnorm_quant_fp8_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ res, const void* __restrict__ w,
    uint8_t* __restrict__ q, float* __restrict__ s, uint16_t* __restrict__ ob, uint32_t n,
    float eps, float wadd, uint32_t x_ld, uint32_t res_ld, uint32_t ob_ld, uint32_t q_ld,
    uint32_t s_ld) {
    constexpr uint32_t kChunk = 128u;
    constexpr uint32_t kNChunk = (uint32_t)GROUP / kChunk;
    constexpr float kTopE4M3 = 448.0f;
    __shared__ float lds[THR / kWave];
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ rr = res ? res + (size_t)m * res_ld : nullptr;
    uint8_t* __restrict__ qr = q + (size_t)m * q_ld;
    float* __restrict__ sr = s + (size_t)m * s_ld;
    uint16_t* __restrict__ obr = ob ? ob + (size_t)m * ob_ld : nullptr;

    const auto src = [&](uint32_t i) {
        return bf16_to_f32((uint16_t)ldg_u16(rr ? rr + i : xr + i));
    };
    if (rr) {
        for (uint32_t i = threadIdx.x; i < n; i += THR)
            rr[i] = f32_to_bf16(bf16_to_f32(ldg_u16_at(xr, i)) + bf16_to_f32(ldg_u16_at(rr, i)));
    }
    __syncthreads();

    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += THR) { const float v = src(i); ss += v * v; }
    ss = block_sum<THR>(ss, lds);
    const float rs = 1.0f / sqrtf(ss / (float)n + eps);
    __syncthreads();

    const uint32_t wave = threadIdx.x / kWave, lane = threadIdx.x & (kWave - 1);
    const uint32_t ngrp = n / (uint32_t)GROUP;
    for (uint32_t g = wave; g < ngrp; g += (uint32_t)(THR / kWave)) {
        const uint32_t base = g * (uint32_t)GROUP + 4u * lane;
        float v[kNChunk][4];
        float am = 0.0f;
        for (uint32_t j = 0; j < kNChunk; ++j) {
            for (uint32_t c = 0; c < 4u; ++c) {
                const uint32_t i = base + j * kChunk + c;
                const float gain = (!w ? 1.0f
                                  : WDT == R3D_DT_F32 ? ldg_f32((const float*)w + i)
                                                      : bf16_to_f32(ldg_u16_at((const uint16_t*)w, i)))
                                 + wadd;
                const float h = bf16_to_f32(f32_to_bf16(src(i) * rs * gain));
                v[j][c] = h;
                const float t = std::fabs(h);
                if (t > am) am = t;
            }
        }
        am = wave_max(am);
        const float sc = am > 0.0f ? am * (1.0f / kTopE4M3) : 1.0f;
        const float inv = 1.0f / sc;
        if (lane == 0) stg_f32(sr + g, sc);
        for (uint32_t j = 0; j < kNChunk; ++j) {
            float c0 = v[j][0] * inv, c1 = v[j][1] * inv, c2 = v[j][2] * inv, c3 = v[j][3] * inv;
            if (c0 > kTopE4M3) c0 = kTopE4M3; else if (c0 < -kTopE4M3) c0 = -kTopE4M3;
            if (c1 > kTopE4M3) c1 = kTopE4M3; else if (c1 < -kTopE4M3) c1 = -kTopE4M3;
            if (c2 > kTopE4M3) c2 = kTopE4M3; else if (c2 < -kTopE4M3) c2 = -kTopE4M3;
            if (c3 > kTopE4M3) c3 = kTopE4M3; else if (c3 < -kTopE4M3) c3 = -kTopE4M3;
            const uint32_t lo = e4m3x2_pack(c0, c1), hi = e4m3x2_pack(c2, c3);
            stg_code4(qr + base + j * kChunk, lo | (hi << 16));
            if (obr) {
                stg_u32(obr + base + j * kChunk, bf16x2_rne(v[j][0], v[j][1]));
                stg_u32(obr + base + j * kChunk + 2u, bf16x2_rne(v[j][2], v[j][3]));
            }
        }
    }
}

}  // namespace

static inline int row_count_ok(long long M) { return M > 0 && M <= 0x7fffffffLL; }

extern "C" int r3d_rmsnorm_quant_fp8(long x, long res, long w, long q, long s, long ob, int M,
                                     int n, int group, float eps, float wadd, int x_ld, int res_ld,
                                     int ob_ld, int q_ld, int s_ld, int wdt, long stream) {
    if (!x || !w || !q || !s) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (group != 128 && group != 256 && group != 512) return -2;
    if (n % group) return -2;
    if (!x_ld) x_ld = n;
    if (!res_ld) res_ld = n;
    if (!ob_ld) ob_ld = n;
    if (!q_ld) q_ld = n;
    if (!s_ld) s_ld = n / group;
    if (x_ld < n || res_ld < n || ob_ld < n || q_ld < n || s_ld < n / group) return -3;
    const int thr = row_threads(n);
#define R3D_RQ(THR, GROUP, WDT)                                                                 \
    R3D_KLAUNCH(R3D_KNAME(rmsnorm_quant_fp8_kernel<THR, GROUP, WDT>), dim3((uint32_t)M),         \
                dim3(THR), (hipStream_t)(uintptr_t)stream, (const uint16_t*)(uintptr_t)x,        \
                (uint16_t*)(uintptr_t)res, (const void*)(uintptr_t)w,                             \
                (uint8_t*)(uintptr_t)q, (float*)(uintptr_t)s, (uint16_t*)(uintptr_t)ob,           \
                (uint32_t)n, eps, wadd, (uint32_t)x_ld, (uint32_t)res_ld, (uint32_t)ob_ld,        \
                (uint32_t)q_ld, (uint32_t)s_ld)
#define R3D_RQ_G(THR, WDT)                                                                       \
    do {                                                                                         \
        if (group == 128) R3D_RQ(THR, 128, WDT);                                                 \
        else if (group == 256) R3D_RQ(THR, 256, WDT);                                            \
        else R3D_RQ(THR, 512, WDT);                                                              \
    } while (0)
#define R3D_RQ_W(THR)                                                                            \
    do {                                                                                         \
        if (wdt == R3D_DT_F32) R3D_RQ_G(THR, R3D_DT_F32);                                        \
        else R3D_RQ_G(THR, R3D_DT_BF16);                                                         \
    } while (0)
    if (thr == (int)kNarrow) R3D_RQ_W(kNarrow); else R3D_RQ_W(kThreads);
#undef R3D_RQ_W
#undef R3D_RQ_G
#undef R3D_RQ
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

static inline int dt_bf16(const RadTensor* t) { return r3d_is_bf16(t) ? RAD_OK : RAD_E_DTYPE; }
static inline int dt_f32(const RadTensor* t) { return r3d_is_f32(t) ? RAD_OK : RAD_E_DTYPE; }

#define R3D_NEED(x) do { const int _s = (x); if (_s != RAD_OK) return R3D_NO(_s); } while (0)

static inline int r3d_launch_ok(int rc) { return rc == 0 ? RAD_OK : R3D_NO(RAD_E_DEVICE); }

extern "C" int r3d_rad_rmsnorm_quant_fp8(const RadArgs* a, RadStream s) {
    const RadTensor* x = r3d_opt(a, 0);
    const RadTensor* res = r3d_opt(a, 1);
    const RadTensor* w = r3d_opt(a, 2);
    const RadTensor* q = r3d_opt(a, 3);
    const RadTensor* sc = r3d_opt(a, 4);
    const RadTensor* ob = r3d_opt(a, 5);
    if (!x || !w || !q || !sc) return R3D_NO(RAD_E_INVAL);
    R3D_NEED(dt_bf16(x));
    int wdt = R3D_DT_N;
    if (r3d_is_bf16(w)) wdt = R3D_DT_BF16;
    else if (r3d_is_f32(w)) wdt = R3D_DT_F32;
    else return R3D_NO(RAD_E_DTYPE);
    if (r3d_has(ob)) R3D_NEED(dt_bf16(ob));
    if (r3d_dt_code(q->dtype) != R3D_DT_U8) return R3D_NO(RAD_E_DTYPE);
    R3D_NEED(dt_f32(sc));

    const long long n = r3d_geti_or(a, "n", w->rank ? r3d_dim(w, (int)w->rank - 1) : 0);
    const long long group = r3d_geti_or(a, "group", 0);
    if (n <= 0 || group <= 0) return R3D_NO(RAD_E_SHAPE);
    if (group != 128 && group != 256 && group != 512) return R3D_NO(RAD_E_UNSUPPORTED);
    if (n % group) return R3D_NO(RAD_E_UNSUPPORTED);
    const float eps = (float)r3d_getf(a, "eps", 1e-6);
    const float wadd = (float)r3d_getf(a, "wadd", 0.0);
    if (wadd != 0.0f) {
        if (!r3d_has(res)) return R3D_NO(RAD_E_INVAL);
        R3D_NEED(dt_bf16(res));
    }

    const long long ngrp = n / group;
    long long M = 0, Mres = 0, Mob = 0, Mq = 0, Ms = 0;
    const long long x_ld = r3d_rows_pitch(x, n, &M);
    const long long q_ld = r3d_rows_pitch(q, n, &Mq);
    const long long s_ld = r3d_rows_pitch(sc, ngrp, &Ms);
    if (x_ld < 0 || q_ld < 0 || s_ld < 0) return R3D_NO(RAD_E_STRIDE);
    if (!row_count_ok(M) || Mq < M || Ms < M) return R3D_NO(RAD_E_SHAPE);
    long long res_ld = 0, ob_ld = 0;
    if (res) { res_ld = r3d_rows_pitch(res, n, &Mres); if (res_ld < 0 || Mres < M)
                   return Mres < 0 ? R3D_NO(RAD_E_STRIDE) : R3D_NO(RAD_E_SHAPE); }
    if (ob)  { ob_ld = r3d_rows_pitch(ob, n, &Mob);   if (ob_ld < 0 || Mob < M)
                   return Mob < 0 ? R3D_NO(RAD_E_STRIDE) : R3D_NO(RAD_E_SHAPE); }
    if (r3d_numel(w) < n) return R3D_NO(RAD_E_SHAPE);

    return r3d_launch_ok(r3d_rmsnorm_quant_fp8(
        r3d_addr(x), r3d_addr(res), r3d_addr(w), r3d_addr(q), r3d_addr(sc), r3d_addr(ob), (int)M,
        (int)n, (int)group, eps, wadd, (int)x_ld, (int)res_ld, (int)ob_ld, (int)q_ld, (int)s_ld,
        wdt, (long)(uintptr_t)s));
}
