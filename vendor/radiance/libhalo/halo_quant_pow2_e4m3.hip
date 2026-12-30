/* halo_quant_pow2_e4m3.hip -- NemoChonk's power-of-two E4M3 quantisers on gfx1151
 * (derived from libr4d/r4d_quant_pow2_e4m3.hip; math: libref/ref_sdsa.cpp):
 *
 *   halo_rad_dsa_quant_pow2  dsa_quant: rows of n bf16 to E4M3 codes + one f32 scale a row (the
 *                            lightning indexer's q per (token, head) and k per token)
 *   halo_rad_kv_store_fp8ds  kv_store_fp8ds: one K/V head into the 528-byte FP8 row
 *                            [K e4m3 | V e4m3 | f32 scale per 128-wide group]
 *
 * Uses halo_fp8::cvt_pk_fp8_f32 / f32_to_e4m3 (gfx1151 software E4M3 RNE encoder) which matches
 * libref byte-for-byte.
 */
#include "halo_common.h"
#include "halo_args.h"
#include "halo_chain.h"
#include "halo_fp8_wmma.h"
#include "halo_plugin.h"
#include "halo_emit.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace {

constexpr float kE4m3Max = 448.0f;
constexpr int   kGroup   = 128;

__device__ __forceinline__ float ceil_pow2_bits(float x) {
    const uint32_t u = (__builtin_bit_cast(uint32_t, x) + 0x7FFFFFu) & 0x7F800000u;
    return __builtin_bit_cast(float, u);
}

/* scale and its inverse for a group's amax (libref group_scale) */
__device__ __forceinline__ float pow2_scale(float amax, float floor_amax, float* inv) {
    const float s = ceil_pow2_bits(__fdiv_rn(fmaxf(amax, floor_amax), kE4m3Max));
    const uint32_t u = __builtin_bit_cast(uint32_t, s);
    *inv = (u >= 0x00800000u && u <= 0x7E800000u)
        ? __builtin_bit_cast(float, 0x7F000000u - u)
        : (s == 0.0f ? 0.0f : __fdiv_rn(1.0f, s));
    return s;
}

__device__ __forceinline__ int64_t kv_vldg_slot(const void* sm, long idx, int sm64) {
    uint32_t zv = 0u;
#if defined(__HIP_DEVICE_COMPILE__)
    asm("" : "+v"(zv));
#endif
    if (sm64) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>((const int64_t*)sm + idx) + zv;
        const uint64_t raw = (uint64_t)(*(const __attribute__((address_space(1))) int64_t*)p);
        const uint32_t lo = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)raw);
        const uint32_t hi = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)(raw >> 32));
        return (int64_t)(((uint64_t)hi << 32) | (uint64_t)lo);
    }
    const uint8_t* p = reinterpret_cast<const uint8_t*>((const int32_t*)sm + idx) + zv;
    const int32_t raw = *(const __attribute__((address_space(1))) int32_t*)p;
    return (int64_t)__builtin_amdgcn_readfirstlane(raw);
}

__device__ __forceinline__ float clamp448(float x) { return fminf(fmaxf(x, -kE4m3Max), kE4m3Max); }

/* four values to four E4M3 codes, little-endian in a dword */
__device__ __forceinline__ uint32_t code4(float a, float b, float c, float d, float inv) {
    int pk = halo_fp8::cvt_pk_fp8_f32(clamp448(a * inv), clamp448(b * inv), 0, false);
    pk = halo_fp8::cvt_pk_fp8_f32(clamp448(c * inv), clamp448(d * inv), pk, true);
    return (uint32_t)pk;
}
__device__ __forceinline__ uint8_t code1(float a, float inv) {
    return (uint8_t)halo_fp8::f32_to_e4m3(clamp448(a * inv));
}

/* libref's RowsOf: logical row i of a [rows, k * n] tensor read as k rows of n each */
struct Rows {
    long per, rs, piece;
    __host__ __device__ long off(long i) const { return (i / per) * rs + (i % per) * piece; }
};

/* Rows of n from a rank-2 tensor, as libref's rows_of_n; rows 0 when the shape fits neither. */
long rows_of_n(const RadTensor* t, long n, Rows* r) {
    if (!t || t->rank != 2 || t->shape[0] < 1 || t->shape[1] < n || t->shape[1] % n ||
        t->stride[1] != 1 || t->stride[0] < t->shape[1])
        return 0;
    r->per = (long)(t->shape[1] / n);
    r->rs = (long)t->stride[0];
    r->piece = n;
    return (long)t->shape[0] * r->per;
}

/* ====================================================================== dsa_quant */

template <bool VEC>
__device__ __forceinline__ void dsa_quant_pow2_body(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    Rows xr, Rows qr, Rows sr, int M, int n, float floor_amax) {
    const int lane = (int)threadIdx.x & 31;
    const int row  = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (row >= M) return;
    const uint16_t* xp = x + xr.off(row);
    uint8_t* qp = q + qr.off(row);
    float amax = 0.0f;
    if constexpr (VEC) {
        if (n == 128) {
            const uint2 w = *(const uint2*)(xp + lane * 4);
            const float f0 = __uint_as_float(w.x << 16);
            const float f1 = __uint_as_float(w.x & 0xffff0000u);
            const float f2 = __uint_as_float(w.y << 16);
            const float f3 = __uint_as_float(w.y & 0xffff0000u);
            const float am = halo_wave_max(fmaxf(fmaxf(fabsf(f0), fabsf(f1)),
                                                 fmaxf(fabsf(f2), fabsf(f3))));
            float inv = 0.0f;
            const float sc = pow2_scale(am, floor_amax, &inv);
            if (lane == 0) s[sr.off(row)] = sc;
            *(uint32_t*)(qp + lane * 4) = code4(f0, f1, f2, f3, inv);
            return;
        }
        for (int d = lane * 4; d < n; d += 128) {
            const uint2 w = *(const uint2*)(xp + d);
            amax = fmaxf(amax, fabsf(__uint_as_float(w.x << 16)));
            amax = fmaxf(amax, fabsf(__uint_as_float(w.x & 0xffff0000u)));
            amax = fmaxf(amax, fabsf(__uint_as_float(w.y << 16)));
            amax = fmaxf(amax, fabsf(__uint_as_float(w.y & 0xffff0000u)));
        }
    } else {
        for (int d = lane; d < n; d += 32) amax = fmaxf(amax, fabsf(bf16_to_f32(xp[d])));
    }
    amax = halo_wave_max(amax);
    float inv = 0.0f;
    const float sc = pow2_scale(amax, floor_amax, &inv);
    if (lane == 0) s[sr.off(row)] = sc;
    if constexpr (VEC) {
        for (int d = lane * 4; d < n; d += 128) {
            const uint2 w = *(const uint2*)(xp + d);
            *(uint32_t*)(qp + d) = code4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u),
                                         __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u),
                                         inv);
        }
    } else {
        for (int d = lane; d < n; d += 32) qp[d] = code1(bf16_to_f32(xp[d]), inv);
    }
}

template <bool VEC, class CH>
__global__ __launch_bounds__(128) void dsa_quant_pow2_kernel(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    Rows xr, Rows qr, Rows sr, int M, int n, float floor_amax) {
    if (CH::on) halo_chain_wait();
    dsa_quant_pow2_body<VEC>(x, q, s, xr, qr, sr, M, n, floor_amax);
    if (CH::on) halo_chain_done();
}

/* ====================================================================== kv_store_fp8ds */

template <class T> __device__ __forceinline__ float ld_val(const T* p, long i);
template <> __device__ __forceinline__ float ld_val<uint16_t>(const uint16_t* p, long i) {
    return bf16_to_f32(p[i]);
}
template <> __device__ __forceinline__ float ld_val<_Float16>(const _Float16* p, long i) {
    return (float)p[i];
}
template <> __device__ __forceinline__ float ld_val<float>(const float* p, long i) { return p[i]; }

template <class T, bool ALIGNED>
__device__ __forceinline__ void kv_store_fp8ds_body(
    const T* __restrict__ k, const T* __restrict__ v, const void* __restrict__ sm, int sm64,
    uint8_t* __restrict__ kv, Rows kr, Rows vr, long sm_s, int M, int D, int bs, long slots,
    long kv_p, long kv_t) {
    const int lane = (int)threadIdx.x & 31, wave = (int)threadIdx.x >> 5;
    const long t = (long)blockIdx.x;
    if (t >= (long)M) return;
    const long sl = (long)kv_vldg_slot(sm, t * sm_s, sm64);
    if (sl < 0 || sl >= slots) return;
    uint8_t* dst = kv + (bs == 16 ? (sl >> 4) : (sl / bs)) * kv_p
                      + (bs == 16 ? (sl & 15) : (sl % bs)) * kv_t;
    const int groups = 2 * D / kGroup, half = groups / 2;
    for (int g = wave; g < groups; g += 4) {
        const bool is_v = g >= half;
        const T* src = (is_v ? v + vr.off(t) : k + kr.off(t)) + (long)(g % half) * kGroup + lane * 4;
        float a, b, c, d;
        if constexpr (std::is_same<T, uint16_t>::value) {
            if (((uintptr_t)src & 7u) == 0u) {
                const uint2 w2 = *(const uint2*)src;
                a = __uint_as_float(w2.x << 16);
                b = __uint_as_float(w2.x & 0xffff0000u);
                c = __uint_as_float(w2.y << 16);
                d = __uint_as_float(w2.y & 0xffff0000u);
            } else {
                a = ld_val(src, 0); b = ld_val(src, 1); c = ld_val(src, 2); d = ld_val(src, 3);
            }
        } else {
            a = ld_val(src, 0); b = ld_val(src, 1); c = ld_val(src, 2); d = ld_val(src, 3);
        }
        const float amax = halo_wave_max(fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d))));
        float inv = 0.0f;
        const float sc = pow2_scale(amax, 0.0f, &inv);
        const uint32_t w = code4(a, b, c, d, inv);
        uint8_t* cp = dst + g * kGroup + lane * 4;
        uint8_t* sp = dst + 2 * D + 4 * g;
        if constexpr (ALIGNED) {
            *(uint32_t*)cp = w;
            if (lane == 0) *(float*)sp = sc;
        } else {
            cp[0] = (uint8_t)w; cp[1] = (uint8_t)(w >> 8); cp[2] = (uint8_t)(w >> 16);
            cp[3] = (uint8_t)(w >> 24);
            if (lane == 0) {
                const uint32_t sb = __float_as_uint(sc);
                sp[0] = (uint8_t)sb; sp[1] = (uint8_t)(sb >> 8); sp[2] = (uint8_t)(sb >> 16);
                sp[3] = (uint8_t)(sb >> 24);
            }
        }
    }
}

template <class T, bool ALIGNED, class CH>
__global__ __launch_bounds__(128) void kv_store_fp8ds_kernel(
    const T* __restrict__ k, const T* __restrict__ v, const void* __restrict__ sm, int sm64,
    uint8_t* __restrict__ kv, Rows kr, Rows vr, long sm_s, int M, int D, int bs, long slots,
    long kv_p, long kv_t) {
    if (CH::on) halo_chain_wait();
    kv_store_fp8ds_body<T, ALIGNED>(k, v, sm, sm64, kv, kr, vr, sm_s, M, D, bs, slots, kv_p, kv_t);
    if (CH::on) halo_chain_done();
}

} /* namespace */

extern "C" int halo_rad_dsa_quant_pow2(const RadArgs* a, RadStream s) {
    const RadTensor* x  = halo_opt(a, 0);
    const RadTensor* q  = halo_opt(a, 1);
    const RadTensor* sc = halo_opt(a, 2);
    if (!x || !q || !sc) return HALO_NO(RAD_E_INVAL);
    const long n = (long)halo_geti_or(a, "n", 0);
    const double fl = halo_getf(a, "floor", 0.0);
    if (n < 1 || n > 4096 || !std::isfinite(fl) || fl < 0.0) return HALO_NO(RAD_E_SHAPE);
    if (x->dtype != RAD_BF16 || q->dtype != RAD_F8E4M3 || sc->dtype != RAD_F32)
        return HALO_NO(RAD_E_DTYPE);
    Rows xr{}, qr{}, sr{};
    const long xn = rows_of_n(x, n, &xr), qn = rows_of_n(q, n, &qr), sn = rows_of_n(sc, 1, &sr);
    if (xn < 1 || qn < xn || sn < xn) return HALO_NO(RAD_E_SHAPE);
    const long M = std::min<long>(xn, (long)halo_geti_or(a, "M", xn));
    if (M < 1 || M > (long)INT_MAX - 3) return HALO_NO(RAD_E_SHAPE);
    const bool vec = n % 128 == 0 && ((uintptr_t)x->data & 7) == 0 && xr.rs % 4 == 0 &&
                     xr.piece % 4 == 0 && ((uintptr_t)q->data & 3) == 0 && qr.rs % 4 == 0 &&
                     qr.piece % 4 == 0;
    const long blocks = (M + 3) / 4;
    const unsigned blk_thr = (M <= 4) ? (unsigned)(M * 32) : 128u;
    const unsigned blk_w = blk_thr / 32u;
    const bool chain = halo_geti_or(a, "chain", 0) != 0 && blocks <= 80 &&
                       blocks * (long)blk_w <= 240;
    const dim3 grid((unsigned)blocks);
    if (vec) {
        if (chain)
            return HALO_EMIT(s, (dsa_quant_pow2_kernel<true, r4dchain>), grid, dim3(blk_thr), 0,
                             (const uint16_t*)x->data, (uint8_t*)q->data, (float*)sc->data, xr, qr,
                             sr, (int)M, (int)n, (float)fl);
        return HALO_EMIT(s, (dsa_quant_pow2_kernel<true, HaloUnchained>), grid, dim3(blk_thr), 0,
                         (const uint16_t*)x->data, (uint8_t*)q->data, (float*)sc->data, xr, qr, sr,
                         (int)M, (int)n, (float)fl);
    }
    if (chain)
        return HALO_EMIT(s, (dsa_quant_pow2_kernel<false, r4dchain>), grid, dim3(blk_thr), 0,
                         (const uint16_t*)x->data, (uint8_t*)q->data, (float*)sc->data, xr, qr, sr,
                         (int)M, (int)n, (float)fl);
    return HALO_EMIT(s, (dsa_quant_pow2_kernel<false, HaloUnchained>), grid, dim3(blk_thr), 0,
                     (const uint16_t*)x->data, (uint8_t*)q->data, (float*)sc->data, xr, qr, sr,
                     (int)M, (int)n, (float)fl);
}

extern "C" int halo_rad_kv_store_fp8ds(const RadArgs* a, RadStream s) {
    const RadTensor* k  = halo_opt(a, 0);
    const RadTensor* v  = halo_opt(a, 1);
    const RadTensor* sm = halo_opt(a, 2);
    const RadTensor* kv = halo_opt(a, 3);
    if (!k || !v || !sm || !kv) return HALO_NO(RAD_E_INVAL);
    const long D = (long)halo_geti_or(a, "head_dim", 0), bs = (long)halo_geti_or(a, "block_size", 0);
    if (D < kGroup || D % kGroup || D > 32 * kGroup || bs < 1) return HALO_NO(RAD_E_SHAPE);
    if ((k->dtype != RAD_BF16 && k->dtype != RAD_F16 && k->dtype != RAD_F32) || v->dtype != k->dtype)
        return HALO_NO(RAD_E_DTYPE);
    if (kv->dtype != RAD_U8 || (sm->dtype != RAD_I32 && sm->dtype != RAD_I64))
        return HALO_NO(RAD_E_DTYPE);
    const long groups = 2 * D / kGroup, row = 2 * D + 4 * groups;
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] < row || kv->stride[3] != 1 || kv->stride[2] < row ||
        kv->stride[0] < bs * kv->stride[2])
        return HALO_NO(RAD_E_SHAPE);
    if (sm->rank < 1) return HALO_NO(RAD_E_SHAPE);
    long M_t = 1;
    for (uint32_t i = 0; i < sm->rank; ++i) M_t *= (long)sm->shape[i];
    if (sm->rank != 1 && sm->stride[sm->rank - 1] != 1) return HALO_NO(RAD_E_SHAPE);
    for (int i = (int)sm->rank - 2; i >= 0; --i)
        if (sm->stride[i] != sm->stride[i + 1] * sm->shape[i + 1]) return HALO_NO(RAD_E_SHAPE);
    const long M = std::min<long>(M_t, (long)halo_geti_or(a, "M", M_t));
    if (M < 1 || M > INT_MAX) return HALO_NO(RAD_E_SHAPE);
    Rows kr{}, vr{};
    if (rows_of_n(k, D, &kr) < M || rows_of_n(v, D, &vr) < M) return HALO_NO(RAD_E_SHAPE);
    const long sm_s = (long)sm->stride[sm->rank - 1];
    const long slots = (long)kv->shape[0] * bs;
    const bool al = ((uintptr_t)kv->data & 3) == 0 && kv->stride[0] % 4 == 0 && kv->stride[2] % 4 == 0;
    const int sm64 = sm->dtype == RAD_I64;
    const bool chain = halo_geti_or(a, "chain", 0) != 0 && M * 4 <= 240 && M <= 60;
    const dim3 grid((unsigned)M);
    auto go = [&](auto tag, auto alt) -> int {
        using T = decltype(tag);
        constexpr bool AL = decltype(alt)::value;
        if (chain)
            return HALO_EMIT(s, (kv_store_fp8ds_kernel<T, AL, r4dchain>), grid,
                             dim3(128), 0, (const T*)k->data, (const T*)v->data,
                             (const void*)sm->data, sm64, (uint8_t*)kv->data, kr, vr, sm_s, (int)M,
                             (int)D, (int)bs, slots, (long)kv->stride[0], (long)kv->stride[2]);
        return HALO_EMIT(s, (kv_store_fp8ds_kernel<T, AL, HaloUnchained>), grid,
                         dim3(128), 0, (const T*)k->data, (const T*)v->data, (const void*)sm->data,
                         sm64, (uint8_t*)kv->data, kr, vr, sm_s, (int)M, (int)D, (int)bs, slots,
                         (long)kv->stride[0], (long)kv->stride[2]);
    };
    using AT = std::true_type;
    using AF = std::false_type;
    if (k->dtype == RAD_BF16) return al ? go(uint16_t{}, AT{}) : go(uint16_t{}, AF{});
    if (k->dtype == RAD_F16) return al ? go(_Float16{}, AT{}) : go(_Float16{}, AF{});
    return al ? go(float{}, AT{}) : go(float{}, AF{});
}
