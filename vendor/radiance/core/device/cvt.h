/* cvt.h -- the element conversions behind rad_memcpy_2d_cvt_async, one definition shared by the
 * host backend (host.cpp) and the card's copy kernel (aql_blit.hip), so the two round every element
 * the same, bit for bit.
 *
 * They are abi/rad_plugin.h's conversions (exact widening; RTNE narrowing that keeps subnormals and
 * quiets a NaN rather than round it into an infinity) with one difference: narrowing to f16
 * saturates a finite value at +-65504 instead of rounding it to infinity. A converting copy stores
 * state a later step reads back, and an infinity there would poison every step after it, where the
 * largest finite value is only the error that one element was already going to carry. Integer
 * arithmetic only, so no rounding or denormal mode of either processor enters.
 */
#pragma once
#include <stdint.h>
#include "rad_types.h"

#if defined(__HIPCC__) || defined(__CUDACC__)
#define RAD_CVT_FN __host__ __device__ static inline
#else
#define RAD_CVT_FN static inline
#endif

namespace rad_cvt {

/* The pairs a converting copy serves: f32 to bf16 or f16, and back. */
RAD_CVT_FN bool pair_ok(int dst_dtype, int src_dtype) {
    const bool narrow = dst_dtype == RAD_BF16 || dst_dtype == RAD_F16;
    const bool from_narrow = src_dtype == RAD_BF16 || src_dtype == RAD_F16;
    return (src_dtype == RAD_F32 && narrow) || (dst_dtype == RAD_F32 && from_narrow);
}

RAD_CVT_FN uint32_t bits(float f) { return __builtin_bit_cast(uint32_t, f); }
RAD_CVT_FN float    real(uint32_t u) { return __builtin_bit_cast(float, u); }

RAD_CVT_FN float bf16_to_f32(uint16_t h) { return real((uint32_t)h << 16); }

RAD_CVT_FN uint16_t f32_to_bf16(float f) {
    const uint32_t u = bits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

RAD_CVT_FN float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h >> 15) << 31;
    const uint32_t e = (uint32_t)(h >> 10) & 0x1fu;
    uint32_t m = (uint32_t)h & 0x3ffu;
    if (e == 0u) {
        if (m == 0u) return real(s);
        int sh = 0;                                   /* subnormal: renormalise into f32's range */
        while (!(m & 0x400u)) { m <<= 1; ++sh; }
        m &= 0x3ffu;
        return real(s | ((uint32_t)(127 - 15 - sh + 1) << 23) | (m << 13));
    }
    if (e == 0x1fu) return real(s | 0x7f800000u | (m << 13));
    return real(s | ((e - 15u + 127u) << 23) | (m << 13));
}

/* RTNE to f16; a finite value beyond the largest f16 is that value (0x7bff), an infinity stays one
 * and a NaN stays a (quiet) NaN. */
RAD_CVT_FN uint16_t f32_to_f16_sat(float f) {
    const uint32_t u = bits(f);
    const uint32_t s = (u >> 16) & 0x8000u;
    const uint32_t a = u & 0x7fffffffu;
    if (a >= 0x7f800000u)                                     /* inf or nan */
        return (uint16_t)(s | 0x7c00u | (a > 0x7f800000u ? ((a >> 13) & 0x3ffu) | 0x200u : 0u));
    if (a >= 0x477ff000u) return (uint16_t)(s | 0x7bffu);     /* rounds past 65504: saturate */
    if (a < 0x33000000u) return (uint16_t)s;                  /* below half the least subnormal */
    const int e = (int)(a >> 23) - 127;
    uint32_t m = a & 0x7fffffu;
    if (e < -14) {                                            /* subnormal half */
        const int sh = -14 - e + 13;
        m |= 0x800000u;
        const uint32_t lo = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        uint32_t q = m >> sh;
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return (uint16_t)(s | q);
    }
    uint32_t q = m >> 13, he = (uint32_t)(e + 15);
    const uint32_t lo = m & 0x1fffu;
    if (lo > 0x1000u || (lo == 0x1000u && (q & 1u))) ++q;
    if (q == 0x400u) { q = 0; ++he; }                         /* the rounding carried */
    return (uint16_t)(s | (he << 10) | q);
}

}  /* namespace rad_cvt */
