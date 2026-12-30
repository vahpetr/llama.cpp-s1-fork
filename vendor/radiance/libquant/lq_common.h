/* lq_common.h -- number conversions shared by every libquant quantiser.
 *
 * These are kept apart from rad_plugin.h's because they are the rules the containers in service
 * were quantised with, and reproducing those containers byte for byte needs the same rounding.
 * Where a rule here agrees with rad_plugin.h on every finite input, only the NaN result differs;
 * where they can disagree (the integer round is half away from zero, the fp4 encoder breaks ties
 * toward the even code) the function's comment says so. Each is a pure function of its input.
 */
#pragma once
#include "rad_plugin.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace lq {

/* bf16, round to nearest even; a NaN stays a NaN. */
inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu))
        return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/* f16, round to nearest even, subnormals kept, overflow to infinity. */
inline uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) return (uint16_t)(sign | 0x7C00u | (man ? 0x200u : 0u));
    if (exp >= 0x1F) return (uint16_t)(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man |= 0x800000u;
        const int shift = 14 - exp;
        const uint32_t v = man >> shift;
        const uint32_t rem = man & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        uint32_t out = v;
        if (rem > half || (rem == half && (v & 1u))) ++out;
        return (uint16_t)(sign | out);
    }
    uint32_t v = ((uint32_t)exp << 10) | (man >> 13);
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (v & 1u))) ++v;
    return (uint16_t)(sign | v);
}
inline float f16_to_f32(uint16_t h) { return rad_f16_to_f32(h); }

/* E4M3-fn: clamp at 448, round to nearest even on the 3-bit mantissa, real subnormals below 2^-6.
 * A NaN encodes as a signed zero: a weight is never NaN, and the only other source, a zero scale,
 * is never produced by the scale rules. */
inline uint8_t f32_to_e4m3(float f) {
    if (std::isnan(f)) {
        uint32_t bits;
        std::memcpy(&bits, &f, 4);
        return (uint8_t)((bits >> 24) & 0x80u);
    }
    return rad_f32_to_fp8e4m3(f);
}

/* FP4 e2m1 by nearest magnitude, ties to the even code. On this grid that is the smaller magnitude
 * except at 2.5, which goes to 2.0 (code 4) over 3.0 (code 5), as hardware round-to-nearest-even
 * does. Saturates large values and infinities to code 7 (+-6.0), and maps NaN to 0. */
inline uint8_t f32_to_e2m1(float v) {
    if (std::isnan(v)) return 0u;
    const uint8_t sign = (v < 0.0f) ? 0x8u : 0x0u;
    const float a = std::fabs(v);
    const uint8_t code = (uint8_t)((a > 0.25f) + (a >= 0.75f) + (a > 1.25f) +
                                   (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.0f));
    return (uint8_t)(sign | code);
}

/* `v` as a bf16, f16 or E4M3 value holds it, widened back; other dtypes pass it through. */
inline float round_to(uint32_t dt, float v) {
    switch (dt) {
        case RAD_BF16:   return bf16_to_f32(f32_to_bf16(v));
        case RAD_F16:    return f16_to_f32(f32_to_f16(v));
        case RAD_F8E4M3: return rad_fp8e4m3_to_f32(f32_to_e4m3(v));
        default:         return v;
    }
}

/* The smallest positive value of a float scale dtype whose f32 reciprocal stays finite (2^-126
 * for bf16/f32 so 1/tiny <= 2^126 < FLT_MAX); a scale below this floors here. */
inline float tiny_of(uint32_t dt) {
    switch (dt) {
        case RAD_F16:    return 0x1p-24f;
        case RAD_F8E4M3: return 0x1p-9f;
        case RAD_BF16:   return 0x1p-126f;
        default:         return 0x1p-126f;
    }
}

/* The largest finite magnitude a float scale dtype holds; an overflowing scale clamps here
 * instead of collapsing to infinity or tiny_of. */
inline float max_finite_of(uint32_t dt) {
    switch (dt) {
        case RAD_F16:    return 65504.0f;
        case RAD_F8E4M3: return 448.0f;
        case RAD_BF16:   return 0x1.fep127f;
        default:         return 0x1.fffffep127f;
    }
}

/* `v` rounded to a float scale dtype, never to zero, subnormal-overflowing reciprocal, or
 * non-finite: general-path scales are always finite and nonzero, clamping overflow to
 * max_finite_of and underflow/zero to tiny_of. */
inline float round_nz(uint32_t dt, float v) {
    if (std::isnan(v)) return tiny_of(dt);
    const float r = round_to(dt, v);
    if (!std::isfinite(r)) return std::copysign(max_finite_of(dt), v);
    if (std::fabs(r) < tiny_of(dt)) return std::copysign(tiny_of(dt), v == 0.0f ? 1.0f : v);
    return r;
}

/* Any small float grid by exhaustive nearest search over its non-negative magnitude codes, ties
 * to the even code. Used for fp6 and e5m2, where speed does not matter. Preserves sign on +0.0f
 * and saturates large finite/infinite magnitudes to +-fmax. */
inline uint32_t f32_to_small_float(float v, uint32_t dt) {
    if (std::isnan(v)) return 0u;
    const int bits = rad_dtype_bits(dt);
    const uint32_t half = 1u << (bits - 1);
    const uint32_t sign = std::signbit(v) ? half : 0u;
    const float a = std::fabs(v);
    uint32_t best = 0;
    float bd = -1.0f;
    uint32_t max_code = 0;
    float max_val = -1.0f;
    /* Eight bytes: rad_load_f32 handles dtypes up to 64 bits, and the compiler cannot see that
     * `dt` is small. */
    uint8_t buf[8] = {};
    for (uint32_t c = 0; c < half; ++c) {
        buf[0] = (uint8_t)c;
        const float x = rad_load_f32(buf, dt, 0);
        if (std::isnan(x) || std::isinf(x)) continue;
        if (x > max_val) { max_val = x; max_code = c; }
        const float d = std::fabs(x - a);
        if (bd < 0.0f || d < bd || (d == bd && (c & 1u) == 0)) { bd = d; best = c; }
    }
    if (max_val >= 0.0f && a >= max_val) return sign | max_code;
    return sign | best;
}

/* The integer round of every integer grid: half away from zero, by truncating v +- 0.5. The
 * containers in service were packed with it. lround should agree on every value an f32 product
 * reaches, but this is what is known to reproduce those containers byte for byte. Non-finite or
 * out-of-range inputs are clamped before converting to int so overflow/NaN cannot invoke UB or
 * overflow when a small zero point is added. */
inline int round_away(float v) {
    if (std::isnan(v)) return 0;
    if (v >= 1073741824.0f) return 1073741824;
    if (v <= -1073741824.0f) return -1073741824;
    return (int)(v < 0.0f ? v - 0.5f : v + 0.5f);
}

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* Unnormalised Sylvester Walsh-Hadamard transform in place, butterfly a+b low and a-b high: the
 * transform an "fwhtN" encoding names and libr4d's r4d_fwht_wave computes. */
template <class T>
inline void fwht_inplace(T* v, int64_t n) {
    for (int64_t h = 1; h < n; h <<= 1)
        for (int64_t i = 0; i < n; i += h << 1)
            for (int64_t j = i; j < i + h; ++j) {
                const T a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
}

}  /* namespace lq */
