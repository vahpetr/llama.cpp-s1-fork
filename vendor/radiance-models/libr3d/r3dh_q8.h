// r3dh_q8.h -- the 8-bit activation codes the trunk GEMMs read, written by every quantising producer:
// E4M3 for the fp8a8 GEMMs, int8 for their int8 twins (gemm_i8a8_*). One scale per (row, 128
// columns); only the largest code and the conversion differ.
//
// E4M3: scale `amax * (1 / 448)`, clamp to +-448, two packed conversions. The clamp is required:
// v_cvt_pk_fp8_f32 returns NaN for out-of-range input instead of saturating, and
// `amax * (1 / scale)` can land an ulp above 448.
//
// Int8: as quant_act_i8g (r3dh_quant_act_fp8.hip), scale `amax * (1 / 127)` and round-to-nearest-
// even into -127..127, so a fused producer writes the same codes as the standalone quantiser.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include "r3dh_fp8_wmma.h"   // r3dh_fp8::cvt_pk_fp8_f32 (no fp8-conversion-insts on gfx1151)

template <bool I8>
__device__ __forceinline__ constexpr float q8_top() {
    return I8 ? 127.0f : 448.0f;
}

// Four values times `inv` (the reciprocal of the scale), as four codes in one dword, value 0 in
// the low byte.
template <bool I8>
__device__ __forceinline__ uint32_t q8_pack4(float a, float b, float c, float d, float inv) {
    if constexpr (I8) {
        const int ia = (int)rintf(fminf(fmaxf(a * inv, -127.0f), 127.0f));
        const int ib = (int)rintf(fminf(fmaxf(b * inv, -127.0f), 127.0f));
        const int ic = (int)rintf(fminf(fmaxf(c * inv, -127.0f), 127.0f));
        const int id = (int)rintf(fminf(fmaxf(d * inv, -127.0f), 127.0f));
        return ((uint32_t)ia & 0xFFu) | (((uint32_t)ib & 0xFFu) << 8) |
               (((uint32_t)ic & 0xFFu) << 16) | (((uint32_t)id & 0xFFu) << 24);
    } else {
        int pk = 0;
        pk = r3dh_fp8::cvt_pk_fp8_f32(fminf(fmaxf(a * inv, -448.0f), 448.0f),
                                       fminf(fmaxf(b * inv, -448.0f), 448.0f), pk, false);
        pk = r3dh_fp8::cvt_pk_fp8_f32(fminf(fmaxf(c * inv, -448.0f), 448.0f),
                                       fminf(fmaxf(d * inv, -448.0f), 448.0f), pk, true);
        return (uint32_t)pk;
    }
}

// q8_row_i8g and q8_row_had_i8g, from libhalo/halo_q8.h where libr3d's earlier port of this header
// dropped them (nothing then used a whole staged row). The int8 codes of a bf16 row staged in LDS,
// as quant_act_i8g writes them: a wave takes a 128-column group and a lane four consecutive columns;
// the absmax is a max, which any partition gives, and the scale (1 for an all-zero group), rounding
// and clamp are that form's. Codes row-major into `q`, the n / 128 scales into `s`. The caller
// publishes `row` behind a barrier first. The lane exchanges are __shfl_xor rather than libhalo's
// halo_fwht_wave / halo_wave_max DPP, because both sit inside this loop; r3dh_fwht.h documents the
// butterflies as bit-identical to its r3dh_fwht_wave.
__device__ __forceinline__ void q8_row_fwht128(float* v, int lane) {
#pragma unroll
    for (int h = 1; h < 4; h <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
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
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor(v[j], mask, 32);
            v[j] = __int_as_float(__float_as_uint(v[j]) ^ sm) + o;
        }
    }
}

__device__ __forceinline__ float q8_wave_max_shfl(float v) {
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) v = fmaxf(v, __shfl_xor(v, d, 32));
    return v;
}

template <uint32_t THR>
__device__ __forceinline__ void q8_row_i8g(const uint16_t* row, signed char* __restrict__ q,
                                           float* __restrict__ s, uint32_t n) {
    const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5;
    for (uint32_t kb = wave; kb < n / 128u; kb += THR / 32u) {
        const uint32_t c0 = kb * 128u + lane * 4u;
        float v[4];
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = __uint_as_float((uint32_t)row[c0 + j] << 16);
            m = fmaxf(m, fabsf(v[j]));
        }
        m = q8_wave_max_shfl(m);
        const float sc = m > 0.0f ? m * (1.0f / q8_top<true>()) : 1.0f;
        if (lane == 0) s[kb] = sc;
        *(uint32_t*)(q + c0) = q8_pack4<true>(v[0], v[1], v[2], v[3], 1.0f / sc);
    }
}

// q8_row_i8g with the 128-wide Hadamard between the staged values and the absmax: the codes
// had_quant_act_i8g writes over the same bf16 row, for a producer whose row crossed threads on the
// way (norm_add_norm_route_i8g). The caller publishes `row` behind a barrier first.
template <uint32_t THR>
__device__ __forceinline__ void q8_row_had_i8g(const uint16_t* row, signed char* __restrict__ q,
                                               float* __restrict__ s, uint32_t n) {
    const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5;
    for (uint32_t kb = wave; kb < n / 128u; kb += THR / 32u) {
        const uint32_t c0 = kb * 128u + lane * 4u;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __uint_as_float((uint32_t)row[c0 + j] << 16);
        q8_row_fwht128(v, (int)lane);
        float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        m = q8_wave_max_shfl(m);
        const float sc = m > 0.0f ? m * (1.0f / q8_top<true>()) : 1.0f;
        if (lane == 0) s[kb] = sc;
        *(uint32_t*)(q + c0) = q8_pack4<true>(v[0], v[1], v[2], v[3], 1.0f / sc);
    }
}
