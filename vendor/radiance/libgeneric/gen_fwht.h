/* gen_fwht.h -- portable 32-lane in-register fast Walsh-Hadamard transform for libgeneric.
 * Uses __shfl_xor(..., 32) so it works identically on wave32 (RDNA3/3.5/4) and wave64 (CDNA)
 * without chip-specific DPP instructions. */
#pragma once
#include <hip/hip_runtime.h>

template <int VPL, int MASK>
__device__ __forceinline__ void gen_fwht_xstage(float* v, int lane) {
    const unsigned int sm = (lane & MASK) ? 0x80000000u : 0u;
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        const float o = __shfl_xor(v[j], MASK, 32);
        v[j] = __int_as_float(__float_as_int(v[j]) ^ sm) + o;
    }
}

template <int HAD>
__device__ __forceinline__ void gen_fwht_wave(float* v, int lane) {
    constexpr int VPL = HAD / 32;
#pragma unroll
    for (int h = 1; h < VPL; h <<= 1) {
#pragma unroll
        for (int j = 0; j < VPL; ++j) {
            if ((j & h) == 0) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    gen_fwht_xstage<VPL, 1>(v, lane);
    gen_fwht_xstage<VPL, 2>(v, lane);
    gen_fwht_xstage<VPL, 4>(v, lane);
    gen_fwht_xstage<VPL, 8>(v, lane);
    gen_fwht_xstage<VPL, 16>(v, lane);
}
