// r4d_bias_epi.h -- gemm_nt_bias's store, shared by its kernels (r4d_vit_bf16.hip's tiled forms,
// r4d_gemm_bf16_nt_m64.hip's skinny form): C = res + act(A @ W^T + bias) with libref's three
// RNE roundings (ref_gemm.cpp): the biased product, the activation, the residual. Two kernels whose
// f32 sums agree store the same bits.
#pragma once
#include "r4d_common.h"

namespace r4d_bias {

__device__ __forceinline__ float gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));
}
__device__ __forceinline__ float gelu_tanh(float x) {
    const float k0 = 0.7978845608028654f, k1 = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(k0 * (x + k1 * x * x * x)));
}

// ACT: 0 none, 1 exact GELU, 2 tanh GELU, 3 leaky ReLU (0.2), 4 Mish, 5 sigmoid,
// 6 leaky ReLU (0.01). `r` is read only when RES.
template <int ACT>
__device__ __forceinline__ float act(float x) {
    if constexpr (ACT == 1) return gelu_erf(x);
    if constexpr (ACT == 2) return gelu_tanh(x);
    if constexpr (ACT == 3) return x < 0.0f ? __fmul_rn(0.2f, x) : x;
    if constexpr (ACT == 4) return x * tanhf(x > 20.0f ? x : log1pf(expf(x)));
    if constexpr (ACT == 5) return 1.0f / (1.0f + expf(-x));
    if constexpr (ACT == 6) return x < 0.0f ? __fmul_rn(0.01f, x) : x;
    return x;
}

template <int ACT, bool RES>
__device__ __forceinline__ unsigned short finish(float acc, float bv, unsigned short r) {
    unsigned short t = f32_to_bf16(acc + bv);
    if constexpr (ACT != 0) t = f32_to_bf16(act<ACT>(bf16_to_f32(t)));
    if constexpr (RES) t = f32_to_bf16(bf16_to_f32(r) + bf16_to_f32(t));
    return t;
}

// The bias at column n, bf16 or f32 (BF32).
template <bool BF32>
__device__ __forceinline__ float bias_at(const void* p, uint32_t n) {
    return BF32 ? ((const float*)p)[n] : bf16_to_f32(((const unsigned short*)p)[n]);
}

}  // namespace r4d_bias
