// SPDX-License-Identifier: Apache-2.0
// Recover the gfx12 logical operands on a gfx11/RDNA3.5 wave. Only the HIP
// path issues instructions. The same constexpr permutation below is tested
// over all 32 lanes, both ways, on CPU.
#pragma once
namespace hyv4 {
template<class T>
struct Vec8 { T x[8]; };
template<class T>
struct Vec16 { T x[16]; };

#ifdef __HIPCC__
#define HY_HD __host__ __device__ __forceinline__
#else
#define HY_HD inline
#endif

// Catch a pair of rows in the original (two runs of four) representation.
template<class V, class W>
HY_HD void gather(const V& lo, const V& hi, W& v) {
    for (int i=0; i<4; ++i) {
        v[i]=lo[i]; v[i+4]=hi[i]; v[i+8]=lo[i+4]; v[i+12]=hi[i+4];
    }
}
template<class V>
HY_HD V native_acc(V lo, V hi, int half) {
    V v{};
    for (int i=0; i<4; ++i) { v[i]=lo[2*i+half]; v[i+4]=hi[2*i+half]; }
    return v;
}
template<class V>
HY_HD V logical_acc(V lo, V hi, int half) {
    V v{};
    for (int i=0; i<4; ++i) { v[2*i]=lo[i+4*half]; v[2*i+1]=hi[i+4*half]; }
    return v;
}
#undef HY_HD
#ifdef __HIPCC__
#if defined(__HIP_DEVICE_COMPILE__) && (!defined(__gfx1151__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32))
#error libhy1151 supports gfx1151 wave32 only
#endif
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Short16 = short __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));
using U32x4 = unsigned __attribute__((ext_vector_type(4)));
template<class V>
__device__ __forceinline__ V other(V v) {
    static_assert(sizeof(V) == 16);
    U32x4 w=__builtin_bit_cast(U32x4, v);
#pragma unroll
    for (int i=0; i<4; ++i) w[i]=__shfl_xor(w[i],16,32);
    return __builtin_bit_cast(V, w);
}
template<class W, class V>
__device__ __forceinline__ W full(V in, int h) {
    W r;
    const auto peer=other(in);
    gather(h ? peer : in, h ? in : peer, r);
    return r;
}
template<class W, class V>
__device__ __forceinline__ Float8 step(V a, V b, Float8 c) {
    // All participating kernels use one-dimensional blocks. No divergent WMMA.
    const int h=(threadIdx.x&16)>>4;
    const auto af=full<W>(a,h), bf=full<W>(b,h);
    Float8 d{}, result{};
#pragma unroll
    for (int i=0; i<4; ++i) {
        const float local=c[2*i+h];
        const float remote=__shfl_xor(c[2*i+1-h],16,32);
        d[i]=h ? remote : local;
        d[i+4]=h ? local : remote;
    }
    if constexpr (__is_same(W,Short16))
        d=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af,bf,d);
    else
        d=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af,bf,d);
#pragma unroll
    for (int i=0; i<4; ++i) {
        const float local=d[i+4*h];
        const float remote=__shfl_xor(d[i+4*(1-h)],16,32);
        result[2*i]=h ? remote : local;
        result[2*i+1]=h ? local : remote;
    }
    return result;
}
#endif
} // namespace hyv4
