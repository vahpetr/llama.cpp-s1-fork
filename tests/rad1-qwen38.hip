// [TAG_RAD1_CPU] Adapted from Radiance 9de96b5f, libhalo/halo_moe_iqr.hip,
// libhalo/halo_moe_gemv.hip and kernelcommon/rad_gpu_iqr_dec.h.
// Copyright 2026 Deadcode and the radiance contributors, Apache-2.0.
// Standalone gfx1151 specialization: preselected expert, one sorted row.
// No plugin, run discovery, route scan, unused token tiles or split classes.
#include "rad1-qwen38-hip.h"
#include <hip/hip_runtime.h>

namespace {

__device__ uint16_t bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Preserve donor reduction order. Only the compatibility control uses its
// biased float accumulation, which can add a residual on zero-input lanes.
template<int mask>
__device__ __forceinline__ float add_xor(float a) {
    return a + __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(a), 0x160 | mask, 15, 15, true));
}

template<bool donor_bias>
__global__ __launch_bounds__(128) void trellis(q38_args v) {
    const unsigned tile = blockIdx.x, above = tile%8 ? tile-1 : tile+7;
    const unsigned lane = threadIdx.x%32, wave = threadIdx.x/32;
    const auto * mad = reinterpret_cast<const uint32_t *>(v.w + 1280*2560/2 + 256);
    const auto * scales = reinterpret_cast<const float *>(v.s);
    const uint32_t a = mad[0], b = mad[1];
    float acc[16]{}, scale_sum = 0;
    // Exactly five K blocks per wave. Each lane decodes four columns.
    #pragma unroll 1
    for (unsigned kb = wave; kb < 20; kb += 4) {
        const unsigned off = kb*128 + 4*lane;
        const auto * cur = reinterpret_cast<const uint32_t *>(v.w) + 2*(tile*2560+off);
        const auto * prev = reinterpret_cast<const uint32_t *>(v.w) + 2*(above*2560+off);
        const int x = *reinterpret_cast<const int *>(v.a+off);
        const int bias = (donor_bias ? 0x4b400000 : 0) -
                         __builtin_amdgcn_sudot4(true, x, false, 0x7e7e7e7e, 0, false);
        const float sc = v.scale[kb] * scales[1280+kb];
        scale_sum += sc;
        #pragma unroll
        for (unsigned q = 0; q < 16; ++q) {
            int dot = bias;
            #pragma unroll
            for (unsigned e = 0; e < 4; ++e) {
                const unsigned lo = cur[2*e + q/8], hi = q < 8 ? cur[2*e+1] : prev[2*e];
                const unsigned state = __builtin_amdgcn_alignbit(hi, lo, 4*(q%8)) & 65535;
                const uint32_t h = (__umul24(state, a) + b) & 0x3f3f3f3f;
                const int act = __builtin_amdgcn_perm(0u, x, e*0x01010101u);
                dot = __builtin_amdgcn_sudot4(false, int(h), true, act, dot, false);
            }
            acc[15-q] = __builtin_fmaf(donor_bias ? __int_as_float(dot) : float(dot), sc, acc[15-q]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc[i] = add_xor<1>(donor_bias ? __builtin_fmaf(-12582912.f, scale_sum, acc[i]) : acc[i]);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] = add_xor<2>((lane & 1) ? acc[i+8] : acc[i]);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc[i] = add_xor<4>((lane & 2) ? acc[i+4] : acc[i]);
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        acc[i] = add_xor<8>((lane & 4) ? acc[i+2] : acc[i]);
    }
    const float z = (lane & 8) ? acc[1] : acc[0];
    const float total = z + __shfl_xor(z, 16, 32);
    __shared__ float partial[4][16];
    if (lane < 16) {
        partial[wave][lane] = total;
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        const unsigned row = tile*16 + ((lane&1)<<3) + ((lane&2)<<1) + ((lane&4)>>1) + ((lane&8)>>3);
        float sum = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            sum += partial[w][lane];
        }
        v.y[row] = bf16(sum * scales[row]);
    }
}

__device__ float scale(uint8_t v) {
    // Nonnegative finite E4M3 times 2^-13, divided by 8 for integer levels.
    const float f = __uint_as_float((104u << 23) + (unsigned(v) << 20));
    return v < 8 ? 2.f*f - 0x1p-22f : f;
}

__device__ __forceinline__ float w4_dot(unsigned code, int x) {
    // Magnitudes x8: 9, 26, 44, 64, 88, 112, 144, 176. Split by sign
    // because 144 and 176 fit unsigned bytes only. No level approximation.
    const unsigned mag = __builtin_amdgcn_perm(0xb0907058u, 0x402c1a09u, code & 0x07070707u);
    const unsigned sign = ((code >> 3) & 0x01010101u) * 255;
    const int pos = __builtin_amdgcn_sudot4(true, x, false, int(mag & ~sign), 0, false);
    const int neg = __builtin_amdgcn_sudot4(true, x, false, int(mag & sign), 0, false);
    // The full group has magnitude <= 64*176*127, exact in FP32.
    return float(pos - neg);
}

template<int M>
__device__ __forceinline__ float reduce_pair(float a, float b, unsigned lane) {
    const bool hi = lane & M;
    const int v = __float_as_int(hi ? a : b);
    return (hi ? b : a) + __int_as_float(__builtin_amdgcn_update_dpp(v, v, 0x160 | M, 15, 15, false));
}

__global__ __launch_bounds__(128) void w4nl(q38_args v) {
    // Share activation loads across four outputs, keeping the 64-wide scales separate.
    const unsigned lane = threadIdx.x%32, row0 = blockIdx.x*16 + threadIdx.x/32*4;
    const unsigned * codes = reinterpret_cast<const unsigned *>(v.w) + row0*80 + lane/2;
    const unsigned row = row0 + lane%4;
    float sum = 0;
    #pragma unroll
    for (unsigned k = 0; k < 5; ++k) {
        const int x = reinterpret_cast<const int *>(v.a)[k*32 + lane];
        float tile[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float dot = w4_dot(codes[r*80+k*16] >> (4*(lane%2)), x);
            tile[r] = add_xor<4>(add_xor<8>(dot));
        }
        const float even = reduce_pair<2>(tile[0], tile[2], lane);
        const float odd = reduce_pair<2>(tile[1], tile[3], lane);
        float d = reduce_pair<1>(even, odd, lane);
        d *= scale(v.s[row*10 + k*2 + lane/16]);
        const int i = __float_as_int(d);
        const int peer = __builtin_amdgcn_permlanex16(i, i, 0x76543210u, 0xfedcba98u, false, false);
        sum += (d + __int_as_float(peer)) * v.scale[k];
    }
    if (lane < 4) {
        v.y[row] = bf16(sum);
    }
}
} // namespace

void q38_gu(q38_args v) { trellis<false><<<80, 128>>>(v); }
void q38_gu_control(q38_args v) { trellis<true><<<80, 128>>>(v); }
void q38_dn(q38_args v) { w4nl<<<160, 128>>>(v); }
