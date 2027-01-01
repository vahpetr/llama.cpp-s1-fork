// [TAG_RAD1_MX4] SPDX-License-Identifier: Apache-2.0
// Mistral 5 Nano MXFP4 projection. Adapted from tests/rad1-mistral5-device.h
// and Radiance 9de96b5f libhalo/halo_moe_mxfp4.hip.
// Copyright 2026 Deadcode and the radiance contributors.
// Separate canonical planes, bounded expert banks, GGML-owned stream and scratch, no slot cache.
#if defined(GGML_USE_HIP)
#include "rad1-mx4.cuh"
#include "ggml-rad1.h"

namespace {

__global__ void quantize(const float * x, float * a, float * factors) {
    const int i = blockIdx.x*128 + threadIdx.x;
    const float v = x[i];
    float peak = fabsf(v);
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
        peak = fmaxf(peak, __shfl_xor(peak, h, 32));
    }
    const float scale = ggml_rad1::activation_scale(peak);
    if (!(i % 32)) {
        factors[i/32] = scale;
    }
    a[i] = ggml_rad1::activation(v, scale);
}

// Adapted from libhalo/halo_moe_mxfp4.hip mx_e2m1x8_to_f16x8 and
// mx_dot32_exact. Only the high byte of each FP16 value is nonzero.
// Keep the decoded E4M3 input in FP32. Every product with E2M1 is exact,
// so one FP32 FMA per nibble preserves the ordered scalar additions.
__device__ __forceinline__ float mx_dot8(float sum, const float * x, uint32_t word) {
    using half2 = _Float16 __attribute__((ext_vector_type(2)));
    const uint32_t even = __builtin_amdgcn_perm(0x46444240u,0x3e3c3800u,word & 0x07070707u) |
                          ((word & 0x08080808u)<<4);
    const uint32_t odd = __builtin_amdgcn_perm(0x46444240u,0x3e3c3800u,(word>>4) & 0x07070707u) |
                         (word & 0x80808080u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t h = __builtin_amdgcn_perm(odd,even,0x040c000cu+uint32_t(j)*0x01000100u);
        const auto w = __builtin_bit_cast(half2,h);
        sum = __fmaf_rn(x[2*j],float(w[0]),sum);
        sum = __fmaf_rn(x[2*j+1],float(w[1]),sum);
    }
    return sum;
}

__device__ __forceinline__ float rounded_bf16(float sum) {
    const uint32_t bits = __float_as_uint(sum);
    const uint32_t rounded = (bits & 0x7fffffffu) > 0x7f800000u ?
                             bits | 0x00400000u : bits + 0x7fffu + ((bits >> 16) & 1u);
    return __uint_as_float(rounded & 0xffff0000u);
}

// A lane decodes one consecutive group of 32 values. Keep the final FP32
// fold in logical group order instead of changing it to a tree reduction.
template<int groups>
__device__ __forceinline__ void project_tile(const uint4 * codes, const uint8_t * scales, const float * a,
                                             const float * factors, float * out, int plane) {
    __shared__ float terms[16][groups+1];
    const int tid = threadIdx.x;
    const int row = tid/8, first = blockIdx.x*16;
    const int r = blockIdx.z*gridDim.y + blockIdx.y;
    const int base = (groups == 24 ? blockIdx.y : r)*groups;
    for (int b = tid%8; b < groups; b += 8) {
        const int at = (plane*gridDim.x*16+first+row)*groups+b;
        const uint4 c = codes[at];
        const float * v = a + 32*(base+b);
        float dot = mx_dot8(0, v, c.x);
        dot = mx_dot8(dot, v+8, c.y);
        dot = mx_dot8(dot, v+16, c.z);
        dot = mx_dot8(dot, v+24, c.w);
        terms[row][b] = (dot * factors[base+b]) * ggml_rad1::weight_scale(scales[at]);
    }
    __syncthreads();
    if (tid < 16) {
        float sum = 0;
#pragma unroll 8
        for (int b = 0; b < groups; ++b) {
            sum += terms[tid][b];
        }
        out[r*gridDim.x*16+first+tid] = rounded_bf16(sum);
    }
}

// The flat version keeps the single-expert specialization. The routed
// version loads one logical ID and resident index per uniform block.
template<int groups>
__global__ void project(const uint4 * codes, const uint8_t * scales, const float * a,
                        const float * factors, float * out) {
    project_tile<groups>(codes, scales, a, factors, out, 0);
}

template<int groups>
__global__ void indexed_project(const uint4 * codes, const uint8_t * scales, const float * a, const float * factors,
                                float * out, const float * ids, const int32_t * mapping, int count) {
    const int plane = ggml_rad1::resident(ids[blockIdx.y*10+blockIdx.z], mapping, count);
    if (plane < 0) {
        if (threadIdx.x < 16) {
            const int base = (blockIdx.z*gridDim.y+blockIdx.y)*gridDim.x;
            out[(base+blockIdx.x)*16+threadIdx.x] = __uint_as_float(0x7fc00000u);
        }
        return;
    }
    project_tile<groups>(codes, scales, a, factors, out, plane);
}

// [TAG_RAD1_M5_ROUTE] Adapted from Radiance 9de96b5f
// libhalo/halo_router_sigmoid_gemm.hip's small-B wave32 dot and
// tests/rad1-mistral5-device.h's tie-stable selection. Adjacent pairs of
// gate rows share BF16x8 shortcut loads, no intermediate BF16 logit cast.
__device__ __forceinline__ float dot8(float acc, uint4 x, uint4 w) {
    const uint32_t a[4] = {x.x, x.y, x.z, x.w};
    const uint32_t b[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc = __fmaf_rn(__uint_as_float(a[i]<<16), __uint_as_float(b[i]<<16), acc);
        acc = __fmaf_rn(__uint_as_float(a[i]&0xffff0000u), __uint_as_float(b[i]&0xffff0000u), acc);
    }
    return acc;
}

__global__ void route_dot(const uint4 * shortcut, const uint4 * gate, float * logits) {
    const int lane = threadIdx.x % 32;
    const int first = blockIdx.x*16 + threadIdx.x/32*2;
    constexpr int stride = 3072/8;
    float a = 0.f, b = 0.f;
#pragma unroll 2
    for (int j = lane; j < stride; j += 32) {
        const auto x = shortcut[blockIdx.y*stride+j];
        a = dot8(a, x, gate[first*stride+j]);
        b = dot8(b, x, gate[(first+1)*stride+j]);
    }
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
        a += __shfl_xor(a, h, 32);
        b += __shfl_xor(b, h, 32);
    }
    if (!lane) {
        logits[blockIdx.y*512+first] = a;
        logits[blockIdx.y*512+first+1] = b;
    }
}

__global__ void route_select(const float * logits, const float * correction, float * ids, float * weights) {
    __shared__ float score[512], rank[512];
    __shared__ unsigned fault;
    const int j = threadIdx.x, b = blockIdx.x;
    if (!j) {
        fault = 0;
    }
    const float dot = logits[512*b+j];
    score[j] = float(1.0 / double(1.0f + float(exp(-double(dot)))));
    rank[j] = score[j] + correction[j];
    __syncthreads();
    if ((__float_as_uint(rank[j])&0x7fffffffu) >= 0x7f800000u ||
        (__float_as_uint(dot)&0x7fffffffu) >= 0x7f800000u) {
        atomicOr(&fault, 1u);
    }
    __syncthreads();
    if (j >= 32) {
        return;
    }
    if (fault) {
        if (j < 10) {
            ids[b*10+j] = -1.f;
            weights[b*10+j] = __uint_as_float(0x7fc00000u);
        }
        return;
    }
    float local[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        local[k] = rank[32*k+j];
    }
    float sum = 0;
    for (int t = 0; t < 10; ++t) {
        int best = j;
        float value = local[0];
#pragma unroll
        for (int k = 1; k < 16; ++k) {
            if (local[k] > value) {
                best = 32*k+j;
                value = local[k];
            }
        }
#pragma unroll
        for (int step = 16; step; step >>= 1) {
            const int id = __shfl_xor(best, step, 32);
            const float v = __shfl_xor(value, step, 32);
            if (v > value || (v == value && id < best)) {
                best = id;
                value = v;
            }
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (best == 32*k+j) {
                local[k] = -INFINITY;
            }
        }
        if (!j) {
            ids[b*10+t] = float(best);
            sum += score[best];
        }
    }
    if (!j) {
        const float gain = float(double(3.16f) / double(sum + 1e-20f));
        for (int t = 0; t < 10; ++t) {
            weights[b*10+t] = score[int(ids[b*10+t])] * gain;
        }
    }
}

// [TAG_RAD1_M5_GATHER] Adapted from Radiance 9de96b5f libhalo/halo_moe_gather.h.
// The selected expert tensors already follow slot order. Pass the pointers
// directly as kernel arguments. No sort, staging allocation or stream sync.
template<int slots> struct selected_rows {
    const float * down[slots];
};

template<int slots>
__global__ void gather_m5(selected_rows<slots> rows, const float * weights,
                          const float * partial, float * result) {
    const int b = blockIdx.y;
    const int i = b*768 + blockIdx.x*128 + threadIdx.x;
    constexpr int first = slots == 8 ? 0 : 8;
    float acc = first ? partial[i] : 0.0f;
#pragma unroll
    for (int j = 0; j < slots; ++j) {
        acc = __fmaf_rn(weights[b*10 + first + j], rows.down[j][i], acc);
    }
    result[i] = first ? rounded_bf16(acc) : acc;
}

} // namespace

bool ggml_hip_rad1_mx4_supported(int device, const ggml_tensor * op) {
    const auto & dev = ggml_cuda_info().devices[device];
    return dev.cc == GGML_CUDA_CC_OFFSET_AMD + 0x1151 && dev.warp_size == 32 &&
           (ggml_rad1_mx4_valid(op) || ggml_rad1_mx4_id_valid(op));
}

bool ggml_hip_rad1_m5_route_supported(int device, const ggml_tensor * op) {
    const auto & dev = ggml_cuda_info().devices[device];
    return dev.cc == GGML_CUDA_CC_OFFSET_AMD + 0x1151 && dev.warp_size == 32 && ggml_rad1_m5_route_valid(op);
}

void ggml_hip_rad1_m5_route(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_hip_rad1_m5_route_supported(ctx.device, dst));
    const auto * shortcut = static_cast<const uint4 *>(dst->src[0]->data);
    const auto * gate = static_cast<const uint4 *>(dst->src[1]->data);
    const auto * bias = static_cast<const float *>(dst->src[2]->data);
    const int batch = int(dst->src[0]->ne[1]);
    auto * weights = static_cast<float *>(dst->data);
    auto * ids = weights + 10*batch;
    auto * logits = ids + 10*batch;
    route_dot<<<dim3(32, batch), 256, 0, ctx.stream()>>>(shortcut, gate, logits);
    route_select<<<batch, 512, 0, ctx.stream()>>>(logits, bias, ids, weights);
}

bool ggml_hip_rad1_m5_gather_supported(int device, const ggml_tensor * op) {
    const auto & dev = ggml_cuda_info().devices[device];
    return dev.cc == GGML_CUDA_CC_OFFSET_AMD + 0x1151 && dev.warp_size == 32 && ggml_rad1_m5_gather_valid(op);
}

void ggml_hip_rad1_m5_gather(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_hip_rad1_m5_gather_supported(ctx.device, dst));
    const auto * weights = static_cast<const float *>(dst->src[0]->data);
    auto * y = static_cast<float *>(dst->data);
    const dim3 grid(768/128, dst->ne[1]);
    if (dst->op_params[0] == 0) {
        selected_rows<8> rows;
        for (int j = 0; j < 8; ++j) {
            rows.down[j] = static_cast<const float *>(dst->src[j+1]->data);
        }
        gather_m5<8><<<grid, 128, 0, ctx.stream()>>>(rows, weights, nullptr, y);
    } else {
        selected_rows<2> rows = {{static_cast<const float *>(dst->src[1]->data),
                                  static_cast<const float *>(dst->src[2]->data)}};
        const auto * partial = static_cast<const float *>(dst->src[3]->data);
        gather_m5<2><<<grid, 128, 0, ctx.stream()>>>(rows, weights, partial, y);
    }
}

void ggml_hip_rad1_mx4_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_hip_rad1_mx4_supported(ctx.device, dst));
    const auto * codes = static_cast<const uint4 *>(dst->src[0]->data);
    const auto * scales = static_cast<const uint8_t *>(dst->src[1]->data);
    const auto * x = static_cast<const float *>(dst->src[2]->data);
    auto * y = static_cast<float *>(dst->data);
    const int count = int(ggml_nelements(dst->src[2]));
    ggml_cuda_pool_alloc<float> scratch(ctx.pool(), count + count/32);
    float * a = scratch.get();
    float * factors = a + count;
    quantize<<<count/128, 128, 0, ctx.stream()>>>(x, a, factors);
    const dim3 grid(dst->ne[0]/16, dst->ne[1], dst->ne[2]);
    if (dst->op == GGML_OP_RAD1_MX4_MUL_MAT_ID) {
        const auto * ids = static_cast<const float *>(dst->src[3]->data);
        const auto * mapping = static_cast<const int32_t *>(dst->src[4]->data);
        const int n = int(dst->src[0]->ne[2]);
        if (dst->src[2]->ne[0] == 768) {
            indexed_project<24><<<grid, 128, 0, ctx.stream()>>>(codes, scales, a, factors, y, ids, mapping, n);
        } else {
            indexed_project<128><<<grid, 128, 0, ctx.stream()>>>(codes, scales, a, factors, y, ids, mapping, n);
        }
    } else if (dst->src[2]->ne[0] == 768) {
        project<24><<<grid, 128, 0, ctx.stream()>>>(codes, scales, a, factors, y);
    } else {
        project<128><<<grid, 128, 0, ctx.stream()>>>(codes, scales, a, factors, y);
    }
}
#endif
