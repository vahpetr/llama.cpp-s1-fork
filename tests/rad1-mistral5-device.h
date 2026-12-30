// [TAG_RAD1_GPU] DIAG 0615. SPDX-License-Identifier: Apache-2.0
// Adapted from Radiance 9de96b5faed138c869a36611e8f269d229454c4c,
// Copyright 2026 Deadcode and the radiance contributors.
// libhalo/{halo_q8.h,halo_gemm_fp8a8.hip,halo_moe_mxfp4.hip,halo_gdp.hip,
// halo_attn_mqa_sparse_h256.hip}, libref/{ref_gdp,ref_sdsa,ref_wres}.cpp
// and kernelcommon/rad_gpu_fwht_gfx11.h. Changes for one-token Mistral
// Nano: raw RAD1 planes, no ABI dispatcher, ordered CPU-compatible folds,
// canonical recurrent and KV state and direct top-10 expert addressing.
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

namespace m5gpu {

constexpr int width = 3072, wide = 3*width, channels = 16896;
constexpr int top = 10, experts = 512, heads = 24;
constexpr int hidden = 4096, latent = 768, max_steps = 2048;
constexpr int mx_codes = hidden*latent/2, mx_scales = hidden*latent/32;
constexpr int mx_bytes = mx_codes+mx_scales, pair_bytes = mx_bytes*2;

struct kv_row {
    uint8_t q[512];
    float scale[4];
};
struct index_row {
    uint8_t q[128];
    float scale;
};
static_assert(sizeof(kv_row) == 528 && sizeof(index_row) == 132);
struct recurrent {
    float state[heads*64*128], history[channels*3];
};
struct route {
    int32_t id[top];
    float weight[top];
};

__device__ inline float bf(float x) {
    const auto b = __float_as_uint(x);
    return __uint_as_float(((b & 0x7fffffffu) > 0x7f800000u ?
        b | 0x00400000u : b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u);
}

__device__ inline float read(const uint16_t * p, int i) {
    return __uint_as_float(uint32_t(p[i]) << 16);
}

// These folds are compared to strict host arithmetic. Avoid gfx11's
// approximate reciprocal and rsqrt at FP32 rounding boundaries.
__device__ inline float divide(float a, float b) {
    return float(double(a)/double(b));
}
__device__ inline float root(float x) {
    return float(sqrt(double(x)));
}
__device__ inline float sigmoid(float x) {
    return divide(1.0f,1.0f+float(exp(-double(x))));
}
__device__ inline float softplus(float x) {
    if (x > 20.0f) {
        return x;
    }
    const float e = float(exp(-fabs(double(x))));
    return fmaxf(x,0.0f)+float(log1p(double(e)));
}

__global__ void embed(const uint16_t * x, float * dst) {
    const int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (j < wide) {
        dst[j] = read(x,j%width);
    }
}

// Read three residuals when logits is set. Otherwise normalize x directly.
// The sequential mean and sum of squares reproduce the reference order.
__global__ void normalize(const float * x, float * y, int n, const uint16_t * gain,
                          const uint16_t * bias, const uint16_t * logits) {
    __shared__ float a[width], mean, inv;
    const int tid = threadIdx.x;
    for (int j = tid; j < n; j += blockDim.x) {
        if (logits) {
            float v = 0;
            for (int k = 0; k < 3; ++k) {
                v += x[k*width+j]*bf(sigmoid(read(logits,k)));
            }
            a[j] = bf(v);
        } else {
            a[j] = x[j];
        }
    }
    __syncthreads();
    if (tid == 0) {
        float m = 0;
        if (bias) {
            for (int j = 0; j < n; ++j) {
                m += a[j];
            }
            m = divide(m,float(n));
        }
        mean = m;
        float ss = 0;
#pragma unroll 8
        for (int j = 0; j < n; ++j) {
            const float v = a[j]-m;
            ss += v*v;
        }
        inv = divide(1.0f,root(divide(ss,float(n))+(bias ? 1e-6f : 1e-5f)));
    }
    __syncthreads();
    for (int j = tid; j < n; j += blockDim.x) {
        const float v = (a[j]-mean)*inv*read(gain,j);
        y[j] = bf(bias ? v+read(bias,j) : v);
    }
}

__global__ void residual(float * s, const float * x, const float * arm,
                         const uint16_t * g, const uint16_t * r, unsigned * fault) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < wide) {
        const int j = i%width, k = i/width;
        const float gain = bf(2.0f*sigmoid(read(g,k)));
        const float keep = bf(1.0f-0.1f*sigmoid(-read(r,k)));
        const float y = arm ? bf(arm[j]+x[j]) : x[j];
        s[i] = bf(bf(s[i]*keep)+gain*y);
        if (!isfinite(s[i])) {
            atomicOr(fault,32u);
        }
    }
}

__global__ void activation(float * y, const float * table, int n) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < n) {
        y[i] = table[__float_as_uint(y[i]) >> 16];
    }
}

__global__ void plain(const float * x, const uint16_t * w, float * y, int n, bool router) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < n) {
        float v = 0;
#pragma unroll 8
        for (int j = 0; j < width; ++j) {
            v += x[j]*read(w,i*width+j);
        }
        y[i] = router ? v : bf(v);
    }
}

// 0612 wave32 FWHT. Geometry includes 6 groups at K=768.
__global__ void rotate(const float * x, int8_t * q, float * scales, unsigned * fault) {
    const int lane = threadIdx.x, b = blockIdx.x, pos = b*128+4*lane;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = x[pos+j];
    }
#pragma unroll
    for (int h = 1; h < 4; h *= 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (!(j & h)) {
                const float a = v[j], c = v[j+h];
                v[j] = a+c;
                v[j+h] = a-c;
            }
        }
    }
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float z = __shfl_xor(v[j],h,32);
            v[j] = lane & h ? z-v[j] : z+v[j];
        }
    }
    float peak = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (!isfinite(v[j])) {
            atomicOr(fault,1u);
            v[j] = 0;
        }
        peak = fmaxf(peak,fabsf(v[j]));
    }
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
        peak = fmaxf(peak,__shfl_xor(peak,h,32));
    }
    float scale = peak > 0 ? peak*(1.0f/127.0f) : 1.0f;
    float inv = divide(1.0f,scale);
    if (!isfinite(inv)) {
        inv = 0;
        scale = 1;
    }
    if (!lane) {
        scales[b] = scale;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        q[pos+j] = int8_t(rintf(fminf(127.0f,fmaxf(-127.0f,v[j]*inv))));
    }
}

using i4 = int __attribute__((ext_vector_type(4)));

// Four adjacent rows per wave. Each eight-lane team reads exactly one
// 128-byte group. Only the integer dot is reduced in parallel.
__global__ void affine(const int8_t * q, const float * scale, const uint8_t * w,
                       const uint16_t * sw, float * y, int groups) {
    const int row = blockIdx.x*16+threadIdx.x/8;
    const int lane = threadIdx.x%8;
    float sum = 0;
    for (int b = 0; b < groups; ++b) {
        const auto x = reinterpret_cast<const i4 *>(q)[b*8+lane];
        const auto c = reinterpret_cast<const i4 *>(w)[(row*groups+b)*8+lane];
        int dot = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            dot = __builtin_amdgcn_sudot4(true,c[j],true,x[j],dot,false);
        }
#pragma unroll
        for (int d = 1; d < 8; d *= 2) {
            dot += __shfl_xor(dot,d,8);
        }
        sum += (float(dot)*scale[b])*read(sw,row*groups+b);
    }
    if (!lane) {
        y[row] = bf(sum);
    }
}

// [TAG_RAD1_GPU_TUNE] 0616. Adapt 0612 decode<1> and Radiance's
// halo_gemm_fp8a8.hip i8v body for the 4096-byte stride and its multiples.
// One workgroup reads a complete 16-row tile before replacing it in place.
// Layout [tile, group, 8 fragments, 16 rows, 16 bytes], scales [tile, group, row].
template<int groups>
__global__ __launch_bounds__(512) void pack_affine(i4 * w, uint16_t * sw) {
    static_assert(groups == 32 || groups == 96, "unsupported packed K");
    const int tid = threadIdx.x;
    constexpr int words = groups*8;
    w += blockIdx.x*16*words;
    sw += blockIdx.x*16*groups;
    i4 code[groups/4];
    uint16_t scale[groups/32];
#pragma unroll
    for (int j = 0; j < groups/4; ++j) {
        code[j] = w[tid+j*512];
    }
#pragma unroll
    for (int j = 0; j < groups/32; ++j) {
        scale[j] = sw[tid+j*512];
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < groups/4; ++j) {
        const int at = tid+j*512;
        w[at%words*16+at/words] = code[j];
    }
#pragma unroll
    for (int j = 0; j < groups/32; ++j) {
        const int at = tid+j*512;
        sw[at%groups*16+at/groups] = scale[j];
    }
}

// Two waves per tile. Rotate group issue order to spread weight reads
// across channels, then fold every scaled dot in the original CPU order.
template<int groups>
__global__ void packed_affine(const i4 * __restrict__ q, const float * sx,
                              const i4 * __restrict__ w, const uint16_t * sw, float * out) {
    constexpr int half = groups/2;
    __shared__ i4 act[groups*8];
    __shared__ float terms[groups][32];
    const int tid = threadIdx.x, tile = blockIdx.x*2+tid/64;
    const int c = tid%16, part = tid/16%2, split = tid/32%2;
    const int rot = tile%half;
    struct slot {
        i4 wb[4];
        float ws, as;
        int b;
    };
    auto fetch = [&](slot & v, int g) {
        const int b = split*half+(g+rot < half ? g+rot : g+rot-half);
        v.b = b;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v.wb[j] = w[((tile*groups+b)*8+2*j+part)*16+c];
        }
        v.ws = read(sw,(tile*groups+b)*16+c);
        v.as = sx[b];
    };
    i4 a[groups/16];
#pragma unroll
    for (int j = 0; j < groups/16; ++j) {
        a[j] = q[tid+128*j];
    }
    slot ring[2];
    fetch(ring[0],0);
    fetch(ring[1],1);
#pragma unroll
    for (int j = 0; j < groups/16; ++j) {
        act[tid+128*j] = a[j];
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#pragma unroll 2
    for (int g = 0; g < half; ++g) {
        slot & v = ring[g%2];
        int dot = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const i4 x = act[v.b*8+2*j+part];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot = __builtin_amdgcn_sudot4(true,v.wb[j][i],true,x[i],dot,false);
            }
        }
        const int sum = dot+__shfl_xor(dot,16,32);
        if (!part) {
            terms[v.b][tid/64*16+c] = (float(sum)*v.as)*v.ws;
        }
        if (g+2 < half) {
            fetch(v,g+2);
        }
    }
    __syncthreads();
    if (tid < 32) {
        float sum = 0;
#pragma unroll 8
        for (int b = 0; b < groups; ++b) {
            sum += terms[b][tid];
        }
        out[blockIdx.x*32+tid] = bf(sum);
    }
}

// E4M3FN bytes and UE8M0 powers reproduce the 0614 and libref round-to-even
// path. The scale of a zero group is different for KV and expert inputs.
__device__ inline uint8_t e4(float x) {
    const uint32_t b = __float_as_uint(x), a = b & 0x7fffffffu;
    const int sign = int(b >> 24) & 128;
    if (a >= 0x43e00000u) {
        return uint8_t(sign | 126);
    }
    const int exp = int(a >> 23)-127;
    if (exp < -10) {
        return uint8_t(sign);
    }
    const int shift = 20 + max(0,-6-exp);
    const uint32_t m = (a & 0x7fffffu) | (exp < -6 ? 0x800000u : 0u);
    const uint32_t r = (m+((1u << (shift-1))-1u)+((m >> shift) & 1u)) >> shift;
    return uint8_t(sign | (max(0,exp+7)*8 + int(r)));
}

__device__ inline float decode(uint8_t q) {
    const int e = (q >> 3) & 15;
    const float x = __uint_as_float(uint32_t(e ? e+120 : 121)<<23) *
                    (float(q & 7)*0.125f+(e ? 1.0f : 0.0f));
    return q & 128 ? -x : x;
}

template<bool mx>
__device__ inline float fp8_scale(float peak) {
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
        peak = fmaxf(peak,__shfl_xor(peak,h,32));
    }
    const float raw = mx ? peak*(1.0f/448.0f) : divide(peak,448.0f);
    uint32_t b = (__float_as_uint(raw)+0x7fffffu) & 0x7f800000u;
    if (mx) {
        b = peak > 0 ? min(0x7f000000u,max(0x00800000u,b)) : 0x3f800000u;
    }
    return __uint_as_float(b);
}

__global__ void mx_quant(const float * x, float * a, float * scales, unsigned * fault) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    const float v = x[i];
    if (!isfinite(v)) {
        atomicOr(fault,2u);
    }
    const float s = fp8_scale<true>(fabsf(v));
    if (!(i%32)) {
        scales[i/32] = s;
    }
    a[i] = decode(e4(v*divide(1.0f,s)));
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

// Decode grouped experts directly from canonical E2M1 bytes. Each lane
// consumes one 16-byte group. LDS separates parallel group evaluation
// from the ordered FP32 fold. One launch covers all ten selected experts.
template<bool down>
__global__ void mx_project(const float * a, const float * scale, const uint8_t * base,
                           const int32_t * slots, float * out, unsigned * fault) {
    constexpr int groups = (down ? hidden : latent)/32;
    constexpr int n = down ? latent : hidden;
    __shared__ float terms[16][groups+1];
    const int rank = blockIdx.y, tid = threadIdx.x;
    const int row = tid/8, first = blockIdx.x*16;
    const auto * w = base+size_t(slots[rank])*pair_bytes+(down ? mx_bytes : 0);
    const auto * sw = w+mx_codes;
    if (down) {
        a += rank*hidden;
        scale += rank*groups;
    }
    for (int b = tid%8; b < groups; b += 8) {
        const int at = (first+row)*groups+b;
        const auto c = reinterpret_cast<const i4 *>(w)[at];
        const uint8_t e = sw[at];
        if (e == 255) {
            atomicOr(fault,4u);
        }
        const float ws = __uint_as_float(e ? uint32_t(e)<<23 : 0x00400000u);
        float sub = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sub = mx_dot8(sub,a+32*b+8*j,uint32_t(c[j]));
        }
        terms[row][b] = (sub*scale[b])*ws;
    }
    __syncthreads();
    if (tid < 16) {
        float sum = 0;
#pragma unroll 8
        for (int b = 0; b < groups; ++b) {
            sum += terms[tid][b];
        }
        out[rank*n+first+tid] = bf(sum);
    }
}

__global__ void select(const float * logits, const float * correction, route * pick, unsigned * fault) {
    __shared__ float score[experts], rank[experts];
    const int j = threadIdx.x;
    score[j] = sigmoid(logits[j]);
    rank[j] = score[j]+correction[j];
    if (!isfinite(rank[j])) {
        atomicOr(fault,8u);
    }
    __syncthreads();
    // [TAG_RAD1_GPU_TUNE] Adapt the wave max/min selection from Radiance
    // 9de96b5f libhalo/halo_router_sigmoid_gemm.hip. Resolve equal ranks
    // by lowest ID and add the uncorrected scores strictly in choice order.
    if (j < 32) {
        float local[experts/32];
#pragma unroll
        for (int k = 0; k < experts/32; ++k) {
            local[k] = rank[32*k+j];
        }
        float sum = 0;
        for (int t = 0; t < top; ++t) {
            int best = j;
            float value = local[0];
#pragma unroll
            for (int k = 1; k < experts/32; ++k) {
                if (local[k] > value) {
                    best = 32*k+j;
                    value = local[k];
                }
            }
#pragma unroll
            for (int step = 16; step; step >>= 1) {
                const int id = __shfl_xor(best,step,32);
                const float v = __shfl_xor(value,step,32);
                if (v > value || (v == value && id < best)) {
                    best = id;
                    value = v;
                }
            }
#pragma unroll
            for (int k = 0; k < experts/32; ++k) {
                if (best == 32*k+j) {
                    local[k] = -INFINITY;
                }
            }
            if (!j) {
                pick->id[t] = best;
                sum += score[best];
            }
        }
        if (!j) {
            const float gain = divide(3.16f,sum+1e-20f);
            for (int t = 0; t < top; ++t) {
                pick->weight[t] = score[pick->id[t]]*gain;
            }
        }
    }
}

__global__ void combine(const float * x, const route * pick, float * out) {
    const int j = blockIdx.x*blockDim.x+threadIdx.x;
    float sum = 0;
    for (int r = 0; r < top; ++r) {
        sum += x[r*latent+j]*pick->weight[r];
    }
    out[j] = bf(sum);
}

__global__ void conv(const float * x, const uint16_t * kernel, recurrent * state, float * qkv) {
    const int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (j < channels) {
        float * h = state->history+3*j;
        const float z = h[0]*read(kernel,4*j)+h[1]*read(kernel,4*j+1)+
                        h[2]*read(kernel,4*j+2)+x[j]*read(kernel,4*j+3);
        qkv[j] = bf(z*sigmoid(z));
        h[0] = h[1];
        h[1] = h[2];
        h[2] = x[j];
    }
}

// One block per head. The four key/query normalizations are independent.
// The FP32 state stays in canonical [head,64,128] order between tokens.
__global__ void gdp(const float * x, const float * ab, const float * qkv, const uint16_t * alog,
                    const uint16_t * bias, const uint16_t * gain, recurrent * state, float * out) {
    const int h = blockIdx.x, e = threadIdx.x;
    __shared__ float keys[4][128], beta[3], alpha, v[64], inv, s[128][64];
    if (e < 4) {
        const float * src = e == 3 ? qkv+128*h : qkv+3072+(h*3+e)*128;
        float ss = 0;
#pragma unroll 8
        for (int d = 0; d < 128; ++d) {
            ss += src[d]*src[d];
        }
        const float r = divide(e == 3 ? 0.08838834764831845f : 1.0f,root(ss+1e-6f));
        for (int d = 0; d < 128; ++d) {
            keys[e][d] = src[d]*r;
        }
        if (e < 3) {
            beta[e] = sigmoid(ab[24+h*3+e]);
        } else {
            const float decay = -float(exp(double(read(alog,h))))*softplus(ab[h]+read(bias,h));
            alpha = float(exp(double(decay)));
        }
    }
    __syncthreads();
    float * mem = state->state+h*64*128;
    for (int j = e; j < 64*128; j += 64) {
        s[j%128][j/128] = mem[j]*alpha;
    }
    __syncthreads();
    for (int p = 0; p < 3; ++p) {
        float z = 0;
#pragma unroll 8
        for (int d = 0; d < 128; ++d) {
            z += s[d][e]*keys[p][d];
        }
        const float u = beta[p]*(qkv[12288+(h*3+p)*64+e]-z);
#pragma unroll 8
        for (int d = 0; d < 128; ++d) {
            s[d][e] += u*keys[p][d];
        }
    }
    float z = 0;
#pragma unroll 8
    for (int d = 0; d < 128; ++d) {
        z += s[d][e]*keys[3][d];
    }
    const float gate = x[channels+64*h+e];
    v[e] = (gate*sigmoid(gate))*bf(z);
    __syncthreads();
    for (int j = e; j < 64*128; j += 64) {
        mem[j] = s[j%128][j/128];
    }
    if (e == 0) {
        float ss = 0;
        for (int d = 0; d < 64; ++d) {
            ss += v[d]*v[d];
        }
        inv = divide(1.0f,root(ss/64.0f+1e-5f));
    }
    __syncthreads();
    out[h*64+e] = bf(v[e]*inv*read(gain,h*64+e));
}

// The dense prefix of SDSA still builds actual FP8 index rows and scores.
// Until position 2048 all causal slots are kept in chronological order.
__global__ void store_sparse(const float * qkv, const float * key, const float * query,
                             kv_row * kv, index_row * index, index_row * iq, unsigned * fault) {
    const int block = blockIdx.x, begin = 4*threadIdx.x;
    const auto * src = block < 4 ? qkv+4096+128*block : block == 4 ? key : query+128*(block-5);
    float peak = 0;
    for (int j = 0; j < 4; ++j) {
        const float v = src[begin+j];
        if (!isfinite(v)) {
            atomicOr(fault,16u);
        }
        peak = fmaxf(peak,fabsf(v));
    }
    const float s = fp8_scale<false>(peak);
    const float inv = s > 0 ? divide(1.0f,s) : 0;
    auto * dst = block < 4 ? kv->q+128*block : block == 4 ? index->q : iq[block-5].q;
    if (!begin) {
        if (block < 4) {
            kv->scale[block] = s;
        } else if (block == 4) {
            index->scale = s;
        } else {
            iq[block-5].scale = s;
        }
    }
    for (int j = 0; j < 4; ++j) {
        dst[begin+j] = e4(src[begin+j]*inv);
    }
}

__global__ void indexer(const index_row * iq, const index_row * index, const float * gate,
                        int count, float * scores) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < count) {
        float s = 0;
        for (int h = 0; h < 4; ++h) {
            float v = 0;
#pragma unroll 4
            for (int j = 0; j < 128; ++j) {
                v += decode(iq[h].q[j])*decode(index[i].q[j]);
            }
            s += fmaxf(v,0.0f)*iq[h].scale*gate[h];
        }
        scores[i] = (s*index[i].scale)*divide(1.0f,root(512.0f));
    }
}

__global__ void sdsa(const float * qkv, const kv_row * kv, int count, float * out) {
    const int head = blockIdx.x, lane = threadIdx.x;
    __shared__ float weight[max_steps], inv;
    for (int i = lane; i < count; i += 256) {
        float score = 0;
#pragma unroll 4
        for (int j = 0; j < 256; ++j) {
            score += qkv[head*256+j]*(decode(kv[i].q[j])*kv[i].scale[j/128]);
        }
        weight[i] = score*(1.0f/16.0f);
    }
    __syncthreads();
    if (lane == 0) {
        float mx = weight[0], den = 0;
        for (int i = 1; i < count; ++i) {
            mx = fmaxf(mx,weight[i]);
        }
        for (int i = 0; i < count; ++i) {
            const float p = float(exp(double(weight[i]-mx)));
            den += p;
            weight[i] = bf(p);
        }
        inv = divide(1.0f,den);
    }
    __syncthreads();
    float v = 0;
    for (int i = 0; i < count; ++i) {
        v += weight[i]*(decode(kv[i].q[256+lane])*kv[i].scale[2+lane/128]);
    }
    out[head*256+lane] = bf(v*inv);
}

} // namespace m5gpu
