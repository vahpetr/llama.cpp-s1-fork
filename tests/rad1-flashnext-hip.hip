// [TAG_RAD1_GPU] DIAG 0615. Single-stream gfx1151 Flash-Next IQR V4.
// Adapted from Radiance 9de96b5f, arch/qwen4exp_fp8/qwen4exp_fp8.cpp,
// libref/ref_{hc,moe,gdn,ngram,ple,attn,quant}.cpp, libhalo/halo_{gemm_iqr,
// moe_iqr,moe_gemv,gdn_recurrent_update_k128_v128_bf16_fp32state}.hip.
// Copyright 2026 Deadcode and the radiance contributors, Apache-2.0.
// GGML custom nodes dispatch HIP directly. One sequence, dense QSA only.
// No libhalo runtime, no approximate reductions, no speculative branches.
#include "rad1-flashnext.h"
#include "rad1-graph.h"
#include "rad1-hip-runtime.h"
#include "rad1-hip-profile.h"
#include "rad1-flashnext-cache.h"
#include "rad1-text-hip.h" // [TAG_RAD1_TEXT] DIAG 0618

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <utility>
#include <vector>

namespace flash_gpu {
using q38::require;
using q38::floats;
using q38::bytes;
using q38::vocabulary;
using q38::layers;
using radgpu::check;
using radgpu::runtime;
using std::string;
using clock_type = std::chrono::steady_clock;

constexpr int n = 2560, width = 4*n, nh = 24, dk = 256, nkv = 2, inner = 640;
constexpr int heads = 48, hd = 128, ffn = 2*inner, top = 10, choices = 512;
constexpr float eps = 1.e-6f;
constexpr size_t mib = 1u << 20;
constexpr size_t gib = 1u << 30;

struct matrix {
    const void * codes;
    const void * scales;
};

struct mixer {
    matrix down, up;
    const float * norm;
    const uint16_t * injection;
};

// Keep both canonical nibble streams. The verified MAD function replaces
// its 65536-entry lookup table. Protected pairs use a separate BF16 slab.
struct packed_pair {
    uint16_t gu[ffn*n/4];
    float scale[ffn], col[n/128];
    uint32_t a, b;
    uint8_t down[n*inner/2], ds[n*inner/64];
};
struct pair_ref {
    packed_pair * packed;
    const uint16_t * plain;
};

struct layer {
    mixer attention, mlp;
    matrix input, out, k, v, shared_gu, shared_dn;
    const uint16_t * router, * share, * ab;
    const float * ker, * dt, * alog, * norm, * qw, * kw;
    float * conv, * recurrent, * keys, * values;
    pair_ref * directory;
};

struct ple_weights {
    matrix key, value;
    const float * wk, * wq, * wc, * ker;
    float * conv;
};

struct workspace {
    float h[width], norm[width], down[320], inject[4], mix[width];
    float x[n], y[n], qkv[width], inz[width+heads*hd], ab[2*heads], context[heads*hd];
    float key[width], value[n], kn[width], qn[width], gv[width], gvn[width];
    float scores[nh*q38::max_context], logits[choices], weights[top], share_gate;
    float gu[top*ffn], mid[top*inner], dn[top*n], shared[n];
    alignas(16) int8_t a[top*inner];
    float s[top*inner/128];
    pair_ref selected[top];
    unsigned fault;
};

__device__ __forceinline__ float bf(float x) {
    const uint32_t b = __float_as_uint(x);
    return __uint_as_float((b+0x7fffu+((b>>16)&1u))&0xffff0000u);
}
__device__ __forceinline__ float widen(uint16_t x) { return __uint_as_float(uint32_t(x) << 16); }
__device__ __forceinline__ float exp32(float x) { return float(exp(double(x))); }
__device__ __forceinline__ float sigmoid(float x) { return 1.f/(1.f+exp32(-x)); }
__device__ __forceinline__ float silu(float x) { return x*sigmoid(x); }

// FWHT128 followed by max-absolute I8 quantization, as in ref_had_quant_act_i8g.
// One logical 128-wide group per CTA. The float order is the CPU's.
__device__ __forceinline__ void quantize_group(const float * x, int8_t * codes, float * scales, unsigned * fault) {
    __shared__ float cross[128];
    const unsigned i = threadIdx.x, idx = blockIdx.x*128+i;
    float v = x[idx];
    if (!isfinite(v)) {
        atomicOr(fault, 1u);
        v = 0;
    }
    for (unsigned d = 1; d < 32; d *= 2) {
        const float u = __shfl_xor(v, d, 32);
        v = (i&d) ? u-v : v+u;
    }
    for (unsigned d = 32; d < 128; d *= 2) {
        cross[i] = v;
        __syncthreads();
        const float u = cross[i^d];
        __syncthreads();
        v = (i&d) ? u-v : v+u;
    }
    float peak = fabsf(v);
    for (int d = 16; d; d >>= 1) {
        peak = fmaxf(peak, __shfl_xor(peak, d, 32));
    }
    if ((i&31) == 0) {
        cross[i>>5] = peak;
    }
    __syncthreads();
    peak = fmaxf(fmaxf(cross[0], cross[1]), fmaxf(cross[2], cross[3]));
    const float sc = peak > 0 ? peak*(1.f/127.f) : 1.f;
    if (i == 0) {
        scales[blockIdx.x] = sc;
        if (!isfinite(sc) || !isfinite(1.f/sc)) {
            atomicOr(fault, 2u);
        }
    }
    codes[idx] = int8_t(__float2int_rn(fmaxf(-127.f,fminf(127.f,v*(1.f/sc)))));
}

__global__ void quantize(const float * x, int8_t * codes, float * scales, unsigned * fault) {
    quantize_group(x,codes,scales,fault);
}

__device__ __forceinline__ int wave_sum(int v) {
    for (int d = 16; d; d >>= 1) {
        v += __shfl_xor(v, d, 32);
    }
    return v;
}

// All partial sums within a quantization group are exact integers. The
// scaled group products are then accumulated in ascending K order.
template<bool trellis>
__global__ void projected(matrix w, const int8_t * codes, const float * scales, float * y, int cols) {
    const int row = blockIdx.x*4+threadIdx.x/32, lane = threadIdx.x%32;
    const auto * a = reinterpret_cast<const int *>(codes);
    const auto * p = static_cast<const int *>(w.codes) + row*(cols/4);
    const auto * f = static_cast<const float *>(w.scales);
    const auto * b = static_cast<const uint16_t *>(w.scales);
    const int rows = gridDim.x*4;
    float sum = 0;
    for (int j = 0; j < cols/128; ++j) {
        const int i = j*32+lane;
        const int dot = wave_sum(__builtin_amdgcn_sudot4(true, p[i], true, a[i], 0, false));
        const float factor = trellis ? f[rows+j] : widen(b[row*(cols/128)+j]);
        sum += float(dot)*(scales[j]*factor);
    }
    if (lane == 0) {
        y[row] = bf(trellis ? sum*f[row] : sum);
    }
}

// [TAG_RAD1_GPU_BATCH] DIAG 0617. Radiance 9de96b5f, Apache-2.0,
// libhalo/halo_gemm_iqr.hip iqr_tile_kernel (padded LDS and tail masking)
// and the 0612 M5 prefill lane layout. The U5 rows already contain signed
// MAD codes. No second weight layout, K rotation, split-K or biased fold.
constexpr int tile_rows = 16;
static_assert(sizeof(workspace)%16 == 0 && offsetof(workspace,a)%16 == 0);
static_assert(heads*hd <= top*inner && nh*dk == heads*hd);
using i4 = int __attribute__((ext_vector_type(4)));
using i8 = int __attribute__((ext_vector_type(8)));
enum class output { trunk, key, value, attention };

__global__ void quantize_tile(workspace * tile, bool context) {
    auto & row = tile[blockIdx.y];
    quantize_group(context ? row.context : row.x,row.a,row.s,&row.fault);
}

__device__ __forceinline__ void fence_lds() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
}

// Each wave computes 16 outputs for 16 tokens. Eight exact signed
// 16-element dots cover one group. Scale and round in projected() order.
// Inactive columns duplicate the last valid input and never store a row.
template<output dst>
__global__ __launch_bounds__(128) void projected_tile(matrix m, workspace * tile, int count) {
    constexpr int cols = dst == output::attention ? heads*hd : n;
    constexpr int groups = cols/128;
    __shared__ i4 panel[4][16][9];
    const int wave = threadIdx.x/32, lane = threadIdx.x%32, c = lane%16;
    const int base = blockIdx.x*64+wave*16, row = base+c;
    const auto & token = tile[c < count ? c : count-1];
    const auto * a = reinterpret_cast<const i4 *>(token.a);
    const auto * p = static_cast<const i4 *>(m.codes);
    const auto * f = static_cast<const float *>(m.scales);
    const auto * b = static_cast<const uint16_t *>(m.scales);
    float sum[8] = {};
#pragma unroll 1
    for (int j = 0; j < groups; ++j) {
        const float sc = token.s[j];
        const float factor = dst == output::trunk ? f[gridDim.x*64+j] : widen(b[row*groups+j]);
#pragma unroll
        for (int r = 0; r < 16; r += 4) {
            const int w = r+lane/8;
            panel[wave][w][lane%8] = p[((base+w)*groups+j)*8+lane%8];
        }
        fence_lds();
        i8 dot = {};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,a[j*8+k],true,panel[wave][c][k],dot,false);
        }
        fence_lds();
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float scale = __shfl(sc,2*k+lane/16,32);
            sum[k] += float(dot[k])*(scale*factor);
        }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int t = 2*k+lane/16;
        if (t < count) {
            auto & out = tile[t];
            float * y = dst == output::trunk ? out.inz : dst == output::key ? out.key :
                        dst == output::value ? out.value : out.y;
            y[row] = bf(dst == output::trunk ? sum[k]*f[row] : sum[k]);
        }
    }
}

__global__ void collect_faults(workspace * tile) {
    for (int t = 1; t < tile_rows; ++t) {
        tile->fault |= tile[t].fault;
    }
}

template<bool load>
__global__ void residuals(workspace * tile, float * rows) {
    const int t = blockIdx.y, i = blockIdx.x*blockDim.x+threadIdx.x;
    if constexpr (load) {
        tile[t].h[i] = rows[t*width+i];
    } else {
        rows[t*width+i] = tile[t].h[i];
    }
}

// [TAG_RAD1_GPU_TUNE] DIAG 0616. Adapted from Radiance 9de96b5f,
// kernelcommon/rad_gpu_fp8_wmma_gfx11.h (e4m3 fallback) and
// libhalo/halo_hc_read.hip (hc_inj_kernel and hcf_down_dec1_gemv_body).
// Preserve the two E4M3-fn NaNs, signed zero and the subnormal branch.
__device__ __forceinline__ float e4m3(unsigned code) {
    const unsigned sign = (code&128u)<<24, mag = code&127u;
    const float normal = __uint_as_float((120u<<23)+(mag<<20));
    const float value = mag < 8 ? float(mag)*0x1p-9f : normal;
    return mag == 127 ? NAN : __uint_as_float(__float_as_uint(value)|sign);
}

// Keep the original contiguous RAD1 rows. Cooperatively load four products
// per lane into LDS. The CPU reference rounds after each FP32 add, so one
// lane per row consumes products in increasing K, without split-K or FMA.
// For the one- and four-output gates a block holds a full row. Larger
// matrices share the activation tile across multiple rows.
static_assert(offsetof(workspace,x)%16 == 0 && offsetof(workspace,norm)%16 == 0);

template<int rows, int cols, bool hc = false>
__global__ __launch_bounds__(128) void ordered_rows(matrix m, const float * x, float * y) {
    constexpr int tile = rows == 1 ? cols : 256;
    constexpr int chunks = tile/4;
    static_assert(cols%tile == 0 && tile%128 == 0 && rows*chunks%128 == 0);
    // Pad the stride by one float4 so row owners read distinct LDS banks.
    __shared__ float4 products[rows][chunks+1];
    const int tid = threadIdx.x, first = blockIdx.x*rows;
    const auto * a = reinterpret_cast<const float4 *>(x);
    float sum = 0;
#pragma unroll 1
    for (int base = 0; base < cols/4; base += chunks) {
#pragma unroll 4
        for (int p = tid; p < rows*chunks; p += 128) {
            const int r = p/chunks, c = p%chunks, k = base+c;
            const int index = (first+r)*(cols/4)+k;
            float4 v = a[k];
            if constexpr (hc) {
                const unsigned raw = static_cast<const uint32_t *>(m.codes)[index];
                const float scale = static_cast<const float *>(m.scales)[index/32];
                v.x *= e4m3(raw)*scale;
                v.y *= e4m3(raw>>8)*scale;
                v.z *= e4m3(raw>>16)*scale;
                v.w *= e4m3(raw>>24)*scale;
            } else {
                const uint2 b = static_cast<const uint2 *>(m.codes)[index];
                v.x *= widen(uint16_t(b.x));
                v.y *= widen(uint16_t(b.x>>16));
                v.z *= widen(uint16_t(b.y));
                v.w *= widen(uint16_t(b.y>>16));
            }
            products[r][c] = v;
        }
        __syncthreads();
        if (tid < rows) {
#pragma unroll 16
            for (int i = 0; i < chunks; ++i) {
                const float4 v = products[tid][i];
                sum += v.x;
                sum += v.y;
                sum += v.z;
                sum += v.w;
            }
        }
        if constexpr (cols > tile) {
            __syncthreads();
        }
    }
    if (tid < rows) {
        if constexpr (hc) {
            sum = silu(sum/4.f);
        } else if constexpr (cols == width) {
            sum = 2.f*sigmoid(sum/4.f);
        }
        y[first+tid] = bf(sum);
    }
}

__global__ void normalize(const float * x, const float * gain, float * y, bool ple) {
    const int base = n*blockIdx.x;
    __shared__ float scale;
    __shared__ float values[n];
    // [TAG_RAD1_GPU_TUNE] Compute independent squares across the block.
    // Keep each product in FP64 and the reference's serial order of adds.
    __shared__ double squares[n];
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = x[base+i];
        values[i] = v;
        squares[i] = double(v)*v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double ss = 0;
#pragma unroll 16
        for (int j = 0; j < n; ++j) {
            ss += squares[j];
        }
        scale = ple ? float(1./sqrt(ss/n+double(eps))) : 1.f/sqrtf(float(ss/n)+eps);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        y[base+i] = bf(values[i]*scale*(gain[base+i]+1.f));
    }
}

__global__ void hc_up(matrix m, const float * x, const float * fp8, float * y) {
    constexpr int cols = 320, rows = width, group = 80;
    const int r = blockIdx.x*blockDim.x+threadIdx.x;
    const auto * w = static_cast<const uint8_t *>(m.codes);
    const auto * f = static_cast<const float *>(m.scales);
    float sum = 0;
    for (int i = 0; i < cols/group; ++i) {
        const float scale = f[i*rows+r];
#pragma unroll 8
        for (int j = i*group; j < (i+1)*group; ++j) {
            sum += x[j]*(fp8[w[j*rows+r]]*scale);
        }
    }
    y[r] = bf(sigmoid(sum));
}

__global__ void mix_streams(workspace * w) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    float result = 0;
    for (int j = i; j < width; j += n) {
        result += w->mix[j]*w->norm[j];
    }
    w->x[i] = bf(result/4.f);
}

__global__ void write_streams(workspace * w) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    w->h[i] = bf(w->h[i]+w->inject[i/n]*w->y[i%n]);
}

__global__ void convolution(float * history, const float * x, const float * taps, int dilation,
                            const float * residual, float * output) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    float sum = 0;
    for (int j = 0; j < 3; ++j) {
        sum += history[j*dilation*width+i]*taps[4*i+j];
    }
    sum += x[i]*taps[4*i+3];
    for (int j = 0; j < 3*dilation-1; ++j) {
        history[j*width+i] = history[(j+1)*width+i];
    }
    history[(3*dilation-1)*width+i] = x[i];
    const float y = bf(silu(sum)+(residual ? residual[i] : 0.f));
    output[i] = residual ? bf(output[i]+y) : y;
}

// One block per head. The K-major state stays resident across all tokens.
// A thread owns one complete state column, avoiding floating atomics.
__global__ void recurrent(workspace * w, float * state, const float * a_log, const float * dt,
                          const float * gain) {
    const int h = blockIdx.x, i = threadIdx.x;
    const float * q = w->qkv+(h/3)*hd;
    const float * k = q+16*hd;
    const float * v = w->qkv+(32+h)*hd;
    const float * z = w->inz+width+h*hd;
    float * col = state+h*hd*hd+i;
    __shared__ float decay, beta, qs, ks, os, qq[hd], kk[hd], values[hd];
    qq[i] = q[i];
    kk[i] = k[i];
    __syncthreads();
    if (!i) {
        const float a = w->ab[h]+dt[h];
        const float sp = a > 20.f ? a : fmaxf(a,0.f)+float(log1p(double(exp32(-fabsf(a)))));
        decay = exp32(-exp32(a_log[h])*sp);
        beta = sigmoid(w->ab[heads+h]);
        float sq = 0, sk = 0;
        for (int j = 0; j < hd; ++j) {
            sq += qq[j]*qq[j];
            sk += kk[j]*kk[j];
        }
        qs = (1.f/sqrtf(sq+eps))*float(1./sqrt(double(hd)));
        ks = 1.f/sqrtf(sk+eps);
    }
    __syncthreads();
    float prediction = 0, o = 0;
#pragma unroll 8
    for (int d = 0; d < hd; ++d) {
        const float p = col[d*hd]*decay;
        col[d*hd] = p;
        prediction += p*(kk[d]*ks);
    }
    const float update = beta*(v[i]-prediction);
#pragma unroll 8
    for (int d = 0; d < hd; ++d) {
        const float p = col[d*hd]+update*(kk[d]*ks);
        col[d*hd] = p;
        o += p*(qq[d]*qs);
    }
    values[i] = o;
    __syncthreads();
    if (!i) {
        float ss = 0;
        for (int j = 0; j < hd; ++j) {
            ss += values[j]*values[j];
        }
        os = 1.f/sqrtf(ss/hd+eps);
    }
    __syncthreads();
    w->context[h*hd+i] = bf(o*os*gain[i]*sigmoid(z[i]));
}

// RoPE coefficients are precomputed with the CPU control's exact formula.
// Only the first 64 dimensions of each 256-wide head rotate.
__global__ void qk(workspace * w, const float * qw, const float * kw, const float * table,
                   float * keys, float * values, int pos) {
    const int h = blockIdx.x, i = threadIdx.x;
    const bool key = h >= nh;
    const int d = (h-nh)*dk;
    float * x = key ? w->key+d : w->inz+h*2*dk;
    __shared__ float sc, row[dk];
    row[i] = x[i];
    __syncthreads();
    if (!i) {
        float ss = 0;
        for (int j = 0; j < dk; ++j) {
            ss += row[j]*row[j];
        }
        sc = 1.f/sqrtf(ss/dk+eps);
    }
    __syncthreads();
    row[i] = bf(row[i]*sc*((key ? kw : qw)[i]+1.f));
    __syncthreads();
    float result = row[i];
    if (i < 64) {
        const int j = i%32;
        const float c = table[pos*64+2*j], s = table[pos*64+2*j+1];
        result = bf(i < 32 ? row[j]*c-row[j+32]*s : row[j]*s+row[j+32]*c);
    }
    if (key) {
        keys[pos*nkv*dk+d+i] = result;
        values[pos*nkv*dk+d+i] = w->value[d+i];
    } else {
        x[i] = result;
    }
}

__global__ void qsa(workspace * w, const float * keys, const float * values, int pos) {
    const int h = blockIdx.x, i = threadIdx.x, kh = h/(nh/nkv);
    const auto * q = w->inz+h*2*dk;
    auto * scores = w->scores+h*q38::max_context;
    __shared__ float inv;
    for (int t = i; t <= pos; t += dk) {
        float dot = 0;
        for (int j = 0; j < dk; ++j) {
            dot += q[j]*keys[(t*nkv+kh)*dk+j];
        }
        scores[t] = dot/16.f;
    }
    __syncthreads();
    if (!i) {
        float peak = scores[0], sum = 0;
        for (int t = 1; t <= pos; ++t) {
            peak = fmaxf(peak, scores[t]);
        }
        for (int t = 0; t <= pos; ++t) {
            const float p = exp32(scores[t]-peak);
            sum += p;
            scores[t] = p;
        }
        inv = 1.f/sum;
    }
    __syncthreads();
    float o = 0;
    for (int t = 0; t <= pos; ++t) {
        o += scores[t]*values[(t*nkv+kh)*dk+i];
    }
    w->context[h*dk+i] = bf(bf(o*inv)*sigmoid(q[dk+i]));
}

__global__ void ple_gate(workspace * w) {
    const int base = blockIdx.x*n;
    __shared__ float gate;
    __shared__ double products[n];
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        products[i] = double(w->kn[base+i])*w->qn[base+i];
    }
    __syncthreads();
    if (!threadIdx.x) {
        double dot = 0;
        for (int i = 0; i < n; ++i) {
            dot += products[i];
        }
        const float s = float(dot/sqrt(double(n)));
        gate = sigmoid(s == 0 ? 0.f : copysignf(sqrtf(fmaxf(eps,fabsf(s))),s));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        w->gv[base+i] = bf(gate*w->value[i]);
    }
}

// Stable top-10 on BF16 logits. Ties use lower logical expert IDs. Compute
// softmax sums and re-normalization in the CPU control's original order.
__global__ void route(workspace * w, int * ids) {
    __shared__ float logits[choices], probabilities[choices];
    const int i = threadIdx.x;
    float v = w->logits[i];
    if (!isfinite(v)) {
        atomicOr(&w->fault, 4u);
        v = 0;
    }
    logits[i] = v;
    __syncthreads();
    __shared__ float peak;
    const int rank = q38::router_rank(logits,choices,i,top);
    if (rank < top) {
        ids[rank] = i;
    }
    if (!rank) {
        peak = v;
    }
    __syncthreads();
    probabilities[i] = exp32(v-peak);
    __syncthreads();
    if (!i) {
        float sum = 0, kept = 0;
        for (int j = 0; j < choices; ++j) {
            sum += probabilities[j];
        }
        for (int j = 0; j < top; ++j) {
            const float p = probabilities[ids[j]]*(1.f/sum);
            w->weights[j] = bf(p);
            kept += p;
        }
        for (int j = 0; j < top; ++j) {
            w->weights[j] = bf(w->weights[j]*(1.f/kept));
        }
    }
}

// Decode four canonical nibbles per lane. Cyclic predecessor rows belong
// to the same 128-row run, even at its first row. No donor floating bias.
__device__ __forceinline__ int mad_dot(const packed_pair * p, int row, int i, int x) {
    unsigned src[4];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned r = (unsigned(row)&~127u) | ((unsigned(row)-j)&127u);
        src[j] = p->gu[r*(n/4)+i];
    }
    int dot = -__builtin_amdgcn_sudot4(true, x, false, 0x7e7e7e7e, 0, false);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint32_t state = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            state |= ((src[j]>>(4*c))&15u) << (j*4);
        }
        const uint32_t h = (__umul24(state,p->a)+p->b)&0x3f3f3f3f;
        const int act = __builtin_amdgcn_perm(0u, x, c*0x01010101u);
        dot = __builtin_amdgcn_sudot4(false, int(h), true, act, dot, false);
    }
    return dot;
}

__device__ __forceinline__ int w4(int code) {
    const int m = __builtin_amdgcn_perm(0xb0907058u, 0x402c1a09u, code&7)&255;
    return code&8 ? -m : m;
}

template<bool down>
__global__ void expert(workspace * w, const pair_ref * directory, const int * ids, const float * fp8) {
    const int rank = blockIdx.y;
    const pair_ref ref = directory ? directory[ids[rank]] : w->selected[rank];
    const int row = blockIdx.x*4+threadIdx.x/32, lane = threadIdx.x%32;
    float * output = down ? w->dn+rank*n : w->gu+rank*ffn;
    if (ref.plain) {
        if (!lane) {
            const auto * x = down ? w->mid+rank*inner : w->x;
            const auto * values = ref.plain+(down ? n*ffn : 0);
            constexpr int cols = down ? inner : n;
            float dot = 0;
            for (int j = 0; j < cols; ++j) {
                dot += x[j]*widen(values[row*cols+j]);
            }
            output[row] = bf(dot);
        }
        return;
    }
    const auto * p = ref.packed;
    float sum = 0;
    if constexpr (down) {
        const int8_t * a = w->a+rank*inner;
        for (int g = 0; g < inner/64; ++g) {
            const int c = g*64+lane*2;
            const int code = p->down[(row*inner+c)/2];
            const int dot = wave_sum(w4(code)*a[c]+w4(code>>4)*a[c+1]);
            const float sc = fp8[p->ds[row*(inner/64)+g]]*0x1p-16f;
            sum += float(dot)*(w->s[(rank*inner)/128+g/2]*sc);
        }
    } else {
        for (int g = 0; g < n/128; ++g) {
            const int i = g*32+lane;
            const int x = reinterpret_cast<const int *>(w->a)[i];
            sum += float(wave_sum(mad_dot(p,row,i,x)))*(w->s[g]*p->col[g]);
        }
        sum *= p->scale[row];
    }
    if (!lane) {
        output[row] = bf(sum);
    }
}

__global__ void gated(workspace * w) {
    const int j = blockIdx.x*blockDim.x+threadIdx.x, rank = blockIdx.y;
    const auto * gu = w->gu+rank*ffn;
    w->mid[rank*inner+j] = bf(silu(gu[j])*gu[inner+j]);
}

__global__ void combine(workspace * w) {
    const int j = blockIdx.x*blockDim.x+threadIdx.x;
    float sum = 0;
    for (int i = 0; i < top; ++i) {
        sum += w->weights[i]*w->dn[i*n+j];
    }
    w->y[j] = bf(bf(sum)+bf(sigmoid(w->share_gate)*w->shared[j]));
}

static_assert(sizeof(packed_pair) == 2488408);

struct options {
    const char * path = nullptr;
    int depth = layers, predict = 1, repeats = 1, pairs = 128;
    std::vector<int> prompt{9419}, alternate;
    rad1_cli::prompt text;
    bool verify = false, resident = false, plan = false, profile = false;
    int prefill_batch = 1;
    bool paired = false, audit = false, selftest = false;
    size_t capacity() const { return prompt.size() + predict - 1; }
    bool layer_major() const { return !resident && pairs < depth*top && prompt.size() > 1; }
    bool tiled() const { return paired || prefill_batch == tile_rows; }
    bool needs_rows() const { return layer_major() || tiled(); }
};

string prefix(int l) { return "blk."+std::to_string(l)+"."; }
string name(int key, bool down) {
    return prefix(key/choices)+(down ? "ffn_down_exps." : "ffn_gate_up_exps.")+
           std::to_string(key%choices)+".weight";
}

// Upper bounds (rounded up per architecture). Count all slabs, workspace,
// maximum QSA history, checkpoints, descriptors and protected BF16 pairs.
// This check runs before HIP initialization. runtime::alloc checks every byte.
struct budget {
    size_t estimated, limit;
};

budget preflight(const options & o, const rad1_reader & reader) {
    for (int id : o.prompt) {
        require(id >= 0 && size_t(id) < reader.tokens().size(), "unknown token ID");
    }
    for (int id : o.alternate) {
        require(id >= 0 && size_t(id) < reader.tokens().size(), "unknown alternate token ID");
    }
    const size_t limit = o.resident ? 68*gib : o.pairs > 128 ? 15*gib : o.depth == 1 ? 768*mib : 5*gib;
    const size_t slots = o.resident ? layers*choices : o.pairs;
    const size_t depth = o.depth, qsa_count = depth/4;
    size_t estimate = slots*sizeof(packed_pair)+(depth-qsa_count)*81*mib+qsa_count*70*mib;
    estimate += (depth == layers ? 634*mib : 0)+(depth > 1 ? 34*mib : 0);
    estimate += 8*mib+o.capacity()*(qsa_count*2*nkv*dk + depth*top + 64)*4;
    if (o.needs_rows()) {
        estimate += o.prompt.size()*width*4;
    }
    if (o.tiled()) {
        estimate += (tile_rows-1)*sizeof(workspace);
    }
    if (o.audit) {
        estimate += depth*o.capacity()*width*4;
    }
    for (int i = 0; i < o.depth*choices; ++i) {
        if (reader.info(name(i,false)).scheme == "plain") {
            estimate += (ffn+inner)*n*2;
        }
    }
    require(estimate <= limit, "preflight exceeds HIP allocation budget");
    return {estimate,limit};
}

template<class T>
T read(const bytes & src, size_t i) {
    T value;
    std::memcpy(&value,src.data()+i*sizeof(T),sizeof(T));
    return value;
}

floats from_bf(const bytes & data) {
    floats out(data.size()/2);
    for (size_t i = 0; i < out.size(); ++i) {
        const uint32_t bits = uint32_t(read<uint16_t>(data,i))<<16;
        std::memcpy(&out[i],&bits,4);
        require(std::isfinite(out[i]), "non-finite BF16 input");
    }
    return out;
}

template<class T>
std::vector<T> transpose(const bytes & src, size_t rows, size_t cols) {
    require(src.size() == rows*cols*sizeof(T), "bad transpose dimensions");
    std::vector<T> out(rows*cols);
    for (size_t first = 0; first < cols; first += 64) {
        for (size_t i = 0; i < rows; ++i) {
            for (size_t j = first; j < std::min(first+64,cols); ++j) {
                out[j*rows+i] = read<T>(src,i*cols+j);
            }
        }
    }
    return out;
}

struct model {
    const options & opt;
    const rad1_reader & reader;
    runtime rt;
    hipStream_t stream;
    // [TAG_RAD1_GPU_TUNE] Events are created only after the control runs.
    // Restart at upload boundaries so host cache misses stay out of device totals.
    radgpu::profile profile;
    workspace * w;
    const float * fp8;
    const float * rope;
    ple_weights ple{};
    std::vector<layer> block;
    int * routes;
    float * snapshots = nullptr, * prompt_rows = nullptr;
    mixer final{};
    int8_t * head_codes = nullptr;
    float * head_scales = nullptr, * logits = nullptr;
    q38::pair_cache cache;
    std::vector<packed_pair *> slots;
    std::vector<pair_ref> refs;
    std::unique_ptr<packed_pair> stage = std::make_unique<packed_pair>();
    size_t hits = 0, misses = 0, packed_hits = 0;
    std::vector<int> tokens;

    template<class T>
    T * array(size_t count) {
        return static_cast<T *>(rt.alloc(count*sizeof(T)));
    }

    template<class T>
    T * upload(const std::vector<T> & values) {
        T * dst = array<T>(values.size());
        rt.upload(dst,values.data(),values.size()*sizeof(T));
        return dst;
    }

    const float * vector(const string & tensor, uint64_t count, bool conv = false) {
        auto m = reader.load(tensor);
        if (conv) {
            q38::validate_plain(m,{count,1,4});
        } else {
            q38::validate_plain(m,{count});
        }
        return upload(from_bf(m.planes[0].data));
    }

    const uint16_t * bf16(const string & tensor, uint64_t rows, uint64_t cols) {
        auto m = reader.load(tensor);
        q38::validate_plain(m,{rows,cols});
        auto * dst = array<uint16_t>(rows*cols);
        rt.upload(dst,m.planes[0].data.data(),m.planes[0].data.size());
        return dst;
    }

    matrix affine(const string & tensor, uint64_t rows, uint64_t cols) {
        auto m = reader.load(tensor);
        q38::validate_affine(m,{rows,cols},8,128,true);
        return {upload(m.planes[0].data),upload(m.planes[1].data)};
    }

    matrix hc(const string & tensor, bool up) {
        const uint64_t rows = up ? width : 320, cols = up ? 320 : width, group = up ? 80 : 128;
        auto m = reader.load(tensor);
        q38::validate_affine(m,{rows,cols},4,group,false);
        const auto & scales = m.planes[1].data;
        for (size_t j = 0; j < scales.size()/4; ++j) {
            require(std::isfinite(read<float>(scales,j)), "invalid HC scale");
        }
        if (!up) {
            return {upload(m.planes[0].data),upload(scales)};
        }
        return {upload(transpose<uint8_t>(m.planes[0].data,rows,cols)),
                upload(transpose<float>(scales,rows,cols/group))};
    }

    mixer connection(const string & p, bool output = false) {
        return {hc(p+"down.weight",false),hc(p+"up.weight",true),vector(p+"norm.weight",width),
                output ? nullptr : bf16(p+"inject.weight",4,width)};
    }

    matrix trunk(const string & tensor, uint64_t rows) {
        auto m = reader.load(tensor);
        require(m.shape == std::vector<uint64_t>{rows,n}, "wrong U5 input shape");
        q38::validate_projection(m,false,true);
        q38::weights prepared(m);
        return {upload(prepared.narrow),upload(prepared.scales)};
    }

    void load_layer(int index) {
        const auto p = prefix(index);
        auto & l = block[index];
        l.attention = connection(p+"attn_hc_");
        l.mlp = connection(p+"ffn_hc_");
        l.router = bf16(p+"ffn_gate_inp.weight",choices,n);
        l.share = bf16(p+"ffn_gate_shexp.weight",1,n);
        l.shared_gu = affine(p+"ffn_gate_up_shexp.weight",ffn,n);
        l.shared_dn = affine(p+"ffn_down_shexp.weight",n,inner);
        if (index%4 == 3) {
            l.input = trunk(p+"attn_qg.weight",nh*2*dk);
            l.out = affine(p+"attn_output.weight",n,nh*dk);
            l.k = affine(p+"attn_k.weight",nkv*dk,n);
            l.v = affine(p+"attn_v.weight",nkv*dk,n);
            l.kw = vector(p+"attn_k_norm.weight",dk);
            l.qw = vector(p+"attn_q_norm.weight",dk);
            l.keys = array<float>(opt.capacity()*nkv*dk);
            l.values = array<float>(opt.capacity()*nkv*dk);
        } else {
            l.input = trunk(p+"ssm_inz.weight",width+heads*hd);
            l.out = affine(p+"ssm_out.weight",n,heads*hd);
            l.ab = bf16(p+"ssm_ab.weight",2*heads,n);
            l.ker = vector(p+"ssm_conv1d.weight",width,true);
            l.alog = vector(p+"ssm_a_log",heads);
            l.dt = vector(p+"ssm_dt.bias",heads);
            l.norm = vector(p+"ssm_norm.weight",hd);
            l.conv = array<float>(3*width);
            l.recurrent = array<float>(heads*hd*hd);
        }
        if (index == 1) {
            ple.key = affine(p+"ple_key.weight",width,n);
            ple.value = affine(p+"ple_value.weight",n,n);
            ple.wk = vector(p+"ple_norm_key.weight",width);
            ple.wq = vector(p+"ple_norm_query.weight",width);
            ple.wc = vector(p+"ple_norm_conv.weight",width);
            ple.ker = vector(p+"ple_conv.weight",width,true);
            ple.conv = array<float>(9*width);
        }
    }

    void load_head() {
        final = connection("output_hc_",true);
        q38::validate_affine(reader.info("output.weight"),{vocabulary,n},8,128,false);
        head_codes = array<int8_t>(vocabulary*n);
        head_scales = array<float>(vocabulary*n/128);
        logits = array<float>(vocabulary);
        for (int j = 0; j < vocabulary; j += 8192) {
            auto tile = q38::head_tile(reader,j,std::min(vocabulary-j,8192));
            rt.upload(head_codes+j*n,tile.codes.data(),tile.codes.size());
            rt.upload(head_scales+j*n/128,tile.scales.data(),tile.scales.size()*4);
        }
    }

    void load_pair(int key, packed_pair * destination) {
        auto gu = reader.load(name(key,false)), dn = reader.load(name(key,true));
        q38::validate_projection(gu,false,false);
        q38::validate_projection(dn,true,false);
        const auto & p = gu.planes;
        auto & s = *stage;
        std::memcpy(s.gu,p[0].data.data(),sizeof(s.gu));
        std::memcpy(s.scale,p[1].data.data(),sizeof(s.scale));
        std::memcpy(s.col,p[4].data.data(),sizeof(s.col));
        s.a = read<uint32_t>(p[3].data,0);
        s.b = read<uint32_t>(p[3].data,1);
        std::memcpy(s.down,dn.planes[0].data.data(),sizeof(s.down));
        std::memcpy(s.ds,dn.planes[1].data.data(),sizeof(s.ds));
        rt.upload(destination,&s,sizeof(s));
    }

    void load_experts() {
        const int capacity = opt.resident ? layers*choices : opt.pairs;
        // Limit individual allocations to 304 MiB and host staging to one pair.
        for (int i = 0; i < capacity; i += 128) {
            const int count = std::min(capacity-i,128);
            auto * first = array<packed_pair>(count);
            for (int j = 0; j < count; ++j) {
                if (opt.resident) {
                    refs[i+j].packed = first+j;
                } else {
                    slots.push_back(first+j);
                }
            }
        }
        for (int i = 0; i < int(refs.size()); ++i) {
            if (reader.info(name(i,false)).scheme == "plain") {
                uint16_t * dst = array<uint16_t>((ffn+inner)*n);
                auto gu = reader.load(name(i,false)), dn = reader.load(name(i,true));
                rt.upload(dst,gu.planes[0].data.data(),ffn*n*2);
                rt.upload(dst+ffn*n,dn.planes[0].data.data(),inner*n*2);
                refs[i] = {nullptr,dst};
            } else if (opt.resident) {
                load_pair(i,refs[i].packed);
            }
        }
        if (opt.resident) {
            for (int i = 0; i < opt.depth; ++i) {
                auto * dir = array<pair_ref>(choices);
                rt.upload(dir,refs.data()+i*choices,choices*sizeof(pair_ref));
                block[i].directory = dir;
            }
        }
    }

    pair_ref acquire(int key) {
        if (refs[key].plain) {
            ++hits;
            return refs[key];
        }
        const auto place = cache.acquire(key);
        auto * dst = slots[place.index];
        if (place.hit) {
            ++hits;
            ++packed_hits;
        } else {
            ++misses;
            load_pair(key,dst);
        }
        return {dst,nullptr};
    }

    model(const options & o, const rad1_reader & r, budget plan)
        : opt(o), reader(r), rt(plan.estimated), stream(rt.stream), w(array<workspace>(o.tiled() ? tile_rows : 1)),
          block(o.depth), routes(array<int>(o.depth*o.capacity()*top)), cache(o.pairs,o.depth,choices,top,o.prompt.size()),
          refs(o.depth*choices) {
        if (o.needs_rows()) {
            prompt_rows = array<float>(o.prompt.size()*width);
        }
        if (o.verify || o.audit) {
            snapshots = array<float>(o.depth*width*(o.audit ? o.capacity() : 1));
        }
        floats lut(256), angles(o.capacity()*64);
        for (int i = 0; i < 256; ++i) {
            const int e = i>>3&15, m = i&7;
            lut[i] = std::ldexp(float(e ? 8+m : m), e ? e-10 : -9)*(i < 128 ? 1 : -1);
        }
        lut[127] = lut[255] = NAN;
        for (size_t p = 0; p < o.capacity(); ++p) {
            for (int j = 0; j < 32; ++j) {
                const float a = float(p)*(1.f/float(std::pow(1.e7,double(j)/32)));
                angles[p*64+2*j] = float(std::cos(double(a)));
                angles[p*64+2*j+1] = float(std::sin(double(a)));
            }
        }
        fp8 = upload(lut);
        rope = upload(angles);
        for (int i = 0; i < o.depth; ++i) {
            load_layer(i);
        }
        if (o.depth == layers) {
            load_head();
        }
        load_experts();
    }


    void reset() {
        tokens.clear();
        hits = misses = packed_hits = 0;
        // Keep immutable tables, the pair cache and the kernel workspace.
        // Every used KV slot and every route is overwritten before reading.
        for (int i = 0; i < (opt.tiled() ? tile_rows : 1); ++i) {
            check(hipMemsetAsync(&w[i].fault,0,sizeof(w->fault),stream));
        }
        for (auto & b : block) {
            if (b.conv) {
                check(hipMemsetAsync(b.conv,0,3*width*4,stream));
                check(hipMemsetAsync(b.recurrent,0,heads*hd*hd*4,stream));
            }
        }
        if (ple.conv) {
            check(hipMemsetAsync(ple.conv,0,9*width*4,stream));
        }
    }

    void validate(bool tiled = false) {
        if (tiled) {
            collect_faults<<<1,1,0,stream>>>(w);
            check(hipGetLastError());
        }
        unsigned fault = 0;
        rt.download(&fault,&w->fault,sizeof(fault));
        require(!fault,"non-finite GPU activation, scale or router logit");
    }

    template<bool u5 = false>
    void project(matrix m, const float * x, float * y, int rows, int cols) {
        quantize<<<cols/128,128,0,stream>>>(x,w->a,w->s,&w->fault);
        projected<u5><<<rows/4,128,0,stream>>>(m,w->a,w->s,y,cols);
        check(hipGetLastError());
    }

    void hyper(const mixer & m) {
        profile.start();
        normalize<<<4,256,0,stream>>>(w->h,m.norm,w->norm,false);
        profile.mark("hc_norm");
        ordered_rows<8,width,true><<<320/8,128,0,stream>>>(m.down,w->norm,w->down);
        profile.mark("hc_down");
        hc_up<<<width/128,128,0,stream>>>(m.up,w->down,fp8,w->mix);
        mix_streams<<<n/128,128,0,stream>>>(w);
        profile.mark("hc_upmix");
        if (m.injection) {
            ordered_rows<1,width><<<4,128,0,stream>>>(matrix{m.injection,nullptr},w->norm,w->inject);
            profile.mark("hc_inj");
        }
        check(hipGetLastError());
    }

    void run_ple(int pos) {
        auto row = q38::ple_row(reader,tokens,pos);
        require(row.size() == n, "wrong PLE row");
        rt.upload(w->x,row.data(),n*4);
        profile.start();
        project(ple.key,w->x,w->key,width,n);
        project(ple.value,w->x,w->value,n,n);
        normalize<<<4,256,0,stream>>>(w->key,ple.wk,w->kn,true);
        normalize<<<4,256,0,stream>>>(w->h,ple.wq,w->qn,true);
        ple_gate<<<4,256,0,stream>>>(w);
        normalize<<<4,256,0,stream>>>(w->gv,ple.wc,w->gvn,true);
        convolution<<<width/128,128,0,stream>>>(ple.conv,w->gvn,ple.ker,3,w->gv,w->h);
        check(hipGetLastError());
        profile.mark("ple");
    }

    void run_attention(const layer & l, int pos) {
        hyper(l.attention);
        if (l.keys) {
            project<true>(l.input,w->x,w->inz,2*nh*dk,n);
            profile.mark("trunk");
            project(l.k,w->x,w->key,nkv*dk,n);
            project(l.v,w->x,w->value,nkv*dk,n);
            qk<<<nh+nkv,dk,0,stream>>>(w,l.qw,l.kw,rope,l.keys,l.values,pos);
            qsa<<<nh,dk,0,stream>>>(w,l.keys,l.values,pos);
            profile.mark("qsa");
        } else {
            ordered_rows<4,n><<<2*heads/4,128,0,stream>>>(matrix{l.ab,nullptr},w->x,w->ab);
            profile.mark("gdn_ab");
            project<true>(l.input,w->x,w->inz,width+heads*hd,n);
            profile.mark("trunk");
            convolution<<<width/128,128,0,stream>>>(l.conv,w->inz,l.ker,1,nullptr,w->qkv);
            recurrent<<<heads,hd,0,stream>>>(w,l.recurrent,l.alog,l.dt,l.norm);
            profile.mark("gdn");
        }
        check(hipGetLastError());
        project(l.out,w->context,w->y,n,heads*hd);
        write_streams<<<width/128,128,0,stream>>>(w);
        check(hipGetLastError());
        profile.mark("attn_out");
    }

    void run_moe(int index, int pos) {
        const auto & l = block[index];
        int * ids = routes+(index*opt.capacity()+pos)*top;
        hyper(l.mlp);
        ordered_rows<8,n><<<choices/8,128,0,stream>>>(matrix{l.router,nullptr},w->x,w->logits);
        profile.mark("router_dense");
        ordered_rows<1,n><<<1,128,0,stream>>>(matrix{l.share,nullptr},w->x,&w->share_gate);
        profile.mark("share_gate");
        route<<<1,choices,0,stream>>>(w,ids);
        check(hipGetLastError());
        profile.mark("router_top");
        if (!l.directory) {
            int order[top];
            pair_ref selected[top];
            rt.download(order,ids,sizeof(order));
            for (int j = 0; j < top; ++j) {
                require(order[j] >= 0 && order[j] < choices, "bad logical expert ID");
                selected[j] = acquire(index*choices+order[j]);
            }
            rt.upload(w->selected,selected,sizeof(selected));
            profile.start();
        } else {
            hits += top;
        }
        project(l.shared_gu,w->x,w->gu,ffn,n);
        gated<<<inner/128,128,0,stream>>>(w);
        project(l.shared_dn,w->mid,w->shared,n,inner);
        profile.mark("shared");
        quantize<<<n/128,128,0,stream>>>(w->x,w->a,w->s,&w->fault);
        expert<false><<<dim3(ffn/4,top),128,0,stream>>>(w,l.directory,ids,fp8);
        profile.mark("expert_gu");
        gated<<<dim3(inner/128,top),128,0,stream>>>(w);
        quantize<<<top*inner/128,128,0,stream>>>(w->mid,w->a,w->s,&w->fault);
        expert<true><<<dim3(n/4,top),128,0,stream>>>(w,l.directory,ids,fp8);
        profile.mark("expert_dn");
        combine<<<n/128,128,0,stream>>>(w);
        write_streams<<<width/128,128,0,stream>>>(w);
        check(hipGetLastError());
        profile.mark("combine");
    }

    // [TAG_RAD1_GPU_BATCH] Probe the actual first-layer U5 and I8 weights
    // on signed deterministic inputs. Compare all output bits and verify
    // that the unused token rows retain their sentinel.
    template<bool context>
    void tile_fixture(int first, int count) {
        constexpr int cols = context ? heads*hd : n;
        constexpr int rows = context ? n : width+heads*hd;
        const auto m = context ? block[0].out : block[0].input;
        floats input(cols), result(rows);
        bytes baseline(tile_rows*rows*4,0xa5);
        auto output_row = [&](int t) { return context ? w[t].y : w[t].inz; };
        for (int t = 0; t < tile_rows; ++t) {
            if (t < count) {
                const int r = first+t;
                for (int k = 0; k < cols; ++k) {
                    input[k] = r ? float((r*313+k*109+r*k)%521-260)*0x1p-7f : 0.f;
                }
                float * x = context ? w[t].context : w[t].x;
                rt.upload(x,input.data(),cols*4);
                quantize<<<cols/128,128,0,stream>>>(x,w[t].a,w[t].s,&w[t].fault);
                projected<!context><<<rows/4,128,0,stream>>>(m,w[t].a,w[t].s,output_row(t),cols);
                check(hipGetLastError());
                rt.download(baseline.data()+t*rows*4,output_row(t),rows*4);
            }
            check(hipMemsetAsync(output_row(t),0xa5,rows*4,stream));
        }
        quantize_tile<<<dim3(cols/128,count),128,0,stream>>>(w,context);
        constexpr output dst = context ? output::attention : output::trunk;
        projected_tile<dst><<<rows/64,128,0,stream>>>(m,w,count);
        check(hipGetLastError());
        for (int t = 0; t < tile_rows; ++t) {
            rt.download(result.data(),output_row(t),rows*4);
            if (std::memcmp(result.data(),baseline.data()+t*rows*4,rows*4) != 0) {
                std::fprintf(stderr,"WMMA mismatch context=%d first=%d count=%d row=%d\n",
                             int(context),first,count,t);
                throw std::runtime_error("prefill fixture failed");
            }
        }
    }

    void selftest() {
        reset();
        for (int rows : {1,2,5,6,7,15,16,17,32,64}) {
            for (int t = 0; t < rows; t += tile_rows) {
                const int valid = std::min(tile_rows,rows-t);
                tile_fixture<false>(t,valid);
                tile_fixture<true>(t,valid);
            }
        }
        validate(true);
        std::puts("synthetic=exact wmma_rows=1,2,5,6,7,15,16,17,32,64");
    }

    // [TAG_RAD1_GPU_BATCH] Keep positions contiguous within a layer. No
    // inactive row enters PLE, convolution, recurrent state, QSA or routing.
    void attention_tile(int index, int pos, int count) {
        auto * tile = w;
        const auto & l = block[index];
        for (int t = 0; t < count; ++t) {
            w = tile+t;
            if (index == 1) {
                run_ple(pos+t);
            }
            hyper(l.attention);
            if (!l.keys) {
                ordered_rows<4,n><<<2*heads/4,128,0,stream>>>(matrix{l.ab,nullptr},w->x,w->ab);
            }
        }
        w = tile;
        quantize_tile<<<dim3(n/128,count),128,0,stream>>>(tile,false);
        const int rows = l.keys ? 2*nh*dk : width+heads*hd;
        projected_tile<output::trunk><<<rows/64,128,0,stream>>>(l.input,tile,count);
        if (l.keys) {
            projected_tile<output::key><<<nkv*dk/64,128,0,stream>>>(l.k,tile,count);
            projected_tile<output::value><<<nkv*dk/64,128,0,stream>>>(l.v,tile,count);
        }
        check(hipGetLastError());
        for (int t = 0; t < count; ++t) {
            auto * r = tile+t;
            if (l.keys) {
                qk<<<nh+nkv,dk,0,stream>>>(r,l.qw,l.kw,rope,l.keys,l.values,pos+t);
                qsa<<<nh,dk,0,stream>>>(r,l.keys,l.values,pos+t);
            } else {
                convolution<<<width/128,128,0,stream>>>(l.conv,r->inz,l.ker,1,nullptr,r->qkv);
                recurrent<<<heads,hd,0,stream>>>(r,l.recurrent,l.alog,l.dt,l.norm);
            }
        }
        quantize_tile<<<dim3(heads*hd/128,count),128,0,stream>>>(tile,true);
        projected_tile<output::attention><<<n/64,128,0,stream>>>(l.out,tile,count);
        check(hipGetLastError());
    }

    void snapshot(int layer_id, size_t pos) {
        if (opt.audit || (opt.verify && pos+1 == tokens.size())) {
            const size_t slot = opt.audit ? layer_id*opt.capacity()+pos : layer_id;
            check(hipMemcpyAsync(snapshots+slot*width,w->h,width*4,hipMemcpyDeviceToDevice,stream));
        }
    }

    void prefill(const float * src, float * dst, size_t count) {
        rt.upload(prompt_rows,src,count*width*4);
        auto * tile = w;
        for (int i = 0; i < opt.depth; ++i) {
            cache.begin_layer();
            for (size_t pos = 0; pos < count; pos += tile_rows) {
                const int valid = int(std::min<size_t>(tile_rows,count-pos));
                const dim3 grid(width/256,valid);
                if (!i || count > tile_rows) {
                    residuals<true><<<grid,256,0,stream>>>(tile,prompt_rows+pos*width);
                }
                attention_tile(i,int(pos),valid);
                for (int t = 0; t < valid; ++t) {
                    w = tile+t;
                    write_streams<<<width/128,128,0,stream>>>(w);
                    run_moe(i,int(pos)+t);
                    snapshot(i,pos+t);
                }
                w = tile;
                if (i+1 == opt.depth || count > tile_rows) {
                    residuals<false><<<grid,256,0,stream>>>(tile,prompt_rows+pos*width);
                }
                check(hipGetLastError());
            }
        }
        rt.download(dst,prompt_rows,count*width*4);
    }

    // One custom node dispatches the full causal stack. Intermediate block
    // residuals, routes in resident mode and all state updates stay on GPU.
    floats forward(const std::vector<int> & ids, int batch) {
        const size_t start = tokens.size();
        const bool tiled = !start && batch == tile_rows;
        require(!ids.empty() && start+ids.size() <= opt.capacity(), "context overflow");
        floats input(ids.size()*width);
        for (size_t t = 0; t < ids.size(); ++t) {
            require(ids[t] >= 0 && size_t(ids[t]) < reader.tokens().size(), "unknown token ID");
            const auto row = from_bf(reader.slice("token_embd.weight",0,size_t(ids[t])*n*2,n*2));
            for (int j = 0; j < 4; ++j) {
                std::copy(row.begin(),row.end(),input.data()+t*width+j*n);
            }
        }
        tokens.insert(tokens.end(),ids.begin(),ids.end());
        rad1_graph graph(width,width,ids.size(),[&](const float * src, float * dst, size_t count) {
            if (tiled) {
                prefill(src,dst,count);
                return;
            }
            auto run_block = [&](int i, size_t t) {
                if (i == 1) {
                    run_ple(start+t);
                }
                run_attention(block[i],start+t);
                run_moe(i,start+t);
                snapshot(i,start+t);
            };
            if (opt.layer_major() && count > 1) {
                // The same causal order as the CPU control. Consecutive
                // prompt rows can reuse expert pairs from this layer.
                rt.upload(prompt_rows,src,count*width*4);
                for (int i = 0; i < opt.depth; ++i) {
                    cache.begin_layer();
                    for (size_t t = 0; t < count; ++t) {
                        auto * row = prompt_rows+t*width;
                        check(hipMemcpyAsync(w->h,row,width*4,hipMemcpyDeviceToDevice,stream));
                        run_block(i,t);
                        check(hipMemcpyAsync(row,w->h,width*4,hipMemcpyDeviceToDevice,stream));
                    }
                }
                rt.download(dst,prompt_rows,count*width*4);
                return;
            }
            for (size_t t = 0; t < count; ++t) {
                rt.upload(w->h,src+t*width,width*4);
                for (int i = 0; i < opt.depth; ++i) {
                    cache.begin_layer();
                    run_block(i,t);
                }
                rt.download(dst+t*width,w->h,width*4);
            }
        });
        const float * out = graph.run(input.data())+(ids.size()-1)*width;
        validate(tiled);
        floats last(out,out+width);
        for (float v : last) {
            require(std::isfinite(v), "invalid Flash-Next residual");
        }
        return last;
    }

    floats lm(const floats & hidden) {
        rad1_graph graph(width,vocabulary,1,[&](const float * src, float * dst, size_t) {
            rt.upload(w->h,src,width*4);
            hyper(final);
            radgpu::launch_head(head_codes,head_scales,w->x,logits,vocabulary,n,stream);
            profile.mark("head");
            rt.download(dst,logits,vocabulary*4);
        });
        const float * out = graph.run(hidden.data());
        for (int i = 0; i < vocabulary; ++i) {
            require(std::isfinite(out[i]), "invalid Flash-Next logit");
        }
        return floats(out,out+vocabulary);
    }

    // Post-run diagnostics only. Logical order is always layer, token, rank.
    // Read only generated positions if EOS left part of the window unused.
    std::vector<int> logical_routes() {
        const size_t count = tokens.size()*top;
        std::vector<int> ids(opt.depth*count);
        if (tokens.size() == opt.capacity()) {
            rt.download(ids.data(),routes,ids.size()*sizeof(int));
        } else {
            for (int i = 0; i < opt.depth; ++i) {
                rt.download(ids.data()+i*count,routes+i*opt.capacity()*top,count*sizeof(int));
            }
        }
        return ids;
    }

    void compare(const char * field, int l, const floats & cpu, const float * gpu, bool host = false) {
        if (cpu.empty()) {
            return;
        }
        floats buffer;
        if (!host) {
            buffer.resize(cpu.size());
            rt.download(buffer.data(),gpu,cpu.size()*4);
            gpu = buffer.data();
        }
        for (size_t i = 0; i < cpu.size(); ++i) {
            if (!std::isfinite(cpu[i]) || cpu[i] != gpu[i]) {
                std::fprintf(stderr,"mismatch field=%s layer=%d pos=%zu element=%zu cpu=%.9g gpu=%.9g\n",
                             field,l,tokens.size()-1,i,cpu[i],gpu[i]);
                throw std::runtime_error("Flash-Next CPU comparison failed");
            }
        }
    }

    void verify(q38::session & cpu, const std::vector<int> & ids, const floats & scores) {
        const auto result = cpu.forward(ids,false);
        require(cpu.tokens == tokens && result.size() == scores.size(), "wrong CPU comparison shape");
        compare("ple",1,cpu.ple,ple.conv);
        for (int i = 0; i < opt.depth; ++i) {
            const auto & b = block[i];
            const auto & s = cpu.state[i];
            compare("conv",i,s.convolution,b.conv);
            compare("recurrent",i,s.recurrent,b.recurrent);
            compare("keys",i,s.keys,b.keys);
            compare("values",i,s.values,b.values);
            std::vector<int> order(s.routed.size());
            rt.download(order.data(),routes+i*opt.capacity()*top,order.size()*sizeof(int));
            if (!std::equal(order.begin(),order.end(),s.routed.begin())) {
                std::fprintf(stderr,"mismatch field=routes layer=%d pos=%zu\n",i,tokens.size()-1);
                throw std::runtime_error("Flash-Next route mismatch");
            }
            compare("block",i,cpu.checkpoints.at(i),snapshots+i*width);
        }
        compare("output",opt.depth,result,scores.data(),true);
    }
};


// [TAG_RAD1_GPU_BATCH] Storage for a two-pass audit only. Retain the first
// arm on the host. Read exactly the initialized prefix of each KV cache and
// the new residuals after every layer, both before and after the decode.
struct state_audit {
    std::vector<bytes> reference;
    size_t cursor = 0, total = 0;

    void checkpoint(model & m, bool save, size_t count, const floats & logits) {
        auto compare = [&](const char * name, int l, const void * data, size_t size, bool host = false) {
            bytes chunk(size);
            if (host) {
                std::memcpy(chunk.data(),data,size);
            } else {
                m.rt.download(chunk.data(),data,size);
            }
            if (save) {
                total += size;
                reference.push_back(std::move(chunk));
            } else if (chunk != reference.at(cursor++)) {
                std::fprintf(stderr,"GPU audit mismatch field=%s layer=%d pos=%zu\n",name,l,m.tokens.size()-1);
                throw std::runtime_error("prefill audit failed");
            }
        };
        const size_t used = m.tokens.size();
        compare("ple",1,m.ple.conv,9*width*4);
        for (int i = 0; i < m.opt.depth; ++i) {
            const auto & b = m.block[i];
            if (b.conv) {
                compare("conv",i,b.conv,3*width*4);
                compare("recurrent",i,b.recurrent,heads*hd*hd*4);
            } else {
                compare("keys",i,b.keys,used*nkv*dk*4);
                compare("values",i,b.values,used*nkv*dk*4);
            }
            const size_t pos = i*m.opt.capacity();
            compare("routes",i,m.routes+pos*top,used*top*sizeof(int));
            compare("residual",i,m.snapshots+(pos+used-count)*width,count*width*4);
        }
        compare("logits",m.opt.depth,logits.data(),logits.size()*4,true);
    }
};

struct metered_file : std::filebuf {
    size_t bytes = 0;
    std::streamsize xsgetn(char * dst, std::streamsize n) override {
        const auto count = std::filebuf::xsgetn(dst,n);
        bytes += size_t(count);
        return count;
    }
};

double elapsed(clock_type::time_point start) {
    return std::chrono::duration<double>(clock_type::now()-start).count();
}

int number(const string & s) {
    require(!s.empty() && s.size() <= 6 && s.find_first_not_of("0123456789") == string::npos,
            "expected unsigned decimal integer");
    return std::stoi(s);
}

options parse(int argc, char ** argv) {
    options o;
    bool specified = false, explicit_ids = false;
    int count_args = 0;
    for (int i = 1; i < argc; ++i) {
        const string arg = argv[i];
        if (arg == "--layers" && i+1 < argc) {
            o.depth = number(argv[++i]);
        } else if (arg == "--prompt" && i+1 < argc) {
            o.text.set(argv[++i]);
        } else if (arg.rfind("--prompt=",0) == 0) {
            o.text.set(argv[i]+9,true);
        } else if (arg == "--generate" && i+1 < argc) {
            ++count_args;
            o.predict = number(argv[++i]);
        } else if (arg == "--repeat" && i+1 < argc) {
            o.repeats = number(argv[++i]);
        } else if (arg == "--prefill-batch" && i+1 < argc) {
            o.prefill_batch = number(argv[++i]);
        } else if (arg == "--pair-batches") {
            o.paired = true;
        } else if (arg == "--audit-states") {
            o.audit = true;
        } else if (arg == "--selftest-prefill") {
            o.selftest = true;
        } else if (arg == "--cache-pairs" && i+1 < argc) {
            specified = true;
            o.pairs = number(argv[++i]);
        } else if (arg == "--resident") {
            o.resident = true;
        } else if (arg == "--plan") {
            o.plan = true;
        } else if (arg == "--profile") {
            o.profile = true;
        } else if (arg == "--check") {
            o.verify = true;
        } else if ((arg == "--ids" || arg == "--alt-ids") && i+1 < argc) {
            explicit_ids = true;
            string s(argv[++i]);
            require(!s.empty() && s.back() != ',', "empty token");
            std::istringstream input(s);
            auto & selected = arg == "--ids" ? o.prompt : o.alternate;
            selected.clear();
            while (std::getline(input,s,',')) {
                selected.push_back(number(s));
            }
        } else if (!o.path && !arg.empty() && arg.front() != '-') {
            o.path = argv[i];
        } else {
            throw std::invalid_argument("usage: [--layers N] [--prompt TEXT | --ids i,j,... [--alt-ids i,j,...]] "
                                        "[--generate N] [--repeat N] [--profile] "
                                        "[--prefill-batch 1|16] [--pair-batches [--audit-states]] [--selftest-prefill] "
                                        "[--plan] [--check] [--cache-pairs N | --resident] MODEL");
        }
    }
    require(o.text.input.empty() || (!explicit_ids && o.depth == layers && count_args <= 1),
            "--prompt needs the full model without --ids, --alt-ids or duplicate --generate");
    require(o.path && o.depth > 0 && o.depth <= layers && o.predict >= 1 && (o.depth == layers || o.predict == 1) &&
            o.repeats > 0 && o.repeats <= 32 && !o.prompt.empty() && o.prompt.size() <= 64 &&
            o.capacity() <= q38::max_context, "unsupported model, depth, batch, repeat or context");
    require(o.pairs >= top && o.pairs <= 4096 && (!o.resident || (!specified && o.depth == layers)),
            "invalid expert cache");
    require(o.alternate.empty() || (o.repeats >= 3 && o.alternate.size() == o.prompt.size()),
            "mixed routes need equal prompt lengths and at least three runs");
    require(!o.profile || o.predict >= 2, "profiling needs a decode step");
    require(o.prefill_batch == 1 || o.prefill_batch == tile_rows, "unsupported prefill batch");
    require(!o.paired || (o.repeats == (o.audit ? 2 : 6) && !o.profile && !o.verify && o.alternate.empty()),
            "batch pairs need six timing runs or two audits without profile, CPU check or alternate IDs");
    require(!o.audit || (o.paired && o.depth == layers && o.predict == 2),
            "state audit needs a full batch pair with two predictions");
    require(!o.selftest || (o.prefill_batch == tile_rows && o.verify && o.depth == 1 && o.repeats == 1),
            "prefill fixture needs --prefill-batch 16 --check --layers 1 --repeat 1");
    return o;
}

void run(options o) {
    const auto start = clock_type::now();
    metered_file file;
    require(file.open(o.path,std::ios::in | std::ios::binary) != nullptr, "cannot open RAD1 model");
    std::istream input(&file);
    const rad1_reader reader(input,"qwen4exp");
    q38::check_model(reader);
    o.text.encode(reader,o.prompt,std::min<size_t>(64,q38::max_context+1-o.predict));
    const auto plan = preflight(o,reader);
    if (o.plan) {
        std::printf("planned_bytes=%zu cap_bytes=%zu resident=%d\n",plan.estimated,plan.limit,int(o.resident));
        return;
    }
    model m(o,reader,plan);
    auto & rt = m.rt;
    const double setup = elapsed(start);
    std::printf("setup_s=%.6f device_bytes=%zu h2d_bytes=%zu d2h_bytes=%zu setup_read_bytes=%zu "
                "cache_pairs=%d resident=%d limit_bytes=%zu\n",setup,rt.allocated,rt.h2d,rt.d2h,file.bytes,
                o.resident ? layers*choices : o.pairs,int(o.resident),plan.limit);
    std::fflush(stdout);
    if (o.selftest) {
        m.selftest();
    }
    state_audit audit;
    using prediction = std::pair<int,uint64_t>;
    std::array<std::vector<prediction>,2> baseline;
    std::array<std::vector<int>,2> baseline_routes;
    std::vector<uint8_t> seen(o.depth*choices);
    const bool full = o.depth == layers;
    for (int rep = 1; rep <= o.repeats; ++rep) {
        const int batch = o.paired ? q38::paired_batch(o.prefill_batch,rep) : o.prefill_batch;
        const bool alt = !o.alternate.empty() && q38::alternate_run(rep);
        const char label = alt ? 'B' : 'A';
        const bool first = baseline[alt].empty();
        const bool profiling = o.profile && rep == o.repeats;
        std::unique_ptr<q38::session> cpu;
        if (first && o.verify) {
            cpu = std::make_unique<q38::session>(reader,o.depth);
        }
        std::vector<prediction> generated;
        rad1_cli::response answer(o.text);
        auto chunk = alt ? o.alternate : o.prompt;
        size_t read = 0, h2d = 0, d2h = 0;
        double pp = 0, ttft = 0, tg = 0;
        for (int step = 0; step < o.predict; ++step) {
            // Only the last requested decode step gets events. Event setup
            // and the report itself stay outside the per-step timer.
            if (profiling && step == o.predict-1) {
                m.profile.prepare(24*layers,rt.stream);
            }
            const size_t before = file.bytes, up = rt.h2d, down = rt.d2h;
            const auto t = clock_type::now();
            if (!step) {
                m.reset();
            }
            auto row = m.forward(chunk,batch);
            if (!step) {
                pp = elapsed(t);
            }
            if (full) {
                row = m.lm(row);
            }
            const int id = full ? q38::greedy(row,reader.tokens().size()) : -1;
            if (step) {
                tg += elapsed(t);
            } else {
                ttft = elapsed(t);
            }
            read += file.bytes-before;
            h2d += rt.h2d-up;
            d2h += rt.d2h-down;
            generated.emplace_back(id,q38::fingerprint(row));
            if (cpu) {
                m.verify(*cpu,chunk,row);
            }
            if (o.audit) {
                audit.checkpoint(m,rep == 1,chunk.size(),row);
            }
            if (answer.decoder ? answer.push(id) : id == q38::eos_id || id == 248046) {
                break;
            }
            chunk.assign(1,id);
        }
        require(!o.audit || generated.size() == 2, "audit ended before continuation");
        const size_t audit_start = rt.d2h;
        const auto routes = m.logical_routes();
        const q38::route_summary summary(routes,o.depth,choices,seen);
        if (first) {
            baseline[alt] = generated;
            baseline_routes[alt] = routes;
        }
        require(generated == baseline[alt], "warm restart differs from first generation");
        require(routes == baseline_routes[alt], "warm restart changed a route");
        const size_t steps = generated.size()-1;
        std::printf("run=%d layers=%d prompt=%zu ttft_s=%.6f pp_s=%.6f pp_tps=%.6f tg_steps=%zu "
                    "tg_s=%.6f tg_tps=%.6f read_bytes=%zu h2d_bytes=%zu d2h_bytes=%zu hits=%zu misses=%zu "
                    "case=%c unique_pairs=%zu union_pairs=%zu route_hash=%016llx route_d2h_bytes=%zu "
                    "prefill_batch=%d\n",
                    rep,o.depth,o.prompt.size(),ttft,pp,o.prompt.size()/pp,steps,tg,tg ? steps/tg : 0,
                    read,h2d,d2h,m.hits,m.misses,label,summary.unique,summary.cumulative,
                    (unsigned long long)summary.hash,rt.d2h-audit_start,batch);
        if (!o.resident) {
            // Versus streaming every packed reference. The reader also
            // validates the MAD table and the W4NL subscale and 16 levels.
            constexpr size_t wire = sizeof(packed_pair)+65536+4+16*4;
            std::printf("bounded_packed_hits=%zu read_avoided_bytes=%zu h2d_avoided_bytes=%zu\n",
                        m.packed_hits,m.packed_hits*wire,m.packed_hits*sizeof(packed_pair));
        }
        if (full) {
            for (size_t j = 0; j < generated.size(); ++j) {
                std::printf("step=%zu id=%d logits_hash=%016llx\n",j,generated[j].first,
                            (unsigned long long)generated[j].second);
            }
            if (rep == 1) {
                std::printf("cold_ttft_s=%.6f\n",setup+ttft);
            }
        } else {
            std::printf("residual_hash=%016llx\n",(unsigned long long)generated.front().second);
        }
        if (cpu) {
            std::printf("check=exact layers=%d",o.depth);
            if (!o.alternate.empty()) {
                std::printf(" case=%c",label);
            }
            std::putchar('\n');
        }
        if (profiling) {
            require(m.profile.active(), "generation ended before the requested profile step");
            m.profile.report(rep,steps);
        }
        answer.report(rep);
        std::fflush(stdout);
    }
    if (o.audit) {
        require(audit.cursor == audit.reference.size(), "incomplete prefill state comparison");
        std::printf("audit=exact checkpoints=2 bytes=%zu\n",audit.total);
    }
    std::printf("status=ok runs=%d\n",o.repeats);
}

} // namespace flash_gpu

int main(int argc, char ** argv) try {
    flash_gpu::run(flash_gpu::parse(argc,argv));
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr,"Flash-Next HIP: %s\n",e.what());
    return 1;
}
