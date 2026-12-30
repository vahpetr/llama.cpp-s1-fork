#include "rad_umt5_gelu.h"
// libgeneric -- the image generator's ops (docs/OPS.md, "Image generation"): a diffusion transformer's
// adaptive norm and gated residual, the timestep embedding, the per-image latent lanes and the
// flow-matching sampler over them, and the image decoder's convolution, channel norm, resampling
// shortcuts and pixel output.
//
// Each kernel rounds where its libref function does (libref/ref_gen.cpp), and libref rounds where
// the reference model materialises a bf16 tensor. Only reduction order differs (a block sum here,
// a sequential one there), so a sum can land one bf16 step apart.
//
// Image geometry comes from the operands: an image operand is a dense [height, width * channels],
// and the shims read both off its shape, because parameters are fixed at declare and image size
// is per request.
#include "gen_plugin.h"
#include "gen_common.h"
#include "gen_fwht.h"
#include "rad_philox.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int kT = 256;

__device__ __forceinline__ float bfr(float v) { return bf2f(f32_to_bf16(v)); }

// Eight bf16 at a 16-byte-aligned address, widened, and the reverse.
__device__ __forceinline__ void ld8(const uint16_t* p, float* f) {
    const uint4 u = *(const uint4*)p;
    f[0] = bf16w_lo(u.x); f[1] = bf16w_hi(u.x); f[2] = bf16w_lo(u.y); f[3] = bf16w_hi(u.y);
    f[4] = bf16w_lo(u.z); f[5] = bf16w_hi(u.z); f[6] = bf16w_lo(u.w); f[7] = bf16w_hi(u.w);
}
__device__ __forceinline__ void st8(uint16_t* p, const float* f) {
    uint4 u;
    u.x = (uint32_t)f32_to_bf16(f[0]) | ((uint32_t)f32_to_bf16(f[1]) << 16);
    u.y = (uint32_t)f32_to_bf16(f[2]) | ((uint32_t)f32_to_bf16(f[3]) << 16);
    u.z = (uint32_t)f32_to_bf16(f[4]) | ((uint32_t)f32_to_bf16(f[5]) << 16);
    u.w = (uint32_t)f32_to_bf16(f[6]) | ((uint32_t)f32_to_bf16(f[7]) << 16);
    *(uint4*)p = u;
}

// The entry that owns row r of a cu_seqlens partition: linear, because there are a handful.
__device__ __forceinline__ int seq_of(const int* cu, int n_seq, int r) {
    int s = 0;
    while (s + 1 < n_seq && cu[s + 1] <= r) ++s;
    return s;
}

// A sum over the 256 threads, every thread receiving it. `sh` is 8 floats of LDS.
__device__ __forceinline__ float block_sum(float v, float* sh) {
    v = gen_wave_sum32(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.0f;
    #pragma unroll
    for (int i = 0; i < kT / 32; ++i) t += sh[i];
    return t;
}

// ---------------------------------------------------------------------------- ln_mod
// A workgroup a row; mean, then variance about it, in f32 over the bf16 row.
__global__ __launch_bounds__(kT) void ln_mod_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ s, const int* __restrict__ cu,
    uint16_t* __restrict__ y, int n, int n_seq, float eps, int x_ld, int s_ld, int y_ld) {
    __shared__ float sh[kT / 32];
    const int r = blockIdx.x;
    const uint16_t* xr = x + (size_t)r * x_ld;
    float sum = 0.0f;
    for (int i = threadIdx.x * 8; i < n; i += kT * 8) {
        float f[8];
        ld8(xr + i, f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sum += f[j];
    }
    const float mean = block_sum(sum, sh) / (float)n;
    float var = 0.0f;
    for (int i = threadIdx.x * 8; i < n; i += kT * 8) {
        float f[8];
        ld8(xr + i, f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) { const float d = f[j] - mean; var += d * d; }
    }
    const float rs = 1.0f / sqrtf(block_sum(var, sh) / (float)n + eps);
    const uint16_t* sr = s + (size_t)seq_of(cu, n_seq, r) * s_ld;
    uint16_t* yr = y + (size_t)r * y_ld;
    for (int i = threadIdx.x * 8; i < n; i += kT * 8) {
        float f[8], g[8];
        ld8(xr + i, f);
        ld8(sr + i, g);
        #pragma unroll
        for (int j = 0; j < 8; ++j) f[j] = bfr((f[j] - mean) * rs) * bfr(1.0f + g[j]);
        st8(yr + i, f);
    }
}

// ---------------------------------------------------------------------------- gate_add
// `act` 0 gates through bf16(tanh(g)), 1 through g as it is (a gate with no tanh).
__global__ __launch_bounds__(kT) void gate_add_kernel(
    const uint16_t* __restrict__ y, const uint16_t* __restrict__ g, const int* __restrict__ cu,
    uint16_t* __restrict__ x, int n, int n_seq, int y_ld, int g_ld, int x_ld, int act) {
    const int r = blockIdx.x;
    const uint16_t* gr = g + (size_t)seq_of(cu, n_seq, r) * g_ld;
    for (int i = threadIdx.x * 8; i < n; i += kT * 8) {
        float a[8], b[8], c[8];
        ld8(y + (size_t)r * y_ld + i, a);
        ld8(gr + i, b);
        ld8(x + (size_t)r * x_ld + i, c);
        #pragma unroll
        for (int j = 0; j < 8; ++j) c[j] = c[j] + bfr((act ? b[j] : bfr(tanhf(b[j]))) * a[j]);
        st8(x + (size_t)r * x_ld + i, c);
    }
}

// ---------------------------------------------------------------------------- table_add
// y[r, l n + c] = x[r, c] + t[l, c], f32 sum rounded once: one workgroup a (row, table row).
/* The table bf16 or f32 (an f32 bias, as libref adds it: f32 sum, one rounding). */
template <typename TT>
__global__ __launch_bounds__(kT) void table_add_kernel(
    const uint16_t* __restrict__ x, const TT* __restrict__ t, uint16_t* __restrict__ y,
    int n, int L, int x_ld, int y_ld) {
    const int r = blockIdx.x / L, l = blockIdx.x % L;
    for (int i = threadIdx.x * 8; i < n; i += kT * 8) {
        float a[8], b[8];
        ld8(x + (size_t)r * x_ld + i, a);
        if constexpr (sizeof(TT) == 2) {
            ld8(t + (size_t)l * n + i, b);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) b[j] = t[(size_t)l * n + i + j];
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) a[j] += b[j];
        st8(y + (size_t)r * y_ld + (size_t)l * n + i, a);
    }
}

// ---------------------------------------------------------------------------- mix_rows
// y[r, c] = sum_i w[i] x[r k + i, c], f32 in ascending i, rounded once: one workgroup a row.
__global__ __launch_bounds__(kT) void mix_rows_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, uint16_t* __restrict__ y,
    int n, int k, int x_ld, int y_ld) {
    const int r = blockIdx.x;
    for (int i = threadIdx.x * 8; i < n; i += kT * 8) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0}, v[8];
        for (int q = 0; q < k; ++q) {
            const float wq = bf2f(w[q]);
            ld8(x + (size_t)(r * k + q) * x_ld + i, v);
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] += wq * v[j];
        }
        st8(y + (size_t)r * y_ld + i, acc);
    }
}

// ---------------------------------------------------------------------------- chan_stats
// The statistics are rounded on the host side of each thread (cheap: n reads), every step as
// libref rounds it.
__global__ __launch_bounds__(kT) void chan_stats_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ mean,
    const uint16_t* __restrict__ sv, uint16_t* __restrict__ y, int n, int x_ld, int y_ld,
    int var, float eps, int norm) {
    const int r = blockIdx.x;
    for (int i = threadIdx.x * 8; i < n; i += kT * 8) {
        float a[8], mu[8], sd[8];
        ld8(x + (size_t)r * x_ld + i, a);
        ld8(mean + i, mu);
        ld8(sv + i, sd);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float s = var ? bfr(sqrtf(sd[j] + eps)) : sd[j];
            a[j] = norm ? bfr(bfr(a[j] - mu[j]) / s) : bfr(bfr(a[j] * s) + mu[j]);
        }
        st8(y + (size_t)r * y_ld + i, a);
    }
}

// ---------------------------------------------------------------------------- ln_mod_quant_fp8
// gate_add, ln_mod and quant_act_fp8 in one pass over the row: the DiT block's norm in front of
// every quantised linear, with the previous branch's gated residual folded in. Three passes over a
// 16384 x 4096 activation are ~0.9 GB of traffic per norm; this reads the delta and the residual
// and writes the residual and the E4M3 pair. The bf16 norm output is written only when bound.
//
// Bit-identical to the three kernels it replaces: the residual is gate_add's arithmetic rounded to
// bf16 as its store rounds it, mean and variance fold each thread's 8-wide chunks in
// ln_mod_kernel's order through the same block_sum, the norm output is rounded to bf16 before
// quantising, and the codes are gen_q8.h's. A 128-column group is sixteen consecutive lanes, so its
// amax is a half-wave reduction.
//
// HI8 is ln_mod_had_quant_i8g: had_quant_act_i8g's quantiser in place of quant_act_fp8's. The
// bf16-rounded norm output is rotated by the 128-wide Hadamard where it lies, eight columns a lane
// and sixteen lanes a block (strides 1, 2, 4 in the lane, then 8 to 64 across lanes, the order
// gen_fwht_wave takes them in, so the sums are the standalone kernel's), then int8 codes under
// one scale per (row, 128 * SUB): SUB 2 is IQ8R's 256-wide group, a whole wave. `z` receives the
// unrotated norm output. Byte-identical to gate_add, ln_mod and had_quant_act_i8g.
constexpr int kLnqChunks = 4;   // 8-wide chunks a thread keeps: n <= kT * 8 * 4 = 8192

template <bool GATED, bool HI8 = false, int SUB = 1>
__global__ __launch_bounds__(kT) void ln_mod_quant_kernel(
    const uint16_t* __restrict__ yd, const uint16_t* __restrict__ g, const uint16_t* __restrict__ s,
    const int* __restrict__ cu, uint16_t* __restrict__ x, uint8_t* __restrict__ q,
    float* __restrict__ qs, uint16_t* __restrict__ z, int n, int n_seq, float eps, int y_ld,
    int g_ld, int s_ld, int x_ld, int q_ld, int qs_ld, int z_ld) {
    __shared__ float sh[kT / 32];
    const int r = blockIdx.x;
    const int e = seq_of(cu, n_seq, r);
    uint16_t* xr = x + (size_t)r * x_ld;
    float v[kLnqChunks][8];
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < kLnqChunks; ++k) {
        const int i = ((int)threadIdx.x + k * kT) * 8;
        if (i < n) {
            float f[8];
            ld8(xr + i, f);
            if (GATED) {
                float a[8], b[8];
                ld8(yd + (size_t)r * y_ld + i, a);
                ld8(g + (size_t)e * g_ld + i, b);
                #pragma unroll
                for (int j = 0; j < 8; ++j) f[j] = f[j] + bfr(bfr(tanhf(b[j])) * a[j]);
                st8(xr + i, f);
                #pragma unroll
                for (int j = 0; j < 8; ++j) f[j] = bfr(f[j]);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) { v[k][j] = f[j]; sum += f[j]; }
        }
    }
    const float mean = block_sum(sum, sh) / (float)n;
    float var = 0.0f;
    #pragma unroll
    for (int k = 0; k < kLnqChunks; ++k)
        if (((int)threadIdx.x + k * kT) * 8 < n) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) { const float d = v[k][j] - mean; var += d * d; }
        }
    const float rs = 1.0f / sqrtf(block_sum(var, sh) / (float)n + eps);
    const uint16_t* sr = s + (size_t)e * s_ld;
    #pragma unroll
    for (int k = 0; k < kLnqChunks; ++k) {
        const int i = ((int)threadIdx.x + k * kT) * 8;
        if (i >= n) break;
        float gs[8], o[8];
        ld8(sr + i, gs);
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = bfr(bfr((v[k][j] - mean) * rs) * bfr(1.0f + gs[j]));
        if (z) st8(z + (size_t)r * z_ld + i, o);
        if constexpr (HI8) {
            #pragma unroll
            for (int h = 1; h < 8; h <<= 1) {
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    if ((j & h) == 0) {
                        const float a = o[j], b = o[j + h];
                        o[j] = a + b;
                        o[j + h] = a - b;
                    }
            }
            const int lane = (int)threadIdx.x & 31;
            gen_fwht_xstage<8, 1>(o, lane);
            gen_fwht_xstage<8, 2>(o, lane);
            gen_fwht_xstage<8, 4>(o, lane);
            gen_fwht_xstage<8, 8>(o, lane);
        }
        float m = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) m = fmaxf(m, fabsf(o[j]));
        m = fmaxf(m, __shfl_xor(m, 8, 32));
        m = fmaxf(m, __shfl_xor(m, 4, 32));
        m = fmaxf(m, __shfl_xor(m, 2, 32));
        m = fmaxf(m, __shfl_xor(m, 1, 32));
        if constexpr (SUB == 2) m = fmaxf(m, __shfl_xor(m, 16, 32));
        float sc = m > 0.0f ? m * (1.0f / gen_q8_top<HI8>()) : 1.0f;
        float inv = 0.0f;
        if (!(sc > 0.0f) || !isfinite(sc)) { sc = 1.0f; inv = 0.0f; }
        else { inv = 1.0f / sc; }
        if ((threadIdx.x & (16 * SUB - 1)) == 0) qs[(size_t)r * qs_ld + i / (128 * SUB)] = sc;
        *(uint2*)(q + (size_t)r * q_ld + i) =
            make_uint2(gen_q8_pack4<HI8>(o[0], o[1], o[2], o[3], inv),
                       gen_q8_pack4<HI8>(o[4], o[5], o[6], o[7], inv));
    }
}

// ---------------------------------------------------------------------------- timestep_embed
// An output element, bf16 rounded once or f32 as it is.
__device__ __forceinline__ void st1(uint16_t* p, float v) { *p = f32_to_bf16(v); }
__device__ __forceinline__ void st1(float* p, float v) { *p = v; }

template <typename TY>
__global__ __launch_bounds__(kT) void timestep_kernel(
    const float* __restrict__ t, TY* __restrict__ y, int h, float scale, float coef,
    int round, float clamp_min, int y_ld) {
    const int m = blockIdx.x;
    const float tv = fmaxf(t[m], clamp_min);
    const float tt = round == 3 ? bfr(scale * bfr(tv)) : round == 2 ? scale * bfr(tv)
                   : round ? scale * bfr(bfr(tv * scale) / scale) : scale * tv;
    for (int i = threadIdx.x; i < h; i += kT) {
        const float f = expf(coef * (float)i / (float)h);
        const float arg = tt * f;
        st1(y + (size_t)m * y_ld + i, cosf(arg));
        st1(y + (size_t)m * y_ld + h + i, sinf(arg));
    }
}

// The curve form: y[m] is the table [grid, n] f32 at clamp01(max(t[m], clamp_min)) (grid - 1),
// between the two rows around it.
template <typename TY>
__global__ __launch_bounds__(kT) void timestep_curve_kernel(
    const float* __restrict__ t, const float* __restrict__ table, TY* __restrict__ y,
    int grid, int n, float clamp_min, int y_ld) {
    const int m = blockIdx.x;
    if (grid <= 1) {
        for (int i = threadIdx.x; i < n; i += kT)
            st1(y + (size_t)m * y_ld + i, table[i]);
        return;
    }
    const float tv = fmaxf(t[m], clamp_min);
    const float pos = fminf(fmaxf(tv, 0.0f), 1.0f) * (float)(grid - 1);
    float i0f = floorf(pos);
    if (i0f > (float)(grid - 2)) i0f = (float)(grid - 2);   /* as torch clamps it */
    const float fr = pos - i0f;
    const int i0 = (int)i0f;
    for (int i = threadIdx.x; i < n; i += kT) {
        const float a0 = table[(size_t)i0 * n + i];
        const float a1 = table[(size_t)(i0 + 1) * n + i];
        st1(y + (size_t)m * y_ld + i, a0 + fr * (a1 - a0));
    }
}

// ---------------------------------------------------------------------------- row moves
__global__ __launch_bounds__(kT) void gather2_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, const int* __restrict__ idx,
    uint16_t* __restrict__ y, int n, int ra, int rb, int a_ld, int b_ld, int y_ld) {
    const int r = blockIdx.x;
    const int i = idx[r];
    const uint16_t* src = nullptr;
    if (i >= 0 && i < ra) src = a + (size_t)i * a_ld;
    if (i < 0 && -1 - i < rb) src = b + (size_t)(-1 - i) * b_ld;
    for (int c = threadIdx.x * 8; c < n; c += kT * 8)
        *(uint4*)(y + (size_t)r * y_ld + c) = src ? *(const uint4*)(src + c) : make_uint4(0, 0, 0, 0);
}

// The lane copies move 32-bit words: a row is `words` words (64 bf16 latent channels are 32, an
// f32 mask value is one), so one kernel serves every dtype the lanes hold.
__global__ __launch_bounds__(kT) void lane_gather_kernel(
    const uint32_t* __restrict__ src, const int* __restrict__ lane, const int* __restrict__ cu,
    uint32_t* __restrict__ y, int words, int n_seq, int stride, int s_ldw, int y_ldw, int64_t total) {
    const int64_t t = (int64_t)blockIdx.x * kT + threadIdx.x;
    if (t >= total) return;
    const int r = cu[0] + (int)(t / words), w = (int)(t % words);
    if (r >= cu[n_seq]) return;
    const int e = seq_of(cu, n_seq, r);
    const int k = r - cu[e];
    y[(size_t)r * y_ldw + w] = src[((size_t)lane[e] * stride + k) * s_ldw + w];
}

__global__ __launch_bounds__(kT) void lane_store_kernel(
    const uint32_t* __restrict__ src, const int* __restrict__ lane, uint32_t* __restrict__ dst,
    int words, int stride, int s_ldw, int d_ldw, int64_t total) {
    const int64_t t = (int64_t)blockIdx.x * kT + threadIdx.x;
    if (t >= total) return;
    const int r = (int)(t / words), w = (int)(t % words);
    dst[((size_t)lane[blockIdx.y] * stride + r) * d_ldw + w] = src[(size_t)r * s_ldw + w];
}

__global__ __launch_bounds__(kT) void scatter_add_kernel(
    const uint16_t* __restrict__ v, const int* __restrict__ idx, uint16_t* __restrict__ x, int n,
    int v_ld, int x_ld) {
    const int m = blockIdx.x;
    const int r = idx[m];
    if (r < 0) return;
    for (int c = threadIdx.x * 8; c < n; c += kT * 8) {
        float a[8], b[8];
        ld8(v + (size_t)m * v_ld + c, a);
        ld8(x + (size_t)r * x_ld + c, b);
        #pragma unroll
        for (int j = 0; j < 8; ++j) b[j] += a[j];
        st8(x + (size_t)r * x_ld + c, b);
    }
}

// ---------------------------------------------------------------------------- the sampler
// The seed of entry e, low word first.
__device__ __forceinline__ uint64_t seed_of(const uint32_t* seed, int e) {
    return (uint64_t)seed[2 * e] | ((uint64_t)seed[2 * e + 1] << 32);
}

// `TD` is the lane's element: bf16 latents, or f32 ones the sampler keeps in f32.
template <typename TD>
__global__ __launch_bounds__(kT) void randn_lanes_kernel(
    const int* __restrict__ flags, const uint32_t* __restrict__ seed, const int* __restrict__ lane,
    const int* __restrict__ cu, TD* __restrict__ dst, const float* __restrict__ sg,
    const uint16_t* __restrict__ inp, int n, int stride, int d_ld, int i_ld) {
    const int e = blockIdx.y;
    if (!(flags[e] & 1)) return;
    const int64_t i = (int64_t)blockIdx.x * kT + threadIdx.x;
    const int64_t len = cu[e + 1] - cu[e];
    if (i >= len * n) return;
    const int64_t k = i / n, c = i % n;
    float z = rad_philox_normal(seed_of(seed, e), (uint64_t)i);
    // flag 32: the lane's picture latent noised to sigma (libref's ref_randn_lanes).
    if ((flags[e] & 32) && inp) {
        const float s = sg[e];
        z = (1.0f - s) * bf2f(inp[((size_t)lane[e] * stride + k) * i_ld + c]) + s * z;
    }
    st1(dst + ((size_t)lane[e] * stride + k) * d_ld + c, z);
}

__global__ __launch_bounds__(kT) void flow_euler_kernel(
    const uint16_t* __restrict__ v, const float* __restrict__ sg, const float* __restrict__ sgn,
    const float* __restrict__ cfg, const int* __restrict__ pair, const int* __restrict__ lane,
    const int* __restrict__ flags, const uint32_t* __restrict__ seed, const int* __restrict__ cu,
    const uint16_t* __restrict__ inp, const float* __restrict__ mask, uint16_t* __restrict__ st,
    uint16_t* __restrict__ pv, int n, int stride, int v_ld, int i_ld, int st_ld, int pv_ld) {
    const int e = blockIdx.y;
    const int pr = pair[e];
    if (pr == -2) return;
    const int b0 = cu[e];
    const int64_t len = cu[e + 1] - b0;
    const int64_t i = (int64_t)blockIdx.x * kT + threadIdx.x;
    if (i >= len * n) return;
    const int64_t k = i / n, c = i % n;
    const int L = lane[e], f = flags[e];
    const float s = sg[e], sn = sgn[e];
    float vv = bf2f(v[(size_t)(b0 + k) * v_ld + c]);
    if (pr >= 0) {
        const float vn = bf2f(v[(size_t)(cu[pr] + k) * v_ld + c]);
        vv = bfr(vn + bfr(cfg[e] * bfr(vv - vn)));
    }
    const size_t so = ((size_t)L * stride + k) * st_ld + c;
    const float x = bf2f(st[so]);
    if ((f & 4) && pv) pv[((size_t)L * stride + k) * pv_ld + c] = f32_to_bf16(x - s * vv);
    float xn = bfr(x + bfr(bfr(sn - s) * vv));
    if ((f & 2) && inp && mask) {
        const float m = mask[(size_t)L * stride + k];
        const float src = bf2f(inp[((size_t)L * stride + k) * i_ld + c]);
        const float nz = rad_philox_normal(seed_of(seed, e), (uint64_t)i);
        xn = bfr(m * xn + (1.0f - m) * ((1.0f - sn) * src + sn * nz));
    }
    st[so] = f32_to_bf16(xn);
}

__global__ __launch_bounds__(kT) void flow_euler_renorm_kernel(
    const uint16_t* __restrict__ v, const float* __restrict__ sg, const float* __restrict__ sgn,
    const float* __restrict__ cfg, const int* __restrict__ pair, const int* __restrict__ lane,
    const int* __restrict__ flags, const uint32_t* __restrict__ seed, const int* __restrict__ cu,
    const uint16_t* __restrict__ inp, const float* __restrict__ mask, uint16_t* __restrict__ st,
    uint16_t* __restrict__ pv, int n, int stride, int v_ld, int i_ld, int st_ld, int pv_ld) {
    const int e = blockIdx.y;
    const int pr = pair[e];
    if (pr == -2) return;
    const int b0 = cu[e];
    const int64_t len = cu[e + 1] - b0;
    const int64_t k = (int64_t)blockIdx.x * (kT / 32) + (threadIdx.x >> 5);
    if (k >= len) return;
    const int lane_id = (int)threadIdx.x & 31;
    const int L = lane[e], f = flags[e];
    const float s = sg[e], sn = sgn[e], dts = bfr(sn - s), w = cfg[e];
    const int p0 = pr >= 0 ? cu[pr] : 0;
    float scale = 1.0f;
    if (pr >= 0) {
        float nc2 = 0.0f, nm2 = 0.0f;
        for (int c = lane_id; c < n; c += 32) {
            const float vc = bf2f(v[(size_t)(b0 + k) * v_ld + c]);
            const float vn = bf2f(v[(size_t)(p0 + k) * v_ld + c]);
            const float comb = bfr(vn + bfr(w * bfr(vc - vn)));
            nc2 += vc * vc;
            nm2 += comb * comb;
        }
        nc2 = gen_wave_sum32(nc2);
        nm2 = gen_wave_sum32(nm2);
        scale = sqrtf(nc2) / fmaxf(sqrtf(nm2), 1e-12f);
    }
    for (int c = lane_id; c < n; c += 32) {
        float vv = bf2f(v[(size_t)(b0 + k) * v_ld + c]);
        if (pr >= 0) {
            const float vn = bf2f(v[(size_t)(p0 + k) * v_ld + c]);
            const float comb = bfr(vn + bfr(w * bfr(vv - vn)));
            vv = bfr(comb * scale);
        }
        const size_t so = ((size_t)L * stride + k) * st_ld + c;
        const float x = bf2f(st[so]);
        if ((f & 4) && pv) pv[((size_t)L * stride + k) * pv_ld + c] = f32_to_bf16(x - s * vv);
        float xn = bfr(x + bfr(dts * vv));
        if ((f & 2) && inp && mask) {
            const float m = mask[(size_t)L * stride + k];
            const float src = bf2f(inp[((size_t)L * stride + k) * i_ld + c]);
            const float nz = rad_philox_normal(seed_of(seed, e), (uint64_t)(k * n + c));
            xn = bfr(m * xn + (1.0f - m) * ((1.0f - sn) * src + sn * nz));
        }
        st[so] = f32_to_bf16(xn);
    }
}

// ---------------------------------------------------------------------------- kd_input, kd_step
// The k-diffusion sampler over a discrete-time denoiser (libref's ref_kd_input / ref_kd_step): the
// lanes hold x = x0 + sigma eps in f32, a thread one element of one entry, every entry's constants
// computed by each of its threads (a handful of f32 operations beside the element's own).
constexpr int kKdEuler = 0, kKdAncestral = 1, kKdDpm2m = 2;

struct KdConst {
    float s, sn, w, cskip, cout, sup, sdown, ratio, em, c1, c2;
    bool second;
};

__device__ __forceinline__ KdConst kd_const(float s, float sn, float sp, float w, int sampler,
                                            bool first) {
    KdConst k{};
    k.s = s;
    k.sn = sn;
    k.w = w;
    const float s2p = s * s + 1.0f;
    k.cskip = 1.0f / s2p;
    k.cout = s / sqrtf(s2p);
    if (sampler == kKdAncestral) {
        const float s2 = s * s, sn2 = sn * sn;
        const float up2 = sn2 * (s2 - sn2) / s2;
        float sup = sqrtf(up2);
        if (!(sup < sn)) sup = sn;
        const float dn2 = sn2 - sup * sup;
        k.sup = sup;
        k.sdown = sqrtf(dn2 > 0.0f ? dn2 : 0.0f);
    } else if (sampler == kKdDpm2m && sn > 0.0f) {
        const float t = -logf(s), tn = -logf(sn);
        const float h = tn - t;
        k.ratio = sn / s;
        k.em = expm1f(-h);
        if (!first) {
            const float r = (t - (-logf(sp))) / h;
            k.c2 = 1.0f / (2.0f * r);
            k.c1 = 1.0f + k.c2;
            k.second = true;
        }
    }
    return k;
}

__device__ __forceinline__ float kd_den(const KdConst& k, bool v_pred, float x, float o) {
    return v_pred ? x * k.cskip - o * k.cout : x - k.s * o;
}

/* kd_input runs as libref visits the entries: in order, each first-step entry drawing its lane's
 * noise, then writing its own rows of y and its pair's. Entries run as blocks at once, so where
 * two entries' writes meet (a lane two first-step entries draw, rows an entry and the one paired
 * to it both write) the last entry in order must win, not whichever block stored last. */

/* Pass 1: a first-step entry's lane becomes its seed's stream times sqrt(1 + sigma^2), unless a
 * later first-step entry draws the same lane. */
__global__ __launch_bounds__(kT) void kd_init_kernel(
    const float* __restrict__ sg, const int* __restrict__ pair, const int* __restrict__ lane,
    const int* __restrict__ flags, const uint32_t* __restrict__ seed, const int* __restrict__ cu,
    float* __restrict__ st, int n, int stride, int st_ld, int n_seq) {
    const int e = blockIdx.y;
    if (pair[e] == -2 || !(flags[e] & 1)) return;
    for (int f = e + 1; f < n_seq; ++f)
        if (pair[f] != -2 && (flags[f] & 1) && lane[f] == lane[e]) return;
    const int64_t len = cu[e + 1] - cu[e];
    const int64_t i = (int64_t)blockIdx.x * kT + threadIdx.x;
    if (i >= len * n) return;
    const int64_t k = i / n, c = i % n;
    const float s = sg[e];
    st[((size_t)lane[e] * stride + k) * st_ld + c] =
        rad_philox_normal(seed_of(seed, e), (uint64_t)i) * sqrtf(1.0f + s * s);
}

/* Pass 2: entry d's rows of y hold the last writer w of {d, every e paired to d}: w's lane over
 * sqrt(sigma_w^2 + 1). */
__global__ __launch_bounds__(kT) void kd_input_kernel(
    const float* __restrict__ sg, const int* __restrict__ pair, const int* __restrict__ lane,
    const int* __restrict__ cu, const float* __restrict__ st, uint16_t* __restrict__ y, int n,
    int stride, int st_ld, int y_ld, int n_seq) {
    const int d = blockIdx.y;
    int w = -1;
    for (int e = 0; e < n_seq; ++e) {
        const int pr = pair[e];
        if (pr != -2 && (e == d || pr == d)) w = e;
    }
    if (w < 0) return;
    const int64_t len = cu[w + 1] - cu[w];
    if (cu[d + 1] - cu[d] < len) return;
    const int64_t i = (int64_t)blockIdx.x * kT + threadIdx.x;
    if (i >= len * n) return;
    const int64_t k = i / n, c = i % n;
    const float s = sg[w];
    const float x = st[((size_t)lane[w] * stride + k) * st_ld + c];
    y[(size_t)(cu[d] + k) * y_ld + c] = f32_to_bf16(x * (1.0f / sqrtf(s * s + 1.0f)));
}

__global__ __launch_bounds__(kT) void kd_step_kernel(
    const uint16_t* __restrict__ out, const float* __restrict__ sg, const float* __restrict__ sgn,
    const float* __restrict__ sgp, const float* __restrict__ cfg, const int* __restrict__ pair,
    const int* __restrict__ lane, const int* __restrict__ flags, const uint32_t* __restrict__ seed,
    const int* __restrict__ sampler, const int* __restrict__ step, const int* __restrict__ cu,
    float* __restrict__ st, float* __restrict__ hist, float* __restrict__ pv, int n, int stride,
    int o_ld, int st_ld, int h_ld, int pv_ld, int v_pred) {
    const int e = blockIdx.y;
    const int pr = pair[e];
    if (pr == -2) return;
    const int b0 = cu[e];
    const int64_t len = cu[e + 1] - b0;
    const int64_t i = (int64_t)blockIdx.x * kT + threadIdx.x;
    if (i >= len * n) return;
    const int64_t k = i / n, c = i % n;
    const int f = flags[e], sm = sampler[e];
    const KdConst K = kd_const(sg[e], sgn[e], sgp[e], cfg[e], sm, (f & 1) != 0);
    const size_t row = (size_t)lane[e] * stride + k;
    const float x = st[row * st_ld + c];
    float D = kd_den(K, v_pred != 0, x, bf2f(out[(size_t)(b0 + k) * o_ld + c]));
    if (pr >= 0) {
        const float Du = kd_den(K, v_pred != 0, x, bf2f(out[(size_t)(cu[pr] + k) * o_ld + c]));
        D = Du + K.w * (D - Du);
    }
    if ((f & 4) && pv) pv[row * pv_ld + c] = D;
    float xn;
    if (sm == kKdEuler) {
        xn = x + (K.sn - K.s) * ((x - D) / K.s);
    } else if (sm == kKdAncestral) {
        xn = x + ((x - D) / K.s) * (K.sdown - K.s);
        if (K.sn > 0.0f)
            xn += rad_philox_normal_s(seed_of(seed, e), (uint64_t)(uint32_t)(1 + step[e]),
                                      (uint64_t)i) * K.sup;
    } else if (sm != kKdDpm2m) {
        return;
    } else if (K.sn == 0.0f) {
        xn = D;
    } else {
        const float Dd = K.second ? K.c1 * D - K.c2 * hist[row * h_ld + c] : D;
        xn = K.ratio * x - K.em * Dd;
    }
    st[row * st_ld + c] = xn;
    hist[row * h_ld + c] = D;
}

// ---------------------------------------------------------------------------- flow_sampler
// libgeneric's flow_sampler: libref's ref_flow_sampler's arithmetic, the roundings pinned with the
// _rn intrinsics as chan_stats takes them (this backend contracts a multiply into the add it
// feeds by default). The er_sde constants are computed by every thread of the entry, sequentially
// in the same order, so every element of an entry sees the same f64 sums; powf and expf are the
// backend's (a ulp or so from glibc's, absorbed by the bf16 state -- euler_ancestral, which has
// neither, matches libref bit for bit). The _rn macros stand where libref and libavx round in
// their sources -- the one product that could fuse into its add, which libref's
// -ffp-contract=off refuses and libavx pins with kd_keep -- so all three form the same summands;
// what is left apart is the noise_scaler above.
#define FSM(a, b) __fmul_rn((a), (b))
#define FSA(a, b) __fadd_rn((a), (b))
#define FSS(a, b) __fsub_rn((a), (b))
#define FSD(a, b) __fdiv_rn((a), (b))

__device__ __forceinline__ float fs_ld(const uint16_t* p) { return bf2f(*p); }
__device__ __forceinline__ float fs_ld(const float* p) { return *p; }
__device__ __forceinline__ float fs_rd(const uint16_t*, float v) { return bfr(v); }
__device__ __forceinline__ float fs_rd(const float*, float v) { return v; }
__device__ __forceinline__ void fs_st(uint16_t* p, float v) { *p = f32_to_bf16(v); }
__device__ __forceinline__ void fs_st(float* p, float v) { *p = v; }

__device__ __forceinline__ float fs_noise_scaler(float x) {
    return FSM(x, FSA(expf(powf(x, 0.3f)), 10.0f));
}

struct FsConst {
    float l0, l1, dt, lss, a_t, r_alpha, r, ns_t, s, s_u, lm1, lm2;
    int stage;
};

__device__ __forceinline__ FsConst fs_const(float s, float sn, float sp, float spp, int step) {
    FsConst k{};
    k.l0 = FSD(s, FSS(1.0f, s));
    k.l1 = FSD(sn, FSS(1.0f, sn));
    k.dt = FSS(k.l1, k.l0);
    k.lss = FSD(FSS(0.0f, k.dt), 200.0f);
    k.a_t = FSD(sn, k.l1);
    k.r_alpha = FSD(k.a_t, FSD(s, k.l0));
    k.ns_t = fs_noise_scaler(k.l1);
    k.r = FSD(k.ns_t, fs_noise_scaler(k.l0));
    double acc_s = 0.0, acc_su = 0.0;
    for (int j = 0; j < 200; ++j) {
        const float lp = FSA(k.l1, FSM((float)j, k.lss));
        const float nsp = fs_noise_scaler(lp);
        acc_s += 1.0f / nsp;
        acc_su += (lp - k.l0) / nsp;
    }
    k.s = (float)(acc_s * (double)k.lss);
    k.s_u = (float)(acc_su * (double)k.lss);
    k.stage = step < 2 ? step + 1 : 3;
    k.lm1 = sp > 0.0f ? FSD(sp, FSS(1.0f, sp)) : 0.0f;
    k.lm2 = spp > 0.0f ? FSD(spp, FSS(1.0f, spp)) : 0.0f;
    return k;
}

template <typename TV, typename TS>
__global__ __launch_bounds__(kT) void flow_sampler_kernel(
    const TV* __restrict__ v, const float* __restrict__ sg, const float* __restrict__ sgn,
    const float* __restrict__ sgp, const float* __restrict__ spp, const float* __restrict__ cfg,
    const int* __restrict__ pair, const int* __restrict__ lane, const int* __restrict__ flags,
    const uint32_t* __restrict__ seed, const int* __restrict__ sampler, const int* __restrict__ step,
    const int* __restrict__ cu, TS* __restrict__ st, float* __restrict__ hist, TS* __restrict__ pv,
    const uint16_t* __restrict__ inp, const float* __restrict__ mask, int n, int stride, int v_ld,
    int st_ld, int h_ld, int pv_ld, int i_ld, int st_rows) {
    const int e = blockIdx.y;
    const int pr = pair[e];
    if (pr == -2) return;
    const int b0 = cu[e];
    const int64_t len = cu[e + 1] - b0;
    const int64_t i = (int64_t)blockIdx.x * kT + threadIdx.x;
    if (i >= len * n) return;
    const int64_t k = i / n, c = i % n;
    const int f = flags[e], sm = sampler[e], stp = step[e];
    if (sm != 0 && sm != 1 && sm != 3) return; /* an entry's sampler the op does not serve: the
                                                * lane is left alone, as kd_step leaves it */
    const float s = sg[e], sn = sgn[e], w = cfg[e];
    const uint64_t sd = seed_of(seed, e);
    const uint64_t stream = (uint64_t)(uint32_t)(1 + stp);
    const size_t row = (size_t)lane[e] * stride + k;
    const float x = fs_ld(st + row * st_ld + c);
    if (sm == 0) {
        /* ref_flow_euler's step, rounding for rounding. */
        float vv = fs_ld(v + (size_t)(b0 + k) * v_ld + c);
        if (pr >= 0) {
            const float vn = fs_ld(v + (size_t)(cu[pr] + k) * v_ld + c);
            vv = fs_rd(st, FSA(vn, fs_rd(st, FSM(w, fs_rd(st, FSS(vv, vn))))));
        }
        if ((f & 4) && pv) fs_st(pv + row * pv_ld + c, FSS(x, FSM(s, vv)));
        const float dts = fs_rd(st, FSS(sn, s));
        float xn = fs_rd(st, FSA(x, fs_rd(st, FSM(dts, vv))));
        if ((f & 2) && inp && mask) {
            const float m = mask[row];
            const float src = bf2f(inp[row * i_ld + c]);
            const float nz = rad_philox_normal(sd, (uint64_t)(k * n + c));
            const float kept = FSA(FSM(FSS(1.0f, sn), src), FSM(sn, nz));
            xn = fs_rd(st, FSA(FSM(m, xn), FSM(FSS(1.0f, m), kept)));
        }
        fs_st(st + row * st_ld + c, xn);
        return;
    }
    /* The clean estimate, guided in f32 as kd_step takes it. */
    float D = FSS(x, FSM(s, fs_ld(v + (size_t)(b0 + k) * v_ld + c)));
    if (pr >= 0) {
        const float Du = FSS(x, FSM(s, fs_ld(v + (size_t)(cu[pr] + k) * v_ld + c)));
        D = FSA(Du, FSM(w, FSS(D, Du)));
    }
    if ((f & 4) && pv) fs_st(pv + row * pv_ld + c, D);
    float xn;
    float Dd = 0.0f;
    bool dd_valid = false;
    if (sn == 0.0f) {
        xn = D;
    } else if (sm == 1) {
        const float dr = FSA(1.0f, FSS(FSD(sn, s), 1.0f));
        const float sdown = FSM(sn, dr);
        const float a_ip1 = FSS(1.0f, sn);
        const float a_down = FSS(1.0f, sdown);
        const float rc = sqrtf(FSS(FSM(sn, sn), FSD(FSM(FSM(sdown, sdown), FSM(a_ip1, a_ip1)),
                                                 FSM(a_down, a_down))));
        const float ratio = FSD(sdown, s);
        const float x1 = FSA(FSM(ratio, x), FSM(FSS(1.0f, ratio), D));
        const float nz = rad_philox_normal_s(sd, stream, (uint64_t)(k * n + c));
        xn = FSA(FSM(FSD(a_ip1, a_down), x1), FSM(nz, rc));
    } else {
        const FsConst K = fs_const(s, sn, sgp[e], spp[e], stp);
        float xk = FSA(FSM(FSM(K.r_alpha, K.r), x),
                       FSM(FSM(K.a_t, FSS(1.0f, K.r)), D));
        if (K.stage >= 2) {
            Dd = FSS(D, hist[row * h_ld + c]);
            Dd = FSD(Dd, FSS(K.l0, K.lm1));
            dd_valid = true;
            xk = FSA(xk, FSM(FSM(K.a_t, FSA(K.dt, FSM(K.s, K.ns_t))), Dd));
            if (K.stage >= 3) {
                const float Du = FSS(Dd, hist[(size_t)st_rows * h_ld + row * h_ld + c]);
                const float ddu = FSD(FSS(K.l0, K.lm2), 2.0f);
                const float dt2 = FSD(FSM(K.dt, K.dt), 2.0f);
                xk = FSA(xk, FSM(FSM(K.a_t, FSA(dt2, FSM(K.s_u, K.ns_t))), FSD(Du, ddu)));
            }
        }
        const float nz = rad_philox_normal_s(sd, stream, (uint64_t)(k * n + c));
        const float q = FSS(FSM(K.l1, K.l1), FSM(FSM(K.l0, K.l0), FSM(K.r, K.r)));
        const float sq = q > 0.0f ? sqrtf(q) : 0.0f;
        xn = FSA(xk, FSM(FSM(K.a_t, nz), sq));
    }
    if ((f & 2) && inp && mask) {
        const float m = mask[row];
        const float src = bf2f(inp[row * i_ld + c]);
        const float nz = rad_philox_normal(sd, (uint64_t)(k * n + c));
        const float kept = FSA(FSM(FSS(1.0f, sn), src), FSM(sn, nz));
        xn = fs_rd(st, FSA(FSM(m, xn), FSM(FSS(1.0f, m), kept)));
    }
    fs_st(st + row * st_ld + c, xn);
    hist[row * h_ld + c] = D;
    if (dd_valid) hist[(size_t)st_rows * h_ld + row * h_ld + c] = Dd;
}
#undef FSM
#undef FSA
#undef FSS
#undef FSD

// ---------------------------------------------------------------------------- per-channel ops
// The two lists ride in the kernel arguments, whose segment the backend caps at 768 bytes; two
// lists of 64 channels (a latent's) take 512.
constexpr int kChanMax = 64;
struct ChanLists { float mul[kChanMax], add[kChanMax]; };

// `T` is x's and y's element, bf16 or f32. With `rnd` the inner product or difference rounds to
// y's dtype (and the lists were rounded to bf16 by the shim); without it the arithmetic stays f32
// and rounds once into y.
__device__ __forceinline__ float ca_ld(const uint16_t* p, size_t i) { return bf2f(p[i]); }
__device__ __forceinline__ float ca_ld(const float* p, size_t i) { return p[i]; }
__device__ __forceinline__ float ca_rd(const uint16_t*, float v) { return bfr(v); }
__device__ __forceinline__ float ca_rd(const float*, float v) { return v; }
__device__ __forceinline__ void ca_st(uint16_t* p, int64_t i, float v) { p[i] = f32_to_bf16(v); }
__device__ __forceinline__ void ca_st(float* p, int64_t i, float v) { p[i] = v; }

// The element-wise form, any of x, the statistics (TW) and y in bf16 or f32: a latent kept in
// f32, or rows whose pitch the 8-wide kernel cannot take (an encoder's mean channels beside its
// log-variance). Each step rounds to y's dtype as the reference stores it; the explicit _rn
// intrinsics keep the compiler from contracting x s + mean into one fused multiply-add.
template <typename TX, typename TW, typename TY>
__global__ __launch_bounds__(kT) void chan_stats_any_kernel(
    const TX* __restrict__ x, const TW* __restrict__ mean, const TW* __restrict__ sv,
    TY* __restrict__ y, int n, int x_ld, int y_ld, int var, float eps, int norm) {
    const int r = blockIdx.x;
    for (int i = threadIdx.x; i < n; i += kT) {
        const float mu = ca_rd(y, ca_ld(mean, (size_t)i)), v = ca_ld(sv, (size_t)i);
        const float sd = ca_rd(y, var ? __fsqrt_rn(__fadd_rn(v, eps)) : v);
        const float a = ca_ld(x, (size_t)r * x_ld + i);
        ca_st(y, (int64_t)r * y_ld + i,
              norm ? ca_rd(y, __fdiv_rn(ca_rd(y, __fsub_rn(a, mu)), sd))
                   : ca_rd(y, __fadd_rn(ca_rd(y, __fmul_rn(a, sd)), mu)));
    }
}

/* x and y each bf16 or f32, as libref's: the product or difference rounds to y's dtype. */
template <typename TX, typename TY>
__global__ __launch_bounds__(kT) void chan_affine_kernel(
    const TX* __restrict__ x, TY* __restrict__ y, int64_t total, int n, int x_ld, int inv, int rnd,
    ChanLists l) {
    const int64_t i = (int64_t)blockIdx.x * kT + threadIdx.x;
    if (i >= total) return;
    const int c = (int)(i % n);
    const float v = ca_ld(x, (size_t)(i / n) * x_ld + c);
    const float t = inv ? v - l.add[c] : v * l.mul[c];
    const float r = rnd ? ca_rd(y, t) : t;
    ca_st(y, i, inv ? r / l.mul[c] : r + l.add[c]);
}

// A wave a pixel: the sum of squares over its channels, then the three roundings.
__global__ __launch_bounds__(kT) void l2norm_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ g, uint16_t* __restrict__ y,
    int64_t rows, int n, float sq, bool silu, bool round_length) {
    const int64_t r = (int64_t)blockIdx.x * (kT / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= rows) return;
    const uint16_t* xr = x + (size_t)r * n;
    float ss = 0.0f;
    for (int c = lane * 8; c < n; c += 256) {
        float f[8];
        ld8(xr + c, f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) ss += f[j] * f[j];
    }
    const float length = sqrtf(gen_wave_sum32(ss));
    const float clamped = round_length ? (length < 1e-12f ? 1e-12f : length)
                                       : fmaxf(length, 1e-12f);
    const float nrm = round_length ? bfr(clamped) : clamped;
    uint16_t* yr = y + (size_t)r * n;
    for (int c = lane * 8; c < n; c += 256) {
        float f[8], gg[8];
        ld8(xr + c, f);
        ld8(g + c, gg);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = bfr(bfr(bfr(f[j] / nrm) * sq) * gg[j]);
            if (silu) v = v / (1.0f + expf(-v));
            f[j] = v;
        }
        st8(yr + c, f);
    }
}

// y[2r+i, 2c+j, o] += x[r, c, (o * F + off + 2i + j) / rep]
__global__ __launch_bounds__(kT) void d2s_add_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y, int H, int W, int cin, int cout,
    int F, int off, int rep) {
    const int64_t total = (int64_t)4 * H * W * cout;
    const int64_t t = (int64_t)blockIdx.x * kT + threadIdx.x;
    if (t >= total) return;
    const int o = (int)(t % cout);
    const int64_t px = t / cout;
    const int oy = (int)(px / (2 * W)), ox = (int)(px % (2 * W));
    const int ci = (o * F + off + 2 * (oy & 1) + (ox & 1)) / rep;
    const float a = bf2f(x[((size_t)(oy >> 1) * W + (ox >> 1)) * cin + ci]);
    y[t] = f32_to_bf16(bf2f(y[t]) + a);
}

// y[r, c, o] += mean over the group of the dealt 2x2 block (a zero frame counted with ft 2)
__global__ __launch_bounds__(kT) void s2d_avg_add_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y, int H, int W, int cin, int cout,
    int F, int gs, int ft) {
    const int64_t total = (int64_t)H * W * cout;
    const int64_t t = (int64_t)blockIdx.x * kT + threadIdx.x;
    if (t >= total) return;
    const int o = (int)(t % cout);
    const int64_t px = t / cout;
    const int oy = (int)(px / W), ox = (int)(px % W);
    float acc = 0.0f;
    for (int gg = 0; gg < gs; ++gg) {
        const int g = o * gs + gg;
        const int c = g / F, rem = g % F, tt = rem / 4, i = (rem % 4) / 2, j = rem % 2;
        if (ft == 2 && tt == 0) continue;
        acc += bf2f(x[((size_t)(2 * oy + i) * (2 * W) + (2 * ox + j)) * cin + c]);
    }
    y[t] = f32_to_bf16(bf2f(y[t]) + bfr(acc / (float)gs));
}

__global__ __launch_bounds__(kT) void to_rgba8_kernel(const uint16_t* __restrict__ x,
                                                      uint8_t* __restrict__ y, int64_t total) {
    const int64_t i = (int64_t)blockIdx.x * kT + threadIdx.x;
    if (i >= total) return;
    float v = fminf(fmaxf(bf2f(x[i]), -1.0f), 1.0f);
    float u = bfr(bfr(v * 0.5f) + 0.5f);
    u = fminf(fmaxf(u, 0.0f), 1.0f);
    y[i] = (uint8_t)rintf(u * 255.0f);
}

// ---------------------------------------------------------------------------- gelu_quick
// CLIP's quick_gelu, libref's three roundings: a workgroup a row, a thread an element.
template <typename T>
__global__ __launch_bounds__(kT) void gelu_quick_kernel(const T* __restrict__ x, T* __restrict__ y,
                                                        int n, int x_ld, int y_ld) {
    const int r = blockIdx.x;
    for (int c = threadIdx.x; c < n; c += kT) {
        const float v = ca_ld(x, (size_t)r * x_ld + c);
        const float a = ca_rd(y, 1.702f * v);
        /* LLVM 22's AMDGPU code generation miscompiles expf(-a) when `a` was just rounded to
         * bf16 (the bf16 round trip, then the negation): at -O2 and above it returned
         * x * sigmoid(-a) = x - gelu_quick(x) for about half the elements, on gfx908 and gfx1032
         * alike. The IR is right (LLVM 22's IR through LLVM 23's llc is correct), so it is the
         * backend; LLVM 23 fixes it. 0 - a dodges the fold, and gives the same value for every
         * a, since exp(+0) == exp(-0). LLVM 19-21 are untested (they cannot read the LLVM 22
         * device libraries), so every compiler before 23 takes the workaround. */
#if defined(__clang_major__) && __clang_major__ < 23
        const float na = 0.0f - a;
#else
        const float na = -a;
#endif
        const float s = ca_rd(y, 1.0f / (1.0f + expf(na)));
        ca_st(y, (int64_t)r * y_ld + c, v * s);
    }
}

template<bool Umt5>
__global__ __launch_bounds__(kT) void gelu_tanh_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y, int n, int x_ld, int y_ld) {
    const int r = blockIdx.x;
    for (int c = threadIdx.x * 8; c < n; c += kT * 8) {
        float f[8];
        ld8(x + (size_t)r * x_ld + c, f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = f[j];
            if constexpr (Umt5) f[j] = rad_umt5::gelu(v, bfr);
            else f[j] = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
        }
        st8(y + (size_t)r * y_ld + c, f);
    }
}

// ---------------------------------------------------------------------------- im2col_nhwc
// conv2d_nhwc's receptive fields as rows: y[oy Wo + ox][(ci k + i) k + j] = the input at tap
// (i, j) of output pixel (oy, ox), channel ci. A block is a run of IC_TW output pixels of one
// output row and IC_CC input channels: it stages the k input rows those pixels read (through the
// upsample and the zero padding) in LDS channel-major, [cl][i][xw], 16 bytes of NHWC channels a
// load, then writes each pixel's cc k k columns -- one contiguous run of its y row -- VW elements a
// thread, so both the reads and the writes are coalesced. KS is k at compile time (3 and 1), 0 for
// any other. Values are copied bit for bit.
constexpr int IC_TW = 32;
constexpr int IC_CC = 64;

template <int KS, int VW>
__global__ __launch_bounds__(kT) void im2col_nhwc_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y, int Hv, int Wv, int cin, int Wo,
    int k_rt, int stride, int up, int pt, int pl, int64_t x_ld, int64_t y_ld, int vec) {
    GEN_DYN_LDS(uint16_t, ic_lds);
    const int k = KS ? KS : k_rt, kk = k * k;
    const int ox0 = blockIdx.x * IC_TW, oy = blockIdx.y, c0 = blockIdx.z * IC_CC;
    const int cc = min(IC_CC, cin - c0), nq = min(IC_TW, Wo - ox0);
    const int W = (IC_TW - 1) * stride + k;
    const int iy0 = oy * stride - pt, ix0 = ox0 * stride - pl;
    const int sites = k * W;
    const int tid = threadIdx.x;
    if (vec) {
        const int groups = cc >> 3;
        for (int u = tid; u < sites * groups; u += kT) {
            const int g = u % groups, site = u / groups;
            const int i = site / W, xw = site - i * W;
            const int iy = iy0 + i, ix = ix0 + xw;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (iy >= 0 && iy < Hv && ix >= 0 && ix < Wv)
                v = *(const uint4*)(x + (size_t)(iy / up) * x_ld + (size_t)(ix / up) * cin + c0 +
                                    g * 8);
            const uint32_t w4[4] = { v.x, v.y, v.z, v.w };
            #pragma unroll
            for (int e = 0; e < 8; ++e)
                ic_lds[((g * 8 + e) * k + i) * W + xw] =
                    (uint16_t)(e & 1 ? w4[e >> 1] >> 16 : w4[e >> 1] & 0xffffu);
        }
    } else {
        for (int u = tid; u < sites * cc; u += kT) {
            const int cl = u % cc, site = u / cc;
            const int i = site / W, xw = site - i * W;
            const int iy = iy0 + i, ix = ix0 + xw;
            uint16_t v = 0;
            if (iy >= 0 && iy < Hv && ix >= 0 && ix < Wv)
                v = x[(size_t)(iy / up) * x_ld + (size_t)(ix / up) * cin + c0 + cl];
            ic_lds[(cl * k + i) * W + xw] = v;
        }
    }
    __syncthreads();
    /* The block's pixels' runs as one list of VW-element pieces, so every thread stores whatever
     * the run length; a thread's (pixel, piece) advances by the block each pass, without a
     * division. */
    const int span = cc * kk, pieces = span / VW;
    uint16_t* yb = y + (size_t)((int64_t)oy * Wo + ox0) * y_ld + (size_t)c0 * kk;
    int q = tid / pieces, pc = tid - q * pieces;
    for (; q < nq;) {
        const int t = pc * VW;
        uint16_t* yr = yb + (size_t)q * y_ld;
        const int xq = q * stride;
        uint16_t v[VW];
        #pragma unroll
        for (int e = 0; e < VW; ++e) {
            const int te = t + e;
            const int cl = te / kk, r = te - cl * kk, i = r / k, j = r - i * k;
            v[e] = ic_lds[(cl * k + i) * W + xq + j];
        }
        if constexpr (VW == 8)
            *(uint4*)(yr + t) = make_uint4((uint32_t)v[0] | ((uint32_t)v[1] << 16),
                                           (uint32_t)v[2] | ((uint32_t)v[3] << 16),
                                           (uint32_t)v[4] | ((uint32_t)v[5] << 16),
                                           (uint32_t)v[6] | ((uint32_t)v[7] << 16));
        else if constexpr (VW == 4)
            *(uint2*)(yr + t) = make_uint2((uint32_t)v[0] | ((uint32_t)v[1] << 16),
                                           (uint32_t)v[2] | ((uint32_t)v[3] << 16));
        else if constexpr (VW == 2)
            *(uint32_t*)(yr + t) = (uint32_t)v[0] | ((uint32_t)v[1] << 16);
        else
            yr[t] = v[0];
        pc += kT;
        while (pc >= pieces) { pc -= pieces; ++q; }
    }
}

inline unsigned blocks_for(int64_t n) { return (unsigned)((n + kT - 1) / kT); }

inline bool is_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }

// A row-major operand's row count and pitch, with the pitch a multiple of eight elements so a row
// is read 16 bytes at a time.
inline bool rows8(const RadTensor* t, long long n, long long* rows, long long* ld) {
    if (!t || n <= 0 || (n & 7)) return false;
    *ld = gen_rows_pitch(t, n, rows);
    return *ld >= 0 && !(*ld & 7) && !((uintptr_t)t->data & 15);
}

// A dense [H, W * c] image operand.
inline bool image_of(const RadTensor* t, long long c, long long* H, long long* W,
                     bool pitched = false) {
    if (!t || t->rank != 2 || c <= 0 || t->shape[1] % c || t->stride[1] != 1 ||
        (pitched ? t->stride[0] < t->shape[1] : t->stride[0] != t->shape[1]))
        return false;
    *H = t->shape[0];
    *W = t->shape[1] / c;
    return true;
}

// A parameter list of floats, each rounded to bf16 as the reference's bf16 tensor of it, or kept
// in f32 with `bf16` false.
int parse_bf16_list(const char* s, float* out, int max, bool bf16 = true) {
    int n = 0;
    while (s && *s && n < max) {
        char* end = nullptr;
        const double v = std::strtod(s, &end);
        if (end == s) break;
        float f = (float)v;
        if (bf16) {
            uint32_t u;
            std::memcpy(&u, &f, 4);
            u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
            std::memcpy(&f, &u, 4);
        }
        out[n++] = f;
        s = end;
    }
    return n;
}

__global__ __launch_bounds__(kT) void timestep_f64_kernel(
    const float* __restrict__ t, float* __restrict__ y, int half, double max_period, int64_t y_ld) {
    const int m = blockIdx.x;
    const double position = t[m];
    float* out = y + static_cast<int64_t>(m) * y_ld;
    for (int i = threadIdx.x; i < half; i += kT) {
        const double angle = position * pow(max_period, -static_cast<double>(i) / half);
        out[i] = static_cast<float>(cos(angle));
        out[half + i] = static_cast<float>(sin(angle));
    }
}

}  // namespace

// ============================================================== the plugin ABI entry points

static int check_seq_scalars(long long n, long long stride, const RadTensor* cu,
                             const RadTensor* seed, long long* n_seq_out,
                             std::initializer_list<const RadTensor*> scalars) {
    const long long n_seq = gen_numel(cu) - 1;
    if (n <= 0 || stride <= 0 || n_seq <= 0 || gen_numel(seed) < 2 * n_seq) return RAD_E_SHAPE;
    for (const RadTensor* e : scalars)
        if (gen_numel(e) < n_seq) return RAD_E_SHAPE;
    *n_seq_out = n_seq;
    return RAD_OK;
}

static int rad_cu_rows8(const RadArgs* a, const RadTensor* t0, const RadTensor* t1,
                        const RadTensor* cu, const RadTensor* t3, long long* n_out,
                        long long* r0_out, long long* l0_out, long long* l1_out,
                        long long* r3_out, long long* l3_out, long long* n_seq_out) {
    if (!t0 || !t1 || !cu || !t3) return RAD_E_INVAL;
    if (!is_bf16(t0) || !is_bf16(t1) || !is_bf16(t3)) return RAD_E_DTYPE;
    const long long n = gen_geti_or(a, "n", 0);
    long long r0 = 0, l0 = 0, r1 = 0, r3 = 0, l3 = 0;
    if (!rows8(t0, n, &r0, &l0) || !rows8(t3, n, &r3, &l3) || !gen_contig(cu))
        return RAD_E_STRIDE;
    const long long l1 = gen_rows_pitch(t1, n, &r1);
    if (l1 < 0 || (l1 & 7) || ((uintptr_t)t1->data & 15)) return RAD_E_STRIDE;
    const long long n_seq = gen_numel(cu) - 1;
    if (n_seq <= 0 || r1 < n_seq) return RAD_E_SHAPE;
    *n_out = n; *r0_out = r0; *l0_out = l0; *l1_out = l1; *r3_out = r3; *l3_out = l3;
    *n_seq_out = n_seq;
    return RAD_OK;
}

#define IMG_NEED(x) do { const int _s = (x); if (_s != RAD_OK) return GEN_NO(_s); } while (0)

extern "C" int gen_rad_ln_mod(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *sc = gen_opt(a, 1), *cu = gen_opt(a, 2), *y = gen_opt(a, 3);
    long long n, rx, xl, sl, ry, yl, n_seq;
    IMG_NEED(rad_cu_rows8(a, x, sc, cu, y, &n, &rx, &xl, &sl, &ry, &yl, &n_seq));
    if (ry <= 0 || rx < ry) return GEN_NO(RAD_E_SHAPE);
    return gen_emit(s, ln_mod_kernel, dim3((unsigned)ry), dim3(kT), 0, (const uint16_t*)x->data,
                    (const uint16_t*)sc->data, (const int*)cu->data, (uint16_t*)y->data, (int)n,
                    (int)n_seq, (float)gen_getf(a, "eps", 1e-6), (int)xl, (int)sl, (int)yl);
}

static int ln_mod_quant_launch(const RadArgs* a, RadStream s, bool hi8) {
    const RadTensor *y = gen_opt(a, 0), *g = gen_opt(a, 1), *sc = gen_opt(a, 2);
    const RadTensor *cu = gen_opt(a, 3), *x = gen_opt(a, 4), *q = gen_opt(a, 5);
    const RadTensor *qs = gen_opt(a, 6), *z = gen_opt(a, 7);
    if (!sc || !cu || !x || !q || !qs) return GEN_NO(RAD_E_INVAL);
    const bool gated = gen_geti_or(a, "gated", 0) != 0;
    if (gated && (!y || !g)) return GEN_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(sc) || (gated && (!is_bf16(y) || !is_bf16(g))) ||
        (z && !is_bf16(z)) || q->dtype != (hi8 ? RAD_I8 : RAD_F8E4M3) || qs->dtype != RAD_F32)
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), grp = gen_geti_or(a, "group", 0);
    if (n <= 0 || (grp != 128 && !(hi8 && grp == 256)) || n % grp ||
        n > (long long)kT * 8 * kLnqChunks)
        return GEN_NO(RAD_E_SHAPE);
    long long rx = 0, xl = 0, ry = 0, yl = 0, rg = 0, gl = 0, rs = 0, sl = 0, rz = 0, zl = 0;
    long long rq = 0, rqs = 0;
    if (!rows8(x, n, &rx, &xl) || !rows8(sc, n, &rs, &sl) || !gen_contig(cu) ||
        (gated && (!rows8(y, n, &ry, &yl) || !rows8(g, n, &rg, &gl))) ||
        (z && !rows8(z, n, &rz, &zl)))
        return GEN_NO(RAD_E_STRIDE);
    const long long ql = gen_rows_pitch(q, n, &rq), qsl = gen_rows_pitch(qs, n / grp, &rqs);
    if (ql < 0 || (ql & 7) || ((uintptr_t)q->data & 7) || qsl < 0) return GEN_NO(RAD_E_STRIDE);
    const long long n_seq = gen_numel(cu) - 1, rows = rq;
    if (rows <= 0 || n_seq <= 0 || rx < rows || rqs < rows || rs < n_seq ||
        (gated && (ry < rows || rg < n_seq)) || (z && rz < rows))
        return GEN_NO(RAD_E_SHAPE);
    const float eps = (float)gen_getf(a, "eps", 1e-6);
    auto* kern = !hi8 ? (gated ? ln_mod_quant_kernel<true, false, 1> : ln_mod_quant_kernel<false, false, 1>)
               : grp == 256 ? (gated ? ln_mod_quant_kernel<true, true, 2> : ln_mod_quant_kernel<false, true, 2>)
               : (gated ? ln_mod_quant_kernel<true, true, 1> : ln_mod_quant_kernel<false, true, 1>);
    return gen_emit(s, kern, dim3((unsigned)rows), dim3(kT), 0,
                    gated ? (const uint16_t*)y->data : nullptr,
                    gated ? (const uint16_t*)g->data : nullptr, (const uint16_t*)sc->data,
                    (const int*)cu->data, (uint16_t*)x->data, (uint8_t*)q->data, (float*)qs->data,
                    z ? (uint16_t*)z->data : nullptr, (int)n, (int)n_seq, eps, (int)yl, (int)gl,
                    (int)sl, (int)xl, (int)ql, (int)qsl, (int)zl);
}

extern "C" int gen_rad_ln_mod_quant_fp8(const RadArgs* a, RadStream s) {
    return ln_mod_quant_launch(a, s, false);
}

extern "C" int gen_rad_ln_mod_had_quant_i8g(const RadArgs* a, RadStream s) {
    return ln_mod_quant_launch(a, s, true);
}

extern "C" int gen_rad_gate_add(const RadArgs* a, RadStream s) {
    const RadTensor *y = gen_opt(a, 0), *g = gen_opt(a, 1), *cu = gen_opt(a, 2), *x = gen_opt(a, 3);
    long long n, ry, yl, gl, rx, xl, n_seq;
    IMG_NEED(rad_cu_rows8(a, y, g, cu, x, &n, &ry, &yl, &gl, &rx, &xl, &n_seq));
    if (ry <= 0 || rx < ry) return GEN_NO(RAD_E_SHAPE);
    const char* act = gen_gets(a, "act");
    const int none = act && !std::strcmp(act, "none");
    if (!none && act && std::strcmp(act, "tanh")) return GEN_NO(RAD_E_INVAL);
    return gen_emit(s, gate_add_kernel, dim3((unsigned)ry), dim3(kT), 0, (const uint16_t*)y->data,
                    (const uint16_t*)g->data, (const int*)cu->data, (uint16_t*)x->data, (int)n,
                    (int)n_seq, (int)yl, (int)gl, (int)xl, none);
}

extern "C" int gen_rad_table_add(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *t = gen_opt(a, 1), *y = gen_opt(a, 2);
    if (!x || !t || !y) return GEN_NO(RAD_E_INVAL);
    const bool tf = t->dtype == RAD_F32;
    if (!is_bf16(x) || (!tf && !is_bf16(t)) || !is_bf16(y)) return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), L = gen_geti_or(a, "L", 0);
    long long rx = 0, xl = 0, ry = 0, yl = 0;
    if (L <= 0 || !rows8(x, n, &rx, &xl) || !rows8(y, n * L, &ry, &yl) || !gen_contig(t) ||
        ((uintptr_t)t->data & 15))
        return GEN_NO(RAD_E_STRIDE);
    if (ry <= 0 || rx < ry || gen_numel(t) < L * n) return GEN_NO(RAD_E_SHAPE);
    if (tf)
        return gen_emit(s, table_add_kernel<float>, dim3((unsigned)(ry * L)), dim3(kT), 0,
                        (const uint16_t*)x->data, (const float*)t->data, (uint16_t*)y->data,
                        (int)n, (int)L, (int)xl, (int)yl);
    return gen_emit(s, table_add_kernel<uint16_t>, dim3((unsigned)(ry * L)), dim3(kT), 0,
                    (const uint16_t*)x->data, (const uint16_t*)t->data, (uint16_t*)y->data,
                    (int)n, (int)L, (int)xl, (int)yl);
}

extern "C" int gen_rad_mix_rows(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *w = gen_opt(a, 1), *y = gen_opt(a, 2);
    if (!x || !w || !y) return GEN_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(w) || !is_bf16(y)) return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), k = gen_geti_or(a, "k", 0);
    long long rx = 0, xl = 0, ry = 0, yl = 0;
    if (k <= 0 || !rows8(x, n, &rx, &xl) || !rows8(y, n, &ry, &yl) || !gen_contig(w))
        return GEN_NO(RAD_E_STRIDE);
    if (ry <= 0 || rx < ry * k || gen_numel(w) < k) return GEN_NO(RAD_E_SHAPE);
    return gen_emit(s, mix_rows_kernel, dim3((unsigned)ry), dim3(kT), 0, (const uint16_t*)x->data,
                    (const uint16_t*)w->data, (uint16_t*)y->data, (int)n, (int)k, (int)xl, (int)yl);
}

template <typename TX, typename TW, typename TY>
static int chan_stats_any(const RadTensor* x, const RadTensor* mn, const RadTensor* sv,
                          const RadTensor* y, long long rows, long long n, long long xl,
                          long long yl, int var, float eps, int norm, RadStream s) {
    return gen_emit(s, chan_stats_any_kernel<TX, TW, TY>, dim3((unsigned)rows), dim3(kT), 0,
                    (const TX*)x->data, (const TW*)mn->data, (const TW*)sv->data, (TY*)y->data,
                    (int)n, (int)xl, (int)yl, var, eps, norm);
}

extern "C" int gen_rad_chan_stats(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *mn = gen_opt(a, 1), *sv = gen_opt(a, 2), *y = gen_opt(a, 3);
    if (!x || !mn || !sv || !y) return GEN_NO(RAD_E_INVAL);
    const long long n = gen_geti_or(a, "n", 0);
    const char* mode = gen_gets(a, "mode");
    const int norm = mode && !std::strcmp(mode, "norm");
    if (!mode || (!norm && std::strcmp(mode, "denorm"))) return GEN_NO(RAD_E_INVAL);
    auto bf_f32 = [](const RadTensor* t) { return is_bf16(t) || t->dtype == RAD_F32; };
    if (!bf_f32(x) || !bf_f32(y) || !bf_f32(mn) || mn->dtype != sv->dtype || x->dtype != y->dtype)
        return GEN_NO(RAD_E_DTYPE);
    if (n <= 0) return GEN_NO(RAD_E_SHAPE);
    const int var = (int)gen_geti_or(a, "var", 0);
    const float eps = (float)gen_getf(a, "eps", 0.0);
    long long rx = 0, xl = 0, ry = 0, yl = 0;
    if (is_bf16(x) && is_bf16(mn) && rows8(x, n, &rx, &xl) && rows8(y, n, &ry, &yl) &&
        gen_contig(mn) && gen_contig(sv) && !((uintptr_t)mn->data & 15) &&
        !((uintptr_t)sv->data & 15)) {
        if (ry <= 0 || rx < ry || gen_numel(mn) < n || gen_numel(sv) < n)
            return GEN_NO(RAD_E_SHAPE);
        return gen_emit(s, chan_stats_kernel, dim3((unsigned)ry), dim3(kT), 0,
                        (const uint16_t*)x->data, (const uint16_t*)mn->data,
                        (const uint16_t*)sv->data, (uint16_t*)y->data, (int)n, (int)xl, (int)yl,
                        var, eps, norm);
    }
    xl = gen_rows_pitch(x, n, &rx);
    yl = gen_rows_pitch(y, n, &ry);
    if (xl < 0 || yl < 0 || !gen_contig(mn) || !gen_contig(sv)) return GEN_NO(RAD_E_STRIDE);
    if (ry <= 0 || rx < ry || gen_numel(mn) < n || gen_numel(sv) < n) return GEN_NO(RAD_E_SHAPE);
    const bool f = x->dtype == RAD_F32, wf = mn->dtype == RAD_F32;
    if (f) return wf ? chan_stats_any<float, float, float>(x, mn, sv, y, ry, n, xl, yl, var, eps, norm, s)
                     : chan_stats_any<float, uint16_t, float>(x, mn, sv, y, ry, n, xl, yl, var, eps, norm, s);
    return wf ? chan_stats_any<uint16_t, float, uint16_t>(x, mn, sv, y, ry, n, xl, yl, var, eps, norm, s)
              : chan_stats_any<uint16_t, uint16_t, uint16_t>(x, mn, sv, y, ry, n, xl, yl, var, eps, norm, s);
}

extern "C" int gen_rad_timestep_embed(const RadArgs* a, RadStream s) {
    const RadTensor *t = gen_opt(a, 0), *y = gen_opt(a, 1);
    if (!t || !y) return GEN_NO(RAD_E_INVAL);
    if (t->dtype != RAD_F32 || !gen_contig(t) || (!is_bf16(y) && y->dtype != RAD_F32))
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), grid = gen_geti_or(a, "curve", 0);
    if (n <= 0 || (!grid && (n & 1))) return GEN_NO(RAD_E_SHAPE);
    long long ry = 0;
    const long long yl = gen_rows_pitch(y, n, &ry);
    if (yl < 0) return GEN_NO(RAD_E_STRIDE);
    if (ry <= 0 || gen_numel(t) < ry) return GEN_NO(RAD_E_SHAPE);
    const float clamp = (float)gen_getf(a, "clamp_min", 0.0);
    const bool f32 = y->dtype == RAD_F32;
    if (grid > 0) {
        const RadTensor* tab = gen_opt(a, 2);
        if (!tab) return GEN_NO(RAD_E_INVAL);
        if (tab->dtype != RAD_F32 || !gen_contig(tab) || gen_numel(tab) < grid * n)
            return GEN_NO(RAD_E_SHAPE);
        return f32 ? gen_emit(s, timestep_curve_kernel<float>, dim3((unsigned)ry), dim3(kT), 0,
                              (const float*)t->data, (const float*)tab->data, (float*)y->data,
                              (int)grid, (int)n, clamp, (int)yl)
                   : gen_emit(s, timestep_curve_kernel<uint16_t>, dim3((unsigned)ry), dim3(kT), 0,
                              (const float*)t->data, (const float*)tab->data, (uint16_t*)y->data,
                              (int)grid, (int)n, clamp, (int)yl);
    }
    const float mp = (float)gen_getf(a, "max_period", 10000.0);
    const float coef = (float)(-std::log((double)mp));
    const float scale = (float)gen_getf(a, "scale", 1000.0);
    const int round = (int)gen_geti_or(a, "round", 0);
    return f32 ? gen_emit(s, timestep_kernel<float>, dim3((unsigned)ry), dim3(kT), 0,
                          (const float*)t->data, (float*)y->data, (int)(n / 2), scale, coef,
                          round, clamp, (int)yl)
               : gen_emit(s, timestep_kernel<uint16_t>, dim3((unsigned)ry), dim3(kT), 0,
                          (const float*)t->data, (uint16_t*)y->data, (int)(n / 2), scale, coef,
                          round, clamp, (int)yl);
}

extern "C" int gen_rad_gather_rows2(const RadArgs* a, RadStream s) {
    const RadTensor *A = gen_opt(a, 0), *B = gen_opt(a, 1), *idx = gen_opt(a, 2), *y = gen_opt(a, 3);
    if (!A || !B || !idx || !y) return GEN_NO(RAD_E_INVAL);
    if (A->dtype != y->dtype || B->dtype != y->dtype || rad_dtype_bytes(y->dtype, 1) != 2 ||
        idx->dtype != RAD_I32)
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0);
    long long ra = 0, al = 0, rb = 0, bl = 0, ry = 0, yl = 0;
    if (!rows8(A, n, &ra, &al) || !rows8(B, n, &rb, &bl) || !rows8(y, n, &ry, &yl) ||
        !gen_contig(idx))
        return GEN_NO(RAD_E_STRIDE);
    if (ry <= 0 || gen_numel(idx) < ry) return GEN_NO(RAD_E_SHAPE);
    return gen_emit(s, gather2_kernel, dim3((unsigned)ry), dim3(kT), 0, (const uint16_t*)A->data,
                    (const uint16_t*)B->data, (const int*)idx->data, (uint16_t*)y->data, (int)n,
                    (int)ra, (int)rb, (int)al, (int)bl, (int)yl);
}

static bool lane_rows(const RadTensor* t, long long n, long long* rows, long long* ldw,
                      long long* words) {
    if (!t || n <= 0) return false;
    const long long eb = rad_dtype_bytes(t->dtype, 1);
    if (eb <= 0 || (n * eb) % 4) return false;
    const long long ld = gen_rows_pitch(t, n, rows);
    if (ld < 0 || (ld * eb) % 4 || ((uintptr_t)t->data & 3)) return false;
    *ldw = ld * eb / 4;
    *words = n * eb / 4;
    return true;
}

extern "C" int gen_rad_lane_gather(const RadArgs* a, RadStream s) {
    const RadTensor *src = gen_opt(a, 0), *lane = gen_opt(a, 1), *cu = gen_opt(a, 2), *y = gen_opt(a, 3);
    if (!src || !lane || !cu || !y) return GEN_NO(RAD_E_INVAL);
    if (src->dtype != y->dtype) return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), stride = gen_geti_or(a, "stride", 0);
    long long rs = 0, sw = 0, ry = 0, yw = 0, words = 0;
    if (!lane_rows(src, n, &rs, &sw, &words) || !lane_rows(y, n, &ry, &yw, &words) ||
        !gen_contig(lane) || !gen_contig(cu))
        return GEN_NO(RAD_E_STRIDE);
    const long long n_seq = gen_numel(cu) - 1;
    if (stride <= 0 || n_seq <= 0 || gen_numel(lane) < n_seq || ry <= 0) return GEN_NO(RAD_E_SHAPE);
    const long long total = ry * words;
    return gen_emit(s, lane_gather_kernel, dim3(blocks_for(total)), dim3(kT), 0,
                    (const uint32_t*)src->data, (const int*)lane->data, (const int*)cu->data,
                    (uint32_t*)y->data, (int)words, (int)n_seq, (int)stride, (int)sw, (int)yw,
                    (int64_t)total);
}

extern "C" int gen_rad_lane_store(const RadArgs* a, RadStream s) {
    const RadTensor *src = gen_opt(a, 0), *lane = gen_opt(a, 1), *dst = gen_opt(a, 2);
    if (!src || !lane || !dst) return GEN_NO(RAD_E_INVAL);
    if (src->dtype != dst->dtype) return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), stride = gen_geti_or(a, "stride", 0);
    long long rs = 0, sw = 0, rd = 0, dw = 0, words = 0;
    if (!lane_rows(src, n, &rs, &sw, &words) || !lane_rows(dst, n, &rd, &dw, &words) ||
        !gen_contig(lane))
        return GEN_NO(RAD_E_STRIDE);
    const long long nl = gen_numel(lane);
    if (rs <= 0 || rs > stride || nl <= 0) return GEN_NO(RAD_E_SHAPE);
    const long long total = rs * words;
    return gen_emit(s, lane_store_kernel, dim3(blocks_for(total), (unsigned)nl), dim3(kT), 0,
                    (const uint32_t*)src->data, (const int*)lane->data, (uint32_t*)dst->data,
                    (int)words, (int)stride, (int)sw, (int)dw, (int64_t)total);
}

extern "C" int gen_rad_randn_lanes(const RadArgs* a, RadStream s) {
    const RadTensor *fl = gen_opt(a, 0), *seed = gen_opt(a, 1), *lane = gen_opt(a, 2);
    const RadTensor *cu = gen_opt(a, 3), *dst = gen_opt(a, 4), *sg = gen_opt(a, 5);
    const RadTensor *inp = gen_opt(a, 6);
    if (!fl || !seed || !lane || !cu || !dst || (!sg != !inp)) return GEN_NO(RAD_E_INVAL);
    if ((!is_bf16(dst) && dst->dtype != RAD_F32) || (inp && !is_bf16(inp)) ||
        (sg && sg->dtype != RAD_F32))
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), stride = gen_geti_or(a, "stride", 0);
    long long rd = 0, ri = 0, n_seq = 0;
    const long long dl = gen_rows_pitch(dst, n, &rd);
    const long long il = inp ? gen_rows_pitch(inp, n, &ri) : 0;
    if (dl < 0 || il < 0) return GEN_NO(RAD_E_STRIDE);
    IMG_NEED(check_seq_scalars(n, stride, cu, seed, &n_seq, { fl, lane }));
    if (rd < stride || (inp && (ri < rd || gen_numel(sg) < n_seq))) return GEN_NO(RAD_E_SHAPE);
    const dim3 grid(blocks_for(stride * n), (unsigned)n_seq);
    const float* sgp = sg ? (const float*)sg->data : nullptr;
    const uint16_t* ip = inp ? (const uint16_t*)inp->data : nullptr;
    return dst->dtype == RAD_F32
        ? gen_emit(s, randn_lanes_kernel<float>, grid, dim3(kT), 0, (const int*)fl->data,
                   (const uint32_t*)seed->data, (const int*)lane->data, (const int*)cu->data,
                   (float*)dst->data, sgp, ip, (int)n, (int)stride, (int)dl, (int)il)
        : gen_emit(s, randn_lanes_kernel<uint16_t>, grid, dim3(kT), 0, (const int*)fl->data,
                   (const uint32_t*)seed->data, (const int*)lane->data, (const int*)cu->data,
                   (uint16_t*)dst->data, sgp, ip, (int)n, (int)stride, (int)dl, (int)il);
}

extern "C" int gen_rad_flow_euler(const RadArgs* a, RadStream s) {
    const RadTensor *v = gen_opt(a, 0), *sg = gen_opt(a, 1), *sgn = gen_opt(a, 2), *cfg = gen_opt(a, 3);
    const RadTensor *pair = gen_opt(a, 4), *lane = gen_opt(a, 5), *fl = gen_opt(a, 6);
    const RadTensor *seed = gen_opt(a, 7), *cu = gen_opt(a, 8), *inp = gen_opt(a, 9);
    const RadTensor *mask = gen_opt(a, 10), *st = gen_opt(a, 11), *pv = gen_opt(a, 12);
    if (!v || !sg || !sgn || !cfg || !pair || !lane || !fl || !seed || !cu || !st)
        return GEN_NO(RAD_E_INVAL);
    if (!is_bf16(v) || !is_bf16(st) || (pv && !is_bf16(pv)) || (inp && !is_bf16(inp)) ||
        (mask && mask->dtype != RAD_F32))
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), stride = gen_geti_or(a, "stride", 0);
    const long long renorm = gen_geti_or(a, "renorm", 0);
    if (renorm != 0 && renorm != 1) return GEN_NO(RAD_E_INVAL);
    long long rv = 0, rst = 0, rp = 0, ri = 0, n_seq = 0;
    const long long vl = gen_rows_pitch(v, n, &rv), sl = gen_rows_pitch(st, n, &rst);
    const long long pl = pv ? gen_rows_pitch(pv, n, &rp) : 0;
    const long long il = inp ? gen_rows_pitch(inp, n, &ri) : 0;
    if (vl < 0 || sl < 0 || pl < 0 || il < 0) return GEN_NO(RAD_E_STRIDE);
    IMG_NEED(check_seq_scalars(n, stride, cu, seed, &n_seq, { sg, sgn, cfg, pair, lane, fl }));
    if (rst < stride || (pv && rp < rst) || (inp && ri < rst) || (mask && gen_numel(mask) < rst))
        return GEN_NO(RAD_E_SHAPE);
    if (renorm) {
        const unsigned rblocks = (unsigned)((stride + (kT / 32) - 1) / (kT / 32));
        return gen_emit(s, flow_euler_renorm_kernel, dim3(rblocks, (unsigned)n_seq), dim3(kT), 0,
                        (const uint16_t*)v->data, (const float*)sg->data, (const float*)sgn->data,
                        (const float*)cfg->data, (const int*)pair->data, (const int*)lane->data,
                        (const int*)fl->data, (const uint32_t*)seed->data, (const int*)cu->data,
                        inp ? (const uint16_t*)inp->data : nullptr,
                        mask ? (const float*)mask->data : nullptr, (uint16_t*)st->data,
                        pv ? (uint16_t*)pv->data : nullptr, (int)n, (int)stride, (int)vl, (int)il,
                        (int)sl, (int)pl);
    }
    return gen_emit(s, flow_euler_kernel, dim3(blocks_for(stride * n), (unsigned)n_seq), dim3(kT),
                    0, (const uint16_t*)v->data, (const float*)sg->data, (const float*)sgn->data,
                    (const float*)cfg->data, (const int*)pair->data, (const int*)lane->data,
                    (const int*)fl->data, (const uint32_t*)seed->data, (const int*)cu->data,
                    inp ? (const uint16_t*)inp->data : nullptr,
                    mask ? (const float*)mask->data : nullptr, (uint16_t*)st->data,
                    pv ? (uint16_t*)pv->data : nullptr, (int)n, (int)stride, (int)vl, (int)il,
                    (int)sl, (int)pl);
}

extern "C" int gen_rad_kd_input(const RadArgs* a, RadStream s) {
    const RadTensor *sg = gen_opt(a, 0), *pair = gen_opt(a, 1), *lane = gen_opt(a, 2);
    const RadTensor *fl = gen_opt(a, 3), *seed = gen_opt(a, 4), *cu = gen_opt(a, 5);
    const RadTensor *st = gen_opt(a, 6), *y = gen_opt(a, 7);
    if (!sg || !pair || !lane || !fl || !seed || !cu || !st || !y) return GEN_NO(RAD_E_INVAL);
    if (st->dtype != RAD_F32 || !is_bf16(y) || sg->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), stride = gen_geti_or(a, "stride", 0);
    long long rs = 0, ry = 0, n_seq = 0;
    const long long sl = gen_rows_pitch(st, n, &rs), yl = gen_rows_pitch(y, n, &ry);
    if (sl < 0 || yl < 0) return GEN_NO(RAD_E_STRIDE);
    IMG_NEED(check_seq_scalars(n, stride, cu, seed, &n_seq, { sg, pair, lane, fl }));
    if (rs < stride) return GEN_NO(RAD_E_SHAPE);
    const dim3 grid(blocks_for(stride * n), (unsigned)n_seq);
    const int rc = gen_emit(s, kd_init_kernel, grid, dim3(kT), 0, (const float*)sg->data,
                            (const int*)pair->data, (const int*)lane->data, (const int*)fl->data,
                            (const uint32_t*)seed->data, (const int*)cu->data, (float*)st->data,
                            (int)n, (int)stride, (int)sl, (int)n_seq);
    if (rc != RAD_OK) return rc;
    return gen_emit(s, kd_input_kernel, grid, dim3(kT), 0, (const float*)sg->data,
                    (const int*)pair->data, (const int*)lane->data, (const int*)cu->data,
                    (const float*)st->data, (uint16_t*)y->data, (int)n, (int)stride, (int)sl,
                    (int)yl, (int)n_seq);
}

extern "C" int gen_rad_kd_step(const RadArgs* a, RadStream s) {
    const RadTensor *o = gen_opt(a, 0), *sg = gen_opt(a, 1), *sgn = gen_opt(a, 2);
    const RadTensor *sgp = gen_opt(a, 3), *cfg = gen_opt(a, 4), *pair = gen_opt(a, 5);
    const RadTensor *lane = gen_opt(a, 6), *fl = gen_opt(a, 7), *seed = gen_opt(a, 8);
    const RadTensor *smp = gen_opt(a, 9), *stp = gen_opt(a, 10), *cu = gen_opt(a, 11);
    const RadTensor *st = gen_opt(a, 12), *hs = gen_opt(a, 13), *pv = gen_opt(a, 14);
    if (!o || !sg || !sgn || !sgp || !cfg || !pair || !lane || !fl || !seed || !smp || !stp || !cu ||
        !st || !hs)
        return GEN_NO(RAD_E_INVAL);
    if (!is_bf16(o) || st->dtype != RAD_F32 || hs->dtype != RAD_F32 ||
        (pv && pv->dtype != RAD_F32))
        return GEN_NO(RAD_E_DTYPE);
    const char* pred = gen_gets(a, "pred");
    const int v_pred = pred && !std::strcmp(pred, "v");
    if (!v_pred && (!pred || std::strcmp(pred, "eps"))) return GEN_NO(RAD_E_INVAL);
    const long long n = gen_geti_or(a, "n", 0), stride = gen_geti_or(a, "stride", 0);
    long long ro = 0, rs = 0, rh = 0, rp = 0, n_seq = 0;
    const long long ol = gen_rows_pitch(o, n, &ro), sl = gen_rows_pitch(st, n, &rs);
    const long long hl = gen_rows_pitch(hs, n, &rh), pl = pv ? gen_rows_pitch(pv, n, &rp) : 0;
    if (ol < 0 || sl < 0 || hl < 0 || pl < 0) return GEN_NO(RAD_E_STRIDE);
    IMG_NEED(check_seq_scalars(n, stride, cu, seed, &n_seq,
                               { sg, sgn, sgp, cfg, pair, lane, fl, smp, stp }));
    if (rs < stride || rh < rs || (pv && rp < rs)) return GEN_NO(RAD_E_SHAPE);
    return gen_emit(s, kd_step_kernel, dim3(blocks_for(stride * n), (unsigned)n_seq), dim3(kT), 0,
                    (const uint16_t*)o->data, (const float*)sg->data, (const float*)sgn->data,
                    (const float*)sgp->data, (const float*)cfg->data, (const int*)pair->data,
                    (const int*)lane->data, (const int*)fl->data, (const uint32_t*)seed->data,
                    (const int*)smp->data, (const int*)stp->data, (const int*)cu->data,
                    (float*)st->data, (float*)hs->data, pv ? (float*)pv->data : nullptr, (int)n,
                    (int)stride, (int)ol, (int)sl, (int)hl, (int)pl, v_pred);
}

extern "C" int gen_rad_flow_sampler(const RadArgs* a, RadStream s) {
    const RadTensor *v = gen_opt(a, 0), *sg = gen_opt(a, 1), *sgn = gen_opt(a, 2);
    const RadTensor *sgp = gen_opt(a, 3), *spp = gen_opt(a, 4), *cfg = gen_opt(a, 5);
    const RadTensor *pair = gen_opt(a, 6), *lane = gen_opt(a, 7), *fl = gen_opt(a, 8);
    const RadTensor *seed = gen_opt(a, 9), *smp = gen_opt(a, 10), *stp = gen_opt(a, 11);
    const RadTensor *cu = gen_opt(a, 12), *st = gen_opt(a, 13), *hs = gen_opt(a, 14);
    const RadTensor *pv = gen_opt(a, 15);
    const RadTensor *inp = gen_opt(a, 16), *mask = gen_opt(a, 17);
    if (!v || !sg || !sgn || !sgp || !spp || !cfg || !pair || !lane || !fl || !seed || !smp ||
        !stp || !cu || !st || !hs)
        return GEN_NO(RAD_E_INVAL);
    /* The lane and its preview one dtype (bf16 or f32); with f32 state, v may be bf16 or f32;
     * the history f32. */
    const bool stf = st->dtype == RAD_F32, vf = v->dtype == RAD_F32;
    if ((!stf && !is_bf16(st)) || (stf ? (!vf && !is_bf16(v)) : !is_bf16(v)) ||
        hs->dtype != RAD_F32 || (pv && pv->dtype != st->dtype) || (inp && !is_bf16(inp)) ||
        (mask && mask->dtype != RAD_F32))
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), stride = gen_geti_or(a, "stride", 0);
    long long rv = 0, rs = 0, rh = 0, rp = 0, ri = 0, n_seq = 0;
    const long long vl = gen_rows_pitch(v, n, &rv), sl = gen_rows_pitch(st, n, &rs);
    const long long hl = gen_rows_pitch(hs, n, &rh), pl = pv ? gen_rows_pitch(pv, n, &rp) : 0;
    const long long il = inp ? gen_rows_pitch(inp, n, &ri) : 0;
    if (vl < 0 || sl < 0 || hl < 0 || pl < 0 || il < 0 || (mask && !gen_contig(mask)))
        return GEN_NO(RAD_E_STRIDE);
    IMG_NEED(check_seq_scalars(n, stride, cu, seed, &n_seq,
                               { sg, sgn, sgp, spp, cfg, pair, lane, fl, smp, stp }));
    if (rs < stride || rh < 2 * rs || (pv && rp < rs) || (inp && ri < rs) ||
        (mask && gen_numel(mask) < rs))
        return GEN_NO(RAD_E_SHAPE);
    const dim3 grid(blocks_for(stride * n), (unsigned)n_seq);
    const uint16_t* ip = inp ? (const uint16_t*)inp->data : nullptr;
    const float* mp = mask ? (const float*)mask->data : nullptr;
    if (stf) {
        return vf
            ? gen_emit(s, flow_sampler_kernel<float, float>, grid, dim3(kT), 0,
                       (const float*)v->data, (const float*)sg->data, (const float*)sgn->data,
                       (const float*)sgp->data, (const float*)spp->data, (const float*)cfg->data,
                       (const int*)pair->data, (const int*)lane->data, (const int*)fl->data,
                       (const uint32_t*)seed->data, (const int*)smp->data, (const int*)stp->data,
                       (const int*)cu->data, (float*)st->data, (float*)hs->data,
                       pv ? (float*)pv->data : nullptr, ip, mp, (int)n, (int)stride, (int)vl,
                       (int)sl, (int)hl, (int)pl, (int)il, (int)rs)
            : gen_emit(s, flow_sampler_kernel<uint16_t, float>, grid, dim3(kT), 0,
                       (const uint16_t*)v->data, (const float*)sg->data, (const float*)sgn->data,
                       (const float*)sgp->data, (const float*)spp->data, (const float*)cfg->data,
                       (const int*)pair->data, (const int*)lane->data, (const int*)fl->data,
                       (const uint32_t*)seed->data, (const int*)smp->data, (const int*)stp->data,
                       (const int*)cu->data, (float*)st->data, (float*)hs->data,
                       pv ? (float*)pv->data : nullptr, ip, mp, (int)n, (int)stride, (int)vl,
                       (int)sl, (int)hl, (int)pl, (int)il, (int)rs);
    }
    return gen_emit(s, flow_sampler_kernel<uint16_t, uint16_t>, grid, dim3(kT), 0,
                    (const uint16_t*)v->data, (const float*)sg->data, (const float*)sgn->data,
                    (const float*)sgp->data, (const float*)spp->data, (const float*)cfg->data,
                    (const int*)pair->data, (const int*)lane->data, (const int*)fl->data,
                    (const uint32_t*)seed->data, (const int*)smp->data, (const int*)stp->data,
                    (const int*)cu->data, (uint16_t*)st->data, (float*)hs->data,
                    pv ? (uint16_t*)pv->data : nullptr, ip, mp, (int)n, (int)stride, (int)vl,
                    (int)sl, (int)hl, (int)pl, (int)il, (int)rs);
}

extern "C" int gen_rad_chan_affine(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *y = gen_opt(a, 1);
    if (!x || !y) return GEN_NO(RAD_E_INVAL);
    /* x and y each bf16 or f32 (an image filter's bf16 tile into f32 and back). */
    const bool xf = x->dtype == RAD_F32, yf = y->dtype == RAD_F32;
    if ((!xf && !is_bf16(x)) || (!yf && !is_bf16(y))) return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), rnd = gen_geti_or(a, "round", 1);
    if (rnd < 0 || rnd > 1) return GEN_NO(RAD_E_INVAL);
    long long rx = 0;
    const long long xl = n > 0 ? gen_rows_pitch(x, n, &rx) : -1;
    if (xl < 0 || !gen_contig(y)) return GEN_NO(RAD_E_STRIDE);
    ChanLists l{};
    if (n <= 0 || n > kChanMax ||
        parse_bf16_list(gen_gets(a, "mul"), l.mul, kChanMax, rnd != 0) != n ||
        parse_bf16_list(gen_gets(a, "add"), l.add, kChanMax, rnd != 0) != n)
        return GEN_NO(RAD_E_SHAPE);
    const char* mode = gen_gets(a, "mode");
    const int inv = mode && !std::strcmp(mode, "inv");
    if (!inv && mode && std::strcmp(mode, "fma")) return GEN_NO(RAD_E_INVAL);
    const long long total = gen_numel(y);
    if (total <= 0 || total % n || rx * n < total) return GEN_NO(RAD_E_SHAPE);
#define GEN_CA(TX, TY)                                                                             \
    gen_emit(s, chan_affine_kernel<TX, TY>, dim3(blocks_for(total)), dim3(kT), 0,                  \
             (const TX*)x->data, (TY*)y->data, (int64_t)total, (int)n, (int)xl, inv, (int)rnd, l)
    const int rc = xf ? (yf ? GEN_CA(float, float) : GEN_CA(float, uint16_t))
                      : (yf ? GEN_CA(uint16_t, float) : GEN_CA(uint16_t, uint16_t));
#undef GEN_CA
    return rc;
}

/* im2col_nhwc for any other dtype pair (bf16 or f32 x and y; an image filter's first convolution
 * reads its f32 tile) or a dilation: a thread an element of y, column (ci k + i) k + j, as
 * libref's. */
template <typename TX, typename TY>
__global__ __launch_bounds__(kT) void im2col_flt_kernel(
    const TX* __restrict__ x, TY* __restrict__ y, int64_t total, int Hv, int Wv, int cin, int Wo,
    int k, int stride, int up, int dil, int pt, int pl, int64_t x_ld, int64_t y_ld) {
    const int64_t t = (int64_t)blockIdx.x * kT + threadIdx.x;
    if (t >= total) return;
    const int KK = cin * k * k;
    const int64_t p = t / KK;
    const int col = (int)(t - p * KK);
    const int ci = col / (k * k), ij = col - ci * k * k, i = ij / k, j = ij - i * k;
    const int64_t oy = p / Wo, ox = p - oy * Wo;
    const int64_t iy = oy * stride + i * dil - pt, ix = ox * stride + j * dil - pl;
    const bool in = iy >= 0 && iy < Hv && ix >= 0 && ix < Wv;
    const float v = in ? ca_ld(x, (size_t)((iy / up) * x_ld + (ix / up) * cin + ci)) : 0.0f;
    ca_st(y, p * y_ld + col, v);
}

template <int VW>
static auto* im2col_pick(long long k) {
    return k == 3 ? im2col_nhwc_kernel<3, VW> : k == 1 ? im2col_nhwc_kernel<1, VW> : im2col_nhwc_kernel<0, VW>;
}

extern "C" int gen_rad_im2col_nhwc(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *y = gen_opt(a, 1);
    if (!x || !y) return GEN_NO(RAD_E_INVAL);
    const bool xf = x->dtype == RAD_F32, yf = y->dtype == RAD_F32;
    if ((!xf && !is_bf16(x)) || (!yf && !is_bf16(y))) return GEN_NO(RAD_E_DTYPE);
    const long long cin = gen_geti_or(a, "cin", 0), k = gen_geti_or(a, "k", 0);
    const long long stride = gen_geti_or(a, "stride", 1), up = gen_geti_or(a, "up", 1);
    const long long dil = gen_geti_or(a, "dil", 1);
    const char* pad = gen_gets(a, "pad");
    const bool down = pad && !std::strcmp(pad, "down");
    const bool causal = pad && !std::strcmp(pad, "causal");
    if (pad && !down && !causal && std::strcmp(pad, "same")) return GEN_NO(RAD_E_INVAL);
    if (cin <= 0 || k <= 0 || stride <= 0 || up <= 0 || dil <= 0) return GEN_NO(RAD_E_SHAPE);
    /* The LDS-tiled bf16 kernel takes k <= 7, stride and up 1 or 2, no dilation; the rest, and f32
     * operands, take im2col_flt_kernel (RealPLKSR's 17 x 17 kernels, U^2-Net's dilations). */
    const bool flt = xf || yf || k > 7 || stride > 2 || up > 2 || dil > 1;
    long long Hin = 0, Win = 0;
    if (!image_of(x, cin, &Hin, &Win, true)) return GEN_NO(RAD_E_SHAPE);
    const long long Hv = Hin * up, Wv = Win * up, ke = dil * (k - 1) + 1;
    const long long pt = down ? 0 : causal ? ke - 1 : dil * (k / 2);
    const long long pb = down ? 1 : causal ? 0 : dil * (k / 2);
    const long long pl = down ? 0 : dil * (k / 2), pr = down ? 1 : dil * (k / 2);
    const long long Ho = (Hv + pt + pb - ke) / stride + 1, Wo = (Wv + pl + pr - ke) / stride + 1;
    const long long KK = cin * k * k;
    long long rows = 0;
    const long long y_ld = gen_rows_pitch(y, KK, &rows);
    if (y_ld < 0 || y->stride[y->rank - 1] != 1) return GEN_NO(RAD_E_STRIDE);
    if (Ho <= 0 || Wo <= 0 || rows != Ho * Wo || Ho > 65535 || Ho * Wo * y_ld >= (1ll << 40))
        return GEN_NO(RAD_E_SHAPE);
    if (flt) {
        if (x->stride[x->rank - 1] != 1) return GEN_NO(RAD_E_STRIDE);
        const int64_t total = Ho * Wo * KK;
#define GEN_IC(TX, TY)                                                                             \
        gen_emit(s, im2col_flt_kernel<TX, TY>, dim3(blocks_for(total)), dim3(kT), 0,               \
                 (const TX*)x->data, (TY*)y->data, total, (int)Hv, (int)Wv, (int)cin, (int)Wo,     \
                 (int)k, (int)stride, (int)up, (int)dil, (int)pt, (int)pl,                         \
                 (int64_t)x->stride[0], (int64_t)y_ld)
        const int rc = xf ? (yf ? GEN_IC(float, float) : GEN_IC(float, uint16_t))
                          : (yf ? GEN_IC(uint16_t, float) : GEN_IC(uint16_t, uint16_t));
#undef GEN_IC
        return rc;
    }
    const long long tail = cin % IC_CC ? cin % IC_CC : IC_CC;
    const int vec = cin % 8 == 0 && x->stride[0] % 8 == 0 && !((uintptr_t)x->data & 15);
    auto fits = [&](long long vw) {
        return (std::min((long long)IC_CC, cin) * k * k) % vw == 0 && (tail * k * k) % vw == 0 &&
               y_ld % vw == 0 && !((uintptr_t)y->data & (2 * vw - 1));
    };
    const int VW = fits(8) ? 8 : fits(4) ? 4 : fits(2) ? 2 : 1;
    const long long W = (IC_TW - 1) * stride + k;
    const uint32_t lds = (uint32_t)(std::min((long long)IC_CC, cin) * k * W * sizeof(uint16_t));
    const dim3 grid((unsigned)((Wo + IC_TW - 1) / IC_TW), (unsigned)Ho,
                    (unsigned)((cin + IC_CC - 1) / IC_CC));
    auto* kern = VW == 8 ? im2col_pick<8>(k) : VW == 4 ? im2col_pick<4>(k)
               : VW == 2 ? im2col_pick<2>(k) : im2col_pick<1>(k);
    return gen_emit(s, kern, grid, dim3(kT), lds, (const uint16_t*)x->data, (uint16_t*)y->data,
                    (int)Hv, (int)Wv, (int)cin, (int)Wo, (int)k, (int)stride, (int)up, (int)pt,
                    (int)pl, (int64_t)x->stride[0], (int64_t)y_ld, vec);
}

extern "C" int gen_rad_l2norm_chan(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *g = gen_opt(a, 1), *y = gen_opt(a, 2);
    if (!x || !g || !y) return GEN_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(g) || !is_bf16(y)) return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0);
    const char* act = gen_gets(a, "act");
    const int silu = act && !std::strcmp(act, "silu");
    if (!silu && act && std::strcmp(act, "none")) return GEN_NO(RAD_E_INVAL);
    if (n <= 0 || (n & 7) || gen_numel(g) < n) return GEN_NO(RAD_E_SHAPE);
    if (!gen_contig(x) || !gen_contig(y) || ((uintptr_t)x->data & 15) || ((uintptr_t)y->data & 15) ||
        ((uintptr_t)g->data & 15))
        return GEN_NO(RAD_E_STRIDE);
    const long long rows = gen_numel(y) / n;
    if (rows <= 0 || gen_numel(x) < rows * n) return GEN_NO(RAD_E_SHAPE);
    const bool round_length = gen_geti_or(a, "round_length", 0) != 0;
    return gen_emit(s, l2norm_kernel, dim3((unsigned)((rows + kT / 32 - 1) / (kT / 32))), dim3(kT),
                    0, (const uint16_t*)x->data, (const uint16_t*)g->data, (uint16_t*)y->data,
                    (int64_t)rows, (int)n, (float)std::sqrt((double)n), silu != 0, round_length);
}

static int spatial_add_launch(const RadArgs* a, RadStream s, bool s2d) {
    const RadTensor *x = gen_opt(a, 0), *y = gen_opt(a, 1);
    if (!x || !y) return GEN_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(y)) return GEN_NO(RAD_E_DTYPE);
    const long long cin = gen_geti_or(a, "cin", 0), cout = gen_geti_or(a, "cout", 0);
    const long long ft = gen_geti_or(a, "ft", 1);
    long long H = 0, W = 0, H2 = 0, W2 = 0;
    const bool geom = s2d ? (image_of(y, cout, &H, &W) && image_of(x, cin, &H2, &W2))
                          : (image_of(x, cin, &H, &W) && image_of(y, cout, &H2, &W2));
    if ((ft != 1 && ft != 2) || !geom || H2 != 2 * H || W2 != 2 * W) return GEN_NO(RAD_E_SHAPE);
    const long long F = 4 * ft;
    if (s2d) {
        if ((cin * F) % cout) return GEN_NO(RAD_E_SHAPE);
        return gen_emit(s, s2d_avg_add_kernel, dim3(blocks_for(H * W * cout)), dim3(kT), 0,
                        (const uint16_t*)x->data, (uint16_t*)y->data, (int)H, (int)W, (int)cin,
                        (int)cout, (int)F, (int)(cin * F / cout), (int)ft);
    }
    if ((cout * F) % cin) return GEN_NO(RAD_E_SHAPE);
    return gen_emit(s, d2s_add_kernel, dim3(blocks_for(4 * H * W * cout)), dim3(kT), 0,
                    (const uint16_t*)x->data, (uint16_t*)y->data, (int)H, (int)W, (int)cin,
                    (int)cout, (int)F, ft == 2 ? 4 : 0, (int)(cout * F / cin));
}

extern "C" int gen_rad_d2s_add(const RadArgs* a, RadStream s) { return spatial_add_launch(a, s, false); }
extern "C" int gen_rad_s2d_avg_add(const RadArgs* a, RadStream s) { return spatial_add_launch(a, s, true); }

extern "C" int gen_rad_to_rgba8(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *y = gen_opt(a, 1);
    if (!x || !y) return GEN_NO(RAD_E_INVAL);
    if (!is_bf16(x) || y->dtype != RAD_U8) return GEN_NO(RAD_E_DTYPE);
    if (!gen_contig(x) || !gen_contig(y)) return GEN_NO(RAD_E_STRIDE);
    const long long total = gen_numel(y);
    if (total <= 0 || gen_numel(x) < total) return GEN_NO(RAD_E_SHAPE);
    return gen_emit(s, to_rgba8_kernel, dim3(blocks_for(total)), dim3(kT), 0,
                    (const uint16_t*)x->data, (uint8_t*)y->data, (int64_t)total);
}

extern "C" int gen_rad_gelu_quick(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *y = gen_opt(a, 1);
    if (!x || !y) return GEN_NO(RAD_E_INVAL);
    const bool f32 = x->dtype == RAD_F32;
    if ((!is_bf16(x) && !f32) || y->dtype != x->dtype) return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0);
    long long rx = 0, ry = 0;
    const long long xl = gen_rows_pitch(x, n, &rx), yl = gen_rows_pitch(y, n, &ry);
    if (n <= 0 || xl < 0 || yl < 0) return GEN_NO(RAD_E_STRIDE);
    if (ry <= 0 || rx < ry) return GEN_NO(RAD_E_SHAPE);
    return f32 ? gen_emit(s, gelu_quick_kernel<float>, dim3((unsigned)ry), dim3(kT), 0,
                          (const float*)x->data, (float*)y->data, (int)n, (int)xl, (int)yl)
               : gen_emit(s, gelu_quick_kernel<uint16_t>, dim3((unsigned)ry), dim3(kT), 0,
                          (const uint16_t*)x->data, (uint16_t*)y->data, (int)n, (int)xl, (int)yl);
}

template<bool Umt5>
static int launch_gelu_tanh(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *y = gen_opt(a, 1);
    if (!x || !y) return GEN_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(y)) return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0);
    long long rx = 0, xl = 0, ry = 0, yl = 0;
    if (!rows8(x, n, &rx, &xl) || !rows8(y, n, &ry, &yl)) return GEN_NO(RAD_E_STRIDE);
    if (ry <= 0 || rx < ry) return GEN_NO(RAD_E_SHAPE);
    return gen_emit(s, gelu_tanh_kernel<Umt5>, dim3((unsigned)ry), dim3(kT), 0,
                    (const uint16_t*)x->data, (uint16_t*)y->data, (int)n, (int)xl, (int)yl);
}

extern "C" int gen_rad_gelu_tanh(const RadArgs* a, RadStream s) { return launch_gelu_tanh<false>(a, s); }
extern "C" int gen_rad_gelu_umt5(const RadArgs* a, RadStream s) { return launch_gelu_tanh<true>(a, s); }

extern "C" int gen_rad_scatter_add_rows(const RadArgs* a, RadStream s) {
    const RadTensor *v = gen_opt(a, 0), *idx = gen_opt(a, 1), *x = gen_opt(a, 2);
    if (!v || !idx || !x) return GEN_NO(RAD_E_INVAL);
    if (!is_bf16(v) || !is_bf16(x) || idx->dtype != RAD_I32) return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0);
    long long rv = 0, vl = 0, rx = 0, xl = 0;
    if (!rows8(v, n, &rv, &vl) || !rows8(x, n, &rx, &xl) || !gen_contig(idx))
        return GEN_NO(RAD_E_STRIDE);
    if (rv <= 0 || gen_numel(idx) < rv) return GEN_NO(RAD_E_SHAPE);
    return gen_emit(s, scatter_add_kernel, dim3((unsigned)rv), dim3(kT), 0,
                    (const uint16_t*)v->data, (const int*)idx->data, (uint16_t*)x->data, (int)n,
                    (int)vl, (int)xl);
}

extern "C" int gen_rad_timestep_embed_f64(const RadArgs* a, RadStream s) {
    const RadTensor *t = gen_opt(a, 0), *y = gen_opt(a, 1);
    if (!t || !y) return GEN_NO(RAD_E_INVAL);
    if (t->dtype != RAD_F32 || y->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    const int64_t n = gen_geti_or(a, "n", 0);
    const double period = gen_getf(a, "max_period", 10000.0);
    const int64_t rows = y->shape[0], pitch = y->stride[0];
    if (n <= 0 || n > INT32_MAX || (n & 1) || !(period > 0.0) || !std::isfinite(period) ||
        y->rank != 2 || y->shape[1] != n || rows <= 0 || rows > INT32_MAX ||
        (t->rank != 1 && (t->rank != 2 || t->shape[1] != 1)) || t->shape[0] < rows)
        return GEN_NO(RAD_E_SHAPE);
    if ((rows > 1 && t->stride[0] != 1) || y->stride[1] != 1 || pitch < n ||
        pitch > (INT64_MAX / 4 - n) / rows) return GEN_NO(RAD_E_STRIDE);
    return gen_emit(s, timestep_f64_kernel, dim3(static_cast<unsigned>(rows)), dim3(kT), 0,
                    static_cast<const float*>(t->data), static_cast<float*>(y->data),
                    static_cast<int>(n / 2), period, pitch);
}
