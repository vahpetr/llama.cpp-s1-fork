#include "gen_common.h"
// Small encoder ops between GEMMs and attention: gated activation over two operands, QK(V) norm +
// rotary over a fused projection, mean pooling over cu_seqlens segments, bf16 -> f32 widening,
// and the audio tower's ops. As in gen_model_bf16.hip, each kernel equals a libref function:
// reductions accumulate in f32 (seg_mean in f64, as ref does), only the store narrows, and
// transcendentals use the accurate libm forms.
#include "gen_chain.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace {

constexpr uint32_t kThreads = 256;

__device__ __forceinline__ float swap16(float x) {
    return __shfl_xor(x, 16, 32);
}

// ---------------------------------------------------------------------------- act_mul
// ref_act_mul: y = round(act(a)) * b. The activation is rounded to bf16 before the product
// because the unfused pair stores it.
template <int ACT>
__device__ __forceinline__ float act_of(float g) {
    if (ACT == 0) return g / (1.0f + expf(-g));
    if (ACT == 1) return 0.5f * g * (1.0f + erff(g * 0.70710678118654752f));
    if (ACT == 3) return 1.0f / (1.0f + expf(-g));
    if (ACT == 5) return fmaxf(g, 0.0f);
    if (ACT == 4)   // quick_gelu: sigmoid of the bf16-rounded 1.702*g, as the unfused mul stores it
        return 1.0f / (1.0f + expf(-bf2f(f32_to_bf16(g * bf2f(f32_to_bf16(1.702f))))));
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
}

// The row axis is grid-strided: grid y is capped at 65535, and the audio subsampler's
// (time, frequency) rows reach 96000. Row kernels launch min(M, kGridYMax) and loop over the rest.
constexpr uint32_t kGridYMax = 65535;
static inline uint32_t grid_rows(int64_t M) {
    return (uint32_t)(M < (int64_t)kGridYMax ? M : (int64_t)kGridYMax);
}

template <int ACT>
__device__ __forceinline__ void act_mul_body(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, uint16_t* __restrict__ y,
    uint32_t n, uint32_t a_ld, uint32_t b_ld, uint32_t y_ld, uint32_t M) {
    const uint32_t i = blockIdx.x * kThreads + threadIdx.x;
    if (i >= n) return;
    for (uint32_t m = blockIdx.y; m < M; m += gridDim.y) {
        const float g = bf2f(f32_to_bf16(act_of<ACT>(bf2f(a[(size_t)m * a_ld + i]))));
        y[(size_t)m * y_ld + i] = f32_to_bf16(g * bf2f(b[(size_t)m * b_ld + i]));
    }
}

template <int ACT, class CH = GenUnchained>
__global__ __launch_bounds__(kThreads) void act_mul_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, uint16_t* __restrict__ y,
    uint32_t n, uint32_t a_ld, uint32_t b_ld, uint32_t y_ld, uint32_t M) {
    if (CH::on) gen_chain_wait();
    act_mul_body<ACT>(a, b, y, n, a_ld, b_ld, y_ld, M);
    if (CH::on) gen_chain_done();
}

// ---------------------------------------------------------------------------- seg_mean
// ref_seg_mean: row s of y is the mean of x's rows [cu[s], cu[s+1]), summed in f64 and rounded
// once. A workgroup is 32 columns by 8 row lanes; each lane sums every eighth row of its column
// and the eight partial sums meet in LDS. An empty segment writes zeros.
__global__ __launch_bounds__(kThreads) void seg_mean_kernel(
    const uint16_t* __restrict__ x, const int* __restrict__ cu, uint16_t* __restrict__ y,
    uint32_t n, uint32_t x_ld, uint32_t y_ld) {
    __shared__ double part[8][33];
    const uint32_t s = blockIdx.y;
    const uint32_t col = threadIdx.x & 31, rl = threadIdx.x >> 5;
    const uint32_t i = blockIdx.x * 32 + col;
    const int b0 = cu[s], b1 = cu[s + 1];
    double acc = 0.0;
    if (i < n)
        for (int r = b0 + (int)rl; r < b1; r += 8) acc += (double)bf2f(x[(size_t)r * x_ld + i]);
    part[rl][col] = acc;
    __syncthreads();
    if (rl == 0 && i < n) {
        double t = 0.0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) t += part[k][col];
        const int len = b1 - b0;
        y[(size_t)s * y_ld + i] = f32_to_bf16(len > 0 ? (float)(t / (double)len) : 0.0f);
    }
}

// ---------------------------------------------------------------------------- qk_norm_rope
// ref_qk_norm_rope over a fused [q heads | k heads | v heads] row, in place: each q and k head is
// RMS-normed against its gain and rounded to bf16 (the unfused pair stores the norm), then
// rotated; with v_norm each v head is RMS-normed with a unit gain and not rotated.
//
// One workgroup per token, one wave per head, the head in registers. Lane l holds elements
// l, l+32, l+64, ... (neox) or pairs 2l, 2l+1, 2l+64, 2l+65, ... (gptj), so both halves of every
// rotary pair are in one lane: the norm is a wave sum and the rotation needs no exchange. The
// token's sin/cos are computed once into LDS (4 KiB, not an occupancy limit).
//
// Requires head_dim a multiple of 32 and, for neox, rotary_dim / 2 a multiple of 32 (gptj:
// head_dim a multiple of 64); the launcher refuses anything else.
constexpr uint32_t kQkThreads = 256;
constexpr uint32_t kQkMaxHalf = 512;    // rotary pairs a head
constexpr int      kQkMaxE    = 32;     // elements a lane: head_dim up to 1024

/* `blocks` mode sections: pairs per section and the position component each reads. */
struct QkBlocks {
    int n = 0;
    int sec[8] = {};
    int comp[8] = {};
};

// A norm gain element, the gains bf16 or (w_f32) f32; an absent gain is one, without `wadd`.
__device__ __forceinline__ float qk_gain(const void* w, uint32_t e, int w_f32, float wadd) {
    if (!w) return 1.0f;
    return (w_f32 ? ((const float*)w)[e] : bf2f(((const uint16_t*)w)[e])) + wadd;
}

// Element `i` of the positions: an i32 value, or with `pos_f32` an f32 one read as the value it
// holds (a fractional coordinate, such as a video decoder's normalised grid times 2 pi).
__device__ __forceinline__ float qk_pos(const void* pos, int pos_f32, size_t i) {
    return pos_f32 ? ((const float*)pos)[i] : (float)((const int*)pos)[i];
}

// MODE: 0 neox, 1 gptj, 2 blocks. Positions are [M] for the first two and [C, M] (plane stride
// `pplane`) for blocks.
template <int MODE>
__global__ __launch_bounds__(kQkThreads) void qk_norm_rope_kernel(
    uint16_t* __restrict__ qkv, const void* __restrict__ pos, const void* __restrict__ qw,
    const void* __restrict__ kw, uint32_t head_dim, uint32_t n_head, uint32_t n_head_kv,
    uint32_t rot, int v_norm, float theta, float eps, float rscale, float wadd, uint32_t ld,
    QkBlocks blk, uint32_t pplane, int w_f32, int pos_f32) {
    __shared__ float cs_s[kQkMaxHalf], sn_s[kQkMaxHalf];
    const uint32_t m = blockIdx.x;
    const uint32_t n_rope = n_head + n_head_kv;
    const uint32_t n_norm = n_rope + (v_norm ? n_head_kv : 0);
    const uint32_t half = rot / 2;
    uint16_t* row = qkv + (size_t)m * ld;
    const float div = rscale != 0.0f ? rscale : 1.0f;

    if (MODE == 2) {
        // Pair i of section c is the (i - start_c)-th of its block, at theta^(-j / sec[c]).
        for (uint32_t i = threadIdx.x; i < half; i += kQkThreads) {
            int c = 0, s0 = 0;
            while (c + 1 < blk.n && (int)i >= s0 + blk.sec[c]) { s0 += blk.sec[c]; ++c; }
            const float p = qk_pos(pos, pos_f32, (size_t)blk.comp[c] * pplane + m) / div;
            const float inv = 1.0f / powf(theta, (float)((int)i - s0) / (float)blk.sec[c]);
            sincosf(p * inv, &sn_s[i], &cs_s[i]);
        }
    } else {
        const float p = qk_pos(pos, pos_f32, m) / div;
        for (uint32_t i = threadIdx.x; i < half; i += kQkThreads) {
            const float inv = 1.0f / powf(theta, (float)(2 * i) / (float)rot);
            sincosf(p * inv, &sn_s[i], &cs_s[i]);
        }
    }
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int E = (int)(head_dim / 32);
    auto at = [&](int j) -> uint32_t {
        return MODE == 1 ? 64u * (uint32_t)(j >> 1) + 2u * lane + (uint32_t)(j & 1)
                         : lane + 32u * (uint32_t)j;
    };
    for (uint32_t hh = wave; hh < n_norm; hh += kQkThreads / 32) {
        uint16_t* h = row + hh * head_dim;
        float x[kQkMaxE];
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < kQkMaxE; ++j)
            if (j < E) { x[j] = bf2f(h[at(j)]); ss += x[j] * x[j]; }
        ss = gen_wave_sum32(ss);
        const float sc = 1.0f / sqrtf(ss / (float)head_dim + eps);
        const bool is_v = hh >= n_rope;
        const void* w = hh < n_head ? qw : kw;
        #pragma unroll
        for (int j = 0; j < kQkMaxE; ++j)
            if (j < E) {
                const float g = is_v ? 1.0f : qk_gain(w, at(j), w_f32, wadd);
                x[j] = bf2f(f32_to_bf16(x[j] * sc * g));
            }
        if (!is_v) {
            if (MODE == 1) {
                #pragma unroll
                for (int j = 0; j < kQkMaxE; j += 2) {
                    const uint32_t i = at(j) / 2;
                    if (j < E && i < half) {
                        const float x0 = x[j], x1 = x[j + 1];
                        x[j]     = x0 * cs_s[i] - x1 * sn_s[i];
                        x[j + 1] = x0 * sn_s[i] + x1 * cs_s[i];
                    }
                }
            } else if (MODE == 0) {
                const int hj = (int)(half / 32);
                #pragma unroll
                for (int j = 0; j < kQkMaxE / 2; ++j)
                    if (j < hj) {
                        const uint32_t i = lane + 32u * (uint32_t)j;
                        const float x0 = x[j], x1 = x[j + hj];
                        x[j]      = x0 * cs_s[i] - x1 * sn_s[i];
                        x[j + hj] = x0 * sn_s[i] + x1 * cs_s[i];
                    }
            } else {
                // Each section's block starts on a 32-channel slice. A section of 16 pairs is
                // one slice, its partners in the other half-wave; a multiple of 32 pairs keeps
                // both halves of a pair in the lane. (The launcher refuses anything else.)
                int s0 = 0;
                for (int c = 0; c < blk.n; ++c) {
                    const int sec = blk.sec[c], j0 = s0 / 16;
                    if (sec == 16) {
                        #pragma unroll
                        for (int j = 0; j < kQkMaxE; ++j)
                            if (j == j0) {
                                const float mine = x[j], other = swap16(x[j]);
                                const uint32_t i = (uint32_t)s0 + (lane & 15u);
                                x[j] = lane < 16 ? mine * cs_s[i] - other * sn_s[i]
                                                 : other * sn_s[i] + mine * cs_s[i];
                            }
                    } else {
                        const int hj = sec / 32;
                        #pragma unroll
                        for (int j = 0; j < kQkMaxE; ++j)
                            if (j >= j0 && j < j0 + hj) {
                                const uint32_t i = (uint32_t)s0 + lane + 32u * (uint32_t)(j - j0);
                                const float x0 = x[j], x1 = x[j + hj];
                                x[j]      = x0 * cs_s[i] - x1 * sn_s[i];
                                x[j + hj] = x0 * sn_s[i] + x1 * cs_s[i];
                            }
                    }
                    s0 += sec;
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < kQkMaxE; ++j)
            if (j < E) h[at(j)] = f32_to_bf16(x[j]);
    }
}

// Section modes at any head_dim and section size, which the register layout above cannot hold
// (e.g. Gemma 4's vision tower: 72-wide heads, two sections of 18 pairs). One wave per head, one
// lane per rotated pair: sum of squares first, then each lane re-reads its pair, norms, applies
// the gain, rounds (before rotation, as above) and rotates. Channels past `rot` are normed only;
// a v head (v_norm) is normed at unit gain.
//
// `pm` selects the pairing:
//   0  blocks       a section's pairs are (start + j, start + sec + j), its own ladder
//   1  gptj_blocks  a section's pairs are ADJACENT, (start + 2j, start + 2j + 1), its own ladder:
//                   the complex-number form of a 3-axis image rotary (Qwen-Image)
//   2  imrope       NeoX pairs (i, i + rot/2) on one ladder theta^(-2i/rot), the position
//                   component interleaved: 1 where i % 3 == 1 and i < 3 * sec[1], 2 where
//                   i % 3 == 2 and i < 3 * sec[2], 0 elsewhere (Qwen3-VL's text attention)
//   3  axial        NeoX pairs (i, i + rot/2), the rot/2 frequencies in contiguous sections,
//                   section c on its own ladder theta^(-2j/(2 sec[c])) and turned by component c
//                   (a video transformer's or decoder's (t, h, w) rotary). With rank-1 positions
//                   (`pplane` 0) every component is the one position.
//
// `rot` 0 is the norm alone and reads no positions.
__global__ __launch_bounds__(kQkThreads) void qk_norm_rope_any_kernel(
    uint16_t* __restrict__ qkv, const void* __restrict__ pos, const void* __restrict__ qw,
    const void* __restrict__ kw, uint32_t head_dim, uint32_t n_head, uint32_t n_head_kv,
    uint32_t rot, int v_norm, float theta, float eps, float rscale, float wadd, uint32_t ld,
    QkBlocks blk, uint32_t pplane, int pm, int w_f32, int pos_f32) {
    __shared__ float cs_s[kQkMaxHalf], sn_s[kQkMaxHalf];
    __shared__ int   pa_s[kQkMaxHalf], pb_s[kQkMaxHalf];
    const uint32_t m = blockIdx.x;
    const uint32_t n_rope = n_head + n_head_kv;
    const uint32_t n_norm = n_rope + (v_norm ? n_head_kv : 0);
    const uint32_t half = rot / 2;
    uint16_t* row = qkv + (size_t)m * ld;
    const float div = rscale != 0.0f ? rscale : 1.0f;
    for (uint32_t i = threadIdx.x; i < half; i += kQkThreads) {
        if (pm == 2) {
            int c = 0;
            if (i % 3 == 1 && (int)i < 3 * blk.sec[1]) c = 1;
            else if (i % 3 == 2 && (int)i < 3 * blk.sec[2]) c = 2;
            const float p = qk_pos(pos, pos_f32, (size_t)c * pplane + m) / div;
            const float inv = 1.0f / powf(theta, (float)(2 * i) / (float)rot);
            sincosf(p * inv, &sn_s[i], &cs_s[i]);
            pa_s[i] = (int)i;
            pb_s[i] = (int)(i + half);
            continue;
        }
        int c = 0, s0 = 0;
        while (c + 1 < blk.n && (int)i >= s0 + blk.sec[c]) { s0 += blk.sec[c]; ++c; }
        if (pm == 3) {
            const float p = qk_pos(pos, pos_f32, (size_t)c * pplane + m) / div;
            const float inv =
                1.0f / powf(theta, (float)(2 * ((int)i - s0)) / (float)(2 * blk.sec[c]));
            sincosf(p * inv, &sn_s[i], &cs_s[i]);
            pa_s[i] = (int)i;
            pb_s[i] = (int)(i + half);
            continue;
        }
        const float p = qk_pos(pos, pos_f32, (size_t)blk.comp[c] * pplane + m) / div;
        const float inv = 1.0f / powf(theta, (float)((int)i - s0) / (float)blk.sec[c]);
        sincosf(p * inv, &sn_s[i], &cs_s[i]);
        if (pm == 1) {
            pa_s[i] = 2 * (int)i;
            pb_s[i] = 2 * (int)i + 1;
        } else {
            pa_s[i] = 2 * s0 + ((int)i - s0);
            pb_s[i] = pa_s[i] + blk.sec[c];
        }
    }
    __syncthreads();
    const uint32_t lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    for (uint32_t hh = wave; hh < n_norm; hh += kQkThreads / 32) {
        uint16_t* h = row + hh * head_dim;
        float ss = 0.0f;
        for (uint32_t e = lane; e < head_dim; e += 32) { const float v = bf2f(h[e]); ss += v * v; }
        ss = gen_wave_sum32(ss);
        const float sc = 1.0f / sqrtf(ss / (float)head_dim + eps);
        const bool is_v = hh >= n_rope;
        const void* w = hh < n_head ? qw : kw;
        auto nrm = [&](uint32_t e) {
            const float g = is_v ? 1.0f : qk_gain(w, e, w_f32, wadd);
            return bf2f(f32_to_bf16(bf2f(h[e]) * sc * g));
        };
        if (is_v) {
            for (uint32_t e = lane; e < head_dim; e += 32) h[e] = f32_to_bf16(nrm(e));
            continue;
        }
        for (uint32_t i = lane; i < half; i += 32) {
            const uint32_t a = (uint32_t)pa_s[i], b = (uint32_t)pb_s[i];
            const float x0 = nrm(a), x1 = nrm(b);
            h[a] = f32_to_bf16(x0 * cs_s[i] - x1 * sn_s[i]);
            h[b] = f32_to_bf16(x0 * sn_s[i] + x1 * cs_s[i]);
        }
        for (uint32_t e = rot + lane; e < head_dim; e += 32) h[e] = f32_to_bf16(nrm(e));
    }
}

// ---------------------------------------------------------------------------- pool_rows / pool_cols
// ref_pool_rows / ref_pool_cols: mean of k adjacent rows or columns, summed in f32 and rounded to
// y's dtype (bf16, or f32 for pool_rows), then times `mult` and rounded again.
template <bool COLS, typename TY = uint16_t, typename TX = uint16_t>
__global__ __launch_bounds__(kThreads) void pool_kernel(
    const TX* __restrict__ x, TY* __restrict__ y, uint32_t n, uint32_t k, float mult,
    uint32_t x_ld, uint32_t y_ld, uint32_t M, uint32_t nblk_c, uint32_t grid_r) {
    /* 1D flattened grid (nblk_c * grid_r): avoids reading blockIdx.y (TTMP7 on gfx12, where LLVM
     * omits the 16-bit mask when blockIdx.z is unused and upper bits from trap/CWSR state can leak
     * into `r`). */
    const uint32_t bid = blockIdx.x;
    const uint32_t r0  = bid / nblk_c;
    const uint32_t bx  = bid - r0 * nblk_c;
    const uint32_t i   = bx * kThreads + threadIdx.x;
    if (i >= (COLS ? n / k : n)) return;
    for (uint32_t r = r0; r < M; r += grid_r) {
        float acc = 0.0f;
        for (uint32_t j = 0; j < k; ++j) {
            const size_t idx = COLS ? (size_t)r * x_ld + (size_t)i * k + j
                                    : ((size_t)r * k + j) * x_ld + i;
            if constexpr (std::is_same_v<TX, float>) acc += x[idx];
            else acc += bf2f(x[idx]);
        }
        if constexpr (std::is_same_v<TY, float>) {
            y[(size_t)r * y_ld + i] = acc * (1.0f / (float)k) * mult;
        } else {
            const float mean = bf2f(f32_to_bf16(acc * (1.0f / (float)k)));
            y[(size_t)r * y_ld + i] = f32_to_bf16(mean * mult);
        }
    }
}

// ---------------------------------------------------------------------------- point_fourier
// ref_point_fourier: row m of y is [x | sin(x_i f_j) | cos(x_i f_j)], f_j = 2^j (times pi), the
// sines then the cosines each i-major then j; f32 in and out. A thread an output column.
__global__ __launch_bounds__(kThreads) void point_fourier_kernel(
    const float* __restrict__ x, float* __restrict__ y, uint32_t n, uint32_t F, uint32_t pi,
    uint32_t x_ld, uint32_t y_ld, uint32_t M) {
    const uint32_t w = n * (2 * F + 1);
    const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
    if (c >= w) return;
    for (uint32_t r = blockIdx.y; r < M; r += gridDim.y) {
        float v;
        if (c < n) {
            v = x[(size_t)r * x_ld + c];
        } else {
            const uint32_t k = c - n, half = n * F;
            const uint32_t i = (k % half) / F, j = (k % half) % F;
            const float f = pi ? (float)ldexp(3.14159265358979323846, (int)j)
                               : ldexpf(1.0f, (int)j);
            const float t = x[(size_t)r * x_ld + i] * f;
            v = k < half ? sinf(t) : cosf(t);
        }
        y[(size_t)r * y_ld + c] = v;
    }
}

// ---------------------------------------------------------------------------- unary casts & activations
enum { U_WIDEN, U_F16, U_BF16, U_RELU, U_SILU, U_GELU };

template <int OP, typename TX, typename TY, class CH = GenUnchained>
__global__ __launch_bounds__(kThreads) void unary_row_kernel(
    const TX* __restrict__ x, TY* __restrict__ y, uint32_t n, uint32_t x_ld, uint32_t y_ld,
    uint32_t M) {
    if (CH::on) gen_chain_wait_vec();
    const uint32_t i = blockIdx.x * kThreads + threadIdx.x;
    if (i < n) {
        for (uint32_t m = blockIdx.y; m < M; m += gridDim.y) {
            const TX raw = x[(size_t)m * x_ld + i];
            TY out;
            if constexpr (OP == U_WIDEN)     out = bf2f(raw);
            else if constexpr (OP == U_F16)  out = __builtin_bit_cast(uint16_t, (_Float16)bf2f(raw));
            else if constexpr (OP == U_BF16) out = f32_to_bf16(raw);
            else if constexpr (OP == U_RELU) { const float v = bf2f(raw); out = f32_to_bf16(v > 0.0f ? v : 0.0f); }
            else if constexpr (OP == U_SILU) { const float v = bf2f(raw); out = f32_to_bf16(v * (1.0f / (1.0f + expf(-v)))); }
            else                             { const float v = bf2f(raw); out = f32_to_bf16(0.5f * v * (1.0f + erff(v * 0.70710678118654752f))); }
            y[(size_t)m * y_ld + i] = out;
        }
    }
    if (CH::on) gen_chain_done();
}

// The f32 form: f32 in, f32 out or bf16 rounded once. Flat over the extent.
__device__ __forceinline__ void st_act(float* p, float v) { *p = v; }
__device__ __forceinline__ void st_act(uint16_t* p, float v) { *p = f32_to_bf16(v); }

template <typename TY>
__global__ __launch_bounds__(kThreads) void silu_f32_kernel(
    const float* __restrict__ x, TY* __restrict__ y, uint32_t n, uint32_t x_ld, uint32_t y_ld,
    uint64_t total) {
    for (uint64_t t = (uint64_t)blockIdx.x * kThreads + threadIdx.x; t < total;
         t += (uint64_t)gridDim.x * kThreads) {
        const uint64_t m = t / n;
        const uint32_t i = (uint32_t)(t - m * n);
        const float v = x[m * x_ld + i];
        st_act(y + m * y_ld + i, v * (1.0f / (1.0f + expf(-v))));
    }
}

// ref_clamp: the two bounds are one-element weights, bf16 or f32.
__global__ __launch_bounds__(kThreads) void clamp_kernel(
    const uint16_t* __restrict__ x, const void* __restrict__ lo, const void* __restrict__ hi,
    int b_f32, uint16_t* __restrict__ y, uint32_t n, uint32_t x_ld, uint32_t y_ld, uint32_t M) {
    const uint32_t i = blockIdx.x * kThreads + threadIdx.x;
    if (i >= n) return;
    const float l = b_f32 ? ((const float*)lo)[0] : bf2f(((const uint16_t*)lo)[0]);
    const float h = b_f32 ? ((const float*)hi)[0] : bf2f(((const uint16_t*)hi)[0]);
    for (uint32_t m = blockIdx.y; m < M; m += gridDim.y) {
        float v = bf2f(x[(size_t)m * x_ld + i]);
        v = v < l ? l : v;
        v = v > h ? h : v;
        y[(size_t)m * y_ld + i] = f32_to_bf16(v);
    }
}

struct ConvGeom {
    int W, cin, cout, kh, kw, st, pad, cdiv, vst, Wo, S;
    int sw;     /* the width's stride: `stride_w`, else `stride` */
    int grp;    /* `groups`: 1 is a full convolution, cin a depthwise one */
    int tl;     /* the weight is [cout, cin, kw, kh]: time last */
    int gelu;   /* the epilogue's activation */
};

// The input channels one group has: `cin` for a full convolution, 1 for a depthwise one. The
// weight is [cout, this, kh, kw] either way.
__device__ __forceinline__ int conv_cg(const ConvGeom& g) { return g.cin / g.grp; }

// Kernel tap (i over time, j over width) of channel pair (co, ci), ci relative to the group this
// output channel belongs to, in either weight layout; the next input channel is kh * kw further on
// in both.
__device__ __forceinline__ size_t conv_w(const ConvGeom& g, int co, int ci, int i, int j) {
    const size_t cg = (size_t)conv_cg(g);
    return g.tl ? (((size_t)co * cg + ci) * g.kw + j) * g.kh + i
                : (((size_t)co * cg + ci) * g.kh + i) * g.kw + j;
}

// The input channel an output channel's group starts at: output channels are contiguous within a
// group, as they are in PyTorch's grouped convolution.
__device__ __forceinline__ int conv_xo(const ConvGeom& g, int co) {
    return (co / (g.cout / g.grp)) * conv_cg(g);
}

// ref_conv2d's epilogue: the sum plus the bias, one rounding; gelu of the rounded value, a second
// rounding.
__device__ __forceinline__ uint16_t conv_out(const ConvGeom& g, float acc,
                                             const uint16_t* __restrict__ bias, int co) {
    if (bias) acc += bf2f(bias[co]);
    const uint16_t r = f32_to_bf16(acc);
    return g.gelu ? f32_to_bf16(act_of<1>(bf2f(r))) : r;
}

__device__ __forceinline__ bool conv_find_seg(const int* __restrict__ cu, const ConvGeom& g,
                                              int r, int& t0, int& T, int& to) {
    for (int s = 0; s < g.S; ++s) {
        const int c0 = cu[s], c1 = cu[s + 1];
        if (c0 % g.cdiv || c1 % g.cdiv || (c0 / g.cdiv) % g.st || c1 < c0) continue;
        const int a = c0 / g.cdiv, Ts = c1 / g.cdiv - a;
        if (Ts <= 0) continue;
        const int To = (Ts + 2 * g.pad - g.kh) / g.st + 1, o0 = a / g.st;
        if (r >= o0 && r < o0 + To) { t0 = a; T = Ts; to = r - o0; return true; }
    }
    return false;
}

/* The segment's first time row, or -1 when t is in none. `end`, when given, receives the one past
 * its last: a causal kernel never reads past t and needs only the start, while a symmetric one
 * reads forward and clips its window to the segment, as ref_conv1d_dw does. */
__device__ __forceinline__ int find_seg_start(const int* __restrict__ cu, int S, int cdiv, int t,
                                              int* end = nullptr) {
    for (int s = 0; s < S; ++s) {
        const int c0 = cu[s], c1 = cu[s + 1];
        if (c0 % cdiv || c1 % cdiv || c1 < c0) continue;
        if (t >= c0 / cdiv && t < c1 / cdiv) {
            if (end) *end = c1 / cdiv;
            return c0 / cdiv;
        }
    }
    return -1;
}

// ref_conv2d. One workgroup per output time row.
__global__ __launch_bounds__(kThreads) void conv2d_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, const int* __restrict__ cu,
    const int* __restrict__ valid, const uint16_t* __restrict__ bias, uint16_t* __restrict__ y,
    ConvGeom g, uint32_t x_ld, uint32_t y_ld) {
    const int r = (int)blockIdx.x;
    int t0, T, to;
    if (!conv_find_seg(cu, g, r, t0, T, to)) return;
    const int nel = g.Wo * g.cout;
    for (int e = threadIdx.x; e < nel; e += kThreads) {
        const int wo = e / g.cout, co = e % g.cout;
        float acc = 0.0f;
        for (int i = 0; i < g.kh; ++i) {
            const int ti = to * g.st - g.pad + i;
            if (ti < 0 || ti >= T) continue;
            const int tg = t0 + ti;
            if (valid && valid[(size_t)tg * g.vst] == 0) continue;
            const uint16_t* xr = x + (size_t)tg * x_ld;
            for (int j = 0; j < g.kw; ++j) {
                const int wi = wo * g.sw - g.pad + j;
                if (wi < 0 || wi >= g.W) continue;
                const uint16_t* xv = xr + (size_t)wi * g.cin + conv_xo(g, co);
                const uint16_t* wv = w + conv_w(g, co, 0, i, j);
                for (int ci = 0; ci < conv_cg(g); ++ci)
                    acc += bf2f(xv[ci]) * bf2f(wv[(size_t)ci * g.kh * g.kw]);
            }
        }
        y[(size_t)r * y_ld + e] = conv_out(g, acc, bias, co);
    }
}

// ref_conv2d_unfold. One workgroup per output time row.
__global__ __launch_bounds__(kThreads) void conv2d_unfold_kernel(
    const uint16_t* __restrict__ x, const int* __restrict__ cu, const int* __restrict__ valid,
    uint16_t* __restrict__ y, ConvGeom g, uint32_t x_ld, uint32_t y_ld) {
    const int r = (int)blockIdx.x;
    int t0, T, to;
    if (!conv_find_seg(cu, g, r, t0, T, to)) return;
    const int K = g.cin * g.kh * g.kw, nel = g.Wo * K;
    for (int e = threadIdx.x; e < nel; e += kThreads) {
        const int wo = e / K, k = e % K;
        int ci, i, j;
        if (g.tl) { i = k % g.kh; j = (k / g.kh) % g.kw; ci = k / (g.kh * g.kw); }
        else      { j = k % g.kw; i = (k / g.kw) % g.kh; ci = k / (g.kh * g.kw); }
        const int ti = to * g.st - g.pad + i, wi = wo * g.sw - g.pad + j;
        uint16_t v = 0;
        if (ti >= 0 && ti < T && wi >= 0 && wi < g.W) {
            const int tg = t0 + ti;
            if (!valid || valid[(size_t)tg * g.vst] != 0)
                v = x[(size_t)tg * x_ld + (size_t)wi * g.cin + ci];
        }
        y[((size_t)r * g.Wo + wo) * y_ld + k] = v;
    }
}

constexpr int kConvEpt  = 4;
constexpr int kConvXs   = 8192;     /* W * cin, one input row */
constexpr int kConvWs   = 12288;    /* kw * cin * cout, one kernel row's weights */

__global__ __launch_bounds__(kThreads) void conv2d_lds_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, const int* __restrict__ cu,
    const int* __restrict__ valid, const uint16_t* __restrict__ bias, uint16_t* __restrict__ y,
    ConvGeom g, uint32_t x_ld, uint32_t y_ld) {
    __shared__ uint16_t xs[kConvXs];
    __shared__ uint16_t ws[kConvWs];
    const int r = (int)blockIdx.x;
    int t0, T, to;
    if (!conv_find_seg(cu, g, r, t0, T, to)) return;
    const int nel = g.Wo * g.cout, nx = g.W * g.cin, nw = g.kw * g.cin * g.cout;
    const int tid = (int)threadIdx.x;
    float acc[kConvEpt];
    #pragma unroll
    for (int q = 0; q < kConvEpt; ++q) acc[q] = 0.0f;
    for (int i = 0; i < g.kh; ++i) {
        const int ti = to * g.st - g.pad + i;
        if (ti < 0 || ti >= T) continue;
        const int tg = t0 + ti;
        if (valid && valid[(size_t)tg * g.vst] == 0) continue;
        __syncthreads();
        const uint16_t* xr = x + (size_t)tg * x_ld;
        for (int e = tid; e < nx; e += kThreads) xs[e] = xr[e];
        for (int e = tid; e < nw; e += kThreads) {
            const int co = e % g.cout, rest = e / g.cout, ci = rest % g.cin, j = rest / g.cin;
            ws[e] = w[conv_w(g, co, ci, i, j)];
        }
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < kConvEpt; ++q) {
            const int e = tid + q * kThreads;
            if (e >= nel) break;
            const int wo = e / g.cout, co = e % g.cout;
            float a = acc[q];
            for (int j = 0; j < g.kw; ++j) {
                const int wi = wo * g.sw - g.pad + j;
                if (wi < 0 || wi >= g.W) continue;
                const uint16_t* xv = xs + wi * g.cin;
                const uint16_t* wv = ws + (size_t)j * g.cin * g.cout + co;
                for (int ci = 0; ci < g.cin; ++ci) a += bf2f(xv[ci]) * bf2f(wv[(size_t)ci * g.cout]);
            }
            acc[q] = a;
        }
    }
    #pragma unroll
    for (int q = 0; q < kConvEpt; ++q) {
        const int e = tid + q * kThreads;
        if (e < nel) y[(size_t)r * y_ld + e] = conv_out(g, acc[q], bias, e % g.cout);
    }
}

// ref_conv1d_dw. One thread per (row, channel).
template <bool F32>
__global__ __launch_bounds__(kThreads) void conv1d_dw_kernel(
    const void* __restrict__ xp, const void* __restrict__ wp, const int* __restrict__ cu,
    void* __restrict__ yp, int C, int K, int cdiv, int dil, int S, uint32_t x_ld, uint32_t y_ld,
    int rows, int pad, const void* __restrict__ b, int b_f32) {
    const int c = (int)(blockIdx.x * kThreads + threadIdx.x);
    if (c >= C) return;
    for (int t = (int)blockIdx.y; t < rows; t += (int)gridDim.y) {
        int t1 = 0;
        const int t0 = find_seg_start(cu, S, cdiv, t, &t1);
        if (t0 < 0) continue;
        float acc = 0.0f;
        for (int j = 0; j < K; ++j) {
            const int tt = t - (pad - j) * dil;
            if (tt < t0 || tt >= t1) continue;
            if constexpr (F32) {
                acc += ((const float*)xp)[(size_t)tt * x_ld + c] *
                       ((const float*)wp)[(size_t)c * K + j];
            } else {
                acc += bf2f(((const uint16_t*)xp)[(size_t)tt * x_ld + c]) *
                       bf2f(((const uint16_t*)wp)[(size_t)c * K + j]);
            }
        }
        if (b) acc += b_f32 ? ((const float*)b)[c] : bf2f(((const uint16_t*)b)[c]);
        if constexpr (F32) ((float*)yp)[(size_t)t * y_ld + c] = acc;
        else ((uint16_t*)yp)[(size_t)t * y_ld + c] = f32_to_bf16(acc);
    }
}

__device__ __forceinline__ void sinusoid_row(uint16_t* __restrict__ row, uint32_t h, float inc,
                                             int pos) {
    for (uint32_t i = threadIdx.x; i < h; i += kThreads) {
        const float ang = (float)pos * expf((float)i * -inc);
        row[i] = f32_to_bf16(sinf(ang));
        row[h + i] = f32_to_bf16(cosf(ang));
    }
}

// ref_rel_sinusoid / ref_seg_sinusoid.
__global__ __launch_bounds__(kThreads) void rel_sinusoid_kernel(
    uint16_t* __restrict__ y, uint32_t h, float inc, uint32_t y_ld) {
    const uint32_t d = blockIdx.x;
    sinusoid_row(y + (size_t)d * y_ld, h, inc, (int)d);
}

__global__ __launch_bounds__(kThreads) void seg_sinusoid_kernel(
    const int* __restrict__ cu, uint16_t* __restrict__ y, uint32_t h, float inc, uint32_t y_ld,
    int S, int cdiv, int period) {
    const int r = (int)blockIdx.x;
    int p = -1;
    for (int s = 0; s < S; ++s) {
        const int r0 = cu[s] / cdiv, r1 = cu[s + 1] / cdiv;
        if (r >= r0 && r < r1) { p = (r - r0) % period; break; }
    }
    if (p >= 0) sinusoid_row(y + (size_t)r * y_ld, h, inc, p);
}

// ref_attn_local_rel. One workgroup per (query row, head), one thread per head dimension.
constexpr uint32_t kLrThreads = 128;
constexpr int      kLrMaxKeys = 64;

struct LocalRelGeom {
    int D, H, L, cdiv, S, pds_f32;
    float cap, qs, ks;
    uint32_t q_ld, k_ld, v_ld, r_ld, o_ld;
};

__global__ __launch_bounds__(kLrThreads) void attn_local_rel_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v, const uint16_t* __restrict__ rk, const void* __restrict__ pds,
    const int* __restrict__ cu, uint16_t* __restrict__ o, LocalRelGeom g) {
    __shared__ float red[kLrThreads / 32];
    __shared__ float lg[kLrMaxKeys];
    const int i = (int)blockIdx.x, h = (int)blockIdx.y;
    const int t0 = find_seg_start(cu, g.S, g.cdiv, i);
    if (t0 < 0) return;
    const int j0 = i - g.L > t0 ? i - g.L : t0, nk = i - j0 + 1;
    const int tid = (int)threadIdx.x;
    for (int jj = 0; jj < nk; ++jj) {
        const int j = j0 + jj;
        float part = 0.0f;
        for (int d = tid; d < g.D; d += kLrThreads) {
            const float x = g.pds_f32 ? ((const float*)pds)[d] : bf2f(((const uint16_t*)pds)[d]);
            float sp = x > 20.0f ? x : (x > 0.0f ? x + log1pf(expf(-x)) : log1pf(expf(x)));
            if (!g.pds_f32) sp = bf2f(f32_to_bf16(sp));
            const float qf = bf2f(q[(size_t)i * g.q_ld + h * g.D + d]) * g.qs * sp;
            part += qf * (bf2f(k[(size_t)j * g.k_ld + h * g.D + d]) * g.ks);
            part += qf * bf2f(rk[(size_t)(i - j) * g.r_ld + h * g.D + d]);
        }
        part = gen_wave_sum32(part);
        if ((tid & 31) == 0) red[tid >> 5] = part;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            for (uint32_t w = 0; w < kLrThreads / 32; ++w) s += red[w];
            lg[jj] = g.cap * tanhf(s / g.cap);
        }
        __syncthreads();
    }
    float mx = -INFINITY;
    for (int jj = 0; jj < nk; ++jj) mx = lg[jj] > mx ? lg[jj] : mx;
    float sum = 0.0f;
    for (int jj = 0; jj < nk; ++jj) sum += expf(lg[jj] - mx);
    for (int d = tid; d < g.D; d += kLrThreads) {
        float acc = 0.0f;
        for (int jj = 0; jj < nk; ++jj)
            acc += expf(lg[jj] - mx) / sum * bf2f(v[(size_t)(j0 + jj) * g.v_ld + h * g.D + d]);
        o[(size_t)i * g.o_ld + h * g.D + d] = f32_to_bf16(acc);
    }
}

}  // namespace

// ============================================================== launchers

static inline int hip_rc() { return hipGetLastError() == hipSuccess ? 0 : -4; }

static inline dim3 row_grid(int cols, int rows) {
    return dim3((uint32_t)((cols + kThreads - 1) / kThreads), grid_rows(rows));
}

template <int OP, typename TX, typename TY>
static int launch_unary_row(long x, long y, int M, int n, int x_ld, int y_ld, long stream,
                            bool chain = false) {
    if (!x || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    const int rc = gen_emit((RadStream)(uintptr_t)stream,
                            (chain ? unary_row_kernel<OP, TX, TY, r4dchain>
                                   : unary_row_kernel<OP, TX, TY, GenUnchained>),
                            row_grid(n, M), dim3(kThreads), 0, (const TX*)x, (TY*)y, (uint32_t)n,
                            (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)M);
    return rc != RAD_OK ? -4 : hip_rc();
}

static inline float sin_inc(int n, double max_timescale) {
    const int h = n / 2;
    return (float)(std::log(max_timescale / 1.0) / (double)(h - 1 > 1 ? h - 1 : 1));
}

// act: 0 silu, 1 gelu (erf), 2 gelu_tanh, 3 sigmoid, 4 quick_gelu (sigmoid(bf16(1.702*a))), 5 relu.
static int act_mul_launch(long a, long b, long y, int M, int n, int act, int a_ld, int b_ld,
                          int y_ld, long stream, bool chain) {
    if (!a || !b || !y) return -1;
    if (M <= 0 || n <= 0 || act < 0 || act > 5) return -2;
    const dim3 grid = row_grid(n, M);
    int emit_rc = RAD_OK;
#define GEN_AM(A)                                                                               \
    emit_rc = GEN_EMIT((RadStream)(uintptr_t)stream,                                            \
                       (chain ? act_mul_kernel<A, r4dchain> : act_mul_kernel<A, GenUnchained>), \
                       grid, dim3(kThreads), 0, (const uint16_t*)a, (const uint16_t*)b,         \
                       (uint16_t*)y, (uint32_t)n, (uint32_t)a_ld, (uint32_t)b_ld,               \
                       (uint32_t)y_ld, (uint32_t)M)
    if (act == 0)      GEN_AM(0);
    else if (act == 1) GEN_AM(1);
    else if (act == 2) GEN_AM(2);
    else if (act == 3) GEN_AM(3);
    else if (act == 4) GEN_AM(4);
    else               GEN_AM(5);
#undef GEN_AM
    return emit_rc != RAD_OK ? -4 : hip_rc();
}

extern "C" int gen_seg_mean_bf16(long x, long cu, long y, int S, int n, int x_ld, int y_ld,
                                 long stream) {
    if (!x || !cu || !y) return -1;
    if (S <= 0 || n <= 0) return -2;
    hipLaunchKernelGGL(seg_mean_kernel, dim3((uint32_t)((n + 31) / 32), (uint32_t)S),
                       dim3(kThreads), 0, (hipStream_t)stream, (const uint16_t*)x,
                       (const int*)cu, (uint16_t*)y, (uint32_t)n, (uint32_t)x_ld, (uint32_t)y_ld);
    return hip_rc();
}

// ---------------------------------------------------------------------------- seg_softmax_pool
__global__ __launch_bounds__(kThreads) void seg_softmax_pool_kernel(
    const uint16_t* __restrict__ sc, const uint16_t* __restrict__ v, const int* __restrict__ cu,
    uint16_t* __restrict__ y, uint32_t n, uint32_t v_ld, uint32_t y_ld) {
    const uint32_t s = blockIdx.y;
    const uint32_t i = blockIdx.x * kThreads + threadIdx.x;
    if (i >= n) return;
    const int b0 = cu[s], b1 = cu[s + 1];
    float m = -INFINITY;
    for (int r = b0; r < b1; ++r) m = fmaxf(m, bf2f(sc[r]));
    float z = 0.0f;
    for (int r = b0; r < b1; ++r) z += expf(bf2f(sc[r]) - m);
    float acc = 0.0f;
    for (int r = b0; r < b1; ++r)
        acc += expf(bf2f(sc[r]) - m) / z * bf2f(v[(size_t)r * v_ld + i]);
    y[(size_t)s * y_ld + i] = f32_to_bf16(b1 > b0 ? acc : 0.0f);
}

extern "C" int gen_seg_softmax_pool_bf16(long sc, long v, long cu, long y, int S, int n, int v_ld,
                                         int y_ld, long stream) {
    if (!sc || !v || !cu || !y) return -1;
    if (S <= 0 || n <= 0) return -2;
    hipLaunchKernelGGL(seg_softmax_pool_kernel,
                       dim3((uint32_t)((n + kThreads - 1) / kThreads), (uint32_t)S),
                       dim3(kThreads), 0, (hipStream_t)stream, (const uint16_t*)sc,
                       (const uint16_t*)v, (const int*)cu, (uint16_t*)y, (uint32_t)n,
                       (uint32_t)v_ld, (uint32_t)y_ld);
    return hip_rc();
}

extern "C" int gen_qk_norm_rope_bf16(long qkv, long pos, long qw, long kw, int M, int head_dim,
                                     int n_head, int n_head_kv, int rot, int mode, int v_norm,
                                     float theta, float eps, float rscale, float wadd, int ld,
                                     const QkBlocks* blk, int pplane, long stream, int w_f32,
                                     int pos_f32) {
    if (!qkv || (rot > 0 && !pos)) return -1;
    if (M <= 0 || head_dim <= 0 || n_head <= 0 || n_head_kv <= 0 || rot < 0 || rot > head_dim ||
        (rot & 1) || rot / 2 > (int)kQkMaxHalf || head_dim > 32 * kQkMaxE || mode < 0 || mode > 5)
        return -2;
    auto launch_any = [&](const void* pos_p, uint32_t r, QkBlocks b_arg, uint32_t pp, int pm,
                          int pf) {
        hipLaunchKernelGGL(qk_norm_rope_any_kernel, dim3((uint32_t)M), dim3(kQkThreads), 0,
                           (hipStream_t)stream, (uint16_t*)qkv, pos_p, (const void*)qw,
                           (const void*)kw, (uint32_t)head_dim, (uint32_t)n_head,
                           (uint32_t)n_head_kv, r, v_norm, theta, eps, rscale, wadd, (uint32_t)ld,
                           b_arg, pp, pm, w_f32, pf);
        return hip_rc();
    };
    if (rot == 0) return launch_any(nullptr, 0u, QkBlocks{}, 0u, 0, 0);
    if (mode >= 3) {
        if (!blk || blk->n <= 0 || blk->n > 8) return -2;
        int total = 0;
        for (int c = 0; c < blk->n; ++c) {
            if (blk->sec[c] <= 0) return -2;
            total += blk->sec[c];
        }
        if ((mode == 3 || mode == 5) && 2 * total != rot) return -2;
        if (mode == 4 && (blk->n < 3 || 2 * total != rot)) return -2;
        return launch_any((const void*)pos, (uint32_t)rot, *blk, (uint32_t)pplane,
                          mode == 3 ? 1 : mode == 4 ? 2 : 3, pos_f32);
    }
    if (mode != 2 && head_dim % 32) return -2;
    QkBlocks b{};
    bool any = false;
    /* The register kernel gives lane l the head's elements 32 apart, so a rotary pair lands in one
     * lane only when its two halves are 32 apart: neox's (i, i + rot/2) needs rot/2 a multiple of
     * 32, and gptj's adjacent pair needs head_dim a multiple of 64. Where it does not, the section
     * kernel serves it -- it holds the pair's indices in LDS and so has no such constraint. One
     * section of rot/2 IS neox's and gptj's ladder, theta^(-j / (rot/2)) being theta^(-2j / rot)
     * exactly, and pm 0 turns (i, i + sec[0]), which is the neox pair.
     *
     * gptj's misalignment is left refusing: no model asks for it, and a branch nothing takes is a
     * branch nobody has read. Its own `(rot / 2) % 32` refusal went with this: the condition above
     * covers exactly it, rot 0 included, since 0 % 32 is 0. */
    if (mode == 0 && rot > 0 && (rot / 2) % 32) {
        b.n = 1;
        b.sec[0] = (int)(rot / 2);
        any = true;
    }
    if (mode == 1 && head_dim % 64) return -2;
    if (mode == 2) {
        if (!blk || blk->n <= 0 || blk->n > 8) return -2;
        b = *blk;
        int total = 0;
        for (int c = 0; c < b.n; ++c) {
            if (b.sec[c] <= 0) return -2;
            if ((2 * total) % 32 || (b.sec[c] != 16 && b.sec[c] % 32)) any = true;
            total += b.sec[c];
        }
        if (2 * total != rot) return -2;
        if (head_dim % 32) any = true;
    }
    if (any) return launch_any((const void*)pos, (uint32_t)rot, b, (uint32_t)pplane, 0, pos_f32);
#define GEN_QN(MD)                                                                              \
    hipLaunchKernelGGL(qk_norm_rope_kernel<MD>, dim3((uint32_t)M), dim3(kQkThreads), 0,         \
                       (hipStream_t)stream, (uint16_t*)qkv, (const void*)pos, (const void*)qw,  \
                       (const void*)kw, (uint32_t)head_dim, (uint32_t)n_head,                   \
                       (uint32_t)n_head_kv, (uint32_t)rot, v_norm, theta, eps, rscale, wadd,    \
                       (uint32_t)ld, b, (uint32_t)pplane, w_f32, pos_f32)
    if (mode == 1)      GEN_QN(1);
    else if (mode == 2) GEN_QN(2);
    else                GEN_QN(0);
#undef GEN_QN
    return hip_rc();
}

static inline uint32_t flat_grid_rows(uint32_t nblk_c, int rows) {
    const uint32_t r = grid_rows(rows);
    const uint32_t cap = 0x7fffffffu / nblk_c;
    return r < cap ? r : cap;
}

extern "C" int gen_pool_rows_bf16(long x, long y, int x_f32, int y_f32, int rows, int n, int k,
                                  float mult, int x_ld, int y_ld, long stream) {
    if (!x || !y) return -1;
    if (rows <= 0 || n <= 0 || k <= 0) return -2;
    const uint32_t nblk_c = ((uint32_t)n + kThreads - 1) / kThreads;
    const uint32_t grid_r = flat_grid_rows(nblk_c, rows);
    if (x_f32 && y_f32)
        hipLaunchKernelGGL((pool_kernel<false, float, float>), dim3(nblk_c * grid_r), dim3(kThreads), 0,
                           (hipStream_t)stream, (const float*)x, (float*)y, (uint32_t)n,
                           (uint32_t)k, mult, (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)rows,
                           nblk_c, grid_r);
    else if (x_f32)
        hipLaunchKernelGGL((pool_kernel<false, uint16_t, float>), dim3(nblk_c * grid_r), dim3(kThreads), 0,
                           (hipStream_t)stream, (const float*)x, (uint16_t*)y, (uint32_t)n,
                           (uint32_t)k, mult, (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)rows,
                           nblk_c, grid_r);
    else if (y_f32)
        hipLaunchKernelGGL((pool_kernel<false, float, uint16_t>), dim3(nblk_c * grid_r), dim3(kThreads), 0,
                           (hipStream_t)stream, (const uint16_t*)x, (float*)y, (uint32_t)n,
                           (uint32_t)k, mult, (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)rows,
                           nblk_c, grid_r);
    else
        hipLaunchKernelGGL((pool_kernel<false, uint16_t, uint16_t>), dim3(nblk_c * grid_r), dim3(kThreads), 0,
                           (hipStream_t)stream, (const uint16_t*)x, (uint16_t*)y, (uint32_t)n,
                           (uint32_t)k, mult, (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)rows,
                           nblk_c, grid_r);
    return hip_rc();
}

extern "C" int gen_pool_cols_bf16(long x, long y, int rows, int n, int k, float mult, int x_ld,
                                  int y_ld, long stream) {
    if (!x || !y) return -1;
    if (rows <= 0 || n <= 0 || k <= 0 || n % k) return -2;
    const uint32_t nblk_c = ((uint32_t)(n / k) + kThreads - 1) / kThreads;
    const uint32_t grid_r = flat_grid_rows(nblk_c, rows);
    hipLaunchKernelGGL(pool_kernel<true>, dim3(nblk_c * grid_r), dim3(kThreads), 0,
                       (hipStream_t)stream, (const uint16_t*)x, (uint16_t*)y, (uint32_t)n,
                       (uint32_t)k, mult, (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)rows,
                       nblk_c, grid_r);
    return hip_rc();
}

extern "C" int gen_point_fourier_f32(long x, long y, int rows, int n, int freqs, int pi,
                                     int x_ld, int y_ld, long stream) {
    if (!x || !y) return -1;
    if (rows <= 0 || n <= 0 || freqs <= 0 || freqs > 30) return -2;
    hipLaunchKernelGGL(point_fourier_kernel, row_grid(n * (2 * freqs + 1), rows), dim3(kThreads),
                       0, (hipStream_t)stream, (const float*)x, (float*)y, (uint32_t)n,
                       (uint32_t)freqs, (uint32_t)(pi != 0), (uint32_t)x_ld, (uint32_t)y_ld,
                       (uint32_t)rows);
    return hip_rc();
}

extern "C" int gen_widen_bf16_f32(long x, long y, int M, int n, int x_ld, int y_ld, long stream) {
    return launch_unary_row<U_WIDEN, uint16_t, float>(x, y, M, n, x_ld, y_ld, stream);
}

extern "C" int gen_narrow_bf16_f16(long x, long y, int M, int n, int x_ld, int y_ld,
                                   long stream) {
    return launch_unary_row<U_F16, uint16_t, uint16_t>(x, y, M, n, x_ld, y_ld, stream);
}

extern "C" int gen_narrow_f32_bf16(long x, long y, int M, int n, int x_ld, int y_ld,
                                   long stream) {
    return launch_unary_row<U_BF16, float, uint16_t>(x, y, M, n, x_ld, y_ld, stream);
}

extern "C" int gen_relu_bf16(long x, long y, int M, int n, int x_ld, int y_ld, long stream) {
    return launch_unary_row<U_RELU, uint16_t, uint16_t>(x, y, M, n, x_ld, y_ld, stream);
}

extern "C" int gen_gelu_bf16(long x, long y, int M, int n, int x_ld, int y_ld, long stream) {
    return launch_unary_row<U_GELU, uint16_t, uint16_t>(x, y, M, n, x_ld, y_ld, stream);
}

extern "C" int gen_silu_bf16(long x, long y, int M, int n, int x_ld, int y_ld, long stream) {
    return launch_unary_row<U_SILU, uint16_t, uint16_t>(x, y, M, n, x_ld, y_ld, stream);
}

extern "C" int gen_clamp_bf16(long x, long lo, long hi, int b_f32, long y, int M, int n, int x_ld,
                              int y_ld, long stream) {
    if (!x || !lo || !hi || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    hipLaunchKernelGGL(clamp_kernel, row_grid(n, M), dim3(kThreads), 0, (hipStream_t)stream,
                       (const uint16_t*)x, (const void*)lo, (const void*)hi, b_f32, (uint16_t*)y,
                       (uint32_t)n, (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)M);
    return hip_rc();
}

extern "C" int gen_conv2d_bf16(long x, long w, long cu, long valid, long bias, long y,
                               int rows_out, const ConvGeom* g, int x_ld, int y_ld, long stream) {
    if (!x || !w || !cu || !y || !g) return -1;
    if (rows_out <= 0 || g->Wo <= 0 || g->S <= 0) return -2;
    const bool lds = g->grp == 1 && (int64_t)g->W * g->cin <= kConvXs &&
                     (int64_t)g->kw * g->cin * g->cout <= kConvWs &&
                     (int64_t)g->Wo * g->cout <= (int64_t)kConvEpt * (int64_t)kThreads;
    const int rc = GEN_EMIT((RadStream)(uintptr_t)stream,
                            (lds ? conv2d_lds_kernel : conv2d_kernel), dim3((uint32_t)rows_out),
                            dim3(kThreads), 0, (const uint16_t*)x, (const uint16_t*)w,
                            (const int*)cu, (const int*)valid, (const uint16_t*)bias, (uint16_t*)y,
                            *g, (uint32_t)x_ld, (uint32_t)y_ld);
    return rc != RAD_OK ? -4 : hip_rc();
}

extern "C" int gen_conv2d_unfold_bf16(long x, long cu, long valid, long y, int rows_out,
                                      const ConvGeom* g, int x_ld, int y_ld, long stream) {
    if (!x || !cu || !y || !g) return -1;
    if (rows_out <= 0 || g->Wo <= 0 || g->S <= 0) return -2;
    hipLaunchKernelGGL(conv2d_unfold_kernel, dim3((uint32_t)rows_out), dim3(kThreads), 0,
                       (hipStream_t)stream, (const uint16_t*)x, (const int*)cu,
                       (const int*)valid, (uint16_t*)y, *g, (uint32_t)x_ld, (uint32_t)y_ld);
    return hip_rc();
}

extern "C" int gen_conv1d_dw_bf16(long x, long w, long cu, long y, int rows, int C, int K,
                                  int cdiv, int S, int x_ld, int y_ld, long stream, int pad,
                                  long b = 0, int b_f32 = 0, int dil = 1) {
    if (!x || !w || !cu || !y) return -1;
    if (rows <= 0 || C <= 0 || K <= 0 || cdiv <= 0 || dil <= 0 || S <= 0 || pad < 0 || pad > K - 1)
        return -2;
    hipLaunchKernelGGL((conv1d_dw_kernel<false>), row_grid(C, rows), dim3(kThreads), 0,
                       (hipStream_t)stream, (const void*)x, (const void*)w, (const int*)cu,
                       (void*)y, C, K, cdiv, dil, S, (uint32_t)x_ld, (uint32_t)y_ld, rows, pad,
                       (const void*)b, b_f32);
    return hip_rc();
}

extern "C" int gen_conv1d_dw_f32(long x, long w, long cu, long y, int rows, int C, int K,
                                 int cdiv, int S, int x_ld, int y_ld, long stream, int pad,
                                 long b = 0, int b_f32 = 1, int dil = 1) {
    if (!x || !w || !cu || !y) return -1;
    if (rows <= 0 || C <= 0 || K <= 0 || cdiv <= 0 || dil <= 0 || S <= 0 || pad < 0 || pad > K - 1)
        return -2;
    hipLaunchKernelGGL((conv1d_dw_kernel<true>), row_grid(C, rows), dim3(kThreads), 0,
                       (hipStream_t)stream, (const void*)x, (const void*)w, (const int*)cu,
                       (void*)y, C, K, cdiv, dil, S, (uint32_t)x_ld, (uint32_t)y_ld, rows, pad,
                       (const void*)b, b_f32);
    return hip_rc();
}

extern "C" int gen_rel_sinusoid_bf16(long y, int rows, int n, double max_timescale, int y_ld,
                                     long stream) {
    if (!y) return -1;
    if (rows <= 0 || n <= 0 || (n & 1)) return -2;
    hipLaunchKernelGGL(rel_sinusoid_kernel, dim3((uint32_t)rows), dim3(kThreads), 0,
                       (hipStream_t)stream, (uint16_t*)y, (uint32_t)(n / 2),
                       sin_inc(n, max_timescale), (uint32_t)y_ld);
    return hip_rc();
}

extern "C" int gen_seg_sinusoid_bf16(long cu, int S, long y, int rows, int n, int period, int cdiv,
                                     double max_timescale, int y_ld, long stream) {
    if (!cu || !y) return -1;
    if (rows <= 0 || n <= 0 || (n & 1) || period <= 0 || cdiv <= 0 || S <= 0) return -2;
    hipLaunchKernelGGL(seg_sinusoid_kernel, dim3((uint32_t)rows), dim3(kThreads), 0,
                       (hipStream_t)stream, (const int*)cu, (uint16_t*)y, (uint32_t)(n / 2),
                       sin_inc(n, max_timescale), (uint32_t)y_ld, S, cdiv, period);
    return hip_rc();
}

extern "C" int gen_attn_local_rel_bf16(long q, long k, long v, long rk, long pds, long cu, long o,
                                       int rows, const LocalRelGeom* g, long stream) {
    if (!q || !k || !v || !rk || !pds || !cu || !o || !g) return -1;
    if (rows <= 0 || g->D <= 0 || g->H <= 0 || g->L < 0 || g->L + 1 > kLrMaxKeys) return -2;
    hipLaunchKernelGGL(attn_local_rel_kernel, dim3((uint32_t)rows, (uint32_t)g->H),
                       dim3(kLrThreads), 0, (hipStream_t)stream, (const uint16_t*)q,
                       (const uint16_t*)k, (const uint16_t*)v, (const uint16_t*)rk,
                       (const void*)pds, (const int*)cu, (uint16_t*)o, *g);
    return hip_rc();
}

// ============================================================== the plugin ABI entry points

static inline int dt_bf16(const RadTensor* t) {
    return (t && t->dtype == RAD_BF16) ? RAD_OK : RAD_E_DTYPE;
}
#define GEN_NEED(x) do { const int _s = (x); if (_s != RAD_OK) return GEN_NO(_s); } while (0)

static inline int enc_status(int rc) {
    if (rc == 0) return RAD_OK;
    return GEN_NO(rc == -4 ? RAD_E_DEVICE : RAD_E_SHAPE);
}

static inline int check_cu(const RadTensor* cu) {
    return (cu->dtype == RAD_I32 && gen_contig(cu) && gen_numel(cu) >= 2) ? RAD_OK : RAD_E_SHAPE;
}

static int rad_xy_rows(const RadArgs* a, const RadTensor* X, const RadTensor* Y,
                       long long* M_out, long long* n_out, long long* x_ld_out,
                       long long* y_ld_out) {
    const long long n = gen_geti_or(a, "n", gen_dim(Y, (int)Y->rank - 1));
    if (n <= 0) return RAD_E_SHAPE;
    long long M = 0, Mx = 0;
    const long long y_ld = gen_rows_pitch(Y, n, &M);
    const long long x_ld = gen_rows_pitch(X, n, &Mx);
    if (y_ld < 0 || x_ld < 0) return RAD_E_STRIDE;
    if (M <= 0 || Mx < M) return RAD_E_SHAPE;
    *M_out = M; *n_out = n; *x_ld_out = x_ld; *y_ld_out = y_ld;
    return RAD_OK;
}

using UnaryLaunchFn = int (*)(long, long, int, int, int, int, long);

static int rad_unary_dispatch(const RadArgs* a, RadStream s, uint32_t xdt, uint32_t ydt,
                              UnaryLaunchFn fn) {
    const RadTensor* X = gen_opt(a, 0);
    const RadTensor* Y = gen_opt(a, 1);
    if (!X || !Y) return GEN_NO(RAD_E_INVAL);
    if (X->dtype != xdt || Y->dtype != ydt) return GEN_NO(RAD_E_DTYPE);
    long long M, n, x_ld, y_ld;
    GEN_NEED(rad_xy_rows(a, X, Y, &M, &n, &x_ld, &y_ld));
    return enc_status(fn(gen_addr(X), gen_addr(Y), (int)M, (int)n, (int)x_ld, (int)y_ld,
                         (long)(uintptr_t)s));
}

static int parse_conv2d_geom(const RadArgs* a, const RadTensor* cu, ConvGeom* g, bool need_cout) {
    *g = ConvGeom{};
    g->W    = (int)gen_geti_or(a, "width", 0);
    g->cin  = (int)gen_geti_or(a, "cin", 0);
    g->cout = need_cout ? (int)gen_geti_or(a, "cout", 0) : 1;
    g->kh   = (int)gen_geti_or(a, "kh", 0);
    g->kw   = (int)gen_geti_or(a, "kw", 0);
    g->st   = (int)gen_geti_or(a, "stride", 1);
    g->sw   = (int)gen_geti_or(a, "stride_w", g->st);
    g->pad  = (int)gen_geti_or(a, "pad", 0);
    g->cdiv = (int)gen_geti_or(a, "cu_div", 1);
    g->vst  = (int)gen_geti_or(a, "valid_stride", 1);
    g->tl   = gen_geti_or(a, "t_last", 0) != 0 ? 1 : 0;
    g->grp  = (int)gen_geti_or(a, "groups", 1);
    if (need_cout) {
        const char* act = gen_gets(a, "act");
        if (!act) act = "none";
        g->gelu = !std::strcmp(act, "gelu") ? 1 : 0;
        if (!g->gelu && std::strcmp(act, "none")) return RAD_E_UNSUPPORTED;
    }
    if (g->W <= 0 || g->cin <= 0 || g->cout <= 0 || g->kh <= 0 || g->kw <= 0 || g->st <= 0 ||
        g->sw <= 0 || g->pad < 0 || g->cdiv <= 0 || g->vst <= 0 || g->grp <= 0)
        return RAD_E_SHAPE;
    if (g->cin % g->grp || g->cout % g->grp) return RAD_E_SHAPE;
    g->Wo = (g->W + 2 * g->pad - g->kw) / g->sw + 1;
    g->S  = (int)(gen_numel(cu) - 1);
    return g->Wo > 0 ? RAD_OK : RAD_E_SHAPE;
}

/* ------------------------------------------------------------------ act_mul */
extern "C" int gen_rad_act_mul(const RadArgs* a, RadStream s) {
    const RadTensor* A = gen_opt(a, 0);
    const RadTensor* B = gen_opt(a, 1);
    const RadTensor* Y = gen_opt(a, 2);
    if (!A || !B || !Y) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_bf16(A));
    GEN_NEED(dt_bf16(B));
    GEN_NEED(dt_bf16(Y));
    const char* act = gen_gets(a, "act");
    int ai = -1;
    if (act && !std::strcmp(act, "silu")) ai = 0;
    else if (act && !std::strcmp(act, "gelu")) ai = 1;
    else if (act && !std::strcmp(act, "gelu_tanh")) ai = 2;
    else if (act && !std::strcmp(act, "sigmoid")) ai = 3;
    else if (act && !std::strcmp(act, "quick_gelu")) ai = 4;
    else if (act && !std::strcmp(act, "relu")) ai = 5;
    if (ai < 0) return GEN_NO(RAD_E_INVAL);
    const long long n = gen_geti_or(a, "n", gen_dim(Y, (int)Y->rank - 1));
    if (n <= 0) return GEN_NO(RAD_E_SHAPE);
    long long M = 0, Ma = 0, Mb = 0;
    const long long y_ld = gen_rows_pitch(Y, n, &M);
    const long long a_ld = gen_rows_pitch(A, n, &Ma);
    const long long b_ld = gen_rows_pitch(B, n, &Mb);
    if (y_ld < 0 || a_ld < 0 || b_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (M <= 0 || Ma < M || Mb < M) return GEN_NO(RAD_E_SHAPE);
    return enc_status(act_mul_launch(gen_addr(A), gen_addr(B), gen_addr(Y), (int)M, (int)n, ai,
                                     (int)a_ld, (int)b_ld, (int)y_ld, (long)(uintptr_t)s,
                                     gen_geti_or(a, "chain", 0) != 0));
}

/* ------------------------------------------------------------------ seg_mean */
extern "C" int gen_rad_seg_mean(const RadArgs* a, RadStream s) {
    const RadTensor* X  = gen_opt(a, 0);
    const RadTensor* cu = gen_opt(a, 1);
    const RadTensor* Y  = gen_opt(a, 2);
    if (!X || !cu || !Y) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_bf16(X));
    GEN_NEED(dt_bf16(Y));
    GEN_NEED(check_cu(cu));
    const long long n = gen_geti_or(a, "n", gen_dim(Y, (int)Y->rank - 1));
    if (n <= 0) return GEN_NO(RAD_E_SHAPE);
    const long long S = gen_numel(cu) - 1;
    long long Mx = 0, My = 0;
    const long long x_ld = gen_rows_pitch(X, n, &Mx);
    const long long y_ld = gen_rows_pitch(Y, n, &My);
    if (x_ld < 0 || y_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (My < S) return GEN_NO(RAD_E_SHAPE);
    return enc_status(gen_seg_mean_bf16(gen_addr(X), gen_addr(cu), gen_addr(Y), (int)S, (int)n,
                                        (int)x_ld, (int)y_ld, (long)(uintptr_t)s));
}

extern "C" int gen_rad_seg_softmax_pool(const RadArgs* a, RadStream s) {
    const RadTensor* Sc = gen_opt(a, 0);
    const RadTensor* V  = gen_opt(a, 1);
    const RadTensor* cu = gen_opt(a, 2);
    const RadTensor* Y  = gen_opt(a, 3);
    if (!Sc || !V || !cu || !Y) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_bf16(Sc));
    GEN_NEED(dt_bf16(V));
    GEN_NEED(dt_bf16(Y));
    if (!gen_contig(Sc)) return GEN_NO(RAD_E_STRIDE);
    GEN_NEED(check_cu(cu));
    const long long n = gen_geti_or(a, "n", gen_dim(Y, (int)Y->rank - 1));
    if (n <= 0) return GEN_NO(RAD_E_SHAPE);
    const long long S = gen_numel(cu) - 1;
    long long Mv = 0, My = 0;
    const long long v_ld = gen_rows_pitch(V, n, &Mv);
    const long long y_ld = gen_rows_pitch(Y, n, &My);
    if (v_ld < 0 || y_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (My < S || gen_numel(Sc) < Mv) return GEN_NO(RAD_E_SHAPE);
    return enc_status(gen_seg_softmax_pool_bf16(gen_addr(Sc), gen_addr(V), gen_addr(cu),
                                                gen_addr(Y), (int)S, (int)n, (int)v_ld,
                                                (int)y_ld, (long)(uintptr_t)s));
}

/* ------------------------------------------------------------------ qk_norm_rope */
enum { QN_QKV = 0, QN_POS, QN_QW, QN_KW };

static int parse_ints(const char* v, int* out, int max) {
    int n = 0;
    while (v && *v && n < max) {
        char* end = nullptr;
        const long x = std::strtol(v, &end, 10);
        if (end == v) break;
        out[n++] = (int)x;
        v = end;
    }
    return n;
}

extern "C" int gen_rad_qk_norm_rope(const RadArgs* a, RadStream s) {
    const RadTensor* qkv = gen_opt(a, QN_QKV);
    const RadTensor* pos = gen_opt(a, QN_POS);
    const RadTensor* qw  = gen_opt(a, QN_QW);
    const RadTensor* kw  = gen_opt(a, QN_KW);
    if (!qkv) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_bf16(qkv));
    /* The gains bf16 or f32, both alike (a model may keep its norms f32, libref reads either); an
     * absent gain is a unit gain. */
    const RadTensor* w0 = qw ? qw : kw;
    if (w0 && ((w0->dtype != RAD_BF16 && w0->dtype != RAD_F32) ||
               (qw && kw && kw->dtype != qw->dtype)))
        return GEN_NO(RAD_E_DTYPE);
    if ((qw && !gen_contig(qw)) || (kw && !gen_contig(kw))) return GEN_NO(RAD_E_STRIDE);
    const long long hd  = gen_geti_or(a, "head_dim", 0);
    const long long nh  = gen_geti_or(a, "n_head", 0);
    const long long nkv = gen_geti_or(a, "n_head_kv", 0);
    const long long rot = gen_geti_or(a, "rotary_dim", hd);
    if (hd <= 0 || nh <= 0 || nkv <= 0 || (qw && gen_numel(qw) < hd) ||
        (kw && gen_numel(kw) < hd))
        return GEN_NO(RAD_E_SHAPE);
    /* The register layout holds head_dim up to 1024 (32 lanes x kQkMaxE). */
    if (hd > 1024 || rot < 0 || rot > hd || (rot & 1)) return GEN_NO(RAD_E_SHAPE);
    /* A rotation needs positions; the norm alone (rotary_dim 0) may go without. Positions are
     * i32, or f32 read as the values they hold, M-contiguous ([M], or [C, M] at any plane
     * pitch). */
    if (rot > 0 && !pos) return GEN_NO(RAD_E_INVAL);
    if (pos && pos->dtype != RAD_I32 && pos->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    if (pos && (pos->rank == 2 ? pos->stride[1] != 1 : !gen_contig(pos)))
        return GEN_NO(RAD_E_STRIDE);
    const int pos_f32 = pos && pos->dtype == RAD_F32;
    const char* mode = gen_gets(a, "mode");
    int md = 0;
    if (mode && !std::strcmp(mode, "gptj")) md = 1;
    else if (mode && !std::strcmp(mode, "blocks")) md = 2;
    else if (mode && !std::strcmp(mode, "gptj_blocks")) md = 3;
    else if (mode && !std::strcmp(mode, "imrope")) md = 4;
    else if (mode && !std::strcmp(mode, "axial")) md = 5;
    else if (mode && std::strcmp(mode, "neox")) return GEN_NO(RAD_E_UNSUPPORTED);
    /* imrope over one position a row ([M], or [1, M]): its three components are that position,
     * so it is neox on imrope's one ladder, as libref reduces it (a text-only pass through
     * Qwen3-VL: Krea 2's, Qwen-Image's and FLUX.3's text encoders). */
    if (md == 4 && pos && (pos->rank < 2 || pos->shape[0] == 1)) md = 0;
    /* Any head_dim in the section modes (qk_norm_rope_any_kernel); the others need multiples of 32. */
    if (rot > 0 && md < 2 && hd % 32) return GEN_NO(RAD_E_SHAPE);
    QkBlocks blk{};
    long long M = 0, pplane = 0;
    if (rot == 0) {
        /* Nothing turns: the rows are the positions' when bound, qkv's otherwise. */
        M = !pos ? 0 : pos->rank == 2 ? pos->shape[1] : gen_numel(pos);
    } else if (md == 5) {
        /* Contiguous sections on their own ladders, one position component each; rank-1
         * positions turn every section by the one position. */
        blk.n = parse_ints(gen_gets(a, "sections"), blk.sec, 8);
        if (blk.n <= 0) return GEN_NO(RAD_E_SHAPE);
        if (pos->rank == 2) {
            if (pos->shape[0] < blk.n) return GEN_NO(RAD_E_SHAPE);
            M = pos->shape[1];
            pplane = pos->stride[0];
        } else {
            M = gen_numel(pos);
        }
    } else if (md == 4) {
        /* Interleaved M-RoPE reads three position planes; its sections only bound the
         * interleave. */
        blk.n = parse_ints(gen_gets(a, "sections"), blk.sec, 8);
        if (blk.n < 3 || pos->rank != 2 || pos->shape[0] < 3) return GEN_NO(RAD_E_SHAPE);
        M = pos->shape[1];
        pplane = pos->stride[0];
    } else if (md >= 2) {
        blk.n = parse_ints(gen_gets(a, "sections"), blk.sec, 8);
        if (blk.n <= 0) return GEN_NO(RAD_E_SHAPE);
        for (int c = 0; c < blk.n; ++c) blk.comp[c] = c;
        if (const char* cs = gen_gets(a, "comps"))
            if (parse_ints(cs, blk.comp, 8) != blk.n) return GEN_NO(RAD_E_SHAPE);
        if (pos->rank != 2) return GEN_NO(RAD_E_SHAPE);
        for (int c = 0; c < blk.n; ++c)
            if (blk.comp[c] < 0 || blk.comp[c] >= pos->shape[0]) return GEN_NO(RAD_E_SHAPE);
        M = pos->shape[1];
        pplane = pos->stride[0];
    } else {
        /* neox and gptj turn by one position a row. */
        if (pos->rank >= 2 && pos->shape[0] != 1 && pos->shape[pos->rank - 1] != 1)
            return GEN_NO(RAD_E_SHAPE);
        M = gen_numel(pos);
    }
    const long long width = (nh + 2 * nkv) * hd;
    long long Mq = 0;
    const long long ld = gen_rows_pitch(qkv, width, &Mq);
    if (ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (rot == 0 && !pos) M = Mq;
    if (M <= 0 || Mq < M) return GEN_NO(RAD_E_SHAPE);
    const int e = gen_qk_norm_rope_bf16(gen_addr(qkv), gen_addr(pos), gen_addr(qw), gen_addr(kw),
                                        (int)M, (int)hd, (int)nh, (int)nkv, (int)rot, md,
                                        (int)gen_geti_or(a, "v_norm", 0),
                                        (float)gen_getf(a, "theta", 10000.0),
                                        (float)gen_getf(a, "eps", 1e-6),
                                        (float)gen_getf(a, "scale", 1.0),
                                        (float)gen_getf(a, "wadd", 0.0), (int)ld, &blk,
                                        (int)pplane, (long)(uintptr_t)s,
                                        w0 && w0->dtype == RAD_F32 ? 1 : 0, pos_f32);
    if (e == -2) return GEN_NO(RAD_E_SHAPE);
    return enc_status(e);
}

/* ------------------------------------------------------------------ pool_rows */
extern "C" int gen_rad_pool_rows(const RadArgs* a, RadStream s) {
    const RadTensor* X = gen_opt(a, 0);
    const RadTensor* Y = gen_opt(a, 1);
    if (!X || !Y) return GEN_NO(RAD_E_INVAL);
    if (X->dtype != RAD_F32) GEN_NEED(dt_bf16(X));
    if (Y->dtype != RAD_F32) GEN_NEED(dt_bf16(Y));
    const long long n = gen_geti_or(a, "n", 0), k = gen_geti_or(a, "k", 0);
    if (n <= 0 || k <= 0) return GEN_NO(RAD_E_SHAPE);
    long long Mx = 0, My = 0;
    const long long x_ld = gen_rows_pitch(X, n, &Mx);
    const long long y_ld = gen_rows_pitch(Y, n, &My);
    if (x_ld < 0 || y_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (Mx <= 0 || Mx % k || My < Mx / k) return GEN_NO(RAD_E_SHAPE);
    return enc_status(gen_pool_rows_bf16(gen_addr(X), gen_addr(Y), X->dtype == RAD_F32,
                                         Y->dtype == RAD_F32, (int)(Mx / k),
                                         (int)n, (int)k,
                                         (float)gen_getf(a, "mult", 1.0), (int)x_ld, (int)y_ld,
                                         (long)(uintptr_t)s));
}

/* ------------------------------------------------------------------ pool_cols */
extern "C" int gen_rad_pool_cols(const RadArgs* a, RadStream s) {
    const RadTensor* X = gen_opt(a, 0);
    const RadTensor* Y = gen_opt(a, 1);
    if (!X || !Y) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_bf16(X));
    GEN_NEED(dt_bf16(Y));
    const long long n = gen_geti_or(a, "n", 0), k = gen_geti_or(a, "k", 0);
    if (n <= 0 || k <= 0 || n % k) return GEN_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = gen_rows_pitch(X, n, &M);
    const long long y_ld = gen_rows_pitch(Y, n / k, &My);
    if (x_ld < 0 || y_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return GEN_NO(RAD_E_SHAPE);
    return enc_status(gen_pool_cols_bf16(gen_addr(X), gen_addr(Y), (int)M, (int)n, (int)k,
                                         (float)gen_getf(a, "mult", 1.0), (int)x_ld, (int)y_ld,
                                         (long)(uintptr_t)s));
}

/* ------------------------------------------------------------------ point_fourier */
extern "C" int gen_rad_point_fourier(const RadArgs* a, RadStream s) {
    const RadTensor* X = gen_opt(a, 0);
    const RadTensor* Y = gen_opt(a, 1);
    if (!X || !Y) return GEN_NO(RAD_E_INVAL);
    if (X->dtype != RAD_F32 || Y->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), F = gen_geti_or(a, "freqs", 0);
    if (n <= 0 || F <= 0 || F > 30) return GEN_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = gen_rows_pitch(X, n, &M);
    const long long y_ld = gen_rows_pitch(Y, n * (2 * F + 1), &My);
    if (x_ld < 0 || y_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return GEN_NO(RAD_E_SHAPE);
    return enc_status(gen_point_fourier_f32(gen_addr(X), gen_addr(Y), (int)M, (int)n, (int)F,
                                           (int)gen_geti_or(a, "pi", 0), (int)x_ld, (int)y_ld,
                                           (long)(uintptr_t)s));
}

/* ------------------------------------------------------------------ casts & unary activations */
extern "C" int gen_rad_cast_widen(const RadArgs* a, RadStream s) {
    const RadTensor* x = gen_opt(a, 0);
    const RadTensor* y = gen_opt(a, 1);
    if (!x || !y) return GEN_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || y->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0);
    if (n <= 0) return GEN_NO(RAD_E_SHAPE);
    long long M = 0, Mx = 0;
    const long long y_ld = gen_rows_pitch(y, n, &M);
    const long long x_ld = gen_rows_pitch(x, n, &Mx);
    if (y_ld < 0 || x_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (M <= 0 || Mx < M) return GEN_NO(RAD_E_SHAPE);
    const bool chain = gen_geti_or(a, "chain", 0) != 0 && M <= 64;
    return enc_status(launch_unary_row<U_WIDEN, uint16_t, float>(
        gen_addr(x), gen_addr(y), (int)M, (int)n, (int)x_ld, (int)y_ld, (long)(uintptr_t)s, chain));
}

extern "C" int gen_rad_cast_f16(const RadArgs* a, RadStream s) {
    return rad_unary_dispatch(a, s, RAD_BF16, RAD_F16, gen_narrow_bf16_f16);
}

extern "C" int gen_rad_cast_bf16(const RadArgs* a, RadStream s) {
    const RadTensor* x = gen_opt(a, 0);
    const RadTensor* y = gen_opt(a, 1);
    if (!x || !y) return GEN_NO(RAD_E_INVAL);
    if (x->dtype != RAD_F32 || y->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0);
    if (n <= 0) return GEN_NO(RAD_E_SHAPE);
    long long M = 0, Mx = 0;
    const long long y_ld = gen_rows_pitch(y, n, &M);
    const long long x_ld = gen_rows_pitch(x, n, &Mx);
    if (y_ld < 0 || x_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (M <= 0 || Mx < M) return GEN_NO(RAD_E_SHAPE);
    const bool chain = gen_geti_or(a, "chain", 0) != 0 && M <= 64;
    return enc_status(launch_unary_row<U_BF16, float, uint16_t>(
        gen_addr(x), gen_addr(y), (int)M, (int)n, (int)x_ld, (int)y_ld, (long)(uintptr_t)s, chain));
}

extern "C" int gen_rad_relu(const RadArgs* a, RadStream s) {
    return rad_unary_dispatch(a, s, RAD_BF16, RAD_BF16, gen_relu_bf16);
}

extern "C" int gen_rad_gelu(const RadArgs* a, RadStream s) {
    return rad_unary_dispatch(a, s, RAD_BF16, RAD_BF16, gen_gelu_bf16);
}

/* Both rows: silu_bf16 (bf16 in and out) and silu_f32 (f32 in, f32 or bf16 out). */
extern "C" int gen_rad_silu(const RadArgs* a, RadStream s) {
    const RadTensor* X = gen_opt(a, 0);
    const RadTensor* Y = gen_opt(a, 1);
    if (!X || !Y) return GEN_NO(RAD_E_INVAL);
    const bool x_f32 = X->dtype == RAD_F32;
    if (x_f32 ? (Y->dtype != RAD_F32 && Y->dtype != RAD_BF16)
              : (X->dtype != RAD_BF16 || Y->dtype != RAD_BF16))
        return GEN_NO(RAD_E_DTYPE);
    long long M, n, x_ld, y_ld;
    GEN_NEED(rad_xy_rows(a, X, Y, &M, &n, &x_ld, &y_ld));
    if (x_f32) {
        const uint64_t total = (uint64_t)M * (uint64_t)n;
        const dim3 grid((uint32_t)std::min<uint64_t>((total + kThreads - 1) / kThreads, 65536u));
        if (Y->dtype == RAD_F32)
            hipLaunchKernelGGL(silu_f32_kernel<float>, grid, dim3(kThreads), 0, (hipStream_t)s,
                               (const float*)X->data, (float*)Y->data, (uint32_t)n,
                               (uint32_t)x_ld, (uint32_t)y_ld, total);
        else
            hipLaunchKernelGGL(silu_f32_kernel<uint16_t>, grid, dim3(kThreads), 0, (hipStream_t)s,
                               (const float*)X->data, (uint16_t*)Y->data, (uint32_t)n,
                               (uint32_t)x_ld, (uint32_t)y_ld, total);
        return enc_status(hip_rc());
    }
    return enc_status(gen_silu_bf16(gen_addr(X), gen_addr(Y), (int)M, (int)n, (int)x_ld, (int)y_ld,
                                    (long)(uintptr_t)s));
}

extern "C" int gen_rad_clamp(const RadArgs* a, RadStream s) {
    const RadTensor* X = gen_opt(a, 0), *L = gen_opt(a, 1);
    const RadTensor* H = gen_opt(a, 2), *Y = gen_opt(a, 3);
    if (!X || !L || !H || !Y) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_bf16(X));
    GEN_NEED(dt_bf16(Y));
    if (L->dtype != H->dtype || (L->dtype != RAD_BF16 && L->dtype != RAD_F32))
        return GEN_NO(RAD_E_DTYPE);
    if (gen_numel(L) < 1 || gen_numel(H) < 1) return GEN_NO(RAD_E_SHAPE);
    long long M, n, x_ld, y_ld;
    GEN_NEED(rad_xy_rows(a, X, Y, &M, &n, &x_ld, &y_ld));
    return enc_status(gen_clamp_bf16(gen_addr(X), gen_addr(L), gen_addr(H), L->dtype == RAD_F32,
                                     gen_addr(Y), (int)M, (int)n, (int)x_ld, (int)y_ld,
                                     (long)(uintptr_t)s));
}

extern "C" int gen_rad_conv2d(const RadArgs* a, RadStream s) {
    const RadTensor* X = gen_opt(a, 0), *Wt = gen_opt(a, 1), *cu = gen_opt(a, 2);
    const RadTensor* V = gen_opt(a, 3), *Y  = gen_opt(a, 4), *B  = gen_opt(a, 5);
    if (!X || !Wt || !cu || !Y) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_bf16(X));
    GEN_NEED(dt_bf16(Wt));
    GEN_NEED(dt_bf16(Y));
    if (B && (dt_bf16(B) != RAD_OK || !gen_contig(B))) return GEN_NO(RAD_E_DTYPE);
    GEN_NEED(check_cu(cu));
    if (V && (V->dtype != RAD_I32 || !gen_contig(V))) return GEN_NO(RAD_E_DTYPE);
    if (!gen_contig(Wt)) return GEN_NO(RAD_E_STRIDE);
    ConvGeom g{};
    GEN_NEED(parse_conv2d_geom(a, cu, &g, true));
    if (gen_numel(Wt) < (long long)g.cout * (g.cin / g.grp) * g.kh * g.kw) return GEN_NO(RAD_E_SHAPE);
    if (B && gen_numel(B) < g.cout) return GEN_NO(RAD_E_SHAPE);
    long long Mx = 0, My = 0;
    const long long x_ld = gen_rows_pitch(X, (long long)g.W * g.cin, &Mx);
    const long long y_ld = gen_rows_pitch(Y, (long long)g.Wo * g.cout, &My);
    if (x_ld < 0 || y_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (Mx <= 0 || My <= 0) return GEN_NO(RAD_E_SHAPE);
    return enc_status(gen_conv2d_bf16(gen_addr(X), gen_addr(Wt), gen_addr(cu), V ? gen_addr(V) : 0,
                                      B ? gen_addr(B) : 0, gen_addr(Y), (int)My, &g, (int)x_ld,
                                      (int)y_ld, (long)(uintptr_t)s));
}

extern "C" int gen_rad_conv2d_unfold(const RadArgs* a, RadStream s) {
    const RadTensor* X = gen_opt(a, 0), *cu = gen_opt(a, 1);
    const RadTensor* V = gen_opt(a, 2), *Y  = gen_opt(a, 3);
    if (!X || !cu || !Y) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_bf16(X));
    GEN_NEED(dt_bf16(Y));
    GEN_NEED(check_cu(cu));
    if (V && (V->dtype != RAD_I32 || !gen_contig(V))) return GEN_NO(RAD_E_DTYPE);
    ConvGeom g{};
    GEN_NEED(parse_conv2d_geom(a, cu, &g, false));
    long long Mx = 0, My = 0;
    const long long x_ld = gen_rows_pitch(X, (long long)g.W * g.cin, &Mx);
    const long long y_ld = gen_rows_pitch(Y, (long long)g.cin * g.kh * g.kw, &My);
    if (x_ld < 0 || y_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (Mx <= 0 || My <= 0 || My % g.Wo) return GEN_NO(RAD_E_SHAPE);
    return enc_status(gen_conv2d_unfold_bf16(gen_addr(X), gen_addr(cu), V ? gen_addr(V) : 0,
                                             gen_addr(Y), (int)(My / g.Wo), &g, (int)x_ld,
                                             (int)y_ld, (long)(uintptr_t)s));
}

extern "C" int gen_rad_conv1d_dw(const RadArgs* a, RadStream s) {
    const RadTensor* X = gen_opt(a, 0), *Wt = gen_opt(a, 1), *cu = gen_opt(a, 2);
    const RadTensor* Y = gen_opt(a, 3), *B  = gen_opt(a, 4);
    if (!X || !Wt || !cu || !Y) return GEN_NO(RAD_E_INVAL);
    const bool f32 = X->dtype == RAD_F32;
    if (f32) {
        if (Wt->dtype != RAD_F32 || Y->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    } else {
        GEN_NEED(dt_bf16(X));
        GEN_NEED(dt_bf16(Wt));
        GEN_NEED(dt_bf16(Y));
    }
    if (B && B->dtype != RAD_BF16 && B->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    GEN_NEED(check_cu(cu));
    if (!gen_contig(Wt) || (B && !gen_contig(B))) return GEN_NO(RAD_E_STRIDE);
    const long long C = gen_geti_or(a, "n", 0), K = gen_geti_or(a, "k", 0);
    const long long cdiv = gen_geti_or(a, "cu_div", 1), dil = gen_geti_or(a, "dil", 1);
    const long long causal = gen_geti_or(a, "causal", 1);
    const long long stated = gen_geti_or(a, "pad", (K - 1) / 2);
    const long long pad = causal ? K - 1 : stated;
    if (!causal && (!(K & 1) || stated != (K - 1) / 2)) return GEN_NO(RAD_E_SHAPE);
    if (C <= 0 || K <= 0 || cdiv <= 0 || dil <= 0 || gen_numel(Wt) < C * K ||
        (B && gen_numel(B) < C))
        return GEN_NO(RAD_E_SHAPE);
    long long Mx = 0, My = 0;
    const long long x_ld = gen_rows_pitch(X, C, &Mx);
    const long long y_ld = gen_rows_pitch(Y, C, &My);
    if (x_ld < 0 || y_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (My <= 0 || Mx < My) return GEN_NO(RAD_E_SHAPE);
    if (f32) {
        return enc_status(gen_conv1d_dw_f32(gen_addr(X), gen_addr(Wt), gen_addr(cu), gen_addr(Y),
                                            (int)My, (int)C, (int)K, (int)cdiv,
                                            (int)(gen_numel(cu) - 1), (int)x_ld, (int)y_ld,
                                            (long)(uintptr_t)s, (int)pad, B ? gen_addr(B) : 0,
                                            B && B->dtype == RAD_F32 ? 1 : 0, (int)dil));
    }
    return enc_status(gen_conv1d_dw_bf16(gen_addr(X), gen_addr(Wt), gen_addr(cu), gen_addr(Y),
                                         (int)My, (int)C, (int)K, (int)cdiv,
                                         (int)(gen_numel(cu) - 1), (int)x_ld, (int)y_ld,
                                         (long)(uintptr_t)s, (int)pad, B ? gen_addr(B) : 0,
                                         B && B->dtype == RAD_F32 ? 1 : 0, (int)dil));
}

extern "C" int gen_rad_rel_sinusoid(const RadArgs* a, RadStream s) {
    const RadTensor* Y = gen_opt(a, 0);
    if (!Y) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_bf16(Y));
    const long long n = gen_geti_or(a, "n", 0);
    if (n <= 0 || (n & 1)) return GEN_NO(RAD_E_SHAPE);
    long long M = 0;
    const long long y_ld = gen_rows_pitch(Y, n, &M);
    if (y_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (M <= 0) return GEN_NO(RAD_E_SHAPE);
    const double mt = (double)(float)gen_getf(a, "max_timescale", 10000.0);
    return enc_status(gen_rel_sinusoid_bf16(gen_addr(Y), (int)M, (int)n, mt, (int)y_ld,
                                            (long)(uintptr_t)s));
}

extern "C" int gen_rad_seg_sinusoid(const RadArgs* a, RadStream s) {
    const RadTensor* cu = gen_opt(a, 0), *Y = gen_opt(a, 1);
    if (!cu || !Y) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_bf16(Y));
    GEN_NEED(check_cu(cu));
    const long long n = gen_geti_or(a, "n", 0), period = gen_geti_or(a, "period", 0);
    const long long cdiv = gen_geti_or(a, "cu_div", 1);
    if (n <= 0 || (n & 1) || period <= 0 || cdiv <= 0) return GEN_NO(RAD_E_SHAPE);
    long long M = 0;
    const long long y_ld = gen_rows_pitch(Y, n, &M);
    if (y_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (M <= 0) return GEN_NO(RAD_E_SHAPE);
    const double mt = (double)(float)gen_getf(a, "max_timescale", 10000.0);
    return enc_status(gen_seg_sinusoid_bf16(gen_addr(cu), (int)(gen_numel(cu) - 1), gen_addr(Y),
                                            (int)M, (int)n, (int)period, (int)cdiv, mt, (int)y_ld,
                                            (long)(uintptr_t)s));
}

extern "C" int gen_rad_attn_local_rel(const RadArgs* a, RadStream s) {
    const RadTensor* q = gen_opt(a, 0), *k = gen_opt(a, 1), *v = gen_opt(a, 2);
    const RadTensor* rk = gen_opt(a, 3), *pds = gen_opt(a, 4), *cu = gen_opt(a, 5);
    const RadTensor* o = gen_opt(a, 6);
    if (!q || !k || !v || !rk || !pds || !cu || !o) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_bf16(q));
    GEN_NEED(dt_bf16(k));
    GEN_NEED(dt_bf16(v));
    GEN_NEED(dt_bf16(rk));
    GEN_NEED(dt_bf16(o));
    if (pds->dtype != RAD_BF16 && pds->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    GEN_NEED(check_cu(cu));
    if (!gen_contig(pds)) return GEN_NO(RAD_E_STRIDE);
    if (gen_geti_or(a, "right", 0) != 0) return GEN_NO(RAD_E_UNSUPPORTED);
    LocalRelGeom g{};
    g.D = (int)gen_geti_or(a, "head_dim", 0);
    g.H = (int)gen_geti_or(a, "n_head", 0);
    g.L = (int)gen_geti_or(a, "left", 0);
    g.cdiv = (int)gen_geti_or(a, "cu_div", 1);
    g.cap = (float)gen_getf(a, "softcap", 0.0);
    if (g.D <= 0 || g.H <= 0 || g.L < 0 || g.L + 1 > kLrMaxKeys || g.cdiv <= 0 || !(g.cap > 0.0f))
        return GEN_NO(RAD_E_SHAPE);
    const long long Wd = (long long)g.H * g.D;
    if (gen_numel(pds) < g.D || gen_numel(rk) < (long long)(g.L + 1) * Wd) return GEN_NO(RAD_E_SHAPE);
    long long Mq = 0, Mk = 0, Mv = 0, Mr = 0, Mo = 0;
    const long long q_ld = gen_rows_pitch(q, Wd, &Mq), k_ld = gen_rows_pitch(k, Wd, &Mk);
    const long long v_ld = gen_rows_pitch(v, Wd, &Mv), r_ld = gen_rows_pitch(rk, Wd, &Mr);
    const long long o_ld = gen_rows_pitch(o, Wd, &Mo);
    if (q_ld < 0 || k_ld < 0 || v_ld < 0 || r_ld < 0 || o_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (Mo <= 0 || Mq < Mo || Mk < Mo || Mv < Mo) return GEN_NO(RAD_E_SHAPE);
    g.S = (int)(gen_numel(cu) - 1);
    g.pds_f32 = pds->dtype == RAD_F32;
    g.qs = (float)(1.0 / std::sqrt((double)g.D) / std::log(2.0));
    g.ks = (float)(std::log(1.0 + std::exp(1.0)) / std::log(2.0));
    g.q_ld = (uint32_t)q_ld; g.k_ld = (uint32_t)k_ld; g.v_ld = (uint32_t)v_ld;
    g.r_ld = (uint32_t)r_ld; g.o_ld = (uint32_t)o_ld;
    return enc_status(gen_attn_local_rel_bf16(gen_addr(q), gen_addr(k), gen_addr(v), gen_addr(rk),
                                              gen_addr(pds), gen_addr(cu), gen_addr(o), (int)Mo, &g,
                                              (long)(uintptr_t)s));
}

// ---------------------------------------------------------------------------- subframe_expand
// ref_subframe_expand: y[i * mult + j, c] = x[i, c] + w[j, c], the f32 sum rounded once. One
// encoder row covers `mult` frames and each of them carries the row's state plus that frame's own
// learned embedding, which is what lets an alignment head read a clip's rows at spectrogram
// resolution. The row axis is grid-strided as it is everywhere else in this file.
//
// ref stops at the last row x covers and leaves the rest of y to its caller; this writes them zero.
// That is what the operation means, and the two agree wherever ref writes.
__global__ __launch_bounds__(kThreads) void subframe_expand_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, uint16_t* __restrict__ y,
    uint32_t n, uint32_t mult, uint32_t xr, uint32_t yr, uint32_t x_ld, uint32_t w_ld,
    uint32_t y_ld) {
    const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
    if (c >= n) return;
    for (uint32_t r = blockIdx.y; r < yr; r += gridDim.y) {
        const uint32_t i = r / mult, j = r - i * mult;
        y[(size_t)r * y_ld + c] =
            i < xr ? f32_to_bf16(bf2f(x[(size_t)i * x_ld + c]) + bf2f(w[(size_t)j * w_ld + c]))
                   : (uint16_t)0;
    }
}

extern "C" int gen_subframe_expand_bf16(long x, long w, long y, int n, int mult, int xr, int yr,
                                        int x_ld, int w_ld, int y_ld, long stream) {
    if (!x || !w || !y) return -1;
    if (n <= 0 || mult <= 0 || xr <= 0 || yr <= 0) return -2;
    hipLaunchKernelGGL(subframe_expand_kernel, row_grid(n, yr), dim3(kThreads), 0,
                       (hipStream_t)stream, (const uint16_t*)x, (const uint16_t*)w, (uint16_t*)y,
                       (uint32_t)n, (uint32_t)mult, (uint32_t)xr, (uint32_t)yr, (uint32_t)x_ld,
                       (uint32_t)w_ld, (uint32_t)y_ld);
    return hip_rc();
}

extern "C" int gen_rad_subframe_expand(const RadArgs* a, RadStream s) {
    const RadTensor* X = gen_opt(a, 0), *W = gen_opt(a, 1), *Y = gen_opt(a, 2);
    if (!X || !W || !Y) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_bf16(X));
    GEN_NEED(dt_bf16(W));
    GEN_NEED(dt_bf16(Y));
    if (!gen_contig(W)) return GEN_NO(RAD_E_STRIDE);
    const long long n = gen_geti_or(a, "n", 0), mult = gen_geti_or(a, "mult", 0);
    if (n <= 0 || mult <= 0 || gen_numel(W) < mult * n) return GEN_NO(RAD_E_SHAPE);
    long long Mx = 0, Mw = 0, My = 0;
    const long long x_ld = gen_rows_pitch(X, n, &Mx), w_ld = gen_rows_pitch(W, n, &Mw);
    const long long y_ld = gen_rows_pitch(Y, n, &My);
    if (x_ld < 0 || w_ld < 0 || y_ld < 0) return GEN_NO(RAD_E_STRIDE);
    /* y may run past what x covers: ref takes `ni = min(xr, ceil(yr / mult))` and stops there, and
     * this writes the tail zero rather than leaving it. Requiring x to cover y would refuse a
     * geometry both serve. */
    if (My <= 0) return GEN_NO(RAD_E_SHAPE);
    return enc_status(gen_subframe_expand_bf16(gen_addr(X), gen_addr(W), gen_addr(Y), (int)n,
                                              (int)mult, (int)Mx, (int)My, (int)x_ld, (int)w_ld,
                                              (int)y_ld, (long)(uintptr_t)s));
}

// ---------------------------------------------------------------------------- seg_groupnorm
// ref_seg_groupnorm: one group over the whole segment. A clip-wide GroupNorm whose statistics leave
// the masked rows out, which is what an alignment head's norm does over a clip padded to whole
// rows: for every cu_seqlens segment, the mean and the biased variance of every channel of every
// kept row, then v = (x - mean) rstd w[c] + b[c], with a masked row's output zero and a segment
// with no kept row leaving its rows zero. y may be x.
//
// Two launches: a statistics kernel, one block a segment, and an apply kernel that needs no
// reduction and is grid-strided over rows as everything else here is. The accumulation is f64
// throughout and only the store narrows.
//
// One pass of the sum and the sum of squares stands in for ref's two. They agree to f64's precision
// on bf16 inputs -- 9e5 elements cost about 1e-13 relative, against a bf16 store's 4e-3 -- and a
// second pass would re-read what is already in registers.
/* The per-segment statistics the apply kernel reads: the mean as f32 (ref narrows it there too),
 * the reciprocal standard deviation, and the kept count, which decides whether the segment writes
 * anything at all. A kept count past 2^24 would not survive as f32, and a segment holds far fewer
 * rows than that. */
constexpr int kSgnStats = 4;

/* One block a segment. The statistics are a reduction over the segment's kept rows and every
 * channel of them, which is the whole point of the op, and splitting it across row chunks would
 * need a partial buffer, a merge launch, and a scratch hook -- and a scratch hook runs at declare,
 * on parameters alone, so it could only size itself for the worst segment count M admits: 20 MiB
 * here to save a few hundred microseconds of a pass whose GEMMs are 810 GFLOP. One block a segment
 * is the honest trade, and the apply kernel below is fully parallel anyway. */
__global__ __launch_bounds__(kThreads) void seg_groupnorm_stats_kernel(
    const uint16_t* __restrict__ x, const int* __restrict__ cu, const int* __restrict__ mask,
    float* __restrict__ stats, uint32_t n, float eps, uint32_t x_ld) {
    __shared__ double sh[3][kThreads];
    const uint32_t s = blockIdx.y, tid = threadIdx.x;
    const uint32_t r0 = (uint32_t)cu[s], r1 = (uint32_t)cu[s + 1];
    double sum = 0.0, sq = 0.0;
    uint32_t kept = 0;
    for (uint32_t r = r0; r < r1; ++r) {
        if (mask && mask[r] == 0) continue;
        ++kept;
        const uint16_t* xr = x + (size_t)r * x_ld;
        for (uint32_t c = tid; c < n; c += kThreads) {
            const double v = (double)bf2f(xr[c]);
            sum += v;
            sq += v * v;
        }
    }
    sh[0][tid] = sum;
    sh[1][tid] = sq;
    sh[2][tid] = (double)kept;
    __syncthreads();
    for (uint32_t h = kThreads / 2; h > 0; h >>= 1) {
        if (tid < h) {
            sh[0][tid] += sh[0][tid + h];
            sh[1][tid] += sh[1][tid + h];
            sh[2][tid] += sh[2][tid + h];
        }
        __syncthreads();
    }
    if (tid != 0) return;
    /* The totals come out of the shared array, not out of sum and sq: those are THREAD 0's
     * partials, which cover one channel in n. Read them back and the statistics are the segment's;
     * read the locals and the variance is n times too small, so the standard deviation is the
     * square root of n too large -- a 16-fold error at the model's 256 channels that still looks
     * like a normalisation. `kept` is the exception: every thread walks the same rows, so its own
     * copy is already the segment's count and needs no reduction to be right. */
    const double total = sh[0][0], totsq = sh[1][0];
    const uint32_t k = kept;
    const double cnt = (double)k * (double)n;
    const double mu = k > 0 ? total / cnt : 0.0;
    const double var = totsq / cnt - mu * mu;
    float* o = stats + (size_t)s * kSgnStats;
    o[0] = (float)mu;
    o[1] = k > 0 ? 1.0f / sqrtf(fmaxf((float)var, 0.0f) + eps) : 0.0f;
    o[2] = (float)k;
}

__global__ __launch_bounds__(kThreads) void seg_groupnorm_apply_kernel(
    const uint16_t* __restrict__ x, const int* __restrict__ cu, const int* __restrict__ mask,
    const float* __restrict__ stats, const uint16_t* __restrict__ w, const uint16_t* __restrict__ b,
    uint16_t* __restrict__ y, uint32_t n, uint32_t S, uint32_t rows, uint32_t x_ld, uint32_t y_ld) {
    const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
    if (c >= n) return;
    const float wc = bf2f(w[c]), bc = bf2f(b[c]);
    for (uint32_t r = blockIdx.y; r < rows; r += gridDim.y) {
        /* The segments are few -- a sequence count -- so finding a row's is cheaper than a map. */
        uint32_t s = 0;
        while (s + 1 < S && (uint32_t)cu[s + 1] <= r) ++s;
        const float* o = stats + (size_t)s * kSgnStats;
        const bool on = !mask || mask[r] != 0;
        y[(size_t)r * y_ld + c] =
            (on && o[2] > 0.0f)
                ? f32_to_bf16((bf2f(x[(size_t)r * x_ld + c]) - o[0]) * o[1] * wc + bc)
                : (uint16_t)0;
    }
}

struct SgnGeom {
    const uint16_t *x = nullptr, *w = nullptr, *b = nullptr;
    const int *cu = nullptr, *mask = nullptr;
    uint16_t *y = nullptr;
    uint32_t n = 0, S = 0, rows = 0, x_ld = 0, y_ld = 0;
    float eps = 0.0f;
    int64_t M = 0;
};

static inline int sgn_fill(const RadArgs* a, SgnGeom* g) {
    const RadTensor *X = gen_opt(a, 0), *W = gen_opt(a, 1), *B = gen_opt(a, 2),
                  *cu = gen_opt(a, 3), *mask = gen_opt(a, 4), *Y = gen_opt(a, 5);
    if (!X || !W || !B || !cu || !Y) return RAD_E_INVAL;
    int st = dt_bf16(X);
    if (st != RAD_OK) return st;
    st = dt_bf16(W);
    if (st != RAD_OK) return st;
    st = dt_bf16(B);
    if (st != RAD_OK) return st;
    st = dt_bf16(Y);
    if (st != RAD_OK) return st;
    if (mask && mask->dtype != RAD_I32) return RAD_E_DTYPE;
    if (!gen_contig(W) || !gen_contig(B)) return RAD_E_STRIDE;
    st = check_cu(cu);
    if (st != RAD_OK) return st;
    const long long n = gen_geti_or(a, "n", 0), M = gen_geti_or(a, "M", 0);
    if (n <= 0 || M <= 0) return RAD_E_SHAPE;
    g->M = M;
    long long Mx = 0, Mw = 0, Mb = 0, My = 0;
    const long long x_ld = gen_rows_pitch(X, n, &Mx);
    const long long w_ld = gen_rows_pitch(W, n, &Mw), b_ld = gen_rows_pitch(B, n, &Mb);
    const long long y_ld = gen_rows_pitch(Y, n, &My);
    if (x_ld < 0 || w_ld < 0 || b_ld < 0 || y_ld < 0 || x_ld > UINT32_MAX || y_ld > UINT32_MAX)
        return RAD_E_STRIDE;
    g->x_ld = (uint32_t)x_ld;
    g->y_ld = (uint32_t)y_ld;
    if (gen_numel(W) < n || gen_numel(B) < n) return RAD_E_SHAPE;
    if (My <= 0 || Mx < My) return RAD_E_SHAPE;
    g->S = (uint32_t)(gen_numel(cu) - 1);
    if (g->S == 0) return RAD_E_SHAPE;
    g->n = (uint32_t)n;
    g->rows = (uint32_t)My;
    g->x = (const uint16_t*)gen_addr(X);
    g->w = (const uint16_t*)gen_addr(W);
    g->b = (const uint16_t*)gen_addr(B);
    g->y = (uint16_t*)gen_addr(Y);
    g->cu = (const int*)gen_addr(cu);
    g->mask = mask ? (const int*)gen_addr(mask) : nullptr;
    g->eps = (float)gen_getf(a, "eps", 1e-5);
    /* No check of cu's VALUES here, and the reason is worth writing down: cu is a batch operand,
     * so gen_addr is a device pointer, and reading it on the host at issue reads whatever the
     * last transfer left there rather than this step's bounds. The kernel reads cu[s] and
     * cu[s + 1] on the device, where they are this step's, and that is the only place the values
     * are known. check_cu above is the structural half -- the dtype, the contiguity and the
     * count -- and it needs no values. */
    return RAD_OK;
}

/* The statistics, kSgnStats floats a segment. They cannot go in a row of y or x: the apply kernel
 * reads them for every row and writes every row, so a block normalising row 0 would clobber the
 * head of y that another block is still reading its statistics from.
 *
 * The hook runs at declare, on parameters alone, so it cannot see cu and so cannot know the
 * segment count. It sizes for M segments instead: a segment of no rows contributes nothing to the
 * statistics and no row to the output, so a segment count past the row count is a degenerate batch
 * the launcher refuses rather than one the buffer silently overflows. */
extern "C" int64_t gen_rad_seg_groupnorm_scratch(const RadArgs* a) {
    const long long M = gen_geti_or(a, "M", 0);
    return M > 0 ? (int64_t)M * kSgnStats * (int64_t)sizeof(float) : 0;
}

/* Both launches, in one place, returning what enc_status reads. GEN_TRY wraps its argument in
 * parentheses and hipLaunchKernelGGL expands to a do-while, so a launch cannot go inside it. */
static int sgn_launch(const SgnGeom& g, float* stats, hipStream_t stm) {
    hipLaunchKernelGGL(seg_groupnorm_stats_kernel, dim3(1, g.S), dim3(kThreads), 0, stm, g.x, g.cu,
                       g.mask, stats, g.n, g.eps, g.x_ld);
    if (hipGetLastError() != hipSuccess) return -4;
    hipLaunchKernelGGL(seg_groupnorm_apply_kernel, row_grid((int)g.n, (int)g.rows), dim3(kThreads),
                       0, stm, g.x, g.cu, g.mask, stats, g.w, g.b, g.y, g.n, g.S, g.rows, g.x_ld,
                       g.y_ld);
    return hip_rc();
}

extern "C" int gen_rad_seg_groupnorm(const RadArgs* a, RadStream s) {
    SgnGeom g;
    const int st = sgn_fill(a, &g);
    if (st != RAD_OK) return GEN_NO(st);
    if (!a->scratch || a->scratch_bytes < (int64_t)g.S * kSgnStats * (int64_t)sizeof(float))
        return GEN_NO(RAD_E_SCRATCH);
    return enc_status(sgn_launch(g, (float*)a->scratch, (hipStream_t)s));
}
