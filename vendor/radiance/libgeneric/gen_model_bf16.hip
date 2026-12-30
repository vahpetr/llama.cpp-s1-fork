/* gen_model_bf16.hip -- hardware-neutral core bf16/f32 model ops:
 * embed_lookup, embed_lookup_q, gather_rows, gather_rows_u8, scatter_rows_u8, scatter_rows_bf16,
 * softmax2, softmax (f32), cast, rmsnorm, rmsnorm_rows, add_rmsnorm, rmsnorm_p, add, mul,
 * mul_weight, sigmoid, fill, logit_softcap, multimax, scale, silu_mul, gelu_mul, iota, cu_repeat.
 * Shared across gfx9/gfx11/gfx12 with portable helpers. */
#include "gen_common.h"
#include "gen_chain.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

constexpr uint32_t kWave    = 32;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kWaves   = kThreads / kWave;

// Sum across the block, broadcast to every thread: one LDS round trip after the wave reduction.
template <uint32_t NW>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    v = gen_wave_sum32(v);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    __syncthreads();
    return s;
}

// ---------------------------------------------------------------------------- embed_lookup
// ref_embed_lookup. One block per token; a negative id, or one at or above n_vocab, writes a zero
// row.
//
// `vocab_off` is the first global row of this rank's table, making the embedding vocab-parallel:
// ids stay global, a rank subtracts the offset, and another rank's token takes the zero-row path.
// Summing the ranks reconstructs x. `mult` scales every entry with one rounding (Gemma's
// sqrt(hidden)); 1 is a plain copy.
//
template <bool VEC8, class CH = GenUnchained>
__global__ __launch_bounds__(kThreads) void embed_lookup_kernel(
    const int32_t* __restrict__ tok, const uint16_t* __restrict__ wte, uint16_t* __restrict__ x,
    uint32_t M, uint32_t n_embd, int32_t n_vocab, int32_t vocab_off, uint32_t x_ld, float mult) {
    if constexpr (CH::on) gen_chain_wait_vec();
    const uint32_t m = blockIdx.x;
    if (m < M) {
        uint32_t zv = 0u;
#if defined(__HIP_DEVICE_COMPILE__)
        asm("" : "+v"(zv));
#endif
        const int32_t raw_id = *(const __attribute__((address_space(1))) int32_t*)(
            (const uint8_t*)(tok + m) + zv);
        const int32_t id = __builtin_amdgcn_readfirstlane(raw_id) - vocab_off;
        uint16_t* __restrict__ dst = x + (size_t)m * x_ld;
        if constexpr (VEC8) {
            const uint32_t n8 = n_embd >> 3;
            uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(dst);
            if (id < 0 || id >= n_vocab) {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                for (uint32_t i = threadIdx.x; i < n8; i += kThreads) dst4[i] = z;
            } else {
                const uint4* __restrict__ src4 =
                    reinterpret_cast<const uint4*>(wte + (size_t)id * n_embd);
                if (mult == 1.0f) {
                    for (uint32_t i = threadIdx.x; i < n8; i += kThreads) dst4[i] = src4[i];
                } else {
                    for (uint32_t i = threadIdx.x; i < n8; i += kThreads) {
                        const uint4 v = src4[i];
                        auto sc2 = [&](uint32_t p) -> uint32_t {
                            const uint16_t a = f32_to_bf16(bf16_to_f32((uint16_t)(p & 0xFFFFu)) * mult);
                            const uint16_t b = f32_to_bf16(bf16_to_f32((uint16_t)(p >> 16)) * mult);
                            return (uint32_t)a | ((uint32_t)b << 16);
                        };
                        dst4[i] = make_uint4(sc2(v.x), sc2(v.y), sc2(v.z), sc2(v.w));
                    }
                }
            }
        } else {
            if (id < 0 || id >= n_vocab) {
                for (uint32_t i = threadIdx.x; i < n_embd; i += kThreads) dst[i] = 0;
            } else {
                const uint16_t* __restrict__ src = wte + (size_t)id * n_embd;
                if (mult == 1.0f) {
                    for (uint32_t i = threadIdx.x; i < n_embd; i += kThreads) dst[i] = src[i];
                } else {
                    for (uint32_t i = threadIdx.x; i < n_embd; i += kThreads)
                        dst[i] = f32_to_bf16(bf16_to_f32(src[i]) * mult);
                }
            }
        }
    }
    if constexpr (CH::on) gen_chain_done();
}

// ---------------------------------------------------------------------------- embed_lookup_q
// ref_embed_lookup_q. x[m] = bf16(wte[id] * scale), from a table of E4M3 codes with one scale (Q)
// or plain bf16; an absent scale is one. This is the n-gram table's gather
// (arch/common/rad_block_ple.h) when --ngram-placement lets a card read the table, in VRAM or in
// pinned host memory over the link.
//
// One thread per quad of entries: an n-gram row is only 160 entries, so a block per row would
// leave most threads idle. Consecutive threads take consecutive quads. V = 1 walks one entry at a
// time, for widths or pitches the quad's 4- and 8-byte accesses would misalign.
//
// Bit-identical to libavx's lookup table: a code decodes to f32 exactly (v_cvt_pk_f32_fp8 or the
// software form in r4d_fp8_wmma.h), the scale product rounds once in f32, and f32_to_bf16 rounds
// to nearest even. An id outside [0, n_vocab) after the offset writes a zero row.
template <uint32_t V, bool Q, class CH = GenUnchained>
__global__ __launch_bounds__(kThreads) void embed_lookup_q_kernel(
    const int32_t* __restrict__ tok, const void* __restrict__ wte, const void* __restrict__ sc,
    uint32_t sc_f32, uint32_t sc_row, uint16_t* __restrict__ x, uint32_t M, uint32_t n_embd,
    int32_t n_vocab, int32_t vocab_off, uint32_t x_ld) {
    if constexpr (CH::on) gen_chain_wait();
    const uint32_t per_row = n_embd / V;
    const uint64_t g = (uint64_t)blockIdx.x * kThreads + threadIdx.x;
    if (g < (uint64_t)M * per_row) {
        const uint32_t m = (uint32_t)(g / per_row), j = (uint32_t)(g % per_row) * V;
        const int32_t id = tok[m] - vocab_off;
        uint16_t* __restrict__ dst = x + (size_t)m * x_ld + j;
        if (id < 0 || id >= n_vocab) {
            if constexpr (V == 4) *(uint2*)dst = make_uint2(0u, 0u);
            else                  dst[0] = 0;
        } else {
            const uint32_t si = sc_row ? (uint32_t)id : 0u;
            const float s = !sc ? 1.0f : sc_f32 ? ((const float*)sc)[si] : bf16_to_f32(((const uint16_t*)sc)[si]);
            const size_t at = (size_t)id * n_embd + j;
            float v[V];
            if constexpr (Q && V == 4) {
                const uint32_t q = *(const uint32_t*)((const uint8_t*)wte + at);
                v[0] = gen_e4m3_to_f32(q & 0xffu);
                v[1] = gen_e4m3_to_f32((q >> 8) & 0xffu);
                v[2] = gen_e4m3_to_f32((q >> 16) & 0xffu);
                v[3] = gen_e4m3_to_f32((q >> 24) & 0xffu);
            } else if constexpr (Q) {
                v[0] = gen_e4m3_to_f32(((const uint8_t*)wte)[at]);
            } else if constexpr (V == 4) {
                const uint2 b = *(const uint2*)((const uint16_t*)wte + at);
                v[0] = bf16_to_f32((uint16_t)b.x); v[1] = bf16_to_f32((uint16_t)(b.x >> 16));
                v[2] = bf16_to_f32((uint16_t)b.y); v[3] = bf16_to_f32((uint16_t)(b.y >> 16));
            } else {
                v[0] = bf16_to_f32(((const uint16_t*)wte)[at]);
            }
            if constexpr (V == 4) {
                *(uint2*)dst = make_uint2(
                    (uint32_t)f32_to_bf16(v[0] * s) | ((uint32_t)f32_to_bf16(v[1] * s) << 16),
                    (uint32_t)f32_to_bf16(v[2] * s) | ((uint32_t)f32_to_bf16(v[3] * s) << 16));
            } else {
                dst[0] = f32_to_bf16(v[0] * s);
            }
        }
    }
    if constexpr (CH::on) gen_chain_done();
}

// ---------------------------------------------------------------------------- gather_rows
// ref_gather_rows. Like the embedding gather, with the same negative-index rule, but the source
// row pitch is the caller's: it gathers from padded activation buffers (one logits row per
// sequence out of a prefill chunk).
//
template <class CH = GenUnchained>
__global__ __launch_bounds__(kThreads) void gather_rows_kernel(
    const uint16_t* __restrict__ x, const int32_t* __restrict__ idx, uint16_t* __restrict__ y,
    uint32_t n, int32_t src_rows, uint32_t x_ld, uint32_t y_ld) {
    if constexpr (CH::on) gen_chain_wait();
    const uint32_t m = blockIdx.x;
    const int32_t r = idx[m];
    uint16_t* __restrict__ dst = y + (size_t)m * y_ld;
    if (r < 0 || r >= src_rows) {
        for (uint32_t i = threadIdx.x; i < n; i += kThreads) dst[i] = 0;
    } else {
        const uint16_t* __restrict__ src = x + (size_t)r * x_ld;
        for (uint32_t i = threadIdx.x; i < n; i += kThreads) dst[i] = src[i];
    }
    if constexpr (CH::on) gen_chain_done();
}

// ---------------------------------------------------------------- byte row gather / scatter
//
// ref_gather_rows and ref_scatter_rows at dtype u8. Separate from the bf16 pair because these move
// opaque bytes: the KV pool's tier traffic, where a row is one layer's fragment of one block.
// libref's bf16 path loads through float, which need not preserve a NaN payload; at u8 every value
// is exact in float, so oracle and kernel agree on any payload.
//
// One uchar4 per thread step. The registry constrains `n` to a multiple of 16, so there is no
// ragged path.
__global__ __launch_bounds__(kThreads) void gather_rows_u8_kernel(
    const uchar4* __restrict__ x, const int32_t* __restrict__ idx, uchar4* __restrict__ y,
    uint32_t n4, int32_t src_rows, uint32_t x_ld4, uint32_t y_ld4) {
    const uint32_t m = blockIdx.x;
    const int32_t r = idx[m];
    uchar4* __restrict__ dst = y + (size_t)m * y_ld4;
    if (r < 0 || r >= src_rows) {
        const uchar4 z = make_uchar4(0, 0, 0, 0);
        for (uint32_t i = threadIdx.x; i < n4; i += kThreads) dst[i] = z;
        return;
    }
    const uchar4* __restrict__ src = x + (size_t)r * x_ld4;
    for (uint32_t i = threadIdx.x; i < n4; i += kThreads) dst[i] = src[i];
}

// The mirror. A negative index writes nothing: the destination is a live pool, so the gather's
// zero-fill would be data loss here.
__global__ __launch_bounds__(kThreads) void scatter_rows_u8_kernel(
    const uchar4* __restrict__ v, const int32_t* __restrict__ idx, uchar4* __restrict__ x,
    uint32_t n4, int32_t dst_rows, uint32_t v_ld4, uint32_t x_ld4) {
    const uint32_t m = blockIdx.x;
    const int32_t r = idx[m];
    if (r < 0 || r >= dst_rows) return;
    const uchar4* __restrict__ src = v + (size_t)m * v_ld4;
    uchar4* __restrict__ dst = x + (size_t)r * x_ld4;
    for (uint32_t i = threadIdx.x; i < n4; i += kThreads) dst[i] = src[i];
}

// ---------------------------------------------------------------------------- rmsnorm
// ref_rmsnorm: y = x * rsqrt(mean(x^2) + eps) * (w + wadd).
//
// `wadd` is added to the gain in f32 after the load: it is GemmaRMSNorm's `1 +` (Qwen3.5,
// Qwen3-Next and Gemma store a zero-centred gamma), and forming `1 + w` in bf16 loses 0.3% per
// channel. r4d_rmsnorm_had_quant_i8 takes the same argument.
//
// The gain is f32 or bf16 (WF32), read off the operand by the shim. Architecture plugins declare
// norm gains RAD_F32, since they are small and a rounded gain shows in the norm.
//
// Two passes over the row: n is 256 (a QK-norm head) or 5120 (the hidden state), so the row is in
// L1 for the second pass, and one-pass Welford would only change the rounding.
//
// `TX` is the row's element: bf16, or f32 for a residual stream kept in f32 (a video decoder's),
// read as it is; the output is bf16 either way.
__device__ __forceinline__ float act_f32(uint16_t v) { return bf16_to_f32(v); }
__device__ __forceinline__ float act_f32(float v) { return v; }
__device__ __forceinline__ void st_act(uint16_t* p, float v) { *p = f32_to_bf16(v); }
__device__ __forceinline__ void st_act(float* p, float v) { *p = v; }

template <bool WF32, uint32_t THR, class CH = GenUnchained, typename TX = uint16_t>
__global__ __launch_bounds__(THR) void rmsnorm_kernel(
    const TX* __restrict__ x, const void* __restrict__ w, uint16_t* __restrict__ y,
    uint32_t n, float eps, float wadd, float mult, uint32_t x_ld, uint32_t y_ld, uint32_t M) {
    if constexpr (CH::on) gen_chain_wait_vec();
    __shared__ float lds[THR / kWave];
    const uint32_t m = blockIdx.x;
    if (m < M) {
        const TX* __restrict__ xr = x + (size_t)m * x_ld;
        uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
        float ss = gen_lanes_sumsq(xr, n, [](TX h) { return act_f32(h); });
        ss = block_sum<THR / kWave>(ss, lds);
        const float s = rsqrtf(ss / (float)n + eps);
        for (uint32_t i = threadIdx.x; i < n; i += THR) {
            const float g = !w ? 1.0f : WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
            yr[i] = f32_to_bf16(act_f32(xr[i]) * s * (g + wadd) * mult);
        }
    }
    if constexpr (CH::on) gen_chain_done();
}

// ---------------------------------------------------------------------------- add_rmsnorm
template <bool WF32, uint32_t THR, class CH = GenUnchained>
__global__ __launch_bounds__(THR) void add_rmsnorm_kernel(
    uint16_t* __restrict__ x, const uint16_t* __restrict__ a, const void* __restrict__ w,
    uint16_t* __restrict__ y, uint32_t n, float eps, float wadd, float mult, uint32_t x_ld,
    uint32_t a_ld, uint32_t y_ld, uint32_t M) {
    if constexpr (CH::on) gen_chain_wait_vec();
    __shared__ float lds[THR / kWave];
    const uint32_t m = blockIdx.x;
    if (m < M) {
        uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
        const uint16_t* __restrict__ ar = a + (size_t)m * a_ld;
        uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
        float ss = 0.0f;
        if constexpr (THR == kGenSumLanes) {
            for (uint32_t i = threadIdx.x; i < n; i += THR) {
                const uint16_t h = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(ar[i]));
                xr[i] = h;
                const float v = bf16_to_f32(h);
                ss += v * v;
            }
        } else {
            for (uint32_t i = threadIdx.x; i < n; i += THR)
                xr[i] = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(ar[i]));
            __syncthreads();
            ss = gen_lanes_sumsq(xr, n, [](uint16_t h) { return bf16_to_f32(h); });
        }
        ss = block_sum<THR / kWave>(ss, lds);
        const float s = rsqrtf(ss / (float)n + eps);
        for (uint32_t i = threadIdx.x; i < n; i += THR) {
            const float g = !w ? 1.0f : WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
            yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * s * (g + wadd) * mult);
        }
    }
    if constexpr (CH::on) gen_chain_done();
}

// ---------------------------------------------------------------------------- rmsnorm_p
// ref_rmsnorm_p: y = x * rsqrt(mean(x^2) + eps), rmsnorm with no gain. Gemma's attention applies
// it to V (llama.cpp's ggml_rms_norm(V, eps)), which has no checkpoint gain. Accumulates exactly as
// rmsnorm does, so the two agree bit for bit where rmsnorm's gain is one.
template <class CH = GenUnchained>
__global__ __launch_bounds__(kThreads) void rmsnorm_p_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    uint32_t n, float eps, uint32_t x_ld, uint32_t y_ld, uint32_t M) {
    if (CH::on) gen_chain_wait_vec();
    __shared__ float lds[kThreads / kWave];
    const uint32_t m = blockIdx.x;
    if (m < M) {   // a row the launch added past the full-card cliff (gen_cliff_rows)
        const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
        uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
        float ss = 0.0f;
        for (uint32_t i = threadIdx.x; i < n; i += kThreads) { const float v = bf16_to_f32(xr[i]); ss += v * v; }
        ss = block_sum<kThreads / kWave>(ss, lds);
        const float s = rsqrtf(ss / (float)n + eps);
        for (uint32_t i = threadIdx.x; i < n; i += kThreads)
            yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * s);
    }
    if (CH::on) gen_chain_done();
}

// ---------------------------------------------------------------------------- add / mul
// ref_add / ref_mul with one broadcast rule: an operand of exactly n elements against an output of
// rows*n broadcasts along rows; nothing else broadcasts, so shape bugs are not hidden.
// `b_step` 0 reads one element per row; with b_ld 0 too, a scalar for the whole op. `div` (add
// only) divides the sum after its rounding and rounds again, the last step of a mean summed
// pairwise; 1 is the plain sum.
//
// r4dchain_binary is the chained form (r4d_chain.h), taken at decode heights.
template <class CH = GenUnchained, typename TB = uint16_t>
__global__ __launch_bounds__(kThreads) void binary_kernel(
    const uint16_t* __restrict__ a, const TB* __restrict__ b, uint16_t* __restrict__ y,
    uint32_t n, uint32_t a_ld, uint32_t b_ld, uint32_t y_ld, int mul, uint32_t b_step, float div) {
    if constexpr (CH::on) gen_chain_wait_vec();
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ ar = a + (size_t)m * a_ld;
    const TB* __restrict__ br = b + (size_t)m * b_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) {
        const float u = bf16_to_f32(ar[i]), v = act_f32(br[i * b_step]);
        float r = mul ? u * v : u + v;
        if (div != 1.0f) r = bf16_to_f32(f32_to_bf16(r)) / div;
        yr[i] = f32_to_bf16(r);
    }
    if constexpr (CH::on) gen_chain_done();
}

/* Vectorized 128-bit (8 x bf16) binary add/mul with grid.y column parallelism for decode & prefill.
 * Bit-identical to binary_kernel at div == 1.0f, b_step == 1. */
constexpr uint32_t kBinVecThreads = 128;
template <class CH = GenUnchained>
__global__ __launch_bounds__(kBinVecThreads) void binary_bf16_vec8_kernel(
    const uint16_t* a, const uint16_t* b, uint16_t* y,
    uint32_t M, uint32_t ng8, uint32_t a_ld, uint32_t b_ld, uint32_t y_ld, int mul) {
    if constexpr (CH::on) gen_chain_wait_vec();
    for (uint32_t m = blockIdx.x; m < M; m += gridDim.x) {
        const uint4* ar = (const uint4*)(a + (size_t)m * a_ld);
        const uint4* br = (const uint4*)(b + (size_t)m * b_ld);
        uint4* yr = (uint4*)(y + (size_t)m * y_ld);
        for (uint32_t g = blockIdx.y * kBinVecThreads + threadIdx.x; g < ng8;
             g += gridDim.y * kBinVecThreads) {
            const uint4 va = ar[g];
            const uint4 vb = br[g];
            const uint32_t da[4] = { va.x, va.y, va.z, va.w };
            const uint32_t db[4] = { vb.x, vb.y, vb.z, vb.w };
            uint32_t dy[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float u0 = bf16_to_f32((uint16_t)(da[q] & 0xFFFFu));
                const float u1 = bf16_to_f32((uint16_t)(da[q] >> 16));
                const float v0 = bf16_to_f32((uint16_t)(db[q] & 0xFFFFu));
                const float v1 = bf16_to_f32((uint16_t)(db[q] >> 16));
                const uint16_t r0 = f32_to_bf16(mul ? u0 * v0 : u0 + v0);
                const uint16_t r1 = f32_to_bf16(mul ? u1 * v1 : u1 + v1);
                dy[q] = (uint32_t)r0 | ((uint32_t)r1 << 16);
            }
            yr[g] = make_uint4(dy[0], dy[1], dy[2], dy[3]);
        }
    }
    if constexpr (CH::on) gen_chain_done();
}

// The f32 form (a video decoder's residual stream, a vocoder's branch mean), with the same
// broadcast rule and `div`. Flat over the M x n extent: a vocoder's last stages are a few channels
// over a million rows, which a workgroup a row would leave mostly idle. `y` may be `a` (an
// in-place residual): each element is read before it is written, by the same thread. `b` may be
// bf16 (a bf16 projection added into an f32 stream), widened exactly on load as libref reads it.
template <class CH = GenUnchained, typename TB = float>
__global__ __launch_bounds__(kThreads) void binary_f32_kernel(
    const float* __restrict__ a, const TB* __restrict__ b, float* y, uint32_t n,
    uint32_t a_ld, uint32_t b_ld, uint32_t y_ld, int mul, uint32_t b_step, float div,
    uint64_t total) {
    if (CH::on) gen_chain_wait_vec();
    for (uint64_t t = (uint64_t)blockIdx.x * kThreads + threadIdx.x; t < total;
         t += (uint64_t)gridDim.x * kThreads) {
        const uint64_t m = t / n;
        const uint32_t i = (uint32_t)(t - m * n);
        const float u = a[m * a_ld + i], v = act_f32(b[m * b_ld + (size_t)i * b_step]);
        float r = mul ? u * v : u + v;
        if (div != 1.0f) r = r / div;
        y[m * y_ld + i] = r;
    }
    if (CH::on) gen_chain_done();
}

// ref_add / ref_mul over int32 (a drafter's ids and positions), computed as libref computes them:
// each operand read as f32, the f32 sum (or product), `div` applied to that rounded back to int32,
// then st_dt's integer store -- round to nearest even, saturate to [-2^31, 2^31 - 1], NaN to 0.
// Not a wrapping integer add: identical to one while |a|, |b| and |a + b| stay below 2^24.
__device__ __forceinline__ float i32_sat_round(float v) {
    if (v != v) return 0.0f;
    const float r = rintf(v);
    return r < -0x1p31f ? -0x1p31f : (r > 0x1p31f ? 0x1p31f : r);
}
__global__ __launch_bounds__(kThreads) void binary_i32_kernel(
    const int32_t* __restrict__ a, const int32_t* __restrict__ b, int32_t* y, uint32_t n,
    uint32_t a_ld, uint32_t b_ld, uint32_t y_ld, int mul, float div, uint64_t total) {
    for (uint64_t t = (uint64_t)blockIdx.x * kThreads + threadIdx.x; t < total;
         t += (uint64_t)gridDim.x * kThreads) {
        const uint64_t m = t / n;
        const uint32_t i = (uint32_t)(t - m * n);
        const float u = (float)a[m * a_ld + i], v = (float)b[m * b_ld + i];
        float r = mul ? u * v : u + v;
        if (div != 1.0f) r = i32_sat_round(r) / div;
        const float q = i32_sat_round(r);
        y[m * y_ld + i] = q >= 0x1p31f ? INT32_MAX : (int32_t)q;
    }
}

// ref_mul_weight over an f32 weight (a layer scale kept f32): y = x * w, one row of n elements
// broadcast down the rows, or with `w_step` 0 one element for the whole op.
//
// r4dchain_mul_wf32 is the chained form (r4d_chain.h), taken at decode heights.
template <class CH = GenUnchained>
__global__ __launch_bounds__(kThreads) void mul_wf32_kernel(
    const uint16_t* __restrict__ x, const float* __restrict__ w, uint16_t* __restrict__ y,
    uint32_t n, uint32_t x_ld, uint32_t y_ld, uint32_t w_step) {
    if constexpr (CH::on) gen_chain_wait_vec();
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads)
        yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * w[i * w_step]);
    if constexpr (CH::on) gen_chain_done();
}

// ref_mul_weight into an f32 output (a layer scale on a branch about to join an f32 residual):
// x bf16 or f32, the weight bf16 or f32, the product rounded once to f32. Flat, as the f32 binary.
template <typename TX, typename TW>
__global__ __launch_bounds__(kThreads) void mul_weight_f32_kernel(
    const TX* __restrict__ x, const TW* __restrict__ w, float* __restrict__ y, uint32_t n,
    uint32_t x_ld, uint32_t y_ld, uint32_t w_step, uint64_t total) {
    for (uint64_t t = (uint64_t)blockIdx.x * kThreads + threadIdx.x; t < total;
         t += (uint64_t)gridDim.x * kThreads) {
        const uint64_t m = t / n;
        const uint32_t i = (uint32_t)(t - m * n);
        y[m * y_ld + i] = act_f32(x[m * x_ld + i]) * act_f32(w[(size_t)i * w_step]);
    }
}

// ---------------------------------------------------------------------------- sigmoid
// ref_sigmoid, its own op so the selector can name a gated attention's sigmoid(gate).
//
// Row-wise with a pitch because the operand is a column slice: the gate is the second half of each
// head of an interleaved [tokens, heads, 2*head_dim] projection, `n` wide inside a stride of 2n.
//
// r4dchain_sigmoid is the chained form (r4d_chain.h), taken at decode heights.
template <class CH = GenUnchained, typename TY = uint16_t>
__global__ __launch_bounds__(kThreads) void sigmoid_kernel(
    const uint16_t* __restrict__ x, TY* __restrict__ y, uint32_t n, uint32_t x_ld,
    uint32_t y_ld) {
    if constexpr (CH::on) gen_chain_wait_vec();
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    TY* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads)
        st_act(yr + i, 1.0f / (1.0f + expf(-bf16_to_f32(xr[i]))));
    if constexpr (CH::on) gen_chain_done();
}

// ---------------------------------------------------------------------------- logit_softcap
/* Fast branchless tanh(z): <= 2e-6 rel error across all finite floats, exact +-1 at +-inf,
 * NaN preserved. Uses 2-FMA Taylor near zero and exp2f(-2*log2(e)*|z|) elsewhere. */
static __device__ __forceinline__ float softcap_fast_tanh(float z) {
    if (z != z) return z;
    const float az = fabsf(z);
    float t;
    if (az < 0.0625f) {
        const float z2 = z * z;
        t = az * fmaf(z2, fmaf(z2, 0.13333334f, -0.33333334f), 1.0f);
    } else {
#if __has_builtin(__builtin_amdgcn_exp2f)
        const float e = __builtin_amdgcn_exp2f(-2.8853900817779268f * az);
#else
        const float e = exp2f(-2.8853900817779268f * az);
#endif
        t = (1.0f - e) / (1.0f + e);
    }
    return copysignf(t, z);
}

template <typename T, class CH = GenUnchained>
__global__ __launch_bounds__(kThreads) void logit_softcap_kernel(
    const T* __restrict__ x, T* __restrict__ y, uint32_t n, float cap, float inv_cap,
    uint32_t x_ld, uint32_t y_ld) {
    if constexpr (CH::on) gen_chain_wait_vec();
    const uint32_t m = blockIdx.x;
    const T* __restrict__ xr = x + (size_t)m * x_ld;
    T* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads)
        st_act(yr + i, cap * softcap_fast_tanh(act_f32(xr[i]) * inv_cap));
    if constexpr (CH::on) gen_chain_done();
}

template <bool CONTIG, class CH = GenUnchained>
__global__ __launch_bounds__(kThreads) void logit_softcap_f32_vec4_kernel(
    const float4* x, float4* y, uint32_t M, uint32_t n4,
    uint32_t x_ld4, uint32_t y_ld4, float cap, float inv_cap) {
    if constexpr (CH::on) gen_chain_wait_vec();
    const size_t tid0 = (size_t)blockIdx.x * kThreads + (size_t)threadIdx.x;
    const size_t stride = (size_t)gridDim.x * kThreads;
    const size_t total = (size_t)M * (size_t)n4;
    for (size_t idx = tid0; idx < total; idx += stride) {
        const size_t o = CONTIG ? idx : ((idx / n4) * (size_t)x_ld4 + (idx % n4));
        const size_t d = CONTIG ? idx : ((idx / n4) * (size_t)y_ld4 + (idx % n4));
        const float4 v = x[o];
        y[d] = make_float4(cap * softcap_fast_tanh(v.x * inv_cap),
                           cap * softcap_fast_tanh(v.y * inv_cap),
                           cap * softcap_fast_tanh(v.z * inv_cap),
                           cap * softcap_fast_tanh(v.w * inv_cap));
    }
    if constexpr (CH::on) gen_chain_done();
}

/* Blocks per softcap row: eight elements a thread, at most 64 blocks. */
static uint32_t softcap_blocks_per_row(int n) {
    uint32_t b = (uint32_t)((n + kThreads * 8 - 1) / (kThreads * 8));
    return b < 1 ? 1 : (b > 64 ? 64 : b);
}

// ---------------------------------------------------------------------------- multimax
// ERNIE-5.5 piecewise polynomial logit activation evaluated in f32:
//   y = x + t0*ReLU(r0 - x) + t1*ReLU(x - r1) + t2*ReLU(r2 - x)^2 + t3*ReLU(x - r3)^2
// Safe when y aliases x (in-place).
static __device__ __forceinline__ float multimax_ld(const float* p, uint32_t i) { return p[i]; }
static __device__ __forceinline__ float multimax_ld(const uint16_t* p, uint32_t i) {
    return bf16_to_f32(p[i]);
}
static __device__ __forceinline__ void multimax_st(float* p, uint32_t i, float v) { p[i] = v; }
static __device__ __forceinline__ void multimax_st(uint16_t* p, uint32_t i, float v) {
    p[i] = f32_to_bf16(v);
}

template <class T, class CH = GenUnchained>
__global__ __launch_bounds__(kThreads) void multimax_kernel(
    const T* x, const void* __restrict__ r_ptr, uint32_t r_dt,
    const void* __restrict__ t_ptr, uint32_t t_dt,
    T* y, uint32_t n, uint32_t x_ld, uint32_t y_ld) {
    if (CH::on) gen_chain_wait_vec();
    auto ld4 = [](const void* p, uint32_t dt, int i) -> float {
        return dt == RAD_F32 ? ((const float*)p)[i] : bf16_to_f32(((const uint16_t*)p)[i]);
    };
    const float r0 = ld4(r_ptr, r_dt, 0), r1 = ld4(r_ptr, r_dt, 1);
    const float r2 = ld4(r_ptr, r_dt, 2), r3 = ld4(r_ptr, r_dt, 3);
    const float t0 = ld4(t_ptr, t_dt, 0), t1 = ld4(t_ptr, t_dt, 1);
    const float t2 = ld4(t_ptr, t_dt, 2), t3 = ld4(t_ptr, t_dt, 3);
    const uint32_t m = blockIdx.x;
    const T* xr = x + (size_t)m * x_ld;
    T* yr = y + (size_t)m * y_ld;
    for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads) {
        const float v = multimax_ld(xr, i);
        const float d0 = fmaxf(0.0f, r0 - v);
        const float d1 = fmaxf(0.0f, v - r1);
        const float d2 = fmaxf(0.0f, r2 - v);
        const float d3 = fmaxf(0.0f, v - r3);
        multimax_st(yr, i, v + t0 * d0 + t1 * d1 + t2 * d2 * d2 + t3 * d3 * d3);
    }
    if (CH::on) gen_chain_done();
}

// ---------------------------------------------------------------------------- scale
// ref_scale: y = x * s, s a [1] weight broadcast over every element (Gemma's per-layer scalar on
// the residual stream). Row-wise with a pitch like sigmoid. The scalar is loaded once per block;
// it is f32 or bf16 (the checkpoint's layer_scalar is bf16), selected by `s_dt`.
__global__ __launch_bounds__(kThreads) void scale_kernel(
    const uint16_t* __restrict__ x, const void* __restrict__ s, uint32_t s_dt,
    uint16_t* __restrict__ y, uint32_t n, uint32_t x_ld, uint32_t y_ld) {
    const uint32_t m = blockIdx.x;
    const float sv = (s_dt == RAD_F32) ? ((const float*)s)[0] : bf16_to_f32(((const uint16_t*)s)[0]);
    const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads)
        yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * sv);
}

// ---------------------------------------------------------------------------- silu_mul
// ref_silu_mul: y[.., i] = silu(gu[.., i]) * gu[.., n + i]. The gate is the first half, the order in
// which rad-convert fuses gate_proj and up_proj.
//
// A row is split over grid.y, kSiluPer elements per thread, so decode's few rows use more than a
// few workgroups. A thread's loads are unconditional (a column past the row reads the last element
// and its store is dropped), so all are in flight at once.
//
// r4dchain_silu_mul is the chained form (r4d_chain.h), taken up to a decode step's routed slots.
constexpr uint32_t kSiluPer = 4;
template <class CH = GenUnchained>
__global__ __launch_bounds__(kThreads) void silu_mul_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y, uint32_t n, uint32_t gu_ld,
    uint32_t y_ld) {
    if constexpr (CH::on) gen_chain_wait_vec();
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ gr = gu + (size_t)m * gu_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    const uint32_t i0 = blockIdx.y * (kSiluPer * kThreads) + threadIdx.x;
    uint16_t gv[kSiluPer], uv[kSiluPer];
#pragma unroll
    for (uint32_t u = 0; u < kSiluPer; ++u) {
        const uint32_t i = i0 + u * kThreads, ic = i < n ? i : n - 1u;
        gv[u] = gr[ic];
        uv[u] = gr[n + ic];
    }
#pragma unroll
    for (uint32_t u = 0; u < kSiluPer; ++u) {
        const uint32_t i = i0 + u * kThreads;
        const float g = bf16_to_f32(gv[u]);
        if (i < n) yr[i] = f32_to_bf16((g / (1.0f + expf(-g))) * bf16_to_f32(uv[u]));
    }
    if constexpr (CH::on) gen_chain_done();
}

// ---------------------------------------------------------------------------- gelu_mul
template <class CH = GenUnchained>
__global__ __launch_bounds__(kThreads) void gelu_mul_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y, uint32_t n, uint32_t gu_ld,
    uint32_t y_ld) {
    if constexpr (CH::on) gen_chain_wait_vec();
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ gr = gu + (size_t)m * gu_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) {
        const float g = bf16_to_f32(gr[i]);
        const float k0 = 0.7978845608028654f, k1 = 0.044715f;
        const float gelu = 0.5f * g * (1.0f + tanhf(k0 * (g + k1 * g * g * g)));
        yr[i] = f32_to_bf16(gelu * bf16_to_f32(gr[n + i]));
    }
    if constexpr (CH::on) gen_chain_done();
}


// ---------------------------------------------------------------------------- softmax2 / softmax
constexpr int softmax2_threads = 64;

__global__ void softmax2_f32(const float* x, float* y, int64_t rows,
                             int64_t x_pitch, int64_t y_pitch) {
    const int64_t r = (int64_t)blockIdx.x * softmax2_threads + threadIdx.x;
    if (r >= rows) return;
    const float a = x[r * x_pitch], b = x[r * x_pitch + 1];
    const float maximum = fmaxf(a, b);
    const float ea = expf(a - maximum), eb = expf(b - maximum);
    const float inv = 1.0f / (ea + eb);
    y[r * y_pitch] = ea * inv;
    y[r * y_pitch + 1] = eb * inv;
}

template <uint32_t NW>
__device__ __forceinline__ float block_max(float v, float* lds) {
    v = gen_wave_max32(v);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float m = -INFINITY;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) m = fmaxf(m, lds[w]);
    return m;
}

template <uint32_t THR>
__global__ __launch_bounds__(THR) void softmax_f32_kernel(
    const float* __restrict__ x, float* __restrict__ y, uint32_t n, uint32_t x_ld, uint32_t y_ld) {
    __shared__ float lds[THR / kWave];
    const uint32_t m = blockIdx.x;
    const float* __restrict__ xr = x + (size_t)m * x_ld;
    float* __restrict__ yr = y + (size_t)m * y_ld;
    float mx = -INFINITY;
    for (uint32_t i = threadIdx.x; i < n; i += THR) mx = fmaxf(mx, xr[i]);
    mx = block_max<THR / kWave>(mx, lds);
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += THR) {
        const float e = expf(xr[i] - mx);
        sum += e;
        yr[i] = e;
    }
    const float inv = 1.0f / block_sum<THR / kWave>(sum, lds);
    for (uint32_t i = threadIdx.x; i < n; i += THR) yr[i] *= inv;
}

// ---------------------------------------------------------------------------- general cast
__device__ __forceinline__ float cast_load(const void* p, size_t idx, uint32_t dt) {
    switch (dt) {
        case RAD_BF16: return bf16_to_f32(((const uint16_t*)p)[idx]);
        case RAD_F16:  return (float)((const __fp16*)p)[idx];
        case RAD_F32:  return ((const float*)p)[idx];
        case RAD_I32:  return (float)((const int32_t*)p)[idx];
        case RAD_I64:  return (float)((const int64_t*)p)[idx];
        case RAD_U8:   return (float)((const uint8_t*)p)[idx];
        case RAD_I8:   return (float)((const int8_t*)p)[idx];
        default:       return 0.0f;
    }
}
__device__ __forceinline__ void cast_store(void* p, size_t idx, uint32_t dt, float v) {
    switch (dt) {
        case RAD_BF16: ((uint16_t*)p)[idx] = f32_to_bf16(v); break;
        case RAD_F16:  ((__fp16*)p)[idx] = (__fp16)v; break;
        case RAD_F32:  ((float*)p)[idx] = v; break;
        case RAD_I32:  ((int32_t*)p)[idx] = (int32_t)v; break;
        case RAD_I64:  ((int64_t*)p)[idx] = (int64_t)v; break;
        case RAD_U8:   ((uint8_t*)p)[idx] = (uint8_t)v; break;
        case RAD_I8:   ((int8_t*)p)[idx] = (int8_t)v; break;
        default: break;
    }
}
__global__ __launch_bounds__(kThreads) void cast_generic_kernel(
    const void* __restrict__ x, void* __restrict__ y, uint32_t n, uint32_t x_ld, uint32_t y_ld,
    uint32_t from_dt, uint32_t to_dt) {
    const uint32_t m = blockIdx.x;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads)
        cast_store(y, (size_t)m * y_ld + i, to_dt, cast_load(x, (size_t)m * x_ld + i, from_dt));
}

// ---------------------------------------------------------------------------- iota / cu_repeat
__global__ __launch_bounds__(kThreads) void iota_kernel(int* __restrict__ y, int n, int start,
                                                        int step, int period) {
    const int i = blockIdx.x * (int)kThreads + threadIdx.x;
    if (i < n) y[i] = start + (period > 0 ? i % period : i) * step;
}

__global__ __launch_bounds__(kThreads) void cu_repeat_kernel(const int* __restrict__ len,
                                                             int* __restrict__ y, int n, int mult) {
    const int j = blockIdx.x * (int)kThreads + threadIdx.x;
    if (j < n) y[j] = j * len[0] * mult;
}

}  // namespace

// ================================================================================ entry points

template <uint32_t T> struct ThrTag { static constexpr uint32_t value = T; };

template <typename Fn>
static int dispatch_thr(int thr, Fn&& fn) {
    if (thr == 1024) return fn(ThrTag<1024>{});
    if (thr == 512)  return fn(ThrTag<512>{});
    return fn(ThrTag<256>{});
}

static inline int emit_rc(int rc) { return rc == RAD_OK ? 0 : -4; }

static int embed_lookup_bf16_emit(long tok, long wte, long x, int M, int n_embd, int n_vocab,
                                  int vocab_off, int x_ld, float mult, RadStream stream,
                                  bool chain = false) {
    if (!tok || !wte || !x) return -1;
    if (M <= 0 || n_embd <= 0 || n_vocab <= 0 || vocab_off < 0) return -2;
    if (!x_ld) x_ld = n_embd;
    const bool vec8 = (n_embd & 7) == 0 && (x_ld & 7) == 0 &&
                      gen_aligned((const void*)wte, 16) && gen_aligned((const void*)x, 16);
    const uint32_t gx = chain ? (uint32_t)M : gen_cliff_rows((uint32_t)M, 1u, kWaves);
    auto* kern = chain
        ? (vec8 ? embed_lookup_kernel<true, r4dchain> : embed_lookup_kernel<false, r4dchain>)
        : (vec8 ? embed_lookup_kernel<true, GenUnchained> : embed_lookup_kernel<false, GenUnchained>);
    return emit_rc(gen_emit(stream, kern, dim3(gx), dim3(kThreads), 0, (const int32_t*)tok,
                            (const uint16_t*)wte, (uint16_t*)x, (uint32_t)M, (uint32_t)n_embd,
                            (int32_t)n_vocab, (int32_t)vocab_off, (uint32_t)x_ld, mult));
}

static int embed_lookup_q_emit(const int32_t* tok, const void* wte, bool q, const void* sc,
                               bool sc_f32, bool sc_row, uint16_t* x, long long M, int n_embd,
                               int n_vocab, int vocab_off, long long x_ld, RadStream stream,
                               bool chain = false) {
    const bool quad = n_embd % 4 == 0 && x_ld % 4 == 0 && gen_aligned(x, 8) &&
                      gen_aligned(wte, q ? 4 : 8);
    const uint64_t threads = (uint64_t)M * (uint64_t)(quad ? n_embd / 4 : n_embd);
    const dim3 grid((uint32_t)((threads + kThreads - 1) / kThreads));
    auto* kern = chain
        ? (quad ? (q ? embed_lookup_q_kernel<4, true, r4dchain> : embed_lookup_q_kernel<4, false, r4dchain>)
                : (q ? embed_lookup_q_kernel<1, true, r4dchain> : embed_lookup_q_kernel<1, false, r4dchain>))
        : (quad ? (q ? embed_lookup_q_kernel<4, true, GenUnchained> : embed_lookup_q_kernel<4, false, GenUnchained>)
                : (q ? embed_lookup_q_kernel<1, true, GenUnchained> : embed_lookup_q_kernel<1, false, GenUnchained>));
    return emit_rc(gen_emit(stream, kern, grid, dim3(kThreads), 0, tok, wte, sc,
                            (uint32_t)(sc_f32 ? 1u : 0u), (uint32_t)(sc_row ? 1u : 0u), x,
                            (uint32_t)M, (uint32_t)n_embd, (int32_t)n_vocab, (int32_t)vocab_off,
                            (uint32_t)x_ld));
}

static int gather_rows_bf16_emit(long x, long idx, long y, int M, int n, int src_rows,
                                 int x_ld, int y_ld, RadStream stream, bool chain = false) {
    if (!x || !idx || !y) return -1;
    if (M <= 0 || n <= 0 || src_rows <= 0) return -2;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    return emit_rc(gen_emit(stream, chain ? gather_rows_kernel<r4dchain> : gather_rows_kernel<GenUnchained>,
                            dim3((uint32_t)M), dim3(kThreads), 0, (const uint16_t*)x,
                            (const int32_t*)idx, (uint16_t*)y, (uint32_t)n, (int32_t)src_rows,
                            (uint32_t)x_ld, (uint32_t)y_ld));
}

template <bool SCATTER>
static int rows_u8_emit(long a, long idx, long b, int M, int n, int other_rows,
                        int a_ld, int b_ld, RadStream stream) {
    if (!a || !idx || !b) return -1;
    if (M <= 0 || n <= 0 || other_rows <= 0) return -2;
    if (!a_ld) a_ld = n;
    if (!b_ld) b_ld = n;
    if ((n | a_ld | b_ld) & 3) return -2;
    auto* kern = SCATTER ? scatter_rows_u8_kernel : gather_rows_u8_kernel;
    return emit_rc(gen_emit(stream, kern, dim3((uint32_t)M), dim3(kThreads), 0,
                            (const uchar4*)a, (const int32_t*)idx, (uchar4*)b,
                            (uint32_t)(n / 4), (int32_t)other_rows,
                            (uint32_t)(a_ld / 4), (uint32_t)(b_ld / 4)));
}

constexpr uint32_t kShortNormMax = 256;
template <bool WF32>
__global__ __launch_bounds__(256) void rmsnorm_short_kernel(
    const uint16_t* __restrict__ x, const void* __restrict__ w, uint16_t* __restrict__ y,
    uint32_t n, float eps, float wadd, float mult, uint32_t x_ld, uint32_t y_ld, uint32_t M) {
    const uint32_t lane = threadIdx.x & (kWave - 1);
    const uint32_t m = blockIdx.x * (256u / kWave) + threadIdx.x / kWave;
    if (m >= M) return;
    const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    constexpr uint32_t NC = kShortNormMax / kWave;
    float v[NC];
    float ss = 0.0f;
#pragma unroll
    for (uint32_t c = 0; c < NC; ++c) {
        const uint32_t i = lane + c * kWave;
        v[c] = i < n ? bf16_to_f32(xr[i]) : 0.0f;
        if (c * kWave < n) {
            float q = 0.0f;
            q += v[c] * v[c];
            ss += gen_wave_sum32(q);
        }
    }
    const float s = rsqrtf(ss / (float)n + eps);
#pragma unroll
    for (uint32_t c = 0; c < NC; ++c) {
        const uint32_t i = lane + c * kWave;
        if (i >= n) continue;
        const float g = !w ? 1.0f : WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
        yr[i] = f32_to_bf16(v[c] * s * (g + wadd) * mult);
    }
}

static int rmsnorm_mult_launch(long x, long w, long y, int M, int n, float eps, float wadd,
                               float mult, int w_f32, int x_ld, int y_ld, long stream,
                               bool chain, bool rows_form = false) {
    if (!x || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    const int thr = gen_act_threads(M, n);
    const bool ch = chain && M <= 64;
    const RadStream st = (RadStream)(uintptr_t)stream;
    if (rows_form && n <= (int)kShortNormMax && M >= 1024 && !ch) {
        const dim3 grid(gen_cliff_rows(((uint32_t)M + 7u) / 8u, 1, 8));
        auto* kern = w_f32 ? rmsnorm_short_kernel<true> : rmsnorm_short_kernel<false>;
        return emit_rc(gen_emit(st, kern, grid, dim3(256), 0, (const uint16_t*)x, (const void*)w,
                                (uint16_t*)y, (uint32_t)n, eps, wadd, mult, (uint32_t)x_ld,
                                (uint32_t)y_ld, (uint32_t)M));
    }
    return emit_rc(dispatch_thr(thr, [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        auto* kern = w_f32 ? (ch ? rmsnorm_kernel<true, T, r4dchain> : rmsnorm_kernel<true, T, GenUnchained>)
                           : (ch ? rmsnorm_kernel<false, T, r4dchain> : rmsnorm_kernel<false, T, GenUnchained>);
        return gen_emit(st, kern, dim3(gen_cliff_rows((uint32_t)M, 1, T / kWave)), dim3(T), 0,
                        (const uint16_t*)x, (const void*)w, (uint16_t*)y, (uint32_t)n, eps, wadd,
                        mult, (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)M);
    }));
}

static int rmsnorm_p_bf16_emit(long x, long y, int M, int n, float eps,
                               int x_ld, int y_ld, long stream, bool chain) {
    if (!x || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    return emit_rc(gen_emit((RadStream)(uintptr_t)stream,
                            chain ? rmsnorm_p_kernel<r4dchain> : rmsnorm_p_kernel<GenUnchained>,
                            dim3(gen_cliff_rows((uint32_t)M, 1, kThreads / kWave)), dim3(kThreads),
                            0, (const uint16_t*)x, (uint16_t*)y, (uint32_t)n, eps, (uint32_t)x_ld,
                            (uint32_t)y_ld, (uint32_t)M));
}

extern "C" int gen_rmsnorm_p_bf16(long x, long y, int M, int n, float eps,
                                  int x_ld, int y_ld, long stream) {
    return rmsnorm_p_bf16_emit(x, y, M, n, eps, x_ld, y_ld, stream, false);
}

template <typename TB = uint16_t>
static int binary_bf16_emit(long a, long b, long y, int M, int n, int op, int a_ld, int b_ld,
                            int y_ld, long stream, bool chain) {
    if (!a || !b || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!a_ld) a_ld = n;
    if (!y_ld) y_ld = n;
    const uint32_t b_step = b_ld < 0 ? 0u : 1u;
    if (b_ld < 0) b_ld = 0;
    if constexpr (std::is_same_v<TB, uint16_t>) {
        if (b_step == 1u && (n % 8) == 0 && (a_ld % 8) == 0 && (b_ld == 0 || (b_ld % 8) == 0) &&
            (y_ld % 8) == 0 && (((uintptr_t)a | (uintptr_t)b | (uintptr_t)y) & 15u) == 0u) {
            const uint32_t ng8 = (uint32_t)(n / 8);
            const uint32_t gy_raw = (ng8 + kBinVecThreads - 1u) / kBinVecThreads;
            const uint32_t gy = gy_raw < 1u ? 1u : (gy_raw > 64u ? 64u : gy_raw);
            const uint32_t gx = (uint32_t)M > 65535u ? 65535u : (uint32_t)M;
            return emit_rc(gen_emit((RadStream)(uintptr_t)stream,
                                    chain ? binary_bf16_vec8_kernel<r4dchain>
                                          : binary_bf16_vec8_kernel<GenUnchained>,
                                    dim3(gx, gy), dim3(kBinVecThreads), 0, (const uint16_t*)a,
                                    (const uint16_t*)b, (uint16_t*)y, (uint32_t)M, ng8,
                                    (uint32_t)a_ld, (uint32_t)b_ld, (uint32_t)y_ld, op));
        }
    }
    return emit_rc(gen_emit((RadStream)(uintptr_t)stream,
                            chain ? binary_kernel<r4dchain, TB> : binary_kernel<GenUnchained, TB>,
                            dim3((uint32_t)M), dim3(kThreads), 0, (const uint16_t*)a,
                            (const TB*)b, (uint16_t*)y, (uint32_t)n, (uint32_t)a_ld,
                            (uint32_t)b_ld, (uint32_t)y_ld, op, b_step, 1.0f));
}

extern "C" int gen_binary_bf16(long a, long b, long y, int M, int n, int op,
                               int a_ld, int b_ld, int y_ld, long stream) {
    return binary_bf16_emit<uint16_t>(a, b, y, M, n, op, a_ld, b_ld, y_ld, stream, false);
}

template <typename TY = uint16_t>
static int sigmoid_emit(long x, long y, int M, int n, int x_ld, int y_ld, long stream, bool chain) {
    if (!x || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    return emit_rc(gen_emit((RadStream)(uintptr_t)stream,
                            chain ? sigmoid_kernel<r4dchain, TY> : sigmoid_kernel<GenUnchained, TY>,
                            dim3((uint32_t)M), dim3(kThreads), 0, (const uint16_t*)x,
                            (TY*)y, (uint32_t)n, (uint32_t)x_ld, (uint32_t)y_ld));
}

template<typename T>
__global__ __launch_bounds__(kThreads) void fill_kernel(T* __restrict__ y, uint32_t n,
                                                        uint32_t y_ld, T v) {
    T* __restrict__ yr = y + (size_t)blockIdx.x * y_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) yr[i] = v;
}

static inline uint16_t f32_to_bf16_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

template <typename T>
static int fill_emit(long y, int M, int n, int y_ld, T bits, long stream) {
    if (!y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!y_ld) y_ld = n;
    return emit_rc(gen_emit((RadStream)(uintptr_t)stream, fill_kernel<T>, dim3((uint32_t)M),
                            dim3(kThreads), 0, (T*)y, (uint32_t)n, (uint32_t)y_ld, bits));
}

extern "C" int gen_fill_bf16(long y, int M, int n, int y_ld, float value, long stream) {
    return fill_emit<uint16_t>(y, M, n, y_ld, f32_to_bf16_host(value), stream);
}

extern "C" int gen_fill_f32(long y, int M, int n, int y_ld, float value, long stream) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof bits);
    return fill_emit<uint32_t>(y, M, n, y_ld, bits, stream);
}

extern "C" int gen_fill_i32(long y, int M, int n, int y_ld, float value, long stream) {
    int32_t iv = 0;
    if (value == value) {
        const float r = std::nearbyintf(value);
        iv = r >= 2147483648.0f ? INT32_MAX : (r < -2147483648.0f ? INT32_MIN : (int32_t)r);
    }
    uint32_t bits;
    std::memcpy(&bits, &iv, sizeof bits);
    return fill_emit<uint32_t>(y, M, n, y_ld, bits, stream);
}

template <typename T>
static int logit_softcap_emit(long x, long y, int M, int n, float cap, int x_ld, int y_ld,
                              long stream, bool chain) {
    if (!x || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!(cap > 0.0f)) return -3;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    const float inv_cap = 1.0f / cap;
    if constexpr (sizeof(T) == sizeof(float)) {
        if ((n & 3) == 0 && (x_ld & 3) == 0 && (y_ld & 3) == 0 &&
            (((uintptr_t)x | (uintptr_t)y) & 15u) == 0) {
            const uint32_t n4 = (uint32_t)(n >> 2);
            const size_t total = (size_t)M * (size_t)n4;
            uint32_t blks = (uint32_t)((total + (size_t)kThreads * 4u - 1u) / ((size_t)kThreads * 4u));
            if (blks < 1u) blks = 1u;
            if (blks > 64u) blks = 64u;
            const bool contig = (x_ld == n && y_ld == n);
            if (contig) {
                auto* kern = chain ? logit_softcap_f32_vec4_kernel<true, r4dchain>
                                   : logit_softcap_f32_vec4_kernel<true, GenUnchained>;
                return emit_rc(gen_emit((RadStream)(uintptr_t)stream, kern, dim3(blks),
                                        dim3(kThreads), 0, (const float4*)x, (float4*)y,
                                        (uint32_t)M, n4, (uint32_t)(x_ld >> 2),
                                        (uint32_t)(y_ld >> 2), cap, inv_cap));
            }
            auto* kern = chain ? logit_softcap_f32_vec4_kernel<false, r4dchain>
                               : logit_softcap_f32_vec4_kernel<false, GenUnchained>;
            return emit_rc(gen_emit((RadStream)(uintptr_t)stream, kern, dim3(blks),
                                    dim3(kThreads), 0, (const float4*)x, (float4*)y,
                                    (uint32_t)M, n4, (uint32_t)(x_ld >> 2),
                                    (uint32_t)(y_ld >> 2), cap, inv_cap));
        }
    }
    auto* kern = chain ? logit_softcap_kernel<T, r4dchain> : logit_softcap_kernel<T, GenUnchained>;
    return emit_rc(gen_emit((RadStream)(uintptr_t)stream, kern,
                            dim3((uint32_t)M, softcap_blocks_per_row(n)), dim3(kThreads), 0,
                            (const T*)x, (T*)y, (uint32_t)n, cap, inv_cap, (uint32_t)x_ld,
                            (uint32_t)y_ld));
}

extern "C" int gen_scale_bf16(long x, long s, uint32_t s_dt, long y, int M, int n,
                              int x_ld, int y_ld, long stream) {
    if (!x || !s || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (s_dt != RAD_F32 && s_dt != RAD_BF16) return -3;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    return emit_rc(gen_emit((RadStream)(uintptr_t)stream, scale_kernel, dim3((uint32_t)M),
                            dim3(kThreads), 0, (const uint16_t*)x, (const void*)s, s_dt,
                            (uint16_t*)y, (uint32_t)n, (uint32_t)x_ld, (uint32_t)y_ld));
}

static int silu_mul_emit(long gu, long y, int M, int n, int gu_ld, int y_ld, long stream,
                         bool chain) {
    if (!gu || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!gu_ld) gu_ld = 2 * n;
    if (!y_ld) y_ld = n;
    const uint32_t chunks = ((uint32_t)n + kSiluPer * kThreads - 1u) / (kSiluPer * kThreads);
    return emit_rc(gen_emit((RadStream)(uintptr_t)stream,
                            chain ? silu_mul_kernel<r4dchain> : silu_mul_kernel<GenUnchained>,
                            dim3((uint32_t)M, chunks), dim3(kThreads), 0, (const uint16_t*)gu,
                            (uint16_t*)y, (uint32_t)n, (uint32_t)gu_ld, (uint32_t)y_ld));
}

static int gelu_mul_emit(long gu, long y, int M, int n, int gu_ld, int y_ld, long stream,
                         bool chain) {
    if (!gu || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!gu_ld) gu_ld = 2 * n;
    if (!y_ld) y_ld = n;
    return emit_rc(gen_emit((RadStream)(uintptr_t)stream,
                            chain ? gelu_mul_kernel<r4dchain> : gelu_mul_kernel<GenUnchained>,
                            dim3((uint32_t)M), dim3(kThreads), 0, (const uint16_t*)gu,
                            (uint16_t*)y, (uint32_t)n, (uint32_t)gu_ld, (uint32_t)y_ld));
}

// The single launch of rope_kernel. `n_rope_heads` is n_head + n_head_kv (the Q and K heads of a
// fused projection) or just one buffer's heads when q and k are separate tensors. `yarn` with
// factor 0 is the plain rotary (the YaRN blend returns the frequency unchanged and no magnitude is
// applied), and so is `l3` with factor 0 (Llama 3's scaling, after YaRN's, which no caller combines
// with it). `den` is the ladder width (`rot` for `rotary`, `head_dim` for `head`). `mode` 2 is
// mrope, 3 imrope, 4 axial, `sec[0..n_sec)` the sections and `plane` the component pitch of `pos`;
// plane 0 is the one-component rotary.

/* bf16 is the activation width these kernels read; f32 rows are copied as bytes. */
static inline int dt_bf16(const RadTensor* t) {
    return (t && t->dtype == RAD_BF16) ? RAD_OK : RAD_E_DTYPE;
}
static inline int dt_i32(const RadTensor* t) {
    return (t && (t->dtype == RAD_I32 || t->dtype == RAD_U32)) ? RAD_OK : RAD_E_DTYPE;
}

static inline int dt_f32(const RadTensor* t) {
    return (t && t->dtype == RAD_F32) ? RAD_OK : RAD_E_DTYPE;
}

/* Opaque bytes: KV tier traffic, whose contents are whatever the attention kernel wrote. */
static inline int dt_u8(const RadTensor* t) {
    return (t && (t->dtype == RAD_U8 || t->dtype == RAD_I8)) ? RAD_OK : RAD_E_DTYPE;
}

#define GEN_NEED(x) do { const int _s = (x); if (_s != RAD_OK) return GEN_NO(_s); } while (0)

static int rad_embed_geom(const RadArgs* a, const RadTensor* tok, const RadTensor* wte,
                          const RadTensor* x, long long* M_out, long long* ne_out,
                          long long* nv_out, long long* voff_out, long long* x_ld_out) {
    if (!gen_contig(tok) || !gen_contig(wte)) return RAD_E_STRIDE;
    const long long ne = gen_geti_or(a, "n_embd", gen_dim(wte, (int)wte->rank - 1));
    const long long nv = gen_geti_or(a, "n_vocab", gen_dim(wte, (int)wte->rank - 2));
    const long long vo = gen_geti_or(a, "vocab_offset", 0);
    if (ne <= 0 || nv <= 0 || vo < 0 || gen_numel(wte) < nv * ne) return RAD_E_SHAPE;
    long long M = 0;
    const long long x_ld = gen_rows_pitch(x, ne, &M);
    if (x_ld < 0) return RAD_E_STRIDE;
    if (M <= 0 || gen_numel(tok) < M) return RAD_E_SHAPE;
    *M_out = M; *ne_out = ne; *nv_out = nv; *voff_out = vo; *x_ld_out = x_ld;
    return RAD_OK;
}

static int rad_idx_rows(const RadArgs* a, const RadTensor* idx, const RadTensor* m_t,
                        const RadTensor* o_t, long long* M_out, long long* other_out,
                        long long* n_out, long long* m_ld_out, long long* o_ld_out) {
    if (!gen_contig(idx)) return RAD_E_STRIDE;
    const long long n = gen_geti_or(a, "n", gen_dim(m_t, (int)m_t->rank - 1));
    if (n <= 0) return RAD_E_SHAPE;
    long long M = 0, other = 0;
    const long long m_ld = gen_rows_pitch(m_t, n, &M);
    const long long o_ld = gen_rows_pitch(o_t, n, &other);
    if (m_ld < 0 || o_ld < 0) return RAD_E_STRIDE;
    if (M <= 0 || other <= 0 || gen_numel(idx) < M) return RAD_E_SHAPE;
    *M_out = M; *other_out = other; *n_out = n; *m_ld_out = m_ld; *o_ld_out = o_ld;
    return RAD_OK;
}

static int rad_xy_rows(const RadArgs* a, const RadTensor* x, const RadTensor* y,
                       const RadTensor* ref_t, bool m_from_x, long long* M_out, long long* n_out,
                       long long* x_ld_out, long long* y_ld_out) {
    const long long n = gen_geti_or(a, "n", gen_dim(ref_t, (int)ref_t->rank - 1));
    if (n <= 0) return RAD_E_SHAPE;
    long long Mx = 0, My = 0;
    const long long x_ld = gen_rows_pitch(x, n, &Mx);
    const long long y_ld = gen_rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0) return RAD_E_STRIDE;
    const long long M = m_from_x ? Mx : My;
    const long long other = m_from_x ? My : Mx;
    if (M <= 0 || other < M) return RAD_E_SHAPE;
    *M_out = M; *n_out = n; *x_ld_out = x_ld; *y_ld_out = y_ld;
    return RAD_OK;
}

static int rad_gu_rows(const RadArgs* a, const RadTensor* gu, const RadTensor* y,
                       long long* M_out, long long* n_out, long long* gu_ld_out,
                       long long* y_ld_out) {
    const long long n = gen_geti_or(a, "n", gen_dim(y, (int)y->rank - 1));
    if (n <= 0) return RAD_E_SHAPE;
    long long M = 0, Mg = 0;
    const long long y_ld = gen_rows_pitch(y, n, &M);
    const long long gu_ld = gen_rows_pitch(gu, 2 * n, &Mg);
    if (y_ld < 0 || gu_ld < 0) return RAD_E_STRIDE;
    if (M <= 0 || Mg < M) return RAD_E_SHAPE;
    *M_out = M; *n_out = n; *gu_ld_out = gu_ld; *y_ld_out = y_ld;
    return RAD_OK;
}

/* ------------------------------------------------------------------ embed_lookup */
enum { EL_TOK = 0, EL_WTE, EL_X };
enum { ELQ_TOK = 0, ELQ_WTE, ELQ_SCALE, ELQ_X };

extern "C" int gen_rad_embed_lookup(const RadArgs* a, RadStream stream) {
    const RadTensor* tok = gen_opt(a, EL_TOK), *wte = gen_opt(a, EL_WTE), *x = gen_opt(a, EL_X);
    if (!tok || !wte || !x) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_i32(tok)); GEN_NEED(dt_bf16(wte)); GEN_NEED(dt_bf16(x));
    long long M, n_embd, n_vocab, voff, x_ld;
    GEN_NEED(rad_embed_geom(a, tok, wte, x, &M, &n_embd, &n_vocab, &voff, &x_ld));
    const float mult = (float)gen_getf(a, "mult", 1.0);
    const bool ch = gen_geti_or(a, "chain", 0) != 0 && M <= 48;
    return embed_lookup_bf16_emit(gen_addr(tok), gen_addr(wte), gen_addr(x), (int)M, (int)n_embd,
                                  (int)n_vocab, (int)voff, (int)x_ld, mult, stream, ch) == 0
               ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int gen_rad_embed_lookup_q(const RadArgs* a, RadStream stream) {
    const RadTensor* tok = gen_opt(a, ELQ_TOK), *wte = gen_opt(a, ELQ_WTE);
    const RadTensor* sc  = gen_opt(a, ELQ_SCALE), *x = gen_opt(a, ELQ_X);
    if (!tok || !wte || !x) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_i32(tok)); GEN_NEED(dt_bf16(x));
    const bool q = wte->dtype == RAD_F8E4M3;
    if (!q && wte->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    if (sc && sc->dtype != RAD_BF16 && sc->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    if (sc && gen_numel(sc) < 1) return GEN_NO(RAD_E_SHAPE);
    long long M, n_embd, n_vocab, voff, x_ld;
    GEN_NEED(rad_embed_geom(a, tok, wte, x, &M, &n_embd, &n_vocab, &voff, &x_ld));
    const bool sc_row = sc && n_vocab > 1 && gen_numel(sc) == n_vocab;
    if (sc && gen_numel(sc) > 1 && !sc_row) return GEN_NO(RAD_E_SHAPE);
    if (sc_row && !gen_contig(sc)) return GEN_NO(RAD_E_STRIDE);
    const bool ch = gen_geti_or(a, "chain", 0) != 0 && M <= 1024;
    return embed_lookup_q_emit((const int32_t*)gen_addr(tok), (const void*)gen_addr(wte), q,
                               sc ? (const void*)gen_addr(sc) : nullptr,
                               sc && sc->dtype == RAD_F32, sc_row, (uint16_t*)gen_addr(x), M,
                               (int)n_embd, (int)n_vocab, (int)voff, x_ld, stream, ch) == 0
               ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ gather_rows / scatter_rows */
enum { GR_X = 0, GR_IDX, GR_Y };
enum { SR_V = 0, SR_IDX, SR_X };

extern "C" int gen_rad_gather_rows(const RadArgs* a, RadStream stream) {
    const RadTensor* x = gen_opt(a, GR_X), *idx = gen_opt(a, GR_IDX), *y = gen_opt(a, GR_Y);
    if (!x || !idx || !y) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_bf16(x)); GEN_NEED(dt_i32(idx)); GEN_NEED(dt_bf16(y));
    long long M, src, n, y_ld, x_ld;
    GEN_NEED(rad_idx_rows(a, idx, y, x, &M, &src, &n, &y_ld, &x_ld));
    const bool ch = gen_geti_or(a, "chain", 0) != 0 && M <= 64;
    return gather_rows_bf16_emit(gen_addr(x), gen_addr(idx), gen_addr(y), (int)M, (int)n, (int)src,
                                 (int)x_ld, (int)y_ld, stream, ch) == 0 ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int gen_rad_gather_rows_u8(const RadArgs* a, RadStream stream) {
    const RadTensor* x = gen_opt(a, GR_X), *idx = gen_opt(a, GR_IDX), *y = gen_opt(a, GR_Y);
    if (!x || !idx || !y) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_u8(x)); GEN_NEED(dt_i32(idx)); GEN_NEED(dt_u8(y));
    long long M, src, n, y_ld, x_ld;
    GEN_NEED(rad_idx_rows(a, idx, y, x, &M, &src, &n, &y_ld, &x_ld));
    return rows_u8_emit<false>(gen_addr(x), gen_addr(idx), gen_addr(y), (int)M, (int)n, (int)src,
                               (int)x_ld, (int)y_ld, stream) == 0 ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int gen_rad_gather_rows_f32(const RadArgs* a, RadStream stream) {
    const RadTensor* x = gen_opt(a, GR_X), *idx = gen_opt(a, GR_IDX), *y = gen_opt(a, GR_Y);
    if (!x || !idx || !y) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_f32(x)); GEN_NEED(dt_i32(idx)); GEN_NEED(dt_f32(y));
    long long M, src, n, y_ld, x_ld;
    GEN_NEED(rad_idx_rows(a, idx, y, x, &M, &src, &n, &y_ld, &x_ld));
    return rows_u8_emit<false>(gen_addr(x), gen_addr(idx), gen_addr(y), (int)M, (int)(4 * n),
                               (int)src, (int)(4 * x_ld), (int)(4 * y_ld), stream) == 0
               ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int gen_rad_scatter_rows_u8(const RadArgs* a, RadStream stream) {
    const RadTensor* v = gen_opt(a, SR_V), *idx = gen_opt(a, SR_IDX), *x = gen_opt(a, SR_X);
    if (!v || !idx || !x) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_u8(v)); GEN_NEED(dt_i32(idx)); GEN_NEED(dt_u8(x));
    long long M, dst, n, v_ld, x_ld;
    GEN_NEED(rad_idx_rows(a, idx, v, x, &M, &dst, &n, &v_ld, &x_ld));
    return rows_u8_emit<true>(gen_addr(v), gen_addr(idx), gen_addr(x), (int)M, (int)n, (int)dst,
                              (int)v_ld, (int)x_ld, stream) == 0 ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int gen_rad_scatter_rows_bf16(const RadArgs* a, RadStream stream) {
    const RadTensor* v = gen_opt(a, SR_V), *idx = gen_opt(a, SR_IDX), *x = gen_opt(a, SR_X);
    if (!v || !idx || !x) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_bf16(v)); GEN_NEED(dt_i32(idx)); GEN_NEED(dt_bf16(x));
    long long M, dst, n, v_ld, x_ld;
    GEN_NEED(rad_idx_rows(a, idx, v, x, &M, &dst, &n, &v_ld, &x_ld));
    return rows_u8_emit<true>(gen_addr(v), gen_addr(idx), gen_addr(x), (int)M, (int)(2 * n),
                              (int)dst, (int)(2 * v_ld), (int)(2 * x_ld), stream) == 0
               ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int gen_rad_softmax2(const RadArgs* a, RadStream stream) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const auto& x = a->t[0], &y = a->t[1];
    if (x.dtype != RAD_F32 || y.dtype != RAD_F32) return RAD_E_DTYPE;
    const int64_t rows = y.shape[0];
    if (rad_args_geti_or(a, "n", 0) != 2 || x.rank != 2 || y.rank != 2 ||
        x.shape[1] != 2 || y.shape[1] != 2 || x.shape[0] != rows ||
        rows <= 0 || rows > INT32_MAX) return RAD_E_SHAPE;
    if (x.stride[1] != 1 || y.stride[1] != 1 || x.stride[0] < 2 || y.stride[0] < 2 ||
        x.stride[0] > INT64_MAX / rows || y.stride[0] > INT64_MAX / rows) return RAD_E_STRIDE;
    return gen_emit(stream, softmax2_f32, dim3((rows + softmax2_threads - 1) / softmax2_threads),
                    dim3(softmax2_threads), 0, (const float*)x.data, (float*)y.data, rows,
                    x.stride[0], y.stride[0]);
}

extern "C" int gen_rad_softmax(const RadArgs* a, RadStream s) {
    const RadTensor* x = gen_opt(a, 0), *y = gen_opt(a, 1);
    if (!x || !y) return GEN_NO(RAD_E_INVAL);
    if (x->dtype != RAD_F32 || y->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", gen_numel(y));
    if (n <= 0) return GEN_NO(RAD_E_SHAPE);
    long long M = 0, Mx = 0;
    const long long y_ld = gen_rows_pitch(y, n, &M), x_ld = gen_rows_pitch(x, n, &Mx);
    if (y_ld < 0 || x_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (M <= 0 || Mx < M) return GEN_NO(RAD_E_SHAPE);
    return dispatch_thr(gen_act_threads((int)M, (int)n), [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        return gen_emit(s, softmax_f32_kernel<T>, dim3((uint32_t)M), dim3(T), 0,
                        (const float*)gen_p(x), (float*)gen_wp(y), (uint32_t)n, (uint32_t)x_ld,
                        (uint32_t)y_ld);
    });
}

/* ------------------------------------------------------------------ cast */
enum { CS_X = 0, CS_Y };

static inline bool cast_dt_ok(uint32_t dt) {
    return dt == RAD_BF16 || dt == RAD_F16 || dt == RAD_F32 || dt == RAD_I32 ||
           dt == RAD_I64 || dt == RAD_U8 || dt == RAD_I8;
}

extern "C" int gen_rad_cast(const RadArgs* a, RadStream s) {
    const RadTensor* x = gen_opt(a, CS_X), *y = gen_opt(a, CS_Y);
    if (!x || !y) return GEN_NO(RAD_E_INVAL);
    if (!cast_dt_ok(x->dtype) || !cast_dt_ok(y->dtype)) return GEN_NO(RAD_E_DTYPE);
    long long n = gen_geti_or(a, "n", gen_dim(y, (int)y->rank - 1));
    if (n <= 0) return GEN_NO(RAD_E_SHAPE);
    long long M = 0, Mx = 0;
    long long y_ld = gen_rows_pitch(y, n, &M);
    long long x_ld = gen_rows_pitch(x, n, &Mx);
    if (y_ld < 0 || x_ld < 0) {
        /* A row of n that is not one run of memory: heads side by side inside a wider head
         * ([T, H, nope + rope] written per part, Hy4-flash's non-absorbed query). Copy the inner
         * rows instead, the last axis of the strided side, when both sides collapse to one pitch
         * at that width. */
        const RadTensor* t = y_ld < 0 ? y : x;
        const long long w = (t->rank >= 1 && t->rank <= RAD_MAX_RANK) ? t->shape[t->rank - 1] : 0;
        if (w <= 0 || n % w) return GEN_NO(RAD_E_STRIDE);
        auto inner = [&](const RadTensor* u, long long* rows) -> long long {
            if (!u || u->rank < 1 || u->rank > RAD_MAX_RANK) return -1;
            const long long nel = gen_numel(u);
            if (nel <= 0 || nel % w) return -1;
            *rows = nel / w;
            if (gen_contig(u)) return w;
            if (u->rank < 2 || u->shape[u->rank - 1] != w || u->stride[u->rank - 1] != 1) return -1;
            const long long pitch = u->stride[u->rank - 2];
            if (pitch < w) return -1;
            long long acc = pitch;
            for (int i = (int)u->rank - 3; i >= 0; --i) {
                if (u->shape[i + 1] <= 0) return -1;
                acc *= u->shape[i + 1];
                if (u->stride[i] < 0) return -1;
                if (u->shape[i] != 1 && u->stride[i] != acc) return -1;
            }
            return pitch;
        };
        y_ld = inner(y, &M);
        x_ld = inner(x, &Mx);
        if (y_ld < 0 || x_ld < 0) return GEN_NO(RAD_E_STRIDE);
        n = w;
    }
    if (M <= 0 || Mx < M) return GEN_NO(RAD_E_SHAPE);
    if (x->dtype == y->dtype && (x->dtype == RAD_BF16 || x->dtype == RAD_F32 || x->dtype == RAD_I32)) {
        const size_t es = x->dtype == RAD_BF16 ? 2u : 4u;
        return hipMemcpy2DAsync(gen_wp(y), (size_t)y_ld * es, gen_p(x), (size_t)x_ld * es,
                                (size_t)n * es, (size_t)M, hipMemcpyDeviceToDevice,
                                (hipStream_t)s) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    return gen_emit(s, cast_generic_kernel, dim3((uint32_t)M), dim3(kThreads), 0,
                    gen_p(x), gen_wp(y), (uint32_t)n, (uint32_t)x_ld, (uint32_t)y_ld,
                    x->dtype, y->dtype);
}

/* ------------------------------------------------------------------ rmsnorm */
enum { RN_X = 0, RN_W, RN_Y };

// An f32 residual's norm (a decoder that keeps its stream in f32), chained as the bf16 form is.
static int rmsnorm_x_f32(const float* x, const void* w, uint16_t* y, int M, int n, float eps,
                         float wadd, float mult, int w_f32, int x_ld, int y_ld, RadStream stream,
                         bool chain) {
    const bool ch = chain && M <= 64;
    return dispatch_thr(gen_act_threads(M, n), [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        auto* kern = w_f32 ? (ch ? rmsnorm_kernel<true, T, r4dchain, float>
                                 : rmsnorm_kernel<true, T, GenUnchained, float>)
                           : (ch ? rmsnorm_kernel<false, T, r4dchain, float>
                                 : rmsnorm_kernel<false, T, GenUnchained, float>);
        return gen_emit(stream, kern, dim3((uint32_t)M), dim3(T), 0, x, w, y, (uint32_t)n, eps,
                        wadd, mult, (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)M);
    });
}

static int rmsnorm_emit(const RadArgs* a, RadStream s, bool rows_form) {
    const RadTensor* x = gen_opt(a, RN_X), *w = gen_opt(a, RN_W), *y = gen_opt(a, RN_Y);
    if (!x || !y) return GEN_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 && x->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    GEN_NEED(dt_bf16(y));
    const bool x_f32 = x->dtype == RAD_F32;
    if (!w) {
        if (x_f32) return GEN_NO(RAD_E_DTYPE);
        if (gen_getf(a, "wadd", 0.0) != 0.0) return GEN_NO(RAD_E_INVAL);
        long long M, n, x_ld, y_ld;
        GEN_NEED(rad_xy_rows(a, x, y, y, true, &M, &n, &x_ld, &y_ld));
        return rmsnorm_mult_launch(gen_addr(x), 0, gen_addr(y), (int)M, (int)n,
                                   (float)gen_getf(a, "eps", 1e-6), 0.0f,
                                   (float)gen_getf(a, "mult", 1.0), 0, (int)x_ld, (int)y_ld,
                                   (long)(uintptr_t)s, gen_geti_or(a, "chain", 0) != 0) == 0
                   ? RAD_OK : RAD_E_DEVICE;
    }
    if (!gen_contig(w)) return GEN_NO(RAD_E_STRIDE);
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    const int w_f32 = w->dtype == RAD_F32;
    long long M, n, x_ld, y_ld;
    GEN_NEED(rad_xy_rows(a, x, y, w, true, &M, &n, &x_ld, &y_ld));
    if (gen_numel(w) < n) return GEN_NO(RAD_E_SHAPE);
    const float eps  = (float)gen_getf(a, "eps", 1e-6);
    const float wadd = (float)gen_getf(a, "wadd", 0.0);
    const float mult = (float)gen_getf(a, "mult", 1.0);
    if (x_f32)
        return rmsnorm_x_f32((const float*)x->data, w->data, (uint16_t*)y->data, (int)M, (int)n,
                             eps, wadd, mult, w_f32, (int)x_ld, (int)y_ld, s,
                             gen_geti_or(a, "chain", 0) != 0);
    return rmsnorm_mult_launch(gen_addr(x), gen_addr(w), gen_addr(y), (int)M, (int)n, eps, wadd,
                               mult, w_f32, (int)x_ld, (int)y_ld, (long)(uintptr_t)s,
                               gen_geti_or(a, "chain", 0) != 0, rows_form) == 0
               ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int gen_rad_rmsnorm(const RadArgs* a, RadStream s) { return rmsnorm_emit(a, s, false); }
extern "C" int gen_rad_rmsnorm_rows(const RadArgs* a, RadStream s) { return rmsnorm_emit(a, s, true); }

/* ------------------------------------------------------------------ add_rmsnorm */
enum { AN_X = 0, AN_A, AN_W, AN_Y };

extern "C" int gen_rad_add_rmsnorm(const RadArgs* a, RadStream s) {
    const RadTensor* x = gen_opt(a, AN_X), *ad = gen_opt(a, AN_A);
    const RadTensor* w = gen_opt(a, AN_W), *y  = gen_opt(a, AN_Y);
    if (!x || !ad || !w || !y) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_bf16(x)); GEN_NEED(dt_bf16(ad)); GEN_NEED(dt_bf16(y));
    if (!gen_contig(w)) return GEN_NO(RAD_E_STRIDE);
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    const bool w_f32 = w->dtype == RAD_F32;
    const long long n = gen_geti_or(a, "n", gen_dim(w, (int)w->rank - 1));
    if (n <= 0 || gen_numel(w) < n) return GEN_NO(RAD_E_SHAPE);
    long long M = 0, Ma = 0, My = 0;
    const long long x_ld = gen_rows_pitch(x, n, &M);
    const long long a_ld = gen_rows_pitch(ad, n, &Ma);
    const long long y_ld = gen_rows_pitch(y, n, &My);
    if (x_ld < 0 || a_ld < 0 || y_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (M <= 0 || Ma < M || My < M) return GEN_NO(RAD_E_SHAPE);
    const float eps  = (float)gen_getf(a, "eps", 1e-6);
    const float wadd = (float)gen_getf(a, "wadd", 0.0);
    const float mult = (float)gen_getf(a, "mult", 1.0);
    const bool ch = gen_geti_or(a, "chain", 0) != 0 && M <= 48;
    return dispatch_thr(gen_act_threads((int)M, (int)n), [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        auto* kern = w_f32 ? (ch ? add_rmsnorm_kernel<true, T, r4dchain> : add_rmsnorm_kernel<true, T, GenUnchained>)
                           : (ch ? add_rmsnorm_kernel<false, T, r4dchain> : add_rmsnorm_kernel<false, T, GenUnchained>);
        return gen_emit(s, kern, dim3(gen_cliff_rows((uint32_t)M, 1, T / kWave)), dim3(T), 0,
                        (uint16_t*)gen_wp(x), (const uint16_t*)gen_p(ad), gen_p(w),
                        (uint16_t*)gen_wp(y), (uint32_t)n, eps, wadd, mult, (uint32_t)x_ld,
                        (uint32_t)a_ld, (uint32_t)y_ld, (uint32_t)M);
    });
}

/* ------------------------------------------------------------------ rmsnorm_p */
extern "C" int gen_rad_rmsnorm_p(const RadArgs* a, RadStream s) {
    const RadTensor* x = gen_opt(a, 0), *y = gen_opt(a, 1);
    if (!x || !y) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_bf16(x)); GEN_NEED(dt_bf16(y));
    long long M, n, x_ld, y_ld;
    GEN_NEED(rad_xy_rows(a, x, y, x, true, &M, &n, &x_ld, &y_ld));
    const float eps = (float)gen_getf(a, "eps", 1e-6);
    const bool chain = gen_geti_or(a, "chain", 0) != 0 && M <= 64;
    return rmsnorm_p_bf16_emit(gen_addr(x), gen_addr(y), (int)M, (int)n, eps, (int)x_ld, (int)y_ld,
                               (long)(uintptr_t)s, chain) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ add / mul */
enum { BI_A = 0, BI_B, BI_Y };

static int binary(const RadArgs* a, int mul, RadStream s) {
    const RadTensor* A = gen_opt(a, BI_A), *B = gen_opt(a, BI_B), *Y = gen_opt(a, BI_Y);
    if (!A || !B || !Y) return GEN_NO(RAD_E_INVAL);
    const bool f32 = Y->dtype == RAD_F32, i32 = Y->dtype == RAD_I32;
    const bool mul_bf32 = mul && A->dtype == RAD_BF16 && Y->dtype == RAD_BF16 && B->dtype == RAD_F32;
    /* The f32 form also takes a bf16 `b`, read at its own dtype as libref reads every operand. */
    const bool b16 = f32 && B->dtype == RAD_BF16;
    const uint32_t dt = f32 ? (uint32_t)RAD_F32 : i32 ? (uint32_t)RAD_I32 : (uint32_t)RAD_BF16;
    if (!mul_bf32 && (A->dtype != dt || (B->dtype != dt && !b16) || Y->dtype != dt))
        return GEN_NO(RAD_E_DTYPE);
    const double div = mul ? 1.0 : gen_getf(a, "div", 1.0);
    if (!(div != 0.0) || !std::isfinite(div)) return GEN_NO(RAD_E_INVAL);
    long long M, n, a_ld, y_ld;
    GEN_NEED(rad_xy_rows(a, A, Y, Y, false, &M, &n, &a_ld, &y_ld));
    long long b_ld = 0;
    if (gen_numel(B) == n && M > 1) {
        if (!gen_contig(B)) return GEN_NO(RAD_E_STRIDE);
    } else {
        long long Mb = 0;
        b_ld = gen_rows_pitch(B, n, &Mb);
        if (b_ld < 0) return GEN_NO(RAD_E_STRIDE);
        if (Mb < M) return GEN_NO(RAD_E_SHAPE);
        if (b_ld == 0) return GEN_NO(RAD_E_STRIDE);
    }
    if (i32 || f32) {
        const uint64_t total = (uint64_t)M * (uint64_t)n;
        const dim3 grid((uint32_t)std::min<uint64_t>((total + kThreads - 1) / kThreads, 65536u));
        const bool chain = gen_geti_or(a, "chain", 0) != 0 && M <= 64;
        return i32 ? gen_emit(s, binary_i32_kernel, grid, dim3(kThreads), 0, (const int32_t*)A->data,
                              (const int32_t*)B->data, (int32_t*)Y->data, (uint32_t)n, (uint32_t)a_ld,
                              (uint32_t)b_ld, (uint32_t)y_ld, mul, (float)div, total)
               : b16 ? gen_emit(s, chain ? binary_f32_kernel<r4dchain, uint16_t>
                                         : binary_f32_kernel<GenUnchained, uint16_t>,
                                grid, dim3(kThreads), 0, (const float*)A->data,
                                (const uint16_t*)B->data, (float*)Y->data, (uint32_t)n,
                                (uint32_t)a_ld, (uint32_t)b_ld, (uint32_t)y_ld, mul, 1u, (float)div,
                                total)
                     : gen_emit(s, chain ? binary_f32_kernel<r4dchain> : binary_f32_kernel<GenUnchained>,
                                grid, dim3(kThreads), 0, (const float*)A->data,
                                (const float*)B->data, (float*)Y->data, (uint32_t)n, (uint32_t)a_ld,
                                (uint32_t)b_ld, (uint32_t)y_ld, mul, 1u, (float)div, total);
    }
    const bool chain = gen_geti_or(a, "chain", 0) != 0 && M <= 64;
    if (mul_bf32)
        return binary_bf16_emit<float>(gen_addr(A), gen_addr(B), gen_addr(Y), (int)M, (int)n, mul,
                                       (int)a_ld, (int)b_ld, (int)y_ld, (long)(uintptr_t)s,
                                       chain) == 0 ? RAD_OK : RAD_E_DEVICE;
    if (div != 1.0)
        return gen_emit(s, binary_kernel<GenUnchained>, dim3((uint32_t)M), dim3(kThreads), 0,
                        (const uint16_t*)A->data, (const uint16_t*)B->data, (uint16_t*)Y->data,
                        (uint32_t)n, (uint32_t)a_ld, (uint32_t)b_ld, (uint32_t)y_ld, mul, 1u,
                        (float)div);
    return binary_bf16_emit<uint16_t>(gen_addr(A), gen_addr(B), gen_addr(Y), (int)M, (int)n, mul,
                                      (int)a_ld, (int)b_ld, (int)y_ld, (long)(uintptr_t)s,
                                      chain) == 0 ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int gen_rad_add(const RadArgs* a, RadStream s) { return binary(a, 0, s); }
extern "C" int gen_rad_mul(const RadArgs* a, RadStream s) { return binary(a, 1, s); }

extern "C" int gen_rad_mul_weight(const RadArgs* a, RadStream s) {
    const RadTensor* X = gen_opt(a, 0), *W = gen_opt(a, 1), *Y = gen_opt(a, 2);
    if (!X || !W || !Y) return GEN_NO(RAD_E_INVAL);
    const bool y_f32 = Y->dtype == RAD_F32;
    if (y_f32 ? (X->dtype != RAD_BF16 && X->dtype != RAD_F32) : X->dtype != RAD_BF16)
        return GEN_NO(RAD_E_DTYPE);
    if (W->dtype != RAD_BF16 && W->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    if (!y_f32 && Y->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    long long M, n, x_ld, y_ld;
    GEN_NEED(rad_xy_rows(a, X, Y, Y, false, &M, &n, &x_ld, &y_ld));
    long long w_ld;
    if (gen_numel(W) == 1) w_ld = -1;
    else if (gen_numel(W) == n && gen_contig(W)) w_ld = 0;
    else return GEN_NO(RAD_E_SHAPE);
    if (y_f32) {
        const uint64_t total = (uint64_t)M * (uint64_t)n;
        const dim3 grid((uint32_t)std::min<uint64_t>((total + kThreads - 1) / kThreads, 65536u));
        const uint32_t ws = w_ld < 0 ? 0u : 1u;
        const bool xf = X->dtype == RAD_F32, wf = W->dtype == RAD_F32;
        if (xf && wf) return gen_emit(s, mul_weight_f32_kernel<float, float>, grid, dim3(kThreads), 0, (const float*)X->data, (const float*)W->data, (float*)Y->data, (uint32_t)n, (uint32_t)x_ld, (uint32_t)y_ld, ws, total);
        if (xf)       return gen_emit(s, mul_weight_f32_kernel<float, uint16_t>, grid, dim3(kThreads), 0, (const float*)X->data, (const uint16_t*)W->data, (float*)Y->data, (uint32_t)n, (uint32_t)x_ld, (uint32_t)y_ld, ws, total);
        if (wf)       return gen_emit(s, mul_weight_f32_kernel<uint16_t, float>, grid, dim3(kThreads), 0, (const uint16_t*)X->data, (const float*)W->data, (float*)Y->data, (uint32_t)n, (uint32_t)x_ld, (uint32_t)y_ld, ws, total);
        return gen_emit(s, mul_weight_f32_kernel<uint16_t, uint16_t>, grid, dim3(kThreads), 0, (const uint16_t*)X->data, (const uint16_t*)W->data, (float*)Y->data, (uint32_t)n, (uint32_t)x_ld, (uint32_t)y_ld, ws, total);
    }
    const bool chain = gen_geti_or(a, "chain", 0) != 0 && M <= 64;
    if (W->dtype == RAD_F32)
        return gen_emit(s, chain ? mul_wf32_kernel<r4dchain> : mul_wf32_kernel<GenUnchained>,
                        dim3((uint32_t)M), dim3(kThreads), 0,
                        (const uint16_t*)X->data, (const float*)W->data, (uint16_t*)Y->data,
                        (uint32_t)n, (uint32_t)x_ld, (uint32_t)y_ld, w_ld < 0 ? 0u : 1u);
    return binary_bf16_emit<uint16_t>(gen_addr(X), gen_addr(W), gen_addr(Y), (int)M, (int)n, 1,
                                      (int)x_ld, (int)w_ld, (int)y_ld, (long)(uintptr_t)s,
                                      chain) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ sigmoid / fill / softcap / multimax / scale */
extern "C" int gen_rad_sigmoid(const RadArgs* a, RadStream s) {
    const RadTensor* x = gen_opt(a, 0), *y = gen_opt(a, 1);
    if (!x || !y) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_bf16(x));
    if (y->dtype != RAD_BF16 && y->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    long long M, n, x_ld, y_ld;
    GEN_NEED(rad_xy_rows(a, x, y, y, true, &M, &n, &x_ld, &y_ld));
    const bool chain = gen_geti_or(a, "chain", 0) != 0 && M <= 64;
    if (y->dtype == RAD_F32)
        return sigmoid_emit<float>(gen_addr(x), gen_addr(y), (int)M, (int)n, (int)x_ld, (int)y_ld,
                                   (long)(uintptr_t)s, chain) == 0 ? RAD_OK : RAD_E_DEVICE;
    return sigmoid_emit<uint16_t>(gen_addr(x), gen_addr(y), (int)M, (int)n, (int)x_ld, (int)y_ld,
                                  (long)(uintptr_t)s, chain) == 0 ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int gen_rad_fill(const RadArgs* a, RadStream s) {
    const RadTensor* y = gen_opt(a, 0);
    if (!y) return GEN_NO(RAD_E_INVAL);
    if (y->dtype != RAD_BF16 && y->dtype != RAD_F32 && y->dtype != RAD_I32)
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", gen_dim(y, (int)y->rank - 1));
    if (n <= 0) return GEN_NO(RAD_E_SHAPE);
    long long M = 0;
    const long long y_ld = gen_rows_pitch(y, n, &M);
    if (y_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (M <= 0) return GEN_NO(RAD_E_SHAPE);
    const double v = gen_getf(a, "value", 0.0);
    const int e = (y->dtype == RAD_I32 ? gen_fill_i32
                   : y->dtype == RAD_F32 ? gen_fill_f32
                                         : gen_fill_bf16)(
        gen_addr(y), (int)M, (int)n, (int)y_ld, (float)v, (long)(uintptr_t)s);
    return e == 0 ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int gen_rad_logit_softcap(const RadArgs* a, RadStream s) {
    const RadTensor* x = gen_opt(a, 0), *y = gen_opt(a, 1);
    if (!x || !y) return GEN_NO(RAD_E_INVAL);
    const bool leg_bf16 = (x->dtype == RAD_BF16) && (y->dtype == RAD_BF16);
    const bool leg_f32  = (x->dtype == RAD_F32)  && (y->dtype == RAD_F32);
    if (!leg_bf16 && !leg_f32) return GEN_NO(RAD_E_DTYPE);
    const float cap = (float)gen_getf(a, "cap", 30.0);
    if (!(cap > 0.0f)) return GEN_NO(RAD_E_INVAL);
    long long M, n, x_ld, y_ld;
    GEN_NEED(rad_xy_rows(a, x, y, y, true, &M, &n, &x_ld, &y_ld));
    const bool ch = gen_geti_or(a, "chain", 0) != 0 && M <= 64;
    const int rc = leg_bf16
        ? logit_softcap_emit<uint16_t>(gen_addr(x), gen_addr(y), (int)M, (int)n, cap,
                                       (int)x_ld, (int)y_ld, (long)(uintptr_t)s, ch)
        : logit_softcap_emit<float>(gen_addr(x), gen_addr(y), (int)M, (int)n, cap,
                                    (int)x_ld, (int)y_ld, (long)(uintptr_t)s, ch);
    return rc == 0 ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int gen_rad_multimax(const RadArgs* a, RadStream s) {
    const RadTensor* x = gen_opt(a, 0), *r = gen_opt(a, 1);
    const RadTensor* t = gen_opt(a, 2), *y = gen_opt(a, 3);
    if (!x || !r || !t || !y) return GEN_NO(RAD_E_INVAL);
    const bool leg_bf16 = (x->dtype == RAD_BF16) && (y->dtype == RAD_BF16);
    const bool leg_f32  = (x->dtype == RAD_F32)  && (y->dtype == RAD_F32);
    if (!leg_bf16 && !leg_f32) return GEN_NO(RAD_E_DTYPE);
    if ((r->dtype != RAD_F32 && r->dtype != RAD_BF16) ||
        (t->dtype != RAD_F32 && t->dtype != RAD_BF16))
        return GEN_NO(RAD_E_DTYPE);
    if (gen_numel(r) != 4 || gen_numel(t) != 4 || !gen_contig(r) || !gen_contig(t))
        return GEN_NO(RAD_E_SHAPE);
    long long M, n, x_ld, y_ld;
    GEN_NEED(rad_xy_rows(a, x, y, y, true, &M, &n, &x_ld, &y_ld));
    const dim3 grid((uint32_t)M, softcap_blocks_per_row((int)n));
    const bool chain = gen_geti_or(a, "chain", 0) != 0 && M <= 64;
    return leg_f32
        ? gen_emit(s, chain ? multimax_kernel<float, r4dchain> : multimax_kernel<float, GenUnchained>,
                   grid, dim3(kThreads), 0, (const float*)x->data,
                   r->data, r->dtype, t->data, t->dtype, (float*)y->data, (uint32_t)n,
                   (uint32_t)x_ld, (uint32_t)y_ld)
        : gen_emit(s, chain ? multimax_kernel<uint16_t, r4dchain> : multimax_kernel<uint16_t, GenUnchained>,
                   grid, dim3(kThreads), 0, (const uint16_t*)x->data,
                   r->data, r->dtype, t->data, t->dtype, (uint16_t*)y->data, (uint32_t)n,
                   (uint32_t)x_ld, (uint32_t)y_ld);
}

extern "C" int gen_rad_scale(const RadArgs* a, RadStream s) {
    const RadTensor* x = gen_opt(a, 0), *sc = gen_opt(a, 1), *y = gen_opt(a, 2);
    if (!x || !sc || !y) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_bf16(x)); GEN_NEED(dt_bf16(y));
    if (sc->dtype != RAD_F32 && sc->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    if (gen_numel(sc) < 1) return GEN_NO(RAD_E_SHAPE);
    long long M, n, x_ld, y_ld;
    GEN_NEED(rad_xy_rows(a, x, y, y, true, &M, &n, &x_ld, &y_ld));
    return gen_scale_bf16(gen_addr(x), gen_addr(sc), sc->dtype, gen_addr(y), (int)M, (int)n,
                          (int)x_ld, (int)y_ld, (long)(uintptr_t)s) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ silu_mul / gelu_mul */
extern "C" int gen_rad_silu_mul(const RadArgs* a, RadStream s) {
    const RadTensor* gu = gen_opt(a, 0), *y = gen_opt(a, 1);
    if (!gu || !y) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_bf16(gu)); GEN_NEED(dt_bf16(y));
    long long M, n, gu_ld, y_ld;
    GEN_NEED(rad_gu_rows(a, gu, y, &M, &n, &gu_ld, &y_ld));
    return silu_mul_emit(gen_addr(gu), gen_addr(y), (int)M, (int)n, (int)gu_ld, (int)y_ld,
                         (long)(uintptr_t)s,
                         gen_geti_or(a, "chain", 0) != 0 && M <= 1024) == 0 ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int gen_rad_gelu_mul(const RadArgs* a, RadStream s) {
    const RadTensor* gu = gen_opt(a, 0), *y = gen_opt(a, 1);
    if (!gu || !y) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_bf16(gu)); GEN_NEED(dt_bf16(y));
    long long M, n, gu_ld, y_ld;
    GEN_NEED(rad_gu_rows(a, gu, y, &M, &n, &gu_ld, &y_ld));
    return gelu_mul_emit(gen_addr(gu), gen_addr(y), (int)M, (int)n, (int)gu_ld, (int)y_ld,
                         (long)(uintptr_t)s,
                         gen_geti_or(a, "chain", 0) != 0 && M <= 64) == 0 ? RAD_OK : RAD_E_DEVICE;
}
