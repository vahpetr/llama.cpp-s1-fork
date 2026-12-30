/* gen_model_kv_rope.hip -- hardware-neutral RoPE (bf16 + f32 encoder_rope, neox/gptj/mrope/imrope/axial)
 * and paged KV store (bf16, int8, streamed bf16/int8).
 * Backend-only tails (kv_store_i4r/i6r in libr4d, kv_store_fp8/fp8v4/k6v4 in libr4d/libhalo) remain in place. */
#include "gen_common.h"
#include <hip/hip_fp16.h>
#include "gen_chain.h"
#include "gen_fwht.h"
#include "rad_yarn.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace {

constexpr uint32_t kWave    = 32;
constexpr uint32_t kThreads = 256;

__global__ void encoder_rope_kernel(float* x, const int* positions, int heads, int pitch,
                                    float theta, float scale) {
    const int r = blockIdx.x;
    for (int k = threadIdx.x; k < heads * 32; k += 256) {
        const int h = k / 32, j = k % 32;
        float* row = x + (size_t)r * pitch + h * 64;
        const float angle = positions[r] / scale / powf(theta, (2.0f * j) / 64.0f);
        float sn, cs;
        sincosf(angle, &sn, &cs);
        const float a = row[j], b = row[j + 32];
        row[j] = a * cs - b * sn; row[j + 32] = a * sn + b * cs;
    }
}

// ---------------------------------------------------------------------------- rope
// ref_rope, in place over a fused [n_head + 2*n_head_kv] head row; the trailing V heads are left
// alone, which is why the op takes the fused projection.
//
// NeoX pairs element i with i + rot/2; GPT-J pairs 2i with 2i+1. The checkpoint decides, and the
// wrong choice yields fluent text with broken positions. With one position component per token,
// mrope is bit-identical to neox (rad_block_attn_gated.h), so the shim maps it.
//
// Partial rotary: `rot` may be less than head_dim (64 of 256 here) and the tail is untouched. The
// base ladder's exponent divides by `den`: `rot` for `rotary` (default), `head_dim` for `head`
// (the proportional variant).
//
// One thread per pair: two loads and two stores, no reduction, no LDS.
//
// Multi-component modes (ref_rope's rope_freqs): `mode` 2 mrope, 3 imrope, 4 axial, up to three
// sections, with component c of token m at pos[c * plane + m]. `plane` 0 is the one-component
// form, where every mode is neox.
__device__ __forceinline__ int rope_comp(int mode, uint32_t i, const int* sec, int n_sec,
                                         uint32_t* j) {
    *j = i;
    if (mode == 3) {
        if (i % 3 == 1 && (int)i < 3 * sec[1]) return 1;
        if (i % 3 == 2 && (int)i < 3 * sec[2]) return 2;
        return 0;
    }
    int c = 0, start = 0;
    while (c + 1 < n_sec && (int)i >= start + sec[c]) { start += sec[c]; ++c; }
    *j = i - (uint32_t)start;
    return c;
}

// r4dchain_rope is the chained form (r4d_chain.h), taken at decode heights.
#define GEN_ROPE_PARAMS                                                                          \
    uint16_t* __restrict__ qkv, const int32_t* __restrict__ pos, uint32_t head_dim,              \
    uint32_t n_rope_heads, uint32_t rot, uint32_t nfreq, int den, int gptj, float theta,         \
    float rscale, uint32_t row_pitch, int mode, int s0, int s1, int s2, int n_sec,               \
    uint32_t plane, RadYarn yarn, RadLlama3 l3, uint32_t rot_off, int inverse
#define GEN_ROPE_ARGS                                                                            \
    qkv, pos, head_dim, n_rope_heads, rot, nfreq, den, gptj, theta, rscale, row_pitch, mode, s0, \
    s1, s2, n_sec, plane, yarn, l3, rot_off, inverse
__device__ __forceinline__ void rope_body(GEN_ROPE_PARAMS) {
    const uint32_t m = blockIdx.x;
    const uint32_t half = rot / 2;
    const float div = rscale != 0.0f ? rscale : 1.0f;
    const float p0 = (float)pos[m] / div;
    const int sec[3] = { s0, s1, s2 };

    for (uint32_t t = threadIdx.x + blockIdx.y * kThreads; t < n_rope_heads * half;
         t += kThreads * gridDim.y) {
        const uint32_t h = t / half, i = t % half;
        uint16_t* __restrict__ hd = qkv + (size_t)m * row_pitch + (size_t)h * head_dim + rot_off;
        float inv = 1.0f / powf(theta, (float)(2 * i) / (float)den);
        float p = p0;
        if (plane) {
            uint32_t j = i;
            const int c = rope_comp(mode, i, sec, n_sec, &j);
            p = (float)pos[(size_t)c * plane + m] / div;
            if (mode == 4)
                inv = 1.0f / powf(theta, (float)(2 * j) / (float)(2 * sec[c]));
        }
        inv = yarn.frequency(inv, (int)i);
        inv = l3.frequency(inv);
        /* The proportional ladder rotates the whole head with every frequency past nfreq zero
         * (HF's _compute_proportional_rope_parameters): pair i is (i, i + head_dim/2), and pairs
         * past nfreq turn by 0 (cos 1, sin 0), returning the value exactly. */
        if (i >= nfreq) inv = 0.0f;
        const float ang = p * inv;
        float c, s;
        sincosf(ang, &s, &c);
        if (yarn.factor != 0.0f) { c *= yarn.magnitude; s *= yarn.magnitude; }
        if (inverse) s = -s;
        const uint32_t i0 = gptj ? 2 * i : i;
        const uint32_t i1 = gptj ? 2 * i + 1 : i + half;
        const float x0 = bf16_to_f32(hd[i0]), x1 = bf16_to_f32(hd[i1]);
        hd[i0] = f32_to_bf16(x0 * c - x1 * s);
        hd[i1] = f32_to_bf16(x0 * s + x1 * c);
    }
}
__global__ __launch_bounds__(kThreads) void rope_kernel(GEN_ROPE_PARAMS) {
    rope_body(GEN_ROPE_ARGS);
}
__global__ __launch_bounds__(kThreads) void r4dchain_rope(GEN_ROPE_PARAMS) {
    gen_chain_wait();
    rope_body(GEN_ROPE_ARGS);
    gen_chain_done();
}
#undef GEN_ROPE_ARGS
#undef GEN_ROPE_PARAMS

// The same rotary at prefill row counts with each (token, pair) angle computed once. rope_kernel
// gives every (head, pair) its own thread, which recomputes powf and the accurate sincosf for every
// head; the angle depends on the token and the pair alone, so at 32 heads 31 of 32 evaluations are
// repeats (q at 408 tokens: ~50 us on gfx1200). Here a thread owns one pair of one token and turns
// that pair in every head. Byte-identical: the angle, cos and sin are rope_kernel's expressions on
// the same inputs, and each head's two stores are its.
__global__ __launch_bounds__(kThreads) void rope_rows_kernel(
    uint16_t* __restrict__ qkv, const int32_t* __restrict__ pos, uint32_t M,
    uint32_t head_dim, uint32_t n_rope_heads, uint32_t rot, uint32_t nfreq, int den, int gptj,
    float theta, float rscale, uint32_t row_pitch,
    int mode, int s0, int s1, int s2, int n_sec, uint32_t plane, RadYarn yarn, RadLlama3 l3,
    uint32_t rot_off, int inverse) {
    const uint32_t half = rot / 2;
    const uint32_t rpb = kThreads / half;                 // rows a block; half <= kThreads
    const uint32_t m = blockIdx.x * rpb + threadIdx.x / half, i = threadIdx.x % half;
    if (threadIdx.x >= rpb * half || m >= M) return;
    const float div = rscale != 0.0f ? rscale : 1.0f;
    const float p0 = (float)pos[m] / div;
    const int sec[3] = { s0, s1, s2 };

    float inv = 1.0f / powf(theta, (float)(2 * i) / (float)den);
    float p = p0;
    if (plane) {
        uint32_t j = i;
        const int c = rope_comp(mode, i, sec, n_sec, &j);
        p = (float)pos[(size_t)c * plane + m] / div;
        if (mode == 4)
            inv = 1.0f / powf(theta, (float)(2 * j) / (float)(2 * sec[c]));
    }
    inv = yarn.frequency(inv, (int)i);
    inv = l3.frequency(inv);
    if (i >= nfreq) inv = 0.0f;
    const float ang = p * inv;
    float c, s;
    sincosf(ang, &s, &c);
    if (yarn.factor != 0.0f) { c *= yarn.magnitude; s *= yarn.magnitude; }
    if (inverse) s = -s;
    const uint32_t i0 = gptj ? 2 * i : i;
    const uint32_t i1 = gptj ? 2 * i + 1 : i + half;
    uint16_t* __restrict__ row = qkv + (size_t)m * row_pitch;
    for (uint32_t h = 0; h < n_rope_heads; ++h) {
        uint16_t* __restrict__ hd = row + (size_t)h * head_dim + rot_off;
        const float x0 = bf16_to_f32(hd[i0]), x1 = bf16_to_f32(hd[i1]);
        hd[i0] = f32_to_bf16(x0 * c - x1 * s);
        hd[i1] = f32_to_bf16(x0 * s + x1 * c);
    }
}

// ---------------------------------------------------------------------------- kv_store
// ref_kv_store. The paged layout every kernel in this project shares:
//
//     kv_cache[num_blocks, kv_heads, block_size, 2 * head_dim]
//
// K then V inside a slot: key element d at [..., d], value element d at [..., head_dim + d]. A flat
// slot index (`slot_mapping`) splits into block = slot / block_size, offset = slot % block_size. A
// negative slot is padding and stores nothing.
// The body: a padding row's block returns early, so the chained form (r4dchain_kv_store,
// r4d_chain.h; taken at decode heights) wraps it.
#define GEN_KVS_PARAMS                                                                           \
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,                              \
    const int32_t* __restrict__ slot, uint16_t* __restrict__ kv, uint32_t head_dim,              \
    uint32_t kv_heads, uint32_t block_size, uint32_t n_blocks, uint32_t k_ld, uint32_t v_ld
__device__ __forceinline__ void kv_store_body(GEN_KVS_PARAMS) {
    const uint32_t t = blockIdx.x;
    const int32_t s = slot[t];
    if (s < 0 || (uint32_t)s / block_size >= n_blocks) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    const size_t slot_base = ((size_t)blk * kv_heads * block_size + (size_t)off) * 2 * head_dim;
    const size_t head_step = (size_t)block_size * 2 * head_dim;

    for (uint32_t j = threadIdx.x; j < kv_heads * head_dim; j += kThreads) {
        const uint32_t h = j / head_dim, d = j % head_dim;
        uint16_t* __restrict__ c = kv + slot_base + (size_t)h * head_step;
        c[d]            = k[(size_t)t * k_ld + j];
        c[head_dim + d] = v[(size_t)t * v_ld + j];
    }
}
__global__ __launch_bounds__(kThreads) void kv_store_kernel(GEN_KVS_PARAMS) {
    kv_store_body(k, v, slot, kv, head_dim, kv_heads, block_size, n_blocks, k_ld, v_ld);
}
__global__ __launch_bounds__(kThreads) void r4dchain_kv_store(GEN_KVS_PARAMS) {
    gen_chain_wait();
    kv_store_body(k, v, slot, kv, head_dim, kv_heads, block_size, n_blocks, k_ld, v_ld);
    gen_chain_done();
}
#undef GEN_KVS_PARAMS

// The same scatter into an E4M3 cache: the write side of the fp8kv attention family and its
// `k_descale` / `v_descale` operands.
//
// The scale is a caller constant: the reader's descale is indexed `[seq * kv_heads + kv_head]`
// (r4d.h), one number per sequence, so it cannot depend on the token written. vLLM has the same
// contract and defaults both scales to 1.0, where the store is a plain E4M3 round of the bf16.
//
// Four columns per thread: two v_cvt_pk_fp8_f32 fill one dword, stored at once. The entry point
// requires head_dim % 4 == 0, so a group never straddles two heads.

__global__ __launch_bounds__(kThreads) void kv_store_streamed_bf16_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    int32_t* __restrict__ res, uint8_t* __restrict__ host, int32_t* __restrict__ slot_block,
    uint32_t head_dim, uint32_t kv_heads, uint32_t block_size, uint32_t blocks, uint32_t slots,
    uint32_t k_ld, uint32_t v_ld) {
    const uint32_t t = blockIdx.x;
    const int32_t s = slot[t];
    if (s < 0) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    if (blk >= blocks) return;
    __shared__ int32_t s_sl;
    if (threadIdx.x == 0)
        s_sl = gen_kv_stream_claim(res, slot_block, blk, slots, res[blk],
                                   gen_kv_stream_first(slot, t, s, off));
    __syncthreads();
    const int32_t sl = s_sl;
    const size_t EB = 2;
    const size_t row = (size_t)kv_heads * block_size * 2 * head_dim * EB;
    const size_t so  = (size_t)off * 2 * head_dim * EB;
    uint8_t* const m = host + (size_t)blk * row + so;
    uint8_t* const c = (sl >= 0 && (uint32_t)sl < slots) ? kv + (size_t)sl * row + so : nullptr;
    const size_t head_step = (size_t)block_size * 2 * head_dim * EB;

    for (uint32_t j = threadIdx.x * 4u; j < kv_heads * head_dim; j += kThreads * 4u) {
        const uint32_t h = j / head_dim, d = j % head_dim;
        uint8_t* const mrow = m + (size_t)h * head_step;
        uint8_t* const crow = c ? c + (size_t)h * head_step : nullptr;
        uint16_t* const mk = (uint16_t*)mrow + d;
        uint16_t* const mv = (uint16_t*)(mrow + (size_t)head_dim * 2) + d;
        uint16_t* const ck = crow ? (uint16_t*)crow + d : nullptr;
        uint16_t* const cv = crow ? (uint16_t*)(crow + (size_t)head_dim * 2) + d : nullptr;
        const uint16_t* const ks = k + (size_t)t * k_ld + j;
        const uint16_t* const vs = v + (size_t)t * v_ld + j;
        uint64_t kv64 = (uint64_t)ks[0] | ((uint64_t)ks[1] << 16) |
                        ((uint64_t)ks[2] << 32) | ((uint64_t)ks[3] << 48);
        uint64_t vv64 = (uint64_t)vs[0] | ((uint64_t)vs[1] << 16) |
                        ((uint64_t)vs[2] << 32) | ((uint64_t)vs[3] << 48);
        if (((uintptr_t)mk & 7u) == 0u) {
            *(uint64_t*)mk = kv64;
            *(uint64_t*)mv = vv64;
        } else {
            mk[0] = ks[0]; mk[1] = ks[1]; mk[2] = ks[2]; mk[3] = ks[3];
            mv[0] = vs[0]; mv[1] = vs[1]; mv[2] = vs[2]; mv[3] = vs[3];
        }
        if (ck) {
            if (((uintptr_t)ck & 7u) == 0u) {
                *(uint64_t*)ck = kv64;
                *(uint64_t*)cv = vv64;
            } else {
                ck[0] = ks[0]; ck[1] = ks[1]; ck[2] = ks[2]; ck[3] = ks[3];
                cv[0] = vs[0]; cv[1] = vs[1]; cv[2] = vs[2]; cv[3] = vs[3];
            }
        }
    }
}
// The int8 store (abi/rad_builder.h): a head's K and its V each as int8 codes against one f16
// scale, the head's absmax / 127, written after the codes. One workgroup a (token, head) and one
// dim a lane, so the absmax is a block reduction through LDS. The scale is rounded to f16 first
// and the codes are taken against the rounded value, which is what a reader multiplies by; it is
// clamped so 127 times it stays an f16. An all-zero head stores scale 0 and codes 0.
//
// kv_i8_quant is a lane's part of that: its K and V codes and the head's two scales. It holds the
// block's barrier, so every lane of the block calls it, a padding row's included.
struct KvI8 { uint8_t k, v; uint16_t ks, vs; };
__device__ __forceinline__ KvI8 kv_i8_quant(const uint16_t* __restrict__ k,
                                            const uint16_t* __restrict__ v, uint32_t head_dim,
                                            uint32_t k_ld, uint32_t v_ld, float (*s_m)[32]) {
    const uint32_t t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const bool in = d < head_dim;
    const float kf = in ? bf16_to_f32(k[(size_t)t * k_ld + (size_t)h * head_dim + d]) : 0.0f;
    const float vf = in ? bf16_to_f32(v[(size_t)t * v_ld + (size_t)h * head_dim + d]) : 0.0f;
    float km = gen_wave_max32(fabsf(kf)), vm = gen_wave_max32(fabsf(vf));
    if ((d & 31u) == 0u) { s_m[0][d >> 5] = km; s_m[1][d >> 5] = vm; }
    __syncthreads();
    km = 0.0f; vm = 0.0f;
    for (uint32_t w = 0; w < blockDim.x / 32u; ++w) {
        km = fmaxf(km, s_m[0][w]);
        vm = fmaxf(vm, s_m[1][w]);
    }
    const __fp16 k16 = (__fp16)fminf(km / 127.0f, 515.0f);
    const __fp16 v16 = (__fp16)fminf(vm / 127.0f, 515.0f);
    const float ksc = (float)k16, vsc = (float)v16;
    const float kr = ksc > 0.0f ? rintf(kf / ksc) : 0.0f;
    const float vr = vsc > 0.0f ? rintf(vf / vsc) : 0.0f;
    KvI8 q;
    q.k  = (uint8_t)(int8_t)(int)fminf(fmaxf(kr, -127.0f), 127.0f);
    q.v  = (uint8_t)(int8_t)(int)fminf(fmaxf(vr, -127.0f), 127.0f);
    q.ks = __builtin_bit_cast(uint16_t, k16);
    q.vs = __builtin_bit_cast(uint16_t, v16);
    return q;
}
// A lane's bytes into a token's row of a head.
__device__ __forceinline__ void kv_i8_put(uint8_t* __restrict__ c, uint32_t head_dim, KvI8 q) {
    const uint32_t d = threadIdx.x;
    c[d]            = q.k;
    c[head_dim + d] = q.v;
    if (d == 0u) {
        *(uint16_t*)(c + 2 * head_dim)     = q.ks;
        *(uint16_t*)(c + 2 * head_dim + 2) = q.vs;
    }
}

// The body takes the block's reduction table from the kernel that calls it; it is a function
// because a padding row's block returns early and the chained form (r4dchain_kv_store_i8,
// r4d_chain.h, taken at decode heights) must still add to its queue's counter.
#define GEN_KVI_PARAMS                                                                           \
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,                              \
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv, uint32_t head_dim,               \
    uint32_t kv_heads, uint32_t block_size, uint32_t n_blocks, uint32_t k_ld, uint32_t v_ld
#define GEN_KVI_ARGS k, v, slot, kv, head_dim, kv_heads, block_size, n_blocks, k_ld, v_ld
__device__ __forceinline__ void kv_store_i8_body(GEN_KVI_PARAMS, float (*s_m)[32]) {
    const uint32_t t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const KvI8 q = kv_i8_quant(k, v, head_dim, k_ld, v_ld, s_m);
    const int32_t s = slot[t];
    if (d >= head_dim || s < 0 || (uint32_t)s / block_size >= n_blocks) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    const size_t row = 2 * (size_t)head_dim + 4;
    kv_i8_put(kv + (((size_t)blk * kv_heads + h) * block_size + off) * row, head_dim, q);
}
__global__ __launch_bounds__(1024) void kv_store_i8_kernel(GEN_KVI_PARAMS) {
    __shared__ float s_m[2][32];
    kv_store_i8_body(GEN_KVI_ARGS, s_m);
}
__global__ __launch_bounds__(1024) void r4dchain_kv_store_i8(GEN_KVI_PARAMS) {
    __shared__ float s_m[2][32];
    gen_chain_wait();
    kv_store_i8_body(GEN_KVI_ARGS, s_m);
    gen_chain_done();
}
#undef GEN_KVI_ARGS
#undef GEN_KVI_PARAMS

// The int8 store of a streamed group: kv_store_i8's bytes to the token's row of its block in the
// host mirror always, and to the ring at `res[block]` when that block is resident. A slot past the
// id space stores nothing and a map entry outside [-1, slots) reads as absent, as in
// kv_store_streamed_kernel.
__global__ __launch_bounds__(1024) void kv_store_streamed_i8_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    int32_t* __restrict__ res, uint8_t* __restrict__ host, int32_t* __restrict__ slot_block,
    uint32_t head_dim, uint32_t kv_heads, uint32_t block_size, uint32_t blocks, uint32_t slots,
    uint32_t k_ld, uint32_t v_ld) {
    __shared__ float s_m[2][32];
    const uint32_t t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const KvI8 q = kv_i8_quant(k, v, head_dim, k_ld, v_ld, s_m);
    const int32_t s = slot[t];
    if (d >= head_dim || s < 0) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    if (blk >= blocks) return;
    const size_t row = 2 * (size_t)head_dim + 4;
    const size_t brow = (size_t)kv_heads * block_size * row;      // one block of every head
    const size_t o = ((size_t)h * block_size + off) * row;
    kv_i8_put(host + (size_t)blk * brow + o, head_dim, q);
    const int32_t sl = gen_kv_stream_claim(res, slot_block, blk, slots, res[blk],
                                           gen_kv_stream_first(slot, t, s, off));
    if (sl >= 0 && (uint32_t)sl < slots) kv_i8_put(kv + (size_t)sl * brow + o, head_dim, q);
}

// ---- Rotated int8 latent row (X-07): [L int8 codes][L/128 f32 scales][R bf16 rope].
struct KvRowI8 {
    uint32_t L, R;
    uint32_t half;
    uint32_t row_bytes;
    uint32_t k_ld, v_ld;
};
constexpr uint32_t kv_row_i8_threads() { return 128u; }
constexpr uint32_t kKvRowI8Block = 128u;
constexpr float    kKvRowI8RotScale = 0.08838834764831844f; /* 1 / sqrt(128) */

__device__ __forceinline__ uint16_t kv_row_i8_col(const uint16_t* __restrict__ k,
                                                  const uint16_t* __restrict__ v, size_t t,
                                                  const KvRowI8& g, uint32_t c) {
    return c < g.half ? k[t * g.k_ld + c] : v[t * g.v_ld + c - g.half];
}

__device__ __forceinline__ void kv_row_i8_store(const uint16_t* __restrict__ k,
                                                const uint16_t* __restrict__ v, size_t t,
                                                const KvRowI8& g, uint8_t* __restrict__ d) {
    constexpr uint32_t THR = kv_row_i8_threads();
    const uint32_t lane = threadIdx.x & 31u;
    uint8_t* __restrict__ codes = d;
    float* __restrict__ scales  = (float*)(d + g.L);
    uint8_t* __restrict__ rope  = d + g.L + 4u * (g.L / kKvRowI8Block);
    for (uint32_t b = threadIdx.x >> 5; b < g.L / kKvRowI8Block; b += THR / 32u) {
        const uint32_t c0 = b * kKvRowI8Block + lane * 4u;
        float x[4] = { bf16_to_f32(kv_row_i8_col(k, v, t, g, c0)),
                       bf16_to_f32(kv_row_i8_col(k, v, t, g, c0 + 1u)),
                       bf16_to_f32(kv_row_i8_col(k, v, t, g, c0 + 2u)),
                       bf16_to_f32(kv_row_i8_col(k, v, t, g, c0 + 3u)) };
        gen_fwht_wave<128>(x, (int)lane);
        float m = fabsf(x[0]);
        m = fmaxf(m, fabsf(x[1]));
        m = fmaxf(m, fabsf(x[2]));
        m = fmaxf(m, fabsf(x[3]));
        m = gen_wave_max32(m);
        const bool live = m > 0.0f && m < 3.402823466e38f;
        const float qsc = m * (1.0f / 127.0f);
        if (lane == 0) scales[b] = live ? qsc * kKvRowI8RotScale : 1.0f;
        *(uint32_t*)(codes + b * kKvRowI8Block + lane * 4u) =
            live ? gen_q8_pack4_i8(x[0], x[1], x[2], x[3], 1.0f / qsc) : 0u;
    }
    for (uint32_t i = threadIdx.x; i < g.R; i += THR)
        *(uint16_t*)(rope + 2u * i) = kv_row_i8_col(k, v, t, g, g.L + i);
}

__device__ __forceinline__ void kv_store_i8_row_body(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv, uint32_t block_size,
    uint32_t n_blocks, KvRowI8 g) {
    const uint32_t t = blockIdx.x;
    const int32_t s = slot[t];
    if (s < 0 || (uint32_t)s / block_size >= n_blocks) return;
    const size_t row = ((size_t)((uint32_t)s / block_size) * block_size +
                        (uint32_t)s % block_size) * g.row_bytes;
    kv_row_i8_store(k, v, t, g, kv + row);
}
__global__ __launch_bounds__(kv_row_i8_threads()) void kv_store_i8_row_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv, uint32_t block_size,
    uint32_t n_blocks, KvRowI8 g) {
    kv_store_i8_row_body(k, v, slot, kv, block_size, n_blocks, g);
}
__global__ __launch_bounds__(kv_row_i8_threads()) void r4dchain_kv_store_i8_row(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv, uint32_t block_size,
    uint32_t n_blocks, KvRowI8 g) {
    gen_chain_wait();
    kv_store_i8_row_body(k, v, slot, kv, block_size, n_blocks, g);
    gen_chain_done();
}

__global__ __launch_bounds__(kv_row_i8_threads()) void kv_store_streamed_i8_row_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    int32_t* __restrict__ res, uint8_t* __restrict__ host, int32_t* __restrict__ slot_block,
    uint32_t block_size, uint32_t blocks, uint32_t slots, KvRowI8 g) {
    const uint32_t t = blockIdx.x;
    const int32_t s = slot[t];
    if (s < 0) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    if (blk >= blocks) return;
    const size_t brow = (size_t)block_size * g.row_bytes;
    const size_t o = (size_t)off * g.row_bytes;
    kv_row_i8_store(k, v, t, g, host + (size_t)blk * brow + o);
    const int32_t sl = gen_kv_stream_claim(res, slot_block, blk, slots, res[blk],
                                           gen_kv_stream_first(slot, t, s, off));
    if (sl >= 0 && (uint32_t)sl < slots)
        kv_row_i8_store(k, v, t, g, kv + (size_t)sl * brow + o);
}

}  // namespace

static int rope_launch(long qkv, long pos, int M, int head_dim, int n_rope_heads, int rot, int den,
                       int gptj, float theta, float rscale, int row_pitch, int mode,
                       const int* sec, int n_sec, int plane, RadYarn yarn, long stream,
                       int nfreq = -1, RadLlama3 l3 = RadLlama3{}, bool rows_form = false,
                       bool chain = false, int rot_off = 0, int inverse = 0) {
    if (!qkv || !pos) return -1;
    if (M <= 0 || head_dim <= 0 || n_rope_heads <= 0) return -2;
    if (rot <= 0 || rot > head_dim || (rot & 1)) return -3;
    if (rot_off < 0 || rot_off + rot > head_dim) return -3;
    if (n_sec < 0 || n_sec > 3 || (n_sec && !sec)) return -3;
    if (!row_pitch) row_pitch = n_rope_heads * head_dim;
    const uint32_t pairs = (uint32_t)n_rope_heads * (uint32_t)(rot / 2);
    const uint32_t gy = (pairs + kThreads - 1) / kThreads;
    const int s0 = n_sec > 0 ? sec[0] : 0, s1 = n_sec > 1 ? sec[1] : 0, s2 = n_sec > 2 ? sec[2] : 0;
    if (nfreq < 0) nfreq = rot / 2;
    /* Prefill rows with at least four heads: one angle a (token, pair), every head turned with it
     * (rope_rows_kernel, the same bytes). Decode rows keep a thread a (head, pair), which spreads a
     * single token over the card. Opt-in by op name (`rope_rows`): every other caller's launch is
     * the one it had. */
    if (rows_form && M >= 64 && n_rope_heads >= 4 && rot / 2 <= (int)kThreads) {
        const uint32_t rpb = kThreads / (uint32_t)(rot / 2);
        hipLaunchKernelGGL(rope_rows_kernel, dim3(((uint32_t)M + rpb - 1) / rpb), dim3(kThreads), 0,
                           (hipStream_t)stream, (uint16_t*)qkv, (const int32_t*)pos, (uint32_t)M,
                           (uint32_t)head_dim, (uint32_t)n_rope_heads, (uint32_t)rot,
                           (uint32_t)nfreq, (int)den, gptj, theta, rscale, (uint32_t)row_pitch, mode,
                           s0, s1, s2, n_sec, (uint32_t)plane, yarn, l3, (uint32_t)rot_off,
                           inverse);
        return hipGetLastError() == hipSuccess ? 0 : -4;
    }
#define R4D_ROPE(K_)                                                                             \
    hipLaunchKernelGGL(K_, dim3((uint32_t)M, gy), dim3(kThreads), 0, (hipStream_t)stream,        \
                       (uint16_t*)qkv, (const int32_t*)pos, (uint32_t)head_dim,                  \
                       (uint32_t)n_rope_heads, (uint32_t)rot, (uint32_t)nfreq, (int)den, gptj,   \
                       theta, rscale, (uint32_t)row_pitch, mode, s0, s1, s2, n_sec,              \
                       (uint32_t)plane, yarn, l3, (uint32_t)rot_off, inverse)
    if (chain) R4D_ROPE(r4dchain_rope);
    else       R4D_ROPE(rope_kernel);
#undef R4D_ROPE
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

static int kv_store_emit(long k, long v, long slot, long kv, int M, int head_dim, int kv_heads,
                         int block_size, int n_blocks, int k_ld, int v_ld, long stream,
                         bool chain) {
    if (!k || !v || !slot || !kv) return -1;
    if (M <= 0 || head_dim <= 0 || kv_heads <= 0 || block_size <= 0 || n_blocks <= 0) return -2;
    if (!k_ld) k_ld = kv_heads * head_dim;
    if (!v_ld) v_ld = kv_heads * head_dim;
    /* The fp8 cache is its own entry, kv_store_fp8_emit, chosen by the kv-cache dtype. */
#define R4D_KVS(K_)                                                                              \
    hipLaunchKernelGGL(K_, dim3((uint32_t)M), dim3(kThreads), 0, (hipStream_t)stream,            \
                       (const uint16_t*)k, (const uint16_t*)v, (const int32_t*)slot,             \
                       (uint16_t*)kv, (uint32_t)head_dim, (uint32_t)kv_heads,                    \
                       (uint32_t)block_size, (uint32_t)n_blocks, (uint32_t)k_ld, (uint32_t)v_ld)
    if (chain) R4D_KVS(r4dchain_kv_store);
    else       R4D_KVS(kv_store_kernel);
#undef R4D_KVS
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// bf16 k and v in, E4M3 cache out. `k_scale` and `v_scale` are the reader's descales, so this
// divides by them; 1.0 is the vLLM default and what the attention kernels assume when their
// descale pointers are null.

static inline int dt_bf16(const RadTensor* t) {
    return (t && t->dtype == RAD_BF16) ? RAD_OK : RAD_E_DTYPE;
}
static inline int dt_i32(const RadTensor* t) {
    return (t && (t->dtype == RAD_I32 || t->dtype == RAD_U32)) ? RAD_OK : RAD_E_DTYPE;
}
#define GEN_NEED(x) do { const int _s = (x); if (_s != RAD_OK) return GEN_NO(_s); } while (0)

static int gen_rad_encoder_rope(const RadArgs* a, RadStream s) {
    const auto *x = gen_opt(a, 0), *p = gen_opt(a, 1);
    if (!x || !p || x->dtype != RAD_F32 || p->dtype != RAD_I32) return GEN_NO(RAD_E_DTYPE);
    const long long nh = gen_geti_or(a, "n_head", 0), nk = gen_geti_or(a, "n_head_kv", 0);
    const char* mode = gen_gets(a, "mode");
    if (gen_geti_or(a, "head_dim", 0) != 64 || gen_geti_or(a, "rotary_dim", 64) != 64 ||
        nh < 1 || nh > 64 || nk != nh || !mode || std::strcmp(mode, "neox") || p->rank != 1 ||
        gen_gets(a, "sections") || gen_getf(a, "yarn_factor", 0) != 0 ||
        gen_getf(a, "llama3_factor", 0) != 0 || gen_geti_or(a, "rotary_offset", 0) != 0 ||
        gen_geti_or(a, "inverse", 0) != 0) return GEN_NO(RAD_E_UNSUPPORTED);
    long long rx = 0;
    const auto xp = gen_rows_pitch(x, 3 * nh * 64, &rx), rows = gen_numel(p);
    if (xp < 0 || !gen_contig(p)) return GEN_NO(RAD_E_STRIDE);
    const float theta = (float)gen_getf(a, "theta", 10000), scale = (float)gen_getf(a, "scale", 1);
    if (rows < 1 || rows > 65535 || rx < rows || xp > 0x7fffffffll || !(theta > 0) || !(scale > 0))
        return GEN_NO(RAD_E_SHAPE);
    return GEN_EMIT(s, encoder_rope_kernel, dim3((unsigned)rows), dim3(kThreads), 0,
                    (float*)x->data, (const int*)p->data, (int)(nh + nk), (int)xp, theta, scale);
}
/* ------------------------------------------------------------------ rope */

enum { RP_QKV = 0, RP_POS };

/* `rows_form`: the row is `rope_rows`, which may turn every head of a (token, pair) with the one
 * angle it computed (rope_rows_kernel). Every other caller passes false. */
static int rope_emit(const RadArgs* a, RadStream s, bool rows_form) {
    const RadTensor* qkv = gen_opt(a, RP_QKV);
    const RadTensor* pos = gen_opt(a, RP_POS);
    if (!qkv || !pos) return GEN_NO(RAD_E_INVAL);
    if (qkv->dtype == RAD_F32) return gen_rad_encoder_rope(a, s);
    GEN_NEED(dt_bf16(qkv));
    GEN_NEED(dt_i32(pos));
    /* A component list is read at its own pitch: a [C, M] view of a [C, P] buffer (a tower's
     * per-pass rope positions) is row-contiguous with a leading stride wider than M. */
    if (pos->rank == 2 ? pos->stride[1] != 1 : pos->stride[0] != 1)
        return GEN_NO(RAD_E_STRIDE);

    const long long head_dim  = gen_geti_or(a, "head_dim", 0);
    const long long n_head    = gen_geti_or(a, "n_head", 0);
    const long long n_head_kv = gen_geti_or(a, "n_head_kv", 0);
    const long long rot       = gen_geti_or(a, "rotary_dim", head_dim);
    if (head_dim <= 0 || n_head <= 0) return GEN_NO(RAD_E_SHAPE);
    if (rot <= 0 || rot > head_dim || (rot & 1)) return GEN_NO(RAD_E_SHAPE);

    /* `ladder`: `rotary` (default) measures the base ladder in `rot`; `head` in `head_dim` (the
     * proportional variant). */
    const char* lad = gen_gets(a, "ladder");
    long long den = rot;
    if (lad) {
        if (!std::strcmp(lad, "head")) den = head_dim;
        else if (std::strcmp(lad, "rotary")) return GEN_NO(RAD_E_UNSUPPORTED);
    }
    /* `head` is HF's proportional RoPE: the rotation spans the whole head (pair i is
     * (i, i + head_dim/2)) and only the first rotary_dim/2 frequencies are non-zero. Pairing
     * (i, i + rot/2) instead turns the wrong channels (Gemma 4's global layers, 128 of 512) and
     * degrades long-range attention. */

    /* The mode sets how many components a position has. With [M] positions, mrope and imrope are
     * neox. With [C, M] positions and `sections`, each frequency reads its section's component
     * (docs/OPS.md, `rope`). */
    const char* mode = gen_gets(a, "mode");
    int gptj = 0, mc = 0;
    if (mode) {
        if (!std::strcmp(mode, "gptj")) gptj = 1;
        else if (!std::strcmp(mode, "mrope")) mc = 2;
        else if (!std::strcmp(mode, "imrope")) mc = 3;
        else if (!std::strcmp(mode, "imrope_gptj")) { mc = 3; gptj = 1; }
        else if (!std::strcmp(mode, "axial")) mc = 4;
        else if (std::strcmp(mode, "neox")) return GEN_NO(RAD_E_SCHEMA);
    }
    int sec[3] = { 0, 0, 0 }, n_sec = 0;
    for (const char* v = gen_gets(a, "sections"); v && *v;) {
        char* e = nullptr;
        const long x = std::strtol(v, &e, 10);
        if (e == v) break;
        if (x <= 0 || n_sec >= 3) return GEN_NO(RAD_E_SHAPE);
        sec[n_sec++] = (int)x;
        v = e;
    }

    const long long row = (n_head + 2 * n_head_kv) * head_dim;
    long long M = 0;
    const long long pitch = gen_rows_pitch(qkv, row, &M);
    if (pitch < 0) return GEN_NO(RAD_E_STRIDE);
    const bool multi = pos->rank >= 2;
    const long long Mp = multi ? pos->shape[1] : gen_numel(pos);
    if (Mp <= 0 || M < Mp) return GEN_NO(RAD_E_SHAPE);
    int plane = 0;
    if (multi) {
        if (!mc || n_sec == 0) return GEN_NO(RAD_E_SHAPE);
        if (pos->shape[0] < (mc == 3 ? 3 : n_sec)) return GEN_NO(RAD_E_SHAPE);
        if (mc == 3 && n_sec != 3) return GEN_NO(RAD_E_SHAPE);
        if (mc != 3 && [&] { int t = 0; for (int c = 0; c < n_sec; ++c) t += sec[c];
                             return t != (int)(rot / 2); }())
            return GEN_NO(RAD_E_SHAPE);
        plane = (int)(pos->stride[0] >= pos->shape[1] ? pos->stride[0] : pos->shape[1]);
    }

    const float theta  = (float)gen_getf(a, "theta", 10000.0);
    const float rscale = (float)gen_getf(a, "scale", 1.0);
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return GEN_NO(RAD_E_INVAL);
    /* No model uses YaRN with the axial vision rotary or a linear position divide. */
    if (yarn.factor != 0.0f && (mc == 4 || rscale != 1.0f)) return GEN_NO(RAD_E_UNSUPPORTED);
    /* Llama 3's scaling: one-component positions only, and never beside YaRN (libref refuses
     * both alike). */
    const RadLlama3 l3 = rad_llama3_args(a);
    if (!rad_llama3_valid(l3) || (l3.factor != 0.0f && yarn.factor != 0.0f))
        return GEN_NO(RAD_E_INVAL);
    if (l3.factor != 0.0f && (mc == 4 || multi)) return GEN_NO(RAD_E_UNSUPPORTED);
    const long long rot_off = gen_geti_or(a, "rotary_offset", 0);
    const long long inverse = gen_geti_or(a, "inverse", 0);
    if (inverse != 0 && inverse != 1) return GEN_NO(RAD_E_INVAL);
    if (rot_off < 0 || rot_off + rot > head_dim) return GEN_NO(RAD_E_SHAPE);
    if (den == head_dim && rot < head_dim && rot_off != 0) return GEN_NO(RAD_E_SHAPE);
    /* The Q and K heads rotate; the trailing V heads do not. */
    long long rot_l = rot, nfreq = rot / 2;
    if (den == head_dim && rot < head_dim && !multi && !gptj && mc == 0) rot_l = head_dim;
    return rope_launch(gen_addr(qkv), gen_addr(pos), (int)Mp, (int)head_dim,
                       (int)(n_head + n_head_kv), (int)rot_l, (int)den, gptj, theta, rscale,
                       (int)pitch, mc, sec, n_sec, plane, yarn, (long)(uintptr_t)s,
                       (int)nfreq, l3, rows_form, gen_geti_or(a, "chain", 0) != 0 && Mp <= 64,
                       (int)rot_off, (int)inverse) == 0
        ? RAD_OK
        : RAD_E_DEVICE;
}

extern "C" int gen_rad_rope(const RadArgs* a, RadStream s) {
    return rope_emit(a, s, false);
}

/* `rope_rows`: the same rotation, whose launch may compute one angle a (token, pair) and turn every
 * head with it (rope_rows_kernel, the same bytes) at prefill row counts. */
extern "C" int gen_rad_rope_rows(const RadArgs* a, RadStream s) {
    return rope_emit(a, s, true);
}

/* ------------------------------------------------------------------ kv_store */

enum { KS_K = 0, KS_V, KS_SLOT, KS_CACHE };

/* Geometry shared by both stores, which differ only in the cache dtype, so the paged-layout check
 * exists once. */
struct KvStoreGeom {
    const RadTensor *k, *v, *sm, *kv;
    long long head_dim, block_size, kv_heads, n_blocks, k_ld, v_ld, T;
};

/* A token's row in a (block, head) page is head_dim * row_per_hd16 / 16 + row_extra elements. */
static int kv_store_geom(const RadArgs* a, KvStoreGeom* g, long long row_per_hd16 = 32,
                         long long row_extra = 0) {
    g->k  = gen_opt(a, KS_K);
    g->v  = gen_opt(a, KS_V);
    g->sm = gen_opt(a, KS_SLOT);
    g->kv = gen_opt(a, KS_CACHE);
    if (!g->k || !g->v || !g->sm || !g->kv) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_bf16(g->k));
    GEN_NEED(dt_bf16(g->v));
    GEN_NEED(dt_i32(g->sm));
    if (!gen_contig(g->sm) || !gen_contig(g->kv)) return GEN_NO(RAD_E_STRIDE);

    g->head_dim   = gen_geti_or(a, "head_dim", gen_dim(g->k, (int)g->k->rank - 1));
    g->block_size = gen_geti_or(a, "block_size", 0);
    g->kv_heads   = gen_geti_or(a, "n_head_kv", g->kv->rank == 4 ? g->kv->shape[1] : 0);
    if (g->head_dim <= 0 || g->block_size <= 0 || g->kv_heads <= 0) return GEN_NO(RAD_E_SHAPE);
    /* The shared paged layout is [n_blocks, kv_heads, block_size, 2*head_dim]; refuse a cache that
     * disagrees. */
    if (g->kv->rank != 4) return GEN_NO(RAD_E_SHAPE);
    if (g->kv->shape[1] != g->kv_heads || g->kv->shape[2] != g->block_size ||
        (row_per_hd16 >= 0 && g->kv->shape[3] != g->head_dim * row_per_hd16 / 16 + row_extra))
        return GEN_NO(RAD_E_SHAPE);
    g->n_blocks = g->kv->shape[0];

    const long long lane = g->kv_heads * g->head_dim;
    long long M = 0, Mv = 0;
    g->k_ld = gen_rows_pitch(g->k, lane, &M);
    g->v_ld = gen_rows_pitch(g->v, lane, &Mv);
    if (g->k_ld < 0 || g->v_ld < 0) return GEN_NO(RAD_E_STRIDE);
    g->T = gen_numel(g->sm);
    if (g->T <= 0 || M < g->T || Mv < g->T) return GEN_NO(RAD_E_SHAPE);
    return RAD_OK;
}

static __device__ __forceinline__ uint16_t gen_f32_to_f16(float x) {
    __half h = __float2half_rn(x);
    return *reinterpret_cast<const uint16_t*>(&h);
}

__global__ void kv_store_f16_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot_mapping, uint16_t* __restrict__ kv_cache,
    uint32_t head_dim, uint32_t kv_heads, uint32_t block_size, uint32_t n_blocks,
    uint32_t k_ld, uint32_t v_ld) {
    const uint32_t t = blockIdx.x;
    const int32_t slot = slot_mapping[t];
    if (slot < 0) return;
    const uint32_t block = (uint32_t)slot / block_size;
    const uint32_t off   = (uint32_t)slot - block * block_size;
    if (block >= n_blocks) return;
    const uint32_t lane = kv_heads * head_dim;
    const uint16_t* __restrict__ kr = k + (size_t)t * k_ld;
    const uint16_t* __restrict__ vr = v + (size_t)t * v_ld;
    for (uint32_t idx = threadIdx.x; idx < lane; idx += kThreads) {
        const uint32_t h = idx / head_dim;
        const uint32_t d = idx - h * head_dim;
        const size_t base = (((size_t)block * kv_heads + h) * block_size + off) * (2u * head_dim);
        kv_cache[base + d]            = gen_f32_to_f16(gen_bf2f(kr[idx]));
        kv_cache[base + head_dim + d] = gen_f32_to_f16(gen_bf2f(vr[idx]));
    }
}

__global__ void kv_store_fp8_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot_mapping, uint8_t* __restrict__ kv_cache,
    uint32_t head_dim, uint32_t kv_heads, uint32_t block_size, uint32_t n_blocks,
    uint32_t k_ld, uint32_t v_ld, float inv_ks, float inv_vs) {
    const uint32_t t = blockIdx.x;
    const int32_t slot = slot_mapping[t];
    if (slot < 0) return;
    const uint32_t block = (uint32_t)slot / block_size;
    const uint32_t off   = (uint32_t)slot - block * block_size;
    if (block >= n_blocks) return;
    const uint32_t lane = kv_heads * head_dim;
    const uint16_t* __restrict__ kr = k + (size_t)t * k_ld;
    const uint16_t* __restrict__ vr = v + (size_t)t * v_ld;
    for (uint32_t idx = threadIdx.x; idx < lane; idx += kThreads) {
        const uint32_t h = idx / head_dim;
        const uint32_t d = idx - h * head_dim;
        const size_t base = (((size_t)block * kv_heads + h) * block_size + off) * (2u * head_dim);
        kv_cache[base + d]            = gen_f32_to_e4m3(gen_bf2f(kr[idx]) * inv_ks);
        kv_cache[base + head_dim + d] = gen_f32_to_e4m3(gen_bf2f(vr[idx]) * inv_vs);
    }
}

extern "C" int gen_rad_kv_store(const RadArgs* a, RadStream s) {
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g);
    if (rc != RAD_OK) return rc;
    if (g.kv->dtype == RAD_F16) {
        const long long k_ld = g.k_ld ? g.k_ld : g.kv_heads * g.head_dim;
        const long long v_ld = g.v_ld ? g.v_ld : g.kv_heads * g.head_dim;
        return GEN_EMIT(s, kv_store_f16_kernel, dim3((uint32_t)g.T), dim3(kThreads), 0,
                        (const uint16_t*)gen_addr(g.k), (const uint16_t*)gen_addr(g.v),
                        (const int32_t*)gen_addr(g.sm), (uint16_t*)gen_addr(g.kv),
                        (uint32_t)g.head_dim, (uint32_t)g.kv_heads, (uint32_t)g.block_size,
                        (uint32_t)g.n_blocks, (uint32_t)k_ld, (uint32_t)v_ld);
    }
    if (g.kv->dtype == RAD_F8E4M3) {
        const double ks = gen_getf(a, "k_scale", 1.0);
        const double vs = gen_getf(a, "v_scale", 1.0);
        if (!(ks > 0.0) || !(vs > 0.0) || !std::isfinite(ks) || !std::isfinite(vs))
            return GEN_NO(RAD_E_INVAL);
        const float inv_ks = (float)(1.0 / ks);
        const float inv_vs = (float)(1.0 / vs);
        if (!std::isfinite(inv_ks) || !std::isfinite(inv_vs))
            return GEN_NO(RAD_E_INVAL);
        const long long k_ld = g.k_ld ? g.k_ld : g.kv_heads * g.head_dim;
        const long long v_ld = g.v_ld ? g.v_ld : g.kv_heads * g.head_dim;
        return GEN_EMIT(s, kv_store_fp8_kernel, dim3((uint32_t)g.T), dim3(kThreads), 0,
                        (const uint16_t*)gen_addr(g.k), (const uint16_t*)gen_addr(g.v),
                        (const int32_t*)gen_addr(g.sm), (uint8_t*)gen_addr(g.kv),
                        (uint32_t)g.head_dim, (uint32_t)g.kv_heads, (uint32_t)g.block_size,
                        (uint32_t)g.n_blocks, (uint32_t)k_ld, (uint32_t)v_ld,
                        inv_ks, inv_vs);
    }
    GEN_NEED(dt_bf16(g.kv));

    return kv_store_emit(gen_addr(g.k), gen_addr(g.v), gen_addr(g.sm), gen_addr(g.kv),
                         (int)g.T, (int)g.head_dim, (int)g.kv_heads, (int)g.block_size,
                         (int)g.n_blocks, (int)g.k_ld, (int)g.v_ld, (long)(uintptr_t)s,
                         gen_geti_or(a, "chain", 0) != 0 && g.T <= 64) == 0 ? RAD_OK
                                                                           : RAD_E_DEVICE;
}


static int kv_row_i8_geom(const RadArgs* a, const KvStoreGeom& g, KvRowI8* o) {
    const long long R = gen_geti_or(a, "rope_dim", 0), L = 2 * g.head_dim - R;
    if (R <= 0 || (R & 1) || L <= 0 || L % (long long)kKvRowI8Block)
        return GEN_NO(RAD_E_SHAPE);
    if (g.kv_heads != 1) return GEN_NO(RAD_E_UNSUPPORTED);
    o->L = (uint32_t)L; o->R = (uint32_t)R; o->half = (uint32_t)g.head_dim;
    o->row_bytes = (uint32_t)(L + 4 * (L / kKvRowI8Block) + 2 * R);
    if (g.kv->shape[3] != o->row_bytes) return GEN_NO(RAD_E_SHAPE);
    if (!gen_aligned(g.kv->data, 16)) return GEN_NO(RAD_E_ALIGN);
    o->k_ld = (uint32_t)(g.k_ld ? g.k_ld : g.head_dim);
    o->v_ld = (uint32_t)(g.v_ld ? g.v_ld : g.head_dim);
    return RAD_OK;
}

static int kv_store_i8_row_emit(const RadArgs* a, RadStream stream) {
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g, -1);
    if (rc != RAD_OK) return rc;
    if (g.kv->dtype != RAD_I8) return GEN_NO(RAD_E_DTYPE);
    KvRowI8 o{};
    const int grc = kv_row_i8_geom(a, g, &o);
    if (grc != RAD_OK) return grc;
    const bool chain = gen_geti_or(a, "chain", 0) != 0 && g.T <= 64;
    return GEN_EMIT(stream, (chain ? r4dchain_kv_store_i8_row : kv_store_i8_row_kernel),
                    dim3((uint32_t)g.T), dim3(kv_row_i8_threads()), 0,
                    (const uint16_t*)gen_addr(g.k), (const uint16_t*)gen_addr(g.v),
                    (const int32_t*)gen_addr(g.sm), (uint8_t*)gen_addr(g.kv),
                    (uint32_t)g.block_size, (uint32_t)g.n_blocks, o) == RAD_OK ? RAD_OK
                                                                               : RAD_E_DEVICE;
}

/* The int8 store: the cache's last extent is a token's row, 2 * head_dim + 4 bytes, or -- X-07 --
 * the rotated int8 latent row when `rope_dim` is given. */
extern "C" int gen_rad_kv_store_i8(const RadArgs* a, RadStream stream) {
    const long long rope_dim = gen_geti_or(a, "rope_dim", 0);
    if (rope_dim < 0) return GEN_NO(RAD_E_SHAPE);
    if (rope_dim > 0) return kv_store_i8_row_emit(a, stream);
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g, 32, 4);
    if (rc != RAD_OK) return rc;
    if (g.kv->dtype != RAD_I8) return GEN_NO(RAD_E_DTYPE);
    if (g.head_dim % 4 || g.head_dim > 1024) return GEN_NO(RAD_E_SHAPE);
    const long long k_ld = g.k_ld ? g.k_ld : g.kv_heads * g.head_dim;
    const long long v_ld = g.v_ld ? g.v_ld : g.kv_heads * g.head_dim;
    const uint32_t thr = (uint32_t)((g.head_dim + 31) / 32 * 32);
    const bool chain = gen_geti_or(a, "chain", 0) != 0 && g.T <= 64;
    return GEN_EMIT(stream, (chain ? r4dchain_kv_store_i8 : kv_store_i8_kernel),
                    dim3((uint32_t)g.T, (uint32_t)g.kv_heads), dim3(thr),
                    0, (const uint16_t*)gen_addr(g.k), (const uint16_t*)gen_addr(g.v),
                    (const int32_t*)gen_addr(g.sm), (uint8_t*)gen_addr(g.kv),
                    (uint32_t)g.head_dim, (uint32_t)g.kv_heads, (uint32_t)g.block_size,
                    (uint32_t)g.n_blocks, (uint32_t)k_ld, (uint32_t)v_ld) == RAD_OK ? RAD_OK
                                                                                    : RAD_E_DEVICE;
}


static int kv_store_streamed_i8(const RadArgs* a, RadStream stream);
extern "C" int gen_rad_kv_store_streamed(const RadArgs* a, RadStream stream) {
    const RadTensor* kvt = gen_opt(a, 3);
    if (kvt && kvt->dtype == RAD_I8) return kv_store_streamed_i8(a, stream);
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g);
    if (rc != RAD_OK) return rc;
    if (g.kv->dtype != RAD_BF16) return GEN_NO(RAD_E_UNSUPPORTED);
    if (g.head_dim % 4) return GEN_NO(RAD_E_SHAPE);

    const RadTensor* res  = gen_opt(a, 4);
    const RadTensor* host = gen_opt(a, 5);
    const RadTensor* sb   = gen_opt(a, 6);
    if (!res || !host) return GEN_NO(RAD_E_INVAL);
    if (res->dtype != RAD_I32 || !gen_contig(res)) return GEN_NO(RAD_E_STRIDE);
    if (host->dtype != RAD_U8 || !gen_contig(host) || host->rank != 2)
        return GEN_NO(RAD_E_STRIDE);
    if (sb && (sb->dtype != RAD_I32 || !gen_contig(sb))) return GEN_NO(RAD_E_STRIDE);

    const long long row    = g.kv_heads * g.block_size * 2 * g.head_dim * 2;
    const long long blocks = host->shape[0], slots = g.kv->shape[0];
    if (blocks <= 0 || slots <= 0 || row <= 0) return GEN_NO(RAD_E_SHAPE);
    if (host->shape[1] != row || host->stride[0] != row) return GEN_NO(RAD_E_STRIDE);
    if (gen_numel(res) < blocks) return GEN_NO(RAD_E_SHAPE);
    if (sb && gen_numel(sb) < slots) return GEN_NO(RAD_E_SHAPE);

    const long long k_ld = g.k_ld ? g.k_ld : g.kv_heads * g.head_dim;
    const long long v_ld = g.v_ld ? g.v_ld : g.kv_heads * g.head_dim;
    return GEN_EMIT(stream, kv_store_streamed_bf16_kernel, dim3((uint32_t)g.T), dim3(kThreads),
                    0, (const uint16_t*)gen_addr(g.k), (const uint16_t*)gen_addr(g.v),
                    (const int32_t*)gen_addr(g.sm), (uint8_t*)gen_addr(g.kv),
                    (int32_t*)gen_addr(res), (uint8_t*)gen_addr(host),
                    (int32_t*)(sb ? gen_addr(sb) : 0),
                    (uint32_t)g.head_dim, (uint32_t)g.kv_heads, (uint32_t)g.block_size,
                    (uint32_t)blocks, (uint32_t)slots, (uint32_t)k_ld, (uint32_t)v_ld) == RAD_OK
        ? RAD_OK : RAD_E_DEVICE;
}
/* The same into the int8 cache: kv_store_i8's workgroup, a head's dims one a lane, and a row of
 * 2 * head_dim + 4 bytes in both planes. */
static int kv_store_streamed_i8(const RadArgs* a, RadStream stream) {
    const long long rope_dim = gen_geti_or(a, "rope_dim", 0);
    if (rope_dim < 0) return GEN_NO(RAD_E_SHAPE);
    if (rope_dim > 0) {
        KvStoreGeom g{};
        const int rc = kv_store_geom(a, &g, -1);
        if (rc != RAD_OK) return rc;
        KvRowI8 o{};
        const int grc = kv_row_i8_geom(a, g, &o);
        if (grc != RAD_OK) return grc;
        const RadTensor* res  = gen_opt(a, 4);
        const RadTensor* host = gen_opt(a, 5);
        const RadTensor* sb   = gen_opt(a, 6);
        if (!res || !host) return GEN_NO(RAD_E_INVAL);
        if (res->dtype != RAD_I32 || !gen_contig(res)) return GEN_NO(RAD_E_STRIDE);
        if (host->dtype != RAD_U8 || !gen_contig(host) || host->rank != 2)
            return GEN_NO(RAD_E_STRIDE);
        if (sb && (sb->dtype != RAD_I32 || !gen_contig(sb))) return GEN_NO(RAD_E_STRIDE);
        if (!gen_aligned(host->data, 16)) return GEN_NO(RAD_E_ALIGN);
        const long long row    = g.block_size * o.row_bytes;
        const long long blocks = host->shape[0], slots = g.kv->shape[0];
        if (blocks <= 0 || slots <= 0 || row <= 0) return GEN_NO(RAD_E_SHAPE);
        if (host->shape[1] != row || host->stride[0] != row) return GEN_NO(RAD_E_STRIDE);
        if (gen_numel(res) < blocks) return GEN_NO(RAD_E_SHAPE);
        if (sb && gen_numel(sb) < slots) return GEN_NO(RAD_E_SHAPE);
        return GEN_EMIT(stream, kv_store_streamed_i8_row_kernel, dim3((uint32_t)g.T),
                        dim3(kv_row_i8_threads()), 0, (const uint16_t*)gen_addr(g.k),
                        (const uint16_t*)gen_addr(g.v), (const int32_t*)gen_addr(g.sm),
                        (uint8_t*)gen_addr(g.kv), (int32_t*)gen_addr(res),
                        (uint8_t*)gen_addr(host), (int32_t*)(sb ? gen_addr(sb) : 0),
                        (uint32_t)g.block_size, (uint32_t)blocks,
                        (uint32_t)slots, o) == RAD_OK ? RAD_OK : RAD_E_DEVICE;
    }
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g, 32, 4);
    if (rc != RAD_OK) return rc;
    if (g.head_dim % 4 || g.head_dim > 1024) return GEN_NO(RAD_E_SHAPE);
    const RadTensor* res  = gen_opt(a, 4);
    const RadTensor* host = gen_opt(a, 5);
    const RadTensor* sb   = gen_opt(a, 6);
    if (!res || !host) return GEN_NO(RAD_E_INVAL);
    if (res->dtype != RAD_I32 || !gen_contig(res)) return GEN_NO(RAD_E_STRIDE);
    if (host->dtype != RAD_U8 || !gen_contig(host) || host->rank != 2)
        return GEN_NO(RAD_E_STRIDE);
    if (sb && (sb->dtype != RAD_I32 || !gen_contig(sb))) return GEN_NO(RAD_E_STRIDE);
    const long long row    = g.kv_heads * g.block_size * (2 * g.head_dim + 4);
    const long long blocks = host->shape[0], slots = g.kv->shape[0];
    if (blocks <= 0 || slots <= 0 || row <= 0) return GEN_NO(RAD_E_SHAPE);
    if (host->shape[1] != row || host->stride[0] != row) return GEN_NO(RAD_E_STRIDE);
    if (gen_numel(res) < blocks) return GEN_NO(RAD_E_SHAPE);
    if (sb && gen_numel(sb) < slots) return GEN_NO(RAD_E_SHAPE);
    const long long k_ld = g.k_ld ? g.k_ld : g.kv_heads * g.head_dim;
    const long long v_ld = g.v_ld ? g.v_ld : g.kv_heads * g.head_dim;
    return GEN_EMIT(stream, kv_store_streamed_i8_kernel, dim3((uint32_t)g.T, (uint32_t)g.kv_heads),
                    dim3((uint32_t)((g.head_dim + 31) / 32 * 32)), 0,
                    (const uint16_t*)gen_addr(g.k), (const uint16_t*)gen_addr(g.v),
                    (const int32_t*)gen_addr(g.sm), (uint8_t*)gen_addr(g.kv),
                    (int32_t*)gen_addr(res), (uint8_t*)gen_addr(host),
                    (int32_t*)(sb ? gen_addr(sb) : 0),
                    (uint32_t)g.head_dim, (uint32_t)g.kv_heads, (uint32_t)g.block_size,
                    (uint32_t)blocks, (uint32_t)slots, (uint32_t)k_ld,
                    (uint32_t)v_ld) == RAD_OK ? RAD_OK : RAD_E_DEVICE;
}

