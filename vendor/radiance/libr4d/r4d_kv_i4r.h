// r4d_kv_i4r.h - the rotated KV caches (kv-cache-dtype i4r, i6r) on the device: the store's
// rotate-and-quantise of one head in one wave, and the two transforms a reader applies once a
// query half and once an output half.
//
// The format is abi/rad_kv_i4r.h's: y = H D x / sqrt(HD) at 4 or 6 bits, a midrise code against
// one f16 scale, the scale the least-error of sixteen clipping candidates. rad_kvr_quant fixes
// every rounding and the order of every sum; quant<> below reproduces them, so a store built on
// it writes the host codec's bytes (tests/r4d_emu/test_kvi6r holds the int6 store to
// rad_kvr_put_rot byte for byte, as r4d_selftest holds the int4 one):
//
//   - lane l holds elements l*VPL .. l*VPL + VPL - 1 (VPL = HD / 32), r4d_fwht_wave's map, whose
//     stages run by ascending stride as rad_kv_i4r_wht's do; a butterfly's two results are the
//     same bits on either side of a lane exchange;
//   - the normalisation is one f32 multiply by the host's 1 / sqrtf(HD), passed in;
//   - a candidate's error is fmaf(c + 0.5, s, -y) squared and added by fmaf in element order
//     within the lane, then summed over lanes by an xor butterfly 1, 2, 4, 8, 16 (r4d_wave_sum
//     runs it the other way, so it is not used here); every lane then holds the same total;
//   - the scale is f32 -> f16 round-to-nearest-even, its reciprocal one IEEE division, a code
//     floor(y * inv) clamped to -8..7 at 4 bits and -32..31 at 6.
//
// The sign table is abi/rad_kv_i4r.h's RAD_KV_I4R_SIGNS, restated as a constant the device code
// can index; the byte equality test is what checks the two agree.
//
// A reader holds one half of a latent per sixteen lanes, sixteen contiguous values a lane (the
// attention map below), where the store holds a whole head per wave, VPL a lane. Both are the
// same transform: r4d_fwht.h shows why any (VPL, LPG) with the same product gives the same bits.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include "r4d_common.h"
#include "r4d_fwht.h"

namespace r4d_i4r {

constexpr uint32_t kSigns[8] = {
    0xa80e5d37u, 0xa09eeca0u, 0x74da0220u, 0x1e739660u,
    0x63a4ec35u, 0x42061f18u, 0x392919a2u, 0xb850ed2eu
};
constexpr int kCands = 16;
// Candidate j's multiplier on the absmax at code width BITS, as the host computes it
// (rad_kvr_cand): (32 - j) / 240 at 4 bits, (128 - j) / 4032 at 6.
template <int BITS>
__device__ __forceinline__ float cand(int j) {
    if constexpr (BITS == 6) return (float)(128 - j) / 4032.0f;
    else                     return (float)(32 - j) / 240.0f;
}
// The scale's ceiling (rad_kvr_smax) and the code range.
template <int BITS> constexpr float kSmax = BITS == 6 ? 2048.0f : 8192.0f;
template <int BITS> constexpr float kCmin = BITS == 6 ? -32.0f : -8.0f;
template <int BITS> constexpr float kCmax = BITS == 6 ? 31.0f : 7.0f;

// The sign bits of elements [e0, e0 + n), n <= 32 and e0 a multiple of n.
__host__ __device__ __forceinline__ uint32_t sign_bits(int e0, int n) {
    const uint32_t w = kSigns[e0 >> 5] >> (e0 & 31);
    return n >= 32 ? w : (w & ((1u << n) - 1u));
}

// Flip element j of a lane's VPL values where bit j of `bits` is set (an exact negation).
template <int VPL>
__device__ __forceinline__ void flip(float* v, uint32_t bits) {
#pragma unroll
    for (int j = 0; j < VPL; ++j)
        v[j] = __uint_as_float(__float_as_uint(v[j]) ^ (((bits >> j) & 1u) << 31));
}

// Element e's (0..15 within its sixteen-element chunk) bit in the chunk's high-pair word
// (abi/rad_kv_i4r.h, rad_kvr_hi_byte / _shift).
__device__ __forceinline__ constexpr int hi_bit(int e) {
    return 8 * ((e & 7) >> 1) + 4 * ((e >> 3) & 1) + 2 * (e & 1);
}

// One head, in the wave's lanes VPL a lane, in the model's basis: rotated in place (y = R x) and
// quantised at BITS (4 or 6). Returns the f16 scale; `lo` gets the lane's VPL low nibbles, element
// l*VPL + j at bits 4j..4j+3; at 6 bits `hi` gets the lane's high pairs at their places in their
// chunk's word (hi_bit), zeros elsewhere (put_hi ORs the lanes of a chunk). Every lane of the wave
// must call it.
// `rot` 0 skips the rotation (the ablation switch, abi/rad_kv_i4r.h): the head is quantised as it is.
template <int HD, int BITS = 4>
__device__ __forceinline__ uint16_t quant(float (&v)[HD / 32], int lane, float nrm, int rot,
                                          uint32_t* lo, uint32_t* hi = nullptr) {
    constexpr int VPL = HD / 32;
    static_assert(HD >= 32 && HD <= 256 && (HD & (HD - 1)) == 0, "a head the format defines");
    static_assert(BITS == 4 || BITS == 6, "the rotated caches' code widths");
    if (rot) {
        flip<VPL>(v, sign_bits(lane * VPL, VPL));
        r4d_fwht_wave<HD>(v, lane);
#pragma unroll
        for (int j = 0; j < VPL; ++j) v[j] = v[j] * nrm;
    }
    float am = 0.0f;
#pragma unroll
    for (int j = 0; j < VPL; ++j) am = fmaxf(am, fabsf(v[j]));
    am = r4d_wave_max(am);
    float best_s = 0.0f, best_e = 0.0f;
    uint16_t best_h = 0;
#pragma unroll 1
    for (int c = 0; c < kCands; ++c) {
        const float sf = fminf(am * cand<BITS>(c), kSmax<BITS>);
        const __fp16 sh = (__fp16)sf;
        const float s = (float)sh, inv = s > 0.0f ? 1.0f / s : 0.0f;
        float e = 0.0f;
#pragma unroll
        for (int j = 0; j < VPL; ++j) {
            float d = -v[j];
            if (s > 0.0f) {
                const float q = fminf(fmaxf(floorf(v[j] * inv), kCmin<BITS>), kCmax<BITS>);
                d = fmaf(q + 0.5f, s, -v[j]);
            }
            e = fmaf(d, d, e);
        }
        e = e + r4d_xor_lane<1>(e);
        e = e + r4d_xor_lane<2>(e);
        e = e + r4d_xor_lane<4>(e);
        e = e + r4d_xor_lane<8>(e);
        e = e + r4d_xor_lane<16>(e);
        if (c == 0 || e < best_e) { best_e = e; best_s = s; best_h = __builtin_bit_cast(uint16_t, sh); }
    }
    const float inv = best_s > 0.0f ? 1.0f / best_s : 0.0f;
    uint32_t w = 0, wh = 0;
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        const int q = best_s > 0.0f
                    ? (int)fminf(fmaxf(floorf(v[j] * inv), kCmin<BITS>), kCmax<BITS>) : 0;
        w |= ((uint32_t)q & 15u) << (4 * j);
        if constexpr (BITS == 6) wh |= (((uint32_t)q >> 4) & 3u) << hi_bit((lane * VPL + j) & 15);
    }
    *lo = w;
    if constexpr (BITS == 6) *hi = wh;
    return best_h;
}

// A lane's VPL nibbles to its bytes of a code plane (VPL / 2 bytes at `dst`, 2-byte aligned at
// VPL 4, 4-byte at VPL 8).
template <int VPL>
__device__ __forceinline__ void put_codes(uint8_t* dst, uint32_t w) {
    static_assert(VPL >= 2, "put_codes requires HD >= 64 (VPL >= 2)");
    if constexpr (VPL == 8)      *(uint32_t*)dst = w;
    else if constexpr (VPL == 4) *(uint16_t*)dst = (uint16_t)w;
    else                         *dst = (uint8_t)w;
}
// The wave's high pairs (quant's `hi`) to a half's high-pair plane at `plane` (HD / 4 bytes, 4-byte
// aligned): the 16 / VPL lanes of a chunk OR their words by an xor butterfly, and the chunk's first
// lane stores the dword. Every lane of the wave must call it.
template <int VPL>
__device__ __forceinline__ void put_hi(uint8_t* plane, uint32_t w, int lane) {
    constexpr int G = 16 / VPL;
    if constexpr (G >= 2)  w |= r4d_xor_lane_u32<1>(w);
    if constexpr (G >= 4)  w |= r4d_xor_lane_u32<2>(w);
    if constexpr (G >= 8)  w |= r4d_xor_lane_u32<4>(w);
    if constexpr (G >= 16) w |= r4d_xor_lane_u32<8>(w);
    if ((lane & (G - 1)) == 0) *(uint32_t*)(plane + 4 * (lane / G)) = w;
}

// One head's K (half 0) or V (half 1), held VPL = HD / 32 a lane in the model's basis, rotated
// (`rot`), quantised at BITS and written into each of the token rows at `r0` and `r1` (null: none;
// a streamed store's mirror and ring), at the format's offsets (rad_kvr_lo_off, _hi_off,
// _scale_off). The two store kernels and the folded prologue stores share it, so their bytes are
// the codec's by one path. Every lane of the wave must call it (the row pointers may differ only
// uniformly).
template <int HD, int BITS>
__device__ __forceinline__ void store_head(float (&x)[HD / 32], int lane, int half, float nrm,
                                           int rot, uint8_t* r0, uint8_t* r1) {
    constexpr int VPL = HD / 32;
    uint32_t w = 0, wh = 0;
    const uint16_t sc = quant<HD, BITS>(x, lane, nrm, rot, &w, &wh);
    constexpr size_t SOFF = (size_t)HD * BITS / 4;
    const size_t lo = (size_t)half * (HD / 2) + (size_t)lane * (VPL / 2);
    const size_t hp = (size_t)HD + (size_t)half * (HD / 4);
    uint8_t* rows[2] = { r0, r1 };
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint8_t* r = rows[i];
        if (!r) continue;
        put_codes<VPL>(r + lo, w);
        if constexpr (BITS == 6) put_hi<VPL>(r + hp, wh, lane);
        if (lane == 0) *(uint16_t*)(r + SOFF + 2 * half) = sc;
    }
}

// ---- the attention side --------------------------------------------------------------------
//
// A query row's or an output row's 256 values in the attention kernels' fragment map: lane (c, h)
// (h = lane >> 4) holds dims 16 t + 8 h + e of its row for t = 0..15, e = 0..7, as v[8 t + e]. The
// index's bits 0-2 are e, bit 3 is h (the lane sixteen away), bits 4-7 are t, so the transform is
// in-lane butterflies over e and t and one exchange with lane ^ 16. Stages by ascending stride.
// Unnormalised; the caller folds 1 / 16.
__device__ __forceinline__ void wht256_frag(float (&v)[128], int lane) {
    // strides 1, 2, 4: over e
#pragma unroll
    for (int st = 1; st < 8; st <<= 1)
#pragma unroll
        for (int t = 0; t < 16; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e)
                if ((e & st) == 0) {
                    const float a = v[8 * t + e], b = v[8 * t + e + st];
                    v[8 * t + e] = a + b;
                    v[8 * t + e + st] = a - b;
                }
    // stride 8: bit 3 is the lane's h, the partner lane ^ 16
    {
        const uint32_t sm = (lane & 16) ? 0x80000000u : 0u;
#pragma unroll
        for (int i = 0; i < 128; ++i) {
            const float o = r4d_xor_lane<16>(v[i]);
            v[i] = __uint_as_float(__float_as_uint(v[i]) ^ sm) + o;
        }
    }
    // strides 16 .. 128: over t
#pragma unroll
    for (int st = 1; st < 16; st <<= 1)
#pragma unroll
        for (int t = 0; t < 16; ++t)
            if ((t & st) == 0)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float a = v[8 * t + e], b = v[8 * (t + st) + e];
                    v[8 * t + e] = a + b;
                    v[8 * (t + st) + e] = a - b;
                }
}
// The sign bits of the lane's 128 dims in that map: bit 8 t + e is dim 16 t + 8 h + e.
__device__ __forceinline__ bool frag_flip(int t, int e, int h) {
    const int d = 16 * t + 8 * h + e;
    return (kSigns[d >> 5] >> (d & 31)) & 1u;
}
// y = R x for a 256-wide row in the fragment map (the query's rotation).
__device__ __forceinline__ void rot256_frag(float (&v)[128], int lane) {
    const int h = (lane >> 4) & 1;
#pragma unroll
    for (int t = 0; t < 16; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e)
            if (frag_flip(t, e, h)) v[8 * t + e] = -v[8 * t + e];
    wht256_frag(v, lane);
#pragma unroll
    for (int i = 0; i < 128; ++i) v[i] = v[i] * 0.0625f;
}
// The query's rotation straight into f16 fragments, for the attention kernels' query load: the row
// at `qp` (bf16, 256 dims), lane (c, h) taking dims 16 t + 8 h + e. Stages 1-8 (over e and the lane
// pair) run in f32 a fragment at a time, then the row is scaled by `mul` / 16 and packed to f16,
// and stages 16-128 (over t) run on the packed pairs: 64 VGPRs live instead of 128, which kept the
// prefill kernel from spilling. The f16 sums add four roundings of 2^-11 relative to the f16 query
// the kernel used anyway, far below the 4-bit key's error. w[t] holds fragment t's dims (2k, 2k+1)
// in dword k, D::mk's order.
__device__ __forceinline__ void rot256_frag_pk(const uint16_t* qp, int lane, float mul,
                                               uint32_t (&w)[16][4]) {
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    const int h = (lane >> 4) & 1;
    const uint32_t sm = h ? 0x80000000u : 0u;
    const float s = mul * 0.0625f;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        const uint2 l0 = *(const uint2*)(qp + 16 * t + 8 * h);
        const uint2 h0 = *(const uint2*)(qp + 16 * t + 8 * h + 4);
        const uint32_t ww[4] = { l0.x, l0.y, h0.x, h0.y };
        float x[8];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            x[2 * e]     = __builtin_bit_cast(float, ww[e] << 16);
            x[2 * e + 1] = __builtin_bit_cast(float, ww[e] & 0xffff0000u);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e)
            if (frag_flip(t, e, h)) x[e] = -x[e];
#pragma unroll
        for (int st = 1; st < 8; st <<= 1)
#pragma unroll
            for (int e = 0; e < 8; ++e)
                if ((e & st) == 0) {
                    const float a = x[e], b = x[e + st];
                    x[e] = a + b;
                    x[e + st] = a - b;
                }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float o = r4d_xor_lane<16>(x[e]);
            x[e] = (__uint_as_float(__float_as_uint(x[e]) ^ sm) + o) * s;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const h2 p = { (_Float16)x[2 * k], (_Float16)x[2 * k + 1] };
            w[t][k] = __builtin_bit_cast(uint32_t, p);
        }
    }
#pragma unroll
    for (int st = 1; st < 16; st <<= 1)
#pragma unroll
        for (int t = 0; t < 16; ++t)
            if ((t & st) == 0)
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const h2 a = __builtin_bit_cast(h2, w[t][k]), b = __builtin_bit_cast(h2, w[t + st][k]);
                    w[t][k] = __builtin_bit_cast(uint32_t, a + b);
                    w[t + st][k] = __builtin_bit_cast(uint32_t, a - b);
                }
}
// x = R^T y for a 256-wide row in the fragment map (the output's un-rotation).
__device__ __forceinline__ void unrot256_frag(float (&v)[128], int lane) {
    const int h = (lane >> 4) & 1;
    wht256_frag(v, lane);
#pragma unroll
    for (int t = 0; t < 16; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[8 * t + e] = v[8 * t + e] * 0.0625f;
            if (frag_flip(t, e, h)) v[8 * t + e] = -v[8 * t + e];
        }
}
// x = R^T y for a row held lane-major, VPL = HD / 32 a lane (the vectorised merge's map).
template <int HD>
__device__ __forceinline__ void unrot_wave(float (&v)[HD / 32], int lane) {
    constexpr int VPL = HD / 32;
    r4d_fwht_wave<HD>(v, lane);
    const float nrm = HD == 256 ? 0.0625f : HD == 64 ? 0.125f : 1.0f / sqrtf((float)HD);
#pragma unroll
    for (int j = 0; j < VPL; ++j) v[j] = v[j] * nrm;
    flip<VPL>(v, sign_bits(lane * VPL, VPL));
}

// ---- the reader -------------------------------------------------------------------------------
//
// A latent of 512 is two 256-wide halves, each rotated on its own and coded against its own scale;
// an attention over it holds one half per sixteen lanes, sixteen contiguous values a lane, so a
// lane's columns are `16 * (lane & 15)` .. + 15 of latent half `lane >> 4`. A 6-bit row puts a
// half's nibbles in bytes [half * HD/2, half * HD/2 + HD/2) and its high pairs in
// [HD + half * HD/4, + HD/4), a dword a sixteen-element chunk (rad_kvr_hi_byte / _shift), so a
// lane reads two nibble dwords and one high-pair dword.
//
// Sixteen contiguous elements of a 6-bit half from its two nibble dwords and the chunk's high-pair
// dword, as rad_kvr_level's value: ((float)c + 0.5f) * s, one rounding.
__device__ __forceinline__ void get6x16(uint32_t lo0, uint32_t lo1, uint32_t hb, float s,
                                        float (&v)[16]) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int sh = 8 * (j >> 1) + 2 * (j & 1);
        const uint32_t u0 = ((lo0 >> (4 * j)) & 15u) | (((hb >> sh) & 3u) << 4);
        const uint32_t u1 = ((lo1 >> (4 * j)) & 15u) | (((hb >> (sh + 4)) & 3u) << 4);
        v[j]     = ((float)(u0 >= 32u ? (int)u0 - 64 : (int)u0) + 0.5f) * s;
        v[8 + j] = ((float)(u1 >= 32u ? (int)u1 - 64 : (int)u1) + 0.5f) * s;
    }
}

// y = R x (rad_kv_i4r_fwd) for a block held VPL values a lane over LPG lanes, lane-major, in
// place; `nrm` is 1 / sqrt(VPL * LPG) as f32 (rad_kv_i4r_norm).
template <int VPL, int LPG>
__device__ __forceinline__ void rot_on(float (&v)[VPL], int lane, float nrm) {
    flip<VPL>(v, sign_bits((lane & (LPG - 1)) * VPL, VPL));
    r4d_fwht_part<VPL, LPG>(v, lane);
#pragma unroll
    for (int j = 0; j < VPL; ++j) v[j] = v[j] * nrm;
}
// x = R^T y for the same block (rad_kv_i4r_inv: transform, normalise, flip).
template <int VPL, int LPG>
__device__ __forceinline__ void unrot_on(float (&v)[VPL], int lane, float nrm) {
    r4d_fwht_part<VPL, LPG>(v, lane);
#pragma unroll
    for (int j = 0; j < VPL; ++j) v[j] = v[j] * nrm;
    flip<VPL>(v, sign_bits((lane & (LPG - 1)) * VPL, VPL));
}
// The same two transforms under a per-lane bit (`on`): `mask` is the wave's RADIANCE_KV_I4R_ROTATE
// value, and 3 -- the deployment -- runs the plain path above. Any other mask may rotate one block
// of a wave and not another (the switch's two bits are K's and V's), so the wave-wide stages run
// either way and the result is selected per lane: diverging a wave at a lane exchange is undefined.
template <int VPL, int LPG>
__device__ __forceinline__ void rot_half(float (&v)[VPL], int lane, float nrm, int mask, int on) {
    if (mask == 3) { rot_on<VPL, LPG>(v, lane, nrm); return; }
    float x[VPL];
#pragma unroll
    for (int j = 0; j < VPL; ++j) x[j] = v[j];
    flip<VPL>(v, on ? sign_bits((lane & (LPG - 1)) * VPL, VPL) : 0u);
    r4d_fwht_part<VPL, LPG>(v, lane);
#pragma unroll
    for (int j = 0; j < VPL; ++j) v[j] = on ? v[j] * nrm : x[j];
}
template <int VPL, int LPG>
__device__ __forceinline__ void unrot_half(float (&v)[VPL], int lane, float nrm, int mask, int on) {
    if (mask == 3) { unrot_on<VPL, LPG>(v, lane, nrm); return; }
    float x[VPL];
#pragma unroll
    for (int j = 0; j < VPL; ++j) x[j] = v[j];
    r4d_fwht_part<VPL, LPG>(v, lane);
    for (int j = 0; j < VPL; ++j) v[j] = v[j] * nrm;
    flip<VPL>(v, on ? sign_bits((lane & (LPG - 1)) * VPL, VPL) : 0u);
#pragma unroll
    for (int j = 0; j < VPL; ++j) v[j] = on ? v[j] : x[j];
}

}  // namespace r4d_i4r
