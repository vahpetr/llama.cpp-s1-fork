// r3d_kv_i4r.h - the rotated int4 / int6 KV cache (kv-cache-dtype i4r, i6r) on gfx11: the store's
// rotate-and-quantise of one head in one wave, and the two transforms an attention over the cache
// applies once a (token, head) row: the query's rotation and the output's un-rotation.
//
// The format is abi/rad_kv_i4r.h's. The store half is libr4d/r4d_kv_i4r.h's quant / store_head on
// libr3d's wave helpers (r3dh_fwht_wave, r3dh_xor_lane, r3dh_wave_max), unchanged in every rounding
// and every sum's order, so the store writes libref's bytes (r3d_selftest holds it to that, byte for
// byte). Lane l holds elements l*VPL .. l*VPL + VPL - 1 (VPL = HD / 32), r3dh_fwht_wave's map.
//
// The attention half differs from libr4d's: a gfx11 WMMA operand lane holds a whole 16-dim run of
// its row (lanes 16-31 repeat lanes 0-15), where gfx12's holds eight dims and its partner sixteen
// lanes away the other eight. So the query's rotation here needs no lane exchange at all: every
// butterfly is inside the lane, the one stage a lane's runs do not cover taken by reading the
// partner run from memory (rot256_q_runs below). The decode's un-rotation runs in the split-KV
// merge on the lane-major map (unrot_wave), as libr4d's does; the prefill's in its accumulator
// before the store (unrot256_acc), as libr4d's prefill does.
//
// Do not include r3d_common.h or r3d_fwht.h here (they clash with r3dh_common.h); the paged
// attention units include r3dh_common.h and r3dh_fwht.h before this header.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace r3d_i4r {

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
// Element d's sign bit.
__host__ __device__ __forceinline__ bool sign_bit(int d) {
    return (kSigns[d >> 5] >> (d & 31)) & 1u;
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
// must call it. `rot` 0 skips the rotation (the ablation switch, abi/rad_kv_i4r.h).
template <int HD, int BITS = 4>
__device__ __forceinline__ uint16_t quant(float (&v)[HD / 32], int lane, float nrm, int rot,
                                          uint32_t* lo, uint32_t* hi = nullptr) {
    constexpr int VPL = HD / 32;
    static_assert(HD >= 32 && HD <= 256 && (HD & (HD - 1)) == 0, "a head the format defines");
    static_assert(BITS == 4 || BITS == 6, "the rotated caches' code widths");
    if (rot) {
        flip<VPL>(v, sign_bits(lane * VPL, VPL));
        r3dh_fwht_wave<HD>(v, lane);
#pragma unroll
        for (int j = 0; j < VPL; ++j) v[j] = v[j] * nrm;
    }
    float am = 0.0f;
#pragma unroll
    for (int j = 0; j < VPL; ++j) am = fmaxf(am, fabsf(v[j]));
    am = r3dh_wave_max(am);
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
        e = e + r3dh_xor_lane<1>(e);
        e = e + r3dh_xor_lane<2>(e);
        e = e + r3dh_xor_lane<4>(e);
        e = e + r3dh_xor_lane<8>(e);
        e = e + r3dh_xor_lane<16>(e);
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

// A lane's VPL nibbles to its bytes of a code plane (VPL / 2 bytes at `dst`).
template <int VPL>
__device__ __forceinline__ void put_codes(uint8_t* dst, uint32_t w) {
    static_assert(VPL >= 2, "put_codes requires HD >= 64 (VPL >= 2)");
    if constexpr (VPL == 8)      *(uint32_t*)dst = w;
    else if constexpr (VPL == 4) *(uint16_t*)dst = (uint16_t)w;
    else                         *dst = (uint8_t)w;
}
// The wave's high pairs (quant's `hi`) to a half's high-pair plane at `plane` (HD / 4 bytes): the
// 16 / VPL lanes of a chunk OR their words by an xor butterfly, and the chunk's first lane stores
// the dword. Every lane of the wave must call it.
template <int VPL>
__device__ __forceinline__ void put_hi(uint8_t* plane, uint32_t w, int lane) {
    constexpr int G = 16 / VPL;
    if constexpr (G >= 2)  w |= r3dh_xor_lane_u32<1>(w);
    if constexpr (G >= 4)  w |= r3dh_xor_lane_u32<2>(w);
    if constexpr (G >= 8)  w |= r3dh_xor_lane_u32<4>(w);
    if constexpr (G >= 16) w |= r3dh_xor_lane_u32<8>(w);
    if ((lane & (G - 1)) == 0) *(uint32_t*)(plane + 4 * (lane / G)) = w;
}

// One head's K (half 0) or V (half 1), held VPL = HD / 32 a lane in the model's basis, rotated
// (`rot`), quantised at BITS and written into each of the token rows at `r0` and `r1` (null: none;
// a streamed store's mirror and ring), at the format's offsets. Every lane of the wave must call it.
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

// ---- the attention side ---------------------------------------------------------------------
//
// The query's rotation on the gfx11 wave matrix, where a lane (c, h) holds whole 16-dim runs of
// query row c: y = H D q / 16, read straight from the bf16 row `qp`. Run t of this lane starts at
// dim STEP t + (hi ? PAIR : 0); dim bit log2(PAIR) is the one the lane's runs do not cover, so H's
// butterfly over it pairs each run with the one PAIR dims away. Each lane reads its own run and that
// partner (the query is a few KiB, in cache) and takes that stage first: z = a + b for the low run,
// a - b for the high (a the low dim, b the high). H's stages commute, so the remaining strides
// (1-8 within a run, then across the eight runs, whose start bits are the dims' other bits) are all
// in the lane. Strides 1-8 run in f32 a run at a time, then the run is scaled by `mul` / 16 and
// packed to f16; the strides across runs run on the packed pairs (libr4d's rot256_frag_pk does the
// same, for the same VGPR reason). w[t] holds run t's dims (2k, 2k+1) in dword k, the order D::mk
// takes.
//   decode, split-D (r3dh_dec_ds(256) == 2): STEP 16, PAIR 128, hi = the wave's dim half `dh`;
//   prefill, the query held once (QX): STEP 32, PAIR 16, hi = the lane half `h` (fragment i is
//   run 2 i + h).
template <int STEP, int PAIR>
__device__ __forceinline__ void rot256_q_runs(const uint16_t* qp, int hi, float mul,
                                              uint32_t (&w)[8][8]) {
    static_assert((8 * STEP == 256 && PAIR < STEP) || 8 * STEP == PAIR, "eight runs and their pairs cover 256");
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    const float s = mul * 0.0625f;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int d0 = STEP * t;                    // the low run; the high is d0 + PAIR
        float a[16], b[16];
        const uint4 a0 = *(const uint4*)(qp + d0),        a1 = *(const uint4*)(qp + d0 + 8);
        const uint4 b0 = *(const uint4*)(qp + d0 + PAIR), b1 = *(const uint4*)(qp + d0 + PAIR + 8);
        const uint32_t aw[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
        const uint32_t bw[8] = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w };
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            a[2 * k]     = __builtin_bit_cast(float, aw[k] << 16);
            a[2 * k + 1] = __builtin_bit_cast(float, aw[k] & 0xffff0000u);
            b[2 * k]     = __builtin_bit_cast(float, bw[k] << 16);
            b[2 * k + 1] = __builtin_bit_cast(float, bw[k] & 0xffff0000u);
        }
        float z[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            const float x0 = sign_bit(d0 + e)        ? -a[e] : a[e];
            const float x1 = sign_bit(d0 + PAIR + e) ? -b[e] : b[e];
            z[e] = hi ? x0 - x1 : x0 + x1;
        }
#pragma unroll
        for (int st = 1; st < 16; st <<= 1)
#pragma unroll
            for (int e = 0; e < 16; ++e)
                if ((e & st) == 0) {
                    const float p = z[e], q = z[e + st];
                    z[e] = p + q;
                    z[e + st] = p - q;
                }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const h2 p = { (_Float16)(z[2 * k] * s), (_Float16)(z[2 * k + 1] * s) };
            w[t][k] = __builtin_bit_cast(uint32_t, p);
        }
    }
#pragma unroll
    for (int st = 1; st < 8; st <<= 1)
#pragma unroll
        for (int t = 0; t < 8; ++t)
            if ((t & st) == 0)
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const h2 p = __builtin_bit_cast(h2, w[t][k]), q = __builtin_bit_cast(h2, w[t + st][k]);
                    w[t][k] = __builtin_bit_cast(uint32_t, p + q);
                    w[t + st][k] = __builtin_bit_cast(uint32_t, p - q);
                }
}
__device__ __forceinline__ void rot256_q_ds2(const uint16_t* qp, int dh, float mul,
                                             uint32_t (&w)[8][8]) {
    rot256_q_runs<16, 128>(qp, dh, mul, w);
}

// x = R^T y over the prefill's f32 accumulator on the gfx11 wave matrix: lane (c, h) holds
// acc[dt][e] = row c's dim 16 dt + 2 e + h (sixteen fragments of eight), the partner lane (h ^ 1)
// the other parity. H's stride-1 stage crosses the lane halves (xor 16); strides 2-8 are e's bits
// and 16-128 dt's. Then / 16 and the signs. In place, every step f32: the caller rounds once.
template <typename V8>
__device__ __forceinline__ void unrot256_acc(V8 (&acc)[16], int h) {
#pragma unroll
    for (int dt = 0; dt < 16; ++dt)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float v = acc[dt][e], p = r3dh_xor_lane<16>(v);
            acc[dt][e] = h ? p - v : v + p;
        }
#pragma unroll
    for (int st = 1; st < 8; st <<= 1)
#pragma unroll
        for (int dt = 0; dt < 16; ++dt)
#pragma unroll
            for (int e = 0; e < 8; ++e)
                if ((e & st) == 0) {
                    const float p = acc[dt][e], q = acc[dt][e + st];
                    acc[dt][e] = p + q;
                    acc[dt][e + st] = p - q;
                }
#pragma unroll
    for (int st = 1; st < 16; st <<= 1)
#pragma unroll
        for (int dt = 0; dt < 16; ++dt)
            if ((dt & st) == 0)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float p = acc[dt][e], q = acc[dt + st][e];
                    acc[dt][e] = p + q;
                    acc[dt + st][e] = p - q;
                }
#pragma unroll
    for (int dt = 0; dt < 16; ++dt)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float v = acc[dt][e] * 0.0625f;
            acc[dt][e] = sign_bit(16 * dt + 2 * e + h) ? -v : v;
        }
}

// x = R^T y for a row held lane-major, VPL = HD / 32 a lane (the merge's map).
template <int HD>
__device__ __forceinline__ void unrot_wave(float (&v)[HD / 32], int lane) {
    constexpr int VPL = HD / 32;
    r3dh_fwht_wave<HD>(v, lane);
    const float nrm = HD == 256 ? 0.0625f : HD == 64 ? 0.125f : 1.0f / sqrtf((float)HD);
#pragma unroll
    for (int j = 0; j < VPL; ++j) v[j] = v[j] * nrm;
    flip<VPL>(v, sign_bits(lane * VPL, VPL));
}

}  // namespace r3d_i4r
