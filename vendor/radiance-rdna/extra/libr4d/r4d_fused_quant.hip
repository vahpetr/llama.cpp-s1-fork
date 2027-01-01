// r4d_fused_quant.hip - producers that already hold an activation row in registers, fused with
// r4d_quant_act_fp8's per-(row, 128) E4M3 quantisation.
//
// The int8 and E4M3 GEMMs need a quantised activation before every linear, with a scale per
// (row, group) computed on the fly. A decode step issues ~300 quantisers; each costs a launch, a
// grid fill and a second pass over a row another kernel just had in registers, not bandwidth.
// Fused producers:
//
//   rmsnorm -> quant   the input of every attention, GDN and MLP linear
//   silu_mul -> quant  down_proj's input
//
// A GEMM output feeding the next linear stays a separate launch. The `_had_` forms add the
// rotation an int8 trunk needs to survive one scale per row; the plain forms do not.
//
// Bit-identical to the unfused pair it replaces (generated text is compared byte for byte across
// builds). The pair writes a bf16 norm output and the quantiser reads it back, so amax and codes
// are taken over bf16-rounded values; these kernels round to bf16 first and quantise the
// round-tripped float.
//
// The norm re-reads its row for the second pass, with or without the residual. Unlike
// r4d_rmsnorm_had_quant_i8 (which normalises the f32 sum), the sum is rounded to bf16 and stored
// first, matching `add` writing a bf16 residual that `rmsnorm` reads back; the re-read is L1-hot.
//
// The residual may alias `out_bf16`, and every caller here does so: a block reads the previous
// block's delta from the shared `h` buffer and writes its norm output back into it. Pass one reads
// every `x` element before the block_sum barrier and pass two writes `y` after it, so they never
// race.
//
// `wadd` is added to every gain in f32 (see r4d_rmsnorm_had_quant_i8): Qwen3.5's GemmaRMSNorm uses
// a zero-centred gamma, and forming `1 + w` in bf16 is a systematic 0.3% error. Pass 0 for a plain
// RMS norm.
//
// Returns a negative code rather than throwing, for the reason given in r4d_gemm_i8a8.hip.

#include "r4d.h"
#include "r4d_ar_seq.h"   // the all-reduce sequence step the fused all-reduce + norm takes
#include "r4d_ar_arc2.h"  // two-rank lossless coded push/sum/unpack (12.1 bits per bf16)
#include "r4d_ar_wide.h"  // the four-rank wide all-reduce transport (ar_rmsnorm_had_quant_iq8r_4rank)
#include "r4d_quant_args.h"
#include "r4d_emit.h"
#include "r4d_chain.h"    // the chained forms of the rotated int8 producers
#include "r4d_common.h"   // r4d_act_threads: the workgroup width, shared with the int8 path
#include "r4d_fwht.h"     // the in-register rotation the `_had_` forms put before the absmax
#include "r4d_q8.h"       // the 8-bit codes: E4M3, or int8 for an int8 trunk linear

#include <cstring>

namespace {

constexpr uint32_t kWave = 32;
constexpr uint32_t kGroup = 128;

__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }

// Round-to-nearest-even, as every bf16 store in this library rounds.
__device__ __forceinline__ uint16_t f2bf(float f) {
    const uint32_t u = __float_as_uint(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Both reductions use DPP and permlanex16 (r4d_xor_lane, r4d_wave_sum) rather than `__shfl_xor`,
// which gfx1201 lowers to ds_bpermute_b32, an LDS round trip per stage. Same partners in the same
// order, so the same bits.
__device__ __forceinline__ float wave_max(float v) {
    v = fmaxf(v, r4d_xor_lane<16>(v));
    v = fmaxf(v, r4d_xor_lane<8>(v));
    v = fmaxf(v, r4d_xor_lane<4>(v));
    v = fmaxf(v, r4d_xor_lane<2>(v));
    v = fmaxf(v, r4d_xor_lane<1>(v));
    return v;
}

__device__ __forceinline__ unsigned int fq_wave_sum_u32(unsigned int h) {
    h += r4d_xor_lane_u32<16>(h);
    h += r4d_xor_lane_u32<8>(h);
    h += r4d_xor_lane_u32<4>(h);
    h += r4d_xor_lane_u32<2>(h);
    h += r4d_xor_lane_u32<1>(h);
    return h;
}

template <uint32_t NW>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    v = r4d_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    if (lane == 0u) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

template <uint32_t NW>
__device__ __forceinline__ float block_sum_lds(float v, float* lds) {
    v = r4d_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    if (lane == 0u) lds[wave] = v;
    r4d_lds_barrier();
    float s = 0.0f;
    if constexpr ((NW & 3u) == 0u) {
#pragma unroll
        for (uint32_t w = 0; w < NW; w += 4u) {
            const float4 q = *reinterpret_cast<const float4*>(lds + w);
            s += q.x; s += q.y; s += q.z; s += q.w;
        }
    } else {
#pragma unroll
        for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    }
    return s;
}

__device__ __forceinline__ int4 vadd_rne_bf16x8(const int4& a, const int4& b) {
    const uint32_t ax = (uint32_t)a.x, ay = (uint32_t)a.y, az = (uint32_t)a.z, aw = (uint32_t)a.w;
    const uint32_t bx = (uint32_t)b.x, by = (uint32_t)b.y, bz = (uint32_t)b.z, bw = (uint32_t)b.w;
    return make_int4(
        (int)bf16x2_rne(bf16w_lo(ax) + bf16w_lo(bx), bf16w_hi(ax) + bf16w_hi(bx)),
        (int)bf16x2_rne(bf16w_lo(ay) + bf16w_lo(by), bf16w_hi(ay) + bf16w_hi(by)),
        (int)bf16x2_rne(bf16w_lo(az) + bf16w_lo(bz), bf16w_hi(az) + bf16w_hi(bz)),
        (int)bf16x2_rne(bf16w_lo(aw) + bf16w_lo(bw), bf16w_hi(aw) + bf16w_hi(bw)));
}

__device__ __forceinline__ r4d_u32x4 fq_i4_to_u4(int4 v) {
    return r4d_u32x4{ (uint32_t)v.x, (uint32_t)v.y, (uint32_t)v.z, (uint32_t)v.w };
}

__device__ __forceinline__ int4 fq_u4_to_i4(r4d_u32x4 v) {
    return make_int4((int)v[0], (int)v[1], (int)v[2], (int)v[3]);
}

__device__ __forceinline__ unsigned int fq_archk_u4v(r4d_u32x4 v, unsigned int e) {
    return r4d_archk_mix(v[0], e) + r4d_archk_mix(v[1], e + 1u) +
           r4d_archk_mix(v[2], e + 2u) + r4d_archk_mix(v[3], e + 3u);
}

__device__ __forceinline__ r4d_u32x4 fq_add_bf16x8_u4(r4d_u32x4 a, r4d_u32x4 b) {
    return r4d_u32x4{
        bf16x2_rne(bf16w_lo(a[0]) + bf16w_lo(b[0]), bf16w_hi(a[0]) + bf16w_hi(b[0])),
        bf16x2_rne(bf16w_lo(a[1]) + bf16w_lo(b[1]), bf16w_hi(a[1]) + bf16w_hi(b[1])),
        bf16x2_rne(bf16w_lo(a[2]) + bf16w_lo(b[2]), bf16w_hi(a[2]) + bf16w_hi(b[2])),
        bf16x2_rne(bf16w_lo(a[3]) + bf16w_lo(b[3]), bf16w_hi(a[3]) + bf16w_hi(b[3]))
    };
}

// Single-pass coded checksum + decode over wave chunks [k0, k0 + 32): reads the fine-grained peer
// slot once instead of once for r4d_arc2_sum and again for r4d_arc2_get. Bit-identical to
// r4d_arc2_sum + r4d_arc2_get in r4d_ar_arc2.h.
__device__ __forceinline__ r4d_u32x4 fq_arc2_sum_get(
    const R4dArc2& s, int k0, unsigned int& hh) {
    const int lane = (int)(threadIdx.x & 31u);
    const unsigned bw = s.bases[k0 >> 5];
    if (lane == 0) hh += r4d_archk_mix(bw, R4D_ARC2_BASES + (unsigned)(k0 >> 5));
    unsigned ld[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const unsigned at = 3u * (unsigned)k0 + (unsigned)(32 * j + lane);
        ld[j] = s.packed[at];
        hh += r4d_archk_mix(ld[j], at);
    }
    const unsigned base = (bw >> ((lane >> 3) * 8)) & 0xffu;
    unsigned sp = 0u;
    if (base == 0xFFu) {
        sp = s.spill[k0 + lane];
        hh += r4d_archk_mix(sp, R4D_ARC2_SPILL + (unsigned)(k0 + lane));
    }
    unsigned w[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int q = 3 * lane + i, sl = q & 31, j = q >> 5;
        const unsigned a0 = r4d_arc_shfl(ld[0], sl);
        const unsigned a1 = r4d_arc_shfl(ld[1], sl);
        const unsigned a2 = r4d_arc_shfl(ld[2], sl);
        w[i] = (j == 0) ? a0 : (j == 1) ? a1 : a2;
    }
    if (base == 0xFFu) return r4d_u32x4{ w[0], w[1], w[2], sp };
    return fq_i4_to_u4(r4d_arc_dec(w, base));
}

__device__ __forceinline__ int4 ar_add_res_word8(uint16_t* rr_col, const int4& a, bool vec_ok) {
    if (vec_ok) {
        const int4 rv = *reinterpret_cast<const int4*>(rr_col);
        const int4 h = vadd_rne_bf16x8(rv, a);
        *reinterpret_cast<int4*>(rr_col) = h;
        return h;
    }
    const uint32_t ad[4] = { (uint32_t)a.x, (uint32_t)a.y, (uint32_t)a.z, (uint32_t)a.w };
    uint32_t od[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint16_t lo = f2bf(bf2f(rr_col[2 * q]) + bf16w_lo(ad[q]));
        const uint16_t hi = f2bf(bf2f(rr_col[2 * q + 1]) + bf16w_hi(ad[q]));
        rr_col[2 * q] = lo;
        rr_col[2 * q + 1] = hi;
        od[q] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
    return make_int4((int)od[0], (int)od[1], (int)od[2], (int)od[3]);
}

// A row's sum of squares in the standalone norm's partition (kR4dSumLanes, r4d_common.h): lane
// v < 256 adds columns v, v + 256, ... of `row` in order and the lanes past it add nothing, so a
// row's bits do not depend on the block's width. Issues loads in 8-, 4-, 3-/2-, and 1-wide bursts
// while preserving strict ascending accumulation order.
__device__ __forceinline__ float lanes_sumsq_at(const uint16_t* row, uint32_t n, uint32_t ltid) {
    float ss = 0.0f;
    if (ltid >= kR4dSumLanes) return ss;
    uint32_t i = ltid;
    for (; i + 7u * kR4dSumLanes < n; i += 8u * kR4dSumLanes) {
        float v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = bf2f(row[i + (uint32_t)k * kR4dSumLanes]);
#pragma unroll
        for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
    }
    if (i + 3u * kR4dSumLanes < n) {
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = bf2f(row[i + (uint32_t)k * kR4dSumLanes]);
#pragma unroll
        for (int k = 0; k < 4; ++k) ss += v[k] * v[k];
        i += 4u * kR4dSumLanes;
    }
    if (i + 2u * kR4dSumLanes < n) {
        const float v0 = bf2f(row[i]);
        const float v1 = bf2f(row[i + kR4dSumLanes]);
        const float v2 = bf2f(row[i + 2u * kR4dSumLanes]);
        ss += v0 * v0;
        ss += v1 * v1;
        ss += v2 * v2;
        i += 3u * kR4dSumLanes;
    } else if (i + kR4dSumLanes < n) {
        const float v0 = bf2f(row[i]);
        const float v1 = bf2f(row[i + kR4dSumLanes]);
        ss += v0 * v0;
        ss += v1 * v1;
        i += 2u * kR4dSumLanes;
    }
    if (i < n) {
        const float v0 = bf2f(row[i]);
        ss += v0 * v0;
    }
    return ss;
}

__device__ __forceinline__ float lanes_sumsq(const uint16_t* row, uint32_t n) {
    return lanes_sumsq_at(row, n, threadIdx.x);
}

// Quantise one 128-column group from the four bf16-rounded values a lane owns. The clamp in
// q8_pack4 is required (see r4d_q8.h): v_cvt_pk_fp8_f32 returns NaN out of range, and
// `amax * (1/scale)` can land an ulp above 448.
//
// I8 writes int8 codes at amax / 127 instead (r4d_q8.h), the same codes quant_act_i8g produces.
template <bool I8 = false>
__device__ __forceinline__ void quant_group(const float v[4], float* __restrict__ s,
                                            uint8_t* __restrict__ q, size_t s_at, uint32_t c0,
                                            uint32_t n, uint32_t lane) {
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
    if (lane == 0) s[s_at] = sc;
    const float inv = 1.0f / sc;
    const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
    // A ragged last group is written zero-padded, as in r4d_quant_act_fp8; the caller owns `n`
    // rounded up to 4 bytes of `q`.
    if (c0 < n) *(uint32_t*)(q + c0) = pk;
}

// One scale group of SUB 128-column blocks (SUB 2: IQ8R's 256-wide group, int8 only): `v[h]` are
// the lane's four values of block h, already rotated where the form rotates (the rotation stays 128
// wide). One amax over the whole group, one scale, then each block's codes at its own `c0[h]`.
template <bool I8, uint32_t SUB>
__device__ __forceinline__ void quant_groups(const float (&v)[SUB][4], float* __restrict__ s,
                                             uint8_t* __restrict__ q, size_t s_at,
                                             const uint32_t (&c0)[SUB], uint32_t n, uint32_t lane) {
    static_assert(SUB == 1 || (SUB == 2 && I8), "a 256 group is the int8 quantiser's");
    if constexpr (SUB == 1) {
        quant_group<I8>(v[0], s, q, s_at, c0[0], n, lane);
    } else {
        float m = 0.0f;
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h)
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v[h][0]), fabsf(v[h][1])),
                               fmaxf(fabsf(v[h][2]), fabsf(v[h][3]))));
        m = wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
        if (lane == 0) s[s_at] = sc;
        const float inv = 1.0f / sc;
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h) {
            const uint32_t pk = q8_pack4<I8>(v[h][0], v[h][1], v[h][2], v[h][3], inv);
            if (c0[h] < n) *(uint32_t*)(q + c0[h]) = pk;
        }
    }
}

// Pass two of every norm kernel here: each wave takes a 128-column group and each lane four
// consecutive columns, so the group's amax is a wave reduction and the store a single dword. `nr`
// is the row the norm is taken of, already in memory (see the bit-identity note above). Shared so
// the fused all-reduce cannot drift from the standalone norm.
//
// HI8 is had_quant_act_i8g's form (the `_had_quant_i8g` ops): the width-128 Hadamard between the
// bf16-rounded norm output and the absmax, then int8 codes, as gated_quant_fp8_kernel's ROT and I8
// together. r4d_quant_act_fp8's kernel has the same mapping, rotation and rounding, so the codes
// are the norm + had_quant_act_i8g pair's bytes. `y` still receives the unrotated norm output.
// The launchers require n % 128 == 0, so no rotated group contains padding.
// SUB 2 (with HI8) is IQ8R's group: a wave takes both 128-column blocks of a 256-wide group and
// `nkb` counts groups.
//
// QZ false is the norm alone (ar_rmsnorm, for a block whose linears read bf16): the same `y`
// stores, no codes, and `qr` and `s` unused.
template <bool WF32, uint32_t THR, bool HI8 = false, uint32_t SUB = 1, bool QZ = true>
__device__ __forceinline__ void norm_quant_row(
    const uint16_t* __restrict__ nr, const void* __restrict__ w, uint16_t* __restrict__ yr,
    uint8_t* __restrict__ qr, float* __restrict__ s, size_t s_row, uint32_t n, uint32_t nkb,
    float rs, float wadd) {
    typedef float f4a4 __attribute__((ext_vector_type(4), aligned(4)));
    typedef uint32_t u2a2 __attribute__((ext_vector_type(2), aligned(2)));
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    const uint32_t l4 = lane * 4u;
    const bool nr_al8 = (((uintptr_t)nr & 7u) == 0u);
    const bool yr_al8 = yr && (((uintptr_t)yr & 7u) == 0u);
    for (uint32_t kb = wave; kb < nkb; kb += THR / kWave) {
        float v[SUB][4];
        uint32_t c0[SUB];
#pragma unroll
        for (uint32_t b = 0; b < SUB; ++b) {
            const uint32_t c_base = (kb * SUB + b) * kGroup;
            c0[b] = c_base + l4;
#pragma unroll
            for (int j = 0; j < 4; ++j) v[b][j] = 0.0f;
            // One branch for all four columns: every launcher requires n % 4 == 0, so a lane's
            // columns are all in or all out. Per-column guards would serialise the loads.
            if (c0[b] < n) {
                float g[4];
                if constexpr (WF32) {
                    const f4a4 gv = *reinterpret_cast<const f4a4*>(((const float*)w + c_base) + l4);
                    g[0] = gv[0]; g[1] = gv[1]; g[2] = gv[2]; g[3] = gv[3];
                } else {
                    const u2a2 gv = *reinterpret_cast<const u2a2*>(((const uint16_t*)w + c_base) + l4);
                    g[0] = bf16w_lo(gv[0]); g[1] = bf16w_hi(gv[0]);
                    g[2] = bf16w_lo(gv[1]); g[3] = bf16w_hi(gv[1]);
                }
                float xf[4];
                if (nr_al8) {
                    const uint2 xv = *reinterpret_cast<const uint2*>((nr + c_base) + l4);
                    xf[0] = bf16w_lo(xv.x); xf[1] = bf16w_hi(xv.x);
                    xf[2] = bf16w_lo(xv.y); xf[3] = bf16w_hi(xv.y);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) xf[j] = bf2f(nr[c0[b] + j]);
                }
                uint32_t ho[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    // The bf16 round trip is deliberate: the unfused quantiser reads these bytes.
                    const uint32_t hi = bf16_hi_rne(xf[j] * rs * (g[j] + wadd));
                    ho[j] = hi;
                    v[b][j] = __uint_as_float(hi & 0xFFFF0000u);
                }
                if (yr) {
                    if (yr_al8) {
                        *reinterpret_cast<uint2*>((yr + c_base) + l4) =
                            make_uint2(bf16_pack_hi(ho[0], ho[1]), bf16_pack_hi(ho[2], ho[3]));
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) yr[c0[b] + j] = (uint16_t)(ho[j] >> 16);
                    }
                }
            }
            if constexpr (HI8) r4d_fwht_wave<(int)kGroup>(v[b], (int)lane);
        }
        if constexpr (QZ) quant_groups<HI8, SUB>(v, s, qr, s_row + kb, c0, n, lane);
    }
}

// Pre-load the norm gain (plus wadd in f32) into registers for the single scale group owned by
// each wave when nkb <= THR / kWave. Reused across every row a block owns.
template <bool WF32, uint32_t SUB>
__device__ __forceinline__ void preload_norm_gain(
    const void* __restrict__ w, uint32_t n, uint32_t nkb, float wadd,
    uint32_t wave, uint32_t lane, float (&g_pre)[SUB][4]) {
    if (wave >= nkb) return;
    typedef float f4a4 __attribute__((ext_vector_type(4), aligned(4)));
    typedef uint32_t u2a2 __attribute__((ext_vector_type(2), aligned(2)));
    const uint32_t l4 = lane * 4u;
#pragma unroll
    for (uint32_t sb = 0; sb < SUB; ++sb) {
        const uint32_t c_base = (wave * SUB + sb) * kGroup;
        if (c_base + l4 < n) {
            if constexpr (WF32) {
                const f4a4 gv = *reinterpret_cast<const f4a4*>(((const float*)w + c_base) + l4);
                g_pre[sb][0] = gv[0] + wadd; g_pre[sb][1] = gv[1] + wadd;
                g_pre[sb][2] = gv[2] + wadd; g_pre[sb][3] = gv[3] + wadd;
            } else {
                const u2a2 gv = *reinterpret_cast<const u2a2*>(((const uint16_t*)w + c_base) + l4);
                g_pre[sb][0] = bf16w_lo(gv[0]) + wadd; g_pre[sb][1] = bf16w_hi(gv[0]) + wadd;
                g_pre[sb][2] = bf16w_lo(gv[1]) + wadd; g_pre[sb][3] = bf16w_hi(gv[1]) + wadd;
            }
        } else {
            g_pre[sb][0] = g_pre[sb][1] = g_pre[sb][2] = g_pre[sb][3] = 0.0f;
        }
    }
}

// Pass two for one pre-loaded scale group `kb`, bit-identical to
// norm_quant_row<WF32, THR, true, SUB, true>. Uses 8-byte vector loads/stores when aligned and
// whole 32-bit register bf16 packing.
template <uint32_t SUB, bool NR_ALIGNED8 = false>
__device__ __forceinline__ void norm_quant_group_prew(
    const uint16_t* __restrict__ nr, const float (&g_pre)[SUB][4],
    uint16_t* __restrict__ yr, uint8_t* __restrict__ qr, float* __restrict__ s,
    size_t s_row, uint32_t n, uint32_t kb, uint32_t lane, float rs) {
    float v[SUB][4];
    uint32_t c0[SUB];
    const uint32_t l4 = lane * 4u;
    const bool nr_al8 = NR_ALIGNED8 || (((uintptr_t)nr & 7u) == 0u);
    const bool yr_al8 = yr && (((uintptr_t)yr & 7u) == 0u);
#pragma unroll
    for (uint32_t sb = 0; sb < SUB; ++sb) {
        const uint32_t c_base = (kb * SUB + sb) * kGroup;
        c0[sb] = c_base + l4;
#pragma unroll
        for (int j = 0; j < 4; ++j) v[sb][j] = 0.0f;
        if (c0[sb] < n) {
            float xf[4];
            if (nr_al8) {
                const uint2 xv = *reinterpret_cast<const uint2*>((nr + c_base) + l4);
                xf[0] = bf16w_lo(xv.x); xf[1] = bf16w_hi(xv.x);
                xf[2] = bf16w_lo(xv.y); xf[3] = bf16w_hi(xv.y);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) xf[j] = bf2f(nr[c0[sb] + j]);
            }
            uint32_t ho[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t hi = bf16_hi_rne(xf[j] * rs * g_pre[sb][j]);
                ho[j] = hi;
                v[sb][j] = __uint_as_float(hi & 0xFFFF0000u);
            }
            if (yr) {
                if (yr_al8) {
                    *reinterpret_cast<uint2*>((yr + c_base) + l4) =
                        make_uint2(bf16_pack_hi(ho[0], ho[1]), bf16_pack_hi(ho[2], ho[3]));
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) yr[c0[sb] + j] = (uint16_t)(ho[j] >> 16);
                }
            }
        }
        r4d_fwht_wave<(int)kGroup>(v[sb], (int)lane);
    }
    quant_groups<true, SUB>(v, s, qr, s_row + kb, c0, n, lane);
}

// Unified HI8 pass two supporting both pre-loaded gains (`use_prew`, one group per wave) and
// runtime-loaded F32/BF16 gains (`!use_prew`, multi-group loop) in a single inlined FWHT128 +
// quantisation body, bit-identical to norm_quant_row<WF32, THR, true, SUB, true>.
template <uint32_t THR, uint32_t SUB, bool NR_ALIGNED8 = false>
__device__ __forceinline__ void norm_quant_row_hi8(
    const uint16_t* __restrict__ nr, const float (&g_pre)[SUB][4], bool use_prew,
    const void* __restrict__ w, bool w_f32, float wadd,
    uint16_t* __restrict__ yr, uint8_t* __restrict__ qr, float* __restrict__ s,
    size_t s_row, uint32_t n, uint32_t nkb, uint32_t wave, uint32_t lane, float rs) {
    typedef float f4a4 __attribute__((ext_vector_type(4), aligned(4)));
    typedef uint32_t u2a2 __attribute__((ext_vector_type(2), aligned(2)));
    const uint32_t l4 = lane * 4u;
    const bool nr_al8 = NR_ALIGNED8 || (((uintptr_t)nr & 7u) == 0u);
    const bool yr_al8 = yr && (((uintptr_t)yr & 7u) == 0u);
    for (uint32_t kb = wave; kb < nkb; kb += THR / kWave) {
        float v[SUB][4];
        uint32_t c0[SUB];
#pragma unroll
        for (uint32_t sb = 0; sb < SUB; ++sb) {
            const uint32_t c_base = (kb * SUB + sb) * kGroup;
            c0[sb] = c_base + l4;
#pragma unroll
            for (int j = 0; j < 4; ++j) v[sb][j] = 0.0f;
            if (c0[sb] < n) {
                float g[4];
                if (use_prew) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) g[j] = g_pre[sb][j];
                } else if (w_f32) {
                    const f4a4 gv = *reinterpret_cast<const f4a4*>(((const float*)w + c_base) + l4);
                    g[0] = gv[0] + wadd; g[1] = gv[1] + wadd;
                    g[2] = gv[2] + wadd; g[3] = gv[3] + wadd;
                } else {
                    const u2a2 gv = *reinterpret_cast<const u2a2*>(((const uint16_t*)w + c_base) + l4);
                    g[0] = bf16w_lo(gv[0]) + wadd; g[1] = bf16w_hi(gv[0]) + wadd;
                    g[2] = bf16w_lo(gv[1]) + wadd; g[3] = bf16w_hi(gv[1]) + wadd;
                }
                float xf[4];
                if (nr_al8) {
                    const uint2 xv = *reinterpret_cast<const uint2*>((nr + c_base) + l4);
                    xf[0] = bf16w_lo(xv.x); xf[1] = bf16w_hi(xv.x);
                    xf[2] = bf16w_lo(xv.y); xf[3] = bf16w_hi(xv.y);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) xf[j] = bf2f(nr[c0[sb] + j]);
                }
                uint32_t ho[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t hi = bf16_hi_rne(xf[j] * rs * g[j]);
                    ho[j] = hi;
                    v[sb][j] = __uint_as_float(hi & 0xFFFF0000u);
                }
                if (yr) {
                    if (yr_al8) {
                        *reinterpret_cast<uint2*>((yr + c_base) + l4) =
                            make_uint2(bf16_pack_hi(ho[0], ho[1]), bf16_pack_hi(ho[2], ho[3]));
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) yr[c0[sb] + j] = (uint16_t)(ho[j] >> 16);
                    }
                }
            }
            r4d_fwht_wave<(int)kGroup>(v[sb], (int)lane);
        }
        quant_groups<true, SUB>(v, s, qr, s_row + kb, c0, n, lane);
        if (use_prew) break;
    }
}

// 8-column-per-lane norm-gain preloaders and direct-in-register epilogue for n % 256 == 0.
// Each wave `lw` owns 256 contiguous columns (two 128-col FWHT blocks): lanes 0..15 hold block
// 2*lw and lanes 16..31 hold block 2*lw + 1. Matches r4d_arc2's 32-word wave layout directly,
// runs 16-lane DPP FWHT (r4d_fwht_part<8, 16>), and writes 8B q / 16B y stores directly from
// registers. Bit-identical to norm_quant_row<WF32, THR, true, SUB, QZ>.
__device__ __forceinline__ void fq_preload_gains8(
    const void* __restrict__ w, bool w_f32, float wadd,
    uint32_t lw, uint32_t lane, float g_pre[8]) {
    typedef float f4a4 __attribute__((ext_vector_type(4), aligned(4)));
    typedef uint32_t u4a2 __attribute__((ext_vector_type(4), aligned(2)));
    const uint32_t c_base = lw * 256u;
    const uint32_t l8 = lane * 8u;
    if (w_f32) {
        const f4a4 g0 = *reinterpret_cast<const f4a4*>(((const float*)w + c_base) + l8);
        const f4a4 g1 = *reinterpret_cast<const f4a4*>(((const float*)w + c_base) + l8 + 4u);
        g_pre[0] = g0[0] + wadd; g_pre[1] = g0[1] + wadd;
        g_pre[2] = g0[2] + wadd; g_pre[3] = g0[3] + wadd;
        g_pre[4] = g1[0] + wadd; g_pre[5] = g1[1] + wadd;
        g_pre[6] = g1[2] + wadd; g_pre[7] = g1[3] + wadd;
    } else {
        const u4a2 gv = *reinterpret_cast<const u4a2*>(((const uint16_t*)w + c_base) + l8);
        g_pre[0] = bf16w_lo(gv[0]) + wadd; g_pre[1] = bf16w_hi(gv[0]) + wadd;
        g_pre[2] = bf16w_lo(gv[1]) + wadd; g_pre[3] = bf16w_hi(gv[1]) + wadd;
        g_pre[4] = bf16w_lo(gv[2]) + wadd; g_pre[5] = bf16w_hi(gv[2]) + wadd;
        g_pre[6] = bf16w_lo(gv[3]) + wadd; g_pre[7] = bf16w_hi(gv[3]) + wadd;
    }
}

__device__ __forceinline__ void fq_preload_gains8_raw(
    const void* __restrict__ w, bool w_f32, uint32_t lw, uint32_t lane, r4d_u32x4 g_raw[2]) {
    typedef uint32_t u4a4 __attribute__((ext_vector_type(4), aligned(4)));
    typedef uint32_t u4a2 __attribute__((ext_vector_type(4), aligned(2)));
    const uint32_t c_base = lw * 256u;
    const uint32_t l8 = lane * 8u;
    if (w_f32) {
        const u4a4 g0 = *reinterpret_cast<const u4a4*>(((const float*)w + c_base) + l8);
        const u4a4 g1 = *reinterpret_cast<const u4a4*>(((const float*)w + c_base) + l8 + 4u);
        g_raw[0] = r4d_u32x4{ g0[0], g0[1], g0[2], g0[3] };
        g_raw[1] = r4d_u32x4{ g1[0], g1[1], g1[2], g1[3] };
    } else {
        const u4a2 gv = *reinterpret_cast<const u4a2*>(((const uint16_t*)w + c_base) + l8);
        g_raw[0] = r4d_u32x4{ gv[0], gv[1], gv[2], gv[3] };
        g_raw[1] = r4d_u32x4{ 0u, 0u, 0u, 0u };
    }
}

template <uint32_t SUB, bool RAW_G, bool QZ = true>
__device__ __forceinline__ void fq_emit8(
    uint32_t lw, const r4d_u32x4& hx,
    const float* g_pre, const r4d_u32x4* g_raw, bool w_f32, float wadd,
    uint16_t* __restrict__ yr, uint8_t* __restrict__ qr, float* __restrict__ sr,
    float rs, uint32_t lane) {
    const uint32_t c_base = lw * 256u;
    const uint32_t l8 = lane * 8u;
    float gw[8];
    if constexpr (RAW_G) {
        if (w_f32) {
            gw[0] = __uint_as_float(g_raw[0][0]) + wadd;
            gw[1] = __uint_as_float(g_raw[0][1]) + wadd;
            gw[2] = __uint_as_float(g_raw[0][2]) + wadd;
            gw[3] = __uint_as_float(g_raw[0][3]) + wadd;
            gw[4] = __uint_as_float(g_raw[1][0]) + wadd;
            gw[5] = __uint_as_float(g_raw[1][1]) + wadd;
            gw[6] = __uint_as_float(g_raw[1][2]) + wadd;
            gw[7] = __uint_as_float(g_raw[1][3]) + wadd;
        } else {
            gw[0] = bf16w_lo(g_raw[0][0]) + wadd;
            gw[1] = bf16w_hi(g_raw[0][0]) + wadd;
            gw[2] = bf16w_lo(g_raw[0][1]) + wadd;
            gw[3] = bf16w_hi(g_raw[0][1]) + wadd;
            gw[4] = bf16w_lo(g_raw[0][2]) + wadd;
            gw[5] = bf16w_hi(g_raw[0][2]) + wadd;
            gw[6] = bf16w_lo(g_raw[0][3]) + wadd;
            gw[7] = bf16w_hi(g_raw[0][3]) + wadd;
        }
    } else {
        (void)g_raw; (void)w_f32; (void)wadd;
#pragma unroll
        for (int j = 0; j < 8; ++j) gw[j] = g_pre[j];
    }
    const float xh[8] = {
        bf16w_lo(hx[0]), bf16w_hi(hx[0]),
        bf16w_lo(hx[1]), bf16w_hi(hx[1]),
        bf16w_lo(hx[2]), bf16w_hi(hx[2]),
        bf16w_lo(hx[3]), bf16w_hi(hx[3])
    };
    float v[8];
    uint32_t ho[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t hi = bf16_hi_rne(xh[j] * rs * gw[j]);
        ho[j] = hi;
        v[j] = __uint_as_float(hi & 0xFFFF0000u);
    }
    if (yr) {
        uint16_t* const yb = yr + c_base;
        if ((((uintptr_t)yb) & 15u) == 0u) {
            *reinterpret_cast<r4d_u32x4*>(yb + l8) = r4d_u32x4{
                bf16_pack_hi(ho[0], ho[1]), bf16_pack_hi(ho[2], ho[3]),
                bf16_pack_hi(ho[4], ho[5]), bf16_pack_hi(ho[6], ho[7])
            };
        } else if ((((uintptr_t)yb) & 7u) == 0u) {
            uint16_t* const yp = yb + l8;
            *reinterpret_cast<uint2*>(yp) =
                make_uint2(bf16_pack_hi(ho[0], ho[1]), bf16_pack_hi(ho[2], ho[3]));
            *reinterpret_cast<uint2*>(yp + 4u) =
                make_uint2(bf16_pack_hi(ho[4], ho[5]), bf16_pack_hi(ho[6], ho[7]));
        } else {
            uint16_t* const yp = yb + l8;
#pragma unroll
            for (int j = 0; j < 8; ++j) yp[j] = (uint16_t)(ho[j] >> 16);
        }
    }
    if constexpr (QZ) {
        r4d_fwht_part<8, 16>(v, (int)lane);
        const float m0 = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        const float m1 = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])));
        float m = fmaxf(m0, m1);
        if constexpr (SUB == 1u) m = r4d_xor_max<16>(m);
        else                     m = r4d_wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
        if constexpr (SUB == 1u) {
            if ((lane & 15u) == 0u) sr[lw * 2u + (lane >> 4)] = sc;
        } else {
            if (lane == 0u) sr[lw] = sc;
        }
        const float isc = 1.0f / sc;
        const uint32_t q0 = q8_pack4<true>(v[0], v[1], v[2], v[3], isc);
        const uint32_t q1 = q8_pack4<true>(v[4], v[5], v[6], v[7], isc);
        uint8_t* const qb = qr + c_base;
        if ((((uintptr_t)qb) & 7u) == 0u) {
            *reinterpret_cast<uint2*>(qb + l8) = make_uint2(q0, q1);
        } else {
            *reinterpret_cast<uint32_t*>(qb + l8)      = q0;
            *reinterpret_cast<uint32_t*>(qb + l8 + 4u) = q1;
        }
    } else {
        (void)qr; (void)sr; (void)v;
    }
}

// ---------------------------------------------------------------------------- rmsnorm -> quant
// Direct-in-register rotated int8 path for 256 <= n <= 4096 (n % 256 == 0) with 16-byte aligned
// inputs: launches exactly n / 256 waves per row (0% idle waves), issues x, optional res, and norm
// gain loads in one burst, computes kR4dSumLanes' exact 8-wave sum of squares via n * 2 bytes of
// dynamic LDS (<= 8 KiB) with LDS-only barriers (no L0/L1 cache invalidation), and emits rotated
// int8 codes (8B q stores) and optional bf16 y (16B stores) directly from registers.
#define R4D_RQD_PARAMS const uint16_t* __restrict__ x, uint16_t* __restrict__ res,               \
    const void* __restrict__ w, uint16_t* __restrict__ y, uint8_t* __restrict__ q,               \
    float* __restrict__ s, uint32_t M, uint32_t n, float eps, float wadd, uint32_t x_ld,         \
    uint32_t r_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld
#define R4D_RQD_ARGS x, res, w, y, q, s, M, n, eps, wadd, x_ld, r_ld, y_ld, q_ld, s_ld
template <bool WF32, bool RES, uint32_t SUB>
__device__ __forceinline__ void rmsnorm_quant_direct_body(R4D_RQD_PARAMS) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    extern __shared__ uint16_t d_ss[];
    __shared__ alignas(16) float s_red[8];
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    const uint32_t nw_row = n >> 8;
    const uint32_t c_base = wave * 256u;
    const uint32_t l8 = lane * 8u;

    const uint16_t* __restrict__ xr = x + (size_t)row * x_ld;
    uint16_t* __restrict__ rr = RES ? (res + (size_t)row * r_ld) : nullptr;
    r4d_u32x4 h = *reinterpret_cast<const r4d_u32x4*>((xr + c_base) + l8);
    r4d_u32x4 rv = { 0u, 0u, 0u, 0u };
    (void)rr; (void)rv;
    if constexpr (RES) rv = *reinterpret_cast<const r4d_u32x4*>((rr + c_base) + l8);
    r4d_u32x4 g_raw[2];
    fq_preload_gains8_raw(w, WF32, wave, lane, g_raw);
    if constexpr (RES) {
        h = fq_add_bf16x8_u4(rv, h);
        *reinterpret_cast<r4d_u32x4*>((rr + c_base) + l8) = h;
    }
    reinterpret_cast<r4d_u32x4*>(d_ss)[wave * 32u + lane] = h;
    r4d_lds_barrier();

    for (uint32_t sw = wave; sw < 8u; sw += nw_row) {
        float ss = lanes_sumsq_at(d_ss, n, sw * 32u + lane);
        ss = r4d_wave_sum(ss);
        if (lane == 0u) s_red[sw] = ss;
    }
    r4d_lds_barrier();

    const float4 v0 = *reinterpret_cast<const float4*>(&s_red[0]);
    const float4 v1 = *reinterpret_cast<const float4*>(&s_red[4]);
    float tot = 0.0f;
    tot += v0.x; tot += v0.y; tot += v0.z; tot += v0.w;
    tot += v1.x; tot += v1.y; tot += v1.z; tot += v1.w;
    const float rs = rsqrtf(tot / (float)n + eps);
    fq_emit8<SUB, true, true>(
        wave, h, nullptr, g_raw, WF32, wadd,
        y ? (y + (size_t)row * y_ld) : nullptr,
        q + (size_t)row * q_ld,
        s + (size_t)row * s_ld,
        rs, lane);
}
template <bool WF32, bool RES, uint32_t SUB>
__global__ __launch_bounds__(512) void rmsnorm_quant_direct_kernel(R4D_RQD_PARAMS) {
    rmsnorm_quant_direct_body<WF32, RES, SUB>(R4D_RQD_ARGS);
}
template <bool WF32, bool RES, uint32_t SUB>
__global__ __launch_bounds__(512) void r4dchain_rmsnorm_quant_direct(R4D_RQD_PARAMS) {
    r4d_chain_wait_vec();
    rmsnorm_quant_direct_body<WF32, RES, SUB>(R4D_RQD_ARGS);
    r4d_chain_done();
}
#undef R4D_RQD_ARGS
#undef R4D_RQD_PARAMS

// One block per row. Pass one is the block-wide sum of squares; pass two is norm_quant_row. The
// body of rmsnorm_quant_fp8_kernel and of its chained form r4dchain_rmsnorm_quant (r4d_chain.h);
// extra cliff-padded blocks return before touching memory and still reach r4d_chain_done().
#define R4D_RQ_PARAMS const uint16_t* __restrict__ x, uint16_t* __restrict__ res,                \
    const void* __restrict__ w, uint16_t* __restrict__ y, uint8_t* __restrict__ q,               \
    float* __restrict__ s, uint32_t M, uint32_t n, uint32_t nkb, float eps, float wadd,          \
    uint32_t x_ld, uint32_t r_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld
#define R4D_RQ_ARGS x, res, w, y, q, s, M, n, nkb, eps, wadd, x_ld, r_ld, y_ld, q_ld, s_ld
template <bool WF32, bool RES, uint32_t THR, bool HI8 = false, uint32_t SUB = 1>
__device__ __forceinline__ void rmsnorm_quant_fp8_body(R4D_RQ_PARAMS) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    __shared__ alignas(16) float lds[THR / kWave];
    const uint16_t* __restrict__ xr = x + (size_t)row * x_ld;
    uint16_t* __restrict__ rr = RES ? res + (size_t)row * r_ld : nullptr;
    // The norm is taken of the residual when there is one, else of the input.
    const uint16_t* __restrict__ nr = RES ? rr : xr;

    // Four strides are loaded before any is used, avoiding one round trip per stride. A stride past
    // the row reloads this thread's first column and is skipped below. At 256 threads the sum is
    // folded in that loop, whose order is kR4dSumLanes' partition; a wider block folds the stored
    // row in lanes_sumsq behind a barrier.
    constexpr uint32_t kU = 4;
    float ss = 0.0f;
    if constexpr (RES || THR == kR4dSumLanes) {
        for (uint32_t i0 = threadIdx.x; i0 < n; i0 += kU * THR) {
            uint16_t xa[kU], ra[kU];
#pragma unroll
            for (uint32_t u = 0; u < kU; ++u) {
                const uint32_t i = i0 + u * THR < n ? i0 + u * THR : i0;
                xa[u] = xr[i];
                if (RES) ra[u] = rr[i];
            }
#pragma unroll
            for (uint32_t u = 0; u < kU; ++u) {
                const uint32_t i = i0 + u * THR;
                if (i < n) {
                    float v;
                    if (RES) {
                        const uint16_t h = f2bf(bf2f(ra[u]) + bf2f(xa[u]));
                        rr[i] = h;
                        v = bf2f(h);
                    } else {
                        v = bf2f(xa[u]);
                    }
                    if constexpr (THR == kR4dSumLanes) ss += v * v;
                    else (void)v;
                }
            }
        }
    }
    if constexpr (THR != kR4dSumLanes) {
        if (RES) __syncthreads();   // the residual row, stored across the block's threads
        ss = lanes_sumsq(nr, n);
    }
    const float tot = RES ? block_sum<THR / kWave>(ss, lds) : block_sum_lds<THR / kWave>(ss, lds);
    const float rs = rsqrtf(tot / (float)n + eps);

    norm_quant_row<WF32, THR, HI8, SUB>(nr, w, y ? y + (size_t)row * y_ld : nullptr,
                                        q + (size_t)row * q_ld, s, (size_t)row * s_ld, n, nkb, rs,
                                        wadd);
}
template <bool WF32, bool RES, uint32_t THR, bool HI8 = false, uint32_t SUB = 1>
__global__ __launch_bounds__(THR) void rmsnorm_quant_fp8_kernel(R4D_RQ_PARAMS) {
    rmsnorm_quant_fp8_body<WF32, RES, THR, HI8, SUB>(R4D_RQ_ARGS);
}
template <bool WF32, bool RES, uint32_t THR, bool HI8 = false, uint32_t SUB = 1>
__global__ __launch_bounds__(THR) void r4dchain_rmsnorm_quant(R4D_RQ_PARAMS) {
    r4d_chain_wait_vec();
    rmsnorm_quant_fp8_body<WF32, RES, THR, HI8, SUB>(R4D_RQ_ARGS);
    r4d_chain_done();
}
#undef R4D_RQ_ARGS
#undef R4D_RQ_PARAMS

// ---------------------------------------------------------------------------- gate -> quant
// silu(gate) * up or sigmoid(gate) * up, then the same quantiser. No row reduction, so no first
// pass and no barrier: one wave per group.
//
// ROT inserts the width-128 Hadamard between the product and the absmax, in registers, since this
// mapping (one wave per group, four values per lane) is r4d_fwht_wave<128>'s. `y` still receives
// the unrotated product: it is for a bf16 consumer, and the rotation belongs to the quantised pair
// only.
//
// The launcher sizes the workgroup to the row's groups (capped at r4d_act_threads' width) and the
// kernel reads the width from blockDim, so a narrow row does not leave most waves idle.
// SUB 2 (rotated int8 only) is IQ8R's 256-wide group, as in norm_quant_row.
// The body of gated_quant_fp8_kernel and of its chained form r4dchain_gated_quant; no block returns
// early.
__device__ __forceinline__ float gq_ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    const uint32_t bits = __float_as_uint(raw);
    uint32_t e = (bits & 0x7f800000u) + ((bits & 0x7fffffu) ? 0x800000u : 0u);
    if (e > 0x7f000000u) e = 0x7f000000u;
    return __uint_as_float(e);
}
#define R4D_GQ_PARAMS const uint16_t* __restrict__ gu, uint16_t* __restrict__ y,                 \
    uint8_t* __restrict__ q, float* __restrict__ s, uint32_t M, uint32_t n, uint32_t nkb,         \
    uint32_t gu_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld, float gcap, float ucap
template <int ACT, bool ROT = false, bool I8 = false, uint32_t SUB = 1>
__device__ __forceinline__ void gated_quant_fp8_body(R4D_GQ_PARAMS) {
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint32_t nwaves = blockDim.x / kWave;
    const bool multi_row = (nkb <= 2u && nwaves > nkb);
    const uint32_t rpb_w = multi_row ? (nwaves / nkb) : 1u;
    const uint32_t row = multi_row ? (blockIdx.x * rpb_w + wave / nkb) : blockIdx.x;
    if (multi_row && row >= M) return;
    const uint16_t* __restrict__ gr = gu + (size_t)row * gu_ld;
    uint16_t* __restrict__ yr = y ? y + (size_t)row * y_ld : nullptr;
    uint8_t*  __restrict__ qr = q + (size_t)row * q_ld;
    const bool vec_al = (((uintptr_t)gr & 7u) == 0u) && ((n & 3u) == 0u);
    const bool y_vec_al = yr && (((uintptr_t)yr & 7u) == 0u);

    const uint32_t kb0 = multi_row ? (wave % nkb) : wave;
    const uint32_t kb_step = multi_row ? nkb : nwaves;
    for (uint32_t kb = kb0; kb < nkb; kb += kb_step) {
        float v[SUB][4];
        uint32_t c0[SUB];
#pragma unroll
        for (uint32_t b = 0; b < SUB; ++b) {
            c0[b] = (kb * SUB + b) * kGroup + lane * 4u;
#pragma unroll
            for (int j = 0; j < 4; ++j) v[b][j] = 0.0f;
            // One branch for all four columns; see norm_quant_row.
            if (c0[b] < n) {
                uint16_t gb[4], ub[4];
                if (vec_al) {
                    const uint2 gv = *reinterpret_cast<const uint2*>(gr + c0[b]);
                    const uint2 uv = *reinterpret_cast<const uint2*>(gr + n + c0[b]);
                    gb[0] = (uint16_t)gv.x; gb[1] = (uint16_t)(gv.x >> 16);
                    gb[2] = (uint16_t)gv.y; gb[3] = (uint16_t)(gv.y >> 16);
                    ub[0] = (uint16_t)uv.x; ub[1] = (uint16_t)(uv.x >> 16);
                    ub[2] = (uint16_t)uv.y; ub[3] = (uint16_t)(uv.y >> 16);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        gb[j] = gr[c0[b] + j];
                        ub[j] = gr[n + c0[b] + j];
                    }
                }
                uint16_t ho[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float g = bf2f(gb[j]);
                    uint16_t h;
                    if constexpr (ACT == 3) {
                        /* SiTU (expf, not __expf, matching situ_mul): capped gate * sigmoid(gate) *
                         * capped up, one bf16 rounding before Hadamard/quantisation. */
                        const float ga = gcap > 0.0f ? gcap * tanhf(g / gcap) : g;
                        const float uv = bf2f(ub[j]);
                        const float ua = ucap > 0.0f ? ucap * tanhf(uv / ucap) : uv;
                        h = f2bf(ga * (1.0f / (1.0f + expf(-g))) * ua);
                    } else if constexpr (ACT == 4) {
                        /* tanh-GELU matching ref_common.h act_gelu_tanh (single bf16 round). */
                        const float k0 = 0.7978845608028654f, k1 = 0.044715f;
                        const float a = 0.5f * g * (1.0f + tanhf(k0 * (g + k1 * g * g * g)));
                        h = f2bf(a * bf2f(ub[j]));
                    } else {
                        const float a = ACT == 0 ? g / (1.0f + expf(-g)) : 1.0f / (1.0f + expf(-g));
                        h = f2bf(a * bf2f(ub[j]));
                    }
                    ho[j] = h;
                    v[b][j] = bf2f(h);
                }
                if (yr) {
                    if (y_vec_al && (c0[b] + 4u <= n)) {
                        *reinterpret_cast<uint2*>(yr + c0[b]) =
                            make_uint2((uint32_t)ho[0] | ((uint32_t)ho[1] << 16),
                                       (uint32_t)ho[2] | ((uint32_t)ho[3] << 16));
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) yr[c0[b] + j] = ho[j];
                    }
                }
            }
            // The rotated launcher requires n % 128 == 0, so no rotated group contains padding.
            if constexpr (ROT) r4d_fwht_wave<(int)kGroup>(v[b], (int)lane);
        }
        quant_groups<I8, SUB>(v, s, qr, (size_t)row * s_ld + kb, c0, n, lane);
    }
}
template <int ACT, bool ROT = false, bool I8 = false, uint32_t SUB = 1>
__global__ __launch_bounds__(1024) void gated_quant_fp8_kernel(R4D_GQ_PARAMS) {
    gated_quant_fp8_body<ACT, ROT, I8, SUB>(gu, y, q, s, M, n, nkb, gu_ld, y_ld, q_ld, s_ld, gcap,
                                            ucap);
}
template <int ACT, bool ROT = false, bool I8 = false, uint32_t SUB = 1>
__global__ __launch_bounds__(1024) void r4dchain_gated_quant(R4D_GQ_PARAMS) {
    r4d_chain_wait_vec();
    gated_quant_fp8_body<ACT, ROT, I8, SUB>(gu, y, q, s, M, n, nkb, gu_ld, y_ld, q_ld, s_ld, gcap,
                                            ucap);
    r4d_chain_done();
}

// Per-32 E4M3 gated quantiser (MXFP8 expert down inputs, including SiTU with optional UE8M0
// power-of-two scales): four 8-lane sub-groups per wave, DPP sub-group absmax, byte-identical to
// situ_mul/silu_mul + quant_act_fp8(group=32).
template <int ACT, bool UE8M0>
__device__ __forceinline__ void gated_quant_fp8_g32_body(R4D_GQ_PARAMS) {
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint32_t sub = lane >> 3, slane = lane & 7u;
    const uint16_t* __restrict__ gr = gu + (size_t)row * gu_ld;
    uint16_t* __restrict__ yr = y ? y + (size_t)row * y_ld : nullptr;
    uint8_t*  __restrict__ qr = q + (size_t)row * q_ld;
    const bool vec_al = (((uintptr_t)gr & 7u) == 0u) && ((n & 3u) == 0u);
    const bool y_vec_al = yr && (((uintptr_t)yr & 7u) == 0u) && ((n & 3u) == 0u);

    for (uint32_t wbase = wave * 4u; wbase < nkb; wbase += (blockDim.x / kWave) * 4u) {
        const uint32_t kb = wbase + sub;
        const uint32_t c0 = kb * 32u + slane * 4u;
        float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (c0 < n) {
            uint16_t gb[4], ub[4];
            if (vec_al) {
                const uint2 gv = *reinterpret_cast<const uint2*>(gr + c0);
                const uint2 uv = *reinterpret_cast<const uint2*>(gr + n + c0);
                gb[0] = (uint16_t)gv.x; gb[1] = (uint16_t)(gv.x >> 16);
                gb[2] = (uint16_t)gv.y; gb[3] = (uint16_t)(gv.y >> 16);
                ub[0] = (uint16_t)uv.x; ub[1] = (uint16_t)(uv.x >> 16);
                ub[2] = (uint16_t)uv.y; ub[3] = (uint16_t)(uv.y >> 16);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    gb[j] = gr[c0 + j];
                    ub[j] = gr[n + c0 + j];
                }
            }
            uint16_t ho[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g = bf2f(gb[j]);
                uint16_t h;
                if constexpr (ACT == 3) {
                    const float ga = gcap > 0.0f ? gcap * tanhf(g / gcap) : g;
                    const float uv = bf2f(ub[j]);
                    const float ua = ucap > 0.0f ? ucap * tanhf(uv / ucap) : uv;
                    h = f2bf(ga * (1.0f / (1.0f + expf(-g))) * ua);
                } else if constexpr (ACT == 4) {
                    const float k0 = 0.7978845608028654f, k1 = 0.044715f;
                    const float a = 0.5f * g * (1.0f + tanhf(k0 * (g + k1 * g * g * g)));
                    h = f2bf(a * bf2f(ub[j]));
                } else {
                    const float a = ACT == 0 ? g / (1.0f + expf(-g)) : 1.0f / (1.0f + expf(-g));
                    h = f2bf(a * bf2f(ub[j]));
                }
                ho[j] = h;
                v[j] = bf2f(h);
            }
            if (yr) {
                if (y_vec_al) {
                    *reinterpret_cast<uint2*>(yr + c0) = uint2{
                        (uint32_t)ho[0] | ((uint32_t)ho[1] << 16),
                        (uint32_t)ho[2] | ((uint32_t)ho[3] << 16)
                    };
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) yr[c0 + j] = ho[j];
                }
            }
        }
        float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        m = fmaxf(m, r4d_xor_lane<4>(m));
        m = fmaxf(m, r4d_xor_lane<2>(m));
        m = fmaxf(m, r4d_xor_lane<1>(m));
        const float sc = m > 0.0f
            ? (UE8M0 ? gq_ue8m0_ceil(m * (1.0f / 448.0f)) : m * (1.0f / 448.0f))
            : 1.0f;
        if (slane == 0 && kb < nkb) s[(size_t)row * s_ld + kb] = sc;
        const float inv = 1.0f / sc;
        const uint32_t pk = q8_pack4<false>(v[0], v[1], v[2], v[3], inv);
        if (c0 < n) *(uint32_t*)(qr + c0) = pk;
    }
}
template <int ACT, bool UE8M0>
__global__ __launch_bounds__(1024) void gated_quant_fp8_g32_kernel(R4D_GQ_PARAMS) {
    gated_quant_fp8_g32_body<ACT, UE8M0>(gu, y, q, s, M, n, nkb, gu_ld, y_ld, q_ld, s_ld, gcap, ucap);
}
template <int ACT, bool UE8M0>
__global__ __launch_bounds__(1024) void r4dchain_gated_quant_g32(R4D_GQ_PARAMS) {
    r4d_chain_wait_vec();
    gated_quant_fp8_g32_body<ACT, UE8M0>(gu, y, q, s, M, n, nkb, gu_ld, y_ld, q_ld, s_ld, gcap, ucap);
    r4d_chain_done();
}
#undef R4D_GQ_PARAMS

// -------------------------------------------------- gate . x -> quant, two source buffers
//
// The same epilogue with the gate in a separate buffer. For gated attention, `x` is the attention
// output [T, n_head * head_dim] and the gate is a column slice of the [q|gate] projection,
// [T * n_head, 2 * head_dim] with the gate half at `g_off`. A row is a (token, head) pair: `x` is
// then contiguous, the gate a fixed stride apart, and the scale plane [T * n_head, head_dim / 128]
// is byte-identical to the [T, n_head * head_dim / 128] the out projection reads. Replaces three
// launches (sigmoid, multiply, quantise) per attention layer.
//
// ACT 2 is the product with no activation: the unfused pair is `mul` then the quantiser, so the
// gate is not rounded on its own and the product is rounded once, as mul_bf16 does.
//
// ROT (with I8: gate_had_quant_i8g) puts the width-128 Hadamard between the bf16-rounded product
// and the absmax, as gated_quant_fp8_kernel's ROT, for an out projection stored rotated: the codes
// are had_quant_act_i8g's over `y`.
// SUB 2 (rotated int8 only) is IQ8R's 256-wide group, as in norm_quant_row; a row (one head) is
// then whole 256s.
// The body of gate_quant_fp8_kernel and of its chained form r4dchain_gate_quant; no block returns
// early.
#define R4D_GTQ_PARAMS const uint16_t* __restrict__ g, const uint16_t* __restrict__ x,           \
    uint16_t* __restrict__ y, uint8_t* __restrict__ q, float* __restrict__ s, uint32_t n,         \
    uint32_t nkb, uint32_t g_ld, uint32_t x_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld,    \
    uint32_t x_grp_cols, size_t x_grp_stride
template <int ACT, bool I8 = false, bool ROT = false, uint32_t SUB = 1>
__device__ __forceinline__ void gate_quant_fp8_body(R4D_GTQ_PARAMS) {
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint16_t* __restrict__ gr = g + (size_t)row * g_ld;
    const uint16_t* __restrict__ xr = x + (size_t)row * x_ld;
    uint16_t* __restrict__ yr = y ? y + (size_t)row * y_ld : nullptr;
    uint8_t*  __restrict__ qr = q + (size_t)row * q_ld;

    for (uint32_t kb = wave; kb < nkb; kb += blockDim.x / kWave) {
        float v[SUB][4];
        uint32_t c0[SUB];
#pragma unroll
        for (uint32_t b = 0; b < SUB; ++b) {
            c0[b] = (kb * SUB + b) * kGroup + lane * 4u;
#pragma unroll
            for (int j = 0; j < 4; ++j) v[b][j] = 0.0f;
            // One branch for all four columns; see norm_quant_row.
            if (c0[b] < n) {
                const uint32_t xg_id = x_grp_stride ? (c0[b] / x_grp_cols) : 0u;
                const uint32_t xg_col = x_grp_stride ? (c0[b] - xg_id * x_grp_cols) : c0[b];
                const uint16_t* __restrict__ xg = xr + (size_t)xg_id * x_grp_stride;
                uint16_t gb[4], xb[4];
                if ((((uintptr_t)(gr + c0[b]) & 7u) == 0u) &&
                    (((uintptr_t)(xg + xg_col) & 7u) == 0u) && (c0[b] + 4u <= n)) {
                    const uint2 gv2 = *reinterpret_cast<const uint2*>(gr + c0[b]);
                    const uint2 xv2 = *reinterpret_cast<const uint2*>(xg + xg_col);
                    gb[0] = (uint16_t)gv2.x; gb[1] = (uint16_t)(gv2.x >> 16);
                    gb[2] = (uint16_t)gv2.y; gb[3] = (uint16_t)(gv2.y >> 16);
                    xb[0] = (uint16_t)xv2.x; xb[1] = (uint16_t)(xv2.x >> 16);
                    xb[2] = (uint16_t)xv2.y; xb[3] = (uint16_t)(xv2.y >> 16);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        gb[j] = gr[c0[b] + j];
                        xb[j] = xg[xg_col + j];
                    }
                }
                uint16_t ho[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint16_t h;
                    if (ACT == 2) {
                        h = f2bf(bf2f(gb[j]) * bf2f(xb[j]));
                    } else {
                        const float gv = bf2f(gb[j]);
                        const uint16_t ab =
                            f2bf(ACT == 0 ? gv / (1.0f + expf(-gv)) : 1.0f / (1.0f + expf(-gv)));
                        h = f2bf(bf2f(ab) * bf2f(xb[j]));
                    }
                    ho[j] = h;
                    v[b][j] = bf2f(h);
                }
                if (yr) {
                    if ((((uintptr_t)(yr + c0[b]) & 7u) == 0u) && (c0[b] + 4u <= n)) {
                        *reinterpret_cast<uint2*>(yr + c0[b]) =
                            make_uint2((uint32_t)ho[0] | ((uint32_t)ho[1] << 16),
                                       (uint32_t)ho[2] | ((uint32_t)ho[3] << 16));
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) yr[c0[b] + j] = ho[j];
                    }
                }
            }
            // The rotated launcher requires n % 128 == 0, so no rotated group contains padding.
            if constexpr (ROT) r4d_fwht_wave<(int)kGroup>(v[b], (int)lane);
        }
        quant_groups<I8, SUB>(v, s, qr, (size_t)row * s_ld + kb, c0, n, lane);
    }
}
template <int ACT, bool I8 = false, bool ROT = false, uint32_t SUB = 1>
__global__ __launch_bounds__(1024) void gate_quant_fp8_kernel(R4D_GTQ_PARAMS) {
    gate_quant_fp8_body<ACT, I8, ROT, SUB>(g, x, y, q, s, n, nkb, g_ld, x_ld, y_ld, q_ld, s_ld,
                                           x_grp_cols, x_grp_stride);
}
template <int ACT, bool I8 = false, bool ROT = false, uint32_t SUB = 1>
__global__ __launch_bounds__(1024) void r4dchain_gate_quant(R4D_GTQ_PARAMS) {
    r4d_chain_wait_vec();
    gate_quant_fp8_body<ACT, I8, ROT, SUB>(g, x, y, q, s, n, nkb, g_ld, x_ld, y_ld, q_ld, s_ld,
                                           x_grp_cols, x_grp_stride);
    r4d_chain_done();
}
#undef R4D_GTQ_PARAMS

// -------------------------------------------------------- all-reduce -> rmsnorm -> quant
//
// The same norm with the tensor-parallel all-reduce that always precedes it folded in (o_proj,
// out_proj and down_proj outputs are all-reduced, then normalised). Saves a launch, a dispatch gap
// and a round trip through memory. The int8 path has the same fusion (r4d_ar_ln_had_quant_i8).
//
// Partitioned by row: r4d_ar_oneshot_2rank_exact gives block b a contiguous range of 16B words with
// its own flag and no grid barrier, but a sum of squares needs whole rows. Rows are contiguous, so a
// row range is a word range; both ranks derive it from (M, gridDim.x), keeping the handshake
// per block.
//
// Bit-identical to the pair it replaces. Pass two is norm_quant_row. Pass one reproduces the
// all-reduce's arithmetic (an f32 sum stored as bf16, as in r4d_ar_oneshot_2rank_exact's vadd) and
// stores it back into `x`, as the replaced kernel did, so other readers of `x` see the same bytes.
// Both sum the squares in the standalone norm's partition (lanes_sumsq).
//
// Both wires are served. Above --tp-wire-min-kb the message is sent 6-bit rotated; a step carries
// n_seq * (1 + n_spec) rows, so it crosses that floor from the second concurrent sequence on, and
// an exact-wire-only fusion would rarely apply.
//
// The compressed wire is r4d_ar_oneshot_2rank_wht6's format (orthonormal Walsh-Hadamard over 64,
// amax-scaled, 6 uniform bits plus a bf16 scale) packed in chunks of 512 elements instead of 2048.
// Rotation and amax close over a 64-element group, so the bytes are identical; the chunk size only
// sets ownership. A chunk may not straddle a row (both ranks must agree on a block's bytes), and a
// wave owns a whole chunk, so a smaller chunk employs more waves (see r4d_ar_ln_had_quant_i8.hip).
// A row of whole 64-element groups that is not whole chunks (TranslateGemma's 5376 = 10.5 chunks)
// ends in a partial chunk: its missing groups go out as zeros and are not stored back. Every real
// group is the same 64 elements as in the flat message, so its bytes, and the sum, are the
// standalone wire's; with whole chunks the mapping is the flat one.
//
// The reduced row goes back to global `x`, not LDS: unlike the int8 twin this norm needs no
// in-place rotation, and pass two re-reads the row L1-hot as the standalone norm does.
//
// This rank's own packed half also goes to global, in the standalone kernel's side buffer
// (`loc_pack`). LDS (64 KiB) holds only ~15 rows of ~4 KiB packed halves at n = 5120, while one op
// serves M = 8 through a 2048-row prefill chunk; a refused launch would abort the step. The side
// buffer costs 0.75 bytes per element, written and read back from L2.
#define R4D_ARQ_SPIN_MAX 4000000000ULL

#define ARQ_GROUP 64
#define ARQ_BITS 6
#define ARQ_EPL 8
#define ARQ_LPG (ARQ_GROUP / ARQ_EPL)                    /* 8 lanes span one group */
#define ARQ_WV 32
#define ARQ_GPW (ARQ_WV * ARQ_EPL / ARQ_GROUP)           /* 4 groups a wave-iteration */
#define ARQ_CG 8                                         /* groups a chunk */
#define ARQ_CE (ARQ_CG * ARQ_GROUP)                      /* 512 elements a chunk */
#define ARQ_ITERS (ARQ_CE / (ARQ_WV * ARQ_EPL))          /* 2 iterations to cover a chunk */
#define ARQ_NWORD (ARQ_ITERS * ARQ_EPL * ARQ_BITS / 32)  /* 3 dwords a lane holds for a chunk */
#define ARQ_CBYTES (ARQ_CE * ARQ_BITS / 8)               /* 384 wire bytes a chunk */
#define ARQ_QMAX ((1 << (ARQ_BITS - 1)) - 1)
#define ARQ_QMIN (-(1 << (ARQ_BITS - 1)))
#define ARQ_MASK ((1u << ARQ_BITS) - 1u)

// `lo ? (v + o) : (o - v)` written as `o + (lo ? v : -v)`: the sign flip is one XOR with a mask
// uniform over the stage, removing the select. Bit-identical, since IEEE negation is exact.
template <int M>
__device__ __forceinline__ void arq_xstage(float* v, int lig) {
    const unsigned int sm = (lig & M) ? 0x80000000u : 0u;
#pragma unroll
    for (int i = 0; i < ARQ_EPL; ++i) {
        const float o = r4d_xor_lane<M>(v[i]);
        v[i] = __int_as_float(__float_as_int(v[i]) ^ sm) + o;
    }
}

// Orthonormal Walsh-Hadamard over one group; its own inverse, so this also undoes it.
__device__ __forceinline__ void arq_wht(float* v, int lig) {
    static_assert(ARQ_LPG == 8, "the cross-lane stages are unrolled for a group of 8 lanes");
#pragma unroll
    for (int h = 1; h < ARQ_EPL; h <<= 1)
#pragma unroll
        for (int i = 0; i < ARQ_EPL; ++i)
            if ((i & h) == 0) { const float a = v[i], c = v[i ^ h]; v[i] = a + c; v[i ^ h] = a - c; }
    arq_xstage<1>(v, lig);
    arq_xstage<2>(v, lig);
    arq_xstage<4>(v, lig);
    const float nrm = rsqrtf((float)ARQ_GROUP);
#pragma unroll
    for (int i = 0; i < ARQ_EPL; ++i) v[i] *= nrm;
}

__device__ __forceinline__ void arq_store_rel(unsigned int* p, unsigned int v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Single packed kernel-argument block placed at kernarg offset 0 for the 2-rank fused all-reduce +
// RMSNorm + quantisation kernels. Reloading each sub-phase's arguments through fq_ar_karg() reads
// from scalar L1 instead of hoarding all phases' pointers simultaneously in SGPRs across barriers.
struct FqArKargs {
    uint16_t*     x;
    uint16_t*     res;
    const void*   w;
    const void*   wp;
    uint16_t*     y;
    uint8_t*      q;
    float*        s;
    int4*         peer_base;
    const int4*   my_base;
    unsigned int* peer_flags;
    unsigned int* my_flags;
    unsigned int* seq_ctrs;
    char*         loc_pack;
    long long*    gate;
    unsigned int* gate_ctr;
    long          loc_scale_off;
    long          stage;
    int           M;
    uint32_t      n;
    uint32_t      nkb;
    float         eps;
    float         wadd;
    uint32_t      r_ld;
    uint32_t      y_ld;
    uint32_t      q_ld;
    uint32_t      s_ld;
    int           slot_stride16;
    int           drain;
    int           acq;
    unsigned int  nbw;
    int           batch_rows;
    int           w_f32;
};
static_assert(sizeof(FqArKargs) <= RAD_CHAIN_KARG_OFF,
              "FqArKargs overlaps chain record");

typedef const __attribute__((address_space(4))) FqArKargs FqArKargsKarg;
using FqArKarg = FqArKargsKarg*;
__device__ __forceinline__ FqArKarg fq_ar_karg() {
    FqArKarg p = (FqArKarg)__builtin_amdgcn_kernarg_segment_ptr();
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+s"(p));
#endif
    return p;
}

// Push-check publish and release using DPP wave reduction and an LDS-only barrier (matching
// r4d_ar_word_handshake's protocol without __syncthreads()'s vector-cache invalidation).
// Under drain == 4 (`late == true`), every wave flushes its pushed stores before the LDS barrier
// so wave 0's release store of the check word cannot overtake waves 1..nw-1's peer writes.
__device__ __forceinline__ void fq_archk_publish_nw(
    unsigned int hck, unsigned int* peer_flags, unsigned int nbw,
    unsigned int slot, unsigned int b, unsigned int seq, int drain, bool late,
    unsigned int* s_ck, uint32_t nw) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    hck = fq_wave_sum_u32(hck);
    if (lane == 0u) s_ck[wave] = hck;
    if (drain == 1 || late) __threadfence_system();
    else asm volatile("s_wait_storecnt 0x0" ::: "memory");
    r4d_lds_barrier();
    if (tid == 0u) {
        unsigned int t = 0u;
        for (uint32_t w = 0u; w < nw; ++w) t += s_ck[w];
        unsigned int* const cw = r4d_archk_word(peer_flags, nbw, slot, b);
        if (late) {
            arq_store_rel(cw, t + seq * R4D_ARCHK_SALT);
        } else {
            __hip_atomic_store(cw, t + seq * R4D_ARCHK_SALT, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_SYSTEM);
            if (drain == 2) __threadfence_system();
            arq_store_rel(&peer_flags[b], seq);
        }
    }
}

template <uint32_t THR>
__device__ __forceinline__ void fq_archk_publish(
    unsigned int hck, unsigned int* peer_flags, unsigned int nbw,
    unsigned int slot, unsigned int b, unsigned int seq, int drain, bool late,
    unsigned int* s_ck) {
    constexpr uint32_t kNW = THR / kWave;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    hck = fq_wave_sum_u32(hck);
    if (lane == 0u) s_ck[wave] = hck;
    if (drain == 1 || late) __threadfence_system();
    else asm volatile("s_wait_storecnt 0x0" ::: "memory");
    r4d_lds_barrier();
    if (tid == 0u) {
        unsigned int t = 0u;
#pragma unroll
        for (uint32_t w = 0; w < kNW; ++w) t += s_ck[w];
        unsigned int* const cw = r4d_archk_word(peer_flags, nbw, slot, b);
        if (late) {
            arq_store_rel(cw, t + seq * R4D_ARCHK_SALT);
        } else {
            __hip_atomic_store(cw, t + seq * R4D_ARCHK_SALT, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_SYSTEM);
            if (drain == 2) __threadfence_system();
            arq_store_rel(&peer_flags[b], seq);
        }
    }
}

// Push-check verification loop using DPP wave reduction and LDS-only barriers on the common first
// pass, falling back to a full vector-cache acquire fence and retry when peer writes are in flight.
template <typename F>
__device__ __forceinline__ void fq_archk_wait_nw(
    unsigned int* my_flags, unsigned int nbw, unsigned int slot,
    unsigned int b, unsigned int seq, unsigned int* s_ck, unsigned int& s_ok,
    uint32_t nw, const F& rehash) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const unsigned long long t0 = (tid == 0u) ? wall_clock64() : 0ull;
    for (;;) {
        const unsigned int want = (tid == 0u)
            ? __hip_atomic_load(r4d_archk_word(my_flags, nbw, slot, b),
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
            : 0u;
        unsigned int h = 0u;
        rehash(h);
        h = fq_wave_sum_u32(h);
        if (lane == 0u) s_ck[wave] = h;
        r4d_lds_barrier();
        if (tid == 0u) {
            unsigned int t = 0u;
            for (uint32_t w = 0u; w < nw; ++w) t += s_ck[w];
            const bool ok = (t + seq * R4D_ARCHK_SALT == want);
            if (!ok && wall_clock64() - t0 > R4D_ARCHK_DEADLINE) __builtin_trap();
            s_ok = ok ? 1u : 0u;
        }
        r4d_lds_barrier();
        if (s_ok) return;
        r4d_lds_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(2);
    }
}

template <uint32_t THR, typename F>
__device__ __forceinline__ void fq_archk_wait(
    unsigned int* my_flags, unsigned int nbw, unsigned int slot,
    unsigned int b, unsigned int seq, unsigned int* s_ck, unsigned int& s_ok,
    const F& rehash) {
    constexpr uint32_t kNW = THR / kWave;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const unsigned long long t0 = (tid == 0u) ? wall_clock64() : 0ull;
    for (;;) {
        const unsigned int want = (tid == 0u)
            ? __hip_atomic_load(r4d_archk_word(my_flags, nbw, slot, b),
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
            : 0u;
        unsigned int h = 0u;
        rehash(h);
        h = fq_wave_sum_u32(h);
        if (lane == 0u) s_ck[wave] = h;
        r4d_lds_barrier();
        if (tid == 0u) {
            unsigned int t = 0u;
#pragma unroll
            for (uint32_t w = 0; w < kNW; ++w) t += s_ck[w];
            const bool ok = (t + seq * R4D_ARCHK_SALT == want);
            if (!ok && wall_clock64() - t0 > R4D_ARCHK_DEADLINE) __builtin_trap();
            s_ok = ok ? 1u : 0u;
        }
        r4d_lds_barrier();
        if (s_ok) return;
        r4d_lds_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(2);
    }
}

// POST: a sandwich-norm junction (Gemma 3): the reduced sum is post-normed against `wp` before the
// residual add, `v = bf16(sum * s1 * (wp + wadd))` with s1 the sum's own rms, as rmsnorm_quant_i8's
// POST computes it. `x` still receives the reduced sum. Either wire (the compressed one has already
// stored the sum into `x`); a residual only.
//
// HI8: ar_rmsnorm_had_quant_i8g, pass two in norm_quant_row's rotated int8 form. The reduction and
// the norm are untouched, so `x`, the residual and `y` are ar_rmsnorm_quant_fp8's bytes. SUB 2
// (with HI8) is IQ8R's 256-wide scale group, as norm_quant_row's; `nkb` then counts groups.
// PAD (wire 6 only): the row is whole 64-element groups but not whole chunks, so its last chunk is
// padded and a chunk's elements are found by (row, chunk in row). Without it, for a row of whole
// chunks, the flat chunk index gives the element offset.
// CH `r4dchain`: the chained form (r4d_chain.h); no block returns early.
//
// QZ false is the norm alone (ar_rmsnorm, for a block whose linears read bf16): the same `y`
// stores, no codes, the exact wire only.
template <bool WF32, bool RES, uint32_t THR, int WIRE, bool POST = false, bool HI8 = false,
          bool PAD = false, uint32_t SUB = 1, class CH = R4dUnchained, bool QZ = true>
__global__ __launch_bounds__(THR) void ar_rmsnorm_quant_fp8_kernel(FqArKargs K_arg) {
    (void)K_arg;
    if constexpr (WIRE == 0 && (HI8 || !QZ)) {
        const FqArKarg Kw0 = fq_ar_karg();
        if (!Kw0->stage) r4d_ar_link_wake(Kw0->peer_flags, Kw0->nbw);
    }
    if (CH::on) r4d_chain_wait();
    constexpr uint32_t kNW = THR / kWave;
    __shared__ alignas(16) float lds[kNW];
    __shared__ unsigned int s_seq, s_slot;
    __shared__ unsigned int s_ck_put[kNW], s_ck_chk[kNW], s_ck_ok;
    __shared__ long long s_gate_word;
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (ARQ_WV - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const int lig = (int)(lane & (ARQ_LPG - 1u)), gw = (int)(lane / ARQ_LPG);

    int r0, r1, cpr, gpr, c00, cpb;
    {
        const FqArKarg K0 = fq_ar_karg();
        const long long gw0 = r4d_ar_link_word(K0->gate, tid);
        if (tid == 0u) s_gate_word = gw0;
        /* Integer arithmetic only, so both ranks land on the same split. */
        r0 = (int)(((long)b * K0->M) / nb);
        r1 = (int)(((long)(b + 1) * K0->M) / nb);
        /* Chunks per row and this block's window into the global chunk numbering, derived
         * identically on both ranks from (M, nb, n). */
        const uint32_t n = K0->n;
        cpr = WIRE ? (int)(PAD ? (n + ARQ_CE - 1) / ARQ_CE : n / ARQ_CE) : 0;
        gpr = (int)(n / ARQ_GROUP);
        c00 = r0 * cpr;
        cpb = (r1 - r0) * cpr;
        r4d_ar_seq_take(K0->seq_ctrs, K0->nbw, s_seq, s_slot);   /* device-resident, replay-safe */
    }
    (void)lig; (void)gw; (void)cpr; (void)gpr; (void)c00; (void)cpb;

    unsigned int hck = 0u;   // the push check (r4d_ar_seq.h)
    {
        const FqArKarg Kp = fq_ar_karg();
        const unsigned int sq = s_seq;
        const unsigned int slot = s_slot;
        int4* const ps = Kp->peer_base + (size_t)slot * Kp->slot_stride16;
        const uint32_t n = Kp->n;
        const uint16_t* const x = Kp->x;
        if (Kp->drain == 4) {
            if (tid == 0u) arq_store_rel(&Kp->peer_flags[b], sq);
            const unsigned long long t0 = wall_clock64();
            while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
        }
        if constexpr (WIRE == 0) {
            /* Push my rows into the peer's slot. `x` is a tight [M][n] of bf16 (the launcher
             * refuses a pitched one), so a row range is a 16B-word range. */
            const int wpr = (int)(n >> 3);
            const int wend = r1 * wpr;
            const int4* const in4 = (const int4*)x;
            for (int k = r0 * wpr + (int)tid; k < wend; k += (int)THR) {
                const int4 v = in4[k];
                ps[k] = v;
                hck += r4d_archk_u4(v, 4u * (unsigned)k);
            }
        } else {
            /* The slot is split as in the standalone compressed all-reduce: packed symbols from
             * the base, bf16 group scales from half way up. Group indices are global over [M][n]. */
            char* const p_pay = (char*)ps;
            unsigned short* const p_sc =
                (unsigned short*)((char*)ps + (size_t)(Kp->slot_stride16 >> 1) * 16);
            unsigned int* const Lpk = (unsigned int*)Kp->loc_pack;
            float* const Lsc = (float*)(Kp->loc_pack + Kp->loc_scale_off);
            for (int ci = (int)wave; ci < cpb; ci += (int)(THR / ARQ_WV)) {
                const int c = c00 + ci;
                unsigned int acc[ARQ_NWORD];
#pragma unroll
                for (int wi = 0; wi < ARQ_NWORD; ++wi) acc[wi] = 0u;
#pragma unroll
                for (int t = 0; t < ARQ_ITERS; ++t) {
                    const int g = c * ARQ_CG + t * ARQ_GPW + gw;
                    float v[ARQ_EPL];
                    if constexpr (PAD) {
                        const int cr = c / cpr, gr = (c - cr * cpr) * ARQ_CG + t * ARQ_GPW + gw;
                        const bool live = gr < gpr;
                        const long off = (long)cr * n + (long)gr * ARQ_GROUP + (long)lig * ARQ_EPL;
#pragma unroll
                        for (int i = 0; i < ARQ_EPL; ++i) v[i] = live ? bf2f(x[off + i]) : 0.0f;
                    } else {
                        const long off = (long)g * ARQ_GROUP + (long)lig * ARQ_EPL;
#pragma unroll
                        for (int i = 0; i < ARQ_EPL; ++i) v[i] = bf2f(x[off + i]);
                    }
                    arq_wht(v, lig);
                    float a = 0.0f;
#pragma unroll
                    for (int i = 0; i < ARQ_EPL; ++i) a = fmaxf(a, fabsf(v[i]));
                    a = fmaxf(a, r4d_xor_lane<1>(a));
                    a = fmaxf(a, r4d_xor_lane<2>(a));
                    a = fmaxf(a, r4d_xor_lane<4>(a));
                    float sc = (a > 0.0f) ? bf2f(f2bf(a * (1.0f / (float)ARQ_QMAX))) : 1.0f;
                    if (!(sc > 0.0f)) sc = 1.0f;
                    if (lig == 0) {
                        const unsigned short sc16 = (unsigned short)(__float_as_uint(sc) >> 16);
                        p_sc[g] = sc16;
                        Lsc[g] = sc;
                        hck += r4d_archk_mix(sc16, R4D_ARCHK_U16 + (unsigned)g);
                    }
                    const float inv = 1.0f / sc;
#pragma unroll
                    for (int i = 0; i < ARQ_EPL; ++i) {
                        const unsigned int sym = (unsigned int)(
                            min(max((int)rintf(v[i] * inv), ARQ_QMIN), ARQ_QMAX) - ARQ_QMIN);
                        const int bit = (t * ARQ_EPL + i) * ARQ_BITS, wi = bit >> 5, bo = bit & 31;
                        acc[wi] |= sym << bo;
                        if (bo + ARQ_BITS > 32) acc[wi + 1] |= sym >> (32 - bo);
                    }
                }
                /* Flush lane-contiguously, widest region first, so each is one coalesced store. */
                char* const pb = p_pay + (size_t)c * ARQ_CBYTES;
                const unsigned int cd = (unsigned)c * (ARQ_CBYTES / 4);
#pragma unroll
                for (int w4 = 0; w4 + 4 <= ARQ_NWORD; w4 += 4) {
                    *(uint4*)(pb + w4 * 4 * ARQ_WV + lane * 16) =
                        make_uint4(acc[w4], acc[w4 + 1], acc[w4 + 2], acc[w4 + 3]);
                    hck += r4d_archk_u4(make_uint4(acc[w4], acc[w4 + 1], acc[w4 + 2], acc[w4 + 3]),
                                        cd + (unsigned)(w4 * ARQ_WV) + lane * 4u);
                }
                if constexpr (ARQ_NWORD % 4 >= 2) {
                    *(uint2*)(pb + (ARQ_NWORD & ~3) * 4 * ARQ_WV + lane * 8) =
                        make_uint2(acc[ARQ_NWORD & ~3], acc[(ARQ_NWORD & ~3) + 1]);
                    const unsigned int e = cd + (unsigned)((ARQ_NWORD & ~3) * ARQ_WV) + lane * 2u;
                    hck += r4d_archk_mix(acc[ARQ_NWORD & ~3], e) +
                           r4d_archk_mix(acc[(ARQ_NWORD & ~3) + 1], e + 1u);
                }
                if constexpr (ARQ_NWORD % 2 == 1) {
                    *(unsigned int*)(pb + (ARQ_NWORD - 1) * 4 * ARQ_WV + lane * 4) =
                        acc[ARQ_NWORD - 1];
                    hck += r4d_archk_mix(acc[ARQ_NWORD - 1],
                                         cd + (unsigned)((ARQ_NWORD - 1) * ARQ_WV) + lane);
                }
#pragma unroll
                for (int wi = 0; wi < ARQ_NWORD; ++wi)
                    Lpk[((size_t)c * ARQ_NWORD + wi) * ARQ_WV + lane] = acc[wi];
            }
        }
    }

    {
        const FqArKarg Kw = fq_ar_karg();
        const unsigned int sq = s_seq;
        const unsigned int slot = s_slot;
        const int drain = Kw->drain;
        fq_archk_publish<THR>(hck, Kw->peer_flags, Kw->nbw, slot, (unsigned)b, sq, drain,
                              drain == 4, s_ck_put);
        if (tid == 0u) {
            unsigned long long z = 0;
            while (r4d_ar_seq_behind(__hip_atomic_load(&Kw->my_flags[b], __ATOMIC_RELAXED,
                                                       __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
                if (++z > R4D_ARQ_SPIN_MAX) __builtin_trap();
                __builtin_amdgcn_s_sleep(1);
            }
        }
        r4d_lds_barrier();
        if (Kw->acq) __threadfence_system();
        const int4* const ms0 = Kw->my_base + (size_t)slot * Kw->slot_stride16;
        const long md = r4d_archk_md(Kw->stage, Kw->my_base);
        const char* const m_pay0 = (const char*)ms0;
        const unsigned short* const m_sc0 =
            (const unsigned short*)((const char*)ms0 + (size_t)(Kw->slot_stride16 >> 1) * 16);
        const int wpr = (int)(Kw->n >> 3);
        (void)m_pay0; (void)m_sc0; (void)wpr;
        fq_archk_wait<THR>(Kw->my_flags, Kw->nbw, slot, (unsigned)b, sq, s_ck_chk, s_ck_ok,
                           [&](unsigned int& h) {
            if constexpr (WIRE == 0) {
                for (int k = r0 * wpr + (int)tid; k < r1 * wpr; k += (int)THR)
                    h += r4d_archk_u4(r4d_archk_keep(&ms0[k], md), 4u * (unsigned)k);
            } else {
                for (int ci = (int)wave; ci < cpb; ci += (int)(THR / ARQ_WV)) {
                    const int c = c00 + ci;
                    const char* const pb = m_pay0 + (size_t)c * ARQ_CBYTES;
                    const unsigned int cd = (unsigned)c * (ARQ_CBYTES / 4);
#pragma unroll
                    for (int w4 = 0; w4 + 4 <= ARQ_NWORD; w4 += 4)
                        h += r4d_archk_u4(
                            r4d_archk_keep((const uint4*)(pb + w4 * 4 * ARQ_WV + lane * 16), md),
                            cd + (unsigned)(w4 * ARQ_WV) + lane * 4u);
                    if constexpr (ARQ_NWORD % 4 >= 2) {
                        const uint2 u = r4d_archk_keep(
                            (const uint2*)(pb + (ARQ_NWORD & ~3) * 4 * ARQ_WV + lane * 8), md);
                        const unsigned int e = cd + (unsigned)((ARQ_NWORD & ~3) * ARQ_WV) + lane * 2u;
                        h += r4d_archk_mix(u.x, e) + r4d_archk_mix(u.y, e + 1u);
                    }
                    if constexpr (ARQ_NWORD % 2 == 1)
                        h += r4d_archk_mix(
                            r4d_archk_keep((const unsigned int*)(pb + (ARQ_NWORD - 1) * 4 * ARQ_WV +
                                                                 lane * 4), md),
                            cd + (unsigned)((ARQ_NWORD - 1) * ARQ_WV) + lane);
#pragma unroll
                    for (int t = 0; t < ARQ_ITERS; ++t) {
                        const int g = c * ARQ_CG + t * ARQ_GPW + gw;
                        if (lig == 0)
                            h += r4d_archk_mix(r4d_archk_keep(&m_sc0[g], md),
                                               R4D_ARCHK_U16 + (unsigned)g);
                    }
                }
            }
        });
        if (WIRE == 6 || md) __syncthreads();
        r4d_ar_link_landed(Kw->gate, (tid == 0u) ? s_gate_word : 0LL, Kw->gate_ctr,
                           (unsigned int)nb, tid);
    }

    if constexpr (WIRE == 6) {
        /* Reduce: unpack both halves of every chunk this block owns, add in fp32, inverse-rotate,
         * and store the bf16 sum into `x`, as the standalone compressed all-reduce does. */
        const FqArKarg Kr = fq_ar_karg();
        const int4* const ms0 = Kr->my_base + (size_t)s_slot * Kr->slot_stride16;
        const long md = r4d_archk_md(Kr->stage, Kr->my_base);
        const char* const m_pay = r4d_archk_moved((const char*)ms0, md);
        const unsigned short* const m_sc = r4d_archk_moved(
            (const unsigned short*)((const char*)ms0 + (size_t)(Kr->slot_stride16 >> 1) * 16), md);
        const unsigned int* const Lpk = (const unsigned int*)Kr->loc_pack;
        const float* const Lsc = (const float*)(Kr->loc_pack + Kr->loc_scale_off);
        uint16_t* const x = Kr->x;
        const uint32_t n = Kr->n;
        for (int ci = (int)wave; ci < cpb; ci += (int)(THR / ARQ_WV)) {
            const int c = c00 + ci;
            const char* const pb = m_pay + (size_t)c * ARQ_CBYTES;
            unsigned int pac[ARQ_NWORD], lac[ARQ_NWORD];
#pragma unroll
            for (int w4 = 0; w4 + 4 <= ARQ_NWORD; w4 += 4) {
                const uint4 pq = *(const uint4*)(pb + w4 * 4 * ARQ_WV + lane * 16);
                pac[w4] = pq.x; pac[w4 + 1] = pq.y; pac[w4 + 2] = pq.z; pac[w4 + 3] = pq.w;
            }
            if constexpr (ARQ_NWORD % 4 >= 2) {
                const uint2 pu = *(const uint2*)(pb + (ARQ_NWORD & ~3) * 4 * ARQ_WV + lane * 8);
                pac[ARQ_NWORD & ~3] = pu.x; pac[(ARQ_NWORD & ~3) + 1] = pu.y;
            }
            if constexpr (ARQ_NWORD % 2 == 1)
                pac[ARQ_NWORD - 1] =
                    *(const unsigned int*)(pb + (ARQ_NWORD - 1) * 4 * ARQ_WV + lane * 4);
#pragma unroll
            for (int wi = 0; wi < ARQ_NWORD; ++wi)
                lac[wi] = Lpk[((size_t)c * ARQ_NWORD + wi) * ARQ_WV + lane];
#pragma unroll
            for (int t = 0; t < ARQ_ITERS; ++t) {
                const int gl = t * ARQ_GPW + gw;
                const int g = c * ARQ_CG + gl;
                const float psc = __uint_as_float((unsigned int)m_sc[g] << 16);
                const float lsc = Lsc[g];
                float v[ARQ_EPL];
#pragma unroll
                for (int i = 0; i < ARQ_EPL; ++i) {
                    const int bit = (t * ARQ_EPL + i) * ARQ_BITS, wi = bit >> 5, bo = bit & 31;
                    unsigned int psy = pac[wi] >> bo, lsy = lac[wi] >> bo;
                    if (bo + ARQ_BITS > 32) {
                        psy |= pac[wi + 1] << (32 - bo);
                        lsy |= lac[wi + 1] << (32 - bo);
                    }
                    /* The two ranks add the pair in opposite order; fp32 add commutes exactly, so
                     * they agree bit for bit as long as neither product is contracted into an FMA
                     * (libr4d/CMakeLists.txt passes -ffp-contract=off for this). */
                    v[i] = (float)((int)(psy & ARQ_MASK) + ARQ_QMIN) * psc
                         + (float)((int)(lsy & ARQ_MASK) + ARQ_QMIN) * lsc;
                }
                arq_wht(v, lig);
                if constexpr (PAD) {
                    const int cr = c / cpr, gr = (c - cr * cpr) * ARQ_CG + gl;
                    if (gr < gpr) {
                        const long off = (long)cr * n + (long)gr * ARQ_GROUP + (long)lig * ARQ_EPL;
#pragma unroll
                        for (int i = 0; i < ARQ_EPL; ++i) x[off + i] = f2bf(v[i]);
                    }
                } else {
                    const long off = (long)g * ARQ_GROUP + (long)lig * ARQ_EPL;
#pragma unroll
                    for (int i = 0; i < ARQ_EPL; ++i) x[off + i] = f2bf(v[i]);
                }
            }
        }
        /* Pass two reads all of `x`'s row; each wave wrote only its own chunks. */
        __syncthreads();
    }

    /* WIRE == 0: the peer's rows are now in this rank's scratch, in x's [M][n] layout. */
    constexpr bool kRowLdsCap = (WIRE == 0 && !POST && HI8 && THR == kR4dSumLanes);
    __shared__ alignas(16) uint16_t s_row_buf[kRowLdsCap ? 1024 : 1];
    {
        const FqArKarg Kn = fq_ar_karg();
        const int4* const ms0 = Kn->my_base + (size_t)s_slot * Kn->slot_stride16;
        const uint16_t* __restrict__ P =
            (const uint16_t*)r4d_archk_moved(ms0, r4d_archk_md(Kn->stage, Kn->my_base));
        uint16_t* const x = Kn->x;
        uint16_t* const res = Kn->res;
        const void* const w = Kn->w;
        const void* const wp = Kn->wp;
        uint16_t* const y = Kn->y;
        uint8_t* const q = Kn->q;
        float* const s = Kn->s;
        const uint32_t n = Kn->n, nkb = Kn->nkb;
        const float eps = Kn->eps, wadd = Kn->wadd;
        const uint32_t r_ld = Kn->r_ld, y_ld = Kn->y_ld, q_ld = Kn->q_ld, s_ld = Kn->s_ld;
        const bool use_row_lds = kRowLdsCap && n <= 1024u;
        (void)wp;

        for (int row = r0; row < r1; ++row) {
            uint16_t* __restrict__ xr = x + (size_t)row * n;
            const uint16_t* __restrict__ pr = P + (size_t)row * n;
            uint16_t* __restrict__ rr = RES ? res + (size_t)row * r_ld : nullptr;
            const uint16_t* __restrict__ nr = use_row_lds ? s_row_buf : (RES ? rr : xr);

            (void)pr;
            float ss = 0.0f;
            if constexpr (POST && RES) {
                /* Pass one reduces and takes the sum's sum of squares; pass two post-norms it,
                 * adds it into the stream and takes the stream's. */
                float s1s = 0.0f;
                for (uint32_t i = tid; i < n; i += THR) {
                    uint16_t a;
                    if constexpr (WIRE == 0) { a = f2bf(bf2f(xr[i]) + bf2f(pr[i])); xr[i] = a; }
                    else                     { a = xr[i]; }
                    if constexpr (THR == kR4dSumLanes) { const float av = bf2f(a); s1s += av * av; }
                }
                if constexpr (THR != kR4dSumLanes) { __syncthreads(); s1s = lanes_sumsq(xr, n); }
                const float s1 = rsqrtf(block_sum<THR / kWave>(s1s, lds) / (float)n + eps);
                __syncthreads();   // lds is reused by the second sum
                for (uint32_t i = tid; i < n; i += THR) {
                    const float g = WF32 ? ((const float*)wp)[i] : bf2f(((const uint16_t*)wp)[i]);
                    const uint16_t pv = f2bf(bf2f(xr[i]) * s1 * (g + wadd));
                    const uint16_t h = f2bf(bf2f(rr[i]) + bf2f(pv));
                    rr[i] = h;
                    if constexpr (THR == kR4dSumLanes) { const float v = bf2f(h); ss += v * v; }
                }
            } else
            for (uint32_t i = tid; i < n; i += THR) {
                /* The exact wire reduces here, in the norm's first pass; the compressed one
                 * already reduced into `x`. */
                uint16_t a;
                if constexpr (WIRE == 0) { a = f2bf(bf2f(xr[i]) + bf2f(pr[i])); xr[i] = a; }
                else                     { a = xr[i]; }
                uint16_t h = a;
                if (RES) { h = f2bf(bf2f(rr[i]) + bf2f(a)); rr[i] = h; }
                if constexpr (kRowLdsCap) {
                    if (use_row_lds) s_row_buf[i] = h;
                }
                const float v = bf2f(h);
                if constexpr (THR == kR4dSumLanes) ss += v * v;
                else (void)v;
            }
            if constexpr (THR != kR4dSumLanes) { __syncthreads(); ss = lanes_sumsq(nr, n); }
            /* block_sum's barrier is also what publishes pass one's stores to pass two's reads. */
            const float rs = rsqrtf(block_sum<THR / kWave>(ss, lds) / (float)n + eps);
            norm_quant_row<WF32, THR, HI8, SUB, QZ>(nr, w, y ? y + (size_t)row * y_ld : nullptr,
                                                    QZ ? q + (size_t)row * q_ld : nullptr, s,
                                                    (size_t)row * s_ld, n, nkb, rs, wadd);
            /* lds is reused by this block's next row; without the barrier a thread still reading
             * it would race the next row's write. */
            if (row + 1 < r1) {
                if constexpr (kRowLdsCap) {
                    if (use_row_lds) lds_barrier();
                    else __syncthreads();
                } else {
                    __syncthreads();
                }
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

// Word handshake matching r4d_ar_word_handshake, with a `prefetch` hook invoked after publishing
// `peer_flags[b]` and before spinning on `my_flags[b]` so independent HBM loads (norm gain,
// residual, link gate, tail parity updates) overlap the PCIe round-trip.
template <uint32_t MAX_NW, typename P, typename PRE, typename F>
__device__ __forceinline__ void fq_word_handshake_prefetch_nw(
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int nbw,
    unsigned int slot, unsigned int b, unsigned int seq, int drain,
    uint32_t nw, const P& push, const PRE& prefetch, const F& rehash) {
    __shared__ unsigned int s_wput[MAX_NW];
    __shared__ unsigned int s_wchk[MAX_NW];
    __shared__ unsigned int s_wok;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const bool late = (drain == 4);
    if (late) {
        if (tid == 0u) arq_store_rel(&peer_flags[b], seq);
        const unsigned long long t0 = wall_clock64();
        while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
    }
    unsigned int hck = 0u;
    push(hck);
    hck = fq_wave_sum_u32(hck);
    if (lane == 0u) s_wput[wave] = hck;
    if (drain == 1 || late) __threadfence_system();
    else asm volatile("s_wait_storecnt 0x0" ::: "memory");
    r4d_lds_barrier();
    if (tid == 0u) {
        unsigned int t = 0u;
        for (uint32_t w = 0u; w < nw; ++w) t += s_wput[w];
        unsigned int* const cw = r4d_archk_word(peer_flags, nbw, slot, b);
        if (late) {
            arq_store_rel(cw, t + seq * R4D_ARCHK_SALT);
        } else {
            __hip_atomic_store(cw, t + seq * R4D_ARCHK_SALT, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_SYSTEM);
            if (drain == 2) __threadfence_system();
            arq_store_rel(&peer_flags[b], seq);
        }
    }
    prefetch();
    if (tid == 0u) {
        unsigned long long z = 0;
        while (r4d_ar_seq_behind(__hip_atomic_load(&my_flags[b], __ATOMIC_RELAXED,
                                                   __HIP_MEMORY_SCOPE_SYSTEM), seq)) {
            if (++z > R4D_ARQ_SPIN_MAX) __builtin_trap();
        }
    }
    r4d_lds_barrier();
    const unsigned long long t0 = (tid == 0u) ? wall_clock64() : 0ull;
    for (;;) {
        const unsigned int want = (tid == 0u)
            ? __hip_atomic_load(r4d_archk_word(my_flags, nbw, slot, b),
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
            : 0u;
        unsigned int h = 0u;
        rehash(h);
        h = fq_wave_sum_u32(h);
        if (lane == 0u) s_wchk[wave] = h;
        r4d_lds_barrier();
        if (tid == 0u) {
            unsigned int t = 0u;
            for (uint32_t w = 0u; w < nw; ++w) t += s_wchk[w];
            const bool ok = (t + seq * R4D_ARCHK_SALT == want);
            if (!ok && wall_clock64() - t0 > R4D_ARCHK_DEADLINE) __builtin_trap();
            s_wok = ok ? 1u : 0u;
        }
        r4d_lds_barrier();
        if (s_wok) return;
        r4d_lds_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(2);
    }
}

template <uint32_t THR, typename P, typename PRE, typename F>
__device__ __forceinline__ void fq_word_handshake_prefetch(
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int nbw,
    unsigned int slot, unsigned int b, unsigned int seq, int drain,
    const P& push, const PRE& prefetch, const F& rehash) {
    constexpr uint32_t kNW = THR / kWave;
    __shared__ unsigned int s_wput[kNW];
    __shared__ unsigned int s_wchk[kNW];
    __shared__ unsigned int s_wok;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const bool late = (drain == 4);
    if (late) {
        if (tid == 0u) arq_store_rel(&peer_flags[b], seq);
        const unsigned long long t0 = wall_clock64();
        while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
    }
    unsigned int hck = 0u;
    push(hck);
    hck = fq_wave_sum_u32(hck);
    if (lane == 0u) s_wput[wave] = hck;
    if (drain == 1 || late) __threadfence_system();
    else asm volatile("s_wait_storecnt 0x0" ::: "memory");
    r4d_lds_barrier();
    if (tid == 0u) {
        unsigned int t = 0u;
#pragma unroll
        for (uint32_t w = 0; w < kNW; ++w) t += s_wput[w];
        unsigned int* const cw = r4d_archk_word(peer_flags, nbw, slot, b);
        if (late) {
            arq_store_rel(cw, t + seq * R4D_ARCHK_SALT);
        } else {
            __hip_atomic_store(cw, t + seq * R4D_ARCHK_SALT, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_SYSTEM);
            if (drain == 2) __threadfence_system();
            arq_store_rel(&peer_flags[b], seq);
        }
    }
    prefetch();
    if (tid == 0u) {
        unsigned long long z = 0;
        while (r4d_ar_seq_behind(__hip_atomic_load(&my_flags[b], __ATOMIC_RELAXED,
                                                   __HIP_MEMORY_SCOPE_SYSTEM), seq)) {
            if (++z > R4D_ARQ_SPIN_MAX) __builtin_trap();
        }
    }
    r4d_lds_barrier();
    const unsigned long long t0 = (tid == 0u) ? wall_clock64() : 0ull;
    for (;;) {
        const unsigned int want = (tid == 0u)
            ? __hip_atomic_load(r4d_archk_word(my_flags, nbw, slot, b),
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
            : 0u;
        unsigned int h = 0u;
        rehash(h);
        h = fq_wave_sum_u32(h);
        if (lane == 0u) s_wchk[wave] = h;
        r4d_lds_barrier();
        if (tid == 0u) {
            unsigned int t = 0u;
#pragma unroll
            for (uint32_t w = 0; w < kNW; ++w) t += s_wchk[w];
            const bool ok = (t + seq * R4D_ARCHK_SALT == want);
            if (!ok && wall_clock64() - t0 > R4D_ARCHK_DEADLINE) __builtin_trap();
            s_wok = ok ? 1u : 0u;
        }
        r4d_lds_barrier();
        if (s_wok) return;
        r4d_lds_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(2);
    }
}

// Pure raw load of one scale group's norm gains into registers (no dependent ALU so wave 0
// enters the my_flags poll without waiting on HBM latency).
template <uint32_t SUB>
__device__ __forceinline__ void preload_norm_gain_raw(
    const void* __restrict__ w, bool w_f32, uint32_t n, uint32_t nkb,
    uint32_t lw, uint32_t lane, uint4 (&g_raw)[SUB]) {
    if (lw >= nkb) return;
    typedef uint32_t u4a4 __attribute__((ext_vector_type(4), aligned(4)));
    typedef uint32_t u2a2 __attribute__((ext_vector_type(2), aligned(2)));
    const uint32_t l4 = lane * 4u;
#pragma unroll
    for (uint32_t sb = 0; sb < SUB; ++sb) {
        const uint32_t c_base = (lw * SUB + sb) * kGroup;
        if (c_base + l4 < n) {
            if (w_f32) {
                const u4a4 gv = *reinterpret_cast<const u4a4*>(((const float*)w + c_base) + l4);
                g_raw[sb] = make_uint4(gv[0], gv[1], gv[2], gv[3]);
            } else {
                const u2a2 gv = *reinterpret_cast<const u2a2*>(((const uint16_t*)w + c_base) + l4);
                g_raw[sb] = make_uint4(gv[0], gv[1], 0u, 0u);
            }
        } else {
            g_raw[sb] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <uint32_t SUB, bool NR_ALIGNED8 = true>
__device__ __forceinline__ void norm_quant_group_prew_raw(
    const uint16_t* __restrict__ nr, const uint4 (&g_raw)[SUB], bool w_f32, float wadd,
    uint16_t* __restrict__ yr, uint8_t* __restrict__ qr, float* __restrict__ s,
    size_t s_row, uint32_t n, uint32_t kb, uint32_t lane, float rs) {
    float g_pre[SUB][4];
#pragma unroll
    for (uint32_t sb = 0; sb < SUB; ++sb) {
        if (w_f32) {
            g_pre[sb][0] = __uint_as_float(g_raw[sb].x) + wadd;
            g_pre[sb][1] = __uint_as_float(g_raw[sb].y) + wadd;
            g_pre[sb][2] = __uint_as_float(g_raw[sb].z) + wadd;
            g_pre[sb][3] = __uint_as_float(g_raw[sb].w) + wadd;
        } else {
            g_pre[sb][0] = bf16w_lo(g_raw[sb].x) + wadd;
            g_pre[sb][1] = bf16w_hi(g_raw[sb].x) + wadd;
            g_pre[sb][2] = bf16w_lo(g_raw[sb].y) + wadd;
            g_pre[sb][3] = bf16w_hi(g_raw[sb].y) + wadd;
        }
    }
    norm_quant_group_prew<SUB, NR_ALIGNED8>(nr, g_pre, yr, qr, s, s_row, n, kb, lane, rs);
}

// Shared RMSNorm + FWHT128 + int8 quantisation epilogue over LDS-staged rows `s_row[0..nrow)` for
// the register-preloaded decode kernels (THR = 128 or 256). Preserves kR4dSumLanes' exact 8-wave
// sum-of-squares partition at both widths and processes 2 rows concurrently when THR == 256,
// nkb <= 4, and nrow > 1.
template <uint32_t THR, uint32_t SUB>
__device__ __forceinline__ void fq_reg_norm_quant_rows(
    const uint16_t* s_row, float s_red[2][2][8], const uint4 (&g_raw)[SUB],
    bool w_f32, float wadd, uint16_t* __restrict__ y, uint8_t* __restrict__ q,
    float* __restrict__ s, int r0, int nrow, uint32_t n, uint32_t nkb, float eps,
    uint32_t y_ld, uint32_t q_ld, uint32_t s_ld) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    if constexpr (THR == 128u) {
        for (int ro = 0; ro < nrow; ++ro) {
            const int row = r0 + ro;
            const uint16_t* const nr = s_row + (size_t)ro * n;
            float ss0 = 0.0f, ss1 = 0.0f;
            for (uint32_t i = tid; i < n; i += kR4dSumLanes) {
                const float vf = bf2f(nr[i]);
                ss0 += vf * vf;
            }
            for (uint32_t i = tid + 128u; i < n; i += kR4dSumLanes) {
                const float vf = bf2f(nr[i]);
                ss1 += vf * vf;
            }
            ss0 = r4d_wave_sum(ss0);
            ss1 = r4d_wave_sum(ss1);
            if (lane == 0u) {
                s_red[ro & 1][0][wave]      = ss0;
                s_red[ro & 1][0][wave + 4u] = ss1;
            }
            r4d_lds_barrier();
            if (wave < nkb) {
                const float4 v0 = *reinterpret_cast<const float4*>(&s_red[ro & 1][0][0]);
                const float4 v1 = *reinterpret_cast<const float4*>(&s_red[ro & 1][0][4]);
                float tot = 0.0f;
                tot += v0.x; tot += v0.y; tot += v0.z; tot += v0.w;
                tot += v1.x; tot += v1.y; tot += v1.z; tot += v1.w;
                const float rs = rsqrtf(tot / (float)n + eps);
                norm_quant_group_prew_raw<SUB, true>(
                    nr, g_raw, w_f32, wadd, y ? y + (size_t)row * y_ld : nullptr,
                    q + (size_t)row * q_ld, s, (size_t)row * s_ld, n, wave, lane, rs);
            }
        }
    } else {
        const bool par2 = (nkb <= 4u && nrow > 1);
        if (par2) {
            const uint32_t rb_id = wave >> 2;
            const uint32_t lw = wave & 3u;
            const uint32_t ltid = lw * kWave + lane;
            for (int ro0 = 0, bi = 0; ro0 < nrow; ro0 += 2, ++bi) {
                const int ro = ro0 + (int)rb_id;
                const bool live = (ro < nrow);
                const int row = r0 + ro;
                const uint16_t* const nr = live ? (s_row + (size_t)ro * n) : nullptr;
                float ss0 = 0.0f, ss1 = 0.0f;
                if (live) {
                    for (uint32_t i = ltid; i < n; i += kR4dSumLanes) {
                        const float vf = bf2f(nr[i]);
                        ss0 += vf * vf;
                    }
                    for (uint32_t i = ltid + 128u; i < n; i += kR4dSumLanes) {
                        const float vf = bf2f(nr[i]);
                        ss1 += vf * vf;
                    }
                }
                ss0 = r4d_wave_sum(ss0);
                ss1 = r4d_wave_sum(ss1);
                if (lane == 0u) {
                    s_red[bi & 1][rb_id][lw]      = ss0;
                    s_red[bi & 1][rb_id][lw + 4u] = ss1;
                }
                r4d_lds_barrier();
                if (live && lw < nkb) {
                    const float4 v0 = *reinterpret_cast<const float4*>(&s_red[bi & 1][rb_id][0]);
                    const float4 v1 = *reinterpret_cast<const float4*>(&s_red[bi & 1][rb_id][4]);
                    float tot = 0.0f;
                    tot += v0.x; tot += v0.y; tot += v0.z; tot += v0.w;
                    tot += v1.x; tot += v1.y; tot += v1.z; tot += v1.w;
                    const float rs = rsqrtf(tot / (float)n + eps);
                    norm_quant_group_prew_raw<SUB, true>(
                        nr, g_raw, w_f32, wadd, y ? y + (size_t)row * y_ld : nullptr,
                        q + (size_t)row * q_ld, s, (size_t)row * s_ld, n, lw, lane, rs);
                }
            }
        } else {
            for (int ro = 0; ro < nrow; ++ro) {
                const int row = r0 + ro;
                const uint16_t* const nr = s_row + (size_t)ro * n;
                const float ss = lanes_sumsq(nr, n);
                const float rs = rsqrtf(block_sum_lds<8u>(ss, s_red[ro & 1][0]) / (float)n + eps);
                if (wave < nkb) {
                    norm_quant_group_prew_raw<SUB, true>(
                        nr, g_raw, w_f32, wadd, y ? y + (size_t)row * y_ld : nullptr,
                        q + (size_t)row * q_ld, s, (size_t)row * s_ld, n, wave, lane, rs);
                }
            }
        }
    }
}

// Direct-in-register two-rank exact all-reduce + optional residual add + RMS norm + optional
// width-128 Hadamard + int8 group quantisation for P2P decode and verify heights
// (512 <= n <= 4096, n % 256 == 0, <= 4 passes/wave). Launches exact rpar * (n / 256) waves
// (<= 512 threads, 0% idle waves), overlaps seq/parity atomics with local x loads, defers
// link-gate, tail parity updates, raw norm gains, and optional residual loads into the PCIe RTT,
// computes kR4dSumLanes' exact 8-wave sum of squares in rpar * n * 2 bytes of dynamic LDS
// (<= 8 KiB), and emits outputs directly from registers via fq_emit8.
template <bool RES, uint32_t SUB, int WPT, bool QZ, class CH>
__global__ __launch_bounds__(768) void ar_rmsnorm_quant_reg_direct_kernel(FqArKargs K_arg) {
    (void)K_arg;
    {
        const FqArKarg Kw = fq_ar_karg();
        r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
    }
    if (CH::on) r4d_chain_wait();
    extern __shared__ uint16_t d_ss[];
    r4d_u32x4* const d_ss4 = reinterpret_cast<r4d_u32x4*>(d_ss);
    __shared__ alignas(16) float s_red[2][4][8];
    __shared__ unsigned int s_seq, s_slot;
    __shared__ long long s_gate_word;

    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x, nt = blockDim.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const uint32_t nw_blk = nt >> 5;

    int r0, r1, nrow, wpr;
    uint32_t nw_row, rpar, rb_id, lw;
    r4d_u32x4 v[WPT];
    {
        const FqArKarg K0 = fq_ar_karg();
        unsigned int seq_old = 0u, slot_old = 0u;
        if (tid == 0u) seq_old = atomicAdd(&K0->seq_ctrs[b], 1u);
        if (tid == kWave) slot_old = atomicAdd(&K0->seq_ctrs[K0->nbw + (unsigned)b], 1u);

        r0 = (int)(((long)b * K0->M) / nb);
        r1 = (int)(((long)(b + 1) * K0->M) / nb);
        nrow = r1 - r0;
        wpr = (int)(K0->n >> 3);
        nw_row = K0->n >> 8;
        rpar = nw_blk / nw_row;
        rb_id = wave / nw_row;
        lw = wave - rb_id * nw_row;

        const r4d_u32x4* const x4 = reinterpret_cast<const r4d_u32x4*>(K0->x);
#pragma unroll
        for (int p = 0; p < WPT; ++p) {
            const int row_p = r0 + p * (int)rpar + (int)rb_id;
            if (row_p < r1) {
                const int k_p = row_p * wpr + (int)(lw * 32u) + (int)lane;
                v[p] = x4[k_p];
            } else {
                v[p] = r4d_u32x4{ 0u, 0u, 0u, 0u };
            }
        }
        if (tid == 0u) s_seq = seq_old + 1u;
        if (tid == kWave) s_slot = (slot_old + 1u) & 1u;
        r4d_lds_barrier();
    }

    r4d_u32x4 g_raw[2];
    r4d_u32x4 rv[WPT];
    r4d_u32x4 m[WPT];
    (void)rv;
#pragma unroll
    for (int p = 0; p < WPT; ++p) {
        rv[p] = r4d_u32x4{ 0u, 0u, 0u, 0u };
        m[p]  = r4d_u32x4{ 0u, 0u, 0u, 0u };
    }

    {
        const FqArKarg Kh = fq_ar_karg();
        const unsigned int sq = s_seq;
        const unsigned int slot = s_slot;
        r4d_u32x4* const ps =
            reinterpret_cast<r4d_u32x4*>(Kh->peer_base + (size_t)slot * Kh->slot_stride16);
        const r4d_u32x4* const ms =
            reinterpret_cast<const r4d_u32x4*>(Kh->my_base + (size_t)slot * Kh->slot_stride16);
        fq_word_handshake_prefetch_nw<24u>(
            Kh->peer_flags, Kh->my_flags, Kh->nbw, slot, (unsigned)b, sq, Kh->drain, nw_blk,
            [&](unsigned int& hh) {
#pragma unroll
                for (int p = 0; p < WPT; ++p) {
                    const int row_p = r0 + p * (int)rpar + (int)rb_id;
                    if (row_p < r1) {
                        const int k_p = row_p * wpr + (int)(lw * 32u) + (int)lane;
                        ps[k_p] = v[p];
                        hh += fq_archk_u4v(v[p], 4u * (unsigned)k_p);
                    }
                }
            },
            [&]() {
                const FqArKarg Kp = fq_ar_karg();
                if (tid == kWave) {
                    s_gate_word = Kp->gate
                        ? __hip_atomic_load(Kp->gate, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
                        : 0LL;
                }
                if (tid >= kWave) {
                    unsigned int* const par = Kp->seq_ctrs + Kp->nbw;
                    const uint32_t ctid = tid - kWave;
                    const uint32_t nt_tail = nt - kWave;
                    for (unsigned int j = (unsigned)b + (ctid + 1u) * (unsigned)nb; j < Kp->nbw;
                         j += nt_tail * (unsigned)nb)
                        atomicAdd(&par[j], 1u);
                }
                fq_preload_gains8_raw(Kp->w, Kp->w_f32 != 0, lw, lane, g_raw);
                if constexpr (RES) {
                    const uint16_t* const res_base = Kp->res + (size_t)lw * 256u;
                    const uint32_t r_ld = Kp->r_ld;
                    const uint32_t l8 = lane * 8u;
#pragma unroll
                    for (int p = 0; p < WPT; ++p) {
                        const int row_p = r0 + p * (int)rpar + (int)rb_id;
                        if (row_p < r1) {
                            rv[p] = *reinterpret_cast<const r4d_u32x4*>(
                                (res_base + (size_t)row_p * r_ld) + l8);
                        }
                    }
                }
            },
            [&](unsigned int& hh) {
#pragma unroll
                for (int p = 0; p < WPT; ++p) {
                    const int row_p = r0 + p * (int)rpar + (int)rb_id;
                    if (row_p < r1) {
                        const int k_p = row_p * wpr + (int)(lw * 32u) + (int)lane;
                        m[p] = ms[k_p];
                        hh += fq_archk_u4v(m[p], 4u * (unsigned)k_p);
                    }
                }
            });
    }

    {
        const FqArKarg Kl = fq_ar_karg();
        r4d_ar_link_landed(Kl->gate, (tid == 0u) ? s_gate_word : 0LL, Kl->gate_ctr,
                           (unsigned int)nb, tid);
    }

    const uint32_t c_base = lw * 256u;
    const uint32_t l8 = lane * 8u;
    const uint32_t n = nw_row << 8;
    const uint16_t* const nr_row = d_ss + (size_t)rb_id * n;
#pragma nounroll
    for (int p = 0; p < WPT; ++p) {
        const int ro0 = p * (int)rpar;
        if (ro0 >= nrow) break;
        const int row = r0 + ro0 + (int)rb_id;
        const bool live = (row < r1);
        r4d_u32x4 h = { 0u, 0u, 0u, 0u };
        if (live) {
            r4d_u32x4 vp, mp;
            if constexpr (WPT == 1) {
                vp = v[0]; mp = m[0];
            } else if constexpr (WPT == 2) {
                if (p == 0) { vp = v[0]; mp = m[0]; }
                else        { vp = v[1]; mp = m[1]; }
            } else {
                if (p == 0)      { vp = v[0]; mp = m[0]; }
                else if (p == 1) { vp = v[1]; mp = m[1]; }
                else if (p == 2) { vp = v[2]; mp = m[2]; }
                else             { vp = v[3]; mp = m[3]; }
            }
            const FqArKarg K1 = fq_ar_karg();
            r4d_u32x4* const x4 = reinterpret_cast<r4d_u32x4*>(K1->x);
            const int k_p = row * wpr + (int)(lw * 32u) + (int)lane;
            const r4d_u32x4 a = fq_add_bf16x8_u4(vp, mp);
            x4[k_p] = a;
            h = a;
            if constexpr (RES) {
                r4d_u32x4 rvp;
                if constexpr (WPT == 1)      rvp = rv[0];
                else if constexpr (WPT == 2) { if (p == 0) rvp = rv[0]; else rvp = rv[1]; }
                else {
                    if (p == 0)      rvp = rv[0];
                    else if (p == 1) rvp = rv[1];
                    else if (p == 2) rvp = rv[2];
                    else             rvp = rv[3];
                }
                h = fq_add_bf16x8_u4(rvp, a);
                *reinterpret_cast<r4d_u32x4*>(
                    (K1->res + (size_t)row * K1->r_ld + c_base) + l8) = h;
            }
            d_ss4[(size_t)rb_id * (uint32_t)wpr + lw * 32u + lane] = h;
        }
        r4d_lds_barrier();
        if (live) {
            for (uint32_t sw = lw; sw < 8u; sw += nw_row) {
                float ss = lanes_sumsq_at(nr_row, n, sw * 32u + lane);
                ss = r4d_wave_sum(ss);
                if (lane == 0u) s_red[p & 1][rb_id][sw] = ss;
            }
        }
        r4d_lds_barrier();
        if (live) {
            const float4 v0 = *reinterpret_cast<const float4*>(&s_red[p & 1][rb_id][0]);
            const float4 v1 = *reinterpret_cast<const float4*>(&s_red[p & 1][rb_id][4]);
            float tot = 0.0f;
            tot += v0.x; tot += v0.y; tot += v0.z; tot += v0.w;
            tot += v1.x; tot += v1.y; tot += v1.z; tot += v1.w;
            const FqArKarg Kq = fq_ar_karg();
            const float rs = rsqrtf(tot / (float)n + Kq->eps);
            fq_emit8<SUB, true, QZ>(
                lw, h, nullptr, g_raw, Kq->w_f32 != 0, Kq->wadd,
                Kq->y ? (Kq->y + (size_t)row * Kq->y_ld) : nullptr,
                QZ ? (Kq->q + (size_t)row * Kq->q_ld) : nullptr,
                QZ ? (Kq->s + (size_t)row * Kq->s_ld) : nullptr,
                rs, lane);
        }
    }
    if (CH::on) r4d_chain_done();
}

// Register-preloaded two-rank exact all-reduce + optional residual add + RMS norm + width-128
// Hadamard + int8 group quantisation for decode and verify heights (n <= 1024, non-256-aligned or
// n == 256). Overlaps seq/parity atomics with local x loads, defers link-gate, tail parity
// updates, norm gains, and optional residual loads into the PCIe RTT via
// fq_word_handshake_prefetch, stages reduced rows in LDS (s_row4), and computes the norm and
// quantisation with zero post-handshake global reads. Bit-identical to ar_rmsnorm_quant_fp8_kernel.
template <bool WF32, bool RES, uint32_t THR, uint32_t SUB, int WPT, class CH>
__global__ __launch_bounds__(THR) void ar_rmsnorm_quant_reg_kernel(FqArKargs K_arg) {
    (void)K_arg;
    static_assert(THR >= 128u, "reg kernel requires at least 4 waves");
    {
        const FqArKarg Kw = fq_ar_karg();
        r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
    }
    if (CH::on) r4d_chain_wait();
    __shared__ alignas(16) float s_red[2][2][8];
    __shared__ unsigned int s_seq, s_slot;
    __shared__ long long s_gate_word;
    __shared__ alignas(16) uint16_t s_row[WPT * THR * 8];
    int4* const s_row4 = reinterpret_cast<int4*>(s_row);

    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));

    int r0, nrow, k0, k1;
    uint32_t lw;
    int4 v[WPT];
    {
        const FqArKarg K0 = fq_ar_karg();
        unsigned int seq_old = 0u, slot_old = 0u;
        if (tid == 0u) seq_old = atomicAdd(&K0->seq_ctrs[b], 1u);
        if (tid == kWave) slot_old = atomicAdd(&K0->seq_ctrs[K0->nbw + (unsigned)b], 1u);

        r0 = (int)(((long)b * K0->M) / nb);
        const int r1 = (int)(((long)(b + 1) * K0->M) / nb);
        nrow = r1 - r0;
        const int wpr = (int)(K0->n >> 3);
        k0 = r0 * wpr;
        k1 = r1 * wpr;
        const bool par2 = (THR == 256u && K0->nkb <= 4u && nrow > 1);
        lw = par2 ? (wave & 3u) : wave;

        const int4* const x4 = reinterpret_cast<const int4*>(K0->x);
#pragma unroll
        for (int p = 0; p < WPT; ++p) {
            const int k = k0 + p * (int)THR + (int)tid;
            const int kk = k < k1 ? k : 0;
            v[p] = x4[kk];
        }
        if (tid == 0u) s_seq = seq_old + 1u;
        if (tid == kWave) s_slot = (slot_old + 1u) & 1u;
        r4d_lds_barrier();
    }

    uint4 g_raw[SUB];
    int4 rv[WPT];
    int4 m[WPT];
#pragma unroll
    for (int p = 0; p < WPT; ++p) m[p] = make_int4(0, 0, 0, 0);

    {
        const FqArKarg Kh = fq_ar_karg();
        const unsigned int sq = s_seq;
        const unsigned int slot = s_slot;
        int4* const ps = Kh->peer_base + (size_t)slot * Kh->slot_stride16;
        const int4* const ms = Kh->my_base + (size_t)slot * Kh->slot_stride16;
        fq_word_handshake_prefetch<THR>(Kh->peer_flags, Kh->my_flags, Kh->nbw, slot, (unsigned)b,
            sq, Kh->drain,
            [&](unsigned int& hh) {
#pragma unroll
                for (int p = 0; p < WPT; ++p) {
                    const int k = k0 + p * (int)THR + (int)tid;
                    if (k < k1) { ps[k] = v[p]; hh += r4d_archk_u4(v[p], 4u * (unsigned)k); }
                }
            },
            [&]() {
                const FqArKarg Kp = fq_ar_karg();
                if (tid == kWave) {
                    s_gate_word = Kp->gate
                        ? __hip_atomic_load(Kp->gate, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
                        : 0LL;
                }
                if (tid >= kWave) {
                    unsigned int* const par = Kp->seq_ctrs + Kp->nbw;
                    const uint32_t ctid = tid - kWave;
                    const uint32_t nt_tail = THR - kWave;
                    for (unsigned int j = (unsigned)b + (ctid + 1u) * (unsigned)nb; j < Kp->nbw;
                         j += nt_tail * (unsigned)nb)
                        atomicAdd(&par[j], 1u);
                }
                preload_norm_gain_raw<SUB>(Kp->w, WF32, Kp->n, Kp->nkb, lw, lane, g_raw);
                if constexpr (RES) {
                    const int4* const res4 = reinterpret_cast<const int4*>(Kp->res);
#pragma unroll
                    for (int p = 0; p < WPT; ++p) {
                        const int k = k0 + p * (int)THR + (int)tid;
                        const int kk = k < k1 ? k : 0;
                        rv[p] = res4[kk];
                    }
                }
            },
            [&](unsigned int& hh) {
#pragma unroll
                for (int p = 0; p < WPT; ++p) {
                    const int k = k0 + p * (int)THR + (int)tid;
                    if (k < k1) { m[p] = ms[k]; hh += r4d_archk_u4(m[p], 4u * (unsigned)k); }
                }
            });
    }

    {
        const FqArKarg Kl = fq_ar_karg();
        r4d_ar_link_landed(Kl->gate, (tid == 0u) ? s_gate_word : 0LL, Kl->gate_ctr,
                           (unsigned int)nb, tid);
        int4* const x4 = reinterpret_cast<int4*>(Kl->x);
        int4* const res4 = RES ? reinterpret_cast<int4*>(Kl->res) : nullptr;
#pragma unroll
        for (int p = 0; p < WPT; ++p) {
            const int loc = p * (int)THR + (int)tid;
            const int k = k0 + loc;
            if (k < k1) {
                const int4 a = vadd_rne_bf16x8(v[p], m[p]);
                x4[k] = a;
                int4 h = a;
                if constexpr (RES) {
                    h = vadd_rne_bf16x8(rv[p], a);
                    res4[k] = h;
                }
                s_row4[loc] = h;
            }
        }
        /* When RES aliases out_bf16 (`y`), order the global res4 stores before norm_quant overwrites
         * `y` from different threads; otherwise LDS-only barrier suffices. */
        if constexpr (RES) {
            if (Kl->y) __syncthreads();
            else r4d_lds_barrier();
        } else {
            r4d_lds_barrier();
        }
    }

    {
        const FqArKarg Kq = fq_ar_karg();
        fq_reg_norm_quant_rows<THR, SUB>(
            s_row, s_red, g_raw, WF32, Kq->wadd, Kq->y, Kq->q, Kq->s, r0, nrow, Kq->n, Kq->nkb,
            Kq->eps, Kq->y_ld, Kq->q_ld, Kq->s_ld);
    }
    if (CH::on) r4d_chain_done();
}

// Direct-in-register row-staged lossless coded prefill path (P2P, n <= 4096, n % 256 == 0).
// Launches rpar * (n / 256) waves (<= 1024 threads, 0% idle waves) across S = 1, 4, 8, or 16
// stages in a single pipelined push(j) -> publish(j) -> fold(j - 1) loop, caching up to 8 passes
// of decoded peer scratch in registers via single-pass fq_arc2_sum_get, using <= 16 KiB dynamic
// LDS for kR4dSumLanes' exact 8-wave sum of squares (preserving lane-0 GEMM occupancy under
// overlap = 1), and emitting 8B q / 16B y stores directly from registers via fq_emit8.
template <bool RES, uint32_t SUB, int S, class CH>
__global__ __launch_bounds__(1024) void ar_rmsnorm_quant_coded_direct_kernel(FqArKargs K_arg) {
    (void)K_arg;
    {
        const FqArKarg Kw = fq_ar_karg();
        r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
    }
    if (CH::on) r4d_chain_wait();
    extern __shared__ uint16_t d_ss[];
    r4d_u32x4* const d_ss4 = reinterpret_cast<r4d_u32x4*>(d_ss);
    __shared__ alignas(16) float s_red[2][8][8];
    __shared__ unsigned int s_seqv[S], s_slot;
    __shared__ unsigned int s_ck_put[2][32], s_ck_chk[32], s_ck_ok;
    __shared__ long long s_gate_word;

    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x, nt = blockDim.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const uint32_t nw_blk = nt >> 5;

    float g_pre[8];
    int r0, rb;
    uint32_t nw_row, rpar, rb_id, lw;
    {
        const FqArKarg K0 = fq_ar_karg();
        const unsigned int pt = (nt > kWave) ? kWave : 0u;
        unsigned int* const seq_ctrs = K0->seq_ctrs;
        const unsigned int nbw = K0->nbw;
        unsigned int* const par = seq_ctrs + nbw;
        unsigned int seq_old = 0u, slot_old = 0u;
        if (tid < (uint32_t)S) seq_old = atomicAdd(&seq_ctrs[b * S + tid], 1u);
        if (tid == pt) slot_old = atomicAdd(&par[b], 1u);
        const long long gw = r4d_ar_link_word(K0->gate, tid);

        nw_row = K0->n >> 8;
        rpar = nw_blk / nw_row;
        rb_id = wave / nw_row;
        lw = wave - rb_id * nw_row;
        fq_preload_gains8(K0->w, K0->w_f32 != 0, K0->wadd, lw, lane, g_pre);

        r0 = (int)(((long)b * K0->M) / nb);
        const int r1 = (int)(((long)(b + 1) * K0->M) / nb);
        rb = r1 - r0;

        if (tid == 0u) s_gate_word = gw;
        if (tid < (uint32_t)S) s_seqv[tid] = seq_old + 1u;
        if (tid == pt) s_slot = (slot_old + 1u) & 1u;
        for (unsigned int j = (unsigned)b + (tid + 1u) * (unsigned)nb; j < nbw;
             j += nt * (unsigned)nb)
            atomicAdd(&par[j], 1u);
        r4d_lds_barrier();
    }

    auto rj_of = [&](int j) { return r0 + (int)(((long)j * rb) / S); };

    if constexpr (S == 1) {
        const FqArKarg Kl = fq_ar_karg();
        if (Kl->drain == 4) {
            if (tid == 0u) arq_store_rel(&Kl->peer_flags[b], s_seqv[0]);
            const unsigned long long t0 = wall_clock64();
            while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
        }
    }

    const uint32_t c_base = lw * 256u;
    const uint32_t l8 = lane * 8u;
    const uint32_t n = nw_row << 8;
    const uint16_t* const nr_row = d_ss + (size_t)rb_id * n;

#pragma nounroll
    for (int step = 0; step <= S; ++step) {
        if (step < S) {
            const int j = step;
            unsigned int hck = 0u;
            {
                const FqArKarg Kp = fq_ar_karg();
                const int wpr = (int)(Kp->n >> 3);
                const int n16 = Kp->M * wpr;
                const R4dArc2 ps =
                    r4d_arc2_at(Kp->peer_base + (size_t)s_slot * Kp->slot_stride16, n16);
                const int4* const x4 = reinterpret_cast<const int4*>(Kp->x);
                const int rj0 = rj_of(j), rj1 = rj_of(j + 1);
                const int stage_rows = rj1 - rj0;
                for (int ro0 = 0; ro0 < stage_rows; ro0 += (int)rpar) {
                    const int row = rj0 + ro0 + (int)rb_id;
                    if (row < rj1) {
                        const int k0 = row * wpr + (int)(lw * 32u);
                        hck += r4d_arc2_put(ps, k0, x4[k0 + (int)lane]);
                    }
                }
            }
            {
                const FqArKarg Kpub = fq_ar_karg();
                const unsigned int v = (unsigned)(b * S + j);
                const int drain = Kpub->drain;
                fq_archk_publish_nw(hck, Kpub->peer_flags, Kpub->nbw, s_slot, v, s_seqv[j], drain,
                                    (S == 1 && drain == 4), s_ck_put[j & 1], nw_blk);
            }
        }
        if (step > 0) {
            const int j = step - 1;
            const int rj0 = rj_of(j), rj1 = rj_of(j + 1);
            const int stage_rows = rj1 - rj0;
            constexpr int kCacheP = 8;
            r4d_u32x4 pv0 = {}, pv1 = {}, pv2 = {}, pv3 = {};
            r4d_u32x4 pv4 = {}, pv5 = {}, pv6 = {}, pv7 = {};
            {
                const FqArKarg Kw = fq_ar_karg();
                const unsigned int v = (unsigned)(b * S + j);
                const unsigned int sq = s_seqv[j];
                const unsigned int slot = s_slot;
                const int wpr = (int)(Kw->n >> 3);
                const int n16 = Kw->M * wpr;
                const R4dArc2 ms =
                    r4d_arc2_at(Kw->my_base + (size_t)slot * Kw->slot_stride16, n16);
                if (tid == 0u) {
                    unsigned long long z = 0;
                    while (r4d_ar_seq_behind(__hip_atomic_load(&Kw->my_flags[v], __ATOMIC_RELAXED,
                                                               __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
                        if (++z > R4D_ARQ_SPIN_MAX) __builtin_trap();
                        __builtin_amdgcn_s_sleep(1);
                    }
                }
                r4d_lds_barrier();
                if (Kw->acq) __threadfence_system();
                fq_archk_wait_nw(Kw->my_flags, Kw->nbw, slot, v, sq, s_ck_chk, s_ck_ok, nw_blk,
                                 [&](unsigned int& hh) {
                    int pass = 0;
                    for (int ro0 = 0; ro0 < stage_rows; ro0 += (int)rpar, ++pass) {
                        const int row = rj0 + ro0 + (int)rb_id;
                        if (row < rj1) {
                            const int k0 = row * wpr + (int)(lw * 32u);
                            if (pass < kCacheP) {
                                const r4d_u32x4 dec = fq_arc2_sum_get(ms, k0, hh);
                                if (pass == 0)      pv0 = dec;
                                else if (pass == 1) pv1 = dec;
                                else if (pass == 2) pv2 = dec;
                                else if (pass == 3) pv3 = dec;
                                else if (pass == 4) pv4 = dec;
                                else if (pass == 5) pv5 = dec;
                                else if (pass == 6) pv6 = dec;
                                else                pv7 = dec;
                            } else {
                                hh += r4d_arc2_sum(ms, k0);
                            }
                        }
                    }
                });
                if (j == S - 1) {
                    r4d_ar_link_landed(Kw->gate, (tid == 0u) ? s_gate_word : 0LL, Kw->gate_ctr,
                                       (unsigned int)nb, tid);
                }
            }

            int pass = 0;
#pragma nounroll
            for (int ro0 = 0; ro0 < stage_rows; ro0 += (int)rpar, ++pass) {
                const int row = rj0 + ro0 + (int)rb_id;
                const bool live = (row < rj1);
                r4d_u32x4 h = { 0u, 0u, 0u, 0u };
                if (live) {
                    const FqArKarg Kd = fq_ar_karg();
                    const int wpr = (int)(n >> 3);
                    const int k0 = row * wpr + (int)(lw * 32u);
                    const int k = k0 + (int)lane;
                    r4d_u32x4* const x4 = reinterpret_cast<r4d_u32x4*>(Kd->x);
                    const r4d_u32x4 lv = x4[k];
                    uint16_t* rr_col = nullptr;
                    bool res_vec_ok = false;
                    r4d_u32x4 rv = { 0u, 0u, 0u, 0u };
                    (void)rr_col; (void)res_vec_ok; (void)rv;
                    if constexpr (RES) {
                        uint16_t* const res = Kd->res;
                        const uint32_t r_ld = Kd->r_ld;
                        res_vec_ok = (((uintptr_t)res & 15u) == 0u) && ((r_ld & 7u) == 0u);
                        rr_col = res + (size_t)row * r_ld + c_base + l8;
                        if (res_vec_ok) rv = *reinterpret_cast<const r4d_u32x4*>(rr_col);
                    }
                    r4d_u32x4 pv;
                    if (pass < kCacheP) {
                        if (pass == 0)      pv = pv0;
                        else if (pass == 1) pv = pv1;
                        else if (pass == 2) pv = pv2;
                        else if (pass == 3) pv = pv3;
                        else if (pass == 4) pv = pv4;
                        else if (pass == 5) pv = pv5;
                        else if (pass == 6) pv = pv6;
                        else                pv = pv7;
                    } else {
                        const R4dArc2 ms = r4d_arc2_at(
                            Kd->my_base + (size_t)s_slot * Kd->slot_stride16, Kd->M * wpr);
                        pv = fq_i4_to_u4(r4d_arc2_get(ms, k0));
                    }
                    const r4d_u32x4 a = fq_add_bf16x8_u4(lv, pv);
                    x4[k] = a;
                    h = a;
                    if constexpr (RES) {
                        if (res_vec_ok) {
                            h = fq_add_bf16x8_u4(rv, a);
                            *reinterpret_cast<r4d_u32x4*>(rr_col) = h;
                        } else {
                            h = fq_i4_to_u4(ar_add_res_word8(rr_col, fq_u4_to_i4(a), false));
                        }
                    }
                    d_ss4[(size_t)rb_id * (uint32_t)wpr + lw * 32u + lane] = h;
                }
                r4d_lds_barrier();
                if (live) {
                    for (uint32_t sw = lw; sw < 8u; sw += nw_row) {
                        float ss = lanes_sumsq_at(nr_row, n, sw * 32u + lane);
                        ss = r4d_wave_sum(ss);
                        if (lane == 0u) s_red[pass & 1][rb_id][sw] = ss;
                    }
                }
                r4d_lds_barrier();
                if (live) {
                    const float4 v0 = *reinterpret_cast<const float4*>(&s_red[pass & 1][rb_id][0]);
                    const float4 v1 = *reinterpret_cast<const float4*>(&s_red[pass & 1][rb_id][4]);
                    float tot = 0.0f;
                    tot += v0.x; tot += v0.y; tot += v0.z; tot += v0.w;
                    tot += v1.x; tot += v1.y; tot += v1.z; tot += v1.w;
                    const FqArKarg Kq = fq_ar_karg();
                    const float rs = rsqrtf(tot / (float)n + Kq->eps);
                    fq_emit8<SUB, false, true>(
                        lw, h, g_pre, nullptr, false, 0.0f,
                        Kq->y ? (Kq->y + (size_t)row * Kq->y_ld) : nullptr,
                        Kq->q + (size_t)row * Kq->q_ld,
                        Kq->s + (size_t)row * Kq->s_ld,
                        rs, lane);
                }
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

// Row-staged lossless coded two-rank exact all-reduce + optional residual add + RMS norm +
// width-128 Hadamard + int8 group quantisation (wide n > 4096 or explicit 1024-thread launch,
// n % 256 == 0, wpr % 32 == 0). Pipelines push(j) -> publish(j) -> fold(j - 1) across up to
// S = 16 stages, staging up to `batch_rows` decoded rows in dynamic LDS while preserving
// kR4dSumLanes' exact 8-wave sum-of-squares partition for bit-identity with rmsnorm_had_quant_i8g.
template <bool WF32, bool RES, uint32_t THR, uint32_t SUB, int S, class CH>
__global__ __launch_bounds__(THR) void ar_rmsnorm_quant_coded_staged_kernel(FqArKargs K_arg) {
    (void)K_arg;
    {
        const FqArKarg Kw = fq_ar_karg();
        r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
    }
    if (CH::on) r4d_chain_wait();
    constexpr uint32_t kNW = THR / kWave;
    extern __shared__ uint16_t d_row[];
    int4* const d_row4 = reinterpret_cast<int4*>(d_row);
    __shared__ alignas(16) float s_red[2][8][8];
    __shared__ unsigned int s_seqv[S], s_slot;
    __shared__ unsigned int s_ck_put[2][kNW], s_ck_chk[kNW], s_ck_ok;
    __shared__ long long s_gate_word;

    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));

    float g_pre[SUB][4];
    int r0, rb;
    uint32_t wpr_shift, rpar, rb_id, lw, ltid;
    bool use_lds, use_prew;
    {
        const FqArKarg K0 = fq_ar_karg();
        const unsigned int pt = THR > 32u ? 32u : 0u;
        unsigned int* const seq_ctrs = K0->seq_ctrs;
        const unsigned int nbw = K0->nbw;
        unsigned int* const par = seq_ctrs + nbw;
        unsigned int seq_old = 0u, slot_old = 0u;
        if (tid < (uint32_t)S) seq_old = atomicAdd(&seq_ctrs[b * S + tid], 1u);
        if (tid == pt) slot_old = atomicAdd(&par[b], 1u);
        const long long gw = r4d_ar_link_word(K0->gate, tid);

        const uint32_t n = K0->n, nkb = K0->nkb;
        use_lds = (K0->batch_rows > 0);
        wpr_shift = (!use_lds || nkb > 16u) ? 5u
                  : (nkb > 8u)              ? 4u
                  : (nkb > 4u)              ? 3u
                                            : 2u;
        const uint32_t wpr_row = 1u << wpr_shift;
        rpar    = kNW >> wpr_shift;
        rb_id   = wave >> wpr_shift;
        lw      = wave & (wpr_row - 1u);
        ltid    = lw * kWave + lane;
        use_prew = (nkb <= wpr_row);
        if (use_prew) preload_norm_gain<WF32, SUB>(K0->w, n, nkb, K0->wadd, lw, lane, g_pre);

        r0 = (int)(((long)b * K0->M) / nb);
        const int r1 = (int)(((long)(b + 1) * K0->M) / nb);
        rb = r1 - r0;

        if (tid == 0u) s_gate_word = gw;
        if (tid < (uint32_t)S) s_seqv[tid] = seq_old + 1u;
        if (tid == pt) s_slot = (slot_old + 1u) & 1u;
        for (unsigned int j = (unsigned)b + (tid + 1u) * (unsigned)nb; j < nbw;
             j += THR * (unsigned)nb)
            atomicAdd(&par[j], 1u);
        r4d_lds_barrier();
    }

    auto rj_of = [&](int j) { return r0 + (int)(((long)j * rb) / S); };
    auto push = [&](int j) -> unsigned int {
        const FqArKarg Kp = fq_ar_karg();
        const int wpr = (int)(Kp->n >> 3);
        const int n16 = Kp->M * wpr;
        const R4dArc2 ps = r4d_arc2_at(Kp->peer_base + (size_t)s_slot * Kp->slot_stride16, n16);
        const int4* const x4 = reinterpret_cast<const int4*>(Kp->x);
        unsigned int hck = 0u;
        const int s0 = rj_of(j) * wpr, e = rj_of(j + 1) * wpr;
        for (int k0 = s0 + (int)(wave * 32u); k0 < e; k0 += (int)THR)
            hck += r4d_arc2_put(ps, k0, x4[k0 + (int)lane]);
        return hck;
    };
    auto publish = [&](int j, unsigned int hck) {
        const FqArKarg Kpub = fq_ar_karg();
        const unsigned int v = (unsigned)(b * S + j);
        const int drain = Kpub->drain;
        fq_archk_publish<THR>(hck, Kpub->peer_flags, Kpub->nbw, s_slot, v, s_seqv[j], drain,
                              (S == 1 && drain == 4), s_ck_put[j & 1]);
    };
    auto fold = [&](int j) {
        const int rj0 = rj_of(j), rj1 = rj_of(j + 1);
        {
            const FqArKarg Kw = fq_ar_karg();
            const unsigned int v = (unsigned)(b * S + j);
            const unsigned int sq = s_seqv[j];
            const unsigned int slot = s_slot;
            const int wpr = (int)(Kw->n >> 3);
            const int n16 = Kw->M * wpr;
            const int s0 = rj0 * wpr, e = rj1 * wpr;
            const R4dArc2 ms = r4d_arc2_at(Kw->my_base + (size_t)slot * Kw->slot_stride16, n16);
            if (tid == 0u) {
                unsigned long long z = 0;
                while (r4d_ar_seq_behind(__hip_atomic_load(&Kw->my_flags[v], __ATOMIC_RELAXED,
                                                           __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
                    if (++z > R4D_ARQ_SPIN_MAX) __builtin_trap();
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            r4d_lds_barrier();
            if (Kw->acq) __threadfence_system();
            fq_archk_wait<THR>(Kw->my_flags, Kw->nbw, slot, v, sq, s_ck_chk, s_ck_ok,
                               [&](unsigned int& hh) {
                for (int k0 = s0 + (int)(wave * 32u); k0 < e; k0 += (int)THR)
                    hh += r4d_arc2_sum(ms, k0);
            });
            if (j == S - 1)
                r4d_ar_link_landed(Kw->gate, (tid == 0u) ? s_gate_word : 0LL, Kw->gate_ctr,
                                   (unsigned int)nb, tid);
        }

        const int step_rows = use_lds ? fq_ar_karg()->batch_rows : 1;
        for (int row0 = rj0; row0 < rj1; row0 += step_rows) {
            const int b_rows = (rj1 - row0 < step_rows) ? (rj1 - row0) : step_rows;
            bool need_global_bar = !use_lds;
            {
                const FqArKarg Kd = fq_ar_karg();
                const uint32_t n = Kd->n;
                const int wpr = (int)(n >> 3);
                const int n16 = Kd->M * wpr;
                const R4dArc2 ms = r4d_arc2_at(Kd->my_base + (size_t)s_slot * Kd->slot_stride16, n16);
                int4* const x4 = reinterpret_cast<int4*>(Kd->x);
                uint16_t* const res = Kd->res;
                int4* const res4 = RES ? reinterpret_cast<int4*>(res) : nullptr;
                const uint32_t r_ld = Kd->r_ld;
                const bool res_vec_ok = RES && (r_ld == n) && (((uintptr_t)res & 15u) == 0u);
                if constexpr (RES) need_global_bar = need_global_bar || (Kd->y != nullptr);
                const int b_words = b_rows * wpr;

                int ro_u = 0, col_w_base = 0, drow = 0, dcol = 0;
                (void)res; (void)res4; (void)r_ld; (void)res_vec_ok;
                (void)ro_u; (void)col_w_base; (void)drow; (void)dcol;
                if constexpr (RES) {
                    if (!res_vec_ok) {
                        const int w_off = (int)(wave * 32u);
                        drow = (int)THR / wpr;
                        dcol = (int)THR - drow * wpr;
                        ro_u = w_off / wpr;
                        col_w_base = w_off - ro_u * wpr;
                    }
                }
                for (int loc0 = (int)(wave * 32u); loc0 < b_words; loc0 += (int)THR) {
                    const int loc = loc0 + (int)lane;
                    const int k = row0 * wpr + loc;
                    const int4 lv = x4[k];
                    int4 rv = make_int4(0, 0, 0, 0);
                    (void)rv;
                    if constexpr (RES) {
                        if (res_vec_ok) rv = res4[k];
                    }
                    const int4 peer_v = r4d_arc2_get(ms, row0 * wpr + loc0);
                    const int4 a = vadd_rne_bf16x8(lv, peer_v);
                    x4[k] = a;
                    int4 h = a;
                    if constexpr (RES) {
                        if (res_vec_ok) {
                            h = vadd_rne_bf16x8(rv, a);
                            res4[k] = h;
                        } else {
                            uint16_t* __restrict__ rr = res + (size_t)(row0 + ro_u) * r_ld;
                            h = ar_add_res_word8(rr + (col_w_base + (int)lane) * 8, a, false);
                            ro_u += drow;
                            col_w_base += dcol;
                            if (col_w_base >= wpr) { col_w_base -= wpr; ++ro_u; }
                        }
                    }
                    if (use_lds) d_row4[loc] = h;
                }
            }
            if (!need_global_bar) r4d_lds_barrier();
            else __syncthreads();

            for (int ro0 = 0, bi = 0; ro0 < b_rows; ro0 += (int)rpar, ++bi) {
                const int ro = ro0 + (int)rb_id;
                const bool live_row = (ro < b_rows);
                const int row = row0 + ro;
                const uint16_t* nr = nullptr;
                uint32_t n = 0u;
                {
                    const FqArKarg Kn = fq_ar_karg();
                    n = Kn->n;
                    if (live_row) {
                        nr = use_lds ? (d_row + (size_t)ro * n)
                                     : (RES ? (Kn->res + (size_t)row * Kn->r_ld)
                                            : (Kn->x + (size_t)row * n));
                    }
                }
                if (wpr_shift == 2u) {
                    float ss0 = 0.0f, ss1 = 0.0f;
                    if (live_row) {
                        for (uint32_t i = ltid; i < n; i += kR4dSumLanes) {
                            const float vf = bf2f(nr[i]);
                            ss0 += vf * vf;
                        }
                        for (uint32_t i = ltid + 128u; i < n; i += kR4dSumLanes) {
                            const float vf = bf2f(nr[i]);
                            ss1 += vf * vf;
                        }
                    }
                    ss0 = r4d_wave_sum(ss0);
                    ss1 = r4d_wave_sum(ss1);
                    if (lane == 0u) {
                        s_red[bi & 1][rb_id][lw]      = ss0;
                        s_red[bi & 1][rb_id][lw + 4u] = ss1;
                    }
                } else {
                    float ss = 0.0f;
                    if (live_row && lw < 8u) ss = lanes_sumsq_at(nr, n, ltid);
                    if (lw < 8u) {
                        ss = r4d_wave_sum(ss);
                        if (lane == 0u) s_red[bi & 1][rb_id][lw] = ss;
                    }
                }
                r4d_lds_barrier();
                if (live_row) {
                    const FqArKarg Kq = fq_ar_karg();
                    const float4 v0 = *reinterpret_cast<const float4*>(&s_red[bi & 1][rb_id][0]);
                    const float4 v1 = *reinterpret_cast<const float4*>(&s_red[bi & 1][rb_id][4]);
                    float tot = 0.0f;
                    tot += v0.x; tot += v0.y; tot += v0.z; tot += v0.w;
                    tot += v1.x; tot += v1.y; tot += v1.z; tot += v1.w;
                    const float rs = rsqrtf(tot / (float)n + Kq->eps);
                    uint16_t* const yr = Kq->y ? (Kq->y + (size_t)row * Kq->y_ld) : nullptr;
                    uint8_t* const qr = Kq->q + (size_t)row * Kq->q_ld;
                    const size_t s_row = (size_t)row * Kq->s_ld;
                    const uint32_t nkb = Kq->nkb;
                    if (use_prew) {
                        if (lw < nkb)
                            norm_quant_group_prew<SUB, false>(nr, g_pre, yr, qr, Kq->s, s_row, n,
                                                              lw, lane, rs);
                    } else {
                        norm_quant_row<WF32, THR, true, SUB, true>(nr, Kq->w, yr, qr, Kq->s, s_row,
                                                                   n, nkb, rs, Kq->wadd);
                    }
                }
            }
            if (row0 + b_rows < rj1) r4d_lds_barrier();
        }
    };

    if constexpr (S == 1) {
        const FqArKarg Kl = fq_ar_karg();
        if (Kl->drain == 4) {
            if (tid == 0u) arq_store_rel(&Kl->peer_flags[b], s_seqv[0]);
            const unsigned long long t0 = wall_clock64();
            while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
        }
    }
#pragma nounroll
    for (int step = 0; step <= S; ++step) {
        if (step < S) publish(step, push(step));
        if (step > 0) fold(step - 1);
    }
    if (CH::on) r4d_chain_done();
}

// ------------------------------------------------ fused MoE gather -> all-reduce -> rmsnorm -> q8
// Bit-exact MoE gather helpers matching r4d_moe_gather.h: EW_F32 selects fmaf vs separate mul/add
// (compiled under -ffp-contract=off), summed in ascending slot order and rounded via bf16x2_rne.
constexpr int kArGatherLds = 512;

// Single packed kernel-argument block placed at kernarg offset 0 for all three 2-rank fused MoE
// gather + all-reduce + RMSNorm + quantisation kernels (reg, coded_staged, plain). Accessing each
// sub-phase through fq_gather_karg() reloads only that phase's pointers and strides from scalar L1
// instead of holding all 34 parameters live in SGPRs across barriers and loops.
struct FqGatherArKargs {
    const uint16_t* ye;
    const void*     ew;
    const int*      sorted_or_inv;
    const void*     w;
    uint8_t*        q;
    float*          s;
    uint16_t*       y;
    uint16_t*       x_out;
    int4*           peer_base;
    const int4*     my_base;
    unsigned int*   peer_flags;
    unsigned int*   my_flags;
    unsigned int*   seq_ctrs;
    int4*           ring_buf;
    long long*      gate;
    unsigned int*   gate_ctr;
    long            ring_slot_words;
    long            stage;
    int             M;
    uint32_t        n;
    int             top_k;
    uint32_t        nkb;
    float           eps;
    float           wadd;
    int             w_f32;
    int             inv_given;
    uint32_t        ye_ld;
    uint32_t        ew_ld;
    uint32_t        y_ld;
    uint32_t        x_ld;
    uint32_t        q_ld;
    uint32_t        s_ld;
    int             slot_stride16;
    int             drain;
    int             acq;
    unsigned int    nbw;
    int             lds_rows;
};
static_assert(sizeof(FqGatherArKargs) <= RAD_CHAIN_KARG_OFF,
              "FqGatherArKargs overlaps chain record");

typedef const __attribute__((address_space(4))) FqGatherArKargs FqGatherArKargsKarg;
using FqGatherKarg = FqGatherArKargsKarg*;
__device__ __forceinline__ FqGatherKarg fq_gather_karg() {
    FqGatherKarg p = (FqGatherKarg)__builtin_amdgcn_kernarg_segment_ptr();
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+s"(p));
#endif
    return p;
}

template <bool EW_F32>
__device__ __forceinline__ float fq_gather_ew(const void* __restrict__ ew, size_t idx) {
    if constexpr (EW_F32) return reinterpret_cast<const float*>(ew)[idx];
    else return bf2f(reinterpret_cast<const uint16_t*>(ew)[idx]);
}

template <bool EW_F32>
__device__ __forceinline__ float fq_gather_mac(float wj, float x, float acc) {
    if constexpr (EW_F32) return fmaf(wj, x, acc);
    else return acc + wj * x;
}

// Per-lane MoE gather fallback when `row` is not wave-uniform (non-32-aligned wpr with >1 row per
// block). Batches 4 slots at a time for every TOPK to keep peak VGPRs bounded while accumulating
// in exact ascending slot order.
template <bool EW_F32, int TOPK, bool USE_LDS>
__device__ __forceinline__ int4 fq_gather_word8(
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,
    const int* __restrict__ inv, const int* s_i, const float* s_w,
    int row, int r_loc, int top_k, uint32_t ye_ld, uint32_t ew_ld, int col_w) {
    const int K = TOPK ? TOPK : top_k;
    const uint32_t c = (uint32_t)col_w * 8u;
    float acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
    constexpr int kU = 4;
#pragma nounroll
    for (int j0 = 0; j0 < K; j0 += kU) {
        int ii[kU];
        float wj[kU];
        r4d_u32x4 yv[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            const int j = j0 + u;
            ii[u] = j < K ? (USE_LDS ? s_i[r_loc * K + j] : inv[(size_t)row * K + j]) : -1;
            wj[u] = j < K ? (USE_LDS ? s_w[r_loc * K + j]
                                     : fq_gather_ew<EW_F32>(ew, (size_t)row * ew_ld + j))
                          : 0.0f;
            yv[u] = r4d_u32x4{ 0u, 0u, 0u, 0u };
            if (ii[u] >= 0)
                yv[u] = *reinterpret_cast<const r4d_u32x4*>(ye + (size_t)ii[u] * ye_ld + c);
        }
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            if (ii[u] < 0) continue;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                acc[2 * q]     = fq_gather_mac<EW_F32>(wj[u], bf16w_lo(yv[u][q]), acc[2 * q]);
                acc[2 * q + 1] = fq_gather_mac<EW_F32>(wj[u], bf16w_hi(yv[u][q]), acc[2 * q + 1]);
            }
        }
    }
    return make_int4(
        (int)bf16x2_rne(acc[0], acc[1]),
        (int)bf16x2_rne(acc[2], acc[3]),
        (int)bf16x2_rne(acc[4], acc[5]),
        (int)bf16x2_rne(acc[6], acc[7]));
}

// Wave-uniform MoE gather (used whenever all active lanes in the wave share `row` and contiguous
// `c_base + lane * 8`, which holds unconditionally in coded_staged and for all wpr % 32 == 0 or
// 1-row blocks). Reads slot indices and routing weights in SGPRs (via constant-space scalar loads
// when !USE_LDS, or readfirstlane from LDS when USE_LDS), skips off-rank slots (`idx < 0`) via a
// scalar branch, and compacts active slots into BATCH-wide parallel `global_load_b128` bursts
// using scalar base addresses + 32-bit lane offsets while preserving exact ascending slot
// accumulation order.
template <bool EW_F32, int TOPK, int BATCH, bool USE_LDS>
__device__ __forceinline__ int4 fq_gather_word8_uniform(
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,
    const int* __restrict__ inv, const int* s_i, const float* s_w,
    int row, int r_loc, int top_k, uint32_t ye_ld, uint32_t ew_ld,
    uint32_t c_base, uint32_t lane) {
    static_assert(BATCH == 4 || BATCH == 6, "BATCH must be 4 or 6");
    typedef const __attribute__((address_space(4))) int fq_ci32;
    typedef const __attribute__((address_space(4))) float fq_cf32;
    row = __builtin_amdgcn_readfirstlane(row);
    r_loc = __builtin_amdgcn_readfirstlane(r_loc);
    c_base = (uint32_t)__builtin_amdgcn_readfirstlane((int)c_base);

    const int K = TOPK ? TOPK : top_k;
    const uint32_t l8 = lane * 8u;
    const uint16_t* const ye_c = ye + c_base;
    fq_ci32* const inv_r = USE_LDS ? nullptr : (fq_ci32*)(inv + (size_t)row * K);
    fq_cf32* const ewf_r =
        (!USE_LDS && EW_F32)
            ? (fq_cf32*)(reinterpret_cast<const float*>(ew) + (size_t)row * ew_ld)
            : nullptr;
    const uint16_t* const ewh_r =
        (!USE_LDS && !EW_F32)
            ? (reinterpret_cast<const uint16_t*>(ew) + (size_t)row * ew_ld)
            : nullptr;
    const int base_lds = USE_LDS ? (r_loc * K) : 0;
    (void)inv_r; (void)ewf_r; (void)ewh_r; (void)base_lds;

    float acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = 0.0f;

    auto mac = [&](float wv, const r4d_u32x4& yv) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            acc[2 * q]     = fq_gather_mac<EW_F32>(wv, bf16w_lo(yv[q]), acc[2 * q]);
            acc[2 * q + 1] = fq_gather_mac<EW_F32>(wv, bf16w_hi(yv[q]), acc[2 * q + 1]);
        }
    };

    int j = 0;
#pragma nounroll
    while (j < K) {
        int cnt = 0;
        int i0 = 0, i1 = 0, i2 = 0, i3 = 0, i4 = 0, i5 = 0;
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, w4 = 0.0f, w5 = 0.0f;
#pragma nounroll
        while (j < K && cnt < BATCH) {
            int idx;
            if constexpr (USE_LDS) idx = __builtin_amdgcn_readfirstlane(s_i[base_lds + j]);
            else                   idx = inv_r[j];
            if (idx >= 0) {
                float wv;
                if constexpr (USE_LDS) {
                    wv = __uint_as_float((uint32_t)__builtin_amdgcn_readfirstlane(
                        (int)__float_as_uint(s_w[base_lds + j])));
                } else if constexpr (EW_F32) {
                    wv = ewf_r[j];
                } else {
                    wv = __uint_as_float((uint32_t)__builtin_amdgcn_readfirstlane(
                        (int)__float_as_uint(bf2f(ewh_r[j]))));
                }
                if (cnt == 0)      { i0 = idx; w0 = wv; }
                else if (cnt == 1) { i1 = idx; w1 = wv; }
                else if (cnt == 2) { i2 = idx; w2 = wv; }
                else if (cnt == 3) { i3 = idx; w3 = wv; }
                else if constexpr (BATCH == 6) {
                    if (cnt == 4)  { i4 = idx; w4 = wv; }
                    else           { i5 = idx; w5 = wv; }
                }
                ++cnt;
            }
            ++j;
        }
        if (cnt > 0) {
            r4d_u32x4 y0 = { 0u, 0u, 0u, 0u }, y1 = { 0u, 0u, 0u, 0u };
            r4d_u32x4 y2 = { 0u, 0u, 0u, 0u }, y3 = { 0u, 0u, 0u, 0u };
            r4d_u32x4 y4 = { 0u, 0u, 0u, 0u }, y5 = { 0u, 0u, 0u, 0u };
            (void)y4; (void)y5;
            y0 = *reinterpret_cast<const r4d_u32x4*>((ye_c + (size_t)i0 * ye_ld) + l8);
            if (cnt > 1) y1 = *reinterpret_cast<const r4d_u32x4*>((ye_c + (size_t)i1 * ye_ld) + l8);
            if (cnt > 2) y2 = *reinterpret_cast<const r4d_u32x4*>((ye_c + (size_t)i2 * ye_ld) + l8);
            if (cnt > 3) y3 = *reinterpret_cast<const r4d_u32x4*>((ye_c + (size_t)i3 * ye_ld) + l8);
            if constexpr (BATCH == 6) {
                if (cnt > 4)
                    y4 = *reinterpret_cast<const r4d_u32x4*>((ye_c + (size_t)i4 * ye_ld) + l8);
                if (cnt > 5)
                    y5 = *reinterpret_cast<const r4d_u32x4*>((ye_c + (size_t)i5 * ye_ld) + l8);
            }
            mac(w0, y0);
            if (cnt > 1) mac(w1, y1);
            if (cnt > 2) mac(w2, y2);
            if (cnt > 3) mac(w3, y3);
            if constexpr (BATCH == 6) {
                if (cnt > 4) mac(w4, y4);
                if (cnt > 5) mac(w5, y5);
            }
        }
        (void)i4; (void)i5; (void)w4; (void)w5;
    }

    return make_int4(
        (int)bf16x2_rne(acc[0], acc[1]),
        (int)bf16x2_rne(acc[2], acc[3]),
        (int)bf16x2_rne(acc[4], acc[5]),
        (int)bf16x2_rne(acc[6], acc[7]));
}

// Specialized unrolled 10-slot wave-uniform MoE gather (TOPK == 10, !USE_LDS). Preloads all 10
// routing indices and weights into SGPRs in a burst (using scalar dword loads for 4-byte-aligned
// BF16 weights to avoid vector loads and readfirstlane), skips off-rank slots via scalar branches,
// and issues parallel global_load_b128 bursts (all 10 at once when BURST == 10 for decode latency,
// or two 5-slot bursts when BURST == 5 for prefill VGPR headroom) in exact ascending slot order.
template <bool EW_F32, int BURST>
__device__ __forceinline__ r4d_u32x4 fq_gather_word8_k10(
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,
    const int* __restrict__ inv, int row, uint32_t ye_ld, uint32_t ew_ld,
    uint32_t c_base, uint32_t lane) {
    static_assert(BURST == 5 || BURST == 10, "BURST must be 5 or 10");
    typedef const __attribute__((address_space(4))) int fq_ci32;
    typedef const __attribute__((address_space(4))) float fq_cf32;
    typedef const __attribute__((address_space(4))) uint32_t fq_cu32;
    row = __builtin_amdgcn_readfirstlane(row);
    c_base = (uint32_t)__builtin_amdgcn_readfirstlane((int)c_base);

    const uint32_t l8 = lane * 8u;
    const uint16_t* const ye_c = ye + c_base;
    fq_ci32* const inv_r = (fq_ci32*)(inv + (size_t)row * 10u);

    int ii[10];
#pragma unroll
    for (int j = 0; j < 10; ++j) ii[j] = inv_r[j];

    float ww[10];
    if constexpr (EW_F32) {
        fq_cf32* const ewf_r =
            (fq_cf32*)(reinterpret_cast<const float*>(ew) + (size_t)row * ew_ld);
#pragma unroll
        for (int j = 0; j < 10; ++j) ww[j] = ewf_r[j];
    } else {
        const uint16_t* const ewh_r =
            reinterpret_cast<const uint16_t*>(ew) + (size_t)row * ew_ld;
        if ((((uintptr_t)ewh_r) & 3u) == 0u) {
            fq_cu32* const ewp = (fq_cu32*)ewh_r;
#pragma unroll
            for (int q = 0; q < 5; ++q) {
                const uint32_t pk = ewp[q];
                ww[2 * q]     = bf16w_lo(pk);
                ww[2 * q + 1] = bf16w_hi(pk);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 10; ++j)
                ww[j] = __uint_as_float((uint32_t)__builtin_amdgcn_readfirstlane(
                    (int)__float_as_uint(bf2f(ewh_r[j]))));
        }
    }

    float acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = 0.0f;

    auto mac = [&](float wv, const r4d_u32x4& yv) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            acc[2 * q]     = fq_gather_mac<EW_F32>(wv, bf16w_lo(yv[q]), acc[2 * q]);
            acc[2 * q + 1] = fq_gather_mac<EW_F32>(wv, bf16w_hi(yv[q]), acc[2 * q + 1]);
        }
    };

    const r4d_u32x4 z4 = { 0u, 0u, 0u, 0u };
    if constexpr (BURST == 10) {
        r4d_u32x4 yv[10];
#pragma unroll
        for (int j = 0; j < 10; ++j) {
            yv[j] = (ii[j] >= 0)
                ? *reinterpret_cast<const r4d_u32x4*>((ye_c + (size_t)ii[j] * ye_ld) + l8)
                : z4;
        }
#pragma unroll
        for (int j = 0; j < 10; ++j) {
            if (ii[j] >= 0) mac(ww[j], yv[j]);
        }
    } else {
#pragma unroll
        for (int base = 0; base < 10; base += 5) {
            r4d_u32x4 yv[5];
#pragma unroll
            for (int u = 0; u < 5; ++u) {
                const int idx = ii[base + u];
                yv[u] = (idx >= 0)
                    ? *reinterpret_cast<const r4d_u32x4*>((ye_c + (size_t)idx * ye_ld) + l8)
                    : z4;
            }
#pragma unroll
            for (int u = 0; u < 5; ++u) {
                if (ii[base + u] >= 0) mac(ww[base + u], yv[u]);
            }
        }
    }

    return r4d_u32x4{
        bf16x2_rne(acc[0], acc[1]),
        bf16x2_rne(acc[2], acc[3]),
        bf16x2_rne(acc[4], acc[5]),
        bf16x2_rne(acc[6], acc[7])
    };
}

// Direct-in-register decode/verify MoE gather + two-rank exact all-reduce + RMS norm + width-128
// Hadamard + int8 group quantisation (P2P, inv_given, 512 <= n <= 4096, n % 256 == 0, <= 4
// passes/wave). Launches exact rpar * (n / 256) waves (<= 512 threads, 0% idle waves, 3 waves
// for n = 768 single-row decode), overlaps seq/parity atomics with scalar-preloaded unrolled
// gather loads, defers link-gate, tail parity updates, and raw norm-gain loads into the PCIe RTT,
// computes kR4dSumLanes' exact 8-wave sum of squares in rpar * n * 2 bytes of dynamic LDS
// (1.5 KiB for n = 768 single-row), and emits outputs directly from registers via fq_emit8.
template <bool EW_F32, int TOPK, uint32_t SUB, int WPT, class CH>
__global__ __launch_bounds__(768) void ar_gather_rmsnorm_quant_reg_direct_kernel(
    FqGatherArKargs K_arg) {
    (void)K_arg;
    {
        const FqGatherKarg Kw = fq_gather_karg();
        r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
    }
    if (CH::on) r4d_chain_wait();
    extern __shared__ uint16_t d_ss[];
    r4d_u32x4* const d_ss4 = reinterpret_cast<r4d_u32x4*>(d_ss);
    __shared__ alignas(16) float s_red[2][4][8];
    __shared__ unsigned int s_seq, s_slot;
    __shared__ long long s_gate_word;

    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x, nt = blockDim.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const uint32_t nw_blk = nt >> 5;

    int r0, r1, nrow, wpr;
    uint32_t nw_row, rpar, rb_id, lw;
    r4d_u32x4 v[WPT];
    {
        const FqGatherKarg K0 = fq_gather_karg();
        unsigned int seq_old = 0u, slot_old = 0u;
        if (tid == 0u) seq_old = atomicAdd(&K0->seq_ctrs[b], 1u);
        if (tid == kWave) slot_old = atomicAdd(&K0->seq_ctrs[K0->nbw + (unsigned)b], 1u);

        r0 = (int)(((long)b * K0->M) / nb);
        r1 = (int)(((long)(b + 1) * K0->M) / nb);
        nrow = r1 - r0;
        wpr = (int)(K0->n >> 3);
        nw_row = K0->n >> 8;
        rpar = nw_blk / nw_row;
        rb_id = wave / nw_row;
        lw = wave - rb_id * nw_row;
        const uint32_t c_base = lw * 256u;

        const uint16_t* const ye = K0->ye;
        const void* const ew = K0->ew;
        const int* const inv = K0->sorted_or_inv;
        const uint32_t ye_ld = K0->ye_ld, ew_ld = K0->ew_ld;
        const int K = TOPK ? TOPK : K0->top_k;
        (void)K;
        if constexpr (WPT == 1) {
            const int row_p = r0 + (int)rb_id;
            if (row_p < r1) {
                if constexpr (TOPK == 10) {
                    v[0] = fq_gather_word8_k10<EW_F32, 10>(
                        ye, ew, inv, row_p, ye_ld, ew_ld, c_base, lane);
                } else {
                    v[0] = fq_i4_to_u4(fq_gather_word8_uniform<EW_F32, TOPK, 6, false>(
                        ye, ew, inv, nullptr, nullptr, row_p, 0, K, ye_ld, ew_ld, c_base, lane));
                }
            } else {
                v[0] = r4d_u32x4{ 0u, 0u, 0u, 0u };
            }
        } else {
#pragma nounroll
            for (int p = 0; p < WPT; ++p) {
                const int row_p = r0 + p * (int)rpar + (int)rb_id;
                r4d_u32x4 gv = { 0u, 0u, 0u, 0u };
                if (row_p < r1) {
                    if constexpr (TOPK == 10) {
                        gv = fq_gather_word8_k10<EW_F32, 5>(
                            ye, ew, inv, row_p, ye_ld, ew_ld, c_base, lane);
                    } else {
                        gv = fq_i4_to_u4(fq_gather_word8_uniform<EW_F32, TOPK, 6, false>(
                            ye, ew, inv, nullptr, nullptr, row_p, 0, K, ye_ld, ew_ld, c_base,
                            lane));
                    }
                }
                if constexpr (WPT == 2) {
                    if (p == 0) v[0] = gv;
                    else        v[1] = gv;
                } else {
                    if (p == 0)      v[0] = gv;
                    else if (p == 1) v[1] = gv;
                    else if (p == 2) v[2] = gv;
                    else             v[3] = gv;
                }
            }
        }
        if (tid == 0u) s_seq = seq_old + 1u;
        if (tid == kWave) s_slot = (slot_old + 1u) & 1u;
        r4d_lds_barrier();
    }

    r4d_u32x4 g_raw[2];
    r4d_u32x4 m[WPT];
#pragma unroll
    for (int p = 0; p < WPT; ++p) m[p] = r4d_u32x4{ 0u, 0u, 0u, 0u };

    {
        const FqGatherKarg Kh = fq_gather_karg();
        const unsigned int sq = s_seq;
        const unsigned int slot = s_slot;
        r4d_u32x4* const ps =
            reinterpret_cast<r4d_u32x4*>(Kh->peer_base + (size_t)slot * Kh->slot_stride16);
        const r4d_u32x4* const ms =
            reinterpret_cast<const r4d_u32x4*>(Kh->my_base + (size_t)slot * Kh->slot_stride16);
        fq_word_handshake_prefetch_nw<24u>(
            Kh->peer_flags, Kh->my_flags, Kh->nbw, slot, (unsigned)b, sq, Kh->drain, nw_blk,
            [&](unsigned int& hh) {
#pragma unroll
                for (int p = 0; p < WPT; ++p) {
                    const int row_p = r0 + p * (int)rpar + (int)rb_id;
                    if (row_p < r1) {
                        const int k_p = row_p * wpr + (int)(lw * 32u) + (int)lane;
                        ps[k_p] = v[p];
                        hh += fq_archk_u4v(v[p], 4u * (unsigned)k_p);
                    }
                }
            },
            [&]() {
                const FqGatherKarg Kp = fq_gather_karg();
                if (tid == kWave) {
                    s_gate_word = Kp->gate
                        ? __hip_atomic_load(Kp->gate, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
                        : 0LL;
                }
                if (tid >= kWave) {
                    unsigned int* const par = Kp->seq_ctrs + Kp->nbw;
                    const uint32_t ctid = tid - kWave;
                    const uint32_t nt_tail = nt - kWave;
                    for (unsigned int j = (unsigned)b + (ctid + 1u) * (unsigned)nb; j < Kp->nbw;
                         j += nt_tail * (unsigned)nb)
                        atomicAdd(&par[j], 1u);
                }
                fq_preload_gains8_raw(Kp->w, Kp->w_f32 != 0, lw, lane, g_raw);
            },
            [&](unsigned int& hh) {
#pragma unroll
                for (int p = 0; p < WPT; ++p) {
                    const int row_p = r0 + p * (int)rpar + (int)rb_id;
                    if (row_p < r1) {
                        const int k_p = row_p * wpr + (int)(lw * 32u) + (int)lane;
                        m[p] = ms[k_p];
                        hh += fq_archk_u4v(m[p], 4u * (unsigned)k_p);
                    }
                }
            });
    }

    {
        const FqGatherKarg Kl = fq_gather_karg();
        r4d_ar_link_landed(Kl->gate, (tid == 0u) ? s_gate_word : 0LL, Kl->gate_ctr,
                           (unsigned int)nb, tid);
    }

    const uint32_t n = nw_row << 8;
    const uint16_t* const nr_row = d_ss + (size_t)rb_id * n;
#pragma nounroll
    for (int p = 0; p < WPT; ++p) {
        const int ro0 = p * (int)rpar;
        if (ro0 >= nrow) break;
        const int row = r0 + ro0 + (int)rb_id;
        const bool live = (row < r1);
        r4d_u32x4 a = { 0u, 0u, 0u, 0u };
        if (live) {
            r4d_u32x4 vp, mp;
            if constexpr (WPT == 1) {
                vp = v[0]; mp = m[0];
            } else if constexpr (WPT == 2) {
                if (p == 0) { vp = v[0]; mp = m[0]; }
                else        { vp = v[1]; mp = m[1]; }
            } else {
                if (p == 0)      { vp = v[0]; mp = m[0]; }
                else if (p == 1) { vp = v[1]; mp = m[1]; }
                else if (p == 2) { vp = v[2]; mp = m[2]; }
                else             { vp = v[3]; mp = m[3]; }
            }
            a = fq_add_bf16x8_u4(vp, mp);
            const FqGatherKarg Kx = fq_gather_karg();
            if (r4d_u32x4* const x_out4 = reinterpret_cast<r4d_u32x4*>(Kx->x_out)) {
                const uint32_t x_wpr = Kx->x_ld >> 3;
                x_out4[(size_t)row * x_wpr + lw * 32u + lane] = a;
            }
            d_ss4[(size_t)rb_id * (uint32_t)wpr + lw * 32u + lane] = a;
        }
        r4d_lds_barrier();
        if (live) {
            for (uint32_t sw = lw; sw < 8u; sw += nw_row) {
                float ss = lanes_sumsq_at(nr_row, n, sw * 32u + lane);
                ss = r4d_wave_sum(ss);
                if (lane == 0u) s_red[p & 1][rb_id][sw] = ss;
            }
        }
        r4d_lds_barrier();
        if (live) {
            const float4 v0 = *reinterpret_cast<const float4*>(&s_red[p & 1][rb_id][0]);
            const float4 v1 = *reinterpret_cast<const float4*>(&s_red[p & 1][rb_id][4]);
            float tot = 0.0f;
            tot += v0.x; tot += v0.y; tot += v0.z; tot += v0.w;
            tot += v1.x; tot += v1.y; tot += v1.z; tot += v1.w;
            const FqGatherKarg Kq = fq_gather_karg();
            const float rs = rsqrtf(tot / (float)n + Kq->eps);
            fq_emit8<SUB, true, true>(
                lw, a, nullptr, g_raw, Kq->w_f32 != 0, Kq->wadd,
                Kq->y ? (Kq->y + (size_t)row * Kq->y_ld) : nullptr,
                Kq->q + (size_t)row * Kq->q_ld,
                Kq->s + (size_t)row * Kq->s_ld,
                rs, lane);
        }
    }
    if (CH::on) r4d_chain_done();
}

// Decode/verify register-preloaded fallback (non-256-aligned n, n < 512, or !inv_given): gathers
// local MoE partial directly into registers (with seq_ctrs atomics overlapped behind the gather
// when `inv_given` and wave-uniform), pushes immediately and overlaps link-gate, tail parity, and
// raw norm-gain prefetch with the PCIe RTT via fq_word_handshake_prefetch, stages reduced rows in
// LDS, and runs RMSNorm + FWHT128 + int8 group quantisation in one launch.
template <bool EW_F32, int TOPK, uint32_t THR, uint32_t SUB, int WPT, class CH>
__global__ __launch_bounds__(THR) void ar_gather_rmsnorm_quant_reg_kernel(FqGatherArKargs K_arg) {
    (void)K_arg;
    static_assert(THR >= 128u, "reg kernel requires at least 4 waves");
    {
        const FqGatherKarg Kw = fq_gather_karg();
        r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
    }
    if (CH::on) r4d_chain_wait();
    __shared__ alignas(16) float s_red[2][2][8];
    __shared__ unsigned int s_seq, s_slot;
    __shared__ long long s_gate_word;
    __shared__ int s_i[kArGatherLds];
    __shared__ float s_w[kArGatherLds];
    __shared__ alignas(16) uint16_t s_row[WPT * THR * 8];
    int4* const s_row4 = reinterpret_cast<int4*>(s_row);

    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));

    int r0, nrow, wpr, k0, k1;
    uint32_t lw;
    bool defer_par = false;
    int4 v[WPT];
    {
        const FqGatherKarg K0 = fq_gather_karg();

        r0 = (int)(((long)b * K0->M) / nb);
        const int r1 = (int)(((long)(b + 1) * K0->M) / nb);
        nrow = r1 - r0;
        wpr = (int)(K0->n >> 3);
        k0 = r0 * wpr;
        k1 = r1 * wpr;
        const int K = TOPK ? TOPK : K0->top_k;
        const int inv_given = K0->inv_given;
        const bool par2 = (THR == 256u && K0->nkb <= 4u && nrow > 1);
        lw = par2 ? (wave & 3u) : wave;
        const bool row_uniform = (nrow == 1) || ((wpr & 31) == 0);
        defer_par = (inv_given != 0) && row_uniform;

        if (defer_par) {
            /* Issue returning seq/parity atomics before gathering so their L2 round-trip overlaps
             * the MoE expert loads, and read inv/ew directly from scalar K$ with zero LDS staging. */
            unsigned int* const seq_ctrs = K0->seq_ctrs;
            const unsigned int nbw = K0->nbw;
            unsigned int* const par = seq_ctrs + nbw;
            unsigned int seq_old = 0u, slot_old = 0u;
            if (tid == 0u) seq_old = atomicAdd(&seq_ctrs[b], 1u);
            if (tid == kWave) slot_old = atomicAdd(&par[b], 1u);

            const uint16_t* const ye = K0->ye;
            const void* const ew = K0->ew;
            const int* const inv = K0->sorted_or_inv;
            const uint32_t ye_ld = K0->ye_ld, ew_ld = K0->ew_ld;
#pragma unroll
            for (int p = 0; p < WPT; ++p) {
                const int loc_base = p * (int)THR + (int)(wave * 32u);
                const int loc = loc_base + (int)lane;
                const int k = k0 + loc;
                if (k < k1) {
                    int r_loc, col_w_base;
                    if (nrow == 1) {
                        r_loc = 0;
                        col_w_base = loc_base;
                    } else if (nrow == 2) {
                        r_loc = (loc_base >= wpr) ? 1 : 0;
                        col_w_base = loc_base - r_loc * wpr;
                    } else {
                        r_loc = loc_base / wpr;
                        col_w_base = loc_base - r_loc * wpr;
                    }
                    if constexpr (TOPK == 10) {
                        v[p] = fq_u4_to_i4(fq_gather_word8_k10<EW_F32, (WPT == 1) ? 10 : 5>(
                            ye, ew, inv, r0 + r_loc, ye_ld, ew_ld,
                            (uint32_t)col_w_base * 8u, lane));
                    } else {
                        v[p] = fq_gather_word8_uniform<EW_F32, TOPK, 6, false>(
                            ye, ew, inv, nullptr, nullptr, r0 + r_loc, 0, K, ye_ld, ew_ld,
                            (uint32_t)col_w_base * 8u, lane);
                    }
                } else {
                    v[p] = make_int4(0, 0, 0, 0);
                }
            }

            if (tid == 0u) s_seq = seq_old + 1u;
            if (tid == kWave) s_slot = (slot_old + 1u) & 1u;
            r4d_lds_barrier();
        } else {
            /* Populate slot table (or clear s_i) and weights on waves 2+ so waves 0 and 1 enter
             * r4d_ar_seq_take immediately without waiting on global loads. */
            const int n_idx = nrow * K;
            const void* const ew = K0->ew;
            const int* const sorted_or_inv = K0->sorted_or_inv;
            const uint32_t ew_ld = K0->ew_ld;
            if (tid >= 64u) {
                for (int idx = (int)(tid - 64u); idx < n_idx; idx += (int)(THR - 64u)) {
                    const int rr = (nrow == 1) ? 0 : (idx / K);
                    const int j = (nrow == 1) ? idx : (idx - rr * K);
                    s_i[idx] = inv_given ? sorted_or_inv[(size_t)(r0 + rr) * K + j] : -1;
                    s_w[idx] = fq_gather_ew<EW_F32>(ew, (size_t)(r0 + rr) * ew_ld + j);
                }
            }
            r4d_ar_seq_take(K0->seq_ctrs, K0->nbw, s_seq, s_slot);
            if (!inv_given) {
                const int lo = r0 * K, hi = r1 * K, T = K0->M * K;
                for (int i = (int)tid; i < T; i += (int)THR) {
                    const int f = sorted_or_inv[i];
                    if (f >= lo && f < hi) s_i[f - lo] = i;
                }
                r4d_lds_barrier();
            }
            const uint16_t* const ye = K0->ye;
            const uint32_t ye_ld = K0->ye_ld;
#pragma unroll
            for (int p = 0; p < WPT; ++p) {
                const int loc = p * (int)THR + (int)tid;
                const int k = k0 + loc;
                if (k < k1) {
                    if (row_uniform) {
                        const int loc_base = p * (int)THR + (int)(wave * 32u);
                        int r_loc, col_w_base;
                        if (nrow == 1) {
                            r_loc = 0;
                            col_w_base = loc_base;
                        } else if (nrow == 2) {
                            r_loc = (loc_base >= wpr) ? 1 : 0;
                            col_w_base = loc_base - r_loc * wpr;
                        } else {
                            r_loc = loc_base / wpr;
                            col_w_base = loc_base - r_loc * wpr;
                        }
                        v[p] = fq_gather_word8_uniform<EW_F32, TOPK, 6, true>(
                            ye, ew, nullptr, s_i, s_w, r0 + r_loc, r_loc, K, ye_ld, ew_ld,
                            (uint32_t)col_w_base * 8u, lane);
                    } else {
                        int r_loc, col_w;
                        if (nrow == 2) {
                            r_loc = (loc >= wpr) ? 1 : 0;
                            col_w = loc - r_loc * wpr;
                        } else {
                            r_loc = loc / wpr;
                            col_w = loc - r_loc * wpr;
                        }
                        v[p] = fq_gather_word8<EW_F32, TOPK, true>(
                            ye, ew, nullptr, s_i, s_w, r0 + r_loc, r_loc, K, ye_ld, ew_ld, col_w);
                    }
                } else {
                    v[p] = make_int4(0, 0, 0, 0);
                }
            }
        }
    }

    uint4 g_raw[SUB];
    int4 m[WPT];
#pragma unroll
    for (int p = 0; p < WPT; ++p) m[p] = make_int4(0, 0, 0, 0);

    {
        const FqGatherKarg Kh = fq_gather_karg();
        const unsigned int sq = s_seq;
        const unsigned int slot = s_slot;
        int4* const ps = Kh->peer_base + (size_t)slot * Kh->slot_stride16;
        const int4* const ms = Kh->my_base + (size_t)slot * Kh->slot_stride16;
        fq_word_handshake_prefetch<THR>(Kh->peer_flags, Kh->my_flags, Kh->nbw, slot, (unsigned)b,
            sq, Kh->drain,
            [&](unsigned int& hh) {
#pragma unroll
                for (int p = 0; p < WPT; ++p) {
                    const int k = k0 + p * (int)THR + (int)tid;
                    if (k < k1) { ps[k] = v[p]; hh += r4d_archk_u4(v[p], 4u * (unsigned)k); }
                }
            },
            [&]() {
                const FqGatherKarg Kp = fq_gather_karg();
                if (tid == kWave) {
                    s_gate_word = Kp->gate
                        ? __hip_atomic_load(Kp->gate, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
                        : 0LL;
                }
                if (defer_par && tid >= kWave) {
                    unsigned int* const par = Kp->seq_ctrs + Kp->nbw;
                    const uint32_t ctid = tid - kWave;
                    const uint32_t nt_tail = THR - kWave;
                    for (unsigned int j = (unsigned)b + (ctid + 1u) * (unsigned)nb; j < Kp->nbw;
                         j += nt_tail * (unsigned)nb)
                        atomicAdd(&par[j], 1u);
                }
                preload_norm_gain_raw<SUB>(Kp->w, Kp->w_f32 != 0, Kp->n, Kp->nkb, lw, lane, g_raw);
            },
            [&](unsigned int& hh) {
#pragma unroll
                for (int p = 0; p < WPT; ++p) {
                    const int k = k0 + p * (int)THR + (int)tid;
                    if (k < k1) { m[p] = ms[k]; hh += r4d_archk_u4(m[p], 4u * (unsigned)k); }
                }
            });
    }

    {
        const FqGatherKarg Kl = fq_gather_karg();
        r4d_ar_link_landed(Kl->gate, (tid == 0u) ? s_gate_word : 0LL, Kl->gate_ctr,
                           (unsigned int)nb, tid);
        int4* const x_out4 = reinterpret_cast<int4*>(Kl->x_out);
        const int x_wpr = (int)(Kl->x_ld >> 3);
#pragma unroll
        for (int p = 0; p < WPT; ++p) {
            const int loc = p * (int)THR + (int)tid;
            const int k = k0 + loc;
            if (k < k1) {
                const int4 a = vadd_rne_bf16x8(v[p], m[p]);
                if (x_out4) {
                    int r_loc, col_w;
                    if (nrow == 1) {
                        r_loc = 0;
                        col_w = loc;
                    } else if (nrow == 2) {
                        r_loc = (loc >= wpr) ? 1 : 0;
                        col_w = loc - r_loc * wpr;
                    } else {
                        r_loc = loc / wpr;
                        col_w = loc - r_loc * wpr;
                    }
                    x_out4[(size_t)(r0 + r_loc) * x_wpr + col_w] = a;
                }
                s_row4[loc] = a;
            }
        }
        if (x_out4 && Kl->y && (void*)x_out4 == (void*)Kl->y) __syncthreads();
        else r4d_lds_barrier();
    }

    {
        const FqGatherKarg Kq = fq_gather_karg();
        fq_reg_norm_quant_rows<THR, SUB>(
            s_row, s_red, g_raw, Kq->w_f32 != 0, Kq->wadd, Kq->y, Kq->q, Kq->s, r0, nrow, Kq->n,
            Kq->nkb, Kq->eps, Kq->y_ld, Kq->q_ld, Kq->s_ld);
    }
    if (CH::on) r4d_chain_done();
}

// Prefill row-staged lossless coded form: gathers each stage j via division-free wave-uniform
// scalar-indexed loads into LDS (when S == 1 and the block's rows fit in dynamic LDS) or a
// 2-stage per-block ring buffer (or x_out / re-gather when ring_buf is null), encodes & pushes
// via r4d_arc2_put, pipelines push(j) -> publish(j) -> fold(j - 1) across up to S = 16 stages,
// and caches decoded peer scratch in registers via single-pass fq_arc2_sum_get. Always reads a
// pre-built inverse table.
template <bool EW_F32, int TOPK, uint32_t THR, uint32_t SUB, int S, class CH>
__global__ __launch_bounds__(THR) void ar_gather_rmsnorm_quant_coded_staged_kernel(
    FqGatherArKargs K_arg) {
    (void)K_arg;
    {
        const FqGatherKarg Kw = fq_gather_karg();
        r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
    }
    if (CH::on) r4d_chain_wait();
    constexpr uint32_t kNW = THR / kWave;
    extern __shared__ uint16_t d_row[];
    int4* const d_row4 = reinterpret_cast<int4*>(d_row);
    __shared__ alignas(16) float lds[2][kNW];
    __shared__ unsigned int s_seqv[S], s_slot;
    __shared__ unsigned int s_ck_put[2][kNW], s_ck_chk[kNW], s_ck_ok;
    __shared__ long long s_gate_word;
    __shared__ int s_r0, s_rb;

    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));

    float g_pre[SUB][4];
    bool use_prew, use_lds_lv;
    {
        const FqGatherKarg K0 = fq_gather_karg();
        const unsigned int pt = THR > 32u ? 32u : 0u;
        unsigned int* const seq_ctrs = K0->seq_ctrs;
        const unsigned int nbw = K0->nbw;
        unsigned int* const par = seq_ctrs + nbw;
        unsigned int seq_old = 0u, slot_old = 0u;
        if (tid < (uint32_t)S) seq_old = atomicAdd(&seq_ctrs[b * S + tid], 1u);
        if (tid == pt) slot_old = atomicAdd(&par[b], 1u);
        const long long gw = r4d_ar_link_word(K0->gate, tid);

        use_prew = (K0->nkb <= kNW);
        if (use_prew) {
            if (K0->w_f32)
                preload_norm_gain<true, SUB>(K0->w, K0->n, K0->nkb, K0->wadd, wave, lane, g_pre);
            else
                preload_norm_gain<false, SUB>(K0->w, K0->n, K0->nkb, K0->wadd, wave, lane, g_pre);
        }

        const int r0_v = (int)(((long)b * K0->M) / nb);
        const int r1_v = (int)(((long)(b + 1) * K0->M) / nb);
        const int rb_v = r1_v - r0_v;
        use_lds_lv = (S == 1) && (rb_v > 0) && (rb_v <= K0->lds_rows);

        if (tid == 0u) {
            s_gate_word = gw;
            s_r0 = r0_v;
            s_rb = rb_v;
        }
        if (tid < (uint32_t)S) s_seqv[tid] = seq_old + 1u;
        if (tid == pt) s_slot = (slot_old + 1u) & 1u;
        for (unsigned int j = (unsigned)b + (tid + 1u) * (unsigned)nb; j < nbw;
             j += THR * (unsigned)nb)
            atomicAdd(&par[j], 1u);
        r4d_lds_barrier();
    }

    constexpr int kRingSlots = (S > 1) ? 2 : 1;
    auto rj_of = [&](int j) { return s_r0 + (int)(((long)j * s_rb) / S); };
    auto ring_of = [&](FqGatherKarg K, int j) -> int4* {
        if (!K->ring_buf) return nullptr;
        const int rs_idx = (S > 1) ? (j & 1) : 0;
        return K->ring_buf +
               ((size_t)b * kRingSlots + (size_t)rs_idx) * (size_t)K->ring_slot_words;
    };
    auto push = [&](int j) -> unsigned int {
        const FqGatherKarg Kp = fq_gather_karg();
        const int wpr = (int)(Kp->n >> 3);
        const int x_wpr = (int)(Kp->x_ld >> 3);
        const int n16 = Kp->M * wpr;
        const int K = TOPK ? TOPK : Kp->top_k;
        const R4dArc2 ps = r4d_arc2_at(Kp->peer_base + (size_t)s_slot * Kp->slot_stride16, n16);
        int4* const rslot = use_lds_lv ? nullptr : ring_of(Kp, j);
        int4* const x_out4 = reinterpret_cast<int4*>(Kp->x_out);
        const uint16_t* const ye = Kp->ye;
        const void* const ew = Kp->ew;
        const int* const inv = Kp->sorted_or_inv;
        const uint32_t ye_ld = Kp->ye_ld, ew_ld = Kp->ew_ld;

        const int rj0 = rj_of(j), rj1 = rj_of(j + 1);
        const int s0 = rj0 * wpr, e = rj1 * wpr;
        const int drow = (int)THR / wpr;
        const int dcol = (int)THR - drow * wpr;
        const int w_off = (int)(wave * 32u);
        const int r_init = w_off / wpr;
        int row = rj0 + r_init;
        int col_w_base = w_off - r_init * wpr;

        unsigned int hck = 0u;
        for (int k0 = s0 + w_off; k0 < e; k0 += (int)THR) {
            const int k = k0 + (int)lane;
            const int col_w = col_w_base + (int)lane;
            int4 v;
            if constexpr (TOPK == 10) {
                v = fq_u4_to_i4(fq_gather_word8_k10<EW_F32, 5>(
                    ye, ew, inv, row, ye_ld, ew_ld, (uint32_t)col_w_base * 8u, lane));
            } else {
                v = fq_gather_word8_uniform<EW_F32, TOPK, 4, false>(
                    ye, ew, inv, nullptr, nullptr, row, 0, K, ye_ld, ew_ld,
                    (uint32_t)col_w_base * 8u, lane);
            }
            if (use_lds_lv) d_row4[k - s0] = v;
            else if (rslot) rslot[k - s0] = v;
            else if (x_out4) x_out4[(size_t)row * x_wpr + col_w] = v;
            hck += r4d_arc2_put(ps, k0, v);
            row += drow;
            col_w_base += dcol;
            if (col_w_base >= wpr) { col_w_base -= wpr; ++row; }
        }
        return hck;
    };
    auto publish = [&](int j, unsigned int hck) {
        const FqGatherKarg Kpub = fq_gather_karg();
        const unsigned int v = (unsigned)(b * S + j);
        const int drain = Kpub->drain;
        fq_archk_publish<THR>(hck, Kpub->peer_flags, Kpub->nbw, s_slot, v, s_seqv[j], drain,
                              (S == 1 && drain == 4), s_ck_put[j & 1]);
    };
    auto fold = [&](int j) {
        const int rj0 = rj_of(j), rj1 = rj_of(j + 1);
        constexpr int kCacheP = 8;
        r4d_u32x4 pv0 = {}, pv1 = {}, pv2 = {}, pv3 = {};
        r4d_u32x4 pv4 = {}, pv5 = {}, pv6 = {}, pv7 = {};
        {
            const FqGatherKarg Kw = fq_gather_karg();
            const unsigned int v = (unsigned)(b * S + j);
            const unsigned int sq = s_seqv[j];
            const unsigned int slot = s_slot;
            const int wpr = (int)(Kw->n >> 3);
            const int n16 = Kw->M * wpr;
            const R4dArc2 ms = r4d_arc2_at(Kw->my_base + (size_t)slot * Kw->slot_stride16, n16);
            const bool need_global_sync =
                !use_lds_lv && (Kw->ring_buf != nullptr || Kw->x_out != nullptr);
            if (tid == 0u) {
                unsigned long long z = 0;
                while (r4d_ar_seq_behind(__hip_atomic_load(&Kw->my_flags[v], __ATOMIC_RELAXED,
                                                           __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
                    if (++z > R4D_ARQ_SPIN_MAX) __builtin_trap();
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            if (need_global_sync) __syncthreads();
            else r4d_lds_barrier();
            if (Kw->acq) __threadfence_system();
            fq_archk_wait<THR>(Kw->my_flags, Kw->nbw, slot, v, sq, s_ck_chk, s_ck_ok,
                               [&](unsigned int& hh) {
                int pass = 0;
                for (int row = rj0; row < rj1; ++row) {
                    for (int col_w0 = (int)(wave * 32u); col_w0 < wpr; col_w0 += (int)THR, ++pass) {
                        const int k0 = row * wpr + col_w0;
                        if (pass < kCacheP) {
                            const r4d_u32x4 dec = fq_arc2_sum_get(ms, k0, hh);
                            if (pass == 0)      pv0 = dec;
                            else if (pass == 1) pv1 = dec;
                            else if (pass == 2) pv2 = dec;
                            else if (pass == 3) pv3 = dec;
                            else if (pass == 4) pv4 = dec;
                            else if (pass == 5) pv5 = dec;
                            else if (pass == 6) pv6 = dec;
                            else                pv7 = dec;
                        } else {
                            hh += r4d_arc2_sum(ms, k0);
                        }
                    }
                }
            });
            if (j == S - 1)
                r4d_ar_link_landed(Kw->gate, (tid == 0u) ? s_gate_word : 0LL, Kw->gate_ctr,
                                   (unsigned int)nb, tid);
        }

        int pass = 0;
        for (int row = rj0; row < rj1; ++row) {
            const int ro = row - rj0;
            uint32_t n = 0u;
            bool alias_xy = false;
            int4* d_this4 = d_row4;
            const uint16_t* nr = d_row;
            {
                const FqGatherKarg Kd = fq_gather_karg();
                n = Kd->n;
                const int wpr = (int)(n >> 3);
                const int x_wpr = (int)(Kd->x_ld >> 3);
                const int n16 = Kd->M * wpr;
                const R4dArc2 ms = r4d_arc2_at(Kd->my_base + (size_t)s_slot * Kd->slot_stride16, n16);
                const int4* const rslot = use_lds_lv ? nullptr : ring_of(Kd, j);
                int4* const x_out4 = reinterpret_cast<int4*>(Kd->x_out);
                alias_xy = (x_out4 != nullptr) && (Kd->y != nullptr) &&
                           ((void*)x_out4 == (void*)Kd->y);
                if (use_lds_lv) {
                    d_this4 = d_row4 + (size_t)ro * wpr;
                    nr = d_row + (size_t)ro * n;
                }
                for (int col_w0 = (int)(wave * 32u); col_w0 < wpr; col_w0 += (int)THR, ++pass) {
                    const int col_w = col_w0 + (int)lane;
                    int4 lv;
                    if (use_lds_lv) {
                        lv = d_this4[col_w];
                    } else if (rslot) {
                        lv = rslot[ro * wpr + col_w];
                    } else if (x_out4) {
                        lv = x_out4[(size_t)row * x_wpr + col_w];
                    } else {
                        const FqGatherKarg Kg = fq_gather_karg();
                        const int K = TOPK ? TOPK : Kg->top_k;
                        (void)K;
                        if constexpr (TOPK == 10) {
                            lv = fq_u4_to_i4(fq_gather_word8_k10<EW_F32, 5>(
                                Kg->ye, Kg->ew, Kg->sorted_or_inv, row, Kg->ye_ld, Kg->ew_ld,
                                (uint32_t)col_w0 * 8u, lane));
                        } else {
                            lv = fq_gather_word8_uniform<EW_F32, TOPK, 4, false>(
                                Kg->ye, Kg->ew, Kg->sorted_or_inv, nullptr, nullptr, row, 0, K,
                                Kg->ye_ld, Kg->ew_ld, (uint32_t)col_w0 * 8u, lane);
                        }
                    }
                    int4 peer_v;
                    if (pass < kCacheP) {
                        r4d_u32x4 pv;
                        if (pass == 0)      pv = pv0;
                        else if (pass == 1) pv = pv1;
                        else if (pass == 2) pv = pv2;
                        else if (pass == 3) pv = pv3;
                        else if (pass == 4) pv = pv4;
                        else if (pass == 5) pv = pv5;
                        else if (pass == 6) pv = pv6;
                        else                pv = pv7;
                        peer_v = fq_u4_to_i4(pv);
                    } else {
                        peer_v = r4d_arc2_get(ms, row * wpr + col_w0);
                    }
                    const int4 a = vadd_rne_bf16x8(lv, peer_v);
                    if (x_out4) x_out4[(size_t)row * x_wpr + col_w] = a;
                    d_this4[col_w] = a;
                }
            }
            if (alias_xy) __syncthreads();
            else r4d_lds_barrier();
            const float ss = lanes_sumsq(nr, n);
            const float tot = block_sum_lds<kNW>(ss, lds[ro & 1]);
            {
                const FqGatherKarg Kq = fq_gather_karg();
                const float rs = rsqrtf(tot / (float)n + Kq->eps);
                norm_quant_row_hi8<THR, SUB, true>(
                    nr, g_pre, use_prew, Kq->w, Kq->w_f32 != 0, Kq->wadd,
                    Kq->y ? Kq->y + (size_t)row * Kq->y_ld : nullptr,
                    Kq->q + (size_t)row * Kq->q_ld, Kq->s, (size_t)row * Kq->s_ld,
                    n, Kq->nkb, wave, lane, rs);
            }
            if (!use_lds_lv && row + 1 < rj1) r4d_lds_barrier();
        }
    };

    if constexpr (S == 1) {
        const FqGatherKarg Kl = fq_gather_karg();
        if (Kl->drain == 4) {
            if (tid == 0u) arq_store_rel(&Kl->peer_flags[b], s_seqv[0]);
            const unsigned long long t0 = wall_clock64();
            while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
        }
    }
#pragma nounroll
    for (int step = 0; step <= S; ++step) {
        if (step < S) publish(step, push(step));
        if (step > 0) fold(step - 1);
    }
    if (CH::on) r4d_chain_done();
}

// Plain / host-mailbox fallback for ar_gather_rmsnorm_had_quant_i8g: serves stage != 0 (--p2p off),
// non-256-aligned n, or uncoded large M. Always reads a pre-built inverse table `inv`.
template <bool EW_F32, int TOPK, uint32_t THR, uint32_t SUB, class CH>
__global__ __launch_bounds__(THR) void ar_gather_rmsnorm_quant_plain_kernel(
    FqGatherArKargs K_arg) {
    (void)K_arg;
    {
        const FqGatherKarg Kw0 = fq_gather_karg();
        if (!Kw0->stage) r4d_ar_link_wake(Kw0->peer_flags, Kw0->nbw);
    }
    if (CH::on) r4d_chain_wait();
    constexpr uint32_t kNW = THR / kWave;
    extern __shared__ uint16_t d_row[];
    int4* const d_row4 = reinterpret_cast<int4*>(d_row);
    __shared__ alignas(16) float lds[2][kNW];
    __shared__ unsigned int s_seq, s_slot;
    __shared__ unsigned int s_ck_put[kNW], s_ck_chk[kNW], s_ck_ok;
    __shared__ long long s_gate_word;

    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));

    float g_pre[SUB][4];
    int r0, r1;
    bool use_prew, use_lds_lv;
    {
        const FqGatherKarg K0 = fq_gather_karg();
        const unsigned int pt = THR > 32u ? 32u : 0u;
        unsigned int* const seq_ctrs = K0->seq_ctrs;
        const unsigned int nbw = K0->nbw;
        unsigned int* const par = seq_ctrs + nbw;
        unsigned int seq_old = 0u, slot_old = 0u;
        if (tid == 0u) seq_old = atomicAdd(&seq_ctrs[b], 1u);
        if (tid == pt) slot_old = atomicAdd(&par[b], 1u);
        const long long gw = r4d_ar_link_word(K0->gate, tid);

        use_prew = (K0->nkb <= kNW);
        if (use_prew) {
            if (K0->w_f32)
                preload_norm_gain<true, SUB>(K0->w, K0->n, K0->nkb, K0->wadd, wave, lane, g_pre);
            else
                preload_norm_gain<false, SUB>(K0->w, K0->n, K0->nkb, K0->wadd, wave, lane, g_pre);
        }

        r0 = (int)(((long)b * K0->M) / nb);
        r1 = (int)(((long)(b + 1) * K0->M) / nb);
        use_lds_lv = (r1 > r0) && ((r1 - r0) <= K0->lds_rows);

        if (tid == 0u) s_gate_word = gw;
        if (tid == 0u) s_seq = seq_old + 1u;
        if (tid == pt) s_slot = (slot_old + 1u) & 1u;
        for (unsigned int j = (unsigned)b + (tid + 1u) * (unsigned)nb; j < nbw;
             j += THR * (unsigned)nb)
            atomicAdd(&par[j], 1u);
        r4d_lds_barrier();
    }

    unsigned int hck = 0u;
    {
        const FqGatherKarg Kp = fq_gather_karg();
        const unsigned int sq = s_seq;
        const unsigned int slot = s_slot;
        int4* const ps = Kp->peer_base + (size_t)slot * Kp->slot_stride16;
        const int wpr = (int)(Kp->n >> 3);
        const int x_wpr = (int)(Kp->x_ld >> 3);
        const int K = TOPK ? TOPK : Kp->top_k;
        int4* const loc_buf4 = use_lds_lv ? nullptr : Kp->ring_buf;
        int4* const x_out4 = reinterpret_cast<int4*>(Kp->x_out);
        const uint16_t* const ye = Kp->ye;
        const void* const ew = Kp->ew;
        const int* const inv = Kp->sorted_or_inv;
        const uint32_t ye_ld = Kp->ye_ld, ew_ld = Kp->ew_ld;
        const int rb = r1 - r0;
        const int s0 = r0 * wpr, e = r1 * wpr;

        if (Kp->drain == 4) {
            if (tid == 0u) arq_store_rel(&Kp->peer_flags[b], sq);
            const unsigned long long t0 = wall_clock64();
            while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
        }

        const bool row_uniform = (rb == 1) || ((wpr & 31) == 0);
        const int drow = (int)THR / wpr;
        const int dcol = (int)THR - drow * wpr;
        if (row_uniform) {
            const int w_off = (int)(wave * 32u);
            const int r_init = (rb == 1) ? 0 : (w_off / wpr);
            int row = r0 + r_init;
            int col_w_base = (rb == 1) ? w_off : (w_off - r_init * wpr);
            for (int k0 = s0 + w_off; k0 < e; k0 += (int)THR) {
                const int k = k0 + (int)lane;
                if (k < e) {
                    const int col_w = col_w_base + (int)lane;
                    int4 v;
                    if constexpr (TOPK == 10) {
                        v = fq_u4_to_i4(fq_gather_word8_k10<EW_F32, 5>(
                            ye, ew, inv, row, ye_ld, ew_ld, (uint32_t)col_w_base * 8u, lane));
                    } else {
                        v = fq_gather_word8_uniform<EW_F32, TOPK, 4, false>(
                            ye, ew, inv, nullptr, nullptr, row, 0, K, ye_ld, ew_ld,
                            (uint32_t)col_w_base * 8u, lane);
                    }
                    if (use_lds_lv) d_row4[k - s0] = v;
                    else if (loc_buf4) loc_buf4[k] = v;
                    else if (x_out4) x_out4[(size_t)row * x_wpr + col_w] = v;
                    ps[k] = v;
                    hck += r4d_archk_u4(v, 4u * (unsigned)k);
                }
                row += drow;
                col_w_base += dcol;
                if (col_w_base >= wpr) { col_w_base -= wpr; ++row; }
            }
        } else {
            const int r_init = (int)tid / wpr;
            int row = r0 + r_init;
            int col_w = (int)tid - r_init * wpr;
            for (int k = s0 + (int)tid; k < e; k += (int)THR) {
                const int4 v = fq_gather_word8<EW_F32, TOPK, false>(
                    ye, ew, inv, nullptr, nullptr, row, 0, K, ye_ld, ew_ld, col_w);
                if (use_lds_lv) d_row4[k - s0] = v;
                else if (loc_buf4) loc_buf4[k] = v;
                else if (x_out4) x_out4[(size_t)row * x_wpr + col_w] = v;
                ps[k] = v;
                hck += r4d_archk_u4(v, 4u * (unsigned)k);
                row += drow;
                col_w += dcol;
                if (col_w >= wpr) { col_w -= wpr; ++row; }
            }
        }
    }

    {
        const FqGatherKarg Kw = fq_gather_karg();
        const unsigned int sq = s_seq;
        const unsigned int slot = s_slot;
        const int drain = Kw->drain;
        fq_archk_publish<THR>(hck, Kw->peer_flags, Kw->nbw, slot, (unsigned)b, sq, drain,
                              drain == 4, s_ck_put);
        if (tid == 0u) {
            unsigned long long z = 0;
            while (r4d_ar_seq_behind(__hip_atomic_load(&Kw->my_flags[b], __ATOMIC_RELAXED,
                                                       __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
                if (++z > R4D_ARQ_SPIN_MAX) __builtin_trap();
                __builtin_amdgcn_s_sleep(1);
            }
        }
        const bool need_global_sync =
            !use_lds_lv && (Kw->ring_buf != nullptr || Kw->x_out != nullptr);
        if (need_global_sync) __syncthreads();
        else r4d_lds_barrier();
        if (Kw->acq) __threadfence_system();
        const int4* const ms0 = Kw->my_base + (size_t)slot * Kw->slot_stride16;
        const long md = r4d_archk_md(Kw->stage, Kw->my_base);
        const int wpr = (int)(Kw->n >> 3);
        fq_archk_wait<THR>(Kw->my_flags, Kw->nbw, slot, (unsigned)b, sq, s_ck_chk, s_ck_ok,
                           [&](unsigned int& h) {
            for (int k = r0 * wpr + (int)tid; k < r1 * wpr; k += (int)THR)
                h += r4d_archk_u4(r4d_archk_keep(&ms0[k], md), 4u * (unsigned)k);
        });
        if (md) __syncthreads();
        r4d_ar_link_landed(Kw->gate, (tid == 0u) ? s_gate_word : 0LL, Kw->gate_ctr,
                           (unsigned int)nb, tid);
    }

    for (int row = r0; row < r1; ++row) {
        const int ro = row - r0;
        uint32_t n = 0u;
        bool alias_xy = false;
        int4* d_this4 = d_row4;
        const uint16_t* nr = d_row;
        {
            const FqGatherKarg Kd = fq_gather_karg();
            n = Kd->n;
            const int wpr = (int)(n >> 3);
            const int x_wpr = (int)(Kd->x_ld >> 3);
            const int4* const ms0 = Kd->my_base + (size_t)s_slot * Kd->slot_stride16;
            const int4* const ms = r4d_archk_moved(ms0, r4d_archk_md(Kd->stage, Kd->my_base));
            const int4* const loc_buf4 = use_lds_lv ? nullptr : Kd->ring_buf;
            int4* const x_out4 = reinterpret_cast<int4*>(Kd->x_out);
            alias_xy = (x_out4 != nullptr) && (Kd->y != nullptr) &&
                       ((void*)x_out4 == (void*)Kd->y);
            if (use_lds_lv) {
                d_this4 = d_row4 + (size_t)ro * wpr;
                nr = d_row + (size_t)ro * n;
            }
            for (int col_w = (int)tid; col_w < wpr; col_w += (int)THR) {
                const int k = row * wpr + col_w;
                const int4 pv = ms[k];
                int4 lv;
                if (use_lds_lv) {
                    lv = d_this4[col_w];
                } else if (loc_buf4) {
                    lv = loc_buf4[k];
                } else if (x_out4) {
                    lv = x_out4[(size_t)row * x_wpr + col_w];
                } else {
                    const FqGatherKarg Kg = fq_gather_karg();
                    const int K = TOPK ? TOPK : Kg->top_k;
                    (void)K;
                    if constexpr (TOPK == 10) {
                        lv = fq_u4_to_i4(fq_gather_word8_k10<EW_F32, 5>(
                            Kg->ye, Kg->ew, Kg->sorted_or_inv, row, Kg->ye_ld, Kg->ew_ld,
                            (uint32_t)(col_w - (int)lane) * 8u, lane));
                    } else {
                        lv = fq_gather_word8_uniform<EW_F32, TOPK, 4, false>(
                            Kg->ye, Kg->ew, Kg->sorted_or_inv, nullptr, nullptr, row, 0, K,
                            Kg->ye_ld, Kg->ew_ld, (uint32_t)(col_w - (int)lane) * 8u, lane);
                    }
                }
                const int4 a = vadd_rne_bf16x8(lv, pv);
                if (x_out4) x_out4[(size_t)row * x_wpr + col_w] = a;
                d_this4[col_w] = a;
            }
        }
        if (alias_xy) __syncthreads();
        else r4d_lds_barrier();
        const float ss = lanes_sumsq(nr, n);
        const float tot = block_sum_lds<kNW>(ss, lds[ro & 1]);
        {
            const FqGatherKarg Kq = fq_gather_karg();
            const float rs = rsqrtf(tot / (float)n + Kq->eps);
            norm_quant_row_hi8<THR, SUB, true>(
                nr, g_pre, use_prew, Kq->w, Kq->w_f32 != 0, Kq->wadd,
                Kq->y ? Kq->y + (size_t)row * Kq->y_ld : nullptr,
                Kq->q + (size_t)row * Kq->q_ld, Kq->s, (size_t)row * Kq->s_ld,
                n, Kq->nkb, wave, lane, rs);
        }
        if (!use_lds_lv && row + 1 < r1) r4d_lds_barrier();
    }
    if (CH::on) r4d_chain_done();
}

// ---------------------------------------------------------------------------------------------
// Four-rank exact one-shot all-reduce + optional residual add + RMS norm + 128-wide Hadamard +
// IQ8R (256-group) / 128-group int8 quantisation in one launch (ar_rmsnorm_had_quant_iq8r_4rank).
// Transport matches r4d_ar_oneshot_4rank_exact and ar_rmsnorm_quant_i8_wide_kernel (wide seq,
// 2*s handshake, (parity, source) slots, r4d_ar_link_landed), so it safely shares an ArInst on
// one stream. Each row's folded bf16 sum is written both to `x` (preserving the standalone AR
// contract) and to dynamic LDS `rowbuf[n]`, so lanes_sumsq and norm_quant_row read from LDS with
// zero VRAM re-reads and bit-identical arithmetic to all_reduce + rmsnorm_had_quant_iq8r.
template <int WS>
struct FqArWideKargs {
    R4DArWidePeers<int4, WS - 1> peers;
    uint16_t*     x;
    uint16_t*     res;
    const void*   w;
    uint16_t*     y;
    uint8_t*      q;
    float*        s;
    const int4*   my_base;
    unsigned int* my_flags;
    unsigned int* seq_ctrs;
    long long*    gate;
    unsigned int* gate_ctr;
    int           M;
    uint32_t      n;
    uint32_t      nkb;
    float         eps;
    float         wadd;
    uint32_t      r_ld;
    uint32_t      y_ld;
    uint32_t      q_ld;
    uint32_t      s_ld;
    int           slot_stride16;
    int           rank;
    int           drain;
    int           acq;
    int           pub;
};
static_assert(sizeof(FqArWideKargs<4>) <= RAD_CHAIN_KARG_OFF,
              "FqArWideKargs overlaps chain record");

template <int WS>
struct FqArWideKargTraits {
    typedef const __attribute__((address_space(4))) FqArWideKargs<WS> Karg;
    typedef Karg* Ptr;
};
template <int WS>
__device__ __forceinline__ typename FqArWideKargTraits<WS>::Ptr fq_ar_wide_karg() {
    typename FqArWideKargTraits<WS>::Ptr p =
        (typename FqArWideKargTraits<WS>::Ptr)__builtin_amdgcn_kernarg_segment_ptr();
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+s"(p));
#endif
    return p;
}

template <int WS>
__device__ __forceinline__ int4 fq_fold_word8(const int4* const* src4, size_t k) {
    int4 v[WS];
#pragma unroll
    for (int r = 0; r < WS; ++r) v[r] = src4[r][k];
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
#pragma unroll
    for (int r = 0; r < WS; ++r) {
        const uint16_t* pv = reinterpret_cast<const uint16_t*>(&v[r]);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] += bf2f(pv[j]);
    }
    int4 a;
    uint16_t* pa = reinterpret_cast<uint16_t*>(&a);
#pragma unroll
    for (int j = 0; j < 8; ++j) pa[j] = (uint16_t)(bf16_hi_rne_nan(acc[j]) >> 16);
    return a;
}

template <bool WF32, bool RES, uint32_t THR, uint32_t SUB, int WS, class CH = R4dUnchained>
__global__ __launch_bounds__(THR) void ar_rmsnorm_had_quant_i8g_wide_kernel(
    FqArWideKargs<WS> K_arg) {
    (void)K_arg;
    if (CH::on) r4d_chain_wait();
    constexpr int NPEERS = WS - 1;
    extern __shared__ uint16_t rowbuf[];
    __shared__ alignas(16) float lds[THR / kWave];
    __shared__ unsigned int s_seq, s_slot;
    __shared__ long long s_gate_word;
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;

    using KargPtr = typename FqArWideKargTraits<WS>::Ptr;
    int r0, r1;
    {
        const KargPtr K0 = fq_ar_wide_karg<WS>();
        const long long gw = r4d_ar_link_word(K0->gate, tid);
        if (tid == 0u) s_gate_word = gw;
        r0 = (int)(((long)b * K0->M) / nb);
        r1 = (int)(((long)(b + 1) * K0->M) / nb);
        r4d_ar_seq_take(K0->seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
    }

    {
        const KargPtr Kp = fq_ar_wide_karg<WS>();
        const int parity = (int)s_slot;
        const int rank = Kp->rank;
        const int slot_stride16 = Kp->slot_stride16;
        int4* ps[NPEERS];
#pragma unroll
        for (int p = 0; p < NPEERS; ++p)
            ps[p] = Kp->peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride16;
        const int wpr = (int)(Kp->n >> 3);
        const int4* const in4 = (const int4*)Kp->x;
        for (int k = r0 * wpr + (int)tid; k < r1 * wpr; k += (int)THR) {
            const int4 v = in4[k];
#pragma unroll
            for (int p = 0; p < NPEERS; ++p) ps[p][k] = v;
        }
    }

    {
        const KargPtr Kw = fq_ar_wide_karg<WS>();
        R4DArWidePeers<int4, NPEERS> peers;
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) {
            peers.scratch[p] = Kw->peers.scratch[p];
            peers.flags[p]   = Kw->peers.flags[p];
            peers.rank[p]    = Kw->peers.rank[p];
        }
        r4d_ar_handshake<WS>(peers, Kw->my_flags, b, Kw->rank, 2u * s_seq, Kw->drain, Kw->acq,
                             Kw->pub);
        r4d_ar_link_landed(Kw->gate, (tid == 0u) ? s_gate_word : 0LL, Kw->gate_ctr,
                           (unsigned int)nb, tid);
    }

    {
        const KargPtr Kr = fq_ar_wide_karg<WS>();
        const int parity = (int)s_slot;
        const int rank = Kr->rank;
        const int slot_stride16 = Kr->slot_stride16;
        uint16_t* const x = Kr->x;
        uint16_t* const res = Kr->res;
        const void* const w = Kr->w;
        uint16_t* const y = Kr->y;
        uint8_t* const q = Kr->q;
        float* const s = Kr->s;
        const uint32_t n = Kr->n, nkb = Kr->nkb;
        const float eps = Kr->eps, wadd = Kr->wadd;
        const uint32_t r_ld = Kr->r_ld, y_ld = Kr->y_ld, q_ld = Kr->q_ld, s_ld = Kr->s_ld;
        const int wpr = (int)(n >> 3);

        const int4* src4[WS];
#pragma unroll
        for (int r = 0; r < WS; ++r)
            src4[r] = r == rank ? (const int4*)x
                                : Kr->my_base + ((size_t)parity * WS + r) * (size_t)slot_stride16;

        for (int row = r0; row < r1; ++row) {
            uint16_t* __restrict__ xr = x + (size_t)row * n;
            uint16_t* __restrict__ rr = RES ? res + (size_t)row * r_ld : nullptr;
            for (int k = (int)tid; k < wpr; k += (int)THR) {
                const int4 folded = fq_fold_word8<WS>(src4, (size_t)row * wpr + k);
                ((int4*)xr)[k] = folded;
                ((int4*)rowbuf)[k] = folded;
            }
            __syncthreads();
            if constexpr (RES) {
                for (uint32_t i = tid; i < n; i += THR) {
                    const uint16_t h = f2bf(bf2f(rr[i]) + bf2f(rowbuf[i]));
                    rr[i] = h;
                    rowbuf[i] = h;
                }
                __syncthreads();
            }
            const float ss = lanes_sumsq(rowbuf, n);
            const float rs = rsqrtf(block_sum<THR / kWave>(ss, lds) / (float)n + eps);
            norm_quant_row<WF32, THR, true, SUB, true>(
                rowbuf, w, y ? y + (size_t)row * y_ld : nullptr, q + (size_t)row * q_ld, s,
                (size_t)row * s_ld, n, nkb, rs, wadd);
            if (row + 1 < r1) __syncthreads();
        }
    }
    if (CH::on) r4d_chain_done();
}

// Shared exact sandwich epilogue over an LDS-staged folded bf16 row:
//   post-norm(w_post, post_eps, wadd) -> residual += pv -> pre-norm(w, eps, wadd) -> Hadamard/IQ8R.
// Caller must have populated rowbuf[0..n) and issued __syncthreads(). Reads only LDS for both
// sums and for norm_quant_row, so `yr` may safely alias `x`.
template <bool WF32, uint32_t THR>
__device__ __forceinline__ void sandwich_iq8r_row_lds(
    uint16_t* __restrict__ rowbuf, uint16_t* __restrict__ rr, const void* __restrict__ w,
    const void* __restrict__ wp, uint16_t* __restrict__ yr, uint8_t* __restrict__ qr,
    float* __restrict__ s, size_t s_row, uint32_t n, uint32_t nkb, float eps, float post_eps,
    float wadd, float* lds) {
    const uint32_t tid = threadIdx.x;
    const float s1s = lanes_sumsq(rowbuf, n);
    const float s1 = rsqrtf(block_sum<THR / kWave>(s1s, lds) / (float)n + post_eps);
    __syncthreads();   // lds is reused by the second sum
    for (uint32_t i = tid; i < n; i += THR) {
        const float g = WF32 ? ((const float*)wp)[i] : bf2f(((const uint16_t*)wp)[i]);
        const uint16_t pv = f2bf(bf2f(rowbuf[i]) * s1 * (g + wadd));
        const uint16_t h = f2bf(bf2f(rr[i]) + bf2f(pv));
        rr[i] = h;
        rowbuf[i] = h;
    }
    __syncthreads();
    const float ss = lanes_sumsq(rowbuf, n);
    const float s2 = rsqrtf(block_sum<THR / kWave>(ss, lds) / (float)n + eps);
    norm_quant_row<WF32, THR, true, 2, true>(rowbuf, w, yr, qr, s, s_row, n, nkb, s2, wadd);
}

// Two-rank exact all-reduce + sandwich post-norm (post_eps) + residual add + pre-norm (eps) +
// 128-wide Hadamard + IQ8R (256-group) int8 quantisation (ar_rmsnorm_post_had_quant_i8g).
template <bool WF32, uint32_t THR, class CH = R4dUnchained>
__global__ __launch_bounds__(THR) void ar_rmsnorm_post_had_quant_i8g_2rank_kernel(
    uint16_t* __restrict__ x, uint16_t* __restrict__ res, const void* __restrict__ w,
    const void* __restrict__ wp, uint16_t* __restrict__ y, uint8_t* __restrict__ q,
    float* __restrict__ s, int4* peer_base, const int4* my_base, unsigned int* peer_flags,
    unsigned int* my_flags, unsigned int* seq_ctrs, int M, uint32_t n, uint32_t nkb, float eps,
    float post_eps, float wadd, uint32_t r_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld,
    int slot_stride16, int drain, int acq, unsigned int nbw, long stage) {
    if (CH::on) r4d_chain_wait();
    extern __shared__ uint16_t rowbuf[];
    __shared__ float lds[THR / kWave];
    __shared__ unsigned int s_seq, s_slot;
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const int r0 = (int)(((long)b * M) / nb), r1 = (int)(((long)(b + 1) * M) / nb);

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    int4* const ps = peer_base + (size_t)s_slot * slot_stride16;
    const int4* ms = my_base + (size_t)s_slot * slot_stride16;
    const long md = r4d_archk_md(stage, my_base);

    const int wpr = (int)(n >> 3);
    const int4* const in4 = (const int4*)x;
    unsigned int hck = 0u;
    for (int k = r0 * wpr + (int)tid; k < r1 * wpr; k += (int)THR) {
        const int4 v = in4[k];
        ps[k] = v;
        hck += r4d_archk_u4(v, 4u * (unsigned)k);
    }
    r4d_archk_put(hck, peer_flags, nbw, s_slot, (unsigned)b, sq);
    if (drain == 1) __threadfence_system();
    else if (drain == 3) asm volatile("s_wait_storecnt 0x0" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        if (drain == 2) __threadfence_system();
        arq_store_rel(&peer_flags[b], sq);
        unsigned long long z = 0;
        while (r4d_ar_seq_behind(__hip_atomic_load(&my_flags[b], __ATOMIC_ACQUIRE,
                                                   __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
            if (++z > R4D_ARQ_SPIN_MAX) __builtin_trap();
        }
    }
    __syncthreads();
    if (acq) __threadfence_system();
    r4d_archk_wait(my_flags, nbw, s_slot, (unsigned)b, sq, [&](unsigned int& h) {
        const int4* const m4 = (const int4*)ms;
        for (int k = r0 * wpr + (int)tid; k < r1 * wpr; k += (int)THR)
            h += r4d_archk_u4(r4d_archk_keep(&m4[k], md), 4u * (unsigned)k);
    });
    ms = r4d_archk_moved(ms, md);
    const uint16_t* __restrict__ P = (const uint16_t*)ms;

    for (int row = r0; row < r1; ++row) {
        uint16_t* __restrict__ xr = x + (size_t)row * n;
        const uint16_t* __restrict__ pr = P + (size_t)row * n;
        uint16_t* __restrict__ rr = res + (size_t)row * r_ld;
        for (uint32_t i = tid; i < n; i += THR) {
            const uint16_t a = f2bf(bf2f(xr[i]) + bf2f(pr[i]));
            xr[i] = a;
            rowbuf[i] = a;
        }
        __syncthreads();
        sandwich_iq8r_row_lds<WF32, THR>(
            rowbuf, rr, w, wp, y ? y + (size_t)row * y_ld : nullptr, q + (size_t)row * q_ld, s,
            (size_t)row * s_ld, n, nkb, eps, post_eps, wadd, lds);
        if (row + 1 < r1) __syncthreads();
    }
    if (CH::on) r4d_chain_done();
}

// Four-rank exact one-shot wide all-reduce + sandwich post-norm (post_eps) + residual add +
// pre-norm (eps) + 128-wide Hadamard + IQ8R (256-group) int8 quantisation.
template <bool WF32, uint32_t THR, int WS, class CH = R4dUnchained>
__global__ __launch_bounds__(THR) void ar_rmsnorm_post_had_quant_i8g_wide_kernel(
    uint16_t* __restrict__ x, uint16_t* __restrict__ res, const void* __restrict__ w,
    const void* __restrict__ wp, uint16_t* __restrict__ y, uint8_t* __restrict__ q,
    float* __restrict__ s, R4DArWidePeers<int4, WS - 1> peers, const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs, int M, uint32_t n,
    uint32_t nkb, float eps, float post_eps, float wadd, uint32_t r_ld, uint32_t y_ld,
    uint32_t q_ld, uint32_t s_ld, int slot_stride16, int rank, int drain, int acq, int pub,
    long long* gate, unsigned int* gate_ctr) {
    if (CH::on) r4d_chain_wait();
    constexpr int NPEERS = WS - 1;
    extern __shared__ uint16_t rowbuf[];
    __shared__ float lds[THR / kWave];
    __shared__ unsigned int s_seq, s_slot;
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const int r0 = (int)(((long)b * M) / nb), r1 = (int)(((long)(b + 1) * M) / nb);
    const long long gate_word = r4d_ar_link_word(gate, tid);

    r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int sq = s_seq;
    const int parity = (int)s_slot;

    int4* ps[NPEERS];
#pragma unroll
    for (int p = 0; p < NPEERS; ++p)
        ps[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride16;
    const int wpr = (int)(n >> 3);
    const int4* const in4 = (const int4*)x;
    for (int k = r0 * wpr + (int)tid; k < r1 * wpr; k += (int)THR) {
        const int4 v = in4[k];
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) ps[p][k] = v;
    }

    r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * sq, drain, acq, pub);
    r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, tid);

    const int4* src4[WS];
#pragma unroll
    for (int r = 0; r < WS; ++r)
        src4[r] = r == rank ? (const int4*)x
                            : my_base + ((size_t)parity * WS + r) * (size_t)slot_stride16;

    for (int row = r0; row < r1; ++row) {
        uint16_t* __restrict__ xr = x + (size_t)row * n;
        uint16_t* __restrict__ rr = res + (size_t)row * r_ld;
        for (int k = (int)tid; k < wpr; k += (int)THR) {
            const int4 folded = fq_fold_word8<WS>(src4, (size_t)row * wpr + k);
            ((int4*)xr)[k] = folded;
            ((int4*)rowbuf)[k] = folded;
        }
        __syncthreads();
        sandwich_iq8r_row_lds<WF32, THR>(
            rowbuf, rr, w, wp, y ? y + (size_t)row * y_ld : nullptr, q + (size_t)row * q_ld, s,
            (size_t)row * s_ld, n, nkb, eps, post_eps, wadd, lds);
        if (row + 1 < r1) __syncthreads();
    }
    if (CH::on) r4d_chain_done();
}

// Four-rank exact two-shot with the IQ8R sandwich junction as its tail (no second launch,
// ~1.5x message/rank instead of 3x). Blocks [0, nbt) run the standalone exact two-shot over x in
// place and increment tail[0]; blocks [nbt, nbt + M) wait, stage x[row] in LDS, run
// sandwich_iq8r_row_lds, and the last junction block resets tail[0..1] to zero.
template <bool WF32, int WS>
__device__ __forceinline__ void ar_rmsnorm_post_had_quant_i8g_tail_body(
    uint16_t* __restrict__ x, uint16_t* __restrict__ res, const void* __restrict__ w,
    const void* __restrict__ wp, uint16_t* __restrict__ y, uint8_t* __restrict__ q,
    float* __restrict__ s, R4DArWidePeers<int4, WS - 1> peers, const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    unsigned int* __restrict__ tail, int M, uint32_t n, uint32_t nkb, float eps, float post_eps,
    float wadd, uint32_t r_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld, int slot_stride16,
    int rank, int nbt, int drain, int acq, int pub, long long* gate, unsigned int* gate_ctr) {
    constexpr uint32_t THR = 1024;
    constexpr int NPEERS = WS - 1;
    extern __shared__ uint16_t rowbuf[];
    __shared__ float lds[THR / kWave];
    __shared__ unsigned int s_seq, s_slot;
    const int b = (int)blockIdx.x, tid = (int)threadIdx.x, nt = (int)THR;

    if (b < nbt) {
        const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
        r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
        const unsigned int sq = s_seq;
        const int parity = (int)s_slot;
        int4* const x4 = (int4*)x;
        const int n16 = (int)(((long)M * n) >> 3);
        const int base = n16 / WS, rem = n16 % WS;
        const int sh_max = base + (rem ? 1 : 0);
#define R4D_PHT_OFF(o) ((o) * base + ((o) < rem ? (o) : rem))
#define R4D_PHT_LEN(o) (base + ((o) < rem ? 1 : 0))
        const int wd = (sh_max + nbt - 1) / nbt;
        const int w0 = b * wd;
        int w1 = w0 + wd; if (w1 > sh_max) w1 = sh_max;
        int4* pa[NPEERS];
#pragma unroll
        for (int p = 0; p < NPEERS; ++p)
            pa[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride16;
        for (int p = 0; p < NPEERS; ++p) {
            const int owner = peers.rank[p];
            const int4* src = x4 + (size_t)R4D_PHT_OFF(owner);
            int4* dst = pa[p];
            const int lim = w1 < R4D_PHT_LEN(owner) ? w1 : R4D_PHT_LEN(owner);
            for (int k = w0 + tid; k < lim; k += nt) dst[k] = src[k];
        }
        r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * sq - 1u, drain, acq, pub);
        const int4* src[WS];
#pragma unroll
        for (int r = 0; r < WS; ++r)
            src[r] = (r == rank) ? (x4 + (size_t)R4D_PHT_OFF(rank))
                                 : (my_base + ((size_t)parity * WS + r) * (size_t)slot_stride16);
        int4* my_out = x4 + (size_t)R4D_PHT_OFF(rank);
        const int my_lim = w1 < R4D_PHT_LEN(rank) ? w1 : R4D_PHT_LEN(rank);
        for (int k = w0 + tid; k < my_lim; k += nt) {
            const int4 o = fq_fold_word8<WS>(src, (size_t)k);
            my_out[k] = o;
#pragma unroll
            for (int p = 0; p < NPEERS; ++p) pa[p][sh_max + k] = o;
        }
        r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * sq, drain, acq, pub);
        r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nbt, (unsigned int)tid);
        for (int p = 0; p < NPEERS; ++p) {
            const int owner = peers.rank[p];
            const int4* srcB = my_base + ((size_t)parity * WS + owner) * (size_t)slot_stride16 + sh_max;
            int4* dst = x4 + (size_t)R4D_PHT_OFF(owner);
            const int lim = w1 < R4D_PHT_LEN(owner) ? w1 : R4D_PHT_LEN(owner);
            for (int k = w0 + tid; k < lim; k += nt) dst[k] = srcB[k];
        }
#undef R4D_PHT_OFF
#undef R4D_PHT_LEN
        __syncthreads();
        if (tid == 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __hip_atomic_fetch_add(&tail[0], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        return;
    }

    const int row = b - nbt;
    if (tid == 0) {
        unsigned long long z = 0;
        while (__hip_atomic_load(&tail[0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) <
               (unsigned int)nbt) {
            __builtin_amdgcn_s_sleep(1);
            if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const int4* const xr4 = (const int4*)(x + (size_t)row * n);
    const int wpr = (int)(n >> 3);
    for (int k = tid; k < wpr; k += nt) ((int4*)rowbuf)[k] = xr4[k];
    __syncthreads();
    sandwich_iq8r_row_lds<WF32, THR>(
        rowbuf, res + (size_t)row * r_ld, w, wp, y ? y + (size_t)row * y_ld : nullptr,
        q + (size_t)row * q_ld, s, (size_t)row * s_ld, n, nkb, eps, post_eps, wadd, lds);
    __syncthreads();
    if (tid == 0) {
        const unsigned int prev =
            __hip_atomic_fetch_add(&tail[1], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == (unsigned int)M) {
            __hip_atomic_store(&tail[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&tail[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

#define R4D_ARPHT_PARAMS uint16_t* __restrict__ x, uint16_t* __restrict__ res,                     \
    const void* __restrict__ w, const void* __restrict__ wp, uint16_t* __restrict__ y,             \
    uint8_t* __restrict__ q, float* __restrict__ s, R4DArWidePeers<int4, WS - 1> peers,            \
    const int4* __restrict__ my_base, unsigned int* __restrict__ my_flags,                         \
    unsigned int* __restrict__ seq_ctrs, unsigned int* __restrict__ tail, int M, uint32_t n,       \
    uint32_t nkb, float eps, float post_eps, float wadd, uint32_t r_ld, uint32_t y_ld,             \
    uint32_t q_ld, uint32_t s_ld, int slot_stride16, int rank, int nbt, int drain, int acq,        \
    int pub, long long* gate, unsigned int* gate_ctr
#define R4D_ARPHT_ARGS x, res, w, wp, y, q, s, peers, my_base, my_flags, seq_ctrs, tail, M, n,     \
    nkb, eps, post_eps, wadd, r_ld, y_ld, q_ld, s_ld, slot_stride16, rank, nbt, drain, acq, pub,   \
    gate, gate_ctr
template <bool WF32, int WS>
__global__ __launch_bounds__(1024) void ar_rmsnorm_post_had_quant_i8g_tail_kernel(R4D_ARPHT_PARAMS) {
    ar_rmsnorm_post_had_quant_i8g_tail_body<WF32, WS>(R4D_ARPHT_ARGS);
}
template <bool WF32, int WS>
__global__ __launch_bounds__(1024) void r4dchain_ar_rmsnorm_post_had_quant_i8g_tail(R4D_ARPHT_PARAMS) {
    r4d_chain_wait();
    ar_rmsnorm_post_had_quant_i8g_tail_body<WF32, WS>(R4D_ARPHT_ARGS);
    r4d_chain_done();
}
#undef R4D_ARPHT_ARGS
#undef R4D_ARPHT_PARAMS

// Four-rank split (`sp` 1 or 2) IQ8R sandwich junction: reduce-scatter bf16 partials of owned
// rows, run sandwich_iq8r_row_lds on owned rows, all-gather int8 q + f32 scales (+ residual when
// gres=1). Leaves `x` untouched (no bf16 output y).
template <bool WF32, uint32_t THR, int WS>
__device__ __forceinline__ void ar_rmsnorm_post_had_quant_i8g_sp_body(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ res, const void* __restrict__ w,
    const void* __restrict__ wp, uint32_t gres, uint8_t* __restrict__ q, float* __restrict__ s,
    R4DArWidePeers<int4, WS - 1> peers, const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs, int M, uint32_t n,
    uint32_t nkb, float eps, float post_eps, float wadd, uint32_t r_ld, uint32_t q_ld,
    uint32_t s_ld, int slot_stride16, int rank, int drain, int acq, int pub, long long* gate,
    unsigned int* gate_ctr) {
    constexpr int NPEERS = WS - 1;
    extern __shared__ uint16_t rowbuf[];
    uint8_t* const cbuf = (uint8_t*)(rowbuf + n);
    float* const sbuf = (float*)(cbuf + n);
    __shared__ float lds[THR / kWave];
    __shared__ unsigned int s_seq, s_slot;
    const int b = (int)blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const long long gate_word = r4d_ar_link_word(gate, tid);
    r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int sq = s_seq;
    const int parity = (int)s_slot;
    const int base = M / WS, rem = M % WS;
#define R4D_PHSP_R0(r) ((r) * base + ((r) < rem ? (r) : rem))
#define R4D_PHSP_NR(r) (base + ((r) < rem ? 1 : 0))
    const int n16 = (int)(n >> 3), c16 = (int)(n >> 4);
    const int sc16 = (int)((nkb * 4u + 15u) / 16u);
    const size_t offB = (size_t)(base + (rem ? 1 : 0)) * n16;
    const size_t rowB = (size_t)c16 + (size_t)sc16 + (gres ? (size_t)n16 : 0u);
    const size_t my_slot = ((size_t)parity * WS + rank) * (size_t)slot_stride16;

    // Hop 1: push my partials for each peer's local row b.
    for (int p = 0; p < NPEERS; ++p) {
        const int d = peers.rank[p];
        if (b >= R4D_PHSP_NR(d)) continue;
        const int4* src = (const int4*)(x + (size_t)(R4D_PHSP_R0(d) + b) * n);
        int4* dst = peers.scratch[p] + my_slot + (size_t)b * n16;
        for (int k = (int)tid; k < n16; k += (int)THR) dst[k] = src[k];
    }
    r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * sq - 1u, drain, acq, pub);

    if (b < R4D_PHSP_NR(rank)) {
        const int row = R4D_PHSP_R0(rank) + b;
        const int4* srcs[WS];
#pragma unroll
        for (int r = 0; r < WS; ++r)
            srcs[r] = r == rank ? (const int4*)(x + (size_t)row * n)
                                : my_base + ((size_t)parity * WS + r) * (size_t)slot_stride16 +
                                      (size_t)b * n16;
        for (int k = (int)tid; k < n16; k += (int)THR)
            ((int4*)rowbuf)[k] = fq_fold_word8<WS>(srcs, (size_t)k);
        for (uint32_t i = nkb + tid; i < (uint32_t)(sc16 * 4); i += THR) sbuf[i] = 0.0f;
        __syncthreads();
        uint16_t* const rr = res + (size_t)row * r_ld;
        sandwich_iq8r_row_lds<WF32, THR>(
            rowbuf, rr, w, wp, nullptr, cbuf, sbuf, 0, n, nkb, eps, post_eps, wadd, lds);
        __syncthreads();

        int4* const qr4 = (int4*)(q + (size_t)row * q_ld);
        float* const sr = s + (size_t)row * s_ld;
        for (int k = (int)tid; k < c16; k += (int)THR) {
            const int4 cv = ((const int4*)cbuf)[k];
            qr4[k] = cv;
#pragma unroll
            for (int p = 0; p < NPEERS; ++p)
                peers.scratch[p][my_slot + offB + (size_t)b * rowB + k] = cv;
        }
        for (int k = (int)tid; k < sc16; k += (int)THR) {
            const int4 sv = ((const int4*)sbuf)[k];
#pragma unroll
            for (int p = 0; p < NPEERS; ++p)
                peers.scratch[p][my_slot + offB + (size_t)b * rowB + c16 + k] = sv;
        }
        for (uint32_t i = tid; i < nkb; i += THR) sr[i] = sbuf[i];
        if (gres) {
            for (int k = (int)tid; k < n16; k += (int)THR) {
                const int4 rv = ((const int4*)rr)[k];
#pragma unroll
                for (int p = 0; p < NPEERS; ++p)
                    peers.scratch[p][my_slot + offB + (size_t)b * rowB + c16 + sc16 + k] = rv;
            }
        }
    }

    r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * sq, drain, acq, pub);
    r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)gridDim.x, tid);

    for (int p = 0; p < NPEERS; ++p) {
        const int d = peers.rank[p];
        if (b >= R4D_PHSP_NR(d)) continue;
        const int row = R4D_PHSP_R0(d) + b;
        const int4* srcB = my_base + ((size_t)parity * WS + d) * (size_t)slot_stride16 + offB +
                           (size_t)b * rowB;
        int4* const qr4 = (int4*)(q + (size_t)row * q_ld);
        for (int k = (int)tid; k < c16; k += (int)THR) qr4[k] = srcB[k];
        const float* const sc_src = (const float*)(srcB + c16);
        float* const sr = s + (size_t)row * s_ld;
        for (uint32_t i = tid; i < nkb; i += THR) sr[i] = sc_src[i];
        if (gres) {
            int4* const rr4 = (int4*)(res + (size_t)row * r_ld);
            const int4* const r_src = srcB + c16 + sc16;
            for (int k = (int)tid; k < n16; k += (int)THR) rr4[k] = r_src[k];
        }
    }
#undef R4D_PHSP_R0
#undef R4D_PHSP_NR
}

#define R4D_ARPHSP_PARAMS const uint16_t* __restrict__ x, uint16_t* __restrict__ res,              \
    const void* __restrict__ w, const void* __restrict__ wp, uint32_t gres,                        \
    uint8_t* __restrict__ q, float* __restrict__ s, R4DArWidePeers<int4, WS - 1> peers,            \
    const int4* __restrict__ my_base, unsigned int* __restrict__ my_flags,                         \
    unsigned int* __restrict__ seq_ctrs, int M, uint32_t n, uint32_t nkb, float eps,               \
    float post_eps, float wadd, uint32_t r_ld, uint32_t q_ld, uint32_t s_ld, int slot_stride16,    \
    int rank, int drain, int acq, int pub, long long* gate, unsigned int* gate_ctr
#define R4D_ARPHSP_ARGS x, res, w, wp, gres, q, s, peers, my_base, my_flags, seq_ctrs, M, n, nkb,  \
    eps, post_eps, wadd, r_ld, q_ld, s_ld, slot_stride16, rank, drain, acq, pub, gate, gate_ctr
template <bool WF32, uint32_t THR, int WS>
__global__ __launch_bounds__(THR) void ar_rmsnorm_post_had_quant_i8g_sp_kernel(R4D_ARPHSP_PARAMS) {
    ar_rmsnorm_post_had_quant_i8g_sp_body<WF32, THR, WS>(R4D_ARPHSP_ARGS);
}
template <bool WF32, uint32_t THR, int WS>
__global__ __launch_bounds__(THR) void r4dchain_ar_rmsnorm_post_had_quant_i8g_sp(R4D_ARPHSP_PARAMS) {
    r4d_chain_wait();
    ar_rmsnorm_post_had_quant_i8g_sp_body<WF32, THR, WS>(R4D_ARPHSP_ARGS);
    r4d_chain_done();
}
#undef R4D_ARPHSP_ARGS
#undef R4D_ARPHSP_PARAMS

}  // namespace

// `w` is the norm gain, f32 when `w_f32` and bf16 otherwise (see r4d_model_bf16's rmsnorm). `y`
// may be null when nothing reads the bf16 post-norm tensor; every current caller has a reader (the
// fp8a16 matvec at M = 1).
//
// `res`, when given, is the fused_add_rms_norm form: `res += x` in f32, rounded to bf16 and stored,
// and the norm is taken of the stored value, bit-identical to `add` + `rmsnorm`. Pass 0 for the
// plain form. It may alias `y`; see the note at the top of the file.
//
//   x    [M][n]              bf16, `x_ld` elements a row (0 = n)
//   res  [M][n]              bf16, `r_ld` elements a row (0 = n), optional, read and written
//   w    [n]                 f32 or bf16
//   y    [M][n]              bf16, `y_ld` elements a row (0 = n), optional
//   q    [M][n]              E4M3 (rotated int8 when `hi8`), `q_ld` bytes a row (0 = n), rounded
//                            up to 4
//   s    [M][ceil(n/128)]    f32,  `s_ld` elements a row (0 = ceil(n/128))
//
// `hi8` additionally requires n % 128 == 0, as gated_quant_fp8_launch's `rot`. `wide` (with
// `hi8`) is IQ8R's group: one scale per 256 columns, n % 256 == 0, `s` [M][n/256]. `chain` (with
// `hi8`) takes the chained form at decode heights, where the row resolved with it.
static int rmsnorm_quant_launch(long x, long res, long w, long y, long q, long s, int M, int n,
                                float eps, float wadd, int w_f32, int x_ld, int r_ld, int y_ld,
                                int q_ld, int s_ld, long stream, bool hi8, bool wide = false,
                                bool chain = false) {
    if (!x || !w || !q || !s) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (n % 4) return -3;              // a lane owns four columns; see the kernel
    if (hi8 && (n % (int)kGroup)) return -6;
    if (wide && (!hi8 || n % (2 * (int)kGroup))) return -6;
    if (!x_ld) x_ld = n;
    if (!r_ld) r_ld = n;
    if (!y_ld) y_ld = n;
    if (!q_ld) q_ld = n;
    const int grp = wide ? 2 * (int)kGroup : (int)kGroup;
    const int nkb = (n + grp - 1) / grp;
    if (!s_ld) s_ld = nkb;

    const bool ch = chain && hi8 && M <= 64;
    const bool direct_ok = hi8 && (n >= 256) && (n <= 4096) && ((n % 256) == 0) &&
        (((uintptr_t)x & 15u) == 0u) && ((x_ld & 7) == 0) &&
        (!res || ((((uintptr_t)res & 15u) == 0u) && ((r_ld & 7) == 0)));
    if (direct_ok) {
        const uint32_t nw_row = (uint32_t)(n >> 8);
        const uint32_t d_thr = nw_row * kWave;
        const uint32_t gx = ch ? (uint32_t)M : r4d_cliff_rows((uint32_t)M, 1u, nw_row);
        const size_t shmem = (size_t)n * sizeof(uint16_t);
#define R4D_RQD_K(K_)                                                                           \
    (void)R4D_EMIT((RadStream)(uintptr_t)stream, (K_), dim3(gx), dim3(d_thr), shmem,            \
                   (const uint16_t*)x, (uint16_t*)res, (const void*)w,                          \
                   (uint16_t*)y, (uint8_t*)q, (float*)s, (uint32_t)M, (uint32_t)n, eps,         \
                   wadd, (uint32_t)x_ld, (uint32_t)r_ld, (uint32_t)y_ld, (uint32_t)q_ld,        \
                   (uint32_t)s_ld)
#define R4D_RQD_C(wf, rs, SUB)                                                                  \
    do { if (ch) R4D_RQD_K((r4dchain_rmsnorm_quant_direct<wf, rs, SUB>));                       \
         else R4D_RQD_K((rmsnorm_quant_direct_kernel<wf, rs, SUB>)); } while (0)
#define R4D_RQD(wf, rs)                                                                         \
    do { if (wide) R4D_RQD_C(wf, rs, 2u); else R4D_RQD_C(wf, rs, 1u); } while (0)
        if (w_f32) { if (res) R4D_RQD(true, true);  else R4D_RQD(true, false); }
        else       { if (res) R4D_RQD(false, true); else R4D_RQD(false, false); }
#undef R4D_RQD
#undef R4D_RQD_C
#undef R4D_RQD_K
        return hipGetLastError() == hipSuccess ? 0 : -4;
    }

    // One workgroup per row, so a decode batch is 8-72 workgroups and the kernel is latency bound;
    // the workgroup width is the parallelism knob (crossover table in r4d_act_threads). The sum of
    // squares is folded in kR4dSumLanes' partition at every width, as rmsnorm_bf16 folds it.
    const int thr = r4d_act_threads(M, n);
    const uint32_t gx = ch ? (uint32_t)M
                           : r4d_cliff_rows((uint32_t)M, 1u, (uint32_t)(thr / (int)kWave));
#define R4D_RQ_K(K_)                                                                            \
    (void)R4D_EMIT((RadStream)(uintptr_t)stream, (K_), dim3(gx), dim3((uint32_t)thr), 0,        \
                   (const uint16_t*)x, (uint16_t*)res, (const void*)w,                          \
                   (uint16_t*)y, (uint8_t*)q, (float*)s, (uint32_t)M, (uint32_t)n,              \
                   (uint32_t)nkb, eps, wadd, (uint32_t)x_ld, (uint32_t)r_ld, (uint32_t)y_ld,    \
                   (uint32_t)q_ld, (uint32_t)s_ld)
#define R4D_RQ_H(wf, rs, T, H, SUB) R4D_RQ_K((rmsnorm_quant_fp8_kernel<wf, rs, T, H, SUB>))
/* The rotated int8 forms, plain or chained. */
#define R4D_RQ_C(wf, rs, T, SUB)                                                                \
    do { if (ch) R4D_RQ_K((r4dchain_rmsnorm_quant<wf, rs, T, true, SUB>));                      \
         else R4D_RQ_H(wf, rs, T, true, SUB); } while (0)
#define R4D_RQ_T(wf, rs, T)                                                                     \
    do { if (wide) R4D_RQ_C(wf, rs, T, 2u);                                                    \
         else if (hi8) R4D_RQ_C(wf, rs, T, 1u); else R4D_RQ_H(wf, rs, T, false, 1u); } while (0)
#define R4D_RQ(wf, rs)                                                                          \
    do { if (thr == 1024)     R4D_RQ_T(wf, rs, 1024);                                           \
         else if (thr == 512) R4D_RQ_T(wf, rs, 512);                                            \
         else                 R4D_RQ_T(wf, rs, 256); } while (0)
    if (w_f32) { if (res) R4D_RQ(true, true);  else R4D_RQ(true, false); }
    else       { if (res) R4D_RQ(false, true); else R4D_RQ(false, false); }
#undef R4D_RQ
#undef R4D_RQ_T
#undef R4D_RQ_C
#undef R4D_RQ_H
#undef R4D_RQ_K
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// `mode` is 0 for silu (down_proj's input) and 1 for sigmoid (a gated attention o_proj's), as in
// r4d_gated_had_quant_i8.
//
//   gu [M][2n]             bf16, gate first then up, `gu_ld` elements a row (0 = 2n)
//   y  [M][n]              bf16, `y_ld` elements a row (0 = n), optional
//   q  [M][n]              E4M3 (int8 when `i8`), `q_ld` bytes a row (0 = n), rounded up to 4
//   s  [M][ceil(n/128)]    f32,  `s_ld` elements a row (0 = ceil(n/128))
//
// `rot` additionally requires n % 128 == 0: a ragged last group is fine unrotated (zero-padded,
// masked by the GEMM) but a butterfly mixing real values with padding has no matching weight block.
// `rot` with `i8` is had_quant_act_i8g's form (gated_had_quant_i8g), for a rotated int8 down
// projection; `rot` alone pairs with a rotated four-bit expert, which reads E4M3.
// `wide` (with `rot` and `i8`): IQ8R's group, one scale per 256 columns, n % 256 == 0. `chain`
// (with `rot`) takes the chained form at decode heights: to 64 rows at IQ8R's group, to 1024 at
// the 128 group, whose rows are a routed layer's (token, expert) slots.
static int gated_quant_fp8_launch(long gu, long y, long q, long s, int M, int n, int mode,
                                  int gu_ld, int y_ld, int q_ld, int s_ld, RadStream stream,
                                  bool rot, bool i8 = false, bool wide = false,
                                  bool chain = false, float gcap = 0.0f, float ucap = 0.0f,
                                  bool g32 = false, bool ue8m0 = false) {
    int emit_rc = RAD_OK;
    if (!gu || !q || !s) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (n % 4) return -3;
    if (mode != 0 && mode != 1 && mode != 3 && mode != 4) return -5;
    if (rot && (n % (int)kGroup)) return -6;
    if (wide && (!rot || !i8 || n % (2 * (int)kGroup))) return -6;
    if (g32 && (rot || i8 || wide)) return -6;
    if (ue8m0 && !g32) return -6;
    if (!gu_ld) gu_ld = 2 * n;
    if (!y_ld) y_ld = n;
    if (!q_ld) q_ld = n;
    const int grp = g32 ? 32 : (wide ? 2 * (int)kGroup : (int)kGroup);
    const int nkb = (n + grp - 1) / grp;
    if (!s_ld) s_ld = nkb;
    // One wave per group, capped at r4d_act_threads' width. A g32 row takes one wave per 128 columns
    // (four groups) and a block of its own, since gated_quant_fp8_g32_body has no multi-row form.
    // Otherwise, when nkb == 1 (e.g. TP4 narrow FFN slices with n == 128), pack up to 8 rows into
    // one workgroup so decode and prefill do not flood the WGP dispatcher with 1-wave (32-thread)
    // workgroups. Numerics are wave-local.
    const int act_waves = r4d_act_threads(M, n) / (int)kWave;
    int thr;
    uint32_t gx = (uint32_t)M;
    if (g32) {
        thr = std::max(1, std::min((nkb + 3) / 4, act_waves)) * (int)kWave;
    } else {
        thr = std::min(nkb, act_waves) * (int)kWave;
        if (nkb == 1 && M > 1) {
            const int rpb = M <= 4 ? M : 8;
            thr = rpb * (int)kWave;
            gx  = (uint32_t)((M + rpb - 1) / rpb);
        } else if (nkb == 2 && M >= 256) {
            /* Pack 4 rows per 8-wave workgroup for large prefill batches (e.g. QFN TP4 n=256). */
            const int rpb = 4;
            thr = rpb * 2 * (int)kWave;
            gx  = (uint32_t)((M + rpb - 1) / rpb);
        }
    }
    const bool ch = chain && M <= (wide ? 64 : 64 * 16);
#define R4D_GQ_K(K_)                                                                            \
    emit_rc = R4D_EMIT(stream, K_, dim3(gx), dim3(thr),                                         \
                       0, (const uint16_t*)gu, (uint16_t*)y, (uint8_t*)q,                      \
                       (float*)s, (uint32_t)M, (uint32_t)n, (uint32_t)nkb, (uint32_t)gu_ld,     \
                       (uint32_t)y_ld, (uint32_t)q_ld, (uint32_t)s_ld, gcap, ucap)
#define R4D_GQ32(a, UE_)                                                                        \
    do { if (ch) R4D_GQ_K((r4dchain_gated_quant_g32<a, UE_>));                                  \
         else R4D_GQ_K((gated_quant_fp8_g32_kernel<a, UE_>)); } while (0)
#define R4D_GQ_C(a, R, I, SUB)                                                                  \
    do { if (ch) R4D_GQ_K((r4dchain_gated_quant<a, R, I, SUB>));                                \
         else R4D_GQ_K((gated_quant_fp8_kernel<a, R, I, SUB>)); } while (0)
#define R4D_GQ(a)                                                                               \
    do { if (g32) { if (ue8m0) R4D_GQ32(a, true); else R4D_GQ32(a, false); }                    \
         else if (wide) R4D_GQ_C(a, true, true, 2u);                                            \
         else if (rot && i8) R4D_GQ_C(a, true, true, 1u);                                       \
         else if (rot) R4D_GQ_C(a, true, false, 1u);                                            \
         else if (i8) R4D_GQ_C(a, false, true, 1u);                                             \
         else R4D_GQ_C(a, false, false, 1u); } while (0)
    if (mode == 0)      R4D_GQ(0);
    else if (mode == 1) R4D_GQ(1);
    else if (mode == 3) R4D_GQ(3);
    else                R4D_GQ(4);
#undef R4D_GQ
#undef R4D_GQ_C
#undef R4D_GQ32
#undef R4D_GQ_K
    if (emit_rc != RAD_OK) return -4;
    return (hipGetLastError() != hipSuccess) ? -4 : 0;
}

// act . x with the gate and x in separate buffers; see the kernel for why a row is a (token, head)
// pair and why the activation is rounded to bf16 before the product. `mode` as in
// gated_quant_fp8_launch.
//
//   g  [M][.]              bf16, `g_ld` elements a row; the gate starts at element 0 of the row,
//                          so a caller with a [q|gate] projection passes g already offset
//   x  [M][n]              bf16, `x_ld` elements a row (0 = n)
//   y  [M][n]              bf16, `y_ld` elements a row (0 = n), optional
//   q  [M][n]              E4M3 (int8 when `i8`), `q_ld` bytes a row (0 = n), rounded up to 4
//   s  [M][ceil(n/128)]    f32,  `s_ld` elements a row (0 = ceil(n/128))
// `wide` (with `rot`): IQ8R's group, one scale per 256 columns of a row, n % 256 == 0. `chain`
// (with `rot`) takes the chained form at decode heights.
static int gate_quant_fp8_emit(long g, long x, long y, long q, long s, int M, int n, int mode,
                               int g_ld, int x_ld, int y_ld, int q_ld, int s_ld,
                               RadStream stream, bool i8 = false, bool rot = false,
                               bool wide = false, bool chain = false, int x_grp_cols = 0,
                               size_t x_grp_stride = 0) {
    int emit_rc = RAD_OK;
    if (!g || !x || !q || !s) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (n % 4) return -3;
    if (rot && (!i8 || n % (int)kGroup)) return -3;
    if (wide && (!rot || n % (2 * (int)kGroup))) return -3;
    if (mode < 0 || mode > 2) return -5;
    if (!g_ld) g_ld = n;
    if (!x_ld) x_ld = x_grp_stride ? x_grp_cols : n;
    if (!y_ld) y_ld = n;
    if (!q_ld) q_ld = n;
    const int grp = wide ? 2 * (int)kGroup : (int)kGroup;
    const int nkb = (n + grp - 1) / grp;
    if (!s_ld) s_ld = nkb;
    // A wave a group, capped at r4d_act_threads' width, as gated_quant_fp8 above.
    const int thr = std::min(nkb, r4d_act_threads(M, n) / (int)kWave) * (int)kWave;
    /* A row is a (token, head) pair: decode heights are 64 tokens of up to 32 heads. */
    const bool ch = chain && rot && M <= 64 * 32;
#define R4D_GTQ_K(K_)                                                                           \
    R4D_EMIT(stream, K_, dim3((uint32_t)M), dim3(thr), 0, (const uint16_t*)g,                    \
             (const uint16_t*)x, (uint16_t*)y, (uint8_t*)q, (float*)s, (uint32_t)n,             \
             (uint32_t)nkb, (uint32_t)g_ld, (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)q_ld,     \
             (uint32_t)s_ld, (uint32_t)(x_grp_stride ? x_grp_cols : n), x_grp_stride)
/* The rotated int8 forms (128, or IQ8R's 256), plain or chained; else the E4M3 or plain int8 one. */
#define R4D_GTQ_I(a, I)                                                                         \
    emit_rc = wide ? (ch ? R4D_GTQ_K((r4dchain_gate_quant<a, true, true, 2u>))                  \
                         : R4D_GTQ_K((gate_quant_fp8_kernel<a, true, true, 2u>)))               \
            : rot  ? (ch ? R4D_GTQ_K((r4dchain_gate_quant<a, true, true>))                      \
                         : R4D_GTQ_K((gate_quant_fp8_kernel<a, true, true>)))                   \
                   : R4D_GTQ_K((gate_quant_fp8_kernel<a, I>))
#define R4D_GTQ(a) do { if (i8) R4D_GTQ_I(a, true); else R4D_GTQ_I(a, false); } while (0)
    if (mode == 0) R4D_GTQ(0);
    else if (mode == 1) R4D_GTQ(1);
    else R4D_GTQ(2);
#undef R4D_GTQ
#undef R4D_GTQ_I
#undef R4D_GTQ_K
    if (emit_rc != RAD_OK) return -4;
    return (hipGetLastError() != hipSuccess) ? -4 : 0;
}

// The fused all-reduce. The IPC arguments are r4d_ar_oneshot_2rank_exact's (double-buffered
// scratch, per-block flags, device-resident sequence counters); the rest are rmsnorm_quant_launch's,
// except:
//
//   * `x` has no pitch: it is also the all-reduce message, pushed as a range of 16B words, and a
//     pitch would make the ranks disagree about a block's bytes.
//   * `nblocks` is clamped to M, since a block owns whole rows.
//
// `res` behaves as in rmsnorm_quant_launch. Returns 0, or a negative code for an unserved shape.
extern "C" int r4d_ar_rmsnorm_quant_fp8_chunk_elems(void) { return ARQ_CE; }

// `hi8` is the rotated int8 form (ar_rmsnorm_had_quant_i8g): `q` is int8, n % 128 == 0, and there
// is no post-norm. `wide` (with `hi8`) is IQ8R's group: one scale per 256 columns, n % 256 == 0,
// `s` [M][n/256]. `chain` takes the chained form (r4d_chain.h), which the rotated int8 form and the
// bf16 form (`qz` false) have at the decode width of 1024 threads; any other launch stays plain.
static int ar_rmsnorm_quant_launch(long peer_scratch, long my_scratch, long peer_flags,
                                   long my_flags, long seq_ctrs, long slot_stride16,
                                   long x, long res, long w, long y, long q, long s,
                                   int M, int n, float eps, float wadd, int w_f32,
                                   int r_ld, int y_ld, int q_ld, int s_ld, long stream,
                                   int nblocks, int nthreads, int drain, int acq, int wire,
                                   long loc_pack, long loc_scale_off, long wp, bool hi8,
                                   long stage, bool wide = false, bool chain = false,
                                   bool qz = true, long gate = 0, long gate_ctr = 0,
                                   int coded = 0) {
    if (!x || !w || (qz ? (!q || !s) : !y)) return -1;
    if (gate && !gate_ctr) return -1;
    if (!qz && (wire != 0 || wp || hi8)) return -13;   // the bf16 form: exact wire, no post-norm
    if (wp && !res) return -10;                  // a post-norm needs the stream
    if (hi8 && wp) return -11;
    if (hi8 && (n % (int)kGroup)) return -12;
    if (wide && (!hi8 || n % (2 * (int)kGroup))) return -12;
    if (!peer_scratch || !my_scratch || !peer_flags || !my_flags || !seq_ctrs) return -1;
    if (M <= 0 || n <= 0) return -2;
    // n % 8: n bf16 is a whole number of 16B words (see the push), which also gives every lane its
    // four columns (see norm_quant_row).
    if (n % 8) return -5;
    if (wire != 0 && wire != 6) return -7;
    // A group may not straddle a row, or the ranks would disagree about a block's bytes; a row's
    // last chunk may be partial (its missing groups go out as zeros).
    if (wire == 6 && (n % ARQ_GROUP)) return -8;
    if (wire == 6 && (!loc_pack || loc_scale_off <= 0)) return -9;
    if (!r_ld) r_ld = n;
    if (!y_ld) y_ld = n;
    if (!q_ld) q_ld = n;
    const int grp = wide ? 2 * (int)kGroup : (int)kGroup;
    const int nkb = (n + grp - 1) / grp;
    if (!s_ld) s_ld = nkb;

    int nb = nblocks < 1 ? 1 : nblocks;
    if (nb > M) nb = M;
    const int nbw = r4d_ar_max_blocks();       // the counter capacity; see r4d_ar_seq.h
    if (nb > nbw) nb = nbw;

    // Fast P2P two-rank exact rotated int8 paths: row-staged lossless coded prefill (1024 threads,
    // multi-row batched fold) and register-preloaded decode/verify (128 or 256 threads). Coded
    // takes precedence when requested.
    FqArKargs K;
    std::memset(&K, 0, sizeof(K));
    K.x             = (uint16_t*)x;
    K.res           = (uint16_t*)res;
    K.w             = (const void*)w;
    K.wp            = (const void*)wp;
    K.y             = (uint16_t*)y;
    K.q             = (uint8_t*)q;
    K.s             = (float*)s;
    K.peer_base     = (int4*)peer_scratch;
    K.my_base       = (const int4*)my_scratch;
    K.peer_flags    = (unsigned int*)peer_flags;
    K.my_flags      = (unsigned int*)my_flags;
    K.seq_ctrs      = (unsigned int*)seq_ctrs;
    K.loc_pack      = (char*)loc_pack;
    K.gate          = (long long*)gate;
    K.gate_ctr      = (unsigned int*)gate_ctr;
    K.loc_scale_off = (long)loc_scale_off;
    K.stage         = stage;
    K.M             = M;
    K.n             = (uint32_t)n;
    K.nkb           = (uint32_t)nkb;
    K.eps           = eps;
    K.wadd          = wadd;
    K.r_ld          = (uint32_t)r_ld;
    K.y_ld          = (uint32_t)y_ld;
    K.q_ld          = (uint32_t)q_ld;
    K.s_ld          = (uint32_t)s_ld;
    K.slot_stride16 = (int)slot_stride16;
    K.drain         = drain;
    K.acq           = acq;
    K.nbw           = (unsigned int)nbw;
    K.w_f32         = w_f32;

    const int wpr = n >> 3;
    const long n16 = (long)M * wpr;
    if (wire == 0 && !stage && !wp && (hi8 || !qz) && (((uintptr_t)x & 15u) == 0u)) {
        if (hi8 && qz && coded && (!nthreads || nthreads == 1024) && (wpr % 32 == 0) &&
            r4d_arc2_bytes(n16) <= (size_t)slot_stride16 * 16u) {
            const int stg = (!chain && drain != 4 && nb > 8 && n16 >= 262144L &&
                             nb * 16 <= nbw && M >= nb * 16) ? 16
                          : (!chain && drain != 4 && nb > 8 && n16 >= 131072L &&
                             nb * 8 <= nbw && M >= nb * 8) ? 8
                          : (!chain && drain != 4 && n16 >= 65536L &&
                             nb * 4 <= nbw && M >= nb * 4) ? 4
                                                           : 1;
            const int max_stage_rows = (M + nb * stg - 1) / (nb * stg);
            int emit_rc = RAD_OK;
            if (!nthreads && n <= 4096) {
                const uint32_t nw_row = (uint32_t)(n >> 8);
                uint32_t rpar_c = (32u / nw_row) < 8u ? (32u / nw_row) : 8u;
                if (max_stage_rows > 0 && (uint32_t)max_stage_rows < rpar_c)
                    rpar_c = (uint32_t)max_stage_rows;
                if (rpar_c < 1u) rpar_c = 1u;
                const uint32_t cd_thr = rpar_c * nw_row * kWave;
                const size_t shmem = (size_t)rpar_c * (size_t)n * sizeof(uint16_t);
#define R4D_ARQCD_K(rs, SUB, S_, CH_)                                                            \
    emit_rc = R4D_EMIT((RadStream)(uintptr_t)stream,                                             \
                       (ar_rmsnorm_quant_coded_direct_kernel<rs, SUB, S_, CH_>),                 \
                       dim3((uint32_t)nb), dim3(cd_thr), shmem, K)
#define R4D_ARQCD_S(rs, SUB)                                                                     \
    do { if (stg == 16) R4D_ARQCD_K(rs, SUB, 16, R4dUnchained);                                  \
         else if (stg == 8) R4D_ARQCD_K(rs, SUB, 8, R4dUnchained);                               \
         else if (stg == 4) R4D_ARQCD_K(rs, SUB, 4, R4dUnchained);                               \
         else if (chain) R4D_ARQCD_K(rs, SUB, 1, r4dchain);                                      \
         else R4D_ARQCD_K(rs, SUB, 1, R4dUnchained); } while (0)
#define R4D_ARQCD(rs)                                                                            \
    do { if (wide) R4D_ARQCD_S(rs, 2u); else R4D_ARQCD_S(rs, 1u); } while (0)
                if (res) R4D_ARQCD(true);
                else     R4D_ARQCD(false);
#undef R4D_ARQCD
#undef R4D_ARQCD_S
#undef R4D_ARQCD_K
                if (emit_rc != RAD_OK) return -4;
                return hipGetLastError() == hipSuccess ? 0 : -4;
            }
            constexpr size_t kCodedMaxDynLds = 49152u;
            int batch_rows = (int)(kCodedMaxDynLds / ((size_t)n * sizeof(uint16_t)));
            if (batch_rows > max_stage_rows) batch_rows = max_stage_rows;
            K.batch_rows = batch_rows;
            const size_t shmem = (size_t)batch_rows * (size_t)n * sizeof(uint16_t);
#define R4D_ARQC_K(wf, rs, SUB, S_, CH_)                                                         \
    emit_rc = R4D_EMIT((RadStream)(uintptr_t)stream,                                             \
                       (ar_rmsnorm_quant_coded_staged_kernel<wf, rs, 1024, SUB, S_, CH_>),       \
                       dim3((uint32_t)nb), dim3(1024), shmem, K)
#define R4D_ARQC_S(wf, rs, SUB)                                                                  \
    do { if (stg == 16) R4D_ARQC_K(wf, rs, SUB, 16, R4dUnchained);                               \
         else if (stg == 8) R4D_ARQC_K(wf, rs, SUB, 8, R4dUnchained);                            \
         else if (stg == 4) R4D_ARQC_K(wf, rs, SUB, 4, R4dUnchained);                            \
         else if (chain) R4D_ARQC_K(wf, rs, SUB, 1, r4dchain);                                   \
         else R4D_ARQC_K(wf, rs, SUB, 1, R4dUnchained); } while (0)
#define R4D_ARQC(wf, rs)                                                                         \
    do { if (wide) R4D_ARQC_S(wf, rs, 2u); else R4D_ARQC_S(wf, rs, 1u); } while (0)
            if (w_f32) { if (res) R4D_ARQC(true, true);  else R4D_ARQC(true, false); }
            else       { if (res) R4D_ARQC(false, true); else R4D_ARQC(false, false); }
#undef R4D_ARQC
#undef R4D_ARQC_S
#undef R4D_ARQC_K
            if (emit_rc != RAD_OK) return -4;
            return hipGetLastError() == hipSuccess ? 0 : -4;
        }
        const int max_rpb = (M + nb - 1) / nb;
        const bool res_vec_ok = !res || (((r_ld & 7) == 0) && (((uintptr_t)res & 15u) == 0u));
        if (!nthreads && n >= 512 && n <= 4096 && (wpr % 32 == 0) && res_vec_ok) {
            const int nw_row = n >> 8;
            int rpar_d = (nw_row > 12) ? 1
                       : (nw_row >= 8) ? (max_rpb >= 2 ? 2 : 1)
                                       : ((16 / nw_row) < 4 ? (16 / nw_row) : 4);
            if (rpar_d > max_rpb) rpar_d = max_rpb;
            if (rpar_d < 1) rpar_d = 1;
            const int wpt_d = (max_rpb + rpar_d - 1) / rpar_d;
            if (wpt_d <= 4) {
                const uint32_t rd_thr = (uint32_t)(rpar_d * nw_row) * kWave;
                const size_t shmem = (size_t)rpar_d * (size_t)n * sizeof(uint16_t);
                int emit_rc = RAD_OK;
#define R4D_ARQRD_K(rs, SUB, WPT_, QZ_, CH_)                                                     \
    emit_rc = R4D_EMIT((RadStream)(uintptr_t)stream,                                             \
                       (ar_rmsnorm_quant_reg_direct_kernel<rs, SUB, WPT_, QZ_, CH_>),            \
                       dim3((uint32_t)nb), dim3(rd_thr), shmem, K)
#define R4D_ARQRD_C(rs, SUB, WPT_, QZ_)                                                          \
    do { if (chain) R4D_ARQRD_K(rs, SUB, WPT_, QZ_, r4dchain);                                   \
         else R4D_ARQRD_K(rs, SUB, WPT_, QZ_, R4dUnchained); } while (0)
#define R4D_ARQRD_W(rs, SUB, QZ_)                                                                \
    do { if (wpt_d == 1) R4D_ARQRD_C(rs, SUB, 1, QZ_);                                           \
         else if (wpt_d == 2) R4D_ARQRD_C(rs, SUB, 2, QZ_);                                      \
         else R4D_ARQRD_C(rs, SUB, 4, QZ_); } while (0)
#define R4D_ARQRD(rs)                                                                            \
    do { if (!qz) R4D_ARQRD_W(rs, 1u, false);                                                    \
         else if (wide) R4D_ARQRD_W(rs, 2u, true);                                               \
         else R4D_ARQRD_W(rs, 1u, true); } while (0)
                if (res) R4D_ARQRD(true);
                else     R4D_ARQRD(false);
#undef R4D_ARQRD
#undef R4D_ARQRD_W
#undef R4D_ARQRD_C
#undef R4D_ARQRD_K
                if (emit_rc != RAD_OK) return -4;
                return hipGetLastError() == hipSuccess ? 0 : -4;
            }
        }
        const bool res_ok = !res || (r_ld == n && (((uintptr_t)res & 15u) == 0u));
        if (hi8 && qz && (!nthreads || nthreads == 256) && n <= 1024 && res_ok &&
            (max_rpb * wpr <= 2 * 256)) {
            const bool use128 = (!nthreads && max_rpb == 1 && wpr <= 128 && nkb <= 4);
            const int wpt = use128 ? 1 : ((max_rpb * wpr <= 256) ? 1 : 2);
            int emit_rc = RAD_OK;
#define R4D_ARQR_K(wf, rs, THR_, SUB, WPT_, CH_)                                                 \
    emit_rc = R4D_EMIT((RadStream)(uintptr_t)stream,                                             \
                       (ar_rmsnorm_quant_reg_kernel<wf, rs, THR_, SUB, WPT_, CH_>),              \
                       dim3((uint32_t)nb), dim3(THR_), 0, K)
#define R4D_ARQR_C(wf, rs, THR_, SUB, WPT_)                                                      \
    do { if (chain) R4D_ARQR_K(wf, rs, THR_, SUB, WPT_, r4dchain);                               \
         else R4D_ARQR_K(wf, rs, THR_, SUB, WPT_, R4dUnchained); } while (0)
#define R4D_ARQR_W(wf, rs, SUB)                                                                  \
    do { if (use128) R4D_ARQR_C(wf, rs, 128, SUB, 1);                                            \
         else if (wpt == 1) R4D_ARQR_C(wf, rs, 256, SUB, 1);                                     \
         else R4D_ARQR_C(wf, rs, 256, SUB, 2); } while (0)
#define R4D_ARQR(wf, rs)                                                                         \
    do { if (wide) R4D_ARQR_W(wf, rs, 2u); else R4D_ARQR_W(wf, rs, 1u); } while (0)
            if (w_f32) { if (res) R4D_ARQR(true, true);  else R4D_ARQR(true, false); }
            else       { if (res) R4D_ARQR(false, true); else R4D_ARQR(false, false); }
#undef R4D_ARQR
#undef R4D_ARQR_W
#undef R4D_ARQR_C
#undef R4D_ARQR_K
            if (emit_rc != RAD_OK) return -4;
            return hipGetLastError() == hipSuccess ? 0 : -4;
        }
    }

    // Narrow latent rows (n <= 1024) on the exact rotated path run at 256 threads (matching
    // kR4dSumLanes, avoiding idle waves and global re-reads via the LDS row cache) and chain too.
    const int thr = nthreads ? nthreads
                             : ((hi8 && wire == 0 && !wp && n <= 1024) ? 256
                                                                       : r4d_act_threads(M, n));
    if (thr != 256 && thr != 512 && thr != 1024) return -6;
    const bool pad = wire == 6 && (n % ARQ_CE) != 0;
    const bool ch = chain && (hi8 || !qz) && (thr == 1024 || (hi8 && wire == 0 && thr == 256));
#define R4D_ARQ_HP(wf, rs, T, W, PO, H, PD, SUB, CH, QZ)                                         \
    (void)R4D_EMIT((RadStream)(uintptr_t)stream,                                                 \
                   (ar_rmsnorm_quant_fp8_kernel<wf, rs, T, W, PO, H, PD, SUB, CH, QZ>),          \
                   dim3((uint32_t)nb), dim3(T), 0, K)
#define R4D_ARQ_H(wf, rs, T, W, PO, H, SUB, CH, QZ)                                              \
    do { if (pad) R4D_ARQ_HP(wf, rs, T, W, PO, H, (W == 6), SUB, CH, QZ);                        \
         else R4D_ARQ_HP(wf, rs, T, W, PO, H, false, SUB, CH, QZ); } while (0)
#define R4D_ARQ_P(wf, rs, T, W, PO) R4D_ARQ_H(wf, rs, T, W, PO, false, 1u, R4dUnchained, true)
#define R4D_ARQ_T(wf, rs, T, W, CH)                                                              \
    do { if (wide) R4D_ARQ_H(wf, rs, T, W, false, true, 2u, CH, true);                           \
         else if (hi8) R4D_ARQ_H(wf, rs, T, W, false, true, 1u, CH, true);                       \
         else R4D_ARQ_P(wf, rs, T, W, false); } while (0)
#define R4D_ARQ_W(wf, rs, T, CH)                                                                 \
    do { if (!qz) R4D_ARQ_H(wf, rs, T, 0, false, false, 1u, CH, false);                          \
         else if (wire == 6 && rs && wp) R4D_ARQ_P(wf, rs, T, 6, true);                          \
         else if (wire == 6) R4D_ARQ_T(wf, rs, T, 6, CH);                                        \
         else if (rs && wp) R4D_ARQ_P(wf, rs, T, 0, true);                                       \
         else R4D_ARQ_T(wf, rs, T, 0, CH); } while (0)
#define R4D_ARQ(wf, rs)                                                                          \
    do { if (ch && thr == 1024) R4D_ARQ_W(wf, rs, 1024, r4dchain);                               \
         else if (ch)           R4D_ARQ_W(wf, rs, 256, r4dchain);                                \
         else if (thr == 1024)  R4D_ARQ_W(wf, rs, 1024, R4dUnchained);                           \
         else if (thr == 512)   R4D_ARQ_W(wf, rs, 512, R4dUnchained);                            \
         else                   R4D_ARQ_W(wf, rs, 256, R4dUnchained); } while (0)
    if (w_f32) { if (res) R4D_ARQ(true, true);  else R4D_ARQ(true, false); }
    else       { if (res) R4D_ARQ(false, true); else R4D_ARQ(false, false); }
#undef R4D_ARQ
#undef R4D_ARQ_W
#undef R4D_ARQ_T
#undef R4D_ARQ_P
#undef R4D_ARQ_H
#undef R4D_ARQ_HP
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r4d_ar_rmsnorm_quant_fp8(long peer_scratch, long my_scratch, long peer_flags,
                                        long my_flags, long seq_ctrs, long slot_stride16,
                                        long x, long res, long w, long y, long q, long s,
                                        int M, int n, float eps, float wadd, int w_f32,
                                        int r_ld, int y_ld, int q_ld, int s_ld, long stream,
                                        int nblocks, int nthreads, int drain, int acq, int wire,
                                        long loc_pack, long loc_scale_off, long wp, long stage) {
    return ar_rmsnorm_quant_launch(peer_scratch, my_scratch, peer_flags, my_flags, seq_ctrs,
                                   slot_stride16, x, res, w, y, q, s, M, n, eps, wadd, w_f32,
                                   r_ld, y_ld, q_ld, s_ld, stream, nblocks, nthreads, drain, acq,
                                   wire, loc_pack, loc_scale_off, wp, false, stage);
}

// The same with had_quant_act_i8g's quantiser on the norm's pass (no post-norm). `group` is the
// scale group: 128, or IQ8R's 256. `chain`: the chained form.
extern "C" int r4d_ar_rmsnorm_had_quant_i8g(long peer_scratch, long my_scratch, long peer_flags,
                                            long my_flags, long seq_ctrs, long slot_stride16,
                                            long x, long res, long w, long y, long q, long s,
                                            int M, int n, float eps, float wadd, int w_f32,
                                            int r_ld, int y_ld, int q_ld, int s_ld, long stream,
                                            int nblocks, int nthreads, int drain, int acq,
                                            int wire, long loc_pack, long loc_scale_off,
                                            long stage, int group, int chain, long gate,
                                            long gate_ctr, int coded) {
    if (group != (int)kGroup && group != 2 * (int)kGroup) return -12;
    return ar_rmsnorm_quant_launch(peer_scratch, my_scratch, peer_flags, my_flags, seq_ctrs,
                                   slot_stride16, x, res, w, y, q, s, M, n, eps, wadd, w_f32,
                                   r_ld, y_ld, q_ld, s_ld, stream, nblocks, nthreads, drain, acq,
                                   wire, loc_pack, loc_scale_off, 0, true, stage,
                                   group == 2 * (int)kGroup, chain != 0, true, gate, gate_ctr,
                                   coded);
}

// Two-rank exact all-reduce with MoE gather prologue and RMS norm + width-128 Hadamard + int8
// group quantisation epilogue.
extern "C" int r4d_ar_gather_rmsnorm_had_quant_i8g(
    long peer_scratch, long my_scratch, long peer_flags, long my_flags,
    long seq_ctrs, long slot_stride16,
    long ye, long ew, long sorted_or_inv, long w, long q, long s, long y, long x_out,
    int M, int n, int top_k, float eps, float wadd, int w_f32, int ew_f32, int inv_given,
    int ye_ld, int ew_ld, int y_ld, int x_ld, int q_ld, int s_ld,
    long stream, int nblocks, int nthreads, int drain, int acq,
    long inv_scratch, long ring_scratch, long ring_bytes,
    long stage, int group, int chain, long gate, long gate_ctr, int coded) {
    if (!peer_scratch || !my_scratch || !peer_flags || !my_flags || !seq_ctrs) return -1;
    if (!ye || !ew || !sorted_or_inv || !w || !q || !s) return -1;
    if (gate && !gate_ctr) return -1;
    if (M <= 0 || n <= 0 || top_k < 1 || top_k > 64) return -2;
    if (group != (int)kGroup && group != 2 * (int)kGroup) return -12;
    if (n % group) return -12;
    if (n > 24576) return -6;
    if (!ye_ld) ye_ld = n;
    if (!ew_ld) ew_ld = top_k;
    if (!y_ld) y_ld = n;
    if (!x_ld) x_ld = n;
    if (!q_ld) q_ld = n;
    if ((ye_ld % 8) || (((uintptr_t)ye & 15u) != 0u)) return -5;
    if (x_out && ((x_ld % 8) || (((uintptr_t)x_out & 15u) != 0u))) return -5;
    if (nthreads && nthreads != 256) return -6;

    const int wpr = n >> 3;
    const long n16 = (long)M * wpr;
    if (n16 > slot_stride16) return -7;
    const bool wide = (group == 2 * (int)kGroup);
    const int nkb = n / group;
    if (!s_ld) s_ld = nkb;

    int nb = nblocks < 1 ? 1 : nblocks;
    if (nb > M) nb = M;
    const int nbw = r4d_ar_max_blocks();
    if (nb > nbw) nb = nbw;
    const int max_rpb = (M + nb - 1) / nb;
    const bool k10 = (top_k == 10);

    FqGatherArKargs K;
    std::memset(&K, 0, sizeof(K));
    K.ye            = (const uint16_t*)ye;
    K.ew            = (const void*)ew;
    K.w             = (const void*)w;
    K.q             = (uint8_t*)q;
    K.s             = (float*)s;
    K.y             = (uint16_t*)y;
    K.x_out         = (uint16_t*)x_out;
    K.peer_base     = (int4*)peer_scratch;
    K.my_base       = (const int4*)my_scratch;
    K.peer_flags    = (unsigned int*)peer_flags;
    K.my_flags      = (unsigned int*)my_flags;
    K.seq_ctrs      = (unsigned int*)seq_ctrs;
    K.gate          = (long long*)gate;
    K.gate_ctr      = (unsigned int*)gate_ctr;
    K.stage         = stage;
    K.M             = M;
    K.n             = (uint32_t)n;
    K.top_k         = top_k;
    K.nkb           = (uint32_t)nkb;
    K.eps           = eps;
    K.wadd          = wadd;
    K.w_f32         = w_f32;
    K.inv_given     = inv_given;
    K.ye_ld         = (uint32_t)ye_ld;
    K.ew_ld         = (uint32_t)ew_ld;
    K.y_ld          = (uint32_t)y_ld;
    K.x_ld          = (uint32_t)x_ld;
    K.q_ld          = (uint32_t)q_ld;
    K.s_ld          = (uint32_t)s_ld;
    K.slot_stride16 = (int)slot_stride16;
    K.drain         = drain;
    K.acq           = acq;
    K.nbw           = (unsigned int)nbw;

    // 1. Row-staged lossless coded prefill path.
    if (coded && !stage && (wpr % 32 == 0) &&
        r4d_arc2_bytes(n16) <= (size_t)slot_stride16 * 16u) {
        if (!inv_given) {
            if (!inv_scratch) return -9;
            if (r4d_ar_gather_inv(inv_scratch, sorted_or_inv, (long)M * top_k, stream) != 0)
                return -4;
        }
        const int* inv_ptr = inv_given ? (const int*)sorted_or_inv : (const int*)inv_scratch;
        const bool ch_c = chain && inv_given;
        const int stg = (!ch_c && drain != 4 && n16 >= 262144L &&
                         nb * 16 <= nbw && M >= nb * 16) ? 16
                      : (!ch_c && drain != 4 && nb * 8 <= nbw && M >= nb * 8) ? 8
                      : (!ch_c && drain != 4 && nb * 4 <= nbw && M >= nb * 4) ? 4
                                                                              : 1;
        const int kRingSlots = (stg > 1) ? 2 : 1;
        const int max_stage_rows = (M + nb * stg - 1) / (nb * stg);
        const long slot_words = (long)max_stage_rows * wpr;
        const size_t need_ring = (size_t)nb * (size_t)kRingSlots * (size_t)slot_words * 16u;
        int4* rbuf = (ring_scratch && (((uintptr_t)ring_scratch & 15u) == 0u) &&
                      ring_bytes > 0 && (size_t)ring_bytes >= need_ring)
                         ? (int4*)ring_scratch
                         : nullptr;
        constexpr size_t kGatherS1LdsCap = 16384u;
        const size_t row_bytes = (size_t)n * sizeof(uint16_t);
        const bool fit_lds_lv = (stg == 1) &&
            (max_stage_rows == 1 || (size_t)max_stage_rows * row_bytes <= kGatherS1LdsCap);
        const int lds_rows = fit_lds_lv ? max_stage_rows : 0;
        K.sorted_or_inv   = inv_ptr;
        K.ring_buf        = rbuf;
        K.ring_slot_words = slot_words;
        K.lds_rows        = lds_rows;
        const size_t lds_bytes = (fit_lds_lv ? (size_t)max_stage_rows : 1u) * row_bytes;
        int emit_rc = RAD_OK;
#define R4D_AGQC_K(EF, TK, SUB, S_, CH_)                                                         \
    emit_rc = R4D_EMIT((RadStream)(uintptr_t)stream,                                             \
                       (ar_gather_rmsnorm_quant_coded_staged_kernel<EF, TK, 256, SUB, S_, CH_>), \
                       dim3((uint32_t)nb), dim3(256), lds_bytes, K)
#define R4D_AGQC_S(EF, TK, SUB)                                                                  \
    do { if (stg == 16) R4D_AGQC_K(EF, TK, SUB, 16, R4dUnchained);                               \
         else if (stg == 8) R4D_AGQC_K(EF, TK, SUB, 8, R4dUnchained);                            \
         else if (stg == 4) R4D_AGQC_K(EF, TK, SUB, 4, R4dUnchained);                            \
         else if (ch_c) R4D_AGQC_K(EF, TK, SUB, 1, r4dchain);                                    \
         else R4D_AGQC_K(EF, TK, SUB, 1, R4dUnchained); } while (0)
#define R4D_AGQC_T(EF, TK)                                                                       \
    do { if (wide) R4D_AGQC_S(EF, TK, 2u); else R4D_AGQC_S(EF, TK, 1u); } while (0)
#define R4D_AGQC(EF)                                                                             \
    do { if (k10) R4D_AGQC_T(EF, 10); else R4D_AGQC_T(EF, 0); } while (0)
        if (ew_f32) R4D_AGQC(true);
        else        R4D_AGQC(false);
#undef R4D_AGQC
#undef R4D_AGQC_T
#undef R4D_AGQC_S
#undef R4D_AGQC_K
        if (emit_rc != RAD_OK) return -4;
        return hipGetLastError() == hipSuccess ? 0 : -4;
    }

    // 2A. Direct-in-register decode/verify path (P2P, inv_given, 512 <= n <= 4096, n % 256 == 0).
    if (!stage && !nthreads && inv_given && n >= 512 && n <= 4096 && (wpr % 32 == 0)) {
        const int nw_row = n >> 8;
        int rpar_d = (nw_row > 12) ? 1
                   : (nw_row >= 8) ? (max_rpb >= 2 ? 2 : 1)
                                   : ((16 / nw_row) < 4 ? (16 / nw_row) : 4);
        if (rpar_d > max_rpb) rpar_d = max_rpb;
        if (rpar_d < 1) rpar_d = 1;
        const int wpt_d = (max_rpb + rpar_d - 1) / rpar_d;
        if (wpt_d <= 4) {
            const uint32_t rd_thr = (uint32_t)(rpar_d * nw_row) * kWave;
            const size_t shmem = (size_t)rpar_d * (size_t)n * sizeof(uint16_t);
            K.sorted_or_inv = (const int*)sorted_or_inv;
            int emit_rc = RAD_OK;
#define R4D_AGQRD_K(EF, TK, SUB, WPT_, CH_)                                                      \
    emit_rc = R4D_EMIT((RadStream)(uintptr_t)stream,                                             \
                       (ar_gather_rmsnorm_quant_reg_direct_kernel<EF, TK, SUB, WPT_, CH_>),      \
                       dim3((uint32_t)nb), dim3(rd_thr), shmem, K)
#define R4D_AGQRD_C(EF, TK, SUB, WPT_)                                                           \
    do { if (chain) R4D_AGQRD_K(EF, TK, SUB, WPT_, r4dchain);                                    \
         else R4D_AGQRD_K(EF, TK, SUB, WPT_, R4dUnchained); } while (0)
#define R4D_AGQRD_W(EF, TK, SUB)                                                                 \
    do { if (wpt_d == 1) R4D_AGQRD_C(EF, TK, SUB, 1);                                            \
         else if (wpt_d == 2) R4D_AGQRD_C(EF, TK, SUB, 2);                                       \
         else R4D_AGQRD_C(EF, TK, SUB, 4); } while (0)
#define R4D_AGQRD_T(EF, TK)                                                                      \
    do { if (wide) R4D_AGQRD_W(EF, TK, 2u); else R4D_AGQRD_W(EF, TK, 1u); } while (0)
#define R4D_AGQRD(EF)                                                                            \
    do { if (k10) R4D_AGQRD_T(EF, 10); else R4D_AGQRD_T(EF, 0); } while (0)
            if (ew_f32) R4D_AGQRD(true);
            else        R4D_AGQRD(false);
#undef R4D_AGQRD
#undef R4D_AGQRD_T
#undef R4D_AGQRD_W
#undef R4D_AGQRD_C
#undef R4D_AGQRD_K
            if (emit_rc != RAD_OK) return -4;
            return hipGetLastError() == hipSuccess ? 0 : -4;
        }
    }

    // 2B. Register-preloaded decode/verify fallback (n < 512, non-256-aligned n, or !inv_given).
    if (!stage && n <= 1024 && (max_rpb * wpr <= 2 * 256) && (max_rpb * top_k <= kArGatherLds)) {
        const bool use128 = (!nthreads && max_rpb == 1 && wpr <= 128 && nkb <= 4);
        const int wpt = use128 ? 1 : ((max_rpb * wpr <= 256) ? 1 : 2);
        K.sorted_or_inv = (const int*)sorted_or_inv;
        int emit_rc = RAD_OK;
#define R4D_AGQR_K(EF, TK, THR_, SUB, WPT_, CH_)                                                 \
    emit_rc = R4D_EMIT((RadStream)(uintptr_t)stream,                                             \
                       (ar_gather_rmsnorm_quant_reg_kernel<EF, TK, THR_, SUB, WPT_, CH_>),       \
                       dim3((uint32_t)nb), dim3(THR_), 0, K)
#define R4D_AGQR_C(EF, TK, THR_, SUB, WPT_)                                                      \
    do { if (chain) R4D_AGQR_K(EF, TK, THR_, SUB, WPT_, r4dchain);                               \
         else R4D_AGQR_K(EF, TK, THR_, SUB, WPT_, R4dUnchained); } while (0)
#define R4D_AGQR_W(EF, TK, SUB)                                                                  \
    do { if (use128) R4D_AGQR_C(EF, TK, 128, SUB, 1);                                            \
         else if (wpt == 1) R4D_AGQR_C(EF, TK, 256, SUB, 1);                                     \
         else R4D_AGQR_C(EF, TK, 256, SUB, 2); } while (0)
#define R4D_AGQR_T(EF, TK)                                                                       \
    do { if (wide) R4D_AGQR_W(EF, TK, 2u); else R4D_AGQR_W(EF, TK, 1u); } while (0)
#define R4D_AGQR(EF)                                                                             \
    do { if (k10) R4D_AGQR_T(EF, 10); else R4D_AGQR_T(EF, 0); } while (0)
        if (ew_f32) R4D_AGQR(true);
        else        R4D_AGQR(false);
#undef R4D_AGQR
#undef R4D_AGQR_T
#undef R4D_AGQR_W
#undef R4D_AGQR_C
#undef R4D_AGQR_K
        if (emit_rc != RAD_OK) return -4;
        return hipGetLastError() == hipSuccess ? 0 : -4;
    }

    // 3. Plain / host-mailbox fallback path.
    if (!inv_given) {
        if (!inv_scratch) return -9;
        if (r4d_ar_gather_inv(inv_scratch, sorted_or_inv, (long)M * top_k, stream) != 0)
            return -4;
    }
    const int* inv_ptr = inv_given ? (const int*)sorted_or_inv : (const int*)inv_scratch;
    const bool ch_p = chain && inv_given;
    int4* loc_buf = (ring_scratch && (((uintptr_t)ring_scratch & 15u) == 0u) &&
                     ring_bytes > 0 && (size_t)ring_bytes >= (size_t)n16 * 16u)
                        ? (int4*)ring_scratch
                        : nullptr;
    constexpr size_t kGatherPlainLdsCap = 16384u;
    const size_t row_bytes = (size_t)n * sizeof(uint16_t);
    const bool fit_lds_lv = (max_rpb == 1) || ((size_t)max_rpb * row_bytes <= kGatherPlainLdsCap);
    const int lds_rows = fit_lds_lv ? max_rpb : 0;
    K.sorted_or_inv = inv_ptr;
    K.ring_buf      = loc_buf;
    K.lds_rows      = lds_rows;
    const size_t lds_bytes = (fit_lds_lv ? (size_t)max_rpb : 1u) * row_bytes;
    int emit_rc = RAD_OK;
#define R4D_AGQP_K(EF, TK, SUB, CH_)                                                             \
    emit_rc = R4D_EMIT((RadStream)(uintptr_t)stream,                                             \
                       (ar_gather_rmsnorm_quant_plain_kernel<EF, TK, 256, SUB, CH_>),            \
                       dim3((uint32_t)nb), dim3(256), lds_bytes, K)
#define R4D_AGQP_C(EF, TK, SUB)                                                                  \
    do { if (ch_p) R4D_AGQP_K(EF, TK, SUB, r4dchain);                                            \
         else R4D_AGQP_K(EF, TK, SUB, R4dUnchained); } while (0)
#define R4D_AGQP_T(EF, TK)                                                                       \
    do { if (wide) R4D_AGQP_C(EF, TK, 2u); else R4D_AGQP_C(EF, TK, 1u); } while (0)
#define R4D_AGQP(EF)                                                                             \
    do { if (k10) R4D_AGQP_T(EF, 10); else R4D_AGQP_T(EF, 0); } while (0)
    if (ew_f32) R4D_AGQP(true);
    else        R4D_AGQP(false);
#undef R4D_AGQP
#undef R4D_AGQP_T
#undef R4D_AGQP_C
#undef R4D_AGQP_K
    if (emit_rc != RAD_OK) return -4;
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// Four-rank exact one-shot all-reduce + RMS norm + 128-wide Hadamard + IQ8R (256-group) int8
// quantisation on the wide transport.
extern "C" int r4d_ar_rmsnorm_had_quant_i8g_4rank(
    long peer_scratch0, long peer_scratch1, long peer_scratch2,
    long peer_flags0, long peer_flags1, long peer_flags2,
    long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
    long x, long res, long w, long y, long q, long s,
    int M, int n, float eps, float wadd, int w_f32,
    int r_ld, int y_ld, int q_ld, int s_ld,
    int rank, long stream, int nblocks, int drain, int acq, int pub,
    long gate, long gate_ctr, int group, int chain) {
    constexpr int WS = 4, NPEERS = WS - 1;
    const long ps[NPEERS] = { peer_scratch0, peer_scratch1, peer_scratch2 };
    const long pf[NPEERS] = { peer_flags0, peer_flags1, peer_flags2 };
    if (!x || !w || !q || !s) return -1;
    if (!my_scratch || !my_flags || !seq_ctrs) return -1;
    if (gate && !gate_ctr) return -1;
    if (rank < 0 || rank >= WS) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (group != 2 * (int)kGroup) return -12;
    if (n % group) return -3;
    if ((size_t)n * sizeof(uint16_t) > 56 * 1024) return -6;
    if ((long)M * n / 8 > slot_stride16) return -7;
    if (!r_ld) r_ld = n;
    if (!y_ld) y_ld = n;
    if (!q_ld) q_ld = n;
    const int nkb = n / group;
    if (!s_ld) s_ld = nkb;

    R4DArWidePeers<int4, NPEERS> peers{};
    for (int i = 0; i < NPEERS; ++i) {
        if (!ps[i] || !pf[i]) return -1;
        peers.scratch[i] = (int4*)ps[i];
        peers.flags[i] = (unsigned int*)pf[i];
        peers.rank[i] = i < rank ? i : i + 1;
    }
    int nb = nblocks < 1 ? 1 : nblocks;
    if (nb > M) nb = M;
    if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
    try {
        const long slot_bytes = 2L * WS * slot_stride16 * 16;
        const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
        r4d_ar_check_extent(my_scratch, slot_bytes, "ar_rmsnorm_had_quant_i8g_4rank", "my_scratch");
        r4d_ar_check_extent(my_flags, flag_bytes, "ar_rmsnorm_had_quant_i8g_4rank", "my_flags");
        r4d_ar_check_extent(seq_ctrs, 2L * R4D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                            "ar_rmsnorm_had_quant_i8g_4rank", "seq_ctrs");
        for (int i = 0; i < NPEERS; ++i) {
            r4d_ar_check_extent(ps[i], slot_bytes, "ar_rmsnorm_had_quant_i8g_4rank", "peer scratch");
            r4d_ar_check_extent(pf[i], flag_bytes, "ar_rmsnorm_had_quant_i8g_4rank", "peer flags");
        }
    } catch (...) {
        return -8;
    }

    FqArWideKargs<WS> K;
    std::memset(&K, 0, sizeof(K));
    K.peers         = peers;
    K.x             = (uint16_t*)x;
    K.res           = (uint16_t*)res;
    K.w             = (const void*)w;
    K.y             = (uint16_t*)y;
    K.q             = (uint8_t*)q;
    K.s             = (float*)s;
    K.my_base       = (const int4*)my_scratch;
    K.my_flags      = (unsigned int*)my_flags;
    K.seq_ctrs      = (unsigned int*)seq_ctrs;
    K.gate          = (long long*)gate;
    K.gate_ctr      = (unsigned int*)gate_ctr;
    K.M             = M;
    K.n             = (uint32_t)n;
    K.nkb           = (uint32_t)nkb;
    K.eps           = eps;
    K.wadd          = wadd;
    K.r_ld          = (uint32_t)r_ld;
    K.y_ld          = (uint32_t)y_ld;
    K.q_ld          = (uint32_t)q_ld;
    K.s_ld          = (uint32_t)s_ld;
    K.slot_stride16 = (int)slot_stride16;
    K.rank          = rank;
    K.drain         = drain;
    K.acq           = acq;
    K.pub           = pub;

    const int thr = (n == 2048) ? 256 : r4d_act_threads(M, n);
    const size_t lds_bytes = (size_t)n * sizeof(uint16_t);
#define R4D_ARH4_LAUNCH(WF, RS, T, CH)                                                             \
    R4D_EMIT((hipStream_t)stream, (ar_rmsnorm_had_quant_i8g_wide_kernel<WF, RS, T, 2u, WS, CH>),   \
             dim3((uint32_t)nb), dim3(T), lds_bytes, K)
#define R4D_ARH4_C(WF, RS, T)                                                                      \
    do { if (chain) R4D_ARH4_LAUNCH(WF, RS, T, r4dchain);                                          \
         else       R4D_ARH4_LAUNCH(WF, RS, T, R4dUnchained); } while (0)
#define R4D_ARH4_T(WF, RS)                                                                         \
    do { if (thr == 256)      R4D_ARH4_C(WF, RS, 256);                                             \
         else if (thr == 512) R4D_ARH4_C(WF, RS, 512);                                             \
         else                 R4D_ARH4_C(WF, RS, 1024); } while (0)
    if (w_f32) { if (res) R4D_ARH4_T(true, true);  else R4D_ARH4_T(true, false); }
    else       { if (res) R4D_ARH4_T(false, true); else R4D_ARH4_T(false, false); }
#undef R4D_ARH4_T
#undef R4D_ARH4_C
#undef R4D_ARH4_LAUNCH
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r4d_ar_rmsnorm_post_had_quant_i8g_2rank(
    long peer_scratch, long my_scratch, long peer_flags, long my_flags, long seq_ctrs,
    long slot_stride16, long x, long res, long w, long wp, long y, long q, long s,
    int M, int n, float eps, float post_eps, float wadd, int w_f32,
    int r_ld, int y_ld, int q_ld, int s_ld, long stream,
    int nblocks, int nthreads, int drain, int acq, long stage, int group, int chain) {
    if (!x || !res || !w || !wp || !q || !s) return -1;
    if (!peer_scratch || !my_scratch || !peer_flags || !my_flags || !seq_ctrs) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (group != 2 * (int)kGroup) return -12;
    if (n % group) return -3;
    if ((size_t)n * sizeof(uint16_t) > 56 * 1024) return -6;
    if (!r_ld) r_ld = n;
    if (!y_ld) y_ld = n;
    if (!q_ld) q_ld = n;
    const int nkb = n / group;
    if (!s_ld) s_ld = nkb;
    int nb = nblocks < 1 ? 1 : nblocks;
    if (nb > M) nb = M;
    const int nbw = r4d_ar_max_blocks();
    if (nb > nbw) nb = nbw;
    const int thr = nthreads ? nthreads : r4d_act_threads(M, n);
    if (thr != 256 && thr != 512 && thr != 1024) return -6;
    const bool ch = chain && thr == 1024;
    const size_t lds_bytes = (size_t)n * sizeof(uint16_t);
#define R4D_ARPH2_L(WF, T, CH)                                                                     \
    (void)R4D_EMIT((RadStream)(uintptr_t)stream,                                                   \
                   (ar_rmsnorm_post_had_quant_i8g_2rank_kernel<WF, T, CH>),                        \
                   dim3((uint32_t)nb), dim3(T), lds_bytes,                                         \
                   (uint16_t*)x, (uint16_t*)res, (const void*)w, (const void*)wp,                  \
                   (uint16_t*)y, (uint8_t*)q, (float*)s, (int4*)peer_scratch,                      \
                   (const int4*)my_scratch, (unsigned int*)peer_flags,                             \
                   (unsigned int*)my_flags, (unsigned int*)seq_ctrs, M, (uint32_t)n,               \
                   (uint32_t)nkb, eps, post_eps, wadd, (uint32_t)r_ld, (uint32_t)y_ld,             \
                   (uint32_t)q_ld, (uint32_t)s_ld, (int)slot_stride16, drain, acq,                 \
                   (unsigned)nbw, stage)
#define R4D_ARPH2_T(WF)                                                                            \
    do { if (ch)               R4D_ARPH2_L(WF, 1024, r4dchain);                                    \
         else if (thr == 1024) R4D_ARPH2_L(WF, 1024, R4dUnchained);                                \
         else if (thr == 512)  R4D_ARPH2_L(WF, 512, R4dUnchained);                                 \
         else                  R4D_ARPH2_L(WF, 256, R4dUnchained); } while (0)
    if (w_f32) R4D_ARPH2_T(true);
    else       R4D_ARPH2_T(false);
#undef R4D_ARPH2_T
#undef R4D_ARPH2_L
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r4d_ar_rmsnorm_post_had_quant_i8g_4rank(
    long peer_scratch0, long peer_scratch1, long peer_scratch2,
    long peer_flags0, long peer_flags1, long peer_flags2,
    long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
    long x, long res, long w, long wp, long y, long q, long s,
    int M, int n, float eps, float post_eps, float wadd, int w_f32,
    int r_ld, int y_ld, int q_ld, int s_ld,
    int rank, long stream, int nblocks, int drain, int acq, int pub,
    long gate, long gate_ctr, long tail_ctr, int tail_nbt, int group, int chain, int sp) {
    constexpr int WS = 4, NPEERS = WS - 1;
    const long ps[NPEERS] = { peer_scratch0, peer_scratch1, peer_scratch2 };
    const long pf[NPEERS] = { peer_flags0, peer_flags1, peer_flags2 };
    if (!x || !res || !w || !wp || !q || !s) return -1;
    if (!my_scratch || !my_flags || !seq_ctrs) return -1;
    if (gate && !gate_ctr) return -1;
    if (rank < 0 || rank >= WS) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (group != 2 * (int)kGroup) return -12;
    if (n % group) return -3;
    if ((size_t)n * sizeof(uint16_t) > 56 * 1024) return -6;
    if ((long)M * n / 8 > slot_stride16) return -7;
    if (!r_ld) r_ld = n;
    if (!y_ld) y_ld = n;
    if (!q_ld) q_ld = n;
    const int nkb = n / group;
    if (!s_ld) s_ld = nkb;

    R4DArWidePeers<int4, NPEERS> peers{};
    for (int i = 0; i < NPEERS; ++i) {
        if (!ps[i] || !pf[i]) return -1;
        peers.scratch[i] = (int4*)ps[i];
        peers.flags[i] = (unsigned int*)pf[i];
        peers.rank[i] = i < rank ? i : i + 1;
    }
    int nb = nblocks < 1 ? 1 : nblocks;
    if (nb > M) nb = M;
    if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
    try {
        const long slot_bytes = 2L * WS * slot_stride16 * 16;
        const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
        r4d_ar_check_extent(my_scratch, slot_bytes, "ar_rmsnorm_post_had_quant_i8g_4rank", "my_scratch");
        r4d_ar_check_extent(my_flags, flag_bytes, "ar_rmsnorm_post_had_quant_i8g_4rank", "my_flags");
        r4d_ar_check_extent(seq_ctrs, 2L * R4D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                            "ar_rmsnorm_post_had_quant_i8g_4rank", "seq_ctrs");
        for (int i = 0; i < NPEERS; ++i) {
            r4d_ar_check_extent(ps[i], slot_bytes, "ar_rmsnorm_post_had_quant_i8g_4rank", "peer scratch");
            r4d_ar_check_extent(pf[i], flag_bytes, "ar_rmsnorm_post_had_quant_i8g_4rank", "peer flags");
        }
    } catch (...) {
        return -8;
    }

    const int thr = (n == 2048) ? 256 : r4d_act_threads(M, n);

    // Split form (`sp` 1 or 2): reduce-scatter partials, run sandwich on owned rows, all-gather
    // int8 q + f32 scale (+ residual when sp==2). Requires no bf16 output `y`.
    if (sp > 0 && !y && (thr == 512 || thr == 1024) && q_ld % 16 == 0 &&
        (sp != 2 || r_ld % 8 == 0)) {
        const int nbs = (M + WS - 1) / WS;
        const int n16 = n / 8, c16 = n / 16, sc16 = (nkb * 4 + 15) / 16;
        const long need = (long)nbs * n16 + (long)nbs * (c16 + sc16 + (sp == 2 ? n16 : 0));
        const size_t lds_sp = (size_t)n * (sizeof(uint16_t) + 1) + (size_t)sc16 * 16;
        if (nbs <= R4D_AR_WIDE_MAX_BLOCKS && need <= slot_stride16 && lds_sp <= 56 * 1024) {
            try {
                const long fb = (long)nbs * WS * (long)sizeof(unsigned int);
                r4d_ar_check_extent(my_flags, fb, "ar_rmsnorm_post_had_quant_i8g_4rank", "my_flags");
                for (int i = 0; i < NPEERS; ++i)
                    r4d_ar_check_extent(pf[i], fb, "ar_rmsnorm_post_had_quant_i8g_4rank", "peer flags");
            } catch (...) {
                return -8;
            }
#define R4D_ARPHSP_L(WF, T)                                                                        \
            hipLaunchKernelGGL((chain ? r4dchain_ar_rmsnorm_post_had_quant_i8g_sp<WF, T, WS>       \
                                      : ar_rmsnorm_post_had_quant_i8g_sp_kernel<WF, T, WS>),       \
                               dim3((uint32_t)nbs), dim3(T), lds_sp, (hipStream_t)stream,          \
                               (const uint16_t*)x, (uint16_t*)res, (const void*)w,                 \
                               (const void*)wp, (uint32_t)(sp == 2), (uint8_t*)q, (float*)s,       \
                               peers, (const int4*)my_scratch, (unsigned int*)my_flags,            \
                               (unsigned int*)seq_ctrs, M, (uint32_t)n, (uint32_t)nkb, eps,        \
                               post_eps, wadd, (uint32_t)r_ld, (uint32_t)q_ld, (uint32_t)s_ld,     \
                               (int)slot_stride16, rank, drain, acq, pub, (long long*)gate,        \
                               (unsigned int*)gate_ctr)
            if (w_f32) { if (thr == 1024) R4D_ARPHSP_L(true, 1024); else R4D_ARPHSP_L(true, 512); }
            else       { if (thr == 1024) R4D_ARPHSP_L(false, 1024); else R4D_ARPHSP_L(false, 512); }
#undef R4D_ARPHSP_L
            return hipGetLastError() == hipSuccess ? 0 : -4;
        }
    }

    const size_t lds_bytes = (size_t)n * sizeof(uint16_t);
    // Two-shot tail form (5..32 rows at 1024 threads): halves cross-card bytes vs one-shot.
    if (tail_nbt > 0 && tail_ctr && thr == 1024 && M <= 32 && tail_nbt <= R4D_AR_WIDE_MAX_BLOCKS) {
        try {
            const long fb = (long)tail_nbt * WS * (long)sizeof(unsigned int);
            r4d_ar_check_extent(my_flags, fb, "ar_rmsnorm_post_had_quant_i8g_4rank", "my_flags");
            r4d_ar_check_extent(tail_ctr, 2L * (long)sizeof(unsigned int),
                                "ar_rmsnorm_post_had_quant_i8g_4rank", "tail counters");
            for (int i = 0; i < NPEERS; ++i)
                r4d_ar_check_extent(pf[i], fb, "ar_rmsnorm_post_had_quant_i8g_4rank", "peer flags");
        } catch (...) {
            return -8;
        }
#define R4D_ARPHT_L(WF)                                                                            \
        hipLaunchKernelGGL((chain ? r4dchain_ar_rmsnorm_post_had_quant_i8g_tail<WF, WS>            \
                                  : ar_rmsnorm_post_had_quant_i8g_tail_kernel<WF, WS>),            \
                           dim3((uint32_t)(tail_nbt + M)), dim3(1024), lds_bytes,                  \
                           (hipStream_t)stream, (uint16_t*)x, (uint16_t*)res, (const void*)w,      \
                           (const void*)wp, (uint16_t*)y, (uint8_t*)q, (float*)s, peers,           \
                           (const int4*)my_scratch, (unsigned int*)my_flags,                       \
                           (unsigned int*)seq_ctrs, (unsigned int*)tail_ctr, M, (uint32_t)n,       \
                           (uint32_t)nkb, eps, post_eps, wadd, (uint32_t)r_ld, (uint32_t)y_ld,     \
                           (uint32_t)q_ld, (uint32_t)s_ld, (int)slot_stride16, rank, tail_nbt,     \
                           drain, acq, pub, (long long*)gate, (unsigned int*)gate_ctr)
        if (w_f32) R4D_ARPHT_L(true);
        else       R4D_ARPHT_L(false);
#undef R4D_ARPHT_L
        return hipGetLastError() == hipSuccess ? 0 : -4;
    }

#define R4D_ARPH4_LAUNCH(WF, T, CH)                                                                \
    R4D_EMIT((hipStream_t)stream, (ar_rmsnorm_post_had_quant_i8g_wide_kernel<WF, T, WS, CH>),      \
             dim3((uint32_t)nb), dim3(T), lds_bytes,                                               \
             (uint16_t*)x, (uint16_t*)res, (const void*)w, (const void*)wp, (uint16_t*)y,          \
             (uint8_t*)q, (float*)s, peers, (const int4*)my_scratch, (unsigned int*)my_flags,      \
             (unsigned int*)seq_ctrs, M, (uint32_t)n, (uint32_t)nkb, eps, post_eps, wadd,          \
             (uint32_t)r_ld, (uint32_t)y_ld, (uint32_t)q_ld, (uint32_t)s_ld,                       \
             (int)slot_stride16, rank, drain, acq, pub, (long long*)gate,                          \
             (unsigned int*)gate_ctr)
#define R4D_ARPH4_C(WF, T)                                                                         \
    do { if (chain) R4D_ARPH4_LAUNCH(WF, T, r4dchain);                                             \
         else       R4D_ARPH4_LAUNCH(WF, T, R4dUnchained); } while (0)
#define R4D_ARPH4_T(WF)                                                                            \
    do { if (thr == 256)      R4D_ARPH4_C(WF, 256);                                                \
         else if (thr == 512) R4D_ARPH4_C(WF, 512);                                                \
         else                 R4D_ARPH4_C(WF, 1024); } while (0)
    if (w_f32) R4D_ARPH4_T(true);
    else       R4D_ARPH4_T(false);
#undef R4D_ARPH4_T
#undef R4D_ARPH4_C
#undef R4D_ARPH4_LAUNCH
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// The same all-reduce, residual add and norm with no quantiser (ar_rmsnorm), for a block whose
// linears read the bf16 norm output (arch/common's bf16 blocks): `y` is required, the exact wire
// only, no post-norm. The reduce, the add and the norm's pass are the quantised forms' code, so `x`,
// the residual and `y` are `all_reduce` + `add` + `rmsnorm`'s bytes. `chain`: the chained form at the
// decode width.
extern "C" int r4d_ar_rmsnorm_bf16(long peer_scratch, long my_scratch, long peer_flags,
                                   long my_flags, long seq_ctrs, long slot_stride16,
                                   long x, long res, long w, long y, int M, int n, float eps,
                                   float wadd, int w_f32, int r_ld, int y_ld, long stream,
                                   int nblocks, int nthreads, int drain, int acq, long stage,
                                   int chain) {
    return ar_rmsnorm_quant_launch(peer_scratch, my_scratch, peer_flags, my_flags, seq_ctrs,
                                   slot_stride16, x, res, w, y, 0, 0, M, n, eps, wadd, w_f32,
                                   r_ld, y_ld, 0, 0, stream, nblocks, nthreads, drain, acq,
                                   0, 0, 0, 0, false, stage, false, chain != 0, false);
}

// ============================================================== the plugin ABI entry points
//
// The shared operand reader is r4d_quant_args.h; see libr4d/r4d_args.h.
/* ================================================================== the two fused quantisers
 *
 * The standalone quantiser's shape rules, applied to the operand that produces the row. The bf16
 * output is optional so a layer without a bf16 consumer skips the store. */

/* `hi8`: rmsnorm_had_quant_i8g, whose codes are int8 and whose row is whole 128s (the rotation's
 * width). Separate ops for the reason given at r4d_rad_gated_had_quant_fp8. */
static int rad_rmsnorm_quant(const RadArgs* a, RadStream s, bool hi8) {
    const RadTensor* x  = r4d_opt(a, RQ_X);
    const RadTensor* rs = r4d_opt(a, RQ_RES);
    const RadTensor* w  = r4d_opt(a, RQ_W);
    const RadTensor* q  = r4d_opt(a, RQ_Q);
    const RadTensor* sc = r4d_opt(a, RQ_S);
    const RadTensor* y  = r4d_opt(a, RQ_Y);
    if (!x || !w || !q || !sc) return R4D_NO(RAD_E_INVAL);
    if (q->dtype != (hi8 ? RAD_I8 : RAD_F8E4M3)) return R4D_NO(RAD_E_DTYPE);
    /* Rank 2 on the input too, unlike the standalone quantiser: a norm has one gain per channel,
     * and folding trailing dims would spread a gain across heads. */
    if (x->rank != 2 || q->rank != 2 || sc->rank != 2) return R4D_NO(RAD_E_SHAPE);
    if (y && y->rank != 2) return R4D_NO(RAD_E_SHAPE);
    const long long M = x->shape[0], K = x->shape[1];
    /* 128, or IQ8R's 256 for the rotated int8 form. */
    const long long g0 = r4d_quant_act_fp8_group();
    const long long grp = r4d_geti_or(a, "group", g0);
    const bool wide = hi8 && grp == R4D_I8_GROUP_WIDE;
    if (grp != g0 && !wide) return R4D_NO(RAD_E_SHAPE);
    const long long nkb = (K + grp - 1) / grp;
    if (r4d_numel(w) != K) return R4D_NO(RAD_E_SHAPE);
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (q->shape[0] != M || q->shape[1] != K) return R4D_NO(RAD_E_SHAPE);
    if (sc->shape[0] != M || sc->shape[1] != nkb) return R4D_NO(RAD_E_SHAPE);
    if (y && (y->shape[0] != M || y->shape[1] != K)) return R4D_NO(RAD_E_SHAPE);
    if (hi8 && K % grp) return R4D_NO(RAD_E_SHAPE);
    /* The residual has the input's extent and is read and written. It may alias `out_bf16` (see
     * the note at the top of the file). */
    if (rs && (rs->rank != 2 || rs->shape[0] != M || rs->shape[1] != K)) return R4D_NO(RAD_E_SHAPE);
    const long long xp = r4d_row_pitch(x), qp = r4d_row_pitch(q), sp = r4d_row_pitch(sc);
    const long long yp = y ? r4d_row_pitch(y) : 0, rp = rs ? r4d_row_pitch(rs) : 0;
    if (xp < 0 || qp < 0 || sp < 0 || yp < 0 || rp < 0) return R4D_NO(RAD_E_STRIDE);
    const int e = rmsnorm_quant_launch(r4d_addr(x), rs ? r4d_addr(rs) : 0, r4d_addr(w),
                                       y ? r4d_addr(y) : 0, r4d_addr(q), r4d_addr(sc),
                                       (int)M, (int)K,
                                       (float)r4d_getf(a, "eps", 1e-6), (float)r4d_getf(a, "wadd", 0.0),
                                       w->dtype == RAD_F32, (int)xp, (int)rp, (int)yp, (int)qp,
                                       (int)sp, (long)(uintptr_t)s, hi8, wide,
                                       r4d_geti_or(a, "chain", 0) != 0);
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

extern "C" int r4d_rad_rmsnorm_quant_fp8(const RadArgs* a, RadStream s) {
    return rad_rmsnorm_quant(a, s, false);
}

extern "C" int r4d_rad_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    return rad_rmsnorm_quant(a, s, true);
}

/* The gate's activation: `act` by name overrides `mode` (libr4d's integer: 0 silu, 1 sigmoid,
 * 2 none, 3 situ, 4 gelu_tanh) when both are given. Returns -1 for an unknown name. */
static int act_mode(const RadArgs* a, int dflt) {
    const char* act = r4d_gets(a, "act");
    if (!act) return (int)r4d_geti_or(a, "mode", dflt);
    if (!std::strcmp(act, "silu")) return 0;
    if (!std::strcmp(act, "sigmoid")) return 1;
    if (!std::strcmp(act, "none")) return 2;
    if (!std::strcmp(act, "situ")) return 3;
    if (!std::strcmp(act, "gelu_tanh")) return 4;
    return -1;
}

/* `hi8` (with `rot`): gated_had_quant_i8g, int8 codes only. */
static int rad_gated_quant_fp8(const RadArgs* a, RadStream stream, bool rot, bool hi8 = false) {
    const RadTensor* gu = r4d_opt(a, GQ_GU);
    const RadTensor* q  = r4d_opt(a, GQ_Q);
    const RadTensor* sc = r4d_opt(a, GQ_S);
    const RadTensor* y  = r4d_opt(a, GQ_Y);
    if (!gu || !q || !sc) return R4D_NO(RAD_E_INVAL);
    /* The codes' dtype picks the quantiser: E4M3, or int8 for an int8 down projection. The two
     * rotated ops each take one: E4M3 for a four-bit expert, int8 for a rotated int8 weight. */
    if (q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    if (rot && q->dtype != (hi8 ? RAD_I8 : RAD_F8E4M3)) return R4D_NO(RAD_E_DTYPE);
    if (gu->rank != 2 || q->rank != 2 || sc->rank != 2) return R4D_NO(RAD_E_SHAPE);
    if (y && y->rank != 2) return R4D_NO(RAD_E_SHAPE);
    const long long M = gu->shape[0], K = q->shape[1];
    /* 128, 32 (E4M3 mxfp8), or IQ8R's 256 for the rotated int8 form. */
    const long long g0 = r4d_quant_act_fp8_group();
    const long long grp = r4d_geti_or(a, "group", g0);
    const bool wide = rot && hi8 && grp == R4D_I8_GROUP_WIDE;
    const bool g32 = !rot && !hi8 && q->dtype == RAD_F8E4M3 && grp == 32;
    if (grp != g0 && !wide && !g32) return R4D_NO(RAD_E_SHAPE);
    const long long nkb = (K + grp - 1) / grp;
    /* The gated operand is [M][2K], gate then up, as the fused gate_up projection writes it. */
    if (gu->shape[1] != 2 * K) return R4D_NO(RAD_E_SHAPE);
    if (q->shape[0] != M) return R4D_NO(RAD_E_SHAPE);
    if (sc->shape[0] != M || sc->shape[1] != nkb) return R4D_NO(RAD_E_SHAPE);
    if (y && (y->shape[0] != M || y->shape[1] != K)) return R4D_NO(RAD_E_SHAPE);
    const long long gp = r4d_row_pitch(gu), qp = r4d_row_pitch(q), sp = r4d_row_pitch(sc);
    const long long yp = y ? r4d_row_pitch(y) : 0;
    if (gp < 0 || qp < 0 || sp < 0 || yp < 0) return R4D_NO(RAD_E_STRIDE);
    const int mode = act_mode(a, 0);                 /* silu: the gated MLP */
    if (mode != 0 && mode != 1 && mode != 4 && !(mode == 3 && ((rot && hi8) || g32)))
        return R4D_NO(RAD_E_UNSUPPORTED);
    const double gcap = r4d_getf(a, "gate_cap", 0.0), ucap = r4d_getf(a, "up_cap", 0.0);
    if (!(gcap >= 0.0) || !(ucap >= 0.0) || !std::isfinite(gcap) || !std::isfinite(ucap))
        return R4D_NO(RAD_E_INVAL);
    if (mode != 3 && (gcap != 0.0 || ucap != 0.0)) return R4D_NO(RAD_E_UNSUPPORTED);
    const bool ue8m0 = !rot && !hi8 && q->dtype == RAD_F8E4M3 && r4d_geti_or(a, "ue8m0", 0) != 0;
    if (ue8m0 && !g32) return R4D_NO(RAD_E_UNSUPPORTED);
    const int e = gated_quant_fp8_launch(r4d_addr(gu), y ? r4d_addr(y) : 0, r4d_addr(q),
                                         r4d_addr(sc), (int)M, (int)K, mode, (int)gp, (int)yp,
                                         (int)qp, (int)sp, stream, rot, q->dtype == RAD_I8, wide,
                                         r4d_geti_or(a, "chain", 0) != 0, (float)gcap, (float)ucap,
                                         g32, ue8m0);
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

extern "C" int r4d_rad_gated_quant_fp8(const RadArgs* a, RadStream stream) {
    return rad_gated_quant_fp8(a, stream, false);
}

extern "C" int r4d_rad_gated_had_quant_fp8(const RadArgs* a, RadStream stream) {
    return rad_gated_quant_fp8(a, stream, true);
}

/* Its int8 twin, had_quant_act_i8g's codes: pairs only with a weight stored at dtype i8a8h. */
extern "C" int r4d_rad_gated_had_quant_i8g(const RadArgs* a, RadStream stream) {
    return rad_gated_quant_fp8(a, stream, true, true);
}

/* Elements between consecutive `width`-wide rows, as r4d_gdn.cpp's gn_row_pitch: a
 * [.., heads, width] operand steps by the stride of the second-to-last axis; a flattened one is
 * contiguous and steps by `width`. This reads a column view of an interleaved projection (a gated
 * attention's gate). */
static long long tq_pitch(const RadTensor* t, long long width) {
    if (!t || t->rank < 1) return -1;
    if (t->shape[t->rank - 1] != width) return r4d_contig(t) ? width : -1;
    if (t->stride[t->rank - 1] != 1) return -1;
    if (t->rank == 1) return width;
    /* Rows must also be uniformly spaced: a [T, n_head, head_dim] column view flattens to
     * T * n_head rows only if T's stride is n_head of them, which fails if an outer axis was also
     * sliced. Refuse otherwise; a wrong pitch would read the next head's gate. */
    for (int i = (int)t->rank - 2; i >= 1; --i)
        if (t->stride[i - 1] != t->shape[i] * t->stride[i]) return -1;
    return t->stride[t->rank - 2];
}

/* Two-operand form of gated_quant_fp8 for gated attention: `x` is the attention output and the
 * gate a column view of the [q|gate] projection. The gate offset comes from the view, so there is
 * no `gate_offset` parameter. */
static int rad_gate_quant(const RadArgs* a, RadStream stream, bool rot) {
    const RadTensor* g  = r4d_opt(a, TQ_G);
    const RadTensor* x  = r4d_opt(a, TQ_X);
    const RadTensor* q  = r4d_opt(a, TQ_Q);
    const RadTensor* sc = r4d_opt(a, TQ_S);
    const RadTensor* y  = r4d_opt(a, TQ_Y);
    if (!g || !x || !q || !sc) return R4D_NO(RAD_E_INVAL);
    if (q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    if (rot && q->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    /* M is numel(x) / n. The `M` parameter is the band's declared maximum, not this issue's, and
     * shape[0] counts tokens while a row here is a (token, head) pair. */
    const long long K = r4d_geti_or(a, "n", 0);
    /* 128, or IQ8R's 256 for the rotated form. */
    const long long g0 = r4d_quant_act_fp8_group();
    const long long grp = r4d_geti_or(a, "group", g0);
    const bool wide = rot && grp == R4D_I8_GROUP_WIDE;
    if (grp != g0 && !wide) return R4D_NO(RAD_E_SHAPE);
    const long long x_groups = r4d_geti_or(a, "x_groups", 1);
    if (x_groups < 1 || K <= 0 || K % x_groups) return R4D_NO(RAD_E_SHAPE);
    const long long xk = K / x_groups;
    if (x_groups > 1 && (xk % grp)) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(x) % K) return R4D_NO(RAD_E_SHAPE);
    const long long M = r4d_numel(x) / K;
    if (M <= 0) return R4D_NO(RAD_E_SHAPE);
    if (x_groups > 1 && (x->rank != 2 || x->shape[0] != x_groups * M || x->shape[1] != xk))
        return R4D_NO(RAD_E_SHAPE);
    const long long nkb = (K + grp - 1) / grp;
    if (r4d_numel(g) < M * K) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(q) < M * K || r4d_numel(sc) < M * nkb) return R4D_NO(RAD_E_SHAPE);
    if (y && r4d_numel(y) < M * K) return R4D_NO(RAD_E_SHAPE);
    const long long gp = tq_pitch(g, K), xp = tq_pitch(x, xk);
    const long long qp = tq_pitch(q, K), sp = tq_pitch(sc, nkb);
    const long long yp = y ? tq_pitch(y, K) : 0;
    if (gp < 0 || xp < 0 || qp < 0 || sp < 0 || yp < 0) return R4D_NO(RAD_E_STRIDE);
    const int mode = act_mode(a, 1);                 /* sigmoid: gated attention */
    if (mode < 0 || mode > 2) return R4D_NO(RAD_E_UNSUPPORTED);
    const size_t x_grp_stride = x_groups > 1 ? (size_t)M * (size_t)xp : 0;
    const int e = gate_quant_fp8_emit(r4d_addr(g), r4d_addr(x), y ? r4d_addr(y) : 0,
                                      r4d_addr(q), r4d_addr(sc), (int)M, (int)K, mode,
                                      (int)gp, (int)xp, (int)yp, (int)qp, (int)sp, stream,
                                      q->dtype == RAD_I8, rot, wide,
                                      r4d_geti_or(a, "chain", 0) != 0, (int)xk, x_grp_stride);
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

extern "C" int r4d_rad_gate_quant_fp8(const RadArgs* a, RadStream stream) {
    return rad_gate_quant(a, stream, false);
}

/* gate_quant_fp8 at had_quant_act_i8g's codes, for an out projection stored rotated (i8a8h). */
extern "C" int r4d_rad_gate_had_quant_i8g(const RadArgs* a, RadStream stream) {
    return rad_gate_quant(a, stream, true);
}

