// halo_moe_mxfp4.hip - moe_gemm_mxfp4a8: grouped MXFP4 expert GEMM on gfx1151.
//
// Canonical OCP-MXFP4 weights: packed E2M1 nibbles along K (element 2i in low nibble of byte i),
// one E8M0 exponent byte per 32 values, stacked or via per-expert pointer table (stride[0] == 0).
// Activations are E4M3 with an f32 scale per 128 or 32 K (`a_group`), output BF16.
//
// Both E4M3 (normals, subnormals, +-0, NaN) and E2M1 ({0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6})
// widen losslessly into normal IEEE FP16:
//   - E2M1 -> FP16 has all low bytes equal to 0x00, so 8 nibbles unpack to 4 exact f16x2 pairs in
//     just 6 v_perm_b32 instructions with zero LUT loads.
//   - E4M3 -> FP16 uses a branchless arithmetic unpack exact for all 256 byte values.
//   - Every E4M3 * E2M1 product is exact in F32, and a 32-element group sum via v_dot2_f32_f16 is
//     100% bit-exact in F32 (even at extreme E8M0 exponents 0 and 254).
//
// Two dispatch paths by routed height T vs expert count:
//   1. Decode / small-batch (`mx_moe_decode_kernel`, T <= max(512, 2 * experts)):
//      One 4-wave (128-thread) workgroup per (col_tile, live_expert), with 8 lanes per column
//      (each lane owns one 32-element MXFP4 group = 16 packed weight bytes -> 128B coalesced
//      cacheline per column per K-step, 256 K/step). Specialized MR=1 fast path for single-row
//      experts and MR=4 loop for multi-row experts, zero LDS and zero barriers, 3 DPP xor-adds at
//      the end of K. BN=16 for narrow N (<= 1024, e.g. w2 768x4096) to maximize CU occupancy,
//      BN=32 (2 cols/sub-wave sharing activation unpack) for wide N (e.g. w1 4096x768).
//   2. Prefill (`mx_moe_wmma_kernel`, T > max(512, 2 * experts)):
//      One 4-wave (128-thread) workgroup per (64-col tile, expert), walking 16-row tiles of that
//      expert's run with gfx1151 FP16 WMMA (`halo::mma(v16hf, v16hf, v8f)`).

#include "halo.h"
#include "halo_args.h"
#include "halo_chain.h"
#include "halo_common.h"
#include "halo_emit.h"
#include "halo_q8.h"
#include "halo_wmma.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

#if defined(RAD_HIP_STRICT_BUILTINS)
typedef _Float16 mx_v2hf __attribute__((ext_vector_type(2)));
#else
typedef __fp16 mx_v2hf __attribute__((ext_vector_type(2)));
#endif
typedef halo_u32x4 mx_g16 __attribute__((aligned(1)));

struct MxMeta {
    long wstep[2], sstep[2];
    int wrow[2], srow[2], n[2], k[2];
    long ar, asr, yr, qsr;
    int T, Arows, N, K, experts, topk, sorted_a, parts;
    float limit, inv_limit;
    int relu2_round, ue8m0;
};

__device__ __forceinline__ const uint8_t* mx_entry(const void* base, long step, int e) {
    return step ? (const uint8_t*)base + (long)e * step : ((const uint8_t* const*)base)[e];
}

__device__ __forceinline__ halo_u32x4 mx_ldg16(const uint8_t* p) {
    return *(const __attribute__((address_space(1))) mx_g16*)p;
}

__device__ __forceinline__ float mx_e8m0(unsigned e) {
    return __uint_as_float(e == 255u ? 0x7fc00000u : e ? (e << 23) : 0x00400000u);
}

__device__ __forceinline__ float mx_ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    const uint32_t raw_b = __float_as_uint(raw);
    const uint32_t bits = raw_b < 0x7f000000u ? raw_b : 0x7f000000u;
    return __uint_as_float((bits + 0x7fffffu) & 0x7f800000u);
}

__device__ __forceinline__ float mx_ue8m0_inv(float sc) {
    const uint32_t sb = __float_as_uint(sc);
    return __uint_as_float(sb == 0x7f000000u ? 0x00400000u : (0x7f000000u - sb));
}

__device__ __forceinline__ float mx_relu2c_f32(float y_f32, float limit, float inv_limit,
                                               int round) {
    const float yp = (y_f32 <= 0.0f) ? 0.0f : y_f32;
    const float v = bf16w_hi(bf16_hi_rne_nan(yp));
    const float x = inv_limit != 0.0f ? (v * inv_limit) : (v / limit);
    const float e = __builtin_amdgcn_exp2f(x * (-2.8853900817779268147f));
    const float big_t = (1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e);
    float t = limit * (x < 0.004f ? x : big_t);
    if (round) t = bf16w_hi(bf16_hi_rne_nan(t));
    return bf16w_hi(bf16_hi_rne_nan(t * t));
}

/* Quantize 32 values held across the 32 lanes of one wave into 32 E4M3 bytes + 1 f32 scale. */
__device__ __forceinline__ void mx_quant32_wave_store(float v, uint8_t* __restrict__ q_out,
                                                      float* __restrict__ qs, long row, int col0,
                                                      int lane, const MxMeta& m) {
    float am = fabsf(v);
    am = fmaxf(am, halo_xor_lane<16>(am));
    am = fmaxf(am, halo_xor_lane<8>(am));
    am = fmaxf(am, halo_xor_lane<4>(am));
    am = fmaxf(am, halo_xor_lane<2>(am));
    am = fmaxf(am, halo_xor_lane<1>(am));
    const float sc = am > 0.0f
                         ? (m.ue8m0 ? mx_ue8m0_ceil(am * (1.0f / 448.0f)) : am * (1.0f / 448.0f))
                         : 1.0f;
    if (lane == 0) qs[row * m.qsr + (col0 >> 5)] = sc;
    const float isc = m.ue8m0 ? mx_ue8m0_inv(sc) : (1.0f / sc);
    const uint8_t code = (uint8_t)q8_pack4<false>(v, 0.0f, 0.0f, 0.0f, isc);
    q_out[row * m.yr + col0 + lane] = code;
}

template <int BN, int Threads>
__device__ __forceinline__ void mx_zero_tail_fp8(uint8_t* __restrict__ q_out,
                                                 float* __restrict__ qs,
                                                 const int* __restrict__ off, int col0, int tid,
                                                 const MxMeta& m) {
    const int r0 = off[m.experts];
    if (r0 >= m.T) return;
    const long total = (long)(m.T - r0) * BN;
    for (long i = tid; i < total; i += Threads) {
        const int n = col0 + (int)(i % BN);
        if (n < m.N) q_out[(long)(r0 + (int)(i / BN)) * m.yr + n] = 0;
    }
    const long s_total = (long)(m.T - r0) * (BN / 32);
    for (long i = tid; i < s_total; i += Threads) {
        const int g = (col0 >> 5) + (int)(i % (BN / 32));
        if (g * 32 < m.N) qs[(long)(r0 + (int)(i / (BN / 32))) * m.qsr + g] = 1.0f;
    }
}

/* Exact E4M3 -> FP16 unpack for 4 E4M3 bytes -> 2 packed f16x2 dwords (exact for all 256 bytes,
 * including subnormals, +-0, and +-NaN). */
__device__ __forceinline__ void mx_e4m3x4_to_f16x4(uint32_t w, uint32_t& out0, uint32_t& out1) {
    const uint32_t x = __builtin_amdgcn_perm(w, w, 0x03010200u);

    const uint32_t mag0  = (x << 7) & 0x3F803F80u;
    const uint32_t sign0 = (x << 8) & 0x80008000u;
    const uint32_t z0    = (((mag0 & 0x3C003C00u) + 0x3C003C00u) & 0x40004000u) ^ 0x40004000u;
    const uint32_t zd0   = z0 >> 4;
    const uint32_t bias0 = 0x20002000u | zd0;
    const uint32_t sub0  = (z0 << 1) | (z0 >> 1) | zd0;
    const mx_v2hf h0     = __builtin_bit_cast(mx_v2hf, mag0 + bias0) +
                           __builtin_bit_cast(mx_v2hf, sub0);
    const uint32_t nan0  = ((mag0 + 0x00800080u) & 0x40004000u) >> 1;
    out0 = __builtin_bit_cast(uint32_t, h0) | sign0 | nan0;

    const uint32_t mag1  = (x >> 1) & 0x3F803F80u;
    const uint32_t sign1 = x & 0x80008000u;
    const uint32_t z1    = (((mag1 & 0x3C003C00u) + 0x3C003C00u) & 0x40004000u) ^ 0x40004000u;
    const uint32_t zd1   = z1 >> 4;
    const uint32_t bias1 = 0x20002000u | zd1;
    const uint32_t sub1  = (z1 << 1) | (z1 >> 1) | zd1;
    const mx_v2hf h1     = __builtin_bit_cast(mx_v2hf, mag1 + bias1) +
                           __builtin_bit_cast(mx_v2hf, sub1);
    const uint32_t nan1  = ((mag1 + 0x00800080u) & 0x40004000u) >> 1;
    out1 = __builtin_bit_cast(uint32_t, h1) | sign1 | nan1;
}

/* Exact E2M1 -> FP16 unpack for 8 packed nibbles -> 4 packed f16x2 dwords in 6 v_perm_b32 ops.
 * Every E2M1 value has low FP16 byte == 0x00; high bytes are {00,38,3C,3E,40,42,44,46}. */
__device__ __forceinline__ void mx_e2m1x8_to_f16x8(uint32_t wv, uint32_t& h0, uint32_t& h1,
                                                   uint32_t& h2, uint32_t& h3) {
    const uint32_t ev = wv & 0x0F0F0F0Fu;
    const uint32_t od = (wv >> 4) & 0x0F0F0F0Fu;
    const uint32_t he = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, ev & 0x07070707u) |
                        ((ev & 0x08080808u) << 4);
    const uint32_t ho = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, od & 0x07070707u) |
                        ((od & 0x08080808u) << 4);
    h0 = __builtin_amdgcn_perm(ho, he, 0x040C000Cu);
    h1 = __builtin_amdgcn_perm(ho, he, 0x050C010Cu);
    h2 = __builtin_amdgcn_perm(ho, he, 0x060C020Cu);
    h3 = __builtin_amdgcn_perm(ho, he, 0x070C030Cu);
}

__device__ __forceinline__ v16hf mx_e2m1x16_to_v16hf(uint32_t dw0, uint32_t dw1) {
    union { uint32_t u[8]; v16hf f; } q;
    mx_e2m1x8_to_f16x8(dw0, q.u[0], q.u[1], q.u[2], q.u[3]);
    mx_e2m1x8_to_f16x8(dw1, q.u[4], q.u[5], q.u[6], q.u[7]);
    return q.f;
}

__device__ __forceinline__ float mx_f16_lo(uint32_t dw) {
    return (float)__builtin_bit_cast(mx_v2hf, dw)[0];
}
__device__ __forceinline__ float mx_f16_hi(uint32_t dw) {
    return (float)__builtin_bit_cast(mx_v2hf, dw)[1];
}

__device__ __forceinline__ float mx_dot32_f16(const uint32_t (&ah)[16], halo_u32x4 wp) {
    float sub = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t w0, w1, w2, w3;
        mx_e2m1x8_to_f16x8(wp[p], w0, w1, w2, w3);
        sub = __builtin_amdgcn_fdot2(__builtin_bit_cast(mx_v2hf, ah[4 * p + 0]),
                                     __builtin_bit_cast(mx_v2hf, w0), sub, false);
        sub = __builtin_amdgcn_fdot2(__builtin_bit_cast(mx_v2hf, ah[4 * p + 1]),
                                     __builtin_bit_cast(mx_v2hf, w1), sub, false);
        sub = __builtin_amdgcn_fdot2(__builtin_bit_cast(mx_v2hf, ah[4 * p + 2]),
                                     __builtin_bit_cast(mx_v2hf, w2), sub, false);
        sub = __builtin_amdgcn_fdot2(__builtin_bit_cast(mx_v2hf, ah[4 * p + 3]),
                                     __builtin_bit_cast(mx_v2hf, w3), sub, false);
    }
    return sub;
}

__device__ __forceinline__ float mx_dot32_exact(const uint32_t (&ah)[16], halo_u32x4 wp) {
    float sub = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t w[4];
        mx_e2m1x8_to_f16x8(wp[p], w[0], w[1], w[2], w[3]);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t a = ah[4 * p + q];
            sub = __fmaf_rn(mx_f16_lo(a), mx_f16_lo(w[q]), sub);
            sub = __fmaf_rn(mx_f16_hi(a), mx_f16_hi(w[q]), sub);
        }
    }
    return sub;
}

/* Locate the `want`-th live expert (offset[e+1] > offset[e]) across up to 512 experts using
 * wave32 ballot/popcount in ~15 cycles. */
__device__ __forceinline__ bool mx_find_live_expert(const int* __restrict__ offset, int experts,
                                                    int want, int lane, int& e_out, int& lo_out,
                                                    int& hi_out) {
    const int total_rows = offset[experts];
    if (want >= total_rows) return false;
    auto check32 = [&](int base_c, int v0, int next_head) __attribute__((always_inline)) {
        int v1 = __builtin_amdgcn_update_dpp(0, v0, 0x101, 0xf, 0xf, true);
        const int mid = __builtin_amdgcn_readlane(v0, 16);
        v1 = (lane == 15) ? mid : ((lane == 31) ? next_head : v1);
        const bool live = v1 > v0;
        const uint32_t mask = __builtin_amdgcn_ballot_w32(live);
        const int n = __builtin_popcount(mask);
        if (want < n) {
            const uint32_t below = mask & ((1u << lane) - 1u);
            const int bit = __builtin_ctz(
                __builtin_amdgcn_ballot_w32(live && __builtin_popcount(below) == want));
            e_out = base_c + bit;
            lo_out = __builtin_amdgcn_readlane(v0, bit);
            hi_out = __builtin_amdgcn_readlane(v1, bit);
            return true;
        }
        want -= n;
        return false;
    };
    int c0 = (lane < experts) ? offset[lane] : total_rows;
    for (int base = 0; base < experts; base += 128) {
        const int c1 = (base + 32 < experts)
                           ? ((base + 32 + lane < experts) ? offset[base + 32 + lane] : total_rows)
                           : total_rows;
        const int c2 = (base + 64 < experts)
                           ? ((base + 64 + lane < experts) ? offset[base + 64 + lane] : total_rows)
                           : total_rows;
        const int c3 = (base + 96 < experts)
                           ? ((base + 96 + lane < experts) ? offset[base + 96 + lane] : total_rows)
                           : total_rows;
        const int c4 = (base + 128 < experts)
                           ? ((base + 128 + lane < experts) ? offset[base + 128 + lane] : total_rows)
                           : total_rows;
        if (check32(base, c0, __builtin_amdgcn_readlane(c1, 0))) return true;
        if (base + 32 < experts && check32(base + 32, c1, __builtin_amdgcn_readlane(c2, 0)))
            return true;
        if (base + 64 < experts && check32(base + 64, c2, __builtin_amdgcn_readlane(c3, 0)))
            return true;
        if (base + 96 < experts && check32(base + 96, c3, __builtin_amdgcn_readlane(c4, 0)))
            return true;
        c0 = c4;
    }
    return false;
}

__device__ __forceinline__ float mx_sub8_sum(float v) {
    v = halo_dpp_xor_add<0x161>(v);
    v = halo_dpp_xor_add<0x162>(v);
    v = halo_dpp_xor_add<0x164>(v);
    return v;
}

__device__ __forceinline__ float mx_sub16_sum(float v) {
    v = halo_dpp_xor_add<0x161>(v);
    v = halo_dpp_xor_add<0x162>(v);
    v = halo_dpp_xor_add<0x164>(v);
    v = halo_dpp_xor_add<0x168>(v);
    return v;
}

/* Zero tail rows [offset[experts], T) for columns [col0, min(col0 + BN, N)). */
template <int BN, int Threads>
__device__ __forceinline__ void mx_zero_tail(uint16_t* __restrict__ y,
                                             const int* __restrict__ off, int col0, int tid,
                                             const MxMeta& m) {
    const int r0 = off[m.experts];
    if (r0 >= m.T) return;
    const long total = (long)(m.T - r0) * BN;
    for (long i = tid; i < total; i += Threads) {
        const int n = col0 + (int)(i % BN);
        if (n < m.N) y[(long)(r0 + (int)(i / BN)) * m.yr + n] = 0;
    }
}

/* ---- Fast Decode / Small-Batch Kernel (4 waves = 128 threads, KL lanes/col, 2 cols/sub) -------
 *
 * Each KL-lane sub-wave (KL=8 -> 256 K/step, BN=32; KL=16 -> 512 K/step, BN=16) owns 2 output
 * columns, sharing activation loads & E4M3->FP16 unpack across both columns. Single-row fast path
 * software-pipelines K-steps (2-stage prefetch) to hide LPDDR5X latency on cold expert weights. */
template <int AGroup, int BN, int KL, int NW = 4, bool RELU2_FP8 = false, class CH = HaloUnchained>
__global__ __launch_bounds__(NW * 32) void mx_moe_decode_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    void* __restrict__ out_ptr, float* __restrict__ qs_out, MxMeta m) {
    static_assert((BN == 16 && KL == 16 && NW == 4) || (BN == 32 && KL == 8 && NW == 4),
                  "supported (BN, KL, NW) triples");
    static_assert(!RELU2_FP8 || BN == 32, "RELU2_FP8 decode requires BN == 32");
    constexpr int kCols = 2;
    constexpr int kSubsPerWave = 32 / KL;
    constexpr int kStepK = KL * 32;
    constexpr int kGroups32 = BN / 32;
    constexpr int kThreads = NW * 32;
    if (CH::on) halo_chain_wait();

    __shared__ float s_rel[RELU2_FP8 ? 4 : 1][RELU2_FP8 ? BN : 1];

    uint16_t* const y = (uint16_t*)out_ptr;
    uint8_t* const q_out = (uint8_t*)out_ptr;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int sub = lane / KL;
    const int kl = lane & (KL - 1);
    const int col0 = (int)blockIdx.x * BN;
    const int exp_rows = min(m.experts, m.T);

    if ((int)blockIdx.y >= exp_rows) {
        if ((int)blockIdx.y == exp_rows) {
            if constexpr (RELU2_FP8) mx_zero_tail_fp8<BN, kThreads>(q_out, qs_out, off, col0, tid, m);
            else                     mx_zero_tail<BN, kThreads>(y, off, col0, tid, m);
        }
        if (CH::on) halo_chain_done();
        return;
    }

    int e, lo, hi;
    if (m.T >= m.experts) {
        e = (int)blockIdx.y;
        lo = off[e];
        hi = off[e + 1];
        if (lo >= hi) {
            if (CH::on) halo_chain_done();
            return;
        }
    } else {
        if (!mx_find_live_expert(off, m.experts, (int)blockIdx.y, lane, e, lo, hi)) {
            if (CH::on) halo_chain_done();
            return;
        }
    }
    e = __builtin_amdgcn_readfirstlane(e);
    lo = __builtin_amdgcn_readfirstlane(lo);
    hi = __builtin_amdgcn_readfirstlane(hi);

    const int cls = e & 1;
    const int kc = m.k[cls];
    const int fy = m.N / m.parts;
    const int fc = m.n[cls] / m.parts;
    const uint8_t* const wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1);
    const uint8_t* const sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1);

    int col_n[kCols];
    bool col_in[kCols], cok[kCols];
    const uint8_t* wrow[kCols];
    const uint8_t* srow[kCols];
#pragma unroll
    for (int ci = 0; ci < kCols; ++ci) {
        const int n = col0 + (wave * kSubsPerWave + sub) * kCols + ci;
        col_n[ci] = n;
        col_in[ci] = n < m.N;
        const int part = col_in[ci] ? n / fy : 0;
        const int within = col_in[ci] ? n % fy : 0;
        cok[ci] = col_in[ci] && within < fc;
        const int wn = cok[ci] ? (part * fc + within) : 0;
        wrow[ci] = wbase + (long)wn * m.wrow[cls];
        srow[ci] = sbase + (long)wn * m.srow[cls];
    }

    auto reduce_sub = [&](float v) __attribute__((always_inline)) -> float {
        if constexpr (KL == 16) return mx_sub16_sum(v);
        else                    return mx_sub8_sum(v);
    };

    /* Fast path for single-row experts (100% of T=1 decode, ~85% of MTP-7 verify): software-
     * pipelined 2-stage K prefetch hides LPDDR5X latency across all K-steps. */
    if (hi - lo == 1) {
        const int r = lo;
        const int sv = sorted[r];
        int ar = -1;
        if (sv >= 0) {
            const int t = m.sorted_a ? r : sv / m.topk;
            if (t < m.Arows) ar = t;
        }
        if (ar < 0) {
            if constexpr (RELU2_FP8) {
                if (wave < kGroups32) {
                    const int g0 = col0 + wave * 32;
                    if (g0 < m.N) {
                        q_out[(long)r * m.yr + g0 + lane] = 0;
                        if (lane == 0) qs_out[(long)r * m.qsr + (g0 >> 5)] = 1.0f;
                    }
                }
            } else {
                if (kl == 0) {
#pragma unroll
                    for (int ci = 0; ci < kCols; ++ci)
                        if (col_in[ci]) y[(long)r * m.yr + col_n[ci]] = 0;
                }
            }
            if (CH::on) halo_chain_done();
            return;
        }
        const uint8_t* const ap = aq + (long)ar * m.ar;
        const float* const asp = as + (long)ar * m.asr;

        float acc[kCols] = { 0.0f, 0.0f };

        struct Stage {
            halo_u32x4 a0, a1;
            halo_u32x4 wp[kCols];
            float sa;
            float sb[kCols];
            bool live;
        };
        auto load_stage = [&](int kb, Stage& st) __attribute__((always_inline)) {
            const int k = kb + kl * 32;
            st.live = (k < kc);
            if (st.live) {
                const int g = k >> 5;
                st.a0 = mx_ldg16(ap + k);
                st.a1 = mx_ldg16(ap + k + 16);
                st.sa = asp[AGroup == 32 ? g : (g >> 2)];
#pragma unroll
                for (int ci = 0; ci < kCols; ++ci) {
                    st.wp[ci] = mx_ldg16(wrow[ci] + (k >> 1));
                    st.sb[ci] = mx_e8m0(srow[ci][g]);
                }
            }
        };
        auto consume_stage = [&](const Stage& st) __attribute__((always_inline)) {
            if (!st.live) return;
            uint32_t ah[16];
            mx_e4m3x4_to_f16x4(st.a0[0], ah[0], ah[1]);
            mx_e4m3x4_to_f16x4(st.a0[1], ah[2], ah[3]);
            mx_e4m3x4_to_f16x4(st.a0[2], ah[4], ah[5]);
            mx_e4m3x4_to_f16x4(st.a0[3], ah[6], ah[7]);
            mx_e4m3x4_to_f16x4(st.a1[0], ah[8], ah[9]);
            mx_e4m3x4_to_f16x4(st.a1[1], ah[10], ah[11]);
            mx_e4m3x4_to_f16x4(st.a1[2], ah[12], ah[13]);
            mx_e4m3x4_to_f16x4(st.a1[3], ah[14], ah[15]);
#pragma unroll
            for (int ci = 0; ci < kCols; ++ci) {
                const float sub_v = __builtin_expect(__any(st.sb[ci] * st.sa > 1.0f), 0)
                                        ? mx_dot32_exact(ah, st.wp[ci])
                                        : mx_dot32_f16(ah, st.wp[ci]);
                acc[ci] += (sub_v * st.sa) * st.sb[ci];
            }
        };

        const int n_ksteps = (kc + kStepK - 1) / kStepK;
        const int k_phase = (KL == 16) ? (((int)blockIdx.x + wave * kSubsPerWave + sub) % n_ksteps) : 0;
        auto step_kb = [&](int s) __attribute__((always_inline)) -> int {
            int idx = s + k_phase;
            if (idx >= n_ksteps) idx -= n_ksteps;
            return idx * kStepK;
        };

        Stage cur, nxt;
        load_stage(step_kb(0), cur);
        for (int s = 1; s < n_ksteps; ++s) {
            load_stage(step_kb(s), nxt);
            sched_barrier();
            consume_stage(cur);
            cur = nxt;
        }
        consume_stage(cur);

        if constexpr (RELU2_FP8) {
#pragma unroll
            for (int ci = 0; ci < kCols; ++ci) {
                const float tot = reduce_sub(acc[ci]);
                if (kl == 0) {
                    const int lc = (wave * kSubsPerWave + sub) * kCols + ci;
                    s_rel[0][lc] = cok[ci] ? tot : 0.0f;
                }
            }
            lds_barrier();
            if (wave < kGroups32) {
                const int g0 = col0 + wave * 32;
                if (g0 < m.N) {
                    const float v = mx_relu2c_f32(s_rel[0][wave * 32 + lane], m.limit, m.inv_limit,
                                                  m.relu2_round);
                    mx_quant32_wave_store(v, q_out, qs_out, (long)r, g0, lane, m);
                }
            }
        } else {
#pragma unroll
            for (int ci = 0; ci < kCols; ++ci) {
                const float tot = reduce_sub(acc[ci]);
                if (kl == 0 && col_in[ci]) {
                    y[(long)r * m.yr + col_n[ci]] =
                        cok[ci] ? halo::f32_to_bf16(tot) : (uint16_t)0;
                }
            }
        }
        if (CH::on) halo_chain_done();
        return;
    }

    /* Multi-row path: process up to 4 rows per K sweep to reuse every weight load & unpack. */
    constexpr int MR = 4;
    for (int r0 = lo; r0 < hi; r0 += MR) {
        const int nr = min(MR, hi - r0);
        int ar[MR];
        const uint8_t* ap[MR];
        const float* asp[MR];
        bool any_valid = false;
#pragma unroll
        for (int ri = 0; ri < MR; ++ri) {
            int t = -1;
            if (ri < nr) {
                const int r = r0 + ri;
                const int sv = sorted[r];
                if (sv >= 0) {
                    const int cand = m.sorted_a ? r : sv / m.topk;
                    if (cand < m.Arows) t = cand;
                }
            }
            ar[ri] = t;
            ap[ri] = t >= 0 ? (aq + (long)t * m.ar) : nullptr;
            asp[ri] = t >= 0 ? (as + (long)t * m.asr) : nullptr;
            if (t >= 0) any_valid = true;
        }
        if (!any_valid) {
            if constexpr (RELU2_FP8) {
                for (int idx = wave; idx < nr * kGroups32; idx += NW) {
                    const int ri = idx / kGroups32;
                    const int hg = idx - ri * kGroups32;
                    const int g0 = col0 + hg * 32;
                    if (g0 < m.N) {
                        const long row = (long)(r0 + ri);
                        q_out[row * m.yr + g0 + lane] = 0;
                        if (lane == 0) qs_out[row * m.qsr + (g0 >> 5)] = 1.0f;
                    }
                }
            } else {
                if (kl == 0) {
                    for (int ri = 0; ri < nr; ++ri) {
#pragma unroll
                        for (int ci = 0; ci < kCols; ++ci)
                            if (col_in[ci]) y[(long)(r0 + ri) * m.yr + col_n[ci]] = 0;
                    }
                }
            }
            continue;
        }

        float acc[kCols][MR];
#pragma unroll
        for (int ci = 0; ci < kCols; ++ci)
#pragma unroll
            for (int ri = 0; ri < MR; ++ri) acc[ci][ri] = 0.0f;

        const int n_ksteps = (kc + kStepK - 1) / kStepK;
        const int k_phase = (KL == 16) ? (((int)blockIdx.x + wave * kSubsPerWave + sub) % n_ksteps) : 0;
        for (int s = 0; s < n_ksteps; ++s) {
            int idx = s + k_phase;
            if (idx >= n_ksteps) idx -= n_ksteps;
            const int kb = idx * kStepK;
            const int k = kb + kl * 32;
            if (k < kc) {
                const int g = k >> 5;
                const int ag_idx = AGroup == 32 ? g : (g >> 2);
                halo_u32x4 wp[kCols];
                float sb[kCols];
#pragma unroll
                for (int ci = 0; ci < kCols; ++ci) {
                    wp[ci] = mx_ldg16(wrow[ci] + (k >> 1));
                    sb[ci] = mx_e8m0(srow[ci][g]);
                }

#pragma unroll
                for (int ri = 0; ri < MR; ++ri) {
                    if (ar[ri] >= 0) {
                        const halo_u32x4 a0 = mx_ldg16(ap[ri] + k);
                        const halo_u32x4 a1 = mx_ldg16(ap[ri] + k + 16);
                        const float sa = asp[ri][ag_idx];
                        uint32_t ah[16];
                        mx_e4m3x4_to_f16x4(a0[0], ah[0], ah[1]);
                        mx_e4m3x4_to_f16x4(a0[1], ah[2], ah[3]);
                        mx_e4m3x4_to_f16x4(a0[2], ah[4], ah[5]);
                        mx_e4m3x4_to_f16x4(a0[3], ah[6], ah[7]);
                        mx_e4m3x4_to_f16x4(a1[0], ah[8], ah[9]);
                        mx_e4m3x4_to_f16x4(a1[1], ah[10], ah[11]);
                        mx_e4m3x4_to_f16x4(a1[2], ah[12], ah[13]);
                        mx_e4m3x4_to_f16x4(a1[3], ah[14], ah[15]);
#pragma unroll
                        for (int ci = 0; ci < kCols; ++ci) {
                            const float sub_v =
                                __builtin_expect(__any(sb[ci] * sa > 1.0f), 0)
                                    ? mx_dot32_exact(ah, wp[ci])
                                    : mx_dot32_f16(ah, wp[ci]);
                            acc[ci][ri] += (sub_v * sa) * sb[ci];
                        }
                    }
                }
            }
        }

        if constexpr (RELU2_FP8) {
#pragma unroll
            for (int ci = 0; ci < kCols; ++ci) {
#pragma unroll
                for (int ri = 0; ri < MR; ++ri) {
                    const float tot = reduce_sub(acc[ci][ri]);
                    if (kl == 0 && ri < nr) {
                        const int lc = (wave * kSubsPerWave + sub) * kCols + ci;
                        s_rel[ri][lc] = (cok[ci] && ar[ri] >= 0) ? tot : 0.0f;
                    }
                }
            }
            lds_barrier();
            for (int idx = wave; idx < nr * kGroups32; idx += NW) {
                const int ri = idx / kGroups32;
                const int hg = idx - ri * kGroups32;
                const int g0 = col0 + hg * 32;
                if (g0 < m.N) {
                    const float v = mx_relu2c_f32(s_rel[ri][hg * 32 + lane], m.limit, m.inv_limit,
                                                  m.relu2_round);
                    mx_quant32_wave_store(v, q_out, qs_out, (long)(r0 + ri), g0, lane, m);
                }
            }
            if (r0 + MR < hi) lds_barrier();
        } else {
#pragma unroll
            for (int ci = 0; ci < kCols; ++ci) {
#pragma unroll
                for (int ri = 0; ri < MR; ++ri) {
                    const float tot = reduce_sub(acc[ci][ri]);
                    if (kl == 0 && ri < nr && col_in[ci]) {
                        y[(long)(r0 + ri) * m.yr + col_n[ci]] =
                            (cok[ci] && ar[ri] >= 0) ? halo::f32_to_bf16(tot) : (uint16_t)0;
                    }
                }
            }
        }
    }

    if (CH::on) halo_chain_done();
}

/* ---- Wide-N / Short-K Decode Kernel with Cooperative LDS Activation Unpack --------------------
 *
 * For wide-N, short-K projections (e.g. NemoChonk w1: N=4096, K=768, K <= 1024), all 128 threads
 * cooperatively load and E4M3->FP16-unpack up to MR=4 rows of activations into bank-conflict-free
 * LDS (stride 20 dwords/group -> 0 bank conflicts across KL=8 lanes on ds_load_b128) ONCE before
 * the K-loop. Each KL=8 sub-wave then owns kCols=4 output columns (BN=64 cols/WG -> 2x fewer
 * workgroups and 2x fewer mx_find_live_expert scans than BN=32), with 128B coalesced weight loads,
 * 2-stage weight prefetch, zero redundant E4M3 unpacks, and zero redundant E2M1 unpacks across MR
 * rows. */
template <int AGroup, bool RELU2_FP8 = false, class CH = HaloUnchained>
__global__ __launch_bounds__(256) void mx_moe_decode_w1_lds_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    void* __restrict__ out_ptr, float* __restrict__ qs_out, MxMeta m) {
    constexpr int BN = 64;
    constexpr int KL = 8;
    constexpr int NW = 8;
    constexpr int kCols = 2;
    constexpr int kSubsPerWave = 32 / KL; /* 4 */
    constexpr int kStepK = KL * 32;      /* 256 */
    constexpr int MR = 4;
    constexpr int kGrpVecs = 5;          /* 4 uint4s + 1 padding -> 0 LDS bank conflicts */
    if (CH::on) halo_chain_wait();

    __shared__ alignas(16) union {
        struct {
            uint4 ah[MR][32 * kGrpVecs];      /* 10240 B (K <= 1024 -> <= 32 groups) */
            float as[MR][32];                 /* 512 B */
        } act;
        float rel[MR][BN];                    /* 1024 B */
    } smem;

    uint16_t* const y = (uint16_t*)out_ptr;
    uint8_t* const q_out = (uint8_t*)out_ptr;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int sub = lane / KL;
    const int kl = lane & (KL - 1);
    const int col0 = (int)blockIdx.x * BN;
    const int exp_rows = min(m.experts, m.T);

    if ((int)blockIdx.y >= exp_rows) {
        if ((int)blockIdx.y == exp_rows) {
            if constexpr (RELU2_FP8) mx_zero_tail_fp8<BN, NW * 32>(q_out, qs_out, off, col0, tid, m);
            else                     mx_zero_tail<BN, NW * 32>(y, off, col0, tid, m);
        }
        if (CH::on) halo_chain_done();
        return;
    }

    int e, lo, hi;
    if (m.T >= m.experts) {
        e = (int)blockIdx.y;
        lo = off[e];
        hi = off[e + 1];
        if (lo >= hi) {
            if (CH::on) halo_chain_done();
            return;
        }
    } else {
        if (!mx_find_live_expert(off, m.experts, (int)blockIdx.y, lane, e, lo, hi)) {
            if (CH::on) halo_chain_done();
            return;
        }
    }
    e = __builtin_amdgcn_readfirstlane(e);
    lo = __builtin_amdgcn_readfirstlane(lo);
    hi = __builtin_amdgcn_readfirstlane(hi);

    const int cls = e & 1;
    const int kc = m.k[cls];
    const int ng = kc >> 5; /* <= 32 */
    const int fy = m.N / m.parts;
    const int fc = m.n[cls] / m.parts;
    const uint8_t* const wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1);
    const uint8_t* const sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1);

    int col_n[kCols];
    bool col_in[kCols], cok[kCols];
    const uint8_t* wrow[kCols];
    const uint8_t* srow[kCols];
#pragma unroll
    for (int ci = 0; ci < kCols; ++ci) {
        const int n = col0 + (wave * kSubsPerWave + sub) * kCols + ci;
        col_n[ci] = n;
        col_in[ci] = n < m.N;
        const int part = col_in[ci] ? n / fy : 0;
        const int within = col_in[ci] ? n % fy : 0;
        cok[ci] = col_in[ci] && within < fc;
        const int wn = cok[ci] ? (part * fc + within) : 0;
        wrow[ci] = wbase + (long)wn * m.wrow[cls];
        srow[ci] = sbase + (long)wn * m.srow[cls];
    }

    for (int r0 = lo; r0 < hi; r0 += MR) {
        const int nr = min(MR, hi - r0);
        int ar[MR];
        bool any_valid = false;
#pragma unroll
        for (int ri = 0; ri < MR; ++ri) {
            int t = -1;
            if (ri < nr) {
                const int r = r0 + ri;
                const int sv = sorted[r];
                if (sv >= 0) {
                    const int cand = m.sorted_a ? r : sv / m.topk;
                    if (cand < m.Arows) t = cand;
                }
            }
            ar[ri] = t;
            if (t >= 0) any_valid = true;
        }
        if (!any_valid) {
            if constexpr (RELU2_FP8) {
                if (wave < nr * 2) {
                    const int ri = wave >> 1;
                    const int hg = wave & 1;
                    const int g0 = col0 + hg * 32;
                    if (g0 < m.N) {
                        const long row = (long)(r0 + ri);
                        q_out[row * m.yr + g0 + lane] = 0;
                        if (lane == 0) qs_out[row * m.qsr + (g0 >> 5)] = 1.0f;
                    }
                }
            } else {
                if (kl == 0) {
                    for (int ri = 0; ri < nr; ++ri) {
#pragma unroll
                        for (int ci = 0; ci < kCols; ++ci)
                            if (col_in[ci]) y[(long)(r0 + ri) * m.yr + col_n[ci]] = 0;
                    }
                }
            }
            continue;
        }

        /* Cooperatively unpack all (ri, g) activation groups into bank-conflict-free LDS once. */
        const int total_g = nr * ng;
        if (tid < total_g) {
            const int ri = tid / ng;
            const int g = tid - ri * ng;
            if (ar[ri] >= 0) {
                const uint8_t* const ap = aq + (long)ar[ri] * m.ar + g * 32;
                const halo_u32x4 a0 = mx_ldg16(ap);
                const halo_u32x4 a1 = mx_ldg16(ap + 16);
                uint4* const dst = &smem.act.ah[ri][g * kGrpVecs];
                uint32_t u0, u1, u2, u3;
                mx_e4m3x4_to_f16x4(a0[0], u0, u1);
                mx_e4m3x4_to_f16x4(a0[1], u2, u3);
                dst[0] = make_uint4(u0, u1, u2, u3);
                mx_e4m3x4_to_f16x4(a0[2], u0, u1);
                mx_e4m3x4_to_f16x4(a0[3], u2, u3);
                dst[1] = make_uint4(u0, u1, u2, u3);
                mx_e4m3x4_to_f16x4(a1[0], u0, u1);
                mx_e4m3x4_to_f16x4(a1[1], u2, u3);
                dst[2] = make_uint4(u0, u1, u2, u3);
                mx_e4m3x4_to_f16x4(a1[2], u0, u1);
                mx_e4m3x4_to_f16x4(a1[3], u2, u3);
                dst[3] = make_uint4(u0, u1, u2, u3);
                smem.act.as[ri][g] = as[(long)ar[ri] * m.asr + (AGroup == 32 ? g : (g >> 2))];
            }
        }

        struct WStage {
            halo_u32x4 wp[kCols];
            float sb[kCols];
            int g;
            bool live;
        };
        auto load_w = [&](int kb, WStage& st) __attribute__((always_inline)) {
            const int k = kb + kl * 32;
            st.g = k >> 5;
            st.live = (k < kc);
            if (st.live) {
#pragma unroll
                for (int ci = 0; ci < kCols; ++ci) {
                    st.wp[ci] = mx_ldg16(wrow[ci] + (k >> 1));
                    st.sb[ci] = mx_e8m0(srow[ci][st.g]);
                }
            }
        };

        WStage cur, nxt;
        load_w(0, cur);
        lds_barrier();

        if (nr == 1) {
            float acc[kCols] = { 0.0f, 0.0f };
            auto consume1 = [&](const WStage& st) __attribute__((always_inline)) {
                if (!st.live) return;
                const int goff = st.g * kGrpVecs;
                const float sa = smem.act.as[0][st.g];
#pragma unroll
                for (int ci = 0; ci < kCols; ++ci) {
                    float sub_v = 0.0f;
                    if (__builtin_expect(__any(st.sb[ci] * sa > 1.0f), 0)) {
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const uint4 av = smem.act.ah[0][goff + p];
                            const uint32_t a[4] = { av.x, av.y, av.z, av.w };
                            uint32_t w[4];
                            mx_e2m1x8_to_f16x8(st.wp[ci][p], w[0], w[1], w[2], w[3]);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                sub_v = __fmaf_rn(mx_f16_lo(a[q]), mx_f16_lo(w[q]), sub_v);
                                sub_v = __fmaf_rn(mx_f16_hi(a[q]), mx_f16_hi(w[q]), sub_v);
                            }
                        }
                    } else {
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const uint4 av = smem.act.ah[0][goff + p];
                            uint32_t w0, w1, w2, w3;
                            mx_e2m1x8_to_f16x8(st.wp[ci][p], w0, w1, w2, w3);
                            sub_v = __builtin_amdgcn_fdot2(__builtin_bit_cast(mx_v2hf, av.x),
                                                           __builtin_bit_cast(mx_v2hf, w0), sub_v,
                                                           false);
                            sub_v = __builtin_amdgcn_fdot2(__builtin_bit_cast(mx_v2hf, av.y),
                                                           __builtin_bit_cast(mx_v2hf, w1), sub_v,
                                                           false);
                            sub_v = __builtin_amdgcn_fdot2(__builtin_bit_cast(mx_v2hf, av.z),
                                                           __builtin_bit_cast(mx_v2hf, w2), sub_v,
                                                           false);
                            sub_v = __builtin_amdgcn_fdot2(__builtin_bit_cast(mx_v2hf, av.w),
                                                           __builtin_bit_cast(mx_v2hf, w3), sub_v,
                                                           false);
                        }
                    }
                    acc[ci] += (sub_v * sa) * st.sb[ci];
                }
            };

            for (int kb = kStepK; kb < kc; kb += kStepK) {
                load_w(kb, nxt);
                sched_barrier();
                consume1(cur);
                cur = nxt;
            }
            consume1(cur);

            if constexpr (RELU2_FP8) {
                lds_barrier();
#pragma unroll
                for (int ci = 0; ci < kCols; ++ci) {
                    const float tot = mx_sub8_sum(acc[ci]);
                    if (kl == 0) {
                        const int lc = (wave * kSubsPerWave + sub) * kCols + ci;
                        smem.rel[0][lc] = cok[ci] ? tot : 0.0f;
                    }
                }
                lds_barrier();
                if (wave < 2) {
                    const int g0 = col0 + wave * 32;
                    if (g0 < m.N) {
                        const float v = mx_relu2c_f32(smem.rel[0][wave * 32 + lane], m.limit,
                                                      m.inv_limit, m.relu2_round);
                        mx_quant32_wave_store(v, q_out, qs_out, (long)r0, g0, lane, m);
                    }
                }
            } else {
#pragma unroll
                for (int ci = 0; ci < kCols; ++ci) {
                    const float tot = mx_sub8_sum(acc[ci]);
                    if (kl == 0 && col_in[ci]) {
                        y[(long)r0 * m.yr + col_n[ci]] =
                            cok[ci] ? halo::f32_to_bf16(tot) : (uint16_t)0;
                    }
                }
            }
            if (r0 + MR < hi) lds_barrier();
            continue;
        }

        float acc[kCols][MR];
#pragma unroll
        for (int ci = 0; ci < kCols; ++ci)
#pragma unroll
            for (int ri = 0; ri < MR; ++ri) acc[ci][ri] = 0.0f;

        auto consume_mr = [&](const WStage& st) __attribute__((always_inline)) {
            if (!st.live) return;
            float sa[MR];
            float smax = 0.0f;
#pragma unroll
            for (int ri = 0; ri < MR; ++ri) {
                sa[ri] = (ar[ri] >= 0) ? smem.act.as[ri][st.g] : 0.0f;
                smax = fmaxf(smax, sa[ri]);
            }
            const int goff = st.g * kGrpVecs;
#pragma unroll
            for (int ci = 0; ci < kCols; ++ci) {
                float sub_r[MR] = { 0.0f, 0.0f, 0.0f, 0.0f };
                if (__builtin_expect(__any(st.sb[ci] * smax > 1.0f), 0)) {
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        uint32_t w[4];
                        mx_e2m1x8_to_f16x8(st.wp[ci][p], w[0], w[1], w[2], w[3]);
#pragma unroll
                        for (int ri = 0; ri < MR; ++ri) {
                            if (ar[ri] >= 0) {
                                const uint4 av = smem.act.ah[ri][goff + p];
                                const uint32_t a[4] = { av.x, av.y, av.z, av.w };
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    sub_r[ri] =
                                        __fmaf_rn(mx_f16_lo(a[q]), mx_f16_lo(w[q]), sub_r[ri]);
                                    sub_r[ri] =
                                        __fmaf_rn(mx_f16_hi(a[q]), mx_f16_hi(w[q]), sub_r[ri]);
                                }
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        uint32_t w0, w1, w2, w3;
                        mx_e2m1x8_to_f16x8(st.wp[ci][p], w0, w1, w2, w3);
#pragma unroll
                        for (int ri = 0; ri < MR; ++ri) {
                            if (ar[ri] >= 0) {
                                const uint4 av = smem.act.ah[ri][goff + p];
                                sub_r[ri] = __builtin_amdgcn_fdot2(
                                    __builtin_bit_cast(mx_v2hf, av.x),
                                    __builtin_bit_cast(mx_v2hf, w0), sub_r[ri], false);
                                sub_r[ri] = __builtin_amdgcn_fdot2(
                                    __builtin_bit_cast(mx_v2hf, av.y),
                                    __builtin_bit_cast(mx_v2hf, w1), sub_r[ri], false);
                                sub_r[ri] = __builtin_amdgcn_fdot2(
                                    __builtin_bit_cast(mx_v2hf, av.z),
                                    __builtin_bit_cast(mx_v2hf, w2), sub_r[ri], false);
                                sub_r[ri] = __builtin_amdgcn_fdot2(
                                    __builtin_bit_cast(mx_v2hf, av.w),
                                    __builtin_bit_cast(mx_v2hf, w3), sub_r[ri], false);
                            }
                        }
                    }
                }
#pragma unroll
                for (int ri = 0; ri < MR; ++ri)
                    if (ar[ri] >= 0) acc[ci][ri] += (sub_r[ri] * sa[ri]) * st.sb[ci];
            }
        };

        for (int kb = kStepK; kb < kc; kb += kStepK) {
            load_w(kb, nxt);
            sched_barrier();
            consume_mr(cur);
            cur = nxt;
        }
        consume_mr(cur);

        if constexpr (RELU2_FP8) {
            lds_barrier();
#pragma unroll
            for (int ci = 0; ci < kCols; ++ci) {
#pragma unroll
                for (int ri = 0; ri < MR; ++ri) {
                    const float tot = mx_sub8_sum(acc[ci][ri]);
                    if (kl == 0 && ri < nr) {
                        const int lc = (wave * kSubsPerWave + sub) * kCols + ci;
                        smem.rel[ri][lc] = (cok[ci] && ar[ri] >= 0) ? tot : 0.0f;
                    }
                }
            }
            lds_barrier();
            if (wave < nr * 2) {
                const int ri = wave >> 1;
                const int hg = wave & 1;
                const int g0 = col0 + hg * 32;
                if (g0 < m.N) {
                    const float v = mx_relu2c_f32(smem.rel[ri][hg * 32 + lane], m.limit,
                                                  m.inv_limit, m.relu2_round);
                    mx_quant32_wave_store(v, q_out, qs_out, (long)(r0 + ri), g0, lane, m);
                }
            }
        } else {
#pragma unroll
            for (int ci = 0; ci < kCols; ++ci) {
#pragma unroll
                for (int ri = 0; ri < MR; ++ri) {
                    const float tot = mx_sub8_sum(acc[ci][ri]);
                    if (kl == 0 && ri < nr && col_in[ci]) {
                        y[(long)(r0 + ri) * m.yr + col_n[ci]] =
                            (cok[ci] && ar[ri] >= 0) ? halo::f32_to_bf16(tot) : (uint16_t)0;
                    }
                }
            }
        }
        if (r0 + MR < hi) lds_barrier();
    }

    if (CH::on) halo_chain_done();
}

/* ---- Prefill Kernel (4 waves = 128 threads, 32x64 FP16 WMMA with coalesced LDS staging) -------
 *
 * Each 4-wave workgroup owns a 32x64 tile (BM=32 rows, BN=64 cols; each wave computes 2x1 WMMA
 * tiles = 32x16 outputs). All 128 threads cooperatively stage K=128 (4 MXFP4 groups) of:
 *   - W (64x64 B coalesced along K, 2 uint4 loads/thread -> zero 2 KiB stride L1 thrashing)
 *   - A (32x128 B coalesced along K, unpacked E4M3->FP16 ONCE cooperatively into bank-conflict-
 *     free LDS -> 4x-8x fewer E4M3 unpacks)
 * Next K=128 block is register-prefetched before the 16-WMMA inner loop to overlap DRAM with
 * tensor-core math. Rows <= 16 skip the second 16-row half (has_m1 == false) at zero overhead. */
constexpr int MX_WMMA_BN = 64;

__device__ __forceinline__ v16hf mx_u4x2_to_v16hf(uint4 a, uint4 b) {
    union { uint32_t u[8]; v16hf f; } q;
    q.u[0] = a.x; q.u[1] = a.y; q.u[2] = a.z; q.u[3] = a.w;
    q.u[4] = b.x; q.u[5] = b.y; q.u[6] = b.z; q.u[7] = b.w;
    return q.f;
}

template <int AGroup, int BM, bool RELU2_FP8 = false, class CH = HaloUnchained>
__global__ __launch_bounds__((BM == 64 ? 256 : 128), (BM == 64 ? 2 : 4)) void mx_moe_wmma_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    void* __restrict__ out_ptr, float* __restrict__ qs_out, MxMeta m) {
    static_assert(BM == 32 || BM == 64, "supported BM values");
    constexpr int NW = (BM == 64) ? 8 : 4;
    constexpr int kThreads = NW * 32;
    constexpr int kWLoads = (BM == 64) ? 1 : 2;
    constexpr int kAfRowVecs = 17; /* 16 uint4s + 1 padding -> 0 LDS bank conflicts */
    constexpr int kWRowVecs  = 5;  /* 4 uint4s + 1 padding  -> 0 LDS bank conflicts */
    if (CH::on) halo_chain_wait();

    __shared__ alignas(16) union {
        struct {
            uint4 af[BM][kAfRowVecs];      /* 8704 B (BM=32) / 17408 B (BM=64) */
            uint4 w[MX_WMMA_BN][kWRowVecs];/* 5120 B */
            float as[BM][4];               /*  512 B (BM=32) /  1024 B (BM=64) */
            uint32_t ws[MX_WMMA_BN];       /*  256 B */
        } st;
        float out[RELU2_FP8 ? BM : 1][RELU2_FP8 ? MX_WMMA_BN : 1];
    } smem;
    __shared__ int s_ar[BM];

    uint16_t* const y = (uint16_t*)out_ptr;
    uint8_t* const q_out = (uint8_t*)out_ptr;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wy = (BM == 64) ? (wave >> 2) : 0; /* 0..1 */
    const int wx = wave & 3;                     /* 0..3 */
    const int r_wave = wy * 32;
    const int h = lane >> 4, c = lane & 15;
    const int col0 = (int)blockIdx.x * MX_WMMA_BN;
    const int n = col0 + 16 * wx + c;

    if ((int)blockIdx.y >= m.experts) {
        if ((int)blockIdx.y == m.experts) {
            if constexpr (RELU2_FP8)
                mx_zero_tail_fp8<MX_WMMA_BN, kThreads>(q_out, qs_out, off, col0, tid, m);
            else
                mx_zero_tail<MX_WMMA_BN, kThreads>(y, off, col0, tid, m);
        }
        if (CH::on) halo_chain_done();
        return;
    }

    const int e = (int)blockIdx.y;
    const int lo = off[e], hi = off[e + 1];
    if (lo >= hi) {
        if (CH::on) halo_chain_done();
        return;
    }

    const bool col_in = n < m.N;
    const int cls = e & 1, kc = m.k[cls];
    const int fy = m.N / m.parts, fc = m.n[cls] / m.parts;
    const int within = col_in ? n % fy : 0;
    const bool cok = col_in && within < fc;

    const uint8_t* const wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1);
    const uint8_t* const sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1);

    /* Cooperative W loader pointers: 4 lanes/row read 64 contiguous bytes along K. */
    const int w_r0 = tid >> 2; /* 0..31 (BM=32) or 0..63 (BM=64) */
    const int w_g  = tid & 3;  /* 0..3 */
    const uint8_t* wrow_ld[kWLoads];
#pragma unroll
    for (int i = 0; i < kWLoads; ++i) {
        const int nc = col0 + i * 32 + w_r0;
        const bool ok_c = (nc < m.N) && ((nc % fy) < fc);
        const int wn_c = ok_c ? ((nc / fy) * fc + (nc % fy)) : 0;
        wrow_ld[i] = wbase + (long)wn_c * m.wrow[cls] + w_g * 16;
    }
    const uint8_t* srow_ld = nullptr;
    if (tid < MX_WMMA_BN) {
        const int nc = col0 + tid;
        const bool ok_c = (nc < m.N) && ((nc % fy) < fc);
        const int wn_c = ok_c ? ((nc / fy) * fc + (nc % fy)) : 0;
        srow_ld = sbase + (long)wn_c * m.srow[cls];
    }

    /* Cooperative A loader indices: 8 lanes/row read 128 contiguous bytes along K. */
    constexpr int kAHalf = BM / 2; /* 16 (BM=32) or 32 (BM=64) */
    const int a_r0 = tid >> 3;     /* 0..kAHalf-1 */
    const int a_c8 = tid & 7;      /* 0..7 */
    const int as_r = tid >> 2;     /* 0..BM-1 */
    const int as_g = tid & 3;      /* 0..3 */

    struct KStage {
        halo_u32x4 w[kWLoads];
        uint32_t ws;
        halo_u32x4 a[2];
        float as_v;
    };

    for (int r0 = lo; r0 < hi; r0 += BM) {
        const int re = min(r0 + BM, hi);
        const int nr = re - r0;
        const bool has_hi = (nr > kAHalf);
        const bool w_has_m0 = (nr > r_wave);
        const bool w_has_m1 = (nr > r_wave + 16);

        if (tid < BM) {
            const int r = r0 + tid;
            int t = -1;
            if (r < re) {
                const int sv = sorted[r];
                if (sv >= 0) {
                    const int cand = m.sorted_a ? r : sv / m.topk;
                    if (cand < m.Arows) t = cand;
                }
            }
            s_ar[tid] = t;
        }
        lds_barrier();

        const int ar_a0 = s_ar[a_r0];
        const int ar_a1 = has_hi ? s_ar[kAHalf + a_r0] : -1;
        const uint8_t* const ap_ld0 = ar_a0 >= 0 ? (aq + (long)ar_a0 * m.ar + a_c8 * 16) : nullptr;
        const uint8_t* const ap_ld1 = ar_a1 >= 0 ? (aq + (long)ar_a1 * m.ar + a_c8 * 16) : nullptr;
        const int ar_as = s_ar[as_r];

        auto load_k = [&](int kb, KStage& ks) __attribute__((always_inline)) {
            const int woff = kb >> 1;
#pragma unroll
            for (int i = 0; i < kWLoads; ++i) ks.w[i] = mx_ldg16(wrow_ld[i] + woff);
            ks.ws = 0x7f7f7f7fu;
            if (tid < MX_WMMA_BN) __builtin_memcpy(&ks.ws, srow_ld + (kb >> 5), 4);
            ks.a[0] = ap_ld0 ? mx_ldg16(ap_ld0 + kb) : halo_u32x4{ 0, 0, 0, 0 };
            ks.a[1] = (has_hi && ap_ld1) ? mx_ldg16(ap_ld1 + kb) : halo_u32x4{ 0, 0, 0, 0 };
            if constexpr (AGroup == 32) {
                ks.as_v = (ar_as >= 0) ? as[(long)ar_as * m.asr + (kb >> 5) + as_g] : 1.0f;
            } else {
                ks.as_v = (tid < BM && s_ar[tid] >= 0) ? as[(long)s_ar[tid] * m.asr + (kb >> 7)]
                                                       : 1.0f;
            }
        };

        auto unpack_store_k = [&](const KStage& ks) __attribute__((always_inline)) {
#pragma unroll
            for (int i = 0; i < kWLoads; ++i)
                smem.st.w[i * 32 + w_r0][w_g] =
                    make_uint4(ks.w[i][0], ks.w[i][1], ks.w[i][2], ks.w[i][3]);
            if (tid < MX_WMMA_BN) smem.st.ws[tid] = ks.ws;
            {
                uint32_t u0, u1, u2, u3;
                mx_e4m3x4_to_f16x4(ks.a[0][0], u0, u1);
                mx_e4m3x4_to_f16x4(ks.a[0][1], u2, u3);
                smem.st.af[a_r0][a_c8 * 2 + 0] = make_uint4(u0, u1, u2, u3);
                mx_e4m3x4_to_f16x4(ks.a[0][2], u0, u1);
                mx_e4m3x4_to_f16x4(ks.a[0][3], u2, u3);
                smem.st.af[a_r0][a_c8 * 2 + 1] = make_uint4(u0, u1, u2, u3);
            }
            if (has_hi) {
                uint32_t u0, u1, u2, u3;
                mx_e4m3x4_to_f16x4(ks.a[1][0], u0, u1);
                mx_e4m3x4_to_f16x4(ks.a[1][1], u2, u3);
                smem.st.af[kAHalf + a_r0][a_c8 * 2 + 0] = make_uint4(u0, u1, u2, u3);
                mx_e4m3x4_to_f16x4(ks.a[1][2], u0, u1);
                mx_e4m3x4_to_f16x4(ks.a[1][3], u2, u3);
                smem.st.af[kAHalf + a_r0][a_c8 * 2 + 1] = make_uint4(u0, u1, u2, u3);
            }
            if constexpr (AGroup == 32) {
                smem.st.as[as_r][as_g] = ks.as_v;
            } else {
                if (tid < BM) smem.st.as[tid][0] = ks.as_v;
            }
        };

        float total0[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        float total1[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

        KStage cur, nxt;
        load_k(0, cur);
        unpack_store_k(cur);
        lds_barrier();

        for (int kb = 0; kb < kc; kb += 128) {
            if (kb + 128 < kc) load_k(kb + 128, nxt);
            sched_barrier();

            if (w_has_m0) {
                const uint32_t exps = smem.st.ws[16 * wx + c];
#pragma unroll 1
                for (int g = 0; g < 4; ++g) {
                    const uint4 wv = smem.st.w[16 * wx + c][g];
                    const v16hf wf0 = mx_e2m1x16_to_v16hf(wv.x, wv.y);
                    const v16hf wf1 = mx_e2m1x16_to_v16hf(wv.z, wv.w);
                    const float sb = mx_e8m0((exps >> (8 * g)) & 0xFFu);
                    const int as_i = (AGroup == 32) ? g : 0;

                    float act0[8];
                    float amax0 = 0.0f;
#pragma unroll
                    for (int ee = 0; ee < 8; ++ee) {
                        act0[ee] = smem.st.as[r_wave + 2 * ee + h][as_i];
                        amax0 = fmaxf(amax0, act0[ee]);
                    }
                    v8f sub0;
                    if (__builtin_expect(__any(sb * amax0 > 1.0f), 0)) {
                        uint32_t fw[16];
                        mx_e2m1x8_to_f16x8(wv.x, fw[0], fw[1], fw[2], fw[3]);
                        mx_e2m1x8_to_f16x8(wv.y, fw[4], fw[5], fw[6], fw[7]);
                        mx_e2m1x8_to_f16x8(wv.z, fw[8], fw[9], fw[10], fw[11]);
                        mx_e2m1x8_to_f16x8(wv.w, fw[12], fw[13], fw[14], fw[15]);
#pragma unroll
                        for (int ee = 0; ee < 8; ++ee) {
                            const int r = r_wave + 2 * ee + h;
                            float s = 0.0f;
#pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                const uint4 av = smem.st.af[r][g * 4 + p];
                                const uint32_t a[4] = { av.x, av.y, av.z, av.w };
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    s = __fmaf_rn(mx_f16_lo(a[q]), mx_f16_lo(fw[4 * p + q]), s);
                                    s = __fmaf_rn(mx_f16_hi(a[q]), mx_f16_hi(fw[4 * p + q]), s);
                                }
                            }
                            sub0[ee] = s;
                        }
                    } else {
                        const v16hf af0 = mx_u4x2_to_v16hf(smem.st.af[r_wave + c][g * 4 + 0],
                                                           smem.st.af[r_wave + c][g * 4 + 1]);
                        const v16hf af1 = mx_u4x2_to_v16hf(smem.st.af[r_wave + c][g * 4 + 2],
                                                           smem.st.af[r_wave + c][g * 4 + 3]);
                        sub0 = halo::mma(af1, wf1, halo::mma(af0, wf0, (v8f)(0.0f)));
                    }
#pragma unroll
                    for (int ee = 0; ee < 8; ++ee) total0[ee] += (sub0[ee] * act0[ee]) * sb;

                    if (w_has_m1) {
                        float act1[8];
                        float amax1 = 0.0f;
#pragma unroll
                        for (int ee = 0; ee < 8; ++ee) {
                            act1[ee] = smem.st.as[r_wave + 16 + 2 * ee + h][as_i];
                            amax1 = fmaxf(amax1, act1[ee]);
                        }
                        v8f sub1;
                        if (__builtin_expect(__any(sb * amax1 > 1.0f), 0)) {
                            uint32_t fw[16];
                            mx_e2m1x8_to_f16x8(wv.x, fw[0], fw[1], fw[2], fw[3]);
                            mx_e2m1x8_to_f16x8(wv.y, fw[4], fw[5], fw[6], fw[7]);
                            mx_e2m1x8_to_f16x8(wv.z, fw[8], fw[9], fw[10], fw[11]);
                            mx_e2m1x8_to_f16x8(wv.w, fw[12], fw[13], fw[14], fw[15]);
#pragma unroll
                            for (int ee = 0; ee < 8; ++ee) {
                                const int r = r_wave + 16 + 2 * ee + h;
                                float s = 0.0f;
#pragma unroll
                                for (int p = 0; p < 4; ++p) {
                                    const uint4 av = smem.st.af[r][g * 4 + p];
                                    const uint32_t a[4] = { av.x, av.y, av.z, av.w };
#pragma unroll
                                    for (int q = 0; q < 4; ++q) {
                                        s = __fmaf_rn(mx_f16_lo(a[q]), mx_f16_lo(fw[4 * p + q]), s);
                                        s = __fmaf_rn(mx_f16_hi(a[q]), mx_f16_hi(fw[4 * p + q]), s);
                                    }
                                }
                                sub1[ee] = s;
                            }
                        } else {
                            const v16hf af0 = mx_u4x2_to_v16hf(
                                smem.st.af[r_wave + 16 + c][g * 4 + 0],
                                smem.st.af[r_wave + 16 + c][g * 4 + 1]);
                            const v16hf af1 = mx_u4x2_to_v16hf(
                                smem.st.af[r_wave + 16 + c][g * 4 + 2],
                                smem.st.af[r_wave + 16 + c][g * 4 + 3]);
                            sub1 = halo::mma(af1, wf1, halo::mma(af0, wf0, (v8f)(0.0f)));
                        }
#pragma unroll
                        for (int ee = 0; ee < 8; ++ee) total1[ee] += (sub1[ee] * act1[ee]) * sb;
                    }
                }
            }

            if (kb + 128 < kc) {
                lds_barrier();
                unpack_store_k(nxt);
                lds_barrier();
            }
        }

        if constexpr (RELU2_FP8) {
            lds_barrier();
            if (w_has_m0) {
#pragma unroll
                for (int ee = 0; ee < 8; ++ee) {
                    const int lr = r_wave + 2 * ee + h;
                    if (lr < nr) {
                        smem.out[lr][16 * wx + c] = (cok && s_ar[lr] >= 0) ? total0[ee] : 0.0f;
                    }
                    if (w_has_m1 && lr + 16 < nr) {
                        smem.out[lr + 16][16 * wx + c] =
                            (cok && s_ar[lr + 16] >= 0) ? total1[ee] : 0.0f;
                    }
                }
            }
            lds_barrier();
            const int total_pairs = nr * 2;
            for (int idx = wave; idx < total_pairs; idx += NW) {
                const int lr = idx >> 1;
                const int gp = idx & 1;
                const int gc = col0 + gp * 32;
                if (gc < m.N) {
                    const float v = mx_relu2c_f32(smem.out[lr][gp * 32 + lane], m.limit,
                                                  m.inv_limit, m.relu2_round);
                    mx_quant32_wave_store(v, q_out, qs_out, (long)(r0 + lr), gc, lane, m);
                }
            }
            if (r0 + BM < hi) lds_barrier();
        } else {
            if (w_has_m0) {
#pragma unroll
                for (int ee = 0; ee < 8; ++ee) {
                    const int lr = r_wave + 2 * ee + h;
                    if (lr < nr && col_in) {
                        y[(long)(r0 + lr) * m.yr + n] =
                            (cok && s_ar[lr] >= 0) ? halo::f32_to_bf16(total0[ee]) : (uint16_t)0;
                    }
                    if (w_has_m1 && lr + 16 < nr && col_in) {
                        y[(long)(r0 + lr + 16) * m.yr + n] =
                            (cok && s_ar[lr + 16] >= 0) ? halo::f32_to_bf16(total1[ee])
                                                        : (uint16_t)0;
                    }
                }
            }
            if (r0 + BM < hi) lds_barrier();
        }
    }

    if (CH::on) halo_chain_done();
}

int mx_table(const RadTensor* t, uint32_t dtype, int bits, long experts, long n, long k,
             long* step, int* row) {
    if (!t || !t->data || t->rank != 3 || t->dtype != dtype || t->shape[0] < experts ||
        t->shape[1] != n || t->shape[2] != k || t->stride[2] != 1 || t->stride[1] < k ||
        (t->stride[1] * bits) % 8 || t->stride[1] * bits / 8 > INT_MAX)
        return HALO_NO(RAD_E_SHAPE);
    if (t->stride[0] && (t->stride[0] < n * t->stride[1] || (t->stride[0] * bits) % 8))
        return HALO_NO(RAD_E_STRIDE);
    *step = t->stride[0] * bits / 8;
    *row = (int)(t->stride[1] * bits / 8);
    return RAD_OK;
}

int mx_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return HALO_NO(RAD_E_INVAL);
    const RadTensor* aq = rad_arg_in(a, 0);
    const RadTensor* as = rad_arg_in(a, 1);
    const RadTensor* sorted = rad_arg_in(a, 4);
    const RadTensor* off = rad_arg_in(a, 5);
    const RadTensor* y = rad_arg_in(a, 8);
    if (!aq || !as || !sorted || !off || !y) return HALO_NO(RAD_E_INVAL);
    MxMeta m{};
    const long n0 = halo_geti_or(a, "N", 0), k0 = halo_geti_or(a, "K", 0);
    const long nn[2] = { n0, halo_geti_or(a, "N_odd", n0) },
               kk[2] = { k0, halo_geti_or(a, "K_odd", k0) };
    const long ne = halo_geti_or(a, "n_expert", 0), top = halo_geti_or(a, "top_k", 0),
               parts = halo_geti_or(a, "parts", 1);
    if (ne < 2 || ne > 512 || top < 1 || top > 32 || parts < 1 || parts > INT_MAX ||
        halo_geti_or(a, "group", 0) != 128)
        return HALO_NO(RAD_E_SHAPE);
    if (halo_geti_or(a, "no_zero_tail", 0) != 0) return HALO_NO(RAD_E_UNSUPPORTED);
    const RadTensor* w[2] = { rad_arg_in(a, 2), rad_arg_in(a, 6) };
    const RadTensor* s[2] = { rad_arg_in(a, 3), rad_arg_in(a, 7) };
    for (int q = 0; q < 2; ++q) {
        if (nn[q] < 1 || nn[q] > INT_MAX - 16 || kk[q] < 128 || kk[q] > INT_MAX || kk[q] % 128 ||
            nn[q] % parts)
            return HALO_NO(RAD_E_SHAPE);
        m.n[q] = (int)nn[q];
        m.k[q] = (int)kk[q];
        int rc = mx_table(w[q], RAD_FP4E2M1, 4, (ne + 1 - q) / 2, nn[q], kk[q], &m.wstep[q],
                          &m.wrow[q]);
        if (rc < 0) return rc;
        const uint32_t dt = s[q] ? s[q]->dtype : 0;
        if (dt != RAD_U8 && dt != RAD_E8M0) return HALO_NO(RAD_E_DTYPE);
        rc = mx_table(s[q], dt, 8, (ne + 1 - q) / 2, nn[q], kk[q] / 32, &m.sstep[q], &m.srow[q]);
        if (rc < 0) return rc;
    }
    m.N = (int)std::max(nn[0], nn[1]);
    m.K = (int)std::max(kk[0], kk[1]);
    if (aq->dtype != RAD_F8E4M3 || as->dtype != RAD_F32 || y->dtype != RAD_BF16 ||
        sorted->dtype != RAD_I32 || off->dtype != RAD_I32)
        return HALO_NO(RAD_E_DTYPE);
    const long a_group = halo_geti_or(a, "a_group", 128);
    if (a_group != 128 && a_group != 32) return HALO_NO(RAD_E_SHAPE);
    const long as_cols = m.K / a_group;
    if (aq->rank != 2 || aq->shape[0] > INT_MAX || aq->shape[1] != m.K || aq->stride[1] != 1 ||
        aq->stride[0] < m.K || as->rank != 2 || as->shape[0] != aq->shape[0] ||
        as->shape[1] != as_cols || as->stride[1] != 1 || as->stride[0] < as_cols ||
        y->rank != 2 || y->shape[0] < 1 || y->shape[0] > INT_MAX || y->shape[1] != m.N ||
        y->stride[1] != 1 || y->stride[0] < m.N || sorted->rank != 1 || sorted->stride[0] != 1 ||
        sorted->shape[0] < y->shape[0] || off->rank != 1 || off->stride[0] != 1 ||
        off->shape[0] < ne + 1)
        return HALO_NO(RAD_E_SHAPE);
    const char* ord = halo_gets(a, "a_order");
    if (!ord || (std::strcmp(ord, "token") && std::strcmp(ord, "sorted"))) return HALO_NO(RAD_E_INVAL);
    m.sorted_a = !std::strcmp(ord, "sorted");
    m.T = (int)y->shape[0];
    m.Arows = (int)aq->shape[0];
    if (m.T % top || m.Arows < (m.sorted_a ? m.T : m.T / top)) return HALO_NO(RAD_E_SHAPE);
    m.experts = (int)ne;
    m.topk = (int)top;
    m.parts = (int)parts;
    m.ar = aq->stride[0];
    m.asr = as->stride[0];
    m.yr = y->stride[0];

    const bool chain = halo_geti_or(a, "chain", 0) != 0;

    /* Decode / small-batch regime: average rows per expert <= ~2 (covers T=1..1024 at 512 experts,
     * including single-stream decode T=10, MTP-7 verify T=80, and batched decode). */
    const bool use_decode = (m.T <= std::max(512, 2 * m.experts));
    if (use_decode) {
        const int exp_rows = std::min(m.experts, m.T);
        const bool wide_lds = (m.N >= 2048 && m.K <= 1024);
        if (wide_lds) {
            const long gx = ((long)m.N + 63) / 64;
            const long gy = (long)exp_rows + 1;
            if (gx < 1 || gx > 2147483647L || gy < 1 || gy > 65535L) return HALO_NO(RAD_E_SHAPE);
            const dim3 grid((unsigned)gx, (unsigned)gy);
#define HALO_MX_W1(AG)                                                                             \
    return HALO_EMIT(                                                                              \
        stream,                                                                                    \
        (chain ? mx_moe_decode_w1_lds_kernel<AG, false, r4dchain>                                  \
               : mx_moe_decode_w1_lds_kernel<AG, false, HaloUnchained>),                           \
        grid, dim3(256), 0, (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,          \
        s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,       \
        (void*)y->data, (float*)nullptr, m)
            if (a_group == 32) HALO_MX_W1(32);
            HALO_MX_W1(128);
#undef HALO_MX_W1
        }
        const bool narrow_n = (m.N <= 1024);
        const int bn = narrow_n ? 16 : 32;
        const long gx = ((long)m.N + bn - 1) / bn;
        const long gy = (long)exp_rows + 1;
        if (gx < 1 || gx > 2147483647L || gy < 1 || gy > 65535L) return HALO_NO(RAD_E_SHAPE);
        const dim3 grid((unsigned)gx, (unsigned)gy);
#define HALO_MX_DEC(AG, BN_, KL_)                                                                  \
    return HALO_EMIT(                                                                              \
        stream,                                                                                    \
        (chain ? mx_moe_decode_kernel<AG, BN_, KL_, 4, false, r4dchain>                            \
               : mx_moe_decode_kernel<AG, BN_, KL_, 4, false, HaloUnchained>),                     \
        grid, dim3(128), 0, (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,          \
        s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,       \
        (void*)y->data, (float*)nullptr, m)
        if (a_group == 32) {
            if (narrow_n) HALO_MX_DEC(32, 16, 16);
            HALO_MX_DEC(32, 32, 8);
        } else {
            if (narrow_n) HALO_MX_DEC(128, 16, 16);
            HALO_MX_DEC(128, 32, 8);
        }
#undef HALO_MX_DEC
    }

    const long gx = ((long)m.N + MX_WMMA_BN - 1) / MX_WMMA_BN;
    const long gy = (long)m.experts + 1;
    if (gx < 1 || gx > 2147483647L || gy < 1 || gy > 65535L) return HALO_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)gx, (unsigned)gy);
    const bool use_bm64 = (m.T > 20 * m.experts && m.N <= 1024);
#define HALO_MX_WMMA(AG, BM_)                                                                      \
    return HALO_EMIT(                                                                              \
        stream,                                                                                    \
        (chain ? mx_moe_wmma_kernel<AG, BM_, false, r4dchain>                                      \
               : mx_moe_wmma_kernel<AG, BM_, false, HaloUnchained>),                               \
        grid, dim3((BM_) == 64 ? 256 : 128), 0, (const uint8_t*)aq->data, (const float*)as->data,  \
        w[0]->data, s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,                  \
        (const int*)off->data, (void*)y->data, (float*)nullptr, m)
    if (a_group == 32) {
        if (use_bm64) HALO_MX_WMMA(32, 64);
        HALO_MX_WMMA(32, 32);
    } else {
        if (use_bm64) HALO_MX_WMMA(128, 64);
        HALO_MX_WMMA(128, 32);
    }
#undef HALO_MX_WMMA
}

int mx_body_relu2_fp8(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 10) return HALO_NO(RAD_E_INVAL);
    const RadTensor* aq = rad_arg_in(a, 0);
    const RadTensor* as = rad_arg_in(a, 1);
    const RadTensor* sorted = rad_arg_in(a, 4);
    const RadTensor* off = rad_arg_in(a, 5);
    const RadTensor* q = rad_arg_in(a, 8);
    const RadTensor* qs = rad_arg_in(a, 9);
    if (!aq || !as || !sorted || !off || !q || !qs) return HALO_NO(RAD_E_INVAL);
    MxMeta m{};
    const long n0 = halo_geti_or(a, "N", 0), k0 = halo_geti_or(a, "K", 0);
    const long nn[2] = { n0, halo_geti_or(a, "N_odd", n0) },
               kk[2] = { k0, halo_geti_or(a, "K_odd", k0) };
    const long ne = halo_geti_or(a, "n_expert", 0), top = halo_geti_or(a, "top_k", 0),
               parts = halo_geti_or(a, "parts", 1);
    if (ne < 2 || ne > 512 || top < 1 || top > 32 || parts != 1 ||
        halo_geti_or(a, "group", 0) != 128)
        return HALO_NO(RAD_E_SHAPE);
    if (halo_geti_or(a, "no_zero_tail", 0) != 0) return HALO_NO(RAD_E_UNSUPPORTED);
    const long a_group = halo_geti_or(a, "a_group", 128);
    if (a_group != 128 && a_group != 32) return HALO_NO(RAD_E_SHAPE);
    if (halo_geti_or(a, "out_group", 32) != 32) return HALO_NO(RAD_E_SHAPE);
    const double limit = halo_getf(a, "limit", 0.0);
    if (!std::isfinite(limit) || !(limit > 0.0)) return HALO_NO(RAD_E_SHAPE);
    m.limit = (float)limit;
    int ex = 0;
    m.inv_limit = std::frexp(m.limit, &ex) == 0.5f && ex > -125 && ex < 126
                      ? std::ldexp(1.0f, 1 - ex)
                      : 0.0f;
    m.relu2_round = halo_geti_or(a, "round", 1) != 0 ? 1 : 0;
    m.ue8m0 = halo_geti_or(a, "ue8m0", 1) != 0 ? 1 : 0;

    const RadTensor* w[2] = { rad_arg_in(a, 2), rad_arg_in(a, 6) };
    const RadTensor* s[2] = { rad_arg_in(a, 3), rad_arg_in(a, 7) };
    for (int qi = 0; qi < 2; ++qi) {
        if (nn[qi] < 1 || nn[qi] > INT_MAX - 16 || kk[qi] < 128 || kk[qi] > INT_MAX ||
            kk[qi] % 128)
            return HALO_NO(RAD_E_SHAPE);
        m.n[qi] = (int)nn[qi];
        m.k[qi] = (int)kk[qi];
        int rc = mx_table(w[qi], RAD_FP4E2M1, 4, (ne + 1 - qi) / 2, nn[qi], kk[qi], &m.wstep[qi],
                          &m.wrow[qi]);
        if (rc < 0) return rc;
        const uint32_t dt = s[qi] ? s[qi]->dtype : 0;
        if (dt != RAD_U8 && dt != RAD_E8M0) return HALO_NO(RAD_E_DTYPE);
        rc = mx_table(s[qi], dt, 8, (ne + 1 - qi) / 2, nn[qi], kk[qi] / 32, &m.sstep[qi],
                      &m.srow[qi]);
        if (rc < 0) return rc;
    }
    m.N = (int)std::max(nn[0], nn[1]);
    m.K = (int)std::max(kk[0], kk[1]);
    if (m.N % 32) return HALO_NO(RAD_E_SHAPE);
    if (aq->dtype != RAD_F8E4M3 || as->dtype != RAD_F32 || q->dtype != RAD_F8E4M3 ||
        qs->dtype != RAD_F32 || sorted->dtype != RAD_I32 || off->dtype != RAD_I32)
        return HALO_NO(RAD_E_DTYPE);
    const long as_cols = m.K / a_group;
    if (aq->rank != 2 || aq->shape[0] > INT_MAX || aq->shape[1] != m.K || aq->stride[1] != 1 ||
        aq->stride[0] < m.K || as->rank != 2 || as->shape[0] != aq->shape[0] ||
        as->shape[1] != as_cols || as->stride[1] != 1 || as->stride[0] < as_cols ||
        q->rank != 2 || q->shape[0] < 1 || q->shape[0] > INT_MAX || q->shape[1] != m.N ||
        q->stride[1] != 1 || q->stride[0] < m.N || qs->rank != 2 || qs->shape[0] != q->shape[0] ||
        qs->shape[1] != m.N / 32 || qs->stride[1] != 1 || qs->stride[0] < m.N / 32 ||
        sorted->rank != 1 || sorted->stride[0] != 1 || sorted->shape[0] < q->shape[0] ||
        off->rank != 1 || off->stride[0] != 1 || off->shape[0] < ne + 1)
        return HALO_NO(RAD_E_SHAPE);
    const char* ord = halo_gets(a, "a_order");
    if (!ord || (std::strcmp(ord, "token") && std::strcmp(ord, "sorted"))) return HALO_NO(RAD_E_INVAL);
    m.sorted_a = !std::strcmp(ord, "sorted");
    m.T = (int)q->shape[0];
    m.Arows = (int)aq->shape[0];
    if (m.T % top || m.Arows < (m.sorted_a ? m.T : m.T / top)) return HALO_NO(RAD_E_SHAPE);
    m.experts = (int)ne;
    m.topk = (int)top;
    m.parts = 1;
    m.ar = aq->stride[0];
    m.asr = as->stride[0];
    m.yr = q->stride[0];
    m.qsr = qs->stride[0];

    const bool chain = halo_geti_or(a, "chain", 0) != 0;
    const bool use_decode = (m.T <= std::max(512, 2 * m.experts));
    if (use_decode) {
        const int exp_rows = std::min(m.experts, m.T);
        const bool wide_lds = (m.N >= 2048 && m.K <= 1024);
        if (wide_lds) {
            const long gx = ((long)m.N + 63) / 64;
            const long gy = (long)exp_rows + 1;
            if (gx < 1 || gx > 2147483647L || gy < 1 || gy > 65535L) return HALO_NO(RAD_E_SHAPE);
            const dim3 grid((unsigned)gx, (unsigned)gy);
#define HALO_MX_W1_R(AG)                                                                           \
    return HALO_EMIT(                                                                              \
        stream,                                                                                    \
        (chain ? mx_moe_decode_w1_lds_kernel<AG, true, r4dchain>                                   \
               : mx_moe_decode_w1_lds_kernel<AG, true, HaloUnchained>),                            \
        grid, dim3(256), 0, (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,          \
        s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,       \
        (void*)q->data, (float*)qs->data, m)
            if (a_group == 32) HALO_MX_W1_R(32);
            HALO_MX_W1_R(128);
#undef HALO_MX_W1_R
        }
        const long gx = ((long)m.N + 31) / 32;
        const long gy = (long)exp_rows + 1;
        if (gx < 1 || gx > 2147483647L || gy < 1 || gy > 65535L) return HALO_NO(RAD_E_SHAPE);
        const dim3 grid((unsigned)gx, (unsigned)gy);
#define HALO_MX_DEC_R(AG)                                                                          \
    return HALO_EMIT(                                                                              \
        stream,                                                                                    \
        (chain ? mx_moe_decode_kernel<AG, 32, 8, 4, true, r4dchain>                                \
               : mx_moe_decode_kernel<AG, 32, 8, 4, true, HaloUnchained>),                         \
        grid, dim3(128), 0, (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,          \
        s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,       \
        (void*)q->data, (float*)qs->data, m)
        if (a_group == 32) HALO_MX_DEC_R(32);
        HALO_MX_DEC_R(128);
#undef HALO_MX_DEC_R
    }

    const long gx = ((long)m.N + MX_WMMA_BN - 1) / MX_WMMA_BN;
    const long gy = (long)m.experts + 1;
    if (gx < 1 || gx > 2147483647L || gy < 1 || gy > 65535L) return HALO_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)gx, (unsigned)gy);
#define HALO_MX_WMMA_R(AG)                                                                         \
    return HALO_EMIT(                                                                              \
        stream,                                                                                    \
        (chain ? mx_moe_wmma_kernel<AG, 32, true, r4dchain>                                        \
               : mx_moe_wmma_kernel<AG, 32, true, HaloUnchained>),                                 \
        grid, dim3(128), 0, (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,          \
        s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,       \
        (void*)q->data, (float*)qs->data, m)
    if (a_group == 32) HALO_MX_WMMA_R(32);
    HALO_MX_WMMA_R(128);
#undef HALO_MX_WMMA_R
}

}  // namespace

extern "C" int halo_rad_moe_mxfp4(const RadArgs* a, RadStream stream) { return mx_body(a, stream); }
extern "C" int halo_rad_moe_mxfp4_relu2_fp8(const RadArgs* a, RadStream stream) {
    return mx_body_relu2_fp8(a, stream);
}
