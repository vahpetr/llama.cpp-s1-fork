/* r4d_nemochonk_elem_bf16.hip -- NemoChonk-Nano's (mistrallarge5) elementwise ops on bf16 rows:
 *
 *   relu2_clamped   y = max(limit tanh(x / limit), 0)^2, the experts' and dense FFN's activation
 *   wres_read       y = sum_k round(sigmoid(r_k)) s_k over the packed wide-residual streams
 *   wres_write      s_k = round(round(s_k gamma_k) + U beta_k), in place
 *
 * The arithmetic and every rounding point are libref's (ref_elementwise.cpp ref_relu2_clamped,
 * ref_wres.cpp), in the same order: libr4d builds -ffp-contract=off, so `acc + f * s` is a multiply
 * then an add, as there. What is not bit-for-bit is the transcendental: libm's tanhf / the host
 * exp against the device's tanhf / expf, each within an ulp or two of f32. Every one of them is
 * rounded to bf16 before it is used (the wres coefficients, relu2's clamp with `round`) or feeds
 * one bf16 rounding (relu2 without `round`), so the outputs agree but for the rare value an f32
 * ulp pushes across a bf16 rounding boundary: one bf16 ulp at most, which r4d_selftest allows. On
 * gfx1201 every case it runs (NemoChonk's widths, ragged widths, +-inf, NaN, values at and past
 * the clamp) came out bit-identical to libref.
 *
 * All three are memory-bound row ops; nothing here is worth a matrix core. Each thread owns eight
 * consecutive columns of one row when every row pitch and base allows a 16-byte access (the
 * model's widths -- 3072, 4096, 12288 -- always do), else one column. The grid is flat over
 * (row, column group) with a grid-stride loop, so a routed step's 10 x tokens rows (past
 * gridDim.y's 65535) need no second form.
 *
 * The wide-residual coefficients are per-layer constants (spec skeleton.md §3): one logit a stream,
 * at most 8 streams, read and turned into a bf16-rounded factor by each thread -- three to sixteen
 * transcendentals against a row of 3 x 3072 loads is noise, and it keeps the launch a single
 * kernel with no scratch.
 */
#include <hip/hip_runtime.h>

#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_fwht.h"
#include "r4d_q8.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxStreams = 8;   /* ref_wres.cpp's kMaxStreams */

typedef __attribute__((address_space(1))) const r4d_u32x4* nm_gu4;
typedef __attribute__((address_space(1))) r4d_u32x4*       nm_gu4w;
typedef float nm_f4a16 __attribute__((ext_vector_type(4), aligned(16)));
typedef __attribute__((address_space(1))) const nm_f4a16*  nm_gf4;

__device__ __forceinline__ float nm_vldg_f32(const float* p) {
    uint32_t zv = 0u;
    asm("" : "+v"(zv));
    const uint32_t u = *(const __attribute__((address_space(1))) uint32_t*)(p + zv);
    return __uint_as_float(__builtin_amdgcn_readfirstlane(u));
}
__device__ __forceinline__ uint16_t nm_vldg_u16(const uint16_t* p) {
    uint32_t zv = 0u;
    asm("" : "+v"(zv));
    return (uint16_t)__builtin_amdgcn_readfirstlane(
        (uint32_t)(*(const __attribute__((address_space(1))) uint16_t*)(p + zv)));
}

struct NmFastDiv {
    uint32_t d, mul, sh;
};

inline NmFastDiv nm_make_div(uint32_t d) {
    if (d <= 1u) return NmFastDiv{ 1u, 0u, 0u };
    if ((d & (d - 1u)) == 0u) return NmFastDiv{ d, 0u, (uint32_t)__builtin_ctz(d) };
    const uint32_t l = (uint32_t)(32 - __builtin_clz(d - 1u));
    const uint32_t m = (uint32_t)((((1ULL << l) - (uint64_t)d) << 32) / (uint64_t)d) + 1u;
    return NmFastDiv{ d, m, l - 1u };
}

__device__ __forceinline__ void nm_divmod(long g0, long total_groups, NmFastDiv fd,
                                          long& r, long& kb) {
    if (fd.mul == 0u) {
        r = g0 >> fd.sh;
        kb = g0 & (long)(fd.d - 1u);
    } else if (total_groups <= 0xffffffffL) {
        const uint32_t x = (uint32_t)g0;
        const uint32_t t = __umulhi(x, fd.mul);
        const uint32_t q = (t + ((x - t) >> 1)) >> fd.sh;
        r = (long)q;
        kb = (long)(x - q * fd.d);
    } else {
        r = g0 / (long)fd.d;
        kb = g0 - r * (long)fd.d;
    }
}

__device__ __forceinline__ float nm_ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    const uint32_t bits = __float_as_uint(raw);
    uint32_t e = (bits + 0x7fffffu) & 0x7f800000u;
    if (e > 0x7f000000u) e = 0x7f000000u;
    return __uint_as_float(e);
}

__device__ __forceinline__ float nm_ue8m0_inv(float sc) {
    const uint32_t sb = __float_as_uint(sc);
    return __uint_as_float(sb == 0x7f000000u ? 0x00400000u : (0x7f000000u - sb));
}

__device__ __forceinline__ float nm_fast_tanh_pos(float x) {
    const float e = __builtin_amdgcn_exp2f(x * (-2.8853900817779268147f));
    const float big_t = (1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e);
    return x < 0.004f ? x : big_t;
}

__device__ __forceinline__ float nm_fast_sigm(float x) {
    return __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-x * 1.4426950408889634074f));
}

__device__ __forceinline__ float nm_wave_max(float v) {
    v = fmaxf(v, r4d_xor_lane<16>(v));
    v = fmaxf(v, r4d_xor_lane<8>(v));
    v = fmaxf(v, r4d_xor_lane<4>(v));
    v = fmaxf(v, r4d_xor_lane<2>(v));
    v = fmaxf(v, r4d_xor_lane<1>(v));
    return v;
}

template <int NW>
__device__ __forceinline__ float nm_block_sum(float v, float* lds) {
    v = r4d_wave_sum(v);
    const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5;
    if (lane == 0) lds[wave] = v;
    lds_barrier();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < NW; ++w) s += lds[w];
    return s;
}

/* bf16 rounding exactly as the host's rad_f32_to_bf16 (st_dt): nearest even, a NaN kept NaN. */
__device__ __forceinline__ uint16_t rne(float f) { return (uint16_t)(bf16_hi_rne_nan(f) >> 16); }
__device__ __forceinline__ float bf(uint16_t h) { return bf16_to_f32(h); }
__device__ __forceinline__ float rnd(float f) { return bf(rne(f)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

/* A coefficient operand (logit) as f32: f32 or bf16 storage, element k at stride `st`.
 * Uses vector-path loads + readfirstlane so chained kernels stay free of non-karg scalar loads. */
__device__ __forceinline__ float coef(const void* p, int bf16, long st, int k) {
    return bf16 ? bf(nm_vldg_u16((const uint16_t*)p + (long)k * st))
                : nm_vldg_f32((const float*)p + (long)k * st);
}

/* ================================================================== relu2_clamped */
/* `inv` is 1 / limit when that is exact (limit a power of two, the model's 16), where x * inv is
 * x / limit to the bit and a multiply instead of a correctly rounded division; 0 otherwise. */
template <bool EXACT_INV, bool ROUND>
__device__ __forceinline__ float relu2c_t(float v, float limit, float inv) {
    const float vp = (v <= 0.0f) ? 0.0f : v;
    const float x = EXACT_INV ? (vp * inv) : (vp / limit);
    float t = limit * nm_fast_tanh_pos(x);
    if constexpr (ROUND) t = bf16w_hi(bf16_hi_rne_nan(t));
    return t * t;
}

__device__ __forceinline__ float relu2c_ex(float v, float limit, float inv, bool exact_inv,
                                           int round) {
    const float vp = (v <= 0.0f) ? 0.0f : v;
    const float x = exact_inv ? (vp * inv) : (vp / limit);
    float t = limit * nm_fast_tanh_pos(x);
    if (round) t = bf16w_hi(bf16_hi_rne_nan(t));
    return t * t;
}

template <int V, class CH>
__global__ __launch_bounds__(kThreads) void relu2_clamped_kernel(
    const uint16_t* x, uint16_t* y, long rows, long n, long xld,
    long yld, float limit, float inv, int round) {
    if (CH::on) r4d_chain_wait_vec();
    const long groups = n / V, total = rows * groups;
    const bool exact_inv = (inv != 0.0f);
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < total;
         i += (long)gridDim.x * kThreads) {
        const long r = i / groups, c = (i - r * groups) * V;
        if constexpr (V == 8) {
            const r4d_u32x4 in = *(nm_gu4)(const void*)(x + r * xld + c);
            r4d_u32x4 o;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float lo = relu2c_ex(bf16w_lo(in[q]), limit, inv, exact_inv, round);
                const float hi = relu2c_ex(bf16w_hi(in[q]), limit, inv, exact_inv, round);
                o[q] = bf16x2_rne_nan(lo, hi);
            }
            *(nm_gu4w)(void*)(y + r * yld + c) = o;
        } else {
            y[r * yld + c] = rne(relu2c_ex(bf(x[r * xld + c]), limit, inv, exact_inv, round));
        }
    }
    if (CH::on) r4d_chain_done();
}

/* ================================================================== relu2_clamped_quant_fp8 (g=32) */
/* Fast path (V8 = true): four lanes per 32-column group, eight bf16 elements a lane (16-byte
 * loads, 8-byte FP8 stores, eight groups per wave32, only two XOR shuffles for group amax).
 * Fallback (V8 = false): eight lanes per 32-column group, four elements a lane, for 4-byte
 * aligned pitches. Zero LDS, flat grid-stride over (row, group_32). */
template <bool UE8M0, bool V8, class CH>
__global__ __launch_bounds__(kThreads) void relu2_clamped_quant_fp8_g32_kernel(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint16_t* __restrict__ y, const int32_t* __restrict__ active_rows, long rows, NmFastDiv ng_div,
    long xld, long qld, long sld, long yld, float limit, float inv, int round,
    int xvec, int yvec) {
    if (CH::on) r4d_chain_wait();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t sub = V8 ? (lane >> 2) : (lane >> 3);
    const uint32_t slane = V8 ? (lane & 3u) : (lane & 7u);
    constexpr uint32_t kGpw = V8 ? 8u : 4u;
    constexpr uint32_t groups_per_block = (kThreads / 32u) * kGpw;
    long lim = rows;
    if (active_rows) {
        const long ar = (long)(*active_rows);
        lim = ar <= 0 ? 0 : (ar < rows ? ar : rows);
    }
    const long total_groups = lim * (long)ng_div.d;
    const bool exact_inv = (inv != 0.0f);
    for (long g0 = (long)blockIdx.x * groups_per_block + (long)((threadIdx.x >> 5) * kGpw + sub);
         g0 < total_groups; g0 += (long)gridDim.x * groups_per_block) {
        long r, kb;
        nm_divmod(g0, total_groups, ng_div, r, kb);
        if constexpr (V8) {
            const long c0 = kb * 32 + (long)slane * 8;
            const r4d_u32x4 in = *(nm_gu4)(const void*)(x + r * xld + c0);
            float xf[8];
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                xf[2 * q4] = bf16w_lo(in[q4]);
                xf[2 * q4 + 1] = bf16w_hi(in[q4]);
            }
            const bool any_pos = !(xf[0] <= 0.0f) || !(xf[1] <= 0.0f) || !(xf[2] <= 0.0f) ||
                                 !(xf[3] <= 0.0f) || !(xf[4] <= 0.0f) || !(xf[5] <= 0.0f) ||
                                 !(xf[6] <= 0.0f) || !(xf[7] <= 0.0f);
            const uint32_t sg_mask = 0xfu << (sub * 4u);
            if ((__builtin_amdgcn_ballot_w32(any_pos) & sg_mask) == 0u) {
                if (y) {
                    uint16_t* yr = y + r * yld + c0;
                    if (yvec) {
                        *(nm_gu4w)(void*)yr = r4d_u32x4{ 0u, 0u, 0u, 0u };
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) yr[j] = 0u;
                    }
                }
                if (slane == 0) s[r * sld + kb] = 1.0f;
                *reinterpret_cast<uint2*>(q + r * qld + c0) = make_uint2(0u, 0u);
                continue;
            }
            uint32_t ho_p[4];
            float v[8];
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                const uint32_t h0 = bf16_hi_rne_nan(relu2c_ex(xf[2 * q4], limit, inv, exact_inv, round));
                const uint32_t h1 = bf16_hi_rne_nan(relu2c_ex(xf[2 * q4 + 1], limit, inv, exact_inv, round));
                ho_p[q4] = bf16_pack_hi(h0, h1);
                v[2 * q4] = bf16w_hi(h0);
                v[2 * q4 + 1] = bf16w_hi(h1);
            }
            if (y) {
                uint16_t* yr = y + r * yld + c0;
                if (yvec) {
                    *(nm_gu4w)(void*)yr = r4d_u32x4{ ho_p[0], ho_p[1], ho_p[2], ho_p[3] };
                } else {
#pragma unroll
                    for (int q4 = 0; q4 < 4; ++q4) {
                        yr[2 * q4] = (uint16_t)ho_p[q4];
                        yr[2 * q4 + 1] = (uint16_t)(ho_p[q4] >> 16);
                    }
                }
            }
            float m0 = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            float m1 = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])));
            float m = fmaxf(m0, m1);
            m = fmaxf(m, r4d_xor_lane<2>(m));
            m = fmaxf(m, r4d_xor_lane<1>(m));
            const float sc = m > 0.0f
                ? (UE8M0 ? nm_ue8m0_ceil(m * (1.0f / 448.0f)) : m * (1.0f / 448.0f))
                : 1.0f;
            if (slane == 0) s[r * sld + kb] = sc;
            const float isc = UE8M0 ? nm_ue8m0_inv(sc) : (1.0f / sc);
            const uint32_t pk0 = q8_pack4<false>(v[0], v[1], v[2], v[3], isc);
            const uint32_t pk1 = q8_pack4<false>(v[4], v[5], v[6], v[7], isc);
            *reinterpret_cast<uint2*>(q + r * qld + c0) = make_uint2(pk0, pk1);
        } else {
            const long c0 = kb * 32 + (long)slane * 4;
            const uint16_t* xr = x + r * xld + c0;
            float xf[4];
            if (xvec) {
                const uint2 v2 = *reinterpret_cast<const uint2*>(xr);
                xf[0] = bf16w_lo(v2.x); xf[1] = bf16w_hi(v2.x);
                xf[2] = bf16w_lo(v2.y); xf[3] = bf16w_hi(v2.y);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) xf[j] = bf(xr[j]);
            }
            uint32_t ho_p[2];
            float v[4];
#pragma unroll
            for (int q2 = 0; q2 < 2; ++q2) {
                const uint32_t h0 = bf16_hi_rne_nan(relu2c_ex(xf[2 * q2], limit, inv, exact_inv, round));
                const uint32_t h1 = bf16_hi_rne_nan(relu2c_ex(xf[2 * q2 + 1], limit, inv, exact_inv, round));
                ho_p[q2] = bf16_pack_hi(h0, h1);
                v[2 * q2] = bf16w_hi(h0);
                v[2 * q2 + 1] = bf16w_hi(h1);
            }
            if (y) {
                uint16_t* yr = y + r * yld + c0;
                if (yvec) {
                    *reinterpret_cast<uint2*>(yr) = make_uint2(ho_p[0], ho_p[1]);
                } else {
                    yr[0] = (uint16_t)ho_p[0]; yr[1] = (uint16_t)(ho_p[0] >> 16);
                    yr[2] = (uint16_t)ho_p[1]; yr[3] = (uint16_t)(ho_p[1] >> 16);
                }
            }
            float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            m = fmaxf(m, r4d_xor_lane<4>(m));
            m = fmaxf(m, r4d_xor_lane<2>(m));
            m = fmaxf(m, r4d_xor_lane<1>(m));
            const float sc = m > 0.0f
                ? (UE8M0 ? nm_ue8m0_ceil(m * (1.0f / 448.0f)) : m * (1.0f / 448.0f))
                : 1.0f;
            if (slane == 0) s[r * sld + kb] = sc;
            const float isc = UE8M0 ? nm_ue8m0_inv(sc) : (1.0f / sc);
            const uint32_t pk = q8_pack4<false>(v[0], v[1], v[2], v[3], isc);
            *reinterpret_cast<uint32_t*>(q + r * qld + c0) = pk;
        }
    }
    if (CH::on) r4d_chain_done();
}

/* ================================================================== relu2_clamped_had_quant_i8g */
/* Fast path (V8 = true): 16 lanes per 128-column group (two groups per wave32), eight bf16
 * elements a lane (16-byte global loads, 8-byte int8 stores, DPP-only r4d_fwht_part<8, 16> with
 * no cross-half-wave permlanex16), plus a wave-ballot skip for all-non-positive groups.
 * Fallback (V8 = false): one wave32 per 128-column group, four elements a lane, for 4-byte
 * aligned pitches. Zero LDS, flat grid-stride over (row, group_128). */
template <bool V8, bool FAST_EXACT_NO_Y, class CH>
__global__ __launch_bounds__(kThreads) void relu2_clamped_had_quant_i8g_kernel(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint16_t* __restrict__ y, long rows, NmFastDiv ng_div, long xld, long qld, long sld,
    long yld, float limit, float inv, int round, int xvec, int yvec) {
    if (CH::on) r4d_chain_wait_vec();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t sub = V8 ? (lane >> 4) : 0u;
    const uint32_t slane = V8 ? (lane & 15u) : lane;
    constexpr long kGpw = V8 ? 2 : 1;
    constexpr long kGpb = (kThreads / 32) * kGpw;
    const long total_groups = rows * (long)ng_div.d;
    const bool exact_inv = (inv != 0.0f);
    for (long g0 = (long)blockIdx.x * kGpb + (long)(wave * (uint32_t)kGpw + sub);
         g0 < total_groups; g0 += (long)gridDim.x * kGpb) {
        long r, kb;
        nm_divmod(g0, total_groups, ng_div, r, kb);
        if constexpr (V8) {
            const long c0 = kb * 128 + (long)slane * 8;
            const r4d_u32x4 in = *(nm_gu4)(const void*)(x + r * xld + c0);
            float xf[8];
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                xf[2 * q4] = bf16w_lo(in[q4]);
                xf[2 * q4 + 1] = bf16w_hi(in[q4]);
            }
            const bool any_pos = !(xf[0] <= 0.0f) || !(xf[1] <= 0.0f) || !(xf[2] <= 0.0f) ||
                                 !(xf[3] <= 0.0f) || !(xf[4] <= 0.0f) || !(xf[5] <= 0.0f) ||
                                 !(xf[6] <= 0.0f) || !(xf[7] <= 0.0f);
            const uint32_t hw_mask = (sub == 0u) ? 0x0000ffffu : 0xffff0000u;
            if ((__builtin_amdgcn_ballot_w32(any_pos) & hw_mask) == 0u) {
                if constexpr (!FAST_EXACT_NO_Y) {
                    if (y) {
                        uint16_t* yr = y + r * yld + c0;
                        if (yvec) {
                            *(nm_gu4w)(void*)yr = r4d_u32x4{ 0u, 0u, 0u, 0u };
                        } else {
#pragma unroll
                            for (int j = 0; j < 8; ++j) yr[j] = 0u;
                        }
                    }
                }
                if (slane == 0) s[r * sld + kb] = 1.0f;
                *reinterpret_cast<uint2*>(q + r * qld + c0) = make_uint2(0u, 0u);
                continue;
            }
            float v[8];
            if constexpr (FAST_EXACT_NO_Y) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    v[j] = bf16w_hi(bf16_hi_rne_nan(relu2c_t<true, false>(xf[j], limit, inv)));
                }
            } else {
                uint32_t ho_p[4];
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    const uint32_t h0 = bf16_hi_rne_nan(relu2c_ex(xf[2 * q4], limit, inv, exact_inv, round));
                    const uint32_t h1 = bf16_hi_rne_nan(relu2c_ex(xf[2 * q4 + 1], limit, inv, exact_inv, round));
                    ho_p[q4] = bf16_pack_hi(h0, h1);
                    v[2 * q4] = bf16w_hi(h0);
                    v[2 * q4 + 1] = bf16w_hi(h1);
                }
                if (y) {
                    uint16_t* yr = y + r * yld + c0;
                    if (yvec) {
                        *(nm_gu4w)(void*)yr = r4d_u32x4{ ho_p[0], ho_p[1], ho_p[2], ho_p[3] };
                    } else {
#pragma unroll
                        for (int q4 = 0; q4 < 4; ++q4) {
                            yr[2 * q4] = (uint16_t)ho_p[q4];
                            yr[2 * q4 + 1] = (uint16_t)(ho_p[q4] >> 16);
                        }
                    }
                }
            }
            r4d_fwht_part<8, 16>(v, (int)slane);
            const float m0 = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            const float m1 = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])));
            const float m = r4d_xor_max<16>(fmaxf(m0, m1));
            const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
            if (slane == 0) s[r * sld + kb] = sc;
            const float isc = 1.0f / sc;
            *reinterpret_cast<uint2*>(q + r * qld + c0) = make_uint2(
                q8_pack4<true>(v[0], v[1], v[2], v[3], isc),
                q8_pack4<true>(v[4], v[5], v[6], v[7], isc));
        } else {
            const long c0 = kb * 128 + (long)lane * 4;
            const uint16_t* xr = x + r * xld + c0;
            float xf[4];
            if (xvec) {
                const uint2 v2 = *reinterpret_cast<const uint2*>(xr);
                xf[0] = bf16w_lo(v2.x); xf[1] = bf16w_hi(v2.x);
                xf[2] = bf16w_lo(v2.y); xf[3] = bf16w_hi(v2.y);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) xf[j] = bf(xr[j]);
            }
            const bool any_pos = !(xf[0] <= 0.0f) || !(xf[1] <= 0.0f) ||
                                 !(xf[2] <= 0.0f) || !(xf[3] <= 0.0f);
            if (__builtin_amdgcn_ballot_w32(any_pos) == 0u) {
                if (y) {
                    uint16_t* yr = y + r * yld + c0;
                    if (yvec) *reinterpret_cast<uint2*>(yr) = make_uint2(0u, 0u);
                    else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) yr[j] = 0u;
                    }
                }
                if (lane == 0) s[r * sld + kb] = 1.0f;
                *reinterpret_cast<uint32_t*>(q + r * qld + c0) = 0u;
                continue;
            }
            uint32_t ho_p[2];
            float v[4];
#pragma unroll
            for (int q2 = 0; q2 < 2; ++q2) {
                const uint32_t h0 = bf16_hi_rne_nan(relu2c_ex(xf[2 * q2], limit, inv, exact_inv, round));
                const uint32_t h1 = bf16_hi_rne_nan(relu2c_ex(xf[2 * q2 + 1], limit, inv, exact_inv, round));
                ho_p[q2] = bf16_pack_hi(h0, h1);
                v[2 * q2] = bf16w_hi(h0);
                v[2 * q2 + 1] = bf16w_hi(h1);
            }
            if (y) {
                uint16_t* yr = y + r * yld + c0;
                if (yvec) {
                    *reinterpret_cast<uint2*>(yr) = make_uint2(ho_p[0], ho_p[1]);
                } else {
                    yr[0] = (uint16_t)ho_p[0]; yr[1] = (uint16_t)(ho_p[0] >> 16);
                    yr[2] = (uint16_t)ho_p[1]; yr[3] = (uint16_t)(ho_p[1] >> 16);
                }
            }
            r4d_fwht_wave<128>(v, (int)lane);
            float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            m = nm_wave_max(m);
            const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
            if (lane == 0) s[r * sld + kb] = sc;
            const float isc = 1.0f / sc;
            *reinterpret_cast<uint32_t*>(q + r * qld + c0) =
                q8_pack4<true>(v[0], v[1], v[2], v[3], isc);
        }
    }
    if (CH::on) r4d_chain_done();
}

/* IQ8R (group=256) form: one wave32 per 256-column group (two independent 128-column FWHT halves
 * sharing a single absmax scale). Zero LDS, flat grid-stride over (row, group_256). */
template <bool FAST_EXACT_NO_Y, class CH>
__global__ __launch_bounds__(kThreads) void relu2_clamped_had_quant_i8g_g256_kernel(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint16_t* __restrict__ y, long rows, NmFastDiv ng_div, long xld, long qld, long sld,
    long yld, float limit, float inv, int round, int xvec, int yvec) {
    if (CH::on) r4d_chain_wait_vec();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    constexpr long kGpb = kThreads / 32;
    const long total_groups = rows * (long)ng_div.d;
    const bool exact_inv = (inv != 0.0f);
    for (long g0 = (long)blockIdx.x * kGpb + (long)wave;
         g0 < total_groups; g0 += (long)gridDim.x * kGpb) {
        long r, kb;
        nm_divmod(g0, total_groups, ng_div, r, kb);
        float xf[2][4];
        bool any_pos = false;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const long c0 = (kb * 2 + h) * 128 + (long)lane * 4;
            const uint16_t* xr = x + r * xld + c0;
            if (xvec) {
                const uint2 v2 = *reinterpret_cast<const uint2*>(xr);
                xf[h][0] = bf16w_lo(v2.x); xf[h][1] = bf16w_hi(v2.x);
                xf[h][2] = bf16w_lo(v2.y); xf[h][3] = bf16w_hi(v2.y);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) xf[h][j] = bf(xr[j]);
            }
            any_pos = any_pos || !(xf[h][0] <= 0.0f) || !(xf[h][1] <= 0.0f) ||
                      !(xf[h][2] <= 0.0f) || !(xf[h][3] <= 0.0f);
        }
        if (__builtin_amdgcn_ballot_w32(any_pos) == 0u) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const long c0 = (kb * 2 + h) * 128 + (long)lane * 4;
                if constexpr (!FAST_EXACT_NO_Y) {
                    if (y) {
                        uint16_t* yr = y + r * yld + c0;
                        if (yvec) *reinterpret_cast<uint2*>(yr) = make_uint2(0u, 0u);
                        else {
#pragma unroll
                            for (int j = 0; j < 4; ++j) yr[j] = 0u;
                        }
                    }
                }
                *reinterpret_cast<uint32_t*>(q + r * qld + c0) = 0u;
            }
            if (lane == 0) s[r * sld + kb] = 1.0f;
            continue;
        }
        float v[2][4];
        float m = 0.0f;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const long c0 = (kb * 2 + h) * 128 + (long)lane * 4;
            if constexpr (FAST_EXACT_NO_Y) {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    v[h][j] = bf16w_hi(bf16_hi_rne_nan(relu2c_t<true, false>(xf[h][j], limit, inv)));
            } else {
                uint32_t ho_p[2];
#pragma unroll
                for (int q2 = 0; q2 < 2; ++q2) {
                    const uint32_t h0 = bf16_hi_rne_nan(relu2c_ex(xf[h][2 * q2], limit, inv, exact_inv, round));
                    const uint32_t h1 = bf16_hi_rne_nan(relu2c_ex(xf[h][2 * q2 + 1], limit, inv, exact_inv, round));
                    ho_p[q2] = bf16_pack_hi(h0, h1);
                    v[h][2 * q2] = bf16w_hi(h0);
                    v[h][2 * q2 + 1] = bf16w_hi(h1);
                }
                if (y) {
                    uint16_t* yr = y + r * yld + c0;
                    if (yvec) {
                        *reinterpret_cast<uint2*>(yr) = make_uint2(ho_p[0], ho_p[1]);
                    } else {
                        yr[0] = (uint16_t)ho_p[0]; yr[1] = (uint16_t)(ho_p[0] >> 16);
                        yr[2] = (uint16_t)ho_p[1]; yr[3] = (uint16_t)(ho_p[1] >> 16);
                    }
                }
            }
            r4d_fwht_wave<128>(v[h], (int)lane);
            const float mh = fmaxf(fmaxf(fabsf(v[h][0]), fabsf(v[h][1])),
                                   fmaxf(fabsf(v[h][2]), fabsf(v[h][3])));
            m = fmaxf(m, mh);
        }
        m = nm_wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
        if (lane == 0) s[r * sld + kb] = sc;
        const float isc = 1.0f / sc;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const long c0 = (kb * 2 + h) * 128 + (long)lane * 4;
            *reinterpret_cast<uint32_t*>(q + r * qld + c0) =
                q8_pack4<true>(v[h][0], v[h][1], v[h][2], v[h][3], isc);
        }
    }
    if (CH::on) r4d_chain_done();
}

/* ================================================================== wres_read_had_quant_i8g */
/* One block (8 waves = 256 threads) per row. For n <= 4096 (NemoChonk's 3072 = 24 groups = 3
 * groups/wave), each lane caches its collapsed bf16 elements in registers so S is read exactly
 * once from global memory with only 32 bytes of LDS for the RMS reduction. */
template <bool WF32, bool REG_CACHE, bool G256, class CH>
__global__ __launch_bounds__(kThreads) void wres_read_had_quant_i8g_kernel(
    const uint16_t* __restrict__ st, const void* __restrict__ logit, const void* __restrict__ w,
    uint8_t* __restrict__ q, float* __restrict__ s, uint16_t* __restrict__ y, long rows, long n,
    long ng, int ns, long sld, long qld, long scld, long yld, int lbf16, long lst, float eps,
    float wadd, int svec, int yvec) {
    if (CH::on) r4d_chain_wait_vec();
    __shared__ float lds[kThreads / 32];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    constexpr int kNW = kThreads / 32;
    const long r = (long)blockIdx.x;
    if (r < rows) {
    float f[kMaxStreams];
#pragma unroll
    for (int k = 0; k < kMaxStreams; ++k) f[k] = k < ns ? rnd(sigm(coef(logit, lbf16, lst, k))) : 0.0f;

    const uint16_t* srow = st + r * sld;
    auto read_collapsed = [&](long c0, uint16_t out_h[4]) {
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int k = 0; k < ns; ++k) {
            const uint16_t* sk = srow + (long)k * n + c0;
            uint16_t sb[4];
            if (svec) {
                const uint2 v2 = *reinterpret_cast<const uint2*>(sk);
                sb[0] = (uint16_t)v2.x; sb[1] = (uint16_t)(v2.x >> 16);
                sb[2] = (uint16_t)v2.y; sb[3] = (uint16_t)(v2.y >> 16);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) sb[j] = sk[j];
            }
            const float fk = f[k];
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] = acc[j] + fk * bf(sb[j]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) out_h[j] = rne(acc[j]);
    };

    float ss = 0.0f;
    if constexpr (!G256) {
        uint16_t hx[6][4];
        if constexpr (REG_CACHE) {
#pragma unroll
            for (int t = 0; t < 6; ++t) {
                const long kb = (long)wave + (long)t * kNW;
                if (kb < ng) {
                    read_collapsed(kb * 128 + (long)lane * 4, hx[t]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float xv = bf(hx[t][j]);
                        ss += xv * xv;
                    }
                }
            }
        } else {
            for (long kb = (long)wave; kb < ng; kb += kNW) {
                uint16_t tmp[4];
                read_collapsed(kb * 128 + (long)lane * 4, tmp);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float xv = bf(tmp[j]);
                    ss += xv * xv;
                }
            }
        }
        const float rs = rsqrtf(nm_block_sum<kNW>(ss, lds) / (float)n + eps);

        auto emit_group = [&](long kb, const uint16_t xh[4]) {
            const long c0 = kb * 128 + (long)lane * 4;
            typedef float f4a4 __attribute__((ext_vector_type(4), aligned(4)));
            typedef uint16_t h4a2 __attribute__((ext_vector_type(4), aligned(2)));
            float gw[4];
            if constexpr (WF32) {
                const f4a4 gv = *reinterpret_cast<const f4a4*>((const float*)w + c0);
                gw[0] = gv[0]; gw[1] = gv[1]; gw[2] = gv[2]; gw[3] = gv[3];
            } else {
                const h4a2 gv = *reinterpret_cast<const h4a2*>((const uint16_t*)w + c0);
                gw[0] = bf(gv[0]); gw[1] = bf(gv[1]); gw[2] = bf(gv[2]); gw[3] = bf(gv[3]);
            }
            uint16_t ho[4];
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint16_t h = rne(bf(xh[j]) * rs * (gw[j] + wadd));
                ho[j] = h;
                v[j] = bf(h);
            }
            if (y) {
                uint16_t* yr = y + r * yld + c0;
                if (yvec) {
                    *reinterpret_cast<uint2*>(yr) = uint2{
                        (uint32_t)ho[0] | ((uint32_t)ho[1] << 16),
                        (uint32_t)ho[2] | ((uint32_t)ho[3] << 16)
                    };
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) yr[j] = ho[j];
                }
            }
            r4d_fwht_wave<128>(v, (int)lane);
            float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            m = nm_wave_max(m);
            const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
            if (lane == 0) s[r * scld + kb] = sc;
            const float isc = 1.0f / sc;
            *reinterpret_cast<uint32_t*>(q + r * qld + c0) =
                q8_pack4<true>(v[0], v[1], v[2], v[3], isc);
        };

        if constexpr (REG_CACHE) {
#pragma unroll
            for (int t = 0; t < 6; ++t) {
                const long kb = (long)wave + (long)t * kNW;
                if (kb < ng) emit_group(kb, hx[t]);
            }
        } else {
            for (long kb = (long)wave; kb < ng; kb += kNW) {
                uint16_t tmp[4];
                read_collapsed(kb * 128 + (long)lane * 4, tmp);
                emit_group(kb, tmp);
            }
        }
    } else {
        uint16_t hx[3][2][4];
        if constexpr (REG_CACHE) {
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const long kb = (long)wave + (long)t * kNW;
                if (kb < ng) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        read_collapsed((kb * 2 + h) * 128 + (long)lane * 4, hx[t][h]);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float xv = bf(hx[t][h][j]);
                            ss += xv * xv;
                        }
                    }
                }
            }
        } else {
            for (long kb = (long)wave; kb < ng; kb += kNW) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint16_t tmp[4];
                    read_collapsed((kb * 2 + h) * 128 + (long)lane * 4, tmp);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float xv = bf(tmp[j]);
                        ss += xv * xv;
                    }
                }
            }
        }
        const float rs = rsqrtf(nm_block_sum<kNW>(ss, lds) / (float)n + eps);

        auto emit_group2 = [&](long kb, const uint16_t xh[2][4]) {
            typedef float f4a4 __attribute__((ext_vector_type(4), aligned(4)));
            typedef uint16_t h4a2 __attribute__((ext_vector_type(4), aligned(2)));
            float v[2][4];
            float m = 0.0f;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const long c0 = (kb * 2 + h) * 128 + (long)lane * 4;
                float gw[4];
                if constexpr (WF32) {
                    const f4a4 gv = *reinterpret_cast<const f4a4*>((const float*)w + c0);
                    gw[0] = gv[0]; gw[1] = gv[1]; gw[2] = gv[2]; gw[3] = gv[3];
                } else {
                    const h4a2 gv = *reinterpret_cast<const h4a2*>((const uint16_t*)w + c0);
                    gw[0] = bf(gv[0]); gw[1] = bf(gv[1]); gw[2] = bf(gv[2]); gw[3] = bf(gv[3]);
                }
                uint16_t ho[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint16_t hv = rne(bf(xh[h][j]) * rs * (gw[j] + wadd));
                    ho[j] = hv;
                    v[h][j] = bf(hv);
                }
                if (y) {
                    uint16_t* yr = y + r * yld + c0;
                    if (yvec) {
                        *reinterpret_cast<uint2*>(yr) = uint2{
                            (uint32_t)ho[0] | ((uint32_t)ho[1] << 16),
                            (uint32_t)ho[2] | ((uint32_t)ho[3] << 16)
                        };
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) yr[j] = ho[j];
                    }
                }
                r4d_fwht_wave<128>(v[h], (int)lane);
                const float mh = fmaxf(fmaxf(fabsf(v[h][0]), fabsf(v[h][1])),
                                       fmaxf(fabsf(v[h][2]), fabsf(v[h][3])));
                m = fmaxf(m, mh);
            }
            m = nm_wave_max(m);
            const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
            if (lane == 0) s[r * scld + kb] = sc;
            const float isc = 1.0f / sc;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const long c0 = (kb * 2 + h) * 128 + (long)lane * 4;
                *reinterpret_cast<uint32_t*>(q + r * qld + c0) =
                    q8_pack4<true>(v[h][0], v[h][1], v[h][2], v[h][3], isc);
            }
        };

        if constexpr (REG_CACHE) {
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const long kb = (long)wave + (long)t * kNW;
                if (kb < ng) emit_group2(kb, hx[t]);
            }
        } else {
            for (long kb = (long)wave; kb < ng; kb += kNW) {
                uint16_t tmp[2][4];
                read_collapsed((kb * 2 + 0) * 128 + (long)lane * 4, tmp[0]);
                read_collapsed((kb * 2 + 1) * 128 + (long)lane * 4, tmp[1]);
                emit_group2(kb, tmp);
            }
        }
    }
    }
    if (CH::on) r4d_chain_done();
}

/* ================================================================== wres_read_had_quant_i8g_dual */
/* Two read ports over the same wide-residual state `st` in one pass (reading `st` once for both
 * mixer and shortcut-MoE router ports, reducing both RMS sums in one lds_barrier()). */
template <bool WF32, bool REG_CACHE, bool G256, class CH>
__global__ __launch_bounds__(kThreads) void wres_read_had_quant_i8g_dual_kernel(
    const uint16_t* __restrict__ st,
    const void* __restrict__ logit0, const void* __restrict__ w0,
    const void* __restrict__ logit1, const void* __restrict__ w1,
    uint8_t* __restrict__ q0, float* __restrict__ s0, uint16_t* __restrict__ y0,
    uint8_t* __restrict__ q1, float* __restrict__ s1, uint16_t* __restrict__ y1,
    long rows, long n, long ng, int ns, long sld,
    long q0ld, long s0ld, long y0ld, long q1ld, long s1ld, long y1ld,
    int l0bf16, long l0st, int l1bf16, long l1st,
    float eps, float wadd, int svec, int y0vec, int y1vec) {
    if (CH::on) r4d_chain_wait_vec();
    constexpr int kNW = kThreads / 32;
    __shared__ float lds[2][kNW];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const long r = (long)blockIdx.x;
    if (r < rows) {
    float f0[kMaxStreams], f1[kMaxStreams];
#pragma unroll
    for (int k = 0; k < kMaxStreams; ++k) {
        f0[k] = k < ns ? rnd(sigm(coef(logit0, l0bf16, l0st, k))) : 0.0f;
        f1[k] = k < ns ? rnd(sigm(coef(logit1, l1bf16, l1st, k))) : 0.0f;
    }

    const uint16_t* srow = st + r * sld;
    auto read_both = [&](long c0, uint16_t h0[4], uint16_t h1[4]) {
        float a0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float a1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int k = 0; k < ns; ++k) {
            const uint16_t* sk = srow + (long)k * n + c0;
            uint16_t sb[4];
            if (svec) {
                const uint2 v2 = *reinterpret_cast<const uint2*>(sk);
                sb[0] = (uint16_t)v2.x; sb[1] = (uint16_t)(v2.x >> 16);
                sb[2] = (uint16_t)v2.y; sb[3] = (uint16_t)(v2.y >> 16);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) sb[j] = sk[j];
            }
            const float fk0 = f0[k], fk1 = f1[k];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sv = bf(sb[j]);
                a0[j] = a0[j] + fk0 * sv;
                a1[j] = a1[j] + fk1 * sv;
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            h0[j] = rne(a0[j]);
            h1[j] = rne(a1[j]);
        }
    };

    float ss0 = 0.0f, ss1 = 0.0f;
    if constexpr (!G256) {
        uint16_t hx0[6][4], hx1[6][4];
        if constexpr (REG_CACHE) {
#pragma unroll
            for (int t = 0; t < 6; ++t) {
                const long kb = (long)wave + (long)t * kNW;
                if (kb < ng) {
                    read_both(kb * 128 + (long)lane * 4, hx0[t], hx1[t]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float x0 = bf(hx0[t][j]), x1 = bf(hx1[t][j]);
                        ss0 += x0 * x0;
                        ss1 += x1 * x1;
                    }
                }
            }
        } else {
            for (long kb = (long)wave; kb < ng; kb += kNW) {
                uint16_t t0[4], t1[4];
                read_both(kb * 128 + (long)lane * 4, t0, t1);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float x0 = bf(t0[j]), x1 = bf(t1[j]);
                    ss0 += x0 * x0;
                    ss1 += x1 * x1;
                }
            }
        }
        ss0 = r4d_wave_sum(ss0);
        ss1 = r4d_wave_sum(ss1);
        if (lane == 0) {
            lds[0][wave] = ss0;
            lds[1][wave] = ss1;
        }
        lds_barrier();
        float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
        for (int ww = 0; ww < kNW; ++ww) {
            b0 += lds[0][ww];
            b1 += lds[1][ww];
        }
        const float rs0 = rsqrtf(b0 / (float)n + eps);
        const float rs1 = rsqrtf(b1 / (float)n + eps);

        auto emit_port = [&](long kb, const uint16_t xh[4], const void* __restrict__ wp, float rs,
                             uint8_t* __restrict__ qp, float* __restrict__ sp, uint16_t* __restrict__ yp,
                             long qld, long scld, long yld, int yvec) {
            const long c0 = kb * 128 + (long)lane * 4;
            typedef float f4a4 __attribute__((ext_vector_type(4), aligned(4)));
            typedef uint16_t h4a2 __attribute__((ext_vector_type(4), aligned(2)));
            float gw[4];
            if constexpr (WF32) {
                const f4a4 gv = *reinterpret_cast<const f4a4*>((const float*)wp + c0);
                gw[0] = gv[0]; gw[1] = gv[1]; gw[2] = gv[2]; gw[3] = gv[3];
            } else {
                const h4a2 gv = *reinterpret_cast<const h4a2*>((const uint16_t*)wp + c0);
                gw[0] = bf(gv[0]); gw[1] = bf(gv[1]); gw[2] = bf(gv[2]); gw[3] = bf(gv[3]);
            }
            uint16_t ho[4];
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint16_t h = rne(bf(xh[j]) * rs * (gw[j] + wadd));
                ho[j] = h;
                v[j] = bf(h);
            }
            if (yp) {
                uint16_t* yr = yp + r * yld + c0;
                if (yvec) {
                    *reinterpret_cast<uint2*>(yr) = uint2{
                        (uint32_t)ho[0] | ((uint32_t)ho[1] << 16),
                        (uint32_t)ho[2] | ((uint32_t)ho[3] << 16)
                    };
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) yr[j] = ho[j];
                }
            }
            r4d_fwht_wave<128>(v, (int)lane);
            float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            m = nm_wave_max(m);
            const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
            if (lane == 0) sp[r * scld + kb] = sc;
            const float isc = 1.0f / sc;
            *reinterpret_cast<uint32_t*>(qp + r * qld + c0) =
                q8_pack4<true>(v[0], v[1], v[2], v[3], isc);
        };

        if constexpr (REG_CACHE) {
#pragma unroll
            for (int t = 0; t < 6; ++t) {
                const long kb = (long)wave + (long)t * kNW;
                if (kb < ng) {
                    emit_port(kb, hx0[t], w0, rs0, q0, s0, y0, q0ld, s0ld, y0ld, y0vec);
                    emit_port(kb, hx1[t], w1, rs1, q1, s1, y1, q1ld, s1ld, y1ld, y1vec);
                }
            }
        } else {
            for (long kb = (long)wave; kb < ng; kb += kNW) {
                uint16_t t0[4], t1[4];
                read_both(kb * 128 + (long)lane * 4, t0, t1);
                emit_port(kb, t0, w0, rs0, q0, s0, y0, q0ld, s0ld, y0ld, y0vec);
                emit_port(kb, t1, w1, rs1, q1, s1, y1, q1ld, s1ld, y1ld, y1vec);
            }
        }
    } else {
        uint16_t hx0[3][2][4], hx1[3][2][4];
        if constexpr (REG_CACHE) {
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const long kb = (long)wave + (long)t * kNW;
                if (kb < ng) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        read_both((kb * 2 + h) * 128 + (long)lane * 4, hx0[t][h], hx1[t][h]);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float x0 = bf(hx0[t][h][j]), x1 = bf(hx1[t][h][j]);
                            ss0 += x0 * x0;
                            ss1 += x1 * x1;
                        }
                    }
                }
            }
        } else {
            for (long kb = (long)wave; kb < ng; kb += kNW) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint16_t t0[4], t1[4];
                    read_both((kb * 2 + h) * 128 + (long)lane * 4, t0, t1);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float x0 = bf(t0[j]), x1 = bf(t1[j]);
                        ss0 += x0 * x0;
                        ss1 += x1 * x1;
                    }
                }
            }
        }
        ss0 = r4d_wave_sum(ss0);
        ss1 = r4d_wave_sum(ss1);
        if (lane == 0) {
            lds[0][wave] = ss0;
            lds[1][wave] = ss1;
        }
        lds_barrier();
        float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
        for (int ww = 0; ww < kNW; ++ww) {
            b0 += lds[0][ww];
            b1 += lds[1][ww];
        }
        const float rs0 = rsqrtf(b0 / (float)n + eps);
        const float rs1 = rsqrtf(b1 / (float)n + eps);

        auto emit_port2 = [&](long kb, const uint16_t xh[2][4], const void* __restrict__ wp, float rs,
                              uint8_t* __restrict__ qp, float* __restrict__ sp, uint16_t* __restrict__ yp,
                              long qld, long scld, long yld, int yvec) {
            typedef float f4a4 __attribute__((ext_vector_type(4), aligned(4)));
            typedef uint16_t h4a2 __attribute__((ext_vector_type(4), aligned(2)));
            float v[2][4];
            float m = 0.0f;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const long c0 = (kb * 2 + h) * 128 + (long)lane * 4;
                float gw[4];
                if constexpr (WF32) {
                    const f4a4 gv = *reinterpret_cast<const f4a4*>((const float*)wp + c0);
                    gw[0] = gv[0]; gw[1] = gv[1]; gw[2] = gv[2]; gw[3] = gv[3];
                } else {
                    const h4a2 gv = *reinterpret_cast<const h4a2*>((const uint16_t*)wp + c0);
                    gw[0] = bf(gv[0]); gw[1] = bf(gv[1]); gw[2] = bf(gv[2]); gw[3] = bf(gv[3]);
                }
                uint16_t ho[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint16_t hv = rne(bf(xh[h][j]) * rs * (gw[j] + wadd));
                    ho[j] = hv;
                    v[h][j] = bf(hv);
                }
                if (yp) {
                    uint16_t* yr = yp + r * yld + c0;
                    if (yvec) {
                        *reinterpret_cast<uint2*>(yr) = uint2{
                            (uint32_t)ho[0] | ((uint32_t)ho[1] << 16),
                            (uint32_t)ho[2] | ((uint32_t)ho[3] << 16)
                        };
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) yr[j] = ho[j];
                    }
                }
                r4d_fwht_wave<128>(v[h], (int)lane);
                const float mh = fmaxf(fmaxf(fabsf(v[h][0]), fabsf(v[h][1])),
                                       fmaxf(fabsf(v[h][2]), fabsf(v[h][3])));
                m = fmaxf(m, mh);
            }
            m = nm_wave_max(m);
            const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
            if (lane == 0) sp[r * scld + kb] = sc;
            const float isc = 1.0f / sc;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const long c0 = (kb * 2 + h) * 128 + (long)lane * 4;
                *reinterpret_cast<uint32_t*>(qp + r * qld + c0) =
                    q8_pack4<true>(v[h][0], v[h][1], v[h][2], v[h][3], isc);
            }
        };

        if constexpr (REG_CACHE) {
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const long kb = (long)wave + (long)t * kNW;
                if (kb < ng) {
                    emit_port2(kb, hx0[t], w0, rs0, q0, s0, y0, q0ld, s0ld, y0ld, y0vec);
                    emit_port2(kb, hx1[t], w1, rs1, q1, s1, y1, q1ld, s1ld, y1ld, y1vec);
                }
            }
        } else {
            for (long kb = (long)wave; kb < ng; kb += kNW) {
                uint16_t t0[2][4], t1[2][4];
                read_both((kb * 2 + 0) * 128 + (long)lane * 4, t0[0], t1[0]);
                read_both((kb * 2 + 1) * 128 + (long)lane * 4, t0[1], t1[1]);
                emit_port2(kb, t0, w0, rs0, q0, s0, y0, q0ld, s0ld, y0ld, y0vec);
                emit_port2(kb, t1, w1, rs1, q1, s1, y1, q1ld, s1ld, y1ld, y1vec);
            }
        }
    }
    }
    if (CH::on) r4d_chain_done();
}

/* ================================================================== gdp_gate_norm_had_quant_i8g */
/* Fast path (V8 = true): 16 lanes per 128-column FWHT group = two 64-dim GDP heads (8 lanes/head,
 * 8 columns/lane, 16-byte z/o/w loads, 8-byte int8 stores). 3-stage DPP head RMS reduction,
 * gain, single bf16 round, DPP-only r4d_fwht_part<8, 16>, and per-128 int8 quantisation.
 * Fallback (V8 = false): one wave32 per 128-column group, four elements a lane, for 4-byte
 * aligned pitches. Zero LDS. */
template <bool WF32, bool V8, class CH>
__global__ __launch_bounds__(kThreads) void gdp_gate_norm_had_quant_i8g_kernel(
    const uint16_t* __restrict__ z, const uint16_t* __restrict__ o, const void* __restrict__ w,
    uint8_t* __restrict__ q, float* __restrict__ s, uint16_t* __restrict__ y, long rows,
    NmFastDiv ng_div, long zld, long old, long qld, long scld, long yld, float eps, int zvec,
    int ovec, int yvec) {
    if (CH::on) r4d_chain_wait_vec();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t sub = V8 ? (lane >> 4) : 0u;
    const uint32_t slane = V8 ? (lane & 15u) : lane;
    constexpr long kGpw = V8 ? 2 : 1;
    constexpr long kGpb = (kThreads / 32) * kGpw;
    const long total_groups = rows * (long)ng_div.d;
    for (long g0 = (long)blockIdx.x * kGpb + (long)(wave * (uint32_t)kGpw + sub);
         g0 < total_groups; g0 += (long)gridDim.x * kGpb) {
        long r, kb;
        nm_divmod(g0, total_groups, ng_div, r, kb);
        if constexpr (V8) {
            const long c0 = kb * 128 + (long)slane * 8;
            const r4d_u32x4 zin = *(nm_gu4)(const void*)(z + r * zld + c0);
            const r4d_u32x4 oin = *(nm_gu4)(const void*)(o + r * old + c0);
            float gw[8];
            if constexpr (WF32) {
                const nm_f4a16 g0v = *(nm_gf4)(const void*)((const float*)w + c0);
                const nm_f4a16 g1v = *(nm_gf4)(const void*)((const float*)w + c0 + 4);
                gw[0] = g0v[0]; gw[1] = g0v[1]; gw[2] = g0v[2]; gw[3] = g0v[3];
                gw[4] = g1v[0]; gw[5] = g1v[1]; gw[6] = g1v[2]; gw[7] = g1v[3];
            } else {
                const r4d_u32x4 gv = *(nm_gu4)(const void*)((const uint16_t*)w + c0);
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    gw[2 * q4] = bf16w_lo(gv[q4]);
                    gw[2 * q4 + 1] = bf16w_hi(gv[q4]);
                }
            }
            float u[8];
            float ss = 0.0f;
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                const float z0 = bf16w_lo(zin[q4]), z1 = bf16w_hi(zin[q4]);
                const float u0 = (z0 * nm_fast_sigm(z0)) * bf16w_lo(oin[q4]);
                const float u1 = (z1 * nm_fast_sigm(z1)) * bf16w_hi(oin[q4]);
                u[2 * q4] = u0;
                u[2 * q4 + 1] = u1;
                ss += u0 * u0 + u1 * u1;
            }
            ss = r4d_xor_sum<8>(ss);
            const float rs = rsqrtf(ss * (1.0f / 64.0f) + eps);
            uint32_t ho_p[4];
            float v[8];
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                const uint32_t h0 = bf16_hi_rne_nan(u[2 * q4] * rs * gw[2 * q4]);
                const uint32_t h1 = bf16_hi_rne_nan(u[2 * q4 + 1] * rs * gw[2 * q4 + 1]);
                ho_p[q4] = bf16_pack_hi(h0, h1);
                v[2 * q4] = bf16w_hi(h0);
                v[2 * q4 + 1] = bf16w_hi(h1);
            }
            if (y) {
                uint16_t* yr = y + r * yld + c0;
                if (yvec) {
                    *(nm_gu4w)(void*)yr = r4d_u32x4{ ho_p[0], ho_p[1], ho_p[2], ho_p[3] };
                } else {
#pragma unroll
                    for (int q4 = 0; q4 < 4; ++q4) {
                        yr[2 * q4] = (uint16_t)ho_p[q4];
                        yr[2 * q4 + 1] = (uint16_t)(ho_p[q4] >> 16);
                    }
                }
            }
            r4d_fwht_part<8, 16>(v, (int)slane);
            const float m0 = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            const float m1 = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])));
            const float m = r4d_xor_max<16>(fmaxf(m0, m1));
            const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
            if (slane == 0) s[r * scld + kb] = sc;
            const float isc = 1.0f / sc;
            *reinterpret_cast<uint2*>(q + r * qld + c0) = make_uint2(
                q8_pack4<true>(v[0], v[1], v[2], v[3], isc),
                q8_pack4<true>(v[4], v[5], v[6], v[7], isc));
        } else {
            const long c0 = kb * 128 + (long)lane * 4;
            const uint16_t* zr = z + r * zld + c0;
            const uint16_t* orow = o + r * old + c0;
            float zf[4], of[4];
            if (zvec) {
                const uint2 v2 = *reinterpret_cast<const uint2*>(zr);
                zf[0] = bf16w_lo(v2.x); zf[1] = bf16w_hi(v2.x);
                zf[2] = bf16w_lo(v2.y); zf[3] = bf16w_hi(v2.y);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) zf[j] = bf(zr[j]);
            }
            if (ovec) {
                const uint2 v2 = *reinterpret_cast<const uint2*>(orow);
                of[0] = bf16w_lo(v2.x); of[1] = bf16w_hi(v2.x);
                of[2] = bf16w_lo(v2.y); of[3] = bf16w_hi(v2.y);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) of[j] = bf(orow[j]);
            }
            typedef float f4a4 __attribute__((ext_vector_type(4), aligned(4)));
            typedef uint16_t h4a2 __attribute__((ext_vector_type(4), aligned(2)));
            float gw[4];
            if constexpr (WF32) {
                const f4a4 gv = *reinterpret_cast<const f4a4*>((const float*)w + c0);
                gw[0] = gv[0]; gw[1] = gv[1]; gw[2] = gv[2]; gw[3] = gv[3];
            } else {
                const h4a2 gv = *reinterpret_cast<const h4a2*>((const uint16_t*)w + c0);
                gw[0] = bf(gv[0]); gw[1] = bf(gv[1]); gw[2] = bf(gv[2]); gw[3] = bf(gv[3]);
            }
            float u[4];
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float uv = (zf[j] * nm_fast_sigm(zf[j])) * of[j];
                u[j] = uv;
                ss += uv * uv;
            }
            ss = r4d_xor_sum<16>(ss);
            const float rs = rsqrtf(ss * (1.0f / 64.0f) + eps);
            uint32_t ho_p[2];
            float v[4];
#pragma unroll
            for (int q2 = 0; q2 < 2; ++q2) {
                const uint32_t h0 = bf16_hi_rne_nan(u[2 * q2] * rs * gw[2 * q2]);
                const uint32_t h1 = bf16_hi_rne_nan(u[2 * q2 + 1] * rs * gw[2 * q2 + 1]);
                ho_p[q2] = bf16_pack_hi(h0, h1);
                v[2 * q2] = bf16w_hi(h0);
                v[2 * q2 + 1] = bf16w_hi(h1);
            }
            if (y) {
                uint16_t* yr = y + r * yld + c0;
                if (yvec) {
                    *reinterpret_cast<uint2*>(yr) = make_uint2(ho_p[0], ho_p[1]);
                } else {
                    yr[0] = (uint16_t)ho_p[0]; yr[1] = (uint16_t)(ho_p[0] >> 16);
                    yr[2] = (uint16_t)ho_p[1]; yr[3] = (uint16_t)(ho_p[1] >> 16);
                }
            }
            r4d_fwht_wave<128>(v, (int)lane);
            float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            m = nm_wave_max(m);
            const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
            if (lane == 0) s[r * scld + kb] = sc;
            const float isc = 1.0f / sc;
            *reinterpret_cast<uint32_t*>(q + r * qld + c0) =
                q8_pack4<true>(v[0], v[1], v[2], v[3], isc);
        }
    }
    if (CH::on) r4d_chain_done();
}

/* ================================================================== wres_read */
template <int V, class CH>
__global__ __launch_bounds__(kThreads) void wres_read_kernel(
    const uint16_t* __restrict__ s, const void* __restrict__ logit, uint16_t* __restrict__ y,
    long rows, long n, int ns, long sld, long yld, int lbf16, long lst) {
    if (CH::on) r4d_chain_wait_vec();
    float f[kMaxStreams];
#pragma unroll
    for (int k = 0; k < kMaxStreams; ++k) f[k] = k < ns ? rnd(sigm(coef(logit, lbf16, lst, k))) : 0.0f;
    const long groups = n / V, total = rows * groups;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < total;
         i += (long)gridDim.x * kThreads) {
        const long r = i / groups, c = (i - r * groups) * V;
        const uint16_t* srow = s + r * sld + c;
        float acc[V];
#pragma unroll
        for (int e = 0; e < V; ++e) acc[e] = 0.0f;
        for (int k = 0; k < ns; ++k) {
            const uint16_t* sk = srow + (long)k * n;
            if constexpr (V == 8) {
                const uint4 in = *(const uint4*)sk;
                const uint32_t w[4] = { in.x, in.y, in.z, in.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float p0 = f[k] * bf((uint16_t)w[q]);
                    const float p1 = f[k] * bf((uint16_t)(w[q] >> 16));
                    acc[2 * q] = acc[2 * q] + p0;
                    acc[2 * q + 1] = acc[2 * q + 1] + p1;
                }
            } else {
                const float p = f[k] * bf(sk[0]);
                acc[0] = acc[0] + p;
            }
        }
        if constexpr (V == 8) {
            uint32_t o[4];
#pragma unroll
            for (int q = 0; q < 4; ++q)
                o[q] = (uint32_t)rne(acc[2 * q]) | ((uint32_t)rne(acc[2 * q + 1]) << 16);
            *(uint4*)(y + r * yld + c) = make_uint4(o[0], o[1], o[2], o[3]);
        } else {
            y[r * yld + c] = rne(acc[0]);
        }
    }
    if (CH::on) r4d_chain_done();
}

/* ================================================================== wres_write */
template <int V, class CH>
__global__ __launch_bounds__(kThreads) void wres_write_kernel(
    const uint16_t* __restrict__ u, const uint16_t* __restrict__ u2, const void* __restrict__ wl,
    const void* __restrict__ rl, uint16_t* __restrict__ s, long rows, long n, int ns, long uld,
    long u2ld, long sld, int wbf16, long wst, int rbf16, long rst, float mf) {
    if (CH::on) r4d_chain_wait_vec();
    float beta[kMaxStreams], gamma[kMaxStreams];
#pragma unroll
    for (int k = 0; k < kMaxStreams; ++k) {
        if (k < ns) {
            beta[k] = rnd(2.0f * sigm(coef(wl, wbf16, wst, k)));
            const float fg = mf * sigm(-coef(rl, rbf16, rst, k));
            gamma[k] = rnd(1.0f - fg);
        } else {
            beta[k] = gamma[k] = 0.0f;
        }
    }
    const long groups = n / V, total = rows * groups;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < total;
         i += (long)gridDim.x * kThreads) {
        const long r = i / groups, c = (i - r * groups) * V;
        float uv[V];
        if constexpr (V == 8) {
            const uint4 a = *(const uint4*)(u + r * uld + c);
            const uint32_t wa[4] = { a.x, a.y, a.z, a.w };
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uv[2 * q] = bf((uint16_t)wa[q]);
                uv[2 * q + 1] = bf((uint16_t)(wa[q] >> 16));
            }
            if (u2) {
                const uint4 b = *(const uint4*)(u2 + r * u2ld + c);
                const uint32_t wb[4] = { b.x, b.y, b.z, b.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uv[2 * q] = rnd(uv[2 * q] + bf((uint16_t)wb[q]));
                    uv[2 * q + 1] = rnd(uv[2 * q + 1] + bf((uint16_t)(wb[q] >> 16)));
                }
            }
        } else {
            uv[0] = bf(u[r * uld + c]);
            if (u2) uv[0] = rnd(uv[0] + bf(u2[r * u2ld + c]));
        }
        uint16_t* srow = s + r * sld + c;
        for (int k = 0; k < ns; ++k) {
            uint16_t* sk = srow + (long)k * n;
            const float g = gamma[k], b = beta[k];
            if constexpr (V == 8) {
                const uint4 in = *(const uint4*)sk;
                const uint32_t w[4] = { in.x, in.y, in.z, in.w };
                uint32_t o[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float k0 = rnd(bf((uint16_t)w[q]) * g);
                    const float k1 = rnd(bf((uint16_t)(w[q] >> 16)) * g);
                    const float a0 = uv[2 * q] * b, a1 = uv[2 * q + 1] * b;
                    o[q] = (uint32_t)rne(k0 + a0) | ((uint32_t)rne(k1 + a1) << 16);
                }
                *(uint4*)sk = make_uint4(o[0], o[1], o[2], o[3]);
            } else {
                const float kept = rnd(bf(sk[0]) * g);
                const float add = uv[0] * b;
                sk[0] = rne(kept + add);
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

/* A flat grid over `blks` workgroups, stepped past the R9700 2048-wave cliff when unchained. */
unsigned nm_grid_blks(long blks, bool chain = false, uint32_t waves = kThreads / 32,
                      long cap = 32768) {
    const uint32_t g = (uint32_t)(blks < 1 ? 1 : blks > cap ? cap : blks);
    return chain ? g : r4d_cliff_rows(g, 1u, waves);
}

inline bool nm_chain_ok(const RadArgs* a, long blks, uint32_t = kThreads / 32) {
    return r4d_geti_or(a, "chain", 0) != 0 && blks > 0 && blks <= 128;
}

unsigned grid_for(long total, bool chain = false) {
    return nm_grid_blks((total + kThreads - 1) / kThreads, chain);
}

bool al16(const void* p) { return ((uintptr_t)p & 15u) == 0; }

/* A one-element-per-stream coefficient operand: f32 or bf16, at least `ns` elements, its last
 * axis' stride. */
int coef_operand(const RadTensor* t, int ns, int* is_bf16, long* st) {
    if (!t || !t->data) return RAD_E_INVAL;
    if (t->dtype != RAD_F32 && t->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (r4d_numel(t) < ns) return RAD_E_SHAPE;
    *is_bf16 = t->dtype == RAD_BF16;
    *st = t->rank >= 1 && t->stride[t->rank - 1] > 0 ? t->stride[t->rank - 1] : 1;
    return RAD_OK;
}

}  /* namespace */

/* relu2_clamped over [M, n] bf16 rows, each operand at its own row pitch. */
extern "C" int r4d_rad_relu2_clamped(const RadArgs* a, RadStream stream) {
    const RadTensor* x = r4d_opt(a, 0);
    const RadTensor* y = r4d_opt(a, 1);
    if (!x || !y || !x->data || !y->data) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    const double limit = r4d_getf(a, "limit", 0.0);
    if (!std::isfinite(limit) || !(limit > 0.0)) return R4D_NO(RAD_E_SHAPE);
    const int round = r4d_geti_or(a, "round", 0) != 0;
    const long long n = r4d_geti_or(a, "n", y->rank ? y->shape[y->rank - 1] : 0);
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    long long rows = 0, xrows = 0;
    const long long yld = r4d_rows_pitch(y, n, &rows);
    const long long xld = r4d_rows_pitch(x, n, &xrows);
    if (yld < 0 || xld < 0) return R4D_NO(RAD_E_STRIDE);
    if (rows <= 0 || xrows < rows) return R4D_NO(RAD_E_SHAPE);
    const bool v8 = n % 8 == 0 && xld % 8 == 0 && yld % 8 == 0 && al16(x->data) && al16(y->data);
    const long total = rows * (v8 ? n / 8 : n);
    /* The reciprocal only where it is exact: a power of two whose inverse is a normal float. */
    const float lf = (float)limit;
    int ex = 0;
    const float inv = std::frexp(lf, &ex) == 0.5f && ex > -125 && ex < 126 ? std::ldexp(1.0f, 1 - ex)
                                                                         : 0.0f;
    const long blks = (total + kThreads - 1) / kThreads;
    const bool chain = nm_chain_ok(a, blks);
#define R4D_RC(V, CH)                                                                              \
    R4D_EMIT(stream, (relu2_clamped_kernel<V, CH>), dim3(grid_for(total, chain)), dim3(kThreads),  \
             0, (const uint16_t*)x->data, (uint16_t*)y->data, (long)rows, (long)n, (long)xld,      \
             (long)yld, lf, inv, round)
    if (v8) return chain ? R4D_RC(8, r4dchain) : R4D_RC(8, R4dUnchained);
    return chain ? R4D_RC(1, r4dchain) : R4D_RC(1, R4dUnchained);
#undef R4D_RC
}

/* relu2_clamped_quant_fp8 over [M, n] bf16 rows -> E4M3 codes [M, n], f32 scales [M, n/32],
 * optional bf16 [M, n]. */
extern "C" int r4d_rad_relu2_clamped_quant_fp8(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return R4D_NO(RAD_E_INVAL);
    const RadTensor* x = r4d_opt(a, 0);
    const RadTensor* q = r4d_opt(a, 1);
    const RadTensor* s = r4d_opt(a, 2);
    const RadTensor* y = r4d_opt(a, 3);
    const RadTensor* ar = r4d_opt(a, 4);
    if (!x || !q || !s || !x->data || !q->data || !s->data) return R4D_NO(RAD_E_INVAL);
    if (y && !y->data) y = nullptr;
    if (ar && !ar->data) ar = nullptr;
    if (x->dtype != RAD_BF16 || q->dtype != RAD_F8E4M3 || s->dtype != RAD_F32 ||
        (y && y->dtype != RAD_BF16) || (ar && ar->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);
    if (ar && r4d_numel(ar) < 1) return R4D_NO(RAD_E_SHAPE);
    const double limit = r4d_getf(a, "limit", 0.0);
    if (!std::isfinite(limit) || !(limit > 0.0)) return R4D_NO(RAD_E_SHAPE);
    const int round = r4d_geti_or(a, "round", 0) != 0;
    const long long group = r4d_geti_or(a, "group", 32);
    const int ue8m0 = r4d_geti_or(a, "ue8m0", 0) != 0;
    const long long n = r4d_geti_or(a, "n", q->rank ? q->shape[q->rank - 1] : 0);
    if (group != 32 || n <= 0 || (n & 31)) return R4D_NO(RAD_E_SHAPE);
    const long long ng = n / 32;
    long long rows = 0, qrows = 0, srows = 0, yrows = 0;
    const long long xld = r4d_rows_pitch(x, n, &rows);
    const long long qld = r4d_rows_pitch(q, n, &qrows);
    const long long sld = r4d_rows_pitch(s, ng, &srows);
    const long long yld = y ? r4d_rows_pitch(y, n, &yrows) : 0;
    if (xld < 0 || qld < 0 || sld < 0 || yld < 0) return R4D_NO(RAD_E_STRIDE);
    if (rows <= 0 || qrows < rows || srows < rows || (y && yrows < rows)) return R4D_NO(RAD_E_SHAPE);
    if ((qld & 3) || ((uintptr_t)q->data & 3u)) return R4D_NO(RAD_E_STRIDE);
    const bool v8 = (xld & 7) == 0 && ((uintptr_t)x->data & 15u) == 0 &&
                    (qld & 7) == 0 && ((uintptr_t)q->data & 7u) == 0;
    const int xvec = ((xld & 3) == 0 && ((uintptr_t)x->data & 7u) == 0) ? 1 : 0;
    const int yvec = v8 ? (y && (yld & 7) == 0 && ((uintptr_t)y->data & 15u) == 0 ? 1 : 0)
                        : (y && (yld & 3) == 0 && ((uintptr_t)y->data & 7u) == 0 ? 1 : 0);
    const float lf = (float)limit;
    int ex = 0;
    const float inv = std::frexp(lf, &ex) == 0.5f && ex > -125 && ex < 126 ? std::ldexp(1.0f, 1 - ex)
                                                                         : 0.0f;
    const NmFastDiv ng_div = nm_make_div((uint32_t)ng);
    const long total_groups = (long)rows * (long)ng;
    const long gpb = (kThreads / 32) * (v8 ? 8 : 4);
    const long blks = (total_groups + gpb - 1) / gpb;
    const bool chain = nm_chain_ok(a, blks);
    const unsigned grid = nm_grid_blks(blks, chain);
#define R4D_RCQ(U, V, CH)                                                                          \
    R4D_EMIT(stream, (relu2_clamped_quant_fp8_g32_kernel<U, V, CH>), dim3(grid), dim3(kThreads), 0,\
             (const uint16_t*)x->data, (uint8_t*)q->data, (float*)s->data,                         \
             y ? (uint16_t*)y->data : nullptr, ar ? (const int32_t*)ar->data : nullptr,            \
             (long)rows, ng_div, (long)xld, (long)qld, (long)sld, (long)yld, lf, inv,              \
             round, xvec, yvec)
    if (v8) {
        if (ue8m0) return chain ? R4D_RCQ(true, true, r4dchain) : R4D_RCQ(true, true, R4dUnchained);
        return chain ? R4D_RCQ(false, true, r4dchain) : R4D_RCQ(false, true, R4dUnchained);
    }
    if (ue8m0) return chain ? R4D_RCQ(true, false, r4dchain) : R4D_RCQ(true, false, R4dUnchained);
    return chain ? R4D_RCQ(false, false, r4dchain) : R4D_RCQ(false, false, R4dUnchained);
#undef R4D_RCQ
}

/* wres_read: s [M, streams n], r [streams], y [M, n]. */
extern "C" int r4d_rad_wres_read(const RadArgs* a, RadStream stream) {
    if (!rad_args_have(a, 3)) return R4D_NO(RAD_E_INVAL);
    const RadTensor *s = &a->t[0], *r = &a->t[1], *y = &a->t[2];
    if (s->dtype != RAD_BF16 || y->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    const long long n = r4d_geti_or(a, "n", 0), ns = r4d_geti_or(a, "streams", 0);
    if (n <= 0 || ns < 1 || ns > kMaxStreams) return R4D_NO(RAD_E_SHAPE);
    int rb = 0;
    long rst = 1;
    const int rc = coef_operand(r, (int)ns, &rb, &rst);
    if (rc != RAD_OK) return R4D_NO(rc);
    long long rows = 0, srows = 0;
    const long long yld = r4d_rows_pitch(y, n, &rows);
    const long long sld = r4d_rows_pitch(s, ns * n, &srows);
    if (yld < 0 || sld < 0) return R4D_NO(RAD_E_STRIDE);
    if (rows <= 0 || srows < rows) return R4D_NO(RAD_E_SHAPE);
    const bool v8 = n % 8 == 0 && sld % 8 == 0 && yld % 8 == 0 && al16(s->data) && al16(y->data);
    const long total = rows * (v8 ? n / 8 : n);
    const long blks = (total + kThreads - 1) / kThreads;
    const bool chain = nm_chain_ok(a, blks);
#define R4D_WR(V, CH)                                                                              \
    R4D_EMIT(stream, (wres_read_kernel<V, CH>), dim3(grid_for(total, chain)), dim3(kThreads), 0,   \
             (const uint16_t*)s->data, r->data, (uint16_t*)y->data, (long)rows, (long)n, (int)ns,  \
             (long)sld, (long)yld, rb, rst)
    if (v8) return chain ? R4D_WR(8, r4dchain) : R4D_WR(8, R4dUnchained);
    return chain ? R4D_WR(1, r4dchain) : R4D_WR(1, R4dUnchained);
#undef R4D_WR
}

/* wres_write: u [M, n], u2 [M, n] (optional), w [streams], ret [streams], s [M, streams n] in
 * place. */
extern "C" int r4d_rad_wres_write(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return R4D_NO(RAD_E_INVAL);
    const RadTensor* u  = r4d_opt(a, 0);
    const RadTensor* u2 = r4d_opt(a, 1);
    const RadTensor* wl = r4d_opt(a, 2);
    const RadTensor* rl = r4d_opt(a, 3);
    const RadTensor* s  = r4d_opt(a, 4);
    if (!u || !wl || !rl || !s || !u->data || !s->data) return R4D_NO(RAD_E_INVAL);
    if (u2 && !u2->data) u2 = nullptr;
    if (u->dtype != RAD_BF16 || s->dtype != RAD_BF16 || (u2 && u2->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    const long long n = r4d_geti_or(a, "n", 0), ns = r4d_geti_or(a, "streams", 0);
    if (n <= 0 || ns < 1 || ns > kMaxStreams) return R4D_NO(RAD_E_SHAPE);
    const double mf = r4d_getf(a, "max_forget", -1.0);
    if (!(mf >= 0.0 && mf <= 1.0)) return R4D_NO(RAD_E_INVAL);
    int wb = 0, rb = 0;
    long wst = 1, rst = 1;
    int rc = coef_operand(wl, (int)ns, &wb, &wst);
    if (rc == RAD_OK) rc = coef_operand(rl, (int)ns, &rb, &rst);
    if (rc != RAD_OK) return R4D_NO(rc);
    long long rows = 0, urows = 0, u2rows = 0;
    const long long sld = r4d_rows_pitch(s, ns * n, &rows);
    const long long uld = r4d_rows_pitch(u, n, &urows);
    const long long u2ld = u2 ? r4d_rows_pitch(u2, n, &u2rows) : 0;
    if (sld < 0 || uld < 0 || u2ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (rows <= 0 || urows < rows || (u2 && u2rows < rows)) return R4D_NO(RAD_E_SHAPE);
    const bool v8 = n % 8 == 0 && sld % 8 == 0 && uld % 8 == 0 && u2ld % 8 == 0 &&
                    al16(s->data) && al16(u->data) && (!u2 || al16(u2->data));
    const long total = rows * (v8 ? n / 8 : n);
    const long blks = (total + kThreads - 1) / kThreads;
    const bool chain = nm_chain_ok(a, blks);
#define R4D_WW(V, CH)                                                                              \
    R4D_EMIT(stream, (wres_write_kernel<V, CH>), dim3(grid_for(total, chain)), dim3(kThreads), 0,  \
             (const uint16_t*)u->data, u2 ? (const uint16_t*)u2->data : nullptr, wl->data,         \
             rl->data, (uint16_t*)s->data, (long)rows, (long)n, (int)ns, (long)uld, (long)u2ld,    \
             (long)sld, wb, wst, rb, rst, (float)mf)
    if (v8) return chain ? R4D_WW(8, r4dchain) : R4D_WW(8, R4dUnchained);
    return chain ? R4D_WW(1, r4dchain) : R4D_WW(1, R4dUnchained);
#undef R4D_WW
}

/* relu2_clamped_had_quant_i8g: x [M, n] bf16 -> q [M, n] i8, s [M, n/128] f32, optional y [M, n]. */
extern "C" int r4d_rad_relu2_clamped_had_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return R4D_NO(RAD_E_INVAL);
    const RadTensor* x = r4d_opt(a, 0);
    const RadTensor* q = r4d_opt(a, 1);
    const RadTensor* s = r4d_opt(a, 2);
    const RadTensor* y = r4d_opt(a, 3);
    if (!x || !q || !s || !x->data || !q->data || !s->data) return R4D_NO(RAD_E_INVAL);
    if (y && !y->data) y = nullptr;
    if (x->dtype != RAD_BF16 || q->dtype != RAD_I8 || s->dtype != RAD_F32 ||
        (y && y->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    const double limit = r4d_getf(a, "limit", 0.0);
    if (!std::isfinite(limit) || !(limit > 0.0)) return R4D_NO(RAD_E_SHAPE);
    const int round = r4d_geti_or(a, "round", 0) != 0;
    const long long group = r4d_geti_or(a, "group", 128);
    const long long n = r4d_geti_or(a, "n", q->rank ? q->shape[q->rank - 1] : 0);
    if ((group != 128 && group != 256) || n <= 0 || (n % group)) return R4D_NO(RAD_E_SHAPE);
    const bool g256 = (group == 256);
    const long long ng = n / group;
    long long rows = 0, qrows = 0, srows = 0, yrows = 0;
    const long long xld = r4d_rows_pitch(x, n, &rows);
    const long long qld = r4d_rows_pitch(q, n, &qrows);
    const long long sld = r4d_rows_pitch(s, ng, &srows);
    const long long yld = y ? r4d_rows_pitch(y, n, &yrows) : 0;
    if (xld < 0 || qld < 0 || sld < 0 || yld < 0) return R4D_NO(RAD_E_STRIDE);
    if (rows <= 0 || qrows < rows || srows < rows || (y && yrows < rows)) return R4D_NO(RAD_E_SHAPE);
    if ((qld & 3) || ((uintptr_t)q->data & 3u)) return R4D_NO(RAD_E_STRIDE);
    const bool v8 = !g256 && (xld & 7) == 0 && ((uintptr_t)x->data & 15u) == 0 &&
                    (qld & 7) == 0 && ((uintptr_t)q->data & 7u) == 0;
    const int xvec = ((xld & 3) == 0 && ((uintptr_t)x->data & 7u) == 0) ? 1 : 0;
    const int yvec = v8 ? (y && (yld & 7) == 0 && ((uintptr_t)y->data & 15u) == 0 ? 1 : 0)
                        : (y && (yld & 3) == 0 && ((uintptr_t)y->data & 7u) == 0 ? 1 : 0);
    const float lf = (float)limit;
    int ex = 0;
    const float inv = std::frexp(lf, &ex) == 0.5f && ex > -125 && ex < 126 ? std::ldexp(1.0f, 1 - ex)
                                                                         : 0.0f;
    const NmFastDiv ng_div = nm_make_div((uint32_t)ng);
    const long total_groups = (long)rows * (long)ng;
    const long gpb = (kThreads / 32) * (v8 ? 2 : 1);
    const long blks = (total_groups + gpb - 1) / gpb;
    const bool chain = nm_chain_ok(a, blks);
    const unsigned grid = nm_grid_blks(blks, chain);
    const bool fast_exact_no_y = !y && (inv != 0.0f) && !round;
    if (g256) {
#define R4D_RCH256(FN, CH)                                                                         \
    R4D_EMIT(stream, (relu2_clamped_had_quant_i8g_g256_kernel<FN, CH>), dim3(grid), dim3(kThreads),\
             0, (const uint16_t*)x->data, (uint8_t*)q->data, (float*)s->data,                      \
             y ? (uint16_t*)y->data : nullptr, (long)rows, ng_div, (long)xld,                      \
             (long)qld, (long)sld, (long)yld, lf, inv, round, xvec, yvec)
        if (fast_exact_no_y) return chain ? R4D_RCH256(true, r4dchain) : R4D_RCH256(true, R4dUnchained);
        return chain ? R4D_RCH256(false, r4dchain) : R4D_RCH256(false, R4dUnchained);
#undef R4D_RCH256
    }
#define R4D_RCH(V, FN, CH)                                                                         \
    R4D_EMIT(stream, (relu2_clamped_had_quant_i8g_kernel<V, FN, CH>), dim3(grid), dim3(kThreads),  \
             0, (const uint16_t*)x->data, (uint8_t*)q->data, (float*)s->data,                      \
             y ? (uint16_t*)y->data : nullptr, (long)rows, ng_div, (long)xld,                      \
             (long)qld, (long)sld, (long)yld, lf, inv, round, xvec, yvec)
    if (v8 && fast_exact_no_y) return chain ? R4D_RCH(true, true, r4dchain) : R4D_RCH(true, true, R4dUnchained);
    if (v8) return chain ? R4D_RCH(true, false, r4dchain) : R4D_RCH(true, false, R4dUnchained);
    return chain ? R4D_RCH(false, false, r4dchain) : R4D_RCH(false, false, R4dUnchained);
#undef R4D_RCH
}

/* wres_read_had_quant_i8g: s [M, streams*n], r [streams], w [n] -> q [M, n] i8, scale [M, n/128],
 * optional out_bf16 [M, n]. */
extern "C" int r4d_rad_wres_read_had_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return R4D_NO(RAD_E_INVAL);
    const RadTensor* st = r4d_opt(a, 0);
    const RadTensor* rl = r4d_opt(a, 1);
    const RadTensor* w  = r4d_opt(a, 2);
    const RadTensor* q  = r4d_opt(a, 3);
    const RadTensor* sc = r4d_opt(a, 4);
    const RadTensor* y  = r4d_opt(a, 5);
    if (!st || !rl || !w || !q || !sc || !st->data || !rl->data || !w->data || !q->data || !sc->data)
        return R4D_NO(RAD_E_INVAL);
    if (y && !y->data) y = nullptr;
    if (st->dtype != RAD_BF16 || q->dtype != RAD_I8 || sc->dtype != RAD_F32 ||
        (w->dtype != RAD_F32 && w->dtype != RAD_BF16) || (y && y->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    const long long n = r4d_geti_or(a, "n", 0), ns = r4d_geti_or(a, "streams", 0);
    const long long group = r4d_geti_or(a, "group", 128);
    if (n <= 0 || ns < 1 || ns > kMaxStreams || (group != 128 && group != 256) || (n % group))
        return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(w) < n) return R4D_NO(RAD_E_SHAPE);
    int rb = 0;
    long rst = 1;
    const int rc = coef_operand(rl, (int)ns, &rb, &rst);
    if (rc != RAD_OK) return R4D_NO(rc);
    const long long ng = n / group;
    long long rows = 0, srows = 0, scrows = 0, yrows = 0;
    const long long qld = r4d_rows_pitch(q, n, &rows);
    const long long sld = r4d_rows_pitch(st, ns * n, &srows);
    const long long scld = r4d_rows_pitch(sc, ng, &scrows);
    const long long yld = y ? r4d_rows_pitch(y, n, &yrows) : 0;
    if (qld < 0 || sld < 0 || scld < 0 || yld < 0) return R4D_NO(RAD_E_STRIDE);
    if (rows <= 0 || srows < rows || scrows < rows || (y && yrows < rows)) return R4D_NO(RAD_E_SHAPE);
    if ((qld & 3) || ((uintptr_t)q->data & 3u)) return R4D_NO(RAD_E_STRIDE);
    const int svec = ((sld & 3) == 0 && (n & 3) == 0 && ((uintptr_t)st->data & 7u) == 0) ? 1 : 0;
    const int yvec = (y && (yld & 3) == 0 && ((uintptr_t)y->data & 7u) == 0) ? 1 : 0;
    const float eps = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    const bool wf32 = w->dtype == RAD_F32;
    const bool g256 = group == 256;
    const bool reg = g256 ? (ng <= 24) : (ng <= 48);
    const bool chain = nm_chain_ok(a, rows);
    const unsigned grid = nm_grid_blks(rows, chain);
#define R4D_WRH(WF, REG, G2, CH)                                                                   \
    R4D_EMIT(stream, (wres_read_had_quant_i8g_kernel<WF, REG, G2, CH>), dim3(grid),                \
             dim3(kThreads), 0, (const uint16_t*)st->data, rl->data, w->data, (uint8_t*)q->data,   \
             (float*)sc->data, y ? (uint16_t*)y->data : nullptr, (long)rows, (long)n, (long)ng,    \
             (int)ns, (long)sld, (long)qld, (long)scld, (long)yld, rb, rst, eps, wadd, svec, yvec)
    if (g256) {
        if (wf32) {
            if (reg) return chain ? R4D_WRH(true, true, true, r4dchain) : R4D_WRH(true, true, true, R4dUnchained);
            return chain ? R4D_WRH(true, false, true, r4dchain) : R4D_WRH(true, false, true, R4dUnchained);
        }
        if (reg) return chain ? R4D_WRH(false, true, true, r4dchain) : R4D_WRH(false, true, true, R4dUnchained);
        return chain ? R4D_WRH(false, false, true, r4dchain) : R4D_WRH(false, false, true, R4dUnchained);
    }
    if (wf32) {
        if (reg) return chain ? R4D_WRH(true, true, false, r4dchain) : R4D_WRH(true, true, false, R4dUnchained);
        return chain ? R4D_WRH(true, false, false, r4dchain) : R4D_WRH(true, false, false, R4dUnchained);
    }
    if (reg) return chain ? R4D_WRH(false, true, false, r4dchain) : R4D_WRH(false, true, false, R4dUnchained);
    return chain ? R4D_WRH(false, false, false, r4dchain) : R4D_WRH(false, false, false, R4dUnchained);
#undef R4D_WRH
}

/* wres_read_had_quant_i8g_dual: s, r0, w0, r1, w1 -> q0, s0, [y0], q1, s1, [y1]. */
extern "C" int r4d_rad_wres_read_had_quant_i8g_dual(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 10) return R4D_NO(RAD_E_INVAL);
    const RadTensor* st = r4d_opt(a, 0);
    const RadTensor* r0 = r4d_opt(a, 1);
    const RadTensor* w0 = r4d_opt(a, 2);
    const RadTensor* r1 = r4d_opt(a, 3);
    const RadTensor* w1 = r4d_opt(a, 4);
    const RadTensor* q0 = r4d_opt(a, 5);
    const RadTensor* s0 = r4d_opt(a, 6);
    const RadTensor* y0 = r4d_opt(a, 7);
    const RadTensor* q1 = r4d_opt(a, 8);
    const RadTensor* s1 = r4d_opt(a, 9);
    const RadTensor* y1 = r4d_opt(a, 10);
    if (!st || !r0 || !w0 || !r1 || !w1 || !q0 || !s0 || !q1 || !s1 ||
        !st->data || !r0->data || !w0->data || !r1->data || !w1->data ||
        !q0->data || !s0->data || !q1->data || !s1->data)
        return R4D_NO(RAD_E_INVAL);
    if (y0 && !y0->data) y0 = nullptr;
    if (y1 && !y1->data) y1 = nullptr;
    if (st->dtype != RAD_BF16 || q0->dtype != RAD_I8 || s0->dtype != RAD_F32 ||
        q1->dtype != RAD_I8 || s1->dtype != RAD_F32 ||
        w0->dtype != w1->dtype || (w0->dtype != RAD_F32 && w0->dtype != RAD_BF16) ||
        (y0 && y0->dtype != RAD_BF16) || (y1 && y1->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    const long long n = r4d_geti_or(a, "n", 0), ns = r4d_geti_or(a, "streams", 0);
    const long long group = r4d_geti_or(a, "group", 128);
    if (n <= 0 || ns < 1 || ns > kMaxStreams || (group != 128 && group != 256) || (n % group))
        return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(w0) < n || r4d_numel(w1) < n) return R4D_NO(RAD_E_SHAPE);
    int r0b = 0, r1b = 0;
    long r0st = 1, r1st = 1;
    int rc = coef_operand(r0, (int)ns, &r0b, &r0st);
    if (rc == RAD_OK) rc = coef_operand(r1, (int)ns, &r1b, &r1st);
    if (rc != RAD_OK) return R4D_NO(rc);
    const long long ng = n / group;
    long long rows = 0, srows = 0, s0rows = 0, y0rows = 0, q1rows = 0, s1rows = 0, y1rows = 0;
    const long long q0ld = r4d_rows_pitch(q0, n, &rows);
    const long long sld  = r4d_rows_pitch(st, ns * n, &srows);
    const long long s0ld = r4d_rows_pitch(s0, ng, &s0rows);
    const long long y0ld = y0 ? r4d_rows_pitch(y0, n, &y0rows) : 0;
    const long long q1ld = r4d_rows_pitch(q1, n, &q1rows);
    const long long s1ld = r4d_rows_pitch(s1, ng, &s1rows);
    const long long y1ld = y1 ? r4d_rows_pitch(y1, n, &y1rows) : 0;
    if (q0ld < 0 || sld < 0 || s0ld < 0 || y0ld < 0 || q1ld < 0 || s1ld < 0 || y1ld < 0)
        return R4D_NO(RAD_E_STRIDE);
    if (rows <= 0 || srows < rows || s0rows < rows || q1rows < rows || s1rows < rows ||
        (y0 && y0rows < rows) || (y1 && y1rows < rows))
        return R4D_NO(RAD_E_SHAPE);
    if ((q0ld & 3) || ((uintptr_t)q0->data & 3u) || (q1ld & 3) || ((uintptr_t)q1->data & 3u))
        return R4D_NO(RAD_E_STRIDE);
    const int svec  = ((sld & 3) == 0 && (n & 3) == 0 && ((uintptr_t)st->data & 7u) == 0) ? 1 : 0;
    const int y0vec = (y0 && (y0ld & 3) == 0 && ((uintptr_t)y0->data & 7u) == 0) ? 1 : 0;
    const int y1vec = (y1 && (y1ld & 3) == 0 && ((uintptr_t)y1->data & 7u) == 0) ? 1 : 0;
    const float eps = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    const bool wf32 = w0->dtype == RAD_F32;
    const bool g256 = group == 256;
    const bool reg = g256 ? (ng <= 24) : (ng <= 48);
    const bool chain = nm_chain_ok(a, rows);
    const unsigned grid = nm_grid_blks(rows, chain);
#define R4D_WRHD(WF, REG, G2, CH)                                                                  \
    R4D_EMIT(stream, (wres_read_had_quant_i8g_dual_kernel<WF, REG, G2, CH>), dim3(grid),           \
             dim3(kThreads), 0, (const uint16_t*)st->data, r0->data, w0->data, r1->data, w1->data, \
             (uint8_t*)q0->data, (float*)s0->data, y0 ? (uint16_t*)y0->data : nullptr,             \
             (uint8_t*)q1->data, (float*)s1->data, y1 ? (uint16_t*)y1->data : nullptr,             \
             (long)rows, (long)n, (long)ng, (int)ns, (long)sld, (long)q0ld, (long)s0ld,            \
             (long)y0ld, (long)q1ld, (long)s1ld, (long)y1ld, r0b, r0st, r1b, r1st, eps, wadd,      \
             svec, y0vec, y1vec)
    if (g256) {
        if (wf32) {
            if (reg) return chain ? R4D_WRHD(true, true, true, r4dchain) : R4D_WRHD(true, true, true, R4dUnchained);
            return chain ? R4D_WRHD(true, false, true, r4dchain) : R4D_WRHD(true, false, true, R4dUnchained);
        }
        if (reg) return chain ? R4D_WRHD(false, true, true, r4dchain) : R4D_WRHD(false, true, true, R4dUnchained);
        return chain ? R4D_WRHD(false, false, true, r4dchain) : R4D_WRHD(false, false, true, R4dUnchained);
    }
    if (wf32) {
        if (reg) return chain ? R4D_WRHD(true, true, false, r4dchain) : R4D_WRHD(true, true, false, R4dUnchained);
        return chain ? R4D_WRHD(true, false, false, r4dchain) : R4D_WRHD(true, false, false, R4dUnchained);
    }
    if (reg) return chain ? R4D_WRHD(false, true, false, r4dchain) : R4D_WRHD(false, true, false, R4dUnchained);
    return chain ? R4D_WRHD(false, false, false, r4dchain) : R4D_WRHD(false, false, false, R4dUnchained);
#undef R4D_WRHD
}

/* gdp_gate_norm_had_quant_i8g: z [M, n], o [M, n], w [n] -> q [M, n] i8, scale [M, n/128],
 * optional out_bf16 [M, n] at head_dim = 64, group = 128. */
extern "C" int r4d_rad_gdp_gate_norm_had_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return R4D_NO(RAD_E_INVAL);
    const RadTensor* z  = r4d_opt(a, 0);
    const RadTensor* o  = r4d_opt(a, 1);
    const RadTensor* w  = r4d_opt(a, 2);
    const RadTensor* q  = r4d_opt(a, 3);
    const RadTensor* sc = r4d_opt(a, 4);
    const RadTensor* y  = r4d_opt(a, 5);
    if (!z || !o || !w || !q || !sc || !z->data || !o->data || !w->data || !q->data || !sc->data)
        return R4D_NO(RAD_E_INVAL);
    if (y && !y->data) y = nullptr;
    if (z->dtype != RAD_BF16 || o->dtype != RAD_BF16 || q->dtype != RAD_I8 || sc->dtype != RAD_F32 ||
        (w->dtype != RAD_F32 && w->dtype != RAD_BF16) || (y && y->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    const long long n = r4d_geti_or(a, "n", 0), hd = r4d_geti_or(a, "head_dim", 64);
    const long long group = r4d_geti_or(a, "group", 128);
    if (n <= 0 || hd != 64 || group != 128 || (n & 127)) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(w) < n) return R4D_NO(RAD_E_SHAPE);
    const long long ng = n / 128;
    long long rows = 0, zrows = 0, orows = 0, scrows = 0, yrows = 0;
    const long long qld  = r4d_rows_pitch(q, n, &rows);
    const long long zld  = r4d_rows_pitch(z, n, &zrows);
    const long long old  = r4d_rows_pitch(o, n, &orows);
    const long long scld = r4d_rows_pitch(sc, ng, &scrows);
    const long long yld  = y ? r4d_rows_pitch(y, n, &yrows) : 0;
    if (qld < 0 || zld < 0 || old < 0 || scld < 0 || yld < 0) return R4D_NO(RAD_E_STRIDE);
    if (rows <= 0 || zrows < rows || orows < rows || scrows < rows || (y && yrows < rows))
        return R4D_NO(RAD_E_SHAPE);
    if ((qld & 3) || ((uintptr_t)q->data & 3u)) return R4D_NO(RAD_E_STRIDE);
    const bool v8 = (zld & 7) == 0 && ((uintptr_t)z->data & 15u) == 0 &&
                    (old & 7) == 0 && ((uintptr_t)o->data & 15u) == 0 &&
                    (qld & 7) == 0 && ((uintptr_t)q->data & 7u) == 0 &&
                    ((uintptr_t)w->data & 15u) == 0;
    const int zvec = ((zld & 3) == 0 && ((uintptr_t)z->data & 7u) == 0) ? 1 : 0;
    const int ovec = ((old & 3) == 0 && ((uintptr_t)o->data & 7u) == 0) ? 1 : 0;
    const int yvec = v8 ? (y && (yld & 7) == 0 && ((uintptr_t)y->data & 15u) == 0 ? 1 : 0)
                        : (y && (yld & 3) == 0 && ((uintptr_t)y->data & 7u) == 0 ? 1 : 0);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    const NmFastDiv ng_div = nm_make_div((uint32_t)ng);
    const long total_groups = (long)rows * (long)ng;
    const long gpb = (kThreads / 32) * (v8 ? 2 : 1);
    const long blks = (total_groups + gpb - 1) / gpb;
    const bool wf32 = w->dtype == RAD_F32;
    const bool chain = nm_chain_ok(a, blks);
    const unsigned grid = nm_grid_blks(blks, chain);
#define R4D_GGN(WF, V, CH)                                                                         \
    R4D_EMIT(stream, (gdp_gate_norm_had_quant_i8g_kernel<WF, V, CH>), dim3(grid), dim3(kThreads),  \
             0, (const uint16_t*)z->data, (const uint16_t*)o->data, w->data, (uint8_t*)q->data,    \
             (float*)sc->data, y ? (uint16_t*)y->data : nullptr, (long)rows, ng_div, (long)zld,    \
             (long)old, (long)qld, (long)scld, (long)yld, eps, zvec, ovec, yvec)
    if (v8) {
        if (wf32) return chain ? R4D_GGN(true, true, r4dchain) : R4D_GGN(true, true, R4dUnchained);
        return chain ? R4D_GGN(false, true, r4dchain) : R4D_GGN(false, true, R4dUnchained);
    }
    if (wf32) return chain ? R4D_GGN(true, false, r4dchain) : R4D_GGN(true, false, R4dUnchained);
    return chain ? R4D_GGN(false, false, r4dchain) : R4D_GGN(false, false, R4dUnchained);
#undef R4D_GGN
}
