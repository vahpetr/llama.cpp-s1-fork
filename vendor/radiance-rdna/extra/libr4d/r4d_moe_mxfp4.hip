/* Canonical MXFP4 experts: packed E2M1 codes and E8M0 bytes remain in their
 * source layout, including mapped host expert tables. A wave decodes packed
 * words into exact E4M3 staging bytes for FP8 WMMA. Activation then weight
 * scales fold in F32 per 32 values, matching the reference grouping. */
#include <hip/hip_runtime.h>
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_fp8_wmma.h"
#include "r4d_mxfp4.h"
#include "r4d_q8.h"
#include <climits>
#include <cmath>
#include <algorithm>
#include <cstring>

namespace {
struct MxMeta {
    long wstep[2], sstep[2];
    int wrow[2], srow[2], n[2], k[2];
    long ar, asr, yr, qsr;
    int T, Arows, N, K, experts, topk, sorted_a, parts;
    int stage_out, out16, ag32, as16, no_zero_tail;
    float limit, inv_limit;
    int relu2_round, ue8m0;
};
__device__ const uint8_t* entry(const void* base, long step, int e) {
    return step ? (const uint8_t*)base + (long)e * step : ((const uint8_t* const*)base)[e];
}
/* E2M1 values are exactly representable in E4M3. Stage those codes directly,
 * use FP8 WMMA, and fold each 32-wide E8M0 scale into the F32 accumulator.
 * No persistent expansion or checkpoint relayout is needed. */
/* Eight codes of a packed word to their E4M3 bytes in k order, by table (r4d_mxfp4.h, v_perm on
 * the magnitude): the bytes of the bytewise arithmetic decode in about a third of the
 * instructions. */
__device__ __forceinline__ uint2 mx_codes8(uint32_t packed) {
    uint32_t lo, hi;
    /* Row 0 of kMxfp4Mag as immediates: exact e2m1 bytes, E8M0 scale folded in F32. */
    r4d_mxfp4_unpack8_t(packed, 0x3c383000u, 0x4c484440u, &lo, &hi);
    return uint2{ lo, hi };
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
__device__ __forceinline__ float mx_limit_tanh_pos(float v, float limit, float neg_k,
                                                   float small_thr) {
    const float e = __builtin_amdgcn_exp2f(v * neg_k);
    const float big_t = fmaf(-limit, e, limit) * __builtin_amdgcn_rcpf(1.0f + e);
    return v < small_thr ? v : big_t;
}
__device__ __forceinline__ float mx_relu2c_f32(float y_f32, float limit, float inv_limit,
                                               int round) {
    const float yp = (y_f32 <= 0.0f) ? 0.0f : y_f32;
    const float v = bf16w_hi(bf16_hi_rne_nan(yp));
    const float neg_k = inv_limit != 0.0f ? (inv_limit * (-2.8853900817779268147f))
                                          : (-2.8853900817779268147f / limit);
    float t = mx_limit_tanh_pos(v, limit, neg_k, 0.004f * limit);
    if (round) t = bf16w_hi(bf16_hi_rne(t));
    return bf16w_hi(bf16_hi_rne(t * t));
}
__device__ __forceinline__ uint16_t mx_relu2c_h(float y_f32, float limit, float inv_limit,
                                                int round) {
    return (uint16_t)(__float_as_uint(mx_relu2c_f32(y_f32, limit, inv_limit, round)) >> 16);
}
/* Fused ReLU2-clamped activation + per-32 FP8 quantization from packed, XOR-swizzled ReLU0-clamped
 * BF16 LDS rows (PO = 2 * BN bytes, 32-bit dword swizzle d_phys = d ^ ((r&1)<<3) ^ ((r&8)<<1)).
 * Pre-clamping negative elements to +0.0f and rounding to BF16 during LDS staging halves epilogue
 * LDS footprint (single-pass for all BM <= 128), halves LDS reads to one 16-byte load per 8 cols,
 * reduces zero-wave detection to a single integer OR + ballot, and keeps tanh/quant32 inside one
 * rolled loop for L0 I$ residency and full TRANS/VALU overlap. */
template <int Threads, int BN>
__device__ __forceinline__ void mx_relu2_quant32_from_bf16_lds(
    const uint32_t* ob_u32, int live_rows, int first, int col0, uint8_t* q_out, float* qs,
    const MxMeta& m) {
    static_assert(BN >= 64 && BN % 64 == 0 && Threads % 4 == 0,
                  "bf16 quant32 LDS staging requires BN >= 64 multiple of 64");
    constexpr int kGpr = BN / 32;
    constexpr int kSubgroups = Threads / 4;
    constexpr int kPoDw = BN / 2;
    const int tid = threadIdx.x;
    const int sg = tid >> 2, slane = tid & 3;
    const int total_grps = live_rows * kGpr;
    const float limit = m.limit, inv_limit = m.inv_limit;
    const float neg_k = inv_limit != 0.0f ? (inv_limit * (-2.8853900817779268147f))
                                          : (-2.8853900817779268147f / limit);
    const float small_thr = 0.004f * limit;
    const bool rround = (m.relu2_round != 0);
    const bool ue8m0 = (m.ue8m0 != 0);
    auto act4 = [&](float& a0, float& a1, float& a2, float& a3) __attribute__((always_inline)) {
        float w[4] = { a0, a1, a2, a3 };
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = mx_limit_tanh_pos(w[k], limit, neg_k, small_thr);
        if (rround) {
#pragma unroll
            for (int k = 0; k < 4; ++k) w[k] = bf16w_hi(bf16_hi_rne(w[k]));
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = bf16w_hi(bf16_hi_rne(w[k] * w[k]));
        a0 = w[0];
        a1 = w[1];
        a2 = w[2];
        a3 = w[3];
    };
    for (int idx = sg; idx < total_grps; idx += kSubgroups) {
        const int lr = idx / kGpr;
        const int g = idx % kGpr;
        const int n0 = col0 + g * 32;
        if (n0 >= m.N) continue;
        const int d_phys = (g * 16 + slane * 4) ^ ((lr & 1) << 3) ^ ((lr & 8) << 1);
        const r4d_u32x4 in = *reinterpret_cast<const r4d_u32x4*>(ob_u32 + lr * kPoDw + d_phys);
        const long row_out = (long)(first + lr);
        uint8_t* qdst = q_out + row_out * m.yr + n0 + slane * 8;
        const uint32_t nz_mask =
            __builtin_amdgcn_ballot_w32((in[0] | in[1] | in[2] | in[3]) != 0u);
        if (nz_mask == 0u) {
            if (slane == 0) qs[row_out * m.qsr + (n0 >> 5)] = 1.0f;
            if (m.out16) {
                *reinterpret_cast<uint2*>(qdst) = make_uint2(0u, 0u);
            } else {
                const uint32_t z[2] = { 0u, 0u };
                __builtin_memcpy(qdst, z, 8);
            }
            continue;
        }
        float v0 = bf16w_lo(in[0]), v1 = bf16w_hi(in[0]);
        float v2 = bf16w_lo(in[1]), v3 = bf16w_hi(in[1]);
        float v4 = bf16w_lo(in[2]), v5 = bf16w_hi(in[2]);
        float v6 = bf16w_lo(in[3]), v7 = bf16w_hi(in[3]);
        act4(v0, v1, v2, v3);
        sched_barrier();
        act4(v4, v5, v6, v7);
        const float m0 = fmaxf(fmaxf(v0, v1), v2);
        const float m1 = fmaxf(fmaxf(v3, v4), v5);
        float am = fmaxf(fmaxf(m0, m1), fmaxf(v6, v7));
        am = fmaxf(am, r4d_xor_lane<2>(am));
        am = fmaxf(am, r4d_xor_lane<1>(am));
        const float sc = am > 0.0f
                             ? (ue8m0 ? mx_ue8m0_ceil(am * (1.0f / 448.0f))
                                      : am * (1.0f / 448.0f))
                             : 1.0f;
        if (slane == 0) qs[row_out * m.qsr + (n0 >> 5)] = sc;
        const float isc = ue8m0 ? mx_ue8m0_inv(sc) : (1.0f / sc);
        const uint32_t pk0 = q8_pack4<false>(v0, v1, v2, v3, isc);
        const uint32_t pk1 = q8_pack4<false>(v4, v5, v6, v7, isc);
        if (m.out16) {
            *reinterpret_cast<uint2*>(qdst) = make_uint2(pk0, pk1);
        } else {
            const uint32_t pks[2] = { pk0, pk1 };
            __builtin_memcpy(qdst, pks, 8);
        }
    }
}
template <int Threads, int BN, int PO, int MaxRows = 0>
__device__ __forceinline__ void mx_quant32_from_lds(const uint8_t* ob, int live_rows, int first,
                                                    int col0, uint8_t* q_out, float* qs,
                                                    const MxMeta& m) {
    static_assert(BN % 32 == 0 && Threads % 4 == 0 && PO % 16 == 0,
                  "quant32 LDS staging requires 32-col groups and 16-byte aligned rows");
    constexpr int kGpr = BN / 32;
    constexpr int kSubgroups = Threads / 4;
    const int tid = threadIdx.x;
    const int sg = tid >> 2, slane = tid & 3;
    const int total_grps = live_rows * kGpr;
    auto do_grp = [&](int idx) __attribute__((always_inline)) {
        const int r = idx / kGpr;
        const int g = idx % kGpr;
        const int n0 = col0 + g * 32;
        if (n0 >= m.N) return;
        const int c_off = g * 32 + slane * 8;
        const uint4 in = *reinterpret_cast<const uint4*>(ob + r * PO + 2 * c_off);
        const uint32_t w[4] = { in.x, in.y, in.z, in.w };
        float v[8];
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            v[2 * q4] = bf16_to_f32((uint16_t)w[q4]);
            v[2 * q4 + 1] = bf16_to_f32((uint16_t)(w[q4] >> 16));
        }
        float m0 = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        float m1 = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])));
        float am = fmaxf(m0, m1);
        am = fmaxf(am, r4d_xor_lane<2>(am));
        am = fmaxf(am, r4d_xor_lane<1>(am));
        const float sc = am > 0.0f
                             ? (m.ue8m0 ? mx_ue8m0_ceil(am * (1.0f / 448.0f))
                                        : am * (1.0f / 448.0f))
                             : 1.0f;
        const long row_out = (long)(first + r);
        if (slane == 0) qs[row_out * m.qsr + (n0 >> 5)] = sc;
        const float isc = m.ue8m0 ? mx_ue8m0_inv(sc) : (1.0f / sc);
        const uint32_t pk0 = q8_pack4<false>(v[0], v[1], v[2], v[3], isc);
        const uint32_t pk1 = q8_pack4<false>(v[4], v[5], v[6], v[7], isc);
        uint8_t* qdst = q_out + row_out * m.yr + n0 + slane * 8;
        if (m.out16) {
            *reinterpret_cast<uint2*>(qdst) = make_uint2(pk0, pk1);
        } else {
            const uint32_t pks[2] = { pk0, pk1 };
            __builtin_memcpy(qdst, pks, 8);
        }
    };
    if constexpr (MaxRows > 0 && MaxRows * kGpr <= kSubgroups) {
        if (sg < total_grps) do_grp(sg);
    } else {
        for (int idx = sg; idx < total_grps; idx += kSubgroups) do_grp(idx);
    }
}
/* Register-only per-32 FP8 quantization for one 32-column group owned by a 16-lane half-wave
 * (lane c = 0..15 holds pre-activated BF16-rounded values v0 for column c and v1 for 16 + c).
 * All 32 wave lanes must be active on entry so DPP exchanges cover both half-waves; valid_r gates
 * global stores. */
__device__ __forceinline__ void mx_reg_quant32_row(float v0, float v1, bool valid_r, int row_out,
                                                   int group_col0, int c, uint8_t* q_out, float* qs,
                                                   const MxMeta& m) {
    float am = fmaxf(fabsf(v0), fabsf(v1));
    am = fmaxf(am, r4d_xor_lane<8>(am));
    am = fmaxf(am, r4d_xor_lane<4>(am));
    am = fmaxf(am, r4d_xor_lane<2>(am));
    am = fmaxf(am, r4d_xor_lane<1>(am));
    const float sc = am > 0.0f
                         ? (m.ue8m0 ? mx_ue8m0_ceil(am * (1.0f / 448.0f))
                                    : am * (1.0f / 448.0f))
                         : 1.0f;
    const long row_l = (long)row_out;
    if (valid_r && c == 0) qs[row_l * m.qsr + (group_col0 >> 5)] = sc;
    const float isc = m.ue8m0 ? mx_ue8m0_inv(sc) : (1.0f / sc);
    const float s0 = fminf(fmaxf(v0 * isc, -448.0f), 448.0f);
    const float s1 = fminf(fmaxf(v1 * isc, -448.0f), 448.0f);
    const uint32_t b01 = (uint32_t)__builtin_amdgcn_cvt_pk_fp8_f32(s0, s1, 0, false);
    const uint32_t p1 = r4d_xor_lane_u32<1>(b01);
    const uint32_t lo2 = __builtin_amdgcn_perm(p1, b01, 0x05010400u);
    const uint32_t p2 = r4d_xor_lane_u32<2>(lo2);
    const uint32_t pk_lo = __builtin_amdgcn_perm(p2, lo2, 0x05040100u);
    const uint32_t pk_hi = __builtin_amdgcn_perm(p2, lo2, 0x07060302u);
    const uint32_t send4 = (c & 4) ? pk_lo : pk_hi;
    const uint32_t recv4 = r4d_xor_lane_u32<4>(send4);
    const uint32_t w_lo = (c & 4) ? recv4 : pk_lo;
    const uint32_t w_hi = (c & 4) ? pk_hi : recv4;
    if (valid_r && (c & 3) == 0) {
        const int byte_off = ((c & 4) ? 16 : 0) + (c & 8);
        uint8_t* qdst = q_out + row_l * m.yr + group_col0 + byte_off;
        if (m.out16) {
            *reinterpret_cast<uint2*>(qdst) = make_uint2(w_lo, w_hi);
        } else {
            const uint32_t pks[2] = { w_lo, w_hi };
            __builtin_memcpy(qdst, pks, 8);
        }
    }
}
template <int Threads, int ColSpan>
__device__ __forceinline__ void mx_zero_tail_fp8(int r0, int rows, int colb, uint8_t* q_out,
                                                 float* qs, const MxMeta& m) {
    const int tid = threadIdx.x;
    if (rows <= 0) return;
    const int col_end = min(colb + ColSpan, m.N);
    const int n_cols = col_end - colb;
    if (n_cols <= 0) return;
    const int g0 = colb >> 5;
    const int ng = n_cols >> 5;
    if (m.out16) {
        const int kCols8 = n_cols >> 3;
        const long total8 = (long)rows * kCols8;
        for (long i = tid; i < total8; i += Threads) {
            const int r = r0 + (int)(i / kCols8);
            const int n = colb + (int)(i % kCols8) * 8;
            *reinterpret_cast<uint2*>(q_out + (long)r * m.yr + n) = make_uint2(0u, 0u);
        }
    } else {
        const long total = (long)rows * n_cols;
        for (long i = tid; i < total; i += Threads) {
            const int r = r0 + (int)(i / n_cols);
            const int n = colb + (int)(i % n_cols);
            q_out[(long)r * m.yr + n] = 0;
        }
    }
    const long total_s = (long)rows * ng;
    for (long i = tid; i < total_s; i += Threads) {
        const int r = r0 + (int)(i / ng);
        const int g = g0 + (int)(i % ng);
        qs[(long)r * m.qsr + g] = 1.0f;
    }
}
/* The row-group form: a one-wave block per (16 columns, 16 sorted rows), the rows split at each
 * expert boundary. */
__device__ __forceinline__ void moe_mxfp4_fp8_body(const uint8_t* a, const float* as,
                                                   const void* w0, const void* s0, const void* w1,
                                                   const void* s1, const int* sorted,
                                                   const int* offset, uint16_t* y, MxMeta m) {
    __shared__ __align__(16) uint8_t aa[16 * 136], bb[16 * 136];
    const int tid = threadIdx.x, lane = tid & 31, col0 = blockIdx.x * 16;
    const int first = blockIdx.y * 16, group_end = min((int)(blockIdx.y + 1) * 16, m.T);
    for (int start = first; start < group_end;) {
        if (start < offset[0]) {
            start = min(group_end, offset[0]);
            continue;
        }
        if (offset[m.experts] <= start) {
            if (m.no_zero_tail) break;
            if (tid < 16 && col0 + tid < m.N) y[(long)start * m.yr + col0 + tid] = 0;
            ++start;
            continue;
        }
        if (sorted[start] < 0) {
            if (tid < 16 && col0 + tid < m.N) y[(long)start * m.yr + col0 + tid] = 0;
            ++start;
            continue;
        }
        int lo = 0, hi = m.experts;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) / 2;
            if (offset[mid] <= start)
                lo = mid;
            else
                hi = mid;
        }
        const int cls = lo & 1, end = min(group_end, offset[lo + 1]);
        if (end <= start) return;
        const auto* w = entry(cls ? w1 : w0, m.wstep[cls], lo / 2);
        const auto* ws = entry(cls ? s1 : s0, m.sstep[cls], lo / 2);
        auto total = r4d_fp8::acc_zero();
        for (int kb = 0; kb < m.k[cls]; kb += 128) {
            for (int j = tid; j < 16 * 16; j += 32) {
                const int r = j / 16, d = (j % 16) * 8;
                const int ar = start + r < end && sorted[start + r] >= 0
                                   ? (m.sorted_a ? start + r : sorted[start + r] / m.topk)
                                   : -1;
                uint2 av{};
                if (ar >= 0 && ar < m.Arows) __builtin_memcpy(&av, a + (long)ar * m.ar + kb + d, 8);
                *reinterpret_cast<uint2*>(aa + r * 136 + d) = av;
            }
            for (int j = tid; j < 16 * 16; j += 32) {
                const int r = j / 16, d = (j % 16) * 8;
                const int n = col0 + r, part = n / (m.N / m.parts), within = n % (m.N / m.parts);
                const int wn = part * (m.n[cls] / m.parts) + within;
                uint32_t packed = 0;
                if (n < m.N && within < m.n[cls] / m.parts)
                    __builtin_memcpy(&packed, w + (long)wn * m.wrow[cls] + (kb + d) / 2, 4);
                *reinterpret_cast<uint2*>(bb + r * 136 + d) = mx_codes8(packed);
            }
            lds_barrier();
            const int n = col0 + (lane & 15), part = n / (m.N / m.parts),
                      within = n % (m.N / m.parts);
            const int wn = part * (m.n[cls] / m.parts) + within;
            const bool valid = n < m.N && within < m.n[cls] / m.parts;
#pragma unroll
            for (int group = 0; group < 4; ++group) {
                const int exp = valid ? ws[(long)wn * m.srow[cls] + kb / 32 + group] : 127;
                auto raw = r4d_fp8::acc_zero();
#pragma unroll
                for (int k = group * 32; k < (group + 1) * 32; k += 16)
                    raw = r4d_fp8::mma(r4d_fp8::frag<128>(aa, 0, k, lane),
                                       r4d_fp8::frag<128>(bb, 0, k, lane), raw);
                // E8M0 maps directly to the F32 exponent field; code zero is 2^-127,
                // a representable subnormal, and code 255 is NaN.
                const float scale = __uint_as_float(exp == 255 ? 0x7fc00000u
                                                    : exp      ? ((uint32_t)exp << 23)
                                                               : 0x00400000u);
#pragma unroll
                for (int row = 0; row < 8; ++row) {
                    const int r = start + (lane >> 4) * 8 + row;
                    if (r < end) {
                        const int ar = sorted[r] < 0 ? -1 : m.sorted_a ? r : sorted[r] / m.topk;
                        if (ar >= 0 && ar < m.Arows)
                            total[row] += raw[row] * as[(long)ar * m.asr + (m.ag32 ? (kb / 32 + group) : (kb / 128))] * scale;
                    }
                }
            }
            lds_barrier();
        }
#pragma unroll
        for (int row = 0; row < 8; ++row) {
            const int r = start + (lane >> 4) * 8 + row, n = col0 + (lane & 15);
            if (r < end && n < m.N) y[(long)r * m.yr + n] = f32_to_bf16(total[row]);
        }
        start = end;
    }
}
template <class CH>
__global__ void moe_mxfp4_fp8_kernel(const uint8_t* a, const float* as, const void* w0,
                                     const void* s0, const void* w1, const void* s1,
                                     const int* sorted, const int* offset, uint16_t* y, MxMeta m) {
    if (CH::on) r4d_chain_wait();
    moe_mxfp4_fp8_body(a, as, w0, s0, w1, s1, sorted, offset, y, m);
    if (CH::on) r4d_chain_done();
}

/* An expert's weight and exponent rows reached through entry() are generic pointers, so their loads
 * compile to flat loads, which every LDS wait (s_wait_dscnt) also waits for: a barrier then stalls
 * on the prefetch. The tables hold device or device-mapped host addresses, so a global load reads
 * the same bytes. Byte-aligned, as a stacked plane's row pitch may be odd. */
typedef r4d_u32x4 mx_g16 __attribute__((aligned(1)));
typedef uint32_t mx_g4 __attribute__((aligned(1)));
__device__ __forceinline__ r4d_u32x4 mx_ldg16(const uint8_t* p) {
    return *(const __attribute__((address_space(1))) mx_g16*)p;
}
__device__ __forceinline__ float4 mx_ldg_f4(const float* p) {
    const r4d_u32x4 v = mx_ldg16((const uint8_t*)p);
    return make_float4(__uint_as_float(v[0]), __uint_as_float(v[1]),
                       __uint_as_float(v[2]), __uint_as_float(v[3]));
}
__device__ __forceinline__ uint32_t mx_ldg4(const uint8_t* p) {
    return *(const __attribute__((address_space(1))) mx_g4*)p;
}
/* Resolve the `want`-th non-empty expert directly in wave registers from L0/L1, avoiding
 * LDS offset staging and two workgroup barriers per block. Every scan load is lane-indexed
 * so chained launches with r4d_chain_wait_vec() remain free of non-kernarg scalar loads. */
__device__ __forceinline__ bool mx_find_live_expert(const int* offset, int experts, int want,
                                                    int lane, int& e_out, int& lo_out,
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
                           ? ((base + 128 + lane < experts) ? offset[base + 128 + lane]
                                                            : total_rows)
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
/* The GLM prefill form: jobs of 32 rows of one expert by 64 columns, eight waves, with its loads a
 * stage ahead. Expert e begins at job floor(offset[e]/32)+e: the extra job per expert bounds the
 * padding without a prefix-sum pass, and every live job owns one row tile of one expert, so hot
 * experts still spread across independent blocks. A job's row table resolves into LDS once; the
 * next 128 of K (activation bytes, weight codes, an exponent dword a column, the activation
 * scales) is loaded into registers while the current stage computes from LDS, where a form that
 * loads after the barrier waits on three dependent latencies a stage: the routing entry, the
 * activation row it names, and the exponent bytes. A job begins at its first row even when that
 * slot is dropped; rows are independent, so the bytes are the same.
 * The exponents are decoded once, at staging; the fold carries no row predicate, the epilogue
 * writes a dropped row's zero instead.
 * One stage ahead only: a deeper prefetch measured slower on the expert-major forms. The barriers
 * order LDS only (lds_barrier), so the prefetch stays in flight across them and L0 keeps the
 * activation rows the next column block reads. */
template <bool AG32 = false, bool FUSED_RELU2_FP8 = false>
__device__ __forceinline__ void moe_mxfp4_prefill_body(const uint8_t* a, const float* as,
                                                       const void* w0, const void* s0,
                                                       const void* w1, const void* s1,
                                                       const int* sorted, const int* offset,
                                                       void* y_out, float* qs, MxMeta m) {
    constexpr int BN = 64, BM = 32, Threads = 256, P = 136;
    constexpr int SA_N = AG32 ? 4 * BM : BM;
    static_assert(BM * 128 / 16 == Threads && BN * 64 / 16 == Threads && BN + SA_N <= Threads &&
                      (!FUSED_RELU2_FP8 || BN * P >= BM * (2 * BN + 16)),
                  "one 16-byte chunk a thread and operand");
    __shared__ __align__(16) uint8_t aa[BM * P], bb[BN * P];
    __shared__ __align__(16) float ss[4 * BN];
    __shared__ __align__(16) float sa[SA_N];
    __shared__ int src[BM];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, col0 = blockIdx.x * BN;
    const int wave_col = wave & 3, wave_row = wave >> 2;
    const int off0 = offset[0];
    const int job = blockIdx.y, tail = (offset[m.experts] - off0) / BM + m.experts;
    if (job >= tail) {
        if (m.no_zero_tail) return;
        const int r0 = offset[m.experts] + (job - tail) * BM;
        if constexpr (FUSED_RELU2_FP8) {
            mx_zero_tail_fp8<Threads, BN>(r0, min(r0 + BM, m.T) - r0, col0,
                                          reinterpret_cast<uint8_t*>(y_out), qs, m);
        } else {
            uint16_t* y = reinterpret_cast<uint16_t*>(y_out);
            for (int r = r0; r < min(r0 + BM, m.T); ++r)
                if (tid < BN && col0 + tid < m.N) y[(long)r * m.yr + col0 + tid] = 0;
        }
        return;
    }
    int lo = 0, hi = m.experts;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) / 2;
        if ((offset[mid] - off0) / BM + mid <= job)
            lo = mid;
        else
            hi = mid;
    }
    const int first = offset[lo] + (job - ((offset[lo] - off0) / BM + lo)) * BM,
              end = min(first + BM, offset[lo + 1]);
    if (first >= end) return;
    const int cls = lo & 1, kc = m.k[cls], pw = m.N / m.parts, cw = m.n[cls] / m.parts;
    const auto* w = entry(cls ? w1 : w0, m.wstep[cls], lo / 2);
    const auto* ws = entry(cls ? s1 : s0, m.sstep[cls], lo / 2);
    if (tid < BM) {
        const int r = first + tid, flat = r < end ? sorted[r] : -1;
        const int ar = flat < 0 ? -1 : m.sorted_a ? r : flat / m.topk;
        src[tid] = ar >= 0 && ar < m.Arows ? ar : -1;
    }
    // The block's columns are fixed, so each thread's weight row and exponent row are too.
    const int wcol = tid >> 2, wd = (tid & 3) * 16, wn_c = col0 + wcol, wn_w = wn_c % pw;
    const bool wvalid = wn_c < m.N && wn_w < cw;
    const uint8_t* wp = w + (long)((wn_c / pw) * cw + wn_w) * m.wrow[cls] + wd;
    const int en_c = col0 + tid, en_w = en_c % pw;
    const bool evalid = tid < BN && en_c < m.N && en_w < cw;
    const uint8_t* ep = ws + (long)((en_c / pw) * cw + en_w) * m.srow[cls];
    lds_barrier();
    const int arow = tid >> 3, ad = (tid & 7) * 16, a_src = src[arow];
    const uint8_t* ap = a + (long)max(a_src, 0) * m.ar + ad;
    const int sa_idx = tid - BN;
    const int sa_row = AG32 ? (sa_idx >> 2) : sa_idx;
    const int sa_g = AG32 ? (sa_idx & 3) : 0;
    const int sa_src = sa_idx >= 0 && sa_idx < SA_N ? src[sa_row] : -1;
    const float* asp = as + (long)max(sa_src, 0) * m.asr;
    const int rowbase = wave_row * 16 + (lane >> 4) * 8, mycol = wave_col * 16 + (lane & 15);
    const bool live = first + wave_row * 16 < end;
    bool rv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) rv[j] = src[rowbase + j] >= 0;
    r4d_u32x4 ra, rw;
    uint32_t rs = 0x7f7f7f7fu;
    float rsa = 0;
    auto load = [&](int k0) {
        ra = r4d_u32x4{ 0, 0, 0, 0 };
        if (a_src >= 0) __builtin_memcpy(&ra, ap + k0, 16);
        rw = r4d_u32x4{ 0, 0, 0, 0 };
        if (wvalid) rw = mx_ldg16(wp + k0 / 2);
        if (evalid) rs = mx_ldg4(ep + k0 / 32);
        if (sa_src >= 0) rsa = asp[AG32 ? (k0 / 32 + sa_g) : (k0 / 128)];
    };
    auto store = [&]() {
        *reinterpret_cast<r4d_u32x4*>(aa + arow * P + ad) = ra;
#pragma unroll
        for (int t = 0; t < 4; ++t)
            *reinterpret_cast<uint2*>(bb + wcol * P + 2 * wd + 8 * t) = mx_codes8(rw[t]);
        if (tid < BN) {
            // E8M0 maps directly to the F32 exponent field; code zero is 2^-127, a representable
            // subnormal, and code 255 is NaN.
            float sc[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t exp = (rs >> (8 * g)) & 0xffu;
                sc[g] = __uint_as_float(exp == 255 ? 0x7fc00000u : exp ? (exp << 23) : 0x00400000u);
            }
            *reinterpret_cast<float4*>(ss + 4 * tid) = make_float4(sc[0], sc[1], sc[2], sc[3]);
        }
        if (sa_idx >= 0 && sa_idx < SA_N) sa[sa_idx] = rsa;
    };
    auto total = r4d_fp8::acc_zero();
    load(0);
    for (int k0 = 0; k0 < kc; k0 += 128) {
        store();
        lds_barrier();
        if (k0 + 128 < kc) load(k0 + 128);
        if (live) {
            const float4 sc4 = *reinterpret_cast<const float4*>(ss + 4 * mycol);
            const float scales[4] = { sc4.x, sc4.y, sc4.z, sc4.w };
            float activation[8];
            if constexpr (!AG32) {
                const float4 a0 = *reinterpret_cast<const float4*>(sa + rowbase);
                const float4 a1 = *reinterpret_cast<const float4*>(sa + rowbase + 4);
                activation[0] = a0.x;
                activation[1] = a0.y;
                activation[2] = a0.z;
                activation[3] = a0.w;
                activation[4] = a1.x;
                activation[5] = a1.y;
                activation[6] = a1.z;
                activation[7] = a1.w;
            }
#pragma unroll
            for (int group = 0; group < 4; ++group) {
                auto raw = r4d_fp8::acc_zero();
#pragma unroll
                for (int k = group * 32; k < (group + 1) * 32; k += 16)
                    raw = r4d_fp8::mma(r4d_fp8::frag<128>(aa, wave_row * 16, k, lane),
                                       r4d_fp8::frag<128>(bb, wave_col * 16, k, lane), raw);
// A dropped row folds zeros (or NaN under a code-255 scale) and is written as 0.
#pragma unroll
                for (int row = 0; row < 8; ++row) {
                    const float act_s = AG32 ? sa[(rowbase + row) * 4 + group] : activation[row];
                    total[row] += raw[row] * act_s * scales[group];
                }
                // Two groups' WMMA chains at a time: with all four in flight the kernel takes 104
                // VGPRs, 12 waves a SIMD at gfx1201's 24-register granule instead of 16.
                if (group == 1) sched_barrier();
            }
        }
        lds_barrier();
    }
    if constexpr (FUSED_RELU2_FP8) {
        constexpr int PO = 2 * BN + 16;
        uint8_t* ob = bb;
        if (live) {
#pragma unroll
            for (int row = 0; row < 8; ++row) {
                const int r_loc = rowbase + row;
                if (first + r_loc < end)
                    *reinterpret_cast<uint16_t*>(ob + r_loc * PO + 2 * mycol) =
                        rv[row] ? mx_relu2c_h(total[row], m.limit, m.inv_limit, m.relu2_round) : 0;
            }
        }
        lds_barrier();
        mx_quant32_from_lds<Threads, BN, PO>(ob, end - first, first, col0,
                                             reinterpret_cast<uint8_t*>(y_out), qs, m);
    } else {
        uint16_t* y = reinterpret_cast<uint16_t*>(y_out);
#pragma unroll
        for (int row = 0; row < 8; ++row) {
            const int r = first + rowbase + row, n = col0 + mycol;
            if (r < end && n < m.N) y[(long)r * m.yr + n] = rv[row] ? f32_to_bf16(total[row]) : 0;
        }
    }
}
template <bool AG32 = false, class CH = R4dUnchained>
__global__ __launch_bounds__(256)
    R4D_WAVES(10) void moe_mxfp4_prefill_kernel(const uint8_t* a, const float* as, const void* w0,
                                                const void* s0, const void* w1, const void* s1,
                                                const int* sorted, const int* offset, uint16_t* y,
                                                MxMeta m) {
    if (CH::on) r4d_chain_wait();
    moe_mxfp4_prefill_body<AG32, false>(a, as, w0, s0, w1, s1, sorted, offset, y, nullptr, m);
    if (CH::on) r4d_chain_done();
}
template <bool AG32 = false, class CH = R4dUnchained>
__global__ __launch_bounds__(256)
    R4D_WAVES(10) void moe_mxfp4_prefill_relu2_fp8_kernel(const uint8_t* a, const float* as,
                                                          const void* w0, const void* s0,
                                                          const void* w1, const void* s1,
                                                          const int* sorted, const int* offset,
                                                          uint8_t* q, float* qs, MxMeta m) {
    if (CH::on) r4d_chain_wait();
    moe_mxfp4_prefill_body<AG32, true>(a, as, w0, s0, w1, s1, sorted, offset, q, qs, m);
    if (CH::on) r4d_chain_done();
}

/* The wide prefill form (P64): jobs of BM rows of one expert, blocks of BN columns, eight waves
 * as BM/16 row waves times 8/(BM/16) column waves, so a wave holds BN/(16*column waves) tiles of
 * 16x16 and reuses each A fragment across them. M32N64 reads every expert slice once per 32 rows
 * and a fragment pair per WMMA pair; at 57 rows an expert (2048 tokens) BM 64 halves the slice
 * reads, and a row wave past the run's end skips its compute, so the taller job costs no WMMA.
 *
 * Resident (K <= 256, down): the job's whole A tile sits in LDS for the block's CT column tiles,
 * walked as one stage sequence whose next stage (weight codes, exponents) is loaded while the
 * current one computes, across tile boundaries; A is read once per CT tiles instead of once per
 * column block. Otherwise (gate_up) A streams with the weights, a stage ahead.
 *
 * Each element keeps the row-group form's sequence: per 128 of K in order, per 32-wide group a
 * fresh WMMA pair from zero, folded as (raw * activation scale) * E8M0 scale and added, two
 * roundings and an add (the unit is built -ffp-contract=off). The tiles of a wave are separate
 * accumulators, so no element sees another order. `stage_out` writes the output through LDS in
 * 16-byte rows instead of a lane's 2-byte column stores. */
template <int BM, int BN, int StageK, int CT, bool Resident, bool AG32 = false, int TR = 1>
struct MxP64 {
    static constexpr int Threads = 256, WR = BM / (16 * TR), WC = 8 / WR, TC = BN / (16 * WC),
                         KB = StageK / 128;
    static constexpr int KR = 256, AK = Resident ? KR : StageK, PA = AK + 8, PB = StageK + 8,
                         PO = (BN >= 64 && BN % 64 == 0) ? (2 * BN) : (2 * BN + 16);
    static constexpr int TPA = Threads / BM, ACh = StageK / 16 / TPA, RCh = KR / 16 / TPA;
    static constexpr int TPW = Threads / BN, WCh = StageK / 32 / TPW;
    static constexpr int SStep = AG32 ? 32 : 128, KS = KB * (AG32 ? 4 : 1);
    static constexpr int SAK = Resident ? KR / SStep : KS;
    static constexpr int SACh = (BM * SAK + Threads - 1) / Threads;
    static constexpr int OutBytes = BM * PO;
    static constexpr int MainBytes = BM * PA + BN * PB;
    static constexpr int AliasBytes = Resident
                                          ? (BM * PA + (BN * PB > OutBytes ? BN * PB : OutBytes))
                                          : (MainBytes > OutBytes ? MainBytes : OutBytes);
    static constexpr int SfoldBytes = (KB * (BN / 16) + 15) & ~15;
    static constexpr int Ag32Extra = AG32 ? (128 + SfoldBytes) : 0;
    static constexpr int Lds = AliasBytes + 16 * KB * BN + Ag32Extra + 4 * SAK * BM + 4 * BM;
    static constexpr int LdsAlloc = (Lds + 511) & ~511;
    // The waves a SIMD the LDS admits (128 KiB a WGP at 512 B allocation granularity, a block's
    // eight waves over four SIMDs): stating it keeps the compiler from trading the stage registers
    // for waves it cannot get.
    static constexpr int Waves = 2 * (131072 / LdsAlloc > 8 ? 8 : 131072 / LdsAlloc);
};
template <bool AG32, int KB, int BN>
struct MxP64ScaleLds {
    float ss[4 * KB * BN];
};
template <int KB, int BN>
struct MxP64ScaleLds<true, KB, BN> {
    float ss[4 * KB * BN];
    uint32_t sMag[32];
    uint8_t sfold[(KB * (BN / 16) + 15) & ~15];
};
template <int BM, int BN, int StageK, int CT, bool Resident, bool AG32 = false, int TR = 1,
          bool FUSED_RELU2_FP8 = false>
__device__ __forceinline__ void moe_mxfp4_p64_body(const uint8_t* a, const float* as,
                                                   const void* w0, const void* s0, const void* w1,
                                                   const void* s1, const int* sorted,
                                                   const int* offset, void* y_out, float* qs,
                                                   MxMeta m) {
    using G = MxP64<BM, BN, StageK, CT, Resident, AG32, TR>;
    constexpr int Threads = G::Threads, WC = G::WC, TC = G::TC, KB = G::KB, AK = G::AK, PA = G::PA,
                  PB = G::PB;
    constexpr int PO = G::PO, TPA = G::TPA, TPW = G::TPW, SAK = G::SAK, SStep = G::SStep,
                  KS = G::KS, SACh = G::SACh;
    static_assert((BM & (BM - 1)) == 0 && BM % (16 * TR) == 0 && 8 % G::WR == 0 && TC >= 1 &&
                      TC * 16 * WC == BN && CT >= 1 && G::ACh >= 1 && G::WCh >= 1 &&
                      BN * KB <= Threads && Threads % BM == 0 && BN >= 16 && BN % 16 == 0 &&
                      16 % TPW == 0 && (!AG32 || 4 % TPW == 0) &&
                      (!FUSED_RELU2_FP8 || (BN >= 64 && BN % 64 == 0)) && G::Lds <= 65536,
                  "stage chunks must divide evenly over the block, in 64 KiB of LDS");
    union MxStageLds {
        struct {
            uint8_t aa[BM * PA];
            uint8_t bb[Resident ? (BN * PB > BM * PO ? BN * PB : BM * PO) : BN * PB];
        } ab;
        uint8_t out[Resident ? 1 : BM * PO];
    };
    static_assert(sizeof(MxStageLds) == G::AliasBytes, "stage LDS union must match AliasBytes");
    static_assert(sizeof(MxP64ScaleLds<AG32, KB, BN>) == 16 * KB * BN + G::Ag32Extra,
                  "scale LDS struct must match expected byte count");
    __shared__ __align__(16) MxStageLds sl;
    __shared__ __align__(16) MxP64ScaleLds<AG32, KB, BN> scl;
    __shared__ __align__(16) float sa[SAK * BM];
    __shared__ int src[BM];
    const int tid = threadIdx.x, lane = tid & 31,
              wave = __builtin_amdgcn_readfirstlane(tid >> 5), wave_row = wave / WC,
              wave_col = wave % WC;
    constexpr int kBmShift = __builtin_ctz(BM);
    const int off0 = offset[0];
    const int colb = blockIdx.x * (BN * CT), job = blockIdx.y,
              tail = (int)((uint32_t)(offset[m.experts] - off0) >> kBmShift) + m.experts;
    if (job >= tail) {
        if (m.no_zero_tail) return;
        const int r0 = offset[m.experts] + (job - tail) * BM, rows = min(r0 + BM, m.T) - r0;
        if (rows > 0) {
            if constexpr (FUSED_RELU2_FP8) {
                mx_zero_tail_fp8<Threads, BN * CT>(r0, rows, colb,
                                                   reinterpret_cast<uint8_t*>(y_out), qs, m);
            } else if (m.out16) {
                uint16_t* y = reinterpret_cast<uint16_t*>(y_out);
                constexpr int kCols8 = (BN * CT) / 8;
                for (int i = tid; i < rows * kCols8; i += Threads) {
                    const int r = r0 + i / kCols8;
                    const int n = colb + (i % kCols8) * 8;
                    if (n + 8 <= m.N) {
                        *reinterpret_cast<r4d_u32x4*>(y + (long)r * m.yr + n) =
                            r4d_u32x4{ 0, 0, 0, 0 };
                    } else if (n < m.N) {
                        for (int q = 0; n + q < m.N; ++q) y[(long)r * m.yr + n + q] = 0;
                    }
                }
            } else {
                uint16_t* y = reinterpret_cast<uint16_t*>(y_out);
                for (int i = tid; i < rows * BN * CT; i += Threads) {
                    const int n = colb + i % (BN * CT);
                    if (n < m.N) y[(long)(r0 + i / (BN * CT)) * m.yr + n] = 0;
                }
            }
        }
        return;
    }
    int lo = 0, hi = m.experts;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if ((int)((uint32_t)(offset[mid] - off0) >> kBmShift) + mid <= job)
            lo = mid;
        else
            hi = mid;
    }
    const int off_lo = offset[lo];
    const int first = __builtin_amdgcn_readfirstlane(
                  off_lo + (job - ((int)((uint32_t)(off_lo - off0) >> kBmShift) + lo)) * BM),
              end = __builtin_amdgcn_readfirstlane(min(first + BM, offset[lo + 1]));
    if (first >= end) return;
    lo = __builtin_amdgcn_readfirstlane(lo);
    const int cls = lo & 1, kc = m.k[cls], pw = m.N / m.parts, cw = m.n[cls] / m.parts;
    const auto* w = entry(cls ? w1 : w0, m.wstep[cls], lo / 2);
    const auto* ws = entry(cls ? s1 : s0, m.sstep[cls], lo / 2);
    if (tid < BM) {
        const int r = first + tid, flat = r < end ? sorted[r] : -1;
        const int ar = flat < 0 ? -1 : m.sorted_a ? r : flat / m.topk;
        src[tid] = ar >= 0 && ar < m.Arows ? ar : -1;
    }
    if constexpr (AG32) {
        if (tid < 32) scl.sMag[tid] = (&kMxfp4Mag[0][0])[tid];
    }
    lds_barrier();
    // A thread's A chunks share one row and its weight chunks one column. Weight staging maps
    // lanes 0..15 of each half-wave to 16 consecutive columns at a shared K offset so padded
    // bb writes hit 16 distinct bank pairs with zero LDS bank conflicts.
    const int arow = tid / TPA, a0 = tid % TPA, a_src = src[arow];
    const bool a_valid = a_src >= 0;
    const uint8_t* ap = a + (long)max(a_src, 0) * m.ar + a0 * 16;
    const int wcol = (tid / (TPW * 16)) * 16 + (tid & 15), w0c = (tid >> 4) % TPW;
    [[maybe_unused]] const int ecol = tid / KB, ekb = tid % KB;
    [[maybe_unused]] const int skb = tid / BM;
    [[maybe_unused]] const int sa_src = (SACh > 1 || tid < BM * SAK) ? src[tid % BM] : -1;
    [[maybe_unused]] const bool sa_valid = sa_src >= 0;
    [[maybe_unused]] const float* asp = as + (long)max(sa_src, 0) * m.asr;
    [[maybe_unused]] const int sa_row_src =
        (AG32 && !Resident && KB == 1 && tid < BM) ? src[tid] : -1;
    [[maybe_unused]] const bool sa4_valid =
        (AG32 && !Resident && KB == 1 && tid < BM && sa_row_src >= 0);
    [[maybe_unused]] const float* asp4 = as + (long)max(sa_row_src, 0) * m.asr;
    const int colw = wave_col * 16 * TC;
    const int live_rows = end - first;
    const int live_m16 = (live_rows + 15) & ~15;
    const bool wave_a_load = (wave * (32 / TPA)) < live_rows;
    const bool wave_a_store = (wave * (32 / TPA)) < live_m16;
    [[maybe_unused]] const bool wave_sa_load = (wave * 32) < live_rows;
    bool live_tr[TR];
    bool any_live = false;
#pragma unroll
    for (int tr = 0; tr < TR; ++tr) {
        // Strided row assignment spreads partial jobs (<= 64 rows at BM=128) across all row
        // waves in tr=0 so tr=1 skips completely instead of doubling wave_row=0's critical path.
        live_tr[tr] = first + (tr * G::WR + wave_row) * 16 < end;
        any_live = any_live || live_tr[tr];
    }
    const uint8_t* wp = w;
    [[maybe_unused]] const uint8_t *ep = ws, *wep = ws;
    bool wvalid = false;
    [[maybe_unused]] bool evalid = false;
    auto columns = [&](int col0) {
        const int wn = col0 + wcol;
        int wrow_idx;
        if constexpr (FUSED_RELU2_FP8) {
            wvalid = wn < m.n[cls];
            wrow_idx = wvalid ? wn : 0;
        } else if (m.parts == 1) {
            wvalid = wn < m.n[cls];
            wrow_idx = wvalid ? wn : 0;
        } else {
            const int wi = wn % pw;
            wvalid = wn < m.N && wi < cw;
            wrow_idx = wvalid ? ((wn / pw) * cw + wi) : 0;
        }
        wp = w + (long)wrow_idx * m.wrow[cls] + w0c * 16;
        if constexpr (AG32) {
            wep = ws + (long)wrow_idx * m.srow[cls];
        } else {
            const int en = col0 + ecol;
            int erow_idx;
            if (m.parts == 1) {
                evalid = tid < BN * KB && en < m.n[cls];
                erow_idx = evalid ? en : 0;
            } else {
                const int ei = en % pw;
                evalid = tid < BN * KB && en < m.N && ei < cw;
                erow_idx = evalid ? ((en / pw) * cw + ei) : 0;
            }
            ep = ws + (long)erow_idx * m.srow[cls];
        }
    };
    if constexpr (Resident) {
#pragma unroll
        for (int i = 0; i < G::RCh; ++i) {
            const int d = (a0 + i * TPA) * 16;
            r4d_u32x4 v{ 0, 0, 0, 0 };
            if (a_valid && d < kc) v = mx_ldg16(ap + i * TPA * 16);
            *reinterpret_cast<r4d_u32x4*>(sl.ab.aa + arow * PA + d) = v;
        }
#pragma unroll
        for (int i = 0; i < SACh; ++i) {
            const int j = tid + i * Threads, sg = skb + i * (Threads / BM);
            if (j < BM * SAK) sa[j] = sa_valid && sg * SStep < kc ? asp[sg] : 0;
        }
    }
    const int ksn = (kc + StageK - 1) / StageK;
    [[maybe_unused]] const int tiles =
        (Resident || CT > 1) ? min(CT, (m.N - colb + BN - 1) / BN) : 1;
    [[maybe_unused]] const int S = tiles * ksn;
    r4d_u32x4 ra[Resident ? 1 : G::ACh], rw[G::WCh];
    [[maybe_unused]] uint32_t re = 0x7f7f7f7fu;
    [[maybe_unused]] uint32_t we[AG32 ? KB : 1];
    [[maybe_unused]] float rsa[Resident ? 1 : SACh];
    [[maybe_unused]] float4 rsa4 = make_float4(0.f, 0.f, 0.f, 0.f);
    columns(colb);
    // Clamped pointers let full-stage global loads issue unconditionally with zero vector branches
    // or waitcnt barriers; invalid rows and columns are masked when writing to LDS in store().
    auto load = [&](int k0) {
        if constexpr (!Resident) {
            if constexpr (KB == 1) {
                if (wave_a_load) {
#pragma unroll
                    for (int i = 0; i < G::ACh; ++i) ra[i] = mx_ldg16(ap + k0 + i * TPA * 16);
                }
                if constexpr (AG32) {
                    if (wave_sa_load) {
                        const float* p = asp4 + (k0 >> 5);
                        if (m.as16)
                            rsa4 = mx_ldg_f4(p);
                        else
                            rsa4 = make_float4(
                                *(const __attribute__((address_space(1))) float*)(p + 0),
                                *(const __attribute__((address_space(1))) float*)(p + 1),
                                *(const __attribute__((address_space(1))) float*)(p + 2),
                                *(const __attribute__((address_space(1))) float*)(p + 3));
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < SACh; ++i) {
                        const int j = tid + i * Threads, sg = skb + i * (Threads / BM);
                        if (j < BM * KS)
                            rsa[i] =
                                *(const __attribute__((address_space(1))) float*)(asp + k0 / SStep +
                                                                                  sg);
                    }
                }
            } else if (k0 + StageK <= kc) {
                if (wave_a_load) {
#pragma unroll
                    for (int i = 0; i < G::ACh; ++i) ra[i] = mx_ldg16(ap + k0 + i * TPA * 16);
                }
#pragma unroll
                for (int i = 0; i < SACh; ++i) {
                    const int j = tid + i * Threads, sg = skb + i * (Threads / BM);
                    if (j < BM * KS)
                        rsa[i] = *(const __attribute__((address_space(1))) float*)(asp +
                                                                                   k0 / SStep + sg);
                }
            } else {
                if (wave_a_load) {
#pragma unroll
                    for (int i = 0; i < G::ACh; ++i)
                        ra[i] = (k0 + (a0 + i * TPA) * 16 < kc) ? mx_ldg16(ap + k0 + i * TPA * 16)
                                                                : r4d_u32x4{ 0, 0, 0, 0 };
                }
#pragma unroll
                for (int i = 0; i < SACh; ++i) {
                    const int j = tid + i * Threads, sg = skb + i * (Threads / BM);
                    if (j < BM * KS)
                        rsa[i] = (k0 + sg * SStep < kc)
                                     ? *(const __attribute__((address_space(1))) float*)(asp +
                                                                                         k0 / SStep +
                                                                                         sg)
                                     : 0.f;
                }
            }
        }
        if constexpr (KB == 1) {
#pragma unroll
            for (int i = 0; i < G::WCh; ++i) rw[i] = mx_ldg16(wp + (k0 >> 1) + i * TPW * 16);
            if constexpr (AG32) {
                we[0] = mx_ldg4(wep + (k0 >> 5));
            } else {
                if (tid < BN * KB) re = mx_ldg4(ep + (k0 >> 5));
            }
        } else if (k0 + StageK <= kc) {
#pragma unroll
            for (int i = 0; i < G::WCh; ++i) rw[i] = mx_ldg16(wp + (k0 >> 1) + i * TPW * 16);
            if constexpr (AG32) {
#pragma unroll
                for (int kb = 0; kb < KB; ++kb) we[kb] = mx_ldg4(wep + (k0 + kb * 128) / 32);
            } else {
                if (tid < BN * KB) re = mx_ldg4(ep + (k0 + ekb * 128) / 32);
            }
        } else {
#pragma unroll
            for (int i = 0; i < G::WCh; ++i)
                rw[i] = (k0 + (w0c + i * TPW) * 32 < kc) ? mx_ldg16(wp + (k0 >> 1) + i * TPW * 16)
                                                         : r4d_u32x4{ 0, 0, 0, 0 };
            if constexpr (AG32) {
#pragma unroll
                for (int kb = 0; kb < KB; ++kb)
                    we[kb] =
                        (k0 + kb * 128 < kc) ? mx_ldg4(wep + (k0 + kb * 128) / 32) : 0x7f7f7f7fu;
            } else {
                if (tid < BN * KB)
                    re = (k0 + ekb * 128 < kc) ? mx_ldg4(ep + (k0 + ekb * 128) / 32) : 0x7f7f7f7fu;
            }
        }
    };
    auto store = [&]() {
        if constexpr (!Resident) {
            if (wave_a_store) {
                const r4d_u32x4 za{ 0, 0, 0, 0 };
#pragma unroll
                for (int i = 0; i < G::ACh; ++i)
                    *reinterpret_cast<r4d_u32x4*>(sl.ab.aa + arow * PA + (a0 + i * TPA) * 16) =
                        a_valid ? ra[i] : za;
            }
            if constexpr (AG32 && KB == 1) {
                if (wave_sa_load && tid < BM) {
                    const float4 s4 = sa4_valid ? rsa4 : make_float4(0.f, 0.f, 0.f, 0.f);
                    sa[0 * BM + tid] = s4.x;
                    sa[1 * BM + tid] = s4.y;
                    sa[2 * BM + tid] = s4.z;
                    sa[3 * BM + tid] = s4.w;
                }
            } else {
#pragma unroll
                for (int i = 0; i < SACh; ++i) {
                    const int j = tid + i * Threads;
                    if (j < BM * KS) sa[j] = sa_valid ? rsa[i] : 0.f;
                }
            }
        }
        const r4d_u32x4 zw{ 0, 0, 0, 0 };
        if constexpr (AG32) {
            // When a column's four 32-wide E8M0 exponents in a 128-K block stay within 8 steps
            // of their maximum (and none is NaN), folding d = max4 - e_g into the staged E4M3
            // codes is exact in E4M3 and lets compute() apply one weight scale per 128-K block.
            // Columns outside that range unpack at d = 0 and retain per-32-group F32 scales.
            constexpr int kWPerKb = 4 / TPW;
#pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                const uint32_t ex = wvalid ? we[kb] : 0x7f7f7f7fu;
                const uint32_t e0 = ex & 0xffu, e1 = (ex >> 8) & 0xffu, e2 = (ex >> 16) & 0xffu,
                               e3 = (ex >> 24) & 0xffu;
                const uint32_t max01 = e0 > e1 ? e0 : e1, max23 = e2 > e3 ? e2 : e3;
                const uint32_t max4 = max01 > max23 ? max01 : max23;
                const uint32_t min01 = e0 < e1 ? e0 : e1, min23 = e2 < e3 ? e2 : e3;
                const uint32_t min4 = min01 < min23 ? min01 : min23;
                const bool fold_ok = (max4 != 255u) && (max4 - min4 <= 8u);
                const uint32_t bad_mask = __builtin_amdgcn_ballot_w32(w0c == 0 && !fold_ok);
                if (w0c == 0) {
                    if ((lane & 15) == 0) {
                        const uint32_t half_bad =
                            (lane < 16) ? (bad_mask & 0xffffu) : (bad_mask >> 16);
                        scl.sfold[kb * (BN / 16) + (wcol >> 4)] = (half_bad == 0u) ? 1 : 0;
                    }
                    if (fold_ok) {
                        const float sc = __uint_as_float(max4 ? (max4 << 23) : 0x00400000u);
#pragma unroll
                        for (int g = 0; g < 4; ++g) scl.ss[(kb * 4 + g) * BN + wcol] = sc;
                    } else {
#pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            const uint32_t exp = (ex >> (8 * g)) & 0xffu;
                            scl.ss[(kb * 4 + g) * BN + wcol] =
                                __uint_as_float(exp == 255 ? 0x7fc00000u
                                                : exp      ? (exp << 23)
                                                           : 0x00400000u);
                        }
                    }
                }
#pragma unroll
                for (int ii = 0; ii < kWPerKb; ++ii) {
                    const int i = kb * kWPerKb + ii;
                    const int g = w0c + ii * TPW;
                    const uint32_t eg = (ex >> (8 * g)) & 0xffu;
                    const uint32_t d = fold_ok ? (max4 - eg) : 0u;
                    const uint2 mag = *reinterpret_cast<const uint2*>(&scl.sMag[d * 2]);
                    const r4d_u32x4 rwi = wvalid ? rw[i] : zw;
                    const int grp_off = (kb * 4 + g) * 32;
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        uint32_t lo_w, hi_w;
                        r4d_mxfp4_unpack8_t(rwi[t], mag.x, mag.y, &lo_w, &hi_w);
                        *reinterpret_cast<uint2*>(sl.ab.bb + wcol * PB + grp_off + 8 * t) =
                            uint2{ lo_w, hi_w };
                    }
                    if constexpr (kWPerKb > 1) sched_barrier();
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < G::WCh; ++i) {
                const r4d_u32x4 rwi = wvalid ? rw[i] : zw;
#pragma unroll
                for (int t = 0; t < 4; ++t)
                    *reinterpret_cast<uint2*>(sl.ab.bb + wcol * PB + (w0c + i * TPW) * 32 + 8 * t) =
                        mx_codes8(rwi[t]);
            }
            if (tid < BN * KB) {
                const uint32_t re_v = evalid ? re : 0x7f7f7f7fu;
// E8M0 maps directly to the F32 exponent field; code zero is 2^-127, a representable
// subnormal, and code 255 is NaN.
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t exp = (re_v >> (8 * g)) & 0xffu;
                    scl.ss[(ekb * 4 + g) * BN + ecol] =
                        __uint_as_float(exp == 255 ? 0x7fc00000u
                                        : exp      ? (exp << 23)
                                                   : 0x00400000u);
                }
            }
        }
    };
    r4d_fp8::f8v total[TR][TC];
#pragma unroll
    for (int tr = 0; tr < TR; ++tr)
#pragma unroll
        for (int t = 0; t < TC; ++t) total[tr][t] = r4d_fp8::acc_zero();
    auto compute = [&](int k0) {
#pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            if constexpr (KB > 1) {
                if (k0 + kb * 128 >= kc) break;
            }
            const int ka = (Resident ? k0 : 0) + kb * 128;
            if constexpr (AG32) {
                const int sf_base = kb * (BN / 16) + wave_col * TC;
                uint32_t sf_val;
                if constexpr (TC == 4) {
                    sf_val = (uint32_t)__builtin_amdgcn_readfirstlane(
                        (int)*reinterpret_cast<const uint32_t*>(&scl.sfold[sf_base]));
                } else if constexpr (TC == 2) {
                    sf_val = (uint32_t)__builtin_amdgcn_readfirstlane(
                        (int)*reinterpret_cast<const uint16_t*>(&scl.sfold[sf_base]));
                } else if constexpr (TC == 1) {
                    sf_val = (uint32_t)__builtin_amdgcn_readfirstlane((int)scl.sfold[sf_base]);
                } else {
                    bool ok_f = true;
#pragma unroll
                    for (int t = 0; t < TC; ++t) ok_f = ok_f && (scl.sfold[sf_base + t] != 0);
                    sf_val = (uint32_t)__builtin_amdgcn_readfirstlane((int)ok_f);
                }
                const bool fast_fold =
                    (TC == 4) ? (sf_val == 0x01010101u)
                  : (TC == 2) ? (sf_val == 0x0101u)
                              : (sf_val != 0u);
                if (fast_fold) {
                    r4d_fp8::f8v acc128[TR][TC];
#pragma unroll
                    for (int group = 0; group < 4; ++group) {
                        r4d_fp8::i2v fb0[TR > 1 ? TC : 1], fb1[TR > 1 ? TC : 1];
                        if constexpr (TR > 1) {
#pragma unroll
                            for (int t = 0; t < TC; ++t) {
                                fb0[t] = r4d_fp8::frag<StageK>(
                                    sl.ab.bb, colw + t * 16, kb * 128 + group * 32, lane);
                                fb1[t] = r4d_fp8::frag<StageK>(
                                    sl.ab.bb, colw + t * 16, kb * 128 + group * 32 + 16, lane);
                            }
                        }
#pragma unroll
                        for (int tr = 0; tr < TR; ++tr) {
                            if constexpr (TR > 1) {
                                if (!live_tr[tr]) continue;
                            }
                            const int tile_r0 = (tr * G::WR + wave_row) * 16;
                            const int rb = tile_r0 + (lane >> 4) * 8;
                            const float* sar =
                                sa + ((Resident ? k0 / 32 : 0) + kb * 4 + group) * BM + rb;
                            const float4 a0 = *reinterpret_cast<const float4*>(sar);
                            const float4 a1 = *reinterpret_cast<const float4*>(sar + 4);
                            const float activation[8] = { a0.x, a0.y, a0.z, a0.w,
                                                          a1.x, a1.y, a1.z, a1.w };
                            const auto fa0 =
                                r4d_fp8::frag<AK>(sl.ab.aa, tile_r0, ka + group * 32, lane);
                            const auto fa1 =
                                r4d_fp8::frag<AK>(sl.ab.aa, tile_r0, ka + group * 32 + 16, lane);
#pragma unroll
                            for (int t = 0; t < TC; ++t) {
                                r4d_fp8::i2v b0, b1;
                                if constexpr (TR > 1) {
                                    b0 = fb0[t];
                                    b1 = fb1[t];
                                } else {
                                    b0 = r4d_fp8::frag<StageK>(sl.ab.bb, colw + t * 16,
                                                               kb * 128 + group * 32, lane);
                                    b1 = r4d_fp8::frag<StageK>(sl.ab.bb, colw + t * 16,
                                                               kb * 128 + group * 32 + 16, lane);
                                }
                                auto raw = r4d_fp8::mma(fa0, b0, r4d_fp8::acc_zero());
                                raw = r4d_fp8::mma(fa1, b1, raw);
#pragma unroll
                                for (int row = 0; row < 8; ++row) {
                                    if (group == 0)
                                        acc128[tr][t][row] = raw[row] * activation[row];
                                    else
                                        acc128[tr][t][row] =
                                            fmaf(raw[row], activation[row], acc128[tr][t][row]);
                                }
                                // Keep live WMMA raw + B fragments bounded within the wave VGPR
                                // budget on wide-TC and high-occupancy configs.
                                if constexpr (TC > 2) {
                                    if ((t & 1) == 1) sched_barrier();
                                } else if constexpr (TC == 2 && G::Waves >= 10) {
                                    sched_barrier();
                                }
                            }
                            if constexpr (TC <= 2 && !(TC == 2 && G::Waves >= 10)) sched_barrier();
                        }
                    }
#pragma unroll
                    for (int t = 0; t < TC; ++t) {
                        const float sc128 =
                            scl.ss[(kb * 4) * BN + colw + t * 16 + (lane & 15)];
#pragma unroll
                        for (int tr = 0; tr < TR; ++tr) {
                            if constexpr (TR > 1) {
                                if (!live_tr[tr]) continue;
                            }
#pragma unroll
                            for (int row = 0; row < 8; ++row)
                                total[tr][t][row] =
                                    fmaf(acc128[tr][t][row], sc128, total[tr][t][row]);
                        }
                    }
                } else {
#pragma unroll
                    for (int group = 0; group < 4; ++group) {
                        r4d_fp8::i2v fb0[TR > 1 ? TC : 1], fb1[TR > 1 ? TC : 1];
                        if constexpr (TR > 1) {
#pragma unroll
                            for (int t = 0; t < TC; ++t) {
                                fb0[t] = r4d_fp8::frag<StageK>(
                                    sl.ab.bb, colw + t * 16, kb * 128 + group * 32, lane);
                                fb1[t] = r4d_fp8::frag<StageK>(
                                    sl.ab.bb, colw + t * 16, kb * 128 + group * 32 + 16, lane);
                            }
                        }
#pragma unroll
                        for (int tr = 0; tr < TR; ++tr) {
                            if constexpr (TR > 1) {
                                if (!live_tr[tr]) continue;
                            }
                            const int tile_r0 = (tr * G::WR + wave_row) * 16;
                            const int rb = tile_r0 + (lane >> 4) * 8;
                            const float* sar =
                                sa + ((Resident ? k0 / 32 : 0) + kb * 4 + group) * BM + rb;
                            const float4 a0 = *reinterpret_cast<const float4*>(sar);
                            const float4 a1 = *reinterpret_cast<const float4*>(sar + 4);
                            const float activation[8] = { a0.x, a0.y, a0.z, a0.w,
                                                          a1.x, a1.y, a1.z, a1.w };
                            const auto fa0 =
                                r4d_fp8::frag<AK>(sl.ab.aa, tile_r0, ka + group * 32, lane);
                            const auto fa1 =
                                r4d_fp8::frag<AK>(sl.ab.aa, tile_r0, ka + group * 32 + 16, lane);
#pragma unroll
                            for (int t = 0; t < TC; ++t) {
                                r4d_fp8::i2v b0, b1;
                                if constexpr (TR > 1) {
                                    b0 = fb0[t];
                                    b1 = fb1[t];
                                } else {
                                    b0 = r4d_fp8::frag<StageK>(sl.ab.bb, colw + t * 16,
                                                               kb * 128 + group * 32, lane);
                                    b1 = r4d_fp8::frag<StageK>(sl.ab.bb, colw + t * 16,
                                                               kb * 128 + group * 32 + 16, lane);
                                }
                                auto raw = r4d_fp8::mma(fa0, b0, r4d_fp8::acc_zero());
                                raw = r4d_fp8::mma(fa1, b1, raw);
                                const float scale =
                                    scl.ss[(kb * 4 + group) * BN + colw + t * 16 + (lane & 15)];
// A dropped row folds zeros (or NaN under a code-255 scale) and is written as 0.
#pragma unroll
                                for (int row = 0; row < 8; ++row) {
                                    const float sc = activation[row] * scale;
                                    total[tr][t][row] = fmaf(raw[row], sc, total[tr][t][row]);
                                }
                                if constexpr (TC > 2) {
                                    if ((t & 1) == 1) sched_barrier();
                                } else if constexpr (TC == 2 && G::Waves >= 10) {
                                    sched_barrier();
                                }
                            }
                            if constexpr (TC <= 2 && !(TC == 2 && G::Waves >= 10)) sched_barrier();
                        }
                    }
                }
            } else {
                const int rowbase = wave_row * 16 + (lane >> 4) * 8;
                const float* sar = sa + (Resident ? k0 / 128 + kb : kb) * BM + rowbase;
                const float4 a0 = *reinterpret_cast<const float4*>(sar);
                const float4 a1 = *reinterpret_cast<const float4*>(sar + 4);
                const float activation[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
#pragma unroll
                for (int group = 0; group < 4; ++group) {
                    const auto fa0 =
                        r4d_fp8::frag<AK>(sl.ab.aa, wave_row * 16, ka + group * 32, lane);
                    const auto fa1 =
                        r4d_fp8::frag<AK>(sl.ab.aa, wave_row * 16, ka + group * 32 + 16, lane);
#pragma unroll
                    for (int t = 0; t < TC; ++t) {
                        auto raw = r4d_fp8::mma(
                            fa0,
                            r4d_fp8::frag<StageK>(sl.ab.bb, colw + t * 16, kb * 128 + group * 32,
                                                  lane),
                            r4d_fp8::acc_zero());
                        raw = r4d_fp8::mma(
                            fa1,
                            r4d_fp8::frag<StageK>(sl.ab.bb, colw + t * 16,
                                                  kb * 128 + group * 32 + 16, lane),
                            raw);
                        const float scale =
                            scl.ss[(kb * 4 + group) * BN + colw + t * 16 + (lane & 15)];
// A dropped row folds zeros (or NaN under a code-255 scale) and is written as 0.
#pragma unroll
                        for (int row = 0; row < 8; ++row)
                            total[0][t][row] += raw[row] * activation[row] * scale;
                    }
                    // One group's TC chains at a time: they already give the WMMA pipe independent
                    // work, and a second group in flight would double the raw registers.
                    sched_barrier();
                }
            }
        }
    };
    auto epilogue = [&](int col0) {
        constexpr bool kPackSwiz = (BN >= 64 && BN % 64 == 0);
        if constexpr (FUSED_RELU2_FP8) {
            static_assert(kPackSwiz, "fused relu2_fp8 p64 epilogue requires BN >= 64 multiple of 64");
            constexpr int kPoDw = BN / 2;
            uint32_t* ob_u32 = reinterpret_cast<uint32_t*>(Resident ? sl.ab.bb : sl.out);
            if (any_live) {
                const int c = lane & 15, h = lane >> 4;
                const int d_swiz = ((c & 1) << 3) ^ (h << 4);
#pragma unroll
                for (int tr = 0; tr < TR; ++tr) {
                    if constexpr (TR > 1) {
                        if (!live_tr[tr]) continue;
                    }
                    const int rb = (tr * G::WR + wave_row) * 16 + h * 8;
                    uint32_t rmask = 0u;
#pragma unroll
                    for (int row = 0; row < 8; ++row)
                        rmask |= (uint32_t)(src[rb + row] >= 0) << row;
#pragma unroll
                    for (int t = 0; t < TC; ++t) {
                        const int d_phys = ((colw >> 1) + t * 8 + (c >> 1)) ^ d_swiz;
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const float f0 = total[tr][t][2 * p];
                            const float f1 = total[tr][t][2 * p + 1];
                            const uint32_t h0 =
                                ((rmask & (1u << (2 * p))) && !(f0 <= 0.0f)) ? bf16_hi_rne_nan(f0)
                                                                             : 0u;
                            const uint32_t h1 =
                                ((rmask & (1u << (2 * p + 1))) && !(f1 <= 0.0f))
                                    ? bf16_hi_rne_nan(f1)
                                    : 0u;
                            const uint32_t send = (c & 1) ? h0 : h1;
                            const uint32_t recv = r4d_xor_lane_u32<1>(send);
                            const uint32_t pk =
                                (c & 1) ? bf16_pack_hi(recv, h1) : bf16_pack_hi(h0, recv);
                            ob_u32[(rb + 2 * p + (c & 1)) * kPoDw + d_phys] = pk;
                        }
                        sched_barrier();
                    }
                }
            }
            lds_barrier();
            mx_relu2_quant32_from_bf16_lds<Threads, BN>(ob_u32, live_rows, first, col0,
                                                        reinterpret_cast<uint8_t*>(y_out), qs, m);
        } else {
            auto emit_staged_bf16 = [&]() {
                uint16_t* y = reinterpret_cast<uint16_t*>(y_out);
                uint8_t* ob = Resident ? sl.ab.bb : sl.out;
                if constexpr (kPackSwiz) {
                    constexpr int kPoDw = BN / 2;
                    uint32_t* ob_u32 = reinterpret_cast<uint32_t*>(ob);
                    if (any_live) {
                        const int c = lane & 15, h = lane >> 4;
                        const int d_swiz = ((c & 1) << 3) ^ (h << 4);
#pragma unroll
                        for (int tr = 0; tr < TR; ++tr) {
                            if constexpr (TR > 1) {
                                if (!live_tr[tr]) continue;
                            }
                            const int rb = (tr * G::WR + wave_row) * 16 + h * 8;
                            uint32_t rmask = 0u;
#pragma unroll
                            for (int row = 0; row < 8; ++row)
                                rmask |= (uint32_t)(src[rb + row] >= 0) << row;
#pragma unroll
                            for (int t = 0; t < TC; ++t) {
                                const int d_phys = ((colw >> 1) + t * 8 + (c >> 1)) ^ d_swiz;
#pragma unroll
                                for (int p = 0; p < 4; ++p) {
                                    const uint32_t h0 = (rmask & (1u << (2 * p)))
                                                            ? bf16_hi_rne(total[tr][t][2 * p])
                                                            : 0u;
                                    const uint32_t h1 = (rmask & (1u << (2 * p + 1)))
                                                            ? bf16_hi_rne(total[tr][t][2 * p + 1])
                                                            : 0u;
                                    const uint32_t send = (c & 1) ? h0 : h1;
                                    const uint32_t recv = r4d_xor_lane_u32<1>(send);
                                    const uint32_t pk =
                                        (c & 1) ? bf16_pack_hi(recv, h1) : bf16_pack_hi(h0, recv);
                                    ob_u32[(rb + 2 * p + (c & 1)) * kPoDw + d_phys] = pk;
                                }
                                sched_barrier();
                            }
                        }
                    }
                    lds_barrier();
                    for (int j = tid; j < live_rows * (BN / 8); j += Threads) {
                        const int r = j / (BN / 8), c8 = (j % (BN / 8)) * 8, n = col0 + c8;
                        if (n >= m.N) continue;
                        const int d_phys = (c8 >> 1) ^ ((r & 1) << 3) ^ ((r & 8) << 1);
                        const r4d_u32x4 v =
                            *reinterpret_cast<const r4d_u32x4*>(ob_u32 + r * kPoDw + d_phys);
                        uint16_t* dst = y + (long)(first + r) * m.yr + n;
                        if (m.out16 && n + 8 <= m.N)
                            *reinterpret_cast<r4d_u32x4*>(dst) = v;
                        else
                            for (int q = 0; q < 8 && n + q < m.N; ++q)
                                dst[q] = (uint16_t)(v[q / 2] >> (16 * (q & 1)));
                    }
                } else {
                    if (any_live) {
#pragma unroll
                        for (int tr = 0; tr < TR; ++tr) {
                            if constexpr (TR > 1) {
                                if (!live_tr[tr]) continue;
                            }
                            const int rb = (tr * G::WR + wave_row) * 16 + (lane >> 4) * 8;
                            uint32_t rmask = 0;
#pragma unroll
                            for (int row = 0; row < 8; ++row)
                                rmask |= (uint32_t)(src[rb + row] >= 0) << row;
#pragma unroll
                            for (int t = 0; t < TC; ++t) {
#pragma unroll
                                for (int row = 0; row < 8; ++row)
                                    *reinterpret_cast<uint16_t*>(
                                        ob + (rb + row) * PO + 2 * (colw + t * 16 + (lane & 15))) =
                                        (rmask & (1u << row)) ? f32_to_bf16(total[tr][t][row]) : 0;
                            }
                        }
                    }
                    lds_barrier();
                    for (int j = tid; j < live_rows * (BN / 8); j += Threads) {
                        const int r = j / (BN / 8), c = (j % (BN / 8)) * 8, n = col0 + c;
                        if (n >= m.N) continue;
                        const r4d_u32x4 v = *reinterpret_cast<const r4d_u32x4*>(ob + r * PO + 2 * c);
                        uint16_t* dst = y + (long)(first + r) * m.yr + n;
                        if (m.out16 && n + 8 <= m.N)
                            *reinterpret_cast<r4d_u32x4*>(dst) = v;
                        else
                            for (int q = 0; q < 8 && n + q < m.N; ++q)
                                dst[q] = (uint16_t)(v[q / 2] >> (16 * (q & 1)));
                    }
                }
            };
            if constexpr (AG32) {
                emit_staged_bf16();
            } else if (m.stage_out) {
                emit_staged_bf16();
            } else if (any_live) {
                uint16_t* y = reinterpret_cast<uint16_t*>(y_out);
#pragma unroll
                for (int tr = 0; tr < TR; ++tr) {
                    if constexpr (TR > 1) {
                        if (!live_tr[tr]) continue;
                    }
                    const int rb = (tr * G::WR + wave_row) * 16 + (lane >> 4) * 8;
#pragma unroll
                    for (int t = 0; t < TC; ++t) {
#pragma unroll
                        for (int row = 0; row < 8; ++row) {
                            const int r = first + rb + row, n = col0 + colw + t * 16 + (lane & 15);
                            if (r < end && n < m.N)
                                y[(long)r * m.yr + n] =
                                    src[rb + row] >= 0 ? f32_to_bf16(total[tr][t][row]) : 0;
                        }
                    }
                }
            }
        }
    };
    load(0);
    if constexpr (Resident || CT > 1) {
        const bool epilogue_uses_lds = FUSED_RELU2_FP8 || AG32 || m.stage_out;
        int cur_tile = 0, cur_k0 = 0;
        for (int s = 0; s < S; ++s) {
            store();
            lds_barrier();
            int nxt_tile = cur_tile, nxt_k0 = cur_k0 + StageK;
            const bool tile_end = (nxt_k0 >= kc);
            if (tile_end) {
                nxt_k0 = 0;
                ++nxt_tile;
            }
            if (s + 1 < S) {
                if (tile_end) columns(colb + nxt_tile * BN);
                load(nxt_k0);
            }
            if (any_live) compute(cur_k0);
            if (tile_end) {
                if (epilogue_uses_lds || s + 1 < S) lds_barrier();
                epilogue(colb + cur_tile * BN);
                if (s + 1 < S) {
                    if (epilogue_uses_lds) lds_barrier();
#pragma unroll
                    for (int tr = 0; tr < TR; ++tr)
#pragma unroll
                        for (int t = 0; t < TC; ++t) total[tr][t] = r4d_fp8::acc_zero();
                }
            } else {
                lds_barrier();
            }
            cur_tile = nxt_tile;
            cur_k0 = nxt_k0;
        }
    } else {
        for (int s = 0; s < ksn; ++s) {
            store();
            lds_barrier();
            if (s + 1 < ksn) load((s + 1) * StageK);
            if (any_live) compute(s * StageK);
            if (s + 1 < ksn) lds_barrier();
        }
        if constexpr (!FUSED_RELU2_FP8) {
            if constexpr (AG32)
                lds_barrier();
            else if (m.stage_out)
                lds_barrier();
        } else {
            lds_barrier();
        }
        epilogue(colb);
    }
}
template <int BM, int BN, int StageK, int CT, bool Resident, bool AG32 = false, int TR = 1,
          class CH = R4dUnchained>
__global__ __launch_bounds__(256)
    R4D_WAVES((MxP64<BM, BN, StageK, CT, Resident, AG32, TR>::Waves)) void moe_mxfp4_p64_kernel(
        const uint8_t* a, const float* as, const void* w0, const void* s0, const void* w1,
        const void* s1, const int* sorted, const int* offset, uint16_t* y, MxMeta m) {
    if (CH::on) r4d_chain_wait();
    moe_mxfp4_p64_body<BM, BN, StageK, CT, Resident, AG32, TR, false>(a, as, w0, s0, w1, s1, sorted,
                                                                      offset, y, nullptr, m);
    if (CH::on) r4d_chain_done();
}
template <int BM, int BN, int StageK, int CT, bool Resident, bool AG32 = false, int TR = 1,
          class CH = R4dUnchained>
__global__ __launch_bounds__(256)
    R4D_WAVES((MxP64<BM, BN, StageK, CT, Resident, AG32, TR>::Waves)) void moe_mxfp4_p64_relu2_fp8_kernel(
        const uint8_t* a, const float* as, const void* w0, const void* s0, const void* w1,
        const void* s1, const int* sorted, const int* offset, uint8_t* q, float* qs, MxMeta m) {
    if (CH::on) r4d_chain_wait();
    moe_mxfp4_p64_body<BM, BN, StageK, CT, Resident, AG32, TR, true>(a, as, w0, s0, w1, s1, sorted,
                                                                     offset, q, qs, m);
    if (CH::on) r4d_chain_done();
}

/* The decode form, expert-major: a block per (column block, expert) takes every row of its expert
 * in 16-row tiles, so an expert slice is read from memory once however its rows fall in the
 * sorted order (row groups re-read it once per group its run spans). Parallelism is column
 * blocks times touched experts. Split-K would sum partials in another order than the row-group
 * form and lose its bits, so each element keeps that form's sequence: per 128 of K in order, per
 * 32-wide group a fresh WMMA pair, folded as raw * activation scale * E8M0 scale.
 *
 * A stage of StageK of K is loaded into registers while the previous one computes from LDS; at
 * gate_up's K of 4096 the 256 stage measured fastest. Block row `experts` zeroes the dropped rows
 * past offset[experts]. */
/* The expert-major form for a short K, same per-element sequence as the one above: a block walks
 * ColTiles column tiles of 64, each over K in stages of StageK, as one stage sequence with the
 * next stage loaded into registers while the current one computes. At down's K of 256 a single
 * stage leaves a block nothing to overlap; 128 stages over four tiles give it eight, and halve
 * LDS and registers a block, so twice the blocks are resident. Measured fastest for down at
 * every routed-row count up to 16384, prefill forms included. A deeper prefetch, two-wave
 * blocks and non-temporal weight loads measured slower. */
typedef unsigned mx_u4 __attribute__((ext_vector_type(4)));
template <int StageK>
struct MxStage {
    static constexpr int Threads = 128, BN = 64, KB = StageK / 128;
    static constexpr int AChunks = StageK / Threads, WChunks = BN * StageK / 32 / Threads;
    static constexpr int SChunks = (BN * KB + Threads - 1) / Threads;
    mx_u4 a[AChunks], w[WChunks];
    uint32_t s[SChunks];
    float sa;
};
/* COMPACT maps each y block row to a live expert via wave-direct ballot scan over offsets,
 * avoiding launching empty rows when only a few experts are routed at small decode heights. */
template <int StageK, int ColTiles, bool AG32 = false, bool COMPACT = false,
          bool FUSED_RELU2_FP8 = false>
__device__ __forceinline__ void moe_mxfp4_expert_body(
    const uint8_t* a, const float* as, const void* w0, const void* s0, const void* w1,
    const void* s1, const int* sorted, const int* offset, void* y_out, float* qs, MxMeta m) {
    using St = MxStage<StageK>;
    constexpr int BN = St::BN, Threads = St::Threads, KB = St::KB, P = StageK + 8;
    constexpr int KS = KB * (AG32 ? 4 : 1), SStep = AG32 ? 32 : 128;
    static_assert(StageK % Threads == 0 && (BN * StageK / 32) % Threads == 0 && 16 * KS <= Threads &&
                      (!FUSED_RELU2_FP8 || BN * P >= 16 * (2 * BN + 16)),
                  "stage chunks must divide evenly over the block");
    __shared__ __align__(16) uint8_t aa[16 * P], bb[BN * P];
    __shared__ uint32_t ss[BN * KB];
    __shared__ float sa[16 * KS];
    __shared__ int src[16];
    const int tid = threadIdx.x, lane = tid & 31, wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int colb = blockIdx.x * (BN * ColTiles);
    if (!m.no_zero_tail &&
        (COMPACT ? (int)blockIdx.y == (int)gridDim.y - 1 : (int)blockIdx.y == m.experts)) {
        const int r0 = offset[m.experts];
        if constexpr (FUSED_RELU2_FP8) {
            mx_zero_tail_fp8<Threads, BN * ColTiles>(r0, m.T - r0, colb,
                                                     reinterpret_cast<uint8_t*>(y_out), qs, m);
        } else {
            uint16_t* y = reinterpret_cast<uint16_t*>(y_out);
            for (long i = tid; i < (long)(m.T - r0) * BN * ColTiles; i += Threads) {
                const int n = colb + (int)(i % (BN * ColTiles));
                if (n < m.N) y[(long)(r0 + i / (BN * ColTiles)) * m.yr + n] = 0;
            }
        }
        return;
    }
    int e = (int)blockIdx.y, lo, hi;
    if constexpr (COMPACT) {
        if (!mx_find_live_expert(offset, m.experts, (int)blockIdx.y, lane, e, lo, hi)) return;
    } else {
        lo = offset[e];
        hi = offset[e + 1];
        if (lo >= hi) return;
    }
    e = __builtin_amdgcn_readfirstlane(e);
    lo = __builtin_amdgcn_readfirstlane(lo);
    hi = __builtin_amdgcn_readfirstlane(hi);
    const int cls = e & 1, kc = m.k[cls], pw = m.N / m.parts, cw = m.n[cls] / m.parts;
    const auto* w = entry(cls ? w1 : w0, m.wstep[cls], e / 2);
    const auto* ws = entry(cls ? s1 : s0, m.sstep[cls], e / 2);
    const int ksn = (kc + StageK - 1) / StageK, tiles = min(ColTiles, (m.N - colb + BN - 1) / BN),
              S = tiles * ksn;
    const int rowbase = (lane >> 4) * 8, mycol = wave * 16 + (lane & 15);
    auto wrow = [&](int n, bool& valid) {
        const int within = n % pw;
        valid = n < m.N && within < cw;
        return (n / pw) * cw + within;
    };
    for (int r0 = lo; r0 < hi; r0 += 16) {
        if (r0 > lo) lds_barrier();
        if (tid < 16) {
            const int r = r0 + tid, flat = r < hi ? sorted[r] : -1;
            const int ar = flat < 0 ? -1 : m.sorted_a ? r : flat / m.topk;
            src[tid] = ar >= 0 && ar < m.Arows ? ar : -1;
        }
        lds_barrier();
        bool rv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) rv[j] = src[rowbase + j] >= 0;
        auto load = [&](int s, St& R) {
            const int col0 = ColTiles == 1 ? colb : colb + (s / ksn) * BN;
            const int k0 = ColTiles == 1 ? s * StageK : (s % ksn) * StageK;
#pragma unroll
            for (int i = 0; i < St::AChunks; ++i) {
                const int j = tid + i * Threads, r = j / (StageK / 16),
                          d = (j % (StageK / 16)) * 16, ar = src[r];
                R.a[i] = mx_u4{ 0, 0, 0, 0 };
                if (ar >= 0 && k0 + d < kc)
                    __builtin_memcpy(&R.a[i], a + (long)ar * m.ar + k0 + d, 16);
            }
#pragma unroll
            for (int i = 0; i < St::WChunks; ++i) {
                const int j = tid + i * Threads, c = j / (StageK / 32),
                          d = (j % (StageK / 32)) * 16;
                bool valid;
                const int wn = wrow(col0 + c, valid);
                R.w[i] = mx_u4{ 0, 0, 0, 0 };
                if (valid && k0 + 2 * d < kc) {
                    const r4d_u32x4 q = mx_ldg16(w + (long)wn * m.wrow[cls] + k0 / 2 + d);
                    R.w[i] = mx_u4{ q[0], q[1], q[2], q[3] };
                }
            }
#pragma unroll
            for (int i = 0; i < St::SChunks; ++i) {
                const int j = tid + i * Threads, c = j / KB, kb = k0 + (j % KB) * 128;
                bool valid;
                const int wn = wrow(col0 + c, valid);
                R.s[i] = 0x7f7f7f7fu;
                if (j < BN * KB && valid && kb < kc)
                    R.s[i] = mx_ldg4(ws + (long)wn * m.srow[cls] + kb / 32);
            }
            if (tid < 16 * KS) {
                const int ar = src[tid / KS], k_off = k0 + (tid % KS) * SStep;
                R.sa = ar >= 0 && k_off < kc ? as[(long)ar * m.asr + k_off / SStep] : 0;
            }
        };
        auto store = [&](const St& R) {
#pragma unroll
            for (int i = 0; i < St::AChunks; ++i) {
                const int j = tid + i * Threads, r = j / (StageK / 16),
                          d = (j % (StageK / 16)) * 16;
                *reinterpret_cast<mx_u4*>(aa + r * P + d) = R.a[i];
            }
#pragma unroll
            for (int i = 0; i < St::WChunks; ++i) {
                const int j = tid + i * Threads, c = j / (StageK / 32),
                          d = (j % (StageK / 32)) * 16;
#pragma unroll
                for (int t = 0; t < 4; ++t)
                    *reinterpret_cast<uint2*>(bb + c * P + 2 * d + 8 * t) = mx_codes8(R.w[i][t]);
            }
#pragma unroll
            for (int i = 0; i < St::SChunks; ++i) {
                const int j = tid + i * Threads;
                if (j < BN * KB) ss[j] = R.s[i];
            }
            if (tid < 16 * KS) sa[tid] = R.sa;
        };
        auto total = r4d_fp8::acc_zero();
        auto compute = [&](int s) {
            const int k0 = ColTiles == 1 ? s * StageK : (s % ksn) * StageK;
#pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                if (k0 + kb * 128 >= kc) break;
                const uint32_t exps = ss[mycol * KB + kb];
#pragma unroll
                for (int group = 0; group < 4; ++group) {
                    auto raw = r4d_fp8::acc_zero();
#pragma unroll
                    for (int k = kb * 128 + group * 32; k < kb * 128 + (group + 1) * 32; k += 16)
                        raw = r4d_fp8::mma(r4d_fp8::frag<StageK>(aa, 0, k, lane),
                                           r4d_fp8::frag<StageK>(bb, wave * 16, k, lane), raw);
                    const uint32_t exp = (exps >> (8 * group)) & 0xffu;
                    const float scale = __uint_as_float(exp == 255 ? 0x7fc00000u
                                                        : exp      ? (exp << 23)
                                                                   : 0x00400000u);
                    const int sidx = AG32 ? (kb * 4 + group) : kb;
#pragma unroll
                    for (int row = 0; row < 8; ++row)
                        if (rv[row]) total[row] += raw[row] * sa[(rowbase + row) * KS + sidx] * scale;
                }
            }
            if (ColTiles == 1 ? (s == ksn - 1) : (s % ksn == ksn - 1)) {
                const int tile_col0 = ColTiles == 1 ? colb : colb + (s / ksn) * BN;
                if constexpr (FUSED_RELU2_FP8) {
                    constexpr int PO = 2 * BN + 16;
                    const int cnt = min(16, hi - r0);
                    lds_barrier();
                    uint8_t* ob = bb;
#pragma unroll
                    for (int row = 0; row < 8; ++row) {
                        const int r_loc = rowbase + row;
                        if (r_loc < cnt)
                            *reinterpret_cast<uint16_t*>(ob + r_loc * PO + 2 * mycol) =
                                rv[row] ? mx_relu2c_h(total[row], m.limit, m.inv_limit,
                                                      m.relu2_round)
                                        : 0;
                    }
                    lds_barrier();
                    mx_quant32_from_lds<Threads, BN, PO>(ob, cnt, r0, tile_col0,
                                                         reinterpret_cast<uint8_t*>(y_out), qs, m);
                } else {
                    uint16_t* y = reinterpret_cast<uint16_t*>(y_out);
                    const int n = tile_col0 + mycol;
#pragma unroll
                    for (int row = 0; row < 8; ++row) {
                        const int r = r0 + rowbase + row;
                        if (r < hi && n < m.N) y[(long)r * m.yr + n] = f32_to_bf16(total[row]);
                    }
                }
                total = r4d_fp8::acc_zero();
            }
        };
        St R;
        load(0, R);
        for (int s = 0; s < S; ++s) {
            store(R);
            lds_barrier();
            if (s + 1 < S) load(s + 1, R);
            compute(s);
            lds_barrier();
        }
    }
}
template <int StageK, int ColTiles, bool AG32 = false, bool COMPACT = false,
          class CH = R4dUnchained>
__global__ __launch_bounds__(128) void moe_mxfp4_expert_kernel(
    const uint8_t* a, const float* as, const void* w0, const void* s0, const void* w1,
    const void* s1, const int* sorted, const int* offset, uint16_t* y, MxMeta m) {
    if (CH::on) r4d_chain_wait();
    moe_mxfp4_expert_body<StageK, ColTiles, AG32, COMPACT, false>(a, as, w0, s0, w1, s1, sorted,
                                                                  offset, y, nullptr, m);
    if (CH::on) r4d_chain_done();
}
template <int StageK, int ColTiles, bool AG32 = false, bool COMPACT = false,
          class CH = R4dUnchained>
__global__ __launch_bounds__(128) void moe_mxfp4_expert_relu2_fp8_kernel(
    const uint8_t* a, const float* as, const void* w0, const void* s0, const void* w1,
    const void* s1, const int* sorted, const int* offset, uint8_t* q, float* qs, MxMeta m) {
    if (CH::on) r4d_chain_wait();
    moe_mxfp4_expert_body<StageK, ColTiles, AG32, COMPACT, true>(a, as, w0, s0, w1, s1, sorted,
                                                                 offset, q, qs, m);
    if (CH::on) r4d_chain_done();
}

/* The small-M form at GLM's TP8 slices: expert-major with the same per-element sequence as the two
 * forms above, so their bytes. A verify pass of one stream routes 8 to 48 rows over as many
 * experts, and there those forms spend their time around the loads: an expert's block was a long
 * chain of short stages, and the blocks the LDS admitted came in rounds whose last one ran nearly
 * empty. This form shortens and thins the chain:
 *  - Block row y takes the y-th touched expert (a wave counts the non-empty runs by ballot), so the
 *    grid has min(experts, rows) + 1 rows rather than one an expert, most of them idle.
 *  - Weight codes stay packed in LDS and are decoded at the fragment read, which halves the
 *    weight tile; gate_up stages 512 of K, so a stage reads 256 bytes of each weight row where the
 *    256 stage read 128, and down reads its 128-byte rows whole over four column tiles.
 *  - Loads are unconditional from clamped addresses and masked at the store, so a store waits for
 *    its own stage and not the prefetch; weight rows load through global pointers, the barriers
 *    order LDS only, and a 128 of K reads its activation scales and eight fragment pairs before its
 *    WMMA chains. */
template <int StageK, bool AG32 = false>
struct MxSmall {
    static constexpr int Threads = 128, BN = 64, KB = StageK / 128;
    static constexpr int KS = KB * (AG32 ? 4 : 1), SStep = AG32 ? 32 : 128;
    static constexpr int AChunks = StageK / Threads, WChunks = BN * StageK / 32 / Threads,
                         SChunks = (BN * KB + Threads - 1) / Threads,
                         SAChunks = (16 * KS + Threads - 1) / Threads;
    mx_u4 a[AChunks], w[WChunks];
    uint32_t s[SChunks];
    float sa[SAChunks];
    uint32_t ok;
};
template <int StageK, bool AG32>
struct MxSmallLds {
    static constexpr int BN = 64, KB = StageK / 128, KS = KB * (AG32 ? 4 : 1);
    static constexpr int PA = StageK + 8, PB = StageK / 2 + 8;
    uint8_t aa[16 * PA];
    uint8_t bb[BN * PB];
    uint32_t ss[BN * KB];
    float sa[16 * KS];
    int src[16];
};
/* At StageK = 256 with ag32 = 1, XOR-swizzled 256-byte A / 128-byte B pitches, wave-exchanged
 * weight exponents, and register-broadcast row indices pack LDS into 12,800 B (10 resident
 * workgroups per 128 KiB WGP instead of 9) with zero LDS bank conflicts. */
template <>
struct MxSmallLds<256, true> {
    static constexpr int PA = 256, PB = 128;
    uint8_t aa[16 * PA];
    uint8_t bb[64 * PB];
    float sa[16 * 8];
};
template <int StageK, int ColTiles, bool AG32 = false, bool FUSED_RELU2_FP8 = false>
__device__ __forceinline__ void moe_mxfp4_small_body(
    const uint8_t* a, const float* as, const void* w0, const void* s0, const void* w1,
    const void* s1, const int* sorted, const int* offset, void* y_out, float* qs, MxMeta m) {
    using St = MxSmall<StageK, AG32>;
    using Lds = MxSmallLds<StageK, AG32>;
    constexpr bool kCompact256 = (StageK == 256 && AG32);
    constexpr bool kRegFused = (FUSED_RELU2_FP8 && ColTiles == 2);
    constexpr int BN = St::BN, Threads = St::Threads, KB = St::KB, KS = St::KS,
                  SStep = St::SStep, PA = Lds::PA, PB = Lds::PB;
    static_assert(St::AChunks <= 8 && St::WChunks <= 16 && St::SChunks <= 4 &&
                      (AG32 || 16 * KB <= Threads) && St::SAChunks <= 32 &&
                      (!FUSED_RELU2_FP8 || kRegFused || BN * PB >= 16 * (2 * BN + 16)) &&
                      (!kCompact256 || sizeof(Lds) == 12800),
                  "stage chunks must fit the load mask and compact LDS budget");
    __shared__ __align__(16) Lds sl;
    const int tid = threadIdx.x, lane = tid & 31, wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int colb = blockIdx.x * (BN * ColTiles);
    const int exp_rows = min(m.experts, m.T);
    if ((int)blockIdx.y >= exp_rows) {
        if (m.no_zero_tail || (int)blockIdx.y > exp_rows) return;
        const int r0 = offset[m.experts];
        if (r0 < m.T) {
            if constexpr (FUSED_RELU2_FP8) {
                mx_zero_tail_fp8<Threads, BN * ColTiles>(r0, m.T - r0, colb,
                                                         reinterpret_cast<uint8_t*>(y_out), qs, m);
            } else if (m.out16) {
                uint16_t* y = reinterpret_cast<uint16_t*>(y_out);
                constexpr int kCols8 = (BN * ColTiles) / 8;
                const long total = (long)(m.T - r0) * kCols8;
                for (long i = tid; i < total; i += Threads) {
                    const int r = r0 + (int)(i / kCols8);
                    const int n = colb + (int)(i % kCols8) * 8;
                    if (n + 8 <= m.N) {
                        *reinterpret_cast<r4d_u32x4*>(y + (long)r * m.yr + n) =
                            r4d_u32x4{ 0, 0, 0, 0 };
                    } else if (n < m.N) {
                        for (int q = 0; n + q < m.N; ++q) y[(long)r * m.yr + n + q] = 0;
                    }
                }
            } else {
                uint16_t* y = reinterpret_cast<uint16_t*>(y_out);
                for (long i = tid; i < (long)(m.T - r0) * BN * ColTiles; i += Threads) {
                    const int n = colb + (int)(i % (BN * ColTiles));
                    if (n < m.N) y[(long)(r0 + i / (BN * ColTiles)) * m.yr + n] = 0;
                }
            }
        }
        return;
    }
    int e, lo, hi;
    if (m.T >= m.experts) {
        /* One block row per expert when the grid already covers every expert; skip ballot scan. */
        e = (int)blockIdx.y;
        lo = offset[e];
        hi = offset[e + 1];
        if (lo >= hi) return;
    } else {
        if (!mx_find_live_expert(offset, m.experts, (int)blockIdx.y, lane, e, lo, hi)) return;
    }
    e = __builtin_amdgcn_readfirstlane(e);
    lo = __builtin_amdgcn_readfirstlane(lo);
    hi = __builtin_amdgcn_readfirstlane(hi);
    const int cls = e & 1, kc = m.k[cls];
    [[maybe_unused]] const int pw = FUSED_RELU2_FP8 ? m.N : (m.N / m.parts);
    [[maybe_unused]] const int cw = FUSED_RELU2_FP8 ? m.n[cls] : (m.n[cls] / m.parts);
    const auto* w = entry(cls ? w1 : w0, cls ? m.wstep[1] : m.wstep[0], e / 2);
    const auto* ws = entry(cls ? s1 : s0, cls ? m.sstep[1] : m.sstep[0], e / 2);
    [[maybe_unused]] const int ksn = (kc + StageK - 1) / StageK;
    [[maybe_unused]] const int tiles =
        kRegFused ? 2 : min(ColTiles, (m.N - colb + BN - 1) / BN);
    [[maybe_unused]] const int S = tiles * ksn;
    const int rowbase = (lane >> 4) * 8, mycol = wave * 16 + (lane & 15);
    auto wrow = [&](int n, bool& valid) __attribute__((always_inline)) {
        if constexpr (FUSED_RELU2_FP8) {
            valid = n < m.n[cls];
            return n;
        } else {
            if (m.parts == 1) {
                valid = n < m.n[cls];
                return n;
            }
            const int within = n % pw;
            valid = n < m.N && within < cw;
            return (n / pw) * cw + within;
        }
    };
    for (int r0 = lo; r0 < hi; r0 += 16) {
        if constexpr (!kCompact256) {
            if (r0 > lo) lds_barrier();
        }
        uint32_t live_mask;
        [[maybe_unused]] uint32_t a_ok_bits = 0u;
        [[maybe_unused]] uint32_t wave_has_bits = 0u;
        [[maybe_unused]] const uint8_t *ap0 = a, *ap1 = a;
        [[maybe_unused]] const float* asp_s = as;
        if constexpr (kCompact256) {
            int ar_lane = -1;
            if (lane < 16) {
                const int r = r0 + lane, flat = r < hi ? sorted[r] : -1;
                const int ar = flat < 0 ? -1 : m.sorted_a ? r : flat / m.topk;
                ar_lane = ar >= 0 && ar < m.Arows ? ar : -1;
            }
            live_mask = __builtin_amdgcn_ballot_w32(ar_lane >= 0) & 0xffffu;
            const int r0_a = 2 * wave;
            const int a0_lo = __builtin_amdgcn_readlane(ar_lane, r0_a);
            const int a0_hi = __builtin_amdgcn_readlane(ar_lane, r0_a + 1);
            const int a1_lo = __builtin_amdgcn_readlane(ar_lane, 8 + r0_a);
            const int a1_hi = __builtin_amdgcn_readlane(ar_lane, 8 + r0_a + 1);
            const int a_src0 = (lane & 16) ? a0_hi : a0_lo;
            const int a_src1 = (lane & 16) ? a1_hi : a1_lo;
            const int r_sa = 4 * wave;
            const int sa0 = __builtin_amdgcn_readlane(ar_lane, r_sa);
            const int sa1 = __builtin_amdgcn_readlane(ar_lane, r_sa + 1);
            const int sa2 = __builtin_amdgcn_readlane(ar_lane, r_sa + 2);
            const int sa3 = __builtin_amdgcn_readlane(ar_lane, r_sa + 3);
            const int sa_src = (lane & 16) ? ((lane & 8) ? sa3 : sa2) : ((lane & 8) ? sa1 : sa0);
            a_ok_bits = (uint32_t)(a_src0 >= 0) | ((uint32_t)(a_src1 >= 0) << 1) |
                        ((uint32_t)(sa_src >= 0) << 2);
            wave_has_bits = (uint32_t)((live_mask & (3u << r0_a)) != 0u) |
                            ((uint32_t)((live_mask & (3u << (8 + r0_a))) != 0u) << 1) |
                            ((uint32_t)((live_mask & (15u << r_sa)) != 0u) << 2);
            ap0 = a + (long)max(a_src0, 0) * m.ar + (tid & 15) * 16;
            ap1 = a + (long)max(a_src1, 0) * m.ar + (tid & 15) * 16;
            asp_s = as + (long)max(sa_src, 0) * m.asr + (tid & 7);
        } else {
            if (tid < 16) {
                const int r = r0 + tid, flat = r < hi ? sorted[r] : -1;
                const int ar = flat < 0 ? -1 : m.sorted_a ? r : flat / m.topk;
                sl.src[tid] = ar >= 0 && ar < m.Arows ? ar : -1;
            }
            lds_barrier();
            live_mask = __builtin_amdgcn_ballot_w32(lane < 16 && sl.src[lane & 15] >= 0) & 0xffffu;
        }
        const int cnt = min(16, hi - r0);
        auto col_of = [&](int tile, int c) __attribute__((always_inline)) {
            if constexpr (kRegFused)
                return colb + (c >> 4) * 32 + tile * 16 + (c & 15);
            else
                return colb + tile * BN + c;
        };
        // kCompact256 is only dispatched when kc is a multiple of 256, so every 256-K stage is full.
        auto load = [&](int tile, int k0, St& L) __attribute__((always_inline)) {
            uint32_t ok = 0;
            if constexpr (kCompact256) {
                if (wave_has_bits & 1u) {
                    const r4d_u32x4 q = mx_ldg16(ap0 + k0);
                    L.a[0] = mx_u4{ q[0], q[1], q[2], q[3] };
                }
                if (wave_has_bits & 2u) {
                    const r4d_u32x4 q = mx_ldg16(ap1 + k0);
                    L.a[1] = mx_u4{ q[0], q[1], q[2], q[3] };
                }
            } else {
#pragma unroll
                for (int i = 0; i < St::AChunks; ++i) {
                    const int j = tid + i * Threads, r = j / (StageK / 16),
                              d = (j % (StageK / 16)) * 16, ar = sl.src[r];
                    L.a[i] = mx_u4{ 0, 0, 0, 0 };
                    if (ar >= 0 && k0 + d < kc) {
                        const r4d_u32x4 q = mx_ldg16(a + (long)ar * m.ar + k0 + d);
                        L.a[i] = mx_u4{ q[0], q[1], q[2], q[3] };
                    }
                }
            }
            if constexpr (kCompact256 && kRegFused) {
                const int c0 = tid >> 3, d = (tid & 7) * 16;
                const int wn0 = colb + tile * 16 + c0;
                const uint8_t* wp0 = w + (long)wn0 * m.wrow[cls] + (k0 >> 1) + d;
                const long wstep32 = (long)32 * m.wrow[cls];
#pragma unroll
                for (int i = 0; i < St::WChunks; ++i) {
                    const bool v = (wn0 + i * 32 < m.n[cls]);
                    const r4d_u32x4 q = mx_ldg16(v ? (wp0 + (long)i * wstep32) : w);
                    L.w[i] = mx_u4{ q[0], q[1], q[2], q[3] };
                    ok |= (uint32_t)v << (8 + i);
                }
            } else {
#pragma unroll
                for (int i = 0; i < St::WChunks; ++i) {
                    const int j = tid + i * Threads, c = j / (StageK / 32),
                              d = (j % (StageK / 32)) * 16;
                    bool valid;
                    const int wn = wrow(col_of(tile, c), valid);
                    const bool v = valid && (kCompact256 || k0 + 2 * d < kc);
                    const r4d_u32x4 q =
                        mx_ldg16(w + (v ? (long)wn * m.wrow[cls] + (k0 >> 1) + d : 0));
                    L.w[i] = mx_u4{ q[0], q[1], q[2], q[3] };
                    ok |= (uint32_t)v << (8 + i);
                }
            }
            if constexpr (kCompact256) {
                bool valid;
                const int wn = wrow(col_of(tile, mycol), valid);
                const int kb_k = k0 + (lane >> 4) * 128;
                L.s[0] = mx_ldg4(ws + (valid ? (long)wn * m.srow[cls] + (kb_k >> 5) : 0));
                ok |= (uint32_t)valid << 24;
                if (wave_has_bits & 4u)
                    L.sa[0] = *(const __attribute__((address_space(1))) float*)(asp_s + (k0 >> 5));
            } else {
#pragma unroll
                for (int i = 0; i < St::SChunks; ++i) {
                    const int j = tid + i * Threads, c = j / KB, kb = k0 + (j % KB) * 128;
                    bool valid;
                    const int wn = wrow(col_of(tile, c), valid);
                    const bool v = j < BN * KB && valid && kb < kc;
                    L.s[i] = mx_ldg4(ws + (v ? (long)wn * m.srow[cls] + (kb >> 5) : 0));
                    ok |= (uint32_t)v << (24 + i);
                }
#pragma unroll
                for (int i = 0; i < St::SAChunks; ++i) {
                    const int j = tid + i * Threads, r = (j / KS) & 15, g = j % KS;
                    const int ar = sl.src[r], k_off = k0 + g * SStep;
                    L.sa[i] = (j < 16 * KS && ar >= 0 && k_off < kc)
                                  ? as[(long)ar * m.asr + k_off / SStep]
                                  : 0.f;
                }
            }
            L.ok = ok;
        };
        auto store = [&](const St& L) __attribute__((always_inline)) {
            if constexpr (kCompact256) {
                const int d_a = (tid & 15) * 16;
                const mx_u4 z4{ 0, 0, 0, 0 };
                // Rows whose wave has no live slots are never accumulated or written (masked by
                // live_mask in the epilogue), so skip their LDS zero-fills.
                {
                    const int r0_s = (tid >> 4), sw0 = (r0_s & 15) << 3;
                    if (wave_has_bits & 1u) {
                        const mx_u4 a0_v = (a_ok_bits & 1u) ? L.a[0] : z4;
                        *reinterpret_cast<uint2*>(sl.aa + r0_s * PA + (d_a ^ sw0)) =
                            uint2{ a0_v[0], a0_v[1] };
                        *reinterpret_cast<uint2*>(sl.aa + r0_s * PA + ((d_a + 8) ^ sw0)) =
                            uint2{ a0_v[2], a0_v[3] };
                    }
                    const int r1_s = r0_s + 8, sw1 = (r1_s & 15) << 3;
                    if (wave_has_bits & 2u) {
                        const mx_u4 a1_v = (a_ok_bits & 2u) ? L.a[1] : z4;
                        *reinterpret_cast<uint2*>(sl.aa + r1_s * PA + (d_a ^ sw1)) =
                            uint2{ a1_v[0], a1_v[1] };
                        *reinterpret_cast<uint2*>(sl.aa + r1_s * PA + ((d_a + 8) ^ sw1)) =
                            uint2{ a1_v[2], a1_v[3] };
                    }
                }
#pragma unroll
                for (int i = 0; i < St::WChunks; ++i) {
                    const int c = (tid >> 3) + i * 16, d = (tid & 7) * 16, sw = (c & 15) << 3;
                    const mx_u4 q = (L.ok >> (8 + i)) & 1u ? L.w[i] : z4;
                    *reinterpret_cast<uint2*>(sl.bb + c * PB + (d ^ sw)) = uint2{ q[0], q[1] };
                    *reinterpret_cast<uint2*>(sl.bb + c * PB + ((d + 8) ^ sw)) =
                        uint2{ q[2], q[3] };
                }
                if (wave_has_bits & 4u)
                    sl.sa[(tid & 7) * 16 + (tid >> 3)] = (a_ok_bits & 4u) ? L.sa[0] : 0.f;
            } else {
#pragma unroll
                for (int i = 0; i < St::AChunks; ++i) {
                    const int j = tid + i * Threads, r = j / (StageK / 16),
                              d = (j % (StageK / 16)) * 16;
                    *reinterpret_cast<mx_u4*>(sl.aa + r * PA + d) = L.a[i];
                }
#pragma unroll
                for (int i = 0; i < St::WChunks; ++i) {
                    const int j = tid + i * Threads, c = j / (StageK / 32),
                              d = (j % (StageK / 32)) * 16;
                    const mx_u4 q = (L.ok >> (8 + i)) & 1u ? L.w[i] : mx_u4{ 0, 0, 0, 0 };
                    *reinterpret_cast<uint2*>(sl.bb + c * PB + d) = uint2{ q[0], q[1] };
                    *reinterpret_cast<uint2*>(sl.bb + c * PB + d + 8) = uint2{ q[2], q[3] };
                }
#pragma unroll
                for (int i = 0; i < St::SChunks; ++i) {
                    const int j = tid + i * Threads;
                    if (j < BN * KB) sl.ss[j] = (L.ok >> (24 + i)) & 1u ? L.s[i] : 0x7f7f7f7fu;
                }
#pragma unroll
                for (int i = 0; i < St::SAChunks; ++i) {
                    const int j = tid + i * Threads;
                    if (j < 16 * KS) sl.sa[(j % KS) * 16 + j / KS] = L.sa[i];
                }
            }
        };
        auto compute_k = [&](int k0, uint32_t s_cur, r4d_fp8::f8v& total)
            __attribute__((always_inline)) {
            [[maybe_unused]] const uint32_t s_other =
                kCompact256 ? r4d_xor_lane_u32<16>(s_cur) : 0u;
#pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                if constexpr (!kCompact256) {
                    if (k0 + kb * 128 >= kc) break;
                }
                uint32_t exps;
                if constexpr (kCompact256) {
                    exps = (kb == 0) ? ((lane & 16) ? s_other : s_cur)
                                     : ((lane & 16) ? s_cur : s_other);
                } else {
                    exps = sl.ss[mycol * KB + kb];
                }
                float act[8];
                if constexpr (!AG32) {
#pragma unroll
                    for (int row = 0; row < 8; ++row) act[row] = sl.sa[kb * 16 + rowbase + row];
                }
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int k = kb * 128 + g * 32;
                    r4d_fp8::i2v fa0, fa1;
                    uint32_t p0, p1;
                    if constexpr (kCompact256) {
                        const int r_a = lane & 15, sw = r_a << 3;
                        const int k_off = k + rowbase;
                        const uint2 ua0 =
                            *reinterpret_cast<const uint2*>(sl.aa + r_a * PA + (k_off ^ sw));
                        const uint2 ua1 =
                            *reinterpret_cast<const uint2*>(sl.aa + r_a * PA + ((k_off + 16) ^ sw));
                        fa0 = r4d_fp8::i2v{ (int)ua0.x, (int)ua0.y };
                        fa1 = r4d_fp8::i2v{ (int)ua1.x, (int)ua1.y };
                        const int off0 = (k + rowbase) >> 1;
                        p0 = *reinterpret_cast<const uint32_t*>(sl.bb + mycol * PB + (off0 ^ sw));
                        p1 = *reinterpret_cast<const uint32_t*>(sl.bb + mycol * PB +
                                                                ((off0 + 8) ^ sw));
                    } else {
                        fa0 = r4d_fp8::frag<StageK>(sl.aa, 0, k, lane);
                        fa1 = r4d_fp8::frag<StageK>(sl.aa, 0, k + 16, lane);
                        p0 = *reinterpret_cast<const uint32_t*>(sl.bb + mycol * PB +
                                                                (k + rowbase) / 2);
                        p1 = *reinterpret_cast<const uint32_t*>(sl.bb + mycol * PB +
                                                                (k + 16 + rowbase) / 2);
                    }
                    const uint2 v0 = mx_codes8(p0);
                    auto raw = r4d_fp8::mma(fa0, r4d_fp8::i2v{ (int)v0.x, (int)v0.y },
                                            r4d_fp8::acc_zero());
                    const uint2 v1 = mx_codes8(p1);
                    raw = r4d_fp8::mma(fa1, r4d_fp8::i2v{ (int)v1.x, (int)v1.y }, raw);
                    const uint32_t exp = (exps >> (8 * g)) & 0xffu;
                    const float scale = __uint_as_float(exp == 255 ? 0x7fc00000u
                                                        : exp      ? (exp << 23)
                                                                   : 0x00400000u);
                    const float* act_g = sl.sa + (kb * 4 + g) * 16 + rowbase;
                    // Dropped rows stage zeros in A and sa (or fold NaN under code-255 weight
                    // scales) and are masked to zero in the epilogue via live_mask.
                    if constexpr (AG32) {
                        if (cnt == 1) {
                            if (rowbase == 0) total[0] = fmaf(raw[0], act_g[0] * scale, total[0]);
                        } else if (cnt <= 4) {
                            if (rowbase == 0) {
                                const float4 a0 = *reinterpret_cast<const float4*>(act_g);
                                total[0] = fmaf(raw[0], a0.x * scale, total[0]);
                                total[1] = fmaf(raw[1], a0.y * scale, total[1]);
                                total[2] = fmaf(raw[2], a0.z * scale, total[2]);
                                total[3] = fmaf(raw[3], a0.w * scale, total[3]);
                            }
                        } else if (cnt <= 8) {
                            if (rowbase == 0) {
                                const float4 a0 = *reinterpret_cast<const float4*>(act_g);
                                const float4 a1 = *reinterpret_cast<const float4*>(act_g + 4);
                                total[0] = fmaf(raw[0], a0.x * scale, total[0]);
                                total[1] = fmaf(raw[1], a0.y * scale, total[1]);
                                total[2] = fmaf(raw[2], a0.z * scale, total[2]);
                                total[3] = fmaf(raw[3], a0.w * scale, total[3]);
                                total[4] = fmaf(raw[4], a1.x * scale, total[4]);
                                total[5] = fmaf(raw[5], a1.y * scale, total[5]);
                                total[6] = fmaf(raw[6], a1.z * scale, total[6]);
                                total[7] = fmaf(raw[7], a1.w * scale, total[7]);
                            }
                        } else {
                            const float4 a0 = *reinterpret_cast<const float4*>(act_g);
                            const float4 a1 = *reinterpret_cast<const float4*>(act_g + 4);
                            total[0] = fmaf(raw[0], a0.x * scale, total[0]);
                            total[1] = fmaf(raw[1], a0.y * scale, total[1]);
                            total[2] = fmaf(raw[2], a0.z * scale, total[2]);
                            total[3] = fmaf(raw[3], a0.w * scale, total[3]);
                            total[4] = fmaf(raw[4], a1.x * scale, total[4]);
                            total[5] = fmaf(raw[5], a1.y * scale, total[5]);
                            total[6] = fmaf(raw[6], a1.z * scale, total[6]);
                            total[7] = fmaf(raw[7], a1.w * scale, total[7]);
                        }
                    } else {
#pragma unroll
                        for (int row = 0; row < 8; ++row) total[row] += raw[row] * act[row] * scale;
                    }
                    sched_barrier();
                }
            }
        };
        if constexpr (kRegFused) {
            auto total = r4d_fp8::acc_zero();
            uint32_t h0[4] = { 0u, 0u, 0u, 0u };
            St L;
            load(0, 0, L);
            if constexpr (kCompact256) {
                if (r0 > lo) lds_barrier();
            }
            int cur_tile = 0, cur_k = 0;
            for (int s = 0; s < S; ++s) {
                store(L);
                const uint32_t s_cur =
                    kCompact256 ? ((L.ok & (1u << 24)) ? L.s[0] : 0x7f7f7f7fu) : 0u;
                lds_barrier();
                int nxt_tile = cur_tile, nxt_k = cur_k + StageK;
                const bool tile_end = nxt_k >= kc;
                if (tile_end) {
                    nxt_k = 0;
                    ++nxt_tile;
                }
                if (s + 1 < S) load(nxt_tile, nxt_k, L);
                compute_k(cur_k, s_cur, total);
                if (tile_end && cur_tile == 0) {
                    // Pack Tile 0 clamped ReLU^2 BF16 outputs into 4 registers so one K-loop and
                    // one accumulator serve both interleaved column halves without LDS staging.
                    if (cnt == 1) {
                        const uint16_t lo_h =
                            (rowbase == 0 && (live_mask & 1u))
                                ? mx_relu2c_h(total[0], m.limit, m.inv_limit, m.relu2_round)
                                : 0;
                        h0[0] = (uint32_t)lo_h;
                    } else {
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            if (2 * p >= cnt) break;
                            const int r_lo = rowbase + 2 * p;
                            const int r_hi = r_lo + 1;
                            const uint16_t lo_h =
                                (r_lo < cnt && (live_mask & (1u << r_lo)))
                                    ? mx_relu2c_h(total[2 * p], m.limit, m.inv_limit, m.relu2_round)
                                    : 0;
                            const uint16_t hi_h =
                                (r_hi < cnt && (live_mask & (1u << r_hi)))
                                    ? mx_relu2c_h(total[2 * p + 1], m.limit, m.inv_limit,
                                                  m.relu2_round)
                                    : 0;
                            h0[p] = (uint32_t)lo_h | ((uint32_t)hi_h << 16);
                            sched_barrier();
                        }
                    }
                    total = r4d_fp8::acc_zero();
                }
                if (s + 1 < S) lds_barrier();
                cur_tile = nxt_tile;
                cur_k = nxt_k;
            }
            const int wave_col0 = colb + wave * 32;
            if (wave_col0 < m.N) {
                const int c = lane & 15;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j >= cnt) break;
                    const int r_loc = rowbase + j;
                    const bool valid_r = r_loc < cnt;
                    const bool row_live = valid_r && ((live_mask & (1u << r_loc)) != 0u);
                    const float v0 =
                        bf16_to_f32((uint16_t)(h0[j >> 1] >> (16 * (j & 1))));
                    const float v1 =
                        row_live ? mx_relu2c_f32(total[j], m.limit, m.inv_limit, m.relu2_round)
                                 : 0.0f;
                    mx_reg_quant32_row(v0, v1, valid_r, r0 + r_loc, wave_col0, c,
                                       reinterpret_cast<uint8_t*>(y_out), qs, m);
                    sched_barrier();
                }
            }
        } else {
            auto emit_lds_epilogue = [&](int tile_col0, const r4d_fp8::f8v& acc)
                __attribute__((always_inline)) {
                if constexpr (FUSED_RELU2_FP8) {
                    constexpr int PO = 2 * BN + 16;
                    lds_barrier();
                    uint8_t* ob = sl.bb;
                    if (cnt == 1) {
                        if (rowbase == 0)
                            *reinterpret_cast<uint16_t*>(ob + 2 * mycol) =
                                (live_mask & 1u)
                                    ? mx_relu2c_h(acc[0], m.limit, m.inv_limit, m.relu2_round)
                                    : 0;
                    } else {
#pragma unroll
                        for (int row = 0; row < 8; ++row) {
                            if (row >= cnt) break;
                            const int r_loc = rowbase + row;
                            if (r_loc < cnt)
                                *reinterpret_cast<uint16_t*>(ob + r_loc * PO + 2 * mycol) =
                                    (live_mask & (1u << r_loc))
                                        ? mx_relu2c_h(acc[row], m.limit, m.inv_limit, m.relu2_round)
                                        : 0;
                            sched_barrier();
                        }
                    }
                    lds_barrier();
                    mx_quant32_from_lds<Threads, BN, PO, 16>(
                        ob, cnt, r0, tile_col0, reinterpret_cast<uint8_t*>(y_out), qs, m);
                } else {
                    uint16_t* y = reinterpret_cast<uint16_t*>(y_out);
                    const int n = tile_col0 + mycol;
#pragma unroll
                    for (int row = 0; row < 8; ++row) {
                        const int r_loc = rowbase + row;
                        const int r = r0 + r_loc;
                        if (r < hi && n < m.N)
                            y[(long)r * m.yr + n] =
                                (live_mask & (1u << r_loc)) ? f32_to_bf16(acc[row]) : 0;
                    }
                }
            };
            if constexpr (ColTiles == 1) {
                auto total = r4d_fp8::acc_zero();
                St L;
                load(0, 0, L);
                if constexpr (kCompact256) {
                    if (r0 > lo) lds_barrier();
                }
                for (int k0 = 0; k0 < kc; k0 += StageK) {
                    store(L);
                    const uint32_t s_cur =
                        kCompact256 ? ((L.ok & (1u << 24)) ? L.s[0] : 0x7f7f7f7fu) : 0u;
                    lds_barrier();
                    if (k0 + StageK < kc) load(0, k0 + StageK, L);
                    compute_k(k0, s_cur, total);
                    if (k0 + StageK < kc) lds_barrier();
                }
                emit_lds_epilogue(colb, total);
            } else {
                auto total = r4d_fp8::acc_zero();
                St L;
                load(0, 0, L);
                if constexpr (kCompact256) {
                    if (r0 > lo) lds_barrier();
                }
                int cur_tile = 0, cur_k = 0;
                for (int s = 0; s < S; ++s) {
                    store(L);
                    const uint32_t s_cur =
                        kCompact256 ? ((L.ok & (1u << 24)) ? L.s[0] : 0x7f7f7f7fu) : 0u;
                    lds_barrier();
                    int nxt_tile = cur_tile, nxt_k = cur_k + StageK;
                    const bool tile_end = nxt_k >= kc;
                    if (tile_end) {
                        nxt_k = 0;
                        ++nxt_tile;
                    }
                    if (s + 1 < S) load(nxt_tile, nxt_k, L);
                    compute_k(cur_k, s_cur, total);
                    if (tile_end) {
                        emit_lds_epilogue(colb + cur_tile * BN, total);
                        total = r4d_fp8::acc_zero();
                    }
                    if (s + 1 < S) lds_barrier();
                    cur_tile = nxt_tile;
                    cur_k = nxt_k;
                }
            }
        }
    }
}
template <int StageK, int ColTiles, bool AG32 = false, class CH = R4dUnchained>
__global__ __launch_bounds__(128) R4D_WAVES((StageK <= 256 ? 8 : 4)) void moe_mxfp4_small_kernel(
    const uint8_t* a, const float* as, const void* w0, const void* s0, const void* w1,
    const void* s1, const int* sorted, const int* offset, uint16_t* y, MxMeta m) {
    if (CH::on) r4d_chain_wait();
    moe_mxfp4_small_body<StageK, ColTiles, AG32, false>(a, as, w0, s0, w1, s1, sorted, offset, y,
                                                        nullptr, m);
    if (CH::on) r4d_chain_done();
}
template <int StageK, int ColTiles, bool AG32 = false, class CH = R4dUnchained>
__global__ __launch_bounds__(128)
    R4D_WAVES((StageK == 256 ? 8 : 4)) void moe_mxfp4_small_relu2_fp8_kernel(
        const uint8_t* a, const float* as, const void* w0, const void* s0, const void* w1,
        const void* s1, const int* sorted, const int* offset, uint8_t* q, float* qs, MxMeta m) {
    if (CH::on) r4d_chain_wait();
    moe_mxfp4_small_body<StageK, ColTiles, AG32, true>(a, as, w0, s0, w1, s1, sorted, offset, q, qs,
                                                       m);
    if (CH::on) r4d_chain_done();
}

/* Register-direct K-parallel decode form for narrow-N, long-K projections with per-32 activation
 * scales (ag32=1): 4 waves (128 threads) share one 16-column tile and split K in 128-K stripes
 * (512-K stride across the workgroup). Both A and packed FP4 weights load straight into registers
 * via 16-byte global loads and exchange across the two 16-lane halves with v_permlanex16
 * (r4d_xor_lane_u32<16>), eliminating all K-loop barriers and LDS weight/activation staging.
 * Waves 1..3 reduce once through a compact 3 KiB LDS buffer into wave 0 at the end of K. */
__device__ __forceinline__ void moe_mxfp4_small_kpar_body(
    const uint8_t* a, const float* as, const void* w0, const void* s0, const void* w1,
    const void* s1, const int* sorted, const int* offset, uint16_t* y, MxMeta m) {
    constexpr int BN = 16, Threads = 128;
    __shared__ __align__(16) float red[3][16][17];

    const int tid = threadIdx.x, lane = tid & 31, wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int col0 = (int)blockIdx.x * BN;
    const int exp_rows = min(m.experts, m.T);
    if ((int)blockIdx.y >= exp_rows) {
        if (m.no_zero_tail || (int)blockIdx.y > exp_rows) return;
        const int r0 = offset[m.experts];
        if (r0 < m.T) {
            if (m.out16) {
                constexpr int kCols8 = BN / 8;
                const long total = (long)(m.T - r0) * kCols8;
                for (long i = tid; i < total; i += Threads) {
                    const int r = r0 + (int)(i / kCols8);
                    const int n = col0 + (int)(i % kCols8) * 8;
                    if (n + 8 <= m.N) {
                        *reinterpret_cast<r4d_u32x4*>(y + (long)r * m.yr + n) =
                            r4d_u32x4{ 0, 0, 0, 0 };
                    } else if (n < m.N) {
                        for (int q = 0; n + q < m.N; ++q) y[(long)r * m.yr + n + q] = 0;
                    }
                }
            } else {
                for (long i = tid; i < (long)(m.T - r0) * BN; i += Threads) {
                    const int n = col0 + (int)(i % BN);
                    if (n < m.N) y[(long)(r0 + i / BN) * m.yr + n] = 0;
                }
            }
        }
        return;
    }

    int e, lo, hi;
    if (m.T >= m.experts) {
        e = (int)blockIdx.y;
        lo = offset[e];
        hi = offset[e + 1];
        if (lo >= hi) return;
    } else {
        if (!mx_find_live_expert(offset, m.experts, (int)blockIdx.y, lane, e, lo, hi)) return;
    }
    e = __builtin_amdgcn_readfirstlane(e);
    lo = __builtin_amdgcn_readfirstlane(lo);
    hi = __builtin_amdgcn_readfirstlane(hi);
    const int cls = e & 1, kc = m.k[cls], pw = m.N / m.parts, cw = m.n[cls] / m.parts;
    const auto* w = entry(cls ? w1 : w0, m.wstep[cls], e / 2);
    const auto* ws = entry(cls ? s1 : s0, m.sstep[cls], e / 2);
    const int c = lane & 15, h = lane >> 4, rowbase = h * 8;
    const int wn_c = col0 + c;
    bool wvalid;
    int wn;
    if (m.parts == 1) {
        wvalid = wn_c < m.n[cls];
        wn = wvalid ? wn_c : 0;
    } else {
        const int wn_w = wn_c % pw;
        wvalid = wn_c < m.N && wn_w < cw;
        wn = wvalid ? ((wn_c / pw) * cw + wn_w) : 0;
    }
    const uint8_t* wp = w + (long)wn * m.wrow[cls] + h * 16;
    const uint8_t* ep = ws + (long)wn * m.srow[cls];

    // Clamped pointers let weight and exponent loads issue unconditionally on every lane so the
    // peeled main loop keeps all three prefetch loads in flight across the four WMMA groups.
    auto load_w = [&](int kb, r4d_u32x4& w0_out, r4d_u32x4& w1_out, uint32_t& e_out)
        __attribute__((always_inline)) {
        const uint8_t* p = wp + (kb >> 1);
        w0_out = mx_ldg16(p);
        w1_out = mx_ldg16(p + 32);
        if (!h) e_out = mx_ldg4(ep + (kb >> 5));
    };

    for (int r0 = lo; r0 < hi; r0 += 16) {
        int a_src = -1;
        if (!h) {
            const int r = r0 + c;
            const int flat = r < hi ? sorted[r] : -1;
            const int ar = flat < 0 ? -1 : m.sorted_a ? r : flat / m.topk;
            a_src = ar >= 0 && ar < m.Arows ? ar : -1;
        }
        // Fetch-inactive ensures half 1 reads half 0's a_src even if LLVM sinks the exchange.
        const int a_src_hi =
            __builtin_amdgcn_permlanex16(a_src, a_src, 0x76543210u, 0xFEDCBA98u, true, false);
        a_src = h ? a_src_hi : a_src;
        const uint32_t live_mask = __builtin_amdgcn_ballot_w32(a_src >= 0) & 0xffffu;
        const int cnt = min(16, hi - r0);
        if (live_mask == 0u) {
            if (wave == 0 && col0 + c < m.N) {
                if (cnt == 1) {
                    if (!h) y[(long)r0 * m.yr + col0 + c] = 0;
                } else if (rowbase < cnt) {
#pragma unroll
                    for (int row = 0; row < 8; ++row) {
                        const int r_loc = rowbase + row;
                        if (r_loc < cnt) y[(long)(r0 + r_loc) * m.yr + col0 + c] = 0;
                    }
                }
            }
            continue;
        }

        const uint8_t* ap = a + (long)max(a_src, 0) * m.ar + h * 16;
        const float* asp = as + (long)max(a_src, 0) * m.asr;

        auto total = r4d_fp8::acc_zero();

        auto do_group = [&](const r4d_u32x4& ra, uint32_t p0, uint32_t p1, uint32_t exp,
                            float as_g) __attribute__((always_inline)) {
            const uint32_t as0 = h ? ra[0] : ra[2];
            const uint32_t as1 = h ? ra[1] : ra[3];
            const uint32_t ar0 = r4d_xor_lane_u32<16>(as0);
            const uint32_t ar1 = r4d_xor_lane_u32<16>(as1);
            const r4d_fp8::i2v fa0{ (int)(h ? ar0 : ra[0]), (int)(h ? ar1 : ra[1]) };
            const r4d_fp8::i2v fa1{ (int)(h ? ra[2] : ar0), (int)(h ? ra[3] : ar1) };
            const uint2 v0 = mx_codes8(p0);
            auto raw = r4d_fp8::mma(fa0, r4d_fp8::i2v{ (int)v0.x, (int)v0.y },
                                    r4d_fp8::acc_zero());
            const uint2 v1 = mx_codes8(p1);
            raw = r4d_fp8::mma(fa1, r4d_fp8::i2v{ (int)v1.x, (int)v1.y }, raw);
            const float scale = __uint_as_float(exp == 255 ? 0x7fc00000u
                                                : exp      ? (exp << 23)
                                                           : 0x00400000u);
            const int as_bits = (int)__float_as_uint(as_g);
            // Dropped rows are clamped to row 0 during K and masked to 0 via live_mask on write.
            if (cnt == 1) {
                const float s0 =
                    __uint_as_float((uint32_t)__builtin_amdgcn_readlane(as_bits, 0)) * scale;
                total[0] = fmaf(raw[0], s0, total[0]);
            } else if (cnt <= 4) {
#pragma unroll
                for (int row = 0; row < 4; ++row) {
                    if (row < cnt) {
                        const float s_lo =
                            __uint_as_float((uint32_t)__builtin_amdgcn_readlane(as_bits, row)) *
                            scale;
                        total[row] = fmaf(raw[row], s_lo, total[row]);
                    }
                }
            } else if (cnt <= 8) {
#pragma unroll
                for (int row = 0; row < 8; ++row) {
                    if (row < cnt) {
                        const float s_lo =
                            __uint_as_float((uint32_t)__builtin_amdgcn_readlane(as_bits, row)) *
                            scale;
                        total[row] = fmaf(raw[row], s_lo, total[row]);
                    }
                }
            } else {
#pragma unroll
                for (int row = 0; row < 8; ++row) {
                    const float s_lo = __uint_as_float(
                        (uint32_t)__builtin_amdgcn_readlane(as_bits, row));
                    const float s_hi = __uint_as_float(
                        (uint32_t)__builtin_amdgcn_readlane(as_bits, 8 + row));
                    const float s = (h ? s_hi : s_lo) * scale;
                    total[row] = fmaf(raw[row], s, total[row]);
                }
            }
            sched_barrier();
        };

        auto load_a = [&](int kb, float4& as4, r4d_u32x4& ra0, r4d_u32x4& ra1, r4d_u32x4& ra2,
                          r4d_u32x4& ra3) __attribute__((always_inline)) {
            if (!h) {
                const float* p = asp + (kb >> 5);
                if (m.as16) {
                    as4 = mx_ldg_f4(p);
                } else {
                    as4 = make_float4(*(const __attribute__((address_space(1))) float*)(p + 0),
                                      *(const __attribute__((address_space(1))) float*)(p + 1),
                                      *(const __attribute__((address_space(1))) float*)(p + 2),
                                      *(const __attribute__((address_space(1))) float*)(p + 3));
                }
            }
            ra0 = mx_ldg16(ap + kb);
            ra1 = mx_ldg16(ap + kb + 32);
            ra2 = mx_ldg16(ap + kb + 64);
            ra3 = mx_ldg16(ap + kb + 96);
        };
        auto compute_step = [&](const r4d_u32x4& ra0, const r4d_u32x4& ra1, const r4d_u32x4& ra2,
                                const r4d_u32x4& ra3, const float4& as4, const r4d_u32x4& cw0,
                                const r4d_u32x4& cw1, uint32_t exps_raw)
            __attribute__((always_inline)) {
            const uint32_t exps_hi = (uint32_t)__builtin_amdgcn_permlanex16(
                (int)exps_raw, (int)exps_raw, 0x76543210u, 0xFEDCBA98u, true, false);
            const uint32_t exps = h ? exps_hi : exps_raw;
            {
                const uint32_t ws0 = h ? cw0[0] : cw0[1];
                const uint32_t ws1 = h ? cw0[2] : cw0[3];
                const uint32_t wr0 = r4d_xor_lane_u32<16>(ws0);
                const uint32_t wr1 = r4d_xor_lane_u32<16>(ws1);
                do_group(ra0, h ? wr0 : cw0[0], h ? wr1 : cw0[2], exps & 0xffu, as4.x);
                do_group(ra1, h ? cw0[1] : wr0, h ? cw0[3] : wr1, (exps >> 8) & 0xffu, as4.y);
            }
            {
                const uint32_t ws0 = h ? cw1[0] : cw1[1];
                const uint32_t ws1 = h ? cw1[2] : cw1[3];
                const uint32_t wr0 = r4d_xor_lane_u32<16>(ws0);
                const uint32_t wr1 = r4d_xor_lane_u32<16>(ws1);
                do_group(ra2, h ? wr0 : cw1[0], h ? wr1 : cw1[2], (exps >> 16) & 0xffu, as4.z);
                do_group(ra3, h ? cw1[1] : wr0, h ? cw1[3] : wr1, (exps >> 24) & 0xffu, as4.w);
            }
        };

        const int kb0 = wave * 128;
        if (kb0 < kc) {
            r4d_u32x4 rw0, rw1;
            uint32_t exps = 0x7f7f7f7fu;
            load_w(kb0, rw0, rw1, exps);
            int kb = kb0;
            for (; kb + 512 < kc; kb += 512) {
                float4 as4;
                r4d_u32x4 ra0, ra1, ra2, ra3;
                load_a(kb, as4, ra0, ra1, ra2, ra3);
                sched_barrier();
                r4d_u32x4 nw0, nw1;
                uint32_t nexps = 0x7f7f7f7fu;
                load_w(kb + 512, nw0, nw1, nexps);
                compute_step(ra0, ra1, ra2, ra3, as4, rw0, rw1, exps);
                rw0 = nw0;
                rw1 = nw1;
                exps = nexps;
            }
            {
                float4 as4;
                r4d_u32x4 ra0, ra1, ra2, ra3;
                load_a(kb, as4, ra0, ra1, ra2, ra3);
                compute_step(ra0, ra1, ra2, ra3, as4, rw0, rw1, exps);
            }
        }

        if (r0 > lo) lds_barrier();
        if (cnt == 1) {
            if (wave > 0 && !h) red[wave - 1][0][c] = total[0];
            lds_barrier();
            if (wave == 0 && !h && col0 + c < m.N) {
                const float sum = total[0] + red[0][0][c] + red[1][0][c] + red[2][0][c];
                y[(long)r0 * m.yr + col0 + c] =
                    ((live_mask & 1u) && wvalid) ? f32_to_bf16(sum) : 0;
            }
        } else {
            if (wave > 0 && rowbase < cnt) {
#pragma unroll
                for (int row = 0; row < 8; ++row) {
                    const int r_loc = rowbase + row;
                    if (r_loc < cnt) red[wave - 1][r_loc][c] = total[row];
                }
            }
            lds_barrier();
            if (wave == 0 && rowbase < cnt && col0 + c < m.N) {
#pragma unroll
                for (int row = 0; row < 8; ++row) {
                    const int r_loc = rowbase + row;
                    if (r_loc < cnt) {
                        const float sum = total[row] + red[0][r_loc][c] + red[1][r_loc][c] +
                                          red[2][r_loc][c];
                        y[(long)(r0 + r_loc) * m.yr + col0 + c] =
                            (((live_mask >> r_loc) & 1u) && wvalid) ? f32_to_bf16(sum) : 0;
                    }
                }
            }
        }
    }
}
template <class CH = R4dUnchained>
__global__ __launch_bounds__(128) R4D_WAVES(12) void moe_mxfp4_small_kpar_kernel(
    const uint8_t* a, const float* as, const void* w0, const void* s0, const void* w1,
    const void* s1, const int* sorted, const int* offset, uint16_t* y, MxMeta m) {
    if (CH::on) r4d_chain_wait();
    moe_mxfp4_small_kpar_body(a, as, w0, s0, w1, s1, sorted, offset, y, m);
    if (CH::on) r4d_chain_done();
}

/* Lower wave cap for short latent MoE batches on gfx1201. Same arithmetic and LDS
 * reduction as small_kpar; dispatched only for the unchained launch. */
__global__ __launch_bounds__(128) R4D_WAVES(7) void moe_mxfp4_small_kpar_decode_kernel(
    const uint8_t* a, const float* as, const void* w0, const void* s0, const void* w1,
    const void* s1, const int* sorted, const int* offset, uint16_t* y, MxMeta m) {
    moe_mxfp4_small_kpar_body(a, as, w0, s0, w1, s1, sorted, offset, y, m);
}


/* The decode form of down at K = 2048 with 32-wide activation groups and about one row an expert: a
 * lane owns 64 of K, so a wave holds a whole weight row and needs neither LDS nor a barrier in its
 * loop, and up to four rows of an expert share one read of its weights. A wave takes a contiguous
 * run of column pairs, cut so that every wave gets the same cost, with two columns in flight; the
 * run's activations stay in registers.
 *
 * Weights meet the packed activations in v_dot4_f32_fp8_fp8 without a table: a code's magnitude
 * bits at bits 2..4 and its sign at bit 7 of a byte read as E4M3 are the value times 2^-6 (the
 * subnormals cover 0 and 0.5), and the 2^6 goes into the group's exponent. The products of a group
 * add up in K order of even, then odd columns; the groups add up across the lanes, so the last bits
 * differ from the row-group form's, as small_kpar's do. */
struct MxRunCol {
    r4d_u32x4 w0, w1;
    uint32_t e;
};
struct MxRunAt {
    int i, u;
};
__device__ __forceinline__ int mx_run_u(int v) { return __builtin_amdgcn_readfirstlane(v); }
__device__ __forceinline__ const uint8_t* mx_run_ptr(const uint8_t* p) {
    const uint64_t v = (uint64_t)p;
    return (const uint8_t*)(((uint64_t)(uint32_t)mx_run_u((int)(v >> 32)) << 32) |
                            (uint32_t)mx_run_u((int)v));
}
__device__ __forceinline__ int mx_run_load(const int* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
/* Eight packed codes to the bytes of the even and of the odd columns, times 2^-6. */
__device__ __forceinline__ void mx_run_codes(uint32_t v, uint32_t& even, uint32_t& odd) {
    even = ((v << 4 & 0x80808080u) | (v << 2 & 0x7f7f7f7fu)) & 0x9c9c9c9cu;
    odd = ((v & 0x80808080u) | (v >> 2 & 0x7f7f7f7fu)) & 0x9c9c9c9cu;
}
/* Where wave w of W starts: live expert i, column pair u of it. An expert of r rows costs
 * (kMxRunCost + r) a pair; the rows before it are its first row, so no running sum is needed. */
constexpr int kMxRunCost = 3;
__device__ __forceinline__ MxRunAt mx_run_cut(int w, int W, int live, int rows, int units,
                                              const int16_t* s_lo, const int16_t* s_hi) {
    if (w >= W) return { live, 0 };
    const int lane = threadIdx.x & 31, tot = (kMxRunCost * live + rows) * units,
              t = (tot / W) * w + (tot % W) * w / W;
    const int p = 16 * lane;
    const int base = 16 * (__builtin_popcount(__builtin_amdgcn_ballot_w32(
                               p < live && (kMxRunCost * p + s_lo[p < live ? p : 0]) * units <= t)) -
                           1);
    const int q = base + lane;
    const int i = mx_run_u(
        base +
        __builtin_popcount(__builtin_amdgcn_ballot_w32(
            lane < 16 && q < live && (kMxRunCost * q + s_lo[q < live ? q : 0]) * units <= t)) -
        1);
    const int lo = mx_run_u(s_lo[i]), hi = mx_run_u(s_hi[i]);
    return { i, mx_run_u((t - (kMxRunCost * i + lo) * units) / (kMxRunCost + hi - lo)) };
}
/* Lanes with bit X clear end with u + u[lane ^ X], the others with v + v[lane ^ X]. */
template <int X>
__device__ __forceinline__ float mx_run_merge(float u, float v) {
    const bool hi = (threadIdx.x & X) != 0;
    return (hi ? v : u) + r4d_xor_lane<X>(hi ? u : v);
}
template <int NR>
__device__ __forceinline__ void mx_run_rows(const uint8_t* a, const float* as, const uint8_t* wb,
                                            const uint8_t* sb, const int* sorted, int r0, int col0,
                                            int cols, int cls, uint16_t* y, const MxMeta& m) {
    const int lane = threadIdx.x & 31;
    auto fetch = [&](MxRunCol& b, int c) {
        c = min(c, cols - 1);
        const uint8_t* const p = wb + (long)c * m.wrow[cls] + (uint32_t)(lane * 32);
        b.w0 = mx_ldg16(p);
        b.w1 = mx_ldg16(p + 16);
        const uint8_t* const sp = sb + (long)c * m.srow[cls] + (uint32_t)(lane * 2);
        b.e = (uint16_t)sp[0] | ((uint16_t)sp[1] << 8);
    };
    MxRunCol b[2];
    fetch(b[0], 0);
    fetch(b[1], 1);
    r4d_u32x4 raw[NR][4];
    float sa[NR][2];
    int slot[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const uint8_t* const ap = a + (long)(r0 + r) * m.ar + (uint32_t)(lane * 64);
#pragma unroll
        for (int g = 0; g < 4; ++g) raw[r][g] = mx_ldg16(ap + 16 * g);
        const float* const asp = as + (long)(r0 + r) * m.asr + (uint32_t)(lane * 2);
        sa[r][0] = asp[0];
        sa[r][1] = asp[1];
        slot[r] = mx_run_load(&sorted[r0 + r]);
    }
    uint32_t ar[NR][16];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const bool live = slot[r] >= 0; /* a dropped slot's row is zero */
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const uint32_t lo = raw[r][q >> 1][2 * (q & 1)], hi = raw[r][q >> 1][2 * (q & 1) + 1];
            ar[r][2 * q] = live ? __builtin_amdgcn_perm(hi, lo, 0x06040200u) : 0u;
            ar[r][2 * q + 1] = live ? __builtin_amdgcn_perm(hi, lo, 0x07050301u) : 0u;
        }
        if (!live) sa[r][0] = sa[r][1] = 0.0f;
    }
    for (int c = 0; c < cols; c += 2) {
        float acc[2][4] = {};
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            uint32_t w[16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                mx_run_codes(b[q].w0[i], w[2 * i], w[2 * i + 1]);
                mx_run_codes(b[q].w1[i], w[8 + 2 * i], w[8 + 2 * i + 1]);
            }
            const int e0 = b[q].e & 0xff, e1 = b[q].e >> 8;
            const bool nan = max(e0, e1) == 255; /* E8M0 code 255 */
#pragma unroll
            for (int r = 0; r < NR; ++r) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float g = 0.0f;
#pragma unroll
                    for (int k = 0; k < 8; ++k)
                        g = __builtin_amdgcn_dot4_f32_fp8_fp8(w[8 * h + k], ar[r][8 * h + k], g);
                    acc[q][r] = fmaf(__builtin_amdgcn_ldexpf(g, (h ? e1 : e0) - 127 + 6), sa[r][h],
                                     acc[q][r]);
                }
                if (nan && slot[r] >= 0) acc[q][r] = __uint_as_float(0x7fc00000u);
            }
            fetch(b[q], c + q + 2);
        }
        /* Two columns and up to four rows summed over the wave at once: a lane keeps one of the
         * 2 NR sums. */
        float v[4], z;
#pragma unroll
        for (int r = 0; r < 4; ++r) v[r] = r < NR ? mx_run_merge<1>(acc[0][r], acc[1][r]) : 0.0f;
        if constexpr (NR == 1)
            z = r4d_dpp_xor_add<0x164>(r4d_dpp_xor_add<0x162>(v[0]));
        else if constexpr (NR == 2)
            z = r4d_dpp_xor_add<0x164>(mx_run_merge<2>(v[0], v[1]));
        else
            z = mx_run_merge<4>(mx_run_merge<2>(v[0], v[1]), mx_run_merge<2>(v[2], v[3]));
        z = r4d_dpp_xor_add<0x168>(z);
        z += swap16_fi(z);
        const int row = (lane >> 1) & 3;
        const uint16_t out = f32_to_bf16(z);
        if (lane < 2 * NR) y[(long)(r0 + row) * m.yr + col0 + c + (lane & 1)] = out;
    }
}
template <class CH = R4dUnchained>
__global__ __launch_bounds__(256) R4D_WAVES(8) void moe_mxfp4_run_kernel(
    const uint8_t* a, const float* as, const void* w0, const void* s0, const void* w1,
    const void* s1, const int* sorted, const int* offset, uint16_t* y, MxMeta m) {
    if (CH::on) r4d_chain_wait();
    __shared__ int16_t s_exp[512], s_lo[512], s_hi[512];
    __shared__ uint16_t s_cnt[16];
    const int tid = threadIdx.x, lane = tid & 31, wing = tid >> 5;
    /* The live experts, 256 a half: both halves' offsets in flight, one prefix over 16 counts. */
    int lo[2], hi[2], at[2] = { 0, 0 }, live = 0;
    uint32_t mask[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int e = tid + 256 * k;
        lo[k] = hi[k] = 0;
        if (e < m.experts) {
            lo[k] = mx_run_load(&offset[e]);
            hi[k] = mx_run_load(&offset[e + 1]);
        }
    }
    const int off0 = mx_run_u(mx_run_load(&offset[0])),
              end = mx_run_u(mx_run_load(&offset[m.experts]));
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        mask[k] = __builtin_amdgcn_ballot_w32(hi[k] > lo[k]);
        if (lane == 0) s_cnt[8 * k + wing] = (uint16_t)__builtin_popcount(mask[k]);
    }
    lds_barrier();
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i == wing) at[0] = live;
        if (i == wing + 8) at[1] = live;
        live += s_cnt[i];
    }
#pragma unroll
    for (int k = 0; k < 2; ++k)
        if (hi[k] > lo[k]) {
            const int d = at[k] + __builtin_popcount(mask[k] & ((1u << lane) - 1u));
            s_exp[d] = (int16_t)(tid + 256 * k);
            s_lo[d] = (int16_t)(lo[k] - off0);
            s_hi[d] = (int16_t)(hi[k] - off0);
        }
    lds_barrier();
    live = mx_run_u(live);
    const int wave = mx_run_u(blockIdx.x * 8 + wing), waves = gridDim.x * 8;
    if (!m.no_zero_tail) /* the dropped rows past the last expert's */
        for (long i = (long)wave * 32 + lane; i < (long)(m.T - end) * m.N; i += waves * 32)
            y[(long)(end + i / m.N) * m.yr + i % m.N] = 0;
    if (live) {
        const int units = m.N / 2;
        const MxRunAt from = mx_run_cut(wave, waves, live, end - off0, units, s_lo, s_hi),
                      to = mx_run_cut(wave + 1, waves, live, end - off0, units, s_lo, s_hi);
        int u0 = from.u;
        for (int i = from.i; i < to.i || (i == to.i && u0 < to.u); ++i, u0 = 0) {
            const int u1 = i == to.i ? to.u : units, e = mx_run_u(s_exp[i]), cls = e & 1,
                      r1 = off0 + mx_run_u(s_hi[i]), col0 = 2 * u0, cols = 2 * (u1 - u0);
            const uint8_t* const wb =
                mx_run_ptr(entry(cls ? w1 : w0, m.wstep[cls], e / 2)) + (long)col0 * m.wrow[cls];
            const uint8_t* const sb =
                mx_run_ptr(entry(cls ? s1 : s0, m.sstep[cls], e / 2)) + (long)col0 * m.srow[cls];
            for (int r = off0 + mx_run_u(s_lo[i]); r < r1; r += 4) {
#define MX_RUN(NR) mx_run_rows<NR>(a, as, wb, sb, sorted, r, col0, cols, cls, y, m)
                const int nr = min(4, r1 - r);
                if (nr == 1) MX_RUN(1);
                else if (nr == 2) MX_RUN(2);
                else if (nr == 3) MX_RUN(3);
                else MX_RUN(4);
#undef MX_RUN
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

int table(const RadTensor* t, uint32_t dtype, int bits, long experts, long n, long k, long* step,
          int* row) {
    if (!t || !t->data || t->rank != 3 || t->dtype != dtype || t->shape[0] < experts ||
        t->shape[1] != n || t->shape[2] != k || t->stride[2] != 1 || t->stride[1] < k ||
        (t->stride[1] * bits) % 8 || t->stride[1] * bits / 8 > INT_MAX)
        return RAD_E_SHAPE;
    if (t->stride[0] && (t->stride[0] < n * t->stride[1] || (t->stride[0] * bits) % 8))
        return RAD_E_STRIDE;
    *step = t->stride[0] * bits / 8;
    *row = (int)(t->stride[1] * bits / 8);
    return RAD_OK;
}
int body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return RAD_E_INVAL;
    const auto *aq = rad_arg_in(a, 0), *as = rad_arg_in(a, 1), *sorted = rad_arg_in(a, 4),
               *off = rad_arg_in(a, 5);
    const auto* y = rad_arg_in(a, 8);
    if (!aq || !as || !sorted || !off || !y) return RAD_E_INVAL;
    MxMeta m{};
    const long n0 = r4d_geti_or(a, "N", 0), k0 = r4d_geti_or(a, "K", 0);
    const long nn[2] = { n0, r4d_geti_or(a, "N_odd", n0) },
               kk[2] = { k0, r4d_geti_or(a, "K_odd", k0) };
    const long ne = r4d_geti_or(a, "n_expert", 0), top = r4d_geti_or(a, "top_k", 0),
               parts = r4d_geti_or(a, "parts", 1);
    if (ne < 2 || ne > 512 || top < 1 || top > 32 || parts < 1 || parts > INT_MAX ||
        r4d_geti_or(a, "group", 0) != 128)
        return RAD_E_SHAPE;
    const long ag = r4d_geti_or(a, "a_group", 128);
    if (ag != 128 && ag != 32) return RAD_E_SHAPE;
    m.ag32 = ag == 32 ? 1 : 0;
    const RadTensor* w[2] = { rad_arg_in(a, 2), rad_arg_in(a, 6) };
    const RadTensor* s[2] = { rad_arg_in(a, 3), rad_arg_in(a, 7) };
    for (int q = 0; q < 2; ++q) {
        if (nn[q] < 1 || nn[q] > INT_MAX - 16 || kk[q] < 128 || kk[q] > INT_MAX || kk[q] % 128 ||
            nn[q] % parts)
            return RAD_E_SHAPE;
        m.n[q] = (int)nn[q];
        m.k[q] = (int)kk[q];
        int rc =
            table(w[q], RAD_FP4E2M1, 4, (ne + 1 - q) / 2, nn[q], kk[q], &m.wstep[q], &m.wrow[q]);
        if (rc < 0) return rc;
        const uint32_t dt = s[q] ? s[q]->dtype : 0;
        if (dt != RAD_U8 && dt != RAD_E8M0) return RAD_E_DTYPE;
        rc = table(s[q], dt, 8, (ne + 1 - q) / 2, nn[q], kk[q] / 32, &m.sstep[q], &m.srow[q]);
        if (rc < 0) return rc;
    }
    m.N = (int)std::max(nn[0], nn[1]);
    m.K = (int)std::max(kk[0], kk[1]);
    if (aq->dtype != RAD_F8E4M3 || as->dtype != RAD_F32 || y->dtype != RAD_BF16 ||
        sorted->dtype != RAD_I32 || off->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (aq->rank != 2 || aq->shape[0] > INT_MAX || aq->shape[1] < m.K || aq->stride[1] != 1 ||
        aq->stride[0] < m.K || as->rank != 2 || as->shape[0] != aq->shape[0] ||
        as->shape[1] < m.K / ag || as->stride[1] != 1 || as->stride[0] < m.K / ag ||
        y->rank != 2 || y->shape[0] < 1 || y->shape[0] > INT_MAX || y->shape[1] < m.N ||
        y->stride[1] != 1 || y->stride[0] < m.N || sorted->rank != 1 || sorted->stride[0] != 1 ||
        sorted->shape[0] < y->shape[0] || off->rank != 1 || off->stride[0] != 1 ||
        off->shape[0] < ne + 1)
        return RAD_E_SHAPE;
    const char* ord = r4d_gets(a, "a_order");
    if (!ord || (std::strcmp(ord, "token") && std::strcmp(ord, "sorted"))) return RAD_E_INVAL;
    m.sorted_a = !std::strcmp(ord, "sorted");
    m.T = (int)y->shape[0];
    m.Arows = (int)aq->shape[0];
    if (m.T % top || m.Arows < (m.sorted_a ? m.T : m.T / top)) return RAD_E_SHAPE;
    m.experts = (int)ne;
    m.topk = (int)top;
    m.parts = (int)parts;
    m.ar = aq->stride[0];
    m.asr = as->stride[0];
    m.yr = y->stride[0];
    m.out16 = (reinterpret_cast<uintptr_t>(y->data) & 15) == 0 && m.yr % 8 == 0;
    m.as16 = (reinterpret_cast<uintptr_t>(as->data) & 15) == 0 && m.asr % 4 == 0;
    m.no_zero_tail = r4d_geti_or(a, "no_zero_tail", 0) != 0 ? 1 : 0;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    /* Decode steps of one or two token rows use a compact live-expert grid on the expert-major
     * form and allow chaining when the grid fits the AQL unbarred occupancy budget (chain_room).
     * Larger verify steps stay plain so chaining overhead does not regress multi-token runs. */
    const bool decode = m.T / m.topk <= 2;
    const bool compact = decode && m.experts < 5 * 128;
    const bool decode_chain = decode && chain;
    const long tail_row = m.no_zero_tail ? 0 : 1;
    // Validated GLM projections at TP4 and TP8: retain the small/decode path and other models.
    const bool glm_prefill = !m.ag32 && ne == 288 && top == 8 && nn[0] == nn[1] && kk[0] == kk[1] &&
                             ((parts == 2 && (nn[0] == 1024 || nn[0] == 512) && kk[0] == 4096) ||
                              (parts == 1 && nn[0] == 4096 && (kk[0] == 512 || kk[0] == 256)));
    const bool tp8 = glm_prefill && (nn[0] == 512 || kk[0] == 256);
    /* The P64 form from a routed-row bound per projection, ahead of the expert-major band (its
     * down bound overlaps it): gate_up from 769 rows, where the prefill forms begin, down from
     * 20 rows an expert at GLM's 288. At GLM's TP8 slices only, the measured ones; a grid P64
     * cannot address takes the forms below. The tile follows the rows an expert, measured at the
     * TP8 slices (perfmx, cold): down BM32 BN64 K128 over four column tiles up to 3072 tokens
     * (2048: 647 against 831 us), above BM64 BN128 K128 x4 with the LDS output (4096: 1101
     * against 1607); gate_up BM32 BN64 K256 up to 1536 tokens (768: 563 against 660), BM64 BN64
     * K256 up to 3072 (2048: 941 against 995), above BM64 BN128 K128 with the LDS output (4096:
     * 1715 against 1915). */
    const bool resident = m.K <= 256, wide = m.T >= 24576;
    const long bm = wide || (!resident && m.T >= 12288) ? 64 : 32;
    if (tp8 && m.T >= (m.sorted_a ? 5760 : 769) && (m.T + bm - 1) / bm + m.experts <= 65535) {
        m.stage_out = wide;
        const long jobs = (m.T + bm - 1) / bm + m.experts;
#define MX_P64(BM, BN, SK, CT, R)                                                                  \
    R4D_EMIT(stream, (moe_mxfp4_p64_kernel<BM, BN, SK, CT, R, false, 1, R4dUnchained>),            \
             dim3(((long)m.N + BN * CT - 1) / (BN * CT), jobs), dim3(256), 0,                      \
             (const uint8_t*)aq->data, (const float*)as->data, w[0]->data, s[0]->data,             \
             w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,              \
             (uint16_t*)y->data, m)
        if (resident) return wide ? MX_P64(64, 128, 128, 4, true) : MX_P64(32, 64, 128, 4, true);
        if (wide) return MX_P64(64, 128, 128, 1, false);
        return bm == 64 ? MX_P64(64, 64, 256, 1, false) : MX_P64(32, 64, 256, 1, false);
#undef MX_P64
    }
    /* The small-M form at GLM's TP8 slices, ahead of the expert-major band: gate_up up to 384
     * routed rows, down up to 32, where it stops gaining (at 5 to 8 tokens it reads 3 to 5 %
     * slower than the staged form). At those slices on gfx1201 (perfmx, cold) it is 6 to 16 %
     * faster than the expert-major form for gate_up from 1 to 48 tokens, and 4 to 23 % for down
     * from 1 to 4. */
    if (tp8 && m.T <= (m.K <= 256 ? 32 : 384)) {
        const long rows = std::min<long>(m.experts, m.T) + tail_row;
#define MX_SMALL(SK, CT)                                                                           \
    [&]() {                                                                                        \
        const long gx = ((long)m.N + 64 * (CT) - 1) / (64 * (CT));                                 \
        return (decode_chain && gx * rows <= 96)                                                   \
                   ? R4D_EMIT(stream, (moe_mxfp4_small_kernel<SK, CT, false, r4dchain>),           \
                              dim3(gx, rows), dim3(128), 0, (const uint8_t*)aq->data,              \
                              (const float*)as->data, w[0]->data, s[0]->data, w[1]->data,          \
                              s[1]->data, (const int*)sorted->data, (const int*)off->data,         \
                              (uint16_t*)y->data, m)                                               \
                   : R4D_EMIT(stream, (moe_mxfp4_small_kernel<SK, CT, false, R4dUnchained>),       \
                              dim3(gx, rows), dim3(128), 0, (const uint8_t*)aq->data,              \
                              (const float*)as->data, w[0]->data, s[0]->data, w[1]->data,          \
                              s[1]->data, (const int*)sorted->data, (const int*)off->data,         \
                              (uint16_t*)y->data, m);                                              \
    }()
        return m.K <= 256 ? MX_SMALL(256, 4) : MX_SMALL(512, 1);
#undef MX_SMALL
    }
    /* Per-32 activation scale MXFP4 fast paths (ag32=1, uniform expert geometry):
     * - Prefill (m.T >= max(512, 4*experts)): unchained P64 with BM/BN/StageK scaled by average
     *   rows per expert (m.T / experts) so weight reads amortize over tall expert runs (BM=128
     *   with TR=2 at >=64 rows/expert) while sparser prefill chunks retain high CU occupancy;
     *   short-K, wide-N projections (K <= 1024, N >= 2048) walk CT=2 column tiles per block so
     *   Tile 1's first K-stage prefetch overlaps Tile 0's final compute and epilogue.
     * - Decode/verify: narrow-N, long-K projections (N <= 1024, K >= 2048) use the register-direct
     *   K-parallel kernel (4 K-waves over BN=16); wide-N projections use ballot-compacted
     *   small_kernel (ColTiles=2 for fused relu2_fp8) so all 4 waves share one
     *   LDS-staged A tile. Chained only within chain_room (<= 96 4-wave blocks). */
    const bool ag32_fast = m.ag32 && nn[0] == nn[1] && kk[0] == kk[1];
    const long p64_min_T = std::max<long>(512, 4L * m.experts);
    if (ag32_fast && m.T >= p64_min_T) {
        const long rows_per_exp = m.T / std::max(1, m.experts);
        const long p64_bm = rows_per_exp >= 64 ? 128
                          : rows_per_exp >= 24 ? 64
                          : rows_per_exp >= 8  ? 32
                                               : 16;
        const long jobs = (m.T + p64_bm - 1) / p64_bm + m.experts;
        if (jobs <= 65535) {
            m.stage_out = 1;
            const bool short_k_wide_n =
                m.K <= 1024 && m.N >= 2048 && (jobs * ((long)m.N / 256) >= 512);
#define MX_P64_AG32(BM, BN, SK, CT, TR)                                                            \
    [&]() {                                                                                        \
        const long gx = ((long)m.N + (BN) * (CT) - 1) / ((BN) * (CT));                             \
        const long cj = (long)r4d_cliff_rows((uint32_t)jobs, (uint32_t)gx, 8u);                    \
        const long lj = cj <= 65535 ? cj : jobs;                                                   \
        return R4D_EMIT(                                                                           \
            stream, (moe_mxfp4_p64_kernel<BM, BN, SK, CT, false, true, TR, R4dUnchained>),         \
            dim3(gx, lj), dim3(256), 0, (const uint8_t*)aq->data, (const float*)as->data,          \
            w[0]->data, s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,              \
            (const int*)off->data, (uint16_t*)y->data, m);                                         \
    }()
            if (p64_bm == 16) return MX_P64_AG32(16, 128, 256, 1, 1);
            if (p64_bm == 32)
                return m.N <= 1024    ? MX_P64_AG32(32, 64, 256, 1, 1)
                     : short_k_wide_n ? MX_P64_AG32(32, 128, 128, 2, 1)
                                      : MX_P64_AG32(32, 128, 128, 1, 1);
            if (p64_bm == 64)
                return short_k_wide_n ? MX_P64_AG32(64, 128, 128, 2, 1)
                                      : MX_P64_AG32(64, 128, 128, 1, 1);
            return m.N >= 512 ? MX_P64_AG32(128, 128, 128, 1, 2)
                              : MX_P64_AG32(128, 64, 128, 1, 2);
#undef MX_P64_AG32
        }
    }
    if (ag32_fast && m.T < p64_min_T && kk[0] % 128 == 0) {
        const long rows = std::min<long>(m.experts, m.T) + tail_row;
        /* About one row an expert (a decode or verify step) at K = 2048: the run form. */
        if (kk[0] == 2048 && m.N <= 1024 && m.N % 2 == 0 && m.sorted_a && m.parts == 1 &&
            m.experts <= 512 && m.T <= m.experts && m.T <= INT16_MAX)
            return decode_chain
                       ? R4D_EMIT(stream, (moe_mxfp4_run_kernel<r4dchain>), dim3(48), dim3(256), 0,
                                  (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                                  s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                                  (const int*)off->data, (uint16_t*)y->data, m)
                       : R4D_EMIT(stream, (moe_mxfp4_run_kernel<R4dUnchained>), dim3(96), dim3(256),
                                  0, (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                                  s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                                  (const int*)off->data, (uint16_t*)y->data, m);
        if (m.N <= 1024 && kk[0] >= 2048 && kk[0] % 256 == 0) {
            const long gx = ((long)m.N + 15) / 16;
            const long lrows = (long)r4d_cliff_rows((uint32_t)rows, (uint32_t)gx, 4u);
            if (m.K == 4096 && m.N == 768 && m.experts == 256 && m.topk == 10 &&
                m.sorted_a && m.parts == 1 && m.T <= 50 && gx * lrows > 96)
                return R4D_EMIT(stream, moe_mxfp4_small_kpar_decode_kernel,
                                dim3(gx, lrows), dim3(128), 0, (const uint8_t*)aq->data,
                                (const float*)as->data, w[0]->data, s[0]->data, w[1]->data,
                                s[1]->data, (const int*)sorted->data, (const int*)off->data,
                                (uint16_t*)y->data, m);
            return (decode_chain && gx * lrows <= 96)
                       ? R4D_EMIT(stream, (moe_mxfp4_small_kpar_kernel<r4dchain>),
                                  dim3(gx, lrows), dim3(128), 0, (const uint8_t*)aq->data,
                                  (const float*)as->data, w[0]->data, s[0]->data, w[1]->data,
                                  s[1]->data, (const int*)sorted->data, (const int*)off->data,
                                  (uint16_t*)y->data, m)
                       : R4D_EMIT(stream, (moe_mxfp4_small_kpar_kernel<R4dUnchained>),
                                  dim3(gx, lrows), dim3(128), 0, (const uint8_t*)aq->data,
                                  (const float*)as->data, w[0]->data, s[0]->data, w[1]->data,
                                  s[1]->data, (const int*)sorted->data, (const int*)off->data,
                                  (uint16_t*)y->data, m);
        }
#define MX_SMALL_AG32(SK, CT)                                                                      \
    [&]() {                                                                                        \
        const long gx = ((long)m.N + 64 * (CT) - 1) / (64 * (CT));                                 \
        const long lrows = (long)r4d_cliff_rows((uint32_t)rows, (uint32_t)gx, 4u);                 \
        return (decode_chain && gx * lrows <= 96)                                                  \
                   ? R4D_EMIT(stream, (moe_mxfp4_small_kernel<SK, CT, true, r4dchain>),            \
                              dim3(gx, lrows), dim3(128), 0, (const uint8_t*)aq->data,             \
                              (const float*)as->data, w[0]->data, s[0]->data, w[1]->data,          \
                              s[1]->data, (const int*)sorted->data, (const int*)off->data,         \
                              (uint16_t*)y->data, m)                                               \
                   : R4D_EMIT(stream, (moe_mxfp4_small_kernel<SK, CT, true, R4dUnchained>),        \
                              dim3(gx, lrows), dim3(128), 0, (const uint8_t*)aq->data,             \
                              (const float*)as->data, w[0]->data, s[0]->data, w[1]->data,          \
                              s[1]->data, (const int*)sorted->data, (const int*)off->data,         \
                              (uint16_t*)y->data, m);                                              \
    }()
        if (kk[0] % 256 != 0) return MX_SMALL_AG32(128, 2);
        if (kk[0] <= 512) return MX_SMALL_AG32(256, 2);
        if (m.N <= 1024) return MX_SMALL_AG32(256, 1);
        if (kk[0] % 512 == 0) {
            if (m.T > 32 && m.N > 1024) return MX_SMALL_AG32(512, 2);
            return MX_SMALL_AG32(512, 1);
        }
        return MX_SMALL_AG32(256, 2);
#undef MX_SMALL_AG32
    }
    /* The expert-major form up to a routed-row bound per projection (token rows: gate_up, sorted
     * rows: down), measured at GLM's TP8 slices: gate_up up to 768 rows, where the prefill form
     * overtakes it, down up to 6143 rows (at 8192 the pipelined prefill form reads the slice
     * 2.2 times less often and wins by a quarter). Other shapes keep the decode band. A K of 256
     * takes 128 stages over four column tiles, a longer K the 256 stage over one. */
    if (m.T <= (tp8 ? (m.sorted_a ? 6143 : 768) : 511)) {
        const long erows = compact ? std::min<long>(m.experts, m.T) + tail_row
                                   : (long)m.experts + tail_row;
#define MX_EXPERTS(SK, CT, AG)                                                                     \
    [&]() {                                                                                        \
        const long gx = ((long)m.N + 64 * (CT) - 1) / (64 * (CT));                                 \
        if (compact) {                                                                             \
            return (decode_chain && gx * erows <= 96)                                              \
                       ? R4D_EMIT(stream, (moe_mxfp4_expert_kernel<SK, CT, AG, true, r4dchain>),   \
                                  dim3(gx, erows), dim3(128), 0, (const uint8_t*)aq->data,         \
                                  (const float*)as->data, w[0]->data, s[0]->data, w[1]->data,      \
                                  s[1]->data, (const int*)sorted->data, (const int*)off->data,     \
                                  (uint16_t*)y->data, m)                                           \
                       : R4D_EMIT(stream,                                                          \
                                  (moe_mxfp4_expert_kernel<SK, CT, AG, true, R4dUnchained>),       \
                                  dim3(gx, erows), dim3(128), 0, (const uint8_t*)aq->data,         \
                                  (const float*)as->data, w[0]->data, s[0]->data, w[1]->data,      \
                                  s[1]->data, (const int*)sorted->data, (const int*)off->data,     \
                                  (uint16_t*)y->data, m);                                          \
        }                                                                                          \
        return (decode_chain && gx * erows <= 96)                                                  \
                   ? R4D_EMIT(stream, (moe_mxfp4_expert_kernel<SK, CT, AG, false, r4dchain>),      \
                              dim3(gx, erows), dim3(128), 0, (const uint8_t*)aq->data,             \
                              (const float*)as->data, w[0]->data, s[0]->data, w[1]->data,          \
                              s[1]->data, (const int*)sorted->data, (const int*)off->data,         \
                              (uint16_t*)y->data, m)                                               \
                   : R4D_EMIT(stream, (moe_mxfp4_expert_kernel<SK, CT, AG, false, R4dUnchained>),  \
                              dim3(gx, erows), dim3(128), 0, (const uint8_t*)aq->data,             \
                              (const float*)as->data, w[0]->data, s[0]->data, w[1]->data,          \
                              s[1]->data, (const int*)sorted->data, (const int*)off->data,         \
                              (uint16_t*)y->data, m);                                              \
    }()
        if (m.K <= 256) return m.ag32 ? MX_EXPERTS(128, 4, true) : MX_EXPERTS(128, 4, false);
        return m.ag32 ? MX_EXPERTS(256, 1, true) : MX_EXPERTS(256, 1, false);
#undef MX_EXPERTS
    }
    /* From 512 routed rows (past the expert-major band) the pipelined 32x64 prefill form at every
     * 128-wide activation scale and at ERNIE's uniform ag32=1 shapes; elsewhere the 16-row group
     * form. */
    const bool pipe = (!m.ag32 || ag32_fast) && m.T >= 512;
    const int jobs = pipe ? (m.T + 31) / 32 + m.experts : (m.T + 15) / 16;
    if (pipe && jobs <= 65535) {
        const long gx = ((long)m.N + 63) / 64;
        const bool ch = chain && gx * jobs <= 48;
#define MX_PRE(AG, CH)                                                                             \
    R4D_EMIT(stream, (moe_mxfp4_prefill_kernel<AG, CH>), dim3(gx, jobs),                           \
             dim3(256), 0, (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,           \
             s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,  \
             (uint16_t*)y->data, m)
        if (ag32_fast) return ch ? MX_PRE(true, r4dchain) : MX_PRE(true, R4dUnchained);
        return ch ? MX_PRE(false, r4dchain) : MX_PRE(false, R4dUnchained);
#undef MX_PRE
    }
    const int fallback_jobs = (m.T + 15) / 16;
    if (fallback_jobs > 65535) return RAD_E_SHAPE;
    const long fb_gx = ((long)m.N + 15) / 16;
    const bool fb_ch = chain && fb_gx * fallback_jobs <= 128;
#define MX_FB(CH)                                                                                  \
    R4D_EMIT(stream, (moe_mxfp4_fp8_kernel<CH>), dim3(fb_gx, fallback_jobs),                       \
             dim3(32), 0, (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,            \
             s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,  \
             (uint16_t*)y->data, m)
    return fb_ch ? MX_FB(r4dchain) : MX_FB(R4dUnchained);
#undef MX_FB
}

int body_relu2_fp8(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 10) return RAD_E_INVAL;
    const auto *aq = rad_arg_in(a, 0), *as = rad_arg_in(a, 1), *sorted = rad_arg_in(a, 4),
               *off = rad_arg_in(a, 5);
    const auto *q = rad_arg_in(a, 8), *qs = rad_arg_in(a, 9);
    if (!aq || !as || !sorted || !off || !q || !qs) return RAD_E_INVAL;
    MxMeta m{};
    const long n0 = r4d_geti_or(a, "N", 0), k0 = r4d_geti_or(a, "K", 0);
    const long nn[2] = { n0, r4d_geti_or(a, "N_odd", n0) },
               kk[2] = { k0, r4d_geti_or(a, "K_odd", k0) };
    const long ne = r4d_geti_or(a, "n_expert", 0), top = r4d_geti_or(a, "top_k", 0),
               parts = r4d_geti_or(a, "parts", 1);
    if (ne < 2 || ne > 512 || top < 1 || top > 32 || parts != 1 ||
        r4d_geti_or(a, "group", 0) != 128)
        return RAD_E_SHAPE;
    const long ag = r4d_geti_or(a, "a_group", 128);
    if (ag != 128 && ag != 32) return RAD_E_SHAPE;
    const long og = r4d_geti_or(a, "out_group", 32);
    if (og != 32) return RAD_E_SHAPE;
    const double limit = r4d_getf(a, "limit", 0.0);
    if (!std::isfinite(limit) || !(limit > 0.0)) return RAD_E_SHAPE;
    m.limit = (float)limit;
    int ex = 0;
    m.inv_limit = std::frexp(m.limit, &ex) == 0.5f && ex > -125 && ex < 126
                      ? std::ldexp(1.0f, 1 - ex)
                      : 0.0f;
    m.relu2_round = r4d_geti_or(a, "round", 1) != 0 ? 1 : 0;
    m.ue8m0 = r4d_geti_or(a, "ue8m0", 1) != 0 ? 1 : 0;
    m.ag32 = ag == 32 ? 1 : 0;
    const RadTensor* w[2] = { rad_arg_in(a, 2), rad_arg_in(a, 6) };
    const RadTensor* s[2] = { rad_arg_in(a, 3), rad_arg_in(a, 7) };
    for (int qi = 0; qi < 2; ++qi) {
        if (nn[qi] < 1 || nn[qi] > INT_MAX - 16 || kk[qi] < 128 || kk[qi] > INT_MAX ||
            kk[qi] % 128)
            return RAD_E_SHAPE;
        m.n[qi] = (int)nn[qi];
        m.k[qi] = (int)kk[qi];
        int rc = table(w[qi], RAD_FP4E2M1, 4, (ne + 1 - qi) / 2, nn[qi], kk[qi], &m.wstep[qi],
                       &m.wrow[qi]);
        if (rc < 0) return rc;
        const uint32_t dt = s[qi] ? s[qi]->dtype : 0;
        if (dt != RAD_U8 && dt != RAD_E8M0) return RAD_E_DTYPE;
        rc = table(s[qi], dt, 8, (ne + 1 - qi) / 2, nn[qi], kk[qi] / 32, &m.sstep[qi],
                   &m.srow[qi]);
        if (rc < 0) return rc;
    }
    m.N = (int)std::max(nn[0], nn[1]);
    m.K = (int)std::max(kk[0], kk[1]);
    if (m.N % 32) return RAD_E_SHAPE;
    if (aq->dtype != RAD_F8E4M3 || as->dtype != RAD_F32 || q->dtype != RAD_F8E4M3 ||
        qs->dtype != RAD_F32 || sorted->dtype != RAD_I32 || off->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (aq->rank != 2 || aq->shape[0] > INT_MAX || aq->shape[1] < m.K || aq->stride[1] != 1 ||
        aq->stride[0] < m.K || as->rank != 2 || as->shape[0] != aq->shape[0] ||
        as->shape[1] < m.K / ag || as->stride[1] != 1 || as->stride[0] < m.K / ag ||
        q->rank != 2 || q->shape[0] < 1 || q->shape[0] > INT_MAX || q->shape[1] < m.N ||
        q->stride[1] != 1 || q->stride[0] < m.N || qs->rank != 2 || qs->shape[0] != q->shape[0] ||
        qs->shape[1] < m.N / 32 || qs->stride[1] != 1 || qs->stride[0] < m.N / 32 ||
        sorted->rank != 1 || sorted->stride[0] != 1 || sorted->shape[0] < q->shape[0] ||
        off->rank != 1 || off->stride[0] != 1 || off->shape[0] < ne + 1)
        return RAD_E_SHAPE;
    const char* ord = r4d_gets(a, "a_order");
    if (!ord || (std::strcmp(ord, "token") && std::strcmp(ord, "sorted"))) return RAD_E_INVAL;
    m.sorted_a = !std::strcmp(ord, "sorted");
    m.T = (int)q->shape[0];
    m.Arows = (int)aq->shape[0];
    if (m.T % top || m.Arows < (m.sorted_a ? m.T : m.T / top)) return RAD_E_SHAPE;
    m.experts = (int)ne;
    m.topk = (int)top;
    m.parts = 1;
    m.ar = aq->stride[0];
    m.asr = as->stride[0];
    m.yr = q->stride[0];
    m.qsr = qs->stride[0];
    m.out16 = (reinterpret_cast<uintptr_t>(q->data) & 7u) == 0 && (m.yr & 7) == 0;
    m.as16 = (reinterpret_cast<uintptr_t>(as->data) & 15u) == 0 && (m.asr & 3) == 0;
    m.no_zero_tail = r4d_geti_or(a, "no_zero_tail", 0) != 0 ? 1 : 0;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    const bool decode = m.T / m.topk <= 2;
    const bool compact = decode && m.experts < 5 * 128;
    const bool decode_chain = decode && chain;
    const long tail_row = m.no_zero_tail ? 0 : 1;

    const bool ag32_fast = m.ag32 && nn[0] == nn[1] && kk[0] == kk[1];
    const long p64_min_T = std::max<long>(512, 4L * m.experts);
    if (ag32_fast && m.T >= p64_min_T) {
        const long rows_per_exp = m.T / std::max(1, m.experts);
        const long p64_bm = rows_per_exp >= 64 ? 128
                          : rows_per_exp >= 24 ? 64
                          : rows_per_exp >= 8  ? 32
                                               : 16;
        const long jobs = (m.T + p64_bm - 1) / p64_bm + m.experts;
        if (jobs <= 65535) {
            m.stage_out = 1;
            const bool short_k_wide_n =
                m.K <= 1024 && m.N >= 2048 && (jobs * ((long)m.N / 256) >= 512);
#define MX_P64_AG32_R2(BM, BN, SK, CT, TR)                                                         \
    [&]() {                                                                                        \
        const long gx = ((long)m.N + (BN) * (CT) - 1) / ((BN) * (CT));                             \
        const long cj = (long)r4d_cliff_rows((uint32_t)jobs, (uint32_t)gx, 8u);                    \
        const long lj = cj <= 65535 ? cj : jobs;                                                   \
        return R4D_EMIT(                                                                           \
            stream,                                                                                \
            (moe_mxfp4_p64_relu2_fp8_kernel<BM, BN, SK, CT, false, true, TR, R4dUnchained>),       \
            dim3(gx, lj), dim3(256), 0, (const uint8_t*)aq->data, (const float*)as->data,          \
            w[0]->data, s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,              \
            (const int*)off->data, (uint8_t*)q->data, (float*)qs->data, m);                        \
    }()
            if (p64_bm == 16) return MX_P64_AG32_R2(16, 128, 256, 1, 1);
            if (p64_bm == 32)
                return m.N <= 1024    ? MX_P64_AG32_R2(32, 64, 256, 1, 1)
                     : short_k_wide_n ? MX_P64_AG32_R2(32, 128, 128, 2, 1)
                                      : MX_P64_AG32_R2(32, 128, 128, 1, 1);
            if (p64_bm == 64)
                return short_k_wide_n ? MX_P64_AG32_R2(64, 128, 128, 2, 1)
                                      : MX_P64_AG32_R2(64, 128, 128, 1, 1);
            return m.N >= 512 ? MX_P64_AG32_R2(128, 128, 128, 1, 2)
                              : MX_P64_AG32_R2(128, 64, 128, 1, 2);
#undef MX_P64_AG32_R2
        }
    }
    if (ag32_fast && m.T < p64_min_T && kk[0] % 256 == 0) {
        const long rows = std::min<long>(m.experts, m.T) + tail_row;
#define MX_SMALL_AG32_R2(SK, CT)                                                                   \
    [&]() {                                                                                        \
        const long gx = ((long)m.N + 64 * (CT) - 1) / (64 * (CT));                                 \
        const long lrows = (long)r4d_cliff_rows((uint32_t)rows, (uint32_t)gx, 4u);                 \
        return (decode_chain && gx * lrows <= 96)                                                  \
                   ? R4D_EMIT(stream,                                                              \
                              (moe_mxfp4_small_relu2_fp8_kernel<SK, CT, true, r4dchain>),          \
                              dim3(gx, lrows), dim3(128), 0, (const uint8_t*)aq->data,             \
                              (const float*)as->data, w[0]->data, s[0]->data, w[1]->data,          \
                              s[1]->data, (const int*)sorted->data, (const int*)off->data,         \
                              (uint8_t*)q->data, (float*)qs->data, m)                              \
                   : R4D_EMIT(stream,                                                              \
                              (moe_mxfp4_small_relu2_fp8_kernel<SK, CT, true, R4dUnchained>),      \
                              dim3(gx, lrows), dim3(128), 0, (const uint8_t*)aq->data,             \
                              (const float*)as->data, w[0]->data, s[0]->data, w[1]->data,          \
                              s[1]->data, (const int*)sorted->data, (const int*)off->data,         \
                              (uint8_t*)q->data, (float*)qs->data, m);                             \
    }()
        /* One 64-column tile per block for short latent MoE verify passes. */
        if (kk[0] == 768 && nn[0] == 4096 && m.experts == 256 && m.topk == 10 &&
            m.T >= 20 && m.T <= 50) return MX_SMALL_AG32_R2(256, 1);
        if (kk[0] <= 512) return MX_SMALL_AG32_R2(256, 2);
        if (m.N <= 1024) return MX_SMALL_AG32_R2(256, 1);
        if (kk[0] % 512 == 0) {
            if (m.T > 32 && m.N > 1024) return MX_SMALL_AG32_R2(512, 2);
            return MX_SMALL_AG32_R2(512, 1);
        }
        return MX_SMALL_AG32_R2(256, 2);
#undef MX_SMALL_AG32_R2
    }
    if (m.T <= 511) {
        const long erows = compact ? std::min<long>(m.experts, m.T) + tail_row
                                   : (long)m.experts + tail_row;
#define MX_EXP_R2(SK, CT, AG)                                                                      \
    [&]() {                                                                                        \
        const long gx = ((long)m.N + 64 * (CT) - 1) / (64 * (CT));                                 \
        if (compact) {                                                                             \
            return (decode_chain && gx * erows <= 96)                                              \
                       ? R4D_EMIT(stream,                                                          \
                                  (moe_mxfp4_expert_relu2_fp8_kernel<SK, CT, AG, true, r4dchain>), \
                                  dim3(gx, erows), dim3(128), 0, (const uint8_t*)aq->data,         \
                                  (const float*)as->data, w[0]->data, s[0]->data, w[1]->data,      \
                                  s[1]->data, (const int*)sorted->data, (const int*)off->data,     \
                                  (uint8_t*)q->data, (float*)qs->data, m)                          \
                       : R4D_EMIT(                                                                 \
                             stream,                                                               \
                             (moe_mxfp4_expert_relu2_fp8_kernel<SK, CT, AG, true, R4dUnchained>),  \
                             dim3(gx, erows), dim3(128), 0, (const uint8_t*)aq->data,              \
                             (const float*)as->data, w[0]->data, s[0]->data, w[1]->data,           \
                             s[1]->data, (const int*)sorted->data, (const int*)off->data,          \
                             (uint8_t*)q->data, (float*)qs->data, m);                              \
        }                                                                                          \
        return (decode_chain && gx * erows <= 96)                                                  \
                   ? R4D_EMIT(stream,                                                              \
                              (moe_mxfp4_expert_relu2_fp8_kernel<SK, CT, AG, false, r4dchain>),    \
                              dim3(gx, erows), dim3(128), 0, (const uint8_t*)aq->data,             \
                              (const float*)as->data, w[0]->data, s[0]->data, w[1]->data,          \
                              s[1]->data, (const int*)sorted->data, (const int*)off->data,         \
                              (uint8_t*)q->data, (float*)qs->data, m)                              \
                   : R4D_EMIT(                                                                     \
                         stream,                                                                   \
                         (moe_mxfp4_expert_relu2_fp8_kernel<SK, CT, AG, false, R4dUnchained>),     \
                         dim3(gx, erows), dim3(128), 0, (const uint8_t*)aq->data,                  \
                         (const float*)as->data, w[0]->data, s[0]->data, w[1]->data, s[1]->data,   \
                         (const int*)sorted->data, (const int*)off->data, (uint8_t*)q->data,       \
                         (float*)qs->data, m);                                                     \
    }()
        return m.ag32 ? MX_EXP_R2(128, 4, true) : MX_EXP_R2(128, 4, false);
#undef MX_EXP_R2
    }
    const int jobs = (m.T + 31) / 32 + m.experts;
    if (jobs > 65535) return RAD_E_SHAPE;
    const long gx = ((long)m.N + 63) / 64;
    const bool ch = chain && gx * jobs <= 48;
#define MX_PRE_R2(AG, CH)                                                                          \
    R4D_EMIT(stream, (moe_mxfp4_prefill_relu2_fp8_kernel<AG, CH>), dim3(gx, jobs), dim3(256), 0,   \
             (const uint8_t*)aq->data, (const float*)as->data, w[0]->data, s[0]->data, w[1]->data, \
             s[1]->data, (const int*)sorted->data, (const int*)off->data, (uint8_t*)q->data,       \
             (float*)qs->data, m)
    if (m.ag32) return ch ? MX_PRE_R2(true, r4dchain) : MX_PRE_R2(true, R4dUnchained);
    return ch ? MX_PRE_R2(false, r4dchain) : MX_PRE_R2(false, R4dUnchained);
#undef MX_PRE_R2
}
}
extern "C" int r4d_rad_moe_mxfp4(const RadArgs* a, RadStream stream) { return body(a, stream); }
extern "C" int r4d_rad_moe_mxfp4_relu2_fp8(const RadArgs* a, RadStream stream) {
    return body_relu2_fp8(a, stream);
}
