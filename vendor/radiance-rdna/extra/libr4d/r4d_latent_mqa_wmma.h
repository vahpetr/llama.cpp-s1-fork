/* r4d_latent_mqa_wmma.h -- prefill form of ERNIE-5.5's latent multi-query attention, shared by
 * mla_attn_sparse (r4d_ernie_dsa.hip) and hca_attn (r4d_hca.hip).
 *
 * Both ops attend 64 query heads of one row to a per-row list of latent keys, each 512 bf16 (plus,
 * for mla_attn_sparse, 64 rope dims that enter the score only), the key doubling as its value. The
 * scalar kernels give each (row, head) a wave and reduce every score across the wave, so the same
 * key is read and reduced 64 times, once per head; at a prefill chunk that is ~120 ms a D layer.
 * Here one 512-thread workgroup takes a row and its 64 heads as a 64 x 16 x 576 WMMA per 16-key
 * tile, the key tile read once into LDS.
 *
 * Layout (wave32 v_wmma_f32_16x16x16, as r4d_attn_paged_window.hip's prefill kernel): S^T = K Q^T,
 * A = the K tile (lane L: key L % 16, dims 8 (L / 16) .. + 7 of the chunk), B = Q^T (lane L: head
 * L % 16, the same dims), so the result gives lane L head L % 16 and keys 8 (L / 16) .. + 7; those
 * scores, as f16 probabilities, are the B operand of O^T = V^T P^T, whose result gives lane L the
 * same head and eight of the slice's dims.
 *
 * 16 waves: 4 groups of 16 heads x 4 slices of 128 latent dims (and 16 rope dims). A wave's O^T is
 * 64 VGPRs and its Q^T 32 (+4). The slices' partial scores meet in LDS and every slice sums them in
 * slice order, so the four see the same scores and the same probabilities.
 *
 * Numerics: Q and K bf16 into f32 WMMA sums (the products are exact); P and V in f16, P in [0, 1]
 * with 11 bits where bf16 has 8, the denominator summed from P as rounded, so a row is a weighted
 * mean of V. bf16 V is exact in f16 within [2^-14, 65504]; latents are RMS-normed, O(1). The
 * softmax is the scalar kernel's in the log2 domain, with the sink a logit with no value. Not
 * bit-identical to the scalar kernel (summation order), which keeps every launch below kMinRows
 * rows: decode and a verify step are unchanged.
 */
#ifndef R4D_LATENT_MQA_WMMA_H
#define R4D_LATENT_MQA_WMMA_H

#include "r4d_common.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace r4d_lmqa {

constexpr int kD       = 512;          /* latent dims: key and value */
constexpr int kDQ      = 128;          /* a slice's latent dims */
constexpr int kMinRows = 64;           /* a launch with fewer rows stays on the scalar kernel */
constexpr int kVS      = 48;           /* bytes a dim row of the V^T tile: 16 keys + pad */

typedef short    v8s_t __attribute__((ext_vector_type(8)));
typedef float    v8f_t __attribute__((ext_vector_type(8)));
typedef _Float16 v8h_t __attribute__((ext_vector_type(8)));

/* The parts every key source shares: q (and q_rope) [rows, heads, dim] pitched, out the same. */
struct Common {
    const uint16_t* q;
    const uint16_t* q_rope;
    uint16_t*       out;
    const void*     sinks;   /* [heads] f32 or bf16, or null */
    long q_r, q_h, qr_r, qr_h, o_r, o_h, sk_s;
    float scale;             /* the op's, natural-log domain */
    uint32_t pad_ = 0;
};
static_assert(sizeof(Common) == 4 * 8 + 7 * 8 + 2 * 4, "r4d_lmqa::Common carries no padding");

template <int HEADS, int ROPE> struct Geo {
    static_assert(HEADS == 16 || HEADS == 32 || HEADS == 48 || HEADS == 64,
                  "HEADS must be 16, 32, 48 or 64");
    static constexpr int kWaves   = (HEADS / 16) * 4;
    static constexpr int kThreads = kWaves * 32;
    static constexpr int DK  = kD + ROPE;          /* dims of a key row */
    static constexpr int KS  = DK * 2 + 16;        /* bytes a key row of the K tile */
    static constexpr int NCH = DK / 8;             /* 16-byte chunks of a key row */
    static constexpr int NIT = 8 * NCH;            /* load items a tile: (key pair, chunk) */
    static constexpr int IPT = (NIT + kThreads - 1) / kThreads;
    static constexpr int QC  = kDQ / 16 + (ROPE ? 1 : 0);   /* Q chunks a slice */
    static_assert(ROPE == 0 || ROPE == 64, "rope 0 or 64: a 16-dim chunk a slice");
};

constexpr int wmma_threads(int heads) { return (heads / 16) * 4 * 32; }
inline bool heads_ok(long heads) {
    return heads == 16 || heads == 32 || heads == 48 || heads == 64;
}

__device__ __forceinline__ v8f_t lmqa_wmma_bf16(v8s_t a, v8s_t b, v8f_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ v8f_t lmqa_wmma_f16(v8h_t a, v8h_t b, v8f_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ float lmqa_xor16(float v) {
    const int l = (int)(threadIdx.x & 31u);
    return __int_as_float(__builtin_amdgcn_ds_bpermute((l ^ 16) << 2, __float_as_int(v)));
}
/* f32 -> f16 bits, round to nearest even, saturating a finite value past f16's range */
__device__ __forceinline__ unsigned lmqa_f16_bits(float f) {
    if (f == f) f = __builtin_fminf(__builtin_fmaxf(f, -65504.0f), 65504.0f);
    return (unsigned)__builtin_bit_cast(unsigned short, (_Float16)f);
}
__device__ __forceinline__ unsigned lmqa_pack_bf16(float a, float b) {
    return (unsigned)f32_to_bf16(a) | ((unsigned)f32_to_bf16(b) << 16);
}

template <int KS, int kWaves, bool Alias> struct LdsKX {
    uint4  k[16 * KS / 16];
    float4 x[kWaves * 32 * 2];
};
template <int KS, int kWaves> struct LdsKX<KS, kWaves, true> {
    union {
        uint4  k[16 * KS / 16];
        float4 x[kWaves * 32 * 2];
    };
};

/* Src: the op's key list for a row.
 *   typename Src::Meta              the launch's metadata, with a `Common c` member
 *   int  Src::init(const Meta&, r)  the row's key count (0: the row outputs zero)
 *   const void* Src::key(const Meta&, k)   key k's row, or null for a key that is skipped
 * Every key row is 16-byte aligned for bf16 or 4-byte aligned for i8 (the launcher checks),
 * with its first kD + ROPE dims contiguous (and two f16 half scales at kD + ROPE for i8). */
__device__ __forceinline__ float lmqa_f16_f32(uint16_t h) {
    return (float)__builtin_bit_cast(_Float16, h);
}

template <bool HI>
__device__ __forceinline__ uint32_t lmqa_i8x2_bf16(uint32_t w) {
    const int sh = HI ? 16 : 0;
    const float lo = (float)(int8_t)(w >> sh);
    const float hi = (float)(int8_t)(w >> (sh + 8));
    /* Integers in [-128, 127] have zero low mantissa bits in float32. */
    return (__builtin_bit_cast(uint32_t, lo) >> 16) |
           (__builtin_bit_cast(uint32_t, hi) & 0xffff0000u);
}

template <class Src, int HEADS, int ROPE, int SINK /* 0 none, 1 f32, 2 bf16 */,
          bool I8_KV = false>
__global__ __launch_bounds__(wmma_threads(HEADS)) void latent_mqa_wmma(typename Src::Meta M) {
    using G = Geo<HEADS, ROPE>;
    constexpr int kWaves = G::kWaves, kThreads = G::kThreads;
    constexpr int KS = G::KS, NIT = G::NIT, IPT = G::IPT, QC = G::QC;
    constexpr bool kAliasKX = HEADS <= 48;

    /* Alias s_k and s_x only for HEADS <= 48, where cutting LDS from ~66 KB to ~58 KB lets two
     * workgroups fit in 128 KB WGP LDS; at HEADS == 64 occupancy stays 1 WG and the extra barrier
     * costs ~0.9%. */
    __shared__ LdsKX<KS, kWaves, kAliasKX> s_kx;
    __shared__ uint4 s_vt[kD * kVS / 16];
    __shared__ int   s_ok[16];
    __shared__ float s_ks[I8_KV ? 16 : 1], s_vs[I8_KV ? 16 : 1];

    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int hg = wave >> 2, sl = wave & 3;
    const int r = (int)blockIdx.x;
    const int n = lane & 15, hh = lane >> 4;
    const int head = hg * 16 + n;
    const Common& C = M.c;

    Src src;
    const int total = src.init(M, r);
    const int nkt = total > 0 ? (total + 15) / 16 : 0;

    v8s_t qf[QC];
    {
        const uint16_t* qp = C.q + (long)r * C.q_r + (long)head * C.q_h + sl * kDQ + 8 * hh;
#pragma unroll
        for (int c = 0; c < kDQ / 16; ++c)
            qf[c] = __builtin_bit_cast(v8s_t, *(const uint4*)(qp + c * 16));
        if constexpr (ROPE != 0) {
            const uint16_t* rp = C.q_rope + (long)r * C.qr_r + (long)head * C.qr_h + sl * 16 + 8 * hh;
            qf[QC - 1] = __builtin_bit_cast(v8s_t, *(const uint4*)rp);
        }
    }
    v8f_t o[kDQ / 16];
#pragma unroll
    for (int c = 0; c < kDQ / 16; ++c)
#pragma unroll
        for (int e = 0; e < 8; ++e) o[c][e] = 0.0f;
    const float sscale = C.scale * 1.4426950408889634f;
    float m = -__builtin_inff(), l = 0.0f;

    /* ---- the next tile's two keys a load item, through registers */
    r4d_u32x4 pa[IPT], pb[IPT];
    bool oka[IPT], okb[IPT];
    float ksa = 0.0f, vsa = 0.0f, ksb = 0.0f, vsb = 0.0f;
    auto fetch = [&](int kt) __attribute__((always_inline)) {
#pragma unroll
        for (int j = 0; j < IPT; ++j) {
            const int idx = tid + j * kThreads;
            pa[j] = pb[j] = (r4d_u32x4){0u, 0u, 0u, 0u};
            oka[j] = okb[j] = false;
            if (idx < NIT) {
                const int kp = idx & 7, ch = idx >> 3;
                const int k = kt * 16 + 2 * kp;
                if constexpr (I8_KV) {
                    const int8_t* ra = k < total ? (const int8_t*)src.key(M, k) : nullptr;
                    const int8_t* rb = k + 1 < total ? (const int8_t*)src.key(M, k + 1) : nullptr;
                    oka[j] = ra != nullptr;
                    okb[j] = rb != nullptr;
                    if (ra) {
                        const uint32_t* up = (const uint32_t*)(ra + ch * 8);
                        const uint32_t u0 = up[0], u1 = up[1];
                        pa[j] = (r4d_u32x4){
                            lmqa_i8x2_bf16<false>(u0), lmqa_i8x2_bf16<true>(u0),
                            lmqa_i8x2_bf16<false>(u1), lmqa_i8x2_bf16<true>(u1)
                        };
                        if (ch == 0) {
                            const uint16_t* sp = (const uint16_t*)(ra + kD + ROPE);
                            ksa = lmqa_f16_f32(sp[0]);
                            vsa = lmqa_f16_f32(sp[1]);
                        }
                    } else if (ch == 0) {
                        ksa = vsa = 0.0f;
                    }
                    if (rb) {
                        const uint32_t* up = (const uint32_t*)(rb + ch * 8);
                        const uint32_t u0 = up[0], u1 = up[1];
                        pb[j] = (r4d_u32x4){
                            lmqa_i8x2_bf16<false>(u0), lmqa_i8x2_bf16<true>(u0),
                            lmqa_i8x2_bf16<false>(u1), lmqa_i8x2_bf16<true>(u1)
                        };
                        if (ch == 0) {
                            const uint16_t* sp = (const uint16_t*)(rb + kD + ROPE);
                            ksb = lmqa_f16_f32(sp[0]);
                            vsb = lmqa_f16_f32(sp[1]);
                        }
                    } else if (ch == 0) {
                        ksb = vsb = 0.0f;
                    }
                } else {
                    const uint16_t* ra = k < total ? (const uint16_t*)src.key(M, k) : nullptr;
                    const uint16_t* rb = k + 1 < total ? (const uint16_t*)src.key(M, k + 1) : nullptr;
                    oka[j] = ra != nullptr;
                    okb[j] = rb != nullptr;
                    if (ra) pa[j] = *(const r4d_u32x4*)(ra + ch * 8);
                    if (rb) pb[j] = *(const r4d_u32x4*)(rb + ch * 8);
                }
            }
        }
    };

    unsigned char* kb = (unsigned char*)s_kx.k;
    unsigned char* vb = (unsigned char*)s_vt;
    if (nkt > 0) fetch(0);
    for (int kt = 0; kt < nkt; ++kt) {
        __syncthreads();                             /* the previous tile is consumed */
#pragma unroll
        for (int j = 0; j < IPT; ++j) {
            const int idx = tid + j * kThreads;
            if (idx < NIT) {
                const int kp = idx & 7, ch = idx >> 3;
                *(r4d_u32x4*)(kb + (2 * kp) * KS + ch * 16)     = pa[j];
                *(r4d_u32x4*)(kb + (2 * kp + 1) * KS + ch * 16) = pb[j];
                if (ch == 0) {
                    s_ok[2 * kp] = oka[j];
                    s_ok[2 * kp + 1] = okb[j];
                    if constexpr (I8_KV) {
                        s_ks[2 * kp] = ksa;
                        s_vs[2 * kp] = vsa;
                        s_ks[2 * kp + 1] = ksb;
                        s_vs[2 * kp + 1] = vsb;
                    }
                }
                if (ch < kD / 8) {
                    /* V^T as f16, two keys a dword, the row order rotated by 2 per 8-lane group
                     * so a wave's writes hit 32 banks (r4d_attn_paged_window.hip) */
                    const unsigned ia[4] = {pa[j][0], pa[j][1], pa[j][2], pa[j][3]};
                    const unsigned ib[4] = {pb[j][0], pb[j][1], pb[j][2], pb[j][3]};
                    unsigned d[8];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        d[2 * q]     = lmqa_f16_bits(__uint_as_float(ia[q] << 16)) |
                                       lmqa_f16_bits(__uint_as_float(ib[q] << 16)) << 16;
                        d[2 * q + 1] = lmqa_f16_bits(__uint_as_float(ia[q] & 0xffff0000u)) |
                                       lmqa_f16_bits(__uint_as_float(ib[q] & 0xffff0000u)) << 16;
                    }
                    const int rot = 2 * ((lane >> 3) & 3);
                    unsigned* col = (unsigned*)(vb + (ch * 8) * kVS) + kp;
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const unsigned v0 = d[t], v2 = d[(t + 2) % 8], v4 = d[(t + 4) % 8], v6 = d[(t + 6) % 8];
                        const unsigned v = rot == 0 ? v0 : rot == 2 ? v2 : rot == 4 ? v4 : v6;
                        const int e = (t + rot) % 8;
                        col[e * (kVS / 4)] = v;
                    }
                }
            }
        }
        __syncthreads();
        if (kt + 1 < nkt) fetch(kt + 1);

        /* ---- S^T partial over this wave's slice */
        v8f_t sacc;
#pragma unroll
        for (int e = 0; e < 8; ++e) sacc[e] = 0.0f;
        if constexpr (I8_KV) {
            v8f_t s0, s1;
#pragma unroll
            for (int e = 0; e < 8; ++e) { s0[e] = 0.0f; s1[e] = 0.0f; }
            const unsigned char* ka = kb + n * KS + (sl * kDQ + 8 * hh) * 2;
            if (sl < 2) {
#pragma unroll
                for (int c = 0; c < kDQ / 16; ++c)
                    s0 = lmqa_wmma_bf16(__builtin_bit_cast(v8s_t, *(const uint4*)(ka + c * 32)), qf[c], s0);
            } else if (ROPE != 0 && sl == 2) {
#pragma unroll
                for (int c = 0; c < 2; ++c)
                    s0 = lmqa_wmma_bf16(__builtin_bit_cast(v8s_t, *(const uint4*)(ka + c * 32)), qf[c], s0);
#pragma unroll
                for (int c = 2; c < kDQ / 16; ++c)
                    s1 = lmqa_wmma_bf16(__builtin_bit_cast(v8s_t, *(const uint4*)(ka + c * 32)), qf[c], s1);
            } else {
#pragma unroll
                for (int c = 0; c < kDQ / 16; ++c)
                    s1 = lmqa_wmma_bf16(__builtin_bit_cast(v8s_t, *(const uint4*)(ka + c * 32)), qf[c], s1);
            }
            if constexpr (ROPE != 0) {
                const unsigned char* kr = kb + n * KS + (kD + sl * 16 + 8 * hh) * 2;
                s1 = lmqa_wmma_bf16(__builtin_bit_cast(v8s_t, *(const uint4*)kr), qf[QC - 1], s1);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e)
                sacc[e] = s0[e] * s_ks[8 * hh + e] + s1[e] * s_vs[8 * hh + e];
        } else {
            const unsigned char* ka = kb + n * KS + (sl * kDQ + 8 * hh) * 2;
#pragma unroll
            for (int c = 0; c < kDQ / 16; ++c)
                sacc = lmqa_wmma_bf16(__builtin_bit_cast(v8s_t, *(const uint4*)(ka + c * 32)), qf[c], sacc);
            if constexpr (ROPE != 0) {
                const unsigned char* kr = kb + n * KS + (kD + sl * 16 + 8 * hh) * 2;
                sacc = lmqa_wmma_bf16(__builtin_bit_cast(v8s_t, *(const uint4*)kr), qf[QC - 1], sacc);
            }
        }
        if constexpr (kAliasKX) __syncthreads();      /* s_kx.k is dead across all waves */
        s_kx.x[(wave * 2 + 0) * 32 + lane] = make_float4(sacc[0], sacc[1], sacc[2], sacc[3]);
        s_kx.x[(wave * 2 + 1) * 32 + lane] = make_float4(sacc[4], sacc[5], sacc[6], sacc[7]);
        __syncthreads();
        float tot[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v[8];
            if (j == sl) {
#pragma unroll
                for (int e = 0; e < 8; ++e) v[e] = sacc[e];
            } else {
                const float4 a = s_kx.x[((hg * 4 + j) * 2 + 0) * 32 + lane];
                const float4 b = s_kx.x[((hg * 4 + j) * 2 + 1) * 32 + lane];
                v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
                v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) tot[e] = j == 0 ? v[e] : tot[e] + v[e];
        }

        /* ---- online softmax (log2 domain), head n: eight keys here, eight in lane ^ 16 */
        float sv[8], mx = -__builtin_inff();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            sv[e] = s_ok[8 * hh + e] ? tot[e] * sscale : -__builtin_inff();
            mx = __builtin_fmaxf(mx, sv[e]);
        }
        mx = __builtin_fmaxf(mx, lmqa_xor16(mx));
        const float mn = __builtin_fmaxf(m, mx);
        const float corr = mn == -__builtin_inff() ? 1.0f : ex2(m - mn);
        float ps = 0.0f;
        const unsigned char* va = vb + (sl * kDQ + n) * kVS + hh * 16;
        if constexpr (I8_KV) {
            v8h_t pf0, pf1;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float pe = sv[e] == -__builtin_inff() ? 0.0f : ex2(sv[e] - mn);
                ps += pe;
                pf0[e] = (_Float16)(pe * s_ks[8 * hh + e]);
                pf1[e] = (_Float16)(pe * s_vs[8 * hh + e]);
            }
            l = l * corr + ps;
            m = mn;
            if (__builtin_amdgcn_ballot_w32(corr != 1.0f) != 0) {
#pragma unroll
                for (int c = 0; c < kDQ / 16; ++c) o[c] *= corr;
            }
            if (sl < 2) {
#pragma unroll
                for (int c = 0; c < kDQ / 16; ++c)
                    o[c] = lmqa_wmma_f16(__builtin_bit_cast(v8h_t, *(const uint4*)(va + c * 16 * kVS)), pf0, o[c]);
            } else if (ROPE != 0 && sl == 2) {
#pragma unroll
                for (int c = 0; c < 2; ++c)
                    o[c] = lmqa_wmma_f16(__builtin_bit_cast(v8h_t, *(const uint4*)(va + c * 16 * kVS)), pf0, o[c]);
#pragma unroll
                for (int c = 2; c < kDQ / 16; ++c)
                    o[c] = lmqa_wmma_f16(__builtin_bit_cast(v8h_t, *(const uint4*)(va + c * 16 * kVS)), pf1, o[c]);
            } else {
#pragma unroll
                for (int c = 0; c < kDQ / 16; ++c)
                    o[c] = lmqa_wmma_f16(__builtin_bit_cast(v8h_t, *(const uint4*)(va + c * 16 * kVS)), pf1, o[c]);
            }
        } else {
            v8h_t pf;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float pe = sv[e] == -__builtin_inff() ? 0.0f : ex2(sv[e] - mn);
                pf[e] = (_Float16)pe;
                ps += (float)pf[e];
            }
            l = l * corr + ps;
            m = mn;
            if (__builtin_amdgcn_ballot_w32(corr != 1.0f) != 0) {
#pragma unroll
                for (int c = 0; c < kDQ / 16; ++c) o[c] *= corr;
            }

            /* ---- O^T += V^T P^T: A = V^T rows (dim n of the chunk), keys 8hh .. 8hh + 7 */
#pragma unroll
            for (int c = 0; c < kDQ / 16; ++c)
                o[c] = lmqa_wmma_f16(__builtin_bit_cast(v8h_t, *(const uint4*)(va + c * 16 * kVS)), pf, o[c]);
        }
    }

    /* ---- out: the denominator is the two lanes' partial sums, and the sink's weight */
    const float lt = l + lmqa_xor16(l);
    float w = 1.0f, den = lt;
    if constexpr (SINK != 0) {
        const float sk = SINK == 2
            ? bf16_to_f32(((const uint16_t*)C.sinks)[(long)head * C.sk_s])
            : ((const float*)C.sinks)[(long)head * C.sk_s];
        const float s2 = sk * 1.4426950408889634f;
        const float mf = __builtin_fmaxf(m, s2);
        w = ex2(m - mf);
        den = lt * w + ex2(s2 - mf);
    }
    const float inv = lt > 0.0f ? w / den : 0.0f;
    uint16_t* op = C.out + (long)r * C.o_r + (long)head * C.o_h + sl * kDQ + 8 * hh;
#pragma unroll
    for (int c = 0; c < kDQ / 16; ++c)
        *(uint4*)(op + c * 16) =
            make_uint4(lmqa_pack_bf16(o[c][0] * inv, o[c][1] * inv), lmqa_pack_bf16(o[c][2] * inv, o[c][3] * inv),
                       lmqa_pack_bf16(o[c][4] * inv, o[c][5] * inv), lmqa_pack_bf16(o[c][6] * inv, o[c][7] * inv));
}

/* 16-byte alignment of a pointer and of pitches in bf16 elements */
inline bool aligned16(const void* p, long a = 0, long b = 0, long c = 0) {
    return ((uintptr_t)p & 15u) == 0 && (a * 2) % 16 == 0 && (b * 2) % 16 == 0 && (c * 2) % 16 == 0;
}

/* 4-byte alignment of a pointer and of pitches in 1-byte i8 KV rows */
inline bool aligned4_b(const void* p, long a = 0, long b = 0, long c = 0) {
    return ((uintptr_t)p & 3u) == 0 && a % 4 == 0 && b % 4 == 0 && c % 4 == 0;
}

} /* namespace r4d_lmqa */

#endif
