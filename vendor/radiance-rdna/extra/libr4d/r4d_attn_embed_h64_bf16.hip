// R4D bidirectional encoder attention: dense, non-causal, head_dim 64, bf16 in and out.
//
// Follows the same transposed 1-pass WMMA FlashAttention core as r4d_attn_vit_h72_bf16.hip,
// specialised for exact head_dim 64 (4 x 16-wide WMMA k-tiles, zero padding) with arbitrary GQA
// and cu_seqlens stride support for `embed_attn` (e.g. DeepSeek-V4.1 vision tower, Nemotron).
//
// Operands use MIXFMT (bf16 Q/K, f16 P/V): K is staged raw without bf16->f16 conversion and Q/K
// keep full bf16 exponent range, while softmax weights P (in [0, 1]) pack to f16 in 1 instruction
// per pair (v_cvt_pkrtz_f16_f32) with v_dot2_f32_f16 row sums.
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_dt16.h"
#include <cstdint>

#define E64_O_F16        1
#define E64_O_FOLDQ      8
#define E64_O_PF2     1024
#define E64_O_PF4     2048
#define E64_O_SGB     4096
#define E64_O_DOT2   16384
#define E64_O_GPREV 1048576
#define E64_O_LDSB  2097152
#define E64_O_GPREK 4194304
#define E64_O_MIXFMT 8388608

namespace {

template<class D, int FOLDQ, int F16>
__device__ __forceinline__ uint32_t e64_qcvt(uint32_t w, float s) {
    if (!FOLDQ) return F16 ? D::from_bf16w(w) : w;
    return D::pk(__builtin_bit_cast(float, w << 16) * s,
                 __builtin_bit_cast(float, w & 0xffff0000u) * s);
}

template<int HD, int NWARPS, int TILE, int QB, int OPT>
__global__ __launch_bounds__(NWARPS * 32)
void r4d_attn_embed_kernel(
    const uint16_t* __restrict__ gq, const uint16_t* __restrict__ gk,
    const uint16_t* __restrict__ gv, uint16_t* __restrict__ go,
    const int* __restrict__ cu, int64_t cu_stride, int gqa, float scale,
    int64_t q_ld, int64_t k_ld, int64_t v_ld, int64_t o_ld, const int* __restrict__ valid)
{
    if (*valid != 1) return;

    constexpr int F16   = (OPT & E64_O_F16)    ? 1 : 0;
    constexpr int FOLDQ = (OPT & E64_O_FOLDQ)  ? 1 : 0;
    constexpr int PF    = (OPT & E64_O_PF4)    ? 4 : ((OPT & E64_O_PF2) ? 2 : 1);
    constexpr int SGB   = (OPT & E64_O_SGB)    ? 1 : 0;
    constexpr int DOT2  = ((OPT & E64_O_DOT2) && F16) ? 1 : 0;
    constexpr int GPREV = (OPT & E64_O_GPREV)  ? 1 : 0;
    constexpr int LDSB  = (OPT & E64_O_LDSB)   ? 1 : 0;
    constexpr int GPREK = (OPT & E64_O_GPREK)  ? 1 : 0;
    constexpr int MIXF  = (OPT & E64_O_MIXFMT) ? 1 : 0;
    typedef DT16<F16> D;
    typedef DT16<MIXF ? 0 : F16> DK;
    typedef typename D::frag  frag16;
    typedef typename DK::frag fragK;

    constexpr int NKS   = HD / 16;          // exact 16-wide WMMA k-tiles (4 for h64, 8 for h128)
    constexpr int DGRP  = HD / 8;           // eight-element dim groups (8 for h64, 16 for h128)
    constexpr int ROWS  = NWARPS * 16 * QB;
    constexpr int MT    = TILE / 16;
    constexpr int NTHR  = NWARPS * 32;
    constexpr int KSTR  = HD + 8;           // 16-byte aligned, bank-conflict free
    constexpr int VSTR  = TILE + 8;
    constexpr int KGRP  = TILE / 8;
    constexpr int NTR   = KGRP * DGRP;
    constexpr int LGRP  = NTHR / 8;
    constexpr int VPASS = (NTR + LGRP - 1) / LGRP;
    constexpr int KIA   = TILE * DGRP;
    constexpr int KPA   = (KIA + NTHR - 1) / NTHR;
    constexpr float PSHIFT = D::SHIFT;
    constexpr float PGROW  = D::GROW;
    static_assert((HD & 15) == 0 && (DGRP & (DGRP - 1)) == 0, "HD must be a power-of-two multiple of 16");
    static_assert((TILE & (TILE - 1)) == 0 && TILE >= 16, "TILE must be a power of two >= 16");

    __shared__ __align__(16) uint16_t sK[TILE * KSTR];
    __shared__ __align__(16) uint16_t sV[HD * VSTR];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int c = lane & 15, h = lane >> 4;
    const int qb = blockIdx.x, hd = blockIdx.y, seq = blockIdx.z;
    const int kh = hd / gqa;

    const int s0 = cu[(int64_t)seq * cu_stride];
    const int slen = cu[(int64_t)(seq + 1) * cu_stride] - s0;
    if (slen <= 0 || qb * ROWS >= slen) return;

    const float mul = scale * 1.44269504089f;

    int  qpos[QB];
    bool live[QB];
    fragK qf[QB][NKS];
    #pragma unroll
    for (int b = 0; b < QB; ++b) {
        qpos[b] = qb * ROWS + (warp * QB + b) * 16 + c;
        live[b] = qpos[b] < slen;
        const int qrow = live[b] ? qpos[b] : slen - 1;
        const uint16_t* qp = gq + (int64_t)(s0 + qrow) * q_ld + (int64_t)hd * HD;
        #pragma unroll
        for (int t = 0; t < NKS; ++t) {
            const uint4 u = *(const uint4*)(qp + 16 * t + 8 * h);
            qf[b][t] = DK::mk(make_uint2(e64_qcvt<DK, FOLDQ, MIXF ? 0 : F16>(u.x, mul),
                                         e64_qcvt<DK, FOLDQ, MIXF ? 0 : F16>(u.y, mul)),
                              make_uint2(e64_qcvt<DK, FOLDQ, MIXF ? 0 : F16>(u.z, mul),
                                         e64_qcvt<DK, FOLDQ, MIXF ? 0 : F16>(u.w, mul)));
        }
    }

    float m_ref[QB], soff[QB], l_i[QB];
    v8f acc[QB][NKS];
    #pragma unroll
    for (int b = 0; b < QB; ++b) {
        m_ref[b] = -3.0e38f;
        soff[b]  = PSHIFT + 3.0e38f;
        l_i[b]   = 0.0f;
        #pragma unroll
        for (int t = 0; t < NKS; ++t) acc[b][t] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int vj = tid & 7, lgi = tid >> 3;
    uint4 kregA[KPA], vreg[VPASS];

    auto fetchK = [&](int k0) {
        #pragma unroll
        for (int p = 0; p < KPA; ++p) {
            const int i = tid + p * NTHR;
            if (KIA % NTHR == 0 || i < KIA) {
                const int key = i / DGRP, g = i & (DGRP - 1);
                const int kk = (k0 + key < slen) ? (k0 + key) : (slen - 1);
                kregA[p] = *(const uint4*)(gk + (int64_t)(s0 + kk) * k_ld + (int64_t)kh * HD + g * 8);
            }
        }
    };

    auto storeK = [&]() {
        #pragma unroll
        for (int p = 0; p < KPA; ++p) {
            const int i = tid + p * NTHR;
            if (KIA % NTHR == 0 || i < KIA) {
                const uint4 r = kregA[p];
                *(uint4*)&sK[(i / DGRP) * KSTR + (i & (DGRP - 1)) * 8] =
                    make_uint4(DK::from_bf16w(r.x), DK::from_bf16w(r.y),
                               DK::from_bf16w(r.z), DK::from_bf16w(r.w));
            }
        }
    };

    auto fetchV = [&](int k0) {
        #pragma unroll
        for (int r = 0; r < VPASS; ++r) {
            const int u = lgi + r * LGRP;
            if (NTR % LGRP == 0 || u < NTR) {
                const int kg = u & (KGRP - 1), dg = u / KGRP;
                const int kk0 = k0 + kg * 8 + vj;
                const int kk = (kk0 < slen) ? kk0 : (slen - 1);
                vreg[r] = __builtin_bit_cast(uint4, load_tr_b128(
                    gv + (int64_t)(s0 + kk) * v_ld + (int64_t)kh * HD + dg * 8));
            }
        }
    };

    auto storeV = [&]() {
        #pragma unroll
        for (int r = 0; r < VPASS; ++r) {
            const int u = lgi + r * LGRP;
            if (NTR % LGRP == 0 || u < NTR) {
                const int kg = u & (KGRP - 1), dg = u / KGRP;
                const uint4 v = vreg[r];
                *(uint4*)&sV[(dg * 8 + vj) * VSTR + kg * 8] =
                    make_uint4(D::from_bf16w(v.x), D::from_bf16w(v.y),
                               D::from_bf16w(v.z), D::from_bf16w(v.w));
            }
        }
    };

    const int ntiles = (slen + TILE - 1) / TILE;
    if (GPREV) fetchV(0);
    if (GPREK) fetchK(0);

    for (int ti = 0; ti < ntiles; ++ti) {
        const int k0 = ti * TILE;
        const bool tail = (k0 + TILE > slen);
        if (LDSB) lds_barrier(); else __syncthreads();
        if (!GPREK) fetchK(k0);
        if (!GPREV) fetchV(k0);
        storeV();
        storeK();
        if (LDSB) lds_barrier(); else __syncthreads();
        if (GPREV && ti + 1 < ntiles) fetchV(k0 + TILE);
        if (GPREK && ti + 1 < ntiles) fetchK(k0 + TILE);

        #pragma unroll 1
        for (int mt = 0; mt < MT; ++mt) {
            v8f s[QB];
            #pragma unroll
            for (int b = 0; b < QB; ++b) s[b] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
            {
                const uint16_t* krow = &sK[(mt * 16 + c) * KSTR] + 8 * h;
                #pragma unroll
                for (int g = 0; g < NKS; g += PF) {
                    fragK kb[PF];
                    #pragma unroll
                    for (int j = 0; j < PF; ++j) {
                        if (g + j < NKS) {
                            const uint4 u = *(const uint4*)(krow + 16 * (g + j));
                            kb[j] = DK::mk(make_uint2(u.x, u.y), make_uint2(u.z, u.w));
                        }
                    }
                    if (SGB) sched_barrier();
                    #pragma unroll
                    for (int j = 0; j < PF; ++j)
                        if (g + j < NKS)
                            #pragma unroll
                            for (int b = 0; b < QB; ++b) s[b] = DK::wmma(kb[j], qf[b][g + j], s[b]);
                }
            }

            frag16 p16[QB];
            #pragma unroll
            for (int b = 0; b < QB; ++b) {
                float sc[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) sc[e] = FOLDQ ? s[b][e] : s[b][e] * mul;

                if (tail) {
                    const int kbase = k0 + mt * 16 + 8 * h;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) sc[e] = (kbase + e < slen) ? sc[e] : -INFINITY;
                }

                float smax = sc[0];
                #pragma unroll
                for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);
                if (wave_any(smax > m_ref[b] + PGROW)) {
                    const float rmax  = fmaxf(smax, swap16(smax));
                    const float mnew  = fmaxf(fmaxf(m_ref[b], rmax), -3.0e38f);
                    const float alpha = ex2(m_ref[b] - mnew);
                    #pragma unroll
                    for (int dt = 0; dt < NKS; ++dt)
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) acc[b][dt][e] *= alpha;
                    l_i[b] *= alpha;
                    m_ref[b] = mnew;
                    soff[b]  = PSHIFT - mnew;
                }

                float pv[8], lsum = 0.0f;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float p = ex2(sc[e] + soff[b]);
                    pv[e] = p;
                    if (!DOT2) lsum += p;
                }
                if (!DOT2) l_i[b] += lsum;

                uint32_t pw[4];
                #pragma unroll
                for (int e = 0; e < 8; e += 2) pw[e >> 1] = D::pk(pv[e], pv[e + 1]);
                if (DOT2) {
                    const v2hf one = {(__fp16)1.0f, (__fp16)1.0f};
                    #pragma unroll
                    for (int e = 0; e < 4; ++e)
                        l_i[b] = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf, pw[e]), one,
                                                        l_i[b], false);
                }
                p16[b] = D::mk(make_uint2(pw[0], pw[1]), make_uint2(pw[2], pw[3]));
            }

            {
                const uint16_t* vbase = &sV[c * VSTR + mt * 16] + 8 * h;
                #pragma unroll
                for (int g = 0; g < NKS; g += PF) {
                    frag16 vb[PF];
                    #pragma unroll
                    for (int j = 0; j < PF; ++j) {
                        if (g + j < NKS) {
                            const uint4 u = *(const uint4*)(vbase + (g + j) * 16 * VSTR);
                            vb[j] = D::mk(make_uint2(u.x, u.y), make_uint2(u.z, u.w));
                        }
                    }
                    if (SGB) sched_barrier();
                    #pragma unroll
                    for (int j = 0; j < PF; ++j)
                        if (g + j < NKS)
                            #pragma unroll
                            for (int b = 0; b < QB; ++b)
                                acc[b][g + j] = D::wmma(vb[j], p16[b], acc[b][g + j]);
                }
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < QB; ++b) {
        if (!live[b]) continue;
        const float ls = l_i[b] + swap16(l_i[b]);
        const float inv = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
        uint16_t* op = go + (int64_t)(s0 + qpos[b]) * o_ld + (int64_t)hd * HD;
        #pragma unroll
        for (int dt = 0; dt < NKS; ++dt) {
            uint32_t tw[4];
            #pragma unroll
            for (int e = 0; e < 8; e += 2)
                tw[e >> 1] = (uint32_t)f32_to_bf16(acc[b][dt][e] * inv)
                           | ((uint32_t)f32_to_bf16(acc[b][dt][e + 1] * inv) << 16);
            *(uint4*)(op + dt * 16 + 8 * h) = make_uint4(tw[0], tw[1], tw[2], tw[3]);
        }
    }
}

}  // namespace

#define E64_OPT (E64_O_F16 | E64_O_FOLDQ | E64_O_PF4 | E64_O_SGB | E64_O_DOT2 | E64_O_GPREV | E64_O_LDSB | E64_O_GPREK | E64_O_MIXFMT)

extern "C" int r4d_embed_attn_h64_wmma_launch(
    const void* q, const void* k, const void* v, void* o,
    const int* cu, int64_t cu_stride, int heads, int gqa, int num_seqs, int max_seqlen,
    float scale, int64_t q_ld, int64_t k_ld, int64_t v_ld, int64_t o_ld,
    const int* valid, RadStream stream)
{
#define E64_LAUNCH(NW, TL, QBS)                                                                 \
    do {                                                                                        \
        constexpr int ROWS = (NW) * 16 * (QBS);                                                 \
        dim3 grid((max_seqlen + ROWS - 1) / ROWS, heads, num_seqs);                             \
        hipLaunchKernelGGL((r4d_attn_embed_kernel<64, (NW), (TL), (QBS), E64_OPT>), grid,       \
                           dim3((NW) * 32), 0, (hipStream_t)stream, (const uint16_t*)q,         \
                           (const uint16_t*)k, (const uint16_t*)v, (uint16_t*)o,                \
                           cu, cu_stride, gqa, scale, q_ld, k_ld, v_ld, o_ld, valid);           \
    } while (0)

    if (max_seqlen < 768) E64_LAUNCH(8, 64, 1);
    else                  E64_LAUNCH(16, 128, 1);
#undef E64_LAUNCH

    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int r4d_embed_attn_h128_wmma_launch(
    const void* q, const void* k, const void* v, void* o,
    const int* cu, int64_t cu_stride, int heads, int gqa, int num_seqs, int max_seqlen,
    float scale, int64_t q_ld, int64_t k_ld, int64_t v_ld, int64_t o_ld,
    const int* valid, RadStream stream)
{
#define E128_LAUNCH(NW, TL, QBS)                                                                \
    do {                                                                                        \
        constexpr int ROWS = (NW) * 16 * (QBS);                                                 \
        dim3 grid((max_seqlen + ROWS - 1) / ROWS, heads, num_seqs);                             \
        hipLaunchKernelGGL((r4d_attn_embed_kernel<128, (NW), (TL), (QBS), E64_OPT>), grid,      \
                           dim3((NW) * 32), 0, (hipStream_t)stream, (const uint16_t*)q,         \
                           (const uint16_t*)k, (const uint16_t*)v, (uint16_t*)o,                \
                           cu, cu_stride, gqa, scale, q_ld, k_ld, v_ld, o_ld, valid);           \
    } while (0)

    E128_LAUNCH(8, 64, 1);
#undef E128_LAUNCH

    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
