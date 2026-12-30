// Halo bidirectional encoder attention: dense, non-causal, head_dim 64 and 128, bf16 in and out.
//
// 1-pass transposed WMMA FlashAttention for `embed_attn` (Pixtral / Mistral-5-Nano vision tower,
// Nemotron 3.5, DeepSeek-V4.1 vision tower) with arbitrary GQA and cu_seqlens stride support.
//
// Design for gfx1151 (RDNA3.5, 40 CUs, 64 KiB LDS/CU, wave32 16x16x16 WMMA):
//   * MIXFMT: Q and K stay native bf16 (DT16<0>, zero conversion on load/stage, full bf16
//     exponent range); softmax weights P and V use f16 (DT16<1>, 1-inst v_cvt_pkrtz_f16_f32
//     packing + v_dot2_f32_f16 row sums + 10-bit mantissa on P).
//   * Q is kept raw bf16 and scaled in fp32 after Q.K^T WMMA (avoids pre-rounding Q in bf16).
//   * Both K and V are fetched with 100% coalesced 16-byte global_load_b128 along head_dim,
//     avoiding gfx1151's 32-shuffle software load_tr_b128 and uncoalesced strided V loads.
//   * Zero-padding XOR bank swizzles on sK[TILE][HD] and sV[HD][TILE] keep total LDS at
//     exactly 32 KiB for HD=128, TILE=64 (allowing 2 workgroups/CU) with 0 bank conflicts on
//     both writes and 128-bit WMMA reads.
#include "halo.h"
#include "halo_args.h"
#include "halo_common.h"
#include "halo_dt16.h"
#include <cstdint>

namespace {

template <int TILE>
__device__ __forceinline__ int emb_swz_v(int d) {
    if constexpr (TILE == 64) {
        return (d ^ (d >> 3)) & 7;
    } else if constexpr (TILE == 32) {
        return ((d >> 1) ^ (d >> 3)) & 3;
    } else {
        return 0;
    }
}

template <int HD, int NWARPS, int TILE>
__global__ __launch_bounds__(NWARPS * 32)
void halo_attn_embed_wmma_kernel(
    const uint16_t* __restrict__ gq, const uint16_t* __restrict__ gk,
    const uint16_t* __restrict__ gv, uint16_t* __restrict__ go,
    const int* __restrict__ cu, int64_t cu_stride, int gqa, float scale,
    int64_t q_ld, int64_t k_ld, int64_t v_ld, int64_t o_ld, const int* __restrict__ valid)
{
    if (__builtin_amdgcn_readfirstlane(*valid) != 1) return;

    typedef DT16<1> D;     // f16 for P and V
    typedef DT16<0> DK;    // bf16 for Q and K
    typedef typename D::frag  frag16;
    typedef typename DK::frag fragK;

    static_assert(HD == 64 || HD == 128, "HD must be 64 or 128");
    static_assert(TILE == 32 || TILE == 64, "TILE must be 32 or 64");

    constexpr int NKS    = HD / 16;
    constexpr int PF     = (HD == 128) ? 1 : 4;
    constexpr int DG     = HD / 8;
    constexpr int ROWS   = NWARPS * 16;
    constexpr int MT     = TILE / 16;
    constexpr int NTHR   = NWARPS * 32;
    constexpr int KITEMS = TILE * DG;
    constexpr int KPA    = (KITEMS + NTHR - 1) / NTHR;
    constexpr float GROW = D::GROW;

    // Exact power-of-two LDS footprint with XOR bank swizzle (no padding rows needed):
    //   HD=128, TILE=64 -> 16 KiB + 16 KiB = 32 KiB (2 WGs/CU)
    //   HD=128, TILE=32 ->  8 KiB +  8 KiB = 16 KiB (4 WGs/CU)
    //   HD=64,  TILE=64 ->  8 KiB +  8 KiB = 16 KiB (4 WGs/CU)
    __shared__ __align__(16) uint16_t sK[TILE * HD];
    __shared__ __align__(16) uint16_t sV[HD * TILE];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c    = lane & 15;
    const int h    = lane >> 4;
    // Dispatch heads along grid.x so all heads of each query block run concurrently across CUs,
    // spreading reads across all channels/L2 sets on fused-QKV strided layouts (e.g. 12 KiB/row).
    const int hd   = blockIdx.x;
    const int qb   = blockIdx.y;
    const int seq  = blockIdx.z;
    const int kh   = hd / gqa;

    const int s0   = __builtin_amdgcn_readfirstlane(cu[(int64_t)seq * cu_stride]);
    const int slen = __builtin_amdgcn_readfirstlane(cu[(int64_t)(seq + 1) * cu_stride]) - s0;
    if (slen <= 0 || qb * ROWS >= slen) return;

    const float mul  = scale * 1.44269504089f;
    const int   qpos = qb * ROWS + warp * 16 + c;
    const bool  live = qpos < slen;

    // Load this wave's 16 query rows as native bf16 fragments (zero conversion).
    fragK qf[NKS];
    {
        const int qrow = live ? qpos : (slen - 1);
        const uint16_t* qp = gq + (int64_t)(s0 + qrow) * q_ld + (int64_t)hd * HD;
        #pragma unroll
        for (int t = 0; t < NKS; ++t) {
            const uint4 u0 = *(const uint4*)(qp + 16 * t);
            const uint4 u1 = *(const uint4*)(qp + 16 * t + 8);
            const uint32_t w8[8] = { u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w };
            qf[t] = DK::mk(w8);
        }
    }

    float m_ref = -3.0e38f;
    float soff  =  3.0e38f;
    float l_i   =  0.0f;
    v8f acc[NKS];
    #pragma unroll
    for (int t = 0; t < NKS; ++t) acc[t] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};

    const uint16_t* kbase = gk + (int64_t)kh * HD;
    const uint16_t* vbase = gv + (int64_t)kh * HD;

    const int ntiles = (slen + TILE - 1) / TILE;
    for (int ti = 0; ti < ntiles; ++ti) {
        const int  k0   = ti * TILE;
        const bool tail = (k0 + TILE > slen);

        if (ti > 0) lds_barrier();
        #pragma unroll 1
        for (int p = 0; p < KPA; ++p) {
            const int i = tid + p * NTHR;
            if (KITEMS % NTHR == 0 || i < KITEMS) {
                const int key = i / DG;
                const int gg  = i % DG;
                const int kk  = (k0 + key < slen) ? (k0 + key) : (slen - 1);
                const uint4 kr = *(const uint4*)(kbase + (int64_t)(s0 + kk) * k_ld + gg * 8);
                *(uint4*)&sK[key * HD + (gg ^ (key & 7)) * 8] = kr;
            }
        }
        #pragma unroll 1
        for (int p = 0; p < KPA; ++p) {
            const int i = tid + p * NTHR;
            if (KITEMS % NTHR == 0 || i < KITEMS) {
                const int key  = i / DG;
                const int gg   = i % DG;
                const int kk   = (k0 + key < slen) ? (k0 + key) : (slen - 1);
                const uint4 vr = *(const uint4*)(vbase + (int64_t)(s0 + kk) * v_ld + gg * 8);
                const uint32_t f0 = D::from_bf16w(vr.x);
                const uint32_t f1 = D::from_bf16w(vr.y);
                const uint32_t f2 = D::from_bf16w(vr.z);
                const uint32_t f3 = D::from_bf16w(vr.w);
                const int kgrp = key >> 3;
                const int ksub = key & 7;
                const int d0   = gg * 8;
                sV[(d0 + 0) * TILE + (kgrp ^ emb_swz_v<TILE>(d0 + 0)) * 8 + ksub] = (uint16_t)(f0 & 0xFFFFu);
                sV[(d0 + 1) * TILE + (kgrp ^ emb_swz_v<TILE>(d0 + 1)) * 8 + ksub] = (uint16_t)(f0 >> 16);
                sV[(d0 + 2) * TILE + (kgrp ^ emb_swz_v<TILE>(d0 + 2)) * 8 + ksub] = (uint16_t)(f1 & 0xFFFFu);
                sV[(d0 + 3) * TILE + (kgrp ^ emb_swz_v<TILE>(d0 + 3)) * 8 + ksub] = (uint16_t)(f1 >> 16);
                sV[(d0 + 4) * TILE + (kgrp ^ emb_swz_v<TILE>(d0 + 4)) * 8 + ksub] = (uint16_t)(f2 & 0xFFFFu);
                sV[(d0 + 5) * TILE + (kgrp ^ emb_swz_v<TILE>(d0 + 5)) * 8 + ksub] = (uint16_t)(f2 >> 16);
                sV[(d0 + 6) * TILE + (kgrp ^ emb_swz_v<TILE>(d0 + 6)) * 8 + ksub] = (uint16_t)(f3 & 0xFFFFu);
                sV[(d0 + 7) * TILE + (kgrp ^ emb_swz_v<TILE>(d0 + 7)) * 8 + ksub] = (uint16_t)(f3 >> 16);
            }
        }
        lds_barrier();

        #pragma unroll 1
        for (int mt = 0; mt < MT; ++mt) {
            // S^T = K * Q^T (16 keys x 16 queries), native bf16 WMMA -> fp32.
            v8f s = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
            {
                const int krow = mt * 16 + c;
                const int kswz = c & 7;
                const uint16_t* kp = &sK[krow * HD];
                #pragma unroll
                for (int t0 = 0; t0 < NKS; t0 += PF) {
                    fragK kf[PF];
                    #pragma unroll
                    for (int j = 0; j < PF; ++j) {
                        if (t0 + j < NKS) {
                            const int t = t0 + j;
                            const uint4 u0 = *(const uint4*)(kp + ((2 * t)     ^ kswz) * 8);
                            const uint4 u1 = *(const uint4*)(kp + ((2 * t + 1) ^ kswz) * 8);
                            const uint32_t w8[8] = { u0.x, u0.y, u0.z, u0.w,
                                                     u1.x, u1.y, u1.z, u1.w };
                            kf[j] = DK::mk(w8);
                        }
                    }
                    sched_barrier();
                    #pragma unroll
                    for (int j = 0; j < PF; ++j) {
                        if (t0 + j < NKS) s = DK::wmma(kf[j], qf[t0 + j], s);
                    }
                }
            }

            float sc[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) sc[e] = s[e] * mul;
            if (tail) {
                const int kbase_t = k0 + mt * 16;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int key = kbase_t + 2 * e + h;
                    sc[e] = (key < slen) ? sc[e] : -INFINITY;
                }
            }

            // Online softmax against reference max, rescaled only when max outgrows f16 range.
            float smax = sc[0];
            #pragma unroll
            for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);
            if (wave_any(smax > m_ref + GROW)) {
                const float rmax  = fmaxf(smax, swap16(smax));
                const float mnew  = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
                const float alpha = ex2(m_ref - mnew);
                #pragma unroll
                for (int t = 0; t < NKS; ++t)
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) acc[t][e] *= alpha;
                l_i  *= alpha;
                m_ref = mnew;
                soff  = -mnew;
            }

            uint32_t pw[4];
            #pragma unroll
            for (int e = 0; e < 8; e += 2)
                pw[e >> 1] = D::pk(ex2(sc[e] + soff), ex2(sc[e + 1] + soff));
            const v2hf_dt one = {(__fp16)1.0f, (__fp16)1.0f};
            #pragma unroll
            for (int e = 0; e < 4; ++e)
                l_i = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf_dt, pw[e]), one, l_i, false);

            uint32_t pw16[8];
            p16w<D>(pw, pw16);
            const frag16 p16 = D::mk(pw16);

            // O^T += V^T * P^T, f16 WMMA -> fp32.
            {
                const int g0 = 2 * mt;
                const int g1 = 2 * mt + 1;
                #pragma unroll
                for (int t0 = 0; t0 < NKS; t0 += PF) {
                    frag16 vf[PF];
                    #pragma unroll
                    for (int j = 0; j < PF; ++j) {
                        if (t0 + j < NKS) {
                            const int d  = (t0 + j) * 16 + c;
                            const int sw = emb_swz_v<TILE>(d);
                            const uint16_t* vp = &sV[d * TILE];
                            const uint4 u0 = *(const uint4*)(vp + (g0 ^ sw) * 8);
                            const uint4 u1 = *(const uint4*)(vp + (g1 ^ sw) * 8);
                            const uint32_t w8[8] = { u0.x, u0.y, u0.z, u0.w,
                                                     u1.x, u1.y, u1.z, u1.w };
                            vf[j] = D::mk(w8);
                        }
                    }
                    sched_barrier();
                    #pragma unroll
                    for (int j = 0; j < PF; ++j) {
                        if (t0 + j < NKS) acc[t0 + j] = D::wmma(vf[j], p16, acc[t0 + j]);
                    }
                }
            }
        }
    }

    if (!live) return;
    const float ls  = l_i + swap16(l_i);
    const float inv = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
    uint16_t* op = go + (int64_t)(s0 + qpos) * o_ld + (int64_t)hd * HD;
    #pragma unroll
    for (int t = 0; t < NKS; ++t)
        #pragma unroll
        for (int e = 0; e < 8; ++e)
            op[t * 16 + 2 * e + h] = f32_to_bf16(acc[t][e] * inv);
}

}  // namespace

extern "C" int halo_embed_attn_wmma_launch(
    const void* q, const void* k, const void* v, void* o,
    const int* cu, int64_t cu_stride, int head_dim, int heads, int gqa, int num_seqs,
    int max_seqlen, float scale, int64_t q_ld, int64_t k_ld, int64_t v_ld, int64_t o_ld,
    const int* valid, RadStream stream)
{
#define EMB_LAUNCH(D, NW, TL)                                                                    \
    do {                                                                                         \
        constexpr int ROWS = (NW) * 16;                                                          \
        dim3 grid(heads, (max_seqlen + ROWS - 1) / ROWS, num_seqs);                              \
        hipLaunchKernelGGL((halo_attn_embed_wmma_kernel<(D), (NW), (TL)>), grid,                 \
                           dim3((NW) * 32), 0, (hipStream_t)stream, (const uint16_t*)q,          \
                           (const uint16_t*)k, (const uint16_t*)v, (uint16_t*)o,                 \
                           cu, cu_stride, gqa, scale, q_ld, k_ld, v_ld, o_ld, valid);            \
    } while (0)

    if (head_dim == 64) {
        if (max_seqlen < 512) EMB_LAUNCH(64, 4, 64);
        else                  EMB_LAUNCH(64, 8, 64);
    } else if (head_dim == 128) {
        if (max_seqlen < 512) EMB_LAUNCH(128, 4, 32);
        else                  EMB_LAUNCH(128, 8, 64);
    } else {
        return RAD_E_SHAPE;
    }
#undef EMB_LAUNCH

    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
