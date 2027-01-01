/* r4d_attn_qsa_pair_i8.hip -- Zero-LDS multi-row sparse QSA prefill fast path with fused
 * sigmoid output gate, 128-wide FWHT, and symmetric int8 quantisation (attn_paged_gate_had_quant)
 * for RDNA 4 (gfx12xx): head_dim=256, gqa in {4, 8}, block_size=4, q_len=1, kv_dtype=i8, group=128.
 *
 * Sparse QSA prefill (num_seqs >= 32, unchained):
 *   - gqa=8 (TP1/TP2): BQ=2 pairs consecutive query rows (r0, r1) across 8 GQA heads = 16 Q rows
 *     per wave32 (100% 16x16x16 WMMA fill, vs 50% in M=1 split-KV decode).
 *   - gqa=4 (TP4): BQ=4 packs 4 consecutive query rows (r0..r3) across 4 GQA heads = 16 Q rows
 *     per wave32 (100% 16x16x16 WMMA fill, vs 25% in M=1 split-KV decode, 4x KV HBM reuse).
 *   - Inline wave32 register-cached lockstep merge (__ballot over 32 cached block IDs per list)
 *     deduplicates shared 4-token KV pages for any physical page ID ordering with 0 B LDS
 *     and 0 extra launches.
 *   - Zero-LDS int8 K/V path: K unpacks int8 -> f16 without per-dim scale muls (k_scale folded
 *     once per key in softmax); V uses 8x global_load_tr_b128 directly into transposed WMMA
 *     fragments with v_scale * 128 folded into P before f16 conversion.
 *   - Single-launch fused epilogue writes gated bf16 `out`, unnormalised 128-wide FWHT int8
 *     codes `q8`, and per-group f32 scales `q8_scale` directly from registers.
 *
 * Decode and low-batch calls (num_seqs < 32, or chained) fall through to the existing
 * r4d_attn_paged_gqa8.hip split-KV decode path unchanged.
 */

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_dt16.h"
#include "r4d_fwht.h"
#include "r4d_q8.h"
#include "r4d_plugin.h"

namespace {

constexpr int kHeadDim     = 256;
constexpr int kGqa         = 8;
constexpr int kBlockSize   = 4;
constexpr int kRowBytes    = 2 * kHeadDim + 4;   /* 516 bytes: 256 i8 K, 256 i8 V, f16 ks, f16 vs */
constexpr int kGqGroup     = 128;
constexpr int kPairMinSeqs = 32;
constexpr int kPairWaves   = 4;                  /* 4 waves = 128 threads = 8 query rows / WG */
constexpr float kLog2E     = 1.4426950408889634f;
constexpr float kVBoost    = 64.0f;              /* 515 * 64 = 32960 <= f16 max; keeps p * (64 * v_scale) normal */

struct QsaAttnArgs {
    const uint16_t* q;
    const uint8_t*  kv;
    const int32_t*  bt;
    const int32_t*  seqused;
    const float*    k_descale;
    const float*    v_descale;
    uint16_t*       out;
    const uint16_t* gate;
    uint8_t*        q8;
    float*          q8_s;
    void*           scratch;
    long            kv_block_stride;
    long            kv_head_stride;
    int             n_blocks;
    int             num_seqs;
    int             q_heads;
    int             kv_heads;
    int             gqa;
    int             max_blocks;
    int             max_ctx;
    unsigned        g_ld;
    unsigned        q_ld;
    unsigned        s_ld;
    float           scale;
};

/* Unpack 8 signed int8 bytes (uint2) into 4 packed f16x2 dwords (-128..127 exact in f16). */
__device__ __forceinline__ void i8x8_to_f16x4w_noscale(uint2 raw, uint32_t* w4) {
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    const uint32_t lo = raw.x ^ 0x80808080u;
    const uint32_t hi = raw.y ^ 0x80808080u;
    const h2 bias = { (_Float16)1152.0f, (_Float16)1152.0f };
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t sel = (uint32_t)(2 * b) | 0x0c00u
                           | ((uint32_t)(2 * b + 1) << 16) | 0x0c000000u;
        const uint32_t x = __builtin_amdgcn_perm(hi, lo, sel) | 0x64006400u;
        w4[b] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, x) - bias);
    }
}

/* Unpack a load_tr_b128 result (8x uint16_t = 4x uint32_t) into two f16x8 WMMA A-fragments:
 *   vf_even holds the low bytes (even dims) across 8 keys;
 *   vf_odd  holds the high bytes (odd dims) across 8 keys. */
__device__ __forceinline__ void unpack_vtr_i8(v8s tr, v8hf* vf_even, v8hf* vf_odd) {
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    union { v8s v; uint32_t w[4]; } u;
    u.v = tr;
    const h2 bias = { (_Float16)1152.0f, (_Float16)1152.0f };
    uint32_t we[4], wo[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t x  = u.w[q] ^ 0x80808080u;
        const uint32_t xe = __builtin_amdgcn_perm(0u, x, 0x0c020c00u) | 0x64006400u;
        const uint32_t xo = __builtin_amdgcn_perm(0u, x, 0x0c030c01u) | 0x64006400u;
        we[q] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, xe) - bias);
        wo[q] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, xo) - bias);
    }
    *vf_even = DT16<1>::mk(make_uint2(we[0], we[1]), make_uint2(we[2], we[3]));
    *vf_odd  = DT16<1>::mk(make_uint2(wo[0], wo[1]), make_uint2(wo[2], wo[3]));
}

/* Exact sigmoid gate matching libr4d's r4d_gq_gate (gate_had_quant_i8g). */
__device__ __forceinline__ uint16_t qsa_gq_gate(uint16_t gb, uint16_t xb) {
    const float gv = bf16_to_f32(gb);
    const uint16_t ab = f32_to_bf16(1.0f / (1.0f + expf(-gv)));
    return f32_to_bf16(bf16_to_f32(ab) * bf16_to_f32(xb));
}

/* Load one 16-key step (4 physical pages in blk_id[0..3], per-query validity mask my_mask)
 * and accumulate QK -> online softmax -> PV into acc[16], m_ref, l_i.
 * No LDS, no barriers. */
__device__ __forceinline__ void qsa_step_16keys(
    const uint8_t* __restrict__ kv_head, long kv_block_stride, int n_blocks,
    const int (&blk_id)[4], uint32_t my_mask, uint32_t stored_values,
    float mul, float vboost,
    const v8hf (&qf)[16], v8f (&acc)[16], float& m_ref, float& l_i,
    int c, int h)
{
    /* Guard block indices against negative sentinels or OOB block IDs: clamp invalid entries to
     * block 0 and clear their 4-key mask bits so softmax ignores them with zero divergence. */
    int safe_blk[4];
    uint32_t valid_blks = 0u;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int bid = blk_id[b];
        const bool ok = (bid >= 0 && bid < n_blocks);
        safe_blk[b] = ok ? bid : 0;
        if (ok) valid_blks |= (0xFu << (4 * b));
    }
    my_mask &= valid_blks;
    stored_values &= valid_blks;

    /* Key pointer for QK: lane (c, h) reads key c, dims 16*t + 8*h .. +7. */
    const uint8_t* kptr = kv_head + (size_t)safe_blk[c >> 2] * kv_block_stride
                        + (size_t)(c & 3) * kRowBytes;

    /* Load f16 k_scale and v_scale for key c (bytes 512..515, 4-byte aligned), guarded by
     * stored_values so unwritten tail slots on recycled pages never inject NaN/Inf scales. */
    const uint32_t sv = ((stored_values >> c) & 1u) ? *(const uint32_t*)(kptr + 2 * kHeadDim) : 0u;
    const float ks_c  = (float)__builtin_bit_cast(_Float16, (uint16_t)(sv & 0xFFFFu));
    const float vs_c  = (float)__builtin_bit_cast(_Float16, (uint16_t)(sv >> 16));

    /* Broadcast all 16 keys' scales into SGPRs (zero VGPRs, zero LDS). */
    float ks_s[16], vs_s[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        ks_s[i] = __uint_as_float((uint32_t)__builtin_amdgcn_readlane((int)__float_as_uint(ks_c), i));
        vs_s[i] = __uint_as_float((uint32_t)__builtin_amdgcn_readlane((int)__float_as_uint(vs_c), i));
    }

    /* QK: 2-ahead int8 prefetch in registers -> f16 unpack -> 16x16x16 f16 WMMA (zero spills). */
    v8f s = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint2 k_pre[2];
    k_pre[0] = *(const uint2*)(kptr + 8 * h);
    k_pre[1] = *(const uint2*)(kptr + 16 + 8 * h);

#pragma unroll
    for (int g = 0; g < 16; g += 2) {
        uint2 k_nxt[2];
        if (g + 2 < 16) {
            k_nxt[0] = *(const uint2*)(kptr + 16 * (g + 2) + 8 * h);
            k_nxt[1] = *(const uint2*)(kptr + 16 * (g + 3) + 8 * h);
        }
        v8hf kb[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t w4[4];
            i8x8_to_f16x4w_noscale(k_pre[j], w4);
            kb[j] = DT16<1>::mk(make_uint2(w4[0], w4[1]), make_uint2(w4[2], w4[3]));
        }
        sched_barrier();
        s = DT16<1>::wmma(kb[0], qf[g + 0], s);
        s = DT16<1>::wmma(kb[1], qf[g + 1], s);
        if (g + 2 < 16) {
            k_pre[0] = k_nxt[0];
            k_pre[1] = k_nxt[1];
        }
    }

    /* Apply k_scale * scale * log2e and per-query validity mask. */
    const uint32_t half_mask = (h == 0) ? (my_mask & 0xFFu) : ((my_mask >> 8) & 0xFFu);
    float sc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float kse = ((h == 0) ? ks_s[e] : ks_s[8 + e]) * mul;
        sc[e] = ((half_mask >> e) & 1u) ? (s[e] * kse) : -INFINITY;
    }

    /* Online softmax (exact rescale whenever smax > m_ref so p_raw <= 1.0f always). */
    float smax = sc[0];
#pragma unroll
    for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);

    if (wave_any(smax > m_ref)) {
        const float rmax  = fmaxf(smax, swap16(smax));
        const float mnew  = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
        const float alpha = ex2(m_ref - mnew);
#pragma unroll
        for (int dt = 0; dt < 16; ++dt)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
        l_i *= alpha;
        m_ref = mnew;
    }

    /* Compute p_raw -> l_i, and fold (128 * v_scale) into f16 P fragment for PV WMMA.
     * Guard masked slots so uninitialized NaN/Inf v_scale bytes in partial tail pages never poison pv. */
    float pv[8];
    float lsum = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const bool ok   = ((half_mask >> e) & 1u) != 0u;
        const float p   = ok ? ex2(sc[e] - m_ref) : 0.0f;
        const float vse = ((h == 0) ? vs_s[e] : vs_s[8 + e]) * vboost;
        lsum += p;
        pv[e] = ok ? (p * vse) : 0.0f;
    }
    l_i += lsum;

    /* Round pv to f16 with RNE rather than RTZ so pv does not shrink systematically below fp32 l_i. */
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    uint32_t pw[4];
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
        const h2 p2 = { (_Float16)pv[e], (_Float16)pv[e + 1] };
        pw[e >> 1] = __builtin_bit_cast(uint32_t, p2);
    }
    const v8hf pf = DT16<1>::mk(make_uint2(pw[0], pw[1]), make_uint2(pw[2], pw[3]));

    /* PV: 8x load_tr_b128 directly from global int8 V cache (ZERO LDS, ZERO shuffles).
     * Group (h, c>=8) loads keys (8*h + 0..7) at V offset (32*p + (c>=8 ? 16 : 0)). */
    const int v_key = 8 * h + (c & 7);
    const uint8_t* vptr = kv_head + (size_t)safe_blk[v_key >> 2] * kv_block_stride
                        + (size_t)(v_key & 3) * kRowBytes
                        + kHeadDim + ((c & 8) ? 16 : 0);

    v8s tr0 = load_tr_b128(vptr);
    v8s tr1 = load_tr_b128(vptr + 32);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        v8s tr_cur = (p & 1) ? tr1 : tr0;
        if (p + 2 < 8) {
            if (p & 1) tr1 = load_tr_b128(vptr + 32 * (p + 2));
            else       tr0 = load_tr_b128(vptr + 32 * (p + 2));
        }
        v8hf vf_even, vf_odd;
        unpack_vtr_i8(tr_cur, &vf_even, &vf_odd);
        acc[2 * p + 0] = DT16<1>::wmma(vf_even, pf, acc[2 * p + 0]);
        acc[2 * p + 1] = DT16<1>::wmma(vf_odd,  pf, acc[2 * p + 1]);
    }
}

/* Fused epilogue on the paired-row WMMA register layout:
 * For query row c: lane (c, h) holds dims 32*p + 16*h + 2*e (acc[2*p][e]) and +2*e+1 (acc[2*p+1][e]).
 * Applies inv_l, sigmoid gate, writes bf16 out, runs unnormalized 128-wide FWHT in registers
 * (only 1 cross-lane swap16 stage), computes group scale, and writes int8 q8 + f32 q8_s. */
__device__ __forceinline__ void qsa_pair_epilogue(
    const QsaAttnArgs& a, const v8f (&acc)[16], float l_i,
    int tok, int qhead, bool valid_row, int h)
{
    const float l_tot = l_i + swap16(l_i);
    const float inv_l = (l_tot > 0.0f) ? (1.0f / (kVBoost * l_tot)) : 0.0f;
    const size_t job  = (size_t)tok * a.q_heads + qhead;

    /* Process 2 groups of 128 dims sequentially to keep VGPR peak minimal. */
#pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
        const int d0 = grp * 128;
        float v[4][16];

        /* 1. Normalize, round to bf16, apply sigmoid gate, store bf16 out. */
#pragma unroll
        for (int pr = 0; pr < 4; ++pr) {
            const int d_sub = d0 + 32 * pr + 16 * h;
            uint16_t gw[16];
            if (valid_row) {
                const uint16_t* gp = a.gate + job * a.g_ld + d_sub;
                const uint4 g0 = *(const uint4*)(gp + 0);
                const uint4 g1 = *(const uint4*)(gp + 8);
                *(uint4*)(gw + 0) = g0;
                *(uint4*)(gw + 8) = g1;
            } else {
#pragma unroll
                for (int k = 0; k < 16; ++k) gw[k] = 0;
            }

            uint16_t ow[16];
            const v8f ae = acc[grp * 8 + 2 * pr + 0];
            const v8f ao = acc[grp * 8 + 2 * pr + 1];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint16_t be = f32_to_bf16(ae[e] * inv_l);
                const uint16_t bo = f32_to_bf16(ao[e] * inv_l);
                const uint16_t ge = qsa_gq_gate(gw[2 * e + 0], be);
                const uint16_t go = qsa_gq_gate(gw[2 * e + 1], bo);
                ow[2 * e + 0] = ge;
                ow[2 * e + 1] = go;
                v[pr][2 * e + 0] = bf16_to_f32(ge);
                v[pr][2 * e + 1] = bf16_to_f32(go);
            }
            if (valid_row) {
                uint16_t* op = a.out + job * kHeadDim + d_sub;
                *(uint4*)(op + 0) = *(const uint4*)(ow + 0);
                *(uint4*)(op + 8) = *(const uint4*)(ow + 8);
            }
        }

        /* 2. Exact unnormalized 128-wide FWHT across dims d0..d0+127 (ascending stride 1..64). */
        /* Stages 1, 2, 4, 8: local within each v[pr][0..15]. */
#pragma unroll
        for (int pr = 0; pr < 4; ++pr) {
#pragma unroll
            for (int st = 1; st <= 8; st <<= 1) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if ((j & st) == 0) {
                        const float x0 = v[pr][j], x1 = v[pr][j + st];
                        v[pr][j]      = x0 + x1;
                        v[pr][j + st] = x0 - x1;
                    }
                }
            }
        }
        /* Stage 16: cross-half butterfly between h=0 and h=1 (all 32 lanes unconditional). */
        {
            const uint32_t sm = h ? 0x80000000u : 0u;
#pragma unroll
            for (int pr = 0; pr < 4; ++pr) {
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float o = r4d_xor_lane<16>(v[pr][k]);
                    v[pr][k] = __uint_as_float(__float_as_uint(v[pr][k]) ^ sm) + o;
                }
            }
        }
        /* Stage 32: local between pr=(0,1) and pr=(2,3). */
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float a0 = v[0][k], a1 = v[1][k];
            v[0][k] = a0 + a1; v[1][k] = a0 - a1;
            const float b0 = v[2][k], b1 = v[3][k];
            v[2][k] = b0 + b1; v[3][k] = b0 - b1;
        }
        /* Stage 64: local between pr=(0,2) and pr=(1,3). */
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float a0 = v[0][k], a2 = v[2][k];
            v[0][k] = a0 + a2; v[2][k] = a0 - a2;
            const float a1 = v[1][k], a3 = v[3][k];
            v[1][k] = a1 + a3; v[3][k] = a1 - a3;
        }

        /* 3. Group absmax across all 128 dims (local max + 1x swap16). */
        float m = 0.0f;
#pragma unroll
        for (int pr = 0; pr < 4; ++pr)
#pragma unroll
            for (int k = 0; k < 16; ++k) m = fmaxf(m, fabsf(v[pr][k]));
        m = fmaxf(m, r4d_xor_lane<16>(m));

        const float sc  = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 1.0f;
        const float inv = 1.0f / sc;

        /* 4. Store f32 scale (once per group) and coalesced 16-byte int8 codes. */
        if (valid_row) {
            if (h == 0) a.q8_s[job * a.s_ld + grp] = sc;
#pragma unroll
            for (int pr = 0; pr < 4; ++pr) {
                const int d_sub = d0 + 32 * pr + 16 * h;
                const uint32_t p0 = q8_pack4<true>(v[pr][0],  v[pr][1],  v[pr][2],  v[pr][3],  inv);
                const uint32_t p1 = q8_pack4<true>(v[pr][4],  v[pr][5],  v[pr][6],  v[pr][7],  inv);
                const uint32_t p2 = q8_pack4<true>(v[pr][8],  v[pr][9],  v[pr][10], v[pr][11], inv);
                const uint32_t p3 = q8_pack4<true>(v[pr][12], v[pr][13], v[pr][14], v[pr][15], inv);
                uint8_t* qp = a.q8 + job * a.q_ld + d_sub;
                *(uint2*)(qp + 0) = make_uint2(p0, p1);
                *(uint2*)(qp + 8) = make_uint2(p2, p3);
            }
        }
    }
}

/* ============================================================================
 * Kernel 1: Zero-LDS BQ=2 paired-row sparse QSA prefill kernel (num_seqs >= 32)
 * Grid: (ceil(num_seqs / (2 * kPairWaves)), kv_heads, 1), Block: kPairWaves * 32
 * ============================================================================ */
__global__ __launch_bounds__(kPairWaves * 32)
void r4d_attn_qsa_pair_ghq_i8_kernel(const QsaAttnArgs a) {
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int c     = lane & 15;
    const int h     = lane >> 4;
    const int kvh   = __builtin_amdgcn_readfirstlane((int)blockIdx.y);
    const int pair  = __builtin_amdgcn_readfirstlane((int)blockIdx.x * kPairWaves + warp);
    const int r0    = 2 * pair;
    const int r1    = r0 + 1;
    if (r0 >= a.num_seqs) return;

    const bool has1 = (r1 < a.num_seqs);
    const int max_seq = a.max_blocks * kBlockSize;
    const int raw0  = __builtin_amdgcn_readfirstlane(a.seqused[r0]);
    const int raw1  = has1 ? __builtin_amdgcn_readfirstlane(a.seqused[r1]) : 0;
    const int ctx0  = raw0 < 0 ? 0 : (raw0 > max_seq ? max_seq : raw0);
    const int ctx1  = raw1 < 0 ? 0 : (raw1 > max_seq ? max_seq : raw1);

    const int qi    = c >> 3;           /* 0 for r0, 1 for r1 */
    const int hi    = c & 7;            /* 0..7 GQA head index */
    const int qhead = kvh * kGqa + hi;
    const int tok   = (qi == 0) ? r0 : (has1 ? r1 : r0);
    const bool valid_row = (qi == 0) ? true : has1;

    /* Load Q into 16 f16x8 WMMA fragments (64 VGPRs). */
    v8hf qf[16];
    {
        const uint16_t* qp = a.q + ((size_t)tok * a.q_heads + qhead) * kHeadDim;
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const uint4 u = *(const uint4*)(qp + 16 * t + 8 * h);
            qf[t] = DT16<1>::mk(
                make_uint2(DT16<1>::from_bf16w(u.x), DT16<1>::from_bf16w(u.y)),
                make_uint2(DT16<1>::from_bf16w(u.z), DT16<1>::from_bf16w(u.w)));
        }
    }

    v8f acc[16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt)
        acc[dt] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_ref = -3.0e38f;
    float l_i   = 0.0f;

    const int nb0   = (ctx0 > 0) ? (ctx0 >> 2) : 0;
    const int tail0 = (ctx0 > 0) ? (ctx0 & 3)  : 0;
    const int nb1   = (ctx1 > 0) ? (ctx1 >> 2) : 0;
    const int tail1 = (ctx1 > 0) ? (ctx1 & 3)  : 0;

    if (nb0 > 0 || nb1 > 0 || tail0 > 0 || tail1 > 0) {
        const int32_t* bt0 = a.bt + (size_t)r0 * a.max_blocks;
        const int32_t* bt1 = has1 ? (a.bt + (size_t)r1 * a.max_blocks) : bt0;
        const uint8_t* kv_head = a.kv + (size_t)kvh * a.kv_head_stride;

        const float kdesc = a.k_descale ? a.k_descale[tok * a.kv_heads + kvh] : 1.0f;
        const float vdesc = a.v_descale ? a.v_descale[tok * a.kv_heads + kvh] : 1.0f;
        const float mul    = a.scale * kdesc * kLog2E;
        const float vboost = kVBoost * vdesc;

        /* Wave32 register-cached symmetric lockstep merge over complete 4-token blocks.
         * Each wave caches 32 upcoming block IDs from bt0 and bt1 across its 32 lanes (2 VGPRs),
         * refilling once every >= 16 consumed blocks with a single coalesced 128-byte load.
         * Lookahead across 13..31 upcoming blocks on both lists executes in 2 __ballot + __ffs
         * instructions with zero inner-loop memory loads, zero branches, and zero LDS. */
        int i0 = 0, i1 = 0;
        int base0 = 0, base1 = 0;
        int w0 = (lane < nb0) ? bt0[lane] : -1;
        int w1 = (lane < nb1) ? bt1[lane] : -2;
        while (i0 < nb0 || i1 < nb1) {
            if (i0 - base0 >= 16 && i0 < nb0) {
                base0 = i0;
                w0 = (base0 + lane < nb0) ? bt0[base0 + lane] : -1;
            }
            if (i1 - base1 >= 16 && i1 < nb1) {
                base1 = i1;
                w1 = (base1 + lane < nb1) ? bt1[base1 + lane] : -2;
            }
            int blk_id[4];
            uint32_t m0 = 0u, m1 = 0u;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (i0 < nb0 && i1 < nb1) {
                    const int off0 = i0 - base0;
                    const int off1 = i1 - base1;
                    const int p0 = __builtin_amdgcn_readlane(w0, off0);
                    const int p1 = __builtin_amdgcn_readlane(w1, off1);
                    if (p0 == p1) {
                        blk_id[b] = p0;
                        m0 |= (0xFu << (4 * b));
                        m1 |= (0xFu << (4 * b));
                        ++i0;
                        ++i1;
                    } else {
                        const uint32_t hit1 = (uint32_t)__ballot(
                            lane > off1 && (base1 + lane) < nb1 && w1 == p0);
                        const uint32_t hit0 = (uint32_t)__ballot(
                            lane > off0 && (base0 + lane) < nb0 && w0 == p1);
                        const int d1 = hit1 ? (__ffs((int)hit1) - 1 - off1) : 64;
                        const int d0 = hit0 ? (__ffs((int)hit0) - 1 - off0) : 64;
                        if ((d1 < 64 && d1 <= d0) || (d1 == 64 && d0 == 64 && i0 > i1)) {
                            blk_id[b] = p1;
                            m1 |= (0xFu << (4 * b));
                            ++i1;
                        } else {
                            blk_id[b] = p0;
                            m0 |= (0xFu << (4 * b));
                            ++i0;
                        }
                    }
                } else if (i0 < nb0) {
                    blk_id[b] = __builtin_amdgcn_readlane(w0, i0 - base0);
                    m0 |= (0xFu << (4 * b));
                    ++i0;
                } else if (i1 < nb1) {
                    blk_id[b] = __builtin_amdgcn_readlane(w1, i1 - base1);
                    m1 |= (0xFu << (4 * b));
                    ++i1;
                } else {
                    blk_id[b] = blk_id[0];
                }
            }
            const uint32_t my_mask = (qi == 0) ? m0 : m1;
            qsa_step_16keys(kv_head, a.kv_block_stride, a.n_blocks, blk_id, my_mask, m0 | m1,
                            mul, vboost, qf, acc, m_ref, l_i, c, h);
        }

        /* Optional partial tail pages (0..3 valid slots each). */
        if (tail0 > 0 || tail1 > 0) {
            int blk_id[4];
            uint32_t m0 = 0u, m1 = 0u;
            if (tail0 > 0 && tail1 > 0) {
                const int tp0 = bt0[nb0];
                const int tp1 = bt1[nb1];
                if (tp0 == tp1) {
                    blk_id[0] = tp0; blk_id[1] = tp0; blk_id[2] = tp0; blk_id[3] = tp0;
                    m0 = (1u << tail0) - 1u;
                    m1 = (1u << tail1) - 1u;
                } else {
                    blk_id[0] = tp0; blk_id[1] = tp1; blk_id[2] = tp0; blk_id[3] = tp0;
                    m0 = (1u << tail0) - 1u;
                    m1 = ((1u << tail1) - 1u) << 4;
                }
            } else if (tail0 > 0) {
                const int tp0 = bt0[nb0];
                blk_id[0] = tp0; blk_id[1] = tp0; blk_id[2] = tp0; blk_id[3] = tp0;
                m0 = (1u << tail0) - 1u;
            } else {
                const int tp1 = bt1[nb1];
                blk_id[0] = tp1; blk_id[1] = tp1; blk_id[2] = tp1; blk_id[3] = tp1;
                m1 = (1u << tail1) - 1u;
            }
            const uint32_t my_mask = (qi == 0) ? m0 : m1;
            qsa_step_16keys(kv_head, a.kv_block_stride, a.n_blocks, blk_id, my_mask, m0 | m1,
                            mul, vboost, qf, acc, m_ref, l_i, c, h);
        }
    }

    qsa_pair_epilogue(a, acc, l_i, tok, qhead, valid_row, h);
}

/* ============================================================================
 * Kernel 1b: Zero-LDS BQ=4 quad-row sparse QSA prefill kernel (gqa=4, num_seqs >= 32)
 * Grid: (ceil(ceil(num_seqs / 4) / kPairWaves), kv_heads, 1), Block: kPairWaves * 32
 * ============================================================================ */
__global__ __launch_bounds__(kPairWaves * 32)
void r4d_attn_qsa_quad_ghq_i8_kernel(const QsaAttnArgs a) {
    constexpr int kGqa4 = 4;
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int c     = lane & 15;
    const int h     = lane >> 4;
    const int kvh   = __builtin_amdgcn_readfirstlane((int)blockIdx.y);
    const int quad  = __builtin_amdgcn_readfirstlane((int)blockIdx.x * kPairWaves + warp);
    const int r0    = 4 * quad;
    if (r0 >= a.num_seqs) return;

    const int rem_seqs = a.num_seqs - r0;
    const bool has1 = (rem_seqs > 1);
    const bool has2 = (rem_seqs > 2);
    const bool has3 = (rem_seqs > 3);
    const int max_seq = a.max_blocks * kBlockSize;
    const int raw0  = __builtin_amdgcn_readfirstlane(a.seqused[r0]);
    const int raw1  = has1 ? __builtin_amdgcn_readfirstlane(a.seqused[r0 + 1]) : 0;
    const int raw2  = has2 ? __builtin_amdgcn_readfirstlane(a.seqused[r0 + 2]) : 0;
    const int raw3  = has3 ? __builtin_amdgcn_readfirstlane(a.seqused[r0 + 3]) : 0;
    const int ctx0  = raw0 < 0 ? 0 : (raw0 > max_seq ? max_seq : raw0);
    const int ctx1  = raw1 < 0 ? 0 : (raw1 > max_seq ? max_seq : raw1);
    const int ctx2  = raw2 < 0 ? 0 : (raw2 > max_seq ? max_seq : raw2);
    const int ctx3  = raw3 < 0 ? 0 : (raw3 > max_seq ? max_seq : raw3);

    const int qi    = c >> 2;           /* 0..3 query row within quad */
    const int hi    = c & 3;            /* 0..3 GQA head index */
    const int qhead = kvh * kGqa4 + hi;
    const bool valid_row = (qi < rem_seqs);
    const int tok   = valid_row ? (r0 + qi) : r0;

    /* Load Q into 16 f16x8 WMMA fragments (64 VGPRs). */
    v8hf qf[16];
    {
        const uint16_t* qp = a.q + ((size_t)tok * a.q_heads + qhead) * kHeadDim;
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const uint4 u = *(const uint4*)(qp + 16 * t + 8 * h);
            qf[t] = DT16<1>::mk(
                make_uint2(DT16<1>::from_bf16w(u.x), DT16<1>::from_bf16w(u.y)),
                make_uint2(DT16<1>::from_bf16w(u.z), DT16<1>::from_bf16w(u.w)));
        }
    }

    v8f acc[16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt)
        acc[dt] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_ref = -3.0e38f;
    float l_i   = 0.0f;

    const int nb0   = (ctx0 > 0) ? (ctx0 >> 2) : 0;
    const int tail0 = (ctx0 > 0) ? (ctx0 & 3)  : 0;
    const int nb1   = (ctx1 > 0) ? (ctx1 >> 2) : 0;
    const int tail1 = (ctx1 > 0) ? (ctx1 & 3)  : 0;
    const int nb2   = (ctx2 > 0) ? (ctx2 >> 2) : 0;
    const int tail2 = (ctx2 > 0) ? (ctx2 & 3)  : 0;
    const int nb3   = (ctx3 > 0) ? (ctx3 >> 2) : 0;
    const int tail3 = (ctx3 > 0) ? (ctx3 & 3)  : 0;

    if (nb0 > 0 || nb1 > 0 || nb2 > 0 || nb3 > 0 ||
        tail0 > 0 || tail1 > 0 || tail2 > 0 || tail3 > 0) {
        const int32_t* bt0 = a.bt + (size_t)r0 * a.max_blocks;
        const int32_t* bt1 = has1 ? (a.bt + (size_t)(r0 + 1) * a.max_blocks) : bt0;
        const int32_t* bt2 = has2 ? (a.bt + (size_t)(r0 + 2) * a.max_blocks) : bt0;
        const int32_t* bt3 = has3 ? (a.bt + (size_t)(r0 + 3) * a.max_blocks) : bt0;
        const uint8_t* kv_head = a.kv + (size_t)kvh * a.kv_head_stride;

        const float kdesc = a.k_descale ? a.k_descale[tok * a.kv_heads + kvh] : 1.0f;
        const float vdesc = a.v_descale ? a.v_descale[tok * a.kv_heads + kvh] : 1.0f;
        const float mul    = a.scale * kdesc * kLog2E;
        const float vboost = kVBoost * vdesc;

        /* Wave32 register-cached 4-way lockstep merge over complete 4-token blocks.
         * Caches 32 upcoming block IDs per query row across the 32 lanes (4 VGPRs total),
         * refilling once every >= 16 consumed blocks. Fast path handles 4-way equal pages in
         * SALU; divergent steps use __ballot lookahead to re-sync shared pages across all 4 rows. */
        int i0 = 0, i1 = 0, i2 = 0, i3 = 0;
        int base0 = 0, base1 = 0, base2 = 0, base3 = 0;
        int w0 = (lane < nb0) ? bt0[lane] : -1;
        int w1 = (lane < nb1) ? bt1[lane] : -2;
        int w2 = (lane < nb2) ? bt2[lane] : -3;
        int w3 = (lane < nb3) ? bt3[lane] : -4;

        while (i0 < nb0 || i1 < nb1 || i2 < nb2 || i3 < nb3) {
            if (i0 - base0 >= 16 && i0 < nb0) {
                base0 = i0;
                w0 = (base0 + lane < nb0) ? bt0[base0 + lane] : -1;
            }
            if (i1 - base1 >= 16 && i1 < nb1) {
                base1 = i1;
                w1 = (base1 + lane < nb1) ? bt1[base1 + lane] : -2;
            }
            if (i2 - base2 >= 16 && i2 < nb2) {
                base2 = i2;
                w2 = (base2 + lane < nb2) ? bt2[base2 + lane] : -3;
            }
            if (i3 - base3 >= 16 && i3 < nb3) {
                base3 = i3;
                w3 = (base3 + lane < nb3) ? bt3[base3 + lane] : -4;
            }

            int b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            uint32_t m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
#pragma nounroll
            for (int b = 0; b < 4; ++b) {
                const bool a0 = (i0 < nb0);
                const bool a1 = (i1 < nb1);
                const bool a2 = (i2 < nb2);
                const bool a3 = (i3 < nb3);
                int chosen = b0;
                if (a0 || a1 || a2 || a3) {
                    const int off0 = i0 - base0;
                    const int off1 = i1 - base1;
                    const int off2 = i2 - base2;
                    const int off3 = i3 - base3;
                    const int p0 = a0 ? __builtin_amdgcn_readlane(w0, off0) : -1;
                    const int p1 = a1 ? __builtin_amdgcn_readlane(w1, off1) : -2;
                    const int p2 = a2 ? __builtin_amdgcn_readlane(w2, off2) : -3;
                    const int p3 = a3 ? __builtin_amdgcn_readlane(w3, off3) : -4;
                    const uint32_t mb = 0xFu << (4 * b);

                    if (a0 && a1 && a2 && a3 && p0 == p1 && p0 == p2 && p0 == p3) {
                        chosen = p0;
                        m0 |= mb; m1 |= mb; m2 |= mb; m3 |= mb;
                        ++i0; ++i1; ++i2; ++i3;
                    } else {
                        /* Deduplicate current heads and pick an unblocked candidate in at most
                         * one combined __ballot per unique head (typically 1 __ballot total). */
                        const int cnt0 = a0 ? (1 + (a1 && p1 == p0) + (a2 && p2 == p0) + (a3 && p3 == p0)) : 0;
                        const int cnt1 = (a1 && (!a0 || p1 != p0)) ? (1 + (a2 && p2 == p1) + (a3 && p3 == p1)) : 0;
                        const int cnt2 = (a2 && (!a0 || p2 != p0) && (!a1 || p2 != p1)) ? (1 + (a3 && p3 == p2)) : 0;
                        const int cnt3 = (a3 && (!a0 || p3 != p0) && (!a1 || p3 != p1) && (!a2 || p3 != p2)) ? 1 : 0;
                        const int n_uniq = (cnt0 > 0) + (cnt1 > 0) + (cnt2 > 0) + (cnt3 > 0);

                        if (n_uniq == 1) {
                            chosen = (cnt0 > 0) ? p0 : (cnt1 > 0) ? p1 : (cnt2 > 0) ? p2 : p3;
                        } else {
                            auto is_blocked = [&](int cand) -> bool {
                                const bool hit =
                                    (a0 && p0 != cand && lane > off0 && (base0 + lane) < nb0 && w0 == cand) ||
                                    (a1 && p1 != cand && lane > off1 && (base1 + lane) < nb1 && w1 == cand) ||
                                    (a2 && p2 != cand && lane > off2 && (base2 + lane) < nb2 && w2 == cand) ||
                                    (a3 && p3 != cand && lane > off3 && (base3 + lane) < nb3 && w3 == cand);
                                return __ballot(hit) != 0;
                            };
                            /* Check minority/divergent heads (cnt == 1) first so a single diverged
                             * list catches up in 1 __ballot and re-syncs all 4 lists immediately. */
                            bool found = false;
                            if (!found && cnt0 == 1 && !is_blocked(p0)) { chosen = p0; found = true; }
                            if (!found && cnt1 == 1 && !is_blocked(p1)) { chosen = p1; found = true; }
                            if (!found && cnt2 == 1 && !is_blocked(p2)) { chosen = p2; found = true; }
                            if (!found && cnt3 == 1 && !is_blocked(p3)) { chosen = p3; found = true; }
                            if (!found && cnt0 > 1  && !is_blocked(p0)) { chosen = p0; found = true; }
                            if (!found && cnt1 > 1  && !is_blocked(p1)) { chosen = p1; found = true; }
                            if (!found && cnt2 > 1  && !is_blocked(p2)) { chosen = p2; found = true; }
                            if (!found) {
                                /* Cycle fallback: advance the active list furthest behind. */
                                int best_idx = 0x7fffffff;
                                if (a0 && i0 < best_idx) { best_idx = i0; chosen = p0; }
                                if (a1 && i1 < best_idx) { best_idx = i1; chosen = p1; }
                                if (a2 && i2 < best_idx) { best_idx = i2; chosen = p2; }
                                if (a3 && i3 < best_idx) { best_idx = i3; chosen = p3; }
                            }
                        }
                        if (a0 && p0 == chosen) { m0 |= mb; ++i0; }
                        if (a1 && p1 == chosen) { m1 |= mb; ++i1; }
                        if (a2 && p2 == chosen) { m2 |= mb; ++i2; }
                        if (a3 && p3 == chosen) { m3 |= mb; ++i3; }
                    }
                }
                if (b == 0)      b0 = chosen;
                else if (b == 1) b1 = chosen;
                else if (b == 2) b2 = chosen;
                else             b3 = chosen;
            }
            const int blk_id[4] = { b0, b1, b2, b3 };

            const uint32_t my_mask = (qi == 0) ? m0 : (qi == 1) ? m1 : (qi == 2) ? m2 : m3;
            qsa_step_16keys(kv_head, a.kv_block_stride, a.n_blocks, blk_id, my_mask,
                            m0 | m1 | m2 | m3, mul, vboost, qf, acc, m_ref, l_i, c, h);
        }

        /* Optional partial tail pages (0..3 valid slots each): up to 4 unique tail pages fit
         * in a single 16-key step without dynamic array indexing. */
        if (tail0 > 0 || tail1 > 0 || tail2 > 0 || tail3 > 0) {
            int b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            int u_cnt = 0;
            uint32_t m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
            auto add_tail = [&](int tail, const int32_t* bt, int nb, uint32_t& mq) {
                if (tail <= 0) return;
                const int tp = __builtin_amdgcn_readfirstlane(bt[nb]);
                int slot;
                if (u_cnt > 0 && b0 == tp)      slot = 0;
                else if (u_cnt > 1 && b1 == tp) slot = 1;
                else if (u_cnt > 2 && b2 == tp) slot = 2;
                else if (u_cnt > 3 && b3 == tp) slot = 3;
                else {
                    slot = u_cnt++;
                    if (slot == 0)      b0 = tp;
                    else if (slot == 1) b1 = tp;
                    else if (slot == 2) b2 = tp;
                    else                b3 = tp;
                }
                mq = ((1u << tail) - 1u) << (4 * slot);
            };
            add_tail(tail0, bt0, nb0, m0);
            add_tail(tail1, bt1, nb1, m1);
            add_tail(tail2, bt2, nb2, m2);
            add_tail(tail3, bt3, nb3, m3);
            const int blk_id[4] = {
                b0,
                (u_cnt > 1) ? b1 : b0,
                (u_cnt > 2) ? b2 : b0,
                (u_cnt > 3) ? b3 : b0,
            };
            const uint32_t my_mask = (qi == 0) ? m0 : (qi == 1) ? m1 : (qi == 2) ? m2 : m3;
            qsa_step_16keys(kv_head, a.kv_block_stride, a.n_blocks, blk_id, my_mask,
                            m0 | m1 | m2 | m3, mul, vboost, qf, acc, m_ref, l_i, c, h);
        }
    }

    qsa_pair_epilogue(a, acc, l_i, tok, qhead, valid_row, h);
}

/* ============================================================================
 * Host ABI parsing
 * ============================================================================ */
enum {
    AP_Q = 0, AP_KV, AP_BT, AP_SEQ, AP_KDS, AP_VDS, AP_CU, AP_OUT,
    AP_GQ_G, AP_GQ_Q, AP_GQ_S
};

static long long gq_row_pitch(const RadTensor* t, long long width) {
    if (!t || t->rank < 1) return -1;
    if (t->shape[t->rank - 1] != width) return r4d_contig(t) ? width : -1;
    if (t->stride[t->rank - 1] != 1) return -1;
    if (t->rank == 1) return width;
    for (int i = (int)t->rank - 2; i >= 1; --i)
        if (t->stride[i - 1] != t->shape[i] * t->stride[i]) return -1;
    return t->stride[t->rank - 2];
}

static int parse_qsa_args(const RadArgs* a, QsaAttnArgs* out) {
    const RadTensor* q   = r4d_opt(a, AP_Q);
    const RadTensor* kv  = r4d_opt(a, AP_KV);
    const RadTensor* bt  = r4d_opt(a, AP_BT);
    const RadTensor* su  = r4d_opt(a, AP_SEQ);
    const RadTensor* cu  = r4d_opt(a, AP_CU);
    const RadTensor* o   = r4d_opt(a, AP_OUT);
    const RadTensor* g   = r4d_opt(a, AP_GQ_G);
    const RadTensor* q8  = r4d_opt(a, AP_GQ_Q);
    const RadTensor* q8s = r4d_opt(a, AP_GQ_S);
    if (!q || !kv || !bt || !su || !o || !g || !q8 || !q8s) return RAD_E_INVAL;
    if (cu && cu->data) return RAD_E_UNSUPPORTED;

    if (q->dtype != RAD_BF16 || o->dtype != RAD_BF16 || g->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (q8->dtype != RAD_I8 || q8s->dtype != RAD_F32) return RAD_E_DTYPE;
    if (bt->dtype != RAD_I32 || su->dtype != RAD_I32) return RAD_E_DTYPE;

    const char* act = r4d_gets(a, "act");
    if (!act || std::strcmp(act, "sigmoid") != 0) return RAD_E_UNSUPPORTED;
    if (r4d_geti_or(a, "group", kGqGroup) != kGqGroup) return RAD_E_SHAPE;
    if (r4d_geti_or(a, "window", 0) != 0) return RAD_E_UNSUPPORTED;

    if (q->rank < 2 || o->rank < 2 || bt->rank != 2 || su->rank < 1 || kv->rank != 4)
        return RAD_E_SHAPE;

    const long long total_q  = q->shape[0];
    const long long num_seqs = bt->shape[0];
    if (num_seqs <= 0 || total_q != num_seqs) return RAD_E_SHAPE;
    if (r4d_numel(q) % (total_q * kHeadDim) != 0) return RAD_E_SHAPE;
    const long long q_heads  = r4d_numel(q) / (total_q * kHeadDim);
    const long long kv_heads = kv->shape[1];
    if (kv_heads <= 0 || q_heads <= 0 || (q_heads % kv_heads) != 0) return RAD_E_SHAPE;
    const long long gqa = q_heads / kv_heads;
    if (gqa != 4 && gqa != 8) return RAD_E_SHAPE;
    const long long gqa_p = r4d_geti_or(a, "gqa", 0);
    if (gqa_p > 0 && gqa_p != gqa) return RAD_E_SHAPE;
    if (kv->shape[0] <= 0 || kv->shape[0] > 0x7FFFFFFFLL) return RAD_E_SHAPE;
    if (kv->shape[2] != kBlockSize || kv->shape[3] != kRowBytes) return RAD_E_SHAPE;
    if (kv->stride[3] != 1 || kv->stride[2] != kRowBytes) return RAD_E_STRIDE;
    if (!r4d_contig(q) || !r4d_contig(o) || !r4d_contig(bt) || !r4d_contig(su))
        return RAD_E_STRIDE;
    if (o->shape[0] != total_q || r4d_numel(o) != total_q * q_heads * kHeadDim)
        return RAD_E_SHAPE;
    if (su->shape[0] != num_seqs) return RAD_E_SHAPE;

    const long long rows = total_q * q_heads;
    const long long nkb  = kHeadDim / kGqGroup;
    if (r4d_numel(g) < rows * kHeadDim || r4d_numel(q8) < rows * kHeadDim ||
        r4d_numel(q8s) < rows * nkb)
        return RAD_E_SHAPE;

    const long long gp = gq_row_pitch(g, kHeadDim);
    const long long qp = gq_row_pitch(q8, kHeadDim);
    const long long sp = gq_row_pitch(q8s, nkb);
    if (gp < 0 || qp < 0 || sp < 0) return RAD_E_STRIDE;

    if (!r4d_aligned(q->data, 16) || !r4d_aligned(o->data, 16) || !r4d_aligned(kv->data, 16))
        return RAD_E_ALIGN;
    if ((r4d_addr(g) & 15) || (gp % 8) || (r4d_addr(q8) & 7) || (qp % 8))
        return RAD_E_STRIDE;
    if ((kv->stride[0] & 3) || (kv->stride[1] & 3)) return RAD_E_STRIDE;

    const RadTensor* kds = r4d_opt(a, AP_KDS);
    const RadTensor* vds = r4d_opt(a, AP_VDS);
    if (kds && kds->data) {
        if (kds->dtype != RAD_F32) return RAD_E_DTYPE;
        if (!r4d_contig(kds)) return RAD_E_STRIDE;
        if (r4d_numel(kds) < num_seqs * kv_heads) return RAD_E_SHAPE;
    }
    if (vds && vds->data) {
        if (vds->dtype != RAD_F32) return RAD_E_DTYPE;
        if (!r4d_contig(vds)) return RAD_E_STRIDE;
        if (r4d_numel(vds) < num_seqs * kv_heads) return RAD_E_SHAPE;
    }

    std::memset(out, 0, sizeof(*out));
    out->q               = (const uint16_t*)q->data;
    out->kv              = (const uint8_t*)kv->data;
    out->bt              = (const int32_t*)bt->data;
    out->seqused         = (const int32_t*)su->data;
    out->k_descale       = (kds && kds->data) ? (const float*)kds->data : nullptr;
    out->v_descale       = (vds && vds->data) ? (const float*)vds->data : nullptr;
    out->out             = (uint16_t*)o->data;
    out->gate            = (const uint16_t*)r4d_addr(g);
    out->q8              = (uint8_t*)r4d_addr(q8);
    out->q8_s            = (float*)r4d_addr(q8s);
    out->scratch         = a->scratch;
    out->kv_block_stride = (long)kv->stride[0];
    out->kv_head_stride  = (long)kv->stride[1];
    out->n_blocks        = (int)kv->shape[0];
    out->num_seqs        = (int)num_seqs;
    out->q_heads         = (int)q_heads;
    out->kv_heads        = (int)kv_heads;
    out->gqa             = (int)gqa;
    out->max_blocks      = (int)bt->shape[1];
    const long long mc   = r4d_geti_or(a, "max_ctx", 0);
    out->max_ctx         = (int)(mc > 0 ? mc : (long long)out->max_blocks * kBlockSize);
    out->g_ld            = (unsigned)gp;
    out->q_ld            = (unsigned)qp;
    out->s_ld            = (unsigned)sp;
    out->scale           = (float)r4d_getf(a, "scale", 1.0 / std::sqrt((double)kHeadDim));
    return RAD_OK;
}

}  /* namespace */

extern "C" int r4d_try_attn_qsa_pair_ghq_i8(const RadArgs* a, RadStream stream) {
    QsaAttnArgs r;
    const int rc = parse_qsa_args(a, &r);
    if (rc != RAD_OK) return RAD_E_UNSUPPORTED;
    if (r.num_seqs < kPairMinSeqs) return RAD_E_UNSUPPORTED;

    if (r.gqa == 4) {
        const uint32_t quads = (uint32_t)((r.num_seqs + 3) / 4);
        const uint32_t gx0   = (quads + kPairWaves - 1) / kPairWaves;
        const uint32_t gx    = r4d_cliff_rows(gx0, (uint32_t)r.kv_heads, kPairWaves);
        hipLaunchKernelGGL(r4d_attn_qsa_quad_ghq_i8_kernel,
                           dim3(gx, (unsigned)r.kv_heads, 1),
                           dim3(kPairWaves * 32), 0, (hipStream_t)stream, r);
    } else {
        const uint32_t pairs = (uint32_t)((r.num_seqs + 1) / 2);
        const uint32_t gx0   = (pairs + kPairWaves - 1) / kPairWaves;
        const uint32_t gx    = r4d_cliff_rows(gx0, (uint32_t)r.kv_heads, kPairWaves);
        hipLaunchKernelGGL(r4d_attn_qsa_pair_ghq_i8_kernel,
                           dim3(gx, (unsigned)r.kv_heads, 1),
                           dim3(kPairWaves * 32), 0, (hipStream_t)stream, r);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
