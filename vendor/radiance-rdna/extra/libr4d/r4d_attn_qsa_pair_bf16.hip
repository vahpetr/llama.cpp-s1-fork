/* r4d_attn_qsa_pair_bf16.hip -- Zero-LDS multi-row sparse QSA prefill fast path with fused
 * sigmoid output gate, 128-wide FWHT, and symmetric int8 quantisation (attn_paged_gate_had_quant)
 * for RDNA 4 (gfx12xx): head_dim=256, gqa in {4, 8}, block_size=4, q_len=1, kv_dtype=bf16,
 * group=128.
 *
 * Sparse QSA prefill (num_seqs >= 32, unchained):
 *   - gqa=8 (TP1/TP2): BQ=2 pairs consecutive query rows (r0, r1) across 8 GQA heads = 16 Q rows
 *     per wave32 (100% 16x16x16 WMMA fill, vs 50% in M=1 split-KV decode).
 *   - gqa=4 (TP4): BQ=4 packs 4 consecutive query rows (r0..r3) across 4 GQA heads = 16 Q rows
 *     per wave32 (100% 16x16x16 WMMA fill, vs 25% in M=1 split-KV decode, 4x KV HBM reuse).
 *   - Inline wave32 register-cached lockstep merge (__ballot over 32 cached block IDs per list)
 *     deduplicates shared 4-token KV pages for any physical page ID ordering with 0 B LDS
 *     and 0 extra launches.
 *   - Native bf16 WMMA zero-LDS K/V path: Q and K load directly as bf16 fragments (zero unpack,
 *     zero bf16->f16 loss); V uses 16x global_load_tr_b128 directly into transposed bf16 WMMA
 *     A-fragments (zero unpack, zero shuffles, zero LDS); lazy softmax (GROW = 60 octaves)
 *     eliminates per-step accumulator rescales.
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
constexpr int kRowElems    = 2 * kHeadDim;       /* 512 bf16: 256 K, 256 V (1024 bytes) */
constexpr int kGqGroup     = 128;
constexpr int kPairMinSeqs = 32;
constexpr int kPairWaves   = 4;                  /* 4 waves = 128 threads = 8/16 query rows / WG */
constexpr float kLog2E     = 1.4426950408889634f;

struct QsaAttnBf16Args {
    const uint16_t* q;
    const uint16_t* kv;
    const int32_t*  bt;
    const int32_t*  seqused;
    const float*    k_descale;
    const float*    v_descale;
    uint16_t*       out;
    const uint16_t* gate;
    uint8_t*        q8;
    float*          q8_s;
    long            kv_block_stride;             /* in uint16_t elements */
    long            kv_head_stride;              /* in uint16_t elements */
    int             n_blocks;
    int             num_seqs;
    int             q_heads;
    int             kv_heads;
    int             gqa;
    int             max_blocks;
    unsigned        g_ld;
    unsigned        q_ld;
    unsigned        s_ld;
    float           scale;
};

__device__ __forceinline__ v8bf load_v8bf(const uint16_t* p) {
    const uint4 u = *(const uint4*)p;
    return DT16<0>::mk(make_uint2(u.x, u.y), make_uint2(u.z, u.w));
}

/* Exact sigmoid gate matching libr4d's r4d_gq_gate (gate_had_quant_i8g). */
__device__ __forceinline__ uint16_t qsa_gq_gate(uint16_t gb, uint16_t xb) {
    const float gv = bf16_to_f32(gb);
    const uint16_t ab = f32_to_bf16(1.0f / (1.0f + expf(-gv)));
    return f32_to_bf16(bf16_to_f32(ab) * bf16_to_f32(xb));
}

/* Load one 16-key step (4 physical pages in blk_id[0..3], per-query validity mask my_mask)
 * and accumulate QK -> lazy online softmax -> PV into acc[16], m_ref, l_i.
 * No LDS, no barriers, native bf16 WMMA with direct global_load_tr_b128 for V masked by
 * stored_values to avoid reading unwritten attention values. */
template<bool TAIL>
__device__ __forceinline__ void qsa_step_16keys_bf16(
    const uint16_t* __restrict__ kv_head, long kv_block_stride, int n_blocks,
    const int (&blk_id)[4], uint32_t my_mask, uint32_t stored_values,
    float mul,
    const v8bf (&qf)[16], v8f (&acc)[16], float& m_ref, float& l_i,
    int c, int h)
{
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
    /* This is a known value that has been written in this block and is finite */
    int v_stored;
    if constexpr (TAIL) {
        /* Find a token's value location that has been stored to. */
        stored_values &= valid_blks;
        if (stored_values == 0u) return;
        v_stored = __builtin_ctz(stored_values);
    } else {
        /* All values in this block have been written to and are finite. Initialize v_stored to
         * first value as a fallback in case it is ever used in the future. */
        v_stored = 0;
    }

    /* Key pointer for QK: lane (c, h) reads key c, dims 16*t + 8*h .. +7 (bf16). */
    const uint16_t* kptr = kv_head + (size_t)safe_blk[c >> 2] * kv_block_stride
                         + (size_t)(c & 3) * kRowElems;

    /* QK: 2-ahead bf16 prefetch in registers -> 16x16x16 bf16 WMMA (zero unpack, zero spills). */
    v8f s = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8bf k0 = load_v8bf(kptr + 8 * h);
    v8bf k1 = load_v8bf(kptr + 16 + 8 * h);

#pragma unroll
    for (int g = 0; g < 16; g += 2) {
        v8bf n0, n1;
        if (g + 2 < 16) {
            n0 = load_v8bf(kptr + 16 * (g + 2) + 8 * h);
            n1 = load_v8bf(kptr + 16 * (g + 3) + 8 * h);
        }
        sched_barrier();
        s = DT16<0>::wmma(k0, qf[g + 0], s);
        s = DT16<0>::wmma(k1, qf[g + 1], s);
        if (g + 2 < 16) {
            k0 = n0;
            k1 = n1;
        }
    }

    /* Apply scale * k_descale * log2e and per-query validity mask. */
    const uint32_t half_mask = (h == 0) ? (my_mask & 0xFFu) : ((my_mask >> 8) & 0xFFu);
    float sc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        sc[e] = ((half_mask >> e) & 1u) ? (s[e] * mul) : -INFINITY;
    }

    /* Lazy online softmax: bf16 carries full f32 exponent range (DT16<0>::GROW = 60 octaves),
     * so we rescale acc only when a row's score exceeds m_ref + 60 (typically only on the first
     * active step). */
    float smax = sc[0];
#pragma unroll
    for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);

    if (wave_any(smax > m_ref + DT16<0>::GROW)) {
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

    /* Compute p -> l_i and pack into bf16 P fragment for PV WMMA. */
    uint32_t pw[4];
    float lsum = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
        const bool ok0 = ((half_mask >> (e + 0)) & 1u) != 0u;
        const bool ok1 = ((half_mask >> (e + 1)) & 1u) != 0u;
        const float p0 = ok0 ? ex2(sc[e + 0] - m_ref) : 0.0f;
        const float p1 = ok1 ? ex2(sc[e + 1] - m_ref) : 0.0f;
        lsum += p0 + p1;
        pw[e >> 1] = bf16x2_rne(p0, p1);
    }
    l_i += lsum;
    const v8bf pf = DT16<0>::mk(make_uint2(pw[0], pw[1]), make_uint2(pw[2], pw[3]));

    /* PV: 16x load_tr_b128 directly from global bf16 V cache into bf16 WMMA A-fragments.
     * Group (h, c>=8) loads keys (8*h + 0..7) at V offset (16*dt + (c>=8 ? 8 : 0)).
     * load_tr_b128 transposes 8x8 16-bit elements across each 8-lane group so lane (c, h)
     * directly receives dim (16*dt + c) across keys (8*h + 0..7) = exact v8bf A-fragment.
     * This ensures all values have been previously written to by only loading values that
     * will be attended to. Otherwise it's possible the value read is left over from a different
     * use of the block and is not finite. The masking used for values assumes 0*value remains
     * finite which could be violated if the previous content of this block represented
     * a non-finite float value. */
    const int v_raw = 8 * h + (c & 7);
    int v_key;
    if constexpr (TAIL) {
        v_key = ((stored_values >> v_raw) & 1u) ? v_raw : v_stored;
    } else {
        v_key = v_raw;
    }
    const uint16_t* vptr = kv_head + (size_t)safe_blk[v_key >> 2] * kv_block_stride
                         + (size_t)(v_key & 3) * kRowElems
                         + kHeadDim + ((c & 8) ? 8 : 0);

    v8s tr0 = load_tr_b128(vptr);
    v8s tr1 = load_tr_b128(vptr + 16);
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        const v8s tr_cur = (dt & 1) ? tr1 : tr0;
        if (dt + 2 < 16) {
            if (dt & 1) tr1 = load_tr_b128(vptr + 16 * (dt + 2));
            else        tr0 = load_tr_b128(vptr + 16 * (dt + 2));
        }
        sched_barrier();
        acc[dt] = DT16<0>::wmma(__builtin_bit_cast(v8bf, tr_cur), pf, acc[dt]);
    }
}

/* Fused epilogue on the direct bf16 WMMA register layout:
 * For query row c: lane (c, h) holds dims 16*dt + 8*h + e in acc[dt][e] (e = 0..7).
 * Applies vdesc / l_tot, sigmoid gate, writes bf16 out, runs unnormalised 128-wide FWHT in
 * registers (only 1 cross-lane swap16 stage at stride 8), computes group scale, and writes
 * int8 q8 + f32 q8_s. */
__device__ __forceinline__ void qsa_pair_epilogue_bf16(
    const QsaAttnBf16Args& a, const v8f (&acc)[16], float l_i, float vdesc,
    int tok, int qhead, bool valid_row, int h)
{
    const float l_tot = l_i + swap16(l_i);
    const float inv_l = (l_tot > 0.0f) ? (vdesc / l_tot) : 0.0f;
    const size_t job  = (size_t)tok * a.q_heads + qhead;

    /* Process 2 groups of 128 dims sequentially to keep VGPR peak minimal. */
#pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
        const int d0 = grp * 128;
        float v[8][8];

        /* 1. Normalize, round to bf16, apply sigmoid gate, store bf16 out. */
#pragma unroll
        for (int pr = 0; pr < 8; ++pr) {
            const int d_sub = d0 + 16 * pr + 8 * h;
            uint16_t gw[8];
            if (valid_row) {
                const uint16_t* gp = a.gate + job * a.g_ld + d_sub;
                *(uint4*)gw = *(const uint4*)gp;
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) gw[k] = 0;
            }

            uint16_t ow[8];
            const v8f ac = acc[grp * 8 + pr];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint16_t bv = f32_to_bf16(ac[e] * inv_l);
                const uint16_t gv = qsa_gq_gate(gw[e], bv);
                ow[e]     = gv;
                v[pr][e]  = bf16_to_f32(gv);
            }
            if (valid_row) {
                uint16_t* op = a.out + job * kHeadDim + d_sub;
                *(uint4*)op = *(const uint4*)ow;
            }
        }

        /* 2. Exact unnormalised 128-wide FWHT across dims d0..d0+127 (ascending stride 1..64).
         * Dim index in [0..127] is (pr << 4) | (h << 3) | k. */
        /* Stages 1, 2, 4: local within each v[pr][0..7]. */
#pragma unroll
        for (int pr = 0; pr < 8; ++pr) {
#pragma unroll
            for (int st = 1; st <= 4; st <<= 1) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if ((j & st) == 0) {
                        const float x0 = v[pr][j], x1 = v[pr][j + st];
                        v[pr][j]      = x0 + x1;
                        v[pr][j + st] = x0 - x1;
                    }
                }
            }
        }
        /* Stage 8: cross-half butterfly between h=0 and h=1 (all 32 lanes unconditional). */
        {
            const uint32_t sm = h ? 0x80000000u : 0u;
#pragma unroll
            for (int pr = 0; pr < 8; ++pr) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float o = r4d_xor_lane<16>(v[pr][k]);
                    v[pr][k] = __uint_as_float(__float_as_uint(v[pr][k]) ^ sm) + o;
                }
            }
        }
        /* Stage 16: local between pr pairs (0,1), (2,3), (4,5), (6,7). */
#pragma unroll
        for (int pr = 0; pr < 8; pr += 2) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float x0 = v[pr][k], x1 = v[pr + 1][k];
                v[pr][k]     = x0 + x1;
                v[pr + 1][k] = x0 - x1;
            }
        }
        /* Stage 32: local between (0,2), (1,3), (4,6), (5,7). */
#pragma unroll
        for (int base = 0; base < 8; base += 4) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float x0 = v[base + j][k], x1 = v[base + j + 2][k];
                    v[base + j][k]     = x0 + x1;
                    v[base + j + 2][k] = x0 - x1;
                }
            }
        }
        /* Stage 64: local between (0,4), (1,5), (2,6), (3,7). */
#pragma unroll
        for (int pr = 0; pr < 4; ++pr) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float x0 = v[pr][k], x1 = v[pr + 4][k];
                v[pr][k]     = x0 + x1;
                v[pr + 4][k] = x0 - x1;
            }
        }

        /* 3. Group absmax across all 128 dims (local max + 1x swap16). */
        float m = 0.0f;
#pragma unroll
        for (int pr = 0; pr < 8; ++pr)
#pragma unroll
            for (int k = 0; k < 8; ++k) m = fmaxf(m, fabsf(v[pr][k]));
        m = fmaxf(m, r4d_xor_lane<16>(m));

        const float sc  = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 1.0f;
        const float inv = 1.0f / sc;

        /* 4. Store f32 scale (once per group) and coalesced 8-byte int8 codes. */
        if (valid_row) {
            if (h == 0) a.q8_s[job * a.s_ld + grp] = sc;
#pragma unroll
            for (int pr = 0; pr < 8; ++pr) {
                const int d_sub = d0 + 16 * pr + 8 * h;
                const uint32_t p0 = q8_pack4<true>(v[pr][0], v[pr][1], v[pr][2], v[pr][3], inv);
                const uint32_t p1 = q8_pack4<true>(v[pr][4], v[pr][5], v[pr][6], v[pr][7], inv);
                uint8_t* qp = a.q8 + job * a.q_ld + d_sub;
                *(uint2*)qp = make_uint2(p0, p1);
            }
        }
    }
}

/* ============================================================================
 * Kernel 1: Zero-LDS BQ=2 paired-row sparse QSA prefill kernel (gqa=8, bf16 KV)
 * Grid: (r4d_cliff_rows(ceil(num_seqs / (2 * kPairWaves)), kv_heads, kPairWaves), kv_heads, 1)
 * ============================================================================ */
__global__ __launch_bounds__(kPairWaves * 32)
void r4d_attn_qsa_pair_ghq_bf16_kernel(const QsaAttnBf16Args a) {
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

    /* Load Q directly into 16 bf16x8 WMMA fragments (64 VGPRs, zero conversion). */
    v8bf qf[16];
    {
        const uint16_t* qp = a.q + ((size_t)tok * a.q_heads + qhead) * kHeadDim;
#pragma unroll
        for (int t = 0; t < 16; ++t) qf[t] = load_v8bf(qp + 16 * t + 8 * h);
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
    const float vdesc = a.v_descale ? a.v_descale[tok * a.kv_heads + kvh] : 1.0f;

    if (nb0 > 0 || nb1 > 0 || tail0 > 0 || tail1 > 0) {
        const int32_t* bt0 = a.bt + (size_t)r0 * a.max_blocks;
        const int32_t* bt1 = has1 ? (a.bt + (size_t)r1 * a.max_blocks) : bt0;
        const uint16_t* kv_head = a.kv + (size_t)kvh * a.kv_head_stride;

        const float kdesc = a.k_descale ? a.k_descale[tok * a.kv_heads + kvh] : 1.0f;
        const float mul   = a.scale * kdesc * kLog2E;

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
            qsa_step_16keys_bf16<false>(kv_head, a.kv_block_stride, a.n_blocks, blk_id, my_mask,
                                        m0 | m1, mul, qf, acc, m_ref, l_i, c, h);
        }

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
            qsa_step_16keys_bf16<true>(kv_head, a.kv_block_stride, a.n_blocks, blk_id, my_mask,
                                       m0 | m1, mul, qf, acc, m_ref, l_i, c, h);
        }
    }

    qsa_pair_epilogue_bf16(a, acc, l_i, vdesc, tok, qhead, valid_row, h);
}

/* ============================================================================
 * Kernel 1b: Zero-LDS BQ=4 quad-row sparse QSA prefill kernel (gqa=4, bf16 KV)
 * Grid: (r4d_cliff_rows(ceil(ceil(num_seqs / 4) / kPairWaves), kv_heads, kPairWaves), kv_heads, 1)
 * ============================================================================ */
__global__ __launch_bounds__(kPairWaves * 32)
void r4d_attn_qsa_quad_ghq_bf16_kernel(const QsaAttnBf16Args a) {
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

    v8bf qf[16];
    {
        const uint16_t* qp = a.q + ((size_t)tok * a.q_heads + qhead) * kHeadDim;
#pragma unroll
        for (int t = 0; t < 16; ++t) qf[t] = load_v8bf(qp + 16 * t + 8 * h);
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
    const float vdesc = a.v_descale ? a.v_descale[tok * a.kv_heads + kvh] : 1.0f;

    if (nb0 > 0 || nb1 > 0 || nb2 > 0 || nb3 > 0 ||
        tail0 > 0 || tail1 > 0 || tail2 > 0 || tail3 > 0) {
        const int32_t* bt0 = a.bt + (size_t)r0 * a.max_blocks;
        const int32_t* bt1 = has1 ? (a.bt + (size_t)(r0 + 1) * a.max_blocks) : bt0;
        const int32_t* bt2 = has2 ? (a.bt + (size_t)(r0 + 2) * a.max_blocks) : bt0;
        const int32_t* bt3 = has3 ? (a.bt + (size_t)(r0 + 3) * a.max_blocks) : bt0;
        const uint16_t* kv_head = a.kv + (size_t)kvh * a.kv_head_stride;

        const float kdesc = a.k_descale ? a.k_descale[tok * a.kv_heads + kvh] : 1.0f;
        const float mul   = a.scale * kdesc * kLog2E;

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
                            bool found = false;
                            if (!found && cnt0 == 1 && !is_blocked(p0)) { chosen = p0; found = true; }
                            if (!found && cnt1 == 1 && !is_blocked(p1)) { chosen = p1; found = true; }
                            if (!found && cnt2 == 1 && !is_blocked(p2)) { chosen = p2; found = true; }
                            if (!found && cnt3 == 1 && !is_blocked(p3)) { chosen = p3; found = true; }
                            if (!found && cnt0 > 1  && !is_blocked(p0)) { chosen = p0; found = true; }
                            if (!found && cnt1 > 1  && !is_blocked(p1)) { chosen = p1; found = true; }
                            if (!found && cnt2 > 1  && !is_blocked(p2)) { chosen = p2; found = true; }
                            if (!found) {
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
            qsa_step_16keys_bf16<false>(kv_head, a.kv_block_stride, a.n_blocks, blk_id, my_mask,
                                        m0 | m1 | m2 | m3, mul, qf, acc, m_ref, l_i, c, h);
        }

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
            qsa_step_16keys_bf16<true>(kv_head, a.kv_block_stride, a.n_blocks, blk_id, my_mask,
                                       m0 | m1 | m2 | m3, mul, qf, acc, m_ref, l_i, c, h);
        }
    }

    qsa_pair_epilogue_bf16(a, acc, l_i, vdesc, tok, qhead, valid_row, h);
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

static int parse_qsa_bf16_args(const RadArgs* a, QsaAttnBf16Args* out) {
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

    if (q->dtype != RAD_BF16 || kv->dtype != RAD_BF16 || o->dtype != RAD_BF16 ||
        g->dtype != RAD_BF16)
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
    if (kv->shape[2] != kBlockSize || kv->shape[3] != kRowElems) return RAD_E_SHAPE;
    if (kv->stride[3] != 1 || kv->stride[2] != kRowElems) return RAD_E_STRIDE;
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
    /* 16-byte alignment for uint4 / global_load_tr_b128 on bf16 (2-byte) elements. */
    if ((kv->stride[0] & 7) || (kv->stride[1] & 7)) return RAD_E_STRIDE;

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
    out->kv              = (const uint16_t*)kv->data;
    out->bt              = (const int32_t*)bt->data;
    out->seqused         = (const int32_t*)su->data;
    out->k_descale       = (kds && kds->data) ? (const float*)kds->data : nullptr;
    out->v_descale       = (vds && vds->data) ? (const float*)vds->data : nullptr;
    out->out             = (uint16_t*)o->data;
    out->gate            = (const uint16_t*)r4d_addr(g);
    out->q8              = (uint8_t*)r4d_addr(q8);
    out->q8_s            = (float*)r4d_addr(q8s);
    out->kv_block_stride = (long)kv->stride[0];
    out->kv_head_stride  = (long)kv->stride[1];
    out->n_blocks        = (int)kv->shape[0];
    out->num_seqs        = (int)num_seqs;
    out->q_heads         = (int)q_heads;
    out->kv_heads        = (int)kv_heads;
    out->gqa             = (int)gqa;
    out->max_blocks      = (int)bt->shape[1];
    out->g_ld            = (unsigned)gp;
    out->q_ld            = (unsigned)qp;
    out->s_ld            = (unsigned)sp;
    out->scale           = (float)r4d_getf(a, "scale", 1.0 / std::sqrt((double)kHeadDim));
    return RAD_OK;
}

}  /* namespace */

extern "C" int r4d_try_attn_qsa_pair_ghq_bf16(const RadArgs* a, RadStream stream) {
    QsaAttnBf16Args r;
    const int rc = parse_qsa_bf16_args(a, &r);
    if (rc != RAD_OK) return RAD_E_UNSUPPORTED;
    if (r.num_seqs < kPairMinSeqs) return RAD_E_UNSUPPORTED;

    if (r.gqa == 4) {
        const uint32_t quads = (uint32_t)((r.num_seqs + 3) / 4);
        const uint32_t gx0   = (quads + kPairWaves - 1) / kPairWaves;
        const uint32_t gx    = r4d_cliff_rows(gx0, (uint32_t)r.kv_heads, kPairWaves);
        hipLaunchKernelGGL(r4d_attn_qsa_quad_ghq_bf16_kernel,
                           dim3(gx, (unsigned)r.kv_heads, 1),
                           dim3(kPairWaves * 32), 0, (hipStream_t)stream, r);
    } else {
        const uint32_t pairs = (uint32_t)((r.num_seqs + 1) / 2);
        const uint32_t gx0   = (pairs + kPairWaves - 1) / kPairWaves;
        const uint32_t gx    = r4d_cliff_rows(gx0, (uint32_t)r.kv_heads, kPairWaves);
        hipLaunchKernelGGL(r4d_attn_qsa_pair_ghq_bf16_kernel,
                           dim3(gx, (unsigned)r.kv_heads, 1),
                           dim3(kPairWaves * 32), 0, (hipStream_t)stream, r);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
