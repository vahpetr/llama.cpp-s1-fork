/* gen_attn_cross.hip -- attn_cross and attn_dense, hardware-neutral: dense varlen attention whose
 * keys are a run of their own per entry (docs/OPS.md):
 *
 *     entry s: queries rows [cu[s], cu[s+1]) of q, keys and values rows [cu_k[s], cu_k[s+1]) of k, v
 *     causal:  query i of the entry sees key j of its run when j <= i, both counted from the start
 *     a query that sees no key is zero
 *
 * libr4d, libhalo and libcdna carry their own rows (WMMA / MFMA); libv20 (gfx906), libr3d (gfx11)
 * and libr2d (gfx1030..gfx1036) had none, so an architecture that issues attn_cross (d1set's set
 * attention, cross-attending generators) could not be served there. This row runs on any AMD GPU
 * family: it uses 32-lane groups only (a wave64 card runs two of them a wave), plain loads, and LDS
 * well under gfx906's 64 KiB.
 *
 * One workgroup a run of query rows of one KV head; its 32-lane groups are (query row, query head)
 * pairs: the query heads that share the KV head (up to 8 at a time, more in passes) and, when there
 * are fewer than 8 of them, as many consecutive rows as fill eight groups -- at gqa 1 (a vision
 * tower) eight rows share every key tile. The rows' keys and values stream through LDS 32 rows at a
 * time, each group masking the keys outside its own row's run; each lane scores one key of the tile
 * against its group's query, d ascending in f32 (fp contract off: libref's dot, bit for bit), and
 * the tile folds into an online softmax (running maximum and sum, f32) and a 32-lane-strided f32
 * accumulator of ceil(head_dim / 32) values a lane. The output is the accumulator over the sum,
 * rounded once to bf16. head_dim is any multiple of 32 up to 256, or 72 or 80.
 *
 * attn_dense (gen_rad_attn_dense) is the same kernel with each entry's keys its own rows: the
 * self-attention form, which a vision tower issues at head_dim 72 and libv20 / libr2d do not serve.
 *
 * libref takes the maximum over the whole run first and sums once; the online form rescales per
 * tile, so the two agree to f32 rounding, not byte for byte.
 */
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

#include "gen_common.h"
#include "rad_host_common.h"

#pragma clang fp contract(off)

namespace gen_xattn {

enum { kTile = 32, kMaxGroups = 8, kMaxHD = 256 };

struct XArgs {
    const uint16_t* q; const uint16_t* k; const uint16_t* v; uint16_t* o;
    const int32_t* cu; const int32_t* cuk;
    long long q_ld, k_ld, v_ld, o_ld;              /* row pitches, elements */
    long long tq, tk;                              /* query rows; key rows k and v hold */
    int n_seq, gqa, causal;
    int rows;                                      /* query rows a workgroup */
    float scale;
    /* attn_dense's bounds (libref's attn_dense, docs/OPS.md), 0 for none: a sliding window
     * (`window`, and a non-causal right side `wright`), a block mask (`block`), and cu_seqlens
     * read in units of `cdiv` rows. attn_cross passes 0, 0, 0, 1. */
    int window, wright, block, cdiv;
};

/* A 32-lane group's (query row, head): rows `rows` consecutive query rows of one KV head, each with
 * min(gqa, 8) of its query heads at a time. At gqa 1 (a vision tower) that is eight rows sharing
 * each key tile rather than one row a workgroup. */
template <int HD>
__global__ __launch_bounds__(kMaxGroups * 32) void xattn_kernel(XArgs A)
{
    constexpr int E = (HD + 31) / 32;              /* accumulator values a lane */
    constexpr int KP = HD + 2;                     /* K row pitch in LDS: lanes read rows apart */
    __shared__ uint16_t ks[kTile * KP];
    __shared__ uint16_t vs[kTile * HD];
    __shared__ float    qs[kMaxGroups * HD];
    __shared__ long long s_lo[kMaxGroups], s_hi[kMaxGroups];

    const int kh = (int)blockIdx.y;
    const int lane = (int)(threadIdx.x & 31u), grp = (int)(threadIdx.x >> 5);
    const int G = (int)(blockDim.x >> 5);
    const int hp = G / A.rows;                     /* query heads a pass */
    const int r = grp / hp, hg = grp - r * hp;
    const long long i = (long long)blockIdx.x * A.rows + r;

    /* The entry holding row i: the last s with cu[s] <= i (an empty entry never holds a row). A
     * group whose row is outside every entry, or past the last row, only helps load tiles. */
    const int cd = A.cdiv;
    const bool row_ok = r < A.rows && i < A.tq && i >= A.cu[0] / cd && i < A.cu[A.n_seq] / cd;
    long long k0 = 0, jend = 0;
    if (row_ok) {
        int lo = 0, hi = A.n_seq;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (A.cu[mid] / cd <= i) lo = mid; else hi = mid;
        }
        const long long b0 = A.cu[lo] / cd;
        k0 = A.cuk[lo] / cd;
        long long k1 = A.cuk[lo + 1] / cd;
        if (k1 > A.tk) k1 = A.tk;
        jend = k1;
        /* This row's place among its run's keys; attn_dense's bounds as libref applies them. */
        const long long pos = k0 + (i - b0);
        if (A.causal && pos + 1 < jend) jend = pos + 1;
        if (A.window > 0) {
            if (pos - A.window + 1 > k0) k0 = pos - A.window + 1;
            if (!A.causal) {
                const long long rgt = pos + (A.wright > 0 ? A.wright : A.window);
                if (rgt < jend) jend = rgt;
            }
        }
        if (A.block > 0) {
            const long long blk = (long long)A.cuk[lo] / cd + (i - b0) / A.block * A.block;
            if (blk > k0) k0 = blk;
            if (blk + A.block < jend) jend = blk + A.block;
        }
        if (jend < k0) jend = k0;
    }
    if (lane == 0) { s_lo[grp] = row_ok ? k0 : (long long)1 << 62; s_hi[grp] = row_ok ? jend : 0; }
    __syncthreads();
    long long t_lo = (long long)1 << 62, t_hi = 0;
    for (int g = 0; g < G; ++g) {
        if (s_hi[g] > s_lo[g]) {
            t_lo = s_lo[g] < t_lo ? s_lo[g] : t_lo;
            t_hi = s_hi[g] > t_hi ? s_hi[g] : t_hi;
        }
    }

    for (int h0 = 0; h0 < A.gqa; h0 += hp) {
        const bool active = row_ok && h0 + hg < A.gqa;
        const long long h = (long long)kh * A.gqa + h0 + hg;
        __syncthreads();                                         /* qs of the previous pass */
        if (active) {
#pragma unroll
            for (int e = 0; e < E; ++e)
                if (lane + 32 * e < HD)
                    qs[grp * HD + lane + 32 * e] = gen_bf2f(A.q[i * A.q_ld + h * HD + lane + 32 * e]);
        }
        float m = -INFINITY, l = 0.0f, acc[E];
#pragma unroll
        for (int e = 0; e < E; ++e) acc[e] = 0.0f;

        for (long long t0 = t_lo; t0 < t_hi; t0 += kTile) {
            const int nk = (int)((t_hi - t0) < kTile ? (t_hi - t0) : kTile);
            __syncthreads();                                     /* the previous tile is read */
            for (int idx = (int)threadIdx.x; idx < nk * HD; idx += (int)blockDim.x) {
                const int rr = idx / HD, d = idx - rr * HD;
                ks[rr * KP + d] = A.k[(t0 + rr) * A.k_ld + (long long)kh * HD + d];
                vs[rr * HD + d] = A.v[(t0 + rr) * A.v_ld + (long long)kh * HD + d];
            }
            __syncthreads();
            if (!active) continue;

            float sc = -INFINITY;
            const long long j = t0 + lane;
            if (lane < nk && j >= k0 && j < jend) {
                const float* qr = qs + grp * HD;
                const uint16_t* kr = ks + lane * KP;
                float dot = 0.0f;
                for (int d = 0; d < HD; ++d) dot += qr[d] * gen_bf2f(kr[d]);
                sc = dot * A.scale;
            }
            const float m_new = fmaxf(m, gen_wave_max32(sc));
            if (m_new == -INFINITY) continue;                    /* nothing seen yet */
            const float alpha = m == -INFINITY ? 0.0f : expf(m - m_new);
            const float p = sc == -INFINITY ? 0.0f : expf(sc - m_new);
            l = l * alpha + gen_wave_sum32(p);
#pragma unroll
            for (int e = 0; e < E; ++e) acc[e] *= alpha;
            for (int u = 0; u < nk; ++u) {
                const float pu = __shfl(p, u, 32);
#pragma unroll
                for (int e = 0; e < E; ++e)
                    if (lane + 32 * e < HD) acc[e] += pu * gen_bf2f(vs[u * HD + lane + 32 * e]);
            }
            m = m_new;
        }

        if (active) {
            const float inv = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
            for (int e = 0; e < E; ++e)
                if (lane + 32 * e < HD)
                    A.o[i * A.o_ld + h * HD + lane + 32 * e] =
                        gen_f2bf(l > 0.0f ? acc[e] * inv : 0.0f);
        }
    }
}

/* [tokens, heads, head_dim] or [tokens, heads * head_dim], each row's heads one dense run: the
 * token count, head count and row pitch. */
bool head_rows(const RadTensor* t, long long hd, long long* n_tok, long long* n_head,
               long long* ld)
{
    if (!t || t->rank < 2 || hd <= 0) return false;
    long long width = 1, dense = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != dense) return false;
        dense *= t->shape[i];
        width *= t->shape[i];
    }
    if (width % hd) return false;
    *n_head = width / hd;
    *n_tok = t->shape[0];
    *ld = t->stride[0];
    return *ld >= width || *n_tok == 1;
}

/* The head dims instantiated: every multiple of 32 up to 256 and the vision towers' 72 and 80. */
bool hd_ok(long long hd) { return hd > 0 && hd <= kMaxHD && (hd % 32 == 0 || hd == 72 || hd == 80); }

int launch(const RadArgs* a, RadStream stream, const RadTensor* Q, const RadTensor* K,
           const RadTensor* V, const RadTensor* CU, const RadTensor* CUK, const RadTensor* O,
           bool dense)
{
    if (!Q || !K || !V || !CU || !CUK || !O || !Q->data || !K->data || !V->data || !CU->data ||
        !CUK->data || !O->data)
        return GEN_NO(RAD_E_INVAL);
    if (Q->dtype != RAD_BF16 || K->dtype != RAD_BF16 || V->dtype != RAD_BF16 ||
        O->dtype != RAD_BF16 || CU->dtype != RAD_I32 || CUK->dtype != RAD_I32)
        return GEN_NO(RAD_E_DTYPE);
    const long long hd = gen_geti_or(a, "head_dim", 0), gqa = gen_geti_or(a, "gqa", 1);
    const long long causal = gen_geti_or(a, "causal", 0);
    if (hd <= 0 || gqa <= 0 || causal < 0 || causal > 1) return GEN_NO(RAD_E_SHAPE);
    if (!hd_ok(hd)) return GEN_NO(RAD_E_UNSUPPORTED);
    if (!gen_contig(CU) || CU->rank != 1 || CU->shape[0] < 2 || !gen_contig(CUK) ||
        rad_host::numel(CUK) < CU->shape[0] || CU->shape[0] - 1 > 0x7fffffff)
        return GEN_NO(RAD_E_SHAPE);

    long long tq, nh, q_ld, tk, hk, k_ld, tv, hv, v_ld, to, ho, o_ld;
    if (!head_rows(Q, hd, &tq, &nh, &q_ld) || !head_rows(K, hd, &tk, &hk, &k_ld) ||
        !head_rows(V, hd, &tv, &hv, &v_ld) || !head_rows(O, hd, &to, &ho, &o_ld))
        return GEN_NO(RAD_E_STRIDE);
    if (hv != hk || ho != nh || hk * gqa != nh || to < tq || tq <= 0 || tq > 0x7fffffff ||
        hk > 65535)
        return GEN_NO(RAD_E_SHAPE);
    const long long band = gen_geti_or(a, "M", 0);
    if (band > 0 && tq > band) return GEN_NO(RAD_E_SHAPE);

    XArgs A{};
    A.q = (const uint16_t*)Q->data; A.k = (const uint16_t*)K->data;
    A.v = (const uint16_t*)V->data; A.o = (uint16_t*)O->data;
    A.cu = (const int32_t*)CU->data; A.cuk = (const int32_t*)CUK->data;
    A.q_ld = q_ld; A.k_ld = k_ld; A.v_ld = v_ld; A.o_ld = o_ld;
    A.tq = tq;
    A.tk = tk < tv ? tk : tv;
    A.n_seq = (int)(CU->shape[0] - 1);
    A.gqa = (int)gqa;
    A.causal = (int)causal;
    A.scale = (float)gen_getf(a, "scale", 1.0 / std::sqrt((double)hd));
    A.cdiv = 1;
    if (dense) {
        const long long win = gen_geti_or(a, "window", 0), wr = gen_geti_or(a, "window_right", 0);
        const long long blk = gen_geti_or(a, "block", 0), cdv = gen_geti_or(a, "cu_div", 1);
        /* libref's rule: the right side is a non-causal window's. */
        if (win < 0 || wr < 0 || blk < 0 || cdv <= 0 || win > 0x7fffffff || wr > 0x7fffffff ||
            blk > 0x7fffffff || cdv > 0x7fffffff || (wr > 0 && (causal || win == 0)))
            return GEN_NO(RAD_E_SHAPE);
        A.window = (int)win; A.wright = (int)wr; A.block = (int)blk; A.cdiv = (int)cdv;
    }

    const int hp = gqa < kMaxGroups ? (int)gqa : kMaxGroups;
    A.rows = kMaxGroups / hp;
    const dim3 grid((unsigned)((tq + A.rows - 1) / A.rows), (unsigned)hk);
    const dim3 block((unsigned)(32 * hp * A.rows));
    hipStream_t s = (hipStream_t)stream;
    switch (hd) {
        case 32:  GEN_KLAUNCH(GEN_KNAME(xattn_kernel<32>),  grid, block, s, A); break;
        case 64:  GEN_KLAUNCH(GEN_KNAME(xattn_kernel<64>),  grid, block, s, A); break;
        case 72:  GEN_KLAUNCH(GEN_KNAME(xattn_kernel<72>),  grid, block, s, A); break;
        case 80:  GEN_KLAUNCH(GEN_KNAME(xattn_kernel<80>),  grid, block, s, A); break;
        case 96:  GEN_KLAUNCH(GEN_KNAME(xattn_kernel<96>),  grid, block, s, A); break;
        case 128: GEN_KLAUNCH(GEN_KNAME(xattn_kernel<128>), grid, block, s, A); break;
        case 160: GEN_KLAUNCH(GEN_KNAME(xattn_kernel<160>), grid, block, s, A); break;
        case 192: GEN_KLAUNCH(GEN_KNAME(xattn_kernel<192>), grid, block, s, A); break;
        case 224: GEN_KLAUNCH(GEN_KNAME(xattn_kernel<224>), grid, block, s, A); break;
        default:  GEN_KLAUNCH(GEN_KNAME(xattn_kernel<256>), grid, block, s, A); break;
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}

}  // namespace gen_xattn

/* attn_cross: q, k, v, cu_seqlens, cu_k, out. */
extern "C" int gen_rad_attn_cross(const RadArgs* a, RadStream stream)
{
    using namespace gen_xattn;
    if (!a || a->n_t < 6) return GEN_NO(RAD_E_INVAL);
    return launch(a, stream, gen_opt(a, 0), gen_opt(a, 1), gen_opt(a, 2), gen_opt(a, 3),
                  gen_opt(a, 4), gen_opt(a, 5), false);
}

/* attn_dense: q, k, v, cu_seqlens, out -- attn_cross with each entry's keys its own rows, and
 * libref's sliding window (window, window_right), block mask (block) and fractional segments
 * (cu_div). Its rows cannot constrain those away: a constraint on an optional key the caller
 * leaves out does not hold, so every plain caller would lose the row. */
extern "C" int gen_rad_attn_dense(const RadArgs* a, RadStream stream)
{
    using namespace gen_xattn;
    if (!a || a->n_t < 5) return GEN_NO(RAD_E_INVAL);
    const RadTensor* cu = gen_opt(a, 3);
    return launch(a, stream, gen_opt(a, 0), gen_opt(a, 1), gen_opt(a, 2), cu, cu, gen_opt(a, 4),
                  true);
}
