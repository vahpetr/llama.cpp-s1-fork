/* r3d_attn_decode_h256.hip -- paged split-KV decode attention at head_dim 256, paged block 16, bf16
 * query, over the int8 KV cache (kv_store_i8's row: int8 K and V, one f16 scale each per token and
 * head, 2 * head_dim + 4 bytes). One body serves every queries-per-KV-head ratio; the entry points
 * at the end instantiate it at gqa 6 (Qwen3.8-27B).
 *
 * Ported from libhalo/halo_attn_decode_h256_gqa6.hip (the body) and the decode entries of
 * libhalo/halo_attn_paged_h256_gqa6.hip, verbatim but for the halo_ -> r3dh_ rename. The body is
 * libr4d's split-KV decode on the gfx11 wave matrix, so it compiles for gfx11-generic; no retune.
 * Do not include r3d_common.h, r3d_args.h or r3d_fwht.h here: they clash with r3dh_common.h.
 */
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <type_traits>
#include "r3dh_launch.h"
#include "r3dh_args.h"
#include "r3dh_common.h"
#include "r3dh_dt16.h"
#include "r3dh_q8.h"
#include "r3dh_fwht.h"
#include "r3dh_chain.h"
#include "r3dh_attn_args.h"
#include "rad_kv_i4r.h"   // the rotated caches' ablation switch (rad_kv_i4r_rot_mask)
#include "r3d_kv_i4r.h"  // the rotated int4 / int6 cache: the query's rotation, the output's un-rotation

#define O_F16    1
#define O_MSKIP  2
#define O_FOLDQ  8
#define O_KLDS0 16
#define O_PF16  32
#define O_CONTIG 512
#define O_PF2   1024
#define O_PF4   2048
#define O_PF8   3072
#define O_SGB   4096
#define O_DOT2 16384
// Tile-staging options, shared with libr4d's prefill unit:
//   BTS   the tile's block-table entries in SGPRs, loaded a tile ahead. With KLDS0 this also takes
//         the dependent bt[kk/BS] load out of the m-tile loop.
//   GPREV tile ti+1's V fetched into registers before the m-tile loop.
//   LDSB  an LDS-scoped barrier, so the barrier does not invalidate the vector cache.
#define O_BTS   262144
#define O_GPREV 1048576
#define O_LDSB  2097152
#define O_V8    8388608
#define O_KRAW  16777216
// O_V4: the fp8_v4 cache (E4M3 K, int4 V in groups of 32 with an f16 scale), and with O_K6 the
// k6_v4 cache (int6 K, int4 V); a token's row layout is RadBuildCtx::kv_quant's (abi/rad_builder.h).
#define O_V4    33554432
#define O_K6    67108864
// O_I8 (with O_V4 | O_K6, whose staging it takes): the int8 cache, int8 K and V with one f16 scale
// each per token and head (a RAD_I8 group, abi/rad_builder.h). The codes are a byte wide and a key
// has one scale where k6_v4 has one per 32 dims; they widen to value * scale the same way.
#define O_I8    1073741824
// The int8 cache's bits together, for a launcher's option set.
#define O_KVI8  (O_V4 | O_K6 | O_I8)
// O_I4R (with O_V4 | O_K6, whose staging it takes, and never with O_I8): the rotated int4 cache
// (kv-cache-dtype i4r, abi/rad_kv_i4r.h), a token's row head_dim + 4 bytes: K's nibbles, V's, K's
// f16 scale, V's. K and V are stored rotated (y = H D x / 16), so the kernel rotates its query once
// at load (q . k = Rq . Rk) and leaves its partials in the rotated basis; the merge un-rotates each
// row once (splitkv_combine*, ROT). A code c widens to (c + 0.5) * scale. Head_dim 256. Ported from
// libr4d's O_I4R / O_R6 (same bits), with the query's rotation on the gfx11 operand map
// (r3d_kv_i4r.h, rot256_q_ds2).
#define O_I4R   128
// O_R6 (with O_I4R): the rotated int6 cache (kv-cache-dtype i6r), the same with 6-bit codes: a
// token's row 1.5 head_dim + 4 bytes, the low nibbles where i4r's codes are, then K's and V's high
// pairs (a dword a sixteen-dim chunk, k6_v4's high-bit word), then the two scales.
#define O_R6    256
#define O_KVI4R (O_V4 | O_K6 | O_I4R)
#define O_KVI6R (O_V4 | O_K6 | O_I4R | O_R6)
// The two views of HaloArgs compiled in only where a row asks for them:
//   QLD    q rows at HaloArgs::q_ld (attn_paged_qrow), not dense.
//   KVREP  query group g reads cache head g / HaloArgs::kv_rep, descales per cache head.
#define O_QLD   134217728
#define O_KVREP 268435456
// UNION  a workgroup's "sequence" is a group of consecutive query rows (cu_q), its block table the
//        union of their pages and HaloArgs::umask which of a page's tokens each row attends to; the
//        mask replaces the causal limit (r3dh_attn_qsa_union in the paged unit).
#define O_UNION 536870912
// TREE: a tree verify (attn_paged_qrow_tree; HaloArgs::spec_parent). A row whose entry is not -2
// sees, inside its sequence's query block, only itself and its ancestors, and its window is
// measured from the block's first position plus its depth. Compiled in only where a row asks
// (libr4d's O_TREE, at a bit this library's option sets leave free).
#define O_TREE  65536

__host__ __device__ __forceinline__ int r3dh_attn_tiles(int ctx, int tile) {
    return (ctx + tile - 1) / tile;
}
// First KV position query row `qrow` may attend to under a sliding window: the row's causal limit,
// less the window, floored at zero. window <= 0 means no window.
__host__ __device__ __forceinline__ int r3dh_attn_wlo(int ctx, int q_len, int qrow, int window) {
    if (window <= 0) return 0;
    const int lo = ctx - q_len + qrow - window + 1;
    return lo > 0 ? lo : 0;
}
/* One query dword -- two bf16 -- to the operand format. libr4d's r4d_qcvt lives in its prefill
 * unit because the paged dispatch includes prefill first; the halo decode body is a unit of its
 * own, so the helper lives here (r3dh_dt16.h stays the traits layer). */
template <class D, int FOLDQ, int F16>
__device__ __forceinline__ uint32_t r3dh_attn_qcvt(uint32_t w, float s) {
    if (!FOLDQ) return F16 ? D::from_bf16w(w) : w;
    return D::pk(__builtin_bit_cast(float, w << 16) * s,
                 __builtin_bit_cast(float, w & 0xffff0000u) * s);
}

// Waves a 16-row tile is split over along the head (split-D). At head 256 one wave would hold the
// query (16 fragments, 128 VGPRs) and the accumulator (16 x v8f, 128 VGPRs) at once, which is the
// whole register file: every instantiation spilled 180-450 VGPR slots (~1.4 KB of scratch a lane,
// re-read every tile) and ran at ~40 GB/s of KV. Two waves of 128 dims each hold 64 + 64 and add
// their partial S tiles through LDS (in wave order, so both see the same S and take the same softmax).
__host__ __device__ constexpr int r3dh_dec_ds(int head_dim) {
    return (head_dim >= 256 && head_dim % 128 == 0) ? head_dim / 128 : 1;
}

// WIN enables a sliding window (a.window positions ending at each row's causal limit). As a
// template parameter defaulting to 0, full attention compiles with no window code.
// The body: its blocks return early (empty slots, tiles past the window), so the chained form
// (r3dh_chain.h) wraps it below rather than bracketing it in place.
template<int NWARPS, int TILE, int HEAD_DIM, int GQA, int BS, int KVP, int OPT,
         int WIN = 0>
__device__ __forceinline__
void r3dh_attn_decode_body(const HaloArgs& a, int splits)
{
    constexpr int F16   = (OPT & O_F16)   ? 1 : 0;
    constexpr int MSKIP = (OPT & O_MSKIP) ? 1 : 0;
    constexpr int FOLDQ = (OPT & O_FOLDQ) ? 1 : 0;
    constexpr int KLDS  = (OPT & O_KLDS0) ? 0 : 1;
    constexpr int PF16  = (OPT & O_PF16)  ? 1 : 0;
    constexpr int CTG   = (OPT & O_CONTIG) ? 1 : 0;
    constexpr int PF    = 1 << ((OPT >> 10) & 3);
    constexpr int SGB   = (OPT & O_SGB) ? 1 : 0;
    constexpr int DOT2  = ((OPT & O_DOT2) && (OPT & O_F16)) ? 1 : 0;
    constexpr int BTS   = (OPT & O_BTS)  ? 1 : 0;
    constexpr int LDSB  = (OPT & O_LDSB) ? 1 : 0;
    constexpr int V4    = ((OPT & O_V4) && !KVP) ? 1 : 0;
    constexpr int K6    = ((OPT & O_K6) && V4) ? 1 : 0;
    constexpr int I8    = ((OPT & O_I8) && K6) ? 1 : 0;
    constexpr int I4R   = ((OPT & O_I4R) && K6 && !I8) ? 1 : 0;
    static_assert(!I4R || HEAD_DIM == 256, "the rotated cache's transforms are 256 wide");
    constexpr int R6    = (I4R && (OPT & O_R6)) ? 1 : 0;   // i6r: the high-pair planes
    // A token's row in a page, and where in it V's codes, V's scales and K's scales start (and,
    // i6r, K's and V's high-pair planes).
    constexpr int ROWB  = I8 ? 2 * HEAD_DIM + 4 : I4R ? HEAD_DIM * (R6 ? 6 : 4) / 4 + 4
                        : K6 ? HEAD_DIM * 22 / 16 : V4 ? HEAD_DIM * 25 / 16 : 2 * HEAD_DIM;
    constexpr int VOFF  = I8 ? HEAD_DIM : I4R ? HEAD_DIM / 2 : K6 ? HEAD_DIM * 3 / 4 : HEAD_DIM;
    constexpr int KSOFF = I8 ? 2 * HEAD_DIM : I4R ? HEAD_DIM * (R6 ? 6 : 4) / 4 : HEAD_DIM * 5 / 4;
    constexpr int VSOFF = I8 ? 2 * HEAD_DIM + 2 : I4R ? KSOFF + 2
                        : K6 ? HEAD_DIM * 21 / 16 : HEAD_DIM * 3 / 2;
    constexpr int KHOFF = HEAD_DIM, VHOFF = HEAD_DIM + HEAD_DIM / 4;
    constexpr int QLD   = (OPT & O_QLD)   ? 1 : 0;
    constexpr int KVREP = (OPT & O_KVREP) ? 1 : 0;
    constexpr int UNION = (OPT & O_UNION) ? 1 : 0;
    constexpr int TREE  = (OPT & O_TREE)  ? 1 : 0;
    static_assert(!(TREE && UNION), "a tree verify is not a union launch");
    static_assert(!UNION || (BS == 4 && TILE % 16 == 0 && !WIN && !KVREP),
                  "the union mask is a word a 4-token page, four pages a 16-key m-tile");
    static_assert(CTG, "gfx1151 reads the paged cache in the contiguous layout (KSTR HEAD_DIM + 8)");
    static_assert(!(OPT & O_KRAW), "the one-round raw K round is not instantiated here");
    static_assert(!(OPT & O_V8), "the fp8 code tile in LDS is not instantiated here");
    static_assert(!K6 || !KLDS, "k6_v4 K is widened from the paged cache, a lane's 16 dims contiguous");
    static_assert(!V4 || F16, "fp8_v4 widens to f16");
    typedef DT16<F16> D;
    typedef typename D::frag frag16;

    constexpr int NKS   = HEAD_DIM / 16;
    constexpr int DS    = r3dh_dec_ds(HEAD_DIM);    // waves along the head a row tile
    constexpr int NKD   = NKS / DS;                 // a wave's 16-dim fragments
    constexpr int NWT   = NWARPS * DS;              // waves a block
    constexpr int MT    = TILE / 16;
    constexpr int KSTR  = HEAD_DIM + 8;
    constexpr int VSTR  = TILE + 8;
    constexpr int NTHR  = NWT * 32;
    constexpr int NB    = TILE / BS;
    // V is staged in units of four keys by DPU dims, one dword a key (four E4M3 or two bf16).
    constexpr int DPU   = KVP ? 2 : 4;
    constexpr int NVU   = (TILE / 4) * (HEAD_DIM / DPU);
    constexpr int VREGS = (NVU + NTHR - 1) / NTHR;
    // A V prefetch costs VREGS x 4 VGPRs on top of a 128-VGPR accumulator and a 64-VGPR query.
    // Up to three uint4 it fits in 255 VGPRs without spilling; at four or more it spills and
    // loses ~10%, so the geometry gates it, not just the flag.
    constexpr int GPREV = ((OPT & O_GPREV) && VREGS <= 3 && !V4) ? 1 : 0;
    // KST: under KLDS0, the tile's K codes (KCH 16-byte chunks) fetched a tile ahead, KREGS uint4 a
    // thread, and widened into sK once. Up to four fit beside the rest (two waves at head 256 fp8,
    // one at 128); bf16 at one h128 wave would need eight, and reads K per wave as libr4d does.
    // k6_v4 K is widened from the cache (its static_assert above).
    constexpr int KCH   = TILE * HEAD_DIM * (KVP ? 2 : 1) / 16;
    constexpr int KREGS = (KCH + NTHR - 1) / NTHR;
    constexpr int KST   = (!KLDS && !K6 && KREGS <= 4) ? 1 : 0;
    constexpr float PSHIFT = D::SHIFT;
    constexpr float PGROW  = D::GROW;

    __shared__ uint16_t sK[(KLDS || KST) ? TILE * KSTR : 1];
    // V4 at TILE 16: dim octet o's 8 rows start S(o) = 16 (o & 3) + 8 ((o >> 2) & 1) + 128 (o >> 2)
    // halfwords later, so the 4 (8) octets of a storeV4 store land on distinct banks. The skew is an
    // LDS bank offset, identical on both architectures.
    constexpr int VSK  = (V4 && TILE == 16 && NWARPS >= 2) ? 1 : 0;
    constexpr int VSKN = HEAD_DIM / 8 - 1;
    constexpr int VSKX = VSK ? 16 * (VSKN & 3) + 8 * ((VSKN >> 2) & 1) + 128 * (VSKN >> 2) : 0;
    __shared__ uint16_t sV16[HEAD_DIM * VSTR + VSKX];
    // Split-D: each wave's partial S tile, [row tile][dh][element][lane].
    __shared__ float sSx[DS > 1 ? NWT * 8 * 32 : 1];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // The launch is NTHR threads. Stated (k6_v4), so the V4 rounds wholly below NP4 lose their
    // range test: as exec-masked blocks, each round's loads issued only after the previous returned.
    if constexpr (K6) __builtin_assume(tid < NTHR);
    const int c = lane & 15, h = lane >> 4;

    const int sp = blockIdx.x, kvh = blockIdx.y, seq = blockIdx.z;
    // kvh is the query group; under KVREP the cache head it reads is kvh / kv_rep
    const int kvc = KVREP ? kvh / a.kv_rep : kvh;
    const int ctx = a.seqused_k[seq];
    if (ctx <= 0) return;

    // Ragged batches (HaloArgs::cu_q): this sequence's q/out rows and query length.
    const int qoff = r3dh_q_off(a.cu_q, seq, a.q_len);
    const int qlen = r3dh_q_len(a.cu_q, seq, a.q_len);
    if (qlen <= 0) return;                 // a slot carrying no query rows this step

    const int ntl  = r3dh_attn_tiles(ctx, TILE);
    // A sliding-window layer must not read below the window: those blocks may already be freed and
    // reassigned to another sequence. The walk starts at the tile holding row 0's first window
    // token (row 0 reaches furthest back), and the splits divide that range.
    const int wlo0 = WIN ? r3dh_attn_wlo(ctx, qlen, 0, a.window) : 0;
    const int tb   = WIN ? wlo0 / TILE : 0;
    const int neff = ntl - tb;
    const int tps  = (neff + splits - 1) / splits;
    const int t_lo = tb + sp * tps;
    if (t_lo >= ntl) return;
    const int t_hi = min(t_lo + tps, ntl);

    // TREE: the block's parents staged once, so each row's walk below reads LDS rather than a
    // chain of dependent global loads. Every early return above is uniform across the block.
    __shared__ int s_tpar[TREE ? 64 : 1];
    if constexpr (TREE) {
        if (a.spec_parent) {
            for (int r = tid; r < qlen && r < 64; r += NTHR) s_tpar[r] = a.spec_parent[qoff + r];
            __syncthreads();
        }
    }

    // Row tile and head slice; at DS 1 the wave is the row tile, as before the split.
    const int rw = DS > 1 ? warp % NWARPS : warp, dh = DS > 1 ? warp / NWARPS : 0;
    const int row = rw * 16 + c;
    const int qi = row / GQA, hi = row - qi * GQA;
    const bool live = (qi < qlen);
    const int qrow = live ? qi : (qlen - 1);
    const int qhead = kvh * GQA + hi;

    const int* __restrict__ bt = a.block_table + (size_t)seq * a.max_blocks;
    const float kdesc = a.k_descale
                      ? a.k_descale[seq * (KVREP ? a.kv_heads / a.kv_rep : a.kv_heads) + kvc]
                      : 1.0f;
    const float mul   = a.scale * kdesc * 1.44269504089f;

    frag16 qf[NKD];
    {
        const uint16_t* qp = QLD ? (const uint16_t*)a.q + (size_t)(qoff + qrow) * a.q_ld
                                                        + (size_t)qhead * HEAD_DIM
                                 : (const uint16_t*)a.q
                                   + ((size_t)(qoff + qrow) * a.q_heads + qhead) * HEAD_DIM;
        if constexpr (I4R) {
            // The query rotated as the cache's keys are (r3d_kv_i4r.h), the scale folded and
            // narrowed to f16 there; the wave's eight fragments are dims [128 dh, 128 dh + 128).
            static_assert(!I4R || (DS == 2 && NKD == 8 && F16 && FOLDQ),
                          "the rotated query is the split-D wave's packed f16 half");
            uint32_t qw[8][8];
            r3d_i4r::rot256_q_ds2(qp, dh, mul, qw);
#pragma unroll
            for (int t = 0; t < NKD; ++t) qf[t] = D::mk(qw[t]);
        } else {
        // gfx1151: the lane holds all sixteen dims of the run, so one 32-byte read and no
        // lane-half term.
#pragma unroll
        for (int t = 0; t < NKD; ++t) {
            const uint4 u0 = *(const uint4*)(qp + 16 * (dh * NKD + t));
            const uint4 u1 = *(const uint4*)(qp + 16 * (dh * NKD + t) + 8);
            const uint32_t w8[8] = { r3dh_attn_qcvt<D, FOLDQ, F16>(u0.x, mul),
                                     r3dh_attn_qcvt<D, FOLDQ, F16>(u0.y, mul),
                                     r3dh_attn_qcvt<D, FOLDQ, F16>(u0.z, mul),
                                     r3dh_attn_qcvt<D, FOLDQ, F16>(u0.w, mul),
                                     r3dh_attn_qcvt<D, FOLDQ, F16>(u1.x, mul),
                                     r3dh_attn_qcvt<D, FOLDQ, F16>(u1.y, mul),
                                     r3dh_attn_qcvt<D, FOLDQ, F16>(u1.z, mul),
                                     r3dh_attn_qcvt<D, FOLDQ, F16>(u1.w, mul) };
            qf[t] = D::mk(w8);
        }
        }
    }

    // The row's absolute position. Causal masking bounds the key by it; non-causal masking bounds it
    // by the sequence, with the window applied on both sides (a block-diffusion drafter's own
    // block).
    const int pos = ctx - qlen + qrow;
    const int cz  = a.causal_seq ? (int)((const unsigned char*)a.causal_seq)[seq] : a.causal;
    const int klimit = cz ? pos
                          : ((WIN && a.window > 0) ? min(ctx - 1, pos + a.window - 1)
                                                   : ctx - 1);
    // A tree verify's row (TREE): a bit per row of the block for itself and each ancestor, and
    // its depth, from which its window is measured. Parents precede children, so the walk ends.
    const int tbase = ctx - qlen;
    uint64_t tmask = 0;
    int tdep = 0;
    bool trow = false;
    if (TREE && a.spec_parent && qrow < 64) {
        int pj = s_tpar[qrow];
        if (pj != -2) {
            trow  = true;
            tmask = 1ull << qrow;
            for (int at = qrow; pj >= 0 && pj < at; ) {
                tmask |= 1ull << pj;
                ++tdep;
                at = pj;
                pj = s_tpar[pj];
            }
        }
    }
    const int wpos   = (TREE && trow) ? tbase + tdep : pos;
    const int wlo    = (WIN && a.window > 0) ? (wpos - a.window + 1 > 0
                                               ? wpos - a.window + 1 : 0) : 0;
    float m_ref = -3.0e38f;
    float off   = PSHIFT + 3.0e38f;
    float l_i   = 0.0f;
    v8f acc[NKD];
#pragma unroll
    for (int t = 0; t < NKD; ++t) acc[t] = (v8f){0,0,0,0,0,0,0,0};

    uint4 vreg[VREGS];

    // ---- fp8_v4 / k6_v4: V's int4 codes into sV16 ([dim][key]) as libr4d stages them: a key pair's
    // 8 dims a thread, two code words and the pair's scale, widened with packed f16 into one dword a
    // dim, fetched in the tile: no prefetch.
    constexpr int NP4 = (TILE / 2) * (HEAD_DIM / 8);
    constexpr int U4  = V4 ? (NP4 + NTHR - 1) / NTHR : 1;
    // The pair's two scales stay apart until storeV4 packs them: packed here, the fetch is waited
    // on right after it is issued. fp8_v4 packs here, as libr4d's prefill unit does.
    constexpr int OLDV4 = V4 && !K6;
    // i8: a key's 8 dims are two code words, so a pair's are four.
    uint32_t v4c[U4][I8 ? 4 : 2], v4s[U4][2];
    auto fetchV4 = [&](int k0, const int* blks) {
#pragma unroll
        for (int r = 0; r < U4; ++r) {
            const int u = tid + r * NTHR;
            // k6_v4, a partial round (NWARPS 3: the third, warps 0-1): u < NP4 <=> warp <
            // (NP4 - r NTHR) / 32 when NP4 is a multiple of 32, tested on the wave-uniform warp.
            if (NP4 % NTHR == 0 || (K6 ? ((r + 1) * NTHR <= NP4
                || (NP4 % 32 == 0 ? __builtin_amdgcn_readfirstlane(warp) * 32 < NP4 - r * NTHR
                                  : u < NP4)) : u < NP4)) {
                const int kp = u % (TILE / 2), o = u / (TILE / 2);
                uint32_t sc[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int kk = min(k0 + 2 * kp + j, ctx - 1);
                    if (WIN && kk < wlo0) kk = wlo0;
                    const int bk = BTS ? blks[(kk - k0) / BS] : bt[kk / BS];
                    const uint8_t* base = (const uint8_t*)a.kv + (size_t)bk * a.kv_block_stride
                                        + (size_t)kvc * a.kv_head_stride + (size_t)(kk % BS) * ROWB;
                    if constexpr (I8) {
                        const uint2 cw = *(const uint2*)(base + VOFF + o * 8);
                        v4c[r][2 * j]     = cw.x;
                        v4c[r][2 * j + 1] = cw.y;
                        sc[j]             = *(const uint16_t*)(base + VSOFF);
                    } else {
                        // i4r: one scale a key; k6_v4 / fp8_v4: one a 32-dim group.
                        v4c[r][j] = *(const uint32_t*)(base + VOFF + o * 4);
                        sc[j]     = *(const uint16_t*)(base + VSOFF + (I4R ? 0 : (o >> 2) * 2));
                        // i6r: the octet's high pairs from its chunk's word (dims 16 (o / 2) ..): the
                        // half's nibble of each byte, the four nibbles packed into 16 bits.
                        if constexpr (R6) {
                            const uint32_t hb = *(const uint32_t*)(base + VHOFF + (o >> 1) * 4);
                            const uint32_t n = ((o & 1) ? hb >> 4 : hb) & 0x0F0F0F0Fu;
                            const uint32_t q = n | (n >> 4);
                            sc[j] |= ((q & 0xFFu) | ((q >> 8) & 0xFF00u)) << 16;
                        }
                    }
                }
                if constexpr (OLDV4) { v4s[r][0] = sc[0] | (sc[1] << 16); v4s[r][1] = 0; }
                else                 { v4s[r][0] = sc[0]; v4s[r][1] = sc[1]; }
            }
        }
    };
    // i6r: a key's nibble word `c` and its packed high pairs `hs` (the scale word's top half) as
    // offset-binary bytes, even dims of the octet (`od` 0) or odd (1): the pairs unpacked to a
    // nibble a byte (dim 2b's pair in bits 0-1 of byte b, 2b+1's in 2-3), each beside its nibble,
    // ^ 32 (k6x8_to_f16x4w's form). libr4d's, unchanged.
    auto r6b = [](uint32_t c, uint32_t hs, int od) -> uint32_t {
        uint32_t t = hs >> 16;
        t = (t & 0xFFu) | ((t & 0xFF00u) << 8);
        t = (t | (t << 4)) & 0x0F0F0F0Fu;
        const uint32_t n = od ? (c >> 4) & 0x0F0F0F0Fu : c & 0x0F0F0F0Fu;
        return (n | ((od ? t << 2 : t << 4) & 0x30303030u)) ^ 0x20202020u;
    };
    auto storeV4 = [&]() {
        typedef _Float16 h2 __attribute__((ext_vector_type(2)));
#pragma unroll
        for (int r = 0; r < U4; ++r) {
            const int u = tid + r * NTHR;
            if (NP4 % NTHR == 0 || (K6 ? ((r + 1) * NTHR <= NP4
                || (NP4 % 32 == 0 ? __builtin_amdgcn_readfirstlane(warp) * 32 < NP4 - r * NTHR
                                  : u < NP4)) : u < NP4)) {
                const int kp = u % (TILE / 2), o = u / (TILE / 2);
                // Two's complement nibbles; ^ 8 makes them offset binary (value + 8). i8: bytes,
                // ^ 0x80 (value + 128); `n` is a key's dims 0-3 of the octet and `m` its dims 4-7.
                const uint32_t n0 = I8 ? v4c[r][0] ^ 0x80808080u
                                  : R6 ? r6b(v4c[r][0], v4s[r][0], 0)
                                       : (v4c[r][0] & 0x0F0F0F0Fu) ^ 0x08080808u;
                const uint32_t m0 = I8 ? v4c[r][1] ^ 0x80808080u
                                  : R6 ? r6b(v4c[r][0], v4s[r][0], 1)
                                       : ((v4c[r][0] >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u;
                const uint32_t n1 = I8 ? v4c[r][I8 ? 2 : 1] ^ 0x80808080u
                                  : R6 ? r6b(v4c[r][1], v4s[r][1], 0)
                                       : (v4c[r][1] & 0x0F0F0F0Fu) ^ 0x08080808u;
                const uint32_t m1 = I8 ? v4c[r][I8 ? 3 : 1] ^ 0x80808080u
                                  : R6 ? r6b(v4c[r][1], v4s[r][1], 1)
                                       : ((v4c[r][1] >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u;
                const h2 s2 = __builtin_bit_cast(h2, OLDV4 ? v4s[r][0]
                                                 : ((R6 ? v4s[r][0] & 0xFFFFu : v4s[r][0]) | (v4s[r][1] << 16)));
                // i4r's midrise codes: 0x6000 | (2u + 1) is 512 + u + 0.5, less 520 is c + 0.5;
                // i6r's u runs to 63, less 544.
                constexpr float VB = I8 ? 1152.0f : R6 ? 544.0f : I4R ? 520.0f : 1032.0f;
                const h2 bias = { (_Float16)VB, (_Float16)VB };
                uint16_t* dst = &sV16[(o * 8) * VSTR + 2 * kp
                                      + (VSK ? 16 * (o & 3) + 8 * ((o >> 2) & 1) + 128 * (o >> 2) : 0)];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t sel = (uint32_t)b | 0x0c00u | ((uint32_t)(4 + b) << 16) | 0x0c000000u;
                    const uint32_t lo = I4R ? (__builtin_amdgcn_perm(n1, n0, sel) << 1) | 0x60016001u
                                            : __builtin_amdgcn_perm(n1, n0, sel) | 0x64006400u;
                    const uint32_t hi = I4R ? (__builtin_amdgcn_perm(m1, m0, sel) << 1) | 0x60016001u
                                            : __builtin_amdgcn_perm(m1, m0, sel) | 0x64006400u;
                    const h2 vl = (__builtin_bit_cast(h2, lo) - bias) * s2;
                    const h2 vh = (__builtin_bit_cast(h2, hi) - bias) * s2;
                    // The octet's rows: nibbles interleave the dims (2b, 2b+1), bytes run b, 4+b.
                    *(uint32_t*)(dst + (I8 ? b : 2 * b) * VSTR)         = __builtin_bit_cast(uint32_t, vl);
                    *(uint32_t*)(dst + (I8 ? 4 + b : 2 * b + 1) * VSTR) = __builtin_bit_cast(uint32_t, vh);
                }
            }
        }
    };

    // ---- V into sV16 ([dim][key]): unit u is keys 4 kq .. 4 kq + 3 at dims DPU dq .., kq the fast
    // index, so a wave's 8-byte stores cover 16 of the 32 banks (twice the minimum cycles). fetchV
    // leaves the four dwords raw, a prefetch that does not wait on itself; storeV transposes them to
    // one dword a dim with v_perm (a 4x4 byte transpose for E4M3, then widened; a 2x2 halfword one
    // for bf16), four keys of a dim in one 8-byte store.
    auto fetchV = [&](int k0, const int* blks) {
#pragma unroll
        for (int r = 0; r < VREGS; ++r) {
            const int u = tid + r * NTHR;
            if (NVU % NTHR == 0 || u < NVU) {
                const int kq = u % (TILE / 4), dq = u / (TILE / 4);
                uint32_t w[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int kk = min(k0 + 4 * kq + i, ctx - 1);
                    if (WIN && kk < wlo0) kk = wlo0;
                    const int blk = BTS ? blks[(kk - k0) / BS] : bt[kk / BS];
                    const size_t o = ((size_t)blk * a.kv_block_stride + (size_t)kvc * a.kv_head_stride
                                   + (size_t)(kk % BS) * ROWB + HEAD_DIM + dq * DPU) * (KVP ? 2 : 1);
                    w[i] = *(const uint32_t*)((const uint8_t*)a.kv + o);
                }
                vreg[r] = make_uint4(w[0], w[1], w[2], w[3]);
            }
        }
    };
    // ---- KST: chunk idx is key idx / CPK, bytes 16 (idx % CPK) of its K; stored widened, f16 at
    // KSTR, the layout the KLDS fragment read below expects.
    uint4 kreg[KST ? KREGS : 1];
    auto fetchK = [&](int k0, const int* blks) {
#pragma unroll
        for (int r = 0; r < KREGS; ++r) {
            const int idx = tid + r * NTHR;
            if (KCH % NTHR == 0 || idx < KCH) {
                constexpr int CPK = KCH / TILE;
                const int key = idx / CPK, ch = idx - key * CPK;
                int kk = min(k0 + key, ctx - 1);
                if (WIN && kk < wlo0) kk = wlo0;
                const int kb = BTS ? blks[(kk - k0) / BS] : bt[kk / BS];
                const size_t o = ((size_t)kb * a.kv_block_stride + (size_t)kvc * a.kv_head_stride
                               + (size_t)(kk % BS) * ROWB) * (KVP ? 2 : 1) + ch * 16;
                kreg[r] = *(const uint4*)((const uint8_t*)a.kv + o);
            }
        }
    };
    auto storeK = [&]() {
#pragma unroll
        for (int r = 0; r < KREGS; ++r) {
            const int idx = tid + r * NTHR;
            if (KCH % NTHR == 0 || idx < KCH) {
                constexpr int CPK = KCH / TILE;
                const int key = idx / CPK, ch = idx - key * CPK;
                const uint4 u = kreg[r];
                if (KVP) {
                    uint16_t* kd = &sK[key * KSTR + ch * 8];
                    *(uint4*)kd = make_uint4(D::from_bf16w(u.x), D::from_bf16w(u.y),
                                             D::from_bf16w(u.z), D::from_bf16w(u.w));
                } else {
                    uint32_t w8[8];
                    fp8x16_to_16x8w<D>(u, w8);
                    uint16_t* kd = &sK[key * KSTR + ch * 16];
                    *(uint4*)(kd)     = make_uint4(w8[0], w8[1], w8[2], w8[3]);
                    *(uint4*)(kd + 8) = make_uint4(w8[4], w8[5], w8[6], w8[7]);
                }
            }
        }
    };

    auto storeV = [&]() {
#pragma unroll
        for (int r = 0; r < VREGS; ++r) {
            const int u = tid + r * NTHR;
            if (NVU % NTHR == 0 || u < NVU) {
                const int kq = u % (TILE / 4), dq = u / (TILE / 4);
                const uint4 v = vreg[r];
                uint16_t* dst = &sV16[(dq * DPU) * VSTR + 4 * kq];
                if (KVP) {
                    const uint32_t f0 = D::from_bf16w(v.x), f1 = D::from_bf16w(v.y);
                    const uint32_t f2 = D::from_bf16w(v.z), f3 = D::from_bf16w(v.w);
                    *(uint2*)(dst) = make_uint2(__builtin_amdgcn_perm(f1, f0, 0x05040100u),
                                                __builtin_amdgcn_perm(f3, f2, 0x05040100u));
                    *(uint2*)(dst + VSTR) = make_uint2(__builtin_amdgcn_perm(f1, f0, 0x07060302u),
                                                       __builtin_amdgcn_perm(f3, f2, 0x07060302u));
                } else {
                    const uint32_t a01 = __builtin_amdgcn_perm(v.y, v.x, 0x05010400u);
                    const uint32_t b01 = __builtin_amdgcn_perm(v.y, v.x, 0x07030602u);
                    const uint32_t a23 = __builtin_amdgcn_perm(v.w, v.z, 0x05010400u);
                    const uint32_t b23 = __builtin_amdgcn_perm(v.w, v.z, 0x07030602u);
                    const uint32_t t[4] = { __builtin_amdgcn_perm(a23, a01, 0x05040100u),
                                            __builtin_amdgcn_perm(a23, a01, 0x07060302u),
                                            __builtin_amdgcn_perm(b23, b01, 0x05040100u),
                                            __builtin_amdgcn_perm(b23, b01, 0x07060302u) };
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        *(uint2*)(dst + j * VSTR) =
                            make_uint2(D::pkv(r3dh_fp8::e4m3_pk<false>(t[j])),
                                       D::pkv(r3dh_fp8::e4m3_pk<true>(t[j])));
                }
            }
        }
    };

    // A tile's NB entries are read whole, and a multi-block tile can run past the sequence's last
    // block (on the last row, past the end of the table). Keys are clamped to ctx - 1, so entries
    // past lastb are never used; only tiles reaching past lastb take the clamped load, and the rest
    // keep one wide scalar load. With NB == 1 the test folds away.
    const int lastb = (ctx - 1) / BS;
    auto load_bt = [&](int t0, int* out) {
        if (NB > 1 && t0 + NB - 1 > lastb) {
#pragma unroll
            for (int i = 0; i < NB; ++i) out[i] = bt[min(t0 + i, lastb)];
        } else {
#pragma unroll
            for (int i = 0; i < NB; ++i) out[i] = bt[t0 + i];
        }
    };
    int blk[NB];
    if (BTS) load_bt(t_lo * NB, blk);
    if (GPREV) fetchV(t_lo * TILE, blk);
    if (KST) fetchK(t_lo * TILE, blk);

    for (int ti = t_lo; ti < t_hi; ++ti) {
        const int k0 = ti * TILE;
        int blkn[NB];
        if (BTS && ti + 1 < t_hi) {
            load_bt((ti + 1) * NB, blkn);
        }
        if (LDSB) lds_barrier(); else __syncthreads();

        if (KLDS) {
#pragma unroll 1
            for (int i = tid; i < TILE * (HEAD_DIM / 8); i += NTHR) {
                const int key = i / (HEAD_DIM / 8), ch = i - key * (HEAD_DIM / 8);
                int kk = min(k0 + key, ctx - 1);
                if (WIN && kk < wlo0) kk = wlo0;
                const int kb = BTS ? blk[(kk - k0) / BS] : bt[kk / BS];
                const size_t o = (size_t)kb * a.kv_block_stride
                               + (size_t)kvc * a.kv_head_stride + (size_t)(kk % BS) * ROWB;
                uint16_t* kd = &sK[key * KSTR];
                uint32_t w4[4];
                if (KVP) {
                    const uint4 r = *(const uint4*)((const uint16_t*)a.kv + o + ch * 8);
                    w4[0] = D::from_bf16w(r.x); w4[1] = D::from_bf16w(r.y);
                    w4[2] = D::from_bf16w(r.z); w4[3] = D::from_bf16w(r.w);
                } else {
                    fp8x8_to_16x4w<D>(*(const uint2*)((const uint8_t*)a.kv + o + ch * 8), w4);
                }
                *(uint2*)(kd + ch * 8)     = make_uint2(w4[0], w4[1]);
                *(uint2*)(kd + ch * 8 + 4) = make_uint2(w4[2], w4[3]);
            }
        }
        if (KST) storeK();
        if constexpr (V4) { fetchV4(k0, blk); storeV4(); }
        else { if (!GPREV) fetchV(k0, blk); storeV(); }
        if (LDSB) lds_barrier(); else __syncthreads();
        if (GPREV && ti + 1 < t_hi) fetchV(k0 + TILE, blkn);
        if (KST && ti + 1 < t_hi) fetchK(k0 + TILE, blkn);

#pragma unroll 1
        for (int mt = 0; mt < MT; ++mt) {
            const uint8_t* grow = nullptr;
            if (!KLDS && !KST) {
                int kk = min(k0 + mt * 16 + c, ctx - 1);
                if (WIN && kk < wlo0) kk = wlo0;
                const int kb = BTS ? blk[(kk - k0) / BS] : bt[kk / BS];
                grow = (const uint8_t*)a.kv + ((size_t)kb * a.kv_block_stride
                     + (size_t)kvc * a.kv_head_stride + (size_t)(kk % BS) * ROWB)
                     * (KVP ? 2 : 1);
            }
            // i8: the key's one K scale, read once an m-tile.
            const uint32_t ksb = (I8 || I4R) ? (uint32_t)*(const uint16_t*)(grow + KSOFF) : 0u;
            v8f s = (v8f){0,0,0,0,0,0,0,0};
#pragma unroll
            for (int g = 0; g < NKD; g += PF) {
                frag16 kb[PF];
#pragma unroll
                for (int j = 0; j < PF; ++j) {
                    const int t = dh * NKD + g + j;
                    if (KLDS || KST) {
                        // A lane's whole 16-dim run of key (mt*16 + c): two uint4, no lane-half.
                        const uint16_t* kp = &sK[(mt * 16 + c) * KSTR + 16 * t];
                        const uint4 u0 = *(const uint4*)(kp);
                        const uint4 u1 = *(const uint4*)(kp + 8);
                        const uint32_t w8[8] = { u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w };
                        kb[j] = D::mk(w8);
                    } else if (KVP) {
                        const uint16_t* kp = (const uint16_t*)grow + 16 * t;
                        const uint4 u0 = *(const uint4*)(kp);
                        const uint4 u1 = *(const uint4*)(kp + 8);
                        const uint32_t w8[8] = { D::from_bf16w(u0.x), D::from_bf16w(u0.y),
                                                 D::from_bf16w(u0.z), D::from_bf16w(u0.w),
                                                 D::from_bf16w(u1.x), D::from_bf16w(u1.y),
                                                 D::from_bf16w(u1.z), D::from_bf16w(u1.w) };
                        kb[j] = D::mk(w8);
                    } else if constexpr (I8) {
                        // i8: this lane's sixteen dims (16t ..) as bytes, times the key's scale --
                        // both halves, since a gfx1151 lane holds the whole run (r3dh_dt16.h).
                        uint32_t w8[8];
                        const uint4 cw = *(const uint4*)(grow + 16 * t);
                        i8x8_to_f16x4w(make_uint2(cw.x, cw.y), ksb | (ksb << 16), w8 + 0);
                        i8x8_to_f16x4w(make_uint2(cw.z, cw.w), ksb | (ksb << 16), w8 + 4);
                        kb[j] = D::mk(w8);
                    } else if constexpr (I4R) {
                        // i4r: this lane's sixteen dims (16t ..) as nibbles (two dwords), widened
                        // to their levels at the key's scale -- both halves, since a gfx1151 lane
                        // holds the whole run; the query is rotated to match. i6r: and the chunk's
                        // high-pair word.
                        uint32_t w8[8];
                        const uint32_t hb = R6 ? *(const uint32_t*)(grow + KHOFF + 4 * t) : 0u;
                        rq_x8_to_f16x4w_mr<R6 ? 6 : 4>(*(const uint32_t*)(grow + 8 * t),
                                                       hb, 0, ksb | (ksb << 16), w8 + 0);
                        rq_x8_to_f16x4w_mr<R6 ? 6 : 4>(*(const uint32_t*)(grow + 8 * t + 4),
                                                       hb, 1, ksb | (ksb << 16), w8 + 4);
                        kb[j] = D::mk(w8);
                    } else if constexpr (K6) {
                        // k6_v4: this lane's sixteen dims (16t ..) from their low nibbles, the
                        // chunk's high-bit word and the group's scale -- both halves of the unpack,
                        // since a gfx1151 lane holds the whole run (r3dh_dt16.h).
                        uint32_t w8[8];
                        const uint32_t sb = *(const uint16_t*)(grow + KSOFF + (t >> 1) * 2);
                        const uint32_t hb = *(const uint32_t*)(grow + HEAD_DIM / 2 + 4 * t);
                        const uint32_t s2 = sb | (sb << 16);
                        k6x8_to_f16x4w(*(const uint32_t*)(grow + 8 * t),     hb, 0, s2, w8 + 0);
                        k6x8_to_f16x4w(*(const uint32_t*)(grow + 8 * t + 4), hb, 1, s2, w8 + 4);
                        kb[j] = D::mk(w8);
                    } else {
                        // fp8-e4m3 cache: 16 codes, one 16-byte load, widened in element order.
                        const uint8_t* kp = grow + 16 * t;
                        uint32_t w8[8];
                        fp8x16_to_16x8w<D>(*(const uint4*)kp, w8);
                        kb[j] = D::mk(w8);
                    }
                }
                if (SGB) sched_barrier();
#pragma unroll
                for (int j = 0; j < PF; ++j) s = D::wmma(kb[j], qf[g + j], s);
            }
            if constexpr (DS > 1) {
                // The tile's S is the sum of the DS head slices' partials, added in slice order
                // from LDS by every wave of the row tile, so all of them hold the same S.
                float* xs = sSx + rw * (DS * 256);
#pragma unroll
                for (int e = 0; e < 8; ++e) xs[dh * 256 + e * 32 + lane] = s[e];
                if (LDSB) lds_barrier(); else __syncthreads();
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float v = xs[e * 32 + lane];
#pragma unroll
                    for (int q = 1; q < DS; ++q) v += xs[q * 256 + e * 32 + lane];
                    s[e] = v;
                }
                // The next write is after the next tile's staging barriers; a second m-tile
                // within this one needs its own.
                if (MT > 1) { if (LDSB) lds_barrier(); else __syncthreads(); }
            }
            float sc[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) sc[e] = FOLDQ ? s[e] : s[e] * mul;

            // gfx1151: element e of this lane is key 2e + h of the 16-key tile (r3dh_dt16.h).
            const int kbase = k0 + mt * 16;
            if constexpr (UNION) {
                // Key 2e + h is in page e / 2 of the tile, token 2 (e & 1) + h; the row attends to
                // it when its four bits in the page's word exceed that token.
                const uint32_t* um = a.umask + (size_t)seq * a.max_blocks + (kbase >> 2);
                uint32_t mr[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) mr[i] = (um[i] >> (4 * qrow)) & 15u;
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    sc[e] = mr[e >> 1] > (uint32_t)(2 * (e & 1) + h) ? sc[e] : -INFINITY;
            } else
            if (!MSKIP || wave_any(kbase + 15 > klimit) || (WIN && wave_any(kbase < wlo)) ||
                (TREE && wave_any(trow && kbase + 15 >= tbase))) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int key = kbase + 2 * e + h;
                    sc[e] = ((key <= klimit) && (!WIN || key >= wlo) &&
                             (!TREE || !trow || key < tbase ||
                              ((tmask >> (key - tbase)) & 1ull)))
                          ? sc[e] : -INFINITY;
                }
            }
            float smax = sc[0];
#pragma unroll
            for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);

            if (wave_any(smax > m_ref + PGROW)) {
                const float rmax  = fmaxf(smax, swap16(smax));
                const float mnew  = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
                const float alpha = ex2(m_ref - mnew);
#pragma unroll
                for (int dt = 0; dt < NKD; ++dt)
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
                l_i *= alpha;
                m_ref = mnew;
                off   = PSHIFT - mnew;
            }

            float pf[8], lsum = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float p = ex2(sc[e] + off); pf[e] = p;
                if (!DOT2) lsum += p;
            }
            if (!DOT2) l_i += lsum;

            {
                uint32_t pw[4];
#pragma unroll
                for (int e = 0; e < 8; e += 2) pw[e >> 1] = D::pk(pf[e], pf[e + 1]);
                if (DOT2) {
                    const v2hf_dt one = {(__fp16)1.0f, (__fp16)1.0f};
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        l_i = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf_dt, pw[e]), one, l_i, false);
                }
                // P's sixteen keys are one parity a lane, so the 16-consecutive-key B fragment is
                // assembled across the half-pair (r3dh_dt16.h's p16w).
                uint32_t pw16[8];
                p16w<D>(pw, pw16);
                const frag16 p16 = D::mk(pw16);
                // Skewed tile: row 16 G + c is in octet 2 G + (c >> 3), so its S is 16 (c >> 3) here
                // plus 32 (G & 1) + 8 ((G >> 1) & 1) + 128 (G >> 1), a compile-time offset below.
                const uint16_t* vbase = &sV16[c * VSTR + mt * 16] + (VSK ? 16 * (c >> 3) : 0);
#pragma unroll
                for (int g = 0; g < NKD; g += PF) {
                    frag16 vb[PF];
#pragma unroll
                    for (int j = 0; j < PF; ++j) {
                        const int gd = dh * NKD + g + j;      // the head's 16-dim fragment
                        const uint16_t* vp = vbase + gd * 16 * VSTR
                            + (VSK ? 32 * (gd & 1) + 8 * ((gd >> 1) & 1) + 128 * (gd >> 1) : 0);
                        // The lane's whole 16-key run of dim c + 16 (g + j): two uint4.
                        const uint4 u0 = *(const uint4*)vp;
                        const uint4 u1 = *(const uint4*)(vp + 8);
                        const uint32_t w8[8] = { u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w };
                        vb[j] = D::mk(w8);
                    }
                    if (SGB) sched_barrier();
#pragma unroll
                    for (int j = 0; j < PF; ++j) acc[g + j] = D::wmma(vb[j], p16, acc[g + j]);
                }
            }
        }
        if (BTS) {
#pragma unroll
            for (int i = 0; i < NB; ++i) blk[i] = blkn[i];
        }
    }

    if (!live) return;
    const float lrow = l_i + swap16(l_i);
    const int tok = qoff + qrow;
    const size_t idx = (size_t)(tok * a.q_heads + qhead) * splits + sp;
    const size_t nrow = (size_t)r3dh_q_total(a) * a.q_heads * splits;
    if (PF16) {
        // O/l in f16: bounded by max|v|, so no overflow, and the merge weight becomes w*l.
        uint16_t* so = (uint16_t*)a.scratch;
        float* sm = (float*)(so + nrow * HEAD_DIM);
        float* sl = sm + nrow;
        uint16_t* op = so + idx * HEAD_DIM + dh * NKD * 16;
        const float inv = (lrow > 0.0f) ? (1.0f / lrow) : 0.0f;
#pragma unroll
        for (int dt = 0; dt < NKD; ++dt) {
            uint32_t tw[4];
#pragma unroll
            for (int e = 0; e < 8; e += 2) tw[e >> 1] = DT16<1>::pk(acc[dt][e] * inv,
                                                                    acc[dt][e + 1] * inv);
            // gfx1151: the lane's eight values sit at head dims 2e + h, one parity, so the tile's
            // sixteen dims are interleaved across the half-pair and one half writes the 32 bytes.
            uint32_t o16[8];
            p16w<D>(tw, o16);
            if (h == 0) {
                *(uint4*)(op + dt * 16)     = make_uint4(o16[0], o16[1], o16[2], o16[3]);
                *(uint4*)(op + dt * 16 + 8) = make_uint4(o16[4], o16[5], o16[6], o16[7]);
            }
        }
        if (h == 0 && dh == 0) { sm[idx] = m_ref; sl[idx] = lrow; }
    } else {
        float* so = (float*)a.scratch;
        float* sm = so + nrow * HEAD_DIM;
        float* sl = sm + nrow;
        float* op = so + idx * HEAD_DIM + dh * NKD * 16;
        // Element e is head dim 2e + h, so the f32 form is a scatter of eight values.
#pragma unroll
        for (int dt = 0; dt < NKD; ++dt)
#pragma unroll
            for (int e = 0; e < 8; ++e) op[dt * 16 + 2 * e + h] = acc[dt][e];
        if (h == 0 && dh == 0) { sm[idx] = m_ref; sl[idx] = lrow; }
    }
}

// ---- Output gate and fp8 quantiser as the merge's epilogue (attn_paged_gate_quant) ----
//
// A gated attention's merged row feeds gate_quant_fp8: bf16(sigmoid(gate)) times the row, rounded to
// bf16, then E4M3 codes with one scale per 128 columns. A merge row is one (token, head) pair and a
// scale group is 128 columns, so the `_gq` forms finish the row in registers instead of in a second
// dispatch.
//
// Byte-identical to gate_quant_fp8: gate rounded to bf16 before the multiply, product rounded, scale
// = group absmax / 448 (1 at zero), codes clamped to +-448, and the bf16 product stored to `out`. A
// padded slot merges to zeros and takes the same epilogue. GQ == 2 is the int8 form (scale amax /
// 127, round to nearest-even, r3dh_q8.h).
struct HaloGateQuant {
    const uint16_t* g;          // gate, row `job` at g + job * g_ld
    uint8_t*        q;          // E4M3 (or int8, `i8`) codes, row `job` at q + job * q_ld
    float*          s;          // one scale per 128 columns, row `job` at s + job * s_ld
    unsigned        g_ld, q_ld, s_ld;
    int             i8;         // read by the launcher only: which combine to instantiate
    // GQ 3 (attn_paged_gate_had_quant): the int8 form with the width-128 Hadamard between the
    // bf16 product and the absmax, byte-identical to gate_had_quant_i8g: `out` keeps the unrotated
    // product, and the stages run by ascending stride as r3dh_fwht_wave's do, whose butterflies
    // give the same bits under any thread map. Read by the launcher only, as `i8`.
    int             rot;
};
constexpr int kHaloGqGroup = 128;

__device__ __forceinline__ uint16_t r3dh_gq_gate(uint16_t gb, uint16_t xb) {
    const float    gv = bf16_to_f32(gb);
    const uint16_t ab = f32_to_bf16(1.0f / (1.0f + expf(-gv)));
    return f32_to_bf16(bf16_to_f32(ab) * bf16_to_f32(xb));
}
__device__ __forceinline__ float r3dh_gq_clamp(float v) { return fminf(fmaxf(v, -448.0f), 448.0f); }

// The plain decode kernel, and the chained one (r3dh_chain.h) over the same body.
template<int NWARPS, int TILE, int HEAD_DIM, int GQA, int BS, int KVP, int OPT,
         int WIN = 0>
__global__ __launch_bounds__(NWARPS * r3dh_dec_ds(HEAD_DIM) * 32)
void r3dh_attn_decode_kernel(const HaloArgs a, int splits)
{
    r3dh_attn_decode_body<NWARPS, TILE, HEAD_DIM, GQA, BS, KVP, OPT, WIN>(a, splits);
}
template<int NWARPS, int TILE, int HEAD_DIM, int GQA, int BS, int KVP, int OPT,
         int WIN = 0>
__global__ __launch_bounds__(NWARPS * r3dh_dec_ds(HEAD_DIM) * 32)
void r3dh_r4dchain_attn_decode(const HaloArgs a, int splits)
{
    r3dh_chain_wait();
    r3dh_attn_decode_body<NWARPS, TILE, HEAD_DIM, GQA, BS, KVP, OPT, WIN>(a, splits);
    r3dh_chain_done();
}

// Vectorised merge, used by the h256 launcher whenever the split count fits a wave. Bit-identical
// to splitkv_combine_body below; only the thread map differs. One wave owns one output row and each
// lane HEAD_DIM/32 dims, so a segment is one 16-byte load per lane; a block carries JPB rows. No
// barrier and no LDS, so rows in one block may have different contexts and segment counts.
template<int HEAD_DIM, int CHAINS, int PF16, int JPB, int WIN, int GQ, int ROT = 0>
__device__ __forceinline__
void splitkv_combine_vec_body(const HaloArgs& a, int splits, int tile, const HaloGateQuant& gq)
{
    constexpr int DPL = HEAD_DIM / 32;                 // dims a lane owns
    const int lane = threadIdx.x & 31;
    const int job  = blockIdx.x * JPB + (int)(threadIdx.x >> 5);
    if (job >= r3dh_q_total(a) * a.q_heads) return;
    const int tok = job / a.q_heads;
    if (a.cu_q && (tok < a.cu_q[0] || tok >= a.cu_q[a.num_seqs])) return;
    const int seq = r3dh_q_seq(a.cu_q, a.num_seqs, a.q_len, tok);
    const int ctx = a.seqused_k[seq];
    uint16_t* outp = (uint16_t*)a.out + (size_t)job * HEAD_DIM + lane * DPL;

    /* Plain store, or gated + quantised. A lane's DPL columns lie in one 128-column group of
     * 128 / DPL lanes, so the group absmax is a butterfly over those lanes only. */
    auto finish = [&](const uint16_t (&ob)[DPL]) {
        if constexpr (!GQ) {
            union { uint4 u4; uint2 u2; uint16_t w[DPL]; } o_;
#pragma unroll
            for (int j = 0; j < DPL; ++j) o_.w[j] = ob[j];
            if (DPL == 8) *(uint4*)outp = o_.u4; else *(uint2*)outp = o_.u2;
        } else {
            constexpr int LPG = kHaloGqGroup / DPL;     // lanes a scale group
            static_assert(DPL == 8 || DPL == 4, "a lane's columns are one or two dwords of codes");
            const uint16_t* gp = gq.g + (size_t)job * gq.g_ld + lane * DPL;
            union { uint4 u4; uint2 u2; uint16_t w[DPL]; } gi, o_;
            if (DPL == 8) gi.u4 = *(const uint4*)gp; else gi.u2 = *(const uint2*)gp;
            float v[DPL];
            float m = 0.0f;
#pragma unroll
            for (int j = 0; j < DPL; ++j) {
                o_.w[j] = r3dh_gq_gate(gi.w[j], ob[j]);
                v[j] = bf16_to_f32(o_.w[j]);
                if constexpr (GQ != 3) m = fmaxf(m, fabsf(v[j]));
            }
            if (DPL == 8) *(uint4*)outp = o_.u4; else *(uint2*)outp = o_.u2;
            if constexpr (GQ == 3) {
                /* the rotated codes: the absmax is taken over the transformed values */
                r3dh_fwht_part<DPL, LPG>(v, lane);
#pragma unroll
                for (int j = 0; j < DPL; ++j) m = fmaxf(m, fabsf(v[j]));
            }
            if constexpr (LPG > 16) m = fmaxf(m, r3dh_xor_lane<16>(m));
            if constexpr (LPG > 8)  m = fmaxf(m, r3dh_xor_lane<8>(m));
            m = fmaxf(m, r3dh_xor_lane<4>(m));
            m = fmaxf(m, r3dh_xor_lane<2>(m));
            m = fmaxf(m, r3dh_xor_lane<1>(m));
            const float sc  = m > 0.0f ? m * (1.0f / q8_top<GQ >= 2>()) : 1.0f;
            const float inv = 1.0f / sc;
            if ((lane % LPG) == 0) gq.s[(size_t)job * gq.s_ld + (lane * DPL) / kHaloGqGroup] = sc;
            uint32_t pk[DPL / 4];
#pragma unroll
            for (int w = 0; w < DPL / 4; ++w)
                pk[w] = q8_pack4<GQ >= 2>(v[4 * w + 0], v[4 * w + 1], v[4 * w + 2], v[4 * w + 3],
                                          inv);
            uint8_t* qp = gq.q + (size_t)job * gq.q_ld + lane * DPL;
            if (DPL == 8) *(uint2*)qp = make_uint2(pk[0], pk[DPL / 4 - 1]);
            else          *(uint32_t*)qp = pk[0];
        }
    };

    if (ctx <= 0) {                                    // padded slot: zeros, read nothing
        uint16_t ob[DPL];
#pragma unroll
        for (int i = 0; i < DPL; ++i) ob[i] = 0;
        finish(ob);
        return;
    }
    const int nef = r3dh_attn_tiles(ctx, tile)
                  - (WIN ? r3dh_attn_wlo(ctx, r3dh_q_len(a.cu_q, seq, a.q_len), 0, a.window) / tile : 0);
    const int tp_ = (nef + splits - 1) / splits;
    const int u   = (nef + tp_ - 1) / tp_;
    const size_t nrow = (size_t)r3dh_q_total(a) * a.q_heads * splits;
    const size_t base = (size_t)job * splits;

    const float* sm; const float* sl;
    if (PF16) { const uint16_t* so = (const uint16_t*)a.scratch;
                sm = (const float*)(so + nrow * HEAD_DIM); sl = sm + nrow; }
    else      { const float* so = (const float*)a.scratch;
                sm = so + nrow * HEAD_DIM; sl = sm + nrow; }

    // max is order-independent and wave-uniform, so it is a scalar walk. The sum reproduces the
    // LDS tree's association (stride-32 pre-accumulation, then xor butterfly 16..1) so results
    // match the non-vector merge bit for bit.
    float gmax = -INFINITY;
    for (int s = 0; s < u; ++s) gmax = fmaxf(gmax, sm[base + s]);
    float tot = 0.0f;
    for (int s = lane; s < u; s += 32) {
        const float mm = sm[base + s];
        const float w  = (mm <= -3.0e38f) ? 0.0f : ex2(mm - gmax);
        tot += w * sl[base + s];
    }
    tot = r3dh_wave_sum(tot);

    float ch[CHAINS][DPL];
#pragma unroll
    for (int i = 0; i < CHAINS; ++i)
#pragma unroll
        for (int j = 0; j < DPL; ++j) ch[i][j] = 0.0f;

    auto wgt = [&](int sx) {
        const float mm = sm[base + sx];
        const float w  = (mm <= -3.0e38f) ? 0.0f : ex2(mm - gmax);
        return PF16 ? w * sl[base + sx] : w;
    };

    int s = 0;
    if (PF16) {
        const uint16_t* op = (const uint16_t*)a.scratch + base * HEAD_DIM + lane * DPL;
        // One aligned access per lane per segment: 16 bytes at head_dim 256, 8 at 128.
        union { uint4 u4; uint2 u2; __fp16 h[DPL]; } r;
        auto rd = [&](int sx) {
            if (DPL == 8) r.u4 = *(const uint4*)(op + (size_t)sx * HEAD_DIM);
            else          r.u2 = *(const uint2*)(op + (size_t)sx * HEAD_DIM);
        };
        for (; s + CHAINS <= u; s += CHAINS) {
#pragma unroll
            for (int i = 0; i < CHAINS; ++i) {
                rd(s + i);
                const float w = wgt(s + i);
#pragma unroll
                for (int j = 0; j < DPL; ++j) ch[i][j] = fmaf(w, (float)r.h[j], ch[i][j]);
            }
        }
        for (; s < u; ++s) {
            rd(s);
            const float w = wgt(s);
#pragma unroll
            for (int j = 0; j < DPL; ++j) ch[0][j] = fmaf(w, (float)r.h[j], ch[0][j]);
        }
    } else {
        const float* op = (const float*)a.scratch + base * HEAD_DIM + lane * DPL;
        for (; s + CHAINS <= u; s += CHAINS) {
#pragma unroll
            for (int i = 0; i < CHAINS; ++i) {
                const float* p = op + (size_t)(s + i) * HEAD_DIM;
                const float w = wgt(s + i);
#pragma unroll
                for (int j = 0; j < DPL; ++j) ch[i][j] = fmaf(w, p[j], ch[i][j]);
            }
        }
        for (; s < u; ++s) {
            const float* p = op + (size_t)s * HEAD_DIM;
            const float w = wgt(s);
#pragma unroll
            for (int j = 0; j < DPL; ++j) ch[0][j] = fmaf(w, p[j], ch[0][j]);
        }
    }

    const int kvh = (job % a.q_heads) / (a.q_heads / a.kv_heads);   /* the query group */
    const int krep = a.kv_rep > 1 ? a.kv_rep : 1;                    /* its cache head: kvh / krep */
    const float vd = a.v_descale ? a.v_descale[seq * (a.kv_heads / krep) + kvh / krep] : 1.0f;
    float of[DPL];
#pragma unroll
    for (int j = 0; j < DPL; ++j) {
        float av = 0.0f;
#pragma unroll
        for (int i = 0; i < CHAINS; ++i) av += ch[i][j];
        // (av * vd) / tot in this order; folding vd/tot first rounds differently (one bf16 ULP).
        of[j] = tot > 0.0f ? av * vd / tot : 0.0f;
    }
    // ROT: the partials are in the rotated cache's basis (O_I4R), so the merged row is un-rotated
    // once, in f32, before it is rounded (r3d_kv_i4r.h); a lane's DPL dims are r3dh_fwht_wave's map.
    if constexpr (ROT) r3d_i4r::unrot_wave<HEAD_DIM>(of, lane);
    uint16_t ob[DPL];
#pragma unroll
    for (int j = 0; j < DPL; ++j) ob[j] = f32_to_bf16(of[j]);
    finish(ob);
}

template<int HEAD_DIM, int CHAINS, int PF16, int JPB, int WIN = 0, int ROT = 0>
__global__ __launch_bounds__(32 * JPB)
void r3dh_attn_splitkv_combine_vec_kernel(const HaloArgs a, int splits, int tile)
{
    splitkv_combine_vec_body<HEAD_DIM, CHAINS, PF16, JPB, WIN, 0, ROT>(a, splits, tile,
                                                                       HaloGateQuant{});
}
template<int HEAD_DIM, int CHAINS, int PF16, int JPB, int WIN = 0, int ROT = 0>
__global__ __launch_bounds__(32 * JPB)
void r3dh_r4dchain_attn_splitkv_combine_vec(const HaloArgs a, int splits, int tile)
{
    r3dh_chain_wait();
    splitkv_combine_vec_body<HEAD_DIM, CHAINS, PF16, JPB, WIN, 0, ROT>(a, splits, tile,
                                                                       HaloGateQuant{});
    r3dh_chain_done();
}
template<int HEAD_DIM, int CHAINS, int PF16, int JPB, int WIN = 0, int GQ = 1, int ROT = 0>
__global__ __launch_bounds__(32 * JPB)
void r3dh_attn_splitkv_combine_vec_gq_kernel(const HaloArgs a, int splits, int tile,
                                             const HaloGateQuant gq)
{
    splitkv_combine_vec_body<HEAD_DIM, CHAINS, PF16, JPB, WIN, GQ, ROT>(a, splits, tile, gq);
}

// Merge. PF16=1 reads normalised f16 partials and folds l into the weight; PF16=0 reads
// unnormalised f32 partials with l summed separately. Both walk segments in fixed index order so
// rounding never depends on workgroup scheduling.
template<int HEAD_DIM, int CHAINS, int PF16, int WIN, int GQ, int ROT = 0>
__device__ __forceinline__
void splitkv_combine_body(const HaloArgs& a, int splits, int tile, const HaloGateQuant& gq)
{
    R3DH_DYN_LDS(float, sw);
    __shared__ float red[HEAD_DIM];
    const int job = blockIdx.x, d = threadIdx.x;
    const int tok = job / a.q_heads;
    if (a.cu_q && (tok < a.cu_q[0] || tok >= a.cu_q[a.num_seqs])) return;
    const int seq = r3dh_q_seq(a.cu_q, a.num_seqs, a.q_len, tok);
    const int ctx = a.seqused_k[seq];

    /* One thread per column, so a 128-column scale group is four waves, combined through `red`.
     * Reusing `red` is safe: its last read (the total) is behind a barrier before the merge loop,
     * and a padded slot never used it. */
    auto finish = [&](uint16_t ob) {
        uint16_t* op = (uint16_t*)a.out + (size_t)job * HEAD_DIM + d;
        if constexpr (!GQ) {
            *op = ob;
        } else {
            constexpr int WPG = kHaloGqGroup / 32;         // waves a scale group
            const uint16_t h = r3dh_gq_gate(gq.g[(size_t)job * gq.g_ld + d], ob);
            *op = h;
            float v = bf16_to_f32(h);
            if constexpr (GQ == 3) {
                /* Strides 1 to 16 pair lanes of the wave; 32 and 64 pair waves of the group, two
                 * exchanges through `red`, each read behind the barrier after its store and ahead
                 * of the next. */
                r3dh_fwht_part<1, 32>(&v, d & 31);
#pragma unroll
                for (int hs = 32; hs < kHaloGqGroup; hs <<= 1) {
                    red[d] = v;
                    __syncthreads();
                    const float o = red[d ^ hs];
                    v = __int_as_float(__float_as_int(v) ^ ((d & hs) ? 0x80000000u : 0u)) + o;
                    __syncthreads();
                }
            }
            const float m = r3dh_wave_max(fabsf(v));
            if ((d & 31) == 0) red[d / 32] = m;
            __syncthreads();
            const int g0 = (d / kHaloGqGroup) * WPG;
            float gm = red[g0];
#pragma unroll
            for (int w = 1; w < WPG; ++w) gm = fmaxf(gm, red[g0 + w]);
            const float sc  = gm > 0.0f ? gm * (1.0f / q8_top<GQ >= 2>()) : 1.0f;
            const float inv = 1.0f / sc;
            if ((d % kHaloGqGroup) == 0) gq.s[(size_t)job * gq.s_ld + d / kHaloGqGroup] = sc;
            if constexpr (GQ >= 2) {
                gq.q[(size_t)job * gq.q_ld + d] =
                    (uint8_t)(int)rintf(fminf(fmaxf(v * inv, -127.0f), 127.0f));
            } else {
                // gfx1151 has no v_cvt_pk_fp8_f32; r3dh_fp8_wmma.h's twin has its shape.
                const int p = r3dh_fp8::cvt_pk_fp8_f32(r3dh_gq_clamp(v * inv), 0.0f, 0, false);
                gq.q[(size_t)job * gq.q_ld + d] = (uint8_t)(p & 0xff);
            }
        }
    };

    // A padded slot (ctx 0) would divide by zero below; write zeros and stop. ctx is block-uniform,
    // so the barriers below stay matched.
    if (ctx <= 0) { finish(0); return; }
    // Segment count, derived exactly as in the decode kernel, including the window's tile floor;
    // otherwise the merge would read partials no segment wrote.
    const int nef = r3dh_attn_tiles(ctx, tile)
                  - (WIN ? r3dh_attn_wlo(ctx, r3dh_q_len(a.cu_q, seq, a.q_len), 0, a.window) / tile : 0);
    const int tp_ = (nef + splits - 1) / splits;
    const int u   = (nef + tp_ - 1) / tp_;
    const size_t nrow = (size_t)r3dh_q_total(a) * a.q_heads * splits;
    const size_t base = (size_t)job * splits;

    const float* sm; const float* sl;
    if (PF16) { const uint16_t* so = (const uint16_t*)a.scratch;
                sm = (const float*)(so + nrow * HEAD_DIM); sl = sm + nrow; }
    else      { const float* so = (const float*)a.scratch;
                sm = so + nrow * HEAD_DIM; sl = sm + nrow; }

    float gmax = -INFINITY;
    for (int s = d; s < u; s += HEAD_DIM) gmax = fmaxf(gmax, sm[base + s]);
    red[d] = gmax; __syncthreads();
    for (int off = HEAD_DIM / 2; off; off >>= 1) {
        if (d < off) red[d] = fmaxf(red[d], red[d + off]);
        __syncthreads();
    }
    gmax = red[0]; __syncthreads();

    float tot = 0.0f;
    for (int s = d; s < u; s += HEAD_DIM) {
        const float mm = sm[base + s];
        float w = (mm <= -3.0e38f) ? 0.0f : ex2(mm - gmax);
        if (PF16) { w *= sl[base + s]; sw[s] = w; tot += w; }
        else      { sw[s] = w;         tot += w * sl[base + s]; }
    }
    red[d] = tot; __syncthreads();
    for (int off = HEAD_DIM / 2; off; off >>= 1) {
        if (d < off) red[d] += red[d + off];
        __syncthreads();
    }
    tot = red[0]; __syncthreads();

    float ch[CHAINS];
#pragma unroll
    for (int i = 0; i < CHAINS; ++i) ch[i] = 0.0f;
    int s = 0;
    if (PF16) {
        const uint16_t* op = (const uint16_t*)a.scratch + base * HEAD_DIM + d;
        for (; s + CHAINS <= u; s += CHAINS) {
#pragma unroll
            for (int i = 0; i < CHAINS; ++i)
                ch[i] = fmaf(sw[s + i], (float)__builtin_bit_cast(
                    __fp16, op[(size_t)(s + i) * HEAD_DIM]), ch[i]);
        }
        for (; s < u; ++s)
            ch[0] = fmaf(sw[s], (float)__builtin_bit_cast(__fp16, op[(size_t)s * HEAD_DIM]), ch[0]);
    } else {
        const float* op = (const float*)a.scratch + base * HEAD_DIM + d;
        for (; s + CHAINS <= u; s += CHAINS) {
#pragma unroll
            for (int i = 0; i < CHAINS; ++i)
                ch[i] = fmaf(sw[s + i], op[(size_t)(s + i) * HEAD_DIM], ch[i]);
        }
        for (; s < u; ++s) ch[0] = fmaf(sw[s], op[(size_t)s * HEAD_DIM], ch[0]);
    }
    float av = 0.0f;
#pragma unroll
    for (int i = 0; i < CHAINS; ++i) av += ch[i];

    const int kvh = (job % a.q_heads) / (a.q_heads / a.kv_heads);   /* the query group */
    const int krep = a.kv_rep > 1 ? a.kv_rep : 1;                    /* its cache head: kvh / krep */
    const float vd = a.v_descale ? a.v_descale[seq * (a.kv_heads / krep) + kvh / krep] : 1.0f;
    float x = tot > 0.0f ? av * vd / tot : 0.0f;
    if constexpr (ROT) {
        /* The row's un-rotation (O_I4R): its columns through `red`, wave 0 transforms the row a
         * lane's HEAD_DIM / 32 dims at a time (r3dh_fwht_wave's map, as the vectorised merge holds
         * it, so both forms give the same bits), and each thread reads its column back. `red` is
         * free here (the total was read behind a barrier); the last barrier keeps finish's writes
         * to it behind every read. libr4d's, unchanged. */
        constexpr int VPL = HEAD_DIM / 32;
        red[d] = x;
        __syncthreads();
        if (d < 32) {
            float v[VPL];
#pragma unroll
            for (int j = 0; j < VPL; ++j) v[j] = red[d * VPL + j];
            r3d_i4r::unrot_wave<HEAD_DIM>(v, d);
#pragma unroll
            for (int j = 0; j < VPL; ++j) red[d * VPL + j] = v[j];
        }
        __syncthreads();
        x = red[d];
        __syncthreads();
    }
    finish(f32_to_bf16(x));
}

template<int HEAD_DIM, int CHAINS, int PF16, int WIN = 0, int ROT = 0>
__global__ __launch_bounds__(HEAD_DIM)
void r3dh_attn_splitkv_combine_kernel(const HaloArgs a, int splits, int tile)
{
    splitkv_combine_body<HEAD_DIM, CHAINS, PF16, WIN, 0, ROT>(a, splits, tile, HaloGateQuant{});
}
template<int HEAD_DIM, int CHAINS, int PF16, int WIN = 0, int ROT = 0>
__global__ __launch_bounds__(HEAD_DIM)
void r3dh_r4dchain_attn_splitkv_combine(const HaloArgs a, int splits, int tile)
{
    r3dh_chain_wait();
    splitkv_combine_body<HEAD_DIM, CHAINS, PF16, WIN, 0, ROT>(a, splits, tile, HaloGateQuant{});
    r3dh_chain_done();
}
template<int HEAD_DIM, int CHAINS, int PF16, int WIN = 0, int GQ = 1, int ROT = 0>
__global__ __launch_bounds__(HEAD_DIM)
void r3dh_attn_splitkv_combine_gq_kernel(const HaloArgs a, int splits, int tile,
                                         const HaloGateQuant gq)
{
    splitkv_combine_body<HEAD_DIM, CHAINS, PF16, WIN, GQ, ROT>(a, splits, tile, gq);
}

// The gated merges are instantiated by the bs4 and gqa12 units that include this body and by this
// unit's own ghq rows below; compile-check them here too so a change to the body cannot break those
// units silently. Taking a kernel template's address instantiates it.
__attribute__((used)) static void* const kHaloGqInst[] = {
    (void*)&r3dh_attn_splitkv_combine_vec_gq_kernel<256, 4, 1, 2, 0, 1>,
    (void*)&r3dh_attn_splitkv_combine_vec_gq_kernel<256, 4, 1, 2, 0, 2>,
    (void*)&r3dh_attn_splitkv_combine_gq_kernel<256, 4, 1, 0, 1>,
    (void*)&r3dh_attn_splitkv_combine_gq_kernel<256, 4, 1, 0, 2>,
    (void*)&r3dh_attn_splitkv_combine_vec_gq_kernel<256, 4, 1, 2, 0, 3>,
    (void*)&r3dh_attn_splitkv_combine_gq_kernel<256, 4, 1, 0, 3>,
};

// ---- host helpers shared by the paged decode dispatches -----------------------------------------

// Split law of the full-attention legs (h256/gqa6 and the gqa8 family): as many workgroups as fit
// under 128 (grid = splits * kv_heads * num_seqs), at least two tiles per segment. It depends on
// gqa only through the row count, and on head_dim only through split-D's wave count.
//
// floor(128 / units), not a power of two: a power of two leaves 96-112 workgroups at 3, 5, 6 and 7
// requests, and floor is 2-20% faster there. Staying under a multiple of 64 matters (at five
// requests, 13 splits = 130 workgroups is three rounds of 64 and slower than 12).
//
// Fewer splits mainly save partial-buffer traffic (seqs x q_len x q_heads x splits rows of head_dim
// f16, written once and read once). The target is 256 workgroups where a workgroup has one or two
// waves (q_len * gqa <= 32), 128 otherwise: a one- or two-wave workgroup keeps too few KV bytes in
// flight to load the card's DRAM at 128. Under split-D (head 256) the same band is a four-wave
// workgroup (the launch takes the two-tile kernel for one tile), five of which fit a WGP's LDS:
// 192 is about two rounds of them: against 256, within 2% at 16K context and 5-26% faster at 2K.
static inline int r3dh_decode_splits(const HaloArgs* a, int tile) {
    if (a->splits > 0) return a->splits;
    const int tiles = (a->max_ctx + tile - 1) / tile;
    const int units = std::max(1, a->kv_heads * a->num_seqs);
    const int gqa = a->kv_heads > 0 ? std::max(1, a->q_heads / a->kv_heads) : 1;
    int s = (a->q_len * gqa > 32 ? 128 : r3dh_dec_ds(a->head_dim) > 1 ? 192 : 256) / units;
    const int cap = tiles / 2;
    if (s > cap) s = cap;
    if (s > tiles) s = tiles;
    if (s < 1) s = 1;
    return s;
}

// Split law of the windowed legs (the DFlash2 drafter at h128/gqa4, Gemma 4 at h256/gqa2): target
// 192 workgroups, round down to a power of two (min 16), keep at least two tiles per segment, then
// step up off splits * units == 256, a slow spot for these geometries. The tile count comes from
// the window when one is set, since that is the span the kernel walks.
[[maybe_unused]] static inline int r3dh_decode_splits_win(const HaloArgs* a, int tile) {
    if (a->splits > 0) return a->splits;
    const int span  = (a->window > 0 && a->window + a->q_len < a->max_ctx)
                    ? a->window + a->q_len : a->max_ctx;
    const int tiles = (span + tile - 1) / tile;
    const int units = std::max(1, a->kv_heads * a->num_seqs);
    const int raw   = 192 / units;
    int s = 128;
    while (s > 16 && s > raw) s >>= 1;
    const int cap = tiles / 2;
    while (s > 16 && s > cap) s >>= 1;
    if (s > tiles) s = tiles;
    if (s < 1) s = 1;
    if (s * units == 256 && s * 2 <= tiles) s <<= 1;
    return s;
}

// Bytes of split-KV partials one decode launch needs, the same for both cache dtypes: f16 O/l plus
// m and l under O_PF16, else f32 O plus m and l.
static inline long r3dh_decode_scratch(const HaloArgs* a, int splits, int opt) {
    const long rows = (long)r3dh_q_total(*a) * a->q_heads;
    return (opt & O_PF16) ? rows * splits * (long)(a->head_dim * 2 + 8)
                          : rows * splits * (long)(a->head_dim + 2) * 4L;
}

// ---- the launch ---------------------------------------------------------------------------------
// Everything below this line is shared host code: the option set and merge constants of the paged
// decode, one launch helper and one scratch helper per geometry. This file is a BODY -- a wrapper
// unit `#include`s it as text and is what R3DH_UNITS compiles (PORTING.md §3) -- so it defines no
// `extern "C"` entry point of its own: a geometry's entries (`<geom>_*kv`, `*_scratch_bytes`, its
// plugin rows) live in the paged unit that owns that geometry, because two units may not define the
// same symbol.
//
// Pooled earlier geometry is a hard gate: anything else is rejected. Decode prefetches two K
// fragments per WMMA group, not four: four costs 8 more VGPRs at the peak of the QK loop and spills
// 18, reloading part of the query from scratch on every tile.
#define R3DH_D_TILE 16
// The h256/gqa6 option set; a geometry whose registers differ says so in its own unit. F16 16-bit
// operands, mask skip, folded query scale, K read straight from the paged cache, f16 partials,
// contiguous-k fragments, prefetch 2 + scheduling barrier, dot2 row sum, block table in SGPRs, V
// prefetched across the m-tile loop, LDS-scoped barrier.
#define R3DH_D_OPT  3429947
// Output rows (waves) per block in the vectorised merge. 1, 2 and 4 are within 1%; 2 is best on
// average.
#define R3DH_D_JPB 2
// Minimum output rows for the vectorised merge. It gives a row 32 lanes instead of 256, trading
// parallelism for 8x fewer loads, which pays only when there are enough rows to fill the GPU; the
// crossover is ~192 rows.
#define R3DH_D_VECMIN 256

/* Bytes of the split-KV partials one launch of this option set needs, from the split law the
 * launcher will use: the windowed law under WIN (its tile count comes from the span the kernel
 * walks, not from max_ctx), the full-attention one otherwise. The cache's row bytes and the
 * merge's PF16 enter through the option set, head_dim through the args. */
template <int OPT, int WIN = 0>
static inline long decode_scratch_bytes(const HaloArgs* a) {
    return r3dh_decode_scratch(a, WIN ? r3dh_decode_splits_win(a, R3DH_D_TILE)
                                      : r3dh_decode_splits(a, R3DH_D_TILE), OPT);
}

/* Split-KV partial buffer size at declare time, for a plugin row's scratch hook.
 *
 * Declare passes parameters and no tensors (the batch is not known yet), so parameters are the
 * primary source and tensors the fallback. Reading tensors first would refuse every attn_paged row
 * with "invalid argument". q_len is the band's upper bound, since the region is sized once for the
 * worst step.
 *
 * The size is the maximum over every sequence count up to max_seqs: S * splits(S) is not monotone
 * in S (the law is a closed form, so the sweep is cheap).
 *
 * `row`: a token's bytes in a (block, head) page (fill_paged_row), 0 for 2 * head_dim; `rep`: the
 * launch maps each cache head onto `rep` query groups (HaloArgs::kv_rep), so the split law counts
 * groups, `rep` of them a cache head; `q_pitched`: q may be a slice of a wider row
 * (attn_paged_qrow). */
template <int HEAD_DIM, int GQA, int BS, int OPT, int WIN = 0>
static int64_t decode_scratch(const RadArgs* a, long long row = 0, int rep = 1,
                              bool q_pitched = false) {
    const int sp = split_of(a);
    if (sp < 0) return R3DH_NO(RAD_E_INVAL);

    HaloArgs r;
    const long long n_head   = r3dh_geti_or(a, "n_head", 0);
    const long long max_seqs = r3dh_geti_or(a, "max_seqs", 0);
    if (n_head > 0 && max_seqs > 0) {
        std::memset(&r, 0, sizeof(r));
        r.head_dim  = HEAD_DIM;
        r.q_heads   = (int)n_head;
        const long long gqa = r3dh_geti_or(a, "gqa", GQA);
        r.kv_heads  = (int)(gqa > 0 ? n_head / gqa : n_head) * rep;
        r.kv_rep    = rep;
        r.num_seqs  = (int)max_seqs;
        r.q_len     = (int)r3dh_geti_or(a, "q_len", 1);
        r.max_ctx   = (int)r3dh_geti_or(a, "max_ctx", 0);
        r.block_size = (int)r3dh_geti_or(a, "block_size", BS);
        /* The windowed law's span, so a windowed geometry is not sized against the full one. */
        r.window    = (int)r3dh_geti_or(a, "window", 0);
        r.splits    = sp;
        /* max_ctx feeds only the split law. Zero would pick one split and undersize the buffer for
         * a launch that later picks more, so refuse. */
        if (r.max_ctx <= 0) return R3DH_NO(RAD_E_INVAL);
        int64_t worst = 0;
        for (long long n = 1; n <= max_seqs; ++n) {
            r.num_seqs = (int)n;
            const int64_t need = (int64_t)decode_scratch_bytes<OPT, WIN>(&r);
            if (need > worst) worst = need;
        }
        return worst;
    }

    int rc = fill_paged_row(a, &r, HEAD_DIM, row > 0 ? row : 2LL * HEAD_DIM, q_pitched);
    if (rc != RAD_OK) return rc;
    r.kv_heads *= rep;
    r.kv_rep = rep;
    r.splits = sp;
    return (int64_t)decode_scratch_bytes<OPT, WIN>(&r);
}

/* Operands plus the scratch check, shared by every decode plugin wrapper. `rep` and `q_pitched` are
 * the two views the decode rows add to attn_paged's eight operands (HaloArgs::kv_rep, q_ld). */
template <int HEAD_DIM, int GQA, int BS, int OPT, int WIN = 0>
static int decode_common(const RadArgs* a, HaloArgs* r, long long row = 0, int rep = 1,
                         bool q_pitched = false) {
    const int sp = split_of(a);
    if (sp < 0) return R3DH_NO(RAD_E_INVAL);
    int rc = fill_paged_row(a, r, HEAD_DIM, row > 0 ? row : 2LL * HEAD_DIM, q_pitched);
    if (rc != RAD_OK) return rc;
    /* A QLD instance reads q_ld whatever q is: dense is the pitch q_heads * head_dim. */
    if (q_pitched && r->q_ld == 0) r->q_ld = (long)r->q_heads * HEAD_DIM;
    /* Each cache head serves `rep` query groups: the kernel's grid and its gqa test count groups. */
    r->kv_heads *= rep;
    r->kv_rep = rep;
    r->splits = sp;
    const int64_t need = (int64_t)decode_scratch_bytes<OPT, WIN>(r);
    if (!a->scratch || a->scratch_bytes < need) return R3DH_NO(RAD_E_SCRATCH);
    return RAD_OK;
}

// The launch. One helper for every split-KV decode geometry this body serves: head_dim, queries per
// KV head, KV page size, the option set and the window bit are the template's, and the geometry's
// unit instantiates it. The three geometry parameters are a hard gate (a mismatch is a selection
// bug and returns the code that names which); WIN picks the split law and compiles the window walk
// in; KVP picks the cache reader (0 = E4M3 codes with per-(seq,head) descales, 1 = bf16).
//
// A non-null `gq` adds the output gate and the fp8/int8 quantiser to the merge's epilogue
// (attn_paged_gate_quant) instead of a second dispatch; a gated row has no chained form, so it
// always takes the plain launch, as libr4d's does.
//
// Returns 0, a negative code for a shape this instantiation does not serve, or -100 - hipError_t.
//
// MAXR: the q_len * gqa rows one workgroup may hold, 64 (four row tiles) unless the geometry's unit
// raises it to 128, which takes eight row tiles past four (gqa 16: a verify of seven drafts in the
// decode kernel); a row tile past the last query row computes a copy of it and stores nothing.
template <int HEAD_DIM, int GQA, int BS, int OPT, int KVP, int WIN = 0, int MAXR = 64>
static int decode_launch(const HaloArgs* a, hipStream_t s, const HaloGateQuant* gq = nullptr) {
    static_assert(MAXR == 64 || (MAXR == 128 && r3dh_dec_ds(HEAD_DIM) == 1) || MAXR < 64,
                  "eight row tiles only where a row tile is one wave");
    constexpr int TILE = R3DH_D_TILE, JPB = R3DH_D_JPB, VECMIN = R3DH_D_VECMIN;
    constexpr int PF16 = (OPT & O_PF16) ? 1 : 0;
    if (a->head_dim != HEAD_DIM || a->block_size != BS) return -1;
    if (a->q_heads / a->kv_heads != GQA) return -2;
    const int rows = a->q_len * GQA;
    if (rows > MAXR) return -4;                 // verify width MAXR / gqa, i.e. q_len <= 64 / GQA
    const int nw = (rows + 15) / 16;            // gqa-aligned height (split-D rounds it below)
    const int splits = WIN ? r3dh_decode_splits_win(a, TILE) : r3dh_decode_splits(a, TILE);

#define R3DH_D_LAUNCH(NW)                                                                           \
    if (a->chain)                                                                                   \
        hipLaunchKernelGGL((r3dh_r4dchain_attn_decode<NW, TILE, HEAD_DIM, GQA, BS, KVP, OPT, WIN>),     \
                           dim3(splits, a->kv_heads, a->num_seqs), dim3(NW * r3dh_dec_ds(HEAD_DIM) * 32), 0, s, *a, splits); \
    else                                                                                            \
        hipLaunchKernelGGL((r3dh_attn_decode_kernel<NW, TILE, HEAD_DIM, GQA, BS, KVP, OPT, WIN>),   \
                           dim3(splits, a->kv_heads, a->num_seqs), dim3(NW * r3dh_dec_ds(HEAD_DIM) * 32), 0, s, *a, splits)
    // Split-D (head 256) launches only the two- and four-tile kernels: one row tile takes two, three
    // take four, the extra tile's rows clamped to the last query and never stored. A one-tile
    // workgroup is two waves staging a whole K and V tile, eight uint4 a thread, too many for the V
    // prefetch: 3-5% slower at q_len 1-2 and 16K context, though 2-14% faster at 2K, where the
    // dead tile's WMMAs are not hidden behind the KV stream. A three-tile one is six waves, which
    // fit a WGP worse than eight: 6-7% slower at q_len 5-8 and 16K, 2% at 2K.
    constexpr int NW1 = r3dh_dec_ds(HEAD_DIM) > 1 ? 2 : 1, NW3 = r3dh_dec_ds(HEAD_DIM) > 1 ? 4 : 3;
    constexpr int NW8 = (MAXR > 64) ? 8 : 4;   // five to eight row tiles take eight (MAXR 128)
    if      (nw == 1) { R3DH_D_LAUNCH(NW1); }
    else if (nw == 2) { R3DH_D_LAUNCH(2); }
    else if (nw == 3) { R3DH_D_LAUNCH(NW3); }
    else if (MAXR > 64 && nw > 4) { R3DH_D_LAUNCH(NW8); }
    else              { R3DH_D_LAUNCH(4); }
#undef R3DH_D_LAUNCH
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return -100 - (int)e;

    // The merge. Both forms produce identical bytes; the vectorised one wins only when there are
    // enough rows to fill the GPU and the split count fits a wave -- its wave sum reproduces the LDS
    // tree's association only while splits <= 64. The gated form carries the gate and the quantiser
    // in the merge's epilogue; GQ 2 is the int8 quantiser and GQ 1 E4M3.
    const int jobs3  = r3dh_q_total(*a) * a->q_heads;
    const bool vec   = splits <= 64 && jobs3 >= VECMIN;
    const int blocks = (jobs3 + JPB - 1) / JPB;
    // A rotated cache's partials are un-rotated in the merge (ROT), in f32 before the row is
    // rounded, so a gated merge's gate and quantiser see the model's basis as they do over i8.
    constexpr int ROT = (OPT & O_I4R) ? 1 : 0;
    if (gq && gq->rot) {
        /* GQ 3: the rotated int8 quantiser (attn_paged_gate_had_quant) */
        if (vec)
            hipLaunchKernelGGL((r3dh_attn_splitkv_combine_vec_gq_kernel<HEAD_DIM, 4, PF16, JPB, WIN, 3, ROT>),
                               dim3(blocks), dim3(32 * JPB), 0, s, *a, splits, TILE, *gq);
        else
            hipLaunchKernelGGL((r3dh_attn_splitkv_combine_gq_kernel<HEAD_DIM, 4, PF16, WIN, 3, ROT>),
                               dim3(jobs3), dim3(HEAD_DIM), splits * sizeof(float), s, *a,
                               splits, TILE, *gq);
    } else if (gq) {
        if (vec && gq->i8)
            hipLaunchKernelGGL((r3dh_attn_splitkv_combine_vec_gq_kernel<HEAD_DIM, 4, PF16, JPB, WIN, 2, ROT>),
                               dim3(blocks), dim3(32 * JPB), 0, s, *a, splits, TILE, *gq);
        else if (vec)
            hipLaunchKernelGGL((r3dh_attn_splitkv_combine_vec_gq_kernel<HEAD_DIM, 4, PF16, JPB, WIN, 1, ROT>),
                               dim3(blocks), dim3(32 * JPB), 0, s, *a, splits, TILE, *gq);
        else if (gq->i8)
            hipLaunchKernelGGL((r3dh_attn_splitkv_combine_gq_kernel<HEAD_DIM, 4, PF16, WIN, 2, ROT>),
                               dim3(jobs3), dim3(HEAD_DIM), splits * sizeof(float), s, *a,
                               splits, TILE, *gq);
        else
            hipLaunchKernelGGL((r3dh_attn_splitkv_combine_gq_kernel<HEAD_DIM, 4, PF16, WIN, 1, ROT>),
                               dim3(jobs3), dim3(HEAD_DIM), splits * sizeof(float), s, *a,
                               splits, TILE, *gq);
    } else if (vec && a->chain) {
        hipLaunchKernelGGL((r3dh_r4dchain_attn_splitkv_combine_vec<HEAD_DIM, 4, PF16, JPB, WIN, ROT>),
                           dim3(blocks), dim3(32 * JPB), 0, s, *a, splits, TILE);
    } else if (vec) {
        hipLaunchKernelGGL((r3dh_attn_splitkv_combine_vec_kernel<HEAD_DIM, 4, PF16, JPB, WIN, ROT>),
                           dim3(blocks), dim3(32 * JPB), 0, s, *a, splits, TILE);
    } else if (a->chain) {
        hipLaunchKernelGGL((r3dh_r4dchain_attn_splitkv_combine<HEAD_DIM, 4, PF16, WIN, ROT>), dim3(jobs3),
                           dim3(HEAD_DIM), splits * sizeof(float), s, *a, splits, TILE);
    } else {
        hipLaunchKernelGGL((r3dh_attn_splitkv_combine_kernel<HEAD_DIM, 4, PF16, WIN, ROT>), dim3(jobs3),
                           dim3(HEAD_DIM), splits * sizeof(float), s, *a, splits, TILE);
    }
    e = hipGetLastError();
    return e == hipSuccess ? 0 : -100 - (int)e;
}

/* ---- the entry points: int8 cache, head_dim 256, 6 queries per KV head, block 16 ---- */
#define A_HEAD_DIM   256
#define A_GQA          6
#define A_BLOCK_SIZE  16
#define A_I8_ROW     516   /* a token's bytes in a (block, head) page: 2 * 256 + 4 */

/* The split-KV partial buffer, sized at declare time from parameters (n_head, max_seqs, max_ctx). */
extern "C" int64_t r3d_rad_attn_decode_h256_i8_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA, A_BLOCK_SIZE, R3DH_D_OPT>(a, A_I8_ROW);
}

extern "C" int r3d_rad_attn_decode_h256_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA, A_BLOCK_SIZE, R3DH_D_OPT>(a, &r, A_I8_ROW);
    if (rc != RAD_OK) return rc;
    return decode_launch<A_HEAD_DIM, A_GQA, A_BLOCK_SIZE, R3DH_D_OPT | O_KVI8, 0>(&r, (hipStream_t)s);
}

/* ---- the rotated int4 / int6 caches (kv-cache-dtype i4r, i6r; abi/rad_kv_i4r.h), head_dim 256,
 * 6 queries per KV head, 4-token pages (the dense Qwen3.5 / 3.8 under a rotated cache,
 * arch/qwen35_fp8): a token's row is 260 or 388 bytes. The query is rotated at load and the merge
 * un-rotates each output row, so q and out stay in the model's basis. Only the default rotation
 * (K and V, RADIANCE_KV_I4R_ROTATE unset or "kv") is served; the ablation settings refuse. */
#define A_BS4          4
#define A_I4R_ROW    260   /* 256 + 4 */
#define A_I6R_ROW    388   /* 1.5 * 256 + 4 */
/* The same body serves gqa 4, 8 and 12 (libr4d's rotated gqa4 / gqa8 / gqa12 rows: Qwen4-35B-A3B's
 * 8 over 1 on QSA pages, Flash-Next's 12): the rotation is per head, so only the head grouping
 * changes. */
template <int GQA, int BITS>
static int decode_rot(const RadArgs* a, RadStream s) {
    if (rad_kv_i4r_rot_mask() != (RAD_KV_I4R_ROT_K | RAD_KV_I4R_ROT_V)) return R3DH_NO(RAD_E_UNSUPPORTED);
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, GQA, A_BS4, R3DH_D_OPT>(
        a, &r, BITS == 6 ? A_I6R_ROW : A_I4R_ROW);
    if (rc != RAD_OK) return rc;
    return decode_launch<A_HEAD_DIM, GQA, A_BS4, R3DH_D_OPT | (BITS == 6 ? O_KVI6R : O_KVI4R), 0>(
        &r, (hipStream_t)s);
}
#define A_ROT_ENTRIES(G)                                                                        \
extern "C" int64_t r3d_rad_attn_decode_h256_gqa##G##_i4r_scratch(const RadArgs* a) {           \
    return decode_scratch<A_HEAD_DIM, G, A_BS4, R3DH_D_OPT>(a, A_I4R_ROW);                      \
}                                                                                               \
extern "C" int64_t r3d_rad_attn_decode_h256_gqa##G##_i6r_scratch(const RadArgs* a) {           \
    return decode_scratch<A_HEAD_DIM, G, A_BS4, R3DH_D_OPT>(a, A_I6R_ROW);                      \
}                                                                                               \
extern "C" int r3d_rad_attn_decode_h256_gqa##G##_i4r(const RadArgs* a, RadStream s) {          \
    return decode_rot<G, 4>(a, s);                                                              \
}                                                                                               \
extern "C" int r3d_rad_attn_decode_h256_gqa##G##_i6r(const RadArgs* a, RadStream s) {          \
    return decode_rot<G, 6>(a, s);                                                              \
}
A_ROT_ENTRIES(4)
A_ROT_ENTRIES(6)
A_ROT_ENTRIES(8)
A_ROT_ENTRIES(12)   /* Qwen3.8 Flash Next: 48 query heads over 4 KV heads, q_len <= 5 */
#undef A_ROT_ENTRIES

/* The bf16 cache: a token's row is 2 * 256 = 512 elements, decode_common's default (row 0).
 * KVP 1 is libhalo's halo_attn_decode_h256_gqa6_bf16kv. */
extern "C" int64_t r3d_rad_attn_decode_h256_bf16_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA, A_BLOCK_SIZE, R3DH_D_OPT>(a);
}

extern "C" int r3d_rad_attn_decode_h256_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA, A_BLOCK_SIZE, R3DH_D_OPT>(a, &r);
    if (rc != RAD_OK) return rc;
    return decode_launch<A_HEAD_DIM, A_GQA, A_BLOCK_SIZE, R3DH_D_OPT, 1>(&r, (hipStream_t)s);
}

/* ---- the same h256/gqa6 decode over a tree verify (attn_paged_tree, libr4d's
 * r4d_rad_attn_tree_decode_h256_*): O_TREE compiles the mask in, and the ninth operand is
 * spec_parent, one int32 a query row (-2 an ordinary causal one). Up to 16 rows a sequence, causal
 * only. The partials are the plain decode's. */
extern "C" int64_t r3d_rad_attn_tree_decode_h256_scratch(const RadArgs* a) {
    /* The partials are the plain decode's; the cache's row bytes only gate fill_paged_row's
     * layout check, so the int8 cache is sized through the int8 entry. */
    const RadTensor* kv = r3dh_opt(a, 1);
    if (kv && kv->dtype == (uint32_t)RAD_I8) return r3d_rad_attn_decode_h256_i8_scratch(a);
    return r3d_rad_attn_decode_h256_bf16_scratch(a);
}

extern "C" int r3d_rad_attn_tree_decode_h256_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA, A_BLOCK_SIZE, R3DH_D_OPT>(a, &r, A_I8_ROW);
    if (rc != RAD_OK) return rc;
    if (a->n_t < 9) return R3DH_NO(RAD_E_INVAL);
    const RadTensor* tp = r3dh_opt(a, 8);
    if (!tp || !tp->data) return R3DH_NO(RAD_E_INVAL);
    if (tp->dtype != RAD_I32) return R3DH_NO(RAD_E_DTYPE);
    if (r.causal != 1) return R3DH_NO(RAD_E_UNSUPPORTED);
    r.spec_parent = (const int*)tp->data;
    return decode_launch<A_HEAD_DIM, A_GQA, A_BLOCK_SIZE, R3DH_D_OPT | O_KVI8 | O_TREE, 0>(
        &r, (hipStream_t)s);
}

extern "C" int r3d_rad_attn_tree_decode_h256_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA, A_BLOCK_SIZE, R3DH_D_OPT>(a, &r);
    if (rc != RAD_OK) return rc;
    if (a->n_t < 9) return R3DH_NO(RAD_E_INVAL);
    const RadTensor* tp = r3dh_opt(a, 8);
    if (!tp || !tp->data) return R3DH_NO(RAD_E_INVAL);
    if (tp->dtype != RAD_I32) return R3DH_NO(RAD_E_DTYPE);
    if (r.causal != 1) return R3DH_NO(RAD_E_UNSUPPORTED);
    r.spec_parent = (const int*)tp->data;
    return decode_launch<A_HEAD_DIM, A_GQA, A_BLOCK_SIZE, R3DH_D_OPT | O_TREE, 1>(
        &r, (hipStream_t)s);
}

/* ---- the same entry points at 8 queries per KV head (Qwen3.6-35B-A3B and ornith: 16 heads over 2).
 * libhalo's gqa 8 is this body at GQA 8 (libhalo/halo_attn_paged_gqa8.hip, G8_I8_ENTRIES); the verify
 * width is q_len <= 8, since a decode workgroup holds 64 rows of q_len * gqa. */
#define A_GQA8 8

extern "C" int64_t r3d_rad_attn_decode_h256_gqa8_i8_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA8, A_BLOCK_SIZE, R3DH_D_OPT>(a, A_I8_ROW);
}

extern "C" int r3d_rad_attn_decode_h256_gqa8_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA8, A_BLOCK_SIZE, R3DH_D_OPT>(a, &r, A_I8_ROW);
    if (rc != RAD_OK) return rc;
    return decode_launch<A_HEAD_DIM, A_GQA8, A_BLOCK_SIZE, R3DH_D_OPT | O_KVI8, 0>(&r, (hipStream_t)s);
}

/* The bf16 cache at 8 queries per KV head: a token's row is 2 * 256 elements, decode_common's
 * default (row 0). KVP 1 is libhalo's halo_rad_attn_decode_h256_gqa8_bf16. */
extern "C" int64_t r3d_rad_attn_decode_h256_gqa8_bf16_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA8, A_BLOCK_SIZE, R3DH_D_OPT>(a);
}

extern "C" int r3d_rad_attn_decode_h256_gqa8_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA8, A_BLOCK_SIZE, R3DH_D_OPT>(a, &r);
    if (rc != RAD_OK) return rc;
    return decode_launch<A_HEAD_DIM, A_GQA8, A_BLOCK_SIZE, R3DH_D_OPT, 1>(&r, (hipStream_t)s);
}

/* ---- 12 queries per KV head over a 4-token page (Qwen3.8 Flash Next: 48 heads over 4). The body
 * is the gqa 8 one (libhalo/halo_attn_paged_gqa8.hip at GQA 12 and block 4): a decode workgroup
 * holds 64 rows of q_len * gqa, so the verify width is q_len <= 5. The int8 cache's token row is
 * still 2 * 256 + 4 bytes. */
#define A_GQA12 12

extern "C" int64_t r3d_rad_attn_decode_h256_gqa12_i8_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA12, A_BS4, R3DH_D_OPT>(a, A_I8_ROW);
}

extern "C" int r3d_rad_attn_decode_h256_gqa12_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA12, A_BS4, R3DH_D_OPT>(a, &r, A_I8_ROW);
    if (rc != RAD_OK) return rc;
    return decode_launch<A_HEAD_DIM, A_GQA12, A_BS4, R3DH_D_OPT | O_KVI8, 0>(&r, (hipStream_t)s);
}

/* The bf16 cache at 12 queries per KV head: a token's row is 2 * 256 elements (decode_common's
 * default, row 0), KVP 1. */
extern "C" int64_t r3d_rad_attn_decode_h256_gqa12_bf16_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA12, A_BS4, R3DH_D_OPT>(a);
}

extern "C" int r3d_rad_attn_decode_h256_gqa12_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA12, A_BS4, R3DH_D_OPT>(a, &r);
    if (rc != RAD_OK) return rc;
    return decode_launch<A_HEAD_DIM, A_GQA12, A_BS4, R3DH_D_OPT, 1>(&r, (hipStream_t)s);
}

/* head_dim 128, 4 queries per KV head, bf16 cache, windowed: libhalo's halo_rad_attn_decode_h128_bf16
 * (halo_attn_paged_h128_gqa4.hip), the decode_launch instance with the window bit (WIN 1) and the
 * default row (2 * 128 elements). `window` 0 is full attention at run time. */
extern "C" int64_t r3d_rad_attn_decode_h128_gqa4_bf16_scratch(const RadArgs* a) {
    return decode_scratch<128, 4, 16, R3DH_D_OPT, 1>(a);
}

extern "C" int r3d_rad_attn_decode_h128_gqa4_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<128, 4, 16, R3DH_D_OPT, 1>(a, &r);
    if (rc != RAD_OK) return rc;
    return decode_launch<128, 4, 16, R3DH_D_OPT, 1, 1>(&r, (hipStream_t)s);
}

/* The int8 cache at this geometry: libhalo's halo_rad_attn_decode_h128_i8 (halo_attn_paged_h128_gqa4.hip:
 * 113-123), a token's row 2 * 128 + 4 bytes, decode_launch with O_KVI8 (WIN 0, as the h256 gqa2 i8 entry). */
extern "C" int64_t r3d_rad_attn_decode_h128_gqa4_i8_scratch(const RadArgs* a) {
    return decode_scratch<128, 4, 16, R3DH_D_OPT, 1>(a, 2 * 128 + 4);
}

extern "C" int r3d_rad_attn_decode_h128_gqa4_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<128, 4, 16, R3DH_D_OPT, 1>(a, &r, 2 * 128 + 4);
    if (rc != RAD_OK) return rc;
    return decode_launch<128, 4, 16, R3DH_D_OPT | O_KVI8, 0, 1>(&r, (hipStream_t)s);
}

extern "C" int64_t r3d_rad_attn_decode_h128_gqa8_i8_scratch(const RadArgs* a) {
    return decode_scratch<128, 8, 16, R3DH_D_OPT, 1>(a, 2 * 128 + 4);
}

extern "C" int r3d_rad_attn_decode_h128_gqa8_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<128, 8, 16, R3DH_D_OPT, 1>(a, &r, 2 * 128 + 4);
    if (rc != RAD_OK) return rc;
    return decode_launch<128, 8, 16, R3DH_D_OPT | O_KVI8, 0, 1>(&r, (hipStream_t)s);
}

/* ---- attn_paged_qrow at head_dim 128, 8 queries per KV head: the gqa-4 kernel above with each
 * kv head mapped onto two query groups (O_KVREP, HaloArgs::kv_rep = 2) and q at its own row pitch
 * (O_QLD), so the workgroup holds q_len * 4 rows and a draft block of 16 fits where gqa 8's own
 * decode (q_len <= 8) does not. libhalo's halo_rad_attn_qrow_h128_gqa8_*
 * (halo_attn_paged_h128_gqa4.hip:83-89); the 31B drafter's sliding and full layers. */
extern "C" int64_t r3d_rad_attn_qrow_h128_gqa8_scratch(const RadArgs* a) {
    return decode_scratch<128, 4, 16, R3DH_D_OPT, 1>(a, 0, 2, true);
}

extern "C" int r3d_rad_attn_qrow_h128_gqa8_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<128, 4, 16, R3DH_D_OPT, 1>(a, &r, 0, 2, true);
    if (rc != RAD_OK) return rc;
    return decode_launch<128, 4, 16, R3DH_D_OPT | O_QLD | O_KVREP, 1, 1>(&r, (hipStream_t)s);
}

extern "C" int64_t r3d_rad_attn_qrow_h128_gqa8_i8_scratch(const RadArgs* a) {
    return decode_scratch<128, 4, 16, R3DH_D_OPT, 1>(a, 2 * 128 + 4, 2, true);
}

extern "C" int r3d_rad_attn_qrow_h128_gqa8_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<128, 4, 16, R3DH_D_OPT, 1>(a, &r, 2 * 128 + 4, 2, true);
    if (rc != RAD_OK) return rc;
    return decode_launch<128, 4, 16, R3DH_D_OPT | O_KVI8 | O_QLD | O_KVREP, 0, 1>(&r, (hipStream_t)s);
}

/* ---- attn_paged_gate_had_quant: attn_paged's eight operands, then the gate, the codes of the
 * rotated domain and their per-128-column scales. A gated row's merge row is one (token, head) pair,
 * so the gate is a [T, n_head, head_dim] view of the [q|gate] projection whose (token, head) rows are
 * one pitch apart when the view narrowed the last axis alone (gate_quant_fp8's test, repeated here
 * because this unit does not link that unit). */
enum { AP_GQ_G = AP_OUT + 1, AP_GQ_Q, AP_GQ_S };

[[maybe_unused]] static long long gq_row_pitch(const RadTensor* t, long long width) {
    if (!t || t->rank < 1) return -1;
    if (t->shape[t->rank - 1] != width) return r3dh_contig(t) ? width : -1;
    if (t->stride[t->rank - 1] != 1) return -1;
    if (t->rank == 1) return width;
    for (int i = (int)t->rank - 2; i >= 1; --i)
        if (t->stride[i - 1] != t->shape[i] * t->stride[i]) return -1;
    return t->stride[t->rank - 2];
}

/* The gate/codes/scales operands, validated as gate_quant_fp8 validates them: a bf16 gate, int8
 * codes (the rotated domain: attn_paged_gate_had_quant), f32 scales, act sigmoid, a scale group of
 * 128. */
[[maybe_unused]] static int gate_had_quant_args(const RadArgs* a, const HaloArgs& r,
                                                HaloGateQuant* gq) {
    const RadTensor* g = r3dh_opt(a, AP_GQ_G);
    const RadTensor* q = r3dh_opt(a, AP_GQ_Q);
    const RadTensor* s = r3dh_opt(a, AP_GQ_S);
    if (!g || !q || !s) return R3DH_NO(RAD_E_INVAL);
    if (g->dtype != RAD_BF16 || q->dtype != RAD_I8 || s->dtype != RAD_F32)
        return R3DH_NO(RAD_E_DTYPE);
    const char* act = r3dh_gets(a, "act");
    if (!act || std::strcmp(act, "sigmoid")) return R3DH_NO(RAD_E_UNSUPPORTED);
    if (r3dh_geti_or(a, "group", kHaloGqGroup) != kHaloGqGroup) return R3DH_NO(RAD_E_SHAPE);
    const long long n = r.head_dim;
    if (n % kHaloGqGroup) return R3DH_NO(RAD_E_SHAPE);
    const long long nkb  = n / kHaloGqGroup;
    const long long rows = (long long)r3dh_q_total(r) * r.q_heads;
    if (r3dh_numel(g) < rows * n || r3dh_numel(q) < rows * n || r3dh_numel(s) < rows * nkb)
        return R3DH_NO(RAD_E_SHAPE);
    const long long gp = gq_row_pitch(g, n), qp = gq_row_pitch(q, n),
                    sp = gq_row_pitch(s, nkb);
    if (gp < 0 || qp < 0 || sp < 0) return R3DH_NO(RAD_E_STRIDE);
    /* The vector merge reads a lane's gate in one 16-byte access and stores its codes in one 8-byte
     * access. */
    if ((r3dh_addr(g) & 15) || (gp % 8) || (r3dh_addr(q) & 7) || (qp % 8))
        return R3DH_NO(RAD_E_STRIDE);
    gq->g    = (const uint16_t*)r3dh_addr(g);
    gq->q    = (uint8_t*)r3dh_addr(q);
    gq->s    = (float*)r3dh_addr(s);
    gq->g_ld = (unsigned)gp;
    gq->q_ld = (unsigned)qp;
    gq->s_ld = (unsigned)sp;
    gq->i8   = 1;
    gq->rot  = 1;
    return RAD_OK;
}

/* ---- the gated entry points: int8 cache, head_dim 256, block 16, out projection rotated ---- */
extern "C" int64_t r3d_rad_attn_decode_ghq_h256_gqa6_i8_scratch(const RadArgs* a) {
    return r3d_rad_attn_decode_h256_i8_scratch(a);
}

extern "C" int r3d_rad_attn_decode_ghq_h256_gqa6_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA, A_BLOCK_SIZE, R3DH_D_OPT>(a, &r, A_I8_ROW);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gq{};
    const int gqrc = gate_had_quant_args(a, r, &gq);
    if (gqrc != RAD_OK) return gqrc;
    return decode_launch<A_HEAD_DIM, A_GQA, A_BLOCK_SIZE, R3DH_D_OPT | O_KVI8, 0>(&r, (hipStream_t)s, &gq);
}

extern "C" int64_t r3d_rad_attn_decode_ghq_h256_gqa8_i8_scratch(const RadArgs* a) {
    return r3d_rad_attn_decode_h256_gqa8_i8_scratch(a);
}

extern "C" int r3d_rad_attn_decode_ghq_h256_gqa8_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA8, A_BLOCK_SIZE, R3DH_D_OPT>(a, &r, A_I8_ROW);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gq{};
    const int gqrc = gate_had_quant_args(a, r, &gq);
    if (gqrc != RAD_OK) return gqrc;
    return decode_launch<A_HEAD_DIM, A_GQA8, A_BLOCK_SIZE, R3DH_D_OPT | O_KVI8, 0>(&r, (hipStream_t)s, &gq);
}

/* The gated form at 12 queries per KV head: the ghq i8 pair above at GQA 12 and page 4. */
extern "C" int64_t r3d_rad_attn_decode_ghq_h256_gqa12_i8_scratch(const RadArgs* a) {
    return r3d_rad_attn_decode_h256_gqa12_i8_scratch(a);
}

extern "C" int r3d_rad_attn_decode_ghq_h256_gqa12_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA12, A_BS4, R3DH_D_OPT>(a, &r, A_I8_ROW);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gq{};
    const int gqrc = gate_had_quant_args(a, r, &gq);
    if (gqrc != RAD_OK) return gqrc;
    return decode_launch<A_HEAD_DIM, A_GQA12, A_BS4, R3DH_D_OPT | O_KVI8, 0>(&r, (hipStream_t)s, &gq);
}

/* ghq has no libr3d gqa 8 bf16 twin: the ghq i8 body over the bf16 cache (common without a row,
 * launch KVP 1). */
extern "C" int64_t r3d_rad_attn_decode_ghq_h256_gqa12_bf16_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA12, A_BS4, R3DH_D_OPT>(a);
}

extern "C" int r3d_rad_attn_decode_ghq_h256_gqa12_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA12, A_BS4, R3DH_D_OPT>(a, &r);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gq{};
    const int gqrc = gate_had_quant_args(a, r, &gq);
    if (gqrc != RAD_OK) return gqrc;
    return decode_launch<A_HEAD_DIM, A_GQA12, A_BS4, R3DH_D_OPT, 1>(&r, (hipStream_t)s, &gq);
}

/* ---- 8 queries per KV head over a 4-token page (Qwen4-35B-A3B: 16 heads over 2), the gqa 8
 * entries above at a 4-token page: q_len * gqa <= 64, so the verify width is q_len <= 8. */
extern "C" int64_t r3d_rad_attn_decode_h256_gqa8_bs4_i8_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA8, A_BS4, R3DH_D_OPT>(a, A_I8_ROW);
}

extern "C" int r3d_rad_attn_decode_h256_gqa8_bs4_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA8, A_BS4, R3DH_D_OPT>(a, &r, A_I8_ROW);
    if (rc != RAD_OK) return rc;
    return decode_launch<A_HEAD_DIM, A_GQA8, A_BS4, R3DH_D_OPT | O_KVI8, 0>(&r, (hipStream_t)s);
}

/* The bf16 cache at 8 queries per KV head over a 4-token page: a token's row is 2 * 256 elements
 * (decode_common's default, row 0), KVP 1. */
extern "C" int64_t r3d_rad_attn_decode_h256_gqa8_bs4_bf16_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA8, A_BS4, R3DH_D_OPT>(a);
}

extern "C" int r3d_rad_attn_decode_h256_gqa8_bs4_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA8, A_BS4, R3DH_D_OPT>(a, &r);
    if (rc != RAD_OK) return rc;
    return decode_launch<A_HEAD_DIM, A_GQA8, A_BS4, R3DH_D_OPT, 1>(&r, (hipStream_t)s);
}

extern "C" int64_t r3d_rad_attn_decode_ghq_h256_gqa8_bs4_i8_scratch(const RadArgs* a) {
    return r3d_rad_attn_decode_h256_gqa8_bs4_i8_scratch(a);
}

extern "C" int r3d_rad_attn_decode_ghq_h256_gqa8_bs4_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA8, A_BS4, R3DH_D_OPT>(a, &r, A_I8_ROW);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gq{};
    const int gqrc = gate_had_quant_args(a, r, &gq);
    if (gqrc != RAD_OK) return gqrc;
    return decode_launch<A_HEAD_DIM, A_GQA8, A_BS4, R3DH_D_OPT | O_KVI8, 0>(&r, (hipStream_t)s, &gq);
}

extern "C" int64_t r3d_rad_attn_decode_ghq_h256_gqa8_bs4_bf16_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA8, A_BS4, R3DH_D_OPT>(a);
}

extern "C" int r3d_rad_attn_decode_ghq_h256_gqa8_bs4_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA8, A_BS4, R3DH_D_OPT>(a, &r);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gq{};
    const int gqrc = gate_had_quant_args(a, r, &gq);
    if (gqrc != RAD_OK) return gqrc;
    return decode_launch<A_HEAD_DIM, A_GQA8, A_BS4, R3DH_D_OPT, 1>(&r, (hipStream_t)s, &gq);
}

/* attn_paged_gate_had_quant over the rotated caches at h256 / gqa 6 / 4-token pages: the rotated
 * decode above, its merge un-rotating each row and then finishing it with the gate and
 * gate_had_quant_i8g's codes, as the i8 ghq rows do. */
template <int GQA, int BITS>
static int decode_ghq_rot(const RadArgs* a, RadStream s) {
    if (rad_kv_i4r_rot_mask() != (RAD_KV_I4R_ROT_K | RAD_KV_I4R_ROT_V)) return R3DH_NO(RAD_E_UNSUPPORTED);
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, GQA, A_BS4, R3DH_D_OPT>(
        a, &r, BITS == 6 ? A_I6R_ROW : A_I4R_ROW);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gq{};
    const int gqrc = gate_had_quant_args(a, r, &gq);
    if (gqrc != RAD_OK) return gqrc;
    return decode_launch<A_HEAD_DIM, GQA, A_BS4, R3DH_D_OPT | (BITS == 6 ? O_KVI6R : O_KVI4R), 0>(
        &r, (hipStream_t)s, &gq);
}
#define A_GHQ_ROT_ENTRIES(G)                                                                    \
extern "C" int64_t r3d_rad_attn_decode_ghq_h256_gqa##G##_i4r_scratch(const RadArgs* a) {       \
    return r3d_rad_attn_decode_h256_gqa##G##_i4r_scratch(a);                                    \
}                                                                                               \
extern "C" int64_t r3d_rad_attn_decode_ghq_h256_gqa##G##_i6r_scratch(const RadArgs* a) {       \
    return r3d_rad_attn_decode_h256_gqa##G##_i6r_scratch(a);                                    \
}                                                                                               \
extern "C" int r3d_rad_attn_decode_ghq_h256_gqa##G##_i4r(const RadArgs* a, RadStream s) {      \
    return decode_ghq_rot<G, 4>(a, s);                                                          \
}                                                                                               \
extern "C" int r3d_rad_attn_decode_ghq_h256_gqa##G##_i6r(const RadArgs* a, RadStream s) {      \
    return decode_ghq_rot<G, 6>(a, s);                                                          \
}
A_GHQ_ROT_ENTRIES(4)
A_GHQ_ROT_ENTRIES(6)
A_GHQ_ROT_ENTRIES(8)
A_GHQ_ROT_ENTRIES(12)
#undef A_GHQ_ROT_ENTRIES

/* The gate/codes/scales operands of the gate_quant rows, as libhalo's g8_gate_quant_args validates
 * them: a bf16 gate, E4M3 codes (gate_quant_fp8's own domain) or int8 codes, f32 scales, act
 * sigmoid, a scale group of 128, and no Hadamard rotation -- that is gate_had_quant's, which
 * gate_had_quant_args above validates. The merge dispatches GQ 1 (E4M3) or GQ 2 (int8) on gq->i8. */
[[maybe_unused]] static int gate_quant_args(const RadArgs* a, const HaloArgs& r,
                                            HaloGateQuant* gq) {
    const RadTensor* g = r3dh_opt(a, AP_GQ_G);
    const RadTensor* q = r3dh_opt(a, AP_GQ_Q);
    const RadTensor* s = r3dh_opt(a, AP_GQ_S);
    if (!g || !q || !s) return R3DH_NO(RAD_E_INVAL);
    if (g->dtype != RAD_BF16 || (q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8) ||
        s->dtype != RAD_F32)
        return R3DH_NO(RAD_E_DTYPE);
    const char* act = r3dh_gets(a, "act");
    if (!act || std::strcmp(act, "sigmoid")) return R3DH_NO(RAD_E_UNSUPPORTED);
    if (r3dh_geti_or(a, "group", kHaloGqGroup) != kHaloGqGroup) return R3DH_NO(RAD_E_SHAPE);
    const long long n = r.head_dim;
    if (n % kHaloGqGroup) return R3DH_NO(RAD_E_SHAPE);
    const long long nkb  = n / kHaloGqGroup;
    const long long rows = (long long)r3dh_q_total(r) * r.q_heads;
    if (r3dh_numel(g) < rows * n || r3dh_numel(q) < rows * n || r3dh_numel(s) < rows * nkb)
        return R3DH_NO(RAD_E_SHAPE);
    const long long gp = gq_row_pitch(g, n), qp = gq_row_pitch(q, n),
                    sp = gq_row_pitch(s, nkb);
    if (gp < 0 || qp < 0 || sp < 0) return R3DH_NO(RAD_E_STRIDE);
    /* The vector merge reads a lane's gate in one 16-byte access and stores its codes in one 8-byte
     * access. */
    if ((r3dh_addr(g) & 15) || (gp % 8) || (r3dh_addr(q) & 7) || (qp % 8))
        return R3DH_NO(RAD_E_STRIDE);
    gq->g    = (const uint16_t*)r3dh_addr(g);
    gq->q    = (uint8_t*)r3dh_addr(q);
    gq->s    = (float*)r3dh_addr(s);
    gq->g_ld = (unsigned)gp;
    gq->q_ld = (unsigned)qp;
    gq->s_ld = (unsigned)sp;
    gq->i8   = q->dtype == RAD_I8 ? 1 : 0;
    gq->rot  = 0;
    return RAD_OK;
}

/* ---- the gate_quant (E4M3 codes with an f32 scale per 128 columns) companions of the rotated
 * pairs above -- libr4d's attn_decode_gq_h256_gqa4/6/8_bs4_i4r / _i6r and attn_decode_gq_h256_gqa12_i4r
 * / _i6r rows (Qwen4-35B-A3B's QSA layers at 8 over 1 on 4-token pages, Flash-Next's 12): the
 * rotated decode with gate_quant's gate and quantiser in the merge's epilogue, the merged row
 * un-rotated before the gate (the launcher's ROT, from O_I4R, so the epilogue sees the model's
 * basis as over the i8 cache). gate_quant_args leaves gq->rot 0 -- the GQ 1 path, E4M3 codes --
 * the ghq rows' GQ 3 being gate_had_quant_args' alone. ---- */
template <int GQA, int BITS>
static int decode_gq_rot(const RadArgs* a, RadStream s) {
    if (rad_kv_i4r_rot_mask() != (RAD_KV_I4R_ROT_K | RAD_KV_I4R_ROT_V)) return R3DH_NO(RAD_E_UNSUPPORTED);
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, GQA, A_BS4, R3DH_D_OPT>(
        a, &r, BITS == 6 ? A_I6R_ROW : A_I4R_ROW);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gq{};
    const int gqrc = gate_quant_args(a, r, &gq);
    if (gqrc != RAD_OK) return gqrc;
    return decode_launch<A_HEAD_DIM, GQA, A_BS4, R3DH_D_OPT | (BITS == 6 ? O_KVI6R : O_KVI4R), 0>(
        &r, (hipStream_t)s, &gq);
}
#define A_GQ_ROT_ENTRIES(G)                                                                    \
extern "C" int64_t r3d_rad_attn_decode_gq_h256_gqa##G##_bs4_i4r_scratch(const RadArgs* a) {   \
    return r3d_rad_attn_decode_h256_gqa##G##_i4r_scratch(a);                                  \
}                                                                                             \
extern "C" int64_t r3d_rad_attn_decode_gq_h256_gqa##G##_bs4_i6r_scratch(const RadArgs* a) {   \
    return r3d_rad_attn_decode_h256_gqa##G##_i6r_scratch(a);                                  \
}                                                                                             \
extern "C" int r3d_rad_attn_decode_gq_h256_gqa##G##_bs4_i4r(const RadArgs* a, RadStream s) {  \
    return decode_gq_rot<G, 4>(a, s);                                                         \
}                                                                                             \
extern "C" int r3d_rad_attn_decode_gq_h256_gqa##G##_bs4_i6r(const RadArgs* a, RadStream s) {  \
    return decode_gq_rot<G, 6>(a, s);                                                         \
}
A_GQ_ROT_ENTRIES(4)
A_GQ_ROT_ENTRIES(6)
A_GQ_ROT_ENTRIES(8)
#undef A_GQ_ROT_ENTRIES

/* The gqa 12 pair: the rows carry no _bs4 suffix, as the i8 and bf16 companions above do not
 * (the pages are 4-token ones either way). */
extern "C" int64_t r3d_rad_attn_decode_gq_h256_gqa12_i4r_scratch(const RadArgs* a) {
    return r3d_rad_attn_decode_h256_gqa12_i4r_scratch(a);
}
extern "C" int64_t r3d_rad_attn_decode_gq_h256_gqa12_i6r_scratch(const RadArgs* a) {
    return r3d_rad_attn_decode_h256_gqa12_i6r_scratch(a);
}
extern "C" int r3d_rad_attn_decode_gq_h256_gqa12_i4r(const RadArgs* a, RadStream s) {
    return decode_gq_rot<12, 4>(a, s);
}
extern "C" int r3d_rad_attn_decode_gq_h256_gqa12_i6r(const RadArgs* a, RadStream s) {
    return decode_gq_rot<12, 6>(a, s);
}

/* ---- Gemma 4's sliding-window layers: head_dim 256, 2 queries per KV head, paged block 16, window a launch
 * argument (0 = full attention), q_len * gqa <= 64 (q_len <= 32). WIN = 1 picks the windowed split law and
 * compiles the window walk in. libhalo's entries are halo_attn_paged_h256_gqa2.hip:124-187; the bf16 and
 * int8 caches only (no E4M3 leg, no tree form: Gemma asks neither). attn_qrow_* read q at its own row
 * pitch (O_QLD, q_pitched), the sliding layers' q where a fused q|k|v projection left it. */
#define A_GQA2 2

extern "C" int64_t r3d_rad_attn_decode_h256_gqa2_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA2, A_BLOCK_SIZE, R3DH_D_OPT, 1>(a);
}
extern "C" int64_t r3d_rad_attn_decode_h256_gqa2_i8_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA2, A_BLOCK_SIZE, R3DH_D_OPT, 1>(a, A_I8_ROW);
}
extern "C" int r3d_rad_attn_decode_h256_gqa2_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA2, A_BLOCK_SIZE, R3DH_D_OPT, 1>(a, &r);
    if (rc != RAD_OK) return rc;
    return decode_launch<A_HEAD_DIM, A_GQA2, A_BLOCK_SIZE, R3DH_D_OPT, 1, 1>(&r, (hipStream_t)s);
}
extern "C" int r3d_rad_attn_decode_h256_gqa2_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA2, A_BLOCK_SIZE, R3DH_D_OPT, 1>(a, &r, A_I8_ROW);
    if (rc != RAD_OK) return rc;
    return decode_launch<A_HEAD_DIM, A_GQA2, A_BLOCK_SIZE, R3DH_D_OPT | O_KVI8, 0, 1>(&r, (hipStream_t)s);
}
extern "C" int64_t r3d_rad_attn_qrow_decode_h256_gqa2_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA2, A_BLOCK_SIZE, R3DH_D_OPT, 1>(a, 0, 1, true);
}
extern "C" int64_t r3d_rad_attn_qrow_decode_h256_gqa2_i8_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA2, A_BLOCK_SIZE, R3DH_D_OPT, 1>(a, A_I8_ROW, 1, true);
}
extern "C" int r3d_rad_attn_qrow_decode_h256_gqa2_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA2, A_BLOCK_SIZE, R3DH_D_OPT, 1>(a, &r, 0, 1, true);
    if (rc != RAD_OK) return rc;
    return decode_launch<A_HEAD_DIM, A_GQA2, A_BLOCK_SIZE, R3DH_D_OPT | O_QLD, 1, 1>(&r, (hipStream_t)s);
}
extern "C" int r3d_rad_attn_qrow_decode_h256_gqa2_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA2, A_BLOCK_SIZE, R3DH_D_OPT, 1>(a, &r, A_I8_ROW, 1, true);
    if (rc != RAD_OK) return rc;
    return decode_launch<A_HEAD_DIM, A_GQA2, A_BLOCK_SIZE, R3DH_D_OPT | O_KVI8 | O_QLD, 0, 1>(&r, (hipStream_t)s);
}

/* ---- 4-token pages (bs4): the QSA lattice beyond block 16 ------------------------------------------------
 * The page is the QSA indexer's block size (docs/QSA.md), so these rows say C_EQ("block_size", 4)
 * and decode_launch, generic in BS, serves them with the same body at the same ratio: gqa 6 (the
 * TP4 leg of Qwen3.8-Flash-Next, libhalo's halo_attn_paged_h256_gqa6_bs4.hip), gqa 4 (libr4d-only
 * until now -- libr4d/r4d_attn_paged_h256_gqa4_bs4.hip -- ported here and to libhalo), and the
 * gate_quant companions of gqa 8, 12 and 8-at-block-16 (their plain and ghq bs4 rows are #870's and
 * #860's; #888's gqa12 i4r/i6r rows are another worker's). q_len * gqa <= 64 still bounds the
 * verify width: 16 at gqa 4, 10 at 6, 8 at 8, 5 at 12. */
#ifndef A_BS4
#define A_BS4 4
#endif
#ifndef A_GQA4
#define A_GQA4 4
#endif
#ifndef A_GQA12
#define A_GQA12 12
#endif

/* ---- gqa 6 over a 4-token page: libhalo's halo_attn_paged_h256_gqa6_bs4.hip unit, bf16 and int8
 * caches, the ghq pair and the gate_quant companions beside them. ---- */
extern "C" int64_t r3d_rad_attn_decode_h256_gqa6_bs4_i8_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA, A_BS4, R3DH_D_OPT>(a, A_I8_ROW);
}

extern "C" int r3d_rad_attn_decode_h256_gqa6_bs4_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA, A_BS4, R3DH_D_OPT>(a, &r, A_I8_ROW);
    if (rc != RAD_OK) return rc;
    return decode_launch<A_HEAD_DIM, A_GQA, A_BS4, R3DH_D_OPT | O_KVI8, 0>(&r, (hipStream_t)s);
}

extern "C" int64_t r3d_rad_attn_decode_h256_gqa6_bs4_bf16_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA, A_BS4, R3DH_D_OPT>(a);
}

extern "C" int r3d_rad_attn_decode_h256_gqa6_bs4_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA, A_BS4, R3DH_D_OPT>(a, &r);
    if (rc != RAD_OK) return rc;
    return decode_launch<A_HEAD_DIM, A_GQA, A_BS4, R3DH_D_OPT, 1>(&r, (hipStream_t)s);
}

/* The gated pair: the rotated int8 codes over the int8 cache, and over the bf16 cache (the ghq
 * body's KVP 1 leg, as #870's gqa8 bs4 bf16kv ghq entry). */
extern "C" int64_t r3d_rad_attn_decode_ghq_h256_gqa6_bs4_i8_scratch(const RadArgs* a) {
    return r3d_rad_attn_decode_h256_gqa6_bs4_i8_scratch(a);
}

extern "C" int r3d_rad_attn_decode_ghq_h256_gqa6_bs4_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA, A_BS4, R3DH_D_OPT>(a, &r, A_I8_ROW);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gq{};
    const int gqrc = gate_had_quant_args(a, r, &gq);
    if (gqrc != RAD_OK) return gqrc;
    return decode_launch<A_HEAD_DIM, A_GQA, A_BS4, R3DH_D_OPT | O_KVI8, 0>(&r, (hipStream_t)s, &gq);
}

extern "C" int64_t r3d_rad_attn_decode_ghq_h256_gqa6_bs4_bf16_scratch(const RadArgs* a) {
    return r3d_rad_attn_decode_h256_gqa6_bs4_bf16_scratch(a);
}

extern "C" int r3d_rad_attn_decode_ghq_h256_gqa6_bs4_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA, A_BS4, R3DH_D_OPT>(a, &r);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gq{};
    const int gqrc = gate_had_quant_args(a, r, &gq);
    if (gqrc != RAD_OK) return gqrc;
    return decode_launch<A_HEAD_DIM, A_GQA, A_BS4, R3DH_D_OPT, 1>(&r, (hipStream_t)s, &gq);
}

/* The gate_quant companions: E4M3 codes over the same geometries; the scratch is the plain row's,
 * as libhalo's and libr4d's gq rows take it. */
extern "C" int r3d_rad_attn_decode_gq_h256_gqa6_bs4_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA, A_BS4, R3DH_D_OPT>(a, &r, A_I8_ROW);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gq{};
    const int gqrc = gate_quant_args(a, r, &gq);
    if (gqrc != RAD_OK) return gqrc;
    return decode_launch<A_HEAD_DIM, A_GQA, A_BS4, R3DH_D_OPT | O_KVI8, 0>(&r, (hipStream_t)s, &gq);
}

extern "C" int r3d_rad_attn_decode_gq_h256_gqa6_bs4_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA, A_BS4, R3DH_D_OPT>(a, &r);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gq{};
    const int gqrc = gate_quant_args(a, r, &gq);
    if (gqrc != RAD_OK) return gqrc;
    return decode_launch<A_HEAD_DIM, A_GQA, A_BS4, R3DH_D_OPT, 1>(&r, (hipStream_t)s, &gq);
}

/* ---- gqa 4 over a 4-token page: libr4d's r4d_attn_paged_h256_gqa4_bs4.hip geometry (its rows say
 * q_len <= 16, 64 / 4), ported from libr4d to libhalo and here. The verify width is 16 rows, the
 * decode workgroup's. ---- */
extern "C" int64_t r3d_rad_attn_decode_h256_gqa4_bs4_i8_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA4, A_BS4, R3DH_D_OPT>(a, A_I8_ROW);
}

extern "C" int r3d_rad_attn_decode_h256_gqa4_bs4_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA4, A_BS4, R3DH_D_OPT>(a, &r, A_I8_ROW);
    if (rc != RAD_OK) return rc;
    return decode_launch<A_HEAD_DIM, A_GQA4, A_BS4, R3DH_D_OPT | O_KVI8, 0>(&r, (hipStream_t)s);
}

extern "C" int64_t r3d_rad_attn_decode_h256_gqa4_bs4_bf16_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA4, A_BS4, R3DH_D_OPT>(a);
}

extern "C" int r3d_rad_attn_decode_h256_gqa4_bs4_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA4, A_BS4, R3DH_D_OPT>(a, &r);
    if (rc != RAD_OK) return rc;
    return decode_launch<A_HEAD_DIM, A_GQA4, A_BS4, R3DH_D_OPT, 1>(&r, (hipStream_t)s);
}

extern "C" int64_t r3d_rad_attn_decode_ghq_h256_gqa4_bs4_i8_scratch(const RadArgs* a) {
    return r3d_rad_attn_decode_h256_gqa4_bs4_i8_scratch(a);
}

extern "C" int r3d_rad_attn_decode_ghq_h256_gqa4_bs4_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA4, A_BS4, R3DH_D_OPT>(a, &r, A_I8_ROW);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gq{};
    const int gqrc = gate_had_quant_args(a, r, &gq);
    if (gqrc != RAD_OK) return gqrc;
    return decode_launch<A_HEAD_DIM, A_GQA4, A_BS4, R3DH_D_OPT | O_KVI8, 0>(&r, (hipStream_t)s, &gq);
}

extern "C" int64_t r3d_rad_attn_decode_ghq_h256_gqa4_bs4_bf16_scratch(const RadArgs* a) {
    return r3d_rad_attn_decode_h256_gqa4_bs4_bf16_scratch(a);
}

extern "C" int r3d_rad_attn_decode_ghq_h256_gqa4_bs4_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA4, A_BS4, R3DH_D_OPT>(a, &r);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gq{};
    const int gqrc = gate_had_quant_args(a, r, &gq);
    if (gqrc != RAD_OK) return gqrc;
    return decode_launch<A_HEAD_DIM, A_GQA4, A_BS4, R3DH_D_OPT, 1>(&r, (hipStream_t)s, &gq);
}

extern "C" int r3d_rad_attn_decode_gq_h256_gqa4_bs4_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA4, A_BS4, R3DH_D_OPT>(a, &r, A_I8_ROW);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gq{};
    const int gqrc = gate_quant_args(a, r, &gq);
    if (gqrc != RAD_OK) return gqrc;
    return decode_launch<A_HEAD_DIM, A_GQA4, A_BS4, R3DH_D_OPT | O_KVI8, 0>(&r, (hipStream_t)s, &gq);
}

extern "C" int r3d_rad_attn_decode_gq_h256_gqa4_bs4_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA4, A_BS4, R3DH_D_OPT>(a, &r);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gq{};
    const int gqrc = gate_quant_args(a, r, &gq);
    if (gqrc != RAD_OK) return gqrc;
    return decode_launch<A_HEAD_DIM, A_GQA4, A_BS4, R3DH_D_OPT, 1>(&r, (hipStream_t)s, &gq);
}

/* ---- the gate_quant companions of #870's gqa8 bs4 pair and #860's gqa12 bs4 pair: their plain and
 * ghq rows are those PRs'; these are the E4M3-code rows beside them. The plain rows' scratch hooks
 * are theirs, so these take their own forwards, sized as the plain decode's. ---- */
extern "C" int64_t r3d_rad_attn_decode_gq_h256_gqa8_bs4_i8_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA8, A_BS4, R3DH_D_OPT>(a, A_I8_ROW);
}

extern "C" int r3d_rad_attn_decode_gq_h256_gqa8_bs4_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA8, A_BS4, R3DH_D_OPT>(a, &r, A_I8_ROW);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gq{};
    const int gqrc = gate_quant_args(a, r, &gq);
    if (gqrc != RAD_OK) return gqrc;
    return decode_launch<A_HEAD_DIM, A_GQA8, A_BS4, R3DH_D_OPT | O_KVI8, 0>(&r, (hipStream_t)s, &gq);
}

extern "C" int64_t r3d_rad_attn_decode_gq_h256_gqa8_bs4_bf16_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA8, A_BS4, R3DH_D_OPT>(a);
}

extern "C" int r3d_rad_attn_decode_gq_h256_gqa8_bs4_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA8, A_BS4, R3DH_D_OPT>(a, &r);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gq{};
    const int gqrc = gate_quant_args(a, r, &gq);
    if (gqrc != RAD_OK) return gqrc;
    return decode_launch<A_HEAD_DIM, A_GQA8, A_BS4, R3DH_D_OPT, 1>(&r, (hipStream_t)s, &gq);
}

extern "C" int64_t r3d_rad_attn_decode_gq_h256_gqa12_i8_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA12, A_BS4, R3DH_D_OPT>(a, A_I8_ROW);
}

extern "C" int r3d_rad_attn_decode_gq_h256_gqa12_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA12, A_BS4, R3DH_D_OPT>(a, &r, A_I8_ROW);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gq{};
    const int gqrc = gate_quant_args(a, r, &gq);
    if (gqrc != RAD_OK) return gqrc;
    return decode_launch<A_HEAD_DIM, A_GQA12, A_BS4, R3DH_D_OPT | O_KVI8, 0>(&r, (hipStream_t)s, &gq);
}

extern "C" int64_t r3d_rad_attn_decode_gq_h256_gqa12_bf16_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA12, A_BS4, R3DH_D_OPT>(a);
}

extern "C" int r3d_rad_attn_decode_gq_h256_gqa12_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA12, A_BS4, R3DH_D_OPT>(a, &r);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gq{};
    const int gqrc = gate_quant_args(a, r, &gq);
    if (gqrc != RAD_OK) return gqrc;
    return decode_launch<A_HEAD_DIM, A_GQA12, A_BS4, R3DH_D_OPT, 1>(&r, (hipStream_t)s, &gq);
}

/* ---- the gate_quant companion of the block-16 gqa8 int8 pair (#860's ghq row and the plain row):
 * libhalo's halo_rad_attn_decode_gq_h256_gqa8_i8, the scratch the plain row's. ---- */
extern "C" int r3d_rad_attn_decode_gq_h256_gqa8_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA8, A_BLOCK_SIZE, R3DH_D_OPT>(a, &r, A_I8_ROW);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gq{};
    const int gqrc = gate_quant_args(a, r, &gq);
    if (gqrc != RAD_OK) return gqrc;
    return decode_launch<A_HEAD_DIM, A_GQA8, A_BLOCK_SIZE, R3DH_D_OPT | O_KVI8, 0>(&r, (hipStream_t)s, &gq);
}

/* ---- head_dim 256 at 4 queries per KV head, paged block 16: libhalo's gqa-4 unit's decode leg
 * (halo_attn_paged_h256_gqa4.hip -- the gqa8 body at HALO_ATTN_GQA 4, whose H256 section is
 * halo_rad_attn_decode_h256_gqa4_*), window 0 as the row's constraint states, the verify width
 * 64 / 4 = 16 query rows. The bf16 cache's row is decode_common's default (2 * 256 elements,
 * KVP 1); the int8 one is A_I8_ROW (O_KVI8). ---- */
extern "C" int64_t r3d_rad_attn_decode_h256_gqa4_bf16_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA4, A_BLOCK_SIZE, R3DH_D_OPT>(a);
}

extern "C" int r3d_rad_attn_decode_h256_gqa4_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA4, A_BLOCK_SIZE, R3DH_D_OPT>(a, &r);
    if (rc != RAD_OK) return rc;
    return decode_launch<A_HEAD_DIM, A_GQA4, A_BLOCK_SIZE, R3DH_D_OPT, 1>(&r, (hipStream_t)s);
}

extern "C" int64_t r3d_rad_attn_decode_h256_gqa4_i8_scratch(const RadArgs* a) {
    return decode_scratch<A_HEAD_DIM, A_GQA4, A_BLOCK_SIZE, R3DH_D_OPT>(a, A_I8_ROW);
}

extern "C" int r3d_rad_attn_decode_h256_gqa4_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<A_HEAD_DIM, A_GQA4, A_BLOCK_SIZE, R3DH_D_OPT>(a, &r, A_I8_ROW);
    if (rc != RAD_OK) return rc;
    return decode_launch<A_HEAD_DIM, A_GQA4, A_BLOCK_SIZE, R3DH_D_OPT | O_KVI8, 0>(&r, (hipStream_t)s);
}

/* ---- head_dim 128 at 7 and 16 queries per KV head (Nanbeige4.3-33B's 56 over 8; Nemotron-H's
 * 32 over 2): libhalo's gqa-7 and gqa-16 wrappers (halo_attn_paged_h128_gqa7.hip / _gqa16.hip,
 * the gqa8 body at their ratios), window 0 as the rows' constraints state. The body is the same
 * split-KV decode at head_dim 128 the h128 gqa4 entries above instantiate; the ratio changes the
 * verify width only: MAXR 63 at gqa 7 (nine query positions -- 7 divides neither 384 nor 64),
 * MAXR 128 at gqa 16 (eight, which takes the eight-row-tile kernel, allowed at head_dim 128
 * where a row tile is one wave). A token's row in the int8 cache is 2 * 128 + 4 bytes. ---- */
#define A_H128_I8_ROW  (2 * 128 + 4)

extern "C" int64_t r3d_rad_attn_decode_h128_gqa7_bf16_scratch(const RadArgs* a) {
    return decode_scratch<128, 7, 16, R3DH_D_OPT>(a);
}
extern "C" int r3d_rad_attn_decode_h128_gqa7_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<128, 7, 16, R3DH_D_OPT>(a, &r);
    if (rc != RAD_OK) return rc;
    return decode_launch<128, 7, 16, R3DH_D_OPT, 1, 0, 63>(&r, (hipStream_t)s);
}
extern "C" int64_t r3d_rad_attn_decode_h128_gqa7_i8_scratch(const RadArgs* a) {
    return decode_scratch<128, 7, 16, R3DH_D_OPT>(a, A_H128_I8_ROW);
}
extern "C" int r3d_rad_attn_decode_h128_gqa7_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<128, 7, 16, R3DH_D_OPT>(a, &r, A_H128_I8_ROW);
    if (rc != RAD_OK) return rc;
    return decode_launch<128, 7, 16, R3DH_D_OPT | O_KVI8, 0, 0, 63>(&r, (hipStream_t)s);
}

extern "C" int64_t r3d_rad_attn_decode_h128_gqa16_bf16_scratch(const RadArgs* a) {
    return decode_scratch<128, 16, 16, R3DH_D_OPT>(a);
}
extern "C" int r3d_rad_attn_decode_h128_gqa16_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<128, 16, 16, R3DH_D_OPT>(a, &r);
    if (rc != RAD_OK) return rc;
    return decode_launch<128, 16, 16, R3DH_D_OPT, 1, 0, 128>(&r, (hipStream_t)s);
}
extern "C" int64_t r3d_rad_attn_decode_h128_gqa16_i8_scratch(const RadArgs* a) {
    return decode_scratch<128, 16, 16, R3DH_D_OPT>(a, A_H128_I8_ROW);
}
extern "C" int r3d_rad_attn_decode_h128_gqa16_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<128, 16, 16, R3DH_D_OPT>(a, &r, A_H128_I8_ROW);
    if (rc != RAD_OK) return rc;
    return decode_launch<128, 16, 16, R3DH_D_OPT | O_KVI8, 0, 0, 128>(&r, (hipStream_t)s);
}
#undef A_H128_I8_ROW
