// r4d_mla_kv_bf16.hip -- Hy4-flash's kv_b read apart from the sink attention kernels:
// mla_project_kv (absorbed MLA's per-head projections with unequal K and V widths) and
// mla_kv_split (the kv_b output laid out as k and v heads for the non-absorbed prefill), and
// mla_expand_gate (the expansion with the attention gate's product folded into its store).
//
// mla_project_kv: head h's rows of the checkpoint's kv_b start at h * (k_dim + v_dim), its k_dim key
// rows first and then its v_dim value rows (kernels/mla_sink_attn.md section 5). Compiled for
// (k_dim, v_dim, latent) = (192, 256, 512), up to 64 heads.
//   absorb: y[m,h,j] = sum_{c<192} a[m,h,c] * b[h*448 + c][j]            [M,H,192] -> [M,H,512]
//   expand: y[m,h,c] = sum_{j<512} a[m,h,j] * b[h*448 + 192 + c][j]      [M,H,512] -> [M,H,256]
// mla_expand_gate is expand with gate_mul's epilogue: ag = bf16(f32(bf16(sum)) * sigmoid(f32(g))),
// byte-equal to the expand followed by gate_mul (r4d_ihc_bf16.hip's formula, the same expf).
//
// The law: gfx12's bf16 WMMA, 16x16x16, the output columns
// as the A operand's rows and the tokens as B's columns, f32 accumulators, one rounding at the
// store. absorb: the 192 in steps of 16 ascending, one chain. expand: the 512 in four quarters,
// each a chain of eight steps ascending from zero, the quarters added in order ((q0 + q1) + q2) + q3
// in f32. A token's 16 products of a step and the accumulator it adds them to are its own, so its
// bytes depend on its own input row only: not on M, on the tile it shares (a token column past M
// reads the last row and is never stored), on `mb` (token tiles a wave, a rad-tune axis), on the
// column tiles a wave takes, on `stage` (expand's staged kernel below or kvp_body's) or on the
// grid. A different sum order from the scalar kernel this replaced (an fma chain): within one
// bf16 ulp of libref's, as that one was.
//
// Fragments (gfx12 wave32): a lane holds row (A) / column (B) lane % 16 and the eight k
// 8 * (lane / 16) + e. Absorb's A is the key block read across its rows, Wk[c][col] at c along
// the fragment: global_load_tr_b128 gives it from eight 16-byte row pieces, one load a lane, which
// is what a latent-major copy of the key block (perf.md's phase B) would give, without a second
// stored form of kv_b. Expand's A rows are kv_b's value rows (contiguous). The tokens' fragments are
// 16-byte loads of the token's own row. Operands off the 16-byte grid (a pitched view, a slice
// starting off it) take every fragment element by element: the same fragments into the same WMMAs
// (perf.md's phase A), so the same bytes.
//
// A workgroup is four waves. absorb: a wave takes NC column tiles of 16 (two past 16 rows) and MB
// token tiles; expand: the workgroup takes one column tile, a wave a quarter of the contraction
// and MB token tiles, the partial sums meeting in LDS. Each A fragment is loaded once for its MB
// token tiles, each token fragment once for its NC column tiles, two chunks of steps in flight.
//
// Expand at four token tiles, aligned and unchained (kv_expand_staged; `stage` 1 keeps the
// form above): a workgroup is sixteen waves, four column tiles by the four quarters. It loads its
// 64 tokens' block into LDS once (all 64 KiB; the partial sums overlay it after a barrier), so a
// head's block is read four times a call, not sixteen, and each wave runs the same fragments
// through the same chain.
//
// Chained forms (r4d_chain.h): the aligned path at NC 1, chosen at decode heights (M <= 64).
// `kv_rot`: `wht128` says the KV cache's latent rows are stored in the
// rotated frame (r4d_row_i8.h), so the query has to be read in that frame too: the absorb's
// epilogue rotates each (token, head) row's four 128-column blocks by the same WHT and
// r4d_row_i8::kRotScale the store folds into its scales, before the one rounding at the store. The
// scores are then the plain ones, (R q)(R x) = q x. `none` (the default, and `kv_rot` absent) is
// today's bytes. The expansion reads a latent the sink already un-rotated after the fold (§5), so
// the flag cannot change its bytes: it is accepted and inert there.
//
// mla_kv_split is a copy: k[i,h,0:kd] = kvb[i, h*(kd+vd) : +kd], k[i,h,kd:kd+r] = k_rope[i],
// v[i,h,:] = kvb[i, h*(kd+vd)+kd : +vd]. One thread a 16 bytes of output.
#include <hip/hip_runtime.h>
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_fwht.h"
#include "r4d_q8.h"
#include "r4d_row_i8_geom.h"
#include <cstdint>

namespace {

constexpr int kKd = 192, kVd = 256, kLatent = 512, kRows = kKd + kVd;

struct KvProjectMeta {
    long xr, xh, wp, yr, yh, gr;
    int rows;
};

__device__ __forceinline__ v8f kvp_wmma(v8s a, v8s b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
/* gate_mul's sigmoid (r4d_ihc_bf16.hip ihc_sigmoid), for the fused store */
__device__ __forceinline__ float kvp_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

/* Eight consecutive bf16: one 16-byte load (VEC) or eight. */
template <bool VEC>
__device__ __forceinline__ v8s kvp_ld8(const uint16_t* p) {
    if constexpr (VEC) {
        return *(const v8s*)p;
    } else {
        v8s v;
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = (short)p[e];
        return v;
    }
}

/* The weight's fragment for output columns [o0, o0 + 16) at contraction step k0. `wb` is the
 * head's first row of the block read (its key rows for absorb, its value rows for expand). */
template <bool ABSORB, bool VEC>
__device__ __forceinline__ v8s kvp_wfrag(const uint16_t* wb, long wp, int o0, int k0, int lane) {
    if constexpr (ABSORB) {
        /* A[col][c] = Wk[c][col]: lane l names row c = k0 + 8 (l / 16) + l % 8 at columns
         * o0 + 8 ((l / 8) % 2), and receives column o0 + l % 16 across its group's eight rows */
        if constexpr (VEC) {
            return load_tr_b128(wb + (long)(k0 + 8 * (lane >> 4) + (lane & 7)) * wp + o0 +
                                8 * ((lane >> 3) & 1));
        } else {
            const uint16_t* p = wb + (long)(k0 + 8 * (lane >> 4)) * wp + o0 + (lane & 15);
            v8s v;
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = (short)p[(long)e * wp];
            return v;
        }
    } else {
        return kvp_ld8<VEC>(wb + (long)(o0 + (lane & 15)) * wp + k0 + 8 * (lane >> 4));
    }
}

/* The contraction steps a wave loads at once, two such chunks in flight (one computed while the
 * next one loads): as many as keep the fragments and accumulators near 176 VGPRs, since the load
 * latency is what a wave with few tiles waits on (a decode launch; expand's long contraction).
 * Changes when a fragment is loaded, not what is summed. */
/* Expand's contraction is split in four (kSplit): wave q of a workgroup sums j in [128 q,
 * 128 q + 128) for the workgroup's one column tile, and the four partial sums are added in wave
 * order, ((p0 + p1) + p2) + p3, before the rounding. Part of the law at every M: a token's bytes
 * still depend on its own row only. Absorb's 192 are one wave's. */
template <bool ABSORB>
constexpr int kvp_split() { return ABSORB ? 1 : 4; }
constexpr int kvp_threads(bool) { return 128; }

template <bool ABSORB, int MB, int NC>
constexpr int kvp_chunk() {
    constexpr int KS = (ABSORB ? kKd : kLatent) / 16 / kvp_split<ABSORB>();
    int best = 1;
    for (int kc = 1; kc <= KS / 2; ++kc)
        if (KS % (2 * kc) == 0 && 8 * kc * (NC + MB) + 8 * NC * MB <= 176) best = kc;
    return best;
}

template <bool ABSORB, int MB, int NC, bool VEC, bool GATE, bool ROT, class CH, int NW = 4>
__device__ __forceinline__ void kvp_body(const uint16_t* __restrict__ x,
                                         const uint16_t* __restrict__ w,
                                         const uint16_t* __restrict__ g, uint16_t* __restrict__ y,
                                         const KvProjectMeta& m) {
    constexpr int S = kvp_split<ABSORB>(), K = (ABSORB ? kKd : kLatent) / S, KS = K / 16,
                  KC = kvp_chunk<ABSORB, MB, NC>(), NCH = KS / KC;
    static_assert(KS % (2 * KC) == 0, "chunks in pairs");
    static_assert(S == 1 || NC == 1, "a split workgroup takes one column tile");
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, head = blockIdx.y;
    /* S 1: the NW waves take NW column tiles (of NC each); S 4: one, a quarter of k each */
    const int o0 = (S == 1 ? blockIdx.x * NW + wave : blockIdx.x) * 16 * NC, t0 = blockIdx.z * 16 * MB;
    const int kq = S == 1 ? 0 : wave * K;
    const uint16_t* const wb = w + ((long)head * kRows + (ABSORB ? 0 : kKd)) * m.wp + (ABSORB ? 0 : kq);
    /* A token past M reads the last row: its column of the tile is never stored, and no other
     * column reads it (a WMMA output is its own row of A times its own column of B). */
    const uint16_t* xp[MB];
#pragma unroll
    for (int r = 0; r < MB; ++r) {
        const int t = min(t0 + 16 * r + (lane & 15), m.rows - 1);
        xp[r] = x + (long)t * m.xr + (long)head * m.xh + kq + 8 * (lane >> 4);
    }
    v8f acc[NC][MB];
#pragma unroll
    for (int n = 0; n < NC; ++n)
#pragma unroll
        for (int r = 0; r < MB; ++r)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[n][r][e] = 0.0f;
    v8s a0[KC][NC], b0[KC][MB], a1[KC][NC], b1[KC][MB];
    auto load = [&](v8s (&a)[KC][NC], v8s (&b)[KC][MB], int c) {
#pragma unroll
        for (int q = 0; q < KC; ++q) {
            const int k0 = 16 * (c * KC + q);
#pragma unroll
            for (int n = 0; n < NC; ++n) a[q][n] = kvp_wfrag<ABSORB, VEC>(wb, m.wp, o0 + 16 * n, k0, lane);
#pragma unroll
            for (int r = 0; r < MB; ++r) b[q][r] = kvp_ld8<VEC>(xp[r] + k0);
        }
    };
    /* The quarter's weight fragments (the `load`'s a half) and token fragments (its b half) on
     * their own, so that a chained launch can ask for the weight before the acquire. */
    auto wload = [&](v8s (&a)[KC][NC], int c) {
#pragma unroll
        for (int q = 0; q < KC; ++q) {
            const int k0 = 16 * (c * KC + q);
#pragma unroll
            for (int n = 0; n < NC; ++n) a[q][n] = kvp_wfrag<ABSORB, VEC>(wb, m.wp, o0 + 16 * n, k0, lane);
        }
    };
    auto xload = [&](v8s (&b)[KC][MB], int c) {
#pragma unroll
        for (int q = 0; q < KC; ++q) {
            const int k0 = 16 * (c * KC + q);
#pragma unroll
            for (int r = 0; r < MB; ++r) b[q][r] = kvp_ld8<VEC>(xp[r] + k0);
        }
    };
    auto step = [&](const v8s (&a)[KC][NC], const v8s (&b)[KC][MB]) {
#pragma unroll
        for (int q = 0; q < KC; ++q)
#pragma unroll
            for (int n = 0; n < NC; ++n)
#pragma unroll
                for (int r = 0; r < MB; ++r) acc[n][r] = kvp_wmma(a[q][n], b[q][r], acc[n][r]);
    };
    /* Chained, the block waits in the poll while its predecessor runs (aql.cpp's chain plan), so
     * the first quarter of kv_b is issued before the acquire: a static weight's bytes are written
     * by no op of a pass (operand role RAD_OPD_WEIGHT, core/runtime/issue.cpp's haz_note orders no
     * read of one), so neither load can see a partial write, and the fragments stay in registers
     * across the acquire. The tokens, the attention output the predecessor wrote, stay behind the
     * wait, exactly where the plain form's single `load` has them -- and they are this block's only
     * read there, a vector load of its two rows, so the wait is the vector-cache one: no scalar
     * load crosses it. */
    if constexpr (CH::on) {
        wload(a0, 0);
        r4d_chain_wait_vec();
        xload(b0, 0);
    } else {
        load(a0, b0, 0);
    }
#pragma unroll 1
    for (int c = 0; c < NCH; c += 2) {
        load(a1, b1, c + 1);
        step(a0, b0);
        if (c + 2 < NCH) load(a0, b0, c + 2);
        step(a1, b1);
    }
    if constexpr (S > 1) {
        /* the partial sums through LDS; wave r % 4 adds and stores token tile r */
        __shared__ float part[S][MB][32][8];
#pragma unroll
        for (int r = 0; r < MB; ++r)
#pragma unroll
            for (int e = 0; e < 8; ++e) part[wave][r][lane][e] = acc[0][r][e];
        __syncthreads();
#pragma unroll
        for (int r = 0; r < MB; ++r) {
            if (r % S != wave) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float v = part[0][r][lane][e];
#pragma unroll
                for (int q = 1; q < S; ++q) v += part[q][r][lane][e];
                acc[0][r][e] = v;
            }
        }
    }
    /* the row's rotation, R = WHT(128) / sqrt(128), over the block the wave holds in acc:
     * a column p of the block is 16 n + 8 (l / 16) + e, so stages 1, 2 and 4 are within the eight
     * registers of a column tile, stage 8 pairs lane l with l ^ 16 (the other half of the block a
     * token has in this wave), and stages 16, 32 and 64 pair the eight column tiles n and n + h.
     * Staged by ascending stride as r4d_fwht_wave is, so the products are that transform's bits
     * (see r4d_fwht_part's note on layouts). Unconditional over the tile: the stage-8 exchange
     * reads its partner lane's register, and a token past M holds the last row's values either
     * way (xp clamps), so the tail of the launch does the work and only the store skips it. */
    if constexpr (ROT) {
        static_assert(ABSORB && S == 1, "the rotation is the absorb's, and it is not split");
        static_assert(NC == 8, "a wave holds the rotation's 128-column block");
#pragma unroll
        for (int r = 0; r < MB; ++r) {
#pragma unroll
            for (int h = 1; h < 8; h <<= 1)
#pragma unroll
                for (int n = 0; n < NC; ++n)
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        if ((e & h) == 0) {
                            const float a = acc[n][r][e], b = acc[n][r][e + h];
                            acc[n][r][e] = a + b;
                            acc[n][r][e + h] = a - b;
                        }
#pragma unroll
            for (int n = 0; n < NC; ++n) {
                /* a vector element has no address: the exchange runs on a copy of the eight */
                float e8[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) e8[e] = acc[n][r][e];
                r4d_fwht_xstage<8, 16>(e8, lane);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[n][r][e] = e8[e];
            }
#pragma unroll
            for (int h = 1; h < NC; h <<= 1)
#pragma unroll
                for (int n = 0; n < NC; ++n)
                    if ((n & h) == 0)
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const float a = acc[n][r][e], b = acc[n + h][r][e];
                            acc[n][r][e] = a + b;
                            acc[n + h][r][e] = a - b;
                        }
            /* the normaliser, the same constant the store folds into a block's scale */
#pragma unroll
            for (int n = 0; n < NC; ++n)
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[n][r][e] *= r4d_row_i8::kRotScale;
        }
    }
    /* lane l holds token t0 + 16 r + l % 16 at the output columns o0 + 16 n + 8 (l / 16) + e */
#pragma unroll
    for (int r = 0; r < MB; ++r) {
        if (S > 1 && r % S != wave) continue;
        const long t = t0 + 16 * r + (lane & 15);
        if (t >= m.rows) continue;
#pragma unroll
        for (int n = 0; n < NC; ++n) {
            const int c = o0 + 16 * n + 8 * (lane >> 4);
            uint16_t* const yp = y + t * m.yr + (long)head * m.yh + c;
            uint16_t o[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) o[e] = f32_to_bf16(acc[n][r][e]);
            if constexpr (GATE) {
                const v8s gv = kvp_ld8<VEC>(g + t * m.gr + (long)head * kVd + c);
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    o[e] = f32_to_bf16(bf16_to_f32(o[e]) * kvp_sigmoid(bf16_to_f32((uint16_t)gv[e])));
            }
            if constexpr (VEC) {
                uint4 v;
                v.x = (uint32_t)o[0] | (uint32_t)o[1] << 16;
                v.y = (uint32_t)o[2] | (uint32_t)o[3] << 16;
                v.z = (uint32_t)o[4] | (uint32_t)o[5] << 16;
                v.w = (uint32_t)o[6] | (uint32_t)o[7] << 16;
                *(uint4*)yp = v;
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) yp[e] = o[e];
            }
        }
    }
}

template <bool ABSORB, int MB, int NC, bool VEC, bool GATE, bool ROT, typename CH, int NW = 4>
__global__ __launch_bounds__(ABSORB ? NW * 32 : kvp_threads(false)) void kv_project_wmma(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ g, uint16_t* __restrict__ y, KvProjectMeta m) {
    kvp_body<ABSORB, MB, NC, VEC, GATE, ROT, CH, NW>(x, w, g, y, m);
    if constexpr (CH::on) r4d_chain_done();
}

// ---------------------------------------------------------------- the staged expansion
// kvp_body's expand re-reads the tokens' latent block: each of a head's 16 column-tile workgroups
// loads the same 64 tokens x 512 (64 KiB) as B fragments from global. This workgroup is sixteen
// waves, four column tiles x the four contraction quarters, and the 64 tokens' 512 values are
// loaded once into LDS (64 KiB, the quarter's 128 values a token side by side), so a head's block is
// read 4 times a call rather than 16. Every wave then runs kvp_body's expand as it is: the same
// weight fragments, the token fragments the same 16 bytes (from LDS, not global), one WMMA chain
// of eight steps ascending a quarter, the quarters added in order ((p0 + p1) + p2) + p3 in f32 and
// one rounding at the store (then the gate's product), so the bytes are kvp_body's at every M.
// Only the aligned, unchained form with four token tiles (the prefill heights): the others stay on
// kvp_body.
// The LDS row of a token is its quarter's sixteen 16-byte pieces, the piece p at position p ^ (token
// % 16): the 16 lanes of a fragment load name 16 tokens, and without the XOR they would all hit the
// one bank group. The partial sums reuse the staging's bytes after a barrier.
constexpr int kXsCT = 4, kXsMB = 4, kXsTok = 16 * kXsMB, kXsThreads = 32 * kXsCT * 4;

template <bool GATE>
__global__ __launch_bounds__(kXsThreads) void kv_expand_staged(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, const uint16_t* __restrict__ g,
    uint16_t* __restrict__ y, KvProjectMeta m) {
    constexpr int S = 4, K = kLatent / S, KS = K / 16, KC = kvp_chunk<false, kXsMB, 1>(), NCH = KS / KC;
    static_assert(KS % (2 * KC) == 0, "chunks in pairs");
    static_assert(kLatent / 8 == 64 && K / 8 == 16, "a token's 64 pieces: 16 a quarter");
    static_assert(sizeof(v8s) == 16, "16-byte pieces");
    __shared__ v8s xs[S][kXsTok][16];   /* 64 KiB; the partial sums overlay it */
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, head = blockIdx.y;
    const int quarter = wave & 3, ct = wave >> 2;
    const int o0 = ((int)blockIdx.x * kXsCT + ct) * 16, t0 = (int)blockIdx.z * kXsTok, kq = quarter * K;
    const uint16_t* const wb = w + ((long)head * kRows + kKd) * m.wp + kq;
    v8f acc[kXsMB];
#pragma unroll
    for (int r = 0; r < kXsMB; ++r)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[r][e] = 0.0f;
    v8s a0[KC], a1[KC], b0[KC][kXsMB], b1[KC][kXsMB];
    auto wload = [&](v8s (&a)[KC], int c) {
#pragma unroll
        for (int q = 0; q < KC; ++q) a[q] = kvp_wfrag<false, true>(wb, m.wp, o0, 16 * (c * KC + q), lane);
    };
    /* the token fragments of step (c * KC + q): piece 2 step + lane / 16 of the token's quarter */
    auto xload = [&](v8s (&b)[KC][kXsMB], int c) {
#pragma unroll
        for (int q = 0; q < KC; ++q)
#pragma unroll
            for (int r = 0; r < kXsMB; ++r)
                b[q][r] = xs[quarter][16 * r + (lane & 15)][(2 * (c * KC + q) + (lane >> 4)) ^ (lane & 15)];
    };
    auto step = [&](const v8s (&a)[KC], const v8s (&b)[KC][kXsMB]) {
#pragma unroll
        for (int q = 0; q < KC; ++q)
#pragma unroll
            for (int r = 0; r < kXsMB; ++r) acc[r] = kvp_wmma(a[q], b[q][r], acc[r]);
    };
    wload(a0, 0);   /* in flight while the block is staged */
    /* 4096 pieces (token t, piece c of its 64), eight a thread, a token's 1 KiB read in a run; a
     * token past M reads the last row, whose column is never stored */
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = (int)threadIdx.x + kXsThreads * i, t = idx >> 6, c = idx & 63;
        const int tg = min(t0 + t, m.rows - 1);
        xs[c >> 4][t][(c & 15) ^ (t & 15)] = *(const v8s*)(x + (long)tg * m.xr + (long)head * m.xh + 8 * c);
    }
    __syncthreads();
    xload(b0, 0);
#pragma unroll 1
    for (int c = 0; c < NCH; c += 2) {
        wload(a1, c + 1);
        xload(b1, c + 1);
        step(a0, b0);
        if (c + 2 < NCH) {
            wload(a0, c + 2);
            xload(b0, c + 2);
        }
        step(a1, b1);
    }
    __syncthreads();   /* every wave's last fragment read is behind this: the partial sums reuse xs */
    float(&part)[S][kXsCT][kXsMB][32][8] = *(float(*)[S][kXsCT][kXsMB][32][8])(&xs[0][0][0]);
    static_assert(sizeof(part) <= sizeof(xs), "the partial sums fit the staging");
#pragma unroll
    for (int r = 0; r < kXsMB; ++r)
#pragma unroll
        for (int e = 0; e < 8; ++e) part[quarter][ct][r][lane][e] = acc[r][e];
    __syncthreads();
    /* wave `quarter` adds and stores token tile `quarter` of its column tile, as kvp_body's r % S */
    const int r = quarter;
    const long t = t0 + 16 * r + (lane & 15);
    if (t >= m.rows) return;
    const int c = o0 + 8 * (lane >> 4);
    uint16_t o[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        float v = part[0][ct][r][lane][e];
#pragma unroll
        for (int q = 1; q < S; ++q) v += part[q][ct][r][lane][e];
        o[e] = f32_to_bf16(v);
    }
    if constexpr (GATE) {
        const v8s gv = kvp_ld8<true>(g + t * m.gr + (long)head * kVd + c);
#pragma unroll
        for (int e = 0; e < 8; ++e)
            o[e] = f32_to_bf16(bf16_to_f32(o[e]) * kvp_sigmoid(bf16_to_f32((uint16_t)gv[e])));
    }
    uint4 v;
    v.x = (uint32_t)o[0] | (uint32_t)o[1] << 16;
    v.y = (uint32_t)o[2] | (uint32_t)o[3] << 16;
    v.z = (uint32_t)o[4] | (uint32_t)o[5] << 16;
    v.w = (uint32_t)o[6] | (uint32_t)o[7] << 16;
    *(uint4*)(y + t * m.yr + (long)head * m.yh + c) = v;
}

template <bool GATE>
int kvp_emit_staged(RadStream s, unsigned heads, const uint16_t* x, const uint16_t* w, const uint16_t* g,
                    uint16_t* y, const KvProjectMeta& m) {
    static_assert(kVd % (16 * kXsCT) == 0, "the workgroups' column tiles divide the output");
    const unsigned groups = (unsigned)((m.rows + kXsTok - 1) / kXsTok);
    return R4D_EMIT(s, (kv_expand_staged<GATE>), dim3(kVd / (16 * kXsCT), heads, groups), dim3(kXsThreads), 0, x,
                    w, g, y, m);
}

// ---------------------------------------------------------------- mla_expand_gate_had_quant_i8g
// The expansion with the gate folded in (GATE, above) and, behind it, had_quant_act_i8g over the
// [M, heads * v_dim] gated product: the codes attn_output's rotated int8 GEMM reads, in the launch that
// computes them. The quantiser's group is 128 columns of a head's 256, so a workgroup takes
// both the column tiles of one group, not one: eight column tiles x the four contraction quarters is
// 32 waves (1024 threads), one token tile of 16, one group. Every wave runs expand's body as it is
// (S 4, NC 1, MB 1): the same fragments, the same WMMA chain over its quarter, the quarters added in
// wave order ((p0 + p1) + p2) + p3 in f32, the same rounding to bf16 and the same gate product. Then
// the bf16 product of the group goes through LDS (16 tokens x 128) to one wave a token, which runs
// had_quant_act_i8g's pass on it (quant_act_fp8_body at ROT, I8: r4d_fwht_wave<128> over the four
// values a lane owns, the wave's absmax, scale amax / 127 and the rounded codes), so the codes are the
// chain's bytes and, like the expansion's, a token's depend on its own row only (not on M, on the
// token tile or on the grid). `y`, when given, receives the bf16 product (the plane the chain stores).
struct KvQuantMeta {
    long xr, wp, gr, qr, sr, yr;
    int rows;
    int heads;  // the launched head count may be one past this (r4d_cliff_rows)
};
constexpr int kQG = 128;          // the quantiser's group: the rotation width and the scale's
constexpr int kQTiles = kQG / 16; // column tiles of a group
constexpr int kQThreads = 32 * kQTiles * 4;   // 8 tiles x 4 quarters of the contraction = 1024

template <int MB, class CH>
__device__ __forceinline__ void kvq_body(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                         const uint16_t* __restrict__ g, signed char* __restrict__ q,
                                         float* __restrict__ sc, uint16_t* __restrict__ y,
                                         const KvQuantMeta& m) {
    constexpr int S = 4, K = kLatent / S, KS = K / 16, KC = kvp_chunk<false, MB, 1>(), NCH = KS / KC;
    static_assert(KS % (2 * KC) == 0, "chunks in pairs");
    if ((int)blockIdx.y >= m.heads) {
        if constexpr (CH::on) r4d_chain_wait_vec();
        return;  // a head the cliff pad launched (r4d_cliff_rows)
    }
    __shared__ float part[S][kQTiles][32][8];
    __shared__ uint16_t ag[16][kQG];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, head = blockIdx.y;
    const int ct = wave % kQTiles, quarter = wave / kQTiles;
    const int o0 = (int)blockIdx.x * kQG + ct * 16, t0 = (int)blockIdx.z * (16 * MB), kq = quarter * K;
    const uint16_t* const wb = w + ((long)head * kRows + kKd) * m.wp + kq;
    const uint16_t* xp[MB];
#pragma unroll
    for (int r = 0; r < MB; ++r) {
        const int tl = min(t0 + 16 * r + (lane & 15), m.rows - 1);
        xp[r] = x + (long)tl * m.xr + (long)head * kLatent + kq + 8 * (lane >> 4);
    }
    v8f acc[MB];
#pragma unroll
    for (int r = 0; r < MB; ++r)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[r][e] = 0.0f;
    v8s a0[KC], b0[KC][MB], a1[KC], b1[KC][MB];
    auto load = [&](v8s (&a)[KC], v8s (&b)[KC][MB], int c) {
#pragma unroll
        for (int qq = 0; qq < KC; ++qq) {
            const int k0 = 16 * (c * KC + qq);
            a[qq] = kvp_wfrag<false, true>(wb, m.wp, o0, k0, lane);
#pragma unroll
            for (int r = 0; r < MB; ++r) b[qq][r] = kvp_ld8<true>(xp[r] + k0);
        }
    };
    /* kvp_body's wload / xload, over one column tile a wave: the weight's fragments of the first
     * chunk on their own, so a chained launch can ask for them before the acquire. */
    auto wload = [&](v8s (&a)[KC], int c) {
#pragma unroll
        for (int qq = 0; qq < KC; ++qq) {
            const int k0 = 16 * (c * KC + qq);
            a[qq] = kvp_wfrag<false, true>(wb, m.wp, o0, k0, lane);
        }
    };
    auto xload = [&](v8s (&b)[KC][MB], int c) {
#pragma unroll
        for (int qq = 0; qq < KC; ++qq) {
            const int k0 = 16 * (c * KC + qq);
#pragma unroll
            for (int r = 0; r < MB; ++r) b[qq][r] = kvp_ld8<true>(xp[r] + k0);
        }
    };
    auto step = [&](const v8s (&a)[KC], const v8s (&b)[KC][MB]) {
#pragma unroll
        for (int qq = 0; qq < KC; ++qq)
#pragma unroll
            for (int r = 0; r < MB; ++r) acc[r] = kvp_wmma(a[qq], b[qq][r], acc[r]);
    };
    /* Chained, the weight's first chunk goes out before the acquire and the tokens' after it, as
     * kvp_body's do (a static weight's bytes; see the note there), and for the same reason the wait
     * is the vector-cache one. */
    if constexpr (CH::on) {
        wload(a0, 0);
        r4d_chain_wait_vec();
        xload(b0, 0);
    } else {
        load(a0, b0, 0);
    }
#pragma unroll 1
    for (int c = 0; c < NCH; c += 2) {
        load(a1, b1, c + 1);
        step(a0, b0);
        if (c + 2 < NCH) load(a0, b0, c + 2);
        step(a1, b1);
    }
#pragma unroll
    for (int r = 0; r < MB; ++r) {
        if (r > 0) __syncthreads();
        const int tr0 = t0 + 16 * r;
#pragma unroll
        for (int e = 0; e < 8; ++e) part[quarter][ct][lane][e] = acc[r][e];
        __syncthreads();
        if (quarter == 0) {
            // lane l holds token tr0 + l % 16 at the group's columns 16 ct + 8 (l / 16) + e
            const int tt = lane & 15;
            const long t = tr0 + tt;
            const int cg = ct * 16 + 8 * (lane >> 4);
            const v8s gv = kvp_ld8<true>(g + min(t, (long)m.rows - 1) * m.gr + (long)head * kVd +
                                         (long)blockIdx.x * kQG + cg);
            uint16_t o[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float v = part[0][ct][lane][e];
#pragma unroll
                for (int qq = 1; qq < S; ++qq) v += part[qq][ct][lane][e];
                o[e] = f32_to_bf16(v);
                o[e] = f32_to_bf16(bf16_to_f32(o[e]) * kvp_sigmoid(bf16_to_f32((uint16_t)gv[e])));
                ag[tt][cg + e] = o[e];
            }
            if (y && t < m.rows) {
                uint4 v;
                v.x = (uint32_t)o[0] | (uint32_t)o[1] << 16;
                v.y = (uint32_t)o[2] | (uint32_t)o[3] << 16;
                v.z = (uint32_t)o[4] | (uint32_t)o[5] << 16;
                v.w = (uint32_t)o[6] | (uint32_t)o[7] << 16;
                *(uint4*)(y + t * m.yr + (long)head * kVd + (long)blockIdx.x * kQG + cg) = v;
            }
        }
        __syncthreads();
        if (wave < 16) {
            const long t = tr0 + wave;
            if (t < m.rows) {
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = bf16_to_f32(ag[wave][lane * 4 + j]);
                r4d_fwht_wave<kQG>(v, lane);
                float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                mx = r4d_wave_max(mx);
                const float s = mx > 0.0f ? mx * (1.0f / q8_top<true>()) : 1.0f;
                if (lane == 0) sc[t * m.sr + head * 2 + blockIdx.x] = s;
                *(uint32_t*)(q + t * m.qr + (long)head * kVd + (long)blockIdx.x * kQG + lane * 4) =
                    q8_pack4<true>(v[0], v[1], v[2], v[3], 1.0f / s);
            }
        }
    }
}

template <int MB, typename CH>
__global__ __launch_bounds__(kQThreads) void kv_expand_gate_quant(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, const uint16_t* __restrict__ g,
    signed char* __restrict__ q, float* __restrict__ sc, uint16_t* __restrict__ y, KvQuantMeta m) {
    kvq_body<MB, CH>(x, w, g, q, sc, y, m);
    if constexpr (CH::on) r4d_chain_done();
}

/* The launch: grid (column blocks, heads, token groups of 16 MB). */
template <bool ABSORB, int MB, int NC, bool VEC, bool GATE, bool ROT, typename CH, int NW = 4>
int kvp_emit(RadStream s, unsigned heads, const uint16_t* x, const uint16_t* w, const uint16_t* g,
             uint16_t* y, const KvProjectMeta& m) {
    constexpr int OUT = ABSORB ? kLatent : kVd, PER = 16 * NC * (kvp_split<ABSORB>() == 1 ? NW : 1);
    static_assert(OUT % PER == 0, "the workgroups' column tiles divide the output");
    const unsigned groups = (unsigned)((m.rows + 16 * MB - 1) / (16 * MB));
    const unsigned thr = (unsigned)(ABSORB ? NW * 32 : kvp_threads(false));
    /* The heads axis is deliberately not stepped past the full-card cliff here:
     * measured 128-thread grids at 32 heads and a
     * full-card wave count at 0.998-1.001x the padded launch (seven interleaved kbench sessions
     * per arm, 24 shapes): a step here buys nothing measured. The window's exposure is the
     * kernel's, not the wave count's alone -- the 1024-thread quantiser launch below pays it. */
    return R4D_EMIT(s, (kv_project_wmma<ABSORB, MB, NC, VEC, GATE, ROT, CH, NW>),
                    dim3(OUT / PER, heads, groups), dim3(thr), 0, x, w, g, y, m);
}

template <bool ABSORB, bool GATE>
int kvp_pick(RadStream s, unsigned heads, int mb, bool vec, bool chain, bool stage, bool rot,
             const uint16_t* x, const uint16_t* w, const uint16_t* g, uint16_t* y,
             const KvProjectMeta& m) {
    /* rotated frame: the absorb's epilogue rotates a 128-column block, which a wave holds
     * at eight column tiles (NC 8). At decode (M <= 16), NW=1 wave/WG spreads the 4 blocks across
     * 4*heads WGs (64/128 WGs instead of 16/32) and chains via r4dchain; at prefill (M > 16),
     * MB=2 halves kv_b HBM traffic without VGPR spills (208 VGPRs, KC=1). 100% byte-identical. */
    if constexpr (ABSORB) {
        if (rot) {
            if (!vec) return kvp_emit<true, 1, 8, false, GATE, true, R4dUnchained>(s, heads, x, w, g, y, m);
            if (m.rows <= 16) {
                return chain ? kvp_emit<true, 1, 8, true, GATE, true, r4dchain, 1>(s, heads, x, w, g, y, m)
                             : kvp_emit<true, 1, 8, true, GATE, true, R4dUnchained, 1>(s, heads, x, w, g, y, m);
            }
            return chain ? kvp_emit<true, 2, 8, true, GATE, true, r4dchain, 4>(s, heads, x, w, g, y, m)
                         : kvp_emit<true, 2, 8, true, GATE, true, R4dUnchained, 4>(s, heads, x, w, g, y, m);
        }
    }
    if (!vec) return kvp_emit<ABSORB, 1, 1, false, GATE, false, R4dUnchained>(s, heads, x, w, g, y, m);
    if (chain) {
        switch (mb) {
            case 1: return kvp_emit<ABSORB, 1, 1, true, GATE, false, r4dchain>(s, heads, x, w, g, y, m);
            case 2: return kvp_emit<ABSORB, 2, 1, true, GATE, false, r4dchain>(s, heads, x, w, g, y, m);
            case 4: return kvp_emit<ABSORB, 4, 1, true, GATE, false, r4dchain>(s, heads, x, w, g, y, m);
            default: return kvp_emit<ABSORB, 8, 1, true, GATE, false, r4dchain>(s, heads, x, w, g, y, m);
        }
    }
    /* expand at four token tiles: the workgroup stages the tokens' block once for four column tiles */
    if constexpr (!ABSORB) {
        if (stage && mb == 4) return kvp_emit_staged<GATE>(s, heads, x, w, g, y, m);
    }
    /* absorb: two column tiles a wave past decode heights, half the token fragments' traffic;
     * expand's split workgroup takes one */
    if (!ABSORB || m.rows <= 16) {
        switch (mb) {
            case 1: return kvp_emit<ABSORB, 1, 1, true, GATE, false, R4dUnchained>(s, heads, x, w, g, y, m);
            case 2: return kvp_emit<ABSORB, 2, 1, true, GATE, false, R4dUnchained>(s, heads, x, w, g, y, m);
            case 4: return kvp_emit<ABSORB, 4, 1, true, GATE, false, R4dUnchained>(s, heads, x, w, g, y, m);
            default: return kvp_emit<ABSORB, 8, 1, true, GATE, false, R4dUnchained>(s, heads, x, w, g, y, m);
        }
    }
    if constexpr (ABSORB) {
        switch (mb) {
            case 1: return kvp_emit<true, 1, 2, true, GATE, false, R4dUnchained>(s, heads, x, w, g, y, m);
            case 2: return kvp_emit<true, 2, 2, true, GATE, false, R4dUnchained>(s, heads, x, w, g, y, m);
            case 4: return kvp_emit<true, 4, 2, true, GATE, false, R4dUnchained>(s, heads, x, w, g, y, m);
            /* eight token tiles take one column tile: two would need 256 VGPRs and spill */
            default: return kvp_emit<true, 8, 1, true, GATE, false, R4dUnchained>(s, heads, x, w, g, y, m);
        }
    }
    return R4D_NO(RAD_E_INVAL);
}

// One thread a chunk of C elements (8 for 16-byte accesses, 1 otherwise) of one (row, head): the
// k row's chunks, kvb's then k_rope's, then the v row's.
template <int C>
__global__ __launch_bounds__(256) void kv_split_kernel(
    const uint16_t* __restrict__ kvb, const uint16_t* __restrict__ kr, uint16_t* __restrict__ k,
    uint16_t* __restrict__ v, uint32_t N, uint32_t heads, uint32_t kd, uint32_t vd, uint32_t rd,
    uint64_t bp, uint64_t rp, uint64_t kp, uint64_t vp) {
    const uint32_t kc = (kd + rd) / C, vc = vd / C, per = kc + vc;
    const uint64_t g = (uint64_t)blockIdx.x * 256u + threadIdx.x;
    if (g >= (uint64_t)N * heads * per) return;
    const uint64_t rh = g / per;
    const uint32_t c = (uint32_t)(g % per), h = (uint32_t)(rh % heads);
    const uint64_t i = rh / heads;
    const uint16_t* src = kvb + i * bp + (uint64_t)h * (kd + vd);
    uint16_t* dst;
    const uint16_t* from;
    if (c < kc) {
        const uint32_t e = c * C;
        dst = k + i * kp + (uint64_t)h * (kd + rd) + e;
        from = e < kd ? src + e : kr + i * rp + (e - kd);
    } else {
        const uint32_t e = (c - kc) * C;
        dst = v + i * vp + (uint64_t)h * vd + e;
        from = src + kd + e;
    }
    if (C == 8) *(uint4*)dst = *(const uint4*)from;
    else        *dst = *from;
}

}  // namespace

/* The `mb` law (the row's tunable, 0 = this): one token tile a wave up to 16 rows, four past them,
 * so a prefill launch reads kv_b's block once for every 64 tokens (measured on the R9700 over 1, 2,
 * 4 and 8 at 8 to 64 heads and M 1 to 1024: four is the fastest or within a few percent of it
 * from 32 rows on, in both modes). Bit-neutral. */
static int kvp_mb(long long M, long long tuned) {
    if (tuned == 1 || tuned == 2 || tuned == 4 || tuned == 8) return (int)tuned;
    return M <= 16 ? 1 : 4;
}

/* mla_project_kv (gate null) and mla_expand_gate (gate the [M, heads * v_dim] logits). */
static int kvp_launch(const RadArgs* a, RadStream s, const RadTensor* x, const RadTensor* w,
                      const RadTensor* gt, const RadTensor* y, bool absorb) {
    if (x->dtype != RAD_BF16 || w->dtype != RAD_BF16 || y->dtype != RAD_BF16 ||
        (gt && gt->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    const long h = r4d_geti_or(a, "heads", 0);
    if (h < 1 || h > 64 || r4d_geti_or(a, "k_dim", 0) != kKd || r4d_geti_or(a, "v_dim", 0) != kVd ||
        r4d_geti_or(a, "latent_dim", 0) != kLatent)
        return R4D_NO(RAD_E_SHAPE);
    const long xw = absorb ? kKd : kLatent, yw = absorb ? kLatent : kVd;
    /* [M, heads * width] or [M, heads, width]: a token's heads are one row, a head a slice. */
    long long M = 0, My = 0, Mg = 0;
    const long long xr = r4d_rows_pitch(x, h * xw, &M), yr = r4d_rows_pitch(y, h * yw, &My);
    const long long gr = gt ? r4d_rows_pitch(gt, h * kVd, &Mg) : 0;
    if (xr < 0 || yr < 0 || gr < 0) return R4D_NO(RAD_E_STRIDE);
    if (M < 1 || M > 65535 || My != M || (gt && Mg != M)) return R4D_NO(RAD_E_SHAPE);
    if (w->rank != 2 || w->shape[0] != h * kRows || w->shape[1] != kLatent || w->stride[1] != 1 ||
        w->stride[0] < kLatent)
        return R4D_NO(RAD_E_SHAPE);
    const KvProjectMeta m{ (long)xr, xw, (long)w->stride[0], (long)yr, yw, (long)gr, (int)M };
    const auto* xp = (const uint16_t*)x->data;
    const auto* wp = (const uint16_t*)w->data;
    const auto* gp = gt ? (const uint16_t*)gt->data : nullptr;
    auto* yp = (uint16_t*)y->data;
    /* 16-byte fragments, load_tr's row pieces and 16-byte stores need every row on the grid */
    const bool vec = xr % 8 == 0 && yr % 8 == 0 && gr % 8 == 0 && m.wp % 8 == 0 &&
                     r4d_aligned(xp, 16) && r4d_aligned(wp, 16) && r4d_aligned(yp, 16) &&
                     (!gp || r4d_aligned(gp, 16));
    const int mb = kvp_mb(M, r4d_geti_or(a, "mb", 0));
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;
    /* `stage` 1 keeps kvp_body's expand (the A/B arm); 0 stages wherever the form allows */
    const bool stage = r4d_geti_or(a, "stage", 0) != 1;
    /* frame: `wht128` (the rotated latent cache) or `none` (the default). The expansion
     * takes it and cannot act on it: the sink un-rotated the latent before it wrote it. */
    const char* kvr = r4d_gets(a, "kv_rot");
    bool rot = false;
    if (kvr && *kvr && std::strcmp(kvr, "none")) {
        if (std::strcmp(kvr, "wht128")) return R4D_NO(RAD_E_SHAPE);
        rot = true;
    }
    const unsigned H = (unsigned)h;
    if (absorb) return kvp_pick<true, false>(s, H, mb, vec, chain, stage, rot, xp, wp, nullptr, yp, m);
    if (gp) return kvp_pick<false, true>(s, H, mb, vec, chain, stage, false, xp, wp, gp, yp, m);
    return kvp_pick<false, false>(s, H, mb, vec, chain, stage, false, xp, wp, nullptr, yp, m);
}

extern "C" int r4d_rad_mla_project_kv(const RadArgs* a, RadStream s) {
    const RadTensor* x = r4d_opt(a, 0);
    const RadTensor* w = r4d_opt(a, 1);
    const RadTensor* y = r4d_opt(a, 2);
    if (!x || !w || !y) return R4D_NO(RAD_E_INVAL);
    const char* mode = r4d_gets(a, "mode");
    const bool absorb = mode && !std::strcmp(mode, "absorb"),
               expand = mode && !std::strcmp(mode, "expand");
    if (!absorb && !expand) return R4D_NO(RAD_E_SHAPE);
    return kvp_launch(a, s, x, w, nullptr, y, absorb);
}

/* Operands: [0] x (the latent attention's output) [1] w (kv_b) [2] g (the gate's logits) [3] y */
extern "C" int r4d_rad_mla_expand_gate(const RadArgs* a, RadStream s) {
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *g = r4d_opt(a, 2), *y = r4d_opt(a, 3);
    if (!x || !w || !g || !y) return R4D_NO(RAD_E_INVAL);
    return kvp_launch(a, s, x, w, g, y, false);
}

/* Operands: [0] x (the latent attention's output) [1] w (kv_b) [2] g (the gate's logits) [3] q
 * (int8 [M, heads * v_dim]) [4] scale (f32 [M, heads * v_dim / 128]) [5] out_bf16? (the gated product,
 * [M, heads, v_dim] or [M, heads * v_dim]). */
extern "C" int r4d_rad_mla_expand_gate_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *g = r4d_opt(a, 2), *q = r4d_opt(a, 3),
                    *sc = r4d_opt(a, 4), *y = r4d_opt(a, 5);
    if (!x || !w || !g || !q || !sc) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || w->dtype != RAD_BF16 || g->dtype != RAD_BF16 || q->dtype != RAD_I8 ||
        sc->dtype != RAD_F32 || (y && y->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    const long h = r4d_geti_or(a, "heads", 0);
    if (h < 1 || h > 64 || r4d_geti_or(a, "k_dim", 0) != kKd || r4d_geti_or(a, "v_dim", 0) != kVd ||
        r4d_geti_or(a, "latent_dim", 0) != kLatent || r4d_geti_or(a, "group", kQG) != kQG)
        return R4D_NO(RAD_E_SHAPE);
    long long M = 0, Mg = 0, Mq = 0, Ms = 0, My = 0;
    const long long xr = r4d_rows_pitch(x, h * kLatent, &M), gr = r4d_rows_pitch(g, h * kVd, &Mg),
                    qr = r4d_rows_pitch(q, h * kVd, &Mq), sr = r4d_rows_pitch(sc, h * kVd / kQG, &Ms),
                    yr = y ? r4d_rows_pitch(y, h * kVd, &My) : 0;
    if (xr < 0 || gr < 0 || qr < 0 || sr < 0 || yr < 0) return R4D_NO(RAD_E_STRIDE);
    if (M < 1 || M > 65535 || Mg != M || Mq != M || Ms != M || (y && My != M)) return R4D_NO(RAD_E_SHAPE);
    if (w->rank != 2 || w->shape[0] != h * kRows || w->shape[1] != kLatent || w->stride[1] != 1 ||
        w->stride[0] < kLatent)
        return R4D_NO(RAD_E_SHAPE);
    const auto* xp = (const uint16_t*)x->data;
    const auto* wp = (const uint16_t*)w->data;
    const auto* gp = (const uint16_t*)g->data;
    auto* yp = y ? (uint16_t*)y->data : nullptr;
    /* 16-byte fragments, load_tr's row pieces, 16-byte stores and the 4-byte code stores */
    if (xr % 8 || gr % 8 || yr % 8 || w->stride[0] % 8 || qr % 4 || !r4d_aligned(xp, 16) ||
        !r4d_aligned(wp, 16) || !r4d_aligned(gp, 16) || (yp && !r4d_aligned(yp, 16)) ||
        !r4d_aligned(q->data, 4))
        return R4D_NO(RAD_E_ALIGN);
    const KvQuantMeta m{ (long)xr, (long)w->stride[0], (long)gr, (long)qr, (long)sr, (long)yr, (int)M,
                         (int)h };
    /* At prefill heights (M > 64), MB=4 shares kv_b across 64 tokens per block (4x less
     * weight HBM traffic) while reusing the same 36 KiB LDS across token tiles. */
    if (M > 64) {
        const unsigned zt4 = (unsigned)((M + 63) / 64);
        const dim3 grid4(kVd / kQG, r4d_cliff_rows((unsigned)h, (unsigned)(kVd / kQG) * zt4,
                                                   (unsigned)(kQThreads / 32)), zt4);
        return R4D_EMIT(s, (kv_expand_gate_quant<4, R4dUnchained>), grid4, dim3(kQThreads), 0,
                        xp, wp, gp, (signed char*)q->data, (float*)sc->data, yp, m);
    }
    const unsigned zt = (unsigned)((M + 15) / 16);
    /* The heads axis stepped past the full-card cliff (r4d_cliff_rows): at 32 heads one token
     * tile is 2048 wavefronts (two tiles at M = 32), a count measured here at
     * 1.09-1.26x at 32 heads and 1.01-1.06x at 64 (0.975x at M = 16, the one exception), and
     * the extra head's workgroup returns at once. */
    const dim3 grid(kVd / kQG, r4d_cliff_rows((unsigned)h, (unsigned)(kVd / kQG) * zt,
                                              (unsigned)(kQThreads / 32)), zt);
    if (r4d_geti_or(a, "chain", 0) != 0 && M <= 64)
        return R4D_EMIT(s, (kv_expand_gate_quant<1, r4dchain>), grid, dim3(kQThreads), 0, xp, wp, gp,
                        (signed char*)q->data, (float*)sc->data, yp, m);
    return R4D_EMIT(s, (kv_expand_gate_quant<1, R4dUnchained>), grid, dim3(kQThreads), 0, xp, wp, gp,
                    (signed char*)q->data, (float*)sc->data, yp, m);
}

extern "C" int r4d_rad_mla_kv_split(const RadArgs* a, RadStream s) {
    const RadTensor *kvb = r4d_opt(a, 0), *kr = r4d_opt(a, 1), *k = r4d_opt(a, 2),
                    *v = r4d_opt(a, 3);
    if (!kvb || !kr || !k || !v) return R4D_NO(RAD_E_INVAL);
    if (kvb->dtype != RAD_BF16 || kr->dtype != RAD_BF16 || k->dtype != RAD_BF16 ||
        v->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    const long long H = r4d_geti_or(a, "heads", 0), kd = r4d_geti_or(a, "k_dim", 0),
                    vd = r4d_geti_or(a, "v_dim", 0), rd = r4d_geti_or(a, "rope_dim", 0);
    long long kd_vd = 0, kd_rd = 0, h_kdvd = 0, h_kdrd = 0, h_vd = 0, kdrdvd = 0;
    if (H < 1 || kd < 1 || vd < 1 || rd < 1 ||
        !r4d_add_ok(kd, vd, &kd_vd) || !r4d_add_ok(kd, rd, &kd_rd) ||
        !r4d_add_ok(kd_vd, rd, &kdrdvd) ||
        !r4d_mul_ok(H, kd_vd, &h_kdvd) || !r4d_mul_ok(H, kd_rd, &h_kdrd) ||
        !r4d_mul_ok(H, vd, &h_vd))
        return R4D_NO(RAD_E_SHAPE);
    long long N = 0, Nr = 0, Nk = 0, Nv = 0;
    const long long bp = r4d_rows_pitch(kvb, h_kdvd, &N), rp = r4d_rows_pitch(kr, rd, &Nr),
                    kp = r4d_rows_pitch(k, h_kdrd, &Nk),
                    vp = r4d_rows_pitch(v, h_vd, &Nv);
    if (bp < 0 || rp < 0 || kp < 0 || vp < 0) return R4D_NO(RAD_E_STRIDE);
    if (N < 1 || Nr != N || Nk != N || Nv != N ||
        !r4d_u32_ok(N) || !r4d_u32_ok(H) || !r4d_u32_ok(kd) || !r4d_u32_ok(vd) || !r4d_u32_ok(rd))
        return R4D_NO(RAD_E_SHAPE);
    const bool vec = kd % 8 == 0 && vd % 8 == 0 && rd % 8 == 0 && bp % 8 == 0 && rp % 8 == 0 &&
                     kp % 8 == 0 && vp % 8 == 0 && r4d_aligned(kvb->data, 16) &&
                     r4d_aligned(kr->data, 16) && r4d_aligned(k->data, 16) &&
                     r4d_aligned(v->data, 16);
    const long long per = kdrdvd / (vec ? 8 : 1);
    long long total_ll = 0;
    if (!r4d_mul3_ok(N, H, per, &total_ll)) return R4D_NO(RAD_E_SHAPE);
    const unsigned long long blocks = (unsigned long long)(1 + (total_ll - 1) / 256);
    if (blocks > 0x7fffffffull) return R4D_NO(RAD_E_SHAPE);
#define R4D_KVS(C)                                                                               \
    R4D_EMIT(s, (kv_split_kernel<C>), dim3((uint32_t)blocks), dim3(256), 0,                      \
             (const uint16_t*)kvb->data, (const uint16_t*)kr->data, (uint16_t*)k->data,         \
             (uint16_t*)v->data, (uint32_t)N, (uint32_t)H, (uint32_t)kd, (uint32_t)vd,           \
             (uint32_t)rd, (uint64_t)bp, (uint64_t)rp, (uint64_t)kp, (uint64_t)vp)
    return vec ? R4D_KVS(8) : R4D_KVS(1);
#undef R4D_KVS
}
