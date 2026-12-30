/* r3d_moe_gemm_mxfp4a8.hip -- moe_gemm_mxfp4a8: the grouped GEMM with canonical MXFP4 experts.
 *
 *   y[i, n] = sum_k a[tok(i), k] * w_e[n, k],   e = the expert of sorted row i
 *
 * The activation is E4M3 with one f32 scale per (row, a_group of K), a_group any multiple of 32
 * (128 by default; NemoChonk and ERNIE-5.5 quantise their expert activations per 32). The weight is canonical MXFP4:
 * packed E2M1 codes (two a byte) with one E8M0 scale per 32 of K. E2M1's eight magnitudes
 * {0, .5, 1, 1.5, 2, 3, 4, 6} are exactly representable in E4M3, so each weight code is decoded to
 * an E4M3 byte (the v_perm_b32 unpack, the exact d=0 row) and both operands run on the f16
 * wave-matrix (f32 accumulate). Each 32-wide E8M0 scale folds into the f32 accumulator per group.
 *
 * One block per 16 expert-sorted rows, walking the runs (contiguous rows per expert) in its tile,
 * the same run-walk / gather structure as moe_gemm_q. Expert e is entry e/2 of the even (`w` /
 * `w_scale`) or odd (`w_odd` / `w_odd_scale`) weight tables (r3d_moe_tab.h). K is a multiple of
 * 128; the N tail clamps.
 */
#include "r3d_moe_gemm_common.h"
#include "r3d_fp8_dequant.h"

namespace {

constexpr int kThreads = 256;           // eight waves
constexpr int kWaves   = kThreads / kWave;
constexpr int kNBlock  = 128;           // a block is 16 rows x 128 cols: eight waves x 16 cols
constexpr int kGroup   = 128;           // a k tile: four 32-wide E8M0 groups
constexpr int kAPitch  = 33;            // dwords a staged activation row: 32 (128 E4M3) + 1
constexpr int kWPitch  = 17;            // dwords a staged weight row: 16 (128 E2M1 = 64 B) + 1

/* Eight packed E2M1 codes (four bytes, element 2j in the low nibble of byte j) -> eight E4M3 bytes
 * in k order (word 0 = elements 0..3, word 1 = 4..7). The exact d=0 row of the folded-magnitude
 * table (R4D_MXFP4_MAG0); E2M1's magnitudes are a subset of E4M3, so this is lossless. */
__device__ __forceinline__ void e2m1x8_to_e4m3x8(uint32_t wv, uint32_t* lo, uint32_t* hi)
{
    const uint32_t t0 = 0x3c383000u, t1 = 0x4c484440u;
    const uint32_t ev = wv & 0x0F0F0F0Fu;          // low nibble of each byte  -> even elements
    const uint32_t od = (wv >> 4) & 0x0F0F0F0Fu;   // high nibble              -> odd elements
    const uint32_t be = __builtin_amdgcn_perm(t1, t0, ev & 0x07070707u) | ((ev & 0x08080808u) << 4);
    const uint32_t bo = __builtin_amdgcn_perm(t1, t0, od & 0x07070707u) | ((od & 0x08080808u) << 4);
    *lo = __builtin_amdgcn_perm(bo, be, 0x05010400u);
    *hi = __builtin_amdgcn_perm(bo, be, 0x07030602u);
}

/* An E8M0 byte to f32: the byte is the f32 exponent field (bias 127). Code 255 is NaN, code 0 is
 * 2^-127 (a representable subnormal: f32 bits 0x00400000, as abi's rad_e8m0_to_f32; 0x00200000
 * would be 2^-128, half the value). */
__device__ __forceinline__ float e8m0_to_f32(uint32_t e)
{
    return __uint_as_float(e == 255 ? 0x7fc00000u : e ? (e << 23) : 0x00400000u);
}

__device__ __forceinline__ _Float16 h16(uint32_t w) { return __builtin_bit_cast(_Float16, (uint16_t)w); }

__global__ __launch_bounds__(kThreads) R3D_WAVES(kWaves) void moe_mx_kernel(
    const uint8_t* __restrict__ a, const float* __restrict__ a_scale,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, R3dMoeTabs tw,
    uint16_t* __restrict__ y, int T, int N, int K, int a_ld, int as_ld, int y_ld,
    int n_expert, int top_k, int a_sorted, int ag32n)
{
    __shared__ __align__(16) uint32_t s_a[16 * kAPitch];
    __shared__ __align__(16) uint32_t s_w[kNBlock * kWPitch];
    __shared__ __align__(16) uint16_t s_tbl[R3D_E4M3_TBL];
    __shared__ int32_t s_tok[16];
    __shared__ int32_t s_nruns;
    __shared__ int32_t s_rs[16], s_re[16], s_e[16];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1);
    const uint32_t wv = tid / kWave;          // the wave index (0..7): owns cols wv*16..wv*16+16
    const uint32_t r = lane & 15;

    r3d_e4m3_f16_init(s_tbl, (int)tid, kThreads);   // the E4M3 -> f16 table

    const uint32_t r0 = (uint32_t)blockIdx.y * 16;   // the block's sorted rows
    const uint32_t n0 = (uint32_t)blockIdx.x * kNBlock;
    const uint32_t r1 = (r0 + 16 < (uint32_t)T) ? r0 + 16 : (uint32_t)T;

    r3d_moe::setup_runs(sorted, off, r0, r1, tid, 16, T, n_expert, top_k, a_sorted,
                        s_tok, &s_nruns, s_rs, s_re, s_e);
    const int nruns = s_nruns;

    const uint32_t nc = n0 + wv * 16 + r;   // this wave's output column
    const int n_real = (int)(nc < (uint32_t)N ? nc : (uint32_t)N - 1);

    // One GEMM per run: the run's rows read the gathered activation and expert e's weight. Rows the
    // run does not own are padding (reading the run's first row) and their output is dropped.
    for (int run = 0; run < nruns; ++run) {
        const int rs = s_rs[run], re = s_re[run], e = s_e[run];
        v8float acc = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        if (e >= 0) {
        // Expert e is entry e/2 of class e%2's tables: E2M1 codes two a byte, one E8M0 exponent
        // per (row, 32 of K).
        const int cls = e & 1, e2 = e >> 1;
        const uint8_t* wbase = r3d_tab_at(tw.w[cls], e2);
        const int w_ld_b = tw.w[cls].ld / 2;
        const uint8_t* wsb = r3d_tab_at(tw.s[cls], e2);
        const int ws_ld = tw.s[cls].ld;

        for (int b = 0; b < K / kGroup; ++b) {
            const int kt = b * kGroup;

            // Stage 16 rows x 128 E4M3 of the gathered activation; padding rows read the run's first.
            for (int i = (int)tid; i < 16 * (kGroup / 4); i += kThreads) {
                const int row = i / (kGroup / 4), d = i % (kGroup / 4);
                const int src = (rs <= (int)(r0 + row) && (int)(r0 + row) < re) ? s_tok[row]
                                                                                 : s_tok[rs - (int)r0];
                const int rr = (src < 0) ? 0 : src;
                s_a[(size_t)row * kAPitch + d] = *(const uint32_t*)(a + (size_t)rr * a_ld + kt + 4 * d);
            }
            // Stage 128 cols x 128 E2M1 of the expert's weight (64 bytes = 16 dwords a row).
            for (int i = (int)tid; i < kNBlock * (kGroup / 8); i += kThreads) {
                const int col = i / (kGroup / 8), d = i % (kGroup / 8);
                const int nn = (int)(n0 + col < (uint32_t)N ? n0 + col : (uint32_t)N - 1);
                s_w[(size_t)col * kWPitch + d] =
                    *(const uint32_t*)(wbase + (size_t)nn * w_ld_b + kt / 2 + 4 * d);
            }
            group_barrier();

            const uint32_t* ap = s_a + (size_t)r * kAPitch;
            const uint32_t* wp = s_w + (size_t)(wv * 16 + r) * kWPitch;   // this wave's 16 cols
            // The weight scale for this lane's column, per 32-of-K group.
            const int wn = n_real;
#pragma unroll
            for (int g32 = 0; g32 < 4; ++g32) {
                v8float blk = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
#pragma unroll
                for (int k = g32 * 32; k < g32 * 32 + 32; k += 16) {
                    uint32_t af[8], bf[8];
                    // 16 E4M3 (four dwords) -> 16 f16 (eight dwords).
                    r3d_e4m3x8_decode<0>(s_tbl, uint2{ ap[k / 4], ap[k / 4 + 1] }, af);
                    r3d_e4m3x8_decode<0>(s_tbl, uint2{ ap[k / 4 + 2], ap[k / 4 + 3] }, af + 4);
                    // 16 E2M1 (two dwords) -> 16 E4M3 (four dwords) -> 16 f16 (eight dwords).
                    uint32_t e4lo, e4hi, e4lo2, e4hi2;
                    e2m1x8_to_e4m3x8(wp[k / 8], &e4lo, &e4hi);
                    e2m1x8_to_e4m3x8(wp[k / 8 + 1], &e4lo2, &e4hi2);
                    r3d_e4m3x8_decode<0>(s_tbl, uint2{ e4lo, e4hi }, bf);
                    r3d_e4m3x8_decode<0>(s_tbl, uint2{ e4lo2, e4hi2 }, bf + 4);
                    v16half fa, fb;
#pragma unroll
                    for (int q = 0; q < 8; ++q) { fa[2 * q] = h16(af[q] & 0xffffu); fa[2 * q + 1] = h16(af[q] >> 16); }
#pragma unroll
                    for (int q = 0; q < 8; ++q) { fb[2 * q] = h16(bf[q] & 0xffffu); fb[2 * q + 1] = h16(bf[q] >> 16); }
                    blk = wmma_f16(fa, fb, blk);
                }
                group_barrier();
                // Fold the g32-group's scales: the weight E8M0 (per 32) and the activation f32 (per
                // a_group: 32-group 4 b + g32 lies in column (4 b + g32) / (a_group / 32)).
                const float sw = e8m0_to_f32((uint32_t)wsb[(size_t)wn * ws_ld + b * 4 + g32]);
                r3d_moe::fold_scales(acc, blk, a_scale, sw, s_tok, r0, rs, re, as_ld,
                                     (b * 4 + g32) / ag32n, lane);
            }
        }

        }
        r3d_moe::store_run(y, acc, r0, rs, re, nc, N, y_ld, lane);
    }
}

/* ---------------------------------------------------------------- the decode form (few rows)
 *
 * At decode the call has M * top_k rows (10 at one token), nearly one per expert, and the tile
 * kernel's grid is N / 128 x T / 16: six workgroups for the down projection (N 768), each walking
 * K 4096 alone, latency-bound on weights that may be read in place over the link. This form is a
 * grouped GEMV: one workgroup a (sorted row, 32 output columns), a wave four columns, a lane one
 * 32-wide E8M0 group per pass (16 code bytes, coalesced across the wave along the weight row). The
 * row's activation is staged once as f16 pairs; E2M1 codes become f16 pairs through a 256-entry
 * byte table; each product is exact in v_dot2_f32_f16 and accumulates in f32 per group, and the
 * group folds in as sub * sa * sw (libref's order), the groups then reduced across the wave.
 * Rows below off[0] are left alone, rows of no expert (past off[n_expert], or a dropped slot) are
 * written zero, as libref does. */
constexpr int kDecThreads = 256;
constexpr int kDecCols    = 32;      // output columns a workgroup: 8 waves x 4
constexpr int kDecMaxK    = 8192;    // the staged row: K / 2 dwords of f16 pairs

__global__ __launch_bounds__(kDecThreads) void moe_mx_dec_kernel(
    const uint8_t* __restrict__ a, const float* __restrict__ a_scale,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, R3dMoeTabs tw,
    uint16_t* __restrict__ y, int N, int K, int a_ld, int as_ld, int y_ld,
    int n_expert, int top_k, int a_sorted, int ag32n)
{
    __shared__ __align__(16) uint32_t s_act[kDecMaxK / 2];
    __shared__ uint32_t s_w2h[256];
    __shared__ uint16_t s_tbl[R3D_E4M3_TBL];
    __shared__ float s_as[kDecMaxK / 32];

    const int tid = (int)threadIdx.x, lane = tid & 31, wv = tid >> 5;
    const int i = (int)blockIdx.y, nb = (int)blockIdx.x * kDecCols;
    if (i < off[0]) return;                       // an earlier split call's row
    int e = -1;
    const int f = sorted[i];
    if (f >= 0 && i < off[n_expert]) {
        int lo = 0, hi = n_expert;
        while (lo + 1 < hi) { const int mid = (lo + hi) >> 1; if (off[mid] <= i) lo = mid; else hi = mid; }
        e = lo;
    }
    if (e < 0) {
        if (tid < kDecCols && nb + tid < N) y[(size_t)i * y_ld + nb + tid] = 0;
        return;
    }
    const int tok = a_sorted ? i : f / top_k;

    /* E2M1 byte -> two f16 (low nibble first): {0, .5, 1, 1.5, 2, 3, 4, 6}, sign in bit 3. */
    {
        const uint32_t mag[8] = { 0x0000u, 0x3800u, 0x3c00u, 0x3e00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u };
        const uint32_t b = (uint32_t)tid;         // kDecThreads == 256: one entry a thread
        const uint32_t l = b & 15u, h = b >> 4;
        const uint32_t lv = mag[l & 7u] | ((l & 8u) << 12), hv = mag[h & 7u] | ((h & 8u) << 12);
        s_w2h[b] = lv | (hv << 16);
    }
    r3d_e4m3_f16_init(s_tbl, tid, kDecThreads);    // ends with a barrier
    const uint8_t* ar = a + (size_t)tok * a_ld;
    for (int d = tid; d < K / 8; d += kDecThreads) {
        uint32_t w4[4];
        r3d_e4m3x8_decode<0>(s_tbl, uint2{ *(const uint32_t*)(ar + 8 * d), *(const uint32_t*)(ar + 8 * d + 4) }, w4);
        s_act[4 * d] = w4[0]; s_act[4 * d + 1] = w4[1]; s_act[4 * d + 2] = w4[2]; s_act[4 * d + 3] = w4[3];
    }
    const int nag = (K / 32 + ag32n - 1) / ag32n;
    for (int g = tid; g < nag; g += kDecThreads) s_as[g] = a_scale[(size_t)tok * as_ld + g];
    __syncthreads();

    const int cls = e & 1, e2 = e >> 1;
    const uint8_t* wbase = r3d_tab_at(tw.w[cls], e2);
    const int w_ld_b = tw.w[cls].ld / 2;
    const uint8_t* wsb = r3d_tab_at(tw.s[cls], e2);
    const int ws_ld = tw.s[cls].ld;
    const int G = K / 32;
#pragma unroll
    for (int cc = 0; cc < kDecCols / 8; ++cc) {
        const int n = nb + wv * (kDecCols / 8) + cc;
        if (n >= N) break;                        // wave-uniform
        const uint8_t* wr = wbase + (size_t)n * w_ld_b;
        const uint8_t* sr = wsb + (size_t)n * ws_ld;
        float acc = 0.f;
        for (int g = lane; g < G; g += 32) {
            const uint32_t* wp = (const uint32_t*)(wr + 16 * g);
            const uint32_t c4[4] = { wp[0], wp[1], wp[2], wp[3] };
            const uint32_t* ap = s_act + 16 * g;
            float sub = 0.f;
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
                for (int bq = 0; bq < 4; ++bq) {
                    const uint32_t wh = s_w2h[(c4[q] >> (8 * bq)) & 0xffu];
                    sub = __builtin_amdgcn_fdot2(__builtin_bit_cast(__attribute__((ext_vector_type(2))) _Float16, wh),
                                                 __builtin_bit_cast(__attribute__((ext_vector_type(2))) _Float16, ap[4 * q + bq]),
                                                 sub, false);
                }
            const float sa = s_as[g / ag32n];
            const float sw = e8m0_to_f32((uint32_t)sr[g]);
            acc += sub * sa * sw;
        }
#pragma unroll
        for (int m = 16; m >= 1; m >>= 1) acc += __shfl_xor(acc, m, 32);
        if (lane == 0) y[(size_t)i * y_ld + n] = f32_to_bf16(acc);
    }
}

/* ---------------------------------------------------------------- the prefill form (many rows)
 *
 * Expert-aligned tiles of kPM sorted rows x kPN columns: the block's first act is a prefix over
 * the expert offsets (ceil(rows_e / kPM) tiles an expert, then the rows past off[n_expert] as
 * tiles of zeros), so a tile never spans two experts and no WMMA is spent on another expert's
 * rows. K advances in chunks of kPK: the chunk's activation rows (E4M3) and weight rows (E2M1)
 * are decoded ONCE into f16 in LDS (the exact 256-entry E4M3 table, a 256-entry byte -> f16-pair
 * table for E2M1) and every wave reads its fragments from there. Eight waves as 2 (rows) x 4
 * (columns), a wave a 32 x 32 block = 2 x 2 WMMA tiles. Each 32-wide E8M0 group's products sum
 * in their own accumulators and fold into the f32 result as sub * sa * sw, libref's order. A
 * dropped slot's row (sorted < 0) stages zeros, so it writes zero as libref does. */
constexpr int kPM = 64, kPN = 128, kPK = 64;
constexpr int kPThreads = 256;
constexpr int kPPitch = kPK + 8;              // halves a staged f16 row (144 B: 16-byte aligned, skewed)

__global__ __launch_bounds__(kPThreads) void moe_mx_pre_kernel(
    const uint8_t* __restrict__ a, const float* __restrict__ a_scale,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, R3dMoeTabs tw,
    uint16_t* __restrict__ y, int T, int N, int K, int a_ld, int as_ld, int y_ld,
    int n_expert, int top_k, int a_sorted, int ag32n)
{
    __shared__ __align__(16) uint16_t sA[kPM * kPPitch];
    __shared__ __align__(16) uint16_t sB[kPN * kPPitch];
    __shared__ uint32_t s_w2h[256];
    __shared__ uint16_t s_tbl[R3D_E4M3_TBL];
    __shared__ float s_sa[kPM][kPK / 32];
    __shared__ float s_sw[kPN][kPK / 32];
    __shared__ int32_t s_src[kPM];
    __shared__ int32_t s_scan[kPThreads];
    __shared__ int32_t s_tile[3];                 // expert (-1: zero tile), first row, end row

    const int tid = (int)threadIdx.x, lane = tid & 31, wv = tid >> 5;
    const int wm = wv >> 2, wn = wv & 3;          // the wave's 32-row half, 32-column quarter
    const int n0 = (int)blockIdx.x * kPN;
    const int t = (int)blockIdx.y;                // this block's tile, in expert order

    /* ---- the tile map. Entry x in 0..n_expert: expert x's tiles, entry n_expert the rows past
     * off[n_expert] (zero tiles). Thread j owns entries [j * EPT, j * EPT + EPT); a block scan of
     * the per-thread counts, then the owner of tile t writes it. A block past the last tile keeps
     * the empty range and returns. */
    if (tid == 0) { s_tile[0] = -1; s_tile[1] = 0; s_tile[2] = 0; }
    {
        const int hi = off[n_expert];
        const int ept = (n_expert + 1 + kPThreads - 1) / kPThreads;   // <= 4 at 1023 experts
        auto tiles_of = [&](int x) -> int {
            if (x < n_expert) return (off[x + 1] - off[x] + kPM - 1) / kPM;
            if (x == n_expert) return T > hi ? (T - hi + kPM - 1) / kPM : 0;
            return 0;
        };
        int mine = 0;
        for (int q = 0; q < ept; ++q) mine += tiles_of(tid * ept + q);
        int inc = mine;
        for (int m = 1; m < 32; m <<= 1) { const int v = __shfl_up(inc, m, 32); if (lane >= m) inc += v; }
        if (lane == 31) s_scan[wv] = inc;
        __syncthreads();
        if (tid == 0) {
            int run = 0;
            for (int w = 0; w < kPThreads / 32; ++w) { const int v = s_scan[w]; s_scan[w] = run; run += v; }
        }
        __syncthreads();
        int before = s_scan[wv] + inc - mine;          // tiles ahead of this thread's first entry
        if (t >= before && t < before + mine) {
            for (int q = 0; q < ept; ++q) {
                const int x = tid * ept + q, c = tiles_of(x);
                if (t < before + c) {
                    const int k = t - before;
                    const int rb = x < n_expert ? off[x] : hi, rend = x < n_expert ? off[x + 1] : T;
                    s_tile[0] = x < n_expert ? x : -1;
                    s_tile[1] = rb + k * kPM;
                    s_tile[2] = rb + k * kPM + kPM < rend ? rb + k * kPM + kPM : rend;
                    break;
                }
                before += c;
            }
        }
    }
    __syncthreads();
    const int e = s_tile[0], rs = s_tile[1], re = s_tile[2];
    if (rs >= re) return;                          // past the last tile
    if (e < 0) {                                   // rows past the last expert: zeros
        for (int i = tid; i < (re - rs) * kPN; i += kPThreads) {
            const int r = rs + i / kPN, n = n0 + i % kPN;
            if (n < N) y[(size_t)r * y_ld + n] = 0;
        }
        return;
    }
    if (tid < kPM) {
        const int i = rs + tid;
        int src = -1;
        if (i < re) { const int f = sorted[i]; src = f < 0 ? -1 : (a_sorted ? i : f / top_k); }
        s_src[tid] = src;
    }
    {
        const uint32_t mag[8] = { 0x0000u, 0x3800u, 0x3c00u, 0x3e00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u };
        const uint32_t b = (uint32_t)tid, l = b & 15u, h = b >> 4;
        s_w2h[b] = (mag[l & 7u] | ((l & 8u) << 12)) | ((mag[h & 7u] | ((h & 8u) << 12)) << 16);
    }
    r3d_e4m3_f16_init(s_tbl, tid, kPThreads);      // ends with a barrier (s_src, s_w2h too)

    const int cls = e & 1, e2 = e >> 1;
    const uint8_t* wbase = r3d_tab_at(tw.w[cls], e2);
    const int w_ld_b = tw.w[cls].ld / 2;
    const uint8_t* wsb = r3d_tab_at(tw.s[cls], e2);
    const int ws_ld = tw.s[cls].ld;

    v8float acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

    /* staging roles: A row tid >> 2, 16 codes (tid & 3); B column tid >> 1, 32 codes (tid & 1) */
    const int ar = tid >> 2, aq = tid & 3, bc = tid >> 1, bh = tid & 1;
    const int asrc = s_src[ar];
    const int bn = n0 + bc < N ? n0 + bc : N - 1;
    const uint8_t* arow = a + (size_t)(asrc < 0 ? 0 : asrc) * a_ld;
    const uint8_t* brow = wbase + (size_t)bn * w_ld_b;
    const uint8_t* bsrow = wsb + (size_t)bn * ws_ld;

    /* The chunk's raw bytes, loaded one chunk ahead so their latency hides behind the WMMAs. */
    uint32_t ca[4], cb[4], cs = 0u;
    float csa = 0.f;
    const bool sa_role = tid < kPM * (kPK / 32);
    const int sa_r = tid >> 1, sa_g = tid & 1, sa_src = sa_role ? s_src[sa_r] : -1;
    auto fetch = [&](int kc) {
        const uint32_t* ap = (const uint32_t*)(arow + kc + 16 * aq);
        if (asrc >= 0) { ca[0] = ap[0]; ca[1] = ap[1]; ca[2] = ap[2]; ca[3] = ap[3]; }
        else { ca[0] = ca[1] = ca[2] = ca[3] = 0u; }
        const uint32_t* bp = (const uint32_t*)(brow + kc / 2 + 16 * bh);
        cb[0] = bp[0]; cb[1] = bp[1]; cb[2] = bp[2]; cb[3] = bp[3];
        cs = (uint32_t)bsrow[kc / 32 + bh];
        if (sa_role) {
            const int col = (kc / 32 + sa_g) / ag32n;   // a_group / 32 weight groups share one
            csa = sa_src < 0 ? 0.f : a_scale[(size_t)sa_src * as_ld + col];
        }
    };
    fetch(0);

    for (int kc = 0; kc < K; kc += kPK) {
        /* ---- stage: decode once into f16 */
        {
            uint32_t h[8];
            r3d_e4m3x8_decode<0>(s_tbl, uint2{ ca[0], ca[1] }, h);
            r3d_e4m3x8_decode<0>(s_tbl, uint2{ ca[2], ca[3] }, h + 4);
            uint4* dst = (uint4*)(sA + ar * kPPitch + 16 * aq);
            dst[0] = make_uint4(h[0], h[1], h[2], h[3]);
            dst[1] = make_uint4(h[4], h[5], h[6], h[7]);
        }
        {
            uint32_t h[16];
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
                for (int j = 0; j < 4; ++j) h[4 * q + j] = s_w2h[(cb[q] >> (8 * j)) & 0xffu];
            uint4* dst = (uint4*)(sB + bc * kPPitch + 32 * bh);
            dst[0] = make_uint4(h[0], h[1], h[2], h[3]);
            dst[1] = make_uint4(h[4], h[5], h[6], h[7]);
            dst[2] = make_uint4(h[8], h[9], h[10], h[11]);
            dst[3] = make_uint4(h[12], h[13], h[14], h[15]);
            s_sw[bc][bh] = e8m0_to_f32(cs);
        }
        if (sa_role) s_sa[sa_r][sa_g] = csa;
        __syncthreads();
        if (kc + kPK < K) fetch(kc + kPK);

        /* ---- compute: per 32-wide group, 2 k steps x 2 x 2 tiles, then the fold */
#pragma unroll
        for (int g = 0; g < kPK / 32; ++g) {
            v8float sub[2][2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) sub[i][j] = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k0 = g * 32 + ks * 16;
                v16half fa[2], fb[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint4* pa = (const uint4*)(sA + (wm * 32 + i * 16 + (lane & 15)) * kPPitch + k0);
                    union { uint4 u[2]; v16half f; } ua; ua.u[0] = pa[0]; ua.u[1] = pa[1]; fa[i] = ua.f;
                    const uint4* pb = (const uint4*)(sB + (wn * 32 + i * 16 + (lane & 15)) * kPPitch + k0);
                    union { uint4 u[2]; v16half f; } ub; ub.u[0] = pb[0]; ub.u[1] = pb[1]; fb[i] = ub.f;
                }
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j) sub[i][j] = wmma_f16(fa[i], fb[j], sub[i][j]);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float sw = s_sw[wn * 32 + j * 16 + (lane & 15)][g];
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const float sa = s_sa[wm * 32 + i * 16 + 2 * q + (lane >> 4)][g];
                        acc[i][j][q] += sub[i][j][q] * sa * sw;
                    }
            }
        }
        __syncthreads();
    }
    /* ---- store the tile's rows (D[2q + lane/16][lane % 16] of each 16 x 16 tile) */
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + wn * 32 + j * 16 + (lane & 15);
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int r = rs + wm * 32 + i * 16 + 2 * q + (lane >> 4);
                if (r < re && n < N) y[(size_t)r * y_ld + n] = f32_to_bf16(acc[i][j][q]);
            }
        }
}

/* The decode form serves calls of at most this many rows (four tokens at top_k 10, an MTP verify
 * of three drafts): each row reads its expert's weight once, which the tile kernel shares only
 * across a run's rows, and runs are a row or two long here. */
constexpr long long kDecMaxRows = 48;

}  // namespace

extern "C" {

int r3d_rad_moe_gemm_mxfp4a8(const RadArgs* a, RadStream s)
{
    R3dMoeCall c;
    int rc = r3d_moe_call(a, true, &c);
    if (rc != RAD_OK) return rc;
    if (!c.a_scale) return R3D_NO(RAD_E_INVAL);
    if (c.a->dtype != RAD_F8E4M3 || c.a_scale->dtype != RAD_F32 || c.y->dtype != RAD_BF16)
        return R3D_NO(RAD_E_DTYPE);
    if (c.K % kGroup) return R3D_NO(RAD_E_SHAPE);   // the N tail clamps
    if (r3d_geti_or(a, "no_zero_tail", 0) != 0) return R3D_NO(RAD_E_UNSUPPORTED);
    /* The activation scale's group: a whole number of 32-wide groups (each E8M0 group then lies
     * inside one activation group), 128 by default. Anything else is refused rather than read at
     * the wrong column. */
    const long long a_group = r3d_geti_or(a, "a_group", 128);
    if (a_group < 32 || a_group % 32) return R3D_NO(RAD_E_SHAPE);
    if (c.a_scale->rank != 2 || c.a_scale->shape[1] < (c.K + a_group - 1) / a_group)
        return R3D_NO(RAD_E_SHAPE);
    R3dMoeTabs tw;
    rc = r3d_moe_q_tabs(c, RAD_FP4E2M1, 4, RAD_E8M0, 8, c.N, c.K / 32, &tw);
    if (rc != RAD_OK) return rc;
    if ((tw.w[0].ld | tw.w[1].ld) & 1) return R3D_NO(RAD_E_STRIDE);   // whole bytes a row
    const int a_ld = (int)c.a->stride[0], as_ld = (int)c.a_scale->stride[0];
    const int y_ld = (int)c.y->stride[0];

    if (c.T <= kDecMaxRows && c.K <= kDecMaxK) {
        dim3 dgrid((unsigned)((c.N + kDecCols - 1) / kDecCols), (unsigned)c.T), dblk(kDecThreads);
        moe_mx_dec_kernel<<<dgrid, dblk, 0, (hipStream_t)s>>>(
            (const uint8_t*)r3d_p(c.a), (const float*)r3d_p(c.a_scale), (const int32_t*)r3d_p(c.sorted),
            (const int32_t*)r3d_p(c.off), tw, (uint16_t*)r3d_wp(c.y), (int)c.N, (int)c.K,
            a_ld, as_ld, y_ld, (int)c.n_expert, (int)c.top_k, c.a_sorted, (int)(a_group / 32));
        return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
    }
    if (c.K % kPK == 0 && c.n_expert <= 1023) {
        /* At most one partial tile an expert, plus the tail's. */
        const long long tiles = c.T / kPM + c.n_expert + 1;
        dim3 pgrid((unsigned)((c.N + kPN - 1) / kPN), (unsigned)tiles), pblk(kPThreads);
        moe_mx_pre_kernel<<<pgrid, pblk, 0, (hipStream_t)s>>>(
            (const uint8_t*)r3d_p(c.a), (const float*)r3d_p(c.a_scale), (const int32_t*)r3d_p(c.sorted),
            (const int32_t*)r3d_p(c.off), tw, (uint16_t*)r3d_wp(c.y), (int)c.T, (int)c.N, (int)c.K,
            a_ld, as_ld, y_ld, (int)c.n_expert, (int)c.top_k, c.a_sorted, (int)(a_group / 32));
        return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
    }
    dim3 grid((unsigned)((c.N + kNBlock - 1) / kNBlock), (unsigned)((c.T + 15) / 16)), blk(kThreads);
    moe_mx_kernel<<<grid, blk, 0, (hipStream_t)s>>>(
        (const uint8_t*)r3d_p(c.a), (const float*)r3d_p(c.a_scale), (const int32_t*)r3d_p(c.sorted),
        (const int32_t*)r3d_p(c.off), tw, (uint16_t*)r3d_wp(c.y), (int)c.T, (int)c.N, (int)c.K,
        a_ld, as_ld, y_ld, (int)c.n_expert, (int)c.top_k, c.a_sorted, (int)(a_group / 32));
    return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
}

}  // extern "C"
