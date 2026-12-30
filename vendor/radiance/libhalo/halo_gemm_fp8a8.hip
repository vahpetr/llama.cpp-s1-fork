/* halo_gemm_fp8a8.hip - the block-scaled FP8 GEMMs (gemm_fp8a8_nt_m16, gemm_fp8a8_tiled and
 * the bias narrow row), gfx1151.
 *
 * C[M,N] = A[M,K] @ W[N,K]^T with both operands E4M3: A carries an f32 scale per (row, 128 K),
 * W a bf16 scale per 128x128 tile, read as the checkpoint ships them. gfx1151 has no fp8 matrix
 * instruction, so both operands are dequantised to bf16 in registers (halo_wmma.h's deq16_e4m3,
 * exact: every e4m3 value is a bf16) and multiplied on the bf16 WMMA, one 128-wide scale group
 * at a time, each group's product folded into the f32 accumulator with the product of the two
 * scales. The kernel design -- a wave a column, the weight fragment issued ahead of the
 * activation fragments, split-K folded through LDS in split order -- is the strix-halo-vllm
 * libhalo's production FP8 kernel, reworked for this family's two-sided scales: on that kernel
 * the activation is bf16 and only the weight carries a scale, here both do, and the activation
 * scale changes per row tile, so the fold is per tile rather than per column.
 *
 * Split-K is in-block (SK waves a column tile fold through LDS), so the caller's scratch the
 * narrow row declares is not used and its size query answers 0. libr4d splits over the caller's
 * scratch instead; the summation order is fixed either way, and a run repeats exactly.
 */
#include "halo_chain.h"
#include "halo.h"
#include "halo_launch.h"   // HALO_DYN_LDS: tests/halo_emu runs this unit on the host
#include "halo_fp8_args.h"
#include "halo_fp8_wmma.h"   // halo_fp8::e4m3_pk: the exact e4m3 decoder
#include "halo_wmma.h"
#include "halo_gdn_wmma.h"   // fragP / accRow for the LDS-tiled prefill kernel
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstdlib>

typedef int int4v __attribute__((ext_vector_type(4)));
using halo::deq16_e4m3;

/* 2^120: what halo_wmma.h's deq16_e4m3 leaves out of every value it produces (its exponent is
 * unbiassed), folded into the weight scale below. Exact as a float. Only the weight takes that
 * path: with both operands on it the products would be 2^-240 down and underflow the f32
 * accumulator, so the activation is dequantised exactly instead. */
#define HALO_FP8_FIX 1.329227995784916e36f

/* Sixteen e4m3 bytes to the exact bf16 fragment, through halo_fp8_wmma.h's decoder (the same
 * values the reference reads). Slower than the exponent trick above; the activation fragment
 * is the one that cannot take it. */
__device__ __forceinline__ v16bf deq16_exact(const uint32_t* __restrict__ w4) {
    union { uint32_t u[8]; v16bf f; } q;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const v2f p0 = halo_fp8::e4m3_pk<false>(w4[d]);
        const v2f p1 = halo_fp8::e4m3_pk<true>(w4[d]);
        q.u[d * 2]     = halo::pk_bf16(p0.x, p0.y);
        q.u[d * 2 + 1] = halo::pk_bf16(p1.x, p1.y);
    }
    return q.f;
}

#define WAVE 32
#define HALO_GEMM_FP8_MAX_M 64

/* One wave owns NT output columns and up to MT 16-row tiles; a lane's eight accumulator
 * slots are eight rows of that column (halo_wmma.h's D mapping). A block is BW waves, SK of
 * them splitting K for each column group (see fp8_launch for BW). NT > 1 amortises the
 * activation dequant (deq16_exact, ~180 ops against the
 * weight fragment's ~10) and its loads over NT weight fragments; per-output accumulation
 * order is unchanged, so the bytes are the NT == 1 kernel's. */
template <int MT, int TEMPORAL, int NT = 1, int BW = 16>
__global__ __launch_bounds__(BW * 32) void halo_gemm_fp8a8_kernel(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        const uint16_t* __restrict__ Bias, __hip_bfloat16* __restrict__ C,
        int M, int K, int N, int a_ld, int sa_ld, int w_ld, int sw_ld, int c_ld, int SK,
        const uint16_t* __restrict__ Adq) {
    HALO_DYN_LDS(float, red);                     // [BW waves][32 lanes][8], one tile folded at a time
    const int lane = threadIdx.x & (WAVE - 1), wave = threadIdx.x / WAVE;
    const int wpb = BW / SK;                           // wave column groups a block
    const int ctile = wave / SK, ks = wave % SK;
    const int slot = lane & 15;
    const int tile0 = (blockIdx.x * wpb + ctile) * NT;
    int n_j[NT], ns_j[NT];
    bool nlive_j[NT];
    const uint16_t* Sp_j[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        n_j[j] = (tile0 + j) * 16 + slot;
        nlive_j[j] = n_j[j] < N;
        ns_j[j] = nlive_j[j] ? n_j[j] : 0;
        Sp_j[j] = Ws + (size_t)(ns_j[j] / 128) * sw_ld;
    }
    const int Kb = K / SK, kbase = ks * Kb;
    const int ngroups = Kb / 128;
    /* The weight is in halo_fp8_frag.h's fragment order, not row-major: (16 row, 64 k) tiles of
     * 32 lanes x 32 bytes, so this column's bytes for a k step are two 8-byte chunks, this
     * lane's and its cross-half partner's, inside one tile. w_ld is unused: the stored plane is
     * exactly N*K bytes and its geometry is K itself. */
    (void)w_ld;
#pragma unroll
    for (int j = 0; j < NT; ++j) Sp_j[j] += kbase / 128;
    const uint8_t* Ap[MT];
    int mrow[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int m = blockIdx.y * (MT * 16) + t * 16 + slot;
        mrow[t] = m < M ? m : M - 1;
        Ap[t] = A + (size_t)mrow[t] * a_ld + kbase;
    }

    v8f acc[MT][NT];
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[t][j] = (v8f)0.f;

    /* Flip adjacent 128-K (2 KiB, 8-channel) pairs on alternating 128-col scale blocks so
     * simultaneous loads spread across all 16 DRAM channels while preserving exact byte parity
     * with fp8_tiled_block and halo_gemm_fp8a8_gated_kernel at SK == 1 (at NT == 2, tile0 is
     * even so ns_j[0] >> 7 == ns_j[1] >> 7). A `split_n` row slice stays byte-exact on 256-row
     * boundaries and within ~1 ULP on odd 128-row slice offsets. */
    const int half128 = (ngroups & 1) == 0 ? (((ns_j[0] >> 7) ^ ks) & 1) : 0;

    for (int g = 0; g < ngroups; ++g) {
        const int gp = g ^ half128;
        const int k0 = gp * 128;
        /* The weight scale is one scalar a column (all eight accumulator slots share it); a dead
         * column folds by zero instead of branching the wave. */
        float wsc_j[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j)
            wsc_j[j] = nlive_j[j] ? __uint_as_float((uint32_t)Sp_j[j][gp] << 16) : 0.f;
        v8f tmp[MT][NT];
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int j = 0; j < NT; ++j) tmp[t][j] = (v8f)0.f;
        /* Fully unrolled, the eight steps' activation loads are hoisted ahead of the first WMMA:
         * eight MT-tile fragment sets, which spills from MT 2 on (MT 4: 203 VGPRs to scratch). */
        constexpr int KU = MT == 1 ? 8 : 2;
#pragma unroll KU
        for (int u = 0; u < 8; ++u) {
            const int kabs = kbase + k0 + u * 16;
            v16bf af[MT];
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (Adq) {
                    /* The launch's activation plane: deq16_exact's outputs, read back in
                     * fragment order (two uint4 = the fragment's eight dwords). */
                    const uint16_t* src = Adq + (size_t)mrow[t] * K + kbase + k0 + u * 16;
                    uint32_t* dst = (uint32_t*)&af[t];
                    *(uint4*)dst = *(const uint4*)src;
                    *(uint4*)(dst + 4) = *(const uint4*)(src + 8);
                } else {
                    const int4v av = *(const int4v*)(Ap[t] + k0 + u * 16);
                    af[t] = deq16_exact((const uint32_t*)&av);
                }
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const uint8_t* ch = W + ((size_t)(ns_j[j] >> 4) * (K >> 6) + (kabs >> 6)) * 1024
                                        + slot * 32 + ((kabs >> 4) & 3) * 8;
                uint32_t wd[4];
                *(uint2*)&wd[0] = *(const uint2*)ch;
                *(uint2*)&wd[2] = *(const uint2*)(ch + 16 * 32);
                const v16bf bf = deq16_e4m3(wd);
#pragma unroll
                for (int t = 0; t < MT; ++t) tmp[t][j] = halo::mma(af[t], bf, tmp[t][j]);
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                /* Accumulator slot e is output row 2e + (lane >> 4) of the tile, not this lane's
                 * fragment row: each slot folds with its own row's activation scale. (libr4d's
                 * transposed formulation makes the slots share one; this one pays eight loads.) */
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    int mr = blockIdx.y * (MT * 16) + t * 16 + 2 * e + (lane >> 4);
                    mr = mr < M ? mr : M - 1;
                    const float sc = Ascale[(size_t)mr * sa_ld + kbase / 128 + gp] * wsc_j[j] * HALO_FP8_FIX;
                    acc[t][j][e] = fmaf(tmp[t][j][e], sc, acc[t][j][e]);
                }
            }
    }

    if (SK > 1) {
        /* Fold the splits in split order, one (row tile, column) at a time to keep the
         * buffer at 16 waves x 32 lanes x 8 floats. */
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                float* mine = red + ((size_t)wave * WAVE + lane) * 8;
#pragma unroll
                for (int e = 0; e < 8; ++e) mine[e] = acc[t][j][e];
                __syncthreads();
                if (ks == 0) {
                    for (int s2 = 1; s2 < SK; ++s2) {
                        const float* o = red + ((size_t)(wave + s2) * WAVE + lane) * 8;
#pragma unroll
                        for (int e = 0; e < 8; ++e) acc[t][j][e] += o[e];
                    }
                }
                __syncthreads();
            }
    }

    if (ks != 0) return;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        if (!nlive_j[j]) continue;
        const int n = n_j[j];
        const float bv = Bias ? (float)*(const __hip_bfloat16*)(Bias + n) : 0.f;
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = blockIdx.y * (MT * 16) + t * 16 + 2 * e + (lane >> 4);
                if (m < M) C[(size_t)m * c_ld + n] = (__hip_bfloat16)(acc[t][j][e] + bv);
            }
    }
}

/* SK law: libr4d's narrow_ksplit (r4d_gemm_fp8a8.hip), because two byte-level contracts read
 * it -- a row slice issued with split_n must accumulate as the whole GEMM does, and the gated
 * row must refuse exactly the grids this law would split. Split only when K >= 512 and the
 * unsplit grid (gx blocks of mw waves over the weight rows) is under 128 waves; the count
 * follows libr4d's slice-width rounding, then caps to this kernel's legal splits (SK | 16 and
 * SK | ngroups, whole 128-groups a split). */
static int fp8_sk(int M, int K, int N) {
    if (K < 512) return 1;
    int mw = 4;
    if (M > 16 && (N % 128) == 0) mw = 8;
    if (M > 32 && N >= 2048 && (N % 256) == 0) mw = 16;
    const int waves0 = ((N + mw * 16 - 1) / (mw * 16)) * mw;
    if (waves0 >= 128) return 1;
    const int want = (128 + waves0 - 1) / waves0;
    int ckw = ((K / want) + 127) / 128 * 128;
    if (ckw < 128) ckw = 128;
    int k2 = (K + ckw - 1) / ckw;
    if (k2 > 64 && (long long)N * M < 8192) k2 = 64;
    if (k2 < 2) return 1;
    const int fk = (K % 256 == 0) ? 256 : 128;
    const int ck = ((K + k2 - 1) / k2 + fk - 1) / fk * fk;
    k2 = (K + ck - 1) / ck;
    if (k2 < 2) return 1;
    const int ngroups = K / 128;
    for (int s : { 16, 8, 4, 2 })
        if (s <= k2 && (ngroups % s) == 0) return s;
    return 1;
}

/* The activation plane: deq16_exact over the whole [M, K) activation, once per launch.
 * In the GEMM kernel every wave re-dequantises the same codes for its column (over a
 * thousand wave-columns at wide N); the plane pays it once. Values are deq16_exact's
 * own, so products through the plane are bit-identical. */
__global__ __launch_bounds__(256) void fp8a8_adq_kernel(const uint8_t* __restrict__ A,
                                                        uint16_t* __restrict__ Adq,
                                                        int M, int K, int a_ld) {
    const int idx = blockIdx.x * (int)blockDim.x + threadIdx.x;
    if (idx >= M * (K / 16)) return;
    const int r = idx / (K / 16), c = (idx % (K / 16)) * 16;
    const int4v av = *(const int4v*)(A + (size_t)r * a_ld + c);
    const v16bf f = deq16_exact((const uint32_t*)&av);
    uint4* dst = (uint4*)(Adq + (size_t)r * K + c);
    const uint4* src = (const uint4*)&f;
    dst[0] = src[0];
    dst[1] = src[1];
}

/* ---- the prefill tile (gemm_fp8a8_tiled past one 64-row band) ------------------------------
 *
 * The narrow kernel above at M = 2048 re-reads the activation once per 16-column tile and keeps
 * no operand on chip; this is halo_gemm_bf16_nt_tiled's block shape over the same arithmetic.
 * Eight waves stage a BM x 64 activation tile and a BN x 64 weight tile through LDS as bf16 --
 * every operand decoded once per block, not once per wave-column -- and each wave computes a
 * (BM/2) x (BN/4) patch, the next K tile loading into registers while the current one is
 * multiplied.
 *
 * Contract: byte-identical to the narrow kernel. Every product sees the same bf16 values
 * (deq16_exact's for the activation, from the plane or decoded while staging; deq16_e4m3's for
 * the weight, decoded per dword exactly as there), each 128-group runs its eight 16-K WMMA
 * steps from zero in K order into `tmp`, and folds into `acc` with fmaf(tmp, (as * ws) * FIX)
 * in group order; the store adds the same +0.f. Only where operands sit changes.
 *
 * The weight is staged from halo_fp8_frag.h's order: a (16 row, 64 k) tile is 1 KiB with byte
 * h*512 + row*32 + t*8 + j holding k = t*16 + h*8 + j, so a 16-byte chunk is two 8-wide k runs
 * of one row. The tiled row constrains N % 128 == 0, so a block's columns share one weight
 * scale per group (n0 is a multiple of BN, which divides 128). */
#define FT_BK 64
#define FT_PITCH (FT_BK + 8)    // halo_gemm_bf16_nt_tiled's pitch: conflict-free fragment reads

/* The kernel's body. OWN: it declares its LDS itself (the plain kernel); otherwise it takes the
 * caller's (the two-body kernel, one set for both bodies), as halo_gemm_mxfp4a8_tiled.hip splits
 * it, where a body taking its LDS by pointer measured slower on full blocks. PART: a block the M
 * edge cuts, which skips the WMMAs (and folds) of its padding fragments past M; their rows are
 * dropped at the store anyway. */
template <int TM, int TN, bool APLANE, bool PART, bool OWN>
__device__ __forceinline__ void fp8_tiled_block(
        const uint8_t* __restrict__ A, const uint16_t* __restrict__ Adq,
        const float* __restrict__ Ascale, const uint8_t* __restrict__ W,
        const uint16_t* __restrict__ Ws, __hip_bfloat16* __restrict__ C,
        int M, int K, int N, int a_ld, int sa_ld, int sw_ld, int c_ld, int m0, int n0,
        unsigned short* __restrict__ sA_in, unsigned short* __restrict__ sW_in,
        float* __restrict__ sS_in) {
    constexpr int BM = 2 * TM * 16, BN = 4 * TN * 16;
    __shared__ __attribute__((aligned(16))) unsigned short sA_own[OWN ? BM * FT_PITCH : 8];
    __shared__ __attribute__((aligned(16))) unsigned short sW_own[OWN ? BN * FT_PITCH : 8];
    __shared__ float sS_own[OWN ? BM : 1];              // the current group's activation scales
    unsigned short* __restrict__ sA = OWN ? sA_own : sA_in;
    unsigned short* __restrict__ sW = OWN ? sW_own : sW_in;
    float* __restrict__ sS = OWN ? sS_own : sS_in;
    /* Activation chunks a thread stages per K tile: 16 bytes of the bf16 plane (8 values), or 16
     * e4m3 codes (16 values, two LDS stores) when there is no plane. */
    constexpr int ACH = APLANE ? 8 : 16;
    constexpr int AL = BM * (FT_BK / ACH) / 256;
    constexpr int WL = BN * FT_BK / 16 / 256;           // 16-byte weight chunks a thread
    static_assert(AL >= 1 && WL >= 1, "a tile is whole chunks for every thread");

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave / 4, wn = wave % 4;
    /* PART: this wave's M fragments holding a row below M, 0..TM and wave-uniform. */
    const int live = PART ? __builtin_amdgcn_readfirstlane(
                                min(TM, max(0, (M + 15) / 16 - (m0 / 16 + wm * TM))))
                          : TM;

    const uint8_t* asrc[AL];
    const uint16_t* psrc[AL];
    unsigned short* adst[AL];
#pragma unroll
    for (int i = 0; i < AL; ++i) {
        constexpr int CPR = FT_BK / ACH;
        const int c = tid + 256 * i, r = c / CPR, e = (c % CPR) * ACH;
        const int gr = m0 + r < M ? m0 + r : M - 1;
        asrc[i] = A + (size_t)gr * a_ld + e;
        psrc[i] = Adq + (size_t)gr * K + e;
        adst[i] = sA + r * FT_PITCH + e;
    }
    const uint8_t* wsrc[WL];
    unsigned short* wdst[WL];
#pragma unroll
    for (int i = 0; i < WL; ++i) {
        const int c = tid + 256 * i, t = c >> 6, o = (c & 63) * 16;
        const int h = o >> 9, row = (o >> 5) & 15, f = (o & 31) >> 3;
        wsrc[i] = W + (size_t)((n0 >> 4) + t) * (size_t)(K >> 6) * 1024 + o;
        wdst[i] = sW + (t * 16 + row) * FT_PITCH + f * 16 + h * 8;
    }
    const int srow = tid < BM ? (m0 + tid < M ? m0 + tid : M - 1) : 0;
    const float* sp = Ascale + (size_t)srow * sa_ld;
    const uint16_t* wsp = Ws + (size_t)(n0 >> 7) * sw_ld;

    const unsigned short* fa = sA + (wm * TM * 16 + (lane & 15)) * FT_PITCH;
    const unsigned short* fw = sW + (wn * TN * 16 + (lane & 15)) * FT_PITCH;

    v8f acc[TM][TN], tmp[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) { acc[i][j] = (v8f)0.f; tmp[i][j] = (v8f)0.f; }

    const int nk = K / FT_BK;
    /* Flip pairs of 128-K (2 KiB) groups keyed on n0 >> 7 so adjacent 128-col blocks spread
     * across both 8-channel halves while preserving exact inner group order and 100% byte parity
     * with halo_gemm_fp8a8_kernel (SK == 1) and L2 weight sharing across M-bands. */
    const int gswz = (nk & 3) == 0 ? (((n0 >> 7) & 1) << 1) : 0;

    halo_u32x4 ra[AL], rw[WL];
    float rs = 0.f;
    auto fetch = [&](int kt) {
        const int ktp = kt ^ gswz;
        const int k = ktp * FT_BK;
#pragma unroll
        for (int i = 0; i < AL; ++i)
            ra[i] = APLANE ? *(const halo_u32x4*)(psrc[i] + k) : *(const halo_u32x4*)(asrc[i] + k);
#pragma unroll
        for (int i = 0; i < WL; ++i) rw[i] = *(const halo_u32x4*)(wsrc[i] + (size_t)(ktp) * 1024);
        if (!(kt & 1) && tid < BM) rs = sp[ktp >> 1];
    };
    fetch(0);

    for (int kt = 0; kt < nk; ++kt) {
        __syncthreads();                                // the previous tile's fragments are read
#pragma unroll
        for (int i = 0; i < AL; ++i) {
            if constexpr (APLANE) {
                *(halo_u32x4*)adst[i] = ra[i];
            } else {
                const v16bf f = deq16_exact((const uint32_t*)&ra[i]);
                const halo_u32x4* q = (const halo_u32x4*)&f;
                *(halo_u32x4*)adst[i] = q[0];
                *(halo_u32x4*)(adst[i] + 8) = q[1];
            }
        }
#pragma unroll
        for (int i = 0; i < WL; ++i) {
            const v16bf f = halo::deq16_e4m3((const uint32_t*)&rw[i]);
            const halo_u32x4* q = (const halo_u32x4*)&f;
            *(halo_u32x4*)wdst[i] = q[0];                // k run t*16 + h*8 .. +8
            *(halo_u32x4*)(wdst[i] + 16) = q[1];         // the same half of fragment t + 1
        }
        if (!(kt & 1) && tid < BM) sS[tid] = rs;
        __syncthreads();
        if (kt + 1 < nk) fetch(kt + 1);
#pragma unroll
        for (int s = 0; s < FT_BK / 16; ++s) {
            v16bf af[TM], bf[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) af[i] = fragP(fa + i * 16 * FT_PITCH + s * 16);
#pragma unroll
            for (int j = 0; j < TN; ++j) bf[j] = fragP(fw + j * 16 * FT_PITCH + s * 16);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (PART && i >= live) break;           // wave-uniform: padding fragments past M
#pragma unroll
                for (int j = 0; j < TN; ++j) tmp[i][j] = halo::mma(af[i], bf[j], tmp[i][j]);
            }
            if constexpr (!PART) {
                __builtin_amdgcn_sched_group_barrier(0x100, TM + TN, 0);    /* DS reads */
                __builtin_amdgcn_sched_group_barrier(0x008, TM * TN, 0);    /* WMMA */
            }
        }
        if (kt & 1) {
            /* The 128-group closed: fold it with the narrow kernel's scale product. */
            const float wsc = __uint_as_float((uint32_t)wsp[(kt ^ gswz) >> 1] << 16);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (PART && i >= live) break;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float sc = sS[(wm * TM + i) * 16 + accRow(lane, e)] * wsc * HALO_FP8_FIX;
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        acc[i][j][e] = fmaf(tmp[i][j][e], sc, acc[i][j][e]);
                        tmp[i][j][e] = 0.f;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + (wn * TN + j) * 16 + (lane & 15);
            const int mb = m0 + (wm * TM + i) * 16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = mb + accRow(lane, e);
                if (m < M) C[(size_t)m * c_ld + n] = (__hip_bfloat16)(acc[i][j][e] + 0.f);
            }
        }
}

/* halo_gemm_bf16_nt_tiled's block order: groups of 8 activation bands, M fastest, so the bands
 * of one column group run together and share its weight tile through the cache. */
__device__ __forceinline__ void fp8_tiled_origin(int BM, int BN, int* m0, int* n0) {
    constexpr unsigned kGroupM = 8;
    const unsigned per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned first = lin / per * kGroupM, rr = lin % per;
    const unsigned gm = min(gridDim.y - first, kGroupM);
    *m0 = (int)(first + rr % gm) * BM;
    *n0 = (int)(rr / gm) * BN;
}

/* The plain kernel: every block the unguarded body, over the body's own LDS. */
template <int TM, int TN, bool APLANE>
__global__ __launch_bounds__(256) void halo_gemm_fp8a8_tiled_kernel(
        const uint8_t* __restrict__ A, const uint16_t* __restrict__ Adq,
        const float* __restrict__ Ascale, const uint8_t* __restrict__ W,
        const uint16_t* __restrict__ Ws, __hip_bfloat16* __restrict__ C,
        int M, int K, int N, int a_ld, int sa_ld, int sw_ld, int c_ld) {
    constexpr int BM = 2 * TM * 16, BN = 4 * TN * 16;
    int m0, n0;
    fp8_tiled_origin(BM, BN, &m0, &n0);
    fp8_tiled_block<TM, TN, APLANE, false, true>(A, Adq, Ascale, W, Ws, C, M, K, N, a_ld, sa_ld,
                                                 sw_ld, c_ld, m0, n0, nullptr, nullptr, nullptr);
}

/* The two-body kernel, for a thin last row of blocks: a block of that row takes the guarded body,
 * every other block the unguarded one, uniform over the block, over one set of LDS arrays. A
 * guard in the plain kernel would slow every full block. */
template <int TM, int TN, bool APLANE>
__global__ __launch_bounds__(256) void halo_gemm_fp8a8_tiled_part_kernel(
        const uint8_t* __restrict__ A, const uint16_t* __restrict__ Adq,
        const float* __restrict__ Ascale, const uint8_t* __restrict__ W,
        const uint16_t* __restrict__ Ws, __hip_bfloat16* __restrict__ C,
        int M, int K, int N, int a_ld, int sa_ld, int sw_ld, int c_ld) {
    constexpr int BM = 2 * TM * 16, BN = 4 * TN * 16;
    __shared__ __attribute__((aligned(16))) unsigned short sA[BM * FT_PITCH];
    __shared__ __attribute__((aligned(16))) unsigned short sW[BN * FT_PITCH];
    __shared__ float sS[BM];
    int m0, n0;
    fp8_tiled_origin(BM, BN, &m0, &n0);
    if (m0 + BM > M)
        fp8_tiled_block<TM, TN, APLANE, true, false>(A, Adq, Ascale, W, Ws, C, M, K, N, a_ld,
                                                     sa_ld, sw_ld, c_ld, m0, n0, sA, sW, sS);
    else
        fp8_tiled_block<TM, TN, APLANE, false, false>(A, Adq, Ascale, W, Ws, C, M, K, N, a_ld,
                                                      sa_ld, sw_ld, c_ld, m0, n0, sA, sW, sS);
}

/* Tile choice, halo_gemm_bf16_nt_tiled's rule: the 128 x 128 tile once its grid reaches 32
 * blocks, the 64 x 64 tile below. A partial last band of rows (M % BM) would otherwise run every
 * WMMA of its padding fragments: at M 129 the second band is 127 rows of padding, and the GEMM
 * is matrix-bound there, so it cost as much as a full band. */
static int fp8_tiled_launch(const uint8_t* A, const uint16_t* Adq, const float* As,
                            const uint8_t* W, const uint16_t* Ws, __hip_bfloat16* C, int M,
                            int K, int N, int a_ld, int sa_ld, int sw_ld, int c_ld,
                            hipStream_t stream) {
    const long long g128 = (long long)(N / 128) * ((M + 127) / 128);
    const bool big = g128 >= 32;
    const int bm = big ? 128 : 64, bn = big ? 128 : 64;
    const dim3 grid((unsigned)(N / bn), (unsigned)((M + bm - 1) / bm));
    /* A row of blocks the M edge cuts takes the two-body kernel. Measured on gfx1151 at 34816 x
     * 5120: M 129 2219 -> 1527 us, 258 3263 -> 2519, 65 1189 -> 1007; whole bands unchanged. */
    const bool part = M % bm != 0;
#define FT_LAUNCH(TM, TN, P) do { if (part) \
        hipLaunchKernelGGL((halo_gemm_fp8a8_tiled_part_kernel<TM, TN, P>), grid, \
        dim3(256), 0, stream, A, Adq, As, W, Ws, C, M, K, N, a_ld, sa_ld, sw_ld, c_ld); else \
        hipLaunchKernelGGL((halo_gemm_fp8a8_tiled_kernel<TM, TN, P>), grid, \
        dim3(256), 0, stream, A, Adq, As, W, Ws, C, M, K, N, a_ld, sa_ld, sw_ld, c_ld); } while (0)
    if (big) { if (Adq) FT_LAUNCH(4, 2, true); else FT_LAUNCH(4, 2, false); }
    else     { if (Adq) FT_LAUNCH(2, 1, true); else FT_LAUNCH(2, 1, false); }
#undef FT_LAUNCH
    return hipGetLastError() == hipSuccess ? 0 : -5;
}

template <int MT, int TEMPORAL, int NT = 1, int BW = 16>
static int fp8_launch_bw(const uint8_t* A, const float* As, const uint8_t* W, const uint16_t* Ws,
                      const uint16_t* Bias, __hip_bfloat16* C, int M, int K, int N,
                      int a_ld, int sa_ld, int w_ld, int sw_ld, int c_ld, int SK,
                      hipStream_t stream, const uint16_t* Adq = nullptr) {
    if (SK < 1 || (16 % SK) != 0) SK = 1;
    const int wpb = BW / SK;
    const int mtiles = (M + MT * 16 - 1) / (MT * 16);
    const int nblocks = (N / 16 + wpb * NT - 1) / (wpb * NT);
    const size_t smem = SK > 1 ? (size_t)BW * WAVE * 8 * sizeof(float) : 0;
    hipLaunchKernelGGL((halo_gemm_fp8a8_kernel<MT, TEMPORAL, NT, BW>), dim3(nblocks, mtiles), dim3(BW * 32),
                       smem, stream, A, As, W, Ws, Bias, C, M, K, N, a_ld, sa_ld, w_ld, sw_ld,
                       c_ld, SK, Adq);
    return hipGetLastError() == hipSuccess ? 0 : -5;
}

/* The block's wave count. Sixteen waves a block leave a small weight a handful of blocks (four at
 * N 2048, K 4096, SK 1: 64 waves on 40 CUs), so at one row tile (MT 1) the block narrows until
 * the grid has kFp8MinBlocks of them; the split, hence every output's accumulation order, does not
 * change. Measured on gfx1151 at M 1: 2048 x 4096 60.3 -> 55.3 us, 1024 x 5120 41.7 -> 38.3,
 * 1024 x 2048 22.0 -> 20.0, 2048 x 512 14.7 -> 12.9; shapes already at 16 blocks keep 16 waves
 * (8192 x 2048 is 99 us at 16 waves, 113 at 8). Taller tiles keep 16: the narrower block spilled
 * more there and lost up to 25% (1024 x 5120 at M 64). */
enum { kFp8MinBlocks = 16 };
template <int MT, int TEMPORAL, int NT = 1>
static int fp8_launch(const uint8_t* A, const float* As, const uint8_t* W, const uint16_t* Ws,
                      const uint16_t* Bias, __hip_bfloat16* C, int M, int K, int N,
                      int a_ld, int sa_ld, int w_ld, int sw_ld, int c_ld, int SK,
                      hipStream_t stream, const uint16_t* Adq = nullptr) {
    if (SK < 1 || (16 % SK) != 0) SK = 1;
    const long long mtiles = (M + MT * 16 - 1) / (MT * 16);
    int bw = 16;
    while (MT == 1 && bw > 4 && bw / 2 >= SK &&
           ((N / 16 + (bw / SK) * NT - 1) / ((bw / SK) * NT)) * mtiles < kFp8MinBlocks)
        bw /= 2;
#define FBW(V) return fp8_launch_bw<MT, TEMPORAL, NT, V>(A, As, W, Ws, Bias, C, M, K, N, a_ld, \
                                                          sa_ld, w_ld, sw_ld, c_ld, SK, stream, Adq)
    switch (bw) { case 4: FBW(4); case 8: FBW(8); default: FBW(16); }
#undef FBW
}

static int fp8_gemm(long a, long ascale, long wq, long ws, long bias, long c, int M, int K, int N,
                    int a_ld, int sa_ld, int w_ld, int sw_ld, int c_ld, int sk_want,
                    hipStream_t stream, long adq = 0) {
    if (M < 1 || K < 128 || (K % 128) || N < 16 || (N % 16)) return -1;
    auto A = (const uint8_t*)a; auto As = (const float*)ascale;
    auto W = (const uint8_t*)wq; auto Ws = (const uint16_t*)ws;
    auto B = (const uint16_t*)bias; auto C = (__hip_bfloat16*)c;
    if (c_ld <= 0) c_ld = N;
    if (a_ld <= 0) a_ld = K;
    if (sa_ld <= 0) sa_ld = K / 128;
    if (w_ld <= 0) w_ld = K;
    if (sw_ld <= 0) sw_ld = K / 128;
    const uint16_t* Adq = nullptr;
    if (adq) {
        Adq = (const uint16_t*)(uintptr_t)adq;
        const int total = M * (K / 16);
        hipLaunchKernelGGL((fp8a8_adq_kernel), dim3((total + 255) / 256), 256, 0, stream, 
            A, (uint16_t*)Adq, M, K, a_ld);
        if (hipGetLastError() != hipSuccess) return -1;
    }
    const int MT = M <= 16 ? 1 : M <= 32 ? 2 : M <= 48 ? 3 : 4;
    const int sk = sk_want > 0 ? sk_want
                               : fp8_sk(M, K, N);
    /* Two columns a wave where the accumulator count allows it (MT <= 2): the activation
     * dequant and its loads are paid once for two weight fragments. Past MT 2 the
     * MT*NT accumulators spill, so the tall bands keep one column. */
    switch (MT) {
      case 1: return fp8_launch<1, 1, 2>(A, As, W, Ws, B, C, M, K, N, a_ld, sa_ld, w_ld, sw_ld, c_ld, sk, stream, Adq);
      case 2: return fp8_launch<2, 1, 2>(A, As, W, Ws, B, C, M, K, N, a_ld, sa_ld, w_ld, sw_ld, c_ld, sk, stream, Adq);
      case 3: return fp8_launch<3, 1>(A, As, W, Ws, B, C, M, K, N, a_ld, sa_ld, w_ld, sw_ld, c_ld, sk, stream, Adq);
      default: return fp8_launch<4, 1>(A, As, W, Ws, B, C, M, K, N, a_ld, sa_ld, w_ld, sw_ld, c_ld, sk, stream, Adq);
    }
}

/* The LDS-tiled kernel over [M, N) with an optional activation plane `adq` (decoded here), the
 * output at pitch c_ld. Byte-identical to the narrow kernel at SK 1 (the tiled kernel's contract),
 * so a caller may take it wherever the narrow kernel would run unsplit. */
static int fp8_tiled_body(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                          int a_ld, int sa_ld, int sw_ld, int c_ld, hipStream_t stream, long adq) {
    if (K < 128 || (K % 128) || (N % 128)) return -1;
    if (a_ld <= 0) a_ld = K;
    if (sa_ld <= 0) sa_ld = K / 128;
    if (sw_ld <= 0) sw_ld = K / 128;
    const uint16_t* Adq = nullptr;
    if (adq) {
        Adq = (const uint16_t*)(uintptr_t)adq;
        const long long total = (long long)M * (K / 16);
        hipLaunchKernelGGL((fp8a8_adq_kernel), dim3((unsigned)((total + 255) / 256)), 256, 0, stream,
            (const uint8_t*)a, (uint16_t*)Adq, M, K, a_ld);
        if (hipGetLastError() != hipSuccess) return -1;
    }
    return fp8_tiled_launch((const uint8_t*)a, Adq, (const float*)ascale, (const uint8_t*)wq,
                            (const uint16_t*)ws, (__hip_bfloat16*)c, M, K, N, a_ld, sa_ld, sw_ld,
                            c_ld, stream);
}

/* Past HALO_FP8_TILED_MIN_M rows the narrow rows run the tiled kernel: the narrow kernel gives a
 * wave one column and re-reads and re-decodes the weight for every MT*16 rows, so its time grows
 * with M (4.9 ms at M 64, N 34816, K 5120, against 0.9 ms at M 1), while the tile decodes each
 * weight fragment once for its 64 or 128 rows. Only where the split law gives SK 1 (the bytes
 * agree there) and the weight is the plain frag64 plane. Measured crossover: below 17 rows the
 * narrow kernel is faster (0.91 against 1.12 ms at N 34816), from 17 the tile (1.12 against 1.72). */
#define HALO_FP8_TILED_MIN_M 16
static int fp8_tiled_min_m(void) { return HALO_FP8_TILED_MIN_M; }
static bool fp8_takes_tiled(int M, int K, int N, int w_ld, int sk_want) {
    if (M <= fp8_tiled_min_m() || (N % 128) || (K % 128) || (w_ld > 0 && w_ld != K)) return false;
    return (sk_want > 0 ? sk_want : fp8_sk(M, K, N)) == 1;
}

/* The narrow row's launch with the split it must take (law_sk: a `split_n` slice folds as the
 * whole GEMM does); halo_gemm_fp8a8_nt_m16 below is libr4d's raw signature over it. */
static int fp8_nt_m16(long a, long ascale, long wq, long ws, long c,
                      int M, int K, int N, int a_ld, int sa_ld, int w_ld, int sw_ld,
                      long scratch, long scratch_bytes, long stream, int sk_want) {
    if (M > HALO_GEMM_FP8_MAX_M) return -2;
    /* The scratch carries the activation plane when the caller sized it (the row's
     * scratch hook asks for exactly that); split-K itself is in-block. */
    const long adq = (scratch && scratch_bytes >= (long)M * K * 2) ? scratch : 0;
    if (fp8_takes_tiled(M, K, N, w_ld, sk_want))
        return fp8_tiled_body(a, ascale, wq, ws, c, M, K, N, a_ld, sa_ld, sw_ld, N,
                              (hipStream_t)stream, adq);
    return fp8_gemm(a, ascale, wq, ws, 0, c, M, K, N, a_ld, sa_ld, w_ld, sw_ld, N, sk_want,
                    (hipStream_t)stream, adq);
}

int halo_gemm_fp8a8_nt_m16(long a, long ascale, long wq, long ws, long c,
                           int M, int K, int N, int a_ld, int sa_ld, int w_ld, int sw_ld,
                           long scratch, long scratch_bytes, long stream) {
    return fp8_nt_m16(a, ascale, wq, ws, c, M, K, N, a_ld, sa_ld, w_ld, sw_ld, scratch,
                      scratch_bytes, stream, 0);
}

/* The split a call with `split_n` must take: the law run on the whole width, so a row slice
 * of a linear takes the whole GEMM's K split (byte-exact on `i8a8` and on 256-row-aligned
 * `fp8a8` slices; within ~1 ULP on odd 128-row `fp8a8` slice offsets due to `half128`). */
static int law_sk(const RadArgs* a, long long M, long long K, long long N) {
    const long long law_n = halo_geti_or(a, "split_n", N);
    if (law_n <= N) return 0;
    return fp8_sk((int)M, (int)K, (int)law_n);
}

long halo_gemm_fp8a8_nt_m16_scratch(int M, int K, int N) {
    (void)M; (void)K; (void)N;
    return 0;
}

int halo_gemm_fp8a8_nt_m16_max_m(void) { return HALO_GEMM_FP8_MAX_M; }

static int g_fp8_pin_mw = 0;
void halo_gemm_fp8a8_pin_mw(int mw) { g_fp8_pin_mw = mw; }

/* The token-tile pin (halo.h): only instantiated counts are accepted, anything else
 * clears the override. The gated kernel's MT is its token-tile count, so the pin
 * selects it where it covers M; the ungated narrow kernel has no such parameter and
 * its bytes cannot depend on it. */
static int g_fp8_pin_nt = 0;
extern "C" void halo_gemm_fp8a8_pin_nt(int nt) {
    g_fp8_pin_nt = (nt == 1 || nt == 2 || nt == 3 || nt == 4) ? nt : 0;
}

int halo_gemm_fp8a8_bias_nt_m16(long a, long ascale, long wq, long ws, long bias, long c,
                                int M, int K, int N, int a_ld, int sa_ld, int w_ld, int sw_ld,
                                int c_ld, long stream) {
    if (M > HALO_GEMM_FP8_MAX_M) return -2;
    return fp8_gemm(a, ascale, wq, ws, bias, c, M, K, N, a_ld, sa_ld, w_ld, sw_ld, c_ld, 1,
                    (hipStream_t)stream);
}

/* The tiled row's launch with the op's scratch (the activation plane when it fits);
 * halo_gemm_fp8a8_tiled below is libr4d's raw signature over it, with none. */
static int fp8_tiled(long a, long ascale, long wq, long ws, long c,
                     int M, int K, int N, int a_ld, int sa_ld, int w_ld, int sw_ld,
                     long stream, long scratch, long scratch_bytes) {
    /* The prefill band: the same wave-per-column kernel with four row tiles a wave and the
     * M-tile grid covering any M. Its tile differs from libr4d's (a 128x128 LDS tile); what the
     * row promises -- the math and the store -- is the narrow kernel's. */
    const long adq = (scratch && scratch_bytes >= (long)M * K * 2) ? scratch : 0;
    if ((M <= HALO_GEMM_FP8_MAX_M && !fp8_takes_tiled(M, K, N, w_ld, 1)) || (N % 128))
        return fp8_gemm(a, ascale, wq, ws, 0, c, M, K, N, a_ld, sa_ld, w_ld, sw_ld, N, 1,
                        (hipStream_t)stream, adq);
    /* Past one 64-row band, the LDS-tiled kernel: the same bytes (see its contract). */
    (void)w_ld;
    return fp8_tiled_body(a, ascale, wq, ws, c, M, K, N, a_ld, sa_ld, sw_ld, N,
                          (hipStream_t)stream, adq);
}

int halo_gemm_fp8a8_tiled(long a, long ascale, long wq, long ws, long c,
                          int M, int K, int N, int a_ld, int sa_ld, int w_ld, int sw_ld,
                          long stream) {
    return fp8_tiled(a, ascale, wq, ws, c, M, K, N, a_ld, sa_ld, w_ld, sw_ld, stream, 0, 0);
}

int halo_gemm_fp8a8_block(void) { return 128; }

/* ---- the int8 twins (gemm_i8a8_nt_m16, gemm_i8a8_tiled) --------------------------------------
 *
 * The same wave-per-column kernel at i8 codes: the activation plain row-major (quant_act_i8g's
 * output), the weight in the fp8 family's fragment order, the iu8 WMMA accumulating in int32
 * per 128-wide group. The
 * weight scale is tile-major ([N/16][K/128][16], halo_fp8_layout.cpp's i8 hooks), so a lane's
 * scale is one bf16 at its column; the activation scale is per (row, group) and folds per
 * accumulator slot, exactly as in the fp8 kernel above.
 *
 * SB is the scale group along K: 128, or 256 for IQ8R (gemm_iq8r_nt_m16), where both scales are
 * per 256 of K ([N/16][K/256][16] and [M][K/256]) and the int32 sums run over two 128-K units
 * before their one fold, as libr4d's SB 256 tile folds once a 256-byte staged tile. */
typedef int v4i_ __attribute__((ext_vector_type(4)));
typedef int v8i_ __attribute__((ext_vector_type(8)));

/* The body of halo_gemm_i8a8_kernel; its lanes return early, so the chained form (CH r4dchain:
 * gemm_i8a8_nt_m16 and gemm_iq8r_nt_m16 at `chain`) brackets the call instead (halo_chain.h). */
template <int MT, int BW, int SB>
__device__ __forceinline__ void halo_gemm_i8a8_body(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C,
        int M, int K, int N, int a_ld, int sa_ld, int c_ld, int SK, int ROT) {
    HALO_DYN_LDS(float, red);
    const int lane = threadIdx.x & (WAVE - 1), wave = threadIdx.x / WAVE;
    const int wpb = BW / SK;
    const int ctile = wave / SK, ks = wave % SK;
    const int slot = lane & 15;
    const int n = (blockIdx.x * wpb + ctile) * 16 + slot;
    const bool nlive = n < N;
    const int ns = nlive ? n : 0;

    constexpr int UG = SB / 128;                       // 128-K units a scale group
    const int Kb = K / SK, kbase = ks * Kb;
    const int ngroups = Kb / 128, nkb = K / SB;
    const float wsc0 = nlive ? 1.0f : 0.0f;
    /* Each 128-K chunk is 2,048 B (8 LPDDR5X channels) and adjacent column tiles sit 16*K B apart
     * (a 4 KiB multiple when K % 256 == 0). Flipping adjacent 128-K pairs via half spreads waves
     * across all 16 channels without modulo/branches, keeps activation L2 locality tight, and
     * stays invariant across even-tile split_n slices. At SB=256 (UG=2), the flip stays inside
     * one exact int32 scale group and is 100% bit-identical (even when ROT==0); at SB=128 (UG=1),
     * ROT==0 preserves unrotated ascending-K bytes when the caller pins split_k==1. */
    const int half = (UG > 1 || (ROT && (ngroups & 1) == 0)) ? (((ns >> 4) ^ ks) & 1) : 0;

    const uint8_t* Ap[MT];
    int mrow[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int m = blockIdx.y * (MT * 16) + t * 16 + slot;
        mrow[t] = m < M ? m : M - 1;
        Ap[t] = A + (size_t)mrow[t] * a_ld + kbase;
    }

    v8f acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = (v8f)0.f;

    if constexpr (MT == 1) {
    /* At one row tile (decode) a group's loads -- its weight chunk, the activation's 128 codes and
     * the scales its fold reads -- are issued a group ahead, into the registers the group after it
     * frees. A wave walks K one group at a time, and at narrow N (1280-2560 columns, a few hundred
     * waves on the card) each group's DRAM round trip would otherwise sit between two groups'
     * WMMAs. Same products, same order. Wider tiles keep the in-place loads below: the ring's
     * registers would cost them occupancy. */
    struct Grp { uint4 lo2[4], hi2[4], av[8]; float wsc, asc[8]; };
    auto load = [&](Grp& q, int g) {
        const int gp = g ^ half;
        const int k0 = gp * 128, gabs = (kbase / 128 + gp) / UG;
        q.wsc = wsc0 * __uint_as_float(
            (uint32_t)Ws[((size_t)(ns >> 4) * nkb + gabs) * 16 + slot] << 16);
#pragma unroll
        for (int c2 = 0; c2 < 2; ++c2) {
            const int kabs = kbase + k0 + c2 * 64;
            const uint8_t* ch = W + ((size_t)(ns >> 4) * (K >> 6) + (kabs >> 6)) * 1024 + slot * 32;
            q.lo2[2 * c2] = *(const uint4*)ch;
            q.lo2[2 * c2 + 1] = *(const uint4*)(ch + 16);
            q.hi2[2 * c2] = *(const uint4*)(ch + 16 * 32);
            q.hi2[2 * c2 + 1] = *(const uint4*)(ch + 16 * 32 + 16);
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) q.av[u] = *(const uint4*)(Ap[0] + k0 + u * 16);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            int mr = blockIdx.y * 16 + 2 * e + (lane >> 4);
            mr = mr < M ? mr : M - 1;
            q.asc[e] = Ascale[(size_t)mr * sa_ld + gabs];
        }
    };
    Grp cur, nxt;
    load(cur, 0);
    v8i_ tmp = (v8i_)0;
    for (int g = 0; g < ngroups; ++g) {
        /* Unconditional (the last group reloads itself), so the waitcnt pass can count them. */
        load(nxt, g + 1 < ngroups ? g + 1 : g);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint4 l = cur.lo2[u >> 1], h = cur.hi2[u >> 1];
            v4i_ bf, af;
            bf[0] = (int)((u & 1) ? l.z : l.x); bf[1] = (int)((u & 1) ? l.w : l.y);
            bf[2] = (int)((u & 1) ? h.z : h.x); bf[3] = (int)((u & 1) ? h.w : h.y);
            af[0] = (int)cur.av[u].x; af[1] = (int)cur.av[u].y;
            af[2] = (int)cur.av[u].z; af[3] = (int)cur.av[u].w;
            tmp = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, bf, tmp, false);
        }
        if (UG == 1 || (g % UG) == UG - 1) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sc = cur.asc[e] * cur.wsc;
                acc[0][e] = fmaf((float)tmp[e], sc, acc[0][e]);
            }
            tmp = (v8i_)0;
        }
        cur = nxt;
    }
    } else {
    v8i_ tmp[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) tmp[t] = (v8i_)0;
    for (int g = 0; g < ngroups; ++g) {
        const int gp = g ^ half;
        const int k0 = gp * 128;
        const int gabs = (kbase / 128 + gp) / UG;
        /* A lane's fragments of one 64-wide chunk are two contiguous 32-byte runs (low and high
         * halves, 512 bytes apart): four 16-byte loads serve the chunk's four k steps. */
        uint4 lo2[4], hi2[4];
#pragma unroll
        for (int c2 = 0; c2 < 2; ++c2) {
            const int kabs = kbase + k0 + c2 * 64;
            const uint8_t* ch = W + ((size_t)(ns >> 4) * (K >> 6) + (kabs >> 6)) * 1024 + slot * 32;
            lo2[2 * c2] = *(const uint4*)ch;
            lo2[2 * c2 + 1] = *(const uint4*)(ch + 16);
            hi2[2 * c2] = *(const uint4*)(ch + 16 * 32);
            hi2[2 * c2 + 1] = *(const uint4*)(ch + 16 * 32 + 16);
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            v4i_ bf;
            {
                const uint4 l = lo2[u >> 1], h = hi2[u >> 1];
                bf[0] = (int)((u & 1) ? l.z : l.x); bf[1] = (int)((u & 1) ? l.w : l.y);
                bf[2] = (int)((u & 1) ? h.z : h.x); bf[3] = (int)((u & 1) ? h.w : h.y);
            }
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                /* The activation is quant_act_i8g's: plain row-major codes, so the fragment
                 * is the row's sixteen consecutive bytes. (The shuffled plane belongs to
                 * quant_act_i8 and the skinny int8 GEMMs, not to this family.) */
                const uint4 av4 = *(const uint4*)(Ap[t] + k0 + u * 16);
                v4i_ af;
                af[0] = (int)av4.x; af[1] = (int)av4.y; af[2] = (int)av4.z; af[3] = (int)av4.w;
                tmp[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, bf, tmp[t], false);
            }
        }
        if (UG > 1 && (g % UG) != UG - 1) continue;
        const float wsc = wsc0 * __uint_as_float(
            (uint32_t)Ws[((size_t)(ns >> 4) * nkb + gabs) * 16 + slot] << 16);
#pragma unroll
        for (int t = 0; t < MT; ++t) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                int mr = blockIdx.y * (MT * 16) + t * 16 + 2 * e + (lane >> 4);
                mr = mr < M ? mr : M - 1;
                const float sc = Ascale[(size_t)mr * sa_ld + gabs] * wsc;
                acc[t][e] = fmaf((float)tmp[t][e], sc, acc[t][e]);
            }
            tmp[t] = (v8i_)0;
        }
    }

    }

    if (SK > 1) {
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            float* mine = red + ((size_t)wave * WAVE + lane) * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) mine[e] = acc[t][e];
            __syncthreads();
            if (ks == 0) {
                for (int s2 = 1; s2 < SK; ++s2) {
                    const float* o = red + ((size_t)(wave + s2) * WAVE + lane) * 8;
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[t][e] += o[e];
                }
            }
            __syncthreads();
        }
    }

    if (!nlive || ks != 0) return;
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = blockIdx.y * (MT * 16) + t * 16 + 2 * e + (lane >> 4);
            if (m < M) C[(size_t)m * c_ld + n] = (__hip_bfloat16)acc[t][e];
        }
}

template <int MT, int BW = 16, int SB = 128, class CH = HaloUnchained>
__global__ __launch_bounds__(BW * 32) void halo_gemm_i8a8_kernel(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C,
        int M, int K, int N, int a_ld, int sa_ld, int c_ld, int SK, int ROT) {
    if constexpr (CH::on) halo_chain_wait();
    halo_gemm_i8a8_body<MT, BW, SB>(A, Ascale, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, SK, ROT);
    if constexpr (CH::on) halo_chain_done();
}

/* ---- the int8 GEMV (gemm_i8a8_nt_m16 / gemm_iq8r_nt_m16 at M <= I8V_MAX_M) -------------------
 *
 * At a few rows the WMMA tile above wastes half of what a wave holds: the B fragment's two halves
 * of the wave carry the same sixteen bytes, and the activation fragment is fifteen copies of one
 * row. Here every lane loads its own bytes. A wave owns one 16-column tile over a K range (its
 * split): lane (c = lane & 15, p = lane >> 4) reads, from each 64-K chunk of the fragment-order
 * weight, the 16 bytes of column c's low run at 16 p and the 16 of its high run at 16 p -- k
 * 32 p .. 32 p + 31 of the chunk, so one load instruction covers 512 contiguous bytes -- and dots
 * them with sudot4 against the activation's same 32 bytes, which the block stages in LDS once.
 * The two halves' int32 partials meet at the end of each scale group (one xor-16 shuffle), so a
 * group's sum is the exact int32 the WMMA kernel's iu8 product gives, and it folds with the same
 * fmaf((float)sum, as * ws, acc), the splits summed in split order through LDS. A wave walks its
 * split's groups starting at group (tile mod groups) and wrapping (ROT): tiles sit K x 16 bytes
 * apart, a multiple of the DRAM channel interleave at Flash-Next's K, so waves walking in lockstep
 * from the same offset load a few channels at a time (M 1, 2560 x 2560: 38.5 -> 31.0 us with the
 * rotation). The fold order is therefore a rotation of the WMMA kernel's: the product within f32
 * rounding (unrotated, ROT 0, the bytes were checked equal to halo_gemm_i8a8_body's at one split
 * count). The weight is issued I8V_D groups ahead of the dot, a ring of 16 VGPRs a group (the
 * tile's prefetch ring is 73).
 *
 * Measured on gfx1151 (halo_selftest --perfi8, weights streamed from DRAM, back to back), M 4,
 * the WMMA tile -> this: 2560 x 6144 95.9 -> 75.4 us, 1280 x 2560 20.1 -> 17.1, 2560 x 640 12.8
 * -> 9.9, 512 x 2560 12.1 -> 8.9, 10240 x 2560 135 -> 124, 2560 x 2560 38.5 -> 31.0; M 1 and 8
 * ahead at every shape too, M 16 level (the tile keeps it). A deeper ring (3, 4 groups) and more
 * waves (finer splits) both measured slower.
 *
 * K is bounded by what the block stages, not by a constant: the activation's M x K bytes (plus
 * the split partials) in I8V_MAX_LDS, its loads in 16 waves (i8v_launch). Unsplit, every M fits
 * to K 8192; past it the fewer rows a launch has the longer K may be (K 17408: M 1-3). */
#define I8V_MAX_M 8
#define I8V_MAX_LDS 65536     /* a workgroup's LDS on gfx11 */
#define I8V_PIN_OLD_K 8192    /* pin 1's K cap: the GEMV's bound before the LDS rule */
#define I8V_D 2               /* groups the weight is issued ahead */
#define I8V_WAVES 320         /* the split law's target: tiles x splits */
#define I8V_BLOCK_WAVES 4     /* a block's waves before the staging rule widens it */

__device__ __forceinline__ int i8v_dot4(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

template <int MR, int D, int SB>
__device__ __forceinline__ void halo_gemm_i8v_body(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C,
        int M, int K, int N, int a_ld, int sa_ld, int c_ld, int SK, int TPB, int ROT) {
    HALO_DYN_LDS(uint4, lds4);
    uint8_t* xs = (uint8_t*)lds4;                                  // [M][K] activation codes
    float* red = (float*)(xs + (size_t)M * K);                     // [waves][16][MR] split partials
    const int lane = threadIdx.x & (WAVE - 1), wave = threadIdx.x / WAVE;
    const int c = lane & 15, p = lane >> 4;
    const int tile = blockIdx.x * TPB + wave / SK, ks = wave % SK;
    const bool live = tile < N / 16;
    const int ts = live ? tile : 0;
    constexpr int UG = SB / 128;
    const int Kb = K / SK, kbase = ks * Kb, ng = Kb / 128, nkb = K / SB;

    struct Slot { uint4 w[4]; float wsc, as[MR]; };
    const uint8_t* wt = W + (size_t)ts * (K >> 6) * 1024 + c * 32 + p * 16;
    const uint16_t* wst = Ws + (size_t)ts * nkb * 16 + c;
    const int rot = ROT ? (ts % (ng / UG)) * UG : 0;
    /* At SB=256 (UG=2), rotating in 256-column steps shifts by 4,096 B (an exact multiple of the
     * 16-channel x 256 B interleave), leaving every wave hammering the same 8 channels at once.
     * Flipping the two 128-wide halves of each 256-column scale group on odd (tile ^ split) waves
     * spreads loads across all 16 channels while keeping the exact bit-identical int32 group sum
     * and fmaf fold order (even when ROT == 0). */
    const int half = UG > 1 ? ((ts ^ ks) & 1) : 0;
    auto gmap = [&](int g) {
        const int r = g + rot < ng ? g + rot : g + rot - ng;
        return r ^ half;
    };
    auto load = [&](Slot& s, int g) {
        const int k0 = kbase + gmap(g) * 128, gabs = k0 / SB;
        const uint8_t* ch = wt + (size_t)(k0 >> 6) * 1024;
        s.w[0] = halo_ldg((const uint4*)ch);
        s.w[1] = halo_ldg((const uint4*)(ch + 512));
        s.w[2] = halo_ldg((const uint4*)(ch + 1024));
        s.w[3] = halo_ldg((const uint4*)(ch + 1536));
        s.wsc = __uint_as_float((uint32_t)halo_ldg(wst + (size_t)gabs * 16) << 16);
#pragma unroll
        for (int m = 0; m < MR; ++m) s.as[m] = halo_ldg(Ascale + (size_t)(m < M ? m : M - 1) * sa_ld + gabs);
    };
    /* The block's activation rows (M x K bytes) are read into registers first and stored to LDS
     * after the weight's first groups are issued: loads retire in order, so a staging load issued
     * behind the weight would wait for it. The barrier fences LDS only, for the same reason.
     * Every thread issues STG loads (indices clamped; the launcher sizes the block so they cover
     * M x K). */
    constexpr int STG = MR > 4 ? 16 : 8;
    const int total = M * (K / 16), per_row = K / 16;
    uint4 stg[STG];
#pragma unroll
    for (int j = 0; j < STG; ++j) {
        int i = threadIdx.x + j * blockDim.x;
        i = i < total ? i : total - 1;
        const int m = i / per_row, q = i - m * per_row;
        stg[j] = halo_ldg((const uint4*)(A + (size_t)m * a_ld + q * 16));
    }
    Slot r[D];
#pragma unroll
    for (int d = 0; d < D; ++d) load(r[d], d < ng ? d : ng - 1);
#pragma unroll
    for (int j = 0; j < STG; ++j) {
        int i = threadIdx.x + j * blockDim.x;
        i = i < total ? i : total - 1;
        lds4[i] = stg[j];
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

    float acc[MR];
    int part[MR];
#pragma unroll
    for (int m = 0; m < MR; ++m) { acc[m] = 0.f; part[m] = 0; }
    for (int g0 = 0; g0 < ng; g0 += D) {
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const int g = g0 + d;
            if (g < ng) {
                const int k0 = kbase + gmap(g) * 128;
#pragma unroll
                for (int m = 0; m < MR; ++m) {
                    const uint8_t* xr = xs + (size_t)(m < M ? m : M - 1) * K + k0 + p * 32;
#pragma unroll
                    for (int c2 = 0; c2 < 2; ++c2) {
                        const uint4 a0 = *(const uint4*)(xr + c2 * 64);
                        const uint4 a1 = *(const uint4*)(xr + c2 * 64 + 16);
                        const uint4 lo = r[d].w[2 * c2], hi = r[d].w[2 * c2 + 1];
                        int t = part[m];
                        t = i8v_dot4((int)lo.x, (int)a0.x, t);
                        t = i8v_dot4((int)lo.y, (int)a0.y, t);
                        t = i8v_dot4((int)hi.x, (int)a0.z, t);
                        t = i8v_dot4((int)hi.y, (int)a0.w, t);
                        t = i8v_dot4((int)lo.z, (int)a1.x, t);
                        t = i8v_dot4((int)lo.w, (int)a1.y, t);
                        t = i8v_dot4((int)hi.z, (int)a1.z, t);
                        t = i8v_dot4((int)hi.w, (int)a1.w, t);
                        part[m] = t;
                    }
                }
                if (UG == 1 || (g & (UG - 1)) == UG - 1) {
#pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        const int sum = part[m] + __shfl_xor(part[m], 16, 32);
                        acc[m] = fmaf((float)sum, r[d].as[m] * r[d].wsc, acc[m]);
                        part[m] = 0;
                    }
                }
            }
            /* Unconditional (the tail reloads the last group), so the waitcnt pass can count. */
            load(r[d], g + D < ng ? g + D : ng - 1);
        }
    }

    if (SK > 1) {
        if (p == 0) {
#pragma unroll
            for (int m = 0; m < MR; ++m) red[((size_t)wave * 16 + c) * MR + m] = acc[m];
        }
        __syncthreads();
        if (ks == 0) {
            for (int s2 = 1; s2 < SK; ++s2) {
#pragma unroll
                for (int m = 0; m < MR; ++m) acc[m] += red[((size_t)(wave + s2) * 16 + c) * MR + m];
            }
        }
    }
    if (!live || ks != 0 || p != 0) return;
    const int n = tile * 16 + c;
#pragma unroll
    for (int m = 0; m < MR; ++m)
        if (m < M) C[(size_t)m * c_ld + n] = (__hip_bfloat16)acc[m];
}

template <int MR, int D, int SB, class CH>
__global__ __launch_bounds__(512) void halo_gemm_i8v_kernel(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C,
        int M, int K, int N, int a_ld, int sa_ld, int c_ld, int SK, int TPB, int ROT) {
    if constexpr (CH::on) halo_chain_wait();
    halo_gemm_i8v_body<MR, D, SB>(A, Ascale, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, SK, TPB, ROT);
    if constexpr (CH::on) halo_chain_done();
}

/* Whether the GEMV may serve a launch: a few rows, 16-byte rows. Whether the activation can be
 * staged (LDS, waves) is i8v_launch's to say: it returns -1 and the tile serves. */
static bool i8v_takes(int M, int K, int a_ld, const void* A) {
    (void)K;
    return M <= I8V_MAX_M && (a_ld % 16) == 0 && ((uintptr_t)A % 16) == 0;
}

template <int SB>
static int i8v_launch(const uint8_t* A, const float* As, const uint8_t* W, const uint16_t* Ws,
                      __hip_bfloat16* C, int M, int K, int N, int a_ld, int sa_ld, int c_ld,
                      int SK, hipStream_t stream, bool chain, int rotf = 1) {
    if (SK < 1 || SK > 16 || (K / SB) % SK) return -1;
    const int MR = M <= 4 ? M : 8, stg = MR > 4 ? 16 : 8;
    /* At least I8V_BLOCK_WAVES waves, and enough that the staging loads cover M x K; a block
     * past 16 waves, or an activation and partials past the LDS, is the tile's. */
    const int need = (M * (K / 16) + WAVE * stg - 1) / (WAVE * stg);
    const int want = need > I8V_BLOCK_WAVES ? need : I8V_BLOCK_WAVES;
    const int tpb = (want + SK - 1) / SK, waves = tpb * SK;
    if (waves > 16) return -1;
    const int nblocks = (N / 16 + tpb - 1) / tpb;
    const size_t smem = (size_t)M * K + (SK > 1 ? (size_t)waves * 16 * MR * 4 : 0);
    if (smem > I8V_MAX_LDS) return -1;
#define I8VG(MR_, CH_) hipLaunchKernelGGL((halo_gemm_i8v_kernel<MR_, I8V_D, SB, CH_>), dim3(nblocks), \
                                          dim3(waves * 32), smem, stream, A, As, W, Ws, C, M, K, N,   \
                                          a_ld, sa_ld, c_ld, SK, tpb, rotf)
#define I8VM(CH_) do { switch (MR) { case 1: I8VG(1, CH_); break; case 2: I8VG(2, CH_); break;  \
                                     case 3: I8VG(3, CH_); break; case 4: I8VG(4, CH_); break;  \
                                     default: I8VG(8, CH_); break; } } while (0)
    if (chain) I8VM(r4dchain); else I8VM(HaloUnchained);
#undef I8VM
#undef I8VG
    return hipGetLastError() == hipSuccess ? 0 : -5;
}

/* The GEMV's split when the caller does not pin one: the fewest splits (whole scale groups each)
 * that give the card I8V_WAVES waves, at most 16 a tile. */
static int i8v_sk(int K, int N, int sb) {
    const int tiles = N / 16, nu = K / sb;
    const int want = I8V_WAVES;
    int best = 1;
    if (tiles >= 256) return 1;   /* fills the card unsplit; an unsplit call keeps the prefill tile's bytes */
    for (int s = 1; s <= 16 && 2 * s <= nu; ++s) {
        if (nu % s) continue;
        best = s;
        if ((long)tiles * s >= want) break;
    }
    return best;
}

template <int MT, int SB = 128>
static int i8_launch(const uint8_t* A, const float* As, const uint8_t* W, const uint16_t* Ws,
                     __hip_bfloat16* C, int M, int K, int N, int a_ld, int sa_ld, int c_ld,
                     int SK, hipStream_t stream, bool chain = false, int rotf = 1) {
    if (SK < 1 || (16 % SK) != 0) SK = 1;
    const int mtiles = (M + MT * 16 - 1) / (MT * 16);
    /* The fp8 kernel's block rule (fp8_launch): narrow the block on a small grid. */
    int bw = 16;
    while (MT == 1 && bw > 4 && bw / 2 >= SK &&
           ((N / 16 + bw / SK - 1) / (bw / SK)) * mtiles < kFp8MinBlocks)
        bw /= 2;
    const int wpb = bw / SK;
    const int nblocks = (N / 16 + wpb - 1) / wpb;
    const size_t smem = SK > 1 ? (size_t)bw * WAVE * 8 * sizeof(float) : 0;
#define I8BWC(V, CH_) hipLaunchKernelGGL((halo_gemm_i8a8_kernel<MT, V, SB, CH_>), dim3(nblocks, mtiles), \
                                   dim3(V * 32), smem, stream, A, As, W, Ws, C, M, K, N, a_ld, sa_ld, \
                                   c_ld, SK, rotf)
#define I8BW(V) do { if (chain) I8BWC(V, r4dchain); else I8BWC(V, HaloUnchained); } while (0)
    switch (bw) { case 4: I8BW(4); break; case 8: I8BW(8); break; default: I8BW(16); break; }
#undef I8BW
#undef I8BWC
    return hipGetLastError() == hipSuccess ? 0 : -5;
}

static int i8_gemm(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                   int a_ld, int sa_ld, int c_ld, int sk_want, hipStream_t stream, int sb = 128,
                   bool chain = false) {
    if (sb != 128 && sb != 256) return -1;
    if (M < 1 || K < sb || (K % sb) || N < 16 || (N % 16)) return -1;
    auto A = (const uint8_t*)a; auto As = (const float*)ascale;
    auto W = (const uint8_t*)wq; auto Ws = (const uint16_t*)ws;
    auto C = (__hip_bfloat16*)c;
    if (c_ld <= 0) c_ld = N;
    if (a_ld <= 0) a_ld = K;
    if (sa_ld <= 0) sa_ld = K / sb;
    const int MT = M <= 16 ? 1 : M <= 32 ? 2 : M <= 48 ? 3 : 4;
    /* At a few rows the GEMV (its own split law unless the caller pins one; a pinned split
     * capped as the tile's below, so a split_n slice still sums as the whole GEMM does). */
    if (MT == 1 && i8v_takes(M, K, a_ld, A)) {
        int sv = sk_want > 0 ? sk_want : i8v_sk(K, N, sb);
        if (sk_want > 0) {
            if (16 % sv) sv = 1;
            while (sv > 1 && (K / sb) % sv) sv /= 2;
        }
        /* Rotate K at SK == 1 too unless the caller explicitly pinned split_k == 1 (e.g. i8_tiled
         * expecting unrotated prefill-tile bytes). */
        const int rotf = sk_want == 1 ? 0 : 1;
        const int rc = sb == 256
            ? i8v_launch<256>(A, As, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, sv, stream, chain, rotf)
            : i8v_launch<128>(A, As, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, sv, stream, chain, rotf);
        if (rc != -1) return rc;
    }
    int sk = sk_want > 0 ? sk_want
                         : fp8_sk(M, K, N);
    /* One row tile at K up to 4096 takes four waves a column tile, each a quarter of K, whenever
     * the groups divide: with the kernel's one-group prefetch a wave's K walk is latency-bound,
     * and shorter walks over more waves stream faster. Measured on gfx1151 with the weight
     * streamed from DRAM (K 2560, four rows): N 16384 291 -> 214 us, 12288 191 -> 160, 1280
     * 27.6 -> 21.4 (the occupancy rule's two), 512 at its rule's four. Two ways measured slower
     * at wide N; K 6144 (48 groups, N 2560) is fastest unsplit. */
    if (sk_want <= 0 && MT == 1 && sk < 4 && K <= 4096 && (K / sb) % 4 == 0) sk = 4;
    /* Whole scale groups a split: at SB 256 a split the 128-unit law allows may halve a group.
     * The same cap on the law's count for a split_n slice, so the slice still agrees. */
    while (sk > 1 && (K / sb) % sk) sk /= 2;
    const int rotf = sk_want == 1 ? 0 : 1;
#define I8MT(SB_)                                                                              \
    switch (MT) {                                                                              \
      case 1: return i8_launch<1, SB_>(A, As, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, sk, stream,  \
                                       chain, rotf);                                           \
      case 2: return i8_launch<2, SB_>(A, As, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, sk, stream,  \
                                       chain, rotf);                                           \
      case 3: return i8_launch<3, SB_>(A, As, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, sk, stream,  \
                                       chain, rotf);                                           \
      default: return i8_launch<4, SB_>(A, As, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, sk, stream, \
                                        chain, rotf);                                          \
    }
    if (sb == 256) I8MT(256)
    I8MT(128)
#undef I8MT
}

/* The narrow int8 launch with the split it must take; halo_gemm_i8a8_nt_m16 below is libr4d's
 * raw signature over it (its weight pitches and scratch are not read: the plane's geometry is K,
 * the split in-block). */
static int i8_nt_m16(long a, long ascale, long wq, long ws, long c,
                     int M, int K, int N, int a_ld, int sa_ld, long stream, int sk_want,
                     int sb = 128, bool chain = false) {
    if (M > HALO_GEMM_FP8_MAX_M) return -2;
    return i8_gemm(a, ascale, wq, ws, c, M, K, N, a_ld, sa_ld, N, sk_want, (hipStream_t)stream,
                   sb, chain);
}

int halo_gemm_i8a8_nt_m16(long a, long ascale, long wq, long ws, long c,
                          int M, int K, int N, int a_ld, int sa_ld, int w_ld, int sw_ld,
                          long scratch, long scratch_bytes, long stream) {
    (void)w_ld; (void)sw_ld; (void)scratch; (void)scratch_bytes;
    return i8_nt_m16(a, ascale, wq, ws, c, M, K, N, a_ld, sa_ld, stream, 0);
}

/* ---- the int8 prefill tile (gemm_i8a8_tiled past one 64-row band) ---------------------------
 *
 * The fp8 prefill tile's block shape at i8 codes: both operands stage through LDS as bytes (no
 * decode), each wave a (BM/2) x (BN/4) patch of iu8 WMMAs. A 128-group's product is an exact
 * int32 sum whatever the order of its steps, and the groups fold in ascending order with the
 * narrow kernel's fmaf((float)tmp, as * ws), so the bytes are the narrow kernel's. The weight
 * scale is per column ([N/16][K/128][16], one bf16 a lane), the activation scale per row from
 * LDS. */
#define IT_PITCH 80             // bytes a staged row: 64 + 16, so every row starts 16-aligned

/* The body; OWN and PART as in fp8_tiled_block (padding fragments' WMMAs and folds skipped). SB
 * the scale group along K, 128 or IQ8R's 256 (gemm_iq8r_tiled): a fold every SB / 64 staged
 * tiles, both scales at K / SB columns. */
template <int TM, int TN, bool PART, bool OWN, int SB = 128>
__device__ __forceinline__ void i8_tiled_block(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C, int M, int K, int N, int a_ld, int sa_ld, int c_ld,
        int m0, int n0, uint8_t* __restrict__ sA_in, uint8_t* __restrict__ sW_in,
        float* __restrict__ sS_in) {
    constexpr int BM = 2 * TM * 16, BN = 4 * TN * 16;
    __shared__ __attribute__((aligned(16))) uint8_t sA_own[OWN ? BM * IT_PITCH : 16];
    __shared__ __attribute__((aligned(16))) uint8_t sW_own[OWN ? BN * IT_PITCH : 16];
    __shared__ float sS_own[OWN ? BM : 1];
    uint8_t* __restrict__ sA = OWN ? sA_own : sA_in;
    uint8_t* __restrict__ sW = OWN ? sW_own : sW_in;
    float* __restrict__ sS = OWN ? sS_own : sS_in;
    constexpr int AL = BM * (FT_BK / 16) / 256, WL = BN * FT_BK / 16 / 256;
    static_assert(AL >= 1 && WL >= 1, "a tile is whole chunks for every thread");

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave / 4, wn = wave % 4;
    const int live = PART ? __builtin_amdgcn_readfirstlane(
                                min(TM, max(0, (M + 15) / 16 - (m0 / 16 + wm * TM))))
                          : TM;

    const uint8_t* asrc[AL];
    uint8_t* adst[AL];
#pragma unroll
    for (int i = 0; i < AL; ++i) {
        const int c = tid + 256 * i, r = c >> 2, e = (c & 3) * 16;
        const int gr = m0 + r < M ? m0 + r : M - 1;
        asrc[i] = A + (size_t)gr * a_ld + e;
        adst[i] = sA + r * IT_PITCH + e;
    }
    const uint8_t* wsrc[WL];
    uint8_t* wdst[WL];
#pragma unroll
    for (int i = 0; i < WL; ++i) {
        const int c = tid + 256 * i, t = c >> 6, o = (c & 63) * 16;
        const int h = o >> 9, row = (o >> 5) & 15, f = (o & 31) >> 3;
        wsrc[i] = W + (size_t)((n0 >> 4) + t) * (size_t)(K >> 6) * 1024 + o;
        wdst[i] = sW + (t * 16 + row) * IT_PITCH + f * 16 + h * 8;
    }
    const int srow = tid < BM ? (m0 + tid < M ? m0 + tid : M - 1) : 0;
    const float* sp = Ascale + (size_t)srow * sa_ld;
    constexpr int TPG = SB / FT_BK;                     // staged tiles a scale group
    /* Within each scale group (TPG = 2 at SB=128, 4 at SB=256), tmp accumulates in exact int32,
     * so permuting the 64-K (1 KiB = 4 DRAM channels) sub-tiles by a workgroup-uniform XOR keyed
     * on the column block n0 is bit-identical and preserves L2 weight sharing across M-bands,
     * while spreading lockstep 4 KiB-aliased weight fetches across all 16 (SB=256) or 8 (SB=128)
     * LPDDR5X channels whenever K % 256 == 0. */
    constexpr int BN_SHIFT = (BN == 128) ? 7 : 6;
    static_assert((1 << BN_SHIFT) == BN, "BN must be 64 or 128");
    static_assert((TPG & (TPG - 1)) == 0, "TPG must be a power of two");
    const int swz = (n0 >> BN_SHIFT) & (TPG - 1);
    const int nkb = K / SB;
    const uint16_t* wsp[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int n = n0 + (wn * TN + j) * 16 + (lane & 15);
        wsp[j] = Ws + (size_t)(n >> 4) * nkb * 16 + (n & 15);
    }

    const uint8_t* fa = sA + (wm * TM * 16 + (lane & 15)) * IT_PITCH;
    const uint8_t* fw = sW + (wn * TN * 16 + (lane & 15)) * IT_PITCH;

    v8f acc[TM][TN];
    v8i_ tmp[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) { acc[i][j] = (v8f)0.f; tmp[i][j] = (v8i_)0; }

    halo_u32x4 ra[AL], rw[WL];
    float rs = 0.f;
    auto fetch = [&](int kt) {
        const int ktp = kt ^ swz;
#pragma unroll
        for (int i = 0; i < AL; ++i) ra[i] = *(const halo_u32x4*)(asrc[i] + ktp * FT_BK);
#pragma unroll
        for (int i = 0; i < WL; ++i) rw[i] = *(const halo_u32x4*)(wsrc[i] + (size_t)ktp * 1024);
        if ((kt % TPG) == 0 && tid < BM) rs = sp[kt / TPG];
    };
    fetch(0);

    const int nk = K / FT_BK;
    for (int kt = 0; kt < nk; ++kt) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < AL; ++i) *(halo_u32x4*)adst[i] = ra[i];
#pragma unroll
        for (int i = 0; i < WL; ++i) {
            *(uint2*)wdst[i] = make_uint2(rw[i][0], rw[i][1]);          // k run t*16 + h*8
            *(uint2*)(wdst[i] + 16) = make_uint2(rw[i][2], rw[i][3]);   // fragment t + 1's
        }
        if ((kt % TPG) == 0 && tid < BM) sS[tid] = rs;
        __syncthreads();
        if (kt + 1 < nk) fetch(kt + 1);
#pragma unroll
        for (int s = 0; s < FT_BK / 16; ++s) {
            v4i_ af[TM], bf[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) af[i] = *(const v4i_*)(fa + i * 16 * IT_PITCH + s * 16);
#pragma unroll
            for (int j = 0; j < TN; ++j) bf[j] = *(const v4i_*)(fw + j * 16 * IT_PITCH + s * 16);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (PART && i >= live) break;           // wave-uniform: padding fragments past M
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    tmp[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af[i], true, bf[j],
                                                                           tmp[i][j], false);
            }
            if constexpr (!PART) {
                __builtin_amdgcn_sched_group_barrier(0x100, TM + TN, 0);    /* DS reads */
                __builtin_amdgcn_sched_group_barrier(0x008, TM * TN, 0);    /* WMMA */
            }
        }
        if ((kt % TPG) == TPG - 1) {
            const int g = kt / TPG;
            float wsc[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j) wsc[j] = __uint_as_float((uint32_t)wsp[j][g * 16] << 16);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (PART && i >= live) break;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float as = sS[(wm * TM + i) * 16 + accRow(lane, e)];
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        acc[i][j][e] = fmaf((float)tmp[i][j][e], as * wsc[j], acc[i][j][e]);
                        tmp[i][j][e] = 0;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + (wn * TN + j) * 16 + (lane & 15);
            const int mb = m0 + (wm * TM + i) * 16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = mb + accRow(lane, e);
                if (m < M) C[(size_t)m * c_ld + n] = (__hip_bfloat16)acc[i][j][e];
            }
        }
}

/* PART: the two-body form for a partial last band of rows, as halo_gemm_fp8a8_tiled_part_kernel;
 * otherwise the plain kernel over the body's own LDS. */
template <int TM, int TN, bool PART, int SB = 128>
__global__ __launch_bounds__(256) void halo_gemm_i8a8_tiled_kernel(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C, int M, int K, int N, int a_ld, int sa_ld, int c_ld) {
    constexpr int BM = 2 * TM * 16, BN = 4 * TN * 16;
    int m0, n0;
    fp8_tiled_origin(BM, BN, &m0, &n0);
    if constexpr (!PART) {
        i8_tiled_block<TM, TN, false, true, SB>(A, Ascale, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld,
                                                m0, n0, nullptr, nullptr, nullptr);
    } else {
        __shared__ __attribute__((aligned(16))) uint8_t sA[BM * IT_PITCH];
        __shared__ __attribute__((aligned(16))) uint8_t sW[BN * IT_PITCH];
        __shared__ float sS[BM];
        if (m0 + BM > M)
            i8_tiled_block<TM, TN, true, false, SB>(A, Ascale, W, Ws, C, M, K, N, a_ld, sa_ld,
                                                    c_ld, m0, n0, sA, sW, sS);
        else
            i8_tiled_block<TM, TN, false, false, SB>(A, Ascale, W, Ws, C, M, K, N, a_ld, sa_ld,
                                                     c_ld, m0, n0, sA, sW, sS);
    }
}

/* `sb`: the scale group along K, 128 or IQ8R's 256 (gemm_iq8r_tiled). */
static int i8_tiled(long a, long ascale, long wq, long ws, long c, int M, int K, int N, int a_ld,
                    int sa_ld, long stream, int sb) {
    if (sb != 128 && sb != 256) return -1;
    if (M <= HALO_GEMM_FP8_MAX_M || (N % 128) || K < sb || (K % sb))
        return i8_gemm(a, ascale, wq, ws, c, M, K, N, a_ld, sa_ld, N, 1, (hipStream_t)stream, sb);
    /* Past one 64-row band, the LDS-tiled kernel: the same bytes (see its contract). */
    if (a_ld <= 0) a_ld = K;
    if (sa_ld <= 0) sa_ld = K / sb;
    const long long g128 = (long long)(N / 128) * ((M + 127) / 128);
    const bool big = g128 >= 32;
    const int bt = big ? 128 : 64;
    const dim3 grid((unsigned)(N / bt), (unsigned)((M + bt - 1) / bt));
    auto A = (const uint8_t*)a; auto As = (const float*)ascale;
    auto W = (const uint8_t*)wq; auto Ws = (const uint16_t*)ws;
    auto C = (__hip_bfloat16*)c;
    hipStream_t st = (hipStream_t)stream;
    const bool part = M % bt != 0;
#define IT_GO(TM, TN, P, SB) hipLaunchKernelGGL((halo_gemm_i8a8_tiled_kernel<TM, TN, P, SB>), \
        grid, dim3(256), 0, st, A, As, W, Ws, C, M, K, N, a_ld, sa_ld, N)
    if (sb == 256) {
        if (big) { if (part) IT_GO(4, 2, true, 256); else IT_GO(4, 2, false, 256); }
        else     { if (part) IT_GO(2, 1, true, 256); else IT_GO(2, 1, false, 256); }
    } else {
        if (big) { if (part) IT_GO(4, 2, true, 128); else IT_GO(4, 2, false, 128); }
        else     { if (part) IT_GO(2, 1, true, 128); else IT_GO(2, 1, false, 128); }
    }
#undef IT_GO
    return hipGetLastError() == hipSuccess ? 0 : -5;
}

int halo_gemm_i8a8_tiled(long a, long ascale, long wq, long ws, long c,
                         int M, int K, int N, int a_ld, int sa_ld, int w_ld, int sw_ld,
                         long stream) {
    (void)w_ld; (void)sw_ld;
    return i8_tiled(a, ascale, wq, ws, c, M, K, N, a_ld, sa_ld, stream, 128);
}

/* ---- the gated narrow row (gemm_fp8a8_gated_nt_m16) ----------------------------------------
 *
 * The narrow GEMM with gated_quant_fp8's epilogue folded in, byte-identical to the pair: the
 * accumulators round to bf16 first (as the GEMM's store does), silu(gate) * up is taken over
 * those rounded values and rounded again (as the quantiser's pass does), and the group's amax
 * closes over the block's eight column tiles in LDS. One K loop serves both halves -- the
 * activation fragment is shared, the weight fragment read twice -- so the accumulation order
 * per element is the ungated kernel's own. No split-K: the shim refuses the grids the split
 * law would split, as libr4d's entry point does. */
template <int MT, bool SAME_HALF>
__global__ __launch_bounds__(512) void halo_gemm_fp8a8_gated_kernel(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        uint8_t* __restrict__ Q, float* __restrict__ Qs, uint16_t* __restrict__ Y,
        int M, int K, int N, int a_ld, int sa_ld, int sw_ld, int q_ld, int s_ld, int y_ld) {
    HALO_DYN_LDS(float, red);                     // [16 waves][32 lanes][8] products, a tile at a time
    const int lane = threadIdx.x & (WAVE - 1), wave = threadIdx.x / WAVE;
    const int slot = lane & 15;
    const int nout = N / 2;
    const int n = (int)blockIdx.x * 256 + wave * 16 + slot;
    const bool nlive = n < nout;
    const int ns = nlive ? n : 0;

    const int ngroups = K / 128;
    const uint16_t* Sg = Ws + (size_t)(ns / 128) * sw_ld;
    const uint16_t* Su = Ws + (size_t)((ns + nout) / 128) * sw_ld;
    const uint8_t* Ap[MT];
    int mrow[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int m = blockIdx.y * (MT * 16) + t * 16 + slot;
        mrow[t] = m < M ? m : M - 1;
        Ap[t] = A + (size_t)mrow[t] * a_ld;
    }

    v8f accg[MT], accu[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) accg[t] = accu[t] = (v8f)0.f;

    /* Match halo_gemm_fp8a8_kernel / fp8_tiled_block's 128-K pair flip (K % 256 == 0 guarantees
     * ngroups is even). SAME_HALF == true ((nout & 128) == 0) keeps the exact shared activation
     * load with zero extra registers; SAME_HALF == false handles odd-128 nout byte-identically. */
    const int halfg = (ns >> 7) & 1;

    for (int g = 0; g < ngroups; ++g) {
        const int gpg = g ^ halfg;
        const int gpu = SAME_HALF ? gpg : (gpg ^ 1);
        const int k0g = gpg * 128;
        const int k0u = SAME_HALF ? k0g : (gpu * 128);
        const float wsg = nlive ? __uint_as_float((uint32_t)Sg[gpg] << 16) : 0.f;
        const float wsu = nlive ? __uint_as_float((uint32_t)Su[gpu] << 16) : 0.f;
        v8f tmpg[MT], tmpu[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) tmpg[t] = tmpu[t] = (v8f)0.f;
        /* As in the ungated kernel: a full unroll hoists every step's loads and spills from MT 3. */
        constexpr int KU = (SAME_HALF && MT <= 2) ? 8 : 2;
#pragma unroll KU
        for (int u = 0; u < 8; ++u) {
            const int kabsg = k0g + u * 16;
            const size_t wbaseg = ((size_t)(kabsg >> 6)) * 1024 + slot * 32 + ((kabsg >> 4) & 3) * 8;
            uint32_t wd[4];
            const uint8_t* chg = W + ((size_t)(ns >> 4) * (K >> 6)) * 1024 + wbaseg;
            *(uint2*)&wd[0] = *(const uint2*)chg;
            *(uint2*)&wd[2] = *(const uint2*)(chg + 16 * 32);
            const v16bf bfg = deq16_e4m3(wd);
            const size_t wbaseu = SAME_HALF
                ? wbaseg
                : (((size_t)((k0u + u * 16) >> 6)) * 1024 + slot * 32 + (((k0u + u * 16) >> 4) & 3) * 8);
            const uint8_t* chu = W + ((size_t)((ns + nout) >> 4) * (K >> 6)) * 1024 + wbaseu;
            *(uint2*)&wd[0] = *(const uint2*)chu;
            *(uint2*)&wd[2] = *(const uint2*)(chu + 16 * 32);
            const v16bf bfu = deq16_e4m3(wd);
            v16bf af[MT];
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const int4v av = *(const int4v*)(Ap[t] + k0g + u * 16);
                af[t] = deq16_exact((const uint32_t*)&av);
            }
            if constexpr (SAME_HALF) {
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    tmpg[t] = halo::mma(af[t], bfg, tmpg[t]);
                    tmpu[t] = halo::mma(af[t], bfu, tmpu[t]);
                }
            } else {
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    tmpg[t] = halo::mma(af[t], bfg, tmpg[t]);
                    const int4v avu = *(const int4v*)(Ap[t] + k0u + u * 16);
                    const v16bf afu = deq16_exact((const uint32_t*)&avu);
                    tmpu[t] = halo::mma(afu, bfu, tmpu[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                int mr = blockIdx.y * (MT * 16) + t * 16 + 2 * e + (lane >> 4);
                mr = mr < M ? mr : M - 1;
                const float asg = Ascale[(size_t)mr * sa_ld + gpg];
                const float asu = SAME_HALF ? asg : Ascale[(size_t)mr * sa_ld + gpu];
                accg[t][e] = fmaf(tmpg[t][e], asg * wsg * HALO_FP8_FIX, accg[t][e]);
                accu[t][e] = fmaf(tmpu[t][e], asu * wsu * HALO_FP8_FIX, accu[t][e]);
            }
    }

    /* No early return here: the epilogue's __syncthreads needs every wave, live or not. */
    const int gkb = s_ld;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        /* The quantiser over the bf16-rounded product, per (row, 128 columns). */
        float v[8];
        uint16_t h[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float gv = (float)(__hip_bfloat16)accg[t][e];
            const float uv = (float)(__hip_bfloat16)accu[t][e];
            const uint16_t hb = f32_to_bf16(gv / (1.0f + expf(-gv)) * uv);
            h[e] = hb;
            v[e] = bf16_to_f32(hb);
        }
        float* mine = red + ((size_t)wave * WAVE + lane) * 8;
#pragma unroll
        for (int e = 0; e < 8; ++e) mine[e] = v[e];
        __syncthreads();
        const int gw = (wave / 8) * 8;                 // the eight column tiles of this group
        const int half = lane >> 4;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float amax = 0.f;
#pragma unroll
            for (int w2 = 0; w2 < 8; ++w2)
#pragma unroll
                for (int s2 = 0; s2 < 16; ++s2)
                    amax = fmaxf(amax, fabsf(red[((size_t)(gw + w2) * WAVE + s2 + 16 * half) * 8 + e]));
            const float sc = amax > 0.0f ? amax * (1.0f / 448.0f) : 1.0f;
            const int m = blockIdx.y * (MT * 16) + t * 16 + 2 * e + half;
            if (nlive && m < M) {
                if (slot == 0)
                    Qs[(size_t)m * gkb + (int)blockIdx.x * 2 + wave / 8] = sc;
                Q[(size_t)m * q_ld + n] = (uint8_t)halo_fp8::f32_to_e4m3(
                    fminf(fmaxf(v[e] * (1.0f / sc), -448.0f), 448.0f));
                if (Y) Y[(size_t)m * y_ld + n] = h[e];
            }
        }
        __syncthreads();
    }
}

// ============================================================== the plugin ABI entry points

extern "C" int halo_rad_gemm_fp8a8_m16(const RadArgs* a, RadStream s) {
    Fp8Ops g;
    int rc = fp8_ops(a, &g, 1);
    if (rc != RAD_OK) return rc;
    if (g.M > HALO_GEMM_FP8_MAX_M) return HALO_NO(RAD_E_SHAPE);
    if ((g.K % 128) || (g.N % 16)) return HALO_NO(RAD_E_SHAPE);
    rc = fp8_nt_m16(halo_addr(g.a), halo_addr(g.ascale), halo_addr(g.b), halo_addr(g.bscale),
                    halo_addr(g.y), (int)g.M, (int)g.K, (int)g.N, (int)g.a_ld, (int)g.sa_ld,
                    (int)g.w_ld, (int)g.sw_ld, (long)(uintptr_t)a->scratch, a->scratch_bytes,
                    (long)(uintptr_t)s, law_sk(a, g.M, g.K, g.N));
    return rc ? HALO_NO(RAD_E_DEVICE) : RAD_OK;
}

extern "C" int64_t halo_rad_gemm_fp8a8_m16_scratch(const RadArgs* a) {
    /* Declare-time sizing runs with no tensors (core/build/rad_builder.cpp), so the
     * geometry comes from the parameters, as libr4d's hook does. Split-K is in-block
     * (the helper's 0); the bytes asked for are the activation plane's, M*K bf16. */
    const long long M = halo_geti_or(a, "M", 0), N = halo_geti_or(a, "N", 0),
                    K = halo_geti_or(a, "K", 0);
    if (M < 1 || N < 1 || K < 1) return 0;
    if (M > HALO_GEMM_FP8_MAX_M) return 0;
    return halo_gemm_fp8a8_nt_m16_scratch((int)M, (int)K, (int)N) + M * K * 2;
}

/* The tiled row's scratch: the activation plane, while it fits 256 MiB. Past that (a long
 * prefill band at a wide K) the prefill kernel decodes while staging and the program does not
 * reserve the plane. */
extern "C" int64_t halo_rad_gemm_fp8a8_tiled_scratch(const RadArgs* a) {
    const long long M = halo_geti_or(a, "M", 0), K = halo_geti_or(a, "K", 0);
    if (M < 1 || K < 1) return 0;
    const long long b = M * K * 2;   /* the activation plane */
    return b <= (256ll << 20) ? b : 0;
}

extern "C" int halo_rad_gemm_fp8a8_tiled(const RadArgs* a, RadStream s) {
    Fp8Ops g;
    int rc = fp8_ops(a, &g, 1);
    if (rc != RAD_OK) return rc;
    if ((g.K % 128) || (g.N % 16)) return HALO_NO(RAD_E_SHAPE);
    rc = fp8_tiled(halo_addr(g.a), halo_addr(g.ascale), halo_addr(g.b), halo_addr(g.bscale),
                   halo_addr(g.y), (int)g.M, (int)g.K, (int)g.N, (int)g.a_ld, (int)g.sa_ld,
                   (int)g.w_ld, (int)g.sw_ld, (long)(uintptr_t)s, (long)(uintptr_t)a->scratch,
                   a->scratch_bytes);
    return rc ? HALO_NO(RAD_E_DEVICE) : RAD_OK;
}

extern "C" int halo_rad_gemm_fp8a8_bias_m16(const RadArgs* a, RadStream s) {
    /* gemm_nt_q_bias's operands: fp8_ops's five with the bias at 4 and C at 5 (oGemmNtQBias),
     * and C at its own pitch. Read directly, as libr4d's shim does. */
    const RadTensor *ta = halo_opt(a, 0), *ts = halo_opt(a, 1), *tw = halo_opt(a, 2),
                    *tws = halo_opt(a, 3), *tb = halo_opt(a, 4), *ty = halo_opt(a, 5);
    if (!ta || !ts || !tw || !tws || !tb || !ty) return HALO_NO(RAD_E_INVAL);
    if (ty->rank < 2) return HALO_NO(RAD_E_SHAPE);
    const long long M = ty->shape[0];
    if (M < 1 || M > HALO_GEMM_FP8_MAX_M || halo_numel(ty) % M) return HALO_NO(RAD_E_SHAPE);
    const long long N = halo_numel(ty) / M, K = tw->shape[1];
    if (tw->rank != 2 || tw->shape[0] != N) return HALO_NO(RAD_E_SHAPE);
    if ((K % 128) || (N % 16)) return HALO_NO(RAD_E_SHAPE);
    const long long yp = halo_row_pitch(ty);
    if (yp < N) return HALO_NO(RAD_E_STRIDE);
    const int rc = halo_gemm_fp8a8_bias_nt_m16(
        halo_addr(ta), halo_addr(ts), halo_addr(tw), halo_addr(tws), halo_addr(tb), halo_addr(ty),
        (int)M, (int)K, (int)N, (int)halo_row_pitch(ta), (int)halo_row_pitch(ts),
        (int)halo_row_pitch(tw), (int)halo_row_pitch(tws), (int)yp, (long)(uintptr_t)s);
    return rc ? HALO_NO(RAD_E_DEVICE) : RAD_OK;
}

extern "C" int halo_rad_gemm_i8a8_m16(const RadArgs* a, RadStream s) {
    Fp8Ops g;
    int rc = fp8_ops(a, &g, 1, FP8_OPS_ROW_SCALE);
    if (rc != RAD_OK) return rc;
    if (g.M > HALO_GEMM_FP8_MAX_M) return HALO_NO(RAD_E_SHAPE);
    if ((g.K % g.group) || (g.N % 16)) return HALO_NO(RAD_E_SHAPE);
    if (g.a->dtype != RAD_I8) return HALO_NO(RAD_E_DTYPE);
    rc = i8_nt_m16(halo_addr(g.a), halo_addr(g.ascale), halo_addr(g.b), halo_addr(g.bscale),
                   halo_addr(g.y), (int)g.M, (int)g.K, (int)g.N, (int)g.a_ld, (int)g.sa_ld,
                   (long)(uintptr_t)s, law_sk(a, g.M, g.K, g.N), (int)g.group,
                   halo_geti_or(a, "chain", 0) != 0 && g.M <= 64);   /* decode heights */
    return rc ? HALO_NO(RAD_E_DEVICE) : RAD_OK;
}

extern "C" int64_t halo_rad_gemm_i8a8_m16_scratch(const RadArgs* a) {
    (void)a;
    return 0;   /* split-K is in-block, as in the fp8 kernel; declare-time sizing has
                 * no tensors to read, and libr4d's hook just forwards to its m16 one */
}

extern "C" int halo_rad_gemm_i8a8_tiled(const RadArgs* a, RadStream s) {
    Fp8Ops g;
    int rc = fp8_ops(a, &g, 1, FP8_OPS_ROW_SCALE);
    if (rc != RAD_OK) return rc;
    if ((g.K % g.group) || (g.N % 16)) return HALO_NO(RAD_E_SHAPE);
    if (g.a->dtype != RAD_I8) return HALO_NO(RAD_E_DTYPE);
    rc = i8_tiled(halo_addr(g.a), halo_addr(g.ascale), halo_addr(g.b), halo_addr(g.bscale),
                  halo_addr(g.y), (int)g.M, (int)g.K, (int)g.N, (int)g.a_ld, (int)g.sa_ld,
                  (long)(uintptr_t)s, (int)g.group);
    return rc ? HALO_NO(RAD_E_DEVICE) : RAD_OK;
}

/* gemm_i8a8_rb8_tiled / gemm_i8a8_rb32_tiled: the int8 tile at a weight scale constant over 8 or
 * 32 rows. The plane is the per-row one with each row holding its block's value (the same layout
 * hooks), so gemm_i8a8_tiled's launch reads it as it is and computes the same product; libr4d's
 * rows fold one scale a lane or a wave to save registers on gfx1201, which this tile does not
 * need. The row's band (`w_rb`) is checked by selection, not here. */
extern "C" int halo_rad_gemm_i8a8_rb8_tiled(const RadArgs* a, RadStream s) {
    if (halo_geti_or(a, "group", 128) != 128) return HALO_NO(RAD_E_SHAPE);
    return halo_rad_gemm_i8a8_tiled(a, s);
}

extern "C" int halo_rad_gemm_i8a8_rb32_tiled(const RadArgs* a, RadStream s) {
    if (halo_geti_or(a, "group", 128) != 128) return HALO_NO(RAD_E_SHAPE);
    return halo_rad_gemm_i8a8_tiled(a, s);
}

extern "C" int halo_rad_gemm_fp8a8_gated_m16(const RadArgs* a, RadStream s) {
    /* gemm_nt_q_gated's operands: the narrow GEMM's five, then the quantiser's codes, scales
     * and optional bf16 product (oGemmNtQGated). Read directly, as the bias shim does. */
    const RadTensor *ta = halo_opt(a, 0), *ts = halo_opt(a, 1), *tw = halo_opt(a, 2),
                    *tws = halo_opt(a, 3), *tq = halo_opt(a, 4), *tqs = halo_opt(a, 5),
                    *ty = halo_opt(a, 6);
    if (!ta || !ts || !tw || !tws || !tq || !tqs) return HALO_NO(RAD_E_INVAL);
    if (ta->dtype != RAD_F8E4M3 || tw->dtype != RAD_F8E4M3 || tq->dtype != RAD_F8E4M3 ||
        ts->dtype != RAD_F32 || tws->dtype != RAD_BF16 || tqs->dtype != RAD_F32 ||
        (ty && ty->dtype != RAD_BF16))
        return HALO_NO(RAD_E_DTYPE);
    const char* dt = halo_gets(a, "dtype");
    if (!dt || std::strcmp(dt, "fp8a8")) return HALO_NO(RAD_E_DTYPE);
    const char* act = halo_gets(a, "act");
    if (act && *act && std::strcmp(act, "silu")) return HALO_NO(RAD_E_UNSUPPORTED);
    if (halo_geti_or(a, "group", 128) != 128) return HALO_NO(RAD_E_SHAPE);

    const long long N = halo_geti_or(a, "N", halo_dim(tw, 0));
    const long long K = halo_geti_or(a, "K", halo_dim(tw, 1));
    if (K < 1) return HALO_NO(RAD_E_SHAPE);
    /* The rows are the activation's; `M` is the band a step may undershoot. */
    const long long M = halo_numel(ta) / K;
    if (M < 1 || M > HALO_GEMM_FP8_MAX_M || M > halo_geti_or(a, "M", M)) return HALO_NO(RAD_E_SHAPE);
    if ((K % 256) || (N % 256)) return HALO_NO(RAD_E_SHAPE);
    /* The fold has no partial plane: a grid the split law would split is refused, as at
     * libr4d's entry point. */
    if (fp8_sk((int)M, (int)K, (int)N) != 1) return HALO_NO(RAD_E_SHAPE);
    const int nout = (int)(N / 2);
    if (halo_numel(tq) < M * nout || halo_numel(tqs) < M * (nout / 128) ||
        (ty && halo_numel(ty) < M * nout))
        return HALO_NO(RAD_E_SHAPE);

    /* Past the crossover, the pair this row is byte-identical to, run as such: the tiled GEMM
     * (unsplit, as fp8_sk said above, so its bytes are the narrow kernel's) into the scratch,
     * then gated_quant_fp8 over it. The fold launches nout/256 blocks whatever M is (68 at
     * gate_up's 34816 rows) and spills at MT 3-4; the pair runs at the tile's rate. */
    const long long gu_bytes = M * N * 2;
    if (M > fp8_tiled_min_m() && a->scratch && a->scratch_bytes >= gu_bytes && g_fp8_pin_nt == 0) {
        char* gu = (char*)a->scratch;
        const long adq = a->scratch_bytes >= gu_bytes + M * K * 2 ? (long)(uintptr_t)(gu + gu_bytes) : 0;
        if (fp8_tiled_body(halo_addr(ta), halo_addr(ts), halo_addr(tw), halo_addr(tws),
                           (long)(uintptr_t)gu, (int)M, (int)K, (int)N, (int)halo_row_pitch(ta),
                           (int)halo_row_pitch(ts), (int)halo_row_pitch(tws), (int)N,
                           (hipStream_t)s, adq))
            return HALO_NO(RAD_E_DEVICE);
        const int e = halo_gated_quant_fp8((long)(uintptr_t)gu, ty ? halo_addr(ty) : 0,
                                           halo_addr(tq), halo_addr(tqs), (int)M, nout, 0, (int)N,
                                           nout, nout, nout / 128, (long)(uintptr_t)s);
        return e ? HALO_NO(RAD_E_DEVICE) : RAD_OK;
    }

    int MT = M <= 16 ? 1 : M <= 32 ? 2 : M <= 48 ? 3 : 4;
    if (g_fp8_pin_nt && M <= g_fp8_pin_nt * 16) MT = g_fp8_pin_nt;
    const dim3 grid((nout + 255) / 256, (unsigned)((M + MT * 16 - 1) / (MT * 16)));
    const size_t smem = (size_t)16 * WAVE * 8 * sizeof(float);
    auto launch = [&](auto kern) {
        hipLaunchKernelGGL((kern), grid, 512, smem, (hipStream_t)s, 
            (const uint8_t*)halo_p(ta), (const float*)halo_p(ts), (const uint8_t*)halo_p(tw),
            (const uint16_t*)halo_p(tws), (uint8_t*)halo_p(tq), (float*)halo_p(tqs),
            ty ? (uint16_t*)halo_p(ty) : nullptr, (int)M, (int)K, (int)N,
            (int)halo_row_pitch(ta), (int)halo_row_pitch(ts), (int)halo_row_pitch(tws),
            nout, nout / 128, nout);
    };
    const bool sh = (nout & 128) == 0;
    switch (MT) {
        case 1: if (sh) launch(halo_gemm_fp8a8_gated_kernel<1, true>); else launch(halo_gemm_fp8a8_gated_kernel<1, false>); break;
        case 2: if (sh) launch(halo_gemm_fp8a8_gated_kernel<2, true>); else launch(halo_gemm_fp8a8_gated_kernel<2, false>); break;
        case 3: if (sh) launch(halo_gemm_fp8a8_gated_kernel<3, true>); else launch(halo_gemm_fp8a8_gated_kernel<3, false>); break;
        default: if (sh) launch(halo_gemm_fp8a8_gated_kernel<4, true>); else launch(halo_gemm_fp8a8_gated_kernel<4, false>); break;
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* The gated row's scratch: the gate_up product (bf16 [M, N]) and the activation plane for the
 * tiled pair above, past the crossover. Declare-time sizing has only the parameters. */
extern "C" int64_t halo_rad_gemm_fp8a8_gated_m16_scratch(const RadArgs* a) {
    const long long M = halo_geti_or(a, "M", 0), N = halo_geti_or(a, "N", 0),
                    K = halo_geti_or(a, "K", 0);
    if (M <= fp8_tiled_min_m() || M > HALO_GEMM_FP8_MAX_M || N < 1 || K < 1) return 0;
    return M * N * 2 + M * K * 2;
}

/* The raw-pointer gated entry libr4d exports beside the row (halo.h): same kernel, the
 * pitches spelled out. `wq` is this library's fragment-ordered gate_up plane, as the
 * row's, so `w_ld` (a row-major pitch in libr4d's spelling) has no meaning here and is
 * accepted and ignored. Negative codes, as libr4d's: -1 a null pointer, -2 a
 * non-positive extent, -3 M past the band, -4 K not a multiple of 256, -5 `nout` not a
 * multiple of 128, -8 an activation other than silu, -9 a grid the split rule would
 * widen, -6 the launch failed. */
extern "C" int halo_gemm_fp8a8_gated_nt_m16_max_m(void) { return 64; }

extern "C" int halo_gemm_fp8a8_gated_nt_m16(long a, long ascale, long wq, long ws,
                                            long q, long s, long y, int act,
                                            int M, int K, int nout,
                                            int a_ld, int sa_ld, int w_ld, int sw_ld,
                                            int q_ld, int s_ld, int y_ld, long stream) {
    (void)w_ld;
    if (!a || !ascale || !wq || !ws || !q || !s) return -1;
    if (M <= 0 || K <= 0 || nout <= 0) return -2;
    if (M > halo_gemm_fp8a8_gated_nt_m16_max_m()) return -3;
    if (K % 256) return -4;
    if (nout % 128) return -5;
    if (act != 0) return -8;
    const int N = 2 * nout;
    if (fp8_sk(M, K, N) != 1) return -9;
    if (!a_ld) a_ld = K;
    if (!sa_ld) sa_ld = K / 128;
    if (!sw_ld) sw_ld = K / 128;
    if (!q_ld) q_ld = nout;
    if (!s_ld) s_ld = nout / 128;
    if (!y_ld) y_ld = nout;
    int MT = M <= 16 ? 1 : M <= 32 ? 2 : M <= 48 ? 3 : 4;
    if (g_fp8_pin_nt && M <= g_fp8_pin_nt * 16) MT = g_fp8_pin_nt;
    const dim3 grid((nout + 255) / 256, (unsigned)((M + MT * 16 - 1) / (MT * 16)));
    const size_t smem = (size_t)16 * WAVE * 8 * sizeof(float);
    hipStream_t st = (hipStream_t)stream;
    auto launch = [&](auto kern) {
        hipLaunchKernelGGL((kern), grid, 512, smem, st, 
            (const uint8_t*)(uintptr_t)a, (const float*)(uintptr_t)ascale,
            (const uint8_t*)(uintptr_t)wq, (const uint16_t*)(uintptr_t)ws,
            (uint8_t*)(uintptr_t)q, (float*)(uintptr_t)s,
            y ? (uint16_t*)(uintptr_t)y : nullptr, M, K, N, a_ld, sa_ld, sw_ld,
            q_ld, s_ld, y_ld);
    };
    const bool sh = (nout & 128) == 0;
    switch (MT) {
        case 1: if (sh) launch(halo_gemm_fp8a8_gated_kernel<1, true>); else launch(halo_gemm_fp8a8_gated_kernel<1, false>); break;
        case 2: if (sh) launch(halo_gemm_fp8a8_gated_kernel<2, true>); else launch(halo_gemm_fp8a8_gated_kernel<2, false>); break;
        case 3: if (sh) launch(halo_gemm_fp8a8_gated_kernel<3, true>); else launch(halo_gemm_fp8a8_gated_kernel<3, false>); break;
        default: if (sh) launch(halo_gemm_fp8a8_gated_kernel<4, true>); else launch(halo_gemm_fp8a8_gated_kernel<4, false>); break;
    }
    return hipGetLastError() == hipSuccess ? 0 : -6;
}
