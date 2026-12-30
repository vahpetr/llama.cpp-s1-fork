int r3dh_gemm_fp8a8_block(void);   /* defined below (the scale block r3dh_fp8_args.h checks) */
#include "r3dh_chain.h"
#include "r3dh.h"
#include "r3dh_launch.h"
#include "r3dh_fp8_args.h"
#include "r3dh_wmma.h"
#include "r3dh_gdn_wmma.h"
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

typedef int int4v __attribute__((ext_vector_type(4)));
#define WAVE 32
#define R3DH_GEMM_FP8_MAX_M 64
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
#define FT_BK 64
#define FT_PITCH (FT_BK + 8)    // r3dh_gemm_bf16_nt_tiled's pitch: conflict-free fragment reads
/* r3dh_gemm_bf16_nt_tiled's block order: groups of 8 activation bands, M fastest, so the bands
 * of one column group run together and share its weight tile through the cache. */
__device__ __forceinline__ void fp8_tiled_origin(int BM, int BN, int* m0, int* n0) {
    constexpr unsigned kGroupM = 8;
    const unsigned per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned first = lin / per * kGroupM, rr = lin % per;
    const unsigned gm = min(gridDim.y - first, kGroupM);
    *m0 = (int)(first + rr % gm) * BM;
    *n0 = (int)(rr / gm) * BN;
}
enum { kFp8MinBlocks = 16 };
/* The split a call with `split_n` must take: the law run on the whole width, so a row slice
 * of a linear accumulates its rows in the whole GEMM's order and the bytes agree. */
static int law_sk(const RadArgs* a, long long M, long long K, long long N) {
    const long long law_n = r3dh_geti_or(a, "split_n", N);
    if (law_n <= N) return 0;
    return fp8_sk((int)M, (int)K, (int)law_n);
}
int r3dh_gemm_fp8a8_block(void) { return 128; }

/* ---- the int8 twins (gemm_i8a8_nt_m16, gemm_i8a8_tiled) --------------------------------------
 *
 * The same wave-per-column kernel at i8 codes: the activation plain row-major (quant_act_i8g's
 * output), the weight in the fp8 family's fragment order, the iu8 WMMA accumulating in int32
 * per 128-wide group. The
 * weight scale is tile-major ([N/16][K/128][16], r3dh_fp8_layout.cpp's i8 hooks), so a lane's
 * scale is one bf16 at its column; the activation scale is per (row, group) and folds per
 * accumulator slot, exactly as in the fp8 kernel above.
 *
 * SB is the scale group along K: 128, or 256 for IQ8R (gemm_iq8r_nt_m16), where both scales are
 * per 256 of K ([N/16][K/256][16] and [M][K/256]) and the int32 sums run over two 128-K units
 * before their one fold, as libr4d's SB 256 tile folds once a 256-byte staged tile. */
typedef int v4i_ __attribute__((ext_vector_type(4)));
typedef int v8i_ __attribute__((ext_vector_type(8)));

/* The body of r3dh_gemm_i8a8_kernel; its lanes return early, so the chained form (CH r4dchain:
 * gemm_i8a8_nt_m16 and gemm_iq8r_nt_m16 at `chain`) brackets the call instead (r3dh_chain.h). */
template <int MT, int BW, int SB>
__device__ __forceinline__ void r3dh_gemm_i8a8_body(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C,
        int M, int K, int N, int a_ld, int sa_ld, int c_ld, int SK) {
    R3DH_DYN_LDS(float, red);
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
        const int k0 = g * 128, gabs = (kbase / 128 + g) / UG;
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
    /* Alternate the two 128-K halves of each aligned 256-K group for M == 64, SB == 256 across
     * waves. Both operands use the flipped k0 below; gabs stays from the unflipped g, so the pair
     * shares one int32 accumulator and one scale fold, preserving bit-identical output and fold
     * order over 256-K groups. */
    const int flip = (SB == 256 && MT == 4 && M == 64 && (kbase % 256) == 0 && (ngroups & 1) == 0)
                         ? (((ns >> 4) ^ ks) & 1)
                         : 0;
    v8i_ tmp[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) tmp[t] = (v8i_)0;
    for (int g = 0; g < ngroups; ++g) {
        const int k0 = (g ^ flip) * 128;
        const int gabs = (kbase / 128 + g) / UG;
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
__global__ __launch_bounds__(BW * 32) void r3dh_gemm_i8a8_kernel(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C,
        int M, int K, int N, int a_ld, int sa_ld, int c_ld, int SK) {
    if constexpr (CH::on) r3dh_chain_wait();
    r3dh_gemm_i8a8_body<MT, BW, SB>(A, Ascale, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, SK);
    if constexpr (CH::on) r3dh_chain_done();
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
 * rounding (unrotated, ROT 0, the bytes were checked equal to r3dh_gemm_i8a8_body's at one split
 * count). The weight is issued I8V_D groups ahead of the dot, a ring of 16 VGPRs a group (the
 * tile's prefetch ring is 73).
 *
 * Measured on gfx1151 (r3dh_selftest --perfi8, weights streamed from DRAM, back to back), M 4,
 * the WMMA tile -> this: 2560 x 6144 95.9 -> 75.4 us, 1280 x 2560 20.1 -> 17.1, 2560 x 640 12.8
 * -> 9.9, 512 x 2560 12.1 -> 8.9, 10240 x 2560 135 -> 124, 2560 x 2560 38.5 -> 31.0; M 1 and 8
 * ahead at every shape too, M 16 level (the tile keeps it). A deeper ring (3, 4 groups) and more
 * waves (finer splits) both measured slower. */
#define I8V_MAX_M 8
#define I8V_MAX_K 8192
#define I8V_D 2               /* groups the weight is issued ahead */
#define I8V_WAVES 320         /* the split law's target: tiles x splits */
#define I8V_BLOCK_WAVES 4     /* a block's waves before the staging rule widens it */

__device__ __forceinline__ int i8v_dot4(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

template <int MR, int D, int SB>
__device__ __forceinline__ void r3dh_gemm_i8v_body(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C,
        int M, int K, int N, int a_ld, int sa_ld, int c_ld, int SK, int TPB, int ROT) {
    R3DH_DYN_LDS(uint4, lds4);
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
    const int rot = ROT && SK > 1 ? (ts % (ng / UG)) * UG : 0;
    auto gmap = [&](int g) { return g + rot < ng ? g + rot : g + rot - ng; };
    auto load = [&](Slot& s, int g) {
        const int k0 = kbase + gmap(g) * 128, gabs = k0 / SB;
        const uint8_t* ch = wt + (size_t)(k0 >> 6) * 1024;
        s.w[0] = *(const uint4*)ch;
        s.w[1] = *(const uint4*)(ch + 512);
        s.w[2] = *(const uint4*)(ch + 1024);
        s.w[3] = *(const uint4*)(ch + 1536);
        s.wsc = __uint_as_float((uint32_t)wst[(size_t)gabs * 16] << 16);
#pragma unroll
        for (int m = 0; m < MR; ++m) s.as[m] = Ascale[(size_t)(m < M ? m : M - 1) * sa_ld + gabs];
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
        stg[j] = *(const uint4*)(A + (size_t)m * a_ld + q * 16);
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
                if (UG == 1 || ((kbase / 128 + gmap(g)) % UG) == UG - 1) {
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
__global__ __launch_bounds__(512) void r3dh_gemm_i8v_kernel(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C,
        int M, int K, int N, int a_ld, int sa_ld, int c_ld, int SK, int TPB, int ROT) {
    if constexpr (CH::on) r3dh_chain_wait();
    r3dh_gemm_i8v_body<MR, D, SB>(A, Ascale, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, SK, TPB, ROT);
    if constexpr (CH::on) r3dh_chain_done();
}

/* Whether the GEMV serves a launch: a few rows, the activation small enough to stage (eight waves
 * of STG loads cover it), 16-byte rows. */
static bool i8v_takes(int M, int K, int a_ld, const void* A) {
    return M <= I8V_MAX_M && K <= I8V_MAX_K && (a_ld % 16) == 0 && ((uintptr_t)A % 16) == 0;
}

template <int SB>
static int i8v_launch(const uint8_t* A, const float* As, const uint8_t* W, const uint16_t* Ws,
                      __hip_bfloat16* C, int M, int K, int N, int a_ld, int sa_ld, int c_ld,
                      int SK, hipStream_t stream, bool chain) {
    if (SK < 1 || SK > 16 || (K / SB) % SK) return -1;
    const int MR = M <= 4 ? M : 8, stg = MR > 4 ? 16 : 8;
    /* At least I8V_BLOCK_WAVES waves, and enough that the staging loads cover M x K (at most
     * eight waves' worth by i8v_takes, so the block stays within 16 waves). */
    const int need = (M * (K / 16) + WAVE * stg - 1) / (WAVE * stg);
    const int want = need > I8V_BLOCK_WAVES ? need : I8V_BLOCK_WAVES;
    const int tpb = (want + SK - 1) / SK, waves = tpb * SK;
    if (waves > 16) return -1;
    const int nblocks = (N / 16 + tpb - 1) / tpb;
    const size_t smem = (size_t)M * K + (SK > 1 ? (size_t)waves * 16 * MR * 4 : 0);
    /* The staging is M x K bytes in LDS: at M 8, K 8192 that is 64 KiB before the split partials,
     * over gfx1100's block limit, and the launch came back hipErrorInvalidValue (device error) on a
     * real group-128 band (N 2816 K 8192 M 8). Decline so i8_gemm falls through to the tile kernel,
     * which needs no staging, instead of launching a block that cannot fit. */
    if (smem >= 64u * 1024u) return -1;
    const int rotf = 1;
#define I8VG(MR_, CH_) hipLaunchKernelGGL((r3dh_gemm_i8v_kernel<MR_, I8V_D, SB, CH_>), dim3(nblocks), \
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
                     int SK, hipStream_t stream, bool chain = false) {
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
#define I8BWC(V, CH_) hipLaunchKernelGGL((r3dh_gemm_i8a8_kernel<MT, V, SB, CH_>), dim3(nblocks, mtiles), \
                                   dim3(V * 32), smem, stream, A, As, W, Ws, C, M, K, N, a_ld, sa_ld, \
                                   c_ld, SK)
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
        const int rc = sb == 256
            ? i8v_launch<256>(A, As, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, sv, stream, chain)
            : i8v_launch<128>(A, As, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, sv, stream, chain);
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
#define I8MT(SB_)                                                                              \
    switch (MT) {                                                                              \
      case 1: return i8_launch<1, SB_>(A, As, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, sk, stream,  \
                                       chain);                                                 \
      case 2: return i8_launch<2, SB_>(A, As, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, sk, stream,  \
                                       chain);                                                 \
      case 3: return i8_launch<3, SB_>(A, As, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, sk, stream,  \
                                       chain);                                                 \
      default: return i8_launch<4, SB_>(A, As, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, sk, stream, \
                                        chain);                                                \
    }
    if (sb == 256) I8MT(256)
    I8MT(128)
#undef I8MT
}

/* The narrow int8 launch with the split it must take; r3dh_gemm_i8a8_nt_m16 below is libr4d's
 * raw signature over it (its weight pitches and scratch are not read: the plane's geometry is K,
 * the split in-block). */
static int i8_nt_m16(long a, long ascale, long wq, long ws, long c,
                     int M, int K, int N, int a_ld, int sa_ld, long stream, int sk_want,
                     int sb = 128, bool chain = false) {
    if (M > R3DH_GEMM_FP8_MAX_M) return -2;
    return i8_gemm(a, ascale, wq, ws, c, M, K, N, a_ld, sa_ld, N, sk_want, (hipStream_t)stream,
                   sb, chain);
}

int r3dh_gemm_i8a8_nt_m16(long a, long ascale, long wq, long ws, long c,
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
 * tiles, both scales at K / SB columns. ROWM stages the weight from the container's own row-major
 * bytes at pitch `w_ld` instead of the fragment-order plane (gemm_i8a8_row): the staged LDS is the
 * row-major [BN][64] the fragment staging unpermutation produces anyway, so the MMA and the fold
 * -- and the bytes -- are this tile's. */
template <int TM, int TN, bool PART, bool OWN, int SB = 128, bool ROWM = false>
__device__ __forceinline__ void i8_tiled_block(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C, int M, int K, int N, int a_ld, int sa_ld, int c_ld,
        int m0, int n0, uint8_t* __restrict__ sA_in, uint8_t* __restrict__ sW_in,
        float* __restrict__ sS_in, int w_ld = 0) {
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
        const int c = tid + 256 * i;
        if constexpr (ROWM) {
            /* The container's row-major bytes: four 16-byte chunks a 64-K row, straight into the
             * row-major LDS the fragment staging unpermuting produces. N is a multiple of BN, so
             * no row clamps; `w_ld` is a multiple of 16 (the entry checks), so the chunks align. */
            const int r = c >> 2, e = (c & 3) * 16;
            wsrc[i] = W + (size_t)(n0 + r) * w_ld + e;
            wdst[i] = sW + r * IT_PITCH + e;
        } else {
            const int t = c >> 6, o = (c & 63) * 16;
            const int h = o >> 9, row = (o >> 5) & 15, f = (o & 31) >> 3;
            wsrc[i] = W + (size_t)((n0 >> 4) + t) * (size_t)(K >> 6) * 1024 + o;
            wdst[i] = sW + (t * 16 + row) * IT_PITCH + f * 16 + h * 8;
        }
    }
    const int srow = tid < BM ? (m0 + tid < M ? m0 + tid : M - 1) : 0;
    const float* sp = Ascale + (size_t)srow * sa_ld;
    constexpr int TPG = SB / FT_BK;                     // staged tiles a scale group
    const int nkb = K / SB;
    const uint16_t* wsp[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int n = n0 + (wn * TN + j) * 16 + (lane & 15);
        /* Tile-major [N/16][nkb][16] for the fragment form; the container's row-major [N][nkb]
         * for ROWM (the identity hook stores the plane as it lies). */
        wsp[j] = ROWM ? Ws + (size_t)n * nkb
                      : Ws + (size_t)(n >> 4) * nkb * 16 + (n & 15);
    }

    const uint8_t* fa = sA + (wm * TM * 16 + (lane & 15)) * IT_PITCH;
    const uint8_t* fw = sW + (wn * TN * 16 + (lane & 15)) * IT_PITCH;

    v8f acc[TM][TN];
    v8i_ tmp[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) { acc[i][j] = (v8f)0.f; tmp[i][j] = (v8i_)0; }

    r3dh_u32x4 ra[AL], rw[WL];
    float rs = 0.f;
    auto fetch = [&](int kt) {
#pragma unroll
        for (int i = 0; i < AL; ++i) ra[i] = *(const r3dh_u32x4*)(asrc[i] + kt * FT_BK);
        const size_t wstep = ROWM ? FT_BK : 1024;   /* a row-major row's 64-K segment vs a tile */
#pragma unroll
        for (int i = 0; i < WL; ++i) rw[i] = *(const r3dh_u32x4*)(wsrc[i] + (size_t)kt * wstep);
        if ((kt % TPG) == 0 && tid < BM) rs = sp[kt / TPG];
    };
    fetch(0);

    const int nk = K / FT_BK;
    for (int kt = 0; kt < nk; ++kt) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < AL; ++i) *(r3dh_u32x4*)adst[i] = ra[i];
#pragma unroll
        for (int i = 0; i < WL; ++i) {
            if constexpr (ROWM) {
                *(r3dh_u32x4*)wdst[i] = rw[i];                        // the row-major 16 bytes
            } else {
                *(uint2*)wdst[i] = make_uint2(rw[i][0], rw[i][1]);          // k run t*16 + h*8
                *(uint2*)(wdst[i] + 16) = make_uint2(rw[i][2], rw[i][3]);   // fragment t + 1's
            }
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
            for (int j = 0; j < TN; ++j)
                wsc[j] = __uint_as_float((uint32_t)wsp[j][ROWM ? g : g * 16] << 16);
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

/* PART: the two-body form for a partial last band of rows, as r3dh_gemm_fp8a8_tiled_part_kernel;
 * otherwise the plain kernel over the body's own LDS. */
template <int TM, int TN, bool PART, int SB = 128>
__global__ __launch_bounds__(256) void r3dh_gemm_i8a8_tiled_kernel(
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

/* gemm_i8a8_row: the same tile over the container's row-major weight bytes (the ROWM arm above).
 * One block shape -- a 128x128 tile, eight waves -- as libr4d's row kernel; a partial last band of
 * rows needs no PART body, the stores drop the rows past M (the activation re-reads row M-1, whose
 * products are dropped). The bytes are the tiled row's: same staged LDS, same MMA, same fold. */
template <int TM, int TN, int SB = 128>
__global__ __launch_bounds__(256) void r3dh_gemm_i8a8_row_kernel(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C, int M, int K, int N, int a_ld, int sa_ld, int c_ld,
        int w_ld) {
    constexpr int BM = 2 * TM * 16, BN = 4 * TN * 16;
    int m0, n0;
    fp8_tiled_origin(BM, BN, &m0, &n0);
    i8_tiled_block<TM, TN, false, true, SB, true>(A, Ascale, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld,
                                                   m0, n0, nullptr, nullptr, nullptr, w_ld);
}

/* ---- the int8 K-parallel multi-slice tile (gemm_i8a8_multi_m16) ------------------------------
 *
 * libr4d's gemm_i8_kpar_body at NT = 1 (the multi row's M <= 16), on r3dh_gemm_i8a8_body's MT=1 arm
 * fragment pattern -- the device-verified gfx11 iu8 map: A the activation (16 contiguous bytes a
 * k step), B the weight fragment (the lane's 32-byte slice plus the slice 512 bytes ahead), the
 * accumulator acc[e] at token row 2e+h and weight column slot, the activation scale at the
 * accumulator's row, the weight scale tile-major at its column. A block is one 16-row weight tile
 * of one slice; the KW waves stride the K groups (g = wave, wave + KW, ...), each a wave's f32 fold
 * over its groups, then wave 0 sums the waves in ascending order -- libr4d's K-parallel fold.
 * DISCLOSED: libr4d prefetches a unit ahead and gathers the weight bytes 8-at-a-time (its gfx12 i2v
 * fragment); r3d loads in place and reads uint4 fragments -- the same products in the same fold
 * order, this part's fragment algebra. NT > 1 is not ported: the multi row's M <= 16 is one tile. */
enum { QM_A = 0, QM_B = 6, QM_Y = 16, QM_NIN = 3 };   /* the gemm_nt_q_multi operand layout */
constexpr uint32_t kI8MultiMax = 5;

struct I8KparSlices {
    const uint8_t*     w[kI8MultiMax];    /* the fragment-order weight */
    const uint16_t*    ws[kI8MultiMax];   /* the weight scale, tile-major */
    const int8_t*      a[kI8MultiMax];    /* the activation, row-major */
    const float*       as[kI8MultiMax];   /* the activation scale, row-major */
    __hip_bfloat16*    c[kI8MultiMax];
    uint32_t           rows[kI8MultiMax], a_ld[kI8MultiMax], sa_ld[kI8MultiMax];
    uint32_t           end[kI8MultiMax];  /* the running block count; block b belongs to slice s */
    uint32_t           n;
};

template <uint32_t KW, uint32_t SB>
__device__ __forceinline__ void r3dh_gemm_i8_kpar_body(
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        const int8_t* __restrict__ A, const float* __restrict__ As,
        __hip_bfloat16* __restrict__ C, uint32_t rows, uint32_t cols, uint32_t M,
        uint32_t a_ld, uint32_t sa_ld, uint32_t rt) {
    __shared__ float s_red[KW][32 * 8];
    const uint32_t tid = threadIdx.x, lane = tid & (WAVE - 1), h = lane >> 4;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / WAVE);
    const uint32_t slot = lane & 15;                  /* the activation's row, the weight's column */
    const uint32_t ngrp = cols / SB, ksuper = cols / 64;
    const uint32_t tok = min(slot, M - 1);
    const uint8_t* wbase = W + (size_t)rt * ksuper * 1024 + slot * 32;
    const int8_t* arow = A + (size_t)tok * a_ld;

    v8i_ tmp = (v8i_)0;
    v8f acc = (v8f)0.f;
    for (uint32_t g = wave; g < ngrp; g += KW) {
        uint4 lo2[4], hi2[4];
#pragma unroll
        for (uint32_t c2 = 0; c2 < 2; ++c2) {         /* the group's two 64-K supertiles */
            const uint8_t* ch = wbase + (size_t)(2 * g + c2) * 1024;
            lo2[2 * c2]         = *(const uint4*)ch;
            lo2[2 * c2 + 1]     = *(const uint4*)(ch + 16);
            hi2[2 * c2]         = *(const uint4*)(ch + 16 * 32);
            hi2[2 * c2 + 1]     = *(const uint4*)(ch + 16 * 32 + 16);
        }
#pragma unroll
        for (uint32_t u = 0; u < 8; ++u) {
            const uint4 av = *(const uint4*)(arow + g * SB + u * 16);
            v4i_ af = { (int)av.x, (int)av.y, (int)av.z, (int)av.w };
            const uint4 l = lo2[u >> 1], hh = hi2[u >> 1];
            v4i_ bf = { (int)((u & 1) ? l.z : l.x), (int)((u & 1) ? l.w : l.y),
                        (int)((u & 1) ? hh.z : hh.x), (int)((u & 1) ? hh.w : hh.y) };
            tmp = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, bf, tmp, false);
        }
        const float wsc = __uint_as_float((uint32_t)Ws[((size_t)rt * ngrp + g) * 16 + slot] << 16);
#pragma unroll
        for (uint32_t e = 0; e < 8; ++e) {
            const uint32_t mr = min(2 * e + h, M - 1);
            const float as = As[(size_t)mr * sa_ld + g];
            acc[e] = __builtin_fmaf((float)tmp[e], as * wsc, acc[e]);
        }
        tmp = (v8i_)0;
    }
#pragma unroll
    for (uint32_t e = 0; e < 8; ++e) s_red[wave][lane * 8 + e] = acc[e];
    __syncthreads();
    if (wave != 0) return;
#pragma unroll
    for (uint32_t e = 0; e < 8; ++e) {
        float a = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < KW; ++w) a += s_red[w][lane * 8 + e];
        const uint32_t m = 2 * e + h;
        if (m < M) C[(size_t)m * rows + rt * 16 + slot] = (__hip_bfloat16)a;
    }
}

template <uint32_t KW, uint32_t SB, class CH>
__global__ __launch_bounds__(KW * WAVE) void r3dh_gemm_i8_kpar_multi_kernel(
        I8KparSlices S, uint32_t cols, uint32_t M) {
    if constexpr (CH::on) r3dh_chain_wait();
    const uint32_t b = blockIdx.x;
    uint32_t s = 0, beg = 0;
    while (s + 1u < S.n && b >= S.end[s]) beg = S.end[s++];
    r3dh_gemm_i8_kpar_body<KW, SB>(S.w[s], S.ws[s], S.a[s], S.as[s], S.c[s], S.rows[s], cols, M,
                                    S.a_ld[s], S.sa_ld[s], b - beg);
    if constexpr (CH::on) r3dh_chain_done();
}

/* `sb`: the scale group along K, 128 or IQ8R's 256 (gemm_iq8r_tiled). */
static int i8_tiled(long a, long ascale, long wq, long ws, long c, int M, int K, int N, int a_ld,
                    int sa_ld, long stream, int sb) {
    if (sb != 128 && sb != 256) return -1;
    if (M <= R3DH_GEMM_FP8_MAX_M || (N % 128) || K < sb || (K % sb))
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
#define IT_GO(TM, TN, P, SB) hipLaunchKernelGGL((r3dh_gemm_i8a8_tiled_kernel<TM, TN, P, SB>), \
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

int r3dh_gemm_i8a8_tiled(long a, long ascale, long wq, long ws, long c,
                         int M, int K, int N, int a_ld, int sa_ld, int w_ld, int sw_ld,
                         long stream) {
    (void)w_ld; (void)sw_ld;
    return i8_tiled(a, ascale, wq, ws, c, M, K, N, a_ld, sa_ld, stream, 128);
}
extern "C" int r3dh_rad_gemm_i8a8_m16(const RadArgs* a, RadStream s) {
    Fp8Ops g;
    int rc = fp8_ops(a, &g, 1, FP8_OPS_ROW_SCALE);
    if (rc != RAD_OK) return rc;
    if (g.M > R3DH_GEMM_FP8_MAX_M) return R3DH_NO(RAD_E_SHAPE);
    if ((g.K % g.group) || (g.N % 16)) return R3DH_NO(RAD_E_SHAPE);
    if (g.a->dtype != RAD_I8) return R3DH_NO(RAD_E_DTYPE);
    rc = i8_nt_m16(r3dh_addr(g.a), r3dh_addr(g.ascale), r3dh_addr(g.b), r3dh_addr(g.bscale),
                   r3dh_addr(g.y), (int)g.M, (int)g.K, (int)g.N, (int)g.a_ld, (int)g.sa_ld,
                   (long)(uintptr_t)s, law_sk(a, g.M, g.K, g.N), (int)g.group,
                   r3dh_geti_or(a, "chain", 0) != 0 && g.M <= 64);   /* decode heights */
    return rc ? R3DH_NO(RAD_E_DEVICE) : RAD_OK;
}

extern "C" int64_t r3dh_rad_gemm_i8a8_m16_scratch(const RadArgs* a) {
    (void)a;
    return 0;   /* split-K is in-block, as in the fp8 kernel; declare-time sizing has
                 * no tensors to read, and libr4d's hook just forwards to its m16 one */
}

extern "C" int r3dh_rad_gemm_i8a8_tiled(const RadArgs* a, RadStream s) {
    Fp8Ops g;
    int rc = fp8_ops(a, &g, 1, FP8_OPS_ROW_SCALE);
    if (rc != RAD_OK) return rc;
    if ((g.K % g.group) || (g.N % 16)) return R3DH_NO(RAD_E_SHAPE);
    if (g.a->dtype != RAD_I8) return R3DH_NO(RAD_E_DTYPE);
    rc = i8_tiled(r3dh_addr(g.a), r3dh_addr(g.ascale), r3dh_addr(g.b), r3dh_addr(g.bscale),
                  r3dh_addr(g.y), (int)g.M, (int)g.K, (int)g.N, (int)g.a_ld, (int)g.sa_ld,
                  (long)(uintptr_t)s, (int)g.group);
    return rc ? R3DH_NO(RAD_E_DEVICE) : RAD_OK;
}

/* gemm_i8a8_rb8_tiled / gemm_i8a8_rb32_tiled: the int8 tile at a weight scale constant over 8 or
 * 32 rows. The plane is the per-row one with each row holding its block's value (the same layout
 * hooks), so the tiled launch reads it as it is and computes the same product; libr4d's rows fold
 * one scale a lane or a wave to save registers on gfx1201, which this tile does not need. The
 * row's band (`w_rb`) is checked by selection, not here. libhalo's wrappers, renamed. */
extern "C" int r3dh_rad_gemm_i8a8_rb8_tiled(const RadArgs* a, RadStream s) {
    if (r3dh_geti_or(a, "group", 128) != 128) return R3DH_NO(RAD_E_SHAPE);
    return r3dh_rad_gemm_i8a8_tiled(a, s);
}

extern "C" int r3dh_rad_gemm_i8a8_rb32_tiled(const RadArgs* a, RadStream s) {
    if (r3dh_geti_or(a, "group", 128) != 128) return R3DH_NO(RAD_E_SHAPE);
    return r3dh_rad_gemm_i8a8_tiled(a, s);
}
/* Vision's int8 linear: the prefill tile over the container's own weight bytes. `w_rb` 1 is how
 * the architecture names it; the fragment rows do not read the parameter, so a text linear is
 * unchanged. libr4d's entry, at this part's tile and operand helper. The ROWM staging reads each
 * weight row in 16-byte chunks, so the weight's pitch must be a multiple of 16 (the container
 * form's is: one byte a code, K a multiple of 128). The grid follows fp8_tiled_origin's convention
 * (x the N dimension, y the M bands), as the tiled row's does; a partial last band of rows needs no
 * PART body, the stores dropping the rows past M. */
extern "C" int r3dh_rad_gemm_i8a8_row(const RadArgs* a, RadStream s) {
    Fp8Ops g;
    int rc = fp8_ops(a, &g, 1, FP8_OPS_ROW_SCALE);
    if (rc != RAD_OK) return rc;
    if (g.a->dtype != RAD_I8 || g.b->dtype != RAD_I8 || g.bscale->dtype != RAD_BF16 ||
        g.ascale->dtype != RAD_F32 || g.y->dtype != RAD_BF16)
        return R3DH_NO(RAD_E_DTYPE);
    if (r3dh_geti_or(a, "w_rb", 0) != 1 || g.group != R3DH_FP8_BLOCK) return R3DH_NO(RAD_E_SHAPE);
    if (g.K % 128 || g.N % 128) return R3DH_NO(RAD_E_SHAPE);
    if (((uintptr_t)g.y->data) & 15u) return R3DH_NO(RAD_E_ALIGN);
    if (g.w_ld % 16) return R3DH_NO(RAD_E_ALIGN);
    if (g.a_ld <= 0) g.a_ld = g.K;
    if (g.sa_ld <= 0) g.sa_ld = g.K / 128;
    constexpr int BT = 128;                     /* the 128x128 tile, as libr4d's row kernel */
    const dim3 grid((unsigned)(g.N / BT), (unsigned)((g.M + BT - 1) / BT), 1);
    auto A = (const uint8_t*)r3dh_addr(g.a); auto As = (const float*)r3dh_addr(g.ascale);
    auto W = (const uint8_t*)r3dh_addr(g.b); auto Ws = (const uint16_t*)r3dh_addr(g.bscale);
    auto C = (__hip_bfloat16*)r3dh_addr(g.y);
    hipStream_t st = (hipStream_t)s;
    hipLaunchKernelGGL((r3dh_gemm_i8a8_row_kernel<4, 2, 128>), grid, dim3(256), 0, st,
                       A, As, W, Ws, C, (int)g.M, (int)g.K, (int)g.N, (int)g.a_ld, (int)g.sa_ld,
                       (int)g.N, (int)g.w_ld);
    return hipGetLastError() == hipSuccess ? RAD_OK : R3DH_NO(RAD_E_DEVICE);
}

/* Up to five int8 linears in one launch, a block a 16-row tile of one slice's weight (the MoE's
 * routed experts, a multi-head projection): each slice its own activation (src{i} picks which of
 * the three inputs), its fragment-order weight and tile-major scale, its own y. The operand layout
 * is the schema's (kRadSo_105): a0 a0_scale | a1 a1_scale | a2 a2_scale | b0 b0_scale .. b4
 * b4_scale | y0 .. y4, so QM_A 0, QM_B 6, QM_Y 16, three inputs. libr4d's entry, at this part's
 * operand helper (Fp8Ops) and K-parallel tile. */
extern "C" int r3dh_rad_gemm_i8a8_multi(const RadArgs* a, RadStream stream) {
    static const char* const kN[kI8MultiMax]   = { "N0", "N1", "N2", "N3", "N4" };
    static const char* const kSrc[kI8MultiMax] = { "src0", "src1", "src2", "src3", "src4" };
    if (!a || !a->t) return R3DH_NO(RAD_E_INVAL);
    if (r3dh_geti_or(a, "group", 0) != (long long)R3DH_FP8_BLOCK) return R3DH_NO(RAD_E_SHAPE);
    I8KparSlices S{};
    long long M = -1, K = -1;
    uint32_t blocks = 0;
    for (uint32_t i = 0; i < kI8MultiMax; ++i) {
        const long long Ni = r3dh_geti_or(a, kN[i], 0);
        if (Ni <= 0) break;
        const long long src = r3dh_geti_or(a, kSrc[i], 0);
        if (src < 0 || src >= QM_NIN) return R3DH_NO(RAD_E_SHAPE);
        const int at[5] = { QM_A + 2 * (int)src, QM_A + 2 * (int)src + 1, QM_B + 2 * (int)i,
                            QM_B + 2 * (int)i + 1, QM_Y + (int)i };
        RadTensor t[5];
        for (int k = 0; k < 5; ++k) {
            const RadTensor* x = r3dh_opt(a, at[k]);
            if (!x) return R3DH_NO(RAD_E_INVAL);
            t[k] = *x;
        }
        RadArgs sub = *a;
        sub.t = t;
        sub.n_t = 5;
        Fp8Ops g;
        const int rc = fp8_ops(&sub, &g, 1, FP8_OPS_ROW_SCALE);
        if (rc != RAD_OK) return rc;
        if (g.a->dtype != RAD_I8) return R3DH_NO(RAD_E_DTYPE);
        if (g.N != Ni || g.N % 16 || g.K % R3DH_FP8_BLOCK) return R3DH_NO(RAD_E_SHAPE);
        if ((M >= 0 && g.M != M) || (K >= 0 && g.K != K)) return R3DH_NO(RAD_E_SHAPE);
        if (((uintptr_t)g.y->data) & 15u) return R3DH_NO(RAD_E_ALIGN);
        M = g.M;
        K = g.K;
        S.w[i]     = (const uint8_t*)g.b->data;
        S.ws[i]    = (const uint16_t*)g.bscale->data;
        S.a[i]     = (const int8_t*)g.a->data;
        S.as[i]    = (const float*)g.ascale->data;
        S.c[i]     = (__hip_bfloat16*)g.y->data;
        S.rows[i]  = (uint32_t)g.N;
        S.a_ld[i]  = (uint32_t)g.a_ld;
        S.sa_ld[i] = (uint32_t)g.sa_ld;
        blocks    += (uint32_t)(g.N / 16);
        S.end[i]   = blocks;
        S.n        = i + 1;
    }
    if (S.n == 0) return R3DH_NO(RAD_E_SHAPE);
    if (M < 1 || M > 16) return R3DH_NO(RAD_E_SHAPE);
    const bool chain = r3dh_geti_or(a, "chain", 0) != 0;
    const uint32_t cols = (uint32_t)K;
    const uint32_t ngrp = cols / R3DH_FP8_BLOCK;
    hipStream_t st = (hipStream_t)stream;
    int rc = RAD_OK;
#define R3DH_I8M_E(kw_, ch_)                                                                  \
    do {                                                                                       \
        hipLaunchKernelGGL((r3dh_gemm_i8_kpar_multi_kernel<kw_, R3DH_FP8_BLOCK, ch_>),        \
                           dim3(blocks), dim3(kw_ * WAVE), 0, st, S, cols, (uint32_t)M);      \
        if (hipGetLastError() != hipSuccess) rc = RAD_E_SHAPE;                                \
    } while (0)
#define R3DH_I8M(kw_) \
    do { if (chain) R3DH_I8M_E(kw_, r4dchain); else R3DH_I8M_E(kw_, HaloUnchained); } while (0)
    if (ngrp >= 4u)      R3DH_I8M(4u);
    else if (ngrp >= 2u) R3DH_I8M(2u);
    else                 R3DH_I8M(1u);
#undef R3DH_I8M
#undef R3DH_I8M_E
    return rc == RAD_OK ? RAD_OK : R3DH_NO(RAD_E_SHAPE);
}
