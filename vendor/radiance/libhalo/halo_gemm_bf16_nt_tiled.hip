// halo_gemm_bf16_nt_tiled.hip - halo_gemm_bf16_nt_tiled: the bf16 GEMM at prefill row counts, gfx1151.
//
// C[M,N] = A[M,K] @ W[N,K]^T, bf16 in and out, fp32 accumulate: gemm_bf16_nt_m64's arithmetic in a
// block shape that reuses what it loads.
//
// The skinny kernel reads every fragment from global memory and re-reads the whole activation per
// N tile: right at decode, where the weight is the cost, but at a 2048-row prefill chunk the
// activation is read N/16 times and no configuration reaches 50 TF/s.
//
// Here a block of eight waves stages a BM x 64 activation tile and a BN x 64 weight tile through
// LDS, and each wave computes a (BM/2) x (BN/4) patch, so each staged fragment feeds TM or TN WMMA.
// The next K tile is loaded into registers while the current one is computed.
//
// Contract: byte-identical to gemm_bf16_nt_m64. Both accumulate each of SK slices from zero with
// one WMMA per 16 K in ascending order, using the same fragment layout, and sum the slices in
// ascending order from 0.f. SK comes from the same rule (cfg_for), so an op moving between the two
// rows changes no output bit.
//
// Fragment rows are clamped as in the skinny kernel: rows past M or N re-read the last valid row
// and their results are never stored.
#include "halo.h"
#include "halo_gemm_args.h"
#include "halo_common.h"
#include "halo_gdn_wmma.h"
#include <hip/hip_bf16.h>
#include <cstdint>

#define BT_BK 64                // K per staged tile: four WMMA k steps
// LDS row pitch in elements (144 bytes). A fragment read is sixteen lanes on sixteen rows, 8 bytes
// each; at 36 dwords per row they land on distinct bank pairs, and the upper half-wave's +2 dwords
// fall between them. 144 is a multiple of 16, so a staged chunk is one aligned ds_store_b128.
#define BT_PITCH (BT_BK + 8)
#define BT_WM 2                 // waves over M
#define BT_WN 4                 // waves over N

// TM x TN WMMA tiles a wave; BM = 2*TM*16, BN = 4*TN*16. SPLIT carries the slice sum.
template <int TM, int TN, bool SPLIT>
__global__ __launch_bounds__(256) void halo_gemm_bf16_nt_tiled_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int spk) {
  constexpr int BM = BT_WM * TM * 16, BN = BT_WN * TN * 16;
  constexpr int CPR = BT_BK / 8;                  // 16-byte chunks a staged row
  constexpr int AL = BM * CPR / 256, WL = BN * CPR / 256;
  static_assert(AL >= 1 && WL >= 1 && BM * CPR % 256 == 0 && BN * CPR % 256 == 0,
                "a tile is whole 16-byte chunks for every thread");
  __shared__ __attribute__((aligned(16))) unsigned short sA[BM * BT_PITCH];
  __shared__ __attribute__((aligned(16))) unsigned short sW[BN * BT_PITCH];

  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int wm = wave / BT_WN, wn = wave % BT_WN;
  // Blocks are remapped into groups of 8 activation bands, M fastest within a group. Blocks
  // dispatch in flattened-id order; x-fastest order would read the whole weight once per 128 rows,
  // which halves the rate once the weight exceeds the 64 MB MALL. A group shares weight tiles among
  // blocks in flight and reads the weight once per group; with fewer bands than a group the order
  // is plain M-fastest.
  constexpr unsigned kGroupM = 8;
  const unsigned per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
  const unsigned first = lin / per * kGroupM, r = lin % per;
  const unsigned gm = min(gridDim.y - first, kGroupM);
  const int m0 = (int)(first + r % gm) * BM, n0 = (int)(r / gm) * BN;

  // Staging: chunk c = tid + 256 i is row c / CPR, elements (c % CPR) * 8. Eight threads cover a
  // row's 128 bytes, so a wave's loads are four whole lines.
  unsigned aoff[AL], woff[WL];
  unsigned short* adst[AL];
  unsigned short* wdst[WL];
#pragma unroll
  for (int i = 0; i < AL; ++i) {
    const int c = tid + 256 * i, r = c / CPR, e = (c % CPR) * 8;
    const int gr = m0 + r < M ? m0 + r : M - 1;
    aoff[i] = (unsigned)gr * (unsigned)K + (unsigned)e;
    adst[i] = sA + r * BT_PITCH + e;
  }
#pragma unroll
  for (int i = 0; i < WL; ++i) {
    const int c = tid + 256 * i, r = c / CPR, e = (c % CPR) * 8;
    const int gr = n0 + r < N ? n0 + r : N - 1;
    woff[i] = (unsigned)gr * (unsigned)K + (unsigned)e;
    wdst[i] = sW + r * BT_PITCH + e;
  }

  // Fragment sources: this lane's row of each tile at its half-K offset, as in rowP.
  const unsigned short* fa = sA + (wm * TM * 16 + (lane & 15)) * BT_PITCH;   // no half-k term on gfx11 (halo_gdn_wmma.h)
  const unsigned short* fw = sW + (wn * TN * 16 + (lane & 15)) * BT_PITCH;

  v8f acc[TM][TN], tot[SPLIT ? TM : 1][SPLIT ? TN : 1];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = (v8f)(0.f);
  if constexpr (SPLIT) {
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) tot[i][j] = (v8f)(0.f);
  }

  halo_u32x4 ra[AL], rw[WL];                       // registers; uint4 would sit in scratch
#pragma unroll
  for (int i = 0; i < AL; ++i) ra[i] = *(const halo_u32x4*)(A + aoff[i]);
#pragma unroll
  for (int i = 0; i < WL; ++i) rw[i] = *(const halo_u32x4*)(W + woff[i]);

  const int nk = K / BT_BK;
  int left = spk;                                 // k steps to the end of this split slice
  for (int kt = 0; kt < nk; ++kt) {
    __syncthreads();                              // the previous tile's fragments are all read
#pragma unroll
    for (int i = 0; i < AL; ++i) *(halo_u32x4*)adst[i] = ra[i];
#pragma unroll
    for (int i = 0; i < WL; ++i) *(halo_u32x4*)wdst[i] = rw[i];
    __syncthreads();
    if (kt + 1 < nk) {
      const unsigned k1 = (unsigned)(kt + 1) * BT_BK;
#pragma unroll
      for (int i = 0; i < AL; ++i) ra[i] = *(const halo_u32x4*)(A + aoff[i] + k1);
#pragma unroll
      for (int i = 0; i < WL; ++i) rw[i] = *(const halo_u32x4*)(W + woff[i] + k1);
    }
#pragma unroll
    for (int s = 0; s < BT_BK / 16; ++s) {
      v16bf af[TM], bf[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) af[i] = fragP(fa + i * 16 * BT_PITCH + s * 16);
#pragma unroll
      for (int j = 0; j < TN; ++j) bf[j] = fragP(fw + j * 16 * BT_PITCH + s * 16);
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = mma(af[i], bf[j], acc[i][j]);
      /* Schedule each k step's fragment reads, then its products. Otherwise the compiler spreads
       * LDS reads among the previous step's WMMAs and waits on them early; grouping is 6-9% faster
       * on the 128 x 128 tile at M 384..2048, K 2560. */
      __builtin_amdgcn_sched_group_barrier(0x100, TM + TN, 0);    /* DS reads */
      __builtin_amdgcn_sched_group_barrier(0x008, TM * TN, 0);    /* WMMA */
      if constexpr (SPLIT) {
        if (--left == 0) {
          left = spk;
#pragma unroll
          for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) {
              tot[i][j] += acc[i][j];
              acc[i][j] = (v8f)(0.f);
            }
        }
      }
    }
  }

  // The skinny kernel's store: lane l holds column (l & 15) of a tile and rows accRow(l, e).
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int n = n0 + (wn * TN + j) * 16 + (lane & 15);
      const int mb = m0 + (wm * TM + i) * 16;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        float v = 0.f;
        if constexpr (SPLIT) v = tot[i][j][e];
        else v += acc[i][j][e];
        const int m = mb + accRow(lane, e);
        if (n < N && m < M) C[(size_t)m * N + n] = (__hip_bfloat16)v;
      }
    }
}

#ifndef HALO_NO_BF16_STRIDE_SPLIT
// ---- Coalesced split-K-in-block tiled kernel for 2 KiB / 4 KiB stride-conflict K ---------------
// When row stride in bytes (2*K) is a multiple of 2048/4096 B (K % 1024 == 0), a lockstep K walk
// across all waves/blocks aliases onto 1-2 of the 16 256-byte memory channels (~45-55 GB/s).
// Here SK_T waves (8 or 16) inside each workgroup run the SK_T K-slices concurrently over a
// 32 x 64 output tile (2 M-tiles x 4 N-tiles): every wave stages 16 x 64 bf16 (128-byte coalesced
// cache lines) via a private XOR-swizzled LDS scratchpad (zero bank conflicts, zero __syncthreads()
// in the K loop), keeping A-tile 0 in VGPRs and A-tile 1 in LDS while streaming the 4 N-tiles of W.
// Each wave accumulates its slice in ascending K order and the block reduces the SK_T slices in
// ascending order from 0.f (4 tiles per barrier) -- byte-identical to halo_gemm_bf16_nt_m64.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1151__)
#define HALO_GEMM_TILED_SK_WAVES HALO_WAVES(8)
#else
#define HALO_GEMM_TILED_SK_WAVES HALO_WAVES(4)
#endif

typedef __attribute__((address_space(1))) const halo_u32x4* halo_tiled_gu4;

__device__ __forceinline__ int halo_tiled_swz8(int r, int c8) { return c8 ^ (r & 7); }

__device__ __forceinline__ void halo_tiled_load16x64(
    const unsigned short* base, unsigned uK, int row0, int lim, unsigned k0,
    int lr, int lc, halo_u32x4 out[4]) {
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    int gr = row0 + r * 4 + lr;
    if (gr >= lim) gr = lim - 1;
    const unsigned off = (unsigned)gr * uK + k0 + (unsigned)(lc * 8);
    out[r] = *((halo_tiled_gu4)(base + off));
  }
}

__device__ __forceinline__ void halo_tiled_store16x64(
    unsigned short* sbuf, const halo_u32x4 in[4], int lr, int lc) {
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int rr = r * 4 + lr;
    *(halo_u32x4*)(sbuf + rr * 64 + halo_tiled_swz8(rr, lc) * 8) = in[r];
  }
}

__device__ __forceinline__ v16bf halo_tiled_frag_s(const unsigned short* sbuf, int r16, int s) {
  union { halo_u32x4 w[2]; v16bf f; } u;
  u.w[0] = *(const halo_u32x4*)(sbuf + r16 * 64 + halo_tiled_swz8(r16, 2 * s) * 8);
  u.w[1] = *(const halo_u32x4*)(sbuf + r16 * 64 + halo_tiled_swz8(r16, 2 * s + 1) * 8);
  return u.f;
}

template <int SK_T>
__global__ __launch_bounds__(SK_T * 32) HALO_GEMM_TILED_SK_WAVES
void halo_gemm_bf16_nt_tiled_sk_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N) {
  constexpr int BM = 32, BN = 64, TN = 4;
  __shared__ __attribute__((aligned(16))) unsigned short sMem[SK_T * 2][16 * 64];

  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int lr = lane >> 3, lc = lane & 7, r16 = lane & 15;

  // Group up to 16 M-bands (512 rows) per N-column so M-bands share W tiles in GL2/MALL.
  constexpr unsigned kGroupM = 16;
  const unsigned per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
  const unsigned first = lin / per * kGroupM, rem = lin % per;
  const unsigned gm = min(gridDim.y - first, kGroupM);
  const int m0 = (int)(first + rem % gm) * BM, n0 = (int)(rem / gm) * BN;

  const unsigned uK = (unsigned)K;
  const int Ks = K / SK_T, nk = Ks / 64, kbase = wave * Ks;
  unsigned short* myW  = &sMem[wave][0];
  unsigned short* myA1 = &sMem[SK_T + wave][0];

  v8f acc[2][TN];
#pragma unroll
  for (int j = 0; j < TN; ++j) { acc[0][j] = (v8f)(0.f); acc[1][j] = (v8f)(0.f); }

  halo_u32x4 ra0[4];
  halo_tiled_load16x64(A, uK, m0, M, (unsigned)kbase, lr, lc, ra0);

  for (int kt = 0; kt < nk; ++kt) {
    const unsigned k0 = (unsigned)(kbase + kt * 64);
    halo_tiled_store16x64(myW, ra0, lr, lc);
    halo_tiled_load16x64(A, uK, m0 + 16, M, k0, lr, lc, ra0);
    __builtin_amdgcn_wave_barrier();
    v16bf af0[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) af0[s] = halo_tiled_frag_s(myW, r16, s);
    halo_tiled_store16x64(myA1, ra0, lr, lc);
    halo_u32x4 rw[4];
    halo_tiled_load16x64(W, uK, n0, N, k0, lr, lc, rw);
    __builtin_amdgcn_wave_barrier();

#pragma unroll
    for (int j = 0; j < TN; ++j) {
      halo_tiled_store16x64(myW, rw, lr, lc);
      if (j + 1 < TN)
        halo_tiled_load16x64(W, uK, n0 + (j + 1) * 16, N, k0, lr, lc, rw);
      else if (kt + 1 < nk)
        halo_tiled_load16x64(A, uK, m0, M, k0 + 64u, lr, lc, ra0);
      __builtin_amdgcn_wave_barrier();
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const v16bf bf  = halo_tiled_frag_s(myW,  r16, s);
        const v16bf af1 = halo_tiled_frag_s(myA1, r16, s);
        acc[0][j] = mma(af0[s], bf, acc[0][j]);
        acc[1][j] = mma(af1,    bf, acc[1][j]);
        __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);
      }
      __builtin_amdgcn_wave_barrier();
    }
  }

  // Batched 4-tile reduction across SK_T splits reusing sMem (4 * SK_T * 256 floats == sizeof(sMem)).
  float* red = (float*)&sMem[0][0];
  constexpr int nthreads = SK_T * 32;
#pragma unroll
  for (int j = 0; j < TN; j += 2) {
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      red[(0 * SK_T + wave) * 256 + e * 32 + lane] = acc[0][j + 0][e];
      red[(1 * SK_T + wave) * 256 + e * 32 + lane] = acc[0][j + 1][e];
      red[(2 * SK_T + wave) * 256 + e * 32 + lane] = acc[1][j + 0][e];
      red[(3 * SK_T + wave) * 256 + e * 32 + lane] = acc[1][j + 1][e];
    }
    __syncthreads();
    for (int idx = tid; idx < 4 * 256; idx += nthreads) {
      const int t = idx >> 8, off = idx & 255;
      const int ii = t >> 1, jj = j + (t & 1);
      float v = 0.f;
#pragma unroll
      for (int s = 0; s < SK_T; ++s) v += red[(t * SK_T + s) * 256 + off];
      const int l = off & 31;
      const int n = n0 + jj * 16 + (l & 15);
      const int m = m0 + ii * 16 + accRow(l, off >> 5);
      if (n < N && m < M) C[(size_t)m * N + n] = (__hip_bfloat16)v;
    }
  }
}
#endif // !HALO_NO_BF16_STRIDE_SPLIT

// Tile choice. A block walks all of K alone, so its time is a floor (~40 us at K = 2560), and a
// grid too small to fill the part leaves CUs idle (M = 200, N = 512 is eight 128 x 128 blocks).
// At K = 2560 the 128 x 128 tile wins once its grid reaches 32 blocks (half the CUs) and loses by
// less than the 64 x 64 tile does below that. 64 x 128 and 128 x 64 gain only a few percent.
enum { kBtLargeGrid = 32 };

int halo_gemm_bf16_nt_tiled_arm(int M, int N) {
  const long long g = (long long)((N + 127) / 128) * ((M + 127) / 128);
  return g >= kBtLargeGrid ? 1 : 2;
}

// `tile`: 1 = 128 x 128, 2 = 64 x 64 (M x N). `allow_sk_tile` permits the 32 x 64 split-K tile
// in the bandwidth-bound small/medium-M band (capped so large-M compute-bound prefill keeps the
// 128 x 128 tile with SPLIT=true, preserving the exact same SK accumulation order).
static int gemm_bf16_nt_tiled_launch(long a, long w, long c, int M, int K, int N, int SK, int tile,
                                     bool allow_sk_tile, long stream) {
  if (M < 1 || N < 1 || K < BT_BK || K % BT_BK) return -1;
  if (SK < 1 || K % (SK * 16)) return -1;
  if (tile != 1 && tile != 2) return -1;
  // 32-bit element offsets: the last row of either operand has to be addressable.
  if ((long long)M * K >= (1ll << 32) || (long long)N * K >= (1ll << 32)) return -1;
  auto Ap = (const unsigned short*)a; auto Wp = (const unsigned short*)w;
  auto Cp = (__hip_bfloat16*)c;
  hipStream_t st = (hipStream_t)stream;
#ifndef HALO_NO_BF16_STRIDE_SPLIT
  if (allow_sk_tile && (SK == 8 || SK == 16) && (K % 1024 == 0) && (K % (SK * 64) == 0) &&
      (M <= 256 || (M <= 512 && N <= 12288))) {
    dim3 gsk((N + 63) / 64, (M + 31) / 32), bsk(SK * 32);
    if (SK == 16)
      hipLaunchKernelGGL((halo_gemm_bf16_nt_tiled_sk_kernel<16>), gsk, bsk, 0, st, Ap, Wp, Cp, M, K, N);
    else
      hipLaunchKernelGGL((halo_gemm_bf16_nt_tiled_sk_kernel<8>),  gsk, bsk, 0, st, Ap, Wp, Cp, M, K, N);
    return (int)hipGetLastError();
  }
#else
  (void)allow_sk_tile;
#endif // !HALO_NO_BF16_STRIDE_SPLIT
  const int spk = K / SK / 16;
  const int bt = tile == 1 ? 128 : 64;
  dim3 grid((N + bt - 1) / bt, (M + bt - 1) / bt), block(256);
#define LAUNCH(TM, TN, S) hipLaunchKernelGGL((halo_gemm_bf16_nt_tiled_kernel<TM, TN, S>), grid, \
                                             block, 0, st, Ap, Wp, Cp, M, K, N, spk)
  const bool split = SK > 1;
  if (tile == 1) { if (split) LAUNCH(4, 2, true); else LAUNCH(4, 2, false); }
  else           { if (split) LAUNCH(2, 1, true); else LAUNCH(2, 1, false); }
#undef LAUNCH
  return (int)hipGetLastError();
}

int halo_gemm_bf16_nt_tiled(long a, long w, long c, int M, int K, int N, int SK, int tile,
                           long stream) {
  return gemm_bf16_nt_tiled_launch(a, w, c, M, K, N, SK, tile, false, stream);
}

// ============================================================== the plugin ABI entry point
extern "C" int halo_rad_gemm_bf16_tiled(const RadArgs* a, RadStream s) {
  GemmOps g;
  int rc = gemm_ops(a, &g, 0);
  if (rc != RAD_OK) return rc;
  // The skinny row's split rule with the same arguments keeps the two rows' outputs identical.
  Cfg c;
  rc = cfg_for(a, g.K, g.M, 16, BR_FLAT, &c, (g.N + 15) / 16);
  if (rc != RAD_OK) return rc;
  const int tile_arg = (int)halo_geti_or(a, "tile", 0);
  const int tile = tile_arg != 0 ? tile_arg : halo_gemm_bf16_nt_tiled_arm((int)g.M, (int)g.N);
  const int e = gemm_bf16_nt_tiled_launch(halo_addr(g.a), halo_addr(g.b), halo_addr(g.y), (int)g.M,
                                          (int)g.K, (int)g.N, c.sk, tile, tile_arg == 0,
                                          (long)(uintptr_t)s);
  return e == 0 ? RAD_OK : HALO_NO(e < 0 ? RAD_E_SHAPE : RAD_E_DEVICE);
}
