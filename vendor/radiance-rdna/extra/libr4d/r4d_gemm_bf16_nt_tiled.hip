// r4d_gemm_bf16_nt_tiled.hip - r4d_gemm_bf16_nt_tiled: the bf16 GEMM at prefill row counts, gfx1201.
//
// C[M,N] = A[M,K] @ W[N,K]^T, bf16 in and out, fp32 accumulate: gemm_bf16_nt_m64's arithmetic in a
// block shape that reuses what it loads.
//
// The skinny kernel reads every fragment from global memory and re-reads the whole activation per
// N tile: right at decode, where the weight is the cost, but at a 2048-row prefill chunk the
// activation is read N/16 times and no configuration reaches 50 TF/s.
//
// Here a block of eight waves double-buffers a BM x 32 activation tile and a BN x 32 weight tile
// through bank-conflict-free LDS (72-byte rows), and each wave computes a (BM/WM) x (BN/WN) patch
// so each staged fragment feeds TM or TN WMMA. The next K tile is loaded into registers while the
// current one is computed, with LDS stores and global prefetches overlapped against WMMA.
//
// Contract: byte-identical to gemm_bf16_nt_m64. Both accumulate each of SK slices from zero with
// one WMMA per 16 K in ascending order, using the same fragment layout, and sum the slices in
// ascending order from 0.f. SK comes from the same rule (cfg_for), so an op moving between the two
// rows changes no output bit.
//
// Fragment rows are clamped as in the skinny kernel: rows past M or N re-read the last valid row
// and their results are never stored.
#include "r4d.h"
#include "r4d_gemm_args.h"
#include "r4d_bf16_gemm_rows.h"
#include "r4d_common.h"
#include "r4d_gdn_wmma.h"
#include <hip/hip_bf16.h>
#include <cstdint>
#include <type_traits>

#define BT_BK 32                // K per staged tile: two WMMA k steps, double-buffered in LDS
// LDS row pitch in elements (72 bytes = 18 dwords). Since gcd(18, 32) = 2, sixteen lanes on sixteen
// consecutive rows hit all sixteen distinct bank pairs on ds_load_2addr_b64 (zero bank conflicts),
// and the upper half-wave's +2 dwords shift cleanly across the same sixteen pairs. 72 is a multiple
// of 8 so staged 16-byte chunks store as two aligned ds_store_b64.
#define BT_PITCH (BT_BK + 4)

namespace {

__device__ __forceinline__ void bt_st_u4_u2(unsigned short* dst, r4d_u32x4 v) {
  *(uint2*)dst = make_uint2(v[0], v[1]);
  *(uint2*)(dst + 4) = make_uint2(v[2], v[3]);
}

// Target waves per SIMD by tile size, matching each tile's double-buffered LDS footprint:
//   128x128 (36 KiB) -> 3 WGs/WGP = 6 waves/SIMD
//   64x128 / 128x64 (27 KiB) -> 4 WGs/WGP = 8 waves/SIMD
//   64x64 (18 KiB) -> 5 WGs/WGP = 10 waves/SIMD
constexpr int bt_waves(int tm, int tn) {
  return (tm * tn >= 8) ? 6 : ((tm * tn >= 4) ? 8 : 10);
}

template <int BM, int BN>
struct alignas(16) BtSmem {
  unsigned short sA[2][BM * BT_PITCH];
  unsigned short sW[2][BN * BT_PITCH];
};

// WM x WN waves (WM * WN == 8), TM x TN WMMA tiles a wave; BM = WM*TM*16, BN = WN*TN*16.
// SPLIT_MODE: 0 = no split (SK == 1), 1 = tile-aligned split (SK > 1, spk % 2 == 0, checked once
// per K=32 tile outside the inner k-steps), 2 = step-level split (SK > 1, odd spk).
// CT = float when the op's `y` is an f32 plane; the store matches the output element type.
template <int WM, int WN, int TM, int TN, int SPLIT_MODE, typename CT = __hip_bfloat16>
__global__ __launch_bounds__(256) R4D_WAVES(bt_waves(TM, TN)) void r4d_gemm_bf16_nt_tiled_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    CT* __restrict__ C, int M, int K, int N, int spk_arg, int LDA, int LDC) {
  static_assert(WM * WN == 8, "eight waves per workgroup");
  constexpr int BM = WM * TM * 16, BN = WN * TN * 16;
  constexpr int CPR = BT_BK / 8;                  // 16-byte chunks a staged row (4)
  constexpr int AL = BM * CPR / 256, WL = BN * CPR / 256;
  static_assert(AL >= 1 && WL >= 1 && BM * CPR % 256 == 0 && BN * CPR % 256 == 0,
                "a tile is whole 16-byte chunks for every thread");
  constexpr unsigned kGroupM = (BM == 64) ? 16u : 8u;
  constexpr bool kHasSplit = SPLIT_MODE != 0;
  constexpr bool kPrefetchS1 = (TM * TN <= 4) || (SPLIT_MODE == 0);
  constexpr unsigned kRowBytes = (unsigned)(16 * BT_PITCH * 2);  // 1152 B <= 2040 B ds_load2 reach

  __shared__ BtSmem<BM, BN> sm;

  // Blocks may be launched on a 1D cliff-padded grid (r4d_cliff_rows); excess blocks exit before
  // touching memory or LDS. Real blocks remap into groups of kGroupM activation bands (M fastest
  // within a group) so weights stay resident in L2/MALL across the band sweep.
  const unsigned gx = (unsigned)(N + BN - 1) / (unsigned)BN;
  const unsigned gy = (unsigned)(M + BM - 1) / (unsigned)BM;
  const unsigned lin = blockIdx.y * gridDim.x + blockIdx.x;
  if (lin >= gx * gy) return;
  const unsigned per = kGroupM * gx;
  const unsigned first = (lin / per) * kGroupM, rem = lin % per;
  const unsigned gm = min(gy - first, kGroupM);
  const int m0 = (int)(first + rem % gm) * BM, n0 = (int)(rem / gm) * BN;

  const int tid = (int)threadIdx.x, lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int wm = wave / WN, wn = wave % WN;

  // Staging: four consecutive threads cover a 64-byte row of BT_BK elements, so a wave loads eight
  // contiguous rows (512 bytes) in full cachelines.
  unsigned aoff[AL], woff[WL];
  unsigned adst[AL], wdst[WL];
#pragma unroll
  for (int i = 0; i < AL; ++i) {
    const int c = tid + 256 * i, r = c / CPR, e = (c % CPR) * 8;
    const int gr = m0 + r < M ? m0 + r : M - 1;
    aoff[i] = (unsigned)gr * (unsigned)LDA + (unsigned)e;
    adst[i] = (unsigned)(r * BT_PITCH + e);
  }
#pragma unroll
  for (int i = 0; i < WL; ++i) {
    const int c = tid + 256 * i, r = c / CPR, e = (c % CPR) * 8;
    const int gr = n0 + r < N ? n0 + r : N - 1;
    woff[i] = (unsigned)gr * (unsigned)K + (unsigned)e;
    wdst[i] = (unsigned)(r * BT_PITCH + e);
  }

  // Opaque LDS byte offsets for fragment reads (ds_load_2addr_b64 immediate reach is 2040 bytes:
  // two 16-row tiles fit per base since 1152 + 48 = 1200 <= 2040).
  const char* const sbase = (const char*)&sm;
  const unsigned a_lane_off = (unsigned)(((wm * TM * 16 + (lane & 15)) * BT_PITCH + 4 * (lane >> 4)) * 2);
  const unsigned w_lane_off = (unsigned)(((wn * TN * 16 + (lane & 15)) * BT_PITCH + 4 * (lane >> 4)) * 2);
  unsigned fa0 = (unsigned)((const char*)&sm.sA[0][0] - sbase) + a_lane_off;
  unsigned fa1 = (unsigned)((const char*)&sm.sA[1][0] - sbase) + a_lane_off;
  unsigned fw0 = (unsigned)((const char*)&sm.sW[0][0] - sbase) + w_lane_off;
  unsigned fw1 = (unsigned)((const char*)&sm.sW[1][0] - sbase) + w_lane_off;
  LDSOPAQUE(fa0); LDSOPAQUE(fa1); LDSOPAQUE(fw0); LDSOPAQUE(fw1);
  [[maybe_unused]] unsigned fa0_hi = fa0 + 2u * kRowBytes;
  [[maybe_unused]] unsigned fa1_hi = fa1 + 2u * kRowBytes;
  if constexpr (TM > 2) { LDSOPAQUE(fa0_hi); LDSOPAQUE(fa1_hi); }

  v8f acc[TM][TN], tot[kHasSplit ? TM : 1][kHasSplit ? TN : 1];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = (v8f)(0.f);
  if constexpr (kHasSplit) {
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) tot[i][j] = (v8f)(0.f);
  }

  r4d_u32x4 ra[AL], rw[WL];
  auto load_global = [&](unsigned k_off) __attribute__((always_inline)) {
    const unsigned short* const Ak = A + (size_t)k_off;
    const unsigned short* const Wk = W + (size_t)k_off;
#pragma unroll
    for (int i = 0; i < AL; ++i) ra[i] = *(const r4d_u32x4*)(Ak + (size_t)aoff[i]);
#pragma unroll
    for (int i = 0; i < WL; ++i) rw[i] = *(const r4d_u32x4*)(Wk + (size_t)woff[i]);
  };
  auto store_lds = [&](int buf) __attribute__((always_inline)) {
#pragma unroll
    for (int i = 0; i < AL; ++i) bt_st_u4_u2(&sm.sA[buf][adst[i]], ra[i]);
#pragma unroll
    for (int i = 0; i < WL; ++i) bt_st_u4_u2(&sm.sW[buf][wdst[i]], rw[i]);
  };
  auto load_af = [&](int buf, int s, v8bf (&af)[TM]) __attribute__((always_inline)) {
    const unsigned ba = (buf == 0) ? fa0 : fa1;
    const unsigned ko = (unsigned)(s * 32);
#pragma unroll
    for (int i = 0; i < (TM > 2 ? 2 : TM); ++i)
      af[i] = fragO(sbase, ba + (unsigned)i * kRowBytes + ko);
    if constexpr (TM > 2) {
      const unsigned bah = (buf == 0) ? fa0_hi : fa1_hi;
#pragma unroll
      for (int i = 2; i < TM; ++i)
        af[i] = fragO(sbase, bah + (unsigned)(i - 2) * kRowBytes + ko);
    }
  };
  auto load_bf = [&](int buf, int s, v8bf (&bf)[TN]) __attribute__((always_inline)) {
    const unsigned bw = (buf == 0) ? fw0 : fw1;
    const unsigned ko = (unsigned)(s * 32);
#pragma unroll
    for (int j = 0; j < TN; ++j)
      bf[j] = fragO(sbase, bw + (unsigned)j * kRowBytes + ko);
  };

  const int nk = K / BT_BK;                       // K % 64 == 0 => nk is even and >= 2
  int left = spk_arg;

  // Prologue: stage tile 0 into buffer 0, publish via lds_barrier, then prefetch tile 1 into regs.
  load_global(0u);
  store_lds(0);
  lds_barrier();
  load_global((unsigned)BT_BK);

  auto fold_split = [&]() __attribute__((always_inline)) {
    if (--left == 0) {
      left = spk_arg;
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          tot[i][j] += acc[i][j];
          acc[i][j] = (v8f)(0.f);
        }
    }
  };

  auto tile_step = [&](auto buf_c, auto stage_c, auto load_c, unsigned k_load)
      __attribute__((always_inline)) {
    constexpr int BUF = decltype(buf_c)::value;
    constexpr int NBUF = BUF ^ 1;
    constexpr bool DO_STAGE = decltype(stage_c)::value;
    constexpr bool DO_LOAD = decltype(load_c)::value;
    if constexpr (SPLIT_MODE != 2) {
      v8bf af0[TM], bf0[TN], af1[TM], bf1[TN];
      load_af(BUF, 0, af0);
      load_bf(BUF, 0, bf0);
      if constexpr (kPrefetchS1) {
        load_af(BUF, 1, af1);
        load_bf(BUF, 1, bf1);
      }
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = mma(af0[i], bf0[j], acc[i][j]);
      if constexpr (!kPrefetchS1) {
        load_af(BUF, 1, af1);
        load_bf(BUF, 1, bf1);
      }
      // Run the first s=1 WMMA before issuing next-tile ds_store so s=1 DS loads drain ahead of
      // the store queue, then overlap next-tile LDS stores and global prefetches with the rest.
      acc[0][0] = mma(af1[0], bf1[0], acc[0][0]);
      if constexpr (DO_STAGE) store_lds(NBUF);
      if constexpr (DO_LOAD) load_global(k_load);
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
          if (i != 0 || j != 0) acc[i][j] = mma(af1[i], bf1[j], acc[i][j]);

      if constexpr (kPrefetchS1) {
        __builtin_amdgcn_sched_group_barrier(0x100, TM + TN, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, TM + TN, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, TM * TN, 0);
      } else {
        __builtin_amdgcn_sched_group_barrier(0x100, TM + TN, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, TM * TN, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, TM + TN, 0);
      }
      __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);
      if constexpr (DO_STAGE)
        __builtin_amdgcn_sched_group_barrier(0x200, 2 * (AL + WL), 0);
      if constexpr (DO_LOAD)
        __builtin_amdgcn_sched_group_barrier(0x020, AL + WL, 0);
      if constexpr (TM * TN > 1)
        __builtin_amdgcn_sched_group_barrier(0x008, TM * TN - 1, 0);
      sched_barrier();
      if constexpr (SPLIT_MODE == 1) fold_split();
    } else {
      v8bf af[TM], bf[TN];
      load_af(BUF, 0, af);
      load_bf(BUF, 0, bf);
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = mma(af[i], bf[j], acc[i][j]);
      fold_split();
      load_af(BUF, 1, af);
      load_bf(BUF, 1, bf);
      if constexpr (DO_STAGE) store_lds(NBUF);
      if constexpr (DO_LOAD) load_global(k_load);
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = mma(af[i], bf[j], acc[i][j]);
      fold_split();
    }
    if constexpr (DO_STAGE) lds_barrier();
  };

  for (int kt = 0; kt + 2 < nk; kt += 2) {
    tile_step(std::integral_constant<int, 0>{}, std::true_type{}, std::true_type{},
              (unsigned)(kt + 2) * BT_BK);
    tile_step(std::integral_constant<int, 1>{}, std::true_type{}, std::true_type{},
              (unsigned)(kt + 3) * BT_BK);
  }
  tile_step(std::integral_constant<int, 0>{}, std::true_type{}, std::false_type{}, 0u);
  tile_step(std::integral_constant<int, 1>{}, std::false_type{}, std::false_type{}, 0u);

  // The skinny kernel's store: lane l holds column (l & 15) of a tile and rows 8 (l >> 4) + e.
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int n = n0 + (wn * TN + j) * 16 + (lane & 15);
      const int mb = m0 + (wm * TM + i) * 16 + 8 * (lane >> 4);
      if (n < N) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int m = mb + e;
          if (m < M) {
            float v = 0.f;
            if constexpr (kHasSplit) v = tot[i][j][e];
            else v += acc[i][j][e];
            if constexpr (std::is_same<CT, float>::value) C[(size_t)m * LDC + n] = v;
            else C[(size_t)m * LDC + n] = (__hip_bfloat16)v;
          }
        }
      }
    }
}

}  // namespace

// Tile choice (1 = 128x128, 2 = 64x64, 3 = 64x128, 4 = 128x64):
//   - Narrow non-multiple-of-128 N (<= 320, e.g. N=132): BN=64 avoids wasted N padding FLOPs.
//   - Large grids (>= 192 128x128 blocks = >= 2 full 96-WG waves): 128x128 wins on 1.33 WMMA/DS
//     and minimal weight traffic.
//   - Medium grids where 64x128 reaches >= 48 blocks (e.g. M=4096 N=512 -> 256 blocks = 2.0 full
//     128-WG waves at 8 waves/SIMD, avoiding 128x128's 96+32 tail wave while keeping BN=128):
//     64x128 wins.
//   - Smaller grids fall back to 64x64 to fill the card.
int r4d_gemm_bf16_nt_tiled_arm(int M, int N) {
  const long long n128 = (N + 127ll) / 128, m128 = (M + 127ll) / 128;
  const long long n64  = (N + 63ll)  / 64,  m64  = (M + 63ll)  / 64;
  if (n64 * 64 < n128 * 128 && N <= 320) {
    return (n64 * m128 >= 64) ? 4 : 2;
  }
  const long long g128 = n128 * m128;
  if (g128 >= 192) return 1;
  if (n128 * m64 >= 48) return 3;
  return 2;
}

// `tile`: 1 = 128 x 128, 2 = 64 x 64, 3 = 64 x 128, 4 = 128 x 64 (M x N).
static int gemm_bf16_tiled_p(long a, long w, long c, int M, int K, int N, int SK, int tile,
                             long stream, long long lda, long long ldc, bool f32_c);
int r4d_gemm_bf16_nt_tiled(long a, long w, long c, int M, int K, int N, int SK, int tile,
                           long stream) {
  return gemm_bf16_tiled_p(a, w, c, M, K, N, SK, tile, stream, K, N, false);
}
/* `lda` / `ldc`: the rows' pitches in elements. A is staged in 16-byte chunks, so its pitch is a
 * multiple of 8. `f32_c`: the op's `y` is an f32 plane, so the kernel store is an f32 store. */
static int gemm_bf16_tiled_p(long a, long w, long c, int M, int K, int N, int SK, int tile,
                             long stream, long long lda, long long ldc, bool f32_c) {
  if (M < 1 || N < 1 || K < 64 || K % 64) return -1;
  if (lda < K || ldc < N || lda % 8 || ldc > INT32_MAX) return -1;
  if (SK < 1 || K % ((int64_t)SK * 16)) return -1;
  if (tile < 1 || tile > 4) return -1;
  // 32-bit element offsets: W whole, and A from each launch's base (a chunk of rows).
  if ((long long)N * K >= (1ll << 32)) return -1;
  const int spk = K / SK / 16;
  const int split_mode = (SK == 1) ? 0 : ((spk % 2 == 0) ? 1 : 2);
  const int spk_arg = (split_mode == 1) ? (spk / 2) : spk;
  const int bm = (tile == 1 || tile == 4) ? 128 : 64;
  const int bn = (tile == 1 || tile == 3) ? 128 : 64;
  const int chunk = r4d_bf16_gemm_chunk_rows_lda(M, N, K, lda, bm, bn);
  if (!chunk) return -1;
  dim3 block(256);
  auto Wp = (const unsigned short*)w;
  hipStream_t st = (hipStream_t)stream;
#define LAUNCH_S(WM, WN, TM, TN, SM)                                                               \
  do {                                                                                             \
    if (f32_c)                                                                                     \
      hipLaunchKernelGGL((r4d_gemm_bf16_nt_tiled_kernel<WM, WN, TM, TN, SM, float>), grid, block,  \
                         0, st, Ap, Wp, Cf, mm, K, N, spk_arg, (int)lda, (int)ldc);                \
    else                                                                                           \
      hipLaunchKernelGGL((r4d_gemm_bf16_nt_tiled_kernel<WM, WN, TM, TN, SM>), grid, block, 0, st,  \
                         Ap, Wp, Cb, mm, K, N, spk_arg, (int)lda, (int)ldc);                       \
  } while (0)
#define LAUNCH(WM, WN, TM, TN)                                                                     \
  do {                                                                                             \
    if (split_mode == 0) LAUNCH_S(WM, WN, TM, TN, 0);                                              \
    else if (split_mode == 1) LAUNCH_S(WM, WN, TM, TN, 1);                                         \
    else LAUNCH_S(WM, WN, TM, TN, 2);                                                              \
  } while (0)
  for (int64_t m0 = 0; m0 < M; m0 += chunk) {
    const int mm = (int)std::min<int64_t>(chunk, M - m0);
    const uint32_t gx = (uint32_t)((N + bn - 1) / bn);
    const uint32_t gy = (uint32_t)((mm + bm - 1) / bm);
    const uint64_t total_blks = (uint64_t)gx * (uint64_t)gy;
    const dim3 grid = (total_blks < (1ull << 30))
                          ? dim3(r4d_cliff_rows((uint32_t)total_blks, 1u, 8u), 1u, 1u)
                          : dim3(gx, gy, 1u);
    auto Ap = (const unsigned short*)a + m0 * lda;
    auto Cb = (__hip_bfloat16*)c + m0 * ldc;
    auto Cf = (float*)c + m0 * ldc;
    if (tile == 1)      LAUNCH(2, 4, 4, 2);
    else if (tile == 2) LAUNCH(2, 4, 2, 1);
    else if (tile == 3) LAUNCH(2, 4, 2, 2);
    else                LAUNCH(4, 2, 2, 2);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) return (int)e;
  }
#undef LAUNCH
#undef LAUNCH_S
  return 0;
}

// ============================================================== the plugin ABI entry point
extern "C" int r4d_rad_gemm_bf16_tiled(const RadArgs* a, RadStream s) {
  GemmOps g;
  int rc = gemm_ops(a, &g, 0, 0, /*pitched=*/1);
  if (rc != RAD_OK) return rc;
  /* Same contract as the skinny row (see r4d_gemm_bf16_nt_m64.hip): operands are read in their
   * declared dtypes, never reinterpreted. */
  if (g.a->dtype != RAD_BF16 || g.b->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
  if (g.y->dtype != RAD_BF16 && g.y->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
  const bool f32_c = g.y->dtype == RAD_F32;
  if (!r4d_bf16_gemm_chunk_rows(g.M, g.N, g.K, 64, 64)) return R4D_NO(RAD_E_SHAPE);
  if (g.lda % 8) return R4D_NO(RAD_E_STRIDE);
  // The skinny row's split rule with the same arguments keeps the two rows' outputs identical.
  Cfg c;
  rc = cfg_for(a, g.K, g.M, 16, BR_FLAT, &c, (g.N + 15) / 16);
  if (rc != RAD_OK) return rc;
  int tile = (int)r4d_geti_or(a, "tile", 0);
  if (tile == 0) tile = r4d_gemm_bf16_nt_tiled_arm((int)g.M, (int)g.N);
  const int e = gemm_bf16_tiled_p(r4d_addr(g.a), r4d_addr(g.b), r4d_addr(g.y), (int)g.M,
                                  (int)g.K, (int)g.N, c.sk, tile, (long)(uintptr_t)s, g.lda, g.ldc,
                                  f32_c);
  return e == 0 ? RAD_OK : R4D_NO(e < 0 ? RAD_E_SHAPE : RAD_E_DEVICE);
}
