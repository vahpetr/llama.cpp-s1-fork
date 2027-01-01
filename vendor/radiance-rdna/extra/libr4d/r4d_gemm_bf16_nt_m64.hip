// r4d_gemm_bf16_nt_m64.hip - r4d_gemm_bf16_nt_m64: skinny bf16 GEMM at any M, gfx1201.
//
// C[M,N] = A[M,K] @ W[N,K]^T, bf16 in and out, fp32 accumulate.
//
// General in M: MT row tiles per block, bounded grids with rebased row launches. The 64 is
// the registry band, not a kernel limit; the M <= 16 row forwards here too.
//
// A scalar kernel (one wave per output column, M accumulators) costs one weight load and M
// activation loads per 16 K, and cannot run above M=16. One wmma_f32_16x16x16 produces a whole
// 16x16 tile, so a 16-K step costs ceil(M/16) activation fragments and one weight fragment, with
// 8 VGPRs per lane of accumulator per tile.
//
// A block is WV column tiles x SK k-splits waves; each wave owns one 16-wide N tile over one
// contiguous K slice. Splits are reduced through LDS in wave order, so the result does not depend
// on scheduling. SK fills the machine when N is small (N=48 is three tiles).
//
// Fragment rows are clamped, not masked: rows past M or N re-read the last valid row and their
// results are never stored.
#include "r4d.h"
#include "r4d_gemm_args.h"
#include "r4d_bf16_gemm_rows.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_gdn_wmma.h"
#include "r4d_chain.h"
#include "r4d_bias_epi.h"
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <type_traits>

#define WAVE32 32

// A fragment from a base pointer plus a compile-time k step. With fragGo's 32-bit element offset,
// LLVM re-derives a 64-bit address per fragment per step (a b64 shift and a carry-in add pair); a
// constant step instead folds into the 13-bit immediate of global_load_b64 (32 bytes per k step,
// so eight fit).
//
// The pointer is explicitly global: a plain pointer held in an array across iterations becomes
// generic, so loads become flat_load_b64, which on gfx12 also increments dscnt and makes later LDS
// waits wait on HBM. The element is a scalar because HIP's vector structs cannot be assigned from
// an address-space-qualified source.
typedef __attribute__((address_space(1))) const unsigned long long* r4d_gu2;
typedef __attribute__((address_space(1))) const r4d_u32x4* r4d_gu4;

__device__ __forceinline__ v8bf fragU(r4d_gu2 p, int u) {
  union { unsigned long long w[2]; v8bf f; } x;
  x.w[0] = p[4 * u];
  x.w[1] = p[4 * u + 2];
  return x.f;
}

// 16-byte global load fragment path: lanes 0..15 read elements [0..7] and lanes 16..31 read
// [8..15] of each 16-element k-step in one global_load_b128, then a single v_permlanex16 swap
// redistributes halves to the exact WMMA fragment layout (bit-identical to fragU, half the VMEM
// load instructions). Requires 16-byte aligned base pointers and row stride % 8 == 0 (or M == 1).
__device__ __forceinline__ unsigned rowGo16(unsigned rowstride, int row0, int lim, int lane) {
  int r = row0 + (lane & 15);
  r = r < lim ? r : lim;
  return (unsigned)r * rowstride + 8u * (unsigned)(lane >> 4);
}

__device__ __forceinline__ v8bf frag_from_b128(r4d_u32x4 v, int h) {
  const uint32_t s0 = h ? v[0] : v[2];
  const uint32_t s1 = h ? v[1] : v[3];
  const uint32_t r0 = r4d_xor_lane_u32<16>(s0);
  const uint32_t r1 = r4d_xor_lane_u32<16>(s1);
  const r4d_u32x4 f = {
    h ? r0 : v[0],
    h ? r1 : v[1],
    h ? v[2] : r0,
    h ? v[3] : r1,
  };
  return __builtin_bit_cast(v8bf, f);
}

// The store of one reduced element. M64Store is the plain GEMM's: the language's float-to-bf16
// conversion on purpose (the header's f2bf rounds half away from zero), or f32 logits as summed.
struct M64Store {
  template <typename CT>
  __device__ __forceinline__ void operator()(CT* C, int m, int n, int LDC, float v) const {
    if constexpr (std::is_same<CT, float>::value) C[(size_t)m * LDC + n] = v;
    else C[(size_t)m * LDC + n] = (__hip_bfloat16)v;
  }
};
// gemm_nt_bias's store: C = res + act(sum + bias), libref's three roundings (r4d_bias_epi.h), so
// at the same sums it stores gemm_bf16_nt_bias_tiled's bits. `act` 0..6 (r4d_bias::act);
// `R` null for no residual (it may be C itself: the thread that stores an element reads it).
// Runtime, not template, parameters: the epilogue runs once an output element.
struct M64Bias {
  const void* bias;
  const unsigned short* R;
  int ldr, act, bf32;
  __device__ __forceinline__ void operator()(__hip_bfloat16* C, int m, int n, int LDC,
                                             float v) const {
    const float bv = bf32 ? r4d_bias::bias_at<true>(bias, (uint32_t)n)
                          : r4d_bias::bias_at<false>(bias, (uint32_t)n);
    unsigned short t = f32_to_bf16(v + bv);
    if (act != 0) {
      const float x = bf16_to_f32(t);
      float y = x;
      switch (act) {
      case 1: y = r4d_bias::act<1>(x); break;
      case 2: y = r4d_bias::act<2>(x); break;
      case 3: y = r4d_bias::act<3>(x); break;
      case 4: y = r4d_bias::act<4>(x); break;
      case 5: y = r4d_bias::act<5>(x); break;
      case 6: y = r4d_bias::act<6>(x); break;
      default: break;
      }
      t = f32_to_bf16(y);
    }
    if (R) {
      const unsigned short r = R[(size_t)m * ldr + n];
      t = f32_to_bf16(bf16_to_f32(r) + bf16_to_f32(t));
    }
    ((unsigned short*)C)[(size_t)m * LDC + n] = t;
  }
};

// MT = row tiles per block, held as MT v8f accumulators (8 VGPRs each); grid.y covers the rest.
// More amortises each weight fragment, fewer puts more blocks on the machine, so MT is tunable.
// KU is the k-step unroll; see the loop.
constexpr int KU = 8;
// CHAIN brackets the body with the chained launch's wait and add (r4d_chain.h); no block returns
// early. r4d_gemm_bf16_nt_m64_kernel and r4dchain_gemm_bf16_nt_m64 below wrap it.
template <int MT, bool CHAIN, typename CT = __hip_bfloat16, typename Epi = M64Store>
__device__ __forceinline__ void r4d_gemm_bf16_nt_m64_body(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    CT* C, int M, int K, int N, int WV, int SK, int LDA, int LDC, int GX, Epi epi = Epi{}) {
  // C is not __restrict__: the bias form's residual may be C itself.
  if (CHAIN) r4d_chain_wait_vec();
  /* 1D flattened grid (gx * gy): avoids reading blockIdx.y (TTMP7 on gfx12, where LLVM omits
   * the 16-bit mask when blockIdx.z is unused and CWSR trap state can leak into upper bits). */
  const uint32_t bid = blockIdx.x;
  const uint32_t by = bid / (uint32_t)GX;
  const uint32_t bx = bid - by * (uint32_t)GX;
  if constexpr (!CHAIN) {
    // Unchained launches may pad gy or gx past the 2048-wave cliff (r4d_cliff_rows).
    if ((long)by * MT * 16 >= M || (long)bx * WV * 16 >= N) return;
  }
  extern __shared__ float red[];              // WV*SK*256 floats: one 16x16 tile per (column, split)
  const int tid = (int)threadIdx.x, lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int col_local = wave / SK, ksplit = wave % SK;
  const int nt = (int)bx * WV + col_local;
  const int n0 = nt * 16;
  const int mt0 = (int)by * MT;
  const int Ks = K / SK, ksteps = Ks / 16, kbase = ksplit * Ks;

  v8f acc[MT];
#pragma unroll
  for (int i = 0; i < MT; i++) acc[i] = (v8f)(0.f);

  // Unrolled 16-byte load path (two-stage software-pipelined) for multi-tile M (MT >= 2) when A
  // and W are 16-byte aligned and A's row stride preserves 16-byte alignment; MT == 1 (decode
  // M <= 16) keeps the lower-VGPR 8-byte fragU loop with zero lane-shuffle overhead.
  if (n0 < N) {
    const bool fast16 = (MT >= 2) && (((uintptr_t)A & 15u) == 0u) &&
                        (((uintptr_t)W & 15u) == 0u) && (M == 1 || (LDA & 7) == 0);
    if (fast16) {
      constexpr int KB = (MT <= 2) ? 2 : 1;
      const int h = lane >> 4;
      const unsigned woff16 = rowGo16((unsigned)K, n0, N - 1, lane) + (unsigned)kbase;
      unsigned aoff16[MT];
#pragma unroll
      for (int i = 0; i < MT; i++)
        aoff16[i] = rowGo16((unsigned)LDA, (mt0 + i) * 16, M - 1, lane) + (unsigned)kbase;
      r4d_gu4 pw4 = (r4d_gu4)(const r4d_u32x4*)(W + woff16);
      r4d_gu4 pa4[MT];
#pragma unroll
      for (int i = 0; i < MT; i++) pa4[i] = (r4d_gu4)(const r4d_u32x4*)(A + aoff16[i]);

      auto load_blk = [&](int step_off, r4d_u32x4 (&wb)[KB], r4d_u32x4 (&ab)[MT][KB])
          __attribute__((always_inline)) {
#pragma unroll
        for (int u = 0; u < KB; ++u) {
          wb[u] = pw4[2 * (step_off + u)];
#pragma unroll
          for (int i = 0; i < MT; ++i) ab[i][u] = pa4[i][2 * (step_off + u)];
        }
      };
      auto mma_blk = [&](const r4d_u32x4 (&wb)[KB], const r4d_u32x4 (&ab)[MT][KB])
          __attribute__((always_inline)) {
#pragma unroll
        for (int u = 0; u < KB; ++u) {
          const v8bf b = frag_from_b128(wb[u], h);
#pragma unroll
          for (int i = 0; i < MT; ++i) acc[i] = mma(frag_from_b128(ab[i][u], h), b, acc[i]);
        }
      };

      int s = 0;
      if (ksteps >= KB) {
        r4d_u32x4 cw[KB], nw[KB], ca[MT][KB], na[MT][KB];
        load_blk(0, cw, ca);
        pw4 += KB * 2;
#pragma unroll
        for (int i = 0; i < MT; ++i) pa4[i] += KB * 2;
        s = KB;
        for (; s + 2 * KB <= ksteps; s += 2 * KB) {
          load_blk(0, nw, na);
          mma_blk(cw, ca);
          __builtin_amdgcn_sched_group_barrier(0x020, (1 + MT) * KB, 0);
          __builtin_amdgcn_sched_group_barrier(0x008, MT * KB, 0);
          load_blk(KB, cw, ca);
          mma_blk(nw, na);
          __builtin_amdgcn_sched_group_barrier(0x020, (1 + MT) * KB, 0);
          __builtin_amdgcn_sched_group_barrier(0x008, MT * KB, 0);
          pw4 += 4 * KB;
#pragma unroll
          for (int i = 0; i < MT; ++i) pa4[i] += 4 * KB;
        }
        if (s + KB <= ksteps) {
          load_blk(0, nw, na);
          mma_blk(cw, ca);
#pragma unroll
          for (int u = 0; u < KB; ++u) {
            cw[u] = nw[u];
#pragma unroll
            for (int i = 0; i < MT; ++i) ca[i][u] = na[i][u];
          }
          pw4 += 2 * KB;
#pragma unroll
          for (int i = 0; i < MT; ++i) pa4[i] += 2 * KB;
          s += KB;
        }
        mma_blk(cw, ca);
      }
      for (; s < ksteps; ++s) {
        const v8bf b = frag_from_b128(pw4[0], h);
        pw4 += 2;
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          acc[i] = mma(frag_from_b128(pa4[i][0], h), b, acc[i]);
          pa4[i] += 2;
        }
      }
    } else {
      unsigned woff = rowGo((unsigned)K, n0, N - 1, lane) + (unsigned)kbase;
      unsigned aoff[MT];
#pragma unroll
      for (int i = 0; i < MT; i++)
        aoff[i] = rowGo((unsigned)LDA, (mt0 + i) * 16, M - 1, lane) + (unsigned)kbase;
      r4d_gu2 pw = (r4d_gu2)(const unsigned long long*)(W + woff);
      r4d_gu2 pa[MT];
#pragma unroll
      for (int i = 0; i < MT; i++) pa[i] = (r4d_gu2)(const unsigned long long*)(A + aoff[i]);
      int s = 0;
      for (; s + KU <= ksteps; s += KU) {
#pragma unroll
        for (int u = 0; u < KU; u++) {
          const v8bf b = fragU(pw, u);
#pragma unroll
          for (int i = 0; i < MT; i++) acc[i] = mma(fragU(pa[i], u), b, acc[i]);
        }
        pw += KU * 4;
#pragma unroll
        for (int i = 0; i < MT; i++) pa[i] += KU * 4;
      }
      for (; s < ksteps; s++) {
        const v8bf b = fragU(pw, 0);
        pw += 4;
#pragma unroll
        for (int i = 0; i < MT; i++) {
          acc[i] = mma(fragU(pa[i], 0), b, acc[i]);
          pa[i] += 4;
        }
      }
    }
  }

  // SK == 1 needs no cross-wave reduction: store directly from registers with zero LDS/barriers.
  // SK > 1 reduces one row tile at a time in LDS (conflict-free) using lds_barrier to avoid
  // global_inv cache flushes and skips out-of-bounds rows when M < 16.
  if (SK == 1) {
    const int n = n0 + (lane & 15);
    if (n < N) {
      const int mb0 = mt0 * 16 + 8 * (lane >> 4);
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const int mb = mb0 + i * 16;
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const int m = mb + e;
          if (m < M) epi(C, m, n, LDC, 0.f + acc[i][e]);
        }
      }
    }
  } else {
    const int slot = (col_local * SK + ksplit) * 256;
    const int nthreads = WV * SK * WAVE32;
    const int m_lane0 = 8 * (lane >> 4);
#pragma unroll
    for (int i = 0; i < MT; i++) {
      if (i > 0) lds_barrier();
      const int mrem = M - (mt0 + i) * 16;
      if (mrem >= 16) {
#pragma unroll
        for (int e = 0; e < 8; e++) red[slot + e * WAVE32 + lane] = acc[i][e];  // conflict-free
      } else if (m_lane0 < mrem) {
#pragma unroll
        for (int e = 0; e < 8; e++)
          if (m_lane0 + e < mrem) red[slot + e * WAVE32 + lane] = acc[i][e];
      }
      lds_barrier();
      for (int idx = tid; idx < WV * 256; idx += nthreads) {
        const int col = idx >> 8, off = idx & 255;
        const int l = off & 31;
        const int n = ((int)bx * WV + col) * 16 + (l & 15);
        const int m = (mt0 + i) * 16 + 8 * (l >> 4) + (off >> 5);
        if (n < N && m < M) {
          float v = 0.f;
          for (int s = 0; s < SK; s++) v += red[(col * SK + s) * 256 + off];
          epi(C, m, n, LDC, v);
        }
      }
    }
  }
  if (CHAIN) r4d_chain_done();
}

template <int MT>
__global__ __launch_bounds__(1024) void r4d_gemm_bf16_nt_m64_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int WV, int SK, int LDA, int LDC, int GX) {
  r4d_gemm_bf16_nt_m64_body<MT, false>(A, W, C, M, K, N, WV, SK, LDA, LDC, GX);
}
template <int MT>
__global__ __launch_bounds__(1024) void r4dchain_gemm_bf16_nt_m64(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int WV, int SK, int LDA, int LDC, int GX) {
  r4d_gemm_bf16_nt_m64_body<MT, true>(A, W, C, M, K, N, WV, SK, LDA, LDC, GX);
}
/* The f32-output forms: an op whose `y` is an f32 plane (the Raon RDA's beta/delta/decay_low,
 * which rda_v_scale reads in f32 while kda_update reads a bf16 rounding of them) gets an f32
 * store, exactly like r4d_logits_wmma_kernel below. Launching the bf16 store over an f32 plane
 * fills only the first half of the buffer and the consumer reads the untouched rest. */
template <int MT>
__global__ __launch_bounds__(1024) void r4d_gemm_bf16_nt_m64_kernel_f(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    float* __restrict__ C, int M, int K, int N, int WV, int SK, int LDA, int LDC, int GX) {
  r4d_gemm_bf16_nt_m64_body<MT, false, float>(A, W, C, M, K, N, WV, SK, LDA, LDC, GX);
}
template <int MT>
__global__ __launch_bounds__(1024) void r4dchain_gemm_bf16_nt_m64_f(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    float* __restrict__ C, int M, int K, int N, int WV, int SK, int LDA, int LDC, int GX) {
  r4d_gemm_bf16_nt_m64_body<MT, true, float>(A, W, C, M, K, N, WV, SK, LDA, LDC, GX);
}

// Narrow-N multi-column-per-wave kernel (MT == 1, NPW in 2..4, 16-byte aligned A/W): each wave
// owns all NPW 16-column N-tiles for its 16-row activation strip and K-slice, reading A once
// via 16-byte loads instead of NPW times across separate blocks while preserving the exact SK
// summation order and bit-identical bf16 stores.
template <int NPW>
__global__ __launch_bounds__(1024) void r4d_gemm_bf16_nt_m64_narrow_n_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int SK, int LDA, int LDC) {
  if ((long)blockIdx.x * 16 >= M) return;
  extern __shared__ float red[];
  const int tid = (int)threadIdx.x, lane = tid & 31;
  const int ksplit = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int mt0 = (int)blockIdx.x;
  const int Ks = K / SK, ksteps = Ks / 16, kbase = ksplit * Ks;
  const int h = lane >> 4;

  v8f acc[NPW];
#pragma unroll
  for (int p = 0; p < NPW; ++p) acc[p] = (v8f)(0.f);

  const unsigned aoff16 = rowGo16((unsigned)LDA, mt0 * 16, M - 1, lane) + (unsigned)kbase;
  r4d_gu4 pa4 = (r4d_gu4)(const r4d_u32x4*)(A + aoff16);
  r4d_gu4 pw4[NPW];
#pragma unroll
  for (int p = 0; p < NPW; ++p) {
    const unsigned woff16 = rowGo16((unsigned)K, p * 16, N - 1, lane) + (unsigned)kbase;
    pw4[p] = (r4d_gu4)(const r4d_u32x4*)(W + woff16);
  }

  constexpr int KB = (NPW <= 3) ? 2 : 1;
  auto load_blk = [&](int step_off, r4d_u32x4 (&ab)[KB], r4d_u32x4 (&wb)[NPW][KB])
      __attribute__((always_inline)) {
#pragma unroll
    for (int u = 0; u < KB; ++u) {
      ab[u] = pa4[2 * (step_off + u)];
#pragma unroll
      for (int p = 0; p < NPW; ++p) wb[p][u] = pw4[p][2 * (step_off + u)];
    }
  };
  auto mma_blk = [&](const r4d_u32x4 (&ab)[KB], const r4d_u32x4 (&wb)[NPW][KB])
      __attribute__((always_inline)) {
#pragma unroll
    for (int u = 0; u < KB; ++u) {
      const v8bf af = frag_from_b128(ab[u], h);
#pragma unroll
      for (int p = 0; p < NPW; ++p) acc[p] = mma(af, frag_from_b128(wb[p][u], h), acc[p]);
    }
  };

  int s = 0;
  if (ksteps >= KB) {
    r4d_u32x4 ca[KB], na[KB], cw[NPW][KB], nw[NPW][KB];
    load_blk(0, ca, cw);
    pa4 += KB * 2;
#pragma unroll
    for (int p = 0; p < NPW; ++p) pw4[p] += KB * 2;
    s = KB;
    for (; s + 2 * KB <= ksteps; s += 2 * KB) {
      load_blk(0, na, nw);
      mma_blk(ca, cw);
      __builtin_amdgcn_sched_group_barrier(0x020, (1 + NPW) * KB, 0);
      __builtin_amdgcn_sched_group_barrier(0x008, NPW * KB, 0);
      load_blk(KB, ca, cw);
      mma_blk(na, nw);
      __builtin_amdgcn_sched_group_barrier(0x020, (1 + NPW) * KB, 0);
      __builtin_amdgcn_sched_group_barrier(0x008, NPW * KB, 0);
      pa4 += 4 * KB;
#pragma unroll
      for (int p = 0; p < NPW; ++p) pw4[p] += 4 * KB;
    }
    if (s + KB <= ksteps) {
      load_blk(0, na, nw);
      mma_blk(ca, cw);
#pragma unroll
      for (int u = 0; u < KB; ++u) {
        ca[u] = na[u];
#pragma unroll
        for (int p = 0; p < NPW; ++p) cw[p][u] = nw[p][u];
      }
      pa4 += 2 * KB;
#pragma unroll
      for (int p = 0; p < NPW; ++p) pw4[p] += 2 * KB;
      s += KB;
    }
    mma_blk(ca, cw);
  }
  for (; s < ksteps; ++s) {
    const v8bf af = frag_from_b128(pa4[0], h);
    pa4 += 2;
#pragma unroll
    for (int p = 0; p < NPW; ++p) {
      acc[p] = mma(af, frag_from_b128(pw4[p][0], h), acc[p]);
      pw4[p] += 2;
    }
  }

  if (SK == 1) {
    const int mb = mt0 * 16 + 8 * h;
#pragma unroll
    for (int p = 0; p < NPW; ++p) {
      const int n = p * 16 + (lane & 15);
      if (n < N) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int m = mb + e;
          if (m < M) C[(size_t)m * LDC + n] = (__hip_bfloat16)(0.f + acc[p][e]);
        }
      }
    }
  } else {
    const int slot = ksplit * 256;
    const int nthreads = SK * WAVE32;
    const int mrem = M - mt0 * 16;
    const int m_lane0 = 8 * h;
#pragma unroll
    for (int p = 0; p < NPW; ++p) {
      if (p > 0) lds_barrier();
      if (mrem >= 16) {
#pragma unroll
        for (int e = 0; e < 8; ++e) red[slot + e * WAVE32 + lane] = acc[p][e];
      } else if (m_lane0 < mrem) {
#pragma unroll
        for (int e = 0; e < 8; ++e)
          if (m_lane0 + e < mrem) red[slot + e * WAVE32 + lane] = acc[p][e];
      }
      lds_barrier();
      for (int idx = tid; idx < 256; idx += nthreads) {
        const int l = idx & 31;
        const int n = p * 16 + (l & 15);
        const int m = mt0 * 16 + 8 * (l >> 4) + (idx >> 5);
        if (n < N && m < M) {
          float v = 0.f;
          for (int k = 0; k < SK; ++k) v += red[k * 256 + idx];
          C[(size_t)m * LDC + n] = (__hip_bfloat16)v;
        }
      }
    }
  }
}

static inline dim3 m64_cliff_grid(uint32_t gx, uint32_t gy, uint32_t wpb, bool chain) {
  if (chain) return dim3(gx, gy);
  auto clear = [&](uint32_t x, uint32_t y) {
    const uint64_t w = (uint64_t)x * y * wpb % kR4dCliffWaves;
    return w != 0 && w <= kR4dCliffWaves - kR4dCliffWindow;
  };
  if (clear(gx, gy)) return dim3(gx, gy);
  if (gy > 1u && gy < 65535u) {
    const uint32_t cy = r4d_cliff_rows(gy, gx, wpb);
    if (cy <= 65535u && clear(gx, cy)) return dim3(gx, cy);
  }
  const uint32_t cx = r4d_cliff_rows(gx, gy, wpb);
  if (cx >= gx && cx - gx <= 8u && clear(cx, gy)) return dim3(cx, gy);
  return dim3(gx, gy);
}

// grid = ceil(ceil(N/16)/WV) x ceil(ceil(M/16)/MB) blocks; block = WV*SK waves. MT = MB is
// compile-time so the accumulators are sized exactly.
static void gemm_bf16_m64_launch(long a, long w, long c, int M, int K, int N, int WV, int SK,
                                 int MB, long stream, bool chain, long long lda, long long ldc,
                                 bool f32_c);
void r4d_gemm_bf16_nt_m64(long a, long w, long c, int M, int K, int N, int WV, int SK, int MB,
                          long stream) {
  gemm_bf16_m64_launch(a, w, c, M, K, N, WV, SK, MB, stream, false, K, N, false);
}
/* `chain`: the chained form (r4d_rad_gemm_bf16_m64 passes the row's parameter; M <= 64 always). */
/* `lda` / `ldc`: the rows' pitches in elements (K and N for contiguous planes). A's fragments are
 * 8-byte loads, so its pitch is a multiple of 4; its offsets are 32-bit from each launch's base,
 * so a launch takes at most 2^32 / lda rows (r4d_bf16_gemm_chunk_rows_lda). */
static void gemm_bf16_m64_launch(long a, long w, long c, int M, int K, int N, int WV, int SK,
                                 int MB, long stream, bool chain, long long lda, long long ldc,
                                 bool f32_c) {
  if (M < 1) throw std::runtime_error("r4d gemm_bf16_nt_m64: M out of range");
  if (lda < K || ldc < N || lda % 4 || ldc > INT32_MAX)
    throw std::runtime_error("r4d gemm_bf16_nt_m64: row pitch unsupported");
  if (WV < 1 || SK < 1 || (int64_t)WV * SK > 1024 / WAVE32)
    throw std::runtime_error("r4d gemm_bf16_nt_m64: invalid threads/block");
  if (K % ((int64_t)SK * 16))
    throw std::runtime_error("r4d gemm_bf16_nt_m64: K must be divisible by SK*16");
  if (MB < 1 || MB > 4) throw std::runtime_error("r4d gemm_bf16_nt_m64: MB must be 1..4");
  const int chunk = r4d_bf16_gemm_chunk_rows_lda(M, N, K, lda, MB * 16, WV * 16);
  if (!chunk) throw std::runtime_error("r4d gemm_bf16_nt_m64: invalid dimensions or weight span");
  // A chained op must publish one completion, not one per rebased launch. Existing chained
  // decode shapes (M <= 64) fit one launch; do not silently change their synchronization law.
  if (chain && chunk < M)
    throw std::runtime_error("r4d gemm_bf16_nt_m64: chained rows need one launch");
  const int ntiles = (N + 15) / 16;
  dim3 block(WV * SK * WAVE32);
  size_t smem = (SK > 1) ? (size_t)WV * SK * 256 * sizeof(float) : 0;
  auto Wp = (const unsigned short*)w;
  hipStream_t st = (hipStream_t)stream;
#define LAUNCH(MT)                                                                                 \
  do {                                                                                             \
    if (f32_c)                                                                                     \
      hipLaunchKernelGGL(                                                                          \
          (chain ? r4dchain_gemm_bf16_nt_m64_f<MT> : r4d_gemm_bf16_nt_m64_kernel_f<MT>),           \
          grid, block, smem, st, Ap, Wp, Cf, mm, K, N, WV, SK, (int)lda, (int)ldc, gx);            \
    else                                                                                           \
      hipLaunchKernelGGL(                                                                          \
          (chain ? r4dchain_gemm_bf16_nt_m64<MT> : r4d_gemm_bf16_nt_m64_kernel<MT>),               \
          grid, block, smem, st, Ap, Wp, Cb, mm, K, N, WV, SK, (int)lda, (int)ldc, gx);            \
  } while (0)
  for (int64_t m0 = 0; m0 < M; m0 += chunk) {
    const int mm = (int)std::min<int64_t>(chunk, M - m0), mtiles = (mm + 15) / 16;
    auto Ap = (const unsigned short*)a + m0 * lda;
    auto Cb = (__hip_bfloat16*)c + m0 * ldc;
    auto Cf = (float*)c + m0 * ldc;
    if (!chain && !f32_c && MB == 1 && WV == 1 && ntiles >= 2 && ntiles <= 4 && mm >= 64 &&
        (((uintptr_t)Ap & 15u) == 0u) && (((uintptr_t)Wp & 15u) == 0u) && ((lda & 7) == 0)) {
      const dim3 ngrid2 = m64_cliff_grid((uint32_t)mtiles, 1u, (uint32_t)SK, false);
      const dim3 ngrid(ngrid2.x);
      const RadStream rst = (RadStream)(uintptr_t)stream;
      int rc = RAD_OK;
      if (ntiles == 2)
        rc = R4D_EMIT(rst, r4d_gemm_bf16_nt_m64_narrow_n_kernel<2>, ngrid, block, smem, Ap, Wp, Cb,
                      mm, K, N, SK, (int)lda, (int)ldc);
      else if (ntiles == 3)
        rc = R4D_EMIT(rst, r4d_gemm_bf16_nt_m64_narrow_n_kernel<3>, ngrid, block, smem, Ap, Wp, Cb,
                      mm, K, N, SK, (int)lda, (int)ldc);
      else
        rc = R4D_EMIT(rst, r4d_gemm_bf16_nt_m64_narrow_n_kernel<4>, ngrid, block, smem, Ap, Wp, Cb,
                      mm, K, N, SK, (int)lda, (int)ldc);
      if (rc != RAD_OK) throw std::runtime_error("r4d gemm_bf16_nt_m64: narrow_n emit failed");
      const hipError_t e = hipGetLastError();
      if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
      continue;
    }
    const dim3 g2d = m64_cliff_grid((uint32_t)((ntiles + WV - 1) / WV),
                                    (uint32_t)((mtiles + MB - 1) / MB),
                                    (uint32_t)(WV * SK), chain);
    const dim3 grid(g2d.x * g2d.y);
    const int gx = (int)g2d.x;
    switch (MB) {
    case 1:
      LAUNCH(1);
      break;
    case 2:
      LAUNCH(2);
      break;
    case 3:
      LAUNCH(3);
      break;
    case 4:
      LAUNCH(4);
      break;
    default:
      throw std::runtime_error("r4d gemm_bf16_nt_m64: MB unsupported");
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
  }
#undef LAUNCH
}


// ---- f32-output form for the lm_head at verify/draft row counts (17 <= M <= 64) -----------------
// logits_gemm_bf16 runs one workgroup a vocabulary column at any M (r4d_model_bf16.hip), which at
// M = 56..64 reads the head once per row group and runs far from its bandwidth bound. This is the
// same WMMA body with an f32 store: a wave owns a 16-column tile, the weight fragment is reused over
// the MT row tiles, SK = 1 so there is no split reduction. The summation order differs from the
// scalar kernel (not byte-identical), so the row is off by default (see R4D_PRIO_LOGITS_WMMA).
template <int MT>
__global__ __launch_bounds__(1024) void r4d_logits_wmma_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    float* __restrict__ C, int M, int K, int N, int WV, int SK, int GX) {
  r4d_gemm_bf16_nt_m64_body<MT, false, float>(A, W, C, M, K, N, WV, SK, K, N, GX);
}
extern "C" int r4d_logits_gemm_bf16_wmma(long a, long w, long c, int M, int K, int N, int a_ld,
                                         int c_ld, long stream) {
  if (!a || !w || !c) return -1;
  if (M < 17 || M > 64 || K <= 0 || N <= 0) return -2;
  if (K % 16) return -3;
  if ((long)N * K > 0xFFFFFFFFL) return -3;      // the weight offset is 32-bit unsigned
  if ((a_ld && a_ld != K) || (c_ld && c_ld != N)) return -3;   // dense rows only
  const int WV = 8, SK = 1, MT = (M + 15) / 16;
  const int ntiles = (N + 15) / 16;
  const dim3 g2d = m64_cliff_grid((uint32_t)((ntiles + WV - 1) / WV), 1u, (uint32_t)(WV * SK),
                                  false);
  const dim3 grid(g2d.x * g2d.y);
  const int gx = (int)g2d.x;
  dim3 block(WV * SK * WAVE32);
  const size_t smem = 0;
  auto Ap = (const unsigned short*)a;
  auto Wp = (const unsigned short*)w;
  auto Cp = (float*)c;
  hipStream_t st = (hipStream_t)stream;
  switch (MT) {
  case 2: hipLaunchKernelGGL(r4d_logits_wmma_kernel<2>, grid, block, smem, st, Ap, Wp, Cp, M, K, N, WV, SK, gx); break;
  case 3: hipLaunchKernelGGL(r4d_logits_wmma_kernel<3>, grid, block, smem, st, Ap, Wp, Cp, M, K, N, WV, SK, gx); break;
  default: hipLaunchKernelGGL(r4d_logits_wmma_kernel<4>, grid, block, smem, st, Ap, Wp, Cp, M, K, N, WV, SK, gx); break;
  }
  return hipGetLastError() == hipSuccess ? 0 : -4;
}

int r4d_gemm_bf16_nt_m64_max_m(void) {
  return INT_MAX;
}

// ============================================================== the plugin ABI entry points
//
// The operand reader and the split law are in r4d_gemm_args.h; see libr4d/r4d_args.h.
extern "C" int r4d_rad_gemm_bf16_m64(const RadArgs* a, RadStream s) {
    GemmOps g;
    int rc = gemm_ops(a, &g, 0, 0, /*pitched=*/1);
    if (rc != RAD_OK) return rc;
    /* The row's contract is "bf16 A / W / C" — honour operand dtypes instead of reinterpreting
     * them. A bf16 store into an f32 plane fills only the plane's first half, and reading an f32
     * plane as bf16 pairs indexes the wrong elements: the consumer then computes from bytes no
     * kernel ever wrote. (Raon RDA beta/delta/decay_low: the prefill-NaN source.) */
    if (g.a->dtype != RAD_BF16 || g.b->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (g.y->dtype != RAD_BF16 && g.y->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    const bool f32_c = g.y->dtype == RAD_F32;
    if (!r4d_bf16_gemm_chunk_rows(g.M, g.N, g.K, 16, 16)) return R4D_NO(RAD_E_SHAPE);
    if (g.lda % 4 || g.ldc > INT32_MAX) return R4D_NO(RAD_E_STRIDE);
    Cfg c;
    rc = cfg_for(a, g.K, g.M, 16, BR_FLAT, &c, (g.N + 15) / 16);  /* "K divisible by SK*16" */
    if (rc != RAD_OK) return rc;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    if (chain && r4d_bf16_gemm_chunk_rows_lda(g.M, g.N, g.K, g.lda, c.mb * 16, c.wv * 16) < g.M)
      return R4D_NO(RAD_E_UNSUPPORTED);
    R4D_TRY("gemm_bf16_nt_m64",
        gemm_bf16_m64_launch(r4d_addr(g.a), r4d_addr(g.b), r4d_addr(g.y),
                             (int)g.M, (int)g.K, (int)g.N, c.wv, c.sk, c.mb,
                             (long)(uintptr_t)s, chain, g.lda, g.ldc, f32_c));
    return RAD_OK;
}


// logits_gemm_bf16_wmma: the operand checks of r4d_rad_logits_gemm (r4d_model_bf16.hip), the band
// 17..64 and dense rows, then the f32-output WMMA form.
extern "C" int r4d_rad_logits_gemm_wmma(const RadArgs* a, RadStream s) {
    const RadTensor* x = r4d_opt(a, 0);
    const RadTensor* w = r4d_opt(a, 1);
    const RadTensor* y = r4d_opt(a, 2);
    if (!x || !w || !y) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || w->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (y->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(w)) return R4D_NO(RAD_E_STRIDE);
    const long long n_vocab = r4d_geti_or(a, "n_vocab", r4d_dim(w, 0));
    const long long n_embd  = r4d_geti_or(a, "n_embd", r4d_dim(w, 1));
    if (n_vocab <= 0 || n_embd <= 0 || n_embd % 16) return R4D_NO(RAD_E_SHAPE);
    if (w->rank != 2 || w->shape[0] != n_vocab || w->shape[1] != n_embd) return R4D_NO(RAD_E_SHAPE);
    /* The launcher's weight offset is 32-bit unsigned: refuse here so the row falls through. */
    if (n_vocab * n_embd > 0xFFFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = r4d_rows_pitch(x, n_embd, &M);
    const long long y_ld = r4d_rows_pitch(y, n_vocab, &My);
    if (x_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M < 17 || M > 64 || My < M) return R4D_NO(RAD_E_SHAPE);
    if (x_ld != n_embd || y_ld != n_vocab) return R4D_NO(RAD_E_STRIDE);
    if (!r4d_aligned(x->data, 16) || !r4d_aligned(w->data, 16)) return R4D_NO(RAD_E_ALIGN);
    return r4d_logits_gemm_bf16_wmma(r4d_addr(x), r4d_addr(w), r4d_addr(y), (int)M, (int)n_embd,
                                     (int)n_vocab, 0, 0, (long)(uintptr_t)s) == 0 ? RAD_OK
                                                                                  : RAD_E_DEVICE;
}


// ============================================================== gemm_nt_bias at decode heights
//
// gemm_bf16_nt_bias_tiled's op (C = res + act(A @ W^T + bias)) on this file's skinny body: the
// WMMA sequence, split and reduction of gemm_bf16_nt_m64 at the same wv, sk and mb, with the
// biased store (M64Bias). The tiled kernel stages 64 x 64 tiles with no split, so at a few rows it
// puts a handful of blocks on the card (Ming-3.0-tts's flow head, N = 1024, K = 4096, M = 24: 16
// blocks, 264 GB/s); this one spreads N tiles and K splits over it. Its sums differ from the
// tiled kernel's only in order, its stores round as the tiled kernel's do.
template <int MT>
__global__ __launch_bounds__(1024) void r4d_gemm_bf16_nt_bias_m64_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* C, int M, int K, int N, int WV, int SK, int LDA, int LDC, int GX, M64Bias epi) {
  r4d_gemm_bf16_nt_m64_body<MT, false, __hip_bfloat16, M64Bias>(A, W, C, M, K, N, WV, SK, LDA,
                                                                 LDC, GX, epi);
}
template <int MT>
__global__ __launch_bounds__(1024) void r4dchain_gemm_bf16_nt_bias_m64(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* C, int M, int K, int N, int WV, int SK, int LDA, int LDC, int GX, M64Bias epi) {
  r4d_gemm_bf16_nt_m64_body<MT, true, __hip_bfloat16, M64Bias>(A, W, C, M, K, N, WV, SK, LDA,
                                                                LDC, GX, epi);
}

static void gemm_bf16_bias_m64_launch(long a, long w, long c, int M, int K, int N, int WV, int SK,
                                      int MB, long stream, bool chain, long long lda,
                                      long long ldc, M64Bias epi) {
  if (M < 1) throw std::runtime_error("r4d gemm_bf16_nt_bias_m64: M out of range");
  if (lda < K || ldc < N || lda % 4 || ldc > INT32_MAX || (epi.R && epi.ldr < N))
    throw std::runtime_error("r4d gemm_bf16_nt_bias_m64: row pitch unsupported");
  if (WV < 1 || SK < 1 || (int64_t)WV * SK > 1024 / WAVE32)
    throw std::runtime_error("r4d gemm_bf16_nt_bias_m64: invalid threads/block");
  if (K % ((int64_t)SK * 16))
    throw std::runtime_error("r4d gemm_bf16_nt_bias_m64: K must be divisible by SK*16");
  if (MB < 1 || MB > 4) throw std::runtime_error("r4d gemm_bf16_nt_bias_m64: MB must be 1..4");
  const int chunk = r4d_bf16_gemm_chunk_rows_lda(M, N, K, lda, MB * 16, WV * 16);
  if (!chunk) throw std::runtime_error("r4d gemm_bf16_nt_bias_m64: invalid dimensions");
  if (chain && chunk < M)
    throw std::runtime_error("r4d gemm_bf16_nt_bias_m64: chained rows need one launch");
  const int ntiles = (N + 15) / 16;
  dim3 block(WV * SK * WAVE32);
  const size_t smem = (SK > 1) ? (size_t)WV * SK * 256 * sizeof(float) : 0;
  auto Wp = (const unsigned short*)w;
  hipStream_t st = (hipStream_t)stream;
  for (int64_t m0 = 0; m0 < M; m0 += chunk) {
    const int mm = (int)std::min<int64_t>(chunk, M - m0), mtiles = (mm + 15) / 16;
    const dim3 g2d = m64_cliff_grid((uint32_t)((ntiles + WV - 1) / WV),
                                    (uint32_t)((mtiles + MB - 1) / MB),
                                    (uint32_t)(WV * SK), chain);
    const dim3 grid(g2d.x * g2d.y);
    const int gx = (int)g2d.x;
    auto Ap = (const unsigned short*)a + m0 * lda;
    auto Cp = (__hip_bfloat16*)c + m0 * ldc;
    M64Bias e = epi;
    if (e.R) e.R += m0 * e.ldr;
#define LAUNCH(MT)                                                                                 \
    hipLaunchKernelGGL((chain ? r4dchain_gemm_bf16_nt_bias_m64<MT>                                 \
                              : r4d_gemm_bf16_nt_bias_m64_kernel<MT>),                             \
                       grid, block, smem, st, Ap, Wp, Cp, mm, K, N, WV, SK, (int)lda, (int)ldc, gx, e)
    switch (MB) {
    case 1: LAUNCH(1); break;
    case 2: LAUNCH(2); break;
    case 3: LAUNCH(3); break;
    default: LAUNCH(4); break;
    }
#undef LAUNCH
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) throw std::runtime_error(hipGetErrorString(err));
  }
}

/* This row's own law for the axes left untuned (cfg_for's is the decode GEMMs'): its callers are
 * wide, cold weights at one or two row tiles, where cfg_for's split and one block a row tile
 * leave the card short of loads in flight.
 *
 *   sk  the largest ladder split with at most kBiasWaves waves (N tiles x sk) whose slices keep at
 *       least 8 WMMA steps of K; from N and K alone, so a row's sums never depend on M
 *   mb  every row tile in one block (at most 4): the weight read once. mb moves no sum. */
enum { kBiasWaves = 1024, kBiasMinSteps = 8 };
static void bias_m64_law(const RadArgs* a, long long N, long long K, long long M, Cfg* c) {
    R4dGemmCfg t;
    r4d_cfg_gemm(a, &t);
    if (t.sk <= 0) {
        static const int ladder[] = { 1, 2, 4, 8, 16 };
        const long long tiles = (N + 15) / 16;
        int best = 1;
        for (int s : ladder)
            if (K % (16LL * s) == 0 && K / (16LL * s) >= kBiasMinSteps && tiles * s <= kBiasWaves &&
                (long long)c->wv * s * 32 <= 1024)
                best = s;
        c->sk = best;
    }
    if (t.mb <= 0) c->mb = (int)std::min<long long>(4, std::max<long long>(1, (M + 15) / 16));
}

/* gemm_nt_bias's operands: a, w, bias, res (optional), y (r4d_rad_gemm_nt_bias's order). */
enum { GBM_A = 0, GBM_W, GBM_BIAS, GBM_RES, GBM_Y };

extern "C" int r4d_rad_gemm_bf16_nt_bias_m64(const RadArgs* a, RadStream s) {
    const RadTensor* A = r4d_opt(a, GBM_A);
    const RadTensor* W = r4d_opt(a, GBM_W);
    const RadTensor* B = r4d_opt(a, GBM_BIAS);
    const RadTensor* R = r4d_opt(a, GBM_RES);
    const RadTensor* Y = r4d_opt(a, GBM_Y);
    if (!A || !W || !B || !Y) return R4D_NO(RAD_E_INVAL);
    if (A->dtype != RAD_BF16 || W->dtype != RAD_BF16 || Y->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    if (B->dtype != RAD_BF16 && B->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (R && R->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(W) || !r4d_contig(B)) return R4D_NO(RAD_E_STRIDE);
    const long long K = r4d_geti_or(a, "K", r4d_dim(W, (int)W->rank - 1));
    const long long N = r4d_geti_or(a, "N", r4d_numel(W) / (K > 0 ? K : 1));
    if (K <= 0 || N <= 0 || (K % 16) || r4d_numel(W) < N * K || r4d_numel(B) < N)
        return R4D_NO(RAD_E_SHAPE);
    long long M = 0, Ma = 0, Mr = 0;
    const long long ldc = r4d_rows_pitch(Y, N, &M);
    const long long lda = r4d_rows_pitch(A, K, &Ma);
    const long long ldr = R ? r4d_rows_pitch(R, N, &Mr) : 0;
    if (ldc < 0 || lda < 0 || ldr < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || Ma < M || (R && Mr < M)) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_bf16_gemm_chunk_rows(M, N, K, 16, 16)) return R4D_NO(RAD_E_SHAPE);
    /* Fragments are 8-byte loads at 16-byte aligned bases. */
    if (lda % 4 || ldc > INT32_MAX || ldr > INT32_MAX) return R4D_NO(RAD_E_STRIDE);
    if (!r4d_aligned(r4d_p(A), 16) || !r4d_aligned(r4d_p(W), 16)) return R4D_NO(RAD_E_ALIGN);
    int act = 0;
    if (const char* act_s = r4d_gets(a, "act"); act_s && *act_s) {
        if (!std::strcmp(act_s, "gelu")) act = 1;
        else if (!std::strcmp(act_s, "gelu_tanh")) act = 2;
        else if (!std::strcmp(act_s, "lrelu")) act = 3;
        else if (!std::strcmp(act_s, "mish")) act = 4;
        else if (!std::strcmp(act_s, "sigmoid")) act = 5;
        else if (!std::strcmp(act_s, "lrelu001")) act = 6;
        else if (std::strcmp(act_s, "none")) return R4D_NO(RAD_E_SCHEMA);
    }
    Cfg c;
    int rc = cfg_for(a, K, M, 16, BR_FLAT, &c, (N + 15) / 16);
    if (rc != RAD_OK) return rc;
    bias_m64_law(a, N, K, M, &c);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    if (chain && r4d_bf16_gemm_chunk_rows_lda(M, N, K, lda, c.mb * 16, c.wv * 16) < M)
        return R4D_NO(RAD_E_UNSUPPORTED);
    const M64Bias epi{ r4d_p(B), R ? (const unsigned short*)r4d_p(R) : nullptr, (int)ldr, act,
                       B->dtype == RAD_F32 };
    R4D_TRY("gemm_bf16_nt_bias_m64",
        gemm_bf16_bias_m64_launch(r4d_addr(A), r4d_addr(W), r4d_addr(Y), (int)M, (int)K, (int)N,
                                  c.wv, c.sk, c.mb, (long)(uintptr_t)s, chain, lda, ldc, epi));
    return RAD_OK;
}
