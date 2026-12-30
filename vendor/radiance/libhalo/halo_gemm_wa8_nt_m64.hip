/* halo_gemm_wa8_nt_m64.hip -- unified 2-bit, 4-bit, and 8-bit-weight, 8-bit-activation skinny
 * GEMMs, gfx1151. C[M,N] = A[M,K] @ dequant(Wq)[N,K]^T with A quantised per row.
 *
 * Parameterized by Bits (2, 4, or 8) with compile-time `if constexpr`, preserving exact kernel
 * names, __launch_bounds__ (HALO_W4A8_BOUNDS vs HALO_W8A8_BOUNDS / HALO_W2A8_BOUNDS), chained
 * wrappers, and gfx1151 ISA.
 */
#include "halo.h"
#include "halo_gemm_args.h"
#include "halo_common.h"
#include "halo_gdn_wmma.h"
#include "halo_chain.h"
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <stdexcept>

#define HALO_GEMM_W4A8_MAX_M 8192
#define HALO_GEMM_W8A8_MAX_M 32768
#define HALO_GEMM_W2A8_MAX_M 32768
#define HALO_GEMM_W8A8_KPB   32
#define WAVE32 32

#define HALO_W4A8_BOUNDS(NPW)     ((NPW) >= 8 ? 256 : ((NPW) >= 4 ? 512 : 1024))
#define HALO_W8A8_BOUNDS(MT, NPW) ((MT) * (NPW) >= 8 ? 256 : ((MT) * (NPW) >= 4 ? 512 : 1024))
#define HALO_W2A8_BOUNDS(MT, NPW) HALO_W8A8_BOUNDS(MT, NPW)

namespace {

typedef int      v8i    __attribute__((ext_vector_type(8)));
typedef float    v4f    __attribute__((ext_vector_type(4)));
typedef int      v2i    __attribute__((ext_vector_type(2)));
typedef int      v4i    __attribute__((ext_vector_type(4)));
typedef unsigned uint4v __attribute__((ext_vector_type(4)));
typedef unsigned uint2v __attribute__((ext_vector_type(2)));

typedef __attribute__((address_space(1))) const uint4v*         halo_gw4;
typedef __attribute__((address_space(1))) const unsigned*       halo_gh1;
typedef __attribute__((address_space(1))) const unsigned short* halo_gs2;
typedef __attribute__((address_space(1))) const uint2v*         halo_ga2;

__device__ __forceinline__ v4i frag_step(unsigned d0, unsigned d1, int lane) {
  const unsigned p0 = (unsigned)__shfl_xor((int)d0, 16);
  const unsigned p1 = (unsigned)__shfl_xor((int)d1, 16);
  const bool hi = lane >> 4;
  v4i r;
  r[0] = (int)(hi ? p0 : d0);
  r[1] = (int)(hi ? d0 : p0);
  r[2] = (int)(hi ? p1 : d1);
  r[3] = (int)(hi ? d1 : p1);
  return r;
}

__device__ __forceinline__ v4i fragA8(halo_ga2 p, int u, int lane) {
  const uint2v w = p[2 * u];
  return frag_step(w[0], w[1], lane);
}

__device__ __forceinline__ v2i dequant4(unsigned w) {
  v2i r;
  r[0] = (int)((w << 4) & 0xF0F0F0F0u);
  r[1] = (int)(w & 0xF0F0F0F0u);
  return r;
}

__device__ __forceinline__ v4i dequant4_step(unsigned w, int lane) {
  const unsigned pw = (unsigned)__shfl_xor((int)w, 16);
  const bool hi = lane >> 4;
  const v2i lo = dequant4(hi ? pw : w);
  const v2i hd = dequant4(hi ? w : pw);
  v4i r;
  r[0] = lo[0]; r[1] = hd[0]; r[2] = lo[1]; r[3] = hd[1];
  return r;
}

__device__ __forceinline__ void loadW2(const unsigned* __restrict__ Wq, int t, int kb, int lane,
                                       int kpb, uint4& lo, uint4& hi) {
  const size_t base = ((size_t)(t * kpb + kb) * WAVE32 + (lane & 15)) * 4;
  lo = *(const uint4*)(Wq + base);
  hi = *(const uint4*)(Wq + base + 64);
}

__device__ __forceinline__ v4i fragW2(const uint4& lo, const uint4& hi, int u, unsigned zb) {
  const int dsel = u >> 1;
  const unsigned w0 = dsel == 0 ? lo.x : dsel == 1 ? lo.y : dsel == 2 ? lo.z : lo.w;
  const unsigned w1 = dsel == 0 ? hi.x : dsel == 1 ? hi.y : dsel == 2 ? hi.z : hi.w;
  const int s = (u & 1) * 4;
  constexpr unsigned M = 0x03030303u, B = 0x80808080u;
  v4i r4;
  r4[0] = (int)((((w0 >> s) & M) + zb) ^ B);
  r4[1] = (int)((((w1 >> s) & M) + zb) ^ B);
  r4[2] = (int)((((w0 >> (s + 2)) & M) + zb) ^ B);
  r4[3] = (int)((((w1 >> (s + 2)) & M) + zb) ^ B);
  return r4;
}

template <bool BSIGNED>
__device__ __forceinline__ v8i mmai(v4i a, v4i b, v8i c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, BSIGNED, b, c, false);
}

template <int Bits, int MT, int NPW, bool NT, bool ASYM>
__device__ __forceinline__ void halo_gemm_wa8_nt_m64_body(
    const signed char* __restrict__ A, const float* __restrict__ Ascale,
    const unsigned* __restrict__ Wq, const void* __restrict__ Ws,
    const float* __restrict__ Asum, __hip_bfloat16* __restrict__ C,
    int M, int K, int N, int WV, int SK) {
  constexpr int GRP = Bits == 4 ? HALO_GEMM_W4A8_GROUP
                    : Bits == 8 ? HALO_GEMM_W8A8_GROUP : HALO_GEMM_W2A8_GROUP;
  constexpr int KPB = Bits == 4 ? 64 : Bits == 8 ? HALO_GEMM_W8A8_KPB : HALO_GEMM_W2A8_GROUP;
  extern __shared__ float red[];
  const int tid = threadIdx.x, wave = tid / WAVE32, lane = tid % WAVE32;
  const int col_local = wave / SK, ksplit = wave % SK;
  const int nt0 = (blockIdx.x * WV + col_local) * NPW;
  const int n0 = nt0 * 16;
  const int mt0 = blockIdx.y * MT;
  const int Ks = K / SK;
  const int groups = Ks / GRP;
  const int kbase = ksplit * Ks;

  v8f acc[NPW][MT];
#pragma unroll
  for (int j = 0; j < NPW; j++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[j][i] = (v8f)(0.f);

  if (n0 < N) {
    halo_ga2 pa[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) {
      int r = (mt0 + i) * 16 + (lane & 15);
      r = r < M - 1 ? r : M - 1;
      const size_t off = (size_t)r * K + kbase + 8 * (lane >> 4);
      pa[i] = (halo_ga2)(const uint2v*)(A + off);
    }

    const int kpb = K / KPB;
    const int nsz = K / GRP;
    const int ntlast = N / 16 - 1;
    int tt[NPW];
    halo_gw4 pw[NPW];
    halo_gh1 ps4[NPW];
    halo_gs2 ps8[NPW];
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      const int t = (nt0 + j) < ntlast ? (nt0 + j) : ntlast;
      tt[j] = t;
      if constexpr (Bits != 2) {
        pw[j] = (halo_gw4)(const uint4v*)(Wq) +
                (size_t)(t * kpb + kbase / KPB) * WAVE32 + lane;
      }
      if constexpr (Bits == 4)
        ps4[j] = (halo_gh1)(const unsigned*)(Ws) +
                 (size_t)(t * nsz + kbase / GRP) * 16 + (lane & 15);
      else if constexpr (Bits == 8)
        ps8[j] = (halo_gs2)(const unsigned short*)(Ws) +
                 (size_t)(t * nsz + kbase / GRP) * 16 + (lane & 15);
    }

    constexpr int bpg = GRP / KPB;
    // Small-window power-of-two channel rotation across the 4 KiB (16 ch x 256 B) Strix Halo
    // DRAM interleave period while keeping activation A L2-local. For w4a8, gswz keys on
    // (nt0 >> 2) so NPW in {1, 2, 4} (multi_user_point) stays byte-identical, while bswz
    // permutes the two 512 B sub-blocks inside exact int32 g_acc (bit-identical).
    constexpr int max_gmask = (Bits == 8) ? 1 : (Bits == 4 ? 3 : 7);
    const int gpow = (groups & -groups) - 1;
    const int gmask = gpow < max_gmask ? gpow : max_gmask;
    const int ksh = (Bits == 8) ? 0
                  : (Bits == 4) ? (gmask == 1 ? 1 : 0)
                  : (gmask == 1 ? 2 : (gmask == 3 ? 1 : 0));
    const int ngrp = (Bits == 4) ? (nt0 >> 2) : (nt0 / NPW);
    const int gswz = (ngrp ^ (ksplit >> ksh)) & gmask;
    const int bswz = (Bits == 4) ? ((((nt0 / NPW) >> 1) ^ (ksplit >> 2)) & 1) : 0;

    for (int g = 0; g < groups; g++) {
      const int gp = g ^ gswz;
      halo_ga2 pag[MT];
#pragma unroll
      for (int i = 0; i < MT; i++) pag[i] = pa[i] + (size_t)gp * (GRP / 8);

      float sc[NPW];
      unsigned zb[NPW];
      if constexpr (Bits == 2) {
        const int kb = kbase / GRP + gp;
        const unsigned* Ws32 = (const unsigned*)Ws;
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          const unsigned d = Ws32[((size_t)(tt[j] * nsz + kb)) * 16 + (lane & 15)];
          sc[j] = __half2float(__ushort_as_half((unsigned short)(d & 0xffffu)));
          const int zero = (int)(-__half2float(__ushort_as_half((unsigned short)(d >> 16))) - 1024.0f);
          zb[j] = 0x80808080u - (unsigned)zero * 0x01010101u;
        }
      } else {
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          if constexpr (Bits == 4)
            sc[j] = __half2float(__ushort_as_half(
                (unsigned short)(ps4[j][(size_t)gp * 16] & 0xFFFFu)));
          else
            sc[j] = __half2float(__ushort_as_half(ps8[j][(size_t)gp * 16]));
        }
      }

      float z16[NPW];
      float asum[MT][8];
      if constexpr (Bits == 4 && ASYM) {
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          const float nz = __half2float(__ushort_as_half(
              (unsigned short)(ps4[j][(size_t)gp * 16] >> 16)));
          z16[j] = 16.f * (-nz - 1024.f);
        }
        const int Mpad = ((M + 15) / 16) * 16;
        const size_t gi = (size_t)(kbase / GRP + gp) * Mpad;
#pragma unroll
        for (int i = 0; i < MT; i++) {
          int rb = (mt0 + i) * 16;
          rb = rb < Mpad - 16 ? rb : Mpad - 16;
          const v4f* pv = (const v4f*)(Asum + gi + rb);
          float av[16];
#pragma unroll
          for (int t = 0; t < 4; t++) {
            const v4f v = pv[t];
#pragma unroll
            for (int e = 0; e < 4; e++) av[4 * t + e] = v[e];
          }
#pragma unroll
          for (int e = 0; e < 8; e++) asum[i][e] = av[2 * e + (lane >> 4)];
        }
      }

      v8i g_acc[NPW][MT];
      if constexpr (Bits == 2) {
        const int kb = kbase / GRP + gp;
        uint4 wlo[NPW], whi[NPW];
#pragma unroll
        for (int j = 0; j < NPW; j++) loadW2(Wq, tt[j], kb, lane, kpb, wlo[j], whi[j]);
#pragma unroll
        for (int u = 0; u < 8; u++) {
          v4i afrag[MT];
#pragma unroll
          for (int i = 0; i < MT; i++) afrag[i] = fragA8(pag[i], u, lane);
#pragma unroll
          for (int j = 0; j < NPW; j++) {
            const v4i bfrag = fragW2(wlo[j], whi[j], u, zb[j]);
#pragma unroll
            for (int i = 0; i < MT; i++)
              g_acc[j][i] = (u == 0) ? mmai<true>(afrag[i], bfrag, (v8i)(0))
                                     : mmai<true>(afrag[i], bfrag, g_acc[j][i]);
          }
        }
      } else if constexpr (Bits == 4) {
#pragma unroll
        for (int b = 0; b < bpg; b++) {
          const int bp = b ^ bswz;
          uint4v wv[NPW];
#pragma unroll
          for (int j = 0; j < NPW; j++) {
            const size_t o = (size_t)(gp * bpg + bp) * WAVE32;
            wv[j] = NT ? __builtin_nontemporal_load(&pw[j][o]) : pw[j][o];
          }
#pragma unroll
          for (int s = 0; s < 4; s++) {
            v4i afrag[MT];
#pragma unroll
            for (int i = 0; i < MT; i++) afrag[i] = fragA8(pag[i] + bp * (KPB / 8), s, lane);
#pragma unroll
            for (int j = 0; j < NPW; j++) {
              const v4i bfrag = dequant4_step(wv[j][s], lane);
#pragma unroll
              for (int i = 0; i < MT; i++)
                g_acc[j][i] = (b == 0 && s == 0) ? mmai<!ASYM>(afrag[i], bfrag, (v8i)(0))
                                                 : mmai<!ASYM>(afrag[i], bfrag, g_acc[j][i]);
            }
          }
        }
      } else {
        v4i afg[2 * bpg][MT];
#pragma unroll
        for (int u = 0; u < 2 * bpg; u++)
#pragma unroll
          for (int i = 0; i < MT; i++) afg[u][i] = fragA8(pag[i], u, lane);
#pragma unroll
        for (int b = 0; b < bpg; b++) {
          uint4v wv[NPW];
#pragma unroll
          for (int j = 0; j < NPW; j++) {
            const size_t o = (size_t)(gp * bpg + b) * WAVE32;
            wv[j] = NT ? __builtin_nontemporal_load(&pw[j][o]) : pw[j][o];
          }
#pragma unroll
          for (int s = 0; s < 2; s++) {
            const int u = b * 2 + s;
            v4i afrag[MT];
#pragma unroll
            for (int i = 0; i < MT; i++) afrag[i] = afg[u][i];
#pragma unroll
            for (int j = 0; j < NPW; j++) {
              const v4i bfrag = frag_step(wv[j][2 * s], wv[j][2 * s + 1], lane);
#pragma unroll
              for (int i = 0; i < MT; i++)
                g_acc[j][i] = (u == 0) ? mmai<true>(afrag[i], bfrag, (v8i)(0))
                                       : mmai<true>(afrag[i], bfrag, g_acc[j][i]);
            }
          }
        }
      }
#pragma unroll
      for (int j = 0; j < NPW; j++)
#pragma unroll
        for (int i = 0; i < MT; i++)
#pragma unroll
          for (int e = 0; e < 8; e++) {
            float t = (float)g_acc[j][i][e];
            if constexpr (Bits == 4 && ASYM) t -= z16[j] * asum[i][e];
            acc[j][i][e] = fmaf(t, sc[j], acc[j][i][e]);
          }
    }
  }

  const int ncols = WV * NPW;
  const int nthreads = WV * SK * WAVE32;

  if constexpr (Bits != 4) {
    if (SK == 1) {
      if (n0 >= N) return;
#pragma unroll
      for (int j = 0; j < NPW; j++) {
        const int n = (nt0 + j) * 16 + (lane & 15);
        if (n >= N) continue;
#pragma unroll
        for (int i = 0; i < MT; i++) {
          const int mb = (mt0 + i) * 16;
#pragma unroll
          for (int e = 0; e < 8; e++) {
            const int m = mb + accRow(lane, e);
            if (m < M) C[(size_t)m * N + n] = (__hip_bfloat16)(acc[j][i][e] * Ascale[m]);
          }
        }
      }
      return;
    }
  }

#pragma unroll
  for (int i = 0; i < MT; i++) {
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      const int slot = ((col_local * NPW + j) * SK + ksplit) * 256;
#pragma unroll
      for (int e = 0; e < 8; e++) red[slot + e * WAVE32 + lane] = acc[j][i][e];
    }
    __syncthreads();
    for (int idx = tid; idx < ncols * 256; idx += nthreads) {
      const int col = idx >> 8, off = idx & 255;
      float v = 0.f;
      for (int s = 0; s < SK; s++) v += red[(col * SK + s) * 256 + off];
      const int l = off & 31;
      const int n = (blockIdx.x * ncols + col) * 16 + (l & 15);
      const int m = (mt0 + i) * 16 + accRow(l, off >> 5);
      if (n < N && m < M) {
        if constexpr (Bits == 4)
          C[(size_t)m * N + n] = (__hip_bfloat16)(v * Ascale[m] * 0.0625f);
        else
          C[(size_t)m * N + n] = (__hip_bfloat16)(v * Ascale[m]);
      }
    }
  }
}

template <int MT, int NPW, bool NT, bool ASYM>
__global__ __launch_bounds__(HALO_W4A8_BOUNDS(NPW)) void halo_gemm_w4a8_nt_m64_kernel(
    const signed char* __restrict__ A, const float* __restrict__ Ascale,
    const unsigned* __restrict__ Wq, const unsigned* __restrict__ Ws,
    const float* __restrict__ Asum, __hip_bfloat16* __restrict__ C,
    int M, int K, int N, int WV, int SK) {
  halo_gemm_wa8_nt_m64_body<4, MT, NPW, NT, ASYM>(A, Ascale, Wq, Ws, Asum, C, M, K, N, WV, SK);
}

template <int MT, int NPW, bool NT, bool ASYM>
__global__ __launch_bounds__(HALO_W4A8_BOUNDS(NPW)) void halo_r4dchain_gemm_w4a8_nt_m64(
    const signed char* __restrict__ A, const float* __restrict__ Ascale,
    const unsigned* __restrict__ Wq, const unsigned* __restrict__ Ws,
    const float* __restrict__ Asum, __hip_bfloat16* __restrict__ C,
    int M, int K, int N, int WV, int SK) {
  halo_chain_wait();
  halo_gemm_wa8_nt_m64_body<4, MT, NPW, NT, ASYM>(A, Ascale, Wq, Ws, Asum, C, M, K, N, WV, SK);
  halo_chain_done();
}

template <int MT, int NPW, bool NT>
__global__ __launch_bounds__(HALO_W8A8_BOUNDS(MT, NPW)) void halo_gemm_w8a8_nt_m64_kernel(
    const signed char* __restrict__ A, const float* __restrict__ Ascale,
    const unsigned* __restrict__ Wq, const unsigned short* __restrict__ Ws,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int WV, int SK) {
  halo_gemm_wa8_nt_m64_body<8, MT, NPW, NT, false>(A, Ascale, Wq, Ws, nullptr, C, M, K, N, WV, SK);
}

template <int MT, int NPW, bool NT>
__global__ __launch_bounds__(HALO_W8A8_BOUNDS(MT, NPW)) void halo_r4dchain_gemm_w8a8_nt_m64(
    const signed char* __restrict__ A, const float* __restrict__ Ascale,
    const unsigned* __restrict__ Wq, const unsigned short* __restrict__ Ws,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int WV, int SK) {
  halo_chain_wait();
  halo_gemm_wa8_nt_m64_body<8, MT, NPW, NT, false>(A, Ascale, Wq, Ws, nullptr, C, M, K, N, WV, SK);
  halo_chain_done();
}

template <int MT, int NPW, class CH = HaloUnchained>
__global__ __launch_bounds__(HALO_W2A8_BOUNDS(MT, NPW)) void halo_gemm_w2a8_kernel(
    const signed char* __restrict__ A, const float* __restrict__ Ascale,
    const unsigned* __restrict__ Wq, const unsigned* __restrict__ Ws,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int WV, int SK) {
  if (CH::on) halo_chain_wait();
  halo_gemm_wa8_nt_m64_body<2, MT, NPW, false, false>(A, Ascale, Wq, Ws, nullptr, C, M, K, N, WV, SK);
  if (CH::on) halo_chain_done();
}

void halo_gemm_w4a8_impl(long a, long ascale, long wq, long ws, long asum, long c,
                         int M, int K, int N, int WV, int SK, int MB, int NPW, int NT,
                         bool asym, long stream, bool chain = false) {
  if (M < 1 || M > HALO_GEMM_W4A8_MAX_M)
    throw std::runtime_error("halo gemm_w4a8_nt_m64: M out of range");
  if (N % 16) throw std::runtime_error("halo gemm_w4a8_nt_m64: N must be a multiple of 16");
  if (K % (SK * HALO_GEMM_W4A8_GROUP))
    throw std::runtime_error("halo gemm_w4a8_nt_m64: K must be divisible by SK*group");
  if (WV * SK * WAVE32 > HALO_W4A8_BOUNDS(NPW))
    throw std::runtime_error("halo gemm_w4a8_nt_m64: WV*SK*32 exceeds this tile's launch bound");
  if (MB < 1 || MB > 4) throw std::runtime_error("halo gemm_w4a8_nt_m64: MB must be 1..4");
  if (NPW != 1 && NPW != 2 && NPW != 4 && NPW != 8)
    throw std::runtime_error("halo gemm_w4a8_nt_m64: NPW must be 1, 2, 4 or 8");
  const int ntiles = N / 16, mtiles = (M + 15) / 16;
  const int ncols = WV * NPW;
  dim3 grid((ntiles + ncols - 1) / ncols, (mtiles + MB - 1) / MB), block(WV * SK * WAVE32);
  size_t smem = (size_t)ncols * SK * 256 * sizeof(float);
  if (smem > 64 * 1024) throw std::runtime_error("halo gemm_w4a8_nt_m64: WV*NPW*SK too large");
  auto Ap = (const signed char*)a;
  auto Sp = (const float*)ascale;
  auto Wp = (const unsigned*)wq;
  auto Zp = (const unsigned*)ws;
  auto Up = (const float*)asum;
  auto Cp = (__hip_bfloat16*)c;
  hipStream_t st = (hipStream_t)stream;
#define LAUNCH(MT, NP, TT, AS) do { if (chain) \
    hipLaunchKernelGGL((halo_r4dchain_gemm_w4a8_nt_m64<MT, NP, TT, AS>), \
    grid, block, smem, st, Ap, Sp, Wp, Zp, Up, Cp, M, K, N, WV, SK); else \
    hipLaunchKernelGGL((halo_gemm_w4a8_nt_m64_kernel<MT, NP, TT, AS>), \
    grid, block, smem, st, Ap, Sp, Wp, Zp, Up, Cp, M, K, N, WV, SK); } while (0)
#define LAUNCH_MB(NP, TT, AS) switch (MB) { \
    case 1: LAUNCH(1, NP, TT, AS); break; \
    case 2: LAUNCH(2, NP, TT, AS); break; \
    case 3: LAUNCH(3, NP, TT, AS); break; \
    case 4: LAUNCH(4, NP, TT, AS); break; \
    default: throw std::runtime_error("halo gemm_w4a8_nt_m64: MB unsupported"); }
#define LAUNCH_NPW(TT, AS) switch (NPW) { \
    case 1: LAUNCH_MB(1, TT, AS); break; \
    case 2: LAUNCH_MB(2, TT, AS); break; \
    case 4: LAUNCH_MB(4, TT, AS); break; \
    case 8: LAUNCH_MB(8, TT, AS); break; \
    default: throw std::runtime_error("halo gemm_w4a8_nt_m64: NPW must be 1, 2, 4 or 8"); }
  if (asym) {
    if (NT) { LAUNCH_NPW(true, true); } else { LAUNCH_NPW(false, true); }
  } else {
    if (NT) { LAUNCH_NPW(true, false); } else { LAUNCH_NPW(false, false); }
  }
#undef LAUNCH_NPW
#undef LAUNCH_MB
#undef LAUNCH
}

void gemm_w8a8_m64_impl(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                        int WV, int SK, int MB, int NPW, int NT, long stream, bool chain) {
  if (M < 1 || M > HALO_GEMM_W8A8_MAX_M)
    throw std::runtime_error("halo gemm_w8a8_nt_m64: M out of range");
  if (N % 16) throw std::runtime_error("halo gemm_w8a8_nt_m64: N must be a multiple of 16");
  if (K % (SK * HALO_GEMM_W8A8_GROUP))
    throw std::runtime_error("halo gemm_w8a8_nt_m64: K must be divisible by SK*group");
  if (WV * SK * WAVE32 > HALO_W8A8_BOUNDS(MB, NPW))
    throw std::runtime_error("halo gemm_w8a8_nt_m64: WV*SK*32 exceeds this tile's launch bound");
  if (MB < 1 || MB > 4) throw std::runtime_error("halo gemm_w8a8_nt_m64: MB must be 1..4");
  if (NPW != 1 && NPW != 2 && NPW != 4 && NPW != 8)
    throw std::runtime_error("halo gemm_w8a8_nt_m64: NPW must be 1, 2, 4 or 8");
  const int ntiles = N / 16, mtiles = (M + 15) / 16;
  const int ncols = WV * NPW;
  dim3 grid((ntiles + ncols - 1) / ncols, (mtiles + MB - 1) / MB), block(WV * SK * WAVE32);
  size_t smem = (size_t)ncols * SK * 256 * sizeof(float);
  if (smem > 64 * 1024) throw std::runtime_error("halo gemm_w8a8_nt_m64: WV*NPW*SK too large");
  auto Ap = (const signed char*)a;
  auto Sp = (const float*)ascale;
  auto Wp = (const unsigned*)wq;
  auto Zp = (const unsigned short*)ws;
  auto Cp = (__hip_bfloat16*)c;
  hipStream_t st = (hipStream_t)stream;
#define LAUNCH8(MT, NP, TT) hipLaunchKernelGGL((chain ? halo_r4dchain_gemm_w8a8_nt_m64<MT, NP, TT> \
                                                      : halo_gemm_w8a8_nt_m64_kernel<MT, NP, TT>), \
    grid, block, smem, st, Ap, Sp, Wp, Zp, Cp, M, K, N, WV, SK)
#define LAUNCH8_MB4(NP, TT) switch (MB) { \
    case 1: LAUNCH8(1, NP, TT); break; \
    case 2: LAUNCH8(2, NP, TT); break; \
    case 3: LAUNCH8(3, NP, TT); break; \
    case 4: LAUNCH8(4, NP, TT); break; \
    default: throw std::runtime_error("halo gemm_w8a8_nt_m64: MB unsupported"); }
#define LAUNCH8_MB2(NP, TT) switch (MB) { \
    case 1: LAUNCH8(1, NP, TT); break; \
    case 2: LAUNCH8(2, NP, TT); break; \
    default: throw std::runtime_error("halo gemm_w8a8_nt_m64: MB*NPW > 8 would spill"); }
#define LAUNCH8_MB1(NP, TT) switch (MB) { \
    case 1: LAUNCH8(1, NP, TT); break; \
    default: throw std::runtime_error("halo gemm_w8a8_nt_m64: MB*NPW > 8 would spill"); }
#define LAUNCH8_NPW(TT) switch (NPW) { \
    case 1: LAUNCH8_MB4(1, TT); break; \
    case 2: LAUNCH8_MB4(2, TT); break; \
    case 4: LAUNCH8_MB2(4, TT); break; \
    case 8: LAUNCH8_MB1(8, TT); break; \
    default: throw std::runtime_error("halo gemm_w8a8_nt_m64: NPW must be 1, 2, 4 or 8"); }
  if (NT) { LAUNCH8_NPW(true); } else { LAUNCH8_NPW(false); }
#undef LAUNCH8_NPW
#undef LAUNCH8_MB1
#undef LAUNCH8_MB2
#undef LAUNCH8_MB4
#undef LAUNCH8
}

void gemm_w2a8_impl(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                    int WV, int SK, int MB, int NPW, long stream) {
  if (M < 1 || M > HALO_GEMM_W2A8_MAX_M)
    throw std::runtime_error("halo gemm_w2a8_nt: M out of range");
  if (N % 16) throw std::runtime_error("halo gemm_w2a8_nt: N must be a multiple of 16");
  if (K % (SK * HALO_GEMM_W2A8_GROUP))
    throw std::runtime_error("halo gemm_w2a8_nt: K must be divisible by SK*group");
  if (WV * SK * WAVE32 > HALO_W2A8_BOUNDS(MB, NPW))
    throw std::runtime_error("halo gemm_w2a8_nt: WV*SK*32 exceeds this tile's launch bound");
  if (MB < 1 || MB > 4) throw std::runtime_error("halo gemm_w2a8_nt: MB must be 1..4");
  if (NPW != 1 && NPW != 2 && NPW != 4 && NPW != 8)
    throw std::runtime_error("halo gemm_w2a8_nt: NPW must be 1, 2, 4 or 8");
  const int ntiles = N / 16, mtiles = (M + 15) / 16;
  const int ncols = WV * NPW;
  dim3 grid((ntiles + ncols - 1) / ncols, (mtiles + MB - 1) / MB), block(WV * SK * WAVE32);
  size_t smem = (size_t)ncols * SK * 256 * sizeof(float);
  if (smem > 64 * 1024) throw std::runtime_error("halo gemm_w2a8_nt: WV*NPW*SK too large");
  auto Ap = (const signed char*)a;
  auto Sp = (const float*)ascale;
  auto Wp = (const unsigned*)wq;
  auto Zp = (const unsigned*)ws;
  auto Cp = (__hip_bfloat16*)c;
  hipStream_t st = (hipStream_t)stream;
#define LAUNCH2(MT, NP) hipLaunchKernelGGL((halo_chain_flag() ? halo_gemm_w2a8_kernel<MT, NP, r4dchain> : halo_gemm_w2a8_kernel<MT, NP, HaloUnchained>), \
    grid, block, smem, st, Ap, Sp, Wp, Zp, Cp, M, K, N, WV, SK)
#define LAUNCH2_MB4(NP) switch (MB) { \
    case 1: LAUNCH2(1, NP); break; \
    case 2: LAUNCH2(2, NP); break; \
    case 3: LAUNCH2(3, NP); break; \
    case 4: LAUNCH2(4, NP); break; \
    default: throw std::runtime_error("halo gemm_w2a8_nt: MB unsupported"); }
#define LAUNCH2_MB2(NP) switch (MB) { \
    case 1: LAUNCH2(1, NP); break; \
    case 2: LAUNCH2(2, NP); break; \
    default: throw std::runtime_error("halo gemm_w2a8_nt: MB*NPW > 8 would spill"); }
#define LAUNCH2_MB1(NP) switch (MB) { \
    case 1: LAUNCH2(1, NP); break; \
    default: throw std::runtime_error("halo gemm_w2a8_nt: MB*NPW > 8 would spill"); }
#define LAUNCH2_NPW switch (NPW) { \
    case 1: LAUNCH2_MB4(1); break; \
    case 2: LAUNCH2_MB4(2); break; \
    case 4: LAUNCH2_MB2(4); break; \
    case 8: LAUNCH2_MB1(8); break; \
    default: throw std::runtime_error("halo gemm_w2a8_nt: NPW must be 1, 2, 4 or 8"); }
  LAUNCH2_NPW;
#undef LAUNCH2_NPW
#undef LAUNCH2_MB1
#undef LAUNCH2_MB2
#undef LAUNCH2_MB4
#undef LAUNCH2
}

void multi_user_point(const RadArgs* a, long long M, long long N, long long K, Cfg* c) {
    if (M <= 32 || M > 64) return;
    HaloGemmCfg cv;
    halo_cfg_gemm(a, &cv);
    if (cv.mb > 0 || cv.npw > 1) return;
    int mb, npw;
    if (M <= 48)        { mb = 1; npw = N >= 8192 ? 4 : 2; }
    else if (N >= 8192) { mb = 2; npw = 4; }
    else if (K <= 2048) { mb = 2; npw = 1; }
    else                { mb = 1; npw = 2; }
    if (c->wv * c->sk * WAVE32 > block_bound(BR_NPW, mb, npw)) return;
    if ((size_t)c->wv * npw * c->sk * 256 * sizeof(float) > 64 * 1024) return;
    c->mb = mb;
    c->npw = npw;
}

}  // namespace

void halo_gemm_w4a8_nt_m64(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                           int WV, int SK, int MB, int NPW, int NT, long stream) {
  halo_gemm_w4a8_impl(a, ascale, wq, ws, 0, c, M, K, N, WV, SK, MB, NPW, NT, false, stream);
}

void halo_gemm_w4a8_asym_nt_m64(long a, long ascale, long wq, long ws, long asum, long c,
                                int M, int K, int N, int WV, int SK, int MB, int NPW, int NT,
                                long stream) {
  if (!asum) throw std::runtime_error("halo gemm_w4a8_asym_nt_m64: asum is required");
  halo_gemm_w4a8_impl(a, ascale, wq, ws, asum, c, M, K, N, WV, SK, MB, NPW, NT, true, stream);
}

int halo_gemm_w4a8_nt_m64_max_m(void) { return HALO_GEMM_W4A8_MAX_M; }
int halo_gemm_w4a8_nt_m64_group(void) { return HALO_GEMM_W4A8_GROUP; }

void halo_gemm_w8a8_nt_m64(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                           int WV, int SK, int MB, int NPW, int NT, long stream) {
  gemm_w8a8_m64_impl(a, ascale, wq, ws, c, M, K, N, WV, SK, MB, NPW, NT, stream, false);
}

int halo_gemm_w8a8_nt_m64_max_m(void) { return HALO_GEMM_W8A8_MAX_M; }
int halo_gemm_w8a8_nt_m64_group(void) { return HALO_GEMM_W8A8_GROUP; }
int halo_gemm_w8a8_nt_m64_kpb(void)   { return HALO_GEMM_W8A8_KPB; }

extern "C" void halo_gemm_w2a8_nt(long a, long ascale, long wq, long ws, long asum, long c,
                                  int M, int K, int N, int WV, int SK, int MB, int NPW, int NT,
                                  long stream) {
  (void)asum; (void)NT;
  gemm_w2a8_impl(a, ascale, wq, ws, c, M, K, N, WV, SK, MB, NPW, stream);
}

extern "C" int halo_gemm_w2a8_nt_group(void) { return HALO_GEMM_W2A8_GROUP; }

// ============================================================== the plugin ABI entry points

extern "C" int halo_rad_gemm_w4a8_m64(const RadArgs* a, RadStream s) {
    GemmOps g;
    int rc = gemm_ops(a, &g, 1);
    if (rc != RAD_OK) return rc;
    if (g.N % 16) return HALO_NO(RAD_E_SHAPE);
    if (g.M > halo_gemm_w4a8_nt_m64_max_m()) return HALO_NO(RAD_E_SHAPE);
    if (!g.ascale) return HALO_NO(RAD_E_INVAL);
    const int group = halo_gemm_w4a8_nt_m64_group();
    Cfg c;
    rc = cfg_for(a, g.K, g.M, group, BR_NPW, &c);
    if (rc != RAD_OK) return rc;
    multi_user_point(a, g.M, g.N, g.K, &c);

    const bool chain = halo_geti_or(a, "chain", 0) != 0 && g.M <= 64;
    if (is_asym(a)) {
        if (!g.asum) return HALO_NO(RAD_E_INVAL);
        HALO_TRY("gemm_w4a8_asym_nt_m64",
            halo_gemm_w4a8_impl(halo_addr(g.a), halo_addr(g.ascale), halo_addr(g.b),
                                halo_addr(g.bscale), halo_addr(g.asum), halo_addr(g.y),
                                (int)g.M, (int)g.K, (int)g.N, c.wv, c.sk, c.mb, c.npw,
                                c.nt, true, (long)(uintptr_t)s, chain));
        return RAD_OK;
    }
    HALO_TRY("gemm_w4a8_nt_m64",
        halo_gemm_w4a8_impl(halo_addr(g.a), halo_addr(g.ascale), halo_addr(g.b),
                            halo_addr(g.bscale), 0, halo_addr(g.y),
                            (int)g.M, (int)g.K, (int)g.N, c.wv, c.sk, c.mb, c.npw, c.nt,
                            false, (long)(uintptr_t)s, chain));
    return RAD_OK;
}

extern "C" int halo_rad_gemm_w8a8_m64(const RadArgs* a, RadStream s) {
    GemmOps g;
    int rc = gemm_ops(a, &g, 1);
    if (rc != RAD_OK) return rc;
    if (g.N % 16) return HALO_NO(RAD_E_SHAPE);
    if (g.M > halo_gemm_w8a8_nt_m64_max_m()) return HALO_NO(RAD_E_SHAPE);
    if (!g.ascale) return HALO_NO(RAD_E_INVAL);
    const int group = halo_gemm_w8a8_nt_m64_group();
    Cfg c;
    rc = cfg_for(a, g.K, g.M, group, BR_MBNPW, &c);
    if (rc != RAD_OK) return rc;
    const bool chain = halo_geti_or(a, "chain", 0) != 0 && g.M <= 64;
    HALO_TRY("gemm_w8a8_nt_m64",
        gemm_w8a8_m64_impl(halo_addr(g.a), halo_addr(g.ascale), halo_addr(g.b),
                           halo_addr(g.bscale), halo_addr(g.y),
                           (int)g.M, (int)g.K, (int)g.N, c.wv, c.sk, c.mb, c.npw, c.nt,
                           (long)(uintptr_t)s, chain));
    return RAD_OK;
}

extern "C" int halo_rad_gemm_w2a8(const RadArgs* a, RadStream s) {
    HaloChainScope halo_chs_(halo_chain_small(a, 64));
    GemmOps g;
    int rc = gemm_ops(a, &g, 1);
    if (rc != RAD_OK) return rc;
    if (g.N % 16) return HALO_NO(RAD_E_SHAPE);
    if (g.M > HALO_GEMM_W2A8_MAX_M) return HALO_NO(RAD_E_SHAPE);
    if (!g.ascale) return HALO_NO(RAD_E_INVAL);
    Cfg c;
    rc = cfg_for(a, g.K, g.M, HALO_GEMM_W2A8_GROUP, BR_W2A8, &c, g.N / 16);
    if (rc != RAD_OK) return rc;
    HALO_TRY("gemm_w2a8_nt",
        gemm_w2a8_impl(halo_addr(g.a), halo_addr(g.ascale), halo_addr(g.b),
                       halo_addr(g.bscale), halo_addr(g.y),
                       (int)g.M, (int)g.K, (int)g.N, c.wv, c.sk, c.mb, c.npw,
                       (long)(uintptr_t)s));
    return RAD_OK;
}
