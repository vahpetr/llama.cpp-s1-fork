// r4d_gemm_wa8_nt_m64.hip -- unified 4-bit and 8-bit-weight, 8-bit-activation skinny GEMMs,
// gfx1201. C[M,N] = A[M,K] @ dequant(Wq)[N,K]^T with A quantised per row.
//
// Parameterized by Bits (4 or 8) with compile-time `if constexpr`, preserving exact kernel names,
// __launch_bounds__ (R4D_W4A8_BOUNDS vs R4D_W8A8_BOUNDS), chained wrappers, and ISA.
#include "r4d.h"
#include "r4d_gemm_args.h"
#include "r4d_common.h"
#include "r4d_gdn_wmma.h"
#include "r4d_chain.h"
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <stdexcept>

#define R4D_GEMM_W4A8_MAX_M 8192
#define R4D_GEMM_W8A8_MAX_M 32768
#define R4D_GEMM_W8A8_KPB   32
#define WAVE32 32

#define R4D_W4A8_BOUNDS(NPW)     ((NPW) >= 8 ? 256 : ((NPW) >= 4 ? 512 : 1024))
#define R4D_W8A8_BOUNDS(MT, NPW) ((MT) * (NPW) >= 8 ? 256 : ((MT) * (NPW) >= 4 ? 512 : 1024))

namespace {

typedef int      v8i    __attribute__((ext_vector_type(8)));
typedef float    v4f    __attribute__((ext_vector_type(4)));
typedef int      v2i    __attribute__((ext_vector_type(2)));
typedef unsigned uint4v __attribute__((ext_vector_type(4)));
typedef unsigned uint2v __attribute__((ext_vector_type(2)));

typedef __attribute__((address_space(1))) const uint4v*         r4d_gw4;
typedef __attribute__((address_space(1))) const unsigned*       r4d_gh1;
typedef __attribute__((address_space(1))) const unsigned short* r4d_gs2;
typedef __attribute__((address_space(1))) const uint2v*         r4d_ga2;

__device__ __forceinline__ v2i fragA8(r4d_ga2 p, int u) {
  const uint2v w = p[2 * u];
  v2i r;
  r[0] = (int)w[0];
  r[1] = (int)w[1];
  return r;
}

__device__ __forceinline__ v2i dequant4(unsigned w) {
  v2i r;
  r[0] = (int)((w << 4) & 0xF0F0F0F0u);
  r[1] = (int)(w & 0xF0F0F0F0u);
  return r;
}

template <bool BSIGNED>
__device__ __forceinline__ v8i mmai(v2i a, v2i b, v8i c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, BSIGNED, b, c, false);
}

template <int Bits, int MT, int NPW, bool NT, bool ASYM>
__device__ __forceinline__ void r4d_gemm_wa8_nt_m64_body(
    const signed char* __restrict__ A, const float* __restrict__ Ascale,
    const unsigned* __restrict__ Wq, const void* __restrict__ Ws,
    const float* __restrict__ Asum, __hip_bfloat16* __restrict__ C,
    int M, int K, int N, int WV, int SK) {
  constexpr int GRP = Bits == 4 ? R4D_GEMM_W4A8_GROUP : R4D_GEMM_W8A8_GROUP;
  constexpr int KPB = Bits == 4 ? 64 : R4D_GEMM_W8A8_KPB;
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
    r4d_ga2 pa[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) {
      int r = (mt0 + i) * 16 + (lane & 15);
      r = r < M - 1 ? r : M - 1;
      const size_t off = (size_t)r * K + kbase + 8 * (lane >> 4);
      pa[i] = (r4d_ga2)(const uint2v*)(A + off);
    }

    const int kpb = K / KPB;
    const int nsz = K / GRP;
    r4d_gw4 pw[NPW];
    r4d_gh1 ps4[NPW];
    r4d_gs2 ps8[NPW];
    const int ntlast = N / 16 - 1;
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      const int t = (nt0 + j) < ntlast ? (nt0 + j) : ntlast;
      pw[j] = (r4d_gw4)(const uint4v*)(Wq) +
              (size_t)(t * kpb + kbase / KPB) * WAVE32 + lane;
      if constexpr (Bits == 4)
        ps4[j] = (r4d_gh1)(const unsigned*)(Ws) +
                 (size_t)(t * nsz + kbase / GRP) * 16 + (lane & 15);
      else
        ps8[j] = (r4d_gs2)(const unsigned short*)(Ws) +
                 (size_t)(t * nsz + kbase / GRP) * 16 + (lane & 15);
    }

    constexpr int bpg = GRP / KPB;

    for (int g = 0; g < groups; g++) {
      float sc[NPW];
#pragma unroll
      for (int j = 0; j < NPW; j++) {
        if constexpr (Bits == 4)
          sc[j] = __half2float(__ushort_as_half(
              (unsigned short)(ps4[j][(size_t)g * 16] & 0xFFFFu)));
        else
          sc[j] = __half2float(__ushort_as_half(ps8[j][(size_t)g * 16]));
      }

      float z16[NPW];
      float asum[MT][8];
      if constexpr (Bits == 4 && ASYM) {
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          const float nz = __half2float(__ushort_as_half(
              (unsigned short)(ps4[j][(size_t)g * 16] >> 16)));
          z16[j] = 16.f * (-nz - 1024.f);
        }
        const int Mpad = ((M + 15) / 16) * 16;
        const size_t gi = (size_t)(kbase / GRP + g) * Mpad;
#pragma unroll
        for (int i = 0; i < MT; i++) {
          int rb = (mt0 + i) * 16 + 8 * (lane >> 4);
          rb = rb < Mpad - 8 ? rb : Mpad - 8;
          const v4f* pv = (const v4f*)(Asum + gi + rb);
          const v4f v0 = pv[0], v1 = pv[1];
#pragma unroll
          for (int e = 0; e < 4; e++) {
            asum[i][e] = v0[e];
            asum[i][e + 4] = v1[e];
          }
        }
      }

      v8i g_acc[NPW][MT];
      if constexpr (Bits == 4) {
#pragma unroll
        for (int b = 0; b < bpg; b++) {
          uint4v wv[NPW];
#pragma unroll
          for (int j = 0; j < NPW; j++) {
            const size_t o = (size_t)(g * bpg + b) * WAVE32;
            wv[j] = NT ? __builtin_nontemporal_load(&pw[j][o]) : pw[j][o];
          }
#pragma unroll
          for (int s = 0; s < 4; s++) {
            const int u = b * 4 + s;
            v2i afrag[MT];
#pragma unroll
            for (int i = 0; i < MT; i++) afrag[i] = fragA8(pa[i], u);
#pragma unroll
            for (int j = 0; j < NPW; j++) {
              const v2i bfrag = dequant4(wv[j][s]);
#pragma unroll
              for (int i = 0; i < MT; i++)
                g_acc[j][i] = (u == 0) ? mmai<!ASYM>(afrag[i], bfrag, (v8i)(0))
                                       : mmai<!ASYM>(afrag[i], bfrag, g_acc[j][i]);
            }
          }
        }
      } else {
        v2i afg[2 * bpg][MT];
#pragma unroll
        for (int u = 0; u < 2 * bpg; u++)
#pragma unroll
          for (int i = 0; i < MT; i++) afg[u][i] = fragA8(pa[i], u);
#pragma unroll
        for (int b = 0; b < bpg; b++) {
          uint4v wv[NPW];
#pragma unroll
          for (int j = 0; j < NPW; j++) {
            const size_t o = (size_t)(g * bpg + b) * WAVE32;
            wv[j] = NT ? __builtin_nontemporal_load(&pw[j][o]) : pw[j][o];
          }
#pragma unroll
          for (int s = 0; s < 2; s++) {
            const int u = b * 2 + s;
            v2i afrag[MT];
#pragma unroll
            for (int i = 0; i < MT; i++) afrag[i] = afg[u][i];
#pragma unroll
            for (int j = 0; j < NPW; j++) {
              v2i bfrag;
              bfrag[0] = (int)wv[j][2 * s];
              bfrag[1] = (int)wv[j][2 * s + 1];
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
#pragma unroll
      for (int i = 0; i < MT; i++) pa[i] += GRP / 8;
    }
  }

  const int ncols = WV * NPW;
  const int nthreads = WV * SK * WAVE32;

  if constexpr (Bits == 8) {
    if (SK == 1) {
      if (n0 >= N) return;
#pragma unroll
      for (int j = 0; j < NPW; j++) {
        const int n = (nt0 + j) * 16 + (lane & 15);
        if (n >= N) continue;
#pragma unroll
        for (int i = 0; i < MT; i++) {
          const int mb = (mt0 + i) * 16 + 8 * (lane >> 4);
#pragma unroll
          for (int e = 0; e < 8; e++) {
            const int m = mb + e;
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
      const int m = (mt0 + i) * 16 + 8 * (l >> 4) + (off >> 5);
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
__global__ __launch_bounds__(R4D_W4A8_BOUNDS(NPW)) void r4d_gemm_w4a8_nt_m64_kernel(
    const signed char* __restrict__ A, const float* __restrict__ Ascale,
    const unsigned* __restrict__ Wq, const unsigned* __restrict__ Ws,
    const float* __restrict__ Asum, __hip_bfloat16* __restrict__ C,
    int M, int K, int N, int WV, int SK) {
  r4d_gemm_wa8_nt_m64_body<4, MT, NPW, NT, ASYM>(A, Ascale, Wq, Ws, Asum, C, M, K, N, WV, SK);
}

template <int MT, int NPW, bool NT, bool ASYM>
__global__ __launch_bounds__(R4D_W4A8_BOUNDS(NPW)) void r4dchain_gemm_w4a8_nt_m64(
    const signed char* __restrict__ A, const float* __restrict__ Ascale,
    const unsigned* __restrict__ Wq, const unsigned* __restrict__ Ws,
    const float* __restrict__ Asum, __hip_bfloat16* __restrict__ C,
    int M, int K, int N, int WV, int SK) {
  r4d_chain_wait_vec();
  r4d_gemm_wa8_nt_m64_body<4, MT, NPW, NT, ASYM>(A, Ascale, Wq, Ws, Asum, C, M, K, N, WV, SK);
  r4d_chain_done();
}

template <int MT, int NPW, bool NT>
__global__ __launch_bounds__(R4D_W8A8_BOUNDS(MT, NPW)) void r4d_gemm_w8a8_nt_m64_kernel(
    const signed char* __restrict__ A, const float* __restrict__ Ascale,
    const unsigned* __restrict__ Wq, const unsigned short* __restrict__ Ws,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int WV, int SK) {
  r4d_gemm_wa8_nt_m64_body<8, MT, NPW, NT, false>(A, Ascale, Wq, Ws, nullptr, C, M, K, N, WV, SK);
}

template <int MT, int NPW, bool NT>
__global__ __launch_bounds__(R4D_W8A8_BOUNDS(MT, NPW)) void r4dchain_gemm_w8a8_nt_m64(
    const signed char* __restrict__ A, const float* __restrict__ Ascale,
    const unsigned* __restrict__ Wq, const unsigned short* __restrict__ Ws,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int WV, int SK) {
  r4d_chain_wait_vec();
  r4d_gemm_wa8_nt_m64_body<8, MT, NPW, NT, false>(A, Ascale, Wq, Ws, nullptr, C, M, K, N, WV, SK);
  r4d_chain_done();
}

void r4d_gemm_w4a8_impl(long a, long ascale, long wq, long ws, long asum, long c,
                        int M, int K, int N, int WV, int SK, int MB, int NPW, int NT,
                        bool asym, long stream, bool chain = false) {
  if (M < 1 || M > R4D_GEMM_W4A8_MAX_M)
    throw std::runtime_error("r4d gemm_w4a8_nt_m64: M out of range");
  if (N % 16) throw std::runtime_error("r4d gemm_w4a8_nt_m64: N must be a multiple of 16");
  if (K % (SK * R4D_GEMM_W4A8_GROUP))
    throw std::runtime_error("r4d gemm_w4a8_nt_m64: K must be divisible by SK*group");
  if (WV * SK * WAVE32 > R4D_W4A8_BOUNDS(NPW))
    throw std::runtime_error("r4d gemm_w4a8_nt_m64: WV*SK*32 exceeds this tile's launch bound");
  if (MB < 1 || MB > 4) throw std::runtime_error("r4d gemm_w4a8_nt_m64: MB must be 1..4");
  if (NPW != 1 && NPW != 2 && NPW != 4 && NPW != 8)
    throw std::runtime_error("r4d gemm_w4a8_nt_m64: NPW must be 1, 2, 4 or 8");
  const int ntiles = N / 16, mtiles = (M + 15) / 16;
  const int ncols = WV * NPW;
  dim3 grid((ntiles + ncols - 1) / ncols, (mtiles + MB - 1) / MB), block(WV * SK * WAVE32);
  size_t smem = (size_t)ncols * SK * 256 * sizeof(float);
  if (smem > 64 * 1024) throw std::runtime_error("r4d gemm_w4a8_nt_m64: WV*NPW*SK too large");
  auto Ap = (const signed char*)a;
  auto Sp = (const float*)ascale;
  auto Wp = (const unsigned*)wq;
  auto Zp = (const unsigned*)ws;
  auto Up = (const float*)asum;
  auto Cp = (__hip_bfloat16*)c;
  hipStream_t st = (hipStream_t)stream;
#define LAUNCH(MT, NP, TT, AS) do { if (chain) \
    hipLaunchKernelGGL((r4dchain_gemm_w4a8_nt_m64<MT, NP, TT, AS>), \
    grid, block, smem, st, Ap, Sp, Wp, Zp, Up, Cp, M, K, N, WV, SK); else \
    hipLaunchKernelGGL((r4d_gemm_w4a8_nt_m64_kernel<MT, NP, TT, AS>), \
    grid, block, smem, st, Ap, Sp, Wp, Zp, Up, Cp, M, K, N, WV, SK); } while (0)
#define LAUNCH_MB(NP, TT, AS) switch (MB) { \
    case 1: LAUNCH(1, NP, TT, AS); break; \
    case 2: LAUNCH(2, NP, TT, AS); break; \
    case 3: LAUNCH(3, NP, TT, AS); break; \
    case 4: LAUNCH(4, NP, TT, AS); break; \
    default: throw std::runtime_error("r4d gemm_w4a8_nt_m64: MB unsupported"); }
#define LAUNCH_NPW(TT, AS) switch (NPW) { \
    case 1: LAUNCH_MB(1, TT, AS); break; \
    case 2: LAUNCH_MB(2, TT, AS); break; \
    case 4: LAUNCH_MB(4, TT, AS); break; \
    case 8: LAUNCH_MB(8, TT, AS); break; \
    default: throw std::runtime_error("r4d gemm_w4a8_nt_m64: NPW must be 1, 2, 4 or 8"); }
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
  if (M < 1 || M > R4D_GEMM_W8A8_MAX_M)
    throw std::runtime_error("r4d gemm_w8a8_nt_m64: M out of range");
  if (N % 16) throw std::runtime_error("r4d gemm_w8a8_nt_m64: N must be a multiple of 16");
  if (K % (SK * R4D_GEMM_W8A8_GROUP))
    throw std::runtime_error("r4d gemm_w8a8_nt_m64: K must be divisible by SK*group");
  if (WV * SK * WAVE32 > R4D_W8A8_BOUNDS(MB, NPW))
    throw std::runtime_error("r4d gemm_w8a8_nt_m64: WV*SK*32 exceeds this tile's launch bound");
  if (MB < 1 || MB > 4) throw std::runtime_error("r4d gemm_w8a8_nt_m64: MB must be 1..4");
  if (NPW != 1 && NPW != 2 && NPW != 4 && NPW != 8)
    throw std::runtime_error("r4d gemm_w8a8_nt_m64: NPW must be 1, 2, 4 or 8");
  const int ntiles = N / 16, mtiles = (M + 15) / 16;
  const int ncols = WV * NPW;
  dim3 grid((ntiles + ncols - 1) / ncols, (mtiles + MB - 1) / MB), block(WV * SK * WAVE32);
  size_t smem = (size_t)ncols * SK * 256 * sizeof(float);
  if (smem > 64 * 1024) throw std::runtime_error("r4d gemm_w8a8_nt_m64: WV*NPW*SK too large");
  auto Ap = (const signed char*)a;
  auto Sp = (const float*)ascale;
  auto Wp = (const unsigned*)wq;
  auto Zp = (const unsigned short*)ws;
  auto Cp = (__hip_bfloat16*)c;
  hipStream_t st = (hipStream_t)stream;
#define LAUNCH8(MT, NP, TT) hipLaunchKernelGGL((chain ? r4dchain_gemm_w8a8_nt_m64<MT, NP, TT> \
                                                      : r4d_gemm_w8a8_nt_m64_kernel<MT, NP, TT>), \
    grid, block, smem, st, Ap, Sp, Wp, Zp, Cp, M, K, N, WV, SK)
#define LAUNCH8_MB4(NP, TT) switch (MB) { \
    case 1: LAUNCH8(1, NP, TT); break; \
    case 2: LAUNCH8(2, NP, TT); break; \
    case 3: LAUNCH8(3, NP, TT); break; \
    case 4: LAUNCH8(4, NP, TT); break; \
    default: throw std::runtime_error("r4d gemm_w8a8_nt_m64: MB unsupported"); }
#define LAUNCH8_MB2(NP, TT) switch (MB) { \
    case 1: LAUNCH8(1, NP, TT); break; \
    case 2: LAUNCH8(2, NP, TT); break; \
    default: throw std::runtime_error("r4d gemm_w8a8_nt_m64: MB*NPW > 8 would spill"); }
#define LAUNCH8_MB1(NP, TT) switch (MB) { \
    case 1: LAUNCH8(1, NP, TT); break; \
    default: throw std::runtime_error("r4d gemm_w8a8_nt_m64: MB*NPW > 8 would spill"); }
#define LAUNCH8_NPW(TT) switch (NPW) { \
    case 1: LAUNCH8_MB4(1, TT); break; \
    case 2: LAUNCH8_MB4(2, TT); break; \
    case 4: LAUNCH8_MB2(4, TT); break; \
    case 8: LAUNCH8_MB1(8, TT); break; \
    default: throw std::runtime_error("r4d gemm_w8a8_nt_m64: NPW must be 1, 2, 4 or 8"); }
  if (NT) { LAUNCH8_NPW(true); } else { LAUNCH8_NPW(false); }
#undef LAUNCH8_NPW
#undef LAUNCH8_MB1
#undef LAUNCH8_MB2
#undef LAUNCH8_MB4
#undef LAUNCH8
}

void multi_user_point(const RadArgs* a, long long M, long long N, long long K, Cfg* c) {
    if (M <= 32 || M > 64) return;
    R4dGemmCfg cv;
    r4d_cfg_gemm(a, &cv);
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

void r4d_gemm_w4a8_nt_m64(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                          int WV, int SK, int MB, int NPW, int NT, long stream) {
  r4d_gemm_w4a8_impl(a, ascale, wq, ws, 0, c, M, K, N, WV, SK, MB, NPW, NT, false, stream);
}

void r4d_gemm_w4a8_asym_nt_m64(long a, long ascale, long wq, long ws, long asum, long c,
                               int M, int K, int N, int WV, int SK, int MB, int NPW, int NT,
                               long stream) {
  if (!asum) throw std::runtime_error("r4d gemm_w4a8_asym_nt_m64: asum is required");
  r4d_gemm_w4a8_impl(a, ascale, wq, ws, asum, c, M, K, N, WV, SK, MB, NPW, NT, true, stream);
}

int r4d_gemm_w4a8_nt_m64_max_m(void) { return R4D_GEMM_W4A8_MAX_M; }
int r4d_gemm_w4a8_nt_m64_group(void) { return R4D_GEMM_W4A8_GROUP; }

void r4d_gemm_w8a8_nt_m64(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                          int WV, int SK, int MB, int NPW, int NT, long stream) {
  gemm_w8a8_m64_impl(a, ascale, wq, ws, c, M, K, N, WV, SK, MB, NPW, NT, stream, false);
}

int r4d_gemm_w8a8_nt_m64_max_m(void) { return R4D_GEMM_W8A8_MAX_M; }
int r4d_gemm_w8a8_nt_m64_group(void) { return R4D_GEMM_W8A8_GROUP; }
int r4d_gemm_w8a8_nt_m64_kpb(void)   { return R4D_GEMM_W8A8_KPB; }

// ============================================================== the plugin ABI entry points

extern "C" int r4d_rad_gemm_w4a8_m64(const RadArgs* a, RadStream s) {
    GemmOps g;
    int rc = gemm_ops(a, &g, 1);
    if (rc != RAD_OK) return rc;
    if (g.N % 16) return R4D_NO(RAD_E_SHAPE);
    if (g.M > r4d_gemm_w4a8_nt_m64_max_m()) return R4D_NO(RAD_E_SHAPE);
    if (!g.ascale) return R4D_NO(RAD_E_INVAL);
    const int group = r4d_gemm_w4a8_nt_m64_group();
    Cfg c;
    rc = cfg_for(a, g.K, g.M, group, BR_NPW, &c);
    if (rc != RAD_OK) return rc;
    multi_user_point(a, g.M, g.N, g.K, &c);

    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && g.M <= 64;
    if (is_asym(a)) {
        if (!g.asum) return R4D_NO(RAD_E_INVAL);
        R4D_TRY("gemm_w4a8_asym_nt_m64",
            r4d_gemm_w4a8_impl(r4d_addr(g.a), r4d_addr(g.ascale), r4d_addr(g.b),
                               r4d_addr(g.bscale), r4d_addr(g.asum), r4d_addr(g.y),
                               (int)g.M, (int)g.K, (int)g.N, c.wv, c.sk, c.mb, c.npw,
                               c.nt, true, (long)(uintptr_t)s, chain));
        return RAD_OK;
    }
    R4D_TRY("gemm_w4a8_nt_m64",
        r4d_gemm_w4a8_impl(r4d_addr(g.a), r4d_addr(g.ascale), r4d_addr(g.b),
                           r4d_addr(g.bscale), 0, r4d_addr(g.y),
                           (int)g.M, (int)g.K, (int)g.N, c.wv, c.sk, c.mb, c.npw, c.nt,
                           false, (long)(uintptr_t)s, chain));
    return RAD_OK;
}

extern "C" int r4d_rad_gemm_w8a8_m64(const RadArgs* a, RadStream s) {
    GemmOps g;
    int rc = gemm_ops(a, &g, 1);
    if (rc != RAD_OK) return rc;
    if (g.N % 16) return R4D_NO(RAD_E_SHAPE);
    if (g.M > r4d_gemm_w8a8_nt_m64_max_m()) return R4D_NO(RAD_E_SHAPE);
    if (!g.ascale) return R4D_NO(RAD_E_INVAL);
    const int group = r4d_gemm_w8a8_nt_m64_group();
    Cfg c;
    rc = cfg_for(a, g.K, g.M, group, BR_MBNPW, &c);
    if (rc != RAD_OK) return rc;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && g.M <= 64;
    R4D_TRY("gemm_w8a8_nt_m64",
        gemm_w8a8_m64_impl(r4d_addr(g.a), r4d_addr(g.ascale), r4d_addr(g.b),
                           r4d_addr(g.bscale), r4d_addr(g.y),
                           (int)g.M, (int)g.K, (int)g.N, c.wv, c.sk, c.mb, c.npw, c.nt,
                           (long)(uintptr_t)s, chain));
    return RAD_OK;
}
