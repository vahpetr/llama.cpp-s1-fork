// r4d_gemm_wa8_tiled.hip -- unified W4A8 (symmetric + asymmetric) and W8A8 tiled prefill GEMMs,
// gfx1201. Parameterized by Bits (4 or 8) over the shared double-buffered LDS skeleton, XOR
// swizzle, magic-bias epilogue, and 15-arm variant dispatch.
#include "r4d.h"
#include "r4d_gemm_args.h"
#include "r4d_common.h"
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <stdexcept>

namespace {

typedef int      v2i_t __attribute__((ext_vector_type(2)));
typedef int      v8i_t __attribute__((ext_vector_type(8)));
typedef float    v8f_t __attribute__((ext_vector_type(8)));
typedef unsigned u4v_t __attribute__((ext_vector_type(4)));
typedef float    v4f_t __attribute__((ext_vector_type(4)));

template <bool BSIGNED>
__device__ __forceinline__ v8i_t tmmai(v2i_t a, v2i_t b, v8i_t c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, BSIGNED, b, c, false);
}

__device__ __forceinline__ v2i_t tdequant4(unsigned w) {
  v2i_t r;
  r[0] = (int)((w << 4) & 0xF0F0F0F0u);
  r[1] = (int)(w & 0xF0F0F0F0u);
  return r;
}

template <int Bits, int WM, int WN, int TM, int TN, int ASYM, int UNR>
__global__ __launch_bounds__(WM * WN * 32, 8) void r4d_gemm_wa8_tiled_kernel(
    const signed char* __restrict__ A, const float* __restrict__ Ascale,
    const unsigned* __restrict__ Wq, const unsigned* __restrict__ Ws,
    const float* __restrict__ Asum, __hip_bfloat16* __restrict__ C, int M, int K, int N) {
  constexpr int KPB   = Bits == 4 ? 64 : 32;
  constexpr int BK    = Bits == 4 ? 64 : 32;
  constexpr int GRP   = Bits == 4 ? R4D_GEMM_W4A8_GROUP : R4D_GEMM_W8A8_GROUP;
  constexpr int BM    = WM * TM * 16, BN = WN * TN * 16;
  constexpr int NTILE = BN / 16;
  constexpr int AW    = BM * BK / 4;
  constexpr int WW    = Bits == 4 ? (NTILE * 128) : (NTILE * BK * 4);
  constexpr bool BIAS = !ASYM;
  constexpr int ASW_M2 = (BK / 8) - 1;

  __shared__ unsigned lds_a[2][AW];
  __shared__ unsigned lds_w[2][WW];

  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int wm = wave / WN, wn = wave % WN;
  const int bx = blockIdx.x;
  const int m0 = blockIdx.y * BM, n0 = bx * BN;
  const int kpb = K / KPB, nsz = K / GRP;
  constexpr int NT_ = WM * WN * 32;

  v8f_t acc[TN][TM];
#pragma unroll
  for (int j = 0; j < TN; j++)
#pragma unroll
    for (int i = 0; i < TM; i++) acc[j][i] = (v8f_t)(0.f);
  v8i_t g[TN][TM];
  float csum[TN];
#pragma unroll
  for (int j = 0; j < TN; j++) csum[j] = 0.f;
  unsigned scv[TN];

#define ASW(r, c) ((r) * (BK / 4) + ((c) ^ ((((ASYM ? (r) : ((r) >> 1)) & ASW_M2) << 1))))

  constexpr int APT = (AW + NT_ - 1) / NT_;
  constexpr bool APAD = (AW % NT_) != 0;
  unsigned ra[APT];

  constexpr int WPT   = Bits == 4 ? (WW / NT_) : 1;
  constexpr int WPT4  = Bits == 4 ? ((WW / 4) / NT_) : 1;
  constexpr bool W128 = Bits == 4 && WPT4 > 0 && (WW / 4) % NT_ == 0;
  unsigned rw[WPT > 0 ? WPT : 1];
  u4v_t rw4[WPT4 > 0 ? WPT4 : 1];

  constexpr int WWP  = NTILE * BK;
  constexpr int WPTU = Bits == 8 ? ((WWP + NT_ - 1) / NT_) : 1;
  constexpr bool WPAD = Bits == 8 && (WWP % NT_) != 0;
  u4v_t rwu[WPTU];

  auto issue = [&](int kk) {
    if constexpr (Bits == 4) {
      if constexpr (W128) {
#pragma unroll
        for (int x = 0; x < WPT4; x++) {
          const int t = tid + x * NT_, tl = t / 32, off4 = t % 32;
          rw4[x] = *(const u4v_t*)(Wq + (((size_t)(n0 / 16 + tl) * (size_t)kpb + (size_t)(kk / KPB)) *
                                         128 + (size_t)off4 * 4));
        }
      }
    } else {
#pragma unroll
      for (int x = 0; x < WPTU; x++) {
        const int t = tid + x * NT_;
        if (WPAD && t >= WWP) continue;
        const int tl = t / BK, rem = t % BK, kh = rem / 32, ln = rem % 32;
        rwu[x] = *((const u4v_t*)Wq +
                   (((size_t)(n0 / 16 + tl) * (size_t)kpb + (size_t)(kk / KPB + kh)) * 32 + (size_t)ln));
      }
    }
#pragma unroll
    for (int x = 0; x < APT; x++) {
      const int t = tid + x * NT_, r = t / (BK / 4), c = t % (BK / 4);
      if (APAD && t >= AW) continue;
      const int mm = m0 + r < M ? m0 + r : M - 1;
      ra[x] = *(const unsigned*)(A + (size_t)mm * (size_t)K + (size_t)(kk + c * 4));
    }
    if constexpr (Bits == 4 && !W128) {
#pragma unroll
      for (int x = 0; x < WPT; x++) {
        const int t = tid + x * NT_, tl = t / 128, off = t % 128;
        rw[x] = Wq[(((size_t)(n0 / 16 + tl) * (size_t)kpb + (size_t)(kk / KPB)) * 128 + (size_t)off)];
      }
    }
  };
  auto commit = [&](int buf) {
    if constexpr (Bits == 4) {
      if constexpr (W128) {
#pragma unroll
        for (int x = 0; x < WPT4; x++) *(u4v_t*)(lds_w[buf] + (tid + x * NT_) * 4) = rw4[x];
      }
    } else {
#pragma unroll
      for (int x = 0; x < WPTU; x++) {
        const int t = tid + x * NT_;
        if (WPAD && t >= WWP) continue;
        const int tl = t / BK, rem = t % BK, kh = rem / 32, ln = rem % 32;
        *(u4v_t*)(lds_w[buf] + (size_t)tl * (BK * 4) + ln * (BK / 8) + kh * 4) = rwu[x];
      }
    }
#pragma unroll
    for (int x = 0; x < APT; x++) {
      const int t = tid + x * NT_, r = t / (BK / 4), c = t % (BK / 4);
      if (APAD && t >= AW) continue;
      lds_a[buf][ASW(r, c)] = ra[x];
    }
    if constexpr (Bits == 4 && !W128) {
#pragma unroll
      for (int x = 0; x < WPT; x++) lds_w[buf][tid + x * NT_] = rw[x];
    }
  };

  issue(0);
  commit(0);
  __syncthreads();

  for (int kg = 0, it = 0; kg < K; kg += BK * UNR) {
#pragma unroll
    for (int h = 0; h < UNR; h++, it++) {
      const int k0 = kg + h * BK;
      const int buf = it & 1;
      if (k0 + BK < K) issue(k0 + BK);

      const bool first_half = (k0 % GRP) == 0;
      if ((k0 % GRP) == 0) {
#pragma unroll
        for (int j = 0; j < TN; j++) {
          const unsigned idx =
              (unsigned)(((n0 / 16 + wn * TN + j) * nsz + (k0 / GRP)) * 16 + (lane & 15));
          if constexpr (Bits == 4) scv[j] = Ws[idx];
          else                     scv[j] = (unsigned)((const unsigned short*)Ws)[idx];
        }
      }
#pragma unroll
      for (int u = 0; u < BK / 16; u++) {
        v2i_t af[TM];
#pragma unroll
        for (int i = 0; i < TM; i++) {
          const int row = (wm * TM + i) * 16 + (lane & 15);
          const unsigned* pa = lds_a[buf] + ASW(row, u * 4 + 2 * (lane >> 4));
          af[i][0] = (int)pa[0];
          af[i][1] = (int)pa[1];
        }
#pragma unroll
        for (int j = 0; j < TN; j++) {
          v2i_t bf;
          if constexpr (Bits == 4) {
            const u4v_t wv = *(const u4v_t*)(lds_w[buf] + (size_t)(wn * TN + j) * 128 + lane * 4);
            bf = tdequant4(wv[u]);
          } else {
            bf = *(const v2i_t*)(lds_w[buf] + (size_t)(wn * TN + j) * (BK * 4) +
                                 lane * (BK / 8) + u * 2);
          }
#pragma unroll
          for (int i = 0; i < TM; i++)
            g[j][i] = (first_half && u == 0)
                          ? tmmai<!ASYM>(af[i], bf, (v8i_t)(BIAS ? 0x4B400000 : 0))
                          : tmmai<!ASYM>(af[i], bf, g[j][i]);
        }
      }

      if ((k0 + BK) % GRP == 0) {
        float sc[TN];
#pragma unroll
        for (int j = 0; j < TN; j++)
          sc[j] = __half2float(__ushort_as_half((unsigned short)(scv[j] & 0xFFFFu)));
        if constexpr (BIAS) {
#pragma unroll
          for (int j = 0; j < TN; j++) csum[j] += sc[j];
        }
        float z16[TN];
        if constexpr (ASYM) {
#pragma unroll
          for (int j = 0; j < TN; j++) {
            const float nz = __half2float(__ushort_as_half((unsigned short)(scv[j] >> 16)));
            z16[j] = 16.f * (-nz - 1024.f);
          }
        }
        const int Mpad = ((M + 15) / 16) * 16;
#pragma unroll
        for (int i = 0; i < TM; i++) {
          float as[8];
          if constexpr (ASYM) {
            int rb = m0 + (wm * TM + i) * 16 + 8 * (lane >> 4);
            rb = rb < Mpad - 8 ? rb : Mpad - 8;
            const v4f_t* pv = (const v4f_t*)(Asum + (size_t)(k0 / GRP) * Mpad + rb);
            const v4f_t v0 = pv[0], v1 = pv[1];
#pragma unroll
            for (int e = 0; e < 4; e++) { as[e] = v0[e]; as[e + 4] = v1[e]; }
          }
#pragma unroll
          for (int j = 0; j < TN; j++)
#pragma unroll
            for (int e = 0; e < 8; e++) {
              float v = BIAS ? __uint_as_float((unsigned)g[j][i][e]) : (float)g[j][i][e];
              if constexpr (ASYM) v = fmaf(-z16[j], as[e], v);
              acc[j][i][e] = fmaf(v, sc[j], acc[j][i][e]);
            }
        }
      }
      if (k0 + BK < K) commit(buf ^ 1);
      __syncthreads();
    }
  }
#undef ASW

  if constexpr (BIAS) {
#pragma unroll
    for (int j = 0; j < TN; j++) {
      const float d = -12582912.0f * csum[j];
#pragma unroll
      for (int i = 0; i < TM; i++)
#pragma unroll
        for (int e = 0; e < 8; e++) acc[j][i][e] += d;
    }
  }

#pragma unroll
  for (int j = 0; j < TN; j++)
#pragma unroll
    for (int i = 0; i < TM; i++)
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const int n = n0 + (wn * TN + j) * 16 + (lane & 15);
        const int m = m0 + (wm * TM + i) * 16 + 8 * (lane >> 4) + e;
        if (n < N && m < M) {
          if constexpr (Bits == 4)
            C[(size_t)m * N + n] = (__hip_bfloat16)(acc[j][i][e] * Ascale[m] * 0.0625f);
          else
            C[(size_t)m * N + n] = (__hip_bfloat16)(acc[j][i][e] * Ascale[m]);
        }
      }
}

template <int Bits, int WM, int WN, int TM, int TN, int ASYM, int UNR>
void r4d_tiled_launch(long a, long ascale, long wq, long ws, long asum, long c, int M, int K,
                      int N, long stream) {
  constexpr int BM = WM * TM * 16, BN = WN * TN * 16;
  if (N % BN)
    throw std::runtime_error("r4d gemm_wa8_tiled: N is not a multiple of this variant's block");
  dim3 grid(N / BN, (M + BM - 1) / BM), block(WM * WN * 32);
  hipLaunchKernelGGL((r4d_gemm_wa8_tiled_kernel<Bits, WM, WN, TM, TN, ASYM, UNR>), grid, block, 0,
                     (hipStream_t)stream, (const signed char*)a, (const float*)ascale,
                     (const unsigned*)wq, (const unsigned*)ws, (const float*)asum,
                     (__hip_bfloat16*)c, M, K, N);
}

template <int Bits>
void r4d_gemm_wa8_tiled_impl(long a, long ascale, long wq, long ws, long asum, long c,
                             int M, int K, int N, long stream, int variant, bool asym) {
  constexpr int GRP  = Bits == 4 ? R4D_GEMM_W4A8_GROUP : R4D_GEMM_W8A8_GROUP;
  constexpr int BK   = Bits == 4 ? 64 : 32;
  constexpr int UNRG = GRP / BK;
  if (N % 256) throw std::runtime_error("r4d gemm_wa8_tiled: N must be a multiple of 256");
  if (K % GRP) throw std::runtime_error("r4d gemm_wa8_tiled: K must be a multiple of the scale group");
  if (M < 1)   throw std::runtime_error("r4d gemm_wa8_tiled: M must be positive");
#define R4D_TL(...) r4d_tiled_launch<Bits, __VA_ARGS__>(a, ascale, wq, ws, asum, c, M, K, N, stream)
  if constexpr (Bits == 4) {
    if (asym) {
      R4D_TL(2, 8, 4, 2, 1, 1);
      return;
    }
  }
  switch (variant) {
    case 6:   R4D_TL(2, 8, 2, 2, 0, UNRG); break;
    case 10:  R4D_TL(2, 8, 3, 2, 0, UNRG); break;
    case 12:  R4D_TL(2, 8, 3, 1, 0, UNRG); break;
    case 57:  R4D_TL(2, 8, 5, 1, 0, UNRG); break;
    case 59:  R4D_TL(2, 8, 4, 1, 0, UNRG); break;
    case 114: R4D_TL(1, 8, 5, 1, 0, UNRG); break;
    case 124: R4D_TL(1, 8, 4, 1, 0, UNRG); break;
    case 125: R4D_TL(1, 8, 7, 1, 0, UNRG); break;
    case 126: R4D_TL(1, 8, 10, 1, 0, UNRG); break;
    case 128: R4D_TL(1, 8, 2, 1, 0, UNRG); break;
    case 129: R4D_TL(1, 8, 3, 1, 0, UNRG); break;
    case 138: R4D_TL(1, 16, 3, 1, 0, UNRG); break;
    case 139: R4D_TL(1, 16, 7, 1, 0, UNRG); break;
    case 146: R4D_TL(1, 8, 9, 1, 0, UNRG); break;
    default:  R4D_TL(2, 8, 4, 2, 0, UNRG); break;
  }
#undef R4D_TL
}

}  // namespace

void r4d_gemm_w4a8_tiled(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                         long stream, int variant) {
  r4d_gemm_wa8_tiled_impl<4>(a, ascale, wq, ws, 0, c, M, K, N, stream, variant, false);
}

void r4d_gemm_w4a8_asym_tiled(long a, long ascale, long wq, long ws, long asum, long c, int M,
                              int K, int N, long stream, int variant) {
  if (!asum) throw std::runtime_error("r4d gemm_w4a8_asym_tiled: asum is required");
  r4d_gemm_wa8_tiled_impl<4>(a, ascale, wq, ws, asum, c, M, K, N, stream, variant, true);
}

void r4d_gemm_w8a8_tiled(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                         long stream, int variant) {
  r4d_gemm_wa8_tiled_impl<8>(a, ascale, wq, ws, 0, c, M, K, N, stream, variant, false);
}

// ============================================================== the plugin ABI entry points

extern "C" int r4d_rad_gemm_w4a8_tiled(const RadArgs* a, RadStream s) {
    GemmOps g;
    int rc = gemm_ops(a, &g, 1);
    if (rc != RAD_OK) return rc;
    if (!g.ascale) return R4D_NO(RAD_E_INVAL);
    if (g.N % 256) return R4D_NO(RAD_E_SHAPE);
    if (g.K % R4D_GEMM_W4A8_GROUP) return R4D_NO(RAD_E_SHAPE);
    R4dTileCfg tv;
    r4d_cfg_tiled(a, &tv);
    rc = tile_ok(&tv, g.N);
    if (rc != RAD_OK) return rc;

    if (is_asym(a)) {
        if (!g.asum) return R4D_NO(RAD_E_INVAL);
        R4D_TRY("gemm_w4a8_asym_tiled",
            r4d_gemm_w4a8_asym_tiled(r4d_addr(g.a), r4d_addr(g.ascale), r4d_addr(g.b),
                                     r4d_addr(g.bscale), r4d_addr(g.asum), r4d_addr(g.y),
                                     (int)g.M, (int)g.K, (int)g.N, (long)(uintptr_t)s,
                                     tv.variant));
        return RAD_OK;
    }
    R4D_TRY("gemm_w4a8_tiled",
        r4d_gemm_w4a8_tiled(r4d_addr(g.a), r4d_addr(g.ascale), r4d_addr(g.b), r4d_addr(g.bscale),
                            r4d_addr(g.y), (int)g.M, (int)g.K, (int)g.N, (long)(uintptr_t)s,
                            tv.variant));
    return RAD_OK;
}

extern "C" int r4d_rad_gemm_w8a8_tiled(const RadArgs* a, RadStream s) {
    GemmOps g;
    int rc = gemm_ops(a, &g, 1);
    if (rc != RAD_OK) return rc;
    if (!g.ascale) return R4D_NO(RAD_E_INVAL);
    if (is_asym(a)) return R4D_NO(RAD_E_UNSUPPORTED);
    if (g.N % 256) return R4D_NO(RAD_E_SHAPE);
    if (g.K % R4D_GEMM_W8A8_GROUP) return R4D_NO(RAD_E_SHAPE);
    R4dTileCfg tv;
    r4d_cfg_tiled(a, &tv);
    rc = tile_ok(&tv, g.N);
    if (rc != RAD_OK) return rc;
    R4D_TRY("gemm_w8a8_tiled",
        r4d_gemm_w8a8_tiled(r4d_addr(g.a), r4d_addr(g.ascale), r4d_addr(g.b), r4d_addr(g.bscale),
                            r4d_addr(g.y), (int)g.M, (int)g.K, (int)g.N, (long)(uintptr_t)s,
                            tv.variant));
    return RAD_OK;
}
