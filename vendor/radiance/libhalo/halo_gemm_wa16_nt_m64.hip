/* halo_gemm_wa16_nt_m64.hip -- unified 4-bit, 5-bit, and 8-bit-weight skinny GEMMs for M up to 64,
 * gfx1151.  C[M,N] = A[M,K] @ dequant(Wq)[N,K]^T, f16 A, bf16 C, fp32 accumulate.
 *
 * Parameterized by WPolicy (W4SymPolicy, W5Policy<HI>, W8Policy) over a single templated kernel
 * preserving identical gfx1151 ISA, __launch_bounds__(1024), and split-K reduction order.
 */
#include "halo.h"
#include "halo_gemm_args.h"
#include "halo_gdn_wmma.h"
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>

#define HALO_GEMM_W4_MAX_M 64
#define HALO_GEMM_W8_MAX_M 64
#define WAVE32 32

namespace {

typedef _Float16 v16h   __attribute__((ext_vector_type(16)));
typedef unsigned uint4v __attribute__((ext_vector_type(4)));

typedef __attribute__((address_space(1))) const uint4v*             halo_gw4;
typedef __attribute__((address_space(1))) const unsigned long long* halo_gu2;
typedef __attribute__((address_space(1))) const unsigned*           halo_gu1;

__device__ __forceinline__ v16h fragA(halo_gu2 p, int u, int bf) {
  union { unsigned long long w[4]; uint16_t h[16]; v16h f; } x;
  x.w[0] = p[4 * u];
  x.w[1] = p[4 * u + 1];
  x.w[2] = p[4 * u + 2];
  x.w[3] = p[4 * u + 3];
  if (!bf) return x.f;
  // bf16 input, as libr4d: bf16 -> f32 -> f16, nearest even, as narrow_f16_kernel.
  v16h f;
#pragma unroll
  for (int i = 0; i < 16; i++)
    f[i] = (_Float16)__builtin_bit_cast(float, (uint32_t)x.h[i] << 16);
  return f;
}

__device__ __forceinline__ unsigned spread16(unsigned n) {
  return ((n * 0x00204081u) & 0x01010101u) << 4;
}

__device__ __forceinline__ v8f mmah(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

__device__ __forceinline__ v16h interleave_pairs(const unsigned* lo, const unsigned* hd,
                                                 __half2 nz) {
  union { unsigned u[8]; __half2 h2[8]; v16h f; } x;
  x.u[0] = lo[0]; x.u[1] = lo[1]; x.u[2] = hd[0]; x.u[3] = hd[1];
  x.u[4] = lo[2]; x.u[5] = lo[3]; x.u[6] = hd[2]; x.u[7] = hd[3];
#pragma unroll
  for (int i = 0; i < 8; i++) x.h2[i] = __hadd2(x.h2[i], nz);
  return x.f;
}

struct W4SymPolicy {
  static constexpr int  kGroup       = HALO_GEMM_W4_GROUP;
  static constexpr int  kKpb         = 64;
  static constexpr int  kStepsPerBlk = 4;
  static constexpr bool kHasHi       = false;

  static __device__ __forceinline__ void dequant_pairs(unsigned w, unsigned* u) {
    const unsigned K64 = 0x64646464u;
    const unsigned t0 = (w & 0x0F0F0F0Fu) ^ 0x08080808u;
    const unsigned t1 = ((w >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u;
    u[0] = __builtin_amdgcn_perm(K64, t0, 0x05010400u);
    u[1] = __builtin_amdgcn_perm(K64, t0, 0x05030402u);
    u[2] = __builtin_amdgcn_perm(K64, t1, 0x05010400u);
    u[3] = __builtin_amdgcn_perm(K64, t1, 0x05030402u);
  }
  static __device__ __forceinline__ v16h dequant(const uint4v& wv, unsigned, int s, __half2 nz,
                                                 int lane) {
    const unsigned w = wv[s];
    const unsigned pw = (unsigned)__shfl_xor((int)w, 16);
    const bool hi = lane >> 4;
    unsigned lo[4], hd[4];
    dequant_pairs(hi ? pw : w, lo);
    dequant_pairs(hi ? w : pw, hd);
    return interleave_pairs(lo, hd, nz);
  }
};

template <bool HI>
struct W5Policy {
  static constexpr int  kGroup       = HALO_GEMM_W4_GROUP;
  static constexpr int  kKpb         = 64;
  static constexpr int  kStepsPerBlk = 4;
  static constexpr bool kHasHi       = HI;

  static __device__ __forceinline__ void dequant_pairs(unsigned w, unsigned hb, unsigned* u) {
    const unsigned K64 = 0x64646464u;
    const unsigned t0 = (w & 0x0F0F0F0Fu) | spread16(hb & 15u);
    const unsigned t1 = ((w >> 4) & 0x0F0F0F0Fu) | spread16(hb >> 4);
    u[0] = __builtin_amdgcn_perm(K64, t0, 0x05010400u);
    u[1] = __builtin_amdgcn_perm(K64, t0, 0x05030402u);
    u[2] = __builtin_amdgcn_perm(K64, t1, 0x05010400u);
    u[3] = __builtin_amdgcn_perm(K64, t1, 0x05030402u);
  }
  static __device__ __forceinline__ v16h dequant(const uint4v& wv, unsigned hv, int s, __half2 nz,
                                                 int lane) {
    const unsigned w   = wv[s];
    const unsigned hb  = (hv >> (8 * s)) & 0xFFu;
    const unsigned pw  = (unsigned)__shfl_xor((int)w, 16);
    const unsigned phb = (unsigned)__shfl_xor((int)hb, 16);
    const bool hi = lane >> 4;
    unsigned lo[4], hd[4];
    dequant_pairs(hi ? pw : w, hi ? phb : hb, lo);
    dequant_pairs(hi ? w : pw, hi ? hb : phb, hd);
    return interleave_pairs(lo, hd, nz);
  }
};

struct W8Policy {
  static constexpr int  kGroup       = HALO_GEMM_W8_GROUP;
  static constexpr int  kKpb         = 32;
  static constexpr int  kStepsPerBlk = 2;
  static constexpr bool kHasHi       = false;

  static __device__ __forceinline__ v16h dequant(const uint4v& wv, unsigned, int s, __half2 nz,
                                                 int lane) {
    const unsigned w0 = wv[2 * s], w1 = wv[2 * s + 1];
    const unsigned p0 = (unsigned)__shfl_xor((int)w0, 16);
    const unsigned p1 = (unsigned)__shfl_xor((int)w1, 16);
    const bool hi = lane >> 4;
    const unsigned d[4] = { hi ? p0 : w0, hi ? w0 : p0, hi ? p1 : w1, hi ? w1 : p1 };
    const unsigned K64 = 0x64646464u;
    union { unsigned u[8]; __half2 h2[8]; v16h f; } x;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      x.u[2 * i]     = __builtin_amdgcn_perm(K64, d[i], 0x05010400u);
      x.u[2 * i + 1] = __builtin_amdgcn_perm(K64, d[i], 0x05030402u);
    }
#pragma unroll
    for (int i = 0; i < 8; i++) x.h2[i] = __hadd2(x.h2[i], nz);
    return x.f;
  }
};

template <typename WPolicy, int MT, int NPW, bool NT, bool HasBf, bool ROT>
__global__ __launch_bounds__(1024) void halo_gemm_wa16_nt_m64_kernel(
    const unsigned short* __restrict__ A, const unsigned* __restrict__ Wq,
    const unsigned* __restrict__ Whi, const unsigned* __restrict__ Wsz,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int WV, int SK, int lda, int ldc,
    int bf) {
  extern __shared__ float red[];
  const int tid = threadIdx.x, wave = tid / WAVE32, lane = tid % WAVE32;
  const int col_local = wave / SK, ksplit = wave % SK;
  const int nt0 = (blockIdx.x * WV + col_local) * NPW;
  const int n0 = nt0 * 16;
  const int mt0 = blockIdx.y * MT;
  const int Ks = K / SK;
  const int groups = Ks / WPolicy::kGroup;
  const int kbase = ksplit * Ks;

  v8f acc[NPW][MT];
#pragma unroll
  for (int j = 0; j < NPW; j++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[j][i] = (v8f)(0.f);

  if (n0 < N) {
    unsigned aoff[MT];
#pragma unroll
    for (int i = 0; i < MT; i++)
      aoff[i] = rowGo((unsigned)lda, (mt0 + i) * 16, M - 1, lane) + (unsigned)kbase;
    halo_gu2 pa[MT];
    if constexpr (!ROT) {
#pragma unroll
      for (int i = 0; i < MT; i++) pa[i] = (halo_gu2)(const unsigned long long*)(A + aoff[i]);
    }

    const int kpb = K / WPolicy::kKpb;
    const int nsz = K / WPolicy::kGroup;
    halo_gw4 pw[NPW];
    halo_gu1 ph[NPW];
    halo_gu1 ps[NPW];
    const int ntlast = N / 16 - 1;
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      const int t = (nt0 + j) < ntlast ? (nt0 + j) : ntlast;
      pw[j] = (halo_gw4)(const uint4v*)(Wq) +
              (size_t)(t * kpb + kbase / WPolicy::kKpb) * WAVE32 + lane;
      if constexpr (WPolicy::kHasHi) {
        ph[j] = (halo_gu1)(const unsigned*)(Whi) +
                (size_t)(t * kpb + kbase / WPolicy::kKpb) * WAVE32 + lane;
      }
      ps[j] = (halo_gu1)(const unsigned*)(Wsz) +
              (size_t)(t * nsz + kbase / WPolicy::kGroup) * 16 + (lane & 15);
    }

    constexpr int bpg = WPolicy::kGroup / WPolicy::kKpb;
    // Small-window power-of-two channel rotation across the 4 KiB (16 ch x 256 B) Strix Halo
    // DRAM interleave period while keeping activation A L2-local. Instantiated only when
    // (groups % 2 == 0) and K hits a 4 KiB tile-stride alias so non-conflict shapes keep zero
    // register/instruction overhead.
    int gswz = 0;
    if constexpr (ROT) {
      constexpr int max_gmask = (WPolicy::kKpb == 32) ? 1 : 3;
      const int gpow = (groups & -groups) - 1;
      const int gmask = gpow < max_gmask ? gpow : max_gmask;
      const int ksh = (WPolicy::kKpb == 32) ? 0 : (gmask == 1 ? 1 : 0);
      gswz = __builtin_amdgcn_readfirstlane(((nt0 / NPW) ^ (ksplit >> ksh)) & gmask);
    }

    for (int g = 0; g < groups; g++) {
      const int gp = ROT ? (g ^ gswz) : g;
      const unsigned goff = ROT ? (unsigned)gp * (unsigned)WPolicy::kGroup : 0u;

      float sc[NPW];
      __half2 nz[NPW];
#pragma unroll
      for (int j = 0; j < NPW; j++) {
        const unsigned sz = ps[j][(size_t)gp * 16];
        sc[j] = __half2float(__ushort_as_half((unsigned short)(sz & 0xFFFFu)));
        nz[j] = __half2half2(__ushort_as_half((unsigned short)(sz >> 16)));
      }

      v8f g_acc[NPW][MT];
#pragma unroll
      for (int b = 0; b < bpg; b++) {
        uint4v wv[NPW];
        unsigned hv[NPW];
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          const size_t o = (size_t)(gp * bpg + b) * WAVE32;
          wv[j] = NT ? __builtin_nontemporal_load(&pw[j][o]) : pw[j][o];
          if constexpr (WPolicy::kHasHi)
            hv[j] = NT ? __builtin_nontemporal_load(&ph[j][o]) : ph[j][o];
          else
            hv[j] = 0u;
        }
#pragma unroll
        for (int s = 0; s < WPolicy::kStepsPerBlk; s++) {
          const int u = b * WPolicy::kStepsPerBlk + s;
          v16h afrag[MT];
#pragma unroll
          for (int i = 0; i < MT; i++) {
            const halo_gu2 pi = ROT ? (halo_gu2)(const unsigned long long*)(A + (aoff[i] + goff))
                                    : pa[i];
            afrag[i] = fragA(pi, u, HasBf ? bf : 0);
          }
#pragma unroll
          for (int j = 0; j < NPW; j++) {
            const v16h bfrag = WPolicy::dequant(wv[j], hv[j], s, nz[j], lane);
#pragma unroll
            for (int i = 0; i < MT; i++)
              g_acc[j][i] = u == 0 ? mmah(afrag[i], bfrag, (v8f)(0.f))
                                   : mmah(afrag[i], bfrag, g_acc[j][i]);
          }
        }
      }
#pragma unroll
      for (int j = 0; j < NPW; j++)
#pragma unroll
        for (int i = 0; i < MT; i++)
#pragma unroll
          for (int e = 0; e < 8; e++) acc[j][i][e] = fmaf(g_acc[j][i][e], sc[j], acc[j][i][e]);
      if constexpr (!ROT) {
#pragma unroll
        for (int i = 0; i < MT; i++) pa[i] += (WPolicy::kGroup / 16) * 4;
      }
    }
  }

  const int ncols = WV * NPW;
  const int nthreads = WV * SK * WAVE32;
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
      if (n < N && m < M) C[(size_t)m * ldc + n] = (__hip_bfloat16)v;
    }
  }
}

template <typename WPolicy, bool SupportNpw2, bool HasBf>
void launch_wa16_m64(const char* tag, long a, long wq, long whi, long wsz, long c,
                     int M, int K, int N, int WV, int SK, int MB, int NPW, int NT,
                     long stream, int lda, int ldc, int bf, int max_m) {
  if (!lda) lda = K;
  if (!ldc) ldc = N;
  if (M < 1 || (max_m > 0 && M > max_m))
    throw std::runtime_error(std::string(tag) + ": M out of range");
  if (N % 16) throw std::runtime_error(std::string(tag) + ": N must be a multiple of 16");
  if (K % (SK * WPolicy::kGroup))
    throw std::runtime_error(std::string(tag) + ": K must be divisible by SK*128");
  if (WV * SK * WAVE32 > 1024)
    throw std::runtime_error(std::string(tag) + ": threads/block > 1024");
  if (MB < 1 || MB > 4) throw std::runtime_error(std::string(tag) + ": MB must be 1..4");
  if constexpr (SupportNpw2) {
    if (NPW != 1 && NPW != 2 && NPW != 4)
      throw std::runtime_error(std::string(tag) + ": NPW must be 1, 2 or 4");
  } else {
    if (NPW != 1 && NPW != 4)
      throw std::runtime_error(std::string(tag) + ": NPW must be 1 or 4");
  }
  const int ntiles = N / 16, mtiles = (M + 15) / 16;
  const int ncols = WV * NPW;
  dim3 grid((ntiles + ncols - 1) / ncols, (mtiles + MB - 1) / MB), block(WV * SK * WAVE32);
  size_t smem = (size_t)ncols * SK * 256 * sizeof(float);
  if (smem > 64 * 1024) throw std::runtime_error(std::string(tag) + ": WV*NPW*SK too large");
  auto Ap = (const unsigned short*)a;
  auto Wp = (const unsigned*)wq;
  auto Hp = (const unsigned*)whi;
  auto Sp = (const unsigned*)wsz;
  auto Cp = (__hip_bfloat16*)c;
  hipStream_t st = (hipStream_t)stream;
  const int groups = (K / SK) / WPolicy::kGroup;
  constexpr int kAlign = (WPolicy::kKpb == 32) ? 256 : 512;
  const bool rot = ((groups & 1) == 0) && (K % kAlign == 0);
#define LAUNCH(MT, NP, TT, RT) hipLaunchKernelGGL((halo_gemm_wa16_nt_m64_kernel<WPolicy, MT, NP, TT, HasBf, RT>), \
    grid, block, smem, st, Ap, Wp, Hp, Sp, Cp, M, K, N, WV, SK, lda, ldc, bf)
#define LAUNCH_RT(MT, NP, TT) do { if (rot) { LAUNCH(MT, NP, TT, true); } else { LAUNCH(MT, NP, TT, false); } } while (0)
#define LAUNCH_MB(NP, TT) switch (MB) { \
    case 1: LAUNCH_RT(1, NP, TT); break; \
    case 2: LAUNCH_RT(2, NP, TT); break; \
    case 3: LAUNCH_RT(3, NP, TT); break; \
    case 4: LAUNCH_RT(4, NP, TT); break; \
    default: throw std::runtime_error(std::string(tag) + ": MB unsupported"); }
  if (NPW == 1) {
    if (NT) { LAUNCH_MB(1, true); } else { LAUNCH_MB(1, false); }
  } else if (NPW == 2) {
    if constexpr (SupportNpw2) {
      if (NT) { LAUNCH_MB(2, true); } else { LAUNCH_MB(2, false); }
    }
  } else {
    if (NT) { LAUNCH_MB(4, true); } else { LAUNCH_MB(4, false); }
  }
#undef LAUNCH_MB
#undef LAUNCH_RT
#undef LAUNCH
}

}  // namespace

void halo_gemm_w4a16_nt_m64(long a, long wq, long wsz, long c, int M, int K, int N,
                            int WV, int SK, int MB, int NPW, int NT, long stream) {
  launch_wa16_m64<W4SymPolicy, false, false>(
      "halo gemm_w4a16_nt_m64", a, wq, 0, wsz, c, M, K, N, WV, SK, MB, NPW, NT, stream, 0, 0, 0,
      HALO_GEMM_W4_MAX_M);
}

int halo_gemm_w4a16_nt_m64_max_m(void) { return HALO_GEMM_W4_MAX_M; }
int halo_gemm_w4a16_nt_m64_group(void) { return HALO_GEMM_W4_GROUP; }

void halo_gemm_w5a16_nt_m64(long a, long wq, long whi, long wsz, long c, int M, int K, int N,
                            int WV, int SK, int MB, int NPW, int NT, long stream, int lda, int ldc,
                            bool hi5, bool bf) {
  if (hi5)
    launch_wa16_m64<W5Policy<true>, false, true>(
        "halo gemm_w5a16_nt_m64", a, wq, whi, wsz, c, M, K, N, WV, SK, MB, NPW, NT, stream,
        lda, ldc, bf, HALO_GEMM_W4_MAX_M);
  else
    launch_wa16_m64<W5Policy<false>, false, true>(
        "halo gemm_w5a16_nt_m64", a, wq, whi, wsz, c, M, K, N, WV, SK, MB, NPW, NT, stream,
        lda, ldc, bf, HALO_GEMM_W4_MAX_M);
}

int halo_gemm_w5a16_nt_m64_max_m(void) { return HALO_GEMM_W4_MAX_M; }
int halo_gemm_w5a16_nt_m64_group(void) { return HALO_GEMM_W4_GROUP; }

void halo_gemm_w8a16_nt_m64(long a, long wq, long wsz, long c, int M, int K, int N,
                            int WV, int SK, int MB, int NPW, int NT, long stream) {
  launch_wa16_m64<W8Policy, true, false>(
      "halo gemm_w8a16_nt_m64", a, wq, 0, wsz, c, M, K, N, WV, SK, MB, NPW, NT, stream, 0, 0, 0, 0);
}

int halo_gemm_w8a16_nt_m64_max_m(void) { return HALO_GEMM_W8_MAX_M; }
int halo_gemm_w8a16_nt_m64_group(void) { return HALO_GEMM_W8_GROUP; }

// ============================================================== the plugin ABI entry points

extern "C" int halo_rad_gemm_w4a16_m64(const RadArgs* a, RadStream s) {
    GemmOps g;
    int rc = gemm_ops(a, &g, 1);
    if (rc != RAD_OK) return rc;
    if (g.N % 16) return HALO_NO(RAD_E_SHAPE);
    if (g.a->dtype != RAD_F16) return HALO_NO(RAD_E_DTYPE);
    if (g.M > halo_gemm_w4a16_nt_m64_max_m()) return HALO_NO(RAD_E_SHAPE);
    const int group = halo_gemm_w4a16_nt_m64_group();
    Cfg c;
    rc = cfg_for(a, g.K, g.M, group, BR_FLAT, &c);
    if (rc != RAD_OK) return rc;
    HALO_TRY("gemm_w4a16_nt_m64",
        halo_gemm_w4a16_nt_m64(halo_addr(g.a), halo_addr(g.b), halo_addr(g.bscale), halo_addr(g.y),
                               (int)g.M, (int)g.K, (int)g.N, c.wv, c.sk, c.mb, c.npw, c.nt,
                               (long)(uintptr_t)s));
    return RAD_OK;
}

static int w5_dispatch(const RadArgs* a, RadStream s, bool hi5) {
    GemmOps g;
    int rc = gemm_ops(a, &g, 1, /*parts=*/1);
    if (rc != RAD_OK) return rc;
    if (g.N % 16) return HALO_NO(RAD_E_SHAPE);
    /* BF16 is narrowed on load with the cast kernel's rounding (ported from libr4d). */
    const bool bf = g.a->dtype == RAD_BF16;
    if (g.a->dtype != RAD_F16 && !bf) return HALO_NO(RAD_E_DTYPE);
    MxParts mp;
    rc = mx_parts(a, &g, &mp);
    if (rc != RAD_OK) return rc;
    if (g.K % HALO_GEMM_W4_GROUP) return HALO_NO(RAD_E_SHAPE);
    const int group = halo_gemm_w5a16_nt_m64_group();
    const long long mc = std::min<long long>(g.M, halo_gemm_w5a16_nt_m64_max_m());
    Cfg c;
    rc = cfg_for(a, g.K, mc, group, BR_FLAT, &c);
    if (rc != RAD_OK) return rc;
    HaloGemmCfg tuned;
    halo_cfg_gemm(a, &tuned);
    if (tuned.mb <= 0) c.mb = std::min<long long>(4, (mc + 15) / 16);
    const long long Ntot = g.N, K = g.K, lda = mp.lda ? mp.lda : g.K;
    const long long nsz = K / HALO_GEMM_W4_GROUP;
    for (int p = 0; p < mp.n; ++p) {
        const long long n0 = mp.n0[p], np = mp.n1[p] - mp.n0[p];
        for (long long m0 = 0; m0 < g.M; m0 += mc) {
            const long long mm = std::min<long long>(mc, g.M - m0);
            HALO_TRY("gemm_w5a16_nt_m64",
                halo_gemm_w5a16_nt_m64(
                    halo_addr(g.a) + (m0 * lda + p * K) * 2,
                    halo_addr(g.b) + n0 * K / 2,
                    hi5 ? halo_addr(g.b) + Ntot * K / 2 + n0 * K / 8 : 0L,
                    halo_addr(g.bscale) + (n0 / 16) * nsz * 16 * 4,
                    halo_addr(g.y) + (m0 * Ntot + n0) * 2,
                    (int)mm, (int)K, (int)np, c.wv, c.sk, c.mb, c.npw, c.nt, (long)(uintptr_t)s,
                    (int)lda, (int)Ntot, hi5, bf));
        }
    }
    return RAD_OK;
}

extern "C" int halo_rad_gemm_w5a16_m64(const RadArgs* a, RadStream s) { return w5_dispatch(a, s, true); }
extern "C" int halo_rad_gemm_w4a16asym_m64(const RadArgs* a, RadStream s) { return w5_dispatch(a, s, false); }

extern "C" int halo_rad_gemm_w8a16_m64(const RadArgs* a, RadStream s) {
    GemmOps g;
    int rc = gemm_ops(a, &g, 1);
    if (rc != RAD_OK) return rc;
    if (g.N % 16) return HALO_NO(RAD_E_SHAPE);
    if (g.a->dtype != RAD_F16) return HALO_NO(RAD_E_DTYPE);
    if (g.M > halo_gemm_w8a16_nt_m64_max_m()) return HALO_NO(RAD_E_SHAPE);
    const int group = halo_gemm_w8a16_nt_m64_group();
    Cfg c;
    rc = cfg_for(a, g.K, g.M, group, BR_FLAT, &c);
    if (rc != RAD_OK) return rc;
    HALO_TRY("gemm_w8a16_nt_m64",
        halo_gemm_w8a16_nt_m64(halo_addr(g.a), halo_addr(g.b), halo_addr(g.bscale), halo_addr(g.y),
                               (int)g.M, (int)g.K, (int)g.N, c.wv, c.sk, c.mb, c.npw, c.nt,
                               (long)(uintptr_t)s));
    return RAD_OK;
}
