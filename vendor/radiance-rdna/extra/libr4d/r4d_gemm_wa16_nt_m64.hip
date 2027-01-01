// r4d_gemm_wa16_nt_m64.hip -- unified 4-bit, 5-bit, and 8-bit-weight skinny GEMMs for M up to 64,
// gfx1201.  C[M,N] = A[M,K] @ dequant(Wq)[N,K]^T, f16 (or bf16 for w5/w4asym) A, bf16 C, fp32 acc.
//
// Parameterized by WPolicy (W4SymPolicy, W5Policy<HI>, W8Policy) over a single templated kernel
// preserving identical ISA, __launch_bounds__(1024), and split-K reduction order.
#include "r4d.h"
#include "r4d_gemm_args.h"
#include "r4d_gemm_w4asym_split.h"
#include "r4d_gdn_wmma.h"
#include "r4d_chain.h"
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>

#define R4D_GEMM_W4_MAX_M 64
#define R4D_GEMM_W8_MAX_M 64
#define WAVE32 32

namespace {

typedef _Float16 v8h    __attribute__((ext_vector_type(8)));
typedef unsigned uint4v __attribute__((ext_vector_type(4)));

typedef __attribute__((address_space(1))) const uint4v*             r4d_gw4;
typedef __attribute__((address_space(1))) const unsigned long long* r4d_gu2;
typedef __attribute__((address_space(1))) const unsigned*           r4d_gu1;

__device__ __forceinline__ v8h fragA_f16(r4d_gu2 p, int u) {
  union { unsigned long long w[2]; v8h f; } x;
  x.w[0] = p[4 * u];
  x.w[1] = p[4 * u + 2];
  return x.f;
}

__device__ __forceinline__ v8h fragA_maybe_bf(r4d_gu2 p, int u, int bf) {
  union { unsigned long long w[2]; uint16_t h[8]; v8h f; } x;
  x.w[0] = p[4 * u];
  x.w[1] = p[4 * u + 2];
  if (!bf) return x.f;
  v8h f;
#pragma unroll
  for (int i = 0; i < 8; i++)
    f[i] = (_Float16)__builtin_bit_cast(float, (uint32_t)x.h[i] << 16);
  return f;
}

__device__ __forceinline__ unsigned spread16(unsigned n) {
  return ((n * 0x00204081u) & 0x01010101u) << 4;
}

__device__ __forceinline__ v8f mmah(v8h a, v8h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

struct W4SymPolicy {
  static constexpr int  kGroup       = R4D_GEMM_W4_GROUP;
  static constexpr int  kKpb         = 64;
  static constexpr int  kStepsPerBlk = 4;
  static constexpr bool kHasHi       = false;
  static constexpr bool kAllowBf     = false;

  static __device__ __forceinline__ v8h dequant(const uint4v& wv, unsigned, int s, __half2 nz) {
    const unsigned K64 = 0x64646464u;
    const unsigned w = wv[s];
    const unsigned t0 = (w & 0x0F0F0F0Fu) ^ 0x08080808u;
    const unsigned t1 = ((w >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u;
    union { unsigned u[4]; __half2 h2[4]; v8h f; } x;
    x.u[0] = __builtin_amdgcn_perm(K64, t0, 0x05010400u);
    x.u[1] = __builtin_amdgcn_perm(K64, t0, 0x05030402u);
    x.u[2] = __builtin_amdgcn_perm(K64, t1, 0x05010400u);
    x.u[3] = __builtin_amdgcn_perm(K64, t1, 0x05030402u);
#pragma unroll
    for (int i = 0; i < 4; i++) x.h2[i] = __hadd2(x.h2[i], nz);
    return x.f;
  }
};

template <bool HI>
struct W5Policy {
  static constexpr int  kGroup       = R4D_GEMM_W4_GROUP;
  static constexpr int  kKpb         = 64;
  static constexpr int  kStepsPerBlk = 4;
  static constexpr bool kHasHi       = HI;
  static constexpr bool kAllowBf     = true;

  static __device__ __forceinline__ v8h dequant(const uint4v& wv, unsigned hv, int s, __half2 nz) {
    const unsigned K64 = 0x64646464u;
    const unsigned w  = wv[s];
    const unsigned hb = (hv >> (8 * s)) & 0xFFu;
    const unsigned t0 = (w & 0x0F0F0F0Fu) | spread16(hb & 15u);
    const unsigned t1 = ((w >> 4) & 0x0F0F0F0Fu) | spread16(hb >> 4);
    union { unsigned u[4]; __half2 h2[4]; v8h f; } x;
    x.u[0] = __builtin_amdgcn_perm(K64, t0, 0x05010400u);
    x.u[1] = __builtin_amdgcn_perm(K64, t0, 0x05030402u);
    x.u[2] = __builtin_amdgcn_perm(K64, t1, 0x05010400u);
    x.u[3] = __builtin_amdgcn_perm(K64, t1, 0x05030402u);
#pragma unroll
    for (int i = 0; i < 4; i++) x.h2[i] = __hadd2(x.h2[i], nz);
    return x.f;
  }
};

struct W8Policy {
  static constexpr int  kGroup       = R4D_GEMM_W8_GROUP;
  static constexpr int  kKpb         = 32;
  static constexpr int  kStepsPerBlk = 2;
  static constexpr bool kHasHi       = false;
  static constexpr bool kAllowBf     = false;

  static __device__ __forceinline__ v8h dequant(const uint4v& wv, unsigned, int s, __half2 nz) {
    const unsigned K64 = 0x64646464u;
    const unsigned w0 = wv[2 * s], w1 = wv[2 * s + 1];
    union { unsigned u[4]; __half2 h2[4]; v8h f; } x;
    x.u[0] = __builtin_amdgcn_perm(K64, w0, 0x05010400u);
    x.u[1] = __builtin_amdgcn_perm(K64, w0, 0x05030402u);
    x.u[2] = __builtin_amdgcn_perm(K64, w1, 0x05010400u);
    x.u[3] = __builtin_amdgcn_perm(K64, w1, 0x05030402u);
#pragma unroll
    for (int i = 0; i < 4; i++) x.h2[i] = __hadd2(x.h2[i], nz);
    return x.f;
  }
};

template <typename WPolicy, int MT, int NPW, bool NT, bool ONE = false>
__global__ __launch_bounds__(1024) void r4d_gemm_wa16_nt_m64_kernel(
    const unsigned short* __restrict__ A, const unsigned* __restrict__ Wq,
    const unsigned* __restrict__ Whi, const unsigned* __restrict__ Wsz,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int WV, int SK, int lda, int ldc,
    int bf) {
#include "r4d_gemm_wa16_nt_m64_body.h"
}

// The plain form without the bf16 test, for f16 rows at four row tiles and one column tile: on
// an R9700 at 64 rows 6 to 18 % faster over five shapes. At two row tiles the same change was up to
// 22 % slower, so the other tiles keep the test.
template <typename WPolicy, int MT, int NPW, bool NT>
__global__ __launch_bounds__(1024) void r4d_gemm_wa16_nt_m64_f16_kernel(
    const unsigned short* __restrict__ A, const unsigned* __restrict__ Wq,
    const unsigned* __restrict__ Whi, const unsigned* __restrict__ Wsz,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int WV, int SK, int lda, int ldc,
    int) {
  constexpr bool ONE = false;
  constexpr int bf = 0;
#include "r4d_gemm_wa16_nt_m64_body.h"
}

template <typename WPolicy, int MT, int NPW, bool NT, bool ONE = false>
__device__ __forceinline__ void r4d_gemm_wa16_nt_m64_body(
    const unsigned short* __restrict__ A, const unsigned* __restrict__ Wq,
    const unsigned* __restrict__ Whi, const unsigned* __restrict__ Wsz,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int WV, int SK, int lda, int ldc,
    int bf) {
#include "r4d_gemm_wa16_nt_m64_body.h"
}

// The chained form (r4d_chain.h): the same body behind the queue's completion counter, so its
// packet needs no barrier bit. The full acquire: the kernel's arguments and whatever the compiler
// loads through the scalar cache are read again behind it.
template <typename WPolicy, int MT, int NPW, bool NT, bool ONE = false>
__global__ __launch_bounds__(1024) void r4dchain_gemm_wa16_nt_m64(
    const unsigned short* __restrict__ A, const unsigned* __restrict__ Wq,
    const unsigned* __restrict__ Whi, const unsigned* __restrict__ Wsz,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int WV, int SK, int lda, int ldc,
    int bf) {
  r4d_chain_wait();
  r4d_gemm_wa16_nt_m64_body<WPolicy, MT, NPW, NT, ONE>(A, Wq, Whi, Wsz, C, M, K, N, WV, SK, lda,
                                                       ldc, bf);
  r4d_chain_done();
}

template <typename WPolicy, bool SupportNpw2, bool SupportOne, bool SupportChain = false>
void launch_wa16_m64(const char* tag, long a, long wq, long whi, long wsz, long c,
                     int M, int K, int N, int WV, int SK, int MB, int NPW, int NT,
                     long stream, int lda, int ldc, int bf, int max_m, bool chain = false) {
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
  const bool one = SupportOne && M == 1 && MB == 1;
  if (one) smem = SK == 1 ? 0 : smem / 16;
  auto Ap = (const unsigned short*)a;
  auto Wp = (const unsigned*)wq;
  auto Hp = (const unsigned*)whi;
  auto Sp = (const unsigned*)wsz;
  auto Cp = (__hip_bfloat16*)c;
  hipStream_t st = (hipStream_t)stream;
#define LAUNCH_K(MT, NP, TT, ON) do { \
    if constexpr (SupportChain) { if (chain) { \
      hipLaunchKernelGGL((r4dchain_gemm_wa16_nt_m64<WPolicy, MT, NP, TT, ON>), \
        grid, block, smem, st, Ap, Wp, Hp, Sp, Cp, M, K, N, WV, SK, lda, ldc, bf); break; } \
      if constexpr (MT == 4 && NP == 1) { if (!bf) { \
        hipLaunchKernelGGL((r4d_gemm_wa16_nt_m64_f16_kernel<WPolicy, MT, NP, TT>), \
          grid, block, smem, st, Ap, Wp, Hp, Sp, Cp, M, K, N, WV, SK, lda, ldc, bf); break; } } } \
    hipLaunchKernelGGL((r4d_gemm_wa16_nt_m64_kernel<WPolicy, MT, NP, TT, ON>), \
      grid, block, smem, st, Ap, Wp, Hp, Sp, Cp, M, K, N, WV, SK, lda, ldc, bf); } while (0)
#define LAUNCH(MT, NP, TT) LAUNCH_K(MT, NP, TT, false)
#define LAUNCH_ONE(NP, TT) LAUNCH_K(1, NP, TT, true)
#define LAUNCH_MB(NP, TT) switch (MB) { \
    case 1: if constexpr (SupportOne) { if (one) { LAUNCH_ONE(NP, TT); break; } } \
            LAUNCH(1, NP, TT); break; \
    case 2: LAUNCH(2, NP, TT); break; \
    case 3: LAUNCH(3, NP, TT); break; \
    case 4: LAUNCH(4, NP, TT); break; \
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
#undef LAUNCH_ONE
#undef LAUNCH
#undef LAUNCH_K
}

}  // namespace

void r4d_gemm_w4a16_nt_m64(long a, long wq, long wsz, long c, int M, int K, int N,
                           int WV, int SK, int MB, int NPW, int NT, long stream) {
  launch_wa16_m64<W4SymPolicy, false, false>(
      "r4d gemm_w4a16_nt_m64", a, wq, 0, wsz, c, M, K, N, WV, SK, MB, NPW, NT, stream, 0, 0, 0,
      R4D_GEMM_W4_MAX_M);
}

int r4d_gemm_w4a16_nt_m64_max_m(void) { return R4D_GEMM_W4_MAX_M; }
int r4d_gemm_w4a16_nt_m64_group(void) { return R4D_GEMM_W4_GROUP; }

// `chain`: the chained form, for the four-bit asymmetric weight only (the row that promises it).
void r4d_gemm_w5a16_nt_m64(long a, long wq, long whi, long wsz, long c, int M, int K, int N,
                           int WV, int SK, int MB, int NPW, int NT, long stream, int lda, int ldc,
                           bool hi5, bool bf, bool chain = false) {
  if (hi5)
    launch_wa16_m64<W5Policy<true>, false, true>(
        "r4d gemm_w5a16_nt_m64", a, wq, whi, wsz, c, M, K, N, WV, SK, MB, NPW, NT, stream,
        lda, ldc, bf, R4D_GEMM_W4_MAX_M);
  else
    launch_wa16_m64<W5Policy<false>, false, true, true>(
        "r4d gemm_w5a16_nt_m64", a, wq, whi, wsz, c, M, K, N, WV, SK, MB, NPW, NT, stream,
        lda, ldc, bf, R4D_GEMM_W4_MAX_M, chain);
}

int r4d_gemm_w5a16_nt_m64_max_m(void) { return R4D_GEMM_W4_MAX_M; }
int r4d_gemm_w5a16_nt_m64_group(void) { return R4D_GEMM_W4_GROUP; }

void r4d_gemm_w8a16_nt_m64(long a, long wq, long wsz, long c, int M, int K, int N,
                           int WV, int SK, int MB, int NPW, int NT, long stream) {
  launch_wa16_m64<W8Policy, true, false>(
      "r4d gemm_w8a16_nt_m64", a, wq, 0, wsz, c, M, K, N, WV, SK, MB, NPW, NT, stream, 0, 0, 0,
      0);
}

int r4d_gemm_w8a16_nt_m64_max_m(void) { return R4D_GEMM_W8_MAX_M; }
int r4d_gemm_w8a16_nt_m64_group(void) { return R4D_GEMM_W8_GROUP; }

// ============================================================== the plugin ABI entry points

extern "C" int r4d_rad_gemm_w4a16_m64(const RadArgs* a, RadStream s) {
    GemmOps g;
    int rc = gemm_ops(a, &g, 1);
    if (rc != RAD_OK) return rc;
    if (g.N % 16) return R4D_NO(RAD_E_SHAPE);
    if (g.a->dtype != RAD_F16) return R4D_NO(RAD_E_DTYPE);
    if (g.M > r4d_gemm_w4a16_nt_m64_max_m()) return R4D_NO(RAD_E_SHAPE);
    const int group = r4d_gemm_w4a16_nt_m64_group();
    Cfg c;
    rc = cfg_for(a, g.K, g.M, group, BR_FLAT, &c);
    if (rc != RAD_OK) return rc;
    R4D_TRY("gemm_w4a16_nt_m64",
        r4d_gemm_w4a16_nt_m64(r4d_addr(g.a), r4d_addr(g.b), r4d_addr(g.bscale), r4d_addr(g.y),
                              (int)g.M, (int)g.K, (int)g.N, c.wv, c.sk, c.mb, c.npw, c.nt,
                              (long)(uintptr_t)s));
    return RAD_OK;
}

static int w5_dispatch(const RadArgs* a, RadStream s, bool hi5) {
    GemmOps g;
    int rc = gemm_ops(a, &g, 1, /*parts=*/1);
    if (rc != RAD_OK) return rc;
    if (g.N % 16) return R4D_NO(RAD_E_SHAPE);
    const bool bf = g.a->dtype == RAD_BF16;
    if (g.a->dtype != RAD_F16 && !bf) return R4D_NO(RAD_E_DTYPE);
    MxParts mp;
    rc = mx_parts(a, &g, &mp);
    if (rc != RAD_OK) return rc;
    if (g.K % R4D_GEMM_W4_GROUP) return R4D_NO(RAD_E_SHAPE);
    const int group = r4d_gemm_w5a16_nt_m64_group();
    const long long mc = std::min<long long>(g.M, r4d_gemm_w5a16_nt_m64_max_m());
    Cfg c;
    rc = cfg_for(a, g.K, mc, group, BR_FLAT, &c);
    if (rc != RAD_OK) return rc;
    R4dGemmCfg tuned;
    r4d_cfg_gemm(a, &tuned);
    if (tuned.mb <= 0) c.mb = std::min<long long>(4, (mc + 15) / 16);
    const long long Ntot = g.N, K = g.K, lda = mp.lda ? mp.lda : g.K;
    const long long nsz = K / R4D_GEMM_W4_GROUP;
    /* An untuned four-bit weight at 17 to 32 rows: each part is a launch and takes its own block. */
    const bool two_tiles = !hi5 && tuned.mb <= 0 && tuned.npw <= 1 && c.wv == 1 && g.M > 16 && g.M <= 32;
    /* Chained as one launch, a part's, at a chained launch's heights. */
    const bool chain = !hi5 && mp.n == 1 && r4d_chain_rows_ok(g.M) && r4d_geti_or(a, "chain", 0) != 0;
    for (int p = 0; p < mp.n; ++p) {
        const long long n0 = mp.n0[p], np = mp.n1[p] - mp.n0[p];
        if (two_tiles) {
            const R4dW4AsymSplit sp = r4d_w4asym_split(g.M, np / 16, K, c.sk, bf);
            c.mb = sp.mb;
            c.npw = sp.npw;
        }
        for (long long m0 = 0; m0 < g.M; m0 += mc) {
            const long long mm = std::min<long long>(mc, g.M - m0);
            R4D_TRY("gemm_w5a16_nt_m64",
                r4d_gemm_w5a16_nt_m64(
                    r4d_addr(g.a) + (m0 * lda + p * K) * 2,
                    r4d_addr(g.b) + n0 * K / 2,
                    hi5 ? r4d_addr(g.b) + Ntot * K / 2 + n0 * K / 8 : 0L,
                    r4d_addr(g.bscale) + (n0 / 16) * nsz * 16 * 4,
                    r4d_addr(g.y) + (m0 * Ntot + n0) * 2,
                    (int)mm, (int)K, (int)np, c.wv, c.sk, c.mb, c.npw, c.nt, (long)(uintptr_t)s,
                    (int)lda, (int)Ntot, hi5, bf, chain));
        }
    }
    return RAD_OK;
}

extern "C" int r4d_rad_gemm_w5a16_m64(const RadArgs* a, RadStream s) { return w5_dispatch(a, s, true); }
extern "C" int r4d_rad_gemm_w4a16asym_m64(const RadArgs* a, RadStream s) { return w5_dispatch(a, s, false); }

extern "C" int r4d_rad_gemm_w8a16_m64(const RadArgs* a, RadStream s) {
    GemmOps g;
    int rc = gemm_ops(a, &g, 1);
    if (rc != RAD_OK) return rc;
    if (g.N % 16) return R4D_NO(RAD_E_SHAPE);
    if (g.a->dtype != RAD_F16) return R4D_NO(RAD_E_DTYPE);
    if (g.M > r4d_gemm_w8a16_nt_m64_max_m()) return R4D_NO(RAD_E_SHAPE);
    const int group = r4d_gemm_w8a16_nt_m64_group();
    Cfg c;
    rc = cfg_for(a, g.K, g.M, group, BR_FLAT, &c);
    if (rc != RAD_OK) return rc;
    R4D_TRY("gemm_w8a16_nt_m64",
        r4d_gemm_w8a16_nt_m64(r4d_addr(g.a), r4d_addr(g.b), r4d_addr(g.bscale), r4d_addr(g.y),
                              (int)g.M, (int)g.K, (int)g.N, c.wv, c.sk, c.mb, c.npw, c.nt,
                              (long)(uintptr_t)s));
    return RAD_OK;
}
