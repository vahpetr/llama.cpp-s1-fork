/* Ported from libhalo/halo_gemm_wa8_tiled.hip, renamed halo_ -> r3dh_ so libr3d builds and loads
 * on its own, with one change: the weight and its scale are read in libr3d's stored form (the
 * canonical row-major codes and the plain f16 scale plane, as gemm_nt_q_w4a8_m16 / _w8a8_m16 /
 * _w8a8_m64 read them), not in the fragment order libhalo's layout hooks repack them into. A
 * weight is stored once (rad_builder's one-stored-form check), so packing it for these rows
 * would move the decode rows too; the staging below builds the fragment order in LDS instead,
 * and the WMMA loop and epilogue are libhalo's unchanged. The asymmetric arm reads a zero
 * packed beside the scale, which the plain planes do not carry, so it is not built here. The
 * throw messages keep libhalo's "r4d" wording (its own rename left them), as they name the
 * lineage, not the library. */
/* r3dh_gemm_wa8_tiled.hip -- unified W4A8 (symmetric + asymmetric + prefill) and W8A8 tiled
 * prefill GEMMs, gfx1151. Parameterized by Bits (4 or 8) over the shared double-buffered LDS
 * skeleton, XOR swizzle, magic-bias epilogue, PART ragged-M specialization, and variant dispatch.
 */
#include "r3dh_gemm_args.h"
#include "r3dh_common.h"
#include "r3dh_gdn_wmma.h"
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <stdexcept>

namespace {

typedef int      v2i_t __attribute__((ext_vector_type(2)));
typedef int      v4i_t __attribute__((ext_vector_type(4)));
typedef int      v8i_t __attribute__((ext_vector_type(8)));
typedef float    v8f_t __attribute__((ext_vector_type(8)));
typedef unsigned u4v_t __attribute__((ext_vector_type(4)));
typedef float    v4f_t __attribute__((ext_vector_type(4)));

template <bool BSIGNED>
__device__ __forceinline__ v8i_t tmmai(v4i_t a, v4i_t b, v8i_t c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, BSIGNED, b, c, false);
}

__device__ __forceinline__ v2i_t tdequant8(unsigned w) {
  v2i_t r;
  r[0] = (int)((w << 4) & 0xF0F0F0F0u);
  r[1] = (int)(w & 0xF0F0F0F0u);
  return r;
}

__device__ __forceinline__ v4i_t tdequant_step(unsigned w, unsigned pw, int lane) {
  const bool hi = lane >> 4;
  const v2i_t lo = tdequant8(hi ? pw : w);
  const v2i_t hd = tdequant8(hi ? w : pw);
  v4i_t r;
  r[0] = lo[0]; r[1] = hd[0]; r[2] = lo[1]; r[3] = hd[1];
  return r;
}

template <int Bits, int WM, int WN, int TM, int TN, int ASYM, int UNR, bool PART = false>
__global__ __launch_bounds__(WM * WN * 32) void r3dh_gemm_wa8_tiled_kernel(
    const signed char* __restrict__ A, const float* __restrict__ Ascale,
    const unsigned* __restrict__ Wq, const unsigned* __restrict__ Ws,
    const float* __restrict__ Asum, __hip_bfloat16* __restrict__ C, int M, int K, int N) {
  constexpr int BK     = Bits == 4 ? 64 : 32;
  constexpr int GRP    = Bits == 4 ? R3DH_GEMM_W4A8_GROUP : R3DH_GEMM_W8A8_GROUP;
  constexpr int BM     = WM * TM * 16, BN = WN * TN * 16;
  constexpr int NTILE  = BN / 16;
  constexpr int AW     = BM * BK / 4;
  constexpr int WW     = Bits == 4 ? (NTILE * 128) : (NTILE * BK * 4);
  constexpr bool BIAS  = !ASYM;
  constexpr int ASW_M2 = (BK / 8) - 1;

  __shared__ unsigned lds_a[2][AW];
  __shared__ unsigned lds_w[2][WW];

  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int wm = wave / WN, wn = wave % WN;
  constexpr unsigned kGroupM = 8;
  const unsigned per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
  const unsigned first = lin / per * kGroupM, rr = lin % per;
  const unsigned gm = min(gridDim.y - first, kGroupM);
  const int m0 = (int)(first + rr % gm) * BM, bx = (int)(rr / gm), n0 = bx * BN;
  const int live = PART ? __builtin_amdgcn_readfirstlane(
                              min(TM, max(0, (M + 15) / 16 - (m0 / 16 + wm * TM))))
                        : TM;
  const int nsz = K / GRP;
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

  /* The weight is read as libr3d stores it -- the canonical plane, row-major codes (two a byte at
   * Bits 4), the m16/m64 rows' form -- and put into libhalo's fragment order on its way to LDS,
   * so the WMMA loop below reads exactly the words halo_rad_relayout_w4 / _w8a8 would have stored
   * (a weight is stored once, so a packed form would also move every decode row). Per 16-row tile
   * and BK-wide k step a row holds 32 bytes, two 16-byte units; a unit is the plain dwords
   * 4*hf .. 4*hf+3 of its row. Bits 4: fragment word (lane lh*16+r, step s) interleaves the lh-th
   * 16-bit halves of plain dwords 2s (even nibbles) and 2s+1 (odd nibbles). Bits 8: plain dword d
   * is word d>>1 of fragment lane (d&1)*16+r. */
  constexpr int WUN  = NTILE * 32;
  constexpr int WUPT = (WUN + NT_ - 1) / NT_;
  constexpr bool WUPAD = (WUN % NT_) != 0;
  const size_t wrow = (size_t)K * Bits / 8;
  u4v_t rwu[WUPT];

  auto spread16 = [](unsigned x) {
    x = (x | (x << 8)) & 0x00FF00FFu;
    return (x | (x << 4)) & 0x0F0F0F0Fu;
  };

  auto issue = [&](int kk) {
#pragma unroll
    for (int x = 0; x < WUPT; x++) {
      const int t = tid + x * NT_;
      if (WUPAD && t >= WUN) continue;
      const int tl = t >> 5, r = (t & 31) >> 1, hf = t & 1;
      rwu[x] = *(const u4v_t*)((const unsigned char*)Wq + (size_t)(n0 + tl * 16 + r) * wrow +
                               (size_t)kk * Bits / 8 + (size_t)hf * 16);
    }
#pragma unroll
    for (int x = 0; x < APT; x++) {
      const int t = tid + x * NT_, r = t / (BK / 4), c = t % (BK / 4);
      if (APAD && t >= AW) continue;
      const int mm = m0 + r < M ? m0 + r : M - 1;
      /* The activation arrives in quant_act_i8's step order (the middle two dwords of each
       * 16-byte step exchanged); stage it in column order, as the B fragment is. */
      const int cs = (c & ~3) | ((c & 1) << 1) | ((c & 2) >> 1);
      ra[x] = *(const unsigned*)(A + (size_t)mm * (size_t)K + (size_t)kk + (size_t)cs * 4);
    }
  };
  auto commit = [&](int buf) {
#pragma unroll
    for (int x = 0; x < WUPT; x++) {
      const int t = tid + x * NT_;
      if (WUPAD && t >= WUN) continue;
      const int tl = t >> 5, r = (t & 31) >> 1, hf = t & 1;
      const u4v_t p = rwu[x];
      unsigned* tile = lds_w[buf] + (size_t)tl * 128;
      if constexpr (Bits == 4) {
#pragma unroll
        for (int q = 0; q < 2; q++) {
          const unsigned a = p[2 * q], b = p[2 * q + 1];
          const int st = 2 * hf + q;
          tile[r * 4 + st]        = spread16(a & 0xFFFFu) | (spread16(b & 0xFFFFu) << 4);
          tile[(16 + r) * 4 + st] = spread16(a >> 16) | (spread16(b >> 16) << 4);
        }
      } else {
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const int d = 4 * hf + q;
          tile[((d & 1) * 16 + r) * (BK / 8) + (d >> 1)] = p[q];
        }
      }
    }
#pragma unroll
    for (int x = 0; x < APT; x++) {
      const int t = tid + x * NT_, r = t / (BK / 4), c = t % (BK / 4);
      if (APAD && t >= AW) continue;
      lds_a[buf][ASW(r, c)] = ra[x];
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
          /* The plain f16 scale plane, [N, K / GRP]: the value halo's packed dword holds in
           * its low half. No zero rides with it, so the ASYM arm is not instantiated here. */
          const size_t idx =
              (size_t)(n0 + (wn * TN + j) * 16 + (lane & 15)) * (size_t)nsz + (size_t)(k0 / GRP);
          scv[j] = (unsigned)((const unsigned short*)Ws)[idx];
        }
      }
#pragma unroll
      for (int u = 0; u < BK / 16; u++) {
        v4i_t af[TM];
#pragma unroll
        for (int i = 0; i < TM; i++) {
          const int row = (wm * TM + i) * 16 + (lane & 15);
#pragma unroll
          for (int d = 0; d < 4; d++)
            af[i][d] = (int)lds_a[buf][ASW(row, u * 4 + d)];
        }
#pragma unroll
        for (int j = 0; j < TN; j++) {
          v4i_t bf;
          if constexpr (Bits == 4) {
            const u4v_t wv = *(const u4v_t*)(lds_w[buf] + (size_t)(wn * TN + j) * 128 + lane * 4);
            const u4v_t pv = *(const u4v_t*)(lds_w[buf] + (size_t)(wn * TN + j) * 128 + (lane ^ 16) * 4);
            bf = tdequant_step(wv[u], pv[u], lane);
          } else {
            const unsigned* lw = lds_w[buf] + (size_t)(wn * TN + j) * (BK * 4) + lane * (BK / 8) + u * 2;
            const unsigned* pw = lds_w[buf] + (size_t)(wn * TN + j) * (BK * 4) + (lane ^ 16) * (BK / 8) + u * 2;
            const bool hi = lane >> 4;
            bf[0] = (int)(hi ? pw[0] : lw[0]);
            bf[1] = (int)(hi ? lw[0] : pw[0]);
            bf[2] = (int)(hi ? pw[1] : lw[1]);
            bf[3] = (int)(hi ? lw[1] : pw[1]);
          }
#pragma unroll
          for (int i = 0; i < TM; i++) {
            if (PART && i >= live) continue;
            g[j][i] = (first_half && u == 0)
                          ? tmmai<!ASYM>(af[i], bf, (v8i_t)(BIAS ? 0x4B400000 : 0))
                          : tmmai<!ASYM>(af[i], bf, g[j][i]);
          }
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
          if (PART && i >= live) continue;
          float as[8];
          if constexpr (ASYM) {
            int rb = m0 + (wm * TM + i) * 16;
            rb = rb < Mpad - 16 ? rb : Mpad - 16;
            const v4f_t* pv = (const v4f_t*)(Asum + (size_t)(k0 / GRP) * Mpad + rb);
            float av[16];
#pragma unroll
            for (int t = 0; t < 4; t++) {
              const v4f_t v = pv[t];
#pragma unroll
              for (int e = 0; e < 4; e++) av[4 * t + e] = v[e];
            }
#pragma unroll
            for (int e = 0; e < 8; e++) as[e] = av[2 * e + (lane >> 4)];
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
        const int m = m0 + (wm * TM + i) * 16 + accRow(lane, e);
        if (n < N && m < M) {
          if constexpr (Bits == 4)
            C[(size_t)m * N + n] = (__hip_bfloat16)(acc[j][i][e] * Ascale[m] * 0.0625f);
          else
            C[(size_t)m * N + n] = (__hip_bfloat16)(acc[j][i][e] * Ascale[m]);
        }
      }
}

template <int Bits, int WM, int WN, int TM, int TN, int ASYM, int UNR, bool CANPART = false>
void r3dh_tiled_launch(long a, long ascale, long wq, long ws, long asum, long c, int M, int K,
                       int N, long stream) {
  constexpr int BM = WM * TM * 16, BN = WN * TN * 16;
  if (N % BN)
    throw std::runtime_error("r4d gemm_wa8_tiled: N is not a multiple of this variant's block");
  dim3 grid(N / BN, (M + BM - 1) / BM), block(WM * WN * 32);
  if (CANPART && M % BM)
    hipLaunchKernelGGL((r3dh_gemm_wa8_tiled_kernel<Bits, WM, WN, TM, TN, ASYM, UNR, CANPART>),
                       grid, block, 0, (hipStream_t)stream, (const signed char*)a,
                       (const float*)ascale, (const unsigned*)wq, (const unsigned*)ws,
                       (const float*)asum, (__hip_bfloat16*)c, M, K, N);
  else
    hipLaunchKernelGGL((r3dh_gemm_wa8_tiled_kernel<Bits, WM, WN, TM, TN, ASYM, UNR>),
                       grid, block, 0, (hipStream_t)stream, (const signed char*)a,
                       (const float*)ascale, (const unsigned*)wq, (const unsigned*)ws,
                       (const float*)asum, (__hip_bfloat16*)c, M, K, N);
}

template <int Bits>
void r3dh_gemm_wa8_tiled_impl(long a, long ascale, long wq, long ws, long asum, long c,
                              int M, int K, int N, long stream, int variant, bool asym) {
  constexpr int GRP  = Bits == 4 ? R3DH_GEMM_W4A8_GROUP : R3DH_GEMM_W8A8_GROUP;
  constexpr int BK   = Bits == 4 ? 64 : 32;
  constexpr int UNRG = GRP / BK;
  if (N % 256) throw std::runtime_error("r4d gemm_wa8_tiled: N must be a multiple of 256");
  if (K % GRP) throw std::runtime_error("r4d gemm_wa8_tiled: K must be a multiple of the scale group");
  if (M < 1)   throw std::runtime_error("r4d gemm_wa8_tiled: M must be positive");
#define R3DH_TL(...) r3dh_tiled_launch<Bits, __VA_ARGS__>(a, ascale, wq, ws, asum, c, M, K, N, stream)
  if (asym) throw std::runtime_error("r4d gemm_wa8_tiled: the asymmetric arm is not built on libr3d");
  switch (variant) {
    case 6:   R3DH_TL(2, 8, 2, 2, 0, UNRG); break;
    case 10:  R3DH_TL(2, 8, 3, 2, 0, UNRG); break;
    case 12:  R3DH_TL(2, 8, 3, 1, 0, UNRG); break;
    case 57:  R3DH_TL(2, 8, 5, 1, 0, UNRG); break;
    case 59:  R3DH_TL(2, 8, 4, 1, 0, UNRG, true); break;
    case 114: R3DH_TL(1, 8, 5, 1, 0, UNRG); break;
    case 124: R3DH_TL(1, 8, 4, 1, 0, UNRG); break;
    case 125: R3DH_TL(1, 8, 7, 1, 0, UNRG); break;
    case 126: R3DH_TL(1, 8, 10, 1, 0, UNRG); break;
    case 128: R3DH_TL(1, 8, 2, 1, 0, UNRG); break;
    case 129: R3DH_TL(1, 8, 3, 1, 0, UNRG); break;
    case 138: R3DH_TL(1, 16, 3, 1, 0, UNRG); break;
    case 139: R3DH_TL(1, 16, 7, 1, 0, UNRG); break;
    case 146: R3DH_TL(1, 8, 9, 1, 0, UNRG); break;
    case 900:
      if constexpr (Bits == 4) { R3DH_TL(2, 8, 8, 1, 0, UNRG); break; }
      [[fallthrough]];
    default:  R3DH_TL(2, 8, 4, 1, 0, UNRG, true); break;
  }
#undef R3DH_TL
}

}  // namespace

void r3dh_gemm_w4a8_tiled(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                          long stream, int variant) {
  r3dh_gemm_wa8_tiled_impl<4>(a, ascale, wq, ws, 0, c, M, K, N, stream, variant, false);
}

void r3dh_gemm_w8a8_tiled(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                          long stream, int variant) {
  r3dh_gemm_wa8_tiled_impl<8>(a, ascale, wq, ws, 0, c, M, K, N, stream, variant, false);
}

// ============================================================== the plugin ABI entry points

extern "C" int r3dh_rad_gemm_w4a8_tiled(const RadArgs* a, RadStream s) {
    GemmOps g;
    int rc = gemm_ops(a, &g, 1);
    if (rc != RAD_OK) return rc;
    if (!g.ascale) return R3DH_NO(RAD_E_INVAL);
    if (g.N % 256) return R3DH_NO(RAD_E_SHAPE);
    if (g.K % R3DH_GEMM_W4A8_GROUP) return R3DH_NO(RAD_E_SHAPE);
    HaloTileCfg tv;
    r3dh_cfg_tiled(a, &tv);
    rc = tile_ok(&tv, g.N);
    if (rc != RAD_OK) return rc;

    if (is_asym(a)) return R3DH_NO(RAD_E_UNSUPPORTED);   /* no zero plane in libr3d's form */
    R3DH_TRY("gemm_w4a8_tiled",
        r3dh_gemm_w4a8_tiled(r3dh_addr(g.a), r3dh_addr(g.ascale), r3dh_addr(g.b), r3dh_addr(g.bscale),
                             r3dh_addr(g.y), (int)g.M, (int)g.K, (int)g.N, (long)(uintptr_t)s,
                             tv.variant));
    return RAD_OK;
}

extern "C" int r3dh_rad_gemm_w4a8_prefill(const RadArgs* a, RadStream s) {
    GemmOps g;
    int rc = gemm_ops(a, &g, 1);
    if (rc != RAD_OK) return rc;
    if (!g.ascale) return R3DH_NO(RAD_E_INVAL);
    if (g.N % 256) return R3DH_NO(RAD_E_SHAPE);
    if (g.K % R3DH_GEMM_W4A8_GROUP) return R3DH_NO(RAD_E_SHAPE);
    if (is_asym(a)) return R3DH_NO(RAD_E_INVAL);
    HaloTileCfg pv;
    r3dh_cfg_prefill(a, &pv);
    rc = tile_ok(&pv, g.N);
    if (rc != RAD_OK) return rc;
    int variant = 0;
    if      (pv.bm == 64  && pv.bn == 256) variant = 6;
    else if (pv.bm == 96  && pv.bn == 256) variant = 10;
    else if (pv.bm == 128 && pv.bn == 128) variant = 59;
    else if (pv.bm == 256 && pv.bn == 128) variant = 900;
    R3DH_TRY("gemm_w4a8_prefill",
        r3dh_gemm_w4a8_tiled(r3dh_addr(g.a), r3dh_addr(g.ascale), r3dh_addr(g.b), r3dh_addr(g.bscale),
                             r3dh_addr(g.y), (int)g.M, (int)g.K, (int)g.N, (long)(uintptr_t)s,
                             variant));
    return RAD_OK;
}

extern "C" void r3dh_gemm_w4a8_prefill(long a, long ascale, long wq, long ws, long c, int M,
                                       int K, int N, long stream, int variant) {
    if (!a || !ascale || !wq || !ws || !c || M <= 0 || K <= 0 || N <= 0) return;
    if ((K % R3DH_GEMM_W4A8_GROUP) || (N % 256)) return;
    int tv = 0;
    switch (variant) {
        case 8: case 13: tv = 6; break;
        case 9:          tv = 10; break;
        case 10:         tv = 59; break;
        case 14:         tv = 900; break;
        default:         tv = 0; break;
    }
    r3dh_gemm_w4a8_tiled(a, ascale, wq, ws, c, M, K, N, stream, tv);
}

extern "C" int r3dh_rad_gemm_w8a8_tiled(const RadArgs* a, RadStream s) {
    GemmOps g;
    int rc = gemm_ops(a, &g, 1);
    if (rc != RAD_OK) return rc;
    if (!g.ascale) return R3DH_NO(RAD_E_INVAL);
    if (is_asym(a)) return R3DH_NO(RAD_E_UNSUPPORTED);
    if (g.N % 256) return R3DH_NO(RAD_E_SHAPE);
    if (g.K % R3DH_GEMM_W8A8_GROUP) return R3DH_NO(RAD_E_SHAPE);
    HaloTileCfg tv;
    r3dh_cfg_tiled(a, &tv);
    rc = tile_ok(&tv, g.N);
    if (rc != RAD_OK) return rc;
    R3DH_TRY("gemm_w8a8_tiled",
        r3dh_gemm_w8a8_tiled(r3dh_addr(g.a), r3dh_addr(g.ascale), r3dh_addr(g.b), r3dh_addr(g.bscale),
                             r3dh_addr(g.y), (int)g.M, (int)g.K, (int)g.N, (long)(uintptr_t)s,
                             tv.variant));
    return RAD_OK;
}
