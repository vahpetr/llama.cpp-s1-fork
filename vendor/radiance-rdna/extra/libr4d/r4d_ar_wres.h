#pragma once
// r4d_ar_wres.h: per-word arithmetic of the two-rank exact all-reduce fused with NemoChonk's
// wide-residual write port (wres_write) and optional local bf16 branch sum (u + u2).
//
// Matches r4d_nemochonk_elem_bf16.hip's wres_write_kernel and add_bf16 bit-for-bit:
//   - optional u2: u_local = rne(bf(u) + bf(u2)) before the all-reduce push
//   - beta_k  = rnd(2.0f * sigm(wl[k]))
//   - gamma_k = rnd(1.0f - max_forget * sigm(-rl[k]))
//   - s_k     = rne(rnd(bf(s_k) * gamma_k) + bf(U) * beta_k)
//
// A word is eight consecutive bf16 elements of one row. `n` and `sld` are multiples of 8, so a
// word never straddles a row or stream boundary.
#include <hip/hip_runtime.h>
#include "r4d_common.h"

#define R4D_ARWRES_MAX 8

struct R4dArWresCoeff {
  float beta[R4D_ARWRES_MAX];
  float gamma[R4D_ARWRES_MAX];
};

struct R4dArWresPre {
  int4 h[R4D_ARWRES_MAX];
};

__device__ __forceinline__ unsigned short arw_rne(float f) {
  return (unsigned short)(bf16_hi_rne_nan(f) >> 16);
}
__device__ __forceinline__ float arw_bf(unsigned short h) { return bf16_to_f32(h); }
__device__ __forceinline__ float arw_rnd(float f) { return arw_bf(arw_rne(f)); }
__device__ __forceinline__ float arw_sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float arw_coef_at(const void* p, int is_bf16, long st, int k) {
  return is_bf16 ? arw_bf(((const unsigned short*)p)[(long)k * st])
                 : ((const float*)p)[(long)k * st];
}

__device__ __forceinline__ void r4d_ar_wres_load_coeffs(
    const void* __restrict__ wl, const void* __restrict__ rl, int ns, int wbf16, long wst,
    int rbf16, long rst, float mf, R4dArWresCoeff& c) {
#pragma unroll
  for (int k = 0; k < R4D_ARWRES_MAX; ++k) {
    if (k < ns) {
      c.beta[k] = arw_rnd(2.0f * arw_sigm(arw_coef_at(wl, wbf16, wst, k)));
      const float fg = mf * arw_sigm(-arw_coef_at(rl, rbf16, rst, k));
      c.gamma[k] = arw_rnd(1.0f - fg);
    } else {
      c.beta[k] = 0.0f;
      c.gamma[k] = 0.0f;
    }
  }
}

// Local message word: u[k], or exact bf16 RTNE sum u[k] + u2[k] when u2 is bound.
__device__ __forceinline__ int4 r4d_ar_wres_u_word(const int4* __restrict__ u4,
                                                   const int4* __restrict__ u2_4, int k) {
  const int4 a = u4[k];
  if (!u2_4) return a;
  const int4 b = u2_4[k];
  const uint32_t wa[4] = { (uint32_t)a.x, (uint32_t)a.y, (uint32_t)a.z, (uint32_t)a.w };
  const uint32_t wb[4] = { (uint32_t)b.x, (uint32_t)b.y, (uint32_t)b.z, (uint32_t)b.w };
  uint32_t o[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float s0 = arw_bf((unsigned short)wa[q]) + arw_bf((unsigned short)wb[q]);
    const float s1 = arw_bf((unsigned short)(wa[q] >> 16)) + arw_bf((unsigned short)(wb[q] >> 16));
    o[q] = (uint32_t)arw_rne(s0) | ((uint32_t)arw_rne(s1) << 16);
  }
  return make_int4((int)o[0], (int)o[1], (int)o[2], (int)o[3]);
}

// Pre-load all `ns` stream words into registers ahead of the peer handshake.
__device__ __forceinline__ void r4d_ar_wres_pre_load(
    const unsigned short* __restrict__ s, int row, int i0, int n, int ns, long sld,
    R4dArWresPre& p) {
  const unsigned short* srow = s + (long)row * sld + i0;
  for (int k = 0; k < ns; ++k)
    p.h[k] = *reinterpret_cast<const int4*>(srow + (long)k * n);
}

// Apply the wide-residual write from pre-loaded register words.
__device__ __forceinline__ void r4d_ar_wres_apply(
    unsigned short* __restrict__ s, int row, int i0, int n, int ns, long sld,
    int4 u_word, const R4dArWresCoeff& c, const R4dArWresPre& p) {
  const uint32_t wu[4] = { (uint32_t)u_word.x, (uint32_t)u_word.y,
                           (uint32_t)u_word.z, (uint32_t)u_word.w };
  float uv[8];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    uv[2 * q] = arw_bf((unsigned short)wu[q]);
    uv[2 * q + 1] = arw_bf((unsigned short)(wu[q] >> 16));
  }
  unsigned short* srow = s + (long)row * sld + i0;
  for (int k = 0; k < ns; ++k) {
    const float g = c.gamma[k], b = c.beta[k];
    const int4 in = p.h[k];
    const uint32_t w[4] = { (uint32_t)in.x, (uint32_t)in.y, (uint32_t)in.z, (uint32_t)in.w };
    uint32_t o[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float k0 = arw_rnd(arw_bf((unsigned short)w[q]) * g);
      const float k1 = arw_rnd(arw_bf((unsigned short)(w[q] >> 16)) * g);
      const float a0 = uv[2 * q] * b, a1 = uv[2 * q + 1] * b;
      o[q] = (uint32_t)arw_rne(k0 + a0) | ((uint32_t)arw_rne(k1 + a1) << 16);
    }
    *reinterpret_cast<int4*>(srow + (long)k * n) =
        make_int4((int)o[0], (int)o[1], (int)o[2], (int)o[3]);
  }
}

// Direct read-modify-write for multi-word / coded kernels.
__device__ __forceinline__ void r4d_ar_wres_word(
    unsigned short* __restrict__ s, int row, int i0, int n, int ns, long sld,
    int4 u_word, const R4dArWresCoeff& c) {
  const uint32_t wu[4] = { (uint32_t)u_word.x, (uint32_t)u_word.y,
                           (uint32_t)u_word.z, (uint32_t)u_word.w };
  float uv[8];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    uv[2 * q] = arw_bf((unsigned short)wu[q]);
    uv[2 * q + 1] = arw_bf((unsigned short)(wu[q] >> 16));
  }
  unsigned short* srow = s + (long)row * sld + i0;
  for (int k = 0; k < ns; ++k) {
    const float g = c.gamma[k], b = c.beta[k];
    int4* sp = reinterpret_cast<int4*>(srow + (long)k * n);
    const int4 in = *sp;
    const uint32_t w[4] = { (uint32_t)in.x, (uint32_t)in.y, (uint32_t)in.z, (uint32_t)in.w };
    uint32_t o[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float k0 = arw_rnd(arw_bf((unsigned short)w[q]) * g);
      const float k1 = arw_rnd(arw_bf((unsigned short)(w[q] >> 16)) * g);
      const float a0 = uv[2 * q] * b, a1 = uv[2 * q + 1] * b;
      o[q] = (uint32_t)arw_rne(k0 + a0) | ((uint32_t)arw_rne(k1 + a1) << 16);
    }
    *sp = make_int4((int)o[0], (int)o[1], (int)o[2], (int)o[3]);
  }
}
