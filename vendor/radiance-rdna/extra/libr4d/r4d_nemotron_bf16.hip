// Model-local BF16 WMMA attention (embed_attn). Non-WMMA ops live in libgeneric/gen_nemotron_bf16.hip.
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_dt16.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>

namespace {
__device__ float bf2f(uint16_t x) {
  return __builtin_bit_cast(float, (uint32_t)x << 16);
}
__device__ float narrow(float x) {
  return bf2f(f32_to_bf16(x));
}

__global__ void validate_cu(const int* x, int64_t stride, int M, int extra, int limit, int* valid) {
  if (threadIdx.x || blockIdx.x) return;
  *valid = 0;
  bool ok = x[0] == 0 && x[(int64_t)extra * stride] == M;
  for (int s = 0; s < extra; ++s) {
    const int64_t b = x[(int64_t)s * stride], e = x[(int64_t)(s + 1) * stride];
    ok = ok && b >= 0 && e > b && e <= M && e - b <= limit;
  }
  if (!ok) return;
  *valid = 1;
}

template <int D>
__global__ __launch_bounds__(32) void attention(const uint16_t* q, const uint16_t* k,
                                                const uint16_t* v, uint16_t* out, const int* cu,
                                                int64_t cus, int M, int H, int G, int64_t ql,
                                                int64_t kl, int64_t vl, int64_t ol, float scale,
                                                const int* valid) {
  if (*valid != 1) return;
  using BF = DT16<0>;
  const int lane = threadIdx.x, c = lane & 15, h = lane >> 4;
  const int begin = cu[(int64_t)blockIdx.z * cus], end = cu[(int64_t)(blockIdx.z + 1) * cus];
  const int qi = blockIdx.x * 16 + c, head = blockIdx.y, kh = head / G;
  if ((int)blockIdx.x * 16 >= end - begin) return;
  const int qr = begin + min(qi, end - begin - 1);
  typename BF::frag qf[D / 16];
  for (int t = 0; t < D / 16; ++t) {
    typename BF::frag f;
    for (int e = 0; e < 8; ++e)
      BF::set(f, e, __builtin_bit_cast(__bf16, q[(int64_t)qr * ql + head * D + t * 16 + h * 8 + e]));
    qf[t] = f;
  }
  __shared__ uint16_t sv[D][24];
  __shared__ float sp[16][16];
  v8f acc[D / 16];
  for (int t = 0; t < D / 16; ++t)
    acc[t] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
  float mx = -INFINITY, denom = 0;
  for (int pass = 0; pass < 3; ++pass) {
    for (int kb = begin; kb < end; kb += 16) {
      v8f s = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
      if constexpr (D == 64) {
        for (int e = 0; e < 8; ++e) {
          const int kr = min(kb + h * 8 + e, end - 1);
          float dot = 0;
          for (int d = 0; d < D; ++d)
            dot +=
              bf2f(q[(int64_t)qr * ql + head * D + d]) * bf2f(k[(int64_t)kr * kl + kh * D + d]);
          s[e] = dot;
        }
      } else {
        for (int t = 0; t < D / 16; ++t) {
          typename BF::frag f;
          const int kr = min(kb + c, end - 1);
          for (int e = 0; e < 8; ++e)
            BF::set(f, e, __builtin_bit_cast(__bf16, k[(int64_t)kr * kl + kh * D + t * 16 + h * 8 + e]));
          s = BF::wmma(f, qf[t], s);
        }
      }
      float p[8];
      for (int e = 0; e < 8; ++e) {
        const float score = narrow(narrow(s[e]) * scale);
        p[e] = kb + h * 8 + e < end ? score : -INFINITY;
        if (pass == 0)
          mx = fmaxf(mx, p[e]);
        else
          p[e] = expf(p[e] - mx);
        if (pass == 1 && D != 64) denom += p[e];
      }
      if constexpr (D == 64) {
        if (pass == 1) {
          for (int e = 0; e < 8; ++e)
            denom += __shfl(p[e], c);
          for (int e = 0; e < 8; ++e)
            denom += __shfl(p[e], c + 16);
        }
      }
      if (pass != 2) continue;
      if constexpr (D == 64) {
        for (int e = 0; e < 8; ++e)
          sp[c][h * 8 + e] = narrow(p[e] / denom);
        __syncthreads();
        for (int j = 0; j < 16 && kb + j < end; ++j)
          for (int t = 0; t < D / 16; ++t)
            for (int e = 0; e < 8; ++e)
              acc[t][e] += sp[c][j] * bf2f(v[(int64_t)(kb + j) * vl + kh * D + t * 16 + h * 8 + e]);
        __syncthreads();
        continue;
      }
      for (int z = lane; z < D * 16; z += 32) {
        const int d = z / 16, key = z % 16;
        sv[d][key] = kb + key < end ? v[(int64_t)(kb + key) * vl + kh * D + d] : 0;
      }
      __syncthreads();
      typename BF::frag pf;
      for (int e = 0; e < 8; ++e)
        BF::set(pf, e, __builtin_bit_cast(__bf16, f32_to_bf16(p[e] / denom)));
      for (int t = 0; t < D / 16; ++t) {
        typename BF::frag vf;
        for (int e = 0; e < 8; ++e)
          BF::set(vf, e, __builtin_bit_cast(__bf16, sv[t * 16 + c][h * 8 + e]));
        acc[t] = BF::wmma(vf, pf, acc[t]);
      }
      __syncthreads();
    }
    if (pass == 0) mx = fmaxf(mx, __shfl_xor(mx, 16));
    if (pass == 1 && D != 64) denom += __shfl_xor(denom, 16);
  }
  if (qi >= end - begin) return;
  for (int t = 0; t < D / 16; ++t)
    for (int e = 0; e < 8; ++e)
      out[(int64_t)(begin + qi) * ol + head * D + t * 16 + h * 8 + e] = f32_to_bf16(acc[t][e]);
}

bool matrix(const RadTensor& t, int64_t m, int64_t n) {
  constexpr int64_t max_elements = INT64_MAX / 2;
  if (!t.data || t.dtype != RAD_BF16 || t.rank != 2 || t.shape[0] != m || t.shape[1] != n ||
      m <= 0 || n <= 0 || t.stride[1] <= 0 || t.stride[0] <= 0 || n > max_elements / t.stride[1])
    return false;
  const int64_t columns = (n - 1) * t.stride[1];
  return t.stride[0] >= columns + 1 && (m - 1) <= (max_elements - columns) / t.stride[0];
}
bool indices(const RadTensor& t, int64_t n) {
  constexpr int64_t max_elements = INT64_MAX / 4;
  if (!t.data || t.dtype != RAD_I32 || t.rank != 1u || n <= 0 ||
      t.stride[0] <= 0 || n > max_elements / t.stride[0])
    return false;
  return t.shape[0] == n;
}
int finish() {
  return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
}  // namespace

extern "C" int r4d_embed_attn_h64_wmma_launch(
    const void* q, const void* k, const void* v, void* o,
    const int* cu, int64_t cu_stride, int heads, int gqa, int num_seqs, int max_seqlen,
    float scale, int64_t q_ld, int64_t k_ld, int64_t v_ld, int64_t o_ld,
    const int* valid, RadStream stream);
extern "C" int r4d_embed_attn_h128_wmma_launch(
    const void* q, const void* k, const void* v, void* o,
    const int* cu, int64_t cu_stride, int heads, int gqa, int num_seqs, int max_seqlen,
    float scale, int64_t q_ld, int64_t k_ld, int64_t v_ld, int64_t o_ld,
    const int* valid, RadStream stream);

extern "C" int64_t r4d_nemotron_scratch(const RadArgs*) {
  return 4;
}

extern "C" int r4d_rad_embed_attn(const RadArgs* a, RadStream stream) {
  if (!rad_args_have(a, 5)) return RAD_E_INVAL;
  const auto &q = a->t[0], &k = a->t[1], &v = a->t[2], &cu = a->t[3], &o = a->t[4];
  const int64_t M = q.rank == 2 ? q.shape[0] : 0, D = r4d_geti_or(a, "head_dim", 0),
                G = r4d_geti_or(a, "gqa", 0), H = D > 0 ? q.shape[1] / D : 0,
                S = cu.rank == 1 ? cu.shape[0] - 1 : 0;
  if (M <= 0 || M > INT_MAX || M > r4d_geti_or(a, "M", 0) || (D != 64 && D != 128) || G <= 0 ||
      H <= 0 || H > 65535 || H % G || S <= 0 || S > 65535 || r4d_geti_or(a, "causal", 0) != 0 ||
      !matrix(q, M, H * D) || !matrix(k, M, H / G * D) || !matrix(v, M, H / G * D) ||
      !matrix(o, M, H * D) || !indices(cu, S + 1) || q.stride[1] != 1 || k.stride[1] != 1 ||
      v.stride[1] != 1 || o.stride[1] != 1)
    return RAD_E_SHAPE;
  const float sc = r4d_getf(a, "scale", 1.0 / std::sqrt((float)D));
  if (!std::isfinite(sc) || sc <= 0) return RAD_E_INVAL;
  const int64_t limit = std::min<int64_t>({M, 32768, r4d_geti_or(a, "max_seqlen", 32768)});
  if (limit <= 0) return RAD_E_SHAPE;
  if (!a->scratch || a->scratch_bytes < 4) return RAD_E_SCRATCH;
  hipLaunchKernelGGL(validate_cu, dim3(1), dim3(1), 0, (hipStream_t)stream, (const int*)cu.data,
                     cu.stride[0], (int)M, (int)S, (int)limit, (int*)a->scratch);
  if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;
  dim3 grid((limit + 15) / 16, H, S);
#define LAUNCH(DIM)                                                                                \
  hipLaunchKernelGGL((attention<DIM>), grid, dim3(32), 0, (hipStream_t)stream,                     \
                     (const uint16_t*)q.data, (const uint16_t*)k.data, (const uint16_t*)v.data,    \
                     (uint16_t*)o.data, (const int*)cu.data, cu.stride[0], (int)M, (int)H, (int)G, \
                     q.stride[0], k.stride[0], v.stride[0], o.stride[0], sc,                       \
                     (const int*)a->scratch)
  const uintptr_t ptr_align =
      (uintptr_t)q.data | (uintptr_t)k.data | (uintptr_t)v.data | (uintptr_t)o.data;
  const int64_t ld_align = q.stride[0] | k.stride[0] | v.stride[0] | o.stride[0];
  if ((ptr_align & 15u) == 0 && (ld_align & 7) == 0) {
    if (D == 64) {
      return r4d_embed_attn_h64_wmma_launch(
          q.data, k.data, v.data, o.data, (const int*)cu.data, cu.stride[0], (int)H, (int)G,
          (int)S, (int)limit, sc, q.stride[0], k.stride[0], v.stride[0], o.stride[0],
          (const int*)a->scratch, stream);
    }
    return r4d_embed_attn_h128_wmma_launch(
        q.data, k.data, v.data, o.data, (const int*)cu.data, cu.stride[0], (int)H, (int)G,
        (int)S, (int)limit, sc, q.stride[0], k.stride[0], v.stride[0], o.stride[0],
        (const int*)a->scratch, stream);
  }
  if (D == 64) LAUNCH(64);
  else         LAUNCH(128);
#undef LAUNCH
  return finish();
}
