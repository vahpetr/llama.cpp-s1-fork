// gen_gdn_conv_w4_h128_bf16.hip -- the gated-delta-net depthwise causal convolution and the work
// fused around it, one entry point per serving phase.
//
// PREFILL (gen_rad_gdn_conv_prep): everything the layer does between the qkv projection and the
// chunked scan, in one kernel:
//
//     conv(x)        depthwise causal convolution, width 4, silu, varlen, with the conv-state
//                    cache read at a sequence's first chunk and rewritten from its last tokens
//     split          the packed [q | k | v] channel range into three contiguous tensors
//     l2norm         over each 128-dim q and k head
//     gate           g = -exp(A_log) . softplus(a + dt_bias), beta = sigmoid(b)
//     cumsum         g summed along the chunk, which is what the scan actually consumes
//
// DECODE (gen_rad_gdn_conv_update): same filter, but a step's tokens are a speculative window and
// the state cache is a rolling buffer of width-1 + num_spec entries: a step reads its window
// starting at the slot the last accepted token left, and rewrites the buffer shifted by one.
#include "gen_plugin.h"
#include "gen_common.h"
#include "gen_chain.h"

#include <hip/hip_runtime.h>

#define CP_HD    128            // dims per head, q k and v alike
#define CP_BT     64            // token block = the scan's chunk, so the cumsum stays wave-local
#define CP_W       4            // conv width
#define CP_ST   (CP_W - 1)      // conv state depth
#define CU_MAXT    8            // tokens the decode update preloads into registers
#define CP_DPL     4            // dims per lane (CP_HD / 32)

namespace {

// Round-half-away f32 -> bf16 (one add, matching the fused recurrent update's conv prologue).
__device__ __forceinline__ unsigned short gdn_f2bf(float f) {
  return (unsigned short)((__builtin_bit_cast(unsigned, f) + 0x8000u) >> 16);
}

template <typename WT> struct cp_vec4;
template <> struct cp_vec4<unsigned short> { using T = ushort4; };
template <> struct cp_vec4<float>          { using T = float4; };
template <typename WT> using cp_taps = typename cp_vec4<WT>::T;
static_assert(CP_W == 4, "cp_taps holds a channel's taps in one four-wide vector");

__device__ __forceinline__ float cp_tap(unsigned short w) { return bf2f(w); }
__device__ __forceinline__ float cp_tap(float w) { return w; }

__device__ __forceinline__ float cp_silu(float z) {
  return z * __builtin_amdgcn_rcpf(1.0f + __expf(-z));
}

// softplus, in FLA's two-sided form with the same large-x cutoff
__device__ __forceinline__ float cp_softplus(float x, float thr) {
  if (x > thr) return x;
  return (x > 0.0f) ? (x + __logf(1.0f + __expf(-x)))
                    : __logf(1.0f + __expf(x));
}

template <int ABF16>
__device__ __forceinline__ float cp_ab(const void* p, size_t i) {
  return ABF16 ? bf2f(((const unsigned short*)p)[i]) : ((const float*)p)[i];
}

__device__ __forceinline__ bool gen_has_init(const void* p, int i32, int n) {
  if (!p) return false;
  return i32 ? ((const int*)p)[n] != 0 : ((const unsigned char*)p)[n] != 0;
}

static inline int seqs_of(const RadTensor* cu, int* out) {
  if (!cu || cu->rank != 1 || cu->shape[0] < 2) return GEN_NO(RAD_E_SHAPE);
  if (!gen_contig(cu)) return GEN_NO(RAD_E_STRIDE);
  *out = (int)(cu->shape[0] - 1);
  return RAD_OK;
}

template <int HPB, int ABF16, typename WT>
__global__ __launch_bounds__(HPB * 32)
void gen_gdn_conv_prep_kernel(const unsigned short* __restrict__ x, long xpitch,
                              const WT* __restrict__ wgt,
                              const unsigned short* __restrict__ bias,
                              unsigned short* __restrict__ cstate,
                              long cs_seq, long cs_dim, long cs_tok,
                              const int* __restrict__ cache_idx, long ci_stride,
                              const void* __restrict__ has_init, int hi_i32,
                              const void* __restrict__ av, const void* __restrict__ bv,
                              long ab_stride,
                              const float* __restrict__ A_log, const float* __restrict__ dt_bias,
                              unsigned short* __restrict__ q, unsigned short* __restrict__ k,
                              unsigned short* __restrict__ v,
                              float* __restrict__ go, float* __restrict__ beta,
                              const int* __restrict__ cu, int N, int H, int Hg, float sp_thr)
{
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

  int n = -1, t0 = 0, bos = 0, rows = 0, slen = 0;
  {
    int acc = 0, want = blockIdx.x;
    for (int i = 0; i < N; ++i) {
      const int b = cu[i], e = cu[i + 1];
      const int nc = (e - b + CP_BT - 1) / CP_BT;
      if (want < acc + nc) { n = i; bos = b; slen = e - b; t0 = (want - acc) * CP_BT;
                             rows = min(CP_BT, slen - t0); break; }
      acc += nc;
    }
    if (n < 0) return;
  }
  const bool first = (t0 == 0);

  if (blockIdx.y == 0) {
    for (int hv = warp; hv < H; hv += HPB) {
      const float alog = __expf(A_log[hv]), dtb = dt_bias[hv];
      const int i0 = 2 * lane, i1 = i0 + 1;
      float g0 = 0.0f, g1 = 0.0f;
      if (i0 < rows)
        g0 = -alog * cp_softplus(cp_ab<ABF16>(av, (size_t)(bos + t0 + i0) * ab_stride + hv)
                                 + dtb, sp_thr);
      if (i1 < rows)
        g1 = -alog * cp_softplus(cp_ab<ABF16>(av, (size_t)(bos + t0 + i1) * ab_stride + hv)
                                 + dtb, sp_thr);
      float p = g0 + g1;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const float o = __shfl_up(p, d, 32);
        if (lane >= d) p += o;
      }
      const float pre = p - (g0 + g1);
      if (i0 < rows) {
        go[(size_t)(bos + t0 + i0) * H + hv] = pre + g0;
        beta[(size_t)(bos + t0 + i0) * H + hv] = 1.0f / (1.0f + __expf(
            -cp_ab<ABF16>(bv, (size_t)(bos + t0 + i0) * ab_stride + hv)));
      }
      if (i1 < rows) {
        go[(size_t)(bos + t0 + i1) * H + hv] = pre + g0 + g1;
        beta[(size_t)(bos + t0 + i1) * H + hv] = 1.0f / (1.0f + __expf(
            -cp_ab<ABF16>(bv, (size_t)(bos + t0 + i1) * ab_stride + hv)));
      }
    }
  }

  const int unit = blockIdx.y * HPB + warp;
  const int d0 = unit * CP_HD + lane * CP_DPL;
  const unsigned short* xp = x + (size_t)(bos + t0) * xpitch + d0;

  float wt[CP_W][CP_DPL], bs[CP_DPL];
#pragma unroll
  for (int c = 0; c < CP_DPL; ++c) {
#pragma unroll
    for (int i = 0; i < CP_W; ++i) wt[i][c] = cp_tap(wgt[(size_t)(d0 + c) * CP_W + i]);
    bs[c] = bias ? bf2f(bias[d0 + c]) : 0.0f;
  }

  const int slot = cache_idx ? cache_idx[(size_t)n * ci_stride] : -1;
  float win[CP_W][CP_DPL];
  {
    const bool init = first && slot >= 0 && gen_has_init(has_init, hi_i32, n);
    const unsigned short* sp = init ? (cstate + (size_t)slot * cs_seq
                                       + (size_t)d0 * cs_dim) : nullptr;
#pragma unroll
    for (int i = 0; i < CP_ST; ++i) {
      const int src = t0 - CP_ST + i;
#pragma unroll
      for (int c = 0; c < CP_DPL; ++c) {
        float val = 0.0f;
        if (src >= 0) val = bf2f(x[(size_t)(bos + src) * xpitch + d0 + c]);
        else if (init) val = bf2f(sp[(size_t)c * cs_dim + (size_t)(CP_ST + src) * cs_tok]);
        win[i][c] = val;
      }
    }
  }

  if (first && slot >= 0) {
    unsigned short* sp = cstate + (size_t)slot * cs_seq
                       + (size_t)d0 * cs_dim;
    const bool init = gen_has_init(has_init, hi_i32, n);
#pragma unroll
    for (int c = 0; c < CP_DPL; ++c) {
#pragma unroll
      for (int i = 0; i < CP_ST; ++i) {
        const int src = slen - CP_ST + i;
        unsigned short val = 0;
        if (src >= 0) val = x[(size_t)(bos + src) * xpitch + d0 + c];
        else if (init) val = sp[(size_t)c * cs_dim + (size_t)(CP_ST + src) * cs_tok];
        sp[(size_t)c * cs_dim + (size_t)i * cs_tok] = val;
      }
    }
  }

  const int hq = unit, hk = unit - Hg, hv = unit - 2 * Hg;
  const int region = (unit < Hg) ? 0 : ((unit < 2 * Hg) ? 1 : 2);

  for (int t = 0; t < rows; ++t) {
    float o[CP_DPL];
    {
      const unsigned short* xr = xp + (size_t)t * xpitch;
      const ushort4 raw = *(const ushort4*)xr;
      win[CP_W - 1][0] = bf2f(raw.x); win[CP_W - 1][1] = bf2f(raw.y);
      win[CP_W - 1][2] = bf2f(raw.z); win[CP_W - 1][3] = bf2f(raw.w);
    }
#pragma unroll
    for (int c = 0; c < CP_DPL; ++c) {
      float acc = bs[c];
#pragma unroll
      for (int i = 0; i < CP_W; ++i) acc += wt[i][c] * win[i][c];
      o[c] = bf2f(gdn_f2bf(cp_silu(acc)));
    }

    if (region < 2) {
      float ss = 0.0f;
#pragma unroll
      for (int c = 0; c < CP_DPL; ++c) ss += o[c] * o[c];
      ss = gen_wave_sum32(ss);
      const float inv = 1.0f / sqrtf(ss + 1e-6f);
      unsigned short* dst = (region ? k : q)
                          + ((size_t)(bos + t0 + t) * Hg + (region ? hk : hq)) * CP_HD
                          + lane * CP_DPL;
      *(ushort4*)dst = make_ushort4(gdn_f2bf(o[0] * inv), gdn_f2bf(o[1] * inv),
                                    gdn_f2bf(o[2] * inv), gdn_f2bf(o[3] * inv));
    } else {
      unsigned short* dst = v + ((size_t)(bos + t0 + t) * H + hv) * CP_HD + lane * CP_DPL;
      *(ushort4*)dst = make_ushort4(gdn_f2bf(o[0]), gdn_f2bf(o[1]),
                                    gdn_f2bf(o[2]), gdn_f2bf(o[3]));
    }

#pragma unroll
    for (int i = 0; i < CP_W - 1; ++i)
#pragma unroll
      for (int c = 0; c < CP_DPL; ++c) win[i][c] = win[i + 1][c];
  }
}

template <typename WT>
static int cp_prep_launch(
    const void* x, long xpitch, const void* wgt, const void* bias, void* cstate,
    long cs_seq, long cs_dim, long cs_tok, const void* cache_idx, long ci_stride,
    const void* has_init, int hi_i32,
    const void* a, const void* b, long ab_stride, int ab_is_bf16, const void* A_log,
    const void* dt_bias, void* q, void* k, void* v, void* g, void* beta, const void* cu,
    int N, int T, int H, int Hg, int K, int V, int width, float softplus_thr, void* stream)
{
  if (K != CP_HD || V != CP_HD || width != CP_W) return -1;
  const int units = 2 * Hg + H;
  int hpb = 8;
  while (hpb > 1 && (Hg % hpb || H % hpb)) hpb >>= 1;
  const int nchunk_ub = (T + CP_BT - 1) / CP_BT + N;
  dim3 grid(nchunk_ub, units / hpb), blk(hpb * 32);
#define CP_LAUNCH(P, AB)                                                                      \
  hipLaunchKernelGGL((gen_gdn_conv_prep_kernel<P, AB, WT>), grid, blk, 0, (hipStream_t)stream, \
                     (const unsigned short*)x, xpitch, (const WT*)wgt,                        \
                     (const unsigned short*)bias, (unsigned short*)cstate,                    \
                     cs_seq, cs_dim, cs_tok, (const int*)cache_idx, ci_stride,                \
                     has_init, hi_i32, a, b, ab_stride,                                     \
                     (const float*)A_log, (const float*)dt_bias, (unsigned short*)q,          \
                     (unsigned short*)k, (unsigned short*)v, (float*)g, (float*)beta,         \
                     (const int*)cu, N, H, Hg, softplus_thr)
#define CP_SWITCH(AB)                                                                         \
  switch (hpb) {                                                                              \
    case 8: CP_LAUNCH(8, AB); break;                                                          \
    case 4: CP_LAUNCH(4, AB); break;                                                          \
    case 2: CP_LAUNCH(2, AB); break;                                                          \
    default: CP_LAUNCH(1, AB); break;                                                         \
  }
  if (ab_is_bf16) { CP_SWITCH(1); } else { CP_SWITCH(0); }
#undef CP_SWITCH
#undef CP_LAUNCH
  return (int)hipGetLastError();
}

template <int HPB, typename WT>
__device__ __forceinline__ void gen_gdn_conv_update_body(
    const unsigned short* __restrict__ x, long xpitch,
    const WT* __restrict__ wgt,
    const unsigned short* __restrict__ bias,
    unsigned short* __restrict__ cstate,
    long cs_seq, long cs_dim, long cs_tok, int state_len_max,
    const int* __restrict__ cache_idx, long ci_stride,
    const int* __restrict__ naccept,
    unsigned short* __restrict__ q, unsigned short* __restrict__ k,
    unsigned short* __restrict__ v,
    const int* __restrict__ cu, int H, int Hg, int maxq)
{
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n = blockIdx.x;
  const int bos = cu[n], slen = cu[n + 1] - bos;
  if (slen <= 0) return;
  const int slot = cache_idx[(size_t)n * ci_stride];
  if (slot < 0) return;

  const int off = naccept ? (naccept[n] - 1) : 0;
  if (off < 0 || off + CP_ST > state_len_max || slen > maxq) return;
  const int slen_eff = state_len_max - (maxq - slen);

  const int unit = blockIdx.y * HPB + warp;
  const int d0 = unit * CP_HD + lane * CP_DPL;

  float wt[CP_W][CP_DPL], bs[CP_DPL];
#pragma unroll
  for (int c = 0; c < CP_DPL; ++c) {
    const cp_taps<WT> w4 = *(const cp_taps<WT>*)(wgt + (size_t)(d0 + c) * CP_W);
    const WT* ws = (const WT*)&w4;
#pragma unroll
    for (int i = 0; i < CP_W; ++i) wt[i][c] = cp_tap(ws[i]);
    bs[c] = bias ? bf2f(bias[d0 + c]) : 0.0f;
  }

  const int csd = (int)cs_dim, cst = (int)cs_tok, xpi = (int)xpitch;
  unsigned short* const sp = cstate + (size_t)slot * cs_seq + (size_t)d0 * cs_dim;
  const unsigned short* const xrow = x + (size_t)bos * xpitch + d0;
  ushort4 xb[CU_MAXT];
  const bool xpre = (slen <= CU_MAXT);
#pragma unroll
  for (int t = 0; t < CU_MAXT; ++t)
    if (xpre && t < slen) xb[t] = *(const ushort4*)(xrow + t * xpi);
  float win[CP_W][CP_DPL];
  unsigned short hist[CP_ST][CP_DPL];
  {
    const unsigned short* hp = sp + off * cst;
#pragma unroll
    for (int i = 0; i < CP_ST; ++i)
#pragma unroll
      for (int c = 0; c < CP_DPL; ++c) {
        const unsigned short raw = hp[c * csd + i * cst];
        hist[i][c] = raw;
        win[i][c] = bf2f(raw);
      }
  }

  const int hq = unit, hk = unit - Hg, hv = unit - 2 * Hg;
  const int region = (unit < Hg) ? 0 : ((unit < 2 * Hg) ? 1 : 2);

  unsigned short* op = (region == 2)
      ? (v + ((size_t)bos * H + hv) * CP_HD + lane * CP_DPL)
      : ((region ? k : q) + ((size_t)bos * Hg + (region ? hk : hq)) * CP_HD + lane * CP_DPL);
  const int ostep = (region == 2) ? H * CP_HD : Hg * CP_HD;

#define CU_TOKEN_BODY(RAW)                                                       \
    {                                                                            \
      const ushort4 raw_ = (RAW);                                                \
      win[CP_W - 1][0] = bf2f(raw_.x); win[CP_W - 1][1] = bf2f(raw_.y);           \
      win[CP_W - 1][2] = bf2f(raw_.z); win[CP_W - 1][3] = bf2f(raw_.w);           \
      unsigned short out[CP_DPL];                                                \
      _Pragma("unroll")                                                          \
      for (int c = 0; c < CP_DPL; ++c) {                                         \
        float acc = bs[c];                                                       \
        _Pragma("unroll")                                                        \
        for (int i = 0; i < CP_W; ++i) acc += wt[i][c] * win[i][c];              \
        out[c] = gdn_f2bf(cp_silu(acc));                                         \
      }                                                                          \
      *(ushort4*)op = make_ushort4(out[0], out[1], out[2], out[3]);               \
      op += ostep;                                                               \
      _Pragma("unroll")                                                          \
      for (int i = 0; i < CP_W - 1; ++i)                                         \
        _Pragma("unroll")                                                        \
        for (int c = 0; c < CP_DPL; ++c) win[i][c] = win[i + 1][c];              \
    }
  if (xpre) {
#pragma unroll
    for (int t = 0; t < CU_MAXT; ++t) {
      if (t < slen) CU_TOKEN_BODY(xb[t])
    }
  } else {
    for (int t = 0; t < slen; ++t) CU_TOKEN_BODY(*(const ushort4*)(xrow + t * xpi))
  }

  const int VAL = CP_W - 2;
  const int nh = slen_eff - slen < 0 ? 0 : (slen_eff - slen);
#pragma unroll
  for (int c = 0; c < CP_DPL; ++c) {
    unsigned short* dst = sp + c * csd;
#pragma unroll
    for (int i = 0; i + 1 < CP_ST; ++i)
      if (i < nh && i < slen_eff) dst[i * cst] = hist[i + 1][c];
    if (xpre) {
#pragma unroll
      for (int t = 0; t < CU_MAXT; ++t) {
        const int i = t + VAL;
        if (i >= nh && i < slen_eff && t < slen) {
          const ushort4 vv = xb[t];
          dst[i * cst] = (c == 0) ? vv.x : (c == 1) ? vv.y : (c == 2) ? vv.z : vv.w;
        }
      }
    }
    for (int i = nh; i < slen_eff; ++i) {
      const int ti = i - VAL;
      if (!xpre || ti < 0 || ti >= slen) dst[i * cst] = xrow[ti * xpi + c];
    }
  }
#undef CU_TOKEN_BODY
}

template <int HPB, typename WT, class CH = GenUnchained>
__global__ __launch_bounds__(HPB * 32)
void gen_gdn_conv_update_kernel(const unsigned short* __restrict__ x, long xpitch,
                                const WT* __restrict__ wgt,
                                const unsigned short* __restrict__ bias,
                                unsigned short* __restrict__ cstate,
                                long cs_seq, long cs_dim, long cs_tok, int state_len_max,
                                const int* __restrict__ cache_idx, long ci_stride,
                                const int* __restrict__ naccept,
                                unsigned short* __restrict__ q, unsigned short* __restrict__ k,
                                unsigned short* __restrict__ v,
                                const int* __restrict__ cu, int H, int Hg, int maxq) {
  if constexpr (CH::on) gen_chain_wait();
  gen_gdn_conv_update_body<HPB, WT>(x, xpitch, wgt, bias, cstate, cs_seq, cs_dim, cs_tok,
                                    state_len_max, cache_idx, ci_stride, naccept, q, k, v,
                                    cu, H, Hg, maxq);
  if constexpr (CH::on) gen_chain_done();
}

template <typename WT>
static int cu_update_launch(
    const void* x, long xpitch, const void* wgt, const void* bias, void* cstate,
    long cs_seq, long cs_dim, long cs_tok, int state_len_max, const void* cache_idx,
    long ci_stride, const void* num_accepted, void* q, void* k, void* v, const void* cu,
    int N, int H, int Hg, int K, int V, int width, int max_query_len, void* stream, bool chain)
{
  if (K != CP_HD || V != CP_HD || width != CP_W) return -1;
  const int units = 2 * Hg + H;
  int hpb = 8;
  while (hpb > 1 && (Hg % hpb || H % hpb)) hpb >>= 1;
  while (hpb > 1 && (long)N * (units / hpb) < 256) hpb >>= 1;
  dim3 grid(N, units / hpb), blk(hpb * 32);
  int emit_rc = RAD_OK;
#define CU_LAUNCH(P)                                                                          \
  emit_rc = GEN_EMIT((RadStream)stream,                                                       \
                     (chain ? gen_gdn_conv_update_kernel<P, WT, r4dchain>                     \
                            : gen_gdn_conv_update_kernel<P, WT, GenUnchained>),               \
                     grid, blk, 0,                                                            \
                     (const unsigned short*)x, xpitch, (const WT*)wgt,                        \
                     (const unsigned short*)bias, (unsigned short*)cstate, cs_seq, cs_dim,    \
                     cs_tok, state_len_max, (const int*)cache_idx, ci_stride,                 \
                     (const int*)num_accepted, (unsigned short*)q, (unsigned short*)k,        \
                     (unsigned short*)v, (const int*)cu, H, Hg, max_query_len)
  switch (hpb) {
    case 8: CU_LAUNCH(8); break;
    case 4: CU_LAUNCH(4); break;
    case 2: CU_LAUNCH(2); break;
    default: CU_LAUNCH(1); break;
  }
#undef CU_LAUNCH
  if (emit_rc != RAD_OK) return 1;
  return (int)hipGetLastError();
}

}  // namespace

// ============================================================== the plugin ABI entry points

enum { OPD_CP_X = 0, OPD_CP_W, OPD_CP_B, OPD_CP_ALOG, OPD_CP_DTB, OPD_CP_CSTATE, OPD_CP_CU,
       OPD_CP_A, OPD_CP_BGATE, OPD_CP_CACHE_IDX, OPD_CP_HAS_INIT,
       OPD_CP_Q, OPD_CP_K, OPD_CP_V, OPD_CP_G, OPD_CP_BETA };

extern "C" int gen_rad_gdn_conv_prep(const RadArgs* a, RadStream s) {
    const RadTensor* x    = gen_opt(a, OPD_CP_X);
    const RadTensor* w    = gen_opt(a, OPD_CP_W);
    const RadTensor* b    = gen_opt(a, OPD_CP_B);
    const RadTensor* alog = gen_opt(a, OPD_CP_ALOG);
    const RadTensor* dtb  = gen_opt(a, OPD_CP_DTB);
    const RadTensor* cst  = gen_opt(a, OPD_CP_CSTATE);
    const RadTensor* cu   = gen_opt(a, OPD_CP_CU);
    const RadTensor* q    = gen_opt(a, OPD_CP_Q);
    const RadTensor* k    = gen_opt(a, OPD_CP_K);
    const RadTensor* v    = gen_opt(a, OPD_CP_V);
    const RadTensor* g    = gen_opt(a, OPD_CP_G);
    const RadTensor* beta = gen_opt(a, OPD_CP_BETA);
    const RadTensor* ta   = gen_opt(a, OPD_CP_A);
    const RadTensor* tb   = gen_opt(a, OPD_CP_BGATE);
    const RadTensor* cidx = gen_opt(a, OPD_CP_CACHE_IDX);
    const RadTensor* hin  = gen_opt(a, OPD_CP_HAS_INIT);

    if (!x || !w || !alog || !dtb || !cst || !cu || !q || !k || !v || !g || !beta)
        return GEN_NO(RAD_E_INVAL);
    if (!ta || !tb || !cidx) return GEN_NO(RAD_E_INVAL);

    if (x->rank < 2 || q->rank != 3 || k->rank != 3 || v->rank != 3) return GEN_NO(RAD_E_SHAPE);
    if (g->rank != 2 || beta->rank != 2 || cst->rank != 3 || ta->rank != 2) return GEN_NO(RAD_E_SHAPE);

    int N = 0;
    int rc = seqs_of(cu, &N);
    if (rc != RAD_OK) return rc;

    const long long xpitch = gen_row_pitch(x);
    if (xpitch < 0 || ((uintptr_t)x->data & 7) || (xpitch & 3)) return GEN_NO(RAD_E_STRIDE);
    const long long ab_stride = gen_row_pitch(ta);
    if (ab_stride < 0) return GEN_NO(RAD_E_STRIDE);
    if (gen_row_pitch(tb) != ab_stride) return GEN_NO(RAD_E_STRIDE);

    if (!gen_contig(q) || !gen_contig(k) || !gen_contig(v) || !gen_contig(g) ||
        !gen_contig(beta) || !gen_contig(w) || !gen_contig(alog) || !gen_contig(dtb))
        return GEN_NO(RAD_E_STRIDE);
    if (cidx->rank < 1) return GEN_NO(RAD_E_SHAPE);

    const long long T  = q->shape[0];
    const long long Hg = q->shape[1];
    const long long K  = q->shape[2];
    const long long H  = v->shape[1];
    const long long V  = v->shape[2];
    if (k->shape[0] != T || k->shape[1] != Hg || k->shape[2] != K) return GEN_NO(RAD_E_SHAPE);
    if (v->shape[0] != T) return GEN_NO(RAD_E_SHAPE);
    if (g->shape[0] != T || g->shape[1] != H) return GEN_NO(RAD_E_SHAPE);
    if (beta->shape[0] != T || beta->shape[1] != H) return GEN_NO(RAD_E_SHAPE);
    if (H == 0 || Hg == 0 || H % Hg) return GEN_NO(RAD_E_SHAPE);

    const int width = (int)gen_geti_or(a, "conv_width", 4);
    const float thr = (float)gen_getf(a, "softplus_thr", 20.0);
    if ((float)gen_getf(a, "l2_eps", 1e-6) != 1e-6f) return GEN_NO(RAD_E_UNSUPPORTED);
    const int ab_is_bf16 = (ta->dtype == RAD_BF16) ? 1 : 0;
    if (tb->dtype != ta->dtype) return GEN_NO(RAD_E_DTYPE);
    if (!ab_is_bf16 && ta->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);

    GEN_DT(x, RAD_BF16); GEN_DT(cst, RAD_BF16);
    GEN_DT(q, RAD_BF16); GEN_DT(k, RAD_BF16); GEN_DT(v, RAD_BF16);
    if (b && b->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    if (b && !gen_contig(b)) return GEN_NO(RAD_E_STRIDE);
    GEN_DT(alog, RAD_F32); GEN_DT(dtb, RAD_F32); GEN_DT(g, RAD_F32); GEN_DT(beta, RAD_F32);
    if (w->dtype != RAD_BF16 && w->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    const auto prep = w->dtype == RAD_F32 ? cp_prep_launch<float> : cp_prep_launch<unsigned short>;

    return GEN_RAW(prep(
        x->data, (long)xpitch, w->data, b ? b->data : nullptr, cst->data,
        (long)cst->stride[0], (long)cst->stride[1], (long)cst->stride[2],
        cidx->data, (long)cidx->stride[0], hin ? hin->data : nullptr,
        hin && (hin->dtype == RAD_I32 || hin->dtype == RAD_U32),
        ta->data, tb->data, (long)ab_stride, ab_is_bf16,
        alog->data, dtb->data, q->data, k->data, v->data, g->data, beta->data,
        cu->data, N, (int)T, (int)H, (int)Hg, (int)K, (int)V, width, thr, s));
}

enum { CUP_X = 0, CUP_W, CUP_B, CUP_CSTATE, CUP_SIDX, CUP_NACC, CUP_CU, CUP_Q, CUP_K, CUP_V };

extern "C" int gen_rad_gdn_conv_update(const RadArgs* a, RadStream s) {
    const RadTensor* x    = gen_opt(a, CUP_X);
    const RadTensor* w    = gen_opt(a, CUP_W);
    const RadTensor* b    = gen_opt(a, CUP_B);
    const RadTensor* cst  = gen_opt(a, CUP_CSTATE);
    const RadTensor* sidx = gen_opt(a, CUP_SIDX);
    const RadTensor* nacc = gen_opt(a, CUP_NACC);
    const RadTensor* cu   = gen_opt(a, CUP_CU);
    const RadTensor* q    = gen_opt(a, CUP_Q);
    const RadTensor* k    = gen_opt(a, CUP_K);
    const RadTensor* v    = gen_opt(a, CUP_V);
    if (!x || !w || !cst || !sidx || !cu || !q || !k || !v) return GEN_NO(RAD_E_INVAL);
    if (cst->rank != 3 || q->rank != 3 || k->rank != 3 || v->rank != 3) return GEN_NO(RAD_E_SHAPE);
    if (sidx->rank < 1) return GEN_NO(RAD_E_SHAPE);

    int N = 0;
    int rc = seqs_of(cu, &N);
    if (rc != RAD_OK) return rc;

    const long long xpitch = gen_row_pitch(x);
    if (xpitch < 0 || ((uintptr_t)x->data & 7) || (xpitch & 3)) return GEN_NO(RAD_E_STRIDE);
    if (!gen_contig(q) || !gen_contig(k) || !gen_contig(v) || !gen_contig(w))
        return GEN_NO(RAD_E_STRIDE);

    const long long T  = q->shape[0];
    const long long Hg = q->shape[1];
    const long long K  = q->shape[2];
    const long long H  = v->shape[1];
    const long long V  = v->shape[2];
    if (H == 0 || Hg == 0 || H % Hg) return GEN_NO(RAD_E_SHAPE);
    if (v->shape[0] != T || k->shape[0] != T || k->shape[1] != Hg || k->shape[2] != K)
        return GEN_NO(RAD_E_SHAPE);

    GEN_DT(x, RAD_BF16); GEN_DT(cst, RAD_BF16);
    GEN_DT(q, RAD_BF16); GEN_DT(k, RAD_BF16); GEN_DT(v, RAD_BF16);
    if (b && b->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    if (b && !gen_contig(b)) return GEN_NO(RAD_E_STRIDE);
    if (w->dtype != RAD_BF16 && w->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    const auto update = w->dtype == RAD_F32 ? cu_update_launch<float> : cu_update_launch<unsigned short>;

    const int width = (int)gen_geti_or(a, "conv_width", 4);
    const long long state_len_max = cst->shape[2];
    const long long mql = state_len_max - (width - 2);
    if (width < 2 || mql < 1) return GEN_NO(RAD_E_SHAPE);

    const bool chain = gen_geti_or(a, "chain", 0) != 0 && gen_chain_rows_ok(T);
    return GEN_RAW(update(
        x->data, (long)xpitch, w->data, b ? b->data : nullptr, cst->data,
        (long)cst->stride[0], (long)cst->stride[1], (long)cst->stride[2],
        (int)state_len_max, sidx->data, (long)sidx->stride[0],
        nacc ? nacc->data : nullptr, q->data, k->data, v->data, cu->data,
        N, (int)H, (int)Hg, (int)K, (int)V, width, (int)mql, s, chain));
}
