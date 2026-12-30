// r3d_gdp: NemoChonk's gated DeltaProduct (gdp_update, gdp_chunk) on gfx11, the port of
// libr4d/r4d_gdp.hip.
//
// gfx11 port. The algorithm, blocking, split and numerics are libr4d's; the token kernels
// (gdp_update, the anchor replay) are plain VALU, with a TP4 specialization below. What changes is the
// WMMA result layout (kernelcommon/rad_gpu_gdn_wmma_gfx11.h): gfx11 puts accumulator element r of
// lane L at row 2 r + L / 16, where gfx12 has 8 (L / 16) + r. Every epilogue that indexed rows
// as `16 t + 8 hi + r` indexes `16 t + 2 r + hi` here, and the runs it stored as one 16-byte row
// (the state tiles, x^T, U'^T) become stride-2 stores (split8s); the R tile's eight values per
// lane are fetched at steps 2 r + hi. The fragment helpers (frag, fragT, mma) come from the gfx11
// GDN layer and already hold the whole 16-wide k run per lane.
//
// Original header (libr4d):
// head_k 128, head_v a
// multiple of 32 up to 128, `householder` Householder steps a token, f32 state [slot, H, V, K].
//
// The math is libref/ref_gdp.cpp's (gdp.md §4-§7); see that file for the recurrence and the
// chunked WY form. Per token: g = max(-exp(A_log) softplus(a + dt_bias), lower_bound), S *= e^g once, then for each
// step j in order u = beta_j (v_j - S k^_j), S += u k^_j^T, and o = S q^ once, with k^ and q^ L2
// normalised in f32 (eps inside the root) and q^ scaled.
//
// Precision. Both kernels keep the state and every product with it in f32 terms, so they agree
// with libref (all-f32) to summation order, not to FLA's bf16 chunk precision (gdp.md §7, §9):
//
//   gdp_update  plain f32 VALU: four lanes a state row (32 columns per lane), or eight lanes (16 columns per lane) in the 6-head anchor specialization.
//   gdp_chunk   WMMA where an operand is exact in bf16 and f32 VALU elsewhere. The raw q and k rows
//               are bf16 inputs, so k_i.k_j and q_i.k_j are exact products on the matrix cores; the
//               L2 norms are folded in afterwards as f32 scalars (k^_i = r_i k_i), never rounded
//               into the operands. The f32 state, and the f32 decayed u fed to the state update, go
//               through the matrix cores as a bf16 pair x = hi + lo (hi = bf16(x), lo =
//               bf16(x - hi)): with k exact on the other side the product loses about 2^-17 of x,
//               two WMMAs where one would lose 2^-9. The triangular solve and the output's u sum
//               are f32 VALU (the solve in four partial sums a row, see the kernel).
//   gdp_chunk, split (when the launch is handed scratch): the state-independent half -- norms,
//               decays, Gram products, T = (I + A)^-1 in f32 and the block's weights Tw and Pt --
//               runs over every block at once (r3d_gdp_prep_kernel), and the sequential scan
//               applies Tw and Pt on WMMA with both sides as bf16 pairs (three products; about
//               2^-16 of each term, against the fused kernel's f32 sums). Measured against libref
//               the split form's state error is about twice the fused one's, a fiftieth of the
//               device test's bound (tests/gdp_device_test.cpp).
//
// Rows of the state are independent: row e's update reads only row e and the shared keys. Except for
// the six-head anchor specialization, both kernels split head_v into 32-row slices, a workgroup each, recomputing the per-token keys (the
// chunk kernel its Gram matrices) per slice. At NemoChonk's head_v 64 that doubles the key work
// and doubles the workgroups a decode or one-sequence prefill can spread over.
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstring>
#include "r3dh.h"
#include "r3dh_common.h"
#include "r3dh_gdn_args.h"
#include "r3dh_gdn_wmma.h"
#include "r3dh_fwht.h"

#define GKD   128               // head_k, compiled in
#define GVS    32               // state rows a workgroup
#define GCL    64               // gdp_chunk's block, in steps
#define GQR    32               // query rows a chunk can hold: 64 steps at householder >= 2
#define GKP   136               // pitch of the bf16 [.][128] LDS rows, in shorts (16-byte rows)
#define GATP   68               // pitch of the solve's f32 A rows, in floats
#define GWTP   72               // pitch of the bf16 [e][step] W' rows, in shorts
#define GMAXN   4               // householder steps a token, at most (ref's GDP_MAX_N)

namespace {

struct GdpArgs {
  const unsigned short *q, *k, *v, *a, *b;
  long qp, kp, vp, ap, bp, op;       // row pitches, in elements
  const float *alog, *dtb;
  float* state;
  long ss0, ss1;                     // slot and head strides of the state, in floats
  long slots;
  const int* sidx;
  long is0, is1, iw;                 // state_idx strides and width
  const int *cu, *acc, *init;
  unsigned short* o;
  int H, V, n, verify;
  int anchor;                        // state_form anchor: column 0 the anchor, column 3 the records
  float scale, eps, lower;
  int N;                             // sequences (gdp_chunk's prep kernel walks cu)
  const int* cidx;                   // fused conv: a sequence whose conv slot is negative is dead
};

__device__ __forceinline__ float bfv(unsigned short h) {
  return __builtin_bit_cast(float, (unsigned)h << 16);
}
// Round to nearest even, as libref's stores do (r4d_gdn_wmma.h's f2bf rounds half away; the
// outputs here are compared against libref's bytes, and the hi/lo split wants the nearer value).
__device__ __forceinline__ unsigned short bf_rne(float f) {
  unsigned u = __builtin_bit_cast(unsigned, f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (unsigned short)((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (unsigned short)(u >> 16);
}
// The same rounding without the NaN guard, for the state's hi/lo split (a NaN state is lost
// either way; the guard was a third of that split's instructions).
__device__ __forceinline__ unsigned short bf_rne_fast(float f) {
  const unsigned u = __builtin_bit_cast(unsigned, f);
  return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float softplus20(float x) {
  if (x > 20.0f) return x;
  return x > 0.0f ? x + log1pf(expf(-x)) : log1pf(expf(x));
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
// x / n for the householder counts 1..4 and x < 2^31, without the 64-bit division `long / int`
// compiles to (a hundred VALU instructions; every step's address needs one). 0xAAAAAAAB / 2^33
// is the exact reciprocal of 3 over 32-bit x.
__device__ __forceinline__ int divn(int x, int n) {
  return n == 3 ? (int)(__umulhi((unsigned)x, 0xAAAAAAABu) >> 1) : x >> (n >> 1);
}
__device__ __forceinline__ float wave_sum(float x) {
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) x += __shfl_xor(x, m, 32);
  return x;
}

// TP4 NemoChonk anchor replay. One block owns the
// whole [64,128] head so records can be replaced as soon as replay ends.
// Eight lanes own a state row, each holding four float4s.
struct GdpRow {
  float4 v[4];

  __device__ void load(const float* src, int part, bool warm) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      v[i] = warm ? ((const float4*)src)[part + 8 * i] : make_float4(0, 0, 0, 0);
  }
  __device__ void store(float* dst, int part) const {
#pragma unroll
    for (int i = 0; i < 4; ++i) ((float4*)dst)[part + 8 * i] = v[i];
  }
  __device__ void decay(float a) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i].x *= a; v[i].y *= a; v[i].z *= a; v[i].w *= a;
    }
  }
  template<bool Update>
  __device__ float dot(const float4* key, int part, float val = 0, float beta = 0) {
    float4 k[4];
    float x = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      k[i] = key[part + 8 * i];
      x = __builtin_fmaf(v[i].x, k[i].x, x);
      x = __builtin_fmaf(v[i].y, k[i].y, x);
      x = __builtin_fmaf(v[i].z, k[i].z, x);
      x = __builtin_fmaf(v[i].w, k[i].w, x);
    }
    // Match the two partial sums and the two shuffles of the 4-lane recurrence.
    x += __shfl_xor(x, 4, 32);
    x += __shfl_xor(x, 1, 32);
    x += __shfl_xor(x, 2, 32);
    if constexpr (Update) {
      const float u = beta * (val - x);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i].x = __builtin_fmaf(u, k[i].x, v[i].x);
        v[i].y = __builtin_fmaf(u, k[i].y, v[i].y);
        v[i].z = __builtin_fmaf(u, k[i].z, v[i].z);
        v[i].w = __builtin_fmaf(u, k[i].w, v[i].w);
      }
    }
    return x;
  }
};

__global__ __launch_bounds__(512) void r3d_gdp_anchor_kernel(GdpArgs g) {
  constexpr int V = 64, Steps = 3, Stride = GKD + V + 1, R = 1 + Steps * Stride;
  // A wave normalizes one vector. Stage up to four candidates
  // together so only the register recurrence is serialized.
  constexpr int Window = 4;
  struct Token {
    alignas(16) float kn[Steps + 1][GKD];
    float v[Steps][V], beta[Steps], decay;
  };
  __shared__ Token tile[Window];
  const int h = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
  const int e = tid >> 3, part = tid & 7, wave = tid >> 5, lane = tid & 31;
  const int begin = g.cu[s], end = g.cu[s + 1];
  if (end <= begin) return;
  const int accepted = g.acc ? g.acc[s] : 1;
  const int* idx = g.sidx + (long)s * g.is0;
  const long slot = idx[0], fac = idx[3 * g.is1];
  auto* out = g.o + h * V + e;
  if (slot < 0 || fac < 0 || (g.cidx && g.cidx[s] < 0)) {
    if (!part) for (int t = begin; t < end; ++t) out[t * g.op] = 0;
    return;
  }
  if (slot >= g.slots || fac >= g.slots) return;
  const bool warm = !g.init || g.init[s];
  float* base = g.state + h * g.ss1;
  float* row = base + e * GKD;
  float* records = base + fac * g.ss0;
  GdpRow state;
  constexpr int MaxRec = V * GKD / R;
  const int na = max(0, min(accepted, MaxRec));
  state.load(row + slot * g.ss0, part, warm);
  if (warm) {
    for (int b = 0; b < na; b += Window) {
      const int count = min(Window, na - b);
      for (int i = 0; i < count; ++i) {
        const float* rec = records + (b + i) * R;
        if (tid < Steps * GKD)
          tile[i].kn[tid / GKD][tid % GKD] = rec[1 + (tid / GKD) * Stride + tid % GKD];
        if (tid < Steps * V)
          tile[i].v[tid / V][tid % V] = rec[1 + (tid / V) * Stride + GKD + tid % V];
        if (tid < Steps) tile[i].beta[tid] = rec[(tid + 1) * Stride];
        if (!tid) tile[i].decay = rec[0];
      }
      __syncthreads();
      for (int i = 0; i < count; ++i) {
        const Token& a = tile[i];
        state.decay(expf(a.decay));
#pragma unroll
        for (int j = 0; j < Steps; ++j)
          state.dot<true>((const float4*)a.kn[j], part, a.v[j][e], a.beta[j]);
      }
      __syncthreads();
    }
  }
  state.store(row + slot * g.ss0, part);
  const float rate = -expf(g.alog[h]), bias = g.dtb[h];
  const int first = h * Steps;
  for (int b = begin; b < end; b += Window) {
    const int count = min(Window, end - b);
    const int token = wave / (Steps + 1), z = wave % (Steps + 1), t = b + token;
    if (token < count) {
      Token& a = tile[token];
      const auto* src = z == Steps ? g.q + t * g.qp + h * GKD
                                   : g.k + t * g.kp + (first + z) * GKD;
      const uint2 q = ((const uint2*)src)[lane];
      const float x = bfv(q.x), y = bfv(q.x >> 16), u = bfv(q.y), w = bfv(q.y >> 16);
      const float r = (z == Steps ? g.scale : 1.f) /
                      sqrtf(wave_sum(x * x + y * y + u * u + w * w) + g.eps);
      ((float4*)a.kn[z])[lane] = make_float4(x * r, y * r, u * r, w * r);
      if (z < Steps) {
        const auto* val = g.v + t * g.vp + (first + z) * V;
        a.v[z][lane] = bfv(val[lane]);
        a.v[z][lane + 32] = bfv(val[lane + 32]);
        if (!lane) a.beta[z] = sigmoidf_(bfv(g.b[t * g.bp + first + z]));
      } else if (!lane) {
        a.decay = fmaxf(rate * softplus20(bfv(g.a[t * g.ap + h]) + bias), g.lower);
      }
    }
    __syncthreads();
    for (int i = 0; i < count; ++i) {
      const Token& a = tile[i];
      const int col = b + i - begin;
      // All reads of the old records finished before this window; skip storing
      // records past capacity while still verifying every token in the window.
      if (col < MaxRec) {
        float* rec = records + col * R;
        if (!tid) rec[0] = a.decay;
        if (tid < Steps * GKD)
          rec[1 + (tid / GKD) * Stride + tid % GKD] = a.kn[tid / GKD][tid % GKD];
        if (tid < Steps * V)
          rec[1 + (tid / V) * Stride + GKD + tid % V] = a.v[tid / V][tid % V];
        if (tid < Steps) rec[(tid + 1) * Stride] = a.beta[tid];
      }
      state.decay(expf(a.decay));
#pragma unroll
      for (int j = 0; j < Steps; ++j)
        state.dot<true>((const float4*)a.kn[j], part, a.v[j][e], a.beta[j]);
      const float o = state.dot<false>((const float4*)a.kn[Steps], part);
      if (!part) out[(b + i) * g.op] = bf_rne(o);
    }
    if (b + Window < end) __syncthreads();
  }
}

// =============================================================================== gdp_update
//
// One workgroup a (32-row slice, head, sequence), four lanes a state row: lane `part` of row e
// holds the row's columns 4(part + 4m) .. +3, m = 0..7 (32 f32), for the sequence's whole run of
// tokens. Interleaving the float4 runs puts a row's four lanes on 64 consecutive bytes, so the
// state loads coalesce and the LDS key reads hit distinct banks. A row's dot product is the lane's
// 32-term sum and two xor shuffles. A token's n keys and its query are normalised once, a wave a
// vector (four columns a lane, one wave reduction), into LDS. One lane a row with all 128 columns
// in registers needed 256 VGPRs and spilled; this form keeps 32 and quadruples the lanes a decode
// step spreads over.
#define UROWL 4                 // lanes a state row
#define UTHR (GVS * UROWL)
__global__ __launch_bounds__(UTHR) void r3d_gdp_update_kernel(GdpArgs g) {
  __shared__ float kn[GMAXN + 1][GKD];          // the n keys, then the query (scaled)
  const int sl = blockIdx.x, h = blockIdx.y, s = blockIdx.z, tid = threadIdx.x;
  const int part = tid & (UROWL - 1), e = sl * GVS + (tid >> 2), w = tid >> 5, lane = tid & 31;
  const int b0 = g.cu[s], e0 = g.cu[s + 1];
  if (e0 <= b0) return;
  const int na = g.acc ? g.acc[s] : 1;
  /* The anchor form reads its committed state at column 0 whatever the window; its records go to
   * column 3's block (r3d_gdp_replay_kernel reads the previous step's). */
  const int rcol = g.verify && !g.anchor ? na - 1 : 0;
  if (rcol < 0 || rcol >= g.iw) return;
  const long read = g.sidx[(long)s * g.is0 + (long)rcol * g.is1];
  const long fac = g.anchor ? g.sidx[(long)s * g.is0 + 3L * g.is1] : -1;
  unsigned short* orow = g.o + (long)h * g.V + e;
  if (read < 0 || (g.anchor && fac < 0) || (g.cidx && g.cidx[s] < 0)) {
    if (part == 0)
      for (int t = b0; t < e0; ++t) orow[(long)t * g.op] = 0;
    return;
  }
  if (read >= g.slots || fac >= g.slots) return;
  const bool warm = !g.init || g.init[s] != 0;
  const int n = g.n;
  /* A record a token: [g | per step: k^ (GKD), v (V), beta] over the head's V * GKD floats. */
  const int R = 1 + n * (GKD + g.V + 1);
  float S[32];
  const float alog = g.alog[h], dtb = g.dtb[h];
  for (int t = b0; t < e0; ++t) {
    // The row's own scalars first, so their latency hides behind the normalisation.
    float vv[GMAXN], bl[GMAXN];
#pragma unroll
    for (int j = 0; j < GMAXN; ++j) {
      vv[j] = j < n ? bfv(g.v[(long)t * g.vp + (long)(h * n + j) * g.V + e]) : 0.f;
      bl[j] = j < n ? bfv(g.b[(long)t * g.bp + h * n + j]) : 0.f;
    }
    const float ax = bfv(g.a[(long)t * g.ap + h]);
    // The wave's (at most two) key or query vectors, issued before the state's first load: at a
    // decode step the state's address waits on the slot lookup, and these need only cu.
    uint2 kq[2];
#pragma unroll
    for (int zz = 0; zz < 2; ++zz) {
      const int z = w + zz * (UTHR / 32);
      kq[zz] = make_uint2(0u, 0u);
      if (z <= n) {
        const unsigned short* src = z < n ? g.k + (long)t * g.kp + (long)(h * n + z) * GKD
                                          : g.q + (long)t * g.qp + (long)h * GKD;
        kq[zz] = *(const uint2*)(src + lane * 4);
      }
    }
    if (t == b0) {
      const float* sp = g.state + read * g.ss0 + (long)h * g.ss1 + (long)e * GKD;
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        const float4 x = warm ? *(const float4*)(sp + 4 * (part + 4 * m)) : make_float4(0.f, 0.f, 0.f, 0.f);
        S[4 * m] = x.x; S[4 * m + 1] = x.y; S[4 * m + 2] = x.z; S[4 * m + 3] = x.w;
      }
    }
    // ---- the token's keys and query, normalised in f32, into LDS: vector z by wave z % 4
#pragma unroll
    for (int zz = 0; zz < 2; ++zz) {
      const int z = w + zz * (UTHR / 32);
      if (z > n) break;
      const uint2 wv = kq[zz];
      const float x0 = bfv(wv.x & 0xffffu), x1 = bfv(wv.x >> 16);
      const float x2 = bfv(wv.y & 0xffffu), x3 = bfv(wv.y >> 16);
      const float ss = wave_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
      const float r = (z < n ? 1.0f : g.scale) / sqrtf(ss + g.eps);
      *(float4*)&kn[z][lane * 4] = make_float4(x0 * r, x1 * r, x2 * r, x3 * r);
    }
    __syncthreads();
    // ---- decay once, then the steps in order
    const float gdec = fmaxf(-expf(alog) * softplus20(ax + dtb), g.lower);
    const float alpha = expf(gdec);
#pragma unroll
    for (int d = 0; d < 32; ++d) S[d] *= alpha;
    for (int j = 0; j < n; ++j) {
      float4 kk[8];
#pragma unroll
      for (int m = 0; m < 8; ++m) kk[m] = *(const float4*)&kn[j][4 * (part + 4 * m)];
      float p0 = 0.f, p1 = 0.f;
#pragma unroll
      for (int m = 0; m < 8; m += 2) {
        p0 = __builtin_fmaf(S[4 * m], kk[m].x, p0);
        p0 = __builtin_fmaf(S[4 * m + 1], kk[m].y, p0);
        p0 = __builtin_fmaf(S[4 * m + 2], kk[m].z, p0);
        p0 = __builtin_fmaf(S[4 * m + 3], kk[m].w, p0);
        p1 = __builtin_fmaf(S[4 * m + 4], kk[m + 1].x, p1);
        p1 = __builtin_fmaf(S[4 * m + 5], kk[m + 1].y, p1);
        p1 = __builtin_fmaf(S[4 * m + 6], kk[m + 1].z, p1);
        p1 = __builtin_fmaf(S[4 * m + 7], kk[m + 1].w, p1);
      }
      float pred = p0 + p1;
      pred += __shfl_xor(pred, 1, 32);
      pred += __shfl_xor(pred, 2, 32);
      const float u = sigmoidf_(bl[j]) * (vv[j] - pred);
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        S[4 * m]     = __builtin_fmaf(u, kk[m].x, S[4 * m]);
        S[4 * m + 1] = __builtin_fmaf(u, kk[m].y, S[4 * m + 1]);
        S[4 * m + 2] = __builtin_fmaf(u, kk[m].z, S[4 * m + 2]);
        S[4 * m + 3] = __builtin_fmaf(u, kk[m].w, S[4 * m + 3]);
      }
    }
    // ---- read once
    {
      float p0 = 0.f, p1 = 0.f;
#pragma unroll
      for (int m = 0; m < 8; m += 2) {
        const float4 q0 = *(const float4*)&kn[n][4 * (part + 4 * m)];
        const float4 q1 = *(const float4*)&kn[n][4 * (part + 4 * m + 4)];
        p0 = __builtin_fmaf(S[4 * m], q0.x, p0);
        p0 = __builtin_fmaf(S[4 * m + 1], q0.y, p0);
        p0 = __builtin_fmaf(S[4 * m + 2], q0.z, p0);
        p0 = __builtin_fmaf(S[4 * m + 3], q0.w, p0);
        p1 = __builtin_fmaf(S[4 * m + 4], q1.x, p1);
        p1 = __builtin_fmaf(S[4 * m + 5], q1.y, p1);
        p1 = __builtin_fmaf(S[4 * m + 6], q1.z, p1);
        p1 = __builtin_fmaf(S[4 * m + 7], q1.w, p1);
      }
      float o = p0 + p1;
      o += __shfl_xor(o, 1, 32);
      o += __shfl_xor(o, 2, 32);
      if (part == 0) orow[(long)t * g.op] = bf_rne(o);
    }
    // ---- anchor: this token's record, the replay's input on the next step (block-disjoint: the
    // shared fields from slice 0, each row's v from its own slice)
    if (g.anchor) {
      if ((long)(t - b0 + 1) * R <= (long)g.V * GKD) {
        float* rb = g.state + fac * g.ss0 + (long)h * g.ss1 + (long)(t - b0) * R;
        if (sl == 0 && tid == 0) rb[0] = gdec;
        for (int j = 0; j < n; ++j) {
          float* kb = rb + 1 + j * (GKD + g.V + 1);
          if (sl == 0)
            for (int d = tid; d < GKD; d += UTHR) kb[d] = kn[j][d];
          if (sl == 0 && tid == 0) kb[GKD + g.V] = sigmoidf_(bl[j]);
          if (part == 0) kb[GKD + e] = vv[j];
        }
      }
    }
    // ---- verify: every candidate's state to its own column; prefill: the last token's to col 0
    const int wcol = g.verify ? t - b0 : 0;
    if (!g.anchor && (g.verify || t + 1 == e0) && wcol < g.iw) {
      const long wr = g.sidx[(long)s * g.is0 + (long)wcol * g.is1];
      if (wr >= 0 && wr < g.slots) {
        float* sp = g.state + wr * g.ss0 + (long)h * g.ss1 + (long)e * GKD;
#pragma unroll
        for (int m = 0; m < 8; ++m)
          *(float4*)(sp + 4 * (part + 4 * m)) =
              make_float4(S[4 * m], S[4 * m + 1], S[4 * m + 2], S[4 * m + 3]);
      }
    }
    __syncthreads();                 // the next token's keys overwrite kn
  }
}

// =============================================================================== gdp_update, anchor
//
// The anchor form's replay (libref's anchor_head), one workgroup a (32-row slice, head, sequence) as
// the update kernel. The committed state is the anchor (state_idx column 0): replayed onto it are the
// previous step's first num_accepted records, each a token's whole update, and the result is written
// back to the anchor, so the token kernel starts from the state before this step's tokens. A cold
// slot starts from zero and replays nothing; its factor block is zero, so the write is zero too.
//
// Two launches, not one: a slice's replay reads every record of the block, and the token kernel
// writes this step's records into it, which another slice of the same launch could still be reading.
__global__ __launch_bounds__(UTHR) void r3d_gdp_replay_kernel(GdpArgs g) {
  __shared__ float kn[GMAXN][GKD];              // one replayed step's key, staged for the slice
  const int sl = blockIdx.x, h = blockIdx.y, s = blockIdx.z, tid = threadIdx.x;
  const int part = tid & (UROWL - 1), e = sl * GVS + (tid >> 2);
  const int b0 = g.cu[s], e0 = g.cu[s + 1];
  if (e0 <= b0) return;
  const long anc = g.sidx[(long)s * g.is0], fac = g.sidx[(long)s * g.is0 + 3L * g.is1];
  if (anc < 0 || anc >= g.slots || fac < 0 || fac >= g.slots) return;
  if (g.cidx && g.cidx[s] < 0) return;
  const bool warm = !g.init || g.init[s] != 0;
  const int n = g.n, R = 1 + n * (GKD + g.V + 1);
  const int max_rec = (int)((long)g.V * GKD / R);
  const int na = max(0, min(g.acc ? g.acc[s] : 1, max_rec));
  float* arow = g.state + anc * g.ss0 + (long)h * g.ss1 + (long)e * GKD;
  float S[32];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const float4 x = warm ? *(const float4*)(arow + 4 * (part + 4 * m)) : make_float4(0.f, 0.f, 0.f, 0.f);
    S[4 * m] = x.x; S[4 * m + 1] = x.y; S[4 * m + 2] = x.z; S[4 * m + 3] = x.w;
  }
  if (warm) {
    const float* fb = g.state + fac * g.ss0 + (long)h * g.ss1;
    for (int i = 0; i < na; ++i) {
      const float* rb = fb + (long)i * R;
      const float alpha = expf(rb[0]);
#pragma unroll
      for (int d = 0; d < 32; ++d) S[d] *= alpha;
      for (int j = 0; j < n; ++j) {
        const float* kb = rb + 1 + j * (GKD + g.V + 1);
        kn[j][tid] = kb[tid];                   // UTHR == GKD: one key element a thread
        __syncthreads();
        const float vj = kb[GKD + e], bt = kb[GKD + g.V];
        float4 kk[8];
#pragma unroll
        for (int m = 0; m < 8; ++m) kk[m] = *(const float4*)&kn[j][4 * (part + 4 * m)];
        float p0 = 0.f, p1 = 0.f;
#pragma unroll
        for (int m = 0; m < 8; m += 2) {
          p0 = __builtin_fmaf(S[4 * m], kk[m].x, p0);
          p0 = __builtin_fmaf(S[4 * m + 1], kk[m].y, p0);
          p0 = __builtin_fmaf(S[4 * m + 2], kk[m].z, p0);
          p0 = __builtin_fmaf(S[4 * m + 3], kk[m].w, p0);
          p1 = __builtin_fmaf(S[4 * m + 4], kk[m + 1].x, p1);
          p1 = __builtin_fmaf(S[4 * m + 5], kk[m + 1].y, p1);
          p1 = __builtin_fmaf(S[4 * m + 6], kk[m + 1].z, p1);
          p1 = __builtin_fmaf(S[4 * m + 7], kk[m + 1].w, p1);
        }
        float pred = p0 + p1;
        pred += __shfl_xor(pred, 1, 32);
        pred += __shfl_xor(pred, 2, 32);
        const float u = bt * (vj - pred);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
          S[4 * m]     = __builtin_fmaf(u, kk[m].x, S[4 * m]);
          S[4 * m + 1] = __builtin_fmaf(u, kk[m].y, S[4 * m + 1]);
          S[4 * m + 2] = __builtin_fmaf(u, kk[m].z, S[4 * m + 2]);
          S[4 * m + 3] = __builtin_fmaf(u, kk[m].w, S[4 * m + 3]);
        }
        __syncthreads();                        // the next key overwrites kn
      }
    }
  }
#pragma unroll
  for (int m = 0; m < 8; ++m)
    *(float4*)(arow + 4 * (part + 4 * m)) = make_float4(S[4 * m], S[4 * m + 1], S[4 * m + 2], S[4 * m + 3]);
}

// =============================================================================== gdp_chunk
//
// One workgroup (8 waves) a (32-row slice, head, sequence), walking the sequence's steps (n a
// token) in blocks of 64. Within a block entering with state H0, step i with raw key k_i, norm
// factor r_i (k^_i = r_i k_i), beta_i and decay prefix G_i (log decays of the block's steps up to
// and including i; only a token's first step carries one):
//
//   R    = K H0^T                       WMMA, K raw bf16, H0 as hi + lo        [64 x 32]
//   u_i  = beta_i (v_i - e^{G_i} r_i R_i)                                       right-hand side
//   A_ij = beta_i r_i r_j (k_i.k_j) e^{G_i - G_j}, i > j                        WMMA Gram, exact
//   (I + A) U = u                       blocked forward substitution, f32
//   O_q  = e^{G_q} r_q (q.H0) + sum_{j<=q} r_q r_j (q.k_j) e^{G_q - G_j} U_j   WMMA dots, f32 sum
//   H    = e^{G_last} H0 + sum_i (e^{G_last - G_i} r_i U_i) k_i^T              WMMA, U' as hi + lo
//
// (q's r_q includes `scale`.) Every exponent is <= 0: G is non-increasing in i, and steps past
// the sequence's end carry no decay, so G there is the block's last value. The state stays in
// f32 WMMA accumulators across blocks, held transposed (C[m = key dim][n = value row]) so its
// per-block hi/lo copy into LDS and its final store are contiguous 8-element runs per lane.
//
// The block's global reads (keys, queries, the R tile's values, the decay and beta logits) are
// issued one block ahead into registers and land in LDS at the next block's start, so their
// latency hides behind a whole block of work.
//
// The solve runs in 16-row blocks (see there); one wave substituting all 64 rows alone, one
// subtraction at a time, was 45% of the kernel.

struct ChunkSmem {
  unsigned short kr[GCL][GKP];                       // raw keys, zero past the sequence's end
  union {
    unsigned short qr[GQR][GKP];                     // raw queries (a token's last step only)
    float oacc[GQR][GVS];                            // then e^{G_q} r_q q.H0, the output's start
  } q;
  union {
    struct { unsigned short hi[GVS][GKP], lo[GVS][GKP]; } h0;   // the entering state
    float a[GCL][GATP];                                         // then A, row-major
    struct { unsigned short hi[GVS][GWTP], lo[GVS][GWTP]; } wt; // then U'^T for the state
  } x;
  float u[GCL][GVS];                                 // right-hand side, then U
  float pm[GQR][GCL];                                // the output's decayed q.k weights
  // The decay prefix G (scanned in f64, as libref accumulates it) as a float pair gh + gl, so
  // G_i - G_j = (gh_i - gh_j) + (gl_i - gl_j) keeps the difference's own precision even when G
  // itself is thousands of nats (a strongly decaying head), with no f64 in the pairwise exps.
  float gh[GCL], gl[GCL];
  float eg[GCL];                                     // e^{G_i}
  float wsc[GCL];                                    // e^{G_last - G_i} r_i
  float r[GCL], beta[GCL], rq[GQR];
  float egq[GQR];                                    // e^{G_q} r_q
  int qstep[GQR];                                    // the block step of query row q, or -1
  int qtok[GQR];                                     // and its token
};

__global__ __launch_bounds__(256) void r3d_gdp_chunk_kernel(GdpArgs g) {
  __shared__ __attribute__((aligned(16))) ChunkSmem sm;
  const int sl = blockIdx.x, h = blockIdx.y, s = blockIdx.z;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, lo = lane & 15, hi = lane >> 4;
  const int b0 = g.cu[s], e0 = g.cu[s + 1];
  if (e0 <= b0 || g.iw < 1) return;
  const int n = g.n;
  const long slot = g.sidx[(long)s * g.is0];
  if (slot < 0) {
    // No state: zero output for this slice's columns of every row, nothing written.
    for (int idx = tid; idx < (e0 - b0) * GVS; idx += 256)
      g.o[(long)(b0 + idx / GVS) * g.op + (long)h * g.V + sl * GVS + idx % GVS] = 0;
    return;
  }
  if (slot >= g.slots) return;
  const bool warm = !g.init || g.init[s] != 0;
  const long sbase = slot * g.ss0 + (long)h * g.ss1;

  // State tiles: wave w owns key dims [16w, 16w+16), both 16-row value tiles. Lane holds
  // C[m = 16w + 2r + hi][n = 16et + lo], r = 0..7: rows e = sl*32 + 16et + lo, dims 16w+2r+hi.
  v8f St[2];
#pragma unroll
  for (int et = 0; et < 2; ++et) {
    const int e = sl * GVS + et * 16 + lo, d0 = w * 16 + hi;
    if (warm) {
      const float* sp = g.state + sbase + (long)e * GKD + d0;
#pragma unroll
      for (int r = 0; r < 8; ++r) St[et][r] = sp[2 * r];
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) St[et][r] = 0.f;
    }
  }

  const int steps = (e0 - b0) * n;
  // The head's decay constants, loaded once: read in the block loop they put a global latency in
  // front of every block's barrier.
  const float neg_ea = -expf(g.alog[h]), dtb = g.dtb[h];
  // ---- the one-block-ahead global reads. Thread roles (fixed):
  //   keys     row tid >> 2, columns 32 (tid & 3) .. +31            pk[4]
  //   queries  query row tid >> 3, columns 16 (tid & 7) .. +15      pq[2]
  //   values   the R tile's: steps 16(w >> 1) + 8hi + r, row 16(w & 1) + lo   pv[8]
  //   logits   wave 0: decay logits a of steps 2 lane, +1; wave 1: beta logits b    pl[2]
  // Raw u16 values each in a 32-bit register, converted at use: packed two to a register, the
  // second (d16_hi) load must wait for the first, and each such wait exposed a full global
  // latency inside the fetch (2.5 us a block).
  uint4 pk[4], pq[2];
  unsigned pv[8], pl[2];
  const int krow = tid >> 2, kpart = tid & 3, qrow = tid >> 3, qpart = tid & 7;
  auto fetch = [&](int c0) {
    const int Lc = (int)(steps - c0 < GCL ? steps - c0 : GCL);
#pragma unroll
    for (int c = 0; c < 4; ++c) pk[c] = make_uint4(0u, 0u, 0u, 0u);
    if (krow < Lc) {
      const int st = c0 + krow, tq = divn(st, n);
      const unsigned short* kp = g.k + (long)(b0 + tq) * g.kp +
                                 (long)(h * n + (st - tq * n)) * GKD + kpart * 32;
#pragma unroll
      for (int c = 0; c < 4; ++c) pk[c] = *(const uint4*)(kp + 8 * c);
    }
    pq[0] = pq[1] = make_uint4(0u, 0u, 0u, 0u);
    {
      const int i = n - 1 - (c0 - divn(c0, n) * n) + qrow * n;
      if (i < Lc) {
        const unsigned short* qp = g.q + (long)(b0 + divn(c0 + i, n)) * g.qp + (long)h * GKD + qpart * 16;
        pq[0] = *(const uint4*)qp;
        pq[1] = *(const uint4*)(qp + 8);
      }
    }
    {
      // Eight consecutive steps: one division, then the token and step advance by counting.
      // gfx11: the lane's eight steps are 2 r + hi apart by two; n >= 2, so one wrap a step.
      const int i0 = (w >> 1) * 16 + hi, st0 = c0 + i0;
      int tq = divn(st0, n), j = st0 - tq * n;
      const unsigned short* vb = g.v + (long)h * n * g.V + sl * GVS + (w & 1) * 16 + lo;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        pv[r] = i0 + 2 * r < Lc ? __builtin_nontemporal_load(&vb[(long)(b0 + tq) * g.vp + j * g.V]) : 0u;
        j += 2;
        if (j >= n) { j -= n; ++tq; }
      }
    }
    if (w < 2) {
#pragma unroll
      for (int z = 0; z < 2; ++z) {
        const int i = 2 * lane + z;
        pl[z] = 0u;
        if (i < Lc) {
          const int st = c0 + i, tq = divn(st, n);
          const int t = b0 + tq, j = st - tq * n;
          if (w == 1) pl[z] = g.b[(long)t * g.bp + h * n + j];
          else if (j == 0) pl[z] = g.a[(long)t * g.ap + h];
        }
      }
    }
  };
  fetch(0);

  for (int c0 = 0; c0 < steps; c0 += GCL) {
    const int Lc = (int)(steps - c0 < GCL ? steps - c0 : GCL);
    // ======================================================= P0: stage the block
    // (a) the entering state as a bf16 pair
#pragma unroll
    for (int et = 0; et < 2; ++et) {
      const int er = et * 16 + lo, d0 = w * 16 + hi;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const float x = St[et][r];
        const unsigned short hv = bf_rne_fast(x);
        sm.x.h0.hi[er][d0 + 2 * r] = hv;
        sm.x.h0.lo[er][d0 + 2 * r] = bf_rne_fast(x - bfv(hv));
      }
    }
    // (b) the keys and their norm factors
    {
      float ss = 0.f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const unsigned wv[4] = { pk[c].x, pk[c].y, pk[c].z, pk[c].w };
#pragma unroll
        for (int z = 0; z < 4; ++z) {
          const float x0 = bfv(wv[z] & 0xffffu), x1 = bfv(wv[z] >> 16);
          ss += x0 * x0 + x1 * x1;
        }
        *(uint4*)&sm.kr[krow][kpart * 32 + 8 * c] = pk[c];
      }
      ss += __shfl_xor(ss, 1, 32);
      ss += __shfl_xor(ss, 2, 32);
      if (kpart == 0) sm.r[krow] = krow < Lc ? 1.0f / sqrtf(ss + g.eps) : 0.f;
    }
    // (c) the queries
    {
      const int i = n - 1 - (c0 - divn(c0, n) * n) + qrow * n;
      const bool ok = i < Lc;
      float ss = 0.f;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const unsigned wv[4] = { pq[c].x, pq[c].y, pq[c].z, pq[c].w };
#pragma unroll
        for (int z = 0; z < 4; ++z) {
          const float x0 = bfv(wv[z] & 0xffffu), x1 = bfv(wv[z] >> 16);
          ss += x0 * x0 + x1 * x1;
        }
        *(uint4*)&sm.q.qr[qrow][qpart * 16 + 8 * c] = pq[c];
      }
      ss += __shfl_xor(ss, 1, 32);
      ss += __shfl_xor(ss, 2, 32);
      ss += __shfl_xor(ss, 4, 32);
      if (qpart == 0) {
        sm.rq[qrow] = ok ? g.scale / sqrtf(ss + g.eps) : 0.f;
        sm.qstep[qrow] = ok ? i : -1;
        sm.qtok[qrow] = ok ? b0 + divn(c0 + i, n) : 0;
      }
    }
    // (d) wave 0: the decay prefix, two steps a lane, scanned in f64; (e) wave 1: the betas
    if (w == 0) {
      float gs[2];
#pragma unroll
      for (int z = 0; z < 2; ++z) {
        const int i = 2 * lane + z;
        const int st = c0 + i;
        gs[z] = (i < Lc && st - divn(st, n) * n == 0)
                    ? fmaxf(neg_ea * softplus20(bfv((unsigned short)pl[z]) + dtb), g.lower) : 0.f;
      }
      const double l0 = (double)gs[0], l1 = l0 + (double)gs[1];
      double inc = l1;
#pragma unroll
      for (int m = 1; m < 32; m <<= 1) {
        const double y = __shfl_up(inc, m, 32);
        if (lane >= m) inc += y;
      }
      const double ex = inc - l1;
      const double G0 = ex + l0, G1 = ex + l1;
      const float h0f = (float)G0, h1f = (float)G1;
      sm.gh[2 * lane] = h0f;
      sm.gh[2 * lane + 1] = h1f;
      sm.gl[2 * lane] = (float)(G0 - (double)h0f);
      sm.gl[2 * lane + 1] = (float)(G1 - (double)h1f);
      sm.eg[2 * lane] = expf(h0f);
      sm.eg[2 * lane + 1] = expf(h1f);
    } else if (w == 1) {
#pragma unroll
      for (int z = 0; z < 2; ++z) {
        const int i = 2 * lane + z;
        sm.beta[i] = i < Lc ? sigmoidf_(bfv((unsigned short)pl[z])) : 0.f;
      }
    }
    unsigned vcur[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) vcur[r] = pv[r];
    lds_barrier();
    // The next block's reads, in flight through this one's work.
    if (c0 + GCL < steps) fetch(c0 + GCL);
    // Per-step factors that need G_last or r (both written above): read after barrier (2) below.
    if (w == 7) {
      const float lh = sm.gh[GCL - 1], ll = sm.gl[GCL - 1];
#pragma unroll
      for (int z = 0; z < 2; ++z) {
        const int i = 2 * lane + z;
        sm.wsc[i] = expf((lh - sm.gh[i]) + (ll - sm.gl[i])) * sm.r[i];
      }
    } else if (w == 6) {
      const int sq = sm.qstep[lane];
      sm.egq[lane] = sq >= 0 ? expf(sm.gh[sq] + sm.gl[sq]) * sm.rq[lane] : 0.f;
    }

    // ======================================================= P1: the block's matrix-core work
    // R tile (wave w: steps 16(w>>1).., rows 16(w&1)..) with the right-hand side in its epilogue.
    {
      const int mt = w >> 1, nt = w & 1;
      v8f acc = {};
#pragma unroll
      for (int ks = 0; ks < GKD / 16; ++ks) {
        const v16bf a = frag(&sm.kr[0][0], GKP, mt * 16, ks * 16, lane);
        acc = mma(a, frag(&sm.x.h0.hi[0][0], GKP, nt * 16, ks * 16, lane), acc);
        acc = mma(a, frag(&sm.x.h0.lo[0][0], GKP, nt * 16, ks * 16, lane), acc);
      }
      const int el = nt * 16 + lo;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int i = mt * 16 + 2 * r + hi;
        sm.u[i][el] = sm.beta[i] * (bfv((unsigned short)vcur[r]) - sm.eg[i] * (sm.r[i] * acc[r]));
      }
    }
    // q.H0 tiles (waves 0-3), held in registers until the queries' LDS is free.
    v8f qh = {};
    if (w < 4) {
      const int mq = w >> 1, nt = w & 1;
#pragma unroll
      for (int ks = 0; ks < GKD / 16; ++ks) {
        const v16bf a = frag(&sm.q.qr[0][0], GKP, mq * 16, ks * 16, lane);
        qh = mma(a, frag(&sm.x.h0.hi[0][0], GKP, nt * 16, ks * 16, lane), qh);
        qh = mma(a, frag(&sm.x.h0.lo[0][0], GKP, nt * 16, ks * 16, lane), qh);
      }
    }
    // The Gram tiles: ten lower tiles of k.k (A), then eight of q.k (the output's weights).
    v8f gt[3];
#pragma unroll
    for (int z = 0; z < 3; ++z) {
      const int ti = w + 8 * z;
      gt[z] = (v8f){};
      if (ti >= 18) continue;
      int amt, ant;
      const unsigned short* asrc;
      if (ti < 10) {
        // (0,0) (1,0) (1,1) (2,0) (2,1) (2,2) (3,0) (3,1) (3,2) (3,3)
        amt = ti < 1 ? 0 : ti < 3 ? 1 : ti < 6 ? 2 : 3;
        ant = ti - (amt * (amt + 1)) / 2;
        asrc = &sm.kr[0][0];
      } else {
        amt = (ti - 10) >> 2;
        ant = (ti - 10) & 3;
        asrc = &sm.q.qr[0][0];
      }
#pragma unroll
      for (int ks = 0; ks < GKD / 16; ++ks)
        gt[z] = mma(frag(asrc, GKP, amt * 16, ks * 16, lane),
                    frag(&sm.kr[0][0], GKP, ant * 16, ks * 16, lane), gt[z]);
    }
    lds_barrier();                                            // H0 and the queries are dead

    // ======================================================= P2: A, the output weights, q.H0
#pragma unroll
    for (int z = 0; z < 3; ++z) {
      const int ti = w + 8 * z;
      if (ti >= 18) continue;
      if (ti < 10) {
        const int amt = ti < 1 ? 0 : ti < 3 ? 1 : ti < 6 ? 2 : 3;
        const int ant = ti - (amt * (amt + 1)) / 2;
        const int j = ant * 16 + lo;
        const float ghj = sm.gh[j], glj = sm.gl[j], rj = sm.r[j];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int i = amt * 16 + 2 * r + hi;
          if (i > j)
            sm.x.a[i][j] = sm.beta[i] * (sm.r[i] * rj * gt[z][r]) *
                           expf((sm.gh[i] - ghj) + (sm.gl[i] - glj));
        }
      } else {
        const int mq = (ti - 10) >> 2, ant = (ti - 10) & 3;
        const int j = ant * 16 + lo;
        const float ghj = sm.gh[j], glj = sm.gl[j], rj = sm.r[j];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int qi = mq * 16 + 2 * r + hi;
          const int sq = sm.qstep[qi];
          float pv2 = 0.f;
          if (sq >= 0 && j <= sq)
            pv2 = sm.rq[qi] * rj * gt[z][r] * expf((sm.gh[sq] - ghj) + (sm.gl[sq] - glj));
          sm.pm[qi][j] = pv2;
        }
      }
    }
    if (w < 4) {
      const int mq = w >> 1, nt = w & 1, el = nt * 16 + lo;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int qi = mq * 16 + 2 * r + hi;
        sm.q.oacc[qi][el] = sm.egq[qi] * qh[r];
      }
    }
    lds_barrier();
    // ---- the solve, (I + A) U = u, in 16-row blocks. Every wave substitutes the diagonal block
    // itself (the same arithmetic, so the same values) and keeps it in registers, then subtracts
    // it from its own share of the later rows: one barrier a block. A row's sum over earlier rows
    // runs in four partial sums, so the substitution's dependency chain is a quarter of libref's
    // one-at-a-time order (equal to it up to summation order, as gdp_chunk's contract allows).
#pragma unroll
    for (int bb = 0; bb < GCL / 16; ++bb) {
      float Rb[16];
#pragma unroll
      for (int r = 0; r < 16; ++r) Rb[r] = sm.u[16 * bb + r][lane];
#pragma unroll
      for (int rr = 1; rr < 16; ++rr) {
        float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
        for (int q4 = 0; q4 * 4 < rr; ++q4) {
          const float4 a = *(const float4*)&sm.x.a[16 * bb + rr][16 * bb + 4 * q4];
          if (4 * q4 + 0 < rr) p0 = __builtin_fmaf(a.x, Rb[4 * q4 + 0], p0);
          if (4 * q4 + 1 < rr) p1 = __builtin_fmaf(a.y, Rb[4 * q4 + 1], p1);
          if (4 * q4 + 2 < rr) p2 = __builtin_fmaf(a.z, Rb[4 * q4 + 2], p2);
          if (4 * q4 + 3 < rr) p3 = __builtin_fmaf(a.w, Rb[4 * q4 + 3], p3);
        }
        Rb[rr] = Rb[rr] - ((p0 + p1) + (p2 + p3));
      }
      if (bb < GCL / 16 - 1) {
        for (int i = 16 * (bb + 1) + w; i < GCL; i += 8) {
          float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
          for (int q4 = 0; q4 < 4; ++q4) {
            const float4 a = *(const float4*)&sm.x.a[i][16 * bb + 4 * q4];
            p0 = __builtin_fmaf(a.x, Rb[4 * q4], p0);
            p1 = __builtin_fmaf(a.y, Rb[4 * q4 + 1], p1);
            p2 = __builtin_fmaf(a.z, Rb[4 * q4 + 2], p2);
            p3 = __builtin_fmaf(a.w, Rb[4 * q4 + 3], p3);
          }
          sm.u[i][lane] = sm.u[i][lane] - ((p0 + p1) + (p2 + p3));
        }
      }
      lds_barrier();
      // Only now, once every wave has read the block's right-hand side: its finished rows.
      if (w == 0) {
#pragma unroll
        for (int r = 0; r < 16; ++r) sm.u[16 * bb + r][lane] = Rb[r];
      }
    }
    lds_barrier();

    // ======================================================= P3: outputs, and U' for the state
    {
      // Thread (wave w, lane e): query rows 4w .. 4w+3.
      float oa[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) oa[c] = sm.q.oacc[4 * w + c][lane];
#pragma unroll 4
      for (int j = 0; j < GCL; j += 4) {
        const float u0 = sm.u[j][lane], u1 = sm.u[j + 1][lane];
        const float u2 = sm.u[j + 2][lane], u3 = sm.u[j + 3][lane];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float4 p = *(const float4*)&sm.pm[4 * w + c][j];
          oa[c] = oa[c] + p.x * u0;
          oa[c] = oa[c] + p.y * u1;
          oa[c] = oa[c] + p.z * u2;
          oa[c] = oa[c] + p.w * u3;
        }
      }
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int qi = 4 * w + c, sq = sm.qstep[qi];
        if (sq >= 0) {
          const int t = sm.qtok[qi];
          g.o[(long)t * g.op + (long)h * g.V + sl * GVS + lane] = bf_rne(oa[c]);
        }
      }
    }
    {
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const int i = w + 8 * c, e = lane;
        const float wv = sm.wsc[i] * sm.u[i][e];
        const unsigned short wh = bf_rne_fast(wv);
        sm.x.wt.hi[e][i] = wh;
        sm.x.wt.lo[e][i] = bf_rne_fast(wv - bfv(wh));
      }
    }
    lds_barrier();

    // ======================================================= P4: the state
    {
      const float el = sm.eg[GCL - 1];
#pragma unroll
      for (int et = 0; et < 2; ++et)
#pragma unroll
        for (int r = 0; r < 8; ++r) St[et][r] *= el;
#pragma unroll
      for (int ks = 0; ks < GCL / 16; ++ks) {
        const v16bf a = fragT(&sm.kr[0][0], GKP, w * 16, ks * 16, lane);   // K^T: m = key dim
#pragma unroll
        for (int et = 0; et < 2; ++et) {
          St[et] = mma(a, frag(&sm.x.wt.hi[0][0], GWTP, et * 16, ks * 16, lane), St[et]);
          St[et] = mma(a, frag(&sm.x.wt.lo[0][0], GWTP, et * 16, ks * 16, lane), St[et]);
        }
      }
    }
    lds_barrier();                                            // kr and wt are restaged next block
  }

  // The final state, to the slot it was read from.
#pragma unroll
  for (int et = 0; et < 2; ++et) {
    const int e = sl * GVS + et * 16 + lo, d0 = w * 16 + hi;
    float* sp = g.state + sbase + (long)e * GKD + d0;
#pragma unroll
    for (int r = 0; r < 8; ++r) sp[2 * r] = St[et][r];
  }
}

// =============================================================================== gdp_chunk, split
//
// The same algebra as r3d_gdp_chunk_kernel, with everything that does not touch the state moved
// into a parallel preamble (as gdn_kkt_solve does for the gated delta net). Within a block, with
// T = (I + A)^-1 and x_i = v_i - e^{G_i} r_i R_i (R = K H0^T, the only state-dependent input):
//
//   U  = T diag(beta) x
//   U' = diag(wsc) U          = Tw x,   Tw = diag(wsc) T diag(beta)        [64 x 64], lower
//   O  = egq (q.H0) + Pm U    = egq (q.H0) + Pt x,   Pt = Pm T diag(beta)  [32 x 64]
//
// r3d_gdp_prep_kernel, one workgroup a (block, head), every block at once: the norms, the decay
// prefix, both Gram products (WMMA, exact), T by a blocked inverse in f32 (the four 16 x 16
// diagonal blocks by substitution, then the off-diagonal blocks a band at a time), Pt = Pm T in
// f32, and into scratch Tw and Pt as bf16 pairs (hi = bf16(x), lo = bf16(x - hi)) with e^{G_i}
// r_i, e^{G_last} and egq beside them. Rows are indexed by absolute step (Tw, the step factors)
// or by the query's token (Pt, egq), so a block's rows are contiguous and a launch's are disjoint.
//
// r3d_gdp_scan_kernel, one workgroup a (32-row slice, head, sequence), the blocks in order: R and
// q.H0 on WMMA with x in R's epilogue, then Tw x and Pt x on WMMA (both sides as bf16 pairs, three
// products: hi.hi + hi.lo + lo.hi, about 2^-16 of each term), then the state update. Five
// barriers a block, no exponentials and no substitution.

struct GdpScr {
  unsigned short* tw;                // [H][S][128]  Tw rows: 64 hi, then 64 lo; by absolute step
  unsigned short* pt;                // [H][T][128]  Pt rows, by the query's token
  float2* fac;                       // [H][S]       { e^{G_i} r_i, e^{G_last} of i's block }
  float* eq;                         // [H][T]       e^{G_q} r_q
  long S, T;                         // steps (T * householder) and tokens
};

// A float row as a bf16 pair, eight at a time: hi to `h`, lo to `l` (16-byte stores).
__device__ __forceinline__ void split8(const float* v, unsigned short* h, unsigned short* l) {
  unsigned short hv[8], lv[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    hv[r] = bf_rne_fast(v[r]);
    lv[r] = bf_rne_fast(v[r] - bfv(hv[r]));
  }
  *(uint4*)h = make_uint4(hv[0] | (unsigned)hv[1] << 16, hv[2] | (unsigned)hv[3] << 16,
                          hv[4] | (unsigned)hv[5] << 16, hv[6] | (unsigned)hv[7] << 16);
  *(uint4*)l = make_uint4(lv[0] | (unsigned)lv[1] << 16, lv[2] | (unsigned)lv[3] << 16,
                          lv[4] | (unsigned)lv[5] << 16, lv[6] | (unsigned)lv[7] << 16);
}

// The same into every second short (an accumulator column's eight rows 2 r + hi on gfx11).
__device__ __forceinline__ void split8s(const float* v, unsigned short* h, unsigned short* l) {
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const unsigned short hv = bf_rne_fast(v[r]);
    h[2 * r] = hv;
    l[2 * r] = bf_rne_fast(v[r] - bfv(hv));
  }
}

// 29.5 KB, four workgroups a WGP: the raw rows die with the Gram products, and T, A and the
// inverse's band temporaries reuse their bytes, then T and Pm as bf16 pairs. A and T keep only
// their lower 16 x 16 block triangle (ten blocks): row i is 16 (i / 16 + 1) floats long.
#define GLT 2560
__device__ __forceinline__ int LT(int i, int j) {
  const int b = i >> 4;
  return 16 * (b + 1) * (8 * b + (i & 15)) + j;
}
struct PrepSmem {
  union {
    struct {
      unsigned short kr[GCL][GKP];   // raw keys, zero past the sequence's end
      unsigned short qr[GQR][GKP];   // raw queries
    } in;
    struct {
      float t[GLT];                  // T = (I + A)^-1, lower block triangle (LT)
      float a[GLT];                  // A, the same (the diagonal blocks' upper halves stale)
      float y[3][16][16];            // the inverse's band products
    } out;
    struct {
      unsigned short th[GCL][GWTP], tl[GCL][GWTP];   // T as a bf16 pair, [k][j]
      unsigned short ph[GQR][GWTP], pl[GQR][GWTP];   // Pm as a bf16 pair, [q][k]
    } pr;
  } u;
  float gh[GCL], gl[GCL], eg[GCL], wsc[GCL], r[GCL], beta[GCL];
  float rq[GQR];
  int qstep[GQR], qtok[GQR];
};

__global__ __launch_bounds__(256) void r3d_gdp_prep_kernel(GdpArgs g, GdpScr sc) {
  __shared__ __attribute__((aligned(16))) PrepSmem sm;
  const int h = blockIdx.y, xb = blockIdx.x;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, lo = lane & 15, hi = lane >> 4;
  const int n = g.n;
  // ---- this workgroup's (sequence, block): blocks are numbered sequence by sequence; every wave
  // walks cu itself (32 sequences a pass), so no LDS and no barrier.
  int s = -1, kb = 0;
  {
    int base = 0;
    for (int s0 = 0; s0 < g.N; s0 += 32) {
      const int si = s0 + lane;
      int nb = 0;
      if (si < g.N) {
        const int len = g.cu[si + 1] - g.cu[si];
        nb = len > 0 ? (len * n + GCL - 1) / GCL : 0;
      }
      int inc = nb;
#pragma unroll
      for (int m = 1; m < 32; m <<= 1) {
        const int y = __shfl_up(inc, m, 32);
        if (lane >= m) inc += y;
      }
      const int tot = __shfl(inc, 31, 32);
      if (xb < base + tot) {
        const unsigned long long bal = __ballot(base + inc > xb);
        const int l = __ffsll((long long)bal) - 1;
        const int il = __shfl(inc, l, 32), nl = __shfl(nb, l, 32);
        s = s0 + l;
        kb = xb - (base + il - nl);
        break;
      }
      base += tot;
    }
  }
  if (s < 0) return;
  const int b0 = g.cu[s], e0 = g.cu[s + 1];
  const int steps = (e0 - b0) * n, c0 = kb * GCL;
  const int Lc = steps - c0 < GCL ? steps - c0 : GCL;
  const float neg_ea = -expf(g.alog[h]), dtb = g.dtb[h];

  // ---- every global read first (keys, queries, the decay and beta logits), so their latencies
  // overlap; then the norms, the decay prefix and the betas.
  const int krow = tid >> 2, kpart = tid & 3, qrow = tid >> 3, qpart = tid & 7;
  const int qi_ = n - 1 - (c0 - divn(c0, n) * n) + qrow * n;
  uint4 pk[4], pq[2] = { make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u) };
  unsigned pl[2] = { 0u, 0u };
#pragma unroll
  for (int c = 0; c < 4; ++c) pk[c] = make_uint4(0u, 0u, 0u, 0u);
  if (krow < Lc) {
    const int st = c0 + krow, tq = divn(st, n);
    const unsigned short* kp = g.k + (long)(b0 + tq) * g.kp + (long)(h * n + (st - tq * n)) * GKD + kpart * 32;
#pragma unroll
    for (int c = 0; c < 4; ++c) pk[c] = *(const uint4*)(kp + 8 * c);
  }
  if (qi_ < Lc) {
    const unsigned short* qp = g.q + (long)(b0 + divn(c0 + qi_, n)) * g.qp + (long)h * GKD + qpart * 16;
    pq[0] = *(const uint4*)qp;
    pq[1] = *(const uint4*)(qp + 8);
  }
  if (w < 2) {
#pragma unroll
    for (int z = 0; z < 2; ++z) {
      const int i = 2 * lane + z;
      if (i < Lc) {
        const int st = c0 + i, tq = divn(st, n), j = st - tq * n;
        if (w == 1) pl[z] = g.b[(long)(b0 + tq) * g.bp + h * n + j];
        else if (j == 0) pl[z] = g.a[(long)(b0 + tq) * g.ap + h];
      }
    }
  }
  {
    float ss = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const unsigned wv[4] = { pk[c].x, pk[c].y, pk[c].z, pk[c].w };
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        const float x0 = bfv(wv[z] & 0xffffu), x1 = bfv(wv[z] >> 16);
        ss += x0 * x0 + x1 * x1;
      }
      *(uint4*)&sm.u.in.kr[krow][kpart * 32 + 8 * c] = pk[c];
    }
    ss += __shfl_xor(ss, 1, 32);
    ss += __shfl_xor(ss, 2, 32);
    if (kpart == 0) sm.r[krow] = krow < Lc ? 1.0f / sqrtf(ss + g.eps) : 0.f;
  }
  {
    const int i = qi_;
    const bool ok = i < Lc;
    float ss = 0.f;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const unsigned wv[4] = { pq[c].x, pq[c].y, pq[c].z, pq[c].w };
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        const float x0 = bfv(wv[z] & 0xffffu), x1 = bfv(wv[z] >> 16);
        ss += x0 * x0 + x1 * x1;
      }
      *(uint4*)&sm.u.in.qr[qrow][qpart * 16 + 8 * c] = pq[c];
    }
    ss += __shfl_xor(ss, 1, 32);
    ss += __shfl_xor(ss, 2, 32);
    ss += __shfl_xor(ss, 4, 32);
    if (qpart == 0) {
      sm.rq[qrow] = ok ? g.scale / sqrtf(ss + g.eps) : 0.f;
      sm.qstep[qrow] = ok ? i : -1;
      sm.qtok[qrow] = ok ? b0 + divn(c0 + i, n) : 0;
    }
  }
  if (w == 0) {
    float gs[2];
#pragma unroll
    for (int z = 0; z < 2; ++z) {
      const int i = 2 * lane + z, st = c0 + i;
      gs[z] = (i < Lc && st - divn(st, n) * n == 0) ? fmaxf(neg_ea * softplus20(bfv((unsigned short)pl[z]) + dtb), g.lower) : 0.f;
    }
    const double l0 = (double)gs[0], l1 = l0 + (double)gs[1];
    double inc = l1;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
      const double y = __shfl_up(inc, m, 32);
      if (lane >= m) inc += y;
    }
    const double ex = inc - l1;
    const double G0 = ex + l0, G1 = ex + l1;
    const float h0f = (float)G0, h1f = (float)G1;
    sm.gh[2 * lane] = h0f;
    sm.gh[2 * lane + 1] = h1f;
    sm.gl[2 * lane] = (float)(G0 - (double)h0f);
    sm.gl[2 * lane + 1] = (float)(G1 - (double)h1f);
    sm.eg[2 * lane] = expf(h0f);
    sm.eg[2 * lane + 1] = expf(h1f);
  } else if (w == 1) {
#pragma unroll
    for (int z = 0; z < 2; ++z) {
      const int i = 2 * lane + z;
      sm.beta[i] = i < Lc ? sigmoidf_(bfv((unsigned short)pl[z])) : 0.f;
    }
  }
  lds_barrier();

  // ---- the Gram tiles: ten lower tiles of k.k, eight of q.k (exact bf16 products)
  if (w == 7) {
    const float lh = sm.gh[GCL - 1], ll = sm.gl[GCL - 1];
#pragma unroll
    for (int z = 0; z < 2; ++z) {
      const int i = 2 * lane + z;
      sm.wsc[i] = expf((lh - sm.gh[i]) + (ll - sm.gl[i])) * sm.r[i];
    }
  }
  v8f gt[3];
#pragma unroll
  for (int z = 0; z < 3; ++z) {
    const int ti = w + 8 * z;
    gt[z] = (v8f){};
    if (ti >= 18) continue;
    int amt, ant;
    const unsigned short* asrc;
    if (ti < 10) {
      amt = ti < 1 ? 0 : ti < 3 ? 1 : ti < 6 ? 2 : 3;
      ant = ti - (amt * (amt + 1)) / 2;
      asrc = &sm.u.in.kr[0][0];
    } else {
      amt = (ti - 10) >> 2;
      ant = (ti - 10) & 3;
      asrc = &sm.u.in.qr[0][0];
    }
#pragma unroll
    for (int ks = 0; ks < GKD / 16; ++ks)
      gt[z] = mma(frag(asrc, GKP, amt * 16, ks * 16, lane),
                  frag(&sm.u.in.kr[0][0], GKP, ant * 16, ks * 16, lane), gt[z]);
  }
  lds_barrier();                                              // the raw rows are dead

  // ---- A into LDS; the output weights Pm stay in registers until T is done
#pragma unroll
  for (int z = 0; z < 3; ++z) {
    const int ti = w + 8 * z;
    if (ti >= 18) continue;
    if (ti < 10) {
      const int amt = ti < 1 ? 0 : ti < 3 ? 1 : ti < 6 ? 2 : 3;
      const int ant = ti - (amt * (amt + 1)) / 2;
      const int j = ant * 16 + lo;
      const float ghj = sm.gh[j], glj = sm.gl[j], rj = sm.r[j];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int i = amt * 16 + 2 * r + hi;
        if (i > j)
          sm.u.out.a[LT(i, j)] = sm.beta[i] * (sm.r[i] * rj * gt[z][r]) * expf((sm.gh[i] - ghj) + (sm.gl[i] - glj));
      }
    } else {
      const int mq = (ti - 10) >> 2, ant = (ti - 10) & 3;
      const int j = ant * 16 + lo;
      const float ghj = sm.gh[j], glj = sm.gl[j], rj = sm.r[j];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int qi = mq * 16 + 2 * r + hi;
        const int sq = sm.qstep[qi];
        float pv2 = 0.f;
        if (sq >= 0 && j <= sq)
          pv2 = sm.rq[qi] * rj * gt[z][r] * expf((sm.gh[sq] - ghj) + (sm.gl[sq] - glj));
        gt[z][r] = pv2;
      }
    }
  }
  lds_barrier();

  // ---- T = (I + A)^-1. (1) the diagonal blocks D_b by substitution against I, one lane a column
  // (waves 0-1). (2) the off-diagonal blocks (below).
  if (tid < GCL) {
    const int bb = tid >> 4, cl = tid & 15;
    float Rb[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) Rb[r] = r == cl ? 1.f : 0.f;
#pragma unroll
    for (int rr = 1; rr < 16; ++rr) {
      float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
      for (int q4 = 0; q4 * 4 < rr; ++q4) {
        const float4 a = *(const float4*)&sm.u.out.a[LT(16 * bb + rr, 16 * bb + 4 * q4)];
        if (4 * q4 + 0 < rr) p0 = __builtin_fmaf(a.x, Rb[4 * q4 + 0], p0);
        if (4 * q4 + 1 < rr) p1 = __builtin_fmaf(a.y, Rb[4 * q4 + 1], p1);
        if (4 * q4 + 2 < rr) p2 = __builtin_fmaf(a.z, Rb[4 * q4 + 2], p2);
        if (4 * q4 + 3 < rr) p3 = __builtin_fmaf(a.w, Rb[4 * q4 + 3], p3);
      }
      Rb[rr] = Rb[rr] - ((p0 + p1) + (p2 + p3));
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) sm.u.out.t[LT(16 * bb + r, 16 * bb + cl)] = Rb[r];
  }
  lds_barrier();
  // The off-diagonal blocks, column block j by wave j alone (j = 0, 1, 2), down its column:
  // T_ij = -D_i Y, Y = sum_{k=j}^{i-1} A_ik T_kj. A wave's own LDS reads and writes stay in
  // order, so no workgroup barrier until the end. Lane: column c = lane % 16, rows r0 .. r0 + 7.
  if (w < 3) {
    const int bj = w, c = lane & 15, r0 = (lane >> 4) * 8;
    float* yw = &sm.u.out.y[w][0][0];
    for (int bi = bj + 1; bi < 4; ++bi) {
      float y[8];
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) y[rr] = 0.f;
      for (int k = 16 * bj; k < 16 * bi; k += 4) {
        const float t0 = sm.u.out.t[LT(k, 16 * bj + c)], t1 = sm.u.out.t[LT(k + 1, 16 * bj + c)];
        const float t2 = sm.u.out.t[LT(k + 2, 16 * bj + c)], t3 = sm.u.out.t[LT(k + 3, 16 * bj + c)];
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
          const float4 av = *(const float4*)&sm.u.out.a[LT(16 * bi + r0 + rr, k)];
          y[rr] = __builtin_fmaf(av.x, t0, y[rr]);
          y[rr] = __builtin_fmaf(av.y, t1, y[rr]);
          y[rr] = __builtin_fmaf(av.z, t2, y[rr]);
          y[rr] = __builtin_fmaf(av.w, t3, y[rr]);
        }
      }
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) yw[(r0 + rr) * 16 + c] = y[rr];
      __builtin_amdgcn_wave_barrier();
      float o[8];
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) o[rr] = 0.f;
#pragma unroll
      for (int m = 0; m < 16; m += 4) {
        const float y0 = yw[m * 16 + c], y1 = yw[(m + 1) * 16 + c];
        const float y2 = yw[(m + 2) * 16 + c], y3 = yw[(m + 3) * 16 + c];
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
          const float4 dv = *(const float4*)&sm.u.out.t[LT(16 * bi + r0 + rr, 16 * bi + m)];
          o[rr] = __builtin_fmaf(dv.x, y0, o[rr]);
          o[rr] = __builtin_fmaf(dv.y, y1, o[rr]);
          o[rr] = __builtin_fmaf(dv.z, y2, o[rr]);
          o[rr] = __builtin_fmaf(dv.w, y3, o[rr]);
        }
      }
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) sm.u.out.t[LT(16 * bi + r0 + rr, 16 * bj + c)] = -o[rr];
      __builtin_amdgcn_wave_barrier();
    }
  }
  lds_barrier();
  // ---- out. Tw rows from T (thread: row tid >> 2, columns 16 (tid & 3) ..), keeping those
  // values; then T and Pm as bf16 pairs over T's own bytes, and Pt = Pm T on WMMA (three
  // products a k step), times beta_j.
  const long srow = (long)h * sc.S + (long)b0 * n + c0;       // this block's first step row
  {
    const int i = tid >> 2, j0 = (tid & 3) * 16;
    float tv[16];
    const bool inl = j0 < 16 * ((i >> 4) + 1);                // inside the stored triangle
#pragma unroll
    for (int c = 0; c < 16; c += 4) {
      const float4 x = inl ? *(const float4*)&sm.u.out.t[LT(i, j0 + c)] : make_float4(0.f, 0.f, 0.f, 0.f);
      tv[c] = x.x; tv[c + 1] = x.y; tv[c + 2] = x.z; tv[c + 3] = x.w;
    }
    if (i < Lc) {
      const float ws = sm.wsc[i];
      float v[16];
#pragma unroll
      for (int c = 0; c < 16; ++c) v[c] = ws * tv[c] * sm.beta[j0 + c];
      unsigned short* dst = sc.tw + (srow + i) * 128 + j0;
      split8(v, dst, dst + 64);
      split8(v + 8, dst + 8, dst + 72);
    }
    lds_barrier();                                            // T (f32) and A are dead
    split8(tv, &sm.u.pr.th[i][j0], &sm.u.pr.tl[i][j0]);
    split8(tv + 8, &sm.u.pr.th[i][j0 + 8], &sm.u.pr.tl[i][j0 + 8]);
  }
#pragma unroll
  for (int z = 0; z < 3; ++z) {
    const int ti = w + 8 * z;
    if (ti < 10 || ti >= 18) continue;
    const int mq = (ti - 10) >> 2, ant = (ti - 10) & 3;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int qi = mq * 16 + 2 * r + hi, k = ant * 16 + lo;
      const unsigned short ph = bf_rne_fast(gt[z][r]);
      sm.u.pr.ph[qi][k] = ph;
      sm.u.pr.pl[qi][k] = bf_rne_fast(gt[z][r] - bfv(ph));
    }
  }
  lds_barrier();
  {
    const int mq = w >> 2, nt = w & 3;
    v8f acc = {};
#pragma unroll
    for (int ks = 0; ks < GCL / 16; ++ks) {
      const v16bf ah = frag(&sm.u.pr.ph[0][0], GWTP, mq * 16, ks * 16, lane);
      const v16bf al = frag(&sm.u.pr.pl[0][0], GWTP, mq * 16, ks * 16, lane);
      const v16bf bh = fragT(&sm.u.pr.th[0][0], GWTP, nt * 16, ks * 16, lane);   // T^T: n = j
      const v16bf bl = fragT(&sm.u.pr.tl[0][0], GWTP, nt * 16, ks * 16, lane);
      acc = mma(ah, bh, acc);
      acc = mma(ah, bl, acc);
      acc = mma(al, bh, acc);
    }
    const int j = nt * 16 + lo;
    const float bj = sm.beta[j];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int qi = mq * 16 + 2 * r + hi;
      if (sm.qstep[qi] >= 0) {
        unsigned short* dst = sc.pt + ((long)h * sc.T + sm.qtok[qi]) * 128;
        const float v = acc[r] * bj;
        const unsigned short vh = bf_rne_fast(v);
        dst[j] = vh;
        dst[64 + j] = bf_rne_fast(v - bfv(vh));
      }
    }
  }
  if (tid < GCL) {
    if (tid < Lc) sc.fac[srow + tid] = make_float2(sm.eg[tid] * sm.r[tid], sm.eg[GCL - 1]);
  } else if (tid < GCL + GQR) {
    const int qi = tid - GCL, sq = sm.qstep[qi];
    if (sq >= 0) sc.eq[(long)h * sc.T + sm.qtok[qi]] = expf(sm.gh[sq] + sm.gl[sq]) * sm.rq[qi];
  }
}

// The scan. LDS (63.9 KB): the raw keys for the whole block; the entering state's bf16 pair and
// the raw queries until R and q.H0 are done, then (same bytes) Tw and Pt and U'^T as bf16 pairs;
// x^T as a bf16 pair.
struct ScanSmem {
  unsigned short kr[GCL][GKP];
  union {
    struct { unsigned short hi[GVS][GKP], lo[GVS][GKP], qr[GQR][GKP]; } p1;
    struct {
      unsigned short mh[GCL + GQR][GWTP], ml[GCL + GQR][GWTP];  // Tw rows, then Pt rows
      unsigned short hi[GVS][GWTP], lo[GVS][GWTP];              // U'^T
    } p2;
  } y;
  unsigned short xh[GVS][GWTP], xl[GVS][GWTP];                  // x^T = (v - e^G r R)^T
  float egr[GCL], egq[GQR];
  float egl;
};

__global__ __launch_bounds__(256) void r3d_gdp_scan_kernel(GdpArgs g, GdpScr sc) {
  __shared__ __attribute__((aligned(16))) ScanSmem sm;
  const int sl = blockIdx.x, h = blockIdx.y, s = blockIdx.z;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, lo = lane & 15, hi = lane >> 4;
  const int b0 = g.cu[s], e0 = g.cu[s + 1];
  if (e0 <= b0 || g.iw < 1) return;
  const int n = g.n;
  const long slot = g.sidx[(long)s * g.is0];
  if (slot < 0) {
    for (int idx = tid; idx < (e0 - b0) * GVS; idx += 256)
      g.o[(long)(b0 + idx / GVS) * g.op + (long)h * g.V + sl * GVS + idx % GVS] = 0;
    return;
  }
  if (slot >= g.slots) return;
  const bool warm = !g.init || g.init[s] != 0;
  const long sbase = slot * g.ss0 + (long)h * g.ss1;

  v8f St[2];
#pragma unroll
  for (int et = 0; et < 2; ++et) {
    const int e = sl * GVS + et * 16 + lo, d0 = w * 16 + hi;
    if (warm) {
      const float* sp = g.state + sbase + (long)e * GKD + d0;
#pragma unroll
      for (int r = 0; r < 8; ++r) St[et][r] = sp[2 * r];
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) St[et][r] = 0.f;
    }
  }

  const int steps = (e0 - b0) * n;
  const long srow0 = (long)h * sc.S + (long)b0 * n;           // the sequence's first step row
  // ---- the one-block-ahead reads: keys pk, queries pq, the R tile's values pv, the step and
  // query factors pe (fetch); Tw and Pt rows pm (fetch_mx, issued after their LDS is written).
  uint4 pk[4], pq[2], pm[6];
  unsigned pv[8];
  float pe;
  const int krow = tid >> 2, kpart = tid & 3, qrow = tid >> 3, qpart = tid & 7;
  auto fetch = [&](int c0) {
    const int Lc = steps - c0 < GCL ? steps - c0 : GCL;
#pragma unroll
    for (int c = 0; c < 4; ++c) pk[c] = make_uint4(0u, 0u, 0u, 0u);
    if (krow < Lc) {
      const int st = c0 + krow, tq = divn(st, n);
      const unsigned short* kp = g.k + (long)(b0 + tq) * g.kp + (long)(h * n + (st - tq * n)) * GKD + kpart * 32;
#pragma unroll
      for (int c = 0; c < 4; ++c) pk[c] = *(const uint4*)(kp + 8 * c);
    }
    pq[0] = pq[1] = make_uint4(0u, 0u, 0u, 0u);
    const int qbase = n - 1 - (c0 - divn(c0, n) * n);
    {
      const int i = qbase + qrow * n;
      if (i < Lc) {
        const unsigned short* qp = g.q + (long)(b0 + divn(c0 + i, n)) * g.qp + (long)h * GKD + qpart * 16;
        pq[0] = *(const uint4*)qp;
        pq[1] = *(const uint4*)(qp + 8);
      }
    }
    {
      // gfx11: the lane's eight steps are 2 r + hi apart by two; n >= 2, so one wrap a step.
      const int i0 = (w >> 1) * 16 + hi, st0 = c0 + i0;
      int tq = divn(st0, n), j = st0 - tq * n;
      const unsigned short* vb = g.v + (long)h * n * g.V + sl * GVS + (w & 1) * 16 + lo;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        pv[r] = i0 + 2 * r < Lc ? __builtin_nontemporal_load(&vb[(long)(b0 + tq) * g.vp + j * g.V]) : 0u;
        j += 2;
        if (j >= n) { j -= n; ++tq; }
      }
    }
    pe = 0.f;
    if (tid < GCL) {
      if (tid < Lc) pe = sc.fac[srow0 + c0 + tid].x;
    } else if (tid < GCL + GQR) {
      const int i = qbase + (tid - GCL) * n;
      if (i < Lc) pe = sc.eq[(long)h * sc.T + b0 + divn(c0 + i, n)];
    } else if (tid == GCL + GQR) {
      pe = sc.fac[srow0 + c0].y;
    }
  };
  // Row idx >> 4 of the 96 (Tw, then Pt), 16 bytes (idx & 15) of its 256 (hi, then lo).
  auto fetch_mx = [&](int c0) {
    const int Lc = steps - c0 < GCL ? steps - c0 : GCL;
    const int qbase = n - 1 - (c0 - divn(c0, n) * n);
#pragma unroll
    for (int c = 0; c < 6; ++c) {
      const int idx = tid + 256 * c, row = idx >> 4, part = idx & 15;
      pm[c] = make_uint4(0u, 0u, 0u, 0u);
      if (c < 4) {
        if (row < Lc) pm[c] = *(const uint4*)(sc.tw + (srow0 + c0 + row) * 128 + part * 8);
      } else {
        const int i = qbase + (row - GCL) * n;
        if (i < Lc)
          pm[c] = *(const uint4*)(sc.pt + ((long)h * sc.T + b0 + divn(c0 + i, n)) * 128 + part * 8);
      }
    }
  };
  fetch(0);
  fetch_mx(0);

  for (int c0 = 0; c0 < steps; c0 += GCL) {
    // ======================================================= stage
#pragma unroll
    for (int et = 0; et < 2; ++et) {
      const int er = et * 16 + lo, d0 = w * 16 + hi;
      float v[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) v[r] = St[et][r];
      split8s(v, &sm.y.p1.hi[er][d0], &sm.y.p1.lo[er][d0]);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) *(uint4*)&sm.kr[krow][kpart * 32 + 8 * c] = pk[c];
#pragma unroll
    for (int c = 0; c < 2; ++c) *(uint4*)&sm.y.p1.qr[qrow][qpart * 16 + 8 * c] = pq[c];
    if (tid < GCL) sm.egr[tid] = pe;
    else if (tid < GCL + GQR) sm.egq[tid - GCL] = pe;
    else if (tid == GCL + GQR) sm.egl = pe;
    unsigned vcur[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) vcur[r] = pv[r];
    lds_barrier();                                            // (1)
    if (c0 + GCL < steps) fetch(c0 + GCL);

    // ======================================================= R and x^T; q.H0 (waves 0-3)
    {
      const int mt = w >> 1, nt = w & 1;
      // hi and lo products in their own accumulators: two dependency chains, not one.
      v8f acc = {}, acl = {};
#pragma unroll
      for (int ks = 0; ks < GKD / 16; ++ks) {
        const v16bf a = frag(&sm.kr[0][0], GKP, mt * 16, ks * 16, lane);
        acc = mma(a, frag(&sm.y.p1.hi[0][0], GKP, nt * 16, ks * 16, lane), acc);
        acl = mma(a, frag(&sm.y.p1.lo[0][0], GKP, nt * 16, ks * 16, lane), acl);
      }
      acc += acl;
      const int e = nt * 16 + lo, i0 = mt * 16 + hi;
      float xv[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) xv[r] = bfv((unsigned short)vcur[r]) - sm.egr[i0 + 2 * r] * acc[r];
      split8s(xv, &sm.xh[e][i0], &sm.xl[e][i0]);
    }
    v8f qh = {};
    if (w < 4) {
      const int mq = w >> 1, nt = w & 1;
      v8f qhl = {};
#pragma unroll
      for (int ks = 0; ks < GKD / 16; ++ks) {
        const v16bf a = frag(&sm.y.p1.qr[0][0], GKP, mq * 16, ks * 16, lane);
        qh = mma(a, frag(&sm.y.p1.hi[0][0], GKP, nt * 16, ks * 16, lane), qh);
        qhl = mma(a, frag(&sm.y.p1.lo[0][0], GKP, nt * 16, ks * 16, lane), qhl);
      }
      qh += qhl;
    }
    lds_barrier();                                            // (2) H0 and the queries are dead
#pragma unroll
    for (int c = 0; c < 6; ++c) {
      const int idx = tid + 256 * c, row = idx >> 4, part = idx & 15;
      unsigned short* dst = part < 8 ? &sm.y.p2.mh[row][8 * part] : &sm.y.p2.ml[row][8 * (part - 8)];
      *(uint4*)dst = pm[c];
    }
    lds_barrier();                                            // (3)
    if (c0 + GCL < steps) fetch_mx(c0 + GCL);

    // ======================================================= Pt x (waves 0-3), Tw x (waves 4-7)
    // Each product three WMMAs a k step: hi.hi + hi.lo + lo.hi.
    // Three accumulators (hi.hi, hi.lo, lo.hi), summed once: three short chains.
    auto mma3 = [&](v8f& c0_, v8f& c1_, v8f& c2_, int arow, int brow, int ks) {
      const v16bf ah = frag(&sm.y.p2.mh[0][0], GWTP, arow, ks * 16, lane);
      const v16bf al = frag(&sm.y.p2.ml[0][0], GWTP, arow, ks * 16, lane);
      const v16bf bh = frag(&sm.xh[0][0], GWTP, brow, ks * 16, lane);
      const v16bf bl = frag(&sm.xl[0][0], GWTP, brow, ks * 16, lane);
      c0_ = mma(ah, bh, c0_);
      c1_ = mma(ah, bl, c1_);
      c2_ = mma(al, bh, c2_);
    };
    if (w < 4) {
      // The q.H0 tile's own layout: rows 16 mq + 2 r + hi, column 16 nt + lo.
      const int mq = w >> 1, nt = w & 1, e = nt * 16 + lo;
      v8f oa, o1 = {}, o2 = {};
#pragma unroll
      for (int r = 0; r < 8; ++r) oa[r] = sm.egq[mq * 16 + 2 * r + hi] * qh[r];
#pragma unroll
      for (int ks = 0; ks < GCL / 16; ++ks) mma3(oa, o1, o2, GCL + mq * 16, nt * 16, ks);
      oa += o1 + o2;
      const int qbase = n - 1 - (c0 - divn(c0, n) * n);
      const int Lc = steps - c0 < GCL ? steps - c0 : GCL;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int i = qbase + (mq * 16 + 2 * r + hi) * n;
        if (i < Lc)
          g.o[(long)(b0 + divn(c0 + i, n)) * g.op + (long)h * g.V + sl * GVS + e] = bf_rne(oa[r]);
      }
    } else {
      // Tw is lower triangular: tile row mi needs k steps 0..mi. Waves 4, 5 take tile rows 3 and
      // 1 (value tile 0, 1), waves 6, 7 rows 2 and 0: twelve or eighteen WMMAs each.
      const int et = w & 1, e = et * 16 + lo;
#pragma unroll
      for (int z = 0; z < 2; ++z) {
        const int mi = (w < 6 ? 3 : 2) - 2 * z;
        v8f a0 = {}, a1 = {}, a2 = {};
        for (int ks = 0; ks <= mi; ++ks) mma3(a0, a1, a2, mi * 16, et * 16, ks);
        float uv[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) uv[r] = a0[r] + (a1[r] + a2[r]);
        split8s(uv, &sm.y.p2.hi[e][mi * 16 + hi], &sm.y.p2.lo[e][mi * 16 + hi]);
      }
    }
    lds_barrier();                                            // (4)

    // ======================================================= the state
    {
      const float el = sm.egl;
#pragma unroll
      for (int et = 0; et < 2; ++et)
#pragma unroll
        for (int r = 0; r < 8; ++r) St[et][r] *= el;
      v8f Sl[2] = { {}, {} };                                 // the lo products, added once
#pragma unroll
      for (int ks = 0; ks < GCL / 16; ++ks) {
        const v16bf a = fragT(&sm.kr[0][0], GKP, w * 16, ks * 16, lane);
#pragma unroll
        for (int et = 0; et < 2; ++et) {
          St[et] = mma(a, frag(&sm.y.p2.hi[0][0], GWTP, et * 16, ks * 16, lane), St[et]);
          Sl[et] = mma(a, frag(&sm.y.p2.lo[0][0], GWTP, et * 16, ks * 16, lane), Sl[et]);
        }
      }
      St[0] += Sl[0];
      St[1] += Sl[1];
    }
    lds_barrier();                                            // (5) kr, p1 restaged next block
  }

#pragma unroll
  for (int et = 0; et < 2; ++et) {
    const int e = sl * GVS + et * 16 + lo, d0 = w * 16 + hi;
    float* sp = g.state + sbase + (long)e * GKD + d0;
#pragma unroll
    for (int r = 0; r < 8; ++r) sp[2 * r] = St[et][r];
  }
}

// ======================================================= gdp_update's fused neighbours
//
// libr4d's anchor kernel computes the causal convolution, the [a | b] projection and the gated
// output norm inside one gfx12 launch. Here each is a small launch of its own in front of or behind
// the same update kernel, with the [q|k|v] and [a|b] rows in the row's scratch. libref rounds at the
// same two places (the convolution's output and the projection's), so the chain computes what the
// fused kernel does.

/* ple_conv at width 4, dilation 1 with silu, a lane a channel over the sequence's tokens. The window
 * a sequence reads starts at num_accepted - 1; it commits the two taps behind its first token and
 * every raw token after them (no num_accepted: the last three taps), as libref's conv_range. */
struct GdpConv {
  const unsigned short* src[3];      // the q, k and v column slices
  long sp[3];                        // their row pitches
  int end[3];                        // the channel each ends at
  const unsigned short* w; long wr, wc;
  unsigned short* st; long ss, sc, stt; long slots; int slen;
  const int *cidx, *cu, *acc, *init;
  const int* sidx; long is0, is1; int iw; bool verify, anchor;   // the recurrence's slots
  unsigned short* out; long op;
};
__global__ __launch_bounds__(256) void r3d_gdp_conv_kernel(GdpConv g) {
  const int ch = (int)blockIdx.x * 256 + (int)threadIdx.x, s = blockIdx.y;
  if (ch >= g.end[2]) return;
  const int b0 = g.cu[s], e0 = g.cu[s + 1];
  if (e0 <= b0) return;
  const long slot = g.cidx ? g.cidx[s] : s;
  /* Dead by either slot: the update writes zeros for it, and neither state moves. */
  const int na = g.acc ? g.acc[s] : 1, rcol = g.verify && !g.anchor ? na - 1 : 0;
  if (slot < 0 || slot >= g.slots || rcol < 0 || rcol >= g.iw) return;
  if (g.sidx[(long)s * g.is0 + (long)rcol * g.is1] < 0 ||
      (g.anchor && g.sidx[(long)s * g.is0 + 3L * g.is1] < 0))
    return;
  const int part = ch < g.end[0] ? 0 : ch < g.end[1] ? 1 : 2;
  const unsigned short* x = g.src[part] + (ch - (part ? g.end[part - 1] : 0));
  const long xp = g.sp[part];
  unsigned short* st = g.st + slot * g.ss + (long)ch * g.sc;
  const bool warm = !g.init || g.init[s] != 0;
  const int off = na - 1;
  if (off < 0 || off + 2 >= g.slen) return;
  unsigned short r0 = 0, r1 = 0, r2 = 0;                // raw bf16 taps: the commit moves bits
  if (warm) {
    r0 = st[(long)off * g.stt]; r1 = st[(long)(off + 1) * g.stt]; r2 = st[(long)(off + 2) * g.stt];
  }
  const unsigned short k1 = r1, k2 = r2;
  const unsigned short* wp = g.w + (long)ch * g.wr;
  const float w0 = bfv(wp[0]), w1 = bfv(wp[g.wc]), w2 = bfv(wp[2 * g.wc]), w3 = bfv(wp[3 * g.wc]);
  for (int t = b0; t < e0; ++t) {
    const unsigned short r3 = x[(long)t * xp];
    const float a = bfv(r0) * w0 + bfv(r1) * w1 + bfv(r2) * w2 + bfv(r3) * w3;
    g.out[(long)t * g.op + ch] = bf_rne(a * sigmoidf_(a));
    if (g.acc && 2 + (t - b0) < g.slen) st[(long)(2 + t - b0) * g.stt] = r3;
    r0 = r1; r1 = r2; r2 = r3;
  }
  if (g.acc) { st[0] = k1; st[g.stt] = k2; }
  else { st[0] = r0; st[g.stt] = r1; st[2 * g.stt] = r2; }
}

/* The [a | b] projection: a wave a (token, output row), four columns a lane a step. */
struct GdpAb {
  const unsigned short *x, *w;
  long xp, wp;
  int K, n;                          // input width; heads * (1 + householder) outputs
  unsigned short* out;
};
__global__ __launch_bounds__(256) void r3d_gdp_ab_kernel(GdpAb g) {
  const int row = (int)blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= g.n) return;
  const unsigned short* x = g.x + (long)blockIdx.y * g.xp;
  const unsigned short* w = g.w + (long)row * g.wp;
  float acc = 0.f;
  for (int c = lane * 4; c < g.K; c += 128) {
    const uint2 xx = *(const uint2*)(x + c), ww = *(const uint2*)(w + c);
    acc = __builtin_fmaf(bfv((unsigned short)xx.x), bfv((unsigned short)ww.x), acc);
    acc = __builtin_fmaf(bfv((unsigned short)(xx.x >> 16)), bfv((unsigned short)(ww.x >> 16)), acc);
    acc = __builtin_fmaf(bfv((unsigned short)xx.y), bfv((unsigned short)ww.y), acc);
    acc = __builtin_fmaf(bfv((unsigned short)(xx.y >> 16)), bfv((unsigned short)(ww.y >> 16)), acc);
  }
  acc = wave_sum(acc);
  if (lane == 0) g.out[(long)blockIdx.y * g.n + row] = bf_rne(acc);
}

/* gdp_gate_norm_had_quant_i8g at head_dim 64: u = silu(z) o, RMS-normed a head, times the gain,
 * rounded once to bf16, then rotated and quantised to int8 a 128-column group. A wave a (row, two
 * heads): a head is sixteen lanes of four columns. `o` may be `y`: each wave reads its columns
 * before it writes them. */
struct GdpGate {
  const unsigned short *z, *o;
  const void* gain;
  signed char* q;
  float* s;
  unsigned short* y;
  long zp, op, qp, sp, yp;
  float eps;
  int ng, gain_bf;
};
__global__ __launch_bounds__(128) void r3d_gdp_gate_kernel(GdpGate g) {
  const int grp = (int)blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (grp >= g.ng) return;
  const long t = blockIdx.y;
  const int c0 = grp * 128 + lane * 4;
  float u[4], ss = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float z = bfv(g.z[t * g.zp + c0 + j]);
    u[j] = (z * sigmoidf_(z)) * bfv(g.o[t * g.op + c0 + j]);
    ss += u[j] * u[j];
  }
#pragma unroll
  for (int m = 8; m >= 1; m >>= 1) ss += __shfl_xor(ss, m, 32);
  const float rs = 1.0f / sqrtf(ss * (1.0f / 64.0f) + g.eps);
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float gn = g.gain_bf ? bfv(((const unsigned short*)g.gain)[c0 + j]) : ((const float*)g.gain)[c0 + j];
    unsigned short h = bf_rne(u[j] * rs * gn);
    if (!(h & 0x7fff)) h = 0;                           // a dead row is +0, whatever its gate's sign
    if (g.y) g.y[t * g.yp + c0 + j] = h;
    v[j] = bfv(h);
  }
  if (!g.q) return;
  r3dh_fwht_wave<128>(v, lane);
  float mx = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) mx = fmaxf(mx, fabsf(v[j]));
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) mx = fmaxf(mx, __shfl_xor(mx, m, 32));
  const float sc = mx > 0.f ? mx * (1.0f / 127.0f) : 1.0f, inv = 1.0f / sc;
  if (lane == 0) g.s[t * g.sp + grp] = sc;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    g.q[t * g.qp + c0 + j] = (signed char)(int)rintf(fminf(fmaxf(v[j] * inv, -127.f), 127.f));
}

// =============================================================================== the shim
//
// Operands: q k v a b A_log dt_bias state state_idx cu [num_accepted] [has_init] o; gdp_chunk has
// no num_accepted. A token operand is a [T, width] row view with its own row pitch and dense
// elements (the conv output's [q|k|v] column slices, the [a|b] projection's).
enum { GP_Q = 0, GP_K, GP_V, GP_A, GP_B, GP_ALOG, GP_DTB, GP_STATE, GP_IDX, GP_CU };

/* The row pitch of a [T, ...] operand whose trailing axes are dense and multiply to `width`,
 * or -1. */
long long gdp_rows(const RadTensor* t, long long T, long long width) {
  if (!t || !t->data || t->rank < 1 || t->shape[0] != T) return -1;
  long long inner = 1;
  for (uint32_t i = 1; i < t->rank; ++i) inner *= t->shape[i];
  if (t->rank == 1) inner = 1;
  if (inner != width) return -1;
  long long span = 1;
  for (int i = (int)t->rank - 1; i >= 1; --i) {
    if (t->shape[i] != 1 && t->stride[i] != span) return -1;
    span *= t->shape[i];
  }
  return t->rank >= 2 ? t->stride[0] : width;
}

bool aligned(const void* p, unsigned bytes) { return ((uintptr_t)p % bytes) == 0; }

/* gdp_chunk's scratch (GdpScr), for T tokens: Tw and the step factors by step, Pt and egq by
 * token, each region 256-byte aligned. At NemoChonk's 24 heads and householder 3 that is about
 * 25 KB a token (52 MB at 2048). */
struct GdpScrLayout { long long tw, pt, fac, eq, total; };
GdpScrLayout gdp_scr_layout(long long H, long long T, long long n) {
  auto al = [](long long b) { return (b + 255) & ~255LL; };
  const long long S = T * n;
  GdpScrLayout L{};
  L.tw = 0;
  L.pt = L.tw + al(H * S * GCL * 4);
  L.fac = L.pt + al(H * T * GCL * 4);
  L.eq = L.fac + al(H * S * 8);
  L.total = L.eq + al(H * T * 4);
  return L;
}

/* gdp_update's scratch when the convolution or the projection is fused: the [q|k|v] rows (a pitch
 * of whole 16-byte runs), then the [a|b] rows. */
struct GdpFuseLayout { long long cp, ab, total; };
GdpFuseLayout gdp_fuse_layout(long long T, long long cdim, long long nab) {
  auto al = [](long long b) { return (b + 255) & ~255LL; };
  GdpFuseLayout L{};
  L.cp = (cdim + 7) & ~7LL;
  L.ab = al(T * L.cp * 2);
  L.total = L.ab + al(T * nab * 2);
  return L;
}

/* What the gate kernel's two callers share: the gain, the group count and eps. */
int gdp_gate_args(const RadTensor* gain, long long head_dim, long long n, GdpGate* t) {
  if (!gain || (gain->dtype != RAD_F32 && gain->dtype != RAD_BF16)) return R3DH_NO(RAD_E_DTYPE);
  if (head_dim != 64 || n < 128 || n % 128 || r3dh_numel(gain) != n || !r3dh_contig(gain) ||
      !std::isfinite(t->eps) || t->eps <= 0)
    return R3DH_NO(RAD_E_SHAPE);
  t->gain = gain->data;
  t->gain_bf = gain->dtype == RAD_BF16;
  t->ng = (int)(n / 128);
  return RAD_OK;
}

int gdp_launch(const RadArgs* a, RadStream s, bool chunk) {
  const int n_opd = chunk ? 12 : 13;
  if (!a || a->n_t < n_opd) return R3DH_NO(RAD_E_INVAL);
  /* gdp_update's optional tail (2.11.0): conv_w conv_state conv_idx | in_x ab_w | z_gate o_norm_w
   * o_q o_scale. in_x and ab_w stand in for a and b, which are then absent. */
  auto extra = [&](int i) -> const RadTensor* { return !chunk && a->n_t > i ? r3dh_opt(a, i) : nullptr; };
  const RadTensor *cw = extra(13), *cs = extra(14), *cidx = extra(15), *in_x = extra(16),
                  *ab_w = extra(17), *zg = extra(18), *gw = extra(19), *oq = extra(20), *os = extra(21);
  if (!cw != !cs || (cidx && !cw) || !in_x != !ab_w || !zg != !gw || !oq != !os || (oq && !zg))
    return R3DH_NO(RAD_E_INVAL);
  for (int i = 0; i < 10; ++i)
    if (!r3dh_opt(a, i) && !(in_x && (i == GP_A || i == GP_B))) return R3DH_NO(RAD_E_INVAL);
  const RadTensor* o = r3dh_opt(a, n_opd - 1);
  if (!o) return R3DH_NO(RAD_E_INVAL);
  const RadTensor* acc = chunk ? nullptr : r3dh_opt(a, 10);
  const RadTensor* init = r3dh_opt(a, chunk ? 10 : 11);

  GdpArgs g{};
  const long long H = r3dh_geti_or(a, "heads", 0), K = r3dh_geti_or(a, "head_k", 0),
                  V = r3dh_geti_or(a, "head_v", 0), n = r3dh_geti_or(a, "householder", 0);
  if (K != GKD || V < GVS || V > 128 || V % GVS || n < (chunk ? 2 : 1) || n > GMAXN || H < 1 ||
      H > 65535)
    return R3DH_NO(RAD_E_SHAPE);
  if (!chunk) {
    const char* mode = r3dh_gets(a, "mode");
    if (!mode) return R3DH_NO(RAD_E_INVAL);
    if (!std::strcmp(mode, "verify")) g.verify = 1;
    else if (std::strcmp(mode, "prefill")) return R3DH_NO(RAD_E_INVAL);
    /* state_form: per_candidate (absent) or anchor, verify only (libref ref_gdp.cpp). */
    const char* form = r3dh_gets(a, "state_form");
    if (form && std::strcmp(form, "anchor") && std::strcmp(form, "per_candidate"))
      return R3DH_NO(RAD_E_INVAL);
    g.anchor = g.verify && form && !std::strcmp(form, "anchor");
  }
  g.scale = (float)r3dh_getf(a, "scale", 1.0);
  g.eps = (float)r3dh_getf(a, "l2_eps", 1e-6);
  g.lower = (float)r3dh_getf(a, "lower_bound", -INFINITY);
  if (!std::isfinite(g.scale) || !std::isfinite(g.eps) || g.eps <= 0 ||
      std::isnan(g.lower) || g.lower > 0.0f) return R3DH_NO(RAD_E_SHAPE);

  const RadTensor *q = r3dh_opt(a, GP_Q), *k = r3dh_opt(a, GP_K), *v = r3dh_opt(a, GP_V),
                  *ga = r3dh_opt(a, GP_A), *gb = r3dh_opt(a, GP_B), *al = r3dh_opt(a, GP_ALOG),
                  *dt = r3dh_opt(a, GP_DTB), *st = r3dh_opt(a, GP_STATE), *idx = r3dh_opt(a, GP_IDX),
                  *cu = r3dh_opt(a, GP_CU);
  R3DH_DT(q, RAD_BF16); R3DH_DT(k, RAD_BF16); R3DH_DT(v, RAD_BF16); R3DH_DT(ga, RAD_BF16);
  R3DH_DT(gb, RAD_BF16); R3DH_DT(o, RAD_BF16); R3DH_DT(al, RAD_F32); R3DH_DT(dt, RAD_F32);
  R3DH_DT(st, RAD_F32);  R3DH_DT(idx, RAD_I32); R3DH_DT(acc, RAD_I32); R3DH_DT(init, RAD_I32);
  int N = 0;
  if (const int rc = seqs_of(cu, &N); rc != RAD_OK) return rc;
  if (N > 65535) return R3DH_NO(RAD_E_SHAPE);
  const long long T = q->rank >= 1 ? q->shape[0] : 0;
  /* Steps (T * householder) and their per-sequence offsets are 32-bit in the kernels. */
  if (T < 1 || T * n >= (1LL << 31)) return R3DH_NO(RAD_E_SHAPE);
  const long long qp = gdp_rows(q, T, H * K), kp = gdp_rows(k, T, H * n * K),
                  vp = gdp_rows(v, T, H * n * V), ap = in_x ? 0 : gdp_rows(ga, T, H),
                  bp = in_x ? 0 : gdp_rows(gb, T, H * n), op = gdp_rows(o, T, H * V);
  if (qp < 0 || kp < 0 || vp < 0 || ap < 0 || bp < 0 || op < 0) return R3DH_NO(RAD_E_STRIDE);
  /* q and k are read in 16-byte (chunk) or 8-byte (update) runs. */
  if (!aligned(q->data, 16) || !aligned(k->data, 16) || qp % 8 || kp % 8)
    return R3DH_NO(RAD_E_STRIDE);
  if (r3dh_numel(al) != H || r3dh_numel(dt) != H || !r3dh_contig(al) || !r3dh_contig(dt))
    return R3DH_NO(RAD_E_SHAPE);
  if (st->rank != 4 || st->shape[1] != H || st->shape[2] != V || st->shape[3] != K)
    return R3DH_NO(RAD_E_SHAPE);
  /* A state row is 128 dense floats, read and written as float4s. */
  if (st->stride[3] != 1 || st->stride[2] != K || st->stride[0] % 4 || st->stride[1] % 4 ||
      !aligned(st->data, 16))
    return R3DH_NO(RAD_E_STRIDE);
  if (idx->rank != 2 || idx->shape[0] < N || idx->shape[1] < 1) return R3DH_NO(RAD_E_SHAPE);
  if ((acc && (r3dh_numel(acc) < N || acc->stride[acc->rank - 1] != 1)) ||
      (init && (r3dh_numel(init) < N || init->stride[init->rank - 1] != 1)))
    return R3DH_NO(RAD_E_SHAPE);

  g.q = (const unsigned short*)q->data;  g.k = (const unsigned short*)k->data;
  g.v = (const unsigned short*)v->data;  g.o = (unsigned short*)o->data;
  if (!in_x) { g.a = (const unsigned short*)ga->data; g.b = (const unsigned short*)gb->data; }
  g.qp = qp; g.kp = kp; g.vp = vp; g.ap = ap; g.bp = bp; g.op = op;
  g.alog = (const float*)al->data; g.dtb = (const float*)dt->data;
  g.state = (float*)st->data; g.ss0 = st->stride[0]; g.ss1 = st->stride[1]; g.slots = st->shape[0];
  g.sidx = (const int*)idx->data; g.is0 = idx->stride[0]; g.is1 = idx->stride[1];
  g.iw = idx->shape[1];
  g.cu = (const int*)cu->data;
  g.acc = acc ? (const int*)acc->data : nullptr;
  g.init = init ? (const int*)init->data : nullptr;
  g.H = (int)H; g.V = (int)V; g.n = (int)n; g.N = N;

  const dim3 grid((unsigned)(V / GVS), (unsigned)H, (unsigned)N);
  if (chunk) {
    /* With scratch, the state-independent half runs first over every block at once (prep), then
     * the sequential scan; without, the fused kernel does both (the same values up to summation
     * order). A short scratch (a launch past the band the hook was asked for) also falls back. */
    const GdpScrLayout L = gdp_scr_layout(H, T, n);
    if (a->scratch && a->scratch_bytes >= L.total && aligned(a->scratch, 256)) {
      char* base = (char*)a->scratch;
      GdpScr sc{};
      sc.tw = (unsigned short*)(base + L.tw); sc.pt = (unsigned short*)(base + L.pt);
      sc.fac = (float2*)(base + L.fac); sc.eq = (float*)(base + L.eq);
      sc.S = (long)(T * n); sc.T = (long)T;
      const long long nblk = T * n / GCL + N;            /* >= the blocks of every sequence */
      if (nblk >= (1LL << 31)) return R3DH_NO(RAD_E_SHAPE);
      hipLaunchKernelGGL(r3d_gdp_prep_kernel, dim3((unsigned)nblk, (unsigned)H), dim3(256), 0,
                         (hipStream_t)s, g, sc);
      hipLaunchKernelGGL(r3d_gdp_scan_kernel, grid, dim3(256), 0, (hipStream_t)s, g, sc);
    } else {
      hipLaunchKernelGGL(r3d_gdp_chunk_kernel, grid, dim3(256), 0, (hipStream_t)s, g);
    }
  } else {
    /* The anchor's records hold a token's update in a head's block: at least one window of the
     * core's widest (six columns, one factor column among them) must fit. */
    if (g.anchor && (g.iw < 4 || 6 * (1 + n * (GKD + V + 1)) > V * GKD)) return R3DH_NO(RAD_E_SHAPE);
    const long long cdim = H * K + H * n * K + H * n * V, nab = H * (1 + n);
    GdpConv c{}; GdpAb p{}; GdpGate t{};
    if (cw || in_x) {
      const GdpFuseLayout L = gdp_fuse_layout(T, cdim, nab);
      if (!a->scratch || a->scratch_bytes < L.total || !aligned(a->scratch, 256))
        return R3DH_NO(RAD_E_INVAL);
      if (cw) {
        R3DH_DT(cw, RAD_BF16); R3DH_DT(cs, RAD_BF16); R3DH_DT(cidx, RAD_I32);
        if (cw->rank != 2 || cw->shape[0] < cdim || cw->shape[1] != 4 || cs->rank != 3 ||
            cs->shape[1] < cdim || cs->shape[2] < 3 || (!cidx && cs->shape[0] < N) ||
            (cidx && (r3dh_numel(cidx) < N || cidx->stride[cidx->rank - 1] != 1)))
          return R3DH_NO(RAD_E_SHAPE);
        c.src[0] = g.q; c.src[1] = g.k; c.src[2] = g.v;
        c.sp[0] = qp; c.sp[1] = kp; c.sp[2] = vp;
        c.end[0] = (int)(H * K); c.end[1] = (int)(H * K + H * n * K); c.end[2] = (int)cdim;
        c.w = (const unsigned short*)cw->data; c.wr = cw->stride[0]; c.wc = cw->stride[1];
        c.st = (unsigned short*)cs->data; c.ss = cs->stride[0]; c.sc = cs->stride[1];
        c.stt = cs->stride[2]; c.slots = cs->shape[0];
        c.slen = (int)(cs->shape[2] < 65535 ? cs->shape[2] : 65535);
        c.cidx = cidx ? (const int*)cidx->data : nullptr;
        c.cu = g.cu; c.acc = g.acc; c.init = g.init;
        c.sidx = g.sidx; c.is0 = g.is0; c.is1 = g.is1; c.iw = g.iw;
        c.verify = g.verify; c.anchor = g.anchor;
        c.out = (unsigned short*)a->scratch; c.op = L.cp;
        g.q = c.out; g.k = c.out + c.end[0]; g.v = c.out + c.end[1];
        g.qp = g.kp = g.vp = L.cp;
        g.cidx = c.cidx;
      }
      if (in_x) {
        R3DH_DT(in_x, RAD_BF16); R3DH_DT(ab_w, RAD_BF16);
        if (in_x->rank != 2 || in_x->shape[0] != T || ab_w->rank != 2 || ab_w->shape[0] != nab ||
            ab_w->shape[1] != in_x->shape[1] || in_x->shape[1] < 4 || in_x->shape[1] % 4)
          return R3DH_NO(RAD_E_SHAPE);
        if (in_x->stride[1] != 1 || ab_w->stride[1] != 1 || in_x->stride[0] % 4 ||
            ab_w->stride[0] % 4 || !aligned(in_x->data, 8) || !aligned(ab_w->data, 8))
          return R3DH_NO(RAD_E_STRIDE);
        p.x = (const unsigned short*)in_x->data; p.w = (const unsigned short*)ab_w->data;
        p.xp = in_x->stride[0]; p.wp = ab_w->stride[0];
        p.K = (int)in_x->shape[1]; p.n = (int)nab;
        p.out = (unsigned short*)((char*)a->scratch + L.ab);
        g.a = p.out; g.b = p.out + H; g.ap = g.bp = nab;
      }
    }
    if (zg) {
      R3DH_DT(zg, RAD_BF16); R3DH_DT(oq, RAD_I8); R3DH_DT(os, RAD_F32);
      const long long zd = H * V;
      t.zp = gdp_rows(zg, T, zd);
      t.qp = oq ? gdp_rows(oq, T, zd) : 0;
      t.sp = os ? gdp_rows(os, T, zd / 128) : 0;
      t.eps = (float)r3dh_getf(a, "norm_eps", 1e-5);
      if (const int rc = gdp_gate_args(gw, V, zd, &t); rc != RAD_OK) return rc;
      if (t.zp < 0 || t.qp < 0 || t.sp < 0) return R3DH_NO(RAD_E_STRIDE);
      t.z = (const unsigned short*)zg->data;
      t.o = t.y = g.o; t.op = t.yp = op;
      if (oq) { t.q = (signed char*)oq->data; t.s = (float*)os->data; }
    }
    /* Every check is done: nothing below refuses, so a launch commits the conv state and the
     * recurrence together or neither. */
    if (cw)
      hipLaunchKernelGGL(r3d_gdp_conv_kernel, dim3((unsigned)((cdim + 255) / 256), (unsigned)N),
                         dim3(256), 0, (hipStream_t)s, c);
    if (in_x)
      hipLaunchKernelGGL(r3d_gdp_ab_kernel, dim3((unsigned)((nab + 7) / 8), (unsigned)T), dim3(256),
                         0, (hipStream_t)s, p);
    if (g.anchor && V == 64 && n == 3 && H == 6) {
      hipLaunchKernelGGL(r3d_gdp_anchor_kernel, dim3((unsigned)H, (unsigned)N),
                         dim3(512), 0, (hipStream_t)s, g);
    } else {
      if (g.anchor) hipLaunchKernelGGL(r3d_gdp_replay_kernel, grid, dim3(UTHR), 0, (hipStream_t)s, g);
      hipLaunchKernelGGL(r3d_gdp_update_kernel, grid, dim3(UTHR), 0, (hipStream_t)s, g);
    }
    if (zg)
      hipLaunchKernelGGL(r3d_gdp_gate_kernel, dim3((unsigned)((t.ng + 3) / 4), (unsigned)T),
                         dim3(128), 0, (hipStream_t)s, t);
  }
  return hipGetLastError() == hipSuccess ? RAD_OK : R3DH_NO(RAD_E_DEVICE);
}

}  // namespace

extern "C" int r3d_rad_gdp_update(const RadArgs* a, RadStream s) { return gdp_launch(a, s, false); }
extern "C" int r3d_rad_gdp_chunk(const RadArgs* a, RadStream s) { return gdp_launch(a, s, true); }
/* Scratch for the split form at the band's M; 0 (no scratch, the fused kernel) when the shape is
 * not one the row serves. */
extern "C" int64_t r3d_rad_gdp_chunk_scratch(const RadArgs* a) {
  const long long M = r3dh_geti_or(a, "M", 0), H = r3dh_geti_or(a, "heads", 0),
                  n = r3dh_geti_or(a, "householder", 0);
  if (M < 1 || H < 1 || n < 2 || n > GMAXN) return 0;
  return (int64_t)gdp_scr_layout(H, M, n).total;
}
/* Scratch for gdp_update's fused convolution and projection. The hook sees the parameters, not which
 * optional operands the launch will carry, so it answers for both. */
extern "C" int64_t r3d_rad_gdp_update_scratch(const RadArgs* a) {
  const long long M = r3dh_geti_or(a, "M", 0), H = r3dh_geti_or(a, "heads", 0),
                  K = r3dh_geti_or(a, "head_k", 0), V = r3dh_geti_or(a, "head_v", 0),
                  n = r3dh_geti_or(a, "householder", 0);
  const char* mode = r3dh_gets(a, "mode");
  if (M < 1 || H < 1 || K < 1 || V < 1 || n < 1 || n > GMAXN || !mode || std::strcmp(mode, "verify"))
    return 0;
  return (int64_t)gdp_fuse_layout(M, H * K + H * n * K + H * n * V, H * (1 + n)).total;
}

/* Operands: z o gain | q scale [out_bf16]. */
extern "C" int r3d_rad_gdp_gate_norm_had_quant_i8g(const RadArgs* a, RadStream s) {
  if (!a || a->n_t < 5) return R3DH_NO(RAD_E_INVAL);
  const RadTensor *z = r3dh_opt(a, 0), *o = r3dh_opt(a, 1), *gw = r3dh_opt(a, 2), *q = r3dh_opt(a, 3),
                  *sc = r3dh_opt(a, 4), *y = a->n_t > 5 ? r3dh_opt(a, 5) : nullptr;
  if (!z || !o || !gw || !q || !sc) return R3DH_NO(RAD_E_INVAL);
  R3DH_DT(z, RAD_BF16); R3DH_DT(o, RAD_BF16); R3DH_DT(q, RAD_I8); R3DH_DT(sc, RAD_F32);
  R3DH_DT(y, RAD_BF16);
  const long long n = r3dh_geti_or(a, "n", 0), V = r3dh_geti_or(a, "head_dim", 0),
                  T = z->rank >= 1 ? z->shape[0] : 0;
  if (T < 1 || T > 0x7fffffffLL || r3dh_geti_or(a, "group", 128) != 128) return R3DH_NO(RAD_E_SHAPE);
  GdpGate t{};
  t.eps = (float)r3dh_getf(a, "eps", 1e-5);
  if (const int rc = gdp_gate_args(gw, V, n, &t); rc != RAD_OK) return rc;
  t.zp = gdp_rows(z, T, n); t.op = gdp_rows(o, T, n); t.qp = gdp_rows(q, T, n);
  t.sp = gdp_rows(sc, T, n / 128); t.yp = y ? gdp_rows(y, T, n) : 0;
  if (t.zp < 0 || t.op < 0 || t.qp < 0 || t.sp < 0 || t.yp < 0) return R3DH_NO(RAD_E_STRIDE);
  t.z = (const unsigned short*)z->data; t.o = (const unsigned short*)o->data;
  t.q = (signed char*)q->data; t.s = (float*)sc->data;
  t.y = y ? (unsigned short*)y->data : nullptr;
  hipLaunchKernelGGL(r3d_gdp_gate_kernel, dim3((unsigned)((t.ng + 3) / 4), (unsigned)T), dim3(128), 0,
                     (hipStream_t)s, t);
  return hipGetLastError() == hipSuccess ? RAD_OK : R3DH_NO(RAD_E_DEVICE);
}
