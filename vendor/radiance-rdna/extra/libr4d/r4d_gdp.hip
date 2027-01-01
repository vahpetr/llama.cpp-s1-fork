// r4d_gdp: NemoChonk's gated DeltaProduct (gdp_update, gdp_chunk) on gfx1201. head_k 128, head_v a
// multiple of 32 up to 128, `householder` Householder steps a token, f32 state [slot, H, V, K].
//
// The math is libref/ref_gdp.cpp's (gdp.md §4-§7); see that file for the recurrence and the
// chunked WY form. Per token: g = -exp(A_log) softplus(a + dt_bias), S *= e^g once, then for each
// step j in order u = beta_j (v_j - S k^_j), S += u k^_j^T, and o = S q^ once, with k^ and q^ L2
// normalised in f32 (eps inside the root) and q^ scaled.
//
// Precision. Both kernels keep the state and every product with it in f32 terms, so they agree
// with libref (all-f32) to summation order, not to FLA's bf16 chunk precision (gdp.md §7, §9):
//
//   gdp_update  plain f32 VALU: four lanes a state row, 32 of its columns in each lane's registers.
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
//               runs over every block at once (r4d_gdp_prep_kernel), and the sequential scan
//               applies Tw and Pt on WMMA with both sides as bf16 pairs (three products; about
//               2^-16 of each term, against the fused kernel's f32 sums). Measured against libref
//               the split form's state error is about twice the fused one's, a fiftieth of the
//               device test's bound (tests/gdp_device_test.cpp).
//
// Rows of the state are independent: row e's update reads only row e and the shared keys. Both
// kernels split head_v into 32-row slices, a workgroup each, recomputing the per-token keys (the
// chunk kernel its Gram matrices) per slice. At NemoChonk's head_v 64 that doubles the key work
// and doubles the workgroups a decode or one-sequence prefill can spread over.
#include <hip/hip_runtime.h>
#include "r4d.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_fwht.h"
#include "r4d_gdn_args.h"
#include "r4d_gdn_wmma.h"
#include "r4d_keyed.h"
#include "r4d_q8.h"

#include <map>
#include <mutex>
#include <tuple>
#include <type_traits>
#include <vector>

#define GKD   128               // head_k, compiled in
#define GVS    32               // state rows a workgroup
#define GVS16  16               // state rows a workgroup (low-N*H scan specialisation)
#define GCL    64               // gdp_chunk's block, in steps
#define GQR    32               // query rows a chunk can hold: 64 steps at householder >= 2
#define GKP   136               // pitch of the bf16 [.][128] LDS rows, in shorts (16-byte rows)
#define GKP16 132               // 8-byte aligned pitch for bank-conflict-free 16-row LDS reads
#define GATP   68               // pitch of the solve's f32 A rows, in floats
#define GWTP   72               // pitch of the bf16 [e][step] W' rows, in shorts
#define GWTP16 68               // 8-byte aligned pitch for bank-conflict-free 16-row LDS reads
#define GMAXN   4               // householder steps a token, at most (ref's GDP_MAX_N)

namespace {

struct GdpArgs {
  const unsigned short *q, *k, *v, *a, *b;
  const float *alog, *dtb;
  float* state;
  const int* sidx;
  const int *cu, *acc, *init;
  unsigned short* o;
  // Optional fused 4-tap causal depthwise conv + SiLU (r4d_gdp_anchor_v64_body<true, ...>):
  // conv_w [conv_dim, 4] bf16, conv_state [cslots, conv_dim, cslen] bf16, conv_idx [N] i32.
  const unsigned short* cw;
  unsigned short* cstate;
  const int* cidx;
  // Optional fused [a | b] linear projection (r4d_gdp_anchor_v64_body<..., true>):
  // in_x [T, K_in] bf16, ab_w [H + H * n, K_in] bf16 (rows 0..H-1: a, rows H..H+H*n-1: b).
  const unsigned short* in_x;
  const unsigned short* ab_w;
  // Optional fused Mamba-2 gated RMSNorm (group 64) + FWHT128 + per-128 int8 quantisation:
  // z_gate [T, H * 64] bf16, o_norm_w [H * 64] f32, o_q [T, H * 64] i8, o_scale [T, H / 2] f32.
  const unsigned short* z_gate;
  const float* o_norm_w;
  signed char* oq;
  float* os;
  unsigned* pair_ctr;
  // 32-bit strides and dimensions (all validated <= INT32_MAX on launch; widened to 64-bit on
  // multi-row/slot multiplies) so kernel argument traffic stays compact in SGPRs.
  int qp, kp, vp, ap, bp, op;        // row pitches, in elements
  int ss0, ss1, slots;               // slot and head strides of the state, in floats
  int is0, is1, iw;                  // state_idx strides and width
  int H, V, n, verify;
  int anchor;                        // state_form anchor: column 0 the anchor, column 3 the records
  float scale, eps, lower;
  int N;                             // sequences (gdp_chunk's prep kernel walks cu)
  int cw_ld;
  int cs0, cs1, cs2;                 // slot, channel, token strides in bf16 elements
  int cslots, cslen;
  int in_xp, ab_wp;                  // row pitches in bf16 elements
  int K_in;
  int ab_aligned;                    // 1 when in_x, ab_w, pitches and K_in allow 16B loads
  int zp, oqp, osp;
  float norm_eps;
  int o_aligned;                     // 1 when o (8B) and oq (4B) allow vectorised loads/stores
};
static_assert(sizeof(GdpArgs) <= RAD_CHAIN_KARG_OFF, "GdpArgs overlaps chain record");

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
// Fast hardware transcendentals for the decode/update path (exp2f + rcpf with one NR step):
// <2 ULP in f32 (0-1 ULP after bf16 rounding), NaN/underflow-safe across saturated logits.
__device__ __forceinline__ float gdp_expf(float x) {
  return ex2(x * 1.4426950408889634074f);
}
__device__ __forceinline__ float gdp_sigmoidf(float x) {
  const float e = ex2(-x * 1.4426950408889634074f);
  const float d = 1.0f + e;
  const float r = __builtin_amdgcn_rcpf(d);
  return r == 0.0f ? 0.0f : r * __builtin_fmaf(-d, r, 2.0f);
}
__device__ __forceinline__ float gdp_siluf(float z) { return z * gdp_sigmoidf(z); }
// x / n for the householder counts 1..4 and x < 2^31, without the 64-bit division `long / int`
// compiles to (a hundred VALU instructions; every step's address needs one). 0xAAAAAAAB / 2^33
// is the exact reciprocal of 3 over 32-bit x.
__device__ __forceinline__ int divn(int x, int n) {
  return n == 3 ? (int)(__umulhi((unsigned)x, 0xAAAAAAABu) >> 1) : x >> (n >> 1);
}
template <int HN>
__device__ __forceinline__ int divn_c(int x) {
  if constexpr (HN == 3) return (int)(__umulhi((unsigned)x, 0xAAAAAAABu) >> 1);
  else if constexpr (HN == 2) return x >> 1;
  else return x >> 2;
}
template <int HN>
__device__ __forceinline__ int gdp_divn(int x, int n) {
  if constexpr (HN > 0) return divn_c<HN>(x);
  else return divn(x, n);
}
__device__ __forceinline__ float wave_sum(float x) { return r4d_wave_sum(x); }

template <int ROWL>
__device__ __forceinline__ float gdp_row_sum(float v) {
  if constexpr (ROWL >= 2) v = r4d_dpp_xor_add<0x161>(v);
  if constexpr (ROWL >= 4) v = r4d_dpp_xor_add<0x162>(v);
  if constexpr (ROWL >= 8) v = r4d_dpp_xor_add<0x164>(v);
  if constexpr (ROWL >= 16) v = r4d_dpp_xor_add<0x168>(v);
  return v;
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

// One Householder step on a state row's 32 columns, streaming `kj` from LDS two float4s at a time
// so `kk[8]` (32 VGPRs) is never live alongside `S[32]`.
__device__ __forceinline__ void gdp_step_row(float S[32], const float* kj, int part, float vj, float bt) {
  float p0 = 0.f, p1 = 0.f;
#pragma unroll
  for (int m = 0; m < 8; m += 2) {
    const float4 k0 = *(const float4*)(kj + 4 * (part + 4 * m));
    const float4 k1 = *(const float4*)(kj + 4 * (part + 4 * m + 4));
    p0 = __builtin_fmaf(S[4 * m],     k0.x, p0);
    p0 = __builtin_fmaf(S[4 * m + 1], k0.y, p0);
    p0 = __builtin_fmaf(S[4 * m + 2], k0.z, p0);
    p0 = __builtin_fmaf(S[4 * m + 3], k0.w, p0);
    p1 = __builtin_fmaf(S[4 * m + 4], k1.x, p1);
    p1 = __builtin_fmaf(S[4 * m + 5], k1.y, p1);
    p1 = __builtin_fmaf(S[4 * m + 6], k1.z, p1);
    p1 = __builtin_fmaf(S[4 * m + 7], k1.w, p1);
  }
  float pred = r4d_xor_sum<UROWL>(p0 + p1);
  const float u = bt * (vj - pred);
#pragma unroll
  for (int m = 0; m < 8; m += 2) {
    const float4 k0 = *(const float4*)(kj + 4 * (part + 4 * m));
    const float4 k1 = *(const float4*)(kj + 4 * (part + 4 * m + 4));
    S[4 * m]     = __builtin_fmaf(u, k0.x, S[4 * m]);
    S[4 * m + 1] = __builtin_fmaf(u, k0.y, S[4 * m + 1]);
    S[4 * m + 2] = __builtin_fmaf(u, k0.z, S[4 * m + 2]);
    S[4 * m + 3] = __builtin_fmaf(u, k0.w, S[4 * m + 3]);
    S[4 * m + 4] = __builtin_fmaf(u, k1.x, S[4 * m + 4]);
    S[4 * m + 5] = __builtin_fmaf(u, k1.y, S[4 * m + 5]);
    S[4 * m + 6] = __builtin_fmaf(u, k1.z, S[4 * m + 6]);
    S[4 * m + 7] = __builtin_fmaf(u, k1.w, S[4 * m + 7]);
  }
}

__device__ __forceinline__ void r4d_gdp_update_body(GdpArgs g) {
  __shared__ float kn[GMAXN + 1][GKD];          // the n keys, then the query (scaled)
  const int sl = blockIdx.x, h = blockIdx.y, s = blockIdx.z, tid = threadIdx.x;
  const int part = tid & (UROWL - 1), e = sl * GVS + (tid >> 2), w = tid >> 5, lane = tid & 31;
  const int b0 = g.cu[s], e0 = g.cu[s + 1];
  if (e0 <= b0) return;
  const int na = g.acc ? g.acc[s] : 1;
  /* The anchor form reads its committed state at column 0 whatever the window; its records go to
   * column 3's block (r4d_gdp_replay_kernel reads the previous step's). */
  const int rcol = g.verify && !g.anchor ? na - 1 : 0;
  if (rcol < 0 || rcol >= g.iw) return;
  const int read = g.sidx[(long)s * g.is0 + (long)rcol * g.is1];
  const int fac = g.anchor ? g.sidx[(long)s * g.is0 + 3L * g.is1] : -1;
  unsigned short* o_head = g.o + (long)h * g.V;
  if (read < 0 || (g.anchor && fac < 0)) {
    if (part == 0)
      for (int t = b0; t < e0; ++t) o_head[(long)t * g.op + e] = 0;
    return;
  }
  if (read >= g.slots || fac >= g.slots || (g.anchor && read == fac)) return;
  const bool warm = !g.init || g.init[s] != 0;
  const int n = g.n;
  /* A record a token: [g | per step: k^ (GKD), v (V), beta] over the head's V * GKD floats. */
  const int R = 1 + n * (GKD + g.V + 1);
  const int row_off = e * GKD + 4 * part;
  float S[32];
  const float neg_ea = -expf(g.alog[h]), dtb = g.dtb[h];
  for (int t = b0; t < e0; ++t) {
    // The row's own scalars first, so their latency hides behind the normalisation.
    const unsigned short* v_base = g.v + (long)t * g.vp + (long)h * n * g.V;
    const unsigned short* b_base = g.b + (long)t * g.bp + h * n;
    float vv[GMAXN], bt[GMAXN];
#pragma unroll
    for (int j = 0; j < GMAXN; ++j) {
      vv[j] = j < n ? bf16w_lo(ldg_u16(v_base + j * g.V + e)) : 0.f;
      bt[j] = j < n ? gdp_sigmoidf(bf16w_lo(ldg_u16(b_base + j))) : 0.f;
    }
    const float ax = bf16w_lo(ldg_u16(g.a + (long)t * g.ap + h));
    // The wave's (at most two) key or query vectors, issued before the state's first load: at a
    // decode step the state's address waits on the slot lookup, and these need only cu.
    const int z0 = w, z1 = w + (UTHR / 32);
    uint2 kq0 = make_uint2(0u, 0u), kq1 = make_uint2(0u, 0u);
    if (z0 <= n) {
      const unsigned short* src = z0 < n ? g.k + (long)t * g.kp + (long)(h * n + z0) * GKD
                                         : g.q + (long)t * g.qp + (long)h * GKD;
      kq0 = *(const uint2*)(src + lane * 4);
    }
    if (z1 <= n) {
      const unsigned short* src = z1 < n ? g.k + (long)t * g.kp + (long)(h * n + z1) * GKD
                                         : g.q + (long)t * g.qp + (long)h * GKD;
      kq1 = *(const uint2*)(src + lane * 4);
    }
    if (t == b0) {
      const float* sh = g.state + (long)read * g.ss0 + (long)h * g.ss1;
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        const float4 x = warm ? *(const float4*)(sh + row_off + 16 * m)
                              : make_float4(0.f, 0.f, 0.f, 0.f);
        S[4 * m] = x.x; S[4 * m + 1] = x.y; S[4 * m + 2] = x.z; S[4 * m + 3] = x.w;
      }
    }
    // ---- the token's keys and query, normalised in f32, into LDS: vector z by wave z % 4
    auto norm_vec = [&](int z, uint2 wv) __attribute__((always_inline)) {
      const float x0 = bf16w_lo(wv.x), x1 = bf16w_hi(wv.x);
      const float x2 = bf16w_lo(wv.y), x3 = bf16w_hi(wv.y);
      const float ss = wave_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
      const float r = (z < n ? 1.0f : g.scale) * rsqrtf(ss + g.eps);
      *(float4*)&kn[z][lane * 4] = make_float4(x0 * r, x1 * r, x2 * r, x3 * r);
    };
    if (z0 <= n) norm_vec(z0, kq0);
    if (z1 <= n) norm_vec(z1, kq1);
    lds_barrier();
    // ---- decay once, then the steps in order
    const float gdec = fmaxf(neg_ea * softplus20(ax + dtb), g.lower);
    const float alpha = gdp_expf(gdec);
#pragma unroll
    for (int d = 0; d < 32; ++d) S[d] *= alpha;
    for (int j = 0; j < n; ++j)
      gdp_step_row(S, kn[j], part, vv[j], bt[j]);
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
      const float o = r4d_xor_sum<UROWL>(p0 + p1);
      if (part == 0) o_head[(long)t * g.op + e] = bf_rne(o);
    }
    // ---- anchor: this token's record, the replay's input on the next step (block-disjoint: the
    // shared fields from slice 0, each row's v from its own slice)
    if (g.anchor) {
      if ((long)(t - b0 + 1) * R <= (long)g.V * GKD) {
        float* rb = g.state + (long)fac * g.ss0 + (long)h * g.ss1 + (long)(t - b0) * R;
        if (sl == 0 && tid == 0) rb[0] = gdec;
        for (int j = 0; j < n; ++j) {
          float* kb = rb + 1 + j * (GKD + g.V + 1);
          if (sl == 0)
            for (int d = tid; d < GKD; d += UTHR) kb[d] = kn[j][d];
          if (sl == 0 && tid == 0) kb[GKD + g.V] = bt[j];
          if (part == 0) kb[GKD + e] = vv[j];
        }
      }
    }
    // ---- verify: every candidate's state to its own column; prefill: the last token's to col 0
    const int wcol = g.verify ? t - b0 : 0;
    if (!g.anchor && (g.verify || t + 1 == e0) && wcol < g.iw) {
      const int wr = g.sidx[(long)s * g.is0 + (long)wcol * g.is1];
      if (wr >= 0 && wr < g.slots) {
        float* sh = g.state + (long)wr * g.ss0 + (long)h * g.ss1;
#pragma unroll
        for (int m = 0; m < 8; ++m)
          *(float4*)(sh + row_off + 16 * m) =
              make_float4(S[4 * m], S[4 * m + 1], S[4 * m + 2], S[4 * m + 3]);
      }
    }
    if (t + 1 < e0) lds_barrier();               // the next token's keys overwrite kn
  }
}

template <class CH>
__global__ __launch_bounds__(UTHR) void r4d_gdp_update_kernel(GdpArgs g) {
  if (CH::on) r4d_chain_wait();
  r4d_gdp_update_body(g);
  if (CH::on) r4d_chain_done();
}

// =============================================================================== gdp_update, anchor
//
// The anchor form's replay (libref's anchor_head), one workgroup a (32-row slice, head, sequence) as
// the update kernel. The committed state is the anchor (state_idx column 0): replayed onto it are the
// previous step's first num_accepted records, each a token's whole update, and the result is written
// back to the anchor, so the token kernel starts from the state before this step's tokens. A cold
// slot starts from zero and replays nothing; its factor block is zero, so the write is zero too.
//
// For V != 64 this runs as a separate launch ahead of r4d_gdp_update_kernel because multiple slices
// share the head's factor block. For V == 64, r4d_gdp_anchor_v64_kernel below fuses both phases into
// one 256-thread workgroup covering all 64 rows, keeping S in registers across replay and update.
__device__ __forceinline__ void r4d_gdp_replay_body(GdpArgs g) {
  __shared__ float kn[GMAXN][GKD];              // all n keys of one replayed token, staged for the slice
  const int sl = blockIdx.x, h = blockIdx.y, s = blockIdx.z, tid = threadIdx.x;
  const int part = tid & (UROWL - 1), e = sl * GVS + (tid >> 2);
  const int b0 = g.cu[s], e0 = g.cu[s + 1];
  if (e0 <= b0) return;
  const int anc = g.sidx[(long)s * g.is0], fac = g.sidx[(long)s * g.is0 + 3L * g.is1];
  if (anc < 0 || anc >= g.slots || fac < 0 || fac >= g.slots || anc == fac) return;
  const bool warm = !g.init || g.init[s] != 0;
  const int n = g.n, R = 1 + n * (GKD + g.V + 1);
  const int max_rec = (int)((long)g.V * GKD / R);
  int na = g.acc ? g.acc[s] : 1;
  if (na < 0) na = 0;
  if (na > max_rec) na = max_rec;
  const int row_off = e * GKD + 4 * part;
  float* a_head = g.state + (long)anc * g.ss0 + (long)h * g.ss1;
  float S[32];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const float4 x = warm ? *(const float4*)(a_head + row_off + 16 * m)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
    S[4 * m] = x.x; S[4 * m + 1] = x.y; S[4 * m + 2] = x.z; S[4 * m + 3] = x.w;
  }
  if (warm) {
    const float* fb = g.state + (long)fac * g.ss0 + (long)h * g.ss1;
    for (int i = 0; i < na; ++i) {
      const float* rb = fb + (long)i * R;
      const float alpha = gdp_expf(rb[0]);
      float vj[GMAXN], bt[GMAXN];
#pragma unroll
      for (int j = 0; j < GMAXN; ++j) {
        if (j < n) {
          const float* kb = rb + 1 + j * (GKD + g.V + 1);
          kn[j][tid] = kb[tid];                 // UTHR == GKD: one key element a thread
          vj[j] = kb[GKD + e];
          bt[j] = kb[GKD + g.V];
        }
      }
      lds_barrier();
#pragma unroll
      for (int d = 0; d < 32; ++d) S[d] *= alpha;
      for (int j = 0; j < n; ++j)
        gdp_step_row(S, kn[j], part, vj[j], bt[j]);
      if (i + 1 < na) lds_barrier();             // the next token's keys overwrite kn
    }
  }
#pragma unroll
  for (int m = 0; m < 8; ++m)
    *(float4*)(a_head + row_off + 16 * m) =
        make_float4(S[4 * m], S[4 * m + 1], S[4 * m + 2], S[4 * m + 3]);
}

template <class CH>
__global__ __launch_bounds__(UTHR) void r4d_gdp_replay_kernel(GdpArgs g) {
  if (CH::on) r4d_chain_wait();
  r4d_gdp_replay_body(g);
  if (CH::on) r4d_chain_done();
}

// One Householder step over an f32 key in LDS (used for anchor replay). Loads the lane's slice of
// `kj` once into registers and closes the row dot via DPP without touching the LDS crossbar.
template <int COLS, int ROWL>
__device__ __forceinline__ void gdp_step_row_f32(float S[COLS], const float* kj, int part,
                                                 float vj, float bt) {
  constexpr int F4 = COLS / 4;
  float kk[COLS];
  float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
  for (int m = 0; m < F4; ++m) {
    const float4 k0 = *(const float4*)(kj + 4 * (part + ROWL * m));
    kk[4 * m + 0] = k0.x;
    kk[4 * m + 1] = k0.y;
    kk[4 * m + 2] = k0.z;
    kk[4 * m + 3] = k0.w;
    p0 = __builtin_fmaf(S[4 * m + 0], k0.x, p0);
    p1 = __builtin_fmaf(S[4 * m + 1], k0.y, p1);
    p2 = __builtin_fmaf(S[4 * m + 2], k0.z, p2);
    p3 = __builtin_fmaf(S[4 * m + 3], k0.w, p3);
  }
  const float pred = gdp_row_sum<ROWL>((p0 + p1) + (p2 + p3));
  const float u = bt * (vj - pred);
#pragma unroll
  for (int m = 0; m < F4; ++m) {
    S[4 * m + 0] = __builtin_fmaf(u, kk[4 * m + 0], S[4 * m + 0]);
    S[4 * m + 1] = __builtin_fmaf(u, kk[4 * m + 1], S[4 * m + 1]);
    S[4 * m + 2] = __builtin_fmaf(u, kk[4 * m + 2], S[4 * m + 2]);
    S[4 * m + 3] = __builtin_fmaf(u, kk[4 * m + 3], S[4 * m + 3]);
  }
}

// One Householder step over an unnormalised bf16 key in LDS with L2 reciprocal `rj` factored onto
// the scalar dot and rank-1 scale. Keeps the packed bf16 pairs in 16 VGPRs across the dot and
// rank-1 update so each key is read from LDS once without holding 32 widened floats live.
template <int COLS, int ROWL>
__device__ __forceinline__ void gdp_step_row_bf16(float S[COLS], const unsigned short* kj,
                                                  float rj, int part, float vj, float bt) {
  constexpr int F4 = COLS / 4;
  uint32_t kx[F4], ky[F4];
  float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
  for (int m = 0; m < F4; ++m) {
    const uint2 raw = *(const uint2*)(kj + 4 * (part + ROWL * m));
    kx[m] = raw.x;
    ky[m] = raw.y;
    p0 = __builtin_fmaf(S[4 * m + 0], bf16w_lo(raw.x), p0);
    p1 = __builtin_fmaf(S[4 * m + 1], bf16w_hi(raw.x), p1);
    p2 = __builtin_fmaf(S[4 * m + 2], bf16w_lo(raw.y), p2);
    p3 = __builtin_fmaf(S[4 * m + 3], bf16w_hi(raw.y), p3);
  }
  const float pred = rj * gdp_row_sum<ROWL>((p0 + p1) + (p2 + p3));
  const float ur = (bt * (vj - pred)) * rj;
#pragma unroll
  for (int m = 0; m < F4; ++m) {
    S[4 * m + 0] = __builtin_fmaf(ur, bf16w_lo(kx[m]), S[4 * m + 0]);
    S[4 * m + 1] = __builtin_fmaf(ur, bf16w_hi(kx[m]), S[4 * m + 1]);
    S[4 * m + 2] = __builtin_fmaf(ur, bf16w_lo(ky[m]), S[4 * m + 2]);
    S[4 * m + 3] = __builtin_fmaf(ur, bf16w_hi(ky[m]), S[4 * m + 3]);
  }
}

// Shared memory layout for r4d_gdp_anchor_v64_body: ab_tmp, rep, and upd occupy disjoint regions
// so all three cold global read phases (FUSE_AB, anchor replay staging, and FUSE_CONV + L2 norm)
// execute before a single lds_barrier(). Total LDS stays strictly <= 32 KiB (23.4 KiB for HN=3,
// THR=512; 22.7 KiB for HN=3, THR=256) so chain_room never trips large_lds_inflight and up to
// 4-5 workgroups fit per WGP.
template <bool FUSE_CONV, bool FUSE_AB, int THR, int HN>
struct alignas(16) AnchorSmem {
  static constexpr int kRows = 64;
  static constexpr int kWaves = THR / 32;
  static constexpr int kMaxN = (HN > 0) ? HN : GMAXN;
  static constexpr int kChunk = 6;
  static constexpr int kRepChunk = 5;
  static constexpr int kAbBatch = 6;
  static constexpr int kMaxAbTok = 48;

  int s_flag;
  float s_gdec[FUSE_AB ? kMaxAbTok : 1];
  float s_alpha[FUSE_AB ? kMaxAbTok : 1];
  float s_bt[FUSE_AB ? kMaxAbTok : 1][kMaxN];
  alignas(16) float ab_tmp[FUSE_AB ? kAbBatch : 1][FUSE_AB ? (1 + kMaxN) : 1][FUSE_AB ? kWaves : 1];

  struct alignas(16) {
    alignas(16) float kn[kRepChunk][kMaxN][GKD];
    float vv[kRepChunk][kMaxN][kRows];
    float alpha[kRepChunk];
    float bt[kRepChunk][kMaxN];
  } rep;

  struct alignas(16) {
    alignas(16) unsigned short kq[kChunk][kMaxN + 1][GKD];
    unsigned short vv[kChunk][kMaxN][kRows];
    unsigned short o_raw[kChunk][kRows];
    float r[kChunk][kMaxN + 1];
    float gdec[FUSE_AB ? 1 : kChunk];
    float alpha[FUSE_AB ? 1 : kChunk];
    float bt[FUSE_AB ? 1 : kChunk][kMaxN];
  } upd;
};

// Non-hoistable addrspace(4) handle to the single GdpArgs kernel parameter at kernarg offset 0.
// Used across r4d_gdp_anchor_v64_body's sub-phases so LICM does not hoard all four fused phases'
// pointers and strides simultaneously in SGPRs across loops; each sub-phase reloads from scalar L1.
typedef const __attribute__((address_space(4))) GdpArgs GdpArgsKarg;
using GdpKarg = GdpArgsKarg*;
__device__ __forceinline__ GdpKarg gdp_karg() {
  GdpKarg p = (GdpKarg)__builtin_amdgcn_kernarg_segment_ptr();
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("" : "+s"(p));
#endif
  return p;
}

// Fused anchor replay + token update (+ optional depthwise conv, [a|b] linear, gated RMSNorm +
// FWHT128 int8 quant) for head_v == 64.
//
// Each (head, sequence) is served by one workgroup of THR threads (256 = 8 waves, 4 lanes/row,
// S[32]; or 512 = 16 waves, 8 lanes/row, S[16] at low N * H to double per-SIMD concurrency and
// halve per-lane state/recurrence work while keeping total waves inside chain_room).
//
// Disjoint LDS buffers let the initial [a|b] dot, anchor replay staging, and single-pass 1-wave-
// per-vector conv + direct L2 norm all issue ahead of a single barrier (and at THR=512, S[16]
// streams in parallel with all three).
template <bool FUSE_CONV, bool FUSE_AB, bool FUSE_GATE, int THR, int HN>
__device__ __forceinline__ void r4d_gdp_anchor_v64_body(GdpArgs g) {
  static_assert(THR == 256 || THR == 512, "256 or 512 threads");
  static_assert(HN == 0 || HN == 3, "generic or specialized HN=3");
  using Smem = AnchorSmem<FUSE_CONV, FUSE_AB, THR, HN>;
  static_assert(sizeof(Smem) <= 32768, "AnchorSmem exceeds 32 KiB LDS budget");
  constexpr int kRows = Smem::kRows;
  constexpr int kRowsShift = 6;
  constexpr int kWaves = Smem::kWaves;
  constexpr int kRowL = THR / kRows;
  constexpr int kRowLShift = (kRowL == 8) ? 3 : 2;
  constexpr int kCols = GKD / kRowL;
  constexpr int kF4 = kCols / 4;
  constexpr int kKGrp = THR / GKD;
  constexpr int kMaxN = Smem::kMaxN;
  constexpr int kChunk = Smem::kChunk;
  constexpr int kRepChunk = Smem::kRepChunk;
  constexpr int kAbBatch = Smem::kAbBatch;
  constexpr int kMaxAbTok = Smem::kMaxAbTok;

  __shared__ Smem sm;

  const unsigned nh = blockIdx.x;
  if (nh >= (unsigned)g.N * (unsigned)g.H) return;
  const int s = (int)(nh / (unsigned)g.H);
  const int h = (int)(nh - (unsigned)s * (unsigned)g.H);
  const int tid = (int)threadIdx.x;
  const int part = tid & (kRowL - 1), e = tid >> kRowLShift;
  const int w = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int kd = tid & (GKD - 1), kh = w >> 2;

  const int b0 = g.cu[s], e0 = g.cu[s + 1];
  const int len = e0 - b0;
  if (len <= 0 || g.iw < (g.anchor ? 4 : 1)) return;
  const int rcol = (g.verify && !g.anchor && g.acc) ? g.acc[s] - 1 : 0;
  if (rcol < 0 || rcol >= g.iw) return;
  const int anc = g.sidx[(long)s * g.is0 + (long)rcol * g.is1];
  const int fac = g.anchor ? g.sidx[(long)s * g.is0 + 3L * g.is1] : 0;
  const int cslot = FUSE_CONV ? (g.cidx ? g.cidx[s] : s) : 0;
  const bool dead = anc < 0 || (g.anchor && fac < 0) || (FUSE_CONV && cslot < 0);
  [[maybe_unused]] int coff = 0;
  if (!dead) {
    bool bad = anc >= g.slots || (g.anchor && (fac >= g.slots || anc == fac)) ||
               (FUSE_CONV && cslot >= g.cslots);
    if constexpr (FUSE_CONV) {
      coff = g.acc ? g.acc[s] - 1 : 0;
      bad = bad || coff < 0 || coff > g.cslen - 3;
    }
    if constexpr (FUSE_AB) {
      bad = bad || len > kMaxAbTok;
    }
    if (bad) return;
  }

  if (dead) {
    const GdpKarg kd0 = gdp_karg();
    for (int idx = tid; idx < len * 64; idx += THR)
      kd0->o[(long)(b0 + (idx >> 6)) * kd0->op + (long)h * 64 + (idx & 63)] = 0;
  } else {
    const int n = (HN > 0) ? HN : g.n;
    const int ct0 = len < kChunk ? len : kChunk;
    const GdpKarg k0 = gdp_karg();
    const bool warm = !k0->init || k0->init[s] != 0;
    const int R = 1 + n * (GKD + 64 + 1);
    const int max_rec = (int)((long)64 * GKD / R);
    int na = k0->anchor ? (k0->acc ? k0->acc[s] : 1) : 0;
    if (na < 0) na = 0;
    if (na > max_rec) na = max_rec;
    const bool do_replay = k0->anchor && warm && na > 0;
    const int rc0 = do_replay ? (na < kRepChunk ? na : kRepChunk) : 0;

    float S[kCols];
    auto load_S = [&]() __attribute__((always_inline)) {
      const GdpKarg ks = gdp_karg();
      const float* arow = ks->state + (long)anc * ks->ss0 + (long)h * ks->ss1 + (long)e * GKD;
#pragma unroll
      for (int m = 0; m < kF4; ++m) {
        const float4 x = warm ? *(const float4*)(arow + 4 * (part + kRowL * m))
                              : make_float4(0.f, 0.f, 0.f, 0.f);
        S[4 * m + 0] = x.x; S[4 * m + 1] = x.y; S[4 * m + 2] = x.z; S[4 * m + 3] = x.w;
      }
    };

    // At THR=512, S[16] is only 16 VGPRs, so issue state loads first to overlap HBM streaming
    // with FUSE_AB, replay staging, and FUSE_CONV. At THR=256, load S[32] right after FUSE_AB.
    if constexpr (THR == 512) load_S();

    // ---- Super-Phase 1a: FUSE_AB wave-dot pass for tokens [0, min(len, kAbBatch))
    // All THR threads sweep K_in together so ab_w is read once (at THR=512, K_in=3072: 1 pass).
    if constexpr (FUSE_AB) {
      const GdpKarg k1 = gdp_karg();
      const int ab0 = len < kAbBatch ? len : kAbBatch;
      const unsigned short* wa = k1->ab_w + (long)h * k1->ab_wp;
      const unsigned short* wb0 = k1->ab_w + (long)(k1->H + h * n) * k1->ab_wp;
      if (ab0 == 1) {
        const unsigned short* x_row = k1->in_x + (long)b0 * k1->in_xp;
        if (k1->ab_aligned && w * 32 * 8 >= k1->K_in) {
          if (lane == 0) {
#pragma unroll
            for (int r = 0; r <= kMaxN; ++r)
              if (HN > 0 || r <= n) sm.ab_tmp[0][r][w] = 0.f;
          }
        } else {
          float acc1[1 + kMaxN];
#pragma unroll
          for (int r = 0; r <= kMaxN; ++r) acc1[r] = 0.f;
          if (k1->ab_aligned) {
            for (int k = tid * 8; k < k1->K_in; k += THR * 8) {
              const r4d_u32x4 xv = *(const r4d_u32x4*)(x_row + k);
              r4d_u32x4 wv[1 + kMaxN];
              wv[0] = *(const r4d_u32x4*)(wa + k);
#pragma unroll
              for (int j = 0; j < kMaxN; ++j)
                wv[1 + j] = (HN > 0 || j < n)
                                ? *(const r4d_u32x4*)(wb0 + (long)j * k1->ab_wp + k)
                                : r4d_u32x4{ 0u, 0u, 0u, 0u };
              const float xf0 = bf16w_lo(xv[0]), xf1 = bf16w_hi(xv[0]);
              const float xf2 = bf16w_lo(xv[1]), xf3 = bf16w_hi(xv[1]);
              const float xf4 = bf16w_lo(xv[2]), xf5 = bf16w_hi(xv[2]);
              const float xf6 = bf16w_lo(xv[3]), xf7 = bf16w_hi(xv[3]);
#pragma unroll
              for (int r = 0; r <= kMaxN; ++r) {
                if (HN > 0 || r <= n) {
                  float p0 = __builtin_fmaf(xf0, bf16w_lo(wv[r][0]), acc1[r]);
                  float p1 = xf1 * bf16w_hi(wv[r][0]);
                  p0 = __builtin_fmaf(xf2, bf16w_lo(wv[r][1]), p0);
                  p1 = __builtin_fmaf(xf3, bf16w_hi(wv[r][1]), p1);
                  p0 = __builtin_fmaf(xf4, bf16w_lo(wv[r][2]), p0);
                  p1 = __builtin_fmaf(xf5, bf16w_hi(wv[r][2]), p1);
                  p0 = __builtin_fmaf(xf6, bf16w_lo(wv[r][3]), p0);
                  p1 = __builtin_fmaf(xf7, bf16w_hi(wv[r][3]), p1);
                  acc1[r] = p0 + p1;
                }
              }
            }
          } else {
            for (int k = tid; k < k1->K_in; k += THR) {
              const float xv = bf16w_lo(ldg_u16(x_row + k));
              acc1[0] = __builtin_fmaf(xv, bf16w_lo(ldg_u16(wa + k)), acc1[0]);
#pragma unroll
              for (int j = 0; j < kMaxN; ++j)
                if (HN > 0 || j < n)
                  acc1[1 + j] = __builtin_fmaf(
                      xv, bf16w_lo(ldg_u16(wb0 + (long)j * k1->ab_wp + k)), acc1[1 + j]);
            }
          }
#pragma unroll
          for (int r = 0; r <= kMaxN; ++r) {
            if (HN > 0 || r <= n) {
              const float ws = r4d_wave_sum(acc1[r]);
              if (lane == 0) sm.ab_tmp[0][r][w] = ws;
            }
          }
        }
      } else {
        const unsigned short* x_base = k1->in_x + (long)b0 * k1->in_xp;
        if (k1->ab_aligned && w * 32 * 8 >= k1->K_in) {
          if (lane == 0) {
#pragma unroll
            for (int c = 0; c < kAbBatch; ++c)
              if (c < ab0) {
#pragma unroll
                for (int r = 0; r <= kMaxN; ++r)
                  if (HN > 0 || r <= n) sm.ab_tmp[c][r][w] = 0.f;
              }
          }
        } else {
          float acc[kAbBatch][1 + kMaxN];
#pragma unroll
          for (int c = 0; c < kAbBatch; ++c)
#pragma unroll
            for (int r = 0; r <= kMaxN; ++r) acc[c][r] = 0.f;
          if (k1->ab_aligned) {
            for (int k = tid * 8; k < k1->K_in; k += THR * 8) {
              r4d_u32x4 xv[kAbBatch];
#pragma unroll
              for (int c = 0; c < kAbBatch; ++c)
                xv[c] = c < ab0 ? *(const r4d_u32x4*)(x_base + (long)c * k1->in_xp + k)
                                : r4d_u32x4{ 0u, 0u, 0u, 0u };
              r4d_u32x4 wv[1 + kMaxN];
              wv[0] = *(const r4d_u32x4*)(wa + k);
#pragma unroll
              for (int j = 0; j < kMaxN; ++j)
                wv[1 + j] = (HN > 0 || j < n)
                                ? *(const r4d_u32x4*)(wb0 + (long)j * k1->ab_wp + k)
                                : r4d_u32x4{ 0u, 0u, 0u, 0u };
#pragma unroll
              for (int c = 0; c < kAbBatch; ++c) {
                if (c < ab0) {
                  const float xf0 = bf16w_lo(xv[c][0]), xf1 = bf16w_hi(xv[c][0]);
                  const float xf2 = bf16w_lo(xv[c][1]), xf3 = bf16w_hi(xv[c][1]);
                  const float xf4 = bf16w_lo(xv[c][2]), xf5 = bf16w_hi(xv[c][2]);
                  const float xf6 = bf16w_lo(xv[c][3]), xf7 = bf16w_hi(xv[c][3]);
#pragma unroll
                  for (int r = 0; r <= kMaxN; ++r) {
                    if (HN > 0 || r <= n) {
                      float p0 = __builtin_fmaf(xf0, bf16w_lo(wv[r][0]), acc[c][r]);
                      float p1 = xf1 * bf16w_hi(wv[r][0]);
                      p0 = __builtin_fmaf(xf2, bf16w_lo(wv[r][1]), p0);
                      p1 = __builtin_fmaf(xf3, bf16w_hi(wv[r][1]), p1);
                      p0 = __builtin_fmaf(xf4, bf16w_lo(wv[r][2]), p0);
                      p1 = __builtin_fmaf(xf5, bf16w_hi(wv[r][2]), p1);
                      p0 = __builtin_fmaf(xf6, bf16w_lo(wv[r][3]), p0);
                      p1 = __builtin_fmaf(xf7, bf16w_hi(wv[r][3]), p1);
                      acc[c][r] = p0 + p1;
                    }
                  }
                }
              }
            }
          } else {
            for (int k = tid; k < k1->K_in; k += THR) {
              float xv[kAbBatch];
#pragma unroll
              for (int c = 0; c < kAbBatch; ++c)
                xv[c] = c < ab0 ? bf16w_lo(ldg_u16(x_base + (long)c * k1->in_xp + k)) : 0.f;
              const float w0 = bf16w_lo(ldg_u16(wa + k));
#pragma unroll
              for (int c = 0; c < kAbBatch; ++c)
                if (c < ab0) acc[c][0] = __builtin_fmaf(xv[c], w0, acc[c][0]);
#pragma unroll
              for (int j = 0; j < kMaxN; ++j) {
                if (HN > 0 || j < n) {
                  const float wj = bf16w_lo(ldg_u16(wb0 + (long)j * k1->ab_wp + k));
#pragma unroll
                  for (int c = 0; c < kAbBatch; ++c)
                    if (c < ab0) acc[c][1 + j] = __builtin_fmaf(xv[c], wj, acc[c][1 + j]);
                }
              }
            }
          }
#pragma unroll
          for (int c = 0; c < kAbBatch; ++c) {
            if (c < ab0) {
#pragma unroll
              for (int r = 0; r <= kMaxN; ++r) {
                if (HN > 0 || r <= n) {
                  const float ws = r4d_wave_sum(acc[c][r]);
                  if (lane == 0) sm.ab_tmp[c][r][w] = ws;
                }
              }
            }
          }
        }
      }
    }

    if constexpr (THR == 256) load_S();

    // ---- Helper: stage replay records [i0, i0 + rc) into sm.rep
    auto stage_rep = [&](int i0, int rc) __attribute__((always_inline)) {
      const GdpKarg krp = gdp_karg();
      const float* fb = krp->state + (long)fac * krp->ss0 + (long)h * krp->ss1;
      const int total_k = rc * n;
      for (int idx = kh; idx < total_k; idx += kKGrp) {
        const int ci = gdp_divn<HN>(idx, n), j = idx - ci * n;
        const float* kb = fb + (long)(i0 + ci) * R + 1 + (long)j * (GKD + 64 + 1);
        sm.rep.kn[ci][j][kd] = kb[kd];
      }
      const int total_vv = total_k * kRows;
      for (int idx = tid; idx < total_vv; idx += THR) {
        const int el = idx & (kRows - 1);
        const int cj = idx >> kRowsShift;
        const int ci = gdp_divn<HN>(cj, n), j = cj - ci * n;
        const float* kb = fb + (long)(i0 + ci) * R + 1 + (long)j * (GKD + 64 + 1);
        sm.rep.vv[ci][j][el] = kb[GKD + el];
      }
      if (tid < rc) sm.rep.alpha[tid] = gdp_expf(fb[(long)(i0 + tid) * R]);
      if (tid < total_k) {
        const int ci = gdp_divn<HN>(tid, n), j = tid - ci * n;
        sm.rep.bt[ci][j] = fb[(long)(i0 + ci) * R + 1 + (long)j * (GKD + 64 + 1) + GKD + 64];
      }
    };

    // ---- Helper: stage token chunk [t0, t0 + ct) into sm.upd (1-pass FUSE_CONV + direct L2 norm)
    auto stage_upd = [&](int t0, int ct) __attribute__((always_inline)) {
      if constexpr (FUSE_CONV) {
        // Waves 0..n each own one 128-ch q/k vector (4 consecutive channels/lane -> uint2 loads,
        // direct wave L2 norm into sm.upd.r with no extra barrier). Remaining waves own the n
        // 64-ch v vectors in parallel (2 waves/vector at THR=512; 1 wave/vector at THR=256).
        if (w <= n) {
          const GdpKarg kq = gdp_karg();
          const bool has_acc = kq->acc != nullptr;
          const int q_dim = kq->H * GKD;
          const int v_idx = w;
          const int d0 = lane * 4;
          const int qk_ch0 = (v_idx < n ? (q_dim + (h * n + v_idx) * GKD) : (h * GKD)) + d0;
          const uint2 cw0 = *(const uint2*)(kq->cw + (long)(qk_ch0 + 0) * kq->cw_ld);
          const uint2 cw1 = *(const uint2*)(kq->cw + (long)(qk_ch0 + 1) * kq->cw_ld);
          const uint2 cw2 = *(const uint2*)(kq->cw + (long)(qk_ch0 + 2) * kq->cw_ld);
          const uint2 cw3 = *(const uint2*)(kq->cw + (long)(qk_ch0 + 3) * kq->cw_ld);
          unsigned short* cs0 = kq->cstate + (long)cslot * kq->cs0 + (long)qk_ch0 * kq->cs1;
          const int cs1 = kq->cs1, cs2 = kq->cs2;
          const int qk_pitch = (v_idx < n) ? kq->kp : kq->qp;
          const unsigned short* qk_src =
              (v_idx < n ? kq->k + (long)(h * n + v_idx) * GKD : kq->q + (long)h * GKD) + d0;

          uint2 uh0 = make_uint2(0u, 0u), uh1 = make_uint2(0u, 0u), uh2 = make_uint2(0u, 0u);
          if (t0 == 0) {
            if (warm) {
              const long co0 = (long)coff * cs2;
              const long co1 = co0 + cs2, co2 = co0 + 2L * cs2;
              unsigned short* d_0 = cs0;
              unsigned short* d_1 = cs0 + cs1;
              unsigned short* d_2 = cs0 + 2L * cs1;
              unsigned short* d_3 = cs0 + 3L * cs1;
              uh0 = make_uint2(ldg_u16(d_0 + co0) | (ldg_u16(d_1 + co0) << 16),
                               ldg_u16(d_2 + co0) | (ldg_u16(d_3 + co0) << 16));
              uh1 = make_uint2(ldg_u16(d_0 + co1) | (ldg_u16(d_1 + co1) << 16),
                               ldg_u16(d_2 + co1) | (ldg_u16(d_3 + co1) << 16));
              uh2 = make_uint2(ldg_u16(d_0 + co2) | (ldg_u16(d_1 + co2) << 16),
                               ldg_u16(d_2 + co2) | (ldg_u16(d_3 + co2) << 16));
            }
          } else {
            uh0 = *(const uint2*)(qk_src + (long)(b0 + t0 - 3) * qk_pitch);
            uh1 = *(const uint2*)(qk_src + (long)(b0 + t0 - 2) * qk_pitch);
            uh2 = *(const uint2*)(qk_src + (long)(b0 + t0 - 1) * qk_pitch);
          }
          uint2 cur = *(const uint2*)(qk_src + (long)(b0 + t0) * qk_pitch);
          if (t0 == 0 && has_acc) {
            cs0[0] = (unsigned short)(uh1.x & 0xffffu);
            cs0[cs2] = (unsigned short)(uh2.x & 0xffffu);
            cs0[cs1] = (unsigned short)(uh1.x >> 16);
            cs0[(long)cs1 + cs2] = (unsigned short)(uh2.x >> 16);
            cs0[2L * cs1] = (unsigned short)(uh1.y & 0xffffu);
            cs0[2L * cs1 + cs2] = (unsigned short)(uh2.y & 0xffffu);
            cs0[3L * cs1] = (unsigned short)(uh1.y >> 16);
            cs0[3L * cs1 + cs2] = (unsigned short)(uh2.y >> 16);
          }
          for (int ti = 0; ti < ct; ++ti) {
            const uint2 nxt =
                (ti + 1 < ct) ? *(const uint2*)(qk_src + (long)(b0 + t0 + ti + 1) * qk_pitch)
                              : make_uint2(0u, 0u);
            const float a0 = bf16w_lo(uh0.x) * bf16w_lo(cw0.x) + bf16w_lo(uh1.x) * bf16w_hi(cw0.x) +
                             bf16w_lo(uh2.x) * bf16w_lo(cw0.y) + bf16w_lo(cur.x) * bf16w_hi(cw0.y);
            const float a1 = bf16w_hi(uh0.x) * bf16w_lo(cw1.x) + bf16w_hi(uh1.x) * bf16w_hi(cw1.x) +
                             bf16w_hi(uh2.x) * bf16w_lo(cw1.y) + bf16w_hi(cur.x) * bf16w_hi(cw1.y);
            const float a2 = bf16w_lo(uh0.y) * bf16w_lo(cw2.x) + bf16w_lo(uh1.y) * bf16w_hi(cw2.x) +
                             bf16w_lo(uh2.y) * bf16w_lo(cw2.y) + bf16w_lo(cur.y) * bf16w_hi(cw2.y);
            const float a3 = bf16w_hi(uh0.y) * bf16w_lo(cw3.x) + bf16w_hi(uh1.y) * bf16w_hi(cw3.x) +
                             bf16w_hi(uh2.y) * bf16w_lo(cw3.y) + bf16w_hi(cur.y) * bf16w_hi(cw3.y);
            const unsigned short ob0 = bf_rne(gdp_siluf(a0));
            const unsigned short ob1 = bf_rne(gdp_siluf(a1));
            const unsigned short ob2 = bf_rne(gdp_siluf(a2));
            const unsigned short ob3 = bf_rne(gdp_siluf(a3));
            *(uint2*)&sm.upd.kq[ti][v_idx][d0] = make_uint2(
                (uint32_t)ob0 | ((uint32_t)ob1 << 16), (uint32_t)ob2 | ((uint32_t)ob3 << 16));
            const float f0 = bfv(ob0), f1 = bfv(ob1), f2 = bfv(ob2), f3 = bfv(ob3);
            const float ss = r4d_wave_sum((f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3));
            if (lane == 0)
              sm.upd.r[ti][v_idx] = (v_idx < n ? 1.0f : kq->scale) * rsqrtf(ss + kq->eps);
            if (has_acc && (2 + t0 + ti) < kq->cslen) {
              const long wo = (long)(2 + t0 + ti) * cs2;
              cs0[wo] = (unsigned short)(cur.x & 0xffffu);
              cs0[cs1 + wo] = (unsigned short)(cur.x >> 16);
              cs0[2L * cs1 + wo] = (unsigned short)(cur.y & 0xffffu);
              cs0[3L * cs1 + wo] = (unsigned short)(cur.y >> 16);
            }
            uh0 = uh1; uh1 = uh2; uh2 = cur; cur = nxt;
          }
          if (!has_acc && t0 + ct == len) {
            cs0[0] = (unsigned short)(uh0.x & 0xffffu);
            cs0[cs2] = (unsigned short)(uh1.x & 0xffffu);
            cs0[2L * cs2] = (unsigned short)(uh2.x & 0xffffu);
            cs0[cs1] = (unsigned short)(uh0.x >> 16);
            cs0[(long)cs1 + cs2] = (unsigned short)(uh1.x >> 16);
            cs0[(long)cs1 + 2L * cs2] = (unsigned short)(uh2.x >> 16);
            cs0[2L * cs1] = (unsigned short)(uh0.y & 0xffffu);
            cs0[2L * cs1 + cs2] = (unsigned short)(uh1.y & 0xffffu);
            cs0[2L * cs1 + 2L * cs2] = (unsigned short)(uh2.y & 0xffffu);
            cs0[3L * cs1] = (unsigned short)(uh0.y >> 16);
            cs0[3L * cs1 + cs2] = (unsigned short)(uh1.y >> 16);
            cs0[3L * cs1 + 2L * cs2] = (unsigned short)(uh2.y >> 16);
          }
        } else {
          const GdpKarg kv = gdp_karg();
          const bool has_acc = kv->acc != nullptr;
          if constexpr (THR == 512) {
            const int vw = w - (n + 1);
            if (vw < (n << 1)) {
              const int vj_idx = vw >> 1;
              const int ve = ((vw & 1) << 5) | lane;
              const int cv_ch = kv->H * (1 + n) * GKD + h * n * 64 + vj_idx * 64 + ve;
              const uint2 vw_c = *(const uint2*)(kv->cw + (long)cv_ch * kv->cw_ld);
              const float vw0 = bf16w_lo(vw_c.x), vw1 = bf16w_hi(vw_c.x);
              const float vw2 = bf16w_lo(vw_c.y), vw3 = bf16w_hi(vw_c.y);
              unsigned short* v_dst = kv->cstate + (long)cslot * kv->cs0 + (long)cv_ch * kv->cs1;
              const unsigned short* v_src = kv->v + (long)(h * n + vj_idx) * 64 + ve;
              uint32_t uh0 = 0u, uh1 = 0u, uh2 = 0u;
              if (t0 == 0) {
                if (warm) {
                  const unsigned short* vh = v_dst + (long)coff * kv->cs2;
                  uh0 = ldg_u16(vh);
                  uh1 = ldg_u16(vh + kv->cs2);
                  uh2 = ldg_u16(vh + 2L * kv->cs2);
                }
              } else {
                uh0 = ldg_u16(v_src + (long)(b0 + t0 - 3) * kv->vp);
                uh1 = ldg_u16(v_src + (long)(b0 + t0 - 2) * kv->vp);
                uh2 = ldg_u16(v_src + (long)(b0 + t0 - 1) * kv->vp);
              }
              uint32_t cur = ldg_u16(v_src + (long)(b0 + t0) * kv->vp);
              if (t0 == 0 && has_acc) {
                v_dst[0] = (unsigned short)uh1;
                v_dst[kv->cs2] = (unsigned short)uh2;
              }
              for (int ti = 0; ti < ct; ++ti) {
                const uint32_t nxt =
                    (ti + 1 < ct) ? ldg_u16(v_src + (long)(b0 + t0 + ti + 1) * kv->vp) : 0u;
                const float acc = bf16w_lo(uh0) * vw0 + bf16w_lo(uh1) * vw1 +
                                  bf16w_lo(uh2) * vw2 + bf16w_lo(cur) * vw3;
                sm.upd.vv[ti][vj_idx][ve] = bf_rne(gdp_siluf(acc));
                if (has_acc && (2 + t0 + ti) < kv->cslen)
                  v_dst[(long)(2 + t0 + ti) * kv->cs2] = (unsigned short)cur;
                uh0 = uh1; uh1 = uh2; uh2 = cur; cur = nxt;
              }
              if (!has_acc && t0 + ct == len) {
                v_dst[0] = (unsigned short)uh0;
                v_dst[kv->cs2] = (unsigned short)uh1;
                v_dst[2L * kv->cs2] = (unsigned short)uh2;
              }
            }
          } else {
            const int v_stride = kWaves - (n + 1);
            const int ve0 = lane * 2;
            const int cs1 = kv->cs1, cs2 = kv->cs2;
            for (int vj_idx = w - (n + 1); vj_idx < n; vj_idx += v_stride) {
              const int cv_ch0 = kv->H * (1 + n) * GKD + h * n * 64 + vj_idx * 64 + ve0;
              const uint2 cw0 = *(const uint2*)(kv->cw + (long)(cv_ch0 + 0) * kv->cw_ld);
              const uint2 cw1 = *(const uint2*)(kv->cw + (long)(cv_ch0 + 1) * kv->cw_ld);
              unsigned short* vd0 = kv->cstate + (long)cslot * kv->cs0 + (long)cv_ch0 * cs1;
              const unsigned short* v_src = kv->v + (long)(h * n + vj_idx) * 64 + ve0;
              uint32_t uh0 = 0u, uh1 = 0u, uh2 = 0u;
              if (t0 == 0) {
                if (warm) {
                  const long co0 = (long)coff * cs2;
                  const long co1 = co0 + cs2, co2 = co0 + 2L * cs2;
                  uh0 = ldg_u16(vd0 + co0) | (ldg_u16(vd0 + cs1 + co0) << 16);
                  uh1 = ldg_u16(vd0 + co1) | (ldg_u16(vd0 + cs1 + co1) << 16);
                  uh2 = ldg_u16(vd0 + co2) | (ldg_u16(vd0 + cs1 + co2) << 16);
                }
              } else {
                const unsigned short* r0 = v_src + (long)(b0 + t0 - 3) * kv->vp;
                const unsigned short* r1 = v_src + (long)(b0 + t0 - 2) * kv->vp;
                const unsigned short* r2 = v_src + (long)(b0 + t0 - 1) * kv->vp;
                uh0 = ldg_u16(r0) | (ldg_u16(r0 + 1) << 16);
                uh1 = ldg_u16(r1) | (ldg_u16(r1 + 1) << 16);
                uh2 = ldg_u16(r2) | (ldg_u16(r2 + 1) << 16);
              }
              const unsigned short* rc0_p = v_src + (long)(b0 + t0) * kv->vp;
              uint32_t cur = ldg_u16(rc0_p) | (ldg_u16(rc0_p + 1) << 16);
              if (t0 == 0 && has_acc) {
                vd0[0] = (unsigned short)(uh1 & 0xffffu);
                vd0[cs2] = (unsigned short)(uh2 & 0xffffu);
                vd0[cs1] = (unsigned short)(uh1 >> 16);
                vd0[(long)cs1 + cs2] = (unsigned short)(uh2 >> 16);
              }
              for (int ti = 0; ti < ct; ++ti) {
                uint32_t nxt = 0u;
                if (ti + 1 < ct) {
                  const unsigned short* np = v_src + (long)(b0 + t0 + ti + 1) * kv->vp;
                  nxt = ldg_u16(np) | (ldg_u16(np + 1) << 16);
                }
                const float a0 = bf16w_lo(uh0) * bf16w_lo(cw0.x) + bf16w_lo(uh1) * bf16w_hi(cw0.x) +
                                 bf16w_lo(uh2) * bf16w_lo(cw0.y) + bf16w_lo(cur) * bf16w_hi(cw0.y);
                const float a1 = bf16w_hi(uh0) * bf16w_lo(cw1.x) + bf16w_hi(uh1) * bf16w_hi(cw1.x) +
                                 bf16w_hi(uh2) * bf16w_lo(cw1.y) + bf16w_hi(cur) * bf16w_hi(cw1.y);
                const unsigned short ob0 = bf_rne(gdp_siluf(a0));
                const unsigned short ob1 = bf_rne(gdp_siluf(a1));
                *(uint32_t*)&sm.upd.vv[ti][vj_idx][ve0] = (uint32_t)ob0 | ((uint32_t)ob1 << 16);
                if (has_acc && (2 + t0 + ti) < kv->cslen) {
                  const long wo = (long)(2 + t0 + ti) * cs2;
                  vd0[wo] = (unsigned short)(cur & 0xffffu);
                  vd0[cs1 + wo] = (unsigned short)(cur >> 16);
                }
                uh0 = uh1; uh1 = uh2; uh2 = cur; cur = nxt;
              }
              if (!has_acc && t0 + ct == len) {
                vd0[0] = (unsigned short)(uh0 & 0xffffu);
                vd0[cs2] = (unsigned short)(uh1 & 0xffffu);
                vd0[2L * cs2] = (unsigned short)(uh2 & 0xffffu);
                vd0[cs1] = (unsigned short)(uh0 >> 16);
                vd0[(long)cs1 + cs2] = (unsigned short)(uh1 >> 16);
                vd0[(long)cs1 + 2L * cs2] = (unsigned short)(uh2 >> 16);
              }
            }
          }
        }
      } else {
        // Unfused q, k and v staging across all kWaves waves.
        const GdpKarg ku = gdp_karg();
        const int np1 = n + 1;
        int ti = 0, vi = w;
        while (vi >= np1) { vi -= np1; ++ti; }
        for (; ti < ct;) {
          const unsigned short* src =
              vi < n ? ku->k + (long)(b0 + t0 + ti) * ku->kp + (long)(h * n + vi) * GKD
                     : ku->q + (long)(b0 + t0 + ti) * ku->qp + (long)h * GKD;
          const uint2 wv = *(const uint2*)(src + lane * 4);
          *(uint2*)&sm.upd.kq[ti][vi][lane * 4] = wv;
          const float x0 = bf16w_lo(wv.x), x1 = bf16w_hi(wv.x);
          const float x2 = bf16w_lo(wv.y), x3 = bf16w_hi(wv.y);
          const float ss = r4d_wave_sum((x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3));
          if (lane == 0) sm.upd.r[ti][vi] = (vi < n ? 1.0f : ku->scale) * rsqrtf(ss + ku->eps);
          vi += kWaves;
          while (vi >= np1) { vi -= np1; ++ti; }
        }
        const int total_vv = ct * n * kRows;
        for (int idx = tid; idx < total_vv; idx += THR) {
          const int ve = idx & (kRows - 1);
          const int cj = idx >> kRowsShift;
          const int v_ti = gdp_divn<HN>(cj, n), j = cj - v_ti * n;
          sm.upd.vv[v_ti][j][ve] = (unsigned short)ldg_u16(
              ku->v + (long)(b0 + t0 + v_ti) * ku->vp + (long)(h * n + j) * 64 + ve);
        }
      }

      if constexpr (!FUSE_AB) {
        const int a_ti = tid >> 3, a_r = tid & 7;
        if (a_ti < ct && a_r <= n) {
          const GdpKarg kab = gdp_karg();
          const int t = b0 + t0 + a_ti;
          if (a_r == 0) {
            const float ax = bf16w_lo(ldg_u16(kab->a + (long)t * kab->ap + h));
            const float gd = fmaxf(-expf(kab->alog[h]) * softplus20(ax + kab->dtb[h]), kab->lower);
            sm.upd.gdec[a_ti] = gd;
            sm.upd.alpha[a_ti] = gdp_expf(gd);
          } else {
            sm.upd.bt[a_ti][a_r - 1] =
                gdp_sigmoidf(bf16w_lo(ldg_u16(kab->b + (long)t * kab->bp + h * n + (a_r - 1))));
          }
        }
      }
    };

    // ---- Super-Phase 1b/1c: overlap first replay chunk and first token chunk ahead of Barrier #1
    if (rc0 > 0) stage_rep(0, rc0);
    stage_upd(0, ct0);

    // Barrier #1: publishes sm.ab_tmp (batch 0), sm.rep (chunk 0), and sm.upd (chunk 0) together.
    lds_barrier();

    // ---- Super-Phase 2a: finalize FUSE_AB batch 0 (and any rare tokens past kAbBatch)
    if constexpr (FUSE_AB) {
      const GdpKarg k1r = gdp_karg();
      const float neg_ea = -expf(k1r->alog[h]), dtb = k1r->dtb[h];
      const int ab0 = len < kAbBatch ? len : kAbBatch;
      const int rc_c = tid >> 3, rc_r = tid & 7;
      if (rc_c < ab0 && rc_r <= n) {
        const float* p = sm.ab_tmp[rc_c][rc_r];
        float sum = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
        if constexpr (kWaves == 16) {
          sum += ((p[8] + p[9]) + (p[10] + p[11])) + ((p[12] + p[13]) + (p[14] + p[15]));
        }
        const float ab_val = bfv(bf_rne(sum));
        if (rc_r == 0) {
          const float gd = fmaxf(neg_ea * softplus20(ab_val + dtb), g.lower);
          sm.s_gdec[rc_c] = gd;
          sm.s_alpha[rc_c] = gdp_expf(gd);
        } else {
          sm.s_bt[rc_c][rc_r - 1] = gdp_sigmoidf(ab_val);
        }
      }
      if (len > kAbBatch) {
        const unsigned short* wa = k1r->ab_w + (long)h * k1r->ab_wp;
        const unsigned short* wb0 = k1r->ab_w + (long)(k1r->H + h * n) * k1r->ab_wp;
        for (int ab_t = kAbBatch; ab_t < len; ++ab_t) {
          lds_barrier();
          const unsigned short* x_row = k1r->in_x + (long)(b0 + ab_t) * k1r->in_xp;
          float acc1[1 + kMaxN];
#pragma unroll
          for (int r = 0; r <= kMaxN; ++r) acc1[r] = 0.f;
          if (k1r->ab_aligned) {
            for (int k = tid * 8; k < k1r->K_in; k += THR * 8) {
              const r4d_u32x4 xv = *(const r4d_u32x4*)(x_row + k);
              r4d_u32x4 wv[1 + kMaxN];
              wv[0] = *(const r4d_u32x4*)(wa + k);
#pragma unroll
              for (int j = 0; j < kMaxN; ++j)
                wv[1 + j] = (HN > 0 || j < n)
                                ? *(const r4d_u32x4*)(wb0 + (long)j * k1r->ab_wp + k)
                                : r4d_u32x4{ 0u, 0u, 0u, 0u };
              const float xf0 = bf16w_lo(xv[0]), xf1 = bf16w_hi(xv[0]);
              const float xf2 = bf16w_lo(xv[1]), xf3 = bf16w_hi(xv[1]);
              const float xf4 = bf16w_lo(xv[2]), xf5 = bf16w_hi(xv[2]);
              const float xf6 = bf16w_lo(xv[3]), xf7 = bf16w_hi(xv[3]);
#pragma unroll
              for (int r = 0; r <= kMaxN; ++r) {
                if (HN > 0 || r <= n) {
                  float p0 = __builtin_fmaf(xf0, bf16w_lo(wv[r][0]), acc1[r]);
                  float p1 = xf1 * bf16w_hi(wv[r][0]);
                  p0 = __builtin_fmaf(xf2, bf16w_lo(wv[r][1]), p0);
                  p1 = __builtin_fmaf(xf3, bf16w_hi(wv[r][1]), p1);
                  p0 = __builtin_fmaf(xf4, bf16w_lo(wv[r][2]), p0);
                  p1 = __builtin_fmaf(xf5, bf16w_hi(wv[r][2]), p1);
                  p0 = __builtin_fmaf(xf6, bf16w_lo(wv[r][3]), p0);
                  p1 = __builtin_fmaf(xf7, bf16w_hi(wv[r][3]), p1);
                  acc1[r] = p0 + p1;
                }
              }
            }
          } else {
            for (int k = tid; k < k1r->K_in; k += THR) {
              const float xv = bf16w_lo(ldg_u16(x_row + k));
              acc1[0] = __builtin_fmaf(xv, bf16w_lo(ldg_u16(wa + k)), acc1[0]);
#pragma unroll
              for (int j = 0; j < kMaxN; ++j)
                if (HN > 0 || j < n)
                  acc1[1 + j] = __builtin_fmaf(
                      xv, bf16w_lo(ldg_u16(wb0 + (long)j * k1r->ab_wp + k)), acc1[1 + j]);
            }
          }
#pragma unroll
          for (int r = 0; r <= kMaxN; ++r) {
            if (HN > 0 || r <= n) {
              const float ws = r4d_wave_sum(acc1[r]);
              if (lane == 0) sm.ab_tmp[0][r][w] = ws;
            }
          }
          lds_barrier();
          if (tid <= n) {
            const float* p = sm.ab_tmp[0][tid];
            float sum = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
            if constexpr (kWaves == 16) {
              sum += ((p[8] + p[9]) + (p[10] + p[11])) + ((p[12] + p[13]) + (p[14] + p[15]));
            }
            const float ab_val = bfv(bf_rne(sum));
            if (tid == 0) {
              const float gd = fmaxf(neg_ea * softplus20(ab_val + dtb), g.lower);
              sm.s_gdec[ab_t] = gd;
              sm.s_alpha[ab_t] = gdp_expf(gd);
            } else {
              sm.s_bt[ab_t][tid - 1] = gdp_sigmoidf(ab_val);
            }
          }
        }
      }
    }

    // ---- Super-Phase 2b: Replay accepted anchor records on S and commit updated anchor state
    auto run_rep = [&](int rc) __attribute__((always_inline)) {
      for (int ci = 0; ci < rc; ++ci) {
        const float alpha = sm.rep.alpha[ci];
#pragma unroll
        for (int d = 0; d < kCols; ++d) S[d] *= alpha;
        if constexpr (HN > 0) {
#pragma unroll
          for (int j = 0; j < HN; ++j)
            gdp_step_row_f32<kCols, kRowL>(S, sm.rep.kn[ci][j], part,
                                           sm.rep.vv[ci][j][e], sm.rep.bt[ci][j]);
        } else {
          for (int j = 0; j < n; ++j)
            gdp_step_row_f32<kCols, kRowL>(S, sm.rep.kn[ci][j], part,
                                           sm.rep.vv[ci][j][e], sm.rep.bt[ci][j]);
        }
      }
    };
    if (do_replay) {
      run_rep(rc0);
      for (int i0 = kRepChunk; i0 < na; i0 += kRepChunk) {
        const int rc = (na - i0) < kRepChunk ? (na - i0) : kRepChunk;
        lds_barrier();
        stage_rep(i0, rc);
        lds_barrier();
        run_rep(rc);
      }
    }
    {
      const GdpKarg k2c = gdp_karg();
      if (k2c->anchor && (!warm || na > 0)) {
        float* arow = k2c->state + (long)anc * k2c->ss0 + (long)h * k2c->ss1 + (long)e * GKD;
#pragma unroll
        for (int m = 0; m < kF4; ++m)
          *(float4*)(arow + 4 * (part + kRowL * m)) =
              make_float4(S[4 * m + 0], S[4 * m + 1], S[4 * m + 2], S[4 * m + 3]);
      }
    }

    // Barrier #2 (FUSE_AB only): publishes sm.s_gdec/s_alpha/s_bt written in Super-Phase 2a.
    if constexpr (FUSE_AB) lds_barrier();

    // ---- Super-Phase 3: Chunked factor writes + barrier-free recurrence + deferred gated norm
    for (int t0 = 0; t0 < len; t0 += kChunk) {
      const int ct = (len - t0) < kChunk ? (len - t0) : kChunk;
      if (t0 > 0) {
        lds_barrier();
        stage_upd(t0, ct);
        lds_barrier();
      }

      // Issue anchor factor record writes before the recurrence loop so stores drain in parallel
      // with the register arithmetic.
      {
        const GdpKarg kf = gdp_karg();
        if (kf->anchor) {
          const int ct_fac = (t0 < max_rec) ? ((max_rec - t0) < ct ? (max_rec - t0) : ct) : 0;
          if (ct_fac > 0) {
            float* fb = kf->state + (long)fac * kf->ss0 + (long)h * kf->ss1;
            const int total_v = ct_fac * n * kRows;
            for (int idx = tid; idx < total_v; idx += THR) {
              const int ve = idx & (kRows - 1);
              const int cj = idx >> kRowsShift;
              const int ti = gdp_divn<HN>(cj, n), j = cj - ti * n;
              float* kb = fb + (long)(t0 + ti) * R + 1 + (long)j * (GKD + 64 + 1);
              kb[GKD + ve] = bfv(sm.upd.vv[ti][j][ve]);
            }
            const int total_k = ct_fac * n;
            for (int idx = kh; idx < total_k; idx += kKGrp) {
              const int ti = gdp_divn<HN>(idx, n), j = idx - ti * n;
              float* kb = fb + (long)(t0 + ti) * R + 1 + (long)j * (GKD + 64 + 1);
              kb[kd] = bfv(sm.upd.kq[ti][j][kd]) * sm.upd.r[ti][j];
            }
            if (tid < ct_fac) {
              fb[(long)(t0 + tid) * R] = FUSE_AB ? sm.s_gdec[t0 + tid] : sm.upd.gdec[tid];
            }
            if (tid < total_k) {
              const int ti = gdp_divn<HN>(tid, n), j = tid - ti * n;
              fb[(long)(t0 + ti) * R + 1 + (long)j * (GKD + 64 + 1) + GKD + 64] =
                  FUSE_AB ? sm.s_bt[t0 + ti][j] : sm.upd.bt[ti][j];
            }
          }
        }
      }

      // Inner recurrence loop: pure registers + LDS reads, zero barriers and zero global stalls.
      {
        const GdpKarg kr = gdp_karg();
        for (int ti = 0; ti < ct; ++ti) {
          const float alpha = FUSE_AB ? sm.s_alpha[t0 + ti] : sm.upd.alpha[ti];
#pragma unroll
          for (int d = 0; d < kCols; ++d) S[d] *= alpha;
          if constexpr (HN > 0) {
#pragma unroll
            for (int j = 0; j < HN; ++j) {
              const float vj = bfv(sm.upd.vv[ti][j][e]);
              const float btj = FUSE_AB ? sm.s_bt[t0 + ti][j] : sm.upd.bt[ti][j];
              gdp_step_row_bf16<kCols, kRowL>(S, sm.upd.kq[ti][j], sm.upd.r[ti][j], part, vj, btj);
            }
          } else {
            for (int j = 0; j < n; ++j) {
              const float vj = bfv(sm.upd.vv[ti][j][e]);
              const float btj = FUSE_AB ? sm.s_bt[t0 + ti][j] : sm.upd.bt[ti][j];
              gdp_step_row_bf16<kCols, kRowL>(S, sm.upd.kq[ti][j], sm.upd.r[ti][j], part, vj, btj);
            }
          }
          {
            const unsigned short* qj = sm.upd.kq[ti][n];
            const float rq = sm.upd.r[ti][n];
            float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
            for (int m = 0; m < kF4; ++m) {
              const uint2 raw = *(const uint2*)(qj + 4 * (part + kRowL * m));
              p0 = __builtin_fmaf(S[4 * m + 0], bf16w_lo(raw.x), p0);
              p1 = __builtin_fmaf(S[4 * m + 1], bf16w_hi(raw.x), p1);
              p2 = __builtin_fmaf(S[4 * m + 2], bf16w_lo(raw.y), p2);
              p3 = __builtin_fmaf(S[4 * m + 3], bf16w_hi(raw.y), p3);
            }
            const float o = rq * gdp_row_sum<kRowL>((p0 + p1) + (p2 + p3));
            if (part == 0) {
              const unsigned short ob = bf_rne(o);
              if constexpr (FUSE_GATE) {
                sm.upd.o_raw[ti][e] = ob;
              } else {
                kr->o[(long)(b0 + t0 + ti) * kr->op + (long)h * 64 + e] = ob;
              }
            }
          }
          if (!kr->anchor && (kr->verify || (t0 + ti + 1 == len))) {
            const int wcol = kr->verify ? (t0 + ti) : 0;
            if (wcol < kr->iw) {
              const int wr = kr->sidx[(long)s * kr->is0 + (long)wcol * kr->is1];
              if (wr >= 0 && wr < kr->slots) {
                float* sp = kr->state + (long)wr * kr->ss0 + (long)h * kr->ss1 + (long)e * GKD;
#pragma unroll
                for (int m = 0; m < kF4; ++m)
                  *(float4*)(sp + 4 * (part + kRowL * m)) =
                      make_float4(S[4 * m + 0], S[4 * m + 1], S[4 * m + 2], S[4 * m + 3]);
              }
            }
          }
        }
      }

      // Deferred gated RMSNorm epilogue for this chunk: one wave per token, fully coalesced.
      if constexpr (FUSE_GATE) {
        lds_barrier();
        if (w < ct) {
          const GdpKarg kgn = gdp_karg();
          const int t = b0 + t0 + w;
          const int c0 = lane * 2;
          const uint32_t o01 = *(const uint32_t*)&sm.upd.o_raw[w][c0];
          const float o0 = bf16w_lo(o01), o1 = bf16w_hi(o01);
          const unsigned short* zp_row = kgn->z_gate + (long)t * kgn->zp + (long)h * 64 + c0;
          float z0, z1;
          if ((((uintptr_t)kgn->z_gate & 3u) == 0u) && ((kgn->zp & 1) == 0)) {
            const uint32_t z01 = *(const uint32_t*)zp_row;
            z0 = bf16w_lo(z01);
            z1 = bf16w_hi(z01);
          } else {
            z0 = bf16w_lo(ldg_u16(zp_row));
            z1 = bf16w_lo(ldg_u16(zp_row + 1));
          }
          const float u0 = gdp_siluf(z0) * o0;
          const float u1 = gdp_siluf(z1) * o1;
          const float ss = r4d_wave_sum(u0 * u0 + u1 * u1);
          const float rs = rsqrtf(ss * (1.0f / 64.0f) + kgn->norm_eps);
          const float* gw_p = kgn->o_norm_w + (long)h * 64 + c0;
          float gw0, gw1;
          if (((uintptr_t)kgn->o_norm_w & 7u) == 0u) {
            const float2 gw = *(const float2*)gw_p;
            gw0 = gw.x;
            gw1 = gw.y;
          } else {
            gw0 = gw_p[0];
            gw1 = gw_p[1];
          }
          const unsigned short ho0 = bf_rne(u0 * rs * gw0);
          const unsigned short ho1 = bf_rne(u1 * rs * gw1);
          unsigned short* dst = kgn->o + (long)t * kgn->op + (long)h * 64 + c0;
          if (kgn->o_aligned) {
            *(uint32_t*)dst = (uint32_t)ho0 | ((uint32_t)ho1 << 16);
          } else {
            dst[0] = ho0;
            dst[1] = ho1;
          }
        }
      }
    }
  }  // !dead

  if constexpr (FUSE_GATE) {
    const GdpKarg k4 = gdp_karg();
    if (k4->oq && k4->os) {
      // Release BF16 writes to g.o at agent scope across every wave before incrementing pair_ctr;
      // lds_barrier synchronises the workgroup without emitting global_inv.
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
      lds_barrier();
      const int pair_idx = s * (k4->H >> 1) + (h >> 1);
      if (tid == 0) {
        const unsigned prev = __hip_atomic_fetch_add(
            &k4->pair_ctr[pair_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        const int last = (prev + 1u == 2u) ? 1 : 0;
        if (last)
          __hip_atomic_store(&k4->pair_ctr[pair_idx], 0u, __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_AGENT);
        sm.s_flag = last;
      }
      lds_barrier();
      if (sm.s_flag) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        const int p = h >> 1;
        const long col0 = (long)p * 128 + (long)lane * 4;
        for (int t = b0 + w; t < b0 + len; t += kWaves) {
          const unsigned short* or_ = k4->o + (long)t * k4->op + col0;
          float v[4];
          if (k4->o_aligned) {
            const uint2 raw = *(const uint2*)or_;
            v[0] = bf16w_lo(raw.x);
            v[1] = bf16w_hi(raw.x);
            v[2] = bf16w_lo(raw.y);
            v[3] = bf16w_hi(raw.y);
          } else {
            v[0] = bf16w_lo(ldg_u16(or_ + 0));
            v[1] = bf16w_lo(ldg_u16(or_ + 1));
            v[2] = bf16w_lo(ldg_u16(or_ + 2));
            v[3] = bf16w_lo(ldg_u16(or_ + 3));
          }
          r4d_fwht_wave<128>(v, lane);
          float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
          m = r4d_wave_max(m);
          const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
          if (lane == 0) k4->os[(long)t * k4->osp + p] = sc;
          const float isc = 1.0f / sc;
          const uint32_t pk = q8_pack4<true>(v[0], v[1], v[2], v[3], isc);
          if (k4->o_aligned) {
            *(uint32_t*)(k4->oq + (long)t * k4->oqp + col0) = pk;
          } else {
            signed char* qr = k4->oq + (long)t * k4->oqp + col0;
            qr[0] = (signed char)(pk & 0xffu);
            qr[1] = (signed char)((pk >> 8) & 0xffu);
            qr[2] = (signed char)((pk >> 16) & 0xffu);
            qr[3] = (signed char)((pk >> 24) & 0xffu);
          }
        }
      }
    }
  }
}

template <bool FUSE_CONV, bool FUSE_AB, bool FUSE_GATE, int THR, int HN, class CH>
__global__ __launch_bounds__(THR) void r4d_gdp_anchor_v64_kernel(GdpArgs g) {
  if (CH::on) r4d_chain_wait();
  r4d_gdp_anchor_v64_body<FUSE_CONV, FUSE_AB, FUSE_GATE, THR, HN>(g);
  if (CH::on) r4d_chain_done();
}

// =============================================================================== gdp_chunk helpers
//
// bf16 pair splitting and LDS fragment helpers shared by gdp_chunk, prep and scan.
// Packing through 32-bit bf16_hi_rne + v_perm_b32 avoids 16-bit half-register churn and local
// short arrays while remaining bit-identical to bf_rne_fast.
__device__ __forceinline__ void split2_u32(float a, float b, uint32_t& ph, uint32_t& pl) {
  const uint32_t ha = bf16_hi_rne(a), hb = bf16_hi_rne(b);
  const uint32_t la = bf16_hi_rne(a - bf16w_hi(ha)), lb = bf16_hi_rne(b - bf16w_hi(hb));
  ph = bf16_pack_hi(ha, hb);
  pl = bf16_pack_hi(la, lb);
}
// Eight floats as a bf16 pair: hi to `h`, lo to `l` (16-byte aligned stores).
__device__ __forceinline__ void split8(const float* v, unsigned short* h, unsigned short* l) {
  uint32_t h0, h1, h2, h3, l0, l1, l2, l3;
  split2_u32(v[0], v[1], h0, l0);
  split2_u32(v[2], v[3], h1, l1);
  split2_u32(v[4], v[5], h2, l2);
  split2_u32(v[6], v[7], h3, l3);
  *(r4d_u32x4*)h = r4d_u32x4{ h0, h1, h2, h3 };
  *(r4d_u32x4*)l = r4d_u32x4{ l0, l1, l2, l3 };
}
__device__ __forceinline__ void split8_v8f(v8f v, unsigned short* h, unsigned short* l) {
  uint32_t h0, h1, h2, h3, l0, l1, l2, l3;
  split2_u32(v[0], v[1], h0, l0);
  split2_u32(v[2], v[3], h1, l1);
  split2_u32(v[4], v[5], h2, l2);
  split2_u32(v[6], v[7], h3, l3);
  *(r4d_u32x4*)h = r4d_u32x4{ h0, h1, h2, h3 };
  *(r4d_u32x4*)l = r4d_u32x4{ l0, l1, l2, l3 };
}
// 8-byte aligned LDS stores for pitches that are 4-short (8-byte) aligned (GKP16, GWTP16).
__device__ __forceinline__ void st_u4_u2(unsigned short* dst, r4d_u32x4 v) {
  *(uint2*)dst = make_uint2(v[0], v[1]);
  *(uint2*)(dst + 4) = make_uint2(v[2], v[3]);
}
__device__ __forceinline__ void split8_v8f_u2(v8f v, unsigned short* h, unsigned short* l) {
  uint32_t h0, h1, h2, h3, l0, l1, l2, l3;
  split2_u32(v[0], v[1], h0, l0);
  split2_u32(v[2], v[3], h1, l1);
  split2_u32(v[4], v[5], h2, l2);
  split2_u32(v[6], v[7], h3, l3);
  *(uint2*)h = make_uint2(h0, h1);
  *(uint2*)(h + 4) = make_uint2(h2, h3);
  *(uint2*)l = make_uint2(l0, l1);
  *(uint2*)(l + 4) = make_uint2(l2, l3);
}
__device__ __forceinline__ unsigned lds_row_off(const char* sbase, const unsigned short* buf,
                                                int pitch, int row0, int lane) {
  return (unsigned)((const char*)buf - sbase) +
         (unsigned)(((row0 + (lane & 15)) * pitch + 4 * (lane >> 4)) * 2);
}
// Bank-conflict-free 32-bit transposed WMMA fragment loader over an even-pitch bf16 LDS matrix
// (`kr[rows][pitch]`). Even lanes load rows {0,1,2,3} (+4*hi) and odd lanes load rows {8,9,10,11}
// (+4*hi) as aligned 32-bit bf16 pairs across 32 distinct LDS banks (for pitch = GKP16 = 132),
// then exchange one packed word per pair via 1-cycle DPP row_xmask:1.
__device__ __forceinline__ v8bf fragTO_b32(const char* sb, unsigned off, unsigned pitch_b,
                                           bool odd) {
  const uint32_t d0 = *(const uint32_t*)(sb + off + 0u * pitch_b);
  const uint32_t d1 = *(const uint32_t*)(sb + off + 1u * pitch_b);
  const uint32_t d2 = *(const uint32_t*)(sb + off + 2u * pitch_b);
  const uint32_t d3 = *(const uint32_t*)(sb + off + 3u * pitch_b);
  const uint32_t a0 = __builtin_amdgcn_perm(d1, d0, 0x05040100u);
  const uint32_t b0 = __builtin_amdgcn_perm(d1, d0, 0x07060302u);
  const uint32_t a1 = __builtin_amdgcn_perm(d3, d2, 0x05040100u);
  const uint32_t b1 = __builtin_amdgcn_perm(d3, d2, 0x07060302u);
  const uint32_t s0 = odd ? a0 : b0;
  const uint32_t s1 = odd ? a1 : b1;
  const uint32_t r0 = r4d_xor_lane_u32<1>(s0);
  const uint32_t r1 = r4d_xor_lane_u32<1>(s1);
  const r4d_u32x4 w = {
      odd ? r0 : a0,
      odd ? r1 : a1,
      odd ? b0 : r0,
      odd ? b1 : r1,
  };
  return __builtin_bit_cast(v8bf, w);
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

__global__ __launch_bounds__(256) void r4d_gdp_chunk_kernel(GdpArgs g) {
  __shared__ ChunkSmem sm;
  const char* const sbase = (const char*)&sm;
  const int sl = blockIdx.x, h = blockIdx.y, s = blockIdx.z;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, lo = lane & 15, hi = lane >> 4;
  const int b0 = g.cu[s], e0 = g.cu[s + 1];
  if (e0 <= b0 || g.iw < 1) return;
  const int n = g.n;
  const int slot = g.sidx[(long)s * g.is0];
  if (slot < 0) {
    // No state: zero output for this slice's columns of every row, nothing written.
    for (int idx = tid; idx < (e0 - b0) * GVS; idx += 256)
      g.o[(long)(b0 + idx / GVS) * g.op + (long)h * g.V + sl * GVS + idx % GVS] = 0;
    return;
  }
  if (slot >= g.slots) return;
  const bool warm = !g.init || g.init[s] != 0;
  const long sbase_st = (long)slot * g.ss0 + (long)h * g.ss1;

  // State tiles: wave w owns key dims [16w, 16w+16), both 16-row value tiles. Lane holds
  // C[m = 16w + 8hi + r][n = 16et + lo], r = 0..7: rows e = sl*32 + 16et + lo, dims 16w+8hi+r.
  v8f St[2];
#pragma unroll
  for (int et = 0; et < 2; ++et) {
    const int e = sl * GVS + et * 16 + lo, d0 = w * 16 + 8 * hi;
    if (warm) {
      const float* sp = g.state + sbase_st + (long)e * GKD + d0;
      const float4 a = *(const float4*)sp, b = *(const float4*)(sp + 4);
      St[et][0] = a.x; St[et][1] = a.y; St[et][2] = a.z; St[et][3] = a.w;
      St[et][4] = b.x; St[et][5] = b.y; St[et][6] = b.z; St[et][7] = b.w;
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
  //   values   the R tile's: steps 16(w >> 1) + 8hi + r, row 16(w & 1) + lo   pv0, pv1
  //   logits   wave 0: decay logits a of steps 2 lane, +1; wave 1: beta logits b    pl0, pl1
  // Native ext_vector_type scalars avoid LLVM placing staging arrays in scratch across loops.
  const r4d_u32x4 z4 = { 0u, 0u, 0u, 0u };
  r4d_u32x4 pk0 = z4, pk1 = z4, pk2 = z4, pk3 = z4;
  r4d_u32x4 pq0 = z4, pq1 = z4;
  r4d_u32x4 pv0 = z4, pv1 = z4;
  unsigned pl0 = 0u, pl1 = 0u;
  const int krow = tid >> 2, kpart = tid & 3, qrow = tid >> 3, qpart = tid & 7;
  auto fetch = [&](int c0) __attribute__((always_inline)) {
    const int Lc = (int)(steps - c0 < GCL ? steps - c0 : GCL);
    pk0 = pk1 = pk2 = pk3 = z4;
    if (krow < Lc) {
      const int st = c0 + krow, tq = divn(st, n);
      const unsigned short* kp = g.k + (long)(b0 + tq) * g.kp +
                                 (long)(h * n + (st - tq * n)) * GKD + kpart * 32;
      pk0 = *(const r4d_u32x4*)(kp + 0);
      pk1 = *(const r4d_u32x4*)(kp + 8);
      pk2 = *(const r4d_u32x4*)(kp + 16);
      pk3 = *(const r4d_u32x4*)(kp + 24);
    }
    pq0 = pq1 = z4;
    {
      const int i = n - 1 - (c0 - divn(c0, n) * n) + qrow * n;
      if (i < Lc) {
        const unsigned short* qp = g.q + (long)(b0 + divn(c0 + i, n)) * g.qp + (long)h * GKD + qpart * 16;
        pq0 = *(const r4d_u32x4*)qp;
        pq1 = *(const r4d_u32x4*)(qp + 8);
      }
    }
    {
      // Eight consecutive steps: one division, then the token and step advance by counting.
      const int i0 = (w >> 1) * 16 + 8 * hi, st0 = c0 + i0;
      const int tq0 = divn(st0, n);
      int j = st0 - tq0 * n;
      const unsigned short* vb = g.v + (long)(b0 + tq0) * g.vp + (long)h * n * g.V + sl * GVS + (w & 1) * 16 + lo;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        pv0[r] = i0 + r < Lc ? ldg_u16(vb + j * g.V) : 0u;
        if (++j == n) { j = 0; vb += g.vp; }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        pv1[r] = i0 + 4 + r < Lc ? ldg_u16(vb + j * g.V) : 0u;
        if (++j == n) { j = 0; vb += g.vp; }
      }
    }
    if (w < 2) {
      const int i0 = 2 * lane;
      pl0 = 0u;
      pl1 = 0u;
      if (i0 < Lc) {
        const int st = c0 + i0, tq = divn(st, n), t = b0 + tq, j = st - tq * n;
        if (w == 1) pl0 = ldg_u16(g.b + (long)t * g.bp + h * n + j);
        else if (j == 0) pl0 = ldg_u16(g.a + (long)t * g.ap + h);
      }
      if (i0 + 1 < Lc) {
        const int st = c0 + i0 + 1, tq = divn(st, n), t = b0 + tq, j = st - tq * n;
        if (w == 1) pl1 = ldg_u16(g.b + (long)t * g.bp + h * n + j);
        else if (j == 0) pl1 = ldg_u16(g.a + (long)t * g.ap + h);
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
      const int er = et * 16 + lo, d0 = w * 16 + 8 * hi;
      split8_v8f(St[et], &sm.x.h0.hi[er][d0], &sm.x.h0.lo[er][d0]);
    }
    // (b) the keys and their norm factors
    {
      auto acc_ss = [](r4d_u32x4 v, float s0) __attribute__((always_inline)) {
#pragma unroll
        for (int z = 0; z < 4; ++z) {
          const uint32_t wv = v[z];
          const float x0 = bf16w_lo(wv), x1 = bf16w_hi(wv);
          s0 += x0 * x0 + x1 * x1;
        }
        return s0;
      };
      float ss = 0.f;
      ss = acc_ss(pk0, ss); *(r4d_u32x4*)&sm.kr[krow][kpart * 32 + 0] = pk0;
      ss = acc_ss(pk1, ss); *(r4d_u32x4*)&sm.kr[krow][kpart * 32 + 8] = pk1;
      ss = acc_ss(pk2, ss); *(r4d_u32x4*)&sm.kr[krow][kpart * 32 + 16] = pk2;
      ss = acc_ss(pk3, ss); *(r4d_u32x4*)&sm.kr[krow][kpart * 32 + 24] = pk3;
      ss = r4d_xor_sum<4>(ss);
      if (kpart == 0) sm.r[krow] = krow < Lc ? rsqrtf(ss + g.eps) : 0.f;
    }
    // (c) the queries
    {
      const int i = n - 1 - (c0 - divn(c0, n) * n) + qrow * n;
      const bool ok = i < Lc;
      auto acc_ss = [](r4d_u32x4 v, float s0) __attribute__((always_inline)) {
#pragma unroll
        for (int z = 0; z < 4; ++z) {
          const uint32_t wv = v[z];
          const float x0 = bf16w_lo(wv), x1 = bf16w_hi(wv);
          s0 += x0 * x0 + x1 * x1;
        }
        return s0;
      };
      float ss = 0.f;
      ss = acc_ss(pq0, ss); *(r4d_u32x4*)&sm.q.qr[qrow][qpart * 16 + 0] = pq0;
      ss = acc_ss(pq1, ss); *(r4d_u32x4*)&sm.q.qr[qrow][qpart * 16 + 8] = pq1;
      ss = r4d_xor_sum<8>(ss);
      if (qpart == 0) {
        sm.rq[qrow] = ok ? g.scale * rsqrtf(ss + g.eps) : 0.f;
        sm.qstep[qrow] = ok ? i : -1;
        sm.qtok[qrow] = ok ? b0 + divn(c0 + i, n) : 0;
      }
    }
    // (d) wave 0: the decay prefix, two steps a lane, scanned in f64 and converted to base-2
    // so downstream exponentials lower to single hardware v_exp_f32 instructions; (e) wave 1: betas.
    if (w == 0) {
      constexpr double kLog2E = 1.442695040888963407359924681001892137;
      const int i0 = 2 * lane, i1 = i0 + 1;
      const int st0 = c0 + i0, st1 = c0 + i1;
      const float g0 = (i0 < Lc && st0 - divn(st0, n) * n == 0)
                           ? fmaxf(neg_ea * softplus20(bf16w_lo(pl0) + dtb), g.lower) : 0.f;
      const float g1 = (i1 < Lc && st1 - divn(st1, n) * n == 0)
                           ? fmaxf(neg_ea * softplus20(bf16w_lo(pl1) + dtb), g.lower) : 0.f;
      const double l0 = (double)g0, l1 = l0 + (double)g1;
      double inc = l1;
#pragma unroll
      for (int m = 1; m < 32; m <<= 1) {
        const double y = __shfl_up(inc, m, 32);
        if (lane >= m) inc += y;
      }
      const double ex = inc - l1;
      const double G0 = (ex + l0) * kLog2E, G1 = (ex + l1) * kLog2E;
      const float h0f = (float)G0, h1f = (float)G1;
      sm.gh[i0] = h0f;
      sm.gh[i1] = h1f;
      sm.gl[i0] = (float)(G0 - (double)h0f);
      sm.gl[i1] = (float)(G1 - (double)h1f);
      sm.eg[i0] = ex2(h0f);
      sm.eg[i1] = ex2(h1f);
    } else if (w == 1) {
      const int i0 = 2 * lane, i1 = i0 + 1;
      sm.beta[i0] = i0 < Lc ? sigmoidf_(bf16w_lo(pl0)) : 0.f;
      sm.beta[i1] = i1 < Lc ? sigmoidf_(bf16w_lo(pl1)) : 0.f;
    }
    const r4d_u32x4 vc0 = pv0, vc1 = pv1;
    lds_barrier();
    // The next block's reads, in flight through this one's work.
    if (c0 + GCL < steps) fetch(c0 + GCL);
    // Per-step factors that need G_last or r (both written above): read after barrier (2) below.
    if (w == 7) {
      const float lh = sm.gh[GCL - 1], ll = sm.gl[GCL - 1];
#pragma unroll
      for (int z = 0; z < 2; ++z) {
        const int i = 2 * lane + z;
        sm.wsc[i] = ex2((lh - sm.gh[i]) + (ll - sm.gl[i])) * sm.r[i];
      }
    } else if (w == 6) {
      const int sq = sm.qstep[lane];
      sm.egq[lane] = sq >= 0 ? ex2(sm.gh[sq] + sm.gl[sq]) * sm.rq[lane] : 0.f;
    }

    // ======================================================= P1: the block's matrix-core work
    // R tile (wave w: steps 16(w>>1).., rows 16(w&1)..) with the right-hand side in its epilogue.
    {
      const int mt = w >> 1, nt = w & 1;
      unsigned oA = lds_row_off(sbase, &sm.kr[0][0], GKP, mt * 16, lane);
      unsigned oBh = lds_row_off(sbase, &sm.x.h0.hi[0][0], GKP, nt * 16, lane);
      unsigned oBl = lds_row_off(sbase, &sm.x.h0.lo[0][0], GKP, nt * 16, lane);
      LDSOPAQUE(oA); LDSOPAQUE(oBh); LDSOPAQUE(oBl);
      v8f acc = {};
      sched_barrier();
#pragma unroll
      for (int ks = 0; ks < GKD / 16; ++ks) {
        const unsigned ko = (unsigned)(ks * 32);
        const v8bf a = fragO(sbase, oA + ko);
        acc = mma(a, fragO(sbase, oBh + ko), acc);
        acc = mma(a, fragO(sbase, oBl + ko), acc);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        __builtin_amdgcn_sched_group_barrier(0x100, 3, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);
      }
      sched_barrier();
      const int el = nt * 16 + lo;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int i0 = mt * 16 + 8 * hi + r;
        const int i1 = i0 + 4;
        sm.u[i0][el] = sm.beta[i0] * (bf16w_lo(vc0[r]) - sm.eg[i0] * (sm.r[i0] * acc[r]));
        sm.u[i1][el] = sm.beta[i1] * (bf16w_lo(vc1[r]) - sm.eg[i1] * (sm.r[i1] * acc[4 + r]));
      }
    }
    // q.H0 tiles (waves 0-3), held in registers until the queries' LDS is free.
    v8f qh = {};
    if (w < 4) {
      const int mq = w >> 1, nt = w & 1;
      unsigned oA = lds_row_off(sbase, &sm.q.qr[0][0], GKP, mq * 16, lane);
      unsigned oBh = lds_row_off(sbase, &sm.x.h0.hi[0][0], GKP, nt * 16, lane);
      unsigned oBl = lds_row_off(sbase, &sm.x.h0.lo[0][0], GKP, nt * 16, lane);
      LDSOPAQUE(oA); LDSOPAQUE(oBh); LDSOPAQUE(oBl);
      sched_barrier();
#pragma unroll
      for (int ks = 0; ks < GKD / 16; ++ks) {
        const unsigned ko = (unsigned)(ks * 32);
        const v8bf a = fragO(sbase, oA + ko);
        qh = mma(a, fragO(sbase, oBh + ko), qh);
        qh = mma(a, fragO(sbase, oBl + ko), qh);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        __builtin_amdgcn_sched_group_barrier(0x100, 3, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);
      }
      sched_barrier();
    }
    // The Gram tiles: ten lower tiles of k.k (A), then eight of q.k (the output's weights).
    v8f gt[3];
#pragma unroll
    for (int z = 0; z < 3; ++z) {
      const int ti = w + 8 * z;
      gt[z] = (v8f){};
      if (ti >= 18) continue;
      int amt, ant;
      unsigned abase;
      if (ti < 10) {
        // (0,0) (1,0) (1,1) (2,0) (2,1) (2,2) (3,0) (3,1) (3,2) (3,3)
        amt = ti < 1 ? 0 : ti < 3 ? 1 : ti < 6 ? 2 : 3;
        ant = ti - (amt * (amt + 1)) / 2;
        abase = (unsigned)((const char*)&sm.kr[0][0] - sbase);
      } else {
        amt = (ti - 10) >> 2;
        ant = (ti - 10) & 3;
        abase = (unsigned)((const char*)&sm.q.qr[0][0] - sbase);
      }
      unsigned oA = abase + (unsigned)(((amt * 16 + lo) * GKP + 4 * hi) * 2);
      unsigned oB = lds_row_off(sbase, &sm.kr[0][0], GKP, ant * 16, lane);
      LDSOPAQUE(oA); LDSOPAQUE(oB);
      sched_barrier();
#pragma unroll
      for (int ks = 0; ks < GKD / 16; ++ks) {
        const unsigned ko = (unsigned)(ks * 32);
        gt[z] = mma(fragO(sbase, oA + ko), fragO(sbase, oB + ko), gt[z]);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);
      }
      sched_barrier();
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
          const int i = amt * 16 + 8 * hi + r;
          if (i > j)
            sm.x.a[i][j] = sm.beta[i] * (sm.r[i] * rj * gt[z][r]) *
                           ex2((sm.gh[i] - ghj) + (sm.gl[i] - glj));
        }
      } else {
        const int mq = (ti - 10) >> 2, ant = (ti - 10) & 3;
        const int j = ant * 16 + lo;
        const float ghj = sm.gh[j], glj = sm.gl[j], rj = sm.r[j];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int qi = mq * 16 + 8 * hi + r;
          const int sq = sm.qstep[qi];
          float pv2 = 0.f;
          if (sq >= 0 && j <= sq)
            pv2 = sm.rq[qi] * rj * gt[z][r] * ex2((sm.gh[sq] - ghj) + (sm.gl[sq] - glj));
          sm.pm[qi][j] = pv2;
        }
      }
    }
    if (w < 4) {
      const int mq = w >> 1, nt = w & 1, el = nt * 16 + lo;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int qi = mq * 16 + 8 * hi + r;
        sm.q.oacc[qi][el] = sm.egq[qi] * qh[r];
      }
    }
    lds_barrier();
    // ---- the solve, (I + A) U = u, in 16-row blocks. Every wave substitutes the diagonal block
    // itself (the same arithmetic, so the same values) and keeps it in registers, then subtracts
    // it from its own share of the later rows: one barrier a block. A row's sum over earlier rows
    // runs in four partial sums, so the substitution's dependency chain is a quarter of libref's
    // one-at-a-time order (equal to it up to summation order, as gdp_chunk's contract allows).
#pragma unroll 1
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
          g.o[(long)t * g.op + (long)h * g.V + sl * GVS + lane] =
              (unsigned short)(bf16_hi_rne_nan(oa[c]) >> 16);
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
      const bool odd = (lo & 1) != 0;
      const int kr_row0 = 4 * hi + (odd ? 8 : 0);
      unsigned oKr = (unsigned)((const char*)&sm.kr[0][0] - sbase) +
                     (unsigned)((kr_row0 * GKP + w * 16 + (lo & ~1)) * 2);
      unsigned oUh0 = lds_row_off(sbase, &sm.x.wt.hi[0][0], GWTP, 0, lane);
      unsigned oUl0 = lds_row_off(sbase, &sm.x.wt.lo[0][0], GWTP, 0, lane);
      unsigned oUh1 = lds_row_off(sbase, &sm.x.wt.hi[0][0], GWTP, 16, lane);
      unsigned oUl1 = lds_row_off(sbase, &sm.x.wt.lo[0][0], GWTP, 16, lane);
      LDSOPAQUE(oKr); LDSOPAQUE(oUh0); LDSOPAQUE(oUl0); LDSOPAQUE(oUh1); LDSOPAQUE(oUl1);
      sched_barrier();
#pragma unroll
      for (int ks = 0; ks < GCL / 16; ++ks) {
        const unsigned ko = (unsigned)(ks * 32);
        const v8bf a =
            fragTO_b32(sbase, oKr + (unsigned)(ks * 16 * GKP * 2), (unsigned)(GKP * 2), odd);
        St[0] = mma(a, fragO(sbase, oUh0 + ko), St[0]);
        St[0] = mma(a, fragO(sbase, oUl0 + ko), St[0]);
        St[1] = mma(a, fragO(sbase, oUh1 + ko), St[1]);
        St[1] = mma(a, fragO(sbase, oUl1 + ko), St[1]);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __builtin_amdgcn_sched_group_barrier(0x100, 8, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
      }
      sched_barrier();
    }
    lds_barrier();                                            // kr and wt are restaged next block
  }

  // The final state, to the slot it was read from.
#pragma unroll
  for (int et = 0; et < 2; ++et) {
    const int e = sl * GVS + et * 16 + lo, d0 = w * 16 + 8 * hi;
    float* sp = g.state + sbase_st + (long)e * GKD + d0;
    *(float4*)sp = make_float4(St[et][0], St[et][1], St[et][2], St[et][3]);
    *(float4*)(sp + 4) = make_float4(St[et][4], St[et][5], St[et][6], St[et][7]);
  }
}

// =============================================================================== gdp_chunk, split
//
// The same algebra as r4d_gdp_chunk_kernel, with everything that does not touch the state moved
// into a parallel preamble (as gdn_kkt_solve does for the gated delta net). Within a block, with
// T = (I + A)^-1 and x_i = v_i - e^{G_i} r_i R_i (R = K H0^T, the only state-dependent input):
//
//   U  = T diag(beta) x
//   U' = diag(wsc) U          = Tw x,   Tw = diag(wsc) T diag(beta)        [64 x 64], lower
//   O  = egq (q.H0) + Pm U    = egq (q.H0) + Pt x,   Pt = Pm T diag(beta)  [32 x 64]
//
// r4d_gdp_prep_kernel, one workgroup a (block, head), every block at once: the norms, the decay
// prefix, both Gram products (WMMA, exact), T by a blocked inverse in f32 (the four 16 x 16
// diagonal blocks by substitution, then the off-diagonal blocks a band at a time), Pt = Pm T in
// f32, and into scratch Tw and Pt as bf16 pairs (hi = bf16(x), lo = bf16(x - hi)) with e^{G_i}
// r_i, e^{G_last} and egq beside them. Rows are indexed by absolute step (Tw, the step factors)
// or by the query's token (Pt, egq), so a block's rows are contiguous and a launch's are disjoint.
//
// r4d_gdp_scan_kernel, one workgroup a (32-row slice, head, sequence), the blocks in order: R and
// q.H0 on WMMA with x in R's epilogue, then Tw x and Pt x on WMMA (both sides as bf16 pairs, three
// products: hi.hi + hi.lo + lo.hi, about 2^-16 of each term), then the state update. Five
// barriers a block, no exponentials and no substitution.

struct GdpScr {
  unsigned short* tw;                // [H][S][128]  Tw lower block triangle packed densely per block (5120 shorts)
  unsigned short* pt;                // [H][T][128]  Pt packed densely per block (causal pt0, then full pt1)
  float2* fac;                       // [H][S]       { e^{G_i} r_i, e^{G_last} of i's block }
  float* eq;                         // [H][T]       e^{G_q} r_q
  int S, T;                          // steps (T * householder) and tokens
};

// Packed Tw block offsets in LDS (16 rows per block, 8-byte aligned pitches 20/36/52/68 shorts
// for zero 16-row bank conflicts). Shared by r4d_gdp_scan_kernel and r4d_gdp_scan_v16_kernel.
enum {
  kTwB0 = 0,          // 16 x 20 shorts = 320
  kTwB1 = 320,        // 16 x 36 shorts = 576
  kTwB2 = 896,        // 16 x 52 shorts = 832
  kTwB3 = 1728,       // 16 x 68 shorts = 1088
  kTwTot = 2816,
};

// Unrolled bf16-pair WMMA K-loop (hi*hi + hi*lo + lo*hi) with 2-step sched_group_barrier groups
// so the next K-step's LDS loads overlap the current step's matrix instructions.
template <int KSTEPS>
__device__ __forceinline__ void gdp_mma_pair_k(
    const char* sbase, unsigned oAh, unsigned oAl, unsigned oBh, unsigned oBl,
    v8f& a0, v8f& a1, v8f& a2) {
  LDSOPAQUE(oAh); LDSOPAQUE(oAl); LDSOPAQUE(oBh); LDSOPAQUE(oBl);
  sched_barrier();
#pragma unroll
  for (int ks = 0; ks < KSTEPS; ++ks) {
    const unsigned ko = (unsigned)(ks * 32);
    const v8bf ah = fragO(sbase, oAh + ko);
    const v8bf al = fragO(sbase, oAl + ko);
    const v8bf bh = fragO(sbase, oBh + ko);
    const v8bf bl = fragO(sbase, oBl + ko);
    a0 = mma(ah, bh, a0);
    a1 = mma(ah, bl, a1);
    a2 = mma(al, bh, a2);
  }
  if constexpr (KSTEPS == 4) {
    __builtin_amdgcn_sched_group_barrier(0x100, 8, 0);
    __builtin_amdgcn_sched_group_barrier(0x008, 6, 0);
    __builtin_amdgcn_sched_group_barrier(0x100, 8, 0);
    __builtin_amdgcn_sched_group_barrier(0x008, 6, 0);
  } else if constexpr (KSTEPS == 3) {
    __builtin_amdgcn_sched_group_barrier(0x100, 8, 0);
    __builtin_amdgcn_sched_group_barrier(0x008, 6, 0);
    __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);
    __builtin_amdgcn_sched_group_barrier(0x008, 3, 0);
  } else if constexpr (KSTEPS == 2) {
    __builtin_amdgcn_sched_group_barrier(0x100, 8, 0);
    __builtin_amdgcn_sched_group_barrier(0x008, 6, 0);
  } else {
    __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);
    __builtin_amdgcn_sched_group_barrier(0x008, 3, 0);
  }
  sched_barrier();
}

// Prefetch a block's densely packed Tw (640 16B vectors across B0/B1/B2a/B2b/B3, 10 KB contiguous)
// and causal Pt (256..384 16B vectors) into four native vector registers pm0..pm3.
template <int HN>
__device__ __forceinline__ void gdp_fetch_tw_pt(
    const unsigned short* twb, const unsigned short* ptb,
    int Lc, int nq, int tid, int pm1_row,
    r4d_u32x4& pm0, r4d_u32x4& pm1, r4d_u32x4& pm2, r4d_u32x4& pm3) {
  const r4d_u32x4 z4 = { 0u, 0u, 0u, 0u };
  pm0 = (48 + (tid >> 4)) < Lc ? *(const r4d_u32x4*)(twb + 3072 + tid * 8) : z4;
  pm1 = pm1_row < Lc ? *(const r4d_u32x4*)(twb + tid * 8) : z4;
  pm2 = z4;
  pm3 = z4;
  if (tid < 128) {
    pm2 = (32 + (tid >> 3)) < Lc ? *(const r4d_u32x4*)(twb + 2048 + tid * 8) : z4;
  } else if constexpr (HN == 2) {
    const int u = tid - 128, rq = u >> 3;
    pm2 = rq < nq ? *(const r4d_u32x4*)(ptb + u * 8) : z4;
  } else if constexpr (HN == 3) {
    const int u = tid - 128;
    if (u < 64) {
      const int rq = u >> 2, pq = u & 3;
      pm2 = rq < nq ? *(const r4d_u32x4*)(ptb + rq * 96 + pq * 8) : z4;
    } else {
      const int rq = (u - 64) >> 2, pq = u & 3;
      pm2 = rq < nq ? *(const r4d_u32x4*)(ptb + rq * 96 + 48 + pq * 8) : z4;
    }
  }
  if constexpr (HN == 2) {
    const int rq = tid >> 4;
    pm3 = (16 + rq) < nq ? *(const r4d_u32x4*)(ptb + 1024 + tid * 8) : z4;
  } else if constexpr (HN == 3) {
    if (tid < 64) {
      const int rq = tid >> 2, pq = tid & 3;
      const int off = pq < 2 ? 32 + pq * 8 : 80 + (pq - 2) * 8;
      pm3 = rq < nq ? *(const r4d_u32x4*)(ptb + rq * 96 + off) : z4;
    } else if (tid < 160) {
      const int v = tid - 64, rq = v >> 4;
      pm3 = (16 + rq) < nq ? *(const r4d_u32x4*)(ptb + 1536 + v * 8) : z4;
    }
  } else {
    const int rq = tid >> 4;
    pm3 = rq < nq ? *(const r4d_u32x4*)(ptb + tid * 8) : z4;
  }
}

// Stage pm0..pm3 into bank-conflict-free LDS buffers (Tw lower triangle + causal Pt).
template <int HN, int KPT0P>
__device__ __forceinline__ void gdp_stage_tw_pt(
    unsigned short* twh, unsigned short* twl,
    unsigned short (*pt0h)[KPT0P], unsigned short (*pt0l)[KPT0P],
    unsigned short (*pt1h)[GWTP16], unsigned short (*pt1l)[GWTP16],
    int tid, r4d_u32x4 pm0, r4d_u32x4 pm1, r4d_u32x4 pm2, r4d_u32x4 pm3) {
  {
    const int r3 = tid >> 4, p3 = tid & 15;
    unsigned short* d0 = p3 < 8 ? &twh[kTwB3 + r3 * 68 + p3 * 8]
                                : &twl[kTwB3 + r3 * 68 + (p3 - 8) * 8];
    st_u4_u2(d0, pm0);
  }
  if (tid < 64) {
    const int r0 = tid >> 2, p0 = tid & 3;
    unsigned short* d1 = p0 < 2 ? &twh[kTwB0 + r0 * 20 + p0 * 8]
                                : &twl[kTwB0 + r0 * 20 + (p0 - 2) * 8];
    st_u4_u2(d1, pm1);
  } else if (tid < 192) {
    const int u = tid - 64, r1 = u >> 3, p1 = u & 7;
    unsigned short* d1 = p1 < 4 ? &twh[kTwB1 + r1 * 36 + p1 * 8]
                                : &twl[kTwB1 + r1 * 36 + (p1 - 4) * 8];
    st_u4_u2(d1, pm1);
  } else {
    const int u = tid - 192, r2 = u >> 2, p2 = u & 3;
    st_u4_u2(&twh[kTwB2 + r2 * 52 + p2 * 8], pm1);
  }
  if (tid < 128) {
    const int r2 = tid >> 3, p2 = tid & 7;
    unsigned short* d2 = p2 < 2 ? &twh[kTwB2 + r2 * 52 + 32 + p2 * 8]
                                : &twl[kTwB2 + r2 * 52 + (p2 - 2) * 8];
    st_u4_u2(d2, pm2);
  } else if constexpr (HN == 2) {
    const int u = tid - 128, rq = u >> 3, pq = u & 7;
    unsigned short* d2 = pq < 4 ? &pt0h[rq][pq * 8] : &pt0l[rq][(pq - 4) * 8];
    st_u4_u2(d2, pm2);
  } else if constexpr (HN == 3) {
    const int u = tid - 128;
    if (u < 64) st_u4_u2(&pt0h[u >> 2][(u & 3) * 8], pm2);
    else        st_u4_u2(&pt0l[(u - 64) >> 2][(u & 3) * 8], pm2);
  }
  if constexpr (HN == 2) {
    const int rq = tid >> 4, pq = tid & 15;
    unsigned short* d3 = pq < 8 ? &pt1h[rq][pq * 8] : &pt1l[rq][(pq - 8) * 8];
    st_u4_u2(d3, pm3);
  } else if constexpr (HN == 3) {
    if (tid < 64) {
      const int rq = tid >> 2, pq = tid & 3;
      unsigned short* d3 = pq < 2 ? &pt0h[rq][32 + pq * 8]
                                  : &pt0l[rq][32 + (pq - 2) * 8];
      st_u4_u2(d3, pm3);
    } else if (tid < 160) {
      const int v = tid - 64, rq = v >> 4, pq = v & 15;
      unsigned short* d3 = pq < 8 ? &pt1h[rq][pq * 8] : &pt1l[rq][(pq - 8) * 8];
      st_u4_u2(d3, pm3);
    }
  } else {
    const int rq = tid >> 4, pq = tid & 15;
    unsigned short* d3 = pq < 8 ? &pt0h[rq][pq * 8] : &pt0l[rq][(pq - 8) * 8];
    st_u4_u2(d3, pm3);
  }
}

// 28.0 KB, four workgroups a WGP: the raw rows die with the Gram products, and T, A and the
// inverse's merge temporaries reuse their bytes, then T^T and Pm as bf16 pairs. A and T keep only
// their lower 16 x 16 block triangle (ten blocks): row i is 16 (i / 16 + 1) floats long.
#define GLT 2560
__device__ __forceinline__ int LT(int i, int j) {
  const int b = i >> 4;
  return 16 * (b + 1) * (8 * b + (i & 15)) + j;
}
struct alignas(16) PrepSmem {
  union {
    struct {
      unsigned short kr[GCL][GKP16];   // raw keys, zero past the sequence's end
      unsigned short qr[GQR][GKP16];   // raw queries
    } in;
    struct {
      float t[GLT];                    // T = (I + A)^-1, lower block triangle (LT)
      float a[GLT];                    // A, the same (the diagonal blocks' upper halves stale)
      float y[32][40];                 // 32-merge / 64-merge intermediate (padded +8 for 0 bank conflicts)
    } out;
    struct {
      unsigned short th[GCL][GWTP16], tl[GCL][GWTP16];   // T^T as a bf16 pair, [j][k]
      unsigned short ph[GQR][GWTP16], pl[GQR][GWTP16];   // Pm as a bf16 pair, [q][k]
    } pr;
  } u;
  float gh[GCL], gl[GCL], eg[GCL], wsc[GCL], r[GCL], beta[GCL];
  float rq[GQR];
  int qstep[GQR], qtok[GQR];
};

template <int HN>
__global__ __launch_bounds__(256) void r4d_gdp_prep_kernel(GdpArgs g, GdpScr sc) {
  __shared__ PrepSmem sm;
  constexpr int kPt0K = (HN == 2) ? 2 : (HN == 3) ? 3 : 4;
  constexpr int kMaxPmTi = (HN == 4) ? 14 : 18;
  constexpr double kLog2E = 1.442695040888963407359924681001892137;
  const char* const sbase = (const char*)&sm;
  const int h = blockIdx.y, xb = blockIdx.x;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, lo = lane & 15, hi = lane >> 4;
  // ---- this workgroup's (sequence, block): blocks are numbered sequence by sequence; every wave
  // walks cu itself (32 sequences a pass), so no LDS and no barrier.
  int s = -1, kb = 0;
  if (g.N == 1) {
    const int len = g.cu[1] - g.cu[0];
    const int nb = len > 0 ? (len * HN + GCL - 1) / GCL : 0;
    if (xb < nb) { s = 0; kb = xb; }
  } else {
    int base = 0;
    for (int s0 = 0; s0 < g.N; s0 += 32) {
      const int si = s0 + lane;
      int nb = 0;
      if (si < g.N) {
        const int len = g.cu[si + 1] - g.cu[si];
        nb = len > 0 ? (len * HN + GCL - 1) / GCL : 0;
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
  const int steps = (e0 - b0) * HN, c0 = kb * GCL;
  const int Lc = steps - c0 < GCL ? steps - c0 : GCL;
  const long srow = (long)h * sc.S + (long)b0 * HN + c0;
  const float neg_ea = -expf(g.alog[h]), dtb = g.dtb[h];

  // ---- every global read first (keys, queries, the decay and beta logits), coalesced to full
  // 128-byte cache lines (8 lanes x 16B for both keys and queries).
  const int krow0 = tid >> 3, kpart = tid & 7, qrow = tid >> 3, qpart = tid & 7;
  const int c0_div = divn_c<HN>(c0);
  const int qbase = HN - 1 - (c0 - c0_div * HN);
  const int qi_ = qbase + qrow * HN;
  const r4d_u32x4 zero = { 0u, 0u, 0u, 0u };
  r4d_u32x4 pk[4], pq[2] = { zero, zero };
  unsigned pl0 = 0u, pl1 = 0u;
#pragma unroll
  for (int c = 0; c < 4; ++c) pk[c] = zero;
  if constexpr (HN == 2) {
    const long kp = g.kp;
    const unsigned short* kb_p =
        g.k + (long)(b0 + (c0 >> 1) + (krow0 >> 1)) * kp + (long)(h * 2 + (krow0 & 1)) * GKD + kpart * 8;
    if (krow0 < Lc) {
      pk[0] = *(const r4d_u32x4*)kb_p;
      pk[1] = *(const r4d_u32x4*)(kb_p + 64);
    }
    if (krow0 + 32 < Lc) {
      const unsigned short* kb1 = kb_p + 16 * kp;
      pk[2] = *(const r4d_u32x4*)kb1;
      pk[3] = *(const r4d_u32x4*)(kb1 + 64);
    }
  } else if constexpr (HN == 4) {
    const long kp = g.kp;
    const unsigned short* kb_p =
        g.k + (long)(b0 + (c0 >> 2) + (krow0 >> 2)) * kp + (long)(h * 4 + (krow0 & 3)) * GKD + kpart * 8;
    if (krow0 < Lc) {
      pk[0] = *(const r4d_u32x4*)kb_p;
      pk[1] = *(const r4d_u32x4*)(kb_p + 64);
    }
    if (krow0 + 32 < Lc) {
      const unsigned short* kb1 = kb_p + 8 * kp;
      pk[2] = *(const r4d_u32x4*)kb1;
      pk[3] = *(const r4d_u32x4*)(kb1 + 64);
    }
  } else {
    const int st0 = c0 + krow0, tq0 = divn_c<3>(st0), j0 = st0 - tq0 * 3;
    if (krow0 < Lc) {
      const unsigned short* kp0 =
          g.k + (long)(b0 + tq0) * g.kp + (long)(h * 3 + j0) * GKD + kpart * 8;
      pk[0] = *(const r4d_u32x4*)kp0;
      pk[1] = *(const r4d_u32x4*)(kp0 + 64);
    }
    if (krow0 + 32 < Lc) {
      const int tq1 = tq0 + 10 + (j0 >= 1), j1 = (j0 == 0) ? 2 : (j0 - 1);
      const unsigned short* kp1 =
          g.k + (long)(b0 + tq1) * g.kp + (long)(h * 3 + j1) * GKD + kpart * 8;
      pk[2] = *(const r4d_u32x4*)kp1;
      pk[3] = *(const r4d_u32x4*)(kp1 + 64);
    }
  }
  if ((HN < 4 || qrow < 16) && qi_ < Lc) {
    const unsigned short* qp = g.q + (long)(b0 + c0_div + qrow) * g.qp + (long)h * GKD + qpart * 8;
    pq[0] = *(const r4d_u32x4*)qp;
    pq[1] = *(const r4d_u32x4*)(qp + 64);
  }
  if (w < 2) {
    const int i0 = 2 * lane;
    if constexpr (HN == 2) {
      const int tok = b0 + c0_div + lane;
      if (w == 0) {
        if (i0 < Lc) pl0 = ldg_u16(g.a + (long)tok * g.ap + h);
      } else {
        if (i0 < Lc) pl0 = ldg_u16(g.b + (long)tok * g.bp + h * 2);
        if (i0 + 1 < Lc) pl1 = ldg_u16(g.b + (long)tok * g.bp + h * 2 + 1);
      }
    } else if constexpr (HN == 4) {
      const int tok = b0 + c0_div + (lane >> 1);
      if (w == 0) {
        if (i0 < Lc && (lane & 1) == 0) pl0 = ldg_u16(g.a + (long)tok * g.ap + h);
      } else {
        const int j0 = (lane & 1) * 2;
        if (i0 < Lc) pl0 = ldg_u16(g.b + (long)tok * g.bp + h * 4 + j0);
        if (i0 + 1 < Lc) pl1 = ldg_u16(g.b + (long)tok * g.bp + h * 4 + j0 + 1);
      }
    } else {
      if (i0 < Lc) {
        const int st = c0 + i0, tq = divn_c<3>(st), j = st - tq * 3;
        if (w == 1) pl0 = ldg_u16(g.b + (long)(b0 + tq) * g.bp + h * 3 + j);
        else if (j == 0) pl0 = ldg_u16(g.a + (long)(b0 + tq) * g.ap + h);
      }
      if (i0 + 1 < Lc) {
        const int st = c0 + i0 + 1, tq = divn_c<3>(st), j = st - tq * 3;
        if (w == 1) pl1 = ldg_u16(g.b + (long)(b0 + tq) * g.bp + h * 3 + j);
        else if (j == 0) pl1 = ldg_u16(g.a + (long)(b0 + tq) * g.ap + h);
      }
    }
  }
  {
    auto norm_store_k = [&](int row, r4d_u32x4 v0, r4d_u32x4 v1) __attribute__((always_inline)) {
      float ss = 0.f;
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        const uint32_t w0 = v0[z], w1 = v1[z];
        const float a0 = bf16w_lo(w0), a1 = bf16w_hi(w0);
        const float b0_ = bf16w_lo(w1), b1 = bf16w_hi(w1);
        ss += (a0 * a0 + a1 * a1) + (b0_ * b0_ + b1 * b1);
      }
      st_u4_u2(&sm.u.in.kr[row][kpart * 8], v0);
      st_u4_u2(&sm.u.in.kr[row][64 + kpart * 8], v1);
      ss = r4d_xor_sum<8>(ss);
      if (kpart == 0) sm.r[row] = row < Lc ? rsqrtf(ss + g.eps) : 0.f;
    };
    norm_store_k(krow0, pk[0], pk[1]);
    norm_store_k(krow0 + 32, pk[2], pk[3]);
  }
  {
    const int i = qi_;
    const bool ok = (HN < 4 || qrow < 16) && i < Lc;
    float ss = 0.f;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        const uint32_t wv = pq[c][z];
        const float x0 = bf16w_lo(wv), x1 = bf16w_hi(wv);
        ss += x0 * x0 + x1 * x1;
      }
      if (HN < 4 || qrow < 16) st_u4_u2(&sm.u.in.qr[qrow][64 * c + qpart * 8], pq[c]);
    }
    ss = r4d_xor_sum<8>(ss);
    if (qpart == 0) {
      sm.rq[qrow] = ok ? g.scale * rsqrtf(ss + g.eps) : 0.f;
      sm.qstep[qrow] = ok ? i : -1;
      sm.qtok[qrow] = ok ? b0 + c0_div + qrow : 0;
    }
  }
  if (w == 0) {
    const int i0 = 2 * lane, i1 = i0 + 1;
    if constexpr (HN == 2 || HN == 4) {
      const bool has_g0 = (HN == 2) ? (i0 < Lc) : (i0 < Lc && (lane & 1) == 0);
      const float g0 = has_g0 ? fmaxf(neg_ea * softplus20(bf16w_lo(pl0) + dtb), g.lower) : 0.f;
      double inc = (double)g0;
#pragma unroll
      for (int m = 1; m < 32; m <<= 1) {
        const double y = __shfl_up(inc, m, 32);
        if (lane >= m) inc += y;
      }
      const double G0 = inc * kLog2E;
      const float h0f = (float)G0, l0f = (float)(G0 - (double)h0f), e0f = ex2(h0f);
      sm.gh[i0] = h0f; sm.gh[i1] = h0f;
      sm.gl[i0] = l0f; sm.gl[i1] = l0f;
      sm.eg[i0] = e0f; sm.eg[i1] = e0f;
    } else {
      const int st0 = c0 + i0, st1 = c0 + i1;
      const float g0 = (i0 < Lc && st0 - divn_c<3>(st0) * 3 == 0)
                           ? fmaxf(neg_ea * softplus20(bf16w_lo(pl0) + dtb), g.lower) : 0.f;
      const float g1 = (i1 < Lc && st1 - divn_c<3>(st1) * 3 == 0)
                           ? fmaxf(neg_ea * softplus20(bf16w_lo(pl1) + dtb), g.lower) : 0.f;
      const double l0 = (double)g0, l1 = l0 + (double)g1;
      double inc = l1;
#pragma unroll
      for (int m = 1; m < 32; m <<= 1) {
        const double y = __shfl_up(inc, m, 32);
        if (lane >= m) inc += y;
      }
      const double ex = inc - l1;
      const double G0 = (ex + l0) * kLog2E, G1 = (ex + l1) * kLog2E;
      const float h0f = (float)G0, h1f = (float)G1;
      sm.gh[i0] = h0f;
      sm.gh[i1] = h1f;
      sm.gl[i0] = (float)(G0 - (double)h0f);
      sm.gl[i1] = (float)(G1 - (double)h1f);
      sm.eg[i0] = ex2(h0f);
      sm.eg[i1] = ex2(h1f);
    }
  } else if (w == 1) {
    const int i0 = 2 * lane, i1 = i0 + 1;
    sm.beta[i0] = i0 < Lc ? gdp_sigmoidf(bf16w_lo(pl0)) : 0.f;
    sm.beta[i1] = i1 < Lc ? gdp_sigmoidf(bf16w_lo(pl1)) : 0.f;
  }
  lds_barrier();

  // ---- the Gram tiles: ten lower tiles of k.k (ti 0..9), then 4..8 of q.k (ti 10..kMaxPmTi-1).
  // Put the two extra Pm tiles (ti 16..17) on waves 2..3 so waves 0..1 carry no Pm tiles into the
  // diagonal T solve and waves 2..7 scale all Pm tiles in parallel with it.
  // q.k tiles swap A=kr, B=qr so each lane holds 8 contiguous k-columns of one query row qi,
  // allowing bank-conflict-free split8_v8f_u2 stores into sm.u.pr.ph/pl.
  if (w == 7) {
    const float lh = sm.gh[GCL - 1], ll = sm.gl[GCL - 1];
#pragma unroll
    for (int z = 0; z < 2; ++z) {
      const int i = 2 * lane + z;
      sm.wsc[i] = ex2((lh - sm.gh[i]) + (ll - sm.gl[i])) * sm.r[i];
    }
  }
  v8f gt[3];
#pragma unroll
  for (int z = 0; z < 3; ++z) {
    const int ti = z < 2 ? (w + 8 * z) : ((w == 2 || w == 3) ? (14 + w) : 99);
    gt[z] = (v8f){};
    if (ti >= kMaxPmTi) continue;
    unsigned oA, oB;
    if (ti < 10) {
      const int amt = ti < 1 ? 0 : ti < 3 ? 1 : ti < 6 ? 2 : 3;
      const int ant = ti - (amt * (amt + 1)) / 2;
      oA = lds_row_off(sbase, &sm.u.in.kr[0][0], GKP16, amt * 16, lane);
      oB = lds_row_off(sbase, &sm.u.in.kr[0][0], GKP16, ant * 16, lane);
    } else {
      const int mq = (ti - 10) >> 2, ant = (ti - 10) & 3;
      oA = lds_row_off(sbase, &sm.u.in.kr[0][0], GKP16, ant * 16, lane);
      oB = lds_row_off(sbase, &sm.u.in.qr[0][0], GKP16, mq * 16, lane);
    }
    LDSOPAQUE(oA); LDSOPAQUE(oB);
    sched_barrier();
#pragma unroll
    for (int ks = 0; ks < GKD / 16; ++ks) {
      const unsigned ko = (unsigned)(ks * 32);
      gt[z] = mma(fragO(sbase, oA + ko), fragO(sbase, oB + ko), gt[z]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);
      __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);
    }
    sched_barrier();
  }
  lds_barrier();                                              // the raw rows are dead

  // ---- A into LDS; Pm scaling and sc.fac/sc.eq stores overlap the 16x16 diagonal T solve below.
#pragma unroll
  for (int z = 0; z < 2; ++z) {
    const int ti = w + 8 * z;
    if (ti >= 10) continue;
    const int amt = ti < 1 ? 0 : ti < 3 ? 1 : ti < 6 ? 2 : 3;
    const int ant = ti - (amt * (amt + 1)) / 2;
    const int j = ant * 16 + lo;
    const float ghj = sm.gh[j], glj = sm.gl[j], rj = sm.r[j];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int i = amt * 16 + 8 * hi + r;
      if (i > j)
        sm.u.out.a[LT(i, j)] = sm.beta[i] * (sm.r[i] * rj * gt[z][r]) * ex2((sm.gh[i] - ghj) + (sm.gl[i] - glj));
    }
  }
  lds_barrier();

  // ---- T = (I + A)^-1 in f32: (1) four 16 x 16 diagonal blocks by substitution against I, one
  // lane a column (waves 0-1), overlapped with Pm scaling and sc.fac/sc.eq writes on waves 2-7;
  // (2) 32-merge of (1,0) and (3,2); (3) 64-merge of [32:64, 0:32].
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
  } else {
    auto scale_pm = [&](int ti, v8f& gv) __attribute__((always_inline)) {
      const int mq = (ti - 10) >> 2, ant = (ti - 10) & 3;
      const int qi = mq * 16 + lo;
      const int sq = sm.qstep[qi];
      const float rqi = sm.rq[qi];
      const float ghq = sq >= 0 ? sm.gh[sq] : 0.f;
      const float glq = sq >= 0 ? sm.gl[sq] : 0.f;
      const int k0 = ant * 16 + 8 * hi;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int k = k0 + r;
        float pv2 = 0.f;
        if (sq >= 0 && k <= sq)
          pv2 = rqi * sm.r[k] * gv[r] * ex2((ghq - sm.gh[k]) + (glq - sm.gl[k]));
        gv[r] = pv2;
      }
    };
    const int ti1 = w + 8;
    if (ti1 < kMaxPmTi) scale_pm(ti1, gt[1]);
    if constexpr (HN < 4) {
      if (w == 2 || w == 3) scale_pm(14 + w, gt[2]);
    }
    if (tid >= 128 && tid < 128 + GCL) {
      const int fi = tid - 128;
      if (fi < Lc) sc.fac[srow + fi] = make_float2(sm.eg[fi] * sm.r[fi], sm.eg[GCL - 1]);
    } else if (tid >= 192 && tid < 192 + GQR) {
      const int qi = tid - 192, sq = sm.qstep[qi];
      if (sq >= 0) sc.eq[(long)h * sc.T + sm.qtok[qi]] = ex2(sm.gh[sq] + sm.gl[sq]) * sm.rq[qi];
    }
  }
  lds_barrier();
  // 32-merge: T_10 = -D_1 A_10 D_0 (waves 0-3) and T_32 = -D_3 A_32 D_2 (waves 4-7), 2 rows/lane.
  {
    const int blk = w >> 2, bj = 2 * blk, bi = bj + 1, c = lo;
    const int r0 = ((w & 3) << 2) | (hi << 1);
    float y[2] = { 0.f, 0.f };
#pragma unroll
    for (int k = 0; k < 16; k += 4) {
      const int kk = 16 * bj + k;
      const float t0 = sm.u.out.t[LT(kk, 16 * bj + c)], t1 = sm.u.out.t[LT(kk + 1, 16 * bj + c)];
      const float t2 = sm.u.out.t[LT(kk + 2, 16 * bj + c)], t3 = sm.u.out.t[LT(kk + 3, 16 * bj + c)];
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const float4 av = *(const float4*)&sm.u.out.a[LT(16 * bi + r0 + rr, kk)];
        y[rr] = __builtin_fmaf(av.x, t0, y[rr]);
        y[rr] = __builtin_fmaf(av.y, t1, y[rr]);
        y[rr] = __builtin_fmaf(av.z, t2, y[rr]);
        y[rr] = __builtin_fmaf(av.w, t3, y[rr]);
      }
    }
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) sm.u.out.y[blk * 16 + r0 + rr][c] = y[rr];
    lds_barrier();
    float o[2] = { 0.f, 0.f };
#pragma unroll
    for (int m = 0; m < 16; m += 4) {
      const float y0 = sm.u.out.y[blk * 16 + m][c],     y1 = sm.u.out.y[blk * 16 + m + 1][c];
      const float y2 = sm.u.out.y[blk * 16 + m + 2][c], y3 = sm.u.out.y[blk * 16 + m + 3][c];
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const float4 dv = *(const float4*)&sm.u.out.t[LT(16 * bi + r0 + rr, 16 * bi + m)];
        o[rr] = __builtin_fmaf(dv.x, y0, o[rr]);
        o[rr] = __builtin_fmaf(dv.y, y1, o[rr]);
        o[rr] = __builtin_fmaf(dv.z, y2, o[rr]);
        o[rr] = __builtin_fmaf(dv.w, y3, o[rr]);
      }
    }
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) sm.u.out.t[LT(16 * bi + r0 + rr, 16 * bj + c)] = -o[rr];
    lds_barrier();
  }
  // 64-merge: T[32:64, 0:32] = -Q^-1 (R P^-1), all 8 waves balanced across both column halves.
  {
    const int c = lo, r0 = (w << 2) | (hi << 1);
    float y0[2] = { 0.f, 0.f }, y1[2] = { 0.f, 0.f };
#pragma unroll
    for (int k = 0; k < 16; k += 4) {
      const float t0 = sm.u.out.t[LT(k, c)],     t1 = sm.u.out.t[LT(k + 1, c)];
      const float t2 = sm.u.out.t[LT(k + 2, c)], t3 = sm.u.out.t[LT(k + 3, c)];
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const float4 av = *(const float4*)&sm.u.out.a[LT(32 + r0 + rr, k)];
        y0[rr] = __builtin_fmaf(av.x, t0, y0[rr]);
        y0[rr] = __builtin_fmaf(av.y, t1, y0[rr]);
        y0[rr] = __builtin_fmaf(av.z, t2, y0[rr]);
        y0[rr] = __builtin_fmaf(av.w, t3, y0[rr]);
      }
    }
#pragma unroll
    for (int k = 16; k < 32; k += 4) {
      const float t00 = sm.u.out.t[LT(k, c)],      t01 = sm.u.out.t[LT(k + 1, c)];
      const float t02 = sm.u.out.t[LT(k + 2, c)],  t03 = sm.u.out.t[LT(k + 3, c)];
      const float t10 = sm.u.out.t[LT(k, 16 + c)], t11 = sm.u.out.t[LT(k + 1, 16 + c)];
      const float t12 = sm.u.out.t[LT(k + 2, 16 + c)], t13 = sm.u.out.t[LT(k + 3, 16 + c)];
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const float4 av = *(const float4*)&sm.u.out.a[LT(32 + r0 + rr, k)];
        y0[rr] = __builtin_fmaf(av.x, t00, y0[rr]);
        y0[rr] = __builtin_fmaf(av.y, t01, y0[rr]);
        y0[rr] = __builtin_fmaf(av.z, t02, y0[rr]);
        y0[rr] = __builtin_fmaf(av.w, t03, y0[rr]);
        y1[rr] = __builtin_fmaf(av.x, t10, y1[rr]);
        y1[rr] = __builtin_fmaf(av.y, t11, y1[rr]);
        y1[rr] = __builtin_fmaf(av.z, t12, y1[rr]);
        y1[rr] = __builtin_fmaf(av.w, t13, y1[rr]);
      }
    }
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      sm.u.out.y[r0 + rr][c] = y0[rr];
      sm.u.out.y[r0 + rr][16 + c] = y1[rr];
    }
    lds_barrier();
    const int r2 = (w << 1) | hi, r3 = 16 + r2;
    float o20 = 0.f, o21 = 0.f, o30 = 0.f, o31 = 0.f;
#pragma unroll
    for (int m = 0; m < 16; m += 4) {
      const float y00 = sm.u.out.y[m][c],      y01 = sm.u.out.y[m + 1][c];
      const float y02 = sm.u.out.y[m + 2][c],  y03 = sm.u.out.y[m + 3][c];
      const float y10 = sm.u.out.y[m][16 + c], y11 = sm.u.out.y[m + 1][16 + c];
      const float y12 = sm.u.out.y[m + 2][16 + c], y13 = sm.u.out.y[m + 3][16 + c];
      const float4 d2 = *(const float4*)&sm.u.out.t[LT(32 + r2, 32 + m)];
      o20 = __builtin_fmaf(d2.x, y00, o20); o20 = __builtin_fmaf(d2.y, y01, o20);
      o20 = __builtin_fmaf(d2.z, y02, o20); o20 = __builtin_fmaf(d2.w, y03, o20);
      o21 = __builtin_fmaf(d2.x, y10, o21); o21 = __builtin_fmaf(d2.y, y11, o21);
      o21 = __builtin_fmaf(d2.z, y12, o21); o21 = __builtin_fmaf(d2.w, y13, o21);
      const float4 d3 = *(const float4*)&sm.u.out.t[LT(32 + r3, 32 + m)];
      o30 = __builtin_fmaf(d3.x, y00, o30); o30 = __builtin_fmaf(d3.y, y01, o30);
      o30 = __builtin_fmaf(d3.z, y02, o30); o30 = __builtin_fmaf(d3.w, y03, o30);
      o31 = __builtin_fmaf(d3.x, y10, o31); o31 = __builtin_fmaf(d3.y, y11, o31);
      o31 = __builtin_fmaf(d3.z, y12, o31); o31 = __builtin_fmaf(d3.w, y13, o31);
    }
#pragma unroll
    for (int m = 16; m < 32; m += 4) {
      const float y00 = sm.u.out.y[m][c],      y01 = sm.u.out.y[m + 1][c];
      const float y02 = sm.u.out.y[m + 2][c],  y03 = sm.u.out.y[m + 3][c];
      const float y10 = sm.u.out.y[m][16 + c], y11 = sm.u.out.y[m + 1][16 + c];
      const float y12 = sm.u.out.y[m + 2][16 + c], y13 = sm.u.out.y[m + 3][16 + c];
      const float4 d3 = *(const float4*)&sm.u.out.t[LT(32 + r3, 32 + m)];
      o30 = __builtin_fmaf(d3.x, y00, o30); o30 = __builtin_fmaf(d3.y, y01, o30);
      o30 = __builtin_fmaf(d3.z, y02, o30); o30 = __builtin_fmaf(d3.w, y03, o30);
      o31 = __builtin_fmaf(d3.x, y10, o31); o31 = __builtin_fmaf(d3.y, y11, o31);
      o31 = __builtin_fmaf(d3.z, y12, o31); o31 = __builtin_fmaf(d3.w, y13, o31);
    }
    sm.u.out.t[LT(32 + r2, c)] = -o20;
    sm.u.out.t[LT(32 + r2, 16 + c)] = -o21;
    sm.u.out.t[LT(32 + r3, c)] = -o30;
    sm.u.out.t[LT(32 + r3, 16 + c)] = -o31;
    lds_barrier();
  }
  // ---- out. Pack Tw's lower block triangle densely into sc.tw (10 KB contiguous per block:
  // B0 [0..511], B1 [512..1535], B2a [1536..2047], B2b [2048..3071], B3 [3072..5119] in shorts),
  // stage T^T (32-bit packed via DPP) and Pm (64-bit bank-conflict-free), then Pt = Pm T on WMMA.
  {
    unsigned short* twb = sc.tw + srow * 128;
    const int i = tid >> 2, j0 = (tid & 3) * 16;
    const int blk = i >> 4, r = i & 15;
    const int nw = 16 * (blk + 1);
    const bool inl = j0 < nw;                                 // inside the stored triangle
    float tv[16];
    if (inl) {
#pragma unroll
      for (int c = 0; c < 16; c += 4) {
        const float4 x = *(const float4*)&sm.u.out.t[LT(i, j0 + c)];
        tv[c] = x.x; tv[c + 1] = x.y; tv[c + 2] = x.z; tv[c + 3] = x.w;
      }
      if (i < Lc) {
        const float ws = sm.wsc[i];
        unsigned short *dh, *dl;
        if (blk == 0) {
          dh = twb + r * 32;
          dl = dh + 16;
        } else if (blk == 1) {
          dh = twb + 512 + r * 64 + j0;
          dl = dh + 32;
        } else if (blk == 2) {
          dh = j0 < 32 ? (twb + 1536 + r * 32 + j0) : (twb + 2048 + r * 64);
          dl = twb + 2048 + r * 64 + 16 + j0;
        } else {
          dh = twb + 3072 + r * 128 + j0;
          dl = dh + 64;
        }
        float v0[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) v0[c] = ws * tv[c] * sm.beta[j0 + c];
        split8(v0, dh, dl);
#pragma unroll
        for (int c = 0; c < 8; ++c) v0[c] = ws * tv[8 + c] * sm.beta[j0 + 8 + c];
        split8(v0, dh + 8, dl + 8);
      }
    }
    lds_barrier();                                            // T (f32) and A are dead
    // Partner lane^4 shares j0 and blk (hence identical inl) and holds i^1; pair (2m, 2m+1) into
    // 32-bit aligned LDS stores to halve LDS store traffic and eliminate 16-bit RMW conflicts.
    if (inl) {
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        const uint32_t hv = bf16_hi_rne(tv[c]);
        const uint32_t lv = bf16_hi_rne(tv[c] - bf16w_hi(hv));
        const uint32_t hv1 = r4d_xor_lane_u32<4>(hv);
        const uint32_t lv1 = r4d_xor_lane_u32<4>(lv);
        if ((i & 1) == 0) {
          *(uint32_t*)&sm.u.pr.th[j0 + c][i] = bf16_pack_hi(hv, hv1);
          *(uint32_t*)&sm.u.pr.tl[j0 + c][i] = bf16_pack_hi(lv, lv1);
        }
      }
    }
  }
  if (w >= 2) {
    auto stage_pm = [&](int ti, v8f gv) __attribute__((always_inline)) {
      const int mq = (ti - 10) >> 2, ant = (ti - 10) & 3;
      const int qi = mq * 16 + lo, k0 = ant * 16 + 8 * hi;
      split8_v8f_u2(gv, &sm.u.pr.ph[qi][k0], &sm.u.pr.pl[qi][k0]);
    };
    const int ti1 = w + 8;
    if (ti1 < kMaxPmTi) stage_pm(ti1, gt[1]);
    if constexpr (HN < 4) {
      if (w == 2 || w == 3) stage_pm(14 + w, gt[2]);
    }
  }
  lds_barrier();
  // ---- Pt = Pm T diag(beta), swapped as mma(T^T, Pm) so each lane holds 8 contiguous j-columns
  // of one query row qi and stores directly with 16-byte global_store_b128. Reversing nt on mq=0
  // balances SIMD workloads (w%4) to <= 12 WMMAs/SIMD.
  {
    const int mq = w >> 2;
    const int nt = mq == 0 ? (3 - (w & 3)) : (w & 3);
    const bool active_tile = (mq == 0) ? (nt < kPt0K) : (HN < 4);
    if (active_tile) {
      int max_qs = -1;
#pragma unroll
      for (int q = 0; q < 16; ++q) {
        const int qs = sm.qstep[mq * 16 + q];
        if (qs > max_qs) max_qs = qs;
      }
      if (max_qs >= 0) {
        const int max_ks = max_qs >> 4;
        v8f a0 = {}, a1 = {}, a2 = {};
        if (nt <= max_ks) {
          unsigned oAh = lds_row_off(sbase, &sm.u.pr.th[0][0], GWTP16, nt * 16, lane);
          unsigned oAl = lds_row_off(sbase, &sm.u.pr.tl[0][0], GWTP16, nt * 16, lane);
          unsigned oBh = lds_row_off(sbase, &sm.u.pr.ph[0][0], GWTP16, mq * 16, lane);
          unsigned oBl = lds_row_off(sbase, &sm.u.pr.pl[0][0], GWTP16, mq * 16, lane);
          const unsigned k0b = (unsigned)(nt * 32);
          const int nks = max_ks - nt + 1;
          if (nks == 4)
            gdp_mma_pair_k<4>(sbase, oAh + k0b, oAl + k0b, oBh + k0b, oBl + k0b, a0, a1, a2);
          else if (nks == 3)
            gdp_mma_pair_k<3>(sbase, oAh + k0b, oAl + k0b, oBh + k0b, oBl + k0b, a0, a1, a2);
          else if (nks == 2)
            gdp_mma_pair_k<2>(sbase, oAh + k0b, oAl + k0b, oBh + k0b, oBl + k0b, a0, a1, a2);
          else
            gdp_mma_pair_k<1>(sbase, oAh + k0b, oAl + k0b, oBh + k0b, oBl + k0b, a0, a1, a2);
        }
        const v8f acc = a0 + (a1 + a2);
        const int qi = mq * 16 + lo;
        if (sm.qstep[qi] >= 0) {
          const int j0 = nt * 16 + 8 * hi;
          const float4 bt0 = *(const float4*)&sm.beta[j0];
          const float4 bt1 = *(const float4*)&sm.beta[j0 + 4];
          v8f v;
          v[0] = acc[0] * bt0.x; v[1] = acc[1] * bt0.y; v[2] = acc[2] * bt0.z; v[3] = acc[3] * bt0.w;
          v[4] = acc[4] * bt1.x; v[5] = acc[5] * bt1.y; v[6] = acc[6] * bt1.z; v[7] = acc[7] * bt1.w;
          unsigned short* ptb = sc.pt + ((long)h * sc.T + b0 + c0_div) * 128;
          unsigned short *dh, *dl;
          if (mq == 0) {
            if constexpr (HN == 2) {
              dh = ptb + lo * 64 + j0;
              dl = dh + 32;
            } else if constexpr (HN == 3) {
              dh = ptb + lo * 96 + j0;
              dl = dh + 48;
            } else {
              dh = ptb + lo * 128 + j0;
              dl = dh + 64;
            }
          } else {
            if constexpr (HN == 2) {
              dh = ptb + 1024 + lo * 128 + j0;
            } else {
              dh = ptb + 1536 + lo * 128 + j0;
            }
            dl = dh + 64;
          }
          split8_v8f(v, dh, dl);
        }
      }
    }
  }
}

// The 32-row scan (high N*H or V != 64). LDS (<= 51.0 KB, two workgroups a WGP): raw keys for
// the whole block; entering state's bf16 pair, raw queries, and scalar factors until R and q.H0
// finish, then (same bytes) packed Tw, causal Pt, and U'^T as bf16 pairs; x^T as a bf16 pair.
template <int HN>
struct alignas(16) ScanSmem {
  static constexpr int kPt0K = (HN == 2) ? 2 : (HN == 3) ? 3 : 4;
  static constexpr int kPt0P = kPt0K * 16 + 4;
  static constexpr int kPt1R = (HN == 2) ? 16 : (HN == 3) ? 6 : 1;
  unsigned short kr[GCL][GKP16];
  union {
    struct {
      unsigned short hi[GVS][GKP16], lo[GVS][GKP16], qr[GQR][GKP16];
      float egr[GCL], egq[GQR], egl, pad_;
    } p1;
    struct {
      unsigned short twh[kTwTot], twl[kTwTot];
      unsigned short pt0h[16][kPt0P], pt0l[16][kPt0P];
      unsigned short pt1h[kPt1R][GWTP16], pt1l[kPt1R][GWTP16];
      unsigned short uhi[GVS][GWTP16], ulo[GVS][GWTP16];
    } p2;
  } y;
  unsigned short xh[GVS][GWTP16], xl[GVS][GWTP16];                  // x^T = (v - e^G r R)^T
};
static_assert(sizeof(ScanSmem<2>) <= 65536, "ScanSmem<2> must fit two WGs per 128 KB WGP");
static_assert(sizeof(ScanSmem<3>) <= 65536, "ScanSmem<3> must fit two WGs per 128 KB WGP");
static_assert(sizeof(ScanSmem<4>) <= 65536, "ScanSmem<4> must fit two WGs per 128 KB WGP");

template <int HN>
__global__ __launch_bounds__(256) void r4d_gdp_scan_kernel(GdpArgs g, GdpScr sc) {
  __shared__ ScanSmem<HN> sm;
  constexpr int kPt0K = ScanSmem<HN>::kPt0K;
  constexpr int kPt0P = ScanSmem<HN>::kPt0P;
  constexpr int kMaxQ = (GCL + HN - 1) / HN;
  const char* const sbase = (const char*)&sm;
  const int h = blockIdx.x, sl = blockIdx.y, s = blockIdx.z;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, lo = lane & 15, hi = lane >> 4;
  const int b0 = g.cu[s], e0 = g.cu[s + 1];
  if (e0 <= b0 || g.iw < 1) return;
  const int slot = g.sidx[(long)s * g.is0];
  if (slot < 0) {
    for (int idx = tid; idx < (e0 - b0) * GVS; idx += 256)
      g.o[(long)(b0 + idx / GVS) * g.op + (long)h * g.V + sl * GVS + idx % GVS] = 0;
    return;
  }
  if (slot >= g.slots) return;
  const bool warm = !g.init || g.init[s] != 0;
  const long sbase_st = (long)slot * g.ss0 + (long)h * g.ss1;

  v8f St[2];
#pragma unroll
  for (int et = 0; et < 2; ++et) {
    const int e = sl * GVS + et * 16 + lo, d0 = w * 16 + 8 * hi;
    if (warm) {
      const float* sp = g.state + sbase_st + (long)e * GKD + d0;
      const float4 a = *(const float4*)sp, b = *(const float4*)(sp + 4);
      St[et][0] = a.x; St[et][1] = a.y; St[et][2] = a.z; St[et][3] = a.w;
      St[et][4] = b.x; St[et][5] = b.y; St[et][6] = b.z; St[et][7] = b.w;
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) St[et][r] = 0.f;
    }
  }

  const int steps = (e0 - b0) * HN;
  const long srow0 = (long)h * sc.S + (long)b0 * HN;           // the sequence's first step row
  const r4d_u32x4 z4 = { 0u, 0u, 0u, 0u };
  r4d_u32x4 pk0 = z4, pk1 = z4, pk2 = z4, pk3 = z4;
  r4d_u32x4 pq0 = z4, pq1 = z4;
  r4d_u32x4 pm0 = z4, pm1 = z4, pm2 = z4, pm3 = z4;
  r4d_u32x4 pv0 = z4, pv1 = z4;
  float pe = 0.f;
  const int kr0 = tid >> 4, kpart = tid & 15, qrow = tid >> 3, qpart = tid & 7;
  const int pm1_row = tid < 64 ? (tid >> 2)
                               : tid < 192 ? (16 + ((tid - 64) >> 3)) : (32 + ((tid - 192) >> 2));
  auto fetch = [&](int c0) __attribute__((always_inline)) {
    const int Lc = steps - c0 < GCL ? steps - c0 : GCL;
    const int c0_div = divn_c<HN>(c0);
    const int qbase = HN - 1 - (c0 - c0_div * HN);
    const int qtok0 = b0 + c0_div;
    const int nq = divn_c<HN>(Lc - 1 - qbase) + 1;
    if constexpr (HN == 2) {
      const long kp = g.kp;
      const unsigned short* kb =
          g.k + (long)(b0 + (c0 >> 1) + (kr0 >> 1)) * kp + (long)(h * 2 + (kr0 & 1)) * GKD + kpart * 8;
      pk0 = (kr0 + 0  < Lc) ? *(const r4d_u32x4*)(kb)           : z4;
      pk1 = (kr0 + 16 < Lc) ? *(const r4d_u32x4*)(kb +  8 * kp) : z4;
      pk2 = (kr0 + 32 < Lc) ? *(const r4d_u32x4*)(kb + 16 * kp) : z4;
      pk3 = (kr0 + 48 < Lc) ? *(const r4d_u32x4*)(kb + 24 * kp) : z4;
    } else if constexpr (HN == 4) {
      const long kp = g.kp;
      const unsigned short* kb =
          g.k + (long)(b0 + (c0 >> 2) + (kr0 >> 2)) * kp + (long)(h * 4 + (kr0 & 3)) * GKD + kpart * 8;
      pk0 = (kr0 + 0  < Lc) ? *(const r4d_u32x4*)(kb)           : z4;
      pk1 = (kr0 + 16 < Lc) ? *(const r4d_u32x4*)(kb +  4 * kp) : z4;
      pk2 = (kr0 + 32 < Lc) ? *(const r4d_u32x4*)(kb +  8 * kp) : z4;
      pk3 = (kr0 + 48 < Lc) ? *(const r4d_u32x4*)(kb + 12 * kp) : z4;
    } else {
      auto load_k = [&](int row) __attribute__((always_inline)) -> r4d_u32x4 {
        if (row >= Lc) return z4;
        const int st = c0 + row, tq = divn_c<3>(st);
        const unsigned short* kp =
            g.k + (long)(b0 + tq) * g.kp + (long)(h * 3 + (st - tq * 3)) * GKD + kpart * 8;
        return *(const r4d_u32x4*)kp;
      };
      pk0 = load_k(kr0 + 0);
      pk1 = load_k(kr0 + 16);
      pk2 = load_k(kr0 + 32);
      pk3 = load_k(kr0 + 48);
    }
    pq0 = pq1 = z4;
    if (qrow < kMaxQ && qrow < nq) {
      const unsigned short* qp = g.q + (long)(qtok0 + qrow) * g.qp + (long)h * GKD + qpart * 8;
      pq0 = *(const r4d_u32x4*)qp;
      pq1 = *(const r4d_u32x4*)(qp + 64);
    }
    {
      const int i0 = (w >> 1) * 16 + 8 * hi, st0 = c0 + i0;
      const long vp = g.vp;
      if constexpr (HN == 2) {
        const unsigned short* vb =
            g.v + (long)(b0 + (st0 >> 1)) * vp + (long)h * 2 * g.V + sl * GVS + (w & 1) * 16 + lo;
        pv0[0] = (i0 + 0 < Lc) ? ldg_u16(vb) : 0u;
        pv0[1] = (i0 + 1 < Lc) ? ldg_u16(vb + g.V) : 0u;
        pv0[2] = (i0 + 2 < Lc) ? ldg_u16(vb + vp) : 0u;
        pv0[3] = (i0 + 3 < Lc) ? ldg_u16(vb + vp + g.V) : 0u;
        const unsigned short* vb2 = vb + 2 * vp;
        pv1[0] = (i0 + 4 < Lc) ? ldg_u16(vb2) : 0u;
        pv1[1] = (i0 + 5 < Lc) ? ldg_u16(vb2 + g.V) : 0u;
        pv1[2] = (i0 + 6 < Lc) ? ldg_u16(vb2 + vp) : 0u;
        pv1[3] = (i0 + 7 < Lc) ? ldg_u16(vb2 + vp + g.V) : 0u;
      } else if constexpr (HN == 4) {
        const unsigned short* vb =
            g.v + (long)(b0 + (st0 >> 2)) * vp + (long)h * 4 * g.V + sl * GVS + (w & 1) * 16 + lo;
        pv0[0] = (i0 + 0 < Lc) ? ldg_u16(vb + 0 * g.V) : 0u;
        pv0[1] = (i0 + 1 < Lc) ? ldg_u16(vb + 1 * g.V) : 0u;
        pv0[2] = (i0 + 2 < Lc) ? ldg_u16(vb + 2 * g.V) : 0u;
        pv0[3] = (i0 + 3 < Lc) ? ldg_u16(vb + 3 * g.V) : 0u;
        const unsigned short* vb1 = vb + vp;
        pv1[0] = (i0 + 4 < Lc) ? ldg_u16(vb1 + 0 * g.V) : 0u;
        pv1[1] = (i0 + 5 < Lc) ? ldg_u16(vb1 + 1 * g.V) : 0u;
        pv1[2] = (i0 + 6 < Lc) ? ldg_u16(vb1 + 2 * g.V) : 0u;
        pv1[3] = (i0 + 7 < Lc) ? ldg_u16(vb1 + 3 * g.V) : 0u;
      } else {
        const int tq0 = divn_c<3>(st0);
        int j = st0 - tq0 * 3;
        const unsigned short* vb =
            g.v + (long)(b0 + tq0) * vp + (long)h * 3 * g.V + sl * GVS + (w & 1) * 16 + lo;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          pv0[r] = i0 + r < Lc ? ldg_u16(vb + j * g.V) : 0u;
          if (++j == 3) { j = 0; vb += vp; }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          pv1[r] = i0 + 4 + r < Lc ? ldg_u16(vb + j * g.V) : 0u;
          if (++j == 3) { j = 0; vb += vp; }
        }
      }
    }
    pe = 0.f;
    if (tid < GCL) {
      if (tid < Lc) pe = sc.fac[srow0 + c0 + tid].x;
    } else if (tid < GCL + kMaxQ) {
      const int qi = tid - GCL;
      if (qi < nq) pe = sc.eq[(long)h * sc.T + qtok0 + qi];
    } else if (tid == GCL + GQR) {
      pe = sc.fac[srow0 + c0].y;
    }
  };
  auto fetch_mx = [&](int c0) __attribute__((always_inline)) {
    const int Lc = steps - c0 < GCL ? steps - c0 : GCL;
    const int c0_div = divn_c<HN>(c0);
    const int qbase = HN - 1 - (c0 - c0_div * HN);
    const int qtok0 = b0 + c0_div;
    const int nq = divn_c<HN>(Lc - 1 - qbase) + 1;
    const unsigned short* twb = sc.tw + (srow0 + c0) * 128;
    const unsigned short* ptb = sc.pt + ((long)h * sc.T + qtok0) * 128;
    gdp_fetch_tw_pt<HN>(twb, ptb, Lc, nq, tid, pm1_row, pm0, pm1, pm2, pm3);
  };
  fetch(0);
  fetch_mx(0);

  for (int c0 = 0; c0 < steps; c0 += GCL) {
    // ======================================================= stage
#pragma unroll
    for (int et = 0; et < 2; ++et) {
      const int er = et * 16 + lo, d0 = w * 16 + 8 * hi;
      split8_v8f_u2(St[et], &sm.y.p1.hi[er][d0], &sm.y.p1.lo[er][d0]);
    }
    st_u4_u2(&sm.kr[kr0 + 0 ][kpart * 8], pk0);
    st_u4_u2(&sm.kr[kr0 + 16][kpart * 8], pk1);
    st_u4_u2(&sm.kr[kr0 + 32][kpart * 8], pk2);
    st_u4_u2(&sm.kr[kr0 + 48][kpart * 8], pk3);
    if (HN < 4 || qrow < 16) {
      st_u4_u2(&sm.y.p1.qr[qrow][0 + qpart * 8], pq0);
      st_u4_u2(&sm.y.p1.qr[qrow][64 + qpart * 8], pq1);
    }
    if (tid < GCL) sm.y.p1.egr[tid] = pe;
    else if (tid < GCL + GQR) sm.y.p1.egq[tid - GCL] = pe;
    else if (tid == GCL + GQR) sm.y.p1.egl = pe;
    const r4d_u32x4 vc0 = pv0, vc1 = pv1;
    lds_barrier();                                            // (1)
    if (c0 + GCL < steps) fetch(c0 + GCL);
    const float el = __builtin_bit_cast(
        float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, sm.y.p1.egl)));

    // ======================================================= R and x^T; q.H0 (waves 0..3)
    {
      const int mt = w >> 1, nt = w & 1;
      unsigned oA = lds_row_off(sbase, &sm.kr[0][0], GKP16, mt * 16, lane);
      unsigned oBh = lds_row_off(sbase, &sm.y.p1.hi[0][0], GKP16, nt * 16, lane);
      unsigned oBl = lds_row_off(sbase, &sm.y.p1.lo[0][0], GKP16, nt * 16, lane);
      LDSOPAQUE(oA); LDSOPAQUE(oBh); LDSOPAQUE(oBl);
      v8f acc = {}, acl = {};
      sched_barrier();
#pragma unroll
      for (int ks = 0; ks < GKD / 16; ++ks) {
        const unsigned ko = (unsigned)(ks * 32);
        const v8bf a = fragO(sbase, oA + ko);
        acc = mma(a, fragO(sbase, oBh + ko), acc);
        acl = mma(a, fragO(sbase, oBl + ko), acl);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __builtin_amdgcn_sched_group_barrier(0x100, 6, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
      }
      sched_barrier();
      acc += acl;
      const int e = nt * 16 + lo, i0 = mt * 16 + 8 * hi;
      v8f xv;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        xv[r]     = bf16w_lo(vc0[r]) - sm.y.p1.egr[i0 + r] * acc[r];
        xv[4 + r] = bf16w_lo(vc1[r]) - sm.y.p1.egr[i0 + 4 + r] * acc[4 + r];
      }
      split8_v8f_u2(xv, &sm.xh[e][i0], &sm.xl[e][i0]);
    }
    v8f qh = {};
    if (w < (HN == 4 ? 2 : 4)) {
      const int mq = w >> 1, nt = w & 1;
      unsigned oAh = lds_row_off(sbase, &sm.y.p1.hi[0][0], GKP16, nt * 16, lane);
      unsigned oAl = lds_row_off(sbase, &sm.y.p1.lo[0][0], GKP16, nt * 16, lane);
      unsigned oB  = lds_row_off(sbase, &sm.y.p1.qr[0][0], GKP16, mq * 16, lane);
      LDSOPAQUE(oAh); LDSOPAQUE(oAl); LDSOPAQUE(oB);
      v8f qhl = {};
      sched_barrier();
#pragma unroll
      for (int ks = 0; ks < GKD / 16; ++ks) {
        const unsigned ko = (unsigned)(ks * 32);
        const v8bf b = fragO(sbase, oB + ko);
        qh  = mma(fragO(sbase, oAh + ko), b, qh);
        qhl = mma(fragO(sbase, oAl + ko), b, qhl);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __builtin_amdgcn_sched_group_barrier(0x100, 6, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
      }
      sched_barrier();
      qh += qhl;
      const float eq = sm.y.p1.egq[mq * 16 + lo];
#pragma unroll
      for (int r = 0; r < 8; ++r) qh[r] *= eq;
    }
    lds_barrier();                                            // (2) H0 and the queries are dead
    gdp_stage_tw_pt<HN, kPt0P>(sm.y.p2.twh, sm.y.p2.twl, sm.y.p2.pt0h, sm.y.p2.pt0l,
                               sm.y.p2.pt1h, sm.y.p2.pt1l, tid, pm0, pm1, pm2, pm3);
    lds_barrier();                                            // (3)
    if (c0 + GCL < steps) fetch_mx(c0 + GCL);

    // ======================================================= Pt x (waves 0-3), Tw x (waves 4-7)
    if (w < 4) {
      const int mq = w >> 1, nt = w & 1;
      if (HN < 4 || mq == 0) {
        const int c0_div = divn_c<HN>(c0);
        const int qbase = HN - 1 - (c0 - c0_div * HN);
        const int qtok0 = b0 + c0_div;
        const int Lc = steps - c0 < GCL ? steps - c0 : GCL;
        const int nq = divn_c<HN>(Lc - 1 - qbase) + 1;
        const int q_off = mq * 16;
        if (q_off < nq) {
          unsigned oAh = lds_row_off(sbase, &sm.xh[0][0], GWTP16, nt * 16, lane);
          unsigned oAl = lds_row_off(sbase, &sm.xl[0][0], GWTP16, nt * 16, lane);
          v8f oa = qh, o1 = {}, o2 = {};
          if (mq == 0) {
            unsigned oBh = lds_row_off(sbase, &sm.y.p2.pt0h[0][0], kPt0P, 0, lane);
            unsigned oBl = lds_row_off(sbase, &sm.y.p2.pt0l[0][0], kPt0P, 0, lane);
            gdp_mma_pair_k<kPt0K>(sbase, oAh, oAl, oBh, oBl, oa, o1, o2);
          } else {
            const int lo_c = (HN == 3 && lo >= 6) ? 5 : lo;
            unsigned oBh = (unsigned)((const char*)&sm.y.p2.pt1h[0][0] - sbase) +
                           (unsigned)((lo_c * GWTP16 + 4 * hi) * 2);
            unsigned oBl = (unsigned)((const char*)&sm.y.p2.pt1l[0][0] - sbase) +
                           (unsigned)((lo_c * GWTP16 + 4 * hi) * 2);
            gdp_mma_pair_k<4>(sbase, oAh, oAl, oBh, oBl, oa, o1, o2);
          }
          oa += o1 + o2;
          const int qi = q_off + lo;
          if (qi < nq) {
            unsigned short* dst =
                g.o + (long)(qtok0 + qi) * g.op + (long)h * g.V + sl * GVS + nt * 16 + 8 * hi;
            if (g.o_aligned) {
              *(r4d_u32x4*)dst = r4d_u32x4{
                  bf16x2_rne_nan(oa[0], oa[1]), bf16x2_rne_nan(oa[2], oa[3]),
                  bf16x2_rne_nan(oa[4], oa[5]), bf16x2_rne_nan(oa[6], oa[7]),
              };
            } else {
#pragma unroll
              for (int r = 0; r < 8; ++r) dst[r] = (unsigned short)(bf16_hi_rne_nan(oa[r]) >> 16);
            }
          }
        }
      }
    } else {
      const int et = w & 1, e = et * 16 + lo;
      unsigned oBh = lds_row_off(sbase, &sm.xh[0][0], GWTP16, et * 16, lane);
      unsigned oBl = lds_row_off(sbase, &sm.xl[0][0], GWTP16, et * 16, lane);
      auto do_tw = [&](auto mi_tag) __attribute__((always_inline)) {
        constexpr int MI = decltype(mi_tag)::value;
        constexpr int TW_OFF = (MI == 0) ? kTwB0 : (MI == 1) ? kTwB1 : (MI == 2) ? kTwB2 : kTwB3;
        constexpr int TW_P = (MI == 0) ? 20 : (MI == 1) ? 36 : (MI == 2) ? 52 : 68;
        unsigned oAh = (unsigned)((const char*)&sm.y.p2.twh[0] - sbase) +
                       (unsigned)((TW_OFF + lo * TW_P + 4 * hi) * 2);
        unsigned oAl = oAh + (unsigned)((const char*)&sm.y.p2.twl[0] - (const char*)&sm.y.p2.twh[0]);
        v8f a0 = {}, a1 = {}, a2 = {};
        gdp_mma_pair_k<MI + 1>(sbase, oAh, oAl, oBh, oBl, a0, a1, a2);
        split8_v8f_u2(a0 + (a1 + a2), &sm.y.p2.uhi[e][MI * 16 + 8 * hi],
                      &sm.y.p2.ulo[e][MI * 16 + 8 * hi]);
      };
      if constexpr (HN == 2) {
        if (w < 6) {
          do_tw(std::integral_constant<int, 3>{});
          do_tw(std::integral_constant<int, 1>{});
        } else {
          do_tw(std::integral_constant<int, 2>{});
          do_tw(std::integral_constant<int, 0>{});
        }
      } else if constexpr (HN == 4) {
        if (w < 6) {
          do_tw(std::integral_constant<int, 2>{});
          do_tw(std::integral_constant<int, 0>{});
        } else {
          do_tw(std::integral_constant<int, 3>{});
          do_tw(std::integral_constant<int, 1>{});
        }
      } else {
        if (w < 6) {
          do_tw(std::integral_constant<int, 3>{});
          do_tw(std::integral_constant<int, 0>{});
        } else {
          do_tw(std::integral_constant<int, 2>{});
          do_tw(std::integral_constant<int, 1>{});
        }
      }
    }
    lds_barrier();                                            // (4)

    // ======================================================= the state
    {
#pragma unroll
      for (int et = 0; et < 2; ++et)
#pragma unroll
        for (int r = 0; r < 8; ++r) St[et][r] *= el;
      const bool odd = (lo & 1) != 0;
      const int kr_row0 = 4 * hi + (odd ? 8 : 0);
      unsigned oKr = (unsigned)((const char*)&sm.kr[0][0] - sbase) +
                     (unsigned)((kr_row0 * GKP16 + w * 16 + (lo & ~1)) * 2);
      unsigned oUh0 = lds_row_off(sbase, &sm.y.p2.uhi[0][0], GWTP16, 0, lane);
      unsigned oUl0 = lds_row_off(sbase, &sm.y.p2.ulo[0][0], GWTP16, 0, lane);
      unsigned oUh1 = lds_row_off(sbase, &sm.y.p2.uhi[0][0], GWTP16, 16, lane);
      unsigned oUl1 = lds_row_off(sbase, &sm.y.p2.ulo[0][0], GWTP16, 16, lane);
      LDSOPAQUE(oKr); LDSOPAQUE(oUh0); LDSOPAQUE(oUl0); LDSOPAQUE(oUh1); LDSOPAQUE(oUl1);
      v8f Sl[2] = { {}, {} };                                 // the lo products, added once
      sched_barrier();
#pragma unroll
      for (int ks = 0; ks < GCL / 16; ++ks) {
        const unsigned ko = (unsigned)(ks * 32);
        const v8bf a =
            fragTO_b32(sbase, oKr + (unsigned)(ks * 16 * GKP16 * 2), (unsigned)(GKP16 * 2), odd);
        St[0] = mma(a, fragO(sbase, oUh0 + ko), St[0]);
        Sl[0] = mma(a, fragO(sbase, oUl0 + ko), Sl[0]);
        St[1] = mma(a, fragO(sbase, oUh1 + ko), St[1]);
        Sl[1] = mma(a, fragO(sbase, oUl1 + ko), Sl[1]);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __builtin_amdgcn_sched_group_barrier(0x100, 8, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
      }
      sched_barrier();
      St[0] += Sl[0];
      St[1] += Sl[1];
    }
    if (c0 + GCL < steps) lds_barrier();                      // (5) kr, p1 restaged next block
  }

#pragma unroll
  for (int et = 0; et < 2; ++et) {
    const int e = sl * GVS + et * 16 + lo, d0 = w * 16 + 8 * hi;
    float* sp = g.state + sbase_st + (long)e * GKD + d0;
    *(float4*)sp = make_float4(St[et][0], St[et][1], St[et][2], St[et][3]);
    *(float4*)(sp + 4) = make_float4(St[et][4], St[et][5], St[et][6], St[et][7]);
  }
}

// Low-N*H scan specialisation (16 value rows per WG, V == 64): quadruples the grid to 4*H*N WGs.
//   HN == 2 (N*H <= 16 -> <= 64 WGs, 2 WGs/WGP): non-aliased Tw/Pt (57.4 KB <= 64 KB) eliminates
//     the Phase-1/2 staging barrier (4 barriers/block) and lets Tw/Pt prefetch overlap all of
//     Phases 2 and 3 while keeping pm0..pm3 dead during Phase 1.
//   HN >= 3 (N*H <= 24 -> <= 96 WGs, 3 WGs/WGP): union p1 and p2 (<= 43.5 KB, 5 barriers/block)
//     at R4D_WAVES(6) so 96 WGs fit resident across 32 WGPs.
// Both forms split q.H0 across K=[0..63] and [64..127] on waves 4..7 and map Tw/Pt waves to
// balance all four SIMDs (w%4) across Phase 1 (24 WMMAs/SIMD) and Phase 2 (12 WMMAs/SIMD at HN=2).
template <int HN>
struct alignas(16) ScanSmem16;

template <>
struct alignas(16) ScanSmem16<2> {
  static constexpr bool kFourBar = true;
  static constexpr int kPt0K = 2;
  static constexpr int kPt0P = 36;
  static constexpr int kPt1R = 16;
  static constexpr int kQhRows = 32;
  using Pt0Row = unsigned short[kPt0P];
  using WtRow  = unsigned short[GWTP16];
  unsigned short kr[GCL][GKP16];
  union {
    struct {
      unsigned short hi[GVS16][GKP16], lo[GVS16][GKP16], qr[GQR][GKP16];
      float egr[GCL], egq[GQR], egl, pad_;
    } p1;
    struct {
      unsigned short uhi[GVS16][GWTP16], ulo[GVS16][GWTP16];
    } u;
  } y;
  struct {
    unsigned short twh[kTwTot], twl[kTwTot];
    unsigned short pt0h[16][kPt0P], pt0l[16][kPt0P];
    unsigned short pt1h[kPt1R][GWTP16], pt1l[kPt1R][GWTP16];
  } tw;
  unsigned short xh[GVS16][GWTP16], xl[GVS16][GWTP16];
  float qh_tmp[kQhRows][18];
  __device__ __forceinline__ unsigned short* twh() { return tw.twh; }
  __device__ __forceinline__ unsigned short* twl() { return tw.twl; }
  __device__ __forceinline__ Pt0Row* pt0h() { return tw.pt0h; }
  __device__ __forceinline__ Pt0Row* pt0l() { return tw.pt0l; }
  __device__ __forceinline__ WtRow*  pt1h() { return tw.pt1h; }
  __device__ __forceinline__ WtRow*  pt1l() { return tw.pt1l; }
  __device__ __forceinline__ WtRow*  uhi()  { return y.u.uhi; }
  __device__ __forceinline__ WtRow*  ulo()  { return y.u.ulo; }
};

template <int HN>
struct alignas(16) ScanSmem16 {
  static constexpr bool kFourBar = false;
  static constexpr int kPt0K = (HN == 3) ? 3 : 4;
  static constexpr int kPt0P = kPt0K * 16 + 4;
  static constexpr int kPt1R = (HN == 3) ? 6 : 1;
  static constexpr int kQhRows = (HN == 3) ? 22 : 16;
  using Pt0Row = unsigned short[kPt0P];
  using WtRow  = unsigned short[GWTP16];
  unsigned short kr[GCL][GKP16];
  union {
    struct {
      unsigned short hi[GVS16][GKP16], lo[GVS16][GKP16], qr[GQR][GKP16];
      float egr[GCL], egq[GQR], egl, pad_;
    } p1;
    struct {
      unsigned short twh[kTwTot], twl[kTwTot];
      unsigned short pt0h[16][kPt0P], pt0l[16][kPt0P];
      unsigned short pt1h[kPt1R][GWTP16], pt1l[kPt1R][GWTP16];
      unsigned short uhi[GVS16][GWTP16], ulo[GVS16][GWTP16];
    } p2;
  } y;
  unsigned short xh[GVS16][GWTP16], xl[GVS16][GWTP16];
  float qh_tmp[kQhRows][18];
  __device__ __forceinline__ unsigned short* twh() { return y.p2.twh; }
  __device__ __forceinline__ unsigned short* twl() { return y.p2.twl; }
  __device__ __forceinline__ Pt0Row* pt0h() { return y.p2.pt0h; }
  __device__ __forceinline__ Pt0Row* pt0l() { return y.p2.pt0l; }
  __device__ __forceinline__ WtRow*  pt1h() { return y.p2.pt1h; }
  __device__ __forceinline__ WtRow*  pt1l() { return y.p2.pt1l; }
  __device__ __forceinline__ WtRow*  uhi()  { return y.p2.uhi; }
  __device__ __forceinline__ WtRow*  ulo()  { return y.p2.ulo; }
};
static_assert(sizeof(ScanSmem16<2>) <= 65536, "ScanSmem16<2> must fit two WGs per 128 KB WGP");
static_assert(sizeof(ScanSmem16<3>) <= 43520, "ScanSmem16<3> must fit three WGs per 128 KB WGP");
static_assert(sizeof(ScanSmem16<4>) <= 43520, "ScanSmem16<4> must fit three WGs per 128 KB WGP");

// R4D_WAVES(6) for HN >= 3 keeps register allocation <= 240 VGPRs (6 waves/SIMD = 3 WGs/WGP = 96
// resident across 32 WGPs, matching the 512B-aligned 43.5 KB LDS budget). HN == 2 uses 57.4 KB
// (2 WGs/WGP = 4 waves/SIMD), targeting 4 waves/SIMD.
template <int HN>
__global__ __launch_bounds__(256) R4D_WAVES(HN >= 3 ? 6 : 4) void r4d_gdp_scan_v16_kernel(GdpArgs g, GdpScr sc) {
  __shared__ ScanSmem16<HN> sm;
  constexpr bool kFourBar = ScanSmem16<HN>::kFourBar;
  constexpr int kPt0K = ScanSmem16<HN>::kPt0K;
  constexpr int kPt0P = ScanSmem16<HN>::kPt0P;
  constexpr int kQhRows = ScanSmem16<HN>::kQhRows;
  constexpr int kMaxQ = (GCL + HN - 1) / HN;
  const char* const sbase = (const char*)&sm;
  const int h = blockIdx.x, sl = blockIdx.y, s = blockIdx.z;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, lo = lane & 15, hi = lane >> 4;
  const int b0 = g.cu[s], e0 = g.cu[s + 1];
  if (e0 <= b0 || g.iw < 1) return;
  const int slot = g.sidx[(long)s * g.is0];
  if (slot < 0) {
    for (int idx = tid; idx < (e0 - b0) * GVS16; idx += 256)
      g.o[(long)(b0 + idx / GVS16) * g.op + (long)h * g.V + sl * GVS16 + idx % GVS16] = 0;
    return;
  }
  if (slot >= g.slots) return;
  const bool warm = !g.init || g.init[s] != 0;
  const long sbase_st = (long)slot * g.ss0 + (long)h * g.ss1;

  v8f St;
  {
    const int e = sl * GVS16 + lo, d0 = w * 16 + 8 * hi;
    if (warm) {
      const float* sp = g.state + sbase_st + (long)e * GKD + d0;
      const float4 a = *(const float4*)sp, b = *(const float4*)(sp + 4);
      St[0] = a.x; St[1] = a.y; St[2] = a.z; St[3] = a.w;
      St[4] = b.x; St[5] = b.y; St[6] = b.z; St[7] = b.w;
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) St[r] = 0.f;
    }
  }

  const int steps = (e0 - b0) * HN;
  const long srow0 = (long)h * sc.S + (long)b0 * HN;
  const r4d_u32x4 z4 = { 0u, 0u, 0u, 0u };
  r4d_u32x4 pk0 = z4, pk1 = z4, pk2 = z4, pk3 = z4;
  r4d_u32x4 pq0 = z4, pq1 = z4;
  r4d_u32x4 pm0 = z4, pm1 = z4, pm2 = z4, pm3 = z4;
  r4d_u32x4 pv0 = z4, pv1 = z4;
  float pe = 0.f;
  const int kr0 = tid >> 4, kpart = tid & 15, qrow = tid >> 3, qpart = tid & 7;
  const int pm1_row = tid < 64 ? (tid >> 2)
                               : tid < 192 ? (16 + ((tid - 64) >> 3)) : (32 + ((tid - 192) >> 2));
  auto fetch = [&](int c0) __attribute__((always_inline)) {
    const int Lc = steps - c0 < GCL ? steps - c0 : GCL;
    const int c0_div = divn_c<HN>(c0);
    const int qbase = HN - 1 - (c0 - c0_div * HN);
    const int qtok0 = b0 + c0_div;
    const int nq = divn_c<HN>(Lc - 1 - qbase) + 1;
    if constexpr (HN == 2) {
      const long kp = g.kp;
      const unsigned short* kb =
          g.k + (long)(b0 + (c0 >> 1) + (kr0 >> 1)) * kp + (long)(h * 2 + (kr0 & 1)) * GKD + kpart * 8;
      pk0 = (kr0 + 0  < Lc) ? *(const r4d_u32x4*)(kb)           : z4;
      pk1 = (kr0 + 16 < Lc) ? *(const r4d_u32x4*)(kb +  8 * kp) : z4;
      pk2 = (kr0 + 32 < Lc) ? *(const r4d_u32x4*)(kb + 16 * kp) : z4;
      pk3 = (kr0 + 48 < Lc) ? *(const r4d_u32x4*)(kb + 24 * kp) : z4;
    } else if constexpr (HN == 4) {
      const long kp = g.kp;
      const unsigned short* kb =
          g.k + (long)(b0 + (c0 >> 2) + (kr0 >> 2)) * kp + (long)(h * 4 + (kr0 & 3)) * GKD + kpart * 8;
      pk0 = (kr0 + 0  < Lc) ? *(const r4d_u32x4*)(kb)           : z4;
      pk1 = (kr0 + 16 < Lc) ? *(const r4d_u32x4*)(kb +  4 * kp) : z4;
      pk2 = (kr0 + 32 < Lc) ? *(const r4d_u32x4*)(kb +  8 * kp) : z4;
      pk3 = (kr0 + 48 < Lc) ? *(const r4d_u32x4*)(kb + 12 * kp) : z4;
    } else {
      auto load_k = [&](int row) __attribute__((always_inline)) -> r4d_u32x4 {
        if (row >= Lc) return z4;
        const int st = c0 + row, tq = divn_c<3>(st);
        const unsigned short* kp =
            g.k + (long)(b0 + tq) * g.kp + (long)(h * 3 + (st - tq * 3)) * GKD + kpart * 8;
        return *(const r4d_u32x4*)kp;
      };
      pk0 = load_k(kr0 + 0);
      pk1 = load_k(kr0 + 16);
      pk2 = load_k(kr0 + 32);
      pk3 = load_k(kr0 + 48);
    }
    pq0 = pq1 = z4;
    if (qrow < kMaxQ && qrow < nq) {
      const unsigned short* qp = g.q + (long)(qtok0 + qrow) * g.qp + (long)h * GKD + qpart * 8;
      pq0 = *(const r4d_u32x4*)qp;
      pq1 = *(const r4d_u32x4*)(qp + 64);
    }
    if (w < 4) {
      const int i0 = w * 16 + 8 * hi, st0 = c0 + i0;
      const long vp = g.vp;
      if constexpr (HN == 2) {
        const unsigned short* vb =
            g.v + (long)(b0 + (st0 >> 1)) * vp + (long)h * 2 * g.V + sl * GVS16 + lo;
        pv0[0] = (i0 + 0 < Lc) ? ldg_u16(vb) : 0u;
        pv0[1] = (i0 + 1 < Lc) ? ldg_u16(vb + g.V) : 0u;
        pv0[2] = (i0 + 2 < Lc) ? ldg_u16(vb + vp) : 0u;
        pv0[3] = (i0 + 3 < Lc) ? ldg_u16(vb + vp + g.V) : 0u;
        const unsigned short* vb2 = vb + 2 * vp;
        pv1[0] = (i0 + 4 < Lc) ? ldg_u16(vb2) : 0u;
        pv1[1] = (i0 + 5 < Lc) ? ldg_u16(vb2 + g.V) : 0u;
        pv1[2] = (i0 + 6 < Lc) ? ldg_u16(vb2 + vp) : 0u;
        pv1[3] = (i0 + 7 < Lc) ? ldg_u16(vb2 + vp + g.V) : 0u;
      } else if constexpr (HN == 4) {
        const unsigned short* vb =
            g.v + (long)(b0 + (st0 >> 2)) * vp + (long)h * 4 * g.V + sl * GVS16 + lo;
        pv0[0] = (i0 + 0 < Lc) ? ldg_u16(vb + 0 * g.V) : 0u;
        pv0[1] = (i0 + 1 < Lc) ? ldg_u16(vb + 1 * g.V) : 0u;
        pv0[2] = (i0 + 2 < Lc) ? ldg_u16(vb + 2 * g.V) : 0u;
        pv0[3] = (i0 + 3 < Lc) ? ldg_u16(vb + 3 * g.V) : 0u;
        const unsigned short* vb1 = vb + vp;
        pv1[0] = (i0 + 4 < Lc) ? ldg_u16(vb1 + 0 * g.V) : 0u;
        pv1[1] = (i0 + 5 < Lc) ? ldg_u16(vb1 + 1 * g.V) : 0u;
        pv1[2] = (i0 + 6 < Lc) ? ldg_u16(vb1 + 2 * g.V) : 0u;
        pv1[3] = (i0 + 7 < Lc) ? ldg_u16(vb1 + 3 * g.V) : 0u;
      } else {
        const int tq0 = divn_c<3>(st0);
        int j = st0 - tq0 * 3;
        const unsigned short* vb =
            g.v + (long)(b0 + tq0) * vp + (long)h * 3 * g.V + sl * GVS16 + lo;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          pv0[r] = i0 + r < Lc ? ldg_u16(vb + j * g.V) : 0u;
          if (++j == 3) { j = 0; vb += vp; }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          pv1[r] = i0 + 4 + r < Lc ? ldg_u16(vb + j * g.V) : 0u;
          if (++j == 3) { j = 0; vb += vp; }
        }
      }
    }
    pe = 0.f;
    if (tid < GCL) {
      if (tid < Lc) pe = sc.fac[srow0 + c0 + tid].x;
    } else if (tid < GCL + kMaxQ) {
      const int qi = tid - GCL;
      if (qi < nq) pe = sc.eq[(long)h * sc.T + qtok0 + qi];
    } else if (tid == GCL + GQR) {
      pe = sc.fac[srow0 + c0].y;
    }
  };
  auto fetch_tw_pt = [&](int c0) __attribute__((always_inline)) {
    const int Lc = steps - c0 < GCL ? steps - c0 : GCL;
    const int c0_div = divn_c<HN>(c0);
    const int qbase = HN - 1 - (c0 - c0_div * HN);
    const int qtok0 = b0 + c0_div;
    const int nq = divn_c<HN>(Lc - 1 - qbase) + 1;
    const unsigned short* twb = sc.tw + (srow0 + c0) * 128;
    const unsigned short* ptb = sc.pt + ((long)h * sc.T + qtok0) * 128;
    gdp_fetch_tw_pt<HN>(twb, ptb, Lc, nq, tid, pm1_row, pm0, pm1, pm2, pm3);
  };
  fetch(0);
  fetch_tw_pt(0);

  for (int c0 = 0; c0 < steps; c0 += GCL) {
    // ======================================================= stage
    {
      const int d0 = w * 16 + 8 * hi;
      split8_v8f_u2(St, &sm.y.p1.hi[lo][d0], &sm.y.p1.lo[lo][d0]);
    }
    st_u4_u2(&sm.kr[kr0 + 0 ][kpart * 8], pk0);
    st_u4_u2(&sm.kr[kr0 + 16][kpart * 8], pk1);
    st_u4_u2(&sm.kr[kr0 + 32][kpart * 8], pk2);
    st_u4_u2(&sm.kr[kr0 + 48][kpart * 8], pk3);
    if (HN < 4 || qrow < 16) {
      st_u4_u2(&sm.y.p1.qr[qrow][0 + qpart * 8], pq0);
      st_u4_u2(&sm.y.p1.qr[qrow][64 + qpart * 8], pq1);
    }
    if (tid < GCL) sm.y.p1.egr[tid] = pe;
    else if (tid < GCL + GQR) sm.y.p1.egq[tid - GCL] = pe;
    else if (tid == GCL + GQR) sm.y.p1.egl = pe;
    if constexpr (kFourBar) {
      gdp_stage_tw_pt<HN, kPt0P>(sm.twh(), sm.twl(), sm.pt0h(), sm.pt0l(),
                                 sm.pt1h(), sm.pt1l(), tid, pm0, pm1, pm2, pm3);
    }
    const r4d_u32x4 vc0 = pv0, vc1 = pv1;
    lds_barrier();                                            // (1)
    if (c0 + GCL < steps) fetch(c0 + GCL);
    const float el = __builtin_bit_cast(
        float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, sm.y.p1.egl)));

    // ======================================================= Phase 1: R -> x^T (w 0-3) || split-K q.H0 (w 4-7)
    v8f qh = {};
    if (w < 4) {
      unsigned oA = lds_row_off(sbase, &sm.kr[0][0], GKP16, w * 16, lane);
      unsigned oBh = lds_row_off(sbase, &sm.y.p1.hi[0][0], GKP16, 0, lane);
      unsigned oBl = lds_row_off(sbase, &sm.y.p1.lo[0][0], GKP16, 0, lane);
      LDSOPAQUE(oA); LDSOPAQUE(oBh); LDSOPAQUE(oBl);
      v8f acc = {}, acl = {};
      sched_barrier();
#pragma unroll
      for (int ks = 0; ks < GKD / 16; ++ks) {
        const unsigned ko = (unsigned)(ks * 32);
        const v8bf a = fragO(sbase, oA + ko);
        acc = mma(a, fragO(sbase, oBh + ko), acc);
        acl = mma(a, fragO(sbase, oBl + ko), acl);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __builtin_amdgcn_sched_group_barrier(0x100, 6, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
      }
      sched_barrier();
      acc += acl;
      const int i0 = w * 16 + 8 * hi;
      v8f xv;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        xv[r]     = bf16w_lo(vc0[r]) - sm.y.p1.egr[i0 + r] * acc[r];
        xv[4 + r] = bf16w_lo(vc1[r]) - sm.y.p1.egr[i0 + 4 + r] * acc[4 + r];
      }
      split8_v8f_u2(xv, &sm.xh[lo][i0], &sm.xl[lo][i0]);
    } else if (HN < 4 || (w == 4 || w == 6)) {
      const int qt = w & 1;
      const int khalf = (w >= 6) ? 1 : 0;
      const unsigned kbase_b = (unsigned)(khalf * 4 * 32);
      unsigned oAh = lds_row_off(sbase, &sm.y.p1.hi[0][0], GKP16, 0, lane) + kbase_b;
      unsigned oAl = lds_row_off(sbase, &sm.y.p1.lo[0][0], GKP16, 0, lane) + kbase_b;
      unsigned oB  = lds_row_off(sbase, &sm.y.p1.qr[0][0], GKP16, qt * 16, lane) + kbase_b;
      LDSOPAQUE(oAh); LDSOPAQUE(oAl); LDSOPAQUE(oB);
      v8f acc = {}, acl = {};
      sched_barrier();
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const unsigned ko = (unsigned)(ks * 32);
        const v8bf b = fragO(sbase, oB + ko);
        acc = mma(fragO(sbase, oAh + ko), b, acc);
        acl = mma(fragO(sbase, oAl + ko), b, acl);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        __builtin_amdgcn_sched_group_barrier(0x100, 6, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
      }
      sched_barrier();
      acc += acl;
      const int qi = qt * 16 + lo;
      const float eq = sm.y.p1.egq[qi];
#pragma unroll
      for (int r = 0; r < 8; ++r) acc[r] *= eq;
      if (khalf == 0) {
        qh = acc;
      } else if (qi < kQhRows) {
        float* dst = &sm.qh_tmp[qi][8 * hi];
        *(float2*)(dst + 0) = make_float2(acc[0], acc[1]);
        *(float2*)(dst + 2) = make_float2(acc[2], acc[3]);
        *(float2*)(dst + 4) = make_float2(acc[4], acc[5]);
        *(float2*)(dst + 6) = make_float2(acc[6], acc[7]);
      }
    }
    lds_barrier();                                            // (2) p1 dead; xh/xl and qh_tmp ready
    if constexpr (!kFourBar) {
      gdp_stage_tw_pt<HN, kPt0P>(sm.twh(), sm.twl(), sm.pt0h(), sm.pt0l(),
                                 sm.pt1h(), sm.pt1l(), tid, pm0, pm1, pm2, pm3);
      lds_barrier();                                          // (3) Tw and Pt ready
    }
    if (c0 + GCL < steps) fetch_tw_pt(c0 + GCL);

    // ======================================================= Phase 2: Tw x -> U'^T || Pt x -> o
    // Wave-to-tile map balances all four SIMDs (w%4): 12/12/12/12 WMMAs at HN=2, 12/12/15/12 at
    // HN=3, 12/9/9/12 at HN=4.
    const int tw_mi =
        (HN == 2) ? (w == 6 ? 0 : w == 0 ? 1 : w == 2 ? 2 : w == 3 ? 3 : -1)
      : (HN == 3) ? (w == 0 ? 0 : w == 6 ? 1 : w == 2 ? 2 : w == 3 ? 3 : -1)
                  : (w == 5 ? 0 : w == 1 ? 1 : w == 2 ? 2 : w == 3 ? 3 : -1);
    if (tw_mi >= 0) {
      const int tw_off = tw_mi == 0 ? kTwB0 : tw_mi == 1 ? kTwB1 : tw_mi == 2 ? kTwB2 : kTwB3;
      const int tw_pitch = tw_mi == 0 ? 20 : tw_mi == 1 ? 36 : tw_mi == 2 ? 52 : 68;
      unsigned oAh = (unsigned)((const char*)sm.twh() - sbase) +
                     (unsigned)((tw_off + lo * tw_pitch + 4 * hi) * 2);
      unsigned oAl = oAh + (unsigned)((const char*)sm.twl() - (const char*)sm.twh());
      unsigned oBh = lds_row_off(sbase, &sm.xh[0][0], GWTP16, 0, lane);
      unsigned oBl = lds_row_off(sbase, &sm.xl[0][0], GWTP16, 0, lane);
      v8f a0 = {}, a1 = {}, a2 = {};
      if (tw_mi == 3)      gdp_mma_pair_k<4>(sbase, oAh, oAl, oBh, oBl, a0, a1, a2);
      else if (tw_mi == 2) gdp_mma_pair_k<3>(sbase, oAh, oAl, oBh, oBl, a0, a1, a2);
      else if (tw_mi == 1) gdp_mma_pair_k<2>(sbase, oAh, oAl, oBh, oBl, a0, a1, a2);
      else                 gdp_mma_pair_k<1>(sbase, oAh, oAl, oBh, oBl, a0, a1, a2);
      split8_v8f_u2(a0 + (a1 + a2), &sm.uhi()[lo][tw_mi * 16 + 8 * hi],
                    &sm.ulo()[lo][tw_mi * 16 + 8 * hi]);
    } else if (w == 4 || (HN < 4 && w == 5)) {
      const int Lc = steps - c0 < GCL ? steps - c0 : GCL;
      const int c0_div = divn_c<HN>(c0);
      const int qbase = HN - 1 - (c0 - c0_div * HN);
      const int qtok0 = b0 + c0_div;
      const int nq = divn_c<HN>(Lc - 1 - qbase) + 1;
      const int q_off = (HN < 4 && w == 5) ? 16 : 0;
      if (q_off < nq) {
        const int qi = q_off + lo;
        v8f oa = {}, o1 = {}, o2 = {};
        if (qi < nq) {
          const float* src = &sm.qh_tmp[qi][8 * hi];
          const float2 t0 = *(const float2*)(src + 0);
          const float2 t1 = *(const float2*)(src + 2);
          const float2 t2 = *(const float2*)(src + 4);
          const float2 t3 = *(const float2*)(src + 6);
          oa[0] = qh[0] + t0.x; oa[1] = qh[1] + t0.y;
          oa[2] = qh[2] + t1.x; oa[3] = qh[3] + t1.y;
          oa[4] = qh[4] + t2.x; oa[5] = qh[5] + t2.y;
          oa[6] = qh[6] + t3.x; oa[7] = qh[7] + t3.y;
        }
        unsigned oAh = lds_row_off(sbase, &sm.xh[0][0], GWTP16, 0, lane);
        unsigned oAl = lds_row_off(sbase, &sm.xl[0][0], GWTP16, 0, lane);
        if (w == 4) {
          unsigned oBh = lds_row_off(sbase, &sm.pt0h()[0][0], kPt0P, 0, lane);
          unsigned oBl = lds_row_off(sbase, &sm.pt0l()[0][0], kPt0P, 0, lane);
          gdp_mma_pair_k<kPt0K>(sbase, oAh, oAl, oBh, oBl, oa, o1, o2);
        } else {
          if constexpr (HN < 4) {
            const int lo_c = (HN == 3 && lo >= 6) ? 5 : lo;
            unsigned oBh = (unsigned)((const char*)&sm.pt1h()[0][0] - sbase) +
                           (unsigned)((lo_c * GWTP16 + 4 * hi) * 2);
            unsigned oBl = (unsigned)((const char*)&sm.pt1l()[0][0] - sbase) +
                           (unsigned)((lo_c * GWTP16 + 4 * hi) * 2);
            gdp_mma_pair_k<4>(sbase, oAh, oAl, oBh, oBl, oa, o1, o2);
          }
        }
        oa += o1 + o2;
        if (qi < nq) {
          unsigned short* dst =
              g.o + (long)(qtok0 + qi) * g.op + (long)h * g.V + sl * GVS16 + 8 * hi;
          if (g.o_aligned) {
            *(r4d_u32x4*)dst = r4d_u32x4{
                bf16x2_rne_nan(oa[0], oa[1]), bf16x2_rne_nan(oa[2], oa[3]),
                bf16x2_rne_nan(oa[4], oa[5]), bf16x2_rne_nan(oa[6], oa[7]),
            };
          } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) dst[r] = (unsigned short)(bf16_hi_rne_nan(oa[r]) >> 16);
          }
        }
      }
    }
    lds_barrier();                                            // (3 / 4) U'^T ready

    // ======================================================= Phase 3: the state
    {
#pragma unroll
      for (int r = 0; r < 8; ++r) St[r] *= el;
      const bool odd = (lo & 1) != 0;
      const int kr_row0 = 4 * hi + (odd ? 8 : 0);
      unsigned oKr = (unsigned)((const char*)&sm.kr[0][0] - sbase) +
                     (unsigned)((kr_row0 * GKP16 + w * 16 + (lo & ~1)) * 2);
      unsigned oUh = lds_row_off(sbase, &sm.uhi()[0][0], GWTP16, 0, lane);
      unsigned oUl = lds_row_off(sbase, &sm.ulo()[0][0], GWTP16, 0, lane);
      LDSOPAQUE(oKr); LDSOPAQUE(oUh); LDSOPAQUE(oUl);
      v8f Sl = {};
      sched_barrier();
#pragma unroll
      for (int ks = 0; ks < GCL / 16; ++ks) {
        const unsigned ko = (unsigned)(ks * 32);
        const v8bf a =
            fragTO_b32(sbase, oKr + (unsigned)(ks * 16 * GKP16 * 2), (unsigned)(GKP16 * 2), odd);
        St = mma(a, fragO(sbase, oUh + ko), St);
        Sl = mma(a, fragO(sbase, oUl + ko), Sl);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __builtin_amdgcn_sched_group_barrier(0x100, 6, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);
      }
      sched_barrier();
      St += Sl;
    }
    if (c0 + GCL < steps) lds_barrier();                      // (4 / 5) kr, u dead; next block can stage
  }

  {
    const int e = sl * GVS16 + lo, d0 = w * 16 + 8 * hi;
    float* sp = g.state + sbase_st + (long)e * GKD + d0;
    *(float4*)sp = make_float4(St[0], St[1], St[2], St[3]);
    *(float4*)(sp + 4) = make_float4(St[4], St[5], St[6], St[7]);
  }
}

// 16-wave (512-thread) 32-row-slice scan specialisation for low N*H (N*H <= 16, V == 64, HN >= 3):
// launches 2*H*N <= 32 workgroups (1 WG/WGP = 4 waves/SIMD, zero 1-WG vs 2-WG WGP skew), halves
// global kr/qr/tw/pt traffic vs scan_v16 while keeping both V-slices of each head in lockstep in
// L2/L3, fits non-aliased Tw/Pt inside <= 64 KiB LDS for 4 barriers/block (no qh_tmp needed), and
// maps every Phase 1/2/3 WMMA tile to a dedicated wave (48/48/48/48, 27/27/24/24, 32/32/32/32 at
// HN == 3; 21/21/21/21 in Phase 2 at HN == 4).
template <int HN>
struct alignas(16) ScanSmem32_16w {
  static_assert(HN == 3 || HN == 4, "16-wave GVS=32 scan supports HN=3 and HN=4");
  static constexpr int kPt0K = (HN == 3) ? 3 : 4;
  static constexpr int kPt0P = kPt0K * 16 + 4;
  static constexpr int kPt1R = (HN == 3) ? 6 : 1;
  static constexpr int kMaxQ = (GCL + HN - 1) / HN;
  unsigned short kr[GCL][GKP16];
  alignas(16) union {
    struct {
      unsigned short hi[GVS][GKP16], lo[GVS][GKP16], qr[kMaxQ][GKP16];
      float egr[GCL], egq[kMaxQ], egl;
    } p1;
    struct {
      unsigned short uhi[GVS][GWTP16], ulo[GVS][GWTP16];
    } u;
  } y;
  alignas(16) struct {
    unsigned short twh[kTwTot], twl[kTwTot];
    unsigned short pt0h[16][kPt0P], pt0l[16][kPt0P];
    unsigned short pt1h[kPt1R][GWTP16], pt1l[kPt1R][GWTP16];
  } tw;
  alignas(16) unsigned short xh[GVS][GWTP16], xl[GVS][GWTP16];
};
static_assert(sizeof(ScanSmem32_16w<3>) <= 65536, "ScanSmem32_16w<3> must fit 64 KiB max/WG");
static_assert(sizeof(ScanSmem32_16w<4>) <= 65536, "ScanSmem32_16w<4> must fit 64 KiB max/WG");

template <int HN>
__global__ __launch_bounds__(512) R4D_WAVES(4) void r4d_gdp_scan_v32_16w_kernel(GdpArgs g, GdpScr sc) {
  __shared__ ScanSmem32_16w<HN> sm;
  constexpr int kPt0K = ScanSmem32_16w<HN>::kPt0K;
  constexpr int kPt0P = ScanSmem32_16w<HN>::kPt0P;
  constexpr int kMaxQ = ScanSmem32_16w<HN>::kMaxQ;
  char* const sbase_w = (char*)&sm;
  const char* const sbase = sbase_w;
  const int h = blockIdx.x, sl = blockIdx.y, s = blockIdx.z;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, lo = lane & 15, hi = lane >> 4;
  const int b0 = g.cu[s], e0 = g.cu[s + 1];
  if (e0 <= b0 || g.iw < 1) return;
  const int slot = g.sidx[(long)s * g.is0];
  if (slot < 0) {
    for (int idx = tid; idx < (e0 - b0) * GVS; idx += 512)
      g.o[(long)(b0 + idx / GVS) * g.op + (long)h * g.V + sl * GVS + idx % GVS] = 0;
    return;
  }
  if (slot >= g.slots) return;
  const bool warm = !g.init || g.init[s] != 0;
  const long sbase_st = (long)slot * g.ss0 + (long)h * g.ss1;

  // Each of the 16 waves owns one 16x16 state tile: K dims [16*st_kt, +16), V rows [16*st_et, +16).
  const int st_kt = w >> 1, st_et = w & 1;
  v8f St;
  {
    const int e = sl * GVS + st_et * 16 + lo, d0 = st_kt * 16 + 8 * hi;
    if (warm) {
      const float* sp = g.state + sbase_st + (long)e * GKD + d0;
      const float4 a = *(const float4*)sp, b = *(const float4*)(sp + 4);
      St[0] = a.x; St[1] = a.y; St[2] = a.z; St[3] = a.w;
      St[4] = b.x; St[5] = b.y; St[6] = b.z; St[7] = b.w;
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) St[r] = 0.f;
    }
  }

  const int steps = (e0 - b0) * HN;
  const long srow0 = (long)h * sc.S + (long)b0 * HN;
  const r4d_u32x4 z4 = { 0u, 0u, 0u, 0u };
  r4d_u32x4 pk0 = z4, pk1 = z4, pq0 = z4;
  r4d_u32x4 pm0 = z4, pm1 = z4;
  r4d_u32x4 pv0 = z4, pv1 = z4;
  float pe = 0.f;

  // Precompute per-thread prefetch indices and 32-bit LDS staging offsets once outside the loop.
  const int kr0 = tid >> 4, kpart = tid & 15;
  const int kr0_div = (HN == 3) ? divn_c<3>(kr0) : (kr0 >> 2);
  const int kr0_rem = kr0 - kr0_div * HN;
  const int vi0 = (w < 8) ? ((w >> 1) * 16 + 8 * hi) : 0;
  const int vi0_div = (HN == 3) ? divn_c<3>(vi0) : (vi0 >> 2);
  const int vi0_rem = vi0 - vi0_div * HN;

  int pm0_row = 0;
  unsigned pm0_lds_off = 0u;
  if (tid < 64) {
    const int r0 = tid >> 2, p0 = tid & 3;
    pm0_row = r0;
    const unsigned short* d =
        p0 < 2 ? &sm.tw.twh[kTwB0 + r0 * 20 + p0 * 8] : &sm.tw.twl[kTwB0 + r0 * 20 + (p0 - 2) * 8];
    pm0_lds_off = (unsigned)((const char*)d - sbase);
  } else if (tid < 192) {
    const int u = tid - 64, r1 = u >> 3, p1 = u & 7;
    pm0_row = 16 + r1;
    const unsigned short* d =
        p1 < 4 ? &sm.tw.twh[kTwB1 + r1 * 36 + p1 * 8] : &sm.tw.twl[kTwB1 + r1 * 36 + (p1 - 4) * 8];
    pm0_lds_off = (unsigned)((const char*)d - sbase);
  } else if (tid < 256) {
    const int u = tid - 192, r2 = u >> 2, p2 = u & 3;
    pm0_row = 32 + r2;
    pm0_lds_off = (unsigned)((const char*)&sm.tw.twh[kTwB2 + r2 * 52 + p2 * 8] - sbase);
  } else if (tid < 384) {
    const int u = tid - 256, r2 = u >> 3, p2 = u & 7;
    pm0_row = 32 + r2;
    const unsigned short* d = p2 < 2 ? &sm.tw.twh[kTwB2 + r2 * 52 + 32 + p2 * 8]
                                     : &sm.tw.twl[kTwB2 + r2 * 52 + (p2 - 2) * 8];
    pm0_lds_off = (unsigned)((const char*)d - sbase);
  } else {
    const int u = tid - 384, r3 = u >> 4, p3 = u & 15;
    pm0_row = 48 + r3;
    const unsigned short* d =
        p3 < 8 ? &sm.tw.twh[kTwB3 + r3 * 68 + p3 * 8] : &sm.tw.twl[kTwB3 + r3 * 68 + (p3 - 8) * 8];
    pm0_lds_off = (unsigned)((const char*)d - sbase);
  }

  constexpr int kPm1End = (HN == 3) ? (128 + 288) : (128 + 256);
  const bool pm1_has = (tid < kPm1End);
  int pm1_row = 0;
  unsigned pm1_lds_off = 0u;
  if (tid < 128) {
    const int r3 = 8 + (tid >> 4), p3 = tid & 15;
    pm1_row = 48 + r3;
    const unsigned short* d =
        p3 < 8 ? &sm.tw.twh[kTwB3 + r3 * 68 + p3 * 8] : &sm.tw.twl[kTwB3 + r3 * 68 + (p3 - 8) * 8];
    pm1_lds_off = (unsigned)((const char*)d - sbase);
  } else if constexpr (HN == 3) {
    const int u = tid - 128;
    if (u < 192) {
      const int rq = u / 12, pq = u - rq * 12;
      pm1_row = rq;
      const unsigned short* d =
          pq < 6 ? &sm.tw.pt0h[rq][pq * 8] : &sm.tw.pt0l[rq][(pq - 6) * 8];
      pm1_lds_off = (unsigned)((const char*)d - sbase);
    } else if (u < 288) {
      const int v = u - 192, rq = v >> 4, pq = v & 15;
      pm1_row = 16 + rq;
      const unsigned short* d =
          pq < 8 ? &sm.tw.pt1h[rq][pq * 8] : &sm.tw.pt1l[rq][(pq - 8) * 8];
      pm1_lds_off = (unsigned)((const char*)d - sbase);
    }
  } else {
    const int u = tid - 128;
    if (u < 256) {
      const int rq = u >> 4, pq = u & 15;
      pm1_row = rq;
      const unsigned short* d =
          pq < 8 ? &sm.tw.pt0h[rq][pq * 8] : &sm.tw.pt0l[rq][(pq - 8) * 8];
      pm1_lds_off = (unsigned)((const char*)d - sbase);
    }
  }

  auto fetch = [&](int c0, int c0_div, int c0_rem) __attribute__((always_inline)) {
    const int Lc = steps - c0 < GCL ? steps - c0 : GCL;
    const int qbase = HN - 1 - c0_rem;
    const int qtok0 = b0 + c0_div;
    const int nq = divn_c<HN>(Lc - 1 - qbase) + 1;
    if constexpr (HN == 4) {
      const long kp = g.kp;
      const unsigned short* kb =
          g.k + (long)(b0 + c0_div + kr0_div) * kp + (long)(h * 4 + kr0_rem) * GKD + kpart * 8;
      pk0 = (kr0 < Lc) ? *(const r4d_u32x4*)(kb) : z4;
      pk1 = (kr0 + 32 < Lc) ? *(const r4d_u32x4*)(kb + 8 * kp) : z4;
    } else {
      int j0 = c0_rem + kr0_rem, tq0 = c0_div + kr0_div;
      if (j0 >= 3) { j0 -= 3; ++tq0; }
      pk0 = (kr0 < Lc) ? *(const r4d_u32x4*)(g.k + (long)(b0 + tq0) * g.kp +
                                             (long)(h * 3 + j0) * GKD + kpart * 8)
                       : z4;
      const int tq1 = tq0 + 10 + (j0 >= 1), j1 = (j0 == 0) ? 2 : (j0 - 1);
      pk1 = (kr0 + 32 < Lc) ? *(const r4d_u32x4*)(g.k + (long)(b0 + tq1) * g.kp +
                                                  (long)(h * 3 + j1) * GKD + kpart * 8)
                            : z4;
    }
    pq0 = (kr0 < kMaxQ && kr0 < nq)
              ? *(const r4d_u32x4*)(g.q + (long)(qtok0 + kr0) * g.qp + (long)h * GKD + kpart * 8)
              : z4;
    if (w < 8) {
      const long vp = g.vp;
      if constexpr (HN == 4) {
        const unsigned short* vb = g.v + (long)(b0 + c0_div + vi0_div) * vp +
                                   (long)h * 4 * g.V + sl * GVS + (w & 1) * 16 + lo;
        pv0[0] = (vi0 + 0 < Lc) ? ldg_u16(vb + 0 * g.V) : 0u;
        pv0[1] = (vi0 + 1 < Lc) ? ldg_u16(vb + 1 * g.V) : 0u;
        pv0[2] = (vi0 + 2 < Lc) ? ldg_u16(vb + 2 * g.V) : 0u;
        pv0[3] = (vi0 + 3 < Lc) ? ldg_u16(vb + 3 * g.V) : 0u;
        const unsigned short* vb1 = vb + vp;
        pv1[0] = (vi0 + 4 < Lc) ? ldg_u16(vb1 + 0 * g.V) : 0u;
        pv1[1] = (vi0 + 5 < Lc) ? ldg_u16(vb1 + 1 * g.V) : 0u;
        pv1[2] = (vi0 + 6 < Lc) ? ldg_u16(vb1 + 2 * g.V) : 0u;
        pv1[3] = (vi0 + 7 < Lc) ? ldg_u16(vb1 + 3 * g.V) : 0u;
      } else {
        int j = c0_rem + vi0_rem, tq0 = c0_div + vi0_div;
        if (j >= 3) { j -= 3; ++tq0; }
        const unsigned short* vb =
            g.v + (long)(b0 + tq0) * vp + (long)h * 3 * g.V + sl * GVS + (w & 1) * 16 + lo;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          pv0[r] = vi0 + r < Lc ? ldg_u16(vb + j * g.V) : 0u;
          if (++j == 3) { j = 0; vb += vp; }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          pv1[r] = vi0 + 4 + r < Lc ? ldg_u16(vb + j * g.V) : 0u;
          if (++j == 3) { j = 0; vb += vp; }
        }
      }
    }
    pe = 0.f;
    if (tid < GCL) {
      if (tid < Lc) pe = sc.fac[srow0 + c0 + tid].x;
    } else if (tid < GCL + kMaxQ) {
      const int qi = tid - GCL;
      if (qi < nq) pe = sc.eq[(long)h * sc.T + qtok0 + qi];
    } else if (tid == GCL + kMaxQ) {
      pe = sc.fac[srow0 + c0].y;
    }
  };
  auto fetch_tw_pt = [&](int c0, int c0_div, int c0_rem) __attribute__((always_inline)) {
    const int Lc = steps - c0 < GCL ? steps - c0 : GCL;
    const int qbase = HN - 1 - c0_rem;
    const int qtok0 = b0 + c0_div;
    const int nq = divn_c<HN>(Lc - 1 - qbase) + 1;
    const unsigned short* twb = sc.tw + (srow0 + c0) * 128;
    const unsigned short* ptb = sc.pt + ((long)h * sc.T + qtok0) * 128;
    pm0 = (pm0_row < Lc) ? *(const r4d_u32x4*)(twb + tid * 8) : z4;
    if (tid < 128) {
      pm1 = (pm1_row < Lc) ? *(const r4d_u32x4*)(twb + 4096 + tid * 8) : z4;
    } else if (pm1_has) {
      pm1 = (pm1_row < nq) ? *(const r4d_u32x4*)(ptb + (tid - 128) * 8) : z4;
    }
  };

  fetch(0, 0, 0);
  fetch_tw_pt(0, 0, 0);

  int c0_div = 0, c0_rem = 0;
  for (int c0 = 0; c0 < steps; c0 += GCL) {
    int next_div = c0_div + (HN == 3 ? 21 : 16);
    int next_rem = (HN == 3) ? (c0_rem + 1) : 0;
    if constexpr (HN == 3) {
      if (next_rem == 3) { next_rem = 0; ++next_div; }
    }

    // ======================================================= Stage 0
    split8_v8f_u2(St, &sm.y.p1.hi[st_et * 16 + lo][st_kt * 16 + 8 * hi],
                  &sm.y.p1.lo[st_et * 16 + lo][st_kt * 16 + 8 * hi]);
    st_u4_u2(&sm.kr[kr0][kpart * 8], pk0);
    st_u4_u2(&sm.kr[kr0 + 32][kpart * 8], pk1);
    if (kr0 < kMaxQ) st_u4_u2(&sm.y.p1.qr[kr0][kpart * 8], pq0);
    if (tid < GCL) sm.y.p1.egr[tid] = pe;
    else if (tid < GCL + kMaxQ) sm.y.p1.egq[tid - GCL] = pe;
    else if (tid == GCL + kMaxQ) sm.y.p1.egl = pe;
    st_u4_u2((unsigned short*)(sbase_w + pm0_lds_off), pm0);
    if (pm1_has) st_u4_u2((unsigned short*)(sbase_w + pm1_lds_off), pm1);
    const r4d_u32x4 vc0 = pv0, vc1 = pv1;
    lds_barrier();                                            // (1) p1, kr, tw, pt ready
    if (c0 + GCL < steps) fetch(c0 + GCL, next_div, next_rem);
    const float el = __builtin_bit_cast(
        float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, sm.y.p1.egl)));

    // ======================================================= Phase 1: R -> x^T (w 0-7) || q.H0 (w 8-11 / 8-9)
    v8f qh = {};
    if (w < 8) {
      const int mt = w >> 1, nt = w & 1;
      unsigned oA  = lds_row_off(sbase, &sm.kr[0][0], GKP16, mt * 16, lane);
      unsigned oBh = lds_row_off(sbase, &sm.y.p1.hi[0][0], GKP16, nt * 16, lane);
      unsigned oBl = lds_row_off(sbase, &sm.y.p1.lo[0][0], GKP16, nt * 16, lane);
      LDSOPAQUE(oA); LDSOPAQUE(oBh); LDSOPAQUE(oBl);
      v8f acc = {}, acl = {};
      sched_barrier();
#pragma unroll
      for (int ks = 0; ks < GKD / 16; ++ks) {
        const unsigned ko = (unsigned)(ks * 32);
        const v8bf a = fragO(sbase, oA + ko);
        acc = mma(a, fragO(sbase, oBh + ko), acc);
        acl = mma(a, fragO(sbase, oBl + ko), acl);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __builtin_amdgcn_sched_group_barrier(0x100, 6, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
      }
      sched_barrier();
      acc += acl;
      const int e = nt * 16 + lo, i0 = mt * 16 + 8 * hi;
      v8f xv;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        xv[r]     = bf16w_lo(vc0[r]) - sm.y.p1.egr[i0 + r] * acc[r];
        xv[4 + r] = bf16w_lo(vc1[r]) - sm.y.p1.egr[i0 + 4 + r] * acc[4 + r];
      }
      split8_v8f_u2(xv, &sm.xh[e][i0], &sm.xl[e][i0]);
    } else if (w < (HN == 3 ? 12 : 10)) {
      const int mq = (w - 8) >> 1, nt = (w - 8) & 1;
      const int q_lo = (HN == 3 && mq == 1 && lo >= 6) ? 5 : lo;
      unsigned oAh = lds_row_off(sbase, &sm.y.p1.hi[0][0], GKP16, nt * 16, lane);
      unsigned oAl = lds_row_off(sbase, &sm.y.p1.lo[0][0], GKP16, nt * 16, lane);
      unsigned oB  = (unsigned)((const char*)&sm.y.p1.qr[0][0] - sbase) +
                     (unsigned)(((mq * 16 + q_lo) * GKP16 + 4 * hi) * 2);
      LDSOPAQUE(oAh); LDSOPAQUE(oAl); LDSOPAQUE(oB);
      v8f qhl = {};
      sched_barrier();
#pragma unroll
      for (int ks = 0; ks < GKD / 16; ++ks) {
        const unsigned ko = (unsigned)(ks * 32);
        const v8bf b = fragO(sbase, oB + ko);
        qh  = mma(fragO(sbase, oAh + ko), b, qh);
        qhl = mma(fragO(sbase, oAl + ko), b, qhl);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __builtin_amdgcn_sched_group_barrier(0x100, 6, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
      }
      sched_barrier();
      qh += qhl;
      const float eq = sm.y.p1.egq[mq * 16 + q_lo];
#pragma unroll
      for (int r = 0; r < 8; ++r) qh[r] *= eq;
    }
    lds_barrier();                                            // (2) p1 dead; xh/xl ready
    if (c0 + GCL < steps) fetch_tw_pt(c0 + GCL, next_div, next_rem);

    // ======================================================= Phase 2: Tw x -> U'^T || Pt x -> g.o
    // Dedicated 1-tile-per-wave SIMD map: 27/27/24/24 WMMAs/SIMD at HN=3, 21/21/21/21 at HN=4.
    const int tw_mi =
        (HN == 3) ? (w < 8 ? (3 - (w >> 1)) : -1)
                  : (w < 2 ? 2 : w < 4 ? 3 : (w >= 6 && w < 8) ? 1 : (w >= 10 && w < 12) ? 0 : -1);
    if (tw_mi >= 0) {
      const int et = w & 1, e = et * 16 + lo;
      const int tw_off = tw_mi == 0 ? kTwB0 : tw_mi == 1 ? kTwB1 : tw_mi == 2 ? kTwB2 : kTwB3;
      const int tw_pitch = tw_mi == 0 ? 20 : tw_mi == 1 ? 36 : tw_mi == 2 ? 52 : 68;
      unsigned oAh = (unsigned)((const char*)&sm.tw.twh[0] - sbase) +
                     (unsigned)((tw_off + lo * tw_pitch + 4 * hi) * 2);
      unsigned oAl = oAh + (unsigned)((const char*)&sm.tw.twl[0] - (const char*)&sm.tw.twh[0]);
      unsigned oBh = lds_row_off(sbase, &sm.xh[0][0], GWTP16, et * 16, lane);
      unsigned oBl = lds_row_off(sbase, &sm.xl[0][0], GWTP16, et * 16, lane);
      v8f a0 = {}, a1 = {}, a2 = {};
      if (tw_mi == 3)      gdp_mma_pair_k<4>(sbase, oAh, oAl, oBh, oBl, a0, a1, a2);
      else if (tw_mi == 2) gdp_mma_pair_k<3>(sbase, oAh, oAl, oBh, oBl, a0, a1, a2);
      else if (tw_mi == 1) gdp_mma_pair_k<2>(sbase, oAh, oAl, oBh, oBl, a0, a1, a2);
      else                 gdp_mma_pair_k<1>(sbase, oAh, oAl, oBh, oBl, a0, a1, a2);
      split8_v8f_u2(a0 + (a1 + a2), &sm.y.u.uhi[e][tw_mi * 16 + 8 * hi],
                    &sm.y.u.ulo[e][tw_mi * 16 + 8 * hi]);
    } else if (w >= 8 && w < (HN == 3 ? 12 : 10)) {
      const int mq = (w - 8) >> 1, nt = (w - 8) & 1;
      const int Lc = steps - c0 < GCL ? steps - c0 : GCL;
      const int qbase = HN - 1 - c0_rem;
      const int qtok0 = b0 + c0_div;
      const int nq = divn_c<HN>(Lc - 1 - qbase) + 1;
      const int q_off = mq * 16;
      if (q_off < nq) {
        unsigned oAh = lds_row_off(sbase, &sm.xh[0][0], GWTP16, nt * 16, lane);
        unsigned oAl = lds_row_off(sbase, &sm.xl[0][0], GWTP16, nt * 16, lane);
        v8f oa = qh, o1 = {}, o2 = {};
        if (mq == 0) {
          unsigned oBh = lds_row_off(sbase, &sm.tw.pt0h[0][0], kPt0P, 0, lane);
          unsigned oBl = lds_row_off(sbase, &sm.tw.pt0l[0][0], kPt0P, 0, lane);
          gdp_mma_pair_k<kPt0K>(sbase, oAh, oAl, oBh, oBl, oa, o1, o2);
        } else if constexpr (HN == 3) {
          const int lo_c = (lo >= 6) ? 5 : lo;
          unsigned oBh = (unsigned)((const char*)&sm.tw.pt1h[0][0] - sbase) +
                         (unsigned)((lo_c * GWTP16 + 4 * hi) * 2);
          unsigned oBl = (unsigned)((const char*)&sm.tw.pt1l[0][0] - sbase) +
                         (unsigned)((lo_c * GWTP16 + 4 * hi) * 2);
          gdp_mma_pair_k<4>(sbase, oAh, oAl, oBh, oBl, oa, o1, o2);
        }
        oa += o1 + o2;
        const int qi = q_off + lo;
        if (qi < nq) {
          unsigned short* dst =
              g.o + (long)(qtok0 + qi) * g.op + (long)h * g.V + sl * GVS + nt * 16 + 8 * hi;
          if (g.o_aligned) {
            *(r4d_u32x4*)dst = r4d_u32x4{
                bf16x2_rne_nan(oa[0], oa[1]), bf16x2_rne_nan(oa[2], oa[3]),
                bf16x2_rne_nan(oa[4], oa[5]), bf16x2_rne_nan(oa[6], oa[7]),
            };
          } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) dst[r] = (unsigned short)(bf16_hi_rne_nan(oa[r]) >> 16);
          }
        }
      }
    }
    lds_barrier();                                            // (3) U'^T ready

    // ======================================================= Phase 3: the state (all 16 waves)
    {
#pragma unroll
      for (int r = 0; r < 8; ++r) St[r] *= el;
      const bool odd = (lo & 1) != 0;
      const int kr_row0 = 4 * hi + (odd ? 8 : 0);
      unsigned oKr = (unsigned)((const char*)&sm.kr[0][0] - sbase) +
                     (unsigned)((kr_row0 * GKP16 + st_kt * 16 + (lo & ~1)) * 2);
      unsigned oUh = lds_row_off(sbase, &sm.y.u.uhi[0][0], GWTP16, st_et * 16, lane);
      unsigned oUl = lds_row_off(sbase, &sm.y.u.ulo[0][0], GWTP16, st_et * 16, lane);
      LDSOPAQUE(oKr); LDSOPAQUE(oUh); LDSOPAQUE(oUl);
      v8f Sl = {};
      sched_barrier();
#pragma unroll
      for (int ks = 0; ks < GCL / 16; ++ks) {
        const unsigned ko = (unsigned)(ks * 32);
        const v8bf a =
            fragTO_b32(sbase, oKr + (unsigned)(ks * 16 * GKP16 * 2), (unsigned)(GKP16 * 2), odd);
        St = mma(a, fragO(sbase, oUh + ko), St);
        Sl = mma(a, fragO(sbase, oUl + ko), Sl);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __builtin_amdgcn_sched_group_barrier(0x100, 6, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);
      }
      sched_barrier();
      St += Sl;
    }
    if (c0 + GCL < steps) lds_barrier();                      // (4) kr, u, tw dead; restage next block
    c0_div = next_div;
    c0_rem = next_rem;
  }

  {
    const int e = sl * GVS + st_et * 16 + lo, d0 = st_kt * 16 + 8 * hi;
    float* sp = g.state + sbase_st + (long)e * GKD + d0;
    *(float4*)sp = make_float4(St[0], St[1], St[2], St[3]);
    *(float4*)(sp + 4) = make_float4(St[4], St[5], St[6], St[7]);
  }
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

/* Zeroed head-pair arrival counters keyed by (device, stream, o_q), kept alive for recorded passes
 * and released when the output buffer's memory is freed (r4d_keyed.h). */
struct GdpPairBlocks {
  std::vector<unsigned*> all;
  int64_t cap = 0;
};
using GdpPairKey = std::tuple<int, const void*, const char*>;
std::mutex g_pair_mu;
std::map<GdpPairKey, GdpPairBlocks> g_pair_blocks;

void gdp_pair_freed(const char* lo, const char* hi) {
  std::vector<std::pair<int, void*>> gone;
  {
    std::lock_guard<std::mutex> lk(g_pair_mu);
    for (auto it = g_pair_blocks.begin(); it != g_pair_blocks.end();) {
      const char* out = std::get<2>(it->first);
      if (out >= lo && out < hi) {
        const int dev = std::get<0>(it->first);
        for (unsigned* p : it->second.all) gone.push_back({ dev, p });
        it = g_pair_blocks.erase(it);
      } else {
        ++it;
      }
    }
  }
  if (gone.empty()) return;
  int was = 0;
  const bool had = hipGetDevice(&was) == hipSuccess;
  for (const auto& [dev, p] : gone) {
    (void)hipSetDevice(dev);
    (void)hipFree(p);
  }
  if (had) (void)hipSetDevice(was);
}
[[maybe_unused]] const int g_pair_reg = r4d::on_freed(gdp_pair_freed);

unsigned* gdp_pair_ctr(RadStream s, const void* out, int64_t npairs) {
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess) return nullptr;
  const GdpPairKey key{ dev, (const void*)s, static_cast<const char*>(out) };
  int64_t want = 4096;
  {
    std::lock_guard<std::mutex> lk(g_pair_mu);
    if (auto it = g_pair_blocks.find(key); it != g_pair_blocks.end()) {
      if (!it->second.all.empty() && it->second.cap >= npairs) return it->second.all.back();
      want = it->second.cap > 0 ? it->second.cap * 2 : 4096;
    }
  }
  while (want < npairs) want *= 2;
  const size_t bytes = (size_t)want * sizeof(unsigned);
  void* p = nullptr;
  if (hipMalloc(&p, bytes) != hipSuccess) return nullptr;
  if (hipMemset(p, 0, bytes) != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
    (void)hipFree(p);
    return nullptr;
  }
  unsigned* kept = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_pair_mu);
    GdpPairBlocks& b = g_pair_blocks[key];
    if (!b.all.empty() && b.cap >= npairs) {
      kept = b.all.back();
    } else {
      b.all.push_back((unsigned*)p);
      b.cap = want;
      return (unsigned*)p;
    }
  }
  (void)hipFree(p);
  return kept;
}

int gdp_launch(const RadArgs* a, RadStream s, bool chunk) {
  const int n_opd = chunk ? 12 : 13;
  if (!a || a->n_t < n_opd) return R4D_NO(RAD_E_INVAL);
  const RadTensor* in_x = (!chunk && a->n_t > 16) ? r4d_opt(a, 16) : nullptr;
  const RadTensor* ab_w = (!chunk && a->n_t > 17) ? r4d_opt(a, 17) : nullptr;
  if (in_x || ab_w) {
    if (!in_x || !ab_w) return R4D_NO(RAD_E_INVAL);
  }
  for (int i = 0; i < 10; ++i) {
    if (in_x && (i == GP_A || i == GP_B)) continue;
    if (!r4d_opt(a, i)) return R4D_NO(RAD_E_INVAL);
  }
  const RadTensor* o = r4d_opt(a, n_opd - 1);
  if (!o) return R4D_NO(RAD_E_INVAL);
  const RadTensor* acc = chunk ? nullptr : r4d_opt(a, 10);
  const RadTensor* init = r4d_opt(a, chunk ? 10 : 11);

  GdpArgs g{};
  const long long H = r4d_geti_or(a, "heads", 0), K = r4d_geti_or(a, "head_k", 0),
                  V = r4d_geti_or(a, "head_v", 0), n = r4d_geti_or(a, "householder", 0);
  if (K != GKD || V < GVS || V > 128 || V % GVS || n < (chunk ? 2 : 1) || n > GMAXN || H < 1 ||
      H > 65535)
    return R4D_NO(RAD_E_SHAPE);
  if (!chunk) {
    const char* mode = r4d_gets(a, "mode");
    if (!mode) return R4D_NO(RAD_E_INVAL);
    if (!std::strcmp(mode, "verify")) g.verify = 1;
    else if (std::strcmp(mode, "prefill")) return R4D_NO(RAD_E_INVAL);
    /* state_form: per_candidate (absent) or anchor, verify only (libref ref_gdp.cpp). */
    const char* form = r4d_gets(a, "state_form");
    if (form && std::strcmp(form, "anchor") && std::strcmp(form, "per_candidate"))
      return R4D_NO(RAD_E_INVAL);
    g.anchor = g.verify && form && !std::strcmp(form, "anchor");
  }
  g.scale = (float)r4d_getf(a, "scale", 1.0);
  g.eps = (float)r4d_getf(a, "l2_eps", 1e-6);
  g.lower = (float)r4d_getf(a, "lower_bound", -INFINITY);
  if (!std::isfinite(g.scale) || !std::isfinite(g.eps) || g.eps <= 0 || std::isnan(g.lower) ||
      g.lower > 0.0f)
    return R4D_NO(RAD_E_SHAPE);

  const RadTensor *q = r4d_opt(a, GP_Q), *k = r4d_opt(a, GP_K), *v = r4d_opt(a, GP_V),
                  *ga = r4d_opt(a, GP_A), *gb = r4d_opt(a, GP_B), *al = r4d_opt(a, GP_ALOG),
                  *dt = r4d_opt(a, GP_DTB), *st = r4d_opt(a, GP_STATE), *idx = r4d_opt(a, GP_IDX),
                  *cu = r4d_opt(a, GP_CU);
  R4D_DT(q, RAD_BF16); R4D_DT(k, RAD_BF16); R4D_DT(v, RAD_BF16);
  if (!in_x) { R4D_DT(ga, RAD_BF16); R4D_DT(gb, RAD_BF16); }
  R4D_DT(o, RAD_BF16); R4D_DT(al, RAD_F32); R4D_DT(dt, RAD_F32);
  R4D_DT(st, RAD_F32);  R4D_DT(idx, RAD_I32); R4D_DT(acc, RAD_I32); R4D_DT(init, RAD_I32);
  int N = 0;
  if (const int rc = seqs_of(cu, &N); rc != RAD_OK) return rc;
  if (N > 65535) return R4D_NO(RAD_E_SHAPE);
  const long long T = q->rank >= 1 ? q->shape[0] : 0;
  /* Steps (T * householder) and their per-sequence offsets are 32-bit in the kernels. */
  if (T < 1 || T * n >= (1LL << 31)) return R4D_NO(RAD_E_SHAPE);
  auto fits_i32 = [](long long x) { return x >= 0 && x <= 0x7fffffffLL; };
  const long long qp = gdp_rows(q, T, H * K), kp = gdp_rows(k, T, H * n * K),
                  vp = gdp_rows(v, T, H * n * V), ap = in_x ? 0 : gdp_rows(ga, T, H),
                  bp = in_x ? 0 : gdp_rows(gb, T, H * n), op = gdp_rows(o, T, H * V);
  if (!fits_i32(qp) || !fits_i32(kp) || !fits_i32(vp) || !fits_i32(ap) || !fits_i32(bp) ||
      !fits_i32(op))
    return R4D_NO(RAD_E_STRIDE);
  /* q and k are read in 16-byte (chunk) or 8-byte (update) runs. */
  if (!aligned(q->data, 16) || !aligned(k->data, 16) || qp % 8 || kp % 8)
    return R4D_NO(RAD_E_STRIDE);
  if (r4d_numel(al) != H || r4d_numel(dt) != H || !r4d_contig(al) || !r4d_contig(dt))
    return R4D_NO(RAD_E_SHAPE);
  if (st->rank != 4 || st->shape[1] != H || st->shape[2] != V || st->shape[3] != K ||
      !fits_i32(st->shape[0]))
    return R4D_NO(RAD_E_SHAPE);
  /* A state row is 128 dense floats, read and written as float4s. */
  if (st->stride[3] != 1 || st->stride[2] != K || st->stride[0] % 4 || st->stride[1] % 4 ||
      !fits_i32(st->stride[0]) || !fits_i32(st->stride[1]) || !aligned(st->data, 16))
    return R4D_NO(RAD_E_STRIDE);
  if (idx->rank != 2 || idx->shape[0] < N || idx->shape[1] < 1 || !fits_i32(idx->shape[1]))
    return R4D_NO(RAD_E_SHAPE);
  if (!fits_i32(idx->stride[0]) || !fits_i32(idx->stride[1])) return R4D_NO(RAD_E_STRIDE);
  if ((acc && (r4d_numel(acc) < N || !r4d_contig(acc))) ||
      (init && (r4d_numel(init) < N || !r4d_contig(init))))
    return R4D_NO(RAD_E_SHAPE);

  g.q = (const unsigned short*)q->data;  g.k = (const unsigned short*)k->data;
  g.v = (const unsigned short*)v->data;
  g.a = in_x ? nullptr : (const unsigned short*)ga->data;
  g.b = in_x ? nullptr : (const unsigned short*)gb->data;
  g.o = (unsigned short*)o->data;
  g.qp = (int)qp; g.kp = (int)kp; g.vp = (int)vp; g.ap = (int)ap; g.bp = (int)bp; g.op = (int)op;
  g.alog = (const float*)al->data; g.dtb = (const float*)dt->data;
  g.state = (float*)st->data;
  g.ss0 = (int)st->stride[0]; g.ss1 = (int)st->stride[1]; g.slots = (int)st->shape[0];
  g.sidx = (const int*)idx->data;
  g.is0 = (int)idx->stride[0]; g.is1 = (int)idx->stride[1]; g.iw = (int)idx->shape[1];
  g.cu = (const int*)cu->data;
  g.acc = acc ? (const int*)acc->data : nullptr;
  g.init = init ? (const int*)init->data : nullptr;
  g.H = (int)H; g.V = (int)V; g.n = (int)n; g.N = N;

  const RadTensor* cw = !chunk && a->n_t > 13 ? r4d_opt(a, 13) : nullptr;
  const RadTensor* cs = !chunk && a->n_t > 14 ? r4d_opt(a, 14) : nullptr;
  const RadTensor* cidx = !chunk && a->n_t > 15 ? r4d_opt(a, 15) : nullptr;
  if (cw || cs || cidx) {
    if (!cw || !cs) return R4D_NO(RAD_E_INVAL);
    if (V != 64) return R4D_NO(RAD_E_UNSUPPORTED);
    R4D_DT(cw, RAD_BF16);
    R4D_DT(cs, RAD_BF16);
    R4D_DT(cidx, RAD_I32);
    const long long conv_dim = H * K + H * n * K + H * n * V;
    if (cw->rank != 2 || cw->shape[0] < conv_dim || cw->shape[1] != 4 || cw->stride[1] != 1)
      return R4D_NO(RAD_E_SHAPE);
    if (!aligned(cw->data, 8) || (cw->stride[0] % 4) != 0 || !fits_i32(cw->stride[0]))
      return R4D_NO(RAD_E_STRIDE);
    if (cs->rank != 3 || cs->shape[1] < conv_dim || cs->shape[2] < 3 ||
        !fits_i32(cs->shape[0]) || !fits_i32(cs->shape[2]))
      return R4D_NO(RAD_E_SHAPE);
    if (!fits_i32(cs->stride[0]) || !fits_i32(cs->stride[1]) || !fits_i32(cs->stride[2]))
      return R4D_NO(RAD_E_STRIDE);
    if (cidx && (r4d_numel(cidx) < N || cidx->stride[cidx->rank - 1] != 1))
      return R4D_NO(RAD_E_SHAPE);
    g.cw = (const unsigned short*)cw->data;
    g.cw_ld = (int)cw->stride[0];
    g.cstate = (unsigned short*)cs->data;
    g.cs0 = (int)cs->stride[0];
    g.cs1 = (int)cs->stride[1];
    g.cs2 = (int)cs->stride[2];
    g.cslots = (int)cs->shape[0];
    g.cslen = (int)cs->shape[2];
    g.cidx = cidx ? (const int*)cidx->data : nullptr;
  }
  if (in_x) {
    if (V != 64) return R4D_NO(RAD_E_UNSUPPORTED);
    R4D_DT(in_x, RAD_BF16);
    R4D_DT(ab_w, RAD_BF16);
    if (in_x->rank != 2 || in_x->shape[0] != T || in_x->shape[1] < 1 || in_x->stride[1] != 1)
      return R4D_NO(RAD_E_SHAPE);
    const long long K_in = in_x->shape[1];
    if (K_in >= (1LL << 31)) return R4D_NO(RAD_E_SHAPE);
    if (ab_w->rank != 2 || ab_w->shape[0] != H + H * n || ab_w->shape[1] != K_in ||
        ab_w->stride[1] != 1)
      return R4D_NO(RAD_E_SHAPE);
    if (!fits_i32(in_x->stride[0]) || !fits_i32(ab_w->stride[0])) return R4D_NO(RAD_E_STRIDE);
    g.in_x = (const unsigned short*)in_x->data;
    g.ab_w = (const unsigned short*)ab_w->data;
    g.in_xp = (int)in_x->stride[0];
    g.ab_wp = (int)ab_w->stride[0];
    g.K_in = (int)K_in;
    g.ab_aligned = ((K_in % 8) == 0 && aligned(in_x->data, 16) && aligned(ab_w->data, 16) &&
                    (in_x->stride[0] % 8) == 0 && (ab_w->stride[0] % 8) == 0) ? 1 : 0;
  }
  const RadTensor* zg = (!chunk && a->n_t > 18) ? r4d_opt(a, 18) : nullptr;
  const RadTensor* gw = (!chunk && a->n_t > 19) ? r4d_opt(a, 19) : nullptr;
  const RadTensor* oq = (!chunk && a->n_t > 20) ? r4d_opt(a, 20) : nullptr;
  const RadTensor* os = (!chunk && a->n_t > 21) ? r4d_opt(a, 21) : nullptr;
  if (zg || gw) {
    if (!zg || !gw) return R4D_NO(RAD_E_INVAL);
    if (V != 64 || !g.cw || !g.in_x) return R4D_NO(RAD_E_UNSUPPORTED);
    R4D_DT(zg, RAD_BF16);
    R4D_DT(gw, RAD_F32);
    const long long zp = gdp_rows(zg, T, H * V);
    if (!fits_i32(zp)) return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(gw) != H * V || !r4d_contig(gw)) return R4D_NO(RAD_E_SHAPE);
    g.norm_eps = (float)r4d_getf(a, "norm_eps", 1e-5);
    if (!std::isfinite(g.norm_eps) || g.norm_eps <= 0.f) return R4D_NO(RAD_E_SHAPE);
    g.z_gate = (const unsigned short*)zg->data;
    g.o_norm_w = (const float*)gw->data;
    g.zp = (int)zp;
    g.o_aligned = (aligned(o->data, 8) && (op % 4) == 0) ? 1 : 0;
  }
  if (oq || os) {
    if (!oq || !os || !g.z_gate) return R4D_NO(RAD_E_INVAL);
    if (H & 1) return R4D_NO(RAD_E_UNSUPPORTED);
    R4D_DT(oq, RAD_I8);
    R4D_DT(os, RAD_F32);
    const long long oqp = gdp_rows(oq, T, H * V);
    const long long osp = gdp_rows(os, T, H >> 1);
    if (!fits_i32(oqp) || !fits_i32(osp)) return R4D_NO(RAD_E_STRIDE);
    const int64_t npairs = (int64_t)N * (H >> 1);
    g.pair_ctr = gdp_pair_ctr(s, oq->data, npairs);
    if (!g.pair_ctr) return R4D_NO(RAD_E_DEVICE);
    g.oq = (signed char*)oq->data;
    g.os = (float*)os->data;
    g.oqp = (int)oqp;
    g.osp = (int)osp;
    g.o_aligned = (g.o_aligned && aligned(oq->data, 4) && (oqp % 4) == 0) ? 1 : 0;
  }

  const dim3 grid((unsigned)(V / GVS), (unsigned)H, (unsigned)N);
  if (chunk) {
    /* With scratch, the state-independent half runs first over every block at once (prep), then
     * the sequential scan; without, the fused kernel does both (the same values up to summation
     * order). A short scratch (a launch past the band the hook was asked for) also falls back. */
    g.o_aligned = (aligned(o->data, 16) && (op % 8) == 0) ? 1 : 0;
    const GdpScrLayout L = gdp_scr_layout(H, T, n);
    if (a->scratch && a->scratch_bytes >= L.total && aligned(a->scratch, 256)) {
      char* base = (char*)a->scratch;
      GdpScr sc{};
      sc.tw = (unsigned short*)(base + L.tw); sc.pt = (unsigned short*)(base + L.pt);
      sc.fac = (float2*)(base + L.fac); sc.eq = (float*)(base + L.eq);
      sc.S = (int)(T * n); sc.T = (int)T;
      const long long nblk = T * n / GCL + N;            /* >= the blocks of every sequence */
      if (nblk >= (1LL << 31)) return R4D_NO(RAD_E_SHAPE);
      const unsigned nblk_launch = r4d_cliff_rows((unsigned)nblk, (unsigned)H, 8);
      if (n == 3)
        hipLaunchKernelGGL((r4d_gdp_prep_kernel<3>), dim3(nblk_launch, (unsigned)H), dim3(256), 0,
                           (hipStream_t)s, g, sc);
      else if (n == 2)
        hipLaunchKernelGGL((r4d_gdp_prep_kernel<2>), dim3(nblk_launch, (unsigned)H), dim3(256), 0,
                           (hipStream_t)s, g, sc);
      else
        hipLaunchKernelGGL((r4d_gdp_prep_kernel<4>), dim3(nblk_launch, (unsigned)H), dim3(256), 0,
                           (hipStream_t)s, g, sc);
      const long long nh_tot_scan = (long long)N * H;
      const long long nh_lim = (n == 2) ? 16 : 24;
      if (nh_tot_scan <= 16 && V == 64 && (n == 3 || n == 4)) {
        const dim3 grid32((unsigned)H, (unsigned)(V / GVS), (unsigned)N);
        if (n == 3)
          hipLaunchKernelGGL((r4d_gdp_scan_v32_16w_kernel<3>), grid32, dim3(512), 0, (hipStream_t)s, g, sc);
        else
          hipLaunchKernelGGL((r4d_gdp_scan_v32_16w_kernel<4>), grid32, dim3(512), 0, (hipStream_t)s, g, sc);
      } else if (nh_tot_scan <= nh_lim && V == 64) {
        const dim3 grid16((unsigned)H, (unsigned)(V / GVS16), (unsigned)N);
        if (n == 3)
          hipLaunchKernelGGL((r4d_gdp_scan_v16_kernel<3>), grid16, dim3(256), 0, (hipStream_t)s, g, sc);
        else if (n == 2)
          hipLaunchKernelGGL((r4d_gdp_scan_v16_kernel<2>), grid16, dim3(256), 0, (hipStream_t)s, g, sc);
        else
          hipLaunchKernelGGL((r4d_gdp_scan_v16_kernel<4>), grid16, dim3(256), 0, (hipStream_t)s, g, sc);
      } else {
        const dim3 grid_scan((unsigned)H, (unsigned)(V / GVS), (unsigned)N);
        if (n == 3)
          hipLaunchKernelGGL((r4d_gdp_scan_kernel<3>), grid_scan, dim3(256), 0, (hipStream_t)s, g, sc);
        else if (n == 2)
          hipLaunchKernelGGL((r4d_gdp_scan_kernel<2>), grid_scan, dim3(256), 0, (hipStream_t)s, g, sc);
        else
          hipLaunchKernelGGL((r4d_gdp_scan_kernel<4>), grid_scan, dim3(256), 0, (hipStream_t)s, g, sc);
      }
    } else {
      hipLaunchKernelGGL(r4d_gdp_chunk_kernel, grid, dim3(256), 0, (hipStream_t)s, g);
    }
  } else {
    /* The anchor's records hold a token's update in a head's block: at least one window of the
     * core's widest (six columns, one factor column among them) must fit. */
    if (g.anchor && (g.iw < 4 || 6 * (1 + n * (GKD + V + 1)) > V * GKD)) return R4D_NO(RAD_E_SHAPE);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && T <= 64;
    if ((g.anchor || g.cw || g.in_x) && V == 64) {
      const unsigned nh_tot = (unsigned)((long long)N * H);
      // 512-thread (16-wave, 8 lanes/row, S[16]) mode doubles active waves/SIMD at low N * H
      // while staying within chain_room (12 * 16 = 192 waves <= 384) and <32 KiB LDS.
      const bool use_512 = (!chain && nh_tot <= 32u) || (nh_tot <= 16u);
      auto launch_v64 = [&](auto fc, auto fa, auto fg, auto thr_c, auto hn_c) {
        constexpr bool FC = decltype(fc)::value;
        constexpr bool FA = decltype(fa)::value;
        constexpr bool FG = decltype(fg)::value;
        constexpr int THR = decltype(thr_c)::value;
        constexpr int HN = decltype(hn_c)::value;
        const dim3 agrid(chain ? nh_tot : r4d_cliff_rows(nh_tot, 1u, (uint32_t)(THR / 32)));
        if (chain)
          hipLaunchKernelGGL((r4d_gdp_anchor_v64_kernel<FC, FA, FG, THR, HN, r4dchain>),
                             agrid, dim3(THR), 0, (hipStream_t)s, g);
        else
          hipLaunchKernelGGL((r4d_gdp_anchor_v64_kernel<FC, FA, FG, THR, HN, R4dUnchained>),
                             agrid, dim3(THR), 0, (hipStream_t)s, g);
      };
      if (g.cw && g.in_x && g.z_gate) {
        if (n == 3) {
          if (use_512) launch_v64(std::true_type{}, std::true_type{}, std::true_type{},
                                  std::integral_constant<int, 512>{}, std::integral_constant<int, 3>{});
          else         launch_v64(std::true_type{}, std::true_type{}, std::true_type{},
                                  std::integral_constant<int, 256>{}, std::integral_constant<int, 3>{});
        } else {
          launch_v64(std::true_type{}, std::true_type{}, std::true_type{},
                     std::integral_constant<int, 256>{}, std::integral_constant<int, 0>{});
        }
      } else if (g.cw && g.in_x) {
        if (n == 3) {
          if (use_512) launch_v64(std::true_type{}, std::true_type{}, std::false_type{},
                                  std::integral_constant<int, 512>{}, std::integral_constant<int, 3>{});
          else         launch_v64(std::true_type{}, std::true_type{}, std::false_type{},
                                  std::integral_constant<int, 256>{}, std::integral_constant<int, 3>{});
        } else {
          launch_v64(std::true_type{}, std::true_type{}, std::false_type{},
                     std::integral_constant<int, 256>{}, std::integral_constant<int, 0>{});
        }
      } else if (g.cw) {
        launch_v64(std::true_type{}, std::false_type{}, std::false_type{},
                   std::integral_constant<int, 256>{}, std::integral_constant<int, 0>{});
      } else if (g.in_x) {
        launch_v64(std::false_type{}, std::true_type{}, std::false_type{},
                   std::integral_constant<int, 256>{}, std::integral_constant<int, 0>{});
      } else {
        if (use_512) launch_v64(std::false_type{}, std::false_type{}, std::false_type{},
                                std::integral_constant<int, 512>{}, std::integral_constant<int, 0>{});
        else         launch_v64(std::false_type{}, std::false_type{}, std::false_type{},
                                std::integral_constant<int, 256>{}, std::integral_constant<int, 0>{});
      }
    } else if (chain) {
      if (g.anchor)
        hipLaunchKernelGGL((r4d_gdp_replay_kernel<r4dchain>), grid, dim3(UTHR), 0, (hipStream_t)s, g);
      hipLaunchKernelGGL((r4d_gdp_update_kernel<r4dchain>), grid, dim3(UTHR), 0, (hipStream_t)s, g);
    } else {
      if (g.anchor)
        hipLaunchKernelGGL((r4d_gdp_replay_kernel<R4dUnchained>), grid, dim3(UTHR), 0, (hipStream_t)s, g);
      hipLaunchKernelGGL((r4d_gdp_update_kernel<R4dUnchained>), grid, dim3(UTHR), 0, (hipStream_t)s, g);
    }
  }
  return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

}  // namespace

extern "C" int r4d_rad_gdp_update(const RadArgs* a, RadStream s) { return gdp_launch(a, s, false); }
extern "C" int r4d_rad_gdp_chunk(const RadArgs* a, RadStream s) { return gdp_launch(a, s, true); }
/* Scratch for the split form at the band's M; 0 (no scratch, the fused kernel) when the shape is
 * not one the row serves. */
extern "C" int64_t r4d_rad_gdp_chunk_scratch(const RadArgs* a) {
  const long long M = r4d_geti_or(a, "M", 0), H = r4d_geti_or(a, "heads", 0),
                  n = r4d_geti_or(a, "householder", 0);
  if (M < 1 || H < 1 || n < 2 || n > GMAXN) return 0;
  return (int64_t)gdp_scr_layout(H, M, n).total;
}
