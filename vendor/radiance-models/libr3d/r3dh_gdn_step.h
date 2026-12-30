/* r3dh_gdn_step.h -- shared state-cache load/store and scalar GDN step helpers local to libr3d/.
 *
 * Shared between r3dh_gdn_recurrent_update.hip and r3d_gdn_tree_fold.hip.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <type_traits>
#include "r3dh_common.h"
#include "r3dh_gdn_wmma.h"
#include "r3dh_fp8_wmma.h"
#include "r3dh_gdn_conv_tap.h"
#include "r3dh_q8.h"

#define RU_K   128
#define RU_V   128
#define RU_HK  (RU_K / 2)
#define RU_THR (RU_V * 2)
#define WGTARGET 64
#define RU_FSTR (4 * RU_K + RU_V + 8)
#define RU_TMAX 16

typedef float    ru_f4 __attribute__((ext_vector_type(4)));
typedef _Float16 ru_h8 __attribute__((ext_vector_type(8)));

template <int SDT> struct ru_state { using T = float; };
template <> struct ru_state<1>     { using T = _Float16; };

template <int NT, int SDT>
__device__ __forceinline__ void ru_load8(float* d, const typename ru_state<SDT>::T* p)
{
    if constexpr (SDT) {
        const ru_h8 t = NT ? __builtin_nontemporal_load((const ru_h8*)p) : *(const ru_h8*)p;
#pragma unroll
        for (int e = 0; e < 8; ++e) d[e] = (float)t[e];
    } else {
        const ru_f4* q = (const ru_f4*)p;
        *(ru_f4*)d       = NT ? __builtin_nontemporal_load(q)     : *q;
        *(ru_f4*)(d + 4) = NT ? __builtin_nontemporal_load(q + 1) : *(q + 1);
    }
}

template <int NT, int SDT>
__device__ __forceinline__ void ru_store8(typename ru_state<SDT>::T* p, const float* d)
{
    if constexpr (SDT) {
        ru_h8 t;
#pragma unroll
        for (int e = 0; e < 8; ++e) t[e] = (_Float16)d[e];
        if (NT) __builtin_nontemporal_store(t, (ru_h8*)p);
        else    *(ru_h8*)p = t;
    } else {
        ru_f4* q = (ru_f4*)p;
        if (NT) {
            __builtin_nontemporal_store(*(const ru_f4*)d,       q);
            __builtin_nontemporal_store(*(const ru_f4*)(d + 4), q + 1);
        } else {
            *q       = *(const ru_f4*)d;
            *(q + 1) = *(const ru_f4*)(d + 4);
        }
    }
}

__device__ __forceinline__ float ru_softplus(float x, float thr)
{
    if (x > thr) return x;
    return (x > 0.0f) ? (x + __logf(1.0f + __expf(-x))) : __logf(1.0f + __expf(x));
}

template <int ABF16>
__device__ __forceinline__ float ru_ab(const void* p, size_t i)
{
    return ABF16 ? bf16_to_f32(((const unsigned short*)p)[i]) : ((const float*)p)[i];
}

__device__ __forceinline__ float ru_act(float z, int kind)
{
    const float s = 1.0f / (1.0f + __expf(-z));
    return kind ? s : z * s;
}

template <int SDT>
__device__ __forceinline__ void ru_store_gb(typename ru_state<SDT>::T* p, float g, float bt) {
  if constexpr (SDT) {
    typedef float    v2fx __attribute__((ext_vector_type(2)));
    typedef _Float16 v2hx __attribute__((ext_vector_type(2)));
    union { v2hx h; uint32_t u; } q;
    q.h = __builtin_convertvector(v2fx{ g, bt }, v2hx);
    *(uint32_t*)p = q.u;
  } else {
    ((float*)p)[0] = g;
    ((float*)p)[1] = bt;
  }
}

// A workgroup barrier that completes this wave's loads and LDS operations but leaves its global
// stores in flight. __syncthreads' release fence also waits for every store (gfx11 counts stores
// apart, in vscnt), and behind the anchor publish that is the whole 64 KB state write: at one
// sequence the store drain then ran before the token loop instead of under it. From the publish
// on, the workgroup reads no global memory it writes; its barriers order LDS, and the
// read-before-write of the factor block (and of the conv history, before the arrival) needs only
// the reads complete, which vmcnt(0) gives.
__device__ __forceinline__ void ru_sync() {
  asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
}


template <bool TREE>
__device__ __forceinline__ void ru_barrier() {
  if constexpr (TREE) __syncthreads();
  else ru_sync();
}

// libr3d's r3dh_gdn_conv_tap.h predates libr4d's f32 conv weights and has no cp_taps/cp_tap;
// define the same four-wide load and widening here (ru_ prefix: this unit's own names).
template <typename WT> struct ru_cp_vec4;
template <> struct ru_cp_vec4<unsigned short> { using T = ushort4; };
template <> struct ru_cp_vec4<float>          { using T = float4; };
template <typename WT> using ru_cp_taps = typename ru_cp_vec4<WT>::T;
static_assert(R3DH_GDN_CONV_W == 4, "ru_cp_taps holds a channel's taps in one four-wide vector");
__device__ __forceinline__ float ru_cp_tap(unsigned short w) { return bf2f(w); }
__device__ __forceinline__ float ru_cp_tap(float w) { return w; }

// gfx1102: a DPP exchange in a loop body miscompiles (r3dh_gated_quant.hip), and the tree body's
// token and replay loops are loop bodies, so the wave exchanges here go through __shfl_xor. Same
// partners and same add order as r3dh_xor_lane / r3dh_fwht_wave / r3dh_wave_max, so the bits are
// the same (r3dh_common.h: the shuffle and the DPP read the same lanes).
__device__ __forceinline__ float ru_shfl_xor(float v, int mask) {
  return __shfl_xor(v, mask, 32);
}
template <int VPL, int MASK>
__device__ __forceinline__ void ru_fwht_xstage(float* v, int lane) {
  const unsigned int sm = (lane & MASK) ? 0x80000000u : 0u;
#pragma unroll
  for (int j = 0; j < VPL; ++j) {
    const float o = ru_shfl_xor(v[j], MASK);
    v[j] = __int_as_float(__float_as_int(v[j]) ^ sm) + o;
  }
}
// In-register FWHT of a HAD-wide block, VPL = HAD/32 values a lane, lane-major (r3dh_fwht_wave's
// mapping); unnormalised, the caller folds 1/sqrt(HAD) in as it already does.
template <int HAD>
__device__ __forceinline__ void ru_fwht_wave(float* v, int lane) {
  constexpr int VPL = HAD / 32;
#pragma unroll
  for (int h = 1; h < VPL; h <<= 1) {
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
      if ((j & h) == 0) {
        const float a = v[j], b = v[j + h];
        v[j] = a + b;
        v[j + h] = a - b;
      }
    }
  }
  ru_fwht_xstage<VPL, 1>(v, lane);
  ru_fwht_xstage<VPL, 2>(v, lane);
  ru_fwht_xstage<VPL, 4>(v, lane);
  ru_fwht_xstage<VPL, 8>(v, lane);
  ru_fwht_xstage<VPL, 16>(v, lane);
}
__device__ __forceinline__ float ru_wave_max(float v) {
  v = fmaxf(v, ru_shfl_xor(v, 16));
  v = fmaxf(v, ru_shfl_xor(v, 8));
  v = fmaxf(v, ru_shfl_xor(v, 4));
  v = fmaxf(v, ru_shfl_xor(v, 2));
  v = fmaxf(v, ru_shfl_xor(v, 1));
  return v;
}

// RU_ANC_DUP=0 drops the two neighbouring-page copies of the replay factors (and, without the
// marker, of the anchor). Incorrect without RU_ANC_MARK (a moved page index reads an unwritten
// slot). With the marker it writes the factor block once; `-DRU_ANC_MARK=1 -DRU_ANC_DUP=0` is the
// leanest build, since the factor block (RU_TMAX * RU_FSTR) outweighs the state (RU_V * RU_K).
#ifndef RU_ANC_DUP
#define RU_ANC_DUP 1
#endif

// Shift marker: instead of writing the anchor three times (one per possible page shift), each of
// the three factor-block copies records the column it was written to. The reader finds `m` at its
// fixed factor column, so the page index moved by `m - 1`, and reads the anchor at the matching
// column; the anchor is written once (6.3 MB a layer instead of 18.9 at eight sequences, roughly a
// fifth of the layer's time).
//
// The marker lies past all factor data (RU_TMAX tokens of RU_FSTR) within one head's slice, so no
// workgroup reads a marker another is writing. Stored values are 1, 2, 3 (one-based; see the read),
// exact in fp16 and fp32.
//
// Invariant: the anchor is written at column 2 and read at 3 - m, never column 0. vLLM's
// precopy_mamba_align_fused_kernel copies state[bt[src_col + num_accepted - 1]] into this window's
// column 0 before the forward on a page crossing, so a read of column 0 (anchor at 1, read at
// 2 - m, shift +1) would see migrated data and degenerate intermittently.
#ifndef RU_ANC_MARK
#define RU_ANC_MARK 1
#endif
#define RU_MARK_OFF (RU_TMAX * RU_FSTR)

// RU_ANC_FRD=1 (diagnostic): use the displaced factor read (column 5 - m) while still writing all
// three factor copies, isolating the marker's read-column logic from the write side.
#ifndef RU_ANC_FRD
#define RU_ANC_FRD 0
#endif

// Decode convolution folded in (CV). This kernel is gdn_conv_update's only decode reader, so the
// fold saves a launch and a dependent-dispatch gap. Each workgroup computes the convolution its
// token loop reads (its key head's 128 q and 128 k channels and its value head's 128 v channels)
// from the projection rows into LDS; q, k and v never reach memory. The arithmetic is
// gdn_conv_update's (same taps, order, cp_silu and bf16 rounding), so results are byte-identical.
//
// The conv state is rewritten in place, and a key head's channels are read by all H / Hg value-head
// workgroups of its group, so none may rewrite them until all have read the history. Each
// workgroup arrives on a counter after reading; the last arriver rewrites the key head's q and k
// channels and resets the counter (no waiting). A value head's v channels have one reader and are
// rewritten by it. Two launches sharing a counter block must not overlap; blocks are keyed on
// (stream, output), as split_ctr in r3d_gemm_i8a8.hip.
//
// CV is also the weight's type: 1 bf16, 2 f32, read as gdn_conv_update reads it.
struct RuConv {
  const unsigned short* x; long xpitch;   // the projection's [q | k | v] columns, row pitch
  const void* w;                          // [conv_dim, R3DH_GDN_CONV_W], bf16 or f32 (CV)
  const unsigned short* b;                // [conv_dim] or null
  unsigned short* cs;                     // the conv state cache
  long cs_seq, cs_dim, cs_tok;
  const int* cidx; long ci_stride;        // conv state slot per sequence; negative is padding
  unsigned int* ctr;                      // one arrival counter per (sequence, key head)
  // A tree step's parents (TREE; RadBatch::spec_parent, one int32 a row), with or without the
  // convolution; null for a chain.
  const int* par;
};
// NORM 4's arrival counters, one per (sequence, pair of value heads), are the same block's from
// here on: the key heads' take the entries below it.
constexpr unsigned kRuPairCtr = 2048;
// Max tokens per sequence for the folded convolution (preloaded into registers, static indices).
// A tree instance (TREE) holds RU_TMAX, a 15-node tree and its anchor row.
#define RU_CVT 8

// TREE: a tree verify (rad_drafter_tree; the `_tree` ops, docs/OPS.md). Row t of a sequence
// continues from row par[t] rather than from row t - 1: -1 is the committed state, which a
// sequence's first row always continues, and -2, an ordinary causal row, the row before.
//
// The workgroup holds one state and a tree needs one a branch, so the state in registers stays
// the anchor S0 for the whole step and each row is computed from it in low-rank form. A row's
// update is S <- e^g S + u k^T with u = beta (v - e^g S_parent k), so along a root path a_1..a_d
//
//     S_X w = e^{G_X} (S0 w) + sum_j e^{G_X - G_{a_j}} u_{a_j} (k_{a_j} . w)       G = the path's sum of g
//
// and both things a row needs of its parent's state, S_P k (for u) and S_P q (for the output), are
// two dots against S0 in registers plus a few scalars a path row: each ancestor's u (one float a v
// row, in LDS) and the k.k and k.q products of the block's rows (one Gram pass, a pair a thread).
// No row waits on another's state traffic, no branch point is rebuilt, and the cost a row is two
// 64-wide dots where the chain's update is four. The outputs equal the chain's up to rounding
// (the sums associate differently), not to the byte. Anchor form only: the committed state moves
// by the next step's replay of the records, exactly as after a chain, and the records are the
// chain's (the same normalised k, v, g and beta, by row). NORM 4's paired-head codes are the
// chain's epilogue as it stands: it reads the stored `o` after every row is written.
//
// A row's convolution taps are its ancestors' inputs, then the committed history. Records, conv
// window entries and outputs stay indexed by row; the core moves the accepted path's to the front
// afterwards (ADV_COMPACT), so the next step's `num_accepted` reads a prefix as after a chain.
__device__ __forceinline__ int ru_tree_parent(const int* par, int bos, int t) {
  if (t <= 0) return -1;
  const int p = par ? par[bos + t] : -2;
  return (p < -1 || p >= t) ? t - 1 : p;
}

// A channel's conv state rewritten as gdn_conv_update does: shifted by one, the old history's
// tail then this step's tokens. The launcher requires the window split to be R3DH_GDN_CONV_W - 2,
// so these are the same stores.
template <int CVT>
__device__ __forceinline__ void ru_conv_rewrite(unsigned short* sp, const unsigned short* hist,
                                                const unsigned short* xs, int T, long cs_tok) {
  constexpr int NH = R3DH_GDN_CONV_W - 2;
#pragma unroll
  for (int i = 0; i < NH; ++i) sp[(size_t)i * cs_tok] = hist[i + 1];
#pragma unroll
  for (int t = 0; t < CVT; ++t)
    if (t < T) sp[(size_t)(t + NH) * cs_tok] = xs[t];
}

#define RU_PARAMS                                                                              \
  const unsigned short* __restrict__ q, const unsigned short* __restrict__ k, const           \
  unsigned short* __restrict__ v, const void* __restrict__ av, const void* __restrict__       \
  bv, long ab_stride, const float* __restrict__ A_log, const float* __restrict__ dt_bias,     \
  typename ru_state<SDT>::T* __restrict__ state, long st_slot, long st_head, unsigned         \
  short* __restrict__ o, unsigned char* __restrict__ oq, float* __restrict__ os, long         \
  oq_pitch, long os_ld, const int* __restrict__ cu, const int* __restrict__ sidx, long        \
  sidx_stride, int sidx_width, const int* __restrict__ naccept,                               \
  const unsigned short* __restrict__ zg, long zg_pitch, const float* __restrict__ nw,         \
  float neps, int nact, int H, int Hg, float scale, float sp_thr, const RuConv cv
template <int ABF16, int NORM, int VS, int NT, int ANC, int STG = 0, int SDT = 0,
          int CV = 0, bool TREE = false>
__device__ __forceinline__ void ru_update_body(RU_PARAMS)
{
  using ST = typename ru_state<SDT>::T;
  constexpr int NR = RU_V / VS;         // v rows this workgroup owns
  constexpr int THR = NR * 2;
  static_assert(!(NORM && VS > 1), "the fused row norm needs the whole 128-wide row");
  static_assert(NORM != 4 || CV, "the pair's arrival counter is the folded convolution's block");
  __shared__ float wsum[THR / 32];
  // NORM 3: a block of tokens' bf16 output rows, for the rotation (one token a wave afterwards)
  constexpr int RB = THR / 32;
  __shared__ __attribute__((aligned(8))) unsigned short srot[NORM == 3 ? RB * RU_V : 1];
  __shared__ float spart[STG ? RU_TMAX * 4 : 1];   // per (token, half): sum q^2, sum k^2
  __shared__ float sscl [STG ? RU_TMAX * 2 : 1];   // per token: the two closed scales
  const int n = blockIdx.x, hv = blockIdx.y;
  constexpr int CVT = TREE ? RU_TMAX : RU_CVT;
  static_assert(!TREE || (ANC && NORM && VS == 1 && STG == 0),
                "a tree rebuilds from the anchor's records, one workgroup a head");
  const int bos = cu[n], rawT = cu[n + 1] - bos;
  const int T = CV ? min(rawT, CVT) : ((TREE || STG || ANC) ? min(rawT, RU_TMAX) : rawT);
  // With ANC, T == 0 is valid: it folds the previous step's accepted prefix into the anchor before
  // something else reads the state cache. Without ANC there is nothing to do.
  const bool empty = (T <= 0);
  if (empty && !ANC) return;

  const int tid = threadIdx.x;
  const int row = (tid >> 1) + (VS > 1 ? blockIdx.z * NR : 0), half = tid & 1, k0 = half * RU_HK;
  const int hk = hv / (H / Hg);
  /* Read early so their latency overlaps the prologue's loads. */
  const float a_log_h = A_log[hv], dtb = dt_bias[hv];

  // ---- CV: issue the convolution's inputs first so they are in flight during the anchor replay.
  // Thread tid owns one q|k channel of the key head (q below RU_K, k above) and, below RU_V, one v
  // channel of the value head.
  static_assert(!CV || (NORM && VS == 1 && STG == 0), "the folded convolution is the decode shape");
  static_assert(RU_K == RU_V, "one LDS row pitch serves the q, k and v taps");
  constexpr int CW = R3DH_GDN_CONV_W, CS = R3DH_GDN_CONV_W - 1;
  __shared__ unsigned short cvq[CV ? CVT * RU_K : 1], cvk[CV ? CVT * RU_K : 1];
  __shared__ unsigned short cvv[CV ? CVT * RU_V : 1];
  __shared__ int cvlast;
  /* The key head's history for the final rewrite (two newest history entries and this step's
   * inputs, one channel per thread), parked in LDS: in registers across the token loop they spill. */
  __shared__ unsigned short cvh[CV ? (CS - 1 + CVT) * THR : 1];
  /* The token loop's per-token global reads (a, b and the output gate row) are also staged: at
   * decode there is too little occupancy to hide a global load per token. They are issued here,
   * parked in LDS at the convolution's barrier and read from there: `ca_b` is one token's a
   * (tid < T) or b (T <= tid < 2T), `czg` this thread's strided share of the gate rows. */
  constexpr int ZPT = (CVT * RU_V + THR - 1) / THR;  // gate values a thread stages
  __shared__ float sab[CV ? 2 * CVT : 1];
  __shared__ unsigned short szg[CV ? CVT * RU_V : 1];
  float ca_b = 0.0f;
  unsigned short czg[ZPT];
  const int G = H / Hg;                                 // workgroups that read one key head
  float cwa[CW], cwb[CW], cba = 0.0f, cbb = 0.0f;
  unsigned short cha[CS], chb[CS], cxa[CVT], cxb[CVT];
  // TREE: each row's parent, staged by one lane ahead of the anchor's barrier (every return
  // before it is uniform across the workgroup); then what the low-rank form reads, staged by the
  // passes ahead of the rows: each row's scales, g, e^g, beta and its parent's path decay, and for
  // a row X and each ancestor a the coefficients of u_a in S_parent k_X and S_parent q_X (the
  // diagonal of the second holds the row's own k.q). Then each row's u a v row, written by the
  // row's own lane pair: a wave's reads of what it wrote itself are in order, so the rows run with
  // no barrier between them.
  static_assert(!TREE || CV, "a tree's Gram pass reads the convolution's rows in LDS");
  __shared__ int spar[TREE ? RU_TMAX : 1];
  __shared__ float sgkk[TREE ? RU_TMAX * RU_TMAX : 1], sgkq[TREE ? RU_TMAX * RU_TMAX : 1];
  __shared__ float sks[TREE ? RU_TMAX : 1], sqs[TREE ? RU_TMAX : 1], sg[TREE ? RU_TMAX : 1];
  __shared__ float sbt[TREE ? RU_TMAX : 1], seg[TREE ? RU_TMAX : 1], scp[TREE ? RU_TMAX : 1];
  __shared__ float su[TREE ? RU_TMAX * RU_V : 1];
  // ...and what the epilogue's passes read: a row's output a v row, and a wave's partial of each
  // row's sum of squares and of its amax.
  __shared__ float son[TREE ? RU_TMAX * RU_V : 1];
  __shared__ float swq[TREE ? RU_TMAX * (THR / 32) : 1], swm[TREE ? RU_TMAX * (THR / 32) : 1];
  if constexpr (TREE) {
    if (tid == 0 && !empty) {
#pragma unroll
      for (int t = 0; t < RU_TMAX; ++t)
        if (t < T) spar[t] = ru_tree_parent(cv.par, bos, t);
    }
  }
  unsigned short* spa = nullptr;
  unsigned short* spb = nullptr;
  unsigned int arrived = 0;
  if constexpr (CV) {
    if (!empty) {
      const int cslot = cv.cidx[(size_t)n * cv.ci_stride];
      // A negative slot is padding: every workgroup of the sequence leaves here, so none arrives
      // on the counter.
      if (cslot < 0) return;
      const int off = (naccept && naccept[n] > 0) ? naccept[n] - 1 : 0;
      const int ca = tid < RU_K ? hk * RU_K + tid : (Hg + hk) * RU_K + (tid - RU_K);
      const int cb = (2 * Hg + hv) * RU_V + tid;
      using CWT = std::conditional_t<CV == 2, float, unsigned short>;
      const CWT* const cw = (const CWT*)cv.w;
      const unsigned short* xr = cv.x + (size_t)bos * cv.xpitch;
#pragma unroll
      for (int t = 0; t < CVT; ++t)
        if (t < T) cxa[t] = xr[(size_t)t * cv.xpitch + ca];
      {
        const ru_cp_taps<CWT> w4 = *(const ru_cp_taps<CWT>*)(cw + (size_t)ca * CW);
        cwa[0] = ru_cp_tap(w4.x); cwa[1] = ru_cp_tap(w4.y); cwa[2] = ru_cp_tap(w4.z); cwa[3] = ru_cp_tap(w4.w);
        if (cv.b) cba = bf2f(cv.b[ca]);
      }
      spa = cv.cs + (size_t)cslot * cv.cs_seq + (size_t)ca * cv.cs_dim;
#pragma unroll
      for (int i = 0; i < CS; ++i) cha[i] = spa[(size_t)(off + i) * cv.cs_tok];
      if (tid < RU_V) {
#pragma unroll
        for (int t = 0; t < CVT; ++t)
          if (t < T) cxb[t] = xr[(size_t)t * cv.xpitch + cb];
        const ru_cp_taps<CWT> w4 = *(const ru_cp_taps<CWT>*)(cw + (size_t)cb * CW);
        cwb[0] = ru_cp_tap(w4.x); cwb[1] = ru_cp_tap(w4.y); cwb[2] = ru_cp_tap(w4.z); cwb[3] = ru_cp_tap(w4.w);
        if (cv.b) cbb = bf2f(cv.b[cb]);
        spb = cv.cs + (size_t)cslot * cv.cs_seq + (size_t)cb * cv.cs_dim;
#pragma unroll
        for (int i = 0; i < CS; ++i) chb[i] = spb[(size_t)(off + i) * cv.cs_tok];
      }
      if (tid < 2 * T)
        ca_b = tid < T ? ru_ab<ABF16>(av, (size_t)(bos + tid) * ab_stride + hv)
                       : ru_ab<ABF16>(bv, (size_t)(bos + tid - T) * ab_stride + hv);
#pragma unroll
      for (int i = 0; i < ZPT; ++i) {
        const int zi = tid + i * THR;
        if (zi < T * RU_V)
          czg[i] = zg[(size_t)(bos + zi / RU_V) * zg_pitch + (size_t)hv * RU_V + (zi % RU_V)];
      }
    }
  }

  // Without ANC the initial state is the one the last accepted token wrote; with ANC there is one
  // state per sequence and the accepted prefix is replayed onto it below.
  const int nacc = naccept ? naccept[n] : 1;
  // Paged anchor. vLLM addresses mamba state by page, re-derived each step as
  // (seq_lens - 1) / block_size, so the column holding a sequence's state can move. seq_lens
  // includes this step's query (the draft depth, which varies), so
  //     start' - start = ((ctx + acc + q') - 1)/bs - ((ctx + q) - 1)/bs
  // is +1 when the committed context crosses a page, usually 0, and -1 when a step drafts fewer
  // tokens than the previous one.
  //
  // With the shift in {-1, 0, +1}, a fixed read column works only if all three pages it can land
  // on were written. So the anchor is written to columns 0, 1, 2 and read from column 1, and the
  // replay factors are written to columns 3, 4, 5 and read from column 4:
  //     shift -1 -> next column 1 is this column 0     (and next column 4 is this column 3)
  //     shift  0 -> next column 1 is this column 1     (and next column 4 is this column 4)
  //     shift +1 -> next column 1 is this column 2     (and next column 4 is this column 5)
  // The six columns are distinct writable slots: vLLM's per-candidate path writes to the same
  // indices, and indices_stride is num_spec + 1 = 8 whatever the draft depth.
  //
  // vLLM also migrates state itself: precopy_mamba_align_fused_kernel copies
  // state[bt[src_col + num_accepted - 1]] into state[bt[dst_col]] on a page crossing, assuming the
  // per-candidate layout. The anchor and factor read columns resolve to pages it never writes.
  // Any change to these columns must be re-derived against that kernel too.
  //
  // Nothing else may write this cache: advancing one copy alone leaves the others stale. Every step
  // shape, including non-speculative decode (`kind == "decode1"` in radiance_gdn.py), goes through
  // the fused path, and any other step first folds the accepted prefix into a single state.
  const int sa0 = ANC ? sidx[(size_t)n * sidx_stride + 0] : 0;   // anchor, page before
  const int sa1 = ANC ? sidx[(size_t)n * sidx_stride + 1] : 0;   // anchor, written here
  const int sa2 = ANC ? sidx[(size_t)n * sidx_stride + 2] : 0;   // anchor, page after
  const int sf0 = ANC ? sidx[(size_t)n * sidx_stride + 3] : 0;   // factors, marker 0
  const int sf  = ANC ? sidx[(size_t)n * sidx_stride + 4] : 0;   // factors, marker 1, read here
  const int sf2 = ANC ? sidx[(size_t)n * sidx_stride + 5] : 0;   // factors, marker 2
  // A negative slot is padding; 0 is a real slot (as for the per-candidate read below).
  if (ANC && (sa0 < 0 || sa1 < 0 || sa2 < 0 || sf0 < 0 || sf < 0 || sf2 < 0)) return;
  ST* const fb  = ANC ? (state + (size_t)sf  * st_slot + (size_t)hv * st_head) : nullptr;
  ST* const fb0 = ANC ? (state + (size_t)sf0 * st_slot + (size_t)hv * st_head) : nullptr;
  ST* const fb2 = ANC ? (state + (size_t)sf2 * st_slot + (size_t)hv * st_head) : nullptr;
  // Anchor column: without markers, column 1 (all three copies written); with them, 3 - m, never 0
  // (column 0 is the migration's target, derived from the committed context; see RU_ANC_MARK).
  // A caller whose state does not page (this engine's linear pool: one slot per sequence for its
  // life) names the same slot in every column; then duplicates are skipped, saving two thirds of
  // the factor traffic.
  const bool dup_a = ANC && RU_ANC_DUP && (sa0 != sa2 || sa1 != sa2);
  const bool dup_f = ANC && RU_ANC_DUP && (sf0 != sf || sf2 != sf);
  int acol = RU_ANC_MARK ? 2 : 1;
  int mrk = 1;
  if (ANC && RU_ANC_MARK) {
    // The marker is one-based so a zeroed (freshly allocated) factor block reads as absent and
    // falls back to the default anchor column. Zero-based, it would steer the first read after a
    // prefill to column 3, a factor column of zeros, discarding the prefill's state.
    const int m = (int)((float)fb[RU_MARK_OFF] + 0.5f) - 1;
    mrk = (m >= 0 && m <= 2) ? m : 1;
    acol = 3 - mrk;
  }
  // With RU_ANC_DUP=0 (or RU_ANC_FRD) the factors are read at 5 - m (3, 4 or 5) and written only
  // at column 4. The marker itself stays at fixed column 4 and is stamped into all three copies.
  const ST* const fr = (ANC && RU_ANC_MARK && (RU_ANC_FRD || !RU_ANC_DUP))
      ? (const ST*)(state + (size_t)(mrk == 0 ? sf2 : (mrk == 1 ? sf : sf0)) * st_slot
                    + (size_t)hv * st_head)
      : (const ST*)fb;
  const int rcol = nacc > 0 ? nacc - 1 : 0;
  const int si = sidx[(size_t)n * sidx_stride +
                      (ANC ? acol : (rcol < sidx_width ? rcol : sidx_width - 1))];
  // A negative slot is padding; 0 is a real slot.
  if (si < 0) return;
  /* Fixed 32-row group (see RU_FSTR), uniform per wave for any VS (a wave is 16 consecutive rows
   * from a multiple of 16). readfirstlane makes the factor addresses scalar instead of 64-bit
   * VGPR offsets live across the token loop. */
  const int grp = __builtin_amdgcn_readfirstlane(row >> 5);

  float h[RU_HK];
  {
    const ST* p = state + (size_t)si * st_slot + (size_t)hv * st_head
                + (size_t)row * RU_K + k0;
#pragma unroll
    for (int j = 0; j < RU_HK; j += 8) ru_load8<NT, SDT>(&h[j], p + j);
  }

  if (ANC) {
    const int nrep = min(nacc, RU_TMAX);
    for (int t = 0; t < nrep; ++t) {
      const ST* f = fr + (size_t)t * RU_FSTR;
      float kk[RU_HK];
#pragma unroll
      for (int j = 0; j < RU_HK; j += 8) ru_load8<0, SDT>(&kk[j], f + grp * RU_K + k0 + j);
      const float vv = (float)f[4 * RU_K + row];
      const float eg = __expf((float)f[4 * RU_K + RU_V + 2 * grp]);
      const float bt = (float)f[4 * RU_K + RU_V + 2 * grp + 1];
      float dot = 0.0f;
#pragma unroll
      for (int j = 0; j < RU_HK; ++j) { h[j] *= eg; dot += h[j] * kk[j]; }
      dot += ru_shfl_xor(dot, 1);          // one lane exchange
      const float u = (vv - dot) * bt;
#pragma unroll
      for (int j = 0; j < RU_HK; ++j) h[j] += u * kk[j];
    }
    // Publish the advanced anchor, then barrier: every replay read above must complete before the
    // token loop overwrites the factor block with this step's factors.
    const size_t rowoff = (size_t)hv * st_head + (size_t)row * RU_K + k0;
    ST* p  = state + (size_t)(RU_ANC_MARK ? sa2 : sa1) * st_slot + rowoff;
    ST* p0 = state + (size_t)sa0 * st_slot + rowoff;
    ST* p2 = state + (size_t)sa2 * st_slot + rowoff;
#pragma unroll
    for (int j = 0; j < RU_HK; j += 8) ru_store8<NT, SDT>(p + j, &h[j]);
    if (dup_a && !RU_ANC_MARK) {
#pragma unroll
      for (int j = 0; j < RU_HK; j += 8) ru_store8<NT, SDT>(p0 + j, &h[j]);
#pragma unroll
      for (int j = 0; j < RU_HK; j += 8) ru_store8<NT, SDT>(p2 + j, &h[j]);
    }
    ru_barrier<TREE>();
    // Stamp after the barrier: every thread read fb's marker at the top, and stamping earlier
    // could steer a late wave to a different column from the rest of the workgroup.
    if (RU_ANC_MARK && tid == 0) {                      // the three copies say where they are
      fb0[RU_MARK_OFF] = (ST)1.0f;
      fb[RU_MARK_OFF]  = (ST)2.0f;
      fb2[RU_MARK_OFF] = (ST)3.0f;
    }
  }
  if (empty) return;

  if constexpr (CV) {
    // gdn_conv_update's token body, one channel per thread, into LDS instead of q, k and v.
    auto conv = [&](const float* wt, float bs, const unsigned short* hist,
                    const unsigned short* xs, unsigned short* dst) {
      float win[CW];
#pragma unroll
      for (int i = 0; i < CS; ++i) win[i] = bf2f(hist[i]);
      if constexpr (TREE) {
        // A row's taps: its ancestors' inputs, newest first, then the committed history from its
        // newest entry back. The row indices are selected, not indexed, so `xs` stays in
        // registers; the sums are the chain's, tap for tap.
        float hw[CS];
#pragma unroll
        for (int i = 0; i < CS; ++i) hw[i] = win[i];
#pragma unroll
        for (int t = 0; t < CVT; ++t) {
          if (t < T) {
            win[CW - 1] = bf2f(xs[t]);
            int anc = spar[t], used = 0;
#pragma unroll
            for (int i = 1; i <= CS; ++i) {
              unsigned short raw = 0;
#pragma unroll
              for (int j = 0; j < t; ++j) raw = (anc == j) ? xs[j] : raw;
              float hv_ = hw[CS - 1];
#pragma unroll
              for (int j = 1; j < CS; ++j) hv_ = (used == j) ? hw[CS - 1 - j] : hv_;
              win[CW - 1 - i] = anc >= 0 ? bf2f(raw) : hv_;
              if (anc >= 0) anc = spar[anc]; else ++used;
            }
            float acc = bs;
#pragma unroll
            for (int i = 0; i < CW; ++i) acc += wt[i] * win[i];
            dst[t * RU_K] = f2bf(cp_silu(acc));
          }
        }
        return;
      }
#pragma unroll
      for (int t = 0; t < RU_CVT; ++t) {
        if (t < T) {
          win[CW - 1] = bf2f(xs[t]);
          float acc = bs;
#pragma unroll
          for (int i = 0; i < CW; ++i) acc += wt[i] * win[i];
          dst[t * RU_K] = f2bf(cp_silu(acc));
#pragma unroll
          for (int i = 0; i < CW - 1; ++i) win[i] = win[i + 1];
        }
      }
    };
    conv(cwa, cba, cha, cxa, (tid < RU_K ? cvq : cvk) + (tid & (RU_K - 1)));
#pragma unroll
    for (int i = 1; i < CS; ++i) cvh[(i - 1) * THR + tid] = cha[i];
#pragma unroll
    for (int t = 0; t < CVT; ++t)
      if (t < T) cvh[(CS - 1 + t) * THR + tid] = cxa[t];
    if (tid < RU_V) {
      conv(cwb, cbb, chb, cxb, cvv + tid);
      ru_conv_rewrite<CVT>(spb, chb, cxb, T, cv.cs_tok);
    }
    if (tid < 2 * T) sab[tid] = ca_b;
#pragma unroll
    for (int i = 0; i < ZPT; ++i) {
      const int zi = tid + i * THR;
      if (zi < T * RU_V) szg[zi] = czg[i];
    }
    // All history is consumed (taps are in LDS), so after the barrier this workgroup no longer
    // reads the key head's conv state and may arrive on the counter.
    ru_barrier<TREE>();
    if (G > 1 && tid == 0)
      arrived = __hip_atomic_fetch_add(cv.ctr + (size_t)n * Hg + hk, 1u, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_AGENT);
  }

  const float alog = __expf(a_log_h);

  if (STG) {
    // One lane per (token, half) computes the same sums each v row computes on the STG=0 path.
    if (tid < 2 * T) {
      const int ut = tid >> 1, uk0 = (tid & 1) * RU_HK;
      const unsigned short* qp = q + ((size_t)(bos + ut) * Hg + hk) * RU_K + uk0;
      const unsigned short* kp = k + ((size_t)(bos + ut) * Hg + hk) * RU_K + uk0;
      float ssq = 0.0f, ssk = 0.0f;
#pragma unroll
      for (int j = 0; j < RU_HK; j += 8) {
        const uint4 wq = *(const uint4*)(qp + j), wk = *(const uint4*)(kp + j);
        const unsigned short* aq = (const unsigned short*)&wq;
        const unsigned short* ak = (const unsigned short*)&wk;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float fq = bf2f(aq[e]), fk = bf2f(ak[e]);
          ssq += fq * fq; ssk += fk * fk;
        }
      }
      spart[tid * 2] = ssq;
      spart[tid * 2 + 1] = ssk;
    }
    ru_barrier<TREE>();
    if (tid < T) {
      // Same order as the STG=0 exchange: own half plus the other half.
      const float ssq = spart[tid * 4]     + spart[tid * 4 + 2];
      const float ssk = spart[tid * 4 + 1] + spart[tid * 4 + 3];
      sscl[tid * 2]     = __frsqrt_rn(ssq + 1e-6f) * scale;
      sscl[tid * 2 + 1] = __frsqrt_rn(ssk + 1e-6f);
    }
    ru_barrier<TREE>();
  }

  if constexpr (TREE) {
    // The Gram pass: thread (i, j), i <= j < T, the raw k_i.k_j and k_i.q_j of the convolution's
    // rows (an ancestor's row is below its descendant's); thread (t, t) also row t's l2 scales,
    // the chain's sums in the chain's order (a half, then the other), so the record's k is the
    // chain's; thread t row t's g and beta.
    const int gi = tid >> 4, gj = tid & 15;
    const bool gpair = tid < RU_TMAX * RU_TMAX && gi <= gj && gj < T;
    auto dot = [&](const unsigned short* a, const unsigned short* b) {
      // Rolled: unrolled, the loads of three dots are hoisted ahead of their sums and the state
      // in registers spills.
      float hs[2];
#pragma unroll
      for (int p_ = 0; p_ < 2; ++p_) {
        float acc = 0.0f;
#pragma unroll 1
        for (int e = p_ * RU_HK; e < (p_ + 1) * RU_HK; e += 8) {
          const uint4 wa = *(const uint4*)(a + e), wb = *(const uint4*)(b + e);
          const unsigned short* pa = (const unsigned short*)&wa;
          const unsigned short* pb = (const unsigned short*)&wb;
#pragma unroll
          for (int d = 0; d < 8; ++d) acc += bf2f(pa[d]) * bf2f(pb[d]);
        }
        hs[p_] = acc;
      }
      return hs[0] + hs[1];
    };
    if (gpair) {
      const float akk = dot(cvk + gi * RU_K, cvk + gj * RU_K);
      sgkk[tid] = akk;
      sgkq[tid] = dot(cvk + gi * RU_K, cvq + gj * RU_K);
      if (gi == gj) {
        sks[gi] = __frsqrt_rn(akk + 1e-6f);
        sqs[gi] = __frsqrt_rn(dot(cvq + gj * RU_K, cvq + gj * RU_K) + 1e-6f) * scale;
      }
    }
    if (tid < T) {
      const float g = -alog * ru_softplus(sab[tid] + dtb, sp_thr);
      sg[tid] = g;
      seg[tid] = __expf(g);
      sbt[tid] = 1.0f / (1.0f + __expf(-sab[T + tid]));
    }
    ru_barrier<TREE>();
    // The coefficients: thread (a, X) walks X's root path from its parent. Reaching a, the decay
    // between them and the two normalised products; never reaching it, zero. Thread (X, X): the
    // decay of the parent's whole path, and the row's own normalised k.q.
    if (gpair) {
      float acc = 0.0f;
      bool hit = gi == gj;
      for (int b = spar[gj], n_ = 0; b >= 0 && n_ < RU_TMAX; b = spar[b], ++n_) {
        if (b == gi) { hit = true; break; }
        acc += sg[b];
      }
      if (gi == gj) {
        scp[gj] = __expf(acc);
        sgkq[tid] = sgkq[tid] * sks[gj] * sqs[gj];
      } else {
        const float c = hit ? __expf(acc) * sks[gi] : 0.0f;
        sgkk[tid] = c * sgkk[tid] * sks[gj];
        sgkq[tid] = c * sgkq[tid] * sqs[gj];
      }
    }
    ru_barrier<TREE>();

    // ---- pass 1: every row's u, its record and its output before the norm. No barrier: the
    // record stores of all rows are in flight together and are waited on once.
    const int wv = tid >> 5, ln = tid & 31;
    const float nwr = nw[row];
    for (int t = 0; t < T; ++t) {
      const unsigned short* qp = cvq + t * RU_K + k0;
      const unsigned short* kp = cvk + t * RU_K + k0;
      // S0 k and S0 q against the state in registers, raw: the scales ride on the two dots.
      float s0k = 0.0f, s0q = 0.0f;
#pragma unroll
      for (int j = 0; j < RU_HK; j += 8) {
        const uint4 wq = *(const uint4*)(qp + j), wk = *(const uint4*)(kp + j);
        const unsigned short* sq = (const unsigned short*)&wq;
        const unsigned short* sk = (const unsigned short*)&wk;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          s0k += h[j + e] * bf2f(sk[e]); s0q += h[j + e] * bf2f(sq[e]);
        }
      }
      s0k += ru_shfl_xor(s0k, 1);
      s0q += ru_shfl_xor(s0q, 1);
      const float ks = sks[t], g = sg[t], bt = sbt[t], eg = seg[t], cp = scp[t];
      // ...then the parent's root path, nearest ancestor first.
      float spk = cp * (s0k * ks), spq = cp * (s0q * sqs[t]);
      for (int a = spar[t], n_ = 0; a >= 0 && n_ < RU_TMAX; a = spar[a], ++n_) {
        const float ua = su[a * RU_V + row];
        spk += ua * sgkk[a * RU_TMAX + t];
        spq += ua * sgkq[a * RU_TMAX + t];
      }
      const float vraw = bf2f(cvv[t * RU_V + row]);
      const float u = (vraw - eg * spk) * bt;
      // S_X q = e^g (S_parent q) + u (k.q)
      const float on = eg * spq + u * sgkq[t * (RU_TMAX + 1)];
      su[t * RU_V + row] = u;
      son[t * RU_V + row] = on;

      // The row's factors for the next step's replay, as the chain writes them.
      ST* f  = fb  + (size_t)t * RU_FSTR;
      ST* f0 = fb0 + (size_t)t * RU_FSTR;
      ST* f2 = fb2 + (size_t)t * RU_FSTR;
      if ((row & 31) == 0) {
#pragma unroll
        for (int j = 0; j < RU_HK; j += 8) {
          // the group's lane pair reads its half of k again: held from the dots, it would
          // cost every thread 64 registers beside the state
          const uint4 wk = *(const uint4*)(kp + j);
          const unsigned short* sk = (const unsigned short*)&wk;
          float kn[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) kn[e] = bf2f(sk[e]) * ks;
          ru_store8<0, SDT>(f + grp * RU_K + k0 + j, kn);
          if (dup_f) {
            ru_store8<0, SDT>(f0 + grp * RU_K + k0 + j, kn);
            ru_store8<0, SDT>(f2 + grp * RU_K + k0 + j, kn);
          }
        }
        if (half == 0) {
          ru_store_gb<SDT>(f + 4 * RU_K + RU_V + 2 * grp, g, bt);
          if (dup_f) {
            ru_store_gb<SDT>(f0 + 4 * RU_K + RU_V + 2 * grp, g, bt);
            ru_store_gb<SDT>(f2 + 4 * RU_K + RU_V + 2 * grp, g, bt);
          }
        }
      }
      if (half == 0) {
        f[4 * RU_K + row] = (ST)vraw;
        if (dup_f) { f0[4 * RU_K + row] = (ST)vraw; f2[4 * RU_K + row] = (ST)vraw; }
      }

      // this wave's part of the row's sum of squares, one channel a thread pair
      float ss = (half == 0) ? on * on : 0.0f;
      ss += ru_shfl_xor(ss, 16); ss += ru_shfl_xor(ss, 8); ss += ru_shfl_xor(ss, 4);
      ss += ru_shfl_xor(ss, 2);  ss += ru_shfl_xor(ss, 1);
      if (ln == 0) swq[t * (THR / 32) + wv] = ss;
    }
    ru_barrier<TREE>();

    // ---- pass 2: the gated norm of every row, its bf16 output, and the wave's part of its amax.
    for (int t = 0; t < T; ++t) {
      const int tok = bos + t;
      float tot = 0.0f;
#pragma unroll
      for (int i = 0; i < THR / 32; ++i) tot += swq[t * (THR / 32) + i];
      const float sc = __frsqrt_rn(tot * (1.0f / RU_V) + neps);
      float on = son[t * RU_V + row];
      on *= sc * nwr * ru_act(bf2f(szg[t * RU_V + row]), nact);
      const unsigned short ob = f2bf(on);
      if (half == 0) o[((size_t)tok * H + hv) * RU_V + row] = ob;
      const float ov = bf2f(ob);
      son[t * RU_V + row] = ov;
      if ((NORM == 1 || NORM == 2) && oq) {
        float mv = (half == 0) ? fabsf(ov) : 0.0f;
        mv = fmaxf(mv, ru_shfl_xor(mv, 16)); mv = fmaxf(mv, ru_shfl_xor(mv, 8));
        mv = fmaxf(mv, ru_shfl_xor(mv, 4));  mv = fmaxf(mv, ru_shfl_xor(mv, 2));
        mv = fmaxf(mv, ru_shfl_xor(mv, 1));
        if (ln == 0) swm[t * (THR / 32) + wv] = mv;
      }
    }

    // ---- pass 3: the out projection's codes, as the chain's epilogue forms them over `o`
    // (NORM 4's below, shared with the chain).
    if (NORM != 4 && oq) {
      ru_barrier<TREE>();
      if constexpr (NORM == 3) {
        // had_quant_act_i8g's rotation: a row's 128 values in one wave, a wave a row at a time.
        for (int t = wv; t < T; t += THR / 32) {
          const int tok = bos + t;
          float rv[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) rv[j] = son[t * RU_V + 4 * ln + j];
          ru_fwht_wave<128>(rv, ln);
          float m = fmaxf(fmaxf(fabsf(rv[0]), fabsf(rv[1])), fmaxf(fabsf(rv[2]), fabsf(rv[3])));
          m = ru_wave_max(m);
          const float cs_ = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
          if (ln == 0) os[(size_t)tok * os_ld + hv] = cs_;
          const float inv = 1.0f / cs_;
          uint32_t pk = 0;
#pragma unroll
          for (int j = 0; j < 4; ++j)
            pk |= ((uint32_t)(int)rintf(fminf(fmaxf(rv[j] * inv, -127.0f), 127.0f)) & 0xFFu) << (8 * j);
          *(uint32_t*)(oq + (size_t)tok * oq_pitch + (size_t)hv * RU_V + 4 * ln) = pk;
        }
      } else if constexpr (NORM == 1 || NORM == 2) {
        for (int t = 0; t < T; ++t) {
          const int tok = bos + t;
          float amax = 0.0f;
#pragma unroll
          for (int i = 0; i < THR / 32; ++i) amax = fmaxf(amax, swm[t * (THR / 32) + i]);
          const float cs_ = amax > 0.0f ? amax * (1.0f / q8_top<NORM == 2>()) : 1.0f;
          if (tid == 0) os[(size_t)tok * os_ld + hv] = cs_;
          if (half == 0) {
            const float ov = son[t * RU_V + row];
            unsigned char code;
            if constexpr (NORM == 2) {
              code = (unsigned char)(int)rintf(fminf(fmaxf(ov * (1.0f / cs_), -127.0f), 127.0f));
            } else {
              const float cv_ = fminf(fmaxf(ov * (1.0f / cs_), -448.0f), 448.0f);
              code = (unsigned char)(r3dh_fp8::cvt_pk_fp8_f32(cv_, cv_, 0, false) & 0xff);
            }
            oq[(size_t)tok * oq_pitch + (size_t)hv * RU_V + row] = code;
          }
        }
      }
    }
  }

  // The chain: one row after another through the state in registers.
  for (int t = 0; t < (TREE ? 0 : T); ++t) {
    const int tok = bos + t;
    const unsigned short* qp = CV ? cvq + t * RU_K + k0 : q + ((size_t)tok * Hg + hk) * RU_K + k0;
    const unsigned short* kp = CV ? cvk + t * RU_K + k0 : k + ((size_t)tok * Hg + hk) * RU_K + k0;

    float qq[RU_HK], kk[RU_HK];
#pragma unroll
    for (int j = 0; j < RU_HK; j += 8) {
      const uint4 wq = *(const uint4*)(qp + j), wk = *(const uint4*)(kp + j);
      const unsigned short* sq = (const unsigned short*)&wq;
      const unsigned short* sk = (const unsigned short*)&wk;
#pragma unroll
      for (int e = 0; e < 8; ++e) { qq[j + e] = bf2f(sq[e]); kk[j + e] = bf2f(sk[e]); }
    }

    // l2 norms: 64 in-lane terms, then one exchange with the lane holding the other half
    float qs, ks;
    if (STG) {
      qs = sscl[t * 2]; ks = sscl[t * 2 + 1];
    } else {
      float sq = 0.0f, sk = 0.0f;
#pragma unroll
      for (int j = 0; j < RU_HK; ++j) { sq += qq[j] * qq[j]; sk += kk[j] * kk[j]; }
      sq += ru_shfl_xor(sq, 1);
      sk += ru_shfl_xor(sk, 1);
      qs = __frsqrt_rn(sq + 1e-6f) * scale; ks = __frsqrt_rn(sk + 1e-6f);
    }
#pragma unroll
    for (int j = 0; j < RU_HK; ++j) { qq[j] *= qs; kk[j] *= ks; }

    const float ra  = CV ? sab[t]     : ru_ab<ABF16>(av, (size_t)tok * ab_stride + hv);
    const float rb  = CV ? sab[T + t] : ru_ab<ABF16>(bv, (size_t)tok * ab_stride + hv);
    const float g   = -alog * ru_softplus(ra + dtb, sp_thr);
    const float bt  = 1.0f / (1.0f + __expf(-rb));
    const float eg  = __expf(g);

    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < RU_HK; ++j) { h[j] *= eg; dot += h[j] * kk[j]; }
    dot += ru_shfl_xor(dot, 1);

    const float vraw = bf2f(CV ? cvv[t * RU_V + row] : v[((size_t)tok * H + hv) * RU_V + row]);
    const float u = (vraw - dot) * bt;

    if (ANC) {
      // This step's factors for the next step's replay: one thread pair per row group writes the
      // group's k copy and decay/beta; every row writes its own v.
      ST* f  = fb  + (size_t)t * RU_FSTR;
      ST* f0 = fb0 + (size_t)t * RU_FSTR;
      ST* f2 = fb2 + (size_t)t * RU_FSTR;
      if ((row & 31) == 0) {
#pragma unroll
        for (int j = 0; j < RU_HK; j += 8) {
          float kn[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) kn[e] = kk[j + e];
          ru_store8<0, SDT>(f + grp * RU_K + k0 + j, kn);
          if (dup_f) {
            ru_store8<0, SDT>(f0 + grp * RU_K + k0 + j, kn);
            ru_store8<0, SDT>(f2 + grp * RU_K + k0 + j, kn);
          }
        }
        if (half == 0) {
          ru_store_gb<SDT>(f + 4 * RU_K + RU_V + 2 * grp, g, bt);
          if (dup_f) {
            ru_store_gb<SDT>(f0 + 4 * RU_K + RU_V + 2 * grp, g, bt);
            ru_store_gb<SDT>(f2 + 4 * RU_K + RU_V + 2 * grp, g, bt);
          }
        }
      }
      if (half == 0) {
        f[4 * RU_K + row] = (ST)vraw;
        if (dup_f) { f0[4 * RU_K + row] = (ST)vraw; f2[4 * RU_K + row] = (ST)vraw; }
      }
    }

    float on = 0.0f;
#pragma unroll
    for (int j = 0; j < RU_HK; ++j) { h[j] += u * kk[j]; on += h[j] * qq[j]; }
    on += ru_shfl_xor(on, 1);

    if (NORM) {
      // sum of squares over the row: one channel per thread pair, 16 per wave
      float sq = (half == 0) ? on * on : 0.0f;
      // one lane exchange a stage, as the DPP form (now __shfl_xor: gfx1102)
      sq += ru_shfl_xor(sq, 16); sq += ru_shfl_xor(sq, 8); sq += ru_shfl_xor(sq, 4);
      sq += ru_shfl_xor(sq, 2);  sq += ru_shfl_xor(sq, 1);
      if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = sq;
      ru_barrier<TREE>();
      float tot = 0.0f;
#pragma unroll
      for (int i = 0; i < THR / 32; ++i) tot += wsum[i];
      const float sc = __frsqrt_rn(tot * (1.0f / RU_V) + neps);
      const unsigned short zr = CV ? szg[t * RU_V + row]
                                   : zg[(size_t)tok * zg_pitch + (size_t)hv * RU_V + row];
      on *= sc * nw[row] * ru_act(bf2f(zr), nact);
      ru_barrier<TREE>();                 // wsum is reused by the next token
    }

    const unsigned short ob = f2bf(on);
    if (half == 0) o[((size_t)tok * H + hv) * RU_V + row] = ob;

    // The out projection's quantiser, folded in (saves 48 launches per decode step, each with less
    // work than its launch gap). The quant group (128) is the row and NORM gives one workgroup per
    // (token, head), so the amax is a workgroup reduction and the scale index is (tok, hv).
    // Bit-identical to the standalone quantiser: it quantises the stored bf16 `ob`, not the f32
    // `on`, with r3d_fused_quant.hip's quant_group arithmetic (including the clamp that keeps
    // the group maximum from becoming NaN). NORM == 2 writes int8 codes instead (quant_act_i8g:
    // scale amax / 127, round to nearest-even).
    // NORM == 3 writes had_quant_act_i8g's codes: the row's 128 stored bf16 values through
    // ru_fwht_wave<128> in one wave (a lane four consecutive channels, that function's mapping),
    // then its amax / 127 scale and round-to-nearest-even, so the bytes are that quantiser's over
    // `o`. Nothing in the token loop reads the codes, so the rows wait in LDS and every RB tokens
    // (and after the last) each wave takes one token's: the rotation leaves the serial chain of
    // the state update, which otherwise pays a barrier pair and one wave's work a token.
    if (NORM == 3 && oq) {
      const int tb = t % RB;
      if (half == 0) srot[tb * RU_V + row] = ob;
      if (tb == RB - 1 || t == T - 1) {
        ru_barrier<TREE>();
        const int rw = tid >> 5, rl = tid & 31;
        if (rw <= tb) {
          const int rtok = tok - tb + rw;
          const uint2 rr = *(const uint2*)(srot + rw * RU_V + 4 * rl);
          float rv[4] = { bf2f((unsigned short)(rr.x & 0xFFFFu)), bf2f((unsigned short)(rr.x >> 16)),
                          bf2f((unsigned short)(rr.y & 0xFFFFu)), bf2f((unsigned short)(rr.y >> 16)) };
          ru_fwht_wave<128>(rv, rl);
          float m = fmaxf(fmaxf(fabsf(rv[0]), fabsf(rv[1])), fmaxf(fabsf(rv[2]), fabsf(rv[3])));
          m = ru_wave_max(m);
          const float qs = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
          if (rl == 0) os[(size_t)rtok * os_ld + hv] = qs;
          const float inv = 1.0f / qs;
          uint32_t pk = 0;
#pragma unroll
          for (int j = 0; j < 4; ++j)
            pk |= ((uint32_t)(int)rintf(fminf(fmaxf(rv[j] * inv, -127.0f), 127.0f)) & 0xFFu) << (8 * j);
          *(uint32_t*)(oq + (size_t)rtok * oq_pitch + (size_t)hv * RU_V + 4 * rl) = pk;
        }
        ru_barrier<TREE>();             // srot is reused by the next block of tokens
      }
    }
    if ((NORM == 1 || NORM == 2) && oq) {
      const float ov = bf2f(ob);
      float mv = (half == 0) ? fabsf(ov) : 0.0f;
      mv = fmaxf(mv, ru_shfl_xor(mv, 16)); mv = fmaxf(mv, ru_shfl_xor(mv, 8));
      mv = fmaxf(mv, ru_shfl_xor(mv, 4));  mv = fmaxf(mv, ru_shfl_xor(mv, 2));
      mv = fmaxf(mv, ru_shfl_xor(mv, 1));
      if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = mv;
      ru_barrier<TREE>();
      float amax = 0.0f;
#pragma unroll
      for (int i = 0; i < THR / 32; ++i) amax = fmaxf(amax, wsum[i]);
      const float qs = amax > 0.0f ? amax * (1.0f / q8_top<NORM == 2>()) : 1.0f;
      if (tid == 0) os[(size_t)tok * os_ld + hv] = qs;
      if (half == 0) {
        unsigned char code;
        if constexpr (NORM == 2) {
          code = (unsigned char)(int)rintf(fminf(fmaxf(ov * (1.0f / qs), -127.0f), 127.0f));
        } else {
          const float cv = fminf(fmaxf(ov * (1.0f / qs), -448.0f), 448.0f);
          code = (unsigned char)(r3dh_fp8::cvt_pk_fp8_f32(cv, cv, 0, false) & 0xff);
        }
        oq[(size_t)tok * oq_pitch + (size_t)hv * RU_V + row] = code;
      }
      ru_barrier<TREE>();               // wsum is reused by the next token
    }

    if (!ANC) {
      const int so = sidx[(size_t)n * sidx_stride + (t < sidx_width ? t : sidx_width - 1)];
      // `>= 0`, not `> 0`: a negative slot is padding and 0 is a real slot (a single-sequence
      // decode's only slot), as for the read above.
      if (so >= 0) {
        ST* p = state + (size_t)so * st_slot + (size_t)hv * st_head
              + (size_t)row * RU_K + k0;
#pragma unroll
        for (int j = 0; j < RU_HK; j += 8) ru_store8<NT, SDT>(p + j, &h[j]);
      }
    }
  }

  // NORM 4: had_quant_act_i8g's codes at IQ8R's group, one scale per 256 columns of `o`: two value
  // heads' rows. A workgroup owns one head, so the second of a pair to arrive quantises both heads'
  // rows for every token of the sequence, from the stored bf16 `o`: each head's 128 values through
  // ru_fwht_wave<128> in one wave (wave 0 the even head, wave 1 the odd), the amax over the pair,
  // then that quantiser's amax / 127 scale and round-to-nearest-even, so the bytes are its over
  // `o`. The arrival is router_gemm_topk_scatter_kernel's idiom: every store made visible
  // device-wide before the arrival is published, and the workgroup completing the count resets
  // it for the next launch and acquires its partner's rows. Every workgroup of a sequence takes
  // the same early returns above, so a pair's two arrive or neither does.
  if constexpr (NORM == 4) {
    if (oq) {
      __shared__ unsigned int s_pair;
      __threadfence();
      ru_barrier<TREE>();
      unsigned int* const pc = cv.ctr + kRuPairCtr + (size_t)n * (H / 2) + (hv >> 1);
      if (tid == 0)
        s_pair = __hip_atomic_fetch_add(pc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
      ru_barrier<TREE>();
      if (s_pair == 1u) {
        if (tid == 0) __hip_atomic_store(pc, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __threadfence();
        const int hp = hv & ~1, pw = tid >> 5, pl = tid & 31;
        for (int t = 0; t < T; ++t) {
          const int tok = bos + t;
          float rv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
          if (tid < 64) {
            const unsigned short* src = o + ((size_t)tok * H + hp + pw) * RU_V + 4 * pl;
#pragma unroll
            for (int j = 0; j < 4; ++j) rv[j] = bf2f(src[j]);
            ru_fwht_wave<128>(rv, pl);
            float m = fmaxf(fmaxf(fabsf(rv[0]), fabsf(rv[1])), fmaxf(fabsf(rv[2]), fabsf(rv[3])));
            m = ru_wave_max(m);
            if (pl == 0) wsum[pw] = m;
          }
          ru_barrier<TREE>();
          if (tid < 64) {
            const float m = fmaxf(wsum[0], wsum[1]);
            const float qs = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
            if (tid == 0) os[(size_t)tok * os_ld + (hp >> 1)] = qs;
            const float inv = 1.0f / qs;
            uint32_t pk = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j)
              pk |= ((uint32_t)(int)rintf(fminf(fmaxf(rv[j] * inv, -127.0f), 127.0f)) & 0xFFu) << (8 * j);
            *(uint32_t*)(oq + (size_t)tok * oq_pitch + (size_t)(hp + pw) * RU_V + 4 * pl) = pk;
          }
          ru_barrier<TREE>();             // wsum is reused by the next token
        }
      }
    }
  }

  if constexpr (CV) {
    // The last arriving reader rewrites the key head's q and k channels. The count was taken
    // before the token loop, hiding its latency.
    if (G > 1) {
      if (tid == 0) {
        cvlast = arrived == (unsigned)(G - 1);
        if (cvlast)
          __hip_atomic_store(cv.ctr + (size_t)n * Hg + hk, 0u, __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_AGENT);
      }
      ru_barrier<TREE>();
      if (!cvlast) return;
    }
    unsigned short rh[CS], rx[CVT];
    rh[0] = 0;                                  /* never read: the oldest entry is shifted out */
#pragma unroll
    for (int i = 1; i < CS; ++i) rh[i] = cvh[(i - 1) * THR + tid];
#pragma unroll
    for (int t = 0; t < CVT; ++t)
      rx[t] = t < T ? cvh[(CS - 1 + t) * THR + tid] : (unsigned short)0;
    ru_conv_rewrite<CVT>(spa, rh, rx, T, cv.cs_tok);
  }
}

