// r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip -- the gated-delta-net recurrent state
// update, run by decode (prefill runs the chunked scan). One kernel for the whole step:
//
//     g = -exp(A_log) . softplus(a + dt_bias)      beta = sigmoid(b)      q, k l2-normalised
//     S  *= e^g
//     u   = beta . (v - S k)                       S += u k^T              o = S q
//
// per token, against a paged state cache: the initial state is read from the slot the last
// accepted token wrote, and every candidate token writes its own slot, since which survives
// verification is unknown until after this layer. Replaces FLA's
// fused_sigmoid_gating_delta_rule_update; the non-speculative case is width 1.
//
// State traffic is the whole cost: one fp32 [V,K] state is 64 KB, written per candidate token per
// head (113 MB per layer per rank at width 9, at the memory bandwidth limit). So the design keeps
// the state in registers: one thread owns one v row and half its k range, so
//
//   * S k and S q are in-lane dot products closed by a single lane<->lane^1 exchange, not a
//     tree reduction;
//   * the outer-product update is 64 independent FMAs with no cross-lane traffic at all;
//   * a thread's 64 state elements are contiguous in k, so the load and every store is four
//     16-byte accesses over one 256-byte run.
//
// The state cache is fp32 by default (the model's HF config sets mamba_ssm_dtype=float32, which
// vLLM honours); the conv state is bf16. An fp16 state cache is also supported (SDT).
//
// Slot and head strides are arguments, not H*V*K: vLLM's hybrid cache pads a mamba page to the
// attention page size (e.g. 421888 elements per slot vs 393216 from the shape), so a shape-derived
// stride would read every slot but the first at the wrong offset there.
#include <hip/hip_runtime.h>
#include "r4d_keyed.h"
#include "r4d.h"
#include "r4d_gdn_args.h"
#include "r4d_gdn_wmma.h"
#include "r4d_common.h"
#include "r4d_chain.h"
#include "r4d_gdn_conv_tap.h"
#include "r4d_q8.h"         // the 8-bit codes the folded quantiser writes: E4M3 or int8
#include "r4d_fwht.h"       // NORM 3: had_quant_act_i8g's rotation before the int8 codes
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <type_traits>
#include <utility>

#define RU_K   128              // head_k
#define RU_V   128              // head_v
#define RU_HK   64              // k elements per thread (RU_K / 2)
#define RU_THR (RU_V * 2)       // two threads per v row

// The state written per step (~12 MB a layer, ~660 MB a step) is read again only once, a step
// later, and cannot stay in the 64 MB last-level cache; its write-back slows the next GEMM (a
// (5120, 3072) GEMM goes from 14.9 us to 20.4 us behind a 12 MB write flood, 18.4 us when the
// flood is non-temporal). A non-temporal hint on the state load and store changes no result, and
// whether it pays depends on the flood size, so it is chosen per launch (RU_NT_MB below).
typedef float ru_f4 __attribute__((ext_vector_type(4)));
typedef _Float16 ru_h8 __attribute__((ext_vector_type(8)));

// SDT is the state cache's element type (0 = fp32, 1 = fp16); all arithmetic is fp32. At eight
// sequences x eight candidates a call is ~68 us, of which ~45 us is 24 MB of state traffic at 88%
// of achievable bandwidth; halving the state width saves about a third.
//
// Cost model (eight sequences, 16k context, anchor state): ~3.2 us per token walked plus ~57 us
// fixed per layer. State traffic largely overlaps the token loop (fp16 state saves only about a
// fifth of what its byte count predicts), and the loop is on the critical path.
//
// Shipped instantiation: 207 VGPRs, 7 waves/SIMD, no spill, 384 B LDS. At seven waves the serial
// `dot +=` and `on +=` chains are hidden; splitting them would only change the summation order.
//
// fp16 rather than bf16: state elements are O(0.1) (sums of beta (v - Sk) k^T with l2-normalised
// k), so range is no issue and fp16's mantissa gives ~5e-4 relative round-trip error. vLLM's
// --mamba-ssm-cache-dtype already accepts float16.
template <int SDT> struct ru_state { using T = float; };
template <> struct ru_state<1>     { using T = _Float16; };

// Eight elements per call: two 16-byte accesses in fp32, one in fp16.
template <int NT, int SDT>
__device__ __forceinline__ void ru_load8(float* d, const typename ru_state<SDT>::T* p) {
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
__device__ __forceinline__ void ru_store8(typename ru_state<SDT>::T* p, const float* d) {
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
// VS: workgroups sharing a head's 128 v rows. At one sequence the (sequences, heads) grid is 24
// workgroups on 64 CUs, and the working set fits the last-level cache. v rows are independent
// (dot products contract over k; the update is per (v, k)); only the fused RMS norm spans the
// row, so VS > 1 is compiled without it.
#define WGTARGET 64             // workgroups the v-row split aims for

__device__ __forceinline__ float ru_softplus(float x, float thr) {
  if (x > thr) return x;
  return (x > 0.0f) ? (x + __logf(1.0f + __expf(-x))) : __logf(1.0f + __expf(x));
}

// a and b are a chunk() of the ba projection (see r4d_gdn_conv_w4_h128_bf16.hip).
template <int ABF16>
__device__ __forceinline__ float ru_ab(const void* p, size_t i) {
  return ABF16 ? bf2f(((const unsigned short*)p)[i]) : ((const float*)p)[i];
}

// The layer's gated RMS norm, folded into the epilogue: with NORM a workgroup owns one (sequence,
// head) and so the whole 128-channel output row, and the norm is one workgroup reduction per
// token. Prefill owns half a row and uses r4d_gdn_gated_rmsnorm_h128_bf16 instead.
__device__ __forceinline__ float ru_act(float z, int kind) {
  const float s = 1.0f / (1.0f + __expf(-z));
  return kind ? s : z * s;
}

// One token's replay factors (anchor state), inside the head's block of a factor slot:
//
//     [0    .. 4*K) normalised k, FOUR copies -- one per fixed 32-row group
//     [4*K  .. 4*K+V) the v row, one float per v row
//     [4*K+V .. +8)   decay and beta, one pair per row group
//
// Four k copies avoid a cross-workgroup barrier: a head's v rows may be split over up to four
// workgroups, and fixed 32-row groups make every byte belong to exactly one workgroup at any split.
// Read-before-write within a workgroup is ordered by a barrier.
#define RU_FSTR (4 * RU_K + RU_V + 8)

// RU_TMAX bounds the candidate block STG can stage (LDS for four partials and two scales per
// token). The launcher checks the caller's width against it.
#define RU_TMAX 16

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
// (stream, output), as split_ctr in r4d_gemm_i8a8.hip.
//
// CV is also the weight's type: 1 bf16, 2 f32, read as gdn_conv_update reads it.
struct RuConv {
  const unsigned short* x; long xpitch;   // the projection's [q | k | v] columns, row pitch
  const void* w;                          // [conv_dim, R4D_GDN_CONV_W], bf16 or f32 (CV)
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
// tail then this step's tokens. The launcher requires the window split to be R4D_GDN_CONV_W - 2,
// so these are the same stores.
template <int CVT>
__device__ __forceinline__ void ru_conv_rewrite(unsigned short* sp, const unsigned short* hist,
                                                const unsigned short* xs, int T, long cs_tok) {
  constexpr int NH = R4D_GDN_CONV_W - 2;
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
          int CV = 0, int TREE = 0>
__device__ __forceinline__ void ru_update_body(RU_PARAMS)
{
  using ST = typename ru_state<SDT>::T;
  constexpr int NR = RU_V / VS;         // v rows this workgroup owns
  constexpr int THR = NR * 2;
  constexpr bool kVsFused = (VS > 1 && NORM == 3 && CV == 1 && !TREE);
  static_assert(!(NORM && VS > 1 && !kVsFused), "the fused row norm needs the whole 128-wide row (or kVsFused)");
  static_assert(NORM != 4 || CV, "the pair's arrival counter is the folded convolution's block");
  __shared__ float wsum[THR / 32];
  // NORM 3: a block of tokens' bf16 output rows, for the rotation (one token a wave afterwards)
  constexpr int RB = THR / 32;
  __shared__ __attribute__((aligned(8))) unsigned short srot[NORM == 3 ? RB * RU_V : 1];
  __shared__ float spart[STG ? RU_TMAX * 4 : 1];   // per (token, half): sum q^2, sum k^2
  __shared__ float sscl [STG ? RU_TMAX * 2 : 1];   // per token: the two closed scales
  /* 1D flattened grid (N * H * VS): avoids reading blockIdx.y (TTMP7 on gfx12, where LLVM omits
   * the 16-bit mask when blockIdx.z is unused and upper bits from trap/CWSR state can leak into
   * `hv`, shifting conv/state addresses by +0x100000 * head_stride). */
  const int bid = (int)blockIdx.x;
  const int vz = VS > 1 ? (bid & (VS - 1)) : 0;
  const int nh = VS > 1 ? (bid / VS) : bid;
  const int n = nh / H, hv = nh - n * H;
  constexpr int CVT = TREE ? RU_TMAX : RU_CVT;
  static_assert(!TREE || (ANC && NORM && VS == 1 && STG == 0),
                "a tree rebuilds from the anchor's records, one workgroup a head");
  const int bos = cu[n], T = TREE ? min(cu[n + 1] - bos, RU_TMAX) : cu[n + 1] - bos;
  // With ANC, T == 0 is valid: it folds the previous step's accepted prefix into the anchor before
  // something else reads the state cache. Without ANC there is nothing to do.
  const bool empty = (T <= 0);
  if (empty && !ANC) return;
  const int nacc = naccept ? naccept[n] : 1;
  // Bound T and nacc before touching conv LDS (CVT) or anchor factor slots (RU_TMAX = 16).
  if (CV && !empty && T > (TREE ? RU_TMAX : RU_CVT)) return;
  if (ANC && ((!empty && T > RU_TMAX) || nacc < 0 || nacc > RU_TMAX)) return;
  // Staged L2-norm LDS (spart[64], sscl[32]) holds at most RU_TMAX tokens; fall back inline above.
  const bool use_stg = STG && T <= RU_TMAX;

  const int tid = threadIdx.x;
  const int row = (tid >> 1) + (VS > 1 ? vz * NR : 0), half = tid & 1, k0 = half * RU_HK;
  const int hk = hv / (H / Hg);
  /* Read early so their latency overlaps the prologue's loads. */
  const float a_log_h = A_log[hv], dtb = dt_bias[hv];

  // ---- CV: issue the convolution's inputs first so they are in flight during the anchor replay.
  // Thread tid owns VS q|k channels of the key head (q below RU_K, k above) and, below NR, one v
  // channel of this workgroup's slice of the value head.
  static_assert(!CV || (NORM && STG == 0 && (VS == 1 || kVsFused)), "the folded convolution is the decode shape");
  static_assert(RU_K == RU_V, "one LDS row pitch serves the q, k and v taps");
  constexpr int CW = R4D_GDN_CONV_W, CS = R4D_GDN_CONV_W - 1;
  __shared__ unsigned short cvq[CV ? CVT * RU_K : 1], cvk[CV ? CVT * RU_K : 1];
  __shared__ unsigned short cvv[CV ? CVT * NR : 1];
  __shared__ int cvlast;
  /* The key head's history for the final rewrite (two newest history entries and this step's
   * inputs, 2 * RU_K channels total), parked in LDS: in registers across the token loop they spill. */
  __shared__ unsigned short cvh[CV ? (CS - 1 + CVT) * (2 * RU_K) : 1];
  /* The token loop's per-token global reads (a, b and the output gate row) are also staged: at
   * decode there is too little occupancy to hide a global load per token. They are issued here,
   * parked in LDS at the convolution's barrier and read from there: `ca_b` is one token's a
   * (tid < T) or b (T <= tid < 2T), `czg` this thread's strided share of the gate rows. */
  constexpr int ZPT = (CVT * RU_V + THR - 1) / THR;  // gate values a thread stages
  __shared__ float sab[CV ? 2 * CVT : 1];
  __shared__ unsigned short szg[(CV && !kVsFused) ? CVT * RU_V : 1];
  float ca_b = 0.0f;
  unsigned short czg[ZPT];
  const int G = H / Hg;                                 // value heads sharing one key head
  const int QG = G * VS;                                // workgroups that read one key head
  float cwa[VS][CW], cwb[CW], cba[VS] = {}, cbb = 0.0f;
  unsigned short cha[VS][CS], chb[CS], cxa[VS][CVT], cxb[CVT];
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
  unsigned short* spa[VS] = {};
  unsigned short* spb = nullptr;
  unsigned int arrived = 0;
  if constexpr (CV) {
    if (!empty) {
      const int cslot = cv.cidx[(size_t)n * cv.ci_stride];
      // A negative slot is padding: every workgroup of the sequence leaves here, so none arrives
      // on the counter.
      if (cslot < 0) return;
      const int off = (naccept && nacc > 0) ? (nacc - 1) : 0;
      using CWT = std::conditional_t<CV == 2, float, unsigned short>;
      const CWT* const cw = (const CWT*)cv.w;
      const unsigned short* xr = cv.x + (size_t)bos * cv.xpitch;
#pragma unroll
      for (int qi = 0; qi < VS; ++qi) {
        const int qch = tid + qi * THR;
        const int ca = qch < RU_K ? hk * RU_K + qch : (Hg + hk) * RU_K + (qch - RU_K);
#pragma unroll
        for (int t = 0; t < CVT; ++t)
          if (t < T) cxa[qi][t] = xr[(size_t)t * cv.xpitch + ca];
        const cp_taps<CWT> w4 = *(const cp_taps<CWT>*)(cw + (size_t)ca * CW);
        cwa[qi][0] = cp_tap(w4.x); cwa[qi][1] = cp_tap(w4.y); cwa[qi][2] = cp_tap(w4.z); cwa[qi][3] = cp_tap(w4.w);
        if (cv.b) cba[qi] = bf2f(cv.b[ca]);
        spa[qi] = cv.cs + (size_t)cslot * cv.cs_seq + (size_t)ca * cv.cs_dim;
#pragma unroll
        for (int i = 0; i < CS; ++i) cha[qi][i] = spa[qi][(size_t)(off + i) * cv.cs_tok];
      }
      if (tid < NR) {
        const int vrow = vz * NR + tid;
        const int cb = (2 * Hg + hv) * RU_V + vrow;
#pragma unroll
        for (int t = 0; t < CVT; ++t)
          if (t < T) cxb[t] = xr[(size_t)t * cv.xpitch + cb];
        const cp_taps<CWT> w4 = *(const cp_taps<CWT>*)(cw + (size_t)cb * CW);
        cwb[0] = cp_tap(w4.x); cwb[1] = cp_tap(w4.y); cwb[2] = cp_tap(w4.z); cwb[3] = cp_tap(w4.w);
        if (cv.b) cbb = bf2f(cv.b[cb]);
        spb = cv.cs + (size_t)cslot * cv.cs_seq + (size_t)cb * cv.cs_dim;
#pragma unroll
        for (int i = 0; i < CS; ++i) chb[i] = spb[(size_t)(off + i) * cv.cs_tok];
      }
      if (tid < 2 * T)
        ca_b = tid < T ? ru_ab<ABF16>(av, (size_t)(bos + tid) * ab_stride + hv)
                       : ru_ab<ABF16>(bv, (size_t)(bos + tid - T) * ab_stride + hv);
      if constexpr (!kVsFused) {
#pragma unroll
        for (int i = 0; i < ZPT; ++i) {
          const int zi = tid + i * THR;
          if (zi < T * RU_V)
            czg[i] = zg[(size_t)(bos + zi / RU_V) * zg_pitch + (size_t)hv * RU_V + (zi % RU_V)];
        }
      }
    }
  }

  // Without ANC the initial state is the one the last accepted token wrote; with ANC there is one
  // state per sequence and the accepted prefix is replayed onto it below.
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
    for (int t = 0; t < nacc; ++t) {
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
      dot += r4d_xor_lane<1>(dot);          // DPP, no LDS round trip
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
    __syncthreads();
    // Stamp after the barrier: every thread read fb's marker at the top, and stamping earlier
    // could steer a late wave to a different column from the rest of the workgroup.
    // For kVsFused (VS > 1), stamping is deferred to the last arriving VS workgroup below.
    if constexpr (!kVsFused) {
      if (RU_ANC_MARK && tid == 0) {                      // the three copies say where they are
        fb0[RU_MARK_OFF] = (ST)1.0f;
        fb[RU_MARK_OFF]  = (ST)2.0f;
        fb2[RU_MARK_OFF] = (ST)3.0f;
      }
    }
  }
  if (empty) {
    if constexpr (kVsFused) {
      if (ANC && RU_ANC_MARK) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
          unsigned int* const vc = cv.ctr + kRuPairCtr + (size_t)n * H + hv;
          const unsigned int arr = __hip_atomic_fetch_add(vc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
          if (arr == (unsigned)(VS - 1)) {
            __hip_atomic_store(vc, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            fb0[RU_MARK_OFF] = (ST)1.0f;
            fb[RU_MARK_OFF]  = (ST)2.0f;
            fb2[RU_MARK_OFF] = (ST)3.0f;
          }
        }
      }
    }
    return;
  }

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
#pragma unroll
    for (int qi = 0; qi < VS; ++qi) {
      const int qch = tid + qi * THR;
      conv(cwa[qi], cba[qi], cha[qi], cxa[qi], (qch < RU_K ? cvq : cvk) + (qch & (RU_K - 1)));
#pragma unroll
      for (int i = 1; i < CS; ++i) cvh[(i - 1) * (2 * RU_K) + qch] = cha[qi][i];
#pragma unroll
      for (int t = 0; t < CVT; ++t)
        if (t < T) cvh[(CS - 1 + t) * (2 * RU_K) + qch] = cxa[qi][t];
    }
    if (tid < NR) {
      if constexpr (VS == 1) {
        conv(cwb, cbb, chb, cxb, cvv + tid);
      } else {
        float win[CW];
#pragma unroll
        for (int i = 0; i < CS; ++i) win[i] = bf2f(chb[i]);
#pragma unroll
        for (int t = 0; t < RU_CVT; ++t) {
          if (t < T) {
            win[CW - 1] = bf2f(cxb[t]);
            float acc = cbb;
#pragma unroll
            for (int i = 0; i < CW; ++i) acc += cwb[i] * win[i];
            cvv[t * NR + tid] = f2bf(cp_silu(acc));
#pragma unroll
            for (int i = 0; i < CW - 1; ++i) win[i] = win[i + 1];
          }
        }
      }
      ru_conv_rewrite<CVT>(spb, chb, cxb, T, cv.cs_tok);
    }
    if (tid < 2 * T) sab[tid] = ca_b;
    if constexpr (!kVsFused) {
#pragma unroll
      for (int i = 0; i < ZPT; ++i) {
        const int zi = tid + i * THR;
        if (zi < T * RU_V) szg[zi] = czg[i];
      }
    }
    // All history is consumed (taps are in LDS), so after the barrier this workgroup no longer
    // reads the key head's conv state and may arrive on the counter.
    lds_barrier();
    if (QG > 1 && tid == 0)
      arrived = __hip_atomic_fetch_add(cv.ctr + (size_t)n * Hg + hk, 1u, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_AGENT);
  }

  const float alog = __expf(a_log_h);

  if (use_stg) {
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
    lds_barrier();
    if (tid < T) {
      // Same order as the STG=0 exchange: own half plus the other half.
      const float ssq = spart[tid * 4]     + spart[tid * 4 + 2];
      const float ssk = spart[tid * 4 + 1] + spart[tid * 4 + 3];
      sscl[tid * 2]     = __frsqrt_rn(ssq + 1e-6f) * scale;
      sscl[tid * 2 + 1] = __frsqrt_rn(ssk + 1e-6f);
    }
    lds_barrier();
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
    lds_barrier();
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
    lds_barrier();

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
      s0k += r4d_xor_lane<1>(s0k);
      s0q += r4d_xor_lane<1>(s0q);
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
          f[4 * RU_K + RU_V + 2 * grp]      = (ST)g;
          f[4 * RU_K + RU_V + 2 * grp + 1]  = (ST)bt;
          if (dup_f) {
            f0[4 * RU_K + RU_V + 2 * grp]     = (ST)g;
            f0[4 * RU_K + RU_V + 2 * grp + 1] = (ST)bt;
            f2[4 * RU_K + RU_V + 2 * grp]     = (ST)g;
            f2[4 * RU_K + RU_V + 2 * grp + 1] = (ST)bt;
          }
        }
      }
      if (half == 0) {
        f[4 * RU_K + row] = (ST)vraw;
        if (dup_f) { f0[4 * RU_K + row] = (ST)vraw; f2[4 * RU_K + row] = (ST)vraw; }
      }

      // this wave's part of the row's sum of squares, one channel a thread pair
      float ss = (half == 0) ? on * on : 0.0f;
      ss += r4d_xor_lane<16>(ss); ss += r4d_xor_lane<8>(ss); ss += r4d_xor_lane<4>(ss);
      ss += r4d_xor_lane<2>(ss);  ss += r4d_xor_lane<1>(ss);
      if (ln == 0) swq[t * (THR / 32) + wv] = ss;
    }
    lds_barrier();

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
        mv = fmaxf(mv, r4d_xor_lane<16>(mv)); mv = fmaxf(mv, r4d_xor_lane<8>(mv));
        mv = fmaxf(mv, r4d_xor_lane<4>(mv));  mv = fmaxf(mv, r4d_xor_lane<2>(mv));
        mv = fmaxf(mv, r4d_xor_lane<1>(mv));
        if (ln == 0) swm[t * (THR / 32) + wv] = mv;
      }
    }

    // ---- pass 3: the out projection's codes, as the chain's epilogue forms them over `o`
    // (NORM 4's below, shared with the chain).
    if (NORM != 4 && oq) {
      lds_barrier();
      if constexpr (NORM == 3) {
        // had_quant_act_i8g's rotation: a row's 128 values in one wave, a wave a row at a time.
        for (int t = wv; t < T; t += THR / 32) {
          const int tok = bos + t;
          float rv[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) rv[j] = son[t * RU_V + 4 * ln + j];
          r4d_fwht_wave<128>(rv, ln);
          float m = fmaxf(fmaxf(fabsf(rv[0]), fabsf(rv[1])), fmaxf(fabsf(rv[2]), fabsf(rv[3])));
          m = r4d_wave_max(m);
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
              code = (unsigned char)(__builtin_amdgcn_cvt_pk_fp8_f32(cv_, cv_, 0, false) & 0xff);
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
    if (use_stg) {
      qs = sscl[t * 2]; ks = sscl[t * 2 + 1];
    } else {
      float sq = 0.0f, sk = 0.0f;
#pragma unroll
      for (int j = 0; j < RU_HK; ++j) { sq += qq[j] * qq[j]; sk += kk[j] * kk[j]; }
      sq += r4d_xor_lane<1>(sq);
      sk += r4d_xor_lane<1>(sk);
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
    dot += r4d_xor_lane<1>(dot);

    const float vraw = bf2f(CV ? cvv[t * NR + (tid >> 1)] : v[((size_t)tok * H + hv) * RU_V + row]);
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
          f[4 * RU_K + RU_V + 2 * grp]      = (ST)g;
          f[4 * RU_K + RU_V + 2 * grp + 1]  = (ST)bt;
          if (dup_f) {
            f0[4 * RU_K + RU_V + 2 * grp]     = (ST)g;
            f0[4 * RU_K + RU_V + 2 * grp + 1] = (ST)bt;
            f2[4 * RU_K + RU_V + 2 * grp]     = (ST)g;
            f2[4 * RU_K + RU_V + 2 * grp + 1] = (ST)bt;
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
    on += r4d_xor_lane<1>(on);

    if constexpr (kVsFused) {
      float sq = (half == 0) ? on * on : 0.0f;
      sq += r4d_xor_lane<16>(sq); sq += r4d_xor_lane<8>(sq); sq += r4d_xor_lane<4>(sq);
      sq += r4d_xor_lane<2>(sq);  sq += r4d_xor_lane<1>(sq);
      float* const vs_base = (float*)(cv.ctr + 4096u)
                           + ((size_t)(n * H + hv) * RU_CVT + t) * (RU_V + 8);
      if (half == 0) vs_base[row] = on;
      if ((tid & 31) == 0) vs_base[RU_V + vz * (THR / 32) + (tid >> 5)] = sq;
    } else {
      if (NORM) {
        // sum of squares over the row: one channel per thread pair, 16 per wave
        float sq = (half == 0) ? on * on : 0.0f;
        // compile-time masks: 16 uses v_permlanex16, the rest DPP row_xmask
        sq += r4d_xor_lane<16>(sq); sq += r4d_xor_lane<8>(sq); sq += r4d_xor_lane<4>(sq);
        sq += r4d_xor_lane<2>(sq);  sq += r4d_xor_lane<1>(sq);
        if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = sq;
        lds_barrier();
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < THR / 32; ++i) tot += wsum[i];
        const float sc = __frsqrt_rn(tot * (1.0f / RU_V) + neps);
        const unsigned short zr = CV ? szg[t * RU_V + row]
                                     : zg[(size_t)tok * zg_pitch + (size_t)hv * RU_V + row];
        on *= sc * nw[row] * ru_act(bf2f(zr), nact);
        lds_barrier();                 // wsum is reused by the next token
      }

      const unsigned short ob = f2bf(on);
      if (half == 0) o[((size_t)tok * H + hv) * RU_V + row] = ob;

      if (NORM == 3 && oq) {
        const int tb = t % RB;
        if (half == 0) srot[tb * RU_V + row] = ob;
        if (tb == RB - 1 || t == T - 1) {
          lds_barrier();
          const int rw = tid >> 5, rl = tid & 31;
          if (rw <= tb) {
            const int rtok = tok - tb + rw;
            const uint2 rr = *(const uint2*)(srot + rw * RU_V + 4 * rl);
            float rv[4] = { bf2f((unsigned short)(rr.x & 0xFFFFu)), bf2f((unsigned short)(rr.x >> 16)),
                            bf2f((unsigned short)(rr.y & 0xFFFFu)), bf2f((unsigned short)(rr.y >> 16)) };
            r4d_fwht_wave<128>(rv, rl);
            float m = fmaxf(fmaxf(fabsf(rv[0]), fabsf(rv[1])), fmaxf(fabsf(rv[2]), fabsf(rv[3])));
            m = r4d_wave_max(m);
            const float qs = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
            if (rl == 0) os[(size_t)rtok * os_ld + hv] = qs;
            const float inv = 1.0f / qs;
            uint32_t pk = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j)
              pk |= ((uint32_t)(int)rintf(fminf(fmaxf(rv[j] * inv, -127.0f), 127.0f)) & 0xFFu) << (8 * j);
            *(uint32_t*)(oq + (size_t)rtok * oq_pitch + (size_t)hv * RU_V + 4 * rl) = pk;
          }
          lds_barrier();             // srot is reused by the next block of tokens
        }
      }
      if ((NORM == 1 || NORM == 2) && oq) {
        const float ov = bf2f(ob);
        float mv = (half == 0) ? fabsf(ov) : 0.0f;
        mv = fmaxf(mv, r4d_xor_lane<16>(mv)); mv = fmaxf(mv, r4d_xor_lane<8>(mv));
        mv = fmaxf(mv, r4d_xor_lane<4>(mv));  mv = fmaxf(mv, r4d_xor_lane<2>(mv));
        mv = fmaxf(mv, r4d_xor_lane<1>(mv));
        if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = mv;
        lds_barrier();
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
            code = (unsigned char)(__builtin_amdgcn_cvt_pk_fp8_f32(cv, cv, 0, false) & 0xff);
          }
          oq[(size_t)tok * oq_pitch + (size_t)hv * RU_V + row] = code;
        }
        lds_barrier();               // wsum is reused by the next token
      }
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
  // r4d_fwht_wave<128> in one wave (wave 0 the even head, wave 1 the odd), the amax over the pair,
  // then that quantiser's amax / 127 scale and round-to-nearest-even, so the bytes are its over
  // `o`. The arrival is router_gemm_topk_scatter_kernel's idiom: every store made visible
  // device-wide before the arrival is published, and the workgroup completing the count resets
  // it for the next launch and acquires its partner's rows. Every workgroup of a sequence takes
  // the same early returns above, so a pair's two arrive or neither does.
  if constexpr (NORM == 4) {
    if (oq) {
      __shared__ unsigned int s_pair;
      __threadfence();
      __syncthreads();
      unsigned int* const pc = cv.ctr + kRuPairCtr + (size_t)n * (H / 2) + (hv >> 1);
      if (tid == 0)
        s_pair = __hip_atomic_fetch_add(pc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
      lds_barrier();
      if (s_pair == 1u) {
        if (tid == 0) __hip_atomic_store(pc, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __threadfence();
        const int hp = hv & ~1, pw = tid >> 5, pl = tid & 31;
        for (int t = 0; t < T; ++t) {
          const int tok = bos + t;
          float rv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
          if (tid < 64) {
            const uint2 u = *(const uint2*)(o + ((size_t)tok * H + hp + pw) * RU_V + 4 * pl);
            rv[0] = bf2f((unsigned short)(u.x & 0xFFFFu));
            rv[1] = bf2f((unsigned short)(u.x >> 16));
            rv[2] = bf2f((unsigned short)(u.y & 0xFFFFu));
            rv[3] = bf2f((unsigned short)(u.y >> 16));
            r4d_fwht_wave<128>(rv, pl);
            float m = fmaxf(fmaxf(fabsf(rv[0]), fabsf(rv[1])), fmaxf(fabsf(rv[2]), fabsf(rv[3])));
            m = r4d_wave_max(m);
            if (pl == 0) wsum[pw] = m;
          }
          lds_barrier();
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
          lds_barrier();             // wsum is reused by the next token
        }
      }
    }
  }

  if constexpr (kVsFused) {
    __shared__ unsigned int s_vs_arr;
    __threadfence();
    __syncthreads();
    unsigned int* const vc = cv.ctr + kRuPairCtr + (size_t)n * H + hv;
    if (tid == 0)
      s_vs_arr = __hip_atomic_fetch_add(vc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    lds_barrier();
    if (s_vs_arr == (unsigned)(VS - 1)) {
      if (tid == 0) {
        __hip_atomic_store(vc, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (ANC && RU_ANC_MARK) {
          fb0[RU_MARK_OFF] = (ST)1.0f;
          fb[RU_MARK_OFF]  = (ST)2.0f;
          fb2[RU_MARK_OFF] = (ST)3.0f;
        }
      }
      /* Invalidate K$ as well as L0/L1: vs_base[RU_V + i] is wave-uniform on a reused scratch
       * buffer across GDN layers, and plain __ATOMIC_ACQUIRE does not invalidate gfx12 K$. */
      r4d_chain_acquire(true);
      for (int t = 0; t < T; ++t) {
        const int tok = bos + t;
        const int tb = t % RB;
        const float* const vs_base = (const float*)(cv.ctr + 4096u)
                                   + ((size_t)(n * H + hv) * RU_CVT + t) * (RU_V + 8);
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += vs_base[RU_V + i];
        const float sc = __frsqrt_rn(tot * (1.0f / RU_V) + neps);
        for (int r = tid; r < RU_V; r += THR) {
          const unsigned short zr = zg[(size_t)tok * zg_pitch + (size_t)hv * RU_V + r];
          const unsigned short ob = f2bf(vs_base[r] * (sc * nw[r] * ru_act(bf2f(zr), nact)));
          o[((size_t)tok * H + hv) * RU_V + r] = ob;
          if (oq) srot[tb * RU_V + r] = ob;
        }
        if (oq && (tb == RB - 1 || t == T - 1)) {
          lds_barrier();
          const int rw = tid >> 5, rl = tid & 31;
          if (rw <= tb) {
            const int rtok = tok - tb + rw;
            const uint2 rr = *(const uint2*)(srot + rw * RU_V + 4 * rl);
            float rv[4] = { bf2f((unsigned short)(rr.x & 0xFFFFu)), bf2f((unsigned short)(rr.x >> 16)),
                            bf2f((unsigned short)(rr.y & 0xFFFFu)), bf2f((unsigned short)(rr.y >> 16)) };
            r4d_fwht_wave<128>(rv, rl);
            float m = fmaxf(fmaxf(fabsf(rv[0]), fabsf(rv[1])), fmaxf(fabsf(rv[2]), fabsf(rv[3])));
            m = r4d_wave_max(m);
            const float qs = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
            if (rl == 0) os[(size_t)rtok * os_ld + hv] = qs;
            const float inv = 1.0f / qs;
            uint32_t pk = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j)
              pk |= ((uint32_t)(int)rintf(fminf(fmaxf(rv[j] * inv, -127.0f), 127.0f)) & 0xFFu) << (8 * j);
            *(uint32_t*)(oq + (size_t)rtok * oq_pitch + (size_t)hv * RU_V + 4 * rl) = pk;
          }
          lds_barrier();
        }
      }
    }
  }

  if constexpr (CV) {
    // The last arriving reader rewrites the key head's q and k channels. The count was taken
    // before the token loop, hiding its latency.
    if (QG > 1) {
      if (tid == 0) {
        cvlast = arrived == (unsigned)(QG - 1);
        if (cvlast)
          __hip_atomic_store(cv.ctr + (size_t)n * Hg + hk, 0u, __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_AGENT);
      }
      lds_barrier();
      if (!cvlast) return;
    }
#pragma unroll
    for (int qi = 0; qi < VS; ++qi) {
      const int qch = tid + qi * THR;
      unsigned short rh[CS], rx[CVT];
      rh[0] = 0;                                  /* never read: the oldest entry is shifted out */
#pragma unroll
      for (int i = 1; i < CS; ++i) rh[i] = cvh[(i - 1) * (2 * RU_K) + qch];
#pragma unroll
      for (int t = 0; t < CVT; ++t)
        rx[t] = t < T ? cvh[(CS - 1 + t) * (2 * RU_K) + qch] : (unsigned short)0;
      ru_conv_rewrite<CVT>(spa[qi], rh, rx, T, cv.cs_tok);
    }
  }
}

// The kernel around the body, whose workgroups return where their work ends: CH `r4dchain` is the
// chained form (r4d_chain.h), every workgroup waiting before its first read and adding once after
// its last write.
template <int ABF16, int NORM, int VS, int NT, int ANC, int STG, int SDT, int CV, class CH,
          int TREE = 0>
__global__ __launch_bounds__(RU_V / VS * 2) __attribute__((amdgpu_waves_per_eu(1, 6)))
void r4d_gdn_recurrent_update_kernel(RU_PARAMS)
{
  if (CH::on) r4d_chain_wait();
  ru_update_body<ABF16, NORM, VS, NT, ANC, STG, SDT, CV, TREE>(
      q, k, v, av, bv, ab_stride, A_log, dt_bias, state, st_slot, st_head, o, oq, os, oq_pitch,
      os_ld, cu, sidx, sidx_stride, sidx_width, naccept, zg, zg_pitch, nw, neps, nact, H, Hg,
      scale, sp_thr, cv);
  if (CH::on) r4d_chain_done();
}
#undef RU_PARAMS

// Non-temporal hint on the state load and store (TH_LOAD_NT / TH_STORE_NT): no result changes;
// chosen per launch because its cost and saving land in different kernels. In isolation it makes
// this kernel 43.8% slower (DRAM-write bound), but no state survives the 64 MB last-level cache
// within a step, so the hint only decides who pays for the write-back, and it saves the following
// GEMMs more (about -140 us on the tiled GEMM vs +25 us here under anchor state).
//
// Anchor state: one state per sequence with the accepted prefix replayed onto it. The caller's
// prefill path must zero state slot sidx[n][1] for every sequence it writes. Off (per_candidate),
// every candidate writes its own slot, matching vLLM's Triton path. A radiance caller declares the
// form as the op's `state_form` (ru_state_form); the raw C entry, which vLLM's radiance_gdn.py
// calls, has no op parameters and reads RADIANCE_GDN_ANCHOR, as that caller does.
static bool ru_anchor() {
  static const bool v = [] {
    const char* e = getenv("RADIANCE_GDN_ANCHOR");
    return e && e[0] == '1';
  }();
  return v;
}

// STG: the q/k l2 scales are computed once per head and shared by the 128 v rows (bit-identical to
// per row). Folding the scales into the reductions instead is slower and moves about one output in
// 600 by a bf16 ULP.
//
// Flood size (MB of state a launch writes) up to which the non-temporal hint is used. It wins when
// the state would otherwise stay in the last-level cache and become the next GEMM's write-back
// (6.3 MB at one sequence: ~3% of a step) and loses when nothing survives anyway (50 MB at eight:
// ~2% slower). The threshold leaves cache room for the streaming weights. Under anchor state the
// hint nets about -100 us a step; under per-candidate state the flood is ~8x larger.
#define RU_NT_MB 16

// `oq_i8` picks the folded quantiser's codes: E4M3 (0) or int8 (1); see the kernel's epilogue.
static int ru_update_launch(
    const void* q, const void* k, const void* v, const void* a, const void* b,
    long ab_stride, int ab_is_bf16, const void* A_log, const void* dt_bias, void* state,
    long state_slot_stride, long state_head_stride, void* o, void* oq, void* os,
    long oq_pitch, long os_ld, const void* cu,
    const void* ssm_state_indices, long indices_stride, int indices_width, const void* num_accepted,
    const void* z_gate, long z_pitch, const void* norm_weight, float norm_eps, int norm_act,
    int N, int H, int Hg, int K, int V, float scale, float softplus_thr, int state_fp16,
    void* stream, int oq_i8, bool anc)
{
  if (K != RU_K || V != RU_V) return -1;
  if (H % Hg) return -2;
  if (indices_width < 1) return -4;
  const int nm0 = (z_gate && norm_weight) ? 1 : 0;
  // Fill the GPU: split a head's v rows until there are at least WGTARGET workgroups, at most
  // four ways (64 threads, two waves).
  int vs = 1;
  if (!nm0) { const int want = (WGTARGET + N * H - 1) / (N * H);
              vs = want >= 4 ? 4 : (want >= 2 ? 2 : 1); }
  // The shift marker forbids splitting a head: with vs > 1 one workgroup could stamp this step's
  // marker before another read the previous one, and they would disagree on the page shift. The
  // wave count is the same either way.
  if (anc && RU_ANC_MARK) vs = 1;
  dim3 grid((unsigned)(N * H * vs)), blk(RU_V / vs * 2);
  // Every switch is a template parameter; the nested pick macros enumerate the instantiations.
#define RU_LAUNCH(AB, NM, VSC, NTC, ANCC, STGC, SDTC)                                         \
  hipLaunchKernelGGL((r4d_gdn_recurrent_update_kernel<AB, NM, VSC, NTC, ANCC, STGC, SDTC, 0,  \
                                                      R4dUnchained>),                         \
                     grid, blk, 0, (hipStream_t)stream,                                       \
                     (const unsigned short*)q, (const unsigned short*)k,                      \
                     (const unsigned short*)v, a, b, ab_stride,                               \
                     (const float*)A_log, (const float*)dt_bias,                              \
                     (ru_state<SDTC>::T*)state, state_slot_stride, state_head_stride,         \
                     (unsigned short*)o, (unsigned char*)oq, (float*)os, oq_pitch, os_ld,    \
                     (const int*)cu, (const int*)ssm_state_indices,                          \
                     indices_stride, indices_width, (const int*)num_accepted,                 \
                     (const unsigned short*)z_gate, z_pitch, (const float*)norm_weight, norm_eps,      \
                     norm_act, H, Hg, scale, softplus_thr, RuConv{})
#define RU_PICKV(AB, NTC, ANCC, SDTC)                                                         \
  do { if (vs == 4)      RU_LAUNCH(AB, 0, 4, NTC, ANCC, 0, SDTC);                             \
       else if (vs == 2) RU_LAUNCH(AB, 0, 2, NTC, ANCC, 0, SDTC);                             \
       else              RU_LAUNCH(AB, 0, 1, NTC, ANCC, 0, SDTC); } while (0)
#define RU_PICKNM(AB, NTC, ANCC, SDTC)                                                        \
  do { if (oq_i8) RU_LAUNCH(AB, 2, 1, NTC, ANCC, 0, SDTC);                                    \
       else       RU_LAUNCH(AB, 1, 1, NTC, ANCC, 0, SDTC); } while (0)
#define RU_PICKAB(NTC, ANCC, SDTC)                                                            \
  do { if (ab_is_bf16) { if (nm0) RU_PICKNM(1, NTC, ANCC, SDTC);                              \
                         else     RU_PICKV(1, NTC, ANCC, SDTC); }                             \
       else            { if (nm0) RU_PICKNM(0, NTC, ANCC, SDTC);                              \
                         else     RU_PICKV(0, NTC, ANCC, SDTC); } } while (0)
#define RU_PICKNT(ANCC, SDTC)                                                                 \
  do { if (nt) RU_PICKAB(1, ANCC, SDTC); else RU_PICKAB(0, ANCC, SDTC); } while (0)
#define RU_PICKANC(SDTC)                                                                      \
  do { if (anc) RU_PICKNT(1, SDTC); else RU_PICKNT(0, SDTC); } while (0)

  // The staged path (STG) is instantiated only for the decode shape: bf16 a/b, no fused row norm,
  // VS 1. Everything else uses the per-row path (STG 0).
  const int sdt = state_fp16 ? 1 : 0;
  // Bytes of state this launch writes: one slot per sequence under the anchor, one per candidate
  // without it.
  const long slots_written = anc ? 1 : (long)indices_width;
  const long flood = (long)N * slots_written * state_slot_stride * (sdt ? 2 : 4);
  const bool nt = flood <= (long)RU_NT_MB * 1024 * 1024;
  // Anchor bounds: six columns are addressed (three anchor, three factor), and the factor block
  // (indices_stride tokens of RU_FSTR) must fit in one head's slice of a slot. Keep these before
  // the staged path, which returns early and is the shipped anchor path.
  if (anc && (indices_stride < 6 || indices_width < 6 ||
              indices_stride > RU_TMAX || indices_width > RU_TMAX)) return -4;
  if (anc && (long)RU_MARK_OFF + (RU_ANC_MARK ? 1 : 0) > state_head_stride) return -3;
  if (ab_is_bf16 && !nm0 && vs == 1 && indices_stride <= RU_TMAX) {
#define RU_PICKSTG2(ANCC, SDTC)                                                               \
  do { if (nt) RU_LAUNCH(1, 0, 1, 1, ANCC, 1, SDTC);                                          \
       else    RU_LAUNCH(1, 0, 1, 0, ANCC, 1, SDTC); } while (0)
#define RU_PICKSTG(SDTC) do { if (anc) RU_PICKSTG2(1, SDTC); else RU_PICKSTG2(0, SDTC); } while (0)
    if (sdt) RU_PICKSTG(1); else RU_PICKSTG(0);
#undef RU_PICKSTG
#undef RU_PICKSTG2
    return (int)hipGetLastError();
  }
  if (sdt) RU_PICKANC(1); else RU_PICKANC(0);
#undef RU_PICKANC
#undef RU_PICKNT
#undef RU_PICKAB
#undef RU_PICKNM
#undef RU_PICKV
#undef RU_LAUNCH
  return (int)hipGetLastError();
}

extern "C" int r4d_gdn_recurrent_update_k128_v128_bf16_fp32state(
    const void* q, const void* k, const void* v, const void* a, const void* b,
    long ab_stride, int ab_is_bf16, const void* A_log, const void* dt_bias, void* state,
    long state_slot_stride, long state_head_stride, void* o, void* oq, void* os,
    long oq_pitch, long os_ld, const void* cu,
    const void* ssm_state_indices, long indices_stride, const void* num_accepted,
    const void* z_gate, long z_pitch, const void* norm_weight, float norm_eps, int norm_act,
    int N, int H, int Hg, int K, int V, float scale, float softplus_thr, int state_fp16,
    void* stream)
{
  return ru_update_launch(q, k, v, a, b, ab_stride, ab_is_bf16, A_log, dt_bias, state,
                          state_slot_stride, state_head_stride, o, oq, os, oq_pitch, os_ld, cu,
                          ssm_state_indices, indices_stride,
                          indices_stride > 0 ? (int)indices_stride : 1, num_accepted, z_gate,
                          z_pitch, norm_weight, norm_eps, norm_act, N, H, Hg, K, V, scale,
                          softplus_thr, state_fp16, stream, 0, ru_anchor());
}

// ============================================================== the folded convolution

// Arrival counters for the folded convolution: one block per (stream, output), zeroed once and
// reset by the last arriver of each group. As with split_ctr in r4d_gemm_i8a8.hip, launches
// sharing a block must not overlap: different streams get different blocks, and launches on one
// stream sharing an output are ordered by their dependency.
constexpr unsigned kMaxConvCtr = 4096;
static_assert(kRuPairCtr * 2 == kMaxConvCtr, "the pairs' counters are the block's upper half");
constexpr size_t kRuVsScratchFloats = 64u * RU_CVT * (RU_V + 8);

static unsigned int* ru_conv_ctr(RadStream s, const void* out) {
  return r4d::keyed_block(r4d::Keyed::GdnConv, s, out,
                          ((size_t)kMaxConvCtr + kRuVsScratchFloats) * sizeof(unsigned int));
}

// The recurrent update with gdn_conv_update folded in, decode shape only (bf16 a/b, fused row
// norm, one workgroup per (sequence, value head)). State contract, non-temporal choice and
// factor-block bounds are as in ru_update_launch. `w_f32` is the conv weight's type. `oq_i8`:
// E4M3 codes (0), int8 (1), had_quant_act_i8g's rotated int8 (2), or those at IQ8R's one scale
// per 256 columns (3). `chain`: the chained form (r4d_chain.h); the launch is the op's only one.
static int ru_conv_recurrent_launch(const RuConv& cv, const void* a, const void* b, long ab_stride,
                                    const void* A_log, const void* dt_bias, void* state,
                                    long st_slot, long st_head, void* o, void* oq, void* os,
                                    long oq_pitch, long os_ld, const void* cu, const void* sidx,
                                    long sidx_stride, int sidx_width, const void* nacc, const void* z,
                                    long z_pitch, const void* nw, float neps, int nact, int N,
                                    int H, int Hg, float scale, float thr, int state_fp16,
                                    RadStream stream, int oq_i8, bool anc, bool w_f32,
                                    bool chain) {
  if (sidx_width < 1) return RAD_E_SHAPE;
  if (anc && (sidx_stride < 6 || sidx_width < 6)) return RAD_E_SHAPE;
  if (anc && (long)RU_MARK_OFF + (RU_ANC_MARK ? 1 : 0) > st_head) return RAD_E_SHAPE;
  const int sdt = state_fp16 ? 1 : 0;
  const long slots_written = anc ? 1 : (long)sidx_width;
  const long flood = (long)N * slots_written * st_slot * (sdt ? 2 : 4);
  const bool nt = flood <= (long)RU_NT_MB * 1024 * 1024;
  if (oq_i8 == 2 && anc && !w_f32 && !sdt && N * H <= 8) {
    constexpr int vs = 2;
    const dim3 vgrid((unsigned)(N * H * vs)), vblk((unsigned)(RU_V / vs * 2));
#define RC_VS_CH(VSC, NTC, CH_)                                                                \
    hipLaunchKernelGGL((r4d_gdn_recurrent_update_kernel<1, 3, VSC, NTC, 1, 0, 0, 1, CH_>),     \
                       vgrid, vblk, 0, (hipStream_t)stream, nullptr, nullptr, nullptr, a, b,   \
                       ab_stride, (const float*)A_log, (const float*)dt_bias,                  \
                       (float*)state, st_slot, st_head, (unsigned short*)o,                    \
                       (unsigned char*)oq, (float*)os, oq_pitch, os_ld, (const int*)cu,        \
                       (const int*)sidx, sidx_stride, sidx_width, (const int*)nacc,            \
                       (const unsigned short*)z, z_pitch, (const float*)nw, neps, nact, H,     \
                       Hg, scale, thr, cv)
#define RC_VS_NT(VSC, NTC)                                                                     \
    do { if (chain) RC_VS_CH(VSC, NTC, r4dchain);                                              \
         else       RC_VS_CH(VSC, NTC, R4dUnchained); } while (0)
    if (nt) RC_VS_NT(2, 1);
    else    RC_VS_NT(2, 0);
#undef RC_VS_NT
#undef RC_VS_CH
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
  }
  const dim3 grid((unsigned)(N * H)), blk(RU_V * 2);
#define RC_LAUNCH(NTC, ANCC, SDTC, CVC)                                                       \
  do { if (oq_i8 == 3) RC_LAUNCH_NM(4, NTC, ANCC, SDTC, CVC);                                  \
       else if (oq_i8 == 2) RC_LAUNCH_NM(3, NTC, ANCC, SDTC, CVC);                             \
       else if (oq_i8) RC_LAUNCH_NM(2, NTC, ANCC, SDTC, CVC);                                  \
       else            RC_LAUNCH_NM(1, NTC, ANCC, SDTC, CVC); } while (0)
#define RC_LAUNCH_NM(NM, NTC, ANCC, SDTC, CVC)                                                \
  do { if (chain) RC_LAUNCH_CH(NM, NTC, ANCC, SDTC, CVC, r4dchain);                            \
       else       RC_LAUNCH_CH(NM, NTC, ANCC, SDTC, CVC, R4dUnchained); } while (0)
#define RC_LAUNCH_CH(NM, NTC, ANCC, SDTC, CVC, CH_)                                           \
  hipLaunchKernelGGL((r4d_gdn_recurrent_update_kernel<1, NM, 1, NTC, ANCC, 0, SDTC, CVC, CH_>), \
                     grid, blk, 0, (hipStream_t)stream, nullptr, nullptr, nullptr, a, b,       \
                     ab_stride, (const float*)A_log, (const float*)dt_bias,                    \
                     (ru_state<SDTC>::T*)state, st_slot, st_head, (unsigned short*)o,          \
                     (unsigned char*)oq, (float*)os, oq_pitch, os_ld, (const int*)cu,          \
                     (const int*)sidx, sidx_stride, sidx_width, (const int*)nacc,              \
                     (const unsigned short*)z, z_pitch, (const float*)nw, neps, nact, H, Hg,   \
                     scale, thr, cv)
#define RC_PICKNT(ANCC, SDTC, CVC) \
  do { if (nt) RC_LAUNCH(1, ANCC, SDTC, CVC); else RC_LAUNCH(0, ANCC, SDTC, CVC); } while (0)
#define RC_PICKANC(SDTC, CVC) \
  do { if (anc) RC_PICKNT(1, SDTC, CVC); else RC_PICKNT(0, SDTC, CVC); } while (0)
#define RC_PICKSDT(CVC) \
  do { if (sdt) RC_PICKANC(1, CVC); else RC_PICKANC(0, CVC); } while (0)
  if (w_f32) RC_PICKSDT(2); else RC_PICKSDT(1);
#undef RC_PICKSDT
#undef RC_PICKANC
#undef RC_PICKNT
#undef RC_LAUNCH
#undef RC_LAUNCH_NM
#undef RC_LAUNCH_CH
  return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

// The same over a tree verify (TREE): anchor form and bf16 conv weights only, up to RU_TMAX rows a
// sequence. `cv.par` is the step's parents; `oq_i8` and `chain` as in ru_conv_recurrent_launch.
static int ru_conv_recurrent_tree_launch(const RuConv& cv, const void* a, const void* b,
                                         long ab_stride, const void* A_log, const void* dt_bias,
                                         void* state, long st_slot, long st_head, void* o,
                                         void* oq, void* os, long oq_pitch, long os_ld,
                                         const void* cu, const void* sidx, long sidx_stride,
                                         int sidx_width, const void* nacc, const void* z,
                                         long z_pitch, const void* nw, float neps, int nact, int N,
                                         int H, int Hg, float scale, float thr, int state_fp16,
                                         RadStream stream, int oq_i8, bool chain) {
  if (sidx_stride < 6 || sidx_width < 6) return RAD_E_SHAPE;
  if ((long)RU_MARK_OFF + (RU_ANC_MARK ? 1 : 0) > st_head) return RAD_E_SHAPE;
  const int sdt = state_fp16 ? 1 : 0;
  const long flood = (long)N * st_slot * (sdt ? 2 : 4);
  const bool nt = flood <= (long)RU_NT_MB * 1024 * 1024;
  const dim3 grid((unsigned)(N * H)), blk(RU_V * 2);
#define RT_LAUNCH_CH(NM, NTC, SDTC, CH_)                                                      \
  hipLaunchKernelGGL((r4d_gdn_recurrent_update_kernel<1, NM, 1, NTC, 1, 0, SDTC, 1, CH_, 1>), \
                     grid, blk, 0, (hipStream_t)stream, nullptr, nullptr, nullptr, a, b,       \
                     ab_stride, (const float*)A_log, (const float*)dt_bias,                    \
                     (ru_state<SDTC>::T*)state, st_slot, st_head, (unsigned short*)o,          \
                     (unsigned char*)oq, (float*)os, oq_pitch, os_ld, (const int*)cu,          \
                     (const int*)sidx, sidx_stride, sidx_width, (const int*)nacc,              \
                     (const unsigned short*)z, z_pitch, (const float*)nw, neps, nact, H, Hg,   \
                     scale, thr, cv)
#define RT_LAUNCH(NM, NTC, SDTC)                                                              \
  do { if (chain) RT_LAUNCH_CH(NM, NTC, SDTC, r4dchain);                                       \
       else       RT_LAUNCH_CH(NM, NTC, SDTC, R4dUnchained); } while (0)
#define RT_PICKNM(NTC, SDTC)                                                                  \
  do { if (oq_i8 == 3) RT_LAUNCH(4, NTC, SDTC);                                               \
       else if (oq_i8 == 2) RT_LAUNCH(3, NTC, SDTC);                                          \
       else if (oq_i8) RT_LAUNCH(2, NTC, SDTC);                                               \
       else            RT_LAUNCH(1, NTC, SDTC); } while (0)
#define RT_PICKNT(SDTC) do { if (nt) RT_PICKNM(1, SDTC); else RT_PICKNM(0, SDTC); } while (0)
  if (sdt) RT_PICKNT(1); else RT_PICKNT(0);
#undef RT_PICKNT
#undef RT_PICKNM
#undef RT_LAUNCH
#undef RT_LAUNCH_CH
  return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

// ============================================================== the plugin ABI entry points
// Shared operand helpers: r4d_gdn_args.h. Operand enums use an OPD_ prefix because RU_K and RU_V
// are kernel constants.
/* ------------------------------------------------------------------ recurrent update */

enum { OPD_RU_Q = 0, OPD_RU_K, OPD_RU_V, OPD_RU_A, OPD_RU_B, OPD_RU_ALOG, OPD_RU_DTB, OPD_RU_STATE, OPD_RU_SIDX, OPD_RU_NACC, OPD_RU_CU,
       OPD_RU_Z, OPD_RU_NORMW, OPD_RU_O, OPD_RU_OQ, OPD_RU_OS };

/* The op's `state_form`: 1 for anchor, 0 for per_candidate (also the default), -1 for a form this
 * kernel does not implement. The pool behind `state` was sized for the declared form. */
static int ru_state_form(const RadArgs* a) {
    const char* sf = r4d_gets(a, "state_form");
    if (!sf || std::strcmp(sf, "per_candidate") == 0) return 0;
    return std::strcmp(sf, "anchor") == 0 ? 1 : -1;
}

extern "C" int r4d_rad_gdn_recurrent_update(const RadArgs* a, RadStream s) {
    if (gdn_dims_ok() != RAD_OK) return R4D_NO(RAD_E_SHAPE);
    const RadTensor* q     = r4d_opt(a, OPD_RU_Q);
    const RadTensor* k     = r4d_opt(a, OPD_RU_K);
    const RadTensor* v     = r4d_opt(a, OPD_RU_V);
    const RadTensor* ta    = r4d_opt(a, OPD_RU_A);
    const RadTensor* tb    = r4d_opt(a, OPD_RU_B);
    const RadTensor* alog  = r4d_opt(a, OPD_RU_ALOG);
    const RadTensor* dtb   = r4d_opt(a, OPD_RU_DTB);
    const RadTensor* state = r4d_opt(a, OPD_RU_STATE);
    const RadTensor* sidx  = r4d_opt(a, OPD_RU_SIDX);
    const RadTensor* nacc  = r4d_opt(a, OPD_RU_NACC);
    const RadTensor* cu    = r4d_opt(a, OPD_RU_CU);
    const RadTensor* z     = r4d_opt(a, OPD_RU_Z);
    const RadTensor* nw    = r4d_opt(a, OPD_RU_NORMW);
    const RadTensor* o     = r4d_opt(a, OPD_RU_O);
    const RadTensor* oq    = r4d_opt(a, OPD_RU_OQ);
    const RadTensor* os    = r4d_opt(a, OPD_RU_OS);
    if (!q || !k || !v || !ta || !tb || !alog || !dtb || !state || !sidx || !cu || !o)
        return R4D_NO(RAD_E_INVAL);
    if (q->rank != 3 || k->rank != 3 || v->rank != 3 || o->rank != 3) return R4D_NO(RAD_E_SHAPE);
    if (state->rank < 2 || sidx->rank < 1 || ta->rank != 2 || tb->rank != 2) return R4D_NO(RAD_E_SHAPE);

    /* N comes from cu (the kernel reads cu[n + 1] for every n in the grid); state_idx is checked
     * against it. */
    int N = 0;
    int rc = seqs_of(cu, &N);
    if (rc != RAD_OK) return rc;
    if (sidx->shape[0] != N) return R4D_NO(RAD_E_SHAPE);
    R4D_DT(sidx, RAD_I32);
    R4D_DT(nacc, RAD_I32);
    const int sidx_w = sidx->rank >= 2 ? (int)sidx->shape[1] : 1;
    if (sidx_w < 1) return R4D_NO(RAD_E_SHAPE);

    const long long ab_stride = r4d_row_pitch(ta);
    if (ab_stride < 0 || r4d_row_pitch(tb) != ab_stride) return R4D_NO(RAD_E_STRIDE);
    if (!r4d_contig(q) || !r4d_contig(k) || !r4d_contig(v) || !r4d_contig(o))
        return R4D_NO(RAD_E_STRIDE);

    const long long Hg = q->shape[1];
    const long long K  = q->shape[2];
    const long long H  = v->shape[1];
    const long long V  = v->shape[2];
    if (H == 0 || Hg == 0 || H % Hg) return R4D_NO(RAD_E_SHAPE);

    const int anc = ru_state_form(a);
    if (anc < 0) return R4D_NO(RAD_E_UNSUPPORTED);

    const float scale = (float)r4d_getf(a, "scale", 1.0);
    const float thr   = (float)r4d_getf(a, "softplus_thr", 20.0);
    /* Folded gated norm parameters. */
    const float neps  = (float)r4d_getf(a, "eps", 0.0);
    const int   nact  = r4d_act_code(a, "act", "norm_act", 0);
    if (nact < 0) return R4D_NO(RAD_E_INVAL);
    /* The l2 norm epsilon is compiled in, as in r4d_rad_gdn_conv_prep. */
    if ((float)r4d_getf(a, "l2_eps", 1e-6) != 1e-6f) return R4D_NO(RAD_E_UNSUPPORTED);
    /* State width from the cache's dtype, as in the chunk scan. */
    const int   sfp16 = state->dtype == RAD_F16;
    const int   ab_is_bf16 = (ta->dtype == RAD_BF16) ? 1 : 0;
    if (tb->dtype != ta->dtype) return R4D_NO(RAD_E_DTYPE);
    /* Optional n_head_v must agree with the value tensor. */
    const long long nhv = r4d_geti_or(a, "n_head_v", 0);
    if (nhv > 0 && nhv != H) return R4D_NO(RAD_E_SHAPE);

    /* bf16 q/k/v/out/z; f32 or f16 state; fp32 A_log, dt_bias and norm weight. */
    R4D_DT(q, RAD_BF16); R4D_DT(k, RAD_BF16); R4D_DT(v, RAD_BF16); R4D_DT(o, RAD_BF16);
    R4D_DT(z, RAD_BF16);
    if (state->dtype != RAD_F32 && state->dtype != RAD_F16) return R4D_NO(RAD_E_DTYPE);
    R4D_DT(alog, RAD_F32); R4D_DT(dtb, RAD_F32); R4D_DT(nw, RAD_F32);

    /* The folded quantiser needs oq and os together, and the fused norm: without it a head's rows
     * may be split across workgroups (VS > 1), and a group amax cannot span workgroups. */
    if ((oq != nullptr) != (os != nullptr)) return R4D_NO(RAD_E_INVAL);
    if (oq) {
        if (!z || !nw) return R4D_NO(RAD_E_UNSUPPORTED);
        if (V != 128) return R4D_NO(RAD_E_SHAPE);
        if (oq->dtype != RAD_F8E4M3 && oq->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
        R4D_DT(os, RAD_F32);
        if (!r4d_contig(oq)) return R4D_NO(RAD_E_STRIDE);
    }

    /* z may be a column view of the fused in-projection: tokens are z_row
     * elements apart, not H*V. */
    const long long z_row = z ? gn_row_pitch(z, H * V) : 0;
    if (z && z_row < 0) return R4D_NO(RAD_E_STRIDE);

    /* Slot and head strides come from the tensor, so a cache with padded slots is served too
     * (see the header); the engine's own state cache is dense ([n_states, H, V, K] per layer). */
    return R4D_RAW(ru_update_launch(
        q->data, k->data, v->data, ta->data, tb->data, (long)ab_stride, ab_is_bf16,
        alog->data, dtb->data, state->data,
        (long)state->stride[0], (long)state->stride[1],
        o->data, oq ? oq->data : nullptr, os ? os->data : nullptr,
        oq ? (long)r4d_row_pitch(oq) : 0, os ? (long)r4d_row_pitch(os) : 0,
        cu->data, sidx->data, (long)sidx->stride[0], sidx_w,
        nacc ? nacc->data : nullptr, z ? z->data : nullptr, (long)z_row,
        nw ? nw->data : nullptr,
        neps, nact, N, (int)H, (int)Hg, (int)K, (int)V, scale, thr, sfp16, s,
        oq && oq->dtype == RAD_I8 ? 1 : 0, anc != 0));
}


/* ------------------------------------------------------------------ conv + recurrent update */

/* gdn_conv_update's inputs, then gdn_recurrent_update's minus q, k and v (never materialised).
 * Inputs first, outputs last (docs/OPS.md). */
enum { OPD_CR_X = 0, OPD_CR_CW, OPD_CR_CB, OPD_CR_CSTATE, OPD_CR_CIDX, OPD_CR_A, OPD_CR_B,
       OPD_CR_ALOG, OPD_CR_DTB, OPD_CR_STATE, OPD_CR_SIDX, OPD_CR_NACC, OPD_CR_CU, OPD_CR_Z,
       OPD_CR_NORMW, OPD_CR_O, OPD_CR_OQ, OPD_CR_OS, OPD_CR_PAR };

/* `had`: gdn_conv_recurrent_update_had, whose codes are had_quant_act_i8g's over `o` (required).
 * `tree`: the `_tree` forms, whose last operand is the step's parents (RadBatch::spec_parent). */
static int gdn_conv_recurrent_entry(const RadArgs* a, RadStream s, bool had, bool tree = false) {
    if (gdn_dims_ok() != RAD_OK) return R4D_NO(RAD_E_SHAPE);
    const RadTensor* x     = r4d_opt(a, OPD_CR_X);
    const RadTensor* cw    = r4d_opt(a, OPD_CR_CW);
    const RadTensor* cb    = r4d_opt(a, OPD_CR_CB);
    const RadTensor* cst   = r4d_opt(a, OPD_CR_CSTATE);
    const RadTensor* cidx  = r4d_opt(a, OPD_CR_CIDX);
    const RadTensor* ta    = r4d_opt(a, OPD_CR_A);
    const RadTensor* tb    = r4d_opt(a, OPD_CR_B);
    const RadTensor* alog  = r4d_opt(a, OPD_CR_ALOG);
    const RadTensor* dtb   = r4d_opt(a, OPD_CR_DTB);
    const RadTensor* state = r4d_opt(a, OPD_CR_STATE);
    const RadTensor* sidx  = r4d_opt(a, OPD_CR_SIDX);
    const RadTensor* nacc  = r4d_opt(a, OPD_CR_NACC);
    const RadTensor* cu    = r4d_opt(a, OPD_CR_CU);
    const RadTensor* z     = r4d_opt(a, OPD_CR_Z);
    const RadTensor* nw    = r4d_opt(a, OPD_CR_NORMW);
    const RadTensor* o     = r4d_opt(a, OPD_CR_O);
    const RadTensor* oq    = r4d_opt(a, OPD_CR_OQ);
    const RadTensor* os    = r4d_opt(a, OPD_CR_OS);
    /* The row norm is required: the fold is the decode shape, one workgroup per (sequence, value
     * head). */
    if (!x || !cw || !cst || !cidx || !ta || !tb || !alog || !dtb || !state || !sidx || !cu ||
        !z || !nw || !o)
        return R4D_NO(RAD_E_INVAL);
    if ((oq != nullptr) != (os != nullptr)) return R4D_NO(RAD_E_INVAL);
    if (had && (!oq || oq->dtype != RAD_I8)) return R4D_NO(RAD_E_INVAL);
    if (x->rank != 2 || cst->rank != 3 || o->rank != 3 || ta->rank != 2 || tb->rank != 2)
        return R4D_NO(RAD_E_SHAPE);
    if (state->rank < 2 || sidx->rank < 1 || cidx->rank < 1) return R4D_NO(RAD_E_SHAPE);

    int N = 0;
    int rc = seqs_of(cu, &N);
    if (rc != RAD_OK) return rc;
    if (sidx->shape[0] != N) return R4D_NO(RAD_E_SHAPE);
    R4D_DT(sidx, RAD_I32);
    R4D_DT(nacc, RAD_I32);
    const int sidx_w = sidx->rank >= 2 ? (int)sidx->shape[1] : 1;
    if (sidx_w < 1) return R4D_NO(RAD_E_SHAPE);

    if (cidx->shape[0] < N) return R4D_NO(RAD_E_SHAPE);
    R4D_DT(cidx, RAD_I32);
    /* Head geometry from o ([tokens, H, V]) and x ([q | k | v] columns, 2 Hg K + H V wide). */
    const long long T  = o->shape[0];
    const long long H  = o->shape[1];
    const long long V  = o->shape[2];
    const long long K  = r4d_geti_or(a, "head_k", 0);
    if (K != RU_K || V != RU_V || r4d_geti_or(a, "head_v", 0) != RU_V) return R4D_NO(RAD_E_SHAPE);
    if (x->shape[0] != T) return R4D_NO(RAD_E_SHAPE);
    const long long conv_dim = x->shape[1];
    if (H <= 0 || conv_dim <= H * V || (conv_dim - H * V) % (2 * K)) return R4D_NO(RAD_E_SHAPE);
    const long long Hg = (conv_dim - H * V) / (2 * K);
    if (H % Hg) return R4D_NO(RAD_E_SHAPE);
    const long long nhv = r4d_geti_or(a, "n_head_v", 0);
    if (nhv > 0 && nhv != H) return R4D_NO(RAD_E_SHAPE);
    if ((long long)N * Hg > (long long)kMaxConvCtr) return R4D_NO(RAD_E_SHAPE);
    /* `group` 256 (the `_had` op alone): one scale per two value heads, whose arrival counters
     * share the block with the key heads'. */
    const long long qgrp = r4d_geti_or(a, "group", RU_V);
    const bool wide = had && qgrp == 2 * RU_V;
    if (qgrp != RU_V && !wide) return R4D_NO(RAD_E_UNSUPPORTED);
    if (wide && (H % 2 || (long long)N * Hg > (long long)kRuPairCtr ||
                 (long long)N * (H / 2) > (long long)kRuPairCtr))
        return R4D_NO(RAD_E_SHAPE);

    const long long xpitch = r4d_row_pitch(x);
    if (xpitch < 0) return R4D_NO(RAD_E_STRIDE);
    if (!r4d_contig(cw) || !r4d_contig(o)) return R4D_NO(RAD_E_STRIDE);
    const long long ab_stride = r4d_row_pitch(ta);
    if (ab_stride < 0 || r4d_row_pitch(tb) != ab_stride) return R4D_NO(RAD_E_STRIDE);

    R4D_DT(x, RAD_BF16); R4D_DT(cb, RAD_BF16); R4D_DT(cst, RAD_BF16);
    R4D_DT(ta, RAD_BF16); R4D_DT(tb, RAD_BF16); R4D_DT(o, RAD_BF16); R4D_DT(z, RAD_BF16);
    R4D_DT(alog, RAD_F32); R4D_DT(dtb, RAD_F32); R4D_DT(nw, RAD_F32);
    if (cw->dtype != RAD_BF16 && cw->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (state->dtype != RAD_F32 && state->dtype != RAD_F16) return R4D_NO(RAD_E_DTYPE);
    if (oq) {
        if (oq->dtype != RAD_F8E4M3 && oq->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
        R4D_DT(os, RAD_F32);
        if (!r4d_contig(oq)) return R4D_NO(RAD_E_STRIDE);
    }

    /* The conv cache holds up to mql = state_len_max - (width - 2) tokens per sequence, while
     * the fold's register window holds at most RU_CVT (or RU_TMAX for a tree). A deployment with
     * a deeper cache (e.g. --spec-ngram 8, state_len_max = 11, mql = 9) still runs the fold on
     * steps whose q_len fits RU_CVT; only q_len > limit (or an omitted q_len with mql > limit)
     * is unsupported. */
    if (r4d_geti_or(a, "conv_width", 0) != R4D_GDN_CONV_W) return R4D_NO(RAD_E_UNSUPPORTED);
    const long long mql = cst->shape[2] - (R4D_GDN_CONV_W - 2);
    const long long q_len = r4d_geti_or(a, "q_len", 0);
    const long long limit = tree ? RU_TMAX : RU_CVT;
    if (mql < 1) return R4D_NO(RAD_E_SHAPE);
    /* q_len may be the band ceiling (e.g. 8 when mql is 4 for max_spec=3), so the step's actual
     * query length cannot exceed min(q_len, mql). */
    const long long eff = (q_len > 0 && q_len < mql) ? q_len : mql;
    if (eff > limit) return R4D_NO(RAD_E_UNSUPPORTED);
    const RadTensor* par = tree ? r4d_opt(a, OPD_CR_PAR) : nullptr;
    if (tree) {
        if (!par || !par->data) return R4D_NO(RAD_E_INVAL);
        if (par->dtype != RAD_I32) return R4D_NO(RAD_E_DTYPE);
        if (r4d_numel(par) < T) return R4D_NO(RAD_E_SHAPE);
        /* The tree instances are compiled for bf16 conv weights alone. */
        if (cw->dtype != RAD_BF16) return R4D_NO(RAD_E_UNSUPPORTED);
    }

    /* The recurrent half's checks, as in r4d_rad_gdn_recurrent_update. */
    const int anc = ru_state_form(a);
    if (anc < 0) return R4D_NO(RAD_E_UNSUPPORTED);
    const float scale = (float)r4d_getf(a, "scale", 1.0);
    const float thr   = (float)r4d_getf(a, "softplus_thr", 20.0);
    const float neps  = (float)r4d_getf(a, "eps", 0.0);
    const int   nact  = r4d_act_code(a, "act", "norm_act", 0);
    if (nact < 0) return R4D_NO(RAD_E_INVAL);
    if ((float)r4d_getf(a, "l2_eps", 1e-6) != 1e-6f) return R4D_NO(RAD_E_UNSUPPORTED);
    const long long z_row = gn_row_pitch(z, H * V);
    if (z_row < 0) return R4D_NO(RAD_E_STRIDE);

    RuConv cv{};
    cv.x = (const unsigned short*)x->data;  cv.xpitch = (long)xpitch;
    cv.w = cw->data; cv.b = cb ? (const unsigned short*)cb->data : nullptr;
    cv.cs = (unsigned short*)cst->data;
    cv.cs_seq = (long)cst->stride[0]; cv.cs_dim = (long)cst->stride[1];
    cv.cs_tok = (long)cst->stride[2];
    cv.cidx = (const int*)cidx->data; cv.ci_stride = (long)cidx->stride[0];
    cv.ctr = ru_conv_ctr(s, o->data);
    if (!cv.ctr) return R4D_NO(RAD_E_NOMEM);

    if (tree) {
        if (anc != 1) return R4D_NO(RAD_E_UNSUPPORTED);
        cv.par = (const int*)par->data;
        return ru_conv_recurrent_tree_launch(
            cv, ta->data, tb->data, (long)ab_stride, alog->data, dtb->data, state->data,
            (long)state->stride[0], (long)state->stride[1], o->data, oq ? oq->data : nullptr,
            os ? os->data : nullptr, oq ? (long)r4d_row_pitch(oq) : 0,
            os ? (long)r4d_row_pitch(os) : 0, cu->data, sidx->data, (long)sidx->stride[0], sidx_w,
            nacc ? nacc->data : nullptr, z->data, (long)z_row, nw->data, neps, nact, N, (int)H,
            (int)Hg, scale, thr, state->dtype == RAD_F16 ? 1 : 0, s,
            wide ? 3 : had ? 2 : oq && oq->dtype == RAD_I8 ? 1 : 0,
            r4d_geti_or(a, "chain", 0) != 0);
    }
    return ru_conv_recurrent_launch(
        cv, ta->data, tb->data, (long)ab_stride, alog->data, dtb->data, state->data,
        (long)state->stride[0], (long)state->stride[1], o->data, oq ? oq->data : nullptr,
        os ? os->data : nullptr, oq ? (long)r4d_row_pitch(oq) : 0,
        os ? (long)r4d_row_pitch(os) : 0, cu->data, sidx->data, (long)sidx->stride[0], sidx_w,
        nacc ? nacc->data : nullptr, z->data, (long)z_row, nw->data, neps, nact, N, (int)H,
        (int)Hg, scale, thr, state->dtype == RAD_F16 ? 1 : 0, s,
        wide ? 3 : had ? 2 : oq && oq->dtype == RAD_I8 ? 1 : 0, anc != 0,
        cw->dtype == RAD_F32,
        r4d_geti_or(a, "chain", 0) != 0);
}

extern "C" int r4d_rad_gdn_conv_recurrent_update(const RadArgs* a, RadStream s) {
    return gdn_conv_recurrent_entry(a, s, false);
}

extern "C" int r4d_rad_gdn_conv_recurrent_update_had(const RadArgs* a, RadStream s) {
    return gdn_conv_recurrent_entry(a, s, true);
}

/* The fold over a tree verify (rad_drafter_tree): operand 18 is `spec_parent`. */
extern "C" int r4d_rad_gdn_conv_recurrent_update_tree(const RadArgs* a, RadStream s) {
    return gdn_conv_recurrent_entry(a, s, false, true);
}

extern "C" int r4d_rad_gdn_conv_recurrent_update_had_tree(const RadArgs* a, RadStream s) {
    return gdn_conv_recurrent_entry(a, s, true, true);
}
