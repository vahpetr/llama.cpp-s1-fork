// halo_gdn_recurrent_update_k128_v128_bf16_fp32state.hip -- the gated-delta-net recurrent state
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
#include "halo.h"
#include "halo_gdn_args.h"
#include "halo_common.h"
#include "halo_chain.h"       // bf16_to_f32 / f32_to_bf16, halo_xor_lane
#include "halo_gdn_conv_tap.h"
#include "halo_q8.h"         // the 8-bit codes the folded quantiser writes: E4M3 or int8
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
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
// Shipped instantiation: 207 VGPRs, 7 waves/SIMD, no spill, 384 B LDS (the gfx1201 numbers; the
// gfx1151 port keeps the same geometry -- the kernel is scalar per thread and carries no WMMA
// fragment, so no lane mapping changes across the two parts). At seven waves the serial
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

// A group's (decay, beta) as the two adjacent factor values the layout names.
//
// gfx1151: with an fp16 state cache these are two 16-bit stores at consecutive addresses, and
// LLVM's store merging fuses them into one dword built by `v_lshl_or_b32` on a 16-bit
// sub-register, which gfx11's encoding does not accept -- the whole unit then fails to compile
// ("Operand has incorrect register class"). Converting the pair as a vector packs it in one
// `v_cvt_pk_f16_f32`, the same round-to-nearest-even as the two stores, and the layout is
// unchanged: libr4d and libref read this block.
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

__device__ __forceinline__ float ru_softplus(float x, float thr) {
  if (x > thr) return x;
  return (x > 0.0f) ? (x + __logf(1.0f + __expf(-x))) : __logf(1.0f + __expf(x));
}

// a and b are a chunk() of the ba projection (see halo_gdn_conv_w4_h128_bf16.hip).
template <int ABF16>
__device__ __forceinline__ float ru_ab(const void* p, size_t i) {
  return ABF16 ? bf16_to_f32(((const unsigned short*)p)[i]) : ((const float*)p)[i];
}

// The layer's gated RMS norm, folded into the epilogue: with NORM a workgroup owns one (sequence,
// head) and so the whole 128-channel output row, and the norm is one workgroup reduction per
// token. Prefill owns half a row and uses halo_gdn_gated_rmsnorm_h128_bf16 instead.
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
// (stream, output), as split_ctr in halo_gemm_fp8a8.hip.
struct RuConv {
  const unsigned short* x; long xpitch;   // the projection's [q | k | v] columns, row pitch
  const unsigned short* w;                // [conv_dim, HALO_GDN_CONV_W]
  const unsigned short* b;                // [conv_dim] or null
  unsigned short* cs;                     // the conv state cache
  long cs_seq, cs_dim, cs_tok;
  const int* cidx; long ci_stride;        // conv state slot per sequence; negative is padding
  unsigned int* ctr;                      // one arrival counter per (sequence, key head)
};
// Max tokens per sequence for the folded convolution (preloaded into registers, static indices).
#define RU_CVT 8

// A channel's conv state rewritten as gdn_conv_update does: shifted by one, the old history's
// tail then this step's tokens. The launcher requires the window split to be HALO_GDN_CONV_W - 2,
// so these are the same stores.
__device__ __forceinline__ void ru_conv_rewrite(unsigned short* sp, const unsigned short* hist,
                                                const unsigned short* xs, int T, long cs_tok) {
  constexpr int NH = HALO_GDN_CONV_W - 2;
#pragma unroll
  for (int i = 0; i < NH; ++i) sp[(size_t)i * cs_tok] = hist[i + 1];
#pragma unroll
  for (int t = 0; t < RU_CVT; ++t)
    if (t < T) sp[(size_t)(t + NH) * cs_tok] = xs[t];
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

template <int ABF16, int NORM, int VS, int NT, int ANC, int STG = 0, int SDT = 0,
          int CV = 0>
__device__ __forceinline__ void halo_gdn_recurrent_update_kernel_body(const unsigned short* __restrict__ q,
                                     const unsigned short* __restrict__ k,
                                     const unsigned short* __restrict__ v,
                                     const void* __restrict__ av,
                                     const void* __restrict__ bv, long ab_stride,
                                     const float* __restrict__ A_log,
                                     const float* __restrict__ dt_bias,
                                     typename ru_state<SDT>::T* __restrict__ state,
                                     long st_slot, long st_head,
                                     unsigned short* __restrict__ o,
                                     unsigned char* __restrict__ oq,
                                     float* __restrict__ os, long oq_pitch,
                                     long os_ld,
                                     const int* __restrict__ cu,
                                     const int* __restrict__ sidx, long sidx_stride, int sidx_width,
                                     const int* __restrict__ naccept,
                                     const unsigned short* __restrict__ zg,
                                     long zg_pitch,
                                     const float* __restrict__ nw, float neps, int nact,
                                     int H, int Hg, float scale, float sp_thr,
                                     const RuConv cv) {
  using ST = typename ru_state<SDT>::T;
  constexpr int NR = RU_V / VS;         // v rows this workgroup owns
  constexpr int THR = NR * 2;
  static_assert(!(NORM && VS > 1), "the fused row norm needs the whole 128-wide row");
  __shared__ float wsum[THR / 32];
  __shared__ float spart[STG ? RU_TMAX * 4 : 1];   // per (token, half): sum q^2, sum k^2
  __shared__ float sscl [STG ? RU_TMAX * 2 : 1];   // per token: the two closed scales
  const int n = blockIdx.x, hv = blockIdx.y;
  const int bos = cu[n], rawT = cu[n + 1] - bos;
  const int T = CV ? min(rawT, RU_CVT) : ((STG || ANC) ? min(rawT, RU_TMAX) : rawT);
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
  constexpr int CW = HALO_GDN_CONV_W, CS = HALO_GDN_CONV_W - 1;
  __shared__ unsigned short cvq[CV ? RU_CVT * RU_K : 1], cvk[CV ? RU_CVT * RU_K : 1];
  __shared__ unsigned short cvv[CV ? RU_CVT * RU_V : 1];
  __shared__ int cvlast;
  /* The key head's history for the final rewrite (two newest history entries and this step's
   * inputs, one channel per thread), parked in LDS: in registers across the token loop they spill. */
  __shared__ unsigned short cvh[CV ? (CS - 1 + RU_CVT) * THR : 1];
  /* The token loop's per-token global reads (a, b and the output gate row) are also staged: at
   * decode there is too little occupancy to hide a global load per token. They are issued here,
   * parked in LDS at the convolution's barrier and read from there: `ca_b` is one token's a
   * (tid < T) or b (T <= tid < 2T), `czg` this thread's strided share of the gate rows. */
  constexpr int ZPT = (RU_CVT * RU_V + THR - 1) / THR;  // gate values a thread stages
  __shared__ float sab[CV ? 2 * RU_CVT : 1];
  __shared__ unsigned short szg[CV ? RU_CVT * RU_V : 1];
  float ca_b = 0.0f;
  unsigned short czg[ZPT];
  const int G = H / Hg;                                 // workgroups that read one key head
  float cwa[CW], cwb[CW], cba = 0.0f, cbb = 0.0f;
  unsigned short cha[CS], chb[CS], cxa[RU_CVT], cxb[RU_CVT];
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
      const unsigned short* xr = cv.x + (size_t)bos * cv.xpitch;
#pragma unroll
      for (int t = 0; t < RU_CVT; ++t)
        if (t < T) cxa[t] = xr[(size_t)t * cv.xpitch + ca];
      {
        const ushort4 w4 = *(const ushort4*)(cv.w + (size_t)ca * CW);
        cwa[0] = bf16_to_f32(w4.x); cwa[1] = bf16_to_f32(w4.y); cwa[2] = bf16_to_f32(w4.z); cwa[3] = bf16_to_f32(w4.w);
        if (cv.b) cba = bf16_to_f32(cv.b[ca]);
      }
      spa = cv.cs + (size_t)cslot * cv.cs_seq + (size_t)ca * cv.cs_dim;
#pragma unroll
      for (int i = 0; i < CS; ++i) cha[i] = spa[(size_t)(off + i) * cv.cs_tok];
      if (tid < RU_V) {
#pragma unroll
        for (int t = 0; t < RU_CVT; ++t)
          if (t < T) cxb[t] = xr[(size_t)t * cv.xpitch + cb];
        const ushort4 w4 = *(const ushort4*)(cv.w + (size_t)cb * CW);
        cwb[0] = bf16_to_f32(w4.x); cwb[1] = bf16_to_f32(w4.y); cwb[2] = bf16_to_f32(w4.z); cwb[3] = bf16_to_f32(w4.w);
        if (cv.b) cbb = bf16_to_f32(cv.b[cb]);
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
      dot += halo_xor_lane<1>(dot);          // DPP, no LDS round trip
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
    ru_sync();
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
      for (int i = 0; i < CS; ++i) win[i] = bf16_to_f32(hist[i]);
#pragma unroll
      for (int t = 0; t < RU_CVT; ++t) {
        if (t < T) {
          win[CW - 1] = bf16_to_f32(xs[t]);
          float acc = bs;
#pragma unroll
          for (int i = 0; i < CW; ++i) acc += wt[i] * win[i];
          dst[t * RU_K] = f32_to_bf16(cp_silu(acc));
#pragma unroll
          for (int i = 0; i < CW - 1; ++i) win[i] = win[i + 1];
        }
      }
    };
    conv(cwa, cba, cha, cxa, (tid < RU_K ? cvq : cvk) + (tid & (RU_K - 1)));
#pragma unroll
    for (int i = 1; i < CS; ++i) cvh[(i - 1) * THR + tid] = cha[i];
#pragma unroll
    for (int t = 0; t < RU_CVT; ++t)
      if (t < T) cvh[(CS - 1 + t) * THR + tid] = cxa[t];
    if (tid < RU_V) {
      conv(cwb, cbb, chb, cxb, cvv + tid);
      ru_conv_rewrite(spb, chb, cxb, T, cv.cs_tok);
    }
    if (tid < 2 * T) sab[tid] = ca_b;
#pragma unroll
    for (int i = 0; i < ZPT; ++i) {
      const int zi = tid + i * THR;
      if (zi < T * RU_V) szg[zi] = czg[i];
    }
    // All history is consumed (taps are in LDS), so after the barrier this workgroup no longer
    // reads the key head's conv state and may arrive on the counter.
    ru_sync();
    if (G > 1 && tid == 0)
      arrived = __hip_atomic_fetch_add(cv.ctr + (size_t)n * Hg + hk, 1u, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_AGENT);
  }

  // CV: every token's q and k l2 norms before the token loop, which then carries only the state's
  // two dependent chains. A lane per (token, q|k, half) sums its 64 squares as the loop's lanes do,
  // and the two halves close in the loop's exchange order (own half plus the other: commutative,
  // so the same sum), so the scales are the same bits.
  __shared__ float cvss[CV ? RU_CVT * 4 : 1];   // per (token, q|k, half): the half's sum of squares
  __shared__ float cvsc[CV ? RU_CVT * 2 : 1];   // per token: q's scale, k's scale
  if constexpr (CV) {
    if (tid < 4 * T) {
      const int ut = tid >> 2, wk = (tid >> 1) & 1, uh = tid & 1;
      const unsigned short* src = (wk ? cvk : cvq) + ut * RU_K + uh * RU_HK;
      float ss = 0.0f;
#pragma unroll
      for (int j = 0; j < RU_HK; j += 8) {
        const uint4 w = *(const uint4*)(src + j);
        const unsigned short* e8 = (const unsigned short*)&w;
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float f = bf16_to_f32(e8[e]); ss += f * f; }
      }
      cvss[tid] = ss;
    }
    ru_sync();
    if (tid < 2 * T) {
      const int ut = tid >> 1, wk = tid & 1;
      const float ssum = cvss[ut * 4 + wk * 2] + cvss[ut * 4 + wk * 2 + 1];
      cvsc[tid] = wk ? __frsqrt_rn(ssum + 1e-6f) : __frsqrt_rn(ssum + 1e-6f) * scale;
    }
    ru_sync();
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
          const float fq = bf16_to_f32(aq[e]), fk = bf16_to_f32(ak[e]);
          ssq += fq * fq; ssk += fk * fk;
        }
      }
      spart[tid * 2] = ssq;
      spart[tid * 2 + 1] = ssk;
    }
    __syncthreads();
    if (tid < T) {
      // Same order as the STG=0 exchange: own half plus the other half.
      const float ssq = spart[tid * 4]     + spart[tid * 4 + 2];
      const float ssk = spart[tid * 4 + 1] + spart[tid * 4 + 3];
      sscl[tid * 2]     = __frsqrt_rn(ssq + 1e-6f) * scale;
      sscl[tid * 2 + 1] = __frsqrt_rn(ssk + 1e-6f);
    }
    __syncthreads();
  }

  for (int t = 0; t < T; ++t) {
    const int tok = bos + t;
    const unsigned short* qp = CV ? cvq + t * RU_K + k0 : q + ((size_t)tok * Hg + hk) * RU_K + k0;
    const unsigned short* kp = CV ? cvk + t * RU_K + k0 : k + ((size_t)tok * Hg + hk) * RU_K + k0;

    // k first, q only once k is consumed: holding both with the state row (three 64-float arrays)
    // spilled on gfx1151 (256 VGPRs). Each value meets the same operations in the same order.
    float kk[RU_HK];
#pragma unroll
    for (int j = 0; j < RU_HK; j += 8) {
      const uint4 wk = *(const uint4*)(kp + j);
      const unsigned short* sk = (const unsigned short*)&wk;
#pragma unroll
      for (int e = 0; e < 8; ++e) kk[j + e] = bf16_to_f32(sk[e]);
    }

    // l2 norm: 64 in-lane terms, then one exchange with the lane holding the other half
    float ks;
    if (STG) {
      ks = sscl[t * 2 + 1];
    } else if (CV) {
      ks = cvsc[t * 2 + 1];
    } else {
      float sk = 0.0f;
#pragma unroll
      for (int j = 0; j < RU_HK; ++j) sk += kk[j] * kk[j];
      sk += halo_xor_lane<1>(sk);
      ks = __frsqrt_rn(sk + 1e-6f);
    }
#pragma unroll
    for (int j = 0; j < RU_HK; ++j) kk[j] *= ks;

    const float ra  = CV ? sab[t]     : ru_ab<ABF16>(av, (size_t)tok * ab_stride + hv);
    const float rb  = CV ? sab[T + t] : ru_ab<ABF16>(bv, (size_t)tok * ab_stride + hv);
    const float g   = -alog * ru_softplus(ra + dtb, sp_thr);
    const float bt  = 1.0f / (1.0f + __expf(-rb));
    const float eg  = __expf(g);

    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < RU_HK; ++j) { h[j] *= eg; dot += h[j] * kk[j]; }
    dot += halo_xor_lane<1>(dot);

    const float vraw = bf16_to_f32(CV ? cvv[t * RU_V + row] : v[((size_t)tok * H + hv) * RU_V + row]);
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

#pragma unroll
    for (int j = 0; j < RU_HK; ++j) h[j] += u * kk[j];

    float qq[RU_HK];
#pragma unroll
    for (int j = 0; j < RU_HK; j += 8) {
      const uint4 wq = *(const uint4*)(qp + j);
      const unsigned short* sq = (const unsigned short*)&wq;
#pragma unroll
      for (int e = 0; e < 8; ++e) qq[j + e] = bf16_to_f32(sq[e]);
    }
    float qs;
    if (STG) {
      qs = sscl[t * 2];
    } else if (CV) {
      qs = cvsc[t * 2];
    } else {
      float sq = 0.0f;
#pragma unroll
      for (int j = 0; j < RU_HK; ++j) sq += qq[j] * qq[j];
      sq += halo_xor_lane<1>(sq);
      qs = __frsqrt_rn(sq + 1e-6f) * scale;
    }
    float on = 0.0f;
#pragma unroll
    for (int j = 0; j < RU_HK; ++j) { qq[j] *= qs; on += h[j] * qq[j]; }
    on += halo_xor_lane<1>(on);

    if (NORM) {
      // sum of squares over the row: one channel per thread pair, 16 per wave
      float sq = (half == 0) ? on * on : 0.0f;
      // compile-time masks: 16 uses v_permlanex16, the rest DPP row_xmask
      sq += halo_xor_lane<16>(sq); sq += halo_xor_lane<8>(sq); sq += halo_xor_lane<4>(sq);
      sq += halo_xor_lane<2>(sq);  sq += halo_xor_lane<1>(sq);
      if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = sq;
      ru_sync();
      float tot = 0.0f;
#pragma unroll
      for (int i = 0; i < THR / 32; ++i) tot += wsum[i];
      const float sc = __frsqrt_rn(tot * (1.0f / RU_V) + neps);
      const unsigned short zr = CV ? szg[t * RU_V + row]
                                   : zg[(size_t)tok * zg_pitch + (size_t)hv * RU_V + row];
      on *= sc * nw[row] * ru_act(bf16_to_f32(zr), nact);
      ru_sync();                 // wsum is reused by the next token
    }

    const unsigned short ob = f32_to_bf16(on);
    if (half == 0) o[((size_t)tok * H + hv) * RU_V + row] = ob;

    // The out projection's quantiser, folded in (saves 48 launches per decode step, each with less
    // work than its launch gap). The quant group (128) is the row and NORM gives one workgroup per
    // (token, head), so the amax is a workgroup reduction and the scale index is (tok, hv).
    // Bit-identical to the standalone quantiser: it quantises the stored bf16 `ob`, not the f32
    // `on`, with halo_fused_quant_fp8.hip's quant_group arithmetic (including the clamp that keeps
    // the group maximum from becoming NaN). NORM == 2 writes int8 codes instead (quant_act_i8g:
    // scale amax / 127, round to nearest-even).
    if (NORM && oq) {
      const float ov = bf16_to_f32(ob);
      float mv = (half == 0) ? fabsf(ov) : 0.0f;
      mv = fmaxf(mv, halo_xor_lane<16>(mv)); mv = fmaxf(mv, halo_xor_lane<8>(mv));
      mv = fmaxf(mv, halo_xor_lane<4>(mv));  mv = fmaxf(mv, halo_xor_lane<2>(mv));
      mv = fmaxf(mv, halo_xor_lane<1>(mv));
      if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = mv;
      ru_sync();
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
          code = (unsigned char)halo_fp8::f32_to_e4m3(cv);   /* cvt_pk_fp8_f32's low byte */
        }
        oq[(size_t)tok * oq_pitch + (size_t)hv * RU_V + row] = code;
      }
      ru_sync();               // wsum is reused by the next token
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
      ru_sync();
      if (!cvlast) return;
    }
    unsigned short rh[CS], rx[RU_CVT];
    rh[0] = 0;                                  /* never read: the oldest entry is shifted out */
#pragma unroll
    for (int i = 1; i < CS; ++i) rh[i] = cvh[(i - 1) * THR + tid];
#pragma unroll
    for (int t = 0; t < RU_CVT; ++t)
      rx[t] = t < T ? cvh[(CS - 1 + t) * THR + tid] : (unsigned short)0;
    ru_conv_rewrite(spa, rh, rx, T, cv.cs_tok);
  }
}

/* halo_gdn_recurrent_update_kernel's chained form (halo_chain.h): the body above, bracketed so every block waits once and adds once. */
template <int ABF16, int NORM, int VS, int NT, int ANC, int STG = 0, int SDT = 0,
          int CV = 0, class CH = HaloUnchained>
__global__ __launch_bounds__(RU_V / VS * 2)
void halo_gdn_recurrent_update_kernel(const unsigned short* __restrict__ q,
                                     const unsigned short* __restrict__ k,
                                     const unsigned short* __restrict__ v,
                                     const void* __restrict__ av,
                                     const void* __restrict__ bv, long ab_stride,
                                     const float* __restrict__ A_log,
                                     const float* __restrict__ dt_bias,
                                     typename ru_state<SDT>::T* __restrict__ state,
                                     long st_slot, long st_head,
                                     unsigned short* __restrict__ o,
                                     unsigned char* __restrict__ oq,
                                     float* __restrict__ os, long oq_pitch,
                                     long os_ld,
                                     const int* __restrict__ cu,
                                     const int* __restrict__ sidx, long sidx_stride, int sidx_width,
                                     const int* __restrict__ naccept,
                                     const unsigned short* __restrict__ zg,
                                     long zg_pitch,
                                     const float* __restrict__ nw, float neps, int nact,
                                     int H, int Hg, float scale, float sp_thr,
                                     const RuConv cv) {
    if (CH::on) halo_chain_wait();
    halo_gdn_recurrent_update_kernel_body<ABF16, NORM, VS, NT, ANC, STG, SDT, CV>(q, k, v, av, bv, ab_stride, A_log, dt_bias, state, st_slot, st_head, o, oq, os, oq_pitch, os_ld, cu, sidx, sidx_stride, sidx_width, naccept, zg, zg_pitch, nw, neps, nact, H, Hg, scale, sp_thr, cv);
    if (CH::on) halo_chain_done();
}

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
// hint nets about -100 us a step; under per-candidate state the flood is ~8x larger. (The gfx1201
// figures.)
//
// gfx1151 (32 MB last-level cache, writes that go to DRAM either way): the hint never pays. On
// Flash-Next's decode (36 layers, anchor state, MTP 3) it costs the kernel 54 against 46 us at one
// sequence and 179 against 128 at four (--perfgdn), and with it off the engine's step is 0.5 ms
// shorter at one sequence and 0.6 at four (55.7 against 56.2, 64.7 against 65.4 ms; two runs each,
// interleaved). So the threshold is 0: no launch takes the hint.
#define RU_NT_MB 0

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
  dim3 grid(N, H, vs), blk(RU_V / vs * 2);
  // Every switch is a template parameter; the nested pick macros enumerate the instantiations.
#define RU_LAUNCH(AB, NM, VSC, NTC, ANCC, STGC, SDTC)                                         \
  hipLaunchKernelGGL((halo_gdn_recurrent_update_kernel<AB, NM, VSC, NTC, ANCC, STGC, SDTC>),   \
                     grid, blk, 0, (hipStream_t)stream,                                       \
                     (const unsigned short*)q, (const unsigned short*)k,                      \
                     (const unsigned short*)v, a, b, ab_stride,                               \
                     (const float*)A_log, (const float*)dt_bias,                              \
                     (ru_state<SDTC>::T*)state, state_slot_stride, state_head_stride,         \
                     (unsigned short*)o, (unsigned char*)oq, (float*)os, oq_pitch, os_ld,    \
                     (const int*)cu, (const int*)ssm_state_indices,                          \
                     indices_stride, indices_width, (const int*)num_accepted,                \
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
  // (indices_width tokens of RU_FSTR) must fit in one head's slice of a slot. Keep these before
  // the staged path, which returns early and is the shipped anchor path.
  if (anc && (indices_width < 6 || indices_width > RU_TMAX)) return -4;
  if (anc && ((long)indices_width * RU_FSTR > state_head_stride ||
              (RU_ANC_MARK && (long)RU_MARK_OFF >= state_head_stride))) return -3;
  if (ab_is_bf16 && !nm0 && vs == 1 && indices_width <= RU_TMAX) {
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

extern "C" int halo_gdn_recurrent_update_k128_v128_bf16_fp32state(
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
                          ssm_state_indices, indices_stride, (int)indices_stride, num_accepted,
                          z_gate, z_pitch, norm_weight, norm_eps, norm_act, N, H, Hg, K, V, scale,
                          softplus_thr, state_fp16, stream, 0, ru_anchor());
}

// ============================================================== the folded convolution

// Arrival counters for the folded convolution: one block per (stream, output), zeroed once and
// reset by the last arriver of each group. As with split_ctr in halo_gemm_fp8a8.hip, launches
// sharing a block must not overlap: different streams get different blocks, and launches on one
// stream sharing an output are ordered by their dependency.
constexpr unsigned kMaxConvCtr = 4096;

static unsigned int* ru_conv_ctr(RadStream s, const void* out) {
  static std::mutex m;
  static std::map<std::pair<RadStream, const void*>, unsigned int*> blocks;
  std::lock_guard<std::mutex> lk(m);
  const auto key = std::make_pair(s, out);
  if (auto it = blocks.find(key); it != blocks.end()) return it->second;
  void* p = nullptr;
  if (hipMalloc(&p, (size_t)kMaxConvCtr * sizeof(unsigned int)) != hipSuccess) return nullptr;
  // Zero before any launch reads it. In the engine hipMemset is the AQL backend's and has finished
  // when it returns (core/device/aql.cpp); under HIP's own runtime (halo_selftest) it runs on the
  // null stream, which a non-blocking stream does not wait for, so wait here.
  if (hipMemset(p, 0, (size_t)kMaxConvCtr * sizeof(unsigned int)) != hipSuccess ||
      hipDeviceSynchronize() != hipSuccess) {
    (void)hipFree(p);
    return nullptr;
  }
  blocks.emplace(key, (unsigned int*)p);
  return (unsigned int*)p;
}

// The recurrent update with gdn_conv_update folded in, decode shape only (bf16 a/b, fused row
// norm, one workgroup per (sequence, value head)). State contract, non-temporal choice and
// factor-block bounds are as in ru_update_launch.
static int ru_conv_recurrent_launch(const RuConv& cv, const void* a, const void* b, long ab_stride,
                                    const void* A_log, const void* dt_bias, void* state,
                                    long st_slot, long st_head, void* o, void* oq, void* os,
                                    long oq_pitch, long os_ld, const void* cu, const void* sidx,
                                    long sidx_stride, int sidx_width, const void* nacc, const void* z,
                                    long z_pitch, const void* nw, float neps, int nact, int N,
                                    int H, int Hg, float scale, float thr, int state_fp16,
                                    RadStream stream, int oq_i8, bool anc, bool chain = false) {
  if (sidx_width < 1) return RAD_E_SHAPE;
  if (anc && (sidx_width < 6 || sidx_width > RU_TMAX)) return RAD_E_SHAPE;
  if (anc && ((long)sidx_width * RU_FSTR > st_head ||
              (RU_ANC_MARK && (long)RU_MARK_OFF >= st_head))) return RAD_E_SHAPE;
  const int sdt = state_fp16 ? 1 : 0;
  const long slots_written = anc ? 1 : (long)sidx_width;
  const long flood = (long)N * slots_written * st_slot * (sdt ? 2 : 4);
  const bool nt = flood <= (long)RU_NT_MB * 1024 * 1024;
  const dim3 grid(N, H, 1), blk(RU_V * 2);
#define RC_LAUNCH(NTC, ANCC, SDTC)                                                            \
  do { if (oq_i8) RC_LAUNCH_NM(2, NTC, ANCC, SDTC); else RC_LAUNCH_NM(1, NTC, ANCC, SDTC); }    \
  while (0)
/* `chain`: the chained form (halo_chain.h), where the row resolved with `chain`. */
#define RC_LAUNCH_NM(NM, NTC, ANCC, SDTC)                                                     \
  do { if (chain) RC_LAUNCH_CH(NM, NTC, ANCC, SDTC, r4dchain);                                 \
       else       RC_LAUNCH_CH(NM, NTC, ANCC, SDTC, HaloUnchained); } while (0)
#define RC_LAUNCH_CH(NM, NTC, ANCC, SDTC, CH)                                                 \
  hipLaunchKernelGGL((halo_gdn_recurrent_update_kernel<1, NM, 1, NTC, ANCC, 0, SDTC, 1, CH>),   \
                     grid, blk, 0, (hipStream_t)stream, nullptr, nullptr, nullptr, a, b,       \
                     ab_stride, (const float*)A_log, (const float*)dt_bias,                    \
                     (ru_state<SDTC>::T*)state, st_slot, st_head, (unsigned short*)o,          \
                     (unsigned char*)oq, (float*)os, oq_pitch, os_ld, (const int*)cu,          \
                     (const int*)sidx, sidx_stride, sidx_width, (const int*)nacc,            \
                     (const unsigned short*)z, z_pitch, (const float*)nw, neps, nact, H, Hg,   \
                     scale, thr, cv)
#define RC_PICKNT(ANCC, SDTC) \
  do { if (nt) RC_LAUNCH(1, ANCC, SDTC); else RC_LAUNCH(0, ANCC, SDTC); } while (0)
#define RC_PICKANC(SDTC) \
  do { if (anc) RC_PICKNT(1, SDTC); else RC_PICKNT(0, SDTC); } while (0)
  if (sdt) RC_PICKANC(1); else RC_PICKANC(0);
#undef RC_PICKANC
#undef RC_PICKNT
#undef RC_LAUNCH
#undef RC_LAUNCH_NM
#undef RC_LAUNCH_CH
  return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

// ============================================================== the plugin ABI entry points
// Shared operand helpers: halo_gdn_args.h. Operand enums use an OPD_ prefix because RU_K and RU_V
// are kernel constants.
/* ------------------------------------------------------------------ recurrent update */

enum { OPD_RU_Q = 0, OPD_RU_K, OPD_RU_V, OPD_RU_A, OPD_RU_B, OPD_RU_ALOG, OPD_RU_DTB, OPD_RU_STATE, OPD_RU_SIDX, OPD_RU_NACC, OPD_RU_CU,
       OPD_RU_Z, OPD_RU_NORMW, OPD_RU_O, OPD_RU_OQ, OPD_RU_OS };

/* The op's `state_form`: 1 for anchor, 0 for per_candidate (also the default), -1 for a form this
 * kernel does not implement. The pool behind `state` was sized for the declared form. */
static int ru_state_form(const RadArgs* a) {
    const char* sf = halo_gets(a, "state_form");
    if (!sf || std::strcmp(sf, "per_candidate") == 0) return 0;
    return std::strcmp(sf, "anchor") == 0 ? 1 : -1;
}

extern "C" int halo_rad_gdn_recurrent_update(const RadArgs* a, RadStream s) {
    if (gdn_dims_ok() != RAD_OK) return HALO_NO(RAD_E_SHAPE);
    const RadTensor* q     = halo_opt(a, OPD_RU_Q);
    const RadTensor* k     = halo_opt(a, OPD_RU_K);
    const RadTensor* v     = halo_opt(a, OPD_RU_V);
    const RadTensor* ta    = halo_opt(a, OPD_RU_A);
    const RadTensor* tb    = halo_opt(a, OPD_RU_B);
    const RadTensor* alog  = halo_opt(a, OPD_RU_ALOG);
    const RadTensor* dtb   = halo_opt(a, OPD_RU_DTB);
    const RadTensor* state = halo_opt(a, OPD_RU_STATE);
    const RadTensor* sidx  = halo_opt(a, OPD_RU_SIDX);
    const RadTensor* nacc  = halo_opt(a, OPD_RU_NACC);
    const RadTensor* cu    = halo_opt(a, OPD_RU_CU);
    const RadTensor* z     = halo_opt(a, OPD_RU_Z);
    const RadTensor* nw    = halo_opt(a, OPD_RU_NORMW);
    const RadTensor* o     = halo_opt(a, OPD_RU_O);
    const RadTensor* oq    = halo_opt(a, OPD_RU_OQ);
    const RadTensor* os    = halo_opt(a, OPD_RU_OS);
    if (!q || !k || !v || !ta || !tb || !alog || !dtb || !state || !sidx || !cu || !o)
        return HALO_NO(RAD_E_INVAL);
    if (q->rank != 3 || k->rank != 3 || v->rank != 3 || o->rank != 3) return HALO_NO(RAD_E_SHAPE);
    if (state->rank < 2 || sidx->rank < 1 || ta->rank != 2 || tb->rank != 2) return HALO_NO(RAD_E_SHAPE);

    /* N comes from cu (the kernel reads cu[n + 1] for every n in the grid); state_idx is checked
     * against it. */
    int N = 0;
    int rc = seqs_of(cu, &N);
    if (rc != RAD_OK) return rc;
    if (sidx->shape[0] != N) return HALO_NO(RAD_E_SHAPE);
    HALO_DT(sidx, RAD_I32);
    HALO_DT(nacc, RAD_I32);
    const int sidx_w = sidx->rank >= 2 ? (int)sidx->shape[1] : 1;
    if (sidx_w < 1) return HALO_NO(RAD_E_SHAPE);

    const long long ab_stride = halo_row_pitch(ta);
    if (ab_stride < 0 || halo_row_pitch(tb) != ab_stride) return HALO_NO(RAD_E_STRIDE);
    if (!halo_contig(q) || !halo_contig(k) || !halo_contig(v) || !halo_contig(o))
        return HALO_NO(RAD_E_STRIDE);

    const long long Hg = q->shape[1];
    const long long K  = q->shape[2];
    const long long H  = v->shape[1];
    const long long V  = v->shape[2];
    if (H == 0 || Hg == 0 || H % Hg) return HALO_NO(RAD_E_SHAPE);

    const int anc = ru_state_form(a);
    if (anc < 0) return HALO_NO(RAD_E_UNSUPPORTED);

    const float scale = (float)halo_getf(a, "scale", 1.0);
    const float thr   = (float)halo_getf(a, "softplus_thr", 20.0);
    /* Folded gated norm parameters. */
    const float neps  = (float)halo_getf(a, "eps", 0.0);
    const int   nact  = halo_act_code(a, "act", "norm_act", 0);
    if (nact < 0) return HALO_NO(RAD_E_INVAL);
    /* The l2 norm epsilon is compiled in, as in halo_rad_gdn_conv_prep. */
    if ((float)halo_getf(a, "l2_eps", 1e-6) != 1e-6f) return HALO_NO(RAD_E_UNSUPPORTED);
    /* State width from the cache's dtype, as in the chunk scan. */
    const int   sfp16 = state->dtype == RAD_F16;
    const int   ab_is_bf16 = (ta->dtype == RAD_BF16) ? 1 : 0;
    if (tb->dtype != ta->dtype) return HALO_NO(RAD_E_DTYPE);
    /* Optional n_head_v must agree with the value tensor. */
    const long long nhv = halo_geti_or(a, "n_head_v", 0);
    if (nhv > 0 && nhv != H) return HALO_NO(RAD_E_SHAPE);

    /* bf16 q/k/v/out/z; f32 or f16 state; fp32 A_log, dt_bias and norm weight. */
    HALO_DT(q, RAD_BF16); HALO_DT(k, RAD_BF16); HALO_DT(v, RAD_BF16); HALO_DT(o, RAD_BF16);
    HALO_DT(z, RAD_BF16);
    if (state->dtype != RAD_F32 && state->dtype != RAD_F16) return HALO_NO(RAD_E_DTYPE);
    HALO_DT(alog, RAD_F32); HALO_DT(dtb, RAD_F32); HALO_DT(nw, RAD_F32);

    /* The folded quantiser needs oq and os together, and the fused norm: without it a head's rows
     * may be split across workgroups (VS > 1), and a group amax cannot span workgroups. */
    if ((oq != nullptr) != (os != nullptr)) return HALO_NO(RAD_E_INVAL);
    if (oq) {
        if (!z || !nw) return HALO_NO(RAD_E_UNSUPPORTED);
        if (V != 128) return HALO_NO(RAD_E_SHAPE);
        if (oq->dtype != RAD_F8E4M3 && oq->dtype != RAD_I8) return HALO_NO(RAD_E_DTYPE);
        HALO_DT(os, RAD_F32);
        if (!halo_contig(oq)) return HALO_NO(RAD_E_STRIDE);
    }

    /* z may be a column view of the fused in-projection (rad_block_gdn_fp8.h): tokens are z_row
     * elements apart, not H*V. */
    const long long z_row = z ? gn_row_pitch(z, H * V) : 0;
    if (z && z_row < 0) return HALO_NO(RAD_E_STRIDE);

    /* Slot and head strides come from the tensor, so a cache with padded slots is served too
     * (see the header); the engine's own state cache is dense ([n_states, H, V, K] per layer). */
    return HALO_RAW(ru_update_launch(
        q->data, k->data, v->data, ta->data, tb->data, (long)ab_stride, ab_is_bf16,
        alog->data, dtb->data, state->data,
        (long)state->stride[0], (long)state->stride[1],
        o->data, oq ? oq->data : nullptr, os ? os->data : nullptr,
        oq ? (long)halo_row_pitch(oq) : 0, os ? (long)halo_row_pitch(os) : 0,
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
       OPD_CR_NORMW, OPD_CR_O, OPD_CR_OQ, OPD_CR_OS };

extern "C" int halo_rad_gdn_conv_recurrent_update(const RadArgs* a, RadStream s) {
    if (gdn_dims_ok() != RAD_OK) return HALO_NO(RAD_E_SHAPE);
    const RadTensor* x     = halo_opt(a, OPD_CR_X);
    const RadTensor* cw    = halo_opt(a, OPD_CR_CW);
    const RadTensor* cb    = halo_opt(a, OPD_CR_CB);
    const RadTensor* cst   = halo_opt(a, OPD_CR_CSTATE);
    const RadTensor* cidx  = halo_opt(a, OPD_CR_CIDX);
    const RadTensor* ta    = halo_opt(a, OPD_CR_A);
    const RadTensor* tb    = halo_opt(a, OPD_CR_B);
    const RadTensor* alog  = halo_opt(a, OPD_CR_ALOG);
    const RadTensor* dtb   = halo_opt(a, OPD_CR_DTB);
    const RadTensor* state = halo_opt(a, OPD_CR_STATE);
    const RadTensor* sidx  = halo_opt(a, OPD_CR_SIDX);
    const RadTensor* nacc  = halo_opt(a, OPD_CR_NACC);
    const RadTensor* cu    = halo_opt(a, OPD_CR_CU);
    const RadTensor* z     = halo_opt(a, OPD_CR_Z);
    const RadTensor* nw    = halo_opt(a, OPD_CR_NORMW);
    const RadTensor* o     = halo_opt(a, OPD_CR_O);
    const RadTensor* oq    = halo_opt(a, OPD_CR_OQ);
    const RadTensor* os    = halo_opt(a, OPD_CR_OS);
    /* The row norm is required: the fold is the decode shape, one workgroup per (sequence, value
     * head). */
    if (!x || !cw || !cst || !cidx || !ta || !tb || !alog || !dtb || !state || !sidx || !cu ||
        !z || !nw || !o)
        return HALO_NO(RAD_E_INVAL);
    if ((oq != nullptr) != (os != nullptr)) return HALO_NO(RAD_E_INVAL);
    if (x->rank != 2 || cst->rank != 3 || o->rank != 3 || ta->rank != 2 || tb->rank != 2)
        return HALO_NO(RAD_E_SHAPE);
    if (state->rank < 2 || sidx->rank < 1 || cidx->rank < 1) return HALO_NO(RAD_E_SHAPE);

    int N = 0;
    int rc = seqs_of(cu, &N);
    if (rc != RAD_OK) return rc;
    if (sidx->shape[0] != N) return HALO_NO(RAD_E_SHAPE);
    HALO_DT(sidx, RAD_I32);
    HALO_DT(nacc, RAD_I32);
    const int sidx_w = sidx->rank >= 2 ? (int)sidx->shape[1] : 1;
    if (sidx_w < 1) return HALO_NO(RAD_E_SHAPE);
    if (cidx->shape[0] < N) return HALO_NO(RAD_E_SHAPE);
    HALO_DT(cidx, RAD_I32);

    /* Head geometry from o ([tokens, H, V]) and x ([q | k | v] columns, 2 Hg K + H V wide). */
    const long long T  = o->shape[0];
    const long long H  = o->shape[1];
    const long long V  = o->shape[2];
    const long long K  = halo_geti_or(a, "head_k", 0);
    if (K != RU_K || V != RU_V || halo_geti_or(a, "head_v", 0) != RU_V) return HALO_NO(RAD_E_SHAPE);
    if (x->shape[0] != T) return HALO_NO(RAD_E_SHAPE);
    const long long conv_dim = x->shape[1];
    if (H <= 0 || conv_dim <= H * V || (conv_dim - H * V) % (2 * K)) return HALO_NO(RAD_E_SHAPE);
    const long long Hg = (conv_dim - H * V) / (2 * K);
    if (H % Hg) return HALO_NO(RAD_E_SHAPE);
    const long long nhv = halo_geti_or(a, "n_head_v", 0);
    if (nhv > 0 && nhv != H) return HALO_NO(RAD_E_SHAPE);
    if ((long long)N * Hg > (long long)kMaxConvCtr) return HALO_NO(RAD_E_SHAPE);

    const long long xpitch = halo_row_pitch(x);
    if (xpitch < 0) return HALO_NO(RAD_E_STRIDE);
    if (!halo_contig(cw) || !halo_contig(o)) return HALO_NO(RAD_E_STRIDE);
    const long long ab_stride = halo_row_pitch(ta);
    if (ab_stride < 0 || halo_row_pitch(tb) != ab_stride) return HALO_NO(RAD_E_STRIDE);

    HALO_DT(x, RAD_BF16); HALO_DT(cw, RAD_BF16); HALO_DT(cb, RAD_BF16); HALO_DT(cst, RAD_BF16);
    HALO_DT(ta, RAD_BF16); HALO_DT(tb, RAD_BF16); HALO_DT(o, RAD_BF16); HALO_DT(z, RAD_BF16);
    HALO_DT(alog, RAD_F32); HALO_DT(dtb, RAD_F32); HALO_DT(nw, RAD_F32);
    if (state->dtype != RAD_F32 && state->dtype != RAD_F16) return HALO_NO(RAD_E_DTYPE);
    if (oq) {
        if (oq->dtype != RAD_F8E4M3 && oq->dtype != RAD_I8) return HALO_NO(RAD_E_DTYPE);
        HALO_DT(os, RAD_F32);
        if (!halo_contig(oq)) return HALO_NO(RAD_E_STRIDE);
    }

    /* The window as in gdn_conv_update: max_query_len = state_len_max - (width - 2), and it must
     * fit RU_CVT, since the fold holds the tokens in registers. */
    if (halo_geti_or(a, "conv_width", 0) != HALO_GDN_CONV_W) return HALO_NO(RAD_E_UNSUPPORTED);
    const long long mql = cst->shape[2] - (HALO_GDN_CONV_W - 2);
    if (mql < 1) return HALO_NO(RAD_E_SHAPE);
    if (mql > RU_CVT) return HALO_NO(RAD_E_UNSUPPORTED);

    /* The recurrent half's checks, as in halo_rad_gdn_recurrent_update. */
    const int anc = ru_state_form(a);
    if (anc < 0) return HALO_NO(RAD_E_UNSUPPORTED);
    const float scale = (float)halo_getf(a, "scale", 1.0);
    const float thr   = (float)halo_getf(a, "softplus_thr", 20.0);
    const float neps  = (float)halo_getf(a, "eps", 0.0);
    const int   nact  = halo_act_code(a, "act", "norm_act", 0);
    if (nact < 0) return HALO_NO(RAD_E_INVAL);
    if ((float)halo_getf(a, "l2_eps", 1e-6) != 1e-6f) return HALO_NO(RAD_E_UNSUPPORTED);
    const long long z_row = gn_row_pitch(z, H * V);
    if (z_row < 0) return HALO_NO(RAD_E_STRIDE);

    RuConv cv{};
    cv.x = (const unsigned short*)x->data;  cv.xpitch = (long)xpitch;
    cv.w = (const unsigned short*)cw->data; cv.b = cb ? (const unsigned short*)cb->data : nullptr;
    cv.cs = (unsigned short*)cst->data;
    cv.cs_seq = (long)cst->stride[0]; cv.cs_dim = (long)cst->stride[1];
    cv.cs_tok = (long)cst->stride[2];
    cv.cidx = (const int*)cidx->data; cv.ci_stride = (long)cidx->stride[0];
    cv.ctr = ru_conv_ctr(s, o->data);
    if (!cv.ctr) return HALO_NO(RAD_E_NOMEM);

    return ru_conv_recurrent_launch(
        cv, ta->data, tb->data, (long)ab_stride, alog->data, dtb->data, state->data,
        (long)state->stride[0], (long)state->stride[1], o->data, oq ? oq->data : nullptr,
        os ? os->data : nullptr, oq ? (long)halo_row_pitch(oq) : 0,
        os ? (long)halo_row_pitch(os) : 0, cu->data, sidx->data, (long)sidx->stride[0], sidx_w,
        nacc ? nacc->data : nullptr, z->data, (long)z_row, nw->data, neps, nact, N, (int)H,
        (int)Hg, scale, thr, state->dtype == RAD_F16 ? 1 : 0, s,
        oq && oq->dtype == RAD_I8 ? 1 : 0, anc != 0, halo_geti_or(a, "chain", 0) != 0);
}

/* gdn_conv_recurrent_update_had: the update writing `o` alone, then had_quant_act_i8g over it --
 * the pair the op is defined as (libr4d folds the quantiser into the update's epilogue, NORM 3,
 * saving the launch). `group` 128, or 256 for IQ8R's codes: one scale per two value heads, the
 * group had_quant_act_iq8r takes. 256 is exact here, not merely accepted: this row keeps the
 * quantiser as its own launch, so `o` is the bf16 the unfused pair leaves and `o_q` / `o_scale`
 * are the same quantiser's on those same bytes -- there is no per-head epilogue (libr4d's form)
 * whose arrival counters would have to learn to pair. */
extern "C" int halo_rad_had_quant_act_i8g(const RadArgs* a, RadStream stream);
extern "C" int halo_rad_gdn_conv_recurrent_update_had(const RadArgs* a, RadStream s) {
    const long long grp = halo_geti_or(a, "group", 128);
    if (grp != 128 && grp != 256) return HALO_NO(RAD_E_UNSUPPORTED);
    const RadTensor* o  = halo_opt(a, OPD_CR_O);
    const RadTensor* oq = halo_opt(a, OPD_CR_OQ);
    const RadTensor* os = halo_opt(a, OPD_CR_OS);
    if (!o || !oq || !os || oq->dtype != RAD_I8) return HALO_NO(RAD_E_INVAL);
    RadTensor t[OPD_CR_OS + 1];
    for (int i = 0; i <= OPD_CR_OS; ++i) t[i] = a->t[i];
    RadArgs u = *a;
    u.t = t;
    u.n_t = OPD_CR_O + 1;   /* no codes: the update writes the bf16 `o` and nothing else */
    const int rc = halo_rad_gdn_conv_recurrent_update(&u, s);
    if (rc != RAD_OK) return rc;
    const RadTensor qt[3] = { *o, *oq, *os };
    RadArgs q{};
    q.t = qt;
    q.n_t = 3;
    q.p = a->p;       /* `chain` among them, for the quantiser's chained form */
    q.n_p = a->n_p;
    q.rank = a->rank;
    q.world_size = a->world_size;
    q.kv_used_max_h = -1;
    q.wgp_count = a->wgp_count;
    return halo_rad_had_quant_act_i8g(&q, s);
}
