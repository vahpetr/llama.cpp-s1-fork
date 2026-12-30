// r3d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip -- the gated-delta-net recurrent state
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
#include "r3dh.h"
#include "r3dh_gdn_args.h"
#include "r3dh_gdn_wmma.h"
#include "r3dh_fp8_wmma.h"   // cvt_pk_fp8_f32: gfx1100 has no v_cvt_pk_fp8_f32
#include "r3dh_common.h"
#include "r3dh_chain.h"
#include "r3dh_gdn_conv_tap.h"
#include "r3dh_q8.h"         // the 8-bit codes the folded quantiser writes: E4M3 or int8
#include "r3dh_fwht.h"       // NORM 3: had_quant_act_i8g's rotation before the int8 codes
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <type_traits>
#include <utility>

#include "r3dh_gdn_step.h"

// The kernel around the body, whose workgroups return where their work ends: CH `r4dchain` is the
// chained form (r3d_chain.h), every workgroup waiting before its first read and adding once after
// its last write.
template <int ABF16, int NORM, int VS, int NT, int ANC, int STG, int SDT, int CV, class CH,
          bool TREE = false>
__global__ __launch_bounds__(RU_V / VS * 2)
void r3d_gdn_recurrent_update_kernel(RU_PARAMS)
{
  if (CH::on) r3dh_chain_wait();
  ru_update_body<ABF16, NORM, VS, NT, ANC, STG, SDT, CV, TREE>(
      q, k, v, av, bv, ab_stride, A_log, dt_bias, state, st_slot, st_head, o, oq, os, oq_pitch,
      os_ld, cu, sidx, sidx_stride, sidx_width, naccept, zg, zg_pitch, nw, neps, nact, H, Hg,
      scale, sp_thr, cv);
  if (CH::on) r3dh_chain_done();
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

#define RU_NT_MB 16

// ============================================================== the folded convolution

// Arrival counters for the folded convolution: one block per (stream, output), zeroed once and
// reset by the last arriver of each group. As with split_ctr in r3d_gemm_i8a8.hip, launches
// sharing a block must not overlap: different streams get different blocks, and launches on one
// stream sharing an output are ordered by their dependency.
constexpr unsigned kMaxConvCtr = 4096;
static_assert(kRuPairCtr * 2 == kMaxConvCtr, "the pairs' counters are the block's upper half");

// libr3d has no keyed allocator (libr4d's r4d_keyed.h). One 16 KB block per stream, zeroed once:
// a stream orders its own launches and every group's last arriver resets its counters, so one block
// a stream is enough. The block lives for the process (a handful of them).
struct TreeConvBlock { unsigned int* p; int dev; };
static std::mutex g_tree_conv_mu;
static std::map<RadStream, TreeConvBlock> g_tree_conv;

static unsigned int* ru_conv_ctr(RadStream s, const void* /*out*/) {
  std::lock_guard<std::mutex> lk(g_tree_conv_mu);
  if (auto it = g_tree_conv.find(s); it != g_tree_conv.end()) return it->second.p;
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess) return nullptr;
  void* p = nullptr;
  if (hipMalloc(&p, (size_t)kMaxConvCtr * sizeof(unsigned int)) != hipSuccess) return nullptr;
  // Zero before any launch reads it. Under HIP's own runtime hipMemset on the null stream is not
  // waited for by a non-blocking stream, so wait here (as r3dh_gdn_recurrent_update.hip does).
  if (hipMemset(p, 0, (size_t)kMaxConvCtr * sizeof(unsigned int)) != hipSuccess ||
      hipDeviceSynchronize() != hipSuccess) {
    (void)hipFree(p);
    return nullptr;
  }
  g_tree_conv.emplace(s, TreeConvBlock{ (unsigned int*)p, dev });
  return (unsigned int*)p;
}


// The same over a tree verify (TREE): anchor form and bf16 conv weights only, up to RU_TMAX rows a
// sequence. `cv.par` is the step's parents; `oq_i8` and `chain` as in ru_conv_recurrent_launch.
static int ru_conv_recurrent_tree_launch(const RuConv& cv, const void* a, const void* b,
                                         long ab_stride, const void* A_log, const void* dt_bias,
                                         void* state, long st_slot, long st_head, void* o,
                                         void* oq, void* os, long oq_pitch, long os_ld,
                                         const void* cu, const void* sidx, long sidx_stride, int sidx_width,
                                         const void* nacc, const void* z, long z_pitch,
                                         const void* nw, float neps, int nact, int N, int H,
                                         int Hg, float scale, float thr, int state_fp16,
                                         RadStream stream, int oq_i8, bool chain) {
  if (sidx_width < 6) return RAD_E_SHAPE;
  if ((long)RU_TMAX * RU_FSTR > st_head) return RAD_E_SHAPE;
  const int sdt = state_fp16 ? 1 : 0;
  const long flood = (long)N * st_slot * (sdt ? 2 : 4);
  const bool nt = flood <= (long)RU_NT_MB * 1024 * 1024;
  const dim3 grid(N, H, 1), blk(RU_V * 2);
#define RT_LAUNCH_CH(NM, NTC, SDTC, CH_)                                                      \
  hipLaunchKernelGGL((r3d_gdn_recurrent_update_kernel<1, NM, 1, NTC, 1, 0, SDTC, 1, CH_, true>), \
                     grid, blk, 0, (hipStream_t)stream, nullptr, nullptr, nullptr, a, b,       \
                     ab_stride, (const float*)A_log, (const float*)dt_bias,                    \
                     (ru_state<SDTC>::T*)state, st_slot, st_head, (unsigned short*)o,          \
                     (unsigned char*)oq, (float*)os, oq_pitch, os_ld, (const int*)cu,          \
                     (const int*)sidx, sidx_stride, sidx_width, (const int*)nacc,            \
                     (const unsigned short*)z, z_pitch, (const float*)nw, neps, nact, H, Hg,   \
                     scale, thr, cv)
#define RT_LAUNCH(NM, NTC, SDTC)                                                              \
  do { if (chain) RT_LAUNCH_CH(NM, NTC, SDTC, r4dchain);                                       \
       else       RT_LAUNCH_CH(NM, NTC, SDTC, HaloUnchained); } while (0)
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
// Shared operand helpers: r3d_gdn_args.h. Operand enums use an OPD_ prefix because RU_K and RU_V
// are kernel constants.
/* ------------------------------------------------------------------ recurrent update */

enum { OPD_RU_Q = 0, OPD_RU_K, OPD_RU_V, OPD_RU_A, OPD_RU_B, OPD_RU_ALOG, OPD_RU_DTB, OPD_RU_STATE, OPD_RU_SIDX, OPD_RU_NACC, OPD_RU_CU,
       OPD_RU_Z, OPD_RU_NORMW, OPD_RU_O, OPD_RU_OQ, OPD_RU_OS };

/* The op's `state_form`: 1 for anchor, 0 for per_candidate (also the default), -1 for a form this
 * kernel does not implement. The pool behind `state` was sized for the declared form. */
static int ru_state_form(const RadArgs* a) {
    const char* sf = r3dh_gets(a, "state_form");
    if (!sf || std::strcmp(sf, "per_candidate") == 0) return 0;
    return std::strcmp(sf, "anchor") == 0 ? 1 : -1;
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
    if (gdn_dims_ok() != RAD_OK) return R3DH_NO(RAD_E_SHAPE);
    const RadTensor* x     = r3dh_opt(a, OPD_CR_X);
    const RadTensor* cw    = r3dh_opt(a, OPD_CR_CW);
    const RadTensor* cb    = r3dh_opt(a, OPD_CR_CB);
    const RadTensor* cst   = r3dh_opt(a, OPD_CR_CSTATE);
    const RadTensor* cidx  = r3dh_opt(a, OPD_CR_CIDX);
    const RadTensor* ta    = r3dh_opt(a, OPD_CR_A);
    const RadTensor* tb    = r3dh_opt(a, OPD_CR_B);
    const RadTensor* alog  = r3dh_opt(a, OPD_CR_ALOG);
    const RadTensor* dtb   = r3dh_opt(a, OPD_CR_DTB);
    const RadTensor* state = r3dh_opt(a, OPD_CR_STATE);
    const RadTensor* sidx  = r3dh_opt(a, OPD_CR_SIDX);
    const RadTensor* nacc  = r3dh_opt(a, OPD_CR_NACC);
    const RadTensor* cu    = r3dh_opt(a, OPD_CR_CU);
    const RadTensor* z     = r3dh_opt(a, OPD_CR_Z);
    const RadTensor* nw    = r3dh_opt(a, OPD_CR_NORMW);
    const RadTensor* o     = r3dh_opt(a, OPD_CR_O);
    const RadTensor* oq    = r3dh_opt(a, OPD_CR_OQ);
    const RadTensor* os    = r3dh_opt(a, OPD_CR_OS);
    /* The row norm is required: the fold is the decode shape, one workgroup per (sequence, value
     * head). */
    if (!x || !cw || !cst || !cidx || !ta || !tb || !alog || !dtb || !state || !sidx || !cu ||
        !z || !nw || !o)
        return R3DH_NO(RAD_E_INVAL);
    if ((oq != nullptr) != (os != nullptr)) return R3DH_NO(RAD_E_INVAL);
    if (had && (!oq || oq->dtype != RAD_I8)) return R3DH_NO(RAD_E_INVAL);
    if (x->rank != 2 || cst->rank != 3 || o->rank != 3 || ta->rank != 2 || tb->rank != 2)
        return R3DH_NO(RAD_E_SHAPE);
    if (state->rank < 2 || sidx->rank < 1 || cidx->rank < 1) return R3DH_NO(RAD_E_SHAPE);

    int N = 0;
    int rc = seqs_of(cu, &N);
    if (rc != RAD_OK) return rc;
    if (sidx->shape[0] != N) return R3DH_NO(RAD_E_SHAPE);
    R3DH_DT(sidx, RAD_I32);
    R3DH_DT(nacc, RAD_I32);
    const int sidx_w = sidx->rank >= 2 ? (int)sidx->shape[1] : 1;
    if (sidx_w < 1) return R3DH_NO(RAD_E_SHAPE);
    if (cidx->shape[0] < N) return R3DH_NO(RAD_E_SHAPE);
    R3DH_DT(cidx, RAD_I32);

    /* Head geometry from o ([tokens, H, V]) and x ([q | k | v] columns, 2 Hg K + H V wide). */
    const long long T  = o->shape[0];
    const long long H  = o->shape[1];
    const long long V  = o->shape[2];
    const long long K  = r3dh_geti_or(a, "head_k", 0);
    if (K != RU_K || V != RU_V || r3dh_geti_or(a, "head_v", 0) != RU_V) return R3DH_NO(RAD_E_SHAPE);
    if (x->shape[0] != T) return R3DH_NO(RAD_E_SHAPE);
    const long long conv_dim = x->shape[1];
    if (H <= 0 || conv_dim <= H * V || (conv_dim - H * V) % (2 * K)) return R3DH_NO(RAD_E_SHAPE);
    const long long Hg = (conv_dim - H * V) / (2 * K);
    if (H % Hg) return R3DH_NO(RAD_E_SHAPE);
    const long long nhv = r3dh_geti_or(a, "n_head_v", 0);
    if (nhv > 0 && nhv != H) return R3DH_NO(RAD_E_SHAPE);
    if ((long long)N * Hg > (long long)kMaxConvCtr) return R3DH_NO(RAD_E_SHAPE);
    /* `group` 256 (the `_had` op alone): one scale per two value heads, whose arrival counters
     * share the block with the key heads'. */
    const long long qgrp = r3dh_geti_or(a, "group", RU_V);
    const bool wide = had && qgrp == 2 * RU_V;
    if (had && qgrp != RU_V && !wide) return R3DH_NO(RAD_E_UNSUPPORTED);
    if (wide && (H % 2 || (long long)N * Hg > (long long)kRuPairCtr ||
                 (long long)N * (H / 2) > (long long)kRuPairCtr))
        return R3DH_NO(RAD_E_SHAPE);

    const long long xpitch = r3dh_row_pitch(x);
    if (xpitch < 0) return R3DH_NO(RAD_E_STRIDE);
    if (!r3dh_contig(cw) || !r3dh_contig(o)) return R3DH_NO(RAD_E_STRIDE);
    const long long ab_stride = r3dh_row_pitch(ta);
    if (ab_stride < 0 || r3dh_row_pitch(tb) != ab_stride) return R3DH_NO(RAD_E_STRIDE);

    R3DH_DT(x, RAD_BF16); R3DH_DT(cb, RAD_BF16); R3DH_DT(cst, RAD_BF16);
    R3DH_DT(ta, RAD_BF16); R3DH_DT(tb, RAD_BF16); R3DH_DT(o, RAD_BF16); R3DH_DT(z, RAD_BF16);
    R3DH_DT(alog, RAD_F32); R3DH_DT(dtb, RAD_F32); R3DH_DT(nw, RAD_F32);
    if (cw->dtype != RAD_BF16 && cw->dtype != RAD_F32) return R3DH_NO(RAD_E_DTYPE);
    if (state->dtype != RAD_F32 && state->dtype != RAD_F16) return R3DH_NO(RAD_E_DTYPE);
    if (oq) {
        if (oq->dtype != RAD_F8E4M3 && oq->dtype != RAD_I8) return R3DH_NO(RAD_E_DTYPE);
        R3DH_DT(os, RAD_F32);
        if (!r3dh_contig(oq)) return R3DH_NO(RAD_E_STRIDE);
    }

    /* The window as in gdn_conv_update: max_query_len = state_len_max - (width - 2), and it must
     * fit RU_CVT, since the fold holds the tokens in registers. */
    if (r3dh_geti_or(a, "conv_width", 0) != R3DH_GDN_CONV_W) return R3DH_NO(RAD_E_UNSUPPORTED);
    const long long mql = cst->shape[2] - (R3DH_GDN_CONV_W - 2);
    if (mql < 1) return R3DH_NO(RAD_E_SHAPE);
    if (mql > (tree ? RU_TMAX : RU_CVT)) return R3DH_NO(RAD_E_UNSUPPORTED);
    const RadTensor* par = tree ? r3dh_opt(a, OPD_CR_PAR) : nullptr;
    if (tree) {
        if (!par || !par->data) return R3DH_NO(RAD_E_INVAL);
        if (par->dtype != RAD_I32) return R3DH_NO(RAD_E_DTYPE);
        if (r3dh_numel(par) < T) return R3DH_NO(RAD_E_SHAPE);
        /* The tree instances are compiled for bf16 conv weights alone. */
        if (cw->dtype != RAD_BF16) return R3DH_NO(RAD_E_UNSUPPORTED);
    }

    /* The recurrent half's checks, as in r3d_rad_gdn_recurrent_update. */
    const int anc = ru_state_form(a);
    if (anc < 0) return R3DH_NO(RAD_E_UNSUPPORTED);
    const float scale = (float)r3dh_getf(a, "scale", 1.0);
    const float thr   = (float)r3dh_getf(a, "softplus_thr", 20.0);
    const float neps  = (float)r3dh_getf(a, "eps", 0.0);
    const int   nact  = r3dh_act_code(a, "act", "norm_act", 0);
    if (nact < 0) return R3DH_NO(RAD_E_INVAL);
    if ((float)r3dh_getf(a, "l2_eps", 1e-6) != 1e-6f) return R3DH_NO(RAD_E_UNSUPPORTED);
    const long long z_row = gn_row_pitch(z, H * V);
    if (z_row < 0) return R3DH_NO(RAD_E_STRIDE);

    RuConv cv{};
    cv.x = (const unsigned short*)x->data;  cv.xpitch = (long)xpitch;
    cv.w = cw->data; cv.b = cb ? (const unsigned short*)cb->data : nullptr;
    cv.cs = (unsigned short*)cst->data;
    cv.cs_seq = (long)cst->stride[0]; cv.cs_dim = (long)cst->stride[1];
    cv.cs_tok = (long)cst->stride[2];
    cv.cidx = (const int*)cidx->data; cv.ci_stride = (long)cidx->stride[0];
    cv.ctr = ru_conv_ctr(s, o->data);
    if (!cv.ctr) return R3DH_NO(RAD_E_NOMEM);

    if (tree) {
        if (anc != 1) return R3DH_NO(RAD_E_UNSUPPORTED);
        cv.par = (const int*)par->data;
        return ru_conv_recurrent_tree_launch(
            cv, ta->data, tb->data, (long)ab_stride, alog->data, dtb->data, state->data,
            (long)state->stride[0], (long)state->stride[1], o->data, oq ? oq->data : nullptr,
            os ? os->data : nullptr, oq ? (long)r3dh_row_pitch(oq) : 0,
            os ? (long)r3dh_row_pitch(os) : 0, cu->data, sidx->data, (long)sidx->stride[0], sidx_w,
            nacc ? nacc->data : nullptr, z->data, (long)z_row, nw->data, neps, nact, N, (int)H,
            (int)Hg, scale, thr, state->dtype == RAD_F16 ? 1 : 0, s,
            wide ? 3 : had ? 2 : oq && oq->dtype == RAD_I8 ? 1 : 0,
            r3dh_geti_or(a, "chain", 0) != 0);
    }
    return R3DH_NO(RAD_E_UNSUPPORTED);
}

/* The fold over a tree verify (rad_drafter_tree): operand 18 is `spec_parent`. */
extern "C" int r3d_rad_gdn_conv_recurrent_update_tree(const RadArgs* a, RadStream s) {
    return gdn_conv_recurrent_entry(a, s, false, true);
}

/* The `_had_tree` op runs this fold and then the quantiser as two launches
 * (r3d_gdn_conv_recurrent_update_had_tree.hip), so its codes are had_quant_act_i8g's bytes, not
 * this kernel's `had` epilogue. */
