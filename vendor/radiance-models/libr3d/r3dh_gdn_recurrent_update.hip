// r3dh_gdn_recurrent_update_k128_v128_bf16_fp32state.hip -- the gated-delta-net recurrent state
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
#include "r3dh_common.h"       // bf16_to_f32 / f32_to_bf16, r3dh_xor_lane
#include "r3dh_chain.h"
#include "r3dh_gdn_conv_tap.h"
#include "r3dh_q8.h"         // the 8-bit codes the folded quantiser writes: E4M3 or int8
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>

#include "r3dh_gdn_step.h"

/* r3dh_gdn_recurrent_update_kernel's chained form (r3dh_chain.h): the body above, bracketed so every block waits once and adds once. */
template <int ABF16, int NORM, int VS, int NT, int ANC, int STG = 0, int SDT = 0,
          int CV = 0, class CH = HaloUnchained>
__global__ __launch_bounds__(RU_V / VS * 2)
void r3dh_gdn_recurrent_update_kernel(const unsigned short* __restrict__ q,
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
    if (CH::on) r3dh_chain_wait();
    ru_update_body<ABF16, NORM, VS, NT, ANC, STG, SDT, CV, false>(q, k, v, av, bv, ab_stride, A_log, dt_bias, state, st_slot, st_head, o, oq, os, oq_pitch, os_ld, cu, sidx, sidx_stride, sidx_width, naccept, zg, zg_pitch, nw, neps, nact, H, Hg, scale, sp_thr, cv);
    if (CH::on) r3dh_chain_done();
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
  hipLaunchKernelGGL((r3dh_gdn_recurrent_update_kernel<AB, NM, VSC, NTC, ANCC, STGC, SDTC>),   \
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

extern "C" int r3dh_gdn_recurrent_update_k128_v128_bf16_fp32state(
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
// reset by the last arriver of each group. As with split_ctr in r3dh_gemm_fp8a8.hip, launches
// sharing a block must not overlap: different streams get different blocks, and launches on one
// stream sharing an output are ordered by their dependency.
constexpr unsigned kMaxConvCtr = 4096;

// The blocks live as long as their output's memory: the core reports each device range it frees
// (rad_plugin_freed below), and the blocks of outputs inside it go, since nothing launched against
// that memory runs any more. A process that loads and unloads models would otherwise keep every
// engine's blocks.
struct ConvBlock { unsigned int* p; int dev; };
static std::mutex g_conv_mu;
static std::map<std::pair<RadStream, const char*>, ConvBlock> g_conv;

static unsigned int* ru_conv_ctr(RadStream s, const void* out) {
  std::lock_guard<std::mutex> lk(g_conv_mu);
  const auto key = std::make_pair(s, static_cast<const char*>(out));
  if (auto it = g_conv.find(key); it != g_conv.end()) return it->second.p;
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess) return nullptr;
  void* p = nullptr;
  if (hipMalloc(&p, (size_t)kMaxConvCtr * sizeof(unsigned int)) != hipSuccess) return nullptr;
  // Zero before any launch reads it. In the engine hipMemset is the AQL backend's and has finished
  // when it returns (core/device/aql.cpp); under HIP's own runtime (r3dh_selftest) it runs on the
  // null stream, which a non-blocking stream does not wait for, so wait here.
  if (hipMemset(p, 0, (size_t)kMaxConvCtr * sizeof(unsigned int)) != hipSuccess ||
      hipDeviceSynchronize() != hipSuccess) {
    (void)hipFree(p);
    return nullptr;
  }
  g_conv.emplace(key, ConvBlock{ (unsigned int*)p, dev });
  return (unsigned int*)p;
}

extern "C" void rad_plugin_freed(const void* base, int64_t bytes) {
  const char* lo = static_cast<const char*>(base);
  const char* hi = lo + bytes;
  std::lock_guard<std::mutex> lk(g_conv_mu);
  int was = 0;
  (void)hipGetDevice(&was);
  for (auto it = g_conv.begin(); it != g_conv.end();) {
    if (it->first.second >= lo && it->first.second < hi) {
      (void)hipSetDevice(it->second.dev);
      (void)hipFree(it->second.p);
      it = g_conv.erase(it);
    } else {
      ++it;
    }
  }
  (void)hipSetDevice(was);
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
#define RC_LAUNCH_NM(NM, NTC, ANCC, SDTC) \
  do { if (chain) RC_LAUNCH_CH(NM, NTC, ANCC, SDTC, r4dchain); \
       else       RC_LAUNCH_CH(NM, NTC, ANCC, SDTC, HaloUnchained); } while (0)
#define RC_LAUNCH_CH(NM, NTC, ANCC, SDTC, CH)                                                 \
  hipLaunchKernelGGL((r3dh_gdn_recurrent_update_kernel<1, NM, 1, NTC, ANCC, 0, SDTC, 1, CH>),       \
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
// Shared operand helpers: r3dh_gdn_args.h. Operand enums use an OPD_ prefix because RU_K and RU_V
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

extern "C" int r3dh_rad_gdn_recurrent_update(const RadArgs* a, RadStream s) {
    if (gdn_dims_ok() != RAD_OK) return R3DH_NO(RAD_E_SHAPE);
    const RadTensor* q     = r3dh_opt(a, OPD_RU_Q);
    const RadTensor* k     = r3dh_opt(a, OPD_RU_K);
    const RadTensor* v     = r3dh_opt(a, OPD_RU_V);
    const RadTensor* ta    = r3dh_opt(a, OPD_RU_A);
    const RadTensor* tb    = r3dh_opt(a, OPD_RU_B);
    const RadTensor* alog  = r3dh_opt(a, OPD_RU_ALOG);
    const RadTensor* dtb   = r3dh_opt(a, OPD_RU_DTB);
    const RadTensor* state = r3dh_opt(a, OPD_RU_STATE);
    const RadTensor* sidx  = r3dh_opt(a, OPD_RU_SIDX);
    const RadTensor* nacc  = r3dh_opt(a, OPD_RU_NACC);
    const RadTensor* cu    = r3dh_opt(a, OPD_RU_CU);
    const RadTensor* z     = r3dh_opt(a, OPD_RU_Z);
    const RadTensor* nw    = r3dh_opt(a, OPD_RU_NORMW);
    const RadTensor* o     = r3dh_opt(a, OPD_RU_O);
    const RadTensor* oq    = r3dh_opt(a, OPD_RU_OQ);
    const RadTensor* os    = r3dh_opt(a, OPD_RU_OS);
    if (!q || !k || !v || !ta || !tb || !alog || !dtb || !state || !sidx || !cu || !o)
        return R3DH_NO(RAD_E_INVAL);
    if (q->rank != 3 || k->rank != 3 || v->rank != 3 || o->rank != 3) return R3DH_NO(RAD_E_SHAPE);
    if (state->rank < 2 || sidx->rank < 1 || ta->rank != 2 || tb->rank != 2) return R3DH_NO(RAD_E_SHAPE);

    /* N comes from cu (the kernel reads cu[n + 1] for every n in the grid); state_idx is checked
     * against it. */
    int N = 0;
    int rc = seqs_of(cu, &N);
    if (rc != RAD_OK) return rc;
    if (sidx->shape[0] != N) return R3DH_NO(RAD_E_SHAPE);
    R3DH_DT(sidx, RAD_I32);
    R3DH_DT(nacc, RAD_I32);
    const int sidx_w = sidx->rank >= 2 ? (int)sidx->shape[1] : 1;
    if (sidx_w < 1) return R3DH_NO(RAD_E_SHAPE);

    const long long ab_stride = r3dh_row_pitch(ta);
    if (ab_stride < 0 || r3dh_row_pitch(tb) != ab_stride) return R3DH_NO(RAD_E_STRIDE);
    if (!r3dh_contig(q) || !r3dh_contig(k) || !r3dh_contig(v) || !r3dh_contig(o))
        return R3DH_NO(RAD_E_STRIDE);

    const long long Hg = q->shape[1];
    const long long K  = q->shape[2];
    const long long H  = v->shape[1];
    const long long V  = v->shape[2];
    if (H == 0 || Hg == 0 || H % Hg) return R3DH_NO(RAD_E_SHAPE);

    const int anc = ru_state_form(a);
    if (anc < 0) return R3DH_NO(RAD_E_UNSUPPORTED);

    const float scale = (float)r3dh_getf(a, "scale", 1.0);
    const float thr   = (float)r3dh_getf(a, "softplus_thr", 20.0);
    /* Folded gated norm parameters. */
    const float neps  = (float)r3dh_getf(a, "eps", 0.0);
    const int   nact  = r3dh_act_code(a, "act", "norm_act", 0);
    if (nact < 0) return R3DH_NO(RAD_E_INVAL);
    /* The l2 norm epsilon is compiled in, as in r3dh_rad_gdn_conv_prep. */
    if ((float)r3dh_getf(a, "l2_eps", 1e-6) != 1e-6f) return R3DH_NO(RAD_E_UNSUPPORTED);
    /* State width from the cache's dtype, as in the chunk scan. */
    const int   sfp16 = state->dtype == RAD_F16;
    const int   ab_is_bf16 = (ta->dtype == RAD_BF16) ? 1 : 0;
    if (tb->dtype != ta->dtype) return R3DH_NO(RAD_E_DTYPE);
    /* Optional n_head_v must agree with the value tensor. */
    const long long nhv = r3dh_geti_or(a, "n_head_v", 0);
    if (nhv > 0 && nhv != H) return R3DH_NO(RAD_E_SHAPE);

    /* bf16 q/k/v/out/z; f32 or f16 state; fp32 A_log, dt_bias and norm weight. */
    R3DH_DT(q, RAD_BF16); R3DH_DT(k, RAD_BF16); R3DH_DT(v, RAD_BF16); R3DH_DT(o, RAD_BF16);
    R3DH_DT(z, RAD_BF16);
    if (state->dtype != RAD_F32 && state->dtype != RAD_F16) return R3DH_NO(RAD_E_DTYPE);
    R3DH_DT(alog, RAD_F32); R3DH_DT(dtb, RAD_F32); R3DH_DT(nw, RAD_F32);

    /* The folded quantiser needs oq and os together, and the fused norm: without it a head's rows
     * may be split across workgroups (VS > 1), and a group amax cannot span workgroups. */
    if ((oq != nullptr) != (os != nullptr)) return R3DH_NO(RAD_E_INVAL);
    if (oq) {
        if (!z || !nw) return R3DH_NO(RAD_E_UNSUPPORTED);
        if (V != 128) return R3DH_NO(RAD_E_SHAPE);
        if (oq->dtype != RAD_F8E4M3 && oq->dtype != RAD_I8) return R3DH_NO(RAD_E_DTYPE);
        R3DH_DT(os, RAD_F32);
        if (!r3dh_contig(oq)) return R3DH_NO(RAD_E_STRIDE);
    }

    /* z may be a column view of the fused in-projection (rad_block_gdn_fp8.h): tokens are z_row
     * elements apart, not H*V. */
    const long long z_row = z ? gn_row_pitch(z, H * V) : 0;
    if (z && z_row < 0) return R3DH_NO(RAD_E_STRIDE);

    /* Slot and head strides come from the tensor, so a cache with padded slots is served too
     * (see the header); the engine's own state cache is dense ([n_states, H, V, K] per layer). */
    return R3DH_RAW(ru_update_launch(
        q->data, k->data, v->data, ta->data, tb->data, (long)ab_stride, ab_is_bf16,
        alog->data, dtb->data, state->data,
        (long)state->stride[0], (long)state->stride[1],
        o->data, oq ? oq->data : nullptr, os ? os->data : nullptr,
        oq ? (long)r3dh_row_pitch(oq) : 0, os ? (long)r3dh_row_pitch(os) : 0,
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

extern "C" int r3dh_rad_gdn_conv_recurrent_update(const RadArgs* a, RadStream s) {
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

    const long long xpitch = r3dh_row_pitch(x);
    if (xpitch < 0) return R3DH_NO(RAD_E_STRIDE);
    if (!r3dh_contig(cw) || !r3dh_contig(o)) return R3DH_NO(RAD_E_STRIDE);
    const long long ab_stride = r3dh_row_pitch(ta);
    if (ab_stride < 0 || r3dh_row_pitch(tb) != ab_stride) return R3DH_NO(RAD_E_STRIDE);

    R3DH_DT(x, RAD_BF16); R3DH_DT(cw, RAD_BF16); R3DH_DT(cb, RAD_BF16); R3DH_DT(cst, RAD_BF16);
    R3DH_DT(ta, RAD_BF16); R3DH_DT(tb, RAD_BF16); R3DH_DT(o, RAD_BF16); R3DH_DT(z, RAD_BF16);
    R3DH_DT(alog, RAD_F32); R3DH_DT(dtb, RAD_F32); R3DH_DT(nw, RAD_F32);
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
    if (mql > RU_CVT) return R3DH_NO(RAD_E_UNSUPPORTED);

    /* The recurrent half's checks, as in r3dh_rad_gdn_recurrent_update. */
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
    cv.w = (const unsigned short*)cw->data; cv.b = cb ? (const unsigned short*)cb->data : nullptr;
    cv.cs = (unsigned short*)cst->data;
    cv.cs_seq = (long)cst->stride[0]; cv.cs_dim = (long)cst->stride[1];
    cv.cs_tok = (long)cst->stride[2];
    cv.cidx = (const int*)cidx->data; cv.ci_stride = (long)cidx->stride[0];
    cv.ctr = ru_conv_ctr(s, o->data);
    if (!cv.ctr) return R3DH_NO(RAD_E_NOMEM);

    return ru_conv_recurrent_launch(
        cv, ta->data, tb->data, (long)ab_stride, alog->data, dtb->data, state->data,
        (long)state->stride[0], (long)state->stride[1], o->data, oq ? oq->data : nullptr,
        os ? os->data : nullptr, oq ? (long)r3dh_row_pitch(oq) : 0,
        os ? (long)r3dh_row_pitch(os) : 0, cu->data, sidx->data, (long)sidx->stride[0], sidx_w,
        nacc ? nacc->data : nullptr, z->data, (long)z_row, nw->data, neps, nact, N, (int)H,
        (int)Hg, scale, thr, state->dtype == RAD_F16 ? 1 : 0, s,
        oq && oq->dtype == RAD_I8 ? 1 : 0, anc != 0, r3dh_geti_or(a, "chain", 0) != 0);
}
