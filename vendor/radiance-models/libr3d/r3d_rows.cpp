/* r3d_rows.cpp -- the libr3d row table: what each kernel computes and for which geometry.
 *
 * One row per (kernel, band). A row is a `RadKernelInfo`: names, prose, the geometry it serves as
 * constraints, the tuning axes and the entry points that launch it. The engine reads this table at
 * load, matches a requested op and geometry against it and ranks the candidates by `priority`. It
 * never calls into this file to select, and nothing outside libr3d names libr3d's kernels.
 *
 * ============================================================ the schema table
 *
 * The first plugin in hierarchy order to declare an op fixes its schema, and a plugin whose schema
 * disagrees is refused at load (rad_abi.h, spec §2.3): arguments are positional, so two schemas
 * would give one call two meanings. libref declares the vocabulary (`docs/OPS.md`), so every schema
 * below is libref's: the same keys, types, requiredness, operand roles and optionality, in the same
 * order. The prose describes this library's rows; the loader compares only the positional slots.
 *
 * libr3d declares no new op: an op declared only by a kernel plugin has no reference to be checked
 * against.
 *
 * ============================================================ the constraint table
 *
 * A constraint is a necessary condition on the geometry (spec §2.1). An operand's dtype is a
 * property of the call, and the shim checks it on the tensor. Constraints state what the kernel
 * cannot do (the divisibility its lane map assumes, the band its grid is sized for, the scheme its
 * decoders implement) and what the selector needs to choose between rows. A constraint the kernel
 * does not actually honour is a promise the tests will break.
 *
 * ============================================================ rows are positional
 *
 * `RadKernelInfo` is initialised positionally, as `rad_abi.h` requires: a field added anywhere but
 * the end shifts every later initialiser, and because `nullptr` converts to any function pointer,
 * part of the shift still compiles. Unused trailing slots are left off and zero-initialised. A row's
 * entry points are, in order: init, fini, launch, scratch, layout, relayout, opd_shape, unrelayout,
 * replaces.
 *
 * The `layout` and `relayout` hooks here only present the container's own planes as the joined
 * operands they store (the w2a8 row's `b_scale`, the fp8 weight's codes and scale, the logits head)
 * and repack nothing, so a container converted on this card keeps row-major codes and scales. A
 * dot2 GEMM reads a weight in stored order; libr4d's fragment permutations exist for WMMA, which
 * these kernels do not use (see r3d_common.h).
 *
 * Pure host C++ (no r3d.h, no HIP), so the table compiles and can be tested without ROCm.
 */

#include "r3d_plugin.h"
#include "rad_op_schemas.h"
#include "r3d_i8_gemm_rows.h"
#include "rad_abi_layout.h"
#include "rad_row_macros.h"
#ifdef R3D_EXPERT_IQR
#include "r3dh_moe_iqr.h"
#endif

#ifndef R3D_BUILD_TARGET
#define R3D_BUILD_TARGET "gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151"
#endif

#include <dirent.h>
#include <unistd.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

/* Parameter spellings for libr3d-local schemas. */
#define P_INT(k)   { (k), RAD_P_INT, RAD_REQUIRED }
#define P_INTO(k)  { (k), RAD_P_INT, RAD_OPTIONAL }
#define P_INTD(k)  { (k), RAD_P_INT, RAD_DERIVED }
/* The sequence-chunk parameter: derived, and the one the core reads by meaning (RAD_PROLE_SEQ_CHUNK).
 * Roles are part of a schema, so this must match libref's spelling, not only P_INTD's. */
#define P_CHUNK(k) { (k), RAD_P_INT, RAD_DERIVED, RAD_PROLE_SEQ_CHUNK }
#define P_STR(k)   { (k), RAD_P_STR, RAD_REQUIRED }
#define P_STRO(k)  { (k), RAD_P_STR, RAD_OPTIONAL }
#define P_F64(k)   { (k), RAD_P_F64, RAD_REQUIRED }
#define P_F64O(k)  { (k), RAD_P_F64, RAD_OPTIONAL }

#define SCHEMA(op, p, o, doc) { (op), ROW(p), ROW(o), (doc) }

/* ================================================================== schemas
 *
 * Operand names are diagnostics only; roles and optionality are positional and must match.
 * Operand names may differ from libref's (`b` for a gate, say) without changing the schema.
 */

/* --- norms and elementwise --- */

/* `s` is a weight operand, as the reference declares it: the issue resolves a handle and waits on
 * the mover, because a scale plane comes from the container or a quantiser, not from a buffer the
 * planner allocated for the step. The loader compares roles positionally, so declaring it IN would
 * get the whole library refused. */

/* --- the model's odds and ends --- */
/* rotary_offset and inverse (ERNIE-5.5's rotated tail and its inverse rotation) are mirrored
 * positionally; this library serves only their defaults, 0 and 0, and refuses others. */

/* --- quantisation --- */
/* quant_act_fp8's: `ue8m0` (power-of-two scales) mirrored positionally; only 0 is served here. */

 /* router_topk_scatter: the pair as one op -- logits, the selection (expert_ids, expert_w), and
  * the sort (sorted_tok, expert_offset, expert_count). */

 /* router_gemm_topk_scatter: the router's GEMM before that pair, with the shared expert's
  * one-column gate beside it -- `gemm_nt` [M, K] x [n_expert, K]^T, `router_topk_scatter` over its
  * output, and, with `gate_b` and `gate` present, `gemm_nt` at N = 1 over the same input. N is
  * implied (n_expert, 1). The logits stay an output: the routing report and debug paths read them
  * after the step. */
static const RadOperandSpec oRouterGemmTopkScatter[] = {
    { "a",             RAD_OPD_IN,     0 },
    { "b",             RAD_OPD_WEIGHT, 0 },
    { "gate_b",        RAD_OPD_WEIGHT, 1 },
    { "logits",        RAD_OPD_OUT,    0 },
    { "expert_ids",    RAD_OPD_OUT,    0 },
    { "expert_w",      RAD_OPD_OUT,    0 },
    { "sorted_tok",    RAD_OPD_OUT,    0 },
    { "expert_offset", RAD_OPD_OUT,    0 },
    { "expert_count",  RAD_OPD_OUT,    0 },
    { "gate",          RAD_OPD_OUT,    1 },
};
static const RadParamSpec pRouterGemmTopkScatter[] = {
    P_INT("M"), P_INT("K"), P_INT("n_expert"), P_INTO("n_local"),
    P_INT("top_k"), P_INT("norm"), P_STR("dtype"),
    P_INTO("expert_base"),
    P_STRO("protect"),
};

 /* router_sigmoid_topk: the GLM-style router -- logits, the per-expert correction bias, and the
  * selection (expert_ids, expert_w). */
/* gate_cap and up_cap are SiTU's (docs/OPS.md); the kernel refuses them when set. */

/* --- gemm --- */
/* gemm_nt_f32's: `w_dtype` (bf16 weights) mirrored positionally; only f32, the default, is
 * served here. */

/* gemm_nt_f32 reuses oGemm: its operands are byte-identical to libr4d's, and the loader compares
 * positionally. */

/* gemm_nt_bias: gemm_nt with a per-column bias, an optional activation ("none", "gelu",
 * "gelu_tanh", "lrelu", "lrelu001", "mish", "sigmoid") and an optional residual (absent as a null
 * operand). */
static const RadParamSpec pGemmBias[] = { P_INT("M"), P_INT("N"), P_INT("K"), P_STR("dtype"),
                                          P_STRO("act") };
static const RadOperandSpec oGemmBias[] = { { "a", RAD_OPD_IN, 0 },
                                            { "b", RAD_OPD_WEIGHT, 0 },
                                            { "bias", RAD_OPD_WEIGHT, 0 },
                                            { "res", RAD_OPD_IN, 1 },
                                            { "y", RAD_OPD_OUT, 0 } };

/* --- gated-delta-net --- */

/* The optionals unite gdn_conv_prep's and gdn_conv_update's contracts: `has_init` serves
 * prefill, `num_accepted` decode. */
/* causal_conv1d: libref's schema, ple_conv's without `dilation` and `resid`. */

 /* moe_gather: fold the expert outputs back to the token. y_expert [Te, n], expert_w [Mw, top_k],
  * the slot table (sorted_tok), the optional shared arm, and y [M, n]. */

/* moe_gemm_q: the grouped quantised GEMM, libref's schema. The experts are weight tables
 * (RAD_OPD_WTAB): the even experts in `w` / `w_scale`, the odd in `w_odd` / `w_odd_scale`, expert e
 * at entry e/2 (r3d_moe_tab.h). */
/* `a_group` is an int8 activation's scale group, which no row here reads: the dtypes this library
 * serves take E4M3 or int4 activations, and the op's schema is one for every library. */

/* moe_gemm_q dtype w4a8: the grouped int4 GEMM (r3d_moe_gemm_w4a8.hip) is a row of the moe_gemm_q
 * op above (two's-complement int4 experts, a bf16 scale per (row, 128 of K), bf16 out; the int8 or
 * E4M3 activation arm is picked by `a`'s dtype). It reuses moe_gemm_q's ten-operand parity schema. */

 /* moe_gemm: the grouped GEMM with unquantised experts, libref's schema; one weight table. */

/* gdn_conv_recurrent_update: the decode conv and the recurrent update as one kernel, the
 * convolution's operands then the recurrence's minus q, k and v (never materialised). */

/* ================================================================== the vocab and the sampler
 *
 * The vocab and sampler schemas, transcribed from libref. `r3d_selftest`'s schema phase compares
 * every declared schema against libref's, slot for slot, when the library loads, so a misspelled
 * key is caught at load rather than when a row first uses it.
 *
 * The sampler's behaviour is fully specified: the candidate set, the top-k tie-break, the order of
 * the renormalisations and the seeded draw are all observable, and libref is the oracle for each.
 */

/* The gated MLP's activation as llama-family graphs emit it: one fused [M, 2n] projection, the
 * gate half activated and multiplied by the other half. `act_mul` is the same arithmetic over two
 * operands; an architecture emits one op or the other. */

/* The gated MLP band: one weight of N = 2n rows (gate first, then up), with the GEMM, the gate and
 * the output quantiser in one launch so the [M, N] intermediate is never stored. `act` is a required
 * string because an implementation compiles one gate; an optional key would let a row resolve for a
 * gate it does not have. */
/* The vocabulary projection's schema, slot for slot with the reference's: the geometry is the
 * head's (`n_vocab` x `n_embd`), the dtype is the activation's, and `logits` is f32, which is why
 * the op is separate from gemm_nt. */

/* DFlash2's candidate walk: a draft block of `steps` proposals with `top_k` candidates each,
 * rescored against the target's rank-d codebooks. `anchor_stride` is optional and defaults to 1.
 * `hp` is an optional per-edge scaling of the predecessor's codebook row; absent, it is a plane of
 * ones, as the reference computes. */

/* Paged attention. `block_size` is RAD_DERIVED (the container's cache geometry, admitted by a
 * constraint that only refuses its absence). `n_head`, `max_seqs`, `max_ctx` and `prefill_fp8` are
 * listed because a plugin's scratch hook sizes the split-KV buffer from them and both libraries must
 * agree on the parameter list; libref ignores them. */

/* w_stride and w_offset (ERNIE-5.5's asymmetric K|V rows) mirrored positionally; only their
 * defaults, 2 * head_dim and 0 (absorb) or head_dim (expand), are served here. */

/* The row's top-R over a vocabulary slice, and the sampler's stages. The history stages write this
 * rank's columns and read global ids, so they carry `vocab_off`; the narrowing stages work on the
 * candidate set the top-k produced and need only its width. */

/* The fused norm-quantiser from the model unit, libref's slot for slot. `residual` is INOUT because
 * the sum it stores is the one the variance reads. */
/* `residual` is optional because the op has a no-residual form (the launcher's `res` pointer is 0);
 * libref declares it INOUT optional and the loader compares the flag. */

/* --- new Tier-1 ops --- */
#define R3DH_STR(v)  #v
#define R3DH_XSTR(v) R3DH_STR(v)
#define R3DH_AR_WIDE_ONESHOT_MAX_ELEMS 524288
#define R3DH_AR_8RANK_ONESHOT_MAX_ELEMS 8192
#define R3DH_AR_TWOSHOT_WIDE_MAX_ELEMS 268435456
#define R3DH_I8_GROUP_WIDE 256

/* ================================================================== tuning
 *
 * The axes a kernel is instantiated along, measured per card by `rad-tune` (spec §15). Without a
 * matrix instruction to size a tile against, the rows have few axes: how the work is split across
 * the card and how the weight stream is read.
 */

/* Split-K. 0 is not a point in the space but the kernel's rule, "the largest split legal at this
 * K" (r3d_args.h: libr3d's tunables). */
static const int64_t kSk[] = { 0, 1, 2, 4, 8, 16 };
/* Waves per block. 8 is 256 threads, which is the largest block that keeps the register budget of
 * a wave-per-N-tile kernel inside gfx11's 1024 VGPRs a SIMD at four waves. */
static const int64_t kWv[] = { 1, 2, 4, 8 };
/* Non-temporal weight streaming: a decode GEMM reads a weight once per token, so the L2 serves
 * latency, not reuse. RDNA3 has no transposed-load instruction, so this axis only switches the cache
 * hints on the plain 128-bit stream. */
static const int64_t kNt[] = { 0, 1 };
/* The implementation arm. 0 is the dot2 pair path the row has always run; 1 is the 16x16x16
 * wave matrix (V_WMMA) where the ISA has a tile for the row's dtype. The arm is a point like
 * the rest: the tuner walks it per shape per machine, an untuned install runs the dot2 arm,
 * and a dtype with no tile simply has no legal point 1 (gemm_tune_valid). */
static const int64_t kImpl[] = { 0, 1 };
/* The m64 band's axes: row tiles per block and column tiles a wave. NPW 1 and 4 only: the
 * kernel's activation re-read is 4*MT/NPW, and the instantiations in between cost registers
 * without buying a ratio. */
static const int64_t kMb[]  = { 1, 2, 3, 4 };
static const int64_t kNpw[] = { 1, 4 };
/* The accumulator: 0 = the f32 arm, 1 = the bf16 arm (the 16x16x16 half-precision-accumulate
 * tile; its 8 live elements sit in the even indices of the v16short accumulator, the epilogue
 * reads only those). The axis is the selector; the tuner walks it per shape per machine. */
static const int64_t kAcc[] = { 0, 1 };
/* The kernel-implementation arms of a row that ships several kernels for one contract. Two arms:
 * the table/codec decode and its per-byte ALU twin. Three arms: the grouped E4M3 GEMM's 16x16 tile
 * (LDS table), the same tile with the ALU decode, and the 16x128 block. Four arms: the bf16 tiled
 * row's fdot2 tile (table), the same tile (ALU), the 128x128 wave-matrix tile, and the 64-row
 * wave-matrix kernel. The axis is the selector, as the rest are: an untuned install runs arm 0. */
static const int64_t kImpl2[] = { 0, 1 };
static const int64_t kImpl3[] = { 0, 1, 2 };
static const int64_t kImpl4[] = { 0, 1, 2, 3 };
/* The MoE GEMM's row block: 16 (decode), 32, 64 (a tall prefill). A taller block reads the weight
 * T/mrows times, so the tune picks per shape; 64 is the untuned default (the tall band's best). */
static const int64_t kMrowsMoE[] = { 8, 16 };
static const int64_t kWvMoE[] = { 4, 8 };
static const RadTunable tMoeGemmQW4[] = {
    { "mrows", kMrowsMoE, NELEM(kMrowsMoE), 16, "rows per block: 8 for decode, 16 for prefill" },
    { "wv", kWvMoE, NELEM(kWvMoE), 8, "waves per block: 8 = 128-col tile, 4 = 64-col tile" },
};
static const int64_t kMrows[] = { 16, 32, 64 };
static const RadTunable tMoeGemm[] = {
    { "mrows", kMrows, NELEM(kMrows), 64, "the block's row count; the weight is read T/mrows times" },
};
/* The per-wave register budget: 128 is the 8-wave cap on gfx11 (1024 VGPRs/SIMD), 512 the natural
 * allocation. It is a compile-time attribute, so each legal point is its own compiled kernel; see
 * the kernels' budget comments for the measurements. */
static const int64_t kVgpr[] = { 128, 512 };
static const RadTunable tMoeGemmBf16[] = {
    { "mrows", kMrows, NELEM(kMrows), 64, "the block's row count; the weight is read T/mrows times" },
    { "vgpr",  kVgpr,  NELEM(kVgpr),  512, "the per-wave register budget: 128 is the 8-wave cap, 512 natural" },
    { "acc",   kAcc,   NELEM(kAcc),   0,
      "the WMMA accumulator: 0 = f32, 1 = the half-precision tile (a documented low-precision mode: "
      "the loss grows with k depth, no throughput gain; see the README)" },
};
/* Only the compiled (mrows, vgpr) points are legal: <32> has both budgets (the capped one measures
 * +38% at T=N=K=4096 NE=8), while <16> and <64> have the natural allocation only -- they measure
 * 7-8% slower under the cap, because their spill traffic outweighs the extra wave. */
static int moe_bf16_tune_valid(const RadParam* p, int n_p, const RadParam* c, int n_c) {
    (void)p; (void)n_p;
    const long long mrows = rad_param_geti(c, n_c, "mrows", 64);
    const long long vgpr = rad_param_geti(c, n_c, "vgpr", 512);
    if (vgpr == 128 && mrows != 32) return 0;
    return 1;
}
/* A single implementation axis: the kernel the row runs. No geometry interaction, so any arm is
 * legal at any point. */
static const RadTunable tImpl2[] = {
    { "impl", kImpl2, NELEM(kImpl2), 0,
      "0 = the table/codec decode, 1 = the per-byte ALU decode" } };
static const RadTunable tImpl4[] = {
    { "impl", kImpl4, NELEM(kImpl4), 0,
      "0 = the 128x128 fdot2 tile (table decode), 1 = the same tile, per-byte ALU decode, 2 = the "
      "128x128 wave-matrix tile, 3 = the 64-row wave-matrix kernel" } };
static int impl_tune_valid(const RadParam* p, int n_p, const RadParam* c, int n_c) {
    (void)p; (void)n_p;
    const long long impl = rad_param_geti(c, n_c, "impl", 0);
    return impl >= 0 && impl <= 3;
}
/* The grouped E4M3 GEMM's three kernels: arm 0 the 16x16 tile with the LDS decode table, arm 1
 * the same tile with the per-byte ALU decode, arm 2 the 16x128 block with the F32 scales folded.
 * The vgpr / acc axes are arm 2's (the block's register budget and accumulator); on arms 0 and 1
 * they are pinned to their defaults so the tuner does not spend time on an axis the arm ignores. */
static const RadTunable tMoeGemmQ[] = {
    { "impl", kImpl3, NELEM(kImpl3), 0,
      "0 = the 16x16 tile, LDS decode table, 1 = the same tile, per-byte ALU decode, 2 = the 16x128 "
      "block, F32 scales folded in f32" },
    { "vgpr", kVgpr, NELEM(kVgpr), 128, "the block's per-wave register budget (arm 2 only)" },
    { "acc",  kAcc,  NELEM(kAcc),  0,
      "the WMMA accumulator: 0 = f32, 1 = the half-precision tile (arm 2 only; a documented "
      "low-precision mode, the loss grows with k depth)" } };
static int moe_q_tune_valid(const RadParam* p, int n_p, const RadParam* c, int n_c) {
    (void)p; (void)n_p;
    const long long impl = rad_param_geti(c, n_c, "impl", 0);
    const long long vgpr = rad_param_geti(c, n_c, "vgpr", 128);
    const long long acc  = rad_param_geti(c, n_c, "acc", 0);
    if (impl < 0 || impl > 2 || acc < 0 || acc > 1) return 0;
    if (impl == 2) return (vgpr == 128 || vgpr == 512);
    return vgpr == 128;
}
/* No `kb` axis: only a GEMM that stages a K slab through LDS has a slab width to tune, and the
 * skinny rows stream the weight through registers. */

static const RadTunable tGemmM16[] = {
    { "sk", kSk, NELEM(kSk), 0, "split-K slices; 0 is the widest legal for this K" },
    { "wv", kWv, NELEM(kWv), 8, "waves per block" },
    { "nt", kNt, NELEM(kNt), 1, "non-temporal weight streaming" },
    { "impl", kImpl, NELEM(kImpl), 0, "0 = dot2 pairs, 1 = the 16x16x16 wave matrix" },
};
/* The m64 band: the wave-matrix kernel's own axes. There is no `impl` -- the band is the
 * wave matrix, and the dot2 row's band ends where this one begins. The block is `wv * 32`
 * threads; the k split is a block split over grid.y, so `sk` costs grid size, not workgroup
 * size, and the validity check bounds the two separately. */
static const RadTunable tGemmM64[] = {
    { "sk", kSk, NELEM(kSk), 1, "split-K slabs of whole 128-wide groups" },
    { "wv", kWv, NELEM(kWv), 8, "waves per block" },
    { "mb", kMb, NELEM(kMb), 1, "row tiles per block" },
    { "npw", kNpw, NELEM(kNpw), 1, "column tiles a wave: 1 or 4" },
    { "nt", kNt, NELEM(kNt), 1, "non-temporal weight streaming" },
    { "acc", kAcc, NELEM(kAcc), 0,
      "accumulator: 0 = f32, 1 = the half-precision tile (a documented low-precision mode: the "
      "loss grows with k depth, no throughput gain; see the README)" },
};
/* No `wv` axis: the quantised kernel's launcher uses a fixed block of eight waves, because its
 * weight decode (sixteen codes a lane into eight dot2) fills a wave's issue budget at any block
 * size. An axis the kernel ignores would only spend tuner time. */
static const RadTunable tGemmQ[] = {
    { "sk", kSk, NELEM(kSk), 0, "split-K slices; 0 is the widest legal for this K" },
    { "nt", kNt, NELEM(kNt), 1, "non-temporal weight streaming" },
    { "impl", kImpl, NELEM(kImpl), 0, "0 = dot2 pairs, 1 = the 16x16x16 wave matrix" },
};

/* Cross-axis legality, in one place so the tuner, the scratch hook and the launch agree. A split's
 * slice must end on a k multiple the kernel's inner loop consumes: 8 elements for a bf16 dot2 pair
 * group, and one whole scale group for a quantised weight, since a slice that ends mid-block cannot
 * apply its block scale. */
static int gemm_tune_valid(const RadParam* p, int n_p, const RadParam* c, int n_c) {
    const long long K = rad_param_getdim(p, n_p, "K", 0);
    const long long sk = rad_param_geti(c, n_c, "sk", 0);
    const long long wv = rad_param_geti(c, n_c, "wv", 8);
    const long long impl = rad_param_geti(c, n_c, "impl", 0);
    if (K <= 0 || wv < 1 || wv > 8 || impl < 0 || impl > 1) return 0;
    /* The wave-matrix arm exists where the ISA has a tile for the row's dtype: the bf16 and f16
     * skinny rows and the w8a8 grid. The other dtypes have no 16x16x16 form on this ISA, and a
     * point the kernel would refuse is a point the tuner should not spend. */
    if (impl == 1) {
        const char* dt = rad_param_gets(p, n_p, "dtype", 0);
        if (!dt || (std::strcmp(dt, "bf16") && std::strcmp(dt, "f16") && std::strcmp(dt, "w8a8")))
            return 0;
    }
    long long unit = rad_param_getdim(p, n_p, "group", 0) > 0
                         ? rad_param_getdim(p, n_p, "group", 0)
                         : 8;
    /* The wave-matrix arm's slab is a 16-k step, wider than the dot2 pair group's 8. */
    if (impl == 1 && unit < 16) unit = 16;
    return sk >= 0 && (sk == 0 || K % (sk * unit) == 0);
}

/* The m64 band's cross-axis legality, in one place so the tuner and the launch agree. The slab
 * is whole 128-wide groups; the split is a block split, so the workgroup is WV*32 threads, and
 * the one shape the kernel's lowering cannot carry -- four column tiles a wave with more than
 * one row tile -- is declined here as well as at the launch. */
static int gemm_tune_valid_m64(const RadParam* p, int n_p, const RadParam* c, int n_c)
{
    const long long K = rad_param_getdim(p, n_p, "K", 0);
    const long long sk = rad_param_geti(c, n_c, "sk", 1);
    const long long wv = rad_param_geti(c, n_c, "wv", 8);
    const long long mb = rad_param_geti(c, n_c, "mb", 1);
    const long long npw = rad_param_geti(c, n_c, "npw", 1);
    const long long nt = rad_param_geti(c, n_c, "nt", 1);
    const long long acc = rad_param_geti(c, n_c, "acc", 0);
    if (K <= 0) return 0;
    if (sk < 1 || sk > 32) return 0;
    if (wv < 1 || wv > 32) return 0;
    if (mb < 1 || mb > 4) return 0;
    if (npw != 1 && npw != 4) return 0;
    if (nt < 0 || nt > 1) return 0;
    if (acc != 0) return 0;
    if (npw == 4 && mb > 1) return 0;
    return K % (sk * 128) == 0;
}

/* libhalo's wa8 tile-arm tables, verbatim: the "tile" axis names the compiled arms a tuner may
 * pick; 0 is the BM 128 x BN 256 default both kernels share. */
static const int64_t kTileArms[] = { 0, 6, 10, 12, 57, 59, 114, 124, 125, 126, 128, 129, 138, 139, 146 };
static const RadTunable tGemmTiled[] = {
  { "tile", kTileArms, NELEM(kTileArms), 0,
    "compiled tile arm; 0 is BM 128 x BN 256, libhalo's own default" },
};
static const int64_t kPrefillArms[] = { 0, 2, 3, 5, 6, 8, 9, 10, 13, 14, 27, 28, 29, 30 };
static const RadTunable tGemmPrefill[] = {
  { "tile", kPrefillArms, NELEM(kPrefillArms), 0,
    "compiled tile arm; 0 is BM 128 x BN 256, libhalo's own default" },
};

/* The chosen point, read back. `TUNE` falls back to the axis's default when the core appended
 * nothing, so a caller with no tuned key runs what an untuned install runs. */
static long long tune_i(const RadArgs* a, const RadTunable* t, int n, const char* key) {
    if (a && a->p)
        for (int i = 0; i < a->n_p; ++i)
            if (a->p[i].key && !std::strcmp(a->p[i].key, key) && a->p[i].kind == RAD_P_INT)
                return a->p[i].ival;
    for (int i = 0; i < n; ++i)
        if (!std::strcmp(t[i].key, key)) return t[i].deflt;
    return 0;
}
#define TUNE(a, tab, key) ((int)tune_i((a), (tab), NELEM(tab), (key)))

/* The prefetch's workgroups. It runs beside a collective or a latency-bound kernel and should fill
 * that window's memory bandwidth without taking the compute units the other lane needs. */
static const int64_t kPrefetchNb[] = { 16, 24, 32, 48, 64, 128, 256 };
static const RadTunable tPrefetch[] = {
  { "nb", kPrefetchNb, NELEM(kPrefetchNb), 64, "workgroups of 256 lanes reading the weight" },
};

extern "C" void r3d_cfg_gemm(const RadArgs* a, R3dGemmCfg* out) {
    out->wv = TUNE(a, tGemmM16, "wv");
    out->sk = TUNE(a, tGemmM16, "sk");
    out->kb = 0;
    out->nt = TUNE(a, tGemmM16, "nt");
    out->impl = TUNE(a, tGemmM16, "impl");
}
static const int64_t kHaloGemmWv[]  = { 1, 2, 4 };
static const int64_t kHaloGemmSk[]  = { 0, 1, 2, 4, 5, 8, 10, 16, 20, 32 };
static const int64_t kHaloGemmMb[]  = { 0, 1, 2, 3, 4 };
static const int64_t kHaloGemmNpw[] = { 1, 2, 4 };
static const int64_t kHaloGemmNt[]  = { 0, 1 };

/* The tile (BM, BN) is one axis because each value is one compiled arm. 0 is the shape's own
 * choice; see halo_rad_gemm_bf16_tiled. */
static const int64_t kHaloGemmBf16Tile[] = { 0, 1, 2 };
static const RadTunable tHaloGemmBf16Tiled[] = {
  { "tile", kHaloGemmBf16Tile, NELEM(kHaloGemmBf16Tile), 0,
    "block tile: 1 = 128x128, 2 = 64x64. 0 = by the grid it gives" },
};
static const RadTunable tHaloGemmSkinny[] = {
  { "wv",  kHaloGemmWv,  NELEM(kHaloGemmWv),  1, "waves per block; wv*sk*32 must stay inside the block bound" },
  { "sk",  kHaloGemmSk,  NELEM(kHaloGemmSk),  0, "split-K segment count, reduced in LDS. 0 = the shape's own ladder" },
  { "mb",  kHaloGemmMb,  NELEM(kHaloGemmMb),  0, "16-row tiles one block covers; grid.y is ceil(ceil(M/16)/mb). 0 = all of them" },
  { "npw", kHaloGemmNpw, NELEM(kHaloGemmNpw), 1, "N tiles per wave; widens the block to hide a dequantise, at MT*npw accumulators" },
  { "nt",  kHaloGemmNt,  NELEM(kHaloGemmNt),  1, "non-temporal weight loads" },
};

/* Geometry-only legality, so the tuner skips ~40% of the space without launching. wv*sk*32 is the
 * block's thread count, at most 1024 in hardware; the tighter per-MB/NPW bound depends on the row
 * and lives in halo_gemm_args.h's block_bound(). K must divide into SK slices of the kernel's unit:
 * 16 for bf16, 128 where a quantised weight carries a scale per 128 K. cfg_for() refuses the same
 * combinations at issue. */
static int halo_gemm_tune_valid(const RadParam* p, int n_p, const RadParam* c, int n_c) {
    long long wv = 1, sk = 0;
    for (int i = 0; i < n_c; ++i) {
        if (c[i].kind != RAD_P_INT) continue;
        if      (!std::strcmp(c[i].key, "wv")) wv = c[i].ival;
        else if (!std::strcmp(c[i].key, "sk")) sk = c[i].ival;
    }
    if (sk <= 0) return 1;                       /* the law decides, legally */
    if (wv * sk * 32 > 1024) return 0;

    long long K = 0;
    const char* dt = nullptr;
    for (int i = 0; i < n_p; ++i) {
        if (p[i].kind == RAD_P_INT && !std::strcmp(p[i].key, "K")) K = p[i].ival;
        else if (p[i].kind == RAD_P_STR && !std::strcmp(p[i].key, "dtype")) dt = p[i].sval;
    }
    if (K <= 0) return 1;                        /* K is not pinned in this band: cannot say */
    const long long unit = (dt && !std::strcmp(dt, "bf16")) ? 16 : 128;
    return (K % (sk * unit)) == 0;
}

/* The bf16x12 rows: the skinny kernel's wv, sk and mb, and `form`, how an iteration loads its
 * activation (r3dh_gemm_bf16x12_nt_m64.hip). PRE holds an iteration's activation fragments beside
 * its weight loads, MT * 32 VGPRs, so it exists at two row tiles or fewer. No npw or nt: the kernel
 * reads neither. Only sk changes the bytes. */
static const int64_t kGemmX12Form[] = { 0, 1, 2 };
static const RadTunable tGemmBf16x12[] = {
  { "wv",   kHaloGemmWv, NELEM(kHaloGemmWv), 1, "waves per block; wv*sk*32 must stay inside the block bound" },
  { "sk",   kHaloGemmSk, NELEM(kHaloGemmSk), 0, "split-K segment count, reduced in LDS. 0 = the shape's own ladder" },
  { "mb",   kHaloGemmMb, NELEM(kHaloGemmMb), 0, "16-row tiles one block covers; grid.y is ceil(ceil(M/16)/mb). 0 = all of them" },
  { "form", kGemmX12Form, NELEM(kGemmX12Form), 0,
    "1 = the activation loaded per block; 2 = an iteration's with its weight (PRE), mb <= 2 only. "
    "0 = PRE where a block covers two row tiles or fewer" },
};

/* The bf16x12 rows': the skinny rule at the unit of a 32-block -- whole blocks, the band pins
 * dtype bf16x12 -- and PRE at two row tiles or fewer. mb 0 is the law's, which is one tile in the
 * decode band; where it resolves above two the launch refuses PRE. */
static int r3dh_tune_valid_gemm_bf16x12(const RadParam* p, int n_p, const RadParam* c, int n_c) {
    long long form = 0, mb = 0;
    for (int i = 0; i < n_c; ++i) {
        if (c[i].kind != RAD_P_INT) continue;
        if      (!std::strcmp(c[i].key, "form")) form = c[i].ival;
        else if (!std::strcmp(c[i].key, "mb"))   mb = c[i].ival;
    }
    if (form == 2 && mb > 2) return 0;
    long long wv = 1, sk = 0;
    for (int i = 0; i < n_c; ++i) {
        if (c[i].kind != RAD_P_INT) continue;
        if      (!std::strcmp(c[i].key, "wv")) wv = c[i].ival;
        else if (!std::strcmp(c[i].key, "sk")) sk = c[i].ival;
    }
    if (sk <= 0) return 1;                       /* the law decides, legally */
    if (wv * sk * 32 > 1024) return 0;
    long long K = 0;
    for (int i = 0; i < n_p; ++i) {
        if (p[i].kind == RAD_P_INT && !std::strcmp(p[i].key, "K")) K = p[i].ival;
    }
    if (K <= 0) return 1;                        /* K is not pinned in this band: cannot say */
    return (K % (sk * 32)) == 0;
}

/* The tuned point of libhalo's skinny GEMM rows, read back for the r3dh_ units (r3dh_args.h:364
 * declares it; the struct is HaloGemmCfg's layout). */
struct R3dhGemmCfg { int wv, sk, mb, npw, nt; };
extern "C" void r3dh_cfg_gemm(const RadArgs* a, R3dhGemmCfg* out) {
    out->wv  = TUNE(a, tHaloGemmSkinny, "wv");
    out->sk  = TUNE(a, tHaloGemmSkinny, "sk");
    out->mb  = TUNE(a, tHaloGemmSkinny, "mb");
    out->npw = TUNE(a, tHaloGemmSkinny, "npw");
    out->nt  = TUNE(a, tHaloGemmSkinny, "nt");
}
extern "C" void halo_cfg_gemm(const RadArgs* a, R3dhGemmCfg* out) { r3dh_cfg_gemm(a, out); }

/* The tuned point of libhalo's wa8 tiled family (r3dh_gemm_wa8_tiled.hip reads it; r3dh_args.h
 * declares it; the struct is HaloTileCfg's layout, as R3dhGemmCfg above is HaloGemmCfg's). Maps a
 * compiled tile arm to its (BM, BN) -- the only copy of this map; a call checks `N % BN`, so a
 * wrong BN here would silently compute a wrong answer. */
struct R3dhTileCfg { int variant; int bm; int bn; };
static void tile_bmbn(int arm, int prefill, R3dhTileCfg* out) {
    struct Arm { int v, bm, bn; };
    static const Arm tiled[] = {
        { 0, 128, 256 }, { 6,  64, 256 }, { 10,  96, 256 }, { 12,  96, 128 }, { 57, 160, 128 },
        { 59, 128, 128 }, { 114, 80, 128 }, { 124, 64, 128 }, { 125, 112, 128 },
        { 126, 160, 128 }, { 128, 32, 128 }, { 129, 48, 128 }, { 138, 48, 256 },
        { 139, 112, 256 }, { 146, 144, 128 },
    };
    /* Every prefill arm listed is a shape ablation of BM 128 x BN 256 except the four that say
     * otherwise in their own name. */
    static const Arm pf[] = {
        { 0, 128, 256 }, { 2, 128, 256 }, { 3, 128, 256 }, { 5, 128, 256 }, { 6, 128, 256 },
        { 8,  64, 256 }, { 9,  96, 256 }, { 10, 128, 128 }, { 13, 64, 256 }, { 14, 256, 128 },
        { 27, 128, 256 }, { 28, 128, 256 }, { 29, 128, 256 }, { 30, 128, 256 },
    };
    const Arm* t = prefill ? pf : tiled;
    const int  n = prefill ? NELEM(pf) : NELEM(tiled);
    for (int i = 0; i < n; ++i)
        if (t[i].v == arm) { out->variant = arm; out->bm = t[i].bm; out->bn = t[i].bn; return; }
    /* An unknown arm falls back to the default rather than guessing a tile width. The loader
     * refuses a default outside its value list, so arm 0 is always reachable. */
    out->variant = 0; out->bm = 128; out->bn = 256;
}

extern "C" void r3dh_cfg_tiled(const RadArgs* a, R3dhTileCfg* out) {
    tile_bmbn(TUNE(a, tGemmTiled, "tile"), 0, out);
}
extern "C" void r3dh_cfg_prefill(const RadArgs* a, R3dhTileCfg* out) {
    tile_bmbn(TUNE(a, tGemmPrefill, "tile"), 1, out);
}


/* The bf16x12 GEMM's activation-load form (the rows' `form` axis; r3dh_args.h declares it). */
extern "C" int r3dh_cfg_bf16x12_form(const RadArgs* a) {
    return TUNE(a, tGemmBf16x12, "form");
}

/* ------------------------------------------------------------------- all-reduce launch geometry
 *
 * Four independent axes of the handshake: nblocks, nthreads, drain and acq. (`pub` is 1 in every
 * arm, a constant in halo_cfg_ar.) nblocks 0 scales with the message and clamps; drain 3 is
 * s_wait_storecnt, the correct wait for the fine-grained uncached IPC scratch.
 *
 * rad-tune cannot reach these rows: the two-rank kernels need a real peer over IPC and rad-tune
 * runs one process. A serving engine at --tp 2 can compare points via RADIANCE_TUNE, e.g.
 * `RADIANCE_TUNE=all_reduce:drain=1`. The defaults are the fastest point at both decode and
 * prefill message sizes.
 *
 * On the fp8 fused row only drain and acq apply: it forces `nthreads` to the norm's width for
 * bit-exactness, and pinning `nblocks` would undo halo_ar_entry.hip's cap. No axis changes the
 * result. */
static const int64_t kHaloArNblocks[]  = { 0, 2, 4, 8, 16, 24 };
static const int64_t kHaloArNthreads[] = { 256, 512, 1024 };
static const int64_t kHaloArDrain[]    = { 1, 3 };
static const int64_t kHaloArAcq[]      = { 0, 1 };
/* `ts_min`: from this many elements the four-rank exact one-shot hands the message to the exact
 * two-shot on the same instance (the same per-element fold, so the same bytes): a rank then sends
 * 1.5x the message instead of 3x, for a second handshake. 32768 is about six rows of 5376, so an
 * 8-row DFlash2 verify's all-reduces take the two-shot too (on 4x R9700 the 31B decoded 2-3% faster
 * than at 65536, which kept them one-shot), as a 16-row verify's do. 0 keeps the one-shot to its
 * band's top. Read only by that adapter; declared by every all-reduce table so one
 * RADIANCE_TUNE=all_reduce:ts_min=N pin is legal for every row the op resolves to. */
static const int64_t kHaloArTsMin[]    = { 0, 16384, 32768, 65536, 131072, 262144 };
static const RadTunable tHaloAr[] = {
  { "nblocks",  kHaloArNblocks,  NELEM(kHaloArNblocks),  0, "blocks in the grid. 0 = scale with the message and clamp" },
  { "nthreads", kHaloArNthreads, NELEM(kHaloArNthreads), 1024, "threads per block; the fused fp8 row overrides this for bit-exactness" },
  { "drain",    kHaloArDrain,    NELEM(kHaloArDrain),    3, "store-drain wait before the flag: 3 = s_wait_storecnt, 1 = vmcnt" },
  { "acq",      kHaloArAcq,      NELEM(kHaloArAcq),      0, "acquire fence after the flag read" },
  { "ts_min",   kHaloArTsMin,    NELEM(kHaloArTsMin),    32768, "elements from which the four-rank one-shot takes the exact two-shot; 0 = never" },
};
/* The four-rank fused junction (ar_rmsnorm_quant_i8_4rank): tHaloAr's axes with its own block counts,
 * and `tail`. A one-shot junction is bound by its handshakes, not its bytes (on 4x R9700 over PCIe
 * P2P about 22 us at one row of 5376 and 57 us at sixteen). Every block takes one handshake, a
 * system-scope release by its first thread and a system-scope acquire by every wave; without
 * either, the readers see stale scratch on those cards, so no point drops one. What can move is
 * the handshake count: fewer blocks (2 or 4, each owning several rows) take fewer. Only the
 * defaults have run on cards. No axis changes the result. */
static const int64_t kHaloArQ84Tail[]  = { 1, 0 };
static const int64_t kHaloArQ84Nblocks[] = { 0, 2, 4, 8, 16, 24 };
static const RadTunable tHaloArQ84[] = {
  { "nblocks",  kHaloArQ84Nblocks, NELEM(kHaloArQ84Nblocks), 0, "blocks in the grid. 0 = one a row, clamped" },
  { "nthreads", kHaloArNthreads, NELEM(kHaloArNthreads), 1024, "unused: the norm's width sets the block for bit-exactness" },
  { "drain",    kHaloArDrain,    NELEM(kHaloArDrain),    3, "store-drain wait before the flag: 3 = s_wait_storecnt, 1 = vmcnt" },
  { "acq",      kHaloArAcq,      NELEM(kHaloArAcq),      0, "acquire after the flag read: 0 system invalidate a wave, 1 full fence" },
  { "tail",     kHaloArQ84Tail,  NELEM(kHaloArQ84Tail),  1, "from 5 to 32 rows: the standalone two-shot with the junction as its tail, a block a row (no handshake or launch of its own); 0 = the one-shot" },
};
/* The four-rank two-shots beside compute: four blocks of 1024. A pipelined Flash-Next prefill at
 * TP4 (qwen4exp_fp8) runs each all-reduce of a 2048-row piece beside the other piece's MoE passes,
 * where the size-chosen 24 blocks hold a third of the card while they wait on the link. With every
 * all-reduce pinned, 4 blocks beat 8 by about 1.6 % at 18K-64K tokens, and 8 beat 16 and 24. */
static const int64_t kHaloArNblocksLane4[] = { 0, 4, 8, 16, 24 };
static const RadTunable tHaloArTs4Lane[] = {
  { "nblocks",  kHaloArNblocksLane4, NELEM(kHaloArNblocksLane4), 4, "blocks in the grid. 0 = scale with the message and clamp" },
  { "nthreads", kHaloArNthreads, NELEM(kHaloArNthreads), 1024, "threads per block" },
  { "drain",    kHaloArDrain,    NELEM(kHaloArDrain),    3, "store-drain wait before the flag: 3 = s_wait_storecnt, 1 = vmcnt" },
  { "acq",      kHaloArAcq,      NELEM(kHaloArAcq),      0, "acquire fence after the flag read" },
  { "ts_min",   kHaloArTsMin,    NELEM(kHaloArTsMin),    32768, "unused here (tHaloAr says why it is declared)" },
};
/* The same axes with narrow defaults, for a collective issued beside compute (`overlap` 1). The
 * wide launch (up to 24 blocks of 1024 threads spinning on peer flags) suits an all-reduce that has
 * the card to itself; beside a GEMM it slows the GEMM by 1.45-2.1x. Eight blocks of 256 threads
 * still keep the link busy and were fastest on Qwen-Image's two-rank pass (ahead of 8 x 512 and
 * 24 x 256). */
static const RadTunable tHaloArLane[] = {
  { "nblocks",  kHaloArNblocks,  NELEM(kHaloArNblocks),  8, "blocks in the grid. 0 = scale with the message and clamp" },
  { "nthreads", kHaloArNthreads, NELEM(kHaloArNthreads), 256, "threads per block" },
  { "drain",    kHaloArDrain,    NELEM(kHaloArDrain),    3, "store-drain wait before the flag: 3 = s_wait_storecnt, 1 = vmcnt" },
  { "acq",      kHaloArAcq,      NELEM(kHaloArAcq),      0, "acquire fence after the flag read" },
  { "ts_min",   kHaloArTsMin,    NELEM(kHaloArTsMin),    32768, "unused here (tHaloAr says why it is declared)" },
};


/* Four-rank collectives of at least this many elements take drain 1 (libhalo/halo_rows.cpp,
 * kArFenceFromElems; its comment there says why). */
static constexpr long long kHaloArFenceFromElems = 131072;

/* The all-reduce launch geometry the r3dh_ar_ units read (r3dh_args.h declares these; the struct is
 * HaloArCfg's layout). */
struct R3dhArCfg { int nblocks; int nthreads; int drain; int acq; int pub; };
extern "C" void halo_cfg_ar(const RadArgs* a, R3dhArCfg* out) {
    out->nblocks  = TUNE(a, tHaloAr, "nblocks");
    out->nthreads = TUNE(a, tHaloAr, "nthreads");
    out->drain    = TUNE(a, tHaloAr, "drain");
    out->acq      = TUNE(a, tHaloAr, "acq");
    out->pub      = 1;                 /* not an axis */
    long long world = a ? a->world_size : 1;
    if (a) rad_args_geti(a, "world_size", &world);
    if (world == 4)
        out->drain = 1;
}
extern "C" int halo_cfg_ar_tail(const RadArgs* a) {
    return TUNE(a, tHaloArQ84, "tail");
}
extern "C" long halo_cfg_ar_ts_min(const RadArgs* a) {
    return (long)tune_i(a, tHaloAr, NELEM(tHaloAr), "ts_min");
}

/* rmsnorm_quant_i8 at decode heights: the fused all-reduce + junction (r3dh_rmsnorm_quant_i8.hip)
 * reads this; the same bytes either way (libhalo/halo_rows.cpp, tRmsQ8). */
static const int64_t kHaloRmsQ8Reg[] = { 1, 0 };
static const RadTunable tHaloRmsQ8[] = {
  { "reg", kHaloRmsQ8Reg, NELEM(kHaloRmsQ8Reg), 1, "decode heights: 1 = the row's operands loaded before the reductions, 0 = re-read each pass" },
};
extern "C" int halo_cfg_rmsq8_reg(const RadArgs* a) {
    return TUNE(a, tHaloRmsQ8, "reg");
}

extern "C" void r3d_cfg_moe(const RadArgs* a, R3dMoeCfg* out) {
    out->mrows = TUNE(a, tMoeGemm, "mrows");
    out->vgpr = TUNE(a, tMoeGemmBf16, "vgpr");   /* 512 natural where the row has no vgpr axis */
    out->acc = TUNE(a, tMoeGemmBf16, "acc");     /* 0 where the row has no acc axis */
}
extern "C" void r3d_cfg_moe_q(const RadArgs* a, R3dMoeQCfg* out) {
    out->impl = TUNE(a, tMoeGemmQ, "impl");
    out->vgpr = TUNE(a, tMoeGemmQ, "vgpr");
    out->acc = TUNE(a, tMoeGemmQ, "acc");
}
extern "C" void r3d_cfg_split(const RadArgs* a, R3dSplitCfg* out) {
    out->splits = TUNE(a, tGemmM16, "sk");
}
extern "C" void r3d_cfg_topk(const RadArgs* a, R3dTopkCfg* out) {
    out->rc = 0;
    out->nch = 0;
}
extern "C" int r3d_cfg_prefetch_nb(const RadArgs* a) {
    return TUNE(a, tPrefetch, "nb");
}

/* Split-KV partials: one record of 128 accumulator floats plus the running max and sum (132
 * floats) per (query row, head, slice). The shim takes the slice count from the bytes the engine
 * offers, halving it until they fit, so this is the request at the slice count the walk benefits
 * from, capped at 16 MiB. The row stays concurrent (rad_kernel_concurrent): the partials are the
 * launch's own scratch. */
static int64_t attn_scratch(const RadArgs* a) {
    /* Sized from the geometry alone: the builder calls a scratch hook at declare with the band's
     * params and no tensors (rad_builder.cpp), so a hook that read an operand's shape would answer
     * 0, the shim would halve the slice count to 1 and one wave a KV head would walk the whole
     * context. The decode band is q_len <= 16 (cAttnBf16Decode), so the query rows are at most
     * 16 * max_seqs; 8 is pick_splits' widest count. gemm_scratch sizes from RadParam dims for
     * the same reason. */
    long long n_head = 0, max_seqs = 0;
    if (!a || !rad_args_geti(a, "n_head", &n_head) || n_head <= 0) return 0;
    if (!rad_args_geti(a, "max_seqs", &max_seqs) || max_seqs < 1) max_seqs = 1;
    const long long want = 16 * max_seqs * n_head * 8 * 132 * (long long)sizeof(float);
    const long long cap = 16LL << 20;
    return want < cap ? want : cap;
}

/* A split's partials are f32 over the output, plus one arrival counter per split. Sized at the
 * band's bounds and the axis's widest split, because a scratch hook runs at declare, where the
 * range may still be open: the buffer must hold any point the tuner can pick. */
static int64_t gemm_scratch(const RadParam* p, int n_p) {
    const long long M = rad_param_getdim(p, n_p, "M", 0), N = rad_param_getdim(p, n_p, "N", 0);
    const long long sk = kSk[NELEM(kSk) - 1];
    if (M <= 0 || N <= 0) return 0;
    return sk * M * N * 4 + sk * 64;
}

/* ================================================================== constraints
 *
 * What the kernel cannot do, and what the selector needs. Divisibility follows the unit's lane map:
 * a wave covering a bf16 row reads four elements a lane (two pairs), so a row of 4m elements needs
 * no tail; where the kernel has a tail path the constraint says 2, not 4.
 */

/* bf16 elementwise, norms and the GEMMs: rows of an even width, so a lane owns a pair. */
static const RadConstraint cBf16Row[]  = { C_IN("dtype", "bf16"), C_DIV("n", 2) };
static const RadConstraint cF32Row[]   = { C_IN("dtype", "f32"), C_DIV("n", 2) };
/* mul_weight's rows have a tail path and no pair load, so any n; the weight is bf16 or f32 and is
 * read off the operand, so the constraint only pins the activation's dtype. */
static const RadConstraint cMulWeightBf16[] = { C_IN("dtype", "bf16") };
static const RadConstraint cMulWeightF32[]  = { C_IN("dtype", "f32") };
/* The two lists are kernel arguments, 64 floats each at most (r3d_chan_affine.hip). */
static const RadConstraint cGenAffine[]    = { C_IN("dtype", "bf16"), C_LE("n", 64) };
static const RadConstraint cGenAffineF32[] = { C_IN("dtype", "f32"), C_LE("n", 64) };
static const RadConstraint cNormBf16[] = { C_IN("dtype", "bf16"), C_DIV("n", 2),
                                           C_GE("n", 2) };
static const RadConstraint cNormF32[]  = { C_IN("dtype", "f32"), C_DIV("n", 2), C_GE("n", 2) };
static const RadConstraint cSoftmax[]  = { C_IN("dtype", "f32"), C_GE("n", 2) };

/* A cast row is its pair of dtype names. */
static const RadConstraint cCastBf16F32[] = { C_IN("from", "bf16"), C_IN("to", "f32"),
                                              C_DIV("n", 2) };
static const RadConstraint cCastF32Bf16[] = { C_IN("from", "f32"), C_IN("to", "bf16"),
                                              C_DIV("n", 2) };
static const RadConstraint cCastBf16[]    = { C_IN("from", "bf16"), C_IN("to", "bf16"),
                                              C_DIV("n", 2) };
static const RadConstraint cCastF32[]     = { C_IN("from", "f32"), C_IN("to", "f32"),
                                              C_GE("n", 1) };
static const RadConstraint cCastI64F32[]  = { C_IN("from", "i64"), C_IN("to", "f32"),
                                              C_DIV("n", 2) };
static const RadConstraint cCastI32I64[]  = { C_IN("from", "i32"), C_IN("to", "i64"),
                                              C_DIV("n", 2) };
static const RadConstraint cCastI64I32[]  = { C_IN("from", "i64"), C_IN("to", "i32"),
                                              C_DIV("n", 2) };

/* act_mul names its activation, because a row for gelu and a row for silu are different template
 * instantiations and a model asks for one of them. */
static const RadConstraint cActSilu[]    = { C_IN("act", "silu"), C_IN("dtype", "bf16"),
                                             C_DIV("n", 2) };
static const RadConstraint cActGelu[]    = { C_IN("act", "gelu"), C_IN("dtype", "bf16"),
                                             C_DIV("n", 2) };
static const RadConstraint cActGeluTanh[] = { C_IN("act", "gelu_tanh"), C_IN("dtype", "bf16"),
                                             C_DIV("n", 2) };
static const RadConstraint cActSigmoid[] = { C_IN("act", "sigmoid"), C_IN("dtype", "bf16"),
                                             C_DIV("n", 2) };

/* A fill row is its dtype; the value is a parameter, and every dtype takes every value. */
static const RadConstraint cFillBf16[] = { C_IN("dtype", "bf16") };
static const RadConstraint cFillF32[]  = { C_IN("dtype", "f32") };
static const RadConstraint cRowTopkMerge[] = { C_GE("R", 1), C_LE("R", 32), C_IN("dtype", "f32") };

static const RadConstraint cGemmQBias[] = { C_IN("dtype", "fp8a8"), C_GE("M", 1), C_LE("M", 16) };
static const RadConstraint cGemmQShort[] = { C_IN("dtype", "fp8a8"), C_GE("M", 1), C_LE("M", 64) };
static const RadConstraint cMoeGemmQMod4[] = { C_GE("n_expert", 4) };

static const RadConstraint cFillI32[]  = { C_IN("dtype", "i32") };
static const RadConstraint cFillI64[]  = { C_IN("dtype", "i64") };

/* rope: the two modes this kernel implements and an even head_dim. The yarn, llama3 and ladder
 * parameters are absent from these rows' bands, so a geometry carrying them is not routed here.
 * `rotary_dim` cannot be constrained: it is optional, a constraint on a key the band does not carry
 * does not hold (see r3d_selftest.cpp's band-reachability phase), and llama-family graphs, which
 * rotate the whole head, omit it. The shim refuses an odd rotary_dim (RAD_E_SHAPE); absent, it is
 * head_dim, which the constraint keeps even. */
static const RadConstraint cRope[] = { C_IN("mode", "neox gptj"), C_DIV("head_dim", 2) };

/* rope_table: an even rotation width of at least two. Only the rows `positions` names are
 * written; the table's own height bounds the draw. */
static const RadConstraint cRopeTable[] = { C_GE("rot", 2), C_DIV("rot", 2) };
/* rope at mode mrope / imrope (r3d_rad_rope_mc): [C, M] component-major positions with `sections`, or [M]
 * positions, which is neox. `sections` is optional and not constrained, so a band that leaves it out
 * still resolves here (as `rotary_dim` above). */
static const RadConstraint cRopeMc[] = { C_IN("mode", "mrope imrope"), C_DIV("head_dim", 2) };
static const RadConstraint cRopeAxial[] = { C_IN("mode", "axial"), C_DIV("head_dim", 2) };

/* rope's scratch: the frequency ladder, head_dim/2 floats, built once a launch (rope_inv_kernel). */
static int64_t r3d_rope_scratch(const RadArgs* a) {
    const long long hd = rad_param_getdim(a->p, a->n_p, "head_dim", 0);
    return hd > 0 ? hd * 2 + 64 : 0;
}

/* The cache's dtype is the row: a bf16 cache stores the value, an E4M3 cache encodes it with the
 * store's scale. head_dim even because a lane writes a pair; block_size a multiple of 16 so a
 * block's slice of a row is a whole number of lanes. */
static const RadConstraint cKvBf16[] = { C_IN("kv_dtype", "bf16"), C_DIV("head_dim", 2),
                                         C_DIV("block_size", 16) };
static const RadConstraint cKvFp8[]  = { C_IN("kv_dtype", "fp8_e4m3"), C_DIV("head_dim", 2),
                                         C_DIV("block_size", 16) };
/* The int8 cache packs K codes, V codes and the two f16 scales into a row, so the rule is
 * libhalo's cKvStoreI8: head_dim a multiple of 4 and at most 1024. */
static const RadConstraint cKvI8[]   = { C_IN("kv_dtype", "i8"), C_DIV("head_dim", 4),
                                         C_LE("head_dim", 1024), C_GE("block_size", 1) };
static const RadConstraint cKvF16[]  = { C_IN("kv_dtype", "f16"), C_DIV("head_dim", 2),
                                         C_DIV("block_size", 16) };
/* head_dim is 128 or 256 (the launcher refuses anything else); the constraint system has no
 * int-set form, so the row states the range and the kernel enforces the set. */
static const RadConstraint cMlaProject[] = { C_GE("M", 1),
                                             C_LE("M", 65535),
                                             C_GE("heads", 1),
                                             C_LE("heads", 64),
                                             C_GE("head_dim", 128),
                                             C_LE("head_dim", 256),
                                             C_EQ("latent_dim", 512),
                                             C_IN("mode", "absorb expand"),
                                             C_IN("dtype", "bf16") };
static const RadConstraint cMlaAttnPaged[] = {
    C_GE("M", 1),       C_LE("M", 65535),     C_EQ("latent_dim", 512), C_EQ("rope_dim", 64),
    C_GE("heads", 1),   C_LE("heads", 64),    C_GE("block_size", 1),   C_LE("block_size", 256),
    C_IN("dtype", "bf16")
};

static const RadConstraint cEmbed[] = { C_IN("dtype", "bf16"), C_DIV("n_embd", 2) };
#ifdef R3D_DENSE_IQR
extern "C" int r3dh_rad_logits_gemm_vocab(const RadArgs*, RadStream);
extern "C" int64_t r3dh_rad_logits_gemm_vocab_scratch(const RadArgs*);
extern "C" int r3dh_rad_layout_iqr_vocab(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
extern "C" int r3dh_rad_relayout_iqr_vocab(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
extern "C" int r3dh_rad_unrelayout_iqr_vocab(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
static const RadConstraint cLogitsVocabIqr[] = { C_DIV("n_embd", 256), C_IN("dtype", "bf16") };
/* The IQR lm-head row (logits_gemm_iqr): the entry lives in r3d_logits_gemm_i8.hip beside the
 * i8 row's; the hooks are the r3dh IQR family r3dh_iqr_layout.cpp generates. */
extern "C" int r3d_rad_logits_gemm_iqr(const RadArgs*, RadStream);
extern "C" int r3dh_rad_layout_iqr_logits(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
extern "C" int r3dh_rad_relayout_iqr_logits(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
extern "C" int r3dh_rad_unrelayout_iqr_logits(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
#endif

/* The gather's and scatter's dtype, and a row wide enough for a lane to own a pair. */

/* The quantisers: the scale group is the checkpoint's block, 128, and a row wide enough that a
 * wave's four-elements-a-lane store is whole. */
static const RadConstraint cQuantFp8[]   = { C_IN("dtype", "bf16"), C_EQ("group", R3D_FP8_BLOCK),
                                             C_DIV("n", 4) };
/* quant_act_fp8 at group 32 (mxfp8): libr4d's g32 band over the same kernel entry — group is a
 * parameter there (any power of two from 4 to 512), so the row is the band, not a kernel. The
 * bands of the two rows are disjoint on `group`, and neither outranks the other. */
static const RadConstraint cQuantActFp8G32[] = {
    C_DIV("n", 32), C_EQ("group", 32), C_IN("dtype", "bf16"),
};
/* libhalo's scale_rows (r3dh_scale_rows.hip): the shared expert's one-scalar row gate. The kernel
 * serves act none/sigmoid; the selftest's make_params emits the plain form for this op. */
extern "C" int r3dh_rad_scale_rows(const RadArgs*, RadStream);
static const RadConstraint cScaleRows[] = {
    C_GE("M", 1), C_GE("n", 1), C_IN("dtype", "bf16"),
};
/* NemoChonk's power-of-two E4M3 quantisers (r3d_quant_pow2_e4m3.hip, the gfx11 copy of libr4d's). */
static const RadConstraint cDsaQuantPow2[] = { C_GE("M", 1), C_GE("n", 1), C_LE("n", 4096),
                                               C_IN("dtype", "bf16") };
/* NemoChonk's gated DeltaProduct (r3d_gdp.hip, the gfx11 port of libr4d's): head_k compiled in,
 * head_v whole 32-row slices; the chunk kernel holds a block's query rows in 32 LDS rows, which
 * 64 steps fill only at householder >= 2. */
static const RadConstraint cGdpUpdate[] = {
    C_EQ("head_k", 128), C_GE("head_v", 32), C_LE("head_v", 128), C_DIV("head_v", 32),
    C_GE("householder", 1), C_LE("householder", 4), C_GE("heads", 1), C_LE("heads", 65535),
    C_IN("mode", "prefill verify"), C_IN("dtype", "bf16"),
};
static const RadConstraint cRelu2HadQuantI8g[] = {
    C_GE("M", 1), C_DIV("n", 128), C_EQ("group", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cWresHadQuantI8g[] = {
    C_GE("M", 1), C_DIV("n", 128), C_LE("n", 8192), C_GE("streams", 1), C_LE("streams", 8),
    C_EQ("group", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cGdpGateNormHadQuantI8g[] = {
    C_GE("M", 1), C_DIV("n", 128), C_EQ("head_dim", 64), C_EQ("group", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cGdpChunk[] = {
    C_EQ("head_k", 128), C_GE("head_v", 32), C_LE("head_v", 128), C_DIV("head_v", 32),
    C_GE("householder", 2), C_LE("householder", 4), C_GE("heads", 1), C_LE("heads", 65535),
    C_IN("dtype", "bf16"),
};
/* NemoChonk's sparse attention core (r3d_attn_mqa_sparse_h256.hip, the gfx11 port of libr4d's). */
static const RadConstraint cMqaSparseBf16[] = { C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1),
                                                C_LE("heads", 64), C_EQ("head_dim", 256),
                                                C_GE("block_size", 1), C_IN("dtype", "bf16"),
                                                C_IN("kv_dtype", "bf16") };
static const RadConstraint cMqaSparseFp8ds[] = { C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1),
                                                 C_LE("heads", 64), C_EQ("head_dim", 256),
                                                 C_GE("block_size", 1), C_IN("dtype", "bf16"),
                                                 C_IN("kv_dtype", "fp8_ds") };
static const RadConstraint cKvStoreStreamedFp8ds[] = { C_GE("M", 1), C_LE("M", (int64_t)(UINT32_MAX / 128u)), C_EQ("block_size", 1),
                                                       C_IN("kv_dtype", "fp8_ds"),
                                                       C_GE("head_dim", 128),
                                                       C_LE("head_dim", 4096),
                                                       C_DIV("head_dim", 128),
                                                       C_EQ("n_head_kv", 1) };

static const RadConstraint cKvStoreFp8ds[] = { C_GE("M", 1), C_GE("head_dim", 128),
                                               C_LE("head_dim", 4096), C_DIV("head_dim", 128),
                                               C_GE("block_size", 1) };
/* `quant_act_i8` is the per-row int8 whose codes are in the int8 WMMA's step order, so its width
 * is a whole 16-byte step. `quant_act_i8g` is per group with row-major codes, as a dot2 GEMM reads
 * them; it is the activation of this library's i8a8 row. */
static const RadConstraint cQuantI8[]    = { C_IN("dtype", "bf16"), C_EQ("group", R3D_W8_GROUP),
                                             C_DIV("n", 16) };
static const RadConstraint cQuantI8g[]   = { C_IN("dtype", "bf16"), C_EQ("group", R3D_W8_GROUP),
                                             C_DIV("n", 4) };
static const RadConstraint cPrefetch[] = { C_GE("bytes", 1) };
/* group is the block width: the kernel instantiates 128, 256 and 512 (the shim declines the
 * DIV-legal 384, which no wave form serves). */
static const RadConstraint cHadQuantFp8[] = { C_IN("dtype", "bf16"), C_EQ("group", 128),
                                              C_EQ("n", 128) };
static const RadConstraint cQuantCols[] = { C_IN("dtype", "bf16"), C_DIV("n", 8) };
static const RadConstraint cHadQuantI8g[] = { C_IN("dtype", "bf16"), C_EQ("group", 128),
                                              C_DIV("n", 128) };
static const RadConstraint cGatedHadQuantI8gMg[] = { C_IN("dtype", "bf16"), C_EQ("group", 128),
                                                     C_DIV("n", 128), C_GE("n", 256) };
static const RadConstraint cGateHadQuantI8g[] = { C_IN("dtype", "bf16"), C_EQ("group", 128),
                                                  C_DIV("n", 128) };
static const RadConstraint cRmsHadQuantI8g[] = { C_IN("dtype", "bf16"), C_EQ("group", 128),
                                                 C_DIV("n", 128), C_GE("n", 384) };
/* IQ8R's group (15a-15e): the rotated int8 producers at one scale per 256 columns. */
static const RadConstraint cHadQuantI8gWide[] = { C_IN("dtype", "bf16"), C_EQ("group", 256),
                                                  C_DIV("n", 256) };
static const RadConstraint cRmsHadQuantI8gWide[] = { C_IN("dtype", "bf16"), C_EQ("group", 256),
                                                     C_DIV("n", 256), C_GE("n", 512) };
/* Not `C_IN("act", "silu sigmoid")`: `act` is optional on the op (a graph may carry libref's
 * integer `mode` instead, and libref defaults to silu), so a band with neither would match no row.
 * The shim reads `act`, then `mode`, then defaults to silu, and refuses gelu, which this unit has no
 * kernel for, with RAD_E_UNSUPPORTED. */
static const RadConstraint cDequantFp8[] = { C_IN("dtype", "fp8_e4m3"),
                                             C_EQ("group", R3D_FP8_BLOCK), C_DIV("n", 4) };
static const RadConstraint cDequantE5[]  = { C_IN("dtype", "fp8_e5m2"),
                                             C_EQ("group", R3D_FP8_BLOCK), C_DIV("n", 4) };
static const RadConstraint cDequantI8[]  = { C_IN("dtype", "i8"), C_EQ("group", R3D_W8_GROUP),
                                             C_DIV("n", 4) };

/* The GEMMs. The skinny row's band is the decode and verify height, M <= 16: it covers a
 * speculative verify with room to spare and stays below the height where staging the activations
 * through LDS pays. K divisible by 8 because the kernel loads 16-byte chunks (kUnit = 8, a_ld % 8).
 * N has no bound: a wave covering N handles the tail, and feed-forward and vocabulary widths
 * (11008, 14336, 128256, a checkpoint's `intermediate_size`) vary. */
static const RadConstraint cGemmNtF32[] = { C_GE("M", 1),         C_LE("M", 65535),
                                            C_GE("N", 1),         C_LE("N", 512),
                                            C_GE("K", 1),         C_LE("K", 16384),
                                            C_IN("dtype", "bf16") };
static const RadConstraint cGemmM16[] = { C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 16),
                                          C_DIV("K", 8), C_GE("N", 1) };
/* The biased tiled GEMM stages 16-byte chunks, so K must be a multiple of 8 (a chunk is whole or
 * absent); M and N take the kernel's tile tails at any positive extent. */
static const RadConstraint cGemmBias[] = { C_GE("M", 1), C_DIV("K", 8), C_IN("dtype", "bf16") };
static const RadConstraint cGemmM16F16[] = { C_IN("dtype", "f16"), C_GE("M", 1), C_LE("M", 16),
                                             C_DIV("K", 8), C_GE("N", 1) };
/* The a16 band: the 16x16x16 f16 tile's M, the group's K, the tile's N. K divisible by 128
 * because the slab is a whole (scale, zero) group; N by 16 because a wave's column tile is a
 * tile. */
static const RadConstraint cGemmM64W4A16A[] = { C_GE("M", 1), C_LE("M", 64), C_DIV("K", 128),
                                                C_DIV("N", 16), C_IN("dtype", "w4a16_asym") };
/* The 5-bit row: the 4-bit row's band, ParoQuant's int5. */
static const RadConstraint cGemmM64W5A16[] = { C_GE("M", 1), C_LE("M", 64), C_DIV("K", 128),
                                               C_DIV("N", 16), C_IN("dtype", "w5a16") };

/* The gated-delta-net preamble: the chunk width and the key head size are compiled in. */
static const RadConstraint cGdnKktC64[] = { C_GE("M", 1), C_EQ("head_k", 128), C_EQ("chunk", 64),
                                           C_IN("head_ratio", "1 2 3 4 6 8") };

/* The chunked scan: the tile is compiled in for both head sizes and the chunk width. */
static const RadConstraint cGdnChunkScanC64[] = { C_GE("M", 1), C_EQ("head_k", 128),
                                                  C_EQ("head_v", 128), C_EQ("chunk", 64) };
static const RadConstraint cGdnConvUpdW4[] = { C_GE("q_len", 1), C_EQ("head_k", 128),
                                              C_EQ("head_v", 128), C_EQ("conv_width", 4) };
static const RadConstraint cGdnRecurrent[] = { C_GE("q_len", 1), C_EQ("head_k", 128),
                                              C_EQ("head_v", 128) };
static const RadConstraint cGdnConvRecurrent[] = { C_GE("q_len", 1), C_EQ("head_k", 128),
                                                   C_EQ("head_v", 128), C_EQ("conv_width", 4) };

static const RadConstraint cMoeRouterTopkBf16[] = { C_IN("dtype", "bf16"), C_GE("top_k", 1),
                                                    C_LE("top_k", 32), C_GE("n_expert", 1),
                                                    C_LE("n_expert", 512) };
static const RadConstraint cMoeScatter[] = { C_GE("n_expert", 1), C_LE("n_expert", 512),
                                             C_GE("top_k", 1) };
/* The grouped E4M3 GEMM: the model's `fp8a8f32` experts (E4M3 codes, f32 scales per 128 of K,
 * the kServed table in arch/common/rad_block_moe_fp8.h). The `mxfp4a8` experts (E2M1 weights,
 * E8M0 scales) are a different dtype and a different row. */
static const RadConstraint cMoeGemmQ[] = { C_IN("dtype", "fp8a8f32"), C_GE("n_expert", 1),
                                           C_GE("top_k", 1) };
/* a_group: the activation scale's group, a multiple of 32 (ERNIE-5.5 quantises its expert
 * activations per 32). A row that ignored it read a g32 scale table at the g128 column. */
static const RadConstraint cMoeGemmMxfp4[] = { C_IN("dtype", "mxfp4a8"), C_GE("n_expert", 1),
                                               C_GE("top_k", 1), C_GE("a_group", 32),
                                               C_DIV("a_group", 32) };
#ifdef R3D_EXPERT_IQR
#define IQR_GATE_CONSTRAINTS(even, odd) { C_IN("dtype", "i8a8h"), C_IN("a_order", "token"), \
       C_GE("M", 1), C_LE("M", 2048), C_EQ("N", even), C_EQ("N_odd", odd), C_EQ("K", 2560), \
       C_EQ("K_odd", 2560), C_EQ("n_expert", 512), C_EQ("top_k", 10), C_EQ("group", 128), \
       C_EQ("a_group", 128), C_EQ("parts", 2) }
static const RadConstraint cIqrGateEvenWide[] = IQR_GATE_CONSTRAINTS(768, 512);
static const RadConstraint cIqrGateOddWide[] = IQR_GATE_CONSTRAINTS(512, 768);
static const RadConstraint cIqrGateFull[] = IQR_GATE_CONSTRAINTS(1280, 1280);
#undef IQR_GATE_CONSTRAINTS
static const RadConstraint cMoeGemmIqr[] = {
    C_GE("M", 1), C_DIV("N", 16), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_EQ("group", 128), C_IN("dtype", "i8a8h"), C_GE("a_group", 128), C_LE("a_group", 256),
};
#endif
static const RadConstraint cMoeGemmQW4A8[] = { C_IN("dtype", "w4a8"), C_GE("n_expert", 1),
                                               C_GE("top_k", 1) };
/* moe_gemm_q dtype i8a8 / i8a8h, at an activation scale per 128 or per 256 of K (IQ8R's activation),
 * as libhalo's cMoeGemmI8 "128 256": the kernel folds 128-block b with activation scale b / 2 at 256
 * (and refuses a K that is not whole 256s there). C_IN is for string parameters, so the integer
 * a_group is bounded and stepped instead. `a_group` is optional on the op, so a band that leaves it
 * out does not resolve to this row (as libhalo's). */
static const RadConstraint cMoeGemmI8A8[] = {
    C_GE("M", 1), C_DIV("N", 64), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_EQ("group", 128), C_IN("dtype", "i8a8 i8a8h"),
    C_GE("a_group", 128), C_LE("a_group", 256), C_DIV("a_group", 128),
};
/* The same dtype's a_group=256 band, on r3dh's two-class int8-expert launch (the mod4 row's kernel),
 * which folds one activation scale per 256 of K (kModeAg2). Bounded, not listed: `a_group` is an
 * int, and a C_IN string list on an int parameter matches nothing. */
static const RadConstraint cMoeGemmI8A8Ag2[] = {
    C_GE("M", 1), C_DIV("N", 64), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_EQ("group", 128), C_IN("dtype", "i8a8 i8a8h"),
    C_GE("a_group", 256), C_LE("a_group", 256),
};
/* moe_gemm_q dtype w4a8i8 / w4a8i8h / w4nl64a8i8h / w4nl32a8i8h (libhalo's cMoeGemmW4I8's four
 * names, as the mod4 row's list; the entry r3dh_rad_moe_gemm_w4a8i8 dispatches all four -- forms
 * 1 to 3); a_group is bounded, not listed: C_IN is for string parameters; the shim serves 128 and
 * 256). */
static const RadConstraint cMoeGemmW4nl[] = { C_GE("M", 1), C_DIV("N", 64), C_DIV("K", 128),
    C_GE("n_expert", 1), C_LE("n_expert", 65536), C_GE("top_k", 1), C_EQ("group", 128),
    C_IN("dtype", "w4a8i8 w4a8i8h w4nl64a8i8h w4nl32a8i8h"), C_GE("a_group", 128),
    C_LE("a_group", 256) };
/* The four-class (mod 4) forms of the same kernels, over moe_gemm_q_mod4: libhalo's constraint
 * bands verbatim, except `a_group` -- the op declares it an int, and a C_IN string list on an int
 * parameter matches nothing (check_table refuses it), so the "128 256" list becomes the bounded
 * range cMoeGemmW4nl already uses for the same gap. */
static const RadConstraint cMoeGemmW4[] = {
    C_GE("M", 1), C_DIV("N", 64), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_EQ("group", 128),
    C_IN("dtype", "w4a8 w4a8h w4nla8h w4nl64a8h w4nl32a8h w5nl64a8h"),
};
static const RadConstraint cMoeGemmI8[] = {
    C_GE("M", 1), C_DIV("N", 64), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_EQ("group", 128), C_IN("dtype", "i8a8 i8a8h"),
    C_GE("a_group", 128), C_LE("a_group", 256),
};
static const RadConstraint cMoeGemmW4I8[] = {
    C_GE("M", 1), C_DIV("N", 64), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_EQ("group", 128),
    C_IN("dtype", "w4a8i8 w4a8i8h w4nl64a8i8h w4nl32a8i8h"), C_GE("a_group", 128),
    C_LE("a_group", 256),
};
static const RadConstraint cMoeGemmW4A4[] = { C_IN("dtype", "w4a4"), C_GE("n_expert", 1),
                                                C_GE("top_k", 1) };
static const RadConstraint cMoeGather[] = { C_GE("M", 1), C_GE("n", 1), C_GE("top_k", 1),
                                             C_IN("dtype", "bf16") };
/* NemoChonk's (mistrallarge5) elementwise ops, bf16 rows (r3d_nemochonk_elem_bf16.hip, the gfx11
 * copy of libr4d's). The entry points take any n and row pitch (eight columns a thread where
 * pitches and bases allow) and at most 8 streams, ref_wres.cpp's bound. */
static const RadConstraint cRelu2Clamped[] = {
    C_GE("M", 1), C_GE("n", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cWres[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("streams", 1), C_LE("streams", 8), C_IN("dtype", "bf16"),
};
/* No constraint on `n_local`: it is optional, and a band that leaves it out (every expert local)
 * would not resolve to a row that constrains it; the kernel reads it absent as `n_expert`. */
static const RadConstraint cRouterTopkScatter[] = { C_GE("M", 1), C_GE("n_expert", 1),
                                                    C_GE("top_k", 1), C_LE("n_expert", 512),
                                                    C_IN("dtype", "bf16") };
/* M <= 16 is gemm_nt_bf16_m16's band; the gate GEMM is the same row at N = 1. */
static const RadConstraint cRouterGemmTopkScatter[] = {
    C_GE("M", 1), C_LE("M", 16), C_DIV("K", 8), C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32), C_IN("dtype", "bf16") };
/* The same op on libhalo's kernel for M = 1..64 (m16 phase to 16 rows, WMMA above); it outranks the row above, which keeps the K % 16 == 8 shapes. K % 16
 * because a wave-matrix step is 16 deep. */
static const RadConstraint cRouterGemmTopkScatterM64[] = {
    C_GE("M", 1), C_LE("M", 64), C_DIV("K", 16), C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32), C_IN("dtype", "bf16") };
static const RadConstraint cRouterSigmoidGroup[] = { C_GE("M", 1),        C_LE("M", 65535),
                                                     C_GE("n_expert", 1), C_LE("n_expert", 512),
                                                     C_GE("top_k", 1),    C_LE("top_k", 32),
                                                     C_GE("n_group", 1),  C_LE("n_group", 32),
                                                     C_IN("dtype", "f32") };
static const RadConstraint cMoeGemmBf16[] = { C_IN("dtype", "bf16"), C_GE("n_expert", 1),
                                              C_GE("top_k", 1) };
/* The vocabulary projection has no `dtype` constraint because its band carries no `dtype` key: the
 * head's dtype is a property of the weight (libref checks it with a `check_dtypes` hook). A
 * constraint on a key the band lacks does not hold, which would leave only the host kernel and the
 * engine would refuse to start, so the shim refuses an unsupported dtype instead.
 * `n_embd % 32` is the entry's chunk rule, stated so a band outside it is refused at declare rather
 * at launch. A narrow head (e.g. two rerank scores) writes scalar stores from the same kernel. */
static const RadConstraint cLogitsGemm[] = { C_GE("M", 1), C_GE("n_vocab", 1),
                                             C_DIV("n_embd", 32) };
static const RadConstraint cLogitsGemmI8[] = { C_DIV("n_embd", 128), C_IN("dtype", "bf16") };
/* DeepSeek-V4.1's elem ops (libr4d's r4d_ds41_elem.inc), worker G-tail's ledger: what each launch
 * in r3d_ds41_elem_g.hip accepts; a condition between parameters is refused there and by libref
 * alike. Batch D1 is stream_gate_add; the roundtrip and router rows land in batches D2/D3 with
 * their own constraint sets. */
static const RadConstraint cDs41StreamGate[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("hc", 1), C_LE("hc", 16), C_IN("dtype", "bf16"),
};
/* One row a format, so each states the scales that format takes (r4d verbatim). The kernel also
 * accepts f32 scale for fp8 and e4m3 scale for fp4, and refuses the cross combinations. */
static const RadConstraint cDs41QuantFp8[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("block", 1), C_IN("format", "fp8_e4m3"),
    C_IN("scale", "ue8m0 f32"), C_IN("dtype", "bf16"),
};
static const RadConstraint cDs41QuantFp4[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("block", 1), C_IN("format", "fp4_e2m1"),
    C_IN("scale", "ue8m0 e4m3"), C_IN("dtype", "bf16"),
};
/* The fused chains (r4d verbatim, incl. the shared rope constraint macro). One row a format, as
 * for the quant pair. */
#define C_DS41_ROPE                                                                                \
    C_GE("M", 1), C_GE("n_head", 1), C_GE("head_dim", 2), C_GE("rot", 2), C_DIV("rot", 2),         \
        C_GE("off", 0), C_GE("inverse", 0), C_LE("inverse", 1), C_IN("mode", "gptj neox"),          \
        C_GE("block", 1), C_IN("dtype", "bf16")
static const RadConstraint cDs41RopeRtFp8[] = {
    C_DS41_ROPE, C_IN("format", "fp8_e4m3"), C_IN("scale", "ue8m0 f32"),
};
static const RadConstraint cDs41RopeRtFp4[] = {
    C_DS41_ROPE, C_IN("format", "fp4_e2m1"), C_IN("scale", "ue8m0 e4m3"),
};
#undef C_DS41_ROPE
/* top_k <= 32: round j parks its pick on lane j of the row's wave (r4d verbatim). */
static const RadConstraint cDs41RouterScored[] = {
    C_GE("M", 1),     C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32),   C_IN("score", "sigmoid sqrtsoftplus softmax"),
    C_IN("dtype", "f32"),
};
/* router_scored_topk_vl: HF's gate swaps its correction bias for bias_vl on image-span rows (the
 * `mask`). Same limits; selection moves, weights don't. */
static const RadConstraint cDs41RouterScoredVL[] = {
    C_GE("M", 1),     C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32),   C_IN("score", "sigmoid sqrtsoftplus softmax"),
    C_IN("dtype", "f32"),
};
/* logits_gemm_bf16_wmma: the verify/draft band the f32-logits WMMA form serves. n_embd on the 16
 * (the WMMA k-step), M capped at 64, the head read on the wave-matrix. Mirrors libr4d's
 * cLogitsGemmWmma. */
static const RadConstraint cLogitsGemmWmma[] = { C_GE("M", 17), C_LE("M", 64), C_DIV("n_embd", 16),
                                                 C_IN("dtype", "bf16") };
/* The quantised GEMM above decode heights. Here `dtype` is the operand scheme (gemm_q_shape
 * switches on it), so C_IN filters rows, unlike logits_gemm, where the band's dtype names the
 * activation. M >= 17 complements gemm_nt_q_fp8a8_m16's M <= 16; a higher floor would leave batched
 * decode at 17..64 rows unserved. The tile's k-chunk (32) divides the container's scale block
 * (128), so `group` is an equality and `K` a divisibility. */
static const RadConstraint cGemmQFP8Tiled[] = { C_IN("dtype", "fp8a8 fp8a8f32"),
                                                C_EQ("group", R3D_FP8_BLOCK), C_GE("M", 17),
                                                C_DIV("K", 128) };
/* The OCP-MXFP4 rows: e2m1 weight codes with one e8m0 scale per 32 of K, the activation scaled per
 * 128. Both are fixed by the format, so the `group` key has no kernel-side meaning and is not
 * constrained (the reference derives the planes from it). K % 128 covers the 32-block, the bands
 * split at M = 16 / 17 as for fp8a8, and the dtype names the whole scheme. */
static const RadConstraint cGemmQMxfp4a8M16[]  = { C_IN("dtype", "mxfp4a8"),
                                                   C_GE("M", 1),
                                                   C_LE("M", 16), C_DIV("K", 128), C_GE("N", 1) };
static const RadConstraint cGemmQMxfp4a8Tiled[] = { C_IN("dtype", "mxfp4a8"),
                                                    C_GE("M", 17),
                                                    C_DIV("K", 128) };
/* The symmetric int4 / int8 weight grids at decode heights: the block is the weight's scale group
 * (128) and the band is M <= 16. No row serves the 8-bit grid at prefill heights. */
static const RadConstraint cGemmQW4A8M16[]  = { C_IN("dtype", "w4a8"),
                                                C_GE("M", 1), C_LE("M", 16),
                                                C_DIV("K", 128), C_GE("N", 1) };
static const RadConstraint cGemmQW8A8M16[]  = { C_IN("dtype", "w8a8"),
                                                C_GE("M", 1), C_LE("M", 16),
                                                C_DIV("K", 128), C_GE("N", 1) };
/* The w4a8 decode band again, for the bandwidth kernel (r3d_gemm_w4a8_skinny.hip): the same
 * constraints as cGemmQW4A8M16, ranked above it. */
static const RadConstraint cGemmQW4A8Skinny[] = { C_IN("dtype", "w4a8"),
                                                  C_GE("M", 1), C_LE("M", 16),
                                                  C_DIV("K", 128), C_GE("N", 1) };

/* The w8a8 wave-matrix arm at prefill heights. 17 <= M <= 127 complements cGemmQW8A8M16's
 * M <= 16, so the two rows never compete for a band. K % 128 is the scale group. */
static const RadConstraint cGemmQW8A8M64[]  = { C_IN("dtype", "w8a8"),
                                                C_GE("M", 17), C_LE("M", 127),
                                                C_DIV("K", 128), C_GE("N", 1) };
/* libhalo's wa8 tiled family (r3dh_gemm_wa8_tiled.hip): the prefill and large-M forms of the
 * w4a8/w8a8 GEMMs. libhalo's kernels read the weight in the fragment order its halo_rad_layout_w4
 * / _w8a8 hooks repack it into; here the kernel reads libr3d's stored form instead (row-major
 * codes and the plain f16 scale plane, as the m16/m64 rows do) and builds the fragment order in
 * LDS, because a weight is stored once and a packed form would move the decode rows with it. So
 * the rows carry no layout hook and take the m16 rows' shape hook (the same operands). libhalo's
 * bands -- the group is the kernel's 128-K scale group -- and priorities (prefill 40 above tiled
 * 30), which sit below the m16/m64 rows (R3D_PRIO_GEMM_FP8): w4a8 is m16 to M 16 and the prefill
 * row above; w8a8 is m16 to 16, m64 to 127 and the tiled row above. libhalo's gemm_w4a8_tiled
 * is not registered: on w4a8 the prefill row outranks it, and its w4a8_asym arm reads a zero
 * packed beside the scale that libr3d's planes do not carry (gemm_nt_q_w2a8_tiled serves that
 * dtype, in its own stored form). */
extern "C" int r3dh_rad_gemm_w4a8_prefill(const RadArgs*, RadStream);
extern "C" int r3dh_rad_gemm_w8a8_tiled(const RadArgs*, RadStream);
static const RadConstraint cGemmW4A8Prefill[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 256),
    C_EQ("group", 128), C_IN("dtype", "w4a8"),
};
static const RadConstraint cGemmW8A8Tiled[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 256),
    C_EQ("group", 128), C_IN("dtype", "w8a8"),
};


/* The tiled bf16 GEMM at prefill heights. M >= 17 complements cGemmM16's M <= 16, so the two rows
 * never compete for a band: the skinny shape (a wave a run of columns, the weight streamed through
 * registers) suits up to 16 rows and the 128x128 tile suits more. K % 32 is the tile's k-chunk and
 * N >= 8 the bf16 store run. */
static const RadConstraint cGemmNTTiled[] = { C_IN("dtype", "bf16"), C_GE("M", 17), C_DIV("K", 32),
                                              C_GE("N", 8) };
/* The ragged bf16 GEMM at prefill heights. M >= 17 complements cGemmM16; K % 16 is the wave
 * matrix's k step (a ragged end zero-fills); N has no floor, the tiled row's N >= 8 is its store
 * run. */
static const RadConstraint cGemmNTRagged[] = { C_IN("dtype", "bf16"), C_GE("M", 17), C_DIV("K", 16),
                                               C_GE("N", 1) };
/* The quantised GEMM: the scheme names the row, the weight's block is the container's, and a split
 * must end on a block boundary (gemm_tune_valid). `group` is required and every band names it, so
 * the row constrains it. `pb1` and `pb2` are optional, and a constraint on a key the band omits does
 * not hold, so constraining them would send every GEMM band of a container using the default block
 * to the reference's host kernel. The launcher defaults them to `group` (r3d_gemm_fp8a16_nt_m1.hip)
 * and refuses a pb2 that differs from the code group, the container's own invariant. */
static const RadConstraint cGemmQFp8a16[] = { C_IN("dtype", "fp8a16"),
                                              C_EQ("group", R3D_FP8_BLOCK), C_GE("M", 1),
                                              C_LE("M", 16), C_DIV("K", 128), C_GE("N", 1) };
static const RadConstraint cGemmQFp8a8[]  = { C_IN("dtype", "fp8a8"),
                                              C_EQ("group", R3D_FP8_BLOCK), C_GE("M", 1),
                                              C_LE("M", 16), C_DIV("K", 128), C_GE("N", 1) };

/* ================================================================== the rows
 *
 * Declaration order is the tie-break within one priority, so rows that share an op are declared
 * narrowest first.
 */
/* Constraint arrays are declared ahead of the rows that use them, each with a comment naming the
 * row it serves. */

/* ================================================================== the fused-MLP rows
 *
 * Two rows llama graphs ask for that the model unit serves. `silu_mul` constrains only the dtype
 * and an even `n`: `act` is not in this op's parameter list (the op fuses one fixed activation), and
 * a constraint on a key the band lacks does not hold, so the act_mul constraints would match no band.
 * `rmsnorm_quant_fp8` requires the group the kernel covers with a wave to divide `n`; the standalone
 * quantiser's `n % 4` would admit bands this kernel refuses at launch.
 */
static const RadConstraint cNormJoin[] = {
    C_GE("n", 1), C_LE("n", 6144), C_IN("dtype", "bf16"),
};
static const RadConstraint cNormJoinRoute[] = {
    C_GE("n", 128), C_LE("n", 6144), C_DIV("n", 128), C_EQ("group", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cGeluMul[]     = { C_IN("dtype", "bf16") };
static const RadConstraint cSoftcapBf16[] = { C_IN("dtype", "bf16") };
static const RadConstraint cSoftcapF32[]  = { C_IN("dtype", "f32") };
static const RadConstraint cRmsQuantFp8[] = { C_IN("dtype", "bf16"), C_EQ("group", R3D_FP8_BLOCK),
                                              C_DIV("n", R3D_FP8_BLOCK) };

/* The sampler's pre-filters constrain only `n_vocab`. Their bands carry `n_vocab` and `M` (plus
 * `vocab_off`, and `k` for logprobs) and no `dtype` key, so a dtype constraint would match no band;
 * the shims check that the tensors are f32. `k <= 64` is the depth of the logprobs kernel's pool, so
 * the row serves exactly the bands its launcher accepts.
 */
static const RadConstraint cSampleF32[]      = { C_GE("n_vocab", 1) };
static const RadConstraint cSampleLogprobs[] = { C_GE("n_vocab", 1), C_GE("k", 1), C_LE("k", 64) };

/* The attention rows bind the two dtype keys, the head width the kernel's tile is built for, and
 * the q_len bucket boundary the two kernels are split at. `gqa`, `window` and `causal` are left
 * free: the kernel walks the mask for any gqa the shim accepts and any window, and a constraint on
 * them would only exclude bands it serves. */
/* attn_decode_h256_gqa6_i8: libhalo's cAttnDecodeI8 (the verify width is q_len <= 10 at gqa 6). */
static const RadConstraint cAttnDecodeH256G6I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};

/* The rotated int4 / int6 caches (kv-cache-dtype i4r, i6r; abi/rad_kv_i4r.h) at the dense Qwen3.5 /
 * 3.8 geometry arch/qwen35_fp8 declares under them: head_dim 256, 6 queries a KV head, 4-token
 * pages. libr4d's cAttnDecodeH256G6Bs4I4r / I6r. */
static const RadConstraint cAttnDecodeH256G6Bs4I4r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i4r"),
};
static const RadConstraint cAttnDecodeH256G6Bs4I6r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i6r"),
};
static const RadConstraint cAttnDecodeH256G4Bs4I4r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i4r"),
};
static const RadConstraint cAttnDecodeH256G4Bs4I6r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i6r"),
};
static const RadConstraint cAttnDecodeH256G8Bs4I4r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i4r"),
};
static const RadConstraint cAttnDecodeH256G12I4r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i4r"),
};
static const RadConstraint cAttnDecodeH256G8Bs4I6r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i6r"),
};
static const RadConstraint cAttnDecodeH256G12I6r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i6r"),
};
/* The gated-attention prologue with the rotated store folded in (Qwen3.5-class models store K
 * through it, never through kv_store). */
static const RadConstraint cQkNormRopeGateKvI4r[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 64),
    C_GE("block_size", 1), C_IN("kv_dtype", "i4r"),
};
static const RadConstraint cQkNormRopeGateKvI6r[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 64),
    C_GE("block_size", 1), C_IN("kv_dtype", "i6r"),
};
static const RadConstraint cAttnPrefillH256G6Bs4I4r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i4r"),
};
static const RadConstraint cAttnPrefillH256G6Bs4I6r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i6r"),
};
static const RadConstraint cAttnPrefillH256G4Bs4I4r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i4r"),
};
static const RadConstraint cAttnPrefillH256G4Bs4I6r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i6r"),
};
static const RadConstraint cAttnPrefillH256G8Bs4I4r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i4r"),
};
static const RadConstraint cAttnPrefillH256G12I4r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i4r"),
};
static const RadConstraint cAttnPrefillH256G8Bs4I6r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i6r"),
};
static const RadConstraint cAttnPrefillH256G12I6r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i6r"),
};
/* Their store: a head is one wave's, so head_dim 64, 128 or 256 (libr4d's cKvStoreI4r / I6r). */
static const RadConstraint cKvStoreI4r[] = { C_GE("block_size", 1), C_DIV("head_dim", 64),
                                             C_LE("head_dim", 256), C_IN("kv_dtype", "i4r") };
static const RadConstraint cKvStoreI6r[] = { C_GE("block_size", 1), C_DIV("head_dim", 64),
                                             C_LE("head_dim", 256), C_IN("kv_dtype", "i6r") };

/* attn_decode_h256_gqa8_i8: libhalo's cAttnDecodeH256G8I8 (causal or not; the verify width is q_len <= 8). */
static const RadConstraint cAttnDecodeH256G8I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
/* attn_prefill_h256_gqa{6,8}_i8: libhalo's cAttnPrefillI8 and cAttnPrefillH256G8I8: causal, no q_len bound. */
static const RadConstraint cAttnPrefillH256G6I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH256G8I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH256G8Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G8Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};

/* The gqa 12 rows (Qwen3.8 Flash Next): libhalo's cAttn*H256G12*, page 4 and q_len <= 5. */
static const RadConstraint cAttnPrefillH256G12I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH256G12Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G12I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256G12Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnPrefillH256G6Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G6Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* attn_decode_h128_gqa4_bf16kv: libhalo's windowed gqa 4 decode over the bf16 cache; the window is a
 * launch argument (0 = full attention), causal either way. Window 0 is also taken from
 * attn_paged_bf16_decode: libhalo serves those shapes with the same kernel (kspeed, window 0 q_len 1:
 * 7.90 us here, 7.97 us libhalo's attn_decode_h128, 10.98 us the old row), so the row is not slower. */
static const RadConstraint cAttnDecodeH128G4Bf16[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* attn_decode_h128_gqa4_i8: the same over the int8 cache (libhalo's cAttnDecodeH128I8). */
static const RadConstraint cAttnDecodeH128G4I8[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128G8I8[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_GE("q_len", 1), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
/* This wave's h128 lattice remainder (libhalo's gqa-7 and gqa-16 units, halo_attn_paged_h128_gqa7.hip
 * / _gqa16.hip): the split-KV decode body at the ratios, window 0 as the rows state. The decode
 * verify width is the body's MAXR over the ratio -- 63 / 7 = 9 query positions at gqa 7 (the unit
 * lowers its row tiles to hold 63), 128 / 16 = 8 at gqa 16 (the eight-row-tile kernel, which the
 * body allows at head_dim 128 where a row tile is one wave). The prefill legs are causal only. */
static const RadConstraint cAttnDecodeH128G7Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 7), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 9), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH128G7I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 7), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 9), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128G16Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 16), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH128G16I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 16), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128G7Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 7), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnPrefillH128G7I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 7), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128G16Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 16), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnPrefillH128G16I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 16), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
/* head_dim 256 at 4 queries per KV head, paged block 16 (libhalo's gqa-4 unit's H256 leg, the
 * decode verify width 64 / 4 = 16 query rows) and at 1 (libr4d's gqa-1 unit, plain MHA, bf16
 * cache only), plus head_dim 64 at 4 (LFM2's 32 over 8, the prefill body's h64 leg). */
static const RadConstraint cAttnDecodeH256G4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH256G4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnPrefillH256G4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH64G4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 64), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnPrefillH64G4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 64), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH256G1Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 1), C_EQ("block_size", 16),
    C_GE("causal", 0), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256Gqa2I8[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256Gqa2Bf16[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* libhalo's windowed kernels: any q_len, causal or not, `window` a runtime field (head_dim 256 / gqa 2 and 512 / gqa 8 as Gemma 4 asks; head_dim 128 / gqa 1 and 4 over the int8 cache -- Unlimited-OCR's MHA decoder and LFM3's sliding layers, worker A's h128 i8 lattice). They rank below the decode rows. */
#define R3D_WIN_C(NAME, HD, G, KV, WMIN)                                                           \
    static const RadConstraint NAME[] = {                                                          \
        C_EQ("head_dim", HD), C_EQ("gqa", G), C_EQ("block_size", 16), C_GE("causal", 0),           \
        C_GE("window", WMIN), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", KV),                       \
    };
R3D_WIN_C(cWinH128G8Bf16, 128, 8, "bf16", 1)
R3D_WIN_C(cWinH128G8I8, 128, 8, "i8", 0)
R3D_WIN_C(cWinH128G1I8, 128, 1, "i8", 0)
R3D_WIN_C(cWinH128G4I8, 128, 4, "i8", 0)
R3D_WIN_C(cWinH256G2Bf16, 256, 2, "bf16", 0)
R3D_WIN_C(cWinH256G2I8, 256, 2, "i8", 0)
R3D_WIN_C(cWinH512G8Bf16, 512, 8, "bf16", 0)
R3D_WIN_C(cWinH512G8I8, 512, 8, "i8", 0)
/* The rest of libhalo's window lattice (halo_rows.cpp's HALO_WIN_C), the qrow rows' half of it:
 * the same geometries at the bf16 and int8 caches, the E4M3 leg dropped. h256 at gqa 4 and 8 take
 * a window only (C_GE 1), leaving the window-0 band to the gqa8 decode rows above, as in libhalo;
 * every other geometry here is the qrow rows' alone. */
R3D_WIN_C(cWinH128G1Bf16, 128, 1, "bf16", 0)
R3D_WIN_C(cWinH128G4Bf16, 128, 4, "bf16", 0)
R3D_WIN_C(cWinH128G16Bf16, 128, 16, "bf16", 0)
R3D_WIN_C(cWinH128G16I8, 128, 16, "i8", 0)
R3D_WIN_C(cWinH256G1Bf16, 256, 1, "bf16", 0)
R3D_WIN_C(cWinH256G1I8, 256, 1, "i8", 0)
R3D_WIN_C(cWinH256G4Bf16, 256, 4, "bf16", 1)
R3D_WIN_C(cWinH256G4I8, 256, 4, "i8", 1)
R3D_WIN_C(cWinH256G8Bf16, 256, 8, "bf16", 1)
R3D_WIN_C(cWinH256G8I8, 256, 8, "i8", 1)
R3D_WIN_C(cWinH512G1Bf16, 512, 1, "bf16", 0)
R3D_WIN_C(cWinH512G1I8, 512, 1, "i8", 0)
R3D_WIN_C(cWinH512G2Bf16, 512, 2, "bf16", 0)
R3D_WIN_C(cWinH512G2I8, 512, 2, "i8", 0)
R3D_WIN_C(cWinH512G4Bf16, 512, 4, "bf16", 0)
R3D_WIN_C(cWinH512G4I8, 512, 4, "i8", 0)
R3D_WIN_C(cWinH512G16Bf16, 512, 16, "bf16", 0)
R3D_WIN_C(cWinH512G16I8, 512, 16, "i8", 0)
#undef R3D_WIN_C

/* ------------------------------------------------------------------ libhalo's windowed family
 * (worker D's port): the constraints of the windowed h256 gqa 8 pair, attn_paged_sink,
 * attn_paged_rel and attn_paged_anchor_window, mirroring libhalo's row table row for row. The
 * kernels are libhalo's -- r3dh_attn_window.hip re-ported from its 2.6.0 body and
 * r3dh_attn_rel.hip ported verbatim; the rows sit in kKernels[] below. */

/* attn_paged at h256 gqa 8, windowed: window 0 stays on the prefill and decode rows (libhalo's
 * WMIN 1 for this geometry), so these two carry every sliding-layer step of Gemma 4's text model.
 * attn_paged_sink reuses the windowed geometries' constraints, as libhalo's table does; DSpark's
 * anchor family uses the same geometries with a positive window required. */
#define R3D_WIN_C(NAME, HD, G, KV, WMIN)                                                           \
    static const RadConstraint NAME[] = {                                                          \
        C_EQ("head_dim", HD), C_EQ("gqa", G), C_EQ("block_size", 16), C_GE("causal", 0),           \
        C_GE("window", WMIN), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", KV),                       \
    };
R3D_WIN_C(cWinH64G8Bf16, 64, 8, "bf16", 0)
R3D_WIN_C(cWinH64G8I8, 64, 8, "i8", 0)
R3D_WIN_C(cSinkH128G8Bf16, 128, 8, "bf16", 0)
R3D_WIN_C(cSinkH128G8I8, 128, 8, "i8", 0)
R3D_WIN_C(cAnchorH128G1Bf16, 128, 1, "bf16", 1)
R3D_WIN_C(cAnchorH128G1I8, 128, 1, "i8", 1)
R3D_WIN_C(cAnchorH128G3Bf16, 128, 3, "bf16", 1)
R3D_WIN_C(cAnchorH128G3I8, 128, 3, "i8", 1)
R3D_WIN_C(cAnchorH256G1Bf16, 256, 1, "bf16", 1)
R3D_WIN_C(cAnchorH256G1I8, 256, 1, "i8", 1)
R3D_WIN_C(cAnchorH256G2Bf16, 256, 2, "bf16", 1)
R3D_WIN_C(cAnchorH256G2I8, 256, 2, "i8", 1)
R3D_WIN_C(cAnchorH256G4Bf16, 256, 4, "bf16", 1)
R3D_WIN_C(cAnchorH256G4I8, 256, 4, "i8", 1)
R3D_WIN_C(cAnchorH256G8Bf16, 256, 8, "bf16", 1)
R3D_WIN_C(cAnchorH256G8I8, 256, 8, "i8", 1)
R3D_WIN_C(cAnchorH512G1Bf16, 512, 1, "bf16", 1)
R3D_WIN_C(cAnchorH512G1I8, 512, 1, "i8", 1)
R3D_WIN_C(cAnchorH512G2Bf16, 512, 2, "bf16", 1)
R3D_WIN_C(cAnchorH512G2I8, 512, 2, "i8", 1)
R3D_WIN_C(cAnchorH512G4Bf16, 512, 4, "bf16", 1)
R3D_WIN_C(cAnchorH512G4I8, 512, 4, "i8", 1)
R3D_WIN_C(cAnchorH512G8Bf16, 512, 8, "bf16", 1)
R3D_WIN_C(cAnchorH512G8I8, 512, 8, "i8", 1)
#undef R3D_WIN_C

/* attn_paged_rel (Inkling 2's attention, r3dh_attn_rel.hip): head_dim 128 at gqa 1, 2, 3, 4 and
 * 8, bf16 or int8 cache, any window (0 is full) and causal or not. One entry per cache form picks
 * the kernel per launch: the WMMA prefill, the packed WMMA verify, the split-KV decode, or the
 * generic kernel for the shapes the others do not take. */
#define R3D_REL_C(NAME, G, KV, ...)                                                                \
    static const RadConstraint NAME[] = {                                                          \
        C_EQ("head_dim", 128), C_EQ("gqa", G), C_EQ("block_size", 16), C_GE("causal", 0),          \
        C_GE("window", 0), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", KV),                          \
        __VA_ARGS__                                                                               \
    };
R3D_REL_C(cRelG1Bf16, 1, "bf16") R3D_REL_C(cRelG1I8, 1, "i8")
R3D_REL_C(cRelG2Bf16, 2, "bf16") R3D_REL_C(cRelG2I8, 2, "i8")
R3D_REL_C(cRelG3Bf16, 3, "bf16") R3D_REL_C(cRelG3I8, 3, "i8")
/* The dispatcher reads the band's upper bound for ragged Q. A block drafter's verify (block 8) has
 * at most eight query rows per sequence, so its columns fit the packed kernel even when total rows
 * do not. */
R3D_REL_C(cRelG3ShortBf16, 3, "bf16", C_LE("q_len", 8))
R3D_REL_C(cRelG3ShortI8, 3, "i8", C_LE("q_len", 8))
R3D_REL_C(cRelG4Bf16, 4, "bf16") R3D_REL_C(cRelG4I8, 4, "i8")
R3D_REL_C(cRelG8Bf16, 8, "bf16") R3D_REL_C(cRelG8I8, 8, "i8")
#undef R3D_REL_C
/* attn_qrow_h128_gqa8_rep2_*: libhalo's cAttnQrowH128G8* -- head_dim 128 at 8 queries per kv head under
 * attn_paged_qrow: the gqa-4 decode kernel above with each kv head mapped onto two query groups
 * (HaloArgs::kv_rep = 2), so q_len * 4 <= 64 bounds it where gqa 8's own decode (q_len <= 8) stops
 * at 8. The 31B's DFlash drafter: 64 heads over 8 kv heads, sliding layers over 2048 and a full
 * non-causal one, at a block of 16. It outranks the windowed qrow rows (R3D_PRIO_ONLY) in its
 * band, as attn_paged's does, since it takes 0.26-0.71 of their time there. */
static const RadConstraint cAttnQrowH128G8Bf16[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnQrowH128G8I8[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
/* attn_paged_qrow_tree: the window rows' geometry, causal only (a tree mask is defined on a causal
 * row) and one verify block at most (q_len * gqa <= 64). */
static const RadConstraint cWinTreeH256G2Bf16[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cWinTreeH256G2I8[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
/* The rest of libhalo's qrow_tree lattice (halo_rows.cpp's HALO_WIN_TREE_PAIR): the same kernel at
 * the geometries libhalo serves, one verify block at most as above (q_len * gqa <= 64, the kernel
 * stages the block's parents once). libhalo's tree rows carry no q_len bound; libr3d keeps its own
 * band, as the h256 gqa 2 pair above does. */
#define R3D_WIN_TREE_C(NAME, HD, G, KV)                                                            \
    static const RadConstraint NAME[] = {                                                          \
        C_GE("window", 0), C_EQ("head_dim", HD), C_EQ("gqa", G), C_EQ("block_size", 16),           \
        C_EQ("causal", 1), C_LE("q_len", 64 / (G)), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", KV), \
    };
R3D_WIN_TREE_C(cWinTreeH256G1Bf16, 256, 1, "bf16")
R3D_WIN_TREE_C(cWinTreeH256G1I8, 256, 1, "i8")
R3D_WIN_TREE_C(cWinTreeH256G4Bf16, 256, 4, "bf16")
R3D_WIN_TREE_C(cWinTreeH256G4I8, 256, 4, "i8")
R3D_WIN_TREE_C(cWinTreeH256G8Bf16, 256, 8, "bf16")
R3D_WIN_TREE_C(cWinTreeH256G8I8, 256, 8, "i8")
R3D_WIN_TREE_C(cWinTreeH512G1Bf16, 512, 1, "bf16")
R3D_WIN_TREE_C(cWinTreeH512G1I8, 512, 1, "i8")
R3D_WIN_TREE_C(cWinTreeH512G2Bf16, 512, 2, "bf16")
R3D_WIN_TREE_C(cWinTreeH512G2I8, 512, 2, "i8")
R3D_WIN_TREE_C(cWinTreeH512G4Bf16, 512, 4, "bf16")
R3D_WIN_TREE_C(cWinTreeH512G4I8, 512, 4, "i8")
R3D_WIN_TREE_C(cWinTreeH512G8Bf16, 512, 8, "bf16")
R3D_WIN_TREE_C(cWinTreeH512G8I8, 512, 8, "i8")
#undef R3D_WIN_TREE_C
/* The open-ended window (attn_paged_ahead, attn_paged_qrow_ahead): non-causal, a window of at
 * least one -- libhalo's HALO_WIN_AHEAD_C at h256, the kernel's FWD instances. */
#define R3D_WIN_AHEAD_C(NAME, HD, G, KV)                                                           \
    static const RadConstraint NAME[] = {                                                          \
        C_EQ("head_dim", HD), C_EQ("gqa", G), C_EQ("block_size", 16), C_EQ("causal", 0),           \
        C_GE("window", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", KV),                          \
    };
R3D_WIN_AHEAD_C(cWinAheadH256G1Bf16, 256, 1, "bf16")
R3D_WIN_AHEAD_C(cWinAheadH256G1I8, 256, 1, "i8")
R3D_WIN_AHEAD_C(cWinAheadH256G2Bf16, 256, 2, "bf16")
R3D_WIN_AHEAD_C(cWinAheadH256G2I8, 256, 2, "i8")
R3D_WIN_AHEAD_C(cWinAheadH256G4Bf16, 256, 4, "bf16")
R3D_WIN_AHEAD_C(cWinAheadH256G4I8, 256, 4, "i8")
R3D_WIN_AHEAD_C(cWinAheadH256G8Bf16, 256, 8, "bf16")
R3D_WIN_AHEAD_C(cWinAheadH256G8I8, 256, 8, "i8")
#undef R3D_WIN_AHEAD_C
/* attn_decode_ghq_h256_gqa{6,8}_i8: the plain rows' geometry plus gate_had_quant_i8g's
 * sigmoid-only group-128 quantiser. */
static const RadConstraint cAttnDecodeGhqH256G6I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGhqH256G6Bs4I4r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i4r"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGhqH256G6Bs4I6r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i6r"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGhqH256G4Bs4I4r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i4r"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGhqH256G4Bs4I6r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i6r"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGhqH256G8Bs4I4r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i4r"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGhqH256G12I4r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i4r"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGhqH256G8Bs4I6r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i6r"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGhqH256G12I6r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i6r"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGhqH256G8I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
/* The 4-token-page lattice (bs4), the QSA indexer's block size: gqa 6 (Qwen3.8-Flash-Next's TP4
 * leg), gqa 4 (libr4d's geometry ported here and to libhalo), the gate_quant companions of #870's
 * gqa8 bs4 pair and #860's gqa12 bs4 pair (their plain and ghq rows are those PRs'; #888's gqa12
 * i4r/i6r rows are another worker's), and the gate_quant companion of the block-16 gqa8 int8
 * pair. `q_len <= 64 / gqa` is the decode verify width. The G8Bs4 and G12 gq pairs duplicate
 * #870's and #860's additions verbatim -- on rebase, keep one copy. */
static const RadConstraint cAttnPrefillH256G6Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnPrefillH256G6Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256G6Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G6Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeGqH256G6Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGqH256G6Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGqH256G8Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGqH256G8Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGqH256G12Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
/* gqa 8 over a 4-token page (Qwen4-35B-A3B's QSA pages): decode q_len <= 8, prefill causal. */
static const RadConstraint cAttnPrefillH256G8Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH256G8Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G8Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256G8Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeGqH256G12I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
/* The gate_quant companion of the block-16 gqa8 int8 pair (libhalo's cAttnDecodeGqH256G8I8). */
static const RadConstraint cAttnDecodeGqH256G8I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
/* gqa 4 over a 4-token page: libr4d's geometry ported here and to libhalo (its rows say
 * q_len <= 16, 64 / 4). */
static const RadConstraint cAttnPrefillH256G4Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnPrefillH256G4Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256G4Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G4Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeGqH256G4Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGqH256G4Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
/* The gate_quant rows over libr4d's rotated int4 / int6 caches (kv-cache-dtype i4r, i6r;
 * abi/rad_kv_i4r.h), at the QSA layers' ratios on 4-token pages -- libr4d's
 * cAttnDecodeGqH256G{4,6,8}Bs4{I4r,I6r} and cAttnDecodeGqH256G12{I4r,I6r} bands, verbatim (the
 * decode bound q_len * gqa <= 64: 16 at gqa 4, 10 at 6, 8 at 8, 5 at 12). The plain and ghq rows
 * over the same caches are #862's and #872's / #888's; these are the E4M3-code rows beside them. */
static const RadConstraint cAttnDecodeGqH256G4Bs4I4r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i4r"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGqH256G4Bs4I6r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i6r"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGqH256G6Bs4I4r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i4r"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGqH256G6Bs4I6r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i6r"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGqH256G8Bs4I4r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i4r"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGqH256G8Bs4I6r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i6r"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGqH256G12I4r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i4r"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGqH256G12I6r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i6r"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
/* The native h128 kernel splits its waves by a shift over {1, 2, 4, 8} and its shim refuses every
 * other gqa (RAD_E_SHAPE), so the band must not claim a ratio the kernel cannot serve: at the
 * decode and prefill priorities these rows tie with the ported gqa-7 and gqa-16 rows, and a tie
 * goes to the row declared first (core/plugin/select.cpp) -- these are declared first, so an
 * unbounded gqa band wins the tie and the step dies at issue (Nemotron-H's 32 over 2 bf16 prefill
 * did). C_LE 8 is the tightest band the constraint language allows on an int parameter (a C_IN
 * list matches nothing on one, as at cMoeGemmW4nl); it leaves gqa 3, 5, 6 and 7 inside, which the
 * kernel also refuses -- a pre-existing gap no arch hits. The i8 cache has no native generic row
 * to tie with, and no fp8 gqa-16 row exists, so neither dtype is banded here. */
static const RadConstraint cAttnBf16Decode[]  = { C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
                                                  C_EQ("head_dim", 128), C_LE("q_len", 16),
                                                  C_LE("gqa", 8) };
static const RadConstraint cAttnPrefillH128G8Wmma[] = {
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"), C_EQ("head_dim", 128),
    C_EQ("gqa", 8), C_EQ("block_size", 16), C_EQ("window", 0), C_EQ("causal", 1), C_GE("q_len", 64),
};
static const RadConstraint cAttnBf16Prefill[] = { C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
                                                  C_EQ("head_dim", 128), C_GE("q_len", 17),
                                                  C_LE("gqa", 8) };
static const RadConstraint cAttnFp8Decode[]   = { C_IN("q_dtype", "bf16"),
                                                  C_IN("kv_dtype", "fp8_e4m3"),
                                                  C_EQ("head_dim", 128), C_LE("q_len", 16) };
static const RadConstraint cAttnFp8Prefill[]  = { C_IN("q_dtype", "bf16"),
                                                  C_IN("kv_dtype", "fp8_e4m3"),
                                                  C_EQ("head_dim", 128), C_GE("q_len", 17) };

/* `row_topk` is banded on dtype, so it has two rows. The candidate stages are banded on `n_cand`,
 * capped at the kernel's ceiling: five f32 arrays of n_cand in LDS is 20 KiB of the 64 KiB, and the
 * shim refuses a wider band (RAD_E_SHAPE). The vocab stages carry `n_vocab` and no dtype key; the
 * shim checks that the logits are f32.
 */
static const RadConstraint cRowTopkBf16[] = { C_IN("dtype", "bf16"), C_GE("N", 1), C_GE("R", 1) };
static const RadConstraint cRowTopkF32[]  = { C_IN("dtype", "f32"),  C_GE("N", 1), C_GE("R", 1) };
static const RadConstraint cSampleCand[]  = { C_GE("n_cand", 1), C_LE("n_cand", 1024) };

/* The container's 2-bit vocab weights. `group` is both the weight's K block and the scale's block.
 * K must also be a multiple of the launcher's chunk (2048 / M-tile), which the launcher refuses and
 * the row does not express. */
static const RadConstraint cGemmQW2A8[]  = { C_IN("dtype", "w2a8"), C_EQ("group", R3D_FP8_BLOCK),
                                             C_GE("M", 1), C_LE("M", 16), C_DIV("K", 128),
                                             C_GE("N", 1) };
/* libhalo's skinny w2a8 row (r3dh_gemm_w2a8_nt.hip): the fragment-order grid, any M up to the shim's bound. */
static const RadConstraint cGemmW2A8Halo[] = { C_DIV("K", 128), C_DIV("N", 16), C_EQ("group", R3D_FP8_BLOCK), C_IN("dtype", "w2a8"), C_GE("M", 1) };

/* The packed-code grids at the heights gemm_nt_q_w2a8_m16 declines. The grid is the container's --
 * one scale and one zero per `group` of codes on a {1, group} plane -- so `group` is the block, and
 * K divides by it because a staged 32-code chunk must sit inside one scale group. */
static const RadConstraint cGemmQW2A8Tiled[] = { C_IN("dtype", "w2a8 w4a8_asym"),
                                                 C_EQ("group", R3D_FP8_BLOCK), C_GE("M", 17),
                                                 C_DIV("K", 128) };

/* `group` is one key for three things: the weight's K block, its row block and the quantiser's
 * group. `act` is C_IN because it is a required string here, not the optional `mode` form. M <= 64
 * is the launcher's ceiling. */
static const RadConstraint cGemmGated[]  = { C_IN("dtype", "fp8a8"),
                                             C_IN("act", "silu sigmoid"),
                                             C_EQ("group", R3D_FP8_BLOCK), C_GE("M", 1),
                                             C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 2),
                                             C_GE("N", 2) };

/* The launcher's compiled geometry: libhalo's constraints, unchanged. block_size's power-of-two
 * requirement is the shim's (a constraint cannot express it). */
static const RadConstraint cDflashConv[] = { C_EQ("taps", 2), C_EQ("group_size", 16),
                                             C_DIV("hidden_size", 128), C_IN("dtype", "bf16") };

/* Every key the walk reads is required and in the band, so all are bound; `top_k <= 256` gives each
 * candidate one lane. `anchor_stride` is deliberately unbound: it is optional, defaults to 1, and
 * the kernel serves any value >= 1, so a band that omits it must still resolve. */

/* The whole-vocabulary walk: one lane per 64-id tile's rank sum, so the rank is a whole number of
 * waves (>= 32) and at most the LDS plane of predecessor codes (512). `anchor_stride` is optional
 * and unbound, as dflash_select's. */
static const RadConstraint cDflashMarkov[] = { C_IN("dtype", "bf16"), C_GE("M", 1),
                                               C_GE("steps", 1), C_GE("rank", 32),
                                               C_DIV("rank", 32), C_LE("rank", 512),
                                               C_GE("n_vocab", 1) };
/* dflash_tree's frontier (nodes x top_k children) and its node table live in LDS. */
static const RadConstraint cDflashTree[] = { C_IN("dtype", "bf16"), C_GE("M", 1),
                                             C_GE("steps", 1), C_LE("steps", 63),
                                             C_GE("top_k", 1), C_LE("top_k", 32),
                                             C_GE("rank", 32), C_DIV("rank", 32),
                                             C_LE("rank", 512), C_GE("nodes", 1),
                                             C_LE("nodes", 63), C_GE("n_vocab", 1) };

static const RadConstraint cMinistralRope64[] = { C_EQ("head_dim", 64), C_IN("dtype", "bf16") };
static const RadConstraint cMinistralRope128[] = { C_EQ("head_dim", 128), C_IN("dtype", "bf16") };
static const RadConstraint cQkNormRope[] = {
    C_LE("head_dim", 1024), C_DIV("head_dim", 2),
};
/* qk_norm_rope on libr3d's per-head neox kernel: mode neox, head_dim a multiple of 32 up to 1024,
 * rotary_dim a multiple of 64 (rotary_dim / 2 a multiple of 32) up to 1024. Calls that omit mode
 * or rotary_dim, or carry gptj/blocks/axial, stay on libgeneric. Bounded to decode heights: the
 * per-head grid recomputes sin/cos per head, so it wins through M=64 (12.1 vs 13.5 us at
 * head_dim 256) and loses beyond it (19.6 vs 14.1 us at M=128); longer prefixes stay on libgeneric. */
static const RadConstraint cQkNormRopeNeox[] = {
    C_IN("mode", "neox"), C_GE("head_dim", 32), C_LE("head_dim", 1024),
    C_DIV("head_dim", 32), C_GE("rotary_dim", 64), C_LE("rotary_dim", 1024),
    C_DIV("rotary_dim", 64), C_GE("M", 1), C_LE("M", 64),
};
static const RadConstraint cAttnPrefixSelf[] = {
    C_EQ("head_dim", 128), C_LE("gqa", 8), C_EQ("block_size", 16), C_IN("q_dtype", "bf16"),
    C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDenseH128[] = {
    C_EQ("head_dim", 128), C_LE("gqa", 8), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnCrossH64[] = {
    C_EQ("head_dim", 64), C_LE("gqa", 8), C_IN("dtype", "bf16"),
};

static const RadConstraint cAttnVitH72[] = {
    C_EQ("head_dim", 72), C_EQ("gqa", 1), C_EQ("causal", 0), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH64[] = {
    C_EQ("head_dim", 64), C_EQ("gqa", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH80[] = {
    C_EQ("head_dim", 80), C_EQ("gqa", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH96[] = {
    C_EQ("head_dim", 96), C_EQ("gqa", 1), C_IN("dtype", "bf16"),
};
/* head_dim 160 without GQA: Cohere Transcribe 2's conformer, eight heads of 160 over a 1280-wide
 * encoder. The kernel is libhalo's (halo_attn_dense_bf16.hip), which compiles that width now. */
static const RadConstraint cAttnDenseH160[] = {
    C_EQ("head_dim", 160), C_EQ("gqa", 1), C_IN("dtype", "bf16"),
};
/* Sequences of 32 rows or fewer stay on libgeneric's small kernel. */
static const RadConstraint cAttnDenseH256G1[] = {
    C_EQ("head_dim", 256), C_EQ("gqa", 1), C_GE("max_seqlen", 33), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH256G2[] = {
    C_EQ("head_dim", 256), C_EQ("gqa", 2), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH256G4[] = {
    C_EQ("head_dim", 256), C_EQ("gqa", 4), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH256G8[] = {
    C_EQ("head_dim", 256), C_DIV("gqa", 8), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH512G2[] = {
    C_EQ("head_dim", 512), C_EQ("gqa", 2), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH512G4[] = {
    C_EQ("head_dim", 512), C_EQ("gqa", 4), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH512G8[] = {
    C_EQ("head_dim", 512), C_DIV("gqa", 8), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH384[] = {
    C_EQ("head_dim", 384), C_EQ("gqa", 1), C_EQ("causal", 0), C_IN("dtype", "bf16"),
};
/* The dense lattice's remaining (head_dim, gqa) pairs, halo_attn_dense_bf16.hip's and
 * halo_attn_gen.hip's wide kernel (the kernels are the same
 * units libr3d already compiles for the h80/h128/h384 rows). */
/* The dense lattice's remaining (head_dim, gqa) pairs, halo_attn_dense_bf16.hip's and
 * halo_attn_gen.hip's wide kernel's (wave 2's port of libhalo's table; the kernels are the same
 * units libr3d already compiles for the h80/h128/h384 rows). */
static const RadConstraint cAttnDenseH512[] = {
    C_EQ("head_dim", 512), C_EQ("gqa", 1), C_EQ("causal", 0), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH768[] = {
    C_EQ("head_dim", 768), C_EQ("gqa", 1), C_EQ("causal", 0), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH1152[] = {
    C_EQ("head_dim", 1152), C_EQ("gqa", 1), C_EQ("causal", 0), C_IN("dtype", "bf16"),
};
/* libhalo's video sparse attention (r3dh_vsa.hip): the tile geometry is fixed at 4 x 4 x 4. */
static const RadConstraint cVsa[] = {
    C_EQ("head_dim", 128), C_EQ("tile_t", 4), C_EQ("tile_h", 4), C_EQ("tile_w", 4),
    C_GE("patch", 1),
};
/* libr4d's ERNIE-5.5 HCA & VHA rows (r3dh_hca.hip), constraints as libr4d's table has them. */
static const RadConstraint cVhaPostmix[] = {
    C_GE("M", 1),       C_LE("M", 65535),     C_GE("heads", 1),      C_LE("heads", 64),
    C_GE("head_dim", 1), C_GE("rank", 1),     C_LE("rank", 64),      C_IN("dtype", "bf16")
};
static const RadConstraint cVhaPostmixSplit[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1), C_LE("heads", 64),
    C_GE("head_dim", 1), C_GE("rank", 1), C_LE("rank", 64), C_IN("dtype", "bf16") };
static const RadConstraint cHcaCompress[] = {
    C_GE("M", 1),       C_GE("n", 32),        C_LE("n", 1024),       C_GE("ratio", 1),
    C_GE("rotary_dim", 0), C_IN("dtype", "bf16")
};
static const RadConstraint cHcaAttn[] = {
    C_GE("M", 1),       C_LE("M", 65535),     C_EQ("latent_dim", 512), C_GE("heads", 1),
    C_LE("heads", 64),  C_GE("ratio", 0),     C_GE("window", 1),     C_GE("block_size", 1),
    C_LE("block_size", 256), C_IN("dtype", "bf16")
};
/* libr4d's wide-head dense rows at 640 and 1024 (r3dh_attn_wide.hip: libhalo's wide kernel at
 * those widths; the kernel and the entry checks are libhalo's). */
static const RadConstraint cAttnDenseH640[] = {
    C_EQ("head_dim", 640), C_EQ("gqa", 1), C_EQ("causal", 0), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH1024[] = {
    C_EQ("head_dim", 1024), C_EQ("gqa", 1), C_EQ("causal", 0), C_IN("dtype", "bf16"),
};
/* libhalo's Nemotron embedder attention (r3dh_nemotron.hip): eager whole-segment, non-causal. */
static const RadConstraint cNemotronAttn64[] = { C_IN("dtype", "bf16"), C_GE("M", 1),
                                                 C_LE("M", 2147483647), C_EQ("head_dim", 64),
                                                 C_EQ("causal", 0) };
static const RadConstraint cNemotronAttn128[] = { C_IN("dtype", "bf16"), C_GE("M", 1),
                                                  C_LE("M", 2147483647), C_EQ("head_dim", 128),
                                                  C_EQ("causal", 0) };
/* libhalo's SAM tower attention (r3dh_sam_attn.hip). */
static const RadConstraint cSamAttn[] = {
    C_EQ("head_dim", 64), C_IN("dtype", "bf16"),
};
/* libr4d's UMT5 attention (r3dh_attn_umt5.hip): the geometry is fixed (head_dim 64, <= 512 tokens). */
static const RadConstraint cAttnUmt5[] = { C_IN("dtype", "bf16") };
/* libr4d's Inkling 2 block-attention residuals (r3dh_attn_res_mix.hip). */
static const RadConstraint cAttnResMixMulti[] = {
    C_GE("n_state", 0), C_LE("n_state", 15), C_IN("dtype", "bf16"),
};
static const RadConstraint cConv2dBf16[] = { C_IN("dtype", "bf16") };

static int r3d_conv_geom(const RadParam* p, int n_p, const RadTensor* pl, int n,
                         long long* cout, long long* cin, long long* k) {
    *cout = r3d_pgeti_or(p, n_p, "cout", 0);
    *cin = r3d_pgeti_or(p, n_p, "cin", 0);
    *k = r3d_pgeti_or(p, n_p, "k", 0);
    if (n != 1 || !pl || *cout <= 0 || *cin <= 0 || *k <= 0) return RAD_E_SHAPE;
    if (pl[0].dtype != RAD_BF16 || pl[0].rank != 2 ||
        pl[0].shape[0] * pl[0].shape[1] != *cout * *cin * *k * *k)
        return RAD_E_SHAPE;
    return RAD_OK;
}

static int r3d_rad_layout_conv_tap(const RadParam* p, int n_p, int operand,
                                   const RadEncoding* enc, const int* sel, const RadTensor* pl,
                                   int n, RadLayout* out) {
    (void)sel;
    if (!out) return RAD_E_INVAL;
    if (operand != 1) return RAD_E_UNSUPPORTED;
    if (!enc || !rad_enc_is(enc, "plain")) return RAD_E_DTYPE;
    long long co, ci, k;
    const int rc = r3d_conv_geom(p, n_p, pl, n, &co, &ci, &k);
    if (rc != RAD_OK) return rc;
    std::memset(out, 0, sizeof(*out));
    out->tag = "r4d.conv.tap_major";
    out->dtype = RAD_BF16;
    out->rank = 2;
    out->shape[0] = co;
    out->shape[1] = k * k * ci;
    out->bytes = co * k * k * ci * 2;
    return RAD_OK;
}

static int r3d_rad_relayout_conv_tap(const RadParam* p, int n_p, int operand,
                                     const RadEncoding* enc, const int* sel,
                                     const RadTensor* pl, int n, void* dst,
                                     int64_t dst_bytes) {
    RadLayout L;
    const int rc = r3d_rad_layout_conv_tap(p, n_p, operand, enc, sel, pl, n, &L);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != L.bytes || !pl[0].data) return RAD_E_SHAPE;
    long long co, ci, k;
    r3d_conv_geom(p, n_p, pl, n, &co, &ci, &k);
    const uint16_t* s = (const uint16_t*)pl[0].data;
    uint16_t* d = (uint16_t*)dst;
    const long long kk = k * k;
    for (long long o = 0; o < co; ++o)
        for (long long c = 0; c < ci; ++c)
            for (long long t = 0; t < kk; ++t)
                d[(o * kk + t) * ci + c] = s[(o * ci + c) * kk + t];
    return RAD_OK;
}

static int r3d_rad_unrelayout_conv_tap(const RadParam* p, int n_p, int operand,
                                       const RadEncoding* enc, const int* sel,
                                       const void* src, int64_t src_bytes,
                                       const RadTensor* pl, int n) {
    RadLayout L;
    const int rc = r3d_rad_layout_conv_tap(p, n_p, operand, enc, sel, pl, n, &L);
    if (rc != RAD_OK) return rc;
    if (src_bytes != L.bytes || !pl[0].data) return RAD_E_SHAPE;
    long long co, ci, k;
    r3d_conv_geom(p, n_p, pl, n, &co, &ci, &k);
    const uint16_t* s = (const uint16_t*)src;
    uint16_t* d = (uint16_t*)pl[0].data;
    const long long kk = k * k;
    for (long long o = 0; o < co; ++o)
        for (long long c = 0; c < ci; ++c)
            for (long long t = 0; t < kk; ++t)
                d[(o * ci + c) * kk + t] = s[(o * kk + t) * ci + c];
    return RAD_OK;
}

static const RadConstraint cLoraShrink[] = {
    C_GE("R", 1), C_LE("R", 65536), C_GE("S", 1), C_LE("S", 1048576),
    C_IN("dtype", "bf16 f16 f32 fp8_e4m3 fp8_e5m2 i8"),
};
static const RadConstraint cLoraExpand[] = {
    C_GE("R", 1), C_LE("R", 65536), C_GE("S", 1), C_LE("S", 1048576),
    C_IN("dtype", "bf16 f16 f32"),
};
static const RadConstraint cLoraShrinkWmma[] = {
    C_GE("R", 1), C_LE("R", 65536), C_GE("S", 1), C_LE("S", 1048576), C_IN("dtype", "bf16"),
};
static const RadConstraint cLoraShrinkWmmaQ[] = {
    C_GE("R", 1), C_LE("R", 65536), C_GE("S", 1), C_LE("S", 1048576),
    C_IN("dtype", "fp8_e4m3 fp8_e5m2 i8"), C_GE("group", 32), C_DIV("group", 32),
};

#ifdef R3D_EXPERT_IQR
/* One below moe_gemm_iqr, which serves the same geometries: these rows decode each weight where
 * it is read (a wave a 16x16 tile, state() + mad() a byte in the K loop), and with the experts in
 * an expert_tiered host pool every one of those reads crosses the link. At a tie they won as the
 * rows declared first, making n_expert = 512 gate_up ~20-25x slower than moe_gemm_iqr. */
template<size_t Count>
static constexpr RadKernelInfo iqr_gate(const char* name, const RadConstraint (&constraints)[Count]) {
       return {name, "moe_gemm_q", "moe", "Routed IQR gate and up projections in sorted slot order",
              "even/odd expert tables; each half padded to the wider class; dropped rows zeroed",
              "token i8 and f32 group scales; trellis u4, MAD16 and row/column f32 scales; bf16 result",
              RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY - 1, constraints, Count, nullptr, 0, nullptr, nullptr, nullptr,
              r3dh_moe_iqr_launch, nullptr, r3dh_moe_iqr_layout, r3dh_moe_iqr_relayout,
              r3dh_moe_iqr_shape, r3dh_moe_iqr_unrelayout};
}
#endif

/* libhalo's bf16 gemm_nt rows (r3dh_gemm_bf16_nt_*.hip); the native rows stay. */
extern "C" int halo_rad_gemm_bf16_m16(const RadArgs*, RadStream);
extern "C" int r3dh_rad_gemm_w2a8(const RadArgs*, RadStream);
extern "C" int halo_rad_layout_w2a8(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
extern "C" int halo_rad_relayout_w2a8(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
extern "C" int halo_rad_gemm_bf16_m64(const RadArgs*, RadStream);
extern "C" int halo_rad_gemm_bf16_tiled(const RadArgs*, RadStream);
/* The bf16 GEMM over a bf16x12 weight (r3dh_gemm_bf16x12_nt_m64.hip) and its weight hooks
 * (r3dh_bf16x12_layout.cpp, the natural-k-order stored form). */
extern "C" int r3dh_rad_gemm_bf16x12_m16(const RadArgs*, RadStream);
extern "C" int r3dh_rad_gemm_bf16x12_m64(const RadArgs*, RadStream);
extern "C" int r3dh_rad_gemm_bf16x12_tiled(const RadArgs*, RadStream);
extern "C" int64_t r3dh_rad_gemm_bf16x12_tiled_scratch(const RadArgs*);
extern "C" int r3dh_rad_layout_bf16x12(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
extern "C" int r3dh_rad_relayout_bf16x12(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
extern "C" int r3dh_rad_unrelayout_bf16x12(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
static const RadConstraint cHaloGemmNt[] = {
    C_LE("M", 16), C_DIV("K", 256), C_IN("dtype", "bf16"),
};
/* No 64-row cap: grid.y covers any row count, so the band is the grid's reach. A cap would force a
 * caller with a taller projection (the gated delta net's a|b) to slice it. */
static const RadConstraint cHaloGemmNt64[] = {
    C_LE("M", 65536), C_DIV("K", 16), C_IN("dtype", "bf16"),
};
/* M > 64 is the prefill band, where the skinny row's per-wave fragment loads re-read the
 * activation once per N tile. N >= 128 because a 64- or 128-wide tile over a narrower N computes
 * mostly clamped rows; those shapes (the GDN a|b at 48, the shared-expert gate at 1) stay skinny. */
static const RadConstraint cHaloGemmNtTiled[] = {
    C_GE("M", 65), C_LE("M", 65536), C_GE("N", 128), C_DIV("K", 64), C_IN("dtype", "bf16"),
};
/* gemm_nt_multi: up to three bf16 gemm_nt at one M and K in one launch. libr4d's dispatcher over
 * libr3d's halo bf16 kernels: the tiled leg where its band starts (M > 64, N >= 128, K % 64), the
 * m64 leg below (it serves any M, as its row's band says). */
static const RadConstraint cGemmNtMulti[] = {
    C_GE("M", 1), C_DIV("K", 16), C_GE("N0", 1), C_IN("dtype", "bf16"),
};
extern "C" int r3d_rad_gemm_nt_multi(const RadArgs* a, RadStream s) {
    if (!a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const int64_t K = rad_args_geti_or(a, "K", 0), M = rad_args_geti_or(a, "M", 0);
    const char* dt = rad_args_gets(a, "dtype");
    if (K <= 0 || M <= 0 || !dt || std::strcmp(dt, "bf16")) return RAD_E_UNSUPPORTED;
    int64_t N[3] = { 0, 0, 0 };
    int n = 0;
    for (int i = 0; i < 3; ++i) {
        const char* key = i == 0 ? "N0" : i == 1 ? "N1" : "N2";
        N[i] = rad_args_geti_or(a, key, 0);
        if (N[i] <= 0) break;
        if (!rad_arg_in(a, 1 + i) || !rad_arg_in(a, 4 + i)) return RAD_E_INVAL;
        ++n;
    }
    if (n == 0) return RAD_E_SHAPE;
    const RadTensor* in[2] = { rad_arg_in(a, 0), rad_arg_in(a, 7) };
    for (int i = 0; i < n; ++i) {
        const char* key = i == 0 ? "src0" : i == 1 ? "src1" : "src2";
        const int src = (int)rad_args_geti_or(a, key, 0);
        if (src < 0 || src > 1 || !in[src]) return RAD_E_INVAL;
        const RadParam ps[] = { RAD_INT("M", M), RAD_INT("N", N[i]), RAD_INT("K", K),
                                RAD_STR("dtype", "bf16") };
        const RadTensor ts[] = { *in[src], *rad_arg_in(a, 1 + i), *rad_arg_in(a, 4 + i) };
        RadArgs sub = *a;
        sub.t = ts; sub.n_t = 3; sub.p = ps; sub.n_p = (int)(sizeof ps / sizeof ps[0]);
        const bool tiled = M > 64 && N[i] >= 128 && K % 64 == 0;
        const int rc = tiled ? halo_rad_gemm_bf16_tiled(&sub, s) : halo_rad_gemm_bf16_m64(&sub, s);
        if (rc < 0) return rc;
    }
    return RAD_OK;
}
/* The same GEMM over a bf16x12 weight (r3dh_gemm_bf16x12_nt_m64.hip): the skinny bands, K in whole
 * 32-blocks. The M <= 16 row is the m64 row under its own name, so decode has a tuning entry of
 * its own. */
static const RadConstraint cGemmNtBf16x12M16[] = {
    C_LE("M", 16), C_DIV("K", 32), C_IN("dtype", "bf16x12"),
};
static const RadConstraint cGemmNtBf16x12[] = {
    C_LE("M", 65536), C_DIV("K", 32), C_IN("dtype", "bf16x12"),
};
/* Its prefill row: gemm_nt_bf16_tiled_halo's band, over the weight unpacked into scratch. */
static const RadConstraint cGemmNtBf16x12Tiled[] = {
    C_GE("M", 65), C_LE("M", 65536), C_GE("N", 128), C_DIV("K", 64), C_IN("dtype", "bf16x12"),
};
/* libhalo's bf16 logits_gemm (r3dh_logits_gemm_bf16.hip): a workgroup a vocabulary column; the native row stays. */
extern "C" int r3dh_rad_logits_gemm(const RadArgs*, RadStream);
/* The f32-logits WMMA form of the same projection (../libhalo/halo_gemm_bf16_nt_m64.hip): the
 * 17..64 band on the wave-matrix, the lm_head read as the container stores it. */
extern "C" int halo_rad_logits_gemm_bf16_wmma(const RadArgs*, RadStream);
static const RadConstraint cHaloLogitsGemm[] = { C_GE("M", 1), C_GE("n_vocab", 1), C_DIV("n_embd", 8),
                                                 C_IN("dtype", "bf16") };
/* libhalo's bf16 logits_gemm column form (r3dh_logits_gemm_bf16.hip): a wave per four vocabulary
 * columns at n_embd 4096 exactly, byte-identical to the row above; it outranks that row on its
 * band the way the halo pair does. */
extern "C" int r3dh_rad_logits_gemm_cols(const RadArgs*, RadStream);
static const RadConstraint cLogitsGemmCols[] = { C_EQ("n_embd", 4096), C_IN("dtype", "bf16") };
/* r3d_logits_verify_bf16.hip: the head streamed once for up to 16 activation rows, activations in LDS. */
static const RadConstraint cLogitsVerify[] = { C_GE("M", 2), C_LE("M", 16), C_GE("n_vocab", 65536),
                                               C_DIV("n_embd", 8), C_IN("dtype", "bf16") };
/* libhalo's moe_scatter and moe_gather (../libhalo/halo_moe.hip); the native rows stay. */
extern "C" int halo_rad_moe_scatter(const RadArgs*, RadStream);
extern "C" int64_t halo_rad_moe_scatter_scratch(const RadArgs*);
extern "C" int halo_rad_moe_gather(const RadArgs*, RadStream);
extern "C" int64_t halo_rad_moe_gather_scratch(const RadArgs*);
/* libhalo's moe_scatter_inv and moe_gather_inv (../libhalo/halo_moe.hip): the sort that also
 * writes the inverse slot table, and the gather that reads it instead of rebuilding the table. */
extern "C" int halo_rad_moe_scatter_inv(const RadArgs*, RadStream);
extern "C" int halo_rad_moe_gather_inv(const RadArgs*, RadStream);
/* libhalo's activation quantiser (r3dh_quant_act_fp8.hip): the chained form of had_quant_act_i8g. The native row stays. */
extern "C" int halo_rad_had_quant_act_i8g(const RadArgs*, RadStream);
static const RadConstraint cHaloArGather2[] = {
    C_EQ("world_size", 2), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_P2P,
};

static const RadConstraint cHaloArGather4[] = {
    C_EQ("world_size", 4), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_P2P,
};

static const RadConstraint cHaloArGather8[] = {
    C_EQ("world_size", 8), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_P2P,
};

static const RadConstraint cHaloArExact[] = {
    C_EQ("world_size", 2), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 fp32"),
    C_P2P,
};

static const RadConstraint cHaloArGather3[] = {
    C_EQ("world_size", 3), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_P2P,
};

static const RadConstraint cHaloArExact3[] = {
    C_EQ("world_size", 3), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 fp32"),
    C_P2P,
};

static const RadConstraint cHaloArExact4[] = {
    C_EQ("world_size", 4), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 fp32"),
    C_P2P,
};

static const RadConstraint cHaloArExact8[] = {
    C_EQ("world_size", 8), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 fp32"),
    C_P2P,
};

static const RadConstraint cHaloArTsExact3[] = {
    C_EQ("world_size", 3), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 fp32"),
    C_GE("numel", R3DH_AR_WIDE_ONESHOT_MAX_ELEMS + 1), C_LE("numel", R3DH_AR_TWOSHOT_WIDE_MAX_ELEMS),
    C_P2P,
};

static const RadConstraint cHaloArTsExact4[] = {
    C_EQ("world_size", 4), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 fp32"),
    C_DIV("numel", 64), C_GE("numel", R3DH_AR_WIDE_ONESHOT_MAX_ELEMS + 1),
    C_LE("numel", R3DH_AR_TWOSHOT_WIDE_MAX_ELEMS),
    C_P2P,
};

static const RadConstraint cHaloArTsExact4Lane[] = {
    C_EQ("world_size", 4), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 fp32"),
    C_DIV("numel", 64), C_GE("numel", R3DH_AR_WIDE_ONESHOT_MAX_ELEMS + 1),
    C_LE("numel", R3DH_AR_TWOSHOT_WIDE_MAX_ELEMS),
    C_EQ("overlap", 1), C_P2P,
};

static const RadConstraint cHaloArTsExact8[] = {
    C_EQ("world_size", 8), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 fp32"),
    C_DIV("numel", 64), C_GE("numel", R3DH_AR_8RANK_ONESHOT_MAX_ELEMS + 1),
    C_LE("numel", R3DH_AR_TWOSHOT_WIDE_MAX_ELEMS),
    C_P2P,
};

static const RadConstraint cHaloArWht6[] = {
    C_EQ("world_size", 2), C_EQ("exact", 0), C_IN("dtype", "bf16 fp16"), C_DIV("numel", 64),
    C_P2P,
};

static const RadConstraint cHaloArExactLane[] = {
    C_EQ("world_size", 2), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 fp32"), C_EQ("overlap", 1),
    C_P2P,
};

static const RadConstraint cHaloArWht6Lane[] = {
    C_EQ("world_size", 2), C_EQ("exact", 0), C_IN("dtype", "bf16 fp16"), C_DIV("numel", 64),
    C_EQ("overlap", 1), C_P2P,
};

static const RadConstraint cHaloArTi8Ts3[] = {
    C_EQ("world_size", 3), C_EQ("exact", 0), C_IN("dtype", "bf16 fp16"), C_DIV("numel", 32),
    C_P2P,
};

static const RadConstraint cHaloArTi8Ts4[] = {
    C_EQ("world_size", 4), C_EQ("exact", 0), C_IN("dtype", "bf16 fp16"), C_DIV("numel", 128),
    C_P2P,
};

static const RadConstraint cHaloArTi8Ts4Lane[] = {
    C_EQ("world_size", 4), C_EQ("exact", 0), C_IN("dtype", "bf16 fp16"), C_DIV("numel", 128),
    C_EQ("overlap", 1), C_P2P,
};

static const RadConstraint cHcPlain[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
};

/* The control vector's projection (r3dh_hc_bf16.hip): a bf16 stream, one unit f32 direction for
 * every stream, an int32 switch per row. */
static const RadConstraint cHcProject[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("hc", 1), C_LE("hc", 8), C_IN("dtype", "bf16"),
};

static const RadConstraint cQsaScore[] = {
    C_DIV("n", 32), C_GE("n", 32), C_LE("n", 256), C_GE("heads", 1), C_LE("heads", 8),
    C_GE("blocks", 1), C_IN("dtype", "bf16"),
};

/* hc_read and mtp_enter: libhalo's constraints (r3dh_hc_fp8.h sets the E4M3 row geometry). */
static const RadConstraint cHcRead[] = {
    C_GE("M", 1), C_DIV("n", 128), C_LE("n", 7552), C_GE("hc", 2), C_LE("hc", 4),
    C_GE("lowrank", 1), C_LE("group", 128), C_LE("inject", 1), C_IN("dtype", "bf16"),
    C_IN("mix", "bf16"),
};
static const RadConstraint cHcReadE4m3[] = {
    C_GE("M", 1), C_DIV("n", 512), C_LE("n", 7552), C_GE("hc", 2), C_LE("hc", 4),
    C_DIV("lowrank", 64), C_LE("lowrank", 512), C_LE("group", 128), C_LE("inject", 1),
    C_IN("dtype", "bf16"), C_IN("mix", "e4m3"),
};
static const RadConstraint cMtpEnter[] = {
    C_GE("M", 1), C_GE("n", 128), C_LE("n", 5734), C_GE("hc", 2), C_LE("hc", 4),
    C_IN("dtype", "bf16"), C_IN("fc", "bf16"),
};
static const RadConstraint cMtpEnterE4m3[] = {
    C_GE("M", 1), C_DIV("n", 128), C_LE("n", 5734), C_GE("hc", 2), C_LE("hc", 4),
    C_IN("dtype", "bf16"), C_IN("fc", "e4m3"),
};
static const RadConstraint cHaloArRmsNormQuantFp8[] = {
    C_DIV("n", 8), C_EQ("group", R3D_FP8_BLOCK), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2),
    C_P2P,
};

static const RadConstraint cHaloArRmsNormHadQuantI8g[] = {
    C_DIV("n", R3D_FP8_BLOCK), C_EQ("group", R3D_FP8_BLOCK), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2),
    C_P2P,
};

static const RadConstraint cHaloArRmsNormHadQuantIq8r[] = {
    C_DIV("n", R3DH_I8_GROUP_WIDE), C_EQ("group", R3DH_I8_GROUP_WIDE), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2),
    C_P2P,
};

static const RadConstraint cHaloArHcWrite[] = {
    C_GE("M", 1), C_DIV("n", 8), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2),
    C_P2P,
};

static const RadConstraint cHaloArHcWrite4[] = {
    C_GE("M", 1), C_DIV("n", 8), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
    C_EQ("world_size", 4), C_EQ("wire", 0),
    C_P2P,
};

static const RadConstraint cHaloArGatherHcWrite[] = {
    C_GE("M", 1), C_DIV("n", 8), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_GE("top_k", 1), C_LE("top_k", 64),
    C_P2P,
};

static const RadConstraint cHaloArGatherHcWrite4[] = {
    C_GE("M", 1), C_DIV("n", 8), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
    C_EQ("world_size", 4), C_EQ("wire", 0), C_GE("top_k", 1), C_LE("top_k", 64),
    C_P2P,
};

static const RadConstraint cHaloArRmsNormQuantI8[] = {
    C_DIV("n", 16), C_LE("n", 30720), C_IN("dtype", "bf16"), C_EQ("world_size", 2), C_P2P,
};

static const RadConstraint cHaloArRmsNormQuantI8g[] = {
    C_DIV("n", 128), C_LE("n", 30720), C_IN("dtype", "bf16"), C_EQ("world_size", 2), C_P2P,
};

static const RadConstraint cHaloArRmsNormQuantI84[] = {
    C_DIV("n", 16), C_LE("n", 30720), C_IN("dtype", "bf16"), C_EQ("world_size", 4), C_P2P,
};

static const RadConstraint cHaloArLnHadQuantI8[] = {
    C_DIV("n", 16), C_DIV("n", 128), C_LE("n", 16256), C_LE("group", 512), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2),
    C_P2P,
};

/* Inkling 2's drafter-side fusions (r3d_inkling.hip, ported from libr4d): the controller's bands
 * and the two clip+norm+store fusions', as libr4d states them. */
static const RadConstraint cLoopCtl[] = {
    C_GE("M", 1), C_LE("M", 16), C_GE("n", 1), C_LE("n", 8192),
    C_GE("rank", 1), C_LE("rank", 256), C_IN("dtype", "bf16"),
};
static const RadConstraint cLoopCtlBlend[] = {
    C_GE("n", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cKvClipNormStoreBf16[] = {
    C_GE("block_size", 1), C_DIV("head_dim", 4), C_LE("head_dim", 256),
    C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cKvClipNormStoreI8[] = {
    C_GE("block_size", 1), C_DIV("head_dim", 4), C_LE("head_dim", 256),
    C_IN("kv_dtype", "i8"),
};
static const RadConstraint cQrL2Clip[] = {
    C_GE("nq", 1), C_GE("gq", 1), C_GE("nr", 1), C_GE("gr", 1), C_IN("dtype", "bf16"),
};
/* mla_attn's three forms and their E4M3-cache companions, as libr4d states them: the wave row
 * takes any head count, the matrix row a multiple of 8, the rows row 64 (GLM's prefill splits MLA
 * by rows, a rank holding every head of its rows). The fp8 rows rank above the bf16 rows (which
 * state no kv_dtype and would otherwise also match), in the bf16 rows' order among themselves. */
static const RadConstraint cMlaAttn[] = {
    C_GE("M", 1),      C_LE("M", 65535),  C_EQ("latent_dim", 512), C_GE("heads", 1),
    C_LE("heads", 64), C_GE("blocks", 1), C_EQ("block_size", 4),   C_IN("dtype", "bf16")
};
static const RadConstraint cMlaMatrix[] = { C_GE("M", 1),
                                            C_LE("M", 65535),
                                            C_EQ("latent_dim", 512),
                                            C_GE("heads", 8),
                                            C_LE("heads", 64),
                                            C_DIV("heads", 8),
                                            C_GE("blocks", 1),
                                            C_EQ("block_size", 4),
                                            C_IN("dtype", "bf16") };
static const RadConstraint cMlaRows[] = { C_GE("M", 1),         C_LE("M", 65535),
                                          C_EQ("latent_dim", 512), C_EQ("heads", 64),
                                          C_GE("blocks", 1),       C_EQ("block_size", 4),
                                          C_IN("dtype", "bf16") };
static const RadConstraint cMlaAttnFp8[] = {
    C_GE("M", 1),      C_LE("M", 65535),  C_EQ("latent_dim", 512), C_GE("heads", 1),
    C_LE("heads", 64), C_GE("blocks", 1), C_EQ("block_size", 4),   C_IN("dtype", "bf16"),
    C_IN("kv_dtype", "fp8_e4m3")
};
static const RadConstraint cMlaMatrixFp8[] = { C_GE("M", 1),
                                               C_LE("M", 65535),
                                               C_EQ("latent_dim", 512),
                                               C_GE("heads", 8),
                                               C_LE("heads", 64),
                                               C_DIV("heads", 8),
                                               C_GE("blocks", 1),
                                               C_EQ("block_size", 4),
                                               C_IN("dtype", "bf16"),
                                               C_IN("kv_dtype", "fp8_e4m3") };
static const RadConstraint cMlaRowsFp8[] = { C_GE("M", 1),         C_LE("M", 65535),
                                             C_EQ("latent_dim", 512), C_EQ("heads", 64),
                                             C_GE("blocks", 1),       C_EQ("block_size", 4),
                                             C_IN("dtype", "bf16"),   C_IN("kv_dtype", "fp8_e4m3") };
/* The decompressed chain's expand, gate and pack rows, as libr4d states them. */
static const RadConstraint cMlaExpandPaged[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1), C_LE("heads", 64),
    C_EQ("latent_dim", 512), C_EQ("rope_dim", 64), C_GE("block_size", 1), C_LE("block_size", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cMlaGateSlice[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1), C_LE("heads", 64),
    C_GE("in_dim", 128), C_LE("in_dim", 512), C_IN("dtype", "bf16"),
};
static const RadConstraint cMlaQPack[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1), C_LE("heads", 64), C_IN("dtype", "bf16"),
};
static const RadConstraint cMlaExpandRows[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1), C_LE("heads", 64),
    C_EQ("latent_dim", 512), C_EQ("rope_dim", 64), C_IN("dtype", "bf16"),
};
/* The Lightning Indexer's rows and the sparse MLA rows, as libr4d states them. */
static const RadConstraint cDsaIndexStore[] = { C_GE("M", 1), C_EQ("n", 128), C_GE("block_size", 1) };
static const RadConstraint cDsaTokenScoreLanes[] = {
    C_GE("M", 1),      C_LE("M", 65535),     C_EQ("n", 128),  C_GE("heads", 1), C_LE("heads", 15),
    C_GE("window", 0), C_GE("block_size", 1), C_GE("seqs", 1), C_IN("dtype", "fp8_e4m3") };
static const RadConstraint cDsaTokenScore[] = { C_GE("M", 1),
                                                C_LE("M", 65535),
                                                C_EQ("n", 128),
                                                /* r4d spells this C_IN("heads", "16 32 48 64");
                                                 * libr3d's row loop refuses a string list on a
                                                 * non-string parameter, and the set is exactly
                                                 * [16, 64]'s multiples of 16. The body refuses
                                                 * any other heads at launch, as r4d's does. */
                                                C_GE("heads", 16),
                                                C_LE("heads", 64),
                                                C_DIV("heads", 16),
                                                C_GE("window", 0),
                                                C_GE("block_size", 1),
                                                C_GE("seqs", 1),
                                                C_IN("dtype", "fp8_e4m3") };
static const RadConstraint cDsaTokenSelect[] = { C_GE("M", 1),
                                                 C_LE("M", 65535),
                                                 C_GE("topk", 1),
                                                 C_GE("window", 0),
                                                 C_GE("block_size", 1),
                                                 C_GE("seqs", 1) };
static const RadConstraint cMlaAttnSparseI8[] = { C_GE("M", 1),
                                                  C_LE("M", 65535),
                                                  C_EQ("latent_dim", 512),
                                                  C_GE("heads", 1),
                                                  C_LE("heads", 64),
                                                  /* r4d spells this C_IN("rope_dim", "0 64"); libr3d's row loop refuses a string
                                                 * list on a non-string parameter. The band
                                                 * widens to [0, 64]; the sparse body
                                                 * refuses any other rope_dim at launch
                                                 * (R != 0 && R != kMlaRD), as r4d's
                                                 * constraint did. */
                                                  C_GE("rope_dim", 0),
                                                  C_LE("rope_dim", 64),
                                                  C_GE("block_size", 1),
                                                  C_LE("block_size", 256),
                                                  C_IN("dtype", "bf16"),
                                                  C_IN("kv_dtype", "i8") };
static const RadConstraint cMlaAttnSparse[] = { C_GE("M", 1),
                                                C_LE("M", 65535),
                                                C_EQ("latent_dim", 512),
                                                C_GE("heads", 1),
                                                C_LE("heads", 64),
                                                /* r4d spells this C_IN("rope_dim", "0 64"); libr3d's row loop refuses a string
                                                 * list on a non-string parameter. The band
                                                 * widens to [0, 64]; the sparse body
                                                 * refuses any other rope_dim at launch
                                                 * (R != 0 && R != kMlaRD), as r4d's
                                                 * constraint did. */
                                                  C_GE("rope_dim", 0),
                                                  C_LE("rope_dim", 64),
                                                C_GE("block_size", 1),
                                                C_LE("block_size", 256),
                                                C_IN("dtype", "bf16") };
static const RadConstraint cDsaScore[] = {
    C_GE("M", 1),      C_LE("M", 65535), C_EQ("n", 128),           C_EQ("heads", 32),
    C_GE("blocks", 1), C_GE("seqs", 1),  C_IN("dtype", "fp8_e4m3")
};
/* The DSpark walk (libr4d's r4d_ds41_walk.inc): one step of the full-vocabulary Markov walk on a
 * rank's vocabulary shard. */
static const RadConstraint cDs41Walk[] = {
    C_GE("M", 1), C_GE("steps", 1), C_GE("step", 0), C_GE("rank", 32), C_LE("rank", 512), C_DIV("rank", 32),
    C_GE("n_vocab", 1), C_GE("N", 0), C_GE("vocab_off", 0), C_GE("world", 1), C_LE("world", 64),
    C_IN("dtype", "f32"),
};

/* DeepSeek-V4.1's elem ops (libr4d's r4d_ds41_elem.inc): what each launch in r3d_ds41_elem.hip
 * accepts; a condition between parameters (n % block, off + rot <= head_dim) is refused there and
 * by libref alike. */
static const RadConstraint cDs41TokenMap[] = { C_GE("M", 1), C_GE("n_vocab", 1) };
static const RadConstraint cDs41RopeRows[] = {
    C_GE("M", 1),       C_GE("n_head", 1),   C_GE("head_dim", 2), C_GE("rot", 2),
    C_DIV("rot", 2),    C_GE("off", 0),      C_GE("inverse", 0),  C_LE("inverse", 1),
    C_IN("mode", "gptj neox"), C_IN("dtype", "bf16"),
};
static const RadConstraint cDs41SoftmaxPool[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("ratio", 1), C_LE("ratio", 64), C_IN("dtype", "bf16"),
};
static const RadConstraint cDs41EntryStore[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("block_size", 1), C_IN("dtype", "bf16"),
};
/* ds41_vit_rope2d / ds41_pack3x3: DeepSeek-V4.1's tower geometry -- both rotary axes on one ladder,
 * and the aligner's 3x3 zero-padded pack. */
static const RadConstraint cDs41VitRope[] = {
    C_GE("M", 1), C_GE("head_dim", 4), C_GE("n_head", 1), C_IN("dtype", "bf16 f32"),
};
static const RadConstraint cDs41Pack[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("merge", 2), C_IN("dtype", "bf16 f32"),
};
/* ds41_span_rows: the learned rows a typed image span takes -- row 0 start, 2 newline, 3 end;
 * row 1 is the encoder's own rows and is not written. A copy, no arithmetic. */
static const RadConstraint cDs41SpanRows[] = {
    C_GE("n", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cDs41EmbedPlanes[] = {
    C_GE("M", 1), C_GE("n_embd", 1), C_GE("n_vocab", 1), C_GE("group", 1), C_IN("dtype", "bf16"),
};

/* The mHC family (libr4d's r4d_ds41_elem.inc): the projection with its gates and Sinkhorn mixing,
 * the collapse, and the two fused collapse+norm chains. */
static const RadConstraint cDs41MhcMix[] = {
    C_GE("M", 1),          C_GE("n", 1),           C_GE("hc", 2), C_LE("hc", 8),
    C_GE("iterations", 1), C_LE("iterations", 256), C_IN("dtype", "bf16"),
};
static const RadConstraint cDs41MhcCollapse[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
};
static const RadConstraint cDs41CollapseNorm[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
};
/* mhc_post_bf16's range (cMhcPlain). */
static const RadConstraint cDs41PostCollapseNorm[] = {
    C_GE("M", 1),  C_LE("M", 65535), C_GE("n", 1),          C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8),    C_IN("dtype", "bf16"),
};

/* DeepSeek-V4.1's sparse indexer (libr4d's r4d_ds41_sparse.inc): the launch checks of
 * r3d_ds41_sparse.hip. */
/* The 512-wide latent, at most 1024 window and 2048 selected keys a row (the scalar form keeps
 * every key in LDS; wider geometries fall to the next smaller head group or are refused). */
static const RadConstraint cDs41AttnSparseSink[] = {
    C_GE("M", 1),       C_GE("heads", 1), C_EQ("dim", 512), C_GE("window", 1), C_LE("window", 1024),
    C_GE("ratio", 0),   C_LE("ratio", 64), C_GE("topk", 0),  C_LE("topk", 2048),
    C_IN("dtype", "bf16"),
};
/* 128-wide index keys held in registers, a slot dim/ratio wide read 16 bytes at a time. */
static const RadConstraint cDs41IndexScore[] = {
    C_GE("M", 1),     C_GE("heads", 1), C_EQ("dim", 128),      C_GE("ratio", 1), C_LE("ratio", 16),
    C_GE("width", 1), C_LE("width", 1073741823), C_IN("dtype", "bf16"),
};
static const RadConstraint cDs41IndexCand[] = {
    C_GE("M", 1),          C_GE("width", 1), C_LE("width", 1073741823), C_GE("block", 1),
    C_GE("topk_blocks", 1), C_GE("ratio", 1),
};
static const RadConstraint cDs41IndexTopk[] = {
    C_GE("M", 1), C_GE("width", 1), C_LE("width", 1073741823), C_GE("topk", 1),
    C_LE("topk", 1073741823), C_GE("ratio", 1),
};

extern "C" {
int  halo_rad_ar_init(const RadParam*, int, int rank, int world, void** out);
void halo_rad_ar_fini(void*);
int  halo_rad_ar_host_init(const RadParam*, int, int rank, int world, void** out);
int  halo_rad_ar_ln_host_init(const RadParam*, int, int rank, int world, void** out);
int  halo_rad_ar_hc_wide_host_init(const RadParam*, int, int rank, int world, void** out);
int  halo_rad_ar_oneshot_2rank_exact(const RadArgs*, RadStream);
int  halo_rad_ar_gather_2rank       (const RadArgs*, RadStream);
int  halo_rad_ar_gather_4rank       (const RadArgs*, RadStream);
int  halo_rad_ar_gather_8rank       (const RadArgs*, RadStream);
int  halo_rad_ar_oneshot_2rank_wht6 (const RadArgs*, RadStream);
int  halo_rad_ar_oneshot_3rank_exact(const RadArgs*, RadStream);
int  halo_rad_ar_gather_3rank       (const RadArgs*, RadStream);
int  halo_rad_ar_oneshot_4rank_exact(const RadArgs*, RadStream);
int  halo_rad_ar_oneshot_8rank_exact(const RadArgs*, RadStream);
int  halo_rad_ar_twoshot_3rank_exact(const RadArgs*, RadStream);
int  halo_rad_ar_twoshot_4rank_exact(const RadArgs*, RadStream);
int  halo_rad_ar_twoshot_8rank_exact(const RadArgs*, RadStream);
int  halo_rad_ar_twoshot_3rank_ti8  (const RadArgs*, RadStream);
int  halo_rad_ar_twoshot_4rank_ti8  (const RadArgs*, RadStream);
int  halo_rad_ar_ln_init(const RadParam*, int, int rank, int world, void** out);
int  halo_rad_ar_ln_had_quant_i8(const RadArgs*, RadStream);
int  halo_rad_ar_rmsnorm_quant_fp8(const RadArgs*, RadStream);
int  halo_rad_ar_rmsnorm_had_quant_i8g(const RadArgs*, RadStream);
int  halo_rad_ar_hc_write(const RadArgs*, RadStream);
int  halo_rad_ar_hc_wide_init(const RadParam*, int, int rank, int world, void** out);
int  halo_rad_ar_hc_write_4rank(const RadArgs*, RadStream);
int  halo_rad_ar_gather_hc_write(const RadArgs*, RadStream);
int64_t halo_rad_ar_gather_hc_write_scratch(const RadArgs*);
int  halo_rad_ar_gather_hc_write_4rank(const RadArgs*, RadStream);
int halo_rad_ar_rmsnorm_quant_i8   (const RadArgs*, RadStream);
int halo_rad_ar_rmsnorm_quant_i8g(const RadArgs*, RadStream);
int halo_rad_ar_rmsnorm_quant_i8_4rank(const RadArgs*, RadStream);
}

extern "C" int r3d_fuse_ar_rmsnorm_quant_fp8(const RadParam*, int, uint64_t, int, RadFuseStep*);
extern "C" int r3d_fuse_ar_gather_hc_write(const RadParam*, int, uint64_t, int, RadFuseStep*);
/* Wave-2 batch 11: the gate_quant_fp8 row's `replaces` hook -- kernelcommon's shared
 * rad_gpu_fuse.h hook, instantiated for r3d by r3d_fuse.cpp (its RAD_FUSE_AR_ONLY gate went 1 -> 0
 * for this; the AR hooks sit outside that gate and stay). */
extern "C" int r3d_fuse_gate_quant_fp8(const RadParam*, int, uint64_t, int, RadFuseStep*);
/* The row's entry (libhalo/halo_fused_quant_fp8.hip's gate section). */
extern "C" int halo_rad_gate_quant_fp8(const RadArgs*, RadStream);

/* Compact row-definition macros (100% identical RadKernelInfo expansion). */
#define D_0 "any payload -- the bytes are moved, never summed, so the (u32 id, f32 logit) pairs the vocab-parallel sampler gathers survive intact"
#define D_1 "head_dim 256, 2 queries per kv head, paged block 16, q_len*gqa <= 64, window taken from the launch argument (0 = full attention)"
#define D_2 "bf16 / fp16 / fp32 payload, fp32 accumulate in ascending rank order, bit-identical across ranks"
#define D_3 "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials"
#define D_4 "all-reduce (sum), reduce-scatter + all-gather over P2P IPC scratch, per-block pipelined handshake"
#define D_5 "paged causal attention, query-tiled (prefill / chunked prefill)"
#define D_6 "all-reduce (sum), one-shot push over P2P IPC scratch, per-block handshake"
#define D_7 "bf16 query, bf16 kv cache, bf16 out, f16 partials"

static const RadKernelInfo kKernels[] = {
#ifdef R3D_DENSE_IQR
    r3d_i8_gemm::packed,
    r3d_i8_gemm::iqr_m64,
    r3d_i8_gemm::iqr_tiled,
    r3d_i8_gemm::iqr_gated_m16,
#endif

ROW_DEV_NOTUNE("attn_prefix_self_h128_bf16", "attn_prefix_self", "attn",
    "attention over a paged prefix and the pass's own rows, causal over the own rows or not",
    "head_dim 128, 1..8 query heads a KV head, a flat grid over the sequences' query blocks; the int8 Q.K form (k_i8 / k_scale) at 1 only; the fp8 P.V form (v_scale) at 1 without a prefix",
    "bf16 q/k/v/out and cache, bf16 operands, fp32 accumulate; or i8 Q.K codes, i32 accumulate; or E4M3 V codes and P, fp32 accumulate",
    R3D_PRIO_ONLY, cAttnPrefixSelf, halo_rad_attn_prefix_self),

ROW_DEV_NOTUNE("attn_dense_h128_bf16", "attn_dense", "attn",
    "Dense attention over cu_seqlens, causal or bidirectional",
    "head_dim 128, 1..8 query heads per KV head",
    "bf16 operands, f32 accumulation",
    R3D_PRIO_ONLY, cAttnDenseH128, halo_rad_attn_dense_h128),

ROW_DEV_NOTUNE("attn_cross_h128_bf16", "attn_cross", "attn",
    "dense varlen attention with the keys bounded apart from the queries (cross attention)",
    "head_dim 128, 1..8 query heads a KV head; attn_dense_h128's kernel",
    "bf16 operands, f32 accumulation",
    R3D_PRIO_ONLY, cAttnDenseH128, halo_rad_attn_cross),

ROW_DEV_NOTUNE("attn_cross_h64_bf16", "attn_cross", "attn",
    "dense varlen attention with the keys bounded apart from the queries (cross attention)",
    "head_dim 64, 1/2/4/8 query heads a KV head; attn_dense_h128's kernel at 64",
    "bf16 operands, f32 accumulation",
    R3D_PRIO_ONLY, cAttnCrossH64, halo_rad_attn_cross),

ROW_DEV_NOTUNE("attn_dense_h64_bf16", "attn_dense", "attn",
    "dense attention over cu_seqlens, causal or bidirectional (halo_attn_dense_bf16.hip)",
    "head_dim 64, multi-head (no GQA), q/k/v/o at their own token pitches",
    "bf16 operands, f32 accumulation",
    R3D_PRIO_ONLY, cAttnDenseH64, halo_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h80_bf16", "attn_dense", "attn",
    "dense attention over cu_seqlens, causal or bidirectional (halo_attn_dense_bf16.hip)",
    "head_dim 80, multi-head (no GQA), q/k/v/o at their own token pitches",
    "bf16 operands, f32 accumulation",
    R3D_PRIO_ONLY, cAttnDenseH80, halo_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h96_bf16", "attn_dense", "attn",
    "dense attention over cu_seqlens, causal or bidirectional (halo_attn_dense_bf16.hip)",
    "head_dim 96, multi-head (no GQA), q/k/v/o at their own token pitches",
    "bf16 operands, f32 accumulation",
    R3D_PRIO_ONLY, cAttnDenseH96, halo_rad_attn_dense),
ROW_DEV_NOTUNE("attn_dense_h160_bf16", "attn_dense", "attn",
    "dense attention over cu_seqlens, causal or bidirectional (halo_attn_dense_bf16.hip)",
    "head_dim 160, multi-head (no GQA), q/k/v/o at their own token pitches",
    "bf16 operands, f32 accumulation",
    R3D_PRIO_ONLY, cAttnDenseH160, halo_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h256_bf16", "attn_dense", "attn",
    "dense attention over cu_seqlens, causal or bidirectional (halo_attn_dense_bf16.hip)",
    "head_dim 256, multi-head (no GQA), q/k/v/o at their own token pitches",
    "bf16 operands, f32 accumulation",
    R3D_PRIO_ONLY, cAttnDenseH256G1, halo_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h256_gqa2_bf16", "attn_dense", "attn",
    "dense varlen attention over cu_seqlens: bidirectional with an optional two-sided window, or causal with an optional window behind",
    "head_dim 256, two query heads a KV head in one workgroup, the key range cut to the window",
    "bf16 query / key / value / out, f16 operands, fp32 accumulate",
    R3D_PRIO_ONLY, cAttnDenseH256G2, halo_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h256_gqa4_bf16", "attn_dense", "attn",
    "dense varlen attention over cu_seqlens: bidirectional with an optional two-sided window, or causal with an optional window behind",
    "head_dim 256, four query heads a KV head in one workgroup, the key range cut to the window",
    "bf16 query / key / value / out, f16 operands, fp32 accumulate",
    R3D_PRIO_ONLY, cAttnDenseH256G4, halo_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h256_gqa8_bf16", "attn_dense", "attn",
    "dense varlen attention over cu_seqlens: bidirectional with an optional two-sided window, or causal with an optional window behind",
    "head_dim 256, eight query heads a KV head in one workgroup (a multiple of eight as several), the key range cut to the window",
    "bf16 query / key / value / out, f16 operands, fp32 accumulate",
    R3D_PRIO_ONLY, cAttnDenseH256G8, halo_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h512_gqa2_bf16", "attn_dense", "attn",
    "dense varlen attention over cu_seqlens: bidirectional with an optional two-sided window, or causal with an optional window behind",
    "head_dim 512 split across two waves, two query heads a KV head in one workgroup",
    "bf16 query / key / value / out, f16 operands, fp32 accumulate",
    R3D_PRIO_ONLY, cAttnDenseH512G2, halo_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h512_gqa4_bf16", "attn_dense", "attn",
    "dense varlen attention over cu_seqlens: bidirectional with an optional two-sided window, or causal with an optional window behind",
    "head_dim 512 split across two waves, four query heads a KV head in one workgroup",
    "bf16 query / key / value / out, f16 operands, fp32 accumulate",
    R3D_PRIO_ONLY, cAttnDenseH512G4, halo_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h512_gqa8_bf16", "attn_dense", "attn",
    "dense varlen attention over cu_seqlens: bidirectional with an optional two-sided window, or causal with an optional window behind",
    "head_dim 512 split across two waves, eight query heads a KV head in one workgroup (a multiple of eight as several workgroups)",
    "bf16 query / key / value / out, f16 operands, fp32 accumulate",
    R3D_PRIO_ONLY, cAttnDenseH512G8, halo_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h384_bf16", "attn_dense", "attn",
    "one 384-wide head over every row of a segment: an image encoder's mid-block attention",
    "head_dim 384 split across eight waves, 16 queries a workgroup",
    "bf16 operands, f32 accumulation",
    R3D_PRIO_ONLY, cAttnDenseH384, halo_rad_attn_dense_wide),

ROW_DEV_NOTUNE("attn_dense_h512_bf16", "attn_dense", "attn",
    "one 512-wide head over every row of a segment: an image encoder's mid-block attention",
    "head_dim 512 split across eight waves, 16 queries a workgroup",
    "bf16 operands, f32 accumulation",
    R3D_PRIO_ONLY, cAttnDenseH512, halo_rad_attn_dense_wide),

ROW_DEV_NOTUNE("attn_dense_h768_bf16", "attn_dense", "attn",
    "one 768-wide head over every row of a segment: an image encoder's mid-block attention",
    "head_dim 768 split across eight waves, 16 queries a workgroup",
    "bf16 operands, f32 accumulation",
    R3D_PRIO_ONLY, cAttnDenseH768, halo_rad_attn_dense_wide),

ROW_DEV_NOTUNE("attn_dense_h1152_bf16", "attn_dense", "attn",
    "one 1152-wide head over every row of a segment: an image decoder's mid-block attention",
    "head_dim 1152 split across eight waves, 16 queries a workgroup",
    "bf16 operands, f32 accumulation",
    R3D_PRIO_ONLY, cAttnDenseH1152, halo_rad_attn_dense_wide),


/* ---- video sparse attention (r3dh_vsa.hip, libhalo's halo_vsa.hip) ---------------------------- */
ROW_DEV_NOTUNE("vsa_select_h128_bf16", "vsa_select", "attn",
    "video sparse attention's tile selection: f32 tile means of q, k (and v), f32 tile scores, the top k video tiles of each video query tile ascending, and the coarse softmax over the tiles times the v means",
    "head_dim 128, 4 x 4 x 4 tiles, at most 3072 tiles; the k and v means of a group of heads in scratch, eight (four above 1536 tiles) query tiles a workgroup",
    "bf16 q / k / v / coarse, i32 segs / geom / sel; f32 means, scores and softmax",
    R3D_PRIO_ONLY, cVsa, r3dh_rad_vsa_select, r3dh_rad_vsa_select_scratch),

ROW_DEV_NOTUNE("attn_vsa_h128_bf16", "attn_vsa", "attn",
    "block-sparse attention over the selected 64-row tiles, with the gated coarse term",
    "head_dim 128, 4 x 4 x 4 tiles, a workgroup two query tiles of one head walking the merge of their key tiles, each tile's rows computed from the geometry; the int8 Q.K form (k_i8 / k_scale)",
    "bf16 q / k / v / coarse / gate / out, i32 segs / geom / sel; bf16 operands, fp32 accumulate; or i8 Q.K codes, i32 accumulate; or E4M3 V codes and P, fp32 accumulate",
    R3D_PRIO_ONLY, cVsa, r3dh_rad_attn_vsa),

/* ---- ERNIE-5.5's HCA & VHA (r3dh_hca.hip, from libr4d; the gfx12 WMMA fast paths are not
 * ported -- the scalar kernels below cover every geometry the bands declare) -------------------- */
ROW_DEV_NOTUNE("vha_postmix_bf16", "vha_postmix", "attn",
    "low-rank value-head post-attention mix, mix matrix in LDS then head reduction per column tile",
    "M<=65535, heads<=64, rank<=64, bf16",
    "bf16 inputs/outputs, f32 mix build with bf16 round before f32 reduction",
    R3D_PRIO_ONLY, cVhaPostmix, r3dh_rad_vha_postmix, nullptr, nullptr, nullptr, r3d_shape_vha_postmix),
ROW_DEV_NOTUNE("vha_postmix_partial_bf16", "vha_postmix_partial", "attn",
    "one attention rank's heads' part of the value-head mix, x staged in LDS a column tile a block",
    "M<=65535, heads<=64, rank<=64, 16 columns of head_dim across 256 threads",
    "bf16 x/u, f32 part: the rank's own share, the world sums these before any rounding",
    R3D_PRIO_ONLY, cVhaPostmixSplit, r3dh_rad_vha_postmix_partial, nullptr, nullptr, nullptr, r3d_shape_vha_postmix_partial),
ROW_DEV_NOTUNE("vha_postmix_finish_bf16", "vha_postmix_finish", "attn",
    "folds the world's summed value-head mix part back into one rank's heads",
    "M<=65535, heads<=64, rank<=64, part [M, rank, head_dim] f32",
    "bf16 x/v/out, f32 part read as the world's sum; out may not alias x",
    R3D_PRIO_ONLY, cVhaPostmixSplit, r3dh_rad_vha_postmix_finish, nullptr, nullptr, nullptr, r3d_shape_vha_postmix_finish),
ROW_DEV_NOTUNE("hca_compress_bf16", "hca_compress", "attn",
    "HCA KV block compressor: per-block channel softmax pooling, RMSNorm, and GPT-J YaRN RoPE",
    "n in [32, 1024], rot<=n even, bf16 kg/out, f32 ape, f32 or bf16 gain",
    "f32 softmax and variance, bf16 boundaries between pool, norm, and rotary",
    R3D_PRIO_ONLY, cHcaCompress, r3dh_rad_hca_compress, nullptr, nullptr, nullptr, r3d_shape_hca_compress),
ROW_DEV_NOTUNE("hca_attn_bf16", "hca_attn", "attn",
    "HCA causal latent MQA over compressed block pages union raw window, wave a (row, head), split",
    "latent_dim=512, heads<=64, block_size<=256, bf16; ratio 0 (window only) and the anchor block form",
    "bf16 Q/cache/out, f32 or bf16 sinks, f32 online softmax and split merge",
    R3D_PRIO_ONLY, cHcaAttn, r3dh_rad_hca_attn, r3dh_rad_hca_attn_scratch, nullptr, nullptr, r3d_shape_hca_attn),

/* libr4d's two wide widths, on libhalo's wide kernel instantiated at them (r3dh_attn_wide.hip). */
ROW_DEV_NOTUNE("attn_dense_h640_bf16", "attn_dense", "attn",
    "one 640-wide head over every pixel in each video frame",
    "head_dim 640 split across eight waves, 16 queries a workgroup",
    "dense varlen attention over cu_seqlens, bidirectional (no window, blocks or cu_div)",
    R3D_PRIO_ONLY, cAttnDenseH640, r3dh_rad_attn_dense_wide),
ROW_DEV_NOTUNE("attn_dense_h1024_bf16", "attn_dense", "attn",
    "one 1024-wide head over every pixel in each video frame",
    "head_dim 1024 split across eight waves, 16 queries a workgroup",
    "dense varlen attention over cu_seqlens, bidirectional (no window, blocks or cu_div)",
    R3D_PRIO_ONLY, cAttnDenseH1024, r3dh_rad_attn_dense_wide),

/* ---- the Nemotron embedder's eager attention (r3dh_nemotron.hip) ------------------------------ */
ROW_DEV_NOTUNE("embed_attn_h64_bf16", "embed_attn", "attn",
    "Three-pass BF16 eager whole-segment attention",
    "head_dim 64, pitched active rows",
    "bf16",
    R3D_PRIO_ONLY, cNemotronAttn64, r3dh_rad_embed_attn, r3dh_nemotron_scratch),
ROW_DEV_NOTUNE("embed_attn_h128_bf16", "embed_attn", "attn",
    "Three-pass BF16 eager whole-segment attention",
    "head_dim 128, pitched active rows",
    "bf16",
    R3D_PRIO_ONLY, cNemotronAttn128, r3dh_rad_embed_attn, r3dh_nemotron_scratch),

/* ---- the SAM tower's windowed attention (r3dh_sam_attn.hip) ------------------------------------ */
ROW_DEV_NOTUNE("sam_attn_bf16", "sam_attn", "attn",
    "Unlimited-OCR's SAM tower attention: windowed tiles with a decomposed relative-position term",
    "head_dim 64; any grid, window and segment count (a segment is one grid_h*grid_w); q/k/v/out at their own row pitch (column slices of one fused projection); rel_pos tables of any row count >= 1 (a table that is not 2*tile-1 rows is linear-resampled on read)",
    "bf16 query / key / value / out and rel_pos tables, i32 cu_seqlens, fp32 accumulate",
    R3D_PRIO_ONLY, cSamAttn, r3dh_rad_sam_attn),

/* ---- UMT5's signed relative-position attention (r3dh_attn_umt5.hip, from libr4d) --------------- */
ROW_DEV_NOTUNE("attn_umt5_bf16", "attn_umt5", "attn",
    "UMT5 signed relative-position attention",
    "head_dim 64, up to 512 tokens per sequence",
    "bf16 operands and learned bias, f32 softmax",
    R3D_PRIO_ONLY, cAttnUmt5, r3dh_rad_attn_umt5),

/* ---- Inkling 2's block-attention residuals (r3dh_attn_res_mix.hip, from libr4d) ---------------- */
ROW_DEV_NOTUNE("attn_res_mix3_bf16", "attn_res_mix3", "norm",
    "Inkling 2 three-query block attention residuals sharing states and cur reads, optional gains",
    "any M and n; n_state <= 15; register-cached fast path when n_state <= 4 and n <= 3072",
    "bf16 states, cur and y0..y2; f32 q0..q2; optional f32 or bf16 w0..w2",
    R3D_PRIO_ONLY, cAttnResMixMulti, r3dh_rad_attn_res_mix3, nullptr, nullptr, nullptr, r3d_shape_attn_res_mix3),

ROW_DEV_NOTUNE("attn_res_mix4_bf16", "attn_res_mix4", "norm",
    "Inkling 2 four-query block attention residuals sharing states and cur reads",
    "any M and n; n_state <= 15; register-cached fast path when n_state <= 4 and n <= 3072",
    "bf16 states, cur and y0..y3; f32 q0..q3",
    R3D_PRIO_ONLY, cAttnResMixMulti, r3dh_rad_attn_res_mix4, nullptr, nullptr, nullptr, r3d_shape_attn_res_mix4),
ROW_DEV_NOTUNE("conv2d_nhwc_bf16", "conv2d_nhwc", "conv",
    "2D convolution over NHWC activations (halo_conv2d_nhwc.hip): implicit GEMM over tap-major weights",
    "any NHWC shape, k=1/3, stride=1/2, same/valid pad, optional 2x nearest upsample",
    "bf16 input, weight and output, f32 accumulate",
    R3D_PRIO_ONLY, cConv2dBf16, halo_rad_conv2d_nhwc, nullptr, r3d_rad_layout_conv_tap,
    r3d_rad_relayout_conv_tap, nullptr, r3d_rad_unrelayout_conv_tap),

ROW_DEV_NOTUNE("lora_shrink_scalar", "lora_shrink", "gemm",
    "t = x A[slot]^T per row, base rows untouched: one block a row, one wave a column",
    "any M and K, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of a, a_scale and t honoured",
    "bf16 / f16 / f32 a, or fp8_e4m3 / fp8_e5m2 / i8 a with its f32 scale stream; bf16 lora_a; i32 slot; f32 t",
    R3D_PRIO_LORA_SCALAR, cLoraShrink, halo_rad_lora_shrink),
ROW_DEV_NOTUNE("lora_expand_scalar", "lora_expand", "gemm",
    "y += scale * (t B[slot]^T) per row, base rows neither read nor written: one thread an output, j in order",
    "any M and N, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of t and y honoured",
    "f32 t and scale; bf16 lora_b; i32 slot; bf16 / f16 / f32 y",
    R3D_PRIO_LORA_SCALAR, cLoraExpand, halo_rad_lora_expand),
ROW_DEV_NOTUNE("lora_shrink_wmma", "lora_shrink", "gemm",
    "t = x A[slot]^T per row, base rows untouched: WMMA bf16 over 16-row x 16-j tiles",
    "any M and K, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of a and t honoured",
    "bf16 a; bf16 lora_a; i32 slot; f32 t",
    R3D_PRIO_LORA_TILED, cLoraShrinkWmma, halo_rad_lora_shrink_wmma, halo_rad_lora_shrink_wmma_scratch),
ROW_DEV_NOTUNE("lora_shrink_wmma_q", "lora_shrink", "gemm",
    "lora_shrink_wmma over fp8 / i8 codes: each code is exact in bf16, and each 32-wide step's partial is scaled by its group's f32 scale",
    "any M and K, a scale group that is a multiple of 32 (or one group across K), 1 <= R <= 65536, 1 <= S <= 2^20",
    "fp8_e4m3 / fp8_e5m2 / i8 a with its f32 scale stream; bf16 lora_a; i32 slot; f32 t",
    R3D_PRIO_LORA_TILED, cLoraShrinkWmmaQ, halo_rad_lora_shrink_wmma, halo_rad_lora_shrink_wmma_scratch),
ROW_DEV_NOTUNE("lora_expand_tiled", "lora_expand", "gemm",
    "y += scale * (t B[slot]^T) per row, base rows neither read nor written: 32-row x 128-column tiles",
    "any M and N, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of t and y honoured",
    "f32 t and scale; bf16 lora_b; i32 slot; bf16 / f16 / f32 y",
    R3D_PRIO_LORA_TILED, cLoraExpand, halo_rad_lora_expand_tiled),
ROW_DEV_NOTUNE("lora_expand_mm_wmma", "lora_expand_mm", "gemm",
    "y += scale * (bf16(t) B[slot]^T) per row, base rows neither read nor written: WMMA bf16 over 64-row x 64-column tiles",
    "any M and N, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of t and y honoured",
    "f32 t and scale; bf16 lora_b; i32 slot; bf16 / f16 / f32 y",
    R3D_PRIO_LORA_TILED, cLoraExpand, halo_rad_lora_expand_mm),

ROW_DEV_NOTUNE("attn_vit_h72_bf16", "attn_dense", "attn",
    "dense non-causal vision-encoder attention, varlen over images / windows",
    "head_dim 72 native (no padding to 128), multi-head (no GQA), q/k/v/o dense or at their own row pitch (multiples of 8 elements), one cu_seqlens segment per image; window, block and cu_div refused; a 128-row query block below max_seqlen 768, a taller one above",
    "bf16 query / key / value / out, f16 operands, fp32 accumulate",
    R3D_PRIO_ONLY, cAttnVitH72, halo_rad_attn_vit, nullptr, nullptr, nullptr, r3d_shape_attn_vit),
/* ------------------------------------------------------------------ r3d_model_bf16.hip
 *
 * One workgroup a row. The `shape` column states the geometry the grid is built for; the
 * `computes` column states the arithmetic, in the order the kernel performs it.
 */

/* rmsnorm under its row-form name (libr4d's rmsnorm_rows): the same launch, so a per-head q/k
 * norm declared for the rows form has a device row on this part too. */

/* The casts, one row per pair the engine issues. i64 to f32 is a position table read by a rotary;
 * the integer pairs move token ids between planes and must not pass through f32, which loses the
 * low bits above 2^24. */



/* rope under its row-form name (libr4d's rope_rows): the same launch. */



/* rope over several position components: mrope (contiguous sections) and imrope (Qwen3-VL's interleaved sections). */

/* rope at mode axial: the vision tower's 2-D rotary over [C, M] component-major positions. */

#ifdef R3D_DENSE_IQR


ROW_DEV_NOTUNE("logits_gemm_vocab_iqr", "logits_gemm_vocab", "vocab",
    "the vocabulary-weighted IQR head in one launch over every class: each block decodes its class's computed-trellis codes into int8 fragments through LDS and runs two int8 WMMA passes against the rotated activation's sixteen bits (hi and lo planes); up to 32 tokens into a staging plane gathered through vrow, above that at each row's id",
    "any M (64 tokens a pass); n_embd a multiple of 256; each class a multiple of 256 rows",
    "bf16 x, rotated by fwht128 and quantised to 16 bits a (token, 128) in the call's scratch; classes of tcq_code=mad codes (2 to 7 bits, runs of 256 rows) under one f32 scale a row; F32 logits out, int32 block sums folded in fp32",
    R3D_PRIO_GEMM_FP8, cLogitsVocabIqr, r3dh_rad_logits_gemm_vocab, r3dh_rad_logits_gemm_vocab_scratch, r3dh_rad_layout_iqr_vocab, r3dh_rad_relayout_iqr_vocab, nullptr, r3dh_rad_unrelayout_iqr_vocab),
#endif



/* ------------------------------------------------------------------ r3d_quant_fp8.hip
 *
 * Plain row-major code planes with one f32 scale per (row, group). A dot2 GEMM reads codes in
 * stored order, so they carry no fragment permutation, and a container converted on this card is
 * readable by libref and by `rad-convert` on any card. Only `quant_act_i8` keeps libref's
 * permutation, because its order is part of the op (see the row).
 */
ROW_DEV_NOTUNE("quant_act_fp8_bf16", "quant_act_fp8", "quant",
    "symmetric per-(row, group) E4M3: scale = amax * (1/448), the codes the value times 1/scale",
    "group 128; n a multiple of 4; a wave covers four columns a lane, so a group is a quarter-wipe",
    "bf16 in, fp8_e4m3 codes, f32 scales",
    R3D_PRIO_ONLY, cQuantFp8, r3d_rad_quant_act_fp8, nullptr, nullptr, nullptr, r3d_shape_quant_act_fp8),

ROW_DEV_NOTUNE("quant_act_fp8_g32", "quant_act_fp8", "quant",
    "per-(row, 32-column) symmetric E4M3 quantisation (mxfp8) of a bf16 activation",
    "n a multiple of 32, group 32; the same kernel as quant_act_fp8_bf16 at its group, its scale the power-of-two ceil with ue8m0 (libref's ue8m0_ceil)",
    "bf16 in, E4M3 out in PLAIN ROW-MAJOR order with an f32 scale per (row, 32 columns)",
    R3D_PRIO_ONLY, cQuantActFp8G32, r3d_rad_quant_act_fp8, nullptr, nullptr, nullptr, r3d_shape_quant_act_fp8),

ROW_DEV_NOTUNE("scale_rows_bf16", "scale_rows", "elem",
    "one scalar a row, optionally through a sigmoid, broadcast across the row",
    "any M and n; the scalar stream is [M] or [M, 1]",
    "bf16 in and out, fp32 arithmetic",
    R3D_PRIO_ONLY, cScaleRows, r3dh_rad_scale_rows, nullptr, nullptr, nullptr, r3d_shape_scale_rows),

ROW_DEV_NOTUNE("dsa_quant_pow2_e4m3", "dsa_quant", "attn",
    "rows to E4M3 at one power-of-two f32 scale a row, no transform: a wave a row (the software E4M3 encoder: gfx11 has no v_cvt_pk_fp8_f32)",
    "n 1..4096; x [R, n] or [rows, k n] read as k rows",
    "bf16 x, fp8_e4m3 codes, f32 scale; libref's bytes",
    R3D_PRIO_ONLY, cDsaQuantPow2, r3d_rad_dsa_quant_pow2, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("gdp_update_k128_bf16", "gdp_update", "gdn",
    "gated DeltaProduct a token at a time: decay once, householder delta steps, one read; one wave a 32-row state slice in registers (libr4d's kernel, plain VALU)",
    "head_k 128, head_v a multiple of 32 up to 128, householder 1..4, prefill and verify (one state a candidate, or the anchor form)",
    "bf16 q/k/v/a/b and out, f32 A_log/dt_bias, f32 state, f32 arithmetic",
    R3D_PRIO_ONLY, cGdpUpdate, r3d_rad_gdp_update, r3d_rad_gdp_update_scratch, nullptr, nullptr, nullptr),
ROW_DEV_NOTUNE("gdp_gate_norm_had_quant_i8g", "gdp_gate_norm_had_quant_i8g", "quant",
    "the GDP output tail: silu(z) * o, an RMS norm a 64-wide head, the per-channel gain, one bf16 round, FWHT128 and int8 per 128 columns; a wave a (row, two heads)",
    "n a multiple of 128, head_dim 64, group 128",
    "bf16 z and o, f32 or bf16 gain, int8 codes, f32 scale per (row, 128 columns), optional unrotated bf16 out",
    R3D_PRIO_ONLY, cGdpGateNormHadQuantI8g, r3d_rad_gdp_gate_norm_had_quant_i8g, nullptr, nullptr, nullptr, r3d_shape_gdp_gate_norm_had_quant_i8g),
ROW_DEV_NOTUNE("gdp_chunk_k128_c64_bf16", "gdp_chunk", "gdn",
    "gated DeltaProduct prefill in the chunked WY form: a parallel preamble (Gram on WMMA, (I + A)^-1 and the block's weights in f32, into scratch), then the sequential scan on WMMA; without scratch, one fused kernel (libr4d's kernels in the gfx11 result layout)",
    "head_k 128, head_v a multiple of 32 up to 128, householder 2..4, blocks of 64 steps (any `chunk` is served), varlen",
    "bf16 q/k/v/a/b and out, f32 A_log/dt_bias, f32 state; the state's WMMA products as bf16 hi + lo pairs, the split form's weights too",
    R3D_PRIO_ONLY, cGdpChunk, r3d_rad_gdp_chunk, r3d_rad_gdp_chunk_scratch, nullptr, nullptr, nullptr),
ROW_DEV_NOTUNE("mqa_attn_sparse_h256_bf16", "mqa_attn_sparse", "attn",
    "sparse MQA over per-row token slots, distinct K and V, no positions: 16 heads a workgroup on gfx11 WMMA over 16-key LDS tiles (libr4d's kernel in the gfx11 fragment layout); split over the slot list at <= 64 rows",
    "head_dim=256, one K/V head [K | V] (kv_store at n_head_kv 1), heads 1..64, block_size>=1",
    "bf16 q, cache & out, i32 slots & length; f32 online softmax, p rounded to bf16 before PV",
    R3D_PRIO_ONLY, cMqaSparseBf16, r3d_rad_mqa_attn_sparse_h256, r3d_rad_mqa_attn_sparse_h256_scratch, nullptr, nullptr, nullptr),
ROW_DEV_NOTUNE("mqa_attn_sparse_h256_fp8ds", "mqa_attn_sparse", "attn",
    "the same over kv_store_fp8ds's 528-byte rows, the codes decoded in software into the bf16 tile as staged",
    "head_dim=256, kv_dtype=fp8_ds [K e4m3 | V e4m3 | 4 f32 scales], heads 1..64, block_size>=1",
    "bf16 q & out, u8 cache, i32 slots & length; f32 online softmax, p rounded to bf16 before PV",
    R3D_PRIO_ONLY, cMqaSparseFp8ds, r3d_rad_mqa_attn_sparse_h256, r3d_rad_mqa_attn_sparse_h256_scratch, nullptr, nullptr, nullptr),
ROW_DEV_NOTUNE("kv_store_streamed_fp8ds", "kv_store_streamed", "attn",
    "the host mirror and ring of the reference's per-128-group FP8 row, one workgroup a token",
    "block_size=1; cache exactly [slots, 1, 1, 2*head_dim + 8*head_dim/128], mirror [blocks, the same row pitch]; head_dim a multiple of 128; rope_dim=0; a negative or out-of-range slot stores nothing",
    "bf16, f16 or f32 k and v, u8 mirror and ring (kv_store_fp8ds bytes), i32 slot mapping and residency map",
    R3D_PRIO_ONLY, cKvStoreStreamedFp8ds, r3d_rad_kv_store_streamed_fp8ds, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("kv_store_fp8ds", "kv_store_fp8ds", "attn",
    "one K/V head into the FP8 row at a power-of-two scale per 128-wide group: a workgroup a token, a wave a group",
    "head_dim a multiple of 128 up to 4096; cache [pages, 1, block_size, >= 2 head_dim + 8 head_dim / 128]; a negative or out-of-range slot stores nothing",
    "bf16/f16/f32 k & v, i32/i64 slot mapping, u8 cache; libref's bytes",
    R3D_PRIO_ONLY, cKvStoreFp8ds, r3d_rad_kv_store_fp8ds, nullptr, nullptr, nullptr, nullptr),


/* libhalo's gate_quant_fp8 (rule 1; libhalo/halo_fused_quant_fp8.hip's gate section). Prose and
 * band verbatim from halo_rows.cpp:4334: the constraint is libhalo's
 * cQuantActFp8, whose content r3d's cQuantFp8 already is (dtype bf16, group R3D_FP8_BLOCK, n a
 * multiple of 4), so that array is reused; priority libhalo's HALO_PRIO_ONLY is r3d's
 * R3D_PRIO_ONLY. The row carries the shape hook (r3d_shape_gate_quant_fp8, the shared
 * kernelcommon description hand-written in r3d_shapes.cpp) and the `replaces` fuse hook
 * (r3d_fuse_gate_quant_fp8, kernelcommon's rad_gpu_fuse.h) as libhalo's does. No layout hooks
 * (the row has none) -> the entry reads the operands flat. The entry and fuse declarations live
 * beside the AR fuse externs above. */
ROW_DEV_NOTUNE("gate_quant_fp8", "gate_quant_fp8", "quant",
    "an elementwise gated product and the fp8 activation quantiser in one pass, with the gate in its own operand: a gated attention's gate is a column slice of the [q|gate] projection and cannot be packed beside the attention output it scales",
    "n a multiple of 4; gate and x are both [M][n] and may have different pitches; no reduction across the row, so no barrier; group 128; strides in elements",
    "bf16 in, E4M3 out with an f32 scale per (row, 128 columns) and an optional bf16 out; the codes are taken over the BF16-ROUNDED product",
    R3D_PRIO_ONLY, cQuantFp8, halo_rad_gate_quant_fp8, nullptr, nullptr, nullptr, r3d_shape_gate_quant_fp8, nullptr, r3d_fuse_gate_quant_fp8),
ROW_DEV_NOTUNE("quant_act_i8g_bf16", "quant_act_i8g", "quant",
    "symmetric per-(row, group) int8: scale = amax / 127, 1 for an all-zero group, ties to even",
    "group 128; n a multiple of 4; a wave covers four columns a lane, so a lane's codes are one dword and a wave's are 128 contiguous bytes",
    "bf16 in, i8 codes row-major, f32 scales",
    R3D_PRIO_ONLY, cQuantI8g, r3d_rad_quant_act_i8g, nullptr, nullptr, nullptr, r3d_shape_quant_act_i8g),


/* qk_norm_rope_gate{,_kv_store_{bf16,i8}} live in libgeneric/gen_qk_norm_rope_gate.hip. */

/* qk_norm_rope (r3d_qk_norm_rope.hip): libgeneric's neox body on a per-head grid, one block a
 * (token, head) instead of one block walking the token's heads. Same reductions, same order, so
 * the bytes are libgeneric's. */
ROW_DEV_NOTUNE("qk_norm_rope_bf16", "qk_norm_rope", "attn",
    "per-head RMS norm of q and k (and optionally v, unit gain) with NeoX rotary, in place",
    "head_dim a multiple of 32 up to 1024; rotary_dim a multiple of 64 up to head_dim; M at most 64 (decode heights; longer prefixes stay on libgeneric); one block a (token, head)",
    "bf16 qkv, bf16 or f32 gains, i32 or f32 positions, f32 arithmetic, the norm rounded before the rotation",
    R3D_PRIO_ONLY, cQkNormRopeNeox, r3d_rad_qk_norm_rope),


/* Reads its weight's stored bytes, whatever form the weight's GEMM gave them (RAD_LAYOUT_ANY). */
ROW_DEV("prefetch", "prefetch", "misc",
    "read a weight's leading bytes, 16 a lane over 64 workgroups, so the next kernel streaming the weight finds them in the 64 MB on-die cache; meant for a second lane beside a collective",
    "any weight, any stored form; `bytes` clamped to what the tensor states",
    "any",
    R3D_PRIO_ONLY, cPrefetch, ROW(tPrefetch), nullptr, nullptr, nullptr, r3d_rad_prefetch, nullptr, r3d_rad_layout_any, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("had_quant_act_fp8_bf16", "had_quant_act_fp8", "quant",
    "a 128-wide block Hadamard, then per-group E4M3: the rotation shrinks the group maximum",
    "n == group == 128 (single-group form, the FWHT runs once per wave so its DPP stages stay out of a loop); the codes row-major, per-group f32 scale",
    "bf16 in, E4M3 codes, f32 scale per group",
    R3D_PRIO_ONLY, cHadQuantFp8, r3d_rad_had_quant_act_fp8, nullptr, nullptr, nullptr, r3d_shape_had_quant_act_fp8),

ROW_DEV_NOTUNE("gated_had_quant_fp8_bf16", "gated_had_quant_fp8", "quant",
    "a gated product (silu or sigmoid), a 128-wide block Hadamard, then per-group E4M3",
    "n == group == 128 (single-group form, the FWHT runs once per wave so its DPP stages stay out of a loop); the gated product in fp32, the codes row-major, per-group f32 scale",
    "bf16 gate_up [M,2n], E4M3 codes, f32 scale per group, optional bf16 product",
    R3D_PRIO_ONLY, cHadQuantFp8, r3d_rad_gated_had_quant_fp8, nullptr, nullptr, nullptr, r3d_shape_gated_had_quant_fp8),

ROW_DEV_NOTUNE("quant_cols_fp8_bf16", "quant_cols_fp8", "quant",
    "E4M3 codes with one scale per column over every row: an attention's V for its fp8 P.V",
    "two passes over the rows split into 32 chunks: the column amax partials, then the scales and codes; a thread owns eight columns; the software e4m3 codec (RDNA3 has no fp8 builtin)",
    "bf16 in, E4M3 codes, f32 scale per column; kColChunks * n floats of scratch",
    R3D_PRIO_ONLY, cQuantCols, r3d_rad_quant_cols_fp8, r3d_quant_cols_fp8_scratch, nullptr, nullptr, r3d_shape_quant_cols_fp8),

ROW_DEV_NOTUNE("had_quant_act_i8g_bf16", "had_quant_act_i8g", "quant",
    "a 128-wide block Hadamard, then per-group int8: the rotated form for the int8 trunk GEMMs",
    "group 128, n a multiple of it: a workgroup is one wave and one (row, group), so the FWHT runs once per wave and its DPP stages stay out of a loop; the codes row-major for the i8a8 GEMMs, the scale libref's amax / 127 (1 for an all-zero group)",
    "bf16 in, int8 codes (row-major), f32 scale per group",
    R3D_PRIO_ONLY, cHadQuantI8g, r3d_rad_had_quant_act_i8g, nullptr, nullptr, nullptr, r3d_shape_had_quant_act_i8g),

ROW_DEV_NOTUNE("had_quant_act_i8g_halo", "had_quant_act_i8g", "quant",
    "had_quant_act_i8g on libhalo's kernel (r3dh_quant_act_fp8.hip), which has a chained form for decode",
    "group 128, n a multiple of it; a wave a (row, 128-column group), the FWHT in straight-line code; the codes row-major for the i8a8 GEMMs, the scale amax / 127 (1 for an all-zero group), the native row's bytes",
    "bf16 in, int8 codes (row-major), f32 scale per group",
    R3D_PRIO_ONLY + 10, cHadQuantI8g, halo_rad_had_quant_act_i8g, nullptr, nullptr, nullptr, r3d_shape_had_quant_act_i8g),

ROW_DEV_NOTUNE("had_quant_act_iq8r", "had_quant_act_i8g", "quant",
    "had_quant_act_i8g at IQ8R's group: each 128-wide half of a 256-column group rotated on its own, one int8 scale for the pair",
    "group 256, n a multiple of it: one wave a (row, group) runs both halves' FWHTs in straight-line code (DPP stays out of a loop); the scale is amax / 127 over the pair (1 for an all-zero group), libref's had_quant_act_q8 at rot_cap 128",
    "bf16 in, int8 codes (row-major), f32 scale per 256 columns",
    R3D_PRIO_ONLY, cHadQuantI8gWide, r3d_rad_had_quant_act_i8g, nullptr, nullptr, nullptr, r3d_shape_had_quant_act_i8g),

ROW_DEV_NOTUNE("gated_had_quant_i8g_bf16", "gated_had_quant_i8g", "quant",
    "a gated product (silu or sigmoid), a 128-wide block Hadamard, then per-group int8",
    "n == group == 128 (single-group form, the FWHT runs once per wave so its DPP stages stay out of a loop); the gated product rounded to bf16 once and handed back unrotated, the codes row-major for the i8a8 dot2 GEMM, the scale amax / 127 as had_quant_act_i8g's",
    "bf16 gate_up [M,2n], int8 codes (row-major), f32 scale per group, optional bf16 product",
    R3D_PRIO_ONLY, cHadQuantFp8, r3d_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr, r3d_shape_gated_had_quant_i8g),

ROW_DEV_NOTUNE("gated_had_quant_i8g_g128_bf16", "gated_had_quant_i8g", "quant",
    "the gated product, a 128-wide Hadamard, then int8 per 128 columns, for any n a multiple of 128 from 256 (libhalo's kernel)",
    "group 128, n % 128 == 0 and n >= 256 (n == 128 is the other row); one wave a (row, 128-column group), the FWHT in straight-line code (DPP stays out of a loop); the product rounded to bf16 once and handed back unrotated in out_bf16; byte-identical to silu_mul + had_quant_act_i8g",
    "bf16 gate_up [M,2n], int8 codes (row-major), f32 scale per 128 columns, optional bf16 product",
    R3D_PRIO_ONLY, cGatedHadQuantI8gMg, r3dh_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr, r3d_shape_gated_had_quant_i8g),

ROW_DEV_NOTUNE("gated_had_quant_iq8r", "gated_had_quant_i8g", "quant",
    "gated_had_quant_i8g at IQ8R's group: one int8 scale per 256 columns, each 128-wide half rotated on its own",
    "n a multiple of 256 and group 256; the gate and up halves of a packed [M, 2n] plane, the product rounded to bf16 once and handed back UNROTATED in out_bf16; one wave a (row, group), scale amax / 127 over the pair (1 for an all-zero group), libref's gated_quant_fp8 + had_quant_act_i8g",
    "bf16 gate_up [M,2n], int8 codes (row-major), f32 scale per 256 columns, optional bf16 product",
    R3D_PRIO_ONLY, cHadQuantI8gWide, r3d_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr, r3d_shape_gated_had_quant_i8g),

/* rmsnorm_quant_i8 lives in libgeneric/gen_rmsnorm_quant_i8.hip. */

ROW_DEV_NOTUNE("gate_had_quant_i8g_bf16", "gate_had_quant_i8g", "quant",
    "act(gate) * x (sigmoid by default, silu on request), a 128-wide block Hadamard and the per-(row, 128) int8 quantiser in one pass, the gate in its own operand",
    "n a multiple of 128; one wave a (row, group), no loop around the lane exchanges; the activation and the product rounded to bf16 as the unfused chain stores them; a row is a (token, head) pair, M = numel(x) / n, and the gate may be a column view; byte-identical to sigmoid + mul + had_quant_act_i8g",
    "bf16 gate and x, int8 codes (row-major), f32 scale per (row, 128), optional bf16 out holding the UNROTATED product",
    R3D_PRIO_ONLY, cGateHadQuantI8g, r3d_rad_gate_had_quant_i8g, nullptr, nullptr, nullptr, r3d_shape_gate_had_quant_i8g),

ROW_DEV_NOTUNE("gate_had_quant_iq8r", "gate_had_quant_i8g", "quant",
    "gate_had_quant_i8g at IQ8R's group: one int8 scale per 256 columns of a (token, head) row, each 128-wide half rotated on its own",
    "n (the head width) a multiple of 256 and group 256; otherwise as gate_had_quant_i8g; a wave takes both halves of a group in straight-line code, the amax over the pair",
    "bf16 gate and x, int8 codes (row-major), f32 scale per (row, 256), optional bf16 out holding the UNROTATED product",
    R3D_PRIO_ONLY, cHadQuantI8gWide, r3d_rad_gate_had_quant_i8g, nullptr, nullptr, nullptr, r3d_shape_gate_had_quant_i8g),

ROW_DEV_NOTUNE("rmsnorm_had_quant_i8g_bf16", "rmsnorm_had_quant_i8g", "quant",
    "the RMS norm, a 128-wide block Hadamard and the per-(row, 128) int8 quantiser in one dispatch, optionally with the residual add in front",
    "n a multiple of 128 and over 256 (rmsnorm folds a narrower row in one wave); one workgroup a row, the bf16-rounded norm output kept in LDS and each wave rotating every eighth group (lane exchanges through ds_bpermute, not DPP, inside the loop); the gain f32 or bf16; byte-identical to rmsnorm + had_quant_act_i8g",
    "bf16 x and optional residual (inout, may alias out_bf16), weight, int8 codes (row-major), f32 scale per (row, 128), optional bf16 out holding the UNROTATED norm output",
    R3D_PRIO_ONLY, cRmsHadQuantI8g, r3d_rad_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, r3d_shape_rmsnorm_had_quant_i8g),

ROW_DEV_NOTUNE("rmsnorm_had_quant_iq8r", "rmsnorm_had_quant_i8g", "quant",
    "the RMS norm, then IQ8R's group-256 int8 quantiser in one dispatch: each 128-wide half of a 256-column group rotated on its own, one int8 scale for the pair, optionally with the residual add in front",
    "n a multiple of 256 and over 256, group 256; as rmsnorm_had_quant_i8g, a wave taking both halves of a group (DPP in the straight-line prefetched groups, __shfl_xor in the loop); byte-identical to add + rmsnorm + had_quant_act_i8g at group 256",
    "bf16 x and optional residual (inout, may alias out_bf16), weight, int8 codes (row-major), f32 scale per (row, 256 columns), optional bf16 out holding the UNROTATED norm output",
    R3D_PRIO_ONLY, cRmsHadQuantI8gWide, r3d_rad_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, r3d_shape_rmsnorm_had_quant_i8g),

ROW_DEV_NOTUNE("gated_quant_fp8_bf16", "gated_quant_fp8", "quant",
    "silu(gate) * up over a fused [M, 2n] projection, quantised in the same pass",
    "group 128; n a multiple of 4; the product is rounded to bf16 before its amax, as every fused implementation rounds it",
    "bf16 gate_up in, fp8_e4m3 codes, f32 scales, optional bf16 product",
    R3D_PRIO_ONLY, cQuantFp8, r3d_rad_gated_quant_fp8, nullptr, nullptr, nullptr, r3d_shape_gated_quant_fp8),

ROW_DEV_NOTUNE("dequant_fp8", "dequant", "quant",
    "E4M3 code times its group's f32 scale",
    "group 128; n a multiple of 4",
    "fp8_e4m3 codes and f32 scales in, bf16 out",
    R3D_PRIO_ONLY, cDequantFp8, r3d_rad_dequant, nullptr, nullptr, nullptr, r3d_shape_dequant),

ROW_DEV_NOTUNE("dequant_e5m2", "dequant", "quant",
    "E5M2 code times its group's f32 scale",
    "group 128; n a multiple of 4",
    "fp8_e5m2 codes and f32 scales in, bf16 out",
    R3D_PRIO_ONLY, cDequantE5, r3d_rad_dequant, nullptr, nullptr, nullptr, r3d_shape_dequant),

ROW_DEV_NOTUNE("dequant_i8", "dequant", "quant",
    "int8 code times its group's f32 scale",
    "group 128; n a multiple of 4",
    "i8 codes and f32 scales in, bf16 out",
    R3D_PRIO_ONLY, cDequantI8, r3d_rad_dequant, nullptr, nullptr, nullptr, r3d_shape_dequant),

/* ------------------------------------------------------------------ r3d_gemm_bf16_nt_m16.hip
 *
 * The decode GEMM: M is 1 to 16, so a wave owns a run of N columns and streams the weight's rows
 * past an activation kept in registers. There is no fragment layout, so the kernel reads the
 * checkpoint's rows in order.
 */
ROW_DEV("gemm_nt_bf16_m16", "gemm_nt", "gemm",
    "a[M,K] @ b[N,K]^T for the decode and verify heights, f32 accumulate, one narrowing at the store",
    "M <= 16; a wave a run of N columns, one output element a lane, k ascending in pairs; split-K over scratch with the partials reduced in split order; a ragged K runs the scalar tail at sk=1",
    "bf16 a, b and y, fp32 accumulation; the pair is folded into the accumulator by one rounding, so about 0.3% of a long-K output lands one bf16 store ulp from the reference's, and no output is further. bf16 reaches the dot as f16, exact over f16's normal range, which every checkpoint's weights and activations live inside",
    R3D_PRIO_GEMM_M16, cGemmM16, tGemmM16, NELEM(tGemmM16), gemm_tune_valid, nullptr, nullptr, r3d_rad_gemm_nt_bf16_m16, [](const RadArgs* a) -> int64_t { return gemm_scratch(a->p, a->n_p); }, nullptr, nullptr, r3d_shape_gemm_nt),

/* ------------------------------------------------------------------ r3d_gemm_f16_nt_m16.hip
 *
 * The same shape over an f16 checkpoint: the bytes are the dot's native pair, so the dot2 arm
 * stages a straight copy and the weight streams into the fold with no widening between. The
 * wave-matrix arm rides the ISA's 16x16x16 f16 tile, the `impl` point, the way the bf16 row's
 * does on its tile.
 */
ROW_DEV("gemm_nt_f16_m16", "gemm_nt", "gemm",
    "a[M,K] @ b[N,K]^T for the decode and verify heights, f32 accumulate, one narrowing at the store",
    "M <= 16; a wave a run of N columns, one output element a lane, k ascending in pairs; split-K over scratch with the partials reduced in split order; a ragged K runs the scalar tail at sk=1",
    "f16 a, b and y, fp32 accumulation; the pair is folded into the accumulator by one rounding, so about 0.3% of a long-K output lands one f16 store ulp from the reference's, and no output is further. f16 is the pair the dot takes, so there is no widening to price and the row's range is f16's: a checkpoint whose values sit outside it is not a checkpoint this row serves",
    R3D_PRIO_GEMM_M16, cGemmM16F16, tGemmM16, NELEM(tGemmM16), gemm_tune_valid, nullptr, nullptr, r3d_rad_gemm_nt_f16_m16, [](const RadArgs* a) -> int64_t { return gemm_scratch(a->p, a->n_p); }, nullptr, nullptr, r3d_shape_gemm_nt),

/* ------------------------------------------------------------------ r3d_gemm_nt_f32.hip
 *
 * The router's F32 projection: a bf16 activation against an f32 weight, f32 out, no narrowing.
 * One wave R rows by C columns, lane l folding k = l, l+32, ... with fmaf and the xor butterfly;
 * the tile form its rule picks for M, every form byte-identical.
 */


/* ------------------------------------------------------------------ r3dh_gemm_nt_bias.hip
 *
 * libhalo's biased bf16 GEMM (the halo_ -> r3dh_ rename): C = res + act(A @ W^T + bias) over
 * 64-deep K tiles, the K tail staged as zeros, the activation and residual in the store.
 */
ROW_DEV_NOTUNE("gemm_bf16_nt_bias_tiled", "gemm_nt_bias", "gemm",
    "biased GEMM C = res + act(A @ W^T + bias) over 64-deep K tiles, the K tail staged as zeros, the activation and residual in the store: from 32 blocks of 128x128 the weight read straight into registers and the activation staged through LDS, below that both staged at 64x64",
    "any M, N; K a multiple of 8; A rows 16-byte aligned; `res` may be the output itself",
    "bf16 A / W / C / res, bf16 or f32 bias, fp32 accumulate, three RNE roundings in the store",
    R3D_PRIO_ONLY, cGemmBias, halo_rad_gemm_nt_bias, nullptr, nullptr, nullptr, r3d_shape_gemm_nt_bias),

/* ------------------------------------------------------------------ r3d_gemm_w4a16_nt_m64.hip
 *
 * The 4-bit weight against an f16 activation, at the verify and small-prefill heights: the
 * weight's codes run the 16x16x16 f16 tile through the 1024-offset dequant, and the group
 * scale lands on the f32 accumulator after the zero point's cancellation. The weight arrives
 * in the hook's fragment order, permuted at load.
 */
ROW_DEV("gemm_nt_q_w4a16asym_m64", "gemm_nt_q", "gemm",
    "a[M,K] @ dequant(wq)[N,K]^T: unsigned 4-bit codes with an f16 scale and an integer zero per 128 of K, against an f16 activation, f32 accumulate, one narrowing at the store",
    "1 <= M <= 64, N a multiple of 16, K a multiple of the group and of the split's slab; the weight read in the container's stored order, no permutation; split-K slabs reduced by a second kernel over a grow-only pool",
    "f16 or bf16 a (bf16 is narrowed as cast_bf16_f16 does), U4 wq with the f16 scale and the integer zero per (row, 128 of K), bf16 y, fp32 accumulation; the dequant is the integer code minus the zero, exact, and the store is the only narrowing",
    R3D_PRIO_GEMM_FP8, cGemmM64W4A16A, tGemmM64, NELEM(tGemmM64), gemm_tune_valid_m64, nullptr, nullptr, r3d_rad_gemm_nt_q_w4a16_m64, r3d_scratch_gemm_nt_q_wa16_m64, r3d_layout_gemm_nt_q_w4a16, r3d_relayout_gemm_nt_q_w4a16, nullptr, nullptr),

/* ------------------------------------------------------------------ r3d_gemm_w5a16_nt_m64.hip
 *
 * The 5-bit weight against an f16 activation: the 4-bit row with a fifth bit per code,
 * ParoQuant's int5. The fifth bits ride a plane of their own, one word a (tile, 64 of K,
 * lane), joined behind the (scale, zero) pair.
 */
ROW_DEV("gemm_nt_q_w5a16_m64", "gemm_nt_q", "gemm",
    "a[M,K] @ dequant(wq, hi)[N,K]^T: 5-bit codes with an f16 scale and an integer zero per 128 of K, against an f16 activation, f32 accumulate, one narrowing at the store",
    "1 <= M <= 64, N a multiple of 16, K a multiple of the group and of the split's slab; the weight read in the container's stored order, the fifth bits a plane of their own, no permutation; split-K slabs reduced by a second kernel over a grow-only pool",
    "f16 a, U4 wq with the f16 scale, the integer zero per (row, 128 of K) and the fifth-bit plane per (tile, 64 of K, lane), bf16 y, fp32 accumulation; the dequant is the integer code minus the zero, exact, and the store is the only narrowing",
    R3D_PRIO_GEMM_FP8, cGemmM64W5A16, tGemmM64, NELEM(tGemmM64), gemm_tune_valid_m64, nullptr, nullptr, r3d_rad_gemm_nt_q_w5a16_m64, r3d_scratch_gemm_nt_q_wa16_m64, r3d_layout_gemm_nt_q_w5a16, r3d_relayout_gemm_nt_q_w5a16, nullptr, nullptr),

/* ------------------------------------------------------------------ r3d_gdn_kkt_solve_c64.hip
 *
 * The gated-delta-net chunk preamble: the gram and the blocked inverse in one kernel, the
 * FLA pair's 64x64 fp32 intermediate kept in LDS.
 */
ROW_DEV_NOTUNE("gdn_kkt_solve_c64", "gdn_kkt_solve", "gdn",
    "A = (I + strict_lower(diag(beta) K K^T e^{g_i - g_j}))^-1 per 64-chunk of a gated delta net",
    "head_k 128, chunk 64, 1, 2, 3, 4, 6 or 8 v heads a k head, varlen; one gram per k head, applied to every v head of the group, the inverse blocked 16 -> 32 -> 64 on the wave matrix (libhalo's kernel, r3dh_gdn_kkt_solve.hip)",
    "bf16 k and A, f32 beta, g, gram and inverse, i32 cu",
    R3D_PRIO_ONLY, cGdnKktC64, halo_rad_gdn_kkt_solve, nullptr, nullptr, nullptr, nullptr, nullptr),

/* ------------------------------------------------------------------ r3d_gdn_chunk_scan_k128_v128_c64.hip
 *
 * The gated-delta-net chunked scan: the chunk's output and its closing state, the recurrent
 * state in wave-matrix accumulators across the chunk loop.
 */
ROW_DEV_NOTUNE("gdn_chunk_scan_k128_v128_c64", "gdn_chunk_scan", "gdn",
    "O = scale*ge*(Q@S) + sA@V', S = e^{g_last}S + V'^T@(gs*K) per 64-chunk of a gated delta net, V' = A@W, W = beta*(V - ge*U), U = K@S, sA = the kkt_solve row's output with the scale*e^{g_i-g_j} score decay",
    "head_k 128, head_v 128, chunk 64, H a multiple of head groups; the state stays in accumulators across the chunk loop, so only q, k, v, A, g, beta, the state cache and o touch HBM; two workgroups per v head each carry 64 of the v dimension",
    "bf16 q, k, v, A and o, f32 g and beta, f32 or f16 state cache (the operand's dtype), i32 cu and the optional state slot index (libhalo's kernel, r3dh_gdn_chunk_scan.hip)",
    R3D_PRIO_ONLY, cGdnChunkScanC64, halo_rad_gdn_chunk_scan, nullptr, nullptr, nullptr, nullptr, nullptr),

 /* ------------------------------------------------------------------ r3d_gdn_gated_rmsnorm_h128.hip
  *
  * The gated RMS norm a gated-delta-net layer applies to its own output before the output
  * projection: one wave per (token, head) row, a barrier-free wave sum and one 8-byte access per
  * lane for each load and the store.
  */

 /* ------------------------------------------------------------------ r3d_gdn_gated_norm_had_quant_i8.hip
  *
  * The GDN block's gated RMS norm, block Hadamard and per-row int8 quantiser in one pass: the
  * out_proj input on the linear-attention layers. One workgroup per row; the rotation is a
  * wave-local FWHT in registers, the int8 scale a whole-row max.
  */

ROW_DEV_NOTUNE("moe_router_topk_bf16", "router_topk", "moe",
    "Softmax over the expert logits, the top_k by value, renormalised if `norm`",
    "one wave per row; top_k passes of a wave minimum (ties to the lower id)",
    "bf16 logits and expert_w; i32 expert_ids; n_expert <= 512, top_k <= 32",
    R3D_PRIO_ONLY, cMoeRouterTopkBf16, r3d_rad_moe_router_topk_bf16, nullptr, nullptr, nullptr, nullptr, nullptr),

 

 ROW_DEV("moe_router_gemm_topk_scatter", "router_gemm_topk_scatter", "moe",
    "ONE launch: the router GEMM's split partials, then the last-arriving workgroup reduces them, runs the top-k selection and the counting sort; the shared expert's gate is one more column block",
    "one launch; M <= 16; n_expert <= 512, top_k <= 32; M*top_k <= 1024; gate_b and gate together or not at all",
    "byte-identical to gemm_nt_bf16_m16 (split-K ascending, one bf16 narrowing) followed by router_topk_scatter",
    R3D_PRIO_ONLY, cRouterGemmTopkScatter, NOTUNE, r3d_router_gemm_init, r3d_router_gemm_fini, r3d_rad_router_gemm_topk_scatter, [](const RadArgs* a) -> int64_t {
      const long long M = rad_param_getdim(a->p, a->n_p, "M", 0);
      const long long ne = rad_param_getdim(a->p, a->n_p, "n_expert", 0);
      if (M <= 0 || ne <= 0) return 0;
      
      return 2 * (16 * M * ne * 4 + 16 * 64);
  }, nullptr, nullptr, nullptr, nullptr),

 /* ------------------------------------------------------------------ r3dh_router_gemm_scatter.hip
  *
  * libhalo's router_gemm_topk_scatter above M = 16, renamed r3dh_: the WMMA phase (one wave a
  * (16-column tile, split) item, partial tiles in LDS summed ascending), the selection and the sort
  * in the last-arriving workgroup. Same op and schema as moe_router_gemm_topk_scatter, whose band
  * (M <= 16) it does not overlap. The arrival counter is the op instance's (init/fini).
  */
 ROW_DEV("moe_router_gemm_topk_scatter_upto64", "router_gemm_topk_scatter", "moe",
    "ONE launch for M = 1..64: the router GEMM (m16 dot2 phase to 16 rows, WMMA tiles above), then the last-arriving workgroup reduces them in ascending split order, runs the top-k selection and the counting sort; the shared expert's gate is one more column block",
    "one launch; 1 <= M <= 64; K % 16; n_expert <= 512, top_k <= 32; M*top_k <= 1024; gate_b and gate together or not at all; an arrival counter per op instance; chained where the engine resolves the row with `chain`",
    "M > 16: byte-identical to gemm_nt_bf16_m64_wmma at the same split-K (partial tiles summed ascending from 0) followed by router_topk_scatter; M <= 16: libhalo's m16 arithmetic, NOT gemm_nt_bf16_m16's",
    R3D_PRIO_ONLY + 10, cRouterGemmTopkScatterM64, NOTUNE, r3dh_rad_router_gemm_topk_scatter_init, r3dh_rad_router_gemm_topk_scatter_fini, r3dh_rad_router_gemm_topk_scatter, nullptr, nullptr, nullptr, nullptr, nullptr),

 


ROW_DEV_NOTUNE("moe_scatter_small", "moe_scatter", "moe",
    "The routed slots' stable counting sort",
    "up to 1024 slots one workgroup (histogram in LDS, an exclusive prefix over the expert counts, each slot placed by its rank inside its expert's run); above, three passes over 256-slot tiles (histogram, scan across tiles, placement) with the per-tile counts in scratch",
    "i32 expert_ids, sorted_tok, expert_offset, expert_count; n_expert <= 512",
    R3D_PRIO_ONLY, cMoeScatter, r3d_rad_moe_scatter, r3d_rad_moe_scatter_scratch, nullptr, nullptr, nullptr, nullptr),

  /* ------------------------------------------------------------------ r3d_moe_gather.hip */
 ROW_DEV_NOTUNE("moe_gather", "moe_gather", "moe",
    "Fold the expert outputs back to the token: y[t,c] = sum_j expert_w[t,j] * y_expert[slot(t,j),c]",
    "one block per token, the slot table (the inverse of sorted_tok, scanned in LDS) and the expert weights hoisted so the per-column loads pipeline; the optional shared arm adds shared*act(gate)",
    "bf16 y_expert [Te,n], expert_w [Mw,top_k] (bf16 or f32), sorted_tok [T], optional shared/gate, bf16 y [M,n]; top_k <= 64",
    R3D_PRIO_ONLY, cMoeGather, r3d_rad_moe_gather, nullptr, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("moe_scatter_halo", "moe_scatter", "moe",
    "a stable counting sort of the routing slots by expert, with the offsets and the histogram",
    "n_expert <= 256; one launch at M*top_k <= 1024 and four above it, and the four exist to keep the sort stable without an atomic deciding the order",
    "i32 throughout",
    R3D_PRIO_ONLY + 10, cMoeScatter, halo_rad_moe_scatter, halo_rad_moe_scatter_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("moe_scatter_inv_i32", "moe_scatter_inv", "moe",
    "moe_scatter's stable counting sort, also writing every slot's row in the sort: the table moe_gather_inv reads instead of rebuilding it",
    "n_expert <= 512; one launch at M*top_k <= 1024 and three above it",
    "i32 throughout; the fifth operand is the inverse table, -1 for a slot the sort dropped",
    R3D_PRIO_ONLY, cMoeScatter, halo_rad_moe_scatter_inv, halo_rad_moe_scatter_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("moe_gather_halo", "moe_gather", "moe",
    "the weighted scatter back to token order, summing a token's slots in ascending slot order",
    "any M and n; the inverse permutation is built in scratch rather than searched",
    "bf16 in and out",
    R3D_PRIO_ONLY + 10, cMoeGather, halo_rad_moe_gather, halo_rad_moe_gather_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("relu2_clamped_bf16", "relu2_clamped", "elem",
    "Mistral's clamped_relu2: max(limit tanh(x / limit), 0)^2, with `round` the clamp rounded to bf16 before the square (NemoChonk's routed experts), else one rounding (its shared expert and dense FFN)",
    "any M and n, each operand at its own row pitch; eight columns a thread at 16-byte pitches and bases, else one; a flat grid-stride launch",
    "bf16 in and out, f32 arithmetic (device tanhf: within one bf16 ulp of libref's)",
    R3D_PRIO_ONLY, cRelu2Clamped, r3d_rad_relu2_clamped, nullptr, nullptr, nullptr, r3d_shape_sigmoid),

ROW_DEV_NOTUNE("relu2_clamped_quant_fp8_g32", "relu2_clamped_quant_fp8", "quant",
    "relu2_clamped and quant_act_fp8 at a scale per 32 columns in one launch, for MXFP4 routed experts: no bf16 plane between them",
    "n a multiple of 32, group 32; eight lanes a group, a flat grid-stride launch over (row, group)",
    "bf16 in, E4M3 codes and an f32 scale per (row, 32 columns), power-of-two with ue8m0; optional bf16 out",
    R3D_PRIO_ONLY, cQuantActFp8G32, r3d_rad_relu2_clamped_quant_fp8, nullptr, nullptr, nullptr, r3d_shape_relu2_clamped_quant_fp8),

ROW_DEV_NOTUNE("relu2_clamped_had_quant_i8g", "relu2_clamped_had_quant_i8g", "quant",
    "relu2_clamped, FWHT128 and int8 per 128 columns in one launch, for an int8 trunk's shared and dense FFNs; a wave a (row, group)",
    "n a multiple of 128, group 128",
    "bf16 in, int8 codes and an f32 scale per (row, 128 columns), optional unrotated bf16 out",
    R3D_PRIO_ONLY, cRelu2HadQuantI8g, r3d_rad_relu2_clamped_had_quant_i8g, nullptr, nullptr, nullptr, r3d_shape_relu2_clamped_had_quant_i8g),
ROW_DEV_NOTUNE("wres_read_had_quant_i8g", "wres_read_had_quant_i8g", "quant",
    "the wide-residual read, its RMS norm, FWHT128 and int8 per 128 columns in one launch; a workgroup a row, the read held in LDS",
    "n a multiple of 128 to 8192, streams 1..8, group 128",
    "bf16 streams, f32 or bf16 logits and gain, int8 codes and an f32 scale per (row, 128 columns), optional unrotated bf16 out",
    R3D_PRIO_ONLY, cWresHadQuantI8g, r3d_rad_wres_read_had_quant_i8g, nullptr, nullptr, nullptr, r3d_shape_wres_read_had_quant_i8g),

ROW_DEV_NOTUNE("wres_read_bf16", "wres_read", "norm",
    "NemoChonk's wide-residual read port: y = sum_k round(sigmoid(r_k)) s_k over the packed streams, f32 sum in stream order, one rounding",
    "any M and n, streams 1..8; the logits f32 or bf16, read by every thread; eight columns a thread at 16-byte pitches",
    "bf16 streams and output, f32 or bf16 logits, f32 arithmetic",
    R3D_PRIO_ONLY, cWres, r3d_rad_wres_read, nullptr, nullptr, nullptr, r3d_shape_wres_read),

ROW_DEV_NOTUNE("wres_write_bf16", "wres_write", "norm",
    "NemoChonk's wide-residual write port, in place: s_k = round(round(s_k gamma_k) + U beta_k), U = u or round(u + u2), the coefficients from the write and retention logits rounded to bf16",
    "any M and n, streams 1..8, optional u2; eight columns a thread at 16-byte pitches",
    "bf16 branch outputs and streams, f32 or bf16 logits, f32 arithmetic",
    R3D_PRIO_ONLY, cWres, r3d_rad_wres_write, nullptr, nullptr, nullptr, r3d_shape_wres_write),

ROW_DEV_NOTUNE("moe_gather_inv_bf16", "moe_gather_inv", "moe",
    "moe_gather over the slot table moe_scatter_inv wrote: no prepass and no scan of the sort",
    "any M and n; the decode kernel up to 512 slots, the prefill forms above, as moe_gather_halo",
    "bf16 in and out, f32 or bf16 routing weights",
    R3D_PRIO_ONLY, cMoeGather, halo_rad_moe_gather_inv, nullptr, nullptr, nullptr, nullptr),

 /* ------------------------------------------------------------------ r3d_moe_gemm_q.hip
  *
  * The grouped quantised GEMM: y[i] = a[sorted_tok[i]/top_k] @ w_e^T with a per-(row, grid-of-K)
  * scale fold, e the expert of sorted row i. E4M3 operands staged compact and upcast to f16 in
  * registers (the 256-entry decode table), the f16 wave-matrix, the even experts in `w` and the
  * odd in `w_odd`.
  */
#ifdef R3D_EXPERT_IQR
 iqr_gate("model_moe_iqr_768_512_strict", cIqrGateEvenWide),
 iqr_gate("model_moe_iqr_512_768_strict", cIqrGateOddWide),
 iqr_gate("model_moe_iqr_1280_1280_strict", cIqrGateFull),
ROW_DEV_NOTUNE("moe_gemm_iqr", "moe_gemm_q", "moe",
    "moe_gemm_q over experts stored as IQR weights, each at its codes' width: a block serves one run of sorted rows against a group of the expert's 16-row tiles; a run of one or two rows dots each decoded value's hash with its activation byte (libr4d's dot path), a longer one decodes each 128-K unit once into gfx11 int8 fragments through the wave's LDS for the run's token tiles",
    "N a multiple of 16 a part and of the trellis's run, K a multiple of 128, group 128, at most 512 experts; a computed trellis (tcq_code=mad) of two to six bits under one f32 scale a row",
    "i8 activation with an f32 scale per (row, 128 or 256 of K), each expert an IQR weight (codes, the code's constants) and its scales (f32 a row, f32 a 128-K block), /fwht128 against had_quant_act_i8g's activation; bf16 out, the product within f32 rounding",
    R3D_PRIO_ONLY, cMoeGemmIqr, r3dh_rad_moe_gemm_iqr, r3dh_rad_moe_gemm_iqr_scratch, r3dh_rad_layout_moe_iqr, r3dh_rad_relayout_moe_iqr, nullptr, r3dh_rad_unrelayout_moe_iqr),
/* The four-class twin: moe_gemm_q_mod4 carries the same kernel at ncls 4. r3d's e4m3 mod4 row
 * (moe_gemm_q_mod4_e4m3) constrains only n_expert, so the two rows tie on an i8a8h band; the
 * resolver breaks ties to the row declared first, and this one is declared before it. */
ROW_DEV_NOTUNE("moe_gemm_iqr_mod4", "moe_gemm_q_mod4", "moe",
    "moe_gemm_iqr over four classes of experts by number mod 4: the same kernel, each run reading its class's table",
    "as moe_gemm_iqr, every class",
    "as moe_gemm_iqr",
    R3D_PRIO_ONLY, cMoeGemmIqr, r3dh_rad_moe_gemm_iqr_mod4, r3dh_rad_moe_gemm_iqr_scratch, r3dh_rad_layout_moe_iqr_mod4, r3dh_rad_relayout_moe_iqr_mod4, nullptr, r3dh_rad_unrelayout_moe_iqr_mod4),
#endif
 ROW_DEV("moe_gemm_q_e4m3", "moe_gemm_q", "moe",
    "The grouped quantised GEMM over the model's fp8a8f32 experts: y[i] = a[sorted_tok[i]/top_k] @ w_e^T with a per-(row, grid-of-K) scale fold, e the expert of sorted row i",
    "three kernels, one contract, the tune's impl axis picks: 0 = 16x16 tiles through LDS, the E4M3 operands staged compact (8-bit) and upcast to f16 in registers through the block's 512-byte decode table; 1 = the same tile, the E4M3 decode in registers (the per-byte ALU formula, no LDS table); 2 = the 16x128 block, the E4M3 operands widened exactly to f16 and the F32 scales folded in f32 per 128 of K. All arms run the f16 wave-matrix (f32 accumulate) and walk the runs in the block's 16 rows, so a block spanning several experts (short runs) is correct; the even experts are entry e/2 of `w` / `w_scale`, the odd of `w_odd` / `w_odd_scale`",
    "E4M3 a and the weight tables, f32 a_scale per (row, 128 of K), f32 w_scale per 128x128 tile; K % 128; equal classes (N_odd = N, K_odd = K); token or sorted a; y bf16 in sorted order",
    R3D_PRIO_ONLY, cMoeGemmQ, tMoeGemmQ, NELEM(tMoeGemmQ), moe_q_tune_valid, nullptr, nullptr, r3d_rad_moe_gemm_q, nullptr, nullptr, nullptr, nullptr, nullptr),

 /* ------------------------------------------------------------------ r3d_moe_gemm_bf16.hip */
 ROW_DEV("moe_gemm_bf16", "moe_gemm", "moe",
    "The grouped GEMM with unquantised experts: y[i] = a[sorted_tok[i]/top_k] @ w_e^T, e the expert of sorted row i",
    "16x16 tiles through LDS, the bf16 operands staged and loaded straight into the bf16 wave-matrix fragments (f32 accumulate over the whole of K); the block walks the runs in its 16 rows, so a block spanning several experts (short runs) is correct; the weight is a table of the checkpoint's own [N, K] row-major planes (no layout hook)",
    "bf16 a and w, bf16 y in sorted order; token or sorted a; K a multiple of 64, the N tail clamped",
    R3D_PRIO_ONLY, cMoeGemmBf16, tMoeGemmBf16, NELEM(tMoeGemmBf16), moe_bf16_tune_valid, nullptr, nullptr, r3d_rad_moe_gemm_bf16, nullptr, nullptr, nullptr, nullptr, nullptr),

 /* ------------------------------------------------------------------ r3d_moe_gemm_mxfp4a8.hip */
 ROW_DEV_NOTUNE("moe_gemm_mxfp4a8", "moe_gemm_q", "moe",
    "The grouped GEMM with canonical MXFP4 experts: y[i] = a[sorted_tok[i]/top_k] @ w_e^T, e the expert of sorted row i",
    "16x16 tiles through LDS; the E4M3 activation and the E2M1 weight (decoded exactly to E4M3) upcast to f16 in registers, the f16 wave-matrix (f32 accumulate); the E8M0 weight scales fold in f32 per 32 of K; the block walks the runs in its 16 rows; the even experts are entry e/2 of `w` / `w_scale`, the odd of `w_odd` / `w_odd_scale`",
    "E4M3 a with f32 a_scale per (row, a_group of K), a_group 128 or 32; E2M1 (packed, two a byte) weight tables with E8M0 w_scale per (row, 32 of K); K % 128; equal classes; token or sorted a; y bf16 in sorted order",
    R3D_PRIO_ONLY, cMoeGemmMxfp4, r3d_rad_moe_gemm_mxfp4a8, nullptr, nullptr, nullptr, nullptr, nullptr),

  /* ------------------------------------------------------------------ r3d_moe_gemm_w4a8.hip
   *
   * The grouped int4 GEMM: the two's-complement int4 weight (nibbles, -8..7) against an int8 or
   * E4M3 activation, one 128-block of K per scale fold. The int8 arm runs the exact i32 wave-matrix
   * (no f16 rounding); the E4M3 arm the f16 wave-matrix (libr4d's form). A row of moe_gemm_q,
   * selected by dtype=w4a8; the even experts in `w` / `w_scale`, the odd in `w_odd` / `w_odd_scale`.
   */
  ROW_DEV("moe_gemm_w4a8", "moe_gemm_q", "moe",
    "The grouped int4 GEMM over the expert-sorted rows: y[i] = a[sorted_tok[i]/top_k] @ w_e^T, e the expert of sorted row i; the two's-complement int4 weight (nibbles, -8..7) against an int8 or E4M3 activation, one 128-block of K per scale fold",
    "16 sorted rows per block, eight waves of 16 columns; the block walks its expert runs, the padding rows reading the run's first; the decode band (M * top_k <= 16 the tuned point, more runs as extra 16-row blocks, prefill falls back to libavx); K % 128, N % 64; the even experts are entry e/2 of `w` / `w_scale`, the odd of `w_odd` / `w_odd_scale`; token or sorted a",
    "I4 (packed, two a byte) weight tables with a bf16 w_scale per (row, 128 of K); int8 a (an f32 a_scale per (row, 128 of K)) or E4M3 a (an f32 a_scale); bf16 y in sorted order; the int8 arm is bit-exact against the reference, the E4M3 arm to the f16 store ulp",
    R3D_PRIO_ONLY, cMoeGemmQW4A8, tMoeGemmQW4, NELEM(tMoeGemmQW4), nullptr, nullptr, nullptr, r3d_rad_moe_gemm_w4a8, nullptr, nullptr, nullptr, nullptr, nullptr),
   /* ------------------------------------------------------------------ r3d_moe_gemm_i8a8.hip
   *
   * The grouped int8 GEMM: int8 activation x int8 experts, row-major codes, the i32 wave-matrix,
   * one 128-block of K per scale fold. A row of moe_gemm_q, selected by dtype=i8a8 (i8a8h, the
   * weight rotated by a 128-wide Hadamard along K, is the same kernel).
   */
   ROW_DEV("moe_gemm_i8a8", "moe_gemm_q", "moe",
    "The grouped int8 GEMM over the expert-sorted rows: y[i] = a[sorted_tok[i]/top_k] @ w_e^T, e the expert of sorted row i; int8 codes on both sides, each 128-block of K summed exactly in i32 and folded by (sub * scale_a) * scale_w in f32",
    "16 (or 8) sorted rows per block, eight (or four) waves of 16 columns; the block walks its expert runs, the padding rows reading the run's first; K % 128 (% 256 at a_group 256), N % 64, a_group 128 or 256; the even experts are entry e/2 of `w` / `w_scale`, the odd of `w_odd` / `w_odd_scale`; token or sorted a",
    "I8 row-major weight tables with a bf16 w_scale per (row, 128 of K); int8 a with an f32 a_scale per (row, 128 or 256 of K); bf16 y in sorted order; bit-exact against the reference's quant_dot order",
    R3D_PRIO_ONLY, cMoeGemmI8A8, tMoeGemmQW4, NELEM(tMoeGemmQW4), nullptr, nullptr, nullptr, r3d_rad_moe_gemm_i8a8, nullptr, nullptr, nullptr, nullptr, nullptr),
   /* ------------------------------------------------------------------ r3dh_moe_gemm_q.hip
   *
   * The a_group=256 band of the int8-expert GEMM: the libhalo-derived kernel the mod4 row's i8a8
   * form launches (r3dh_rad_moe_gemm_i8a8, the plain two-class twin of its _mod4), which folds one
   * activation scale per 256 of K (kModeAg2) -- an int8 activation quantised as IQ8R's are. The
   * native shim's row above stops at a_group 128; this row carries the band over, as libhalo's one
   * row does. No layout hook (the stored form is the mod4 row's: row-major codes, bf16 weight
   * scale per (row, 128 of K), f32 activation scale per (row, a_group of K)); check_moe_i8a8_ag256
   * numerics runs it by value.
   */
  ROW_DEV_NOTUNE("moe_gemm_i8a8_ag256", "moe_gemm_q", "moe",
    "The grouped int8 GEMM over the expert-sorted rows, at one activation scale per 256 of K: y[i] = a[sorted_tok[i]/top_k] @ w_e^T, e the expert of sorted row i; int8 codes on both sides, each 128-block of K summed exactly and folded by (sub * scale_a) * scale_w in f32, the activation scale shared by its pair of 128-blocks",
    "as moe_gemm_i8a8, but K % 256 and a_group 256: the libhalo kernel's launches (the decode-band run grid or the prefill grid by the band), the same two-class tables",
    "as moe_gemm_i8a8, but an f32 a_scale per (row, 256 of K)",
    R3D_PRIO_ONLY, cMoeGemmI8A8Ag2, r3dh_rad_moe_gemm_i8a8, r3dh_rad_moe_gemm_q_scratch, nullptr, nullptr, nullptr),
  /* ------------------------------------------------------------------ r3dh_moe_gemm_q.hip
   *
   * The grouped codebook-int4 GEMM against an int8 activation, libhalo's `moe_gemm_w4a8i8` kernels
   * (halo_moe_gemm_q.hip and its single-row-run GEMV halo_moe_gemv.hip, the halo_ -> r3dh_ rename)
   * and its stored form: the codes' nibbles permuted for the kernel's LDS staging, the E4M3 scale
   * plane as it is, the table the kernel's own and the second-level scale its constant (the hooks
   * refuse any other). A row of moe_gemm_q, dtype=w4nl64a8i8h or w4nl32a8i8h; the even experts in
   * `w` / `w_scale`, the odd in `w_odd` / `w_odd_scale`.
   */
  ROW_DEV_NOTUNE("moe_gemm_w4nl", "moe_gemm_q", "moe",
    "The grouped codebook-int4 GEMM over the expert-sorted rows: y[i] = a[sorted_tok[i]/top_k] @ w_e^T, e the expert of sorted row i; the weight element is table[code] times an E4M3 scale per (row, 64 or 32 of K) times a second-level f32 scalar, against an int8 activation",
    "libhalo's moe_gemm_w4a8i8 launches: a GEMV up to four rows an expert, the 16-row (tile, run) decode grid or the run-aligned / uniform 32-row prefill forms by the band; K % 128 and K % a_group, N % 64, a_group 128 or 256; the even experts are entry e/2 of `w` / `w_scale`, the odd of `w_odd` / `w_odd_scale`; token or sorted a",
    "libhalo's moe_gemm_w4a8i8 planes: row-major nibble codes (permuted for the staging) of the w4nl table, E4M3 scale per (row, 64 or 32 of K) under the fixed 2^-13; int8 a with an f32 a_scale per (row, a_group of K); bf16 y in sorted order; every level exact in f16, the sums exact in f32, the fold as the reference",
    R3D_PRIO_ONLY, cMoeGemmW4nl, r3dh_rad_moe_gemm_w4a8i8, r3dh_rad_moe_gemm_w4a8_scratch, halo_rad_layout_moe_w4, halo_rad_relayout_moe_w4, nullptr, halo_rad_unrelayout_moe_w4),
  /* ------------------------------------------------------------------ r3dh_moe_gemm_q.hip (mod 4)
   *
   * The same kernels over FOUR weight-table classes by the expert's number mod 4: class q holds the
   * experts e with e % 4 == q at [N_q, K_q], defaulting to class 0's. libhalo's rows verbatim; the
   * i8a8 one carries no layout hook (check_table refuses a layout without a relayout, and
   * kernelcommon has no relayout_i8_mod4 to mirror) and no operand description (the shared
   * four-class shape helper lives behind rad_gpu_shapes.h's prefix branch, unreachable here), so
   * it skips at the row loop. On dtype i8a8h the band overlaps
   * moe_gemm_iqr_mod4's; libhalo declares i8a8_mod4 first, but this file's iqr_mod4 (batch 1) sits
   * earlier, so the tie breaks the other way here -- disclosed, not chased.
   */
ROW_DEV_NOTUNE("moe_gemm_w4a8_mod4", "moe_gemm_q_mod4", "moe",
    "moe_gemm_w4a8 over four classes of experts by number mod 4: the same kernel, each run reading its class's table",
    "as moe_gemm_w4a8, every class",
    "as moe_gemm_w4a8",
    R3D_PRIO_ONLY, cMoeGemmW4, r3dh_rad_moe_gemm_w4a8_mod4, r3dh_rad_moe_gemm_w4a8_scratch, halo_rad_layout_moe_w4_mod4, halo_rad_relayout_moe_w4_mod4, nullptr, halo_rad_unrelayout_moe_w4_mod4),

ROW_DEV_NOTUNE("moe_gemm_i8a8_mod4", "moe_gemm_q_mod4", "moe",
    "moe_gemm_i8a8 over four classes of experts by number mod 4: the same kernel, each run reading its class's table",
    "as moe_gemm_i8a8, every class",
    "as moe_gemm_i8a8",
    R3D_PRIO_ONLY, cMoeGemmI8, r3dh_rad_moe_gemm_i8a8_mod4, r3dh_rad_moe_gemm_q_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("moe_gemm_w4a8i8_mod4", "moe_gemm_q_mod4", "moe",
    "moe_gemm_w4a8i8 over four classes of experts by number mod 4: the same kernel, each run reading its class's table",
    "as moe_gemm_w4a8i8, every class",
    "as moe_gemm_w4a8i8",
    R3D_PRIO_ONLY, cMoeGemmW4I8, r3dh_rad_moe_gemm_w4a8i8_mod4, r3dh_rad_moe_gemm_w4a8_scratch, halo_rad_layout_moe_w4_mod4, halo_rad_relayout_moe_w4_mod4, nullptr, halo_rad_unrelayout_moe_w4_mod4),
   /* ------------------------------------------------------------------ r3d_moe_gemm_w4a4.hip
   *
   * The grouped int4xint4 GEMM: the two's-complement int4 weight AND int4 activation, one 128-block
   * of K per scale fold. Both are widened to int8 and run on the exact i32 wave-matrix (no f16
   * rounding). A row of moe_gemm_q, selected by dtype=w4a4; the even experts in `w` / `w_scale`, the
   * odd in `w_odd` / `w_odd_scale`.
   */
   ROW_DEV("moe_gemm_w4a4", "moe_gemm_q", "moe",
    "The grouped int4xint4 GEMM over the expert-sorted rows: y[i] = a[sorted_tok[i]/top_k] @ w_e^T, e the expert of sorted row i; the two's-complement int4 weight and int4 activation, one 128-block of K per scale fold",
    "16 sorted rows per block, eight waves of 16 columns; the block walks its expert runs, the padding rows reading the run's first; the decode band (M * top_k <= 16 the tuned point, more runs as extra 16-row blocks, prefill falls back to libavx); K % 128, N % 64; the even experts are entry e/2 of `w` / `w_scale`, the odd of `w_odd` / `w_odd_scale`; token or sorted a",
    "I4 (packed, two a byte) weight tables with a bf16 w_scale per (row, 128 of K); int4 a (packed, two a byte, an f32 a_scale per (row, 128 of K)); bf16 y in sorted order; bit-exact against the reference",
    R3D_PRIO_ONLY, cMoeGemmW4A4, tMoeGemmQW4, NELEM(tMoeGemmQW4), nullptr, nullptr, nullptr, r3d_rad_moe_gemm_w4a4, nullptr, nullptr, nullptr, nullptr, nullptr),

    /* ------------------------------------------------------------------ r3d_dequant_w4_bf16.hip
   *
   * The packed 4-bit weight back to a plain row-major bf16 [N, K], for the prefill path where
   * W4A8 gains nothing.
   */

  
  ROW_DEV("gemm_nt_q_bias_fp8a8_m16", "gemm_nt_q_bias", "gemm",
    "The narrow fp8 GEMM with a per-column bias epilogue: y = a @ b^T + bias",
    "M <= 16, K a multiple of the block; fp8a8 codes and scales, bf16 bias and output; GEMM then bias-add in two passes",
    "fp8_e4m3 a and b, f32 scales, bf16 bias [N], bf16 y [M,N]",
    R3D_PRIO_GEMM_FP8, cGemmQBias, tGemmM16, NELEM(tGemmM16), nullptr, nullptr, nullptr, r3d_rad_gemm_nt_q_bias_fp8, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr),

  ROW_DEV("gemm_nt_q_short_fp8a8_m16", "gemm_nt_q_short", "gemm",
    "The narrow fp8 GEMM with the short-prompt split rule: unsplit at N <= 512, K <= 5120, 41..64 rows",
    "M <= 64, K a multiple of 128, N a multiple of 16; fp8a8 codes and scales, bf16 output; sk=1 forced (no split)",
    "fp8_e4m3 a and b, f32/bf16 scales, bf16 y [M,N]",
    R3D_PRIO_GEMM_FP8, cGemmQShort, tGemmM16, NELEM(tGemmM16), nullptr, nullptr, nullptr, r3d_rad_gemm_nt_q_short_fp8, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr),

  ROW_DEV("moe_gemm_q_mod4_e4m3", "moe_gemm_q_mod4", "moe",
    "The grouped quantised GEMM with 4 expert classes: y[i] = a[sorted_tok[i]/top_k] @ w_e^T, e%4 picks the class",
    "same as moe_gemm_q_e4m3 but 4-class routing; group = 128; the class shapes default to N/K and an unequal N_1..K_3 is refused; token or sorted a",
    "E4M3 a and weight tables (4 classes), f32 a_scale and w_scale; y bf16 in sorted order",
    R3D_PRIO_ONLY, cMoeGemmQMod4, tMoeGemmQW4, NELEM(tMoeGemmQW4), nullptr, nullptr, nullptr, r3d_rad_moe_gemm_q_mod4, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr),

/* ------------------------------------------------------------------ r3d_gdn_recurrent_update_k128_v128.hip
  *
  * The gated-delta-net recurrent state update at decode: the per-token state step against a paged
  * fp32 state cache, the state in registers (one thread per v row and half its k range), the
  * gated RMS norm folded into the epilogue.
  */
ROW_DEV_NOTUNE("gdn_recurrent_update_k128_v128", "gdn_recurrent_update", "gdn",
    "The gated-delta-net recurrent state update at decode: S *= e^g, u = beta (v - S k), S += u k^T, o = S q per token",
    "head_k 128, head_v 128, paged state in either form: per_candidate (one state per candidate token) or anchor (one committed state and a replay scratch slot a sequence); the gated RMS norm folded in when z and norm_w are present (libhalo's kernel, r3dh_gdn_recurrent_update.hip)",
    "bf16 q, k, v and o, f32 a/b, A_log and dt_bias; the state cache is f32 or f16 and the operand says which",
    R3D_PRIO_ONLY, cGdnRecurrent, r3dh_rad_gdn_recurrent_update, nullptr, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("gdn_conv_recurrent_update_k128_v128", "gdn_conv_recurrent_update", "gdn",
    "The gated-delta-net decode step as one kernel: the rolling-window conv and the recurrent state update, with q, k and v never materialised",
    "head_k 128, head_v 128, conv width 4; the speculative window (state_len_max - 2) must fit the register buffer; the gated RMS norm is folded in (z and norm_w are required); the state cache is f32 or f16 (libhalo's kernel, r3dh_gdn_recurrent_update.hip)",
    "bf16 x and o, f32 a, b, A_log, dt_bias and norm_w, the conv state bf16, the state f32 or f16",
    R3D_PRIO_ONLY, cGdnConvUpdW4, r3dh_rad_gdn_conv_recurrent_update, nullptr, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("gdn_conv_recurrent_update_had_k128_v128_bf16", "gdn_conv_recurrent_update_had", "gdn",
    "The gated-delta-net decode step as one kernel, its output coded: the rolling-window conv and the recurrent state update write the bf16 `o`, then had_quant_act_i8g codes it",
    "head_k 128, head_v 128, conv width 4; the speculative window (state_len_max - 2) must fit the register buffer; the gated RMS norm is folded in (z and norm_w are required); the state cache is f32 or f16; group 128, or 256 (IQ8R: one scale per two value heads)",
    "bf16 x and o, f32 a, b, A_log, dt_bias and norm_w, the conv state bf16, the state f32 or f16, i8 o_q and f32 o_scale",
    R3D_PRIO_ONLY, cGdnConvRecurrent, r3d_rad_gdn_conv_recurrent_update_had, r3d_gdn_conv_recurrent_update_had_scratch, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("gdn_conv_recurrent_update_tree_k128_v128_bf16", "gdn_conv_recurrent_update_tree", "gdn",
    "gdn_conv_recurrent_update over a tree verify, anchor form: row t continues from row spec_parent[t] of its sequence (-1 the committed state, -2 the row before), its convolution taps its ancestors' inputs and then the committed history",
    "head_k/head_v 128, conv width 4, a sequence's block at most 16 rows, anchor state; records, window entries and outputs stay indexed by row (libhalo's kernel, r3dh_gdn_recurrent_update.hip)",
    "as gdn_conv_recurrent_update_k128_v128: bf16 x and o, f32 a, b, A_log, dt_bias and norm_w, the conv state bf16, the state f32 or f16, and i32 spec_parent",
    R3D_PRIO_ONLY, cGdnConvRecurrent, r3d_rad_gdn_conv_recurrent_update_tree, nullptr, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("gdn_conv_recurrent_update_had_tree_k128_v128_bf16", "gdn_conv_recurrent_update_had_tree", "gdn",
    "gdn_conv_recurrent_update_tree_k128_v128_bf16 with had_quant_act_i8g's pass in its epilogue",
    "as gdn_conv_recurrent_update_tree_k128_v128_bf16; int8 codes; group 128 or 256",
    "as gdn_conv_recurrent_update_tree_k128_v128_bf16, the codes had_quant_act_i8g's over `o`: i8 o_q, f32 o_scale",
    R3D_PRIO_ONLY, cGdnConvRecurrent, r3d_rad_gdn_conv_recurrent_update_had_tree, r3d_gdn_conv_recurrent_update_had_tree_scratch, nullptr, nullptr, nullptr, nullptr),

/* ------------------------------------------------------------------ r3d_gemm_fp8a16_nt_m1.hip
 *
 * The same shape against a block-scaled weight. The E4M3 codes are widened to f16 exactly and
 * accumulated by dot2; the block scale is applied once per 128-element slab, after the slab's
 * products, where the reference applies it.
 */
ROW_DEV("gemm_nt_q_fp8a16_m16", "gemm_nt_q", "gemm",
    "a[M,K] @ b[N,K]^T against E4M3 codes with a scale per 128x128 block",
    "M <= 16, K a multiple of the block, group = pb2 = 128 and pb1 the rows sharing a scale row; a wave a run of N columns; the codes widened to f16 exactly and the block scale applied after each slab; a split ends on a block boundary (gemm_tune_valid)",
    "bf16 a, fp8_e4m3 b, f32 b_scale, bf16 y, fp32 accumulation; an f32 a, a bf16 scale plane, a ragged last block and the zero-point planes a_sum and b_ref are refused, not approximated",
    R3D_PRIO_GEMM_FP8, cGemmQFp8a16, tGemmQ, NELEM(tGemmQ), gemm_tune_valid, nullptr, nullptr, r3d_rad_gemm_nt_q_fp8, [](const RadArgs* a) -> int64_t { return gemm_scratch(a->p, a->n_p); }, nullptr, nullptr, r3d_shape_gemm_nt_q),

ROW_DEV("gemm_nt_q_fp8a8_m16", "gemm_nt_q", "gemm",
    "quant_act_fp8's codes and scales against E4M3 codes with a scale per 128x128 block",
    "M <= 16, K a multiple of the block; both axes coded, so both scales apply",
    "fp8_e4m3 a and b, f32 scales on both, bf16 y, fp32 accumulation",
    R3D_PRIO_GEMM_FP8, cGemmQFp8a8, tGemmQ, NELEM(tGemmQ), gemm_tune_valid, nullptr, nullptr, r3d_rad_gemm_nt_q_fp8, [](const RadArgs* a) -> int64_t { return gemm_scratch(a->p, a->n_p); }, nullptr, nullptr, r3d_shape_gemm_nt_q),

ROW_DEV("gemm_nt_q_mxfp4a8_m16", "gemm_nt_q", "gemm",
    "fp8 a against OCP-MXFP4 weights: e2m1 codes, two a byte, with an e8m0 scale per 32 of K, the block's partials scaled and summed in ascending k",
    "M <= 16, K a multiple of 128; one wave a weight row, 64 codes a lane, the tune's impl axis picks the E4M3 decode (0 = the LDS table, 1 = the per-byte ALU formula), the lane's two 32-blocks scaled at the block boundary",
    "fp8_e4m3 a with an f32 scale per (row, 128 of K), fp4_e2m1 codes with an e8m0 scale per (row, 32 of K) -- `b_ref`, the same exponent plane, is accepted and ignored, bf16 y, fp32 accumulation; a reserved e8 (0, 255) is refused",
    R3D_PRIO_GEMM_FP8, cGemmQMxfp4a8M16, tImpl2, NELEM(tImpl2), impl_tune_valid, nullptr, nullptr, r3d_rad_gemm_nt_q_mxfp4a8_m16, nullptr, nullptr, nullptr, r3d_shape_gemm_nt_q_mxfp4a8),

ROW_DEV_NOTUNE("gemm_nt_q_w4a8_m16", "gemm_nt_q", "gemm",
    "the symmetric 4-bit weight grid at decode: signed int4 codes against int8 activations, the group's integer sub-sum scaled once by the activation's row scale and the weight's group scale",
    "M <= 16, K a multiple of 128; one wave a weight row, 64 codes a lane from two 16-byte loads, the pair fold at the group boundary, the group terms scaled in the epilogue",
    "I8 a in the step order with an f32 scale per row, I4 codes b (two a byte) with an f16 scale per (row, 128 of K), bf16 y, fp32 accumulation; the sub-sums are exact integers under 2^24, and the store is the only narrowing; no zero point, so no a_sum",
    R3D_PRIO_GEMM_FP8, cGemmQW4A8M16, r3d_rad_gemm_nt_q_w4a8_m16, nullptr, nullptr, nullptr, r3d_shape_gemm_nt_q_w4a8),

ROW_DEV_NOTUNE("gemm_nt_q_w4a8_skinny", "gemm_nt_q", "gemm",
    "the symmetric 4-bit weight grid at decode: signed int4 codes against int8 activations, the group's integer sub-sum scaled once by the activation's row scale and the weight's group scale",
    "M <= 16, K a multiple of 128; a wave two weight columns, 32 codes a lane from one 16-byte load, the weight read once for all M rows, x staged in LDS 512 codes a step; the group sub-sum an exact i32 (sudot4), each lane adds its group terms in K-step order (one f32 fma a step), the 16 lanes of a half are summed by a fixed xor tree, and a split-K launch adds its slices in slice order",
    "I8 a in the step order with an f32 scale per row, I4 codes b (two a byte) with an f16 scale per (row, 128 of K), bf16 y, fp32 accumulation; the sub-sums are exact integers under 2^24, and the store is the only narrowing; no zero point, so no a_sum",
    R3D_PRIO_GEMM_FP8 + 5, cGemmQW4A8Skinny, r3d_rad_gemm_nt_q_w4a8_skinny, nullptr, nullptr, nullptr, r3d_shape_gemm_nt_q_w4a8),

ROW_DEV("gemm_nt_q_w8a8_m16", "gemm_nt_q", "gemm",
    "the symmetric 8-bit weight grid at decode: signed int8 codes against int8 activations, the group's integer sub-sum scaled once by the activation's row scale and the weight's group scale",
    "M <= 16, K a multiple of 128; one wave a weight row, 64 codes a lane from four 16-byte loads, the pair fold at the group boundary, the group terms scaled in the epilogue",
    "I8 a in the step order with an f32 scale per row, I8 codes b with an f16 scale per (row, 128 of K), bf16 y, fp32 accumulation; the sub-sums are exact integers under 2^24, and the store is the only narrowing; no zero point, so no a_sum; M > 16 is declared out. The tune's impl axis picks the arm: 0 = the dot2 pair path, 1 = the 16x16x16 wave matrix",
    R3D_PRIO_GEMM_FP8, cGemmQW8A8M16, tImpl2, NELEM(tImpl2), impl_tune_valid, nullptr, nullptr, r3d_rad_gemm_nt_q_w8a8_m16, nullptr, nullptr, nullptr, r3d_shape_gemm_nt_q_w8a8),

/* libhalo's wa8 tiled family above (constraints and tables): below the m16/m64 rows, which keep
 * the decode and mid bands. Weight in libr3d's stored form, so no layout hook and the m16 rows'
 * shape hook. */
ROW_DEV("gemm_w4a8_prefill", "gemm_nt_q", "gemm",
    "the 4-bit GEMM for PREFILL row counts, where the matrix pipe rather than the weight stream is the constraint: the activation is stored half-major in LDS so one ds_load_b128 fetches two k steps, and the group fold is plain v_fmac_f32 so the VOPD packer can pair it; the plain weight rows are put into fragment order on their way to LDS",
    "any M; N a multiple of the variant's BN (256 at the default); K a multiple of the scale group; the weight as stored (row-major codes, plain f16 scale plane) and the activation in the step order, as gemm_nt_q_w4a8_m16 reads them",
    "int8 A with an f32 per-row scale, signed 4-bit W with an f16 scale per 128 K, bf16 C",
    40, cGemmW4A8Prefill, ROW(tGemmPrefill), nullptr, nullptr, nullptr, r3dh_rad_gemm_w4a8_prefill, nullptr, nullptr, nullptr, r3d_shape_gemm_nt_q_w4a8, nullptr),

ROW_DEV("gemm_w8a8_tiled", "gemm_nt_q", "gemm",
    "the 8-bit GEMM tiled for large M; inherits the 4-bit kernel's unpack-at-staging path, whose LDS buffer already holds bytes",
    "any M; N a multiple of 256; K a multiple of the scale group; the weight as stored (row-major codes, plain f16 scale plane), as gemm_nt_q_w8a8_m16 reads it",
    "int8 A with an f32 per-row scale, int8 W with an f16 scale per 128 K, bf16 C",
    30, cGemmW8A8Tiled, ROW(tGemmTiled), nullptr, nullptr, nullptr, r3dh_rad_gemm_w8a8_tiled, nullptr, nullptr, nullptr, r3d_shape_gemm_nt_q_w8a8),

 ROW_DEV_NOTUNE("gemm_nt_q_w8a8_m64", "gemm_nt_q", "gemm",
    "the symmetric 8-bit weight grid at prefill heights: signed int8 codes against int8 activations, the group's integer sub-sum scaled once by the activation's row scale and the weight's group scale",
    "17 <= M <= 127, K a multiple of 128; two 16-row tiles a wave, the weight column loaded once per 16-k step and reused over the tiles, the group terms scaled in the epilogue",
    "I8 a in the step order with an f32 scale per row, I8 codes b with an f16 scale per (row, 128 of K), bf16 y, fp32 accumulation; the sub-sums are exact integers under 2^24, and the store is the only narrowing; no zero point, so no a_sum",
    R3D_PRIO_GEMM_FP8, cGemmQW8A8M64, r3d_rad_gemm_nt_q_w8a8_m64, nullptr, nullptr, nullptr, r3d_shape_gemm_nt_q_w8a8),

    r3d_i8_gemm::native,
    r3d_i8_gemm::halo_iq8r_m16,
    r3d_i8_gemm::halo_iq8r_tiled,
    r3d_i8_gemm::halo_i8a8_m16,
    r3d_i8_gemm::halo_i8a8_tiled,
    r3d_i8_gemm::halo_i8a8_rb8,
    r3d_i8_gemm::halo_i8a8_rb32,
    r3d_i8_gemm::container_row,
    r3d_i8_gemm::multi_m16,

    





    ROW_DEV_NOTUNE("rmsnorm_quant_fp8_bf16", "rmsnorm_quant_fp8", "quant",
    "residual add, RMS norm and the E4M3 quantiser in one pass: a 5120-element bf16 plane a token is written once and read once inside one kernel, where the pair writes it and reads it back",
    "group 128 and a multiple of 128; a workgroup a row; the residual sum is stored before the variance reads it, so the norm is over the bf16 sum, and the codes are taken over the bf16 normalised value, which out_bf16 receives",
    "bf16 x, residual, gain and optional out_bf16, fp8_e4m3 codes, f32 scales, fp32 arithmetic",
    R3D_PRIO_ONLY, cRmsQuantFp8, r3d_rad_rmsnorm_quant_fp8, nullptr, nullptr, nullptr, r3d_shape_rmsnorm_quant_fp8),

/* ------------------------------------------------------------------ r3d_sample_pre_f32.hip
 *
 * The sampler's pre-filters: one workgroup a row over the logits plane. The history stages are
 * sparse (a row's history is a few hundred tokens against a vocabulary of about 130K), so walking
 * the window rather than the row, the reference's shape, is also the fast one.
 */

/* ------------------------------------------------------------------ r3d_attn_paged_h128.hip
 *
 * Paged attention, head_dim 128, banded on q_len. The two kernels share the block walk and differ
 * in what a workgroup is: decode is one head group over 16 query rows with split-KV, prefill a
 * 16-token query tile. The walk's block bounds are per workgroup: a tile is staged once into LDS
 * and every wave consumes it, so a wave must not narrow the walk to its own query positions, or the
 * waves would stage different blocks into the same LDS.
 */
ROW_DEV_NOTUNE("attn_paged_bf16_decode", "attn_paged", "attn",
    "paged attention over a bf16 cache: one head group a workgroup, 16-token tiles, split-KV",
    "head_dim 128; q_len <= 16; two passes over the blocks -- scores are recomputed in the second so the softmax sum accumulates ascending like the reference, and a masked key is never exponentiated; the block bounds come from the workgroup's 16 rows, because the staged tile is shared",
    "bf16 q and out, bf16 cache, i32 block_table and seqused; a descale on a bf16 cache is refused",
    R3D_PRIO_ATTN_DECODE, cAttnBf16Decode, r3d_rad_attn_decode_h128, attn_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa8_wmma_bf16", "attn_paged", "attn",
    "single-sequence causal WMMA prefill with online softmax and batch fallback",
    "head_dim 128, gqa 8, block 16, full context, q_len >= 64",
    "bf16 q, kv and out, bf16 QK and f16 PV on the matrix path",
    R3D_PRIO_ATTN_PREFILL + 5, cAttnPrefillH128G8Wmma, r3dh_rad_attn_prefill_h128_gqa8_bf16,
    nullptr, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_paged_bf16_prefill", "attn_paged", "attn",
    "the same walk over a 16-token query tile, for a chunk that is wider than the decode bucket",
    "head_dim 128; q_len >= 17; a workgroup is 4 waves over 16 query rows and one KV head; the tile's idle lanes clamp to the last query row instead of reading past the q plane",
    "bf16 q and out, bf16 cache, i32 block_table and seqused",
    R3D_PRIO_ATTN_PREFILL, cAttnBf16Prefill, r3d_rad_attn_prefill_h128, nullptr, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_paged_fp8_decode", "attn_paged", "attn",
    "paged attention over an E4M3 cache, the descale riding the widening into the tile",
    "head_dim 128; q_len <= 16; a 16-code chunk is the aligned 16-byte unit -- eight codes are 8 bytes and a 16-byte load at a slot's odd half returns garbage; the descale multiplies into the f16 tile, exact for a power-of-two scale inside f16's range",
    "bf16 q and out, fp8_e4m3 cache, i32 block_table and seqused, f32 k_descale and v_descale optional (absent is scale 1.0)",
    R3D_PRIO_ATTN_DECODE, cAttnFp8Decode, r3d_rad_attn_decode_h128, attn_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_paged_fp8_prefill", "attn_paged", "attn",
    "the E4M3 cache over a 16-token query tile",
    "head_dim 128; q_len >= 17; the same staged walk as the bf16 prefill, with the codes widened as they land in the tile",
    "bf16 q and out, fp8_e4m3 cache, i32 block_table and seqused, f32 descales optional (absent is scale 1.0)",
    R3D_PRIO_ATTN_PREFILL, cAttnFp8Prefill, r3d_rad_attn_prefill_h128, nullptr, nullptr, nullptr, r3d_shape_attn_paged),

/* ------------------------------------------------------------------ r3d_attn_decode_h256.hip
 *
 * Paged split-KV decode at head_dim 256 over the int8 cache (kv_store_i8's row, 2 * head_dim + 4
 * bytes a token). Ported from libhalo's decode body; the wave-matrix tile walk is libhalo's.
 */
ROW_DEV_NOTUNE("attn_decode_h256_gqa6_i8", "attn_paged", "attn",
    "paged causal attention, split-KV (decode / speculative verify)",
    "head_dim 256, 6 queries per kv head, paged block 16, q_len*gqa <= 64 (q_len <= 10), no window; the partials are f16 and sized by the scratch hook from n_head, max_seqs and max_ctx",
    D_3,
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G6I8, r3d_rad_attn_decode_h256_i8, r3d_rad_attn_decode_h256_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),

ROW_DEV_NOTUNE("attn_decode_h256_gqa6_bs4_i4r", "attn_paged", "attn",
    "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
    "head_dim 256, 6 queries per kv head, paged block 4, q_len*gqa <= 64 (q_len <= 10), no window; the partials are f16, in the rotated basis, and sized by the scratch hook from n_head, max_seqs and max_ctx",
    "bf16 query (rotated at load), i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), bf16 out (the merge un-rotates), f16 partials",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G6Bs4I4r, r3d_rad_attn_decode_h256_gqa6_i4r, r3d_rad_attn_decode_h256_gqa6_i4r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_decode_h256_gqa6_bs4_i6r", "attn_paged", "attn",
    "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
    "head_dim 256, 6 queries per kv head, paged block 4, q_len*gqa <= 64 (q_len <= 10), no window; the partials are f16, in the rotated basis, and sized by the scratch hook from n_head, max_seqs and max_ctx",
    "bf16 query (rotated at load), i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), bf16 out (the merge un-rotates), f16 partials",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G6Bs4I6r, r3d_rad_attn_decode_h256_gqa6_i6r, r3d_rad_attn_decode_h256_gqa6_i6r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_decode_h256_gqa4_bs4_i4r", "attn_paged", "attn",
    "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
    "head_dim 256, 4 queries per kv head, paged block 4, q_len*gqa <= 64 (q_len <= 16), no window; the partials are f16, in the rotated basis, and sized by the scratch hook from n_head, max_seqs and max_ctx",
    "bf16 query (rotated at load), i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), bf16 out (the merge un-rotates), f16 partials",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G4Bs4I4r, r3d_rad_attn_decode_h256_gqa4_i4r, r3d_rad_attn_decode_h256_gqa4_i4r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_decode_h256_gqa4_bs4_i6r", "attn_paged", "attn",
    "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
    "head_dim 256, 4 queries per kv head, paged block 4, q_len*gqa <= 64 (q_len <= 16), no window; the partials are f16, in the rotated basis, and sized by the scratch hook from n_head, max_seqs and max_ctx",
    "bf16 query (rotated at load), i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), bf16 out (the merge un-rotates), f16 partials",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G4Bs4I6r, r3d_rad_attn_decode_h256_gqa4_i6r, r3d_rad_attn_decode_h256_gqa4_i6r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_decode_h256_gqa8_bs4_i4r", "attn_paged", "attn",
    "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
    "head_dim 256, 8 queries per kv head, paged block 4, q_len*gqa <= 64 (q_len <= 8), no window; the partials are f16, in the rotated basis, and sized by the scratch hook from n_head, max_seqs and max_ctx",
    "bf16 query (rotated at load), i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), bf16 out (the merge un-rotates), f16 partials",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G8Bs4I4r, r3d_rad_attn_decode_h256_gqa8_i4r, r3d_rad_attn_decode_h256_gqa8_i4r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_decode_h256_gqa12_i4r", "attn_paged", "attn",
    "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
    "head_dim 256, 12 queries per kv head, paged block 4, q_len*gqa <= 64 (q_len <= 5), no window; the partials are f16, in the rotated basis, and sized by the scratch hook from n_head, max_seqs and max_ctx",
    "bf16 query (rotated at load), i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), bf16 out (the merge un-rotates), f16 partials",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G12I4r, r3d_rad_attn_decode_h256_gqa12_i4r, r3d_rad_attn_decode_h256_gqa12_i4r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_decode_h256_gqa8_bs4_i6r", "attn_paged", "attn",
    "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
    "head_dim 256, 8 queries per kv head, paged block 4, q_len*gqa <= 64 (q_len <= 8), no window; the partials are f16, in the rotated basis, and sized by the scratch hook from n_head, max_seqs and max_ctx",
    "bf16 query (rotated at load), i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), bf16 out (the merge un-rotates), f16 partials",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G8Bs4I6r, r3d_rad_attn_decode_h256_gqa8_i6r, r3d_rad_attn_decode_h256_gqa8_i6r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_decode_h256_gqa12_i6r", "attn_paged", "attn",
    "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
    "head_dim 256, 12 queries per kv head, paged block 4, q_len*gqa <= 64 (q_len <= 5), no window; the partials are f16, in the rotated basis, and sized by the scratch hook from n_head, max_seqs and max_ctx",
    "bf16 query (rotated at load), i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), bf16 out (the merge un-rotates), f16 partials",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G12I6r, r3d_rad_attn_decode_h256_gqa12_i6r, r3d_rad_attn_decode_h256_gqa12_i6r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_bs4_i4r", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 256, 6 queries per kv head, paged block 4, varlen; the query rotated in its load, O un-rotated before the store",
    "bf16 query, i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G6Bs4I4r, r3d_rad_attn_prefill_h256_gqa6_i4r, r3d_rad_attn_prefill_h256_gqa6_i4r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_bs4_i6r", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 256, 6 queries per kv head, paged block 4, varlen; the query rotated in its load, O un-rotated before the store",
    "bf16 query, i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G6Bs4I6r, r3d_rad_attn_prefill_h256_gqa6_i6r, r3d_rad_attn_prefill_h256_gqa6_i6r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa4_bs4_i4r", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 256, 4 queries per kv head, paged block 4, varlen; the query rotated in its load, O un-rotated before the store",
    "bf16 query, i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G4Bs4I4r, r3d_rad_attn_prefill_h256_gqa4_i4r, r3d_rad_attn_prefill_h256_gqa4_i4r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa4_bs4_i6r", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 256, 4 queries per kv head, paged block 4, varlen; the query rotated in its load, O un-rotated before the store",
    "bf16 query, i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G4Bs4I6r, r3d_rad_attn_prefill_h256_gqa4_i6r, r3d_rad_attn_prefill_h256_gqa4_i6r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa8_bs4_i4r", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 256, 8 queries per kv head, paged block 4, varlen; the query rotated in its load, O un-rotated before the store",
    "bf16 query, i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G8Bs4I4r, r3d_rad_attn_prefill_h256_gqa8_i4r, r3d_rad_attn_prefill_h256_gqa8_i4r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa12_i4r", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 256, 12 queries per kv head, paged block 4, varlen; the query rotated in its load, O un-rotated before the store",
    "bf16 query, i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G12I4r, r3d_rad_attn_prefill_h256_gqa12_i4r, r3d_rad_attn_prefill_h256_gqa12_i4r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa8_bs4_i6r", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 256, 8 queries per kv head, paged block 4, varlen; the query rotated in its load, O un-rotated before the store",
    "bf16 query, i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G8Bs4I6r, r3d_rad_attn_prefill_h256_gqa8_i6r, r3d_rad_attn_prefill_h256_gqa8_i6r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa12_i6r", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 256, 12 queries per kv head, paged block 4, varlen; the query rotated in its load, O un-rotated before the store",
    "bf16 query, i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G12I6r, r3d_rad_attn_prefill_h256_gqa12_i6r, r3d_rad_attn_prefill_h256_gqa12_i6r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("qk_norm_rope_gate_kv_store_i4r", "qk_norm_rope_gate_kv_store", "attn",
    "qk_norm_rope_gate, and kv_store into a rotated-int4 paged cache from the same launch",
    "qk_norm_rope_gate's shapes, head_dim 64, 128 or 256; cache exactly [n_blocks, kv_heads, block_size, head_dim+4], one slot a row; a negative or out-of-range slot stores nothing",
    "bf16 in and out (libgeneric's qk_norm_rope_gate bytes), 4-bit K and V rotated with f16 scales, i32 slot mapping; kv_store_i4r's bytes",
    R3D_PRIO_ONLY, cQkNormRopeGateKvI4r, r3d_rad_qk_norm_rope_gate_kv_store_i4r, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("qk_norm_rope_gate_kv_store_i6r", "qk_norm_rope_gate_kv_store", "attn",
    "qk_norm_rope_gate, and kv_store into a rotated-int6 paged cache from the same launch",
    "qk_norm_rope_gate's shapes, head_dim 64, 128 or 256; cache exactly [n_blocks, kv_heads, block_size, 3*head_dim/2+4], one slot a row; a negative or out-of-range slot stores nothing",
    "bf16 in and out (libgeneric's qk_norm_rope_gate bytes), 6-bit K and V rotated with f16 scales, i32 slot mapping; kv_store_i6r's bytes",
    R3D_PRIO_ONLY, cQkNormRopeGateKvI6r, r3d_rad_qk_norm_rope_gate_kv_store_i4r, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("qk_norm_rope_gate_kv_store_streamed_i4r", "qk_norm_rope_gate_kv_store_streamed", "attn",
    "qk_norm_rope_gate, and kv_store_streamed_i4r (host mirror always, resident ring slot too) from the same launch",
    "qk_norm_rope_gate's shapes, head_dim 64, 128 or 256; cache exactly [slots, kv_heads, block_size, head_dim+4], mirror [blocks, the same row pitch], one slot a row; a negative slot stores nothing",
    "bf16 in and out (libgeneric's qk_norm_rope_gate bytes), rotated-int4 mirror and ring (kv_store_i4r's bytes), i32 slot mapping and residency map",
    R3D_PRIO_ONLY, cQkNormRopeGateKvI4r, r3d_rad_qk_norm_rope_gate_kv_store_streamed_i4r, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("qk_norm_rope_gate_kv_store_streamed_i6r", "qk_norm_rope_gate_kv_store_streamed", "attn",
    "qk_norm_rope_gate, and kv_store_streamed_i6r (host mirror always, resident ring slot too) from the same launch",
    "qk_norm_rope_gate's shapes, head_dim 64, 128 or 256; cache exactly [slots, kv_heads, block_size, 3*head_dim/2+4], mirror [blocks, the same row pitch], one slot a row; a negative slot stores nothing",
    "bf16 in and out (libgeneric's qk_norm_rope_gate bytes), rotated-int6 mirror and ring (kv_store_i6r's bytes), i32 slot mapping and residency map",
    R3D_PRIO_ONLY, cQkNormRopeGateKvI6r, r3d_rad_qk_norm_rope_gate_kv_store_streamed_i4r, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("kv_store_i4r", "kv_store", "attn",
    "rotate and quantise k and v into a paged rotated-int4 cache, two waves a token and head",
    "cache exactly [n_blocks, kv_heads, block_size, head_dim+4]; head_dim 64, 128 or 256; a negative or out-of-range slot stores nothing",
    "bf16 k / v, K and V rotated (signed Hadamard) to 4-bit midrise codes with one f16 scale each per token and head (abi/rad_kv_i4r.h, rad_kv_i4r_quant's bytes), i32 slot mapping",
    R3D_PRIO_ONLY, cKvStoreI4r, r3d_rad_kv_store_i4r, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("kv_store_i6r", "kv_store", "attn",
    "rotate and quantise k and v into a paged rotated-int6 cache, two waves a token and head",
    "cache exactly [n_blocks, kv_heads, block_size, 1.5*head_dim+4]; head_dim 64, 128 or 256; a negative or out-of-range slot stores nothing",
    "bf16 k / v, K and V rotated (signed Hadamard) to 6-bit midrise codes with one f16 scale each per token and head (abi/rad_kv_i4r.h, rad_kvr_quant's bytes), i32 slot mapping",
    R3D_PRIO_ONLY, cKvStoreI6r, r3d_rad_kv_store_i4r, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("kv_store_streamed_i4r", "kv_store_streamed", "attn",
    "kv_store_i4r into the host KV tier: the host mirror's block always, the resident ring slot too",
    "cache exactly [slots, kv_heads, block_size, head_dim+4], mirror [blocks, the same row pitch]; head_dim 64, 128 or 256; a negative slot stores nothing",
    "bf16 k / v, rotated-int4 mirror and ring (kv_store_i4r's bytes), i32 slot mapping and residency map",
    R3D_PRIO_ONLY, cKvStoreI4r, r3d_rad_kv_store_streamed_i4r, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("kv_store_streamed_i6r", "kv_store_streamed", "attn",
    "kv_store_i6r into the host KV tier: the host mirror's block always, the resident ring slot too",
    "cache exactly [slots, kv_heads, block_size, 1.5*head_dim+4], mirror [blocks, the same row pitch]; head_dim 64, 128 or 256; a negative slot stores nothing",
    "bf16 k / v, rotated-int6 mirror and ring (kv_store_i6r's bytes), i32 slot mapping and residency map",
    R3D_PRIO_ONLY, cKvStoreI6r, r3d_rad_kv_store_streamed_i4r, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_decode_h256_gqa8_i8", "attn_paged", "attn",
    "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
    "head_dim 256, 8 queries per kv head, paged block 16, q_len*gqa <= 64 (q_len <= 8), no window; the same body as attn_decode_h256_gqa6_i8 at gqa 8",
    D_3,
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G8I8, r3d_rad_attn_decode_h256_gqa8_i8, r3d_rad_attn_decode_h256_gqa8_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),

ROW_DEV_NOTUNE("attn_decode_h256_gqa12_i8", "attn_paged", "attn",
    "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
    "head_dim 256, 12 queries per kv head, paged block 4, q_len*gqa <= 64 (q_len <= 5), no window",
    D_3,
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G12I8, r3d_rad_attn_decode_h256_gqa12_i8, r3d_rad_attn_decode_h256_gqa12_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_i8", "attn_paged", "attn",
    D_5,
    "head_dim 256, 6 queries per kv head, paged block 16, varlen; libhalo's body, split-KV when the grid is small and the scratch holds the partials",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G6I8, r3d_rad_attn_prefill_h256_i8, r3d_rad_attn_prefill_h256_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa8_i8", "attn_paged", "attn",
    D_5,
    "head_dim 256, 8 queries per kv head, paged block 16, varlen; the same body as attn_prefill_h256_gqa6_i8 at gqa 8",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G8I8, r3d_rad_attn_prefill_h256_gqa8_i8, r3d_rad_attn_prefill_h256_gqa8_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa12_i8", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 256, 12 queries per kv head, paged block 4, varlen",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G12I8, r3d_rad_attn_prefill_h256_gqa12_i8, r3d_rad_attn_prefill_h256_gqa12_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa8_bf16kv", "attn_paged", "attn",
    D_5,
    "head_dim 256, 8 queries per kv head, paged block 16, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G8Bf16, r3d_rad_attn_prefill_h256_gqa8_bf16, r3d_rad_attn_prefill_h256_gqa8_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa12_bf16kv", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 256, 12 queries per kv head, paged block 4, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G12Bf16, r3d_rad_attn_prefill_h256_gqa12_bf16, r3d_rad_attn_prefill_h256_gqa12_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_decode_h256_gqa8_bf16kv", "attn_paged", "attn",
    "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
    "head_dim 256, 8 queries per kv head, paged block 16, q_len*gqa <= 64, no window",
    D_7,
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G8Bf16, r3d_rad_attn_decode_h256_gqa8_bf16, r3d_rad_attn_decode_h256_gqa8_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_decode_h256_gqa12_bf16kv", "attn_paged", "attn",
    "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
    "head_dim 256, 12 queries per kv head, paged block 4, q_len*gqa <= 64 (q_len <= 5), no window",
    D_7,
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G12Bf16, r3d_rad_attn_decode_h256_gqa12_bf16, r3d_rad_attn_decode_h256_gqa12_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_decode_h256_gqa2_i8", "attn_paged", "attn",
    "paged causal attention with a sliding window, split-KV (decode / verify)",
    D_1,
    D_3,
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256Gqa2I8, r3d_rad_attn_decode_h256_gqa2_i8, r3d_rad_attn_decode_h256_gqa2_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),

ROW_DEV_NOTUNE("attn_decode_h256_gqa2_bf16kv", "attn_paged", "attn",
    "paged causal attention with a sliding window, split-KV (decode / verify)",
    D_1,
    D_7,
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256Gqa2Bf16, r3d_rad_attn_decode_h256_gqa2_bf16, r3d_rad_attn_decode_h256_gqa2_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_qrow_decode_h256_gqa2_i8", "attn_paged_qrow", "attn",
    "paged attention reading q at its own row pitch, sliding window, split-KV (decode / verify)",
    D_1,
    "bf16 query (any row pitch, a multiple of 4), i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256Gqa2I8, r3d_rad_attn_qrow_decode_h256_gqa2_i8, r3d_rad_attn_qrow_decode_h256_gqa2_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),

ROW_DEV_NOTUNE("attn_qrow_decode_h256_gqa2_bf16kv", "attn_paged_qrow", "attn",
    "paged attention reading q at its own row pitch, sliding window, split-KV (decode / verify)",
    D_1,
    "bf16 query (any row pitch, a multiple of 4), bf16 kv cache, bf16 out, f16 partials",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256Gqa2Bf16, r3d_rad_attn_qrow_decode_h256_gqa2_bf16, r3d_rad_attn_qrow_decode_h256_gqa2_scratch, nullptr, nullptr, r3d_shape_attn_paged),

/* libhalo's windowed kernels (r3dh_attn_window.hip) under attn_paged and, with the same launches and constraints, under attn_paged_qrow (q at its own row pitch). The shape argument is the operand description: attn_paged's, or its int8-cache twin. */
#define R3D_WIN_ROW(HD, G, KVN, KVS, C, KVDOC, SH)                                                    \
{ "attn_window_h" #HD "_gqa" #G "_" #KVN, "attn_paged", "attn",                                   \
  "paged attention, any window, causal or not; split-KV with a merge where tiles are few",        \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query, " KVDOC " kv cache, bf16 out, f32 partials",                                        \
  RAD_DOMAIN_DEVICE, R3D_PRIO_ATTN_WINDOW,                                                         \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r3dh_rad_attn_window_h##HD##_gqa##G##_##KVS,                                   \
  r3dh_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr,                                                                                \
  SH },                                                                          \
{ "attn_qrow_h" #HD "_gqa" #G "_" #KVN, "attn_paged_qrow", "attn",                                \
  "paged attention reading q at its own row pitch, any window, causal or not",                    \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query (any row pitch), " KVDOC " kv cache, bf16 out, f32 partials",                        \
  RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY,                                                                \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r3dh_rad_attn_window_h##HD##_gqa##G##_##KVS,                                   \
  r3dh_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr, SH },
R3D_WIN_ROW(128, 8, bf16kv, bf16, cWinH128G8Bf16, "bf16", r3d_shape_attn_paged)
R3D_WIN_ROW(128, 8, i8kv, i8, cWinH128G8I8, "int8 (an f16 scale of K and of V per token and head)", r3d_shape_attn_paged_i8)
R3D_WIN_ROW(256, 2, bf16kv, bf16, cWinH256G2Bf16, "bf16", r3d_shape_attn_paged)
R3D_WIN_ROW(256, 2, i8kv, i8, cWinH256G2I8, "int8 (an f16 scale of K and of V per token and head)", r3d_shape_attn_paged_i8)
R3D_WIN_ROW(512, 8, bf16kv, bf16, cWinH512G8Bf16, "bf16", r3d_shape_attn_paged)
R3D_WIN_ROW(512, 8, i8kv, i8, cWinH512G8I8, "int8 (an f16 scale of K and of V per token and head)", r3d_shape_attn_paged_i8)
#undef R3D_WIN_ROW

/* The plain attn_window half of libhalo's window lattice (halo_rows.cpp's HALO_WIN_ROW plain half)
 * at the geometries the qrow lattice below already serves: the window kernels of
 * r3dh_attn_window.hip landed with the qrow rows' entries (R3DH_WIN_DEF / DEF2 -- Muse Glimmer's
 * 32-over-2 sliding layers at h128 gqa 16, the Gemma 4 12B's full layers at h512 gqa 16, and the
 * rest of the lattice), and the plain rows were left to this wave, as the R3D_QROW_ROW comment
 * states. Same launches, constraints and operand descriptions as the macro above's plain half; the
 * qrow twin is not repeated here. */
#define R3D_WIN_PLAIN_ROW(HD, G, KVN, KVS, C, KVDOC, SH)                                             \
{ "attn_window_h" #HD "_gqa" #G "_" #KVN, "attn_paged", "attn",                                   \
  "paged attention, any window, causal or not; split-KV with a merge where tiles are few",        \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query, " KVDOC " kv cache, bf16 out, f32 partials",                                        \
  RAD_DOMAIN_DEVICE, R3D_PRIO_ATTN_WINDOW,                                                         \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r3dh_rad_attn_window_h##HD##_gqa##G##_##KVS,                                   \
  r3dh_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr,                                                                                \
  SH },
R3D_WIN_PLAIN_ROW(128, 16, bf16kv, bf16, cWinH128G16Bf16, "bf16", r3d_shape_attn_paged)
R3D_WIN_PLAIN_ROW(128, 16, i8kv, i8, cWinH128G16I8, "int8 (an f16 scale of K and of V per token and head)", r3d_shape_attn_paged_i8)
R3D_WIN_PLAIN_ROW(256, 1, bf16kv, bf16, cWinH256G1Bf16, "bf16", r3d_shape_attn_paged)
R3D_WIN_PLAIN_ROW(256, 1, i8kv, i8, cWinH256G1I8, "int8 (an f16 scale of K and of V per token and head)", r3d_shape_attn_paged_i8)
R3D_WIN_PLAIN_ROW(256, 4, bf16kv, bf16, cWinH256G4Bf16, "bf16", r3d_shape_attn_paged)
R3D_WIN_PLAIN_ROW(256, 4, i8kv, i8, cWinH256G4I8, "int8 (an f16 scale of K and of V per token and head)", r3d_shape_attn_paged_i8)
R3D_WIN_PLAIN_ROW(512, 1, bf16kv, bf16, cWinH512G1Bf16, "bf16", r3d_shape_attn_paged)
R3D_WIN_PLAIN_ROW(512, 1, i8kv, i8, cWinH512G1I8, "int8 (an f16 scale of K and of V per token and head)", r3d_shape_attn_paged_i8)
R3D_WIN_PLAIN_ROW(512, 2, bf16kv, bf16, cWinH512G2Bf16, "bf16", r3d_shape_attn_paged)
R3D_WIN_PLAIN_ROW(512, 2, i8kv, i8, cWinH512G2I8, "int8 (an f16 scale of K and of V per token and head)", r3d_shape_attn_paged_i8)
R3D_WIN_PLAIN_ROW(512, 4, bf16kv, bf16, cWinH512G4Bf16, "bf16", r3d_shape_attn_paged)
R3D_WIN_PLAIN_ROW(512, 4, i8kv, i8, cWinH512G4I8, "int8 (an f16 scale of K and of V per token and head)", r3d_shape_attn_paged_i8)
R3D_WIN_PLAIN_ROW(512, 16, bf16kv, bf16, cWinH512G16Bf16, "bf16", r3d_shape_attn_paged)
R3D_WIN_PLAIN_ROW(512, 16, i8kv, i8, cWinH512G16I8, "int8 (an f16 scale of K and of V per token and head)", r3d_shape_attn_paged_i8)
#undef R3D_WIN_PLAIN_ROW

/* The tree verify: the same two h256 gqa2 launches with TREE, reading spec_parent (operand 8) and
 * masking each row to itself and its ancestors. q at its own row pitch. */
ROW_DEV_NOTUNE("attn_qrow_tree_h256_gqa2_i8", "attn_paged_qrow_tree", "attn",
    "paged attention over a tree verify, q at its own row pitch, any window",
    "head_dim 256, 2 queries per kv head, paged block 16, causal, q_len*gqa <= 64",
    "bf16 query (any row pitch), int8 (an f16 scale of K and of V per token and head) kv cache, i32 spec_parent, bf16 out, f32 partials",
    R3D_PRIO_ONLY, cWinTreeH256G2I8, r3dh_rad_attn_window_tree_h256_gqa2_i8, r3dh_rad_attn_window_h256_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8_tree),
ROW_DEV_NOTUNE("attn_qrow_tree_h256_gqa2_bf16kv", "attn_paged_qrow_tree", "attn",
    "paged attention over a tree verify, q at its own row pitch, any window",
    "head_dim 256, 2 queries per kv head, paged block 16, causal, q_len*gqa <= 64",
    "bf16 query (any row pitch), bf16 kv cache, i32 spec_parent, bf16 out, f32 partials",
    R3D_PRIO_ONLY, cWinTreeH256G2Bf16, r3dh_rad_attn_window_tree_h256_gqa2_bf16, r3dh_rad_attn_window_h256_scratch, nullptr, nullptr, r3d_shape_attn_paged_tree),


/* attn_paged_rel rows: the short gqa 3 pair first, as libr4d orders them -- a block drafter's
 * verify (q_len <= 8) is banded tighter than the plain gqa 3 row. */
#define R3D_REL_ROW(G, KVN, KVS, C, KVDOC)                                                        \
{ "attn_rel_h128_gqa" #G "_" #KVN, "attn_paged_rel", "attn",                                      \
  "paged attention with a relative-position bias and a sink logit per row; a workgroup a (row, "  \
  "head) pair, one thread a dimension",                                                            \
  "head_dim 128, " #G " queries per kv head, paged block 16, any q_len, varlen, any window",      \
  "bf16 query, bf16 r, rel_proj and sinks, " KVDOC " kv cache, bf16 out, f32 math",               \
  RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY,                                                               \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r3dh_rad_attn_rel_h128_##KVS, r3dh_rad_attn_rel_scratch, nullptr, nullptr,    \
  r3d_shape_attn_paged_rel, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },
R3D_REL_ROW(3, bf16kv_short, bf16kv, cRelG3ShortBf16, "bf16")
R3D_REL_ROW(3, i8kv_short, i8kv, cRelG3ShortI8, "int8 (an f16 scale of K and of V per token and head)")
R3D_REL_ROW(1, bf16kv, bf16kv, cRelG1Bf16, "bf16")
R3D_REL_ROW(1, i8kv, i8kv, cRelG1I8, "int8 (an f16 scale of K and of V per token and head)")
R3D_REL_ROW(2, bf16kv, bf16kv, cRelG2Bf16, "bf16")
R3D_REL_ROW(2, i8kv, i8kv, cRelG2I8, "int8 (an f16 scale of K and of V per token and head)")
R3D_REL_ROW(3, bf16kv, bf16kv, cRelG3Bf16, "bf16")
R3D_REL_ROW(3, i8kv, i8kv, cRelG3I8, "int8 (an f16 scale of K and of V per token and head)")
R3D_REL_ROW(4, bf16kv, bf16kv, cRelG4Bf16, "bf16")
R3D_REL_ROW(4, i8kv, i8kv, cRelG4I8, "int8 (an f16 scale of K and of V per token and head)")
R3D_REL_ROW(8, bf16kv, bf16kv, cRelG8Bf16, "bf16")
R3D_REL_ROW(8, i8kv, i8kv, cRelG8I8, "int8 (an f16 scale of K and of V per token and head)")
#undef R3D_REL_ROW
/* libhalo's qrow_tree lattice at the rest of its geometries (HALO_WIN_TREE_PAIR, the E4M3 leg
 * dropped): the same window kernel with TREE, one verify block at most. */
#define R3D_QROW_TREE_ROW(HD, G, KVN, KVS, C, KVDOC, SH)                                          \
{ "attn_qrow_tree_h" #HD "_gqa" #G "_" #KVN, "attn_paged_qrow_tree", "attn",                       \
  "paged attention over a tree verify, q at its own row pitch, any window",                        \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, causal, q_len*gqa <= 64",         \
  "bf16 query (any row pitch), " KVDOC " kv cache, i32 spec_parent, bf16 out, f32 partials",       \
  RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY,                                                                \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r3dh_rad_attn_window_tree_h##HD##_gqa##G##_##KVS,                              \
  r3dh_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr, SH },
#define R3D_QROW_TREE_PAIR(HD, GQ)                                                                \
    R3D_QROW_TREE_ROW(HD, GQ, bf16kv, bf16, cWinTreeH##HD##G##GQ##Bf16, "bf16",                    \
                      r3d_shape_attn_paged_tree)                                                  \
    R3D_QROW_TREE_ROW(HD, GQ, i8kv, i8, cWinTreeH##HD##G##GQ##I8,                                  \
                      "int8 (an f16 scale of K and of V per token and head)",                      \
                      r3d_shape_attn_paged_i8_tree)
R3D_QROW_TREE_PAIR(256, 1) R3D_QROW_TREE_PAIR(256, 4) R3D_QROW_TREE_PAIR(256, 8)
R3D_QROW_TREE_PAIR(512, 1) R3D_QROW_TREE_PAIR(512, 2) R3D_QROW_TREE_PAIR(512, 4)
R3D_QROW_TREE_PAIR(512, 8)
#undef R3D_QROW_TREE_PAIR
#undef R3D_QROW_TREE_ROW

/* The qrow half of libhalo's window lattice (halo_rows.cpp's HALO_WIN_ROW, the E4M3 leg dropped):
 * the window kernels of r3dh_attn_window.hip under attn_paged_qrow alone, q at its own row pitch.
 * The plain attn_window rows for these geometries are libhalo's attn_paged rows, left to a later
 * wave; the two geometries r3d already serves -- h256 gqa 2 and h512 gqa 8 -- are not repeated. */
#define R3D_QROW_ROW(HD, G, KVN, KVS, C, KVDOC, SH)                                               \
{ "attn_qrow_h" #HD "_gqa" #G "_" #KVN, "attn_paged_qrow", "attn",                                \
  "paged attention reading q at its own row pitch, any window, causal or not",                    \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query (any row pitch), " KVDOC " kv cache, bf16 out, f32 partials",                        \
  RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY,                                                                \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r3dh_rad_attn_window_h##HD##_gqa##G##_##KVS,                                   \
  r3dh_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr, SH },
#define R3D_QROW_PAIR(HD, GQ)                                                                      \
    R3D_QROW_ROW(HD, GQ, bf16kv, bf16, cWinH##HD##G##GQ##Bf16, "bf16", r3d_shape_attn_paged)      \
    R3D_QROW_ROW(HD, GQ, i8kv, i8, cWinH##HD##G##GQ##I8,                                           \
                 "int8 (an f16 scale of K and of V per token and head)", r3d_shape_attn_paged_i8)
R3D_QROW_PAIR(128, 1) R3D_QROW_PAIR(128, 4) R3D_QROW_PAIR(128, 16)
R3D_QROW_PAIR(256, 1) R3D_QROW_PAIR(256, 4) R3D_QROW_PAIR(256, 8)
R3D_QROW_PAIR(512, 1) R3D_QROW_PAIR(512, 2) R3D_QROW_PAIR(512, 4) R3D_QROW_PAIR(512, 16)
#undef R3D_QROW_PAIR
#undef R3D_QROW_ROW

/* libhalo's ahead rows (halo_rows.cpp's HALO_WIN_AHEAD_ROW, the E4M3 leg dropped): the window
 * kernels with FWD, a non-causal window over the keys behind only, at h256. The qrow form follows
 * in the next commit; both read the same launches, q at the tensor's own row pitch. */
#define R3D_AHEAD_ROW(HD, G, KVN, KVS, C, KVDOC, SH)                                              \
{ "attn_ahead_h" #HD "_gqa" #G "_" #KVN, "attn_paged_ahead", "attn",                              \
  "paged attention, non-causal, a window over the keys behind only",                              \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query, " KVDOC " kv cache, bf16 out, f32 partials",                                        \
  RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY,                                                                \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r3dh_rad_attn_window_ahead_h##HD##_gqa##G##_##KVS,                             \
  r3dh_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr, SH },
#define R3D_AHEAD_PAIR(GQ)                                                                         \
    R3D_AHEAD_ROW(256, GQ, bf16kv, bf16, cWinAheadH256G##GQ##Bf16, "bf16", r3d_shape_attn_paged)  \
    R3D_AHEAD_ROW(256, GQ, i8kv, i8, cWinAheadH256G##GQ##I8,                                       \
                  "int8 (an f16 scale of K and of V per token and head)",                          \
                  r3d_shape_attn_paged_i8)
R3D_AHEAD_PAIR(1) R3D_AHEAD_PAIR(2) R3D_AHEAD_PAIR(4) R3D_AHEAD_PAIR(8)
#undef R3D_AHEAD_PAIR
#undef R3D_AHEAD_ROW

/* ...and the same FWD launches under attn_paged_qrow_ahead, q at its own row pitch. */
#define R3D_QROW_AHEAD_ROW(HD, G, KVN, KVS, C, KVDOC, SH)                                         \
{ "attn_qrow_ahead_h" #HD "_gqa" #G "_" #KVN, "attn_paged_qrow_ahead", "attn",                     \
  "paged attention reading q at its own row pitch, non-causal, a window over the keys behind only", \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query (any row pitch), " KVDOC " kv cache, bf16 out, f32 partials",                        \
  RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY,                                                                \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r3dh_rad_attn_window_ahead_h##HD##_gqa##G##_##KVS,                             \
  r3dh_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr, SH },
#define R3D_QROW_AHEAD_PAIR(GQ)                                                                    \
    R3D_QROW_AHEAD_ROW(256, GQ, bf16kv, bf16, cWinAheadH256G##GQ##Bf16, "bf16",                    \
                       r3d_shape_attn_paged)                                                      \
    R3D_QROW_AHEAD_ROW(256, GQ, i8kv, i8, cWinAheadH256G##GQ##I8,                                  \
                       "int8 (an f16 scale of K and of V per token and head)",                     \
                       r3d_shape_attn_paged_i8)
R3D_QROW_AHEAD_PAIR(1) R3D_QROW_AHEAD_PAIR(2) R3D_QROW_AHEAD_PAIR(4) R3D_QROW_AHEAD_PAIR(8)
#undef R3D_QROW_AHEAD_PAIR
#undef R3D_QROW_AHEAD_ROW
/* The windowed family's rows (worker D's port): the windowed h256 gqa 8 pair (attn_paged only --
 * the qrow twin is the qrow lattice's), the sink, the rel and the anchor rows. */
#define R3D_WIN_PAGED_ROW(HD, G, KVN, KVS, C, KVDOC, SH)                                          \
{ "attn_window_h" #HD "_gqa" #G "_" #KVN, "attn_paged", "attn",                                   \
  "paged attention, any window, causal or not; split-KV with a merge where tiles are few",        \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query, " KVDOC " kv cache, bf16 out, f32 partials",                                        \
  RAD_DOMAIN_DEVICE, R3D_PRIO_ATTN_WINDOW,                                                         \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r3dh_rad_attn_window_h##HD##_gqa##G##_##KVS,                                   \
  r3dh_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr,                                                                                \
  SH },
R3D_WIN_PAGED_ROW(256, 8, bf16kv, bf16, cWinH256G8Bf16, "bf16", r3d_shape_attn_paged)
R3D_WIN_PAGED_ROW(256, 8, i8kv, i8, cWinH256G8I8, "int8 (an f16 scale of K and of V per token and head)", r3d_shape_attn_paged_i8)
#undef R3D_WIN_PAGED_ROW

/* attn_paged_sink: the windowed kernels with the sink folded in (LiLiCorr's drafter, h128 at gqa
 * 16 to TP 2, gqa 8 at TP 4). */
#define R3D_WINSINK_ROW(HD, G, KVN, KVS, C, KVDOC)                                                \
{ "attn_window_sink_h" #HD "_gqa" #G "_" #KVN, "attn_paged_sink", "attn",                         \
  "paged attention with a sink logit a head, any window, causal or not; split-KV with a merge",   \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query, " KVDOC " kv cache, f32 sinks, bf16 out, f32 partials",                            \
  RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY,                                                               \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r3dh_rad_attn_window_sink_h##HD##_gqa##G##_##KVS,                             \
  r3dh_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr,                                                                                \
  r3d_shape_attn_paged_sink },
R3D_WINSINK_ROW(64, 8, bf16kv, bf16, cWinH64G8Bf16, "bf16")
R3D_WINSINK_ROW(64, 8, i8kv, i8, cWinH64G8I8, "int8 (an f16 scale of K and of V per token and head)")
R3D_WINSINK_ROW(128, 8, bf16kv, bf16, cSinkH128G8Bf16, "bf16")
R3D_WINSINK_ROW(128, 8, i8kv, i8, cSinkH128G8I8, "int8 (an f16 scale of K and of V per token and head)")
R3D_WINSINK_ROW(128, 16, bf16kv, bf16, cWinH128G16Bf16, "bf16")
R3D_WINSINK_ROW(128, 16, i8kv, i8, cWinH128G16I8, "int8 (an f16 scale of K and of V per token and head)")
#undef R3D_WINSINK_ROW

/* DSpark's shared-anchor mask is intentionally a distinct op/kernel family, not an accepted
 * `window` variation of attn_paged's per-query visibility. Its base/upper key bounds are tied to
 * the sequence's first query row. */
#define R3D_ANCHOR_ROW(HD, G, KVN, KVS, C, KVDOC, SH)                                             \
{ "attn_anchor_window_h" #HD "_gqa" #G "_" #KVN, "attn_paged_anchor_window", "attn",              \
  "paged attention with the first query row as the shared sliding-window anchor",                 \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query, " KVDOC " kv cache, bf16 out, f32 partials",                                        \
  RAD_DOMAIN_DEVICE, R3D_PRIO_ATTN_WINDOW,                                                         \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r3dh_rad_attn_anchor_window_h##HD##_gqa##G##_##KVS,                           \
  r3dh_rad_attn_window_h##HD##_scratch, nullptr, nullptr, SH },
#define R3D_ANCHOR_PAIR(HD, GQ)                                                                   \
    R3D_ANCHOR_ROW(HD, GQ, bf16kv, bf16kv, cAnchorH##HD##G##GQ##Bf16, "bf16", r3d_shape_attn_paged) \
    R3D_ANCHOR_ROW(HD, GQ, i8kv, i8kv, cAnchorH##HD##G##GQ##I8, "int8 (an f16 scale of K and of V per token and head)", r3d_shape_attn_paged_i8)
R3D_ANCHOR_PAIR(128, 1)
/* Inkling 2's DSpark drafter (libr4d-only until this port): RowsG gives gqa 3 its 24 rows. */
R3D_ANCHOR_PAIR(128, 3)
R3D_ANCHOR_PAIR(256, 1) R3D_ANCHOR_PAIR(256, 2) R3D_ANCHOR_PAIR(256, 4) R3D_ANCHOR_PAIR(256, 8)
R3D_ANCHOR_PAIR(512, 1) R3D_ANCHOR_PAIR(512, 2) R3D_ANCHOR_PAIR(512, 4) R3D_ANCHOR_PAIR(512, 8)
#undef R3D_ANCHOR_PAIR
#undef R3D_ANCHOR_ROW


/* Head_dim 128 at gqa 8 under attn_paged_qrow (cAttnQrowH128G8Bf16 says why): the gqa-4 decode
 * kernel with each kv head mapped onto two query groups, q at its own row pitch -- libhalo's
 * halo_rad_attn_qrow_h128_gqa8_* (halo_attn_paged_h128_gqa4.hip). */
ROW_DEV_NOTUNE("attn_qrow_h128_gqa8_rep2_bf16kv", "attn_paged_qrow", "attn",
    "paged attention, any window, causal or not, split-KV (draft block); q at any row pitch",
    "head_dim 128, 8 queries per kv head as two groups of 4 a kv head, paged block 16, q_len <= 16",
    "bf16 query (any row pitch, a multiple of 4), bf16 kv cache, bf16 out, f16 partials",
    R3D_PRIO_ATTN_DECODE, cAttnQrowH128G8Bf16, r3d_rad_attn_qrow_h128_gqa8_bf16, r3d_rad_attn_qrow_h128_gqa8_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_qrow_h128_gqa8_rep2_i8", "attn_paged_qrow", "attn",
    "paged attention, any window, causal or not, split-KV (draft block); q at any row pitch",
    "head_dim 128, 8 queries per kv head as two groups of 4 a kv head, paged block 16, q_len <= 16",
    "bf16 query (any row pitch, a multiple of 4), i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
    R3D_PRIO_ATTN_DECODE, cAttnQrowH128G8I8, r3d_rad_attn_qrow_h128_gqa8_i8, r3d_rad_attn_qrow_h128_gqa8_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),
ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_bf16kv", "attn_paged", "attn",
    D_5,
    "head_dim 256, 6 queries per kv head, paged block 16, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G6Bf16, r3d_rad_attn_prefill_h256_bf16, r3d_rad_attn_prefill_h256_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_decode_h256_gqa6_bf16kv", "attn_paged", "attn",
    "paged causal attention, split-KV (decode / speculative verify)",
    "head_dim 256, 6 queries per kv head, paged block 16, q_len*gqa <= 64",
    D_7,
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G6Bf16, r3d_rad_attn_decode_h256_bf16, r3d_rad_attn_decode_h256_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged),

/* The same decode under attn_paged_tree (O_TREE instances): a tree verify's mask read from
 * spec_parent (operand 8), dense q, over a tree verify, up to 16 rows a sequence, causal only. The
 * partials are the plain decode's. */
ROW_DEV_NOTUNE("attn_tree_decode_h256_gqa6_i8", "attn_paged_tree", "attn",
    "paged causal attention over a tree verify (attn_paged_tree), split-KV",
    "head_dim 256, 6 queries per kv head, paged block 16, q_len <= 10 (q_len*gqa <= 64), over a tree verify, up to 16 rows a sequence, causal only",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), i32 spec_parent, bf16 out, f16 partials",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G6I8, r3d_rad_attn_tree_decode_h256_i8, r3d_rad_attn_tree_decode_h256_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8_tree),

ROW_DEV_NOTUNE("attn_tree_decode_h256_gqa6_bf16kv", "attn_paged_tree", "attn",
    "paged causal attention over a tree verify (attn_paged_tree), split-KV",
    "head_dim 256, 6 queries per kv head, paged block 16, q_len <= 10 (q_len*gqa <= 64), over a tree verify, up to 16 rows a sequence, causal only",
    "bf16 query, bf16 kv cache, i32 spec_parent, bf16 out, f16 partials",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G6Bf16, r3d_rad_attn_tree_decode_h256_bf16, r3d_rad_attn_tree_decode_h256_scratch, nullptr, nullptr, r3d_shape_attn_paged_tree),

ROW_DEV_NOTUNE("attn_decode_h128_gqa4_bf16kv", "attn_paged", "attn",
    "paged causal attention with a sliding window, split-KV (decode / draft block)",
    "head_dim 128, 4 queries per kv head, paged block 16, q_len*gqa <= 64, window taken from the launch argument (0 = full attention)",
    D_7,
    R3D_PRIO_ATTN_DECODE + 5, cAttnDecodeH128G4Bf16, r3d_rad_attn_decode_h128_gqa4_bf16, r3d_rad_attn_decode_h128_gqa4_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_decode_h128_gqa4_i8", "attn_paged", "attn",
    "paged causal attention with a sliding window, split-KV (decode / draft block)",
    "head_dim 128, 4 queries per kv head, paged block 16, q_len*gqa <= 64, window taken from the launch argument (0 = full attention)",
    D_3,
    R3D_PRIO_ATTN_DECODE + 5, cAttnDecodeH128G4I8, r3d_rad_attn_decode_h128_gqa4_i8, r3d_rad_attn_decode_h128_gqa4_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),

ROW_DEV_NOTUNE("attn_decode_h128_gqa8w_i8", "attn_paged", "attn",
    "paged causal attention with a sliding window, split-KV (decode / draft block)",
    "head_dim 128, 8 queries per kv head, paged block 16, 1 to 8 query positions, positive window",
    D_3,
    R3D_PRIO_ATTN_DECODE + 5, cAttnDecodeH128G8I8, r3d_rad_attn_decode_h128_gqa8_i8, r3d_rad_attn_decode_h128_gqa8_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),


/* The h128 lattice remainder (libhalo's gqa-7 and gqa-16 units, halo_attn_paged_h128_gqa7.hip /
 * _gqa16.hip): the split-KV decode body and the query-tiled prefill body at the two ratios the
 * generic h128 kernel's wave split (a shift over {1,2,4,8}) does not take -- the decode body is
 * generic in the ratio (its row mapping divides), the verify width being the body's MAXR over it
 * (63 at gqa 7, 128 at gqa 16), and the prefill block width 384 / ratio query positions (the gqa
 * 7 unit runs 21 warps, 7 dividing neither 384 nor 64). Nanbeige4.3-33B's 56 over 8 and
 * Nemotron-H's 32 over 2. */
ROW_DEV_NOTUNE("attn_decode_h128_gqa7_bf16kv", "attn_paged", "attn",
    "paged causal attention, split-KV (decode / draft block)",
    "head_dim 128, 7 queries per kv head, paged block 16, q_len*gqa <= 63, no window",
    "bf16 query, bf16 kv cache, bf16 out, f32 partials",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH128G7Bf16, r3d_rad_attn_decode_h128_gqa7_bf16, r3d_rad_attn_decode_h128_gqa7_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_decode_h128_gqa7_i8", "attn_paged", "attn",
    "paged causal attention, split-KV (decode / draft block)",
    "head_dim 128, 7 queries per kv head, paged block 16, q_len*gqa <= 63, no window",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f32 partials",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH128G7I8, r3d_rad_attn_decode_h128_gqa7_i8, r3d_rad_attn_decode_h128_gqa7_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),

ROW_DEV_NOTUNE("attn_decode_h128_gqa16_bf16kv", "attn_paged", "attn",
    "paged causal attention, split-KV (decode / draft block)",
    "head_dim 128, 16 queries per kv head, paged block 16, q_len*gqa <= 128, no window",
    "bf16 query, bf16 kv cache, bf16 out, f32 partials",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH128G16Bf16, r3d_rad_attn_decode_h128_gqa16_bf16, r3d_rad_attn_decode_h128_gqa16_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_decode_h128_gqa16_i8", "attn_paged", "attn",
    "paged causal attention, split-KV (decode / draft block)",
    "head_dim 128, 16 queries per kv head, paged block 16, q_len*gqa <= 128, no window",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f32 partials",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH128G16I8, r3d_rad_attn_decode_h128_gqa16_i8, r3d_rad_attn_decode_h128_gqa16_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa7_bf16kv", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 128, 7 queries per kv head, paged block 16, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH128G7Bf16, r3d_rad_attn_prefill_h128_gqa7_bf16, r3d_rad_attn_prefill_h128_gqa7_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa7_i8", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 128, 7 queries per kv head, paged block 16, varlen",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH128G7I8, r3d_rad_attn_prefill_h128_gqa7_i8, r3d_rad_attn_prefill_h128_gqa7_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa16_bf16kv", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 128, 16 queries per kv head, paged block 16, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH128G16Bf16, r3d_rad_attn_prefill_h128_gqa16_bf16, r3d_rad_attn_prefill_h128_gqa16_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa16_i8", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 128, 16 queries per kv head, paged block 16, varlen",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH128G16I8, r3d_rad_attn_prefill_h128_gqa16_i8, r3d_rad_attn_prefill_h128_gqa16_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),


ROW_DEV_NOTUNE("attn_decode_ghq_h256_gqa6_bs4_i4r", "attn_paged_gate_had_quant", "attn",
    "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
    "attn_decode_h256_gqa6_bs4_i4r's geometry; gate_had_quant_i8g over the merged (token, head) rows, after the merge un-rotates them: sigmoid only, group 128",
    "bf16 query, i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGhqH256G6Bs4I4r, r3d_rad_attn_decode_ghq_h256_gqa6_i4r, r3d_rad_attn_decode_ghq_h256_gqa6_i4r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_decode_ghq_h256_gqa6_bs4_i6r", "attn_paged_gate_had_quant", "attn",
    "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
    "attn_decode_h256_gqa6_bs4_i6r's geometry; gate_had_quant_i8g over the merged (token, head) rows, after the merge un-rotates them: sigmoid only, group 128",
    "bf16 query, i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGhqH256G6Bs4I6r, r3d_rad_attn_decode_ghq_h256_gqa6_i6r, r3d_rad_attn_decode_ghq_h256_gqa6_i6r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_decode_ghq_h256_gqa4_bs4_i4r", "attn_paged_gate_had_quant", "attn",
    "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
    "attn_decode_h256_gqa4_bs4_i4r's geometry; gate_had_quant_i8g over the merged (token, head) rows, after the merge un-rotates them: sigmoid only, group 128",
    "bf16 query, i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGhqH256G4Bs4I4r, r3d_rad_attn_decode_ghq_h256_gqa4_i4r, r3d_rad_attn_decode_ghq_h256_gqa4_i4r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_decode_ghq_h256_gqa4_bs4_i6r", "attn_paged_gate_had_quant", "attn",
    "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
    "attn_decode_h256_gqa4_bs4_i6r's geometry; gate_had_quant_i8g over the merged (token, head) rows, after the merge un-rotates them: sigmoid only, group 128",
    "bf16 query, i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGhqH256G4Bs4I6r, r3d_rad_attn_decode_ghq_h256_gqa4_i6r, r3d_rad_attn_decode_ghq_h256_gqa4_i6r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_decode_ghq_h256_gqa8_bs4_i4r", "attn_paged_gate_had_quant", "attn",
    "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
    "attn_decode_h256_gqa8_bs4_i4r's geometry; gate_had_quant_i8g over the merged (token, head) rows, after the merge un-rotates them: sigmoid only, group 128",
    "bf16 query, i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGhqH256G8Bs4I4r, r3d_rad_attn_decode_ghq_h256_gqa8_i4r, r3d_rad_attn_decode_ghq_h256_gqa8_i4r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_decode_ghq_h256_gqa12_i4r", "attn_paged_gate_had_quant", "attn",
    "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
    "attn_decode_h256_gqa12_i4r's geometry; gate_had_quant_i8g over the merged (token, head) rows, after the merge un-rotates them: sigmoid only, group 128",
    "bf16 query, i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGhqH256G12I4r, r3d_rad_attn_decode_ghq_h256_gqa12_i4r, r3d_rad_attn_decode_ghq_h256_gqa12_i4r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_decode_ghq_h256_gqa8_bs4_i6r", "attn_paged_gate_had_quant", "attn",
    "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
    "attn_decode_h256_gqa8_bs4_i6r's geometry; gate_had_quant_i8g over the merged (token, head) rows, after the merge un-rotates them: sigmoid only, group 128",
    "bf16 query, i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGhqH256G8Bs4I6r, r3d_rad_attn_decode_ghq_h256_gqa8_i6r, r3d_rad_attn_decode_ghq_h256_gqa8_i6r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_decode_ghq_h256_gqa12_i6r", "attn_paged_gate_had_quant", "attn",
    "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
    "attn_decode_h256_gqa12_i6r's geometry; gate_had_quant_i8g over the merged (token, head) rows, after the merge un-rotates them: sigmoid only, group 128",
    "bf16 query, i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGhqH256G12I6r, r3d_rad_attn_decode_ghq_h256_gqa12_i6r, r3d_rad_attn_decode_ghq_h256_gqa12_i6r_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_decode_ghq_h256_gqa6_i8", "attn_paged_gate_had_quant", "attn",
    "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
    "attn_decode_h256_gqa6_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGhqH256G6I8, r3d_rad_attn_decode_ghq_h256_gqa6_i8, r3d_rad_attn_decode_ghq_h256_gqa6_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_ghq_i8),

ROW_DEV_NOTUNE("attn_decode_ghq_h256_gqa8_i8", "attn_paged_gate_had_quant", "attn",
    "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
    "attn_decode_h256_gqa8_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGhqH256G8I8, r3d_rad_attn_decode_ghq_h256_gqa8_i8, r3d_rad_attn_decode_ghq_h256_gqa8_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_ghq_i8),

ROW_DEV_NOTUNE("attn_decode_ghq_h256_gqa12_i8", "attn_paged_gate_had_quant", "attn",
    "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
    "attn_decode_h256_gqa12_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G12I8, r3d_rad_attn_decode_ghq_h256_gqa12_i8, r3d_rad_attn_decode_ghq_h256_gqa12_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_ghq_i8),

ROW_DEV_NOTUNE("attn_decode_ghq_h256_gqa12_bf16kv", "attn_paged_gate_had_quant", "attn",
    "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
    "attn_decode_h256_gqa12_bf16kv's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, bf16 kv cache, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G12Bf16, r3d_rad_attn_decode_ghq_h256_gqa12_bf16, r3d_rad_attn_decode_ghq_h256_gqa12_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged_ghq_bf16),

ROW_DEV_NOTUNE("attn_decode_h256_gqa8_bs4_i8", "attn_paged", "attn",
    "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
    "head_dim 256, 8 queries per kv head, paged block 4, q_len*gqa <= 64 (q_len <= 8), no window",
    D_3,
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G8Bs4I8, r3d_rad_attn_decode_h256_gqa8_bs4_i8, r3d_rad_attn_decode_h256_gqa8_bs4_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa8_bs4_i8", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 256, 8 queries per kv head, paged block 4, varlen",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G8Bs4I8, r3d_rad_attn_prefill_h256_gqa8_bs4_i8, r3d_rad_attn_prefill_h256_gqa8_bs4_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa8_bs4_bf16kv", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 256, 8 queries per kv head, paged block 4, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G8Bs4Bf16, r3d_rad_attn_prefill_h256_gqa8_bs4_bf16, r3d_rad_attn_prefill_h256_gqa8_bs4_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_decode_h256_gqa8_bs4_bf16kv", "attn_paged", "attn",
    "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
    "head_dim 256, 8 queries per kv head, paged block 4, q_len*gqa <= 64 (q_len <= 8), no window",
    D_7,
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G8Bs4Bf16, r3d_rad_attn_decode_h256_gqa8_bs4_bf16, r3d_rad_attn_decode_h256_gqa8_bs4_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_decode_ghq_h256_gqa8_bs4_i8", "attn_paged_gate_had_quant", "attn",
    "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
    "attn_decode_h256_gqa8_bs4_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G8Bs4I8, r3d_rad_attn_decode_ghq_h256_gqa8_bs4_i8, r3d_rad_attn_decode_ghq_h256_gqa8_bs4_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_ghq_i8),

ROW_DEV_NOTUNE("attn_decode_ghq_h256_gqa8_bs4_bf16kv", "attn_paged_gate_had_quant", "attn",
    "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
    "attn_decode_h256_gqa8_bs4_bf16kv's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, bf16 kv cache, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G8Bs4Bf16, r3d_rad_attn_decode_ghq_h256_gqa8_bs4_bf16, r3d_rad_attn_decode_ghq_h256_gqa8_bs4_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged_ghq_bf16),

/* The QSA indexer's score. One workgroup per query, one wave per block: a lane owns n/32 consecutive
 * dims of the query heads and the block key, so a head's dot product is one wave reduction and the
 * block key is read once for all heads (the head loop is inside the block loop). */
ROW_DEV_NOTUNE("qsa_score_bf16", "qsa_score", "attn",
    "the QSA indexer's block score: relu per (block, head), summed over heads, over 1/sqrt(n)",
    "n a multiple of 32 up to 256, at most 8 heads, any block count and any M",
    "bf16 queries and block keys, an i32 page-id table, f32 scores; a negative table entry scores -inf and not zero",
    R3D_PRIO_ONLY, cQsaScore, halo_rad_qsa_score, nullptr, nullptr, nullptr, r3d_shape_qsa_score),
/* ---- The 4-token-page lattice (bs4): gqa 6 and 4, plain, ghq and gate_quant; the gate_quant
 * companions of #870's gqa8 bs4 pair and #860's gqa12 bs4 pair; and the gate_quant companion of
 * the block-16 gqa8 int8 pair. ---- */
ROW_DEV_NOTUNE("attn_decode_h256_gqa6_bs4_i8", "attn_paged", "attn",
    "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
    "head_dim 256, 6 queries per kv head, paged block 4, q_len*gqa <= 64 (q_len <= 10), no window",
    D_3,
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G6Bs4I8, r3d_rad_attn_decode_h256_gqa6_bs4_i8, r3d_rad_attn_decode_h256_gqa6_bs4_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),

ROW_DEV_NOTUNE("attn_decode_h256_gqa6_bs4_bf16kv", "attn_paged", "attn",
    "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
    "head_dim 256, 6 queries per kv head, paged block 4, q_len*gqa <= 64 (q_len <= 10), no window",
    D_7,
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G6Bs4Bf16, r3d_rad_attn_decode_h256_gqa6_bs4_bf16, r3d_rad_attn_decode_h256_gqa6_bs4_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_bs4_i8", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 256, 6 queries per kv head, paged block 4, varlen",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G6Bs4I8, r3d_rad_attn_prefill_h256_gqa6_bs4_i8, r3d_rad_attn_prefill_h256_gqa6_bs4_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_bs4_bf16kv", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 256, 6 queries per kv head, paged block 4, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G6Bs4Bf16, r3d_rad_attn_prefill_h256_gqa6_bs4_bf16, r3d_rad_attn_prefill_h256_gqa6_bs4_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_decode_ghq_h256_gqa6_bs4_i8", "attn_paged_gate_had_quant", "attn",
    "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
    "attn_decode_h256_gqa6_bs4_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G6Bs4I8, r3d_rad_attn_decode_ghq_h256_gqa6_bs4_i8, r3d_rad_attn_decode_ghq_h256_gqa6_bs4_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_ghq_i8),

ROW_DEV_NOTUNE("attn_decode_ghq_h256_gqa6_bs4_bf16kv", "attn_paged_gate_had_quant", "attn",
    "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
    "attn_decode_h256_gqa6_bs4_bf16kv's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, bf16 kv cache, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G6Bs4Bf16, r3d_rad_attn_decode_ghq_h256_gqa6_bs4_bf16, r3d_rad_attn_decode_ghq_h256_gqa6_bs4_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged_ghq_bf16),

ROW_DEV_NOTUNE("attn_decode_gq_h256_gqa6_bs4_i8", "attn_paged_gate_quant", "attn",
    "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
    "attn_decode_h256_gqa6_bs4_i8's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G6Bs4I8, r3d_rad_attn_decode_gq_h256_gqa6_bs4_i8, r3d_rad_attn_decode_h256_gqa6_bs4_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_gate_quant),

ROW_DEV_NOTUNE("attn_decode_gq_h256_gqa6_bs4_bf16kv", "attn_paged_gate_quant", "attn",
    "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
    "attn_decode_h256_gqa6_bs4_bf16kv's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, bf16 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G6Bs4Bf16, r3d_rad_attn_decode_gq_h256_gqa6_bs4_bf16, r3d_rad_attn_decode_h256_gqa6_bs4_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged_gate_quant),

ROW_DEV_NOTUNE("attn_decode_h256_gqa4_bs4_i8", "attn_paged", "attn",
    "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
    "head_dim 256, 4 queries per kv head, paged block 4, q_len*gqa <= 64 (q_len <= 16), no window",
    D_3,
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G4Bs4I8, r3d_rad_attn_decode_h256_gqa4_bs4_i8, r3d_rad_attn_decode_h256_gqa4_bs4_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),

ROW_DEV_NOTUNE("attn_decode_h256_gqa4_bs4_bf16kv", "attn_paged", "attn",
    "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
    "head_dim 256, 4 queries per kv head, paged block 4, q_len*gqa <= 64 (q_len <= 16), no window",
    D_7,
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G4Bs4Bf16, r3d_rad_attn_decode_h256_gqa4_bs4_bf16, r3d_rad_attn_decode_h256_gqa4_bs4_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa4_bs4_i8", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 256, 4 queries per kv head, paged block 4, varlen",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G4Bs4I8, r3d_rad_attn_prefill_h256_gqa4_bs4_i8, r3d_rad_attn_prefill_h256_gqa4_bs4_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa4_bs4_bf16kv", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 256, 4 queries per kv head, paged block 4, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G4Bs4Bf16, r3d_rad_attn_prefill_h256_gqa4_bs4_bf16, r3d_rad_attn_prefill_h256_gqa4_bs4_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged),

/* The block-16 companions of the gqa-4 bs4 pair above, plus the two geometries no r3d row took
 * before: head_dim 256 at 1 query per kv head (libr4d's gqa-1 unit, plain MHA -- decompressed
 * MLA prefill's plain form on the card) and head_dim 64 at 4 (LFM2's 32 over 8, the prefill
 * body's h64 leg; the split-KV decode has no 64-wide form, so no decode row). libhalo's
 * halo_attn_paged_h256_gqa4.hip unit and libr4d's r4d_attn_paged_h256_gqa1.hip. */
ROW_DEV_NOTUNE("attn_decode_h256_gqa4_bf16kv", "attn_paged", "attn",
    "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
    "head_dim 256, 4 queries per kv head, paged block 16, q_len*gqa <= 64 (q_len <= 16), no window",
    "bf16 query, bf16 kv cache, bf16 out, f32 partials",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G4Bf16, r3d_rad_attn_decode_h256_gqa4_bf16, r3d_rad_attn_decode_h256_gqa4_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_decode_h256_gqa4_i8", "attn_paged", "attn",
    "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
    "head_dim 256, 4 queries per kv head, paged block 16, q_len*gqa <= 64 (q_len <= 16), no window",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f32 partials",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeH256G4I8, r3d_rad_attn_decode_h256_gqa4_i8, r3d_rad_attn_decode_h256_gqa4_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa4_bf16kv", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 256, 4 queries per kv head, paged block 16, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G4Bf16, r3d_rad_attn_prefill_h256_gqa4_bf16, r3d_rad_attn_prefill_h256_gqa4_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa4_i8", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 256, 4 queries per kv head, paged block 16, varlen",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G4I8, r3d_rad_attn_prefill_h256_gqa4_i8, r3d_rad_attn_prefill_h256_gqa4_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),

ROW_DEV_NOTUNE("attn_prefill_h64_gqa4_bf16kv", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 64, 4 queries per kv head, paged block 16, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH64G4Bf16, r3d_rad_attn_prefill_h64_gqa4_bf16, r3d_rad_attn_prefill_h64_gqa4_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h64_gqa4_i8", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 64, 4 queries per kv head, paged block 16, varlen",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH64G4I8, r3d_rad_attn_prefill_h64_gqa4_i8, r3d_rad_attn_prefill_h64_gqa4_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_i8),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa1_bf16kv", "attn_paged", "attn",
    "paged causal attention, query-tiled (prefill / chunked prefill)",
    "head_dim 256, 1 query per kv head (MHA), paged block 16, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R3D_PRIO_ATTN_PREFILL, cAttnPrefillH256G1Bf16, r3d_rad_attn_prefill_h256_gqa1_bf16, r3d_rad_attn_prefill_h256_gqa1_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_decode_ghq_h256_gqa4_bs4_i8", "attn_paged_gate_had_quant", "attn",
    "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
    "attn_decode_h256_gqa4_bs4_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G4Bs4I8, r3d_rad_attn_decode_ghq_h256_gqa4_bs4_i8, r3d_rad_attn_decode_ghq_h256_gqa4_bs4_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_ghq_i8),

ROW_DEV_NOTUNE("attn_decode_ghq_h256_gqa4_bs4_bf16kv", "attn_paged_gate_had_quant", "attn",
    "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
    "attn_decode_gq_h256_gqa4_bs4_bf16kv's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, bf16 kv cache, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G4Bs4Bf16, r3d_rad_attn_decode_ghq_h256_gqa4_bs4_bf16, r3d_rad_attn_decode_ghq_h256_gqa4_bs4_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged_ghq_bf16),

ROW_DEV_NOTUNE("attn_decode_gq_h256_gqa4_bs4_i8", "attn_paged_gate_quant", "attn",
    "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
    "attn_decode_h256_gqa4_bs4_i8's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G4Bs4I8, r3d_rad_attn_decode_gq_h256_gqa4_bs4_i8, r3d_rad_attn_decode_h256_gqa4_bs4_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_gate_quant),

ROW_DEV_NOTUNE("attn_decode_gq_h256_gqa4_bs4_bf16kv", "attn_paged_gate_quant", "attn",
    "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
    "attn_decode_h256_gqa4_bs4_bf16kv's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, bf16 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G4Bs4Bf16, r3d_rad_attn_decode_gq_h256_gqa4_bs4_bf16, r3d_rad_attn_decode_h256_gqa4_bs4_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged_gate_quant),

/* The gate_quant companions: #870's gqa8 bs4 pair and #860's gqa12 bs4 pair carry the plain and
 * ghq rows; these are the E4M3-code rows beside them, and the companion of the block-16 gqa8 int8
 * pair. The gq rows name the plain row's geometry in `shape` even where the plain row is a PR's:
 * after those merge, the reference is whole. */
ROW_DEV_NOTUNE("attn_decode_gq_h256_gqa8_bs4_i8", "attn_paged_gate_quant", "attn",
    "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
    "attn_decode_h256_gqa8_bs4_i8's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G8Bs4I8, r3d_rad_attn_decode_gq_h256_gqa8_bs4_i8, r3d_rad_attn_decode_gq_h256_gqa8_bs4_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_gate_quant),

ROW_DEV_NOTUNE("attn_decode_gq_h256_gqa8_bs4_bf16kv", "attn_paged_gate_quant", "attn",
    "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
    "attn_decode_h256_gqa8_bs4_bf16kv's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, bf16 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G8Bs4Bf16, r3d_rad_attn_decode_gq_h256_gqa8_bs4_bf16, r3d_rad_attn_decode_gq_h256_gqa8_bs4_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged_gate_quant),

ROW_DEV_NOTUNE("attn_decode_gq_h256_gqa12_i8", "attn_paged_gate_quant", "attn",
    "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
    "attn_decode_h256_gqa12_i8's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G12I8, r3d_rad_attn_decode_gq_h256_gqa12_i8, r3d_rad_attn_decode_gq_h256_gqa12_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_gate_quant),

ROW_DEV_NOTUNE("attn_decode_gq_h256_gqa12_bf16kv", "attn_paged_gate_quant", "attn",
    "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
    "attn_decode_h256_gqa12_bf16kv's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, bf16 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G12Bf16, r3d_rad_attn_decode_gq_h256_gqa12_bf16, r3d_rad_attn_decode_gq_h256_gqa12_bf16_scratch, nullptr, nullptr, r3d_shape_attn_paged_gate_quant),

ROW_DEV_NOTUNE("attn_decode_gq_h256_gqa8_i8", "attn_paged_gate_quant", "attn",
    "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
    "attn_decode_h256_gqa8_i8's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G8I8, r3d_rad_attn_decode_gq_h256_gqa8_i8, r3d_rad_attn_decode_h256_gqa8_i8_scratch, nullptr, nullptr, r3d_shape_attn_paged_gate_quant),

/* The gate_quant rows over libr4d's rotated int4 / int6 caches (rule-2 rows; the halo half lands
 * in the companion branch at close-out). The plain and ghq rows over the same caches -- the rows
 * whose geometry these name -- are #862's, #872's and #888's; the launches instantiate the same
 * rotated decode body this branch carries from that stack (assumes #862->#872 kernel body --
 * rebase on upstream merge). Only the default rotation (K and V) is served; the entries refuse an
 * ablation setting. */
ROW_DEV_NOTUNE("attn_decode_gq_h256_gqa4_bs4_i4r", "attn_paged_gate_quant", "attn",
    "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
    "attn_decode_h256_gqa4_bs4_i4r's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query (rotated at load), i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), the merged row un-rotated before the gate, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G4Bs4I4r, r3d_rad_attn_decode_gq_h256_gqa4_bs4_i4r, r3d_rad_attn_decode_gq_h256_gqa4_bs4_i4r_scratch, nullptr, nullptr, r3d_shape_attn_paged_gate_quant),

ROW_DEV_NOTUNE("attn_decode_gq_h256_gqa4_bs4_i6r", "attn_paged_gate_quant", "attn",
    "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
    "attn_decode_h256_gqa4_bs4_i6r's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query (rotated at load), i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), the merged row un-rotated before the gate, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G4Bs4I6r, r3d_rad_attn_decode_gq_h256_gqa4_bs4_i6r, r3d_rad_attn_decode_gq_h256_gqa4_bs4_i6r_scratch, nullptr, nullptr, r3d_shape_attn_paged_gate_quant),

ROW_DEV_NOTUNE("attn_decode_gq_h256_gqa6_bs4_i4r", "attn_paged_gate_quant", "attn",
    "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
    "attn_decode_h256_gqa6_bs4_i4r's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query (rotated at load), i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), the merged row un-rotated before the gate, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G6Bs4I4r, r3d_rad_attn_decode_gq_h256_gqa6_bs4_i4r, r3d_rad_attn_decode_gq_h256_gqa6_bs4_i4r_scratch, nullptr, nullptr, r3d_shape_attn_paged_gate_quant),

ROW_DEV_NOTUNE("attn_decode_gq_h256_gqa6_bs4_i6r", "attn_paged_gate_quant", "attn",
    "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
    "attn_decode_h256_gqa6_bs4_i6r's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query (rotated at load), i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), the merged row un-rotated before the gate, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G6Bs4I6r, r3d_rad_attn_decode_gq_h256_gqa6_bs4_i6r, r3d_rad_attn_decode_gq_h256_gqa6_bs4_i6r_scratch, nullptr, nullptr, r3d_shape_attn_paged_gate_quant),

ROW_DEV_NOTUNE("attn_decode_gq_h256_gqa8_bs4_i4r", "attn_paged_gate_quant", "attn",
    "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
    "attn_decode_h256_gqa8_bs4_i4r's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query (rotated at load), i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), the merged row un-rotated before the gate, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G8Bs4I4r, r3d_rad_attn_decode_gq_h256_gqa8_bs4_i4r, r3d_rad_attn_decode_gq_h256_gqa8_bs4_i4r_scratch, nullptr, nullptr, r3d_shape_attn_paged_gate_quant),

ROW_DEV_NOTUNE("attn_decode_gq_h256_gqa8_bs4_i6r", "attn_paged_gate_quant", "attn",
    "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
    "attn_decode_h256_gqa8_bs4_i6r's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query (rotated at load), i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), the merged row un-rotated before the gate, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G8Bs4I6r, r3d_rad_attn_decode_gq_h256_gqa8_bs4_i6r, r3d_rad_attn_decode_gq_h256_gqa8_bs4_i6r_scratch, nullptr, nullptr, r3d_shape_attn_paged_gate_quant),

ROW_DEV_NOTUNE("attn_decode_gq_h256_gqa12_i4r", "attn_paged_gate_quant", "attn",
    "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
    "attn_decode_h256_gqa12_i4r's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query (rotated at load), i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), the merged row un-rotated before the gate, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G12I4r, r3d_rad_attn_decode_gq_h256_gqa12_i4r, r3d_rad_attn_decode_gq_h256_gqa12_i4r_scratch, nullptr, nullptr, r3d_shape_attn_paged_gate_quant),

ROW_DEV_NOTUNE("attn_decode_gq_h256_gqa12_i6r", "attn_paged_gate_quant", "attn",
    "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
    "attn_decode_h256_gqa12_i6r's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query (rotated at load), i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), the merged row un-rotated before the gate, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    R3D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G12I6r, r3d_rad_attn_decode_gq_h256_gqa12_i6r, r3d_rad_attn_decode_gq_h256_gqa12_i6r_scratch, nullptr, nullptr, r3d_shape_attn_paged_gate_quant),

ROW_DEV_NOTUNE("mla_project_bf16", "mla_project", "attn",
    "per-head absorbed MLA projections",
    "head_dim 128 or 256, latent_dim=512; pitched tensors",
    "bf16 input, weights and output; fp32 arithmetic",
    R3D_PRIO_ONLY, cMlaProject, r3d_rad_mla_project, nullptr, nullptr, nullptr, r3d_shape_mla_project),

ROW_DEV_NOTUNE("mla_attn_paged_bf16", "mla_attn_paged", "attn",
    "dense causal latent attention with a rotary part, a wave a (row, head), split history",
    "latent_dim=512, rope_dim=64, heads<=64, block_size<=256; one page table a sequence",
    "bf16 Q/rotary/cache/gate/output, f32 softmax and partials",
    R3D_PRIO_ONLY, cMlaAttnPaged, r3d_rad_mla_attn_paged, r3d_rad_mla_attn_paged_scratch, nullptr, nullptr, r3d_shape_mla_attn_paged),

/* ------------------------------------------------------------------ r3d_sample_f32.hip
 *
 * The sampler's spine: the row's top-R and the stages that turn its candidate plane into one token.
 * The candidate set is the contract between them: `cand_val` carries logits, so each narrowing
 * stage takes its own softmax and the stages compose in any order; a dropped candidate is
 * `cand_idx` -1 and `cand_val` -inf; the set is descending by value, then ascending by id; and every
 * stage leaves a greedy row byte-identical, because a greedy row's token is `sample_argmax`'s.
 * `topk_next` is a sort by (-value, +column) written as a loop (`v == *pv && i <= *pi` steps through
 * a run of equal values), so one pass keeping the best R returns the reference's R pairs, in its
 * order and with its tie-breaks to the lower column.
 */

/* ------------------------------------------------------------------ r3d_dflash_f32.hip
 *
 * The speculative decoder's accept step. It is a gather, not arithmetic: two 63.8 MiB codebooks and
 * `M * steps * rank` gathered elements, so each score's rank sum is one lane's serial chain. There
 * is no work to hide the gather behind, and a tree reduction would change the sum for no gain.
 */
/* ------------------------------------------------------------------ r3d_gemm_nt_q_w2a8.hip
 *
 * `output.weight`: U2 codes, int8 activations, one f32 scale per activation row (ZP_I8_ROW), and a
 * joined `b_scale` stored as two planes (scale f16, zero u8) behind one operand, which only a layout
 * hook can present. libref's shape hook declines the dtype for that reason, so kbench has no case
 * for the band: the row's opd_shape is null (the tool's named skip), and the joined plane is built
 * with rad_planes_relayout, the same builder the driver uses.
 *
 * Exactness: `v_fdot2_f32_f16` carries about 22 bits of mantissa on integer operands, not 24, so an
 * integer dot through it is inexact above 2^20. The error is about 2^-22 of the magnitude, so a
 * smaller bias shrinks the tail; the bias is 128 (sampled worst |err| 0.015625, against 0.125 at
 * bias 1024). 0.1-0.2% of outputs land one bf16 ulp off the reference (rel_l2 5.0e-3, max_abs
 * 9.8e-4, no non-finite values). This row is not bit-exact; the unit's dot probe states the bound.
 *
 * M <= 16 is decode.
 */
ROW_DEV_NOTUNE("gemm_nt_q_w2a8_m16", "gemm_nt_q", "gemm",
    "the vocab projection at decode: 2-bit codes, int8 activations, the zero removed with a_sum",
    "a wave takes one weight row; lane l owns group l&15 and half of it, 64 codes to a 16-byte load, the pair (l, l^16) folding the group in one shuffle; lanes 0..15 hold the per-group terms and lane 0 sums the groups in ascending order in one accumulator, which is the reference's order. The codes widen to f16 through a bias of 128, so the dot's integer answer comes back with B*sum(a) on it and a_sum -- group-major, the reference's own 16-row pad -- removes it",
    "U2 codes b, I8 activations a, f32 a_scale (one per row), the joined b_scale (f16 scale + u8 zero as rad_planes stores them), f32 a_sum, bf16 y. fp8a8, fp8a16 and w4a8 take their own rows; a zero plane stored sub-byte (U2/U4/U5) is refused, not approximated -- the bit-extract path is 10 lines of rad_load_bits and is not written; M > 16 is refused, prefill's vocab is logits_gemm",
    R3D_PRIO_VOCAB_M1, cGemmQW2A8, r3d_rad_gemm_nt_q_w2a8, nullptr, r3d_layout_gemm_nt_q_w2a8, r3d_relayout_gemm_nt_q_w2a8, nullptr),

ROW_DEV_NOTUNE("gemm_nt_q_w2a8_tiled", "gemm_nt_q", "gemm",
    "the packed-code grids at the heights the skinny row declines: 2-bit and 4-bit codes, int8 activations, the batched decode and the draft head of a 2-bit vocab projection",
    "the same 128x128 tile as the fp8a8 arm, with the codes unpacked on the way into LDS -- 8 codes from a 4-byte load at U2, 16 from a 16-byte load at U4 -- and the epilogue folding (code - zero) * scale per staged element, so the dot runs over values and no a_sum term is reduced: the zero comes off term by term, which is why Σ a(q-z) needs no Σ a here while the m16 row needs it to lift the integer bias off its f16-as-int dot. The row's scale and zero are one per ROW on a {1, group} plane, so the staging reads 128 scalars a chunk where the fp8a8 arm reads one, at the row the grid puts it; issued one chunk ahead of the fold that consumes them, because a scalar load with nothing to overlap it dominates the band otherwise (the output bits are the same either way). r3d_tiling.h's swizzle is shared, proven byte-identical",
    "M <= 16 is gemm_nt_q_w2a8_m16's by its declared C_LE(\"M\", 16); fp8a8 and fp8a16 take their own rows, and the fp8a8 arm refuses a band carrying a_sum at its own line -- a row that silently ignores a band operand passes a checkpoint whose a_sum is garbage. A zero plane stored sub-byte (U2/U4) is refused and named, not approximated (rad_load_bits reads codes, not zeros). At kKC=32 a staged chunk draws 8 bytes from a row of pitch 512, so the band moves 8x the bytes it uses and is far from its read floor; a wider k-chunk, not more loads in flight, is what would close it",
    R3D_PRIO_VOCAB_M1, cGemmQW2A8Tiled, r3d_rad_gemm_nt_q_w2a8_tiled, nullptr, r3d_layout_gemm_q_fp8_weight, r3d_relayout_gemm_q_fp8_weight, r3d_shape_gemm_nt_q),

ROW_DEV("gemm_nt_q_w2a8_halo", "gemm_nt_q", "gemm",
    "skinny GEMM with a 2-bit weight and an 8-bit activation: the MTP draft head's vocabulary projection (libhalo's gemm_w2a8_nt)",
    "N a multiple of 16; K divisible by SK*128; M <= 64; the weight pre-permuted into fragment order, one packed block per 128 K, the zero folded into the int8 fragment bytes so no a_sum is read",
    "int8 A with an f32 per-row scale, unsigned 2-bit W with an f16 scale and integer zero per 128 K, bf16 C, int32 accumulate per group",
    R3D_PRIO_VOCAB_M1 + 15, cGemmW2A8Halo, ROW(tHaloGemmSkinny), halo_gemm_tune_valid, nullptr, nullptr, r3dh_rad_gemm_w2a8, nullptr, halo_rad_layout_w2a8, halo_rad_relayout_w2a8, nullptr),

/* ------------------------------------------------------------------ r3d_gemm_fp8a8_gated.hip
 *
 * The gate couples column i to column n+i, so a lane owns both dots and the coupling costs no extra
 * weight traffic. The block is one group by 256/group rows so the group's amax closes in-block. That
 * block shape is the quantiser's rule, so there is nothing to tune, and the row states its M ceiling
 * in the prose. Throughput is low (about 0.7% of the card's fp8 peak at M=64), but the alternative
 * is the reference's host GEMM.
 */
ROW_DEV_NOTUNE("gemm_nt_q_gated_fp8a8", "gemm_nt_q_gated", "gemm",
    "the gated MLP band's GEMM, its gate and its output quantiser in one launch",
    "a block is one 128-wide group by 256/group rows, so the group's amax closes in-block: wave max then an LDS fold over the lanes that share a group. The gate couples column i to column n+i, so a lane owns both dots and the coupling costs no extra weight traffic. No [M,N] bf16 intermediate exists: the row is narrowed, gated and coded from registers, which is why there is no scratch and no second pass. The narrowing matches the unfused chain -- both halves bf16 before the gate, the activation NOT narrowed before the product, the product formed in f32 then narrowed -- so the codes are the codes the chain would have written, byte for byte at the band",
    "fp8_e4m3 a and b, f32 a_scale, bf16 b_scale (f32 accepted and equal bit for bit; fp8a8f32 is a different dtype and takes no row here), f32 scale, E4M3 q, bf16 out_bf16 optional; f32 accumulation with -ffp-contract=off; f16x4 dot pairing, the code widening exact. M > 64, N odd, K % group != 0, group outside {32,64,128,256} or wider than n, sk > 1 and an absent act are refused, not approximated",
    R3D_PRIO_GEMM_FP8, cGemmGated, r3d_rad_gemm_nt_q_gated, nullptr, nullptr, nullptr, r3d_shape_gemm_nt_q_gated),

/* ------------------------------------------------------------------ r3d_vocab_bf16.hip
 *
 * The head is the largest read in a decode step (510 MiB at 130560 x 2048), and the sampler reads
 * f32, so the store is f32 rather than narrowed and a prefill band writes about 1 GB. Against the
 * reference the f32 plane is at rel_l2 1.77e-6 (about 30 f32 ulps at K=2048), from dot2 folding two
 * products into one rounding; widening the operands to f16 first changes nothing. The head's own
 * bf16 quantisation (4.9e-4 an element) is 300x coarser.
 */
ROW_DEV("logits_gemm_bf16", "logits_gemm", "vocab",
    "logits[M, n_vocab] = x[M, n_embd] @ lm_head[n_vocab, n_embd]^T, the head read once a token",
    "M <= 16: a wave a run of vocabulary columns, one output element a lane, the head's rows streamed past an activation kept in registers, no wave reduction. M > 16: 128x128 tiles through LDS, 8x8 f32 accumulators a lane, the head staged with an 8-element swizzle, k ascending in 32-code chunks. The grid is vocab-wide at every M, so there is no split-K and no scratch",
    "bf16 x, f32 logits: every sampler stage reads f32, so the narrowing the schema does not ask for is not performed, and a prefill band's output plane is M x n_vocab f32. The head arrives in the form the container stores and the row reads both, chosen by the operand's header, not by a parameter: bf16 rows in the order they are stored, or -- what this checkpoint's output.weight actually is -- E4M3 codes with a bf16 scale per 128x128 block as two container planes, which the row's layout hook presents as the one operand the plan says they are, moving no byte. E4M3 and int8 widen to f16 exactly, so the fold into f16 is the only arithmetic the codes pay: 2.77e-04 from the reference's exact law, one f16 rounding, 250x finer than the code's own quantum. A head with a zero plane is w2a8's grid and is refused at the shim's own line; so is a scale block that is not 128x128, which is gemm_nt_q's grid",
    R3D_PRIO_VOCAB_M1, cLogitsGemm, tImpl2, NELEM(tImpl2), impl_tune_valid, nullptr, nullptr, r3d_rad_logits_gemm_bf16, nullptr, r3d_layout_logits_head, r3d_relayout_logits_head, r3d_shape_logits_gemm_bf16),

ROW_DEV_NOTUNE("logits_gemm_bf16_halo", "logits_gemm", "vocab",
    "the lm_head projection: C[M, n_vocab] f32 = x[M, n_embd] @ lm_head[n_vocab, n_embd]^T",
    "any M and any vocabulary; n_embd a multiple of 8. One workgroup a vocabulary column",
    "bf16 x and lm_head, F32 LOGITS OUT, fp32 accumulate",
    R3D_PRIO_VOCAB_M1 + 10, cHaloLogitsGemm, r3dh_rad_logits_gemm, nullptr, nullptr, nullptr, r3d_shape_logits_gemm_bf16),

ROW_DEV_NOTUNE("logits_gemm_bf16_cols", "logits_gemm", "vocab",
    "logits_gemm_bf16_halo with a wave per four vocabulary columns: lane l runs that row's threads 32q + l in turn, so each column keeps its k chunks, lane butterfly and wave order",
    "any M and any vocabulary; n_embd 4096 exactly; the activation's row pitch whole 16 bytes",
    "bf16 x and lm_head, F32 LOGITS OUT, fp32 accumulate. BYTE-IDENTICAL to logits_gemm_bf16_halo",
    R3D_PRIO_VOCAB_M1 + 15, cLogitsGemmCols, r3dh_rad_logits_gemm_cols, nullptr, nullptr, nullptr, r3d_shape_logits_gemm_bf16),
/* logits_gemm_bf16_wmma: the f32-logits WMMA form of the lm_head projection for the verify/draft
 * band (17 <= M <= 64). The body is halo_gemm_bf16_nt_m64_body with an f32 store (CT = float);
 * the lm_head is read as the container stores it (bf16 rows, row-major), no layout hook, exactly
 * as libr4d's row carries none. Opt-in by priority (R3D_PRIO_LOGITS_WMMA = 40, under the scalar
 * row's R3D_PRIO_VOCAB_M1 = 60), so the scalar row wins wherever both apply; the value section
 * verifies the kernel regardless. NOT byte-identical to logits_gemm_bf16 (WMMA summation order). */
ROW_DEV_NOTUNE("logits_gemm_bf16_wmma", "logits_gemm", "vocab",
    "logits_gemm_bf16 on the wave-matrix for the verify/draft band: a wave a 16-column tile, the weight fragment reused over the MT 16-row tiles, no split reduction",
    "17 <= M <= 64, dense rows, n_embd a multiple of 16",
    "bf16 x and lm_head, F32 LOGITS OUT, fp32 accumulate. NOT byte-identical to logits_gemm_bf16: the WMMA summation order differs (opt-in row, off by default)",
    R3D_PRIO_LOGITS_WMMA, cLogitsGemmWmma, halo_rad_logits_gemm_bf16_wmma, nullptr, nullptr, nullptr, r3d_shape_logits_gemm_bf16),
ROW_DEV_NOTUNE("logits_gemm_bf16_verify", "logits_gemm", "vocab",
    "the lm_head projection at the verify step: C[M, n_vocab] f32 = x[M, n_embd] @ lm_head[n_vocab, n_embd]^T",
    "M from 2 to 16, n_vocab >= 65536, n_embd a multiple of 8. A wave a vocabulary column, 4 columns at once, the activation staged to LDS in 512-k chunks and read as 16 B vectors, each weight byte read once for every row",
    "bf16 x and lm_head, v_dot2_f32_bf16 (two products a rounding), fp32 accumulate k ascending a lane then a 32-lane butterfly, F32 LOGITS OUT; against the halo row about 1e-6 relative",
    R3D_PRIO_VOCAB_M1 + 12, cLogitsVerify, r3d_rad_logits_gemm_verify_bf16, nullptr, nullptr, nullptr, r3d_shape_logits_gemm_bf16),

ROW_DEV_NOTUNE("logits_gemm_i8", "logits_gemm", "vocab",
    "the lm_head projection over an int8 head: C[M, n_vocab] f32 = x[M, n_embd] @ dequant(W)^T, i8 codes and each row's own bf16 scale per 128 columns in the row's tail",
    "any M, n_embd a multiple of 128 (the group the scales are taken over); the stored row is padded to 16 bytes so the uint4 load stays aligned",
    "bf16 x, i8 head with a bf16 scale per ROW per 128 columns stored in the row's tail, F32 LOGITS OUT, fp32 accumulate; the stored bytes are libhalo's, so a .rad loads unchanged",
    R3D_PRIO_VOCAB_M1, cLogitsGemmI8, r3d_rad_logits_gemm_i8, nullptr, r3d_layout_i8_logits, r3d_relayout_i8_logits, nullptr),

/* libhalo's IQR head row (halo_rows.cpp:2640), declared after logits_gemm_i8 as libhalo declares
 * it, under the dense-IQR gate: the layout hooks are the r3dh IQR family r3dh_iqr_layout.cpp
 * generates (macro names verified in the built library), which exists only with gfx1100. The
 * band is logits_gemm_i8's -- libhalo's row reuses cLogitsGemmFp8, whose content cLogitsGemmI8
 * already is -- and the priority libhalo's HALO_PRIO_LOGITS_FP8 (60) is r3d's R3D_PRIO_VOCAB_M1.
 * The row carries the hook trio (layout, relayout, unrelayout) as libhalo's does. The entry and
 * hook declarations live beside the vocab IQR block above. */
#ifdef R3D_DENSE_IQR
ROW_DEV_NOTUNE("logits_gemm_iqr", "logits_gemm", "vocab",
    "logits_gemm_i8 over an IQR head kept at its codes' width: each lane's sixteen codes read at their width and looked up in the head's table by byte permutes, then the int8 head's matvec or WMMA tile",
    "logits_gemm_fp8's: any M, n_embd a multiple of 128",
    "bf16 x, an IQR head (r3dh_iqr.h's lm form: 2- to 6-bit codes indexing an int8 table, a bf16 scale per ROW per 128 columns in the row's tail), F32 LOGITS OUT, fp32 accumulate",
    R3D_PRIO_VOCAB_M1, cLogitsGemmI8, r3d_rad_logits_gemm_iqr, nullptr, r3dh_rad_layout_iqr_logits, r3dh_rad_relayout_iqr_logits, nullptr, r3dh_rad_unrelayout_iqr_logits),
#endif

/* ------------------------------------------------------------------ r3d_gemm_fp8a8_tiled.hip
 *
 * The prefill projection. At these densities the dot product, not memory bandwidth, is the limit
 * (about 27-36% of the card's dense f16 peak at the graph's bands), which is why the E4M3 decoder is
 * a table: the decode ALU is on the critical path.
 */
ROW_DEV("gemm_nt_q_fp8a8_tiled", "gemm_nt_q", "gemm",
    "y[M,N] = a[M,K] @ dequant(b)^T at prefill heights, the group sub-sum from the raw codes and one scale per group, which is the reference's law and the reason the codes are never pre-scaled",
    "the tune's impl axis picks the decode: 0 = the block's 512-byte E4M3->f16 table, 1 = the per-byte ALU formula. 128x128 tiles through LDS, 64 f32 accumulators a lane, k in 32-code chunks, the family's 8-element XOR swizzle on the staged rows; both sides decode through the block's 512-byte E4M3->f16 table and leave staging as f16 with their scale folded in -- a_scale per staged row, b_scale one scalar per tile, because the tile's 128 columns are exactly the scale plane's row extent and 32 divides 128. One accumulator, no per-group partials, 237 VGPRs and no spill",
    "E4M3 codes both sides, f32 a_scale per (row, group of 128), bf16 b_scale per 128x128 block -- the container's own block; a {1,group} scale block is w2a8's grid and is refused, as is a zero plane and an a_sum, fp8a8 being symmetric. y bf16 with one narrowing at the store, and at a bf16 output the store's ulp (3.9e-3) is the binding floor, not the fold's (9.8e-4 of the quadrature scale): 83% of outputs are bit-exact, 99.93% land within the fold plus one store ulp, none beyond. The fold is v_mul_f16, never f16x2_pack, which rounds toward zero and flushes subnormals",
    R3D_PRIO_GEMM_FP8, cGemmQFP8Tiled, tImpl2, NELEM(tImpl2), impl_tune_valid, nullptr, nullptr, r3d_rad_gemm_nt_q_fp8_tiled, nullptr, r3d_layout_gemm_q_fp8_weight, r3d_relayout_gemm_q_fp8_weight, r3d_shape_gemm_nt_q),

ROW_DEV("gemm_nt_q_mxfp4a8_tiled", "gemm_nt_q", "gemm",
    "y[M,N] = a[M,K] @ dequant(b)^T at prefill heights, the weight in OCP MXFP4: e2m1 codes, two a byte, one e8m0 scale per 32 of K; the 32-block partial scales at the block boundary and the blocks sum in ascending k",
    "the tune's impl axis picks the decode: 0 = the block's 512-byte table, 1 = the per-byte ALU formula. 128x128 tiles through LDS, 64 f32 accumulators a lane for the block partials and 64 more for the running sum, k in 32-code chunks -- one OCP 32-block a chunk -- the family's 8-element XOR swizzle on the staged rows; the codes unpack to e4m3 through eight fixed magnitude bytes and decode through the block's 512-byte table, a_scale folded per staged row, the e8 read at staging and held in registers for the flush",
    "E4M3 a with an f32 scale per (row, 128 of K), fp4_e2m1 codes with an e8m0 scale per (row, 32 of K) -- `b_ref`, the same exponent plane, is accepted and ignored, bf16 y, fp32 accumulation. The e2m1 magnitude is exact in e4m3, the code products are exact in f16, the 32-block partial scales by a power of two in f32, and the store is the only narrowing; a reserved e8 (0, 255) is refused",
    R3D_PRIO_GEMM_FP8, cGemmQMxfp4a8Tiled, tImpl2, NELEM(tImpl2), impl_tune_valid, nullptr, nullptr, r3d_rad_gemm_nt_q_mxfp4a8_tiled, nullptr, nullptr, nullptr, r3d_shape_gemm_nt_q_mxfp4a8),

/* The same tiling on gemm_nt's bf16 operands, the prefill projection the reference runs on the
 * host. The exactness is the m16 row's, because it is the same dot. */
ROW_DEV("gemm_nt_bf16_tiled", "gemm_nt", "gemm",
    "a[M,K] @ b[N,K]^T at prefill heights, f32 accumulate, one narrowing at the store",
    "the tune's impl axis picks the kernel: 0 = 128x128 tiles through LDS, 8x8 f32 accumulators a lane, k ascending in 32-code chunks, the partials closed in the tile; 1 = the same tile, the bf16 decode in registers (the per-byte ALU formula); 2 = the same tile on the wave-matrix (eight 16x16 tiles a wave); 3 = the 16-column-tile wave-matrix kernel, MT 16-row tiles a block (the M = 17..127 band); M <= 16 stays with gemm_nt_bf16_m16, whose wave-per-run-of-columns shape is the right one there -- the two rows' M ranges are complements, so neither competes for the other's band",
    "bf16 a, b and y, fp32 accumulation; the pair is folded into the accumulator by one rounding, so about 0.3% of a long-K output lands one bf16 store ulp from the reference's, and no output is further",
    R3D_PRIO_GEMM_TILED, cGemmNTTiled, tImpl4, NELEM(tImpl4), impl_tune_valid, nullptr, nullptr, r3d_rad_gemm_nt_bf16_tiled, nullptr, nullptr, nullptr, r3d_shape_gemm_nt),

/* The m64 wave-matrix kernel exposed directly for the M >= 17 shapes the tiled row refuses. */
ROW_DEV_NOTUNE("gemm_nt_bf16_m64", "gemm_nt", "gemm",
    "a[M,K] @ b[N,K]^T at M >= 17 for any N and K % 16, f32 accumulate, one narrowing at the store",
    "the 16-column-tile wave-matrix kernel, MT 16-row tiles a block, sk = 1 (the N tiles carry the parallelism at prefill widths: no split, no scratch); reaches the N < 8 and K % 32 != 0 shapes the tiled row refuses; where both apply gemm_nt_bf16_tiled outranks it",
    "bf16 a, b and y, fp32 accumulation; the pair is folded into the accumulator by one rounding, so about 0.3% of a long-K output lands one bf16 store ulp from the reference's, and no output is further",
    R3D_PRIO_GEMM_RAGGED, cGemmNTRagged, r3d_rad_gemm_nt_bf16_m64, nullptr, nullptr, nullptr, r3d_shape_gemm_nt),

ROW_DEV("gemm_nt_bf16_m16_halo", "gemm_nt", "gemm",
    "skinny GEMM C[M,N] = A[M,K] @ W[N,K]^T, split-K reduced in LDS",
    "M <= 16; K divisible by SK and K/SK by 256; N, K otherwise runtime",
    "bf16 A / W / C, fp32 accumulate, deterministic reduction",
    R3D_PRIO_GEMM_M16 + 15, cHaloGemmNt, ROW(tHaloGemmSkinny), halo_gemm_tune_valid, nullptr, nullptr, halo_rad_gemm_bf16_m16, nullptr, nullptr, nullptr, r3d_shape_gemm_nt),

ROW_DEV("gemm_nt_bf16_m64_halo", "gemm_nt", "gemm",
    "skinny GEMM C[M,N] = A[M,K] @ W[N,K]^T with 16x16x16 WMMA, split-K reduced in LDS",
    "any M -- MT row tiles a block and grid.y covers the rest; K divisible by SK*16; N, K runtime",
    "bf16 A / W / C, fp32 accumulate, deterministic reduction",
    R3D_PRIO_GEMM_M16 + 5, cHaloGemmNt64, ROW(tHaloGemmSkinny), halo_gemm_tune_valid, nullptr, nullptr, halo_rad_gemm_bf16_m64, nullptr, nullptr, nullptr, r3d_shape_gemm_nt),

ROW_DEV("gemm_nt_bf16_tiled_halo", "gemm_nt", "gemm",
    "the same GEMM at prefill row counts: eight waves a block over an LDS-staged 64-deep K tile, the next tile prefetched in registers while the current one is computed",
    "M > 64; N >= 128; K a multiple of 64; fragment rows past M or N clamped, never stored",
    "bf16 A / W / C, fp32 accumulate. BYTE-IDENTICAL to gemm_bf16_nt_m64: the same WMMA sequence a tile and the same split count, the slices summed in the same order from 0.f",
    R3D_PRIO_GEMM_M16 + 10, cHaloGemmNtTiled, ROW(tHaloGemmBf16Tiled), nullptr, nullptr, nullptr, halo_rad_gemm_bf16_tiled, nullptr, nullptr, nullptr, r3d_shape_gemm_nt),

/* Up to three gemm_nt over one or two activations at one M and K, one launch: the dispatcher above
 * (r3d_rad_gemm_nt_multi) runs each slice through the row a single gemm_nt would select for its N
 * at this M, so each slice's bytes are that gemm_nt's. No operand description of its own: the
 * slices' shapes are the single-gemm rows' (the selftest's hand builder feeds them). */
ROW_DEV_NOTUNE("gemm_bf16_nt_multi", "gemm_nt_multi", "gemm",
    "up to three gemm_nt over one or two activations at one M and K, one launch",
    "M >= 1; K%16; N0, N1, N2 runtime; bf16",
    "bf16 A / W / C, fp32 accumulate; each slice's bytes are that gemm_nt's",
    R3D_PRIO_ONLY, cGemmNtMulti, r3d_rad_gemm_nt_multi, nullptr, nullptr, nullptr, nullptr),
/* The bf16 GEMM over a bf16x12 weight. The layout hook lays the four planes out for the kernel
 * (r3dh_bf16x12_layout.cpp). No operand description: the weight is a stored form whose size the hook
 * owns, and a fill is no valid packed weight. */
ROW_DEV("gemm_bf16x12_nt_m16", "gemm_nt", "gemm",
    "gemm_bf16x12_nt_m64 at M <= 16, under its own name so the decode band has its own tuning entry",
    "M <= 16; K divisible by SK*32; N, K otherwise runtime",
    "bf16 A / C, bf16x12 W (12.25 bits a value, lossless), fp32 accumulate. BYTE-IDENTICAL to gemm_nt_bf16_m64_halo over the decoded weight at the same wv, sk and mb",
    R3D_PRIO_GEMM_M16 + 15, cGemmNtBf16x12M16, ROW(tGemmBf16x12), r3dh_tune_valid_gemm_bf16x12, nullptr, nullptr, r3dh_rad_gemm_bf16x12_m16, nullptr, r3dh_rad_layout_bf16x12, r3dh_rad_relayout_bf16x12, nullptr, r3dh_rad_unrelayout_bf16x12),

ROW_DEV("gemm_bf16x12_nt_m64", "gemm_nt", "gemm",
    "skinny GEMM C[M,N] = A[M,K] @ W[N,K]^T over a bf16x12 weight: each B fragment rebuilt bit for bit from a sign-and-mantissa byte and a 4-bit exponent offset a value and its 32-block's exponent, or read from the escape table, then the WMMA sequence, split and reduction",
    "any M -- MT row tiles a block and grid.y covers the rest; K divisible by SK*32; the PRE form at MB <= 2",
    "bf16 A / C, bf16x12 W (12.25 bits a value, lossless), fp32 accumulate. BYTE-IDENTICAL to gemm_nt_bf16_m64_halo over the decoded weight at the same wv, sk and mb, in either form",
    R3D_PRIO_GEMM_M16 + 5, cGemmNtBf16x12, ROW(tGemmBf16x12), r3dh_tune_valid_gemm_bf16x12, nullptr, nullptr, r3dh_rad_gemm_bf16x12_m64, nullptr, r3dh_rad_layout_bf16x12, r3dh_rad_relayout_bf16x12, nullptr, r3dh_rad_unrelayout_bf16x12),

/* The prefill row stores the weight with the same hooks: every band of an op reads one stored
 * form. */
ROW_DEV("gemm_bf16x12_nt_tiled", "gemm_nt", "gemm",
    "the same GEMM at prefill row counts: the weight rebuilt bit for bit into the op's scratch as bf16, then gemm_nt_bf16_tiled_halo over it at gemm_bf16x12_nt_m64's untuned split",
    "M > 64; N >= 128; K a multiple of 64; scratch of N*K bf16",
    "bf16 A / C, bf16x12 W (12.25 bits a value, lossless), fp32 accumulate. BYTE-IDENTICAL to gemm_bf16x12_nt_m64 untuned, and to gemm_nt_bf16_tiled_halo over the decoded weight at the same split",
    R3D_PRIO_GEMM_M16 + 10, cGemmNtBf16x12Tiled, ROW(tHaloGemmBf16Tiled), nullptr, nullptr, nullptr, r3dh_rad_gemm_bf16x12_tiled, r3dh_rad_gemm_bf16x12_tiled_scratch, r3dh_rad_layout_bf16x12, r3dh_rad_relayout_bf16x12, nullptr, r3dh_rad_unrelayout_bf16x12),


ROW_DEV("ar_twoshot_3rank_exact", "all_reduce", "ar",
    D_4,
    "exactly 3 ranks, all peer-accessible; messages above "
  R3DH_XSTR(R3DH_AR_WIDE_ONESHOT_MAX_ELEMS) " elements, two hops; shards as even as the word count "
  "allows (the first words % 3 take one more); shares the wide family's flag/seq/scratch set; in "
  "place; cudagraph-safe",
    "bf16 / fp16 / fp32 payload, fp32 accumulate in ascending rank order, bit-identical across ranks and to ar_oneshot_3rank_exact",
    R3DH_PRIO_AR_TWOSHOT, cHaloArTsExact3, ROW(tHaloAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_twoshot_3rank_exact, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_twoshot_4rank_exact", "all_reduce", "ar",
    D_4,
    "exactly 4 ranks, all peer-accessible; messages above "
  R3DH_XSTR(R3DH_AR_WIDE_ONESHOT_MAX_ELEMS) " elements, two hops; shares the wide family's "
  "flag/seq/scratch set; message must shard evenly over the ranks; in place; cudagraph-safe",
    D_2,
    R3DH_PRIO_AR_TWOSHOT, cHaloArTsExact4, ROW(tHaloAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_twoshot_4rank_exact, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_twoshot_4rank_exact_lane", "all_reduce", "ar",
    "all-reduce (sum), reduce-scatter + all-gather over P2P IPC scratch; narrow launch beside compute",
    "exactly 4 ranks, all peer-accessible, overlap 1; messages above "
  R3DH_XSTR(R3DH_AR_WIDE_ONESHOT_MAX_ELEMS) " elements; message must shard evenly over the ranks; "
  "in place; cudagraph-safe",
    "bf16 / fp16 / fp32 payload, fp32 accumulate in ascending rank order, bit-identical across ranks and to the wide row",
    R3DH_PRIO_AR_TWOSHOT + 1, cHaloArTsExact4Lane, ROW(tHaloArTs4Lane), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_twoshot_4rank_exact, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_twoshot_8rank_exact", "all_reduce", "ar",
    D_4,
    "exactly 8 ranks, all peer-accessible; messages above "
  R3DH_XSTR(R3DH_AR_8RANK_ONESHOT_MAX_ELEMS) " elements, two hops; shares the wide family's "
  "flag/seq/scratch set; message must shard evenly over the ranks; in place; cudagraph-safe",
    D_2,
    R3DH_PRIO_AR_TWOSHOT, cHaloArTsExact8, ROW(tHaloAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_twoshot_8rank_exact, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_gather_2rank", "all_gather", "ar",
    "all-gather, one-shot push over P2P IPC scratch, per-block flag handshake",
    "exactly 2 ranks, peer-accessible; y is [2 * numel] with rank r's input at r * numel; scratch sized by the full message; cudagraph-safe",
    D_0,
    R3DH_PRIO_AR_ONESHOT, cHaloArGather2, ROW(tHaloAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_gather_2rank, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_gather_4rank", "all_gather", "ar",
    "all-gather, one-shot push over P2P IPC scratch, per-block handshake",
    "exactly 4 ranks, all peer-accessible; y is [4 * numel] with rank r's input at r * numel; one scratch slot per (parity, source rank); shares the wide family's flag/seq/scratch set; cudagraph-safe",
    D_0,
    R3DH_PRIO_AR_ONESHOT, cHaloArGather4, ROW(tHaloAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_gather_4rank, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_gather_8rank", "all_gather", "ar",
    "all-gather, one-shot push over P2P IPC scratch, per-block handshake",
    "exactly 8 ranks, all peer-accessible; y is [8 * numel] with rank r's input at r * numel; one scratch slot per (parity, source rank); shares the wide family's flag/seq/scratch set; cudagraph-safe",
    D_0,
    R3DH_PRIO_AR_ONESHOT, cHaloArGather8, ROW(tHaloAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_gather_8rank, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_oneshot_2rank_exact", "all_reduce", "ar",
    "all-reduce (sum), one-shot push over P2P IPC scratch",
    "exactly 2 ranks, peer-accessible; scratch sized by the full message; cudagraph-safe",
    "bf16 / fp16 / fp32 payload, fp32 accumulate, bit-identical across ranks",
    R3DH_PRIO_AR_ONESHOT, cHaloArExact, ROW(tHaloAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_oneshot_2rank_exact, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_oneshot_2rank_wht6", "all_reduce", "ar",
    "all-reduce (sum) with a Walsh-Hadamard-rotated 6-bit wire payload -- lossy",
    "exactly 2 ranks, peer-accessible; groups of 64 elements; cudagraph-safe",
    "bf16 / fp16 payload, 6 bits + bf16 scale per group on the wire, fp32 accumulate",
    R3DH_PRIO_AR_ONESHOT, cHaloArWht6, ROW(tHaloAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_oneshot_2rank_wht6, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_oneshot_2rank_exact_lane", "all_reduce", "ar",
    "all-reduce (sum), one-shot push over P2P IPC scratch, narrow launch beside compute",
    "exactly 2 ranks, peer-accessible, overlap 1; scratch sized by the full message; cudagraph-safe",
    "bf16 / fp16 / fp32 payload, fp32 accumulate, bit-identical across ranks and to the wide row",
    R3DH_PRIO_AR_ONESHOT + 1, cHaloArExactLane, ROW(tHaloArLane), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_oneshot_2rank_exact, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_oneshot_2rank_wht6_lane", "all_reduce", "ar",
    "all-reduce (sum) with a Walsh-Hadamard-rotated 6-bit wire payload -- lossy; narrow launch beside compute",
    "exactly 2 ranks, peer-accessible, overlap 1; groups of 64 elements; cudagraph-safe",
    "bf16 / fp16 payload, 6 bits + bf16 scale per group on the wire, fp32 accumulate",
    R3DH_PRIO_AR_ONESHOT + 1, cHaloArWht6Lane, ROW(tHaloArLane), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_oneshot_2rank_wht6, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_gather_3rank", "all_gather", "ar",
    "all-gather, one-shot push over P2P IPC scratch, the wide family's per-block handshake",
    "exactly 3 ranks, all peer-accessible; y is [3 * numel] with rank r's input at r * numel, or row-interleaved [rows][3][row] when `row` is given; shares the wide family's flag/seq/scratch set; cudagraph-safe",
    D_0,
    R3DH_PRIO_AR_ONESHOT, cHaloArGather3, ROW(tHaloAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_gather_3rank, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_oneshot_3rank_exact", "all_reduce", "ar",
    D_6,
    "exactly 3 ranks, all peer-accessible; one scratch slot per (parity, source rank); in place; "
  "above " R3DH_XSTR(R3DH_AR_WIDE_ONESHOT_MAX_ELEMS) " elements ar_twoshot_3rank_exact outranks it; "
  "cudagraph-safe",
    D_2,
    R3DH_PRIO_AR_ONESHOT, cHaloArExact3, ROW(tHaloAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_oneshot_3rank_exact, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_oneshot_4rank_exact", "all_reduce", "ar",
    D_6,
    "exactly 4 ranks, all peer-accessible; one scratch slot per (parity, source rank); in place; cudagraph-safe",
    D_2,
    R3DH_PRIO_AR_ONESHOT, cHaloArExact4, ROW(tHaloAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_oneshot_4rank_exact, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_oneshot_8rank_exact", "all_reduce", "ar",
    D_6,
    "exactly 8 ranks, all peer-accessible; one scratch slot per (parity, source rank); in place; cudagraph-safe",
    D_2,
    R3DH_PRIO_AR_ONESHOT, cHaloArExact8, ROW(tHaloAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_oneshot_8rank_exact, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_twoshot_3rank_ti8", "all_reduce", "ar",
    "all-reduce (sum), reduce-scatter + all-gather; both hops ride the tiered-int8 wire (double quant, the owner storing the decode of its own words) -- lossy",
    "exactly 3 ranks, all peer-accessible; groups of 32, split over the shards as evenly as they divide (the first groups % 3 take one more); under min_bytes the exact one-shot; cudagraph-safe",
    "bf16 / fp16 payload, int8 + fp16 scale + u32 record per group on the wire, fp32 accumulate in ascending rank order, bit-identical across ranks",
    R3DH_PRIO_AR_ONESHOT, cHaloArTi8Ts3, ROW(tHaloAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_twoshot_3rank_ti8, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_twoshot_4rank_ti8", "all_reduce", "ar",
    "all-reduce (sum), reduce-scatter + all-gather; both hops ride the tiered-int8 wire (double quant, the owner storing the decode of its own words) -- lossy",
    "exactly 4 ranks, all peer-accessible; groups of 32 per shard (numel tiles 128); cudagraph-safe",
    "bf16 / fp16 payload, int8 + fp16 scale + u32 record per group on the wire, fp32 accumulate in ascending rank order, bit-identical across ranks",
    R3DH_PRIO_AR_ONESHOT, cHaloArTi8Ts4, ROW(tHaloAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_twoshot_4rank_ti8, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_twoshot_4rank_ti8_lane", "all_reduce", "ar",
    "all-reduce (sum), reduce-scatter + all-gather on the tiered-int8 wire -- lossy; narrow launch beside compute",
    "exactly 4 ranks, all peer-accessible, overlap 1; groups of 32 per shard (numel tiles 128); cudagraph-safe",
    "bf16 / fp16 payload, int8 + fp16 scale + u32 record per group on the wire, fp32 accumulate in ascending rank order, bit-identical across ranks and to the wide row",
    R3DH_PRIO_AR_ONESHOT + 1, cHaloArTi8Ts4Lane, ROW(tHaloArTs4Lane), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_twoshot_4rank_ti8, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_rmsnorm_quant_i8", "ar_rmsnorm_quant_i8", "quant",
    "the two-rank exact all-reduce and the junction after it -- post-norm of the reduced sum, residual add, scalar, RMS norm and quant_act_i8's quantiser -- in one kernel",
    "exactly 2 ranks; n a multiple of 16, x unpitched (it is the message); one block a row; exact wire",
    "bf16 in, int8 out in the w4a8 GEMM's fragment order with an f32 per-row scale; the reduced sum rounded to bf16 as the standalone exact all-reduce stores it",
    R3D_PRIO_ONLY, cHaloArRmsNormQuantI8, ROW(tHaloAr), nullptr, halo_rad_ar_ln_init, halo_rad_ar_fini, halo_rad_ar_rmsnorm_quant_i8),

ROW_DEV("ar_rmsnorm_quant_i8g", "ar_rmsnorm_quant_i8g", "quant",
    "the two-rank exact all-reduce and the junction after it -- post-norm of the reduced sum, residual add, scalar, RMS norm and quant_act_i8g's quantiser -- in one kernel",
    "exactly 2 ranks; n a multiple of 128, x unpitched (it is the message); one block a row; exact wire; out_bf16 may be x's own buffer",
    "bf16 in, int8 out row-major with an f32 scale per (row, 128 columns); the reduced sum rounded to bf16 as the standalone exact all-reduce stores it",
    R3D_PRIO_ONLY, cHaloArRmsNormQuantI8g, ROW(tHaloAr), nullptr, halo_rad_ar_ln_init, halo_rad_ar_fini, halo_rad_ar_rmsnorm_quant_i8g),

ROW_DEV("ar_rmsnorm_quant_i8_4rank", "ar_rmsnorm_quant_i8", "quant",
    "the four-rank exact one-shot all-reduce and the junction after it -- post-norm of the reduced sum, residual add, scalar, RMS norm and quant_act_i8's quantiser -- in one kernel",
    "exactly 4 ranks; n a multiple of 16, x unpitched (it is the message); a block owns whole rows; exact wire; one-shot ((ranks - 1) x the message a rank) -- for decode heights; from 5 to 32 rows (axis `tail`) the standalone two-shot with the junction as its tail; with `sp` the all-reduce split around the junction (reduce-scatter, the junction on this rank's rows, all-gather of the int8 codes), a block per local row, P2P",
    "bf16 in, int8 out in the w4a8 GEMM's fragment order with an f32 per-row scale; the reduced sum rounded to bf16 as the standalone exact all-reduce stores it",
    R3D_PRIO_ONLY, cHaloArRmsNormQuantI84, ROW(tHaloArQ84), nullptr, halo_rad_ar_hc_wide_init, halo_rad_ar_fini, halo_rad_ar_rmsnorm_quant_i8_4rank, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_ln_had_quant_i8", "ar_ln_had_quant_i8", "quant",
    "the two-rank all-reduce and the residual add, RMS norm, block Hadamard and per-row int8 quantisation that always follow it, in one kernel; the all-reduce's bf16 output never exists [UNVALIDATED: DPP row_xmask rewrite never correctness-gated]",
    "exactly 2 ranks; K a multiple of 128 and K*2 16B-aligned; rotation width a power of two dividing the per-rank K; K*4 bytes must fit LDS; a block owns whole ROWS, so the block count is clamped to M; residual and out_bf16 may be null",
    "bf16 in, int8 out with an f32 per-row scale carrying 1/sqrt(had), optional bf16 out",
    R3D_PRIO_ONLY, cHaloArLnHadQuantI8, ROW(tHaloAr), nullptr, halo_rad_ar_ln_init, halo_rad_ar_fini, halo_rad_ar_ln_had_quant_i8, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_rmsnorm_quant_fp8", "ar_rmsnorm_quant_fp8", "quant",
    "the two-rank all-reduce and the residual add, RMS norm and block-scaled fp8 quantisation that always follow it, in one kernel; the all-reduce's output is never read back",
    "exactly 2 ranks; n a multiple of 8 and x unpitched, because x is the message and a block pushes its rows as 16B words; group 128; a block owns whole ROWS, so the block count is clamped to M; either wire, chosen by `wire` -- the rotated 6-bit payload additionally needs n to be a multiple of 512, so that a chunk never straddles a row; residual and out_bf16 may be null",
    "bf16 in, E4M3 out with an f32 scale per (row, 128 columns) and an optional bf16 out; codes taken over the BF16-ROUNDED norm output, and the reduced sum rounded to bf16 exactly as the standalone all-reduce of the SAME wire stores it -- byte-identical to the pair it replaces",
    R3D_PRIO_ONLY, cHaloArRmsNormQuantFp8, ROW(tHaloAr), nullptr, halo_rad_ar_ln_init, halo_rad_ar_fini, halo_rad_ar_rmsnorm_quant_fp8, nullptr, nullptr, nullptr, nullptr, nullptr, r3d_fuse_ar_rmsnorm_quant_fp8),

ROW_DEV("ar_rmsnorm_had_quant_i8g", "ar_rmsnorm_had_quant_i8g", "quant",
    "the two-rank all-reduce and the residual add, RMS norm, 128-wide Hadamard and per-(row, 128) int8 quantisation that always follow it, in one kernel; the all-reduce's output is never read back",
    "exactly 2 ranks; n a multiple of 128 (a rotation block cannot straddle a row) and x unpitched; group 128; a block owns whole ROWS, so the block count is clamped to M; either wire, chosen by `wire` -- the rotated 6-bit payload additionally needs n to be a multiple of 512; residual and out_bf16 may be null",
    "bf16 in, int8 out with an f32 scale per (row, 128 columns) and an optional bf16 out of the UNROTATED norm output; x and the residual are ar_rmsnorm_quant_fp8's bytes, and the codes rmsnorm_had_quant_i8g's over the same norm output",
    R3D_PRIO_ONLY, cHaloArRmsNormHadQuantI8g, ROW(tHaloAr), nullptr, halo_rad_ar_ln_init, halo_rad_ar_fini, halo_rad_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_rmsnorm_had_quant_iq8r", "ar_rmsnorm_had_quant_i8g", "quant",
    "ar_rmsnorm_had_quant_i8g at IQ8R's group: each 128-wide half of a 256-column group rotated on its own, one int8 scale for the pair",
    "exactly 2 ranks; n a multiple of 256 and group 256; otherwise as ar_rmsnorm_had_quant_i8g",
    "bf16 in, int8 out with an f32 scale per (row, 256 columns) and an optional bf16 out of the UNROTATED norm output; x and the residual are ar_rmsnorm_quant_fp8's bytes, and the codes rmsnorm_had_quant_iq8r's over the same norm output",
    R3D_PRIO_ONLY, cHaloArRmsNormHadQuantIq8r, ROW(tHaloAr), nullptr, halo_rad_ar_ln_init, halo_rad_ar_fini, halo_rad_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_rmsnorm_post_quant_fp8", "ar_rmsnorm_post_quant_fp8", "quant",
    "the two-rank all-reduce, a post-norm of the reduced sum, the residual add, RMS norm and block-scaled fp8 quantisation in one kernel: a sandwich-norm junction (Gemma 3)",
    "exactly 2 ranks, the exact wire; n a multiple of 8 and x unpitched; group 128; a block owns whole rows; the residual is required",
    "bf16 in, E4M3 out with an f32 scale per (row, 128 columns); x receives the reduced sum",
    R3D_PRIO_ONLY, cHaloArRmsNormQuantFp8, ROW(tHaloAr), nullptr, halo_rad_ar_ln_init, halo_rad_ar_fini, halo_rad_ar_rmsnorm_quant_fp8, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("hc_enter_bf16", "hc_enter", "norm",
    "hc identical copies of x into the wide residual stream",
    "any M, any n, hc 2..8",
    "bf16 in and out",
    R3D_PRIO_ONLY, cHcPlain, r3d_rad_hc_enter, nullptr, nullptr, nullptr, r3d_shape_hc_enter),

ROW_DEV_NOTUNE("hc_write_bf16", "hc_write", "norm",
    "h[s] += inj[s] * y, in place on the unnormed stream",
    "any M, any n, hc 2..8",
    "bf16 throughout",
    R3D_PRIO_ONLY, cHcPlain, r3d_rad_hc_write, nullptr, nullptr, nullptr, r3d_shape_hc_write),

ROW_DEV_NOTUNE("hc_project_bf16", "hc_project", "norm",
    "control vector: project (on > 0) or add (on < 0) over hc streams",
    "any M, any n, hc 1..8",
    "bf16 stream, f32 direction, i32 switch",
    R3D_PRIO_ONLY, cHcProject, r3d_rad_hc_project, nullptr, nullptr, nullptr, r3d_shape_hc_project, nullptr, nullptr, RAD_KERNEL_CAP_CVEC_ROW_OFFSET | RAD_KERNEL_CAP_CVEC_ADD),

ROW_DEV_NOTUNE("mtp_enter_bf16", "mtp_enter", "norm",
    "MTP head entry: two norms, a per-sub-stream fc and one broadcast fc",
    "any M, n 128..5734, hc 2..4",
    "bf16 activations and fc, f32 gains",
    R3D_PRIO_ONLY, cMtpEnter, halo_rad_mtp_enter, halo_rad_mtp_enter_scratch, nullptr, nullptr, r3d_shape_mtp_enter),

ROW_DEV_NOTUNE("mtp_enter_e4m3", "mtp_enter", "norm",
    "the MTP head's entry with fc_hidden and fc_embedding stored as E4M3 rows: half the bytes of the two square matrices every draft round reads",
    "any M, n a multiple of 128 up to 5734, hc 2..4",
    "bf16 activations, E4M3 fc rows with f32 128-column group scales in each row's tail, f32 gains",
    R3D_PRIO_ONLY, cMtpEnterE4m3, halo_rad_mtp_enter, halo_rad_mtp_enter_scratch, halo_rad_layout_mtp_e4m3, halo_rad_relayout_mtp_e4m3, r3d_shape_mtp_enter, halo_rad_unrelayout_mtp_e4m3),

ROW_DEV_NOTUNE("hc_read_bf16", "hc_read", "norm",
    "grouped rmsnorm, the low-rank read gate, the stream mean, the per-branch write gains and the fp8 twin of the block input -- in two launches",
    "any M; n a multiple of 128 and at most 7552; hc 2..4; any lowrank; group 0 or 128",
    "bf16 stream and mixing matrices, f32 gain, bf16 out, E4M3 + f32 scale for the optional twin",
    R3D_PRIO_ONLY, cHcRead, r3d_rad_hc_read, r3d_rad_hc_read_scratch, nullptr, nullptr, r3d_shape_hc_read),

ROW_DEV_NOTUNE("hc_read_e4m3", "hc_read", "norm",
    "hc_read with the two mixing matrices stored as E4M3 rows -- half their bytes, the largest weight stream a decode step reads after the experts -- in the same two launches",
    "any M; n a multiple of 512 and at most 7552; hc 2..4; lowrank a multiple of 64 up to 512; group 0 or 128",
    "bf16 stream, E4M3 mixing matrices with f32 scales in each row (128-column groups for mix_down, a quarter row for mix_up), f32 gain, bf16 out, E4M3 + f32 scale for the twin",
    R3D_PRIO_ONLY, cHcReadE4m3, r3d_rad_hc_read, r3d_rad_hc_read_scratch, halo_rad_layout_hc_e4m3, halo_rad_relayout_hc_e4m3, r3d_shape_hc_read, halo_rad_unrelayout_hc_e4m3),

ROW_DEV_NOTUNE("hc_write_read_bf16", "hc_write_read", "norm",
    "the previous connection's hc_write folded into hc_read_bf16's first launch: one launch fewer a connection at decode",
    "any M; n a multiple of 128 and at most 7552; hc 2..4; any lowrank; group 0 or 128",
    "as hc_read_bf16, plus bf16 inj_prev",
    R3D_PRIO_ONLY, cHcRead, r3d_rad_hc_write_read, r3d_rad_hc_read_scratch, nullptr, nullptr, r3d_shape_hc_write_read),

ROW_DEV_NOTUNE("hc_write_read_e4m3", "hc_write_read", "norm",
    "the previous connection's hc_write folded into hc_read_e4m3's first launch: one launch fewer a connection at decode",
    "any M; n a multiple of 512 and at most 7552; hc 2..4; lowrank a multiple of 64 up to 512; group 0 or 128",
    "as hc_read_e4m3, plus bf16 inj_prev",
    R3D_PRIO_ONLY, cHcReadE4m3, r3d_rad_hc_write_read, r3d_rad_hc_read_scratch, halo_rad_layout_hc_e4m3, halo_rad_relayout_hc_e4m3, r3d_shape_hc_write_read, halo_rad_unrelayout_hc_e4m3),
ROW_DEV("ar_hc_write", "ar_hc_write", "norm",
    "the two-rank all-reduce and the gated residual's write that always follows it, in one kernel: h[s] += inj[s] * y over the reduced y",
    "exactly 2 ranks; n a multiple of 8 and y unpitched, because y is the message and a block pushes it as 16B words; the stream pitch a multiple of 8; hc 2..8; either wire, chosen by `wire` -- the rotated 6-bit payload additionally needs M*n to be a multiple of 64",
    "bf16 throughout; the sum rounded to bf16 exactly as the standalone all-reduce of the SAME wire stores it and the write in hc_write's arithmetic over that bf16 value -- byte-identical to the pair it replaces",
    R3D_PRIO_ONLY, cHaloArHcWrite, ROW(tHaloAr), nullptr, halo_rad_ar_ln_init, halo_rad_ar_fini, halo_rad_ar_hc_write, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_hc_write_4rank", "ar_hc_write", "norm",
    "the four-rank exact all-reduce and the gated residual's write that follows it, in one kernel: h[s] += inj[s] * y over the reduced y",
    "exactly 4 ranks, all peer-accessible; exact wire only; n a multiple of 8 and y unpitched, because y is the message and a block pushes it as 16B words; the stream pitch a multiple of 8; hc 2..8; the wide one-shot's handshake, slots and block partition, on an instance keyed by its own M bound -- the wide family's flag/seq/slot discipline is what lets it share a stream, or an instance where the keys agree, with the plain all-reduce; cudagraph-safe",
    "bf16 throughout; the sum in fp32 in ascending rank order and rounded to bf16 exactly as the four-rank exact all-reduce stores it, and the write in hc_write's arithmetic over that bf16 value -- byte-identical to the pair it replaces",
    R3D_PRIO_ONLY, cHaloArHcWrite4, ROW(tHaloAr), nullptr, halo_rad_ar_hc_wide_init, halo_rad_ar_fini, halo_rad_ar_hc_write_4rank, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_gather_hc_write", "ar_gather_hc_write", "norm",
    "moe_gather folded in front of ar_hc_write: each block sums its words' tokens back from the routed experts' rows, keeps the result as its message, and then reduces and writes exactly as ar_hc_write does",
    "exactly 2 ranks; n a multiple of 8, y unpitched and y_expert's pitch a multiple of 8, because both move as 16B words; top_k <= 64; the stream pitch a multiple of 8; hc 2..8; either wire, chosen by `wire` -- the rotated 6-bit payload additionally needs M*n to be a multiple of 64 and builds its slot table in LDS, widening the grid until a block's table fits",
    "bf16 throughout; the gather's sums and narrows are moe_gather's (round-to-nearest-even, the shared arm's product rounded before the add), the reduction and the write ar_hc_write's on the same wire -- byte-identical to the three kernels it replaces",
    R3D_PRIO_ONLY, cHaloArGatherHcWrite, ROW(tHaloAr), nullptr, halo_rad_ar_ln_init, halo_rad_ar_fini, halo_rad_ar_gather_hc_write, halo_rad_ar_gather_hc_write_scratch, nullptr, nullptr, nullptr, nullptr, r3d_fuse_ar_gather_hc_write),

ROW_DEV("ar_gather_hc_write_4rank", "ar_gather_hc_write", "norm",
    "moe_gather folded in front of the four-rank ar_hc_write: each block sums its words' tokens back from the routed experts' rows, keeps the result as its message and pushes it, and then reduces and writes exactly as ar_hc_write_4rank does",
    "exactly 4 ranks, all peer-accessible; exact wire only; n a multiple of 8, y unpitched and y_expert's pitch a multiple of 8, because both move as 16B words; top_k <= 64; the stream pitch a multiple of 8; hc 2..8; the wide one-shot's handshake and slots, on an instance keyed by its own M bound as ar_hc_write_4rank's is; the grid widened until a block's slot table fits in LDS, or the inverse table in the scratch where that would take more blocks than the reduction asks for; cudagraph-safe",
    "bf16 throughout; the gather's sums and narrows are moe_gather's (round-to-nearest-even, the shared arm's product rounded before the add), the sum in fp32 in ascending rank order and rounded to bf16 exactly as the four-rank exact all-reduce stores it, and the write in hc_write's arithmetic over that bf16 value -- byte-identical to the three kernels it replaces",
    R3D_PRIO_ONLY, cHaloArGatherHcWrite4, ROW(tHaloAr), nullptr, halo_rad_ar_hc_wide_init, halo_rad_ar_fini, halo_rad_ar_gather_hc_write_4rank, halo_rad_ar_gather_hc_write_scratch, nullptr, nullptr, nullptr, nullptr, r3d_fuse_ar_gather_hc_write),

/* ------------------------------------------------------------------ r3d_inkling.hip
 *
 * Inkling 2's drafter-side fusions, ported from libr4d (r4d_inkling.hip) for RDNA3. The kernels
 * are libr4d's arithmetic over the library's own wave sums, so a row's bytes do not depend on
 * the plugin; the chain tag keeps libr4d's spelling for the engine's chained dispatch.
 */
ROW_DEV_NOTUNE("loop_ctl_bf16", "loop_ctl", "elem",
    "Inkling 2 fused controller: two weightless RMS norms, down projection into f32 scratch, gain and forget projections, tanh and gated blend",
    "M <= 16, n <= 8192, rank <= 256; two chained launches",
    "bf16 x, msg, w_down, w_gain, w_forget and y",
    R3D_PRIO_ONLY, cLoopCtl, r3d_rad_loop_ctl, r3d_rad_loop_ctl_scratch, nullptr, nullptr, r3d_shape_loop_ctl),

ROW_DEV_NOTUNE("loop_ctl_blend_bf16", "loop_ctl_blend", "elem",
    "Inkling 2 controller elementwise tail: (1 - tanh(fp)) * x + tanh(gp) * msg",
    "any M and n",
    "bf16 x, msg, gp, fp and y",
    R3D_PRIO_ONLY, cLoopCtlBlend, r3d_rad_loop_ctl_blend, nullptr, nullptr, nullptr, r3d_shape_loop_ctl_blend),

ROW_DEV_NOTUNE("plane_copy_bf16", "plane_copy", "elem",
    "copy ref->shape[0] rows of width n from src to dst across [M, n] and [1, MT, n] planes",
    "any M and n; 16-byte vectorised when n and pitches are multiples of 8",
    "bf16 src, ref and dst",
    R3D_PRIO_ONLY, cLoopCtlBlend, r3d_rad_plane_copy, nullptr, nullptr, nullptr, r3d_shape_plane_copy),

ROW_DEV_NOTUNE("kv_clip_norm_store_bf16", "kv_clip_norm_store", "attn",
    "Inkling 2 fused K L2 clip + V weightless RMS norm + paged bf16 KV cache scatter, 1 wave/head",
    "head_dim <= 256 and a multiple of 4; negative or out-of-range slots are skipped",
    "bf16 k, v and kv_cache; i32 slot_mapping",
    R3D_PRIO_ONLY, cKvClipNormStoreBf16, r3d_rad_kv_clip_norm_store, nullptr, nullptr, nullptr, r3d_shape_kv_clip_norm_store),

ROW_DEV_NOTUNE("kv_clip_norm_store_i8", "kv_clip_norm_store", "attn",
    "Inkling 2 fused K L2 clip + V weightless RMS norm + paged int8 KV cache scatter, 1 wave/head",
    "head_dim <= 256 and a multiple of 4; negative or out-of-range slots are skipped",
    "bf16 k and v; int8 kv_cache with per-head f16 scales; i32 slot_mapping",
    R3D_PRIO_ONLY, cKvClipNormStoreI8, r3d_rad_kv_clip_norm_store, nullptr, nullptr, nullptr, r3d_shape_kv_clip_norm_store),

ROW_DEV_NOTUNE("qr_l2_clip_bf16", "qr_l2_clip", "elem",
    "Inkling 2 fused Q and R per-group L2 clip with optional position tau, one wave per group",
    "gq dividing nq, gr dividing nr; optional position tau applied equally to both Q and R",
    "bf16 xq, wq, xr, wr, yq and yr; optional i32 positions",
    R3D_PRIO_ONLY, cQrL2Clip, r3d_rad_qr_l2_clip, nullptr, nullptr, nullptr, r3d_shape_qr_l2_clip),

/* ------------------------------------------------------------------ r3d_mla.hip
 *
 * mla_attn's three forms over the shared latent cache. The wave row is libr4d's vectorised kernel
 * ported whole; the matrix and rows rows land over the same kernel at their own head bands --
 * libr4d's WMMA tile forms are deferred to RDNA3's fragment rewrite (r3d_mla.hip's header says
 * why), so those rows state the arithmetic they run, not the tiling they borrow. The E4M3 rows
 * decode each key exactly at the load; every E4M3 value is a bf16, so the arithmetic past the
 * load is the bf16 rows'.
 */
ROW_DEV_NOTUNE("mla_attn_bf16", "mla_attn", "attn",
    "absorbed MLA with a shared latent cache and split history",
    "latent_dim=512, heads<=64, block_size=4",
    "bf16 Q/cache/output, f32 softmax and partials",
    R3D_PRIO_ONLY, cMlaAttn, r3d_rad_mla_attn, r3d_rad_mla_attn_scratch, nullptr, nullptr, r3d_shape_mla_attn),

ROW_DEV_NOTUNE("mla_attn_matrix_bf16", "mla_attn", "attn",
    "head-band latent attention with FP32 softmax: the vectorised wave kernel at the matrix row's band (libr4d's WMMA head-tiled form is deferred to RDNA3's fragment rewrite, r3d_mla.hip)",
    "latent_dim=512, heads a multiple of 8, block_size=4",
    "bf16 operands, f32 softmax and partials",
    R3D_PRIO_ONLY + 1, cMlaMatrix, r3d_rad_mla_attn_matrix, r3d_rad_mla_attn_scratch, nullptr, nullptr, r3d_shape_mla_attn),

ROW_DEV_NOTUNE("mla_attn_rows_bf16", "mla_attn", "attn",
    "row-split latent attention for GLM's prefill, a rank holding every head of its rows: the vectorised wave kernel at the rows row's band (libr4d's WMMA row-tiled form is deferred to RDNA3's fragment rewrite, r3d_mla.hip)",
    "latent_dim=512, heads=64, block_size=4",
    "bf16 operands, f32 softmax and partials",
    R3D_PRIO_ONLY + 2, cMlaRows, r3d_rad_mla_attn_rows, r3d_rad_mla_attn_scratch, nullptr, nullptr, r3d_shape_mla_attn),

ROW_DEV_NOTUNE("mla_attn_rows_fp8kv", "mla_attn", "attn",
    "mla_attn_rows_bf16 over an E4M3 latent cache, each key decoded exactly to bf16 at the load",
    "latent_dim=512, heads=64, block_size=4",
    "bf16 Q/output, fp8-e4m3 cache at descale 1; f32 softmax and partials",
    R3D_PRIO_ONLY + 5, cMlaRowsFp8, r3d_rad_mla_attn_rows_fp8kv, r3d_rad_mla_attn_scratch, nullptr, nullptr, r3d_shape_mla_attn),

ROW_DEV_NOTUNE("mla_attn_matrix_fp8kv", "mla_attn", "attn",
    "mla_attn_matrix_bf16 over an E4M3 latent cache, each key decoded exactly to bf16 at the load",
    "latent_dim=512, heads a multiple of 8, block_size=4",
    "bf16 Q/output, fp8-e4m3 cache at descale 1; f32 softmax and partials",
    R3D_PRIO_ONLY + 4, cMlaMatrixFp8, r3d_rad_mla_attn_matrix_fp8kv, r3d_rad_mla_attn_scratch, nullptr, nullptr, r3d_shape_mla_attn),

ROW_DEV_NOTUNE("mla_attn_fp8kv", "mla_attn", "attn",
    "mla_attn_bf16 over an E4M3 latent cache, each key decoded exactly at the load",
    "latent_dim=512, heads<=64, block_size=4",
    "bf16 Q/output, fp8-e4m3 cache at descale 1, f32 softmax and partials",
    R3D_PRIO_ONLY + 3, cMlaAttnFp8, r3d_rad_mla_attn_fp8kv, r3d_rad_mla_attn_scratch, nullptr, nullptr, r3d_shape_mla_attn),

/* The decompressed prefill chain's expand, gate and pack rows (worker H's ledger, from libr4d).
 * All four are vectorised f32 element-wise kernels, ported verbatim but for the launch path;
 * mla_expand_paged_bf16's offset operand is a host praw the launcher reads on the host, so the
 * row loop builds that case by hand (build_mla_expand_paged) and check_mla_expand_paged carries
 * the value checks against the host fold -- libref has no row for these ops. */
ROW_DEV_NOTUNE("mla_expand_paged_bf16", "mla_expand_paged", "attn",
    "the latent cache's block rows through kv_b into the decompressed prefill's scratch page",
    "latent_dim=512, rope_dim=64, heads<=64, block_size<=256; one page table a sequence",
    "bf16 cache, weights and output; fp32 arithmetic",
    R3D_PRIO_ONLY, cMlaExpandPaged, r3d_rad_mla_expand_paged, nullptr, nullptr, nullptr, r3d_shape_mla_expand_paged),

ROW_DEV_NOTUNE("mla_gate_slice_bf16", "mla_gate_slice", "attn",
    "the paged_store gate and rounding chain on the decompressed prefill's output row",
    "in_dim 128-512, heads<=64; pitched tensors",
    "bf16 input, gate and output; fp32 arithmetic",
    R3D_PRIO_ONLY, cMlaGateSlice, r3d_rad_mla_gate_slice, nullptr, nullptr, nullptr, r3d_shape_mla_gate_slice),

ROW_DEV_NOTUNE("mla_q_pack_bf16", "mla_q_pack", "attn",
    "the decompressed prefill's query rows into the padded 256-wide head layout",
    "heads<=64; the pad columns zero",
    "bf16 input and output",
    R3D_PRIO_ONLY, cMlaQPack, r3d_rad_mla_q_pack, nullptr, nullptr, nullptr, r3d_shape_mla_q_pack),

ROW_DEV_NOTUNE("mla_expand_rows_bf16", "mla_expand_rows", "attn",
    "the arch's row buffer's rows through kv_b into the decompressed prefill's scratch page",
    "latent_dim=512, rope_dim=64, heads<=64; the page's first rows",
    "bf16 rows, weights and output; fp32 arithmetic",
    R3D_PRIO_ONLY, cMlaExpandRows, r3d_rad_mla_expand_rows, nullptr, nullptr, nullptr, r3d_shape_mla_expand_rows),

/* The Lightning Indexer and sparse MLA rows (worker H's ledger, from libr4d). dsa_score and
 * dsa_token_score's FP8 dots are vectorised f32 here -- gfx11 has no fp8 matrix unit (the units'
 * headers say why) -- and mla_attn_sparse's prefill fast path is libr4d's WMMA form, deferred
 * with the fragment rewrite; the sparse wave kernel, libr4d's own fallback, serves every
 * geometry. */
ROW_DEV_NOTUNE("dsa_score_fp8", "dsa_score", "attn",
    "32-head FP8 index scoring over paged keys, the dots vectorised f32 (no fp8 matrix unit on RDNA3)",
    "n=128, heads=32; ragged sequences and pitched tensors",
    "E4M3 codes, f32 scales and gates",
    R3D_PRIO_ONLY, cDsaScore, r3d_rad_dsa_score, nullptr, nullptr, nullptr, r3d_shape_dsa_score),

ROW_DEV_NOTUNE("dsa_index_store_fp8", "dsa_index_store", "attn",
    "scatter indexer keys and scales, or normalise and quantise a bf16 key first",
    "n=128, block_size>=1; paged U8 cache >=132B/slot",
    "fp8_e4m3 k and f32 k_scale, or bf16 k with f32 norm weights; i32 slot_mapping, u8 cache",
    R3D_PRIO_ONLY, cDsaIndexStore, r3d_rad_dsa_index_store, nullptr, nullptr, nullptr, r3d_shape_dsa_index_store),

ROW_DEV_NOTUNE("dsa_token_score_fp8", "dsa_token_score", "attn",
    "weighted FP8 token indexer scoring, the dots vectorised f32 (no fp8 matrix unit on RDNA3)",
    "heads in {16,32,48,64}, n=128; causal remote range before window",
    "fp8_e4m3 q & paged u8 cache, f32/bf16 scales & gates, f32 score",
    R3D_PRIO_ONLY, cDsaTokenScore, r3d_rad_dsa_token_score, nullptr, nullptr, nullptr, r3d_shape_dsa_token_score),

ROW_DEV_NOTUNE("dsa_token_score_lanes_fp8", "dsa_token_score", "attn",
    "causal token scoring below 16 heads: 4-head key-sharing kernel for long window=0 rows, otherwise a thread a key with E4M3 -> f16 table and v_dot2_f32_f16",
    "n 128, heads 1..15, any window and block_size",
    "E4M3 q and cached keys, f32 scales and gates, f32 scores; libref's up to summation order",
    R3D_PRIO_ONLY, cDsaTokenScoreLanes, r3d_rad_dsa_token_score_lanes, nullptr, nullptr, nullptr, r3d_shape_dsa_token_score),

ROW_DEV_NOTUNE("dsa_token_select_i32", "dsa_token_select", "attn",
    "deterministic top-topk token selection",
    "topk>=1, window>=0, block_size>=1; causal remote union window",
    "f32 scores, i32 tables & positions, i32 slots & length",
    R3D_PRIO_ONLY, cDsaTokenSelect, r3d_rad_dsa_token_select, r3d_rad_dsa_token_select_scratch, nullptr, nullptr, r3d_shape_dsa_token_select),

ROW_DEV_NOTUNE("mla_attn_sparse_i8", "mla_attn_sparse", "attn",
    "sparse causal absorbed MLA attention over int8 KV, the wave kernel at every geometry (libr4d's WMMA prefill fast path is deferred to RDNA3's fragment rewrite, r3d_ernie_dsa.hip)",
    "heads 1..64, latent_dim=512, rope_dim in {0,64}, block_size 1..256, kv_dtype=i8",
    "bf16 q & out, i8 kv + 2xf16 half scales, optional f32/bf16 sinks, fp32 online softmax",
    R3D_PRIO_ONLY + 1, cMlaAttnSparseI8, r3d_rad_mla_attn_sparse, r3d_rad_mla_attn_sparse_scratch, nullptr, nullptr, r3d_shape_mla_attn_sparse),

ROW_DEV_NOTUNE("mla_attn_sparse_bf16", "mla_attn_sparse", "attn",
    "sparse causal absorbed MLA attention, the wave kernel at every geometry (libr4d's WMMA prefill fast path is deferred to RDNA3's fragment rewrite, r3d_ernie_dsa.hip)",
    "heads 1..64, latent_dim=512, rope_dim in {0,64}, block_size 1..256",
    "bf16 q, kv & out, optional f32/bf16 sinks, fp32 online softmax",
    R3D_PRIO_ONLY, cMlaAttnSparse, r3d_rad_mla_attn_sparse, r3d_rad_mla_attn_sparse_scratch, nullptr, nullptr, r3d_shape_mla_attn_sparse),

/* DeepSeek-V4.1's DSpark Markov walk (worker H's ledger, from libr4d): one step on a rank's
 * vocabulary shard, the fma chain, the key and the atomicMax reduction libr4d's own, so the bits
 * do not depend on the plugin. No libref oracle -- libr4d holds the kernel to a host reference
 * walk (tests/r4d_emu/test_ds41walk); the row's coverage here is the row loop's tape and the
 * shape description's geometries. */
ROW_DEV_NOTUNE("dspark_walk_step_f32", "dspark_walk_step", "dflash",
    "one step of the full-vocabulary DSpark Markov walk on a vocabulary shard: a thread a column, 128 a block, "
    "every sequence in passes of eight (their predecessor rows in LDS), the shard's best key a sequence by a wave "
    "max and one atomicMax a block; form 0 a thread reads its succ row in 16-byte pieces, form 1 the block's rows "
    "come through LDS as whole 128-byte lines (the same fma chain a thread)",
    "rank a multiple of 32 up to 512, vocab_off + N <= n_vocab, succ 16-byte aligned, keys [M, 4] / prev [M, 4 * world] "
    "f32 planes of 16-byte key slots, keys zeroed before the step",
    "f32 logits, bf16 pred / succ (widened exactly), f32 fma in rank order, u64 keys in 16-byte slots of f32 planes, i32 tokens",
    R3D_PRIO_ONLY, cDs41Walk, r3d_rad_dspark_walk_step, nullptr, nullptr, nullptr, r3d_shape_dspark_walk_step),
/* ---------------------------------- DeepSeek-V4.1's elem ops (r3d_ds41_elem.hip) --------------
 * R3D_PRIO_ONLY throughout: nothing else in this plugin implements them. */
{ "token_map_i32", "token_map", "embed",
  "ids through an id table, -1 outside [0, n_vocab)", "any M; one thread an id",
  "i32 ids, table and mapped", RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY, ROW(cDs41TokenMap), NOTUNE,
  nullptr, nullptr, r3d_rad_token_map, nullptr, nullptr, nullptr, r3d_shape_token_map },
{ "ds41_rope_rows_bf16", "ds41_rope_rows", "attn",
  "rotary from a rope_table plane over columns [off, off+rot) of each head, in place",
  "any M, heads and head_dim, gptj or neox, inverse 0/1; one thread a pair",
  "bf16 x, f32 cos_sin, i32 positions", RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY, ROW(cDs41RopeRows),
  NOTUNE, nullptr, nullptr, r3d_rad_ds41_rope_rows, nullptr, nullptr, nullptr, r3d_shape_rope_rows },
{ "softmax_pool_bf16", "softmax_pool", "attn",
  "channel-wise softmax pooling of ratio rows into one entry",
  "any M and n, ratio 1..64; one thread a (entry, channel)", "f32 stage, bf16 out, i32 page",
  RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY, ROW(cDs41SoftmaxPool), NOTUNE,
  nullptr, nullptr, r3d_rad_softmax_pool, nullptr, nullptr, nullptr, r3d_shape_softmax_pool },
{ "entry_store_bf16", "entry_store", "attn", "one entry a block into a paged cache",
  "any M, n and block_size; one thread an element (format e4m3_*: a block of an entry, packed by "
  "rad_kv_fp8.h, libref's bytes)", "bf16 x, bf16 or E4M3 cache, i32 page",
  RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY, ROW(cDs41EntryStore), NOTUNE,
  nullptr, nullptr, r3d_rad_entry_store, nullptr, nullptr, nullptr, r3d_shape_entry_store },
{ "ds41_vit_rope2d_bf16", "ds41_vit_rope2d", "attn",
  "DeepSeek-V4.1 tower shared-ladder 2-D rotary, q and k of a fused qkv",
  "one workgroup a row; head_dim a multiple of 4",
  "bf16 or f32 qkv in place; i32 coordinates", RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY,
  ROW(cDs41VitRope), NOTUNE, nullptr, nullptr, r3d_rad_ds41_vit_rope2d, nullptr, nullptr, nullptr,
  r3d_shape_ds41_vit_rope2d },
{ "ds41_pack3x3_bf16", "ds41_pack3x3", "vision",
  "3x3 zero-padded pack of complete raster patch grids",
  "one workgroup an output row; merge 2 or 3",
  "bf16 or f32 x and y; i32 coordinates", RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY,
  ROW(cDs41Pack), NOTUNE, nullptr, nullptr, r3d_rad_ds41_pack3x3, nullptr, nullptr, nullptr,
  r3d_shape_ds41_pack3x3 },
{ "ds41_span_rows_bf16", "ds41_span_rows", "vision",
  "learned span rows into the typed-row table",
  "n <= 16384; one thread an element",
  "bf16 weights and table", RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY,
  ROW(cDs41SpanRows), NOTUNE, nullptr, nullptr, r3d_rad_ds41_span_rows, nullptr, nullptr, nullptr,
  r3d_shape_ds41_span_rows },
{ "embed_lookup_planes_bf16", "embed_lookup_planes", "vocab",
  "embedding gather from a table's affine planes, read in place (no layout hook)",
  "any M, n_embd a multiple of group; one thread an element of a gathered row",
  "i8 u8 i4 u4 codes; f32 f16 bf16 fp8_e4m3 e8m0 scale; optional i8 u8 f32 f16 bf16 fp8_e4m3 "
  "table; i32 tokens; bf16 x",
  RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY, ROW(cDs41EmbedPlanes), NOTUNE,
  nullptr, nullptr, r3d_rad_embed_lookup_planes, nullptr, nullptr, nullptr,
  r3d_shape_embed_lookup_planes },
/* ---------------------------------- The mHC family (r3d_mhc.hip) -------------------------------
 * R3D_PRIO_ONLY throughout. The two fused chains land as plain rows: r4d's `replaces` fuse hooks
 * are an engine-side mechanism libr3d does not carry; the rows compute the same op as their chain
 * of rows, byte for byte (r4d_fuse.cpp declares the identity; rad-kbench's fusion oracle runs it). */
{ "mhc_mix_bf16", "mhc_mix", "norm",
  "mHC RMS-scaled projection, gates and Sinkhorn mixing, pre gates out",
  "any M and n, hc 2..8, iterations 1..256; 1024-column chunk partials in scratch, then a wave a "
  "row (one wave a row walking the chunks without scratch, the same bits)",
  "bf16 h, f32 fn, scale, base, pre, post and comb", RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY,
  ROW(cDs41MhcMix), NOTUNE, nullptr, nullptr, r3d_rad_mhc_mix, r3d_rad_mhc_mix_scratch, nullptr,
  nullptr, r3d_shape_mhc_mix },
{ "mhc_collapse_bf16", "mhc_collapse", "norm", "x = sum over streams of pre[j] h[j]",
  "any M and n, hc 2..8; eight columns a thread on 16-byte rows", "bf16 h and x, f32 pre",
  RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY, ROW(cDs41MhcCollapse), NOTUNE,
  nullptr, nullptr, r3d_rad_mhc_collapse, nullptr, nullptr, nullptr, r3d_shape_mhc_collapse },
{ "mhc_collapse_rmsnorm_bf16", "mhc_collapse_rmsnorm", "norm",
  "x = sum over streams of pre[j] h[j], then y = rmsnorm(x), in one pass",
  "any M and n, hc 2..8; rmsnorm_bf16's workgroup a row (r3dh_act_threads)",
  "bf16 h, x and y, f32 pre, f32 or bf16 w", RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY,
  ROW(cDs41CollapseNorm), NOTUNE, nullptr, nullptr, r3d_rad_mhc_collapse_rmsnorm, nullptr,
  nullptr, nullptr, r3d_shape_mhc_collapse_rmsnorm },
{ "mhc_post_collapse_rmsnorm_bf16", "mhc_post_collapse_rmsnorm", "norm",
  "out = post[k] x + sum_j comb[j,k] h[j], xc = sum_k pre[k] out[k], y = rmsnorm(xc), in one pass",
  "M 1..65535, n 1..16384, hc 2..8; rmsnorm_bf16's workgroup a row (r3dh_act_threads)",
  "bf16 x, h, out, xc and y, f32 post, comb and pre, f32 or bf16 w", RAD_DOMAIN_DEVICE,
  R3D_PRIO_ONLY, ROW(cDs41PostCollapseNorm), NOTUNE, nullptr, nullptr,
  r3d_rad_mhc_post_collapse_rmsnorm, nullptr, nullptr, nullptr,
  r3d_shape_mhc_post_collapse_rmsnorm },
/* ---------------------------------- DeepSeek-V4.1's sparse indexer (r3d_ds41_sparse.hip) -------
 * R3D_PRIO_ONLY. The rows' r4d prose names the WMMA prefill form for index_score; r3d runs the
 * scalar kernel at every height (libref's bits everywhere -- see r3d_ds41_sparse.hip). */
{ "ds41_attn_sparse_sink_d512_bf16", "attn_sparse_sink", "attn",
  "latent attention (key = value) over the window keys and selected compressed entries, per-head "
  "sinks; libref's key order and roundings, so libref's bits at every height",
  "dim 512, any heads, window <= 1024, topk <= 2048, ratio 0..64; the scalar workgroup form, "
  "head group 1/2/4/8 by row count, one or two d halves",
  "bf16 q, caches and out, or an E4M3 compressed cache (latent_format e4m3_e4m3_16: widened as "
  "read to the bf16 cache's words, its bits in every form); f32 sinks; i32 tables, positions, "
  "selections",
  RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY, ROW(cDs41AttnSparseSink), NOTUNE,
  nullptr, nullptr, r3d_rad_ds41_attn_sparse_sink, nullptr, nullptr, nullptr,
  r3d_shape_attn_sparse_sink },
{ "ds41_index_score_d128_bf16", "index_score", "attn",
  "indexer score sum_h relu(q_h.k_j) w_h over a paged index cache, libref's roundings and order",
  "dim 128, any heads, ratio 1..16, row_part; a thread an entry (1, 2, 4 or 8 waves an entry "
  "group by grid size), -inf past (pos+1)/ratio without reading keys",
  "bf16 q, w and cache, or an E4M3 cache (key_format e4m3_ue8m0_32: widened as read, the bf16 "
  "cache's bits); i32 tables and positions; f32 score",
  RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY, ROW(cDs41IndexScore), NOTUNE,
  nullptr, nullptr, r3d_rad_ds41_index_score, nullptr, nullptr, nullptr,
  r3d_shape_index_score },
{ "ds41_index_candidates", "index_candidates", "select",
  "two-level top-k level one: block maxima, newest block pinned, exact top topk_blocks by radix "
  "select, ties to the lower block",
  "any width and block; one 1024-thread block a row",
  "f32 score, i32 positions and keep (a bit a block, a wave's ballot a word)",
  RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY, ROW(cDs41IndexCand), NOTUNE,
  nullptr, nullptr, r3d_rad_ds41_index_candidates, nullptr, nullptr, nullptr,
  r3d_shape_index_candidates },
{ "ds41_index_topk", "index_topk", "select",
  "exact top-k passed positions by radix select, ties to the lower position, ascending, -1 fill",
  "any width and topk; one 1024-thread block a row, or at <= 16 rows over >= 4 chunks of 8192 "
  "positions (topk <= 2048) a chunk-parallel pass and a merge (scratch)",
  "f32 score, i32 keep (a bit a block), positions and sel",
  RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY, ROW(cDs41IndexTopk), NOTUNE,
  nullptr, nullptr, r3d_rad_ds41_index_topk, r3d_rad_ds41_index_topk_scratch, nullptr, nullptr,
  r3d_shape_index_topk },
/* DeepSeek-V4.1's elem ops (libr4d/r4d_ds41_elem.hip, worker G-tail's ledger): Engram's gated
 * write, the simplest body of the nine (batch D1; the harness lands with it). R3D_PRIO_ONLY, as
 * libr4d ranks the family: nothing else in this plugin implements the op. The row is a tolerance
 * contract, not a roundtrip: the kernel's reduction (a lane's strided partial, the wave butterfly,
 * the eight waves in order) is a different f32 sum order than libref's serial one. The file-naming
 * collision note (r3d_ds41_elem_g.hip vs port2/h-mla-ds41's r3d_ds41_elem.hip) is in the unit's
 * header. */
ROW_DEV_NOTUNE("stream_gate_add_bf16", "stream_gate_add", "norm",
    "Engram's normalised-dot sigmoid gate, out = h + gate v per stream",
    "any M and n, hc 1..16; one workgroup a (row, stream)",
    "bf16 h, k, v and out (rows may be pitched column slices), f32 w and arithmetic",
    R3D_PRIO_ONLY, cDs41StreamGate, r3d_rad_stream_gate_add, nullptr, nullptr, nullptr,
    r3d_shape_stream_gate_add),

/* DeepSeek-V4.1's elem ops, batch D2: the quantise-dequantise roundtrip, one row a format (r4d
 * verbatim). BITWISE contract: the kernel's x bytes must equal libref's ref_quant_roundtrip byte
 * for byte (the harness checks exactly that; a mismatch means the row is not landed, never a
 * tolerance relaxation). No `replaces` field on these rows (only the fused roundtrip rows carry
 * one), so the fuse question does not touch them. */
ROW_DEV_NOTUNE("quant_roundtrip_fp8_bf16", "quant_roundtrip", "quant",
    "block-scaled E4M3 quantise-dequantise in place, ue8m0 or f32 scale",
    "any M, n a multiple of block; a lane group a block up to 32 (powers of two), else a thread",
    "bf16 x, f32 arithmetic",
    R3D_PRIO_ONLY, cDs41QuantFp8, r3d_rad_quant_roundtrip, nullptr, nullptr, nullptr,
    r3d_shape_quant_roundtrip),

ROW_DEV_NOTUNE("quant_roundtrip_fp4_bf16", "quant_roundtrip", "quant",
    "block-scaled e2m1 quantise-dequantise in place, ue8m0 or e4m3 scale",
    "any M, n a multiple of block; a lane group a block up to 32 (powers of two), else a thread",
    "bf16 x, f32 arithmetic",
    R3D_PRIO_ONLY, cDs41QuantFp4, r3d_rad_quant_roundtrip, nullptr, nullptr, nullptr,
    r3d_shape_quant_roundtrip),

/* DeepSeek-V4.1's fused chains, batch D2b: rope_rows then the quant roundtrip, in place (r4d
 * verbatim). BITWISE contract: the kernel's x bytes must equal the oracle chain byte for byte.
 * THE REPLACES FIELD IS NULL HERE, DISCLOSED: r4d's rows carry r4d_fuse_rope_rows_roundtrip
 * (kernelcommon/rad_gpu_fuse.h), but the DeepSeek chain hooks are gated `#if RAD_FUSE_IS_R4D`
 * (:981) -- libr3d never instantiates them, and flipping that shared flag (or editing kernelcommon,
 * which serves four plugins) is outside this batch's scope. The row functions fully without the
 * fuse hint; the engine's rope-chain fusion stays an r4d-only capability until a follow-up ports
 * libr3d's fuse surface (the batch-11 gate-quant fuse on the other branch is that precedent). */
ROW_DEV_NOTUNE("rope_rows_roundtrip_fp8_bf16", "rope_rows_roundtrip", "attn",
    "rope_rows then an E4M3 quant_roundtrip, in place, in one pass",
    "any M; a thread a column, the gptj partner by a lane shuffle (head_dim and off even, block a "
    "power of two <= 32); else rope_rows and quant_roundtrip as two launches",
    "bf16 x, f32 cos_sin, i32 positions",
    R3D_PRIO_ONLY, cDs41RopeRtFp8, r3d_rad_rope_rows_roundtrip, nullptr, nullptr, nullptr,
    r3d_shape_rope_rows_roundtrip),

ROW_DEV_NOTUNE("rope_rows_roundtrip_fp4_bf16", "rope_rows_roundtrip", "attn",
    "rope_rows then an e2m1 quant_roundtrip, in place, in one pass",
    "any M; a thread a column, the gptj partner by a lane shuffle (head_dim and off even, block a "
    "power of two <= 32); else rope_rows and quant_roundtrip as two launches",
    "bf16 x, f32 cos_sin, i32 positions",
    R3D_PRIO_ONLY, cDs41RopeRtFp4, r3d_rad_rope_rows_roundtrip, nullptr, nullptr, nullptr,
    r3d_shape_rope_rows_roundtrip),

/* DeepSeek-V4.1's router rows, batch D3 (r4d verbatim). NO replaces field on these rows (verified
 * in r4d_ds41_elem.inc -- the fuse question does not touch them). The contract is the port itself:
 * the kernel's ids and weights bytes must equal the documented arithmetic bitwise -- checked in
 * check_router_scored_topk_numerics against a host transcription of the kernel's own arithmetic
 * (rad_host's exp/log1p definitions ARE the kernel's ds_exp/ds_log1p contract), with libref as a
 * bitwise cross-check where it is bitwise-compatible (sigmoid, softmax) and a disclosed tight
 * band for sqrtsoftplus, whose libref leg runs glibc's float routines (ref_glm.cpp:40) -- the
 * cross-release instability abi/rad_host_common.h:22-24 documents. The row is not landed on that
 * weaker leg. */
ROW_DEV_NOTUNE("router_scored_topk_f32", "router_scored_topk", "moe",
    "correction-bias routing over sigmoid, sqrt(softplus) or softmax scores",
    "single group, experts <= 512, top_k <= 32; one wave a row",
    "f32 logits, bias and weights; i32 ids",
    R3D_PRIO_ONLY, cDs41RouterScored, r3d_rad_router_scored_topk, nullptr, nullptr, nullptr,
    r3d_shape_router_scored_topk),

ROW_DEV_NOTUNE("router_scored_topk_vl_f32", "router_scored_topk_vl", "moe",
    "correction-bias routing with a second bias for image-span rows",
    "single group, experts <= 512, top_k <= 32; one wave a row",
    "f32 logits, bias and bias_vl and weights; i32 mask and ids",
    R3D_PRIO_ONLY, cDs41RouterScoredVL, r3d_rad_router_scored_topk_vl, nullptr, nullptr, nullptr,
    r3d_shape_router_scored_topk_vl),

};
#undef ROW_DEV_NOTUNE
#undef ROW_DEV
#undef D_0
#undef D_1
#undef D_2
#undef D_3
#undef D_4
#undef D_5
#undef D_6
#undef D_7


/* ================================================================== the exports
 *
 * The two exports every plugin needs, the four that make a kernel library, and rad_kernel_concurrent
 * and rad_kernel_chain.
 *
 * `rad_kernel_collective` answers for the collective rows (the r3dh_ar_ family, ported from libhalo) and
 * their `_host` twins; every other row is single-GPU.
 */
/* ================================================================================ the host twins
 *
 * Without peer access, the same collectives run with their mailbox in host memory. Every row using
 * one of the three all-reduce inits gets a twin: same op, kernel, launch, fini, priority and tuning
 * axes, `_host` appended to its name, device.p2p == 1 turned into device.p2p == 0, and the init
 * that puts every rank's exchange buffers in pinned host memory (halo_ar_entry.hip, build). Exactly
 * one of a pair matches any machine.
 *
 * Twins are derived, so they cannot drift from the table. A collective row that does not require
 * device.p2p == 1 gets no twin, and halo_selftest fails it. */
namespace {

struct HostTwin {
    RadKernelInfo              info;
    std::string                name, computes, shape;
    std::vector<RadConstraint> c;
};

RadInitFn host_init_for(RadInitFn f) {
    if (f == halo_rad_ar_init)         return halo_rad_ar_host_init;
    if (f == halo_rad_ar_ln_init)      return halo_rad_ar_ln_host_init;
    if (f == halo_rad_ar_hc_wide_init) return halo_rad_ar_hc_wide_host_init;
    return nullptr;
}

std::string replaced(std::string s, const char* from, const char* to) {
    const size_t at = s.find(from);
    if (at != std::string::npos) s.replace(at, std::strlen(from), to);
    return s;
}

const std::vector<HostTwin>& host_twins() {
    static const std::vector<HostTwin> v = [] {
        std::vector<HostTwin> t;
        for (const RadKernelInfo& k : kKernels) {
            const RadInitFn init = host_init_for(k.init);
            if (!init) continue;
            HostTwin h;
            h.c.assign(k.constraints, k.constraints + k.n_constraints);
            int p2p = 0;
            for (RadConstraint& c : h.c)
                if (!std::strcmp(c.key, RAD_FACT_P2P) && c.op == RAD_C_EQ && c.ival == 1) {
                    c.ival = 0;
                    ++p2p;
                }
            if (p2p != 1) continue;
            h.info = k;
            h.info.init = init;
            h.name = std::string(k.name) + "_host";
            h.computes = k.computes;
            if (h.computes.find("over P2P IPC scratch") != std::string::npos)
                h.computes = replaced(h.computes, "over P2P IPC scratch",
                                      "through a pinned host-memory mailbox");
            else
                h.computes += ", exchanged through a pinned host-memory mailbox";
            h.shape = replaced(replaced(k.shape, "all peer-accessible", "no peer access needed"),
                               "peer-accessible", "no peer access needed");
            t.push_back(std::move(h));
        }
        /* The strings are pointed into only once the vector has stopped growing. */
        for (HostTwin& h : t) {
            h.info.name          = h.name.c_str();
            h.info.computes      = h.computes.c_str();
            h.info.shape         = h.shape.c_str();
            h.info.constraints   = h.c.data();
            h.info.n_constraints = (int)h.c.size();
        }
        return t;
    }();
    return v;
}

}  /* namespace */

static const RadKernelSchemaSubset& plugin_schemas(void) {
    static const RadKernelSchemaSubset sub =
        rad_build_kernel_schema_subset(kKernels, (int)(sizeof(kKernels) / sizeof(kKernels[0])));
    return sub;
}
extern "C" int rad_kernel_schema_count(void) {
    return plugin_schemas().count;
}
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    const RadKernelSchemaSubset& sub = plugin_schemas();
    if (i < 0 || i >= sub.count) return nullptr;
    return sub.items[i];
}

extern "C" int rad_kernel_count(void) {
    return (int)(sizeof(kKernels) / sizeof(kKernels[0])) + (int)host_twins().size();
}
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    const int base = (int)(sizeof(kKernels) / sizeof(kKernels[0]));
    if (i < 0 || i >= rad_kernel_count()) return nullptr;
    if (i < base) return &kKernels[i];
    return &host_twins()[(size_t)(i - base)].info;
}

/* Which rows touch nothing but their operands and the scratch they were handed (rad_abi.h), as
 * libhalo's rule (libhalo/halo_rows.cpp, rad_kernel_concurrent): everything except the rows that
 * keep state between launches. A scratch hook is no reason to order a row: the engine runs two
 * launches at once only when their operands and scratch do not overlap (rad_abi.h), so a GEMM's
 * split-K partials and the split-KV attention partials cannot collide.
 *
 * The exceptions:
 *   ministral_rope_*     validates the position metadata into its scratch before the data launch
 *                        (libhalo's `ministral_rope_`)
 *   gemm_nt_q_w4a16asym_m64, gemm_nt_q_w5a16_m64
 *                        their split-K partials live in one file-static grow-only pool shared by
 *                        every launch (r3d_gemm_w4a16_nt_m64.hip, r3d_gemm_w5a16_nt_m64.hip)
 * A new row with state kept between launches belongs in this list. */
extern "C" int rad_kernel_concurrent(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    if (k->family && std::strcmp(k->family, "ar") == 0) return 0;
    static const char* const kStateful[] = {
        "ar_", "ministral_rope_", "gemm_nt_q_w4a16asym_m64", "gemm_nt_q_w5a16_m64", "lora_",
    };
    for (const char* p : kStateful)
        if (std::strncmp(k->name, p, std::strlen(p)) == 0) return 0;
    return 1;
}

/* Which rows are collectives (rad_abi.h): every row whose init builds the all-reduce family's
 * exchange buffers, peer flags and handshake (standalone all-reduces and gathers, and norms and hc
 * writes with one folded in), plus each `_host` twin. Keyed on the init, since a cross-rank kernel
 * cannot run without the instance only these build. */
extern "C" int rad_kernel_collective(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k || !k->init) return 0;
    const bool coll = host_init_for(k->init) != nullptr || k->init == halo_rad_ar_host_init ||
                      k->init == halo_rad_ar_ln_host_init || k->init == halo_rad_ar_hc_wide_host_init;
    if (!coll) return 0;
    /* The rows that end the engine's link hold themselves, through `link_gate`, as soon as the
     * peers' pushes have landed over P2P (RAD_LINK_ENDED); through the host mailbox they leave it
     * to the engine (`in->host` keeps `early` 0, so the launch returns RAD_OK and the barrier
     * release stands).
     *
     * Invariant: a launch joins this list only if its device kernel calls halo_ar_link_landed on
     * every path after its last handshake. A row answering 2 whose kernel does not decrement
     * leaves the gate odd, and every yielding DMA list on that card waits forever. The one-shot
     * family releases after its single handshake, the two-shot family after its second (its
     * reduce is fused with the phase-2 push); the 3- and 8-rank entries pass no gate and answer
     * 1. */
    static const RadLaunchFn kReleasing[] = {
        halo_rad_ar_hc_write, halo_rad_ar_gather_hc_write,
        halo_rad_ar_oneshot_4rank_exact, halo_rad_ar_twoshot_4rank_exact,
        halo_rad_ar_twoshot_4rank_ti8, halo_rad_ar_gather_4rank,
        halo_rad_ar_hc_write_4rank, halo_rad_ar_gather_hc_write_4rank,
        halo_rad_ar_rmsnorm_quant_i8_4rank,
    };
    for (RadLaunchFn f : kReleasing)
        if (k->launch == f) return 2;
    return 1;
}

/* Which rows can chain (RadKernelChainFn, rad_abi.h): the rows whose launch emits a kernel
 * instantiated on `r4dchain` (r3dh_chain.h) when the engine resolved the row with `chain` = 1.
 * libhalo's list (libhalo/halo_rows.cpp, rad_kernel_chain), by libr3d's row names. A row not named
 * here, or one whose launch has no chained form, keeps the queue's barrier. */
extern "C" int rad_kernel_chain(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    static const char* const kChained[] = {
        /* bf16 GEMM, m16 and m64 (r3dh_gemm_bf16_nt_m16.hip, r3dh_gemm_bf16_nt_m64.hip) */
        "gemm_nt_bf16_m16_halo", "gemm_nt_bf16_m64_halo",
        /* ...and the same GEMM over a bf16x12 weight at decode heights (its prefill row,
         * gemm_bf16x12_nt_tiled, stays plain) */
        "gemm_bf16x12_nt_m16", "gemm_bf16x12_nt_m64",
        /* int8 GEMM at the decode heights (r3dh_gemm_i8a8.hip) */
        "gemm_nt_q_i8a8_halo_m16", "gemm_nt_q_iq8r_halo_m16",
        "gemm_nt_q_w2a8_halo",
        /* the int8 K-parallel multi-slice row (r3dh_gemm_i8a8.hip's kpar tile) */
        "gemm_i8a8_multi_m16",
        /* iqr GEMM, m64 and the gated m16 (r3dh_gemm_iqr.hip) */
        "gemm_nt_q_iqr_m64", "gemm_nt_q_gated_iqr_m16",
        /* moe GEMM over iqr weights (r3dh_moe_gemm_iqr.hip) */
        "moe_gemm_iqr",
        /* the routed w4nl decode GEMM and its router at M <= 64 (r3dh_moe_gemm_q.hip,
         * r3dh_router_gemm_scatter.hip), chained where the engine resolves the row */
        "moe_gemm_w4nl", "moe_router_gemm_topk_scatter_upto64",
        /* moe gather, sorted and inverse (r3dh_moe.hip) */
        "moe_gather_halo",
        /* logit softcap (r3dh_model_act.hip) */
        "logit_softcap_bf16", "logit_softcap_f32",
        /* decode attention, h256 h128, gqa2/6/8 and the qrow form (r3d_attn_decode_h256.hip) */
        "attn_decode_h256_gqa2_bf16kv", "attn_decode_h256_gqa2_i8",
        "attn_decode_h256_gqa6_bf16kv", "attn_decode_h256_gqa6_i8",
        "attn_decode_h256_gqa8_bf16kv", "attn_decode_h256_gqa8_i8",
        "attn_decode_h256_gqa8_bs4_bf16kv", "attn_decode_h256_gqa8_bs4_i8",
        "attn_decode_h256_gqa12_bf16kv", "attn_decode_h256_gqa12_i8",
        /* ...and over the rotated caches, 4-token pages (r3d_attn_decode_h256.hip; their gated
         * forms stay plain, as the i8 ones do) */
        "attn_decode_h256_gqa6_bs4_i4r", "attn_decode_h256_gqa6_bs4_i6r",
        "attn_decode_h256_gqa4_bs4_i4r", "attn_decode_h256_gqa4_bs4_i6r",
        "attn_decode_h256_gqa8_bs4_i4r", "attn_decode_h256_gqa8_bs4_i6r",
        "attn_decode_h256_gqa12_i4r", "attn_decode_h256_gqa12_i6r",
        /* the rotated caches' stores, plain and folded into the prologue (r3d_kv_store_i4r.hip) */
        "kv_store_i4r", "kv_store_i6r",
        "qk_norm_rope_gate_kv_store_i4r", "qk_norm_rope_gate_kv_store_i6r",
        "attn_decode_h256_gqa6_bs4_bf16kv", "attn_decode_h256_gqa6_bs4_i8",
        "attn_decode_h256_gqa4_bs4_bf16kv", "attn_decode_h256_gqa4_bs4_i8",
        /* the block-16 gqa 4 pair (libhalo chains them too; its list does not take the gqa 7
         * and 16 decode rows, so neither does this one) */
        "attn_decode_h256_gqa4_bf16kv", "attn_decode_h256_gqa4_i8",
        "attn_decode_h128_gqa4_bf16kv", "attn_decode_h128_gqa4_i8",
        "attn_qrow_decode_h256_gqa2_bf16kv", "attn_qrow_decode_h256_gqa2_i8",
        /* the h512 qrow window at row counts <= 64 (r3dh_attn_window.hip) */
        "attn_qrow_h512_gqa8_bf16kv", "attn_qrow_h512_gqa8_i8kv",
        /* the activation quantisers (r3dh_quant_act_fp8.hip, r3dh_gated_quant.hip) */
        "had_quant_act_i8g_halo", "gated_had_quant_i8g_g128_bf16",
        /* the gdn conv recurrent update (r3dh_gdn_recurrent_update.hip) */
        "gdn_conv_recurrent_update_k128_v128", "gdn_conv_recurrent_update_had_k128_v128_bf16",
        /* the gated residual's read and the MTP head's entry (r3dh_hc_read.hip, r3dh_mtp_enter.hip),
         * as libhalo lists them */
        "hc_read_e4m3", "hc_read_bf16", "mtp_enter_bf16", "mtp_enter_e4m3", "hc_write_read_bf16",
        "hc_write_read_e4m3",
        /* the attention prologue (r3d_rope_table.hip) */
        "rope_table_f32",
        /* the norm and gate quantisers (r3d_rmsnorm_had_quant_i8g.hip, r3d_gate_had_quant_i8g.hip) */ "rmsnorm_had_quant_i8g_bf16", "rmsnorm_had_quant_iq8r", "gate_had_quant_i8g_bf16", "gate_had_quant_iq8r",
        /* the plain rmsnorm and the add/mul pair (r3d_model_bf16.hip) */ "rmsnorm_bf16", "add_bf16", "mul_bf16",
        /* the embedding and the row gather (r3d_model_bf16.hip) */ "embed_lookup_bf16", "gather_rows_bf16",
    };
    for (const char* p : kChained)
        if (std::strcmp(k->name, p) == 0) return 1;
    return 0;
}

/* Backing globals for shared ../libhalo/*.hip units that include halo_emit.h. */
const void** halo_dispatch_log = nullptr;
int          halo_dispatch_cap = 0;
int          halo_dispatch_n   = 0;

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr3d",
    "0.1.0",
    "the RDNA3 (gfx11) kernel library: the elementwise, norm, rope, cache and embedding rows, fp8 "
    "and int8 activation quantisation with its dequant and gated forms, and the skinny bf16 and "
    "fp8a16 GEMMs, the matrix work through v_dot2acc_f32_f16 rather than RDNA3's WMMA "
    "fragment layout",
    /* The architectures this build's code objects run on, spelled as `RadDeviceProps::arch`. The
     * loader warns once when the code object it picked names a card this list does not
     * (`target_covers`), so the string must be the build's real targets. R3D_BUILD_TARGET comes
     * from CMakeLists.txt as a compile definition; the fallback is the whole family. */
    R3D_BUILD_TARGET,
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_uses_generic(void) { return 1; }

/* libr3d declines a machine with no gfx11 card. The loader would leave its device rows out there
 * (no code object fits), but rad-convert and the other tools resolve kernels without that check,
 * and libr3d, ahead of libr4d in file-name order, would choose the stored form of every weight it
 * has a row for: an RDNA4 container laid out for RDNA3 kernels, or one weight wanted in two forms.
 *
 * The test reads the KFD topology (gfx_target_version 110000..119999 is the gfx11 family) rather
 * than asking a runtime, which open must not initialise. KFD lists only the cards the process may
 * open, so a container without /dev/kfd sees the CPU node alone; with no topology at all there is
 * no card, and the library declines too. */
extern "C" int rad_plugin_open(void) {
    if (::access("/dev/kfd", R_OK | W_OK) != 0) return RAD_E_UNSUPPORTED;
    const char* root = "/sys/class/kfd/kfd/topology/nodes";
    DIR* d = opendir(root);
    if (!d) return RAD_E_UNSUPPORTED;
    bool gfx11 = false;
    while (const dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        const std::string path = std::string(root) + "/" + e->d_name + "/properties";
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) continue;
        char key[64];
        unsigned long long v = 0;
        while (std::fscanf(f, "%63s %llu", key, &v) == 2)
            if (!std::strcmp(key, "gfx_target_version") && v >= 110000ull && v < 120000ull)
                gfx11 = true;
        std::fclose(f);
    }
    closedir(d);
    return gfx11 ? RAD_OK : RAD_E_UNSUPPORTED;
}
