/* r4d_rows.cpp -- the libr4d row table, and the op schemas that go with it.
 *
 * This is the single declaration of what libr4d can serve: a kernel missing from this table is
 * invisible to callers, and a second table would drift.
 *
 * A row's constraints restate its entry point's rules, and each row says where its band came from.
 * Three things differ from the kernel side's spelling, each marked at the row:
 *
 *   1. Key names. Op schemas use docs/OPS.md's vocabulary (what architecture plugins write and
 *      libref implements). Where the kernel's select() differs, the predicate and value are the
 *      kernel's and only the key is renamed, with the kernel-side key in a comment: `K` -> `n` in
 *      the quantiser family, `had` -> `group` for the rotation width, and `q_dtype`/`kv_dtype` ->
 *      `dtype` for the dense vision kernel.
 *
 *   2. Preference between matching rows is `priority`, not position: the R4D_PRIO_* constants,
 *      each naming the kernel-side ordering it preserves (r4d_plugin.h).
 *
 *   3. Some bands come from the entry point itself (the tiled and prefill W4A8/W8A8 GEMMs, the
 *      asymmetric grids, `quant_act_i8_asum`, `gemm_w8a8_nt_m64`): read off its rejection tests
 *      and header rather than a kernel-side registry row.
 *
 * Every row is RAD_DOMAIN_DEVICE: libr4d is a gfx1201 kernel library with no host execution site.
 */

#include "r4d_plugin.h"
#include "r4d_attn_gqa3.h"
#include "rad_op_schemas.h"
#include "rad_abi_layout.h"
#include "rad_row_macros.h"

#include <dirent.h>
#include <unistd.h>

#include <cstdio>
/* The four-rank mHC collectives' shared init / host_init (r4d_ar_entry.hip): ar_mhc_post_collapse_rmsnorm
 * and ar_mhc_post take one ArInst, so both rows use these; declared here, their only users. */
extern "C" {
int r4d_rad_ar_mhc_wide_init(const RadParam*, int, int rank, int world, void** out);
int r4d_rad_ar_mhc_wide_host_init(const RadParam*, int, int rank, int world, void** out);
int r4d_rad_moe_gemm_i8a8_gated(const RadArgs*, RadStream);
int r4d_shape_moe_gemm_i8_gated(const RadParam*, int, int operand, RadOpdDesc*);
int r4d_rad_moe_mxfp4_relu2_fp8(const RadArgs*, RadStream);
int r4d_rad_gemm_i8a8_gated(const RadArgs*, RadStream);
int64_t r4d_rad_gemm_i8a8_gated_scratch(const RadArgs*);
int r4d_rad_gemm_i8a8_quant_fp8(const RadArgs*, RadStream);
int r4d_rad_gemm_i8a8_relu2_had_i8g(const RadArgs*, RadStream);
int64_t r4d_rad_gemm_i8a8_relu2_had_i8g_scratch(const RadArgs*);
int r4d_rad_router_sigmoid_gemm_topk_scatter_init(const RadParam*, int, int rank, int world, void** out);
void r4d_rad_router_sigmoid_gemm_topk_scatter_fini(void*);
int r4d_rad_router_sigmoid_gemm_topk_scatter(const RadArgs*, RadStream);
int r4d_shape_router_sigmoid_gemm_topk_scatter(const RadParam*, int, int operand, RadOpdDesc*);
}

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

/* libr4d's R4D_AR_TWOSHOT_WIDE_MAX_ELEMS, restated because this file must not include r4d.h.
 * r4d_ar_entry.hip static_asserts the two against each other. */
#define R4D_AR_TWOSHOT_WIDE_MAX_ELEMS 268435456

/* The largest message, in elements (1 MiB of a 16-bit payload), a 4- or 8-rank exact all-reduce
 * keeps on the one-shot; above it the two-shot rows take it. The one-shot sends (ws-1)*N bytes per
 * rank in one hop, the two-shot 2*(ws-1)/ws*N in two, so the one-shot wins while the second hop's
 * latency outweighs the bytes saved. The value separates decode from prefill rather than marking a
 * measured crossover: on Qwen3.8-Flash-Next (5 KiB per row) the largest decode message is 640 KiB
 * (32 sequences verifying four tokens) and a 2048-token prefill chunk is 10 MiB. A multiple of 128
 * (see pAllReduce's `numel`). */
#define R4D_AR_WIDE_ONESHOT_MAX_ELEMS 524288
/* The same bound at eight ranks, where the one-shot's (ws-1)*N is seven times the message and
 * loses early: on eight R9700 the two-shot is faster from 16384 elements on (21.6 against 26.3
 * us), at a 48-row decode message of 4096 wide 3.4 times. A multiple of 64, the 8-rank
 * two-shot's DIV. */
#define R4D_AR_8RANK_ONESHOT_MAX_ELEMS 8192
#define R4D_XSTR(v) R4D_STR(v)
#define R4D_STR(v)  #v

/* ==================================================================================== schemas
 *
 * The first plugin in hierarchy order to declare an op fixes its schema (spec §2.3), and this
 * plugin sits ahead of `libref`. An operand or parameter that docs/OPS.md does not list is a
 * vocabulary change and is called out at the schema: ref must grow the same one, or the two
 * plugins are refused against each other at load.
 */

/* -------------------------------------------------------------------------------- attention */
/* attn_paged_qrow with a tree verify's parents (RadBatch::spec_parent, rad_drafter_tree). */

/* attn_paged with a sink logit a query head, its own name so no kernel ignorant of it is chosen. */

/* attn_paged_rel (Inkling 2): attn_paged's parameters and the two widths of its bias. */
/* attn_paged_rel's operands: r [q_len, n_head, d_rel] and the sinks [q_len, n_head] are per-row
 * activations, rel_proj [d_rel, extent] is a weight. */

/* attn_paged with gate_quant_fp8 folded into its merge: attn_paged's parameters plus the two of
 * gate_quant_fp8's that are not implied (its `n` is `head_dim`, its rows attn_paged's (token,
 * head) pairs), then attn_paged's operands, the gate, the codes and the scales. `out` holds the
 * gated bf16 product, as the in-place pair leaves it. */

/* Unlimited-OCR's SAM tower (r4d_sam_attn_bf16.hip): windowed attention with a decomposed relative
 * position. The two tables are weights, [2*L-1, head_dim] with L the window or the grid. */

/* Not docs/OPS.md's `qk_norm_rope` (qkv in place, `theta`): this kernel splits a packed [q|gate]
 * projection per head, writes q, k and the gate to three destinations, and takes a precomputed
 * cos/sin table. Hence its own op name. */
/* The q half is optional (the k-only form): with `n_head` 0 there is no `q_gate`, `q_w` or
 * `q_out`, and every head is read from `k` at its row pitch and written contiguously to `k_out`.
 * The k side is the plain [tokens, heads, head_dim] reader; the q side only adds the split. */
/* The prologue with kv_store folded in: its parameters and kv_store's, its operands, then
 * kv_store's `v`, `slot_mapping` and `kv_cache`. kv_store's `k` is `k_out`. */
/* The prologue with a streamed group's store folded in: the same parameters and operands, then
 * the residency map and the layer's host mirror. */
/* Builds the cos/sin table the fused prologue reads, each position at its own row of a
 * [max_ctx, rot] plane. `rot`, `theta` and `scale` are spelled as `rope`'s, since both must compute
 * the same angles. */

/* -------------------------------------------------------------------------- gated delta net */
/* Inputs first, outputs last. `a` and `b_gate` are the gate and beta projections, passed
 * separately from x (the qkv slice); `cache_idx` is each sequence's conv-state slot and `has_init`
 * whether it holds a history. All four are optional in the schema (libref reads a and b_gate out
 * of the fused x row), but this shim requires the first three (RAD_E_INVAL naming them). */

/* libr4d's `norm_eps` and `norm_act` are `eps` and `act` here, as on the unfused
 * gdn_gated_rmsnorm whose arithmetic the fold reproduces. `act` is a name ("silu" or "sigmoid") so
 * graph dumps are readable; the shim maps it to the entry point's integer. */

/* The decode convolution folded into the recurrent update. gdn_recurrent_update is the only
 * reader of gdn_conv_update's q, k and v at decode, so this op takes the convolution's inputs and
 * the recurrent update's minus those three; the parameters are the union of both. `z` and `norm_w`
 * are required: the fold runs one workgroup per (sequence, value head), the shape the fused row
 * norm already forces. */
/* The `_had` op's: gdn_conv_recurrent_update's and the codes' scale group, 128 when absent. */

/* gdn_conv_recurrent_update with had_quant_act_i8g's codes of `o` (a rotated int8 out projection's
 * input): the same operands, the codes required. libr4d's alone; no reference serves it. */

/* The two folds over a tree verify (rad_drafter_tree): the same operands, then the step's parents
 * (RadBatch::spec_parent), one int32 a row. */

/* The control vector's projection (r4d_hc_bf16.hip, with the other gated-residual kernels): a bf16
 * stream, one unit f32 direction for every stream, an int32 switch per row. */
/* hc 1 is admitted here and nowhere else among the gated-residual rows: the projection steers a
 * plain residual stream too (inkling2's), and the kernel's loop over the streams is the identity
 * at one. The other hc ops mix streams and are meaningless below two. */
static const RadConstraint cHcProject[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("hc", 1), C_LE("hc", 8), C_IN("dtype", "bf16"),
};
static const RadConstraint cHcCastRoute[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("hc", 1), C_LE("hc", 8),
    C_GE("n_routes", 1), C_LE("n_routes", 16), C_GE("max_slots", 1),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cHcCastAdd[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("hc", 1), C_LE("hc", 8),
    C_GE("n_routes", 1), C_LE("n_routes", 16), C_GE("n_experts", 1), C_LE("n_experts", 16),
    C_GE("max_slots", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cHcTokenGate[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("hc", 1), C_LE("hc", 8),
    C_GE("n_gates", 1), C_LE("n_gates", RAD_CONTROL_VECTOR_MAX_TOKEN_GATES),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cHcTokenGatePid[] = {
    C_GE("M", 1), C_GE("n_gates", 1), C_LE("n_gates", RAD_CONTROL_VECTOR_MAX_TOKEN_GATES),
    C_GE("max_slots", 1), C_GE("pid_hist", 1),
};
static const RadConstraint cHcCastTgateAdd[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("hc", 1), C_LE("hc", 8),
    C_GE("n_routes", 1), C_LE("n_routes", 16), C_GE("n_experts", 1), C_LE("n_experts", 16),
    C_GE("max_slots", 1),
    C_GE("n_gates", 1), C_LE("n_gates", RAD_CONTROL_VECTOR_MAX_TOKEN_GATES),
    C_IN("dtype", "bf16"),
};
/* The gated residual. `hc_enter` and `hc_write` share a parameter list; `hc_read` adds the two
 * switches its operand list depends on: `inject` 0 is the final mixer and `group` 0 a read whose
 * consumer wants bf16. Both default on, as every trunk connection uses both. */
/* hc_write with the preceding all-reduce folded in: `y` is also the message, so it is inout and
 * holds the reduced sum as the standalone collective leaves it. */
/* moe_gather's parameters and operands, then ar_hc_write's. The gather's output is the
 * reduction's message, one operand written by the gather and reduced in place. */

/* The MTP head's entry, for a model whose residual stream is `hc` wide. `ngroup` (hc rsqrts, one
 * per sub-stream, or one over the whole row) is not in the checkpoint, so it is a parameter; it
 * defaults to the grouped form every gated residual here uses. */

/* Not in docs/OPS.md: the DFlash2 drafter's grouped dynamic depthwise convolution. It has no
 * unfused equivalent and no ref implementation, so the drafter has no fallback (spec §17). */

/* DFlash2's candidate selector, also without an equivalent in the vocabulary. A block-diffusion
 * drafter computes every position of a block in one pass, so position l+1 cannot condition on the
 * token chosen at l; the selector restores that dependence with a low-rank bilinear score on the
 * edge between consecutive positions and a greedy walk over the scores.
 *
 * `M` is ranged and counts sequences; `steps`, the draft depth, is fixed by the checkpoint's
 * trained block length. No ref implementation, so no host fallback (spec §17). */
/* DSpark's exact, vocabulary-wide greedy Markov walk. Per-tile score/id planes are explicit
 * outputs so the device implementation can parallelize each full-vocabulary step and reduce it
 * before the next autoregressive step. */
/* dflash_tree: dflash_select's, plus the node count, the softmax temperature and the parents. */

/* ------------------------------------------------------------------------------ collectives */
/* docs/OPS.md has `x` -> `x` (inout). Every kernel here is safe in place: the thread that
 * overwrites a word of the input is the one that read it (r4d_ar_entry.hip). `y` is an optional
 * second destination; absent means in place. */

/* No `exact` and no `hops`: a gather has no lossy wire and no second topology at two ranks.
 * `numel` is this rank's contribution (the output holds world_size times it) and, as for the
 * all-reduce, the bound init sizes the peer scratch from. */
/* Both required (the third field is `optional`): the output is world_size times the input, so
 * there is no in-place form. */

/* ------------------------------------------------------------------------------------- GEMM */

/* `add_rmsnorm` is `add` (x += a) followed by `rmsnorm` of the x it wrote (docs/OPS.md). */
/* `kv_len_trim`: a batch's per-sequence context lengths less `trim` (docs/OPS.md). */
/* `tail` is the rows past the slice (their positions); its extent is the trim, its values unread.
 * A launch's `trim` is the band's upper bound, not the issued count (RadArgs.p). */
/* `prefetch` reads a weight's leading `bytes` into the cache and writes nothing (docs/OPS.md). */
/* `pb1` and `pb2` are ParoQuant's, read by the mxfp4a8 rows and the 4- and 5-bit asymmetric rows
 * (w5a16, w4a16_asym, w4a8i8_asym, w5a8i8): weight rows [0, pb1), [pb1, pb2) and [pb2, N) each
 * meet their own copy of the activation, side by side in a row of `a` ([M, parts * K]). 0 leaves a
 * bound out. Absent on other grids, where a fused projection has one activation. */
/* docs/OPS.md's `gemm_nt_q` is `a`, `a_scale`, `b`w, `b_scale`w -> `y`. Two of libr4d's six
 * quantised GEMMs need a seventh operand. RadLayout can declare aux streams beside a weight, but
 * RadArgs cannot deliver them to a launch (an ABI gap), so both are operands:
 *
 *   `a_sum`  per-row per-group sums of the int8 activation codes, which the asymmetric 4-bit and
 *            the 2-bit grids subtract to remove the stored zero point. Produced by
 *            `quant_act_i8`'s third output, so activation-side.
 *   `b_ref`  MXFP4's per-output-row reference exponent, against which the E8M0 block scale is
 *            folded so the inner loop needs no rescale. A weight aux in principle.
 *
 * Both follow `y`, so OPS.md's list stays a positional prefix and ref is unaffected until it
 * implements a grid that needs them. */
/* `gemm_nt_q_multi`: up to five gemm_nt_q at one M, K, group and dtype in one launch. Slice i is
 * present when `N<i>` is, reads input `src<i>` (0..2: operands 2 src and 2 src + 1), weight
 * 6 + 2 i and its scale 7 + 2 i, and writes y 16 + i. The slices present are 0 .. n-1. */
/* docs/OPS.md's `gemm_nt_q_bias`, ref's spelling: gemm_nt_q's first four operands, a per-column
 * bias, then `y`. No parts and no aux operands. */

/* docs/OPS.md's `dequant` is activation-shaped (`M`(range) `n` `group` `dtype`). libr4d's
 * dequant_w4_bf16 unpacks a weight from WMMA fragment order to row-major bf16, for the prefill
 * path where W4A8 gains nothing. It is its own op with N/K keys, so a ref implementation of
 * `dequant` is never mistaken for the fragment-order inverse.
 *
 * libref declares `dequant`, not `dequant_w4`, so this schema is libr4d's alone (docs/OPS.md,
 * "Quantisation and rotation"). */

/* ---- the routed mixture of experts ------------------------------------------------------------
 *
 * `moe_gemm_q` is a separate op from docs/OPS.md's `moe_gemm`, as `gemm_nt_q` is from `gemm_nt`:
 * it adds an activation scale stream and a per-expert weight scale plane, and an operand count must
 * not depend on a dtype string. libref declares both.
 *
 * Weight operands are RAD_OPD_WTAB with one entry per expert, so the declaration divides evenly
 * between them (core/build/rad_builder.cpp). */
/* router_topk and moe_scatter as one op: the union of their parameters, and their operands with
 * the shared `expert_ids` named once, as an output. */
/* The router's GEMM before that pair, with the shared expert's one-column gate beside it:
 * `gemm_nt` [M, K] x [n_expert, K]^T, `router_topk_scatter` over its output, and, with `gate_b` and
 * `gate` present, `gemm_nt` at N = 1 over the same input. N is implied (n_expert, 1). The logits
 * stay an output: the routing report and debug paths read them after the step. */
/* moe_scatter with each slot's row in `sorted_tok` beside it: moe_gather_inv reads that table
 * instead of rebuilding it. Ops of their own, since the shared vocabulary fixes moe_scatter's and
 * moe_gather's operands. */
/* `a_order` ("token" or "sorted") says which rows the activation has: one per token, gathered
 * through sorted_tok, or one per (token, slot) already in scatter order. A routed block's two
 * grouped GEMMs differ (gate_up reads the block input, down reads gate_up's output), and the row
 * count alone cannot tell the readings apart.
 *
 * `moe_gemm`, the unquantised op, has the vocabulary's schema, which libref fixes. It has one
 * weight table: an unscaled plane needs no parity split (see moe_gemm_q). */
/* The experts are two tables by parity: `w`/`w_scale` hold the even experts, `w_odd`/`w_odd_scale`
 * the odd ones, expert e at entry e / 2 of its class. A table's entries share one geometry, and a
 * rank holding an uneven slice of every expert's width (a five-block expert split across two ranks
 * as three 128-column blocks of one parity and two of the other) has two. `N`/`K` are the even
 * class's; `N_odd`/`K_odd` default to them.
 *
 * `parts` is how many stacked parts the weight rows and output columns hold (two for a fused
 * gate/up). The output is as wide as the wider class; a narrower class fills the leading columns
 * of each output part and writes zeros after them.
 *
 * `a_group` is the K one activation scale covers, `group` when absent: an int8 activation
 * quantised at one scale per 256 of K (IQ8R's) meets experts whose scales stay per `group`. */
/* The same GEMM over four classes by expert number mod 4: `w`/`w_scale` hold class 0 at [N, K],
 * `w_q`/`w_q_scale` class q at [N_q, K_q], expert e at entry e / 4 of class e % 4. Four ranks
 * cannot share a five-block expert's extra block evenly over two classes, but can over four: rank
 * r takes two blocks of class r and one of each other. A separate op, because the declaration
 * divides a table op's weights over its table operands by count alone
 * (core/build/rad_builder.cpp). `y` follows the last class. */

/* `vocab_off` and `pairs` are the vocab-parallel form, both absent on a single-rank graph (which
 * keeps it byte-identical to the unsplit form). With them, `x` is one rank's slice, `idx` carries
 * global columns, and `pairs` is an [M, R, 2] plane of (int32 id, float value) (`buf_pairs_` in
 * core/sample/sampler.h), which an all_gather moves so the ranks agree on a global top-R. */
/* The other half of that form: the R largest of the all-gathered per-rank candidates, in the
 * (idx, val) shape the single-rank top-R produces, so `dflash_select` sees the same input either
 * way. `R` is the output width; the input holds world_size * R. */

/* ------------------------------------------------------- quantisation, norms and the fusions */
/* docs/OPS.md gives `x` -> `q`, `scale`. The optional third output selects libr4d's `_asum` form,
 * which also emits the [K/group][Mpad] group-major row sums the asymmetric weight grids subtract.
 * Whether the sums are wanted is a property of the call, so it is an operand of one op (spec
 * §2.1). */

/* `quant_act_fp8`, a new op whose schema this plugin fixes. Shaped on docs/OPS.md's
 * `quant_act_i8` (same params, same first three operands), so switching activation format changes
 * only the op name. No `asum`: fp8 grids are symmetric. libref implements it (ref_quant.cpp), which
 * gives the block-scaled fp8 family an oracle (spec §17). */

/* `gram_accum`, a new op whose schema this plugin fixes: GPTQ's calibration half, `h += x^T x`
 * over an E4M3 activation, accumulated across every launch of a corpus.
 *
 * `h` is inout: a caller zeroes it once and each launch adds its block. The operands are named `a`
 * and `a_scale` as in `gemm_nt_q`, whose activation this characterises. `a_scale` is optional:
 * dtype "bf16" reads a plain activation with no scale (a model served at bf16); "i8a8" reads an
 * int8 trunk's codes. */

/* `qsa_block_key`, a new op whose schema this plugin fixes: the QSA indexer's compressed key, one
 * vector per `ratio` tokens of key history, which the indexer scores against.
 *
 * `M` counts blocks and `k` is `ratio` times taller; unlike other ops, there is one output row per
 * `ratio` input rows. `pos0` is a parameter because blocks tile the token stream (block i starts at
 * `pos0 + i * ratio`); the optional `pos` operand serves non-contiguous blocks. */

/* `qsa_work`, a new op whose schema this plugin fixes: the gather that turns a batch into the
 * flat block list `qsa_block_key` reads.
 *
 * `M` counts tokens and `work` blocks (one per `ratio` tokens plus at most one straddling block
 * per sequence). `work` is a host bound on how many blocks can complete; the actual count is
 * device data, and slots past it get `page = -1`, which `qsa_block_key` skips. */

/* `qsa_tail_store`, a new op whose schema this plugin fixes: it keeps the raw index keys of
 * tokens that have not completed a block, so a later step can finish it.
 *
 * `cu` is the only batch operand that maps a token to its sequence (`slot_mapping` is a flat KV
 * slot), and it supplies the run-time sequence count; the declared height is max_seqs. `cu` gives
 * the step-local row, so the keys live in a per-sequence linear KV group: `state` is its cache for
 * this layer and `sidx` the sequence's slot. */

/* `qsa_select`, a new op whose schema this plugin fixes: it turns the scores into the page-id
 * table the attention reads.
 *
 * `nc`, the complete-block count, is separate from the table width: `bt[nc]`, when not -1, is the
 * partial page (tokens after the last complete block, where the query itself lives), which the
 * reference always attends. It is appended after the selection and never competes in it, so `sel`
 * is `topk + 1` wide. */

/* `kv_resolve`: the residency map of a streamed KV group, between `qsa_select` and the attention
 * (docs/OPS.md). `sel` is block ids in, ring slots out; the maps and `ctl` are state kept between
 * calls, so the row is not concurrent. The miss list is the row's scratch. `block_bytes`, not
 * `block_size`, so the op does not become the KV group's consumer (libref/ref_kvstream.cpp). */

/* `qsa_score`, a new op whose schema this plugin fixes: the indexer's score of each compressed
 * block of key history for one query.
 *
 * `bt` holds page ids, not block indices. The attention KV group is paged at the compress ratio,
 * so a block is a page, the sequence's block table is the list scored, and the top-k over the
 * output is the block table the attention reads (docs/QSA.md). */

/* `rmsnorm_quant_fp8` and `gated_quant_fp8`, new ops whose schemas this plugin fixes. Each is its
 * producer's operand list with the quantiser's two outputs added and the producer's bf16 output
 * made optional, so an architecture that fuses changes only the op name and adds `q` and `scale`.
 *
 * The residual is second, as in `rmsnorm_had_quant_i8`, so the two differ only by the rotation. It
 * folds `add` + `rmsnorm` into one launch: a block adds the previous block's delta into the
 * residual stream at the front of its own norm. Unlike the int8 sibling, it rounds the sum to bf16
 * and stores it before normalising, as the replaced pair does, which keeps the output
 * byte-identical. */

/* The same op with the all-reduce in front, like `ar_ln_had_quant_i8` without the rotation: same
 * operands, plus `world_size` and `wire` (0 exact, 6 the rotated 6-bit payload). */

/* ar_rmsnorm: the same without the quantiser, for blocks whose linears read the bf16 norm output.
 * No `group` (no codes) and no `wire` (the exact wire only); `y` is the norm output, required. */

/* `rmsnorm_quant_i8` is the norm with r4d_gemm_w4a8_nt_m64's activation producer on its pass:
 * int8 codes in the GEMM's fragment order and one f32 scale per row (quant_act_i8's grid, not
 * quant_act_i8g's per-group one nor the rotated rmsnorm_had_quant_i8's). Its first six operands are
 * rmsnorm_quant_fp8's. Two optional weights make it a sandwich-norm model's whole residual
 * junction: `w_post` normalises the branch output before the add, `scalar` multiplies the sum
 * after it (Gemma's per-layer scalar). Every stage rounds to bf16 where the replaced chain stores
 * bf16, so the op is byte-identical to it. */
/* `rmsnorm_quant_i8g` is the same junction with quant_act_i8g's quantiser on its pass: row-major
 * int8 codes and an f32 scale per (row, 128 columns), what gemm_nt_q reads at i8a8, w4a8i8_asym and
 * w5a8i8. Same parameters and operands, `scale` [M, n / 128]; `out_bf16` may be x's own buffer,
 * which a caller whose next linear reads bf16 at decode heights uses (every thread writes it only
 * after every read of x). */

/* `qkv_norm_rope` is `qk_norm_rope` over separate q, k and v projections: the per-head q and k
 * norms, the weightless value norm and the rotary of q and k in one dispatch (Gemma 4's attention
 * prologue). `v_from_k` 1 is its global class (k == v): v is the value norm of the raw k, written
 * before the k norm rewrites it. Rotary parameters are `rope`'s (`ladder` included), norm
 * parameters `rmsnorm`'s; byte-identical to rmsnorm_p + rmsnorm + rmsnorm + rope + rope. */
/* `qkv_norm_rope_kv_store` is qkv_norm_rope followed by kv_store in one launch: the prologue's
 * operands, then kv_store's slot mapping and paged cache; every parameter is one of the two ops'.
 * Byte-identical to the pair (docs/OPS.md). */

/* `gelu_mul_quant_i8` is `gelu_mul` with quant_act_i8's quantiser on its pass: the down projection
 * input of a GELU-gated feed-forward on the w4a8 grid, byte-identical to the pair. */

/* `ar_rmsnorm_quant_i8` is rmsnorm_quant_i8 with the two-rank exact all-reduce of `x` in front:
 * same operands with `x` inout (it receives the reduced sum), plus `world_size`. `sp` (optional,
 * 0) lets a row split the all-reduce around the junction at tensor parallel: 1 asks only for q and
 * the scales on every row and the residual on the rows this rank owns (M split evenly over the
 * ranks in rank order), 2 for the residual on every row too; `x` is then left unspecified. A row
 * may always do more than asked (the whole form). */
/* `ar_rmsnorm_quant_i8g` is rmsnorm_quant_i8g with the exact all-reduce of `x` in front: the same
 * operands as ar_rmsnorm_quant_i8 with `scale` [M, n / 128]. No `sp`: the split form gathers one
 * scale a row. */

/* The gate_up GEMM with gated_quant_fp8's pass in its epilogue. Its own schema, not a flag on
 * `gemm_nt_q`, because it writes the quantiser's outputs instead of a `y`. `N` is the weight's
 * rows, 2 * the fused width (gate then up), the same plane the unfused GEMM reads. `act` is
 * required: the fold is compiled for silu only. */

/* The gate in a separate operand, as in a gated attention: the gate is a column slice of the
 * [q|gate] projection and `x` the attention output, two buffers with different pitches. A row is a
 * (token, head) pair, so both sources are a fixed stride apart and the scale plane lands where the
 * out projection reads it. */

/* `sample_chain`, a new op, distinct from docs/OPS.md's eight-op sampler chain (`sample_penalties`,
 * `sample_temp`, `sample_topk`, `sample_topp`, `sample_minp`, `sample_mask`, `sample_pick`,
 * `sample_argmax`), which would be eight launches over a 248K-entry row per position. libr4d's is
 * one kernel walking the vocabulary several times inside one workgroup, L2-resident after the first
 * pass. The core does not fuse ("fusion is a selection, not a compiler pass", spec §2.3), so the
 * plugin declares the fused op.
 *
 * top_k, top_p, min_p and temperature change per request, so they are launch-time parameters,
 * never constraints (a constraint would rebuild the bucket table on every setting change). The
 * float ones are RAD_P_F64 per docs/OPS.md.
 *
 * `query` is the drafted token per position and `u` two uniforms per position. The three outputs
 * are a draw, a draw with `query` excluded and renormalised, and `query`'s filtered probability:
 * everything a rejection-sampling verify needs in one pass (spec §10).
 *
 * libref does not implement it; its oracle is llama.cpp's host sampler (spec §13). */

/* `act` names the gate: "silu" for down_proj's input, "sigmoid" for a gated-attention o_proj's, "situ" for SiTU. The
 * `mode` is libr4d's optional integer spelling of the same choice; `act` wins if both are given. */

/* Not in docs/OPS.md. Like `rmsnorm_had_quant_i8`, a fusion with no unfused equivalent: the GDN
 * gated RMS norm is per head while the rotation and the int8 scale are per token. */

/* Not in docs/OPS.md; spec §2.3's example of a fused op a plugin asks for first. Every
 * row-parallel linear's output is all-reduced and then normalised; fused, the all-reduce's bf16
 * output never exists. The unfused fallback is `all_reduce` then `rmsnorm_had_quant_i8`. */

/* ---------------------------------------------- the small model ops and the sampler chain -----
 *
 * Transcribed from libref/ref_registry.cpp field for field. The first plugin in hierarchy order to
 * declare an op fixes its schema, and a disagreeing later plugin is refused at load
 * (core/plugin/loader.cpp), since arguments are positional. libr4d loads first, so a change here
 * belongs in both files.
 *
 * The constraint rows for these ops state only what the kernels require (bf16 operands, and a
 * block size for kv_store); the shims still check every stride, pitch and extent per call. */
/* `w` optional: absent, the gain is one. */

/* `kv_dtype` is the latent cache's: absent or bf16, or fp8_e4m3 (kv_store_fp8 at descale 1). */
/* router_sigmoid_topk and moe_scatter as one op, with `ids` named once, and the `fill` of an
 * ungated shared arm's gate with 1 as an optional output. */
/* `logit_softcap`'s, matching ref's `pMnCap` (spec §2.3). `cap` must be > 0; the op refuses a
 * non-positive cap (a division by zero in every lane). */

/* `add`'s: `div` divides the rounded sum, rounded again (absent, 1: the plain sum). */
/* `M` is the step's token count and bands the op; the segment count is cu_seqlens' length. */
/* docs/OPS.md's `qk_norm_rope`: a fused [q | k | v] row in place, theta and not a table. */
/* `M` is the input row count, a multiple of `k`. */
/* `n` is the point's values; y has n (2 freqs + 1) columns. */
/* `positions` may be absent at `rotary_dim` 0 (the norm alone), and an absent gain is a unit
 * gain. */
/* `scalar` 1 says `w` is one element rather than one row, for the shape description; the shim
 * reads it off the operand. */
/* The audio (USM conformer) tower's operators; libref's lists, field for field. */
/* `fill` has no input: `value` is the whole of what it writes. */
/* `cast` takes two dtype strings, `from` and `to`, as ref spells them. */

/* comp_kv and comp_bt are absent at ratio 0 (a window with no compressed entries). */

/* ---------------------------------------------------------------------- the vision tower */

/* `kv_store` for a streamed group: `host`, the authoritative mirror, always written; the ring slot
 * only when `res[block] >= 0`. kv_store's parameters, layout and conversion. */

/* embed_lookup's own: pEmbed and `mult`, the factor every gathered row is multiplied by (Gemma's
 * sqrt(hidden)); libref's list, which embed_lookup_q does not share. */
/* The quantised gather's, libref's list (ref_registry.cpp): a one-element `scale`, absent for a
 * plain table, and `ahead`, the next prompt's ids for a host reader fetching rows from a file. */

/* The optionals unite gdn_conv_prep's and gdn_conv_update's contracts: `has_init` serves
 * prefill, `num_accepted` decode. */
/* ple_conv's operands with `b`, a per-channel bias inside the silu, before `y`. */
/* ple_conv's operands without `resid`, its parameters without `dilation`. */
/* sconv_res: causal_conv1d's operands with the input-dependent taps `dyn` before the optionals. */
/* l2_clip's specs, before the schema table that names them. */

/* PLE's hashed n-gram ids. `state` is a rolling window of committed ids (RAD_KV_CONV's shape,
 * ple_conv's contract), except that a cold window holds EOS, not zero, since zero is a real token
 * id. */

/* ngram_ids' hash for each sequence's newest token on a draft head's pass (r4d_ngram_ids.hip). */

/* The lm_head as width classes of the vocabulary's rows: up to four (codes, scales, ids) triples,
 * a class's rows on this rank in `rows<i>`, ids global (`vocab_offset` is this rank's first), and
 * `vrow`, the inverse: each of the rank's ids' class width and row. */

/* Every sampler scalar is per row and arrives in `params`, an array of RadSampleParams
 * (abi/rad_sample.h). Parameters are geometry, frozen at declare, so only the two extents are
 * parameters. */
/* The history stages read global token ids and write this rank's columns, so under a split
 * vocabulary they take the rank's first row, `vocab_off` (as sample_topk does). Absent is 0. */
/* `breakers` is optional: a u8 plane shaped like `history`, nonzero where that position's token
 * is a whole DRY sequence breaker and so never penalised. */
/* The n-gram ban's own plane: one i32 {n-gram length, window} pair a row (n 0 = off, window <= 0
 * = the whole staged history). A plane beside `params` rather than fields in it, because the
 * params row is the fixed 24-word RadSampleParams every sampler op shares. */
/* `whitelist` is optional: a bitmask plane a row (a SET bit exempts that column from the ban,
 * the reference's whitelist), [M, ceil(n_vocab/32)] i32/u32, contiguous. Absent, nothing is
 * exempt. */
/* `pairs`, the optional vocab-parallel output: [M, 2 * n_cand] u32 of this rank's candidates as
 * (u32 global id, f32 logit), which sample_merge_topk reads after the all-gather. The kernel adds
 * `vocab_off`, so the gather needs no shard layout. Absent: the single-rank top-k. */
/* `stats` is [M, 2 + 2k] f32: max, sum of exp(l - max), then k (id, logit) pairs. `k` is the
 * deployment's width, `vocab_off` sample_topk's. */

/* ------------------------------------------------------- pair_argmax, the joins, expert_scale
 *
 * pair_argmax is libref's schema restated. The other four ops, and attn_paged_qrow (attn_paged's
 * schema), are this library's own; libref deliberately has no row for them, so that where libr4d
 * is not loaded (CPU-only, a --kernels list without it) the architecture falls back to the chain
 * each replaces. docs/OPS.md lists all six (checked by the ops_doc test). */
/* LiLiCorr's correlator (r4d_lili.hip; libref/ref_lili.cpp has the contracts). */
/* SiTU over a fused gate_up (r4d_situ.hip). A cap of 0 is no softcap on that side. */
/* Block attention residuals (r4d_attn_res.hip). states is absent at n_state 0. */

/* ------------------------------------------------------------------------------- runtime LoRA
 * libref's schemas field for field (libref/ref_registry.cpp says what they mean): the loader
 * refuses a library whose schema differs from the first declarer's. The pools are plain inputs
 * (program buffers the engine fills between steps), and `dtype` is the tensor dtype name of `a`
 * (shrink) or `y` (expand), which the rows below match on. */

/* ---- image generation (r4d_gen.hip, r4d_attn_gen.hip) -------------------------------------
 * ref's spellings (libref/ref_registry.cpp), field for field. */
/* `act` is the gate's activation, "tanh" (the default) or "none". */
/* The k-diffusion sampler's input and step: `pred` "eps" or "v", the lanes f32. */
/* `round` 0 keeps the lists and the arithmetic in f32 (default 1, bf16 lists and roundings). */

/* ---- audio generation (r4d_audio.hip); the same specs as libref's (ref_registry.cpp). */

/* ---- video generation (r4d_video.hip); the same specs as libref's (ref_registry.cpp). `geom` is
 * the request's latent geometry, i32 on the device. */
/* The tiled encoder (r4d_video.hip): the plan, the cut and the blend. `geom` is the request's
 * (clip, H, W); plan and crop take it in pixels, join in latent units. */

/* ---- a video latent upscaler (r4d_upscaler.hip); the same specs as libref's. `geom` is the
 * request's volume, i32 on the device; patch_fold takes patch_unfold's specs. */

/* ---- LTX-2 (r4d_ltx.hip); the same specs as libref's. */
/* LTX-2's VAE, audio VAE and vocoder (r4d_ltx.hip); `geom` is x's volume, i32 on the device. */

/* ---- video sparse attention (r4d_vsa.hip); the same specs as libref's. `segs` cuts the packed
 * rows into dense segments and the video grid, `geom` is the request's latent geometry; `sel` is
 * vsa_select's output and attn_vsa's input. `v` of vsa_select is read only for `coarse`. */
/* attn_vsa adds attn_prefix_self's int8 Q.K form at the end of the shared list: `qk` "i8" with
 * `k_i8` [M, n_head head_dim] and `k_scale` [M, n_head], quant_act_i8g's codes and scales of k at
 * group head_dim; and the fp8 P.V form: `pv` "fp8" with `v` as quant_cols_fp8's E4M3 codes and
 * `v_scale` [n_head head_dim] their column scales. */

/* quant_cols_fp8: E4M3 codes with one scale per column over every row (an attention's V for its
 * fp8 P.V); the same spec as libref's. */

/* DeepSeek-V4.1's ops and the GEMMs over llama.cpp's native blocks (r4d_ds41_*.inc): parameter and
 * operand specs, constraints. */
#define R4D_DS41_SPECS
#include "r4d_ds41_elem.inc"
#include "r4d_ds41_sparse.inc"
#include "r4d_ds41_ggml.inc"
#include "r4d_ds41_walk.inc"
#undef R4D_DS41_SPECS

static const RadConstraint cAttnUmt5[] = { C_IN("dtype", "bf16") };
/* conv1d_bf16: bf16 only; its launcher takes every geometry libref does. */
static const RadConstraint cConv1dBf16[] = { C_IN("dtype", "bf16") };

/* ================================================================================ constraints
 *
 * Each row restates its entry point's admissibility rules, line for line where the keys agree;
 * the key renames are marked.
 */

/* ---- attention ------------------------------------------------------------------------------
 * `causal` is a constraint: the paged prefill kernels are causal and the vision kernel dense, and
 * neither serves the other's masking. */
static const RadConstraint cAttnPrefillBf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* q_len <= 10 is q_len*gqa <= 64 at the gqa 6 this kernel is compiled for. It is also the bucket
 * boundary splitting `attn_paged` into decode and prefill bands (spec §2.2). */
/* The int8 cache (int8 K and V, one f16 scale each per token and head; abi/rad_builder.h). */
static const RadConstraint cAttnPrefillI8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeI8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeBf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* attn_paged_tree on the same kernel at up to six waves: 16 rows a sequence. */
#define C_ATTN_TREE_H256G6(KV)                                                                    \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),            \
    C_EQ("causal", 1), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", KV)
static const RadConstraint cAttnTreeDecodeI8[]   = { C_ATTN_TREE_H256G6("i8") };
static const RadConstraint cAttnTreeDecodeBf16[] = { C_ATTN_TREE_H256G6("bf16") };
#undef C_ATTN_TREE_H256G6
/* The DFlash2 drafter: head_dim 128, 4 queries per kv head, and a sliding window, which this
 * kernel supports and the h256 pair above does not. */
static const RadConstraint cAttnDecodeH128I8[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128Bf16[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Gemma 4 dense sliding window: head_dim 256, 2 queries per kv head, windowed decode
 * (r4d_attn_paged_h256_gqa2.hip). `window` is a launch argument (1024 in the model, 0 = full
 * attention). q_len <= 32 is q_len*gqa <= 64 at gqa 2, and the bucket boundary to prefill. */
static const RadConstraint cAttnDecodeH256Gqa2I8[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
/* attn_paged_qrow_tree on the same kernel: causal only (a tree has no two-sided reading). */
static const RadConstraint cAttnTreeDecodeH256Gqa2I8[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnTreeDecodeH256Gqa2Bf16[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256Gqa2Bf16[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Head_dim 128 at 8 queries per kv head under attn_paged_qrow: the gqa-4 kernel above with each kv
 * head mapped onto two query groups (R4DArgs::kv_rep), so q_len * 4 <= 64 bounds it where gqa 8's
 * own decode (q_len <= 8, no window) stops at 8. The 31B's DFlash drafter: 64 heads over 8 kv heads,
 * sliding layers over 2048 and a full non-causal one, at a block of 16. Under attn_paged_qrow, which
 * no host library declares, so a drafter asking for it learns whether a card serves it. */
static const RadConstraint cAttnQrowH128G8I8[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnQrowH128G8Bf16[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Gemma 4 dense sliding-window prefill (r4d_attn_paged_h256_gqa2.hip): the decode leg's geometry
 * without a q_len bound, serving q_len > 32. The kernel's WIN bit masks the window and skips tiles
 * below it. Without this row the prefill band would have no device kernel, which is fatal (spec
 * §17: libref is an opt-in fallback). */
static const RadConstraint cAttnPrefillH256Gqa2I8[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH256Gqa2Bf16[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnPrefillH256G1Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 1), C_EQ("block_size", 16),
    C_GE("causal", 0), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Gemma 3 sliding window: head_dim 128, 2 queries per kv head (r4d_attn_paged_h128_gqa2w.hip).
 * window >= 1 only: window 0 at this geometry is the tuned full-attention pair above. Decode is
 * q_len <= 32 (q_len*gqa <= 64), prefill takes the rest. */
static const RadConstraint cAttnDecodeH128Gqa2wI8[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128Gqa2wBf16[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnPrefillH128Gqa2wI8[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128Gqa2wBf16[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* A DFlash2 drafter's sliding window: head_dim 128, 8 queries per kv head
 * (r4d_attn_paged_h128_gqa8w.hip; RadixArk/Qwen4-35B-A3B-Dflash2, 16 over 2, window 2048). Decode
 * is q_len <= 8 (q_len*gqa <= 64, the drafter's block), prefill takes the rest. */
static const RadConstraint cAttnDecodeH128Gqa8wI8[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128Gqa8wBf16[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Muse Glimmer's sliding-window layers at decode and verify heights: head_dim 128, 16 queries per kv
 * head (32 over 2), window 2048 (r4d_attn_paged_h128_gqa16w.hip). Decode is q_len <= 16 (q_len*gqa
 * <= 256, sixteen waves: a DFlash2 verify of 15 drafts); longer queries stay on the windowed kernel
 * (attn_window_h128_gqa16_*, R4D_PRIO_ATTN_WINDOW), which these rows rank above. */
static const RadConstraint cAttnDecodeH128Gqa16wI8[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 16), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128Gqa16wBf16[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 16), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Head_dim 128, 3 queries per kv head (NemoChonk DFlash2: 24 over 8, 4x sliding 4096 + 1x full).
 * Decode covers q_len * 3 <= 64 (q_len <= 21); window >= 0 covers both sliding and full layers. */
static const RadConstraint cAttnDecodeH128Gqa3I8[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 3), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 21), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128Gqa3Bf16[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 3), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 21), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnPrefillH128Gqa3I8[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 3), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128Gqa3Bf16[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 3), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnPrefillH128Gqa8wI8[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128Gqa8wBf16[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* A DFlash2 drafter's sliding window: head_dim 128, 4 queries per kv head (TP4/TP6). Decode is
 * q_len <= 16 (q_len*gqa <= 64, the drafter's block), prefill takes the rest. */
static const RadConstraint cAttnDecodeH128Gqa4wI8[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128Gqa4wBf16[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnPrefillH128Gqa4wI8[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128Gqa4wBf16[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Laguna S 2.1's sliding-window layers and DFlash drafter (r4d_attn_paged_h128_gqa9w.hip):
 * head_dim 128, 9 queries per kv head, window >= 1. Decode holds 128 rows, q_len <= 14. */
static const RadConstraint cAttnDecodeH128Gqa9wI8[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 9), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 14), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128Gqa9wBf16[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 9), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 14), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnPrefillH128Gqa9wI8[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 9), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128Gqa9wBf16[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 9), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Eight queries per KV head, at both head widths (r4d_attn_paged_gqa8.hip). q_len <= 8 is
 * `q_len * gqa <= 64` at gqa 8: a decode workgroup holds 64 rows, each query position claims gqa
 * of them. As on the gqa6 leg, it is also the decode/prefill bucket boundary (spec §2.2). */
static const RadConstraint cAttnPrefillH256G8Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* The decode pair at gqa 8, head_dim 256. */
static const RadConstraint cAttnDecodeH256G8Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Four queries per KV head, head_dim 256 (r4d_attn_paged_h256_gqa4.hip): Qwen3.5-0.8B, 8 query
 * heads over 2. `q_len <= 16` is the same `q_len * gqa <= 64` bound, so every legal speculation
 * depth is a decode launch at this ratio. */
static const RadConstraint cAttnPrefillH256G4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH256G4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256G4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* The prefill pair at head_dim 64 (LFM2: 32 query heads over 8). No decode row exists at this
 * width (the split-KV kernel's lanes hold 128 or 256 columns), so the query-tiled kernel serves
 * every q_len. */
static const RadConstraint cAttnPrefillH64G4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 64), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH64G4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 64), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* The windowed kernels (r4d_attn_paged_window.hip): head_dim 128, 256 and 512, 1/2/4/8 queries per
 * KV head (16 at 512), any window, causal or not. Gemma 4's sliding layers are h256/gqa2 with a
 * 1024-token window, its full layers h512 at gqa 8 (TP1/TP2), 4 (TP4) or 2 (TP8), the 12B's at
 * gqa 16 (TP1); h128/gqa1 is Unlimited-OCR's MHA decoder; h128/gqa4 is LFM3 (full layers, and
 * sliding ones with a 256-token window), whose decode band (q_len <= 16) stays on the h128/gqa4
 * decode leg, which ranks above these rows. One kernel serves every q_len (splitting the key
 * range when there are too few tiles to fill the card), so `q_len` cuts no band. `causal` and
 * `window` are runtime fields; block_size is derived: 16.
 *
 * h256 at gqa 4 and 8 take a window only (C_GE 1), leaving the window-0 band to the gqa4 / gqa8
 * legs above. At h256/gqa2 these rows overlap the sliding leg's bands and rank below it
 * (R4D_PRIO_ATTN_WINDOW), as they do below the h128/gqa4 decode leg; every other geometry here
 * is theirs alone. */
#define R4D_WIN_C(NAME, HD, G, KV, WMIN)                                                           \
    static const RadConstraint NAME[] = {                                                          \
        C_EQ("head_dim", HD), C_EQ("gqa", G), C_EQ("block_size", 16), C_GE("causal", 0),           \
        C_GE("window", WMIN), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", KV),                       \
    };
R4D_WIN_C(cWinH64G8Bf16, 64, 8, "bf16", 0) R4D_WIN_C(cWinH64G8I8, 64, 8, "i8", 0)
R4D_WIN_C(cWinH64G7Bf16, 64, 7, "bf16", 0) R4D_WIN_C(cWinH64G7I8, 64, 7, "i8", 0)
R4D_WIN_C(cWinH128G1Bf16, 128, 1, "bf16", 0) R4D_WIN_C(cWinH128G1I8, 128, 1, "i8", 0)
R4D_WIN_C(cWinH128G4Bf16, 128, 4, "bf16", 0) R4D_WIN_C(cWinH128G4I8, 128, 4, "i8", 0)
R4D_WIN_C(cWinH128G8Bf16, 128, 8, "bf16", 0) R4D_WIN_C(cWinH128G8I8, 128, 8, "i8", 0)
R4D_WIN_C(cWinH128G16Bf16, 128, 16, "bf16", 0) R4D_WIN_C(cWinH128G16I8, 128, 16, "i8", 0)
R4D_WIN_C(cWinH256G1Bf16, 256, 1, "bf16", 0) R4D_WIN_C(cWinH256G1I8, 256, 1, "i8", 0)
R4D_WIN_C(cWinH256G2Bf16, 256, 2, "bf16", 0) R4D_WIN_C(cWinH256G2I8, 256, 2, "i8", 0)
R4D_WIN_C(cWinH256G4Bf16, 256, 4, "bf16", 1) R4D_WIN_C(cWinH256G4I8, 256, 4, "i8", 1)
R4D_WIN_C(cWinH256G8Bf16, 256, 8, "bf16", 1) R4D_WIN_C(cWinH256G8I8, 256, 8, "i8", 1)
R4D_WIN_C(cWinH512G1Bf16, 512, 1, "bf16", 0) R4D_WIN_C(cWinH512G1I8, 512, 1, "i8", 0)
R4D_WIN_C(cWinH512G2Bf16, 512, 2, "bf16", 0) R4D_WIN_C(cWinH512G2I8, 512, 2, "i8", 0)
R4D_WIN_C(cWinH512G4Bf16, 512, 4, "bf16", 0) R4D_WIN_C(cWinH512G4I8, 512, 4, "i8", 0)
R4D_WIN_C(cWinH512G8Bf16, 512, 8, "bf16", 0) R4D_WIN_C(cWinH512G8I8, 512, 8, "i8", 0)
/* DSpark uses the same geometry constraints, but requires a positive window. */
R4D_WIN_C(cAnchorH128G1Bf16, 128, 1, "bf16", 1) R4D_WIN_C(cAnchorH128G1I8, 128, 1, "i8", 1)
R4D_WIN_C(cAnchorH128G3Bf16, 128, 3, "bf16", 1) R4D_WIN_C(cAnchorH128G3I8, 128, 3, "i8", 1)
R4D_WIN_C(cAnchorH256G1Bf16, 256, 1, "bf16", 1) R4D_WIN_C(cAnchorH256G1I8, 256, 1, "i8", 1)
R4D_WIN_C(cAnchorH256G2Bf16, 256, 2, "bf16", 1) R4D_WIN_C(cAnchorH256G2I8, 256, 2, "i8", 1)
R4D_WIN_C(cAnchorH256G4Bf16, 256, 4, "bf16", 1) R4D_WIN_C(cAnchorH256G4I8, 256, 4, "i8", 1)
R4D_WIN_C(cAnchorH256G8Bf16, 256, 8, "bf16", 1) R4D_WIN_C(cAnchorH256G8I8, 256, 8, "i8", 1)
R4D_WIN_C(cAnchorH512G1Bf16, 512, 1, "bf16", 1) R4D_WIN_C(cAnchorH512G1I8, 512, 1, "i8", 1)
R4D_WIN_C(cAnchorH512G2Bf16, 512, 2, "bf16", 1) R4D_WIN_C(cAnchorH512G2I8, 512, 2, "i8", 1)
R4D_WIN_C(cAnchorH512G4Bf16, 512, 4, "bf16", 1) R4D_WIN_C(cAnchorH512G4I8, 512, 4, "i8", 1)
R4D_WIN_C(cAnchorH512G8Bf16, 512, 8, "bf16", 1) R4D_WIN_C(cAnchorH512G8I8, 512, 8, "i8", 1)
R4D_WIN_C(cWinH512G16Bf16, 512, 16, "bf16", 0) R4D_WIN_C(cWinH512G16I8, 512, 16, "i8", 0)
#undef R4D_WIN_C
#define R4D_REL_C(NAME, G, KV, ...)                                                                \
    static const RadConstraint NAME[] = {                                                          \
        C_EQ("head_dim", 128), C_EQ("gqa", G), C_EQ("block_size", 16), C_GE("causal", 0),          \
        C_GE("window", 0), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", KV),                          \
        __VA_ARGS__                                                                               \
    };
R4D_REL_C(cRelG1Bf16, 1, "bf16") R4D_REL_C(cRelG1I8, 1, "i8")
R4D_REL_C(cRelG2Bf16, 2, "bf16") R4D_REL_C(cRelG2I8, 2, "i8")
R4D_REL_C(cRelG3Bf16, 3, "bf16") R4D_REL_C(cRelG3I8, 3, "i8")
/* The dispatcher reads the band's upper bound for ragged Q. A block drafter's verify (block 8) has
 * at most eight query rows per sequence, so its columns fit the packed kernel even when total rows
 * do not. */
R4D_REL_C(cRelG3ShortBf16, 3, "bf16", C_LE("q_len", 8))
R4D_REL_C(cRelG3ShortI8, 3, "i8", C_LE("q_len", 8))
R4D_REL_C(cRelG4Bf16, 4, "bf16") R4D_REL_C(cRelG4I8, 4, "i8")
R4D_REL_C(cRelG8Bf16, 8, "bf16") R4D_REL_C(cRelG8I8, 8, "i8")
#undef R4D_REL_C
/* The open-ended window (attn_paged_ahead): non-causal, a window of at least one. */
#define R4D_WIN_AHEAD_C(NAME, HD, G, KV)                                                          \
    static const RadConstraint NAME[] = {                                                          \
        C_EQ("head_dim", HD), C_EQ("gqa", G), C_EQ("block_size", 16), C_EQ("causal", 0),           \
        C_GE("window", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", KV),                          \
    };
R4D_WIN_AHEAD_C(cWinAheadH256G1Bf16, 256, 1, "bf16") R4D_WIN_AHEAD_C(cWinAheadH256G1I8, 256, 1, "i8")
R4D_WIN_AHEAD_C(cWinAheadH256G2Bf16, 256, 2, "bf16") R4D_WIN_AHEAD_C(cWinAheadH256G2I8, 256, 2, "i8")
R4D_WIN_AHEAD_C(cWinAheadH256G4Bf16, 256, 4, "bf16") R4D_WIN_AHEAD_C(cWinAheadH256G4I8, 256, 4, "i8")
R4D_WIN_AHEAD_C(cWinAheadH256G8Bf16, 256, 8, "bf16") R4D_WIN_AHEAD_C(cWinAheadH256G8I8, 256, 8, "i8")
#undef R4D_WIN_AHEAD_C
/* Twelve queries per KV head, head_dim 256 (r4d_attn_paged_h256_gqa12.hip): Qwen3.8-Flash-Next's
 * QSA layers, 24 query heads over 2. `q_len <= 5` is the same `q_len * gqa <= 64` bound, tighter
 * than the legal speculation depths: a depth-7 verify (q_len 8) takes the prefill kernel, which
 * serves any q_len causally. */
static const RadConstraint cAttnPrefillH256G12Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G12Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeGqH256G12Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
/* Six queries per KV head, head_dim 256, paged block 4 (r4d_attn_paged_h256_gqa6_bs4.hip): the
 * gqa12 leg's QSA layers at four ranks. The model's two KV heads are each replicated across a rank
 * pair, so a rank declares 6 queries over its 1 kv head. `q_len <= 10` is `q_len * gqa <= 64` at
 * 6, so a draft block of six or seven positions is a decode launch here. The page stays 4: it is
 * the indexer's block size.
 *
 * The `attn_paged_gate_quant` rows are registered here too (see attn_decode_gq_h256_gqa6_bs4_bf16kv):
 * the `_gq` entry points are instantiated at every ratio, and the block declares the fused op
 * beside its unfused pair, so an unregistered geometry would be reported as a band hole. */
static const RadConstraint cAttnPrefillH256G6Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G6Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* The gate and quantiser as the merge's epilogue at the four-rank ratio: the gqa12 pair's
 * constraints with ratio and verify width moved together (`q_len <= 10`, not `<= 5`). */
static const RadConstraint cAttnDecodeGqH256G6Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
/* The i8 cache (int8 K and V, an f16 scale each per token and head) on the QSA layers' two ratios
 * and at gqa 8 with 16-token pages. */
static const RadConstraint cAttnPrefillH256G12I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256G12I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeGqH256G12I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G6Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256G6Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeGqH256G6Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
/* The rotated int4 and int6 caches (kv-cache-dtype i4r, i6r) at the QSA layers' two ratios, 4-token
 * pages. */
#define R4D_ROT_CONSTRAINTS(Tag, DT)                                                              \
static const RadConstraint cAttnPrefillH256G12##Tag[] = {                                         \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),            \
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", DT),                           \
};                                                                                                \
static const RadConstraint cAttnDecodeH256G12##Tag[] = {                                          \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),            \
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", DT),         \
};                                                                                                \
static const RadConstraint cAttnDecodeGqH256G12##Tag[] = {                                        \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),            \
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", DT),         \
    C_EQ("group", 128), C_IN("act", "sigmoid"),                                                  \
};                                                                                                \
static const RadConstraint cAttnPrefillH256G6Bs4##Tag[] = {                                       \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),             \
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", DT),                           \
};                                                                                                \
static const RadConstraint cAttnDecodeH256G6Bs4##Tag[] = {                                        \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),             \
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", DT),        \
};                                                                                                \
static const RadConstraint cAttnDecodeGqH256G6Bs4##Tag[] = {                                      \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),             \
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", DT),        \
    C_EQ("group", 128), C_IN("act", "sigmoid"),                                                  \
};
R4D_ROT_CONSTRAINTS(I4r, "i4r")
R4D_ROT_CONSTRAINTS(I6r, "i6r")
#undef R4D_ROT_CONSTRAINTS
/* Qwen4-35B-A3B's QSA layers: gqa 4 (four ranks) and gqa 8 (one or two), 4-token pages, every
 * cache. The decode bound is q_len * gqa <= 64 (16 at gqa 4, 8 at gqa 8). */
static const RadConstraint cAttnPrefillH256G4Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G4Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeGqH256G4Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G4Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256G4Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeGqH256G4Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G4Bs4I4r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i4r"),
};
static const RadConstraint cAttnDecodeH256G4Bs4I4r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i4r"),
};
static const RadConstraint cAttnDecodeGqH256G4Bs4I4r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i4r"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G4Bs4I6r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i6r"),
};
static const RadConstraint cAttnDecodeH256G4Bs4I6r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i6r"),
};
static const RadConstraint cAttnDecodeGqH256G4Bs4I6r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i6r"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G8Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G8Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeGqH256G8Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G8Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256G8Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeGqH256G8Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G8Bs4I4r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i4r"),
};
static const RadConstraint cAttnDecodeH256G8Bs4I4r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i4r"),
};
static const RadConstraint cAttnDecodeGqH256G8Bs4I4r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i4r"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G8Bs4I6r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i6r"),
};
static const RadConstraint cAttnDecodeH256G8Bs4I6r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i6r"),
};
static const RadConstraint cAttnDecodeGqH256G8Bs4I6r[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i6r"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G8I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256G8I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeGqH256G8I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH128G8Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Non-causal is served, the window is not.
 *
 * `causal` is a runtime field of R4DArgs: at cz == 0 the shared decode kernel bounds the key by
 * ctx - 1 instead of the row's own position, which is a block-diffusion drafter's block attending
 * to the whole context and itself (r4d_attn_decode_h256_gqa6.hip, klimit). DSpark issues a
 * non-causal gqa8 decode (16 heads over 2 kv at head_dim 128, over 7 noise rows).
 *
 * `window` stays C_EQ 0 because it is a template parameter: this dispatch instantiates WIN = 0,
 * so a windowed geometry would silently attend to everything. */
static const RadConstraint cAttnDecodeH128G8Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* The i8 cache on the same pair (MiniCPM5-2B's trunk and its DSpark drafter). */
static const RadConstraint cAttnPrefillH128G8I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128G8I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};

/* Seven queries per kv head at head_dim 128 (Nanbeige4.3-33B: 56 query heads over 8), from
 * r4d_attn_paged_h128_gqa7.hip. Same body and the same 48 query positions a prefill block as the
 * gqa-8 pair above, at 21 warps rather than 24 because 7 does not divide 384 rows. The decode leg
 * holds 63 rows of q_len * gqa, so nine query positions where gqa 8 stops at eight; a wider verify
 * takes the prefill kernel. */
static const RadConstraint cAttnPrefillH128G7I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 7), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128G7Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 7), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH128G7I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 7), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 9), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128G7Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 7), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 9), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};

/* Six queries per kv head at head_dim 128 (Nanbeige4.3-3B: 48 query heads over 8, and its
 * DFlash2 drafter), from r4d_attn_paged_h128_gqa6.hip. 24 warps (64 query positions per prefill
 * block) and a 60-row decode cap (ten query positions). */
static const RadConstraint cAttnPrefillH128G6I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128G6Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH128G6I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128G6Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};

/* head_dim 128 at ratio ONE: plain MHA (the Unlimited-OCR decoder, 10 query heads over 10), from
 * r4d_attn_paged_h128_gqa1.hip. The decode leg caps at 64 query rows, which at this ratio is a
 * plain q_len <= 64; the prefill leg has no query-row cap. */
static const RadConstraint cAttnPrefillH128G1I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 1), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128G1Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 1), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH128G1I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 1), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 64), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128G1Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 1), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 64), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};

/* Two queries per KV head at head_dim 128 (Qwen3-1.7B, Qwen3-ASR's decoder): the gqa8 pair's
 * constraints with the ratio and the decode verify width changed together. A decode workgroup
 * holds 64 (query, head) rows, so q_len <= 32 at gqa 2. */
static const RadConstraint cAttnPrefillH128G2I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128G2Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH128G2I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128G2Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Sixteen queries per KV head at head_dim 128 (Nemotron-H's 32 over 2): q_len <= 8 at decode, eight
 * waves, so a verify of LiLiCorr's 7 drafts runs the decode kernel a plain decode runs. */
static const RadConstraint cAttnPrefillH128G16I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 16), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128G16Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 16), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH128G16I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 16), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeGqH128G16I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 16), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeH128G16Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 16), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeGqH128G16Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 16), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};

/* Key rename: libr4d writes C_IN("q_dtype","bf16") and C_IN("kv_dtype","bf16"); docs/OPS.md's
 * `attn_dense` has one `dtype`. The predicate is unchanged.
 *
 * No constraint on `window`: it is optional and vision towers omit it, and a constraint on an
 * absent key does not hold. The kernel refuses a non-zero window at launch (r4d_rad_attn_vit). */
static const RadConstraint cAttnVit[] = {
    C_EQ("head_dim", 72), C_EQ("gqa", 1), C_EQ("causal", 0), C_IN("dtype", "bf16"),
};

/* `cast` at bf16 -> bf16: a strided row copy, the device arm for an architecture that taps an
 * intermediate residual stream (DFlash2 conditions its drafter on the trunk's hidden states at five
 * layers) and must copy rows out of a buffer the next layer overwrites. Without it `cast` resolves
 * only to ref on the host. Only from == to == bf16: this kernel copies bytes, it does not
 * convert. */
static const RadConstraint cCastBf16[] = {
    C_IN("from", "bf16"), C_IN("to", "bf16"),
};
/* The audio attention's window: a query's keys are held in LDS, 64 of them at most. */
/* `cast` widening bf16 -> f32: an exact conversion, the form a pooled embedding leaves the
 * device in. */
static const RadConstraint cCastF32[] = {
    C_IN("from", "f32"), C_IN("to", "f32"),
};
/* `cast` narrowing bf16 -> f16, rounded to nearest: the f16 activation of a 4-bit weight's skinny
 * GEMM (w4a16_asym) where no rotation produces one. */
/* `cast` narrowing f32 -> bf16, rounded to nearest even: an f32 latent into a bf16 network (the
 * MiniMax-H3 latent upscaler's input voxels). */
/* Dense attention at the (head_dim, gqa) pairs r4d_attn_dense_bf16.hip compiles: an encoder's,
 * bidirectional with any window, or a text encoder's causal prompt. gqa 1 at 256 and 512 is
 * attn_dense_small_h256's and the wide kernel's. */
/* Causal or not at head_dim 64: a vision tower's heads, and a codec's sliding causal layers. */
/* KEY RENAME. libr4d writes C_IN("q_dtype","bf16") and C_IN("kv_dtype","bf16"); docs/OPS.md's
 * `attn_dense` has one `dtype` because nothing about a dense bf16 tower is mixed-precision. The
 * predicate -- "bf16, and nothing else" -- is unchanged. */
static const RadConstraint cAttnDenseH64[] = {
    C_EQ("head_dim", 64), C_EQ("gqa", 1), C_IN("dtype", "bf16"),
};
/* attn_paged over a causal window of 1..93 keys at head_dim 64, seven queries per kv head, a bf16
 * cache in blocks of 16 (r4d_attn_window_small_h64.hip). Any q_len, varlen. */
static const RadConstraint cAttnWinSmallH64G7[] = {
    C_EQ("head_dim", 64), C_EQ("gqa", 7), C_EQ("block_size", 16), C_EQ("causal", 1),
    C_GE("window", 1), C_LE("window", 93), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* attn_dense_rope at head_dim 64 over segments of at most 8 rows (max_seqlen bounds them: the
 * kernel holds a segment in LDS). */
static const RadConstraint cAttnDenseRopeH64[] = {
    C_EQ("head_dim", 64), C_GE("max_seqlen", 1), C_LE("max_seqlen", 8), C_IN("dtype", "bf16"),
};
/* head_dim 80 without GQA: C-RADIO's ViT heads (Nemotron-3.5-Bolt's vision tower), bidirectional. */
static const RadConstraint cAttnDenseH80[] = {
    C_EQ("head_dim", 80), C_EQ("gqa", 1), C_IN("dtype", "bf16"),
};
/* head_dim 96 without GQA: Muse Glimmer's vision tower heads (16 of 96). */
static const RadConstraint cAttnDenseH96[] = {
    C_EQ("head_dim", 96), C_EQ("gqa", 1), C_IN("dtype", "bf16"),
};
/* head_dim 160 without GQA: Cohere Transcribe 2's conformer, eight heads of 160 over a 1280-wide
 * encoder, bidirectional over cu_seqlens segments -- the same shape as the vision towers' at 80
 * and 96, and so the same instantiation. */
static const RadConstraint cAttnDenseH160[] = {
    C_EQ("head_dim", 160), C_EQ("gqa", 1), C_IN("dtype", "bf16"),
};
/* head_dim 256 without GQA, sequences past the small kernel's. */
static const RadConstraint cAttnDenseH256G1[] = {
    C_EQ("head_dim", 256), C_EQ("gqa", 1), C_GE("max_seqlen", 33), C_IN("dtype", "bf16"),
};
/* Unlimited-OCR's SAM tower (r4d_sam_attn_bf16.hip): one block per (segment, tile, head), a thread
 * a query row, q and the output accumulator in registers; only head_dim 64 is instantiated and a
 * rel_pos table that is not 2*tile-1 rows is linear-resampled on read (get_rel_pos), so the 127-row
 * global tables serve a 40-grid block as 79 rows. */
static const RadConstraint cSamAttn[] = {
    C_EQ("head_dim", 64), C_IN("dtype", "bf16"),
};

static const RadConstraint cAttnDenseH256G2[] = {
    C_EQ("head_dim", 256), C_EQ("gqa", 2), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH256G4[] = {
    C_EQ("head_dim", 256), C_EQ("gqa", 4), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH256G6[] = {
    C_EQ("head_dim", 256), C_EQ("gqa", 6), C_IN("dtype", "bf16"),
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
/* A head in a wave's registers with a rotary pair in one lane: head_dim a multiple of 32 up to
 * 1024. The shim refuses a rotary_dim whose half is not a multiple of 32 (neox) by name. */

/* ---- gated delta net ----------------------------------------------------------------------- */
static const RadConstraint cGdnChunkScan[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("chunk", 64),
};
static const RadConstraint cGdnKktSolve[] = {
    C_EQ("head_k", 128), C_EQ("chunk", 64),
    C_IN("head_ratio", "1 2 3 4 6 8"),      /* the instances the launch has (KK_LAUNCH) */
};
static const RadConstraint cGdnRecurrentUpdate[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128),
};
/* r4d_gdp.hip: head_k is compiled in, head_v is whole 32-row slices (a wave's lanes, or the
 * chunk kernel's two 16-row value tiles). The chunk kernel holds a block's query rows in 32 LDS
 * rows, which 64 steps fill only at householder >= 2; `chunk` is not constrained because the
 * kernel always blocks at 64 steps, which equals any other block to summation order (OPS.md). */
static const RadConstraint cGdpUpdate[] = {
    C_EQ("head_k", 128), C_GE("head_v", 32), C_LE("head_v", 128), C_DIV("head_v", 32),
    C_GE("householder", 1), C_LE("householder", 4), C_GE("heads", 1), C_LE("heads", 65535),
    C_IN("mode", "prefill verify"), C_IN("dtype", "bf16"),
};
static const RadConstraint cGdpChunk[] = {
    C_EQ("head_k", 128), C_GE("head_v", 32), C_LE("head_v", 128), C_DIV("head_v", 32),
    C_GE("householder", 2), C_LE("householder", 4), C_GE("heads", 1), C_LE("heads", 65535),
    C_IN("dtype", "bf16"),
};
/* q_len <= 8 is the register window: the fold preloads a sequence's tokens into registers and
 * indexes them at compile time, as the standalone update does. The entry point checks the conv
 * cache's depth against the same bound. */
static const RadConstraint cGdnConvRecurrentUpdate[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("conv_width", 4), C_GE("q_len", 1),
    C_LE("q_len", 8),
};
/* The tree fold: a 15-node tree and its anchor row, RU_TMAX records. */
static const RadConstraint cGdnConvRecurrentUpdateTree[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("conv_width", 4), C_GE("q_len", 1),
    C_LE("q_len", 16), C_IN("state_form", "anchor"),
};

/* ---- all-gather -------------------------------------------------------------------------------
 * Issued only by the vocab-parallel sampler's candidate merge. No `exact` key: a gather moves its
 * payload and cannot be lossy. dtype gives the element size (the pairs are half u32), and both
 * spellings of each type are listed because the arch blocks declare `bf16`/`fp32` and
 * core/sample/sampler.cpp `f32` (r4d_ar_dtype_code accepts either). */
static const RadConstraint cArGather2[] = {
    C_EQ("world_size", 2), C_IN("dtype", "bf16 fp16 f16 fp32 f32 i8 u8 fp8_e4m3"),
    C_P2P,
};
/* The same gather at a width whose handshake is the wide family's tree, not one peer flag; the
 * dtype set is cArGather2's. */
static const RadConstraint cArGather4[] = {
    C_EQ("world_size", 4), C_IN("dtype", "bf16 fp16 f16 fp32 f32 i8 u8 fp8_e4m3"),
    C_P2P,
};
static const RadConstraint cArGather8[] = {
    C_EQ("world_size", 8), C_IN("dtype", "bf16 fp16 f16 fp32 f32 i8 u8 fp8_e4m3"),
    C_P2P,
};

/* ---- all-reduce ------------------------------------------------------------------------------
 * `exact` separates the exact sum from the lossy wire; a request that does not declare it gets no
 * kernel. Message size separates one-shot from two-shot at widths that have both: the two-shot rows
 * start above R4D_AR_WIDE_ONESHOT_MAX_ELEMS, so the band at or under it resolves only the one-shot,
 * and above it both match and R4D_PRIO_AR_TWOSHOT > R4D_PRIO_AR_ONESHOT picks the two-shot. The GE
 * is one past the bound so the lower band ends on it, a multiple of every DIV here (see
 * pAllReduce's `numel`). The selector makes the choice, so the band report names it. The ti8 wire
 * needs no such key: exact=0 separates it, and it serves its own small messages exactly.
 *
 * The exact rows list both spellings of each type: `r4d_ar_dtype_code` accepts bf16, fp16/f16 and
 * fp32/f32, and a caller that declares `f32` -- the spelling the entry point documents -- matched
 * no row while the mask said only `fp32`, so a world-3 exact all-reduce could not resolve at all.
 * The lossy rows keep the 16-bit set: their wire codes and packs have no 32-bit payload. */
static const RadConstraint cArExact[] = {
    C_EQ("world_size", 2), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_P2P,
};
static const RadConstraint cArGather3[] = {
    C_EQ("world_size", 3), C_IN("dtype", "bf16 fp16 f16 fp32 f32 i8 u8 fp8_e4m3"),
    C_P2P,
};
static const RadConstraint cArGather6[] = {
    C_EQ("world_size", 6), C_IN("dtype", "bf16 fp16 f16 fp32 f32 i8 u8 fp8_e4m3"),
    C_P2P,
};
static const RadConstraint cArExact3[] = {
    C_EQ("world_size", 3), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_P2P,
};
static const RadConstraint cArExact6[] = {
    C_EQ("world_size", 6), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_P2P,
};
static const RadConstraint cArExact4[] = {
    C_EQ("world_size", 4), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_P2P,
};
static const RadConstraint cArExact8[] = {
    C_EQ("world_size", 8), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_P2P,
};
/* No DIV: the three-rank two-shot shards unevenly (r4d_rad_ar_twoshot_3rank_exact), so the only
 * shape it needs is the 16-byte push ar_setup already checks. */
static const RadConstraint cArTsExact3[] = {
    C_EQ("world_size", 3), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_GE("numel", R4D_AR_WIDE_ONESHOT_MAX_ELEMS + 1), C_LE("numel", R4D_AR_TWOSHOT_WIDE_MAX_ELEMS),
    C_P2P,
};
static const RadConstraint cArTsExact6[] = {
    C_EQ("world_size", 6), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_GE("numel", R4D_AR_WIDE_ONESHOT_MAX_ELEMS + 1), C_LE("numel", R4D_AR_TWOSHOT_WIDE_MAX_ELEMS),
    C_P2P,
};
static const RadConstraint cArTsExact4[] = {
    C_EQ("world_size", 4), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_DIV("numel", 64), C_GE("numel", R4D_AR_WIDE_ONESHOT_MAX_ELEMS + 1),
    C_LE("numel", R4D_AR_TWOSHOT_WIDE_MAX_ELEMS),
    C_P2P,
};
/* The same at `overlap` 1 (tArTs4Lane), so a pipelined prefill on the exact wire does not get the
 * wide launch above, which holds the card beside the other piece's work. */
static const RadConstraint cArTsExact4Lane[] = {
    C_EQ("world_size", 4), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_DIV("numel", 64), C_GE("numel", R4D_AR_WIDE_ONESHOT_MAX_ELEMS + 1),
    C_LE("numel", R4D_AR_TWOSHOT_WIDE_MAX_ELEMS),
    C_EQ("overlap", 1), C_P2P,
};
static const RadConstraint cArTsExact8[] = {
    C_EQ("world_size", 8), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_DIV("numel", 64), C_GE("numel", R4D_AR_8RANK_ONESHOT_MAX_ELEMS + 1),
    C_LE("numel", R4D_AR_TWOSHOT_WIDE_MAX_ELEMS),
    C_P2P,
};
static const RadConstraint cArWht6[] = {
    C_EQ("world_size", 2), C_EQ("exact", 0), C_IN("dtype", "bf16 fp16"), C_DIV("numel", 64),
    C_P2P,
};
/* The same two at `overlap` 1: the rows below whose launch defaults leave the CUs to compute. */
static const RadConstraint cArExactLane[] = {
    C_EQ("world_size", 2), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 f16 fp32 f32"), C_EQ("overlap", 1),
    C_P2P,
};
static const RadConstraint cArWht6Lane[] = {
    C_EQ("world_size", 2), C_EQ("exact", 0), C_IN("dtype", "bf16 fp16"), C_DIV("numel", 64),
    C_EQ("overlap", 1), C_P2P,
};
/* DIV 32, not 96: the three-rank split is uneven in whole groups (r4d_rad_ar_twoshot_3rank_ti8). */
static const RadConstraint cArTi8Ts3[] = {
    C_EQ("world_size", 3), C_EQ("exact", 0), C_IN("dtype", "bf16 fp16"), C_DIV("numel", 32),
    C_P2P,
};
static const RadConstraint cArTi8Ts4[] = {
    C_EQ("world_size", 4), C_EQ("exact", 0), C_IN("dtype", "bf16 fp16"), C_DIV("numel", 128),
    C_P2P,
};
/* The same at `overlap` 1 (tArTs4Lane). */
static const RadConstraint cArTi8Ts4Lane[] = {
    C_EQ("world_size", 4), C_EQ("exact", 0), C_IN("dtype", "bf16 fp16"), C_DIV("numel", 128),
    C_EQ("overlap", 1), C_P2P,
};

/* ---- GEMM ------------------------------------------------------------------------------------
 * DFlash2's grouped dynamic depthwise convolution. block_size must be a power of two (the body
 * masks the position with block_size-1), which no constraint can express; the entry point
 * rejects others. */
/* dflash_tree's frontier (nodes x top_k children) and its node table live in LDS. */
/* The sandwich-norm joins hold 24 elements a thread over a 256-thread block (n <= 6144), and the
 * route form quantises in whole 128-column groups. pair_argmax takes any row; expert_scale's top_k
 * is the router's, at most 64. */
static const RadConstraint cNormJoin[] = {
    C_GE("n", 1), C_LE("n", 6144), C_IN("dtype", "bf16"),
};
static const RadConstraint cNormJoinRoute[] = {
    C_GE("n", 128), C_LE("n", 6144), C_DIV("n", 128), C_EQ("group", 128), C_IN("dtype", "bf16"),
};
/* The depth is states plus cur, at most 16 values in the kernel's LDS (r4d_attn_res.hip). */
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
static const RadConstraint cAttnResMixMulti[] = {
    C_GE("n_state", 0), C_LE("n_state", 15), C_IN("dtype", "bf16"),
};
/* Runtime LoRA. Any M, K and N: the scalar kernels loop over whatever extents arrive, and the grid
 * is M blocks (shrink) or M strips of 256 columns (expand). R and S are bounded only by the shims'
 * 32-bit index sanity. The dtype set is every activation the decode reads (an fp8 or i8 one with
 * its scale stream) and the three outputs a GEMM writes. */
static const RadConstraint cLoraShrink[] = {
    C_GE("R", 1), C_LE("R", 65536), C_GE("S", 1), C_LE("S", 1048576),
    C_IN("dtype", "bf16 f16 f32 fp8_e4m3 fp8_e5m2 i8"),
};
static const RadConstraint cLoraExpand[] = {
    C_GE("R", 1), C_LE("R", 65536), C_GE("S", 1), C_LE("S", 1048576),
    C_IN("dtype", "bf16 f16 f32"),
};
/* The tiled rows (r4d_lora_bf16.hip). Shrink is two rows because a constraint on an absent
 * parameter does not hold: a bf16 activation has no `group`, and a coded one is the WMMA's only
 * when its group is whole 32-wide steps (the scale is applied a step at a time). Anything else
 * (f16, f32, a coded activation with another group or none declared) is the scalar row's. */
static const RadConstraint cLoraShrinkWmma[] = {
    C_GE("R", 1), C_LE("R", 65536), C_GE("S", 1), C_LE("S", 1048576), C_IN("dtype", "bf16"),
};
static const RadConstraint cLoraShrinkWmmaQ[] = {
    C_GE("R", 1), C_LE("R", 65536), C_GE("S", 1), C_LE("S", 1048576),
    C_IN("dtype", "fp8_e4m3 fp8_e5m2 i8"), C_GE("group", 32), C_DIV("group", 32),
};

/* ---- the routed mixture of experts ----------------------------------------------------------
 *
 * The router's `n_expert` bound is a hard limit: the selection keeps a lane's share of a row's
 * logits in registers, and the scatter's small form keeps a one-word-per-expert LDS histogram,
 * both sized at r4d_moe.hip's kMaxExpert (see cRouterTopK). A wider model needs a different kernel.
 *
 * The GEMM's N%64 is the block's N tile and K%128 the scale group; `group` must equal that
 * block, so the selector, not the launch, declines any other quantisation. */
static const RadConstraint cScaleRows[] = {
    C_GE("M", 1), C_GE("n", 1), C_IN("dtype", "bf16"),
};
/* NemoChonk's (mistrallarge5) elementwise ops, bf16 rows (r4d_nemochonk_elem_bf16.hip). The entry
 * points take any n and row pitch (eight columns a thread where pitches and bases allow) and at
 * most 8 streams, ref_wres.cpp's bound. */
static const RadConstraint cRelu2Clamped[] = {
    C_GE("M", 1), C_GE("n", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cWres[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("streams", 1), C_LE("streams", 8), C_IN("dtype", "bf16"),
};
static const RadConstraint cWresHadQuantI8g[] = {
    C_GE("M", 1), C_DIV("n", R4D_I8_GROUP), C_GE("streams", 1), C_LE("streams", 8),
    C_EQ("group", R4D_I8_GROUP), C_IN("dtype", "bf16"),
};
static const RadConstraint cWresHadQuantIq8r[] = {
    C_GE("M", 1), C_DIV("n", 2 * R4D_I8_GROUP), C_GE("streams", 1), C_LE("streams", 8),
    C_EQ("group", 2 * R4D_I8_GROUP), C_IN("dtype", "bf16"),
};
static const RadConstraint cGdpGateNormHadQuantI8g[] = {
    C_GE("M", 1), C_DIV("n", R4D_I8_GROUP), C_EQ("head_dim", 64),
    C_EQ("group", R4D_I8_GROUP), C_IN("dtype", "bf16"),
};
/* The gated residual. `n <= 7552` and `hc <= 4` bound hc*n at 30208, inside the 30576 bf16
 * elements kernel A can hold the normed row in after its 4384 bytes of static planes in 64 KiB
 * (kHcLdsMaxHN); no device fallback exists for a wider stream (libref is host domain). 7552 is the
 * widest multiple of 128 under that bound at hc = 4. `n` divisible by 128 is both the workgroup's
 * channel tile and the scale group, so a workgroup owns whole groups. */
static const RadConstraint cHcRead[] = {
    C_GE("M", 1), C_DIV("n", 128), C_LE("n", 7552), C_GE("hc", 2), C_LE("hc", 4),
    C_GE("lowrank", 1), C_LE("group", 128), C_LE("inject", 1), C_IN("dtype", "bf16"),
    C_IN("mix", "bf16"),
};
/* The mixing matrices as E4M3 rows (r4d_hc_fp8.h). `n` a multiple of 512 keeps hc*n a whole
 * number of the down dot's 512-element steps at any hc; `lowrank` a multiple of 64 up to 512 makes
 * the up row's quarter (its scale group) one to eight sixteen-code loads. */
static const RadConstraint cHcReadE4m3[] = {
    C_GE("M", 1), C_DIV("n", 512), C_LE("n", 7552), C_GE("hc", 2), C_LE("hc", 4),
    C_DIV("lowrank", 64), C_LE("lowrank", 512), C_LE("group", 128), C_LE("inject", 1),
    C_IN("dtype", "bf16"), C_IN("mix", "e4m3"),
};
static const RadConstraint cHcPlain[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
};
/* GLM's split projection only: eight 2048-column chunks of a 4 x 4096 residual. */
/* Mamba-2 at a 128-wide state (four registers a lane) and heads in rows of 16 (four waves of four
 * rows): Nemotron-H's 64. */
static const RadConstraint cDsaPool[] = { C_GE("M", 1), C_EQ("n", 128), C_EQ("ratio", 4),
                                          C_IN("dtype", "bf16") };
static const RadConstraint cDsaQuery[] = { C_GE("M", 1), C_LE("M", 2147483644), C_EQ("n", 128),
                                           C_IN("dtype", "bf16") };
static const RadConstraint cGemmNtF32[] = { C_GE("M", 1),         C_LE("M", 65535),
                                            C_GE("N", 1),         C_LE("N", 65536),
                                            C_GE("K", 1),         C_LE("K", 16384),
                                            C_IN("dtype", "bf16") };
static const RadConstraint cDsaScore[] = {
    C_GE("M", 1),      C_LE("M", 65535), C_EQ("n", 128),           C_EQ("heads", 32),
    C_GE("blocks", 1), C_GE("seqs", 1),  C_IN("dtype", "fp8_e4m3")
};
static const RadConstraint cMlaAttn[] = {
    C_GE("M", 1),      C_LE("M", 65535),  C_EQ("latent_dim", 512), C_GE("heads", 1),
    C_LE("heads", 64), C_GE("blocks", 1), C_EQ("block_size", 4),   C_IN("dtype", "bf16")
};
static const RadConstraint cMlaAttnPaged[] = {
    C_GE("M", 1),       C_LE("M", 65535),     C_EQ("latent_dim", 512), C_EQ("rope_dim", 64),
    C_GE("heads", 1),   C_LE("heads", 64),    C_GE("block_size", 1),   C_LE("block_size", 256),
    C_IN("dtype", "bf16")
};
static const RadConstraint cVhaPostmix[] = {
    C_GE("M", 1),       C_LE("M", 65535),     C_GE("heads", 1),      C_LE("heads", 64),
    C_GE("head_dim", 1), C_GE("rank", 1),     C_LE("rank", 64),      C_IN("dtype", "bf16")
};
static const RadConstraint cHcaCompress[] = {
    C_GE("M", 1),       C_GE("n", 32),        C_LE("n", 1024),       C_GE("ratio", 1),
    C_GE("rotary_dim", 0), C_IN("dtype", "bf16")
};
static const RadConstraint cHcaAttn[] = {
    C_GE("M", 1),       C_LE("M", 65535),     C_EQ("latent_dim", 512), C_GE("heads", 1),
    C_LE("heads", 64),  C_GE("ratio", 0),     C_GE("window", 1),     C_GE("block_size", 1),
    C_LE("block_size", 256), C_IN("dtype", "bf16")
};
/* The paged op's prefill row: sixteen query rows and one head a workgroup over the history staged
 * a chunk at a time, so a key load serves the tile's rows (the decode row re-reads it once a row).
 * It outranks the decode row at 64 rows and up; under that floor the decode row keeps the launch,
 * because a speculative verify of k + 1 rows (the scratch row cap, kPagedRows in r4d_mla.hip) must
 * match the single-row decodes bit for bit, which a second kernel cannot promise. The floor also
 * names the tile's own shape: without a row span to share it has nothing to amortize. */
static const RadConstraint cMlaAttnPagedTile[] = {
    C_GE("M", 64),      C_LE("M", 65535),     C_EQ("latent_dim", 512), C_EQ("rope_dim", 64),
    C_GE("heads", 1),   C_LE("heads", 64),    C_GE("block_size", 1),   C_LE("block_size", 256),
    C_IN("dtype", "bf16")
};
static const RadConstraint cMlaProject[] = { C_GE("M", 1),
                                             C_LE("M", 65535),
                                             C_GE("heads", 1),
                                             C_LE("heads", 64),
                                             C_IN("head_dim", "128 192 256"),
                                             C_EQ("latent_dim", 512),
                                             C_IN("mode", "absorb expand"),
                                             C_IN("dtype", "bf16") };

static const RadConstraint cVhaPostmixSplit[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1), C_LE("heads", 64),
    C_GE("head_dim", 1), C_GE("rank", 1), C_LE("rank", 64), C_IN("dtype", "bf16") };
static const RadConstraint cDsaIndexStore[] = { C_GE("M", 1), C_EQ("n", 128), C_GE("block_size", 1) };
static const RadConstraint cDsaTokenScore[] = { C_GE("M", 1),
                                                C_LE("M", 65535),
                                                C_EQ("n", 128),
                                                C_GE("heads", 1),
                                                C_LE("heads", 64),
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
/* NemoChonk's sparse attention (r4d_attn_mqa_sparse_h256.hip, r4d_quant_pow2_e4m3.hip). */
/* NemoChonk's indexer (rad_block_sdsa.h): 4 heads, and top 2048 at window 0. ERNIE keeps the
 * generic rows above. */
static const RadConstraint cDsaTokenScoreH4[] = { C_GE("M", 1), C_LE("M", 65535), C_EQ("n", 128),
                                                  C_EQ("heads", 4), C_GE("window", 0),
                                                  C_GE("block_size", 1), C_GE("seqs", 1),
                                                  C_IN("dtype", "fp8_e4m3") };
static const RadConstraint cDsaTokenSelectNemo[] = { C_GE("M", 1), C_LE("M", 65535),
                                                     C_EQ("topk", 2048), C_EQ("window", 0),
                                                     C_GE("block_size", 1), C_GE("seqs", 1) };
static const RadConstraint cMqaSparseBf16[] = { C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1),
                                                C_LE("heads", 64), C_EQ("head_dim", 256),
                                                C_GE("block_size", 1), C_IN("dtype", "bf16"),
                                                C_IN("kv_dtype", "bf16") };
static const RadConstraint cMqaSparseFp8ds[] = { C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1),
                                                 C_LE("heads", 64), C_EQ("head_dim", 256),
                                                 C_GE("block_size", 1), C_IN("dtype", "bf16"),
                                                 C_IN("kv_dtype", "fp8_ds") };
static const RadConstraint cDsaQuantPow2[] = { C_GE("M", 1), C_GE("n", 1), C_LE("n", 4096),
                                               C_IN("dtype", "bf16") };
static const RadConstraint cKvStoreFp8ds[] = { C_GE("M", 1), C_GE("head_dim", 128),
                                               C_LE("head_dim", 4096), C_DIV("head_dim", 128),
                                               C_GE("block_size", 1) };
static const RadConstraint cMlaAttnSparseI8[] = { C_GE("M", 1),
                                                  C_LE("M", 65535),
                                                  C_EQ("latent_dim", 512),
                                                  C_GE("heads", 1),
                                                  C_LE("heads", 64),
                                                  C_IN("rope_dim", "0 64"),
                                                  C_GE("block_size", 1),
                                                  C_LE("block_size", 256),
                                                  C_IN("dtype", "bf16"),
                                                  C_IN("kv_dtype", "i8") };
static const RadConstraint cMlaAttnSparse[] = { C_GE("M", 1),
                                                C_LE("M", 65535),
                                                C_EQ("latent_dim", 512),
                                                C_GE("heads", 1),
                                                C_LE("heads", 64),
                                                C_IN("rope_dim", "0 64"),
                                                C_GE("block_size", 1),
                                                C_LE("block_size", 256),
                                                C_IN("dtype", "bf16") };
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
/* Decompressed MLA prefill launches: partial-out attention row, two-partial merge, and final
 * combine. head_dim 256, block 16, one slot per sequence; f32 O/m/l split-KV partial layout. */
static const RadConstraint cAttnPartial[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1), C_LE("heads", 64),
    C_EQ("head_dim", 256), C_EQ("block_size", 16), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnPartialMerge[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1), C_LE("heads", 64),
    C_EQ("head_dim", 256), C_IN("dtype", "f32"),
};
static const RadConstraint cAttnCombine[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1), C_LE("heads", 64),
    C_EQ("head_dim", 256), C_IN("dtype", "bf16"),
};
/* The matrix row outranks the wave row (mla_attn_bf16) at every M, the pairing walking the union
 * of both rows' pages: measured cold on gfx1201 (r4d_selftest --perfmla), a 2048-row chunk
 * with DSA tables (fill topk:16) takes 7.1 ms against 12.4 ms on the wave row and 13.0 ms on the
 * positional pairing, fresh 3.8 against 6.3 ms, a decode step of 8x6 rows 0.23 against 0.82 ms. */
static const RadConstraint cMlaMatrix[] = { C_GE("M", 1),
                                            C_LE("M", 65535),
                                            C_EQ("latent_dim", 512),
                                            C_GE("heads", 8),
                                            C_LE("heads", 64),
                                            C_DIV("heads", 8),
                                            C_GE("blocks", 1),
                                            C_EQ("block_size", 4),
                                            C_IN("dtype", "bf16") };
/* GLM's prefill splits MLA by rows, a rank holding every head of its rows: the rows row loads a
 * key chunk once for a workgroup of 64 heads and outranks the matrix row there. Measured on gfx1201
 * (r4d_selftest --perfmla 512 513 64 20 topk:16:16000), a rank's run of 512 rows takes 3.9 ms
 * against 12.3 ms on the matrix row, and the 4096 rows x 8 heads it replaces 14.0 ms on the paired
 * matrix row. Under 32 rows its launcher runs the matrix row's kernel (r4d_mla.hip); a bound on M
 * here would cut every mla_attn band at 32, the eight-head ones too. */
static const RadConstraint cMlaRows[] = { C_GE("M", 1),         C_LE("M", 65535),
                                          C_EQ("latent_dim", 512), C_EQ("heads", 64),
                                          C_GE("blocks", 1),       C_EQ("block_size", 4),
                                          C_IN("dtype", "bf16") };
/* The three rows over an E4M3 latent cache: each bf16 row's constraints and kv_dtype fp8_e4m3,
 * ranked above all three bf16 rows (which state no kv_dtype and would otherwise also match), in
 * the bf16 rows' order among themselves. The kernels are the bf16 rows' with the key load
 * decoding E4M3 (r4d_mla.hip). */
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
/* `n` is bounded by LDS: nh (hc*n) and ne (n) are both bf16 and live through the second phase;
 * 28672 elements is that budget at hc 4. */
static const RadConstraint cMtpEnter[] = {
    C_GE("M", 1), C_GE("n", 128), C_LE("n", 5734), C_GE("hc", 2), C_LE("hc", 4),
    C_IN("dtype", "bf16"), C_IN("fc", "bf16"),
};
/* The fc matrices as E4M3 rows, read by the tiled kernel at every row count: `n` a multiple of
 * its 64-column K slice and of the 128-column scale group. */
static const RadConstraint cMtpEnterE4m3[] = {
    C_GE("M", 1), C_DIV("n", 128), C_LE("n", 5734), C_GE("hc", 2), C_LE("hc", 4),
    C_IN("dtype", "bf16"), C_IN("fc", "e4m3"),
};
/* 512 is r4d_moe.hip's kMaxExpert, a hard limit: the router keeps a lane's share of the row's
 * logits in registers (16 per lane at 512, a separate instantiation) and both scatter forms keep an
 * n_expert + 1 histogram in LDS. Qwen3.8-Flash-Next routes 10 of 512. */
static const RadConstraint cRouterTopK[] = {
    C_GE("M", 1), C_GE("n_expert", 1), C_LE("n_expert", 512), C_GE("top_k", 1),
    C_LE("top_k", 32), C_IN("dtype", "bf16"),
};
static const RadConstraint cRouterSigmoid[] = { C_GE("M", 1),        C_LE("M", 65535),
                                                C_GE("n_expert", 1), C_LE("n_expert", 512),
                                                C_GE("top_k", 1),    C_LE("top_k", 32),
                                                C_IN("dtype", "f32") };
static const RadConstraint cRouterSigmoidGroup[] = { C_GE("M", 1),        C_LE("M", 65535),
                                                     C_GE("n_expert", 1), C_LE("n_expert", 512),
                                                     C_GE("top_k", 1),    C_LE("top_k", 32),
                                                     C_GE("n_group", 1),  C_LE("n_group", 32),
                                                     C_IN("dtype", "f32") };
/* The sort's single-workgroup form bounds M * top_k at 1024, which the shim checks. */
static const RadConstraint cRouterSigmoidScatter[] = { C_GE("M", 1),        C_LE("M", 1024),
                                                       C_GE("n_expert", 1), C_LE("n_expert", 512),
                                                       C_GE("top_k", 1),    C_LE("top_k", 32),
                                                       C_IN("dtype", "f32") };
static const RadConstraint cRouterSigmoidGemmTopkScatter[] = {
    C_GE("M", 1), C_LE("M", 64), C_DIV("K", 16), C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32), C_IN("dtype", "bf16"),
};
/* The selection's bounds and the skinny GEMM's decode band: four 16-row tiles. */
static const RadConstraint cRouterGemmTopkScatter[] = {
    C_GE("M", 1), C_LE("M", 64), C_DIV("K", 16), C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32), C_IN("dtype", "bf16"),
};
static const RadConstraint cMoeScatter[] = {
    C_GE("M", 1), C_GE("n_expert", 1), C_LE("n_expert", 512), C_GE("top_k", 1),
};
static const RadConstraint cMoeMx[] = {
    C_GE("M", 1), C_LE("M", 32767), C_GE("N", 1), C_DIV("K", 128),
    C_GE("n_expert", 2), C_LE("n_expert", 512), C_GE("top_k", 1), C_LE("top_k", 32),
    C_EQ("group", 128), C_IN("dtype", "mxfp4a8"),
};
static const RadConstraint cMoeMxRelu2Fp8[] = {
    C_GE("M", 1), C_LE("M", 32767), C_DIV("N", 32), C_DIV("K", 128),
    C_GE("n_expert", 2), C_LE("n_expert", 512), C_GE("top_k", 1), C_LE("top_k", 32),
    C_EQ("group", 128), C_IN("a_order", "token"), C_IN("dtype", "mxfp4a8"),
};
static int shape_moe_mxfp4_relu2_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (!out) return RAD_E_INVAL;
    const int64_t M = rad_param_getdim(p, n_p, "M", 0);
    const int64_t N = rad_param_getdim(p, n_p, "N", 0);
    const int64_t K = rad_param_getdim(p, n_p, "K", 0);
    const int64_t N1 = rad_param_geti(p, n_p, "N_odd", N);
    const int64_t K1 = rad_param_geti(p, n_p, "K_odd", K);
    const int64_t ne = rad_param_getdim(p, n_p, "n_expert", 0);
    const int64_t top = rad_param_getdim(p, n_p, "top_k", 0);
    const int64_t ag = rad_param_geti(p, n_p, "a_group", 128);
    const int64_t og = rad_param_geti(p, n_p, "out_group", 32);
    const int64_t parts = rad_param_geti(p, n_p, "parts", 1);
    if (M <= 0 || N <= 0 || K <= 0 || N1 <= 0 || K1 <= 0 || ne < 2 || top <= 0 ||
        (ag != 128 && ag != 32) || og != 32 || parts != 1 || (K % 128) || (K1 % 128))
        return RAD_E_UNSUPPORTED;
    const int64_t nn = N > N1 ? N : N1;
    const int64_t nk = K > K1 ? K : K1;
    if (nn % 32) return RAD_E_UNSUPPORTED;
    const char* order = rad_param_gets(p, n_p, "a_order", "");
    const int64_t ar = !std::strcmp(order, "sorted") ? M * top : M;
    auto mk = [](uint32_t dt, int64_t d0, int64_t d1 = 0, int64_t d2 = 0) {
        RadOpdDesc d{};
        d.dtype = dt;
        d.fill = RAD_FILL_NORMAL;
        d.idx_const = -1;
        if (d0 > 0) d.shape[d.rank++] = d0;
        if (d1 > 0) d.shape[d.rank++] = d1;
        if (d2 > 0) d.shape[d.rank++] = d2;
        return d;
    };
    RadOpdDesc s0 = mk((uint32_t)RAD_U8, (ne + 1) / 2, N, K / 32);
    RadOpdDesc s1 = mk((uint32_t)RAD_U8, ne / 2, N1, K1 / 32);
    s0.fill = s1.fill = RAD_FILL_INDEX;
    s0.idx_const = s1.idx_const = 127;
    RadOpdDesc st = mk((uint32_t)RAD_I32, M * top);
    st.fill = RAD_FILL_INDEX;
    st.idx_max = M * top;
    st.flags = RAD_OPD_F_IDX_UNIQUE;
    RadOpdDesc eo = mk((uint32_t)RAD_I32, ne + 1);
    eo.fill = RAD_FILL_INDEX;
    eo.idx_max = M * top + 1;
    eo.flags = RAD_OPD_F_IDX_PREFIX;
    RadOpdDesc none{};
    none.idx_const = -1;
    none.flags = RAD_OPD_F_ABSENT;
    const RadOpdDesc l[] = {
        mk((uint32_t)RAD_F8E4M3, ar, nk),
        mk((uint32_t)RAD_F32, ar, nk / ag),
        mk((uint32_t)RAD_FP4E2M1, (ne + 1) / 2, N, K),
        s0,
        st,
        eo,
        mk((uint32_t)RAD_FP4E2M1, ne / 2, N1, K1),
        s1,
        mk((uint32_t)RAD_F8E4M3, M * top, nn),
        mk((uint32_t)RAD_F32, M * top, nn / og),
        none,
    };
    if (operand < 0 || operand >= (int)(sizeof(l) / sizeof(l[0]))) return RAD_E_SHAPE;
    *out = l[operand];
    return RAD_OK;
}
/* The same op at a four-bit expert weight: same band and operands, only the stored weight plane
 * and scale grid differ, so the dtype string alone separates the rows.
 *
 * `w4a8h` is the same row and launch: the weight was rotated by a 128-wide Hadamard along K before
 * quantisation, with the residual factor folded into the scale, so the kernel does not branch on
 * it. What differs is the layout tag (so a container converted one way is not served the other)
 * and the paired activation (`had_quant_act_fp8`, not `quant_act_fp8`).
 *
 * `w4nla8h` is the rotated plane with another code table: codes index libquant's w4nl levels
 * instead of -8..7, and the launcher passes the table (r4d_args.h). The layout hook checks the
 * container's table against the kernel's.
 *
 * `w4nl64a8h` is w4nla8h with one E4M3 scale per 64 of K under the fixed kW4G64Scale (the same
 * bytes as a bf16 scale per 128); `w4nl32a8h` one per 32, twice the bytes. `group` stays 128 (the
 * staged K block and the rotation), and the kernel sums each scale group separately.
 *
 * `w5nl64a8h` is w4nl64a8h at five bits: codes index libquant's 32-level w5nl table, whose high bit
 * is the sign; the kernel expands the low four as a w4nl magnitude and sets the sign from a bit
 * plane stored after each row's nibbles.
 *
 * `w6nl64a8h` is w4nl64a8h at six bits: codes index libquant's 64-level w6nl table, whose high bit
 * is the sign; the kernel expands the low four against each half of the 32 magnitudes, selects
 * between the halves by bit 4 and sets the sign, both from bit planes stored after each row's
 * nibbles. */
static const RadConstraint cMoeGemmW4[] = {
    C_GE("M", 1), C_DIV("N", 64), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_EQ("group", 128),
    C_IN("dtype", "w4a8 w4a8h w4nla8h w4nl64a8h w4nl32a8h w5nl64a8h w6nl64a8h"),
};
/* The op against an int8 activation with an f32 scale per (row, 128 of K): int8 experts with a
 * bf16 scale per (row, 128 of K), `i8a8h` rotated 128 wide along K as its activation is; and the
 * four-bit experts' planes under the `a8i8` names of their E4M3 rows. The codebook with a bf16
 * scale per 128 (w4nla8h) and the five- and six-bit ones have no int8 row. */
static const RadConstraint cMoeGemmI8[] = {
    C_GE("M", 1), C_DIV("N", 64), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_EQ("group", 128), C_IN("dtype", "i8a8 i8a8h"),
    C_IN("a_group", "128 256"),
};
static const RadConstraint cMoeGemmI8Gated[] = {
    C_GE("M", 1), C_DIV("N", 256), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_EQ("group", 128), C_EQ("parts", 2),
    C_IN("a_order", "token"), C_IN("dtype", "i8a8h"), C_IN("a_group", "128 256"),
};
/* The op over experts stored as IQR weights (r4d_iqr.h's computed trellis under one f32 scale a
 * row), against the rotated int8 activation: `i8a8h` as the int8 experts', the layout hook
 * telling the two encodings apart. A class's rows are whole 16-row tiles a part. */
static const RadConstraint cMoeGemmIqr[] = {
    C_GE("M", 1), C_DIV("N", 16), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_EQ("group", 128), C_IN("dtype", "i8a8h"), C_IN("a_group", "128 256"),
};
static const RadConstraint cMoeGemmW4I8[] = {
    C_GE("M", 1), C_DIV("N", 64), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_EQ("group", 128),
    C_IN("dtype", "w4a8i8 w4a8i8h w4nl64a8i8h w4nl32a8i8h"), C_IN("a_group", "128 256"),
};
/* The bf16 expert GEMM: 64-wide column tiles and 64-deep K passes, one table, no group. */
static const RadConstraint cMoeGemmBf16[] = {
    C_GE("M", 1), C_DIV("N", 64), C_DIV("K", 64), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cMoeGather[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("top_k", 1), C_IN("dtype", "bf16"),
};

/* R <= 32 is stage 2's PT (R4D_TOPK_PT2): a lane holds the whole answer, so no distribution of the
 * candidates over lanes can lose one. The merge and the rerank share the limit. */
static const RadConstraint cRowTopK[] = {
    C_DIV("N", 8), C_GE("M", 1), C_GE("R", 1), C_LE("R", 32), C_IN("dtype", "bf16"),
};
/* rowtopk_f32 is exact for any N (no vector-width rule) and needs no tunable: RC = R, PT >= R. */
static const RadConstraint cRowTopKF32[] = {
    C_GE("N", 1), C_GE("M", 1), C_LE("M", 65535), C_GE("R", 1), C_LE("R", 32),
    C_IN("dtype", "f32"),
};
/* `dtype` names the source logits' type; the gathered plane is f32 pairs either way and neither
 * implementation rounds to it, so a bf16 and an f32 head merge alike. */
static const RadConstraint cRowTopKMerge[] = {
    C_GE("M", 1), C_GE("R", 1), C_LE("R", 32), C_GE("world_size", 1), C_IN("dtype", "bf16 f32"),
};
static const RadConstraint cLogitRerank[] = {
    C_GE("M", 1), C_GE("R", 1), C_LE("R", 32), C_GE("n_vocab", 1), C_GE("n_embd", 1),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cGemmNt[] = {
    C_LE("M", 16), C_DIV("K", 256), C_IN("dtype", "bf16"),
};
/* Matrix rows use the signed-int device ABI. Bounded row launches cover taller matrices without
 * requiring callers to slice their complete operations; arenas still follow configured budgets. */
static const RadConstraint cGemmNt64[] = {
    C_LE("M", 2147483647), C_DIV("K", 16), C_IN("dtype", "bf16"),
};
/* M > 64 is the prefill band, where the skinny row's per-wave fragment loads re-read the
 * activation once per N tile. N >= 128 because a 64- or 128-wide tile over a narrower N computes
 * mostly clamped rows; those shapes (the GDN a|b at 48, the shared-expert gate at 1) stay skinny. */
static const RadConstraint cGemmNtTiled[] = {
    C_GE("M", 65), C_LE("M", 2147483647), C_GE("N", 128), C_DIV("K", 64), C_IN("dtype", "bf16"),
};
static const RadConstraint cGemmNtF32M16[] = {
    C_LE("M", 16), C_DIV("K", 256), C_IN("dtype", "bf16"), C_IN("w_dtype", "bf16"),
};
static const RadConstraint cGemmNtF32M64[] = {
    C_LE("M", 2147483647), C_DIV("K", 16), C_IN("dtype", "bf16"), C_IN("w_dtype", "bf16"),
};
static const RadConstraint cGemmNtF32Tiled[] = {
    C_GE("M", 65), C_LE("M", 2147483647), C_GE("N", 128), C_DIV("K", 64),
    C_IN("dtype", "bf16"), C_IN("w_dtype", "bf16"),
};
/* The same GEMM over a bf16x12 weight (r4d_gemm_bf16x12_nt_m64.hip): the skinny bands, K in whole
 * 32-blocks. The M <= 16 row is the m64 row under its own name, so decode has a tuning entry of
 * its own. */
static const RadConstraint cGemmNtBf16x12M16[] = {
    C_LE("M", 16), C_DIV("K", 32), C_IN("dtype", "bf16x12"),
};
static const RadConstraint cGemmNtBf16x12[] = {
    C_LE("M", 65536), C_DIV("K", 32), C_IN("dtype", "bf16x12"),
};
/* Its prefill row: gemm_bf16_nt_tiled's band, over the weight unpacked into scratch. */
static const RadConstraint cGemmNtBf16x12Tiled[] = {
    C_GE("M", 65), C_LE("M", 65536), C_GE("N", 128), C_DIV("K", 64), C_IN("dtype", "bf16x12"),
};
/* The dense integer kernels take their group from a build constant and read no `group` argument.
 * A declaration at another group gets no kernel rather than a silent 128. */
static const RadConstraint cGemmNtW4[] = {
    C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", R4D_W4_GROUP), C_IN("dtype", "w4a16"),
};
/* w5a16 serves any M: the dispatcher takes rows past 64 as chunks of 64. */
static const RadConstraint cGemmNtW5[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", R4D_W4_GROUP), C_IN("dtype", "w5a16"),
};
static const RadConstraint cGemmNtW4Asym[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", R4D_W4_GROUP), C_IN("dtype", "w4a16_asym"),
};
static const RadConstraint cGemmNtW4A8I8[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", R4D_W4_GROUP), C_IN("dtype", "w4a8i8_asym"),
};
static const RadConstraint cGemmNtW5A8I8[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", R4D_W4_GROUP), C_IN("dtype", "w5a8i8"),
};
static const RadConstraint cGemmNtW2A8[] = {
    C_DIV("K", 128), C_DIV("N", 16), C_EQ("group", R4D_W2_GROUP), C_IN("dtype", "w2a8"),
};
static const RadConstraint cGemmNtW8[] = {
    C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", R4D_W8_GROUP), C_IN("dtype", "w8a16"),
};
static const RadConstraint cGemmNtW4A8[] = {
    C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", R4D_W4_GROUP), C_IN("dtype", "w4a8 w4a8_asym"),
};
static const RadConstraint cGemmNtMxfp4A8[] = {
    C_LE("M", 64), C_DIV("K", 32), C_DIV("N", 16), C_IN("dtype", "mxfp4a8"),
};
/* Block-scaled E4M3 fragment-order GEMMs, dtype fp8a8. */
static const RadConstraint cGemmNtFp8A8M16[] = {
    C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 16), C_EQ("group", R4D_I8_GROUP),
    C_IN("dtype", "fp8a8"),
};
static const RadConstraint cGemmNtFp8A8Tiled[] = {
    C_DIV("K", R4D_I8_GROUP), C_DIV("N", R4D_I8_GROUP), C_EQ("group", R4D_I8_GROUP),
    C_IN("dtype", "fp8a8"),
};
/* The int8 fragment-order GEMMs, dtype i8a8. `i8a8h` is the same launch over a weight rotated by a
 * 128-wide Hadamard, the 1/128 in its scale, as `w4a8h` is beside `w4a8`; only its layout tag and
 * its activation (had_quant_act_i8g) differ. */
static const RadConstraint cGemmNtI8A8M16[] = {
    C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 16), C_EQ("group", R4D_I8_GROUP),
    C_IN("dtype", "i8a8 i8a8h"),
};
/* The slices' own N (multiples of 16, as the K-parallel tile's) and src are checked at launch: a
 * constraint on an absent optional key does not hold. */
static const RadConstraint cGemmNtQMultiI8[] = {
    C_GE("M", 1), C_LE("M", 16), C_DIV("K", 128), C_DIV("N0", 16), C_EQ("group", R4D_I8_GROUP),
    C_IN("dtype", "i8a8 i8a8h"),
};
static const RadConstraint cGemmNtI8A8Tiled[] = {
    C_DIV("K", R4D_I8_GROUP), C_DIV("N", R4D_I8_GROUP), C_EQ("group", R4D_I8_GROUP),
    C_IN("dtype", "i8a8 i8a8h"),
};
/* The container-form tile. `w_rb` 1 is optional and unnamed by the text rows, so a query that
 * states it reaches this row and one that does not still reaches the fragment tiles (select.cpp:
 * a constraint on an absent key does not hold). */
static const RadConstraint cGemmNtI8A8Row[] = {
    C_GE("M", 1), C_DIV("K", R4D_I8_GROUP), C_DIV("N", R4D_I8_GROUP),
    C_EQ("group", R4D_I8_GROUP), C_IN("dtype", "i8a8"), C_EQ("w_rb", 1),
};
/* IQ8R: the int8 rows at one scale per 256 of K on both sides (R4D_I8_GROUP_WIDE), rotated
 * codes only. K a multiple of 256, so the narrow tile always stages 256-byte tiles and folds once a
 * tile. */
static const RadConstraint cGemmNtIq8rM16[] = {
    C_LE("M", 64), C_DIV("K", 256), C_DIV("N", 16), C_EQ("group", R4D_I8_GROUP_WIDE),
    C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmNtIq8rTiled[] = {
    C_DIV("K", 256), C_DIV("N", R4D_I8_GROUP), C_EQ("group", R4D_I8_GROUP_WIDE),
    C_IN("dtype", "i8a8h"),
};
/* The rb8 and rb32 tiles': a weight scale per whole 8- or 32-row blocks (`w_rb` a multiple). */
static const RadConstraint cGemmNtI8A8Rb8Tiled[] = {
    C_DIV("K", R4D_I8_GROUP), C_DIV("N", R4D_I8_GROUP), C_EQ("group", R4D_I8_GROUP),
    C_IN("dtype", "i8a8 i8a8h"), C_GE("w_rb", 8), C_DIV("w_rb", 8),
};
static const RadConstraint cGemmNtI8A8Rb32Tiled[] = {
    C_DIV("K", R4D_I8_GROUP), C_DIV("N", R4D_I8_GROUP), C_EQ("group", R4D_I8_GROUP),
    C_IN("dtype", "i8a8 i8a8h"), C_GE("w_rb", 32), C_DIV("w_rb", 32),
};
/* The IQR weights (r4d_gemm_iqr.hip): the int8 rows' bands over a weight kept at its codes' width.
 * K a multiple of 256, the narrow tile's K step, which both rows check so they serve one band. */
static const RadConstraint cGemmNtIqrM64[] = {
    C_LE("M", 64), C_DIV("K", 256), C_DIV("N", 16), C_EQ("group", R4D_I8_GROUP),
    C_IN("dtype", "i8a8 i8a8h"),
};
/* The gated fold over an IQR gate_up weight, to the 16-token tile's band: the gated width a whole
 * number of 128-column groups, silu only (gated_had_quant_i8g's mode the fold compiles). */
static const RadConstraint cGemmNtQGatedIqr[] = {
    C_LE("M", 16), C_DIV("K", 256), C_DIV("N", 256), C_EQ("group", R4D_I8_GROUP),
    C_IN("dtype", "i8a8h"), C_IN("act", "silu"),
};
static const RadConstraint cGemmNtQGatedI8[] = {
    C_LE("M", 64), C_DIV("K", R4D_I8_GROUP), C_DIV("N", 256), C_EQ("group", R4D_I8_GROUP),
    C_IN("dtype", "i8a8h"), C_IN("act", "silu"),
};
static const RadConstraint cGemmNtQQuantFp8I8[] = {
    C_LE("M", 64), C_DIV("K", R4D_I8_GROUP), C_DIV("N", 32), C_EQ("group", R4D_I8_GROUP),
    C_EQ("out_group", 32), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmNtQRelu2HadI8g[] = {
    C_LE("M", 64), C_DIV("K", R4D_I8_GROUP), C_DIV("N", R4D_I8_GROUP), C_EQ("group", R4D_I8_GROUP),
    C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmNtIqrTiled[] = {
    C_DIV("K", 256), C_DIV("N", R4D_I8_GROUP), C_EQ("group", R4D_I8_GROUP),
    C_IN("dtype", "i8a8 i8a8h"),
};
/* libr4d's `K DIV 4`, renamed to docs/OPS.md's `n` as in every quantiser row here. */
static const RadConstraint cQuantActFp8[] = {
    C_DIV("n", 4), C_EQ("group", R4D_I8_GROUP), C_IN("dtype", "bf16"),
};
static const RadConstraint cQuantActFp8G32[] = {
    C_DIV("n", 32), C_EQ("group", 32), C_IN("dtype", "bf16"),
};
/* had_rotate (r4d_had_rotate.hip): the block widths r4d_fwht_wave is instantiated at. */
static const RadConstraint cHadRotate[] = {
    C_IN("block", "128 256 512 1024"), C_DIV("n", 128), C_IN("dtype", "bf16"),
};
/* The rotated form needs n divisible by the group, not just by 4: a rotation block cannot
 * straddle the end of a row (a zero-padded ragged tail would mix real values and padding in one
 * butterfly, matching no rotated weight block). */
static const RadConstraint cHadQuantActFp8[] = {
    C_DIV("n", R4D_I8_GROUP), C_EQ("group", R4D_I8_GROUP), C_IN("dtype", "bf16"),
};
/* IQ8R's activation: one scale per 256 columns, each 128-wide half rotated on its own. */
static const RadConstraint cHadQuantActIq8r[] = {
    C_DIV("n", R4D_I8_GROUP_WIDE), C_EQ("group", R4D_I8_GROUP_WIDE), C_IN("dtype", "bf16"),
};

/* No bound on `seqs`: the declared value is a deployment maximum (rad-convert declares 256), and a
 * row refusing it would not resolve at convert, leaving the op's weights out of the container. The
 * real count comes from `cu_seqlens` at issue and the launcher checks it. */

/* The same two copies over f32 planes (a compressor that stages its windows at full precision);
 * the launchers take either element width. */

/* No dtype: every operand is f32 or i32. */
static const RadConstraint cQsaSelect[] = { C_GE("blocks", 1), C_GE("topk", 1), C_GE("ratio", 1) };

/* The two byte planes are read by pitch, so only positivity is fixed: any block extent and any
 * ring depth the device can address. */

/* A lane owns n/32 dims of both operands, so n is a wave multiple, at most eight of them. The
 * head bound is the register file: the query stays resident across the block loop. */
static const RadConstraint cQsaScore[] = {
    C_DIV("n", 32), C_GE("n", 32), C_LE("n", 256), C_GE("heads", 1), C_LE("heads", 8),
    C_GE("blocks", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cQsaScoreH16[] = {
    C_DIV("n", 32), C_GE("n", 32), C_LE("n", 256), C_GE("heads", 9), C_LE("heads", 16),
    C_GE("blocks", 1), C_IN("dtype", "bf16"),
};

/* Fused QSA key-side pass (work list + block key + bounded tail store): one thread per dim at
 * n = 128 or 256, ratio fixed at 4, even rotary_dim <= n. No bound on seqs for the same reason
 * as qsa_work and qsa_score. */
static const RadConstraint cQsaWorkBkeyTail[] = {
    C_DIV("n", 128), C_GE("n", 128), C_LE("n", 256), C_EQ("ratio", 4), C_GE("ring", 4),
    C_GE("work", 1), C_DIV("rotary_dim", 2), C_GE("rotary_dim", 0), C_LE("rotary_dim", 256),
    C_IN("dtype", "bf16"),
};

/* The head dim is bounded by the LDS row the block reduction needs, and the rotary width by the
 * neox pairing (`rot/2` apart, so even and inside the head). The bounds are the kernel's. */

/* The dtype is the input's, already quantised: `fp8a8`, not `bf16` as elsewhere in this family.
 * `n` a multiple of 4 is the staging slot (one dword of four codes); the 64-wide C tile masks a
 * ragged tile. */
static const RadConstraint cGramAccum[] = {
    C_DIV("n", 4), C_EQ("group", R4D_I8_GROUP), C_IN("dtype", "fp8a8 i8a8"),
};
/* The bf16 form has no scale grid, so `group` constrains nothing; the staging slot is four
 * elements of a row. */
static const RadConstraint cGramAccumBf16[] = {
    C_DIV("n", 4), C_IN("dtype", "bf16"),
};
/* The fused fp8 forms carry the quantiser's own constraints; the int8 fusions below also need the
 * rotation's divisor. */

/* `n DIV 8`, not 4: `x` is also the all-reduce's message, pushed as 16-byte words. world_size 2:
 * the handshake is one peer flag per block (as cArLnHadQuantI8). */
static const RadConstraint cArRmsNormQuantFp8[] = {
    C_DIV("n", 8), C_EQ("group", R4D_I8_GROUP), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2),
    C_P2P,
};
/* ar_rmsnorm: the same, with no group. */
static const RadConstraint cArRmsNorm[] = {
    C_DIV("n", 8), C_IN("dtype", "bf16"), C_EQ("world_size", 2),
    C_P2P,
};
/* The rotated int8 twins: `n DIV 128`, since a rotation block cannot straddle the end of a row
 * (which also gives the all-reduce's 16B words). */
static const RadConstraint cArRmsNormHadQuantI8g[] = {
    C_DIV("n", R4D_I8_GROUP), C_EQ("group", R4D_I8_GROUP), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2),
    C_P2P,
};
/* IQ8R's group: one scale per 256 columns, the row whole 256s. */
static const RadConstraint cArRmsNormHadQuantIq8r[] = {
    C_DIV("n", R4D_I8_GROUP_WIDE), C_EQ("group", R4D_I8_GROUP_WIDE), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2),
    C_P2P,
};
static const RadConstraint cArGatherRmsNormHadQuantI8g[] = {
    C_GE("M", 1), C_DIV("n", R4D_I8_GROUP), C_EQ("group", R4D_I8_GROUP),
    C_GE("top_k", 1), C_LE("top_k", 64), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2),
    C_P2P,
};
static const RadConstraint cArGatherRmsNormHadQuantIq8r[] = {
    C_GE("M", 1), C_DIV("n", R4D_I8_GROUP_WIDE), C_EQ("group", R4D_I8_GROUP_WIDE),
    C_GE("top_k", 1), C_LE("top_k", 64), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2),
    C_P2P,
};
/* hc_write's own bounds plus the all-reduce's: `n DIV 8` because `y` is pushed as 16B words, and
 * world_size 2 because the handshake is one peer flag per block. */
/* The same at four ranks, exact one-shot wide transport (LDS-staged row, n <= 28672). */
static const RadConstraint cArRmsNormHadQuantIq8r4[] = {
    C_DIV("n", R4D_I8_GROUP_WIDE), C_EQ("group", R4D_I8_GROUP_WIDE), C_LE("n", 28672),
    C_IN("dtype", "bf16"), C_EQ("world_size", 4), C_EQ("wire", 0),
    C_P2P,
};
static const RadConstraint cArRmsNormPostHadQuantIq8r2[] = {
    C_DIV("n", R4D_I8_GROUP_WIDE), C_EQ("group", R4D_I8_GROUP_WIDE), C_LE("n", 28672),
    C_IN("dtype", "bf16"), C_EQ("world_size", 2), C_EQ("wire", 0),
    C_P2P,
};
static const RadConstraint cArRmsNormPostHadQuantIq8r4[] = {
    C_DIV("n", R4D_I8_GROUP_WIDE), C_EQ("group", R4D_I8_GROUP_WIDE), C_LE("n", 28672),
    C_IN("dtype", "bf16"), C_EQ("world_size", 4), C_EQ("wire", 0),
    C_P2P,
};
static const RadConstraint cArHcWrite[] = {
    C_GE("M", 1), C_DIV("n", 8), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2),
    C_P2P,
};
static const RadConstraint cArWresWrite[] = {
    C_GE("M", 1), C_DIV("n", 8), C_GE("streams", 1), C_LE("streams", 8), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2),
    C_P2P,
};
static const RadConstraint cArWresWrite4[] = {
    C_GE("M", 1), C_DIV("n", 64), C_GE("streams", 1), C_LE("streams", 8), C_IN("dtype", "bf16"),
    C_EQ("world_size", 4),
    C_P2P,
};
static const RadConstraint cArWresWriteReadHadQuantI8g[] = {
    C_GE("M", 1), C_DIV("n", R4D_I8_GROUP), C_LE("n", 24576),
    C_GE("streams", 1), C_LE("streams", 8),
    C_EQ("group", R4D_I8_GROUP), C_IN("dtype", "bf16"), C_EQ("world_size", 2),
    C_P2P,
};
static const RadConstraint cArWresWriteReadHadQuantIq8r[] = {
    C_GE("M", 1), C_DIV("n", R4D_I8_GROUP_WIDE), C_LE("n", 24576),
    C_GE("streams", 1), C_LE("streams", 8),
    C_EQ("group", R4D_I8_GROUP_WIDE), C_IN("dtype", "bf16"), C_EQ("world_size", 2),
    C_P2P,
};
/* The same at four ranks, with the wide family's handshake (r4d_ar_wide.h). Exact wire only: the
 * four-rank lossy wire is the ti8 two-shot, which has no fused form, so `wire` 6 misses selection
 * and the caller keeps the unfused pair. Callers must state `wire` 0, since a constraint on an
 * absent key does not hold; init and the entry refuse other wires. */
static const RadConstraint cArHcWrite4[] = {
    C_GE("M", 1), C_DIV("n", 8), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
    C_EQ("world_size", 4), C_EQ("wire", 0),
    C_P2P,
};
static const RadConstraint cArHcWrite6[] = {
    C_GE("M", 1), C_DIV("n", 8), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
    C_EQ("world_size", 6), C_EQ("wire", 0),
    C_P2P,
};
static const RadConstraint cArGatherHcWrite6[] = {
    C_GE("M", 1), C_DIV("n", 8), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
    C_EQ("world_size", 6), C_EQ("wire", 0), C_GE("top_k", 1), C_LE("top_k", 64),
    C_P2P,
};
/* ar_hc_write's bounds and the gather's: top_k up to the 64 slots a row's table holds in LDS. */
static const RadConstraint cArGatherHcWrite[] = {
    C_GE("M", 1), C_DIV("n", 8), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_GE("top_k", 1), C_LE("top_k", 64),
    C_P2P,
};
/* The same at four ranks, exact wire only (see cArHcWrite4). */
static const RadConstraint cArGatherHcWrite4[] = {
    C_GE("M", 1), C_DIV("n", 8), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
    C_EQ("world_size", 4), C_EQ("wire", 0), C_GE("top_k", 1), C_LE("top_k", 64),
    C_P2P,
};
/* n divisible by the group, as in cHadQuantActFp8. */
/* The rotated form: whole 128-column groups (a rotation block cannot straddle a row's end). */
/* IQ8R's group: the rotated int8 producers at one scale per 256 columns, the row whole 256s. */
/* `act` none is the plain product (`mul`), for a producer that is not a gate activation. */
/* libr4d's cSampleChain. The kernel has no geometry constraint (the radix passes run over a
 * float's 256 byte buckets), but a row with no predicate would match a query that named nothing. */
static const RadConstraint cSampleChain[] = {
    C_GE("n_vocab", 1),
};

/* `n DIV 16`: a k step of the fragment order is sixteen bytes of one row. The row is staged in LDS
 * as bf16 for the cross-thread fragment store; `n <= 30720` is the shims' 60 KiB bound, stated
 * here so a wider row is refused at selection and the caller can keep the unfused chain. */
static const RadConstraint cPrefetch[] = {
    C_GE("bytes", 1),
};
/* head_dim 256 or 512: a workgroup is one head, a thread one channel. */
static const RadConstraint cQkvNormRope[] = {
    C_GE("head_dim", 256), C_LE("head_dim", 512), C_DIV("head_dim", 256), C_IN("dtype", "bf16"),
};
/* Gemma 3's prologue (arch/gemma3): head_dim 128, usually with v_norm 0. */
static const RadConstraint cQkvNormRopeH128[] = {
    C_EQ("head_dim", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cQkvNormRopeKvI8[] = {
    C_GE("head_dim", 128), C_LE("head_dim", 512), C_DIV("head_dim", 128), C_IN("dtype", "bf16"),
    C_GE("block_size", 1), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cQkvNormRopeKvBf16[] = {
    C_GE("head_dim", 256), C_LE("head_dim", 512), C_DIV("head_dim", 256), C_IN("dtype", "bf16"),
    C_GE("block_size", 1), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cQkvNormRopeKvH128Bf16[] = {
    C_EQ("head_dim", 128), C_IN("dtype", "bf16"),
    C_GE("block_size", 1), C_IN("kv_dtype", "bf16"),
};
/* x is the message, pushed as 16B words, and the row is staged in LDS for the fragment store. */
static const RadConstraint cArRmsNormQuantI8[] = {
    C_DIV("n", 16), C_LE("n", 30720), C_IN("dtype", "bf16"), C_EQ("world_size", 2), C_P2P,
};
static const RadConstraint cArRmsNormQuantI8g[] = {
    C_DIV("n", 128), C_LE("n", 30720), C_IN("dtype", "bf16"), C_EQ("world_size", 2), C_P2P,
};
/* The same at four ranks, on the wide family's transport. */
static const RadConstraint cArRmsNormQuantI84[] = {
    C_DIV("n", 16), C_LE("n", 30720), C_IN("dtype", "bf16"), C_EQ("world_size", 4), C_P2P,
};
static const RadConstraint cArMhcPcn4[] = {
    C_GE("M", 1),  C_LE("M", 32), C_DIV("n", 16), C_GE("n", 16), C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"), C_EQ("world_size", 4), C_P2P,
};
/* Three ranks: the exact wire only. */
static const RadConstraint cArMhcPcn3[] = {
    C_GE("M", 1),  C_LE("M", 32), C_DIV("n", 16), C_GE("n", 16), C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"), C_EQ("world_size", 3), C_P2P,
    C_EQ("wire", 0),
};
static const RadConstraint cArMhcPcn6[] = {
    C_GE("M", 1),  C_LE("M", 32), C_DIV("n", 16), C_GE("n", 16), C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"), C_EQ("world_size", 6), C_P2P,
    C_EQ("wire", 0),
};
static const RadConstraint cArMhcPcn4Ti8[] = {
    C_GE("M", 1),  C_LE("M", 32), C_DIV("n", 16), C_GE("n", 16), C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"), C_EQ("world_size", 4), C_P2P,
    C_EQ("wire", 6), C_DIV("n", 32), C_GE("n", 128),
};
static const RadConstraint cArMhcPost3Exact[] = {
    C_GE("M", 1),  C_LE("M", 32), C_DIV("n", 16), C_GE("n", 16), C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"), C_EQ("world_size", 3), C_P2P,
    C_EQ("wire", 0),
};
static const RadConstraint cArMhcPost4Exact[] = {
    C_GE("M", 1),  C_LE("M", 32), C_DIV("n", 16), C_GE("n", 16), C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"), C_EQ("world_size", 4), C_P2P,
    C_EQ("wire", 0),
};
/* world_size 2: the handshake is one peer flag per block. `n <= 16256` is the widest row whose
 * fp32 staging fits LDS beside the reduction planes at the widest workgroup
 * (r4d_ar_ln_blocks_min), rounded down to a multiple of 128. The compressed wire also stages every
 * row a block owns, bounding M by the flag capacity times the rows that fit; the shim checks that
 * product. */
static const RadConstraint cArLnHadQuantI8[] = {
    C_DIV("n", 16), C_DIV("n", 128), C_LE("n", 16256), C_LE("group", 512), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2),
    C_P2P,
};
static const RadConstraint cQkNormRopeGate[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 32),
};
static const RadConstraint cQkNormRopeGateKvStreamedI8[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 32),
    C_GE("block_size", 1), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cQkNormRopeGateKvStreamedBf16[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 32),
    C_GE("block_size", 1), C_IN("kv_dtype", "bf16"),
};
/* The rotated int4 and int6 caches: a head is one wave's, so head_dim 64, 128 or 256. */
static const RadConstraint cQkNormRopeGateKvI4r[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 64),
    C_GE("block_size", 1), C_IN("kv_dtype", "i4r"),
};
static const RadConstraint cQkNormRopeGateKvI6r[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 64),
    C_GE("block_size", 1), C_IN("kv_dtype", "i6r"),
};
static const RadConstraint cRopeTable[] = {
    C_GE("M", 1), C_GE("rot", 2), C_DIV("rot", 2), C_IN("dtype", "f32 bf16"),
};

/* ---- the int4 / int8 / rotated-quant family, retained ------------------------------------------
 *
 * No architecture in this tree resolves a dense w4a8, w8a8, w4a16 or `*_had_quant_i8` row, and
 * `rad-quantize`'s w4_g128 output has no engine consumer. The rows stay because carrying a kernel
 * family is cheaper than rewriting it; `rad-kbench --bench` covers them and r4d_selftest checks
 * the fusion claims.
 */

/* ---- rows whose band is read off the entry point ---------------------------------------------
 * These constraints come from the entry point's own rejection tests and header rather than a
 * kernel-side row, a weaker source, so each is marked.
 */

/* r4d_gemm_w8a8_nt_m64: the 4-bit kernel's fragment order at twice the radix, one f16 scale per
 * (row, group of 128) in an f16-only plane. Rejection tests mirror the w4a8 kernel's (N % 16,
 * K % (SK*group)). Its MAX_M of 32768 is not structural; as a skinny kernel with a tiled sibling
 * above 64, it takes the w4a8 row's band. */
static const RadConstraint cGemmNtW8A8[] = {
    C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", R4D_W8_GROUP), C_IN("dtype", "w8a8"),
};
/* r4d_gemm_w4a8_tiled / _asym_tiled. Entry point: N % 256, K % group, M >= 1. */
static const RadConstraint cGemmW4A8Tiled[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 256),
    C_EQ("group", R4D_W4_GROUP), C_IN("dtype", "w4a8 w4a8_asym"),
};
/* r4d_gemm_mxfp4a8_decode. Entry point: M <= 128, N % 16, K % 64, and N up to its counter block's
 * 36864. Above the skinny row by priority, so it takes the decode band; the skinny row keeps the
 * wider N up to M = 64 (from M = 9: the gemv row below takes M <= 8 at any N, and gemv_wide
 * M <= 64 where K % 128 == 0), the tiled row everything else. */
static const RadConstraint cGemmMxfp4A8Decode[] = {
    C_LE("M", 128), C_LE("N", 36864), C_DIV("K", 64), C_DIV("N", 16), C_IN("dtype", "mxfp4a8"),
};
/* r4d_gemm_mxfp4a8_gemv. Entry point: M <= 8, N % 16, K % 64, no N bound (no counters). Above the
 * decode row by priority, so one stream's decode (M = 1 + the draft depth) takes it, at any N; the
 * decode row keeps M = 9..128. */
static const RadConstraint cGemmMxfp4A8Gemv[] = {
    C_LE("M", 8), C_DIV("K", 64), C_DIV("N", 16), C_IN("dtype", "mxfp4a8"),
};
/* gemm_mxfp4a8_gemv_wide: the same entry at 9..64 rows, where only the WMMA form serves (K % 128).
 * The form's sum order for a row is its 16-row tile's chain alone, so a row's bits are the same in
 * both rows at every M. Several streams with speculation (4 x 1 + 7 drafts = 32) land here, except
 * in the decode kernel's short-K corner below, which sums 33..64 rows in the decode kernel's order (a
 * row's bits there change at M = 33). */
static const RadConstraint cGemmMxfp4A8GemvWide[] = {
    C_GE("M", 9), C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 16), C_IN("dtype", "mxfp4a8"),
};
/* gemm_mxfp4a8_decode_shortk: the decode entry at 33..64 rows of a wide, short weight, above
 * gemv_wide by priority. There gemv_wide's blocks hold three or four row tiles over a short K each,
 * so the cross-wave reduction of a block weighs more than its WMMAs, and the decode kernel's split
 * wins on gfx1201 (19456 x 2560 at 64 rows: 93.3 us against gemv_wide's 131.8). Narrower N and K
 * past 2560 stay with gemv_wide. */
static const RadConstraint cGemmMxfp4A8DecodeShortK[] = {
    C_GE("M", 33), C_LE("M", 64), C_GE("N", 8192), C_LE("N", 36864), C_LE("K", 2560), C_DIV("K", 64),
    C_DIV("N", 16), C_IN("dtype", "mxfp4a8"),
};
/* r4d_gemm_mxfp4a8_tiled. Entry point: N % 16 (the fragment-order weight), K % 64 (its narrowest
 * K slab), M >= 1. The decode and skinny rows outrank it in their bands by priority, so the band
 * starts at 1 rather than at a hand-picked crossover. */
static const RadConstraint cGemmMxfp4A8Tiled[] = {
    C_GE("M", 1), C_DIV("K", 64), C_DIV("N", 16), C_IN("dtype", "mxfp4a8"),
};
/* r4d_gemm_w8a8_tiled: the same kernel at radix 8. Its asym arm is not declared in r4d.h, so
 * `w8a8_asym` is absent from the dtype set. */
static const RadConstraint cGemmW8A8Tiled[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 256),
    C_EQ("group", R4D_W8_GROUP), C_IN("dtype", "w8a8"),
};
/* r4d_gemm_w4a8_prefill. Entry point: N % BN and K % group, BN being the variant's block width
 * (256 except for the two 1024-thread arms). N % 256 is the default's condition; the shim refuses
 * a variant whose BN does not divide N (the per-call half of spec §2.1). */
static const RadConstraint cGemmW4A8Prefill[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 256),
    C_EQ("group", R4D_W4_GROUP), C_IN("dtype", "w4a8"),
};
/* Fused DFlash2 prepare conv + 128-wide FWHT + int8 activation quantisation (group 128 or 256)
 * and finish conv + in-place residual add + RMSNorm (r4d_dflash_conv_fused.hip). */
static const RadConstraint cDflashConvHadQuantI8g[] = {
    C_GE("T", 1), C_LE("T", 65535),
    C_DIV("hidden_size", 128), C_GE("hidden_size", 128),
    C_GE("taps", 2), C_LE("taps", 4),
    C_DIV("group_size", 4), C_GE("group_size", 4), C_LE("group_size", 128),
    C_DIV("group", 128), C_GE("group", 128), C_LE("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cDflashConvAddRmsNorm[] = {
    C_GE("T", 1), C_LE("T", 65535),
    C_DIV("hidden_size", 32), C_GE("hidden_size", 32),
    C_GE("taps", 2), C_LE("taps", 4),
    C_GE("group_size", 1), C_LE("group_size", 256),
    C_IN("dtype", "bf16"),
};

/* =================================================================================== tunables
 *
 * spec §15: constraint matching finds a kernel that is correct for a geometry; the tile
 * configuration depends on the shape and the machine. Below is the space each kernel can be
 * instantiated over, one axis at a time, plus cross-axis legality tests a product of independent
 * lists cannot express. Each axis carries the value an untuned install runs.
 *
 * Axes rather than named points: a hand-written point list has holes (thirty names over five axes
 * reach thirty of nine hundred points), and declaring the space lets the core tune a library it
 * was not compiled against.
 */

/* ------------------------------------------------------------------- the skinny GEMM's axes
 *
 * (WV, SK, MB, NPW, NT). Zero means "decide at issue" on the two axes with a law: SK is then the
 * shape's own ladder and MB covers every row tile in one block. The laws live in r4d_gemm_args.h
 * because they read M and the N tile count, known only at issue. A tuned value replaces the law.
 * A point such as "wv1_sk8_mb3_npw4" is wv=1 sk=8 mb=3 npw=4 nt=0; the space has nine hundred. */
static const int64_t kGemmWv[]  = { 1, 2, 4 };
static const int64_t kGemmSk[]  = { 0, 1, 2, 4, 5, 8, 10, 16, 20, 32 };
static const int64_t kGemmMb[]  = { 0, 1, 2, 3, 4 };
static const int64_t kGemmNpw[] = { 1, 2, 4 };
static const int64_t kGemmNt[]  = { 0, 1 };

/* The tile (BM, BN) is one axis because each value is one compiled arm. 0 is the shape's own
 * choice; see r4d_rad_gemm_bf16_tiled. */
static const int64_t kGemmBf16Tile[] = { 0, 1, 2 };
static const RadTunable tGemmBf16Tiled[] = {
  { "tile", kGemmBf16Tile, NELEM(kGemmBf16Tile), 0,
    "block tile: 1 = 128x128, 2 = 64x64. 0 = by the grid it gives" },
};
static const RadTunable tGemmSkinny[] = {
  { "wv",  kGemmWv,  NELEM(kGemmWv),  1, "waves per block; wv*sk*32 must stay inside the block bound" },
  { "sk",  kGemmSk,  NELEM(kGemmSk),  0, "split-K segment count, reduced in LDS. 0 = the shape's own ladder" },
  { "mb",  kGemmMb,  NELEM(kGemmMb),  0, "16-row tiles one block covers; grid.y is ceil(ceil(M/16)/mb). 0 = all of them" },
  { "npw", kGemmNpw, NELEM(kGemmNpw), 1, "N tiles per wave; widens the block to hide a dequantise, at MT*npw accumulators" },
  { "nt",  kGemmNt,  NELEM(kGemmNt),  1, "non-temporal weight loads" },
};

/* The bf16x12 rows: the skinny kernel's wv, sk and mb, and `form`, how an iteration loads its
 * activation (r4d_gemm_bf16x12_nt_m64.hip). PRE holds an iteration's activation fragments beside
 * its weight loads, MT * 32 VGPRs, so it exists at two row tiles or fewer. No npw or nt: the kernel
 * reads neither. Only sk changes the bytes. */
static const int64_t kGemmX12Form[] = { 0, 1, 2 };
static const RadTunable tGemmBf16x12[] = {
  { "wv",   kGemmWv, NELEM(kGemmWv), 1, "waves per block; wv*sk*32 must stay inside the block bound" },
  { "sk",   kGemmSk, NELEM(kGemmSk), 0, "split-K segment count, reduced in LDS. 0 = the shape's own ladder" },
  { "mb",   kGemmMb, NELEM(kGemmMb), 0, "16-row tiles one block covers; grid.y is ceil(ceil(M/16)/mb). 0 = all of them" },
  { "form", kGemmX12Form, NELEM(kGemmX12Form), 0,
    "1 = the activation loaded per block; 2 = an iteration's with its weight (PRE), mb <= 2 only. "
    "0 = PRE where a block covers two row tiles or fewer" },
};

/* Geometry-only legality, so the tuner skips ~40% of the space without launching. wv*sk*32 is the
 * block's thread count, at most 1024 in hardware; the tighter per-MB/NPW bound depends on the row
 * and lives in r4d_gemm_args.h's block_bound(). K must divide into SK slices of the kernel's unit:
 * 16 for bf16, 32 for bf16x12 (whole blocks), 128 where a quantised weight carries a scale per
 * 128 K. cfg_for() refuses the same combinations at issue. */
static int r4d_tune_valid_gemm(const RadParam* p, int n_p, const RadParam* c, int n_c) {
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
    const long long unit = !dt ? 128 : !std::strcmp(dt, "bf16") ? 16
                         : !std::strcmp(dt, "bf16x12") ? 32 : 128;
    return (K % (sk * unit)) == 0;
}

/* The bf16x12 rows': the skinny rule, and PRE at two row tiles or fewer. mb 0 is the law's, which
 * is one tile in the decode band; where it resolves above two the launch refuses PRE. */
static int r4d_tune_valid_gemm_bf16x12(const RadParam* p, int n_p, const RadParam* c, int n_c) {
    long long form = 0, mb = 0;
    for (int i = 0; i < n_c; ++i) {
        if (c[i].kind != RAD_P_INT) continue;
        if      (!std::strcmp(c[i].key, "form")) form = c[i].ival;
        else if (!std::strcmp(c[i].key, "mb"))   mb = c[i].ival;
    }
    if (form == 2 && mb > 2) return 0;
    return r4d_tune_valid_gemm(p, n_p, c, n_c);
}

/* --------------------------------------------------------------- the tiled GEMM's tile ladder
 *
 * One axis, not a cross product: the tiled kernel switches over compiled template instantiations,
 * and only some (BM, BN) pairs have an arm. The values are arm ids, which r4d_cfg_tiled() maps to
 * (BM, BN). Only arms that compute a correct result are listed. */
static const int64_t kTileArms[] = { 0, 6, 10, 12, 57, 59, 114, 124, 125, 126, 128, 129, 138, 139, 146 };
static const RadTunable tGemmTiled[] = {
  { "tile", kTileArms, NELEM(kTileArms), 0,
    "compiled tile arm; 0 is BM 128 x BN 256, libr4d's own default" },
};

/* The prefill kernel's arms, likewise. */
static const int64_t kPrefillArms[] = { 0, 2, 3, 5, 6, 8, 9, 10, 13, 14, 27, 28, 29, 30 };
static const RadTunable tGemmPrefill[] = {
  { "tile", kPrefillArms, NELEM(kPrefillArms), 0,
    "compiled tile arm; 0 is BM 128 x BN 256, libr4d's own default" },
};

/* The int4 / int5 x int8 tiled GEMM's one axis (r4d_gemm_wpa8i8_tiled.hip): its tile arm. Arm 0 is
 * the 256x64 prefill tile as it always ran. */
static const int64_t kWpaArm[] = { 0, 1, 2, 3, 4, 5, 6, 7, 8 };
static const RadTunable tGemmWpa8i8[] = {
  { "arm", kWpaArm, NELEM(kWpaArm), 0,
    "tile arm (r4d_gemm_wpa8i8_tiled.hip WPT_ARMS): 0 = 256x64 prefill, 1 = 128x128, 2 = 128x64, "
    "3 = 128x32, 4 = 64x128, 5 = 64x64, 6 = 64x32, 7 = 32x128, 8 = 32x32" },
};

/* The MXFP4 tiled GEMM's one axis: compiled arms of one template. 0 is the M crossover (TN=4 from
 * M >= 2048), which needs M. */
static const int64_t kMxTn[] = { 0, 2, 4 };
static const RadTunable tGemmMxfp4Tiled[] = {
  { "tn", kMxTn, NELEM(kMxTn), 0,
    "16-column fragments per wave: 2 = 256x64 block, 4 = 256x128. 0 = TN 4 from M >= 2048" },
};

/* The MXFP4 decode GEMM's axes. 0 on each is the kernel's own rule (r4d_gemm_mxfp4a8_decode.hip);
 * `nt` 1 streams the weight past the caches, 2 loads it plainly. */
static const int64_t kMxDecKs[] = { 0, 1, 2, 4, 8, 16 };
static const int64_t kMxDecBk[] = { 0, 64, 128 };
static const int64_t kMxDecNt[] = { 0, 1, 2 };
static const RadTunable tGemmMxfp4Decode[] = {
  { "ks", kMxDecKs, NELEM(kMxDecKs), 0, "split-K workgroups a column block. 0 = the fill rule" },
  { "bk", kMxDecBk, NELEM(kMxDecBk), 0, "K slab in bytes. 0 = 128, or 64 for a wide unsplit DTM 4" },
  { "nt", kMxDecNt, NELEM(kMxDecNt), 0, "weight loads: 1 non-temporal, 2 plain. 0 = by weight size" },
};

/* ------------------------------------------------------------------------ split-KV attention
 * 0 is libr4d's split law (table in r4d_attn_paged_h256_gqa6.hip), which reads num_seqs and
 * max_ctx at issue. The fixed counts are for a tuner with a concrete batch. RadScratchFn receives
 * the same choice, so the arena is sized for what this picks. */
static const int64_t kSplits[] = { 0, 8, 16, 32, 64 };
static const RadTunable tAttnSplit[] = {
  { "splits", kSplits, NELEM(kSplits), 0, "split-KV segments per sequence. 0 = libr4d's split law" },
};

/* ------------------------------------------------------------------- all-reduce launch geometry
 *
 * Four independent axes of the handshake: nblocks, nthreads, drain and acq. (`pub` is 1 in every
 * arm, a constant in r4d_cfg_ar.) nblocks 0 scales with the message and clamps; drain 3 is
 * s_wait_storecnt, the correct wait for the fine-grained uncached IPC scratch.
 *
 * rad-tune cannot reach these rows: the two-rank kernels need a real peer over IPC and rad-tune
 * runs one process. A serving engine at --tp 2 can compare points via RADIANCE_TUNE, e.g.
 * `RADIANCE_TUNE=all_reduce:drain=1`. The defaults are the fastest point at both decode and
 * prefill message sizes.
 *
 * On the fp8 fused row only drain and acq apply: it forces `nthreads` to the norm's width for
 * bit-exactness, and pinning `nblocks` would undo r4d_ar_entry.hip's cap. No axis changes the
 * result. */
static const int64_t kArNblocks[]  = { 0, 2, 4, 8, 16, 24 };
static const int64_t kArNthreads[] = { 256, 512, 1024 };
static const int64_t kArDrain[]    = { 1, 3 };
static const int64_t kArAcq[]      = { 0, 1 };
/* `ts_min`: from this many elements the four-rank exact one-shot hands the message to the exact
 * two-shot on the same instance (the same per-element fold, so the same bytes): a rank then sends
 * 1.5x the message instead of 3x, for a second handshake. 32768 is about six rows of 5376, so an
 * 8-row DFlash2 verify's all-reduces take the two-shot too (on 4x R9700 the 31B decoded 2-3% faster
 * than at 65536, which kept them one-shot), as a 16-row verify's do. 0 keeps the one-shot to its
 * band's top. Read only by that adapter; declared by every all-reduce table so one
 * RADIANCE_TUNE=all_reduce:ts_min=N pin is legal for every row the op resolves to. */
static const int64_t kArTsMin[]    = { 0, 16384, 32768, 65536, 131072, 262144 };
static const RadTunable tAr[] = {
  { "nblocks",  kArNblocks,  NELEM(kArNblocks),  0, "blocks in the grid. 0 = scale with the message and clamp" },
  { "nthreads", kArNthreads, NELEM(kArNthreads), 1024, "threads per block; the fused fp8 row overrides this for bit-exactness" },
  { "drain",    kArDrain,    NELEM(kArDrain),    3, "store-drain wait before the flag: 3 = s_wait_storecnt, 1 = vmcnt" },
  { "acq",      kArAcq,      NELEM(kArAcq),      0, "acquire fence after the flag read" },
  { "ts_min",   kArTsMin,    NELEM(kArTsMin),    32768, "elements from which the four-rank one-shot takes the exact two-shot; 0 = never" },
};
/* The four-rank fused junction (ar_rmsnorm_quant_i8_4rank): tAr's axes with its own block counts,
 * and `tail`. A one-shot junction is bound by its handshakes, not its bytes (on 4x R9700 over PCIe
 * P2P about 22 us at one row of 5376 and 57 us at sixteen). Every block takes one handshake, a
 * system-scope release by its first thread and a system-scope acquire by every wave; without
 * either, the readers see stale scratch on those cards, so no point drops one. What can move is
 * the handshake count: fewer blocks (2 or 4, each owning several rows) take fewer. Only the
 * defaults have run on cards. No axis changes the result. */
static const int64_t kArQ84Tail[]  = { 1, 0 };
static const int64_t kArQ84Nblocks[] = { 0, 2, 4, 8, 16, 24 };
static const RadTunable tArQ84[] = {
  { "nblocks",  kArQ84Nblocks, NELEM(kArQ84Nblocks), 0, "blocks in the grid. 0 = one a row, clamped" },
  { "nthreads", kArNthreads, NELEM(kArNthreads), 1024, "unused: the norm's width sets the block for bit-exactness" },
  { "drain",    kArDrain,    NELEM(kArDrain),    3, "store-drain wait before the flag: 3 = s_wait_storecnt, 1 = vmcnt" },
  { "acq",      kArAcq,      NELEM(kArAcq),      0, "acquire after the flag read: 0 system invalidate a wave, 1 full fence" },
  { "tail",     kArQ84Tail,  NELEM(kArQ84Tail),  1, "from 5 to 32 rows: the standalone two-shot with the junction as its tail, a block a row (no handshake or launch of its own); 0 = the one-shot" },
};
/* The four-rank two-shots beside compute: four blocks of 1024. A pipelined Flash-Next prefill at
 * TP4 (qwen4exp_fp8) runs each all-reduce of a 2048-row piece beside the other piece's MoE passes,
 * where the size-chosen 24 blocks hold a third of the card while they wait on the link. With every
 * all-reduce pinned, 4 blocks beat 8 by about 1.6 % at 18K-64K tokens, and 8 beat 16 and 24. */
static const int64_t kArNblocksLane4[] = { 0, 4, 8, 16, 24 };
static const RadTunable tArTs4Lane[] = {
  { "nblocks",  kArNblocksLane4, NELEM(kArNblocksLane4), 4, "blocks in the grid. 0 = scale with the message and clamp" },
  { "nthreads", kArNthreads, NELEM(kArNthreads), 1024, "threads per block" },
  { "drain",    kArDrain,    NELEM(kArDrain),    3, "store-drain wait before the flag: 3 = s_wait_storecnt, 1 = vmcnt" },
  { "acq",      kArAcq,      NELEM(kArAcq),      0, "acquire fence after the flag read" },
  { "ts_min",   kArTsMin,    NELEM(kArTsMin),    32768, "unused here (tAr says why it is declared)" },
};
/* The same axes with narrow defaults, for a collective issued beside compute (`overlap` 1). The
 * wide launch (up to 24 blocks of 1024 threads spinning on peer flags) suits an all-reduce that has
 * the card to itself; beside a GEMM it slows the GEMM by 1.45-2.1x. Eight blocks of 256 threads
 * still keep the link busy and were fastest on Qwen-Image's two-rank pass (ahead of 8 x 512 and
 * 24 x 256). */
static const RadTunable tArLane[] = {
  { "nblocks",  kArNblocks,  NELEM(kArNblocks),  8, "blocks in the grid. 0 = scale with the message and clamp" },
  { "nthreads", kArNthreads, NELEM(kArNthreads), 256, "threads per block" },
  { "drain",    kArDrain,    NELEM(kArDrain),    3, "store-drain wait before the flag: 3 = s_wait_storecnt, 1 = vmcnt" },
  { "acq",      kArAcq,      NELEM(kArAcq),      0, "acquire fence after the flag read" },
  { "ts_min",   kArTsMin,    NELEM(kArTsMin),    32768, "unused here (tAr says why it is declared)" },
};

/* --------------------------------------------------------------------------------- row top-k
 * NCH is a request (libr4d rounds the chunk width up to a multiple of eight columns), so the
 * scratch hook asks r4d_rowtopk_bf16_chunks(). PT1 is the stage-1 partial depth in waves; the
 * entry point compiles 2, 4, 8 and 16. `rc`, the candidates a chunk keeps, is bounded by pt1*32
 * and derived. */
static const int64_t kTopkNch[] = { 0, 1024, 2048, 4096 };
static const int64_t kTopkPt1[] = { 2, 4, 8, 16 };
static const RadTunable tTopk[] = {
  { "nch", kTopkNch, NELEM(kTopkNch), 0, "requested chunk width in columns. 0 = derive from R and N at issue" },
  { "pt1", kTopkPt1, NELEM(kTopkPt1), 8, "stage-1 partial depth in waves" },
};

/* ------------------------------------------------------------------------------- fp8 matvec
 * Rows per wave. 0 is libr4d's own rule. 8 is offered though the rule never returns it: `rows_dot`
 * is templated and 8 divides 128, and the rule's ceiling of 4 was not derived from the served
 * models' shapes. */
static const int64_t kMvRb[] = { 0, 1, 2, 4, 8 };
static const RadTunable tMv[] = {
  { "rb", kMvRb, NELEM(kMvRb), 0, "rows of the weight one wave owns. 0 = libr4d's own rule" },
};

/* ==================================================================================== the rows */

/* ------------------------------------------- the small model ops and the sampler chain -------
 *
 * A constraint is a necessary condition on the geometry (spec §2.1), and these ops have almost
 * none. The kernels require the activation width (they read through a uint16_t), so `dtype` is
 * the row; the shims also check operand dtypes per call.
 *
 * kv_store's `block_size >= 1`, as in ref, admits every value and refuses only a query that names
 * none. The paged block size is derived from the resolved attention kernel (spec §7.2): 16.
 *
 * The sampler rows constrain only the extent, so they cannot match a query that named nothing (as
 * cSampleChain). n_cand is bounded because the top-k's bitonic sort runs in LDS over a
 * power-of-two padding. */
static const RadConstraint cSoftmax2[] = { C_IN("dtype", "f32"), C_EQ("n", 2) };
static const RadConstraint cF32Row[]    = { C_IN("dtype", "f32") };
static const RadConstraint cEncoderNorm[] = { C_IN("dtype", "f32"), C_GE("n", 1), C_LE("n", 4096) };
static const RadConstraint cEncoderAttn[] = { C_IN("dtype", "f32"), C_EQ("head_dim", 64),
    C_EQ("gqa", 1), C_EQ("causal", 1), C_GE("M", 1), C_LE("M", 512) };
static const RadConstraint cI32Row[]    = { C_IN("dtype", "i32") };
/* bf16 rows over the byte copy, which moves four bytes a thread: an even width. */
static const RadConstraint cBf16Row2[]  = { C_IN("dtype", "bf16"), C_DIV("n", 2) };
/* Opaque byte rows, four at a time: the vectorised copy's alignment, stated so the selector
 * refuses an unservable row at resolve rather than at launch. */
static const RadConstraint cU8Row4[]    = { C_IN("dtype", "u8"), C_DIV("n", 4) };
/* The n-gram hash reads no activation, so no dtype. The shift window lives in a register array;
 * `ngram` past 8 would spill it to scratch. */
/* PLE's gate. `n` is the per-stream width every reduction runs over within a workgroup; 4096 is
 * 16 values per thread at 256 threads, what the register arrays hold. */
/* PLE's convolution. The kernel bounds (width-1)*dilation, the state write-back's register
 * window, at 16; a constraint cannot express a product, so these are the tightest separate caps
 * admitting every combination under it. */
/* The same kernel undilated: the window is width-1 deep, and the taps are held in registers. */
/* sconv_res's window is causal_conv1d's; heads (0, or one that divides n) is checked at launch. */
/* l2_clip: bf16 activations and scale, i32 positions, groups of at least one column. */
static const RadConstraint cKvStore[]   = { C_GE("block_size", 1), C_IN("kv_dtype", "bf16") };
/* The E4M3 store, which GLM-5.3's latent attention cache takes (four columns a thread). */
static const RadConstraint cKvStoreFp8[] = { C_GE("block_size", 1), C_IN("kv_dtype", "fp8_e4m3") };
static const RadConstraint cKvStoreStreamedFp8[] = { C_GE("block_size", 1),
                                                     C_IN("kv_dtype", "fp8_e4m3"),
                                                     C_DIV("head_dim", 4) };
/* The streamed store into the int8 cache: kv_store_i8's workgroup, a head's dims one a lane. */
static const RadConstraint cKvStoreStreamedI8[] = { C_GE("block_size", 1), C_DIV("head_dim", 4),
                                                    C_LE("head_dim", 1024),
                                                    C_IN("kv_dtype", "i8") };
/* The same store into a bf16 cache: the mirror and the ring are the value itself, as kv_store_bf16
 * writes it. */
/* The reference FP8 row stores both planes as opaque U8. Admit only its exact group format, not
 * every U8 cache. */
static const RadConstraint cKvStoreStreamedFp8ds[] = { C_GE("block_size", 1),
                                                       C_IN("kv_dtype", "fp8_ds"),
                                                       C_GE("head_dim", 128),
                                                       C_LE("head_dim", 4096),
                                                       C_DIV("head_dim", 128),
                                                       C_EQ("n_head_kv", 1) };
/* The rotated int4 cache, plain and streamed: two waves a (token, head), a head one wave's, so head_dim
 * 64, 128 or 256 (the kernel refuses 192). */
static const RadConstraint cKvStoreI4r[] = { C_GE("block_size", 1), C_DIV("head_dim", 64),
                                             C_LE("head_dim", 256), C_IN("kv_dtype", "i4r") };
static const RadConstraint cKvStoreI6r[] = { C_GE("block_size", 1), C_DIV("head_dim", 64),
                                             C_LE("head_dim", 256), C_IN("kv_dtype", "i6r") };
/* The int8 cache: a workgroup is one head's dims, one a lane. */
static const RadConstraint cRopeRow[]   = { C_GE("head_dim", 1),
                                            C_IN("mode", "neox mrope gptj imrope axial imrope_gptj") };
/* The vision tower's rows. The GEMM stages 16-byte chunks, so K is a multiple of 8; the norm and
 * the position embedding take any width. */
static const RadConstraint cGridEmbed[] = { C_GE("n", 1), C_GE("side", 1), C_IN("dtype", "bf16") };
/* posemb_resample takes a bf16 or f32 table and writes bf16 or f32; any grid and width. */
static const RadConstraint cPosembResample[] = { C_GE("S_h", 1), C_GE("S_w", 1), C_GE("T_h", 1),
                                                C_GE("T_w", 1), C_GE("n", 1), C_IN("dtype", "bf16 f32") };
/* window_order has no dtype of its own: its operands are i32 by schema, `M` the only band. */
static const RadConstraint cGemmBias[]  = { C_GE("M", 1), C_DIV("K", 8), C_IN("dtype", "bf16") };
static const RadConstraint cGemmBiasM64[] = {
    C_GE("M", 1), C_LE("M", 64), C_DIV("K", 16), C_IN("dtype", "bf16"),
};
/* The f32 GEMM reads its rows a float at a time: any K. */
static const RadConstraint cSampleCand[] = { C_GE("n_cand", 1), C_LE("n_cand", 4096) };
static const RadConstraint cSampleLogprobs[] = { C_GE("n_vocab", 1), C_GE("k", 1), C_LE("k", 64) };
/* The activation width the column loop vectorises over; M is unbounded -- the kernel chunks rows. */
static const RadConstraint cLogitsGemm[] = { C_DIV("n_embd", 8), C_IN("dtype", "bf16") };
static const RadConstraint cLogitsGemmWmma[] = { C_GE("M", 17), C_LE("M", 64), C_DIV("n_embd", 16),
                                                 C_IN("dtype", "bf16") };
static const RadConstraint cLogitsGemmCols[] = { C_IN("n_embd", "256 4096 5120"),
                                                 C_IN("dtype", "bf16") };
/* The 8-bit head: n_embd on the 128 scale block, and no cap on M. The row relayouts the weight, so
 * it must cover the whole range; above a cap the bf16 projection would read the codes as bf16.
 * The kernel chunks above 32, and core/build/rad_builder.cpp refuses a capped arrangement.
 *
 * A row's constraints must match what its layout can serve. r4d_rad_layout_i8_logits stores a
 * vocabulary row as `n_embd` codes plus its scales, read sixteen codes at a time through a uint4.
 * Unpadded, K = 128j gives a row of 130j bytes, 16-aligned only when K % 1024 == 0, so at n_embd
 * 2560 the row would win selection and then fail at layout with no fallback. r4d_lm_row.h pads the
 * stored row to 16 bytes instead (under 0.3% at K = 2560), so every multiple of 128 is served. */
static const RadConstraint cLogitsGemmFp8[] = { C_DIV("n_embd", 128), C_IN("dtype", "bf16") };
static const RadConstraint cLogitsVocab[] = { C_DIV("n_embd", 256), C_IN("dtype", "bf16") };

/* The prefetch's workgroups. It runs beside a collective or a latency-bound kernel and should fill
 * that window's memory bandwidth without taking the compute units the other lane needs. */
static const int64_t kPrefetchNb[] = { 64, 32, 128, 256, 16, 24, 48 };
static const RadTunable tPrefetch[] = {
  { "nb", kPrefetchNb, NELEM(kPrefetchNb), 64, "workgroups of 256 lanes reading the weight" },
};

/* ---- image generation ------------------------------------------------------------------- */
/* Rows read 16 bytes at a time, so the widths are whole eights. */
/* A depth decoder's attention: a frame's handful of positions, one query head a key head. */
static const RadConstraint cAttnDenseSmallH256[] = {
    C_EQ("head_dim", 256), C_EQ("gqa", 1), C_IN("dtype", "bf16"), C_LE("max_seqlen", 32),
};
static const RadConstraint cAudioAny[] = { C_IN("dtype", "bf16 f32") };
/* ---- video generation (r4d_video.hip). The modulated norms keep a row's 8-wide chunks in
 * registers, four a thread (n <= 8192), and read 16 bytes at a time; the lists are kernel
 * arguments, 64 floats at most; the alias-free activation stages its filters in 32 floats of
 * LDS. */
/* The rotating int8 form at either scale group; the launcher holds n to whole groups. */
/* vq_encode: e's sums staged in LDS, a codebook dimension of 32 at most. */
static const RadConstraint cVqEncode[] = { C_IN("dtype", "bf16 f32"), C_LE("dim", 32) };
/* ---- a video latent upscaler (r4d_upscaler.hip). The convolution decodes 3 x 3 x 3 taps as
 * constants and reads 16-byte chunks of a voxel row; the group norm puts a thread on chunks of 8, 4
 * or 2 channels inside one group, a row's chunks spread over at most the 256-thread block (the
 * shim checks an even group width), and merges at most 256 groups; the temporal convolution keeps
 * its 5-frame window in registers; the fold's lists are kernel arguments, 64 floats at most. */
static const RadConstraint cConv3d[] = { C_IN("dtype", "bf16"), C_EQ("k", 3), C_EQ("kt", 3),
                                         C_DIV("cin", 8) };
static const RadConstraint cGroupNorm[] = { C_IN("dtype", "bf16 f32"), C_DIV("n", 8),
                                            C_LE("n", 8192), C_LE("groups", 256) };
static const RadConstraint cTconvDw[] = { C_IN("dtype", "bf16"), C_EQ("k", 5), C_DIV("n", 8) };
static const RadConstraint cResizeBil[] = { C_IN("dtype", "bf16 f32"), C_DIV("n", 8) };
static const RadConstraint cPatchFold[] = { C_IN("dtype", "bf16 f32"), C_LE("C", 64) };
/* The rotating int8 form at either scale group; the launcher holds n to whole groups. */
/* The lane copies move 32-bit words, so any row of whole words: bf16 latents and an f32 mask. */
/* gelu_quick: x and y of one dtype, any width and pitch. */
/* The two lists are kernel arguments, 64 floats each at most (r4d_gen.hip). */
/* No parity on `n`, which a curve table's need not have: the shim checks the sinusoid's. */
/* The paged prefix at libr4d's block of 16, both caches bf16, up to eight query heads a KV head
 * (the shim takes 1..8). */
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
static const RadConstraint cAttnDenseH384[] = {
    C_EQ("head_dim", 384), C_EQ("gqa", 1), C_EQ("causal", 0), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH512[] = {
    C_EQ("head_dim", 512), C_EQ("gqa", 1), C_EQ("causal", 0), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH768[] = {
    C_EQ("head_dim", 768), C_EQ("gqa", 1), C_EQ("causal", 0), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH1152[] = {
    C_EQ("head_dim", 1152), C_EQ("gqa", 1), C_EQ("causal", 0), C_IN("dtype", "bf16"),
};
/* Video sparse attention: head_dim 128 over 4 x 4 x 4 tiles. The dtypes, the tile capacity and
 * the optional pairs (v with coarse, coarse with gate) are the entry points' checks. */
static const RadConstraint cVsa[] = {
    C_EQ("head_dim", 128), C_EQ("tile_t", 4), C_EQ("tile_h", 4), C_EQ("tile_w", 4),
    C_GE("patch", 1),
};
/* Kandinsky's NABLA: the top-CDF selection and the attention over its padded rows. */
static const RadConstraint cVsaNabla[] = {
    C_EQ("head_dim", 64), C_EQ("tile_t", 1), C_EQ("tile_h", 8), C_EQ("tile_w", 8),
    C_GE("patch", 1),
};
/* A thread quantises eight columns: one 16-byte load and one 8-byte store a row. */
static const RadConstraint cQuantCols[] = { C_DIV("n", 8), C_IN("dtype", "bf16") };

static const RadConstraint cPixtralPatch[] = { C_IN("dtype","bf16"), C_EQ("K",588), C_GE("M",1), C_LE("M",2147483647), C_GE("N",1), C_LE("N",2147483647) };
static const RadConstraint cMusePatch[] = { C_IN("dtype","bf16"), C_EQ("K",1176), C_GE("M",1), C_LE("M",2147483647), C_GE("N",1), C_LE("N",2147483647) };
static const RadConstraint cNemotron[] = { C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 2147483647) };
static const RadConstraint cNemotronMerge[] = { C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 2147483647), C_EQ("merge",2) };
static const RadConstraint cNemotronRope64[] = { C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 2147483647), C_EQ("head_dim",64) };
static const RadConstraint cNemotronRope128[] = { C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 2147483647), C_EQ("head_dim",128) };
static const RadConstraint cNemotronAttn64[] = { C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 2147483647), C_EQ("head_dim",64), C_EQ("causal",0) };
static const RadConstraint cNemotronAttn128[] = { C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 2147483647), C_EQ("head_dim",128), C_EQ("causal",0) };
static const RadConstraint cAttnDenseH640[] = {
    C_EQ("head_dim", 640), C_EQ("gqa", 1), C_EQ("causal", 0), C_IN("dtype", "bf16"),
};

static const RadConstraint cAttnDenseH1024[] = {
    C_EQ("head_dim", 1024), C_EQ("gqa", 1), C_EQ("causal", 0), C_IN("dtype", "bf16"),
};

static const RadConstraint cConv3dRgb[] = { C_IN("dtype", "bf16"), C_EQ("stride", 1), C_EQ("stride_t", 1), C_IN("pad", "same"), C_IN("tpad", "zero"), C_EQ("tpre", 0), C_GE("cout", 1), C_LE("cout", 16384), C_EQ("k", 3), C_EQ("kt", 3),
                                           C_EQ("cin", 3), C_EQ("causal", 1), C_EQ("reflect", 1) };

static const RadConstraint cConv3dPointwise[] = { C_IN("dtype", "bf16"), C_EQ("stride", 1), C_EQ("stride_t", 1), C_IN("pad", "same"), C_IN("tpad", "zero"), C_EQ("tpre", 0), C_GE("cout", 1), C_LE("cout", 16384), C_EQ("k", 1), C_EQ("kt", 1),
    C_GE("cin", 1), C_LE("cin", 16384), C_EQ("causal", 0), C_EQ("reflect", 0) };

/* Compact row-definition macros (100% identical RadKernelInfo expansion). */
#define D_0 "paged causal attention, query-tiled (prefill / chunked prefill)"
#define D_1 "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials"
#define D_2 "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out"
#define D_3 "paged attention, causal or not, split-KV (decode / speculative verify / draft block)"
#define D_4 "e4m3 A with an f32 scale per row or per (row, 128), e2m1 W with an E8M0 scale per 32 K folded into the element against a per-row reference, bf16 C, fp32 accumulate"
#define D_5 "dense varlen attention over cu_seqlens: bidirectional with an optional two-sided window, or causal with an optional window behind"
#define D_6 "bf16 query / key / value / out, f16 operands, fp32 accumulate"
#define D_7 "bf16 query, bf16 kv cache, bf16 out, f16 partials"
#define D_8 "bf16 query / key / value / out, bf16 operands, fp32 accumulate"
#define D_9 "dense varlen attention over cu_seqlens: bidirectional with an optional two-sided window or blocks, or causal with an optional window behind"
#define D_10 "any payload -- the bytes are moved, never summed, so the (u32 id, f32 logit) pairs the vocab-parallel sampler gathers survive intact"
#define D_11 "head_dim 256, 2 queries per kv head, paged block 16, q_len*gqa <= 64, window taken from the launch argument (0 = full attention)"
#define D_12 "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns"
#define D_13 "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge"
#define D_14 "bf16 / fp16 / fp32 payload, fp32 accumulate in ascending rank order, bit-identical across ranks"
#define D_15 "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge"
#define D_16 "paged attention, causal or not, split-KV (decode / speculative verify)"
#define D_17 "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, E4M3 codes with an f32 scale per 128 columns"
#define D_18 "paged causal attention with a sliding window, query-tiled (prefill / chunked prefill)"
#define D_19 "all-reduce (sum), reduce-scatter + all-gather over P2P IPC scratch, per-block pipelined handshake"
#define D_20 "paged causal attention with a sliding window, split-KV (decode / verify)"
#define D_21 "scatter k and v into the host mirror always and into the ring slot the residency map names"
#define D_22 "all-reduce (sum), one-shot push over P2P IPC scratch, per-block handshake"
#define D_23 "f32 t and scale; bf16 lora_b; i32 slot; bf16 / f16 / f32 y"

static const RadConstraint cGemmNtMulti[] = {
    C_GE("M", 1), C_DIV("K", 16), C_GE("N0", 1), C_IN("dtype", "bf16"),
};

/* Up to three bf16 gemm_nt at one M and K in one launch; each slice runs the row a single gemm_nt
 * would select for its N at this M, so each slice's bytes are that gemm_nt's. */
extern "C" int r4d_rad_gemm_nt_multi(const RadArgs* a, RadStream s) {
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
        /* `M` is the op's declared range; the rows this call carries are the activation's, which
         * gemm_ops reads too. Choosing on the range would give a decode step the tiled kernel. */
        const int64_t rows = in[src]->rank >= 2 ? in[src]->shape[0] : M;
        const RadParam ps[] = { RAD_INT("M", rows), RAD_INT("N", N[i]), RAD_INT("K", K),
                                RAD_STR("dtype", "bf16") };
        const RadTensor ts[] = { *in[src], *rad_arg_in(a, 1 + i), *rad_arg_in(a, 4 + i) };
        RadArgs sub = *a;
        sub.t = ts; sub.n_t = 3; sub.p = ps; sub.n_p = (int)(sizeof ps / sizeof ps[0]);
        const bool tiled = rows > 64 && N[i] >= 128 && K % 64 == 0;
        const int rc = tiled ? r4d_rad_gemm_bf16_tiled(&sub, s) : r4d_rad_gemm_bf16_m64(&sub, s);
        if (rc < 0) return rc;
    }
    return RAD_OK;
}


/* Hy4Flash RDNA4 constraints and tunables */
#ifndef R4D_FP8_BLOCK
#define R4D_FP8_BLOCK 128
#endif
static const int64_t kMlaSinkHg[] = { 0, 1, 2, 4 };
static const int64_t kMlaSinkKb[] = { 2, 1 };
static const int64_t kMlaKvMb[] = { 0, 1, 2, 4, 8 };
static const int64_t kMlaKvStage[] = { 0, 1 };
static const int64_t kAkvSinkBq[] = { 64, 128 };

static const RadConstraint cAttnKvSink[] = {
    C_GE("M", 1), C_GE("N", 1), C_GE("heads", 1), C_LE("heads", 65535), C_EQ("head_dim", 256),
    C_GE("window", 0), C_IN("dtype", "bf16"),
};
static const RadConstraint cDflySel[] = { C_GE("M", 1), C_GE("blocks_in", 1), C_GE("blocks", 1),
                                          C_GE("ratio", 1), C_GE("seqs", 1) };
static const RadConstraint cEngramGate[] = { C_GE("M", 1), C_GE("n", 1), C_GE("hc", 1),
                                             C_LE("hc", 8), C_IN("dtype", "bf16") };
static const RadConstraint cEngramGateIhcAttn[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("n", 8), C_LE("n", 16384), C_DIV("n", 8),
    C_GE("hc", 2), C_LE("hc", 8), C_GE("rows", 2), C_LE("rows", 16), C_IN("dtype", "bf16")
};
static const RadConstraint cEngramIds[] = { C_GE("M", 1), C_GE("ngram", 2), C_LE("ngram", 8),
                                            C_GE("heads", 1) };
static const RadConstraint cEngramIdsMulti[] = { C_GE("M", 1), C_GE("ngram", 2), C_LE("ngram", 8),
                                                 C_GE("heads", 1), C_GE("n_layers", 1) };
static const RadConstraint cEngramNorm[] = { C_GE("M", 1), C_GE("heads", 1), C_GE("n", 1),
                                             C_IN("dtype", "bf16") };
static const RadConstraint cGateMul[] = { C_GE("M", 1), C_LE("M", 65535), C_GE("n", 1),
                                          C_IN("dtype", "bf16") };
static const RadConstraint cIdxPoolGated[] = {
    C_EQ("n", 128), C_EQ("ratio", 4), C_GE("rotary_dim", 2), C_LE("rotary_dim", 128),
    C_DIV("rotary_dim", 2), C_IN("mode", "gptj imrope_gptj"), C_IN("dtype", "bf16"),
};
static const RadConstraint cIdxScore[] = {
    C_EQ("n", 128), C_EQ("heads", 16), C_GE("blocks", 1), C_LE("blocks", 1048576),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cIhcJunction[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("n", 8), C_LE("n", 16384), C_DIV("n", 8),
    C_GE("hc", 2), C_LE("hc", 8), C_GE("rows", 2), C_LE("rows", 16), C_IN("dtype", "bf16"),
};
static const RadConstraint cArIhcJunction4[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("n", 8), C_LE("n", 16384), C_DIV("n", 8),
    C_GE("hc", 2), C_LE("hc", 8), C_GE("rows", 2), C_LE("rows", 16), C_IN("dtype", "bf16"),
    C_EQ("world_size", 4), C_P2P,
};
static const RadConstraint cIhcPre[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("n", 1), C_LE("n", 16384), C_GE("hc", 2), C_LE("hc", 8),
    C_GE("rows", 2), C_LE("rows", 16), C_IN("dtype", "bf16"),
};
static const RadConstraint cMhcPlain[] = {
    C_GE("M", 1),  C_LE("M", 65535), C_GE("n", 1),          C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8),    C_IN("dtype", "bf16"),
};
static const RadConstraint cMlaAttnPagedSink[] = {
    C_GE("M", 1),       C_LE("M", 65535),      C_EQ("latent_dim", 512), C_EQ("rope_dim", 64),
    C_GE("heads", 8),   C_LE("heads", 64),     C_DIV("heads", 8),
    C_IN("block_size", "1 2 4 8 16 32 64 128 256"), C_GE("window", 0), C_IN("dtype", "bf16")
};
static const RadConstraint cMlaAttnSelSink[] = {
    C_GE("M", 1),       C_LE("M", 65535),      C_EQ("latent_dim", 512), C_EQ("rope_dim", 64),
    C_GE("heads", 8),   C_LE("heads", 64),     C_DIV("heads", 8),       C_GE("blocks", 1),
    C_IN("block_size", "1 2 4 8 16 32 64 128 256"), C_IN("dtype", "bf16")
};
static const RadConstraint cMlaExpandGate[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1), C_LE("heads", 64), C_EQ("k_dim", 192),
    C_EQ("v_dim", 256), C_EQ("latent_dim", 512), C_IN("dtype", "bf16"),
};
static const RadConstraint cMlaExpandGateQuant[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1), C_LE("heads", 64), C_EQ("k_dim", 192),
    C_EQ("v_dim", 256), C_EQ("latent_dim", 512), C_EQ("group", R4D_FP8_BLOCK), C_IN("dtype", "bf16"),
};
static const RadConstraint cMlaKvSplit[] = {
    C_GE("M", 1), C_GE("heads", 1), C_GE("k_dim", 1), C_GE("v_dim", 1), C_GE("rope_dim", 1),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cMlaProjectKv[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1), C_LE("heads", 64), C_EQ("k_dim", 192),
    C_EQ("v_dim", 256), C_EQ("latent_dim", 512), C_IN("mode", "absorb expand"),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cQsaWorkPoolTail[] = {
    C_EQ("n", 128), C_EQ("ratio", 4), C_GE("rotary_dim", 2), C_LE("rotary_dim", 128),
    C_DIV("rotary_dim", 2), C_IN("mode", "gptj imrope_gptj"), C_GE("ring", 4), C_GE("seqs", 1),
    C_GE("work", 1), C_IN("dtype", "bf16"),
};
static const RadTunable tAttnKvSink[] = {
  { "bq", kAkvSinkBq, NELEM(kAkvSinkBq), 128, "query rows a workgroup: 128 (16 waves) or 64 (8 waves)" },
};
static const RadTunable tMlaKv[] = {
  { "mb", kMlaKvMb, NELEM(kMlaKvMb), 0, "16-token tiles a wave shares each kv_b fragment over; 0 = by M (1 up to 16 rows, 4 past them)" },
  { "stage", kMlaKvStage, NELEM(kMlaKvStage), 0, "expand at four token tiles: 0 = stage the tokens' latent block in LDS once for four column tiles, 1 = each workgroup loads it itself" },
};
static const RadTunable tMlaSink[] = {
  { "hg", kMlaSinkHg, NELEM(kMlaSinkHg), 0,
    "sixteen-head groups a workgroup; 0 = the widest that leaves 64 workgroups" },
  { "kb", kMlaSinkKb, NELEM(kMlaSinkKb), 2, "key buffers in LDS: 2 double-buffers the fetched chunk, 1 stores it in place for 18.7 KiB less" },
};

static const RadKernelInfo kKernels[] = {
ROW_DEV_NOTUNE("attn_umt5_bf16", "attn_umt5", "attn",
    "UMT5 signed relative-position attention",
    "head_dim 64, up to 512 tokens per sequence",
    "bf16 operands and learned bias, f32 softmax",
    R4D_PRIO_ONLY, cAttnUmt5, r4d_rad_attn_umt5),

ROW_DEV_NOTUNE("attn_dense_h640_bf16", "attn_dense", "attn",
    "one 640-wide head over every pixel in each video frame",
    "head_dim 640 split across eight waves, 16 queries a workgroup",
    D_8,
    R4D_PRIO_ONLY, cAttnDenseH640, r4d_rad_attn_dense_wide),
ROW_DEV_NOTUNE("attn_dense_h1024_bf16", "attn_dense", "attn",
    "one 1024-wide head over every pixel in each video frame",
    "head_dim 1024 split across eight waves, 16 queries a workgroup",
    D_8,
    R4D_PRIO_ONLY, cAttnDenseH1024, r4d_rad_attn_dense_wide),
ROW_DEV_NOTUNE("attn_dense_ref_h128_bf16", "attn_dense_ref", "attn",
    "dense attention with a logit bias on target queries to reference keys",
    "head_dim 128, 1..8 query heads a KV head",
    "bf16 operands, fp32 accumulate",
    R4D_PRIO_ONLY, cAttnDenseH128, r4d_rad_attn_dense_ref_h128),

#define R4D_DS41_ROWS
#include "r4d_ds41_elem.inc"
#include "r4d_ds41_sparse.inc"
#include "r4d_ds41_ggml.inc"
#include "r4d_ds41_walk.inc"
#undef R4D_DS41_ROWS

ROW_DEV_NOTUNE("embed_attn_h64_bf16", "embed_attn", "attn",
    "1-pass BF16/F16 WMMA FlashAttention (three-pass scalar fallback for unaligned pitches)",
    "head_dim 64, pitched active rows",
    "bf16",
    50, cNemotronAttn64, r4d_rad_embed_attn, r4d_nemotron_scratch),
ROW_DEV_NOTUNE("embed_attn_h128_bf16", "embed_attn", "attn",
    "1-pass BF16/F16 WMMA FlashAttention (three-pass scalar fallback for unaligned pitches)",
    "head_dim 128, pitched active rows",
    "bf16",
    50, cNemotronAttn128, r4d_rad_embed_attn, r4d_nemotron_scratch),

/* ---------------------------------- the small model ops (r4d_model_bf16.hip) ----------------
 *
 * The ops between the larger kernels. They need device rows because the engine's buffers live in
 * VRAM, libref is host domain, and `rad_issue` refuses an op with no launch for its placed domain:
 * a missing device add is a fatal "no device kernel for this band".
 *
 * R4D_PRIO_ONLY throughout: nothing else in this plugin implements them.
 */

/* The byte forms, separate rows rather than a widened bf16 dtype. They move KV fragments (one
 * layer of one block) with arbitrary contents. libref's bf16 path loads through float, which need
 * not preserve a NaN payload; at u8 float carries every value exactly, so oracle and kernel agree
 * bit for bit. */

/* The same norm, whose launch takes rows of 256 or fewer columns a wave a row once there are
 * enough of them to fill the part; the chunk sums are rmsnorm_kernel's in wave order. */

ROW_DEV_NOTUNE("gemm_bf16_nt_bias_tiled", "gemm_nt_bias", "gemm",
    "biased GEMM C = res + act(A @ W^T + bias) over 64-deep K tiles, the K tail staged as zeros, the activation and residual in the store: from 32 blocks of 128x128 the weight read straight into registers and the activation staged through LDS, below that both staged at 64x64",
    "any M, N; K a multiple of 8; A rows 16-byte aligned; `res` may be the output itself",
    "bf16 A / W / C / res, bf16 or f32 bias, fp32 accumulate, three RNE roundings in the store",
    R4D_PRIO_ONLY, cGemmBias, r4d_rad_gemm_nt_bias, nullptr, nullptr, nullptr, r4d_shape_gemm_nt_bias),

/* The same op at decode heights, where the tiled kernel's 64 x 64 tiles put a handful of blocks on
 * the card: gemm_bf16_nt_m64's WMMA body, split and reduction with gemm_nt_bias's store. */
ROW_DEV("gemm_bf16_nt_bias_m64", "gemm_nt_bias", "gemm",
    "biased skinny GEMM C = res + act(A @ W^T + bias) with 16x16x16 WMMA, split-K reduced in LDS, the bias, activation and residual in the store",
    "1 <= M <= 64; K divisible by SK*16; A rows 16-byte aligned, pitch a multiple of 4; N*K <= UINT32_MAX elements; `res` may be the output itself",
    "bf16 A / W / C / res, bf16 or f32 bias, fp32 accumulate, deterministic reduction, three RNE roundings in the store (gemm_bf16_nt_bias_tiled's)",
    R4D_PRIO_GEMM_BIAS_M64, cGemmBiasM64, ROW(tGemmSkinny), r4d_tune_valid_gemm, nullptr, nullptr, r4d_rad_gemm_bf16_nt_bias_m64, nullptr, nullptr, nullptr, r4d_shape_gemm_nt_bias),

ROW_DEV_NOTUNE("mla_attn_rows_bf16", "mla_attn", "attn",
    "row-tiled WMMA latent attention, one key load for 64 heads",
    "latent_dim=512, heads=64, block_size=4",
    "bf16 operands; FP32 probabilities via high/low BF16",
    R4D_PRIO_ONLY + 2, cMlaRows, r4d_rad_mla_attn_rows, r4d_rad_mla_attn_matrix_scratch, nullptr, nullptr, r4d_shape_mla_attn),
ROW_DEV_NOTUNE("mla_attn_matrix_bf16", "mla_attn", "attn",
    "head-tiled WMMA latent attention with FP32 softmax",
    "latent_dim=512, heads a multiple of 8 (heads%16==8 pairs two requests a tile), block_size=4",
    "bf16 operands; FP32 probabilities via high/low BF16",
    R4D_PRIO_ONLY + 1, cMlaMatrix, r4d_rad_mla_attn_matrix, r4d_rad_mla_attn_matrix_scratch, nullptr, nullptr, r4d_shape_mla_attn),
ROW_DEV_NOTUNE("mla_attn_bf16", "mla_attn", "attn",
    "absorbed MLA with a shared latent cache and split history",
    "latent_dim=512, heads<=64, block_size=4",
    "bf16 Q/cache/output, f32 softmax and partials",
    R4D_PRIO_ONLY, cMlaAttn, r4d_rad_mla_attn, r4d_rad_mla_attn_scratch, nullptr, nullptr, r4d_shape_mla_attn),
ROW_DEV_NOTUNE("mla_attn_rows_fp8kv", "mla_attn", "attn",
    "mla_attn_rows_bf16 over an E4M3 latent cache, each key decoded exactly to bf16 at the load",
    "latent_dim=512, heads=64, block_size=4",
    "bf16 Q/output, fp8-e4m3 cache at descale 1; FP32 probabilities via high/low BF16",
    R4D_PRIO_ONLY + 5, cMlaRowsFp8, r4d_rad_mla_attn_rows_fp8kv, r4d_rad_mla_attn_matrix_scratch, nullptr, nullptr, r4d_shape_mla_attn),
ROW_DEV_NOTUNE("mla_attn_matrix_fp8kv", "mla_attn", "attn",
    "mla_attn_matrix_bf16 over an E4M3 latent cache, each key decoded exactly to bf16 at the load",
    "latent_dim=512, heads a multiple of 8 (heads%16==8 pairs two requests a tile), block_size=4",
    "bf16 Q/output, fp8-e4m3 cache at descale 1; FP32 probabilities via high/low BF16",
    R4D_PRIO_ONLY + 4, cMlaMatrixFp8, r4d_rad_mla_attn_matrix_fp8kv, r4d_rad_mla_attn_matrix_scratch, nullptr, nullptr, r4d_shape_mla_attn),
ROW_DEV_NOTUNE("mla_attn_fp8kv", "mla_attn", "attn",
    "mla_attn_bf16 over an E4M3 latent cache, each key decoded exactly at the load",
    "latent_dim=512, heads<=64, block_size=4",
    "bf16 Q/output, fp8-e4m3 cache at descale 1, f32 softmax and partials",
    R4D_PRIO_ONLY + 3, cMlaAttnFp8, r4d_rad_mla_attn_fp8kv, r4d_rad_mla_attn_scratch, nullptr, nullptr, r4d_shape_mla_attn),
ROW_DEV_NOTUNE("dsa_score_fp8", "dsa_score", "attn",
    "32-head FP8 WMMA index scoring over paged keys",
    "n=128, heads=32; ragged sequences and pitched tensors",
    "E4M3 codes, f32 scales and gates",
    R4D_PRIO_ONLY, cDsaScore, r4d_rad_dsa_score, nullptr, nullptr, nullptr, r4d_shape_dsa_score),
ROW_DEV_NOTUNE("mla_attn_paged_bf16", "mla_attn_paged", "attn",
    "dense causal latent attention with a rotary part, a wave a (row, head), split history",
    "latent_dim=512, rope_dim=64, heads<=64, block_size<=256; one page table a sequence",
    "bf16 Q/rotary/cache/gate/output, f32 softmax and partials",
    R4D_PRIO_ONLY, cMlaAttnPaged, r4d_rad_mla_attn_paged, r4d_rad_mla_attn_paged_scratch, nullptr, nullptr, r4d_shape_mla_attn_paged),
ROW_DEV_NOTUNE("vha_postmix_bf16", "vha_postmix", "attn",
    "low-rank value-head post-attention mix, mix matrix in LDS then head reduction per column tile",
    "M<=65535, heads<=64, rank<=64, bf16",
    "bf16 inputs/outputs, f32 mix build with bf16 round before f32 reduction",
    R4D_PRIO_ONLY, cVhaPostmix, r4d_rad_vha_postmix, nullptr, nullptr, nullptr, r4d_shape_vha_postmix),
ROW_DEV_NOTUNE("vha_postmix_partial_bf16", "vha_postmix_partial", "attn",
    "one attention rank's heads' part of the value-head mix, x staged in LDS a column tile a block",
    "M<=65535, heads<=64, rank<=64, 16 columns of head_dim across 256 threads",
    "bf16 x/u, f32 part: the rank's own share, the world sums these before any rounding",
    R4D_PRIO_ONLY, cVhaPostmixSplit, r4d_rad_vha_postmix_partial, nullptr, nullptr, nullptr, r4d_shape_vha_postmix_partial),
ROW_DEV_NOTUNE("vha_postmix_finish_bf16", "vha_postmix_finish", "attn",
    "folds the world's summed value-head mix part back into one rank's heads",
    "M<=65535, heads<=64, rank<=64, part [M, rank, head_dim] f32",
    "bf16 x/v/out, f32 part read as the world's sum; out may not alias x",
    R4D_PRIO_ONLY, cVhaPostmixSplit, r4d_rad_vha_postmix_finish, nullptr, nullptr, nullptr, r4d_shape_vha_postmix_finish),
ROW_DEV_NOTUNE("hca_compress_bf16", "hca_compress", "attn",
    "HCA KV block compressor: per-block channel softmax pooling, RMSNorm, and GPT-J YaRN RoPE",
    "n in [32, 1024], rot<=n even, bf16 kg/out, f32 ape, f32 or bf16 gain",
    "f32 softmax and variance, bf16 boundaries between pool, norm, and rotary",
    R4D_PRIO_ONLY, cHcaCompress, r4d_rad_hca_compress, nullptr, nullptr, nullptr, r4d_shape_hca_compress),
ROW_DEV_NOTUNE("hca_attn_bf16", "hca_attn", "attn",
    "HCA causal latent MQA over compressed block pages union raw window, wave a (row, head), split",
    "latent_dim=512, heads<=64, block_size<=256, bf16; ratio 0 (window only) and the anchor block form",
    "bf16 Q/cache/out, f32 or bf16 sinks, f32 online softmax and split merge",
    R4D_PRIO_ONLY, cHcaAttn, r4d_rad_hca_attn, r4d_rad_hca_attn_scratch, nullptr, nullptr, r4d_shape_hca_attn),
ROW_DEV_NOTUNE("mla_attn_paged_tile_bf16", "mla_attn_paged", "attn",
    "prefill latent attention, sixteen query rows and a head a workgroup sharing each key load",
    "latent_dim=512, rope_dim=64, heads<=64, block_size<=256, M>=64; one page table a sequence",
    "bf16 Q/rotary/cache/gate/output, f32 softmax through high/low bf16 halves",
    R4D_PRIO_ONLY + 1, cMlaAttnPagedTile, r4d_rad_mla_attn_paged_tile, nullptr, nullptr, nullptr, r4d_shape_mla_attn_paged),
ROW_DEV_NOTUNE("mla_project_bf16", "mla_project", "attn",
    "per-head absorbed MLA projections",
    "head_dim 128, 192 or 256, latent_dim=512; pitched tensors",
    "bf16 input, weights and output; fp32 arithmetic",
    R4D_PRIO_ONLY, cMlaProject, r4d_rad_mla_project, nullptr, nullptr, nullptr, r4d_shape_mla_project),
ROW_DEV_NOTUNE("dsa_index_store_fp8", "dsa_index_store", "attn",
    "scatter indexer keys and scales",
    "n=128, block_size>=1; paged U8 cache >=132B/slot",
    "fp8_e4m3 k, f32 k_scale, i32 slot_mapping, u8 cache",
    R4D_PRIO_ONLY, cDsaIndexStore, r4d_rad_dsa_index_store, nullptr, nullptr, nullptr, r4d_shape_dsa_index_store),
ROW_DEV_NOTUNE("dsa_token_score_fp8", "dsa_token_score", "attn",
    "weighted FP8 token indexer scoring",
    "heads 1..64 (padded to a multiple of 16 with zero gates), n=128; causal remote range before window",
    "fp8_e4m3 q & paged u8 cache, f32/bf16 scales & gates, f32 score",
    R4D_PRIO_ONLY, cDsaTokenScore, r4d_rad_dsa_token_score, nullptr, nullptr, nullptr, r4d_shape_dsa_token_score),
ROW_DEV_NOTUNE("dsa_token_select_i32", "dsa_token_select", "attn",
    "deterministic top-topk token selection",
    "topk>=1, window>=0, block_size>=1; causal remote union window",
    "f32 scores, i32 tables & positions, i32 slots & length",
    R4D_PRIO_ONLY, cDsaTokenSelect, r4d_rad_dsa_token_select, nullptr, nullptr, nullptr, r4d_shape_dsa_token_select),
ROW_DEV_NOTUNE("dsa_token_score_fp8_h4", "dsa_token_score", "attn",
    "weighted FP8 token indexer scoring at 4 heads: four query rows x four heads per WMMA tile, key tiles shared by the tiles of a block",
    "heads 4, n=128; causal remote range before window",
    "fp8_e4m3 q & paged u8 cache, f32 scales & gates, f32 score",
    R4D_PRIO_ONLY + 1, cDsaTokenScoreH4, r4d_rad_dsa_token_score_h4, nullptr, nullptr, nullptr, r4d_shape_dsa_token_score),
ROW_DEV_NOTUNE("dsa_token_select_nemo_i32", "dsa_token_select", "attn",
    "deterministic top-2048 token selection, batched compaction (window 0)",
    "topk 2048, window 0, block_size>=1; causal remote union window",
    "f32 scores, i32 tables & positions, i32 slots & length",
    R4D_PRIO_ONLY + 1, cDsaTokenSelectNemo, r4d_rad_dsa_token_select_nemo, r4d_rad_dsa_token_select_nemo_scratch, nullptr, nullptr, r4d_shape_dsa_token_select),
ROW_DEV_NOTUNE("mqa_attn_sparse_h256_bf16", "mqa_attn_sparse", "attn",
    "sparse MQA over per-row token slots, distinct K and V, no positions: 16 heads a workgroup on WMMA over 16-key LDS tiles; split over the slot list at <= 16 rows",
    "head_dim=256, one K/V head [K | V] (kv_store at n_head_kv 1), heads 1..64, block_size>=1",
    "bf16 q, cache & out, i32 slots & length; f32 online softmax, p rounded to bf16 before PV",
    R4D_PRIO_ONLY, cMqaSparseBf16, r4d_rad_mqa_attn_sparse_h256, r4d_rad_mqa_attn_sparse_h256_scratch, nullptr, nullptr, nullptr),
ROW_DEV_NOTUNE("mqa_attn_sparse_h256_fp8ds", "mqa_attn_sparse", "attn",
    "the same over kv_store_fp8ds's 528-byte rows, dequantised exactly into the bf16 tile as staged",
    "head_dim=256, kv_dtype=fp8_ds [K e4m3 | V e4m3 | 4 f32 scales], heads 1..64, block_size>=1",
    "bf16 q & out, u8 cache, i32 slots & length; f32 online softmax, p rounded to bf16 before PV",
    R4D_PRIO_ONLY, cMqaSparseFp8ds, r4d_rad_mqa_attn_sparse_h256, r4d_rad_mqa_attn_sparse_h256_scratch, nullptr, nullptr, nullptr),
ROW_DEV_NOTUNE("dsa_quant_pow2_e4m3", "dsa_quant", "attn",
    "rows to E4M3 at one power-of-two f32 scale a row, no transform: a wave a row",
    "n 1..4096; x [R, n] or [rows, k n] read as k rows",
    "bf16 x, fp8_e4m3 codes, f32 scale; libref's bytes",
    R4D_PRIO_ONLY, cDsaQuantPow2, r4d_rad_dsa_quant_pow2, nullptr, nullptr, nullptr, nullptr),
ROW_DEV_NOTUNE("kv_store_fp8ds", "kv_store_fp8ds", "attn",
    "one K/V head into the FP8 row at a power-of-two scale per 128-wide group: a workgroup a token, a wave a group",
    "head_dim a multiple of 128 up to 4096; cache [pages, 1, block_size, >= 2 head_dim + 8 head_dim / 128]; a negative or out-of-range slot stores nothing",
    "bf16/f16/f32 k & v, i32/i64 slot mapping, u8 cache; libref's bytes",
    R4D_PRIO_ONLY, cKvStoreFp8ds, r4d_rad_kv_store_fp8ds, nullptr, nullptr, nullptr, nullptr),
ROW_DEV_NOTUNE("mla_attn_sparse_i8", "mla_attn_sparse", "attn",
    "sparse causal absorbed MLA attention over int8 KV",
    "heads 1..64, latent_dim=512, rope_dim in {0,64}, block_size 1..256, kv_dtype=i8",
    "bf16 q & out, i8 kv + 2xf16 half scales, optional f32/bf16 sinks, fp32 online softmax",
    R4D_PRIO_ONLY + 1, cMlaAttnSparseI8, r4d_rad_mla_attn_sparse, r4d_rad_mla_attn_sparse_scratch, nullptr, nullptr, r4d_shape_mla_attn_sparse),
ROW_DEV_NOTUNE("mla_attn_sparse_bf16", "mla_attn_sparse", "attn",
    "sparse causal absorbed MLA attention",
    "heads 1..64, latent_dim=512, rope_dim in {0,64}, block_size 1..256",
    "bf16 q, kv & out, optional f32/bf16 sinks, fp32 online softmax",
    R4D_PRIO_ONLY, cMlaAttnSparse, r4d_rad_mla_attn_sparse, r4d_rad_mla_attn_sparse_scratch, nullptr, nullptr, r4d_shape_mla_attn_sparse),
ROW_DEV_NOTUNE("mla_expand_paged_bf16", "mla_expand_paged", "attn",
    "the latent cache's block rows through kv_b into the decompressed prefill's scratch page",
    "latent_dim=512, rope_dim=64, heads<=64, block_size<=256; one page table a sequence",
    "bf16 cache, weights and output; fp32 arithmetic",
    R4D_PRIO_ONLY, cMlaExpandPaged, r4d_rad_mla_expand_paged, nullptr, nullptr, nullptr, r4d_shape_mla_expand_paged),
ROW_DEV_NOTUNE("mla_gate_slice_bf16", "mla_gate_slice", "attn",
    "the paged_store gate and rounding chain on the decompressed prefill's output row",
    "in_dim 128-512, heads<=64; pitched tensors",
    "bf16 input, gate and output; fp32 arithmetic",
    R4D_PRIO_ONLY, cMlaGateSlice, r4d_rad_mla_gate_slice, nullptr, nullptr, nullptr, r4d_shape_mla_gate_slice),
ROW_DEV_NOTUNE("mla_q_pack_bf16", "mla_q_pack", "attn",
    "the decompressed prefill's query rows into the padded 256-wide head layout",
    "heads<=64; the pad columns zero",
    "bf16 input and output",
    R4D_PRIO_ONLY, cMlaQPack, r4d_rad_mla_q_pack, nullptr, nullptr, nullptr, r4d_shape_mla_q_pack),
ROW_DEV_NOTUNE("mla_expand_rows_bf16", "mla_expand_rows", "attn",
    "the arch's row buffer's rows through kv_b into the decompressed prefill's scratch page",
    "latent_dim=512, rope_dim=64, heads<=64; the page's first rows",
    "bf16 rows, weights and output; fp32 arithmetic",
    R4D_PRIO_ONLY, cMlaExpandRows, r4d_rad_mla_expand_rows, nullptr, nullptr, nullptr, r4d_shape_mla_expand_rows),
ROW_DEV_NOTUNE("attn_partial_h256_gqa1_bf16", "attn_partial", "attn",
    "the decompressed chain's partial-out attention row: one segment to the O/m/l table",
    "head_dim=256, 1 query per kv head, paged block 16; the scratch page as a one-page paged cache",
    "bf16 query and cache, f32 O/m/l partial",
    R4D_PRIO_ONLY, cAttnPartial, r4d_rad_attn_partial, nullptr, nullptr, nullptr, r4d_shape_attn_partial),
ROW_DEV_NOTUNE("attn_partial_merge_h256_f32", "attn_partial_merge", "attn",
    "the decompressed chain's two-partial merge: the running O/m/l table absorbs one block partial",
    "head_dim=256, heads<=64; the f32 O/m/l form, one segment a row",
    "f32 O/m/l tables",
    R4D_PRIO_ONLY, cAttnPartialMerge, r4d_rad_attn_partial_merge, nullptr, nullptr, nullptr, r4d_shape_attn_partial_merge),
ROW_DEV_NOTUNE("attn_combine_h256_f32", "attn_combine", "attn",
    "the decompressed chain's final combine: the running O/m/l table to the bf16 attention out",
    "head_dim=256, heads<=64",
    "f32 O/m/l table, bf16 out",
    R4D_PRIO_ONLY, cAttnCombine, r4d_rad_attn_combine, nullptr, nullptr, nullptr, r4d_shape_attn_combine),

/* The same rotation with one angle a (token, pair) and every head turned with it, at prefill row
 * counts: the angle does not depend on the head, so a thread owns one pair of one token. */

ROW_DEV_NOTUNE("kv_store_fp8", "kv_store", "attn",
    "scatter k and v into a paged E4M3 cache (GLM-5.3's latent attention), one workgroup a token",
    "cache exactly [n_blocks, kv_heads, block_size, 2*head_dim]; head_dim a multiple of 4; a negative or out-of-range slot stores nothing",
    "bf16 k / v, fp8-e4m3 cache, i32 slot mapping, scalar k_scale / v_scale descales",
    R4D_PRIO_ONLY, cKvStoreFp8, r4d_rad_kv_store_fp8, nullptr, nullptr, nullptr, r4d_shape_kv_store),

ROW_DEV_NOTUNE("kv_store_i4r", "kv_store", "attn",
    "rotate and quantise k and v into a paged rotated-int4 cache, two waves a token and head",
    "cache exactly [n_blocks, kv_heads, block_size, head_dim+4]; head_dim 64, 128 or 256; a negative or out-of-range slot stores nothing",
    "bf16 k / v, K and V rotated (signed Hadamard) to 4-bit midrise codes with one f16 scale each per token and head (abi/rad_kv_i4r.h, rad_kv_i4r_quant's bytes), i32 slot mapping",
    R4D_PRIO_ONLY, cKvStoreI4r, r4d_rad_kv_store_i4r, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("kv_store_i6r", "kv_store", "attn",
    "rotate and quantise k and v into a paged rotated-int6 cache, two waves a token and head",
    "cache exactly [n_blocks, kv_heads, block_size, 1.5*head_dim+4]; head_dim 64, 128 or 256; a negative or out-of-range slot stores nothing",
    "bf16 k / v, K and V rotated (signed Hadamard) to 6-bit midrise codes with one f16 scale each per token and head (abi/rad_kv_i4r.h, rad_kvr_quant's bytes), i32 slot mapping",
    R4D_PRIO_ONLY, cKvStoreI6r, r4d_rad_kv_store_i4r, nullptr, nullptr, nullptr, nullptr),

/* The store of a streamed KV group: the host mirror always, the ring slot when resident. One
 * workgroup a token, two destinations; the mirror's row pitch is the block's, so a token's bytes
 * land at the same offsets in both planes. */
ROW_DEV_NOTUNE("kv_store_streamed_fp8", "kv_store_streamed", "attn",
    D_21,
    "cache exactly [slots, kv_heads, block_size, 2*head_dim], mirror [blocks, the same row pitch]; head_dim a multiple of 4; a negative slot stores nothing",
    "bf16 k / v, E4M3 mirror and ring, i32 slot mapping and residency map, scalar descales",
    R4D_PRIO_ONLY, cKvStoreStreamedFp8, r4d_rad_kv_store_streamed, nullptr, nullptr, nullptr, r4d_shape_kv_store_streamed),

ROW_DEV_NOTUNE("kv_store_streamed_i4r", "kv_store_streamed", "attn",
    D_21,
    "cache exactly [slots, kv_heads, block_size, head_dim+4], mirror [blocks, the same row pitch]; head_dim 64, 128 or 256; a negative slot stores nothing",
    "bf16 k / v, rotated-int4 mirror and ring (kv_store_i4r's bytes), i32 slot mapping and residency map",
    R4D_PRIO_ONLY, cKvStoreI4r, r4d_rad_kv_store_streamed, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("kv_store_streamed_i6r", "kv_store_streamed", "attn",
    D_21,
    "cache exactly [slots, kv_heads, block_size, 1.5*head_dim+4], mirror [blocks, the same row pitch]; head_dim 64, 128 or 256; a negative slot stores nothing",
    "bf16 k / v, rotated-int6 mirror and ring (kv_store_i6r's bytes), i32 slot mapping and residency map",
    R4D_PRIO_ONLY, cKvStoreI6r, r4d_rad_kv_store_streamed, nullptr, nullptr, nullptr, nullptr),

/* The same store into the reference FP8 row. Both destinations are opaque U8; quantize once and
 * write the host mirror always, then the ring slot when the residency map names one. */
ROW_DEV_NOTUNE("kv_store_streamed_fp8ds", "kv_store_streamed", "attn",
    "the host mirror and ring of the reference's per-128-group FP8 row, one workgroup a token",
    "cache exactly [slots, 1, block_size, 2*head_dim + 8*head_dim/128], mirror [blocks, the same row pitch]; head_dim a multiple of 128; a negative or out-of-range slot stores nothing",
    "bf16, f16 or f32 k and v, u8 mirror and ring (kv_store_fp8ds's bytes), i32 slot mapping and residency map",
    R4D_PRIO_ONLY, cKvStoreStreamedFp8ds, r4d_rad_kv_store_streamed_fp8ds, nullptr, nullptr, nullptr, nullptr),

/* The same store into a bf16 cache: the mirror and the ring hold the values themselves, as
 * kv_store_bf16 writes them. */


ROW_DEV_NOTUNE("logits_gemm_bf16", "logits_gemm", "vocab",
    "the lm_head projection: C[M, n_vocab] f32 = x[M, n_embd] @ lm_head[n_vocab, n_embd]^T",
    "any M and any vocabulary; n_embd a multiple of 8. One workgroup a vocabulary column",
    "bf16 x and lm_head, F32 LOGITS OUT, fp32 accumulate",
    R4D_PRIO_ONLY, cLogitsGemm, r4d_rad_logits_gemm, nullptr, nullptr, nullptr, r4d_shape_logits_gemm),

ROW_DEV_NOTUNE("logits_gemm_bf16_wmma", "logits_gemm", "vocab",
    "logits_gemm_bf16 on the wave-matrix for the verify/draft band: a wave a 16-column tile, the weight fragment reused over the MT 16-row tiles, no split reduction",
    "17 <= M <= 64, dense rows, n_embd a multiple of 16",
    "bf16 x and lm_head, F32 LOGITS OUT, fp32 accumulate. NOT byte-identical to logits_gemm_bf16: the WMMA summation order differs (opt-in row, off by default)",
    R4D_PRIO_LOGITS_WMMA, cLogitsGemmWmma, r4d_rad_logits_gemm_wmma, nullptr, nullptr, nullptr, r4d_shape_logits_gemm),

ROW_DEV_NOTUNE("logits_gemm_bf16_cols", "logits_gemm", "vocab",
    "logits_gemm_bf16 with a wave per four vocabulary columns: lane l runs that row's threads 32q + l in turn, so each column keeps its k chunks, lane butterfly and wave order",
    "any M and any vocabulary; n_embd 4096 or 5120; the activation's row pitch whole 16 bytes",
    "bf16 x and lm_head, F32 LOGITS OUT, fp32 accumulate. BYTE-IDENTICAL to logits_gemm_bf16",
    R4D_PRIO_LOGITS_COLS, cLogitsGemmCols, r4d_rad_logits_gemm_cols, nullptr, nullptr, nullptr, r4d_shape_logits_gemm),

ROW_DEV_NOTUNE("logits_gemm_i8", "logits_gemm", "vocab",
    "the lm_head over an int8 head: each stored row holds its i8 codes and its own scales in its tail; a scalar matvec at M <= 2, a WMMA tile above",
    "any M, n_embd a multiple of 128",
    "bf16 x, i8 head with a bf16 scale per ROW per 128 columns stored in the row's tail, F32 LOGITS OUT, fp32 accumulate",
    R4D_PRIO_LOGITS_8BIT, cLogitsGemmFp8, r4d_rad_logits_gemm_i8, nullptr, r4d_rad_layout_i8_logits, r4d_rad_relayout_i8_logits, nullptr, r4d_rad_unrelayout_i8_logits),

ROW_DEV_NOTUNE("logits_gemm_vocab_iqr", "logits_gemm_vocab", "vocab",
    "the vocabulary-weighted IQR head in one launch over every class: each block decodes its class's computed-trellis codes (the class's width) into int8 fragments through LDS and runs two int8 WMMA passes against the rotated activation's sixteen bits (hi and lo planes); up to 32 tokens into a staging plane in row order gathered through vrow, above that at each row's id",
    "any M (64 tokens a pass); n_embd a multiple of 256; each class a multiple of 256 rows",
    "bf16 x, rotated by fwht128 and quantised to 16 bits a (token, 128) in the call's scratch; classes of tcq_code=mad codes (2 to 7 bits, runs of 256 rows) under one f32 scale a row; F32 LOGITS OUT, int32 block sums folded in fp32",
    R4D_PRIO_LOGITS_8BIT, cLogitsVocab, r4d_rad_logits_gemm_vocab, r4d_rad_logits_gemm_vocab_scratch, r4d_rad_layout_iqr_vocab, r4d_rad_relayout_iqr_vocab, nullptr, r4d_rad_unrelayout_iqr_vocab),

ROW_DEV_NOTUNE("logits_gemm_iqr", "logits_gemm", "vocab",
    "logits_gemm_i8 over an IQR head kept at its codes' width: each lane's sixteen codes read at their width and looked up in the head's table by byte permutes, then the int8 head's matvec or WMMA tile",
    "logits_gemm_fp8's: any M, n_embd a multiple of 128",
    "bf16 x, an IQR head (r4d_iqr.h's lm form: 2- to 6-bit codes indexing an int8 table, a bf16 scale per ROW per 128 columns in the row's tail), F32 LOGITS OUT, fp32 accumulate",
    R4D_PRIO_LOGITS_8BIT, cLogitsGemmFp8, r4d_rad_logits_gemm_iqr, nullptr, r4d_rad_layout_iqr_logits, r4d_rad_relayout_iqr_logits, nullptr, r4d_rad_unrelayout_iqr_logits),

/* ---------------------------- the decomposed sampler chain (r4d_sample_stages_f32.hip) ------
 *
 * Distinct from sample_chain, which fuses temperature, softmax, top_k, top_p, min_p and the draw
 * in vLLM's fixed order and produces the speculative verify's outputs. These are the ops the core
 * composes per request, including stages the fused form lacks: penalties, DRY, a grammar bitmask,
 * locally-typical, XTC (spec §2.3: fusion is a selection).
 */

/* ---------------------------------------------------------------------------------- attention */

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_i8", "attn_paged", "attn",
    D_0,
    "head_dim 256, 6 queries per kv head, paged block 16, varlen",
    D_2,
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillI8, r4d_rad_attn_prefill_h256_i8, r4d_rad_attn_prefill_h256_i8_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_bf16kv", "attn_paged", "attn",
    D_0,
    "head_dim 256, 6 queries per kv head, paged block 16, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillBf16, r4d_rad_attn_prefill_h256_bf16, r4d_rad_attn_prefill_h256_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT),

ROW_DEV("attn_decode_h256_gqa6_i8", "attn_paged", "attn",
    "paged causal attention, split-KV (decode / speculative verify)",
    "head_dim 256, 6 queries per kv head, paged block 16, q_len*gqa <= 64",
    D_1,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeI8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h256_i8, r4d_rad_attn_decode_h256_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h256_gqa6_bf16kv", "attn_paged", "attn",
    "paged causal attention, split-KV (decode / speculative verify)",
    "head_dim 256, 6 queries per kv head, paged block 16, q_len*gqa <= 64",
    D_7,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeBf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h256_bf16, r4d_rad_attn_decode_h256_scratch, nullptr, nullptr, r4d_shape_attn_paged),

/* The same decode under attn_paged_tree: a tree verify's mask (O_TREE instances), q dense, up to
 * 16 rows a sequence (six waves). The partials are the chain rows', sized from this band. */
#define R4D_TREE_H256G6_ROW(NM, CONS, FN, SCR, KVDOC)                                             \
{ "attn_tree_decode_h256_gqa6_" NM, "attn_paged_tree", "attn",                                    \
  "paged causal attention over a tree verify, split-KV",                                          \
  "head_dim 256, 6 queries per kv head, paged block 16, q_len <= 16",                             \
  "bf16 query, " KVDOC ", i32 parents, bf16 out, f16 partials",                                   \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,                                                        \
  ROW(CONS), ROW(tAttnSplit), nullptr,                                                            \
  nullptr, nullptr, FN, SCR,                                                                      \
  nullptr, nullptr,                                                                               \
  nullptr },
R4D_TREE_H256G6_ROW("i8", cAttnTreeDecodeI8, r4d_rad_attn_tree_decode_h256_i8,
                    r4d_rad_attn_decode_h256_i8_scratch,
                    "i8 kv cache (int8 K and V, one f16 scale each per token and head)")
R4D_TREE_H256G6_ROW("bf16kv", cAttnTreeDecodeBf16, r4d_rad_attn_tree_decode_h256_bf16,
                    r4d_rad_attn_decode_h256_scratch, "bf16 kv cache")
#undef R4D_TREE_H256G6_ROW
ROW_DEV("attn_decode_h128_gqa4_i8", "attn_paged", "attn",
    "paged causal attention with a sliding window, split-KV (decode / draft block)",
    "head_dim 128, 4 queries per kv head, paged block 16, q_len*gqa <= 64, window taken from the launch argument (0 = full attention)",
    D_1,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH128I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h128_i8, r4d_rad_attn_decode_h128_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h128_gqa4_bf16kv", "attn_paged", "attn",
    "paged causal attention with a sliding window, split-KV (decode / draft block)",
    "head_dim 128, 4 queries per kv head, paged block 16, q_len*gqa <= 64, window taken from the launch argument (0 = full attention)",
    D_7,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH128Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h128_bf16, r4d_rad_attn_decode_h128_scratch, nullptr, nullptr, r4d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa2_i8", "attn_paged", "attn",
    D_18,
    "head_dim 256, 2 queries per kv head, paged block 16, varlen, window taken from the launch argument (0 = full attention)",
    D_2,
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH256Gqa2I8, r4d_rad_attn_prefill_h256_gqa2_i8, r4d_rad_attn_prefill_h256_gqa2_i8_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa2_bf16kv", "attn_paged", "attn",
    D_18,
    "head_dim 256, 2 queries per kv head, paged block 16, varlen, window taken from the launch argument (0 = full attention)",
    "bf16 query, bf16 kv cache, bf16 out",
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH256Gqa2Bf16, r4d_rad_attn_prefill_h256_gqa2_bf16, r4d_rad_attn_prefill_h256_gqa2_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa1_bf16kv", "attn_paged", "attn",
    "paged causal or full attention, query-tiled (prefill / chunked prefill)",
    "head_dim 256, 1 query per kv head (plain MHA), paged block 16, varlen, causal or not, 0 = full attention",
    "bf16 query, bf16 kv cache, bf16 out",
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH256G1Bf16, r4d_rad_attn_prefill_h256_gqa1_bf16, r4d_rad_attn_prefill_h256_gqa1_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT),

ROW_DEV("attn_decode_h256_gqa2_i8", "attn_paged", "attn",
    D_20,
    D_11,
    D_1,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH256Gqa2I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h256_gqa2_i8, r4d_rad_attn_decode_h256_gqa2_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h256_gqa2_bf16kv", "attn_paged", "attn",
    D_20,
    D_11,
    D_7,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH256Gqa2Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h256_gqa2_bf16, r4d_rad_attn_decode_h256_gqa2_scratch, nullptr, nullptr, r4d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa2w_i8", "attn_paged", "attn",
    D_18,
    "head_dim 128, 2 queries per kv head, paged block 16, varlen, window >= 1 from the launch argument",
    D_2,
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH128Gqa2wI8, r4d_rad_attn_prefill_h128_gqa2w_i8, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa2w_bf16kv", "attn_paged", "attn",
    D_18,
    "head_dim 128, 2 queries per kv head, paged block 16, varlen, window >= 1 from the launch argument",
    "bf16 query, bf16 kv cache, bf16 out",
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH128Gqa2wBf16, r4d_rad_attn_prefill_h128_gqa2w_bf16, nullptr, nullptr, nullptr, r4d_shape_attn_paged),

ROW_DEV("attn_decode_h128_gqa2w_i8", "attn_paged", "attn",
    D_20,
    "head_dim 128, 2 queries per kv head, paged block 16, q_len*gqa <= 64, window >= 1 from the launch argument",
    D_1,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH128Gqa2wI8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h128_gqa2w_i8, r4d_rad_attn_decode_h128_gqa2w_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h128_gqa2w_bf16kv", "attn_paged", "attn",
    D_20,
    "head_dim 128, 2 queries per kv head, paged block 16, q_len*gqa <= 64, window >= 1 from the launch argument",
    D_7,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH128Gqa2wBf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h128_gqa2w_bf16, r4d_rad_attn_decode_h128_gqa2w_scratch, nullptr, nullptr, r4d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa8w_i8", "attn_paged", "attn",
    D_18,
    "head_dim 128, 8 queries per kv head, paged block 16, varlen, window >= 1 from the launch argument",
    D_2,
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH128Gqa8wI8, r4d_rad_attn_prefill_h128_gqa8w_i8, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa8w_bf16kv", "attn_paged", "attn",
    D_18,
    "head_dim 128, 8 queries per kv head, paged block 16, varlen, window >= 1 from the launch argument",
    "bf16 query, bf16 kv cache, bf16 out",
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH128Gqa8wBf16, r4d_rad_attn_prefill_h128_gqa8w_bf16, nullptr, nullptr, nullptr, r4d_shape_attn_paged),

ROW_DEV("attn_decode_h128_gqa8w_i8", "attn_paged", "attn",
    D_20,
    "head_dim 128, 8 queries per kv head, paged block 16, q_len*gqa <= 128, window >= 1 from the launch argument",
    D_1,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH128Gqa8wI8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h128_gqa8w_i8, r4d_rad_attn_decode_h128_gqa8w_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h128_gqa8w_bf16kv", "attn_paged", "attn",
    D_20,
    "head_dim 128, 8 queries per kv head, paged block 16, q_len*gqa <= 128, window >= 1 from the launch argument",
    D_7,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH128Gqa8wBf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h128_gqa8w_bf16, r4d_rad_attn_decode_h128_gqa8w_scratch, nullptr, nullptr, r4d_shape_attn_paged),

ROW_DEV("attn_decode_h128_gqa16w_i8", "attn_paged", "attn",
    D_20,
    "head_dim 128, 16 queries per kv head, paged block 16, q_len*gqa <= 256, window >= 1 from the launch argument",
    D_1,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH128Gqa16wI8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h128_gqa16w_i8, r4d_rad_attn_decode_h128_gqa16w_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h128_gqa16w_bf16kv", "attn_paged", "attn",
    D_20,
    "head_dim 128, 16 queries per kv head, paged block 16, q_len*gqa <= 256, window >= 1 from the launch argument",
    D_7,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH128Gqa16wBf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h128_gqa16w_bf16, r4d_rad_attn_decode_h128_gqa16w_scratch, nullptr, nullptr, r4d_shape_attn_paged),

{ "attn_prefill_h128_gqa3_i8", "attn_paged", "attn",
  "paged causal attention (full or sliding window), query-tiled (prefill / chunked prefill)",
  "head_dim 128, 3 queries per kv head, paged block 16, varlen, window >= 0",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH128Gqa3I8), NOTUNE,
  nullptr, nullptr, r4d_rad_attn_prefill_h128_gqa3_i8, nullptr, nullptr, nullptr,
  nullptr },

{ "attn_prefill_h128_gqa3_bf16kv", "attn_paged", "attn",
  "paged causal attention (full or sliding window), query-tiled (prefill / chunked prefill)",
  "head_dim 128, 3 queries per kv head, paged block 16, varlen, window >= 0",
  "bf16 query, bf16 kv cache, bf16 out",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH128Gqa3Bf16), NOTUNE,
  nullptr, nullptr, r4d_rad_attn_prefill_h128_gqa3_bf16, nullptr, nullptr, nullptr,
  r4d_shape_attn_paged },

{ "attn_decode_h128_gqa3_i8", "attn_paged", "attn",
  "paged attention (full or sliding window), split-KV (decode / verify)",
  "head_dim 128, 3 queries per kv head, paged block 16, q_len*gqa <= 64, window >= 0",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128Gqa3I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_h128_gqa3_i8, r4d_rad_attn_decode_h128_gqa3_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_h128_gqa3_bf16kv", "attn_paged", "attn",
  "paged attention (full or sliding window), split-KV (decode / verify)",
  "head_dim 128, 3 queries per kv head, paged block 16, q_len*gqa <= 64, window >= 0",
  "bf16 query, bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128Gqa3Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_h128_gqa3_bf16, r4d_rad_attn_decode_h128_gqa3_scratch,
  nullptr, nullptr,
  r4d_shape_attn_paged },

{ "attn_prefill_h128_gqa4w_i8", "attn_paged", "attn",
  "paged causal attention with a sliding window, query-tiled (prefill / chunked prefill)",
  "head_dim 128, 4 queries per kv head, paged block 16, varlen, window >= 1 from the launch argument",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH128Gqa4wI8), NOTUNE,
  nullptr, nullptr, r4d_rad_attn_prefill_h128_gqa4w_i8, nullptr, nullptr, nullptr,
  nullptr },

{ "attn_prefill_h128_gqa4w_bf16kv", "attn_paged", "attn",
  "paged causal attention with a sliding window, query-tiled (prefill / chunked prefill)",
  "head_dim 128, 4 queries per kv head, paged block 16, varlen, window >= 1 from the launch argument",
  "bf16 query, bf16 kv cache, bf16 out",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH128Gqa4wBf16), NOTUNE,
  nullptr, nullptr, r4d_rad_attn_prefill_h128_gqa4w_bf16, nullptr, nullptr, nullptr,
  r4d_shape_attn_paged },

{ "attn_decode_h128_gqa4w_i8", "attn_paged", "attn",
  "paged causal attention with a sliding window, split-KV (decode / verify)",
  "head_dim 128, 4 queries per kv head, paged block 16, q_len*gqa <= 64, window >= 1 from the "
  "launch argument",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128Gqa4wI8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_h128_gqa4w_i8, r4d_rad_attn_decode_h128_gqa4w_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_h128_gqa4w_bf16kv", "attn_paged", "attn",
  "paged causal attention with a sliding window, split-KV (decode / verify)",
  "head_dim 128, 4 queries per kv head, paged block 16, q_len*gqa <= 64, window >= 1 from the "
  "launch argument",
  "bf16 query, bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128Gqa4wBf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_h128_gqa4w_bf16, r4d_rad_attn_decode_h128_gqa4w_scratch,
  nullptr, nullptr,
  r4d_shape_attn_paged },

ROW_DEV_NOTUNE("attn_prefill_h128_gqa9w_i8", "attn_paged", "attn",
    D_0,
    "head_dim 128, 9 queries per kv head, paged block 16, varlen, window >= 1",
    D_2,
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH128Gqa9wI8, r4d_rad_attn_prefill_h128_gqa9w_i8, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa9w_bf16kv", "attn_paged", "attn",
    D_0,
    "head_dim 128, 9 queries per kv head, paged block 16, varlen, window >= 1",
    "bf16 query, bf16 kv cache, bf16 out",
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH128Gqa9wBf16, r4d_rad_attn_prefill_h128_gqa9w_bf16, nullptr, nullptr, nullptr, r4d_shape_attn_paged),

ROW_DEV("attn_decode_h128_gqa9w_i8", "attn_paged", "attn",
    D_16,
    "head_dim 128, 9 queries per kv head, paged block 16, q_len*gqa <= 128, window >= 1",
    D_1,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH128Gqa9wI8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h128_gqa9w_i8, r4d_rad_attn_decode_h128_gqa9w_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h128_gqa9w_bf16kv", "attn_paged", "attn",
    D_16,
    "head_dim 128, 9 queries per kv head, paged block 16, q_len*gqa <= 128, window >= 1",
    D_7,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH128Gqa9wBf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h128_gqa9w_bf16, r4d_rad_attn_decode_h128_gqa9w_scratch, nullptr, nullptr, r4d_shape_attn_paged),

/* The same decode under attn_paged_qrow, reading q at its own row pitch: Gemma 4 31B's sliding
 * layers read q in the fused q|k|v row. It outranks the windowed qrow rows (R4D_PRIO_ONLY) in its
 * band, as attn_paged's does, since it takes 0.26-0.71 of their time there; above q_len 32 the
 * windowed kernel serves the op alone. No opd_shape, as for every qrow row: libref has none. */
ROW_DEV("attn_qrow_decode_h256_gqa2_i8", "attn_paged_qrow", "attn",
    "paged attention reading q at its own row pitch, sliding window, split-KV (decode / verify)",
    D_11,
    "bf16 query (any row pitch, a multiple of 4), i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH256Gqa2I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_qrow_decode_h256_gqa2_i8, r4d_rad_attn_qrow_decode_h256_gqa2_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_qrow_decode_h256_gqa2_bf16kv", "attn_paged_qrow", "attn",
    "paged attention reading q at its own row pitch, sliding window, split-KV (decode / verify)",
    D_11,
    "bf16 query (any row pitch, a multiple of 4), bf16 kv cache, bf16 out, f16 partials",
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH256Gqa2Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_qrow_decode_h256_gqa2_bf16, r4d_rad_attn_qrow_decode_h256_gqa2_scratch, nullptr, nullptr, nullptr),

/* The same under attn_paged_qrow_tree: a tree verify's mask (O_TREE instances), causal only. */
ROW_DEV("attn_qrow_tree_decode_h256_gqa2_i8", "attn_paged_qrow_tree", "attn",
    "paged attention over a tree verify, q at its own row pitch, sliding window, split-KV",
    "head_dim 256, 2 queries per kv head, paged block 16, q_len*gqa <= 64, causal",
    "bf16 query (any row pitch, a multiple of 4), i8 kv cache (int8 K and V, one f16 scale each per token and head), i32 parents, bf16 out, f16 partials",
    R4D_PRIO_ATTN_DECODE, cAttnTreeDecodeH256Gqa2I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_qrow_tree_decode_h256_gqa2_i8, r4d_rad_attn_qrow_decode_h256_gqa2_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_qrow_tree_decode_h256_gqa2_bf16kv", "attn_paged_qrow_tree", "attn",
    "paged attention over a tree verify, q at its own row pitch, sliding window, split-KV",
    "head_dim 256, 2 queries per kv head, paged block 16, q_len*gqa <= 64, causal",
    "bf16 query (any row pitch, a multiple of 4), bf16 kv cache, i32 parents, bf16 out, f16 partials",
    R4D_PRIO_ATTN_DECODE, cAttnTreeDecodeH256Gqa2Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_qrow_tree_decode_h256_gqa2_bf16, r4d_rad_attn_qrow_decode_h256_gqa2_scratch, nullptr, nullptr, nullptr),

/* Head_dim 128 at gqa 8 under attn_paged_qrow (cAttnQrowH128G8I8 says why). */
ROW_DEV("attn_qrow_h128_gqa8_i8", "attn_paged_qrow", "attn",
    "paged attention, any window, causal or not, split-KV (draft block); q at any row pitch",
    "head_dim 128, 8 queries per kv head as two groups of 4 a kv head, paged block 16, q_len <= 16",
    "bf16 query (any row pitch, a multiple of 4), i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
    R4D_PRIO_ATTN_DECODE, cAttnQrowH128G8I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_qrow_h128_gqa8_i8, r4d_rad_attn_qrow_h128_gqa8_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_qrow_h128_gqa8_bf16kv", "attn_paged_qrow", "attn",
    "paged attention, any window, causal or not, split-KV (draft block); q at any row pitch",
    "head_dim 128, 8 queries per kv head as two groups of 4 a kv head, paged block 16, q_len <= 16",
    "bf16 query (any row pitch, a multiple of 4), bf16 kv cache, bf16 out, f16 partials",
    R4D_PRIO_ATTN_DECODE, cAttnQrowH128G8Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_qrow_h128_gqa8_bf16, r4d_rad_attn_qrow_h128_gqa8_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa1_i8", "attn_paged", "attn",
    D_0,
    "head_dim 128, 1 query per kv head (plain MHA), paged block 16, varlen",
    D_2,
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH128G1I8, r4d_rad_attn_prefill_h128_gqa1_i8, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa1_bf16kv", "attn_paged", "attn",
    D_0,
    "head_dim 128, 1 query per kv head (plain MHA), paged block 16, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH128G1Bf16, r4d_rad_attn_prefill_h128_gqa1_bf16, nullptr, nullptr, nullptr, r4d_shape_attn_paged),

ROW_DEV("attn_decode_h128_gqa1_i8", "attn_paged", "attn",
    D_16,
    "head_dim 128, 1 query per kv head (plain MHA), paged block 16, q_len <= 64, no window",
    D_1,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH128G1I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h128_gqa1_i8, r4d_rad_attn_decode_h128_gqa1_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h128_gqa1_bf16kv", "attn_paged", "attn",
    D_16,
    "head_dim 128, 1 query per kv head (plain MHA), paged block 16, q_len <= 64, no window",
    D_7,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH128G1Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h128_gqa1_bf16, r4d_rad_attn_decode_h128_gqa1_scratch, nullptr, nullptr, r4d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa8_bf16kv", "attn_paged", "attn",
    D_0,
    "head_dim 256, 8 queries per kv head, paged block 16, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH256G8Bf16, r4d_rad_attn_prefill_h256_gqa8_bf16, r4d_rad_attn_prefill_h256_gqa8_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT),

ROW_DEV("attn_decode_h256_gqa8_bf16kv", "attn_paged", "attn",
    D_3,
    "head_dim 256, 8 queries per kv head, paged block 16, q_len*gqa <= 64, no window",
    D_7,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH256G8Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h256_gqa8_bf16, r4d_rad_attn_decode_h256_gqa8_scratch, nullptr, nullptr, r4d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa4_i8", "attn_paged", "attn",
    D_0,
    "head_dim 256, 4 queries per kv head, paged block 16, varlen",
    D_2,
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH256G4I8, r4d_rad_attn_prefill_h256_gqa4_i8, r4d_rad_attn_prefill_h256_gqa4_i8_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa4_bf16kv", "attn_paged", "attn",
    D_0,
    "head_dim 256, 4 queries per kv head, paged block 16, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH256G4Bf16, r4d_rad_attn_prefill_h256_gqa4_bf16, r4d_rad_attn_prefill_h256_gqa4_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT),

ROW_DEV("attn_decode_h256_gqa4_i8", "attn_paged", "attn",
    D_3,
    "head_dim 256, 4 queries per kv head, paged block 16, q_len*gqa <= 64, no window",
    D_1,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH256G4I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h256_gqa4_i8, r4d_rad_attn_decode_h256_gqa4_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h256_gqa4_bf16kv", "attn_paged", "attn",
    D_3,
    "head_dim 256, 4 queries per kv head, paged block 16, q_len*gqa <= 64, no window",
    D_7,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH256G4Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h256_gqa4_bf16, r4d_rad_attn_decode_h256_gqa4_scratch, nullptr, nullptr, r4d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h64_gqa4_i8", "attn_paged", "attn",
    D_0,
    "head_dim 64, 4 queries per kv head, paged block 16, varlen",
    D_2,
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH64G4I8, r4d_rad_attn_prefill_h64_gqa4_i8, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h64_gqa4_bf16kv", "attn_paged", "attn",
    D_0,
    "head_dim 64, 4 queries per kv head, paged block 16, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH64G4Bf16, r4d_rad_attn_prefill_h64_gqa4_bf16, nullptr, nullptr, nullptr, r4d_shape_attn_paged),

/* The windowed kernels (r4d_attn_paged_window.hip), under attn_paged and, with the same launches
 * and constraints, under attn_paged_qrow. The qrow rows have no opd_shape: libref has no row for
 * that op, and tests/r4d_emu's attention cases already take q as a pitched slice. */
#define R4D_WIN_ROW(HD, G, KVN, KVS, C, KVDOC)                                                    \
{ "attn_window_h" #HD "_gqa" #G "_" #KVN, "attn_paged", "attn",                                   \
  "paged attention, any window, causal or not; split-KV with a merge where tiles are few",        \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query, " KVDOC " kv cache, bf16 out, f32 partials",                                        \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_WINDOW,                                                         \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r4d_rad_attn_window_h##HD##_gqa##G##_##KVS,                                   \
  r4d_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr,                                                                                \
  r4d_shape_attn_paged },                                                                          \
{ "attn_qrow_h" #HD "_gqa" #G "_" #KVN, "attn_paged_qrow", "attn",                                \
  "paged attention reading q at its own row pitch, any window, causal or not",                    \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query (any row pitch), " KVDOC " kv cache, bf16 out, f32 partials",                        \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,                                                                \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r4d_rad_attn_window_h##HD##_gqa##G##_##KVS,                                   \
  r4d_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr, nullptr },
#define R4D_WIN_PAIR(HD, GQ)                                                                       \
    R4D_WIN_ROW(HD, GQ, bf16kv, bf16, cWinH##HD##G##GQ##Bf16, "bf16")                              \
    R4D_WIN_ROW(HD, GQ, i8kv, i8, cWinH##HD##G##GQ##I8, "int8 (an f16 scale of K and of V per token and head)")
R4D_WIN_PAIR(64, 7)     /* Ming-3.0-tts's Qwen2 stacks: 14 query heads over 2, full and windowed */
R4D_WIN_PAIR(128, 1) R4D_WIN_PAIR(128, 4)
R4D_WIN_PAIR(128, 16)   /* Muse Glimmer's 32/2-head sliding layers */
R4D_WIN_PAIR(256, 1) R4D_WIN_PAIR(256, 2) R4D_WIN_PAIR(256, 4) R4D_WIN_PAIR(256, 8)
R4D_WIN_PAIR(512, 1) R4D_WIN_PAIR(512, 2) R4D_WIN_PAIR(512, 4) R4D_WIN_PAIR(512, 8)
R4D_WIN_PAIR(512, 16)
#undef R4D_WIN_PAIR
#undef R4D_WIN_ROW
/* attn_paged_sink: the windowed kernels with the sink folded in (LiLiCorr's drafter, h128 at gqa 16
 * to TP 2, gqa 8 at TP 4). */
#define R4D_WINSINK_ROW(HD, G, KVN, KVS, C, KVDOC)                                                \
{ "attn_window_sink_h" #HD "_gqa" #G "_" #KVN, "attn_paged_sink", "attn",                         \
  "paged attention with a sink logit a head, any window, causal or not; split-KV with a merge",   \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query, " KVDOC " kv cache, f32 sinks, bf16 out, f32 partials",                             \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,                                                                \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r4d_rad_attn_window_sink_h##HD##_gqa##G##_##KVS,                              \
  r4d_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr,                                                                                \
  r4d_shape_attn_paged_sink },
R4D_WINSINK_ROW(64, 8, bf16kv, bf16, cWinH64G8Bf16, "bf16")
R4D_WINSINK_ROW(64, 8, i8kv, i8, cWinH64G8I8, "int8 (an f16 scale of K and of V per token and head)")
R4D_WINSINK_ROW(128, 8, bf16kv, bf16, cWinH128G8Bf16, "bf16")
R4D_WINSINK_ROW(128, 8, i8kv, i8, cWinH128G8I8, "int8 (an f16 scale of K and of V per token and head)")
R4D_WINSINK_ROW(128, 16, bf16kv, bf16, cWinH128G16Bf16, "bf16")
R4D_WINSINK_ROW(128, 16, i8kv, i8, cWinH128G16I8, "int8 (an f16 scale of K and of V per token and head)")
#undef R4D_WINSINK_ROW

/* attn_paged_rel (Inkling 2's attention, r4d_attn_rel.hip): head_dim 128 at gqa 1, 2, 3, 4 and 8,
 * bf16 or int8 cache, any window (0 is full) and causal or not. One plain kernel serves every
 * q_len and gqa, so each geometry's row shares its launch and differs only in its constraints. */
#define R4D_REL_ROW(G, KVN, KVS, C, KVDOC)                                                         \
{ "attn_rel_h128_gqa" #G "_" #KVN, "attn_paged_rel", "attn",                                       \
  "paged attention with a relative-position bias and a sink logit per row; a workgroup a (row, "  \
  "head) pair, one thread a dimension",                                                            \
  "head_dim 128, " #G " queries per kv head, paged block 16, any q_len, varlen, any window",       \
  "bf16 query, bf16 r, rel_proj and sinks, " KVDOC " kv cache, bf16 out, f32 math",               \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,                                                                \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r4d_rad_attn_rel_h128_##KVS, r4d_rad_attn_rel_scratch, nullptr, nullptr,     \
  r4d_shape_attn_paged_rel, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },
R4D_REL_ROW(1, bf16kv, bf16kv, cRelG1Bf16, "bf16")
R4D_REL_ROW(1, i8kv, i8kv, cRelG1I8, "int8 (an f16 scale of K and of V per token and head)")
R4D_REL_ROW(2, bf16kv, bf16kv, cRelG2Bf16, "bf16")
R4D_REL_ROW(2, i8kv, i8kv, cRelG2I8, "int8 (an f16 scale of K and of V per token and head)")
R4D_REL_ROW(3, bf16kv_short, bf16kv, cRelG3ShortBf16, "bf16")
R4D_REL_ROW(3, i8kv_short, i8kv, cRelG3ShortI8, "int8 (an f16 scale of K and of V per token and head)")
R4D_REL_ROW(3, bf16kv, bf16kv, cRelG3Bf16, "bf16")
R4D_REL_ROW(3, i8kv, i8kv, cRelG3I8, "int8 (an f16 scale of K and of V per token and head)")
R4D_REL_ROW(4, bf16kv, bf16kv, cRelG4Bf16, "bf16")
R4D_REL_ROW(4, i8kv, i8kv, cRelG4I8, "int8 (an f16 scale of K and of V per token and head)")
R4D_REL_ROW(8, bf16kv, bf16kv, cRelG8Bf16, "bf16")
R4D_REL_ROW(8, i8kv, i8kv, cRelG8I8, "int8 (an f16 scale of K and of V per token and head)")
#undef R4D_REL_ROW

/* DSpark's shared-anchor mask is intentionally a distinct op/kernel family, not an accepted
 * `window` variation of attn_paged's per-query visibility. Its base/upper key bounds are tied to
 * the sequence's first query row. */
#define R4D_ANCHOR_ROW(HD, G, KVN, KVS, C, KVDOC)                                                 \
{ "attn_anchor_window_h" #HD "_gqa" #G "_" #KVN, "attn_paged_anchor_window", "attn",          \
  "paged attention with the first query row as the shared sliding-window anchor",                \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",           \
  "bf16 query, " KVDOC " kv cache, bf16 out, f32 partials",                                      \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_WINDOW,                                                         \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r4d_rad_attn_anchor_window_h##HD##_gqa##G##_##KVS,                            \
  r4d_rad_attn_window_h##HD##_scratch, nullptr, nullptr, r4d_shape_attn_paged },
#define R4D_ANCHOR_PAIR(HD, GQ)                                                                   \
    R4D_ANCHOR_ROW(HD, GQ, bf16kv, bf16kv, cAnchorH##HD##G##GQ##Bf16, "bf16")                     \
    R4D_ANCHOR_ROW(HD, GQ, i8kv, i8kv, cAnchorH##HD##G##GQ##I8, "int8 (an f16 scale of K and of V per token and head)")
R4D_ANCHOR_PAIR(128, 1) R4D_ANCHOR_PAIR(128, 3)
R4D_ANCHOR_PAIR(256, 1) R4D_ANCHOR_PAIR(256, 2) R4D_ANCHOR_PAIR(256, 4) R4D_ANCHOR_PAIR(256, 8)
R4D_ANCHOR_PAIR(512, 1) R4D_ANCHOR_PAIR(512, 2) R4D_ANCHOR_PAIR(512, 4) R4D_ANCHOR_PAIR(512, 8)
#undef R4D_ANCHOR_PAIR
#undef R4D_ANCHOR_ROW
/* ...and the same kernels under attn_paged_ahead and attn_paged_qrow_ahead, where the window
 * bounds the keys behind only. */
#define R4D_WIN_AHEAD_ROW(HD, G, KVN, KVS, C, KVDOC)                                              \
{ "attn_ahead_h" #HD "_gqa" #G "_" #KVN, "attn_paged_ahead", "attn",                              \
  "paged attention, non-causal, a window over the keys behind only",                             \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query, " KVDOC " kv cache, bf16 out, f32 partials",                                        \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,                                                                \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r4d_rad_attn_window_ahead_h##HD##_gqa##G##_##KVS,                             \
  r4d_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr, nullptr },                                                                     \
{ "attn_qrow_ahead_h" #HD "_gqa" #G "_" #KVN, "attn_paged_qrow_ahead", "attn",                    \
  "paged attention reading q at its own row pitch, non-causal, a window over the keys behind only", \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query (any row pitch), " KVDOC " kv cache, bf16 out, f32 partials",                        \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,                                                                \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r4d_rad_attn_window_ahead_h##HD##_gqa##G##_##KVS,                             \
  r4d_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr, nullptr },
#define R4D_WIN_AHEAD_PAIR(HD, GQ)                                                                 \
    R4D_WIN_AHEAD_ROW(HD, GQ, bf16kv, bf16, cWinAheadH##HD##G##GQ##Bf16, "bf16")                   \
    R4D_WIN_AHEAD_ROW(HD, GQ, i8kv, i8, cWinAheadH##HD##G##GQ##I8, "int8 (an f16 scale of K and of V per token and head)")
R4D_WIN_AHEAD_PAIR(256, 1) R4D_WIN_AHEAD_PAIR(256, 2) R4D_WIN_AHEAD_PAIR(256, 4)
R4D_WIN_AHEAD_PAIR(256, 8)
#undef R4D_WIN_AHEAD_PAIR
#undef R4D_WIN_AHEAD_ROW

/* ...and under attn_paged_qrow_tree, the scalar kernel with a tree verify's mask (the launch
 * refuses a non-causal one and never takes the WMMA kernel). */
#define R4D_WIN_TREE_ROW(HD, G, KVN, KVS, C, KVDOC)                                               \
{ "attn_qrow_tree_h" #HD "_gqa" #G "_" #KVN, "attn_paged_qrow_tree", "attn",                      \
  "paged attention over a tree verify, q at its own row pitch, any window, causal",               \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query (any row pitch), " KVDOC " kv cache, i32 parents, bf16 out, f32 partials",          \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,                                                                \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r4d_rad_attn_window_tree_h##HD##_gqa##G##_##KVS,                              \
  r4d_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr, nullptr },
#define R4D_WIN_TREE_PAIR(HD, GQ)                                                                  \
    R4D_WIN_TREE_ROW(HD, GQ, bf16kv, bf16, cWinH##HD##G##GQ##Bf16, "bf16")                         \
    R4D_WIN_TREE_ROW(HD, GQ, i8kv, i8, cWinH##HD##G##GQ##I8, "int8 (an f16 scale of K and of V per token and head)")
R4D_WIN_TREE_PAIR(256, 1) R4D_WIN_TREE_PAIR(256, 2) R4D_WIN_TREE_PAIR(256, 4)
R4D_WIN_TREE_PAIR(256, 8) R4D_WIN_TREE_PAIR(512, 1) R4D_WIN_TREE_PAIR(512, 2)
R4D_WIN_TREE_PAIR(512, 4) R4D_WIN_TREE_PAIR(512, 8)
#undef R4D_WIN_TREE_PAIR
#undef R4D_WIN_TREE_ROW

ROW_DEV_NOTUNE("attn_prefill_h256_gqa12_bf16kv", "attn_paged", "attn",
    D_0,
    "head_dim 256, 12 queries per kv head, paged block 4, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH256G12Bf16, r4d_rad_attn_prefill_h256_gqa12_bf16, r4d_rad_attn_prefill_h256_gqa12_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT),

ROW_DEV("attn_decode_h256_gqa12_bf16kv", "attn_paged", "attn",
    D_3,
    "head_dim 256, 12 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
    D_7,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH256G12Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h256_gqa12_bf16, r4d_rad_attn_decode_h256_gqa12_scratch, nullptr, nullptr, r4d_shape_attn_paged),

/* The bf16 cache's decode with gate_quant_fp8 in the merge, as the fp8 cache's row above. */
ROW_DEV("attn_decode_gq_h256_gqa12_bf16kv", "attn_paged_gate_quant", "attn",
    D_15,
    "attn_decode_h256_gqa12_bf16kv's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, bf16 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    R4D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G12Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_gq_h256_gqa12_bf16, r4d_rad_attn_decode_h256_gqa12_scratch, nullptr, nullptr, r4d_shape_attn_paged_gate_quant, nullptr, r4d_fuse_attn_paged_gate_quant),

/* attn_decode_gq_h256_gqa12_bf16kv's dispatch with gate_had_quant_i8g as the merge's epilogue. */
ROW_DEV("attn_decode_ghq_h256_gqa12_bf16kv", "attn_paged_gate_had_quant", "attn",
    D_13,
    "attn_decode_gq_h256_gqa12_bf16kv's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, bf16 kv cache, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    R4D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G12Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_ghq_h256_gqa12_bf16, r4d_rad_attn_decode_h256_gqa12_scratch, nullptr, nullptr, nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant),

/* The TP4 leg of Flash-Next's sparse attention: the gqa12 rows' kernels at the ratio a four-rank
 * world hands a rank (see cAttnPrefillH256G6Bs4Bf16). `gqa` is per rank, so world 2 resolves only
 * the gqa12 rows and world 4 only these. */

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_bs4_bf16kv", "attn_paged", "attn",
    D_0,
    "head_dim 256, 6 queries per kv head, paged block 4, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH256G6Bs4Bf16, r4d_rad_attn_prefill_h256_gqa6_bf16, r4d_rad_attn_prefill_h256_gqa6_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT),

ROW_DEV("attn_decode_h256_gqa6_bs4_bf16kv", "attn_paged", "attn",
    D_3,
    "head_dim 256, 6 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
    D_7,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH256G6Bs4Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h256_gqa6_bf16, r4d_rad_attn_decode_h256_gqa6_scratch, nullptr, nullptr, r4d_shape_attn_paged),

/* The TP4 leg's sparse decode with the gate and quantiser in the merge, as the gqa12 pair above. */

ROW_DEV("attn_decode_gq_h256_gqa6_bs4_bf16kv", "attn_paged_gate_quant", "attn",
    D_15,
    "attn_decode_h256_gqa6_bs4_bf16kv's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, bf16 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    R4D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G6Bs4Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_gq_h256_gqa6_bf16, r4d_rad_attn_decode_h256_gqa6_scratch, nullptr, nullptr, r4d_shape_attn_paged_gate_quant, nullptr, r4d_fuse_attn_paged_gate_quant),

/* attn_decode_gq_h256_gqa6_bs4_bf16kv's dispatch with gate_had_quant_i8g as the merge's epilogue. */
ROW_DEV("attn_decode_ghq_h256_gqa6_bs4_bf16kv", "attn_paged_gate_had_quant", "attn",
    D_13,
    "attn_decode_gq_h256_gqa6_bs4_bf16kv's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, bf16 kv cache, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    R4D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G6Bs4Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_ghq_h256_gqa6_bf16, r4d_rad_attn_decode_h256_gqa6_scratch, nullptr, nullptr, nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant),

/* The int8 cache on Flash-Next's QSA layers (gqa12 at one and two ranks, gqa6 with 4-token pages
 * at four) and at gqa 8: a token's row is 516 bytes (abi/rad_builder.h). */
ROW_DEV_NOTUNE("attn_prefill_h256_gqa12_i8", "attn_paged", "attn",
    D_0,
    "head_dim 256, 12 queries per kv head, paged block 4, varlen",
    D_2,
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH256G12I8, r4d_rad_attn_prefill_h256_gqa12_i8, r4d_rad_attn_prefill_h256_gqa12_i8_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT),

ROW_DEV("attn_decode_h256_gqa12_i8", "attn_paged", "attn",
    D_3,
    "head_dim 256, 12 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
    D_1,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH256G12I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h256_gqa12_i8, r4d_rad_attn_decode_h256_gqa12_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_gq_h256_gqa12_i8", "attn_paged_gate_quant", "attn",
    D_15,
    "attn_decode_h256_gqa12_i8's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    D_17,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G12I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_gq_h256_gqa12_i8, r4d_rad_attn_decode_h256_gqa12_i8_scratch, nullptr, nullptr, nullptr, nullptr, r4d_fuse_attn_paged_gate_quant),

/* attn_decode_gq_h256_gqa12_i8's dispatch with gate_had_quant_i8g as the merge's epilogue. */
ROW_DEV("attn_decode_ghq_h256_gqa12_i8", "attn_paged_gate_had_quant", "attn",
    D_13,
    "attn_decode_gq_h256_gqa12_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    D_12,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G12I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_ghq_h256_gqa12_i8, r4d_rad_attn_decode_h256_gqa12_i8_scratch, nullptr, nullptr, nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_bs4_i8", "attn_paged", "attn",
    D_0,
    "head_dim 256, 6 queries per kv head, paged block 4, varlen",
    D_2,
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH256G6Bs4I8, r4d_rad_attn_prefill_h256_gqa6_i8, r4d_rad_attn_prefill_h256_gqa6_i8_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT),

ROW_DEV("attn_decode_h256_gqa6_bs4_i8", "attn_paged", "attn",
    D_3,
    "head_dim 256, 6 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
    D_1,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH256G6Bs4I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h256_gqa6_i8, r4d_rad_attn_decode_h256_gqa6_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_gq_h256_gqa6_bs4_i8", "attn_paged_gate_quant", "attn",
    D_15,
    "attn_decode_h256_gqa6_bs4_i8's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    D_17,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G6Bs4I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_gq_h256_gqa6_i8, r4d_rad_attn_decode_h256_gqa6_i8_scratch, nullptr, nullptr, nullptr, nullptr, r4d_fuse_attn_paged_gate_quant),

/* attn_decode_gq_h256_gqa6_bs4_i8's dispatch with gate_had_quant_i8g as the merge's epilogue. */
ROW_DEV("attn_decode_ghq_h256_gqa6_bs4_i8", "attn_paged_gate_had_quant", "attn",
    D_13,
    "attn_decode_gq_h256_gqa6_bs4_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    D_12,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G6Bs4I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_ghq_h256_gqa6_i8, r4d_rad_attn_decode_h256_gqa6_i8_scratch, nullptr, nullptr, nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant),

/* The rotated int4 and int6 caches (kv-cache-dtype i4r, i6r; abi/rad_kv_i4r.h) on Flash-Next's QSA
 * layers: a token's row is 260 and 388 bytes. The query is rotated once at load and the merge (or the
 * prefill's store) un-rotates each output row once, so q and out stay in the model's basis. */
#define R4D_ROT_ATTN_ROWS(tag, Tag, W)                                                            \
{ "attn_prefill_h256_gqa12_" #tag, "attn_paged", "attn",                                         \
  "paged causal attention, query-tiled (prefill / chunked prefill)",                             \
  "head_dim 256, 12 queries per kv head, paged block 4, varlen",                                 \
  "bf16 query (rotated at load), " #tag " kv cache (" W "-bit K and V rotated, one f16 scale "    \
  "each per token and head), bf16 out (un-rotated at the store)",                                \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL,                                                      \
  ROW(cAttnPrefillH256G12##Tag), NOTUNE,                                                         \
  nullptr, nullptr, r4d_rad_attn_prefill_h256_gqa12_##tag,                                       \
  r4d_rad_attn_prefill_h256_gqa12_##tag##_scratch,                                               \
  nullptr, nullptr,                                                                              \
  nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },                             \
                                                                                                 \
{ "attn_decode_h256_gqa12_" #tag, "attn_paged", "attn",                                          \
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",        \
  "head_dim 256, 12 queries per kv head, paged block 4, q_len*gqa <= 64, no window",             \
  "bf16 query (rotated at load), " #tag " kv cache, bf16 out (the merge un-rotates), f16 partials", \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,                                                       \
  ROW(cAttnDecodeH256G12##Tag), ROW(tAttnSplit), nullptr,                                        \
  nullptr, nullptr, r4d_rad_attn_decode_h256_gqa12_##tag,                                        \
  r4d_rad_attn_decode_h256_gqa12_##tag##_scratch,                                                \
  nullptr, nullptr,                                                                              \
  nullptr },                                                                                     \
                                                                                                 \
{ "attn_decode_gq_h256_gqa12_" #tag, "attn_paged_gate_quant", "attn",                            \
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",     \
  "attn_decode_h256_gqa12_" #tag "'s geometry; gate_quant_fp8 over the merged (token, head) "    \
  "rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte "  \
  "aligned",                                                                                     \
  "bf16 query, " #tag " kv cache, the merged row un-rotated before the gate, bf16 gated out, "   \
  "E4M3 codes with an f32 scale per 128 columns",                                                \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,                                                       \
  ROW(cAttnDecodeGqH256G12##Tag), ROW(tAttnSplit), nullptr,                                      \
  nullptr, nullptr, r4d_rad_attn_decode_gq_h256_gqa12_##tag,                                     \
  r4d_rad_attn_decode_h256_gqa12_##tag##_scratch,                                                \
  nullptr, nullptr,                                                                              \
  nullptr, nullptr, r4d_fuse_attn_paged_gate_quant },                                            \
                                                                                                 \
{ "attn_decode_ghq_h256_gqa12_" #tag, "attn_paged_gate_had_quant", "attn",                       \
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the "  \
  "merge",                                                                                       \
  "attn_decode_gq_h256_gqa12_" #tag "'s geometry; gate_had_quant_i8g over the merged (token, "   \
  "head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes "   \
  "8-byte aligned",                                                                              \
  "bf16 query, " #tag " kv cache, the merged row un-rotated before the gate, bf16 gated out, "   \
  "int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",                      \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,                                                       \
  ROW(cAttnDecodeGqH256G12##Tag), ROW(tAttnSplit), nullptr,                                      \
  nullptr, nullptr, r4d_rad_attn_decode_ghq_h256_gqa12_##tag,                                    \
  r4d_rad_attn_decode_h256_gqa12_##tag##_scratch,                                                \
  nullptr, nullptr,                                                                              \
  nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant },                                        \
                                                                                                 \
{ "attn_prefill_h256_gqa6_bs4_" #tag, "attn_paged", "attn",                                      \
  "paged causal attention, query-tiled (prefill / chunked prefill)",                             \
  "head_dim 256, 6 queries per kv head, paged block 4, varlen",                                  \
  "bf16 query (rotated at load), " #tag " kv cache (" W "-bit K and V rotated, one f16 scale "    \
  "each per token and head), bf16 out (un-rotated at the store)",                                \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL,                                                      \
  ROW(cAttnPrefillH256G6Bs4##Tag), NOTUNE,                                                       \
  nullptr, nullptr, r4d_rad_attn_prefill_h256_gqa6_##tag,                                        \
  r4d_rad_attn_prefill_h256_gqa6_##tag##_scratch,                                                \
  nullptr, nullptr,                                                                              \
  nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },                             \
                                                                                                 \
{ "attn_decode_h256_gqa6_bs4_" #tag, "attn_paged", "attn",                                       \
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",        \
  "head_dim 256, 6 queries per kv head, paged block 4, q_len*gqa <= 64, no window",              \
  "bf16 query (rotated at load), " #tag " kv cache, bf16 out (the merge un-rotates), f16 partials", \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,                                                       \
  ROW(cAttnDecodeH256G6Bs4##Tag), ROW(tAttnSplit), nullptr,                                      \
  nullptr, nullptr, r4d_rad_attn_decode_h256_gqa6_##tag,                                         \
  r4d_rad_attn_decode_h256_gqa6_##tag##_scratch,                                                 \
  nullptr, nullptr,                                                                              \
  nullptr },                                                                                     \
                                                                                                 \
{ "attn_decode_gq_h256_gqa6_bs4_" #tag, "attn_paged_gate_quant", "attn",                         \
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",     \
  "attn_decode_h256_gqa6_bs4_" #tag "'s geometry; gate_quant_fp8 over the merged (token, head) " \
  "rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte "  \
  "aligned",                                                                                     \
  "bf16 query, " #tag " kv cache, the merged row un-rotated before the gate, bf16 gated out, "   \
  "E4M3 codes with an f32 scale per 128 columns",                                                \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,                                                       \
  ROW(cAttnDecodeGqH256G6Bs4##Tag), ROW(tAttnSplit), nullptr,                                    \
  nullptr, nullptr, r4d_rad_attn_decode_gq_h256_gqa6_##tag,                                      \
  r4d_rad_attn_decode_h256_gqa6_##tag##_scratch,                                                 \
  nullptr, nullptr,                                                                              \
  nullptr, nullptr, r4d_fuse_attn_paged_gate_quant },                                            \
                                                                                                 \
{ "attn_decode_ghq_h256_gqa6_bs4_" #tag, "attn_paged_gate_had_quant", "attn",                    \
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the "  \
  "merge",                                                                                       \
  "attn_decode_gq_h256_gqa6_bs4_" #tag "'s geometry; gate_had_quant_i8g over the merged (token, " \
  "head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes "   \
  "8-byte aligned",                                                                              \
  "bf16 query, " #tag " kv cache, the merged row un-rotated before the gate, bf16 gated out, "   \
  "int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",                      \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,                                                       \
  ROW(cAttnDecodeGqH256G6Bs4##Tag), ROW(tAttnSplit), nullptr,                                    \
  nullptr, nullptr, r4d_rad_attn_decode_ghq_h256_gqa6_##tag,                                     \
  r4d_rad_attn_decode_h256_gqa6_##tag##_scratch,                                                 \
  nullptr, nullptr,                                                                              \
  nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant },
R4D_ROT_ATTN_ROWS(i4r, I4r, "4")
R4D_ROT_ATTN_ROWS(i6r, I6r, "6")
#undef R4D_ROT_ATTN_ROWS

/* Qwen4-35B-A3B's QSA layers (r4d_attn_paged_h256_gqa{4,8}_bs4.hip): gqa 4 at four ranks, gqa 8 at
 * one or two, 4-token pages, every cache; the rows of the gqa6_bs4 set at these ratios. */
{ "attn_prefill_h256_gqa4_bs4_bf16kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 4 queries per kv head, paged block 4, varlen",
  "bf16 query, bf16 kv cache, bf16 out",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G4Bs4Bf16), NOTUNE,
  nullptr, nullptr, r4d_rad_attn_prefill_h256_gqa4_bs4_bf16, r4d_rad_attn_prefill_h256_gqa4_bs4_scratch,
  nullptr, nullptr,
  r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

{ "attn_decode_h256_gqa4_bs4_bf16kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 4 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G4Bs4Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_h256_gqa4_bs4_bf16, r4d_rad_attn_decode_h256_gqa4_bs4_scratch,
  nullptr, nullptr,
  r4d_shape_attn_paged },

{ "attn_decode_gq_h256_gqa4_bs4_bf16kv", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa4_bs4_bf16kv's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, bf16 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G4Bs4Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_gq_h256_gqa4_bs4_bf16, r4d_rad_attn_decode_h256_gqa4_bs4_scratch,
  nullptr, nullptr,
  r4d_shape_attn_paged_gate_quant, nullptr, r4d_fuse_attn_paged_gate_quant },

{ "attn_decode_ghq_h256_gqa4_bs4_bf16kv", "attn_paged_gate_had_quant", "attn",
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
  "attn_decode_gq_h256_gqa4_bs4_bf16kv's geometry; gate_had_quant_i8g over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, bf16 kv cache, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G4Bs4Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_ghq_h256_gqa4_bs4_bf16, r4d_rad_attn_decode_h256_gqa4_bs4_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant },

{ "attn_prefill_h256_gqa4_bs4_i8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 4 queries per kv head, paged block 4, varlen",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G4Bs4I8), NOTUNE,
  nullptr, nullptr, r4d_rad_attn_prefill_h256_gqa4_bs4_i8, r4d_rad_attn_prefill_h256_gqa4_bs4_i8_scratch,
  nullptr, nullptr,
  nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

{ "attn_decode_h256_gqa4_bs4_i8", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 4 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G4Bs4I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_h256_gqa4_bs4_i8, r4d_rad_attn_decode_h256_gqa4_bs4_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_gq_h256_gqa4_bs4_i8", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa4_bs4_i8's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G4Bs4I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_gq_h256_gqa4_bs4_i8, r4d_rad_attn_decode_h256_gqa4_bs4_i8_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r4d_fuse_attn_paged_gate_quant },

{ "attn_decode_ghq_h256_gqa4_bs4_i8", "attn_paged_gate_had_quant", "attn",
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
  "attn_decode_gq_h256_gqa4_bs4_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G4Bs4I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_ghq_h256_gqa4_bs4_i8, r4d_rad_attn_decode_h256_gqa4_bs4_i8_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant },

{ "attn_prefill_h256_gqa4_bs4_i4r", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 4 queries per kv head, paged block 4, varlen",
  "bf16 query (rotated at load), i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), bf16 out (un-rotated at the store)",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G4Bs4I4r), NOTUNE,
  nullptr, nullptr, r4d_rad_attn_prefill_h256_gqa4_bs4_i4r, r4d_rad_attn_prefill_h256_gqa4_bs4_i4r_scratch,
  nullptr, nullptr,
  nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

{ "attn_decode_h256_gqa4_bs4_i4r", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 4 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query (rotated at load), i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), bf16 out (the merge un-rotates), f16 partials",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G4Bs4I4r), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_h256_gqa4_bs4_i4r, r4d_rad_attn_decode_h256_gqa4_bs4_i4r_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_gq_h256_gqa4_bs4_i4r", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa4_bs4_i4r's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query (rotated at load), i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), the merged row un-rotated before the gate, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G4Bs4I4r), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_gq_h256_gqa4_bs4_i4r, r4d_rad_attn_decode_h256_gqa4_bs4_i4r_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r4d_fuse_attn_paged_gate_quant },

{ "attn_decode_ghq_h256_gqa4_bs4_i4r", "attn_paged_gate_had_quant", "attn",
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
  "attn_decode_gq_h256_gqa4_bs4_i4r's geometry; gate_had_quant_i8g over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query (rotated at load), i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), the merged row un-rotated before the gate, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G4Bs4I4r), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_ghq_h256_gqa4_bs4_i4r, r4d_rad_attn_decode_h256_gqa4_bs4_i4r_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant },

{ "attn_prefill_h256_gqa4_bs4_i6r", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 4 queries per kv head, paged block 4, varlen",
  "bf16 query (rotated at load), i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), bf16 out (un-rotated at the store)",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G4Bs4I6r), NOTUNE,
  nullptr, nullptr, r4d_rad_attn_prefill_h256_gqa4_bs4_i6r, r4d_rad_attn_prefill_h256_gqa4_bs4_i6r_scratch,
  nullptr, nullptr,
  nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

{ "attn_decode_h256_gqa4_bs4_i6r", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 4 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query (rotated at load), i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), bf16 out (the merge un-rotates), f16 partials",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G4Bs4I6r), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_h256_gqa4_bs4_i6r, r4d_rad_attn_decode_h256_gqa4_bs4_i6r_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_gq_h256_gqa4_bs4_i6r", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa4_bs4_i6r's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query (rotated at load), i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), the merged row un-rotated before the gate, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G4Bs4I6r), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_gq_h256_gqa4_bs4_i6r, r4d_rad_attn_decode_h256_gqa4_bs4_i6r_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r4d_fuse_attn_paged_gate_quant },

{ "attn_decode_ghq_h256_gqa4_bs4_i6r", "attn_paged_gate_had_quant", "attn",
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
  "attn_decode_gq_h256_gqa4_bs4_i6r's geometry; gate_had_quant_i8g over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query (rotated at load), i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), the merged row un-rotated before the gate, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G4Bs4I6r), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_ghq_h256_gqa4_bs4_i6r, r4d_rad_attn_decode_h256_gqa4_bs4_i6r_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant },

{ "attn_prefill_h256_gqa8_bs4_bf16kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 8 queries per kv head, paged block 4, varlen",
  "bf16 query, bf16 kv cache, bf16 out",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G8Bs4Bf16), NOTUNE,
  nullptr, nullptr, r4d_rad_attn_prefill_h256_gqa8_bs4_bf16, r4d_rad_attn_prefill_h256_gqa8_bs4_scratch,
  nullptr, nullptr,
  r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

{ "attn_decode_h256_gqa8_bs4_bf16kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 8 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G8Bs4Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_h256_gqa8_bs4_bf16, r4d_rad_attn_decode_h256_gqa8_bs4_scratch,
  nullptr, nullptr,
  r4d_shape_attn_paged },

{ "attn_decode_gq_h256_gqa8_bs4_bf16kv", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa8_bs4_bf16kv's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, bf16 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G8Bs4Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_gq_h256_gqa8_bs4_bf16, r4d_rad_attn_decode_h256_gqa8_bs4_scratch,
  nullptr, nullptr,
  r4d_shape_attn_paged_gate_quant, nullptr, r4d_fuse_attn_paged_gate_quant },

{ "attn_decode_ghq_h256_gqa8_bs4_bf16kv", "attn_paged_gate_had_quant", "attn",
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
  "attn_decode_gq_h256_gqa8_bs4_bf16kv's geometry; gate_had_quant_i8g over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, bf16 kv cache, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G8Bs4Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_ghq_h256_gqa8_bs4_bf16, r4d_rad_attn_decode_h256_gqa8_bs4_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant },

{ "attn_prefill_h256_gqa8_bs4_i8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 8 queries per kv head, paged block 4, varlen",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G8Bs4I8), NOTUNE,
  nullptr, nullptr, r4d_rad_attn_prefill_h256_gqa8_bs4_i8, r4d_rad_attn_prefill_h256_gqa8_bs4_i8_scratch,
  nullptr, nullptr,
  nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

{ "attn_decode_h256_gqa8_bs4_i8", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 8 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G8Bs4I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_h256_gqa8_bs4_i8, r4d_rad_attn_decode_h256_gqa8_bs4_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_gq_h256_gqa8_bs4_i8", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa8_bs4_i8's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G8Bs4I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_gq_h256_gqa8_bs4_i8, r4d_rad_attn_decode_h256_gqa8_bs4_i8_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r4d_fuse_attn_paged_gate_quant },

{ "attn_decode_ghq_h256_gqa8_bs4_i8", "attn_paged_gate_had_quant", "attn",
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
  "attn_decode_gq_h256_gqa8_bs4_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G8Bs4I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_ghq_h256_gqa8_bs4_i8, r4d_rad_attn_decode_h256_gqa8_bs4_i8_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant },

{ "attn_prefill_h256_gqa8_bs4_i4r", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 8 queries per kv head, paged block 4, varlen",
  "bf16 query (rotated at load), i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), bf16 out (un-rotated at the store)",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G8Bs4I4r), NOTUNE,
  nullptr, nullptr, r4d_rad_attn_prefill_h256_gqa8_bs4_i4r, r4d_rad_attn_prefill_h256_gqa8_bs4_i4r_scratch,
  nullptr, nullptr,
  nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

{ "attn_decode_h256_gqa8_bs4_i4r", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 8 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query (rotated at load), i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), bf16 out (the merge un-rotates), f16 partials",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G8Bs4I4r), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_h256_gqa8_bs4_i4r, r4d_rad_attn_decode_h256_gqa8_bs4_i4r_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_gq_h256_gqa8_bs4_i4r", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa8_bs4_i4r's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query (rotated at load), i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), the merged row un-rotated before the gate, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G8Bs4I4r), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_gq_h256_gqa8_bs4_i4r, r4d_rad_attn_decode_h256_gqa8_bs4_i4r_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r4d_fuse_attn_paged_gate_quant },

{ "attn_decode_ghq_h256_gqa8_bs4_i4r", "attn_paged_gate_had_quant", "attn",
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
  "attn_decode_gq_h256_gqa8_bs4_i4r's geometry; gate_had_quant_i8g over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query (rotated at load), i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), the merged row un-rotated before the gate, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G8Bs4I4r), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_ghq_h256_gqa8_bs4_i4r, r4d_rad_attn_decode_h256_gqa8_bs4_i4r_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant },

{ "attn_prefill_h256_gqa8_bs4_i6r", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 8 queries per kv head, paged block 4, varlen",
  "bf16 query (rotated at load), i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), bf16 out (un-rotated at the store)",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G8Bs4I6r), NOTUNE,
  nullptr, nullptr, r4d_rad_attn_prefill_h256_gqa8_bs4_i6r, r4d_rad_attn_prefill_h256_gqa8_bs4_i6r_scratch,
  nullptr, nullptr,
  nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

{ "attn_decode_h256_gqa8_bs4_i6r", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 8 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query (rotated at load), i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), bf16 out (the merge un-rotates), f16 partials",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G8Bs4I6r), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_h256_gqa8_bs4_i6r, r4d_rad_attn_decode_h256_gqa8_bs4_i6r_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_gq_h256_gqa8_bs4_i6r", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa8_bs4_i6r's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query (rotated at load), i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), the merged row un-rotated before the gate, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G8Bs4I6r), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_gq_h256_gqa8_bs4_i6r, r4d_rad_attn_decode_h256_gqa8_bs4_i6r_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r4d_fuse_attn_paged_gate_quant },

{ "attn_decode_ghq_h256_gqa8_bs4_i6r", "attn_paged_gate_had_quant", "attn",
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
  "attn_decode_gq_h256_gqa8_bs4_i6r's geometry; gate_had_quant_i8g over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query (rotated at load), i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), the merged row un-rotated before the gate, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G8Bs4I6r), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_ghq_h256_gqa8_bs4_i6r, r4d_rad_attn_decode_h256_gqa8_bs4_i6r_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant },


ROW_DEV_NOTUNE("attn_prefill_h256_gqa8_i8", "attn_paged", "attn",
    D_0,
    "head_dim 256, 8 queries per kv head, paged block 16, varlen",
    D_2,
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH256G8I8, r4d_rad_attn_prefill_h256_gqa8_i8, r4d_rad_attn_prefill_h256_gqa8_i8_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT),

ROW_DEV("attn_decode_h256_gqa8_i8", "attn_paged", "attn",
    D_3,
    "head_dim 256, 8 queries per kv head, paged block 16, q_len*gqa <= 64, no window",
    D_1,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH256G8I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h256_gqa8_i8, r4d_rad_attn_decode_h256_gqa8_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_gq_h256_gqa8_i8", "attn_paged_gate_quant", "attn",
    D_15,
    "attn_decode_h256_gqa8_i8's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    D_17,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G8I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_gq_h256_gqa8_i8, r4d_rad_attn_decode_h256_gqa8_i8_scratch, nullptr, nullptr, nullptr, nullptr, r4d_fuse_attn_paged_gate_quant),

/* attn_decode_gq_h256_gqa8_i8's dispatch with gate_had_quant_i8g as the merge's epilogue. */
ROW_DEV("attn_decode_ghq_h256_gqa8_i8", "attn_paged_gate_had_quant", "attn",
    D_13,
    "attn_decode_gq_h256_gqa8_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    D_12,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeGqH256G8I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_ghq_h256_gqa8_i8, r4d_rad_attn_decode_h256_gqa8_i8_scratch, nullptr, nullptr, nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa8_bf16kv", "attn_paged", "attn",
    D_0,
    "head_dim 128, 8 queries per kv head, paged block 16, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH128G8Bf16, r4d_rad_attn_prefill_h128_gqa8_bf16, r4d_rad_attn_prefill_h128_gqa8_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT),

ROW_DEV("attn_decode_h128_gqa8_bf16kv", "attn_paged", "attn",
    D_3,
    "head_dim 128, 8 queries per kv head, paged block 16, q_len*gqa <= 128, no window",
    D_7,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH128G8Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h128_gqa8_bf16, r4d_rad_attn_decode_h128_gqa8_scratch, nullptr, nullptr, r4d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa8_i8", "attn_paged", "attn",
    D_0,
    "head_dim 128, 8 queries per kv head, paged block 16, varlen",
    D_2,
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH128G8I8, r4d_rad_attn_prefill_h128_gqa8_i8, r4d_rad_attn_prefill_h128_gqa8_i8_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT),

ROW_DEV("attn_decode_h128_gqa8_i8", "attn_paged", "attn",
    D_3,
    "head_dim 128, 8 queries per kv head, paged block 16, q_len*gqa <= 128, no window",
    D_1,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH128G8I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h128_gqa8_i8, r4d_rad_attn_decode_h128_gqa8_i8_scratch, nullptr, nullptr, nullptr),

/* Seven queries per kv head at head_dim 128, from r4d_attn_paged_h128_gqa7.hip: Nanbeige4.3-33B,
 * 56 query heads over 8, the same ratio at one or two ranks. 48 query positions a prefill block
 * (21 warps), and a decode workgroup of 63 rows -- nine query positions. */
ROW_DEV_NOTUNE("attn_prefill_h128_gqa7_i8", "attn_paged", "attn",
    D_0,
    "head_dim 128, 7 queries per kv head, paged block 16, varlen",
    D_2,
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH128G7I8, r4d_rad_attn_prefill_h128_gqa7_i8, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa7_bf16kv", "attn_paged", "attn",
    D_0,
    "head_dim 128, 7 queries per kv head, paged block 16, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH128G7Bf16, r4d_rad_attn_prefill_h128_gqa7_bf16, nullptr, nullptr, nullptr, r4d_shape_attn_paged),

ROW_DEV("attn_decode_h128_gqa7_i8", "attn_paged", "attn",
    D_3,
    "head_dim 128, 7 queries per kv head, paged block 16, q_len*gqa <= 63, no window",
    D_1,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH128G7I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h128_gqa7_i8, r4d_rad_attn_decode_h128_gqa7_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h128_gqa7_bf16kv", "attn_paged", "attn",
    D_3,
    "head_dim 128, 7 queries per kv head, paged block 16, q_len*gqa <= 63, no window",
    D_7,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH128G7Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h128_gqa7_bf16, r4d_rad_attn_decode_h128_gqa7_scratch, nullptr, nullptr, r4d_shape_attn_paged),

/* Six queries per kv head at head_dim 128, from r4d_attn_paged_h128_gqa6.hip: Nanbeige4.3-3B,
 * 48 query heads over 8, and its DFlash2 drafter. 64 query positions a prefill block (24 warps),
 * and a decode workgroup of 60 rows -- ten query positions. */
ROW_DEV_NOTUNE("attn_prefill_h128_gqa6_i8", "attn_paged", "attn",
    D_0,
    "head_dim 128, 6 queries per kv head, paged block 16, varlen",
    D_2,
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH128G6I8, r4d_rad_attn_prefill_h128_gqa6_i8, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa6_bf16kv", "attn_paged", "attn",
    D_0,
    "head_dim 128, 6 queries per kv head, paged block 16, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH128G6Bf16, r4d_rad_attn_prefill_h128_gqa6_bf16, nullptr, nullptr, nullptr, r4d_shape_attn_paged),

ROW_DEV("attn_decode_h128_gqa6_i8", "attn_paged", "attn",
    D_3,
    "head_dim 128, 6 queries per kv head, paged block 16, q_len*gqa <= 60, no window",
    D_1,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH128G6I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h128_gqa6_i8, r4d_rad_attn_decode_h128_gqa6_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h128_gqa6_bf16kv", "attn_paged", "attn",
    D_3,
    "head_dim 128, 6 queries per kv head, paged block 16, q_len*gqa <= 60, no window",
    D_7,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH128G6Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h128_gqa6_bf16, r4d_rad_attn_decode_h128_gqa6_scratch, nullptr, nullptr, r4d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa2_i8", "attn_paged", "attn",
    D_0,
    "head_dim 128, 2 queries per kv head, paged block 16, varlen",
    D_2,
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH128G2I8, r4d_rad_attn_prefill_h128_gqa2_i8, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa2_bf16kv", "attn_paged", "attn",
    D_0,
    "head_dim 128, 2 queries per kv head, paged block 16, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH128G2Bf16, r4d_rad_attn_prefill_h128_gqa2_bf16, nullptr, nullptr, nullptr, r4d_shape_attn_paged),

ROW_DEV("attn_decode_h128_gqa2_i8", "attn_paged", "attn",
    D_16,
    "head_dim 128, 2 queries per kv head, paged block 16, q_len*gqa <= 64, no window",
    D_1,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH128G2I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h128_gqa2_i8, r4d_rad_attn_decode_h128_gqa2_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h128_gqa2_bf16kv", "attn_paged", "attn",
    D_16,
    "head_dim 128, 2 queries per kv head, paged block 16, q_len*gqa <= 64, no window",
    D_7,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH128G2Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h128_gqa2_bf16, r4d_rad_attn_decode_h128_gqa2_scratch, nullptr, nullptr, r4d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa16_i8", "attn_paged", "attn",
    D_0,
    "head_dim 128, 16 queries per kv head, paged block 16, varlen",
    D_2,
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH128G16I8, r4d_rad_attn_prefill_h128_gqa16_i8, r4d_rad_attn_prefill_h128_gqa16_i8_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa16_bf16kv", "attn_paged", "attn",
    D_0,
    "head_dim 128, 16 queries per kv head, paged block 16, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    R4D_PRIO_ATTN_PREFILL, cAttnPrefillH128G16Bf16, r4d_rad_attn_prefill_h128_gqa16_bf16, r4d_rad_attn_prefill_h128_gqa16_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT),

ROW_DEV("attn_decode_h128_gqa16_i8", "attn_paged", "attn",
    D_16,
    "head_dim 128, 16 queries per kv head, paged block 16, q_len*gqa <= 256, no window",
    D_1,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH128G16I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h128_gqa16_i8, r4d_rad_attn_decode_h128_gqa16_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h128_gqa16_bf16kv", "attn_paged", "attn",
    D_16,
    "head_dim 128, 16 queries per kv head, paged block 16, q_len*gqa <= 256, no window",
    D_7,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeH128G16Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_h128_gqa16_bf16, r4d_rad_attn_decode_h128_gqa16_scratch, nullptr, nullptr, r4d_shape_attn_paged),

ROW_DEV("attn_decode_ghq_h128_gqa16_i8", "attn_paged_gate_had_quant", "attn",
    D_13,
    "attn_decode_h128_gqa16_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    D_12,
    R4D_PRIO_ATTN_DECODE, cAttnDecodeGqH128G16I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_ghq_h128_gqa16_i8, r4d_rad_attn_decode_h128_gqa16_i8_scratch, nullptr, nullptr, nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant),

ROW_DEV("attn_decode_ghq_h128_gqa16_bf16kv", "attn_paged_gate_had_quant", "attn",
    D_13,
    "attn_decode_h128_gqa16_bf16kv's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, bf16 kv cache, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    R4D_PRIO_ATTN_DECODE, cAttnDecodeGqH128G16Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, r4d_rad_attn_decode_ghq_h128_gqa16_bf16, r4d_rad_attn_decode_h128_gqa16_scratch, nullptr, nullptr, nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant),

ROW_DEV_NOTUNE("attn_vit_h72_bf16", "attn_dense", "attn",
    "dense non-causal vision-encoder attention, varlen over images / windows",
    "head_dim 72 native (no padding to 128), multi-head (no GQA), contiguous q/k/v/o, one cu_seqlens segment per image",
    D_6,
    R4D_PRIO_ONLY, cAttnVit, r4d_rad_attn_vit),

ROW_DEV_NOTUNE("sam_attn_bf16", "sam_attn", "attn",
    "Unlimited-OCR's SAM tower attention: windowed tiles with a decomposed relative-position term",
    "head_dim 64; any grid, window and segment count (a segment is one grid_h*grid_w); q/k/v/out at their own row pitch (column slices of one fused projection); rel_pos tables of any row count >= 1 (a table that is not 2*tile-1 rows is linear-resampled on read)",
    "bf16 query / key / value / out and rel_pos tables, i32 cu_seqlens, fp32 accumulate",
    R4D_PRIO_ONLY, cSamAttn, r4d_rad_sam_attn),

ROW_DEV_NOTUNE("attn_dense_h64_bf16", "attn_dense", "attn",
    D_9,
    "head_dim 64, multi-head (no GQA), q/k/v/o at their own token pitches (column slices of a fused projection allowed)",
    D_6,
    R4D_PRIO_ONLY, cAttnDenseH64, r4d_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_rope_h64_bf16", "attn_dense_rope", "attn",
    "ds41_rope_rows on q and k, then bidirectional attn_dense within each segment, one block a (segment, head)",
    "head_dim 64, multi-head, segments of at most 8 rows (max_seqlen <= 8); q/k/v/o at their own token pitches (column slices of a fused projection allowed)",
    "bf16 query / key / value / out, f32 cos | sin plane, i32 positions; the rotated q and k rounded to bf16, fp32 scores and softmax in libref's order",
    R4D_PRIO_ONLY, cAttnDenseRopeH64, r4d_rad_attn_dense_rope_h64),
ROW_DEV_NOTUNE("attn_window_small_h64_gqa7_bf16kv", "attn_paged", "attn",
    "paged attention over a short causal window: one block a (2 query positions, kv head), the window's keys staged in LDS, dot and value sums in key order; no split, no scratch",
    "head_dim 64, 7 queries per kv head, causal, window 1..93, paged block 16, any q_len, varlen",
    "bf16 query, bf16 kv cache, bf16 out, f32 scores",
    R4D_PRIO_ATTN_WINSMALL, cAttnWinSmallH64G7, r4d_rad_attn_window_small_h64_gqa7_bf16, nullptr, nullptr, nullptr, r4d_shape_attn_paged),

ROW_DEV_NOTUNE("attn_dense_h80_bf16", "attn_dense", "attn",
    D_9,
    "head_dim 80, multi-head (no GQA), q/k/v/o at their own token pitches (column slices of a fused projection allowed)",
    D_6,
    R4D_PRIO_ONLY, cAttnDenseH80, r4d_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h96_bf16", "attn_dense", "attn",
    D_9,
    "head_dim 96, multi-head (no GQA), q/k/v/o at their own token pitches (column slices of a fused projection allowed)",
    D_6,
    R4D_PRIO_ONLY, cAttnDenseH96, r4d_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h160_bf16", "attn_dense", "attn",
    D_9,
    "head_dim 160, multi-head (no GQA), q/k/v/o at their own token pitches (column slices of a fused projection allowed)",
    D_6,
    R4D_PRIO_ONLY, cAttnDenseH160, r4d_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h256_bf16", "attn_dense", "attn",
    D_9,
    "head_dim 256, multi-head (no GQA), q/k/v/o at their own token pitches (column slices of a fused projection allowed), sequences past the small kernel's 32-row LDS bound",
    D_6,
    R4D_PRIO_ONLY, cAttnDenseH256G1, r4d_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h256_gqa2_bf16", "attn_dense", "attn",
    D_5,
    "head_dim 256, two query heads a KV head in one workgroup, the key range cut to the window",
    D_6,
    R4D_PRIO_ONLY, cAttnDenseH256G2, r4d_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h256_gqa4_bf16", "attn_dense", "attn",
    D_5,
    "head_dim 256, four query heads a KV head in one workgroup, the key range cut to the window",
    D_6,
    R4D_PRIO_ONLY, cAttnDenseH256G4, r4d_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h256_gqa6_bf16", "attn_dense", "attn",
    D_5,
    "head_dim 256, six query heads a KV head in one workgroup (Qwen3.5 27B's 24 over 4, 12 over 2 at --tp 2), the key range cut to the window",
    D_6,
    R4D_PRIO_ONLY, cAttnDenseH256G6, r4d_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h256_gqa8_bf16", "attn_dense", "attn",
    D_5,
    "head_dim 256, eight query heads a KV head in one workgroup (a multiple of eight as several), the key range cut to the window",
    D_6,
    R4D_PRIO_ONLY, cAttnDenseH256G8, r4d_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h512_gqa2_bf16", "attn_dense", "attn",
    D_5,
    "head_dim 512 split across two waves, two query heads a KV head in one workgroup",
    D_6,
    R4D_PRIO_ONLY, cAttnDenseH512G2, r4d_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h512_gqa4_bf16", "attn_dense", "attn",
    D_5,
    "head_dim 512 split across two waves, four query heads a KV head in one workgroup",
    D_6,
    R4D_PRIO_ONLY, cAttnDenseH512G4, r4d_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h512_gqa8_bf16", "attn_dense", "attn",
    D_5,
    "head_dim 512 split across two waves, eight query heads a KV head in one workgroup (a multiple of eight as several workgroups)",
    D_6,
    R4D_PRIO_ONLY, cAttnDenseH512G8, r4d_rad_attn_dense),

/* -------------------------------------------------------------------------- gated delta net */
ROW_DEV_NOTUNE("gdn_chunk_scan_k128_v128_c64_bf16", "gdn_chunk_scan", "gdn",
    "gated delta net chunked scan: WY recompute, state recurrence and output in one kernel",
    "head_k 128, head_v 128, chunk 64, varlen, state resident in WMMA accumulators",
    "bf16 q/k/v/A, fp32 gate/beta, bf16 out; the state cache is f32 or f16",
    R4D_PRIO_ONLY, cGdnChunkScan, r4d_rad_gdn_chunk_scan),

/* NemoChonk's gated DeltaProduct. Both keep the state's products in f32 terms (the chunk kernel's
 * matrix-core operands are exact bf16 inputs or f32 split as a bf16 pair), so they match libref
 * to summation order rather than to FLA's bf16 chunk precision; tests/gdp_device_test.cpp. */
ROW_DEV_NOTUNE("gdp_update_k128_bf16", "gdp_update", "gdn",
    "gated DeltaProduct a token at a time: decay once, householder delta steps, one read; one wave a 32-row state slice in registers",
    "head_k 128, head_v a multiple of 32 up to 128, householder 1..4, prefill and verify (one state a candidate)",
    "bf16 q/k/v/a/b and out, f32 A_log/dt_bias, f32 state, f32 arithmetic",
    R4D_PRIO_ONLY, cGdpUpdate, r4d_rad_gdp_update),

ROW_DEV_NOTUNE("gdp_chunk_k128_c64_bf16", "gdp_chunk", "gdn",
    "gated DeltaProduct prefill in the chunked WY form: a parallel preamble (Gram on WMMA, (I + A)^-1 and the block's output and state weights in f32, into scratch), then the sequential scan (state products on WMMA, the weights applied in f32); without scratch, one fused kernel",
    "head_k 128, head_v a multiple of 32 up to 128, householder 2..4, blocks of 64 steps (any `chunk` is served), varlen",
    "bf16 q/k/v/a/b and out, f32 A_log/dt_bias, f32 state; the state's WMMA products as bf16 hi + lo pairs, the split form's weights too (three products a k step); scratch about 1 KB a (token, head) at householder 3, 52 MB at 24 heads and 2048 tokens",
    R4D_PRIO_ONLY, cGdpChunk, r4d_rad_gdp_chunk, r4d_rad_gdp_chunk_scratch),

ROW_DEV_NOTUNE("gdn_kkt_solve_k128_c64_bf16", "gdn_kkt_solve", "gdn",
    "gdn chunk preamble: A = (I + strict_lower(diag(beta) K K^T e^dg))^-1, gram never in HBM",
    "head_k 128, chunk 64, 1, 2, 3, 4, 6 or 8 v heads a k head, varlen; one gram per k head, applied to every v head of the group",
    "bf16 k and A out, fp32 beta / gate / gram / inverse",
    R4D_PRIO_ONLY, cGdnKktSolve, r4d_rad_gdn_kkt_solve),

/* Unvalidated: the DPP row_xmask exchanges here replace 408 ds_bpermute, several inside the token
 * loop on the dependency chain, and are not measured or correctness-gated. */
ROW_DEV_NOTUNE("gdn_recurrent_update_k128_v128_bf16_fp32state", "gdn_recurrent_update", "gdn",
    "gdn decode recurrent update: gating, qk l2norm, delta-rule state update, gated rms norm and output [UNVALIDATED: DPP row_xmask rewrite never correctness-gated]",
    "head_k 128, head_v 128, paged state, one state written per candidate token",
    "bf16 q/k/v and out, fp32 a,b; the state cache is f32 or f16 and the operand says which",
    R4D_PRIO_ONLY, cGdnRecurrentUpdate, r4d_rad_gdn_recurrent_update),

ROW_DEV_NOTUNE("gdn_conv_recurrent_update_k128_v128_bf16", "gdn_conv_recurrent_update", "gdn",
    "gdn decode: the recurrent update with gdn_conv_update folded into its prologue -- each workgroup convolves its key head's q and k and its value head's v into LDS, and the last workgroup of a key head to arrive rewrites that head's conv state",
    "head_k/head_v 128, conv width 4, a sequence's window at most 8 tokens, the fused row norm",
    "bf16 x / conv state / a,b / out, bf16 or f32 conv weights; the state cache is f32 or f16. Byte-identical to gdn_conv_update followed by gdn_recurrent_update",
    R4D_PRIO_ONLY, cGdnConvRecurrentUpdate, r4d_rad_gdn_conv_recurrent_update, nullptr, nullptr, nullptr, nullptr, nullptr, r4d_fuse_gdn_conv_recurrent_update),

ROW_DEV_NOTUNE("gdn_conv_recurrent_update_had_k128_v128_bf16", "gdn_conv_recurrent_update_had", "gdn",
    "gdn_conv_recurrent_update_k128_v128_bf16 with had_quant_act_i8g's pass in its epilogue: the workgroup's (token, head) row of `o`, one 128-wide group, rotated in one wave and quantised to int8, saving that quantiser's launch per layer",
    "as gdn_conv_recurrent_update_k128_v128_bf16; int8 codes; group 128, or 256 (IQ8R: the second workgroup of a pair of value heads to arrive quantises both heads' rows under one scale)",
    "as gdn_conv_recurrent_update_k128_v128_bf16, the codes had_quant_act_i8g's over `o`. Byte-identical to that row followed by had_quant_act_i8g (r4d_selftest's gdn conv fold)",
    R4D_PRIO_ONLY, cGdnConvRecurrentUpdate, r4d_rad_gdn_conv_recurrent_update_had),

ROW_DEV_NOTUNE("gdn_conv_recurrent_update_tree_k128_v128_bf16", "gdn_conv_recurrent_update_tree", "gdn",
    "gdn_conv_recurrent_update_k128_v128_bf16 over a tree verify: the anchor held in registers and every row computed from it in low-rank form (its root path's u and a Gram pass of the block's k.k and k.q), no barrier between rows",
    "head_k/head_v 128, conv width 4, a sequence's block at most 16 rows, anchor state",
    "as gdn_conv_recurrent_update_k128_v128_bf16, bf16 conv weights, i32 parents. Outputs equal that row's over each root path to rounding; records and conv windows are its bytes",
    R4D_PRIO_ONLY, cGdnConvRecurrentUpdateTree, r4d_rad_gdn_conv_recurrent_update_tree),

ROW_DEV_NOTUNE("gdn_conv_recurrent_update_had_tree_k128_v128_bf16", "gdn_conv_recurrent_update_had_tree", "gdn",
    "gdn_conv_recurrent_update_tree_k128_v128_bf16 with had_quant_act_i8g's pass in its epilogue",
    "as gdn_conv_recurrent_update_tree_k128_v128_bf16; int8 codes; group 128 or 256",
    "as gdn_conv_recurrent_update_tree_k128_v128_bf16, the codes had_quant_act_i8g's over `o`",
    R4D_PRIO_ONLY, cGdnConvRecurrentUpdateTree, r4d_rad_gdn_conv_recurrent_update_had_tree),


/* ---------------------------------------------------------------- the gated residual --------
 * r4d_hc_bf16.hip. Three rows; the read is two launches behind one entry point, because `x`
 * depends on every column of the low-rank waist and the kernel boundary is the grid-wide
 * barrier. */
ROW_DEV_NOTUNE("hc_enter_bf16", "hc_enter", "norm",
    "hc identical copies of x into the wide residual stream",
    "any M, any n, hc 2..8",
    "bf16 in and out",
    R4D_PRIO_ONLY, cHcPlain, r4d_rad_hc_enter, nullptr, nullptr, nullptr, r4d_shape_hc_enter),

ROW_DEV_NOTUNE("hc_write_bf16", "hc_write", "norm",
    "h[s] += inj[s] * y, in place on the unnormed stream",
    "any M, any n, hc 2..8",
    "bf16 throughout",
    R4D_PRIO_ONLY, cHcPlain, r4d_rad_hc_write, nullptr, nullptr, nullptr, r4d_shape_hc_write),

ROW_DEV_NOTUNE("hc_project_bf16", "hc_project", "norm",
    "control vector: project (on > 0) or add (on < 0) over hc streams",
    "any M, any n, hc 1..8",
    "bf16 stream, f32 direction, i32 switch",
    R4D_PRIO_ONLY, cHcProject, r4d_rad_hc_project, nullptr, nullptr, nullptr, r4d_shape_hc_project, nullptr, nullptr, RAD_KERNEL_CAP_CVEC_ROW_OFFSET | RAD_KERNEL_CAP_CVEC_ADD),

ROW_DEV_NOTUNE("hc_project_mean_bf16", "hc_project_mean", "norm",
    "GLP fold-site control vector: project the streams' mean, subtract from every stream",
    "any M, any n, hc 1..8",
    "bf16 stream, f32 direction, i32 switch",
    R4D_PRIO_ONLY, cHcProject, r4d_rad_hc_project_mean, nullptr, nullptr, nullptr, r4d_shape_hc_project),

ROW_DEV_NOTUNE("hc_cast_route_bf16", "hc_cast_route", "norm",
    "sequence-latched CAST activation router with optional OOD abstention",
    "any M, any n, hc 1..8, n_routes 1..16",
    "bf16 stream, f32 router table, i32 switch/seq_route",
    R4D_PRIO_ONLY, cHcCastRoute, r4d_rad_hc_cast_route, nullptr, nullptr, nullptr, r4d_shape_hc_cast_route),

ROW_DEV_NOTUNE("hc_cast_add_bf16", "hc_cast_add", "norm",
    "sequence-latched CAST expert steering",
    "any M, any n, hc 1..8, n_routes 1..16, n_experts 1..16",
    "bf16 stream, f32 expert directions, i32 metadata",
    R4D_PRIO_ONLY, cHcCastAdd, r4d_rad_hc_cast_add, nullptr, nullptr, nullptr, r4d_shape_hc_cast_add),

ROW_DEV_NOTUNE("hc_token_gate_eval_bf16", "hc_token_gate_eval", "norm",
    "per-token multi-gate cosine soft-ramp evaluator",
    "any M, any n, hc 1..8, n_gates 1..8",
    "bf16 stream, f32 gate table/cfg/out, i32 switch",
    R4D_PRIO_ONLY, cHcTokenGate, r4d_rad_hc_token_gate_eval, nullptr, nullptr, nullptr, r4d_shape_hc_token_gate_eval),

ROW_DEV_NOTUNE("hc_token_gate_pid_f32", "hc_token_gate_pid", "norm",
    "rollback-exact rolling-window leaky-PID controller",
    "any M, n_gates 1..8",
    "f32 row_gates/pid_cfg/gcfg/pid_state, i32 on/cu/num_accepted",
    R4D_PRIO_ONLY, cHcTokenGatePid, r4d_rad_hc_token_gate_pid, nullptr, nullptr, nullptr, r4d_shape_hc_token_gate_pid),

ROW_DEV_NOTUNE("hc_token_gate_add_bf16", "hc_token_gate_add", "norm",
    "per-token multi-gate steering",
    "any M, any n, hc 1..8, n_gates 1..8",
    "bf16 stream, f32 directions/gates/gsteer",
    R4D_PRIO_ONLY, cHcTokenGate, r4d_rad_hc_token_gate_add, nullptr, nullptr, nullptr, r4d_shape_hc_token_gate_add),

ROW_DEV_NOTUNE("hc_cast_tgate_add_bf16", "hc_cast_tgate_add", "norm",
    "fused CAST sequence-latched and per-token multi-gate steering",
    "any M, any n, hc 1..8, n_routes 1..16, n_experts 1..16, n_gates 1..8",
    "bf16 stream, f32 directions/gates/cfgs, i32 metadata",
    R4D_PRIO_ONLY, cHcCastTgateAdd, r4d_rad_hc_cast_tgate_add, nullptr, nullptr, nullptr, r4d_shape_hc_cast_tgate_add),

ROW_DEV_NOTUNE("mtp_enter_bf16", "mtp_enter", "norm",
    "MTP head entry: two norms, a per-sub-stream fc and one broadcast fc",
    "any M, n 128..5734, hc 2..4",
    "bf16 activations and fc, f32 gains",
    R4D_PRIO_ONLY, cMtpEnter, r4d_rad_mtp_enter, r4d_rad_mtp_enter_scratch, nullptr, nullptr, r4d_shape_mtp_enter),

ROW_DEV_NOTUNE("mtp_enter_e4m3", "mtp_enter", "norm",
    "the MTP head's entry with fc_hidden and fc_embedding stored as E4M3 rows: half the bytes of the two square matrices every draft round reads",
    "any M, n a multiple of 128 up to 5734, hc 2..4",
    "bf16 activations, E4M3 fc rows with f32 128-column group scales in each row's tail, f32 gains",
    R4D_PRIO_ONLY, cMtpEnterE4m3, r4d_rad_mtp_enter, r4d_rad_mtp_enter_scratch, r4d_rad_layout_mtp_e4m3, r4d_rad_relayout_mtp_e4m3, r4d_shape_mtp_enter, r4d_rad_unrelayout_mtp_e4m3),

ROW_DEV_NOTUNE("hc_read_bf16", "hc_read", "norm",
    "grouped rmsnorm, the low-rank read gate, the stream mean, the per-branch write gains and the fp8 twin of the block input -- in two launches",
    "any M; n a multiple of 128 and at most 7552; hc 2..4; any lowrank; group 0 or 128",
    "bf16 stream and mixing matrices, f32 gain, bf16 out, E4M3 + f32 scale for the optional twin",
    R4D_PRIO_ONLY, cHcRead, r4d_rad_hc_read, r4d_rad_hc_read_scratch, nullptr, nullptr, r4d_shape_hc_read),

ROW_DEV_NOTUNE("hc_read_e4m3", "hc_read", "norm",
    "hc_read with the two mixing matrices stored as E4M3 rows -- half their bytes, the largest weight stream a decode step reads after the experts -- in the same two launches",
    "any M; n a multiple of 512 and at most 7552; hc 2..4; lowrank a multiple of 64 up to 512; group 0 or 128",
    "bf16 stream, E4M3 mixing matrices with f32 scales in each row (128-column groups for mix_down, a quarter row for mix_up), f32 gain, bf16 out, E4M3 + f32 scale for the twin",
    R4D_PRIO_ONLY, cHcReadE4m3, r4d_rad_hc_read, r4d_rad_hc_read_scratch, r4d_rad_layout_hc_e4m3, r4d_rad_relayout_hc_e4m3, r4d_shape_hc_read, r4d_rad_unrelayout_hc_e4m3),

ROW_DEV_NOTUNE("hc_write_read_bf16", "hc_write_read", "norm",
    "the previous connection's hc_write and hc_read_bf16 in one op, in the read's kernels and bytes: the write folded into kernel A where the read's rule picks a per-row form (one launch fewer), in front of decode forms G and S and the tiled forms",
    "any M; n a multiple of 128 and at most 7552; hc 2..4; any lowrank; group 0 or 128",
    "as hc_read_bf16, plus bf16 inj_prev",
    R4D_PRIO_ONLY, cHcRead, r4d_rad_hc_write_read, r4d_rad_hc_read_scratch, nullptr, nullptr, r4d_shape_hc_write_read),

ROW_DEV_NOTUNE("hc_write_read_e4m3", "hc_write_read", "norm",
    "the previous connection's hc_write and hc_read_e4m3 in one op, in the read's kernels and bytes: the write folded into kernel A where the read's rule picks a per-row form (one launch fewer), in front of decode forms G and S and the tiled forms",
    "any M; n a multiple of 512 and at most 7552; hc 2..4; lowrank a multiple of 64 up to 512; group 0 or 128",
    "as hc_read_e4m3, plus bf16 inj_prev",
    R4D_PRIO_ONLY, cHcReadE4m3, r4d_rad_hc_write_read, r4d_rad_hc_read_scratch, r4d_rad_layout_hc_e4m3, r4d_rad_relayout_hc_e4m3, r4d_shape_hc_write_read, r4d_rad_unrelayout_hc_e4m3),


/* ---------------------------------------------------------------------------- all-reduce ----
 * The two-shot rows outrank the one-shots (see the all-reduce constraints above). */
ROW_DEV("ar_twoshot_3rank_exact", "all_reduce", "ar",
    D_19,
    "exactly 3 ranks, all peer-accessible; messages above "
  R4D_XSTR(R4D_AR_WIDE_ONESHOT_MAX_ELEMS) " elements, two hops; shards as even as the word count "
  "allows (the first words % 3 take one more); shares the wide family's flag/seq/scratch set; in "
  "place; cudagraph-safe",
    "bf16 / fp16 / fp32 payload, fp32 accumulate in ascending rank order, bit-identical across ranks and to ar_oneshot_3rank_exact",
    R4D_PRIO_AR_TWOSHOT, cArTsExact3, ROW(tAr), nullptr, r4d_rad_ar_init, r4d_rad_ar_fini, r4d_rad_ar_twoshot_3rank_exact, nullptr, nullptr, nullptr, r4d_shape_all_reduce),

ROW_DEV("ar_twoshot_4rank_exact", "all_reduce", "ar",
    D_19,
    "exactly 4 ranks, all peer-accessible; messages above "
  R4D_XSTR(R4D_AR_WIDE_ONESHOT_MAX_ELEMS) " elements, two hops; shares the wide family's "
  "flag/seq/scratch set; message must shard evenly over the ranks; in place; cudagraph-safe",
    D_14,
    R4D_PRIO_AR_TWOSHOT, cArTsExact4, ROW(tAr), nullptr, r4d_rad_ar_win_init, r4d_rad_ar_fini, r4d_rad_ar_twoshot_4rank_exact, nullptr, nullptr, nullptr, r4d_shape_all_reduce),

/* The row above at `overlap` 1: the same entry point and the same arithmetic, a narrow launch
 * that leaves the CUs to the compute running beside it (tArTs4Lane). */
ROW_DEV("ar_twoshot_4rank_exact_lane", "all_reduce", "ar",
    "all-reduce (sum), reduce-scatter + all-gather over P2P IPC scratch; narrow launch beside compute",
    "exactly 4 ranks, all peer-accessible, overlap 1; messages above "
  R4D_XSTR(R4D_AR_WIDE_ONESHOT_MAX_ELEMS) " elements; message must shard evenly over the ranks; "
  "in place; cudagraph-safe",
    "bf16 / fp16 / fp32 payload, fp32 accumulate in ascending rank order, bit-identical across ranks and to the wide row",
    R4D_PRIO_AR_TWOSHOT + 1, cArTsExact4Lane, ROW(tArTs4Lane), nullptr, r4d_rad_ar_win_init, r4d_rad_ar_fini, r4d_rad_ar_twoshot_4rank_exact, nullptr, nullptr, nullptr, r4d_shape_all_reduce),

ROW_DEV("ar_twoshot_8rank_exact", "all_reduce", "ar",
    D_19,
    "exactly 8 ranks, all peer-accessible; messages above "
  R4D_XSTR(R4D_AR_8RANK_ONESHOT_MAX_ELEMS) " elements, two hops; shares the wide family's "
  "flag/seq/scratch set; message must shard evenly over the ranks; in place; cudagraph-safe",
    D_14,
    R4D_PRIO_AR_TWOSHOT, cArTsExact8, ROW(tAr), nullptr, r4d_rad_ar_init, r4d_rad_ar_fini, r4d_rad_ar_twoshot_8rank_exact, nullptr, nullptr, nullptr, r4d_shape_all_reduce),

ROW_DEV("ar_gather_2rank", "all_gather", "ar",
    "all-gather, one-shot push over P2P IPC scratch, per-block flag handshake",
    "exactly 2 ranks, peer-accessible; y is [2 * numel] with rank r's input at r * numel; scratch sized by the full message; cudagraph-safe",
    D_10,
    R4D_PRIO_AR_ONESHOT, cArGather2, ROW(tAr), nullptr, r4d_rad_ar_win_init, r4d_rad_ar_fini, r4d_rad_ar_gather_2rank, nullptr, nullptr, nullptr, r4d_shape_all_gather),

ROW_DEV("ar_gather_4rank", "all_gather", "ar",
    "all-gather, one-shot push over P2P IPC scratch, per-block handshake",
    "exactly 4 ranks, all peer-accessible; y is [4 * numel] with rank r's input at r * numel; one scratch slot per (parity, source rank); shares the wide family's flag/seq/scratch set; cudagraph-safe",
    D_10,
    R4D_PRIO_AR_ONESHOT, cArGather4, ROW(tAr), nullptr, r4d_rad_ar_win_init, r4d_rad_ar_fini, r4d_rad_ar_gather_4rank, nullptr, nullptr, nullptr, r4d_shape_all_gather),

ROW_DEV("ar_gather_8rank", "all_gather", "ar",
    "all-gather, one-shot push over P2P IPC scratch, per-block handshake",
    "exactly 8 ranks, all peer-accessible; y is [8 * numel] with rank r's input at r * numel; one scratch slot per (parity, source rank); shares the wide family's flag/seq/scratch set; cudagraph-safe",
    D_10,
    R4D_PRIO_AR_ONESHOT, cArGather8, ROW(tAr), nullptr, r4d_rad_ar_init, r4d_rad_ar_fini, r4d_rad_ar_gather_8rank, nullptr, nullptr, nullptr, r4d_shape_all_gather),

ROW_DEV("ar_oneshot_2rank_exact", "all_reduce", "ar",
    "all-reduce (sum), one-shot push over P2P IPC scratch",
    "exactly 2 ranks, peer-accessible; scratch sized by the full message; cudagraph-safe",
    "bf16 / fp16 / fp32 payload, fp32 accumulate, bit-identical across ranks",
    R4D_PRIO_AR_ONESHOT, cArExact, ROW(tAr), nullptr, r4d_rad_ar_win_init, r4d_rad_ar_fini, r4d_rad_ar_oneshot_2rank_exact, nullptr, nullptr, nullptr, r4d_shape_all_reduce),

ROW_DEV("ar_oneshot_2rank_wht6", "all_reduce", "ar",
    "all-reduce (sum) with a Walsh-Hadamard-rotated 6-bit wire payload -- lossy",
    "exactly 2 ranks, peer-accessible; groups of 64 elements; cudagraph-safe",
    "bf16 / fp16 payload, 6 bits + bf16 scale per group on the wire, fp32 accumulate",
    R4D_PRIO_AR_ONESHOT, cArWht6, ROW(tAr), nullptr, r4d_rad_ar_win_init, r4d_rad_ar_fini, r4d_rad_ar_oneshot_2rank_wht6, nullptr, nullptr, nullptr, r4d_shape_all_reduce),

/* The two above at `overlap` 1: same entry points and arithmetic, with a launch that leaves the
 * CUs to the compute running beside it (tArLane). */
ROW_DEV("ar_oneshot_2rank_exact_lane", "all_reduce", "ar",
    "all-reduce (sum), one-shot push over P2P IPC scratch, narrow launch beside compute",
    "exactly 2 ranks, peer-accessible, overlap 1; scratch sized by the full message; cudagraph-safe",
    "bf16 / fp16 / fp32 payload, fp32 accumulate, bit-identical across ranks and to the wide row",
    R4D_PRIO_AR_ONESHOT + 1, cArExactLane, ROW(tArLane), nullptr, r4d_rad_ar_win_init, r4d_rad_ar_fini, r4d_rad_ar_oneshot_2rank_exact, nullptr, nullptr, nullptr, r4d_shape_all_reduce),

ROW_DEV("ar_oneshot_2rank_wht6_lane", "all_reduce", "ar",
    "all-reduce (sum) with a Walsh-Hadamard-rotated 6-bit wire payload -- lossy; narrow launch beside compute",
    "exactly 2 ranks, peer-accessible, overlap 1; groups of 64 elements; cudagraph-safe",
    "bf16 / fp16 payload, 6 bits + bf16 scale per group on the wire, fp32 accumulate",
    R4D_PRIO_AR_ONESHOT + 1, cArWht6Lane, ROW(tArLane), nullptr, r4d_rad_ar_win_init, r4d_rad_ar_fini, r4d_rad_ar_oneshot_2rank_wht6, nullptr, nullptr, nullptr, r4d_shape_all_reduce),

ROW_DEV("ar_gather_3rank", "all_gather", "ar",
    "all-gather, one-shot push over P2P IPC scratch, the wide family's per-block handshake",
    "exactly 3 ranks, all peer-accessible; y is [3 * numel] with rank r's input at r * numel, or row-interleaved [rows][3][row] when `row` is given; shares the wide family's flag/seq/scratch set; cudagraph-safe",
    D_10,
    R4D_PRIO_AR_ONESHOT, cArGather3, ROW(tAr), nullptr, r4d_rad_ar_init, r4d_rad_ar_fini, r4d_rad_ar_gather_3rank, nullptr, nullptr, nullptr, r4d_shape_all_gather),
ROW_DEV("ar_oneshot_3rank_exact", "all_reduce", "ar",
    D_22,
    "exactly 3 ranks, all peer-accessible; one scratch slot per (parity, source rank); in place; "
  "above " R4D_XSTR(R4D_AR_WIDE_ONESHOT_MAX_ELEMS) " elements ar_twoshot_3rank_exact outranks it; "
  "cudagraph-safe",
    D_14,
    R4D_PRIO_AR_ONESHOT, cArExact3, ROW(tAr), nullptr, r4d_rad_ar_win_init, r4d_rad_ar_fini, r4d_rad_ar_oneshot_3rank_exact, nullptr, nullptr, nullptr, r4d_shape_all_reduce),
ROW_DEV("ar_oneshot_4rank_exact", "all_reduce", "ar",
    D_22,
    "exactly 4 ranks, all peer-accessible; one scratch slot per (parity, source rank); in place; cudagraph-safe",
    D_14,
    R4D_PRIO_AR_ONESHOT, cArExact4, ROW(tAr), nullptr, r4d_rad_ar_win_init, r4d_rad_ar_fini, r4d_rad_ar_oneshot_4rank_exact, nullptr, nullptr, nullptr, r4d_shape_all_reduce),

/* ---- Six-rank collectives and cyclic sparse6 expert GEMMs. */
{ "ar_twoshot_6rank_exact", "all_reduce", "ar",
  "all-reduce (sum), reduce-scatter + all-gather over P2P IPC scratch, per-block pipelined "
  "handshake",
  "exactly 6 ranks, all peer-accessible; messages above "
  R4D_XSTR(R4D_AR_WIDE_ONESHOT_MAX_ELEMS) " elements, two hops; shards as even as the word count "
  "allows (the first words % 6 take one more); shares the wide family's flag/seq/scratch set; in "
  "place; cudagraph-safe",
  "bf16 / fp16 / fp32 payload, fp32 accumulate in ascending rank order, bit-identical across ranks "
  "and to ar_oneshot_6rank_exact",
  RAD_DOMAIN_DEVICE, R4D_PRIO_AR_TWOSHOT,
  ROW(cArTsExact6), ROW(tAr), nullptr,
  r4d_rad_ar_init, r4d_rad_ar_fini, r4d_rad_ar_twoshot_6rank_exact, nullptr, nullptr, nullptr,
  r4d_shape_all_reduce },
{ "ar_gather_6rank", "all_gather", "ar",
  "all-gather, one-shot push over P2P IPC scratch, the wide family's per-block handshake",
  "exactly 6 ranks, all peer-accessible; y is [6 * numel] with rank r's input at r * numel, or "
  "row-interleaved [rows][6][row] when `row` is given; shares the wide family's "
  "flag/seq/scratch set; cudagraph-safe",
  "any payload -- the bytes are moved, never summed, so the (u32 id, f32 logit) pairs the "
  "vocab-parallel sampler gathers survive intact",
  RAD_DOMAIN_DEVICE, R4D_PRIO_AR_ONESHOT,
  ROW(cArGather6), ROW(tAr), nullptr,
  r4d_rad_ar_init, r4d_rad_ar_fini, r4d_rad_ar_gather_6rank, nullptr, nullptr, nullptr,
  r4d_shape_all_gather },
{ "ar_oneshot_6rank_exact", "all_reduce", "ar",
  "all-reduce (sum), one-shot push over P2P IPC scratch, per-block handshake",
  "exactly 6 ranks, all peer-accessible; one scratch slot per (parity, source rank); in place; "
  "above " R4D_XSTR(R4D_AR_WIDE_ONESHOT_MAX_ELEMS) " elements ar_twoshot_6rank_exact outranks it; "
  "cudagraph-safe",
  "bf16 / fp16 / fp32 payload, fp32 accumulate in ascending rank order, bit-identical across ranks",
  RAD_DOMAIN_DEVICE, R4D_PRIO_AR_ONESHOT,
  ROW(cArExact6), ROW(tAr), nullptr,
  r4d_rad_ar_init, r4d_rad_ar_fini, r4d_rad_ar_oneshot_6rank_exact, nullptr, nullptr, nullptr,
  r4d_shape_all_reduce },
{ "ar_hc_write_6rank", "ar_hc_write", "norm",
  "the six-rank exact all-reduce and the gated residual's write that follows it, in one kernel: "
  "h[s] += inj[s] * y over the reduced y",
  "exactly 6 ranks, all peer-accessible; exact wire only; n a multiple of 8 and y unpitched, "
  "because y is the message and a block pushes it as 16B words; the stream pitch a multiple of 8; "
  "hc 2..8; the wide one-shot's handshake, slots and block partition, on an instance keyed by "
  "its own M bound -- the wide family's flag/seq/slot discipline is what lets it share a stream, "
  "or an instance where the keys agree, with the plain all-reduce; cudagraph-safe",
  "bf16 throughout; the sum in fp32 in ascending rank order and rounded to bf16 exactly as the "
  "six-rank exact all-reduce stores it, and the write in hc_write's arithmetic over that bf16 "
  "value -- byte-identical to the pair it replaces",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cArHcWrite6), ROW(tAr), nullptr,
  r4d_rad_ar_hc_wide_init, r4d_rad_ar_fini, r4d_rad_ar_hc_write_6rank, nullptr, nullptr, nullptr,
  r4d_shape_ar_hc_write },
{ "ar_gather_hc_write_6rank", "ar_gather_hc_write", "norm",
  "moe_gather folded in front of the six-rank ar_hc_write: each block sums its words' tokens "
  "back from the routed experts' rows, keeps the result as its message and pushes it, and then "
  "reduces and writes exactly as ar_hc_write_6rank does",
  "exactly 6 ranks, all peer-accessible; exact wire only; n a multiple of 8, y unpitched and "
  "y_expert's pitch a multiple of 8, because both move as 16B words; top_k <= 64; the stream "
  "pitch a multiple of 8; hc 2..8; the wide one-shot's handshake and slots, on an instance keyed "
  "by its own M bound as ar_hc_write_6rank's is; the grid widened until a block's slot table fits "
  "in LDS, or the inverse table in the scratch where that would take more blocks than the "
  "reduction asks for; cudagraph-safe",
  "bf16 throughout; the gather's sums and narrows are moe_gather's (round-to-nearest-even, the "
  "shared arm's product rounded before the add), the sum in fp32 in ascending rank order and "
  "rounded to bf16 exactly as the six-rank exact all-reduce stores it, and the write in "
  "hc_write's arithmetic over that bf16 value -- byte-identical to the three kernels it replaces",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cArGatherHcWrite6), ROW(tAr), nullptr,
  r4d_rad_ar_hc_wide_init, r4d_rad_ar_fini, r4d_rad_ar_gather_hc_write_6rank,
  r4d_rad_ar_gather_hc_write_scratch, nullptr, nullptr,
  r4d_shape_ar_gather_hc_write, nullptr, r4d_fuse_ar_gather_hc_write },
{ "moe_gemm_iqr_sparse6", "moe_gemm_q_sparse6", "moe",
  "moe_gemm_q over experts stored as IQR weights, each at its codes' width in VRAM: a block serves "
  "one run of up to sixteen sorted rows against a group of the expert's 16-row tiles, a wave "
  "decoding each 128-K unit of its tile into int8 fragments through its own LDS just before the "
  "unit's WMMA steps against the run's activation rows; the (tile, run) grid inside the decode "
  "band, the run map in the op's scratch above it",
  "N a multiple of 16 per part with whole trellis runs across the weight, K a multiple of 128, group 128, at most "
  "512 experts; a computed trellis (tcq_code=mad) of one to six bits under one f32 scale a row",
  "i8 activation with an f32 scale per (row, 128 or 256 of K), each expert an IQR weight (codes, "
  "the code's constants) and its scales (f32 a row, f32 a 128-K block), /fwht128 against "
  "had_quant_act_i8g's activation; bf16 out, the product within f32 rounding",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cMoeGemmIqr), NOTUNE,
  nullptr, nullptr, r4d_rad_moe_gemm_iqr_sparse6, r4d_rad_moe_gemm_iqr_scratch,
  r4d_rad_layout_moe_iqr, r4d_rad_relayout_moe_iqr, nullptr, r4d_rad_unrelayout_moe_iqr },
{ "moe_gemm_w4a8i8_sparse6", "moe_gemm_q_sparse6", "moe",
  "moe_gemm_w4a8 against an INT8 activation: the same stored planes, the nibbles expanded to int8 "
  "levels for the iu8 WMMA and each scale group's int32 sum folded to f32",
  "as moe_gemm_w4a8",
  "i8 activation with an f32 scale per (row, 128 of K), bf16 out. dtype w4a8i8: symmetric int4 "
  "(codes -8..7) with a bf16 scale per (row, 128 of K); w4a8i8h the same plane rotated by a "
  "128-wide Hadamard along K, against had_quant_act_i8g; w4nl64a8i8h and w4nl32a8i8h the rotated "
  "plane with codes indexing libquant's w4nl levels and an E4M3 scale per (row, 64 or 32 of K) "
  "under a fixed 2^-13, each level read as the nearest of one int8 set (r4d_args.h, kW4nlI8)",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cMoeGemmW4I8), NOTUNE,
  nullptr, nullptr, r4d_rad_moe_gemm_w4a8i8_sparse6, r4d_rad_moe_gemm_w4a8_scratch,
  r4d_rad_layout_moe_w4, r4d_rad_relayout_moe_w4, nullptr, r4d_rad_unrelayout_moe_w4 },

ROW_DEV("ar_oneshot_8rank_exact", "all_reduce", "ar",
    D_22,
    "exactly 8 ranks, all peer-accessible; one scratch slot per (parity, source rank); in place; cudagraph-safe",
    D_14,
    R4D_PRIO_AR_ONESHOT, cArExact8, ROW(tAr), nullptr, r4d_rad_ar_init, r4d_rad_ar_fini, r4d_rad_ar_oneshot_8rank_exact, nullptr, nullptr, nullptr, r4d_shape_all_reduce),

ROW_DEV("ar_twoshot_3rank_ti8", "all_reduce", "ar",
    "all-reduce (sum), reduce-scatter + all-gather; both hops ride the tiered-int8 wire (double quant, the owner storing the decode of its own words) -- lossy",
    "exactly 3 ranks, all peer-accessible; groups of 32, split over the shards as evenly as they divide (the first groups % 3 take one more); under min_bytes the exact one-shot; cudagraph-safe",
    "bf16 / fp16 payload, int8 + fp16 scale + u32 record per group on the wire, fp32 accumulate in ascending rank order, bit-identical across ranks",
    R4D_PRIO_AR_ONESHOT, cArTi8Ts3, ROW(tAr), nullptr, r4d_rad_ar_init, r4d_rad_ar_fini, r4d_rad_ar_twoshot_3rank_ti8, nullptr, nullptr, nullptr, r4d_shape_all_reduce),

ROW_DEV("ar_twoshot_4rank_ti8", "all_reduce", "ar",
    "all-reduce (sum), reduce-scatter + all-gather; both hops ride the tiered-int8 wire (double quant, the owner storing the decode of its own words) -- lossy",
    "exactly 4 ranks, all peer-accessible; groups of 32 per shard (numel tiles 128); cudagraph-safe",
    "bf16 / fp16 payload, int8 + fp16 scale + u32 record per group on the wire, fp32 accumulate in ascending rank order, bit-identical across ranks",
    R4D_PRIO_AR_ONESHOT, cArTi8Ts4, ROW(tAr), nullptr, r4d_rad_ar_init, r4d_rad_ar_fini, r4d_rad_ar_twoshot_4rank_ti8, nullptr, nullptr, nullptr, r4d_shape_all_reduce),

/* The row above at `overlap` 1: the same entry point and the same arithmetic, a launch that leaves
 * the CUs to the compute running beside it (tArTs4Lane). */
ROW_DEV("ar_twoshot_4rank_ti8_lane", "all_reduce", "ar",
    "all-reduce (sum), reduce-scatter + all-gather on the tiered-int8 wire -- lossy; narrow launch beside compute",
    "exactly 4 ranks, all peer-accessible, overlap 1; groups of 32 per shard (numel tiles 128); cudagraph-safe",
    "bf16 / fp16 payload, int8 + fp16 scale + u32 record per group on the wire, fp32 accumulate in ascending rank order, bit-identical across ranks and to the wide row",
    R4D_PRIO_AR_ONESHOT + 1, cArTi8Ts4Lane, ROW(tArTs4Lane), nullptr, r4d_rad_ar_init, r4d_rad_ar_fini, r4d_rad_ar_twoshot_4rank_ti8, nullptr, nullptr, nullptr, r4d_shape_all_reduce),

/* ---------------------------------------------------------------------------------- GEMM ---- */
ROW_DEV("gemm_bf16_nt_m16", "gemm_nt", "gemm",
    "skinny GEMM C[M,N] = A[M,K] @ W[N,K]^T, split-K reduced in LDS",
    "M <= 16; K divisible by SK and K/SK by 256; N, K otherwise runtime",
    "bf16 A / W / C, fp32 accumulate, deterministic reduction",
    R4D_PRIO_GEMM_M16, cGemmNt, ROW(tGemmSkinny), r4d_tune_valid_gemm, nullptr, nullptr, r4d_rad_gemm_bf16_m16, nullptr, nullptr, nullptr, r4d_shape_gemm_nt),

ROW_DEV("gemm_bf16_nt_m64", "gemm_nt", "gemm",
    "skinny GEMM C[M,N] = A[M,K] @ W[N,K]^T with 16x16x16 WMMA, split-K reduced in LDS",
    "signed-int M, bounded row launches; K divisible by SK*16; N*K <= UINT32_MAX elements",
    "bf16 A / W / C, fp32 accumulate, deterministic reduction",
    R4D_PRIO_GEMM_SKINNY, cGemmNt64, ROW(tGemmSkinny), r4d_tune_valid_gemm, nullptr, nullptr, r4d_rad_gemm_bf16_m64, nullptr, nullptr, nullptr, r4d_shape_gemm_nt),

ROW_DEV("gemm_bf16_nt_tiled", "gemm_nt", "gemm",
    "the same GEMM at prefill row counts: eight waves a block over an LDS-staged 64-deep K tile, the next tile prefetched in registers while the current one is computed",
    "64 < M <= INT_MAX; N >= 128; K%64; bounded row launches; N*K <= UINT32_MAX elements",
    "bf16 A / W / C, fp32 accumulate. BYTE-IDENTICAL to gemm_bf16_nt_m64: the same WMMA sequence a tile and the same split count, the slices summed in the same order from 0.f",
    R4D_PRIO_GEMM_BF16_TILED, cGemmNtTiled, ROW(tGemmBf16Tiled), nullptr, nullptr, nullptr, r4d_rad_gemm_bf16_tiled, nullptr, nullptr, nullptr, r4d_shape_gemm_nt),

ROW_DEV("gemm_bf16_nt_f32_m16", "gemm_nt_f32", "gemm",
    "skinny GEMM C[M,N] = A[M,K] @ W[N,K]^T with f32 output, 16x16x16 WMMA split-K reduced in LDS",
    "M <= 16; K divisible by SK and K/SK by 256; bf16 A / W, f32 C",
    "bf16 A / W, fp32 accumulate and f32 C, deterministic reduction",
    R4D_PRIO_GEMM_M16, cGemmNtF32M16, ROW(tGemmSkinny), r4d_tune_valid_gemm, nullptr, nullptr, r4d_rad_gemm_bf16_m16, nullptr, nullptr, nullptr, r4d_shape_gemm_nt_f32),

ROW_DEV("gemm_bf16_nt_f32_m64", "gemm_nt_f32", "gemm",
    "skinny GEMM C[M,N] = A[M,K] @ W[N,K]^T with f32 output, 16x16x16 WMMA split-K reduced in LDS",
    "signed-int M, bounded row launches; K divisible by SK*16; bf16 A / W, f32 C",
    "bf16 A / W, fp32 accumulate and f32 C, deterministic reduction",
    R4D_PRIO_GEMM_SKINNY, cGemmNtF32M64, ROW(tGemmSkinny), r4d_tune_valid_gemm, nullptr, nullptr, r4d_rad_gemm_bf16_m64, nullptr, nullptr, nullptr, r4d_shape_gemm_nt_f32),

ROW_DEV("gemm_bf16_nt_f32_tiled", "gemm_nt_f32", "gemm",
    "the same f32-output GEMM at prefill row counts: eight waves a block over an LDS-staged 64-deep K tile",
    "64 < M <= INT_MAX; N >= 128; K%64; bounded row launches; bf16 A / W, f32 C",
    "bf16 A / W, fp32 accumulate and f32 C. BYTE-IDENTICAL to gemm_bf16_nt_f32_m64",
    R4D_PRIO_GEMM_BF16_TILED, cGemmNtF32Tiled, ROW(tGemmBf16Tiled), nullptr, nullptr, nullptr, r4d_rad_gemm_bf16_tiled, nullptr, nullptr, nullptr, r4d_shape_gemm_nt_f32),

ROW_DEV_NOTUNE("gemm_bf16_nt_multi", "gemm_nt_multi", "gemm",
    "up to three gemm_nt over one or two activations at one M and K, one launch",
    "M >= 1; K%16; N0, N1, N2 runtime; bf16",
    "bf16 A / W / C, fp32 accumulate; each slice's bytes are that gemm_nt's",
    R4D_PRIO_GEMM_SKINNY, cGemmNtMulti, r4d_rad_gemm_nt_multi, nullptr, nullptr, nullptr, nullptr),

/* The bf16 GEMM over a bf16x12 weight. The layout hook lays the four planes out for the kernel
 * (r4d_layout.cpp). No operand description: the weight is a stored form whose size the hook owns,
 * and a fill is no valid packed weight. */
ROW_DEV("gemm_bf16x12_nt_m16", "gemm_nt", "gemm",
    "gemm_bf16x12_nt_m64 at M <= 16, under its own name so the decode band has its own tuning entry",
    "M <= 16; K divisible by SK*32; N, K otherwise runtime",
    "bf16 A / C, bf16x12 W (12.25 bits a value, lossless), fp32 accumulate. BYTE-IDENTICAL to gemm_bf16_nt_m64 over the decoded weight at the same wv, sk and mb",
    R4D_PRIO_GEMM_M16, cGemmNtBf16x12M16, ROW(tGemmBf16x12), r4d_tune_valid_gemm_bf16x12, nullptr, nullptr, r4d_rad_gemm_bf16x12_m16, nullptr, r4d_rad_layout_bf16x12, r4d_rad_relayout_bf16x12, nullptr, r4d_rad_unrelayout_bf16x12),

ROW_DEV("gemm_bf16x12_nt_m64", "gemm_nt", "gemm",
    "skinny GEMM C[M,N] = A[M,K] @ W[N,K]^T over a bf16x12 weight: each B fragment rebuilt bit for bit from a sign-and-mantissa byte and a 4-bit exponent offset a value and its 32-block's exponent, or read from the escape table, then gemm_bf16_nt_m64's WMMA sequence, split and reduction",
    "any M -- MT row tiles a block and grid.y covers the rest; K divisible by SK*32; the PRE form at MB <= 2",
    "bf16 A / C, bf16x12 W (12.25 bits a value, lossless), fp32 accumulate. BYTE-IDENTICAL to gemm_bf16_nt_m64 over the decoded weight at the same wv, sk and mb, in either form",
    R4D_PRIO_GEMM_SKINNY, cGemmNtBf16x12, ROW(tGemmBf16x12), r4d_tune_valid_gemm_bf16x12, nullptr, nullptr, r4d_rad_gemm_bf16x12_m64, nullptr, r4d_rad_layout_bf16x12, r4d_rad_relayout_bf16x12, nullptr, r4d_rad_unrelayout_bf16x12),

/* The prefill row stores the weight with the same hooks: every band of an op reads one stored
 * form. */
ROW_DEV("gemm_bf16x12_nt_tiled", "gemm_nt", "gemm",
    "the same GEMM at prefill row counts: the weight rebuilt bit for bit into the op's scratch as bf16, then gemm_bf16_nt_tiled over it at gemm_bf16x12_nt_m64's untuned split",
    "M > 64; N >= 128; K a multiple of 64; scratch of N*K bf16",
    "bf16 A / C, bf16x12 W (12.25 bits a value, lossless), fp32 accumulate. BYTE-IDENTICAL to gemm_bf16x12_nt_m64 untuned, and to gemm_bf16_nt_tiled over the decoded weight at the same split",
    R4D_PRIO_GEMM_BF16_TILED, cGemmNtBf16x12Tiled, ROW(tGemmBf16Tiled), nullptr, nullptr, nullptr, r4d_rad_gemm_bf16x12_tiled, r4d_rad_gemm_bf16x12_tiled_scratch, r4d_rad_layout_bf16x12, r4d_rad_relayout_bf16x12, nullptr, r4d_rad_unrelayout_bf16x12),

ROW_DEV("gemm_w4a16_nt_m64", "gemm_nt_q", "gemm",
    "skinny GEMM with a 4-bit weight, 16x16x16 WMMA, split-K reduced in LDS",
    "M <= 64; N a multiple of 16; K divisible by SK*128; weight pre-permuted into fragment order",
    "f16 A, 4-bit W with an f16 scale and integer zero per 128 K, bf16 C, fp32 accumulate",
    R4D_PRIO_GEMM_SKINNY, cGemmNtW4, ROW(tGemmSkinny), r4d_tune_valid_gemm, nullptr, nullptr, r4d_rad_gemm_w4a16_m64, nullptr, r4d_rad_layout_w4, r4d_rad_relayout_w4, nullptr, r4d_rad_unrelayout_w4),

ROW_DEV("gemm_w5a16_nt_m64", "gemm_nt_q", "gemm",
    "skinny GEMM with a 5-bit asymmetric weight (ParoQuant int5), 16x16x16 f16 WMMA, split-K reduced in LDS; rows past 64 in chunks of 64, a partitioned weight (pb1/pb2) one launch a part",
    "N a multiple of 16; K divisible by SK*128; weight pre-permuted into fragment order, a nibble plane then a fifth-bit plane",
    "f16 A (parts side by side), 5-bit W with an f16 scale and integer zero per 128 K, bf16 C, fp32 accumulate",
    R4D_PRIO_GEMM_SKINNY, cGemmNtW5, ROW(tGemmSkinny), r4d_tune_valid_gemm, nullptr, nullptr, r4d_rad_gemm_w5a16_m64, nullptr, r4d_rad_layout_w5, r4d_rad_relayout_w5, nullptr, r4d_rad_unrelayout_w5),

ROW_DEV("gemm_w4a16_asym_nt_m64", "gemm_nt_q", "gemm",
    "skinny GEMM with a 4-bit ASYMMETRIC weight (z-lab's ParoQuant int4), the 5-bit row's kernel with no fifth-bit plane; rows past 64 in chunks of 64, a partitioned weight (pb1/pb2) one launch a part",
    "N a multiple of 16; K divisible by SK*128; weight pre-permuted into fragment order, unsigned nibbles",
    "f16 or bf16 A (parts side by side; bf16 is narrowed on load as cast_bf16_f16 does), 4-bit W with an f16 scale and integer zero per 128 K, bf16 C, fp32 accumulate",
    R4D_PRIO_GEMM_SKINNY, cGemmNtW4Asym, ROW(tGemmSkinny), r4d_tune_valid_gemm, nullptr, nullptr, r4d_rad_gemm_w4a16asym_m64, nullptr, r4d_rad_layout_w4, r4d_rad_relayout_w4, nullptr, r4d_rad_unrelayout_w4),

ROW_DEV("gemm_w4a8i8_tiled", "gemm_nt_q", "gemm",
    "the 4-bit ASYMMETRIC weight x int8 activation GEMM for prefill row counts (z-lab's ParoQuant int4): int8 WMMA over (code - zero), the weight and activation scales folded per 128 of K",
    "N a multiple of 16; K a multiple of 128; the activation scale per (row, 128 of K); weight in the f16 kernel's fragment order; a partitioned weight (pb1/pb2) one launch a part",
    "I8 A (parts side by side) with an f32 scale per (row, part, 128), 4-bit W with an f16 scale and integer zero per 128 K, bf16 C, int32 accumulate per 128 of K",
    R4D_PRIO_GEMM_SKINNY, cGemmNtW4A8I8, ROW(tGemmWpa8i8), nullptr, nullptr, nullptr, r4d_rad_gemm_w4a8i8_tiled, r4d_rad_gemm_mxfp4a8_tiled_scratch, r4d_rad_layout_w4, r4d_rad_relayout_w4, nullptr, r4d_rad_unrelayout_w4),

ROW_DEV("gemm_w5a8i8_tiled", "gemm_nt_q", "gemm",
    "the 5-bit ASYMMETRIC weight x int8 activation GEMM for prefill row counts (ParoQuant int5): int8 WMMA over (code - zero), the weight and activation scales folded per 128 of K",
    "N a multiple of 16; K a multiple of 128; the activation scale per (row, 128 of K); weight in the int5 kernel's two planes (nibbles, then fifth bits); a partitioned weight (pb1/pb2) one launch a part",
    "I8 A (parts side by side) with an f32 scale per (row, part, 128), 5-bit W with an f16 scale and integer zero per 128 K, bf16 C, int32 accumulate per 128 of K",
    R4D_PRIO_GEMM_SKINNY, cGemmNtW5A8I8, ROW(tGemmWpa8i8), nullptr, nullptr, nullptr, r4d_rad_gemm_w5a8i8_tiled, r4d_rad_gemm_mxfp4a8_tiled_scratch, r4d_rad_layout_w5, r4d_rad_relayout_w5, nullptr, r4d_rad_unrelayout_w5),

ROW_DEV("gemm_w8a16_nt_m64", "gemm_nt_q", "gemm",
    "skinny GEMM with an 8-bit weight, 16x16x16 WMMA, split-K reduced in LDS",
    "M <= 64; N a multiple of 16; K divisible by SK*128; weight pre-permuted into fragment order, one packed block per 32 K",
    "f16 A, 8-bit W with an f16 scale and integer zero per 128 K, bf16 C, fp32 accumulate",
    R4D_PRIO_GEMM_SKINNY, cGemmNtW8, ROW(tGemmSkinny), r4d_tune_valid_gemm, nullptr, nullptr, r4d_rad_gemm_w8a16_m64, nullptr, r4d_rad_layout_w8a16, r4d_rad_relayout_w8a16),

ROW_DEV("gemm_w4a8_nt_m64", "gemm_nt_q", "gemm",
    "skinny GEMM with a 4-bit weight and an 8-bit activation, 16x16x16 int8 WMMA, split-K reduced in LDS. dtype w4a8_asym takes the asymmetric grid, which reads the nibble UNSIGNED and needs the a_sum operand",
    "M <= 64; N a multiple of 16; K divisible by SK*128; weight pre-permuted into fragment order and SHARED byte for byte with gemm_w4a16_nt_m64; activation byte-shuffled inside each k step",
    "int8 A with an f32 per-row scale, 4-bit W with an f16 scale per 128 K, bf16 C, int32 accumulate per group",
    R4D_PRIO_GEMM_SKINNY, cGemmNtW4A8, ROW(tGemmSkinny), r4d_tune_valid_gemm, nullptr, nullptr, r4d_rad_gemm_w4a8_m64, nullptr, r4d_rad_layout_w4, r4d_rad_relayout_w4, nullptr, r4d_rad_unrelayout_w4),

/* ------------------------------------------------------------------------ block-scaled fp8
 *
 * These read block-scaled FP8 checkpoints as shipped: `<linear>.weight` F8_E4M3 [N][K] with
 * `<linear>.weight_scale_inv` BF16 on a [ceil(N/128)][ceil(K/128)] grid. No repacking or scale
 * conversion, so a .rad costs what the checkpoint does, instead of a bf16 dequantisation at twice
 * the weight bytes.
 */

/* The same narrow row with the short-prompt split rule (narrow_ksplit's `short_unsplit`), whose
 * declaration the model owns: the scratch hook matches, so the split the launch takes is the one
 * the arena was sized for. */

/* The same fold at every M: the narrow tile to 64 rows, past them the gated prefill tile (128
 * gate and 128 up rows against 64 activation rows a block), whose accumulators are the unfused
 * prefill GEMM's. An op name of its own, which the model declares when it wants the whole prompt
 * in the fold. */

ROW_DEV_NOTUNE("gemm_fp8a8_nt_m16", "gemm_nt_q", "gemm",
    "the narrow block-scaled E4M3 GEMM: a wave's 16 weight rows against up to four 16-token tiles with the fp8 WMMA, split-K over the call's scratch",
    "M <= 64; K a multiple of 128; N a multiple of 16",
    "E4M3 A with an f32 scale per (row, 128 K), E4M3 W with a bf16 scale per 128x128 block, bf16 C",
    R4D_PRIO_GEMM_FP8_M16, cGemmNtFp8A8M16, r4d_rad_gemm_fp8a8_m16, r4d_rad_gemm_fp8a8_m16_scratch, r4d_rad_layout_fp8_block, r4d_rad_relayout_fp8_block, nullptr, r4d_rad_unrelayout_fp8_block),

ROW_DEV_NOTUNE("gemm_fp8a8_tiled", "gemm_nt_q", "gemm",
    "the block-scaled E4M3 prefill GEMM: a 128x128 tile with the fp8 WMMA and the weight's block scale",
    "any M; K and N multiples of 128",
    "E4M3 A with an f32 scale per (row, 128 K), E4M3 W with a bf16 scale per 128x128 block, bf16 C",
    R4D_PRIO_GEMM_FP8_TILED, cGemmNtFp8A8Tiled, r4d_rad_gemm_fp8a8_tiled, nullptr, r4d_rad_layout_fp8_block, r4d_rad_relayout_fp8_block, nullptr, r4d_rad_unrelayout_fp8_block),

ROW_DEV_NOTUNE("gemm_i8a8_nt_m16", "gemm_nt_q", "gemm",
    "the narrow int8 GEMM: a wave's 16 weight rows against up to four 16-token tiles with the iu8 WMMA, split-K over the call's scratch, the weight's scale per row; an unchained launch instead takes the K-parallel tile (a block a 16-row weight tile, its waves across K, no split scratch), whose output is the product within f32 rounding",
    "M <= 64; K a multiple of 128; N a multiple of 16",
    "i8 A with an f32 scale per (row, 128 K), i8 W with a bf16 scale per ROW per 128 K, bf16 C; int32 accumulation within a 128-K block, folded to f32 at its end. dtype i8a8h: the weight rotated by a 128-wide Hadamard, the 1/128 in its scale, against had_quant_act_i8g's activation",
    R4D_PRIO_GEMM_I8_M16, cGemmNtI8A8M16, r4d_rad_gemm_i8a8_m16, r4d_rad_gemm_i8a8_m16_scratch, r4d_rad_layout_i8_block, r4d_rad_relayout_i8_block, nullptr, r4d_rad_unrelayout_i8_block),

ROW_DEV_NOTUNE("gemm_i8a8_multi_m16", "gemm_nt_q_multi", "gemm",
    "up to five gemm_i8a8_nt_m16 K-parallel tiles in one launch, a block a 16-row tile of one slice's weight; each slice's output is that linear's K-parallel bytes",
    "M <= 16; K a multiple of 128; each N a multiple of 16; every y 16-byte aligned",
    "gemm_i8a8_nt_m16's: i8 A with an f32 scale per (row, 128 K), i8 W with a bf16 scale per ROW per 128 K, bf16 C",
    R4D_PRIO_ONLY, cGemmNtQMultiI8, r4d_rad_gemm_i8a8_multi, nullptr, r4d_rad_layout_i8_multi, r4d_rad_relayout_i8_multi, nullptr, r4d_rad_unrelayout_i8_multi),

ROW_DEV_NOTUNE("gemm_i8a8_gated", "gemm_nt_q_gated", "gemm",
    "K-parallel int8 gate_up GEMM with fused SiLU + FWHT-128 + int8 group-128 quantisation: a block per 16-column tile runs KW waves on gate and KW on up, stages bf16(silu(g)*u) to scratch, and the 8th block of each 128-column group rotates and quantises into (q, q_scale)",
    "M <= 64; K a multiple of 128; N a multiple of 256; group 128; dtype i8a8h; act silu",
    "i8 A with f32 scale per (row, 128 K), fragment-order i8 W with bf16 scale per (row, 128 K), rotated int8 codes and f32 scales out; byte-identical to K-parallel gemm_i8a8 + gated_had_quant_i8g",
    R4D_PRIO_ONLY, cGemmNtQGatedI8, r4d_rad_gemm_i8a8_gated, r4d_rad_gemm_i8a8_gated_scratch, r4d_rad_layout_i8_block, r4d_rad_relayout_i8_block, nullptr, r4d_rad_unrelayout_i8_block),

ROW_DEV_NOTUNE("gemm_i8a8_quant_fp8", "gemm_nt_q_quant_fp8", "gemm",
    "K-parallel int8 GEMM with fused per-32 E4M3 activation quantisation: a block per 32-column group runs KW waves on each 16-row half, reduces in LDS, rounds to bf16, takes the 32-column absmax via one cross-half lane exchange, and writes E4M3 codes and f32 scales (ue8m0 optional) with no global scratch or atomics",
    "M <= 64; K a multiple of 128; N a multiple of 32; group 128; out_group 32; dtype i8a8h",
    "i8 A with f32 scale per (row, 128 K), fragment-order i8 W with bf16 scale per (row, 128 K), E4M3 codes and f32 scales out (plus optional bf16 y); byte-identical to K-parallel gemm_i8a8 + quant_act_fp8",
    R4D_PRIO_ONLY, cGemmNtQQuantFp8I8, r4d_rad_gemm_i8a8_quant_fp8, nullptr, r4d_rad_layout_i8_block, r4d_rad_relayout_i8_block, nullptr, r4d_rad_unrelayout_i8_block),

ROW_DEV_NOTUNE("gemm_i8a8_relu2_had_i8g", "gemm_nt_q_relu2_had_i8g", "gemm",
    "K-parallel int8 GEMM with fused clamped relu^2 + FWHT-128 + int8 group-128 quantisation: a block per 16-column tile stages bf16(relu2_clamped(bf16(x))) to scratch and the 8th block of each 128-column group rotates and quantises into (q, scale)",
    "M <= 64; K a multiple of 128; N a multiple of 128; group 128; dtype i8a8h",
    "i8 A with f32 scale per (row, 128 K), fragment-order i8 W with bf16 scale per (row, 128 K), rotated int8 codes and f32 scales out (plus optional bf16 y); byte-identical to K-parallel gemm_i8a8 + relu2_clamped_had_quant_i8g",
    R4D_PRIO_ONLY, cGemmNtQRelu2HadI8g, r4d_rad_gemm_i8a8_relu2_had_i8g, r4d_rad_gemm_i8a8_relu2_had_i8g_scratch, r4d_rad_layout_i8_block, r4d_rad_relayout_i8_block, nullptr, r4d_rad_unrelayout_i8_block),

ROW_DEV_NOTUNE("gemm_i8a8_tiled", "gemm_nt_q", "gemm",
    "the int8 prefill GEMM: a 128x128 tile with the iu8 WMMA and the weight's scale per row, eight a lane a tile in the fold",
    "any M; K and N multiples of 128",
    "i8 A with an f32 scale per (row, 128 K), i8 W with a bf16 scale per ROW per 128 K, bf16 C. dtype i8a8h: the weight rotated by a 128-wide Hadamard, the 1/128 in its scale, against had_quant_act_i8g's activation",
    R4D_PRIO_GEMM_I8_TILED, cGemmNtI8A8Tiled, r4d_rad_gemm_i8a8_tiled, nullptr, r4d_rad_layout_i8_block, r4d_rad_relayout_i8_block, nullptr, r4d_rad_unrelayout_i8_block),

ROW_DEV_NOTUNE("gemm_i8a8_row", "gemm_nt_q", "gemm",
    "gemm_i8a8_tiled over the container's own bytes: row-major int8 codes and a bf16 scale per (row, 128 of K), the prefill tile's MMA and fold. Named by w_rb 1, which the fragment rows do not read, so a text linear is unchanged. A per-request tower (vision-tower-placement ram) reads the weight where it lies; a fragment relayout cannot",
    "any M; K and N multiples of 128; group 128; w_rb 1; dtype i8a8",
    "i8 A with an f32 scale per (row, 128 K), i8 W row-major with a bf16 scale per row per 128 K, bf16 C",
    R4D_PRIO_GEMM_I8_M16 + 1, cGemmNtI8A8Row, r4d_rad_gemm_i8a8_row, nullptr, r4d_rad_layout_i8_rowmajor, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("gemm_iq8r_nt_m16", "gemm_nt_q", "gemm",
    "gemm_i8a8_nt_m16 at IQ8R's group: one scale per 256 of K on both sides, so the int32 sums run over a whole 256-byte staged tile and fold once; unchained, the K-parallel tile as there",
    "M <= 64; K a multiple of 256; N a multiple of 16",
    "i8 A with an f32 scale per (row, 256 K), rotated i8 W with a bf16 scale per ROW per 256 K, bf16 C; int32 accumulation within a 256-K block, folded to f32 at its end",
    R4D_PRIO_GEMM_I8_M16, cGemmNtIq8rM16, r4d_rad_gemm_i8a8_m16, r4d_rad_gemm_i8a8_m16_scratch, r4d_rad_layout_i8_block, r4d_rad_relayout_i8_block, nullptr, r4d_rad_unrelayout_i8_block),

ROW_DEV_NOTUNE("gemm_iq8r_tiled", "gemm_nt_q", "gemm",
    "gemm_i8a8_tiled at IQ8R's group: four staged tiles a scale block, one fold per 256 of K",
    "any M; K a multiple of 256; N a multiple of 128",
    "i8 A with an f32 scale per (row, 256 K), rotated i8 W with a bf16 scale per ROW per 256 K, bf16 C",
    R4D_PRIO_GEMM_I8_TILED, cGemmNtIq8rTiled, r4d_rad_gemm_i8a8_tiled, nullptr, r4d_rad_layout_i8_block, r4d_rad_relayout_i8_block, nullptr, r4d_rad_unrelayout_i8_block),

ROW_DEV_NOTUNE("gemm_i8a8_rb8_tiled", "gemm_nt_q", "gemm",
    "gemm_i8a8_tiled at a weight scale constant over 8 rows: one scale a lane a tile, the int32 accumulator started at 0x4B400000 so a slot reads as f32 with no conversion",
    "the i8 row's, at w_rb a multiple of 8",
    "i8 A with an f32 scale per (row, 128 K), i8 W with a bf16 scale per 8 ROWS per 128 K (each row of the plane holding its block's), bf16 C; dtype i8a8h as the i8 row",
    R4D_PRIO_GEMM_I8_TILED + 1, cGemmNtI8A8Rb8Tiled, r4d_rad_gemm_i8a8_rb8_tiled, nullptr, r4d_rad_layout_i8_block, r4d_rad_relayout_i8_block, nullptr, r4d_rad_unrelayout_i8_block),

ROW_DEV_NOTUNE("gemm_i8a8_rb32_tiled", "gemm_nt_q", "gemm",
    "gemm_i8a8_rb8_tiled at a weight scale per 32 rows: one scale a wave, a block fold in registers",
    "the i8 row's, at w_rb a multiple of 32",
    "i8 A with an f32 scale per (row, 128 K), i8 W with a bf16 scale per 32 ROWS per 128 K (each row of the plane holding its block's), bf16 C; dtype i8a8h as the i8 row",
    R4D_PRIO_GEMM_I8_TILED + 2, cGemmNtI8A8Rb32Tiled, r4d_rad_gemm_i8a8_rb32_tiled, nullptr, r4d_rad_layout_i8_block, r4d_rad_relayout_i8_block, nullptr, r4d_rad_unrelayout_i8_block),

ROW_DEV_NOTUNE("gemm_iqr_nt_m64", "gemm_nt_q", "gemm",
    "gemm_i8a8_nt_m16 over an IQR weight (r4d_iqr.h) kept at its codes' width: each wave fetches its 16 rows' codes a K tile ahead and decodes each 64-K supertile into its int8 fragments just before the supertile's WMMA steps (tables and trellis states from LDS)",
    "M <= 64; K a multiple of 256; N a multiple of 16, and of a trellis's run",
    "i8 A with an f32 scale per (row, 128 K), W an IQR form's codes, decoding to int8 values with a scale per row per 128 K (bf16, or E4M3 under an f32; on a tcq_rb trellis its block's), bf16 C; above 16 tokens the int8 narrow tile's split, accumulation and fold, so its output bytes; to 16 tokens -- to 64 for the computed trellis under one f32 scale a row or a bf16 scale a (row, 128), whose K-parallel tile takes up to four token tiles a block -- the product within f32 rounding",
    R4D_PRIO_GEMM_I8_M16, cGemmNtIqrM64, r4d_rad_gemm_iqr_m64, r4d_rad_gemm_iqr_m64_scratch, r4d_rad_layout_iqr, r4d_rad_relayout_iqr, nullptr, r4d_rad_unrelayout_iqr),

ROW_DEV_NOTUNE("gemm_iqr_gated", "gemm_nt_q_gated", "gemm",
    "gemm_iqr_nt_m64's GEMV and 16-token tile over a gate_up weight with gated_had_quant_i8g's pass in the epilogue: a block per 16-column tile of the gated output, the plain kernel's waves on the gate rows' tile and as many on the up rows', the product in the op's scratch and the last of a 128-column group's blocks to arrive rotating and quantising it, so the [M, 2n] bf16 plane and the quantiser's launch are gone",
    "M <= 16; K a multiple of 256; N a multiple of 256 (the gated width of the 128-column group), and of a trellis's run; act silu; an IQR weight's codes, gate rows then up rows",
    "i8 A with an f32 scale per (row, 128 K), W an IQR form's codes (as gemm_iqr_nt_m64), and the QUANTISER's outputs: int8 codes of the rotated product, an f32 scale per (row, 128 columns) and an optional bf16 product. Byte-identical to gemm_iqr_nt_m64 followed by gated_had_quant_i8g",
    R4D_PRIO_ONLY, cGemmNtQGatedIqr, r4d_rad_gemm_iqr_gated, r4d_rad_gemm_iqr_gated_scratch, r4d_rad_layout_iqr, r4d_rad_relayout_iqr, nullptr, r4d_rad_unrelayout_iqr, r4d_fuse_gemm_nt_q_gated_iqr),

ROW_DEV_NOTUNE("gemm_iqr_tiled", "gemm_nt_q", "gemm",
    "the prefill GEMM over an IQR weight: the call decodes the weight's codes into the int8 fragment plane in its scratch, once, and runs gemm_i8a8_tiled (or its rb8 / rb32 fold on a tcq_rb trellis) over it",
    "any M; K a multiple of 256 and N of 128",
    "as gemm_iqr_nt_m64, through the int8 prefill tile's arithmetic and output bytes",
    R4D_PRIO_GEMM_I8_TILED, cGemmNtIqrTiled, r4d_rad_gemm_iqr_tiled, r4d_rad_gemm_iqr_tiled_scratch, r4d_rad_layout_iqr, r4d_rad_relayout_iqr, nullptr, r4d_rad_unrelayout_iqr),

/* Band read off the entry point's own rejection tests, not a kernel-side row. */
ROW_DEV("gemm_w8a8_nt_m64", "gemm_nt_q", "gemm",
    "skinny GEMM with an 8-bit weight and an 8-bit activation: the promoted linears of the INT4 target (every down_proj, the attention o_proj) and lm_head",
    "M <= 64; N a multiple of 16; K divisible by SK*128; same fragment order as the 4-bit kernel at twice the radix; f16-ONLY scale plane, no zero point",
    "int8 A with an f32 per-row scale, int8 W with an f16 scale per 128 K, bf16 C",
    R4D_PRIO_GEMM_SKINNY, cGemmNtW8A8, ROW(tGemmSkinny), r4d_tune_valid_gemm, nullptr, nullptr, r4d_rad_gemm_w8a8_m64, nullptr, r4d_rad_layout_w8a8, r4d_rad_relayout_w8a8),

ROW_DEV("gemm_w2a8_nt", "gemm_nt_q", "gemm",
    "skinny GEMM with a 2-bit weight and an 8-bit activation -- the DFlash2 draft head",
    "N a multiple of 16; K divisible by SK*128; weight pre-permuted into fragment order, one packed block per 128 K; activation and its group sums from quant_act_i8's asum form",
    "int8 A with an f32 per-row scale, UNSIGNED 2-bit W with an f16 scale and integer zero per 128 K, bf16 C, int32 accumulate per group",
    R4D_PRIO_GEMM_SKINNY, cGemmNtW2A8, ROW(tGemmSkinny), r4d_tune_valid_gemm, nullptr, nullptr, r4d_rad_gemm_w2a8, nullptr, r4d_rad_layout_w2a8, r4d_rad_relayout_w2a8),

ROW_DEV("gemm_mxfp4a8_nt_m64", "gemm_nt_q", "gemm",
    "skinny GEMM with an OCP-MXFP4 weight and an fp8 activation, 16x16x16 fp8 WMMA",
    "M <= 64; N a multiple of 16; K divisible by SK*32; weight pre-permuted into fragment order (32 lanes x uint32 per n-tile/k-step), one E8M0 exponent per 32 K in [K/32][N] order, plus a per-row reference exponent",
    "e4m3 A with an f32 per-row scale, e2m1 W with an E8M0 scale per 32 K folded into the element against a per-row reference, bf16 C, fp32 accumulate",
    R4D_PRIO_GEMM_SKINNY, cGemmNtMxfp4A8, ROW(tGemmSkinny), r4d_tune_valid_gemm, nullptr, nullptr, r4d_rad_gemm_mxfp4a8_m64, nullptr, r4d_rad_layout_mxfp4, r4d_rad_relayout_mxfp4),

ROW_DEV_NOTUNE("gemm_mxfp4a8_gemv", "gemm_nt_q", "gemm",
    "the OCP-MXFP4 GEMM for ONE TO EIGHT rows: the weight streamed straight to registers and folded to e4m3 there, no LDS staging; WMMA when K is a multiple of 128, v_dot4 otherwise, chosen from K alone so a row's bits do not depend on M",
    "M <= 8; N a multiple of 16; K a multiple of 64; the skinny kernel's fragment-order weight, [K/32][N] E8M0 exponents and per-row reference exponent",
    D_4,
    R4D_PRIO_GEMM_MXGEMV, cGemmMxfp4A8Gemv, r4d_rad_gemm_mxfp4a8_gemv, nullptr, r4d_rad_layout_mxfp4, r4d_rad_relayout_mxfp4),

ROW_DEV_NOTUNE("gemm_mxfp4a8_gemv_wide", "gemm_nt_q", "gemm",
    "the gemv row's WMMA form at 9 to 64 rows: up to four 16-row tiles a wave over each weight word, so the weight streams once from DRAM to registers whatever the row count; no LDS staging",
    "9 <= M <= 64; K a multiple of 128; N a multiple of 16; the skinny kernel's fragment-order weight, [K/32][N] E8M0 exponents and per-row reference exponent",
    D_4,
    R4D_PRIO_GEMM_MXGEMV, cGemmMxfp4A8GemvWide, r4d_rad_gemm_mxfp4a8_gemv, nullptr, r4d_rad_layout_mxfp4, r4d_rad_relayout_mxfp4),

ROW_DEV("gemm_mxfp4a8_decode", "gemm_nt_q", "gemm",
    "the OCP-MXFP4 GEMM for the DECODE band: split-K across workgroups with a fused last-arriver reduction, the weight unpacked through LDS, streaming weight loads",
    "M <= 128; N a multiple of 16; K a multiple of 64; the skinny kernel's fragment-order weight, [K/32][N] E8M0 exponents and per-row reference exponent; the split partial in the op's scratch",
    D_4,
    R4D_PRIO_GEMM_MXDEC, cGemmMxfp4A8Decode, ROW(tGemmMxfp4Decode), nullptr, nullptr, nullptr, r4d_rad_gemm_mxfp4a8_decode, r4d_rad_gemm_mxfp4a8_decode_scratch, r4d_rad_layout_mxfp4, r4d_rad_relayout_mxfp4),

ROW_DEV("gemm_mxfp4a8_decode_shortk", "gemm_nt_q", "gemm",
    "the decode row's kernel at 33 to 64 rows of a wide, short weight (N >= 8192, K <= 2560), where its split-K beats gemv_wide, whose blocks there spend more on the cross-wave reduction than on the WMMAs",
    "33 <= M <= 64; 8192 <= N <= 36864, a multiple of 16; K <= 2560, a multiple of 64; the skinny kernel's fragment-order weight, [K/32][N] E8M0 exponents and per-row reference exponent; the split partial in the op's scratch",
    D_4,
    R4D_PRIO_GEMM_MXDEC_SHORTK, cGemmMxfp4A8DecodeShortK, ROW(tGemmMxfp4Decode), nullptr, nullptr, nullptr, r4d_rad_gemm_mxfp4a8_decode, r4d_rad_gemm_mxfp4a8_decode_scratch, r4d_rad_layout_mxfp4, r4d_rad_relayout_mxfp4),

ROW_DEV("gemm_mxfp4a8_tiled", "gemm_nt_q", "gemm",
    "the OCP-MXFP4 GEMM tiled for PREFILL row counts: the activation re-tiled into fragment order in the op's scratch, its fragments read straight into registers, the weight unpacked once per K slab into LDS for a 256-row block",
    "any M; N a multiple of 16; K a multiple of 64; the skinny kernel's fragment-order weight, [K/32][N] E8M0 exponents and per-row reference exponent; the re-tiled activation in the op's scratch",
    D_4,
    R4D_PRIO_GEMM_TILED, cGemmMxfp4A8Tiled, ROW(tGemmMxfp4Tiled), nullptr, nullptr, nullptr, r4d_rad_gemm_mxfp4a8_tiled, r4d_rad_gemm_mxfp4a8_tiled_scratch, r4d_rad_layout_mxfp4, r4d_rad_relayout_mxfp4),

/* Band read off the entry point's own rejection tests. */
ROW_DEV("gemm_w4a8_prefill", "gemm_nt_q", "gemm",
    "the 4-bit GEMM for PREFILL row counts, where the matrix pipe rather than the weight stream is the constraint: the activation is stored half-major in LDS so one ds_load_b128 fetches two k steps, and the group fold is plain v_fmac_f32 so the VOPD packer can pair it",
    "any M; N a multiple of the variant's BN (256 at the default); K a multiple of the scale group",
    "int8 A with an f32 per-row scale, signed 4-bit W with an f16 scale per 128 K, bf16 C",
    R4D_PRIO_GEMM_PREFILL, cGemmW4A8Prefill, ROW(tGemmPrefill), nullptr, nullptr, nullptr, r4d_rad_gemm_w4a8_prefill, nullptr, r4d_rad_layout_w4, r4d_rad_relayout_w4, nullptr, r4d_rad_unrelayout_w4),

/* Band read off the entry point's own rejection tests. */
ROW_DEV("gemm_w4a8_tiled", "gemm_nt_q", "gemm",
    "the 4-bit GEMM tiled for large M, where the skinny kernel gives a block 64 rows and so re-reads the weight M/64 times. dtype w4a8_asym takes the asymmetric grid and needs a_sum",
    "any M; N a multiple of 256; K a multiple of the scale group; same packed weight and same pre-shuffled activation as the skinny kernel",
    "int8 A with an f32 per-row scale, 4-bit W with an f16 scale per 128 K, bf16 C",
    R4D_PRIO_GEMM_TILED, cGemmW4A8Tiled, ROW(tGemmTiled), nullptr, nullptr, nullptr, r4d_rad_gemm_w4a8_tiled, nullptr, r4d_rad_layout_w4, r4d_rad_relayout_w4, nullptr, r4d_rad_unrelayout_w4),

/* Band read off the entry point's own rejection tests. */
ROW_DEV("gemm_w8a8_tiled", "gemm_nt_q", "gemm",
    "the 8-bit GEMM tiled for large M; inherits the 4-bit kernel's unpack-at-staging path, whose LDS buffer already holds bytes",
    "any M; N a multiple of 256; K a multiple of the scale group",
    "int8 A with an f32 per-row scale, int8 W with an f16 scale per 128 K, bf16 C",
    R4D_PRIO_GEMM_TILED, cGemmW8A8Tiled, ROW(tGemmTiled), nullptr, nullptr, nullptr, r4d_rad_gemm_w8a8_tiled, nullptr, r4d_rad_layout_w8a8, r4d_rad_relayout_w8a8),


ROW_DEV_NOTUNE("scale_rows_bf16", "scale_rows", "elem",
    "one scalar a row, optionally through a sigmoid, broadcast across the row",
    "any M and n; the scalar stream is [M] or [M, 1]",
    "bf16 in and out, fp32 arithmetic",
    R4D_PRIO_ONLY, cScaleRows, r4d_rad_scale_rows, nullptr, nullptr, nullptr, r4d_shape_scale_rows),

ROW_DEV_NOTUNE("relu2_clamped_bf16", "relu2_clamped", "elem",
    "Mistral's clamped_relu2: max(limit tanh(x / limit), 0)^2, with `round` the clamp rounded to bf16 before the square (NemoChonk's routed experts), else one rounding (its shared expert and dense FFN)",
    "any M and n, each operand at its own row pitch; eight columns a thread at 16-byte pitches and bases, else one; a flat grid-stride launch, so a routed step's 10 x tokens rows need no second form",
    "bf16 in and out, f32 arithmetic (device tanhf: within one bf16 ulp of libref's)",
    R4D_PRIO_ONLY, cRelu2Clamped, r4d_rad_relu2_clamped, nullptr, nullptr, nullptr, r4d_shape_unary),

ROW_DEV_NOTUNE("relu2_clamped_quant_fp8_g32", "relu2_clamped_quant_fp8", "quant",
    "fused clamped_relu2 + per-32 E4M3 activation quantiser (optional ue8m0 power-of-two scales and optional bf16 output) for MXFP4 routed experts",
    "n a multiple of 32 and group 32; four 8-lane sub-groups per wave, flat grid-stride over (row, group_32)",
    "bf16 in, E4M3 codes + f32 scale per (row, 32 columns), optional bf16 out; matches relu2_clamped + quant_act_fp8(group=32)",
    R4D_PRIO_ONLY, cQuantActFp8G32, r4d_rad_relu2_clamped_quant_fp8, nullptr, nullptr, nullptr, r4d_shape_relu2_clamped_quant_fp8),

ROW_DEV_NOTUNE("relu2_clamped_had_quant_i8g", "relu2_clamped_had_quant_i8g", "quant",
    "fused clamped_relu2 + width-128 FWHT + per-128 int8 activation quantiser (optional unrotated bf16 output) for IQ8R shared and dense FFNs",
    "n a multiple of 128 and group 128; one wave32 per 128-column group, zero LDS, flat grid-stride over (row, group_128)",
    "bf16 in, int8 codes + f32 scale per (row, 128 columns), optional unrotated bf16 out; matches relu2_clamped + had_quant_act_i8g",
    R4D_PRIO_ONLY, cHadQuantActFp8, r4d_rad_relu2_clamped_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_relu2_clamped_had_quant_i8g),

ROW_DEV_NOTUNE("relu2_clamped_had_quant_iq8r", "relu2_clamped_had_quant_i8g", "quant",
    "relu2_clamped_had_quant_i8g at IQ8R's 256-column scale group (each 128-column half rotated independently, one int8 scale per pair)",
    "n a multiple of 256 and group 256; one wave32 per 256-column group, zero LDS, flat grid-stride over (row, group_256)",
    "bf16 in, int8 codes + f32 scale per (row, 256 columns), optional unrotated bf16 out; matches relu2_clamped + had_quant_act_i8g(group=256)",
    R4D_PRIO_ONLY, cHadQuantActIq8r, r4d_rad_relu2_clamped_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_relu2_clamped_had_quant_i8g),

ROW_DEV_NOTUNE("wres_read_bf16", "wres_read", "norm",
    "NemoChonk's wide-residual read port: y = sum_k round(sigmoid(r_k)) s_k over the packed streams, f32 sum in stream order, one rounding",
    "any M and n, streams 1..8; the logits f32 or bf16, read by every thread; eight columns a thread at 16-byte pitches",
    "bf16 streams and output, f32 or bf16 logits, f32 arithmetic",
    R4D_PRIO_ONLY, cWres, r4d_rad_wres_read, nullptr, nullptr, nullptr, r4d_shape_wres_read),

ROW_DEV_NOTUNE("wres_read_had_quant_i8g", "wres_read_had_quant_i8g", "quant",
    "fused wide-residual read + RMSNorm + width-128 FWHT + per-128 int8 quantiser (optional unrotated bf16 output)",
    "n a multiple of 128, streams 1..8, group 128; register-cached single read of streams for n <= 4096 with 32B LDS",
    "bf16 streams, f32/bf16 logits and gain, int8 codes + f32 scale per (row, 128 columns), optional unrotated bf16 out",
    R4D_PRIO_ONLY, cWresHadQuantI8g, r4d_rad_wres_read_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_wres_read_had_quant_i8g),

ROW_DEV_NOTUNE("wres_read_had_quant_i8g_dual", "wres_read_had_quant_i8g_dual", "quant",
    "two fused wide-residual read + RMSNorm + width-128 FWHT + per-128 int8 quantiser ports sharing one read of the wide-residual streams",
    "n a multiple of 128, streams 1..8, group 128; single read of streams for both ports with 64B LDS",
    "bf16 streams, f32/bf16 logits and gains, two sets of int8 codes + f32 scales + optional unrotated bf16 out; byte-identical to two wres_read_had_quant_i8g ops",
    R4D_PRIO_ONLY, cWresHadQuantI8g, r4d_rad_wres_read_had_quant_i8g_dual, nullptr, nullptr, nullptr, r4d_shape_wres_read_had_quant_i8g_dual),

ROW_DEV_NOTUNE("wres_read_had_quant_iq8r", "wres_read_had_quant_i8g", "quant",
    "wres_read_had_quant_i8g at IQ8R's 256-column scale group (each 128-column half rotated independently, one int8 scale per pair)",
    "n a multiple of 256, streams 1..8, group 256; register-cached single read of streams for n <= 6144 with 32B LDS",
    "bf16 streams, f32/bf16 logits and gain, int8 codes + f32 scale per (row, 256 columns), optional unrotated bf16 out",
    R4D_PRIO_ONLY, cWresHadQuantIq8r, r4d_rad_wres_read_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_wres_read_had_quant_i8g),

ROW_DEV_NOTUNE("wres_read_had_quant_iq8r_dual", "wres_read_had_quant_i8g_dual", "quant",
    "wres_read_had_quant_i8g_dual at IQ8R's 256-column scale group (each 128-column half rotated independently, one int8 scale per pair)",
    "n a multiple of 256, streams 1..8, group 256; single read of streams for both ports with 64B LDS",
    "bf16 streams, f32/bf16 logits and gains, two sets of int8 codes + f32 scales + optional unrotated bf16 out; byte-identical to two wres_read_had_quant_iq8r ops",
    R4D_PRIO_ONLY, cWresHadQuantIq8r, r4d_rad_wres_read_had_quant_i8g_dual, nullptr, nullptr, nullptr, r4d_shape_wres_read_had_quant_i8g_dual),

ROW_DEV_NOTUNE("gdp_gate_norm_had_quant_i8g", "gdp_gate_norm_had_quant_i8g", "quant",
    "fused GDP output tail: silu(z)*o in f32, per-64-dim head RMSNorm, per-channel gain, single bf16 round, FWHT128, and per-128 int8 quantiser",
    "n a multiple of 128, head_dim 64, group 128; one wave32 per 2 heads (128 cols), zero LDS",
    "bf16 z and o, f32/bf16 gain, int8 codes + f32 scale per (row, 128 columns), optional unrotated bf16 out",
    R4D_PRIO_ONLY, cGdpGateNormHadQuantI8g, r4d_rad_gdp_gate_norm_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_gdp_gate_norm_had_quant_i8g),

ROW_DEV_NOTUNE("wres_write_bf16", "wres_write", "norm",
    "NemoChonk's wide-residual write port, in place: s_k = round(round(s_k gamma_k) + U beta_k), U = u or round(u + u2), the coefficients from the write and retention logits rounded to bf16",
    "any M and n, streams 1..8, optional u2; eight columns a thread at 16-byte pitches",
    "bf16 branch outputs and streams, f32 or bf16 logits, f32 arithmetic",
    R4D_PRIO_ONLY, cWres, r4d_rad_wres_write, nullptr, nullptr, nullptr, r4d_shape_wres_write),

ROW_DEV_NOTUNE("router_sigmoid_topk_f32", "router_sigmoid_topk", "moe",
    "RDNA4 DPP sigmoid correction-bias routing, one wave32 per row",
    "single group, experts <= 512, top_k <= 32",
    "f32 logits, bias and weights; i32 ids",
    R4D_PRIO_ONLY, cRouterSigmoid, r4d_rad_router_sigmoid_topk, nullptr, nullptr, nullptr, r4d_shape_router_sigmoid_topk),

ROW_DEV_NOTUNE("router_sigmoid_topk_scatter_f32", "router_sigmoid_topk_scatter", "moe",
    "RDNA4 DPP sigmoid correction-bias routing, stable counting sort and optional ungated shared gate in one launch",
    "single group, experts <= 512, top_k <= 32, M*top_k <= 1024",
    "f32 logits, bias and weights; i32 ids, sorted slots, offsets, counts and optional inverse; bf16 gate",
    R4D_PRIO_ONLY, cRouterSigmoidScatter, r4d_rad_router_sigmoid_topk_scatter, nullptr, nullptr, nullptr, r4d_shape_router_sigmoid_topk_scatter, nullptr, r4d_fuse_router_sigmoid_topk_scatter),

ROW_DEV("router_sigmoid_gemm_topk_scatter_bf16", "router_sigmoid_gemm_topk_scatter", "moe",
    "bf16 router GEMM (f32 logits), RDNA4 DPP sigmoid correction-bias routing and stable counting sort in one launch -- the last workgroup of the GEMM ranks and sorts",
    "M <= 64 and M*top_k <= 1024; n_expert <= 512, top_k <= min(n_expert, 32); K a multiple of 16",
    "bf16 activation and router weight, optional f32 bias; f32 logits and weights, i32 ids, sorted slots, offsets, counts and optional inverse out",
    R4D_PRIO_ONLY, cRouterSigmoidGemmTopkScatter, NOTUNE, r4d_rad_router_sigmoid_gemm_topk_scatter_init, r4d_rad_router_sigmoid_gemm_topk_scatter_fini, r4d_rad_router_sigmoid_gemm_topk_scatter, nullptr, nullptr, nullptr, r4d_shape_router_sigmoid_gemm_topk_scatter),

ROW_DEV("router_gemm_topk_scatter_bf16", "router_gemm_topk_scatter", "moe",
    "the router GEMM, its top-k and the stable counting sort in one launch -- the last workgroup of the GEMM ranks -- and optionally the shared expert's one-column gate beside it",
    "M <= 64 and M*top_k <= 1024; n_expert <= 512, top_k <= min(n_expert, 32); K a multiple of 16 times the split the bf16 skinny GEMM's law picks",
    "bf16 activation and weights, fp32 accumulate; bf16 logits, gate and weights, i32 ids, sorted slots, offsets and counts out",
    R4D_PRIO_ONLY, cRouterGemmTopkScatter, NOTUNE, r4d_rad_router_gemm_topk_scatter_init, r4d_rad_router_gemm_topk_scatter_fini, r4d_rad_router_gemm_topk_scatter, nullptr, nullptr, nullptr, r4d_shape_router_gemm_topk_scatter),

ROW_DEV_NOTUNE("moe_scatter_i32", "moe_scatter", "moe",
    "a stable counting sort of the routing slots by expert, with the offsets and the histogram",
    "n_expert <= 256; one launch at M*top_k <= 1024 and four above it, and the four exist to keep the sort stable without an atomic deciding the order",
    "i32 throughout",
    R4D_PRIO_ONLY, cMoeScatter, r4d_rad_moe_scatter, r4d_rad_moe_scatter_scratch, nullptr, nullptr, r4d_shape_moe_scatter),

ROW_DEV_NOTUNE("moe_scatter_inv_i32", "moe_scatter_inv", "moe",
    "moe_scatter's stable counting sort, also writing every slot's row in the sort",
    "n_expert <= 512; one launch at M*top_k <= 1024 and three above it",
    "i32 throughout",
    R4D_PRIO_ONLY, cMoeScatter, r4d_rad_moe_scatter_inv, r4d_rad_moe_scatter_scratch, nullptr, nullptr, r4d_shape_moe_scatter_inv),

ROW_DEV_NOTUNE("moe_gemm_mxfp4a8", "moe_gemm_q", "moe",
    "canonical MXFP4 experts decoded in packed words into exact FP8 WMMA tiles, scales folded per 32 values",
    "K multiple 128, parity tables, token and sorted order, parts and narrower odd experts, a_group 128 or 32",
    "E2M1 and E8M0 weights, E4M3 activations and f32 scales, bf16 output",
    R4D_PRIO_ONLY, cMoeMx, r4d_rad_moe_mxfp4, nullptr, r4d_rad_layout_moe_mxfp4, nullptr, r4d_shape_moe_mxfp4),

ROW_DEV_NOTUNE("moe_mxfp4_relu2_fp8", "moe_gemm_q_relu2_fp8", "moe",
    "fused canonical MXFP4 grouped GEMM + clamped relu^2 + per-32 E4M3 activation quantisation across both decode (small/expert-major) and prefill (P64/pipelined), reusing K-loop LDS to avoid intermediate bf16 DRAM traffic and relu2_clamped_quant_fp8 launches",
    "N multiple 32, K multiple 128, group 128, parts 1, out_group 32, n_expert 2..512, a_order token, dtype mxfp4a8, a_group 128 or 32",
    "E2M1 and E8M0 weights, E4M3 activations and f32 scales; E4M3 codes [T, N] and f32 scales [T, N/32] out (ue8m0 optional); byte-identical to moe_gemm_mxfp4a8 followed by relu2_clamped_quant_fp8",
    R4D_PRIO_ONLY, cMoeMxRelu2Fp8, r4d_rad_moe_mxfp4_relu2_fp8, nullptr, r4d_rad_layout_moe_mxfp4, nullptr, shape_moe_mxfp4_relu2_fp8),

ROW_DEV_NOTUNE("moe_gemm_w4a8", "moe_gemm_q", "moe",
    "grouped FOUR-BIT GEMM: signed I4 in 16-column/64-K fragment tiles, loaded directly into WMMA registers for one-token routing or staged through LDS otherwise; codebook formats keep row-major packed nibbles expanded to E4M3, with the fp8 kernel's WMMA arithmetic",
    "N a multiple of 64, K a multiple of 128, group 128; the same 16-row/32-row band, and the same argument for it",
    "E4M3 activation with an f32 scale per 128 of K, symmetric int4 weight (codes -8..7) with a bf16 scale per row per 128 of K, bf16 out; dtype w4a8h is the same plane with a 128-wide Hadamard rotation along K baked into both, and pairs with had_quant_act_fp8; dtype w4nla8h is w4a8h with the codes indexing libquant's w4nl levels, and w4nl64a8h / w4nl32a8h are w4nla8h with an E4M3 scale per row per 64 / 32 of K under a fixed 2^-13; w5nl64a8h is w4nl64a8h with five-bit codes into libquant's w5nl levels, a sign bit plane after each row's nibbles",
    R4D_PRIO_ONLY, cMoeGemmW4, r4d_rad_moe_gemm_w4a8, r4d_rad_moe_gemm_w4a8_scratch, r4d_rad_layout_moe_w4, r4d_rad_relayout_moe_w4, nullptr, r4d_rad_unrelayout_moe_w4),

ROW_DEV_NOTUNE("moe_gemm_w4a8_mod4", "moe_gemm_q_mod4", "moe",
    "moe_gemm_w4a8 over four classes of experts by number mod 4: the same kernel, each run reading its class's table",
    "as moe_gemm_w4a8, every class",
    "as moe_gemm_w4a8",
    R4D_PRIO_ONLY, cMoeGemmW4, r4d_rad_moe_gemm_w4a8_mod4, r4d_rad_moe_gemm_w4a8_scratch, r4d_rad_layout_moe_w4_mod4, r4d_rad_relayout_moe_w4_mod4, nullptr, r4d_rad_unrelayout_moe_w4_mod4),

ROW_DEV_NOTUNE("moe_gemm_i8a8", "moe_gemm_q", "moe",
    "the grouped routed-expert GEMM at int8 codes on both sides, with the iu8 WMMA: a 128-K block's int32 sums folded to f32 at its end under the weight's scale per row",
    "N a multiple of 64, K a multiple of 128, group 128; the down projection's 256-column tile where every class is whole ones",
    "i8 activation with an f32 scale per (row, 128 of K), i8 weight row-major with a bf16 scale per (row, 128 of K), bf16 out. dtype i8a8h: the weight rotated by a 128-wide Hadamard along K, the 1/128 in its scale, against had_quant_act_i8g's activation",
    R4D_PRIO_ONLY, cMoeGemmI8, r4d_rad_moe_gemm_i8a8, r4d_rad_moe_gemm_q_scratch, r4d_rad_layout_moe_i8, nullptr, r4d_shape_moe_gemm_i8),

ROW_DEV_NOTUNE("moe_gemm_i8a8_gated", "moe_gemm_q_gated", "moe",
    "fused moe_gemm_i8a8 gate_up + SiLU + FWHT-128 + int8 group-128 quantisation: sdot4 gate+up paired in decode and 8-wave 64x(128+128) WMMA in prefill, eliminating the intermediate bf16 plane and gated_had_quant_i8g launch",
    "N a multiple of 256 (parts 2), K a multiple of 128, group 128, n_expert <= 512, a_order token, dtype i8a8h",
    "byte-identical to moe_gemm_i8a8 followed by gated_had_quant_i8g: int8 rotated codes [T, N/2] and f32 scales [T, N/256]",
    R4D_PRIO_ONLY, cMoeGemmI8Gated, r4d_rad_moe_gemm_i8a8_gated, r4d_rad_moe_gemm_q_scratch, r4d_rad_layout_moe_i8, nullptr, r4d_shape_moe_gemm_i8_gated),

ROW_DEV_NOTUNE("moe_gemm_i8a8_mod4", "moe_gemm_q_mod4", "moe",
    "moe_gemm_i8a8 over four classes of experts by number mod 4: the same kernel, each run reading its class's table",
    "as moe_gemm_i8a8, every class",
    "as moe_gemm_i8a8",
    R4D_PRIO_ONLY, cMoeGemmI8, r4d_rad_moe_gemm_i8a8_mod4, r4d_rad_moe_gemm_q_scratch, r4d_rad_layout_moe_i8_mod4, nullptr, r4d_shape_moe_gemm_i8_mod4),

ROW_DEV_NOTUNE("moe_gemm_iqr", "moe_gemm_q", "moe",
    "moe_gemm_q over experts stored as IQR weights, each at its codes' width in VRAM: a block serves one run of up to sixteen sorted rows against a group of the expert's 16-row tiles, a wave decoding each 128-K unit of its tile into int8 fragments through its own LDS just before the unit's WMMA steps against the run's activation rows; the (tile, run) grid inside the decode band, the run map in the op's scratch above it",
    "N a multiple of 16 per part with whole trellis runs across the weight, K a multiple of 128, group 128, at most 512 experts; a computed trellis (tcq_code=mad) of one to six bits under one f32 scale a row",
    "i8 activation with an f32 scale per (row, 128 or 256 of K), each expert an IQR weight (codes, the code's constants) and its scales (f32 a row, f32 a 128-K block), /fwht128 against had_quant_act_i8g's activation; bf16 out, the product within f32 rounding",
    R4D_PRIO_ONLY, cMoeGemmIqr, r4d_rad_moe_gemm_iqr, r4d_rad_moe_gemm_iqr_scratch, r4d_rad_layout_moe_iqr, r4d_rad_relayout_moe_iqr, nullptr, r4d_rad_unrelayout_moe_iqr),

ROW_DEV_NOTUNE("moe_gemm_iqr_mod4", "moe_gemm_q_mod4", "moe",
    "moe_gemm_iqr over four classes of experts by number mod 4: the same kernel, each run reading its class's table",
    "as moe_gemm_iqr, every class",
    "as moe_gemm_iqr",
    R4D_PRIO_ONLY, cMoeGemmIqr, r4d_rad_moe_gemm_iqr_mod4, r4d_rad_moe_gemm_iqr_scratch, r4d_rad_layout_moe_iqr_mod4, r4d_rad_relayout_moe_iqr_mod4, nullptr, r4d_rad_unrelayout_moe_iqr_mod4),

ROW_DEV_NOTUNE("moe_gemm_w4a8i8", "moe_gemm_q", "moe",
    "moe_gemm_w4a8 against an INT8 activation: the same stored planes, the nibbles expanded to int8 levels for the iu8 WMMA and each scale group's int32 sum folded to f32",
    "as moe_gemm_w4a8",
    "i8 activation with an f32 scale per (row, 128 of K), bf16 out. dtype w4a8i8: symmetric int4 (codes -8..7) with a bf16 scale per (row, 128 of K); w4a8i8h the same plane rotated by a 128-wide Hadamard along K, against had_quant_act_i8g; w4nl64a8i8h and w4nl32a8i8h the rotated plane with codes indexing libquant's w4nl levels and an E4M3 scale per (row, 64 or 32 of K) under a fixed 2^-13, each level read as the nearest of one int8 set (r4d_args.h, kW4nlI8)",
    R4D_PRIO_ONLY, cMoeGemmW4I8, r4d_rad_moe_gemm_w4a8i8, r4d_rad_moe_gemm_w4a8_scratch, r4d_rad_layout_moe_w4, r4d_rad_relayout_moe_w4, nullptr, r4d_rad_unrelayout_moe_w4),

ROW_DEV_NOTUNE("moe_gemm_w4a8i8_mod4", "moe_gemm_q_mod4", "moe",
    "moe_gemm_w4a8i8 over four classes of experts by number mod 4: the same kernel, each run reading its class's table",
    "as moe_gemm_w4a8i8, every class",
    "as moe_gemm_w4a8i8",
    R4D_PRIO_ONLY, cMoeGemmW4I8, r4d_rad_moe_gemm_w4a8i8_mod4, r4d_rad_moe_gemm_w4a8_scratch, r4d_rad_layout_moe_w4_mod4, r4d_rad_relayout_moe_w4_mod4, nullptr, r4d_rad_unrelayout_moe_w4_mod4),

ROW_DEV_NOTUNE("moe_gemm_bf16", "moe_gemm", "moe",
    "the grouped GEMM with unquantised experts: one run of expert-sorted rows a block, bf16 WMMA over an LDS-staged 64-deep K pass with the next one prefetched in registers",
    "N a multiple of 64, K a multiple of 64; the 16-row decode tiles and the 32-row run-aligned prefill tiles of moe_gemm_q, by the same rule",
    "bf16 activation, bf16 weight as the checkpoint stores it ([N, K] row-major, no layout hook), f32 accumulate over the whole of K, bf16 out rounded to nearest-even",
    R4D_PRIO_ONLY, cMoeGemmBf16, r4d_rad_moe_gemm_bf16, r4d_rad_moe_gemm_bf16_scratch),

ROW_DEV_NOTUNE("moe_gather_bf16", "moe_gather", "moe",
    "the weighted scatter back to token order, summing a token's slots in ascending slot order",
    "any M and n; the inverse permutation is built in scratch rather than searched",
    "bf16 in and out",
    R4D_PRIO_ONLY, cMoeGather, r4d_rad_moe_gather, r4d_rad_moe_gather_scratch, nullptr, nullptr, r4d_shape_moe_gather),

ROW_DEV_NOTUNE("moe_gather_inv_bf16", "moe_gather_inv", "moe",
    "moe_gather over the slot table moe_scatter_inv wrote: no prepass and no scan of the sort",
    "any M and n; the decode kernel up to 512 slots, the prefill forms above, as moe_gather",
    "bf16 in and out, f32 or bf16 routing weights",
    R4D_PRIO_ONLY, cMoeGather, r4d_rad_moe_gather_inv, nullptr, nullptr, nullptr, r4d_shape_moe_gather_inv),

/* ------------------------------------------------- quantisation, norms and the fusions ------ */

/* The standalone E4M3 activation quantiser: the scale is computed every step. It serves inputs
 * that are some GEMM's output; where a producer holds the row, `rmsnorm_quant_fp8` or
 * `gated_quant_fp8` below quantises on its pass. */
ROW_DEV_NOTUNE("quant_act_fp8", "quant_act_fp8", "quant",
    "per-(row, 128-column) symmetric E4M3 quantisation of a bf16 activation",
    "n a multiple of 4 -- a lane owns four columns, so the store is one dword and the wave's is 128 contiguous bytes; group 128, the weight's scale group, not a knob; a ragged last group is written zero-padded",
    "bf16 in, E4M3 out in PLAIN ROW-MAJOR order with an f32 scale per (row, 128 columns)",
    R4D_PRIO_ONLY, cQuantActFp8, r4d_rad_quant_act_fp8, nullptr, nullptr, nullptr, r4d_shape_quant_act_fp8),

ROW_DEV_NOTUNE("quant_act_fp8_g32", "quant_act_fp8", "quant",
    "per-(row, 32-column) symmetric E4M3 quantisation (mxfp8) of a bf16 activation",
    "n a multiple of 32, group 32; supports ue8m0=1 for power-of-two ceil E8M0 scaling",
    "bf16 in, E4M3 out in PLAIN ROW-MAJOR order with an f32 scale per (row, 32 columns)",
    R4D_PRIO_ONLY, cQuantActFp8G32, r4d_rad_quant_act_fp8, nullptr, nullptr, nullptr, r4d_shape_quant_act_fp8),

/* The rotated twin, for the four-bit expert weight only. At E4M3 a rotation is slightly worse
 * (four exponent bits already carry the outliers it removes); at four bits, sixteen levels spent
 * covering one outlier channel is the whole error. The trade pays off only with GPTQ: rotation
 * alone makes round-to-nearest int4 substantially worse. */

ROW_DEV_NOTUNE("quant_act_i8g", "quant_act_i8g", "quant",
    "per-(row, 128-column) symmetric int8 quantisation of a bf16 activation",
    "quant_act_fp8's: n a multiple of 4, group 128, a ragged last group written zero-padded",
    "bf16 in, int8 out in PLAIN ROW-MAJOR order with an f32 scale of amax/127 per (row, 128 columns)",
    R4D_PRIO_ONLY, cQuantActFp8, r4d_rad_quant_act_i8g),

ROW_DEV_NOTUNE("had_quant_act_i8g", "had_quant_act_i8g", "quant",
    "a 128-wide Hadamard along K, then per-(row, 128-column) symmetric int8 quantisation",
    "had_quant_act_fp8's: n a multiple of 128 and group 128",
    "bf16 in, int8 out in PLAIN ROW-MAJOR order with an f32 scale of amax/127 per (row, 128 columns); the factor of 128 of the unnormalised transform is left to the weight's stored scale (dtype i8a8h)",
    R4D_PRIO_ONLY, cHadQuantActFp8, r4d_rad_had_quant_act_i8g),

ROW_DEV_NOTUNE("had_quant_act_iq8r", "had_quant_act_i8g", "quant",
    "had_quant_act_i8g at IQ8R's group: each 128-wide half of a 256-column group rotated on its own, one int8 scale for the pair",
    "n a multiple of 256 and group 256",
    "bf16 in, int8 out in PLAIN ROW-MAJOR order with an f32 scale of amax/127 per (row, 256 columns); the factor of 128 is left to the weight's stored scale",
    R4D_PRIO_ONLY, cHadQuantActIq8r, r4d_rad_had_quant_act_i8g),

ROW_DEV_NOTUNE("had_rotate_bf16", "had_rotate", "quant",
    "the orthonormal Walsh-Hadamard rotation of prism-ml's basis, the signs before it (or after it, inverse); libref's bits",
    "any M; block 128/256/512/1024 dividing n; a wave a (row, block), r4d_fwht_wave in registers; y may be x",
    "bf16 x and y, each [rows..., n] or a per-head [rows, heads, n / heads] at any row pitch (r4d_had_rotate.h), i8 signs, f32 inside",
    R4D_PRIO_ONLY, cHadRotate, r4d_rad_had_rotate, nullptr, nullptr, nullptr, r4d_shape_had_rotate),

ROW_DEV_NOTUNE("dflash_conv_had_quant_i8g_bf16", "dflash_conv_had_quant_i8g", "dflash",
    "fused DFlash2 prepare conv, 128-wide FWHT and symmetric int8 activation quantisation",
    "T 1..65535, hidden_size a multiple of 128, taps 2 or 4, pow2 group_size 4..128, quant group 128 or 256",
    "bf16 x / delta / base in, int8 codes and f32 per-group scales out; byte-identical to dflash_conv followed by had_quant_act_i8g",
    R4D_PRIO_ONLY, cDflashConvHadQuantI8g, r4d_rad_dflash_conv_had_quant_i8g, nullptr, nullptr,
    nullptr, r4d_shape_dflash_conv_had_quant_i8g),

ROW_DEV_NOTUNE("dflash_conv_add_rmsnorm_bf16", "dflash_conv_add_rmsnorm", "dflash",
    "fused DFlash2 finish conv, in-place residual add and RMSNorm",
    "T 1..65535, hidden_size a multiple of 32, taps 2 or 4, pow2 group_size 1..256, disjoint src / x / y",
    "bf16 src / delta / base in, bf16 x inout, f32 or bf16 w in, bf16 y out; byte-identical to dflash_conv followed by add_rmsnorm",
    R4D_PRIO_ONLY, cDflashConvAddRmsNorm, r4d_rad_dflash_conv_add_rmsnorm, nullptr, nullptr,
    nullptr, r4d_shape_dflash_conv_add_rmsnorm),

/* QSA (docs/QSA.md). The work list: one workgroup per potential block. */

/* One workgroup per token; most exit on the second compare. */

/* A four-digit radix select, one workgroup per query. Not a sort: attention is a softmax over a
 * set, and sorting 65536 scores per query per layer per step is too costly. The set is exact and
 * deterministic: ties break to the lower block index through a prefix count, never atomic order. */

/* The residency map of a streamed KV group, in one workgroup: the CLOCK hand is serial state and
 * the phases are barriers. The copies run in the same launch. */

/* The indexer's score. One workgroup per query, one wave per block: a lane owns n/32 consecutive
 * dims of the query heads and the block key, so a head's dot product is one wave reduction and the
 * block key is read once for all heads (the head loop is inside the block loop). */
ROW_DEV_NOTUNE("qsa_score_bf16", "qsa_score", "attn",
    "the QSA indexer's block score: relu per (block, head), summed over heads, over 1/sqrt(n)",
    "n a multiple of 32 up to 256, at most 8 heads, any block count and any M",
    "bf16 queries and block keys, an i32 page-id table, f32 scores; a negative table entry scores -inf and not zero",
    R4D_PRIO_ONLY, cQsaScore, r4d_rad_qsa_score, nullptr, nullptr, nullptr, r4d_shape_qsa_score),

ROW_DEV_NOTUNE("qsa_score_bf16_h16", "qsa_score", "attn",
    "the QSA indexer's block score for 9..16 heads (LDS-staged queries): relu per (block, head), summed over heads, over 1/sqrt(n)",
    "n a multiple of 32 up to 256, 9 to 16 heads, any block count and any M",
    "bf16 queries and block keys, an i32 page-id table, f32 scores; a negative table entry scores -inf and not zero",
    R4D_PRIO_ONLY, cQsaScoreH16, r4d_rad_qsa_score_h16, nullptr, nullptr, nullptr, r4d_shape_qsa_score),

/* Fused QSA key-side pass: work list, mean/RMSNorm/RoPE block key, and bounded alias-free tail
 * store in one launch, eliminating the staging plane round-trip and two dispatch barriers. */
ROW_DEV_NOTUNE("qsa_work_bkey_tail_bf16", "qsa_work_bkey_tail", "attn",
    "fused QSA indexer key side: work list, mean/RMSNorm/RoPE block key, and bounded tail store",
    "n 128 or 256, ratio 4, ring >= 4, even rotary_dim <= n, mode neox/mrope/imrope, optional YaRN",
    "bf16 raw keys and tail state, f32 or bf16 gain, i32 tables, bf16 block-key cache",
    R4D_PRIO_ONLY, cQsaWorkBkeyTail, r4d_rad_qsa_work_bkey_tail, nullptr, nullptr, nullptr,
    r4d_shape_qsa_work_bkey_tail),

/* The only query-independent piece of QSA, hence a kernel of its own: a block key is fixed once
 * its tokens exist, so it is built when the last arrives and read by every later query. */

/* GPTQ's calibration half, the only op here no forward pass issues. It runs under a calibration
 * flag beside the quantiser whose output it characterises, and the 4-bit expert packer reads the
 * accumulated Hessians at convert time, from a file. So it is unresolved by the serving graph on
 * purpose, not an unwired kernel. */


ROW_DEV_NOTUNE("gram_accum_bf16", "gram_accum", "quant",
    "h += x^T x over a plain bf16 activation, in f32 -- the Gram matrix of an unquantised GEMM's input, which a model served at bf16 records",
    "n a multiple of 4; any M, and the accumulator is READ as well as written",
    "bf16 in, no scale operand; an f32 [n][n] accumulator in and out",
    R4D_PRIO_ONLY, cGramAccumBf16, r4d_rad_gram_accum_bf16, nullptr, nullptr, nullptr, r4d_shape_gram_accum),

/* The two fp8 fusions, counterparts of the int8 path's. A producer that holds the row (an RMS
 * norm, a gated product) writes the E4M3 pair on the same pass, saving the quantiser's launch and
 * its second read. The codes equal the unfused pair's, since both round to bf16 first. */
ROW_DEV_NOTUNE("rmsnorm_quant_fp8", "rmsnorm_quant_fp8", "quant",
    "RMS norm and the fp8 activation quantiser in one pass over the row, plus the bf16 norm output the unfused pair wrote",
    "n a multiple of 4; one workgroup per row and two passes over it, the second L1-hot; the gain is f32 or bf16 and the shim reads which off the operand; group 128; an optional residual is the fused_add_rms_norm form and may ALIAS out_bf16",
    "bf16 in, E4M3 out with an f32 scale per (row, 128 columns) and an optional bf16 out; the codes are taken over the BF16-ROUNDED norm output",
    R4D_PRIO_ONLY, cQuantActFp8, r4d_rad_rmsnorm_quant_fp8, nullptr, nullptr, nullptr, r4d_shape_rmsnorm_quant_fp8, nullptr, r4d_fuse_rmsnorm_quant_fp8),

/* The rotated int8 twin, for a trunk of weights stored at i8a8h: the same kernel with
 * had_quant_act_i8g's quantiser on its second pass. No fusion hook: the architecture declares it. */
ROW_DEV_NOTUNE("rmsnorm_had_quant_i8g", "rmsnorm_had_quant_i8g", "quant",
    "RMS norm, a 128-wide Hadamard and the per-(row, 128) int8 quantiser in one pass over the row, plus the bf16 norm output",
    "n a multiple of 128 -- a rotation block cannot straddle the end of a row; one workgroup per row and two passes over it, as rmsnorm_quant_fp8; the gain is f32 or bf16; group 128, both the rotation width and the scale's block width; an optional residual may ALIAS out_bf16",
    "bf16 in, int8 out with an f32 scale per (row, 128 columns) and an optional bf16 out that receives the UNROTATED norm output; the codes are taken over the rotated BF16-ROUNDED norm output, byte-identical to rmsnorm + had_quant_act_i8g",
    R4D_PRIO_ONLY, cHadQuantActFp8, r4d_rad_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_rmsnorm_had_quant_i8g),

ROW_DEV_NOTUNE("rmsnorm_had_quant_iq8r", "rmsnorm_had_quant_i8g", "quant",
    "rmsnorm_had_quant_i8g at IQ8R's group: each 128-wide half of a 256-column group rotated on its own, one int8 scale for the pair",
    "n a multiple of 256 and group 256; otherwise as rmsnorm_had_quant_i8g",
    "bf16 in, int8 out with an f32 scale per (row, 256 columns) and an optional bf16 out that receives the UNROTATED norm output",
    R4D_PRIO_ONLY, cHadQuantActIq8r, r4d_rad_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_rmsnorm_had_quant_i8g),

ROW_DEV_NOTUNE("gated_quant_fp8", "gated_quant_fp8", "quant",
    "an elementwise gated product and the fp8 activation quantiser in one pass; `act` silu is down_proj's input and sigmoid is a gated o_proj's",
    "n a multiple of 4; the gated operand is [M][2n], gate then up; no reduction across the row, so no barrier; group 128; strides in elements",
    "bf16 in, E4M3 out with an f32 scale per (row, 128 columns) and an optional bf16 out; the codes are taken over the BF16-ROUNDED product",
    R4D_PRIO_ONLY, cQuantActFp8, r4d_rad_gated_quant_fp8, nullptr, nullptr, nullptr, r4d_shape_gated_quant_fp8, nullptr, r4d_fuse_gated_quant_fp8),

ROW_DEV_NOTUNE("gated_quant_fp8_g32", "gated_quant_fp8", "quant",
    "gated_quant_fp8 at group 32 (silu, sigmoid or situ with optional gate_cap/up_cap and ue8m0 scales) for MXFP8 expert inputs",
    "n a multiple of 32 and group 32; four 8-lane sub-groups per wave",
    "bf16 in, E4M3 out with an f32 scale per (row, 32 columns) and an optional bf16 out; byte-identical to gated product + quant_act_fp8(group=32)",
    R4D_PRIO_ONLY, cQuantActFp8G32, r4d_rad_gated_quant_fp8, nullptr, nullptr, nullptr, r4d_shape_gated_quant_fp8),

/* The rotated E4M3 twin, used by rotated codebook down projections. */
ROW_DEV_NOTUNE("gated_had_quant_fp8", "gated_had_quant_fp8", "quant",
    "a bf16-rounded gated product, FWHT128, and the per-group E4M3 activation quantiser",
    "n a multiple of 128; packed gate then up; group 128",
    "bf16 in, E4M3 codes and f32 scales, with optional unrotated bf16 product",
    R4D_PRIO_ONLY, cHadQuantActFp8, r4d_rad_gated_had_quant_fp8, nullptr, nullptr, nullptr, r4d_shape_gated_quant_fp8),

/* Its int8 twin, for a down projection whose weight is stored at i8a8h. */
ROW_DEV_NOTUNE("gated_had_quant_i8g", "gated_had_quant_i8g", "quant",
    "an elementwise gated product, a 128-wide Hadamard along n, and the per-(row, 128) int8 quantiser, in one pass",
    "n a multiple of 128 -- a rotation block cannot straddle the end of a row; the gated operand is [M][2n], gate then up; no reduction across the row, so no barrier; group 128, both the rotation width and the scale's block width; strides in elements",
    "bf16 in, int8 out with an f32 scale per (row, 128 columns) and an optional bf16 out that receives the UNROTATED product; the codes are taken over the rotated BF16-ROUNDED product, byte-identical to the product + had_quant_act_i8g",
    R4D_PRIO_ONLY, cHadQuantActFp8, r4d_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_gated_had_quant_i8g),

ROW_DEV_NOTUNE("gated_had_quant_iq8r", "gated_had_quant_i8g", "quant",
    "gated_had_quant_i8g at IQ8R's group: one int8 scale per 256 columns, each 128-wide half rotated on its own",
    "n a multiple of 256 and group 256; otherwise as gated_had_quant_i8g",
    "bf16 in, int8 out with an f32 scale per (row, 256 columns) and an optional bf16 out that receives the UNROTATED product",
    R4D_PRIO_ONLY, cHadQuantActIq8r, r4d_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_gated_had_quant_i8g),

ROW_DEV_NOTUNE("gate_quant_fp8", "gate_quant_fp8", "quant",
    "an elementwise gated product and the fp8 activation quantiser in one pass, with the gate in its own operand: a gated attention's gate is a column slice of the [q|gate] projection and cannot be packed beside the attention output it scales; `act` none is `mul` + `quant_act_fp8`",
    "n a multiple of 4; gate and x are both [M][n] and may have different pitches; no reduction across the row, so no barrier; group 128; strides in elements; `act` silu, sigmoid or none",
    "bf16 in, E4M3 out with an f32 scale per (row, 128 columns) and an optional bf16 out; the codes are taken over the BF16-ROUNDED product",
    R4D_PRIO_ONLY, cQuantActFp8, r4d_rad_gate_quant_fp8, nullptr, nullptr, nullptr, r4d_shape_gate_quant_fp8, nullptr, r4d_fuse_gate_quant_fp8),

ROW_DEV_NOTUNE("gate_had_quant_i8g", "gate_had_quant_i8g", "quant",
    "gate_quant_fp8 with the width-128 Hadamard between the bf16-rounded product and the absmax and int8 codes: had_quant_act_i8g's pass folded in, saving that quantiser's launch before a gated attention's rotated out projection",
    "n a multiple of 128; otherwise as gate_quant_fp8",
    "bf16 in, int8 out with an f32 scale per (row, 128 columns) and an optional bf16 out; the codes are had_quant_act_i8g's over the BF16-ROUNDED product",
    R4D_PRIO_ONLY, cHadQuantActFp8, r4d_rad_gate_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_gate_quant_fp8, nullptr),

ROW_DEV_NOTUNE("gate_had_quant_iq8r", "gate_had_quant_i8g", "quant",
    "gate_had_quant_i8g at IQ8R's group: one int8 scale per 256 columns of a (token, head) row",
    "n (the head width) a multiple of 256 and group 256; otherwise as gate_had_quant_i8g",
    "bf16 in, int8 out with an f32 scale per (row, 256 columns) and an optional bf16 out",
    R4D_PRIO_ONLY, cHadQuantActIq8r, r4d_rad_gate_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_gate_quant_fp8, nullptr),

/* ---------------------------------------------------------------------------------- sampling
 *
 * spec §13 requires sampling on device. This is the only implementation of sample_chain (libref
 * implements docs/OPS.md's host stages), so there is nothing to compare it against. */


/* Non-AR rmsnorm_quant_i8{,g} live in libgeneric/gen_rmsnorm_quant_i8.hip. */

/* The prologue and the cache store in one launch: a k (or v) head's block ends holding its token's
 * finished head, so it writes it into the cache too, converted as kv_store converts it. Saves the
 * store's launch a layer, which at decode is most of its cost. */


/* The same into a bf16 cache: the store is the values kv_store_bf16 copies. */


/* HYV3's 128-channel heads use the same instantiated body and BF16 cache store. */

/* Reads its weight's stored bytes, whatever form the weight's GEMM gave them (RAD_LAYOUT_ANY). */
ROW_DEV("prefetch", "prefetch", "misc",
    "read a weight's leading bytes, 16 a lane over 64 workgroups, so the next kernel streaming the weight finds them in the 64 MB on-die cache; meant for a second lane beside a collective",
    "any weight, any stored form; `bytes` clamped to what the tensor states",
    "any",
    R4D_PRIO_ONLY, cPrefetch, ROW(tPrefetch), nullptr, nullptr, nullptr, r4d_rad_prefetch, nullptr, r4d_rad_layout_any, nullptr, nullptr, nullptr),

ROW_DEV("ar_rmsnorm_quant_i8", "ar_rmsnorm_quant_i8", "quant",
    "the two-rank exact all-reduce and the junction after it -- post-norm of the reduced sum, residual add, scalar, RMS norm and quant_act_i8's quantiser -- in one kernel",
    "exactly 2 ranks; n a multiple of 16, x unpitched (it is the message); one block a row; exact wire",
    "bf16 in, int8 out in the w4a8 GEMM's fragment order with an f32 per-row scale; the reduced sum rounded to bf16 as the standalone exact all-reduce stores it",
    R4D_PRIO_ONLY, cArRmsNormQuantI8, ROW(tAr), nullptr, r4d_rad_ar_ln_win_init, r4d_rad_ar_fini, r4d_rad_ar_rmsnorm_quant_i8),

/* Its quant_act_i8g twin: the two-rank kernel with rmsnorm_quant_i8g's epilogue. No four-rank
 * form yet; a four-rank caller finds no row and issues the all-reduce apart. */
ROW_DEV("ar_rmsnorm_quant_i8g", "ar_rmsnorm_quant_i8g", "quant",
    "the two-rank exact all-reduce and the junction after it -- post-norm of the reduced sum, residual add, scalar, RMS norm and quant_act_i8g's quantiser -- in one kernel",
    "exactly 2 ranks; n a multiple of 128, x unpitched (it is the message); one block a row; exact wire; out_bf16 may be x's own buffer",
    "bf16 in, int8 out row-major with an f32 scale per (row, 128 columns); the reduced sum rounded to bf16 as the standalone exact all-reduce stores it",
    R4D_PRIO_ONLY, cArRmsNormQuantI8g, ROW(tAr), nullptr, r4d_rad_ar_ln_win_init, r4d_rad_ar_fini, r4d_rad_ar_rmsnorm_quant_i8g),

/* Its arithmetic is the four-rank exact all-reduce's fold followed by the two-rank form's
 * junction, each the code those two run, in every form (one-shot, tail, split). r4d_selftest's
 * case of the same name holds each form byte for byte to all_reduce + rmsnorm_quant_i8 on a
 * four-card box. */
ROW_DEV("ar_rmsnorm_quant_i8_4rank", "ar_rmsnorm_quant_i8", "quant",
    "the four-rank exact one-shot all-reduce and the junction after it -- post-norm of the reduced sum, residual add, scalar, RMS norm and quant_act_i8's quantiser -- in one kernel",
    "exactly 4 ranks; n a multiple of 16, x unpitched (it is the message); a block owns whole rows; exact wire; one-shot ((ranks - 1) x the message a rank) -- for decode heights; from 5 to 32 rows (axis `tail`) the standalone two-shot with the junction as its tail; with `sp` the all-reduce split around the junction (reduce-scatter, the junction on this rank's rows, all-gather of the int8 codes), a block per local row, P2P",
    "bf16 in, int8 out in the w4a8 GEMM's fragment order with an f32 per-row scale; the reduced sum rounded to bf16 as the standalone exact all-reduce stores it",
    R4D_PRIO_ONLY, cArRmsNormQuantI84, ROW(tArQ84), nullptr, r4d_rad_ar_hc_wide_win_init, r4d_rad_ar_fini, r4d_rad_ar_rmsnorm_quant_i8_4rank, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_mhc_post_collapse_rmsnorm_4rank", "ar_mhc_post_collapse_rmsnorm", "norm",
    "the four-rank exact all-reduce of x and mhc_post_collapse_rmsnorm (mhc_post -> mhc_collapse -> rmsnorm) after it, in one kernel",
    "exactly 4 ranks, all peer-accessible; exact wire only; n a multiple of 16 (n <= 16384) and x unpitched 16-byte aligned; hc 2..8; one-shot wide by default, with two-shot tail (`tail`) for 5..32 rows; cudagraph-safe",
    "bf16 in and out; exact ascending-rank fp32 fold into x, then mhc_post -> mhc_collapse -> rmsnorm into out, xc, y -- byte-identical to all_reduce + mhc_post_collapse_rmsnorm",
    R4D_PRIO_ONLY, cArMhcPcn4, ROW(tArQ84), nullptr, r4d_rad_ar_mhc_wide_init, r4d_rad_ar_fini, r4d_rad_ar_mhc_post_collapse_rmsnorm, nullptr, nullptr, nullptr, r4d_shape_ar_mhc_post_collapse_rmsnorm, nullptr, r4d_fuse_ar_mhc_post_collapse_rmsnorm),

ROW_DEV("ar_mhc_post_collapse_rmsnorm_3rank", "ar_mhc_post_collapse_rmsnorm", "norm",
    "the three-rank exact all-reduce of x and mhc_post_collapse_rmsnorm (mhc_post -> mhc_collapse -> rmsnorm) after it, in one kernel",
    "exactly 3 ranks, all peer-accessible; exact wire only; n a multiple of 16 (n <= 16384) and x unpitched 16-byte aligned; hc 2..8; one-shot wide by default, with two-shot tail (`tail`) for 5..32 rows; cudagraph-safe",
    "bf16 in and out; exact ascending-rank fp32 fold into x (the three-rank one-shot's), then mhc_post -> mhc_collapse -> rmsnorm into out, xc, y -- byte-identical to all_reduce + mhc_post_collapse_rmsnorm",
    R4D_PRIO_ONLY, cArMhcPcn3, ROW(tArQ84), nullptr, r4d_rad_ar_mhc_wide_init, r4d_rad_ar_fini, r4d_rad_ar_mhc_post_collapse_rmsnorm, nullptr, nullptr, nullptr, r4d_shape_ar_mhc_post_collapse_rmsnorm, nullptr, r4d_fuse_ar_mhc_post_collapse_rmsnorm),

ROW_DEV("ar_mhc_post_collapse_rmsnorm_6rank", "ar_mhc_post_collapse_rmsnorm", "norm",
    "the six-rank exact all-reduce of x and mhc_post_collapse_rmsnorm (mhc_post -> mhc_collapse -> rmsnorm) after it, in one kernel",
    "exactly 6 ranks, all peer-accessible; exact wire only; n a multiple of 16 (n <= 16384) and x unpitched 16-byte aligned; hc 2..8; one-shot wide by default, with two-shot tail (`tail`) for 5..32 rows; cudagraph-safe",
    "bf16 in and out; exact ascending-rank fp32 fold into x (the six-rank one-shot's), then mhc_post -> mhc_collapse -> rmsnorm into out, xc, y -- byte-identical to all_reduce + mhc_post_collapse_rmsnorm",
    R4D_PRIO_ONLY, cArMhcPcn6, ROW(tArQ84), nullptr, r4d_rad_ar_mhc_wide_init, r4d_rad_ar_fini, r4d_rad_ar_mhc_post_collapse_rmsnorm, nullptr, nullptr, nullptr, r4d_shape_ar_mhc_post_collapse_rmsnorm, nullptr, nullptr),

ROW_DEV("ar_mhc_post_collapse_rmsnorm_4rank_ti8", "ar_mhc_post_collapse_rmsnorm", "norm",
    "the four-rank tiered-int8 all-reduce of x and mhc_post_collapse_rmsnorm (mhc_post -> mhc_collapse -> rmsnorm) after it, in one kernel",
    "exactly 4 ranks, all peer-accessible; wire 6 (ti8); M 1..32, n a multiple of 32 (128..16384) and x unpitched 16-byte aligned; hc 2..8; two-shot tiered-int8 all-reduce before mhc_post -> mhc_collapse -> rmsnorm; cudagraph-safe",
    "bf16 in and out; two-shot tiered-int8 all-reduce into x, then mhc_post -> mhc_collapse -> rmsnorm into out, xc, y",
    R4D_PRIO_ONLY + 1, cArMhcPcn4Ti8, ROW(tArQ84), nullptr, r4d_rad_ar_mhc_wide_init, r4d_rad_ar_fini, r4d_rad_ar_mhc_post_collapse_rmsnorm, nullptr, nullptr, nullptr, r4d_shape_ar_mhc_post_collapse_rmsnorm, nullptr, nullptr),

ROW_DEV("ar_mhc_post_3rank", "ar_mhc_post", "norm",
    "the three-rank exact all-reduce of x and mhc_post after it, in one kernel",
    "exactly 3 ranks, all peer-accessible; wire 0 (exact); M 1..32, n a multiple of 16 "
    "(16..16384) and x unpitched 16-byte aligned; hc 2..8; one-shot wide by default, with two-shot "
    "tail (`tail`) for 5..32 rows; cudagraph-safe",
    "bf16 in and out; exact ascending-rank fp32 fold into x, then mhc_post into out",
    R4D_PRIO_ONLY, cArMhcPost3Exact, ROW(tArQ84), nullptr, r4d_rad_ar_mhc_wide_init, r4d_rad_ar_fini, r4d_rad_ar_mhc_post_3rank, nullptr, nullptr, nullptr, r4d_shape_mhc_post),

ROW_DEV("ar_mhc_post_4rank", "ar_mhc_post", "norm",
    "the four-rank exact all-reduce of x and mhc_post after it, in one kernel",
    "exactly 4 ranks, all peer-accessible; wire 0 (exact); M 1..32, n a multiple of 16 (16..16384) and x unpitched 16-byte aligned; hc 2..8; one-shot wide by default, with two-shot tail (`tail`) for 5..32 rows; cudagraph-safe",
    "bf16 in and out; exact ascending-rank fp32 fold into x, then mhc_post into out",
    R4D_PRIO_ONLY, cArMhcPost4Exact, ROW(tArQ84), nullptr, r4d_rad_ar_mhc_wide_init, r4d_rad_ar_fini, r4d_rad_ar_mhc_post_4rank, nullptr, nullptr, nullptr, r4d_shape_mhc_post),

ROW_DEV("ar_mhc_post_4rank_ti8", "ar_mhc_post", "norm",
    "the four-rank tiered-int8 all-reduce of x and mhc_post after it, in one kernel",
    "exactly 4 ranks, all peer-accessible; wire 6 (ti8); M 1..32, n a multiple of 32 (128..16384) and x unpitched 16-byte aligned; hc 2..8; cudagraph-safe",
    "bf16 in and out; two-shot tiered-int8 all-reduce into x, then mhc_post into out",
    R4D_PRIO_ONLY, cArMhcPcn4Ti8, ROW(tArQ84), nullptr, r4d_rad_ar_mhc_wide_init, r4d_rad_ar_fini, r4d_rad_ar_mhc_post_4rank, nullptr, nullptr, nullptr, r4d_shape_mhc_post),

/* Unvalidated: the DPP row_xmask form of the fused all-reduce (the r4d_xor_lane exchanges in
 * r4d_ar_ln_had_quant_i8.hip) is compile-verified only, not measured or correctness-gated. */
ROW_DEV("ar_ln_had_quant_i8", "ar_ln_had_quant_i8", "quant",
    "the two-rank all-reduce and the residual add, RMS norm, block Hadamard and per-row int8 quantisation that always follow it, in one kernel; the all-reduce's bf16 output never exists [UNVALIDATED: DPP row_xmask rewrite never correctness-gated]",
    "exactly 2 ranks; K a multiple of 128 and K*2 16B-aligned; rotation width a power of two dividing the per-rank K; K*4 bytes must fit LDS; a block owns whole ROWS, so the block count is clamped to M; residual and out_bf16 may be null",
    "bf16 in, int8 out with an f32 per-row scale carrying 1/sqrt(had), optional bf16 out",
    R4D_PRIO_ONLY, cArLnHadQuantI8, ROW(tAr), nullptr, r4d_rad_ar_ln_init, r4d_rad_ar_fini, r4d_rad_ar_ln_had_quant_i8, nullptr, nullptr, nullptr, r4d_shape_ar_ln_had_quant_i8),

ROW_DEV("ar_rmsnorm_quant_fp8", "ar_rmsnorm_quant_fp8", "quant",
    "the two-rank all-reduce and the residual add, RMS norm and block-scaled fp8 quantisation that always follow it, in one kernel; the all-reduce's output is never read back",
    "exactly 2 ranks; n a multiple of 8 and x unpitched, because x is the message and a block pushes its rows as 16B words; group 128; a block owns whole ROWS, so the block count is clamped to M; either wire, chosen by `wire` -- the rotated 6-bit payload additionally needs n to be a multiple of 64, so that a group never straddles a row (a row's last 512-element chunk may be partial); residual and out_bf16 may be null",
    "bf16 in, E4M3 out with an f32 scale per (row, 128 columns) and an optional bf16 out; codes taken over the BF16-ROUNDED norm output, and the reduced sum rounded to bf16 exactly as the standalone all-reduce of the SAME wire stores it -- byte-identical to the pair it replaces",
    R4D_PRIO_ONLY, cArRmsNormQuantFp8, ROW(tAr), nullptr, r4d_rad_ar_ln_win_init, r4d_rad_ar_fini, r4d_rad_ar_rmsnorm_quant_fp8, nullptr, nullptr, nullptr, r4d_shape_ar_rmsnorm_quant_fp8, nullptr, r4d_fuse_ar_rmsnorm_quant_fp8),

ROW_DEV("ar_rmsnorm_bf16", "ar_rmsnorm", "norm",
    "the two-rank all-reduce and the residual add and RMS norm that always follow it, in one kernel, into a bf16 output: ar_rmsnorm_quant_fp8 without the quantiser, for a block whose linears read the bf16 norm output",
    "exactly 2 ranks; n a multiple of 8 and x unpitched, because x is the message and a block pushes its rows as 16B words; the exact wire only; a block owns whole ROWS, so the block count is clamped to M; the residual may be null, y may not",
    "bf16 in and out; the reduced sum rounded to bf16 as the standalone exact all-reduce stores it, the residual add rounded and stored as `add` does, and the norm taken of the stored row at rmsnorm_bf16's width -- byte-identical to all_reduce + add + rmsnorm",
    R4D_PRIO_ONLY, cArRmsNorm, ROW(tAr), nullptr, r4d_rad_ar_ln_init, r4d_rad_ar_fini, r4d_rad_ar_rmsnorm, nullptr, nullptr, nullptr, r4d_shape_ar_rmsnorm, nullptr, r4d_fuse_ar_rmsnorm),

ROW_DEV("ar_rmsnorm_had_quant_i8g", "ar_rmsnorm_had_quant_i8g", "quant",
    "the two-rank all-reduce and the residual add, RMS norm, 128-wide Hadamard and per-(row, 128) int8 quantisation that always follow it, in one kernel; the all-reduce's output is never read back",
    "exactly 2 ranks; n a multiple of 128 (a rotation block cannot straddle a row) and x unpitched; group 128; a block owns whole ROWS, so the block count is clamped to M; either wire, chosen by `wire` -- the rotated 6-bit payload pads a row's partial last 512-element chunk; residual and out_bf16 may be null",
    "bf16 in, int8 out with an f32 scale per (row, 128 columns) and an optional bf16 out of the UNROTATED norm output; x and the residual are ar_rmsnorm_quant_fp8's bytes, and the codes rmsnorm_had_quant_i8g's over the same norm output",
    R4D_PRIO_ONLY, cArRmsNormHadQuantI8g, ROW(tAr), nullptr, r4d_rad_ar_ln_win_init, r4d_rad_ar_fini, r4d_rad_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_ar_rmsnorm_had_quant_i8g),

ROW_DEV("ar_rmsnorm_had_quant_iq8r", "ar_rmsnorm_had_quant_i8g", "quant",
    "ar_rmsnorm_had_quant_i8g at IQ8R's group: each 128-wide half of a 256-column group rotated on its own, one int8 scale for the pair",
    "exactly 2 ranks; n a multiple of 256 and group 256; otherwise as ar_rmsnorm_had_quant_i8g",
    "bf16 in, int8 out with an f32 scale per (row, 256 columns) and an optional bf16 out of the UNROTATED norm output; x and the residual are ar_rmsnorm_quant_fp8's bytes, and the codes rmsnorm_had_quant_iq8r's over the same norm output",
    R4D_PRIO_ONLY, cArRmsNormHadQuantIq8r, ROW(tAr), nullptr, r4d_rad_ar_ln_win_init, r4d_rad_ar_fini, r4d_rad_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_ar_rmsnorm_had_quant_i8g),

ROW_DEV("ar_rmsnorm_had_quant_iq8r_4rank", "ar_rmsnorm_had_quant_i8g", "quant",
    "four-rank exact one-shot all-reduce and RMS norm + 128-wide Hadamard + IQ8R (256-group) int8 quantisation in one kernel",
    "exactly 4 ranks, all peer-accessible; exact wire only (wire 0); n a multiple of 256 (n <= 28672) and group 256; x unpitched; wide transport; cudagraph-safe",
    "bf16 in, int8 out with an f32 scale per (row, 256 columns) and optional bf16 out; ascending-rank fp32 fold into x, byte-identical to all_reduce + rmsnorm_had_quant_iq8r",
    R4D_PRIO_ONLY, cArRmsNormHadQuantIq8r4, ROW(tAr), nullptr, r4d_rad_ar_hc_wide_win_init, r4d_rad_ar_fini, r4d_rad_ar_rmsnorm_had_quant_i8g_4rank, nullptr, nullptr, nullptr, r4d_shape_ar_rmsnorm_had_quant_i8g),

ROW_DEV("ar_gather_rmsnorm_had_quant_i8g", "ar_gather_rmsnorm_had_quant_i8g", "quant",
    "moe_gather, two-rank exact all-reduce, RMS norm, 128-wide Hadamard and per-(row, 128) int8 quantisation in one kernel",
    "exactly 2 ranks; n a multiple of 128; top_k 1..64; group 128; exact wire only; optional out_bf16 and x_out",
    "bf16 y_expert, f32/bf16 expert_w and norm gain, i32 sorted/inv; int8 codes and f32 scales out; byte-identical to moe_gather + exact all_reduce + rmsnorm_had_quant_i8g",
    R4D_PRIO_ONLY, cArGatherRmsNormHadQuantI8g, ROW(tAr), nullptr, r4d_rad_ar_ln_init, r4d_rad_ar_fini, r4d_rad_ar_gather_rmsnorm_had_quant_i8g, r4d_rad_ar_gather_rmsnorm_had_quant_i8g_scratch, nullptr, nullptr, r4d_shape_ar_gather_rmsnorm_had_quant_i8g),

ROW_DEV("ar_gather_rmsnorm_had_quant_iq8r", "ar_gather_rmsnorm_had_quant_i8g", "quant",
    "ar_gather_rmsnorm_had_quant_i8g at IQ8R's 256-column scale group",
    "exactly 2 ranks; n a multiple of 256; top_k 1..64; group 256; exact wire only; optional out_bf16 and x_out",
    "bf16 y_expert, f32/bf16 expert_w and norm gain, i32 sorted/inv; int8 codes and f32 scales per 256 columns out",
    R4D_PRIO_ONLY, cArGatherRmsNormHadQuantIq8r, ROW(tAr), nullptr, r4d_rad_ar_ln_init, r4d_rad_ar_fini, r4d_rad_ar_gather_rmsnorm_had_quant_i8g, r4d_rad_ar_gather_rmsnorm_had_quant_i8g_scratch, nullptr, nullptr, r4d_shape_ar_gather_rmsnorm_had_quant_i8g),

ROW_DEV("ar_rmsnorm_post_had_quant_iq8r", "ar_rmsnorm_post_had_quant_i8g", "quant",
    "the two-rank exact all-reduce and sandwich post-norm (post_eps), residual add, pre-norm (eps), 128-wide Hadamard and IQ8R (256-group) int8 quantisation in one kernel",
    "exactly 2 ranks; exact wire only (wire 0); n a multiple of 256 (n <= 28672) and group 256; x unpitched; residual and w_post required; out_bf16 optional (may alias x); cudagraph-safe",
    "bf16 in, int8 out with an f32 scale per (row, 256 columns) and optional bf16 out; byte-identical to all_reduce + rmsnorm(w_post, post_eps) + add + rmsnorm_had_quant_iq8r(w, eps)",
    R4D_PRIO_ONLY, cArRmsNormPostHadQuantIq8r2, ROW(tAr), nullptr, r4d_rad_ar_ln_win_init, r4d_rad_ar_fini, r4d_rad_ar_rmsnorm_post_had_quant_i8g_2rank, nullptr, nullptr, nullptr, r4d_shape_ar_rmsnorm_post_had_quant_i8g),

ROW_DEV("ar_rmsnorm_post_had_quant_iq8r_4rank", "ar_rmsnorm_post_had_quant_i8g", "quant",
    "four-rank exact all-reduce and sandwich post-norm (post_eps), residual add, pre-norm (eps), 128-wide Hadamard and IQ8R (256-group) int8 quantisation in one kernel",
    "exactly 4 ranks, all peer-accessible; exact wire only (wire 0); n a multiple of 256 (n <= 28672) and group 256; x unpitched; one-shot wide, two-shot tail (`tail`, 5..32 rows), or split (`sp` 1/2, no out_bf16); cudagraph-safe",
    "bf16 in, int8 out with an f32 scale per (row, 256 columns) and optional bf16 out; byte-identical to all_reduce + rmsnorm(w_post, post_eps) + add + rmsnorm_had_quant_iq8r(w, eps)",
    R4D_PRIO_ONLY, cArRmsNormPostHadQuantIq8r4, ROW(tArQ84), nullptr, r4d_rad_ar_hc_wide_win_init, r4d_rad_ar_fini, r4d_rad_ar_rmsnorm_post_had_quant_i8g_4rank, nullptr, nullptr, nullptr, r4d_shape_ar_rmsnorm_post_had_quant_i8g),

ROW_DEV("ar_hc_write", "ar_hc_write", "norm",
    "the two-rank all-reduce and the gated residual's write that always follows it, in one kernel: h[s] += inj[s] * y over the reduced y",
    "exactly 2 ranks; n a multiple of 8 and y unpitched, because y is the message and a block pushes it as 16B words; the stream pitch a multiple of 8; hc 2..8; either wire, chosen by `wire` -- the rotated 6-bit payload additionally needs M*n to be a multiple of 64",
    "bf16 throughout; the sum rounded to bf16 exactly as the standalone all-reduce of the SAME wire stores it and the write in hc_write's arithmetic over that bf16 value -- byte-identical to the pair it replaces",
    R4D_PRIO_ONLY, cArHcWrite, ROW(tAr), nullptr, r4d_rad_ar_ln_init, r4d_rad_ar_fini, r4d_rad_ar_hc_write, nullptr, nullptr, nullptr, r4d_shape_ar_hc_write),

ROW_DEV("ar_hc_write_4rank", "ar_hc_write", "norm",
    "the four-rank exact all-reduce and the gated residual's write that follows it, in one kernel: h[s] += inj[s] * y over the reduced y",
    "exactly 4 ranks, all peer-accessible; exact wire only; n a multiple of 8 and y unpitched, because y is the message and a block pushes it as 16B words; the stream pitch a multiple of 8; hc 2..8; the wide one-shot's handshake, slots and block partition, on an instance keyed by its own M bound -- the wide family's flag/seq/slot discipline is what lets it share a stream, or an instance where the keys agree, with the plain all-reduce; cudagraph-safe",
    "bf16 throughout; the sum in fp32 in ascending rank order and rounded to bf16 exactly as the four-rank exact all-reduce stores it, and the write in hc_write's arithmetic over that bf16 value -- byte-identical to the pair it replaces",
    R4D_PRIO_ONLY, cArHcWrite4, ROW(tAr), nullptr, r4d_rad_ar_hc_wide_init, r4d_rad_ar_fini, r4d_rad_ar_hc_write_4rank, nullptr, nullptr, nullptr, r4d_shape_ar_hc_write),

ROW_DEV("ar_wres_write", "ar_wres_write", "norm",
    "two-rank exact all-reduce of u (after optional local bf16 add u2) fused with NemoChonk's wide-residual write port in one kernel",
    "exactly 2 ranks, peer-accessible; exact wire only; n a multiple of 8 and u/u2 unpitched, stream pitch a multiple of 8; streams 1..8; uses the exact one-shot handshake and coded push for large messages; cudagraph-safe",
    "bf16 streams and branch inputs, f32 or bf16 logits; byte-identical to [add(u, u2),] exact all_reduce and wres_write",
    R4D_PRIO_ONLY, cArWresWrite, ROW(tAr), nullptr, r4d_rad_ar_ln_init, r4d_rad_ar_fini, r4d_rad_ar_wres_write, nullptr, nullptr, nullptr, r4d_shape_wres_write),

ROW_DEV("ar_wres_write_4rank", "ar_wres_write", "norm",
    "four-rank exact coded two-shot all-reduce of u (after optional local bf16 add u2) fused with NemoChonk's wide-residual write port in one kernel",
    "exactly 4 ranks, all peer-accessible; exact wire only; n a multiple of 64 and u/u2 unpitched, stream pitch a multiple of 8; streams 1..8; windowed 16 MiB coded two-shot; cudagraph-safe",
    "bf16 streams and branch inputs, f32 or bf16 logits; byte-identical to [add(u, u2),] exact all_reduce and wres_write",
    R4D_PRIO_ONLY, cArWresWrite4, ROW(tAr), nullptr, r4d_rad_ar_hc_wide_win_init, r4d_rad_ar_fini, r4d_rad_ar_wres_write_4rank, nullptr, nullptr, nullptr, r4d_shape_wres_write),

ROW_DEV("ar_wres_write_read_had_quant_i8g", "ar_wres_write_read_had_quant_i8g", "quant",
    "two-rank exact all-reduce of u (after optional local bf16 add u2) fused with NemoChonk's wide-residual write port and 1- or 2-port read + RMSNorm + width-128 FWHT + per-128 int8 quantisation in one launch",
    "exactly 2 ranks, peer-accessible; exact wire only; n a multiple of 128 (<= 24576), u/u2 unpitched 16-byte aligned, stream pitch a multiple of 8; streams 1..8, group 128; register-preloaded decode/verify path (n <= 4096) and row-staged coded prefill (n % 256 == 0); cudagraph-safe",
    "bf16 streams and branch inputs, f32 or bf16 logits and gains, int8 codes + f32 scales + optional unrotated bf16 out for 1 or 2 read ports; byte-identical to ar_wres_write followed by wres_read_had_quant_i8g or wres_read_had_quant_i8g_dual",
    R4D_PRIO_ONLY, cArWresWriteReadHadQuantI8g, ROW(tAr), nullptr, r4d_rad_ar_ln_init, r4d_rad_ar_fini, r4d_rad_ar_wres_write_read_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_ar_wres_write_read_had_quant_i8g),

ROW_DEV("ar_wres_write_read_had_quant_iq8r", "ar_wres_write_read_had_quant_i8g", "quant",
    "ar_wres_write_read_had_quant_i8g at IQ8R's 256-column scale group (each 128-column half rotated independently, one int8 scale per pair)",
    "exactly 2 ranks, peer-accessible; exact wire only; n a multiple of 256 (<= 24576), streams 1..8, group 256; otherwise as ar_wres_write_read_had_quant_i8g",
    "bf16 streams and branch inputs, f32 or bf16 logits and gains, int8 codes + f32 scales per (row, 256 columns) + optional unrotated bf16 out for 1 or 2 read ports",
    R4D_PRIO_ONLY, cArWresWriteReadHadQuantIq8r, ROW(tAr), nullptr, r4d_rad_ar_ln_init, r4d_rad_ar_fini, r4d_rad_ar_wres_write_read_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_ar_wres_write_read_had_quant_i8g),

ROW_DEV("ar_gather_hc_write", "ar_gather_hc_write", "norm",
    "moe_gather folded in front of ar_hc_write: each block sums its words' tokens back from the routed experts' rows, keeps the result as its message, and then reduces and writes exactly as ar_hc_write does",
    "exactly 2 ranks; n a multiple of 8, y unpitched and y_expert's pitch a multiple of 8, because both move as 16B words; top_k <= 64; the stream pitch a multiple of 8; hc 2..8; either wire, chosen by `wire` -- the rotated 6-bit payload additionally needs M*n to be a multiple of 64 and builds its slot table in LDS, widening the grid until a block's table fits",
    "bf16 throughout; the gather's sums and narrows are moe_gather's (round-to-nearest-even, the shared arm's product rounded before the add), the reduction and the write ar_hc_write's on the same wire -- byte-identical to the three kernels it replaces",
    R4D_PRIO_ONLY, cArGatherHcWrite, ROW(tAr), nullptr, r4d_rad_ar_ln_init, r4d_rad_ar_fini, r4d_rad_ar_gather_hc_write, r4d_rad_ar_gather_hc_write_scratch, nullptr, nullptr, r4d_shape_ar_gather_hc_write, nullptr, r4d_fuse_ar_gather_hc_write),

ROW_DEV("ar_gather_hc_write_4rank", "ar_gather_hc_write", "norm",
    "moe_gather folded in front of the four-rank ar_hc_write: each block sums its words' tokens back from the routed experts' rows, keeps the result as its message and pushes it, and then reduces and writes exactly as ar_hc_write_4rank does",
    "exactly 4 ranks, all peer-accessible; exact wire only; n a multiple of 8, y unpitched and y_expert's pitch a multiple of 8, because both move as 16B words; top_k <= 64; the stream pitch a multiple of 8; hc 2..8; the wide one-shot's handshake and slots, on an instance keyed by its own M bound as ar_hc_write_4rank's is; the grid widened until a block's slot table fits in LDS, or the inverse table in the scratch where that would take more blocks than the reduction asks for; cudagraph-safe",
    "bf16 throughout; the gather's sums and narrows are moe_gather's (round-to-nearest-even, the shared arm's product rounded before the add), the sum in fp32 in ascending rank order and rounded to bf16 exactly as the four-rank exact all-reduce stores it, and the write in hc_write's arithmetic over that bf16 value -- byte-identical to the three kernels it replaces",
    R4D_PRIO_ONLY, cArGatherHcWrite4, ROW(tAr), nullptr, r4d_rad_ar_hc_wide_init, r4d_rad_ar_fini, r4d_rad_ar_gather_hc_write_4rank, r4d_rad_ar_gather_hc_write_scratch, nullptr, nullptr, r4d_shape_ar_gather_hc_write, nullptr, r4d_fuse_ar_gather_hc_write),

/* The prologue and the streamed store in one launch: the mirror for every token, the ring only
 * where the block is resident. The pair's operands, plus the map and the mirror. */


/* The same fold into a bf16 streamed group: the default `--kv-cache-dtype`, where both planes hold
 * the rotated k and v themselves, as kv_store_streamed_bf16 writes them. */


/* The prologue and the cache store in one launch: a k head's block already holds its token's
 * rotated k one element per lane. Into the int8 cache: K and V as int8 with one f16 scale each
 * per token and head. */


/* Into the rotated int4 / int6 caches: the rotated k and the v staged in LDS, two waves rotating
 * and quantising them; kv_store_i4r's (kv_store_i6r's) bytes. */
#define R4D_ROT_QK_ROWS(tag, Tag, W)                                                              \
{ "qk_norm_rope_gate_kv_store_" #tag, "qk_norm_rope_gate_kv_store", "attn",                      \
  "qk_norm_rope_gate, and kv_store into a rotated-int" W " paged cache from the same launch",     \
  "qk_norm_rope_gate's shapes, head_dim 64, 128 or 256; cache exactly [n_blocks, kv_heads, "      \
  "block_size, the " #tag " row], one slot a row; a negative or out-of-range slot stores nothing", \
  "bf16 in and out, " W "-bit K and V rotated with f16 scales, i32 slot mapping; kv_store_" #tag  \
  "'s bytes",                                                                                    \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,                                                              \
  ROW(cQkNormRopeGateKv##Tag), NOTUNE,                                                           \
  nullptr, nullptr, r4d_rad_qk_norm_rope_gate_kv_store, nullptr, nullptr, nullptr,              \
  nullptr },                                                                                     \
{ "qk_norm_rope_gate_kv_store_streamed_" #tag, "qk_norm_rope_gate_kv_store_streamed", "attn",    \
  "qk_norm_rope_gate, and kv_store_streamed (host mirror always, resident ring slot too) from "   \
  "the same launch",                                                                             \
  "qk_norm_rope_gate's shapes, head_dim 64, 128 or 256; cache exactly [slots, kv_heads, "         \
  "block_size, the " #tag " row], mirror [blocks, the same row pitch], one slot a row; a "        \
  "negative slot stores nothing",                                                                \
  "bf16 in and out, rotated-int" W " mirror and ring (kv_store_" #tag "'s bytes), i32 slot "      \
  "mapping and residency map",                                                                   \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,                                                              \
  ROW(cQkNormRopeGateKv##Tag), NOTUNE,                                                           \
  nullptr, nullptr, r4d_rad_qk_norm_rope_gate_kv_store_streamed, nullptr, nullptr, nullptr,     \
  nullptr },
R4D_ROT_QK_ROWS(i4r, I4r, "4")
R4D_ROT_QK_ROWS(i6r, I6r, "6")
#undef R4D_ROT_QK_ROWS

/* The same fold into a bf16 cache: the store is the two values the pair's kv_store_bf16 copies. */

/* pair_argmax, the sandwich-norm joins and expert_scale. The joins and expert_scale have no
 * opd_shape: libref has no row for them, and tests/r4d_emu holds their source to the replaced chain
 * bit for bit on the host. pair_argmax is described as libref describes it. */
/* LiLiCorr's correlator: a few microseconds of a draft step each (r4d_lili.hip). */

ROW_DEV_NOTUNE("loop_ctl_bf16", "loop_ctl", "elem",
    "Inkling 2 fused controller: two weightless RMS norms, down projection into f32 scratch, gain and forget projections, tanh and gated blend",
    "M <= 16, n <= 8192, rank <= 256; two chained launches",
    "bf16 x, msg, w_down, w_gain, w_forget and y",
    R4D_PRIO_ONLY, cLoopCtl, r4d_rad_loop_ctl, r4d_rad_loop_ctl_scratch, nullptr, nullptr, r4d_shape_loop_ctl),

ROW_DEV_NOTUNE("loop_ctl_blend_bf16", "loop_ctl_blend", "elem",
    "Inkling 2 controller elementwise tail: (1 - tanh(fp)) * x + tanh(gp) * msg",
    "any M and n",
    "bf16 x, msg, gp, fp and y",
    R4D_PRIO_ONLY, cLoopCtlBlend, r4d_rad_loop_ctl_blend, nullptr, nullptr, nullptr, r4d_shape_loop_ctl_blend),

ROW_DEV_NOTUNE("plane_copy_bf16", "plane_copy", "elem",
    "copy ref->shape[0] rows of width n from src to dst across [M, n] and [1, MT, n] planes",
    "any M and n; 16-byte vectorised when n and pitches are multiples of 8",
    "bf16 src, ref and dst",
    R4D_PRIO_ONLY, cLoopCtlBlend, r4d_rad_plane_copy, nullptr, nullptr, nullptr, r4d_shape_plane_copy),

ROW_DEV_NOTUNE("kv_clip_norm_store_bf16", "kv_clip_norm_store", "attn",
    "Inkling 2 fused K L2 clip + V weightless RMS norm + paged bf16 KV cache scatter, 1 wave/head",
    "head_dim <= 256 and a multiple of 4; negative or out-of-range slots are skipped",
    "bf16 k, v and kv_cache; i32 slot_mapping",
    R4D_PRIO_ONLY, cKvClipNormStoreBf16, r4d_rad_kv_clip_norm_store, nullptr, nullptr, nullptr, r4d_shape_kv_clip_norm_store),

ROW_DEV_NOTUNE("kv_clip_norm_store_i8", "kv_clip_norm_store", "attn",
    "Inkling 2 fused K L2 clip + V weightless RMS norm + paged int8 KV cache scatter, 1 wave/head",
    "head_dim <= 256 and a multiple of 4; negative or out-of-range slots are skipped",
    "bf16 k and v; int8 kv_cache with per-head f16 scales; i32 slot_mapping",
    R4D_PRIO_ONLY, cKvClipNormStoreI8, r4d_rad_kv_clip_norm_store, nullptr, nullptr, nullptr, r4d_shape_kv_clip_norm_store),

ROW_DEV_NOTUNE("qr_l2_clip_bf16", "qr_l2_clip", "elem",
    "Inkling 2 fused Q and R per-group L2 clip with optional position tau, one wave per group",
    "gq dividing nq, gr dividing nr; optional position tau applied equally to both Q and R",
    "bf16 xq, wq, xr, wr, yq and yr; optional i32 positions",
    R4D_PRIO_ONLY, cQrL2Clip, r4d_rad_qr_l2_clip, nullptr, nullptr, nullptr, r4d_shape_qr_l2_clip),

ROW_DEV_NOTUNE("attn_res_mix3_bf16", "attn_res_mix3", "norm",
    "Inkling 2 three-query block attention residuals sharing states and cur reads, optional gains",
    "any M and n; n_state <= 15; register-cached fast path when n_state <= 4 and n <= 3072",
    "bf16 states, cur and y0..y2; f32 q0..q2; optional f32 or bf16 w0..w2",
    R4D_PRIO_ONLY, cAttnResMixMulti, r4d_rad_attn_res_mix3, nullptr, nullptr, nullptr, r4d_shape_attn_res_mix3),

ROW_DEV_NOTUNE("attn_res_mix4_bf16", "attn_res_mix4", "norm",
    "Inkling 2 four-query block attention residuals sharing states and cur reads",
    "any M and n; n_state <= 15; register-cached fast path when n_state <= 4 and n <= 3072",
    "bf16 states, cur and y0..y3; f32 q0..q3",
    R4D_PRIO_ONLY, cAttnResMixMulti, r4d_rad_attn_res_mix4, nullptr, nullptr, nullptr, r4d_shape_attn_res_mix4),










/* Runtime LoRA, the scalar f32 rows (r4d_lora_bf16.hip). No opd_shape: libref describes both ops,
 * so rad-kbench draws the same operands for this row as for the oracle (`slot` in [0, S], S a base
 * row). Not concurrent (rad_kernel_concurrent below). Below the tiled rows, which serve every dtype
 * but f16/f32 activations (R4D_PRIO_LORA_TILED). */
ROW_DEV_NOTUNE("lora_shrink_scalar", "lora_shrink", "gemm",
    "t = x A[slot]^T per row, base rows untouched: one block a row, one wave a column, the k of a lane in order and a fixed xor butterfly across the wave",
    "any M and K, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of a, a_scale and t honoured",
    "bf16 / f16 / f32 a, or fp8_e4m3 / fp8_e5m2 / i8 a with its f32 scale stream; bf16 lora_a; i32 slot; f32 t",
    R4D_PRIO_LORA_SCALAR, cLoraShrink, r4d_rad_lora_shrink),
ROW_DEV_NOTUNE("lora_expand_scalar", "lora_expand", "gemm",
    "y += scale * (t B[slot]^T) per row, base rows neither read nor written: one thread an output, j in order",
    "any M and N, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of t and y honoured",
    D_23,
    R4D_PRIO_LORA_SCALAR, cLoraExpand, r4d_rad_lora_expand),
/* Runtime LoRA, the tiled rows. The grid is row tiles, a tile of base rows leaves on one ballot,
 * and a mixed tile runs one pass per distinct slot; shrink's summation order is fixed by K and R
 * (sh_plan), and expand computes the scalar row's bytes. The shrink split keeps its partials in the
 * op's scratch (the hook sizes it for the band) and its arrival counters in a block keyed on `t`. */
ROW_DEV_NOTUNE("lora_shrink_wmma", "lora_shrink", "gemm",
    "t = x A[slot]^T per row, base rows untouched: WMMA bf16 over 16-row x 16-j tiles, K in 32-wide steps over 4 waves and a K split fixed by K and R, one pass a distinct slot of a tile",
    "any M and K, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of a and t honoured, 16-byte loads where the rows are aligned",
    "bf16 a; bf16 lora_a; i32 slot; f32 t",
    R4D_PRIO_LORA_TILED, cLoraShrinkWmma, r4d_rad_lora_shrink_wmma, r4d_rad_lora_shrink_wmma_scratch),
ROW_DEV_NOTUNE("lora_shrink_wmma_q", "lora_shrink", "gemm",
    "lora_shrink_wmma over fp8 / i8 codes: each code is exact in bf16, and each 32-wide step's partial is scaled by its group's f32 scale",
    "any M and K, a scale group that is a multiple of 32 (or one group across K), 1 <= R <= 65536, 1 <= S <= 2^20; strides of a, a_scale and t honoured",
    "fp8_e4m3 / fp8_e5m2 / i8 a with its f32 scale stream; bf16 lora_a; i32 slot; f32 t",
    R4D_PRIO_LORA_TILED, cLoraShrinkWmmaQ, r4d_rad_lora_shrink_wmma, r4d_rad_lora_shrink_wmma_scratch),
ROW_DEV_NOTUNE("lora_expand_tiled", "lora_expand", "gemm",
    "y += scale * (t B[slot]^T) per row, base rows neither read nor written: 32-row x 128-column tiles, B[slot]'s slab staged in LDS once a tile, the scalar row's j-ascending order an output",
    "any M and N, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of t and y honoured",
    D_23,
    R4D_PRIO_LORA_TILED, cLoraExpand, r4d_rad_lora_expand_tiled),
/* The generators' expand (lora_expand_mm): the same delta on the WMMA, for passes of many rows of
 * one adapter, where the exact row's scalar sum is most of the adapter's cost. */
ROW_DEV_NOTUNE("lora_expand_mm_wmma", "lora_expand_mm", "gemm",
    "y += scale * (bf16(t) B[slot]^T) per row, base rows neither read nor written: WMMA bf16 over 64-row x 64-column tiles, four waves of 2 x 2 16 x 16 tiles, one pass a distinct slot of a tile",
    "any M and N, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of t and y honoured, 16-byte pool loads where B's rows are aligned",
    D_23,
    R4D_PRIO_LORA_TILED, cLoraExpand, r4d_rad_lora_expand_mm),
ROW_DEV_NOTUNE("attn_prefix_self_h128_bf16", "attn_prefix_self", "attn",
    "attention over a paged prefix and the pass's own rows, causal over the own rows or not",
    "head_dim 128, 1..8 query heads a KV head, a flat grid over the sequences' query blocks; the int8 Q.K form (k_i8 / k_scale) at 1 only; the fp8 P.V form (v_scale) at 1 without a prefix",
    "bf16 q/k/v/out and cache, bf16 operands, fp32 accumulate; or i8 Q.K codes, i32 accumulate; or E4M3 V codes and P, fp32 accumulate",
    R4D_PRIO_ONLY, cAttnPrefixSelf, r4d_rad_attn_prefix_self),

ROW_DEV_NOTUNE("attn_dense_h128_bf16", "attn_dense", "attn",
    "dense varlen attention over cu_seqlens, causal or bidirectional",
    "head_dim 128, 1..8 query heads a KV head",
    D_8,
    R4D_PRIO_ONLY, cAttnDenseH128, r4d_rad_attn_dense_h128),

ROW_DEV_NOTUNE("attn_cross_h128_bf16", "attn_cross", "attn",
    "dense varlen attention with the keys bounded apart from the queries (cross attention)",
    "head_dim 128, 1..8 query heads a KV head; attn_dense_h128's kernel",
    D_8,
    R4D_PRIO_ONLY, cAttnDenseH128, r4d_rad_attn_cross),

ROW_DEV_NOTUNE("attn_cross_h64_bf16", "attn_cross", "attn",
    "dense varlen attention with the keys bounded apart from the queries (cross attention)",
    "head_dim 64, 1/2/4/7/8 query heads a KV head; attn_dense_h128's kernel at 64",
    D_8,
    R4D_PRIO_ONLY, cAttnCrossH64, r4d_rad_attn_cross),


ROW_DEV_NOTUNE("attn_dense_h384_bf16", "attn_dense", "attn",
    "one 384-wide head over every row of a segment: an image encoder's mid-block attention",
    "head_dim 384 split across eight waves, 16 queries a workgroup",
    D_8,
    R4D_PRIO_ONLY, cAttnDenseH384, r4d_rad_attn_dense_wide),

ROW_DEV_NOTUNE("attn_dense_h512_bf16", "attn_dense", "attn",
    "one 512-wide head over every row of a segment: an image encoder's mid-block attention",
    "head_dim 512 split across eight waves, 16 queries a workgroup",
    D_8,
    R4D_PRIO_ONLY, cAttnDenseH512, r4d_rad_attn_dense_wide),

ROW_DEV_NOTUNE("attn_dense_h768_bf16", "attn_dense", "attn",
    "one 768-wide head over every row of a segment: an image encoder's mid-block attention",
    "head_dim 768 split across eight waves, 16 queries a workgroup",
    D_8,
    R4D_PRIO_ONLY, cAttnDenseH768, r4d_rad_attn_dense_wide),

ROW_DEV_NOTUNE("attn_dense_h1152_bf16", "attn_dense", "attn",
    "one 1152-wide head over every row of a segment: an image decoder's mid-block attention",
    "head_dim 1152 split across eight waves, 16 queries a workgroup",
    D_8,
    R4D_PRIO_ONLY, cAttnDenseH1152, r4d_rad_attn_dense_wide),

ROW_DEV_NOTUNE("conv2d_nhwc_bf16", "conv2d_nhwc", "conv",
    "an image convolution as an implicit GEMM over (tap, cin), the weight stored tap-major",
    "128 pixels x 64 or 128 output channels a block, 64 K a stage; cin % 8 != 0 takes a direct kernel",
    "bf16 image, weight and bias, fp32 accumulate, one rounding",
    R4D_PRIO_ONLY, cAttnUmt5, r4d_rad_conv2d_nhwc, nullptr, r4d_rad_layout_conv_tap, r4d_rad_relayout_conv_tap, nullptr, r4d_rad_unrelayout_conv_tap),


/* -------------------------------------------------------------------------- audio generation */
ROW_DEV_NOTUNE("conv1d_bf16", "conv1d", "conv",
    "a 1-D convolution over sequences as an implicit GEMM over (tap, cin), the weight tap-major",
    "128 rows x 64 or 128 output channels a block, 64 K a stage; cin % 8 != 0 or cout < 16 takes a direct kernel",
    "bf16 rows, weight, bias and residual, fp32 accumulate, one rounding; act none, tanh or clamp",
    R4D_PRIO_ONLY, cConv1dBf16, r4d_rad_conv1d, nullptr, r4d_rad_layout_conv1d_tap, r4d_rad_relayout_conv1d_tap, nullptr, r4d_rad_unrelayout_conv1d_tap),


ROW_DEV_NOTUNE("conv_t1d_bf16", "conv_t1d", "conv",
    "a transposed 1-D convolution as one implicit GEMM a phase over its one or two taps, the weight phase-major",
    "128 input rows x 64 or 128 output channels a block, a grid slice a phase; cin % 8 == 0",
    "bf16 rows, weight and bias, fp32 accumulate, one rounding",
    R4D_PRIO_ONLY, cAttnUmt5, r4d_rad_conv_t1d, nullptr, r4d_rad_layout_convt_phase, r4d_rad_relayout_convt_phase, nullptr, r4d_rad_unrelayout_convt_phase),

ROW_DEV_NOTUNE("quant_cols_fp8_bf16", "quant_cols_fp8", "quant",
    "E4M3 codes with one scale per column over every row: two passes, column maxima over 32 row chunks then the codes",
    "n a multiple of 8, a thread eight columns; the chunks' maxima in scratch",
    "bf16 in, E4M3 out at its own pitch, f32 scale per column",
    R4D_PRIO_ONLY, cQuantCols, r4d_rad_quant_cols_fp8, r4d_rad_quant_cols_fp8_scratch),

ROW_DEV_NOTUNE("vsa_select_h128_bf16", "vsa_select", "attn",
    "video sparse attention's tile selection: f32 tile means of q, k (and v), f32 tile scores, the top k video tiles of each video query tile ascending, and the coarse softmax over the tiles times the v means",
    "head_dim 128, 4 x 4 x 4 tiles, at most 3072 tiles; the k and v means of a group of heads in scratch, eight (four above 1536 tiles) query tiles a workgroup",
    "bf16 q / k / v / coarse, i32 segs / geom / sel; f32 means, scores and softmax",
    R4D_PRIO_ONLY, cVsa, r4d_rad_vsa_select, r4d_rad_vsa_select_scratch),

ROW_DEV_NOTUNE("attn_vsa_h128_bf16", "attn_vsa", "attn",
    "block-sparse attention over the selected 64-row tiles, with the gated coarse term",
    "head_dim 128, 4 x 4 x 4 tiles, a workgroup two query tiles of one head walking the merge of their key tiles, each tile's rows computed from the geometry; the int8 Q.K form (k_i8 / k_scale)",
    "bf16 q / k / v / coarse / gate / out, i32 segs / geom / sel; bf16 operands, fp32 accumulate; or i8 Q.K codes, i32 accumulate; or E4M3 V codes and P, fp32 accumulate",
    R4D_PRIO_ONLY, cVsa, r4d_rad_attn_vsa),

ROW_DEV_NOTUNE("vsa_select_cdf_h64_bf16", "vsa_select", "attn",
    "NABLA's top-CDF tile selection: bf16-rounded tile means, scores and softmax, the keys sorted in LDS and cut on the f32 running sum, unioned with the sliding-tile window, rows padded with -1",
    "head_dim 64, 1 x 8 x 8 tiles, at most 4096 tiles; the q and k means of a group of heads in scratch, a workgroup a query tile of one head",
    "bf16 q / k, i32 segs / geom / sel; bf16-rounded means, scores and probabilities, f32 sums",
    R4D_PRIO_ONLY, cVsaNabla, r4d_rad_vsa_select, r4d_rad_vsa_select_scratch),

ROW_DEV_NOTUNE("attn_vsa_h64_bf16", "attn_vsa", "attn",
    "block-sparse attention over the selected 64-row tiles, rows of any length ended by -1",
    "head_dim 64, 1 x 8 x 8 tiles, a workgroup two query tiles of one head walking the merge of their key tiles, each tile's rows computed from the geometry",
    "bf16 q / k / v / out, i32 segs / geom / sel; bf16 operands, fp32 accumulate",
    R4D_PRIO_ONLY, cVsaNabla, r4d_rad_attn_vsa),

/* ------------------------------------------------------------------- a video latent upscaler */
ROW_DEV_NOTUNE("conv3d_ndhwc_bf16", "conv3d_ndhwc", "conv",
    "a 3 x 3 x 3 video convolution as an implicit GEMM over (tap, cin): the weight stored tap-major and read into registers, the voxels' tap neighbours staged through LDS",
    "128 voxels x 128 output channels a block, 64 K a stage; k = kt = 3, cin % 8 == 0 (a multiple of 64 decodes the tap once per cin / 64 stages); row pitches honoured, res may alias y",
    "bf16 voxels, weight and residual, bf16 or f32 bias, fp32 accumulate",
    R4D_PRIO_ONLY, cConv3d, r4d_rad_conv3d_ndhwc, nullptr, r4d_rad_layout_conv3d_tap, r4d_rad_relayout_conv3d_tap, nullptr, r4d_rad_unrelayout_conv3d_tap),

/* Hy4Flash RDNA4 kernels */
{ "mla_attn_paged_sink_bf16", "mla_attn_paged_sink", "attn",
  "absorbed latent attention with a window and a sink: a workgroup a row and 16, 32 or 64 heads, "
  "WMMA scores over latent and rotary columns, the stable law (64-token slots from the row's first "
  "visible key with a window, 128 without, 16-token chunks) and a merge that applies the sink once",
  "latent_dim=512, rope_dim=64, heads 8..64 a multiple of 8, block_size a power of two <=256; one page table a "
  "sequence; stable 1 splits at every M (scratch for every row), stable 0 at M<=16 (window) / 32",
  "bf16 Q/rotary/cache/output, f32 sinks, softmax and partials; P as bf16 high plus low part",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cMlaAttnPagedSink), ROW(tMlaSink), nullptr,
  nullptr, nullptr, r4d_rad_mla_attn_paged_sink, r4d_rad_mla_attn_paged_sink_scratch, nullptr,
  nullptr, r4d_shape_mla_attn_paged_sink },
{ "mla_attn_sel_sink_bf16", "mla_attn_sel_sink", "attn",
  "mla_attn_paged_sink_bf16's kernel over a per-row table and length (the indexer's selection), "
  "128-token super-chunks of the table order",
  "latent_dim=512, rope_dim=64, heads 8..64 a multiple of 8, block_size a power of two <=256; stable 1 "
  "splits at every M, stable 0 at M<=32",
  "bf16 Q/rotary/cache/output, f32 sinks, softmax and partials; P as bf16 high plus low part",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cMlaAttnSelSink), ROW(tMlaSink), nullptr,
  nullptr, nullptr, r4d_rad_mla_attn_sel_sink, r4d_rad_mla_attn_sel_sink_scratch, nullptr,
  nullptr, r4d_shape_mla_attn_sel_sink },
{ "attn_kv_sink_h256", "attn_kv_sink", "attn",
  "dense causal WMMA attention over separate key and value rows, a window and a sink a head",
  "head_dim=256 (keys and values), heads<=65535, any window, ragged cu_q/cu_k, bq 64 or 128 query rows a workgroup",
  "bf16 q/k/v/out (16-byte aligned rows), f32 sinks; bf16 Q.K, f16 P.V, f32 softmax",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cAttnKvSink), ROW(tAttnKvSink), nullptr,
  nullptr, nullptr, r4d_rad_attn_kv_sink_h256, nullptr, nullptr, nullptr,
  r4d_shape_attn_kv_sink },
{ "ihc_pre_bf16", "ihc_pre", "norm", "independent hyper-connection read, one workgroup a token row",
  "M 1..65535, n 1..16384, hc 2..8, rows hc (the head) or 2 hc (with post)",
  "bf16 activation, f32 weights and coefficients",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cIhcPre), NOTUNE,
  nullptr, nullptr, r4d_rad_ihc_pre, nullptr, nullptr, nullptr,
  r4d_shape_ihc_pre },
{ "ihc_post_bf16", "ihc_post", "norm", "write of a block's output into the hc streams, in place",
  "M 1..65535, n 1..16384, hc 2..8", "bf16 activation, f32 post",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cMhcPlain), NOTUNE,
  nullptr, nullptr, r4d_rad_ihc_post, nullptr, nullptr, nullptr,
  r4d_shape_ihc_post },
{ "rmsnorm_ihc_junction_bf16", "rmsnorm_ihc_junction", "norm",
  "the iHC junction in one launch, a 512-thread workgroup a token row: [add,] the block's sandwich "
  "norm, ihc_post into the streams, the next connection's ihc_pre from the same registers and the "
  "next block's input norm, with every intermediate the chain stores rounded as it stores it",
  "M 1..65535, n a multiple of 8 up to 16384 (n bf16 in LDS), hc 2..8, rows hc (the head) or 2 hc; "
  "rows of whole 16-byte words, gains and fn 16-byte aligned; tail 0 stops behind ihc_post",
  "bf16 activations, f32 gains, tables and coefficients; byte-identical to add_bf16, rmsnorm_bf16, "
  "ihc_post_bf16, ihc_pre_bf16 and rmsnorm_bf16 in sequence",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cIhcJunction), NOTUNE,
  nullptr, nullptr, r4d_rad_rmsnorm_ihc_junction, nullptr, nullptr, nullptr,
  r4d_shape_rmsnorm_ihc_junction, nullptr, nullptr },
{ "ar_rmsnorm_ihc_junction_4rank", "ar_rmsnorm_ihc_junction", "norm",
  "the four-rank exact one-shot all-reduce of a block's output and the iHC junction after it in "
  "one kernel, on the wide family's transport; a block owns whole rows",
  "exactly 4 ranks, all peer-accessible; a unpitched; hc 2, 4 or 8; exact wire; one-shot: decode heights",
  "bf16 activations, f32 gains and tables; byte-identical to [add_bf16,] all_reduce and rmsnorm_ihc_junction",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cArIhcJunction4), ROW(tAr), nullptr,
  r4d_rad_ar_hc_wide_init, r4d_rad_ar_fini, r4d_rad_ar_rmsnorm_ihc_junction_4rank, nullptr,
  nullptr, nullptr, r4d_shape_rmsnorm_ihc_junction, nullptr, nullptr },
{ "gate_mul_bf16", "gate_mul", "elem", "a * sigmoid(g) with one rounding, eight entries a thread",
  "M 1..65535, any n", "bf16",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cGateMul), NOTUNE,
  nullptr, nullptr, r4d_rad_gate_mul, nullptr, nullptr, nullptr,
  r4d_shape_gate_mul },
{ "mla_project_kv_bf16", "mla_project_kv", "attn",
  "absorbed MLA's per-head projections, K and V widths apart",
  "heads 1..64, k_dim 192, v_dim 256, latent 512, M 1..65535", "bf16",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cMlaProjectKv), ROW(tMlaKv), nullptr,
  nullptr, nullptr, r4d_rad_mla_project_kv, nullptr, nullptr, nullptr,
  r4d_shape_mla_project_kv },
{ "mla_expand_gate_bf16", "mla_expand_gate", "attn",
  "the latent attention's output expanded through kv_b's value rows and gated, one rounding each",
  "heads 1..64, k_dim 192, v_dim 256, latent 512, M 1..65535", "bf16",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cMlaExpandGate), ROW(tMlaKv), nullptr,
  nullptr, nullptr, r4d_rad_mla_expand_gate, nullptr, nullptr, nullptr,
  r4d_shape_mla_expand_gate, nullptr, nullptr },
{ "mla_expand_gate_had_quant_i8g", "mla_expand_gate_had_quant_i8g", "attn",
  "the expansion with the gate and the rotated int8 quantiser of attn_output's input in one launch, "
  "a workgroup a (token tile of 16, head, 128-column group)",
  "heads 1..64, k_dim 192, v_dim 256, latent 512, group 128, M 1..64; 16-byte rows",
  "bf16 in, int8 codes with an f32 scale per (row, 128 columns), an optional bf16 product",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cMlaExpandGateQuant), NOTUNE,
  nullptr, nullptr, r4d_rad_mla_expand_gate_had_quant_i8g, nullptr, nullptr, nullptr,
  r4d_shape_mla_expand_gate_had_quant_i8g, nullptr, nullptr },
{ "mla_kv_split_bf16", "mla_kv_split", "attn", "kv_b output split into k and v heads, a copy",
  "any heads and widths; 16-byte accesses when the widths and pitches are multiples of 8",
  "bf16",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cMlaKvSplit), NOTUNE,
  nullptr, nullptr, r4d_rad_mla_kv_split, nullptr, nullptr, nullptr,
  r4d_shape_mla_kv_split },
{ "dfly_sel_i32", "dfly_sel", "attn",
  "DFly2's draft page table: the source row's recalled pages, then the block's own pages, -1 after",
  "any M, blocks, blocks_in, ratio; i32 operands with unit column strides",
  "i32 in and out; `count` optional",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cDflySel), NOTUNE,
  nullptr, nullptr, r4d_rad_dfly_sel, nullptr, nullptr, nullptr,
  r4d_shape_dfly_sel },
{ "engram_ids_i32", "engram_ids", "vocab", "Engram's hash ids and mask, one thread a (row, head)",
  "ngram 2..8, heads a multiple of ngram-1; ids i32 or i64",
  "i32 tokens, positions, map, state and mask; i64 multipliers, vocabulary sizes and offsets",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cEngramIds), NOTUNE,
  nullptr, nullptr, r4d_rad_engram_ids, nullptr, nullptr, nullptr,
  r4d_shape_engram_ids },
{ "engram_ids_multi_i32", "engram_ids_multi", "vocab",
  "Engram's hash ids across n_layers tables in one launch, one thread a (layer, row, head)",
  "n_layers >= 1, ngram 2..8, heads a multiple of ngram-1; ids i32 or i64",
  "i32 tokens, positions, state and mask; WTAB tables (or stacked) of map, mult, vocab_sizes, offsets",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cEngramIdsMulti), NOTUNE,
  nullptr, nullptr, r4d_rad_engram_ids_multi, nullptr, nullptr, nullptr,
  r4d_shape_engram_ids_multi },
{ "engram_norm_bf16", "engram_norm", "norm", "one rms norm a head of the gathered rows, one wave a head",
  "any heads and n", "bf16",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cEngramNorm), NOTUNE,
  nullptr, nullptr, r4d_rad_engram_norm, nullptr, nullptr, nullptr,
  r4d_shape_engram_norm },
{ "engram_gate_bf16", "engram_gate", "norm", "Engram's gate and its add into the hc streams, one workgroup a row",
  "hc 1..8, any n", "bf16 activations and gains, i32 mask",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cEngramGate), NOTUNE,
  nullptr, nullptr, r4d_rad_engram_gate, nullptr, nullptr, nullptr,
  r4d_shape_engram_gate },
{ "engram_gate_ihc_attn_bf16", "engram_gate_ihc_attn", "norm",
  "engram_gate, ihc_pre, rmsnorm and optional had_quant_act_i8g in one 512-thread launch",
  "hc 2..8, n 8..16384 a multiple of 8 (n % 128 == 0 when xq/xs passed), 16-byte aligned rows, fn, w_next",
  "bf16 activations, f32 or bf16 Engram gains, f32 iHC/norm weights, i32 mask, optional i8 xq / f32 xs",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cEngramGateIhcAttn), NOTUNE,
  nullptr, nullptr, r4d_rad_engram_gate_ihc_attn, nullptr, nullptr, nullptr,
  r4d_shape_engram_gate_ihc_attn, nullptr, nullptr },
{ "idx_pool_gated_fp8", "idx_pool_gated_fp8", "attn",
  "pool 4 token keys into one f32 indexer key (gated softmax pool, norm, rotary), then the "
  "128-wide Hadamard and E4M3 codes at a power-of-two scale",
  "n 128, ratio 4, any even rotary_dim up to 128, mode gptj or imrope_gptj",
  "bf16 keys, f32 wv/wg/ape, f32 or bf16 gain, i32 positions and pages, dsa_pool's packed u8 cache "
  "page, E4M3 codes and f32 scales",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cIdxPoolGated), NOTUNE,
  nullptr, nullptr, r4d_rad_idx_pool_gated_fp8, nullptr, nullptr, nullptr,
  nullptr },
{ "idx_pool_gated_i8", "idx_pool_gated_i8", "attn",
  "pool 4 token keys into one f32 indexer key (gated softmax pool, norm, rotary), then the "
  "128-wide Hadamard and symmetric int8 codes at an f32 scale amax / 127",
  "n 128, ratio 4, any even rotary_dim up to 128, mode gptj or imrope_gptj",
  "bf16 keys, f32 wv/wg/ape, f32 or bf16 gain, i32 positions and pages, dsa_pool's packed u8 cache "
  "page, int8 codes and f32 scales",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cIdxPoolGated), NOTUNE,
  nullptr, nullptr, r4d_rad_idx_pool_gated_i8, nullptr, nullptr, nullptr,
  nullptr },
{ "idx_pool_gated_f32", "idx_pool_gated", "attn",
  "pool 4 token keys into one indexer key: gated softmax pool in f32, norm, rotary at the group's "
  "first position, bf16",
  "n 128, ratio 4, any even rotary_dim up to 128, mode gptj or imrope_gptj",
  "bf16 keys, f32 wv/wg/ape, f32 or bf16 gain, i32 positions and pages, bf16 cache and output",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cIdxPoolGated), NOTUNE,
  nullptr, nullptr, r4d_rad_idx_pool_gated, nullptr, nullptr, nullptr,
  nullptr },
{ "qsa_work_pool_tail_bf16", "qsa_work_pool_tail", "attn",
  "the indexer's key side in one launch: gather the blocks this step completes out of `k` and the "
  "tail state, pool each into its group key, and park the chunk's last `ring` keys in the tail",
  "n 128, ratio 4, any even rotary_dim up to 128, mode gptj or imrope_gptj; any declared sequence "
  "maximum (the real count comes off cu_seqlens at issue); `work` is a HOST bound and slots past "
  "the real count report page -1; the tail is stored here only while a chunk's rows are <= "
  "ring - ratio + 1",
  "bf16 keys, an i32 position, cu_seqlens and a block table in; a bf16 tail in and out, an i32 "
  "page, first-token position and count out, f32 wv/wg/ape and the pool's bf16 cache page",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cQsaWorkPoolTail), NOTUNE,
  nullptr, nullptr, r4d_rad_qsa_work_pool_tail, nullptr, nullptr, nullptr,
  r4d_shape_qsa_work_pool_tail, nullptr, nullptr },
{ "qsa_norm_work_pool_tail_bf16", "qsa_norm_work_pool_tail", "attn",
  "the indexer's key side in one launch: on-the-fly rmsnorm on `k`, gather, bf16 pool and full "
  "tail store for all M and sequence lengths",
  "n 128, ratio 4, any even rotary_dim up to 128, mode gptj or imrope_gptj; any M and any "
  "sequence length (last-block tail store when any sequence exceeds ring - ratio + 1 and grid > 1)",
  "bf16 keys, key_gain, i32 positions/cu/bt/page/bpos/nc, bf16 tail in/out, bf16 cache",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cQsaWorkPoolTail), NOTUNE,
  nullptr, nullptr, r4d_rad_qsa_norm_work_pool_tail, nullptr, nullptr, nullptr,
  r4d_shape_qsa_norm_work_pool_tail, nullptr, nullptr },
{ "qsa_norm_work_pool_tail_fp8", "qsa_norm_work_pool_tail_fp8", "attn",
  "the FP8 indexer's key side in one launch: on-the-fly rmsnorm on `k`, gather, FP8 Hadamard pool "
  "and full tail store for all M and sequence lengths",
  "n 128, ratio 4, any even rotary_dim up to 128, mode gptj or imrope_gptj; any M and any "
  "sequence length",
  "bf16 keys, key_gain, i32 positions/cu/bt/page/bpos/nc, bf16 tail in/out, u8 packed fp8 cache",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cQsaWorkPoolTail), NOTUNE,
  nullptr, nullptr, r4d_rad_qsa_norm_work_pool_tail_fp8, nullptr, nullptr, nullptr,
  r4d_shape_qsa_norm_work_pool_tail_fp8, nullptr, nullptr },
{ "qsa_norm_work_pool_tail_i8", "qsa_norm_work_pool_tail_i8", "attn",
  "the INT8 indexer's key side in one launch: on-the-fly rmsnorm on `k`, gather, INT8 Hadamard pool "
  "and full tail store for all M and sequence lengths",
  "n 128, ratio 4, any even rotary_dim up to 128, mode gptj or imrope_gptj; any M and any "
  "sequence length",
  "bf16 keys, key_gain, i32 positions/cu/bt/page/bpos/nc, bf16 tail in/out, u8 packed i8 cache",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cQsaWorkPoolTail), NOTUNE,
  nullptr, nullptr, r4d_rad_qsa_norm_work_pool_tail_i8, nullptr, nullptr, nullptr,
  r4d_shape_qsa_norm_work_pool_tail_fp8, nullptr, nullptr },
{ "idx_score_bf16", "idx_score", "attn",
  "the compressed indexer's group score: sum over heads of gate-weighted relu(q . key), the two "
  "halves of the heads added",
  "n 128, 16 heads, up to 2^20 groups a row, any M (a row's bytes do not depend on M)",
  "bf16 queries, gates and keys, an i32 page table, f32 scores; a group without a page scores -inf",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cIdxScore), NOTUNE,
  nullptr, nullptr, r4d_rad_idx_score, nullptr, nullptr, nullptr,
  nullptr },
{ "iota", "iota", "elem",
  "an arithmetic index sequence", "contiguous i32", "i32",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, r4d_rad_iota },
{ "sub_i32", "sub_i32", "elem",
  "a device int32 vector less a device scalar", "contiguous i32", "i32",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, r4d_rad_sub_i32 },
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
#undef D_8
#undef D_9
#undef D_10
#undef D_11
#undef D_12
#undef D_13
#undef D_14
#undef D_15
#undef D_16
#undef D_17
#undef D_18
#undef D_19
#undef D_20
#undef D_21
#undef D_22
#undef D_23


/* ================================================================================== the exports */

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr4d",
    "0.5.0",
    "the RDNA4 (gfx1201) kernel library: paged and dense attention, gated delta net, "
    "all-reduce over P2P or a host-memory mailbox, skinny and tiled quantised GEMM, and the "
    "rotate-and-quantise fusions",
    "gfx1201",
};

/* r4d_record_dispatches' log, read by r4d_emit (r4d_emit.h). */
const void** r4d_dispatch_log = nullptr;
int          r4d_dispatch_cap = 0;
int          r4d_dispatch_n   = 0;

extern "C" int r4d_record_dispatches(const void** fns, int cap) {
    const int n = r4d_dispatch_n;
    r4d_dispatch_log = fns;
    r4d_dispatch_cap = fns ? cap : 0;
    r4d_dispatch_n   = 0;
    return n;
}

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_uses_generic(void) { return 1; }

/* libr4d declines a machine whose cards are all another family's. The loader would leave its
 * device rows out there (no code object fits), but the library would still load and declare its
 * schemas, and an architecture plugin that asks whether an op is declared (rad_op_declared) would
 * then pick a fused form only libr4d implements, a startup hole on that card: on a Strix Halo,
 * Qwen3.8-Flash-Next's IQR-V4 container asked for ngram_hint, gate_had_quant_i8g and
 * attn_paged_gate_had_quant.
 *
 * The test reads the KFD topology (gfx_target_version 120000..129999 is the gfx12 family) rather
 * than asking a runtime, which open must not initialise. Unlike libr3d and libhalo, libr4d stays
 * loaded where no card is listed at all (no topology, or a container given no /dev/kfd): it is
 * the library rad-convert lays containers out for, and the host-only tests open it, on machines
 * with no card. It declines only where KFD lists a card and none is gfx12. */
extern "C" int rad_plugin_open(void) {
    /* One check, and it covers every row in the table - the derived host twins included, since
     * rad_kernel_at walks them. A row that asks for a bounded all-reduce slot must name an entry that
     * windows. */
    for (int i = 0; i < rad_kernel_count(); i++) {
        const RadKernelInfo* k = rad_kernel_at(i);
        if (!k || r4d_ar_row_decl_ok(k->init, k->launch)) continue;
        std::fprintf(stderr, "[r4d] row '%s' names a windowed all-reduce slot and its entry does "
                             "not window\n", k->name);
        return RAD_E_INVAL;
    }

    if (::access("/dev/kfd", R_OK | W_OK) != 0) return RAD_OK;
    const char* root = "/sys/class/kfd/kfd/topology/nodes";
    DIR* d = opendir(root);
    if (!d) return RAD_OK;
    bool card = false, gfx12 = false;
    while (const dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        const std::string path = std::string(root) + "/" + e->d_name + "/properties";
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) continue;
        char key[64];
        unsigned long long v = 0;
        while (std::fscanf(f, "%63s %llu", key, &v) == 2) {
            if (std::strcmp(key, "gfx_target_version") || v == 0) continue;   /* 0: a CPU node */
            card = true;
            if (v >= 120000ull && v < 130000ull) gfx12 = true;
        }
        std::fclose(f);
    }
    closedir(d);
    return card && !gfx12 ? RAD_E_UNSUPPORTED : RAD_OK;
}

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
/* ================================================================================ the host twins
 *
 * Without peer access, the same collectives run with their mailbox in host memory. Every row using
 * one of the three all-reduce inits gets a twin: same op, kernel, launch, fini, priority and tuning
 * axes, `_host` appended to its name, device.p2p == 1 turned into device.p2p == 0, and the init
 * that puts every rank's exchange buffers in pinned host memory (r4d_ar_entry.hip, build). Exactly
 * one of a pair matches any machine.
 *
 * Twins are derived, so they cannot drift from the table. A collective row that does not require
 * device.p2p == 1 gets no twin, and r4d_selftest fails it. */
namespace {

struct HostTwin {
    RadKernelInfo              info;
    std::string                name, computes, shape;
    std::vector<RadConstraint> c;
};

RadInitFn host_init_for(RadInitFn f) {
    if (f == r4d_rad_ar_init)             return r4d_rad_ar_host_init;
    if (f == r4d_rad_ar_ln_init)          return r4d_rad_ar_ln_host_init;
    if (f == r4d_rad_ar_hc_wide_init)     return r4d_rad_ar_hc_wide_host_init;
    if (f == r4d_rad_ar_mhc_wide_init)    return r4d_rad_ar_mhc_wide_host_init;
    if (f == r4d_rad_ar_win_init)         return r4d_rad_ar_win_host_init;
    if (f == r4d_rad_ar_ln_win_init)      return r4d_rad_ar_ln_win_host_init;
    if (f == r4d_rad_ar_hc_wide_win_init) return r4d_rad_ar_hc_wide_win_host_init;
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

extern "C" int rad_kernel_count(void) {
    return (int)(sizeof(kKernels) / sizeof(kKernels[0])) + (int)host_twins().size();
}
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    if (i < 0 || i >= rad_kernel_count()) return nullptr;
    const int n = (int)(sizeof(kKernels) / sizeof(kKernels[0]));
    if (i < n) return &kKernels[(size_t)i];
    return &host_twins()[(size_t)(i - n)].info;
}

/* Which rows touch nothing but their operands and scratch (rad_abi.h). The exceptions keep state
 * between launches keyed on the stream (arrival counters, split workspaces allocated once), so only
 * the stream's ordering keeps two launches from sharing it:
 *
 *   hc_* and mtp_enter  r4d_hc_bf16.hip's mix counters, one block a stream
 *   gemm_w4a8_tiled,    the split tail's workspace and counters, one a (device, stream)
 *   gemm_w8a8_tiled
 *   every collective    the peer flags and exchange buffers the all-reduces own
 *
 * gemm_i8a8_nt_m16's finisher counters are keyed on the stream and the output;
 * gemm_mxfp4a8_decode's (and gemm_mxfp4a8_decode_shortk's, the same entry) and
 * gemm_mxfp4a8_gated_gemv's (and _gated_gemv_wide's) split partials are the op's scratch and their arrival counters are keyed
 * on the output alone; router_gemm_topk_scatter_bf16's arrival counter belongs to its op instance
 * (taken at init, one per declared op and band). Concurrent launches never share these, so those
 * five rows are concurrent. A new row with stream-ordered state belongs in the list above.
 *
 *   lora_*              ordered on purpose: the core appends them behind the GEMM whose `y` they
 *                       update and refills the pools they read between steps with its own copies,
 *                       so they stay out of the replay's overlap analysis. */
extern "C" int rad_kernel_concurrent(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    if (k->family && std::strcmp(k->family, "ar") == 0) return 0;
    static const char* const kStateful[] = {
        "hc_", "mtp_enter", "ar_", "gemm_w4a8_tiled", "gemm_w8a8_tiled", "lora_",
        /* The residency map's epoch, hand, heat counters and counters live across launches. */
        "kv_resolve",
        // Each model-local entry validates metadata before its dependent data launch.
        "position_scale_", "ministral_rope_", "pixtral_rope_", "pixtral_merge_", "embed_attn_",
        "seg_mean_bf16_sum",
    };
    for (const char* p : kStateful)
        if (std::strncmp(k->name, p, std::strlen(p)) == 0) return 0;
    return 1;
}

/* R4D_ATTN_GQ_CHAIN=1 (read once a process): the gated decode attention rows at four ranks chain
 * (rad_kernel_chain below). Unset, they stay plain, as before. */
static int r4d_attn_gq_chain_on(void) {
    static const int on = [] {
        const char* e = std::getenv("R4D_ATTN_GQ_CHAIN");
        return e && e[0] == '1' && e[1] == 0 ? 1 : 0;
    }();
    return on;
}

/* Which rows can chain (RadKernelChainFn, rad_abi.h): every kernel their launch emits has a
 * chained form (r4d_chain.h) the launch selects from the `chain` parameter. A row joins this list
 * only once all of its kernels have one.
 *
 * They answer 2: every chained form here ends its wait in r4d_chain_acquire, which empties the
 * scalar data cache behind the fence, so the engine may issue their packets without the packet
 * processor's acquire. A form that waited without it would have to keep this at 1 for the whole
 * library: one row's 1 keeps the fences on every chained packet of the engine. */
extern "C" int rad_kernel_chain(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    /* RADIANCE_R4D_CHAIN_SKIP=row,row: rows kept plain for one run, to measure a row's chained
     * form against its plain one without a rebuild. */
    if (const char* skip = std::getenv("RADIANCE_R4D_CHAIN_SKIP")) {
        const size_t n = std::strlen(k->name);
        for (const char* p = skip; (p = std::strstr(p, k->name)) != nullptr; p += n)
            if ((p == skip || p[-1] == ',') && (p[n] == ',' || p[n] == '\0')) return 0;
    }
    static const char* const kChained[] = {
        "gemm_w4a8_nt_m64", "qkv_norm_rope_bf16",
        /* the four-bit asymmetric weight's decode GEMM (a Glimmer or Gemma a4 trunk, HYV3's w4),
         * as one launch of up to 32 rows */
        "gemm_w4a16_asym_nt_m64",
        "qkv_norm_rope_kv_store_i8", "qkv_norm_rope_kv_store_bf16",
        /* the split-KV decode and its merge (r4d_decode_launch_win); their prefill kernel stays
         * plain, and the backend chains only the kernels named r4dchain* */
        "attn_decode_h256_gqa2_i8", "attn_decode_h256_gqa2_bf16kv",
        "attn_decode_h128_gqa3_i8", "attn_decode_h128_gqa3_bf16kv",
        "attn_qrow_decode_h256_gqa2_i8", "attn_qrow_decode_h256_gqa2_bf16kv",
        /* ...and their tree verify forms (O_TREE instances, the same launch) */
        "attn_qrow_tree_decode_h256_gqa2_i8", "attn_qrow_tree_decode_h256_gqa2_bf16kv",
        /* the fused junction: at two ranks its one-shot form at the decode width (a wider launch
         * stays plain), on the per-row, the grouped and the rotated int8 grids; at four ranks its
         * tail form (the two-shot with the junction after it) only. The mHC pair's four-rank
         * forms (ar_mhc_post_collapse_rmsnorm, ar_mhc_post) chain too: wide at M <= 4, tail at
         * M = 5..32, ti8 where the wire is 6. */
        "ar_rmsnorm_quant_i8", "ar_rmsnorm_quant_i8g", "ar_rmsnorm_quant_i8_4rank",
        "ar_rmsnorm_had_quant_i8g", "ar_rmsnorm_had_quant_iq8r", "ar_rmsnorm_had_quant_iq8r_4rank",
        "ar_rmsnorm_post_had_quant_iq8r", "ar_rmsnorm_post_had_quant_iq8r_4rank",
        /* ...and its bf16 form (no quantiser) for the bf16 blocks' fold, at the same width */
        "ar_rmsnorm_bf16",
        "ar_mhc_post_collapse_rmsnorm_4rank", "ar_mhc_post_collapse_rmsnorm_4rank_ti8",
        "ar_mhc_post_3rank", "ar_mhc_post_4rank", "ar_mhc_post_4rank_ti8",
        "ar_mhc_post_collapse_rmsnorm_3rank", "ar_mhc_post_collapse_rmsnorm_6rank",
        /* the 31B's full layers: the windowed attention and its merge (r4d_attn_paged_window.hip,
         * at decode heights) and the int8 quantiser before o_proj; h512 at every TP's gqa */
        "attn_qrow_h512_gqa2_i8kv", "attn_qrow_h512_gqa2_bf16kv",
        "attn_qrow_h512_gqa4_i8kv", "attn_qrow_h512_gqa4_bf16kv",
        "attn_qrow_h512_gqa8_i8kv", "attn_qrow_h512_gqa8_bf16kv",
        "attn_qrow_tree_h512_gqa2_i8kv", "attn_qrow_tree_h512_gqa2_bf16kv",
        "attn_qrow_tree_h512_gqa4_i8kv", "attn_qrow_tree_h512_gqa4_bf16kv",
        "attn_qrow_tree_h512_gqa8_i8kv", "attn_qrow_tree_h512_gqa8_bf16kv",
        "quant_act_i8g",
        /* DFlash2's query and context passes: the narrow fp8 GEMMs (the gated gate_up among
         * them), the activation quantiser, the norms, the conv projection, the opening
         * convolution and the verify-height reductions */
                "gemm_fp8a8_nt_m16", "gemm_i8a8_nt_m16", "quant_act_fp8", "quant_act_fp8_g32", "rmsnorm_bf16",
                "add_rmsnorm_bf16",
                "dflash_conv_had_quant_i8g_bf16", "dflash_conv_add_rmsnorm_bf16",
        /* several int8 linears in one K-parallel launch (gemm_nt_q_multi) */
        "gemm_i8a8_multi_m16", "gemm_i8a8_gated", "gemm_i8a8_quant_fp8", "gemm_i8a8_relu2_had_i8g",
        /* IQ8R's decode chain: the narrow GEMM, the activation quantiser and the fused norm,
         * gated and gate producers. Of their 128-group twins the gated and gate producers are
         * in (below, beside the trellis GEMMs they feed); the other two stay out: a quantiser
         * chained between two plain GEMMs measured slower (IQ4R-S-V4, 8 sequences: 77.4
         * against 76.5 ms). */
        "gemm_iq8r_nt_m16", "had_quant_act_iq8r", "rmsnorm_had_quant_iq8r",
        "gated_had_quant_iq8r", "gate_had_quant_iq8r",
        "gemm_bf16_nt_m16", "gemm_bf16_nt_m64",
        "gemm_bf16_nt_f32_m16", "gemm_bf16_nt_f32_m64",
        /* ...and its biased form (gemm_nt_bias at decode heights) */
        "gemm_bf16_nt_bias_m64",
        /* Ming-3.0-tts's frame: the flow head's rotary and attention, and the talker's windowed
         * decode attention and merge at seven query heads a KV head; the rotary from a table its
         * talker, vocoder and reference encoder share (DeepSeek V4.1 issues it too, and chains
         * it in its decode step) */
        "attn_dense_rope_h64_bf16", "attn_window_h64_gqa7_bf16kv", "ds41_rope_rows_bf16",
        /* ...and its vocoder's and reference encoder's short window */
        "attn_window_small_h64_gqa7_bf16kv",
        /* ...and the same GEMM over a bf16x12 weight at decode heights (its prefill row,
         * gemm_bf16x12_nt_tiled, stays plain) */
        "gemm_bf16x12_nt_m16", "gemm_bf16x12_nt_m64",
        "ar_oneshot_3rank_exact", "ar_oneshot_4rank_exact", "ar_twoshot_4rank_exact",
        "ar_oneshot_8rank_exact", "ar_twoshot_8rank_exact",
        /* the two-rank one-shot at a decode-sized message, and the rotated wire's row for the
         * messages under its size floor, which the exact kernel carries */
        "ar_oneshot_2rank_exact", "ar_oneshot_2rank_wht6",
        /* the decode tail: the embedding, the sampled rows' gather, the lm_head's WMMA pass (the
         * matvec below three rows stays plain) and the soft-cap */
        "embed_lookup_bf16", "gather_rows_bf16", "logits_gemm_i8",
        "logit_softcap_bf16", "logit_softcap_f32",
        /* the vocab-parallel sampler's candidate chain (temperature, top-k, the gathered sets'
         * merge, the pick) and its all-gather, and DFlash2's draft head, row top-k, merge and
         * selector */
        "sample_temp_f32", "sample_topk_f32", "sample_merge_topk_f32", "sample_pick_f32",
        "ar_gather_4rank", "gemm_w8a8_nt_m64", "rowtopk_bf16", "rowtopk_merge",
        /* the weight read beside a collective (its blocks add before reading, r4d_prefetch.hip) */
        "prefetch",
        /* Flash-Next's decode pass: the connection's fused read, the fused router and the
         * routed trellis GEMM at decode heights (their other forms stay plain), the computed
         * trellis's GEMV and 16-token tile, plain and gated, and the 128-group gated and gate
         * quantisers (the gated one for E4M3 codes too, which the w4 experts read) */
        "hc_write_bf16", "hc_read_bf16", "hc_write_read_bf16",
        "hc_read_e4m3", "hc_write_read_e4m3", "router_gemm_topk_scatter_bf16", "moe_gemm_iqr", "moe_gemm_iqr_mod4",
        "gemm_iqr_nt_m64", "gemm_iqr_gated", "gated_quant_fp8", "gated_had_quant_i8g", "gate_had_quant_i8g", "gated_quant_fp8_g32",
                "gdn_conv_recurrent_update_k128_v128_bf16", "gdn_conv_recurrent_update_had_k128_v128_bf16",
        /* ...and their tree verify forms (TREE instances, the same launch shape) */
        "gdn_conv_recurrent_update_tree_k128_v128_bf16",
        "gdn_conv_recurrent_update_had_tree_k128_v128_bf16",
        /* ...and the connection's write folded into the two-rank all-reduce, alone and behind
         * the routed gather (the exact wire's kernels; the rotated wire's stay plain) */
        "ar_hc_write", "ar_gather_hc_write", "ar_wres_write", "ar_wres_write_4rank",
        "ar_wres_write_read_had_quant_i8g", "ar_wres_write_read_had_quant_iq8r",
        "ar_gather_rmsnorm_had_quant_i8g", "ar_gather_rmsnorm_had_quant_iq8r",
        /* ...and the four-rank exact pair (r4d_ar_oneshot_Nrank_exact.hip), at up to 32 rows: their
         * one-shot and register forms chain; the gather's inverse-table form stays plain */
        "ar_hc_write_4rank", "ar_gather_hc_write_4rank",
        /* the routed GEMM's other formats at decode heights (r4d_moe.hip's decode band, the
         * sorted operand's down kernel among them) */
        "moe_gemm_w4a8", "moe_gemm_w4a8_mod4", "moe_gemm_mxfp4a8", "moe_mxfp4_relu2_fp8",
        "moe_gemm_i8a8", "moe_gemm_i8a8_gated", "moe_gemm_i8a8_mod4", "moe_gemm_w4a8i8", "moe_gemm_w4a8i8_mod4",
        /* the sparse-attention layers' selection: the pages' work list and tail store, the block
         * keys, the WMMA score, the per-query select (its split forms stay plain), and the
         * norm-rope-gate producers in front of the selection and of the attention */
        "qsa_score_bf16", "qsa_score_bf16_h16", "qsa_work_bkey_tail_bf16",
        "qsa_select_i32", "qk_norm_rope_gate",
        /* Inkling 2's: SiTU and the fused 128-group norm in front of its chained int8 GEMMs (121
         * a verify pass, each of which left a packet-processor gap: tp 2, depth 7, one stream
         * -3.5 to -4.1 % a step with the activation quantiser below). had_quant_act_i8g stays
         * out: Flash-Next reads it 193 times a pass, and chained it measured +1 % a step at eight
         * streams. */
        "rmsnorm_had_quant_i8g",
        "qk_norm_rope_gate_kv_store_i8", "qk_norm_rope_gate_kv_store_bf16",
        "qk_norm_rope_gate_kv_store_i4r", "qk_norm_rope_gate_kv_store_i6r",
        /* ...and those layers' decode attention and its merge at Flash-Next's two geometries,
         * every cache layout (the forms with a gate folded into the merge stay plain) */
        "attn_decode_h256_gqa12_bf16kv", "attn_decode_h256_gqa12_i8",
        "attn_decode_h256_gqa6_bs4_bf16kv", "attn_decode_h256_gqa6_bs4_i8",
        "attn_decode_h256_gqa12_i4r", "attn_decode_h256_gqa6_bs4_i4r",
        "attn_decode_h256_gqa12_i6r", "attn_decode_h256_gqa6_bs4_i6r",
        /* ...and Qwen4-35B-A3B's at four ranks (gqa 4) and at one or two (gqa 8), 4-token pages */
        "attn_decode_h256_gqa4_bs4_bf16kv", "attn_decode_h256_gqa4_bs4_i8",
        "attn_decode_h256_gqa4_bs4_i4r", "attn_decode_h256_gqa4_bs4_i6r",
        "attn_decode_h256_gqa8_bs4_bf16kv", "attn_decode_h256_gqa8_bs4_i8",
        "attn_decode_h256_gqa8_bs4_i4r", "attn_decode_h256_gqa8_bs4_i6r",
        /* ...and the dense layout's decode attention and merge at six query heads a KV head
         * (Qwen3.8-27B), the int8 and bf16 caches */
        "attn_decode_h256_gqa6_i8", "attn_decode_h256_gqa6_bf16kv",
        /* ...and its tree verify at up to six waves (O_TREE instances, the same merge) */
        "attn_tree_decode_h256_gqa6_i8", "attn_tree_decode_h256_gqa6_bf16kv",
        /* a layer's plain experts beside a quantised table: their bf16 routed GEMM with its run
         * map and the gated product between the pair, up to a decode step's routed slots */
        "moe_gemm_bf16", "silu_mul_bf16",
        /* the pass's single launches at decode heights: the n-gram ids, the connection's entry,
         * the rotary table, the n-gram block's gate, convolution and sum */
        "hc_enter_bf16", "rope_table_f32",
        "add_bf16", "mul_bf16",
        "relu2_clamped_bf16", "relu2_clamped_quant_fp8_g32", "relu2_clamped_had_quant_i8g",
        "relu2_clamped_had_quant_iq8r",
        "wres_read_bf16", "wres_read_had_quant_i8g", "wres_read_had_quant_i8g_dual",
        "wres_read_had_quant_iq8r", "wres_read_had_quant_iq8r_dual",
        "gdp_gate_norm_had_quant_i8g", "wres_write_bf16",
        "gdp_update_k128_bf16",
        "mqa_attn_sparse_h256_bf16", "mqa_attn_sparse_h256_fp8ds",
        "dsa_index_store_fp8", "dsa_token_score_fp8_h4", "dsa_token_select_nemo_i32",
        "dsa_quant_pow2_e4m3", "kv_store_fp8ds",
        /* Gemma 3's decode layer: the GELU product, the bf16 cache's store, the 128-wide q|k|v
         * norm and rotation, and its decode attention and merge at two query heads a KV head */
        "gelu_mul_bf16", "kv_store_bf16", "qkv_norm_rope_h128_bf16", "attn_decode_h128_gqa2_bf16kv",
        "attn_decode_h128_gqa2_i8",
        /* the draft head's pass: its entry, the two-bit vocabulary GEMM (the quantiser with the
         * group sums it reads is quant_act_i8's other form) and the candidates' rescoring */
        "mtp_enter_bf16", "mtp_enter_e4m3", "gemm_w2a8_nt", "logit_rerank_i8",
        "logit_rerank_iqr",
        /* the plain bf16 decode layer of the small models: the rotary and the gate's sigmoid,
         * the split-KV decode and merge at four and eight query heads a KV head (Qwen3.5-0.8B
         * and siblings, MiniCPM5), and the windowed attention at head_dim 128 (Unlimited-OCR).
         * Not rope_rows_bf16, rmsnorm_rows_bf16 or causal_conv1d_bf16, though their launches have
         * chained forms: LFM2 and LFM3 issue them, and with them chained the 3B LFM2's
         * step was 1% slower (11.31 to 11.44 ms on one R9700), the long bf16 GEMMs between them
         * losing more to the kernels launched ahead than the launch gaps returned. */
        "rope_bf16", "sigmoid_bf16",
        "attn_decode_h256_gqa4_i8", "attn_decode_h256_gqa4_bf16kv",
        "attn_decode_h256_gqa8_bf16kv", "attn_decode_h256_gqa8_i8",
        "attn_decode_h128_gqa8_bf16kv", "attn_decode_h128_gqa8_i8",
        "attn_window_h128_gqa1_bf16kv", "attn_window_h128_gqa1_i8kv",
        "attn_window_h128_gqa16_bf16kv", "attn_window_h128_gqa16_i8kv",
        "attn_decode_h128_gqa16_bf16kv", "attn_decode_h128_gqa16_i8",
        /* ...and the sliding layers' decode and verify at the same geometry (Muse Glimmer) */
        "attn_decode_h128_gqa16w_bf16kv", "attn_decode_h128_gqa16w_i8",
        "attn_qrow_h128_gqa1_bf16kv", "attn_qrow_h128_gqa1_i8kv",
        /* the routed experts' rows summed back to token order, where that is one launch. The gated
         * delta net's convolution and recurrent update as two ops (the plain-bf16 plugins) have
         * no chained form: tried, Qwen3.5-0.8B's step gained 1.5% and Qwen3.8-27B's as bf16
         * lost 2.5% (47.4 to 48.6 ms), its long bf16 GEMMs slowed by what launches ahead. */
        "moe_gather_bf16", "moe_gather_inv_bf16",
        /* a DFlash2 drafter's block: its windowed attention and merge at head_dim 128 and four
         * query heads a KV head, and the int8 cache's store */
        "attn_decode_h128_gqa4_i8", "attn_decode_h128_gqa4_bf16kv",
        "kv_store_i8",
        "attn_rel_h128_gqa1_bf16kv", "attn_rel_h128_gqa1_i8kv",
        "attn_rel_h128_gqa2_bf16kv", "attn_rel_h128_gqa2_i8kv",
        "attn_rel_h128_gqa3_bf16kv", "attn_rel_h128_gqa3_i8kv",
        "attn_rel_h128_gqa3_bf16kv_short", "attn_rel_h128_gqa3_i8kv_short",
        "attn_rel_h128_gqa4_bf16kv", "attn_rel_h128_gqa4_i8kv",
        "attn_rel_h128_gqa8_bf16kv", "attn_rel_h128_gqa8_i8kv",
        "gemm_nt_f32_bf16",
        "router_sigmoid_topk_f32", "router_sigmoid_topk_scatter_f32",
        "router_sigmoid_gemm_topk_scatter_bf16",
        "loop_ctl_bf16", "loop_ctl_blend_bf16", "plane_copy_bf16",
        "kv_clip_norm_store_bf16", "kv_clip_norm_store_i8", "qr_l2_clip_bf16",
        "attn_res_mix3_bf16", "attn_res_mix4_bf16",
        "vha_postmix_bf16", "vha_postmix_partial_bf16", "vha_postmix_finish_bf16",
        "logits_gemm_bf16_cols",
        /* Hy4Flash decode chain: already-compiled r4dchain forms (eliminates ~600 ord1 drains) */
        "mla_attn_paged_sink_bf16", "mla_attn_sel_sink_bf16",
        "mla_expand_gate_had_quant_i8g", "mla_expand_gate_bf16", "mla_project_kv_bf16",
        "rmsnorm_ihc_junction_bf16", "ar_rmsnorm_ihc_junction_4rank",
        "ihc_pre_bf16", "ihc_post_bf16",
        "engram_gate_ihc_attn_bf16", "engram_ids_multi_i32",
        "engram_gate_bf16", "engram_norm_bf16", "engram_ids_i32",
        "qsa_work_pool_tail_bf16", "qsa_norm_work_pool_tail_bf16",
        "qsa_norm_work_pool_tail_fp8", "qsa_norm_work_pool_tail_i8",
        "idx_score_bf16", "dfly_sel_i32", "gate_mul_bf16", "had_quant_act_i8g",
        "dspark_walk_step_f32",
};
    for (const char* p : kChained)
        if (std::strcmp(k->name, p) == 0) return 2;
    /* The decode attention with the output gate and its quantiser in the merge, at Flash-Next's
     * four-rank geometry (six queries a KV head, 4-token pages, every cache), opt-in
     * (R4D_ATTN_GQ_CHAIN=1): the attention kernel's chained form (the plain rows' own) and the
     * gated merge's (r4d_attn_decode_h256_gqa6.hip, the full acquire). Off, both launches keep
     * their barrier bits: two dispatch gaps a full-attention layer, 24 a verify pass at four
     * ranks, plus the head's. At two ranks, the sparse form over the int8 cache: Flash-Next's
     * verify pass issues it in every attention layer from 1025 tokens of context on, and plain it
     * is the one launch of that pass that keeps its barrier (the other caches' rows stay out: the
     * bf16 one's launch can take the prefill form). */
    if (r4d_attn_gq_chain_on()) {
        static const char* const kGated[] = {
            "attn_decode_gq_h256_gqa6_bs4_bf16kv",  "attn_decode_gq_h256_gqa6_bs4_i8",
            "attn_decode_gq_h256_gqa6_bs4_i4r",     "attn_decode_gq_h256_gqa6_bs4_i6r",
            "attn_decode_ghq_h256_gqa6_bs4_bf16kv", "attn_decode_ghq_h256_gqa6_bs4_i8",
            "attn_decode_ghq_h256_gqa6_bs4_i4r",    "attn_decode_ghq_h256_gqa6_bs4_i6r",
            "attn_decode_ghq_h256_gqa12_i8",
        };
        for (const char* p : kGated)
            if (std::strcmp(k->name, p) == 0) return 2;
    }
    /* The host-mailbox twins (host_twins, --p2p off) of the two-rank fused writes: the same
     * launcher and kernels as the rows they are generated from, so the same chained forms. Only
     * these two: the other collectives' twins have not been run chained through the mailbox. */
    static const char* const kChainedHostTwins[] = {
        "ar_oneshot_3rank_exact_host", "ar_mhc_post_3rank_host", "ar_hc_write_host",
        "ar_gather_hc_write_host", "ar_wres_write_host",
        "ar_wres_write_read_had_quant_i8g_host", "ar_wres_write_read_had_quant_iq8r_host",
        "ar_gather_rmsnorm_had_quant_i8g_host", "ar_gather_rmsnorm_had_quant_iq8r_host"
    };
    for (const char* p : kChainedHostTwins)
        if (std::strcmp(k->name, p) == 0) return 2;
    /* DeepSeek V4.1's decode pass (deepseek41.cpp chains its steps). The rows only deepseek41 issues
     * always chain. The ones it shares with other plugins that chain always or under speculation
     * (the GGML-coded linears, lm_head and routed experts, the MoE scatter, the scored router, the
     * indexer's score and top-k) chain only at RADIANCE_DS41_CHAIN=1: those plugins' steps have not
     * been measured with them chained. mhc_contract and swiglu_clamped are libgeneric's, opted in
     * there (gen_rows.cpp).
     * shortcut: an environment gate, move a shared row into kChained once every plugin issuing it is measured. */
    static const bool ds41_shared = [] {
        const char* s = std::getenv("RADIANCE_DS41_CHAIN");
        return s && !std::strcmp(s, "1");
    }();
    static const char* const kChainedDs41Own[] = {
        /* the GGML-coded embedding, the elementwise rows of a layer and of the pass's ends */
        "embed_lookup_ggml_qk256", "embed_lookup_ggml_qk32", "token_map_i32", "stream_gate_add_bf16",
        "quant_roundtrip_fp8_bf16", "quant_roundtrip_fp4_bf16", "mhc_mix_bf16",
        "mhc_collapse_bf16", "softmax_pool_bf16", "entry_store_bf16", "embed_lookup_planes_bf16",
        "rmsnorm_rope_roundtrip_fp8_bf16", "rmsnorm_rope_roundtrip_fp4_bf16",
        "rope_rows_roundtrip_fp8_bf16", "rope_rows_roundtrip_fp4_bf16", "mhc_collapse_rmsnorm_bf16",
        "mhc_post_collapse_rmsnorm_bf16",
        /* the sparse attention and the indexer's candidates (ar_oneshot_3rank_exact is in kChained) */
        "ds41_attn_sparse_sink_d512_bf16", "ds41_index_candidates",
    };
    static const char* const kChainedDs41Shared[] = {
        /* the GGML-coded linears, lm_head and routed experts (the launcher keeps routed experts
         * plain above 4 tokens so high-concurrency steps do not lose CU space) */
        "gemm_nt_ggml_qk256_gemv", "gemm_nt_ggml_qk32_gemv", "logits_gemm_ggml_qk256_gemv",
        "logits_gemm_ggml_qk32_gemv", "moe_gemm_ggml_qk256_gemv", "moe_gemm_ggml_qk32_gemv",
        /* the MoE scatter (small form only; the general form stays plain), the scored router */
        "moe_scatter_i32", "moe_scatter_inv_i32", "router_scored_topk_f32", "router_scored_topk_vl_f32",
        /* the indexer's score and top-k */
        "ds41_index_score_d128_bf16", "ds41_index_topk",
    };
    for (const char* p : kChainedDs41Own)
        if (std::strcmp(k->name, p) == 0) return 2;
    if (ds41_shared)
        for (const char* p : kChainedDs41Shared)
            if (std::strcmp(k->name, p) == 0) return 2;
    return 0;
}

/* Which rows are collectives (rad_abi.h): every row whose init builds the all-reduce family's
 * exchange buffers, peer flags and handshake (standalone all-reduces and gathers, and norms and hc
 * writes with one folded in), plus each `_host` twin. Keyed on the init, since a cross-rank kernel
 * cannot run without the instance only these build. */
extern "C" int rad_kernel_collective(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k || !k->init) return 0;
    const bool coll = host_init_for(k->init) != nullptr || k->init == r4d_rad_ar_host_init ||
                      k->init == r4d_rad_ar_ln_host_init || k->init == r4d_rad_ar_hc_wide_host_init ||
                      k->init == r4d_rad_ar_mhc_wide_host_init ||
                      k->init == r4d_rad_ar_win_host_init ||
                      k->init == r4d_rad_ar_ln_win_host_init ||
                      k->init == r4d_rad_ar_hc_wide_win_host_init;
    if (!coll) return 0;
    /* The rows that end the engine's link hold themselves, through `link_gate`, as soon as the
     * peers' pushes have landed over P2P (RAD_LINK_ENDED); through the host mailbox they leave it
     * to the engine (`in->host` keeps `early` 0, so the launch returns RAD_OK and the barrier
     * release stands).
     *
     * Invariant: a launch joins this list only if its device kernel calls r4d_ar_link_landed on
     * every path after its last handshake. A row answering 2 whose kernel does not decrement
     * leaves the gate odd, and every yielding DMA list on that card waits forever. The one-shot
     * family releases after its single handshake, the two-shot family after its second (its
     * reduce is fused with the phase-2 push); the 3- and 8-rank entries pass no gate and answer
     * 1, but for the mHC collapse at three ranks, which is the four-rank launch. */
    static const RadLaunchFn kReleasing[] = {
        r4d_rad_ar_hc_write, r4d_rad_ar_gather_hc_write, r4d_rad_ar_wres_write,
        r4d_rad_ar_wres_write_4rank,
        r4d_rad_ar_wres_write_read_had_quant_i8g,
        r4d_rad_ar_rmsnorm_had_quant_i8g, r4d_rad_ar_gather_rmsnorm_had_quant_i8g,
        r4d_rad_ar_oneshot_4rank_exact, r4d_rad_ar_rmsnorm_had_quant_i8g_4rank, r4d_rad_ar_rmsnorm_post_had_quant_i8g_4rank, r4d_rad_ar_twoshot_4rank_exact,
        r4d_rad_ar_twoshot_4rank_ti8, r4d_rad_ar_gather_4rank,
        r4d_rad_ar_hc_write_4rank, r4d_rad_ar_gather_hc_write_4rank,
        r4d_rad_ar_rmsnorm_quant_i8_4rank, r4d_rad_ar_rmsnorm_ihc_junction_4rank,
        r4d_rad_ar_mhc_post_collapse_rmsnorm,
        r4d_rad_ar_mhc_post_4rank,
        r4d_rad_ar_hc_write_6rank, r4d_rad_ar_gather_hc_write_6rank,
    };
    for (RadLaunchFn f : kReleasing)
        if (k->launch == f) return 2;
    return 1;
}

/* ------------------------------------------------------------------------ tuned config access
 *
 * The chosen point arrives as ordinary parameters: the core picks a point in the space above (from
 * the tune cache, RADIANCE_TUNE, or each axis's default) and appends it to RadArgs::p, so a launch
 * reads `sk` as it reads `M`.
 *
 * The fallback comes from the tables above, so each default is defined once, and a caller that
 * supplies no tuned key (rad-kbench, a selftest) runs what an untuned install runs. */
static int64_t tune_i(const RadArgs* a, const RadTunable* tab, int n, const char* key) {
    long long v = 0;
    if (rad_args_geti(a, key, &v)) return (int64_t)v;
    for (int i = 0; i < n; ++i)
        if (!std::strcmp(tab[i].key, key)) return tab[i].deflt;
    return 0;
}
#define TUNE(a, tab, key) ((int)tune_i((a), (tab), NELEM(tab), (key)))

extern "C" void r4d_cfg_wpa8i8(const RadArgs* a, R4dWpaCfg* out) {
    out->arm = TUNE(a, tGemmWpa8i8, "arm");
}

extern "C" void r4d_cfg_gemm(const RadArgs* a, R4dGemmCfg* out) {
    out->wv  = TUNE(a, tGemmSkinny, "wv");
    out->sk  = TUNE(a, tGemmSkinny, "sk");
    out->mb  = TUNE(a, tGemmSkinny, "mb");
    out->npw = TUNE(a, tGemmSkinny, "npw");
    out->nt  = TUNE(a, tGemmSkinny, "nt");
}

/* Maps a compiled tile arm to its (BM, BN) (see tGemmTiled); the only copy of this map. A call
 * checks `N % BN`, so a wrong BN here would silently compute a wrong answer. */
static void tile_bmbn(int arm, int prefill, R4dTileCfg* out) {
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

extern "C" void r4d_cfg_tiled(const RadArgs* a, R4dTileCfg* out) {
    tile_bmbn(TUNE(a, tGemmTiled, "tile"), 0, out);
}
extern "C" void r4d_cfg_prefill(const RadArgs* a, R4dTileCfg* out) {
    tile_bmbn(TUNE(a, tGemmPrefill, "tile"), 1, out);
}
extern "C" void r4d_cfg_mxfp4_decode(const RadArgs* a, R4dMxDecCfg* out) {
    out->ks = TUNE(a, tGemmMxfp4Decode, "ks");
    out->bk = TUNE(a, tGemmMxfp4Decode, "bk");
    out->nt = TUNE(a, tGemmMxfp4Decode, "nt");
}
extern "C" void r4d_cfg_mxfp4_tiled(const RadArgs* a, R4dMxTileCfg* out) {
    out->tn = TUNE(a, tGemmMxfp4Tiled, "tn");
}
extern "C" void r4d_cfg_split(const RadArgs* a, R4dSplitCfg* out) {
    out->splits = TUNE(a, tAttnSplit, "splits");
}
/* Four-rank collectives take drain 1 (every thread's full system fence before the flag) at every
 * message size instead of the per-wave store wait, preventing stale scratch reads across PCIe on
 * 4-rank systems for both decode and prefill. Two ranks have their own handshake and never take it. */
extern "C" void r4d_cfg_ar(const RadArgs* a, R4dArCfg* out) {
    out->nblocks  = TUNE(a, tAr, "nblocks");
    out->nthreads = TUNE(a, tAr, "nthreads");
    out->drain    = TUNE(a, tAr, "drain");
    out->acq      = TUNE(a, tAr, "acq");
    out->pub      = 1;                 /* not an axis; see the note at tAr */
    if (r4d_geti_or(a, "world_size", a ? a->world_size : 0) == 4)
        out->drain = 1;
}
extern "C" int r4d_cfg_ar_tail(const RadArgs* a) {
    return TUNE(a, tArQ84, "tail");
}
extern "C" int r4d_cfg_prefetch_nb(const RadArgs* a) {
    return TUNE(a, tPrefetch, "nb");
}
extern "C" long r4d_cfg_ar_ts_min(const RadArgs* a) {
    return (long)tune_i(a, tAr, NELEM(tAr), "ts_min");
}
extern "C" void r4d_cfg_topk(const RadArgs* a, R4dTopkCfg* out) {
    out->rc  = 0;                      /* derived from pt1 at issue; see the note at tTopk */
    out->nch = TUNE(a, tTopk, "nch");
    out->pt1 = TUNE(a, tTopk, "pt1");
}
extern "C" void r4d_cfg_mv(const RadArgs* a, R4dMvCfg* out) {
    out->rb = TUNE(a, tMv, "rb");
}
extern "C" int r4d_cfg_bf16x12_form(const RadArgs* a) {
    return TUNE(a, tGemmBf16x12, "form");
}
