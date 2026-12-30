/* halo_rows.cpp -- the libhalo row table, and the op schemas that go with it.
 *
 * This is the single declaration of what libhalo can serve: a kernel missing from this table is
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
 *   2. Preference between matching rows is `priority`, not position: the HALO_PRIO_* constants,
 *      each naming the kernel-side ordering it preserves (halo_plugin.h).
 *
 *   3. Some bands come from the entry point itself (the tiled and prefill W4A8/W8A8 GEMMs, the
 *      asymmetric grids, `quant_act_i8_asum`, `gemm_w8a8_nt_m64`): read off its rejection tests
 *      and header rather than a kernel-side registry row.
 *
 * Every row is RAD_DOMAIN_DEVICE: libhalo is a gfx1201 kernel library with no host execution site.
 */

#include "halo_plugin.h"
#include "rad_op_schemas.h"
#include "rad_abi_layout.h"
#include "rad_row_macros.h"

#include <dirent.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

/* libhalo's HALO_AR_TWOSHOT_WIDE_MAX_ELEMS, restated because this file must not include halo.h.
 * halo_ar_entry.hip static_asserts the two against each other. */
#define HALO_AR_TWOSHOT_WIDE_MAX_ELEMS 268435456

/* The largest message, in elements (1 MiB of a 16-bit payload), a 4- or 8-rank exact all-reduce
 * keeps on the one-shot; above it the two-shot rows take it. The one-shot sends (ws-1)*N bytes per
 * rank in one hop, the two-shot 2*(ws-1)/ws*N in two, so the one-shot wins while the second hop's
 * latency outweighs the bytes saved. The value separates decode from prefill rather than marking a
 * measured crossover: on Qwen3.8-Flash-Next (5 KiB per row) the largest decode message is 640 KiB
 * (32 sequences verifying four tokens) and a 2048-token prefill chunk is 10 MiB. A multiple of 128
 * (see pAllReduce's `numel`). */
#define HALO_AR_WIDE_ONESHOT_MAX_ELEMS 524288
/* The same bound at eight ranks, where the one-shot's (ws-1)*N is seven times the message and
 * loses early: on eight R9700 the two-shot is faster from 16384 elements on (21.6 against 26.3
 * us), at a 48-row decode message of 4096 wide 3.4 times. A multiple of 64, the 8-rank
 * two-shot's DIV. */
#define HALO_AR_8RANK_ONESHOT_MAX_ELEMS 8192
#define HALO_XSTR(v) HALO_STR(v)
#define HALO_STR(v)  #v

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

/* attn_paged with gate_quant_fp8 folded into its merge: attn_paged's parameters plus the two of
 * gate_quant_fp8's that are not implied (its `n` is `head_dim`, its rows attn_paged's (token,
 * head) pairs), then attn_paged's operands, the gate, the codes and the scales. `out` holds the
 * gated bf16 product, as the in-place pair leaves it. */

/* Unlimited-OCR's SAM tower (halo_sam_attn_bf16.hip): windowed attention with a decomposed relative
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

/* libhalo's `norm_eps` and `norm_act` are `eps` and `act` here, as on the unfused
 * gdn_gated_rmsnorm whose arithmetic the fold reproduces. `act` is a name ("silu" or "sigmoid") so
 * graph dumps are readable; the shim maps it to the entry point's integer. */

/* The decode convolution folded into the recurrent update. gdn_recurrent_update is the only
 * reader of gdn_conv_update's q, k and v at decode, so this op takes the convolution's inputs and
 * the recurrent update's minus those three; the parameters are the union of both. `z` and `norm_w`
 * are required: the fold runs one workgroup per (sequence, value head), the shape the fused row
 * norm already forces. */

/* gdn_conv_recurrent_update with had_quant_act_i8g's codes of `o` (a rotated int8 out projection's
 * input): the same operands, the codes required. libr4d's and libhalo's (composed there); no reference serves it. */

/* The control vector's projection (halo_hc_bf16.hip, with the other gated-residual kernels): a bf16
 * stream, one unit f32 direction for every stream, an int32 switch per row. */
static const RadConstraint cHcProject[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("hc", 1), C_LE("hc", 8), C_IN("dtype", "bf16"),
};
/* The gated residual. `hc_enter` and `hc_write` share a parameter list; `hc_read` adds the two
 * switches its operand list depends on: `inject` 0 is the final mixer and `group` 0 a read whose
 * consumer wants bf16. Both default on, as every trunk connection uses both. */
/* `eps_outside` (ERNIE-5.5's 1 / (sqrt(mean) + eps)), libr4d's positionally: only 0, the default
 * rsqrt(mean + eps), is served here. */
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
 * overwrites a word of the input is the one that read it (halo_ar_entry.hip). `y` is an optional
 * second destination; absent means in place. */

/* No `exact` and no `hops`: a gather has no lossy wire and no second topology at two ranks.
 * `numel` is this rank's contribution (the output holds world_size times it) and, as for the
 * all-reduce, the bound init sizes the peer scratch from. */
/* Both required (the third field is `optional`): the output is world_size times the input, so
 * there is no in-place form. */

/* ------------------------------------------------------------------------------------- GEMM */
/* gemm_nt_f32's, libr4d's positionally: `w_dtype` bf16 is refused here; f32, the default, is
 * served. */

/* `add_rmsnorm` is `add` (x += a) followed by `rmsnorm` of the x it wrote (docs/OPS.md). */
/* `kv_len_trim`: a batch's per-sequence context lengths less `trim` (docs/OPS.md). */
/* `tail` is the rows past the slice (their positions); its extent is the trim, its values unread.
 * A launch's `trim` is the band's upper bound, not the issued count (RadArgs.p). */
/* `prefetch` reads a weight's leading `bytes` into the cache and writes nothing (docs/OPS.md). */
/* `pb1` and `pb2` are ParoQuant's, read by the mxfp4a8 rows and the 4- and 5-bit asymmetric rows
 * (w5a16, w4a16_asym, w4a8i8_asym, w5a8i8): weight rows [0, pb1), [pb1, pb2) and [pb2, N) each
 * meet their own copy of the activation, side by side in a row of `a` ([M, parts * K]). 0 leaves a
 * bound out. Absent on other grids, where a fused projection has one activation. */
/* docs/OPS.md's `gemm_nt_q` is `a`, `a_scale`, `b`w, `b_scale`w -> `y`. Two of libhalo's six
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
/* docs/OPS.md's `gemm_nt_q_bias`, ref's spelling: gemm_nt_q's first four operands, a per-column
 * bias, then `y`. No parts and no aux operands. */

/* docs/OPS.md's `dequant` is activation-shaped (`M`(range) `n` `group` `dtype`). libhalo's
 * dequant_w4_bf16 unpacks a weight from WMMA fragment order to row-major bf16, for the prefill
 * path where W4A8 gains nothing. It is its own op with N/K keys, so a ref implementation of
 * `dequant` is never mistaken for the fragment-order inverse.
 *
 * libref declares `dequant`, not `dequant_w4`, so this schema is libhalo's alone (docs/OPS.md,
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
 * of each output part and writes zeros after them. */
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
/* docs/OPS.md gives `x` -> `q`, `scale`. The optional third output selects libhalo's `_asum` form,
 * which also emits the [K/group][Mpad] group-major row sums the asymmetric weight grids subtract.
 * Whether the sums are wanted is a property of the call, so it is an operand of one op (spec
 * §2.1). */

/* `quant_act_fp8`, a new op whose schema this plugin fixes. Shaped on docs/OPS.md's
 * `quant_act_i8` (same params, same first three operands), so switching activation format changes
 * only the op name. No `asum`: fp8 grids are symmetric. libref implements it (ref_quant.cpp), which
 * gives the block-scaled fp8 family an oracle (spec §17). */
/* quant_act_fp8's, libr4d's positionally: `ue8m0` (power-of-two scales) is refused here; 0, the
 * default, is served. */

/* `givens_rotate` is ParoQuant's activation side for the 16-bit GEMMs. libref declared this
 * schema first (the loader refuses two that differ). The tables are the "givens" encoding's, as
 * weight operands; see libref/ref_quant.cpp for the contract and halo_givens_rotate.hip. */

/* `givens_dense_quant` is ParoQuant's activation quantiser, the rotation done by a dense per-group
 * matrix on the matrix cores (halo_givens_dense.hip). The matrices are the weight `tdense` (the
 * givens encoding's "t.dense" table, composed by rad-convert), the channel scale `rscale`. `out`
 * is the quantiser: "i8" (scale amax / 127) or "fp8" (E4M3, amax / 448), matching q's dtype. */

/* `gram_accum`, a new op whose schema this plugin fixes: GPTQ's calibration half, `h += x^T x`
 * over an E4M3 activation, accumulated across every launch of a corpus.
 *
 * `h` is inout: a caller zeroes it once and each launch adds its block. The operands are named `a`
 * and `a_scale` as in `gemm_nt_q`, whose activation this characterises. `a_scale` is optional:
 * dtype "bf16" reads a plain activation with no scale (a model served at bf16). */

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

/* ar_rmsnorm_post_quant_fp8: the same with a sandwich post-norm of the reduced sum before the add
 * (Gemma 3's junction, arch/gemma3), exact wire only. Its own op: an optional seventh operand on
 * ar_rmsnorm_quant_fp8 would break every plugin that issues that op's six. */

/* `rmsnorm_quant_i8` is the norm with halo_gemm_w4a8_nt_m64's activation producer on its pass:
 * int8 codes in the GEMM's fragment order and one f32 scale per row (quant_act_i8's grid, not
 * quant_act_i8g's per-group one nor the rotated rmsnorm_had_quant_i8's). Its first six operands are
 * rmsnorm_quant_fp8's. Two optional weights make it a sandwich-norm model's whole residual
 * junction: `w_post` normalises the branch output before the add, `scalar` multiplies the sum
 * after it (Gemma's per-layer scalar). Every stage rounds to bf16 where the replaced chain stores
 * bf16, so the op is byte-identical to it. */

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
/* The same fold over an OCP-MXFP4 gate_up weight, which gemm_nt_q reads with a per-row reference
 * exponent (`b_ref`). A schema of its own, since an op's operand count is fixed for the plugins
 * built against it. */

/* The gate in a separate operand, as in a gated attention: the gate is a column slice of the
 * [q|gate] projection and `x` the attention output, two buffers with different pitches. A row is a
 * (token, head) pair, so both sources are a fixed stride apart and the scale plane lands where the
 * out projection reads it. */

/* `sample_chain`, a new op, distinct from docs/OPS.md's eight-op sampler chain (`sample_penalties`,
 * `sample_temp`, `sample_topk`, `sample_topp`, `sample_minp`, `sample_mask`, `sample_pick`,
 * `sample_argmax`), which would be eight launches over a 248K-entry row per position. libhalo's is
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

/* `act` names the gate: "silu" for down_proj's input, "sigmoid" for a gated-attention o_proj's.
 * `mode` is libhalo's optional integer spelling of the same choice; `act` wins if both are given. */

/* Not in docs/OPS.md. Like `rmsnorm_had_quant_i8`, a fusion with no unfused equivalent: the GDN
 * gated RMS norm is per head while the rotation and the int8 scale are per token. */

/* Not in docs/OPS.md; spec §2.3's example of a fused op a plugin asks for first. Every
 * row-parallel linear's output is all-reduced and then normalised; fused, the all-reduce's bf16
 * output never exists. The unfused fallback is `all_reduce` then `rmsnorm_had_quant_i8`. */

/* ---------------------------------------------- the small model ops and the sampler chain -----
 *
 * Transcribed from libref/ref_registry.cpp field for field. The first plugin in hierarchy order to
 * declare an op fixes its schema, and a disagreeing later plugin is refused at load
 * (core/plugin/loader.cpp), since arguments are positional. libhalo loads first, so a change here
 * belongs in both files.
 *
 * The constraint rows for these ops state only what the kernels require (bf16 operands, and a
 * block size for kv_store); the shims still check every stride, pitch and extent per call. */
/* `w` optional: absent, the gain is one. */

/* Inkling 2's elementwise ops, as libr4d declares them (the schemas are shared). */
/* Block attention residuals (halo_attn_res.hip). states is absent at n_state 0. */
/* attn_paged_rel (Inkling 2): attn_paged's parameters and the two widths of its bias. */
/* attn_paged_rel's operands: r [q_len, n_head, d_rel] and the sinks [q_len, n_head] are per-row
 * activations, rel_proj [d_rel, extent] is a weight. */

/* `kv_dtype` is the latent cache's: absent or bf16, or fp8_e4m3 (kv_store_fp8 at descale 1). */
/* w_stride and w_offset (ERNIE-5.5's asymmetric K|V rows), libr4d's positionally: only their
 * defaults, 2 * head_dim and 0 (absorb) or head_dim (expand), are served here. */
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

/* PLE's hashed n-gram ids. `state` is a rolling window of committed ids (RAD_KV_CONV's shape,
 * ple_conv's contract), except that a cold window holds EOS, not zero, since zero is a real token
 * id. */
/* ngram_ids' hash for each sequence's newest token on a draft head's pass (halo_ngram_ids.hip). */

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
 * schema), are this library's own; libref deliberately has no row for them, so that where libhalo
 * is not loaded (CPU-only, a --kernels list without it) the architecture falls back to the chain
 * each replaces. docs/OPS.md lists all six (checked by the ops_doc test). */
/* LiLiCorr's correlator (halo_lili.hip; libref/ref_lili.cpp has the contracts). */

/* ------------------------------------------------------------------------------- runtime LoRA
 * libref's schemas field for field (libref/ref_registry.cpp says what they mean): the loader
 * refuses a library whose schema differs from the first declarer's. The pools are plain inputs
 * (program buffers the engine fills between steps), and `dtype` is the tensor dtype name of `a`
 * (shrink) or `y` (expand), which the rows below match on. */

/* ---- image generation (halo_gen.hip, halo_attn_gen.hip) -------------------------------------
 * ref's spellings (libref/ref_registry.cpp), field for field. */
/* `act` is the gate's activation, "tanh" (the default) or "none". */
/* The k-diffusion sampler's input and step: `pred` "eps" or "v", the lanes f32. */
/* `round` 0 keeps the lists and the arithmetic in f32 (default 1, bf16 lists and roundings). */

/* ---- audio generation (halo_audio.hip); the same specs as libref's (ref_registry.cpp). */

/* ---- video generation (halo_video.hip); the same specs as libref's (ref_registry.cpp). `geom` is
 * the request's latent geometry, i32 on the device. */
/* The tiled encoder (halo_video.hip): the plan, the cut and the blend. `geom` is the request's
 * (clip, H, W); plan and crop take it in pixels, join in latent units. */

/* ---- a video latent upscaler (halo_upscaler.hip); the same specs as libref's. `geom` is the
 * request's volume, i32 on the device; patch_fold takes patch_unfold's specs. */

/* ---- LTX-2 (halo_ltx.hip); the same specs as libref's. */
/* LTX-2's VAE, audio VAE and vocoder (halo_ltx.hip); `geom` is x's volume, i32 on the device. */

/* ---- video sparse attention (halo_vsa.hip); the same specs as libref's. `segs` cuts the packed
 * rows into dense segments and the video grid, `geom` is the request's latent geometry; `sel` is
 * vsa_select's output and attn_vsa's input. `v` of vsa_select is read only for `coarse`. */
/* attn_vsa adds attn_prefix_self's int8 Q.K form at the end of the shared list: `qk` "i8" with
 * `k_i8` [M, n_head head_dim] and `k_scale` [M, n_head], quant_act_i8g's codes and scales of k at
 * group head_dim; and the fp8 P.V form: `pv` "fp8" with `v` as quant_cols_fp8's E4M3 codes and
 * `v_scale` [n_head head_dim] their column scales. */

/* quant_cols_fp8: E4M3 codes with one scale per column over every row (an attention's V for its
 * fp8 P.V); the same spec as libref's. */

/* ================================================================================ constraints
 *
 * Each row restates its entry point's admissibility rules, line for line where the keys agree;
 * the key renames are marked.
 */

/* ---- attention ------------------------------------------------------------------------------
 * `causal` is a constraint: the paged prefill kernels are causal and the vision kernel dense, and
 * neither serves the other's masking. */
static const RadConstraint cAttnPrefillFp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
/* The e4m3 product legs: the exact row's geometry over the same cache, and only for a caller whose
 * `prefill_fp8` states that leg set. */
#define C_ATTN_PREFILL_FP8(kv)                                                              \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),       \
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", kv)
static const RadConstraint cAttnPrefillFp8Qk8[]   = { C_ATTN_PREFILL_FP8("fp8_e4m3"),
                                                      C_EQ("prefill_fp8", 1) };
static const RadConstraint cAttnPrefillFp8Pv8[]   = { C_ATTN_PREFILL_FP8("fp8_e4m3"),
                                                      C_EQ("prefill_fp8", 2) };
static const RadConstraint cAttnPrefillFp8QkPv8[] = { C_ATTN_PREFILL_FP8("fp8_e4m3"),
                                                      C_EQ("prefill_fp8", 3) };
static const RadConstraint cAttnPrefillFp8v4Qk8[]   = { C_ATTN_PREFILL_FP8("fp8_v4"),
                                                        C_EQ("prefill_fp8", 1) };
static const RadConstraint cAttnPrefillFp8v4Pv8[]   = { C_ATTN_PREFILL_FP8("fp8_v4"),
                                                        C_EQ("prefill_fp8", 2) };
static const RadConstraint cAttnPrefillFp8v4QkPv8[] = { C_ATTN_PREFILL_FP8("fp8_v4"),
                                                        C_EQ("prefill_fp8", 3) };
static const RadConstraint cAttnPrefillK6v4Qk8[]   = { C_ATTN_PREFILL_FP8("k6_v4"),
                                                       C_EQ("prefill_fp8", 1) };
static const RadConstraint cAttnPrefillK6v4Pv8[]   = { C_ATTN_PREFILL_FP8("k6_v4"),
                                                       C_EQ("prefill_fp8", 2) };
static const RadConstraint cAttnPrefillK6v4QkPv8[] = { C_ATTN_PREFILL_FP8("k6_v4"),
                                                       C_EQ("prefill_fp8", 3) };
#undef C_ATTN_PREFILL_FP8
static const RadConstraint cAttnPrefillI8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillBf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* q_len <= 10 is q_len*gqa <= 64 at the gqa 6 this kernel is compiled for. It is also the bucket
 * boundary splitting `attn_paged` into decode and prefill bands (spec §2.2). */
static const RadConstraint cAttnDecodeFp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
/* The fp8_v4 cache (E4M3 K, int4 V in groups of 32 with f16 scales) and the k6_v4 cache (int6 K,
 * int4 V); the row layouts are RAD_KVQ_*'s (abi/rad_builder.h). */
static const RadConstraint cAttnPrefillK6v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "k6_v4"),
};
static const RadConstraint cAttnDecodeK6v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "k6_v4"),
};
static const RadConstraint cAttnPrefillFp8v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_v4"),
};
static const RadConstraint cAttnDecodeFp8v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_v4"),
};
static const RadConstraint cAttnDecodeI8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeBf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* The DFlash2 drafter: head_dim 128, 4 queries per kv head, and a sliding window, which this
 * kernel supports and the h256 pair above does not. */
static const RadConstraint cAttnDecodeH128Fp8[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnDecodeH128I8[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128Bf16[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Gemma 4 dense sliding window: head_dim 256, 2 queries per kv head, windowed decode
 * (halo_attn_paged_h256_gqa2.hip). `window` is a launch argument (1024 in the model, 0 = full
 * attention). q_len <= 32 is q_len*gqa <= 64 at gqa 2, and the bucket boundary to prefill. */
static const RadConstraint cAttnDecodeH256Gqa2Fp8[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnDecodeH256Gqa2I8[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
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
 * head mapped onto two query groups (HaloArgs::kv_rep), so q_len * 4 <= 64 bounds it where gqa 8's
 * own decode (q_len <= 8, no window) stops at 8. The 31B's DFlash drafter: 64 heads over 8 kv heads,
 * sliding layers over 2048 and a full non-causal one, at a block of 16. Under attn_paged_qrow, which
 * no host library declares, so a drafter asking for it learns whether a card serves it. */
static const RadConstraint cAttnQrowH128G8Fp8[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnQrowH128G8I8[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnQrowH128G8Bf16[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Gemma 4 dense sliding-window prefill (halo_attn_paged_h256_gqa2.hip): the decode leg's geometry
 * without a q_len bound, serving q_len > 32. The kernel's WIN bit masks the window and skips tiles
 * below it. Without this row the prefill band would have no device kernel, which is fatal (spec
 * §17: libref is an opt-in fallback). */
static const RadConstraint cAttnPrefillH256Gqa2Fp8[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnPrefillH256Gqa2I8[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH256Gqa2Bf16[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Gemma 3 sliding window: head_dim 128, 2 queries per kv head (halo_attn_paged_h128_gqa2w.hip).
 * window >= 1 only: window 0 at this geometry is the tuned full-attention pair above. Decode is
 * q_len <= 32 (q_len*gqa <= 64), prefill takes the rest. */
static const RadConstraint cAttnDecodeH128Gqa2wFp8[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnDecodeH128Gqa2wI8[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128Gqa2wBf16[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnPrefillH128Gqa2wFp8[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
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
 * (halo_attn_paged_h128_gqa8w.hip; RadixArk/Qwen4-35B-A3B-Dflash2, 16 over 2, window 2048). Decode
 * is q_len <= 8 (q_len*gqa <= 64, the drafter's block), prefill takes the rest. */
static const RadConstraint cAttnDecodeH128Gqa8wI8[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128Gqa8wBf16[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnPrefillH128Gqa8wI8[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128Gqa8wBf16[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Eight queries per KV head, at both head widths (halo_attn_paged_gqa8.hip). q_len <= 8 is
 * `q_len * gqa <= 64` at gqa 8: a decode workgroup holds 64 rows, each query position claims gqa
 * of them. As on the gqa6 leg, it is also the decode/prefill bucket boundary (spec §2.2). */
static const RadConstraint cAttnPrefillH256G8Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnPrefillH256G8I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH256G8Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* The decode pair at gqa 8, head_dim 256. */
static const RadConstraint cAttnDecodeH256G8Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnDecodeH256G8I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256G8Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Four queries per KV head, head_dim 256 (halo_attn_paged_h256_gqa4.hip): Qwen3.5-0.8B, 8 query
 * heads over 2. `q_len <= 16` is the same `q_len * gqa <= 64` bound, so every legal speculation
 * depth is a decode launch at this ratio. */
static const RadConstraint cAttnPrefillH256G4Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnPrefillH256G4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH256G4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G4Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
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
static const RadConstraint cAttnPrefillH64G4Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 64), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnPrefillH64G4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 64), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH64G4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 64), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* The windowed kernels (halo_attn_paged_window.hip): head_dim 128, 256 and 512, 1/2/4/8 queries per
 * KV head, any window, causal or not. Gemma 4's sliding layers are h256/gqa2 with a 1024-token
 * window, its full layers h512 at gqa 8 (TP1/TP2), 4 (TP4) or 2 (TP8); h128/gqa1 is Unlimited-OCR's
 * MHA decoder; h128/gqa4 is LFM3 (full layers, and sliding ones with a 256-token window), whose
 * decode band (q_len <= 16) stays on the h128/gqa4 decode leg, which ranks above these rows. One
 * kernel serves every q_len (splitting the key range when there are too few tiles
 * to fill the card), so `q_len` cuts no band. `causal` and `window` are runtime fields; block_size
 * is derived: 16.
 *
 * h256 at gqa 4 and 8 take a window only (C_GE 1), leaving the window-0 band to the gqa4 / gqa8
 * legs above. At h256/gqa2 these rows overlap the sliding leg's bands and rank below it
 * (HALO_PRIO_ATTN_WINDOW), as they do below the h128/gqa4 decode leg; every other geometry here
 * is theirs alone. */
#define HALO_WIN_C(NAME, HD, G, KV, WMIN)                                                           \
    static const RadConstraint NAME[] = {                                                          \
        C_EQ("head_dim", HD), C_EQ("gqa", G), C_EQ("block_size", 16), C_GE("causal", 0),           \
        C_GE("window", WMIN), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", KV),                       \
    };
HALO_WIN_C(cWinH128G1Bf16, 128, 1, "bf16", 0) HALO_WIN_C(cWinH128G1Fp8, 128, 1, "fp8_e4m3", 0)
HALO_WIN_C(cWinH128G4Bf16, 128, 4, "bf16", 0) HALO_WIN_C(cWinH128G4Fp8, 128, 4, "fp8_e4m3", 0)
HALO_WIN_C(cWinH256G1Bf16, 256, 1, "bf16", 0) HALO_WIN_C(cWinH256G1Fp8, 256, 1, "fp8_e4m3", 0)
HALO_WIN_C(cWinH256G2Bf16, 256, 2, "bf16", 0) HALO_WIN_C(cWinH256G2Fp8, 256, 2, "fp8_e4m3", 0)
HALO_WIN_C(cWinH256G4Bf16, 256, 4, "bf16", 1) HALO_WIN_C(cWinH256G4Fp8, 256, 4, "fp8_e4m3", 1)
HALO_WIN_C(cWinH256G8Bf16, 256, 8, "bf16", 1) HALO_WIN_C(cWinH256G8Fp8, 256, 8, "fp8_e4m3", 1)
HALO_WIN_C(cWinH512G1Bf16, 512, 1, "bf16", 0) HALO_WIN_C(cWinH512G1Fp8, 512, 1, "fp8_e4m3", 0)
HALO_WIN_C(cWinH512G2Bf16, 512, 2, "bf16", 0) HALO_WIN_C(cWinH512G2Fp8, 512, 2, "fp8_e4m3", 0)
HALO_WIN_C(cWinH512G4Bf16, 512, 4, "bf16", 0) HALO_WIN_C(cWinH512G4Fp8, 512, 4, "fp8_e4m3", 0)
HALO_WIN_C(cWinH512G8Bf16, 512, 8, "bf16", 0) HALO_WIN_C(cWinH512G8Fp8, 512, 8, "fp8_e4m3", 0)
/* The int8 cache at every geometry (libr4d's R4D_WIN_C rows), and the geometries libr4d adds:
 * h128 at gqa 8 and 16 (LiLiCorr's sink drafter, Muse Glimmer's sliding layers), h512 at gqa 16
 * (the Gemma 4 12B's full layers at one rank). */
HALO_WIN_C(cWinH64G8Bf16, 64, 8, "bf16", 0) HALO_WIN_C(cWinH64G8I8, 64, 8, "i8", 0)
HALO_WIN_C(cWinH128G1I8, 128, 1, "i8", 0) HALO_WIN_C(cWinH128G4I8, 128, 4, "i8", 0)
HALO_WIN_C(cWinH128G8Bf16, 128, 8, "bf16", 0) HALO_WIN_C(cWinH128G8I8, 128, 8, "i8", 0)
HALO_WIN_C(cWinH128G16Bf16, 128, 16, "bf16", 0) HALO_WIN_C(cWinH128G16I8, 128, 16, "i8", 0)
HALO_WIN_C(cWinH256G1I8, 256, 1, "i8", 0) HALO_WIN_C(cWinH256G2I8, 256, 2, "i8", 0)
HALO_WIN_C(cWinH256G4I8, 256, 4, "i8", 1) HALO_WIN_C(cWinH256G8I8, 256, 8, "i8", 1)
HALO_WIN_C(cWinH512G1I8, 512, 1, "i8", 0) HALO_WIN_C(cWinH512G2I8, 512, 2, "i8", 0)
HALO_WIN_C(cWinH512G4I8, 512, 4, "i8", 0) HALO_WIN_C(cWinH512G8I8, 512, 8, "i8", 0)
/* DSpark uses the same geometry constraints, but requires a positive window. */
HALO_WIN_C(cAnchorH128G1Bf16, 128, 1, "bf16", 1) HALO_WIN_C(cAnchorH128G1I8, 128, 1, "i8", 1)
HALO_WIN_C(cAnchorH256G1Bf16, 256, 1, "bf16", 1) HALO_WIN_C(cAnchorH256G1I8, 256, 1, "i8", 1)
HALO_WIN_C(cAnchorH256G2Bf16, 256, 2, "bf16", 1) HALO_WIN_C(cAnchorH256G2I8, 256, 2, "i8", 1)
HALO_WIN_C(cAnchorH256G4Bf16, 256, 4, "bf16", 1) HALO_WIN_C(cAnchorH256G4I8, 256, 4, "i8", 1)
HALO_WIN_C(cAnchorH256G8Bf16, 256, 8, "bf16", 1) HALO_WIN_C(cAnchorH256G8I8, 256, 8, "i8", 1)
HALO_WIN_C(cAnchorH512G1Bf16, 512, 1, "bf16", 1) HALO_WIN_C(cAnchorH512G1I8, 512, 1, "i8", 1)
HALO_WIN_C(cAnchorH512G2Bf16, 512, 2, "bf16", 1) HALO_WIN_C(cAnchorH512G2I8, 512, 2, "i8", 1)
HALO_WIN_C(cAnchorH512G4Bf16, 512, 4, "bf16", 1) HALO_WIN_C(cAnchorH512G4I8, 512, 4, "i8", 1)
HALO_WIN_C(cAnchorH512G8Bf16, 512, 8, "bf16", 1) HALO_WIN_C(cAnchorH512G8I8, 512, 8, "i8", 1)
HALO_WIN_C(cWinH512G16Bf16, 512, 16, "bf16", 0) HALO_WIN_C(cWinH512G16I8, 512, 16, "i8", 0)
#undef HALO_WIN_C
/* The open-ended window (attn_paged_ahead): non-causal, a window of at least one. */
#define HALO_WIN_AHEAD_C(NAME, HD, G, KV)                                                          \
    static const RadConstraint NAME[] = {                                                          \
        C_EQ("head_dim", HD), C_EQ("gqa", G), C_EQ("block_size", 16), C_EQ("causal", 0),           \
        C_GE("window", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", KV),                          \
    };
HALO_WIN_AHEAD_C(cWinAheadH256G1Bf16, 256, 1, "bf16") HALO_WIN_AHEAD_C(cWinAheadH256G1I8, 256, 1, "i8")
HALO_WIN_AHEAD_C(cWinAheadH256G2Bf16, 256, 2, "bf16") HALO_WIN_AHEAD_C(cWinAheadH256G2I8, 256, 2, "i8")
HALO_WIN_AHEAD_C(cWinAheadH256G4Bf16, 256, 4, "bf16") HALO_WIN_AHEAD_C(cWinAheadH256G4I8, 256, 4, "i8")
HALO_WIN_AHEAD_C(cWinAheadH256G8Bf16, 256, 8, "bf16") HALO_WIN_AHEAD_C(cWinAheadH256G8I8, 256, 8, "i8")
#undef HALO_WIN_AHEAD_C
/* Twelve queries per KV head, head_dim 256 (halo_attn_paged_h256_gqa12.hip): Qwen3.8-Flash-Next's
 * QSA layers, 24 query heads over 2. `q_len <= 5` is the same `q_len * gqa <= 64` bound, tighter
 * than the legal speculation depths: a depth-7 verify (q_len 8) takes the prefill kernel, which
 * serves any q_len causally. */
static const RadConstraint cAttnPrefillH256G12Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnPrefillH256G12I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH256G12Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G12Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnDecodeGqH256G12Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeH256G12I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256G12Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeGqH256G12I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGqH256G12Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
/* Six queries per KV head, head_dim 256, paged block 4 (halo_attn_paged_h256_gqa6_bs4.hip): the
 * gqa12 leg's QSA layers at four ranks. The model's two KV heads are each replicated across a rank
 * pair, so a rank declares 6 queries over its 1 kv head. `q_len <= 10` is `q_len * gqa <= 64` at
 * 6, so a draft block of six or seven positions is a decode launch here. The page stays 4: it is
 * the indexer's block size.
 *
 * The `attn_paged_gate_quant` rows are registered here too (see attn_decode_gq_h256_gqa6_fp8kv):
 * the `_gq` entry points are instantiated at every ratio, and the block declares the fused op
 * beside its unfused pair, so an unregistered geometry would be reported as a band hole. */
static const RadConstraint cAttnPrefillH256G6Bs4Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnPrefillH256G6Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH256G6Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G6Bs4Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnDecodeH256G6Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256G6Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* The gate and quantiser as the merge's epilogue at the four-rank ratio: the gqa12 pair's
 * constraints with ratio and verify width moved together (`q_len <= 10`, not `<= 5`). */
static const RadConstraint cAttnDecodeGqH256G6Bs4Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGqH256G6Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGqH256G6Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
/* Eight queries per KV head, head_dim 256, paged block 4 (halo_attn_paged_h256_gqa8_bs4.hip):
 * Qwen4-35B-A3B's QSA layers at one or two ranks (16 query heads over 2). `q_len <= 8` is
 * `q_len * gqa <= 64` at 8. The bf16 and int8 caches; the gated rows beside their unfused pair, as
 * at gqa 6 above. */
static const RadConstraint cAttnPrefillH256G8Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnPrefillH256G8Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256G8Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G8Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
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
/* The fp8_v4 and k6_v4 caches on the QSA layers' two ratios (halo_attn_paged_gqa8.hip's
 * HALO_ATTN_V4): the fp8 rows' constraints at those kv_dtype values. */
static const RadConstraint cAttnPrefillH256G12Fp8v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_v4"),
};
static const RadConstraint cAttnDecodeH256G12Fp8v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_v4"),
};
static const RadConstraint cAttnDecodeGqH256G12Fp8v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_v4"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G12K6v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "k6_v4"),
};
static const RadConstraint cAttnDecodeH256G12K6v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "k6_v4"),
};
static const RadConstraint cAttnDecodeGqH256G12K6v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "k6_v4"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G6Bs4Fp8v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_v4"),
};
static const RadConstraint cAttnDecodeH256G6Bs4Fp8v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_v4"),
};
static const RadConstraint cAttnDecodeGqH256G6Bs4Fp8v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_v4"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G6Bs4K6v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "k6_v4"),
};
static const RadConstraint cAttnDecodeH256G6Bs4K6v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "k6_v4"),
};
static const RadConstraint cAttnDecodeGqH256G6Bs4K6v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "k6_v4"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH128G8Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnDecodeGqH256G8I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH128G8I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128G8Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Non-causal is served, the window is not.
 *
 * `causal` is a runtime field of HaloArgs: at cz == 0 the shared decode kernel bounds the key by
 * ctx - 1 instead of the row's own position, which is a block-diffusion drafter's block attending
 * to the whole context and itself (halo_attn_decode_h256_gqa6.hip, klimit). DSpark issues a
 * non-causal gqa8 decode (16 heads over 2 kv at head_dim 128, over 7 noise rows).
 *
 * `window` stays C_EQ 0 because it is a template parameter: this dispatch instantiates WIN = 0,
 * so a windowed geometry would silently attend to everything. */
static const RadConstraint cAttnDecodeH128G8Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnDecodeH128G8I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128G8Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};

/* head_dim 128 at ratio ONE: plain MHA (the Unlimited-OCR decoder, 10 query heads over 10), from
 * halo_attn_paged_h128_gqa1.hip. The decode leg caps at 64 query rows, which at this ratio is a
 * plain q_len <= 64; the prefill leg has no query-row cap. */
static const RadConstraint cAttnPrefillH128G1Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 1), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnPrefillH128G1I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 1), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128G1Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 1), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH128G1Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 1), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 64), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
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
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128G16Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 16), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnPrefillH128G2Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnPrefillH128G2I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128G2Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH128G2Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnDecodeH128G2I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128G2Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Key rename: libhalo writes C_IN("q_dtype","bf16") and C_IN("kv_dtype","bf16"); docs/OPS.md's
 * `attn_dense` has one `dtype`. The predicate is unchanged.
 *
 * No constraint on `window`: it is optional and vision towers omit it, and a constraint on an
 * absent key does not hold. The kernel refuses a non-zero window at launch (halo_rad_attn_vit). */
static const RadConstraint cAttnDenseH80[] = {
    C_EQ("head_dim", 80), C_EQ("gqa", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH96[] = {
    C_EQ("head_dim", 96), C_EQ("gqa", 1), C_IN("dtype", "bf16"),
};
/* head_dim 160 without GQA: Cohere Transcribe 2's conformer, eight heads of 160 over a 1280-wide
 * encoder. Its attention is bidirectional over cu_seqlens segments, which is the same shape as the
 * vision towers' at 80 and 96 and so runs the same instantiation. */
static const RadConstraint cAttnDenseH160[] = {
    C_EQ("head_dim", 160), C_EQ("gqa", 1), C_IN("dtype", "bf16"),
};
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
/* Dense attention at the (head_dim, gqa) pairs halo_attn_dense_bf16.hip compiles: an encoder's,
 * bidirectional with any window, or a text encoder's causal prompt. gqa 1 at 256 and 512 is
 * attn_dense_small_h256's and the wide kernel's. */
/* Causal or not at head_dim 64: a vision tower's heads, and a codec's sliding causal layers. */
/* KEY RENAME. libhalo writes C_IN("q_dtype","bf16") and C_IN("kv_dtype","bf16"); docs/OPS.md's
 * `attn_dense` has one `dtype` because nothing about a dense bf16 tower is mixed-precision. The
 * predicate -- "bf16, and nothing else" -- is unchanged. */
static const RadConstraint cAttnDenseH64[] = {
    C_EQ("head_dim", 64), C_EQ("gqa", 1), C_IN("dtype", "bf16"),
};
/* head_dim 256 without GQA, sequences past the small kernel's. */
static const RadConstraint cAttnDenseH256G1[] = {
    C_EQ("head_dim", 256), C_EQ("gqa", 1), C_GE("max_seqlen", 33), C_IN("dtype", "bf16"),
};
/* Unlimited-OCR's SAM tower (halo_sam_attn_bf16.hip): one block per (segment, tile, head), a thread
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
/* halo_gdp.hip: head_k is compiled in, head_v is whole 32-row slices (a wave's lanes, or the
 * chunk kernel's two 16-row value tiles). The chunk kernel holds a block's query rows in 32 LDS
 * rows, which 64 steps fill only at householder >= 2; `chunk` is not constrained because the
 * kernel always blocks at 64 steps, which equals any other block to summation order. */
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
static const RadConstraint cGdnRecurrentUpdate[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128),
};
/* q_len <= 8 is the register window: the fold preloads a sequence's tokens into registers and
 * indexes them at compile time, as the standalone update does. The entry point checks the conv
 * cache's depth against the same bound. */
static const RadConstraint cGdnConvRecurrentUpdate[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("conv_width", 4), C_GE("q_len", 1),
    C_LE("q_len", 8),
};

/* ---- all-gather -------------------------------------------------------------------------------
 * Issued only by the vocab-parallel sampler's candidate merge. No `exact` key: a gather moves its
 * payload and cannot be lossy. dtype gives the element size (the pairs are half u32), and both
 * spellings of each type are listed because the arch blocks declare `bf16`/`fp32` and
 * core/sample/sampler.cpp `f32` (halo_ar_dtype_code accepts either). */
static const RadConstraint cArGather2[] = {
    C_EQ("world_size", 2), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_P2P,
};
/* The same gather at a width whose handshake is the wide family's tree, not one peer flag; the
 * dtype set is cArGather2's. */
static const RadConstraint cArGather4[] = {
    C_EQ("world_size", 4), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_P2P,
};
static const RadConstraint cArGather8[] = {
    C_EQ("world_size", 8), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_P2P,
};

/* ---- all-reduce ------------------------------------------------------------------------------
 * `exact` separates the exact sum from the lossy wire; a request that does not declare it gets no
 * kernel. Message size separates one-shot from two-shot at widths that have both: the two-shot rows
 * start above HALO_AR_WIDE_ONESHOT_MAX_ELEMS, so the band at or under it resolves only the one-shot,
 * and above it both match and HALO_PRIO_AR_TWOSHOT > HALO_PRIO_AR_ONESHOT picks the two-shot. The GE
 * is one past the bound so the lower band ends on it, a multiple of every DIV here (see
 * pAllReduce's `numel`). The selector makes the choice, so the band report names it. The ti8 wire
 * needs no such key: exact=0 separates it, and it serves its own small messages exactly. */
static const RadConstraint cArExact[] = {
    C_EQ("world_size", 2), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 fp32"),
    C_P2P,
};
static const RadConstraint cArGather3[] = {
    C_EQ("world_size", 3), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_P2P,
};
static const RadConstraint cArExact3[] = {
    C_EQ("world_size", 3), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 fp32"),
    C_P2P,
};
static const RadConstraint cArExact4[] = {
    C_EQ("world_size", 4), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 fp32"),
    C_P2P,
};
static const RadConstraint cArExact8[] = {
    C_EQ("world_size", 8), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 fp32"),
    C_P2P,
};
/* No DIV: the three-rank two-shot shards unevenly (halo_rad_ar_twoshot_3rank_exact), so the only
 * shape it needs is the 16-byte push ar_setup already checks. */
static const RadConstraint cArTsExact3[] = {
    C_EQ("world_size", 3), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 fp32"),
    C_GE("numel", HALO_AR_WIDE_ONESHOT_MAX_ELEMS + 1), C_LE("numel", HALO_AR_TWOSHOT_WIDE_MAX_ELEMS),
    C_P2P,
};
static const RadConstraint cArTsExact4[] = {
    C_EQ("world_size", 4), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 fp32"),
    C_DIV("numel", 64), C_GE("numel", HALO_AR_WIDE_ONESHOT_MAX_ELEMS + 1),
    C_LE("numel", HALO_AR_TWOSHOT_WIDE_MAX_ELEMS),
    C_P2P,
};
/* The same at `overlap` 1 (tArTs4Lane), so a pipelined prefill on the exact wire does not get the
 * wide launch above, which holds the card beside the other piece's work. */
static const RadConstraint cArTsExact4Lane[] = {
    C_EQ("world_size", 4), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 fp32"),
    C_DIV("numel", 64), C_GE("numel", HALO_AR_WIDE_ONESHOT_MAX_ELEMS + 1),
    C_LE("numel", HALO_AR_TWOSHOT_WIDE_MAX_ELEMS),
    C_EQ("overlap", 1), C_P2P,
};
static const RadConstraint cArTsExact8[] = {
    C_EQ("world_size", 8), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 fp32"),
    C_DIV("numel", 64), C_GE("numel", HALO_AR_8RANK_ONESHOT_MAX_ELEMS + 1),
    C_LE("numel", HALO_AR_TWOSHOT_WIDE_MAX_ELEMS),
    C_P2P,
};
static const RadConstraint cArWht6[] = {
    C_EQ("world_size", 2), C_EQ("exact", 0), C_IN("dtype", "bf16 fp16"), C_DIV("numel", 64),
    C_P2P,
};
/* The same two at `overlap` 1: the rows below whose launch defaults leave the CUs to compute. */
static const RadConstraint cArExactLane[] = {
    C_EQ("world_size", 2), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 fp32"), C_EQ("overlap", 1),
    C_P2P,
};
static const RadConstraint cArWht6Lane[] = {
    C_EQ("world_size", 2), C_EQ("exact", 0), C_IN("dtype", "bf16 fp16"), C_DIV("numel", 64),
    C_EQ("overlap", 1), C_P2P,
};
/* DIV 32, not 96: the three-rank split is uneven in whole groups (halo_rad_ar_twoshot_3rank_ti8). */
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
static const RadConstraint cLiliFactor[] = { C_IN("dtype", "bf16") };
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
/* The tiled rows (halo_lora_bf16.hip). Shrink is two rows because a constraint on an absent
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
 * both sized at halo_moe.hip's kMaxExpert (see cRouterTopK). A wider model needs a different kernel.
 *
 * The GEMM's N%64 is the block's N tile and K%128 the fp8 scale block; `group` must equal that
 * block, so the selector, not the launch, declines any other quantisation. */
static const RadConstraint cScaleRows[] = {
    C_GE("M", 1), C_GE("n", 1), C_IN("dtype", "bf16"),
};
/* The gated residual. `n <= 7552` and `hc <= 4` bound hc*n at 30208, inside the 30576 bf16
 * elements kernel A can hold the normed row in after its 4384 bytes of static planes in 64 KiB
 * (kHcLdsMaxHN); no device fallback exists for a wider stream (libref is host domain). 7552 is the
 * widest multiple of 128 under that bound at hc = 4. `n` divisible by 128 is both the workgroup's
 * channel tile and the fp8 scale group, so a workgroup owns whole groups. */
static const RadConstraint cHcRead[] = {
    C_GE("M", 1), C_DIV("n", 128), C_LE("n", 7552), C_GE("hc", 2), C_LE("hc", 4),
    C_GE("lowrank", 1), C_LE("group", 128), C_LE("inject", 1), C_IN("dtype", "bf16"),
    C_IN("mix", "bf16"),
};
/* The mixing matrices as E4M3 rows (halo_hc_fp8.h). `n` a multiple of 512 keeps hc*n a whole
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
static const RadConstraint cFp8F32Scale[] = {
    C_GE("M", 1),    C_GE("N", 128),     C_DIV("N", 128),          C_GE("K", 128),
    C_DIV("K", 128), C_EQ("group", 128), C_IN("dtype", "fp8a8f32")
};
static const RadConstraint cGemmNtF32[] = { C_GE("M", 1),         C_LE("M", 65535),
                                            C_GE("N", 1),         C_LE("N", 512),
                                            C_GE("K", 1),         C_LE("K", 16384),
                                            C_IN("dtype", "bf16") };
static const RadConstraint cDsaScore[] = {
    C_GE("M", 1),      C_LE("M", 65535), C_EQ("n", 128),           C_EQ("heads", 32),
    C_GE("blocks", 1), C_GE("seqs", 1),  C_IN("dtype", "fp8_e4m3")
};
static const RadConstraint cDsaQuantPow2[] = { C_GE("M", 1), C_GE("n", 1), C_LE("n", 4096),
                                               C_IN("dtype", "bf16") };
static const RadConstraint cKvStoreFp8ds[] = { C_GE("M", 1), C_GE("head_dim", 128),
                                               C_LE("head_dim", 4096), C_DIV("head_dim", 128),
                                               C_GE("block_size", 1) };
static const RadConstraint cDsaIndexStore[] = { C_GE("M", 1), C_EQ("n", 128), C_GE("block_size", 1) };
static const RadConstraint cDsaTokenScore[] = { C_GE("M", 1), C_LE("M", 65535), C_EQ("n", 128),
                                                C_GE("heads", 1), C_LE("heads", 64),
                                                C_GE("window", 0), C_GE("block_size", 1),
                                                C_GE("seqs", 1), C_IN("dtype", "fp8_e4m3") };
static const RadConstraint cDsaTokenScoreH4[] = { C_GE("M", 1), C_LE("M", 65535), C_EQ("n", 128),
                                                  C_EQ("heads", 4), C_GE("window", 0),
                                                  C_GE("block_size", 1), C_GE("seqs", 1),
                                                  C_IN("dtype", "fp8_e4m3") };
static const RadConstraint cDsaTokenSelect[] = { C_GE("M", 1), C_LE("M", 65535), C_GE("topk", 1),
                                                 C_GE("window", 0), C_GE("block_size", 1),
                                                 C_GE("seqs", 1) };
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
static const RadConstraint cMlaAttn[] = {
    C_GE("M", 1),      C_LE("M", 65535),  C_EQ("latent_dim", 512), C_GE("heads", 1),
    C_LE("heads", 64), C_GE("blocks", 1), C_EQ("block_size", 4),   C_IN("dtype", "bf16")
};
static const RadConstraint cMlaAttnPaged[] = {
    C_GE("M", 1),       C_LE("M", 65535),     C_EQ("latent_dim", 512), C_EQ("rope_dim", 64),
    C_GE("heads", 1),   C_LE("heads", 64),    C_GE("block_size", 1),   C_LE("block_size", 256),
    C_IN("dtype", "bf16")
};
static const RadConstraint cMlaProject[] = { C_GE("M", 1),
                                             C_LE("M", 65535),
                                             C_GE("heads", 1),
                                             C_LE("heads", 64),
                                             C_IN("head_dim", "128 256"),
                                             C_EQ("latent_dim", 512),
                                             C_IN("mode", "absorb expand"),
                                             C_IN("dtype", "bf16") };
/* The matrix row outranks the wave row (mla_attn_bf16) at every M, the pairing walking the union
 * of both rows' pages: measured cold on gfx1201 (halo_selftest --perfmla), a 2048-row chunk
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
 * (halo_selftest --perfmla 512 513 64 20 topk:16:16000), a rank's run of 512 rows takes 3.9 ms
 * against 12.3 ms on the matrix row, and the 4096 rows x 8 heads it replaces 14.0 ms on the paired
 * matrix row. Under 32 rows its launcher runs the matrix row's kernel (halo_mla.hip); a bound on M
 * here would cut every mla_attn band at 32, the eight-head ones too. */
static const RadConstraint cMlaRows[] = { C_GE("M", 1),         C_LE("M", 65535),
                                          C_EQ("latent_dim", 512), C_EQ("heads", 64),
                                          C_GE("blocks", 1),       C_EQ("block_size", 4),
                                          C_IN("dtype", "bf16") };
/* `n` is bounded by LDS: nh (hc*n) and ne (n) are both bf16 and live through the second phase;
 * 28672 elements is that budget at hc 4. */
static const RadConstraint cMlaRowsFp8[] = { C_GE("M", 1),         C_LE("M", 65535),
                                             C_EQ("latent_dim", 512), C_EQ("heads", 64),
                                             C_GE("blocks", 1),       C_EQ("block_size", 4),
                                             C_IN("dtype", "bf16"),   C_IN("kv_dtype", "fp8_e4m3") };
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
static const RadConstraint cMlaAttnFp8[] = {
    C_GE("M", 1),      C_LE("M", 65535),  C_EQ("latent_dim", 512), C_GE("heads", 1),
    C_LE("heads", 64), C_GE("blocks", 1), C_EQ("block_size", 4),   C_IN("dtype", "bf16"),
    C_IN("kv_dtype", "fp8_e4m3")
};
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
/* 512 is halo_moe.hip's kMaxExpert, a hard limit: the router keeps a lane's share of the row's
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
static const RadConstraint cMoeGemmQ[] = {
    C_GE("M", 1), C_DIV("N", 64), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_EQ("group", 128), C_IN("dtype", "fp8a8"),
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
 * instead of -8..7, and the launcher passes the table (halo_args.h). The layout hook checks the
 * container's table against the kernel's.
 *
 * `w4nl64a8h` is w4nla8h with one E4M3 scale per 64 of K under the fixed kW4G64Scale (the same
 * bytes as a bf16 scale per 128); `w4nl32a8h` one per 32, twice the bytes. `group` stays 128 (the
 * staged K block and the rotation), and the kernel sums each scale group separately.
 *
 * `w5nl64a8h` is w4nl64a8h at five bits: codes index libquant's 32-level w5nl table, whose high bit
 * is the sign; the kernel expands the low four as a w4nl magnitude and sets the sign from a bit
 * plane stored after each row's nibbles. */
static const RadConstraint cMoeGemmW4[] = {
    C_GE("M", 1), C_DIV("N", 64), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_EQ("group", 128),
    C_IN("dtype", "w4a8 w4a8h w4nla8h w4nl64a8h w4nl32a8h w5nl64a8h"),
};
/* The op over experts stored as IQR weights (halo_iqr.h's computed trellis under one f32 scale a
 * row), against the rotated int8 activation: `i8a8h` as the int8 experts', the layout hook telling
 * the encodings apart. A class's rows are whole 16-row tiles a part. */
static const RadConstraint cMoeGemmIqr[] = {
    C_GE("M", 1), C_DIV("N", 16), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_EQ("group", 128), C_IN("dtype", "i8a8h"), C_IN("a_group", "128 256"),
};
/* The int8 experts (moe_gemm_i8a8): libr4d's band, the activation's scale per 128 or per 256 of
 * K (an IQ8R-quantised activation). */
static const RadConstraint cMoeGemmI8[] = {
    C_GE("M", 1), C_DIV("N", 64), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_EQ("group", 128), C_IN("dtype", "i8a8 i8a8h"),
    C_IN("a_group", "128 256"),
};
/* moe_gemm_w4a8's planes against an int8 activation (libr4d's cMoeGemmW4I8), at the activation's
 * scale per 128 or 256 of K (the staged pass reads block b's at b, or b / 2). */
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

/* R <= 32 is stage 2's PT (HALO_TOPK_PT2): a lane holds the whole answer, so no distribution of the
 * candidates over lanes can lose one. The merge and the rerank share the limit. */
static const RadConstraint cRowTopK[] = {
    C_DIV("N", 8), C_GE("M", 1), C_GE("R", 1), C_LE("R", 32), C_IN("dtype", "bf16"),
};
static const RadConstraint cRowTopKMerge[] = {
    C_GE("M", 1), C_GE("R", 1), C_LE("R", 32), C_GE("world_size", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cLogitRerank[] = {
    C_GE("M", 1), C_GE("R", 1), C_LE("R", 32), C_GE("n_vocab", 1), C_GE("n_embd", 1),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cGemmNt[] = {
    C_LE("M", 16), C_DIV("K", 256), C_IN("dtype", "bf16"),
};
/* No 64-row cap: grid.y covers any row count, so the band is the grid's reach. A cap would force a
 * caller with a taller projection (the gated delta net's a|b) to slice it. */
static const RadConstraint cGemmNt64[] = {
    C_LE("M", 65536), C_DIV("K", 16), C_IN("dtype", "bf16"),
};
/* M > 64 is the prefill band, where the skinny row's per-wave fragment loads re-read the
 * activation once per N tile. N >= 128 because a 64- or 128-wide tile over a narrower N computes
 * mostly clamped rows; those shapes (the GDN a|b at 48, the shared-expert gate at 1) stay skinny. */
static const RadConstraint cGemmNtTiled[] = {
    C_GE("M", 65), C_LE("M", 65536), C_GE("N", 128), C_DIV("K", 64), C_IN("dtype", "bf16"),
};
static const RadConstraint cGemmNtW4[] = {
    C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", HALO_W4_GROUP), C_IN("dtype", "w4a16"),
};
/* w5a16 serves any M: the dispatcher takes rows past 64 as chunks of 64. */
static const RadConstraint cGemmNtW5[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", HALO_W4_GROUP), C_IN("dtype", "w5a16"),
};
static const RadConstraint cGemmNtW4Asym[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", HALO_W4_GROUP), C_IN("dtype", "w4a16_asym"),
};
static const RadConstraint cGemmNtW4A8I8[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", HALO_W4_GROUP), C_IN("dtype", "w4a8i8_asym"),
};
static const RadConstraint cGemmNtW5A8I8[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", HALO_W4_GROUP), C_IN("dtype", "w5a8i8"),
};
static const RadConstraint cGemmNtW2A8[] = {
    C_DIV("K", 128), C_DIV("N", 16), C_EQ("group", HALO_W2_GROUP), C_IN("dtype", "w2a8"),
};
static const RadConstraint cGemmNtW8[] = {
    C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", HALO_W8_GROUP), C_IN("dtype", "w8a16"),
};
static const RadConstraint cGemmNtW4A8[] = {
    C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", HALO_W4_GROUP), C_IN("dtype", "w4a8 w4a8_asym"),
};
static const RadConstraint cGemmNtMxfp4A8[] = {
    C_LE("M", 64), C_DIV("K", 32), C_DIV("N", 16), C_IN("dtype", "mxfp4a8"),
};
/* ---- block-scaled fp8 -------------------------------------------------------------------------
 *
 * The `group` predicate has no kernel-side counterpart (the kernel's quantised GEMMs take the
 * group from a build flag), but docs/OPS.md's `gemm_nt_q` schema carries one and this family's
 * block belongs to the checkpoint. Any other group gets no kernel rather than a silent 128. */
static const RadConstraint cGemmNtFp8A16[] = {
    C_LE("M", 8), C_DIV("K", HALO_FP8_BLOCK), C_EQ("group", HALO_FP8_BLOCK),
    C_IN("dtype", "fp8a16"),
};
/* K DIV 128, not 256: the entry serves a K that is a multiple of 128 by staging a 128-byte tile
 * instead of a 256-byte one (narrow_fk). The resolver offers shapes by declared constraints, so the
 * row must claim the band it can serve. */
static const RadConstraint cGemmNtFp8A8M16[] = {
    C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 16), C_EQ("group", HALO_FP8_BLOCK),
    C_IN("dtype", "fp8a8"),
};
static const RadConstraint cGemmNtFp8A8Tiled[] = {
    C_DIV("K", HALO_FP8_BLOCK), C_DIV("N", HALO_FP8_BLOCK), C_EQ("group", HALO_FP8_BLOCK),
    C_IN("dtype", "fp8a8"),
};
/* gemm_nt_q_bias on the narrow tile: the unbiased narrow row's band. The weight is the same
 * fragment-order plane, so the same layout hooks serve it. */
/* The int8 twins: the same bands at dtype i8a8. `i8a8h` is the same launch over a weight rotated
 * by a 128-wide Hadamard, the 1/128 in its scale, as `w4a8h` is beside `w4a8`; only its layout
 * tag and its activation (had_quant_act_i8g) differ. */
/* The IQR weights (halo_gemm_iqr.hip): libr4d's bands over a weight kept at its codes' width, K a
 * multiple of 256 in both rows so they serve one band. */
static const RadConstraint cGemmNtIqrM64[] = {
    C_LE("M", 64), C_DIV("K", 256), C_DIV("N", 16), C_EQ("group", 128),
    C_IN("dtype", "i8a8 i8a8h"),
};
/* The gated fold over an IQR gate_up weight, to the 16-token band libr4d's row serves (the plugin
 * declares it no wider): the gated width a whole number of 128-column groups, silu only. */
static const RadConstraint cGemmNtQGatedIqr[] = {
    C_LE("M", 16), C_DIV("K", 256), C_DIV("N", 256), C_EQ("group", 128),
    C_IN("dtype", "i8a8h"), C_IN("act", "silu"),
};
static const RadConstraint cGemmNtIqrTiled[] = {
    C_DIV("K", 256), C_DIV("N", 128), C_EQ("group", 128),
    C_IN("dtype", "i8a8 i8a8h"),
};
static const RadConstraint cGemmNtI8A8M16[] = {
    C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 16), C_EQ("group", HALO_FP8_BLOCK),
    C_IN("dtype", "i8a8 i8a8h"),
};
static const RadConstraint cGemmNtQQuantFp8I8[] = {
    C_LE("M", 64), C_DIV("K", HALO_FP8_BLOCK), C_DIV("N", 32), C_EQ("group", HALO_FP8_BLOCK),
    C_EQ("out_group", 32), C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmNtQRelu2HadI8g[] = {
    C_LE("M", 64), C_DIV("K", HALO_FP8_BLOCK), C_DIV("N", HALO_FP8_BLOCK), C_EQ("group", HALO_FP8_BLOCK),
    C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmNtI8A8Tiled[] = {
    C_DIV("K", HALO_FP8_BLOCK), C_DIV("N", HALO_FP8_BLOCK), C_EQ("group", HALO_FP8_BLOCK),
    C_IN("dtype", "i8a8 i8a8h"),
};
/* IQ8R: the int8 twins at one scale per 256 of K on both sides (HALO_I8_GROUP_WIDE), rotated
 * codes only; libr4d's bands. */
static const RadConstraint cGemmNtIq8rM16[] = {
    C_LE("M", 64), C_DIV("K", 256), C_DIV("N", 16), C_EQ("group", HALO_I8_GROUP_WIDE),
    C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmNtIq8rTiled[] = {
    C_DIV("K", 256), C_DIV("N", HALO_FP8_BLOCK), C_EQ("group", HALO_I8_GROUP_WIDE),
    C_IN("dtype", "i8a8h"),
};
/* The rb8 and rb32 tiles': a weight scale per whole 8- or 32-row blocks (`w_rb` a multiple). */
static const RadConstraint cGemmNtI8A8Rb8Tiled[] = {
    C_DIV("K", HALO_FP8_BLOCK), C_DIV("N", HALO_FP8_BLOCK), C_EQ("group", HALO_FP8_BLOCK),
    C_IN("dtype", "i8a8 i8a8h"), C_GE("w_rb", 8), C_DIV("w_rb", 8),
};
static const RadConstraint cGemmNtI8A8Rb32Tiled[] = {
    C_DIV("K", HALO_FP8_BLOCK), C_DIV("N", HALO_FP8_BLOCK), C_EQ("group", HALO_FP8_BLOCK),
    C_IN("dtype", "i8a8 i8a8h"), C_GE("w_rb", 32), C_DIV("w_rb", 32),
};
/* libhalo's `K DIV 4`, renamed to docs/OPS.md's `n` as in every quantiser row here. */
static const RadConstraint cQuantActFp8[] = {
    C_DIV("n", 4), C_EQ("group", HALO_FP8_BLOCK), C_IN("dtype", "bf16"),
};
static const RadConstraint cQuantActFp8G32[] = {
    C_DIV("n", 32), C_EQ("group", 32), C_IN("dtype", "bf16"),
};
static const RadConstraint cRelu2Clamped[] = {
    C_GE("M", 1), C_GE("n", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cWres[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("streams", 1), C_LE("streams", 8), C_IN("dtype", "bf16"),
};
static const RadConstraint cWresHadQuantI8g[] = {
    C_GE("M", 1), C_DIV("n", HALO_FP8_BLOCK), C_GE("streams", 1), C_LE("streams", 8),
    C_EQ("group", HALO_FP8_BLOCK), C_IN("dtype", "bf16"),
};
static const RadConstraint cGdpGateNormHadQuantI8g[] = {
    C_GE("M", 1), C_DIV("n", HALO_FP8_BLOCK), C_EQ("head_dim", 64),
    C_EQ("group", HALO_FP8_BLOCK), C_IN("dtype", "bf16"),
};
/* The rotated form needs n divisible by the group, not just by 4: a rotation block cannot
 * straddle the end of a row (a zero-padded ragged tail would mix real values and padding in one
 * butterfly, matching no rotated weight block). */
static const RadConstraint cHadQuantActFp8[] = {
    C_DIV("n", HALO_FP8_BLOCK), C_EQ("group", HALO_FP8_BLOCK), C_IN("dtype", "bf16"),
};
/* IQ8R's activation: one scale per 256 columns, each 128-wide half rotated on its own. */
static const RadConstraint cHadQuantActIq8r[] = {
    C_DIV("n", HALO_I8_GROUP_WIDE), C_EQ("group", HALO_I8_GROUP_WIDE), C_IN("dtype", "bf16"),
};
/* ParoQuant's dense rotation: the same whole-group rule, and `out` one of the two quantisers its
 * epilogue has. */
static const RadConstraint cGivensDense[] = {
    C_DIV("n", HALO_FP8_BLOCK), C_EQ("group", HALO_FP8_BLOCK), C_IN("dtype", "bf16"), C_IN("out", "i8 fp8"),
};

/* No bound on `seqs`: the declared value is a deployment maximum (rad-convert declares 256), and a
 * row refusing it would not resolve at convert, leaving the op's weights out of the container. The
 * real count comes from `cu_seqlens` at issue and the launcher checks it. */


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

/* The head dim is bounded by the LDS row the block reduction needs, and the rotary width by the
 * neox pairing (`rot/2` apart, so even and inside the head). The bounds are the kernel's. */

/* The dtype is the input's, already quantised: `fp8a8`, not `bf16` as elsewhere in this family.
 * `n` a multiple of 4 is the staging slot (one dword of four codes); the 64-wide C tile masks a
 * ragged tile. */
static const RadConstraint cGramAccum[] = {
    C_DIV("n", 4), C_EQ("group", HALO_FP8_BLOCK), C_IN("dtype", "fp8a8"),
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
    C_DIV("n", 8), C_EQ("group", HALO_FP8_BLOCK), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2),
    C_P2P,
};
/* The rotated int8 twins: `n DIV 128`, since a rotation block cannot straddle the end of a row
 * (which also gives the all-reduce's 16B words). */
static const RadConstraint cArRmsNormHadQuantI8g[] = {
    C_DIV("n", HALO_FP8_BLOCK), C_EQ("group", HALO_FP8_BLOCK), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2),
    C_P2P,
};
/* IQ8R's group: one scale per 256 columns, the row whole 256s. */
static const RadConstraint cArRmsNormHadQuantIq8r[] = {
    C_DIV("n", HALO_I8_GROUP_WIDE), C_EQ("group", HALO_I8_GROUP_WIDE), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2),
    C_P2P,
};
/* hc_write's own bounds plus the all-reduce's: `n DIV 8` because `y` is pushed as 16B words, and
 * world_size 2 because the handshake is one peer flag per block. */
static const RadConstraint cArHcWrite[] = {
    C_GE("M", 1), C_DIV("n", 8), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2),
    C_P2P,
};
/* The same at four ranks, with the wide family's handshake (halo_ar_wide.h). Exact wire only: the
 * four-rank lossy wire is the ti8 two-shot, which has no fused form, so `wire` 6 misses selection
 * and the caller keeps the unfused pair. Callers must state `wire` 0, since a constraint on an
 * absent key does not hold; init and the entry refuse other wires. */
static const RadConstraint cArHcWrite4[] = {
    C_GE("M", 1), C_DIV("n", 8), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
    C_EQ("world_size", 4), C_EQ("wire", 0),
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
static const RadConstraint cSwigluClampedQuant[] = {
    C_GE("M", 1), C_LE("M", 65535), C_DIV("n", 4), C_EQ("group", HALO_FP8_BLOCK),
    C_IN("dtype", "bf16"),
};
/* n divisible by the group, as in cHadQuantActFp8. */
/* The narrow GEMM's row plus the fold's own constraints. `N DIV 256` is `nout DIV 128` on the
 * weight's extent: a block emits exactly one 128-column scale group. `act IN silu` because only
 * that arm is compiled (a sigmoid gate reaches `gate_quant_fp8`).
 *
 * `N GE 2048` is the split-K rule: the fold has no partial plane, so its entry point refuses any
 * shape the narrow split rule would split, which is K >= 512 with N/16 under 128 waves, i.e. every
 * N under 2048 (the K = 256 exception is a residual width no model has). Claiming that band would
 * fail at issue instead of being reported at declare. */
static const RadConstraint cGemmNtQGatedFp8[] = {
    C_LE("M", 64), C_DIV("K", 256), C_DIV("N", 256), C_GE("N", 2048),
    C_EQ("group", HALO_FP8_BLOCK), C_IN("dtype", "fp8a8"), C_IN("act", "silu"),
};
/* halo_gemm_mxfp4a8_gated_gemv: the gemv row's WMMA form (K a multiple of 128, M <= 8) with a block
 * per 16-column tile pair of the gated output. N/2 is a multiple of 128, so each 128-column
 * group's eight blocks meet at its last arriver, which quantises the group. */
static const RadConstraint cGemmNtQGatedMx[] = {
    C_LE("M", 8), C_DIV("K", 128), C_DIV("N", 256), C_EQ("group", 32), C_IN("dtype", "mxfp4a8"),
    C_IN("act", "silu gelu_tanh"),
};
/* The rotated form: whole 128-column groups (a rotation block cannot straddle a row's end). */
/* IQ8R's group: the rotated int8 producers at one scale per 256 columns, the row whole 256s. */
/* libhalo's cSampleChain. The kernel has no geometry constraint (the radix passes run over a
 * float's 256 byte buckets), but a row with no predicate would match a query that named nothing. */
static const RadConstraint cSampleChain[] = {
    C_GE("n_vocab", 1),
};

static const RadConstraint cAddRmsNorm[] = {
    C_GE("n", 1), C_IN("dtype", "bf16"),
};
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
static const RadConstraint cQkvNormRopeKv[] = {
    C_GE("head_dim", 256), C_LE("head_dim", 512), C_DIV("head_dim", 256), C_IN("dtype", "bf16"),
    C_GE("block_size", 1), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cQkvNormRopeKvI8[] = {
    C_GE("head_dim", 128), C_LE("head_dim", 512), C_DIV("head_dim", 128), C_IN("dtype", "bf16"),
    C_GE("block_size", 1), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cQkvNormRopeKvH128Bf16[] = {
    C_EQ("head_dim", 128), C_IN("dtype", "bf16"),
    C_GE("block_size", 1), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cQkvNormRopeKvBf16[] = {
    C_GE("head_dim", 256), C_LE("head_dim", 512), C_DIV("head_dim", 256), C_IN("dtype", "bf16"),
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
/* world_size 2: the handshake is one peer flag per block. `n <= 16256` is the widest row whose
 * fp32 staging fits LDS beside the reduction planes at the widest workgroup
 * (halo_ar_ln_blocks_min), rounded down to a multiple of 128. The compressed wire also stages every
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
static const RadConstraint cQkNormRopeGateKv[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 32),
    C_GE("block_size", 1), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cQkNormRopeGateKvStreamedI8[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 32),
    C_GE("block_size", 1), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cQkNormRopeGateKvStreamedBf16[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 32),
    C_GE("block_size", 1), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cQkNormRopeGateKvFp8v4[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 32),
    C_GE("block_size", 1), C_IN("kv_dtype", "fp8_v4"),
};
static const RadConstraint cQkNormRopeGateKvK6v4[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 32),
    C_GE("block_size", 1), C_IN("kv_dtype", "k6_v4"),
};
static const RadConstraint cRopeTable[] = {
    C_GE("M", 1), C_GE("rot", 2), C_DIV("rot", 2), C_IN("dtype", "f32 bf16"),
};

/* ---- the int4 / int8 / rotated-quant family, retained ------------------------------------------
 *
 * No architecture in this tree resolves a dense w4a8, w8a8, w4a16 or `*_had_quant_i8` row, and
 * `rad-quantize`'s w4_g128 output has no engine consumer. The rows stay because carrying a kernel
 * family is cheaper than rewriting it; `rad-kbench --bench` covers them and halo_selftest checks
 * the fusion claims.
 */

/* ---- rows whose band is read off the entry point ---------------------------------------------
 * These constraints come from the entry point's own rejection tests and header rather than a
 * kernel-side row, a weaker source, so each is marked.
 */

/* halo_gemm_w8a8_nt_m64: the 4-bit kernel's fragment order at twice the radix, one f16 scale per
 * (row, group of 128) in an f16-only plane. Rejection tests mirror the w4a8 kernel's (N % 16,
 * K % (SK*group)). Its MAX_M of 32768 is not structural; as a skinny kernel with a tiled sibling
 * above 64, it takes the w4a8 row's band. */
static const RadConstraint cGemmNtW8A8[] = {
    C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", HALO_W8_GROUP), C_IN("dtype", "w8a8"),
};
/* halo_gemm_w4a8_tiled / _asym_tiled. Entry point: N % 256, K % group, M >= 1. */
static const RadConstraint cGemmW4A8Tiled[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 256),
    C_EQ("group", HALO_W4_GROUP), C_IN("dtype", "w4a8 w4a8_asym"),
};
/* halo_gemm_mxfp4a8_decode. Entry point: M <= 128, N % 16, K % 64, and N up to its counter block's
 * 36864. Above the skinny row by priority, so it takes the decode band; the skinny row keeps the
 * wider N up to M = 64 (from M = 9: the gemv row below takes M <= 8 at any N, and gemv_wide
 * M <= 64 where K % 128 == 0), the tiled row everything else. */
static const RadConstraint cGemmMxfp4A8Decode[] = {
    C_LE("M", 128), C_LE("N", 36864), C_DIV("K", 64), C_DIV("N", 16), C_IN("dtype", "mxfp4a8"),
};
/* halo_gemm_mxfp4a8_gemv. Entry point: M <= 8, N % 16, K % 64, no N bound (no counters). Above the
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
/* halo_gemm_mxfp4a8_tiled. Entry point: N % 16 (the fragment-order weight), K % 64 (its narrowest
 * K slab), M >= 1. The decode and skinny rows outrank it in their bands by priority, so the band
 * starts at 1 rather than at a hand-picked crossover. */
static const RadConstraint cGemmMxfp4A8Tiled[] = {
    C_GE("M", 1), C_DIV("K", 64), C_DIV("N", 16), C_IN("dtype", "mxfp4a8"),
};
/* halo_gemm_w8a8_tiled: the same kernel at radix 8. Its asym arm is not declared in halo.h, so
 * `w8a8_asym` is absent from the dtype set. */
static const RadConstraint cGemmW8A8Tiled[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 256),
    C_EQ("group", HALO_W8_GROUP), C_IN("dtype", "w8a8"),
};
/* halo_gemm_w4a8_prefill. Entry point: N % BN and K % group, BN being the variant's block width
 * (256 except for the two 1024-thread arms). N % 256 is the default's condition; the shim refuses
 * a variant whose BN does not divide N (the per-call half of spec §2.1). */
static const RadConstraint cGemmW4A8Prefill[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 256),
    C_EQ("group", HALO_W4_GROUP), C_IN("dtype", "w4a8"),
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
 * shape's own ladder and MB covers every row tile in one block. The laws live in halo_gemm_args.h
 * because they read M and the N tile count, known only at issue. A tuned value replaces the law.
 * A point such as "wv1_sk8_mb3_npw4" is wv=1 sk=8 mb=3 npw=4 nt=0; the space has nine hundred. */
static const int64_t kGemmWv[]  = { 1, 2, 4 };
static const int64_t kGemmSk[]  = { 0, 1, 2, 4, 5, 8, 10, 16, 20, 32 };
static const int64_t kGemmMb[]  = { 0, 1, 2, 3, 4 };
static const int64_t kGemmNpw[] = { 1, 2, 4 };
static const int64_t kGemmNt[]  = { 0, 1 };

/* The tile (BM, BN) is one axis because each value is one compiled arm. 0 is the shape's own
 * choice; see halo_rad_gemm_bf16_tiled. */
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

/* Geometry-only legality, so the tuner skips ~40% of the space without launching. wv*sk*32 is the
 * block's thread count, at most 1024 in hardware; the tighter per-MB/NPW bound depends on the row
 * and lives in halo_gemm_args.h's block_bound(). K must divide into SK slices of the kernel's unit:
 * 16 for bf16, 128 where a quantised weight carries a scale per 128 K. cfg_for() refuses the same
 * combinations at issue. */
static int halo_tune_valid_gemm(const RadParam* p, int n_p, const RadParam* c, int n_c) {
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

/* --------------------------------------------------------------- the tiled GEMM's tile ladder
 *
 * One axis, not a cross product: the tiled kernel switches over compiled template instantiations,
 * and only some (BM, BN) pairs have an arm. The values are arm ids, which halo_cfg_tiled() maps to
 * (BM, BN). Only arms that compute a correct result are listed. */
static const int64_t kTileArms[] = { 0, 6, 10, 12, 57, 59, 114, 124, 125, 126, 128, 129, 138, 139, 146 };
static const RadTunable tGemmTiled[] = {
  { "tile", kTileArms, NELEM(kTileArms), 0,
    "compiled tile arm; 0 is BM 128 x BN 256, libhalo's own default" },
};

/* The prefill kernel's arms, likewise. */
static const int64_t kPrefillArms[] = { 0, 2, 3, 5, 6, 8, 9, 10, 13, 14, 27, 28, 29, 30 };
static const RadTunable tGemmPrefill[] = {
  { "tile", kPrefillArms, NELEM(kPrefillArms), 0,
    "compiled tile arm; 0 is BM 128 x BN 256, libhalo's own default" },
};

/* The MXFP4 tiled GEMM's one axis: compiled arms of one template. 0 is the M crossover (TN=4 from
 * M >= 2048), which needs M. */
static const int64_t kMxTn[] = { 0, 2, 4 };
static const RadTunable tGemmMxfp4Tiled[] = {
  { "tn", kMxTn, NELEM(kMxTn), 0,
    "the block tile: 2 = 64x64, 4 = 128x128 (same bytes either way). 0 = 128x128 once that grid reaches 32 blocks" },
};

/* The MXFP4 decode GEMM's axes. 0 on each is the kernel's own rule (halo_gemm_mxfp4a8_decode.hip);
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
 * 0 is libhalo's split law (table in halo_attn_paged_h256_gqa6.hip), which reads num_seqs and
 * max_ctx at issue. The fixed counts are for a tuner with a concrete batch. RadScratchFn receives
 * the same choice, so the arena is sized for what this picks. */
static const int64_t kSplits[] = { 0, 8, 16, 32, 64 };
static const RadTunable tAttnSplit[] = {
  { "splits", kSplits, NELEM(kSplits), 0, "split-KV segments per sequence. 0 = libhalo's split law" },
};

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
 * NCH is a request (libhalo rounds the chunk width up to a multiple of eight columns), so the
 * scratch hook asks halo_rowtopk_bf16_chunks(). PT1 is the stage-1 partial depth in waves; the
 * entry point compiles 2, 4, 8 and 16. `rc`, the candidates a chunk keeps, is bounded by pt1*32
 * and derived. */
static const int64_t kTopkNch[] = { 0, 1024, 2048, 4096 };
static const int64_t kTopkPt1[] = { 2, 4, 8, 16 };
static const RadTunable tTopk[] = {
  { "nch", kTopkNch, NELEM(kTopkNch), 0, "requested chunk width in columns. 0 = derive from R and N at issue" },
  { "pt1", kTopkPt1, NELEM(kTopkPt1), 8, "stage-1 partial depth in waves" },
};

/* ------------------------------------------------------------------------------- fp8 matvec
 * Rows per wave. 0 is libhalo's own rule. 8 is offered though the rule never returns it: `rows_dot`
 * is templated and 8 divides 128, and the rule's ceiling of 4 was not derived from the served
 * models' shapes. */
static const int64_t kMvRb[] = { 0, 1, 2, 4, 8 };
static const RadTunable tMv[] = {
  { "rb", kMvRb, NELEM(kMvRb), 0, "rows of the weight one wave owns. 0 = libhalo's own rule" },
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
/* bf16 rows over the byte copy, which moves four bytes a thread: an even width. */
static const RadConstraint cEncoderAttn[] = { C_IN("dtype", "f32"), C_EQ("head_dim", 64),
    C_EQ("gqa", 1), C_EQ("causal", 1), C_GE("M", 1), C_LE("M", 512) };
static const RadConstraint cBf16Row2[]  = { C_IN("dtype", "bf16"), C_DIV("n", 2) };
static const RadConstraint cPlaneCopy[] = { C_IN("dtype", "bf16") };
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
static const RadConstraint cKvStore[]   = { C_GE("block_size", 1), C_IN("kv_dtype", "bf16") };
static const RadConstraint cKvStoreFp8[] = { C_GE("block_size", 1), C_IN("kv_dtype", "fp8_e4m3") };
/* The streamed store converts as the fp8 row does and requires the same divisible head. */
static const RadConstraint cKvStoreStreamedFp8[] = { C_GE("block_size", 1),
                                                     C_IN("kv_dtype", "fp8_e4m3"),
                                                     C_DIV("head_dim", 4) };
/* The same store into a bf16 cache: the mirror and the ring are the value itself, as kv_store_bf16
 * writes it. Head_dim needs only the four-column grouping. */
static const RadConstraint cKvStoreStreamedI8[] = { C_GE("block_size", 1), C_DIV("head_dim", 4),
                                                    C_LE("head_dim", 1024),
                                                    C_IN("kv_dtype", "i8") };
static const RadConstraint cKvStoreFp8v4[] = { C_GE("block_size", 1), C_DIV("head_dim", 32),
                                               C_IN("kv_dtype", "fp8_v4") };
static const RadConstraint cKvStoreK6v4[] = { C_GE("block_size", 1), C_DIV("head_dim", 32),
                                              C_IN("kv_dtype", "k6_v4") };
static const RadConstraint cRopeRow[]   = { C_GE("head_dim", 1),
                                            C_IN("mode", "neox mrope gptj imrope axial") };
/* The vision tower's rows. The GEMM stages 16-byte chunks, so K is a multiple of 8; the norm and
 * the position embedding take any width. */
static const RadConstraint cGridEmbed[] = { C_GE("n", 1), C_GE("side", 1), C_IN("dtype", "bf16") };
/* window_order has no dtype of its own: its operands are i32 by schema, `M` the only band. */
static const RadConstraint cGemmBias[]  = { C_GE("M", 1), C_DIV("K", 8), C_IN("dtype", "bf16") };
/* The f32 GEMM reads its rows a float at a time: any K. */
static const RadConstraint cSampleCand[] = { C_GE("n_cand", 1), C_LE("n_cand", 4096) };
static const RadConstraint cSampleLogprobs[] = { C_GE("n_vocab", 1), C_GE("k", 1), C_LE("k", 64) };
/* The activation width the column loop vectorises over; M is unbounded -- the kernel chunks rows. */
static const RadConstraint cLogitsGemm[] = { C_DIV("n_embd", 8), C_IN("dtype", "bf16") };
static const RadConstraint cLogitsGemmCols[] = { C_IN("n_embd", "2816 4096"), C_IN("dtype", "bf16") };
/* The fp8 head: n_embd on the 128 scale block, and no cap on M. The row relayouts the weight, so
 * it must cover the whole range; above a cap the bf16 projection would read the E4M3 codes as bf16.
 * The kernel chunks above 32, and core/build/rad_builder.cpp refuses a capped arrangement.
 *
 * A row's constraints must match what its layout can serve. halo_rad_layout_fp8_logits stores a
 * vocabulary row as `n_embd` codes plus its scales, read sixteen codes at a time through a uint4.
 * Unpadded, K = 128j gives a row of 130j bytes, 16-aligned only when K % 1024 == 0, so at n_embd
 * 2560 the row would win selection and then fail at layout with no fallback. halo_fp8_lm.h pads the
 * stored row to 16 bytes instead (under 0.3% at K = 2560), so every multiple of 128 is served. */
static const RadConstraint cLogitsGemmFp8[] = { C_DIV("n_embd", 128), C_IN("dtype", "bf16") };
static const RadConstraint cLogitsVocab[] = { C_DIV("n_embd", 256), C_IN("dtype", "bf16") };

#define HALO_REL_C(NAME, G, KV)                                                                    \
    static const RadConstraint NAME[] = {                                                          \
        C_EQ("head_dim", 128), C_EQ("gqa", G), C_EQ("block_size", 16), C_GE("causal", 0),          \
        C_GE("window", 0), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", KV),                          \
    };
HALO_REL_C(cRelG1Bf16, 1, "bf16") HALO_REL_C(cRelG1I8, 1, "i8")
HALO_REL_C(cRelG2Bf16, 2, "bf16") HALO_REL_C(cRelG2I8, 2, "i8")
HALO_REL_C(cRelG3Bf16, 3, "bf16") HALO_REL_C(cRelG3I8, 3, "i8")
HALO_REL_C(cRelG4Bf16, 4, "bf16") HALO_REL_C(cRelG4I8, 4, "i8")
HALO_REL_C(cRelG8Bf16, 8, "bf16") HALO_REL_C(cRelG8I8, 8, "i8")
#undef HALO_REL_C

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
/* ---- video generation (halo_video.hip). The modulated norms keep a row's 8-wide chunks in
 * registers, four a thread (n <= 8192), and read 16 bytes at a time; the lists are kernel
 * arguments, 64 floats at most; the alias-free activation stages its filters in 32 floats of
 * LDS. */
/* The rotating int8 form at either scale group; the launcher holds n to whole groups. */
/* vq_encode: e's sums staged in LDS, a codebook dimension of 32 at most. */
static const RadConstraint cVqEncode[] = { C_IN("dtype", "bf16 f32"), C_LE("dim", 32) };
/* ---- a video latent upscaler (halo_upscaler.hip). The convolution decodes 3 x 3 x 3 taps as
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

/* Inkling 2 device-only fusions (halo_inkling.hip). */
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
/* Fused DFlash2 conv junctions (halo_dflash_conv_fused.hip). */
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
/* The rotating int8 form at either scale group; the launcher holds n to whole groups. */
/* The lane copies move 32-bit words, so any row of whole words: bf16 latents and an f32 mask. */
/* gelu_quick: x and y of one dtype, any width and pitch. */
/* The two lists are kernel arguments, 64 floats each at most (halo_gen.hip). */
/* No parity on `n`, which a curve table's need not have: the shim checks the sinusoid's. */
/* The paged prefix at libhalo's block of 16, both caches bf16, up to eight query heads a KV head
 * (the shim takes 1, 2, 4 and 8). */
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
/* A thread quantises eight columns: one 16-byte load and one 8-byte store a row. */
static const RadConstraint cQuantCols[] = { C_DIV("n", 8), C_IN("dtype", "bf16") };

static const RadConstraint cPixtralPatch[] = { C_IN("dtype","bf16"), C_EQ("K",588), C_GE("M",1), C_LE("M",2147483647), C_GE("N",1), C_LE("N",2147483647) };
static const RadConstraint cNemotron[] = { C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 2147483647) };
static const RadConstraint cNemotronMerge[] = { C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 2147483647), C_EQ("merge",2) };
static const RadConstraint cNemotronRope64[] = { C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 2147483647), C_EQ("head_dim",64) };
static const RadConstraint cNemotronRope128[] = { C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 2147483647), C_EQ("head_dim",128) };
static const RadConstraint cNemotronAttn64[] = { C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 2147483647), C_EQ("head_dim",64), C_EQ("causal",0) };
static const RadConstraint cNemotronAttn128[] = { C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 2147483647), C_EQ("head_dim",128), C_EQ("causal",0) };

/* Compact row-definition macros (100% identical RadKernelInfo expansion). */
#define D_0 "paged causal attention, query-tiled (prefill / chunked prefill)"
#define D_1 "paged attention, causal or not, split-KV (decode / speculative verify / draft block)"
#define D_2 "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials"
#define D_3 "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out"
#define D_4 "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge"
#define D_5 "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out, f16 partials"
#define D_6 "head_dim 256, 6 queries per kv head, paged block 16, varlen"
#define D_7 "e4m3 A with an f32 scale per row or per (row, 128), e2m1 W with an E8M0 scale per 32 K folded into the element against a per-row reference, bf16 C, fp32 accumulate"
#define D_8 "dense varlen attention over cu_seqlens: bidirectional with an optional two-sided window, or causal with an optional window behind"
#define D_9 "head_dim 256, 2 queries per kv head, paged block 16, q_len*gqa <= 64, window taken from the launch argument (0 = full attention)"
#define D_10 "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out"
#define D_11 "bf16 query / key / value / out, f16 operands, fp32 accumulate"
#define D_12 "bf16 query, bf16 kv cache, bf16 out, f16 partials"
#define D_13 "paged attention, causal or not, split-KV (decode / speculative verify)"
#define D_14 "dense varlen attention over cu_seqlens: bidirectional with an optional two-sided window or blocks, or causal with an optional window behind"
#define D_15 "any payload -- the bytes are moved, never summed, so the (u32 id, f32 logit) pairs the vocab-parallel sampler gathers survive intact"
#define D_16 "paged causal attention with a sliding window, query-tiled (prefill / chunked prefill)"
#define D_17 "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns"
#define D_18 "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge"
#define D_19 "bf16 / fp16 / fp32 payload, fp32 accumulate in ascending rank order, bit-identical across ranks"
#define D_20 "bf16 query / key / value / out, bf16 operands, fp32 accumulate"
#define D_21 "paged causal attention with a sliding window, split-KV (decode / verify)"
#define D_22 "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, E4M3 codes with an f32 scale per 128 columns"
#define D_23 "head_dim 256, 12 queries per kv head, paged block 4, q_len*gqa <= 64, no window"
#define D_24 "head_dim 256, 6 queries per kv head, paged block 4, q_len*gqa <= 64, no window"
#define D_25 "head_dim 128, 4 queries per kv head, paged block 16, q_len*gqa <= 64, window taken from the launch argument (0 = full attention)"
#define D_26 "head_dim 256, 2 queries per kv head, paged block 16, varlen, window taken from the launch argument (0 = full attention)"
#define D_27 "head_dim 256, 6 queries per kv head, paged block 16, q_len*gqa <= 64"
#define D_28 "head_dim 128, 2 queries per kv head, paged block 16, q_len*gqa <= 64, window >= 1 from the launch argument"
#define D_29 "bf16 query, k6_v4 kv cache (int6 K, int4 V, each in groups of 32 with f16 scales), bf16 out, f16 partials"
#define D_30 "paged causal attention, split-KV (decode / speculative verify)"
#define D_31 "bf16 query, fp8_v4 kv cache (E4M3 K, int4 V in groups of 32 with f16 scales), bf16 out, f16 partials"
#define D_32 "head_dim 256, 12 queries per kv head, paged block 4, varlen"
#define D_33 "head_dim 128, 2 queries per kv head, paged block 16, varlen, window >= 1 from the launch argument"
#define D_34 "all-reduce (sum), reduce-scatter + all-gather over P2P IPC scratch, per-block pipelined handshake"
#define D_35 "head_dim 256, 6 queries per kv head, paged block 4, varlen"
#define D_36 "head_dim 128, 8 queries per kv head as two groups of 4 a kv head, paged block 16, q_len <= 16"
#define D_37 "paged causal attention, query-tiled (prefill / chunked prefill), Q.K^T and P.V as e4m3 WMMA"
#define D_38 "bf16 query, k6_v4 kv cache (int6 K, int4 V, each in groups of 32 with f16 scales), bf16 out"
#define D_39 "paged attention reading q at its own row pitch, sliding window, split-KV (decode / verify)"
#define D_40 "bf16 query, fp8_v4 kv cache (E4M3 K, int4 V in groups of 32 with f16 scales), bf16 out"
#define D_41 "paged attention, any window, causal or not, split-KV (draft block); q at any row pitch"
#define D_42 "head_dim 128, 1 query per kv head (plain MHA), paged block 16, q_len <= 64, no window"
#define D_43 "paged causal attention, query-tiled (prefill / chunked prefill), Q.K^T as e4m3 WMMA"
#define D_44 "paged causal attention, query-tiled (prefill / chunked prefill), P.V as e4m3 WMMA"
#define D_45 "head_dim 256, 8 queries per kv head, paged block 16, q_len*gqa <= 64, no window"
#define D_46 "head_dim 256, 4 queries per kv head, paged block 16, q_len*gqa <= 64, no window"
#define D_47 "head_dim 128, 8 queries per kv head, paged block 16, q_len*gqa <= 64, no window"
#define D_48 "head_dim 128, 2 queries per kv head, paged block 16, q_len*gqa <= 64, no window"
#define D_49 "paged causal attention with a sliding window, split-KV (decode / draft block)"
#define D_50 "all-reduce (sum), one-shot push over P2P IPC scratch, per-block handshake"
#define D_51 "head_dim 128, 1 query per kv head (plain MHA), paged block 16, varlen"
#define D_52 "head_dim 256, 8 queries per kv head, paged block 16, varlen"
#define D_53 "head_dim 256, 4 queries per kv head, paged block 16, varlen"
#define D_54 "head_dim 128, 8 queries per kv head, paged block 16, varlen"
#define D_55 "head_dim 128, 2 queries per kv head, paged block 16, varlen"
#define D_56 "head_dim 64, 4 queries per kv head, paged block 16, varlen"
#define D_57 "f32 t and scale; bf16 lora_b; i32 slot; bf16 / f16 / f32 y"

static const RadKernelInfo kKernels[] = {

ROW_DEV_NOTUNE("embed_attn_h64_bf16", "embed_attn", "attn",
    "Three-pass BF16 eager whole-segment attention",
    "head_dim 64, pitched active rows",
    "bf16",
    50, cNemotronAttn64, halo_rad_embed_attn, halo_nemotron_scratch),
ROW_DEV_NOTUNE("embed_attn_h128_bf16", "embed_attn", "attn",
    "Three-pass BF16 eager whole-segment attention",
    "head_dim 128, pitched active rows",
    "bf16",
    50, cNemotronAttn128, halo_rad_embed_attn, halo_nemotron_scratch),
/* ---------------------------------- the small model ops (halo_model_bf16.hip) ----------------
 *
 * The ops between the larger kernels. They need device rows because the engine's buffers live in
 * VRAM, libref is host domain, and `rad_issue` refuses an op with no launch for its placed domain:
 * a missing device add is a fatal "no device kernel for this band".
 *
 * HALO_PRIO_ONLY throughout: nothing else in this plugin implements them.
 */

/* The byte forms, separate rows rather than a widened bf16 dtype. They move KV fragments (one
 * layer of one block) with arbitrary contents. libref's bf16 path loads through float, which need
 * not preserve a NaN payload; at u8 float carries every value exactly, so oracle and kernel agree
 * bit for bit. */

/* The same norm under libr4d's op name for its short-row form (a wave a row at n <= 256 and 1024
 * rows or more). libhalo runs rmsnorm_bf16's launch: the op is defined as rmsnorm's bytes, and
 * the short-row form is libr4d's measurement, not re-made on gfx1151. */

ROW_DEV_NOTUNE("gemm_bf16_nt_bias_tiled", "gemm_nt_bias", "gemm",
    "biased GEMM C = res + act(A @ W^T + bias) over 64-deep K tiles, the K tail staged as zeros, the activation and residual in the store: from 32 blocks of 128x128 the weight read straight into registers and the activation staged through LDS, below that both staged at 64x64",
    "any M, N; K a multiple of 8; A rows 16-byte aligned; `res` may be the output itself",
    "bf16 A / W / C / res, bf16 or f32 bias, fp32 accumulate, three RNE roundings in the store",
    HALO_PRIO_ONLY, cGemmBias, halo_rad_gemm_nt_bias, nullptr, nullptr, nullptr, halo_shape_gemm_nt_bias),

ROW_DEV_NOTUNE("mla_attn_rows_bf16", "mla_attn", "attn",
    "row-tiled WMMA latent attention, one key load for 64 heads",
    "latent_dim=512, heads=64, block_size=4",
    "bf16 operands; FP32 probabilities via high/low BF16",
    HALO_PRIO_ONLY + 2, cMlaRows, halo_rad_mla_attn_rows, halo_rad_mla_attn_matrix_scratch, nullptr, nullptr, halo_shape_mla_attn),
ROW_DEV_NOTUNE("mla_attn_matrix_bf16", "mla_attn", "attn",
    "head-tiled WMMA latent attention with FP32 softmax",
    "latent_dim=512, heads a multiple of 8 (heads%16==8 pairs two requests a tile), block_size=4",
    "bf16 operands; FP32 probabilities via high/low BF16",
    HALO_PRIO_ONLY + 1, cMlaMatrix, halo_rad_mla_attn_matrix, halo_rad_mla_attn_matrix_scratch, nullptr, nullptr, halo_shape_mla_attn),
ROW_DEV_NOTUNE("mla_attn_bf16", "mla_attn", "attn",
    "absorbed MLA with a shared latent cache and split history",
    "latent_dim=512, heads<=64, block_size=4",
    "bf16 Q/cache/output, f32 softmax and partials",
    HALO_PRIO_ONLY, cMlaAttn, halo_rad_mla_attn, halo_rad_mla_attn_scratch, nullptr, nullptr, halo_shape_mla_attn),

ROW_DEV_NOTUNE("mla_attn_rows_fp8kv", "mla_attn", "attn",
    "mla_attn_rows_bf16 over an E4M3 latent cache, each key decoded exactly to bf16 at the load",
    "latent_dim=512, heads=64, block_size=4",
    "bf16 Q/output, fp8-e4m3 cache at descale 1; FP32 probabilities via high/low BF16",
    HALO_PRIO_ONLY + 5, cMlaRowsFp8, halo_rad_mla_attn_rows_fp8kv, halo_rad_mla_attn_matrix_scratch, nullptr, nullptr, halo_shape_mla_attn),

ROW_DEV_NOTUNE("mla_attn_matrix_fp8kv", "mla_attn", "attn",
    "mla_attn_matrix_bf16 over an E4M3 latent cache, each key decoded exactly to bf16 at the load",
    "latent_dim=512, heads a multiple of 8 (heads%16==8 pairs two requests a tile), block_size=4",
    "bf16 Q/output, fp8-e4m3 cache at descale 1; FP32 probabilities via high/low BF16",
    HALO_PRIO_ONLY + 4, cMlaMatrixFp8, halo_rad_mla_attn_matrix_fp8kv, halo_rad_mla_attn_matrix_scratch, nullptr, nullptr, halo_shape_mla_attn),

ROW_DEV_NOTUNE("mla_attn_fp8kv", "mla_attn", "attn",
    "mla_attn_bf16 over an E4M3 latent cache, each key decoded exactly at the load",
    "latent_dim=512, heads<=64, block_size=4",
    "bf16 Q/output, fp8-e4m3 cache at descale 1, f32 softmax and partials",
    HALO_PRIO_ONLY + 3, cMlaAttnFp8, halo_rad_mla_attn_fp8kv, halo_rad_mla_attn_scratch, nullptr, nullptr, halo_shape_mla_attn),
ROW_DEV_NOTUNE("gemm_fp8a8_f32scale", "gemm_nt_q", "gemm",
    "FP8 WMMA with canonical F32 block scales",
    "N and K multiples of 128; pitched activations and row-major weights",
    "E4M3 codes, F32 scales, BF16 output",
    HALO_PRIO_ONLY, cFp8F32Scale, halo_rad_fp8_f32scale, nullptr, halo_layout_fp8_f32scale, nullptr, nullptr),
ROW_DEV_NOTUNE("moe_gemm_fp8a8_f32scale", "moe_gemm_q", "moe",
    "grouped FP8 WMMA with canonical F32 block scales",
    "equal parity widths; token/sorted activations; canonical pointer tables",
    "E4M3 codes, F32 scales, BF16 output",
    HALO_PRIO_ONLY, cFp8F32Scale, halo_rad_moe_fp8_f32scale, nullptr, halo_layout_fp8_f32scale, nullptr, nullptr),
ROW_DEV_NOTUNE("dsa_score_fp8", "dsa_score", "attn",
    "32-head FP8 WMMA index scoring over paged keys",
    "n=128, heads=32; ragged sequences and pitched tensors",
    "E4M3 codes, f32 scales and gates",
    HALO_PRIO_ONLY, cDsaScore, halo_rad_dsa_score, nullptr, nullptr, nullptr, halo_shape_dsa_score),
ROW_DEV_NOTUNE("dsa_quant_pow2_e4m3", "dsa_quant", "attn",
    "rows to E4M3 at one power-of-two f32 scale a row, no transform: a wave a row",
    "n 1..4096; x [R, n] or [rows, k n] read as k rows",
    "bf16 x, fp8_e4m3 codes, f32 scale; libref's bytes",
    HALO_PRIO_ONLY, cDsaQuantPow2, halo_rad_dsa_quant_pow2, nullptr, nullptr, nullptr, nullptr),
ROW_DEV_NOTUNE("kv_store_fp8ds", "kv_store_fp8ds", "attn",
    "one K/V head into the FP8 row at a power-of-two scale per 128-wide group: a workgroup a token, a wave a group",
    "head_dim a multiple of 128 up to 4096; cache [pages, 1, block_size, >= 2 head_dim + 8 head_dim / 128]; a negative or out-of-range slot stores nothing",
    "bf16/f16/f32 k & v, i32/i64 slot mapping, u8 cache; libref's bytes",
    HALO_PRIO_ONLY, cKvStoreFp8ds, halo_rad_kv_store_fp8ds, nullptr, nullptr, nullptr, nullptr),
ROW_DEV_NOTUNE("dsa_index_store_fp8", "dsa_index_store", "attn",
    "scatter token-level FP8 index keys + F32 scales into paged u8 cache (with optional fused k_norm LayerNorm + pow2 quant + gate cast)",
    "n=128, block_size>=1; negative/OOB slots skipped",
    "fp8_e4m3 or bf16 k, f32 scale, i32 slots, u8 cache",
    HALO_PRIO_ONLY, cDsaIndexStore, halo_rad_dsa_index_store, nullptr, nullptr, nullptr, halo_shape_dsa_index_store),
ROW_DEV_NOTUNE("dsa_token_score_fp8", "dsa_token_score", "attn",
    "weighted FP8 token indexer scoring on gfx1151 f16 WMMA",
    "heads 1..64 (padded to a multiple of 16 with zero gates), n=128; causal remote range before window",
    "fp8_e4m3 q & paged u8 cache, f32/bf16 scales & gates, f32 score",
    HALO_PRIO_ONLY, cDsaTokenScore, halo_rad_dsa_token_score, nullptr, nullptr, nullptr, halo_shape_dsa_token_score),
ROW_DEV_NOTUNE("dsa_token_score_fp8_h4", "dsa_token_score", "attn",
    "weighted FP8 token indexer scoring at 4 heads on gfx1151 f16 WMMA: four query rows x four heads per WMMA tile, key tiles shared by the tiles of a block",
    "heads 4, n=128; causal remote range before window",
    "fp8_e4m3 q & paged u8 cache, f32 scales & gates, f32 score",
    HALO_PRIO_ONLY + 1, cDsaTokenScoreH4, halo_rad_dsa_token_score_h4, nullptr, nullptr, nullptr, halo_shape_dsa_token_score),
ROW_DEV_NOTUNE("dsa_token_select_i32", "dsa_token_select", "attn",
    "deterministic 4-pass radix top-k token selection",
    "topk>=1, window>=0, block_size>=1; causal remote union window",
    "f32 scores, i32 tables & positions, i32 slots & length",
    HALO_PRIO_ONLY, cDsaTokenSelect, halo_rad_dsa_token_select, nullptr, nullptr, nullptr, halo_shape_dsa_token_select),
ROW_DEV_NOTUNE("dsa_token_select_nemo_i32", "dsa_token_select", "attn",
    "deterministic top-2048 token selection, batched compaction (window 0)",
    "topk 2048, window 0, block_size>=1; causal remote union window",
    "f32 scores, i32 tables & positions, i32 slots & length",
    HALO_PRIO_ONLY + 1, cDsaTokenSelectNemo, halo_rad_dsa_token_select_nemo, halo_rad_dsa_token_select_nemo_scratch, nullptr, nullptr, halo_shape_dsa_token_select),
ROW_DEV_NOTUNE("mqa_attn_sparse_h256_bf16", "mqa_attn_sparse", "attn",
    "sparse MQA over per-row token slots, distinct K and V, no positions: 16 heads a workgroup on gfx1151 bf16 WMMA over 16-key LDS tiles; split over the slot list at <= 16 rows",
    "head_dim=256, one K/V head [K | V] (kv_store at n_head_kv 1), heads 1..64, block_size>=1",
    "bf16 q, cache & out, i32 slots & length; f32 online softmax, p rounded to bf16 before PV; optional fused FWHT-128 int8 epilogue",
    HALO_PRIO_ONLY, cMqaSparseBf16, halo_rad_mqa_attn_sparse_h256, halo_rad_mqa_attn_sparse_h256_scratch, nullptr, nullptr, nullptr),
ROW_DEV_NOTUNE("mqa_attn_sparse_h256_fp8ds", "mqa_attn_sparse", "attn",
    "the same over kv_store_fp8ds's 528-byte rows, dequantised exactly into bf16 tiles on gfx1151",
    "head_dim=256, kv_dtype=fp8_ds [K e4m3 | V e4m3 | 4 f32 scales], heads 1..64, block_size>=1",
    "bf16 q & out, u8 cache, i32 slots & length; f32 online softmax, p rounded to bf16 before PV; optional fused FWHT-128 int8 epilogue",
    HALO_PRIO_ONLY, cMqaSparseFp8ds, halo_rad_mqa_attn_sparse_h256, halo_rad_mqa_attn_sparse_h256_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("mla_attn_paged_bf16", "mla_attn_paged", "attn",
    "dense causal latent attention with a rotary part, a wave a (row, head), split history",
    "latent_dim=512, rope_dim=64, heads<=64, block_size<=256; one page table a sequence",
    "bf16 Q/rotary/cache/gate/output, f32 softmax and partials",
    HALO_PRIO_ONLY, cMlaAttnPaged, halo_rad_mla_attn_paged, halo_rad_mla_attn_paged_scratch, nullptr, nullptr, halo_shape_mla_attn_paged),
ROW_DEV_NOTUNE("mla_project_bf16", "mla_project", "attn",
    "per-head absorbed MLA projections",
    "head_dim 128 or 256, latent_dim=512; pitched tensors",
    "bf16 input, weights and output; fp32 arithmetic",
    HALO_PRIO_ONLY, cMlaProject, halo_rad_mla_project, nullptr, nullptr, nullptr, halo_shape_mla_project),

/* attn_paged_rel (Inkling 2's attention, halo_attn_rel.hip): head_dim 128 at gqa 1, 2, 3, 4 and 8,
 * bf16 or int8 cache, any window (0 is full) and causal or not. One entry per cache form picks the
 * kernel per launch: the WMMA prefill, the packed WMMA verify, the split-KV decode, or the generic
 * kernel for the shapes the others do not take. */
#define HALO_REL_ROW(G, KVN, KVS, C, KVDOC)                                                        \
{ "attn_rel_h128_gqa" #G "_" #KVN, "attn_paged_rel", "attn",                                       \
  "paged attention with a relative-position bias and a sink logit per row; a workgroup a (row, "  \
  "head) pair, one thread a dimension",                                                            \
  "head_dim 128, " #G " queries per kv head, paged block 16, any q_len, varlen, any window",       \
  "bf16 query, bf16 r, rel_proj and sinks, " KVDOC " kv cache, bf16 out, f32 math",               \
  RAD_DOMAIN_DEVICE, HALO_PRIO_ONLY,                                                               \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, halo_rad_attn_rel_h128_##KVS, halo_rad_attn_rel_scratch, nullptr, nullptr,   \
  halo_shape_attn_paged_rel, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },
HALO_REL_ROW(1, bf16kv, bf16kv, cRelG1Bf16, "bf16")
HALO_REL_ROW(1, i8kv, i8kv, cRelG1I8, "int8 (an f16 scale of K and of V per token and head)")
HALO_REL_ROW(2, bf16kv, bf16kv, cRelG2Bf16, "bf16")
HALO_REL_ROW(2, i8kv, i8kv, cRelG2I8, "int8 (an f16 scale of K and of V per token and head)")
HALO_REL_ROW(3, bf16kv, bf16kv, cRelG3Bf16, "bf16")
HALO_REL_ROW(3, i8kv, i8kv, cRelG3I8, "int8 (an f16 scale of K and of V per token and head)")
HALO_REL_ROW(4, bf16kv, bf16kv, cRelG4Bf16, "bf16")
HALO_REL_ROW(4, i8kv, i8kv, cRelG4I8, "int8 (an f16 scale of K and of V per token and head)")
HALO_REL_ROW(8, bf16kv, bf16kv, cRelG8Bf16, "bf16")
HALO_REL_ROW(8, i8kv, i8kv, cRelG8I8, "int8 (an f16 scale of K and of V per token and head)")
#undef HALO_REL_ROW

/* The same rotation under libr4d's op name for its per-angle form (one angle a (token, pair),
 * every head turned with it). libhalo runs rope_bf16's launch, the op being rope's bytes. */

/* The write side of the fp8kv attention family. Four columns per thread, so head_dim must be a
 * multiple of 4. */
ROW_DEV_NOTUNE("kv_store_fp8", "kv_store", "attn",
    "scatter k and v into a paged E4M3 cache, one workgroup a token",
    "cache exactly [n_blocks, kv_heads, block_size, 2*head_dim]; head_dim a multiple of 4; a negative or out-of-range slot stores nothing",
    "bf16 k / v, fp8-e4m3 cache, i32 slot mapping, scalar k_scale / v_scale descales",
    HALO_PRIO_ONLY, cKvStoreFp8, halo_rad_kv_store_fp8, nullptr, nullptr, nullptr, halo_shape_kv_store),

ROW_DEV_NOTUNE("kv_store_fp8v4", "kv_store", "attn",
    "scatter k and v into a paged fp8_v4 cache, one workgroup a token",
    "cache exactly [n_blocks, kv_heads, block_size, 25*head_dim/16]; head_dim a multiple of 32; a negative or out-of-range slot stores nothing",
    "bf16 k / v, E4M3 K and int4 V in groups of 32 with f16 scales, i32 slot mapping",
    HALO_PRIO_ONLY, cKvStoreFp8v4, halo_rad_kv_store_fp8v4, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("kv_store_k6v4", "kv_store", "attn",
    "scatter k and v into a paged k6_v4 cache, one workgroup a token",
    "cache exactly [n_blocks, kv_heads, block_size, 22*head_dim/16]; head_dim a multiple of 32; a negative or out-of-range slot stores nothing",
    "bf16 k / v, int6 K and int4 V in groups of 32 with f16 scales, i32 slot mapping",
    HALO_PRIO_ONLY, cKvStoreK6v4, halo_rad_kv_store_k6v4, nullptr, nullptr, nullptr, nullptr),

/* The store of a streamed KV group: the host mirror always, the ring slot when resident. One
 * workgroup a token, two destinations; the mirror's row pitch is the block's, so a token's bytes
 * land at the same offsets in both planes. */
ROW_DEV_NOTUNE("kv_store_streamed_fp8", "kv_store_streamed", "attn",
    "scatter k and v into the host mirror always and into the ring slot the residency map names",
    "cache exactly [slots, kv_heads, block_size, 2*head_dim], mirror [blocks, the same row pitch]; head_dim a multiple of 4; a negative slot stores nothing",
    "bf16 k / v, E4M3 mirror and ring, i32 slot mapping and residency map, scalar descales",
    HALO_PRIO_ONLY, cKvStoreStreamedFp8, halo_rad_kv_store_streamed, nullptr, nullptr, nullptr, halo_shape_kv_store_streamed),

/* The same store into a bf16 cache: the mirror and the ring hold the values themselves, as
 * kv_store_bf16 writes them, and every plane offset is two bytes wide. */

ROW_DEV_NOTUNE("logits_gemm_bf16", "logits_gemm", "vocab",
    "the lm_head projection: C[M, n_vocab] f32 = x[M, n_embd] @ lm_head[n_vocab, n_embd]^T",
    "any M and any vocabulary; n_embd a multiple of 8. One workgroup a vocabulary column",
    "bf16 x and lm_head, F32 LOGITS OUT, fp32 accumulate",
    HALO_PRIO_ONLY, cLogitsGemm, halo_rad_logits_gemm, nullptr, nullptr, nullptr, halo_shape_logits_gemm),

ROW_DEV_NOTUNE("logits_gemm_bf16_cols", "logits_gemm", "vocab",
    "logits_gemm_bf16 with a wave per four vocabulary columns (two, sixteen rows a pass, at n_embd 2816): lane l runs that row's threads 32q + l in turn, so each column keeps its k chunks, lane butterfly and wave order",
    "any M and any vocabulary; n_embd 4096 or 2816; the activation's row pitch whole 16 bytes",
    "bf16 x and lm_head, F32 LOGITS OUT, fp32 accumulate. BYTE-IDENTICAL to logits_gemm_bf16",
    HALO_PRIO_LOGITS_COLS, cLogitsGemmCols, halo_rad_logits_gemm_cols, nullptr, nullptr, nullptr, halo_shape_logits_gemm),

ROW_DEV_NOTUNE("plane_copy_bf16", "plane_copy", "elem",
    "copy ref->shape[0] rows of width n from src to dst across [M, n] and [1, MT, n] planes",
    "any M and n; 16-byte vectorised when n and pitches are multiples of 8",
    "bf16 src, ref and dst",
    HALO_PRIO_ONLY, cPlaneCopy, halo_rad_plane_copy, nullptr, nullptr, nullptr, halo_shape_plane_copy),

ROW_DEV_NOTUNE("logits_gemm_fp8", "logits_gemm", "vocab",
    "the lm_head projection over an fp8 head: C[M, n_vocab] f32 = x[M, n_embd] @ dequant(W)^T, one wave a vocabulary row, the row's own scales in its tail",
    "any M -- one pass to 32 rows, instantiated exactly to 8 and rounded up to a multiple of 4 above it, to 64 rows in four tiles a wave, to 128 in two M halves of four that share the staged head tile, then chunked by 128; n_embd a multiple of 128, which is the group the scales are taken over. The stored row is padded to 16 bytes so the uint4 load stays aligned at any such n_embd",
    "bf16 x, E4M3 head with a bf16 scale per 128x128 tile stored PER ROW, F32 LOGITS OUT, fp32 accumulate",
    HALO_PRIO_LOGITS_FP8, cLogitsGemmFp8, halo_rad_logits_gemm_fp8, nullptr, halo_rad_layout_fp8_logits, halo_rad_relayout_fp8_logits, nullptr, halo_rad_unrelayout_fp8_logits),

ROW_DEV_NOTUNE("logits_gemm_i8", "logits_gemm", "vocab",
    "logits_gemm_fp8 over an INT8 head: the same stored row and the same two forms, i8 codes and each row's own scales in its tail",
    "logits_gemm_fp8's: any M, n_embd a multiple of 128",
    "bf16 x, i8 head with a bf16 scale per ROW per 128 columns stored in the row's tail, F32 LOGITS OUT, fp32 accumulate",
    HALO_PRIO_LOGITS_FP8, cLogitsGemmFp8, halo_rad_logits_gemm_i8, nullptr, halo_rad_layout_i8_logits, halo_rad_relayout_i8_logits, nullptr, halo_rad_unrelayout_i8_logits),

ROW_DEV_NOTUNE("logits_gemm_vocab_iqr", "logits_gemm_vocab", "vocab",
    "the vocabulary-weighted IQR head in one launch over every class: each block decodes its class's computed-trellis codes (the class's width) into int8 fragments through LDS and runs two int8 WMMA passes against the rotated activation's sixteen bits (hi and lo planes); up to 32 tokens into a staging plane in row order gathered through vrow, above that at each row's id",
    "any M (64 tokens a pass); n_embd a multiple of 256; each class a multiple of 256 rows",
    "bf16 x, rotated by fwht128 and quantised to 16 bits a (token, 128) in the call's scratch; classes of tcq_code=mad codes (2 to 7 bits, runs of 256 rows) under one f32 scale a row; F32 LOGITS OUT, int32 block sums folded in fp32",
    HALO_PRIO_LOGITS_FP8, cLogitsVocab, halo_rad_logits_gemm_vocab, halo_rad_logits_gemm_vocab_scratch, halo_rad_layout_iqr_vocab, halo_rad_relayout_iqr_vocab, nullptr, halo_rad_unrelayout_iqr_vocab),

ROW_DEV_NOTUNE("logits_gemm_iqr", "logits_gemm", "vocab",
    "logits_gemm_i8 over an IQR head kept at its codes' width: each lane's sixteen codes read at their width and looked up in the head's table by byte permutes, then the int8 head's matvec or WMMA tile",
    "logits_gemm_fp8's: any M, n_embd a multiple of 128",
    "bf16 x, an IQR head (halo_iqr.h's lm form: 2- to 6-bit codes indexing an int8 table, a bf16 scale per ROW per 128 columns in the row's tail), F32 LOGITS OUT, fp32 accumulate",
    HALO_PRIO_LOGITS_FP8, cLogitsGemmFp8, halo_rad_logits_gemm_iqr, nullptr, halo_rad_layout_iqr_logits, halo_rad_relayout_iqr_logits, nullptr, halo_rad_unrelayout_iqr_logits),

/* ---------------------------- the decomposed sampler chain (halo_sample_stages_f32.hip) ------
 *
 * Distinct from sample_chain, which fuses temperature, softmax, top_k, top_p, min_p and the draw
 * in vLLM's fixed order and produces the speculative verify's outputs. These are the ops the core
 * composes per request, including stages the fused form lacks: penalties, DRY, a grammar bitmask,
 * locally-typical, XTC (spec §2.3: fusion is a selection).
 */

/* ---------------------------------------------------------------------------------- attention */
ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_fp8kv", "attn_paged", "attn",
    D_0,
    D_6,
    D_10,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillFp8, halo_rad_attn_prefill_h256_fp8, halo_rad_attn_prefill_h256_scratch, nullptr, nullptr, halo_shape_attn_paged),

/* Lossy: they match only a caller whose `prefill_fp8` accepts their legs. */
ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_fp8kv_qk8", "attn_paged", "attn",
    D_43,
    D_6,
    "bf16 query rounded to e4m3 after the scale, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out",
    HALO_PRIO_ATTN_PREFILL_FP8, cAttnPrefillFp8Qk8, halo_rad_attn_prefill_h256_fp8_qk8, halo_rad_attn_prefill_h256_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_fp8kv_pv8", "attn_paged", "attn",
    D_44,
    D_6,
    "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, probabilities rounded to e4m3, bf16 out",
    HALO_PRIO_ATTN_PREFILL_FP8, cAttnPrefillFp8Pv8, halo_rad_attn_prefill_h256_fp8_pv8, halo_rad_attn_prefill_h256_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_fp8kv_qk8pv8", "attn_paged", "attn",
    D_37,
    D_6,
    "bf16 query and probabilities rounded to e4m3, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out",
    HALO_PRIO_ATTN_PREFILL_FP8, cAttnPrefillFp8QkPv8, halo_rad_attn_prefill_h256_fp8_qk8pv8, halo_rad_attn_prefill_h256_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_fp8v4", "attn_paged", "attn",
    D_0,
    D_6,
    D_40,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillFp8v4, halo_rad_attn_prefill_h256_fp8v4, halo_rad_attn_prefill_h256_v4_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_fp8v4_qk8", "attn_paged", "attn",
    D_43,
    D_6,
    "bf16 query rounded to e4m3 after the scale, fp8_v4 kv cache (E4M3 K, int4 V in groups of 32 with f16 scales), K as e4m3 in LDS, bf16 out",
    HALO_PRIO_ATTN_PREFILL_FP8, cAttnPrefillFp8v4Qk8, halo_rad_attn_prefill_h256_fp8v4_qk8, halo_rad_attn_prefill_h256_v4_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_fp8v4_pv8", "attn_paged", "attn",
    D_44,
    D_6,
    "bf16 query, probabilities rounded to e4m3, fp8_v4 kv cache (E4M3 K, int4 V in groups of 32 with f16 scales), V as e4m3 in LDS, bf16 out",
    HALO_PRIO_ATTN_PREFILL_FP8, cAttnPrefillFp8v4Pv8, halo_rad_attn_prefill_h256_fp8v4_pv8, halo_rad_attn_prefill_h256_v4_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_fp8v4_qk8pv8", "attn_paged", "attn",
    D_37,
    D_6,
    "bf16 query and probabilities rounded to e4m3, fp8_v4 kv cache (E4M3 K, int4 V in groups of 32 with f16 scales), K and V as e4m3 in LDS, bf16 out",
    HALO_PRIO_ATTN_PREFILL_FP8, cAttnPrefillFp8v4QkPv8, halo_rad_attn_prefill_h256_fp8v4_qk8pv8, halo_rad_attn_prefill_h256_v4_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_k6v4", "attn_paged", "attn",
    D_0,
    D_6,
    D_38,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillK6v4, halo_rad_attn_prefill_h256_k6v4, halo_rad_attn_prefill_h256_k6_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_k6v4_qk8", "attn_paged", "attn",
    D_43,
    D_6,
    "bf16 query rounded to e4m3 after the scale, k6_v4 kv cache (int6 K, int4 V, each in groups of 32 with f16 scales), K as e4m3 in LDS, bf16 out",
    HALO_PRIO_ATTN_PREFILL_FP8, cAttnPrefillK6v4Qk8, halo_rad_attn_prefill_h256_k6v4_qk8, halo_rad_attn_prefill_h256_k6_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_k6v4_pv8", "attn_paged", "attn",
    D_44,
    D_6,
    "bf16 query, probabilities rounded to e4m3, k6_v4 kv cache (int6 K, int4 V, each in groups of 32 with f16 scales), V as e4m3 in LDS, bf16 out",
    HALO_PRIO_ATTN_PREFILL_FP8, cAttnPrefillK6v4Pv8, halo_rad_attn_prefill_h256_k6v4_pv8, halo_rad_attn_prefill_h256_k6_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_k6v4_qk8pv8", "attn_paged", "attn",
    D_37,
    D_6,
    "bf16 query and probabilities rounded to e4m3, k6_v4 kv cache (int6 K, int4 V, each in groups of 32 with f16 scales), K and V as e4m3 in LDS, bf16 out",
    HALO_PRIO_ATTN_PREFILL_FP8, cAttnPrefillK6v4QkPv8, halo_rad_attn_prefill_h256_k6v4_qk8pv8, halo_rad_attn_prefill_h256_k6_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_i8", "attn_paged", "attn",
    D_0,
    D_6,
    D_3,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillI8, halo_rad_attn_prefill_h256_i8, halo_rad_attn_prefill_h256_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_bf16kv", "attn_paged", "attn",
    D_0,
    D_6,
    "bf16 query, bf16 kv cache, bf16 out",
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillBf16, halo_rad_attn_prefill_h256_bf16, halo_rad_attn_prefill_h256_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h256_gqa6_fp8kv", "attn_paged", "attn",
    D_30,
    D_27,
    D_5,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeFp8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_fp8, halo_rad_attn_decode_h256_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h256_gqa6_fp8v4", "attn_paged", "attn",
    D_30,
    D_27,
    D_31,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeFp8v4, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_fp8v4, halo_rad_attn_decode_h256_v4_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h256_gqa6_k6v4", "attn_paged", "attn",
    D_30,
    D_27,
    D_29,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeK6v4, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_k6v4, halo_rad_attn_decode_h256_k6_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h256_gqa6_i8", "attn_paged", "attn",
    D_30,
    D_27,
    D_2,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeI8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_i8, halo_rad_attn_decode_h256_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h256_gqa6_bf16kv", "attn_paged", "attn",
    D_30,
    D_27,
    D_12,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeBf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_bf16, halo_rad_attn_decode_h256_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h128_gqa4_fp8kv", "attn_paged", "attn",
    D_49,
    D_25,
    D_5,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH128Fp8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h128_fp8, halo_rad_attn_decode_h128_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h128_gqa4_i8", "attn_paged", "attn",
    D_49,
    D_25,
    D_2,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH128I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h128_i8, halo_rad_attn_decode_h128_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h128_gqa4_bf16kv", "attn_paged", "attn",
    D_49,
    D_25,
    D_12,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH128Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h128_bf16, halo_rad_attn_decode_h128_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa2_fp8kv", "attn_paged", "attn",
    D_16,
    D_26,
    D_10,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH256Gqa2Fp8, halo_rad_attn_prefill_h256_gqa2_fp8, nullptr, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa2_i8", "attn_paged", "attn",
    D_16,
    D_26,
    D_3,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH256Gqa2I8, halo_rad_attn_prefill_h256_gqa2_i8, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa2_bf16kv", "attn_paged", "attn",
    D_16,
    D_26,
    "bf16 query, bf16 kv cache, bf16 out",
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH256Gqa2Bf16, halo_rad_attn_prefill_h256_gqa2_bf16, nullptr, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h256_gqa2_fp8kv", "attn_paged", "attn",
    D_21,
    D_9,
    D_5,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256Gqa2Fp8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_gqa2_fp8, halo_rad_attn_decode_h256_gqa2_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h256_gqa2_i8", "attn_paged", "attn",
    D_21,
    D_9,
    D_2,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256Gqa2I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_gqa2_i8, halo_rad_attn_decode_h256_gqa2_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h256_gqa2_bf16kv", "attn_paged", "attn",
    D_21,
    D_9,
    D_12,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256Gqa2Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_gqa2_bf16, halo_rad_attn_decode_h256_gqa2_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa2w_fp8kv", "attn_paged", "attn",
    D_16,
    D_33,
    D_10,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH128Gqa2wFp8, halo_rad_attn_prefill_h128_gqa2w_fp8, nullptr, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa2w_i8", "attn_paged", "attn",
    D_16,
    D_33,
    D_3,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH128Gqa2wI8, halo_rad_attn_prefill_h128_gqa2w_i8, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa2w_bf16kv", "attn_paged", "attn",
    D_16,
    D_33,
    "bf16 query, bf16 kv cache, bf16 out",
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH128Gqa2wBf16, halo_rad_attn_prefill_h128_gqa2w_bf16, nullptr, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h128_gqa2w_fp8kv", "attn_paged", "attn",
    D_21,
    D_28,
    D_5,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH128Gqa2wFp8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h128_gqa2w_fp8, halo_rad_attn_decode_h128_gqa2w_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h128_gqa2w_i8", "attn_paged", "attn",
    D_21,
    D_28,
    D_2,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH128Gqa2wI8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h128_gqa2w_i8, halo_rad_attn_decode_h128_gqa2w_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h128_gqa2w_bf16kv", "attn_paged", "attn",
    D_21,
    D_28,
    D_12,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH128Gqa2wBf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h128_gqa2w_bf16, halo_rad_attn_decode_h128_gqa2w_scratch, nullptr, nullptr, halo_shape_attn_paged),

/* A DFlash2 drafter's window (RadixArk/Qwen4-35B-A3B-Dflash2): head_dim 128, gqa 8, window >= 1. */
ROW_DEV_NOTUNE("attn_prefill_h128_gqa8w_i8", "attn_paged", "attn",
    D_16,
    "head_dim 128, 8 queries per kv head, paged block 16, varlen, window >= 1 from the launch argument",
    D_3,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH128Gqa8wI8, halo_rad_attn_prefill_h128_gqa8w_i8, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa8w_bf16kv", "attn_paged", "attn",
    D_16,
    "head_dim 128, 8 queries per kv head, paged block 16, varlen, window >= 1 from the launch argument",
    "bf16 query, bf16 kv cache, bf16 out",
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH128Gqa8wBf16, halo_rad_attn_prefill_h128_gqa8w_bf16, nullptr, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h128_gqa8w_i8", "attn_paged", "attn",
    D_21,
    "head_dim 128, 8 queries per kv head, paged block 16, q_len*gqa <= 64, window >= 1 from the launch argument",
    D_2,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH128Gqa8wI8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h128_gqa8w_i8, halo_rad_attn_decode_h128_gqa8w_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h128_gqa8w_bf16kv", "attn_paged", "attn",
    D_21,
    "head_dim 128, 8 queries per kv head, paged block 16, q_len*gqa <= 64, window >= 1 from the launch argument",
    D_12,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH128Gqa8wBf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h128_gqa8w_bf16, halo_rad_attn_decode_h128_gqa8w_scratch, nullptr, nullptr, halo_shape_attn_paged),
/* The same decode under attn_paged_qrow, reading q at its own row pitch: Gemma 4 31B's sliding
 * layers read q in the fused q|k|v row. It outranks the windowed qrow rows (HALO_PRIO_ONLY) in its
 * band, as attn_paged's does, since it takes 0.26-0.71 of their time there; above q_len 32 the
 * windowed kernel serves the op alone. No opd_shape, as for every qrow row: libref has none. */
ROW_DEV("attn_qrow_decode_h256_gqa2_fp8kv", "attn_paged_qrow", "attn",
    D_39,
    D_9,
    "bf16 query (any row pitch, a multiple of 4), fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out, f16 partials",
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256Gqa2Fp8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_qrow_decode_h256_gqa2_fp8, halo_rad_attn_qrow_decode_h256_gqa2_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_qrow_decode_h256_gqa2_i8", "attn_paged_qrow", "attn",
    D_39,
    D_9,
    "bf16 query (any row pitch, a multiple of 4), i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256Gqa2I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_qrow_decode_h256_gqa2_i8, halo_rad_attn_qrow_decode_h256_gqa2_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_qrow_decode_h256_gqa2_bf16kv", "attn_paged_qrow", "attn",
    D_39,
    D_9,
    "bf16 query (any row pitch, a multiple of 4), bf16 kv cache, bf16 out, f16 partials",
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256Gqa2Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_qrow_decode_h256_gqa2_bf16, halo_rad_attn_qrow_decode_h256_gqa2_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_qrow_tree_decode_h256_gqa2_i8", "attn_paged_qrow_tree", "attn",
    "paged attention over a tree verify, q at its own row pitch, sliding window, split-KV",
    "head_dim 256, 2 queries per kv head, paged block 16, q_len*gqa <= 64, causal",
    "bf16 query (any row pitch, a multiple of 4), i8 kv cache (int8 K and V, one f16 scale each per token and head), i32 parents, bf16 out, f16 partials",
    HALO_PRIO_ATTN_DECODE, cAttnTreeDecodeH256Gqa2I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_qrow_tree_decode_h256_gqa2_i8, halo_rad_attn_qrow_decode_h256_gqa2_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_qrow_tree_decode_h256_gqa2_bf16kv", "attn_paged_qrow_tree", "attn",
    "paged attention over a tree verify, q at its own row pitch, sliding window, split-KV",
    "head_dim 256, 2 queries per kv head, paged block 16, q_len*gqa <= 64, causal",
    "bf16 query (any row pitch, a multiple of 4), bf16 kv cache, i32 parents, bf16 out, f16 partials",
    HALO_PRIO_ATTN_DECODE, cAttnTreeDecodeH256Gqa2Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_qrow_tree_decode_h256_gqa2_bf16, halo_rad_attn_qrow_decode_h256_gqa2_scratch, nullptr, nullptr, nullptr),

/* Head_dim 128 at gqa 8 under attn_paged_qrow (cAttnQrowH128G8Fp8 says why). */
ROW_DEV("attn_qrow_h128_gqa8_fp8kv", "attn_paged_qrow", "attn",
    D_41,
    D_36,
    "bf16 query (any row pitch, a multiple of 4), fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out, f16 partials",
    HALO_PRIO_ATTN_DECODE, cAttnQrowH128G8Fp8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_qrow_h128_gqa8_fp8, halo_rad_attn_qrow_h128_gqa8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_qrow_h128_gqa8_i8", "attn_paged_qrow", "attn",
    D_41,
    D_36,
    "bf16 query (any row pitch, a multiple of 4), i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
    HALO_PRIO_ATTN_DECODE, cAttnQrowH128G8I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_qrow_h128_gqa8_i8, halo_rad_attn_qrow_h128_gqa8_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_qrow_h128_gqa8_bf16kv", "attn_paged_qrow", "attn",
    D_41,
    D_36,
    "bf16 query (any row pitch, a multiple of 4), bf16 kv cache, bf16 out, f16 partials",
    HALO_PRIO_ATTN_DECODE, cAttnQrowH128G8Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_qrow_h128_gqa8_bf16, halo_rad_attn_qrow_h128_gqa8_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa1_fp8kv", "attn_paged", "attn",
    D_0,
    D_51,
    D_10,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH128G1Fp8, halo_rad_attn_prefill_h128_gqa1_fp8, halo_rad_attn_prefill_h128_gqa1_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa1_i8", "attn_paged", "attn",
    D_0,
    D_51,
    D_3,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH128G1I8, halo_rad_attn_prefill_h128_gqa1_i8, halo_rad_attn_prefill_h128_gqa1_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa1_bf16kv", "attn_paged", "attn",
    D_0,
    D_51,
    "bf16 query, bf16 kv cache, bf16 out",
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH128G1Bf16, halo_rad_attn_prefill_h128_gqa1_bf16, halo_rad_attn_prefill_h128_gqa1_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h128_gqa1_fp8kv", "attn_paged", "attn",
    D_13,
    D_42,
    D_5,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH128G1Fp8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h128_gqa1_fp8, halo_rad_attn_decode_h128_gqa1_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h128_gqa1_i8", "attn_paged", "attn",
    D_13,
    D_42,
    D_2,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH128G1I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h128_gqa1_i8, halo_rad_attn_decode_h128_gqa1_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h128_gqa1_bf16kv", "attn_paged", "attn",
    D_13,
    D_42,
    D_12,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH128G1Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h128_gqa1_bf16, halo_rad_attn_decode_h128_gqa1_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa8_fp8kv", "attn_paged", "attn",
    D_0,
    D_52,
    D_10,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH256G8Fp8, halo_rad_attn_prefill_h256_gqa8_fp8, halo_rad_attn_prefill_h256_gqa8_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa8_bf16kv", "attn_paged", "attn",
    D_0,
    D_52,
    "bf16 query, bf16 kv cache, bf16 out",
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH256G8Bf16, halo_rad_attn_prefill_h256_gqa8_bf16, halo_rad_attn_prefill_h256_gqa8_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h256_gqa8_fp8kv", "attn_paged", "attn",
    D_1,
    D_45,
    D_5,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256G8Fp8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_gqa8_fp8, halo_rad_attn_decode_h256_gqa8_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h256_gqa8_bf16kv", "attn_paged", "attn",
    D_1,
    D_45,
    D_12,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256G8Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_gqa8_bf16, halo_rad_attn_decode_h256_gqa8_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa4_fp8kv", "attn_paged", "attn",
    D_0,
    D_53,
    D_10,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH256G4Fp8, halo_rad_attn_prefill_h256_gqa4_fp8, halo_rad_attn_prefill_h256_gqa4_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa4_i8", "attn_paged", "attn",
    D_0,
    D_53,
    D_3,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH256G4I8, halo_rad_attn_prefill_h256_gqa4_i8, halo_rad_attn_prefill_h256_gqa4_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa4_bf16kv", "attn_paged", "attn",
    D_0,
    D_53,
    "bf16 query, bf16 kv cache, bf16 out",
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH256G4Bf16, halo_rad_attn_prefill_h256_gqa4_bf16, halo_rad_attn_prefill_h256_gqa4_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h256_gqa4_fp8kv", "attn_paged", "attn",
    D_1,
    D_46,
    D_5,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256G4Fp8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_gqa4_fp8, halo_rad_attn_decode_h256_gqa4_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h256_gqa4_i8", "attn_paged", "attn",
    D_1,
    D_46,
    D_2,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256G4I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_gqa4_i8, halo_rad_attn_decode_h256_gqa4_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h256_gqa4_bf16kv", "attn_paged", "attn",
    D_1,
    D_46,
    D_12,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256G4Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_gqa4_bf16, halo_rad_attn_decode_h256_gqa4_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h64_gqa4_fp8kv", "attn_paged", "attn",
    D_0,
    D_56,
    D_10,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH64G4Fp8, halo_rad_attn_prefill_h64_gqa4_fp8, halo_rad_attn_prefill_h64_gqa4_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h64_gqa4_i8", "attn_paged", "attn",
    D_0,
    D_56,
    D_3,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH64G4I8, halo_rad_attn_prefill_h64_gqa4_i8, halo_rad_attn_prefill_h64_gqa4_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h64_gqa4_bf16kv", "attn_paged", "attn",
    D_0,
    D_56,
    "bf16 query, bf16 kv cache, bf16 out",
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH64G4Bf16, halo_rad_attn_prefill_h64_gqa4_bf16, halo_rad_attn_prefill_h64_gqa4_scratch, nullptr, nullptr, halo_shape_attn_paged),

/* The windowed kernels (halo_attn_paged_window.hip), under attn_paged and, with the same launches
 * and constraints, under attn_paged_qrow. The qrow rows have no opd_shape: libref has no row for
 * that op, and tests/halo_emu's attention cases already take q as a pitched slice. */
#define HALO_WIN_ROW(HD, G, KVN, KVS, C, KVDOC)                                                    \
{ "attn_window_h" #HD "_gqa" #G "_" #KVN, "attn_paged", "attn",                                   \
  "paged attention, any window, causal or not; split-KV with a merge where tiles are few",        \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query, " KVDOC " kv cache, bf16 out, f32 partials",                                        \
  RAD_DOMAIN_DEVICE, HALO_PRIO_ATTN_WINDOW,                                                         \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, halo_rad_attn_window_h##HD##_gqa##G##_##KVS,                                   \
  halo_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr,                                                                                \
  halo_shape_attn_paged },                                                                          \
{ "attn_qrow_h" #HD "_gqa" #G "_" #KVN, "attn_paged_qrow", "attn",                                \
  "paged attention reading q at its own row pitch, any window, causal or not",                    \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query (any row pitch), " KVDOC " kv cache, bf16 out, f32 partials",                        \
  RAD_DOMAIN_DEVICE, HALO_PRIO_ONLY,                                                                \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, halo_rad_attn_window_h##HD##_gqa##G##_##KVS,                                   \
  halo_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr, nullptr },
/* libr4d's bf16 / int8 pair at each geometry, and this library's E4M3 row after it where it has
 * one. */
#define HALO_WIN_PAIR(HD, GQ)                                                                       \
    HALO_WIN_ROW(HD, GQ, bf16kv, bf16, cWinH##HD##G##GQ##Bf16, "bf16")                              \
    HALO_WIN_ROW(HD, GQ, i8kv, i8, cWinH##HD##G##GQ##I8, "int8 (an f16 scale of K and of V per token and head)")
#define HALO_WIN_TRIPLE(HD, GQ)                                                                     \
    HALO_WIN_PAIR(HD, GQ)                                                                           \
    HALO_WIN_ROW(HD, GQ, fp8kv, fp8, cWinH##HD##G##GQ##Fp8, "fp8-e4m3 (per-(seq,head) descales)")
HALO_WIN_TRIPLE(128, 1) HALO_WIN_TRIPLE(128, 4)
HALO_WIN_PAIR(128, 16)   /* Muse Glimmer's 32/2-head sliding layers */
HALO_WIN_TRIPLE(256, 1) HALO_WIN_TRIPLE(256, 2) HALO_WIN_TRIPLE(256, 4) HALO_WIN_TRIPLE(256, 8)
HALO_WIN_TRIPLE(512, 1) HALO_WIN_TRIPLE(512, 2) HALO_WIN_TRIPLE(512, 4) HALO_WIN_TRIPLE(512, 8)
HALO_WIN_PAIR(512, 16)
#undef HALO_WIN_TRIPLE
#undef HALO_WIN_PAIR
#undef HALO_WIN_ROW
/* attn_paged_sink: the windowed kernels with the sink folded in (LiLiCorr's drafter, h128 at gqa 16
 * to TP 2, gqa 8 at TP 4). */
#define HALO_WINSINK_ROW(HD, G, KVN, KVS, C, KVDOC)                                                \
{ "attn_window_sink_h" #HD "_gqa" #G "_" #KVN, "attn_paged_sink", "attn",                         \
  "paged attention with a sink logit a head, any window, causal or not; split-KV with a merge",   \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query, " KVDOC " kv cache, f32 sinks, bf16 out, f32 partials",                             \
  RAD_DOMAIN_DEVICE, HALO_PRIO_ONLY,                                                                \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, halo_rad_attn_window_sink_h##HD##_gqa##G##_##KVS,                              \
  halo_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr,                                                                                \
  halo_shape_attn_paged_sink },
HALO_WINSINK_ROW(64, 8, bf16kv, bf16, cWinH64G8Bf16, "bf16")
HALO_WINSINK_ROW(64, 8, i8kv, i8, cWinH64G8I8, "int8 (an f16 scale of K and of V per token and head)")
HALO_WINSINK_ROW(128, 8, bf16kv, bf16, cWinH128G8Bf16, "bf16")
HALO_WINSINK_ROW(128, 8, i8kv, i8, cWinH128G8I8, "int8 (an f16 scale of K and of V per token and head)")
HALO_WINSINK_ROW(128, 16, bf16kv, bf16, cWinH128G16Bf16, "bf16")
HALO_WINSINK_ROW(128, 16, i8kv, i8, cWinH128G16I8, "int8 (an f16 scale of K and of V per token and head)")
#undef HALO_WINSINK_ROW

/* DSpark's shared-anchor mask is intentionally a distinct op/kernel family, not an accepted
 * `window` variation of attn_paged's per-query visibility. Its base/upper key bounds are tied to
 * the sequence's first query row. */
#define HALO_ANCHOR_ROW(HD, G, KVN, KVS, C, KVDOC)                                                 \
{ "attn_anchor_window_h" #HD "_gqa" #G "_" #KVN, "attn_paged_anchor_window", "attn",              \
  "paged attention with the first query row as the shared sliding-window anchor",                \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query, " KVDOC " kv cache, bf16 out, f32 partials",                                        \
  RAD_DOMAIN_DEVICE, HALO_PRIO_ATTN_WINDOW,                                                         \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, halo_rad_attn_anchor_window_h##HD##_gqa##G##_##KVS,                            \
  halo_rad_attn_window_h##HD##_scratch, nullptr, nullptr, halo_shape_attn_paged },
#define HALO_ANCHOR_PAIR(HD, GQ)                                                                   \
    HALO_ANCHOR_ROW(HD, GQ, bf16kv, bf16kv, cAnchorH##HD##G##GQ##Bf16, "bf16")                     \
    HALO_ANCHOR_ROW(HD, GQ, i8kv, i8kv, cAnchorH##HD##G##GQ##I8, "int8 (an f16 scale of K and of V per token and head)")
HALO_ANCHOR_PAIR(128, 1)
HALO_ANCHOR_PAIR(256, 1) HALO_ANCHOR_PAIR(256, 2) HALO_ANCHOR_PAIR(256, 4) HALO_ANCHOR_PAIR(256, 8)
HALO_ANCHOR_PAIR(512, 1) HALO_ANCHOR_PAIR(512, 2) HALO_ANCHOR_PAIR(512, 4) HALO_ANCHOR_PAIR(512, 8)
#undef HALO_ANCHOR_PAIR
#undef HALO_ANCHOR_ROW
/* ...and the same kernels under attn_paged_ahead and attn_paged_qrow_ahead, where the window
 * bounds the keys behind only. */
#define HALO_WIN_AHEAD_ROW(HD, G, KVN, KVS, C, KVDOC)                                              \
{ "attn_ahead_h" #HD "_gqa" #G "_" #KVN, "attn_paged_ahead", "attn",                              \
  "paged attention, non-causal, a window over the keys behind only",                             \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query, " KVDOC " kv cache, bf16 out, f32 partials",                                        \
  RAD_DOMAIN_DEVICE, HALO_PRIO_ONLY,                                                                \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, halo_rad_attn_window_ahead_h##HD##_gqa##G##_##KVS,                             \
  halo_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr, nullptr },                                                                     \
{ "attn_qrow_ahead_h" #HD "_gqa" #G "_" #KVN, "attn_paged_qrow_ahead", "attn",                    \
  "paged attention reading q at its own row pitch, non-causal, a window over the keys behind only", \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query (any row pitch), " KVDOC " kv cache, bf16 out, f32 partials",                        \
  RAD_DOMAIN_DEVICE, HALO_PRIO_ONLY,                                                                \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, halo_rad_attn_window_ahead_h##HD##_gqa##G##_##KVS,                             \
  halo_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr, nullptr },
#define HALO_WIN_AHEAD_PAIR(HD, GQ)                                                                 \
    HALO_WIN_AHEAD_ROW(HD, GQ, bf16kv, bf16, cWinAheadH##HD##G##GQ##Bf16, "bf16")                   \
    HALO_WIN_AHEAD_ROW(HD, GQ, i8kv, i8, cWinAheadH##HD##G##GQ##I8, "int8 (an f16 scale of K and of V per token and head)")
HALO_WIN_AHEAD_PAIR(256, 1) HALO_WIN_AHEAD_PAIR(256, 2) HALO_WIN_AHEAD_PAIR(256, 4)
HALO_WIN_AHEAD_PAIR(256, 8)
#undef HALO_WIN_AHEAD_PAIR
#undef HALO_WIN_AHEAD_ROW

/* ...and under attn_paged_qrow_tree, the scalar kernel with a tree verify's mask (the launch
 * refuses a non-causal one and never takes the WMMA kernel). */
#define HALO_WIN_TREE_ROW(HD, G, KVN, KVS, C, KVDOC)                                               \
{ "attn_qrow_tree_h" #HD "_gqa" #G "_" #KVN, "attn_paged_qrow_tree", "attn",                      \
  "paged attention over a tree verify, q at its own row pitch, any window, causal",               \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query (any row pitch), " KVDOC " kv cache, i32 parents, bf16 out, f32 partials",          \
  RAD_DOMAIN_DEVICE, HALO_PRIO_ONLY,                                                                \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, halo_rad_attn_window_tree_h##HD##_gqa##G##_##KVS,                              \
  halo_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr, nullptr },
#define HALO_WIN_TREE_PAIR(HD, GQ)                                                                  \
    HALO_WIN_TREE_ROW(HD, GQ, bf16kv, bf16, cWinH##HD##G##GQ##Bf16, "bf16")                         \
    HALO_WIN_TREE_ROW(HD, GQ, i8kv, i8, cWinH##HD##G##GQ##I8, "int8 (an f16 scale of K and of V per token and head)")
HALO_WIN_TREE_PAIR(256, 1) HALO_WIN_TREE_PAIR(256, 2) HALO_WIN_TREE_PAIR(256, 4)
HALO_WIN_TREE_PAIR(256, 8) HALO_WIN_TREE_PAIR(512, 1) HALO_WIN_TREE_PAIR(512, 2)
HALO_WIN_TREE_PAIR(512, 4) HALO_WIN_TREE_PAIR(512, 8)
#undef HALO_WIN_TREE_PAIR
#undef HALO_WIN_TREE_ROW

ROW_DEV_NOTUNE("attn_prefill_h256_gqa12_fp8kv", "attn_paged", "attn",
    D_0,
    D_32,
    D_10,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH256G12Fp8, halo_rad_attn_prefill_h256_gqa12_fp8, halo_rad_attn_prefill_h256_gqa12_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa12_bf16kv", "attn_paged", "attn",
    D_0,
    D_32,
    "bf16 query, bf16 kv cache, bf16 out",
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH256G12Bf16, halo_rad_attn_prefill_h256_gqa12_bf16, halo_rad_attn_prefill_h256_gqa12_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h256_gqa12_fp8kv", "attn_paged", "attn",
    D_1,
    D_23,
    D_5,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256G12Fp8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_gqa12_fp8, halo_rad_attn_decode_h256_gqa12_scratch, nullptr, nullptr, halo_shape_attn_paged),

/* The same decode dispatch with gate_quant_fp8 as the merge's epilogue: two launches instead of
 * three. */
ROW_DEV("attn_decode_gq_h256_gqa12_fp8kv", "attn_paged_gate_quant", "attn",
    D_4,
    "attn_decode_h256_gqa12_fp8kv's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, fp8-e4m3 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    HALO_PRIO_ATTN_DECODE, cAttnDecodeGqH256G12Fp8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_gq_h256_gqa12_fp8, halo_rad_attn_decode_h256_gqa12_scratch, nullptr, nullptr, halo_shape_attn_paged_gate_quant, nullptr, halo_fuse_attn_paged_gate_quant),

ROW_DEV("attn_decode_h256_gqa12_bf16kv", "attn_paged", "attn",
    D_1,
    D_23,
    D_12,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256G12Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_gqa12_bf16, halo_rad_attn_decode_h256_gqa12_scratch, nullptr, nullptr, halo_shape_attn_paged),

/* The bf16 cache's decode with gate_quant_fp8 in the merge, as the fp8 cache's row above. */
ROW_DEV("attn_decode_gq_h256_gqa12_bf16kv", "attn_paged_gate_quant", "attn",
    D_4,
    "attn_decode_h256_gqa12_bf16kv's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, bf16 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    HALO_PRIO_ATTN_DECODE, cAttnDecodeGqH256G12Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_gq_h256_gqa12_bf16, halo_rad_attn_decode_h256_gqa12_scratch, nullptr, nullptr, halo_shape_attn_paged_gate_quant, nullptr, halo_fuse_attn_paged_gate_quant),

ROW_DEV("attn_decode_ghq_h256_gqa12_bf16kv", "attn_paged_gate_had_quant", "attn",
    D_18,
    "attn_decode_gq_h256_gqa12_bf16kv's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, bf16 kv cache, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    HALO_PRIO_ATTN_DECODE, cAttnDecodeGqH256G12Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_ghq_h256_gqa12_bf16, halo_rad_attn_decode_h256_gqa12_scratch, nullptr, nullptr, nullptr, nullptr, halo_fuse_attn_paged_gate_had_quant),

/* The TP4 leg of Flash-Next's sparse attention: the gqa12 rows' kernels at the ratio a four-rank
 * world hands a rank (see cAttnPrefillH256G6Bs4Fp8). `gqa` is per rank, so world 2 resolves only
 * the gqa12 rows and world 4 only these. */
ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_bs4_fp8kv", "attn_paged", "attn",
    D_0,
    D_35,
    D_10,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH256G6Bs4Fp8, halo_rad_attn_prefill_h256_gqa6_fp8, halo_rad_attn_prefill_h256_gqa6_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_bs4_bf16kv", "attn_paged", "attn",
    D_0,
    D_35,
    "bf16 query, bf16 kv cache, bf16 out",
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH256G6Bs4Bf16, halo_rad_attn_prefill_h256_gqa6_bf16, halo_rad_attn_prefill_h256_gqa6_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h256_gqa6_bs4_fp8kv", "attn_paged", "attn",
    D_1,
    D_24,
    D_5,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256G6Bs4Fp8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_gqa6_fp8, halo_rad_attn_decode_h256_gqa6_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h256_gqa6_bs4_bf16kv", "attn_paged", "attn",
    D_1,
    D_24,
    D_12,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256G6Bs4Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_gqa6_bf16, halo_rad_attn_decode_h256_gqa6_scratch, nullptr, nullptr, halo_shape_attn_paged),

/* The TP4 leg's sparse decode with the gate and quantiser in the merge, as the gqa12 pair above. */
ROW_DEV("attn_decode_gq_h256_gqa6_bs4_fp8kv", "attn_paged_gate_quant", "attn",
    D_4,
    "attn_decode_h256_gqa6_bs4_fp8kv's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, fp8-e4m3 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    HALO_PRIO_ATTN_DECODE, cAttnDecodeGqH256G6Bs4Fp8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_gq_h256_gqa6_fp8, halo_rad_attn_decode_h256_gqa6_scratch, nullptr, nullptr, halo_shape_attn_paged_gate_quant, nullptr, halo_fuse_attn_paged_gate_quant),

ROW_DEV("attn_decode_gq_h256_gqa6_bs4_bf16kv", "attn_paged_gate_quant", "attn",
    D_4,
    "attn_decode_h256_gqa6_bs4_bf16kv's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, bf16 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    HALO_PRIO_ATTN_DECODE, cAttnDecodeGqH256G6Bs4Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_gq_h256_gqa6_bf16, halo_rad_attn_decode_h256_gqa6_scratch, nullptr, nullptr, halo_shape_attn_paged_gate_quant, nullptr, halo_fuse_attn_paged_gate_quant),

ROW_DEV("attn_decode_ghq_h256_gqa6_bs4_bf16kv", "attn_paged_gate_had_quant", "attn",
    D_18,
    "attn_decode_gq_h256_gqa6_bs4_bf16kv's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, bf16 kv cache, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    HALO_PRIO_ATTN_DECODE, cAttnDecodeGqH256G6Bs4Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_ghq_h256_gqa6_bf16, halo_rad_attn_decode_h256_gqa6_scratch, nullptr, nullptr, nullptr, nullptr, halo_fuse_attn_paged_gate_had_quant),

/* The fp8_v4 and k6_v4 caches on Flash-Next's QSA layers: gqa12 at one and two ranks, gqa6 with
 * 4-token pages at four. A token's row is 400 bytes (E4M3 K, int4 V, f16 group scales) or 352
 * (int6 K, int4 V); the layouts are RAD_KVQ_*'s (abi/rad_builder.h). */
ROW_DEV_NOTUNE("attn_prefill_h256_gqa12_fp8v4", "attn_paged", "attn",
    D_0,
    D_32,
    D_40,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH256G12Fp8v4, halo_rad_attn_prefill_h256_gqa12_fp8v4, halo_rad_attn_prefill_h256_gqa12_fp8v4_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h256_gqa12_fp8v4", "attn_paged", "attn",
    D_1,
    D_23,
    D_31,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256G12Fp8v4, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_gqa12_fp8v4, halo_rad_attn_decode_h256_gqa12_fp8v4_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_gq_h256_gqa12_fp8v4", "attn_paged_gate_quant", "attn",
    D_4,
    "attn_decode_h256_gqa12_fp8v4's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, fp8_v4 kv cache (E4M3 K, int4 V in groups of 32 with f16 scales), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    HALO_PRIO_ATTN_DECODE, cAttnDecodeGqH256G12Fp8v4, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_gq_h256_gqa12_fp8v4, halo_rad_attn_decode_h256_gqa12_fp8v4_scratch, nullptr, nullptr, nullptr, nullptr, halo_fuse_attn_paged_gate_quant),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa12_k6v4", "attn_paged", "attn",
    D_0,
    D_32,
    D_38,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH256G12K6v4, halo_rad_attn_prefill_h256_gqa12_k6v4, halo_rad_attn_prefill_h256_gqa12_k6v4_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h256_gqa12_k6v4", "attn_paged", "attn",
    D_1,
    D_23,
    D_29,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256G12K6v4, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_gqa12_k6v4, halo_rad_attn_decode_h256_gqa12_k6v4_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_gq_h256_gqa12_k6v4", "attn_paged_gate_quant", "attn",
    D_4,
    "attn_decode_h256_gqa12_k6v4's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, k6_v4 kv cache (int6 K, int4 V, each in groups of 32 with f16 scales), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    HALO_PRIO_ATTN_DECODE, cAttnDecodeGqH256G12K6v4, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_gq_h256_gqa12_k6v4, halo_rad_attn_decode_h256_gqa12_k6v4_scratch, nullptr, nullptr, nullptr, nullptr, halo_fuse_attn_paged_gate_quant),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_bs4_fp8v4", "attn_paged", "attn",
    D_0,
    D_35,
    D_40,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH256G6Bs4Fp8v4, halo_rad_attn_prefill_h256_gqa6_fp8v4, halo_rad_attn_prefill_h256_gqa6_fp8v4_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h256_gqa6_bs4_fp8v4", "attn_paged", "attn",
    D_1,
    D_24,
    D_31,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256G6Bs4Fp8v4, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_gqa6_fp8v4, halo_rad_attn_decode_h256_gqa6_fp8v4_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_gq_h256_gqa6_bs4_fp8v4", "attn_paged_gate_quant", "attn",
    D_4,
    "attn_decode_h256_gqa6_bs4_fp8v4's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, fp8_v4 kv cache (E4M3 K, int4 V in groups of 32 with f16 scales), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    HALO_PRIO_ATTN_DECODE, cAttnDecodeGqH256G6Bs4Fp8v4, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_gq_h256_gqa6_fp8v4, halo_rad_attn_decode_h256_gqa6_fp8v4_scratch, nullptr, nullptr, nullptr, nullptr, halo_fuse_attn_paged_gate_quant),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_bs4_k6v4", "attn_paged", "attn",
    D_0,
    D_35,
    D_38,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH256G6Bs4K6v4, halo_rad_attn_prefill_h256_gqa6_k6v4, halo_rad_attn_prefill_h256_gqa6_k6v4_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h256_gqa6_bs4_k6v4", "attn_paged", "attn",
    D_1,
    D_24,
    D_29,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256G6Bs4K6v4, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_gqa6_k6v4, halo_rad_attn_decode_h256_gqa6_k6v4_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_gq_h256_gqa6_bs4_k6v4", "attn_paged_gate_quant", "attn",
    D_4,
    "attn_decode_h256_gqa6_bs4_k6v4's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, k6_v4 kv cache (int6 K, int4 V, each in groups of 32 with f16 scales), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    HALO_PRIO_ATTN_DECODE, cAttnDecodeGqH256G6Bs4K6v4, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_gq_h256_gqa6_k6v4, halo_rad_attn_decode_h256_gqa6_k6v4_scratch, nullptr, nullptr, nullptr, nullptr, halo_fuse_attn_paged_gate_quant),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa12_i8", "attn_paged", "attn",
    D_0,
    D_32,
    D_3,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH256G12I8, halo_rad_attn_prefill_h256_gqa12_i8, halo_rad_attn_prefill_h256_gqa12_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h256_gqa12_i8", "attn_paged", "attn",
    D_1,
    D_23,
    D_2,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256G12I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_gqa12_i8, halo_rad_attn_decode_h256_gqa12_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_gq_h256_gqa12_i8", "attn_paged_gate_quant", "attn",
    D_4,
    "attn_decode_h256_gqa12_i8's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    D_22,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeGqH256G12I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_gq_h256_gqa12_i8, halo_rad_attn_decode_h256_gqa12_i8_scratch, nullptr, nullptr, nullptr, nullptr, halo_fuse_attn_paged_gate_quant),

ROW_DEV("attn_decode_ghq_h256_gqa12_i8", "attn_paged_gate_had_quant", "attn",
    D_18,
    "attn_decode_gq_h256_gqa12_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    D_17,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeGqH256G12I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_ghq_h256_gqa12_i8, halo_rad_attn_decode_h256_gqa12_i8_scratch, nullptr, nullptr, nullptr, nullptr, halo_fuse_attn_paged_gate_had_quant),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa6_bs4_i8", "attn_paged", "attn",
    D_0,
    D_35,
    D_3,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH256G6Bs4I8, halo_rad_attn_prefill_h256_gqa6_i8, halo_rad_attn_prefill_h256_gqa6_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h256_gqa6_bs4_i8", "attn_paged", "attn",
    D_1,
    D_24,
    D_2,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256G6Bs4I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_gqa6_i8, halo_rad_attn_decode_h256_gqa6_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_gq_h256_gqa6_bs4_i8", "attn_paged_gate_quant", "attn",
    D_4,
    "attn_decode_h256_gqa6_bs4_i8's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    D_22,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeGqH256G6Bs4I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_gq_h256_gqa6_i8, halo_rad_attn_decode_h256_gqa6_i8_scratch, nullptr, nullptr, nullptr, nullptr, halo_fuse_attn_paged_gate_quant),

ROW_DEV("attn_decode_ghq_h256_gqa6_bs4_i8", "attn_paged_gate_had_quant", "attn",
    D_18,
    "attn_decode_gq_h256_gqa6_bs4_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    D_17,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeGqH256G6Bs4I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_ghq_h256_gqa6_i8, halo_rad_attn_decode_h256_gqa6_i8_scratch, nullptr, nullptr, nullptr, nullptr, halo_fuse_attn_paged_gate_had_quant),

/* Qwen4-35B-A3B's QSA layers: gqa 8 with 4-token pages (halo_attn_paged_h256_gqa8_bs4.hip), the
 * bf16 and int8 caches, plain and with the gate and quantiser in the merge. */
ROW_DEV_NOTUNE("attn_prefill_h256_gqa8_bs4_bf16kv", "attn_paged", "attn",
    D_0,
    "head_dim 256, 8 queries per kv head, paged block 4, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH256G8Bs4Bf16, halo_rad_attn_prefill_h256_gqa8_bs4_bf16, halo_rad_attn_prefill_h256_gqa8_bs4_scratch, nullptr, nullptr, halo_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT),

ROW_DEV("attn_decode_h256_gqa8_bs4_bf16kv", "attn_paged", "attn",
    D_1,
    "head_dim 256, 8 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
    D_12,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256G8Bs4Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_gqa8_bs4_bf16, halo_rad_attn_decode_h256_gqa8_bs4_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_gq_h256_gqa8_bs4_bf16kv", "attn_paged_gate_quant", "attn",
    D_4,
    "attn_decode_h256_gqa8_bs4_bf16kv's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, bf16 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
    HALO_PRIO_ATTN_DECODE, cAttnDecodeGqH256G8Bs4Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_gq_h256_gqa8_bs4_bf16, halo_rad_attn_decode_h256_gqa8_bs4_scratch, nullptr, nullptr, halo_shape_attn_paged_gate_quant, nullptr, halo_fuse_attn_paged_gate_quant),

ROW_DEV("attn_decode_ghq_h256_gqa8_bs4_bf16kv", "attn_paged_gate_had_quant", "attn",
    D_18,
    "attn_decode_gq_h256_gqa8_bs4_bf16kv's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    "bf16 query, bf16 kv cache, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
    HALO_PRIO_ATTN_DECODE, cAttnDecodeGqH256G8Bs4Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_ghq_h256_gqa8_bs4_bf16, halo_rad_attn_decode_h256_gqa8_bs4_scratch, nullptr, nullptr, nullptr, nullptr, halo_fuse_attn_paged_gate_had_quant),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa8_bs4_i8", "attn_paged", "attn",
    D_0,
    "head_dim 256, 8 queries per kv head, paged block 4, varlen",
    D_3,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH256G8Bs4I8, halo_rad_attn_prefill_h256_gqa8_bs4_i8, halo_rad_attn_prefill_h256_gqa8_bs4_i8_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT),

ROW_DEV("attn_decode_h256_gqa8_bs4_i8", "attn_paged", "attn",
    D_1,
    "head_dim 256, 8 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
    D_2,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256G8Bs4I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_gqa8_bs4_i8, halo_rad_attn_decode_h256_gqa8_bs4_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_gq_h256_gqa8_bs4_i8", "attn_paged_gate_quant", "attn",
    D_4,
    "attn_decode_h256_gqa8_bs4_i8's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    D_22,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeGqH256G8Bs4I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_gq_h256_gqa8_bs4_i8, halo_rad_attn_decode_h256_gqa8_bs4_i8_scratch, nullptr, nullptr, nullptr, nullptr, halo_fuse_attn_paged_gate_quant),

ROW_DEV("attn_decode_ghq_h256_gqa8_bs4_i8", "attn_paged_gate_had_quant", "attn",
    D_18,
    "attn_decode_gq_h256_gqa8_bs4_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    D_17,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeGqH256G8Bs4I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_ghq_h256_gqa8_bs4_i8, halo_rad_attn_decode_h256_gqa8_bs4_i8_scratch, nullptr, nullptr, nullptr, nullptr, halo_fuse_attn_paged_gate_had_quant),

ROW_DEV_NOTUNE("attn_prefill_h256_gqa8_i8", "attn_paged", "attn",
    D_0,
    D_52,
    D_3,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH256G8I8, halo_rad_attn_prefill_h256_gqa8_i8, halo_rad_attn_prefill_h256_gqa8_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h256_gqa8_i8", "attn_paged", "attn",
    D_1,
    D_45,
    D_2,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH256G8I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h256_gqa8_i8, halo_rad_attn_decode_h256_gqa8_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_gq_h256_gqa8_i8", "attn_paged_gate_quant", "attn",
    D_4,
    "attn_decode_h256_gqa8_i8's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    D_22,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeGqH256G8I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_gq_h256_gqa8_i8, halo_rad_attn_decode_h256_gqa8_i8_scratch, nullptr, nullptr, nullptr, nullptr, halo_fuse_attn_paged_gate_quant),

ROW_DEV("attn_decode_ghq_h256_gqa8_i8", "attn_paged_gate_had_quant", "attn",
    D_18,
    "attn_decode_gq_h256_gqa8_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
    D_17,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeGqH256G8I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_ghq_h256_gqa8_i8, halo_rad_attn_decode_h256_gqa8_i8_scratch, nullptr, nullptr, nullptr, nullptr, halo_fuse_attn_paged_gate_had_quant),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa8_fp8kv", "attn_paged", "attn",
    D_0,
    D_54,
    D_10,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH128G8Fp8, halo_rad_attn_prefill_h128_gqa8_fp8, halo_rad_attn_prefill_h128_gqa8_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa8_bf16kv", "attn_paged", "attn",
    D_0,
    D_54,
    "bf16 query, bf16 kv cache, bf16 out",
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH128G8Bf16, halo_rad_attn_prefill_h128_gqa8_bf16, halo_rad_attn_prefill_h128_gqa8_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h128_gqa8_fp8kv", "attn_paged", "attn",
    D_1,
    D_47,
    D_5,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH128G8Fp8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h128_gqa8_fp8, halo_rad_attn_decode_h128_gqa8_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h128_gqa8_bf16kv", "attn_paged", "attn",
    D_1,
    D_47,
    D_12,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH128G8Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h128_gqa8_bf16, halo_rad_attn_decode_h128_gqa8_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa8_i8", "attn_paged", "attn",
    D_0,
    D_54,
    D_3,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH128G8I8, halo_rad_attn_prefill_h128_gqa8_i8, halo_rad_attn_prefill_h128_gqa8_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h128_gqa8_i8", "attn_paged", "attn",
    D_1,
    D_47,
    D_2,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH128G8I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h128_gqa8_i8, halo_rad_attn_decode_h128_gqa8_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa7_i8", "attn_paged", "attn",
    D_0,
    "head_dim 128, 7 queries per kv head, paged block 16, varlen",
    D_3,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH128G7I8, halo_rad_attn_prefill_h128_gqa7_i8, halo_rad_attn_prefill_h128_gqa7_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa7_bf16kv", "attn_paged", "attn",
    D_0,
    "head_dim 128, 7 queries per kv head, paged block 16, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH128G7Bf16, halo_rad_attn_prefill_h128_gqa7_bf16, halo_rad_attn_prefill_h128_gqa7_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h128_gqa7_i8", "attn_paged", "attn",
    D_1,
    "head_dim 128, 7 queries per kv head, paged block 16, q_len*gqa <= 63, no window",
    D_2,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH128G7I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h128_gqa7_i8, halo_rad_attn_decode_h128_gqa7_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h128_gqa7_bf16kv", "attn_paged", "attn",
    D_1,
    "head_dim 128, 7 queries per kv head, paged block 16, q_len*gqa <= 63, no window",
    D_12,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH128G7Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h128_gqa7_bf16, halo_rad_attn_decode_h128_gqa7_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa2_fp8kv", "attn_paged", "attn",
    D_0,
    D_55,
    D_10,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH128G2Fp8, halo_rad_attn_prefill_h128_gqa2_fp8, halo_rad_attn_prefill_h128_gqa2_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa2_i8", "attn_paged", "attn",
    D_0,
    D_55,
    D_3,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH128G2I8, halo_rad_attn_prefill_h128_gqa2_i8, halo_rad_attn_prefill_h128_gqa2_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa2_bf16kv", "attn_paged", "attn",
    D_0,
    D_55,
    "bf16 query, bf16 kv cache, bf16 out",
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH128G2Bf16, halo_rad_attn_prefill_h128_gqa2_bf16, halo_rad_attn_prefill_h128_gqa2_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h128_gqa2_fp8kv", "attn_paged", "attn",
    D_13,
    D_48,
    D_5,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH128G2Fp8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h128_gqa2_fp8, halo_rad_attn_decode_h128_gqa2_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h128_gqa2_i8", "attn_paged", "attn",
    D_13,
    D_48,
    D_2,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH128G2I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h128_gqa2_i8, halo_rad_attn_decode_h128_gqa2_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h128_gqa2_bf16kv", "attn_paged", "attn",
    D_13,
    D_48,
    D_12,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH128G2Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h128_gqa2_bf16, halo_rad_attn_decode_h128_gqa2_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa16_i8", "attn_paged", "attn",
    D_0,
    "head_dim 128, 16 queries per kv head, paged block 16, varlen",
    D_3,
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH128G16I8, halo_rad_attn_prefill_h128_gqa16_i8, halo_rad_attn_prefill_h128_gqa16_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("attn_prefill_h128_gqa16_bf16kv", "attn_paged", "attn",
    D_0,
    "head_dim 128, 16 queries per kv head, paged block 16, varlen",
    "bf16 query, bf16 kv cache, bf16 out",
    HALO_PRIO_ATTN_PREFILL, cAttnPrefillH128G16Bf16, halo_rad_attn_prefill_h128_gqa16_bf16, halo_rad_attn_prefill_h128_gqa16_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV("attn_decode_h128_gqa16_i8", "attn_paged", "attn",
    D_13,
    "head_dim 128, 16 queries per kv head, paged block 16, q_len*gqa <= 128, no window",
    D_2,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH128G16I8, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h128_gqa16_i8, halo_rad_attn_decode_h128_gqa16_i8_scratch, nullptr, nullptr, nullptr),

ROW_DEV("attn_decode_h128_gqa16_bf16kv", "attn_paged", "attn",
    D_13,
    "head_dim 128, 16 queries per kv head, paged block 16, q_len*gqa <= 128, no window",
    D_12,
    HALO_PRIO_ATTN_DECODE, cAttnDecodeH128G16Bf16, ROW(tAttnSplit), nullptr, nullptr, nullptr, halo_rad_attn_decode_h128_gqa16_bf16, halo_rad_attn_decode_h128_gqa16_scratch, nullptr, nullptr, halo_shape_attn_paged),

ROW_DEV_NOTUNE("attn_vit_h72_bf16", "attn_dense", "attn",
    "dense non-causal vision-encoder attention, varlen over images / windows",
    "head_dim 72 native (no padding to 128), multi-head (no GQA), contiguous q/k/v/o, one cu_seqlens segment per image",
    D_11,
    HALO_PRIO_ONLY, cAttnVit, halo_rad_attn_vit),

ROW_DEV_NOTUNE("sam_attn_bf16", "sam_attn", "attn",
    "Unlimited-OCR's SAM tower attention: windowed tiles with a decomposed relative-position term",
    "head_dim 64; any grid, window and segment count (a segment is one grid_h*grid_w); q/k/v/out at their own row pitch (column slices of one fused projection); rel_pos tables of any row count >= 1 (a table that is not 2*tile-1 rows is linear-resampled on read)",
    "bf16 query / key / value / out and rel_pos tables, i32 cu_seqlens, fp32 accumulate",
    HALO_PRIO_ONLY, cSamAttn, halo_rad_sam_attn),

ROW_DEV_NOTUNE("attn_dense_h64_bf16", "attn_dense", "attn",
    D_14,
    "head_dim 64, multi-head (no GQA), q/k/v/o at their own token pitches (column slices of a fused projection allowed)",
    D_11,
    HALO_PRIO_ONLY, cAttnDenseH64, halo_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h80_bf16", "attn_dense", "attn",
    D_14,
    "head_dim 80, multi-head (no GQA), q/k/v/o at their own token pitches (column slices of a fused projection allowed)",
    D_11,
    HALO_PRIO_ONLY, cAttnDenseH80, halo_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h96_bf16", "attn_dense", "attn",
    D_14,
    "head_dim 96, multi-head (no GQA), q/k/v/o at their own token pitches (column slices of a fused projection allowed)",
    D_11,
    HALO_PRIO_ONLY, cAttnDenseH96, halo_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h160_bf16", "attn_dense", "attn",
    D_14,
    "head_dim 160, multi-head (no GQA), q/k/v/o at their own token pitches (column slices of a fused projection allowed)",
    D_11,
    HALO_PRIO_ONLY, cAttnDenseH160, halo_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h256_bf16", "attn_dense", "attn",
    D_14,
    "head_dim 256, multi-head (no GQA), q/k/v/o at their own token pitches (column slices of a fused projection allowed), sequences past the small kernel's 32-row LDS bound",
    D_11,
    HALO_PRIO_ONLY, cAttnDenseH256G1, halo_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h256_gqa2_bf16", "attn_dense", "attn",
    D_8,
    "head_dim 256, two query heads a KV head in one workgroup, the key range cut to the window",
    D_11,
    HALO_PRIO_ONLY, cAttnDenseH256G2, halo_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h256_gqa4_bf16", "attn_dense", "attn",
    D_8,
    "head_dim 256, four query heads a KV head in one workgroup, the key range cut to the window",
    D_11,
    HALO_PRIO_ONLY, cAttnDenseH256G4, halo_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h256_gqa8_bf16", "attn_dense", "attn",
    D_8,
    "head_dim 256, eight query heads a KV head in one workgroup (a multiple of eight as several), the key range cut to the window",
    D_11,
    HALO_PRIO_ONLY, cAttnDenseH256G8, halo_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h512_gqa2_bf16", "attn_dense", "attn",
    D_8,
    "head_dim 512 split across two waves, two query heads a KV head in one workgroup",
    D_11,
    HALO_PRIO_ONLY, cAttnDenseH512G2, halo_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h512_gqa4_bf16", "attn_dense", "attn",
    D_8,
    "head_dim 512 split across two waves, four query heads a KV head in one workgroup",
    D_11,
    HALO_PRIO_ONLY, cAttnDenseH512G4, halo_rad_attn_dense),

ROW_DEV_NOTUNE("attn_dense_h512_gqa8_bf16", "attn_dense", "attn",
    D_8,
    "head_dim 512 split across two waves, eight query heads a KV head in one workgroup (a multiple of eight as several workgroups)",
    D_11,
    HALO_PRIO_ONLY, cAttnDenseH512G8, halo_rad_attn_dense),

/* -------------------------------------------------------------------------- gated delta net */
ROW_DEV_NOTUNE("gdn_chunk_scan_k128_v128_c64_bf16", "gdn_chunk_scan", "gdn",
    "gated delta net chunked scan: WY recompute, state recurrence and output in one kernel",
    "head_k 128, head_v 128, chunk 64, varlen, state resident in WMMA accumulators",
    "bf16 q/k/v/A, fp32 gate/beta, bf16 out; the state cache is f32 or f16",
    HALO_PRIO_ONLY, cGdnChunkScan, halo_rad_gdn_chunk_scan),

ROW_DEV_NOTUNE("gdp_update_k128_bf16", "gdp_update", "gdn",
    "gated DeltaProduct a token at a time: decay once, householder delta steps, one read; one wave a 32-row state slice in registers",
    "head_k 128, head_v a multiple of 32 up to 128, householder 1..4, prefill and verify (one state a candidate)",
    "bf16 q/k/v/a/b and out, f32 A_log/dt_bias, f32 state, f32 arithmetic",
    HALO_PRIO_ONLY, cGdpUpdate, halo_rad_gdp_update),

ROW_DEV_NOTUNE("gdp_chunk_k128_c64_bf16", "gdp_chunk", "gdn",
    "gated DeltaProduct prefill in the chunked WY form: a parallel preamble (Gram on WMMA, (I + A)^-1 and the block's output and state weights in f32, into scratch), then the sequential scan (state products on WMMA, the weights applied in f32); without scratch, one fused kernel",
    "head_k 128, head_v a multiple of 32 up to 128, householder 2..4, blocks of 64 steps (any `chunk` is served), varlen",
    "bf16 q/k/v/a/b and out, f32 A_log/dt_bias, f32 state; the state's WMMA products as bf16 hi + lo pairs, the split form's weights too (three products a k step); scratch about 1 KB a (token, head) at householder 3, 52 MB at 24 heads and 2048 tokens",
    HALO_PRIO_ONLY, cGdpChunk, halo_rad_gdp_chunk, halo_rad_gdp_chunk_scratch),

ROW_DEV_NOTUNE("gdn_kkt_solve_k128_c64_bf16", "gdn_kkt_solve", "gdn",
    "gdn chunk preamble: A = (I + strict_lower(diag(beta) K K^T e^dg))^-1, gram never in HBM",
    "head_k 128, chunk 64, 1, 2, 3, 4, 6 or 8 v heads a k head, varlen; one gram per k head, applied to every v head of the group",
    "bf16 k and A out, fp32 beta / gate / gram / inverse",
    HALO_PRIO_ONLY, cGdnKktSolve, halo_rad_gdn_kkt_solve),

/* Unvalidated: the DPP row_xmask exchanges here replace 408 ds_bpermute, several inside the token
 * loop on the dependency chain, and are not measured or correctness-gated. */
ROW_DEV_NOTUNE("gdn_recurrent_update_k128_v128_bf16_fp32state", "gdn_recurrent_update", "gdn",
    "gdn decode recurrent update: gating, qk l2norm, delta-rule state update, gated rms norm and output [UNVALIDATED: DPP row_xmask rewrite never correctness-gated]",
    "head_k 128, head_v 128, paged state, one state written per candidate token",
    "bf16 q/k/v and out, fp32 a,b; the state cache is f32 or f16 and the operand says which",
    HALO_PRIO_ONLY, cGdnRecurrentUpdate, halo_rad_gdn_recurrent_update),

ROW_DEV_NOTUNE("gdn_conv_recurrent_update_k128_v128_bf16", "gdn_conv_recurrent_update", "gdn",
    "gdn decode: the recurrent update with gdn_conv_update folded into its prologue -- each workgroup convolves its key head's q and k and its value head's v into LDS, and the last workgroup of a key head to arrive rewrites that head's conv state",
    "head_k/head_v 128, conv width 4, a sequence's window at most 8 tokens, the fused row norm",
    "bf16 x / conv weights / conv state / a,b / out; the state cache is f32 or f16. Byte-identical to gdn_conv_update followed by gdn_recurrent_update",
    HALO_PRIO_ONLY, cGdnConvRecurrentUpdate, halo_rad_gdn_conv_recurrent_update, nullptr, nullptr, nullptr, nullptr, nullptr, halo_fuse_gdn_conv_recurrent_update),

ROW_DEV_NOTUNE("gdn_conv_recurrent_update_had_k128_v128_bf16", "gdn_conv_recurrent_update_had", "gdn",
    "gdn_conv_recurrent_update_k128_v128_bf16 followed by had_quant_act_i8g over its bf16 `o`, two launches behind one op (libr4d folds the quantiser into the update's epilogue)",
    "as gdn_conv_recurrent_update_k128_v128_bf16; int8 codes at group 128, or 256 for IQ8R's (one scale per two value heads, had_quant_act_iq8r's)",
    "as gdn_conv_recurrent_update_k128_v128_bf16, the codes had_quant_act_i8g's over `o`: the pair's bytes by construction",
    HALO_PRIO_ONLY, cGdnConvRecurrentUpdate, halo_rad_gdn_conv_recurrent_update_had),


/* ---------------------------------------------------------------- the gated residual --------
 * halo_hc_bf16.hip. Three rows; the read is two launches behind one entry point, because `x`
 * depends on every column of the low-rank waist and the kernel boundary is the grid-wide
 * barrier. */
ROW_DEV_NOTUNE("hc_enter_bf16", "hc_enter", "norm",
    "hc identical copies of x into the wide residual stream",
    "any M, any n, hc 2..8",
    "bf16 in and out",
    HALO_PRIO_ONLY, cHcPlain, halo_rad_hc_enter, nullptr, nullptr, nullptr, halo_shape_hc_enter),

ROW_DEV_NOTUNE("hc_write_bf16", "hc_write", "norm",
    "h[s] += inj[s] * y, in place on the unnormed stream",
    "any M, any n, hc 2..8",
    "bf16 throughout",
    HALO_PRIO_ONLY, cHcPlain, halo_rad_hc_write, nullptr, nullptr, nullptr, halo_shape_hc_write),

ROW_DEV_NOTUNE("hc_project_bf16", "hc_project", "norm",
    "control vector: project (on > 0) or add (on < 0) over hc streams",
    "any M, any n, hc 1..8",
    "bf16 stream, f32 direction, i32 switch",
    HALO_PRIO_ONLY, cHcProject, halo_rad_hc_project, nullptr, nullptr, nullptr, halo_shape_hc_project, nullptr, nullptr, RAD_KERNEL_CAP_CVEC_ROW_OFFSET | RAD_KERNEL_CAP_CVEC_ADD),

ROW_DEV_NOTUNE("mtp_enter_bf16", "mtp_enter", "norm",
    "MTP head entry: two norms, a per-sub-stream fc and one broadcast fc",
    "any M, n 128..5734, hc 2..4",
    "bf16 activations and fc, f32 gains",
    HALO_PRIO_ONLY, cMtpEnter, halo_rad_mtp_enter, halo_rad_mtp_enter_scratch, nullptr, nullptr, halo_shape_mtp_enter),

ROW_DEV_NOTUNE("mtp_enter_e4m3", "mtp_enter", "norm",
    "the MTP head's entry with fc_hidden and fc_embedding stored as E4M3 rows: half the bytes of the two square matrices every draft round reads",
    "any M, n a multiple of 128 up to 5734, hc 2..4",
    "bf16 activations, E4M3 fc rows with f32 128-column group scales in each row's tail, f32 gains",
    HALO_PRIO_ONLY, cMtpEnterE4m3, halo_rad_mtp_enter, halo_rad_mtp_enter_scratch, halo_rad_layout_mtp_e4m3, halo_rad_relayout_mtp_e4m3, halo_shape_mtp_enter, halo_rad_unrelayout_mtp_e4m3),

ROW_DEV_NOTUNE("hc_read_bf16", "hc_read", "norm",
    "grouped rmsnorm, the low-rank read gate, the stream mean, the per-branch write gains and the fp8 twin of the block input -- in two launches",
    "any M; n a multiple of 128 and at most 7552; hc 2..4; any lowrank; group 0 or 128",
    "bf16 stream and mixing matrices, f32 gain, bf16 out, E4M3 + f32 scale for the optional twin",
    HALO_PRIO_ONLY, cHcRead, halo_rad_hc_read, halo_rad_hc_read_scratch, nullptr, nullptr, halo_shape_hc_read),

ROW_DEV_NOTUNE("hc_read_e4m3", "hc_read", "norm",
    "hc_read with the two mixing matrices stored as E4M3 rows -- half their bytes, the largest weight stream a decode step reads after the experts -- in the same two launches",
    "any M; n a multiple of 512 and at most 7552; hc 2..4; lowrank a multiple of 64 up to 512; group 0 or 128",
    "bf16 stream, E4M3 mixing matrices with f32 scales in each row (128-column groups for mix_down, a quarter row for mix_up), f32 gain, bf16 out, E4M3 + f32 scale for the twin",
    HALO_PRIO_ONLY, cHcReadE4m3, halo_rad_hc_read, halo_rad_hc_read_scratch, halo_rad_layout_hc_e4m3, halo_rad_relayout_hc_e4m3, halo_shape_hc_read, halo_rad_unrelayout_hc_e4m3),

ROW_DEV_NOTUNE("hc_write_read_bf16", "hc_write_read", "norm",
    "the previous connection's hc_write folded into hc_read_bf16's norm launch: one launch fewer a connection at decode",
    "any M; n a multiple of 128 and at most 7552; hc 2..4; any lowrank; group 0 or 128",
    "as hc_read_bf16, plus bf16 inj_prev",
    HALO_PRIO_ONLY, cHcRead, halo_rad_hc_write_read, halo_rad_hc_read_scratch, nullptr, nullptr, halo_shape_hc_write_read),

ROW_DEV_NOTUNE("hc_write_read_e4m3", "hc_write_read", "norm",
    "the previous connection's hc_write folded into hc_read_e4m3's norm launch: one launch fewer a connection at decode",
    "any M; n a multiple of 512 and at most 7552; hc 2..4; lowrank a multiple of 64 up to 512; group 0 or 128",
    "as hc_read_e4m3, plus bf16 inj_prev",
    HALO_PRIO_ONLY, cHcReadE4m3, halo_rad_hc_write_read, halo_rad_hc_read_scratch, halo_rad_layout_hc_e4m3, halo_rad_relayout_hc_e4m3, halo_shape_hc_write_read, halo_rad_unrelayout_hc_e4m3),


/* ---------------------------------------------------------------------------- all-reduce ----
 * The two-shot rows outrank the one-shots (see the all-reduce constraints above). */
ROW_DEV("ar_twoshot_3rank_exact", "all_reduce", "ar",
    D_34,
    "exactly 3 ranks, all peer-accessible; messages above "
  HALO_XSTR(HALO_AR_WIDE_ONESHOT_MAX_ELEMS) " elements, two hops; shards as even as the word count "
  "allows (the first words % 3 take one more); shares the wide family's flag/seq/scratch set; in "
  "place; cudagraph-safe",
    "bf16 / fp16 / fp32 payload, fp32 accumulate in ascending rank order, bit-identical across ranks and to ar_oneshot_3rank_exact",
    HALO_PRIO_AR_TWOSHOT, cArTsExact3, ROW(tAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_twoshot_3rank_exact, nullptr, nullptr, nullptr, halo_shape_all_reduce),

ROW_DEV("ar_twoshot_4rank_exact", "all_reduce", "ar",
    D_34,
    "exactly 4 ranks, all peer-accessible; messages above "
  HALO_XSTR(HALO_AR_WIDE_ONESHOT_MAX_ELEMS) " elements, two hops; shares the wide family's "
  "flag/seq/scratch set; message must shard evenly over the ranks; in place; cudagraph-safe",
    D_19,
    HALO_PRIO_AR_TWOSHOT, cArTsExact4, ROW(tAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_twoshot_4rank_exact, nullptr, nullptr, nullptr, halo_shape_all_reduce),

/* The row above at `overlap` 1: the same entry point and the same arithmetic, a narrow launch
 * that leaves the CUs to the compute running beside it (tArTs4Lane). */
ROW_DEV("ar_twoshot_4rank_exact_lane", "all_reduce", "ar",
    "all-reduce (sum), reduce-scatter + all-gather over P2P IPC scratch; narrow launch beside compute",
    "exactly 4 ranks, all peer-accessible, overlap 1; messages above "
  HALO_XSTR(HALO_AR_WIDE_ONESHOT_MAX_ELEMS) " elements; message must shard evenly over the ranks; "
  "in place; cudagraph-safe",
    "bf16 / fp16 / fp32 payload, fp32 accumulate in ascending rank order, bit-identical across ranks and to the wide row",
    HALO_PRIO_AR_TWOSHOT + 1, cArTsExact4Lane, ROW(tArTs4Lane), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_twoshot_4rank_exact, nullptr, nullptr, nullptr, halo_shape_all_reduce),

ROW_DEV("ar_twoshot_8rank_exact", "all_reduce", "ar",
    D_34,
    "exactly 8 ranks, all peer-accessible; messages above "
  HALO_XSTR(HALO_AR_8RANK_ONESHOT_MAX_ELEMS) " elements, two hops; shares the wide family's "
  "flag/seq/scratch set; message must shard evenly over the ranks; in place; cudagraph-safe",
    D_19,
    HALO_PRIO_AR_TWOSHOT, cArTsExact8, ROW(tAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_twoshot_8rank_exact, nullptr, nullptr, nullptr, halo_shape_all_reduce),

ROW_DEV("ar_gather_2rank", "all_gather", "ar",
    "all-gather, one-shot push over P2P IPC scratch, per-block flag handshake",
    "exactly 2 ranks, peer-accessible; y is [2 * numel] with rank r's input at r * numel; scratch sized by the full message; cudagraph-safe",
    D_15,
    HALO_PRIO_AR_ONESHOT, cArGather2, ROW(tAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_gather_2rank, nullptr, nullptr, nullptr, halo_shape_all_gather),

ROW_DEV("ar_gather_4rank", "all_gather", "ar",
    "all-gather, one-shot push over P2P IPC scratch, per-block handshake",
    "exactly 4 ranks, all peer-accessible; y is [4 * numel] with rank r's input at r * numel; one scratch slot per (parity, source rank); shares the wide family's flag/seq/scratch set; cudagraph-safe",
    D_15,
    HALO_PRIO_AR_ONESHOT, cArGather4, ROW(tAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_gather_4rank, nullptr, nullptr, nullptr, halo_shape_all_gather),

ROW_DEV("ar_gather_8rank", "all_gather", "ar",
    "all-gather, one-shot push over P2P IPC scratch, per-block handshake",
    "exactly 8 ranks, all peer-accessible; y is [8 * numel] with rank r's input at r * numel; one scratch slot per (parity, source rank); shares the wide family's flag/seq/scratch set; cudagraph-safe",
    D_15,
    HALO_PRIO_AR_ONESHOT, cArGather8, ROW(tAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_gather_8rank, nullptr, nullptr, nullptr, halo_shape_all_gather),

ROW_DEV("ar_oneshot_2rank_exact", "all_reduce", "ar",
    "all-reduce (sum), one-shot push over P2P IPC scratch",
    "exactly 2 ranks, peer-accessible; scratch sized by the full message; cudagraph-safe",
    "bf16 / fp16 / fp32 payload, fp32 accumulate, bit-identical across ranks",
    HALO_PRIO_AR_ONESHOT, cArExact, ROW(tAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_oneshot_2rank_exact, nullptr, nullptr, nullptr, halo_shape_all_reduce),

ROW_DEV("ar_oneshot_2rank_wht6", "all_reduce", "ar",
    "all-reduce (sum) with a Walsh-Hadamard-rotated 6-bit wire payload -- lossy",
    "exactly 2 ranks, peer-accessible; groups of 64 elements; cudagraph-safe",
    "bf16 / fp16 payload, 6 bits + bf16 scale per group on the wire, fp32 accumulate",
    HALO_PRIO_AR_ONESHOT, cArWht6, ROW(tAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_oneshot_2rank_wht6, nullptr, nullptr, nullptr, halo_shape_all_reduce),

/* The two above at `overlap` 1: same entry points and arithmetic, with a launch that leaves the
 * CUs to the compute running beside it (tArLane). */
ROW_DEV("ar_oneshot_2rank_exact_lane", "all_reduce", "ar",
    "all-reduce (sum), one-shot push over P2P IPC scratch, narrow launch beside compute",
    "exactly 2 ranks, peer-accessible, overlap 1; scratch sized by the full message; cudagraph-safe",
    "bf16 / fp16 / fp32 payload, fp32 accumulate, bit-identical across ranks and to the wide row",
    HALO_PRIO_AR_ONESHOT + 1, cArExactLane, ROW(tArLane), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_oneshot_2rank_exact, nullptr, nullptr, nullptr, halo_shape_all_reduce),

ROW_DEV("ar_oneshot_2rank_wht6_lane", "all_reduce", "ar",
    "all-reduce (sum) with a Walsh-Hadamard-rotated 6-bit wire payload -- lossy; narrow launch beside compute",
    "exactly 2 ranks, peer-accessible, overlap 1; groups of 64 elements; cudagraph-safe",
    "bf16 / fp16 payload, 6 bits + bf16 scale per group on the wire, fp32 accumulate",
    HALO_PRIO_AR_ONESHOT + 1, cArWht6Lane, ROW(tArLane), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_oneshot_2rank_wht6, nullptr, nullptr, nullptr, halo_shape_all_reduce),

ROW_DEV("ar_gather_3rank", "all_gather", "ar",
    "all-gather, one-shot push over P2P IPC scratch, the wide family's per-block handshake",
    "exactly 3 ranks, all peer-accessible; y is [3 * numel] with rank r's input at r * numel, or row-interleaved [rows][3][row] when `row` is given; shares the wide family's flag/seq/scratch set; cudagraph-safe",
    D_15,
    HALO_PRIO_AR_ONESHOT, cArGather3, ROW(tAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_gather_3rank, nullptr, nullptr, nullptr, halo_shape_all_gather),
ROW_DEV("ar_oneshot_3rank_exact", "all_reduce", "ar",
    D_50,
    "exactly 3 ranks, all peer-accessible; one scratch slot per (parity, source rank); in place; "
  "above " HALO_XSTR(HALO_AR_WIDE_ONESHOT_MAX_ELEMS) " elements ar_twoshot_3rank_exact outranks it; "
  "cudagraph-safe",
    D_19,
    HALO_PRIO_AR_ONESHOT, cArExact3, ROW(tAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_oneshot_3rank_exact, nullptr, nullptr, nullptr, halo_shape_all_reduce),
ROW_DEV("ar_oneshot_4rank_exact", "all_reduce", "ar",
    D_50,
    "exactly 4 ranks, all peer-accessible; one scratch slot per (parity, source rank); in place; cudagraph-safe",
    D_19,
    HALO_PRIO_AR_ONESHOT, cArExact4, ROW(tAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_oneshot_4rank_exact, nullptr, nullptr, nullptr, halo_shape_all_reduce),

ROW_DEV("ar_oneshot_8rank_exact", "all_reduce", "ar",
    D_50,
    "exactly 8 ranks, all peer-accessible; one scratch slot per (parity, source rank); in place; cudagraph-safe",
    D_19,
    HALO_PRIO_AR_ONESHOT, cArExact8, ROW(tAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_oneshot_8rank_exact, nullptr, nullptr, nullptr, halo_shape_all_reduce),

ROW_DEV("ar_twoshot_3rank_ti8", "all_reduce", "ar",
    "all-reduce (sum), reduce-scatter + all-gather; both hops ride the tiered-int8 wire (double quant, the owner storing the decode of its own words) -- lossy",
    "exactly 3 ranks, all peer-accessible; groups of 32, split over the shards as evenly as they divide (the first groups % 3 take one more); under min_bytes the exact one-shot; cudagraph-safe",
    "bf16 / fp16 payload, int8 + fp16 scale + u32 record per group on the wire, fp32 accumulate in ascending rank order, bit-identical across ranks",
    HALO_PRIO_AR_ONESHOT, cArTi8Ts3, ROW(tAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_twoshot_3rank_ti8, nullptr, nullptr, nullptr, halo_shape_all_reduce),

ROW_DEV("ar_twoshot_4rank_ti8", "all_reduce", "ar",
    "all-reduce (sum), reduce-scatter + all-gather; both hops ride the tiered-int8 wire (double quant, the owner storing the decode of its own words) -- lossy",
    "exactly 4 ranks, all peer-accessible; groups of 32 per shard (numel tiles 128); cudagraph-safe",
    "bf16 / fp16 payload, int8 + fp16 scale + u32 record per group on the wire, fp32 accumulate in ascending rank order, bit-identical across ranks",
    HALO_PRIO_AR_ONESHOT, cArTi8Ts4, ROW(tAr), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_twoshot_4rank_ti8, nullptr, nullptr, nullptr, halo_shape_all_reduce),

/* The row above at `overlap` 1: the same entry point and the same arithmetic, a launch that leaves
 * the CUs to the compute running beside it (tArTs4Lane). */
ROW_DEV("ar_twoshot_4rank_ti8_lane", "all_reduce", "ar",
    "all-reduce (sum), reduce-scatter + all-gather on the tiered-int8 wire -- lossy; narrow launch beside compute",
    "exactly 4 ranks, all peer-accessible, overlap 1; groups of 32 per shard (numel tiles 128); cudagraph-safe",
    "bf16 / fp16 payload, int8 + fp16 scale + u32 record per group on the wire, fp32 accumulate in ascending rank order, bit-identical across ranks and to the wide row",
    HALO_PRIO_AR_ONESHOT + 1, cArTi8Ts4Lane, ROW(tArTs4Lane), nullptr, halo_rad_ar_init, halo_rad_ar_fini, halo_rad_ar_twoshot_4rank_ti8, nullptr, nullptr, nullptr, halo_shape_all_reduce),

/* ---------------------------------------------------------------------------------- GEMM ---- */
ROW_DEV("gemm_bf16_nt_m16", "gemm_nt", "gemm",
    "skinny GEMM C[M,N] = A[M,K] @ W[N,K]^T, split-K reduced in LDS",
    "M <= 16; K divisible by SK and K/SK by 256; N, K otherwise runtime",
    "bf16 A / W / C, fp32 accumulate, deterministic reduction",
    HALO_PRIO_GEMM_M16, cGemmNt, ROW(tGemmSkinny), halo_tune_valid_gemm, nullptr, nullptr, halo_rad_gemm_bf16_m16, nullptr, nullptr, nullptr, halo_shape_gemm_nt),

ROW_DEV("gemm_bf16_nt_m64", "gemm_nt", "gemm",
    "skinny GEMM C[M,N] = A[M,K] @ W[N,K]^T with 16x16x16 WMMA, split-K reduced in LDS",
    "any M -- MT row tiles a block and grid.y covers the rest; K divisible by SK*16; N, K runtime",
    "bf16 A / W / C, fp32 accumulate, deterministic reduction",
    HALO_PRIO_GEMM_SKINNY, cGemmNt64, ROW(tGemmSkinny), halo_tune_valid_gemm, nullptr, nullptr, halo_rad_gemm_bf16_m64, nullptr, nullptr, nullptr, halo_shape_gemm_nt),

ROW_DEV("gemm_bf16_nt_tiled", "gemm_nt", "gemm",
    "the same GEMM at prefill row counts: eight waves a block over an LDS-staged 64-deep K tile, the next tile prefetched in registers while the current one is computed",
    "M > 64; N >= 128; K a multiple of 64; fragment rows past M or N clamped, never stored",
    "bf16 A / W / C, fp32 accumulate. BYTE-IDENTICAL to gemm_bf16_nt_m64: the same WMMA sequence a tile and the same split count, the slices summed in the same order from 0.f",
    HALO_PRIO_GEMM_BF16_TILED, cGemmNtTiled, ROW(tGemmBf16Tiled), nullptr, nullptr, nullptr, halo_rad_gemm_bf16_tiled, nullptr, nullptr, nullptr, halo_shape_gemm_nt),

ROW_DEV("gemm_w4a16_nt_m64", "gemm_nt_q", "gemm",
    "skinny GEMM with a 4-bit weight, 16x16x16 WMMA, split-K reduced in LDS",
    "M <= 64; N a multiple of 16; K divisible by SK*128; weight pre-permuted into fragment order",
    "f16 A, 4-bit W with an f16 scale and integer zero per 128 K, bf16 C, fp32 accumulate",
    HALO_PRIO_GEMM_SKINNY, cGemmNtW4, ROW(tGemmSkinny), halo_tune_valid_gemm, nullptr, nullptr, halo_rad_gemm_w4a16_m64, nullptr, halo_rad_layout_w4, halo_rad_relayout_w4, nullptr, halo_rad_unrelayout_w4),

ROW_DEV("gemm_w5a16_nt_m64", "gemm_nt_q", "gemm",
    "skinny GEMM with a 5-bit asymmetric weight (ParoQuant int5), 16x16x16 f16 WMMA, split-K reduced in LDS; rows past 64 in chunks of 64, a partitioned weight (pb1/pb2) one launch a part",
    "N a multiple of 16; K divisible by SK*128; weight pre-permuted into fragment order, a nibble plane then a fifth-bit plane",
    "f16 A (parts side by side), 5-bit W with an f16 scale and integer zero per 128 K, bf16 C, fp32 accumulate",
    HALO_PRIO_GEMM_SKINNY, cGemmNtW5, ROW(tGemmSkinny), halo_tune_valid_gemm, nullptr, nullptr, halo_rad_gemm_w5a16_m64, nullptr, halo_rad_layout_w5, halo_rad_relayout_w5, nullptr, halo_rad_unrelayout_w5),

ROW_DEV("gemm_w4a16_asym_nt_m64", "gemm_nt_q", "gemm",
    "skinny GEMM with a 4-bit ASYMMETRIC weight (z-lab's ParoQuant int4), the 5-bit row's kernel with no fifth-bit plane; rows past 64 in chunks of 64, a partitioned weight (pb1/pb2) one launch a part",
    "N a multiple of 16; K divisible by SK*128; weight pre-permuted into fragment order, unsigned nibbles",
    "f16 A (parts side by side), 4-bit W with an f16 scale and integer zero per 128 K, bf16 C, fp32 accumulate",
    HALO_PRIO_GEMM_SKINNY, cGemmNtW4Asym, ROW(tGemmSkinny), halo_tune_valid_gemm, nullptr, nullptr, halo_rad_gemm_w4a16asym_m64, nullptr, halo_rad_layout_w4, halo_rad_relayout_w4, nullptr, halo_rad_unrelayout_w4),

ROW_DEV_NOTUNE("gemm_w4a8i8_tiled", "gemm_nt_q", "gemm",
    "the 4-bit ASYMMETRIC weight x int8 activation GEMM for prefill row counts (z-lab's ParoQuant int4): int8 WMMA over (code - zero), the weight and activation scales folded per 128 of K",
    "N a multiple of 16; K a multiple of 128; the activation scale per (row, 128 of K); weight in the f16 kernel's fragment order; a partitioned weight (pb1/pb2) one launch a part",
    "I8 A (parts side by side) with an f32 scale per (row, part, 128), 4-bit W with an f16 scale and integer zero per 128 K, bf16 C, int32 accumulate per 128 of K",
    HALO_PRIO_GEMM_SKINNY, cGemmNtW4A8I8, halo_rad_gemm_w4a8i8_tiled, halo_rad_gemm_mxfp4a8_tiled_scratch, halo_rad_layout_w4, halo_rad_relayout_w4, nullptr, halo_rad_unrelayout_w4),

ROW_DEV_NOTUNE("gemm_w5a8i8_tiled", "gemm_nt_q", "gemm",
    "the 5-bit ASYMMETRIC weight x int8 activation GEMM for prefill row counts (ParoQuant int5): int8 WMMA over (code - zero), the weight and activation scales folded per 128 of K",
    "N a multiple of 16; K a multiple of 128; the activation scale per (row, 128 of K); weight in the int5 kernel's two planes (nibbles, then fifth bits); a partitioned weight (pb1/pb2) one launch a part",
    "I8 A (parts side by side) with an f32 scale per (row, part, 128), 5-bit W with an f16 scale and integer zero per 128 K, bf16 C, int32 accumulate per 128 of K",
    HALO_PRIO_GEMM_SKINNY, cGemmNtW5A8I8, halo_rad_gemm_w5a8i8_tiled, halo_rad_gemm_mxfp4a8_tiled_scratch, halo_rad_layout_w5, halo_rad_relayout_w5, nullptr, halo_rad_unrelayout_w5),

ROW_DEV("gemm_w8a16_nt_m64", "gemm_nt_q", "gemm",
    "skinny GEMM with an 8-bit weight, 16x16x16 WMMA, split-K reduced in LDS",
    "M <= 64; N a multiple of 16; K divisible by SK*128; weight pre-permuted into fragment order, one packed block per 32 K",
    "f16 A, 8-bit W with an f16 scale and integer zero per 128 K, bf16 C, fp32 accumulate",
    HALO_PRIO_GEMM_SKINNY, cGemmNtW8, ROW(tGemmSkinny), halo_tune_valid_gemm, nullptr, nullptr, halo_rad_gemm_w8a16_m64, nullptr, halo_rad_layout_w8a16, halo_rad_relayout_w8a16),

ROW_DEV("gemm_w4a8_nt_m64", "gemm_nt_q", "gemm",
    "skinny GEMM with a 4-bit weight and an 8-bit activation, 16x16x16 int8 WMMA, split-K reduced in LDS. dtype w4a8_asym takes the asymmetric grid, which reads the nibble UNSIGNED and needs the a_sum operand",
    "M <= 64; N a multiple of 16; K divisible by SK*128; weight pre-permuted into fragment order and SHARED byte for byte with gemm_w4a16_nt_m64; activation byte-shuffled inside each k step",
    "int8 A with an f32 per-row scale, 4-bit W with an f16 scale per 128 K, bf16 C, int32 accumulate per group",
    HALO_PRIO_GEMM_SKINNY, cGemmNtW4A8, ROW(tGemmSkinny), halo_tune_valid_gemm, nullptr, nullptr, halo_rad_gemm_w4a8_m64, nullptr, halo_rad_layout_w4, halo_rad_relayout_w4, nullptr, halo_rad_unrelayout_w4),

/* ------------------------------------------------------------------------ block-scaled fp8
 *
 * These read block-scaled FP8 checkpoints as shipped: `<linear>.weight` F8_E4M3 [N][K] with
 * `<linear>.weight_scale_inv` BF16 on a [ceil(N/128)][ceil(K/128)] grid. No repacking or scale
 * conversion, so a .rad costs what the checkpoint does, instead of a bf16 dequantisation at twice
 * the weight bytes.
 */
ROW_DEV("gemm_fp8a16_nt_m1", "gemm_nt_q", "gemm",
    "block-scaled FP8 matvec against the checkpoint's own weight bytes: one wave a row, 512 coalesced bytes a pass, RB rows a wave",
    "M <= 8 (libhalo's kMaxMt; one weight read serves all M rows); K a multiple of 128 (one scale per 128 columns, and a ragged last block reads past the plane); N runtime including a ragged wave",
    "bf16 A read DIRECTLY -- no quantise launch -- E4M3 W with a bf16 scale per 128x128 tile, bf16 C, fp32 accumulate",
    HALO_PRIO_GEMM_FP8_M16, cGemmNtFp8A16, ROW(tMv), nullptr, nullptr, nullptr, halo_rad_gemm_fp8a16_m1, nullptr, halo_rad_layout_fp8_rowmajor, nullptr, halo_shape_gemm_nt_q),

ROW_DEV_NOTUNE("gemm_fp8a8_nt_m16", "gemm_nt_q", "gemm",
    "block-scaled FP8 W8A8 GEMM at the speculative-verify width: 16-wide token tiles, NT up to 4 of them, 16x16x16 fp8 WMMA, split-K over the caller's scratch",
    "M <= 64, libhalo's max_m: NT takes up to 4 tiles of 16. K a multiple of 128 -- the narrow tile stages a whole 256-byte cacheline a row, and a K that is not a multiple of 128 makes a split slice overrun its own end; N a multiple of 16, because the weight lands on the A operand and the epilogue transposes on the way out",
    "E4M3 A with an f32 scale per (row, 128 K), E4M3 W with a bf16 scale per 128x128 tile, bf16 C. The split-K finisher sums its planes in INDEX order, so a run repeats exactly; but the split COUNT is chosen from M, so the same row computed at M=1 and at M=8 is not bit-identical. That is why a speculative decode diverges from a non-speculative one on a near-tie. NOTHING PINS IT TODAY: --deterministic reaches placement and the sampler, not this kernel",
    HALO_PRIO_GEMM_FP8_M16, cGemmNtFp8A8M16, halo_rad_gemm_fp8a8_m16, halo_rad_gemm_fp8a8_m16_scratch, halo_rad_layout_fp8_block, halo_rad_relayout_fp8_block, halo_shape_gemm_nt_q, halo_rad_unrelayout_fp8_block),

ROW_DEV_NOTUNE("gemm_fp8a8_gated_nt_m16", "gemm_nt_q_gated", "gemm",
    "the narrow fp8 GEMM with the SwiGLU and the fp8 quantiser folded into its epilogue: the block's waves split in half over the gate rows and the up rows, so a block emits one whole 128-column scale group and the quantiser's amax closes inside it",
    "M <= 64; K a multiple of 256 for the reason the ungated narrow row gives; N a multiple of 256, which is the fused width being a multiple of the 128-column scale group; act silu only",
    "E4M3 A with an f32 scale per (row, 128 K), E4M3 W with a bf16 scale per 128x128 tile, and the QUANTISER's outputs: E4M3 codes, an f32 scale per (row, 128 columns) and an optional bf16 product. Byte-identical to gemm_nt_q followed by gated_quant_fp8 -- the accumulator is rounded to bf16 before the gate and the multiply, and the amax is an fmaxf reduction, which is exact and order-free however it is regrouped across the waves",
    HALO_PRIO_ONLY, cGemmNtQGatedFp8, halo_rad_gemm_fp8a8_gated_m16, halo_rad_gemm_fp8a8_gated_m16_scratch, halo_rad_layout_fp8_block, halo_rad_relayout_fp8_block, halo_shape_gemm_nt_q_gated, halo_rad_unrelayout_fp8_block, halo_fuse_gemm_nt_q_gated),

ROW_DEV_NOTUNE("gemm_fp8a8_tiled", "gemm_nt_q", "gemm",
    "the same GEMM for prefill row counts: 128x128 tile, eight waves of 2 weight x 4 activation tiles, the weight read straight into registers and the activation staged through LDS, one K tile ahead; a lane stores eight consecutive columns of one row",
    "any M; K and N multiples of 128 -- the fold at the end of the K loop assumes a whole scale block, and the weight's block scale is read as one scalar for the block's 128 N rows",
    "E4M3 A with an f32 scale per (row, 128 K), E4M3 W with a bf16 scale per 128x128 tile, bf16 C; each 128-K block's product folded into the f32 accumulator with one fma",
    HALO_PRIO_GEMM_FP8_TILED, cGemmNtFp8A8Tiled, halo_rad_gemm_fp8a8_tiled, halo_rad_gemm_fp8a8_tiled_scratch, halo_rad_layout_fp8_block, halo_rad_relayout_fp8_block, halo_shape_gemm_nt_q, halo_rad_unrelayout_fp8_block),

ROW_DEV_NOTUNE("gemm_fp8a8_bias_nt_m16", "gemm_nt_q_bias", "gemm",
    "the narrow block-scaled FP8 W8A8 GEMM with a bias per output column in its store: the unbiased narrow tile, never split, writing C at its own row pitch",
    "M <= 64 (the narrow tile's NT of up to 4); K a multiple of 128 and N of 16, the unbiased narrow row's band; C may be a column slice of a wider buffer",
    "E4M3 A with an f32 scale per (row, 128 K), E4M3 W with a bf16 scale per 128x128 tile, a bf16 bias added to the f32 accumulator before its one rounding, bf16 C",
    HALO_PRIO_ONLY, cGemmNtFp8A8M16, halo_rad_gemm_fp8a8_bias_m16, nullptr, halo_rad_layout_fp8_block, halo_rad_relayout_fp8_block, halo_shape_gemm_nt_q_bias, halo_rad_unrelayout_fp8_block),

ROW_DEV_NOTUNE("gemm_iqr_nt_m64", "gemm_nt_q", "gemm",
    "gemm_nt_q over an IQR weight (halo_iqr.h) kept at its codes' width: at one token (two at 2 and 3 bits) libr4d's GEMV, each lane's decoded values a sudot4 against the activation; above, a 16-row weight tile a block decoded a 128-K unit at a time into gfx11 int8 fragments through the wave's LDS, against up to four 16-token tiles",
    "M <= 64; K a multiple of 256; N a multiple of 16, and of a trellis's run",
    "i8 A with an f32 scale per (row, 128 K), W the computed trellis under one f32 scale a row and a factor a 128-K block (IQR-V4's form), bf16 C; the product within f32 rounding",
    HALO_PRIO_GEMM_FP8_M16, cGemmNtIqrM64, halo_rad_gemm_iqr_m64, halo_rad_gemm_iqr_scratch, halo_rad_layout_iqr, halo_rad_relayout_iqr, nullptr, halo_rad_unrelayout_iqr),

ROW_DEV_NOTUNE("gemm_iqr_gated", "gemm_nt_q_gated", "gemm",
    "gemm_iqr_nt_m64 over a gate_up weight into the op's scratch, then gated_had_quant_i8g over the product: two launches behind one op (libr4d folds the quantiser into the GEMM's epilogue)",
    "M <= 16; K a multiple of 256; N (gate rows then up rows) a multiple of 256, and of a trellis's run; act silu",
    "i8 A with an f32 scale per (row, 128 K), W an IQR form's codes (as gemm_iqr_nt_m64), int8 codes with an f32 scale per (row, 128) and an optional bf16 product: the pair's bytes by construction",
    HALO_PRIO_ONLY, cGemmNtQGatedIqr, halo_rad_gemm_iqr_gated, halo_rad_gemm_iqr_gated_scratch, halo_rad_layout_iqr, halo_rad_relayout_iqr, nullptr, halo_rad_unrelayout_iqr),

ROW_DEV_NOTUNE("gemm_iqr_tiled", "gemm_nt_q", "gemm",
    "the prefill GEMM over an IQR weight: gemm_iqr_nt_m64's token tiles over every group of 64 tokens, each group decoding the weight unit again",
    "K a multiple of 256; N a multiple of 128, and of a trellis's run",
    "as gemm_iqr_nt_m64",
    HALO_PRIO_GEMM_FP8_TILED, cGemmNtIqrTiled, halo_rad_gemm_iqr_tiled, halo_rad_gemm_iqr_scratch, halo_rad_layout_iqr, halo_rad_relayout_iqr, nullptr, halo_rad_unrelayout_iqr),

ROW_DEV_NOTUNE("gemm_i8a8_nt_m16", "gemm_nt_q", "gemm",
    "gemm_fp8a8_nt_m16 at INT8 codes: the same narrow tile, staging and split-K, with the iu8 WMMA for the fp8 one and the weight's scale per row",
    "the fp8 row's: M <= 64; K a multiple of 128; N a multiple of 16",
    "i8 A with an f32 scale per (row, 128 K), i8 W with a bf16 scale per ROW per 128 K, bf16 C; int32 accumulation within a 128-K block, folded to f32 at its end. dtype i8a8h: the weight rotated by a 128-wide Hadamard, the 1/128 in its scale, against had_quant_act_i8g's activation",
    HALO_PRIO_GEMM_FP8_M16, cGemmNtI8A8M16, halo_rad_gemm_i8a8_m16, halo_rad_gemm_i8a8_m16_scratch, halo_rad_layout_i8_block, halo_rad_relayout_i8_block, nullptr, halo_rad_unrelayout_i8_block),

ROW_DEV_NOTUNE("gemm_i8a8_quant_fp8", "gemm_nt_q_quant_fp8", "gemm",
    "int8 GEMM with fused per-32 E4M3 activation quantisation: zero-scratch single-workgroup GEMV (M<=8) and WMMA (M<=64) epilogue writing E4M3 codes, f32 scales (ue8m0 optional), and optional bf16 y",
    "M <= 64; K a multiple of 128; N a multiple of 32; group 128; out_group 32; dtype i8a8h",
    "i8 A with f32 scale per (row, 128 K), fragment-order i8 W with bf16 scale per (row, 128 K), E4M3 codes and f32 scales out (plus optional bf16 y); matches gemm_i8a8 + quant_act_fp8(group=32)",
    HALO_PRIO_ONLY, cGemmNtQQuantFp8I8, halo_rad_gemm_i8a8_quant_fp8, nullptr, halo_rad_layout_i8_block, halo_rad_relayout_i8_block, nullptr, halo_rad_unrelayout_i8_block),

ROW_DEV_NOTUNE("gemm_i8a8_relu2_had_i8g", "gemm_nt_q_relu2_had_i8g", "gemm",
    "int8 GEMM with fused clamped relu^2 + FWHT-128 + int8 group-128 quantisation: zero-scratch single-workgroup 128-column GEMV (M<=8) and WMMA (M<=64) epilogue writing rotated i8 codes, f32 scales, and optional bf16 y",
    "M <= 64; K a multiple of 128; N a multiple of 128; group 128; dtype i8a8h",
    "i8 A with f32 scale per (row, 128 K), fragment-order i8 W with bf16 scale per (row, 128 K), rotated int8 codes and f32 scales out (plus optional bf16 y); matches gemm_i8a8 + relu2_clamped_had_quant_i8g",
    HALO_PRIO_ONLY, cGemmNtQRelu2HadI8g, halo_rad_gemm_i8a8_relu2_had_i8g, halo_rad_gemm_i8a8_relu2_had_i8g_scratch, halo_rad_layout_i8_block, halo_rad_relayout_i8_block, nullptr, halo_rad_unrelayout_i8_block),

ROW_DEV_NOTUNE("gemm_i8a8_tiled", "gemm_nt_q", "gemm",
    "gemm_fp8a8_tiled at INT8 codes: the same 128x128 prefill tile, the iu8 WMMA for the fp8 one and the weight's scale per row, eight a lane a tile in the fold",
    "the fp8 row's: any M; K and N multiples of 128",
    "i8 A with an f32 scale per (row, 128 K), i8 W with a bf16 scale per ROW per 128 K, bf16 C. dtype i8a8h: the weight rotated by a 128-wide Hadamard, the 1/128 in its scale, against had_quant_act_i8g's activation",
    HALO_PRIO_GEMM_FP8_TILED, cGemmNtI8A8Tiled, halo_rad_gemm_i8a8_tiled, nullptr, halo_rad_layout_i8_block, halo_rad_relayout_i8_block, nullptr, halo_rad_unrelayout_i8_block),

ROW_DEV_NOTUNE("gemm_iq8r_nt_m16", "gemm_nt_q", "gemm",
    "gemm_i8a8_nt_m16 at IQ8R's group: one scale per 256 of K on both sides, so a wave's int32 sums run over two 128-K units and fold once",
    "M <= 64; K a multiple of 256; N a multiple of 16",
    "i8 A with an f32 scale per (row, 256 K), rotated i8 W with a bf16 scale per ROW per 256 K, bf16 C; int32 accumulation within a 256-K block, folded to f32 at its end",
    HALO_PRIO_GEMM_FP8_M16, cGemmNtIq8rM16, halo_rad_gemm_i8a8_m16, halo_rad_gemm_i8a8_m16_scratch, halo_rad_layout_i8_block, halo_rad_relayout_i8_block, nullptr, halo_rad_unrelayout_i8_block),

ROW_DEV_NOTUNE("gemm_iq8r_tiled", "gemm_nt_q", "gemm",
    "gemm_i8a8_tiled at IQ8R's group: four staged 64-K tiles a scale block, one fold per 256 of K",
    "any M; K a multiple of 256; N a multiple of 128",
    "i8 A with an f32 scale per (row, 256 K), rotated i8 W with a bf16 scale per ROW per 256 K, bf16 C",
    HALO_PRIO_GEMM_FP8_TILED, cGemmNtIq8rTiled, halo_rad_gemm_i8a8_tiled, nullptr, halo_rad_layout_i8_block, halo_rad_relayout_i8_block, nullptr, halo_rad_unrelayout_i8_block),

ROW_DEV_NOTUNE("gemm_i8a8_rb8_tiled", "gemm_nt_q", "gemm",
    "gemm_i8a8_tiled at a weight scale constant over 8 rows: the plane holds each row's block value, so on gfx1151 the per-row tile's launch serves it unchanged",
    "the i8 row's, at w_rb a multiple of 8",
    "i8 A with an f32 scale per (row, 128 K), i8 W with a bf16 scale per 8 ROWS per 128 K (each row of the plane holding its block's), bf16 C; dtype i8a8h as the i8 row",
    HALO_PRIO_GEMM_FP8_TILED + 1, cGemmNtI8A8Rb8Tiled, halo_rad_gemm_i8a8_rb8_tiled, nullptr, halo_rad_layout_i8_block, halo_rad_relayout_i8_block, nullptr, halo_rad_unrelayout_i8_block),

ROW_DEV_NOTUNE("gemm_i8a8_rb32_tiled", "gemm_nt_q", "gemm",
    "gemm_i8a8_rb8_tiled at a weight scale per 32 rows: the per-row tile's launch, as rb8",
    "the i8 row's, at w_rb a multiple of 32",
    "i8 A with an f32 scale per (row, 128 K), i8 W with a bf16 scale per 32 ROWS per 128 K (each row of the plane holding its block's), bf16 C; dtype i8a8h as the i8 row",
    HALO_PRIO_GEMM_FP8_TILED + 2, cGemmNtI8A8Rb32Tiled, halo_rad_gemm_i8a8_rb32_tiled, nullptr, halo_rad_layout_i8_block, halo_rad_relayout_i8_block, nullptr, halo_rad_unrelayout_i8_block),

/* Band read off the entry point's own rejection tests, not a kernel-side row. */
ROW_DEV("gemm_w8a8_nt_m64", "gemm_nt_q", "gemm",
    "skinny GEMM with an 8-bit weight and an 8-bit activation: the promoted linears of the INT4 target (every down_proj, the attention o_proj) and lm_head",
    "M <= 64; N a multiple of 16; K divisible by SK*128; same fragment order as the 4-bit kernel at twice the radix; f16-ONLY scale plane, no zero point",
    "int8 A with an f32 per-row scale, int8 W with an f16 scale per 128 K, bf16 C",
    HALO_PRIO_GEMM_SKINNY, cGemmNtW8A8, ROW(tGemmSkinny), halo_tune_valid_gemm, nullptr, nullptr, halo_rad_gemm_w8a8_m64, nullptr, halo_rad_layout_w8a8, halo_rad_relayout_w8a8),

ROW_DEV("gemm_w2a8_nt", "gemm_nt_q", "gemm",
    "skinny GEMM with a 2-bit weight and an 8-bit activation -- the DFlash2 draft head",
    "N a multiple of 16; K divisible by SK*128; weight pre-permuted into fragment order, one packed block per 128 K; activation and its group sums from quant_act_i8's asum form",
    "int8 A with an f32 per-row scale, UNSIGNED 2-bit W with an f16 scale and integer zero per 128 K, bf16 C, int32 accumulate per group",
    HALO_PRIO_GEMM_SKINNY, cGemmNtW2A8, ROW(tGemmSkinny), halo_tune_valid_gemm, nullptr, nullptr, halo_rad_gemm_w2a8, nullptr, halo_rad_layout_w2a8, halo_rad_relayout_w2a8),

ROW_DEV("gemm_mxfp4a8_nt_m64", "gemm_nt_q", "gemm",
    "skinny GEMM with an OCP-MXFP4 weight and an fp8 activation, 16x16x16 fp8 WMMA",
    "M <= 64; N a multiple of 16; K divisible by SK*32; weight pre-permuted into fragment order (32 lanes x uint32 per n-tile/k-step), one E8M0 exponent per 32 K in [K/32][N] order, plus a per-row reference exponent",
    "e4m3 A with an f32 per-row scale, e2m1 W with an E8M0 scale per 32 K folded into the element against a per-row reference, bf16 C, fp32 accumulate",
    HALO_PRIO_GEMM_SKINNY, cGemmNtMxfp4A8, ROW(tGemmSkinny), halo_tune_valid_gemm, nullptr, nullptr, halo_rad_gemm_mxfp4a8_m64, halo_rad_gemm_mxfp4a8_m64_scratch, halo_rad_layout_mxfp4, halo_rad_relayout_mxfp4),

ROW_DEV_NOTUNE("gemm_mxfp4a8_gemv", "gemm_nt_q", "gemm",
    "the OCP-MXFP4 GEMM for ONE TO EIGHT rows: the weight streamed straight to registers and folded to e4m3 there, no LDS staging; WMMA when K is a multiple of 128, v_dot4 otherwise, chosen from K alone so a row's bits do not depend on M",
    "M <= 8; N a multiple of 16; K a multiple of 64; the skinny kernel's fragment-order weight, [K/32][N] E8M0 exponents and per-row reference exponent",
    D_7,
    HALO_PRIO_GEMM_MXGEMV, cGemmMxfp4A8Gemv, halo_rad_gemm_mxfp4a8_gemv, halo_rad_gemm_mxfp4a8_m64_scratch, halo_rad_layout_mxfp4, halo_rad_relayout_mxfp4),

ROW_DEV_NOTUNE("gemm_mxfp4a8_gemv_wide", "gemm_nt_q", "gemm",
    "the gemv row's WMMA form at 9 to 64 rows: up to four 16-row tiles a wave over each weight word, so the weight streams once from DRAM to registers whatever the row count; no LDS staging",
    "9 <= M <= 64; K a multiple of 128; N a multiple of 16; the skinny kernel's fragment-order weight, [K/32][N] E8M0 exponents and per-row reference exponent",
    D_7,
    HALO_PRIO_GEMM_MXGEMV, cGemmMxfp4A8GemvWide, halo_rad_gemm_mxfp4a8_gemv, halo_rad_gemm_mxfp4a8_m64_scratch, halo_rad_layout_mxfp4, halo_rad_relayout_mxfp4),

ROW_DEV_NOTUNE("gemm_mxfp4a8_gated_gemv", "gemm_nt_q_gated_mx", "gemm",
    "the gemv row's WMMA form over a gate_up weight with gated_quant_fp8's pass in its epilogue: a block per 16-column tile of the gated output, that form's eight K waves on the gate tile and eight on the up tile, the block's bf16 product and row amaxes in the op's scratch and the last of a 128-column group's blocks to arrive writing its codes and scales, so the [M, 2n] bf16 product is never written",
    "M <= 8; K a multiple of 128; N a multiple of 256 (the gated width a multiple of the 128-column scale group); act silu, or gelu_tanh without out_bf16; the skinny kernel's fragment-order weight, [K/32][N] E8M0 exponents and per-row reference exponent, gate rows then up rows",
    "e4m3 A with an f32 scale per row or per (row, 128), e2m1 W with an E8M0 scale per 32 K, and the QUANTISER's outputs: E4M3 codes, an f32 scale per (row, 128 columns) and an optional bf16 product. Byte-identical to gemm_mxfp4a8_gemv followed by gated_quant_fp8 (silu), or by gelu_mul and quant_act_fp8 (gelu_tanh)",
    HALO_PRIO_ONLY, cGemmNtQGatedMx, halo_rad_gemm_mxfp4a8_gated, halo_rad_gemm_mxfp4a8_gated_scratch, halo_rad_layout_mxfp4_gated, halo_rad_relayout_mxfp4_gated, nullptr, nullptr, halo_fuse_gemm_nt_q_gated_mx),

ROW_DEV("gemm_mxfp4a8_decode", "gemm_nt_q", "gemm",
    "the OCP-MXFP4 GEMM for the DECODE band: split-K across workgroups with a fused last-arriver reduction, the weight unpacked through LDS, streaming weight loads",
    "M <= 128; N a multiple of 16; K a multiple of 64; the skinny kernel's fragment-order weight, [K/32][N] E8M0 exponents and per-row reference exponent; the split partial in the op's scratch",
    D_7,
    HALO_PRIO_GEMM_MXDEC, cGemmMxfp4A8Decode, ROW(tGemmMxfp4Decode), nullptr, nullptr, nullptr, halo_rad_gemm_mxfp4a8_decode, halo_rad_gemm_mxfp4a8_decode_scratch, halo_rad_layout_mxfp4, halo_rad_relayout_mxfp4),

ROW_DEV("gemm_mxfp4a8_decode_shortk", "gemm_nt_q", "gemm",
    "the decode row's kernel at 33 to 64 rows of a wide, short weight (N >= 8192, K <= 2560), where its split-K beats gemv_wide, whose blocks there spend more on the cross-wave reduction than on the WMMAs",
    "33 <= M <= 64; 8192 <= N <= 36864, a multiple of 16; K <= 2560, a multiple of 64; the skinny kernel's fragment-order weight, [K/32][N] E8M0 exponents and per-row reference exponent; the split partial in the op's scratch",
    D_7,
    HALO_PRIO_GEMM_MXDEC_SHORTK, cGemmMxfp4A8DecodeShortK, ROW(tGemmMxfp4Decode), nullptr, nullptr, nullptr, halo_rad_gemm_mxfp4a8_decode, halo_rad_gemm_mxfp4a8_decode_scratch, halo_rad_layout_mxfp4, halo_rad_relayout_mxfp4),

ROW_DEV("gemm_mxfp4a8_tiled", "gemm_nt_q", "gemm",
    "the OCP-MXFP4 GEMM tiled for PREFILL row counts: both operands staged through LDS as exact bf16 for a 128 x 128 block (64 x 64 on a small grid), the activation decoded once into the op's scratch when it fits, the weight unpacked once per block; byte-identical to gemm_mxfp4a8_nt_m64 at one split",
    "any M; N a multiple of 16; K a multiple of 64; the skinny kernel's fragment-order weight, [K/32][N] E8M0 exponents and per-row reference exponent; the decoded activation in the op's scratch (optional)",
    D_7,
    HALO_PRIO_GEMM_TILED, cGemmMxfp4A8Tiled, ROW(tGemmMxfp4Tiled), nullptr, nullptr, nullptr, halo_rad_gemm_mxfp4a8_tiled, halo_rad_gemm_mxfp4a8_tiled_plane_scratch, halo_rad_layout_mxfp4, halo_rad_relayout_mxfp4),

/* Band read off the entry point's own rejection tests. */
ROW_DEV("gemm_w4a8_prefill", "gemm_nt_q", "gemm",
    "the 4-bit GEMM for PREFILL row counts, where the matrix pipe rather than the weight stream is the constraint: the activation is stored half-major in LDS so one ds_load_b128 fetches two k steps, and the group fold is plain v_fmac_f32 so the VOPD packer can pair it",
    "any M; N a multiple of the variant's BN (256 at the default); K a multiple of the scale group",
    "int8 A with an f32 per-row scale, signed 4-bit W with an f16 scale per 128 K, bf16 C",
    HALO_PRIO_GEMM_PREFILL, cGemmW4A8Prefill, ROW(tGemmPrefill), nullptr, nullptr, nullptr, halo_rad_gemm_w4a8_prefill, nullptr, halo_rad_layout_w4, halo_rad_relayout_w4, nullptr, halo_rad_unrelayout_w4),

/* Band read off the entry point's own rejection tests. */
ROW_DEV("gemm_w4a8_tiled", "gemm_nt_q", "gemm",
    "the 4-bit GEMM tiled for large M, where the skinny kernel gives a block 64 rows and so re-reads the weight M/64 times. dtype w4a8_asym takes the asymmetric grid and needs a_sum",
    "any M; N a multiple of 256; K a multiple of the scale group; same packed weight and same pre-shuffled activation as the skinny kernel",
    "int8 A with an f32 per-row scale, 4-bit W with an f16 scale per 128 K, bf16 C",
    HALO_PRIO_GEMM_TILED, cGemmW4A8Tiled, ROW(tGemmTiled), nullptr, nullptr, nullptr, halo_rad_gemm_w4a8_tiled, nullptr, halo_rad_layout_w4, halo_rad_relayout_w4, nullptr, halo_rad_unrelayout_w4),

/* Band read off the entry point's own rejection tests. */
ROW_DEV("gemm_w8a8_tiled", "gemm_nt_q", "gemm",
    "the 8-bit GEMM tiled for large M; inherits the 4-bit kernel's unpack-at-staging path, whose LDS buffer already holds bytes",
    "any M; N a multiple of 256; K a multiple of the scale group",
    "int8 A with an f32 per-row scale, int8 W with an f16 scale per 128 K, bf16 C",
    HALO_PRIO_GEMM_TILED, cGemmW8A8Tiled, ROW(tGemmTiled), nullptr, nullptr, nullptr, halo_rad_gemm_w8a8_tiled, nullptr, halo_rad_layout_w8a8, halo_rad_relayout_w8a8),


ROW_DEV_NOTUNE("scale_rows_bf16", "scale_rows", "elem",
    "one scalar a row, optionally through a sigmoid, broadcast across the row",
    "any M and n; the scalar stream is [M] or [M, 1]",
    "bf16 in and out, fp32 arithmetic",
    HALO_PRIO_ONLY, cScaleRows, halo_rad_scale_rows, nullptr, nullptr, nullptr, halo_shape_scale_rows),

ROW_DEV("router_sigmoid_gemm_topk_scatter_bf16", "router_sigmoid_gemm_topk_scatter", "moe",
    "bf16 router GEMM (f32 logits), sigmoid correction-bias routing and stable counting sort in one launch -- the last workgroup of the GEMM ranks and sorts",
    "M <= 64 and M*top_k <= 1024; n_expert <= 512, top_k <= min(n_expert, 32); K a multiple of 16",
    "bf16 activation and router weight, optional f32 bias; f32 logits and weights, i32 ids, sorted slots, offsets, counts and optional inverse out",
    HALO_PRIO_ONLY, cRouterSigmoidGemmTopkScatter, NOTUNE, halo_rad_router_sigmoid_gemm_topk_scatter_init, halo_rad_router_sigmoid_gemm_topk_scatter_fini, halo_rad_router_sigmoid_gemm_topk_scatter, nullptr, nullptr, nullptr, halo_shape_router_sigmoid_gemm_topk_scatter),

ROW_DEV("router_gemm_topk_scatter_bf16", "router_gemm_topk_scatter", "moe",
    "the router GEMM, its top-k and the stable counting sort in one launch -- the last workgroup of the GEMM ranks -- and optionally the shared expert's one-column gate beside it",
    "M <= 64 and M*top_k <= 1024; n_expert <= 512, top_k <= min(n_expert, 32); K a multiple of 16 times the split the bf16 skinny GEMM's law picks",
    "bf16 activation and weights, fp32 accumulate; bf16 logits, gate and weights, i32 ids, sorted slots, offsets and counts out",
    HALO_PRIO_ONLY, cRouterGemmTopkScatter, NOTUNE, halo_rad_router_gemm_topk_scatter_init, halo_rad_router_gemm_topk_scatter_fini, halo_rad_router_gemm_topk_scatter, nullptr, nullptr, nullptr, halo_shape_router_gemm_topk_scatter),

ROW_DEV_NOTUNE("moe_scatter_i32", "moe_scatter", "moe",
    "a stable counting sort of the routing slots by expert, with the offsets and the histogram",
    "n_expert <= 256; one launch at M*top_k <= 1024 and four above it, and the four exist to keep the sort stable without an atomic deciding the order",
    "i32 throughout",
    HALO_PRIO_ONLY, cMoeScatter, halo_rad_moe_scatter, halo_rad_moe_scatter_scratch, nullptr, nullptr, halo_shape_moe_scatter),

ROW_DEV_NOTUNE("moe_scatter_inv_i32", "moe_scatter_inv", "moe",
    "moe_scatter's stable counting sort, also writing every slot's row in the sort",
    "n_expert <= 512; one launch at M*top_k <= 1024 and three above it",
    "i32 throughout",
    HALO_PRIO_ONLY, cMoeScatter, halo_rad_moe_scatter_inv, halo_rad_moe_scatter_scratch, nullptr, nullptr, halo_shape_moe_scatter_inv),

ROW_DEV_NOTUNE("moe_gemm_mxfp4a8", "moe_gemm_q", "moe",
    "canonical MXFP4 experts decoded into exact FP16 tiles (v_dot2_f32_f16 decode, FP16 WMMA prefill), scales folded per 32 values",
    "K multiple 128, parity tables, token and sorted order, parts and narrower odd experts, a_group 128 or 32",
    "E2M1 and E8M0 weights, E4M3 activations and f32 scales, bf16 output",
    HALO_PRIO_ONLY, cMoeMx, halo_rad_moe_mxfp4, nullptr, halo_rad_layout_moe_mxfp4, nullptr, halo_shape_moe_mxfp4),

ROW_DEV_NOTUNE("moe_mxfp4_relu2_fp8", "moe_gemm_q_relu2_fp8", "moe",
    "fused canonical MXFP4 grouped GEMM + clamped relu^2 + per-32 E4M3 activation quantisation across decode and prefill, eliminating intermediate bf16 DRAM traffic and relu2_clamped_quant_fp8 launches",
    "N multiple 32, K multiple 128, group 128, parts 1, out_group 32, n_expert 2..512, a_order token, dtype mxfp4a8, a_group 128 or 32",
    "E2M1 and E8M0 weights, E4M3 activations and f32 scales; E4M3 codes [T, N] and f32 scales [T, N/32] out (ue8m0 optional)",
    HALO_PRIO_ONLY, cMoeMxRelu2Fp8, halo_rad_moe_mxfp4_relu2_fp8, nullptr, halo_rad_layout_moe_mxfp4, nullptr, shape_moe_mxfp4_relu2_fp8),

ROW_DEV_NOTUNE("moe_gemm_fp8a8", "moe_gemm_q", "moe",
    "the grouped block-scaled fp8 GEMM: one contiguous range of expert-sorted rows a block, looping over the experts that range covers",
    "N a multiple of 64, K a multiple of 128, group 128; 16-row tiles a run a block while runs average under a row and a half, 32-row tiles a run a block above, with the M tiles past a run skipped",
    "E4M3 activation with an f32 scale per 128 of K, E4M3 weight with a bf16 scale per 128x128 tile, bf16 out",
    HALO_PRIO_ONLY, cMoeGemmQ, halo_rad_moe_gemm_q, halo_rad_moe_gemm_q_scratch, halo_rad_layout_moe_fp8, nullptr, halo_shape_moe_gemm_q),

ROW_DEV_NOTUNE("moe_gemm_w4a8", "moe_gemm_q", "moe",
    "the same grouped GEMM with the expert weight at FOUR BITS: row-major packed nibbles expanded to E4M3 on the way into LDS, so the WMMA inner loop is the fp8 kernel's untouched",
    "N a multiple of 64, K a multiple of 128, group 128; the same 16-row/32-row band, and the same argument for it",
    "E4M3 activation with an f32 scale per 128 of K, symmetric int4 weight (codes -8..7) with a bf16 scale per row per 128 of K, bf16 out; dtype w4a8h is the same plane with a 128-wide Hadamard rotation along K baked into both, and pairs with had_quant_act_fp8; dtype w4nla8h is w4a8h with the codes indexing libquant's w4nl levels, and w4nl64a8h / w4nl32a8h are w4nla8h with an E4M3 scale per row per 64 / 32 of K under a fixed 2^-13; w5nl64a8h is w4nl64a8h with five-bit codes into libquant's w5nl levels, a sign bit plane after each row's nibbles",
    HALO_PRIO_ONLY, cMoeGemmW4, halo_rad_moe_gemm_w4a8, halo_rad_moe_gemm_w4a8_scratch, halo_rad_layout_moe_w4, halo_rad_relayout_moe_w4, nullptr, halo_rad_unrelayout_moe_w4),

ROW_DEV_NOTUNE("moe_gemm_i8a8", "moe_gemm_q", "moe",
    "the grouped GEMM at INT8 codes on both sides: moe_gemm_q's runs, tiles and forms with the expert's int8 rows and the activation's codes staged to f16 exactly (each 2^-8 times its code), so a 128-K block's sums are exact and fold to f32 at its end under the weight's scale per row",
    "N a multiple of 64, K a multiple of 128 (of 256 at a_group 256), group 128; the down projection's 256-column tile where every class is whole ones",
    "i8 activation with an f32 scale per (row, 128 or 256 of K), i8 weight row-major with a bf16 scale per (row, 128 of K), bf16 out. dtype i8a8h: the weight rotated by a 128-wide Hadamard along K, the 1/128 in its scale, against had_quant_act_i8g's activation",
    HALO_PRIO_ONLY, cMoeGemmI8, halo_rad_moe_gemm_i8a8, halo_rad_moe_gemm_q_scratch, halo_rad_layout_moe_i8, nullptr, halo_shape_moe_gemm_i8),

ROW_DEV_NOTUNE("moe_gemm_fp8a8_mod4", "moe_gemm_q_mod4", "moe",
    "moe_gemm_fp8a8 over four classes of experts by number mod 4: the same kernel, each run reading its class's table",
    "as moe_gemm_fp8a8, every class",
    "as moe_gemm_fp8a8",
    HALO_PRIO_ONLY, cMoeGemmQ, halo_rad_moe_gemm_q_mod4, halo_rad_moe_gemm_q_scratch, halo_rad_layout_moe_fp8_mod4, nullptr, halo_shape_moe_gemm_q_mod4),

ROW_DEV_NOTUNE("moe_gemm_w4a8_mod4", "moe_gemm_q_mod4", "moe",
    "moe_gemm_w4a8 over four classes of experts by number mod 4: the same kernel, each run reading its class's table",
    "as moe_gemm_w4a8, every class",
    "as moe_gemm_w4a8",
    HALO_PRIO_ONLY, cMoeGemmW4, halo_rad_moe_gemm_w4a8_mod4, halo_rad_moe_gemm_w4a8_scratch, halo_rad_layout_moe_w4_mod4, halo_rad_relayout_moe_w4_mod4, nullptr, halo_rad_unrelayout_moe_w4_mod4),

ROW_DEV_NOTUNE("moe_gemm_i8a8_mod4", "moe_gemm_q_mod4", "moe",
    "moe_gemm_i8a8 over four classes of experts by number mod 4: the same kernel, each run reading its class's table",
    "as moe_gemm_i8a8, every class",
    "as moe_gemm_i8a8",
    HALO_PRIO_ONLY, cMoeGemmI8, halo_rad_moe_gemm_i8a8_mod4, halo_rad_moe_gemm_q_scratch, halo_rad_layout_moe_i8_mod4, nullptr, halo_shape_moe_gemm_i8_mod4),

ROW_DEV_NOTUNE("moe_gemm_iqr", "moe_gemm_q", "moe",
    "moe_gemm_q over experts stored as IQR weights, each at its codes' width: a block serves one run of sorted rows against a group of the expert's 16-row tiles; a run of one or two rows dots each decoded value's hash with its activation byte (libr4d's dot path), a longer one decodes each 128-K unit once into gfx11 int8 fragments through the wave's LDS for the run's token tiles",
    "N a multiple of 16 a part and of the trellis's run, K a multiple of 128, group 128, at most 512 experts; a computed trellis (tcq_code=mad) of two to six bits under one f32 scale a row",
    "i8 activation with an f32 scale per (row, 128 or 256 of K), each expert an IQR weight (codes, the code's constants) and its scales (f32 a row, f32 a 128-K block), /fwht128 against had_quant_act_i8g's activation; bf16 out, the product within f32 rounding",
    HALO_PRIO_ONLY, cMoeGemmIqr, halo_rad_moe_gemm_iqr, halo_rad_moe_gemm_iqr_scratch, halo_rad_layout_moe_iqr, halo_rad_relayout_moe_iqr, nullptr, halo_rad_unrelayout_moe_iqr),

ROW_DEV_NOTUNE("moe_gemm_iqr_mod4", "moe_gemm_q_mod4", "moe",
    "moe_gemm_iqr over four classes of experts by number mod 4: the same kernel, each run reading its class's table",
    "as moe_gemm_iqr, every class",
    "as moe_gemm_iqr",
    HALO_PRIO_ONLY, cMoeGemmIqr, halo_rad_moe_gemm_iqr_mod4, halo_rad_moe_gemm_iqr_scratch, halo_rad_layout_moe_iqr_mod4, halo_rad_relayout_moe_iqr_mod4, nullptr, halo_rad_unrelayout_moe_iqr_mod4),

ROW_DEV_NOTUNE("moe_gemm_w4a8i8", "moe_gemm_q", "moe",
    "moe_gemm_w4a8 against an INT8 activation: the same stored planes and kernel, the int8 codes staged to f16 at the scale the E4M3 activation's expansion leaves, so the fold is unchanged",
    "as moe_gemm_w4a8, with the activation's scale per 128 of K",
    "i8 activation with an f32 scale per (row, 128 of K), bf16 out. dtype w4a8i8: symmetric int4 (codes -8..7) with a bf16 scale per (row, 128 of K); w4a8i8h the same plane rotated by a 128-wide Hadamard along K, against had_quant_act_i8g; w4nl64a8i8h and w4nl32a8i8h the rotated plane with codes indexing libquant's w4nl levels (each level exact, where libr4d reads the nearest of one int8 set) and an E4M3 scale per (row, 64 or 32 of K) under a fixed 2^-13",
    HALO_PRIO_ONLY, cMoeGemmW4I8, halo_rad_moe_gemm_w4a8i8, halo_rad_moe_gemm_w4a8_scratch, halo_rad_layout_moe_w4, halo_rad_relayout_moe_w4, nullptr, halo_rad_unrelayout_moe_w4),

ROW_DEV_NOTUNE("moe_gemm_w4a8i8_mod4", "moe_gemm_q_mod4", "moe",
    "moe_gemm_w4a8i8 over four classes of experts by number mod 4: the same kernel, each run reading its class's table",
    "as moe_gemm_w4a8i8, every class",
    "as moe_gemm_w4a8i8",
    HALO_PRIO_ONLY, cMoeGemmW4I8, halo_rad_moe_gemm_w4a8i8_mod4, halo_rad_moe_gemm_w4a8_scratch, halo_rad_layout_moe_w4_mod4, halo_rad_relayout_moe_w4_mod4, nullptr, halo_rad_unrelayout_moe_w4_mod4),

ROW_DEV_NOTUNE("moe_gemm_bf16", "moe_gemm", "moe",
    "the grouped GEMM with unquantised experts: one run of expert-sorted rows a block, bf16 WMMA over an LDS-staged 64-deep K pass with the next one prefetched in registers",
    "N a multiple of 64, K a multiple of 64; the 16-row decode tiles and the 32-row run-aligned prefill tiles of moe_gemm_q, by the same rule",
    "bf16 activation, bf16 weight as the checkpoint stores it ([N, K] row-major, no layout hook), f32 accumulate over the whole of K, bf16 out rounded to nearest-even",
    HALO_PRIO_ONLY, cMoeGemmBf16, halo_rad_moe_gemm_bf16, halo_rad_moe_gemm_bf16_scratch),

ROW_DEV_NOTUNE("moe_gather_bf16", "moe_gather", "moe",
    "the weighted scatter back to token order, summing a token's slots in ascending slot order",
    "any M and n; the inverse permutation is built in scratch rather than searched",
    "bf16 in and out",
    HALO_PRIO_ONLY, cMoeGather, halo_rad_moe_gather, halo_rad_moe_gather_scratch, nullptr, nullptr, halo_shape_moe_gather),

ROW_DEV_NOTUNE("moe_gather_inv_bf16", "moe_gather_inv", "moe",
    "moe_gather over the slot table moe_scatter_inv wrote: no prepass and no scan of the sort",
    "any M and n; the decode kernel up to 512 slots, the prefill forms above, as moe_gather",
    "bf16 in and out, f32 or bf16 routing weights",
    HALO_PRIO_ONLY, cMoeGather, halo_rad_moe_gather_inv, nullptr, nullptr, nullptr, halo_shape_moe_gather_inv),

/* ------------------------------------------------- quantisation, norms and the fusions ------ */

/* The input quantiser of both fp8a8 GEMMs: `activation_scheme: "dynamic"` means the checkpoint
 * ships no activation scale, so one is computed every step. This standalone form serves inputs
 * that are some GEMM's output; where a producer holds the row, `rmsnorm_quant_fp8` or
 * `gated_quant_fp8` below quantises on its pass. */
ROW_DEV_NOTUNE("quant_act_fp8", "quant_act_fp8", "quant",
    "per-(row, 128-column) symmetric E4M3 quantisation of a bf16 activation",
    "n a multiple of 4 -- a lane owns four columns, so the store is one dword and the wave's is 128 contiguous bytes; group 128, which is the WEIGHT scale's block width and therefore a property of the checkpoint rather than a knob; a ragged last group is written zero-padded",
    "bf16 in, E4M3 out in PLAIN ROW-MAJOR order with an f32 scale per (row, 128 columns)",
    HALO_PRIO_ONLY, cQuantActFp8, halo_rad_quant_act_fp8, nullptr, nullptr, nullptr, halo_shape_quant_act_fp8),
ROW_DEV_NOTUNE("quant_act_fp8_g32", "quant_act_fp8", "quant",
    "per-(row, 32-column) symmetric E4M3 quantisation of a bf16 activation (optional ue8m0 power-of-two scales)",
    "n a multiple of 32, group 32; four lanes per 32-column group on 16-byte aligned rows, eight-lane fallback otherwise",
    "bf16 in, E4M3 out in PLAIN ROW-MAJOR order with an f32 scale per (row, 32 columns)",
    HALO_PRIO_ONLY, cQuantActFp8G32, halo_rad_quant_act_fp8, nullptr, nullptr, nullptr, halo_shape_quant_act_fp8),

ROW_DEV_NOTUNE("relu2_clamped_bf16", "relu2_clamped", "elem",
    "Mistral's clamped_relu2: max(limit tanh(x / limit), 0)^2, with `round` the clamp rounded to bf16 before the square (NemoChonk's routed experts), else one rounding (its shared expert and dense FFN)",
    "any M and n, each operand at its own row pitch; eight columns a thread at 16-byte pitches and bases, else one; a flat grid-stride launch",
    "bf16 in and out, f32 arithmetic",
    HALO_PRIO_ONLY, cRelu2Clamped, halo_rad_relu2_clamped, nullptr, nullptr, nullptr, halo_shape_unary),

ROW_DEV_NOTUNE("relu2_clamped_quant_fp8_g32", "relu2_clamped_quant_fp8", "quant",
    "fused clamped_relu2 + per-32 E4M3 activation quantiser (optional ue8m0 power-of-two scales and optional bf16 output) for MXFP4 routed experts",
    "n a multiple of 32 and group 32; four lanes per group on 16-byte aligned rows, eight-lane fallback otherwise, flat grid-stride over (row, group_32)",
    "bf16 in, E4M3 codes + f32 scale per (row, 32 columns), optional bf16 out; matches relu2_clamped + quant_act_fp8(group=32)",
    HALO_PRIO_ONLY, cQuantActFp8G32, halo_rad_relu2_clamped_quant_fp8, nullptr, nullptr, nullptr, halo_shape_relu2_clamped_quant_fp8),

ROW_DEV_NOTUNE("relu2_clamped_had_quant_i8g", "relu2_clamped_had_quant_i8g", "quant",
    "fused clamped_relu2 + width-128 FWHT + per-128 int8 activation quantiser (optional unrotated bf16 output) for IQ8R shared and dense FFNs",
    "n a multiple of 128 and group 128; 16 lanes per group on 16-byte aligned rows, wave32 fallback otherwise, zero LDS, flat grid-stride over (row, group_128)",
    "bf16 in, int8 codes + f32 scale per (row, 128 columns), optional unrotated bf16 out; matches relu2_clamped + had_quant_act_i8g",
    HALO_PRIO_ONLY, cHadQuantActFp8, halo_rad_relu2_clamped_had_quant_i8g, nullptr, nullptr, nullptr, halo_shape_relu2_clamped_had_quant_i8g),

ROW_DEV_NOTUNE("wres_read_bf16", "wres_read", "norm",
    "NemoChonk's wide-residual read port: y = sum_k round(sigmoid(r_k)) s_k over the packed streams, f32 sum in stream order, one rounding",
    "any M and n, streams 1..8; the logits f32 or bf16, read by every thread; eight columns a thread at 16-byte pitches",
    "bf16 streams and output, f32 or bf16 logits, f32 arithmetic",
    HALO_PRIO_ONLY, cWres, halo_rad_wres_read, nullptr, nullptr, nullptr, halo_shape_wres_read),

ROW_DEV_NOTUNE("wres_read_had_quant_i8g", "wres_read_had_quant_i8g", "quant",
    "fused wide-residual read + RMSNorm + width-128 FWHT + per-128 int8 quantiser (optional unrotated bf16 output)",
    "n a multiple of 128, streams 1..8, group 128; register-cached single read of streams for n <= 4096 with 32B LDS",
    "bf16 streams, f32/bf16 logits and gain, int8 codes + f32 scale per (row, 128 columns), optional unrotated bf16 out",
    HALO_PRIO_ONLY, cWresHadQuantI8g, halo_rad_wres_read_had_quant_i8g, nullptr, nullptr, nullptr, halo_shape_wres_read_had_quant_i8g),

ROW_DEV_NOTUNE("wres_read_had_quant_i8g_dual", "wres_read_had_quant_i8g_dual", "quant",
    "two fused wide-residual read + RMSNorm + width-128 FWHT + per-128 int8 quantiser ports sharing one read of the wide-residual streams",
    "n a multiple of 128, streams 1..8, group 128; single read of streams for both ports with 64B LDS",
    "bf16 streams, f32/bf16 logits and gains, two sets of int8 codes + f32 scales + optional unrotated bf16 out; byte-identical to two wres_read_had_quant_i8g ops",
    HALO_PRIO_ONLY, cWresHadQuantI8g, halo_rad_wres_read_had_quant_i8g_dual, nullptr, nullptr, nullptr, halo_shape_wres_read_had_quant_i8g_dual),

ROW_DEV_NOTUNE("gdp_gate_norm_had_quant_i8g", "gdp_gate_norm_had_quant_i8g", "quant",
    "fused GDP output tail: silu(z)*o in f32, per-64-dim head RMSNorm, per-channel gain, single bf16 round, FWHT128, and per-128 int8 quantiser",
    "n a multiple of 128, head_dim 64, group 128; 16 lanes per 2 heads (128 cols), zero LDS",
    "bf16 z and o, f32/bf16 gain, int8 codes + f32 scale per (row, 128 columns), optional unrotated bf16 out",
    HALO_PRIO_ONLY, cGdpGateNormHadQuantI8g, halo_rad_gdp_gate_norm_had_quant_i8g, nullptr, nullptr, nullptr, halo_shape_gdp_gate_norm_had_quant_i8g),

ROW_DEV_NOTUNE("wres_write_bf16", "wres_write", "norm",
    "NemoChonk's wide-residual write port, in place: s_k = round(round(s_k gamma_k) + U beta_k), U = u or round(u + u2), the coefficients from the write and retention logits rounded to bf16",
    "any M and n, streams 1..8, optional u2; eight columns a thread at 16-byte pitches",
    "bf16 branch outputs and streams, f32 or bf16 logits, f32 arithmetic",
    HALO_PRIO_ONLY, cWres, halo_rad_wres_write, nullptr, nullptr, nullptr, halo_shape_wres_write),

/* The rotated twin, for the four-bit expert weight only. At E4M3 a rotation is slightly worse
 * (four exponent bits already carry the outliers it removes); at four bits, sixteen levels spent
 * covering one outlier channel is the whole error. The trade pays off only with GPTQ: rotation
 * alone makes round-to-nearest int4 substantially worse. */
ROW_DEV_NOTUNE("had_quant_act_fp8", "had_quant_act_fp8", "quant",
    "a 128-wide Hadamard along K, then per-(row, 128-column) symmetric E4M3 quantisation",
    "n a multiple of 128 -- a rotation block cannot straddle the end of a row -- and group 128, which is both the rotation width and the weight scale's block width",
    "bf16 in, E4M3 out in PLAIN ROW-MAJOR order with an f32 scale per (row, 128 columns); the sqrt(128) the unnormalised transform leaves behind is NOT undone here, because <Hw,Ha> = 128<w,a> and the whole factor is folded into the stored weight scale at convert",
    HALO_PRIO_ONLY, cHadQuantActFp8, halo_rad_had_quant_act_fp8, nullptr, nullptr, nullptr, halo_shape_quant_act_fp8),

ROW_DEV_NOTUNE("givens_dense_quant", "givens_dense_quant", "quant",
    "ParoQuant's rotation as a dense 128 x 128 f16 matrix a (part, group) on the matrix cores, then per-(row, 128-column) symmetric quantisation to int8 or E4M3, once for each rotated part",
    "n a multiple of 128 and group 128; the matrices are the weight, composed from the givens tables at convert time",
    "bf16 in, int8 or E4M3 out in PLAIN ROW-MAJOR order, parts side by side, with an f32 scale (amax/127 or amax/448) per (row, part, 128 columns); f16 matrices and f32 channel scales",
    HALO_PRIO_ONLY, cGivensDense, halo_rad_givens_dense_quant, nullptr, halo_rad_layout_gdense, halo_rad_relayout_gdense),

ROW_DEV_NOTUNE("givens_rotate", "givens_rotate", "quant",
    "the channel scale and ParoQuant's Givens rotations, once for each rotated part, to f16",
    "n a multiple of 128 and group 128: a rotation group cannot straddle the end of a row",
    "bf16 in, f16 out, parts side by side; the tables are the weight's int32 pairs, f32 angles and f32 channel scales",
    HALO_PRIO_ONLY, cHadQuantActFp8, halo_rad_givens_rotate, nullptr, halo_rad_layout_givens_pairs, halo_rad_relayout_givens_pairs, nullptr, halo_rad_unrelayout_givens_pairs),

ROW_DEV_NOTUNE("quant_act_i8g", "quant_act_i8g", "quant",
    "per-(row, 128-column) symmetric int8 quantisation of a bf16 activation",
    "quant_act_fp8's: n a multiple of 4, group 128, a ragged last group written zero-padded",
    "bf16 in, int8 out in PLAIN ROW-MAJOR order with an f32 scale of amax/127 per (row, 128 columns)",
    HALO_PRIO_ONLY, cQuantActFp8, halo_rad_quant_act_i8g),

ROW_DEV_NOTUNE("had_quant_act_i8g", "had_quant_act_i8g", "quant",
    "a 128-wide Hadamard along K, then per-(row, 128-column) symmetric int8 quantisation",
    "had_quant_act_fp8's: n a multiple of 128 and group 128",
    "bf16 in, int8 out in PLAIN ROW-MAJOR order with an f32 scale of amax/127 per (row, 128 columns); the factor of 128 of the unnormalised transform is left to the weight's stored scale (dtype i8a8h)",
    HALO_PRIO_ONLY, cHadQuantActFp8, halo_rad_had_quant_act_i8g),

ROW_DEV_NOTUNE("had_quant_act_iq8r", "had_quant_act_i8g", "quant",
    "had_quant_act_i8g at IQ8R's group: each 128-wide half of a 256-column group rotated on its own, one int8 scale for the pair",
    "n a multiple of 256 and group 256",
    "bf16 in, int8 out in PLAIN ROW-MAJOR order with an f32 scale of amax/127 per (row, 256 columns); the factor of 128 is left to the weight's stored scale",
    HALO_PRIO_ONLY, cHadQuantActIq8r, halo_rad_had_quant_act_i8g),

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
    HALO_PRIO_ONLY, cQsaScore, halo_rad_qsa_score, nullptr, nullptr, nullptr, halo_shape_qsa_score),

/* The only query-independent piece of QSA, hence a kernel of its own: a block key is fixed once
 * its tokens exist, so it is built when the last arrives and read by every later query. */

/* GPTQ's calibration half, the only op here no forward pass issues. It runs under a calibration
 * flag beside the quantiser whose output it characterises, and the 4-bit expert packer reads the
 * accumulated Hessians at convert time, from a file. So it is unresolved by the serving graph on
 * purpose, not an unwired kernel. */

/* The two fp8 fusions, counterparts of the int8 path's. A producer that holds the row (an RMS
 * norm, a gated product) writes the E4M3 pair on the same pass, saving the quantiser's launch and
 * its second read. The codes equal the unfused pair's, since both round to bf16 first. */
ROW_DEV_NOTUNE("rmsnorm_quant_fp8", "rmsnorm_quant_fp8", "quant",
    "RMS norm and the fp8 activation quantiser in one pass over the row, plus the bf16 norm output the unfused pair wrote",
    "n a multiple of 4; one workgroup per row and two passes over it, the second L1-hot; the gain is f32 or bf16 and the shim reads which off the operand; group 128; an optional residual is the fused_add_rms_norm form and may ALIAS out_bf16",
    "bf16 in, E4M3 out with an f32 scale per (row, 128 columns) and an optional bf16 out; the codes are taken over the BF16-ROUNDED norm output",
    HALO_PRIO_ONLY, cQuantActFp8, halo_rad_rmsnorm_quant_fp8, nullptr, nullptr, nullptr, halo_shape_rmsnorm_quant_fp8, nullptr, halo_fuse_rmsnorm_quant_fp8),

/* The rotated int8 twin, for a trunk of weights stored at i8a8h: the same kernel with
 * had_quant_act_i8g's quantiser on its second pass. No fusion hook: the architecture declares it. */
ROW_DEV_NOTUNE("rmsnorm_had_quant_i8g", "rmsnorm_had_quant_i8g", "quant",
    "RMS norm, a 128-wide Hadamard and the per-(row, 128) int8 quantiser in one pass over the row, plus the bf16 norm output",
    "n a multiple of 128 -- a rotation block cannot straddle the end of a row; one workgroup per row and two passes over it, as rmsnorm_quant_fp8; the gain is f32 or bf16; group 128, both the rotation width and the scale's block width; an optional residual may ALIAS out_bf16",
    "bf16 in, int8 out with an f32 scale per (row, 128 columns) and an optional bf16 out that receives the UNROTATED norm output; the codes are taken over the rotated BF16-ROUNDED norm output, byte-identical to rmsnorm + had_quant_act_i8g",
    HALO_PRIO_ONLY, cHadQuantActFp8, halo_rad_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, halo_shape_rmsnorm_had_quant_i8g),

ROW_DEV_NOTUNE("rmsnorm_had_quant_iq8r", "rmsnorm_had_quant_i8g", "quant",
    "rmsnorm_had_quant_i8g at IQ8R's group: each 128-wide half of a 256-column group rotated on its own, one int8 scale for the pair",
    "n a multiple of 256 and group 256; otherwise as rmsnorm_had_quant_i8g",
    "bf16 in, int8 out with an f32 scale per (row, 256 columns) and an optional bf16 out that receives the UNROTATED norm output",
    HALO_PRIO_ONLY, cHadQuantActIq8r, halo_rad_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, halo_shape_rmsnorm_had_quant_i8g),

ROW_DEV_NOTUNE("gated_quant_fp8", "gated_quant_fp8", "quant",
    "an elementwise gated product and the fp8 activation quantiser in one pass; `act` silu is down_proj's input and sigmoid is a gated o_proj's",
    "n a multiple of 4; the gated operand is [M][2n], gate then up; no reduction across the row, so no barrier; group 128; strides in elements",
    "bf16 in, E4M3 out with an f32 scale per (row, 128 columns) and an optional bf16 out; the codes are taken over the BF16-ROUNDED product",
    HALO_PRIO_ONLY, cQuantActFp8, halo_rad_gated_quant_fp8, nullptr, nullptr, nullptr, halo_shape_gated_quant_fp8, nullptr, halo_fuse_gated_quant_fp8),

/* The rotated twin, for a down projection whose weight is stored at w4a8h. No fusion hook:
 * nothing emits `silu_mul` + `had_quant_act_fp8`; the MoE block declares this op directly. */
ROW_DEV_NOTUNE("gated_had_quant_fp8", "gated_had_quant_fp8", "quant",
    "an elementwise gated product, a 128-wide Hadamard along n, and the fp8 activation quantiser, in one pass",
    "n a multiple of 128 -- a rotation block cannot straddle the end of a row; the gated operand is [M][2n], gate then up; no reduction across the row, so no barrier; group 128, which is both the rotation width and the scale's block width; strides in elements",
    "bf16 in, E4M3 out with an f32 scale per (row, 128 columns) and an optional bf16 out that receives the UNROTATED product; the codes are taken over the rotated BF16-ROUNDED product, and the residual factor of 128 is folded into the stored weight scale at convert, not here",
    HALO_PRIO_ONLY, cHadQuantActFp8, halo_rad_gated_had_quant_fp8, nullptr, nullptr, nullptr, halo_shape_gated_quant_fp8),

/* Its int8 twin, for a down projection whose weight is stored at i8a8h. */
ROW_DEV_NOTUNE("gated_had_quant_i8g", "gated_had_quant_i8g", "quant",
    "an elementwise gated product, a 128-wide Hadamard along n, and the per-(row, 128) int8 quantiser, in one pass",
    "n a multiple of 128 -- a rotation block cannot straddle the end of a row; the gated operand is [M][2n], gate then up; no reduction across the row, so no barrier; group 128, both the rotation width and the scale's block width; strides in elements",
    "bf16 in, int8 out with an f32 scale per (row, 128 columns) and an optional bf16 out that receives the UNROTATED product; the codes are taken over the rotated BF16-ROUNDED product, byte-identical to the product + had_quant_act_i8g",
    HALO_PRIO_ONLY, cHadQuantActFp8, halo_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr, halo_shape_gated_had_quant_i8g),

ROW_DEV_NOTUNE("gated_had_quant_iq8r", "gated_had_quant_i8g", "quant",
    "gated_had_quant_i8g at IQ8R's group: one int8 scale per 256 columns, each 128-wide half rotated on its own",
    "n a multiple of 256 and group 256; otherwise as gated_had_quant_i8g",
    "bf16 in, int8 out with an f32 scale per (row, 256 columns) and an optional bf16 out that receives the UNROTATED product",
    HALO_PRIO_ONLY, cHadQuantActIq8r, halo_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr, halo_shape_gated_had_quant_i8g),

ROW_DEV_NOTUNE("gate_quant_fp8", "gate_quant_fp8", "quant",
    "an elementwise gated product and the fp8 activation quantiser in one pass, with the gate in its own operand: a gated attention's gate is a column slice of the [q|gate] projection and cannot be packed beside the attention output it scales",
    "n a multiple of 4; gate and x are both [M][n] and may have different pitches; no reduction across the row, so no barrier; group 128; strides in elements",
    "bf16 in, E4M3 out with an f32 scale per (row, 128 columns) and an optional bf16 out; the codes are taken over the BF16-ROUNDED product",
    HALO_PRIO_ONLY, cQuantActFp8, halo_rad_gate_quant_fp8, nullptr, nullptr, nullptr, halo_shape_gate_quant_fp8, nullptr, halo_fuse_gate_quant_fp8),

ROW_DEV_NOTUNE("gate_had_quant_i8g", "gate_had_quant_i8g", "quant",
    "gate_quant_fp8 with the width-128 Hadamard between the bf16-rounded product and the absmax and int8 codes: had_quant_act_i8g's pass folded in, saving that quantiser's launch before a gated attention's rotated out projection",
    "n a multiple of 128; otherwise as gate_quant_fp8",
    "bf16 in, int8 out with an f32 scale per (row, 128 columns) and an optional bf16 out; the codes are had_quant_act_i8g's over the BF16-ROUNDED product",
    HALO_PRIO_ONLY, cHadQuantActFp8, halo_rad_gate_had_quant_i8g, nullptr, nullptr, nullptr, halo_shape_gate_quant_fp8, nullptr),

ROW_DEV_NOTUNE("gate_had_quant_iq8r", "gate_had_quant_i8g", "quant",
    "gate_had_quant_i8g at IQ8R's group: one int8 scale per 256 columns of a (token, head) row",
    "n (the head width) a multiple of 256 and group 256; otherwise as gate_had_quant_i8g",
    "bf16 in, int8 out with an f32 scale per (row, 256 columns) and an optional bf16 out",
    HALO_PRIO_ONLY, cHadQuantActIq8r, halo_rad_gate_had_quant_i8g, nullptr, nullptr, nullptr, halo_shape_gate_quant_fp8, nullptr),

/* ---------------------------------------------------------------------------------- sampling
 *
 * spec §13 requires sampling on device. This is the only implementation of sample_chain (libref
 * implements docs/OPS.md's host stages), so there is nothing to compare it against. */


/* Non-AR rmsnorm_quant_i8{,g} live in libgeneric/gen_rmsnorm_quant_i8.hip. */

/* The prologue and the cache store in one launch: a k (or v) head's block ends holding its token's
 * finished head, so it writes it into the cache too, converted as kv_store converts it. Saves the
 * store's launch a layer, which at decode is most of its cost. */


/* The same into a bf16 cache: the store is the values kv_store_bf16 copies. */

/* Reads its weight's stored bytes, whatever form the weight's GEMM gave them (RAD_LAYOUT_ANY). */
ROW_DEV("prefetch", "prefetch", "misc",
    "read a weight's leading bytes, 16 a lane over 64 workgroups, so the next kernel streaming the weight finds them in the 64 MB on-die cache; meant for a second lane beside a collective",
    "any weight, any stored form; `bytes` clamped to what the tensor states",
    "any",
    HALO_PRIO_ONLY, cPrefetch, ROW(tPrefetch), nullptr, nullptr, nullptr, halo_rad_prefetch, nullptr, halo_rad_layout_any, nullptr, nullptr, nullptr),

ROW_DEV("ar_rmsnorm_quant_i8", "ar_rmsnorm_quant_i8", "quant",
    "the two-rank exact all-reduce and the junction after it -- post-norm of the reduced sum, residual add, scalar, RMS norm and quant_act_i8's quantiser -- in one kernel",
    "exactly 2 ranks; n a multiple of 16, x unpitched (it is the message); one block a row; exact wire",
    "bf16 in, int8 out in the w4a8 GEMM's fragment order with an f32 per-row scale; the reduced sum rounded to bf16 as the standalone exact all-reduce stores it",
    HALO_PRIO_ONLY, cArRmsNormQuantI8, ROW(tAr), nullptr, halo_rad_ar_ln_init, halo_rad_ar_fini, halo_rad_ar_rmsnorm_quant_i8),

/* Its quant_act_i8g twin: the two-rank kernel with rmsnorm_quant_i8g's epilogue. No four-rank
 * form yet; a four-rank caller finds no row and issues the all-reduce apart. */
ROW_DEV("ar_rmsnorm_quant_i8g", "ar_rmsnorm_quant_i8g", "quant",
    "the two-rank exact all-reduce and the junction after it -- post-norm of the reduced sum, residual add, scalar, RMS norm and quant_act_i8g's quantiser -- in one kernel",
    "exactly 2 ranks; n a multiple of 128, x unpitched (it is the message); one block a row; exact wire; out_bf16 may be x's own buffer",
    "bf16 in, int8 out row-major with an f32 scale per (row, 128 columns); the reduced sum rounded to bf16 as the standalone exact all-reduce stores it",
    HALO_PRIO_ONLY, cArRmsNormQuantI8g, ROW(tAr), nullptr, halo_rad_ar_ln_init, halo_rad_ar_fini, halo_rad_ar_rmsnorm_quant_i8g),

/* Its arithmetic is the four-rank exact all-reduce's fold followed by the two-rank form's
 * junction, each the code those two run, in every form (one-shot, tail, split). halo_selftest's
 * case of the same name holds each form byte for byte to all_reduce + rmsnorm_quant_i8 on a
 * four-card box. */
ROW_DEV("ar_rmsnorm_quant_i8_4rank", "ar_rmsnorm_quant_i8", "quant",
    "the four-rank exact one-shot all-reduce and the junction after it -- post-norm of the reduced sum, residual add, scalar, RMS norm and quant_act_i8's quantiser -- in one kernel",
    "exactly 4 ranks; n a multiple of 16, x unpitched (it is the message); a block owns whole rows; exact wire; one-shot ((ranks - 1) x the message a rank) -- for decode heights; from 5 to 32 rows (axis `tail`) the standalone two-shot with the junction as its tail; with `sp` the all-reduce split around the junction (reduce-scatter, the junction on this rank's rows, all-gather of the int8 codes), a block per local row, P2P",
    "bf16 in, int8 out in the w4a8 GEMM's fragment order with an f32 per-row scale; the reduced sum rounded to bf16 as the standalone exact all-reduce stores it",
    HALO_PRIO_ONLY, cArRmsNormQuantI84, ROW(tArQ84), nullptr, halo_rad_ar_hc_wide_init, halo_rad_ar_fini, halo_rad_ar_rmsnorm_quant_i8_4rank, nullptr, nullptr, nullptr, nullptr),

/* Unvalidated: the DPP row_xmask form of the fused all-reduce (the halo_xor_lane exchanges in
 * halo_ar_ln_had_quant_i8.hip) is compile-verified only, not measured or correctness-gated. */
ROW_DEV("ar_ln_had_quant_i8", "ar_ln_had_quant_i8", "quant",
    "the two-rank all-reduce and the residual add, RMS norm, block Hadamard and per-row int8 quantisation that always follow it, in one kernel; the all-reduce's bf16 output never exists [UNVALIDATED: DPP row_xmask rewrite never correctness-gated]",
    "exactly 2 ranks; K a multiple of 128 and K*2 16B-aligned; rotation width a power of two dividing the per-rank K; K*4 bytes must fit LDS; a block owns whole ROWS, so the block count is clamped to M; residual and out_bf16 may be null",
    "bf16 in, int8 out with an f32 per-row scale carrying 1/sqrt(had), optional bf16 out",
    HALO_PRIO_ONLY, cArLnHadQuantI8, ROW(tAr), nullptr, halo_rad_ar_ln_init, halo_rad_ar_fini, halo_rad_ar_ln_had_quant_i8, nullptr, nullptr, nullptr, halo_shape_ar_ln_had_quant_i8),

ROW_DEV("ar_rmsnorm_quant_fp8", "ar_rmsnorm_quant_fp8", "quant",
    "the two-rank all-reduce and the residual add, RMS norm and block-scaled fp8 quantisation that always follow it, in one kernel; the all-reduce's output is never read back",
    "exactly 2 ranks; n a multiple of 8 and x unpitched, because x is the message and a block pushes its rows as 16B words; group 128; a block owns whole ROWS, so the block count is clamped to M; either wire, chosen by `wire` -- the rotated 6-bit payload additionally needs n to be a multiple of 512, so that a chunk never straddles a row; residual and out_bf16 may be null",
    "bf16 in, E4M3 out with an f32 scale per (row, 128 columns) and an optional bf16 out; codes taken over the BF16-ROUNDED norm output, and the reduced sum rounded to bf16 exactly as the standalone all-reduce of the SAME wire stores it -- byte-identical to the pair it replaces",
    HALO_PRIO_ONLY, cArRmsNormQuantFp8, ROW(tAr), nullptr, halo_rad_ar_ln_init, halo_rad_ar_fini, halo_rad_ar_rmsnorm_quant_fp8, nullptr, nullptr, nullptr, halo_shape_ar_rmsnorm_quant_fp8, nullptr, halo_fuse_ar_rmsnorm_quant_fp8),

ROW_DEV("ar_rmsnorm_had_quant_i8g", "ar_rmsnorm_had_quant_i8g", "quant",
    "the two-rank all-reduce and the residual add, RMS norm, 128-wide Hadamard and per-(row, 128) int8 quantisation that always follow it, in one kernel; the all-reduce's output is never read back",
    "exactly 2 ranks; n a multiple of 128 (a rotation block cannot straddle a row) and x unpitched; group 128; a block owns whole ROWS, so the block count is clamped to M; either wire, chosen by `wire` -- the rotated 6-bit payload additionally needs n to be a multiple of 512; residual and out_bf16 may be null",
    "bf16 in, int8 out with an f32 scale per (row, 128 columns) and an optional bf16 out of the UNROTATED norm output; x and the residual are ar_rmsnorm_quant_fp8's bytes, and the codes rmsnorm_had_quant_i8g's over the same norm output",
    HALO_PRIO_ONLY, cArRmsNormHadQuantI8g, ROW(tAr), nullptr, halo_rad_ar_ln_init, halo_rad_ar_fini, halo_rad_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, halo_shape_ar_rmsnorm_had_quant_i8g),

ROW_DEV("ar_rmsnorm_had_quant_iq8r", "ar_rmsnorm_had_quant_i8g", "quant",
    "ar_rmsnorm_had_quant_i8g at IQ8R's group: each 128-wide half of a 256-column group rotated on its own, one int8 scale for the pair",
    "exactly 2 ranks; n a multiple of 256 and group 256; otherwise as ar_rmsnorm_had_quant_i8g",
    "bf16 in, int8 out with an f32 scale per (row, 256 columns) and an optional bf16 out of the UNROTATED norm output; x and the residual are ar_rmsnorm_quant_fp8's bytes, and the codes rmsnorm_had_quant_iq8r's over the same norm output",
    HALO_PRIO_ONLY, cArRmsNormHadQuantIq8r, ROW(tAr), nullptr, halo_rad_ar_ln_init, halo_rad_ar_fini, halo_rad_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, halo_shape_ar_rmsnorm_had_quant_i8g),

ROW_DEV("ar_rmsnorm_post_quant_fp8", "ar_rmsnorm_post_quant_fp8", "quant",
    "the two-rank all-reduce, a post-norm of the reduced sum, the residual add, RMS norm and block-scaled fp8 quantisation in one kernel: a sandwich-norm junction (Gemma 3)",
    "exactly 2 ranks, the exact wire; n a multiple of 8 and x unpitched; group 128; a block owns whole rows; the residual is required",
    "bf16 in, E4M3 out with an f32 scale per (row, 128 columns); x receives the reduced sum",
    HALO_PRIO_ONLY, cArRmsNormQuantFp8, ROW(tAr), nullptr, halo_rad_ar_ln_init, halo_rad_ar_fini, halo_rad_ar_rmsnorm_quant_fp8, nullptr, nullptr, nullptr, nullptr),

ROW_DEV("ar_hc_write", "ar_hc_write", "norm",
    "the two-rank all-reduce and the gated residual's write that always follows it, in one kernel: h[s] += inj[s] * y over the reduced y",
    "exactly 2 ranks; n a multiple of 8 and y unpitched, because y is the message and a block pushes it as 16B words; the stream pitch a multiple of 8; hc 2..8; either wire, chosen by `wire` -- the rotated 6-bit payload additionally needs M*n to be a multiple of 64",
    "bf16 throughout; the sum rounded to bf16 exactly as the standalone all-reduce of the SAME wire stores it and the write in hc_write's arithmetic over that bf16 value -- byte-identical to the pair it replaces",
    HALO_PRIO_ONLY, cArHcWrite, ROW(tAr), nullptr, halo_rad_ar_ln_init, halo_rad_ar_fini, halo_rad_ar_hc_write, nullptr, nullptr, nullptr, halo_shape_ar_hc_write),

ROW_DEV("ar_hc_write_4rank", "ar_hc_write", "norm",
    "the four-rank exact all-reduce and the gated residual's write that follows it, in one kernel: h[s] += inj[s] * y over the reduced y",
    "exactly 4 ranks, all peer-accessible; exact wire only; n a multiple of 8 and y unpitched, because y is the message and a block pushes it as 16B words; the stream pitch a multiple of 8; hc 2..8; the wide one-shot's handshake, slots and block partition, on an instance keyed by its own M bound -- the wide family's flag/seq/slot discipline is what lets it share a stream, or an instance where the keys agree, with the plain all-reduce; cudagraph-safe",
    "bf16 throughout; the sum in fp32 in ascending rank order and rounded to bf16 exactly as the four-rank exact all-reduce stores it, and the write in hc_write's arithmetic over that bf16 value -- byte-identical to the pair it replaces",
    HALO_PRIO_ONLY, cArHcWrite4, ROW(tAr), nullptr, halo_rad_ar_hc_wide_init, halo_rad_ar_fini, halo_rad_ar_hc_write_4rank, nullptr, nullptr, nullptr, halo_shape_ar_hc_write),

ROW_DEV("ar_gather_hc_write", "ar_gather_hc_write", "norm",
    "moe_gather folded in front of ar_hc_write: each block sums its words' tokens back from the routed experts' rows, keeps the result as its message, and then reduces and writes exactly as ar_hc_write does",
    "exactly 2 ranks; n a multiple of 8, y unpitched and y_expert's pitch a multiple of 8, because both move as 16B words; top_k <= 64; the stream pitch a multiple of 8; hc 2..8; either wire, chosen by `wire` -- the rotated 6-bit payload additionally needs M*n to be a multiple of 64 and builds its slot table in LDS, widening the grid until a block's table fits",
    "bf16 throughout; the gather's sums and narrows are moe_gather's (round-to-nearest-even, the shared arm's product rounded before the add), the reduction and the write ar_hc_write's on the same wire -- byte-identical to the three kernels it replaces",
    HALO_PRIO_ONLY, cArGatherHcWrite, ROW(tAr), nullptr, halo_rad_ar_ln_init, halo_rad_ar_fini, halo_rad_ar_gather_hc_write, halo_rad_ar_gather_hc_write_scratch, nullptr, nullptr, halo_shape_ar_gather_hc_write, nullptr, halo_fuse_ar_gather_hc_write),

ROW_DEV("ar_gather_hc_write_4rank", "ar_gather_hc_write", "norm",
    "moe_gather folded in front of the four-rank ar_hc_write: each block sums its words' tokens back from the routed experts' rows, keeps the result as its message and pushes it, and then reduces and writes exactly as ar_hc_write_4rank does",
    "exactly 4 ranks, all peer-accessible; exact wire only; n a multiple of 8, y unpitched and y_expert's pitch a multiple of 8, because both move as 16B words; top_k <= 64; the stream pitch a multiple of 8; hc 2..8; the wide one-shot's handshake and slots, on an instance keyed by its own M bound as ar_hc_write_4rank's is; the grid widened until a block's slot table fits in LDS, or the inverse table in the scratch where that would take more blocks than the reduction asks for; cudagraph-safe",
    "bf16 throughout; the gather's sums and narrows are moe_gather's (round-to-nearest-even, the shared arm's product rounded before the add), the sum in fp32 in ascending rank order and rounded to bf16 exactly as the four-rank exact all-reduce stores it, and the write in hc_write's arithmetic over that bf16 value -- byte-identical to the three kernels it replaces",
    HALO_PRIO_ONLY, cArGatherHcWrite4, ROW(tAr), nullptr, halo_rad_ar_hc_wide_init, halo_rad_ar_fini, halo_rad_ar_gather_hc_write_4rank, halo_rad_ar_gather_hc_write_scratch, nullptr, nullptr, halo_shape_ar_gather_hc_write, nullptr, halo_fuse_ar_gather_hc_write),

/* The prologue and the fp8 cache store in one launch: a k head's block already holds its token's
 * rotated k one element per lane, so the store is two byte writes per lane. */


/* The prologue and the streamed store in one launch: the mirror for every token, the ring only
 * where the block is resident. The pair's operands, plus the map and the mirror. */


/* The same fold into a bf16 streamed group: the default `--kv-cache-dtype`, where both planes hold
 * the rotated k and v themselves, as kv_store_streamed_bf16 writes them. */

/* The fold into an fp8_v4 cache: E4M3 K, int4 V in groups of 32 (a wave) with f16 scales. */
ROW_DEV_NOTUNE("qk_norm_rope_gate_kv_store_fp8v4", "qk_norm_rope_gate_kv_store", "attn",
    "qk_norm_rope_gate, and kv_store into an fp8_v4 paged cache from the same launch",
    "qk_norm_rope_gate's shapes; cache exactly [n_blocks, kv_heads, block_size, 25*head_dim/16], head_dim a multiple of 32, one slot a row; a negative or out-of-range slot stores nothing",
    "bf16 in and out, E4M3 K and int4 V with f16 scales, i32 slot mapping",
    HALO_PRIO_ONLY, cQkNormRopeGateKvFp8v4, halo_rad_qk_norm_rope_gate_kv_store_fp8v4, nullptr, nullptr, nullptr, nullptr),

/* The fold into a k6_v4 cache: int6 K and int4 V in groups of 32 (a wave) with f16 scales. */
ROW_DEV_NOTUNE("qk_norm_rope_gate_kv_store_k6v4", "qk_norm_rope_gate_kv_store", "attn",
    "qk_norm_rope_gate, and kv_store into a k6_v4 paged cache from the same launch",
    "qk_norm_rope_gate's shapes; cache exactly [n_blocks, kv_heads, block_size, 22*head_dim/16], head_dim a multiple of 32, one slot a row; a negative or out-of-range slot stores nothing",
    "bf16 in and out, int6 K and int4 V with f16 scales, i32 slot mapping",
    HALO_PRIO_ONLY, cQkNormRopeGateKvK6v4, halo_rad_qk_norm_rope_gate_kv_store_k6v4, nullptr, nullptr, nullptr, nullptr),

/* The same fold into a bf16 cache: the store is the two values the pair's kv_store_bf16 copies. */

/* pair_argmax, the sandwich-norm joins and expert_scale. The joins and expert_scale have no
 * opd_shape: libref has no row for them, and tests/halo_emu holds their source to the replaced chain
 * bit for bit on the host. pair_argmax is described as libref describes it. */
/* LiLiCorr's correlator: a few microseconds of a draft step each (halo_lili.hip). */

/* pair_argmax, the sandwich-norm joins and expert_scale. The joins and expert_scale have no
 * opd_shape: libref has no row for them, and tests/halo_emu holds their source to the replaced chain
 * bit for bit on the host. pair_argmax is described as libref describes it. */









/* Runtime LoRA, the scalar f32 rows (halo_lora_bf16.hip). No opd_shape: libref describes both ops,
 * so rad-kbench draws the same operands for this row as for the oracle (`slot` in [0, S], S a base
 * row). Not concurrent (rad_kernel_concurrent below). Below the tiled rows, which serve every dtype
 * but f16/f32 activations (HALO_PRIO_LORA_TILED). */
ROW_DEV_NOTUNE("lora_shrink_scalar", "lora_shrink", "gemm",
    "t = x A[slot]^T per row, base rows untouched: one block a row, one wave a column, the k of a lane in order and a fixed xor butterfly across the wave",
    "any M and K, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of a, a_scale and t honoured",
    "bf16 / f16 / f32 a, or fp8_e4m3 / fp8_e5m2 / i8 a with its f32 scale stream; bf16 lora_a; i32 slot; f32 t",
    HALO_PRIO_LORA_SCALAR, cLoraShrink, halo_rad_lora_shrink),
ROW_DEV_NOTUNE("lora_expand_scalar", "lora_expand", "gemm",
    "y += scale * (t B[slot]^T) per row, base rows neither read nor written: one thread an output, j in order",
    "any M and N, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of t and y honoured",
    D_57,
    HALO_PRIO_LORA_SCALAR, cLoraExpand, halo_rad_lora_expand),
/* Runtime LoRA, the tiled rows. The grid is row tiles, a tile of base rows leaves on one ballot,
 * and a mixed tile runs one pass per distinct slot; shrink's summation order is fixed by K and R
 * (sh_plan), and expand computes the scalar row's bytes. The shrink split keeps its partials in the
 * op's scratch (the hook sizes it for the band) and its arrival counters in a block keyed on `t`. */
ROW_DEV_NOTUNE("lora_shrink_wmma", "lora_shrink", "gemm",
    "t = x A[slot]^T per row, base rows untouched: WMMA bf16 over 16-row x 16-j tiles, K in 32-wide steps over 4 waves and a K split fixed by K and R, one pass a distinct slot of a tile",
    "any M and K, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of a and t honoured, 16-byte loads where the rows are aligned",
    "bf16 a; bf16 lora_a; i32 slot; f32 t",
    HALO_PRIO_LORA_TILED, cLoraShrinkWmma, halo_rad_lora_shrink_wmma, halo_rad_lora_shrink_wmma_scratch),
ROW_DEV_NOTUNE("lora_shrink_wmma_q", "lora_shrink", "gemm",
    "lora_shrink_wmma over fp8 / i8 codes: each code is exact in bf16, and each 32-wide step's partial is scaled by its group's f32 scale",
    "any M and K, a scale group that is a multiple of 32 (or one group across K), 1 <= R <= 65536, 1 <= S <= 2^20; strides of a, a_scale and t honoured",
    "fp8_e4m3 / fp8_e5m2 / i8 a with its f32 scale stream; bf16 lora_a; i32 slot; f32 t",
    HALO_PRIO_LORA_TILED, cLoraShrinkWmmaQ, halo_rad_lora_shrink_wmma, halo_rad_lora_shrink_wmma_scratch),
ROW_DEV_NOTUNE("lora_expand_tiled", "lora_expand", "gemm",
    "y += scale * (t B[slot]^T) per row, base rows neither read nor written: 32-row x 128-column tiles, B[slot]'s slab staged in LDS once a tile, the scalar row's j-ascending order an output",
    "any M and N, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of t and y honoured",
    D_57,
    HALO_PRIO_LORA_TILED, cLoraExpand, halo_rad_lora_expand_tiled),
/* The generators' expand (lora_expand_mm): the same delta on the WMMA, for passes of many rows of
 * one adapter, where the exact row's scalar sum is most of the adapter's cost. */
ROW_DEV_NOTUNE("lora_expand_mm_wmma", "lora_expand_mm", "gemm",
    "y += scale * (bf16(t) B[slot]^T) per row, base rows neither read nor written: WMMA bf16 over 64-row x 64-column tiles, four waves of 2 x 2 16 x 16 tiles, one pass a distinct slot of a tile",
    "any M and N, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of t and y honoured, 16-byte pool loads where B's rows are aligned",
    D_57,
    HALO_PRIO_LORA_TILED, cLoraExpand, halo_rad_lora_expand_mm),
ROW_DEV_NOTUNE("attn_prefix_self_h128_bf16", "attn_prefix_self", "attn",
    "attention over a paged prefix and the pass's own rows, causal over the own rows or not",
    "head_dim 128, 1..8 query heads a KV head, a flat grid over the sequences' query blocks; the int8 Q.K form (k_i8 / k_scale) at 1 only; the fp8 P.V form (v_scale) at 1 without a prefix",
    "bf16 q/k/v/out and cache, bf16 operands, fp32 accumulate; or i8 Q.K codes, i32 accumulate; or E4M3 V codes and P, fp32 accumulate",
    HALO_PRIO_ONLY, cAttnPrefixSelf, halo_rad_attn_prefix_self),

ROW_DEV_NOTUNE("attn_dense_h128_bf16", "attn_dense", "attn",
    "dense varlen attention over cu_seqlens, causal or bidirectional",
    "head_dim 128, 1..8 query heads a KV head",
    D_20,
    HALO_PRIO_ONLY, cAttnDenseH128, halo_rad_attn_dense_h128),

ROW_DEV_NOTUNE("attn_cross_h128_bf16", "attn_cross", "attn",
    "dense varlen attention with the keys bounded apart from the queries (cross attention)",
    "head_dim 128, 1..8 query heads a KV head; attn_dense_h128's kernel",
    D_20,
    HALO_PRIO_ONLY, cAttnDenseH128, halo_rad_attn_cross),

ROW_DEV_NOTUNE("attn_cross_h64_bf16", "attn_cross", "attn",
    "dense varlen attention with the keys bounded apart from the queries (cross attention)",
    "head_dim 64, 1/2/4/7/8 query heads a KV head; attn_dense_h128's kernel at 64",
    D_20,
    HALO_PRIO_ONLY, cAttnCrossH64, halo_rad_attn_cross),


ROW_DEV_NOTUNE("attn_dense_h384_bf16", "attn_dense", "attn",
    "one 384-wide head over every row of a segment: an image encoder's mid-block attention",
    "head_dim 384 split across eight waves, 16 queries a workgroup",
    D_20,
    HALO_PRIO_ONLY, cAttnDenseH384, halo_rad_attn_dense_wide),

ROW_DEV_NOTUNE("attn_dense_h512_bf16", "attn_dense", "attn",
    "one 512-wide head over every row of a segment: an image encoder's mid-block attention",
    "head_dim 512 split across eight waves, 16 queries a workgroup",
    D_20,
    HALO_PRIO_ONLY, cAttnDenseH512, halo_rad_attn_dense_wide),

ROW_DEV_NOTUNE("attn_dense_h768_bf16", "attn_dense", "attn",
    "one 768-wide head over every row of a segment: an image encoder's mid-block attention",
    "head_dim 768 split across eight waves, 16 queries a workgroup",
    D_20,
    HALO_PRIO_ONLY, cAttnDenseH768, halo_rad_attn_dense_wide),

ROW_DEV_NOTUNE("attn_dense_h1152_bf16", "attn_dense", "attn",
    "one 1152-wide head over every row of a segment: an image decoder's mid-block attention",
    "head_dim 1152 split across eight waves, 16 queries a workgroup",
    D_20,
    HALO_PRIO_ONLY, cAttnDenseH1152, halo_rad_attn_dense_wide),

ROW_DEV_NOTUNE("conv2d_nhwc_bf16", "conv2d_nhwc", "conv",
    "an image convolution as an implicit GEMM over (tap, cin), the weight stored tap-major",
    "128 pixels x 64 or 128 output channels a block, 64 K a stage; cin % 8 != 0 takes a direct kernel",
    "bf16 image, weight and bias, fp32 accumulate, one rounding",
    HALO_PRIO_ONLY, cLiliFactor, halo_rad_conv2d_nhwc, nullptr, halo_rad_layout_conv_tap, halo_rad_relayout_conv_tap, nullptr, halo_rad_unrelayout_conv_tap),


/* -------------------------------------------------------------------------- audio generation */
ROW_DEV_NOTUNE("conv1d_bf16", "conv1d", "conv",
    "a 1-D convolution over sequences as an implicit GEMM over (tap, cin), the weight tap-major",
    "128 rows x 64 or 128 output channels a block, 64 K a stage; cin % 8 != 0 or cout < 16 takes a direct kernel",
    "bf16 rows, weight, bias and residual, fp32 accumulate, one rounding; act none, tanh or clamp",
    HALO_PRIO_ONLY, cLiliFactor, halo_rad_conv1d, nullptr, halo_rad_layout_conv1d_tap, halo_rad_relayout_conv1d_tap, nullptr, halo_rad_unrelayout_conv1d_tap),


ROW_DEV_NOTUNE("conv_t1d_bf16", "conv_t1d", "conv",
    "a transposed 1-D convolution as one implicit GEMM a phase over its one or two taps, the weight phase-major",
    "128 input rows x 64 or 128 output channels a block, a grid slice a phase; cin % 8 == 0",
    "bf16 rows, weight and bias, fp32 accumulate, one rounding",
    HALO_PRIO_ONLY, cLiliFactor, halo_rad_conv_t1d, nullptr, halo_rad_layout_convt_phase, halo_rad_relayout_convt_phase, nullptr, halo_rad_unrelayout_convt_phase),

ROW_DEV_NOTUNE("quant_cols_fp8_bf16", "quant_cols_fp8", "quant",
    "E4M3 codes with one scale per column over every row: two passes, column maxima over 32 row chunks then the codes",
    "n a multiple of 8, a thread eight columns; the chunks' maxima in scratch",
    "bf16 in, E4M3 out at its own pitch, f32 scale per column",
    HALO_PRIO_ONLY, cQuantCols, halo_rad_quant_cols_fp8, halo_rad_quant_cols_fp8_scratch),

ROW_DEV_NOTUNE("vsa_select_h128_bf16", "vsa_select", "attn",
    "video sparse attention's tile selection: f32 tile means of q, k (and v), f32 tile scores, the top k video tiles of each video query tile ascending, and the coarse softmax over the tiles times the v means",
    "head_dim 128, 4 x 4 x 4 tiles, at most 3072 tiles; the k and v means of a group of heads in scratch, eight (four above 1536 tiles) query tiles a workgroup",
    "bf16 q / k / v / coarse, i32 segs / geom / sel; f32 means, scores and softmax",
    HALO_PRIO_ONLY, cVsa, halo_rad_vsa_select, halo_rad_vsa_select_scratch),

ROW_DEV_NOTUNE("attn_vsa_h128_bf16", "attn_vsa", "attn",
    "block-sparse attention over the selected 64-row tiles, with the gated coarse term",
    "head_dim 128, 4 x 4 x 4 tiles, a workgroup two query tiles of one head walking the merge of their key tiles, each tile's rows computed from the geometry; the int8 Q.K form (k_i8 / k_scale)",
    "bf16 q / k / v / coarse / gate / out, i32 segs / geom / sel; bf16 operands, fp32 accumulate; or i8 Q.K codes, i32 accumulate; or E4M3 V codes and P, fp32 accumulate",
    HALO_PRIO_ONLY, cVsa, halo_rad_attn_vsa),

/* ------------------------------------------------------------------- a video latent upscaler */
ROW_DEV_NOTUNE("conv3d_ndhwc_bf16", "conv3d_ndhwc", "conv",
    "a 3 x 3 x 3 video convolution as an implicit GEMM over (tap, cin): the weight stored tap-major and read into registers, the voxels' tap neighbours staged through LDS",
    "128 voxels x 128 output channels a block, 64 K a stage; k = kt = 3, cin % 8 == 0 (a multiple of 64 decodes the tap once per cin / 64 stages); row pitches honoured, res may alias y",
    "bf16 voxels, weight and residual, bf16 or f32 bias, fp32 accumulate",
    HALO_PRIO_ONLY, cConv3d, halo_rad_conv3d_ndhwc, nullptr, halo_rad_layout_conv3d_tap, halo_rad_relayout_conv3d_tap, nullptr, halo_rad_unrelayout_conv3d_tap),

/* ------------------------------------------------------------------- Inkling 2 & DFlash2 fusions */
ROW_DEV_NOTUNE("dflash_conv_had_quant_i8g_bf16", "dflash_conv_had_quant_i8g", "dflash",
    "fused DFlash2 prepare conv, 128-wide FWHT and symmetric int8 activation quantisation",
    "T 1..65535, hidden_size a multiple of 128, taps 2 or 4, pow2 group_size 4..128, quant group 128 or 256",
    "bf16 x / delta / base in, int8 codes and f32 per-group scales out; byte-identical to dflash_conv followed by had_quant_act_i8g",
    HALO_PRIO_ONLY, cDflashConvHadQuantI8g, halo_rad_dflash_conv_had_quant_i8g, nullptr, nullptr,
    nullptr, halo_shape_dflash_conv_had_quant_i8g),

ROW_DEV_NOTUNE("dflash_conv_add_rmsnorm_bf16", "dflash_conv_add_rmsnorm", "dflash",
    "fused DFlash2 finish conv, in-place residual add and RMSNorm",
    "T 1..65535, hidden_size a multiple of 32, taps 2 or 4, pow2 group_size 1..256, disjoint src / x / y",
    "bf16 src / delta / base in, bf16 x inout, f32 or bf16 w in, bf16 y out; byte-identical to dflash_conv followed by add_rmsnorm",
    HALO_PRIO_ONLY, cDflashConvAddRmsNorm, halo_rad_dflash_conv_add_rmsnorm, nullptr, nullptr,
    nullptr, halo_shape_dflash_conv_add_rmsnorm),

ROW_DEV_NOTUNE("loop_ctl_bf16", "loop_ctl", "elem",
    "Inkling 2 fused controller: two weightless RMS norms, down projection into f32 scratch, gain and forget projections, tanh and gated blend",
    "M <= 16, n <= 8192, rank <= 256; two chained launches",
    "bf16 x, msg, w_down, w_gain, w_forget and y",
    HALO_PRIO_ONLY, cLoopCtl, halo_rad_loop_ctl, halo_rad_loop_ctl_scratch, nullptr, nullptr, halo_shape_loop_ctl),

ROW_DEV_NOTUNE("loop_ctl_blend_bf16", "loop_ctl_blend", "elem",
    "Inkling 2 controller elementwise tail: (1 - tanh(fp)) * x + tanh(gp) * msg",
    "any M and n",
    "bf16 x, msg, gp, fp and y",
    HALO_PRIO_ONLY, cLoopCtlBlend, halo_rad_loop_ctl_blend, nullptr, nullptr, nullptr, halo_shape_loop_ctl_blend),

ROW_DEV_NOTUNE("kv_clip_norm_store_bf16", "kv_clip_norm_store", "attn",
    "Inkling 2 fused K L2 clip + V weightless RMS norm + paged bf16 KV cache scatter, 1 wave/head",
    "head_dim <= 256 (multiple of 4), block_size >= 1, kv_dtype bf16",
    "bf16 k, v, i32 slot, bf16 kv",
    HALO_PRIO_ONLY, cKvClipNormStoreBf16, halo_rad_kv_clip_norm_store, nullptr, nullptr, nullptr, halo_shape_kv_clip_norm_store),

ROW_DEV_NOTUNE("kv_clip_norm_store_i8", "kv_clip_norm_store", "attn",
    "Inkling 2 fused K L2 clip + V weightless RMS norm + paged int8 KV cache scatter, 1 wave/head",
    "head_dim <= 256 (multiple of 4), block_size >= 1, kv_dtype i8",
    "bf16 k, v, i32 slot, i8 kv",
    HALO_PRIO_ONLY, cKvClipNormStoreI8, halo_rad_kv_clip_norm_store, nullptr, nullptr, nullptr, halo_shape_kv_clip_norm_store),

ROW_DEV_NOTUNE("qr_l2_clip_bf16", "qr_l2_clip", "elem",
    "Inkling 2 fused Q and R per-group L2 clip with optional position tau, one wave per group",
    "any nq/gq/nr/gr",
    "bf16 xq, wq, xr, wr, yq, yr, optional i32 pos",
    HALO_PRIO_ONLY, cQrL2Clip, halo_rad_qr_l2_clip, nullptr, nullptr, nullptr, halo_shape_qr_l2_clip),

ROW_DEV_NOTUNE("attn_res_mix3_bf16", "attn_res_mix3", "norm",
    "Inkling 2 three-query block attention residuals sharing states and cur reads, optional gains",
    "n_state <= 15",
    "bf16 states/cur/y0..y2, f32 q0..q2, optional bf16/f32 w0..w2",
    HALO_PRIO_ONLY, cAttnResMixMulti, halo_rad_attn_res_mix3, nullptr, nullptr, nullptr, halo_shape_attn_res_mix3),

ROW_DEV_NOTUNE("attn_res_mix4_bf16", "attn_res_mix4", "norm",
    "Inkling 2 four-query block attention residuals sharing states and cur reads",
    "n_state <= 15",
    "bf16 states/cur/y0..y3, f32 q0..q3",
    HALO_PRIO_ONLY, cAttnResMixMulti, halo_rad_attn_res_mix4, nullptr, nullptr, nullptr, halo_shape_attn_res_mix4),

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
#undef D_24
#undef D_25
#undef D_26
#undef D_27
#undef D_28
#undef D_29
#undef D_30
#undef D_31
#undef D_32
#undef D_33
#undef D_34
#undef D_35
#undef D_36
#undef D_37
#undef D_38
#undef D_39
#undef D_40
#undef D_41
#undef D_42
#undef D_43
#undef D_44
#undef D_45
#undef D_46
#undef D_47
#undef D_48
#undef D_49
#undef D_50
#undef D_51
#undef D_52
#undef D_53
#undef D_54
#undef D_55
#undef D_56
#undef D_57


/* ================================================================================== the exports */

#ifndef HALO_BUILD_TARGET
#define HALO_BUILD_TARGET "gfx1150 gfx1151 gfx1152"
#endif

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libhalo",
    "0.1.0",
    "the RDNA 3.5 (gfx115x) WMMA kernel library, tuned on Strix Halo: paged and dense "
    "attention, gated delta net, all-reduce over P2P or a host-memory mailbox, skinny and tiled "
    "quantised GEMM, and the rotate-and-quantise fusions; op schemas, row names and stored weight "
    "layouts shared with libr4d",
    /* This build's code-object targets, spelled as `RadDeviceProps::arch` (see libr3d's kInfo). */
    HALO_BUILD_TARGET,
};

/* halo_record_dispatches' log, read by halo_emit (halo_emit.h). */
const void** halo_dispatch_log = nullptr;
int          halo_dispatch_cap = 0;
int          halo_dispatch_n   = 0;

extern "C" int halo_record_dispatches(const void** fns, int cap) {
    const int n = halo_dispatch_n;
    halo_dispatch_log = fns;
    halo_dispatch_cap = fns ? cap : 0;
    halo_dispatch_n   = 0;
    return n;
}

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_uses_generic(void) { return 1; }

/* libhalo serves RDNA 3.5 (gfx115x), and on it is preferred over libr3d: with no --kernels list the
 * loader takes libhalo.so ahead of libr3d.so (file-name order) and the first library with a row
 * supplies an op. RDNA 3 (gfx110x) is libr3d's alone. On a machine with no gfx115x card the loader
 * would already leave the device rows out (no code object fits), but the library would still load
 * and, coming first, fix the schema of every op it declares. Declining here keeps it out entirely,
 * so a gfx110x card gets libr3d.
 *
 * The test reads the KFD topology (gfx_target_version 110500..119999 is gfx1150 and up) rather
 * than asking a runtime, which open must not initialise. KFD lists only the cards the process may
 * open, so a container without /dev/kfd sees the CPU node alone. With no gfx115x card listed, or no topology at all, the library declines: rad-convert and the other tools
 * resolve kernels without the engine's code-object check, and a library for an absent card would
 * choose the stored form of every weight it has a row for. */
extern "C" int rad_plugin_open(void) {
    if (::access("/dev/kfd", R_OK | W_OK) != 0) return RAD_E_UNSUPPORTED;
    const char* root = "/sys/class/kfd/kfd/topology/nodes";
    DIR* d = opendir(root);
    if (!d) return RAD_E_UNSUPPORTED;
    bool halo = false;
    while (const dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        const std::string path = std::string(root) + "/" + e->d_name + "/properties";
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) continue;
        char key[64];
        unsigned long long v = 0;
        while (std::fscanf(f, "%63s %llu", key, &v) == 2)
            if (!std::strcmp(key, "gfx_target_version") && v >= 110500ull && v < 120000ull)
                halo = true;
        std::fclose(f);
    }
    closedir(d);
    return halo ? RAD_OK : RAD_E_UNSUPPORTED;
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

extern "C" int rad_kernel_count(void) {
    return (int)(sizeof(kKernels) / sizeof(kKernels[0])) + (int)host_twins().size();
}
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    const int base = (int)(sizeof(kKernels) / sizeof(kKernels[0]));
    if (i < 0 || i >= rad_kernel_count()) return nullptr;
    if (i < base) return &kKernels[i];
    return &host_twins()[(size_t)(i - base)].info;
}

/* Which rows touch nothing but their operands and scratch (rad_abi.h). The exceptions keep state
 * between launches keyed on the stream (arrival counters, split workspaces allocated once), so only
 * the stream's ordering keeps two launches from sharing it:
 *
 *   hc_* and mtp_enter  halo_hc_bf16.hip's mix counters, one block a stream
 *   gemm_w4a8_tiled,    the split tail's workspace and counters, one a (device, stream)
 *   gemm_w8a8_tiled
 *   every collective    the peer flags and exchange buffers the all-reduces own
 *
 * gemm_fp8a8_nt_m16's finisher counters are keyed on the stream and the output;
 * gemm_mxfp4a8_decode's (and gemm_mxfp4a8_decode_shortk's, the same entry) and
 * gemm_mxfp4a8_gated_gemv's split partials are the op's scratch and their arrival counters are keyed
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
        /* Each model-local entry validates metadata before its dependent data launch
         * (halo_nemotron_bf16.hip), as libr4d's. */
        "position_scale_", "ministral_rope_", "pixtral_rope_", "pixtral_merge_", "embed_attn_",
        "seg_mean_bf16_sum",
    };
    for (const char* p : kStateful)
        if (std::strncmp(k->name, p, std::strlen(p)) == 0) return 0;
    return 1;
}

/* Which rows can chain (RadKernelChainFn, rad_abi.h): every kernel their launch emits has a
 * chained form (halo_chain.h) the launch selects from the `chain` parameter. A row joins this list
 * only once all of its kernels have one.
 *
 * libhalo has no chained forms yet: the plain kernels land first, each family's chained form is
 * added (and its row named here) once the plain form is measured on gfx1151. libr4d's list at the
 * same point in halo_rows.cpp's source names the rows that will want one. */
/* Which rows can chain (rad_abi.h): libr4d's list, row for row. A row here whose libhalo launch has
 * no chained form yet emits its plain kernel, which the engine gives no record and keeps ordered by
 * the barrier bit, so the promise is safe before every launch has one; a launch gains the speedup
 * when it emits a kernel instantiated on `r4dchain` (halo_chain.h). */
extern "C" int rad_kernel_chain(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    static const char* const kChained[] = {
        "gemm_w4a8_nt_m64", "qkv_norm_rope_bf16",
        "qkv_norm_rope_kv_store_i8", "qkv_norm_rope_kv_store_bf16",
        /* the split-KV decode and its merge (halo_decode_launch_win); their prefill kernel stays
         * plain, and the backend chains only the kernels named r4dchain* */
        "attn_decode_h256_gqa2_i8", "attn_decode_h256_gqa2_bf16kv",
        "attn_qrow_decode_h256_gqa2_i8", "attn_qrow_decode_h256_gqa2_bf16kv",
        /* ...and their tree verify forms (O_TREE instances, the same launch) */
        "attn_qrow_tree_decode_h256_gqa2_i8", "attn_qrow_tree_decode_h256_gqa2_bf16kv",
        /* the fused junction: at two ranks its one-shot form at the decode width (a wider launch
         * stays plain), on the per-row, the grouped and the rotated int8 grids; at four ranks its
         * tail form (the two-shot with the junction after it) only */
        "ar_rmsnorm_quant_i8", "ar_rmsnorm_quant_i8g", "ar_rmsnorm_quant_i8_4rank",
        "ar_rmsnorm_had_quant_i8g", "ar_rmsnorm_had_quant_iq8r",
        /* the 31B's full layers: the windowed attention and its merge (halo_attn_paged_window.hip,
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
                "gemm_i8a8_nt_m16", "gemm_i8a8_quant_fp8", "gemm_i8a8_relu2_had_i8g", "quant_act_fp8", "quant_act_fp8_g32", "rmsnorm_bf16", "add_rmsnorm_bf16",
                "dsa_quant_pow2_e4m3", "kv_store_fp8ds",
                "relu2_clamped_bf16", "relu2_clamped_quant_fp8_g32", "relu2_clamped_had_quant_i8g",
                "wres_read_bf16", "wres_read_had_quant_i8g", "wres_read_had_quant_i8g_dual",
                "gdp_gate_norm_had_quant_i8g", "wres_write_bf16",
                "gdp_update_k128_bf16",
                "mqa_attn_sparse_h256_bf16", "mqa_attn_sparse_h256_fp8ds",
                "dsa_index_store_fp8", "dsa_token_score_fp8_h4", "dsa_token_select_nemo_i32",
        /* IQ8R's decode chain: the narrow GEMM, the activation quantiser and the fused norm,
         * gated and gate producers. Of their 128-group twins the gated and gate producers are
         * in (below, beside the trellis GEMMs they feed); the other two stay out: a quantiser
         * chained between two plain GEMMs measured slower (IQ4R-S-V4, 8 sequences: 77.4
         * against 76.5 ms). */
        "gemm_iq8r_nt_m16", "had_quant_act_iq8r", "rmsnorm_had_quant_iq8r",
        "gated_had_quant_iq8r", "gate_had_quant_iq8r",
        "gemm_bf16_nt_m16", "gemm_bf16_nt_m64",
        "ar_oneshot_4rank_exact", "ar_twoshot_4rank_exact",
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
        /* the weight read beside a collective (its blocks add before reading, halo_prefetch.hip) */
        "prefetch",
        /* Flash-Next's decode pass: the connection's fused read, the fused router and the
         * routed trellis GEMM at decode heights (their other forms stay plain), the computed
         * trellis's GEMV and 16-token tile, plain and gated, and the 128-group gated and gate
         * quantisers (the gated one for E4M3 codes too, which the w4 experts read) */
        "hc_read_e4m3", "hc_read_bf16", "router_gemm_topk_scatter_bf16", "router_sigmoid_gemm_topk_scatter_bf16", "moe_gemm_iqr", "moe_gemm_iqr_mod4",
        "gemm_iqr_nt_m64", "gemm_iqr_gated", "gated_had_quant_i8g", "gate_had_quant_i8g",
                "gdn_conv_recurrent_update_k128_v128_bf16", "gdn_conv_recurrent_update_had_k128_v128_bf16",
        /* ...and the connection's write folded into the two-rank all-reduce, alone and behind
         * the routed gather (the exact wire's kernels; the rotated wire's stay plain) */
        "ar_hc_write", "ar_gather_hc_write",
        /* the routed GEMM's other formats at decode heights (halo_moe.hip's decode band, the
         * sorted operand's down kernel among them) */
        "moe_gemm_w4a8", "moe_gemm_w4a8_mod4", "moe_gemm_mxfp4a8", "moe_mxfp4_relu2_fp8",
        "moe_gemm_i8a8", "moe_gemm_i8a8_mod4", "moe_gemm_w4a8i8", "moe_gemm_w4a8i8_mod4",
        /* the sparse-attention layers' selection: the pages' work list and tail store, the block
         * keys, the WMMA score, the per-query select (its split forms stay plain), and the
         * norm-rope-gate producers in front of the selection and of the attention */
        "qsa_score_bf16",
        "qsa_select_i32", "qk_norm_rope_gate",
        "qk_norm_rope_gate_kv_store_i8", "qk_norm_rope_gate_kv_store_bf16",
        /* ...and those layers' decode attention and its merge at Flash-Next's two geometries,
         * every cache layout (the forms with a gate folded into the merge stay plain) */
        "attn_decode_h256_gqa12_bf16kv", "attn_decode_h256_gqa12_i8",
        "attn_decode_h256_gqa6_bs4_bf16kv", "attn_decode_h256_gqa6_bs4_i8",
        /* ...and Qwen4-35B-A3B's at one rank (gqa 8, 4-token pages; the same body) */
        "attn_decode_h256_gqa8_bs4_bf16kv", "attn_decode_h256_gqa8_bs4_i8",
        /* ...and the dense layout's decode attention and merge at six query heads a KV head
         * (Qwen3.8-27B), the int8 and bf16 caches */
        "attn_decode_h256_gqa6_i8", "attn_decode_h256_gqa6_bf16kv",
        /* a layer's plain experts beside a quantised table: their bf16 routed GEMM with its run
         * map and the gated product between the pair, up to a decode step's routed slots */
        "moe_gemm_bf16", "silu_mul_bf16",
        /* the pass's single launches at decode heights: the n-gram ids, the connection's entry,
         * the rotary table, the n-gram block's gate, convolution and sum */
        "hc_enter_bf16", "rope_table_f32",
        "add_bf16", "mul_bf16",
        /* Inkling 2 and DFlash2 fused ops (halo_inkling.hip, halo_dflash_conv_fused.hip) */
        "dflash_conv_had_quant_i8g_bf16", "dflash_conv_add_rmsnorm_bf16",
        "loop_ctl_bf16", "loop_ctl_blend_bf16",
        "kv_clip_norm_store_bf16", "kv_clip_norm_store_i8", "qr_l2_clip_bf16",
        "attn_res_mix3_bf16", "attn_res_mix4_bf16",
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
};
    for (const char* p : kChained)
        if (std::strcmp(k->name, p) == 0) return 1;
    /* The host-mailbox twins (host_twins, --p2p off) of the two-rank fused writes: the same
     * launcher and kernels as the rows they are generated from, so the same chained forms. Only
     * these two: the other collectives' twins have not been run chained through the mailbox. */
    /* libhalo's own beyond libr4d's list: rows whose libhalo launch has a chained form where
     * libr4d's has none or folds the op elsewhere (the tp1 hc_write, the rotated int8 quantiser's
     * row beside quant_act_i8g's, the grouped GEMM's gather). */
    static const char* const kChainedHalo[] = { "hc_write_bf16", "hc_write_read_bf16",
                                                "hc_write_read_e4m3", "had_quant_act_i8g",
                                                "moe_gather_bf16", "plane_copy_bf16" };
    for (const char* p : kChainedHalo)
        if (std::strcmp(k->name, p) == 0) return 1;
    static const char* const kChainedHostTwins[] = { "ar_hc_write_host", "ar_gather_hc_write_host" };
    for (const char* p : kChainedHostTwins)
        if (std::strcmp(k->name, p) == 0) return 1;
    return 0;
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

extern "C" void halo_cfg_gemm(const RadArgs* a, HaloGemmCfg* out) {
    out->wv  = TUNE(a, tGemmSkinny, "wv");
    out->sk  = TUNE(a, tGemmSkinny, "sk");
    out->mb  = TUNE(a, tGemmSkinny, "mb");
    out->npw = TUNE(a, tGemmSkinny, "npw");
    out->nt  = TUNE(a, tGemmSkinny, "nt");
}

/* Maps a compiled tile arm to its (BM, BN) (see tGemmTiled); the only copy of this map. A call
 * checks `N % BN`, so a wrong BN here would silently compute a wrong answer. */
static void tile_bmbn(int arm, int prefill, HaloTileCfg* out) {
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

extern "C" void halo_cfg_tiled(const RadArgs* a, HaloTileCfg* out) {
    tile_bmbn(TUNE(a, tGemmTiled, "tile"), 0, out);
}
extern "C" void halo_cfg_prefill(const RadArgs* a, HaloTileCfg* out) {
    tile_bmbn(TUNE(a, tGemmPrefill, "tile"), 1, out);
}
extern "C" void halo_cfg_mxfp4_decode(const RadArgs* a, HaloMxDecCfg* out) {
    out->ks = TUNE(a, tGemmMxfp4Decode, "ks");
    out->bk = TUNE(a, tGemmMxfp4Decode, "bk");
    out->nt = TUNE(a, tGemmMxfp4Decode, "nt");
}
extern "C" void halo_cfg_mxfp4_tiled(const RadArgs* a, HaloMxTileCfg* out) {
    out->tn = TUNE(a, tGemmMxfp4Tiled, "tn");
}
extern "C" void halo_cfg_split(const RadArgs* a, HaloSplitCfg* out) {
    out->splits = TUNE(a, tAttnSplit, "splits");
}
/* Four-rank collectives of at least kArFenceFromElems elements take drain 1, every thread's full
 * system fence before the flag, instead of the per-wave store wait. Without it a peer has been seen
 * to read stale scratch on 4x R9700 behind an EPYC root complex: a prefill all-reduce at the first
 * reuse of a double-buffered slot, on a freshly started server. The publisher's single writeback
 * and Relaxed Ordering off do not prevent it; the fence does, and the mechanism below it is not
 * known. The threshold, 24 rows of a 5376-wide trunk, lies above every decode and verify height
 * and below every prefill chunk, so decode pays nothing (the fence would cost it about 0.7%) and a
 * four-rank prefill about 0.5-0.8%. Two ranks have their own handshake and never take it. The
 * bytes are the same either way; only when the flag goes out moves. */
static constexpr long long kArFenceFromElems = 131072;

extern "C" void halo_cfg_ar(const RadArgs* a, HaloArCfg* out) {
    out->nblocks  = TUNE(a, tAr, "nblocks");
    out->nthreads = TUNE(a, tAr, "nthreads");
    out->drain    = TUNE(a, tAr, "drain");
    out->acq      = TUNE(a, tAr, "acq");
    out->pub      = 1;                 /* not an axis; see the note at tAr */
    /* Operand 0 is the message on every collective that reads this (all_reduce's x, a junction's
     * [M, n] input, all_gather's source). */
    if (halo_geti_or(a, "world_size", a ? a->world_size : 1) == 4)
        out->drain = 1;
}
extern "C" int halo_cfg_ar_tail(const RadArgs* a) {
    return TUNE(a, tArQ84, "tail");
}
extern "C" int halo_cfg_prefetch_nb(const RadArgs* a) {
    return TUNE(a, tPrefetch, "nb");
}
extern "C" long halo_cfg_ar_ts_min(const RadArgs* a) {
    return (long)tune_i(a, tAr, NELEM(tAr), "ts_min");
}
extern "C" void halo_cfg_topk(const RadArgs* a, HaloTopkCfg* out) {
    out->rc  = 0;                      /* derived from pt1 at issue; see the note at tTopk */
    out->nch = TUNE(a, tTopk, "nch");
    out->pt1 = TUNE(a, tTopk, "pt1");
}
extern "C" void halo_cfg_mv(const RadArgs* a, HaloMvCfg* out) {
    out->rb = TUNE(a, tMv, "rb");
}
