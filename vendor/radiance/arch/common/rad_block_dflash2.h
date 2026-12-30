/* rad_block_dflash2.h -- the DFlash2 block-diffusion drafter, bf16.
 *
 * A small transformer that proposes a whole block of tokens in one forward pass. Compared with
 * the MTP head (rad_block_mtp_q.h):
 *
 *     MTP        depth d costs d chained forwards; round i+1 embeds round i's token.
 *     DFlash2    depth d costs one forward over d+1 positions: the anchor token plus d mask
 *                tokens are denoised together.
 *
 * So depth is nearly free here, and there is no `draft_pass`. Published acceptance is 4.10-5.46
 * versus MTP's 3.74-5.02 at 7 drafts.
 *
 * Since positions are proposed together, position l+1 does not know what position l chose. The
 * candidate selector (`dflash_select`) restores that dependence: each position keeps the draft
 * head's top K, a low-rank bilinear form scores edges between consecutive positions, and a greedy
 * walk picks one path.
 *
 * ============================== THE TWO PASSES ==============================
 *
 * Context pass, one row per committed token. The drafter does not run its layers over the
 * context; it turns the target's hidden states at five intermediate layers into its own K and V:
 *
 *     c  = fc(concat of the trunk's residual stream at layers 5, 19, 33, 47, 61)   [n_taps*n_embd]
 *     c  = hidden_norm(c)
 *     for each draft layer:  k|v = kv_proj(c);  k = k_norm(k) then rope;  kv_store(k, v)
 *
 * The taps and the `dflash_src` buffer they land in are the trunk's (qwen35_fp8.cpp).
 *
 * Query pass, one row per draft position, `block` = 1 + n_spec rows per sequence:
 *
 *     x = embed(anchor, mask, mask, ...)
 *     for each layer:
 *         h  = attn_norm(x);   coef = attn_conv_proj(h)
 *         h  = dflash_conv(h, coef[0:taps*NG], attn_conv_base[0])          <- prepare
 *         h  = o_proj(attention(q_proj(h), kv_proj(h)))                    <- non-causal, windowed
 *         h  = dflash_conv(h, coef[taps*NG:], attn_conv_base[1]);  x += h  <- finish
 *         h  = ffn_norm(x);    coef = ffn_conv_proj(h)
 *         h  = dflash_conv(h, coef[0:taps*NG], ffn_conv_base[0])
 *         h  = down(silu_mul(gate_up(h)))
 *         h  = dflash_conv(h, coef[taps*NG:], ffn_conv_base[1]);   x += h
 *     x = norm(x)
 *
 * then, over the mask rows of each block (offsets 1..block-1; the anchor at offset 0 is already
 * chosen and only conditions the rest), each predicting the token at its own position:
 *
 *     cand, unary = top_k(draft_head(x))          the candidates and their logits
 *     hp          = hidden_projection(x)          the selector's query, rank 256
 *     tokens      = dflash_select(cand, unary, hp, anchor, predecessor, successor)
 *
 * ============================== LILICORR ==============================
 *
 * Config::lili is NVIDIA's LiLiCorr backbone (Nemotron-3.5-Bolt's drafter): the same layers with a
 * learned sink logit a query head in the attention (attn_paged_sink, `attention_sink_bias`), and no
 * selector or draft head here. The query pass ends with the gather into `sel_h`; the plugin then
 * runs rad_block_lilicorr.h's correlator over those rows, which reads the target's own head.
 *
 * ============================== WHAT IS SHARED WITH THE TARGET ==============================
 *
 * The embedding table and lm_head. The checkpoint (81 tensors) ships neither, and
 * `mask_token_id` is an ordinary id in the target's vocabulary (248070 here), so there is no
 * separate mask embedding.
 *
 * The head reads the 2-bit copy of the lm_head, as the MTP head does (rad_block_mtp_q.h,
 * op_dlogits): the target verifies every draft with its own head, so a coarser draft costs only
 * acceptance, never an emitted token. Candidates are rescored against the target's head when it
 * is fp8 or int8 (op_drerank), so coarseness affects only which candidates are proposed. Where the
 * target's head is already narrow (Inkling 2's int8 head) the block reads that head itself
 * (w_thead) and keeps no copy.
 *
 * ============================== PLAIN NORMS ==============================
 *
 * The norms use `w`, not the trunk's `1 + w`: vLLM uses plain RMSNorm here, and the gains are all
 * positive and centred near one (hidden_norm 0.11..1.24, input_layernorm 0.05..1.70, k_norm
 * 0.32..2.53, final norm 2.45..5.25). So this geometry's `wadd` and `wadd_qk` are zero.
 *
 * ============================== SHARDING ==============================
 *
 * q/kv and gate_up shard by row, o and down by column with an all-reduce: ten collectives per
 * draft pass, each 5120 * block * 2 bytes (80 KiB at block 8), below the lossy wire's floor.
 * Fewer KV heads than ranks are replicated (drafter_geom's `kv_repl_ok`): each rank reads its
 * head's k/v rows at `kv_off` and keeps that head in its cache.
 *
 * fc              [n_embd, n_taps*n_embd], 262 MiB in fp8 at Qwen3.8's width, read whole by the
 *                   context pass every step. Split by rows over the ranks and all-gathered, and
 *                   kept bit for bit. Each rank hands over an equal share of c's columns
 *                   (n_embd / world) and computes the fewest whole 128-row scale blocks that cover
 *                   it (the 31B at tp 4: 1344 columns a rank inside 11 blocks, 1408 rows, against
 *                   42 blocks whole), a row span of the one stored weight
 *                   (DenseQ::declare_slice), so no reconvert. The GEMM takes its K split from
 *                   the whole width (OPS.md's `split_n`), so each output is summed as the unsplit
 *                   fc sums it, and the all-gather reads each rank's window out of its wider rows
 *                   (an input pitch) and writes c whole. A GEMM cannot write a column slice (the
 *                   narrow fp8 kernel's store is tight), which is why the windows are the
 *                   gather's to cut. One rank, or an fc off block fp8, keeps it whole.
 *
 * Replicated:
 *
 *   conv weights    projection and base kernel, 26 MiB a layer. The convolution spans the whole
 *                   replicated hidden row, so every rank needs every coefficient.
 *   codebooks       [n_vocab, 256], 127 MiB each, gathered by global token id. Only 128 rows are
 *                   read per pass; the cost is residency.
 *
 * Cost: the context pass is the expensive half (`fc` plus five KV projections read 3.4 GB over a
 * 2048-token prefill chunk). The attention window is 2048 tokens, so context rows further back
 * are never read and the scheduler need not compute them.
 */
#ifndef RAD_BLOCK_DFLASH2_H
#define RAD_BLOCK_DFLASH2_H

#include "rad_block_dflash_common.h"
#include "rad_spechub.h"   /* RAD_MTP_COUPLE_*: the coupling wire (--draft-coupling) */

#include <algorithm>
#include <climits>

namespace rad {
namespace arch {

struct Dflash2 {
    enum { MAX_LAYERS = 8 };

    /* The drafter config beyond its geometry, read by the plugin from `draft.*` metadata keys. */
    struct Config {
        int64_t n_taps   = 0;     /* how many trunk layers `fc` concatenates */
        int64_t block    = 0;     /* query rows a sequence: the anchor plus n_spec mask tokens */
        int64_t taps     = 2;     /* the convolution's */
        int64_t group    = 16;
        int64_t sel_rank = 256;   /* the codebooks' width */
        int64_t sel_topk = 16;    /* candidates kept per position */
        /* Propose a tree of `steps()` nodes instead of the selector's one path (`dflash_tree`,
         * rad_drafter_tree): best-first over the candidate lattice by path probability, each
         * edge's probability the softmax of its scores over the K candidates divided by
         * `tree_temp`. False: the greedy walk. */
        bool    tree      = false;
        double  tree_temp = 1.0;
        /* A tree's draft nodes a step, 0 for `steps()`. More than the block drafts is a wider tree
         * over the same lattice (its depth is still at most `steps()`); the proposal buffers, the
         * drafter's declared depth and the verify are this wide. */
        int64_t tree_nodes = 0;
        int64_t window   = 0;     /* sliding attention width, 0 for none */
        uint32_t full_mask    = 0; /* bit l set: layer l uses kv_full (window 0) */
        uint32_t no_rope_mask = 0; /* bit l set: layer l skips q/k rotary */
        int     causal   = 0;
        /* The target's embedding scale, applied to the query block as the drafter was trained
         * (dflash_config.input_embedding_scale): 1 for Qwen, sqrt(hidden) in bf16 for Gemma. */
        double  escale   = 1.0;
        /* The drafter's logit transform: `omul` multiplies the final norm's output, `scap` > 0 is
         * a tanh soft cap on the draft logits. 1 and 0 leave the logits as the head gives them. */
        double  omul     = 1.0;
        double  scap     = 0.0;
        /* `scap` taken after the selector adds its edge score to the unary logit rather than over
         * the draft logits (dflash_config.selector_softcap_mode "after_correction"). The greedy
         * walk takes each position's argmax of that sum, which an increasing cap leaves where it
         * is, so the unary logits stay uncapped and no cap op is declared; a tree and the coupled
         * walk weigh the scores themselves and are refused. */
        bool    cap_after = false;
        /* Candidates only from ids below this (the target's unpadded vocabulary): the head's rows
         * past it are filled with -1e30 before the top-K. 0: every row of the head. */
        int64_t vocab_real = 0;
        /* Replicate the 5 transformer layers across ranks (RAD_SHARD_NONE, no per-layer all_reduce)
         * while keeping embed and draft_head sharded. Eliminates 10 PCIe collectives per decode step. */
        bool    repl_layers = false;
        /* Bytes of the next GEMM's weight read into the cache beside each all-reduce of the query
         * pass (prefetch_beside, rad_arch.h); 0 reads none. */
        int64_t prefetch = 0;

        /* Also declare the short block's query pass (kShortBlock rows, or `short_rows`) for
         * --draft-short-from; an architecture that does not call rad_drafter_short_block leaves
         * it off and its graph as it was. A tree's selector at that block grows a tree of its own
         * over the shorter pass, `short_rows - 1` nodes or fewer. */
        int     short_block = 0;
        /* --draft-coupling: the temperature of the draft law Q the coupled walk samples from
         * (dflash_couple_propose's `q_temp`). Any value keeps the output exact; it only moves
         * acceptance, sum min(P, Q). */
        double  q_temp = 1.0;
        int64_t short_rows  = 0;
        /* The drafter's linears are served at i8a8h (DenseQ::w8h: IQ8R, or a rotated int8 or
         * narrower form at group 128), learned by the plugin from `probe_i8` before it declares the
         * activation pairs: they are then int8 codes with one f32 scale per (row, act_g8), written
         * by had_quant_act_i8g. Every linear must agree. `fc_mapped`: probe_i8 made
         * `dflash.fc.weight`'s name map. */
        bool    act_i8    = false;
        int64_t act_g8    = RAD_SCALE_GROUP;
        bool    fc_mapped = false;
        /* Uneven block-aligned FFN slice [ff_lo, ff_hi) in model units when a rotated int8
         * drafter's even TP share cuts `act_g8` (0 when even or replicated). */
        int64_t ff_lo     = 0;
        int64_t ff_hi     = 0;
        /* LiLiCorr's backbone (the LILICORR section above): sinks, and the head left to the
         * plugin. sel_rank and sel_topk are then unused. */
        int     lili = 0;
        int64_t steps() const { return block - 1; }
        int64_t nodes() const { return tree && tree_nodes > 0 ? tree_nodes : steps(); }
        int64_t ng(int64_t n_embd) const { return group ? n_embd / group : 0; }
        /* The kernel projection emits [2, taps, NG] per token (prepare's set, then finish's);
         * `dflash_conv` reads a slice of it at the full row pitch. */
        int64_t coef_dim(int64_t n_embd) const { return 2 * taps * ng(n_embd); }
    };

    struct Wire {
        /* the context pass */
        rad_buf src  = 0;   /* [max_tok, n_taps * n_embd]  the trunk's taps, read only */
        rad_buf c    = 0;   /* [max_tok, n_embd]           fc's output, then normed in place */
        /* [max_tok, fc_rows]  the block-aligned rows of a split fc this rank computes, whose
         * fc_share-wide window at fc_off is gathered into c. The block declares it (only when it
         * splits fc); leave it 0. */
        rad_buf cpart = 0;
        /* K and V are separate buffers because of the per-head k norm: `rmsnorm` takes one row
         * pitch, and K heads inside a fused [K|V] row are head_dim apart within a token but
         * 2*kv_dim apart between tokens. libr4d refuses such an operand (libr4d/r4d_model.cpp,
         * rows_pitch). Same reason as in rad_block_attn_gated_q.h. */
        rad_buf ck   = 0;   /* [max_tok, kv_dim]           ONE layer's K, reused across layers */
        rad_buf cv   = 0;   /* [max_tok, kv_dim]           ONE layer's V, reused across layers */
        /* the query pass */
        rad_buf x    = 0;   /* [qrows, n_embd]  the drafter's residual stream */
        rad_buf h    = 0;   /* [qrows, n_embd]  normed input, o/down output, and the final norm */
        rad_buf h2   = 0;   /* [qrows, n_embd]  the convolution's output; must not alias x */
        rad_buf coef = 0;   /* [qrows, coef_dim] */
        rad_buf q    = 0;   /* [qrows, q_dim] */
        rad_buf k    = 0;   /* [qrows, kv_dim]  separate from v, see `ck` */
        rad_buf v    = 0;   /* [qrows, kv_dim] */
        rad_buf attn = 0;   /* [qrows, q_dim] */
        rad_buf gate_up = 0;/* [qrows, 2 * n_ff] */
        rad_buf ffn  = 0;   /* [qrows, n_ff] */
        /* FP8 codes and scales of the activations the linears read, written by `quant_act_fp8`
         * and read only by the `gemm_nt_q` linears (int8 codes with a scale per Config::act_g8,
         * written by `had_quant_act_i8g`, when the drafter's linears are rotated int8:
         * Config::act_i8). One pair per activation, not per linear: q, k
         * and v all read h2. h2 is still quantised twice a layer, because the convolution
         * rewrites it between the attention and feed-forward halves. */
        rad_buf srcq = 0, srcs = 0;  /* [max_tok, n_taps*n_embd] e4m3 | [.., /128] f32 */
        rad_buf cq   = 0, cs   = 0;  /* [max_tok, n_embd] */
        rad_buf h2q  = 0, h2s  = 0;  /* [qrows,   n_embd] */
        rad_buf atq  = 0, ats  = 0;  /* [qrows,   q_dim] */
        rad_buf ffq  = 0, ffs  = 0;  /* [qrows,   n_ff] */
        /* the head and the selector, one row per draft position (block - 1 per sequence) */
        rad_buf sel_h = 0;  /* [srows, n_embd]     the gathered final hidden states */
        rad_buf hp    = 0;  /* [srows, sel_rank]   hidden_projection of them */
        rad_buf dq    = 0;  /* [srows, n_embd]  i8   the 2-bit head's quantised activation */
        rad_buf ds    = 0;  /* [srows, 1]       f32  one scale a row */
        rad_buf dsum  = 0;  /* [n_embd/128, pad] f32 GROUP-major, quant_act_i8's asum plane */
        rad_buf dlog  = 0;  /* [srows, head_rows(g)] bf16  the coarse logits; f32 from w_thead */
        rad_buf cand  = 0;  /* [srows, sel_topk] i32  candidate token ids, global */
        rad_buf unary = 0;  /* [srows, sel_topk] f32  and their logits */
        /* Vocab-parallel pairs, declared only when head_sharded(g): (int32 id, f32 value) pairs
         * stored as f32, this rank's top-R and the all-gathered world_size * R. */
        rad_buf dpair = 0;  /* [srows, sel_topk, 2]         f32 */
        rad_buf dgath = 0;  /* [srows, world * sel_topk, 2] f32 */
        rad_buf tokens = 0; /* [max_seqs, steps] i32  the draft; the engine reads it by name */
        /* --draft-coupling: [max_seqs, DRAW_WORDS] draws the engine stages, and [steps, max_seqs,
         * STATE_WORDS] states it reads back (abi/rad_spechub.h). Both or neither. */
        rad_buf couple_draws = 0, couple_state = 0;
        /* [max_seqs, steps] i32  a tree's parents (Config::tree, rad_drafter_tree); 0 otherwise */
        rad_buf parents = 0;
    };

    /* Whether the 2-bit draft head is vocab-sharded (rad_arch.h: vocab_head_sharded), so whoever
     * declares the buffers can ask the block. Sharding halves the draft path's widest read (341 MiB
     * of codes and scales at 248320 rows) for one all_gather of R pairs a row. */
    static bool    head_sharded(const Geom& g) { return vocab_head_sharded(g); }
    /* Rows of the draft head on this rank, and so the width of `dlog`. */
    static int64_t head_rows(const Geom& g)    { return vocab_head_rows(g); }

    Geom    g{};      /* the drafter's geometry, not the trunk's */
    Config  cfg{};
    Wire    w{};
    int     first_layer = 0;   /* absolute, for the KV group's layer_slot lookup */
    int64_t qrows = 0, crows = 0, srows = 0;
    int64_t gated_rows = 0;    /* the band op_gug was declared over; 0 when there is no fold */
    rad_kvgroup kv = 0;

    /* model-scope weights.
     *
     * The linears are block fp8 or OCP-MXFP4 (rad_linear.h: DenseQ, per the recipe) although the
     * checkpoint is bf16: the drafter is read whole every decode step. On Qwen3.8-27B at depth 7,
     * MXFP4 accepts ~1% fewer tokens per step than fp8 and saves ~1.5 ms of a ~34 ms step.
     * Quantisation can only change acceptance, since every draft is verified. */
    DenseQ   w_fc{};
    /* fc split by rows (see SHARDING): w_fc is this rank's fc_rows block-aligned rows, holding its
     * fc_share output columns at row fc_off. fc_rows 0: w_fc is the whole fc, replicated. */
    int64_t    fc_share = 0, fc_rows = 0, fc_off = 0;
    rad_weight w_hnorm = 0, w_norm = 0;
    rad_weight w_selp = 0, w_pred = 0, w_succ = 0;
    rad_weight w_tok = 0;                    /* the target's embedding table */
    DraftHeadQ2 dhead{};                     /* 2-bit / 8-bit / bf16 draft head + topk + rerank */

    /* per-layer weights */
    rad_weight w_anorm[MAX_LAYERS] = {}, w_fnorm[MAX_LAYERS] = {};
    /* K and V are separate weights: a block-scaled operand's layout follows the op's N, so a fused
     * [2*kv_dim, n_embd] weight issued one half at a time would hand the layout hook a
     * [2*kv_dim/128][K/128] plane for a [kv_dim, K] op, which it refuses. */
    DenseQ   w_q[MAX_LAYERS]{},  w_k[MAX_LAYERS]{}, w_v[MAX_LAYERS]{}, w_o[MAX_LAYERS]{};
    rad_weight w_qn[MAX_LAYERS] = {}, w_kn[MAX_LAYERS] = {};
    DenseQ   w_gu[MAX_LAYERS]{}, w_dn[MAX_LAYERS]{};
    rad_weight w_acp[MAX_LAYERS] = {}, w_acb[MAX_LAYERS] = {};
    rad_weight w_fcp[MAX_LAYERS] = {}, w_fcb[MAX_LAYERS] = {};

    /* context-pass ops */
    rad_kvgroup kv_full = 0;
    rad_op op_cfc = 0, op_cnorm = 0, op_cnorm_q = 0, op_crope = 0, op_cstore = 0, op_cstore_full = 0;
    rad_op op_cgath = 0;   /* the split fc's all-gather */
    rad_op op_ck[MAX_LAYERS] = {}, op_cv[MAX_LAYERS] = {}, op_cknorm[MAX_LAYERS] = {};
    /* Plain rotated int8 (i8a8h, group 128) projections in one K-parallel launch at M <= 16. */
    rad_op op_ckv_multi[MAX_LAYERS] = {};
    static constexpr int64_t kMultiMaxM = 16;
    /* The k norm, the k rotary and the cache store as one launch a layer (qkv_norm_rope_kv_store
     * with n_head 0 and v_norm 0), issued in place of those three where it resolves. */
    rad_op op_cqkr[MAX_LAYERS] = {};

    /* Activation quantisers, one per activation that feeds a linear. Weightless, so one declaration
     * serves every layer; ops with weights are per layer because a weight's prefetch interval
     * comes from the op that declares it. */
    rad_op op_qsrc = 0, op_qc = 0;                  /* context pass */
    rad_op op_qh2 = 0, op_qat = 0, op_qff = 0, op_act_q = 0; /* query pass */

    /* query-pass ops. Weightless ones are declared once and issued per layer; their read and write
     * sets are the same every layer. */
    rad_op op_embed = 0, op_embed_ar = 0;
    rad_op op_anorm[MAX_LAYERS] = {}, op_fnorm[MAX_LAYERS] = {};
    rad_op op_acoef[MAX_LAYERS] = {}, op_fcoef[MAX_LAYERS] = {};
    rad_op op_qp[MAX_LAYERS] = {}, op_kp[MAX_LAYERS] = {}, op_vp[MAX_LAYERS] = {};
    rad_op op_qkv_multi[MAX_LAYERS] = {};
    rad_op op_op[MAX_LAYERS] = {};
    rad_op op_qn[MAX_LAYERS] = {}, op_kn[MAX_LAYERS] = {};
    /* The q and k norms, both rotaries and the cache store as one launch a layer
     * (qkv_norm_rope_kv_store with v_norm 0), issued in place of those five where it resolves. */
    rad_op op_qkr[MAX_LAYERS] = {};
    rad_op op_gu[MAX_LAYERS] = {}, op_dn[MAX_LAYERS] = {};
    rad_op op_gug[MAX_LAYERS] = {};   /* the gate_up|silu|quant fold; 0 when nothing serves it */
    rad_op op_aconv[MAX_LAYERS] = {}, op_fconv[MAX_LAYERS] = {};
    /* The short block's (block_lo rows a sequence): the convolutions mask at the block's first row
     * and the selector strides by it, so each has an op of its own; every other op is per row. */
    rad_op op_aconv_lo[MAX_LAYERS] = {}, op_fconv_lo[MAX_LAYERS] = {}, op_sel_lo = 0;
    int64_t block_lo = 0;
    int64_t sel_lo_nodes = 0;   /* a tree's nodes at the short block (op_sel_lo) */
    rad_op op_qrope = 0, op_krope = 0, op_store = 0, op_store_full = 0, op_attn = 0, op_attn_full = 0;
    /* LiLiCorr: the attention with each layer's sinks, a weight, so one op a layer. */
    rad_weight w_sink[MAX_LAYERS] = {};
    rad_op     op_attn_sink[MAX_LAYERS] = {};
    rad_op op_act = 0, op_ar = 0, op_add = 0, op_final = 0;
    /* The residual add folded into the norm after it (add_rmsnorm), issued in place of op_add and
     * that norm where it resolves: op_afn[i] after layer i's attention (its feed-forward norm),
     * op_aan[i] after layer i-1's feed-forward (layer i's attention norm, i >= 1), op_afinal after
     * the last layer's (the final norm). All or none. */
    rad_op op_afn[MAX_LAYERS] = {}, op_aan[MAX_LAYERS] = {}, op_afinal = 0;
    /* Fused DFlash2 prepare conv + FWHT128 + i8g quantisation (dflash_conv_had_quant_i8g) and
     * finish conv + residual add + RMSNorm (dflash_conv_add_rmsnorm), for both full and short
     * blocks. Probed optionally via RAD_OP_OPT, all or none per group; unfused ops stay declared
     * beside them. */
    rad_op op_aconv_q[MAX_LAYERS] = {}, op_fconv_q[MAX_LAYERS] = {};
    rad_op op_aconv_q_lo[MAX_LAYERS] = {}, op_fconv_q_lo[MAX_LAYERS] = {};
    rad_op op_aconv_an[MAX_LAYERS] = {}, op_fconv_an[MAX_LAYERS] = {}, op_fconv_final = 0;
    rad_op op_aconv_an_lo[MAX_LAYERS] = {}, op_fconv_an_lo[MAX_LAYERS] = {}, op_fconv_final_lo = 0;
    /* The reads beside the query pass's all-reduces (cfg.prefetch), each the GEMMs that follow
     * in their order: beside the attention's, the feed-forward's coefficient projection, then
     * gate_up; beside the feed-forward's, the next layer's attention coefficient projection, then
     * its q -- after the last layer, the draft head; and o's beside the attention itself. 0 where
     * none is declared. */
    rad_op     op_pfa[MAX_LAYERS][2] = {}, op_pff[MAX_LAYERS][2] = {}, op_pfo[MAX_LAYERS] = {};
    rad_weight pfa_w[MAX_LAYERS][2] = {}, pff_w[MAX_LAYERS][2] = {}, pfo_w[MAX_LAYERS] = {};

    /* head and selector */
    rad_op op_gather = 0, op_dcap = 0;
    /* The target's lm_head, set by the plugin before declare when logit_rerank can read it (fp8 or
     * int8 rows); 0 keeps the coarse head's scores. */
    rad_weight w_lm = 0;
    /* An op the plugin declares itself over x in place (M up to the query rows), issued after the
     * embedding and its all-reduce, with `post_embed_w` its one weight: operands x, the weight, x.
     * For a target whose input embedding is more than the table lookup (Inkling 2 norms the
     * looked-up row, embed_norm), so the query block embeds as the target embeds its own tokens.
     * 0: none. */
    rad_op     op_post_embed = 0;
    rad_weight post_embed_w = 0;
    /* The target's own head, set by the plugin before declare: logits_gemm reads it over `sel_h`
     * into an f32 `dlog` (the plugin declares it so), in place of a draft-head copy, so there is
     * no `dflash.draft_head` tensor and no rerank (the scores are already the target head's). Its
     * rows are this rank's vocabulary slice, so above one rank the head must be vocab-sharded
     * (head_sharded). 0: the copy. */
    rad_weight w_thead = 0;
    /* Config::vocab_real's fill over this rank's padded columns of `dlog`, [pad_lo, pad_lo +
     * pad_n); 0 when this rank holds none. */
    rad_op     op_dpad = 0;
    int64_t    pad_lo = 0, pad_n = 0;
    /* Candidates the coarse head proposes for the rerank (logit_rerank's and row_topk's ceiling).
     * Rescoring is exact, so a wider set can only find more of the exact top sel_topk. */
    static constexpr int64_t kRerankR = 32;
    int64_t    top_w = 0;                   /* the coarse top-K's width: kRerankR or sel_topk */
    rad_op op_hp = 0, op_sel = 0;
    /* --draft-coupling: the sampled walk after the greedy one (dflash_couple_propose), for the
     * drafter's block and its short one. 0 when the coupling is off. */
    rad_op op_couple = 0, op_couple_lo = 0;
    /* The short block: kShortBlock rows (depth 3, the window that pays at many sequences), when
     * the drafter's own block is longer (rad_drafter_short_block). */
    static constexpr int64_t kShortBlock = 4;

    /* Whether the container's drafter is served at i8a8h and at which scale group, from its `fc`,
     * whose name map this makes (set Config::fc_mapped). Asked before the activation pairs are
     * declared, since it decides their dtype and scale grid. */
    static int probe_i8(RadBuilder* b, Names& nm, const char* ck, bool* i8, int64_t* g8) {
        return dflash_probe_i8(b, nm, "dflash", ck, i8, g8);
    }

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, const Config& c, int base_layer,
                 rad_kvgroup group, rad_weight tok_embd, const char* ck_prefix,
                 const char* ck_lm, const Wire& wire);
    /* The context pass, one row per committed token; `batch` carries those rows and the draft KV
     * group's slot mapping. */
    void context(RadCtx* c, const RadBatch* batch) const;
    /* The query pass and the selector, `block` rows per sequence. */
    void step(RadCtx* c, const RadBatch* batch) const;

private:
    int64_t q_dim()  const { return g.n_head * g.head_dim; }
    int64_t kv_dim() const { return g.n_head_kv * g.head_dim; }
};

/* ------------------------------------------------------------------------------ declare */

inline int Dflash2::declare(RadBuilder* b, Names& nm, const Geom& geom, const Config& c,
                            int base_layer, rad_kvgroup group, rad_weight tok_embd,
                            const char* ck, const char* ck_lm, const Wire& wire) {
    g = geom; cfg = c; w = wire; first_layer = base_layer; kv = group; w_tok = tok_embd;
    if (!ck || (!ck_lm && !w_thead) || !w_tok) return RAD_E_INVAL;
    if (g.n_layer <= 0 || g.n_layer > MAX_LAYERS) {
        fprintf(stderr, "radiance: dflash2 has %lld layers; this block carries at most %d\n",
                (long long)g.n_layer, MAX_LAYERS);
        return RAD_E_UNSUPPORTED;
    }
    if (cfg.block < 2 || cfg.n_taps <= 0 || (!cfg.lili && (cfg.sel_rank <= 0 || cfg.sel_topk <= 0)))
        return RAD_E_INVAL;
    if (cfg.cap_after && (cfg.tree || wire.couple_draws || wire.couple_state)) {
        fprintf(stderr, "radiance: dflash2: this drafter's softcap is taken after the selector's "
                        "edge score, which only the greedy walk serves (no draft tree, no "
                        "--draft-coupling)\n");
        return RAD_E_UNSUPPORTED;
    }
    if (w_thead && g.world > 1 && !head_sharded(g)) {
        fprintf(stderr, "radiance: dflash2: the target's head is read in place of a draft-head "
                        "copy, and at %d ranks its %lld rows do not shard evenly by vocabulary\n",
                g.world, (long long)g.n_vocab_all);
        return RAD_E_UNSUPPORTED;
    }

    const int64_t NG   = cfg.ng(g.n_embd);
    const int64_t CD   = cfg.coef_dim(g.n_embd);
    const int64_t qd   = q_dim(), kvd = kv_dim();

    crows = g.max_tok;
    qrows = g.max_seqs * cfg.block;
    if (qrows > g.max_tok) qrows = g.max_tok;
    srows = g.max_seqs * cfg.steps();
    if (qrows <= 0 || srows <= 0) return RAD_E_INVAL;

    /* The linears read the activation pairs the plugin declared: int8 ones take rotated int8
     * weights (cfg.act_i8), E4M3 ones block fp8 or MXFP4. */
    w_fc.w8h_ok = cfg.act_i8;
    for (int i = 0; i < MAX_LAYERS; ++i)
        w_q[i].w8h_ok = w_k[i].w8h_ok = w_v[i].w8h_ok = w_o[i].w8h_ok = w_gu[i].w8h_ok =
            w_dn[i].w8h_ok = cfg.act_i8;

    /* ---------------------------------------------------------------- model-scope weights */
    {
        const int64_t K   = cfg.n_taps * g.n_embd;
        const char*   fwn = nm.f("dflash.fc.weight");
        if (!cfg.fc_mapped) RAD_ARCH_TRY(map_linear(b, fwn, { nm.ckpt("%s.fc.weight", ck) }));
        /* Split block fp8 (via declare_slice) or rotated int8 / IQR (via RAD_SHARD_ROW when share
         * is a multiple of 128 and, for a trellis weight, a whole number of trellis runs so a
         * shard never cuts through a run). MXFP4 keeps fc whole because its K split is internal. */
        RadEncoding  fe{};
        const RadEncPlane* fsc = nullptr;
        const bool have_fe = weight_enc(b, fwn, &fe);
        const bool fp8 = have_fe && rad_enc_is(&fe, "affine") && fe.n_planes == 2 &&
                         !fe.transform[0] && fe.plane[0].dtype == RAD_F8E4M3 &&
                         (fsc = rad_enc_plane(&fe, "scale")) && fsc->block[0] == RAD_SCALE_GROUP &&
                         fsc->block[1] == RAD_SCALE_GROUP;
        const bool have_ag = g.world > 1 && rad_op_declared(b, "all_gather");
        const int64_t share = (have_ag && g.n_embd % RAD_SCALE_GROUP == 0 &&
                               g.n_embd % g.world == 0 && (g.n_embd / g.world) % 8 == 0)
                                  ? g.n_embd / g.world : 0;
        const W8hForm fform = have_fe ? linear_w8h_form(fe) : W8hForm::None;
        const RadEncPlane* ftp = fform == W8hForm::Trellis ? rad_enc_plane(&fe, "trellis") : nullptr;
        const bool trellis_ok = fform != W8hForm::Trellis ||
                                (ftp && ftp->block[0] > 0 && (share % ftp->block[0]) == 0);
        const bool i8h_shard = cfg.act_i8 && fform != W8hForm::None &&
                               share > 0 && (share % RAD_SCALE_GROUP) == 0 && trellis_ok;
        if (fp8 && share > 0) {
            const int64_t B  = RAD_SCALE_GROUP;
            const int64_t lo = share * g.rank / B * B;
            const int64_t hi = (share * (g.rank + 1) + B - 1) / B * B;
            fc_share = share;
            fc_rows  = hi - lo;
            fc_off   = share * g.rank - lo;
            RAD_ARCH_TRY(w_fc.declare_slice(b, nm, nm.f("dflash.fc"), fwn, lo, hi, K,
                                            RAD_ACCESS_PER_TOKEN, grp_model()));
            if (!w.cpart)
                w.cpart = decl_b(b, nm.f("df_cpart"), g.act_dtype, { g.max_tok, fc_rows });
        } else if (i8h_shard) {
            fc_share = share;
            fc_rows  = share;
            fc_off   = 0;
            RAD_ARCH_TRY(w_fc.declare(b, nm, nm.f("dflash.fc"), share, K, RAD_ACCESS_PER_TOKEN,
                                      RAD_SHARD_ROW, grp_model(), { nm.ckpt("%s.fc.weight", ck) },
                                      {}, true));
            if (!w.cpart)
                w.cpart = decl_b(b, nm.f("df_cpart"), g.act_dtype, { g.max_tok, fc_rows });
        } else {
            RAD_ARCH_TRY(w_fc.declare(b, nm, nm.f("dflash.fc"), g.n_embd, K, RAD_ACCESS_PER_TOKEN,
                                      RAD_SHARD_NONE, grp_model(), { nm.ckpt("%s.fc.weight", ck) },
                                      {}, true));
        }
    }
    RAD_ARCH_TRY(map_copy(b, nm.f("dflash.hidden_norm.weight"), nm.ckpt("%s.hidden_norm.weight", ck)));
    RAD_ARCH_TRY(map_copy(b, nm.f("dflash.norm.weight"),        nm.ckpt("%s.norm.weight", ck)));
    w_hnorm = decl_w(b, nm.f("dflash.hidden_norm.weight"), RAD_F32, {g.n_embd},
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    w_norm  = decl_w(b, nm.f("dflash.norm.weight"), RAD_F32, {g.n_embd},
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());

    /* The 2-bit draft head, declared as the MTP head's is (rad_block_mtp_q.h):
     * `dflash.draft_head.weight` is the target's lm_head under its own name, quantised by the
     * recipe to u2 codes with an f16 scale and u8 zero per group of 128. One checkpoint tensor,
     * two views: codes, and the scale|zero planes the GEMM's relayout interleaves.
     *
     * When sharded, each rank's `row_topk` reports global ids, an all_gather moves R pairs a row,
     * and `row_topk_merge` reduces them to exactly the unsharded global top-R, ties included
     * (docs/OPS.md). This runs before the selector, so every rank holds the same candidates for
     * the replicated codebooks. The all_gather is `world * R` pairs a row (2 KiB at R = 16).
     *
     * LiLiCorr has neither the selector nor this head (its correlator reads the target's). */
    enum { DF_W2_GROUP = 128 };
    const bool dh_shard = head_sharded(g);
    const int  dh_split = dh_shard ? RAD_SHARD_ROW : RAD_SHARD_NONE;
    if (!cfg.lili) {
        RAD_ARCH_TRY(map_copy(b, nm.f("dflash.sel_proj.weight"),
                              nm.ckpt("%s.candidate_selector.hidden_projection.weight", ck)));
        RAD_ARCH_TRY(map_copy(b, nm.f("dflash.sel_pred"),
                              nm.ckpt("%s.candidate_selector.predecessor_codebook", ck)));
        RAD_ARCH_TRY(map_copy(b, nm.f("dflash.sel_succ"),
                              nm.ckpt("%s.candidate_selector.successor_codebook", ck)));
        w_selp  = decl_w(b, nm.f("dflash.sel_proj.weight"), RAD_BF16, {cfg.sel_rank, g.n_embd},
                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
        w_pred  = decl_w(b, nm.f("dflash.sel_pred"), RAD_BF16, {g.n_vocab_all, cfg.sel_rank},
                         RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
        w_succ  = decl_w(b, nm.f("dflash.sel_succ"), RAD_BF16, {g.n_vocab_all, cfg.sel_rank},
                         RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
    }
    /* The target's own head (w_thead) is declared by the plugin; the copy is this block's. */
    if (!cfg.lili && !w_thead) {
        const char* dhn = nm.f("dflash.draft_head.weight");
        RAD_ARCH_TRY(map_copy(b, dhn, ck_lm));
        RAD_ARCH_TRY(dhead.declare_weights(b, dhn, nm.f("dflash.draft_head.scale"),
                                           head_rows(g), g.n_embd, dh_split, grp_model(),
                                           true, false));
    }

    /* ---------------------------------------------------------------- per-layer weights */
    const uint32_t srow = cfg.repl_layers ? RAD_SHARD_NONE : RAD_SHARD_ROW;
    const uint32_t scol = cfg.repl_layers ? RAD_SHARD_NONE : RAD_SHARD_COL;
    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int i = (int)l;
        RAD_ARCH_TRY(map_copy(b, nm.f("dflash.blk.%d.attn_norm.weight", i),
                              nm.ckpt("%s.layers.%d.input_layernorm.weight", ck, i)));
        RAD_ARCH_TRY(map_copy(b, nm.f("dflash.blk.%d.ffn_norm.weight", i),
                              nm.ckpt("%s.layers.%d.post_attention_layernorm.weight", ck, i)));
        RAD_ARCH_TRY(map_copy(b, nm.f("dflash.blk.%d.attn_q_norm.weight", i),
                              nm.ckpt("%s.layers.%d.self_attn.q_norm.weight", ck, i)));
        RAD_ARCH_TRY(map_copy(b, nm.f("dflash.blk.%d.attn_k_norm.weight", i),
                              nm.ckpt("%s.layers.%d.self_attn.k_norm.weight", ck, i)));
        RAD_ARCH_TRY(map_copy(b, nm.f("dflash.blk.%d.attn_conv_proj.weight", i),
                              nm.ckpt("%s.layers.%d.attention_conv.kernel_projection.weight", ck, i)));
        RAD_ARCH_TRY(map_copy(b, nm.f("dflash.blk.%d.attn_conv_base", i),
                              nm.ckpt("%s.layers.%d.attention_conv.base_kernel", ck, i)));
        RAD_ARCH_TRY(map_copy(b, nm.f("dflash.blk.%d.ffn_conv_proj.weight", i),
                              nm.ckpt("%s.layers.%d.mlp_conv.kernel_projection.weight", ck, i)));
        RAD_ARCH_TRY(map_copy(b, nm.f("dflash.blk.%d.ffn_conv_base", i),
                              nm.ckpt("%s.layers.%d.mlp_conv.base_kernel", ck, i)));

        w_anorm[i] = decl_w(b, nm.f("dflash.blk.%d.attn_norm.weight", i), RAD_F32, {g.n_embd},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(first_layer + i));
        w_fnorm[i] = decl_w(b, nm.f("dflash.blk.%d.ffn_norm.weight", i), RAD_F32, {g.n_embd},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(first_layer + i));
        RAD_ARCH_TRY(w_q[i].declare(b, nm, nm.f("dflash.blk.%d.attn_q", i), qd, g.n_embd,
                                    RAD_ACCESS_PER_TOKEN, srow, grp_layer(first_layer + i),
                                    { nm.ckpt("%s.layers.%d.self_attn.q_proj.weight", ck, i) }));
        /* q, k and v are separate weights. The context pass needs only k and v, so a fused qkv
         * would compute and discard q for every context token. k and v: see w_q's declaration. */
        RAD_ARCH_TRY(w_k[i].declare(b, nm, nm.f("dflash.blk.%d.attn_k", i), kvd, g.n_embd,
                                    RAD_ACCESS_PER_TOKEN, srow, grp_layer(first_layer + i),
                                    { nm.ckpt("%s.layers.%d.self_attn.k_proj.weight", ck, i) }));
        RAD_ARCH_TRY(w_v[i].declare(b, nm, nm.f("dflash.blk.%d.attn_v", i), kvd, g.n_embd,
                                    RAD_ACCESS_PER_TOKEN, srow, grp_layer(first_layer + i),
                                    { nm.ckpt("%s.layers.%d.self_attn.v_proj.weight", ck, i) }));
        /* Fewer KV heads than ranks (drafter_geom's `kv_repl_ok`): k and v are this rank's
         * replicated head, rows [kv_off, kv_off + kv_dim) of the unsharded projection, where the
         * even shard would hand a rank part of a head. q stays an even share of the heads. */
        if (!cfg.repl_layers && g.world > g.n_head_kv_all) {
            RAD_ARCH_TRY(w_k[i].span(b, g.kv_off, g.kv_off + kvd));
            RAD_ARCH_TRY(w_v[i].span(b, g.kv_off, g.kv_off + kvd));
        }
        w_qn[i]    = decl_w(b, nm.f("dflash.blk.%d.attn_q_norm.weight", i), RAD_F32, {g.head_dim},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(first_layer + i));
        w_kn[i]    = decl_w(b, nm.f("dflash.blk.%d.attn_k_norm.weight", i), RAD_F32, {g.head_dim},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(first_layer + i));
        RAD_ARCH_TRY(w_o[i].declare(b, nm, nm.f("dflash.blk.%d.attn_output", i), g.n_embd, qd,
                                    RAD_ACCESS_PER_TOKEN, scol, grp_layer(first_layer + i),
                                    { nm.ckpt("%s.layers.%d.self_attn.o_proj.weight", ck, i) }));
        RAD_ARCH_TRY(w_gu[i].declare(b, nm, nm.f("dflash.blk.%d.ffn_gate_up", i),
                                     2 * g.n_ff, g.n_embd,
                                     RAD_ACCESS_PER_TOKEN, srow, grp_layer(first_layer + i),
                                     { nm.ckpt("%s.layers.%d.mlp.gate_proj.weight", ck, i),
                                       nm.ckpt("%s.layers.%d.mlp.up_proj.weight", ck, i) },
                                     { g.n_ff, g.n_ff }));
        if (cfg.ff_hi > 0) RAD_ARCH_TRY(w_gu[i].span(b, cfg.ff_lo, cfg.ff_hi));
        RAD_ARCH_TRY(w_dn[i].declare(b, nm, nm.f("dflash.blk.%d.ffn_down", i), g.n_embd, g.n_ff,
                                     RAD_ACCESS_PER_TOKEN, scol, grp_layer(first_layer + i),
                                     { nm.ckpt("%s.layers.%d.mlp.down_proj.weight", ck, i) }));
        if (cfg.ff_hi > 0) RAD_ARCH_TRY(w_dn[i].col_span(b, cfg.ff_lo, cfg.ff_hi));
        w_acp[i]   = decl_w(b, nm.f("dflash.blk.%d.attn_conv_proj.weight", i), RAD_BF16,
                            {CD, g.n_embd}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                            grp_layer(first_layer + i));
        w_acb[i]   = decl_w(b, nm.f("dflash.blk.%d.attn_conv_base", i), RAD_BF16,
                            {2, cfg.taps, g.n_embd}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                            grp_layer(first_layer + i));
        w_fcp[i]   = decl_w(b, nm.f("dflash.blk.%d.ffn_conv_proj.weight", i), RAD_BF16,
                            {CD, g.n_embd}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                            grp_layer(first_layer + i));
        w_fcb[i]   = decl_w(b, nm.f("dflash.blk.%d.ffn_conv_base", i), RAD_BF16,
                            {2, cfg.taps, g.n_embd}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                            grp_layer(first_layer + i));
        /* LiLiCorr's sink logit a query head, split with the heads. */
        if (cfg.lili) {
            RAD_ARCH_TRY(map_copy(b, nm.f("dflash.blk.%d.attn_sinks", i),
                                  nm.ckpt("%s.layers.%d.self_attn.attention_sink_bias", ck, i)));
            w_sink[i] = decl_w(b, nm.f("dflash.blk.%d.attn_sinks", i), RAD_F32, {g.n_head},
                               RAD_ACCESS_PER_TOKEN, srow, grp_layer(first_layer + i));
            if (!w_sink[i]) return RAD_E_INVAL;
        }

    }

    /* Non-causal and windowed: the block is denoised as a whole, so each query row sees its whole
     * block plus the context (`causal` comes from the config's `is_causal: false`). The window is
     * the checkpoint's `sliding_window`.
     *
     * Declared before both kv_stores, which read the resolved `block_size` back with
     * rad_kv_block_size(); before this declaration it returns zero. */
    if (!cfg.lili) {
        op_attn = dflash_decl_attn_paged(b, g, cfg.block, cfg.causal, cfg.window, w.q, w.attn);
        if (kv_full) {
            op_attn_full = dflash_decl_attn_paged(b, g, cfg.block, cfg.causal, 0, w.q, w.attn);
            if (!op_attn_full) return RAD_E_INVAL;
        }
    } else {
        for (int64_t l = 0; l < g.n_layer; ++l) {
            const int i = (int)l;
            const int64_t lwin = (kv_full && ((cfg.full_mask >> i) & 1u)) ? 0 : cfg.window;
            op_attn_sink[i] = dflash_decl_attn_paged(b, g, cfg.block, cfg.causal, lwin,
                                                     w.q, w.attn, w_sink[i]);
            if (!op_attn_sink[i]) return RAD_E_INVAL;
        }
    }

    /* ---------------------------------------------------------------- the context pass */
    /* Every linear is `fp8a8` (or `mxfp4a8` for a 4-bit recipe; DenseQ reads which from the
     * container and declares the GEMM), reading an E4M3 activation pair from a `quant_act_fp8`.
     * There is no `fp8a16` band: that kernel is M <= 1, and neither pass runs at one row.
     *
     * Nothing is row-sliced: the fp8a8 pair covers every M, and libr4d's bf16 GEMM row (used by
     * the conv coefficient projections and the selector's hidden projection, K = n_embd) is
     * C_LE("M", 65536). */
    /* A rotated int8 drafter (cfg.act_i8): the same five quantisers as had_quant_act_i8g at its
     * scale group, and no fp8a8 fold. Its linears read one activation pair, so they are all
     * i8a8h forms at one group or none is. */
    const char* const qop = cfg.act_i8 ? "had_quant_act_i8g" : "quant_act_fp8";
    const int64_t     qgr = cfg.act_i8 ? cfg.act_g8 : (int64_t)RAD_SCALE_GROUP;
    {
        auto fits = [&](const DenseQ& d) {
            return d.w8h == cfg.act_i8 && (!d.w8h || d.g8 == cfg.act_g8);
        };
        bool same = fits(w_fc);
        for (int64_t l = 0; l < g.n_layer; ++l)
            same = same && fits(w_q[l]) && fits(w_k[l]) && fits(w_v[l]) && fits(w_o[l]) &&
                   fits(w_gu[l]) && fits(w_dn[l]);
        if (!same) {
            fprintf(stderr, "radiance: the drafter's linears are not all rotated int8 at one scale "
                            "group or all block fp8 / MXFP4; they read one activation pair, so the "
                            "recipe must give them one format\n");
            return RAD_E_DTYPE;
        }
    }
    op_qsrc = dflash_decl_quant(b, qop, crows, cfg.n_taps * g.n_embd, qgr, g.dtype,
                                w.src, w.srcq, w.srcs);
    if (fc_rows) {
        op_cfc = w_fc.gemm(b, crows, fc_rows, cfg.n_taps * g.n_embd, {w.srcq, w.srcs}, {w.cpart},
                           g.n_embd);
        op_cgath = rw(b, RAD_OP(b, "all_gather",
                         RAD_PARAMS(RAD_INT("world_size", g.world),
                                    RAD_RANGE("numel", g.n_embd, crows * g.n_embd),
                                    RAD_STR("dtype", g.dtype), RAD_INT("row", fc_share)),
                         RAD_NOWEIGHTS),
                     {w.cpart}, {w.c});
    } else {
        op_cfc = w_fc.gemm(b, crows, g.n_embd, cfg.n_taps * g.n_embd, {w.srcq, w.srcs}, {w.c});
    }
    /* Fuse context hidden_norm and activation quantisation into one launch where served
     * (rmsnorm_had_quant_i8g for rotated int8, rmsnorm_quant_fp8 for fp8/MXFP4 with wadd == 0).
     * w.c is unread past this point, so out_bf16 is omitted. */
    {
        const char* const cnop = cfg.act_i8 ? "rmsnorm_had_quant_i8g" : "rmsnorm_quant_fp8";
        const bool group_ok = cfg.act_i8
            ? ((qgr == 128 || qgr == 256) && (g.n_embd % qgr) == 0)
            : (qgr == RAD_SCALE_GROUP && (g.n_embd % qgr) == 0);
        if (!std::strcmp(g.dtype, "bf16") && group_ok && (cfg.act_i8 || g.wadd == 0.0f) &&
            rad_op_declared(b, cnop)) {
            const rad_op h = RAD_OP_OPT(
                b, cnop,
                RAD_PARAMS(RAD_RANGE("M", 1, crows), RAD_INT("n", g.n_embd),
                           RAD_F64("eps", g.eps), RAD_INT("group", qgr),
                           RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd)),
                RAD_WEIGHTS(w_hnorm));
            if (h && rad_op_resolved(b, h)) op_cnorm_q = rw(b, h, {w.c}, {w.cq, w.cs});
        }
    }
    if (!op_cnorm_q) {
        op_cnorm = dflash_decl_rmsnorm(b, g, crows, g.n_embd, g.wadd, g.dtype, w_hnorm, w.c, w.c);
        op_qc    = dflash_decl_quant(b, qop, crows, g.n_embd, qgr, g.dtype, w.c, w.cq, w.cs);
    }
    const bool multi_ok = cfg.act_i8 && cfg.act_g8 == RAD_SCALE_GROUP &&
                          (g.n_embd % RAD_SCALE_GROUP) == 0 && (kvd % 16) == 0 &&
                          rad_op_declared(b, "gemm_nt_q_multi");
    auto is_plain_i8h = [&](const char* wn) -> bool {
        RadEncoding enc{};
        return weight_enc(b, wn, &enc) && rotated_plain_i8_enc(enc);
    };
    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int i = (int)l;
        op_ck[i]     = w_k[i].gemm(b, crows, kvd, g.n_embd, {w.cq, w.cs}, {w.ck});
        op_cv[i]     = w_v[i].gemm(b, crows, kvd, g.n_embd, {w.cq, w.cs}, {w.cv});
        if (multi_ok && w_k[i].w8h && w_v[i].w8h &&
            w_k[i].g8 == RAD_SCALE_GROUP && w_v[i].g8 == RAD_SCALE_GROUP &&
            !rad_lora_source_targeted(b, nm.ckpt("%s.layers.%d.self_attn.k_proj.weight", ck, i)) &&
            !rad_lora_source_targeted(b, nm.ckpt("%s.layers.%d.self_attn.v_proj.weight", ck, i)) &&
            is_plain_i8h(nm.f("dflash.blk.%d.attn_k.weight", i)) &&
            is_plain_i8h(nm.f("dflash.blk.%d.attn_v.weight", i))) {
            const int64_t chi = crows < kMultiMaxM ? crows : kMultiMaxM;
            const rad_op hm = RAD_OP_OPT(
                b, "gemm_nt_q_multi",
                RAD_PARAMS(RAD_RANGE("M", 1, chi), RAD_INT("K", g.n_embd),
                           RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", "i8a8h"),
                           RAD_INT("N0", kvd), RAD_INT("N1", kvd),
                           RAD_INT("src0", 0), RAD_INT("src1", 0)),
                RAD_WEIGHTS(w_k[i].w, w_k[i].s, w_v[i].w, w_v[i].s));
            if (hm && rad_op_resolved(b, hm))
                op_ckv_multi[i] = rw(b, hm, {w.cq, w.cs}, {w.ck, w.cv});
        }
        op_cknorm[i] = dflash_decl_rmsnorm(b, g, crows * g.n_head_kv, g.head_dim, g.wadd_qk,
                                           g.dtype, w_kn[i], w.ck, w.ck);
    }
    op_crope  = dflash_decl_rope(b, g, crows, g.n_head_kv, w.ck);
    op_cstore = dflash_decl_kv_store(b, g, kv, crows, g.n_head_kv, w.ck, w.cv);
    if (kv_full) {
        op_cstore_full = dflash_decl_kv_store(b, g, kv_full, crows, g.n_head_kv, w.ck, w.cv);
        if (!op_cstore_full) return RAD_E_INVAL;
    }

    /* ---------------------------------------------------------------- the query pass */
    op_embed = dflash_decl_embed(b, g, qrows, cfg.escale, g.dtype, w_tok, w.x);
    if (g.world > 1)
        op_embed_ar = decl_all_reduce_exact(b, g, w.x, g.n_embd, qrows, g.dtype);
    op_qh2 = dflash_decl_quant(b, qop, qrows, g.n_embd, qgr, g.dtype, w.h2,   w.h2q, w.h2s);
    op_qat = dflash_decl_quant(b, qop, qrows, qd,       qgr, g.dtype, w.attn, w.atq, w.ats);
    op_qff = dflash_decl_quant(b, qop, qrows, g.n_ff,   qgr, g.dtype, w.ffn,  w.ffq, w.ffs);
    if (cfg.act_i8 && (qgr == 128 || qgr == 256) && !std::strcmp(g.dtype, "bf16") &&
        g.n_ff % qgr == 0 && rad_op_declared(b, "gated_had_quant_i8g")) {
        op_act_q = rw(b, RAD_OP_OPT(b, "gated_had_quant_i8g",
                           RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", g.n_ff),
                                      RAD_INT("group", qgr), RAD_STR("dtype", g.dtype),
                                      RAD_STR("act", "silu")),
                           RAD_NOWEIGHTS),
                      {w.gate_up}, {w.ffq, w.ffs});
    }

    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int i = (int)l;
        op_anorm[i] = dflash_decl_rmsnorm(b, g, qrows, g.n_embd, g.wadd, g.dtype, w_anorm[i],
                                          w.x, w.h);
        op_acoef[i] = rw(b, RAD_OP(b, "gemm_nt",
                            RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("N", CD),
                                       RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                            RAD_WEIGHTS(w_acp[i])), {w.h}, {w.coef});
        op_qp[i] = w_q[i].gemm(b, qrows, qd,  g.n_embd, {w.h2q, w.h2s}, {w.q});
        op_kp[i] = w_k[i].gemm(b, qrows, kvd, g.n_embd, {w.h2q, w.h2s}, {w.k});
        op_vp[i] = w_v[i].gemm(b, qrows, kvd, g.n_embd, {w.h2q, w.h2s}, {w.v});
        if (multi_ok && (qd % 16) == 0 && w_q[i].w8h && w_k[i].w8h && w_v[i].w8h &&
            w_q[i].g8 == RAD_SCALE_GROUP && w_k[i].g8 == RAD_SCALE_GROUP &&
            w_v[i].g8 == RAD_SCALE_GROUP &&
            !rad_lora_source_targeted(b, nm.ckpt("%s.layers.%d.self_attn.q_proj.weight", ck, i)) &&
            !rad_lora_source_targeted(b, nm.ckpt("%s.layers.%d.self_attn.k_proj.weight", ck, i)) &&
            !rad_lora_source_targeted(b, nm.ckpt("%s.layers.%d.self_attn.v_proj.weight", ck, i)) &&
            is_plain_i8h(nm.f("dflash.blk.%d.attn_q.weight", i)) &&
            is_plain_i8h(nm.f("dflash.blk.%d.attn_k.weight", i)) &&
            is_plain_i8h(nm.f("dflash.blk.%d.attn_v.weight", i))) {
            const int64_t qhi = qrows < kMultiMaxM ? qrows : kMultiMaxM;
            const rad_op hm = RAD_OP_OPT(
                b, "gemm_nt_q_multi",
                RAD_PARAMS(RAD_RANGE("M", 1, qhi), RAD_INT("K", g.n_embd),
                           RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", "i8a8h"),
                           RAD_INT("N0", qd), RAD_INT("N1", kvd), RAD_INT("N2", kvd),
                           RAD_INT("src0", 0), RAD_INT("src1", 0), RAD_INT("src2", 0)),
                RAD_WEIGHTS(w_q[i].w, w_q[i].s, w_k[i].w, w_k[i].s, w_v[i].w, w_v[i].s));
            if (hm && rad_op_resolved(b, hm))
                op_qkv_multi[i] = rw(b, hm, {w.h2q, w.h2s}, {w.q, w.k, w.v});
        }
        op_qn[i] = dflash_decl_rmsnorm(b, g, qrows * g.n_head, g.head_dim, g.wadd_qk, g.dtype,
                                       w_qn[i], w.q, w.q);
        op_kn[i] = dflash_decl_rmsnorm(b, g, qrows * g.n_head_kv, g.head_dim, g.wadd_qk, g.dtype,
                                       w_kn[i], w.k, w.k);
        op_op[i]    = w_o[i].gemm(b, qrows, g.n_embd, qd, {w.atq, w.ats}, {w.h});
        op_fnorm[i] = dflash_decl_rmsnorm(b, g, qrows, g.n_embd, g.wadd, g.dtype, w_fnorm[i],
                                          w.x, w.h);
        op_fcoef[i] = rw(b, RAD_OP(b, "gemm_nt",
                            RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("N", CD),
                                       RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                            RAD_WEIGHTS(w_fcp[i])), {w.h}, {w.coef});
        op_gu[i] = w_gu[i].gemm(b, qrows, 2 * g.n_ff, g.n_embd, {w.h2q, w.h2s}, {w.gate_up});
        if (!w_gu[i].mx && !w_gu[i].w8h)
            op_gug[i] = decl_gated_fold(b, qrows, 2 * g.n_ff, g.n_embd, w_gu[i].w, w_gu[i].s,
                                        {w.h2q, w.h2s}, {w.ffq, w.ffs}, &gated_rows);
        else if (w_gu[i].w8h && w_gu[i].g8 == RAD_SCALE_GROUP && cfg.act_i8 && qgr == 128 &&
                 is_plain_i8h(nm.f("dflash.blk.%d.ffn_gate_up.weight", i)))
            op_gug[i] = decl_gated_fold_i8(b, qrows, 2 * g.n_ff, g.n_embd, w_gu[i].w, w_gu[i].s,
                                           {w.h2q, w.h2s}, {w.ffq, w.ffs}, &gated_rows);
        op_dn[i] = w_dn[i].gemm(b, qrows, g.n_embd, g.n_ff, {w.ffq, w.ffs}, {w.h});
    }

    /* The convolutions. `block_size` is the query block: the shifted tap is masked at each block's
     * first row so one sequence's block does not convolve with the previous one's.
     *
     * One op per (layer, convolution) because the base kernel is a weight (see op_ck). Each op is
     * issued twice, prepare and finish, against the two halves of its [2, taps, n_embd] tensor. */
    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int i = (int)l;
        op_aconv[i] = rw(b, RAD_OP(b, "dflash_conv",
                            RAD_PARAMS(RAD_RANGE("T", 1, qrows), RAD_INT("hidden_size", g.n_embd),
                                       RAD_INT("taps", cfg.taps), RAD_INT("group_size", cfg.group),
                                       RAD_INT("NG", NG), RAD_INT("block_size", cfg.block),
                                       RAD_STR("dtype", g.dtype)),
                            RAD_WEIGHTS(w_acb[i])),
                        {w.h, w.coef}, {w.h2});
        op_fconv[i] = rw(b, RAD_OP(b, "dflash_conv",
                            RAD_PARAMS(RAD_RANGE("T", 1, qrows), RAD_INT("hidden_size", g.n_embd),
                                       RAD_INT("taps", cfg.taps), RAD_INT("group_size", cfg.group),
                                       RAD_INT("NG", NG), RAD_INT("block_size", cfg.block),
                                       RAD_STR("dtype", g.dtype)),
                            RAD_WEIGHTS(w_fcb[i])),
                        {w.h, w.coef}, {w.h2});
    }
    /* The attention output is written and read inside every layer, between the two halves of the
     * attention convolution, but its two ops (op_attn, op_qat) are declared once ahead of the
     * layers. Planned from those alone, its range would end before the coefficients' begins and
     * the plan could lay one over the other. Read by the last convolution as well, it is live
     * wherever the coefficients are. */
    {
        const int64_t rows = cfg.short_rows > 0 ? cfg.short_rows : kShortBlock;
        block_lo = cfg.short_block && rows >= 2 && cfg.block > rows ? rows : 0;
    }
    for (int64_t l = 0; block_lo && l < g.n_layer; ++l) {
        const int i = (int)l;
        op_aconv_lo[i] = rw(b, RAD_OP(b, "dflash_conv",
                               RAD_PARAMS(RAD_RANGE("T", 1, qrows), RAD_INT("hidden_size", g.n_embd),
                                          RAD_INT("taps", cfg.taps), RAD_INT("group_size", cfg.group),
                                          RAD_INT("NG", NG), RAD_INT("block_size", block_lo),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_WEIGHTS(w_acb[i])),
                           {w.h, w.coef}, {w.h2});
        op_fconv_lo[i] = rw(b, RAD_OP(b, "dflash_conv",
                               RAD_PARAMS(RAD_RANGE("T", 1, qrows), RAD_INT("hidden_size", g.n_embd),
                                          RAD_INT("taps", cfg.taps), RAD_INT("group_size", cfg.group),
                                          RAD_INT("NG", NG), RAD_INT("block_size", block_lo),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_WEIGHTS(w_fcb[i])),
                           {w.h, w.coef}, {w.h2});
    }
    if (rad_op_reads(b, op_fconv[g.n_layer - 1], &w.attn, 1) < 0) return RAD_E_INVAL;
    if (block_lo && rad_op_reads(b, op_fconv_lo[g.n_layer - 1], &w.attn, 1) < 0) return RAD_E_INVAL;
    op_qrope = dflash_decl_rope(b, g, qrows, g.n_head, w.q);
    op_krope = dflash_decl_rope(b, g, qrows, g.n_head_kv, w.k);
    op_store = dflash_decl_kv_store(b, g, kv, qrows, g.n_head_kv, w.k, w.v);
    if (kv_full) {
        op_store_full = dflash_decl_kv_store(b, g, kv_full, qrows, g.n_head_kv, w.k, w.v);
        if (!op_store_full) return RAD_E_INVAL;
    }
    /* The query pass's q/k norms, rotaries and store as one launch a layer where a library
     * serves it: qkv_norm_rope_kv_store with v_norm 0 (v stored as it is), byte-identical to the
     * two rmsnorms, the two ropes and kv_store (docs/OPS.md), which stay declared beside it for
     * a library that does not. No YaRN (the fold takes none). */
    {
        /* Probe only shapes the fused kernel serves (head_dim 128, 256 or 512, bf16 rows, bf16
         * or i8 KV cache) and use RAD_OP_OPT so libraries without a matching device kernel
         * decline cleanly without recording fatal Program::device_holes(). */
        const bool kv_ok = g.kv_dtype &&
                           (!std::strcmp(g.kv_dtype, "bf16") || !std::strcmp(g.kv_dtype, "i8"));
        const bool fold_shape = (g.head_dim == 128 ||
                                 (g.head_dim >= 256 && g.head_dim <= 512 && g.head_dim % 256 == 0)) &&
                                !std::strcmp(g.dtype, "bf16") && kv_ok;
        if (fold_shape && g.yarn.factor == 0.0f && g.llama3.factor == 0.0f &&
            rad_op_declared(b, "qkv_norm_rope_kv_store")) {
            bool any_qkr = false;
            for (int64_t l = 0; l < g.n_layer; ++l) {
                const int i = (int)l;
                if ((cfg.no_rope_mask >> i) & 1u) continue;
                const bool is_full = kv_full && ((cfg.full_mask >> i) & 1u);
                const int64_t bsz = rad_kv_block_size(b, is_full ? kv_full : kv);
                op_qkr[i] = RAD_OP_OPT(b, "qkv_norm_rope_kv_store",
                               RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("head_dim", g.head_dim),
                                          RAD_INT("n_head", g.n_head),
                                          RAD_INT("n_head_kv", g.n_head_kv),
                                          RAD_F64("theta", g.theta), RAD_F64("eps", g.eps),
                                          RAD_F64("scale", g.rope_scale), RAD_STR("mode", "neox"),
                                          RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype),
                                          RAD_INT("v_norm", 0), RAD_INT("block_size", bsz),
                                          RAD_STR("kv_dtype", g.kv_dtype)),
                               RAD_WEIGHTS(w_qn[i], w_kn[i]));
                if (!op_qkr[i] || !rad_op_resolved(b, op_qkr[i])) {
                    for (int j = 0; j <= i; ++j) op_qkr[j] = 0;
                    any_qkr = false;
                    break;
                }
                op_qkr[i] = rw(b, op_qkr[i], {w.q, w.k, w.v}, {w.q, w.k, w.v});
                any_qkr = true;
            }
            /* The context pass's keys the same way: no q (n_head 0, `q` passed as k's buffer and
             * `q_w` as k's norm, neither read), the context rows' slots. */
            for (int64_t l = 0; any_qkr && l < g.n_layer; ++l) {
                const int i = (int)l;
                if ((cfg.no_rope_mask >> i) & 1u) continue;
                const bool is_full = kv_full && ((cfg.full_mask >> i) & 1u);
                const int64_t bsz = rad_kv_block_size(b, is_full ? kv_full : kv);
                op_cqkr[i] = RAD_OP_OPT(b, "qkv_norm_rope_kv_store",
                                RAD_PARAMS(RAD_RANGE("M", 1, crows), RAD_INT("head_dim", g.head_dim),
                                           RAD_INT("n_head", 0), RAD_INT("n_head_kv", g.n_head_kv),
                                           RAD_F64("theta", g.theta), RAD_F64("eps", g.eps),
                                           RAD_F64("scale", g.rope_scale), RAD_STR("mode", "neox"),
                                           RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype),
                                           RAD_INT("v_norm", 0), RAD_INT("block_size", bsz),
                                           RAD_STR("kv_dtype", g.kv_dtype)),
                                RAD_WEIGHTS(w_kn[i], w_kn[i]));
                if (!op_cqkr[i] || !rad_op_resolved(b, op_cqkr[i])) {
                    for (int j = 0; j <= i; ++j) op_cqkr[j] = 0;
                    break;
                }
                op_cqkr[i] = rw(b, op_cqkr[i], {w.ck, w.cv}, {w.ck});
            }
        }
    }
    op_act = rw(b, RAD_OP(b, "silu_mul",
                   RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", g.n_ff),
                              RAD_STR("dtype", g.dtype)),
                   RAD_NOWEIGHTS),
               {w.gate_up}, {w.ffn});
    if (g.world > 1 && !cfg.repl_layers)
        op_ar = decl_all_reduce(b, g, w.h, g.n_embd, qrows, g.dtype);
    op_add = rw(b, RAD_OP(b, "add",
                   RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", g.n_embd),
                              RAD_STR("dtype", g.dtype)),
                   RAD_NOWEIGHTS),
               {w.x, w.h2}, {w.x});
    op_final = dflash_decl_rmsnorm(b, g, qrows, g.n_embd, g.wadd, g.dtype, w_norm,
                                   w.x, w.h, cfg.omul);
    /* Each residual add and the norm after it as one launch where a library serves add_rmsnorm
     * (byte-identical to the pair: the norm is taken over the bf16 sum it stores), taken only
     * where every handle resolves (rad_op_resolved), all or none; the pairs declared beside it run
     * otherwise. */
    if (rad_op_declared(b, "add_rmsnorm")) {
        auto an = [&](rad_weight wt) -> rad_op {
            const rad_op h = RAD_OP_OPT(b, "add_rmsnorm",
                                        RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", g.n_embd),
                                                   RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                                   RAD_STR("dtype", g.dtype)),
                                        RAD_WEIGHTS(wt));
            return h && rad_op_resolved(b, h) ? rw(b, h, {w.x, w.h2}, {w.x, w.h}) : (rad_op)0;
        };
        bool all = true;
        for (int64_t l = 0; all && l < g.n_layer; ++l) {
            const int i = (int)l;
            op_afn[i] = an(w_fnorm[i]);
            if (l > 0) op_aan[i] = an(w_anorm[i]);
            all = op_afn[i] && (l == 0 || op_aan[i]);
        }
        op_afinal = all ? an(w_norm) : 0;
        if (!op_afinal)
            for (int i = 0; i < MAX_LAYERS; ++i) op_afn[i] = op_aan[i] = 0;
        /* The output multiplier is declared on the plain final rmsnorm only: a drafter with one
         * takes the unfused add and norm. */
        if (cfg.omul != 1.0) op_afinal = 0;
    }

    /* ---------------------------------------------------------------- the head and the selector
     *
     * The head runs over the mask rows, offsets 1..block-1 of each block: `steps` rows per
     * sequence, each predicting the token at its own position. The anchor row predicts nothing.
     * An off-by-one here only shows as collapsed acceptance; the output stays correct.
     *
     * The gather makes those rows contiguous, numbered s * steps + l as `dflash_select` reads
     * them. */
    op_gather = rw(b, RAD_OP(b, "gather_rows",
                      RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("n", g.n_embd),
                                 RAD_STR("dtype", g.dtype)),
                      RAD_NOWEIGHTS),
                  {w.h}, {w.sel_h});
    /* Fused DFlash2 conv junctions (dflash_conv_had_quant_i8g, dflash_conv_add_rmsnorm). Probed
     * optionally via RAD_OP_OPT so non-RDNA4 backends fall back to unfused dflash_conv + op_qh2 /
     * add_rmsnorm without recording device holes. */
    {
        const bool conv_common_ok =
            !std::strcmp(g.dtype, "bf16") && (cfg.taps == 2 || cfg.taps == 4) &&
            cfg.group > 0 && (cfg.group & (cfg.group - 1)) == 0 &&
            (g.n_embd % cfg.group) == 0 &&
            cfg.block > 0 && (cfg.block & (cfg.block - 1)) == 0 &&
            (!block_lo || (block_lo > 0 && (block_lo & (block_lo - 1)) == 0));

        if (conv_common_ok && cfg.act_i8 && cfg.group >= 4 && cfg.group <= 128 &&
            (qgr == 128 || qgr == 256) && (g.n_embd % qgr) == 0 &&
            rad_op_declared(b, "dflash_conv_had_quant_i8g")) {
            auto decl_cq = [&](int64_t bsz, rad_weight base_w) -> rad_op {
                const rad_op h = RAD_OP_OPT(b, "dflash_conv_had_quant_i8g",
                                            RAD_PARAMS(RAD_RANGE("T", 1, qrows),
                                                       RAD_INT("hidden_size", g.n_embd),
                                                       RAD_INT("taps", cfg.taps),
                                                       RAD_INT("group_size", cfg.group),
                                                       RAD_INT("NG", NG),
                                                       RAD_INT("block_size", bsz),
                                                       RAD_INT("group", qgr),
                                                       RAD_STR("dtype", g.dtype)),
                                            RAD_WEIGHTS(base_w));
                return h && rad_op_resolved(b, h)
                    ? rw(b, h, {w.h, w.coef}, {w.h2q, w.h2s})
                    : (rad_op)0;
            };
            bool all_q = true;
            for (int64_t l = 0; all_q && l < g.n_layer; ++l) {
                const int i = (int)l;
                op_aconv_q[i] = decl_cq(cfg.block, w_acb[i]);
                op_fconv_q[i] = decl_cq(cfg.block, w_fcb[i]);
                all_q = op_aconv_q[i] && op_fconv_q[i];
                if (all_q && block_lo) {
                    op_aconv_q_lo[i] = decl_cq(block_lo, w_acb[i]);
                    op_fconv_q_lo[i] = decl_cq(block_lo, w_fcb[i]);
                    all_q = op_aconv_q_lo[i] && op_fconv_q_lo[i];
                }
            }
            if (!all_q) {
                for (int i = 0; i < MAX_LAYERS; ++i)
                    op_aconv_q[i] = op_fconv_q[i] = op_aconv_q_lo[i] = op_fconv_q_lo[i] = 0;
            }
        }

        if (conv_common_ok && cfg.group <= 256 && (g.n_embd % 32) == 0 &&
            rad_op_declared(b, "dflash_conv_add_rmsnorm")) {
            auto decl_can = [&](int64_t bsz, rad_weight base_w, rad_weight norm_w,
                                double mult) -> rad_op {
                const rad_op h = (mult != 1.0)
                    ? RAD_OP_OPT(b, "dflash_conv_add_rmsnorm",
                                 RAD_PARAMS(RAD_RANGE("T", 1, qrows),
                                            RAD_INT("hidden_size", g.n_embd),
                                            RAD_INT("taps", cfg.taps),
                                            RAD_INT("group_size", cfg.group),
                                            RAD_INT("NG", NG),
                                            RAD_INT("block_size", bsz),
                                            RAD_F64("eps", g.eps),
                                            RAD_STR("dtype", g.dtype),
                                            RAD_F64("wadd", g.wadd),
                                            RAD_F64("mult", mult)),
                                 RAD_WEIGHTS(base_w, norm_w))
                    : RAD_OP_OPT(b, "dflash_conv_add_rmsnorm",
                                 RAD_PARAMS(RAD_RANGE("T", 1, qrows),
                                            RAD_INT("hidden_size", g.n_embd),
                                            RAD_INT("taps", cfg.taps),
                                            RAD_INT("group_size", cfg.group),
                                            RAD_INT("NG", NG),
                                            RAD_INT("block_size", bsz),
                                            RAD_F64("eps", g.eps),
                                            RAD_STR("dtype", g.dtype),
                                            RAD_F64("wadd", g.wadd)),
                                 RAD_WEIGHTS(base_w, norm_w));
                return h && rad_op_resolved(b, h)
                    ? rw(b, h, {w.h, w.coef, w.x}, {w.x, w.h2})
                    : (rad_op)0;
            };
            bool all_an = true;
            for (int64_t l = 0; all_an && l < g.n_layer; ++l) {
                const int i = (int)l;
                op_aconv_an[i] = decl_can(cfg.block, w_acb[i], w_fnorm[i], 1.0);
                all_an = op_aconv_an[i] != 0;
                if (all_an && l + 1 < g.n_layer) {
                    op_fconv_an[i] = decl_can(cfg.block, w_fcb[i], w_anorm[i + 1], 1.0);
                    all_an = op_fconv_an[i] != 0;
                }
                if (all_an && block_lo) {
                    op_aconv_an_lo[i] = decl_can(block_lo, w_acb[i], w_fnorm[i], 1.0);
                    all_an = op_aconv_an_lo[i] != 0;
                    if (all_an && l + 1 < g.n_layer) {
                        op_fconv_an_lo[i] = decl_can(block_lo, w_fcb[i], w_anorm[i + 1], 1.0);
                        all_an = op_fconv_an_lo[i] != 0;
                    }
                }
            }
            if (all_an) {
                op_fconv_final = decl_can(cfg.block, w_fcb[g.n_layer - 1], w_norm, cfg.omul);
                all_an = op_fconv_final != 0;
                if (all_an && block_lo) {
                    op_fconv_final_lo = decl_can(block_lo, w_fcb[g.n_layer - 1], w_norm, cfg.omul);
                    all_an = op_fconv_final_lo != 0;
                }
            }
            if (all_an) {
                /* Extend buffer liveness for w.h2 readers and w.attn across the last fused finish. */
                for (int64_t l = 0; l < g.n_layer; ++l) {
                    const int i = (int)l;
                    if (l > 0 && rad_op_reads(b, op_acoef[i], &w.h2, 1) < 0) return RAD_E_INVAL;
                    if (rad_op_reads(b, op_fcoef[i], &w.h2, 1) < 0) return RAD_E_INVAL;
                    if (op_aconv_q[i]) {
                        if (l > 0) {
                            if (rad_op_reads(b, op_aconv_q[i], &w.h2, 1) < 0) return RAD_E_INVAL;
                            if (block_lo && rad_op_reads(b, op_aconv_q_lo[i], &w.h2, 1) < 0)
                                return RAD_E_INVAL;
                        }
                        if (rad_op_reads(b, op_fconv_q[i], &w.h2, 1) < 0) return RAD_E_INVAL;
                        if (block_lo && rad_op_reads(b, op_fconv_q_lo[i], &w.h2, 1) < 0)
                            return RAD_E_INVAL;
                    } else {
                        if (l > 0) {
                            if (rad_op_reads(b, op_aconv[i], &w.h2, 1) < 0 ||
                                rad_op_writes(b, op_aconv[i], &w.h, 1) < 0)
                                return RAD_E_INVAL;
                            if (block_lo &&
                                (rad_op_reads(b, op_aconv_lo[i], &w.h2, 1) < 0 ||
                                 rad_op_writes(b, op_aconv_lo[i], &w.h, 1) < 0))
                                return RAD_E_INVAL;
                        }
                        if (rad_op_reads(b, op_fconv[i], &w.h2, 1) < 0 ||
                            rad_op_writes(b, op_fconv[i], &w.h, 1) < 0)
                            return RAD_E_INVAL;
                        if (block_lo &&
                            (rad_op_reads(b, op_fconv_lo[i], &w.h2, 1) < 0 ||
                             rad_op_writes(b, op_fconv_lo[i], &w.h, 1) < 0))
                            return RAD_E_INVAL;
                    }
                }
                if (!op_aconv_q[0] && rad_op_reads(b, op_qh2, &w.h, 1) < 0) return RAD_E_INVAL;
                if (rad_op_reads(b, op_gather, &w.h2, 1) < 0) return RAD_E_INVAL;
                if (rad_op_reads(b, op_fconv_final, &w.attn, 1) < 0) return RAD_E_INVAL;
                if (block_lo && rad_op_reads(b, op_fconv_final_lo, &w.attn, 1) < 0)
                    return RAD_E_INVAL;
            } else {
                for (int i = 0; i < MAX_LAYERS; ++i)
                    op_aconv_an[i] = op_fconv_an[i] = op_aconv_an_lo[i] = op_fconv_an_lo[i] = 0;
                op_fconv_final = op_fconv_final_lo = 0;
            }
        }
    }
    /* LiLiCorr's head is the plugin's (rad_block_lilicorr.h), over sel_h. */
    if (cfg.lili) return RAD_OK;
    /* The target's head writes f32 logits (logits_gemm); the copies write the activation dtype. */
    const char* const dlt = w_thead ? "f32" : g.dtype;
    RAD_ARCH_TRY(dhead.declare_gemm(b, g, srows, head_rows(g), w.sel_h, w.dq, w.ds, w.dsum,
                                    w.dlog, w_thead));
    if (cfg.vocab_real > 0) {
        const int64_t off = head_sharded(g) ? g.vocab_off : 0;
        const int64_t lo  = std::max<int64_t>(cfg.vocab_real, off);
        const int64_t hi  = std::min<int64_t>(g.n_vocab_all, off + head_rows(g));
        pad_lo = hi > lo ? lo - off : 0;
        pad_n  = hi > lo ? hi - lo : 0;
        if (pad_n > 0) {
            op_dpad = rw(b, RAD_OP(b, "fill",
                            RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("n", pad_n),
                                       RAD_STR("dtype", dlt), RAD_F64("value", -1e30)),
                            RAD_NOWEIGHTS),
                        {}, {w.dlog});
            if (!op_dpad) return RAD_E_INVAL;
        }
    }
    if (cfg.scap > 0.0 && !cfg.cap_after) {
        op_dcap = rw(b, RAD_OP(b, "logit_softcap",
                        RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("n", head_rows(g)),
                                   RAD_F64("cap", cfg.scap), RAD_STR("dtype", dlt)),
                        RAD_NOWEIGHTS),
                    {w.dlog}, {w.dlog});
        if (!op_dcap) return RAD_E_INVAL;
    }
    /* Sharded, the top-R runs over this rank's plane, reports global ids and also writes the pair
     * plane the gather moves. Replicated, `vocab_off` is omitted: an optional parameter present
     * with value 0 is a different declaration from an absent one. */
    const bool rerank = w_lm && (dh_shard || g.world <= 1);
    if (!rerank) top_w = cfg.sel_topk;
    else if (top_w <= 0) top_w = kRerankR;
    RAD_ARCH_TRY(dhead.topk.declare_topk(b, g, srows, head_rows(g), top_w, dlt, dh_shard,
                                         w.dlog, w.cand, w.unary, w.dpair));
    if (rerank)
        RAD_ARCH_TRY(dhead.declare_rerank(b, g, srows, top_w, head_rows(g), dh_shard, w_lm,
                                          w.sel_h, w.cand, w.unary, w.dpair));
    RAD_ARCH_TRY(dhead.topk.declare_gather_merge(b, g, srows, top_w, g.dtype,
                                                 w.dpair, w.dgath, w.cand, w.unary));
    op_hp = rw(b, RAD_OP(b, "gemm_nt",
                  RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("N", cfg.sel_rank),
                             RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                  RAD_WEIGHTS(w_selp)),
              {w.sel_h}, {w.hp});
    /* `anchor_stride` is `block`: the operand is the step's token_ids, `block` per sequence with
     * the anchor first.
     *
     * A tree (Config::tree): `dflash_tree` grows `steps` nodes best-first over the same lattice
     * and the same edge scores, writing each node's parent beside its token. Where no library
     * serves it the block falls back to the chain and says so; the caller reads `cfg.tree` after
     * declare to decide whether to tell the core (rad_drafter_tree). --draft-coupling samples one
     * path per sequence, so a coupled drafter proposes the chain. */
    if (cfg.tree && (w.couple_draws || w.couple_state)) {
        rad_note(b, "DFlash2: --draft-coupling samples a chain; the drafter proposes no tree");
        cfg.tree = false;
    }
    if (cfg.tree) {
        op_sel = dflash_decl_tree(b, g, cfg.steps(), cfg.sel_topk, cfg.sel_rank, cfg.block,
                                  cfg.nodes(), cfg.tree_temp, w_pred, w_succ,
                                  {w.cand, w.unary, w.hp}, w.tokens, w.parents);
        if (!op_sel) {
            rad_note(b, "DFlash2: no library serves dflash_tree here; the drafter proposes its "
                        "selector's chain");
            cfg.tree = false;
        }
    }
    if (!cfg.tree)
        op_sel = dflash_decl_select(b, g, cfg.steps(), cfg.sel_topk, cfg.sel_rank, cfg.block,
                                    w_pred, w_succ, {w.cand, w.unary, w.hp}, w.tokens);
    if (block_lo && cfg.tree) {
        sel_lo_nodes = std::min<int64_t>(cfg.nodes(), block_lo - 1);
        op_sel_lo = dflash_decl_tree(b, g, block_lo - 1, cfg.sel_topk, cfg.sel_rank, block_lo,
                                     sel_lo_nodes, cfg.tree_temp, w_pred, w_succ,
                                     {w.cand, w.unary, w.hp}, w.tokens, w.parents);
        if (!op_sel_lo) {
            rad_note(b, "DFlash2: no library serves dflash_tree at the short block; the tree keeps "
                        "its own block under load");
            block_lo = 0;
            sel_lo_nodes = 0;
        }
    } else if (block_lo)
        op_sel_lo = dflash_decl_select(b, g, block_lo - 1, cfg.sel_topk, cfg.sel_rank, block_lo,
                                       w_pred, w_succ, {w.cand, w.unary, w.hp}, w.tokens);

    /* --draft-coupling: the walk again, sampled (abi/rad_spechub.h, rad_dflash_couple_step), over
     * the same lattice right after the greedy walk. A greedy request's row keeps the selector's
     * tokens; a sampled one gets x ~ Q at every position and the Q it was drawn from, which the
     * engine reads back and binds to the verify. The tokens stay global ids, so the engine's take
     * (ADV_BTAKE) is unchanged. */
    if (w.couple_draws || w.couple_state) {
        if (!w.couple_draws || !w.couple_state || cfg.steps() > RAD_MTP_COUPLE_MAX_ROUNDS ||
            cfg.sel_topk > RAD_DFLASH_COUPLE_MAX_K)
            return RAD_E_UNSUPPORTED;
        auto couple = [&](int64_t steps, int64_t stride) {
            return rw(b, RAD_OP(b, "dflash_couple_propose",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs), RAD_INT("steps", steps),
                                    RAD_INT("top_k", cfg.sel_topk), RAD_INT("rank", cfg.sel_rank),
                                    RAD_INT("n_vocab", g.n_vocab_all),
                                    RAD_INT("anchor_stride", stride),
                                    RAD_INT("max_rounds", cfg.steps()),
                                    RAD_F64("q_temp", cfg.q_temp)),
                         RAD_WEIGHTS(w_pred, w_succ)),
                      {w.cand, w.unary, w.hp, w.couple_draws, w.tokens},
                      {w.tokens, w.couple_state});
        };
        op_couple = couple(cfg.steps(), cfg.block);
        if (!op_couple) return RAD_E_INVAL;
        if (block_lo) {
            op_couple_lo = couple(block_lo - 1, block_lo);
            if (!op_couple_lo) return RAD_E_INVAL;
        }
    }

    /* The reads beside the all-reduces, after every weight they read is declared. */
    if (op_ar && cfg.prefetch > 0)
        for (int64_t l = 0; l < g.n_layer; ++l) {
            const int i = (int)l;
            pfa_w[i][0] = w_fcp[i];
            pfa_w[i][1] = w_gu[i].w;
            pff_w[i][0] = l + 1 < g.n_layer ? w_acp[i + 1] : w_thead ? w_thead : dhead.w_dh;
            pff_w[i][1] = l + 1 < g.n_layer ? w_q[i + 1].w : 0;
            for (int j = 0; j < 2; ++j) {
                op_pfa[i][j] = decl_prefetch(b, pfa_w[i][j], cfg.prefetch);
                op_pff[i][j] = decl_prefetch(b, pff_w[i][j], cfg.prefetch);
            }
            pfo_w[i]  = w_o[i].w;
            op_pfo[i] = decl_prefetch(b, pfo_w[i], cfg.prefetch);
        }

    return RAD_OK;
}

/* ------------------------------------------------------------------------------ the context pass */

inline void Dflash2::context(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok;
    if (T <= 0) return;
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot = kvb ? kvb->slot_mapping : nullptr;
    const RadKVGroupBatch* kvb_full = kv_full ? kv_batch(batch, kv_full) : nullptr;
    const int32_t* slot_full = kvb_full ? kvb_full->slot_mapping : nullptr;

    /* As wide as the prefill chunk, one launch per op (the fp8a8 pair covers every M). */
    RAD_ISSUE_N(c, op_qsrc, T, brows(w.src, T), brows(w.srcq, T), brows(w.srcs, T));
    if (fc_rows) {
        RAD_ISSUE_N(c, op_cfc, T, brows(w.srcq, T), brows(w.srcs, T), RAD_W(w_fc.w), RAD_W(w_fc.s),
                    brows(w.cpart, T), RAD_NONE, w_fc.bref());
        RAD_ISSUE_N(c, op_cgath, T * g.n_embd, bcol(w.cpart, fc_off, fc_share, T),
                    brows(w.c, T));
    } else {
        RAD_ISSUE_N(c, op_cfc, T, brows(w.srcq, T), brows(w.srcs, T), RAD_W(w_fc.w), RAD_W(w_fc.s),
                    brows(w.c, T), RAD_NONE, w_fc.bref());
    }
    if (op_cnorm_q) {
        RAD_ISSUE_N(c, op_cnorm_q, T, brows(w.c, T), RAD_NONE, RAD_W(w_hnorm),
                    brows(w.cq, T), brows(w.cs, T), RAD_NONE);
    } else {
        RAD_ISSUE_N(c, op_cnorm, T, brows(w.c, T), RAD_W(w_hnorm), brows(w.c, T));
        RAD_ISSUE_N(c, op_qc, T, brows(w.c, T), brows(w.cq, T), brows(w.cs, T));
    }

    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int i = (int)l;
        if (op_ckv_multi[i] && T <= kMultiMaxM) {
            RAD_ISSUE_N(c, op_ckv_multi[i], T,
                        brows(w.cq, T), brows(w.cs, T),
                        RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                        RAD_W(w_k[i].w), RAD_W(w_k[i].s),
                        RAD_W(w_v[i].w), RAD_W(w_v[i].s),
                        RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                        brows(w.ck, T), brows(w.cv, T), RAD_NONE, RAD_NONE, RAD_NONE);
        } else {
            RAD_ISSUE_N(c, op_ck[i], T, brows(w.cq, T), brows(w.cs, T),
                        RAD_W(w_k[i].w), RAD_W(w_k[i].s), brows(w.ck, T), RAD_NONE, w_k[i].bref());
            RAD_ISSUE_N(c, op_cv[i], T, brows(w.cq, T), brows(w.cs, T),
                        RAD_W(w_v[i].w), RAD_W(w_v[i].s), brows(w.cv, T), RAD_NONE, w_v[i].bref());
        }
        const bool is_full = kv_full && ((cfg.full_mask >> i) & 1u);
        const bool no_rope = ((cfg.no_rope_mask >> i) & 1u) != 0;
        const rad_kvgroup lkv = is_full ? kv_full : kv;
        const int32_t* lslot = is_full ? slot_full : slot;
        if (op_cqkr[i]) {
            RAD_ISSUE_N(c, op_cqkr[i], T, brows(w.ck, T), brows(w.ck, T), brows(w.cv, T),
                        praw(batch->positions, RAD_I32, T), RAD_W(w_kn[i]), RAD_W(w_kn[i]),
                        praw(lslot, RAD_I32, T), kv_cache(lkv, first_layer + i));
            continue;
        }
        RAD_ISSUE_N(c, op_cknorm[i], T * g.n_head_kv,
                    brows(w.ck, T), RAD_W(w_kn[i]), brows(w.ck, T));
        if (!no_rope)
            RAD_ISSUE_N(c, op_crope, T, brows(w.ck, T), praw(batch->positions, RAD_I32, T));
        RAD_ISSUE_N(c, is_full ? op_cstore_full : op_cstore, T, brows(w.ck, T), brows(w.cv, T),
                    praw(lslot, RAD_I32, T), kv_cache(lkv, first_layer + i));
    }
}

/* ------------------------------------------------------------------------------ the query pass */

inline void Dflash2::step(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok;
    if (T <= 0) return;
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
    const int32_t* table = kvb ? kvb->block_table  : nullptr;
    const int32_t* used  = kvb ? kvb->seqused      : nullptr;
    const RadKVGroupBatch* kvb_full = kv_full ? kv_batch(batch, kv_full) : nullptr;
    const int32_t* slot_full  = kvb_full ? kvb_full->slot_mapping : nullptr;
    const int32_t* table_full = kvb_full ? kvb_full->block_table  : nullptr;
    const int32_t* used_full  = kvb_full ? kvb_full->seqused      : nullptr;

    const int64_t NG = cfg.ng(g.n_embd);
    const int64_t half = cfg.taps * NG;      /* prepare's coefficients, then finish's */

    /* The block this pass was staged at: every drafting sequence carries the same number of rows,
     * the drafter's own block or its short one (rad_drafter_short_block). */
    const int64_t blk = batch->n_seq > 0 && T % batch->n_seq == 0 ? T / batch->n_seq : 0;
    const bool lo = block_lo > 0 && blk == block_lo;
    if (!lo && blk != cfg.block) {
        rad_step_fail(c, "dflash2: a query pass staged at a block this drafter has no ops for");
        return;
    }
    const rad_op* aconv    = lo ? op_aconv_lo       : op_aconv;
    const rad_op* fconv    = lo ? op_fconv_lo       : op_fconv;
    const rad_op* aconv_q  = lo ? op_aconv_q_lo     : op_aconv_q;
    const rad_op* fconv_q  = lo ? op_fconv_q_lo     : op_fconv_q;
    const rad_op* aconv_an = lo ? op_aconv_an_lo    : op_aconv_an;
    const rad_op* fconv_an = lo ? op_fconv_an_lo    : op_fconv_an;
    const rad_op  fconv_fn = lo ? op_fconv_final_lo : op_fconv_final;

    RAD_ISSUE_N(c, op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(w_tok), brows(w.x, T));
    if (op_embed_ar)
        RAD_ISSUE_N(c, op_embed_ar, (int64_t)T * g.n_embd, brows(w.x, T), RAD_NONE);
    if (op_post_embed)
        RAD_ISSUE_N(c, op_post_embed, T, brows(w.x, T), RAD_W(post_embed_w), brows(w.x, T));

    /* x += h2 waits for the norm after it, which takes it in (add_rmsnorm) where declared */
    bool add_pending = false;
    auto norm = [&](rad_op plain, rad_op folded, rad_weight wt) {
        if (add_pending && folded) {
            RAD_ISSUE_N(c, folded, T, brows(w.x, T), brows(w.h2, T), RAD_W(wt), brows(w.h, T));
        } else {
            if (add_pending) RAD_ISSUE_N(c, op_add, T, brows(w.x, T), brows(w.h2, T), brows(w.x, T));
            RAD_ISSUE_N(c, plain, T, brows(w.x, T), RAD_W(wt), brows(w.h, T));
        }
        add_pending = false;
    };

    rad_buf cur_h = w.h;
    norm(op_anorm[0], op_aan[0], w_anorm[0]);

    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int i = (int)l;

        /* ---- attention, wrapped in the two halves of one convolution */
        if (l > 0 && add_pending) {
            norm(op_anorm[i], op_aan[i], w_anorm[i]);
            cur_h = w.h;
        }
        RAD_ISSUE_N(c, op_acoef[i], T, brows(cur_h, T), RAD_W(w_acp[i]), brows(w.coef, T));
        if (aconv_q[i]) {
            RAD_ISSUE_N(c, aconv_q[i], T, brows(cur_h, T), bcol(w.coef, 0, half, T),
                        wrow_slice(w_acb[i], 0, 1, cfg.taps * g.n_embd),
                        brows(w.h2q, T), brows(w.h2s, T));
        } else {
            const rad_buf conv_out = (cur_h == w.h) ? w.h2 : w.h;
            RAD_ISSUE_N(c, aconv[i], T, brows(cur_h, T), bcol(w.coef, 0, half, T),
                        wrow_slice(w_acb[i], 0, 1, cfg.taps * g.n_embd), brows(conv_out, T));
            RAD_ISSUE_N(c, op_qh2, T, brows(conv_out, T), brows(w.h2q, T), brows(w.h2s, T));
        }
        if (op_qkv_multi[i] && T <= kMultiMaxM) {
            RAD_ISSUE_N(c, op_qkv_multi[i], T,
                        brows(w.h2q, T), brows(w.h2s, T),
                        RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                        RAD_W(w_q[i].w), RAD_W(w_q[i].s),
                        RAD_W(w_k[i].w), RAD_W(w_k[i].s),
                        RAD_W(w_v[i].w), RAD_W(w_v[i].s),
                        RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                        brows(w.q, T), brows(w.k, T), brows(w.v, T), RAD_NONE, RAD_NONE);
        } else {
            RAD_ISSUE_N(c, op_qp[i], T, brows(w.h2q, T), brows(w.h2s, T),
                        RAD_W(w_q[i].w), RAD_W(w_q[i].s), brows(w.q, T), RAD_NONE, w_q[i].bref());
            RAD_ISSUE_N(c, op_kp[i], T, brows(w.h2q, T), brows(w.h2s, T),
                        RAD_W(w_k[i].w), RAD_W(w_k[i].s), brows(w.k, T), RAD_NONE, w_k[i].bref());
            RAD_ISSUE_N(c, op_vp[i], T, brows(w.h2q, T), brows(w.h2s, T),
                        RAD_W(w_v[i].w), RAD_W(w_v[i].s), brows(w.v, T), RAD_NONE, w_v[i].bref());
        }
        prefetch_beside(c, op_pfo[i], pfo_w[i], T);
        const bool is_full = kv_full && ((cfg.full_mask >> i) & 1u);
        const bool no_rope = ((cfg.no_rope_mask >> i) & 1u) != 0;
        const rad_kvgroup lkv = is_full ? kv_full : kv;
        const RadKVGroupBatch* lkvb = is_full ? kvb_full : kvb;
        const int32_t* lslot  = is_full ? slot_full  : slot;
        const int32_t* ltable = is_full ? table_full : table;
        const int32_t* lused  = is_full ? used_full  : used;
        if (op_qkr[i]) {
            RAD_ISSUE_N(c, op_qkr[i], T, brows(w.q, T), brows(w.k, T), brows(w.v, T),
                        praw(batch->positions, RAD_I32, T), RAD_W(w_qn[i]), RAD_W(w_kn[i]),
                        praw(lslot, RAD_I32, T), kv_cache(lkv, first_layer + i));
        } else {
            RAD_ISSUE_N(c, op_qn[i], T * g.n_head, brows(w.q, T), RAD_W(w_qn[i]), brows(w.q, T));
            RAD_ISSUE_N(c, op_kn[i], T * g.n_head_kv,
                        brows(w.k, T), RAD_W(w_kn[i]), brows(w.k, T));
            if (!no_rope) {
                RAD_ISSUE_N(c, op_qrope, T, brows(w.q, T), praw(batch->positions, RAD_I32, T));
                RAD_ISSUE_N(c, op_krope, T, brows(w.k, T), praw(batch->positions, RAD_I32, T));
            }
            RAD_ISSUE_N(c, is_full ? op_store_full : op_store, T, brows(w.k, T), brows(w.v, T),
                        praw(lslot, RAD_I32, T), kv_cache(lkv, first_layer + i));
        }
        if (cfg.lili)
            RAD_ISSUE_N(c, op_attn_sink[i], batch->max_q_len,
                        brows(w.q, T), kv_cache(lkv, first_layer + i),
                        praw2(ltable, RAD_I32, batch->n_seq, lkvb ? lkvb->block_table_pitch : 0),
                        praw(lused, RAD_I32, batch->n_seq),
                        RAD_NONE, RAD_NONE,
                        praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                        RAD_W(w_sink[i]), brows(w.attn, T));
        else
            RAD_ISSUE_N(c, is_full ? op_attn_full : op_attn, batch->max_q_len,
                        brows(w.q, T), kv_cache(lkv, first_layer + i),
                        praw2(ltable, RAD_I32, batch->n_seq, lkvb ? lkvb->block_table_pitch : 0),
                        praw(lused, RAD_I32, batch->n_seq),
                        RAD_NONE, RAD_NONE,
                        praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                        brows(w.attn, T));
        RAD_ISSUE_N(c, op_qat, T, brows(w.attn, T), brows(w.atq, T), brows(w.ats, T));
        RAD_ISSUE_N(c, op_op[i], T, brows(w.atq, T), brows(w.ats, T),
                    RAD_W(w_o[i].w), RAD_W(w_o[i].s), brows(w.h, T), RAD_NONE, w_o[i].bref());
        for (int j = 0; j < 2; ++j) prefetch_beside(c, op_pfa[i][j], pfa_w[i][j], T);
        /* Reduce before the closing convolution. It is linear with coefficients from the
         * replicated norm, so either order gives the same result; reducing first keeps x's
         * update agreed across ranks. */
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
        if (aconv_an[i]) {
            RAD_ISSUE_N(c, aconv_an[i], T, brows(w.h, T), bcol(w.coef, half, half, T),
                        wrow_slice(w_acb[i], 1, 1, cfg.taps * g.n_embd),
                        brows(w.x, T), RAD_W(w_fnorm[i]), brows(w.h2, T));
            cur_h = w.h2;
        } else {
            RAD_ISSUE_N(c, aconv[i], T, brows(w.h, T), bcol(w.coef, half, half, T),
                        wrow_slice(w_acb[i], 1, 1, cfg.taps * g.n_embd), brows(w.h2, T));
            add_pending = true;
            /* ---- the feed-forward, wrapped in the other convolution */
            norm(op_fnorm[i], op_afn[i], w_fnorm[i]);
            cur_h = w.h;
        }

        RAD_ISSUE_N(c, op_fcoef[i], T, brows(cur_h, T), RAD_W(w_fcp[i]), brows(w.coef, T));
        if (fconv_q[i]) {
            RAD_ISSUE_N(c, fconv_q[i], T, brows(cur_h, T), bcol(w.coef, 0, half, T),
                        wrow_slice(w_fcb[i], 0, 1, cfg.taps * g.n_embd),
                        brows(w.h2q, T), brows(w.h2s, T));
        } else {
            const rad_buf conv_out = (cur_h == w.h) ? w.h2 : w.h;
            RAD_ISSUE_N(c, fconv[i], T, brows(cur_h, T), bcol(w.coef, 0, half, T),
                        wrow_slice(w_fcb[i], 0, 1, cfg.taps * g.n_embd), brows(conv_out, T));
            RAD_ISSUE_N(c, op_qh2, T, brows(conv_out, T), brows(w.h2q, T), brows(w.h2s, T));
        }
        if (op_gug[i] && T <= gated_rows) {
            RAD_ISSUE_N(c, op_gug[i], T, brows(w.h2q, T), brows(w.h2s, T),
                        RAD_W(w_gu[i].w), RAD_W(w_gu[i].s), brows(w.ffq, T), brows(w.ffs, T),
                        RAD_NONE);
        } else if (op_act_q) {
            RAD_ISSUE_N(c, op_gu[i], T, brows(w.h2q, T), brows(w.h2s, T),
                        RAD_W(w_gu[i].w), RAD_W(w_gu[i].s), brows(w.gate_up, T), RAD_NONE, w_gu[i].bref());
            RAD_ISSUE_N(c, op_act_q, T, brows(w.gate_up, T), brows(w.ffq, T), brows(w.ffs, T), RAD_NONE);
        } else {
            RAD_ISSUE_N(c, op_gu[i], T, brows(w.h2q, T), brows(w.h2s, T),
                        RAD_W(w_gu[i].w), RAD_W(w_gu[i].s), brows(w.gate_up, T), RAD_NONE, w_gu[i].bref());
            RAD_ISSUE_N(c, op_act, T, brows(w.gate_up, T), brows(w.ffn, T));
            RAD_ISSUE_N(c, op_qff, T, brows(w.ffn, T), brows(w.ffq, T), brows(w.ffs, T));
        }
        RAD_ISSUE_N(c, op_dn[i], T, brows(w.ffq, T), brows(w.ffs, T),
                    RAD_W(w_dn[i].w), RAD_W(w_dn[i].s), brows(w.h, T), RAD_NONE, w_dn[i].bref());
        for (int j = 0; j < 2; ++j) prefetch_beside(c, op_pff[i][j], pff_w[i][j], T);
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
        {
            const rad_op     fin_op = (l + 1 < g.n_layer) ? fconv_an[i] : fconv_fn;
            const rad_weight fin_wt = (l + 1 < g.n_layer) ? w_anorm[i + 1] : w_norm;
            if (fin_op) {
                RAD_ISSUE_N(c, fin_op, T, brows(w.h, T), bcol(w.coef, half, half, T),
                            wrow_slice(w_fcb[i], 1, 1, cfg.taps * g.n_embd),
                            brows(w.x, T), RAD_W(fin_wt), brows(w.h2, T));
                cur_h = w.h2;
            } else {
                RAD_ISSUE_N(c, fconv[i], T, brows(w.h, T), bcol(w.coef, half, half, T),
                            wrow_slice(w_fcb[i], 1, 1, cfg.taps * g.n_embd), brows(w.h2, T));
                add_pending = true;
            }
        }
    }

    if (add_pending) {
        norm(op_final, op_afinal, w_norm);
        cur_h = w.h;
    }

    /* The predicting rows, `steps` per sequence, named by the scheduler through out_ids. */
    const int64_t S = batch->n_out;
    if (S <= 0) return;
    RAD_ISSUE_N(c, op_gather, S, RAD_B(cur_h), praw(batch->out_ids, RAD_I32, S), brows(w.sel_h, S));
    if (cfg.lili) return;   /* the plugin's correlator takes sel_h from here */

    dhead.step_logits(c, S, w.sel_h, w.dq, w.ds, w.dsum, w.dlog, w_thead);
    if (op_dpad) RAD_ISSUE_N(c, op_dpad, S, bcol(w.dlog, pad_lo, pad_n, S));
    if (op_dcap) RAD_ISSUE_N(c, op_dcap, S, brows(w.dlog, S), brows(w.dlog, S));
    dhead.step_topk_rerank_merge(c, S, w.sel_h, w.dlog, w.cand, w.unary, w.dpair, w.dgath, w_lm);

    RAD_ISSUE_N(c, op_hp, S, brows(w.sel_h, S), RAD_W(w_selp), brows(w.hp, S));
    /* A tree's outputs as views exactly its nodes wide, at the buffers' row pitch: at the short
     * block it grows fewer nodes than a row holds, and the proposals are read at the full pitch. */
    const int64_t nn = lo ? sel_lo_nodes : cfg.nodes();
    if (cfg.tree)
        RAD_ISSUE_N(c, lo ? op_sel_lo : op_sel, batch->n_seq, bcol(w.cand, 0, cfg.sel_topk, S),
                    bcol(w.unary, 0, cfg.sel_topk, S), brows(w.hp, S),
                    praw(batch->token_ids, RAD_I32, T), RAD_W(w_pred), RAD_W(w_succ),
                    bcol(w.tokens, 0, nn, batch->n_seq), bcol(w.parents, 0, nn, batch->n_seq));
    else
        RAD_ISSUE_N(c, lo ? op_sel_lo : op_sel, batch->n_seq, bcol(w.cand, 0, cfg.sel_topk, S),
                    bcol(w.unary, 0, cfg.sel_topk, S), brows(w.hp, S),
                    praw(batch->token_ids, RAD_I32, T), RAD_W(w_pred), RAD_W(w_succ),
                    brows(w.tokens, batch->n_seq));
    if (op_couple)
        RAD_ISSUE_N(c, lo ? op_couple_lo : op_couple, batch->n_seq,
                    bcol(w.cand, 0, cfg.sel_topk, S), bcol(w.unary, 0, cfg.sel_topk, S),
                    brows(w.hp, S), praw(batch->token_ids, RAD_I32, T), RAD_W(w_pred),
                    RAD_W(w_succ), praw(batch->seq_ids, RAD_I32, batch->n_seq),
                    brows(w.couple_draws, batch->n_seq), brows(w.tokens, batch->n_seq),
                    RAD_B(w.couple_state));
}

/* Shared declaration driver for the standard DFlash2 drafter wiring: reads `draft.*` metadata,
 * validates geometry/scalars, declares the drafter KV group and activation buffers, invokes
 * Dflash2::declare(), and registers the drafter with the core. */
struct Dflash2MetaOpts {
    const char* tag          = "DFlash2";
    const char* log_prefix   = "radiance";
    const char* ck_head      = "lm_head.weight";
    int         base_layer   = 0;
    int         n_taps       = 0;
    int64_t     prefetch     = 0;
    int64_t     trained_blk  = 0;        /* > 0 overrides draft.dflash_config.block_size */
    rad_buf     src_buf      = 0;
    rad_weight  tok_embd     = 0;
    rad_weight  head_w       = 0;        /* non-zero enables logit_rerank probe on output.weight */
    bool        rerank_bf16  = false;    /* also allow RAD_BF16 output.weight for logit_rerank */
    bool        kv_repl_ok   = false;
    bool        allow_mixed_kv = false;
    bool        repl_layers  = false;    /* replicate drafter layers + KV across TP ranks */
    bool        check_embd   = false;    /* verify draft.hidden_size == target.n_embd */
    bool        speculators  = false;    /* vLLM speculators key layout (draft.* before draft.dflash_config.*) */
    bool        short_block  = false;
    bool        short_half_on_tree16 = false;
    bool        probe_i8     = true;     /* call Dflash2::probe_i8; false forces F8E4M3/128 */
    bool        allow_escale = false;    /* accept non-1.0 input_embedding_scale */
    bool        allow_logits = false;    /* accept non-default output_multiplier / final_logit_softcapping */
    bool        allow_couple = false;    /* wire --draft-coupling buffers when ctx->draft_coupling */
    bool*       tree         = nullptr;  /* in/out: requested tree mode, updated to df->cfg.tree */
    int (*on_wire)(RadBuilder*, const Geom&, int64_t qr, int64_t sr,
                   Dflash2&, Dflash2::Wire&, void*) = nullptr;
    void*       on_wire_ctx  = nullptr;
};

inline long long dflash2_meta_geti(const RadModelMeta* meta, const char* key,
                                   long long dflt, bool speculators) {
    return dflash_meta_geti(meta, key, dflt, speculators);
}

inline int declare_dflash2_from_meta(RadBuilder* b, Names& nm, const RadModelMeta* meta,
                                     const RadBuildCtx* ctx, const Geom& target,
                                     const Dflash2MetaOpts& o, Dflash2* df, Dflash2::Wire* dw_out,
                                     rad_kvgroup* kv_out) {
    if (!b || !meta || !ctx || !df || !dw_out || !kv_out) return RAD_E_INVAL;
    Geom dg{};
    RAD_ARCH_TRY(drafter_geom(dg, target, meta, o.tag, o.kv_repl_ok, o.repl_layers));
    if (dg.n_layer <= 0 || dg.n_layer > Dflash2::MAX_LAYERS) {
        fprintf(stderr, "%s: DFlash2 has %lld layers; this block carries 1..%d\n",
                o.log_prefix, (long long)dg.n_layer, Dflash2::MAX_LAYERS);
        return RAD_E_UNSUPPORTED;
    }

    const char* lp = o.speculators ? drafter_layer_prefix(meta) : "draft.";
    char key[160];
    if (o.check_embd) {
        std::snprintf(key, sizeof key, "%shidden_size", lp);
        const int64_t want = rad_meta_geti(meta, key,
                                           rad_meta_geti(meta, "draft.dflash_config.hidden_size", dg.n_embd));
        if (want != dg.n_embd) {
            fprintf(stderr, "%s: the DFlash2 drafter is %lld wide and the trunk %lld; they do not match\n",
                    o.log_prefix, (long long)want, (long long)dg.n_embd);
            return RAD_E_UNSUPPORTED;
        }
    }
    if (o.speculators) {
        std::snprintf(key, sizeof key, "%shidden_act", lp);
        const char* act = rad_meta_gets(meta, key, "silu");
        if (std::strcmp(act, "silu")) {
            fprintf(stderr, "%s: the DFlash2 drafter's MLP uses %s; the block's is silu\n",
                    o.log_prefix, act);
            return RAD_E_UNSUPPORTED;
        }
        if (dflash2_meta_geti(meta, "sample_from_anchor", 0, true)) {
            fprintf(stderr, "%s: this DFlash2 drafter samples from its anchor row; the block's "
                            "anchor predicts nothing\n", o.log_prefix);
            return RAD_E_UNSUPPORTED;
        }
    }

    Dflash2::Config dc{};
    dc.repl_layers = o.repl_layers;
    dc.short_block = o.short_block ? 1 : 0;
    dc.prefetch    = ctx->weight_prefetch_off ? 0 : o.prefetch;
    dc.n_taps      = o.n_taps;
    dc.block       = ctx->max_spec + 1;
    const long long trained = o.trained_blk > 0
        ? o.trained_blk : dflash2_meta_geti(meta, "block_size", 0, o.speculators);
    if (o.tree && *o.tree && trained > 1) {
        dc.block      = trained;
        dc.tree_nodes = ctx->max_spec;
    }
    dc.taps     = dflash2_meta_geti(meta, "conv_kernel_size", 2, o.speculators);
    dc.group    = dflash2_meta_geti(meta, "conv_group_size", 16, o.speculators);
    dc.sel_rank = dflash2_meta_geti(meta, "selector_rank", 0, o.speculators);
    dc.sel_topk = dflash2_meta_geti(meta, "selector_top_k", 0, o.speculators);
    if (dc.sel_rank <= 0 || dc.sel_topk <= 0) {
        fprintf(stderr, "%s: the DFlash2 drafter states no selector geometry (rank %lld, top_k %lld)\n",
                o.log_prefix, (long long)dc.sel_rank, (long long)dc.sel_topk);
        return RAD_E_INVAL;
    }

    uint32_t slide_mask = 0;
    {
        std::snprintf(key, sizeof key, "%slayer_types", lp);
        const char* lt = rad_meta_gets(meta, key, rad_meta_gets(meta, "draft.layer_types", nullptr));
        std::vector<int> sliding;
        if (lt && *lt)
            RAD_ARCH_TRY(parse_layer_kinds(o.tag, lt, {"sliding_attention"},
                                           "full_attention", &sliding));
        const bool any_full = std::find(sliding.begin(), sliding.end(), 0) != sliding.end();
        const bool any_slide = std::find(sliding.begin(), sliding.end(), 1) != sliding.end();
        if (any_full && any_slide && !o.allow_mixed_kv) {
            fprintf(stderr, "%s: the DFlash2 drafter mixes sliding and full layers; the block "
                            "takes one attention width for all of them\n", o.log_prefix);
            return RAD_E_UNSUPPORTED;
        }
        if (any_full && any_slide && (int64_t)sliding.size() != dg.n_layer) {
            fprintf(stderr, "%s: the DFlash2 drafter layer_types length (%zu) != num_hidden_layers (%lld)\n",
                    o.log_prefix, sliding.size(), (long long)dg.n_layer);
            return RAD_E_INVAL;
        }
        if (any_full && any_slide) {
            for (int64_t l = 0; l < dg.n_layer; ++l) {
                if (sliding[(size_t)l] == 0) dc.full_mask |= (1u << l);
                else slide_mask |= (1u << l);
            }
        }
        if (o.speculators) {
            std::snprintf(key, sizeof key, "%ssliding_window", lp);
            const long long win = rad_meta_geti(meta, key, 0);
            std::snprintf(key, sizeof key, "%suse_sliding_window", lp);
            if (any_slide || rad_meta_geti(meta, key, 0))
                dc.window = dflash2_meta_geti(meta, "swa_window_size", win, true);
            const long long nc = rad_meta_geti(meta, "draft.sliding_window_non_causal", -1);
            dc.causal = nc >= 0 ? (nc ? 0 : 1) : (rad_meta_geti(meta, "draft.is_causal", 0) ? 1 : 0);
        } else {
            dc.causal = rad_meta_geti(meta, "draft.is_causal", 0) ? 1 : 0;
            if (any_slide || rad_meta_geti(meta, "draft.use_sliding_window", 0) ||
                rad_meta_geti(meta, "draft.dflash_config.use_swa", 0))
                dc.window = rad_meta_geti(meta, "draft.dflash_config.swa_window_size",
                                          rad_meta_geti(meta, "draft.sliding_window", 0));
        }
        if (any_full && !any_slide) dc.window = 0;
        if (any_slide && dc.window <= 0) {
            fprintf(stderr, "%s: DFlash2 drafter has sliding layers with window %lld\n",
                    o.log_prefix, (long long)dc.window);
            return RAD_E_INVAL;
        }
        std::snprintf(key, sizeof key, "%sno_rope_layers", lp);
        const char* nr = rad_meta_gets(meta, key, rad_meta_gets(meta, "draft.no_rope_layers", nullptr));
        if (nr && *nr) {
            bool bad = false;
            for_each_token(nr, [&](const char* tok, size_t len) {
                char buf[32];
                if (len == 0 || len >= sizeof buf) {
                    fprintf(stderr, "%s: DFlash2 no_rope_layers has invalid token '%.*s'\n",
                            o.log_prefix, (int)len, tok);
                    bad = true;
                    return false;
                }
                std::memcpy(buf, tok, len);
                buf[len] = 0;
                char* end = nullptr;
                const long idx = std::strtol(buf, &end, 10);
                if (end == buf || *end != 0 || idx < 0 || idx >= dg.n_layer || idx >= 32) {
                    fprintf(stderr, "%s: DFlash2 no_rope_layers token '%s' is out of range for %lld layers\n",
                            o.log_prefix, buf, (long long)dg.n_layer);
                    bad = true;
                    return false;
                }
                dc.no_rope_mask |= (1u << idx);
                return true;
            });
            if (bad) return RAD_E_INVAL;
        }
    }

    if (dc.block < 2 || (dc.block & (dc.block - 1))) {
        fprintf(stderr, "%s: DFlash2's convolution masks the block position with block_size - 1, "
                        "so the query block has to be a power of two (%d draft tokens -> %lld, "
                        "trained at %lld)\n",
                o.log_prefix, ctx->max_spec, (long long)dc.block, trained);
        return RAD_E_UNSUPPORTED;
    }
    if (trained > 0 && trained != dc.block)
        rad_note(b, "DFlash2 was trained at block_size %lld (%lld draft tokens) and runs at %lld; "
                    "it accepts less away from its trained block length",
                 trained, trained - 1, (long long)dc.block);

    const double escale = rad_meta_getf(meta, "draft.dflash_config.input_embedding_scale", 1.0);
    const double omul   = rad_meta_getf(meta, "draft.dflash_config.output_multiplier", 1.0);
    const double scap   = rad_meta_getf(meta, "draft.dflash_config.final_logit_softcapping", 0.0);
    if ((!o.allow_escale && escale != 1.0) || (!o.allow_logits && (omul != 1.0 || scap != 0.0))) {
        fprintf(stderr, "%s: this DFlash2 checkpoint scales its input embedding by %g and its "
                        "draft logits by %g, and soft-caps them at %g, which is not enabled here\n",
                o.log_prefix, escale, omul, scap);
        return RAD_E_UNSUPPORTED;
    }
    dc.escale = escale;
    if (o.allow_logits) {
        dc.omul = omul;
        dc.scap = scap;
    }

    if (dc.full_mask) {
        RAD_ARCH_TRY(drafter_kv_group(b, nm, ctx, dg, dc.window, o.base_layer, kv_out,
                                      slide_mask, "kv_draft"));
        RAD_ARCH_TRY(drafter_kv_group(b, nm, ctx, dg, 0, o.base_layer, &df->kv_full,
                                      dc.full_mask, "kv_draft_full"));
        if (dc.repl_layers) {
            RAD_ARCH_TRY(rad_kv_group_replicated(b, *kv_out));
            RAD_ARCH_TRY(rad_kv_group_replicated(b, df->kv_full));
        }
    } else {
        RAD_ARCH_TRY(drafter_kv_group(b, nm, ctx, dg, dc.window, o.base_layer, kv_out));
        if (dc.repl_layers) RAD_ARCH_TRY(rad_kv_group_replicated(b, *kv_out));
    }

    const int64_t qd  = dg.n_head * dg.head_dim;
    const int64_t kvd = dg.n_head_kv * dg.head_dim;
    int64_t qr = dg.max_seqs * dc.block;
    if (qr > dg.max_tok) qr = dg.max_tok;
    const int64_t sr   = dg.max_seqs * dc.steps();
    const int64_t spad = ((sr + 15) / 16) * 16;

    Dflash2::Wire& dw = *dw_out;
    dw.src     = o.src_buf;
    dw.c       = decl_b(b, nm.f("df_c"),       dg.act_dtype, {dg.max_tok, dg.n_embd});
    dw.ck      = decl_b(b, nm.f("df_ck"),      dg.act_dtype, {dg.max_tok, kvd});
    dw.cv      = decl_b(b, nm.f("df_cv"),      dg.act_dtype, {dg.max_tok, kvd});
    dw.x       = decl_b(b, nm.f("df_x"),       dg.act_dtype, {qr, dg.n_embd});
    dw.h       = decl_b(b, nm.f("df_h"),       dg.act_dtype, {qr, dg.n_embd});
    dw.h2      = decl_b(b, nm.f("df_h2"),      dg.act_dtype, {qr, dg.n_embd});
    dw.coef    = decl_b(b, nm.f("df_coef"),    dg.act_dtype, {qr, dc.coef_dim(dg.n_embd)});
    dw.q       = decl_b(b, nm.f("df_q"),       dg.act_dtype, {qr, qd});
    dw.k       = decl_b(b, nm.f("df_k"),       dg.act_dtype, {qr, kvd});
    dw.v       = decl_b(b, nm.f("df_v"),       dg.act_dtype, {qr, kvd});
    dw.attn    = decl_b(b, nm.f("df_attn"),    dg.act_dtype, {qr, qd});
    if (o.probe_i8) {
        RAD_ARCH_TRY(Dflash2::probe_i8(b, nm, "draft", &dc.act_i8, &dc.act_g8));
        dc.fc_mapped = true;
    }
    const uint32_t dqt = dc.act_i8 ? RAD_I8 : RAD_F8E4M3;
    const int64_t  dqg = dc.act_i8 ? dc.act_g8 : (int64_t)RAD_SCALE_GROUP;
    if (dc.act_i8 && !dc.repl_layers && dg.world > 1 && dg.n_ff_all % dqg == 0 &&
        dg.n_ff % dqg != 0 && dg.n_ff_all >= (int64_t)dg.world * dqg) {
        const int64_t nb = dg.n_ff_all / dqg;
        const int64_t base = nb / dg.world, extra = nb % dg.world;
        const int64_t b0 = (int64_t)dg.rank * base + std::min<int64_t>(dg.rank, extra);
        dc.ff_lo = b0 * dqg;
        dc.ff_hi = (b0 + base + (dg.rank < extra ? 1 : 0)) * dqg;
        dg.n_ff = dc.ff_hi - dc.ff_lo;
    }
    dw.gate_up = decl_b(b, nm.f("df_gate_up"), dg.act_dtype, {qr, 2 * dg.n_ff});
    dw.ffn     = decl_b(b, nm.f("df_ffn"),     dg.act_dtype, {qr, dg.n_ff});
    if (dc.act_i8 && ((dc.n_taps * dg.n_embd) % dqg || dg.n_embd % dqg || qd % dqg ||
                      dg.n_ff % dqg)) {
        fprintf(stderr, "radiance: a rotated int8 drafter takes widths in whole %lld-column scale "
                        "groups; this one is n_embd %lld, q %lld, n_ff %lld\n", (long long)dqg,
                (long long)dg.n_embd, (long long)qd, (long long)dg.n_ff);
        return RAD_E_INVAL;
    }
    dflash_decl_act_pair(b, nm, "df_srcq", "df_srcs", dqt, dqg, dg.max_tok,
                         dc.n_taps * dg.n_embd, &dw.srcq, &dw.srcs);
    dflash_decl_act_pair(b, nm, "df_cq",   "df_cs",   dqt, dqg, dg.max_tok, dg.n_embd,
                         &dw.cq,   &dw.cs);
    dflash_decl_act_pair(b, nm, "df_h2q",  "df_h2s",  dqt, dqg, qr, dg.n_embd, &dw.h2q, &dw.h2s);
    dflash_decl_act_pair(b, nm, "df_atq",  "df_ats",  dqt, dqg, qr, qd,        &dw.atq, &dw.ats);
    dflash_decl_act_pair(b, nm, "df_ffq",  "df_ffs",  dqt, dqg, qr, dg.n_ff,   &dw.ffq, &dw.ffs);
    dw.sel_h   = decl_b(b, nm.f("df_selh"), dg.act_dtype, {sr, dg.n_embd});
    dw.hp      = decl_b(b, nm.f("df_hp"),   dg.act_dtype, {sr, dc.sel_rank});
    dw.dq      = decl_b(b, nm.f("df_dq"),   RAD_I8,  {sr, dg.n_embd});
    dw.ds      = decl_b(b, nm.f("df_ds"),   RAD_F32, {sr, 1});
    dw.dsum    = decl_b(b, nm.f("df_dsum"), RAD_F32, {dg.n_embd / 128, spad});
    if (o.head_w) {
        const uint32_t hd = weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16);
        const bool ok_dt = hd == RAD_F8E4M3 || hd == RAD_I8 || (o.rerank_bf16 && hd == RAD_BF16);
        if (ok_dt && (Dflash2::head_sharded(dg) || dg.world <= 1)) {
            df->w_lm  = o.head_w;
            df->top_w = Dflash2::kRerankR;
        }
    }
    if (o.on_wire) RAD_ARCH_TRY(o.on_wire(b, dg, qr, sr, *df, dw, o.on_wire_ctx));
    dw.dlog    = decl_b(b, nm.f("df_dlog"), df->w_thead ? (uint32_t)RAD_F32 : dg.act_dtype,
                        {sr, Dflash2::head_rows(dg)});

    const int64_t tw = df->w_lm ? df->top_w : dc.sel_topk;
    dw.cand  = decl_b(b, nm.f("df_cand"),  RAD_I32, {sr, tw});
    dw.unary = decl_b(b, nm.f("df_unary"), RAD_F32, {sr, tw});
    if (Dflash2::head_sharded(dg)) {
        dw.dpair = decl_b(b, nm.f("df_dpair"), RAD_F32, {sr, tw, 2});
        dw.dgath = decl_b(b, nm.f("df_dgath"), RAD_F32, {sr, (int64_t)dg.world * tw, 2});
    }
    const int64_t nodes = dc.tree_nodes > 0 ? dc.tree_nodes : dc.steps();
    dw.tokens = decl_b(b, nm.f("dflash_tokens"), RAD_I32, {dg.max_seqs, nodes});
    if (o.tree && *o.tree) {
        dc.tree      = true;
        dc.tree_temp = 1.25;
        dw.parents   = decl_b(b, nm.f("dflash_parents"), RAD_I32, {dg.max_seqs, nodes});
        if (o.short_half_on_tree16 && dc.block >= 16 && (dc.block & (dc.block - 1)) == 0) {
            dc.short_block = 1;
            dc.short_rows  = dc.block / 2;
        }
    }

    if (o.allow_couple && ctx->draft_coupling) {
        if (dc.steps() > RAD_MTP_COUPLE_MAX_ROUNDS || dc.sel_topk > RAD_DFLASH_COUPLE_MAX_K ||
            dc.sel_rank % RAD_DFLASH_EDGE_PARTS || dc.sel_rank > RAD_DFLASH_COUPLE_MAX_R) {
            rad_note(b, "--draft-coupling on: DFlash2's coupled walk takes at most %d drafts, %d "
                        "candidates and a selector rank that is a multiple of %d up to %d",
                     RAD_MTP_COUPLE_MAX_ROUNDS, RAD_DFLASH_COUPLE_MAX_K, RAD_DFLASH_EDGE_PARTS,
                     RAD_DFLASH_COUPLE_MAX_R);
            return RAD_E_UNSUPPORTED;
        }
        dc.q_temp = 0.6;
        dw.couple_draws = decl_b(b, nm.f("mtp_couple_draws"), RAD_U32,
                                 {dg.max_seqs, RAD_MTP_COUPLE_DRAW_WORDS}, RAD_BUF_PERSIST);
        dw.couple_state = decl_b(b, nm.f("mtp_couple_state"), RAD_U32,
                                 {dc.steps(), dg.max_seqs, RAD_MTP_COUPLE_STATE_WORDS},
                                 RAD_BUF_PERSIST);
        if (!dw.couple_draws || !dw.couple_state) return RAD_E_INVAL;
        rad_note(b, "DFlash2 coupled: the walk samples x~Q (FP64 softmax of its edge scores / %g "
                    "over the best eight candidates) at each of %lld positions, and the sampler "
                    "couples the target's own draw to it; fixed-seed tokens are NOT preserved",
                 dc.q_temp, (long long)dc.steps());
    }

    RAD_ARCH_TRY(df->declare(b, nm, dg, dc, o.base_layer, *kv_out, o.tok_embd, "draft",
                             o.ck_head ? nm.ckpt("%s", o.ck_head) : nullptr, dw));
    if (o.tree) {
        *o.tree = df->cfg.tree;
        if (!*o.tree && nodes != dc.steps()) {
            fprintf(stderr, "%s: a DFlash2 tree of %lld nodes needs dflash_tree, which no library "
                            "serves here; the block's chain is %lld\n",
                    o.log_prefix, (long long)nodes, (long long)dc.steps());
            return RAD_E_UNSUPPORTED;
        }
    }

    RAD_ARCH_TRY(dflash_decl_drafter(b, "dflash2", ctx->max_spec, dc.block, dw.tokens, nodes,
                                     dc.full_mask ? 0 : dc.window,
                                     (int32_t)dflash2_meta_geti(meta, "mask_token_id", -1,
                                                                o.speculators),
                                     o.log_prefix));
    if (o.tree && *o.tree) {
        RAD_ARCH_TRY(rad_drafter_tree(b, dw.parents));
        if (df->block_lo > 0) {
            RAD_ARCH_TRY(rad_drafter_short_block(b, df->block_lo));
            rad_note(b, "DFlash2 drafter: a short block of %lld rows, a tree of %lld nodes over it",
                     (long long)df->block_lo, (long long)df->sel_lo_nodes);
        }
        rad_note(b, "DFlash2 drafter: a tree of %lld nodes a step (softmax temperature %.3g) over "
                    "the lattice of its %lld-row block, verified in %lld rows", (long long)nodes,
                 dc.tree_temp, (long long)dc.block, (long long)nodes + 1);
    } else if (df->block_lo > 0) {
        RAD_ARCH_TRY(rad_drafter_short_block(b, df->block_lo));
    }

    rad_note(b, "DFlash2 drafter: %lld layers at absolute %d..%d, %lld heads / %lld kv x %lld, "
                "ffn %lld, %s attention with a %lld-token window, %d trunk tap(s); one forward "
                "proposes %lld tokens through the candidate selector",
             (long long)dg.n_layer, o.base_layer, o.base_layer + (int)dg.n_layer - 1,
             (long long)dg.n_head, (long long)dg.n_head_kv, (long long)dg.head_dim,
             (long long)dg.n_ff, dc.causal ? "causal" : "non-causal", (long long)dc.window,
             o.n_taps, (long long)dc.steps());
    if (dc.omul != 1.0 || dc.scap > 0.0)
        rad_note(b, "DFlash2 logits: output_multiplier %g, softcap %g", dc.omul, dc.scap);
    return RAD_OK;
}

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_DFLASH2_H */
