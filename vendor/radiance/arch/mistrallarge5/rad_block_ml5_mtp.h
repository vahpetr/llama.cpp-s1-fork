/* rad_block_ml5_mtp.h -- NemoChonk-Nano's MTP draft head (`mtp_*`, `mtp_layers.0.*`) as a serial
 * drafter (RAD_DRAFT_SERIAL), around the one SDSA + shortcut-MoE layer the plugin declares with
 * its own blocks (Sdsa, NemoChonkMoe) at layer index n_sub (72).
 *
 * The math is the MistralLarge5 architecture specification §1 (ML5's MistralLarge5MTP, vllm-fork
 * vllm/models/mistral/mistral_large5/nvidia/mtp.py):
 *
 *   h   = gather(the trunk's final hidden, norm(wide readout)), at the rows this pass continues
 *         from (§1.4); on rounds 2..depth, the head's own `y` from the round before
 *   e   = embed(the token one position on; the batch builder already shifted token_ids)
 *   x0  = mtp_linear @ concat( RMSNorm(e; mtp_norm_e), RMSNorm(h; mtp_norm_h) )   embedding first
 *   a   = SDSA(RMSNorm(x0; attention_norm))                       NoPE, its own core + index KV
 *   r1  = x0 + a
 *   U   = routed(RMSNorm(x0; shortcut_moe_pre_norm)) + shared(RMSNorm(r1; ffn_norm))
 *   y   = RMSNorm(U + r1; mtp_norm)          logits = y @ output.weight^T (the trunk's head)
 *
 * One residual stream, no wide residual, no shortcut reader: the shortcut is the PRE-attention
 * residual x0 itself (§1.3). `y` is both the logits input and the next round's `h` (§1.3, §1.5).
 * The embedding and the head are the trunk's (no mtp_* embedding or output tensor exists).
 *
 * Passes (RadBatch::draft_pass): a history pass (< 0) runs over every row the trunk step had:
 * every row writes the draft layer's core and index caches, and the shortcut MoE, the final norm
 * and the head run on the proposal rows only (draft_out_ids), gathered to the front of x0 and r1
 * after the attention. A round (> 1) is one row a sequence and runs everything.
 *
 * Declared in three parts around the plugin's Sdsa and NemoChonkMoe, in issue order: `inputs`
 * (gather, embedding, the two input norms, mtp_linear, attention_norm), then the plugin's Sdsa,
 * `join` (the residual add, the proposal-row selection, ffn_norm and shortcut_moe_pre_norm), the
 * plugin's NemoChonkMoe (combine on: routed + shared into its `out`), then `head`. With `headstart`
 * the routed arm's input (the proposal rows of x0 and shortcut_moe_pre_norm: it reads nothing of
 * the attention) is `route`, declared and issued ahead of the Sdsa, so the plugin can post the CPU
 * tail's experts there and the CPU computes them while the card runs the attention.
 *
 * Rounding (recorded for a parity hunt): every rmsnorm rounds once after the gain where the
 * reference rounds the normalised value before it (the trunk's choice too); the fused add+norm's
 * f32 sums (r1, U + r1) are rounded to bf16 before the norm reads them; mtp_linear is a plain bf16
 * GEMM with f32 accumulation (the reference serves an MXFP8 re-quantisation, `qscale_weight`,
 * as it does for the trunk). */
#ifndef RAD_BLOCK_ML5_MTP_H
#define RAD_BLOCK_ML5_MTP_H

#include <arch/rad_block_mtp_q.h>
#include <arch/rad_draft_head.h>
#include <arch/rad_linear.h>
#include "rad_spechub.h"

#include <cstdio>
#include <string>
#include <vector>

namespace rad {
namespace arch {

struct Ml5Mtp {
    /* The trunk's: its final hidden states and logits, its embedding and head, and the scratch
     * the layer's blocks read and write (the normed activation, the shortcut's, and the branch
     * output both blocks write). */
    struct Wire {
        rad_buf    final_hidden = 0, logits = 0, branch = 0;
        rad_weight token = 0, head = 0;
        ActQ       act{}, route{};
        bool       images = false;   /* the trunk declares the vision tower: image rows merge here too */
        bool       shortcut_moe = true; /* Nano true; Flash 422B false */
        bool       calib = false;
        bool       coupled = false;
        bool       weights_only = false; /* rad-convert beside another drafter: declare, do not register */
        /* Selection view of the trunk head and this rank's shortlist ids when coupled with
         * --draft-vocab (empty = full vocabulary). */
        const char* head_src = nullptr;
        std::vector<int32_t> vocab;
        /* Optional 2-bit draft head + rerank + coupling buffers (0 = use full logits_gemm). */
        rad_buf    dq = 0, ds = 0, dsum = 0, dlog = 0, didx = 0, dval = 0;
        rad_buf    dpair = 0, dgath = 0;
        rad_buf    couple_draws = 0, couple_state = 0;
    };
    static constexpr int kDepth = 3;   /* params.json mtp.depth; --num-speculative-tokens auto */
    static constexpr int64_t kDraftTopR = 8;
    static constexpr const char* kPre = "mtp_layers.0";

    static const char* head_name(Names& nm) { return nm.f("draft_head.weight"); }

    Names   nm{ "mtp" };
    Geom    g{};
    Wire    w{};
    int     layer = 72;
    int64_t E = 3072;
    bool    q2 = false, fuse_sdsa_ar = false, fuse_sdsa_ar_q = false;
    /* The routed arm's input is written ahead of the attention (declare_route / step_route). */
    bool    headstart = false;
    rad_buf hidden = 0, embedding = 0, eh_part = 0, x0 = 0, r1 = 0, tmp = 0, out = 0, branch2 = 0;
    ActQ    concat{};
    rad_weight en = 0, hn = 0, an = 0, fn = 0, sn = 0, norm = 0;
    rad_weight sl_head = 0;
    rad_buf    sl_logits = 0, sl_ids = 0;
    mutable bool sl_uploaded = false;
    LinearQ eh{};
    DraftHeadQ2 dhead{};
    rad_op op_prev = 0, op_embed = 0, op_embed_ar = 0, op_en = 0, op_hn = 0, op_eh_ag = 0;
    rad_op op_en_q = 0, op_en_ar = 0, op_en_ar_q = 0, op_hn_q = 0;
    rad_op op_resid = 0, op_sel_x = 0, op_sel_b = 0, op_sel_r = 0, op_back_r = 0, op_ar_ffn = 0;
    rad_op op_moe_combine = 0, op_ar_head = 0, op_final = 0, op_norm = 0, op_final_norm = 0;
    rad_op op_head = 0;
    rad_op op_couple[RAD_MTP_COUPLE_MAX_ROUNDS] = {};
    NormQuantPair attn_nq{}, ffn_nq{}, route_nq{};
    mistrallarge5::ImageRows images{}; /* rad_block_vision.h (included first): the image rows (0: none) */

    /* Whether the MTP SDSA output all-reduce can fold into step_join's residual add + ffn_norm
     * (with rotated int8 quantisation on an IQ8R trunk, or plain bf16 ar_rmsnorm on a bf16 trunk)
     * at two ranks on the exact wire. */
    static bool can_fuse_sdsa_ar(RadBuilder* b, const Geom& g, const ActQ& act) {
        if (g.world != 2 || !g.wire_exact || (g.n_embd & 7) != 0) return false;
        if (act.q8_fed && act.q8_rot && act.cq() && act.cs() && (g.n_embd % act.cg()) == 0)
            return rad_op_declared(b, "ar_rmsnorm_had_quant_i8g") != 0;
        if (!act.cq() && !act.cs())
            return rad_op_declared(b, "ar_rmsnorm") != 0;
        return false;
    }

    /* The scope the head's declared names take: "mtp", under the model's own scope if any. */
    void scope(const char* model_scope) {
        std::string s = model_scope && *model_scope ? std::string(model_scope) + ".mtp" : "mtp";
        nm = Names(s.c_str());
    }

    /* mtp_linear's name map, once: the plugin asks its encoding before declaring anything else
     * of the head (a container without the head answers none). */
    bool eh_mapped = false;
    int map_eh(RadBuilder* b) {
        if (eh_mapped) return RAD_OK;
        RAD_ARCH_TRY(map_copy(b, nm.f("eh_proj.weight"), nm.ckpt("mtp_linear.weight")));
        eh_mapped = true;
        return RAD_OK;
    }

    /* The buffers, the weights, and the ops up to the attention's input (`w.act`). */
    int declare_inputs(RadBuilder* b, const Geom& geom, const Wire& wire, int l) {
        g = geom;
        w = wire;
        layer = l;
        E = g.n_embd;
        if (!b || !w.final_hidden || (!w.calib && (!w.logits || !w.head)) || !w.branch ||
            !w.token || !w.act.x || (w.shortcut_moe && !w.route.x) || (!w.calib && g.max_spec < 1) ||
            (w.calib && (g.max_spec != 0 || w.coupled)))
            return RAD_E_INVAL;
        const int64_t T = g.max_tok;
        op_prev = op_embed = op_embed_ar = op_en = op_hn = 0;
        op_en_q = op_en_ar = op_en_ar_q = op_hn_q = 0;
        concat = ActQ{};
        hidden = decl_b(b, nm.f("hidden"), RAD_BF16, { T, E }, RAD_BUF_PERSIST);
        embedding = decl_b(b, nm.f("embedding"), RAD_BF16, { T, E });
        concat.x = decl_b(b, nm.f("concat"), RAD_BF16, { T, 2 * E });
        x0 = decl_b(b, nm.f("x0"), RAD_BF16, { T, E });
        r1 = decl_b(b, nm.f("r1"), RAD_BF16, { T, E });
        tmp = decl_b(b, nm.f("rows"), RAD_BF16, { T, E });
        out = decl_b(b, nm.f("final"), RAD_BF16, { T, E });
        if (!hidden || !embedding || !concat.x || !x0 || !r1 || !tmp || !out) return RAD_E_INVAL;
        RAD_ARCH_TRY(map_eh(b));
        const bool i8 = g.i8_group != 0;
        RadEncoding eh_enc{};
        const bool eh_known = weight_enc(b, nm.f("eh_proj.weight"), &eh_enc);
        const bool eh_i8_rot = i8 && eh_known &&
                               (linear_is_w8h(eh_enc) || linear_is_wnh(eh_enc)) &&
                               linear_w8h_group(eh_enc) == g.i8_group;
        /* When eh_proj is rotated int8 at the trunk's scale group, each input norm can rotate and
         * quantise straight into its half of concat.q8/s8 (E divides cleanly by 128 and 256, so
         * the two halves share no rotation block or scale group), eliminating eh_proj's separate
         * had_quant_act_i8g launch. */
        const bool fuse_in_q8 = eh_i8_rot && (E % g.i8_group) == 0 &&
                                rad_op_declared(b, "rmsnorm_had_quant_i8g") != 0;
        if (fuse_in_q8) concat.q8_fed = concat.q8_rot = true;
        RAD_ARCH_TRY(concat.declare_qs(b, nm, g, "concat", 2 * E, 0, i8, !i8,
                                       i8 ? g.i8_group : (int64_t)RAD_SCALE_GROUP));
        const auto grp = grp_layer(layer);
        auto gain = [&](const char* n, const char* src) {
            const char* name = nm.f("%s", n);
            if (map_copy(b, name, src) < 0) return (rad_weight)0;
            return decl_w(b, name, RAD_F32, { E }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        };
        en = gain("enorm.weight", "mtp_norm_e.weight");
        hn = gain("hnorm.weight", "mtp_norm_h.weight");
        norm = gain("output_norm.weight", "mtp_norm.weight");
        char bare[64];
        std::snprintf(bare, sizeof bare, "blk.%d.attn_norm.weight", layer);
        an = gain(bare, nm.ckpt("%s.attention_norm.weight", kPre));
        std::snprintf(bare, sizeof bare, "blk.%d.ffn_norm.weight", layer);
        fn = gain(bare, nm.ckpt("%s.ffn_norm.weight", kPre));
        std::snprintf(bare, sizeof bare, "blk.%d.route_norm.weight", layer);
        if (w.shortcut_moe) {
            sn = gain(bare, nm.ckpt("%s.shortcut_moe_pre_norm.weight", kPre));
            if (!sn) return RAD_E_INVAL;
        }
        if (!en || !hn || !norm || !an || !fn) return RAD_E_INVAL;

        op_prev = rw(b, RAD_OP(b, "gather_rows",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     { w.final_hidden }, { hidden });
        op_embed = rw(b, RAD_OP(b, "embed_lookup",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                           RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                           RAD_INT("vocab_offset", g.vocab_off)),
                                RAD_WEIGHTS(w.token)),
                      {}, { embedding });
        if (w.images) RAD_ARCH_TRY(images.declare(b, T, E, embedding));
        auto decl_embed_ar = [&]() {
            /* Vocab-split lookup: each token's row comes from one rank, so the sum is exact. */
            op_embed_ar = rw(b, RAD_OP(b, "all_reduce",
                                       RAD_PARAMS(RAD_INT("world_size", g.world),
                                                  RAD_RANGE("numel", E, T * E),
                                                  RAD_STR("dtype", g.dtype), RAD_INT("exact", 1),
                                                  RAD_INT("min_bytes", g.wire_min_bytes)),
                                       RAD_NOWEIGHTS),
                             { embedding }, { embedding });
            return op_embed_ar != 0;
        };
        if (fuse_in_q8) {
            if (g.world == 2 && rad_op_declared(b, "ar_rmsnorm_had_quant_i8g") != 0) {
                op_en_ar_q = rw(b, RAD_OP(b, "ar_rmsnorm_had_quant_i8g",
                                          RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                                     RAD_F64("eps", g.eps),
                                                     RAD_INT("group", concat.cg()),
                                                     RAD_INT("world_size", g.world),
                                                     RAD_STR("dtype", "bf16"), RAD_F64("wadd", 0.0)),
                                          RAD_WEIGHTS(en)),
                                { embedding }, { concat.q8, concat.s8, embedding });
                if (!op_en_ar_q) return RAD_E_INVAL;
            } else {
                if (g.world > 1 && !decl_embed_ar()) return RAD_E_INVAL;
                op_en_q = rw(b, RAD_OP(b, "rmsnorm_had_quant_i8g",
                                       RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                                  RAD_F64("eps", g.eps),
                                                  RAD_INT("group", concat.cg()),
                                                  RAD_STR("dtype", "bf16"), RAD_F64("wadd", 0.0)),
                                       RAD_WEIGHTS(en)),
                             { embedding }, { concat.q8, concat.s8 });
                if (!op_en_q) return RAD_E_INVAL;
            }
            op_hn_q = rw(b, RAD_OP(b, "rmsnorm_had_quant_i8g",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                              RAD_F64("eps", g.eps), RAD_INT("group", concat.cg()),
                                              RAD_STR("dtype", "bf16"), RAD_F64("wadd", 0.0)),
                                   RAD_WEIGHTS(hn)),
                         { hidden }, { concat.q8, concat.s8 });
            if (!op_prev || !op_embed || !op_hn_q) return RAD_E_INVAL;
        } else {
            if (g.world == 2 && (E & 7) == 0 && rad_op_declared(b, "ar_rmsnorm") != 0) {
                op_en_ar = rw(b, RAD_OP(b, "ar_rmsnorm",
                                        RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                                   RAD_F64("eps", g.eps),
                                                   RAD_INT("world_size", g.world),
                                                   RAD_STR("dtype", "bf16"), RAD_F64("wadd", 0.0)),
                                        RAD_WEIGHTS(en)),
                              { embedding }, { embedding, concat.x });
                if (!op_en_ar) return RAD_E_INVAL;
            } else {
                if (g.world > 1 && !decl_embed_ar()) return RAD_E_INVAL;
                op_en = rmsnorm(b, en, embedding, concat.x);
                if (!op_en) return RAD_E_INVAL;
            }
            op_hn = rmsnorm(b, hn, hidden, concat.x);
            if (!op_prev || !op_embed || !op_hn) return RAD_E_INVAL;
        }
        eh.mapped = eh_mapped;
        bool shard_eh = g.world > 1 && E % g.world == 0 && (E / g.world) % 16 == 0 &&
                        rad_op_declared(b, "all_gather") != 0;
        if (shard_eh) {
            RadEncoding eh_enc{};
            if (weight_enc(b, nm.f("eh_proj.weight"), &eh_enc)) {
                if (rad_enc_is(&eh_enc, "trellis")) {
                    const RadEncPlane* tp = rad_enc_plane(&eh_enc, "trellis");
                    if (tp && tp->block[0] > 0 && (E / g.world) % tp->block[0] != 0) shard_eh = false;
                } else if (!rad_enc_is(&eh_enc, "plain") && (E / g.world) % 128 != 0) {
                    /* Quantized i8/w4 prefill GEMMs require N to be a multiple of 128. */
                    shard_eh = false;
                }
            }
        }
        eh_part = 0;
        op_eh_ag = 0;
        if (shard_eh) {
            const int64_t eh_n = E / g.world;
            eh_part = decl_b(b, nm.f("eh_part"), RAD_BF16, { T, eh_n });
            if (!eh_part) return RAD_E_INVAL;
            RAD_ARCH_TRY(eh.declare(b, nm, g, "eh_proj", eh_n, 2 * E, RAD_SHARD_ROW, grp,
                                    { nm.ckpt("mtp_linear.weight") }, concat, eh_part));
            op_eh_ag = rw(b,
                          RAD_OP(b, "all_gather",
                                 RAD_PARAMS(RAD_INT("world_size", g.world),
                                            RAD_RANGE("numel", eh_n, T * eh_n),
                                            RAD_STR("dtype", "bf16"), RAD_INT("row", eh_n)),
                                 RAD_NOWEIGHTS),
                          { eh_part }, { x0 });
            if (!op_eh_ag) return RAD_E_INVAL;
        } else {
            RAD_ARCH_TRY(eh.declare(b, nm, g, "eh_proj", E, 2 * E, RAD_SHARD_NONE, grp,
                                    { nm.ckpt("mtp_linear.weight") }, concat, x0));
        }
        return attn_nq.declare(b, g, an, x0, w.act, E);
    }

    /* The routed arm's input ahead of the attention: x0's proposal rows on a history pass, and
     * shortcut_moe_pre_norm over them (or over x0 itself). declare_join then leaves both out. One
     * rank only: the fused join reduces x0 in place. */
    int declare_route(RadBuilder* b) {
        if (w.calib || !w.shortcut_moe || g.world > 1) return RAD_E_INVAL;
        headstart = true;
        op_sel_x = select(b, x0, tmp);
        if (!op_sel_x) return RAD_E_INVAL;
        RAD_ARCH_TRY(route_nq.declare(b, g, sn, x0, w.route, E));
        return rad_op_reads(b, route_nq.op_norm, RAD_BUFS(tmp));
    }

    /* Between the attention (which wrote `w.branch`) and the MoE: r1 = x0 + attention; on a
     * history pass the proposal rows of x0 and the branch gathered before the MoE inputs. When
     * `fuse_ar` is true (TP2 exact wire), `w.branch` arrives unreduced from SDSA and the
     * reduction, residual add, ffn_norm (and rotated int8 quantisation) fuse into one op. */
    int declare_join(RadBuilder* b, bool fuse_ar = false) {
        const int64_t T = g.max_tok;
        fuse_sdsa_ar = fuse_ar;
        fuse_sdsa_ar_q = false;
        op_resid = op_sel_b = op_sel_r = op_back_r = op_ar_ffn = 0;
        if (!headstart) op_sel_x = 0;
        if (headstart && fuse_ar) return RAD_E_INVAL;
        if (fuse_sdsa_ar) {
            op_sel_x = select(b, x0, r1);
            op_sel_b = select(b, w.branch, tmp);
            if (!op_sel_x || !op_sel_b) return RAD_E_INVAL;
            if (w.shortcut_moe) {
                RAD_ARCH_TRY(route_nq.declare(b, g, sn, x0, w.route, E));
                RAD_ARCH_TRY(rad_op_reads(b, route_nq.op_norm, RAD_BUFS(r1)));
            }
            if (w.act.q8_fed && w.act.q8_rot && w.act.cq() && w.act.cs()) {
                fuse_sdsa_ar_q = true;
                op_ar_ffn = rw(b, RAD_OP(b, "ar_rmsnorm_had_quant_i8g",
                                         RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                                    RAD_F64("eps", g.eps),
                                                    RAD_INT("group", w.act.cg()),
                                                    RAD_INT("world_size", g.world),
                                                    RAD_STR("dtype", "bf16"), RAD_F64("wadd", 0.0)),
                                         RAD_WEIGHTS(fn)),
                               { w.branch, tmp, x0, r1 },
                               { w.branch, tmp, x0, r1, w.act.cq(), w.act.cs(), w.act.x });
            } else {
                op_ar_ffn = rw(b, RAD_OP(b, "ar_rmsnorm",
                                         RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                                    RAD_F64("eps", g.eps),
                                                    RAD_INT("world_size", g.world),
                                                    RAD_STR("dtype", "bf16"), RAD_F64("wadd", 0.0)),
                                         RAD_WEIGHTS(fn)),
                               { w.branch, tmp, x0, r1 },
                               { w.branch, tmp, x0, r1, w.act.x });
            }
            return op_ar_ffn ? RAD_OK : RAD_E_INVAL;
        }
        if (!w.calib && w.shortcut_moe) {
            if (!headstart) op_sel_x = select(b, x0, tmp);
            op_sel_b = select(b, w.branch, out);
        }
        op_resid = rw(b, RAD_OP(b, "add",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                           RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                      { x0, tmp, w.branch, out }, { r1 });
        if (!w.calib && !w.shortcut_moe) {
            op_sel_x = select(b, x0, tmp);
            op_sel_r = select(b, r1, tmp);
            op_back_r = cast_op(b, T, E, "bf16", "bf16", tmp, r1);
            if (!op_sel_x || !op_sel_r || !op_back_r) return RAD_E_INVAL;
        }
        if ((!w.calib && w.shortcut_moe && (!op_sel_x || !op_sel_b)) || !op_resid)
            return RAD_E_INVAL;
        RAD_ARCH_TRY(ffn_nq.declare(b, g, fn, r1, w.act, E));
        if (!w.shortcut_moe || headstart) return RAD_OK;
        RAD_ARCH_TRY(route_nq.declare(b, g, sn, x0, w.route, E));
        if (w.calib) return RAD_OK;
        return rad_op_reads(b, route_nq.op_norm, RAD_BUFS(tmp));
    }

    /* After the MoE (which wrote routed + shared into `w.branch`, or unreduced partials into
     * `w.branch` + `moe_branch2` when `fuse_moe_ar` is true): the final combine/reduce/add/norm,
     * the output kept as the next round's hidden, the logits (or 2-bit draft head + rerank +
     * coupling), and the drafter's declaration. */
    int declare_head(RadBuilder* b, bool fuse_moe_ar = false, rad_buf moe_branch2 = 0) {
        if (w.calib) {
            RadDrafterDecl dd{};
            dd.name = "mtp";
            dd.kind = RAD_DRAFT_HISTORY;
            dd.depth = 0;
            dd.mask_token = -1;
            return w.weights_only ? RAD_OK : rad_declare_drafter(b, &dd);
        }
        const int64_t T = g.max_tok;
        branch2 = moe_branch2;
        op_moe_combine = op_ar_head = op_final = op_norm = op_final_norm = 0;
        if (fuse_moe_ar) {
            if (branch2) {
                op_moe_combine = add(b, T, w.branch, branch2, w.branch);
                if (!op_moe_combine) return RAD_E_INVAL;
            }
            op_ar_head = rw(b, RAD_OP(b, "ar_rmsnorm",
                                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                                 RAD_F64("eps", g.eps),
                                                 RAD_INT("world_size", g.world),
                                                 RAD_STR("dtype", "bf16"), RAD_F64("wadd", 0.0)),
                                      RAD_WEIGHTS(norm)),
                            { w.branch, r1 }, { w.branch, r1, hidden });
            if (!op_ar_head) return RAD_E_INVAL;
            if (fuse_sdsa_ar) {
                RAD_ARCH_TRY(rad_op_reads(b, op_ar_head, RAD_BUFS(x0)));
                RAD_ARCH_TRY(rad_op_writes(b, op_ar_head, RAD_BUFS(x0)));
            }
        } else if (rad_op_declared(b, "add_rmsnorm")) {
            op_final_norm = rw(b, RAD_OP(b, "add_rmsnorm",
                                         RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                                    RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                                         RAD_WEIGHTS(norm)),
                               { r1, w.branch }, { r1, hidden });
            if (!op_final_norm) return RAD_E_INVAL;
            if (fuse_sdsa_ar) {
                RAD_ARCH_TRY(rad_op_reads(b, op_final_norm, RAD_BUFS(x0)));
                RAD_ARCH_TRY(rad_op_writes(b, op_final_norm, RAD_BUFS(x0)));
            }
        } else {
            op_final = add(b, T, w.branch, r1, tmp);
            op_norm = rmsnorm(b, norm, tmp, hidden);
            if (!op_final || !op_norm) return RAD_E_INVAL;
            if (fuse_sdsa_ar) RAD_ARCH_TRY(rad_op_reads(b, op_final, RAD_BUFS(x0)));
        }
        q2 = w.dq && w.ds && w.dsum && w.dlog && w.didx && w.dval;
        for (int i = 0; i < RAD_MTP_COUPLE_MAX_ROUNDS; ++i) op_couple[i] = 0;
        if (q2) {
            const bool sl = w.head_src && !w.vocab.empty();
            const bool dh_shard = sl ? (g.world > 1 && w.dpair && w.dgath)
                                     : (vocab_head_sharded(g) && w.dpair && w.dgath);
            const int dh_split = dh_shard ? RAD_SHARD_ROW : RAD_SHARD_NONE;
            const int64_t hrows = sl ? (int64_t)w.vocab.size()
                                     : (dh_shard ? g.n_vocab : g.n_vocab_all);
            sl_head = 0;
            sl_logits = 0;
            sl_ids = 0;
            sl_uploaded = false;
            dhead.topk.ids = 0;
            if (sl) {
                const int64_t n = (int64_t)w.vocab.size();
                sl_head = decl_view(b, nm.f("draft_head.weight"), w.head_src, nullptr,
                                    weight_codes_dtype(b, w.head_src, RAD_BF16), { n, E },
                                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
                sl_logits = decl_b(b, nm.f("draft_logits"), RAD_F32, { g.max_logit_rows, n });
                sl_ids = decl_b(b, nm.f("draft_vocab"), RAD_I32, { n }, RAD_BUF_PERSIST);
                if (!sl_head || !sl_logits || !sl_ids) return RAD_E_INVAL;
                RAD_ARCH_TRY(rad_weight_row_order(b, sl_head, w.vocab.data(), n));
                dhead.topk.ids = sl_ids;
                RAD_ARCH_TRY(dhead.declare_gemm(b, g, g.max_logit_rows, hrows, hidden, w.dq, w.ds,
                                                w.dsum, sl_logits, sl_head));
                RAD_ARCH_TRY(dhead.topk.declare_topk(b, g, g.max_logit_rows, hrows, kDraftTopR,
                                                     "f32", dh_shard, sl_logits, w.didx, w.dval,
                                                     w.dpair));
            } else {
                RAD_ARCH_TRY(dhead.declare_weights(b, head_name(nm), nm.f("draft_head.scale"),
                                                   hrows, E, dh_split, grp_layer(layer), false,
                                                   true));
                RAD_ARCH_TRY(dhead.declare_gemm(b, g, g.max_logit_rows, hrows, hidden, w.dq, w.ds,
                                                w.dsum, w.dlog));
                RAD_ARCH_TRY(dhead.topk.declare_topk(b, g, g.max_logit_rows, hrows, kDraftTopR,
                                                     "bf16", dh_shard, w.dlog, w.didx, w.dval,
                                                     w.dpair));
            }
            /* The coarse U2 head is reranked against the exact trunk head; a shortlist head already
             * reads the exact head, and a split shortlist's global ids cross rank shards, so only
             * single-rank shortlist reranks. */
            if ((!sl && (dh_shard || g.world <= 1)) || (sl && g.world <= 1))
                RAD_ARCH_TRY(dhead.declare_rerank(b, g, g.max_logit_rows, kDraftTopR, g.n_vocab,
                                                  dh_shard, w.head, hidden, w.didx, w.dval,
                                                  w.dpair));
            RAD_ARCH_TRY(dhead.topk.declare_gather_merge(b, g, g.max_logit_rows, kDraftTopR,
                                                         sl ? "f32" : "bf16", w.dpair, w.dgath,
                                                         w.didx, w.dval));
            if (w.couple_draws || w.couple_state) {
                if (!w.couple_draws || !w.couple_state || g.max_spec < 1 ||
                    g.max_spec > RAD_MTP_COUPLE_MAX_ROUNDS || (!dhead.op_drerank && !sl_head) ||
                    (g.world > 1 && !dhead.topk.op_merge))
                    return RAD_E_UNSUPPORTED;
                if (!rad_op_declared(b, "mtp_couple_propose")) {
                    fprintf(stderr, "radiance: mistrallarge5: load spechub kernels for "
                                    "--draft-coupling on\n");
                    return RAD_E_UNSUPPORTED;
                }
                for (int rd = 1; rd <= g.max_spec; ++rd) {
                    op_couple[rd - 1] = rw(
                        b, RAD_OP(b, "mtp_couple_propose",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs),
                                             RAD_INT("n_vocab", g.n_vocab_all),
                                             RAD_INT("round", rd),
                                             RAD_INT("max_rounds", g.max_spec)),
                                  RAD_NOWEIGHTS),
                        { w.didx, w.dval, w.couple_draws }, { w.didx, w.couple_state });
                    if (!op_couple[rd - 1]) return RAD_E_INVAL;
                }
            }
        } else {
            op_head = rw(b, RAD_OP(b, "logits_gemm",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                              RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", E),
                                              RAD_STR("dtype", "bf16")),
                                   RAD_WEIGHTS(w.head)),
                         { hidden }, { w.logits });
            if (!op_head) return RAD_E_INVAL;
        }
        RadDrafterDecl dd{};
        dd.name = "mtp";
        dd.kind = RAD_DRAFT_SERIAL;
        dd.depth = (int)g.max_spec;
        dd.mask_token = -1;
        if (q2) {
            dd.proposal = w.didx;
            dd.proposal_pitch = kDraftTopR;
        }
        return w.weights_only ? RAD_OK : rad_declare_drafter(b, &dd);
    }

    /* The rows a pass runs its MoE and head on: the proposal rows of a history pass, every row of
     * a draft round. */
    static int64_t head_rows(const RadBatch* batch, bool calib = false) {
        return (!calib && batch->draft_pass < 0) ? batch->n_draft_out : batch->n_tok;
    }

    /* The shortlist's ids into their device table, once, on the rank's stream ahead of the first
     * pass that reads them (a copy, not an op: no recorded pass replays it). */
    void upload_vocab(RadCtx* c) const {
        if (!sl_ids || sl_uploaded) return;
        void* dst = rad_buf_ptr(c, sl_ids);
        if (!dst || rad_memcpy_async(dst, w.vocab.data(), (int64_t)(w.vocab.size() * 4),
                                     rad_stream(c)) < 0) {
            rad_step_fail(c, "mistrallarge5: the draft vocabulary's table did not upload");
            return;
        }
        sl_uploaded = true;
    }

    /* When SDSA's reduction folds into step_join and no proposal-row gather is needed (draft
     * rounds, or a 1-row-per-sequence history pass where L == T), step_join updates x0 in place
     * to r1 after route_nq reads x0, and step_head reads x0 as its residual. */
    bool join_uses_x0(const RadBatch* batch) const {
        return fuse_sdsa_ar && (batch->draft_pass > 1 || head_rows(batch, w.calib) == batch->n_tok);
    }

    void step_inputs(RadCtx* c, const RadBatch* batch) const {
        const int64_t T = batch->n_tok;
        if (batch->draft_pass < 0 && batch->n_out > 0)
            RAD_ISSUE_N(c, op_prev, batch->n_out, RAD_B(w.final_hidden),
                        praw(batch->out_ids, RAD_I32, batch->n_out), brows(hidden, batch->n_out));
        RAD_ISSUE_N(c, op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(w.token),
                    brows(embedding, T));
        images.step(c, batch, T, E);
        if (op_hn_q) {
            const int64_t s_cols = E / concat.cg();
            if (op_en_ar_q) {
                RAD_ISSUE_N(c, op_en_ar_q, T, brows(embedding, T), RAD_NONE, RAD_W(en),
                            bcol(concat.q8, 0, E, T), bcol(concat.s8, 0, s_cols, T), RAD_NONE);
            } else {
                if (op_embed_ar)
                    RAD_ISSUE_N(c, op_embed_ar, T * E, brows(embedding, T), RAD_NONE);
                RAD_ISSUE_N(c, op_en_q, T, brows(embedding, T), RAD_NONE, RAD_W(en),
                            bcol(concat.q8, 0, E, T), bcol(concat.s8, 0, s_cols, T), RAD_NONE);
            }
            RAD_ISSUE_N(c, op_hn_q, T, brows(hidden, T), RAD_NONE, RAD_W(hn),
                        bcol(concat.q8, E, E, T), bcol(concat.s8, s_cols, s_cols, T), RAD_NONE);
        } else {
            if (op_en_ar) {
                RAD_ISSUE_N(c, op_en_ar, T, brows(embedding, T), RAD_NONE, RAD_W(en),
                            bcol(concat.x, 0, E, T));
            } else {
                if (op_embed_ar)
                    RAD_ISSUE_N(c, op_embed_ar, T * E, brows(embedding, T), RAD_NONE);
                RAD_ISSUE_N(c, op_en, T, brows(embedding, T), RAD_W(en), bcol(concat.x, 0, E, T));
            }
            RAD_ISSUE_N(c, op_hn, T, brows(hidden, T), RAD_W(hn), bcol(concat.x, E, E, T));
        }
        if (op_eh_ag) {
            const int64_t eh_n = E / g.world;
            eh.step(c, concat, eh_part, T);
            RAD_ISSUE_N(c, op_eh_ag, T * eh_n, brows(eh_part, T), brows(x0, T));
        } else {
            eh.step(c, concat, x0, T);
        }
        attn_nq.step(c, T, an, x0, w.act);
    }
    /* declare_route's part of a pass that runs the head (one that has proposal rows). */
    void step_route(RadCtx* c, const RadBatch* batch) const {
        const int64_t T = batch->n_tok, L = head_rows(batch);
        if (batch->draft_pass > 1 || L == T) {
            route_nq.step(c, L, sn, x0, w.route);
            return;
        }
        RAD_ISSUE_N(c, op_sel_x, L, brows(x0, T), praw(batch->draft_out_ids, RAD_I32, L),
                    brows(tmp, L));
        route_nq.step(c, L, sn, tmp, w.route);
    }
    void step_join(RadCtx* c, const RadBatch* batch) const {
        const int64_t T = batch->n_tok, L = head_rows(batch, w.calib);
        if (fuse_sdsa_ar) {
            if (join_uses_x0(batch)) {
                if (w.shortcut_moe) route_nq.step(c, L, sn, x0, w.route);
                issue_ar_ffn(c, L, w.branch, x0);
            } else {
                const RadOperand ids = praw(batch->draft_out_ids, RAD_I32, L);
                RAD_ISSUE_N(c, op_sel_x, L, brows(x0, T), ids, brows(r1, L));
                RAD_ISSUE_N(c, op_sel_b, L, brows(w.branch, T), ids, brows(tmp, L));
                if (w.shortcut_moe) route_nq.step(c, L, sn, r1, w.route);
                issue_ar_ffn(c, L, tmp, r1);
            }
            return;
        }
        if (batch->draft_pass > 1 || L == T) {
            RAD_ISSUE_N(c, op_resid, L, brows(x0, L), brows(w.branch, L), brows(r1, L));
            ffn_nq.step(c, L, fn, r1, w.act);
            if (w.shortcut_moe && !headstart) route_nq.step(c, L, sn, x0, w.route);
            return;
        }
        const RadOperand ids = praw(batch->draft_out_ids, RAD_I32, L);
        if (!w.shortcut_moe) {
            RAD_ISSUE_N(c, op_resid, T, brows(x0, T), brows(w.branch, T), brows(r1, T));
            RAD_ISSUE_N(c, op_sel_r, L, brows(r1, T), ids, brows(tmp, L));
            RAD_ISSUE_N(c, op_back_r, L, brows(tmp, L), brows(r1, L));
            ffn_nq.step(c, L, fn, r1, w.act);
            return;
        }
        if (!headstart) RAD_ISSUE_N(c, op_sel_x, L, brows(x0, T), ids, brows(tmp, L));
        RAD_ISSUE_N(c, op_sel_b, L, brows(w.branch, T), ids, brows(out, L));
        RAD_ISSUE_N(c, op_resid, L, brows(tmp, L), brows(out, L), brows(r1, L));
        ffn_nq.step(c, L, fn, r1, w.act);
        if (!headstart) route_nq.step(c, L, sn, tmp, w.route);
    }
    /* Pruned history join when step_history_tail1 (L == 1) or step_history_pruned (L == S > 1)
     * wrote the L proposal rows' attention outputs directly into w.branch[0..L-1]: gathers only
     * the L proposal rows of x0 and runs the residual add + MoE input norms on L rows. */
    void step_join_pruned(RadCtx* c, const RadBatch* batch) const {
        const int64_t T = batch->n_tok, L = batch->n_draft_out;
        const RadOperand ids = praw(batch->draft_out_ids, RAD_I32, L);
        if (fuse_sdsa_ar) {
            RAD_ISSUE_N(c, op_sel_x, L, brows(x0, T), ids, brows(r1, L));
            if (w.shortcut_moe) route_nq.step(c, L, sn, r1, w.route);
            issue_ar_ffn(c, L, w.branch, r1);
            return;
        }
        if (!headstart) RAD_ISSUE_N(c, op_sel_x, L, brows(x0, T), ids, brows(tmp, L));
        RAD_ISSUE_N(c, op_resid, L, brows(tmp, L), brows(w.branch, L), brows(r1, L));
        ffn_nq.step(c, L, fn, r1, w.act);
        if (w.shortcut_moe && !headstart) route_nq.step(c, L, sn, tmp, w.route);
    }
    void step_head(RadCtx* c, const RadBatch* batch) const {
        if (w.calib) return;
        const int64_t L = head_rows(batch, w.calib);
        const rad_buf res = join_uses_x0(batch) ? x0 : r1;
        if (op_moe_combine)
            RAD_ISSUE_N(c, op_moe_combine, L, brows(w.branch, L), brows(branch2, L),
                        brows(w.branch, L));
        if (op_ar_head) {
            RAD_ISSUE_N(c, op_ar_head, L, brows(w.branch, L), brows(res, L), RAD_W(norm),
                        brows(hidden, L));
        } else if (op_final_norm) {
            RAD_ISSUE_N(c, op_final_norm, L, brows(res, L), brows(w.branch, L), RAD_W(norm),
                        brows(hidden, L));
        } else {
            RAD_ISSUE_N(c, op_final, L, brows(w.branch, L), brows(res, L), brows(tmp, L));
            RAD_ISSUE_N(c, op_norm, L, brows(tmp, L), RAD_W(norm), brows(hidden, L));
        }
        if (q2) {
            const bool sl = sl_head != 0;
            dhead.step_logits(c, L, hidden, w.dq, w.ds, w.dsum, sl ? sl_logits : w.dlog,
                               sl ? sl_head : 0);
            dhead.step_topk_rerank_merge(c, L, hidden, sl ? sl_logits : w.dlog, w.didx, w.dval,
                                         w.dpair, w.dgath, w.head);
            if (op_couple[0]) {
                const int rd = batch->draft_pass < 0 ? 1 : batch->draft_pass;
                RAD_ISSUE_N(c, op_couple[rd - 1], L, brows(w.didx, L), brows(w.dval, L),
                            praw(batch->seq_ids, RAD_I32, batch->n_seq), brows(w.couple_draws, L),
                            RAD_B(w.couple_state));
            }
        } else {
            RAD_ISSUE_N(c, op_head, L, brows(hidden, L), RAD_W(w.head), brows(w.logits, L));
        }
    }

private:
    void issue_ar_ffn(RadCtx* c, int64_t L, rad_buf br, rad_buf res) const {
        if (fuse_sdsa_ar_q) {
            RAD_ISSUE_N(c, op_ar_ffn, L, brows(br, L), brows(res, L), RAD_W(fn),
                        brows(w.act.cq(), L), brows(w.act.cs(), L), brows(w.act.x, L));
        } else {
            RAD_ISSUE_N(c, op_ar_ffn, L, brows(br, L), brows(res, L), RAD_W(fn),
                        brows(w.act.x, L));
        }
    }
    rad_op rmsnorm(RadBuilder* b, rad_weight gain, rad_buf in, rad_buf o) const {
        return rw(b, RAD_OP(b, "rmsnorm",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", E),
                                       RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(gain)),
                  { in }, { o });
    }
    rad_op add(RadBuilder* b, int64_t rows, rad_buf a, rad_buf c, rad_buf o) const {
        return rw(b, RAD_OP(b, "add",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", E),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { a, c }, { o });
    }
    rad_op select(RadBuilder* b, rad_buf src, rad_buf dst) const {
        return rw(b, RAD_OP(b, "gather_rows",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", E),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { src }, { dst });
    }
};

}  // namespace arch
}  // namespace rad
#endif
