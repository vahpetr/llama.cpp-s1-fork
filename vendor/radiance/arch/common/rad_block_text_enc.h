/* rad_block_text_enc.h -- shared Qwen3 / Qwen3-VL causal text encoder block for diffusion models
 * (anima, flux3, krea2, qwenimage21). Encapsulates the embedding, scratch buffers, per-layer
 * norms/projections/QK-norm-RoPE/attention/SwiGLU-MLP, and per-layer step. */
#ifndef RAD_BLOCK_TEXT_ENC_H
#define RAD_BLOCK_TEXT_ENC_H

#include <arch/rad_arch.h>
#include <arch/rad_linear.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace rad { namespace arch {

struct QwenTeCfg {
    const char* ckpt_pre       = "model"; /* e.g. "model", "model.language_model", m.te_pre */
    const char* mrope_sections = nullptr; /* null = 1D RoPE; non-null = "imrope" sections string */
    int64_t     max_tok        = 0;       /* buffer height T */
    int64_t     linear_max_tok = 0;       /* max_tok passed to LinearQ::declare (0 = g.max_tok) */
    bool        use_cross_attn = false;   /* true = attn_cross (cu + cuk), false = attn_dense (cu) */
    bool        shard_tp       = true;    /* true = ROW/COL TP + allreduce, false = RAD_SHARD_NONE */
    bool        use_pair       = true;    /* true = declare_pair(i8, g8, had_quant_act_i8g) */
    bool        dual_rope      = false;   /* true = always declare 1D NeoX op_qkr + optional op_qkr_m */
    bool        i8             = false;
    int64_t     g8             = RAD_SCALE_GROUP;
    int         access         = RAD_ACCESS_PER_TOKEN;
};

struct QwenTeBufs {
    rad_weight w_tok = 0;
    rad_buf    b_tx = 0, b_tkv = 0, b_th2 = 0, b_tgu = 0;
    ActQ       a_th{}, a_tattn{}, a_tffn{};
    rad_op     op_embed = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& g, const QwenTeCfg& cfg) {
        const int64_t T = cfg.max_tok;
        const int64_t q_dim = g.q_dim(), kv_dim = g.kv_dim(), E = g.n_embd;
        const int64_t pair_T = cfg.linear_max_tok;
        RAD_ARCH_TRY(map_copy(b, nm.f("te.token_embd.weight"),
                              nm.ckpt("%s.embed_tokens.weight", cfg.ckpt_pre)));
        w_tok = decl_w(b, nm.f("te.token_embd.weight"), RAD_BF16, { g.n_vocab_all, E },
                       RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
        b_tx      = decl_b(b, nm.f("te.x"), RAD_BF16, { T, E });
        a_th.x    = decl_b(b, nm.f("te.h"), RAD_BF16, { T, E });
        b_tkv     = decl_b(b, nm.f("te.qkv"), RAD_BF16, { T, q_dim + 2 * kv_dim });
        a_tattn.x = decl_b(b, nm.f("te.attn"), RAD_BF16, { T, q_dim });
        b_th2     = decl_b(b, nm.f("te.h2"), RAD_BF16, { T, E });
        b_tgu     = decl_b(b, nm.f("te.gate_up"), RAD_BF16, { T, 2 * g.n_ff });
        a_tffn.x  = decl_b(b, nm.f("te.ffn"), RAD_BF16, { T, g.n_ff });
        if (cfg.use_pair) {
            RAD_ARCH_TRY(a_th.declare_pair(b, nm, g, "te.h", E, pair_T, cfg.i8, cfg.g8,
                                           "had_quant_act_i8g"));
            RAD_ARCH_TRY(a_tattn.declare_pair(b, nm, g, "te.attn", q_dim, pair_T, cfg.i8, cfg.g8,
                                              "had_quant_act_i8g"));
            RAD_ARCH_TRY(a_tffn.declare_pair(b, nm, g, "te.ffn", g.n_ff, pair_T, cfg.i8, cfg.g8,
                                             "gated_had_quant_i8g"));
        } else {
            RAD_ARCH_TRY(a_th.declare_qs(b, nm, g, "te.h", E, T));
            RAD_ARCH_TRY(a_tattn.declare_qs(b, nm, g, "te.attn", q_dim, T));
            RAD_ARCH_TRY(a_tffn.declare_qs(b, nm, g, "te.ffn", g.n_ff, T));
        }
        op_embed = rw(b, RAD_OP(b, "embed_lookup",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                           RAD_INT("n_vocab", g.n_vocab_all),
                                           RAD_STR("dtype", "bf16"), RAD_INT("vocab_offset", 0)),
                                RAD_WEIGHTS(w_tok)),
                      {}, { b_tx });
        return op_embed && w_tok && b_tx ? RAD_OK : RAD_E_INVAL;
    }

    void step_embed(RadCtx* c, const int32_t* token_ids, int64_t T) const {
        RAD_ISSUE_N(c, op_embed, T, praw(token_ids, RAD_I32, T), RAD_W(w_tok), brows(b_tx, T));
    }
};

struct QwenTeLayer {
    rad_weight w_n1 = 0, w_n2 = 0, w_qn = 0, w_kn = 0;
    rad_op     op_n1 = 0, op_qkr = 0, op_qkr_m = 0, op_attn = 0, op_ar1 = 0, op_add1 = 0;
    rad_op     op_n2 = 0, op_ar2 = 0, op_add2 = 0;
    QuantAct   q_h{}, q_attn{}, q_h2{};
    LinearQ    qkv{}, o{}, gate_up{}, down{};
    GateQuant  gq{};

    int declare(RadBuilder* b, Names& nm, const Geom& g, const QwenTeBufs& buf,
                const QwenTeCfg& cfg, int l) {
        const int64_t T = cfg.max_tok, lt = cfg.linear_max_tok;
        const int64_t q_dim = g.q_dim(), kv_dim = g.kv_dim(), E = g.n_embd;
        const int sh_row = cfg.shard_tp ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        const int sh_col = cfg.shard_tp ? RAD_SHARD_COL : RAD_SHARD_NONE;
        const char* lp = nm.ckpt("%s.layers.%d", cfg.ckpt_pre, l);

        w_n1 = wcopy(b, nm.f("te.blk.%d.attn_norm.weight", l),
                     nm.ckpt("%s.input_layernorm.weight", lp), RAD_F32, { E }, cfg.access, l);
        w_n2 = wcopy(b, nm.f("te.blk.%d.ffn_norm.weight", l),
                     nm.ckpt("%s.post_attention_layernorm.weight", lp), RAD_F32, { E }, cfg.access,
                     l);
        w_qn = wcopy(b, nm.f("te.blk.%d.q_norm.weight", l),
                     nm.ckpt("%s.self_attn.q_norm.weight", lp), RAD_BF16, { g.head_dim },
                     cfg.access, l);
        w_kn = wcopy(b, nm.f("te.blk.%d.k_norm.weight", l),
                     nm.ckpt("%s.self_attn.k_norm.weight", lp), RAD_BF16, { g.head_dim },
                     cfg.access, l);
        if (!w_n1 || !w_n2 || !w_qn || !w_kn) return RAD_E_INVAL;

        op_n1 = rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                        RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                             RAD_WEIGHTS(w_n1)),
                   { buf.b_tx }, { buf.a_th.x });
        RAD_ARCH_TRY(q_h.declare(b, g, buf.a_th, E));
        qkv.access = cfg.access;
        RAD_ARCH_TRY(qkv.declare(b, nm, g, nm.ckpt("te.blk.%d.attn_qkv", l), q_dim + 2 * kv_dim, E,
                                 sh_row, grp_layer(l),
                                 { nm.ckpt("%s.self_attn.q_proj.weight", lp),
                                   nm.ckpt("%s.self_attn.k_proj.weight", lp),
                                   nm.ckpt("%s.self_attn.v_proj.weight", lp) },
                                 buf.a_th, buf.b_tkv, lt, { q_dim, kv_dim, kv_dim }));
        const bool has_mrope = cfg.mrope_sections && cfg.mrope_sections[0];
        if (cfg.dual_rope) {
            op_qkr = rw(b, RAD_OP(b, "qk_norm_rope",
                                  RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", g.head_dim),
                                             RAD_INT("n_head", g.n_head),
                                             RAD_INT("n_head_kv", g.n_head_kv),
                                             RAD_F64("theta", g.theta), RAD_F64("eps", g.eps),
                                             RAD_STR("mode", "neox"),
                                             RAD_INT("rotary_dim", g.head_dim)),
                                  RAD_WEIGHTS(w_qn, w_kn)),
                        { buf.b_tkv }, { buf.b_tkv });
            if (has_mrope) {
                op_qkr_m = rw(b, RAD_OP(b, "qk_norm_rope",
                                        RAD_PARAMS(RAD_RANGE("M", 1, T),
                                                   RAD_INT("head_dim", g.head_dim),
                                                   RAD_INT("n_head", g.n_head),
                                                   RAD_INT("n_head_kv", g.n_head_kv),
                                                   RAD_F64("theta", g.theta), RAD_F64("eps", g.eps),
                                                   RAD_STR("mode", "imrope"),
                                                   RAD_INT("rotary_dim", g.head_dim),
                                                   RAD_STR("sections",
                                                           nm.ckpt("%s", cfg.mrope_sections))),
                                        RAD_WEIGHTS(w_qn, w_kn)),
                              { buf.b_tkv }, { buf.b_tkv });
            }
        } else if (has_mrope) {
            op_qkr = rw(b, RAD_OP(b, "qk_norm_rope",
                                  RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", g.head_dim),
                                             RAD_INT("n_head", g.n_head),
                                             RAD_INT("n_head_kv", g.n_head_kv),
                                             RAD_F64("theta", g.theta), RAD_F64("eps", g.eps),
                                             RAD_STR("mode", "imrope"),
                                             RAD_INT("rotary_dim", g.head_dim),
                                             RAD_STR("sections", nm.ckpt("%s", cfg.mrope_sections))),
                                  RAD_WEIGHTS(w_qn, w_kn)),
                        { buf.b_tkv }, { buf.b_tkv });
        } else {
            op_qkr = rw(b, RAD_OP(b, "qk_norm_rope",
                                  RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", g.head_dim),
                                             RAD_INT("n_head", g.n_head),
                                             RAD_INT("n_head_kv", g.n_head_kv),
                                             RAD_F64("theta", g.theta), RAD_F64("eps", g.eps),
                                             RAD_INT("rotary_dim", g.head_dim)),
                                  RAD_WEIGHTS(w_qn, w_kn)),
                        { buf.b_tkv }, { buf.b_tkv });
        }
        if (cfg.use_cross_attn) {
            op_attn = rw(b, RAD_OP(b, "attn_cross",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", g.head_dim),
                                              RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1),
                                              RAD_STR("dtype", "bf16"),
                                              RAD_F64("scale",
                                                      1.0 / std::sqrt((double)g.head_dim))),
                                   RAD_NOWEIGHTS),
                         { buf.b_tkv }, { buf.a_tattn.x });
        } else {
            op_attn = rw(b, RAD_OP(b, "attn_dense",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", g.head_dim),
                                              RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1),
                                              RAD_STR("dtype", "bf16"),
                                              RAD_F64("scale",
                                                      1.0 / std::sqrt((double)g.head_dim)),
                                              RAD_INT("max_seqlen", T)),
                                   RAD_NOWEIGHTS),
                         { buf.b_tkv }, { buf.a_tattn.x });
        }
        RAD_ARCH_TRY(q_attn.declare(b, g, buf.a_tattn, q_dim));
        o.access = cfg.access;
        RAD_ARCH_TRY(o.declare(b, nm, g, nm.ckpt("te.blk.%d.attn_output", l), E, q_dim, sh_col,
                               grp_layer(l), { nm.ckpt("%s.self_attn.o_proj.weight", lp) },
                               buf.a_tattn, buf.b_th2, lt));
        if (cfg.shard_tp) op_ar1 = decl_all_reduce_tp(b, g, buf.b_th2, T);
        op_add1 = rw(b, RAD_OP(b, "add",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     { buf.b_tx, buf.b_th2 }, { buf.b_tx });
        op_n2 = rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                        RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                             RAD_WEIGHTS(w_n2)),
                   { buf.b_tx }, { buf.a_th.x });
        RAD_ARCH_TRY(q_h2.declare(b, g, buf.a_th, E));
        gate_up.access = cfg.access;
        RAD_ARCH_TRY(gate_up.declare(b, nm, g, nm.ckpt("te.blk.%d.ffn_gate_up", l), 2 * g.n_ff, E,
                                     sh_row, grp_layer(l),
                                     { nm.ckpt("%s.mlp.gate_proj.weight", lp),
                                       nm.ckpt("%s.mlp.up_proj.weight", lp) },
                                     buf.a_th, buf.b_tgu, lt, { g.n_ff, g.n_ff }));
        RAD_ARCH_TRY(gq.declare(b, g, buf.b_tgu, buf.a_tffn, g.n_ff, "silu", lt, true));
        down.access = cfg.access;
        RAD_ARCH_TRY(down.declare(b, nm, g, nm.ckpt("te.blk.%d.ffn_down", l), E, g.n_ff, sh_col,
                                  grp_layer(l), { nm.ckpt("%s.mlp.down_proj.weight", lp) },
                                  buf.a_tffn, buf.b_th2, lt));
        if (cfg.shard_tp) op_ar2 = decl_all_reduce_tp(b, g, buf.b_th2, T);
        op_add2 = rw(b, RAD_OP(b, "add",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     { buf.b_tx, buf.b_th2 }, { buf.b_tx });
        const bool ok_m = !cfg.dual_rope || !has_mrope || op_qkr_m;
        const bool ok_ar = !cfg.shard_tp || g.world <= 1 || (op_ar1 && op_ar2);
        return (op_n1 && op_qkr && ok_m && op_attn && op_add1 && op_n2 && op_add2 && ok_ar)
                   ? RAD_OK
                   : RAD_E_INVAL;
    }

    void step(RadCtx* c, const Geom& g, const QwenTeBufs& buf, int64_t T,
              const RadOperand& pos, const RadOperand& cu, const RadOperand* cuk = nullptr,
              bool use_mrope = false) const {
        const int64_t q_dim = g.q_dim(), kv_dim = g.kv_dim(), E = g.n_embd;
        RAD_ISSUE_N(c, op_n1, T, brows(buf.b_tx, T), RAD_W(w_n1), brows(buf.a_th.x, T));
        q_h.step(c, T);
        qkv.step(c, buf.a_th, buf.b_tkv, T);
        RAD_ISSUE_N(c, (use_mrope && op_qkr_m) ? op_qkr_m : op_qkr, T, brows(buf.b_tkv, T), pos,
                    RAD_W(w_qn), RAD_W(w_kn));
        if (cuk) {
            RAD_ISSUE_N(c, op_attn, T, bcol(buf.b_tkv, 0, q_dim, T),
                        bcol(buf.b_tkv, q_dim, kv_dim, T),
                        bcol(buf.b_tkv, q_dim + kv_dim, kv_dim, T), cu, *cuk,
                        brows(buf.a_tattn.x, T));
        } else {
            RAD_ISSUE_N(c, op_attn, T, bcol(buf.b_tkv, 0, q_dim, T),
                        bcol(buf.b_tkv, q_dim, kv_dim, T),
                        bcol(buf.b_tkv, q_dim + kv_dim, kv_dim, T), cu, brows(buf.a_tattn.x, T));
        }
        q_attn.step(c, T);
        o.step(c, buf.a_tattn, buf.b_th2, T);
        if (op_ar1) RAD_ISSUE_N(c, op_ar1, T * E, brows(buf.b_th2, T), RAD_NONE);
        RAD_ISSUE_N(c, op_add1, T, brows(buf.b_tx, T), brows(buf.b_th2, T), brows(buf.b_tx, T));
        RAD_ISSUE_N(c, op_n2, T, brows(buf.b_tx, T), RAD_W(w_n2), brows(buf.a_th.x, T));
        q_h2.step(c, T);
        gate_up.step(c, buf.a_th, buf.b_tgu, T);
        gq.step(c, buf.b_tgu, T);
        down.step(c, buf.a_tffn, buf.b_th2, T);
        if (op_ar2) RAD_ISSUE_N(c, op_ar2, T * E, brows(buf.b_th2, T), RAD_NONE);
        RAD_ISSUE_N(c, op_add2, T, brows(buf.b_tx, T), brows(buf.b_th2, T), brows(buf.b_tx, T));
    }
};

inline void qwen_te_mrope_sections(const RadModelMeta* meta, char out[48]) {
    const std::vector<double> sec = meta_list(meta, "text_config.rope_scaling.mrope_section");
    if (sec.size() == 3)
        std::snprintf(out, 48, "%d %d %d", (int)sec[0], (int)sec[1], (int)sec[2]);
    else
        std::snprintf(out, 48, "24 20 20");
}

} }  /* namespace rad::arch */

#endif  /* RAD_BLOCK_TEXT_ENC_H */
