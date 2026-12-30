/* rad_gemma4_common.h -- shared Gemma 4 geometry helpers and assistant head (Gemma4HeadT)
 * used by both arch/gemma4/gemma4.cpp (MoE / IQR trunk) and arch/gemma4_bf16/gemma4_bf16.cpp. */
#ifndef RAD_GEMMA4_COMMON_H
#define RAD_GEMMA4_COMMON_H

#include "rad_arch.h"
#include "rad_block_dflash1.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>

namespace gemma4 {

/* Gemma4TextScaledWordEmbedding multiplies looked-up rows by sqrt(hidden) rounded to bf16. */
inline double embed_scale(int64_t hidden) {
    return rad_bf16_to_f32(rad_f32_to_bf16((float)std::sqrt((double)hidden)));
}

constexpr int64_t kPrefetchBytes     = (int64_t)20 << 20;
constexpr int64_t kPrefetchDownBytes = (int64_t)9 << 20;

inline bool dflash_probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (rad::arch::dflash_kind(meta) != 1) return false;
    const long long bs = rad::arch::dflash_block(meta);
    if (bs <= 1) return false;
    out->draft_depth = (int)(bs - 1);
    out->draft_depth_fixed = 1;
    out->chain_pays = 1;
    return true;
}

inline bool dflash2_probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (rad::arch::dflash_kind(meta) != 2) return false;
    const long long bs = rad::arch::dflash_block(meta);
    if (bs <= 1) return false;
    out->draft_depth = (int)(bs - 1);
    out->draft_depth_fixed = 1;
    out->chain_pays = 1;
    out->tree_pays = 1;
    return true;
}

inline int dflash2_taps(const RadModelMeta* meta, const RadBuildCtx* ctx, int64_t n_layer, int* out,
                        int max) {
    if (!rad_ctx_draft_head(ctx) || rad::arch::dflash_kind(meta) != 2) return 0;
    const char* aux = rad_meta_gets(meta, "draft.aux_hidden_state_layer_ids", nullptr);
    int n = 0;
    if (aux) {
        int raw[16];
        const int m = rad::arch::parse_layer_ids(aux, n_layer + 1, raw, max < 16 ? max : 16);
        for (int i = 0; i < m; ++i) {
            if (raw[i] < 1) {
                fprintf(stderr, "radiance: gemma4: the DFlash2 drafter taps aux hidden state 0, the "
                                "embedding, which no trunk layer outputs\n");
                return RAD_E_UNSUPPORTED;
            }
            out[n++] = raw[i] - 1;
        }
    } else {
        const char* ids = rad_meta_gets(meta, "draft.dflash_config.target_layer_ids", nullptr);
        if (!ids) ids = rad_meta_gets(meta, "draft.target_layer_ids", nullptr);
        n = rad::arch::parse_layer_ids(ids, n_layer, out, max);
    }
    if (n <= 0) {
        fprintf(stderr, "radiance: gemma4: the DFlash2 drafter names no trunk layer this model has; "
                        "it is paired with a different target\n");
        return RAD_E_UNSUPPORTED;
    }
    return n;
}

}  /* namespace gemma4 */

namespace rad {
namespace arch {

/* layer_types is optional. When present it must name every layer "full_attention" or
 * "sliding_attention"; when absent, layer l is global when (l + 1) % interval == 0. */
inline int g4_parse_types(const char* lt, int64_t n, std::vector<int>& is_global) {
    RAD_ARCH_TRY(parse_layer_kinds("gemma4", lt, {"full_attention"}, "sliding_attention",
                                   &is_global));
    if ((int64_t)is_global.size() != n) {
        fprintf(stderr, "radiance: gemma4: layer_types names %zu layers and the model has %lld\n",
                is_global.size(), (long long)n);
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

inline int g4_schedule(const RadModelMeta* m, int64_t n, int64_t interval,
                       std::vector<int>& is_global) {
    const char* lt = meta_text_gets(m, "layer_types", nullptr);
    if (lt && *lt) {
        RAD_ARCH_TRY(g4_parse_types(lt, n, is_global));
    } else {
        if (interval <= 0) {
            fprintf(stderr, "radiance: gemma4: no layer_types and invalid full_attention_interval %lld\n",
                    (long long)interval);
            return RAD_E_INVAL;
        }
        is_global.resize((size_t)n);
        for (int64_t l = 0; l < n; ++l) is_global[(size_t)l] = is_full_attention(l, interval);
    }
    return RAD_OK;
}

/* The two attention classes share the residual stream and the FFN but differ in head geometry,
 * the value path and the RoPE. */
struct ClassGeom {
    int64_t n_head = 0, n_head_kv = 0, head_dim = 0, n_rot = 0;
    int64_t window = 0;
    double  theta  = 1.0;
    float   scale  = 1.0f;
    bool    head_ladder = false;   /* true: proportional over head_dim (global) */
    bool    has_v       = true;    /* false: k == v (global) */
    bool    kv_rep      = false;
    int64_t kv_off = 0, n_head_kv_all = 0;
    int64_t q_dim()  const { return n_head * head_dim; }
    int64_t kv_dim() const { return n_head_kv * head_dim; }
    int64_t gqa()    const { return n_head / n_head_kv; }
};

/* Does the container carry an assistant head at all? The 12B's is the same head under another
 * name (Gemma4UnifiedAssistantForCausalLM). */
inline bool g4_has_assistant(const RadModelMeta* m) {
    const char* a = rad_meta_gets(m, "draft.architectures", "");
    return a && (std::strstr(a, "Gemma4Assistant") || std::strstr(a, "Gemma4UnifiedAssistant"));
}

/* Google's serial assistant head over the trunk's own KV cache. Parametrised on the plugin's
 * linear type (G4Linear) and optional quantised token-table wrapper (EXL3). */
template <typename LinearT, typename TokT = rad_weight, typename EscT = int>
struct Gemma4HeadT {
    static constexpr bool kQuantTok = !std::is_same_v<TokT, rad_weight>;

    struct HLayer {
        bool        global = false;
        int         trunk_layer = 0;
        rad_kvgroup kv = 0;
        ClassGeom   cls{};
        rad_buf     q = 0, attn = 0;
        rad_weight  w_norm = 0, w_qn = 0, w_post = 0, w_fnorm = 0, w_fpost = 0, w_scalar = 0;
        LinearT     ln_q{}, ln_o{}, ln_gu{}, ln_down{};
        rad_op      op_norm = 0, op_qn = 0, op_rq = 0, op_qnr = 0, op_attn = 0, op_ar = 0,
                    op_post = 0, op_add = 0, op_fnorm = 0, op_j_am = 0, op_act = 0, op_far = 0,
                    op_fpost = 0, op_fadd = 0, op_scale = 0, op_j_ma = 0;
    };

    Geom    g{};
    int64_t n = 0;
    int64_t n_trunk = 0;
    int64_t n_ff = 0;
    int64_t rows = 0;
    double  softcap = 0.0;
    std::vector<HLayer> layers;

    rad_buf src = 0;
    rad_buf logits = 0;
    rad_buf b_c = 0, b_e = 0, b_x = 0, b_h = 0, b_gu = 0, b_ffn = 0, b_hd = 0, b_hn = 0;
    rad_weight w_tok = 0, w_norm = 0, w_lm = 0;
    TokT    tok{};
    EscT    esc{};
    LinearT ln_pre{}, ln_post{};
    rad_op op_hsrc = 0, op_hcopy = 0, op_embed = 0, op_embed_ar = 0, op_ecopy = 0, op_norm = 0,
           op_logits = 0, op_cap = 0;

    int declare(RadBuilder* b, Names& nm, const RadModelMeta* meta, const Geom& trunk,
                const ClassGeom& cs, const ClassGeom& cg, rad_kvgroup kv_s, rad_kvgroup kv_g,
                int last_sliding, int last_full, int64_t n_main, const TokT& tok_embd,
                rad_buf trunk_h, rad_buf trunk_logits) {
        g = trunk;
        rows = trunk.max_seqs > 0 ? trunk.max_seqs : 1;
        g.max_tok = rows;
        src = trunk_h;
        logits = trunk_logits;
        if constexpr (kQuantTok) {
            tok = tok_embd;
            w_tok = tok_embd.w;
        } else {
            w_tok = tok_embd;
        }

        n       = meta_text_geti(meta, "hidden_size", 0, "draft.");
        n_trunk = rad_meta_geti(meta, "draft.backbone_hidden_size", 0);
        const long long n_l      = meta_text_geti(meta, "num_hidden_layers", 0, "draft.");
        const long long n_h      = meta_text_geti(meta, "num_attention_heads", 0, "draft.");
        const long long n_kv     = meta_text_geti(meta, "num_key_value_heads", 0, "draft.");
        const long long n_kv_g   = meta_text_geti(meta, "num_global_key_value_heads", n_kv, "draft.");
        const long long head_s   = meta_text_geti(meta, "head_dim", 0, "draft.");
        const long long head_g   = meta_text_geti(meta, "global_head_dim", head_s, "draft.");
        const long long ff       = meta_text_geti(meta, "intermediate_size", 0, "draft.");
        const long long win      = meta_text_geti(meta, "sliding_window", 0, "draft.");
        const long long vocab    = meta_text_geti(meta, "vocab_size", 0, "draft.");
        const long long ordered  = rad_meta_geti(meta, "draft.use_ordered_embeddings", 0);
        const double    eps      = meta_text_getf(meta, "rms_norm_eps", 0.0, "draft.");
        const double    theta_s  = meta_text_getf(meta, "rope_parameters.sliding_attention.rope_theta", 0.0, "draft.");
        const double    theta_g  = meta_text_getf(meta, "rope_parameters.full_attention.rope_theta", 0.0, "draft.");
        double          prf      = meta_text_getf(meta, "rope_parameters.full_attention.partial_rotary_factor", -1.0, "draft.");
        softcap = meta_text_getf(meta, "final_logit_softcapping", 0.0, "draft.");
        if (!(prf > 0.0)) prf = 1.0;

        if (n <= 0 || n_l <= 0 || n_h <= 0 || ff <= 0 || !(eps > 0.0)) {
            fprintf(stderr, "radiance: gemma4 assistant: the `draft.` config is incomplete (hidden %lld, "
                            "layers %lld, heads %lld, ffn %lld, eps %g)\n",
                    (long long)n, n_l, n_h, ff, eps);
            return RAD_E_INVAL;
        }
        if (n_trunk != trunk.n_embd || vocab != trunk.n_vocab_all || head_s != cs.head_dim ||
            head_g != cg.head_dim || n_kv != cs.n_head_kv_all || n_kv_g != cg.n_head_kv_all ||
            win != cs.window) {
            fprintf(stderr, "radiance: gemma4 assistant: this head was not made for this trunk -- it "
                            "states width %lld, vocabulary %lld, heads %lld/%lld x %lld/%lld kv over a "
                            "window of %lld; the trunk's cache is %lld/%lld kv heads of %lld/%lld over "
                            "%lld, at width %lld and vocabulary %lld\n",
                    (long long)n_trunk, vocab, n_kv, n_kv_g, head_s, head_g, win,
                    (long long)cs.n_head_kv_all, (long long)cg.n_head_kv_all,
                    (long long)cs.head_dim, (long long)cg.head_dim, (long long)cs.window,
                    (long long)trunk.n_embd, (long long)trunk.n_vocab_all);
            return RAD_E_INVAL;
        }
        const int64_t rot_g = (int64_t)(head_g * prf + 0.5);
        if (theta_s != cs.theta || theta_g != cg.theta || rot_g != cg.n_rot) {
            fprintf(stderr, "radiance: gemma4 assistant: its rotary (theta %g / %g, %lld of %lld global "
                            "dims) is not the trunk's (%g / %g, %lld): its queries would meet the "
                            "trunk's keys at the wrong angle\n",
                    theta_s, theta_g, (long long)rot_g, head_g, cs.theta, cg.theta,
                    (long long)cg.n_rot);
            return RAD_E_INVAL;
        }
        if (ordered) {
            fprintf(stderr, "radiance: gemma4 assistant: use_ordered_embeddings (centroid-masked logits) "
                            "is not implemented\n");
            return RAD_E_UNSUPPORTED;
        }
        int64_t nh = 0;
        if (divide_or_fail(n_h, trunk.world, "draft num_attention_heads", &nh) < 0) return RAD_E_INVAL;
        if (divide_or_fail(ff, trunk.world, "draft intermediate_size", &n_ff) < 0) return RAD_E_INVAL;
        if (nh % cs.n_head_kv || nh % cg.n_head_kv) {
            fprintf(stderr, "radiance: gemma4 assistant: %lld query heads a rank do not group over %lld "
                            "sliding / %lld global kv heads\n",
                    (long long)nh, (long long)cs.n_head_kv, (long long)cg.n_head_kv);
            return RAD_E_INVAL;
        }

        std::vector<int> is_global;
        {
            const char* lt = rad_meta_gets(meta, "draft.text_config.layer_types",
                                           rad_meta_gets(meta, "draft.layer_types", nullptr));
            if (!lt || !*lt || g4_parse_types(lt, n_l, is_global) < 0) {
                fprintf(stderr, "radiance: gemma4 assistant: the `draft.` config's layer_types does not "
                                "name its %lld layers\n", n_l);
                return RAD_E_INVAL;
            }
        }

        const int64_t base = n_main;
        g.eps = (float)eps;

        ClassGeom hs = cs; hs.n_head = nh;
        ClassGeom hgc = cg; hgc.n_head = nh;
        b_c   = decl_b(b, nm.f("mtp_c"),   g.act_dtype, {rows, 2 * n_trunk});
        b_e   = decl_b(b, nm.f("mtp_e"),   g.act_dtype, {rows, n_trunk});
        b_x   = decl_b(b, nm.f("mtp_x"),   g.act_dtype, {rows, n});
        b_h   = decl_b(b, nm.f("mtp_h"),   g.act_dtype, {rows, n});
        b_gu  = decl_b(b, nm.f("mtp_gu"),  g.act_dtype, {rows, 2 * n_ff});
        b_ffn = decl_b(b, nm.f("mtp_ffn"), g.act_dtype, {rows, n_ff});
        b_hd  = decl_b(b, nm.f("mtp_hd"),  g.act_dtype, {rows, n});
        b_hn  = decl_b(b, nm.f("mtp_hn"),  g.act_dtype, {rows, n_trunk});
        const rad_buf q_s = decl_b(b, nm.f("mtp_qs"), g.act_dtype, {rows, hs.q_dim()});
        const rad_buf a_s = decl_b(b, nm.f("mtp_as"), g.act_dtype, {rows, hs.q_dim()});
        const rad_buf q_g = decl_b(b, nm.f("mtp_qg"), g.act_dtype, {rows, hgc.q_dim()});
        const rad_buf a_g = decl_b(b, nm.f("mtp_ag"), g.act_dtype, {rows, hgc.q_dim()});

        op_hsrc = rw(b, RAD_OP(b, "gather_rows",
                       RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n_trunk), RAD_STR("dtype", g.dtype)),
                       RAD_NOWEIGHTS),
                     {src}, {b_c});
        op_hcopy = cast_op(b, rows, n_trunk, g.dtype, g.dtype, b_hn, b_c);
        bool tok_q = false;
        if constexpr (kQuantTok) {
            if (tok.quantised()) {
                tok_q = true;
                op_embed = tok.gather(b, g, rows, b_e);
                RAD_ARCH_TRY(esc.declare(b, nm, "mtp_escale", g, rows, b_e, g.n_embd,
                                         gemma4::embed_scale(g.n_embd)));
            }
        }
        if (!tok_q) {
            op_embed = rw(b, RAD_OP(b, "embed_lookup",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n_embd", n_trunk),
                                       RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                       RAD_INT("vocab_offset", g.vocab_off),
                                       RAD_F64("mult", gemma4::embed_scale(n_trunk))),
                            RAD_WEIGHTS(w_tok)),
                          {}, {b_e});
            if (g.world > 1)
                op_embed_ar = decl_all_reduce_exact(b, g, b_e, n_trunk, rows, g.dtype);
        }
        op_ecopy = cast_op(b, rows, n_trunk, g.dtype, g.dtype, b_e, b_c);
        if (!op_hsrc || !op_hcopy || !op_embed || !op_ecopy) return RAD_E_INVAL;

        RAD_ARCH_TRY(ln_pre.declare(b, nm, g, nm.f("mtp.pre_proj"), { nm.ckpt("draft.pre_projection.weight") },
                                    n, 2 * n_trunk, RAD_SHARD_NONE, grp_layer((int)(base + n_l)),
                                    b_c, b_x));

        auto norm = [&](rad_weight w, rad_buf x, rad_buf y) {
            return rw(b, RAD_OP(b, "rmsnorm",
                         RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_F64("eps", eps),
                                    RAD_F64("wadd", 0.0), RAD_STR("dtype", g.dtype)),
                         RAD_WEIGHTS(w)),
                      {x}, {y});
        };
        auto add = [&]() {
            return rw(b, RAD_OP(b, "add",
                         RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                      {b_x, b_h}, {b_x});
        };
        auto all_reduce = [&]() {
            return decl_all_reduce(b, g, b_h, n, rows, g.dtype);
        };

        layers.resize((size_t)n_l);
        for (int64_t l = 0; l < n_l; ++l) {
            HLayer& L = layers[(size_t)l];
            const int gl = (int)(base + l);
            L.global = is_global[(size_t)l] == 1;
            L.cls = L.global ? hgc : hs;
            L.trunk_layer = L.global ? last_full : last_sliding;
            L.kv = L.global ? kv_g : kv_s;
            L.q = L.global ? q_g : q_s;
            L.attn = L.global ? a_g : a_s;
            if (L.trunk_layer < 0) {
                fprintf(stderr, "radiance: gemma4 assistant: layer %lld reads a %s trunk layer and the "
                                "trunk has none\n", (long long)l, L.global ? "full" : "sliding");
                return RAD_E_INVAL;
            }
            const char* pre = "draft.model.layers";
            RAD_ARCH_TRY(map_copy(b, nm.f("mtp.blk.%lld.attn_norm.weight", (long long)l),
                                  nm.ckpt("%s.%lld.input_layernorm.weight", pre, (long long)l)));
            RAD_ARCH_TRY(map_copy(b, nm.f("mtp.blk.%lld.attn_q_norm.weight", (long long)l),
                                  nm.ckpt("%s.%lld.self_attn.q_norm.weight", pre, (long long)l)));
            RAD_ARCH_TRY(map_copy(b, nm.f("mtp.blk.%lld.attn_post_norm.weight", (long long)l),
                                  nm.ckpt("%s.%lld.post_attention_layernorm.weight", pre, (long long)l)));
            RAD_ARCH_TRY(map_copy(b, nm.f("mtp.blk.%lld.ffn_norm.weight", (long long)l),
                                  nm.ckpt("%s.%lld.pre_feedforward_layernorm.weight", pre, (long long)l)));
            RAD_ARCH_TRY(map_copy(b, nm.f("mtp.blk.%lld.ffn_post_norm.weight", (long long)l),
                                  nm.ckpt("%s.%lld.post_feedforward_layernorm.weight", pre, (long long)l)));
            RAD_ARCH_TRY(map_copy(b, nm.f("mtp.blk.%lld.layer_scalar", (long long)l),
                                  nm.ckpt("%s.%lld.layer_scalar", pre, (long long)l)));
            L.w_norm   = decl_w(b, nm.f("mtp.blk.%lld.attn_norm.weight", (long long)l), RAD_BF16, {n},
                                RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(gl));
            L.w_qn     = decl_w(b, nm.f("mtp.blk.%lld.attn_q_norm.weight", (long long)l), RAD_BF16,
                                {L.cls.head_dim}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(gl));
            L.w_post   = decl_w(b, nm.f("mtp.blk.%lld.attn_post_norm.weight", (long long)l), RAD_BF16, {n},
                                RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(gl));
            L.w_fnorm  = decl_w(b, nm.f("mtp.blk.%lld.ffn_norm.weight", (long long)l), RAD_BF16, {n},
                                RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(gl));
            L.w_fpost  = decl_w(b, nm.f("mtp.blk.%lld.ffn_post_norm.weight", (long long)l), RAD_BF16, {n},
                                RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(gl));
            L.w_scalar = decl_w(b, nm.f("mtp.blk.%lld.layer_scalar", (long long)l), RAD_BF16, {1},
                                RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(gl));

            RAD_ARCH_TRY(L.ln_q.declare(b, nm, g, nm.f("mtp.blk.%lld.attn_q", (long long)l),
                                        { nm.ckpt("%s.%lld.self_attn.q_proj.weight", pre, (long long)l) },
                                        L.cls.q_dim(), n, RAD_SHARD_ROW, grp_layer(gl), b_h, L.q));
            RAD_ARCH_TRY(L.ln_o.declare(b, nm, g, nm.f("mtp.blk.%lld.attn_o", (long long)l),
                                        { nm.ckpt("%s.%lld.self_attn.o_proj.weight", pre, (long long)l) },
                                        n, L.cls.q_dim(), RAD_SHARD_COL, grp_layer(gl), L.attn, b_h));
            RAD_ARCH_TRY(L.ln_gu.declare(b, nm, g, nm.f("mtp.blk.%lld.ffn_gate_up", (long long)l),
                                         { nm.ckpt("%s.%lld.mlp.gate_proj.weight", pre, (long long)l),
                                           nm.ckpt("%s.%lld.mlp.up_proj.weight",   pre, (long long)l) },
                                         2 * n_ff, n, RAD_SHARD_ROW, grp_layer(gl), b_h, b_gu,
                                         { n_ff, n_ff }));
            RAD_ARCH_TRY(L.ln_down.declare(b, nm, g, nm.f("mtp.blk.%lld.ffn_down", (long long)l),
                                           { nm.ckpt("%s.%lld.mlp.down_proj.weight", pre, (long long)l) },
                                           n, n_ff, RAD_SHARD_COL, grp_layer(gl), b_ffn, b_h));

            L.op_norm = norm(L.w_norm, b_x, b_h);
            L.op_qn = rw(b, RAD_OP(b, "rmsnorm",
                           RAD_PARAMS(RAD_RANGE("M", 1, rows * L.cls.n_head), RAD_INT("n", L.cls.head_dim),
                                      RAD_F64("eps", eps), RAD_F64("wadd", 0.0), RAD_STR("dtype", g.dtype)),
                           RAD_WEIGHTS(L.w_qn)),
                         {L.q}, {L.q});
            L.op_rq = rw(b, RAD_OP(b, "rope",
                           RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", L.cls.head_dim),
                                      RAD_INT("n_head", L.cls.n_head), RAD_INT("n_head_kv", 0),
                                      RAD_F64("theta", L.cls.theta), RAD_F64("scale", L.cls.scale),
                                      RAD_STR("mode", "neox"), RAD_INT("rotary_dim", L.cls.n_rot),
                                      RAD_STR("ladder", L.cls.head_ladder ? "head" : "rotary")),
                           RAD_NOWEIGHTS),
                         {L.q}, {L.q});
            const bool qnr_hd_ok = L.cls.head_dim == 128 || L.cls.head_dim == 256 || L.cls.head_dim == 512;
            if (!g.rope_mc && g.yarn.factor == 0.0f && std::strcmp(g.dtype, "bf16") == 0 && qnr_hd_ok &&
                rad_op_declared(b, "q_norm_rope")) {
                L.op_qnr = rw(b, RAD_OP_OPT(b, "q_norm_rope",
                                RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", L.cls.head_dim),
                                           RAD_INT("n_head", L.cls.n_head), RAD_F64("theta", L.cls.theta),
                                           RAD_F64("eps", eps), RAD_F64("scale", L.cls.scale),
                                           RAD_STR("mode", "neox"), RAD_INT("rotary_dim", L.cls.n_rot),
                                           RAD_STR("ladder", L.cls.head_ladder ? "head" : "rotary"),
                                           RAD_F64("wadd", 0.0), RAD_STR("dtype", g.dtype)),
                                RAD_WEIGHTS(L.w_qn)),
                              {L.q}, {L.q});
            }
            L.op_attn = rw(b, RAD_OP(b, "attn_paged",
                             RAD_PARAMS(RAD_RANGE("q_len", 1, 1), RAD_INT("head_dim", L.cls.head_dim),
                                        RAD_INT("gqa", L.cls.gqa()), RAD_INT("causal", 1),
                                        RAD_INT("window", L.cls.window), RAD_INT("n_head", L.cls.n_head),
                                        RAD_INT("block_size", RAD_KV_BLOCK), RAD_INT("max_seqs", rows),
                                        RAD_INT("max_ctx", g.max_ctx), RAD_F64("scale", 1.0),
                                        RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                             RAD_NOWEIGHTS),
                           {L.q}, {L.attn});
            if (g.world > 1) L.op_ar = all_reduce();
            L.op_post  = norm(L.w_post, b_h, b_h);
            L.op_add   = add();
            L.op_fnorm = norm(L.w_fnorm, b_x, b_h);
            L.op_act = rw(b, RAD_OP(b, "gelu_mul",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n_ff), RAD_STR("dtype", g.dtype)),
                            RAD_NOWEIGHTS),
                          {b_gu}, {b_ffn});
            if (g.world > 1) L.op_far = all_reduce();
            L.op_fpost = norm(L.w_fpost, b_h, b_h);
            L.op_fadd  = add();
            L.op_scale = rw(b, RAD_OP(b, "scale",
                              RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_STR("dtype", g.dtype)),
                              RAD_WEIGHTS(L.w_scalar)),
                            {b_x}, {b_x});
            if (!L.op_norm || !L.op_qn || !L.op_rq || !L.op_attn || !L.op_post || !L.op_add ||
                !L.op_fnorm || !L.op_act || !L.op_fpost || !L.op_fadd || !L.op_scale ||
                (g.world > 1 && (!L.op_ar || !L.op_far)))
                return RAD_E_INVAL;
        }

        RAD_ARCH_TRY(map_copy(b, nm.f("mtp.output_norm.weight"), nm.ckpt("draft.model.norm.weight")));
        RAD_ARCH_TRY(map_copy(b, nm.f("mtp.output.weight"), nm.ckpt("draft.model.embed_tokens.weight")));
        w_norm = decl_w(b, nm.f("mtp.output_norm.weight"), RAD_BF16, {n}, RAD_ACCESS_PER_TOKEN,
                        RAD_SHARD_NONE, grp_layer((int)(base + n_l)));
        w_lm = decl_w(b, nm.f("mtp.output.weight"), weight_codes_dtype(b, nm.f("mtp.output.weight"), RAD_BF16),
                      {g.n_vocab, n}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_layer((int)(base + n_l)));
        op_norm = norm(w_norm, b_x, b_hd);
        if (g.world == 2 && g.wire_exact && std::strcmp(g.dtype, "bf16") == 0 &&
            (n % 8) == 0 && n <= 30720 && rad_op_declared(b, "ar_sandwich_rmsnorm")) {
            auto decl_j = [&](rad_weight w_next, rad_weight w_post, rad_weight w_sc, rad_buf y_out) {
                const RadParam pj[] = { RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                        RAD_F64("eps", eps), RAD_INT("world_size", g.world),
                                        RAD_STR("dtype", g.dtype), RAD_F64("wadd", 0.0) };
                const rad_weight ws[3] = { w_next, w_post, w_sc };
                const int nw = w_sc ? 3 : 2;
                rad_op op = rad_decl_op(b, "ar_sandwich_rmsnorm", pj, (int)(sizeof pj / sizeof pj[0]), ws, nw);
                if (op) {
                    const rad_buf rd[2] = { b_h, b_x };
                    const rad_buf wr[3] = { b_h, b_x, y_out };
                    rad_op_reads (b, op, rd, 2);
                    rad_op_writes(b, op, wr, y_out == b_h ? 2 : 3);
                }
                return op;
            };
            for (int64_t l = 0; l < n_l; ++l) {
                HLayer& L = layers[(size_t)l];
                L.op_j_am = decl_j(L.w_fnorm, L.w_post, 0, b_h);
                const rad_weight w_nx = (l + 1 < n_l) ? layers[(size_t)(l + 1)].w_norm : w_norm;
                const rad_buf    y_nx = (l + 1 < n_l) ? b_h : b_hd;
                L.op_j_ma = decl_j(w_nx, L.w_fpost, L.w_scalar, y_nx);
            }
        }
        op_logits = rw(b, RAD_OP(b, "logits_gemm",
                         RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n_vocab", g.n_vocab),
                                    RAD_INT("n_embd", n), RAD_STR("dtype", g.dtype)),
                         RAD_WEIGHTS(w_lm)),
                       {b_hd}, {logits});
        if (softcap > 0.0)
            op_cap = rw(b, RAD_OP(b, "logit_softcap",
                          RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_vocab),
                                     RAD_F64("cap", softcap), RAD_STR("dtype", "f32")),
                          RAD_NOWEIGHTS),
                        {logits}, {logits});
        if (!op_norm || !op_logits || (softcap > 0.0 && !op_cap)) return RAD_E_INVAL;
        RAD_ARCH_TRY(ln_post.declare(b, nm, g, nm.f("mtp.post_proj"), { nm.ckpt("draft.post_projection.weight") },
                                     n_trunk, n, RAD_SHARD_NONE, grp_layer((int)(base + n_l)),
                                     b_hd, b_hn));

        rad_note(b, "the assistant head is declared: %lld layer(s) of width %lld at absolute %lld..%lld, "
                    "reading the trunk's cache at layer %d (sliding) and %d (full); no cache of its own, "
                    "every round at the committed position",
                 (long long)n_l, (long long)n, (long long)base, (long long)(base + n_l - 1),
                 last_sliding, last_full);
        return RAD_OK;
    }

    void step(RadCtx* c, const RadBatch* batch) const {
        const int64_t T = batch->n_tok;
        if (T <= 0) return;
        if (batch->draft_pass < 0) {
            if (batch->n_draft_out != T || batch->n_out != T) {
                rad_step_fail(c, "the gemma4 assistant head was handed a history pass that is not one row "
                                 "a drafting sequence; it keeps no cache of its own and drafts from that "
                                 "shape only (rad_drafter_shared_kv)");
                return;
            }
            RAD_ISSUE_N(c, op_hsrc, T, RAD_B(src), praw(batch->out_ids, RAD_I32, T),
                        bcol(b_c, n_trunk, n_trunk, T));
        } else {
            RAD_ISSUE_N(c, op_hcopy, T, brows(b_hn, T), bcol(b_c, n_trunk, n_trunk, T));
        }
        bool tok_q = false;
        if constexpr (kQuantTok) {
            if (tok.quantised()) {
                tok_q = true;
                tok.issue(c, op_embed, batch->token_ids, T, b_e);
                esc.step(c, b_e, T);
            }
        }
        if (!tok_q)
            RAD_ISSUE(c, op_embed, praw(batch->token_ids, RAD_I32, T), RAD_W(w_tok), brows(b_e, T));
        if (op_embed_ar) RAD_ISSUE_N(c, op_embed_ar, T * n_trunk, brows(b_e, T), RAD_NONE);
        RAD_ISSUE_N(c, op_ecopy, T, brows(b_e, T), bcol(b_c, 0, n_trunk, T));
        ln_pre.step(c, b_c, b_x, T);

        bool entry_normed = false;
        for (size_t li = 0; li < layers.size(); ++li) {
            const HLayer& L = layers[li];
            const bool last = (li + 1 == layers.size());
            const RadKVGroupBatch* kvb = kv_batch(batch, L.kv);
            if (!entry_normed) RAD_ISSUE(c, L.op_norm, brows(b_x, T), RAD_W(L.w_norm), brows(b_h, T));
            L.ln_q.step(c, b_h, L.q, T);
            if (L.op_qnr) {
                RAD_ISSUE(c, L.op_qnr, brows(L.q, T), rope_posmc(g, batch, T), RAD_W(L.w_qn));
            } else {
                RAD_ISSUE_N(c, L.op_qn, T * L.cls.n_head, brows(L.q, T), RAD_W(L.w_qn), brows(L.q, T));
                RAD_ISSUE(c, L.op_rq, brows(L.q, T), rope_posmc(g, batch, T));
            }
            RAD_ISSUE_N(c, L.op_attn, batch->max_q_len,
                        brows(L.q, T), kv_cache(L.kv, L.trunk_layer),
                        praw2(kvb ? kvb->block_table : nullptr, RAD_I32, batch->n_seq,
                              kvb ? kvb->block_table_pitch : 0),
                        praw(kvb ? kvb->seqused : nullptr, RAD_I32, batch->n_seq),
                        RAD_NONE, RAD_NONE,
                        praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                        brows(L.attn, T));
            L.ln_o.step(c, L.attn, b_h, T);
            if (L.op_j_am) {
                RAD_ISSUE_N(c, L.op_j_am, T, brows(b_h, T), brows(b_x, T), RAD_W(L.w_fnorm),
                            brows(b_h, T), RAD_W(L.w_post), RAD_NONE);
            } else {
                if (L.op_ar) RAD_ISSUE_N(c, L.op_ar, T * n, brows(b_h, T), RAD_NONE);
                RAD_ISSUE_N(c, L.op_post, T, brows(b_h, T), RAD_W(L.w_post), brows(b_h, T));
                RAD_ISSUE(c, L.op_add, brows(b_x, T), brows(b_h, T), brows(b_x, T));
                RAD_ISSUE(c, L.op_fnorm, brows(b_x, T), RAD_W(L.w_fnorm), brows(b_h, T));
            }
            L.ln_gu.step(c, b_h, b_gu, T);
            RAD_ISSUE(c, L.op_act, brows(b_gu, T), brows(b_ffn, T));
            L.ln_down.step(c, b_ffn, b_h, T);
            if (L.op_j_ma) {
                const rad_weight w_nx = !last ? layers[li + 1].w_norm : w_norm;
                const rad_buf    y_nx = !last ? b_h : b_hd;
                RAD_ISSUE_N(c, L.op_j_ma, T, brows(b_h, T), brows(b_x, T), RAD_W(w_nx),
                            brows(y_nx, T), RAD_W(L.w_fpost), RAD_W(L.w_scalar));
                entry_normed = true;
            } else {
                if (L.op_far) RAD_ISSUE_N(c, L.op_far, T * n, brows(b_h, T), RAD_NONE);
                RAD_ISSUE_N(c, L.op_fpost, T, brows(b_h, T), RAD_W(L.w_fpost), brows(b_h, T));
                RAD_ISSUE(c, L.op_fadd, brows(b_x, T), brows(b_h, T), brows(b_x, T));
                RAD_ISSUE(c, L.op_scale, brows(b_x, T), RAD_W(L.w_scalar), brows(b_x, T));
                entry_normed = false;
            }
        }

        if (!entry_normed) RAD_ISSUE(c, op_norm, brows(b_x, T), RAD_W(w_norm), brows(b_hd, T));
        RAD_ISSUE_N(c, op_logits, T, brows(b_hd, T), RAD_W(w_lm), brows(logits, T));
        if (op_cap) RAD_ISSUE_N(c, op_cap, T, brows(logits, T), brows(logits, T));
        ln_post.step(c, b_hd, b_hn, T);
    }
};

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_GEMMA4_COMMON_H */
