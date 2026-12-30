/* rad_block_dflash1.h -- unified DFlash (v1) and DSpark block-diffusion drafter.
 *
 * Covers the three DFlash-v1 / DSpark drafter variants under one block:
 *   - DFlash (v1) for Gemma 4 (arch/gemma4, arch/gemma4_bf16): E4M3 or w8a8 linears, mixed
 *     sliding/full attention, optional KV head replication or attn_paged_qrow, 8-bit or tied bf16
 *     head with sharded argmax.
 *   - DSpark (quantised, arch/llama_fp8): DenseQ (fp8 / MXFP4 / rotated int8 w8h) linears, fused
 *     norm+quant residual stream, 2-bit DraftHeadQ2 + dflash_select Markov walk.
 *   - Muse Glimmer / DSpark BF16 (arch/museglimmer, arch/spark25_bf16): f32 residual stream with
 *     bf16 or DenseQ linears, optional per-tap fc_norm, optional headwise sigmoid attention gate,
 *     exact-erf gelu or silu FFN, full-vocabulary f32 logits_gemm with greedy Markov walk or
 *     sharded argmax.
 *
 * All three share the same two-pass block-diffusion architecture:
 *   - Context pass: concat trunk residual taps -> fc -> hidden_norm -> per-layer K/V -> KV store.
 *   - Query pass:   embed [anchor, MASK...] -> N transformer layers attending over context + block
 *                   -> final norm -> head + proposal selection.
 */
#ifndef RAD_BLOCK_DFLASH1_H
#define RAD_BLOCK_DFLASH1_H

#include "rad_block_dflash_common.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace rad {
namespace arch {

struct Dflash1 {
    enum { MAX_LAYERS = 8, MAX_TAPS = 8 };
    static constexpr int64_t kTopR    = 2;
    static constexpr int64_t kAttnGqa = 4;

    enum HeadKind {
        HEAD_ARGMAX_Q8  = 0,  /* Gemma 4: 8-bit draft_head or tied bf16 gemm_nt + argmax */
        HEAD_Q2_MARKOV  = 1,  /* DSpark: 2-bit DraftHeadQ2 + dflash_select Markov walk */
        HEAD_F32_LOGITS = 2,  /* Muse / DSpark BF16: f32 logits_gemm + Markov scan or argmax */
    };

    struct Config {
        int64_t n_taps = 0;         /* how many trunk layers `fc` concatenates */
        int64_t block  = 0;         /* query rows per sequence */
        int64_t rank   = 0;         /* markov_rank: codebook width (0 = no Markov bias) */
        int64_t top_k  = 0;         /* candidates re-ranked by dflash_select (HEAD_Q2_MARKOV) */
        int64_t window = 0;         /* sliding attention width, 0 for none */
        int64_t rot    = 0;         /* rotary dimensions a head; 0 for all of head_dim */
        int     causal = 0;         /* sliding/single attention causality */
        int     full[MAX_LAYERS] = {};  /* 1: full (non-causal, unwindowed) layer (Gemma 4) */
        int     tap_norm = 0;       /* one RMS gain per tap before concat */
        /* The tap gains' checkpoint name: "fc_norm" (a stacked [n_taps, E] tensor, Muse /
         * DSpark) or "aux_hidden_norms" (one tensor a tap, Laguna DFlash). */
        const char* tap_norm_name = "fc_norm";
        int     qk_norm  = 1;       /* per-head q/k RMS norms */
        int     gate     = 0;       /* one gate per head on attention output */
        /* The gate's activation: "sigmoid" (the original path, rounded to bf16 before the
         * multiply) or "softplus" (scale_rows applies it in one launch). */
        const char* gate_act = "sigmoid";
        /* Laguna DFlash: the context K/V reads input_layernorm(c) per draft layer, and the
         * checkpoint fuses q, k and v into one qkv_proj. */
        int     ctx_layer_norm = 0;
        int     fused_qkv      = 0;
        /* Shard the drafter's linears over the ranks. The f32 DSpark path keeps them replicated
         * by default; Laguna's BF16 drafter shards like the trunk. */
        int     shard_layers   = 0;
        double  escale   = 1.0;     /* input embedding scale (1.0 = unscaled) */
        int64_t kv_rep   = 1;       /* KV head replication factor for gqa-4 attention */
        bool    qrow     = false;   /* use attn_paged_qrow */
        bool    anchor_window      = false;  /* attn_paged_anchor_window when window > 0 */
        bool    sample_from_anchor = false;  /* true: steps == block; false: block - 1 */
        bool    f32_stream         = false;  /* f32 residual stream + bf16/DenseQ linears */
        bool    fused_norm_only    = false;  /* DSpark: always rmsnorm_quant_* (incl. outnorm) */
        bool    encoder_prefix     = false;  /* Muse: encoder.fc / encoder.output_norm_enc */
        bool    act_i8             = false;  /* DSpark: rotated int8 (w8h) linears */
        int64_t act_g8             = RAD_SCALE_GROUP;
        bool    fc_mapped          = false;  /* probe_i8 already mapped fc.weight */
        HeadKind    head           = HEAD_ARGMAX_Q8;
        const char* act            = "silu"; /* "silu" or "gelu" */
        const char* name_prefix    = "dflash";

        int64_t steps() const { return sample_from_anchor ? block : block - 1; }
    };

    /* What the trunk hands the drafter (Gemma 4 declare_drafter). */
    struct Trunk {
        int64_t     n_taps = 0;
        double      escale = 1.0;
        rad_buf     src = 0;
        rad_weight  w_tok = 0;
        const char* tok_src = nullptr;
        int         base_layer = 0;
    };

    struct Wire {
        /* ---- context pass */
        rad_buf src = 0, srcn = 0, srcq = 0, srcs = 0;
        rad_buf c = 0, cn = 0, ctxn = 0, cq = 0, cs = 0;
        rad_buf ck = 0, ckn = 0, cv = 0;
        rad_buf ck4 = 0, cv4 = 0;

        /* ---- query pass */
        rad_buf x = 0, delta = 0;
        ActQ    h{};
        rad_buf q = 0, k = 0, v = 0, qn = 0, kn = 0;
        rad_buf k4 = 0, v4 = 0;
        rad_buf gate = 0, gaten = 0;
        ActQ    attn{};
        rad_buf attng = 0;
        rad_buf gate_up = 0;
        ActQ    ffn{};

        /* ---- head and selection */
        rad_buf sel_h = 0;
        rad_buf selq = 0, sels = 0;
        rad_buf dq = 0, ds = 0, dsum = 0;
        rad_buf dlog = 0, dlog_bf = 0, dlog_all = 0;
        rad_buf cand = 0, unary = 0, dpair = 0, dgath = 0;
        rad_buf best_score = 0, best_token = 0;
        rad_buf tokens = 0;
    };

    /* One linear projection: bf16, DenseQ (block fp8 / MXFP4 / w8h), or int8 w8a8. */
    struct Lin {
        rad_weight w = 0, s = 0;
        bool       bf16 = false;
        bool       i8   = false;
        DenseQ     f{};

        int declare(RadBuilder* b, Names& nm, const char* base, int64_t N, int64_t K, int access,
                    int shard, RadWeightGroup grp, std::initializer_list<const char*> src,
                    std::initializer_list<int64_t> row_parts = {}, bool mapped = false,
                    bool allow_bf16 = false, bool allow_w8a8 = false,
                    const char* explicit_wn = nullptr);

        rad_op gemm(RadBuilder* b, int64_t hi, int64_t N, int64_t K, const char* dtype,
                    std::initializer_list<rad_buf> reads,
                    std::initializer_list<rad_buf> writes) const {
            if (bf16)
                return rw(b, RAD_OP(b, "gemm_nt",
                              RAD_PARAMS(RAD_RANGE("M", 1, hi), RAD_INT("N", N), RAD_INT("K", K),
                                         RAD_STR("dtype", dtype)),
                              RAD_WEIGHTS(w)),
                          reads, writes);
            if (!i8) return f.gemm(b, hi, N, K, reads, writes);
            return rw(b, RAD_OP(b, "gemm_nt_q",
                          RAD_PARAMS(RAD_RANGE("M", 1, hi), RAD_INT("N", N), RAD_INT("K", K),
                                     RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", "w8a8")),
                          RAD_WEIGHTS(w, s)),
                      reads, writes);
        }

        void issue(RadCtx* c, rad_op op, int64_t T, rad_buf x_or_q, rad_buf sc, rad_buf y) const {
            if (bf16)
                RAD_ISSUE_N(c, op, T, brows(x_or_q, T), RAD_W(w), brows(y, T));
            else
                RAD_ISSUE_N(c, op, T, brows(x_or_q, T), brows(sc, T), RAD_W(w), RAD_W(s),
                            brows(y, T), RAD_NONE, i8 ? RAD_NONE : f.bref());
        }
    };

    Geom        g{};
    Config      cfg{};
    Wire        w{};
    int         first_layer = 0;
    int64_t     block_lo = 0;
    int64_t     qrows = 0, crows = 0, srows = 0, gated_rows = 0;
    rad_kvgroup kv = 0;
    bool        sharded = false;
    bool        quant   = false;  /* false only for bf16 Muse / DSpark BF16 */
    bool        i8      = false;  /* true for w8a8 (Gemma 4 int8 DFlash) */
    bool        q_head  = false;  /* Gemma 4: 8-bit draft_head */

    /* ---- model-scope weights */
    Lin         w_fc{};
    rad_weight  w_hnorm = 0, w_norm = 0;
    rad_weight  w_fcnorm[MAX_LAYERS] = {};
    rad_weight  w_mk1 = 0, w_mk2 = 0;
    rad_weight  w_tok = 0, w_head = 0;
    Lin         w_dh{};
    DraftHeadQ2 dhead{};

    /* ---- per-layer weights */
    rad_weight  w_anorm[MAX_LAYERS] = {}, w_fnorm[MAX_LAYERS] = {};
    Lin         w_q[MAX_LAYERS]{}, w_k[MAX_LAYERS]{}, w_v[MAX_LAYERS]{}, w_o[MAX_LAYERS]{};
    rad_weight  w_qn[MAX_LAYERS] = {}, w_kn[MAX_LAYERS] = {}, w_gate[MAX_LAYERS] = {};
    Lin         w_gu[MAX_LAYERS]{}, w_dn[MAX_LAYERS]{};

    /* ---- context-pass ops */
    rad_op op_tapn[MAX_LAYERS] = {};
    rad_op op_qsrc = 0, op_cfc = 0, op_cnorm = 0, op_qc = 0, op_crope = 0, op_cstore = 0;
    rad_op op_ctxn[MAX_LAYERS] = {};
    rad_op op_rep_ck = 0, op_rep_cv = 0, op_rep_k = 0, op_rep_v = 0;
    rad_op op_ck[MAX_LAYERS] = {}, op_cv[MAX_LAYERS] = {}, op_cknorm[MAX_LAYERS] = {};

    /* ---- query-pass ops */
    rad_op op_embed = 0, op_embed_ar = 0, op_widen = 0, op_widen2 = 0;
    rad_op op_qh = 0, op_qat = 0, op_qff = 0;
    rad_op op_anorm[MAX_LAYERS] = {}, op_fnorm[MAX_LAYERS] = {};
    rad_op op_anq[MAX_LAYERS] = {}, op_fnq[MAX_LAYERS] = {};
    rad_op op_qp[MAX_LAYERS] = {}, op_kp[MAX_LAYERS] = {}, op_vp[MAX_LAYERS] = {};
    rad_op op_qn[MAX_LAYERS] = {}, op_kn[MAX_LAYERS] = {}, op_gp[MAX_LAYERS] = {};
    rad_op op_op[MAX_LAYERS] = {}, op_gu[MAX_LAYERS] = {}, op_gug[MAX_LAYERS] = {};
    rad_op op_dn[MAX_LAYERS] = {};
    rad_op op_qrope = 0, op_krope = 0, op_store = 0;
    rad_op op_attn_swa = 0, op_attn_full = 0;
    rad_op op_sig = 0, op_gate_heads = 0, op_act = 0;
    rad_op op_ar = 0, op_add = 0, op_outnorm = 0;

    /* ---- head & selection ops */
    rad_op    op_gather = 0, op_qsel = 0, op_head = 0;
    rad_op    op_sel = 0, op_dlogbf = 0, op_dgath_lg = 0, op_tok_all = 0;
    DraftTopK topk{};

    static bool    head_sharded(const Geom& g) { return vocab_head_sharded(g); }
    static int64_t head_rows(const Geom& g)    { return vocab_head_rows(g); }

    static int64_t kv_rep_for(const Geom& g) {
        const int64_t gqa = g.gqa();
        return gqa > kAttnGqa && gqa % kAttnGqa == 0 ? gqa / kAttnGqa : 1;
    }

    static bool qrow_serves(RadBuilder* b, const Geom& g, const Config& c) {
        bool any_full = false, any_swa = false;
        for (int64_t l = 0; l < g.n_layer; ++l) (c.full[l] ? any_full : any_swa) = true;
        auto ask = [&](int causal, int64_t window) {
            const rad_op h = RAD_OP(b, "attn_paged_qrow",
                     RAD_PARAMS(RAD_RANGE("q_len", 1, c.block), RAD_INT("head_dim", g.head_dim),
                                RAD_INT("gqa", g.gqa()), RAD_INT("causal", causal),
                                RAD_INT("window", window), RAD_INT("n_head", g.n_head),
                                RAD_INT("block_size", RAD_KV_BLOCK),
                                RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                                RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                     RAD_NOWEIGHTS);
            return h != RAD_NULL_HANDLE && rad_op_resolved(b, h);
        };
        return (!any_swa || ask(1, c.window)) && (!any_full || ask(0, 0));
    }

    /* Probe rotated int8 (w8h) encoding on `dspark.fc.weight` before allocating Wire buffers. */
    static int probe_i8(RadBuilder* b, Names& nm, const char* ck, bool* i8_out, int64_t* g8_out) {
        return dflash_probe_i8(b, nm, "dspark", ck, i8_out, g8_out);
    }

    static int taps(const RadModelMeta* meta, const RadBuildCtx* ctx, int64_t n_layer, int* out,
                    int max);
    static int declare_drafter(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx,
                               Names& nm, const Geom& trunk, const Trunk& t, Dflash1* df,
                               rad_kvgroup* kv_out);

    /* DSpark (quantised, llama_fp8) entrypoint. */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, const Config& c, int base_layer,
                rad_kvgroup group, rad_weight tok_embd, const char* ck, const char* ck_lm,
                const char* ck_lm_alt, const Wire& wire);

    /* Unified core declare (used by all three modes). */
    int declare_core(RadBuilder* b, Names& nm, const Geom& geom, const Config& c, int base_layer,
                     rad_kvgroup group, rad_weight tok_embd, const char* ck,
                     rad_weight head_w, const char* ck_head, const char* ck_head_alt,
                     const Wire* wire_in, rad_buf src_buf);

    void context(RadCtx* c, const RadBatch* batch) const;
    void step(RadCtx* c, const RadBatch* batch) const;

private:
    int64_t q_dim()  const { return g.n_head * g.head_dim; }
    int64_t kv_dim() const { return g.n_head_kv * g.head_dim; }

    void decl_pair(RadBuilder* b, Names& nm, const char* q, const char* s, int64_t rows, int64_t n,
                   rad_buf* qb, rad_buf* sb) const {
        *qb = decl_b(b, nm.f("%s", q), i8 ? RAD_I8 : RAD_F8E4M3, {rows, n});
        *sb = decl_b(b, nm.f("%s", s), RAD_F32, {rows, i8 ? 1 : scale_groups(n)});
    }

    rad_op decl_quant(RadBuilder* b, int64_t rows, int64_t n, rad_buf x, rad_buf q,
                      rad_buf s) const {
        const char* op = cfg.act_i8 ? "had_quant_act_i8g"
                       : i8         ? "quant_act_i8"
                                    : "quant_act_fp8";
        const int64_t grp = cfg.act_i8 ? cfg.act_g8 : (int64_t)RAD_SCALE_GROUP;
        const char* dt = cfg.f32_stream ? "bf16" : g.dtype;
        return rw(b, RAD_OP(b, op,
                         RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                    RAD_INT("group", grp), RAD_STR("dtype", dt)),
                         RAD_NOWEIGHTS),
                  {x}, {q, s});
    }

    void quant_issue(RadCtx* c, rad_op op, int64_t T, rad_buf x, rad_buf q, rad_buf s) const {
        if (i8) RAD_ISSUE_N(c, op, T, brows(x, T), brows(q, T), brows(s, T), RAD_NONE);
        else    RAD_ISSUE_N(c, op, T, brows(x, T), brows(q, T), brows(s, T));
    }

    void norm_quant_issue(RadCtx* c, rad_op op, int64_t T, RadOperand x, RadOperand res,
                          rad_weight gain, bool write_bf16) const {
        const RadOperand bf = write_bf16 ? brows(w.h.x, T) : RAD_NONE;
        if (i8)
            RAD_ISSUE_N(c, op, T, x, res, RAD_W(gain), brows(w.h.q, T), brows(w.h.s, T), bf,
                        RAD_NONE, RAD_NONE);
        else
            RAD_ISSUE_N(c, op, T, x, res, RAD_W(gain), brows(w.h.q, T), brows(w.h.s, T), bf);
    }

    void rep_kv(RadCtx* c, rad_op op, int64_t T, rad_buf src, rad_buf dst) const {
        const int64_t hd = g.head_dim, r = cfg.kv_rep;
        for (int64_t h = 0; h < g.n_head_kv; ++h)
            for (int64_t j = 0; j < r; ++j)
                RAD_ISSUE(c, op, bcol(src, h * hd, hd, T), bcol(dst, (h * r + j) * hd, hd, T));
    }

    int need_quantised(RadBuilder* b, const char* wn, const Lin& l) const {
        RadEncoding e{};
        if (!weight_enc(b, wn, &e) || e.n_planes <= 0) return RAD_OK;
        const uint32_t dt = e.plane[0].dtype;
        if (dt != RAD_F8E4M3 && dt != RAD_FP4E2M1 && dt != RAD_I8) {
            fprintf(stderr, "radiance: gemma4: the DFlash drafter's '%s' is stored %s. Its linears "
                            "are served 8-bit: convert with a recipe that names them, e.g. "
                            "`dflash.blk.*.attn_q.weight rtn codes=fp8_e4m3 block=128x128 "
                            "scale=bf16` (or `codes=i8 group=128 scale=f16 clamp=sym`) and the "
                            "same for fc, attn_k/v/output, ffn_gate_up and ffn_down.\n",
                    wn, rad_dtype_name(dt));
            return RAD_E_DTYPE;
        }
        if (l.i8 != i8) {
            fprintf(stderr, "radiance: gemma4: the DFlash drafter's '%s' is %s and its fc is %s; "
                            "one quantised activation feeds several linears, so the drafter's "
                            "linears take one grid and the recipe's rules for them must agree\n",
                    wn, l.i8 ? "int8 (w8a8)" : "on the E4M3 grid (fp8 or MXFP4)",
                    i8 ? "int8 (w8a8)" : "on the E4M3 grid (fp8 or MXFP4)");
            return RAD_E_DTYPE;
        }
        return RAD_OK;
    }
};

/* ------------------------------------------------------------------------------ Lin::declare */

inline int Dflash1::Lin::declare(RadBuilder* b, Names& nm, const char* base, int64_t N, int64_t K,
                                 int access, int shard, RadWeightGroup grp,
                                 std::initializer_list<const char*> src,
                                 std::initializer_list<int64_t> row_parts, bool mapped,
                                 bool allow_bf16, bool allow_w8a8, const char* explicit_wn) {
    const char* wn = explicit_wn ? explicit_wn : nm.f("%s.weight", base);
    if (!mapped) RAD_ARCH_TRY(map_linear(b, wn, src));
    if (allow_bf16) {
        bf16 = true;
        i8   = false;
        w = decl_w(b, wn, RAD_BF16, {N, K}, access, shard, grp, 0, row_parts);
        return w ? RAD_OK : RAD_E_INVAL;
    }
    bf16 = false;
    RadEncoding enc{};
    i8 = allow_w8a8 && weight_enc(b, wn, &enc) && linear_w8a8(enc);
    if (!i8) {
        RAD_ARCH_TRY(f.declare(b, nm, base, N, K, access, shard, grp, src, row_parts, true));
        w = f.w;
        s = f.s;
        return RAD_OK;
    }
    if (N % 16 || K % RAD_SCALE_GROUP) {
        fprintf(stderr, "radiance: '%s' is %lldx%lld per rank; an int8 weight takes rows in 16s "
                        "and K in whole %d-column scale groups.\n",
                base, (long long)N, (long long)K, RAD_SCALE_GROUP);
        return RAD_E_INVAL;
    }
    int64_t p[RAD_MAX_ROW_PARTS] = {0};
    int     np = 0;
    for (int64_t q : row_parts) {
        if (np >= RAD_MAX_ROW_PARTS || q % 16) {
            fprintf(stderr, "radiance: '%s' has a %lld-row part per rank; an int8 weight takes at "
                            "most %d parts, each a multiple of 16 rows.\n", base, (long long)q,
                    (int)RAD_MAX_ROW_PARTS);
            return RAD_E_INVAL;
        }
        p[np++] = q;
    }
    w = decl_view(b, wn, nullptr, "codes", RAD_I8, { N, K }, access, shard, grp, p, np);
    s = decl_view(b, nm.f("%s.scale", base), wn, "scale", RAD_F16, { N, K / RAD_SCALE_GROUP },
                  access, shard, grp, p, np);
    return w && s ? RAD_OK : RAD_E_INVAL;
}

/* ------------------------------------------------------------------------------ DSpark wrapper */

inline int Dflash1::declare(RadBuilder* b, Names& nm, const Geom& geom, const Config& c,
                            int base_layer, rad_kvgroup group, rad_weight tok_embd,
                            const char* ck, const char* ck_lm, const char* ck_lm_alt,
                            const Wire& wire) {
    Config cfg2 = c;
    cfg2.head               = HEAD_Q2_MARKOV;
    cfg2.sample_from_anchor = true;
    cfg2.fused_norm_only    = true;
    cfg2.f32_stream         = false;
    cfg2.qk_norm            = 1;
    cfg2.name_prefix        = "dspark";
    return declare_core(b, nm, geom, cfg2, base_layer, group, tok_embd, ck, 0, ck_lm, ck_lm_alt,
                        &wire, wire.src);
}

/* ------------------------------------------------------------------------------ core declare */

inline int Dflash1::declare_core(RadBuilder* b, Names& nm, const Geom& geom, const Config& c,
                                 int base_layer, rad_kvgroup group, rad_weight tok_embd,
                                 const char* ck, rad_weight head_w, const char* ck_head,
                                 const char* ck_head_alt, const Wire* wire_in, rad_buf src_buf) {
    g = geom; cfg = c; first_layer = base_layer; kv = group; w_tok = tok_embd; w_head = head_w;
    w = wire_in ? *wire_in : Wire{};
    if (src_buf) w.src = src_buf;

    const bool is_q2   = (cfg.head == HEAD_Q2_MARKOV);
    const bool is_q8   = (cfg.head == HEAD_ARGMAX_Q8);
    const bool is_f32  = (cfg.head == HEAD_F32_LOGITS);
    const char* pfx    = cfg.name_prefix ? cfg.name_prefix : "dflash";
    const char* adt    = cfg.f32_stream ? "bf16" : g.dtype;
    const uint32_t ndt = cfg.f32_stream ? RAD_BF16 : RAD_F32;
    const double wadd_m  = is_q2 ? g.wadd    : 0.0;
    const double wadd_qk = is_q2 ? g.wadd_qk : 0.0;

    if (!ck || !w_tok || (!w_head && !ck_head)) return RAD_E_INVAL;
    if (g.n_layer <= 0 || g.n_layer > MAX_LAYERS) {
        fprintf(stderr, "radiance: %s drafter has %lld layers; this block carries at most %d\n",
                pfx, (long long)g.n_layer, MAX_LAYERS);
        return RAD_E_UNSUPPORTED;
    }
    if (cfg.block < 2 || cfg.n_taps <= 0 || cfg.n_taps > MAX_TAPS) return RAD_E_INVAL;
    if (is_q2 && (cfg.rank <= 0 || cfg.top_k <= 0)) return RAD_E_INVAL;
    if (is_f32 && cfg.rank < 0) return RAD_E_INVAL;
    if (is_f32 && cfg.rank > 0 && g.world > 1) {
        fprintf(stderr, "radiance: the bf16 DSpark drafter reads the target's whole output table "
                        "and cannot draft at tp %d; run it at tp 1\n", g.world);
        return RAD_E_UNSUPPORTED;
    }
    if (cfg.kv_rep < 1 || g.gqa() % cfg.kv_rep) return RAD_E_INVAL;

    const int64_t qd = q_dim(), kvd = kv_dim(), E = g.n_embd, rep = cfg.kv_rep;
    crows = g.max_tok;
    qrows = g.max_seqs * cfg.block;
    if (qrows > g.max_tok) qrows = g.max_tok;
    srows = g.max_seqs * cfg.steps();
    if (qrows <= 0 || srows <= 0 || cfg.rot < 0 || cfg.rot > g.head_dim || cfg.rot % 2)
        return RAD_E_INVAL;
    const int64_t rot = cfg.rot ? cfg.rot : g.head_dim;
    const int64_t tw  = cfg.n_taps * E;
    sharded = head_sharded(g);

    /* Configure w8h_ok for DSpark rotated int8. */
    w_fc.f.w8h_ok = cfg.act_i8;
    for (int i = 0; i < MAX_LAYERS; ++i)
        w_q[i].f.w8h_ok = w_k[i].f.w8h_ok = w_v[i].f.w8h_ok = w_o[i].f.w8h_ok =
            w_gu[i].f.w8h_ok = w_dn[i].f.w8h_ok = cfg.act_i8;

    /* ---------------------------------------------------------------- model-scope weights */
    {
        const char* fc_base = nm.f("%s.fc", pfx);
        const char* fc_wn   = nm.f("%s.fc.weight", pfx);
        const char* fc_src  = cfg.encoder_prefix ? nm.ckpt("%s.encoder.fc.weight", ck)
                                                 : nm.ckpt("%s.fc.weight", ck);
        if (!cfg.fc_mapped) RAD_ARCH_TRY(map_linear(b, fc_wn, { fc_src }));
        if (is_f32) {
            RadEncoding enc{};
            const RadEncPlane* sc = nullptr;
            const bool known = weight_enc(b, fc_wn, &enc);
            const bool blk_fp8 = known && rad_enc_is(&enc, "affine") && enc.n_planes == 2 &&
                                 !enc.transform[0] && enc.plane[0].dtype == RAD_F8E4M3 &&
                                 (sc = rad_enc_plane(&enc, "scale")) &&
                                 sc->block[0] == RAD_SCALE_GROUP &&
                                 sc->block[1] == RAD_SCALE_GROUP;
            quant = cfg.encoder_prefix &&
                    (blk_fp8 || (known && (linear_is_mxfp4(enc) || linear_is_m2xfp4(enc))));
        } else {
            quant = true;
        }
        RAD_ARCH_TRY(w_fc.declare(b, nm, fc_base, E, tw, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                                  grp_model(), { fc_src }, {}, true, !quant, is_q8));
        i8 = is_q8 && w_fc.i8;
        if (is_q8) RAD_ARCH_TRY(need_quantised(b, fc_wn, w_fc));
    }
    RAD_ARCH_TRY(map_copy(b, nm.f("%s.hidden_norm.weight", pfx),
                          cfg.encoder_prefix ? nm.ckpt("%s.encoder.output_norm_enc.weight", ck)
                                             : nm.ckpt("%s.hidden_norm.weight", ck)));
    RAD_ARCH_TRY(map_copy(b, nm.f("%s.norm.weight", pfx), nm.ckpt("%s.norm.weight", ck)));
    w_hnorm = decl_w(b, nm.f("%s.hidden_norm.weight", pfx), ndt, {E},
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    w_norm  = decl_w(b, nm.f("%s.norm.weight", pfx), ndt, {E},
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    if (!w_hnorm || !w_norm) return RAD_E_INVAL;
    if (is_f32 && cfg.encoder_prefix)
        fprintf(stderr, "I speculation: 'muse_dflash' reads %s linears\n",
                quant ? "quantised (block fp8 / MXFP4)" : "bf16");

    if (cfg.tap_norm) {
        const char* tn = cfg.tap_norm_name ? cfg.tap_norm_name : "fc_norm";
        const char* src = nm.ckpt("%s.%s.weight", ck, tn);
        for (int64_t t = 0; t < cfg.n_taps; ++t) {
            const int i = (int)t;
            const char* name = nm.f("%s.%s.%d.weight", pfx, tn, i);
            if (!std::strcmp(tn, "fc_norm"))
                RAD_ARCH_TRY(map_rows(b, name, { { src, (int)t, 1 } }));
            else
                RAD_ARCH_TRY(map_copy(b, name, nm.ckpt("%s.%s.%d.weight", ck, tn, i)));
            w_fcnorm[i] = decl_w(b, name, RAD_BF16, {E}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                                 grp_model());
            if (!w_fcnorm[i]) return RAD_E_INVAL;
        }
    }

    if (cfg.rank > 0) {
        RAD_ARCH_TRY(map_copy(b, nm.f("%s.markov_w1", pfx),
                              nm.ckpt("%s.markov_head.markov_w1.weight", ck)));
        RAD_ARCH_TRY(map_copy(b, nm.f("%s.markov_w2", pfx),
                              nm.ckpt("%s.markov_head.markov_w2.weight", ck)));
        w_mk1 = decl_w(b, nm.f("%s.markov_w1", pfx), RAD_BF16, {g.n_vocab_all, cfg.rank},
                       RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
        w_mk2 = decl_w(b, nm.f("%s.markov_w2", pfx), RAD_BF16, {g.n_vocab_all, cfg.rank},
                       RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
        if (!w_mk1 || !w_mk2) return RAD_E_INVAL;
    }

    if (is_q2) {
        const int dh_split = sharded ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        const char* dhn = nm.f("%s.draft_head.weight", pfx);
        if (ck_head_alt && *ck_head_alt) RAD_ARCH_TRY(map_copy_alt(b, dhn, ck_head, ck_head_alt));
        else                             RAD_ARCH_TRY(map_copy(b, dhn, ck_head));
        RAD_ARCH_TRY(dhead.declare_weights(b, dhn, nm.f("%s.draft_head.scale", pfx),
                                           head_rows(g), E, dh_split, grp_model()));
    } else if (is_f32 && !w_head && ck_head) {
        RAD_ARCH_TRY(map_copy(b, nm.f("%s.head.weight", pfx), ck_head));
        w_head = decl_w(b, nm.f("%s.head.weight", pfx), RAD_BF16, {g.n_vocab_all, E},
                        RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
        if (!w_head) return RAD_E_INVAL;
    }

    /* ---------------------------------------------------------------- self-allocated buffers (Gemma 4) */
    if (!wire_in) {
        if (cfg.tap_norm)
            w.srcn = decl_b(b, nm.f("df_srcn"), g.act_dtype, {g.max_tok, tw});
        decl_pair(b, nm, "df_srcq", "df_srcs", g.max_tok, tw, &w.srcq, &w.srcs);
        w.c = decl_b(b, nm.f("df_c"), g.act_dtype, {g.max_tok, E});
        if (cfg.ctx_layer_norm)
            w.ctxn = decl_b(b, nm.f("df_ctxn"), g.act_dtype, {g.max_tok, E});
        decl_pair(b, nm, "df_cq", "df_cs", g.max_tok, E, &w.cq, &w.cs);
        w.ck = decl_b(b, nm.f("df_ck"), g.act_dtype, {g.max_tok, kvd});
        w.cv = decl_b(b, nm.f("df_cv"), g.act_dtype, {g.max_tok, kvd});
        if (rep > 1) {
            w.ck4 = decl_b(b, nm.f("df_ck4"), g.act_dtype, {g.max_tok, kvd * rep});
            w.cv4 = decl_b(b, nm.f("df_cv4"), g.act_dtype, {g.max_tok, kvd * rep});
        }
        w.x   = decl_b(b, nm.f("df_x"), g.act_dtype, {qrows, E});
        w.h.x = decl_b(b, nm.f("df_h"), g.act_dtype, {qrows, E});
        decl_pair(b, nm, "df_hq", "df_hs", qrows, E, &w.h.q, &w.h.s);
        w.q = decl_b(b, nm.f("df_q"), g.act_dtype, {qrows, qd});
        w.k = decl_b(b, nm.f("df_k"), g.act_dtype, {qrows, kvd});
        w.v = decl_b(b, nm.f("df_v"), g.act_dtype, {qrows, kvd});
        if (rep > 1) {
            w.k4 = decl_b(b, nm.f("df_k4"), g.act_dtype, {qrows, kvd * rep});
            w.v4 = decl_b(b, nm.f("df_v4"), g.act_dtype, {qrows, kvd * rep});
        }
        w.attn.x = decl_b(b, nm.f("df_attn"), g.act_dtype, {qrows, qd});
        decl_pair(b, nm, "df_atq", "df_ats", qrows, qd, &w.attn.q, &w.attn.s);
        if (cfg.gate) {
            w.gate  = decl_b(b, nm.f("df_gate"),  g.act_dtype, {qrows, g.n_head});
            w.gaten = decl_b(b, nm.f("df_gaten"), g.act_dtype, {qrows, g.n_head});
            w.attng = decl_b(b, nm.f("df_attng"), g.act_dtype, {qrows, qd});
        }
        w.gate_up = decl_b(b, nm.f("df_gate_up"), g.act_dtype, {qrows, 2 * g.n_ff});
        w.ffn.x   = decl_b(b, nm.f("df_ffn"), g.act_dtype, {qrows, g.n_ff});
        decl_pair(b, nm, "df_ffq", "df_ffs", qrows, g.n_ff, &w.ffn.q, &w.ffn.s);
        w.sel_h = decl_b(b, nm.f("df_selh"), g.act_dtype, {srows, E});
        w.dlog  = decl_b(b, nm.f("df_dlog"), is_f32 ? (uint32_t)RAD_F32 : g.act_dtype, {srows, g.n_vocab});
        if (is_f32) {
            /* The f32 head's bf16 copy for the argmax, and the gathered copy at TP > 1. */
            w.dlog_bf = decl_b(b, nm.f("df_dlog_bf"), RAD_BF16, {srows, g.n_vocab});
            if (sharded)
                w.dlog_all = decl_b(b, nm.f("df_dlog_all"), RAD_BF16, {srows, g.n_vocab_all});
            w.best_score = decl_b(b, nm.f("df_best_score"), RAD_F32, {srows});
        }
        if (sharded) {
            w.cand  = decl_b(b, nm.f("df_cand"),  RAD_I32, {srows, kTopR});
            w.unary = decl_b(b, nm.f("df_unary"), RAD_F32, {srows, kTopR});
            w.dpair = decl_b(b, nm.f("df_dpair"), RAD_F32, {srows, kTopR, 2});
            w.dgath = decl_b(b, nm.f("df_dgath"), RAD_F32, {srows, (int64_t)g.world * kTopR, 2});
        } else {
            w.unary = decl_b(b, nm.f("df_unary"), RAD_F32, {srows, 1});
        }
        w.tokens = decl_b(b, nm.f("dflash_tokens"), RAD_I32, {srows, 1});
    }

    /* ---------------------------------------------------------------- per-layer weights */
    const bool shard_layers = cfg.shard_layers || !(is_f32 && !cfg.encoder_prefix);
    const bool bare_wn      = (is_f32 && !cfg.encoder_prefix);
    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int i = (int)l;
        const RadWeightGroup gl = grp_layer(first_layer + i);

        auto norm_w = [&](rad_weight* out, const char* suf, const char* from,
                          std::initializer_list<int64_t> sh) -> int {
            const char* name = nm.f("%s.blk.%d.%s", pfx, i, suf);
            RAD_ARCH_TRY(map_copy(b, name, nm.ckpt("%s.layers.%d.%s", ck, i, from)));
            *out = decl_w(b, name, ndt, sh, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, gl);
            return *out ? RAD_OK : RAD_E_INVAL;
        };
        auto lin_w = [&](Lin* out, const char* suf, std::initializer_list<const char*> srcs,
                         int64_t N, int64_t K, int sh,
                         std::initializer_list<int64_t> parts = {}) -> int {
            const char* base = nm.f("%s.blk.%d.%s", pfx, i, suf);
            const char* wn   = bare_wn ? base : nm.f("%s.weight", base);
            const int   s_in = shard_layers ? sh : RAD_SHARD_NONE;
            RAD_ARCH_TRY(out->declare(b, nm, base, N, K, RAD_ACCESS_PER_TOKEN, s_in, gl, srcs,
                                      parts, false, !quant, is_q8, wn));
            if (is_q8) RAD_ARCH_TRY(need_quantised(b, wn, *out));
            return RAD_OK;
        };

#define DF1_SRC(path) nm.ckpt("%s.layers.%d." path, ck, i)
        RAD_ARCH_TRY(norm_w(&w_anorm[i], "attn_norm.weight", "input_layernorm.weight", {E}));
        RAD_ARCH_TRY(norm_w(&w_fnorm[i], "ffn_norm.weight", "post_attention_layernorm.weight", {E}));
        if (cfg.qk_norm) {
            RAD_ARCH_TRY(norm_w(&w_qn[i], "attn_q_norm.weight", "self_attn.q_norm.weight",
                                {g.head_dim}));
            RAD_ARCH_TRY(norm_w(&w_kn[i], "attn_k_norm.weight", "self_attn.k_norm.weight",
                                {g.head_dim}));
        }
        if (cfg.fused_qkv) {
            /* Laguna's drafter stores q, k and v in one qkv_proj: q rows [0, qd), then k, then
             * v. Map each logical projection to its row range and declare it mapped. */
            const char* qkv = DF1_SRC("self_attn.qkv_proj.weight");
            const char* qn  = nm.f("%s.blk.%d.attn_q.weight", pfx, i);
            const char* kn  = nm.f("%s.blk.%d.attn_k.weight", pfx, i);
            const char* vn  = nm.f("%s.blk.%d.attn_v.weight", pfx, i);
            /* qkv_proj is [q_all | k_all | v_all]. Map the whole projection, then let the
             * declared row shard cut this rank's heads; pre-slicing and sharding together would
             * cut the slice twice. */
            const int64_t q_all  = g.n_head_all * g.head_dim;
            const int64_t kv_all = g.n_head_kv_all * g.head_dim;
            const int s_in = shard_layers ? RAD_SHARD_ROW : RAD_SHARD_NONE;
            RAD_ARCH_TRY(map_rows(b, qn, { { qkv, 0, q_all } }));
            RAD_ARCH_TRY(map_rows(b, kn, { { qkv, (int)q_all, kv_all } }));
            RAD_ARCH_TRY(map_rows(b, vn, { { qkv, (int)(q_all + kv_all), kv_all } }));
            if (!quant && !is_q8) {
                w_q[i].bf16 = w_k[i].bf16 = w_v[i].bf16 = true;
                w_q[i].w = decl_w(b, qn, RAD_BF16, { qd, E }, RAD_ACCESS_PER_TOKEN, s_in, gl);
                w_k[i].w = decl_w(b, kn, RAD_BF16, { kvd, E }, RAD_ACCESS_PER_TOKEN, s_in, gl);
                w_v[i].w = decl_w(b, vn, RAD_BF16, { kvd, E }, RAD_ACCESS_PER_TOKEN, s_in, gl);
                if (!w_q[i].w || !w_k[i].w || !w_v[i].w) return RAD_E_INVAL;
            } else {
                RAD_ARCH_TRY(w_q[i].declare(b, nm, qn, qd, E, RAD_ACCESS_PER_TOKEN, s_in,
                                            gl, { qkv }, {}, true, !quant, is_q8, qn));
                RAD_ARCH_TRY(w_k[i].declare(b, nm, kn, kvd, E, RAD_ACCESS_PER_TOKEN, s_in,
                                            gl, { qkv }, {}, true, !quant, is_q8, kn));
                RAD_ARCH_TRY(w_v[i].declare(b, nm, vn, kvd, E, RAD_ACCESS_PER_TOKEN, s_in,
                                            gl, { qkv }, {}, true, !quant, is_q8, vn));
            }
            if (is_q8) {
                RAD_ARCH_TRY(need_quantised(b, qn, w_q[i]));
                RAD_ARCH_TRY(need_quantised(b, kn, w_k[i]));
                RAD_ARCH_TRY(need_quantised(b, vn, w_v[i]));
            }
        } else {
            RAD_ARCH_TRY(lin_w(&w_q[i], "attn_q", { DF1_SRC("self_attn.q_proj.weight") },
                               qd, E, RAD_SHARD_ROW));
            RAD_ARCH_TRY(lin_w(&w_k[i], "attn_k", { DF1_SRC("self_attn.k_proj.weight") },
                               kvd, E, RAD_SHARD_ROW));
            RAD_ARCH_TRY(lin_w(&w_v[i], "attn_v", { DF1_SRC("self_attn.v_proj.weight") },
                               kvd, E, RAD_SHARD_ROW));
        }
        RAD_ARCH_TRY(lin_w(&w_o[i], "attn_output", { DF1_SRC("self_attn.o_proj.weight") },
                           E, qd, RAD_SHARD_COL));
        RAD_ARCH_TRY(lin_w(&w_gu[i], "ffn_gate_up",
                           { DF1_SRC("mlp.gate_proj.weight"), DF1_SRC("mlp.up_proj.weight") },
                           2 * g.n_ff, E, RAD_SHARD_ROW, { g.n_ff, g.n_ff }));
        RAD_ARCH_TRY(lin_w(&w_dn[i], "ffn_down", { DF1_SRC("mlp.down_proj.weight") },
                           E, g.n_ff, RAD_SHARD_COL));
        if (cfg.gate) {
            const char* name = nm.f("%s.blk.%d.attn_gate", pfx, i);
            RAD_ARCH_TRY(map_copy(b, name, DF1_SRC("self_attn.g_proj.weight")));
            w_gate[i] = decl_w(b, name, RAD_BF16, {g.n_head, E},
                               RAD_ACCESS_PER_TOKEN, shard_layers ? RAD_SHARD_ROW : RAD_SHARD_NONE,
                               gl);
            if (!w_gate[i]) return RAD_E_INVAL;
        }
#undef DF1_SRC
    }

    if (is_q2) {
        auto fits = [&](const DenseQ& d) {
            return d.w8h == cfg.act_i8 && (!d.w8h || d.g8 == cfg.act_g8);
        };
        bool same = fits(w_fc.f);
        for (int64_t l = 0; l < g.n_layer; ++l)
            same = same && fits(w_q[l].f) && fits(w_k[l].f) && fits(w_v[l].f) &&
                   fits(w_o[l].f) && fits(w_gu[l].f) && fits(w_dn[l].f);
        if (!same) {
            fprintf(stderr, "radiance: the drafter's linears are not all rotated int8 at one scale "
                            "group or all block fp8 / MXFP4; they read one activation pair, so the "
                            "recipe must give them one format\n");
            return RAD_E_DTYPE;
        }
    }
    if (i8) {
        const int64_t ns[4] = { E, kvd, qd, 2 * g.n_ff };
        const int64_t hi[4] = { crows, crows, qrows, qrows };
        for (int k = 0; k < 4; ++k)
            if (hi[k] > 64 && ns[k] % 256) {
                fprintf(stderr, "radiance: gemma4: one of the DFlash drafter's int8 linears is "
                                "%lld rows per rank, and above 64 rows the w8a8 GEMM takes them in "
                                "256s; serve this drafter at fewer ranks or on the E4M3 grid\n",
                        (long long)ns[k]);
                return RAD_E_UNSUPPORTED;
            }
    }

    /* ---------------------------------------------------------------- attention */
    const rad_buf q_in  = (cfg.f32_stream && cfg.qk_norm) ? w.qn  : w.q;
    const rad_buf k_in  = (cfg.f32_stream && cfg.qk_norm) ? w.kn  : w.k;
    const rad_buf ck_in = (cfg.f32_stream && cfg.qk_norm) ? w.ckn : w.ck;
    const rad_buf at_in = cfg.gate ? w.attng : w.attn.x;

    auto decl_attn = [&](int causal, int64_t window) {
        const char* op = cfg.qrow ? "attn_paged_qrow"
                       : (cfg.anchor_window && window > 0) ? "attn_paged_anchor_window"
                                                           : "attn_paged";
        return rw(b, RAD_OP(b, op,
                     RAD_PARAMS(RAD_RANGE("q_len", 1, cfg.block), RAD_INT("head_dim", g.head_dim),
                                RAD_INT("gqa", g.gqa() / rep), RAD_INT("causal", causal),
                                RAD_INT("window", window), RAD_INT("n_head", g.n_head),
                                RAD_INT("block_size", RAD_KV_BLOCK),
                                RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                                RAD_STR("q_dtype", adt), RAD_STR("kv_dtype", g.kv_dtype)),
                     RAD_NOWEIGHTS),
                  {q_in}, {w.attn.x});
    };
    bool any_full = false, any_swa = false;
    for (int64_t l = 0; l < g.n_layer; ++l) (cfg.full[l] ? any_full : any_swa) = true;
    if (any_swa)  op_attn_swa  = decl_attn(cfg.causal, cfg.window);
    if (any_full) op_attn_full = decl_attn(0, 0);
    if ((any_swa && !op_attn_swa) || (any_full && !op_attn_full)) return RAD_E_INVAL;

    auto rep_op = [&](int64_t rows, rad_buf src, rad_buf dst) {
        return cast_op(b, rows, g.head_dim, g.dtype, g.dtype, src, dst);
    };

    /* ---------------------------------------------------------------- context pass */
    const rad_buf fc_in  = cfg.tap_norm ? w.srcn : w.src;
    const rad_buf cn_buf = cfg.f32_stream ? w.cn : w.c;
    if (cfg.tap_norm)
        for (int64_t t = 0; t < cfg.n_taps; ++t) {
            const int j = (int)t;
            op_tapn[j] = dflash_decl_rmsnorm(b, g, crows, E, 0.0, "bf16", w_fcnorm[j],
                                             w.src, w.srcn);
            if (!op_tapn[j]) return RAD_E_INVAL;
        }
    if (quant) {
        if (cfg.f32_stream) {
            op_qh  = decl_quant(b, qrows, E, w.h.x, w.h.q, w.h.s);
            op_qff = decl_quant(b, qrows, g.n_ff, w.ffn.x, w.ffn.q, w.ffn.s);
        }
        op_qsrc = decl_quant(b, crows, tw, fc_in, w.srcq, w.srcs);
    }
    op_cfc   = quant ? w_fc.gemm(b, crows, E, tw, adt, {w.srcq, w.srcs}, {w.c})
                     : w_fc.gemm(b, crows, E, tw, adt, {fc_in}, {w.c});
    op_cnorm = dflash_decl_rmsnorm(b, g, crows, E, wadd_m, adt, w_hnorm, w.c, cn_buf);
    if (quant) op_qc = decl_quant(b, crows, E, cn_buf, w.cq, w.cs);
    if (!op_cfc || !op_cnorm || (quant && (!op_qsrc || !op_qc))) return RAD_E_INVAL;
    if (cfg.ctx_layer_norm && quant) {
        fprintf(stderr, "radiance: the context pass's per-layer norm is declared on bf16 "
                        "linears; a quantised drafter needs its own quantiser\n");
        return RAD_E_UNSUPPORTED;
    }
    const rad_buf ctxn_buf = cfg.ctx_layer_norm ? w.ctxn : cn_buf;

    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int j = (int)l;
        if (cfg.ctx_layer_norm) {
            op_ctxn[j] = dflash_decl_rmsnorm(b, g, crows, E, wadd_m, adt, w_anorm[j],
                                             cn_buf, w.ctxn);
            if (!op_ctxn[j]) return RAD_E_INVAL;
        }
        op_ck[j] = quant ? w_k[j].gemm(b, crows, kvd, E, adt, {w.cq, w.cs}, {w.ck})
                         : w_k[j].gemm(b, crows, kvd, E, adt, {ctxn_buf}, {w.ck});
        op_cv[j] = quant ? w_v[j].gemm(b, crows, kvd, E, adt, {w.cq, w.cs}, {w.cv})
                         : w_v[j].gemm(b, crows, kvd, E, adt, {ctxn_buf}, {w.cv});
        if (!op_ck[j] || !op_cv[j]) return RAD_E_INVAL;
        if (rep > 1 && j == 0) {
            op_rep_ck = rep_op(crows, w.ck, w.ck4);
            op_rep_cv = rep_op(crows, w.cv, w.cv4);
        }
        if (cfg.qk_norm) {
            op_cknorm[j] = dflash_decl_rmsnorm(b, g, crows * g.n_head_kv, g.head_dim, wadd_qk,
                                               adt, w_kn[j], w.ck, ck_in);
            if (!op_cknorm[j]) return RAD_E_INVAL;
        }
    }
    op_crope  = dflash_decl_rope(b, g, crows, g.n_head_kv, ck_in, cfg.f32_stream, rot);
    op_cstore = dflash_decl_kv_store(b, g, kv, crows, g.n_head_kv * rep,
                                     rep > 1 ? w.ck4 : ck_in, rep > 1 ? w.cv4 : w.cv);
    if (!op_crope || !op_cstore) return RAD_E_INVAL;

    /* ---------------------------------------------------------------- query pass */
    const rad_buf emb_dst = cfg.f32_stream ? w.h.x : w.x;
    op_embed = dflash_decl_embed(b, g, qrows, cfg.escale, adt, w_tok, emb_dst);
    if (g.world > 1)
        op_embed_ar = decl_all_reduce_exact(b, g, emb_dst, E, qrows, adt);
    if (cfg.f32_stream) {
        op_widen  = cast_op(b, qrows, E, "bf16", "f32", w.h.x, w.x);
        op_widen2 = cast_op(b, qrows, E, "bf16", "f32", w.h.x, w.delta);
        op_add    = rw(b, RAD_OP(b, "add",
                           RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", E),
                                      RAD_STR("dtype", "f32")),
                           RAD_NOWEIGHTS),
                       {w.x, w.delta}, {w.x});
        if (!op_widen || !op_widen2 || !op_add) return RAD_E_INVAL;
    }
    if (quant) {
        if (!cfg.f32_stream && !cfg.fused_norm_only)
            op_qh  = decl_quant(b, qrows, E, w.h.x, w.h.q, w.h.s);
        op_qat = decl_quant(b, qrows, qd, at_in, w.attn.q, w.attn.s);
        if (!cfg.f32_stream && !cfg.fused_norm_only)
            op_qff = decl_quant(b, qrows, g.n_ff, w.ffn.x, w.ffn.q, w.ffn.s);
        if (!op_qat) return RAD_E_INVAL;
    }

    /* The fused norm+quantiser replaces the plain norm only when the linears read its codes.
     * With bf16 linears (quant false) it would write codes nothing reads and leave the bf16
     * plane stale, however available the op is in a loaded library. */
    const bool has_nq = quant && !cfg.f32_stream &&
        (cfg.fused_norm_only ||
         rad_op_declared(b, i8 ? "rmsnorm_quant_i8" : "rmsnorm_quant_fp8") != 0);
    const int64_t nq_grp = cfg.act_i8 ? cfg.act_g8 : (int64_t)RAD_SCALE_GROUP;
    auto decl_nq = [&](rad_weight gain, bool fold, bool write_bf16 = false) -> rad_op {
        if (!has_nq) return (rad_op)0;
        const bool opt = !cfg.fused_norm_only;
        const rad_op h = i8
            ? (opt
                ? RAD_OP_OPT(b, "rmsnorm_quant_i8",
                             RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", E),
                                        RAD_F64("eps", g.eps), RAD_STR("dtype", g.dtype),
                                        RAD_F64("wadd", wadd_m)),
                             RAD_WEIGHTS(gain))
                : RAD_OP(b, "rmsnorm_quant_i8",
                         RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", E),
                                    RAD_F64("eps", g.eps), RAD_STR("dtype", g.dtype),
                                    RAD_F64("wadd", wadd_m)),
                         RAD_WEIGHTS(gain)))
            : (opt
                ? RAD_OP_OPT(b, cfg.act_i8 ? "rmsnorm_had_quant_i8g" : "rmsnorm_quant_fp8",
                             RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", E),
                                        RAD_F64("eps", g.eps), RAD_INT("group", nq_grp),
                                        RAD_STR("dtype", g.dtype), RAD_F64("wadd", wadd_m)),
                             RAD_WEIGHTS(gain))
                : RAD_OP(b, cfg.act_i8 ? "rmsnorm_had_quant_i8g" : "rmsnorm_quant_fp8",
                         RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", E),
                                    RAD_F64("eps", g.eps), RAD_INT("group", nq_grp),
                                    RAD_STR("dtype", g.dtype), RAD_F64("wadd", wadd_m)),
                         RAD_WEIGHTS(gain)));
        if (!h) return (rad_op)0;
        if (cfg.fused_norm_only || write_bf16) {
            rad_buf rd[2] = { fold ? w.h.x : w.x, w.x };
            rad_buf wr[4] = { w.h.q, w.h.s, w.h.x, w.x };
            rad_op_reads (b, h, rd, fold ? 2 : 1);
            rad_op_writes(b, h, wr, fold ? 4 : 3);
            return h;
        }
        return fold ? rw(b, h, {w.h.x, w.x}, {w.x, w.h.q, w.h.s})
                    : rw(b, h, {w.x}, {w.h.q, w.h.s});
    };

    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int j = (int)l;
        if (!cfg.fused_norm_only)
            op_anorm[j] = dflash_decl_rmsnorm(b, g, qrows, E, wadd_m, adt, w_anorm[j], w.x, w.h.x);
        op_anq[j] = decl_nq(w_anorm[j], l > 0, cfg.gate);
        if (cfg.fused_norm_only && !op_anq[j]) return RAD_E_INVAL;

        op_qp[j] = quant ? w_q[j].gemm(b, qrows, qd,  E, adt, {w.h.q, w.h.s}, {w.q})
                         : w_q[j].gemm(b, qrows, qd,  E, adt, {w.h.x}, {w.q});
        op_kp[j] = quant ? w_k[j].gemm(b, qrows, kvd, E, adt, {w.h.q, w.h.s}, {w.k})
                         : w_k[j].gemm(b, qrows, kvd, E, adt, {w.h.x}, {w.k});
        op_vp[j] = quant ? w_v[j].gemm(b, qrows, kvd, E, adt, {w.h.q, w.h.s}, {w.v})
                         : w_v[j].gemm(b, qrows, kvd, E, adt, {w.h.x}, {w.v});
        if (rep > 1 && j == 0) {
            op_rep_k = rep_op(qrows, w.k, w.k4);
            op_rep_v = rep_op(qrows, w.v, w.v4);
        }
        if (cfg.qk_norm) {
            op_qn[j] = dflash_decl_rmsnorm(b, g, qrows * g.n_head, g.head_dim, wadd_qk, adt,
                                           w_qn[j], w.q, q_in);
            op_kn[j] = dflash_decl_rmsnorm(b, g, qrows * g.n_head_kv, g.head_dim, wadd_qk, adt,
                                           w_kn[j], w.k, k_in);
            if (!op_qn[j] || !op_kn[j]) return RAD_E_INVAL;
        }
        if (cfg.gate) {
            op_gp[j] = rw(b, RAD_OP(b, "gemm_nt",
                              RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("N", g.n_head),
                                         RAD_INT("K", E), RAD_STR("dtype", "bf16")),
                              RAD_WEIGHTS(w_gate[j])),
                          {w.h.x}, {w.gate});
            if (!op_gp[j]) return RAD_E_INVAL;
        }
        op_op[j] = quant ? w_o[j].gemm(b, qrows, E, qd, adt, {w.attn.q, w.attn.s}, {w.h.x})
                         : w_o[j].gemm(b, qrows, E, qd, adt, {at_in}, {w.h.x});
        if (!cfg.fused_norm_only)
            op_fnorm[j] = dflash_decl_rmsnorm(b, g, qrows, E, wadd_m, adt, w_fnorm[j], w.x, w.h.x);
        op_fnq[j] = decl_nq(w_fnorm[j], true);
        if (cfg.fused_norm_only && !op_fnq[j]) return RAD_E_INVAL;

        op_gu[j] = quant ? w_gu[j].gemm(b, qrows, 2 * g.n_ff, E, adt, {w.h.q, w.h.s}, {w.gate_up})
                         : w_gu[j].gemm(b, qrows, 2 * g.n_ff, E, adt, {w.h.x}, {w.gate_up});
        if (quant && !i8 && !w_gu[j].f.w8h && (!cfg.act || !std::strcmp(cfg.act, "silu"))) {
            if (is_f32)
                op_gug[j] = w_gu[j].f.mx
                    ? decl_gated_fold_mx(b, qrows, 2 * g.n_ff, E, w_gu[j].w, w_gu[j].s,
                                         w_gu[j].f.ref, {w.h.q, w.h.s}, {w.ffn.q, w.ffn.s},
                                         &gated_rows)
                    : decl_gated_fold(b, qrows, 2 * g.n_ff, E, w_gu[j].w, w_gu[j].s,
                                      {w.h.q, w.h.s}, {w.ffn.q, w.ffn.s}, &gated_rows, true);
            else if (!w_gu[j].f.mx)
                op_gug[j] = decl_gated_fold(b, qrows, 2 * g.n_ff, E, w_gu[j].w, w_gu[j].s,
                                            {w.h.q, w.h.s}, {w.ffn.q, w.ffn.s}, &gated_rows);
        }
        op_dn[j] = quant ? w_dn[j].gemm(b, qrows, E, g.n_ff, adt, {w.ffn.q, w.ffn.s}, {w.h.x})
                         : w_dn[j].gemm(b, qrows, E, g.n_ff, adt, {w.ffn.x}, {w.h.x});
        if (!op_qp[j] || !op_kp[j] || !op_vp[j] || !op_op[j] || !op_gu[j] || !op_dn[j])
            return RAD_E_INVAL;
    }

    op_qrope = dflash_decl_rope(b, g, qrows, g.n_head, q_in, cfg.f32_stream, rot);
    op_krope = dflash_decl_rope(b, g, qrows, g.n_head_kv, k_in, cfg.f32_stream, rot);
    op_store = dflash_decl_kv_store(b, g, kv, qrows, g.n_head_kv * rep,
                                    rep > 1 ? w.k4 : k_in, rep > 1 ? w.v4 : w.v);
    if (cfg.gate) {
        const bool soft = cfg.gate_act && !std::strcmp(cfg.gate_act, "softplus");
        const char* gact = soft ? "softplus" : "none";
        if (!soft) {
            op_sig = rw(b, RAD_OP(b, "sigmoid",
                           RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", g.n_head),
                                      RAD_STR("dtype", "bf16")),
                           RAD_NOWEIGHTS),
                        {w.gate}, {w.gaten});
            if (!op_sig) return RAD_E_INVAL;
        }
        op_gate_heads = rw(b, RAD_OP(b, "scale_rows",
                              RAD_PARAMS(RAD_RANGE("M", 1, qrows * g.n_head),
                                         RAD_INT("n", g.head_dim), RAD_STR("act", gact),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                           {w.attn.x, soft ? w.gate : w.gaten}, {w.attng});
        if (!op_gate_heads) return RAD_E_INVAL;
    }
    if (cfg.f32_stream)
        op_act = rw(b, RAD_OP(b, "act_mul",
                       RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", g.n_ff),
                                  RAD_STR("act", cfg.act), RAD_STR("dtype", "bf16")),
                       RAD_NOWEIGHTS),
                    {w.gate_up}, {w.ffn.x});
    else
        op_act = rw(b, RAD_OP(b, "silu_mul",
                       RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", g.n_ff),
                                  RAD_STR("dtype", g.dtype)),
                       RAD_NOWEIGHTS),
                    {w.gate_up}, {w.ffn.x});
    if (is_q2)
        op_qff = decl_quant(b, qrows, g.n_ff, w.ffn.x, w.ffn.q, w.ffn.s);
    if (g.world > 1)
        op_ar = decl_all_reduce(b, g, w.h.x, E, cfg.f32_stream ? g.max_tok : qrows, adt);
    if (!cfg.f32_stream && !cfg.fused_norm_only)
        op_add = rw(b, RAD_OP(b, "add",
                       RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", E),
                                  RAD_STR("dtype", g.dtype)),
                       RAD_NOWEIGHTS),
                    {w.x, w.h.x}, {w.x});
    op_outnorm = cfg.fused_norm_only
        ? decl_nq(w_norm, true)
        : dflash_decl_rmsnorm(b, g, qrows, E, wadd_m, adt, w_norm, w.x, w.h.x);
    if (!op_qrope || !op_krope || !op_store || !op_act || !op_outnorm) return RAD_E_INVAL;

    /* ---------------------------------------------------------------- head & selection */
    if (!is_f32 || !cfg.sample_from_anchor) {
        op_gather = rw(b, RAD_OP(b, "gather_rows",
                           RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("n", E),
                                      RAD_STR("dtype", adt)),
                           RAD_NOWEIGHTS),
                       {w.h.x}, {w.sel_h});
        if (!op_gather) return RAD_E_INVAL;
    }

    if (is_q2) {
        RAD_ARCH_TRY(dhead.declare_gemm(b, g, srows, head_rows(g), w.sel_h, w.dq, w.ds, w.dsum,
                                        w.dlog));
        RAD_ARCH_TRY(dhead.topk.declare_merge(b, g, srows, head_rows(g), cfg.top_k, g.dtype,
                                              g.dtype, sharded, w.dlog, w.cand, w.unary,
                                              w.dpair, w.dgath));
        op_sel = dflash_decl_select(b, g, cfg.steps(), cfg.top_k, cfg.rank, cfg.block,
                                    w_mk1, w_mk2, {w.cand, w.unary}, w.tokens);
        return op_sel ? RAD_OK : RAD_E_INVAL;
    }

    if (is_q8) {
        const char* dhn = nm.f("%s.draft_head.weight", pfx);
        RAD_ARCH_TRY(map_copy(b, dhn, ck_head));
        RadEncoding he{};
        const bool known = weight_enc(b, dhn, &he);
        const bool head_fp8 = known && block_fp8_128(he);
        const bool head_i8  = known && linear_w8a8(he);
        if (known && !head_fp8 && !head_i8 && linear_retired(he)) {
            fprintf(stderr, "radiance: %s: draft head '%s' uses a retired encoding\n", pfx, dhn);
            return RAD_E_UNSUPPORTED;
        }
        q_head = head_fp8 || head_i8;
        if (q_head) {
            if (g.n_vocab % RAD_SCALE_GROUP || E % RAD_SCALE_GROUP) {
                fprintf(stderr, "radiance: gemma4: the 8-bit draft head is %lldx%lld a rank, which "
                                "is not whole %d-row scale blocks\n",
                        (long long)g.n_vocab, (long long)E, RAD_SCALE_GROUP);
                return RAD_E_INVAL;
            }
            const int sh = g.world > 1 ? RAD_SHARD_ROW : RAD_SHARD_NONE;
            w_dh.i8 = head_i8;
            w_dh.w = decl_view(b, dhn, nullptr, "codes", head_i8 ? RAD_I8 : RAD_F8E4M3,
                               { g.n_vocab, E }, RAD_ACCESS_PER_TOKEN, sh, grp_model());
            w_dh.s = head_i8
                ? decl_view(b, nm.f("%s.draft_head.scale", pfx), dhn, "scale", RAD_F16,
                            { g.n_vocab, E / RAD_SCALE_GROUP }, RAD_ACCESS_PER_TOKEN, sh,
                            grp_model())
                : decl_view(b, nm.f("%s.draft_head.scale", pfx), dhn, "scale", RAD_BF16,
                            { scale_groups(g.n_vocab), scale_groups(E) }, RAD_ACCESS_PER_TOKEN,
                            sh, grp_model());
            w_dh.f.w = w_dh.w;
            w_dh.f.s = w_dh.s;
            if (!w_dh.w || !w_dh.s) return RAD_E_INVAL;
            w.selq = decl_b(b, nm.f("df_selq"), head_i8 ? RAD_I8 : RAD_F8E4M3, {srows, E});
            w.sels = decl_b(b, nm.f("df_sels"), RAD_F32,
                            {srows, head_i8 ? 1 : scale_groups(E)});
            op_qsel = rw(b, RAD_OP(b, head_i8 ? "quant_act_i8" : "quant_act_fp8",
                             RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("n", E),
                                        RAD_INT("group", RAD_SCALE_GROUP),
                                        RAD_STR("dtype", g.dtype)),
                             RAD_NOWEIGHTS),
                         {w.sel_h}, {w.selq, w.sels});
            op_head = w_dh.gemm(b, srows, g.n_vocab, E, g.dtype, {w.selq, w.sels}, {w.dlog});
        } else {
            op_head = rw(b, RAD_OP(b, "gemm_nt",
                            RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("N", g.n_vocab),
                                       RAD_INT("K", E), RAD_STR("dtype", g.dtype)),
                            RAD_WEIGHTS(w_tok)),
                         {w.sel_h}, {w.dlog});
        }
        if (topk.declare_argmax(b, g, srows, g.n_vocab, kTopR, g.dtype, sharded, false,
                                w.dlog, w.cand, w.unary, w.dpair, w.dgath, w.tokens) != RAD_OK) {
            if (sharded && !topk.op_merge) {
                fprintf(stderr, "radiance: gemma4: the sharded draft head needs `pair_argmax` on "
                                "the device, and no loaded kernel library serves it there\n");
                return RAD_E_UNSUPPORTED;
            }
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    /* HEAD_F32_LOGITS (Muse / DSpark BF16) */
    op_head = rw(b, RAD_OP(b, "logits_gemm",
                    RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("n_vocab", g.n_vocab),
                               RAD_INT("n_embd", E), RAD_STR("dtype", "bf16")),
                    RAD_WEIGHTS(w_head)),
                 {cfg.sample_from_anchor ? w.h.x : w.sel_h}, {w.dlog});
    if (!op_head) return RAD_E_INVAL;
    if (cfg.rank > 0) {
        op_sel = rw(b, RAD_OP(b, "dflash_markov_greedy_f32",
                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs), RAD_INT("steps", cfg.steps()),
                                  RAD_INT("rank", cfg.rank), RAD_INT("n_vocab", g.n_vocab_all),
                                  RAD_INT("anchor_stride", cfg.block), RAD_STR("dtype", "bf16")),
                       RAD_WEIGHTS(w_mk1, w_mk2)),
                    {w.dlog}, {w.best_score, w.best_token, w.tokens});
        return op_sel ? RAD_OK : RAD_E_INVAL;
    }
    op_dlogbf = cast_op(b, srows, g.n_vocab, "f32", "bf16", w.dlog, w.dlog_bf);
    if (!op_dlogbf) return RAD_E_INVAL;
    if (sharded) {
        op_dgath_lg = rw(b, RAD_OP(b, "all_gather",
                            RAD_PARAMS(RAD_INT("world_size", g.world),
                                       RAD_INT("numel", srows * g.n_vocab),
                                       RAD_STR("dtype", "bf16"), RAD_INT("row", g.n_vocab)),
                            RAD_NOWEIGHTS),
                         {w.dlog_bf}, {w.dlog_all});
        if (op_dgath_lg)
            op_tok_all = rw(b, RAD_OP(b, "row_topk",
                               RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("N", g.n_vocab_all),
                                          RAD_INT("R", 1), RAD_INT("vocab_off", 0),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                            {w.dlog_all}, {w.tokens, w.best_score});
    }
    return topk.declare_argmax(b, g, srows, g.n_vocab, sharded ? kTopR : 1, "bf16", sharded, false,
                               w.dlog_bf, w.cand, sharded ? w.unary : w.best_score, w.dpair,
                               w.dgath, w.tokens);
}

/* ------------------------------------------------------------------------------ context pass */

inline void Dflash1::context(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok;
    if (T <= 0) return;
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot = kvb ? kvb->slot_mapping : nullptr;
    const int64_t  E    = g.n_embd;
    const rad_buf  fc_in  = cfg.tap_norm ? w.srcn : w.src;
    const rad_buf  cn_buf = cfg.f32_stream ? w.cn : w.c;
    const rad_buf  ck_out = (cfg.f32_stream && cfg.qk_norm) ? w.ckn : w.ck;

    if (cfg.tap_norm)
        for (int64_t t = 0; t < cfg.n_taps; ++t)
            RAD_ISSUE_N(c, op_tapn[t], T, bcol(w.src, t * E, E, T), RAD_W(w_fcnorm[t]),
                        bcol(w.srcn, t * E, E, T));
    if (quant) {
        quant_issue(c, op_qsrc, T, fc_in, w.srcq, w.srcs);
        w_fc.issue(c, op_cfc, T, w.srcq, w.srcs, w.c);
    } else {
        w_fc.issue(c, op_cfc, T, fc_in, 0, w.c);
    }
    RAD_ISSUE_N(c, op_cnorm, T, brows(w.c, T), RAD_W(w_hnorm), brows(cn_buf, T));
    if (quant) quant_issue(c, op_qc, T, cn_buf, w.cq, w.cs);

    const rad_buf ctxn_buf = cfg.ctx_layer_norm ? w.ctxn : cn_buf;
    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int j = (int)l;
        if (cfg.ctx_layer_norm)
            RAD_ISSUE_N(c, op_ctxn[j], T, brows(cn_buf, T), RAD_W(w_anorm[j]),
                        brows(w.ctxn, T));
        if (quant) {
            w_k[j].issue(c, op_ck[j], T, w.cq, w.cs, w.ck);
            w_v[j].issue(c, op_cv[j], T, w.cq, w.cs, w.cv);
        } else {
            w_k[j].issue(c, op_ck[j], T, ctxn_buf, 0, w.ck);
            w_v[j].issue(c, op_cv[j], T, ctxn_buf, 0, w.cv);
        }
        if (cfg.qk_norm)
            RAD_ISSUE_N(c, op_cknorm[j], T * g.n_head_kv, brows(w.ck, T), RAD_W(w_kn[j]),
                        brows(ck_out, T));
        RAD_ISSUE_N(c, op_crope, T, brows(ck_out, T), praw(batch->positions, RAD_I32, T));
        const bool rep = cfg.kv_rep > 1;
        if (rep) {
            rep_kv(c, op_rep_ck, T, ck_out, w.ck4);
            rep_kv(c, op_rep_cv, T, w.cv, w.cv4);
        }
        RAD_ISSUE_N(c, op_cstore, T, brows(rep ? w.ck4 : ck_out, T),
                    brows(rep ? w.cv4 : w.cv, T), praw(slot, RAD_I32, T),
                    kv_cache(kv, first_layer + j));
    }
}

/* ------------------------------------------------------------------------------ query pass */

inline void Dflash1::step(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok;
    if (T <= 0) return;
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
    const int32_t* table = kvb ? kvb->block_table  : nullptr;
    const int32_t* used  = kvb ? kvb->seqused      : nullptr;
    const RadOperand pos = praw(batch->positions, RAD_I32, T);
    const rad_buf emb_dst = cfg.f32_stream ? w.h.x : w.x;
    const rad_buf q_out   = (cfg.f32_stream && cfg.qk_norm) ? w.qn : w.q;
    const rad_buf k_out   = (cfg.f32_stream && cfg.qk_norm) ? w.kn : w.k;
    const rad_buf at_in   = cfg.gate ? w.attng : w.attn.x;

    RAD_ISSUE_N(c, op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(w_tok),
                brows(emb_dst, T));
    if (op_embed_ar)
        RAD_ISSUE_N(c, op_embed_ar, T * g.n_embd, brows(emb_dst, T), RAD_NONE);
    if (cfg.f32_stream)
        RAD_ISSUE_N(c, op_widen, T, brows(w.h.x, T), brows(w.x, T));

    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int j = (int)l;
        const rad_op op_attn = cfg.full[j] ? op_attn_full : op_attn_swa;

        if (op_anq[j]) {
            norm_quant_issue(c, op_anq[j], T, l > 0 ? brows(w.h.x, T) : brows(w.x, T),
                             l > 0 ? brows(w.x, T) : RAD_NONE, w_anorm[j],
                             cfg.fused_norm_only || cfg.gate);
        } else {
            RAD_ISSUE_N(c, op_anorm[j], T, brows(w.x, T), RAD_W(w_anorm[j]), brows(w.h.x, T));
            if (quant) quant_issue(c, op_qh, T, w.h.x, w.h.q, w.h.s);
        }

        if (quant) {
            w_q[j].issue(c, op_qp[j], T, w.h.q, w.h.s, w.q);
            w_k[j].issue(c, op_kp[j], T, w.h.q, w.h.s, w.k);
            w_v[j].issue(c, op_vp[j], T, w.h.q, w.h.s, w.v);
        } else {
            w_q[j].issue(c, op_qp[j], T, w.h.x, 0, w.q);
            w_k[j].issue(c, op_kp[j], T, w.h.x, 0, w.k);
            w_v[j].issue(c, op_vp[j], T, w.h.x, 0, w.v);
        }
        if (cfg.qk_norm) {
            RAD_ISSUE_N(c, op_qn[j], T * g.n_head, brows(w.q, T), RAD_W(w_qn[j]), brows(q_out, T));
            RAD_ISSUE_N(c, op_kn[j], T * g.n_head_kv, brows(w.k, T), RAD_W(w_kn[j]),
                        brows(k_out, T));
        }
        RAD_ISSUE_N(c, op_qrope, T, brows(q_out, T), pos);
        RAD_ISSUE_N(c, op_krope, T, brows(k_out, T), pos);
        const bool rep = cfg.kv_rep > 1;
        if (rep) {
            rep_kv(c, op_rep_k, T, k_out, w.k4);
            rep_kv(c, op_rep_v, T, w.v, w.v4);
        }
        RAD_ISSUE_N(c, op_store, T, brows(rep ? w.k4 : k_out, T), brows(rep ? w.v4 : w.v, T),
                    praw(slot, RAD_I32, T), kv_cache(kv, first_layer + j));
        RAD_ISSUE_N(c, op_attn, batch->max_q_len, brows(q_out, T), kv_cache(kv, first_layer + j),
                    praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                    praw(used, RAD_I32, batch->n_seq), RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1), brows(w.attn.x, T));

        if (cfg.gate) {
            RAD_ISSUE_N(c, op_gp[j], T, brows(w.h.x, T), RAD_W(w_gate[j]), brows(w.gate, T));
            const rad_buf gb = op_sig ? w.gaten : w.gate;
            if (op_sig) RAD_ISSUE_N(c, op_sig, T, brows(w.gate, T), brows(w.gaten, T));
            const RadOperand heads = RAD_P_T2(rad_buf_ptr(c, w.attn.x), RAD_BF16,
                                              T * g.n_head, g.head_dim);
            const RadOperand gates = RAD_P_T2(rad_buf_ptr(c, gb), RAD_BF16,
                                              T * g.n_head, 1);
            const RadOperand gated = RAD_P_T2(rad_buf_ptr(c, w.attng), RAD_BF16,
                                              T * g.n_head, g.head_dim);
            RAD_ISSUE_N(c, op_gate_heads, T * g.n_head, heads, gates, RAD_NONE, gated);
        }
        if (quant) {
            quant_issue(c, op_qat, T, at_in, w.attn.q, w.attn.s);
            w_o[j].issue(c, op_op[j], T, w.attn.q, w.attn.s, w.h.x);
        } else {
            w_o[j].issue(c, op_op[j], T, at_in, 0, w.h.x);
        }
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h.x, T), RAD_NONE);

        if (op_fnq[j]) {
            norm_quant_issue(c, op_fnq[j], T, brows(w.h.x, T), brows(w.x, T), w_fnorm[j],
                             cfg.fused_norm_only);
        } else {
            if (cfg.f32_stream) {
                RAD_ISSUE_N(c, op_widen2, T, brows(w.h.x, T), brows(w.delta, T));
                RAD_ISSUE_N(c, op_add, T, brows(w.x, T), brows(w.delta, T), brows(w.x, T));
            } else {
                RAD_ISSUE_N(c, op_add, T, brows(w.x, T), brows(w.h.x, T), brows(w.x, T));
            }
            RAD_ISSUE_N(c, op_fnorm[j], T, brows(w.x, T), RAD_W(w_fnorm[j]), brows(w.h.x, T));
            if (quant) quant_issue(c, op_qh, T, w.h.x, w.h.q, w.h.s);
        }

        if (op_gug[j] && T <= gated_rows) {
            if (w_gu[j].f.mx)
                RAD_ISSUE_N(c, op_gug[j], T, brows(w.h.q, T), brows(w.h.s, T),
                            RAD_W(w_gu[j].w), RAD_W(w_gu[j].s), RAD_W(w_gu[j].f.ref),
                            brows(w.ffn.q, T), brows(w.ffn.s, T), RAD_NONE);
            else
                RAD_ISSUE_N(c, op_gug[j], T, brows(w.h.q, T), brows(w.h.s, T),
                            RAD_W(w_gu[j].w), RAD_W(w_gu[j].s),
                            brows(w.ffn.q, T), brows(w.ffn.s, T), RAD_NONE);
        } else {
            if (quant) w_gu[j].issue(c, op_gu[j], T, w.h.q, w.h.s, w.gate_up);
            else       w_gu[j].issue(c, op_gu[j], T, w.h.x, 0, w.gate_up);
            if (cfg.f32_stream)
                RAD_ISSUE_N(c, op_act, T, bcol(w.gate_up, 0, g.n_ff, T),
                            bcol(w.gate_up, g.n_ff, g.n_ff, T), brows(w.ffn.x, T));
            else
                RAD_ISSUE_N(c, op_act, T, brows(w.gate_up, T), brows(w.ffn.x, T));
            if (quant) quant_issue(c, op_qff, T, w.ffn.x, w.ffn.q, w.ffn.s);
        }
        if (quant) w_dn[j].issue(c, op_dn[j], T, w.ffn.q, w.ffn.s, w.h.x);
        else       w_dn[j].issue(c, op_dn[j], T, w.ffn.x, 0, w.h.x);
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h.x, T), RAD_NONE);

        if (cfg.f32_stream) {
            RAD_ISSUE_N(c, op_widen2, T, brows(w.h.x, T), brows(w.delta, T));
            RAD_ISSUE_N(c, op_add, T, brows(w.x, T), brows(w.delta, T), brows(w.x, T));
        } else if (!cfg.fused_norm_only && (l + 1 == g.n_layer || !op_anq[j + 1])) {
            RAD_ISSUE_N(c, op_add, T, brows(w.x, T), brows(w.h.x, T), brows(w.x, T));
        }
    }

    if (cfg.fused_norm_only)
        norm_quant_issue(c, op_outnorm, T, brows(w.h.x, T), brows(w.x, T), w_norm, true);
    else
        RAD_ISSUE_N(c, op_outnorm, T, brows(w.x, T), RAD_W(w_norm), brows(w.h.x, T));

    const int64_t S = batch->n_out;
    if (S <= 0) return;

    if (cfg.head == HEAD_Q2_MARKOV) {
        RAD_ISSUE_N(c, op_gather, S, RAD_B(w.h.x), praw(batch->out_ids, RAD_I32, S),
                    brows(w.sel_h, S));
        dhead.step_logits(c, S, w.sel_h, w.dq, w.ds, w.dsum, w.dlog);
        dhead.step_topk_rerank_merge(c, S, w.sel_h, w.dlog, w.cand, w.unary, w.dpair, w.dgath);
        RAD_ISSUE_N(c, op_sel, batch->n_seq, brows(w.cand, S), brows(w.unary, S), RAD_NONE,
                    praw(batch->token_ids, RAD_I32, T), RAD_W(w_mk1), RAD_W(w_mk2),
                    brows(w.tokens, batch->n_seq));
        return;
    }

    if (cfg.head == HEAD_ARGMAX_Q8) {
        RAD_ISSUE_N(c, op_gather, S, RAD_B(w.h.x), praw(batch->out_ids, RAD_I32, S),
                    brows(w.sel_h, S));
        if (q_head) {
            if (w_dh.i8)
                RAD_ISSUE_N(c, op_qsel, S, brows(w.sel_h, S), brows(w.selq, S), brows(w.sels, S),
                            RAD_NONE);
            else
                RAD_ISSUE_N(c, op_qsel, S, brows(w.sel_h, S), brows(w.selq, S), brows(w.sels, S));
            w_dh.issue(c, op_head, S, w.selq, w.sels, w.dlog);
        } else {
            RAD_ISSUE_N(c, op_head, S, brows(w.sel_h, S), RAD_W(w_tok), brows(w.dlog, S));
        }
        topk.step_argmax(c, S, w.dlog, w.cand, w.unary, w.dpair, w.dgath, w.tokens);
        return;
    }

    /* HEAD_F32_LOGITS */
    if (!cfg.sample_from_anchor) {
        RAD_ISSUE_N(c, op_gather, S, brows(w.h.x, T), praw(batch->out_ids, RAD_I32, S),
                    brows(w.sel_h, S));
        RAD_ISSUE_N(c, op_head, S, brows(w.sel_h, S), RAD_W(w_head), brows(w.dlog, S));
    } else {
        RAD_ISSUE_N(c, op_head, S, brows(w.h.x, S), RAD_W(w_head), brows(w.dlog, S));
    }
    if (cfg.rank > 0) {
        RAD_ISSUE_N(c, op_sel, batch->n_seq, brows(w.dlog, S), praw(batch->token_ids, RAD_I32, T),
                    RAD_W(w_mk1), RAD_W(w_mk2), brows(w.best_score, batch->n_seq),
                    brows(w.best_token, batch->n_seq), brows(w.tokens, batch->n_seq));
    } else if (sharded) {
        RAD_ISSUE_N(c, op_dlogbf, S, brows(w.dlog, S), brows(w.dlog_bf, S));
        if (op_tok_all) {
            RAD_ISSUE_N(c, op_dgath_lg, S * g.n_vocab, brows(w.dlog_bf, S), brows(w.dlog_all, S));
            RAD_ISSUE_N(c, op_tok_all, S, brows(w.dlog_all, S), brows(w.tokens, S),
                        brows(w.best_score, S));
            return;
        }
        topk.step_argmax(c, S, w.dlog_bf, w.cand, w.unary, w.dpair, w.dgath, w.tokens);
    } else {
        RAD_ISSUE_N(c, op_dlogbf, S, brows(w.dlog, S), brows(w.dlog_bf, S));
        topk.step_argmax(c, S, w.dlog_bf, w.cand, w.best_score, w.dpair, w.dgath, w.tokens);
    }
}

/* ================================================================== Gemma 4 helpers */

inline int Dflash1::taps(const RadModelMeta* meta, const RadBuildCtx* ctx, int64_t n_layer,
                         int* out, int max) {
    if (!rad_ctx_draft_head(ctx)) return 0;
    const int kind = dflash_kind(meta);
    if (kind == 0) return 0;
    if (kind == 2) {
        fprintf(stderr, "radiance: gemma4: the container carries a DFlash2 drafter; this plugin "
                        "serves the DFlash (v1) block z-lab publishes for Gemma 4\n");
        return RAD_E_UNSUPPORTED;
    }
    const char* ids = rad_meta_gets(meta, "draft.dflash_config.target_layer_ids", nullptr);
    if (!ids) ids = rad_meta_gets(meta, "draft.target_layer_ids", nullptr);
    const int n = parse_layer_ids(ids, n_layer, out, max);
    if (n <= 0) {
        fprintf(stderr, "radiance: gemma4: the drafter names no trunk layer this model has; it is "
                        "paired with a different target\n");
        return RAD_E_UNSUPPORTED;
    }
    return n;
}

inline int Dflash1::declare_drafter(RadBuilder* b, const RadModelMeta* meta,
                                    const RadBuildCtx* ctx, Names& nm, const Geom& trunk,
                                    const Trunk& t, Dflash1* df, rad_kvgroup* kv_out) {
    Geom dg{};
    RAD_ARCH_TRY(drafter_geom(dg, trunk, meta, "gemma4 DFlash"));
    if (rad_meta_geti(meta, "draft.hidden_size", dg.n_embd) != dg.n_embd) {
        fprintf(stderr, "radiance: gemma4: the drafter is %lld wide and the target %lld; it reads "
                        "the target's embedding and head, so it is not this target's drafter\n",
                (long long)rad_meta_geti(meta, "draft.hidden_size", 0), (long long)dg.n_embd);
        return RAD_E_UNSUPPORTED;
    }

    Config dc{};
    dc.n_taps      = t.n_taps;
    dc.escale      = t.escale;
    dc.head        = HEAD_ARGMAX_Q8;
    dc.name_prefix = "dflash";
    const long long trained = dflash_block(meta);
    if (trained < 2) {
        fprintf(stderr, "radiance: gemma4: the DFlash checkpoint states no block_size\n");
        return RAD_E_FORMAT;
    }
    if ((long long)ctx->max_spec + 1 != trained) {
        fprintf(stderr, "radiance: gemma4: the DFlash drafter was trained at block_size %lld, "
                        "which is %lld draft tokens, and this serve asks for %d. A block-diffusion "
                        "drafter denoises a fixed number of mask positions; run it at "
                        "--num-speculative-tokens %lld (or `auto`).\n",
                trained, trained - 1, ctx->max_spec, trained - 1);
        return RAD_E_UNSUPPORTED;
    }
    dc.block = trained;
    if (dg.n_layer > MAX_LAYERS) {
        fprintf(stderr, "radiance: gemma4: the DFlash drafter has %lld layers; this block carries "
                        "at most %d\n", (long long)dg.n_layer, MAX_LAYERS);
        return RAD_E_UNSUPPORTED;
    }
    {
        std::vector<int> full;
        const char* lt = rad_meta_gets(meta, "draft.layer_types", nullptr);
        if (lt) {
            RAD_ARCH_TRY(parse_layer_kinds("gemma4", lt, {"full_attention"}, "sliding_attention",
                                           &full));
            if ((int64_t)full.size() != dg.n_layer) {
                fprintf(stderr, "radiance: gemma4: the drafter's layer_types names %zu layers and "
                                "it has %lld\n", full.size(), (long long)dg.n_layer);
                return RAD_E_INVAL;
            }
        } else {
            full.assign((size_t)dg.n_layer, 1);
        }
        bool any_swa = false;
        for (int64_t l = 0; l < dg.n_layer; ++l) {
            dc.full[l] = full[(size_t)l];
            any_swa = any_swa || !full[(size_t)l];
        }
        if (any_swa) {
            dc.window = rad_meta_geti(meta, "draft.dflash_config.swa_window_size",
                                      rad_meta_geti(meta, "draft.sliding_window", 0));
            if (!rad_meta_geti(meta, "draft.use_sliding_window", 1) || dc.window <= 0) {
                fprintf(stderr, "radiance: gemma4: the drafter names sliding layers and no "
                                "window\n");
                return RAD_E_INVAL;
            }
            dc.causal = rad_meta_geti(meta, "draft.dflash_config.causal",
                                      rad_meta_geti(meta, "draft.is_causal", 1)) != 0 ? 1 : 0;
        }
    }
    if (!head_sharded(dg) && dg.world > 1) {
        fprintf(stderr, "radiance: gemma4: the vocabulary (%lld) does not split evenly into whole "
                        "16-row blocks over %d ranks, which the drafter's sharded head needs\n",
                (long long)dg.n_vocab_all, dg.world);
        return RAD_E_UNSUPPORTED;
    }

    dc.kv_rep = kv_rep_for(dg);
    if (dc.kv_rep > 1 && rad_op_declared(b, "attn_paged_qrow")) {
        Geom pg = dg;
        pg.kv_dtype = rad_dtype_name(rad_kv_cache_dtype(ctx, RAD_BF16));
        if (qrow_serves(b, pg, dc)) {
            dc.kv_rep = 1;
            dc.qrow   = true;
        }
    }
    {
        Geom cg = dg;
        cg.n_head_kv     *= dc.kv_rep;
        cg.n_head_kv_all *= dc.kv_rep;
        RAD_ARCH_TRY(drafter_kv_group(b, nm, ctx, cg, 0, t.base_layer, kv_out));
        dg.kv_dtype = cg.kv_dtype;
    }

    RAD_ARCH_TRY(df->declare_core(b, nm, dg, dc, t.base_layer, *kv_out, t.w_tok, "draft",
                                  0, t.tok_src, nullptr, nullptr, t.src));

    RAD_ARCH_TRY(dflash_decl_drafter(b, "dflash", ctx->max_spec, dc.block, df->w.tokens,
                                     dc.steps(), 0,
                                     (int32_t)rad_meta_geti(meta, "draft.dflash_config.mask_token_id",
                                                            rad_meta_geti(meta, "draft.mask_token_id", -1)),
                                     "radiance: gemma4"));

    int nfull = 0;
    for (int64_t l = 0; l < dg.n_layer; ++l) nfull += dc.full[l];
    rad_note(b, "the DFlash drafter is declared: %lld layers at absolute %d..%d (%d full, %lld "
                "sliding over %lld, %s), %lld heads / %lld kv x %lld, ffn %lld, reading the "
                "trunk at %lld tap(s); linears %s. One forward over %lld rows proposes %lld "
                "tokens; the head is %s, argmax %s",
             (long long)dg.n_layer, t.base_layer, t.base_layer + (int)dg.n_layer - 1, nfull,
             (long long)(dg.n_layer - nfull), (long long)dc.window,
             dc.causal ? "causal" : "non-causal", (long long)dg.n_head,
             (long long)dg.n_head_kv, (long long)dg.head_dim, (long long)dg.n_ff,
             (long long)t.n_taps,
             df->i8 ? "int8 (w8a8, an int8 activation per row)" : "on the E4M3 grid (fp8a8 / mxfp4a8)",
             (long long)dc.block, (long long)dc.steps(),
             !df->q_head ? "the target's tied bf16 table"
             : df->w_dh.i8 ? "the container's int8 copy of the target's table (dflash.draft_head)"
                           : "the container's block-fp8 copy of the target's table (dflash.draft_head)",
             head_sharded(dg) ? "per vocab shard, merged" : "over the whole vocabulary");
    return RAD_OK;
}

/* ================================================================== Muse / DSpark BF16 helpers */

struct MuseTaps {
    enum { MAX_TAPS = Dflash1::MAX_TAPS };

    int     n = 0;
    int     layer[MAX_TAPS] = {};
    rad_buf src = 0;
    rad_op  op  = 0;

    int read(const RadModelMeta* meta, int64_t n_layer) {
        n = 0;
        const char* ids = rad_meta_gets(meta, "draft.target_layer_ids", nullptr);
        if (!ids) ids = rad_meta_gets(meta, "draft.dflash_config.target_layer_ids", nullptr);
        if (!ids) ids = rad_meta_gets(meta, "draft.gguf_target_layers", nullptr);
        n = parse_layer_ids(ids, n_layer, layer, MAX_TAPS);
        return n;
    }

    int declare(RadBuilder* b, Names& nm, const Geom& g, int64_t rows, rad_buf residual,
                uint32_t res_dtype, uint32_t dst_dtype = RAD_BF16,
                int kind = RAD_BUF_TRANSIENT) {
        if (n <= 0) return RAD_OK;
        src = decl_b(b, nm.f("draft_src"), dst_dtype, {rows, (int64_t)n * g.n_embd}, kind);
        if (!src) return RAD_E_INVAL;
        op = cast_op(b, rows, g.n_embd, rad_dtype_name(res_dtype), rad_dtype_name(dst_dtype),
                     residual, src);
        return op ? RAD_OK : RAD_E_INVAL;
    }

    void step(RadCtx* c, rad_buf residual, int64_t rows, int64_t l, int64_t n_embd) const {
        if (!op) return;
        for (int t = 0; t < n; ++t)
            if (layer[t] == l)
                RAD_ISSUE(c, op, brows(residual, rows),
                          bcol(src, (int64_t)t * n_embd, n_embd, rows));
    }
};

using Dspark     = Dflash1;
using MuseDflash = Dflash1;
using DsparkBF16 = Dflash1;
using DsparkTaps = MuseTaps;

inline int declare_muse_dflash_impl(Dflash1* ds, Dflash1::Wire* w, rad_kvgroup* kv,
                                    RadBuilder* b, Names& nm, const RadModelMeta* meta,
                                    const RadBuildCtx* ctx, const Geom& target,
                                    const MuseTaps& taps, int base_layer, rad_weight tok_embd,
                                    rad_weight head_w, const char* ck_head, bool is_dspark) {
    Geom dg{};
    RAD_ARCH_TRY(drafter_geom(dg, target, meta, is_dspark ? "DSpark" : "DFlash"));
    const int64_t want_embd = rad_meta_geti(meta, "draft.hidden_size",
                                            rad_meta_geti(meta, "draft.dflash_config.hidden_size",
                                                          dg.n_embd));
    if (want_embd != dg.n_embd) {
        fprintf(stderr, "radiance: the drafter reads a %lld-wide trunk and this target is %lld "
                        "wide; they are not the same model\n", (long long)want_embd,
                (long long)dg.n_embd);
        return RAD_E_UNSUPPORTED;
    }

    Dflash1::Config c{};
    c.n_taps             = taps.n;
    c.rank               = rad_meta_geti(meta, "draft.markov_rank", 0);
    c.causal             = rad_meta_geti(meta, "draft.is_causal", 0) ? 1 : 0;
    c.tap_norm           = rad_meta_geti(meta, "draft.fc_norm", 0) ? 1 : 0;
    c.qk_norm            = rad_meta_geti(meta, "draft.qk_norm", is_dspark ? 0 : 1) ? 1 : 0;
    c.gate               = rad_meta_geti(meta, "draft.headwise_attn_output_gate", 0) ? 1 : 0;
    c.sample_from_anchor = is_dspark;
    c.anchor_window      = is_dspark;
    c.encoder_prefix     = !is_dspark;
    c.f32_stream         = true;
    c.head               = Dflash1::HEAD_F32_LOGITS;
    c.name_prefix        = "dspark";

    const char* act = rad_meta_gets(meta, "draft.hidden_act", "silu");
    c.act = (!std::strcmp(act, "gelu") || !std::strcmp(act, "none")) ? "gelu"
            : (!std::strcmp(act, "silu")) ? "silu" : nullptr;
    if (!c.act) {
        fprintf(stderr, "radiance: the drafter's feed-forward is '%s'; this block runs exact-erf "
                        "gelu or silu\n", act);
        return RAD_E_UNSUPPORTED;
    }
    const char* gate_mode = rad_meta_gets(meta, "draft.gate_attn_act_mode", "sigmoid");
    if (c.gate && std::strcmp(gate_mode, "sigmoid")) {
        fprintf(stderr, "radiance: the drafter gates its attention output with '%s'; this block "
                        "applies a sigmoid\n", gate_mode);
        return RAD_E_UNSUPPORTED;
    }
    if (!rad_meta_geti(meta, "draft.sample_from_anchor", 1)) {
        fprintf(stderr, "radiance: the drafter declares sample_from_anchor false, whose bonus "
                        "anchor slot this block has no rows for\n");
        return RAD_E_UNSUPPORTED;
    }
    if (is_dspark) {
        if (c.rank <= 0 || c.rank % 32 || c.rank > 512) {
            fprintf(stderr, "radiance: the drafter's Markov head has rank %lld\n",
                    (long long)c.rank);
            return RAD_E_UNSUPPORTED;
        }
    } else if (c.rank < 0 || c.rank > 512 || (c.rank > 0 && c.rank % 32)) {
        fprintf(stderr, "radiance: the drafter's Markov head has rank %lld\n", (long long)c.rank);
        return RAD_E_UNSUPPORTED;
    }

    const int64_t trained = rad_meta_geti(meta, "draft.block_size", 0);
    if (trained < 2) {
        fprintf(stderr, "radiance: this drafter declares no draft.block_size\n");
        return RAD_E_FORMAT;
    }
    c.block = trained;
    if ((long long)ctx->max_spec != c.steps()) {
        fprintf(stderr, "radiance: the drafter denoises %lld draft token(s) and this serve asks "
                        "for %d; run it at %lld.\n",
                (long long)c.steps(), ctx->max_spec, (long long)c.steps());
        return RAD_E_UNSUPPORTED;
    }

    int64_t window = 0;
    if (is_dspark) {
        if (rad_meta_geti(meta, "draft.use_sliding_window", 0))
            window = rad_meta_geti(meta, "draft.sliding_window", 0);
    } else {
        const int64_t sw = rad_meta_geti(meta, "draft.sliding_window",
                                         rad_meta_geti(meta, "draft.dflash_config.swa_window_size",
                                                       0));
        if (rad_meta_geti(meta, "draft.use_sliding_window", sw > 0 ? 1 : 0))
            window = sw;
    }
    if (window < 0 || (window && window < c.block)) {
        fprintf(stderr, "radiance: the drafter's %lld-token window does not cover its %lld-token "
                        "block\n", (long long)window, (long long)c.block);
        return RAD_E_UNSUPPORTED;
    }
    if (window > 0 && window == INT64_MAX) return RAD_E_INVAL;
    c.window = (is_dspark && window > 0) ? window + 1 : window;

    const double prf = rad_meta_getf(meta, "draft.partial_rotary_factor",
                                     rad_meta_getf(meta,
                                         "draft.rope_parameters.partial_rotary_factor", 1.0));
    const double rot = (double)dg.head_dim * prf;
    if ((!(prf > 0.0) && prf != 0.0) || std::floor(rot) != rot ||
        (int64_t)rot % 2 || rot > (double)dg.head_dim) {
        fprintf(stderr, "radiance: the drafter's partial_rotary_factor %g is invalid\n", prf);
        return RAD_E_INVAL;
    }
    c.rot = (int64_t)rot ? (int64_t)rot : dg.head_dim;

    RAD_ARCH_TRY(drafter_kv_group(b, nm, ctx, dg, c.window, base_layer, kv));

    const int64_t qd = dg.n_head * dg.head_dim, kvd = dg.n_head_kv * dg.head_dim;
    int64_t qr = dg.max_seqs * c.block;
    if (qr > dg.max_tok) qr = dg.max_tok;
    const int64_t sr = dg.max_seqs * c.steps();
    Dflash1::Wire& dw = *w;
    dw.src = taps.src;
    if (c.tap_norm)
        dw.srcn = decl_b(b, nm.f("ds_srcn"), RAD_BF16, {dg.max_tok, c.n_taps * dg.n_embd});
    dw.c  = decl_b(b, nm.f("ds_c"),  RAD_BF16, {dg.max_tok, dg.n_embd});
    dw.cn = decl_b(b, nm.f("ds_cn"), RAD_BF16, {dg.max_tok, dg.n_embd});
    dw.ck = decl_b(b, nm.f("ds_ck"), RAD_BF16, {dg.max_tok, kvd});
    dw.cv = decl_b(b, nm.f("ds_cv"), RAD_BF16, {dg.max_tok, kvd});
    if (c.qk_norm) dw.ckn = decl_b(b, nm.f("ds_ckn"), RAD_BF16, {dg.max_tok, kvd});
    dw.x     = decl_b(b, nm.f("ds_x"),     RAD_F32,  {qr, dg.n_embd});
    dw.delta = decl_b(b, nm.f("ds_delta"), RAD_F32,  {qr, dg.n_embd});
    dw.h.x   = decl_b(b, nm.f("ds_h"),     RAD_BF16, {qr, dg.n_embd});
    dw.q     = decl_b(b, nm.f("ds_q"),     RAD_BF16, {qr, qd});
    dw.k     = decl_b(b, nm.f("ds_k"),     RAD_BF16, {qr, kvd});
    dw.v     = decl_b(b, nm.f("ds_v"),     RAD_BF16, {qr, kvd});
    if (c.qk_norm) {
        dw.qn = decl_b(b, nm.f("ds_qn"), RAD_BF16, {qr, qd});
        dw.kn = decl_b(b, nm.f("ds_kn"), RAD_BF16, {qr, kvd});
    }
    dw.gate   = decl_b(b, nm.f("ds_gate"), RAD_BF16, {qr, dg.n_head});
    dw.attn.x = decl_b(b, nm.f("ds_attn"), RAD_BF16, {qr, qd});
    if (c.gate) {
        dw.gaten = decl_b(b, nm.f("ds_gaten"), RAD_BF16, {qr, dg.n_head});
        dw.attng = decl_b(b, nm.f("ds_attng"), RAD_BF16, {qr, qd});
    }
    dw.gate_up = decl_b(b, nm.f("ds_gate_up"), RAD_BF16, {qr, 2 * dg.n_ff});
    dw.ffn.x   = decl_b(b, nm.f("ds_ff"),      RAD_BF16, {qr, dg.n_ff});
    if (!is_dspark) {
        dw.srcq   = decl_b(b, nm.f("ds_srcq"), RAD_F8E4M3, {dg.max_tok, c.n_taps * dg.n_embd});
        dw.srcs   = decl_b(b, nm.f("ds_srcs"), RAD_F32,
                           {dg.max_tok, scale_groups(c.n_taps * dg.n_embd)});
        dw.cq     = decl_b(b, nm.f("ds_cnq"),  RAD_F8E4M3, {dg.max_tok, dg.n_embd});
        dw.cs     = decl_b(b, nm.f("ds_cns"),  RAD_F32, {dg.max_tok, scale_groups(dg.n_embd)});
        dw.h.q    = decl_b(b, nm.f("ds_hq"),   RAD_F8E4M3, {qr, dg.n_embd});
        dw.h.s    = decl_b(b, nm.f("ds_hs"),   RAD_F32, {qr, scale_groups(dg.n_embd)});
        dw.attn.q = decl_b(b, nm.f("ds_atq"),  RAD_F8E4M3, {qr, qd});
        dw.attn.s = decl_b(b, nm.f("ds_ats"),  RAD_F32, {qr, scale_groups(qd)});
        dw.ffn.q  = decl_b(b, nm.f("ds_ffq"),  RAD_F8E4M3, {qr, dg.n_ff});
        dw.ffn.s  = decl_b(b, nm.f("ds_ffs"),  RAD_F32, {qr, scale_groups(dg.n_ff)});
    }
    if (!c.sample_from_anchor)
        dw.sel_h = decl_b(b, nm.f("ds_hg"), RAD_BF16, {sr, dg.n_embd});
    dw.dlog = decl_b(b, nm.f("ds_dlog"), RAD_F32, {sr, dg.n_vocab});
    const bool sharded = !is_dspark && vocab_head_sharded(dg);
    const int64_t kR = sharded ? Dflash1::kTopR : 1;
    if (sharded) {
        dw.cand  = decl_b(b, nm.f("ds_cand"),  RAD_I32, {sr, kR});
        dw.unary = decl_b(b, nm.f("ds_unary"), RAD_F32, {sr, kR});
        dw.dpair = decl_b(b, nm.f("ds_dpair"), RAD_F32, {sr, kR, 2});
        dw.dgath = decl_b(b, nm.f("ds_dgath"), RAD_F32, {sr, (int64_t)dg.world * kR, 2});
    }
    if (c.rank <= 0) {
        dw.dlog_bf = decl_b(b, nm.f("ds_dlog_bf"), RAD_BF16, {sr, dg.n_vocab});
        if (sharded)
            dw.dlog_all = decl_b(b, nm.f("ds_dlog_all"), RAD_BF16, {sr, dg.n_vocab_all});
    }
    const int64_t n_tiles = (dg.n_vocab_all + 63) / 64;
    dw.best_score = c.rank > 0
                        ? decl_b(b, nm.f("ds_markov_score"), RAD_F32, {dg.max_seqs, n_tiles})
                        : decl_b(b, nm.f("ds_markov_score"), RAD_F32, {sr, 1});
    dw.best_token = decl_b(b, nm.f("ds_markov_token"), RAD_I32, {dg.max_seqs, n_tiles});
    dw.tokens = c.rank > 0
                    ? decl_b(b, nm.f("ds_tokens"), RAD_I32, {dg.max_seqs, c.steps()})
                    : decl_b(b, nm.f("ds_tokens"), RAD_I32, {sr, 1});

    RAD_ARCH_TRY(ds->declare_core(b, nm, dg, c, base_layer, *kv, tok_embd, "draft",
                                  head_w, ck_head, nullptr, &dw, dw.src));
    if (!is_dspark)
        fprintf(stderr, "I speculation: 'muse_dflash' %s its gate_up|silu|quant fold (%lld row(s))\n",
                ds->gated_rows ? "fuses" : "does not fuse", (long long)ds->gated_rows);

    RAD_ARCH_TRY(dflash_decl_drafter(
        b, is_dspark ? "dspark" : "muse_dflash", ctx->max_spec, c.block, dw.tokens, c.steps(),
        c.window, (int32_t)dflash_meta_geti(meta, "mask_token_id", -1, true), "radiance"));
    if (!is_dspark && c.block > 4) {
        ds->block_lo = 4;
        RAD_ARCH_TRY(rad_drafter_short_block(b, ds->block_lo));
    }

    rad_note(b, "%s drafter: %lld layers at absolute %d..%d, %lld heads / %lld kv x %lld, "
                "ffn %lld, %s attention (window %lld), %lld of %lld rotary dims, %s, %s, "
                "%d tap(s); %lld row(s) -> %lld draft(s)",
             is_dspark ? "DSpark" : "Muse Glimmer",
             (long long)dg.n_layer, base_layer, base_layer + (int)dg.n_layer - 1,
             (long long)dg.n_head, (long long)dg.n_head_kv, (long long)dg.head_dim,
             (long long)dg.n_ff, c.causal ? "causal" : "non-causal", (long long)c.window,
             (long long)c.rot, (long long)dg.head_dim, c.act,
             c.gate ? "sigmoid gate" : "no gate", (int)c.n_taps, (long long)c.block,
             (long long)c.steps());
    return RAD_OK;
}

inline int declare_muse_dflash(MuseDflash* ds, MuseDflash::Wire* w, rad_kvgroup* kv, RadBuilder* b,
                               Names& nm, const RadModelMeta* meta, const RadBuildCtx* ctx,
                               const Geom& target, const MuseTaps& taps, int base_layer,
                               rad_weight tok_embd, rad_weight head_w) {
    return declare_muse_dflash_impl(ds, w, kv, b, nm, meta, ctx, target, taps, base_layer,
                                    tok_embd, head_w, nullptr, false);
}

inline int declare_dspark(DsparkBF16* ds, DsparkBF16::Wire* w, rad_kvgroup* kv, RadBuilder* b,
                          Names& nm, const RadModelMeta* meta, const RadBuildCtx* ctx,
                          const Geom& target, const DsparkTaps& taps, int base_layer,
                          rad_weight tok_embd, const char* ck_head) {
    return declare_muse_dflash_impl(ds, w, kv, b, nm, meta, ctx, target, taps, base_layer,
                                    tok_embd, 0, ck_head, true);
}

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_DFLASH1_H */
