/* rad_block_attn_q.h -- plain GQA attention over LinearQ projections.
 *
 *   rmsnorm -> quant_act_fp8 -> fused q|k|v gemm_nt_q -> rope -> kv_store -> attn_paged
 *   -> quant_act_fp8 -> o gemm_nt_q -> [all_reduce] -> residual add
 *
 * rad_block_attn_gated_q.h without its two family-specific features:
 *
 *   - Optional per-head q/k norm (Src::q_norm/k_norm), absent by default.
 *     The plain path has no per-head q/k norm. Qwen3.5 norms each head before rotating; LLaMA and MiniCPM5 rotate
 *     the GEMM output directly.
 *   - No output gate. The attention output goes straight into the out-projection.
 *
 * `rotary_dim` 0 is attention without positions (NoPE, Nemotron-H's attention layers): no `rope`
 * is declared, and position reaches the model through its recurrent layers alone.
 *
 * That allows a fused q|k|v, which the gated block cannot have (its query projection is [q|gate]
 * interleaved per head). The three weights concatenate along dim 0 into one
 * [q_dim + 2*kv_dim, n_embd], and `rope` takes that row as is: q heads, then k heads, v untouched
 * (docs/OPS.md). One GEMM, one rope and one quantise.
 *
 * `row_parts` is required: a tensor-parallel rank owns a slice of each of the three projections,
 * not a contiguous slice of the stack. LinearQ checks that each part is a whole number of
 * 128-row scale blocks.
 *
 * The fused front op, the KV dtype and the fold flags are documented in rad_linear.h and
 * rad_block_attn_gated_q.h.
 */
#ifndef RAD_BLOCK_ATTN_Q_H
#define RAD_BLOCK_ATTN_Q_H

#include "rad_linear.h"

namespace rad {
namespace arch {

struct AttnQ {
    struct Wire {
        rad_buf x    = 0;   /* [max_tok, n_embd]                   the residual stream */
        ActQ  h{};          /* [max_tok, n_embd]                   normed input, then the o output */
        rad_buf qkv  = 0;   /* [max_tok, q_dim + 2*kv_dim]         fused projection (0: split q/k/v) */
        rad_buf k    = 0;   /* [max_tok, kv_dim]                   keys (split QKV or head norms) */
        rad_buf v    = 0;   /* [max_tok, kv_dim]                   values (split QKV only) */
        rad_buf q    = 0;   /* [max_tok, q_dim]                    the query, CONTIGUOUS */
        ActQ  attn{};       /* [max_tok, q_dim]                    attention output */
    };

    /* Checkpoint tensor names; the declaration is the same whether they hold block fp8 or a dense
     * tensor the recipe quantises. */
    struct Src {
        const char* norm   = nullptr;
        const char* q      = nullptr;
        const char* q_bias = nullptr; /* optional projection biases (split_qkv for q/k/v) */
        const char* k      = nullptr;
        const char* k_bias = nullptr;
        const char* v      = nullptr;
        const char* v_bias = nullptr;
        const char* o      = nullptr;
        const char* o_bias = nullptr;
        const char* q_norm = nullptr; /* both gains, or neither; Qwen3-style head norms */
        const char* k_norm = nullptr;
        const char* sink   = nullptr; /* optional learned per-head softmax offset */
        int64_t     window = 0;       /* sliding window width; 0 for full attention */
        bool        qkr_i8 = false;   /* allow fused qkv_norm_rope_kv_store on i8 KV cache */
    };

    Geom        g{};
    Wire        w{};
    int         layer = 0;
    rad_kvgroup kv    = 0;
    int64_t     n_rot = 0;
    /* The rotation pairs halves (NeoX, HF's rotate_half), as LLaMA derivatives ship. Stated
     * explicitly: GPT-J's adjacent pairs would pass every per-op check too. */
    const char* mode  = "neox";

    rad_weight w_norm = 0, w_sink = 0;
    rad_weight w_q_bias = 0, w_k_bias = 0, w_v_bias = 0, w_o_bias = 0;
    LinearQ  qkv{}, q{}, k{}, v{}, o{};
    NormQuant nq_h{};
    QuantAct     q_attn{};
    rad_op     op_q_bias = 0, op_k_bias = 0, op_v_bias = 0, op_o_bias = 0;
    rad_op     op_rope = 0, op_qlift = 0, op_attn = 0, op_kv_store = 0;
    rad_op     op_ar = 0, op_add = 0;
    bool       ar_out = false;
    int        ar_out_take = kArOutNorm;
    bool       split_qkv = false;
    bool       head_norms = false;
    rad_weight w_q_norm = 0, w_k_norm = 0;
    rad_op op_klift = 0, op_q_norm = 0, op_k_norm = 0, op_rope_q = 0, op_rope_k = 0;
    rad_op op_qkr_store = 0;
    int64_t qkr_rows = 0;

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup group,
                 int64_t rotary_dim, const Wire& wire, const Src& src,
                 bool fold = false, bool add_out = true,
                 int ar_in = kArNone, bool ar_out_ = false);
    void step(RadCtx* c, const RadBatch* batch, int kv_layer = -1) const;
};

inline int AttnQ::declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup group,
                            int64_t rotary_dim, const Wire& wire, const Src& src,
                            bool fold, bool add_out, int ar_in, bool ar_out_) {
    g = geom; w = wire; layer = l;
    ar_out = ar_out_; kv = group; n_rot = rotary_dim;
    if (!w.h.cq() && !w.h.cs() && ar_out && ar_out_take == kArOutNorm) ar_out_take = kArOutExact;

    const int64_t q_dim  = g.q_dim();
    const int64_t kv_dim = g.kv_dim();

    if (n_rot < 0 || n_rot > g.head_dim || (n_rot & 1)) {
        fprintf(stderr, "radiance: rotary_dim %lld is not an even width inside head_dim %lld\n",
                (long long)n_rot, (long long)g.head_dim);
        return RAD_E_INVAL;
    }

    /* Above the KV head count geom_from replicates KV heads (rad_arch.h): each of the fused row's
     * three parts takes its own span (as gemma4's q|k|v does), q this rank's heads and k and v the
     * shared head at `kv_off`, where the even shard would hand a rank part of a head. A smaller
     * attention world (Geom::attn_world) is not served here. */
    const bool kv_repl = g.world > g.n_head_kv_all;
    if (kv_repl && g.attn_world != g.world) {
        fprintf(stderr, "radiance: %s replicates KV heads but declares no attention-zero ranks; "
                        "world_size = %d must be a multiple of n_head_kv = %lld.\n", __func__,
                g.world, (long long)g.n_head_kv_all);
        return RAD_E_UNSUPPORTED;
    }

    split_qkv = (w.qkv == 0 && w.v != 0);
    if (split_qkv && g.world > g.n_head_kv_all) {
        fprintf(stderr, "radiance: AttnQ (split QKV) cannot serve world_size = %d with "
                        "n_head_kv = %lld\n", g.world, (long long)g.n_head_kv_all);
        return RAD_E_UNSUPPORTED;
    }

    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l), src.norm));
    w_norm = decl_w(b, nm.f("blk.%d.attn_norm.weight", l), RAD_F32, {g.n_embd},
                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    if (src.sink) {
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_sinks", l), src.sink));
        w_sink = decl_w(b, nm.f("blk.%d.attn_sinks", l), RAD_F32, {g.n_head},
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp_layer(l));
        if (!w_sink) return RAD_E_INVAL;
    }

    /* Norm and quantise in one op (rad_linear.h: NormQuant). */
    RAD_ARCH_TRY(nq_h.declare(b, g, w_norm, fold ? w.h.x : w.x, w.h, g.n_embd,
                              fold ? w.x : 0, 0, ar_in));
    auto decl_bias = [&](const char* name, const char* ckpt, int64_t n, int shard, rad_buf buf,
                         rad_weight* out_w, rad_op* out_op, bool emit_op) -> int {
        if (!ckpt) return RAD_OK;
        RAD_ARCH_TRY(map_copy(b, name, ckpt));
        *out_w = decl_w(b, name, RAD_BF16, {n}, RAD_ACCESS_PER_TOKEN, shard, grp_layer(l));
        if (!*out_w) return RAD_E_INVAL;
        if (emit_op) {
            *out_op = rw(b, RAD_OP(b, "table_add",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", n),
                                              RAD_INT("L", 1), RAD_STR("dtype", g.dtype)),
                                   RAD_WEIGHTS(*out_w)),
                         {buf}, {buf});
            if (!*out_op) return RAD_E_INVAL;
        }
        return RAD_OK;
    };

    if (split_qkv) {
        RAD_ARCH_TRY(q.declare(b, nm, g, nm.f("blk.%d.attn_q", l), q_dim, g.n_embd,
                               RAD_SHARD_ROW, grp_layer(l), { src.q }, w.h, w.q));
        RAD_ARCH_TRY(k.declare(b, nm, g, nm.f("blk.%d.attn_k", l), kv_dim, g.n_embd,
                               RAD_SHARD_ROW, grp_layer(l), { src.k }, w.h, w.k));
        RAD_ARCH_TRY(v.declare(b, nm, g, nm.f("blk.%d.attn_v", l), kv_dim, g.n_embd,
                               RAD_SHARD_ROW, grp_layer(l), { src.v }, w.h, w.v));
        RAD_ARCH_TRY(decl_bias(nm.f("blk.%d.attn_q.bias", l), src.q_bias, q_dim, RAD_SHARD_ROW,
                               w.q, &w_q_bias, &op_q_bias, true));
        RAD_ARCH_TRY(decl_bias(nm.f("blk.%d.attn_k.bias", l), src.k_bias, kv_dim, RAD_SHARD_ROW,
                               w.k, &w_k_bias, &op_k_bias, true));
        RAD_ARCH_TRY(decl_bias(nm.f("blk.%d.attn_v.bias", l), src.v_bias, kv_dim, RAD_SHARD_ROW,
                               w.v, &w_v_bias, &op_v_bias, true));
    } else {
        if (src.q_bias || src.k_bias || src.v_bias) return RAD_E_UNSUPPORTED;
        RAD_ARCH_TRY(qkv.declare(b, nm, g, nm.f("blk.%d.attn_qkv", l), q_dim + 2 * kv_dim, g.n_embd,
                                 RAD_SHARD_ROW, grp_layer(l), { src.q, src.k, src.v }, w.h, w.qkv,
                                 0, { q_dim, kv_dim, kv_dim }));
        if (kv_repl) {
            const int64_t lo[3] = { g.rank * q_dim, g.kv_off, g.kv_off };
            const int64_t hi[3] = { lo[0] + q_dim, lo[1] + kv_dim, lo[2] + kv_dim };
            const int64_t tot[3] = { g.n_head_all * g.head_dim, g.n_head_kv_all * g.head_dim,
                                     g.n_head_kv_all * g.head_dim };
            RAD_ARCH_TRY(qkv.span_parts(b, lo, hi, tot, 3));
        }
    }

    head_norms = src.q_norm && src.k_norm;
    if ((src.q_norm != nullptr) != (src.k_norm != nullptr) || (head_norms && !w.k))
        return RAD_E_INVAL;
    if (!split_qkv) {
        if (n_rot > 0 && !head_norms)
            op_rope = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head, g.n_head_kv, n_rot,
                                      mode),
                         {w.qkv}, {w.qkv});
        op_qlift = cast_op(b, g.max_tok, q_dim, g.dtype, g.dtype, w.qkv, w.q);
    }

    if (head_norms) {
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q_norm.weight", l), src.q_norm));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_k_norm.weight", l), src.k_norm));
        w_q_norm = decl_w(b, nm.f("blk.%d.attn_q_norm.weight", l), RAD_F32,
                          {g.head_dim}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
        w_k_norm = decl_w(b, nm.f("blk.%d.attn_k_norm.weight", l), RAD_F32,
                          {g.head_dim}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
        if (!split_qkv)
            op_klift = rw(b, RAD_OP(b, "cast",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kv_dim),
                                        RAD_STR("from", g.dtype), RAD_STR("to", g.dtype)),
                             RAD_NOWEIGHTS), {w.qkv}, {w.k});
        auto norm = [&](int64_t heads, rad_weight gain, rad_buf data) {
            return rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * heads),
                                        RAD_INT("n", g.head_dim), RAD_F64("eps", g.eps),
                                        RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(gain)), {data}, {data});
        };
        op_q_norm = norm(g.n_head, w_q_norm, w.q);
        op_k_norm = norm(g.n_head_kv, w_k_norm, w.k);
        if (n_rot > 0) {
            op_rope_q = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head, 0, n_rot, mode),
                           {w.q}, {w.q});
            op_rope_k = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head_kv, 0, n_rot, mode),
                           {w.k}, {w.k});
        }
    } else if (split_qkv && n_rot > 0) {
        op_rope_q = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head, 0, n_rot, mode),
                       {w.q}, {w.q});
        op_rope_k = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head_kv, 0, n_rot, mode),
                       {w.k}, {w.k});
    }

    /* Declared before kv_store, which reads back the resolved `block_size`. */
    op_attn = w_sink
        ? rw(b, RAD_OP(b, "attn_paged_sink",
                       RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok),
                                  RAD_INT("head_dim", g.head_dim),
                                  RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1),
                                  RAD_INT("window", src.window), RAD_INT("n_head", g.n_head),
                                  RAD_INT("block_size", RAD_KV_BLOCK),
                                  RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                                  RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                       RAD_WEIGHTS(w_sink)),
                 {w.q}, {w.attn.x})
        : rw(b, rad_decl_op(b, "attn_paged",
                     RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok), RAD_INT("head_dim", g.head_dim),
                                RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1),
                                RAD_INT("window", src.window), RAD_INT("n_head", g.n_head),
                                RAD_INT("block_size", RAD_KV_BLOCK),
                                RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                                RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                     RAD_NOWEIGHTS),
                 {w.q}, {w.attn.x});

    op_kv_store = rw(b, RAD_OP(b, "kv_store",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", g.head_dim),
                                    RAD_INT("n_head_kv", g.n_head_kv),
                                    RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                    RAD_STR("kv_dtype", g.kv_dtype)),
                         RAD_NOWEIGHTS),
                     split_qkv ? std::initializer_list<rad_buf>{w.k, w.v}
                     : head_norms ? std::initializer_list<rad_buf>{w.qkv, w.k}
                                  : std::initializer_list<rad_buf>{w.qkv}, {});

    if (split_qkv && head_norms && g.head_dim == 128 && !std::strcmp(g.dtype, "bf16") &&
        (!std::strcmp(g.kv_dtype, "bf16") || (src.qkr_i8 && !std::strcmp(g.kv_dtype, "i8"))) &&
        !g.rope_mc && g.yarn.factor == 0.0f && g.llama3.factor == 0.0f &&
        rad_op_declared(b, "qkv_norm_rope_kv_store")) {
        qkr_rows = qk_fuse_rows(g);
        op_qkr_store = RAD_OP_OPT(b, "qkv_norm_rope_kv_store",
                         RAD_PARAMS(RAD_RANGE("M", 1, qkr_rows), RAD_INT("head_dim", g.head_dim),
                                    RAD_INT("n_head", g.n_head), RAD_INT("n_head_kv", g.n_head_kv),
                                    RAD_F64("theta", g.theta), RAD_F64("eps", g.eps),
                                    RAD_F64("scale", g.rope_scale), RAD_STR("mode", mode),
                                    RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype),
                                    RAD_INT("v_norm", 0), RAD_INT("rotary_dim", n_rot),
                                    RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                    RAD_STR("kv_dtype", g.kv_dtype)),
                         RAD_WEIGHTS(w_q_norm, w_k_norm));
        if (!op_qkr_store || !rad_op_resolved(b, op_qkr_store)) op_qkr_store = 0;
        if (op_qkr_store)
            op_qkr_store = rw(b, op_qkr_store, {w.q, w.k, w.v}, {w.q, w.k, w.v});
    }

    if (w.attn.cq() || w.attn.q8_fed) RAD_ARCH_TRY(q_attn.declare(b, g, w.attn, q_dim));
    RAD_ARCH_TRY(o.declare(b, nm, g, nm.f("blk.%d.attn_output", l), g.n_embd, q_dim,
                           RAD_SHARD_COL, grp_layer(l), { src.o }, w.attn, w.h.x));
    /* Under TP > 1, o_proj is column-sharded and reduced across ranks; add bias only on rank 0. */
    RAD_ARCH_TRY(decl_bias(nm.f("blk.%d.attn_output.bias", l), src.o_bias, g.n_embd,
                           RAD_SHARD_NONE, w.h.x, &w_o_bias, &op_o_bias, g.rank == 0));

    if (g.world > 1)
        op_ar = decl_all_reduce(b, g, w.h.x);

    if (add_out)
        op_add = rw(b, RAD_OP(b, "add",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                   RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                    {w.x, w.h.x}, {w.x});
    return RAD_OK;
}

inline void AttnQ::step(RadCtx* c, const RadBatch* batch, int kv_layer) const {
    const int kl = kv_layer >= 0 ? kv_layer : layer;
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
    const int32_t* table = kvb ? kvb->block_table  : nullptr;
    const int32_t* used  = kvb ? kvb->seqused      : nullptr;

    const int64_t T = batch->n_tok;
    const int64_t q_dim = g.q_dim(), kv_dim = g.kv_dim();

    nq_h.step(c, T);
    if (split_qkv) {
        q.step(c, w.h, w.q, T);
        k.step(c, w.h, w.k, T);
        v.step(c, w.h, w.v, T);
        if (op_q_bias) RAD_ISSUE_N(c, op_q_bias, T, brows(w.q, T), RAD_W(w_q_bias), brows(w.q, T));
        if (op_k_bias) RAD_ISSUE_N(c, op_k_bias, T, brows(w.k, T), RAD_W(w_k_bias), brows(w.k, T));
        if (op_v_bias) RAD_ISSUE_N(c, op_v_bias, T, brows(w.v, T), RAD_W(w_v_bias), brows(w.v, T));
        if (op_qkr_store && T <= qkr_rows) {
            RAD_ISSUE_N(c, op_qkr_store, T, brows(w.q, T), brows(w.k, T), brows(w.v, T),
                        rope_posmc(g, batch, T), RAD_W(w_q_norm), RAD_W(w_k_norm),
                        praw(slot, RAD_I32, T), kv_cache(kv, kl));
        } else {
            if (head_norms) {
                RAD_ISSUE_N(c, op_q_norm, T * g.n_head, brows(w.q, T), RAD_W(w_q_norm),
                            brows(w.q, T));
                RAD_ISSUE_N(c, op_k_norm, T * g.n_head_kv, brows(w.k, T), RAD_W(w_k_norm),
                            brows(w.k, T));
            }
            if (op_rope_q) {
                RAD_ISSUE(c, op_rope_q, brows(w.q, T), rope_posmc(g, batch, T));
                RAD_ISSUE(c, op_rope_k, brows(w.k, T), rope_posmc(g, batch, T));
            }
            RAD_ISSUE(c, op_kv_store, brows(w.k, T), brows(w.v, T),
                      praw(slot, RAD_I32, T), kv_cache(kv, kl));
        }
    } else {
        qkv.step(c, w.h, w.qkv, T);
        if (op_rope) RAD_ISSUE(c, op_rope, brows(w.qkv, T), rope_posmc(g, batch, T));
        if (head_norms) {
            RAD_ISSUE(c, op_qlift, bcol(w.qkv, 0, q_dim, T), brows(w.q, T));
            RAD_ISSUE(c, op_klift, bcol(w.qkv, q_dim, kv_dim, T), brows(w.k, T));
            RAD_ISSUE_N(c, op_q_norm, T * g.n_head, brows(w.q, T), RAD_W(w_q_norm), brows(w.q, T));
            RAD_ISSUE_N(c, op_k_norm, T * g.n_head_kv, brows(w.k, T), RAD_W(w_k_norm),
                        brows(w.k, T));
            if (op_rope_q) RAD_ISSUE(c, op_rope_q, brows(w.q, T), rope_posmc(g, batch, T));
            if (op_rope_k) RAD_ISSUE(c, op_rope_k, brows(w.k, T), rope_posmc(g, batch, T));
        }
        RAD_ISSUE(c, op_kv_store,
                  head_norms ? brows(w.k, T) : bcol(w.qkv, q_dim, kv_dim, T),
                  bcol(w.qkv, q_dim + kv_dim, kv_dim, T),
                  praw(slot, RAD_I32, T), kv_cache(kv, kl));
        if (!head_norms) RAD_ISSUE(c, op_qlift, bcol(w.qkv, 0, q_dim, T), brows(w.q, T));
    }

    if (w_sink)
        RAD_ISSUE_N(c, op_attn, batch->max_q_len,
                    brows(w.q, T), kv_cache(kv, kl),
                    praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                    praw(used, RAD_I32, batch->n_seq),
                    RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                    RAD_W(w_sink), brows(w.attn.x, T));
    else
        RAD_ISSUE_N(c, op_attn, batch->max_q_len,
                    brows(w.q, T), kv_cache(kv, kl),
                    praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                    praw(used, RAD_I32, batch->n_seq),
                    RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                    brows(w.attn.x, T));

    q_attn.step(c, T);
    o.step(c, w.attn, w.h.x, T);
    if (op_o_bias)
        RAD_ISSUE_N(c, op_o_bias, T, brows(w.h.x, T), RAD_W(w_o_bias), brows(w.h.x, T));
    if (op_ar && !ar_taken(g, T, ar_out, ar_out_take))
        RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h.x, T), RAD_NONE);
    if (op_add) RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h.x, T), brows(w.x, T));
}

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_ATTN_Q_H */
