/* rad_block_readout.h -- a decision model's 255-code readout and recurrent depth, over a trunk.
 *
 * The decision models of this kind (GLiDE, PKU-KCL-Meteor, Adjudex, pplx-decider) share one
 * release convention: decision_config.json lists 255 answer codes, and readout.safetensors holds
 * one Linear `weight` [255, hidden] without a bias. Each question is its own prompt, read in one
 * forward pass with the full-attention layers attending over the whole prompt both ways; the
 * final norm's row at the prompt's last token goes through the readout, and a softmax over the
 * question's first k values (k its option count) at the release's temperature is the answer. The
 * prompt and the answer are the server's (core/server/readout.cpp).
 *
 * The plugins over this block (arch/readout_bf16, arch/readout_w8a8) are the qwen35 trunks built
 * again under the architecture id `readout`, as clef's are, and declare a pooled output
 * (rad_declare_pooled): the engine then runs every prompt whole in one step, with no sampler and
 * no prefix cache, and hands each request its row of 255 values.
 *
 * ReadoutHead: the final norm into rows shifted by one (so cu_seqlens[s + 1] indexes sequence s's
 * last token, as arch/qwen3_embed does it), the gather of those rows, the readout and the pooled
 * row. `decision.readout.dtype` says how the release computes it: bf16 is a bf16 Linear (GLiDE:
 * the product rounded to bf16), f32 the bf16 row widened and multiplied in f32 (Meteor), which
 * logits_gemm is.
 *
 * Midloop: GLiDE's recurrent depth (glide/recurrent.py, decision_config.json `midloop`). Each
 * block [a, b] of layers G runs `passes` times inside the one forward pass, as damped Euler steps
 * x_k = (1 - 1/P) x_{k-1} + (1/P) G(x_{k-1}), the first G(x_0) the ordinary pass, every pass over
 * the whole prompt with the same positions. Only the parameter-free form the release ships is
 * served (strategy euler, P = 2), where the step is (x + G(x)) / 2: `add` with div 2, which
 * rounds the sum to bf16 once as the release's f32 interpolation cast to bf16 does (halving is
 * exact). The trunk runs a block's delta-net layers again from a zero state (GdnQ::fresh_state)
 * and its full-attention layers over the new keys, as the release's second call of each layer
 * does.
 */
#pragma once

#include <arch/rad_arch.h>

#include <cstdio>
#include <cstring>

namespace rad {
namespace arch {

/* The readout's width: one value an answer code. */
constexpr int64_t kReadoutCodes = 255;

struct ReadoutMidloop {
    enum { MAX_BLOCKS = 4 };
    int n_blocks = 0;
    int first[MAX_BLOCKS] = {}, last[MAX_BLOCKS] = {};
    int passes = 1;

    rad_buf b_x0 = 0;                 /* a block's input, then each step's x_k */
    rad_op  op_save = 0, op_step = 0, op_back = 0;

    /* `decision.readout.midloop.blocks` ("12-17 18-23", inclusive layer ranges in order) and
     * `decision.readout.midloop.passes`, which rad-convert writes from decision_config.json. */
    int parse(const RadModelMeta* meta, int64_t n_layer) {
        passes = (int)rad_meta_geti(meta, "decision.readout.midloop.passes", 1);
        const char* s = rad_meta_gets(meta, "decision.readout.midloop.blocks", "");
        n_blocks = 0;
        for (const char* p = s ? s : ""; *p;) {
            while (*p == ' ') ++p;
            if (!*p) break;
            int a = -1, b = -1, used = 0;
            if (std::sscanf(p, "%d-%d%n", &a, &b, &used) != 2 || n_blocks == MAX_BLOCKS) {
                std::fprintf(stderr, "radiance: readout: decision.readout.midloop.blocks '%s' is "
                                     "not up to %d ranges a-b\n", s, (int)MAX_BLOCKS);
                return RAD_E_INVAL;
            }
            first[n_blocks] = a;
            last[n_blocks]  = b;
            ++n_blocks;
            p += used;
        }
        for (int k = 0; k < n_blocks; ++k)
            if (first[k] < 1 || last[k] < first[k] || last[k] >= n_layer ||
                (k > 0 && first[k] <= last[k - 1])) {
                std::fprintf(stderr, "radiance: readout: midloop block %d-%d is not a range of "
                                     "layers 1..%lld after the one before it\n",
                             first[k], last[k], (long long)n_layer - 1);
                return RAD_E_INVAL;
            }
        if (n_blocks > 0 && passes != 1 && passes != 2) {
            std::fprintf(stderr, "radiance: readout: the recurrent depth runs a block once or "
                                 "twice (passes 1 or 2); this container asks for %d\n", passes);
            return RAD_E_UNSUPPORTED;
        }
        return RAD_OK;
    }
    bool on() const { return n_blocks > 0 && passes > 1; }

    /* The layers whose output the residual stream must hold whole: each block's input and its
     * output (the trunk's TrunkOptions::whole_x). */
    int whole_x(int* out, int max) const {
        int n = 0;
        for (int k = 0; k < n_blocks && on(); ++k) {
            if (n + 2 > max) return -1;
            out[n++] = first[k] - 1;
            out[n++] = last[k];
        }
        return n;
    }

    int declare(RadBuilder* b, Names& nm, const Geom& g, rad_buf x) {
        if (!on()) return RAD_OK;
        /* PERSIST: its ops are declared after the trunk's but issued between its layers, so a
         * transient's planned lifetime would not cover the block's passes. */
        b_x0 = decl_b(b, nm.f("readout.midloop_x0"), g.act_dtype, {g.max_tok, g.n_embd},
                      RAD_BUF_PERSIST);
        if (!b_x0) return RAD_E_INVAL;
        op_save = cast_op(b, g.max_tok, g.n_embd, g.dtype, g.dtype, x, b_x0);
        op_step = rw(b, RAD_OP(b, "add",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_STR("dtype", g.dtype), RAD_F64("div", 2.0)),
                               RAD_NOWEIGHTS),
                     {b_x0, x}, {b_x0});
        op_back = cast_op(b, g.max_tok, g.n_embd, g.dtype, g.dtype, b_x0, x);
        return op_save && op_step && op_back ? RAD_OK : RAD_E_INVAL;
    }

    /* Layers [0, n) over `x`, each by `layer(i)`, with every block's passes. */
    template <class F>
    void run(RadCtx* c, int64_t n, int64_t T, rad_buf x, const F& layer) const {
        for (int64_t i = 0; i < n; ++i) {
            for (int k = 0; k < n_blocks && on(); ++k)
                if (i == first[k]) RAD_ISSUE(c, op_save, brows(x, T), brows(b_x0, T));
            layer(i);
            for (int k = 0; k < n_blocks && on(); ++k) {
                if (i != last[k]) continue;
                /* `x` holds G(x_0). Each step: x_k = (x_{k-1} + G(x_{k-1})) / 2, then G again
                 * over x_k until the last. */
                for (int p = 1; p <= passes; ++p) {
                    if (p > 1)
                        for (int64_t j = first[k]; j <= last[k]; ++j) layer(j);
                    RAD_ISSUE(c, op_step, brows(b_x0, T), brows(x, T), brows(b_x0, T));
                    RAD_ISSUE(c, op_back, brows(b_x0, T), brows(x, T));
                }
            }
        }
    }
};

struct ReadoutHead {
    int64_t E = 0;
    bool    f32 = false;              /* decision.readout.dtype f32: logits_gemm, f32 out */
    double  eps = 1e-6, wadd = 1.0;

    rad_weight w_norm = 0, w = 0;
    rad_buf b_fin = 0, b_last = 0, b_out = 0, b_pooled = 0;
    rad_op  op_norm = 0, op_gather = 0, op_gemm = 0, op_cast = 0;

    static bool present(const RadModelMeta* meta) {
        const char* t = rad_meta_gets(meta, "decision.type", "");
        return t && !std::strcmp(t, "readout");
    }

    /* After the trunk: the final norm's gain `w_out_norm` (at `wadd`, the trunk's), the residual
     * stream `x` it reads. */
    int declare(RadBuilder* b, const RadModelMeta* meta, Names& nm, const Geom& g,
                rad_weight w_out_norm, double norm_wadd) {
        E = g.n_embd;
        eps = g.eps;
        wadd = norm_wadd;
        w_norm = w_out_norm;
        const char* dt = rad_meta_gets(meta, "decision.readout.dtype", "bf16");
        if (!dt || (std::strcmp(dt, "bf16") && std::strcmp(dt, "f32"))) {
            std::fprintf(stderr, "radiance: readout: decision.readout.dtype is '%s'; the readout "
                                 "is computed as bf16 or f32\n", dt ? dt : "");
            return RAD_E_INVAL;
        }
        f32 = !std::strcmp(dt, "f32");
        /* The trunk leaves the residual stream whole on every rank after its last layer (the final
         * feed-forward keeps its add), so at two ranks each rank runs the final norm and the
         * 255-row readout over the same rows and rank 0's pooled row is the answer. */
        if (g.world > 2) {
            std::fprintf(stderr, "radiance: readout: a decision model runs on one or two cards "
                                 "(--tp 1 or --tp 2), not %d\n", g.world);
            return RAD_E_UNSUPPORTED;
        }
        /* readout.safetensors' one tensor, `weight`, added to the checkpoint at convert. */
        RAD_ARCH_TRY(map_copy(b, nm.f("readout.weight"), nm.ckpt("weight")));
        w = decl_w(b, nm.f("readout.weight"), RAD_BF16, {kReadoutCodes, E},
                   RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
        const int64_t T = g.max_tok, S = g.max_seqs;
        b_fin    = decl_b(b, nm.f("readout.final"), g.act_dtype, {T + 1, E});
        b_last   = decl_b(b, nm.f("readout.last"),  g.act_dtype, {S, E});
        b_pooled = decl_b(b, nm.f("readout.pooled"), RAD_F32, {S, kReadoutCodes},
                          RAD_BUF_PERSIST);
        if (!w || !b_fin || !b_last || !b_pooled) return RAD_E_INVAL;
        RAD_ARCH_TRY(rad_declare_pooled(b, b_pooled));
        return RAD_OK;
    }

    /* The ops, declared after the trunk's (and the midloop's): they read `x` last. */
    int declare_ops(RadBuilder* b, Names& nm, const Geom& g, rad_buf x) {
        const int64_t T = g.max_tok, S = g.max_seqs;
        op_norm = rw(b, RAD_OP(b, "rmsnorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                          RAD_F64("eps", eps), RAD_F64("wadd", wadd),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_WEIGHTS(w_norm)),
                     {x}, {b_fin});
        op_gather = rw(b, RAD_OP(b, "gather_rows",
                                 RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", E),
                                            RAD_STR("dtype", g.dtype)),
                                 RAD_NOWEIGHTS),
                       {b_fin}, {b_last});
        if (f32) {
            op_gemm = rw(b, RAD_OP(b, "logits_gemm",
                                   RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n_vocab", kReadoutCodes),
                                              RAD_INT("n_embd", E), RAD_STR("dtype", g.dtype)),
                                   RAD_WEIGHTS(w)),
                         {b_last}, {b_pooled});
        } else {
            b_out = decl_b(b, nm.f("readout.out"), g.act_dtype, {S, kReadoutCodes});
            if (!b_out) return RAD_E_INVAL;
            op_gemm = rw(b, RAD_OP(b, "gemm_nt",
                                   RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("N", kReadoutCodes),
                                              RAD_INT("K", E), RAD_STR("dtype", g.dtype)),
                                   RAD_WEIGHTS(w)),
                         {b_last}, {b_out});
            op_cast = cast_op(b, S, kReadoutCodes, g.dtype, "f32", b_out, b_pooled);
            if (!op_cast) return RAD_E_INVAL;
        }
        if (!op_norm || !op_gather || !op_gemm) return RAD_E_INVAL;
        rad_note(b, "decision readout: %lld codes over the last token's final-norm row, %s",
                 (long long)kReadoutCodes, f32 ? "f32 (logits_gemm)" : "bf16 (gemm_nt)");
        return RAD_OK;
    }

    void step(RadCtx* c, const RadBatch* batch, rad_buf x) const {
        const int64_t T = batch->n_tok, S = batch->n_seq;
        RAD_ISSUE_N(c, op_norm, T, brows(x, T), RAD_W(w_norm), brow_slice(b_fin, 1, T, E));
        RAD_ISSUE_N(c, op_gather, S, brows(b_fin, T + 1),
                    praw(batch->cu_seqlens + 1, RAD_I32, S), brows(b_last, S));
        if (f32) {
            RAD_ISSUE_N(c, op_gemm, S, brows(b_last, S), RAD_W(w), brows(b_pooled, S));
        } else {
            RAD_ISSUE_N(c, op_gemm, S, brows(b_last, S), RAD_W(w), brows(b_out, S));
            RAD_ISSUE_N(c, op_cast, S, brows(b_out, S), brows(b_pooled, S));
        }
    }
};

/* A step's checks before the trunk runs: a whole-prompt step of text and media rows. */
inline bool readout_step_ok(RadCtx* c, const RadBatch* batch, const Geom& g) {
    if (batch->draft_pass != 0 || batch->n_tok <= 0 || batch->n_tok > g.max_tok ||
        batch->n_seq <= 0 || batch->n_seq > g.max_seqs || !batch->cu_seqlens) {
        rad_step_fail(c, "readout: a decision model's step is whole prompts within the declared "
                         "bounds, and no drafter pass");
        return false;
    }
    return true;
}

}  /* namespace arch */
}  /* namespace rad */

/* Shared probe/declare/step body for Qwen3.5-trunk readout plugins (readout_bf16, readout_w8a8). */
#define RAD_READOUT_QWEN35_BODY(NS, TRUNK_NS, LABEL)                                               \
namespace NS {                                                                                     \
using namespace rad::arch;                                                                         \
namespace trunk = TRUNK_NS;                                                                        \
static ReadoutHead    g_head[MAX_SLOTS];                                                           \
static ReadoutMidloop g_loop[MAX_SLOTS];                                                           \
static int probe(const RadModelMeta* meta, RadArchProbe* out) {                                    \
    RAD_ARCH_TRY(trunk::probe(meta, out));                                                         \
    out->draft_depth = 0;                                                                          \
    out->draft_depth_fixed = 0;                                                                    \
    out->tree_pays = 0;                                                                            \
    out->control_vector_ok = 0;                                                                    \
    return RAD_OK;                                                                                 \
}                                                                                                  \
static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {              \
    if (!b || !meta || !ctx) return RAD_E_INVAL;                                                   \
    const int slot = rad_build_slot(ctx);                                                          \
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || slot < 0 || slot >= MAX_SLOTS)                  \
        return RAD_E_INVAL;                                                                        \
    if (!ReadoutHead::present(meta)) {                                                             \
        std::fprintf(stderr, "radiance: " LABEL " serves a container converted with --arch "       \
                             "readout --set decision.type=readout; this one declares no "          \
                             "decision readout\n");                                                \
        return RAD_E_INVAL;                                                                        \
    }                                                                                              \
    ReadoutMidloop& loop = g_loop[slot];                                                           \
    loop = ReadoutMidloop{};                                                                       \
    RAD_ARCH_TRY(loop.parse(meta, meta->n_layers));                                                \
    trunk::TrunkOptions opt;                                                                       \
    opt.whole_prompts = true;                                                                      \
    opt.lm_head = false;                                                                           \
    opt.vision_gated = true;                                                                       \
    opt.layer_types_schedule = true;                                                               \
    opt.n_whole_x = loop.whole_x(opt.whole_x, (int)(sizeof opt.whole_x / sizeof opt.whole_x[0]));  \
    if (opt.n_whole_x < 0) return RAD_E_INVAL;                                                     \
    RAD_ARCH_TRY(trunk::declare_trunk(b, meta, ctx, opt));                                         \
    trunk::Model& m = trunk::g_model[slot];                                                        \
    ReadoutHead& h = g_head[slot];                                                                 \
    h = ReadoutHead{};                                                                             \
    RAD_ARCH_TRY(h.declare(b, meta, m.nm, m.g, m.w_out_norm, 1.0));                                \
    RAD_ARCH_TRY(loop.declare(b, m.nm, m.g, m.b_x));                                               \
    RAD_ARCH_TRY(h.declare_ops(b, m.nm, m.g, m.b_x));                                              \
    if (loop.on())                                                                                 \
        rad_note(b, "recurrent depth: %d block(s) from layer %d, %d passes each", loop.n_blocks,   \
                 loop.first[0], loop.passes);                                                      \
    return RAD_OK;                                                                                 \
}                                                                                                  \
static void step(RadCtx* c, const RadBatch* batch) {                                               \
    trunk::Model& m = trunk::g_model[rad_slot(c)];                                                 \
    if (batch->enc) { m.vit.step(c, batch); return; }                                              \
    if (!readout_step_ok(c, batch, m.g)) return;                                                   \
    const int64_t T = batch->n_tok;                                                                \
    RAD_ISSUE(c, m.op_embed, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok), brows(m.b_x, T)); \
    m.mrows.step(c, batch, m.b_x, T);                                                              \
    if (m.op_embed_ar && (!m.embed_ar_folded || !ar_wire_is_exact(m.g, T)))                        \
        RAD_ISSUE_N(c, m.op_embed_ar, T * m.g.n_embd, brows(m.b_x, T), RAD_NONE);                  \
    if (m.op_rope_cs && T <= qk_fuse_rows(m.g) && !rope_mixed(batch))                              \
        RAD_ISSUE_N(c, m.op_rope_cs, T, rope_pos1(batch, T), RAD_B(m.b_rope_cs));                  \
    g_loop[rad_slot(c)].run(c, (int64_t)m.layers.size(), T, m.b_x, [&](int64_t li) {               \
        const trunk::Layer& l = m.layers[(size_t)li];                                              \
        if (l.full) l.attn.step(c, batch);                                                         \
        else        l.gdn.step(c, batch);                                                          \
        l.mlp.step(c, batch);                                                                      \
        trunk::step_relay(c, m, li, T);                                                            \
        l.proj.step(c, batch, 0, T);                                                               \
    });                                                                                            \
    g_head[rad_slot(c)].step(c, batch, m.b_x);                                                     \
}                                                                                                  \
}  /* namespace NS */
