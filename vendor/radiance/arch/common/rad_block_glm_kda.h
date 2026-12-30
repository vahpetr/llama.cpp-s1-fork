/* GLM-5.3's KDA layer: the seven bf16 projections around the recurrent core (GlmKda), and the
 * core itself over already projected inputs (KdaState), whose ple_conv supplies exactly causal
 * depthwise convolution + SiLU, cold start and accepted-history rollback included. The two
 * low-rank gate paths have no intervening activation. The caller supplies the normalized input
 * and owns the mHC residual connection.
 *
 * Under tensor parallelism the heads split (GlmTp::heads), and with them the q/k/v rows, the
 * convolution taps, the state and the output projection's columns; the two rank-128 projections
 * into the gates are replicated. beta, forget_a and gate_a are three weights over one normed
 * input, so where the kernel library has the fused op they are one `gemm_nt_multi` launch;
 * forget_b and gate_b are a second one over their two inputs. The block's all_reduce sums the
 * output. The recurrent state is declared at RadBuildCtx::state_dtype: f32 by default, f16 under
 * --state-cache-dtype f16, which halves the state traffic and is lossy. */
#ifndef RAD_BLOCK_GLM_KDA_H
#define RAD_BLOCK_GLM_KDA_H
#include "rad_linear.h"
#include "rad_glm_tp.h"
#include <cmath>

namespace rad {
namespace arch {
struct KdaState {
    struct Config {
        int64_t heads = 16, dim = 128, width = 4;
        double lower = -5;
        /* The state cache's element type: RAD_F32 (default) or RAD_F16, the deployment's
         * --state-cache-dtype (RadBuildCtx::state_dtype). The op states it because the shape has
         * no tensor to read; the kernel reads the operand's own dtype. */
        uint32_t state_dtype = RAD_F32;
    };
    struct Src {
        const char *q_conv = nullptr, *k_conv = nullptr, *v_conv = nullptr, *alog = nullptr,
                   *bias = nullptr, *norm = nullptr;
    };
    struct Wire {
        rad_buf qkv = 0, conv = 0, a = 0, beta = 0, gate = 0, out = 0;
    };
    Geom g{};
    Config c{};
    Wire w{};
    int layer = 0;
    rad_kvgroup state = 0, history = 0;
    rad_weight taps = 0, alog = 0, bias = 0, norm = 0;
    rad_op op_conv = 0, op_verify = 0, op_prefill = 0, op_norm = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup st, rad_kvgroup cv,
                const Config& cfg, const Wire& wire, const Src& src) {
        g = geom;
        c = cfg;
        w = wire;
        layer = l;
        state = st;
        history = cv;
        if (!b || !st || !cv || c.heads < 1 || c.dim != 128 || c.width != 4 || g.max_spec > 31 ||
            !std::isfinite(c.lower) || c.lower >= 0 || !w.qkv || !w.conv || !w.a || !w.beta ||
            !w.gate || !w.out || w.qkv == w.conv || !src.q_conv || !src.k_conv || !src.v_conv ||
            !src.alog || !src.bias || !src.norm)
            return RAD_E_INVAL;
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, st));
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, cv));
        const int64_t width = c.heads * c.dim;
        const char *tn = nm.f("blk.%d.ssm_conv.weight", l), *an = nm.f("blk.%d.ssm_a", l),
                   *bn = nm.f("blk.%d.ssm_dt_bias", l), *nn = nm.f("blk.%d.ssm_norm.weight", l);
        RAD_ARCH_TRY(map_concat(b, tn, { src.q_conv, src.k_conv, src.v_conv }));
        RAD_ARCH_TRY(map_copy(b, an, src.alog));
        RAD_ARCH_TRY(map_copy(b, bn, src.bias));
        RAD_ARCH_TRY(map_copy(b, nn, src.norm));
        taps = decl_w(b, tn, RAD_BF16, { 3 * width, c.width }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,
                      grp_layer(l), 0, { width, width, width });
        alog =
            decl_w(b, an, RAD_F32, { c.heads }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp_layer(l));
        bias = decl_w(b, bn, RAD_F32, { width }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp_layer(l));
        norm =
            decl_w(b, nn, RAD_F32, { c.dim }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
        if (!taps || !alog || !bias || !norm) return RAD_E_INVAL;
        op_conv = rw(b,
                     RAD_OP(b, "ple_conv",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", 3 * width),
                                       RAD_INT("width", c.width), RAD_INT("dilation", 1),
                                       RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(taps)),
                     { w.qkv }, { w.conv });
        for (int verify = 0; verify < 2; ++verify) {
            const RadParam ps[] = {
                RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", c.heads),
                RAD_INT("head_k", c.dim), RAD_INT("head_v", c.dim),
                RAD_F64("lower_bound", c.lower),
                RAD_F64("scale", 1.0 / std::sqrt((double)c.dim)),
                RAD_F64("l2_eps", 1e-6), RAD_STR("mode", verify ? "verify" : "prefill"),
                RAD_STR("dtype", "bf16"),
                RAD_STR("state_form", g.max_spec > 0 ? "anchor" : "per_candidate"),
                RAD_INT("state_fp16", 1),
            };
            const rad_weight ws[] = { alog, bias };
            const int np = c.state_dtype == RAD_F16 ? 11 : 10;
            const rad_op op = rw(b, rad_decl_op(b, "kda_update", ps, np, ws, 2),
                                 { w.conv, w.a, w.beta }, { w.out });
            if (verify)
                op_verify = op;
            else
                op_prefill = op;
        }
        op_norm = rw(b,
                     RAD_OP(b, "gdn_gated_rmsnorm",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("channels", c.dim),
                                       RAD_F64("eps", g.eps), RAD_STR("act", "sigmoid")),
                            RAD_WEIGHTS(norm)),
                     { w.out, w.gate }, { w.out });
        return op_conv && op_verify && op_prefill && op_norm ? RAD_OK : RAD_E_INVAL;
    }
    void step(RadCtx* ctx, const RadBatch* batch) const {
        const auto *st = kv_batch(batch, state), *cv = kv_batch(batch, history);
        if (!st || !cv || !st->state_index || !cv->state_index) {
            rad_step_fail(ctx, "KDA requires recurrent and convolution state indices");
            return;
        }
        const int64_t T = batch->n_tok, S = batch->n_seq, width = c.heads * c.dim;
        const int64_t pitch = st->state_index_pitch > 0 ? st->state_index_pitch : 1;
        int64_t D = 0, DT = 0;
        batch_split(batch, &D, &DT);
        for (int verify = 1; verify >= 0; --verify) {
            const int64_t seq0 = verify ? 0 : D, seqs = verify ? D : S - D, rows = verify ? DT : T;
            if (!seqs) continue;
            const RadOperand cu = praw(batch->cu_seqlens + seq0, RAD_I32, seqs + 1);
            const RadOperand init = praw(batch->ctx_lens + seq0, RAD_I32, seqs);
            const RadOperand accepted =
                verify ? praw(batch->num_accepted, RAD_I32, seqs) : RAD_NONE;
            RAD_ISSUE_N(ctx, op_conv, rows, brows(w.qkv, rows), RAD_W(taps),
                        kv_cache(history, layer), cu, RAD_NONE,
                        praw(cv->state_index + seq0, RAD_I32, seqs), init, accepted,
                        brows(w.conv, rows));
            RAD_ISSUE_N(ctx, verify ? op_verify : op_prefill, rows, bcol(w.conv, 0, width, rows),
                        bcol(w.conv, width, width, rows), bcol(w.conv, 2 * width, width, rows),
                        brows(w.a, rows), brows(w.beta, rows), RAD_W(alog), RAD_W(bias),
                        kv_cache(state, layer),
                        praw2(st->state_index + seq0 * pitch, RAD_I32, seqs, pitch), cu, accepted,
                        init, brows(w.out, rows));
        }
        RAD_ISSUE_N(ctx, op_norm, T, brows(w.out, T), brows(w.gate, T), RAD_W(norm),
                    brows(w.out, T));
    }
};

struct GlmKda {
    struct Wire {
        rad_buf input = 0, forget_low = 0, gate_low = 0, out = 0;
        KdaState::Wire core{};
    };
    Geom g{};
    Wire w{};
    KdaState core{};
    LinearQ qkv{}, beta{}, forget_a{}, forget_b{}, gate_a{}, gate_b{}, output{};
    /* The fused down-projection: one `gemm_nt_multi` over the input for beta, forget_a and
     * gate_a, where the kernel library declares it. `beta`/`forget_a`/`gate_a` above are then
     * unused and the fallback when it is not. */
    rad_op op_low = 0;
    rad_weight w_beta = 0, w_forget_a = 0, w_gate_a = 0;
    /* The fused up-projection: one `gemm_nt_multi` over the two low-rank outputs for forget_b and
     * gate_b, where the kernel library declares it (and both weights are plain bf16). The two
     * linears above are then unused and the fallback. */
    rad_op op_up = 0;
    rad_weight w_forget_b = 0, w_gate_b = 0;
    rad_op op_ar = 0;
    /* A plain bf16 weight with its own name map, for the fused op that issues its three weights
     * itself: the same declaration LinearQ::declare's bf16 branch makes, without the per-linear
     * op. */
    int declare_bf16(RadBuilder* b, Names& nm, const char* base, int64_t n_out, int shard,
                     RadWeightGroup grp, const char* src, rad_weight* out) {
        const char* wn = nm.f("%s.weight", base);
        RAD_ARCH_TRY(map_linear(b, wn, { src }));
        RadEncoding enc{};
        if (weight_enc(b, wn, &enc) && !rad_enc_is(&enc, "plain")) {
            char e[256];
            rad_enc_format(&enc, e, sizeof e);
            fprintf(stderr, "radiance: '%s' is %s; GLM KDA's fused down-projection serves plain "
                            "bf16 weights\n", wn, e);
            return RAD_E_DTYPE;
        }
        *out = decl_w(b, wn, RAD_BF16, { n_out, 4096 }, RAD_ACCESS_PER_TOKEN, shard, grp);
        return *out ? RAD_OK : RAD_E_INVAL;
    }
    int declare(RadBuilder* b, Names& nm, const Geom& geom, int layer, const Wire& wire,
                const char* prefix, const KdaState::Src& src, rad_kvgroup state,
                rad_kvgroup history, bool reduce = true, uint32_t state_dtype = RAD_F32) {
        g = geom;
        w = wire;
        if (!b || !prefix || g.n_embd != 4096 || g.world < 1 || GlmTp::kHeads % g.world ||
            !w.input || !w.forget_low || !w.gate_low || !w.out || w.input == w.out ||
            w.forget_low == w.gate_low)
            return RAD_E_INVAL;
        // All seven projections are plain bf16 in the pinned checkpoint; under w_bf16,
        // LinearQ::declare refuses a quantised one by name.
        Geom bg = g;
        bg.w_bf16 = true;
        const int64_t width = GlmTp::kda_width(g.world), heads = GlmTp::heads(g.world);
        const auto group = grp_layer(layer);
        auto act = [](rad_buf x) {
            ActQ a{};
            a.x = x;
            return a;
        };
        const auto input = act(w.input);
        RAD_ARCH_TRY(qkv.declare(
            b, nm, bg, nm.f("blk.%d.attn_qkv", layer), 3 * width, 4096, RAD_SHARD_ROW, group,
            { nm.ckpt("%s.q_proj.weight", prefix), nm.ckpt("%s.k_proj.weight", prefix),
              nm.ckpt("%s.v_proj.weight", prefix) },
            input, w.core.qkv, 0, { width, width, width }));
        /* beta, forget_a and gate_a share their input. Where the library has the fused op they
         * are one launch over it (each slice the same weight and output a separate linears would
         * use); elsewhere the three linears are declared and issued as before. Declared before
         * either up-projection because the buffer plan takes lifetimes from this list, and
         * forget_low and gate_low must not share bytes while both are live. */
        if (rad_op_declared(b, "gemm_nt_multi")) {
            RAD_ARCH_TRY(declare_bf16(b, nm, nm.f("blk.%d.attn_beta", layer), heads,
                                      RAD_SHARD_ROW, group, nm.ckpt("%s.b_proj.weight", prefix),
                                      &w_beta));
            RAD_ARCH_TRY(declare_bf16(b, nm, nm.f("blk.%d.attn_forget_a", layer), 128,
                                      RAD_SHARD_NONE, group,
                                      nm.ckpt("%s.f_a_proj.weight", prefix), &w_forget_a));
            RAD_ARCH_TRY(declare_bf16(b, nm, nm.f("blk.%d.attn_gate_a", layer), 128,
                                      RAD_SHARD_NONE, group,
                                      nm.ckpt("%s.g_a_proj.weight", prefix), &w_gate_a));
            op_low = rw(b,
                        RAD_OP(b, "gemm_nt_multi",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("K", 4096),
                                          RAD_INT("N0", heads), RAD_INT("N1", 128),
                                          RAD_INT("N2", 128), RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(w_beta, w_forget_a, w_gate_a)),
                        { w.input }, { w.core.beta, w.forget_low, w.gate_low });
            if (!op_low) return RAD_E_INVAL;
        } else {
            RAD_ARCH_TRY(beta.declare(b, nm, bg, nm.f("blk.%d.attn_beta", layer), heads, 4096,
                                      RAD_SHARD_ROW, group,
                                      { nm.ckpt("%s.b_proj.weight", prefix) }, input,
                                      w.core.beta));
            RAD_ARCH_TRY(forget_a.declare(
                b, nm, bg, nm.f("blk.%d.attn_forget_a", layer), 128, 4096, RAD_SHARD_NONE, group,
                { nm.ckpt("%s.f_a_proj.weight", prefix) }, input, w.forget_low));
            RAD_ARCH_TRY(gate_a.declare(
                b, nm, bg, nm.f("blk.%d.attn_gate_a", layer), 128, 4096, RAD_SHARD_NONE, group,
                { nm.ckpt("%s.g_a_proj.weight", prefix) }, input, w.gate_low));
        }
        /* forget_b and gate_b are the two up-projections of those low-rank outputs. Where the
         * library has the two-activation `gemm_nt_multi` and both weights are plain bf16, they
         * are one launch (slice 0 over forget_low, slice 1 over gate_low); otherwise the two
         * linears are declared and issued as before. */
        const char* fb = nm.f("blk.%d.attn_forget_b", layer);
        const char* gb = nm.f("blk.%d.attn_gate_b", layer);
        RAD_ARCH_TRY(forget_b.probe(b, nm, bg, fb, { nm.ckpt("%s.f_b_proj.weight", prefix) }));
        RAD_ARCH_TRY(gate_b.probe(b, nm, bg, gb, { nm.ckpt("%s.g_b_proj.weight", prefix) }));
        RadEncoding fe{}, ge{};
        const bool f_known = weight_enc(b, nm.f("%s.weight", fb), &fe);
        const bool g_known = weight_enc(b, nm.f("%s.weight", gb), &ge);
        const auto plain_bf16 = [](bool known, const RadEncoding& e) {
            return !known ||
                   (rad_enc_is(&e, "plain") && e.n_planes == 1 && e.plane[0].dtype == RAD_BF16);
        };
        if (rad_op_declared(b, "gemm_nt_multi") && plain_bf16(f_known, fe) &&
            plain_bf16(g_known, ge)) {
            w_forget_b = decl_w(b, nm.f("%s.weight", fb), RAD_BF16, { width, 128 },
                                RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, group);
            w_gate_b = decl_w(b, nm.f("%s.weight", gb), RAD_BF16, { width, 128 },
                              RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, group);
            if (!w_forget_b || !w_gate_b) return RAD_E_INVAL;
            op_up = rw(b,
                       RAD_OP(b, "gemm_nt_multi",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("K", 128),
                                         RAD_INT("N0", width), RAD_INT("N1", width),
                                         RAD_STR("dtype", "bf16"), RAD_INT("src0", 0),
                                         RAD_INT("src1", 1)),
                              RAD_WEIGHTS(w_forget_b, w_gate_b)),
                       { w.forget_low, w.gate_low }, { w.core.a, w.core.gate });
            if (!op_up) return RAD_E_INVAL;
        } else {
            RAD_ARCH_TRY(forget_b.declare(
                b, nm, bg, fb, width, 128, RAD_SHARD_ROW, group,
                { nm.ckpt("%s.f_b_proj.weight", prefix) }, act(w.forget_low), w.core.a));
            RAD_ARCH_TRY(gate_b.declare(
                b, nm, bg, gb, width, 128, RAD_SHARD_ROW, group,
                { nm.ckpt("%s.g_b_proj.weight", prefix) }, act(w.gate_low), w.core.gate));
        }
        KdaState::Config cfg;
        cfg.heads = heads;
        cfg.state_dtype = state_dtype;
        RAD_ARCH_TRY(core.declare(b, nm, bg, layer, state, history, cfg, w.core, src));
        RAD_ARCH_TRY(output.declare(b, nm, bg, nm.f("blk.%d.attn_output", layer), 4096, width,
                                    RAD_SHARD_COL, group, { nm.ckpt("%s.o_proj.weight", prefix) },
                                    act(w.core.out), w.out));
        if (reduce) op_ar = GlmTp::reduce(b, g, w.out);
        return reduce && g.world > 1 && !op_ar ? RAD_E_INVAL : RAD_OK;
    }
    void step(RadCtx* ctx, const RadBatch* batch) const {
        const int64_t T = batch->n_tok;
        auto act = [](rad_buf x) {
            ActQ a{};
            a.x = x;
            return a;
        };
        const auto input = act(w.input);
        qkv.step(ctx, input, w.core.qkv, T);
        if (op_low) {
            /* One launch for the three weights over the same input: a, then the weights in slice
             * order, then the outputs. */
            RAD_ISSUE_N(ctx, op_low, T, brows(w.input, T), RAD_W(w_beta), RAD_W(w_forget_a),
                        RAD_W(w_gate_a), brows(w.core.beta, T), brows(w.forget_low, T),
                        brows(w.gate_low, T));
        } else {
            beta.step(ctx, input, w.core.beta, T);
            forget_a.step(ctx, input, w.forget_low, T);
            gate_a.step(ctx, input, w.gate_low, T);
        }
        if (op_up) {
            /* forget_b over forget_low and gate_b over gate_low in one launch: a0, the two
             * weights, then the two outputs, then the second activation (b2 and y2 absent). */
            RAD_ISSUE_N(ctx, op_up, T, brows(w.forget_low, T), RAD_W(w_forget_b),
                        RAD_W(w_gate_b), RAD_NONE, brows(w.core.a, T), brows(w.core.gate, T),
                        RAD_NONE, brows(w.gate_low, T));
        } else {
            forget_b.step(ctx, act(w.forget_low), w.core.a, T);
            gate_b.step(ctx, act(w.gate_low), w.core.gate, T);
        }
        core.step(ctx, batch);
        output.step(ctx, act(w.core.out), w.out, T);
        if (op_ar) RAD_ISSUE_N(ctx, op_ar, T * 4096, brows(w.out, T), RAD_NONE);
    }
};
}
} // namespace rad::arch
#endif
