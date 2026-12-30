/* rad_block_gdp.h -- NemoChonk's `M` mixer: the gated DeltaProduct (GDP) linear attention, over
 * LinearQ projections. One per `M` sublayer (32 in NemoChonk-Nano-95B-A7B-Preview).
 *
 * The NemoChonk spec (gdp.md) is the authority for every number here; its sections are cited as
 * §n. Mistral's runtime module is MistralGDPAttention (vllm-fork ML5/gdp.py:684).
 *
 * ============================== THE MIXER ==============================
 *
 *   x (the normed hidden state; the architecture's wide-residual reader produces it)
 *     [q | k | v | z] = [wq; wk; wv; wo_gate] x        one GEMM, `gdp_in`        §2 fusions
 *     [a | b]         = [w_decay; w_beta] x            one bf16 GEMM, `gdp_ab`   (24 + 72 rows)
 *     [q | k | v]    <- silu(depthwise causal conv, 4 taps, no bias)  `ple_conv`  §3
 *     o               = gdp_update / gdp_chunk(q, k, v, a, b; A_log, dt_bias)       §4, §7
 *     y               = rmsnorm_groups(o * silu(z), head_v, 1e-5) * o_norm          §5
 *     out             = wo y                            `gdp_out`, column-sharded, then reduced
 *
 * Head-major rows (§2): row r of wk is head r / 384, Householder step (r / 128) % 3, so a rank's
 * contiguous row slice of each part is a whole set of heads, and the conv output's [q|k|v] columns
 * are exactly the layouts gdp_update reads ([T, H, Dk], [T, H, 3, Dk], [T, H, 3, Dv]). The order is
 * what vLLM's views and its fused decode kernel imply; it is not yet confirmed against a run of the
 * real weights (gdp.md UNRESOLVED U1). A householder-major checkpoint would need the k/v/beta rows
 * permuted at convert time, not a change here.
 *
 * Every GDP tensor in the release is bf16 with no qscale_weight (§2 "FP8 / qscale_weight: none"):
 * the reference serves these layers in bf16, and a recipe that quantises them departs from it.
 * LinearQ takes whatever encoding the container holds; `gdp_ab` is always bf16 (`w_decay_beta`
 * has quant_config None, ML5/gdp.py:739-748).
 *
 * ============================== THE OUTPUT GATE (mamba2) ==============================
 *
 * o_norm is RMSNormGated(1536, eps 1e-5, group 64, norm_before_gate False, silu): the gate comes
 * BEFORE the norm, a group is one head, and the gain is per element ([1536], no +1) (§5). That is
 * Mamba-2's gated norm, so it is nemotronh's three ops: act_mul (silu(z) * o), a gainless rmsnorm
 * over rows of head_v, and mul_weight with the [H * head_v] gain. gdn_gated_rmsnorm does not fit:
 * it norms before the gate and shares one [head_v] gain across heads.
 *
 * Cost of that split: the reference computes silu(z) * o, the norm and the gain in f32 and rounds
 * once to bf16; here silu(z), the product, the normed row and the gained row are each rounded to
 * bf16 (act_mul rounds its activation before the product). Four bf16 roundings where the reference
 * has one, about 2^-9 relative each. A fused gate-then-norm op would remove them.
 *
 * ============================== STATE AND STEPS ==============================
 *
 * Two state caches the architecture declares and binds per layer (rad_bind_layer_kv):
 *
 *   recurrent  RAD_KV_LINEAR, f32, n_head_kv = heads / world, state_dim = { head_v, head_k }
 *              ([64, 128]: S is [value, key], §4 "State"; 768 KiB a layer a sequence at TP1)
 *   conv       RAD_KV_CONV, bf16, n_head_kv = 1, head_dim = conv_dim / world, conv_width 4
 *              (the last 3 raw, pre-conv inputs, §3; 99 KiB a layer a sequence at TP1)
 *
 * A step is sorted decode-first (batch_split): decode sequences run `ple_conv` with num_accepted
 * and gdp_update in `verify` mode (one candidate a row: state_idx column num_accepted - 1 read,
 * each row's state written to its own column), prefill sequences run `ple_conv` with has_init
 * (ctx_lens) and gdp_chunk, which commits only the final state. Both start from zeros at context 0.
 *
 * Speculative decoding. Under max_spec > 0 gdp_update runs in the `anchor` state form (ref_gdp.cpp
 * anchor_head): the core gives a LINEAR group two copies and a six-column state_idx row, so the
 * per-candidate form (one state a column, column t for candidate t) would alias candidates 0..2 onto
 * the committed copy. The anchor keeps the committed state in column 0 (the state before this step's
 * tokens) and one record a token in column 3's copy: the token's decay, and each Householder step's
 * normalised key, value and beta. The next step replays its first num_accepted records onto the
 * anchor, so a rejection resumes from the accepted prefix. A fresh slot's records are zero, which
 * replays as the identity, so prefill needs nothing written. Per-candidate (max_spec 0) is one row a
 * sequence and one column, the form the core gives an unspeculated group.
 *
 * A declare at max_spec > 0 still succeeds, so rad-convert's default (--max-spec 4) writes the MTP
 * head and the head's graph is lint-stepped. The plugin refuses only what it can tell is a serve
 * without a head (mistrallarge5.cpp declare()).
 *
 * Tensor parallelism: whole heads a rank (24 = 12 x 2 = 6 x 4); uneven splits are refused.
 */
#ifndef RAD_BLOCK_GDP_H
#define RAD_BLOCK_GDP_H

#include <arch/rad_linear.h>
#include "rad_gdp_anchor.h"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace rad {
namespace arch {

struct GdpQ {
    /* The release's geometry (params.json `gdp`, §1). Head counts are this rank's. */
    struct Config {
        int64_t n_head      = 0;    /* this rank's heads (24 / world) */
        int64_t n_head_all  = 0;    /* the checkpoint's (24) */
        int64_t head_k      = 128;  /* qk_head_dim */
        int64_t head_v      = 64;   /* v_head_dim */
        int64_t householder = 3;    /* num_householder */
        int64_t conv_width  = 4;    /* conv_kernel_size */
        int64_t chunk       = 64;   /* gdp_chunk's block, in steps (FLA's BT, §7) */
        double  norm_eps    = 1e-5; /* o_norm's eps (norm_eps, §1) */
        double  l2_eps      = 1e-6; /* q/k L2 eps, inside the root (§4) */
        double  lower_bound = -INFINITY; /* gdp.decay.lower_bound (null: -inf; Flash: -20.0) */

        int64_t q_dim()    const { return n_head * head_k; }
        int64_t k_dim()    const { return n_head * householder * head_k; }
        int64_t v_dim()    const { return n_head * householder * head_v; }
        int64_t z_dim()    const { return n_head * head_v; }
        int64_t conv_dim() const { return q_dim() + k_dim() + v_dim(); }
        int64_t in_dim()   const { return conv_dim() + z_dim(); }
        int64_t ab_dim()   const { return n_head + n_head * householder; }
    };

    /* The buffers, declared by the architecture (or by buffers() below). */
    struct Wire {
        ActQ    h{};        /* [max_tok, n_embd]     the normed input, written by the caller */
        rad_buf in   = 0;   /* [max_tok, in_dim]     [q|k|v] pre-conv, then the gate z */
        rad_buf ab   = 0;   /* [max_tok, ab_dim]     decay logits a, then beta logits b */
        rad_buf qkv  = 0;   /* [max_tok, conv_dim]   the convolution's output */
        rad_buf core = 0;   /* [max_tok, z_dim]      the recurrence's output o */
        ActQ    o{};        /* [max_tok, z_dim]      the gated norm's output, wo's input */
        rad_buf out  = 0;   /* [max_tok, n_embd]     wo's output (this rank's partial sum) */
    };

    /* Checkpoint names, Mistral-native (`layers.N.attention.*`, §2). */
    struct Src {
        const char *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo_gate = nullptr;
        const char *w_decay = nullptr, *w_beta = nullptr;
        const char *q_conv = nullptr, *k_conv = nullptr, *v_conv = nullptr;
        const char *a_log = nullptr, *dt_bias = nullptr, *o_norm = nullptr, *wo = nullptr;
        /* All of the above from one prefix, e.g. "layers.0.attention". */
        static Src from(Names& nm, const char* pre) {
            Src s;
            s.wq      = nm.ckpt("%s.wq.weight", pre);
            s.wk      = nm.ckpt("%s.wk.weight", pre);
            s.wv      = nm.ckpt("%s.wv.weight", pre);
            s.wo_gate = nm.ckpt("%s.wo_gate.weight", pre);
            s.w_decay = nm.ckpt("%s.w_decay.weight", pre);
            s.w_beta  = nm.ckpt("%s.w_beta.weight", pre);
            s.q_conv  = nm.ckpt("%s.q_conv1d.weight", pre);
            s.k_conv  = nm.ckpt("%s.k_conv1d.weight", pre);
            s.v_conv  = nm.ckpt("%s.v_conv1d.weight", pre);
            s.a_log   = nm.ckpt("%s.decay.A_log", pre);
            s.dt_bias = nm.ckpt("%s.decay.dt_bias", pre);
            s.o_norm  = nm.ckpt("%s.o_norm.weight", pre);
            s.wo      = nm.ckpt("%s.wo.weight", pre);
            return s;
        }
    };

    Geom        g{};
    Config      cfg{};
    Wire        w{};
    int         layer = 0;
    rad_kvgroup kv_state = 0, kv_conv = 0;

    LinearQ    in{}, out{};
    QuantAct   q_o{};
    rad_weight w_ab = 0, w_conv = 0, w_a_log = 0, w_dt_bias = 0, w_gain = 0;
    rad_op     op_ab = 0, op_conv = 0, op_update = 0, op_chunk = 0;
    rad_op     op_gate = 0, op_norm = 0, op_gain = 0, op_gate_fused = 0, op_ar = 0;
    /* Set before declare when the caller reduces `w.out` itself (a fused residual write). */
    bool       own_reduce = true;
    /* Set at declare when the 4-tap causal conv + SiLU fuses into gdp_update's anchor v64 kernel. */
    bool       fuse_conv = false;
    /* Set at declare when the [a | b] bf16 projection also fuses into gdp_update's anchor v64 kernel. */
    bool       fuse_ab = false;
    /* Set at declare when Mamba-2 gated RMSNorm + FWHT128 int8 quant also fuses into gdp_update. */
    bool       fuse_gate = false;

    /* The transient buffers of Wire at this geometry, `w.h` and `w.out` excepted (the caller's).
     * `i8`/`g8` as ActQ::declare_qs takes them for the out projection's input. */
    static int buffers(RadBuilder* b, Names& nm, const Geom& g, const Config& c, Wire* w,
                       bool i8 = false, int64_t g8 = RAD_SCALE_GROUP) {
        const int64_t T = g.max_tok;
        w->in   = decl_b(b, nm.f("gdp_in"),   RAD_BF16, { T, c.in_dim() });
        w->ab   = decl_b(b, nm.f("gdp_ab"),   RAD_BF16, { T, c.ab_dim() });
        w->qkv  = decl_b(b, nm.f("gdp_qkv"),  RAD_BF16, { T, c.conv_dim() });
        w->core = decl_b(b, nm.f("gdp_core"), RAD_BF16, { T, c.z_dim() });
        w->o.x  = decl_b(b, nm.f("gdp_o"),    RAD_BF16, { T, c.z_dim() });
        if (!w->in || !w->ab || !w->qkv || !w->core || !w->o.x) return RAD_E_INVAL;
        return w->o.declare_pair(b, nm, g, "gdp_o", c.z_dim(), 0, i8, g8,
                                 "gdp_gate_norm_had_quant_i8g");
    }

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, const Config& c, int l,
                 rad_kvgroup state, rad_kvgroup conv, const Wire& wire, const Src& s);
    void step(RadCtx* c, const RadBatch* batch) const;
};

inline int GdpQ::declare(RadBuilder* b, Names& nm, const Geom& geom, const Config& c, int l,
                         rad_kvgroup state, rad_kvgroup conv, const Wire& wire, const Src& s) {
    g = geom;
    cfg = c;
    w = wire;
    layer = l;
    kv_state = state;
    kv_conv = conv;
    if (cfg.n_head < 1 || cfg.n_head_all != cfg.n_head * g.world || cfg.head_k < 1 ||
        cfg.head_k > 128 || cfg.head_v < 1 || cfg.head_v > 128 || cfg.householder < 1 ||
        cfg.householder > 4 || cfg.conv_width < 2 || cfg.chunk < 1 ||
        std::isnan(cfg.lower_bound) || cfg.lower_bound > 0.0) {
        fprintf(stderr, "radiance: gdp: %lld heads a rank of %lld at world %d, head_k %lld, "
                        "head_v %lld, %lld Householder steps is not a geometry this block serves "
                        "(whole heads a rank, dims <= 128, 1..4 steps)\n",
                (long long)cfg.n_head, (long long)cfg.n_head_all, g.world, (long long)cfg.head_k,
                (long long)cfg.head_v, (long long)cfg.householder);
        return RAD_E_UNSUPPORTED;
    }
    if (!w.h.x || !w.in || !w.ab || !w.qkv || !w.core || !w.o.x || !w.out) return RAD_E_INVAL;
    const auto grp = grp_layer(l);
    const int64_t H = cfg.n_head, n = cfg.householder;
    const int64_t qd = cfg.q_dim(), kd = cfg.k_dim(), vd = cfg.v_dim(), zd = cfg.z_dim();
    const int64_t conv_dim = cfg.conv_dim(), ab_dim = cfg.ab_dim();
    RAD_ARCH_TRY(rad_bind_layer_kv(b, l, state));
    RAD_ARCH_TRY(rad_bind_layer_kv(b, l, conv));

    /* Maps before weights: encodings are looked up through the map. */
    const char *ab_n = nm.f("blk.%d.gdp_ab.weight", l), *cv_n = nm.f("blk.%d.gdp_conv1d.weight", l),
               *al_n = nm.f("blk.%d.gdp_a_log", l), *dt_n = nm.f("blk.%d.gdp_dt.bias", l),
               *gn_n = nm.f("blk.%d.gdp_norm.weight", l);
    RAD_ARCH_TRY(map_concat(b, ab_n, { s.w_decay, s.w_beta }, 0));
    RAD_ARCH_TRY(map_concat(b, cv_n, { s.q_conv, s.k_conv, s.v_conv }, 0));
    RAD_ARCH_TRY(map_copy(b, al_n, s.a_log));
    RAD_ARCH_TRY(map_copy(b, dt_n, s.dt_bias));
    RAD_ARCH_TRY(map_copy(b, gn_n, s.o_norm));

    /* [a | b]: one decay row a head, then `householder` beta rows a head (head-major, §2). The
     * two-part split gives a rank its heads' rows of each. */
    w_ab = decl_w(b, ab_n, RAD_BF16, { ab_dim, g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,
                  grp, 0, { H, n * H });
    /* The taps shard with their channels, [q|k|v] in three parts. */
    w_conv = decl_w(b, cv_n, RAD_BF16, { conv_dim, cfg.conv_width }, RAD_ACCESS_PER_TOKEN,
                    RAD_SHARD_ROW, grp, 0, { qd, kd, vd });
    /* bf16 in the checkpoint, f32 in the model (ML5/gdp.py:786-791, ML5/model.py:251-254). */
    w_a_log   = decl_w(b, al_n, RAD_F32, { H }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
    w_dt_bias = decl_w(b, dt_n, RAD_F32, { H }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
    /* Per element, all heads ([1536], used raw: no +1, §5). */
    w_gain    = decl_w(b, gn_n, RAD_F32, { zd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
    if (!w_ab || !w_conv || !w_a_log || !w_dt_bias || !w_gain) return RAD_E_INVAL;

    /* [wq; wk; wv; wo_gate] as one GEMM over the same input (§2 "Fusions": vLLM's wqkv_gate).
     * Four row parts, so a rank owns its heads' slice of each. */
    RAD_ARCH_TRY(in.declare(b, nm, g, nm.f("blk.%d.gdp_in", l), cfg.in_dim(), g.n_embd,
                            RAD_SHARD_ROW, grp, { s.wq, s.wk, s.wv, s.wo_gate }, w.h, w.in, 0,
                            { qd, kd, vd, zd }));
    op_ab = rw(b, RAD_OP(b, "gemm_nt",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", ab_dim),
                                    RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                         RAD_WEIGHTS(w_ab)),
               { w.h.x }, { w.ab });

    /* The short convolution: depthwise, causal, no bias, silu (§3); its window holds raw inputs.
     * ple_conv at dilation one with no residual is exactly that. */
    op_conv = rw(b, RAD_OP(b, "ple_conv",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", conv_dim),
                                      RAD_INT("width", cfg.conv_width), RAD_INT("dilation", 1),
                                      RAD_STR("dtype", "bf16")),
                           RAD_WEIGHTS(w_conv)),
                 { w.in }, { w.qkv });

    const char* on = nm.f("blk.%d.gdp_out", l);
    if (!out.mapped) RAD_ARCH_TRY(out.probe(b, nm, g, on, { s.wo }));
    const bool out_needs_x = out.reads_x && !(w.o.q8_fed && out.probed_i8);
    op_gate = op_norm = op_gain = op_gate_fused = 0;
    if (!out_needs_x && w.o.q8_fed && w.o.q8_rot && w.o.cq() && w.o.cs() && w.o.cg() == 128 &&
        cfg.head_v == 64 && (zd & 127) == 0 && rad_op_declared(b, "gdp_gate_norm_had_quant_i8g")) {
        op_gate_fused = rw(b, RAD_OP(b, "gdp_gate_norm_had_quant_i8g",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", zd),
                                                RAD_INT("head_dim", cfg.head_v),
                                                RAD_F64("eps", cfg.norm_eps),
                                                RAD_INT("group", w.o.cg()),
                                                RAD_STR("dtype", "bf16")),
                                     RAD_WEIGHTS(w_gain)),
                           { w.in, w.core }, { w.o.cq(), w.o.cs() });
    }

    const double scale = 1.0 / std::sqrt((double)cfg.head_k);   /* §4: 128^-0.5 on q^ */
    const char* sf = g.max_spec > 0 ? "anchor" : "per_candidate";
    fuse_conv = cfg.head_k == 128 && cfg.head_v == 64 && cfg.conv_width == 4;
    fuse_ab = fuse_conv && g.n_embd >= 8 && (g.n_embd & 7) == 0 &&
              (!g.dtype || !std::strcmp(g.dtype, "bf16"));
    fuse_gate = fuse_ab && op_gate_fused != 0 && (H % 2 == 0);
    const bool has_lb = std::isfinite(cfg.lower_bound);
    const RadParam pu_gate[] = {
        RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", H), RAD_INT("head_k", cfg.head_k),
        RAD_INT("head_v", cfg.head_v), RAD_INT("householder", n), RAD_F64("scale", scale),
        RAD_F64("l2_eps", cfg.l2_eps), RAD_STR("mode", "verify"), RAD_STR("dtype", "bf16"),
        RAD_STR("state_form", sf), RAD_F64("norm_eps", cfg.norm_eps),
        RAD_F64("lower_bound", cfg.lower_bound)
    };
    const int pu_gate_n = (int)(sizeof pu_gate / sizeof pu_gate[0]) - (has_lb ? 0 : 1);
    const RadParam pu[] = {
        RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", H), RAD_INT("head_k", cfg.head_k),
        RAD_INT("head_v", cfg.head_v), RAD_INT("householder", n), RAD_F64("scale", scale),
        RAD_F64("l2_eps", cfg.l2_eps), RAD_STR("mode", "verify"), RAD_STR("dtype", "bf16"),
        RAD_STR("state_form", sf), RAD_F64("lower_bound", cfg.lower_bound)
    };
    const int pu_n = (int)(sizeof pu / sizeof pu[0]) - (has_lb ? 0 : 1);
    const RadParam pc[] = {
        RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", H), RAD_INT("head_k", cfg.head_k),
        RAD_INT("head_v", cfg.head_v), RAD_INT("householder", n), RAD_INT("chunk", cfg.chunk),
        RAD_F64("scale", scale), RAD_F64("l2_eps", cfg.l2_eps), RAD_STR("dtype", "bf16"),
        RAD_F64("lower_bound", cfg.lower_bound)
    };
    const int pc_n = (int)(sizeof pc / sizeof pc[0]) - (has_lb ? 0 : 1);
    const rad_weight w_decay[2] = { w_a_log, w_dt_bias };
    const rad_weight w_conv_ab[4] = { w_a_log, w_dt_bias, w_conv, w_ab };
    const rad_weight w_conv_ab_gain[5] = { w_a_log, w_dt_bias, w_conv, w_ab, w_gain };
    if (fuse_gate) {
        op_update = rw(b, rad_decl_op(b, "gdp_update", pu_gate, pu_gate_n,
                                      w_conv_ab_gain, 5),
                       { w.in, w.h.x }, { w.o.x, w.o.cq(), w.o.cs() });
    } else if (fuse_ab) {
        op_update = rw(b, rad_decl_op(b, "gdp_update", pu, pu_n, w_conv_ab, 4),
                       { w.in, w.h.x }, { w.core });
    } else if (fuse_conv) {
        const rad_weight w_conv_only[3] = { w_a_log, w_dt_bias, w_conv };
        op_update = rw(b, rad_decl_op(b, "gdp_update", pu, pu_n, w_conv_only, 3),
                       { w.in, w.ab }, { w.core });
    } else {
        op_update = rw(b, rad_decl_op(b, "gdp_update", pu, pu_n, w_decay, 2),
                       { w.qkv, w.ab }, { w.core });
    }
    op_chunk = rw(b, rad_decl_op(b, "gdp_chunk", pc, pc_n, w_decay, 2),
                  { w.qkv, w.ab }, { w.core });

    if (!op_gate_fused) {
        /* The mamba2 gate (see the header): silu(z) * o, the norm over each head's head_v, the gain. */
        op_gate = rw(b, RAD_OP(b, "act_mul",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", zd),
                                          RAD_STR("act", "silu"), RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     { w.in, w.core }, { w.o.x });
        op_norm = rw(b, RAD_OP(b, "rmsnorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * H),
                                          RAD_INT("n", cfg.head_v), RAD_F64("eps", cfg.norm_eps),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     { w.o.x }, { w.o.x });
        op_gain = rw(b, RAD_OP(b, "mul_weight",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", zd),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(w_gain)),
                     { w.o.x }, { w.o.x });
        if (!op_gate || !op_norm || !op_gain) return RAD_E_INVAL;
        if (!out_needs_x) RAD_ARCH_TRY(q_o.declare(b, g, w.o, zd));
    }
    if (!op_ab || !op_conv || !op_update || !op_chunk) return RAD_E_INVAL;
    RAD_ARCH_TRY(out.declare(b, nm, g, on, g.n_embd, zd, RAD_SHARD_COL, grp, { s.wo }, w.o,
                             w.out));
    if (own_reduce && g.world > 1) {
        op_ar = decl_all_reduce(b, g, w.out);
        if (!op_ar) return RAD_E_INVAL;
    }
    return RAD_OK;
}

inline void GdpQ::step(RadCtx* c, const RadBatch* batch) const {
    const RadKVGroupBatch *st = kv_batch(batch, kv_state), *cv = kv_batch(batch, kv_conv);
    if (!st || !cv || !st->state_index || !cv->state_index) {
        rad_step_fail(c, "mistrallarge5 GDP requires recurrent and convolution state indices");
        return;
    }
    const int64_t T = batch->n_tok, S = batch->n_seq;
    const int64_t pitch = st->state_index_pitch > 0 ? st->state_index_pitch : 1;
    const int64_t H = cfg.n_head;
    const int64_t qd = cfg.q_dim(), kd = cfg.k_dim(), vd = cfg.v_dim(), zd = cfg.z_dim();
    const int64_t conv_dim = cfg.conv_dim();

    in.step(c, w.h, w.in, T);

    /* Decode sequences [0, D) over rows [0, DT), then prefill sequences [D, S). Per-sequence
     * arrays are offset; token operands are not, since cu offsets are absolute. */
    int64_t D = 0, DT = 0;
    batch_split(batch, &D, &DT);
    if (!fuse_ab || D < S)
        RAD_ISSUE_N(c, op_ab, T, brows(w.h.x, T), RAD_W(w_ab), brows(w.ab, T));
    for (int verify = 1; verify >= 0; --verify) {
        const int64_t seq0 = verify ? 0 : D, seqs = verify ? D : S - D, rows = verify ? DT : T;
        if (!seqs) continue;
        const RadOperand cu = praw(batch->cu_seqlens + seq0, RAD_I32, seqs + 1);
        const RadOperand init = praw(batch->ctx_lens + seq0, RAD_I32, seqs);
        const RadOperand accepted = verify ? praw(batch->num_accepted, RAD_I32, seqs) : RAD_NONE;
        const RadOperand cidx = praw(cv->state_index + seq0, RAD_I32, seqs);
        const RadOperand idx = praw2(st->state_index + seq0 * pitch, RAD_I32, seqs, pitch);
        if (verify && fuse_gate) {
            const RadOperand q = bcol(w.in, 0, qd, rows), k = bcol(w.in, qd, kd, rows),
                             v = bcol(w.in, qd + kd, vd, rows), z = bcol(w.in, conv_dim, zd, rows);
            RAD_ISSUE_N(c, op_update, rows, q, k, v, RAD_NONE, RAD_NONE, RAD_W(w_a_log),
                        RAD_W(w_dt_bias), kv_cache(kv_state, layer), idx, cu, accepted, init,
                        brows(w.o.x, rows), RAD_W(w_conv), kv_cache(kv_conv, layer), cidx,
                        brows(w.h.x, rows), RAD_W(w_ab), z, RAD_W(w_gain),
                        brows(w.o.cq(), rows), brows(w.o.cs(), rows));
        } else if (verify && fuse_ab) {
            const RadOperand q = bcol(w.in, 0, qd, rows), k = bcol(w.in, qd, kd, rows),
                             v = bcol(w.in, qd + kd, vd, rows);
            RAD_ISSUE_N(c, op_update, rows, q, k, v, RAD_NONE, RAD_NONE, RAD_W(w_a_log),
                        RAD_W(w_dt_bias), kv_cache(kv_state, layer), idx, cu, accepted, init,
                        brows(w.core, rows), RAD_W(w_conv), kv_cache(kv_conv, layer), cidx,
                        brows(w.h.x, rows), RAD_W(w_ab));
        } else if (verify && fuse_conv) {
            const RadOperand a = bcol(w.ab, 0, H, rows), bb = bcol(w.ab, H, H * cfg.householder, rows);
            const RadOperand q = bcol(w.in, 0, qd, rows), k = bcol(w.in, qd, kd, rows),
                             v = bcol(w.in, qd + kd, vd, rows);
            RAD_ISSUE_N(c, op_update, rows, q, k, v, a, bb, RAD_W(w_a_log), RAD_W(w_dt_bias),
                        kv_cache(kv_state, layer), idx, cu, accepted, init, brows(w.core, rows),
                        RAD_W(w_conv), kv_cache(kv_conv, layer), cidx);
        } else {
            const RadOperand a = bcol(w.ab, 0, H, rows), bb = bcol(w.ab, H, H * cfg.householder, rows);
            RAD_ISSUE_N(c, op_conv, rows, bcol(w.in, 0, conv_dim, rows), RAD_W(w_conv),
                        kv_cache(kv_conv, layer), cu, RAD_NONE, cidx, init, accepted,
                        brows(w.qkv, rows));
            const RadOperand q = bcol(w.qkv, 0, qd, rows), k = bcol(w.qkv, qd, kd, rows),
                             v = bcol(w.qkv, qd + kd, vd, rows);
            if (verify)
                RAD_ISSUE_N(c, op_update, rows, q, k, v, a, bb, RAD_W(w_a_log), RAD_W(w_dt_bias),
                            kv_cache(kv_state, layer), idx, cu, accepted, init, brows(w.core, rows));
            else
                RAD_ISSUE_N(c, op_chunk, rows, q, k, v, a, bb, RAD_W(w_a_log), RAD_W(w_dt_bias),
                            kv_cache(kv_state, layer), idx, cu, init, brows(w.core, rows));
        }
    }
    if (op_gate_fused) {
        if (fuse_gate && DT > 0) {
            if (T > DT) {
                const int64_t n_pre = T - DT;
                RAD_ISSUE_N(c, op_gate_fused, n_pre,
                            bcol_at(w.in, DT, cfg.in_dim(), conv_dim, zd, n_pre),
                            brow_slice(w.core, DT, n_pre, zd), RAD_W(w_gain),
                            brow_slice(w.o.cq(), DT, n_pre, zd),
                            brow_slice(w.o.cs(), DT, n_pre, zd / w.o.cg()), RAD_NONE);
            }
        } else {
            RAD_ISSUE_N(c, op_gate_fused, T, bcol(w.in, conv_dim, zd, T), brows(w.core, T),
                        RAD_W(w_gain), brows(w.o.cq(), T), brows(w.o.cs(), T), RAD_NONE);
        }
    } else {
        RAD_ISSUE_N(c, op_gate, T, bcol(w.in, conv_dim, zd, T), brows(w.core, T), brows(w.o.x, T));
        RAD_ISSUE_N(c, op_norm, T * H, brows(w.o.x, T), RAD_NONE, brows(w.o.x, T));
        RAD_ISSUE_N(c, op_gain, T, brows(w.o.x, T), RAD_W(w_gain), brows(w.o.x, T));
        q_o.step(c, T);
    }
    out.step(c, w.o, w.out, T);
    if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.out, T), RAD_NONE);
}

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_GDP_H */
