/* hyv4flash_moe.h -- Hy4-flash's feed-forward: layer 0's dense MLP and the latent MoE of the rest.
 *
 *   dense   y = rmsnorm(down(silu(gate(x)) * up(x)))                       (post_fc2_norm)
 *   MoE     the router scores x in f32 (sigmoid, the correction bias for the selection only,
 *           top-k normalised, times routed_scaling_factor); the routed experts run in the latent
 *           (routed_expert_down_proj in front, routed_expert_up_proj behind) with the clamped
 *           SwiGLU (gate <= limit, |up| <= limit); the shared expert reads x and is unclamped;
 *           y = rmsnorm(routed + shared)                                    (combine_output_norm)
 *
 * The routed arm is MoeQ at the latent's width (nemotronh's LatentMoe arrangement): its input is
 * latent_in's output, its router reads x over Config::router_k, and its gather writes the routed
 * sum back into the latent plane, which latent_out widens. Its router is GlmRouter's, so it
 * declares the router as `blk.<l>.glm_router.weight` / `.correction` (PLAN D10). */
#ifndef HYV4FLASH_MOE_H
#define HYV4FLASH_MOE_H

#include <arch/rad_block_moe_q.h>

#include "hyv4flash_common.h"

namespace hyv4flash {

/* A gated MLP over `x`: gate and up fused (gate rows first), SiLU, down. `ff_w` is this rank's
 * share of the width: gate_up's rows of each half (RAD_SHARD_ROW over two row parts), down's
 * columns (RAD_SHARD_COL); its output is the rank's partial sum. */
struct GatedMlp {
    Lin gate_up{}, down{};
    GateQuant act{};
    rad_buf gu = 0;
    ActQ ff{};
    /* The product's rotated int8 codes written by the gate itself (gated_had_quant_i8g,
     * where down is rotated int8 and libr4d serves it: `ff` carries the codes and
     * down declares no quantiser. Byte-identical to silu_mul followed by had_quant_act_i8g. */
    bool gfuse = false;
    /* The same fold one launch further (decl_gated_fold_iqr, `gemm_nt_q_gated` at i8a8h): the
     * gate_up GEMM's epilogue writes the codes the pair's gated_had_quant_i8g writes, for the rows
     * that row serves (M <= 16, `gated_rows`), and the pair stays for the longer ones. Declared
     * over an IQR gate_up weight only: gemm_iqr_gated decodes that layout. Byte-identical to the
     * pair (docs/OPS.md, "gemm_nt_q_gated"). It writes the codes only, like the fused gate
     * it replaces. */
    rad_op  op_gated = 0;
    int64_t gated_rows = 0;
    /* `feed`: gate_up reads the codes that linear wrote of the same input (Lin::feed). */
    int declare(RadBuilder* b, Names& nm, const Geom& g, const Shape& s, int l, const char* gu_name,
                const char* dn_name, const char* mp, int64_t ff_w, rad_buf x, rad_buf y,
                rad_buf gu_buf, rad_buf ff_buf, const Lin* feed = nullptr,
                const ActQ* in_codes = nullptr, rad_buf* ff_slot = nullptr,
                const char* ff_name = "dense_ff") {
        gu = gu_buf;
        ff = ActQ{};
        ff.x = ff_buf;
        ActQ in{};
        in.x = x;
        const auto grp = grp_layer(l);
        gate_up.feed = feed;
        gate_up.fed_codes = in_codes;   /* the junction's codes of x, taken where the form matches */
        RAD_ARCH_TRY(gate_up.declare(b, nm, g, gu_name, 2 * ff_w, s.n_embd, RAD_SHARD_ROW, grp,
                                     { nm.ckpt("%s.gate_proj.weight", mp),
                                       nm.ckpt("%s.up_proj.weight", mp) },
                                     in, gu, 0, { ff_w, ff_w }));
        gate_up.fed_codes = nullptr;
        const char* dw = nm.f("%s.weight", dn_name);
        RAD_ARCH_TRY(map_linear(b, dw, { nm.ckpt("%s.down_proj.weight", mp) }));
        down.mapped = true;
        const CodeForm fd = code_form(b, dw);
        gfuse = fd.rot && ff_w % fd.g8 == 0 && calib_dir() == nullptr &&
                rad_op_declared(b, "gated_had_quant_i8g");
        if (gfuse) {
            Codes* cs = codes_of(b);
            const Codes::Pair* pr = cs ? cs->get(ff_w, fd.g8, "gated") : nullptr;
            if (!pr) return RAD_E_INVAL;
            ff.q8 = pr->q8;
            ff.s8 = pr->s8;
            ff.g8 = fd.g8;
            ff.q8_fed = ff.q8_rot = true;
            Geom gq = g;
            gq.w_bf16 = false;
            act = GateQuant{};
            /* Only the codes: nothing reads the bf16 product. */
            if (act.declare(b, gq, gu, ff, ff_w, "silu", 0, false) != RAD_OK || !act.op) {
                gfuse = false;
                ff = ActQ{};
                ff.x = ff_buf;
                act = GateQuant{};
            }
        }
        /* The product plane: only the unfused pair reads or writes it, so it is declared
         * here, where the form is settled, and once for the model -- `ff_slot` is the model's, and
         * the first layer that needs the plane declares it for every later one. Both gated MLPs of
         * the model work this way: the dense one (`dense_ff`) and the shared expert of a MoE layer
         * (`moe.shared_ff`), which is a second width and so a second slot. A model that folds every
         * gate of a width charges the arena nothing for it, which is the point: charged for the
         * whole program, the plane sat in the fixed region and cost its size at every step size. */
        if (!gfuse && ff_slot && !*ff_slot) {
            *ff_slot = decl_b(b, nm.f("%s", ff_name), RAD_BF16, { g.max_tok, ff_w });
            if (!*ff_slot) return RAD_E_INVAL;
            ff.x = *ff_slot;
        }
        if (!gfuse) RAD_ARCH_TRY(act.declare(b, g, gu, ff, ff_w, "silu"));
        /* The fold: gate_up, the gate and the codes of the product in one epilogue (the rule every
         * gated MLP shares, gated_fold_iqr_ok). Declared beside the pair, after `act`, so the codes
         * it writes exist; the gate write the codes alone (the fold has no bf16 product) and the
         * library must serve the op (a CPU-only engine keeps the pair). A gate_up whose input codes
         * are fed (the shared expert behind the latent linear, Lin::feed) declares no quantiser, so
         * the fold reads the producer's pair; the others quantise their input in front of it. */
        const ActQ in_fold = gate_up.with_codes(in);
        if (gfuse && !act.want_x && gated_fold_iqr_ok(gate_up, in_fold, ff, in_fold.q8_fed) &&
            rad_op_declared(b, "gemm_nt_q_gated"))
            op_gated = decl_gated_fold_iqr(b, g.max_tok, gate_up.N, gate_up.K, gate_up.w,
                                           gate_up.ws, { in_fold.q8, in_fold.s8 },
                                           { ff.q8, ff.s8 }, &gated_rows);
        down.fed_codes = gfuse ? &ff : nullptr;
        RAD_ARCH_TRY(down.declare(b, nm, g, dn_name, s.n_embd, ff_w, RAD_SHARD_COL, grp,
                                  { nm.ckpt("%s.down_proj.weight", mp) }, ff, y));
        down.fed_codes = nullptr;
        return RAD_OK;
    }
    /* Whether the fold serves rows [r0, r0 + n) (op_gated, gated_rows). */
    bool folds(int64_t n) const { return op_gated && n > 0 && n <= gated_rows; }
    /* gate_up, the gate and its quantiser over rows [r0, r0 + n): the fold where it serves these
     * rows, the pair otherwise. */
    void gate(RadCtx* c, const ActQ& in, int64_t T, int64_t r0, int64_t n) const {
        if (folds(n)) {
            const ActQ a = gate_up.with_codes(in);
            gate_up.quantise(c, a, T, r0, n);   /* nothing when the codes are fed */
            RAD_ISSUE_N(c, op_gated, n, brow_slice(a.q8, r0, n, gate_up.K),
                        brow_slice(a.s8, r0, n, gate_up.K / a.g8), RAD_W(gate_up.w),
                        RAD_W(gate_up.ws), brow_slice(ff.q8, r0, n, down.K),
                        brow_slice(ff.s8, r0, n, down.K / ff.g8));
            return;
        }
        gate_up.step(c, in, gu, T, r0, n);
        act.step(c, gu, T, r0, n);
    }
    void step(RadCtx* c, rad_buf x, rad_buf y, int64_t T) const {
        ActQ in{};
        in.x = x;
        gate(c, in, T, 0, T);
        down.step(c, ff, y, T);
    }
    /* Whether the arm writes only buffers of its own: neither linear quantises for itself, which
     * would write a width's shared code pair (Codes) that another linear in between may use. Fed
     * (or bf16) gate_up -- the fold's quantiser then issues nothing -- and a down fed by the
     * gate's codes (gfuse, which the fold writes too) or bf16. */
    bool writes_own_only() const {
        return (!gate_up.q8 || gate_up.fed) && (!down.q8 || down.fed);
    }
    /* Every buffer the arm writes (gate_up's product, the gate's code planes -- the fold's too --
     * its product, the output, and gate_up's input codes where it quantises them): excluded from
     * sharing when the shared arm is issued ahead of its declared place. */
    int mark_concurrent(RadBuilder* b, rad_buf y) const {
        const rad_buf gq8 = gate_up.fed ? 0 : gate_up.q8, gs8 = gate_up.fed ? 0 : gate_up.s8;
        for (rad_buf v : { gu, y, ff.x, ff.q, ff.s, ff.q8, ff.s8, act.a.x, act.a.q, act.a.s,
                           act.a.q8, act.a.s8, gq8, gs8 })
            if (v) RAD_ARCH_TRY(rad_buf_concurrent(b, v));
        return RAD_OK;
    }
    /* Rows [r0, r0 + n): runs the arm over a row slice. */
    void step(RadCtx* c, rad_buf x, rad_buf y, int64_t T, int64_t r0, int64_t n) const {
        ActQ in{};
        in.x = x;
        gate(c, in, T, r0, n);
        down.step(c, ff, y, T, r0, n);
    }
};

/* The routed arm's activation codes (MoeWire::declare). */
enum { kArmBf16 = 0, kArmE4M3 = 1, kArmI8 = 2 };

/* The routed arm's planes and the shared arm's, shared by every MoE layer. */
struct MoeWire {
    ActQ lat{};          /* [T, latent] latent_in's output, then the routed sum */
    /* The routed sum's rotated int8 codes and scales, where ffn_latent_out takes them and the
     * gather writes them: see Ffn::declare. Empty (g8 0) otherwise. */
    ActQ sum{};
    rad_buf routed = 0;    /* [T, n] latent_out's output, then routed + shared */
    rad_buf sgu = 0;       /* [T, 2 * ff_shared] */
    rad_buf sff = 0;       /* [T, ff_shared]; 0 while every shared arm folds (GatedMlp::declare) */
    rad_buf sout = 0;      /* [T, n] */
    MoeQ::Wire moe{};
    /* The routed arm's activation codes, by the experts' format (Ffn::arm): none for bf16
     * experts; for the codebook forms (w4nl64a8h, w5nl64a8h, w6nl64a8h) the rotated E4M3 pairs of
     * the latent (`hr`, had_quant_act_fp8) and of the clamped product (`eff`); for int8 and IQR
     * experts their rotated int8 pairs (had_quant_act_i8g), with the product's E4M3 pair beside
     * it for a codebook down projection behind a trellis gate_up. The latent's own E4M3 pair is
     * declared for MoeQ's prepared-input check and read by nothing: the routed GEMMs read `hr`. */
    int declare(RadBuilder* b, Names& nm, const Shape& s, const Geom& g, int arm) {
        /* The rank's experts and width (whole experts: n_expert_r of the full width; sliced: all
         * of them, n_ff_exp_r wide); the router scores all of them. */
        const int64_t T = g.max_tok, k = s.top_k, F = s.n_ff_exp_r, L = s.latent;
        auto bf = [&](const char* n, std::initializer_list<int64_t> shape) {
            return decl_b(b, nm.f("%s", n), RAD_BF16, shape);
        };
        lat.x = bf("moe.latent", { T, L });
        routed = bf("moe.routed", { T, s.n_embd });
        sgu = bf("moe.shared_gate_up", { T, 2 * s.n_ff_shared_r });
        /* `sff` -- the shared expert's product plane -- is not declared here: only an
         * unfused shared arm reads or writes it, so GatedMlp::declare takes the slot and declares
         * it at the first layer that needs it. Declared on the wire it was charged for the whole
         * program, and the fixed region carried it at every step size. */
        sout = bf("moe.shared_out", { T, s.n_embd });
        auto& w = moe;
        w.logits = decl_b(b, nm.f("moe.router_logits"), RAD_F32, { T, s.n_expert });
        w.ids = decl_b(b, nm.f("moe.expert_ids"), RAD_I32, { T, k });
        w.ew = decl_b(b, nm.f("moe.expert_weights"), RAD_F32, { T, k });
        w.eoff = decl_b(b, nm.f("moe.expert_offsets"), RAD_I32, { s.n_expert_r + 1 });
        /* the model's routing table (rad_route_table), a row a layer at the model's expert
         * count -- the core's pitch, whatever share of the experts this rank computes -- each
         * router writing its layer's row (Wire::ecnt_pitch), so a report copies nothing. PERSIST:
         * no declared op reads the counts (the report is a handoff, not an op), so as a transient
         * a later buffer could alias them and a wide prefill chunk would corrupt the heat counts
         * (qwen4exp_fp8.cpp's moe_ecnt). */
        w.ecnt = decl_b(b, nm.f("moe.expert_counts"), RAD_I32, { s.n_layer, s.n_expert },
                        RAD_BUF_PERSIST);
        if (w.ecnt) RAD_ARCH_TRY(rad_route_table(b, w.ecnt));
        w.ecnt_pitch = s.n_expert;
        w.sorted = decl_b(b, nm.f("moe.expert_sorted"), RAD_I32, { T * k });
        /* The sort's inverse table, so `moe_scatter_inv` writes the gather's slot table and
         * `moe_gather_inv` reads it: without it a pass above the gather's self-scan bound adds two
         * prepass launches and loses the chained form. */
        w.inv = decl_b(b, nm.f("moe.expert_slot"), RAD_I32, { T * k });
        w.egu = bf("moe.expert_gate_up", { T * k, 2 * F });
        w.eff.x = bf("moe.expert_ff", { T * k, F });
        w.edn = bf("moe.expert_down", { T * k, L });
        if (arm != kArmBf16) {
            Geom gq = g;
            gq.w_bf16 = false;
            const bool i8 = arm == kArmI8;
            /* The latent's E4M3 pair stays for every quantised arm: MoeQ::declare refuses a wire
             * whose latent carries no codes (checked whether it is arena nothing reads -- it
             * is, and the block still asks for it). */
            RAD_ARCH_TRY(lat.declare_qs(b, nm, gq, nm.f("moe.latent"), L));
            RAD_ARCH_TRY(w.hr.declare_qs(b, nm, gq, nm.f("moe.latent_rot"), L, 0, i8, !i8));
            w.hr.q8_fed = w.hr.q8_rot = i8;
            /* tried to drop this E4M3 pair for an int8 arm: the fused SwiGLU writes the
             * rotated int8 pair the down projection reads, so no op of the declared plan names it,
             * and the plan dump counts it as arena. It stays: MoeQ's own rule asks for it
             * (`down_codebook_fp8` / `down_supported`, arch/common/rad_block_moe_q.h), which also
             * carries the mixed recipe of an IQR gate_up behind a w6 down. Same finding as the
             * latent's pair a few lines above -- the block is asked, the plan is not. */
            RAD_ARCH_TRY(w.eff.declare_qs(b, nm, gq, nm.f("moe.expert_ff"), F, T * k, i8, true));
            w.eff.q8_fed = w.eff.q8_rot = i8;
        }
        return lat.x && routed && sgu && sout && w.logits && w.ids && w.ew && w.eoff &&
                       w.ecnt && w.sorted && w.egu && w.eff.x && w.edn
                   ? RAD_OK
                   : RAD_E_INVAL;
    }
};

struct Ffn {
    bool moe_layer = false;
    Geom g{};
    int layer = 0;
    int64_t n_embd = 0;
    rad_buf xf = 0, yf = 0;
    /* dense */
    GatedMlp mlp{};
    rad_buf mo = 0;
    /* MoE */
    MoeWire w{};
    Lin lat_in{}, lat_out{};
    /* The latent's E4M3 codes for unrotated 4-bit experts (w4a8, Hy4.1-flash-INT4), written behind
     * lat_in: MoeQ writes the rotated pair itself (`hr`) and reads this one as its producer's. */
    rad_op op_lat_q = 0;
    void quant_latent(RadCtx* c, int64_t r0, int64_t n) const {
        const int64_t L = lat_in.N;
        if (op_lat_q && n > 0)
            RAD_ISSUE_N(c, op_lat_q, n, brow_slice(w.lat.x, r0, n, L), brow_slice(w.lat.q, r0, n, L),
                        brow_slice(w.lat.s, r0, n, scale_groups(L)));
    }
    MoeQ moe{};
    GatedMlp shared{};
    /* When true, the shared arm is issued ahead of lat_out and its buffers are marked
     * concurrent at declare. */
    bool shared_side = false;
    rad_op op_join = 0, op_ar = 0;
    rad_weight post_gain = 0;
    rad_op op_post_norm = 0;
    Tap t_logits{}, t_ids{}, t_w{}, t_routed_in{}, t_experts_out{}, t_routed_out{}, t_shared{},
        t_out{};

    /* The routed arm's format, read from layer l's first expert this rank maps before any buffer
     * is declared (Ffn::arm then picks the codes the arm reads). */
    static int probe(RadBuilder* b, Names& nm, const Shape& s, int l, MoeQ::Src* src) {
        const char* mp = nm.ckpt("model.layers.%d.mlp", l);
        MoeQ::Config& c = src->cfg;
        c.n_expert = c.n_expert_all = s.n_expert;
        c.top_k = s.top_k;
        c.n_ff_exp = s.n_ff_exp;
        c.n_ff_shared = 0;            /* the shared expert reads x: this file's */
        c.sigmoid_router = 1;
        c.router_fuse = 1;
        c.swiglu_quant = 1;
        c.norm_topk = s.norm_topk;
        c.route_scale = s.route_scale;
        c.n_group = 1;
        c.topk_group = 1;
        c.swiglu_limit = s.swiglu_limit;
        c.router_k = s.n_embd;
        c.no_reduce = 1;
        /* Only a layer inside --calib-layers taps, as the trunk's CalibFull::records; without it,
         * RADIANCE_CALIB_LAYERS decides (calib_layer_on). A layer outside keeps no per-expert Grams on
         * the host (128 experts x 4.7 MB a layer and rank at TP4). */
        const bool in_window = s.calib_hi > 0 ? l >= s.calib_lo && l < s.calib_hi : calib_layer_on(l);
        c.calib = calib_dir() != nullptr && in_window ? 1 : 0;
        /* The first expert this rank maps (whole experts; the probe reads its format). */
        c.probed_expert = (int64_t)s.rank * (s.n_expert / s.world);
        src->norm = nullptr;          /* the input is the latent, prepared here */
        src->router = nm.ckpt("%s.gate.weight", mp);
        src->router_bias = nm.ckpt("%s.gate.e_score_correction_bias", mp);
        /* The stacked experts: gate_up [E, 2 * ff, latent] gate rows first, down [E, latent, ff]. */
        src->experts_gate_up = nm.ckpt("%s.experts.gate_up_proj", mp);
        src->experts_down = nm.ckpt("%s.experts.down_proj", mp);
        RAD_ARCH_TRY(MoeQ::probe(b, nm, l, *src, &c));
        return RAD_OK;
    }

    /* The routed experts' placement over the ranks, after the probe: whole experts a
     * rank for bf16 experts (MoeQ serves a plain expert whole) and for a calibration run (a
     * Hessian spans an expert's whole K: TP4 run, 128 of 512 a rank), else a slice
     * of every expert's width in whole 128-column groups (the quantised serving form, 768 / 384 at
     * TP2 / TP4). Every MoE layer has the same experts, so the placement is the model's.
     * `whole`: the caller's choice by the probed format and the calibration switch. */
    static int place(Shape& s, bool whole) {
        s.n_expert_r = s.n_expert;
        s.expert_base = 0;
        s.n_ff_exp_r = s.n_ff_exp;
        s.experts_whole = true;
        if (s.world <= 1) return RAD_OK;
        if (whole) {
            if (s.n_expert % s.world) {
                fprintf(stderr, "radiance: hyv4flash: %lld routed experts do not split whole over "
                                "%d ranks\n", (long long)s.n_expert, s.world);
                return RAD_E_UNSUPPORTED;
            }
            s.n_expert_r = s.n_expert / s.world;
            s.expert_base = (int64_t)s.rank * s.n_expert_r;
            return RAD_OK;
        }
        if (s.n_ff_exp % ((int64_t)RAD_SCALE_GROUP * s.world)) {
            fprintf(stderr, "radiance: hyv4flash: the routed experts' %lld columns do not split "
                            "over %d ranks in whole %d-column groups\n",
                    (long long)s.n_ff_exp, s.world, RAD_SCALE_GROUP);
            return RAD_E_UNSUPPORTED;
        }
        s.n_ff_exp_r = s.n_ff_exp / s.world;
        s.experts_whole = false;
        return RAD_OK;
    }
    /* A layer's routed-arm configuration for the placement. */
    static void apply(const Shape& s, MoeQ::Config& c) {
        c.n_expert = s.n_expert_r;
        c.n_expert_all = s.n_expert;
        c.expert_base = s.expert_base;
        c.n_ff_exp = s.n_ff_exp_r;
    }

    /* The codes a layer's routed arm reads (MoeQ::probe's format): int8 and IQR experts read
     * rotated int8, the codebook forms rotated E4M3. */
    static int arm(const MoeQ::Src& src) {
        const MoeQ::Config& c = src.cfg;
        if (c.expert_bf16) return kArmBf16;
        return c.expert_i8 || c.expert_iqr ? kArmI8 : kArmE4M3;
    }

    /* the mapped latent_in's code form (a MoE layer's first linear over the junction's xn),
     * so the junction in front can decide to write the codes. */
    CodeForm premap_in(RadBuilder* b, Names& nm, const Shape& s, int l) {
        if (!s.is_moe[(size_t)l]) return CodeForm{};
        const char* mp = nm.ckpt("model.layers.%d.mlp", l);
        const char* wn = nm.f("blk.%d.ffn_latent_in.weight", l);
        if (map_linear(b, wn, { nm.ckpt("%s.routed_expert_down_proj.weight", mp) }) != RAD_OK)
            return CodeForm{};
        lat_in.mapped = true;
        return code_form(b, wn);
    }

    /* `in_codes`: the rotated int8 codes of `x` the junction in front writes.
     * `shared_ff` is the model's slot for the shared expert's product plane, the same arrangement as
     * `dense_ff`: this Ffn is one layer's and copies the wire each layer, so the slot cannot live on
     * its own copy -- it is the model's, and the first layer whose shared arm is unfused declares
     * the plane into it for every later one. */
    int declare(RadBuilder* b, Names& nm, const Shape& s, const Geom& geom, int l, rad_buf x,
                rad_buf y, const MoeWire& wire, rad_buf dense_gu, rad_buf* dense_ff,
                rad_buf dense_out, MoeQ::Src* src, const ActQ* in_codes = nullptr,
                rad_buf* shared_ff = nullptr) {
        g = geom;
        layer = l;
        n_embd = s.n_embd;
        moe_layer = s.is_moe[(size_t)l] != 0;
        xf = x;
        yf = y;
        const int64_t T = g.max_tok;
        const auto grp = grp_layer(l);
        const char* mp = nm.ckpt("model.layers.%d.mlp", l);
        auto act = [](rad_buf v) {
            ActQ a{};
            a.x = v;
            return a;
        };
        rad_buf sum = 0;
        const char* post_src = nullptr;
        if (!moe_layer) {
            mo = dense_out;
            RAD_ARCH_TRY(mlp.declare(b, nm, g, s, l, nm.f("blk.%d.ffn_gate_up", l),
                                     nm.f("blk.%d.ffn_down", l), mp, s.n_ff_r, xf, mo, dense_gu,
                                     dense_ff ? *dense_ff : 0, nullptr, nullptr, dense_ff));
            sum = mo;
            post_src = nm.ckpt("%s.post_fc2_norm.weight", mp);
        } else {
            w = wire;
            /* The checkpoint names the latent pair by direction in width: routed_expert_down_proj
             * narrows x into the latent in front of the experts, routed_expert_up_proj widens their
             * sum back. */
            /* The latent's and the shared expert's gate_up read x: one quantiser (Lin::feed). */
            lat_in.lead = "ffn_in";
            lat_in.fed_codes = in_codes;
            RAD_ARCH_TRY(lat_in.declare(b, nm, g, nm.f("blk.%d.ffn_latent_in", l), s.latent,
                                        s.n_embd, RAD_SHARD_NONE, grp,
                                        { nm.ckpt("%s.routed_expert_down_proj.weight", mp) },
                                        act(xf), w.lat.x));
            lat_in.fed_codes = nullptr;
            op_lat_q = 0;
            if (!src->cfg.expert_bf16 && !src->cfg.expert_rot) {
                op_lat_q = decl_quant_act(b, "quant_act_fp8", T, s.latent, RAD_SCALE_GROUP, w.lat.x,
                                          w.lat.q, w.lat.s);
                HY4_NEED(op_lat_q, "quant_act_fp8");
            }
            Geom ge = g;
            ge.n_embd = s.latent;
            ge.n_ff_all = s.n_ff_exp;
            ge.n_ff = s.n_ff_exp_r;
            MoeQ::Wire mw = w.moe;
            mw.h = w.lat;
            mw.route = xf;
            /* the gather writes the sum's rotated int8 codes in the launch that sums it, and
             * ffn_latent_out reads them in place of its own quantiser, where that linear's weight is
             * rotated int8 at a group the latent divides (probed here, as lat_in's is above; the
             * linear checks the form again and quantises for itself if it disagrees). The pair is the
             * trunk's, shared by every layer of this width and group (Codes). */
            /* Quantised experts read their codes (MoeWire); bf16 ones the bf16 plane. */
            ge.w_bf16 = src->cfg.expert_bf16 != 0;
            RAD_ARCH_TRY(moe.declare(b, nm, ge, l, mw, *src, false, false));
            RAD_ARCH_TRY(lat_out.declare(b, nm, g, nm.f("blk.%d.ffn_latent_out", l), s.n_embd,
                                         s.latent, RAD_SHARD_NONE, grp,
                                         { nm.ckpt("%s.routed_expert_up_proj.weight", mp) }, w.lat,
                                         w.routed));
            lat_out.fed_codes = nullptr;
            RAD_ARCH_TRY(shared.declare(b, nm, g, s, l, nm.f("blk.%d.ffn_gate_up_shexp", l),
                                        nm.f("blk.%d.ffn_down_shexp", l),
                                        nm.ckpt("%s.shared_experts", mp), s.n_ff_shared_r, xf,
                                        w.sout, w.sgu, shared_ff ? *shared_ff : 0, &lat_in, in_codes,
                                        shared_ff, "moe.shared_ff"));
            /* Issued inside MoeQ's pass, ahead of their declared place behind latent_out, the
             * arm's buffers are excluded from sharing (SideOps' rule). It reads x's codes (or x),
             * which nothing in the routed span writes, and writes only its own buffers. */
            shared_side = shared.writes_own_only();
            if (shared_side) RAD_ARCH_TRY(shared.mark_concurrent(b, w.sout));
            op_join = mk(b, "add",
                         { RAD_RANGE("M", 1, T), RAD_INT("n", s.n_embd), RAD_STR("dtype", "bf16") },
                         {}, { w.routed, w.sout }, { w.routed });
            HY4_NEED(op_join, "add");
            sum = w.routed;
            post_src = nm.ckpt("%s.combine_output_norm.weight", mp);
            RAD_ARCH_TRY(t_logits.declare(b, nm, T, "router_logits", l, RAD_F32, s.n_expert,
                                          w.moe.logits));
            RAD_ARCH_TRY(t_ids.declare(b, nm, T, "router_topk_idx", l, RAD_I32, s.top_k,
                                       w.moe.ids));
            RAD_ARCH_TRY(t_w.declare(b, nm, T, "router_topk_w", l, RAD_F32, s.top_k, w.moe.ew));
            RAD_ARCH_TRY(t_routed_in.declare(b, nm, T, "moe_routed_in", l, RAD_BF16, s.latent,
                                             w.lat.x));
            /* The arms' outputs are a rank's partial sums: tapped at one rank. */
            if (s.world == 1) {
                RAD_ARCH_TRY(t_experts_out.declare(b, nm, T, "moe_experts_out", l, RAD_BF16,
                                                   s.latent, w.lat.x));
                RAD_ARCH_TRY(t_routed_out.declare(b, nm, T, "moe_routed_out", l, RAD_BF16,
                                                  s.n_embd, w.routed));
                RAD_ARCH_TRY(t_shared.declare(b, nm, T, "moe_shared_out", l, RAD_BF16, s.n_embd,
                                              w.sout));
            }
        }
        /* One reduction a block, before the sandwich norm: the dense MLP's partial, or the routed
         * arm's (the rank's experts, widened by the replicated latent_out) plus the shared
         * expert's slice (MoeQ runs with no_reduce). */
        {
            int rc = RAD_OK;
            op_ar = decl_all_reduce(b, g, s.n_embd, sum, &rc);
            RAD_ARCH_TRY(rc);
        }
        /* One role, one declared name: the dense layer's sandwich norm is the layer's
         * (`post_fc2_norm`), a MoE layer's the block's (`combine_output_norm`). */
        post_gain = decl_f32(b, nm.f("blk.%d.ffn_post_norm.weight", l), post_src, { s.n_embd },
                             grp);
        if (!post_gain) return RAD_E_INVAL;
        op_post_norm = decl_rmsnorm(b, T, s.n_embd, s.eps, post_gain, sum, yf);
        HY4_NEED(op_post_norm, "rmsnorm");
        RAD_ARCH_TRY(t_out.declare(b, nm, T, "mlp_out", l, RAD_BF16, s.n_embd, yf));
        return RAD_OK;
    }

    /* The junction's operands: the reduction's message and the addend in front of it. */
    rad_buf junction_a() const { return moe_layer ? w.routed : mo; }
    rad_buf junction_b() const { return moe_layer ? w.sout : 0; }
    /* `fused_tail`: stop in front of the join; the layer's Junction runs it, the reduction and
     * the sandwich norm (and tail_taps() the tap behind them). */
    void tail_taps(RadCtx* c, int64_t T) const { t_out.step(c, brows(yf, T), T); }
    bool step(RadCtx* c, const RadBatch* batch, bool fused_tail = false) const {
        const int64_t T = batch->n_tok;
        auto act = [](rad_buf v) {
            ActQ a{};
            a.x = v;
            return a;
        };
        rad_buf sum = mo;
        if (!moe_layer) {
            mlp.step(c, xf, mo, T);
            if (fused_tail) return true;
        } else {
            lat_in.step(c, act(xf), w.lat.x, T);
            quant_latent(c, 0, T);
            t_routed_in.step(c, brows(w.lat.x, T), T);
            if (shared_side) {
                /* The shared arm behind the router's and the routed GEMMs' launches. */
                moe.step(c, batch);
                shared.step(c, xf, w.sout, T);
            } else {
                moe.step(c, batch);
            }
            t_logits.step(c, brows(w.moe.logits, T), T);
            t_ids.step(c, brows(w.moe.ids, T), T);
            t_w.step(c, brows(w.moe.ew, T), T);
            t_experts_out.step(c, brows(w.lat.x, T), T);
            lat_out.step(c, w.lat, w.routed, T);
            t_routed_out.step(c, brows(w.routed, T), T);
            if (!shared_side) shared.step(c, xf, w.sout, T);
            t_shared.step(c, brows(w.sout, T), T);
            if (fused_tail) return true;
            RAD_ISSUE_N(c, op_join, T, brows(w.routed, T), brows(w.sout, T), brows(w.routed, T));
            sum = w.routed;
        }
        issue_all_reduce(c, op_ar, sum, T, n_embd);
        RAD_ISSUE_N(c, op_post_norm, T, brows(sum, T), RAD_W(post_gain), brows(yf, T));
        t_out.step(c, brows(yf, T), T);
        return true;
    }
};

}  // namespace hyv4flash
#endif
