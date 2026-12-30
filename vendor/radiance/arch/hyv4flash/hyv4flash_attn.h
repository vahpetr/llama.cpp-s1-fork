/* hyv4flash_attn.h -- Hy4-flash's gated MLA with a learned sink, both layer kinds.
 *
 *   q   = q_b(rmsnorm(q_a(x)))            served as two linears over q_b's rows, the heads' nope
 *                                         rows and their rope rows (as bailing_hybrid does)
 *   row = [rmsnorm(kv_a(x)[:L]) | rope(kv_a(x)[L:])]   the cache row, one KV head of (L + R) / 2
 *   g   = attn_gate(x)                    heads * v wide, acting after the expansion
 *   o   = rmsnorm(o_proj(ao * sigmoid(g)))
 *
 * The attention itself takes one of two paths:
 *   absorbed      q_nope through kv_b's key rows into the latent (mla_project_kv absorb), the
 *                 latent attention over the paged cache (mla_attn_paged_sink, or mla_attn_sel_sink
 *                 over the indexer's table), the latent expanded through kv_b's value rows
 *   non-absorbed  the step's latent rows through kv_b (a GEMM), split into per-head keys and
 *                 values (mla_kv_split), dense attention with the sink (attn_kv_sink)
 * Decode and verify rows are absorbed, through an instance of the latent attention declared with
 * `stable 1` (a row's bytes independent of the step's other rows and streams: verify == decode at
 * any stream count); the absorbed prefill rows use a second, `stable 0`. A step whose prefill sequences all start at position 0
 * (nothing of them cached) runs those rows non-absorbed, unless the sparse layers select (context
 * past the dense limit), which is absorbed for every row. RADIANCE_HY4_PREFILL=absorbed sends every
 * row down the absorbed path. A prefill row with a cached prefix is absorbed too: gathering the
 * cached rows back into a contiguous key block is not built (no op serves the paged read).
 *
 * The sparse layers' indexer (hyv4flash_indexer.h) runs between the cache store and the
 * attention.
 *
 * Streamed KV (docs/KV-STREAMING.md, --kv-resident): the sparse latent group may stream, as GLM's
 * MLA does (rad_block_glm_mla.h). Its store writes the host mirror always and the ring slot where
 * the block is resident (kv_store_streamed), and on a pass bound to the ring (a decode or verify
 * pass) the selection is resolved between qsa_select and the attention (kv_resolve: misses copied
 * in from the mirror, `sel` rewritten from block ids to ring slots). Such a pass always attends
 * through the selection, also at or below the dense limit: there every closed group is selected
 *, which is the dense result, and the dense kernel would read block ids as
 * ring slots. A pass on the stage (prefill, mixed) reads block ids as the resident path does. The
 * sliding group is a window and never streams; the indexer's key cache is read whole every step
 * and stays resident (rad_kv_group_dense_read). */
#ifndef HYV4FLASH_ATTN_H
#define HYV4FLASH_ATTN_H

#include "hyv4flash_common.h"

#include <cassert>

namespace hyv4flash {

/* What a step's attention does, decided once a step on the host (every layer and rank agrees). */
struct StepPlan {
    int64_t T = 0, S = 0, D = 0, DT = 0, P = 0;
    bool nonabs = false;   /* the prefill rows [DT, T) run non-absorbed */
    bool select = false;   /* the sparse layers attend through the indexer's selection */
    int64_t live = 0;      /* the indexer's live block columns */
};

/* Consecutive original rows can move in one launch. Query projections read the original
 * norm/codes and write compact Q. The cache projections still read the whole chunk. */
struct QueryRows {
    const int32_t* ids = nullptr;
    int64_t n = 0;
    /* Device: the retained prefill queries' bounds rebased to 0 (the prefill_tail derivation's
     * prefill_cu, located by TailLayout in hyv4flash.cpp). Null on a full pass, whose query
     * bounds are the key bounds, the trunk's once-a-step rebase (w.cu_p). */
    const int32_t* pf_cu = nullptr;
    template<class F> void spans(F f) const {
        if (!ids) { if (n) f(0, 0, n); return; }
        for (int64_t i = 0; i < n;) {
            int64_t end = i + 1;
            while (end < n && ids[end] == ids[i] + end - i) ++end;
            f(ids[i], i, end - i);
            i = end;
        }
    }
};

/* The planes of one attention geometry, shared by its layers. */
struct AttnWire {
    rad_buf qa = 0;       /* [T, q_lora] q_a's output, normed in place (HF's q_resid) */
    rad_buf qa_raw = 0;   /* [T, q_lora] q_a's output in front of a fused norm (Attn::qfuse); declared
                             by the first layer that fuses */
    rad_buf q_whole = 0;  /* [T, H, nope + R] a q_b kept whole (Attn::q_b); declared by the first
                             layer that has one */
    rad_buf q_nope = 0;   /* [T, H*nope] */
    rad_buf q_rope = 0;   /* [T, H*R] rotated in place */
    rad_buf row = 0;      /* [T, L + R] the cache row */
    rad_buf q_lat = 0;    /* [T, H*L] the absorbed query */
    rad_buf lat = 0;      /* [T, H*L] the latent attention's output */
    rad_buf q_full = 0;   /* [T, H, nope + R] the non-absorbed query */
    rad_buf latc = 0;     /* [T, L] the normed latent, contiguous (a GEMM reads whole rows) */
    rad_buf kvb = 0;      /* [T, H*(nope + v)] kv_b over the step's latent rows */
    rad_buf k = 0;        /* [T, H*(nope + R)] */
    rad_buf v = 0;        /* [T, H*v] */
    rad_buf ao = 0;       /* [T, H*v] the attention's output */
    rad_buf gate = 0;     /* [T, H*v] attn_gate's logits */
    rad_buf ag = 0;       /* [T, H*v] gated */
    rad_buf o = 0;        /* [T, n] o_proj's output */
    rad_buf cu_p = 0;     /* [max_seqs + 1] i32: the prefill sequences' bounds rebased to 0; the
                             model's one buffer, written once a step by Model::op_rebase,
                             read by every layer of both geometries */
    int declare(RadBuilder* b, Names& nm, const Shape& s, const AttnGeom& a, int64_t T,
                rad_buf cu_prefill, const char* tag) {
        auto bf = [&](const char* n, std::initializer_list<int64_t> shape) {
            return decl_b(b, nm.f("%s.%s", tag, n), RAD_BF16, shape);
        };
        const int64_t H = a.heads, L = s.kv_lora, R = a.qk_rope;
        qa = bf("q_a", { T, s.q_lora });
        q_nope = bf("q_nope", { T, H * a.qk_nope });
        q_rope = bf("q_rope", { T, H * R });
        row = bf("kv_row", { T, L + R });
        q_lat = bf("q_latent", { T, H * L });
        lat = bf("attn_latent", { T, H * L });
        q_full = bf("q_full", { T, H, a.qk() });
        latc = bf("latent", { T, L });
        kvb = bf("kv_b", { T, a.kv_width() });
        k = bf("k", { T, H * a.qk() });
        v = bf("v", { T, H * a.v });
        ao = bf("attn_value", { T, a.v_width() });
        gate = bf("attn_gate", { T, a.v_width() });
        ag = bf("attn_gated", { T, a.v_width() });
        o = bf("o_proj", { T, s.n_embd });
        cu_p = cu_prefill;
        return qa && q_nope && q_rope && row && q_lat && lat && q_full && latc && kvb && k && v && ao &&
                       gate && ag && o && cu_p
                   ? RAD_OK
                   : RAD_E_INVAL;
    }
};

struct Indexer;   /* hyv4flash_indexer.h */

struct Attn {
    Shape s{};
    AttnGeom a{};
    AttnWire w{};
    Geom g{};
    int layer = 0;
    bool sliding = false;
    int64_t bs = 0, window = 0;
    rad_buf xa = 0, ya = 0;
    rad_kvgroup kv = 0;
    Lin q_a{}, q_nope{}, q_rope{}, kv_a{}, gate{}, out{};
    /* q_b as one linear, where its form does not cut inside a head: block fp8 keeps a scale a 128
     * rows, a whole head's nope and rope parts, so the GEMM runs over whole heads and its output is
     * copied apart (as the draft layers do). */
    Lin q_b{};
    bool q_one = false;
    rad_op op_qb_n = 0, op_qb_r = 0;
    rad_weight qa_gain = 0, kv_gain = 0, post_gain = 0, kv_b = 0, sinks = 0;
    rad_op op_qa_norm = 0, op_kv_norm = 0, op_q_rope = 0, op_k_rope = 0, op_store = 0;
    /* The q residual's norm writes q_nope's and q_rope's rotated int8 codes in its pass
     * (rmsnorm_had_quant_i8g): q_a then writes `qa_raw`, the norm `qa` and the
     * codes `qcodes`. */
    bool qfuse = false;
    ActQ qcodes{};
    rad_buf qa_out = 0;   /* q_a's output: w.qa (normed in place) or, behind the fused norm, qa_raw */
    rad_op op_store_stream = 0, op_resolve = 0;   /* a streamed sparse group (--kv-resident) */
    rad_op op_row_front = 0;   /* the cache row's norm, rotary and store in one launch */
    /* The latent attention twice: decode-class rows (decode and verify,
     * [0, DT)) with `stable 1`, whose bytes do not depend on the step's other rows or streams, and
     * prefill rows ([DT, T)) with `stable 0`, the fast form. */
    rad_op op_absorb = 0, op_paged = 0, op_paged_pf = 0, op_sel = 0, op_sel_pf = 0, op_expand = 0;
    rad_op op_lat_copy = 0, op_kvb = 0, op_split = 0, op_qn_copy = 0, op_qr_copy = 0, op_dense = 0;
    rad_op op_gate = 0, op_post_norm = 0, op_ar = 0;
    rad_op op_expand_gate = 0;   /* the expansion with the gate folded in, where a library has it */
    /* the expansion, the gate and the rotated int8 codes attn_output reads, in one launch, for
     * decode-class steps (at most kFuseRows rows, every row absorbed); `out` then issues no quantiser. */
    rad_op op_expand_quant = 0;
    /* MB=4 tiled kv_expand_gate_quant covers prefill chunks up to 4096 rows. */
    static constexpr int64_t kFuseRows = 4096;
    Tap t_in_norm{}, t_q_resid{}, t_kv_latent{}, t_kv_rope{}, t_gate{}, t_o_proj{}, t_out{};

    /* maps the three linears that read the attention norm's output (q_a, kv_a, the gate) and
     * returns the code form of q_a's weight, so the junction in front can decide whether to write the
     * codes they read (the form comes from the mapped weight). Declare then skips the mapping. */
    CodeForm premap_in(RadBuilder* bld, Names& nm, const Shape& shape, int l, const char* ap) {
        q_a.mapped = kv_a.mapped = gate.mapped = false;
        if (map_linear(bld, nm.f("blk.%d.attn_q_a.weight", l), { nm.ckpt("%s.q_a_proj.weight", ap) }) !=
                RAD_OK ||
            map_linear(bld, nm.f("blk.%d.attn_kv_a.weight", l),
                       { nm.ckpt("%s.kv_a_proj_with_mqa.weight", ap) }) != RAD_OK ||
            map_linear(bld, nm.f("blk.%d.attn_gate.weight", l), { nm.ckpt("%s.linear_gate.weight", ap) }) !=
                RAD_OK)
            return CodeForm{};
        q_a.mapped = kv_a.mapped = gate.mapped = true;
        (void)shape;
        return code_form(bld, nm.f("blk.%d.attn_q_a.weight", l));
    }

    /* `ap` is the checkpoint's `model.layers.<l>.self_attn`. `group` is the layer's latent KV
     * group, declared by the caller right before this (its block size is this layer's ops').
     * `in_codes`: the rotated int8 codes of `in` the junction in front writes. */
    int declare(RadBuilder* b, Names& nm, const Shape& shape, const Geom& geom, int l,
                bool is_sliding, AttnWire& wire, rad_buf in, rad_buf outb, rad_kvgroup group,
                int64_t block, const char* ap, bool first_of_group,
                const ActQ* in_codes = nullptr) {
        s = shape;
        g = geom;
        layer = l;
        sliding = is_sliding;
        a = s.local(sliding);   /* this rank's heads */
        const AttnGeom& whole = sliding ? s.sliding : s.sparse;
        w = wire;
        xa = in;
        ya = outb;
        kv = group;
        bs = block;
        window = sliding ? s.window : 0;
        const int64_t T = g.max_tok, H = a.heads, L = s.kv_lora, R = a.qk_rope, N = a.qk_nope;
        const double theta = sliding ? s.theta_sliding : s.theta_sparse;
        const auto grp = grp_layer(l);
        auto act = [](rad_buf x) {
            ActQ v{};
            v.x = x;
            return v;
        };
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, kv));

        /* q_b's rows are head-major, a head's nope rows then its rope rows: one row map a part,
         * a piece a head, eight pieces a map (successive ROWS maps extend one name). The maps
         * name every head; a rank reads its heads' rows of the result (RAD_SHARD_ROW). Mapped
         * first: the q residual's norm takes its form from them. */
        const char* qsrc = nm.ckpt("%s.q_b_proj.weight", ap);
        auto part = [&](const char* name, int64_t off, int64_t width) -> int {
            for (int64_t h0 = 0; h0 < whole.heads; h0 += 8) {
                RadNameMap m = map_base(name, RAD_MAP_ROWS);
                for (int64_t h = h0; h < std::min<int64_t>(h0 + 8, whole.heads); ++h) {
                    m.src[m.n_src] = qsrc;
                    m.src_index[m.n_src] = (int)(h * whole.qk() + off);
                    m.src_rows[m.n_src] = width;
                    ++m.n_src;
                }
                RAD_ARCH_TRY(rad_decl_name_map(b, &m));
            }
            return RAD_OK;
        };
        /* Asked whole first: a scale block over the rows of both parts (block fp8) keeps q_b one
         * weight. The parts are not mapped then, since rad-convert reports every name it was asked
         * for and could not plan. A container with the parts knows no whole q_b. */
        const char* qbn = nm.f("blk.%d.attn_q_b.weight", l);
        {
            RadEncoding e{};
            RAD_ARCH_TRY(map_copy(b, qbn, qsrc));
            q_one = false;
            if (weight_enc(b, qbn, &e))
                for (int i = 1; i < e.n_planes; ++i)
                    q_one = q_one || (e.plane[i].kind == RAD_PLANE_TILED && e.plane[i].block[0] > 1 &&
                                      (N % e.plane[i].block[0] || R % e.plane[i].block[0]));
            q_b.mapped = q_one;
        }
        if (!q_one) {
            RAD_ARCH_TRY(part(nm.f("blk.%d.attn_q_nope.weight", l), 0, N));
            RAD_ARCH_TRY(part(nm.f("blk.%d.attn_q_rope.weight", l), N, R));
        }
        q_nope.mapped = q_rope.mapped = !q_one;

        /* The int8 inputs (Lin::feed): q_a, kv_a and the gate read the attention norm's output,
         * q_nope and q_rope the normed q residual; each group quantises once. Where both q_b
         * parts are rotated int8 of one form and libr4d serves it, the residual's norm writes
         * their codes itself (rmsnorm_had_quant_i8g), byte-identical to the norm followed by
         * had_quant_act_i8g. */
        const CodeForm fn = code_form(b, nm.f("blk.%d.attn_q_nope.weight", l));
        qfuse = fn.rot && fn.same(code_form(b, nm.f("blk.%d.attn_q_rope.weight", l))) &&
                s.q_lora % fn.g8 == 0 && rad_op_declared(b, "rmsnorm_had_quant_i8g");
        if (qfuse && !wire.qa_raw) {
            wire.qa_raw = decl_b(b, nm.f("%s.q_a_raw", sliding ? "sliding" : "sparse"), RAD_BF16,
                                 { T, s.q_lora });
            if (!wire.qa_raw) return RAD_E_INVAL;
        }
        w.qa_raw = qfuse ? wire.qa_raw : 0;
        qa_out = qfuse ? w.qa_raw : w.qa;
        q_a.lead = "attn_in";
        q_a.fed_codes = kv_a.fed_codes = gate.fed_codes = in_codes;   /* each takes them by its form */
        RAD_ARCH_TRY(q_a.declare(b, nm, g, nm.f("blk.%d.attn_q_a", l), s.q_lora, s.n_embd,
                                 RAD_SHARD_NONE, grp, { nm.ckpt("%s.q_a_proj.weight", ap) },
                                 act(xa), qa_out));
        qa_gain = decl_f32(b, nm.f("blk.%d.attn_q_a_norm.weight", l),
                           nm.ckpt("%s.q_a_layernorm.weight", ap), { s.q_lora }, grp);
        if (!qa_gain) return RAD_E_INVAL;
        if (qfuse) {
            Codes* cs = codes_of(b);
            const Codes::Pair* pr = cs ? cs->get(s.q_lora, fn.g8, "q_res") : nullptr;
            if (!pr) return RAD_E_INVAL;
            qcodes.q8 = pr->q8;
            qcodes.s8 = pr->s8;
            qcodes.g8 = fn.g8;
            qcodes.q8_fed = qcodes.q8_rot = true;
            op_qa_norm = mk_opt(b, "rmsnorm_had_quant_i8g",
                                { RAD_RANGE("M", 1, T), RAD_INT("n", s.q_lora), RAD_F64("eps", s.eps),
                                  RAD_INT("group", fn.g8), RAD_STR("dtype", "bf16") },
                                { qa_gain }, { w.qa_raw }, { qcodes.q8, qcodes.s8, w.qa });
            /* Unserved after all: the plain norm out of place, and q_nope's own quantiser. */
            if (!op_qa_norm) qfuse = false;
        }
        if (!qfuse) op_qa_norm = decl_rmsnorm(b, T, s.q_lora, s.eps, qa_gain, qa_out, w.qa);
        HY4_NEED(op_qa_norm, "rmsnorm");
        if (qfuse) q_nope.fed_codes = q_rope.fed_codes = &qcodes;
        q_nope.lead = "q_res";
        q_rope.feed = &q_nope;
        if (q_one) {
            if (!wire.q_whole) {
                wire.q_whole = decl_b(b, nm.f("%s.q_b", sliding ? "sliding" : "sparse"), RAD_BF16,
                                      { T, H, a.qk() });
                if (!wire.q_whole) return RAD_E_INVAL;
            }
            w.q_whole = wire.q_whole;
            RAD_ARCH_TRY(q_b.declare(b, nm, g, nm.f("blk.%d.attn_q_b", l), H * a.qk(), s.q_lora,
                                     RAD_SHARD_ROW, grp, { qsrc }, act(w.qa), w.q_whole));
            op_qb_n = decl_copy(b, T, H * N, RAD_BF16, w.q_whole, w.q_nope);
            op_qb_r = decl_copy(b, T, H * R, RAD_BF16, w.q_whole, w.q_rope);
            HY4_NEED(op_qb_n && op_qb_r, "cast");
        } else {
            RAD_ARCH_TRY(q_nope.declare(b, nm, g, nm.f("blk.%d.attn_q_nope", l), H * N, s.q_lora,
                                        RAD_SHARD_ROW, grp, { qsrc }, act(w.qa), w.q_nope));
            RAD_ARCH_TRY(q_rope.declare(b, nm, g, nm.f("blk.%d.attn_q_rope", l), H * R, s.q_lora,
                                        RAD_SHARD_ROW, grp, { qsrc }, act(w.qa), w.q_rope));
        }
        q_nope.fed_codes = q_rope.fed_codes = nullptr;   /* `qcodes` moves with the layer */

        /* kv_a's rows are the latent then the shared rotary key (`kv_a_proj_with_mqa`). */
        kv_a.feed = &q_a;
        RAD_ARCH_TRY(kv_a.declare(b, nm, g, nm.f("blk.%d.attn_kv_a", l), L + R, s.n_embd,
                                  RAD_SHARD_NONE, grp,
                                  { nm.ckpt("%s.kv_a_proj_with_mqa.weight", ap) }, act(xa), w.row));
        kv_gain = decl_f32(b, nm.f("blk.%d.attn_kv_a_norm.weight", l),
                           nm.ckpt("%s.kv_a_layernorm.weight", ap), { L }, grp);
        if (!kv_gain) return RAD_E_INVAL;
        op_kv_norm = decl_rmsnorm(b, T, L, s.eps, kv_gain, w.row, w.row);
        const char* sec = !s.mrope ? nullptr : sliding ? s.mrope_sliding.c_str()
                                                         : s.mrope_sparse.c_str();
        /* the query rope is the wide one -- H heads of pairs, so the row form drops
         * `H` times the `sincosf` over a prefill chunk -- and the key rope is one head a row,
         * where the launch would not take the row form at all (r4d_model_bf16.hip:1538). */
        op_q_rope = decl_rope_gptj(b, T, H, R, theta, w.q_rope, sec, "rope_rows");
        op_k_rope = decl_rope_gptj(b, T, 1, R, theta, w.row, sec);
        HY4_NEED(op_kv_norm && op_q_rope && op_k_rope, "rmsnorm / rope (gptj)");
        /* The cache row as one KV head of (L + R) / 2, its first half in the K slot and the rest in
         * the V slot (bailing_hybrid's arrangement). The first op after the group to carry a
         * block size claims it. */
        const bool ki8 = s.kv_i8 && !sliding;
        op_store = ki8
            ? mk(b, "kv_store",
                 { RAD_RANGE("M", 1, T), RAD_INT("head_dim", (L + R) / 2),
                   RAD_INT("n_head_kv", 1), RAD_INT("block_size", bs),
                   RAD_STR("kv_dtype", "i8"), RAD_INT("rope_dim", R) },
                 {}, { w.row }, {})
            : mk(b, "kv_store",
                 { RAD_RANGE("M", 1, T), RAD_INT("head_dim", (L + R) / 2),
                   RAD_INT("n_head_kv", 1), RAD_INT("block_size", bs),
                   RAD_STR("kv_dtype", "bf16") },
                 {}, { w.row }, {});
        HY4_NEED(op_store, "kv_store");
        /* The row's norm, the key part's rotary and the store as one op, where a library has it and
         * nothing reads between them (the taps); declared after kv_store, whose block size the group
         * takes. The streamed store and the staged pass keep the three. */
        if (!ki8 && !taps_on() && rad_op_declared(b, "mla_row_norm_rope_store")) {
            op_row_front =
                sec && *sec
                    ? mk_opt(b, "mla_row_norm_rope_store",
                             { RAD_RANGE("M", 1, T), RAD_INT("latent", L), RAD_INT("rope_dim", R),
                               RAD_F64("eps", s.eps), RAD_F64("theta", theta), RAD_F64("scale", 1.0),
                               RAD_STR("mode", "imrope_gptj"), RAD_STR("sections", sec),
                               RAD_INT("block_size", bs), RAD_STR("dtype", "bf16") },
                             { kv_gain }, { w.row }, { w.row })
                    : mk_opt(b, "mla_row_norm_rope_store",
                             { RAD_RANGE("M", 1, T), RAD_INT("latent", L), RAD_INT("rope_dim", R),
                               RAD_F64("eps", s.eps), RAD_F64("theta", theta), RAD_F64("scale", 1.0),
                               RAD_STR("mode", "gptj"), RAD_INT("block_size", bs),
                               RAD_STR("dtype", "bf16") },
                             { kv_gain }, { w.row }, { w.row });
        }
        /* The streamed store: kv_store's operands plus the residency map and the layer's mirror
         * row, added at issue. Declared only when the architecture can stream and --kv-resident
         * asks for a ring (rad_op_declared); the sliding window never streams. */
        if (!sliding && rad_op_declared(b, "kv_store_streamed"))
            op_store_stream = ki8
                ? mk(b, "kv_store_streamed",
                     { RAD_RANGE("M", 1, T), RAD_INT("head_dim", (L + R) / 2),
                       RAD_INT("n_head_kv", 1), RAD_INT("block_size", bs),
                       RAD_STR("kv_dtype", "i8"), RAD_INT("rope_dim", R) },
                     {}, { w.row }, {})
                : mk(b, "kv_store_streamed",
                     { RAD_RANGE("M", 1, T), RAD_INT("head_dim", (L + R) / 2),
                       RAD_INT("n_head_kv", 1), RAD_INT("block_size", bs),
                       RAD_STR("kv_dtype", "bf16") },
                     {}, { w.row }, {});
        if (first_of_group && rad_kv_block_size(b, kv) != bs) {
            fprintf(stderr, "radiance: hyv4flash: layer %d's latent cache took a block of %lld "
                            "tokens; its ops are declared at %lld\n",
                    l, (long long)rad_kv_block_size(b, kv), (long long)bs);
            return RAD_E_INVAL;
        }

        /* kv_b stays plain bf16: the absorbed ops read its per-head blocks. */
        const char* bn = nm.f("blk.%d.attn_kv_b.weight", l);
        RAD_ARCH_TRY(map_copy(b, bn, nm.ckpt("%s.kv_b_proj.weight", ap)));
        if (!is_plain_bf16(b, bn)) {
            RadEncoding e{};
            char en[256] = "";
            if (weight_enc(b, bn, &e)) rad_enc_format(&e, en, sizeof en);
            fprintf(stderr, "radiance: hyv4flash: '%s' is %s; kv_b must stay plain bf16, because "
                            "the absorbed attention reads its per-head key and value blocks "
                            "Convert it without a recipe rule.\n", bn, en);
            return RAD_E_UNSUPPORTED;
        }
        /* A head's key rows then its value rows, head after head: a rank's heads are a
         * contiguous run of rows, as are its sinks. */
        kv_b = decl_w(b, bn, RAD_BF16, { a.kv_width(), L }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,
                      grp);
        sinks = decl_f32(b, nm.f("blk.%d.attn_sinks.weight", l),
                         nm.ckpt("%s.learnable_sink_param", ap), { H }, grp, RAD_ACCESS_PER_TOKEN,
                         RAD_SHARD_ROW);
        if (!kv_b || !sinks) return RAD_E_INVAL;

        gate.feed = &q_a;
        RAD_ARCH_TRY(gate.declare(b, nm, g, nm.f("blk.%d.attn_gate", l), a.v_width(), s.n_embd,
                                  RAD_SHARD_ROW, grp, { nm.ckpt("%s.linear_gate.weight", ap) },
                                  act(xa), w.gate));

        q_a.fed_codes = kv_a.fed_codes = gate.fed_codes = nullptr;
        RAD_ARCH_TRY(t_in_norm.declare(b, nm, T, "attn_in_norm", l, RAD_BF16, s.n_embd, xa));
        RAD_ARCH_TRY(t_q_resid.declare(b, nm, T, "attn_q_resid", l, RAD_BF16, s.q_lora, w.qa));
        RAD_ARCH_TRY(t_kv_latent.declare(b, nm, T, "attn_kv_latent", l, RAD_BF16, L, w.row));
        /* The cache row's rotated key part (what a DFly2 draft layer reads back). */
        RAD_ARCH_TRY(t_kv_rope.declare(b, nm, T, "attn_kv_rope", l, RAD_BF16, R, w.row));
        /* The gate's logits are the rank's heads only: tapped at one rank. */
        if (s.world == 1)
            RAD_ARCH_TRY(t_gate.declare(b, nm, T, "attn_gate_logits", l, RAD_BF16, a.v_width(),
                                        w.gate));
        return RAD_OK;
    }

    /* The attention proper and the output, declared after the sparse layer's indexer: `sel` and
     * `len` are its table (0 on a sliding layer). Declaration order is liveness. */
    int declare_core(RadBuilder* b, Names& nm, const char* ap, rad_buf sel, rad_buf len,
                     rad_buf nsel) {
        const int64_t T = g.max_tok, H = a.heads, L = s.kv_lora, R = a.qk_rope, N = a.qk_nope;
        const double scale = 1.0 / std::sqrt((double)a.qk());
        const int l = layer;
        const auto grp = grp_layer(l);
        auto act = [](rad_buf x) {
            ActQ v{};
            v.x = x;
            return v;
        };
        auto proj = [&](const char* mode, rad_buf in_, rad_buf out_) {
            return mk(b, "mla_project_kv",
                      { RAD_RANGE("M", 1, T), RAD_INT("heads", H), RAD_INT("k_dim", N),
                        RAD_INT("v_dim", a.v), RAD_INT("latent_dim", L), RAD_STR("mode", mode),
                        RAD_STR("dtype", "bf16") },
                      { kv_b }, { in_ }, { out_ });
        };
        /* the absorb folds the rotation into q_lat for a sparse layer's int8 cache. */
        op_absorb = s.kv_i8 && !sliding
            ? mk(b, "mla_project_kv",
                 { RAD_RANGE("M", 1, T), RAD_INT("heads", H), RAD_INT("k_dim", N),
                   RAD_INT("v_dim", a.v), RAD_INT("latent_dim", L), RAD_STR("mode", "absorb"),
                   RAD_STR("dtype", "bf16"), RAD_STR("kv_rot", "wht128") },
                 { kv_b }, { w.q_nope }, { w.q_lat })
            : proj("absorb", w.q_nope, w.q_lat);
        /* The rotary the sinks fold (their optional `rope_pos` operand): the stable instance's, so
         * a decode step needs no separate `rope` launch (`front` then issues none, and the raw
         * projection columns are what the operand holds). The fast instance keeps the rotated
         * buffer, since a mixed step issues one `rope` over every row. */
        const char* rsec = !s.mrope ? nullptr
                          : sliding ? s.mrope_sliding.c_str() : s.mrope_sparse.c_str();
        const double rtheta = sliding ? s.theta_sliding : s.theta_sparse;
        /* Decode-class rows: one a stream and its speculation rows. */
        const int64_t DTmax = std::max<int64_t>(1, std::min<int64_t>(T, g.max_logit_rows));
        auto sink_params = [&](int64_t rows, int stable, bool windowed, int64_t blocks,
                               int64_t win) {
            std::vector<RadParam> ps = { RAD_RANGE("M", 1, rows), RAD_INT("heads", H),
                                         RAD_INT("latent_dim", L), RAD_INT("rope_dim", R) };
            if (windowed) {
                ps.push_back(RAD_INT("block_size", bs));
                ps.push_back(RAD_INT("window", win));
            } else {
                ps.push_back(RAD_INT("blocks", blocks));
                ps.push_back(RAD_INT("block_size", bs));
            }
            ps.push_back(RAD_F64("scale", scale));
            ps.push_back(RAD_STR("dtype", "bf16"));
            if (s.kv_i8 && !sliding) {   /* int8 rotated latent row */
                ps.push_back(RAD_STR("kv_dtype", "i8"));
                ps.push_back(RAD_STR("kv_rot", "wht128"));
            }
            ps.push_back(RAD_INT("stable", stable));
            ps.push_back(RAD_F64("rope_theta", rtheta));
            ps.push_back(RAD_F64("rope_scale", 1.0));
            if (rsec && *rsec) {
                ps.push_back(RAD_STR("rope_mode", "imrope_gptj"));
                ps.push_back(RAD_STR("rope_sections", rsec));
            } else {
                ps.push_back(RAD_STR("rope_mode", "gptj"));
            }
            return ps;
        };
        auto paged_op = [&](int64_t rows, int stable, std::initializer_list<rad_buf> in) {
            return mk_list(b, "mla_attn_paged_sink", sink_params(rows, stable, true, 0, window),
                           { sinks }, in, { w.lat });
        };
        op_paged = paged_op(DTmax, 1, { w.q_lat, w.q_rope });
        op_paged_pf = paged_op(T, 0, { w.q_lat, w.q_rope, w.cu_p });
        op_expand = proj("expand", w.lat, w.ao);
        HY4_NEED(op_absorb && op_expand, "mla_project_kv");
        /* mla_expand_gate fuses expansion and gate_mul for absorbed rows when resolved. */
        if (rad_op_declared(b, "mla_expand_gate")) {
            op_expand_gate = mk_opt(b, "mla_expand_gate",
                                    { RAD_RANGE("M", 1, T), RAD_INT("heads", H), RAD_INT("k_dim", N),
                                      RAD_INT("v_dim", a.v), RAD_INT("latent_dim", L),
                                      RAD_STR("dtype", "bf16") },
                                    { kv_b }, { w.lat, w.gate }, { w.ag });
        }
        HY4_NEED(op_paged && op_paged_pf, "mla_attn_paged_sink");
        if (!sliding) {
            auto sel_op = [&](int64_t rows, int stable) {
                return mk_list(b, "mla_attn_sel_sink",
                               sink_params(rows, stable, false, s.ix_group_topk, 0), { sinks },
                               { w.q_lat, w.q_rope, sel, len }, { w.lat });
            };
            op_sel = sel_op(DTmax, 1);
            op_sel_pf = sel_op(T, 0);
            HY4_NEED(op_sel && op_sel_pf, "mla_attn_sel_sink");
            /* Issued after the layer's selection and before mla_attn_sel_sink reads `sel`;
             * `nsel` is qsa_select's entry count, the table's pitch the attention's `blocks`. */
            op_resolve = kv_resolve_declare(b, g, kv, sel, nsel, s.ix_group_topk);
        }

        /* The non-absorbed prefill. */
        op_lat_copy = decl_copy(b, T, L, RAD_BF16, w.row, w.latc);
        op_kvb = mk(b, "gemm_nt",
                    { RAD_RANGE("M", 1, T), RAD_INT("N", a.kv_width()), RAD_INT("K", L),
                      RAD_STR("dtype", "bf16") },
                    { kv_b }, { w.latc }, { w.kvb });
        op_split = mk(b, "mla_kv_split",
                      { RAD_RANGE("M", 1, T), RAD_INT("heads", H), RAD_INT("k_dim", N),
                        RAD_INT("v_dim", a.v), RAD_INT("rope_dim", R), RAD_STR("dtype", "bf16") },
                      {}, { w.kvb, w.row }, { w.k, w.v });
        op_qn_copy = decl_copy(b, T, H * N, RAD_BF16, w.q_nope, w.q_full);
        op_qr_copy = decl_copy(b, T, H * R, RAD_BF16, w.q_rope, w.q_full);
        op_dense = mk(b, "attn_kv_sink",
                      { RAD_RANGE("M", 1, T), RAD_INT("N", T), RAD_INT("heads", H),
                        RAD_INT("head_dim", a.qk()), RAD_INT("window", window),
                        RAD_F64("scale", scale), RAD_STR("dtype", "bf16") },
                      { sinks }, { w.q_full, w.k, w.v, w.cu_p }, { w.ao });
        HY4_NEED(op_lat_copy && op_kvb, "cast / gemm_nt");
        HY4_NEED(op_split, "mla_kv_split");
        HY4_NEED(op_qn_copy && op_qr_copy, "cast");
        HY4_NEED(op_dense, "attn_kv_sink");

        op_gate = mk(b, "gate_mul",
                     { RAD_RANGE("M", 1, T), RAD_INT("n", a.v_width()), RAD_STR("dtype", "bf16") },
                     {}, { w.ao, w.gate }, { w.ag });
        HY4_NEED(op_gate, "gate_mul");
        /* o_proj reads the rank's heads (its columns) into a partial sum, reduced before the
         * sandwich norm. */
        RAD_ARCH_TRY(out.declare(b, nm, g, nm.f("blk.%d.attn_output", l), s.n_embd, a.v_width(),
                                 RAD_SHARD_COL, grp, { nm.ckpt("%s.o_proj.weight", ap) },
                                 act(w.ag), w.o));
        if (op_expand_gate && out.i8 && out.i8_rot &&
            !out.fed && out.op_q && out.g8 == RAD_SCALE_GROUP && out.q8 && out.s8 &&
            calib_dir() == nullptr && rad_op_declared(b, "mla_expand_gate_had_quant_i8g")) {
            op_expand_quant =
                mk_opt(b, "mla_expand_gate_had_quant_i8g",
                       { RAD_RANGE("M", 1, std::min<int64_t>(T, kFuseRows)), RAD_INT("heads", H),
                         RAD_INT("k_dim", N), RAD_INT("v_dim", a.v), RAD_INT("latent_dim", L),
                         RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", "bf16") },
                       { kv_b }, { w.lat, w.gate }, { out.q8, out.s8 });
        }
        int rc = RAD_OK;
        op_ar = decl_all_reduce(b, g, s.n_embd, w.o, &rc);
        RAD_ARCH_TRY(rc);
        post_gain = decl_f32(b, nm.f("blk.%d.attn_post_norm.weight", l),
                             nm.ckpt("%s.post_proj_norm.weight", ap), { s.n_embd }, grp);
        if (!post_gain) return RAD_E_INVAL;
        op_post_norm = decl_rmsnorm(b, T, s.n_embd, s.eps, post_gain, w.o, ya);
        HY4_NEED(op_post_norm, "rmsnorm");

        RAD_ARCH_TRY(t_o_proj.declare(b, nm, T, "attn_o_proj", l, RAD_BF16, s.n_embd, w.o));
        RAD_ARCH_TRY(t_out.declare(b, nm, T, "attn_out", l, RAD_BF16, s.n_embd, ya));
        return RAD_OK;
    }

    /* Slice `n` rotary positions starting at row `r0`. For M-RoPE (`[3, batch->n_tok]` pitched at
     * `batch->n_tok`), RAD_OPK_RAW sets span = 3 * batch->n_tok from `o.raw`, so only `r0 == 0`
     * stays within the allocation; callers requiring `r0 > 0` must skip RoPE folding. */
    static RadOperand rope_pos_slice(const Shape& s, const RadBatch* batch, int64_t r0, int64_t n) {
        if (s.mrope && batch->rope_pos) {
            assert(r0 == 0 && "M-RoPE RAD_OPK_RAW [3, n_tok] cannot be sliced at r0 > 0");
            return praw2(batch->rope_pos, RAD_I32, 3, batch->n_tok);
        }
        return praw(batch->positions + r0, RAD_I32, n);
    }

    /* Query rotary folds into the sink instances (`op_paged`/`op_paged_pf` and `op_sel`/`op_sel_pf`)
     * across decode, absorbed prefill, and selecting prefill steps, except when prefill rows run
     * `dense()` (`attn_kv_sink`, which cannot fold RoPE) or M-RoPE would require a nonzero slice. */
    bool fold_qrope(const StepPlan& p, const RadBatch* queries) const {
        if (p.T > p.DT && p.nonabs && (sliding || !p.select)) return false;
        if (s.mrope && queries && queries->rope_pos && p.DT > 0 && p.T > p.DT)
            return false;
        return true;
    }

    /* The front: projections, norms, rotary and the cache store. */
    bool front(RadCtx* c, const RadBatch* batch, const RadBatch* queries, QueryRows rows,
               StepPlan& p) const {
        const auto* kb = kv_batch(batch, kv);
        if (!kb || !kb->slot_mapping || !kb->block_table || !kb->seqused) {
            rad_step_fail(c, "hyv4flash: the latent cache's slot mapping, block table and "
                             "sequence lengths are missing");
            return false;
        }
        const int64_t T = batch->n_tok, L = s.kv_lora, R = a.qk_rope;
        auto act = [](rad_buf x) {
            ActQ v{};
            v.x = x;
            return v;
        };
        t_in_norm.step(c, brows(xa, T), T);
        const int64_t M = rows.n;
        /* kv_a can reuse the codes q_a normally makes. Produce their full plane even
         * when no query survives this chunk. A fused preceding junction already did so
         * when q_a itself is fed. */
        const bool full_codes = M < T && kv_a.fed && q_a.op_q && kv_a.q8 == q_a.q8;
        if (full_codes)
            RAD_ISSUE_N(c, q_a.op_q, T, brows(xa, T), brows(q_a.q8, T), brows(q_a.s8, T));
        rows.spans([&](int64_t src, int64_t dst, int64_t count) {
            q_a.step(c, act(xa), qa_out, T, src, count, dst, full_codes);
        });
        if (M) {
            if (qfuse)
                RAD_ISSUE_N(c, op_qa_norm, M, brows(qa_out, M), RAD_NONE, RAD_W(qa_gain),
                            brows(qcodes.q8, M), brows(qcodes.s8, M), brows(w.qa, M));
            else
                RAD_ISSUE_N(c, op_qa_norm, M, brows(qa_out, M), RAD_W(qa_gain), brows(w.qa, M));
            t_q_resid.step(c, brows(w.qa, M), M);
            if (q_one) {
                q_b.step(c, act(w.qa), w.q_whole, M);
                RadOperand qn = brows(w.q_whole, M), qr = qn;
                qn.cols = a.qk_nope;
                qr.offset = a.qk_nope;
                qr.cols = a.qk_rope;
                RAD_ISSUE_N(c, op_qb_n, M, qn, brows(w.q_nope, M));
                RAD_ISSUE_N(c, op_qb_r, M, qr, brows(w.q_rope, M));
            } else {
                q_nope.step(c, act(w.qa), w.q_nope, M);
                q_rope.step(c, act(w.qa), w.q_rope, M);
            }
        }
        kv_a.step(c, act(xa), w.row, T);
        const RadOperand rpos = rope_pos_of(s, batch, T);
        const int64_t half = (L + R) / 2;
        /* The row's front in one launch (byte-identical to the norm, the rotary and the store). */
        const bool fused = op_row_front && !kb->stream;
        if (fused) {
            RAD_ISSUE_N(c, op_row_front, T, brows(w.row, T), RAD_W(kv_gain), rpos,
                        praw(kb->slot_mapping, RAD_I32, T), kv_cache(kv, layer));
        } else {
            RAD_ISSUE_N(c, op_kv_norm, T, bcol(w.row, 0, L, T), RAD_W(kv_gain), bcol(w.row, 0, L, T));
            t_kv_latent.step(c, bcol(w.row, 0, L, T), T);
            RAD_ISSUE_N(c, op_k_rope, T, bcol(w.row, L, R, T), rpos);
            t_kv_rope.step(c, bcol(w.row, L, R, T), T);
        }
        if (!fused && !kb->stream) {
            RAD_ISSUE_N(c, op_store, T, bcol(w.row, 0, half, T), bcol(w.row, half, half, T),
                        praw(kb->slot_mapping, RAD_I32, T), kv_cache(kv, layer));
        } else if (!fused) {
            /* The mirror always, the ring slot where the block is resident; the stage wait goes
             * right before the store (core/kvstream/stage.h), and a staged pass also stores at
             * block-id identity, which is how the stage is read. */
            const bool staged = kv_stage_wait(c, kv, kb, layer);
            if (!sliding && !p.select && !staged) {
                const RadKVStream* st = kb->stream;
                if (st && st->block_bytes > 0 && st->slots > 0 &&
                    st->slots < st->host_layer_stride / st->block_bytes)
                    p.select = true;
            }
            const KVStreamLayer S = kv_stream_layer(c, kv, layer, kb);
            if (!op_store_stream || !S.host || S.blocks <= 0) {
                rad_step_fail(c, "hyv4flash: the sparse latent cache streams but the build has no "
                                 "kv_store_streamed row to write its host mirror with");
                return false;
            }
            RAD_ISSUE_N(c, op_store_stream, T, bcol(w.row, 0, half, T),
                        bcol(w.row, half, half, T), praw(kb->slot_mapping, RAD_I32, T),
                        kv_cache(kv, layer), praw(S.res, RAD_I32, S.blocks),
                        praw2(S.host, RAD_U8, S.blocks, S.bbytes));
            if (staged)
                RAD_ISSUE_N(c, op_store, T, bcol(w.row, 0, half, T), bcol(w.row, half, half, T),
                            praw(kb->slot_mapping, RAD_I32, T), kv_cache(kv, layer));
        }
        if (M && !fold_qrope(p, queries))
            RAD_ISSUE_N(c, op_q_rope, M, brows(w.q_rope, M), rope_pos_of(s, queries, M));
        rows.spans([&](int64_t src, int64_t dst, int64_t count) {
            gate.step(c, act(xa), w.gate, T, src, count, dst);
        });
        t_gate.step(c, brows(w.gate, M), M);
        return true;
    }

    /* The absorbed attention over the paged cache: the decode sequences [0, D) (rows [0, DT))
     * with the stable instance, then, when `prefill`, the prefill sequences [D, S) (rows
     * [DT, T)) with the fast one over their bounds rebased to 0 (`w.cu_p`, rebased once a step
     * by the trunk: Model::op_rebase; on the last layer's compact pass, the retained queries'
     * bounds: query_cu). */
    void paged(RadCtx* c, const RadBatch* batch, const StepPlan& p, bool prefill,
               const QueryRows& rows) const {
        const auto* kb = kv_batch(batch, kv);
        const int64_t pitch = kb->block_table_pitch, D = p.D, DT = p.DT, L = s.kv_lora,
                      R = a.qk_rope, H = a.heads;
        /* L8: when fold_qrope(p, batch) holds, both decode rows [0, DT) and prefill rows [DT, T)
         * fold the query rotary into `op_paged` / `op_paged_pf` via `rope_pos`. */
        const bool fold = fold_qrope(p, batch);
        if (D > 0 && DT > 0) {
            const RadOperand rpos0 = fold ? rope_pos_slice(s, batch, 0, DT) : RAD_NONE;
            RAD_ISSUE_N(c, op_paged, DT, brows(w.q_lat, DT), brows(w.q_rope, DT),
                        kv_cache(kv, layer), praw2(kb->block_table, RAD_I32, D, pitch),
                        praw(kb->seqused, RAD_I32, D), praw(batch->cu_seqlens, RAD_I32, D + 1),
                        RAD_W(sinks), brows(w.lat, DT), rpos0);
        }
        const int64_t M = p.T - DT;
        if (!prefill || p.P <= 0 || M <= 0) return;
        const RadOperand rpos1 = fold ? rope_pos_slice(s, batch, DT, M) : RAD_NONE;
        RAD_ISSUE_N(c, op_paged_pf, M, brow_slice(w.q_lat, DT, M, H * L),
                    brow_slice(w.q_rope, DT, M, H * R), kv_cache(kv, layer),
                    praw2(kb->block_table + D * pitch, RAD_I32, p.P, pitch),
                    praw(kb->seqused + D, RAD_I32, p.P), query_cu(rows, p), RAD_W(sinks),
                    brow_slice(w.lat, DT, M, H * L), rpos1);
    }

    /* The selection form: decode-class rows [0, DT) stable, prefill rows [DT, T) fast.
     * `sel0` is the row `sel`'s window starts at (0 on the wire, the layer's base in the
     * selection snapshot plane when the step wrote its selection straight there). */
    void selected(RadCtx* c, const RadBatch* batch, const StepPlan& p, rad_buf sel, rad_buf len,
                  int64_t sel0 = 0) const {
        const int64_t DT = p.DT, M = p.T - DT, L = s.kv_lora, R = a.qk_rope, H = a.heads,
                      K = s.ix_group_topk;
        /* L8: both decode rows [0, DT) and prefill rows [DT, T) fold into `op_sel` / `op_sel_pf`. */
        const bool fold = fold_qrope(p, batch);
        if (DT > 0) {
            const RadOperand rpos0 = fold ? rope_pos_slice(s, batch, 0, DT) : RAD_NONE;
            RAD_ISSUE_N(c, op_sel, DT, brows(w.q_lat, DT), brows(w.q_rope, DT),
                        kv_cache(kv, layer), brow_slice(sel, sel0, DT, K), brows(len, DT),
                        RAD_W(sinks), brows(w.lat, DT), rpos0);
        }
        if (M > 0) {
            const RadOperand rpos1 = fold ? rope_pos_slice(s, batch, DT, M) : RAD_NONE;
            RAD_ISSUE_N(c, op_sel_pf, M, brow_slice(w.q_lat, DT, M, H * L),
                        brow_slice(w.q_rope, DT, M, H * R), kv_cache(kv, layer),
                        brow_slice(sel, sel0 + DT, M, K), brow_slice(len, DT, M, 1), RAD_W(sinks),
                        brow_slice(w.lat, DT, M, H * L), rpos1);
        }
    }

    /* The prefill queries' bounds rebased to 0: the compact pass's own (QueryRows::pf_cu), else
     * the step's (w.cu_p, which the trunk rebases once a step from the full batch). */
    RadOperand query_cu(const QueryRows& rows, const StepPlan& p) const {
        return rows.pf_cu ? praw(rows.pf_cu, RAD_I32, p.P + 1) : brows(w.cu_p, p.P + 1);
    }

    /* The non-absorbed attention over the prefill query rows [DT, T) (`p` the query plan), every
     * key this step's (`batch`'s prefill rows, bounded by w.cu_p). */
    void dense(RadCtx* c, const RadBatch* batch, const QueryRows& rows, const StepPlan& p) const {
        const int64_t T = p.T, DT = p.DT, M = T - DT, L = s.kv_lora, R = a.qk_rope,
                      H = a.heads, N = a.qk_nope, Q = a.qk();
        int64_t kd, k0;
        batch_split(batch, &kd, &k0);
        const int64_t nk = batch->n_tok - k0;
        RAD_ISSUE_N(c, op_lat_copy, nk, bcol_at(w.row, k0, L + R, 0, L, nk),
                    brow_slice(w.latc, k0, nk, L));
        RAD_ISSUE_N(c, op_kvb, nk, brow_slice(w.latc, k0, nk, L), RAD_W(kv_b),
                    brow_slice(w.kvb, k0, nk, a.kv_width()));
        RAD_ISSUE_N(c, op_split, nk, brow_slice(w.kvb, k0, nk, a.kv_width()),
                    bcol_at(w.row, k0, L + R, L, R, nk), brow_slice(w.k, k0, nk, H * Q),
                    brow_slice(w.v, k0, nk, H * a.v));
        RadOperand qn = brow_slice(w.q_full, DT, M, H * Q), qr = qn;
        qn.cols = N;
        qr.offset += N;
        qr.cols = R;
        RAD_ISSUE_N(c, op_qn_copy, M, brow_slice(w.q_nope, DT, M, H * N), qn);
        RAD_ISSUE_N(c, op_qr_copy, M, brow_slice(w.q_rope, DT, M, H * R), qr);
        RAD_ISSUE_N(c, op_dense, M, brow_slice(w.q_full, DT, M, H * Q),
                    brow_slice(w.k, k0, nk, H * Q), brow_slice(w.v, k0, nk, H * a.v),
                    query_cu(rows, p), brows(w.cu_p, p.P + 1), RAD_W(sinks),
                    brow_slice(w.ao, DT, M, a.v_width()));
    }

    /* Whether this layer's pass addresses a streamed group's ring: a ring smaller than the id
     * space, and the pass not on the stage. Such a pass must select (the file's head comment).
     * Called after front(), whose store already staged the layer if the pass stages. */
    bool ring_bound(RadCtx* c, const RadBatch* batch) const {
        if (sliding) return false;
        const auto* kb = kv_batch(batch, kv);
        const RadKVStream* st = kb ? kb->stream : nullptr;
        if (!st || st->block_bytes <= 0 || st->slots <= 0) return false;
        const int64_t blocks = st->host_layer_stride / st->block_bytes;
        return st->slots < blocks && !kv_stage_layer(c, kv, kb, layer);
    }

    /* The attention proper and everything after it. `sel`/`len`: the indexer's table, issued
     * already (sparse layers on a selecting step); `nsel` its entry count. `fused_tail`: stop
     * behind o_proj; the layer's Junction runs the reduction and the sandwich norm (and
     * tail_taps() the two taps behind them). */
    void core(RadCtx* c, const RadBatch* batch, const StepPlan& p, rad_buf sel, rad_buf len,
              rad_buf nsel, bool fused_tail, const RadBatch* queries,
              const QueryRows& rows, int64_t sel0 = 0, int64_t nsel0 = 0) const {
        const int64_t T = p.T;
        const auto* kb = kv_batch(batch, kv);
        auto act = [](rad_buf x) {
            ActQ v{};
            v.x = x;
            return v;
        };
        const bool selecting = !sliding && p.select;
        const int64_t abs_rows = selecting ? T : p.nonabs ? p.DT : T;
        /* every row of a small step is absorbed, so one launch gives o_proj its codes. */
        const bool fused_q = op_expand_quant && abs_rows == T && T > 0 && T <= kFuseRows;
        if (abs_rows > 0) {
            RAD_ISSUE_N(c, op_absorb, abs_rows, brows(w.q_nope, abs_rows), RAD_W(kv_b),
                        brows(w.q_lat, abs_rows));
            if (selecting && kb && kb->stream && !kv_stage_layer(c, kv, kb, layer)) {
                /* After this layer's selection, before the attention reads `sel`. A pass on the
                 * stage reads block ids and never resolves. */
                const KVStreamLayer S = kv_stream_layer(c, kv, layer, kb);
                if (!op_resolve || !nsel || !S.host || S.blocks <= 0 || S.slots <= 0) {
                    rad_step_fail(c, "hyv4flash: the sparse latent cache streams but the build "
                                     "has no kv_resolve for its selection");
                    return;
                }
                kv_resolve_issue(c, op_resolve, S, brow_slice(sel, sel0, T, s.ix_group_topk),
                                 brow_slice(nsel, nsel0, T, 1), kv, layer, T);
            }
            if (selecting)
                selected(c, queries, p, sel, len, sel0);
            else
                paged(c, queries, p, !p.nonabs, rows);
            if (fused_q)
                RAD_ISSUE_N(c, op_expand_quant, T, brows(w.lat, T), RAD_W(kv_b), brows(w.gate, T),
                            brows(out.q8, T), brows(out.s8, T));
            else if (op_expand_gate)
                RAD_ISSUE_N(c, op_expand_gate, abs_rows, brows(w.lat, abs_rows), RAD_W(kv_b),
                            brows(w.gate, abs_rows), brows(w.ag, abs_rows));
            else
                RAD_ISSUE_N(c, op_expand, abs_rows, brows(w.lat, abs_rows), RAD_W(kv_b),
                            brows(w.ao, abs_rows));
        }
        if (p.nonabs && !selecting && p.T > p.DT) dense(c, batch, rows, p);
        /* the rows the fused expansion has not gated already */
        const int64_t g0 = op_expand_gate ? abs_rows : 0;
        if (g0 < T) {
            const int64_t vw = a.v_width();
            RAD_ISSUE_N(c, op_gate, T - g0, brow_slice(w.ao, g0, T - g0, vw),
                        brow_slice(w.gate, g0, T - g0, vw), brow_slice(w.ag, g0, T - g0, vw));
        }
        out.step(c, act(w.ag), w.o, T, 0, 0, -1, fused_q);
        /* After every attention launch of this layer (core/kvstream/stage.h). */
        if (kb && kb->stream) kv_stage_next(c, kv, layer);
        if (fused_tail) return;
        issue_all_reduce(c, op_ar, w.o, T, s.n_embd);
        t_o_proj.step(c, brows(w.o, T), T);
        RAD_ISSUE_N(c, op_post_norm, T, brows(w.o, T), RAD_W(post_gain), brows(ya, T));
        t_out.step(c, brows(ya, T), T);
    }
    void tail_taps(RadCtx* c, int64_t T) const {
        t_o_proj.step(c, brows(w.o, T), T);
        t_out.step(c, brows(ya, T), T);
    }
};

}  // namespace hyv4flash
#endif
