/* rad_block_mlp_q.h -- the SwiGLU feed-forward block over LinearQ linears.
 *
 *   rmsnorm -> quant_act_fp8 -> gate_up gemm_nt_q -> silu_mul -> quant_act_fp8 -> down gemm_nt_q
 *   -> [all_reduce] -> residual add
 *
 * Key design points:
 *
 *   - Both projections are LinearQ (rad_linear.h): an E4M3 weight with a bf16 [N/128][K/128]
 *     scale plane, through `gemm_nt_q` at dtype fp8a8.
 *   - Each takes an E4M3 activation quantised every step (the checkpoint's `activation_scheme`
 *     is `dynamic`, so no activation scale is stored).
 *   - Activations between ops stay bf16, so `Geom::dtype` stays "bf16" and every other op
 *     resolves as in the bf16 block.
 *
 * The gate/up fusion survives the format because each part is a whole number of 128-row blocks:
 * two [17408, 5120] sources with [136, 40] scale planes concatenate to [34816, 5120] and
 * [272, 40]. Parts not on a 128-row boundary would misalign every scale after the seam.
 */
#ifndef RAD_BLOCK_MLP_Q_H
#define RAD_BLOCK_MLP_Q_H

#include "rad_linear.h"

namespace rad {
namespace arch {

struct MlpQ {
    struct Wire {
        rad_buf x       = 0;   /* [max_tok, n_embd]  the residual stream */
        ActQ  h{};           /* [max_tok, n_embd]  normed input, then the down output */
        rad_buf gate_up = 0;   /* [max_tok, 2 * n_ff] */
        ActQ  ffn{};         /* [max_tok, n_ff] */
    };

    /* Checkpoint names. `gate`, `up` and `down` name the `.weight` tensors; the checkpoint reader
     * pairs each with its scale plane. */
    struct Src {
        const char* norm  = nullptr;
        const char* gate  = nullptr;
        const char* up    = nullptr;
        const char* down  = nullptr;
    };

    Geom      g{};
    Wire      w{};
    int       layer = 0;

    rad_weight w_norm = 0;
    LinearQ  gate_up{}, down{};
    NormQuant nq_h{};
    GateQuant gq_ffn{};
    rad_op     op_ar = 0, op_add = 0;
    /* gate_up with the gate and quantiser in its epilogue, so the [M, 2*n_ff] bf16 product is
     * never written (unfused, the extra launch and second pass are a sizeable decode cost).
     * Declared beside the pair, not instead of it: the narrow fold serves M <= 64, so prefill
     * chunks take the pair -- unless the model asked for `wide_fold`, whose row serves every M.
     * Byte-identical, as r4d_selftest and ref_test check. */
    rad_op     op_gated = 0;
    int64_t    gated_rows = 0;
    /* The next block absorbs this block's closing all-reduce, so this one must not issue it.
     * Counterpart of `ar_in`; both sides ask ar_fused_ok(g, T), so they agree. */
    bool ar_out = false;
    /* Set before declare: a clamped product (`swiglu_limit`) and its quantiser as one launch
     * (GateQuant::fuse_clamped). */
    bool swiglu_quant = false;
    /* Set before declare: the product is the capped SiTU (Raon-1's dense layers and shared
     * experts): `situ_mul` over the bf16 plane (docs/OPS.md, `gate_cap`/`up_cap` params).
     * GateQuant has no quantised situ form, so a situ product is the bf16
     * plane only (silu_only), the fused gated folds are off, and a down projection that
     * reads codes (an int8 fed its codes) must get them from elsewhere. */
    bool   situ = false;
    double situ_gate_cap = 0.0, situ_up_cap = 0.0;

    /* `fold`: a predecessor's delta is still in `w.h.x` and this norm does its residual add
     * (false for the first block of a chain). `add_out`: issue the trailing add here. See
     * rad_linear.h. */
    /* `wide_fold`: declare the gated fold over the whole prompt (gemm_nt_q_gated_wide, whose row
     * serves every M) rather than the narrow row's 64-row band. Set by a model that runs whole
     * prompts through the fold; every other caller keeps the band and the pair past it. */
    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                 const Src& src, bool fold = false, bool add_out = true,
                 int ar_in = kArNone, bool ar_out_ = false, double swiglu_limit = 0,
                 bool wide_fold = false);
    void step(RadCtx* c, const RadBatch* batch) const;
    /* The block over the first `T` rows of its buffers (see MoeQ::step_rows). */
    void step_rows(RadCtx* c, int64_t T) const { slice(c, T, 0, T); }
    /* One row slice of the whole block; `rows <= 0` means the rest of the step. */
    void slice(RadCtx* c, int64_t T, int64_t r0, int64_t rows) const;
    /* The slice in its parts, for a caller that runs the norm and the tail elsewhere (qwen35_fp8's
     * pipelined prefill puts both on the second lane): the projections from the normed input to
     * the delta in `w.h.x`, then the all-reduce and add this block issues itself. */
    void body(RadCtx* c, int64_t T, int64_t r0, int64_t rows) const;
    void tail(RadCtx* c, int64_t r0, int64_t rows) const;
    /* The block's all-reduce over rows [r0, r0 + rows) of the output, at `overlap` where declared
     * (a caller that runs it beside other work). */
    void issue_ar(RadCtx* c, int64_t r0, int64_t rows) const {
        RAD_ISSUE_N(c, op_ar_ov ? op_ar_ov : op_ar, rows * g.n_embd,
                    brow_slice(w.h.x, r0, rows, g.n_embd), RAD_NONE);
    }
    /* Set before declare: the `overlap` issue_ar's collective is declared at, 0 for none. */
    int    ar_overlap = 0;
    rad_op op_ar_ov = 0;
    /* Set before declare for plain bf16 / bf16x12 trunks: declares weights and ops in the bf16
     * block's order via decl_linear_bf16 and uses exact-wire ar_rmsnorm. */
    bool       bf16_pack = false;
    rad_op     op_pf = 0;
    rad_weight pf_w  = 0;
};

inline int MlpQ::declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                           const Src& src, bool fold, bool add_out,
                           int ar_in, bool ar_out_, double swiglu_limit, bool wide_fold) {
    g = geom; w = wire; layer = l;
    ar_out = ar_out_;

    if (bf16_pack) {
        RAD_ARCH_TRY(map_copy  (b, nm.f("blk.%d.ffn_norm.weight", l),    src.norm));
        RAD_ARCH_TRY(map_concat(b, nm.f("blk.%d.ffn_gate_up.weight", l), { src.gate, src.up }, 0));
        RAD_ARCH_TRY(map_copy  (b, nm.f("blk.%d.ffn_down.weight", l),    src.down));
        w_norm = decl_w(b, nm.f("blk.%d.ffn_norm.weight", l), RAD_F32, {g.n_embd},
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
        const LinearBF16 gu = decl_linear_bf16(b, g, nm.f("blk.%d.ffn_gate_up.weight", l),
                                               {2 * g.n_ff, g.n_embd}, RAD_SHARD_ROW, grp_layer(l),
                                               {g.n_ff, g.n_ff});
        const LinearBF16 dn = decl_linear_bf16(b, g, nm.f("blk.%d.ffn_down.weight", l),
                                               {g.n_embd, g.n_ff}, RAD_SHARD_COL, grp_layer(l));
        gate_up.w = gu.w; gate_up.bf16 = true; gate_up.N = 2 * g.n_ff; gate_up.K = g.n_embd;
        down.w    = dn.w; down.bf16    = true; down.N    = g.n_embd;   down.K    = g.n_ff;
        RAD_ARCH_TRY(nq_h.declare(b, g, w_norm, fold ? w.h.x : w.x, w.h, g.n_embd,
                                  fold ? w.x : 0, 0, ar_in));
        gate_up.op = rw(b, RAD_OP(b, "gemm_nt",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", 2 * g.n_ff),
                                       RAD_INT("K", g.n_embd), RAD_STR("dtype", gu.dtype)),
                            RAD_WEIGHTS(gate_up.w)),
                        {w.h.x}, {w.gate_up});
        gq_ffn.bf16 = true; gq_ffn.n = g.n_ff; gq_ffn.a = w.ffn;
        gq_ffn.op = rw(b, RAD_OP(b, "silu_mul",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_ff),
                                      RAD_STR("dtype", g.dtype)),
                           RAD_NOWEIGHTS),
                       {w.gate_up}, {w.ffn.x});
        down.op = rw(b, RAD_OP(b, "gemm_nt",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", g.n_embd),
                                    RAD_INT("K", g.n_ff), RAD_STR("dtype", dn.dtype)),
                         RAD_WEIGHTS(down.w)),
                     {w.ffn.x}, {w.h.x});
        if (g.world > 1) op_ar = decl_all_reduce(b, g, w.h.x);
        if (add_out)
            op_add = rw(b, RAD_OP(b, "add",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                       RAD_STR("dtype", g.dtype)),
                            RAD_NOWEIGHTS),
                        {w.x, w.h.x}, {w.x});
        return RAD_OK;
    }

    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_norm.weight", l), src.norm));
    w_norm = decl_w(b, nm.f("blk.%d.ffn_norm.weight", l), RAD_F32, {g.n_embd},
                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));

    /* Norm, quantise and residual add in one op (rad_linear.h: NormQuant). Folded, it adds the
     * previous block's delta from `h` into the stream; unfolded it reads the stream directly. */
    RAD_ARCH_TRY(nq_h.declare(b, g, w_norm, fold ? w.h.x : w.x, w.h, g.n_embd, fold ? w.x : 0,
                              0, ar_in));
    RAD_ARCH_TRY(gate_up.declare(b, nm, g, nm.f("blk.%d.ffn_gate_up", l),
                                 2 * g.n_ff, g.n_embd, RAD_SHARD_ROW, grp_layer(l),
                                 { src.gate, src.up }, w.h, w.gate_up, 0, { g.n_ff, g.n_ff }));

    /* The bf16 silu product is written only if the down projection reads the bf16 plane
     * (LinearQ::reads_x); a block-fp8 down_proj reads only codes and scales, and so does an
     * int8 one fed its codes (ActQ::q8_fed). */
    const char* down_base = nm.f("blk.%d.ffn_down", l);
    RAD_ARCH_TRY(down.probe(b, nm, g, down_base, { src.down }));
    gq_ffn.fuse_clamped = swiglu_quant && !situ;
    /* With no code pair to write, the down projection quantises the product itself (LinearQ::op_q),
     * behind its rotation in a Hadamard basis (ActQ::had). */
    gq_ffn.silu_only = !g.w_bf16 && !w.ffn.cq();
    if (situ) {
        gq_ffn.silu_only = true;
        if (situ_gate_cap > 0) gq_ffn.situ_beta = situ_gate_cap;
        if (situ_up_cap > 0) gq_ffn.situ_linear_beta = situ_up_cap;
    }
    RAD_ARCH_TRY(gq_ffn.declare(b, g, w.gate_up, w.ffn, g.n_ff, situ ? "situ" : "silu", 0,
                               down.reads_x && !(w.ffn.q8_fed && down.probed_i8), false,
                               swiglu_limit));

    /* The fold: decl_gated_fold (an fp8a8 tile) for block-fp8 weights, decl_gated_fold_iqr for an
     * IQR weight whose input and output are the rotated int8 trunk's fed pairs, to 16 rows. Other
     * gate_up encodings, a clamped (swiglu_limit) product, and a capped SiTU product (bf16 plane
     * only) take the pair. */
    const bool fold_ok = swiglu_limit <= 0 && !gate_up.f32_scale && !situ;
    if (fold_ok && !gate_up.bf16 && !gate_up.ggml && !gate_up.w4 && !gate_up.i8 && !gate_up.row_i8)
        op_gated = decl_gated_fold(b, g.max_tok, gate_up.N, gate_up.K, gate_up.w, gate_up.ws,
                                   { w.h.q, w.h.s },
                                   gq_ffn.want_x
                                       ? std::initializer_list<rad_buf>{ w.ffn.q, w.ffn.s, w.ffn.x }
                                       : std::initializer_list<rad_buf>{ w.ffn.q, w.ffn.s },
                                   &gated_rows, wide_fold);
    else if (fold_ok && gate_up.iqr && w.h.q8_fed && w.h.q8_rot && w.h.g8 == RAD_SCALE_GROUP &&
             w.ffn.q8_fed && w.ffn.q8_rot && w.ffn.g8 == RAD_SCALE_GROUP)
        op_gated = decl_gated_fold_iqr(b, g.max_tok, gate_up.N, gate_up.K, gate_up.w, gate_up.ws,
                                       { w.h.q8, w.h.s8 },
                                       gq_ffn.want_x
                                           ? std::initializer_list<rad_buf>{ w.ffn.q8, w.ffn.s8,
                                                                             w.ffn.x }
                                           : std::initializer_list<rad_buf>{ w.ffn.q8, w.ffn.s8 },
                                       &gated_rows);
    RAD_ARCH_TRY(down.declare(b, nm, g, down_base,
                              g.n_embd, g.n_ff, RAD_SHARD_COL, grp_layer(l),
                              { src.down }, w.ffn, w.h.x));

    if (g.world > 1)
        op_ar = decl_all_reduce(b, g, w.h.x);
    /* The same collective for a caller that runs it beside other work (issue_ar): at `overlap` 1
     * it gets the rows that hold fewer CUs while waiting on the link. */
    if (g.world > 1 && ar_overlap > 0)
        op_ar_ov = decl_all_reduce_overlap(b, g, w.h.x, ar_overlap);

    /* Only when the next block's norm will not add (rad_linear.h: NormQuant). */
    if (add_out)
        op_add = rw(b, RAD_OP(b, "add",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                   RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                    {w.x, w.h.x}, {w.x});

    return RAD_OK;
}

/* One row slice of the block; r0 = 0, rows = T is the whole step (`brow_slice` at offset 0 is
 * `brows`). Every op is per row: the norm and quantiser group along K within a row, the GEMMs
 * accumulate each output row independently, and the fused all-reduce reduces within a row
 * (r4d_ar.cpp). So results do not depend on the cut, provided it obeys the band rule in
 * core/runtime/ctx.h. */
inline void MlpQ::slice(RadCtx* c, int64_t T, int64_t r0, int64_t rows) const {
    if (rows <= 0) rows = T - r0;
    nq_h.step(c, T, r0, rows);
    body(c, T, r0, rows);
    tail(c, r0, rows);
}

inline void MlpQ::body(RadCtx* c, int64_t T, int64_t r0, int64_t rows) const {
    if (op_gated && rows <= gated_rows) {
        /* The fp8a8 fold's E4M3 pairs, or the IQR fold's int8 ones (cq / cs: the fed pair). */
        RAD_ISSUE_N(c, op_gated, rows, brow_slice(w.h.cq(), r0, rows, g.n_embd),
                    brow_slice(w.h.cs(), r0, rows, g.n_embd / RAD_SCALE_GROUP), RAD_W(gate_up.w),
                    RAD_W(gate_up.ws), brow_slice(w.ffn.cq(), r0, rows, g.n_ff),
                    brow_slice(w.ffn.cs(), r0, rows, g.n_ff / RAD_SCALE_GROUP),
                    gq_ffn.want_x ? brow_slice(w.ffn.x, r0, rows, g.n_ff) : RAD_NONE);
    } else {
        gate_up.step(c, w.h, w.gate_up, T, r0, rows);
        gq_ffn.step(c, w.gate_up, T, r0, rows);
    }
    down.step(c, w.ffn, w.h.x, T, r0, rows);
}

inline void MlpQ::tail(RadCtx* c, int64_t r0, int64_t rows) const {
    if (op_ar && !(ar_out && ((bf16_pack || nq_h.plain) ? ar_wire_is_exact(g, rows) : ar_fused_ok(g, rows))))
        RAD_ISSUE_N(c, op_ar, rows * g.n_embd, brow_slice(w.h.x, r0, rows, g.n_embd), RAD_NONE);
    if (op_add)
        RAD_ISSUE_N(c, op_add, rows, brow_slice(w.x, r0, rows, g.n_embd),
                    brow_slice(w.h.x, r0, rows, g.n_embd),
                    brow_slice(w.x, r0, rows, g.n_embd));
}

inline void MlpQ::step(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok;
    if (bf16_pack) {
        if (nq_h.op_arn && ar_wire_is_exact(g, T)) {
            RAD_ISSUE(c, nq_h.op_arn, brows(nq_h.src, T), brows(nq_h.res, T), RAD_W(w_norm),
                      brows(w.h.x, T));
        } else {
            if (nq_h.op_add)
                RAD_ISSUE(c, nq_h.op_add, brows(nq_h.res, T), brows(nq_h.src, T), brows(nq_h.res, T));
            RAD_ISSUE(c, nq_h.op, brows(nq_h.res ? nq_h.res : nq_h.src, T), RAD_W(w_norm),
                      brows(w.h.x, T));
        }
        RAD_ISSUE(c, gate_up.op, brows(w.h.x, T), RAD_W(gate_up.w), brows(w.gate_up, T));
        RAD_ISSUE(c, gq_ffn.op, brows(w.gate_up, T), brows(w.ffn.x, T));
        RAD_ISSUE(c, down.op, brows(w.ffn.x, T), RAD_W(down.w), brows(w.h.x, T));
        if (op_pf)
            prefetch_beside(c, op_pf, pf_w, batch->phase == RAD_PHASE_DECODE ? T : INT64_MAX);
        if (op_ar && !(ar_out && ar_wire_is_exact(g, T)))
            RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h.x, T), RAD_NONE);
        if (op_add) RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h.x, T), brows(w.x, T));
        return;
    }
    if (op_pf) {
        nq_h.step(c, T, 0, T);
        body(c, T, 0, T);
        prefetch_beside(c, op_pf, pf_w, batch->phase == RAD_PHASE_DECODE ? T : INT64_MAX);
        tail(c, 0, T);
        return;
    }
    slice(c, T, 0, T);
}

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_MLP_Q_H */
