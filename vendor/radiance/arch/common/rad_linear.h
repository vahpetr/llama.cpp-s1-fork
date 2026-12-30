/* rad_linear.h -- the pieces every quantised block is built from: a linear (LinearQ) that reads a
 * bf16, GGUF, int8, rotated int8, IQR or 4-bit weight, the activation quantisers that feed it,
 * and the fused norm/residual/all-reduce front op.
 *
 * ============================== THE SCALE PLANE IS A WEIGHT ==============================
 *
 * `gemm_nt_q` takes `a`, `a_scale`, `b`(w), `b_scale`(w) -> `y`, so the scale plane is its own
 * rad_weight rather than an `aux` stream: RadArgs cannot deliver an aux stream to a launch, and a
 * weight can be placed, moved and load-time sharded on its own (a row-sharded [136,40] plane is
 * sliced like its [17408,5120] weight). The cost is one extra weight per linear (2.1 KiB of
 * scales against 89 MiB at gate_proj's shape) and a name-map entry derived here.
 *
 * ============================== QUANTISED ACTIVATIONS ==============================
 *
 * An integer GEMM reads its activation as codes plus a scale per (row, group), so each activation
 * that feeds one is quantised first. Quantisation is per activation, not per linear: the three
 * attention projections, or the GDN's in and z projections, share one quantised input. Hence
 * QuantAct is separate from LinearQ.
 *
 * Weight formats that arch plugins refuse by name (block fp8, MXFP4 trunks, M2XFP4, ParoQuant) are
 * recognised by linear_retired so the load fails with the format's name; MXFP4 is still read by
 * DenseQ, for the DFlash2 drafters the published containers carry.
 */
#ifndef RAD_LINEAR_H
#define RAD_LINEAR_H

#include "rad_arch.h"
#include "rad_calib_rows.h"
#include "rad_ggml.h"

#include <cstring>
#include <vector>

namespace rad {
namespace arch {

/* The scale block in both dimensions, fixed by the checkpoint (`weight_block_size`). libr4d
 * compiles it in and its rows carry C_EQ("group", 128), so other widths resolve to no kernel. */
enum { RAD_SCALE_GROUP = 128 };
/* IQ8R's scale group: an int8 weight rotated 128 wide with one bf16 scale per row per 256 of K,
 * met by an int8 activation with one f32 scale per (token, 256). */
enum { RAD_I8_GROUP_WIDE = 256 };

/* Rows of the scale plane for an N-row weight, and columns for a K-wide one. */
inline int64_t scale_groups(int64_t n) { return (n + RAD_SCALE_GROUP - 1) / RAD_SCALE_GROUP; }

/* An activation and its quantised codes. The bf16 buffer is what the rest of the graph uses; the
 * codes exist only between the quantiser and the GEMMs that consume them. */
struct ActQ {
    rad_buf x = 0;   /* [max_tok, n]                bf16 */
    rad_buf q = 0;   /* [max_tok, n]                e4m3 */
    rad_buf s = 0;   /* [max_tok, ceil(n/group)]    f32 */
    /* The E4M3 pair's scale group: RAD_SCALE_GROUP (128), or 32 for an MXFP8 activation
     * (ERNIE-5.5's routed experts, whose grouped MXFP4 GEMM reads `a_group` 32). Set before
     * declare_qs; every producer and consumer of the pair takes it from cg(). */
    int64_t group = RAD_SCALE_GROUP;
    /* Power-of-two scales, ceil(log2(amax / 448)) (`quant_act_fp8`'s `ue8m0`), for MXFP8
     * per-32 expert activations. */
    bool    ue8m0 = false;
    /* Int8 codes of the same activation, for an int8 linear (LinearQ::i8): [max_tok, n] i8 and
     * an f32 scale per (row, block). Declared only for an int8 trunk (declare_qs's `i8`); written
     * by the linear's own quant_act_i8g from `x`, or by the producer when `q8_fed`. */
    rad_buf q8 = 0;
    rad_buf s8 = 0;
    /* The int8 pair's scale group: RAD_SCALE_GROUP, or RAD_I8_GROUP_WIDE for an IQ8R trunk, whose
     * producers and quantisers write one scale per (row, 256). s8 has ceil(n / g8) columns. */
    int64_t g8 = RAD_SCALE_GROUP;
    /* The producer writes q8/s8 instead of the E4M3 pair (a connection read with
     * HyperConn::Config::codes_i8, a gated quantiser, the attention gate or delta-net output
     * epilogue), so an int8 linear reading it declares no quantiser. Set by the model when it
     * declares the pair, before the wires are copied. */
    bool    q8_fed = false;
    /* With q8_fed: the producer's int8 codes are rotated, had_quant_act_i8g's (a `_had_quant_i8g`
     * producer), so only a weight stored rotated (LinearQ at i8a8h) reads them, and it declares
     * no quantiser of its own. Set by the model with q8_fed. */
    bool    q8_rot = false;
    /* The weights that read this activation are stored in a Walsh-Hadamard basis over `had` columns
     * (0: none): W_f = W . D . H, D the +-1 signs of the width (`had_sg`, 0 for all +1), H the
     * orthonormal Hadamard, prism-ml's Ternary Bonsai. The basis is the model's, whatever a weight
     * is stored as, and is wider than any fused quantiser's 128, so each linear rotates its own
     * input (had_rotate, `x` to `r`) and quantises `r` to plain int8. Set by declare_had. */
    int64_t    had = 0;
    rad_weight had_sg = 0;
    rad_buf    r = 0;   /* [max_tok, n] bf16 */

    /* The code pair the producer writes: int8 when the model fed it, E4M3 otherwise. */
    rad_buf cq() const { return q8_fed ? q8 : q; }
    rad_buf cs() const { return q8_fed ? s8 : s; }
    /* The scale group of cs(). */
    int64_t cg() const { return q8_fed ? g8 : group; }

    /* Declares the codes: the E4M3 pair with `fp8_pair`, the int8 pair with `i8` (an int8 model's
     * activations need no E4M3 plane taking arena); `x` is set by the caller.
     *
     * `rows` defaults to g.max_tok and must be given for any buffer that is not one row per token
     * (a MoE expert plane is `rows * top_k`, an encoder tower's its patch count); too small a value
     * overruns the arena (core/runtime/issue.cpp refuses such an issue). */
    int declare_qs(RadBuilder* b, Names& nm, const Geom& g, const char* name, int64_t n,
                   int64_t rows = 0, bool i8 = false, bool fp8_pair = true,
                   int64_t i8_group = RAD_SCALE_GROUP) {
        g8 = i8_group;
        /* bf16 linears read only `x` (Geom::w_bf16), so declare no codes; an unused plane would
         * still take arena space. */
        if (g.w_bf16) { q = s = q8 = s8 = 0; return RAD_OK; }
        const int64_t m = rows > 0 ? rows : g.max_tok;
        if (fp8_pair) {
            if (group <= 0) return RAD_E_INVAL;
            q = decl_b(b, nm.f("%s.q", name), RAD_F8E4M3, { m, n });
            s = decl_b(b, nm.f("%s.s", name), RAD_F32,    { m, (n + group - 1) / group });
            if (!q || !s) return RAD_E_INVAL;
        }
        if (i8) {
            q8 = decl_b(b, nm.f("%s.q8", name), RAD_I8,  { m, n });
            s8 = decl_b(b, nm.f("%s.s8", name), RAD_F32, { m, (n + g8 - 1) / g8 });
            if (!q8 || !s8) return RAD_E_INVAL;
        }
        return (fp8_pair || i8) ? RAD_OK : RAD_E_INVAL;
    }

    /* The int8 pair and the rotated row of an activation read by weights in the `block`-wide
     * Hadamard basis (`had` above). The producer writes `x` alone: there is no pair to feed. */
    int declare_had(RadBuilder* b, Names& nm, const Geom& g, const char* name, int64_t n,
                    int64_t block, rad_weight signs) {
        if (block <= 0 || n % block) {
            fprintf(stderr, "radiance: a %lld-wide Hadamard basis does not divide the %lld columns "
                            "of '%s'\n", (long long)block, (long long)n, name);
            return RAD_E_SHAPE;
        }
        had = block;
        had_sg = signs;
        r = decl_b(b, nm.f("%s.r", name), g.act_dtype, { g.max_tok, n });
        if (!r) return RAD_E_INVAL;
        return declare_qs(b, nm, g, name, n, 0, true, false);
    }

    /* The code pair of a model that learned from a probe whether its linears are rotated int8
     * (`i8`, at `i8_group` columns a scale): declare_qs's E4M3 pair for a block-fp8 model, and for
     * an int8 one int8 codes. Those are written by the producer's own rotating quantiser `fed_op`
     * (had_quant_act_i8g, or gated_had_quant_i8g behind a gated product) where the kernels serve
     * it, and the linears reading them declare none; where they do not (the CPU kernels) the
     * producer keeps its E4M3 pair and each linear quantises its own input from the bf16 plane.
     * `x` is set by the caller. */
    int declare_pair(RadBuilder* b, Names& nm, const Geom& g, const char* name, int64_t n,
                     int64_t rows, bool i8, int64_t i8_group, const char* fed_op) {
        if (i8 && (i8_group <= 0 || n % i8_group)) {
            fprintf(stderr, "radiance: the int8 linears keep one scale a %lld of K, which does not "
                            "divide this rank's %lld-wide '%s'\n",
                    (long long)i8_group, (long long)n, name);
            return RAD_E_UNSUPPORTED;
        }
        if (i8 && rad_op_declared(b, fed_op)) q8_fed = q8_rot = true;
        return declare_qs(b, nm, g, name, n, rows, i8, !q8_fed,
                          i8 ? i8_group : (int64_t)RAD_SCALE_GROUP);
    }

    /* ERNIE-5.5 trunk inputs: rotated int8 pair for IQ8R (g.i8_group), or ue8m0 E4M3 pair for a
     * block-FP8 trunk (g.native_fp). */
    int declare_trunk(RadBuilder* b, Names& nm, const Geom& g, const char* name, int64_t n,
                      int64_t rows = 0) {
        if (!g.i8_group) {
            if (!g.native_fp) {
                fprintf(stderr, "radiance: ernie55 requires an IQ8R or block-FP8 trunk "
                                "(Geom::i8_group and native_fp both unset for '%s')\n", name);
                return RAD_E_UNSUPPORTED;
            }
            ue8m0 = true;
            return declare_qs(b, nm, g, name, n, rows);
        }
        ue8m0 = false;
        if (!rad_op_declared(b, "had_quant_act_i8g")) {
            fprintf(stderr, "radiance: this container's trunk is IQ8R, which needs the int8 "
                            "activation quantiser had_quant_act_i8g, and no loaded library "
                            "declares it\n");
            return RAD_E_UNSUPPORTED;
        }
        return declare_pair(b, nm, g, name, n, rows, true, g.i8_group, "had_quant_act_i8g");
    }
    /* A trunk input a linear quantises itself from its bf16 plane (the product of a SiTU gate). */
    int declare_trunk_self(RadBuilder* b, Names& nm, const Geom& g, const char* name, int64_t n,
                           int64_t rows = 0) {
        if (!g.i8_group) {
            if (!g.native_fp) return RAD_E_UNSUPPORTED;
            ue8m0 = true;
            return declare_qs(b, nm, g, name, n, rows);
        }
        ue8m0 = false;
        return declare_qs(b, nm, g, name, n, rows, true, false, g.i8_group);
    }
};

/* Standalone activation quantiser with optional ue8m0 power-of-two scaling (for MXFP8 per-32
 * expert inputs). */
inline rad_op decl_quant_act_ex(RadBuilder* b, const char* op, int64_t rows, int64_t n,
                                int64_t group, const char* dtype, bool ue8m0, rad_buf x,
                                rad_buf q, rad_buf s) {
    if (ue8m0 && std::strcmp(op, "quant_act_fp8") != 0) {
        fprintf(stderr, "radiance: '%s' has no ue8m0 form\n", op);
        return 0;
    }
    const RadParam ps[5] = { RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_INT("group", group),
                             RAD_STR("dtype", dtype), RAD_INT("ue8m0", 1) };
    return rw(b, rad_decl_op(b, op, ps, ue8m0 ? 5 : 4, RAD_NOWEIGHTS), { x }, { q, s });
}

/* Rows of an activation into (or, `inverse`, out of) the Hadamard basis its reader's weight is
 * stored in (ActQ::had): y = H (D x), or D (H x). `y` may be `x`. */
inline rad_op decl_had_rotate(RadBuilder* b, int64_t rows, int64_t n, int64_t block, bool inverse,
                              const char* dtype, rad_weight signs, rad_buf x, rad_buf y) {
    const RadParam ps[] = { RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_INT("block", block),
                            RAD_INT("inverse", inverse ? 1 : 0), RAD_STR("dtype", dtype) };
    return rw(b, rad_decl_op(b, "had_rotate", ps, (int)(sizeof ps / sizeof ps[0]),
                             signs ? &signs : nullptr, signs ? 1 : 0),
              { x }, { y });
}

/* ERNIE-5.5 standalone trunk quantiser over `a.x` (rotated int8 or ue8m0 E4M3). */
inline rad_op decl_trunk_quant(RadBuilder* b, int64_t rows, int64_t n, const ActQ& a) {
    return a.q8_fed
        ? decl_quant_act_ex(b, "had_quant_act_i8g", rows, n, a.cg(), "bf16", false, a.x,
                            a.cq(), a.cs())
        : decl_quant_act_ex(b, "quant_act_fp8", rows, n, a.cg(), "bf16", a.ue8m0, a.x,
                            a.cq(), a.cs());
}

/* The fused attention prologue's row band, shared by the block issuing it, the rope table fill,
 * the QSA indexer reading that table, and the step deciding whether to fill it.
 *
 * The fusion is bit-exact against the unfused path (r4d_selftest asserts byte equality over 1.8M
 * elements at both gain widths; it reproduces `r4d_rmsnorm_bf16`'s sum-of-squares order). It stops
 * at the 64-row decode band, like the narrow GEMM and the gated fold: at a 2048-token chunk the
 * four separate kernels already fill the device and the fused form, which recomputes each rotary
 * partner's normed value, is slightly slower. */
inline int64_t qk_fuse_rows(const Geom& g) {
    return g.max_tok < 64 ? g.max_tok : 64;
}

/* The rope table's height. `rope_table` writes each position at its own row, so the table needs a
 * row for every position a step can name, and speculative steps (verify and draft rounds) name up
 * to `max_spec` positions past `max_ctx`; one more row is margin. */
inline int64_t rope_table_rows(const Geom& g) {
    return g.max_ctx + (g.max_spec > 0 ? (int64_t)g.max_spec : 0) + 1;
}

/* ================================================================== the activation quantiser */
struct QuantAct {
    ActQ  a{};
    int64_t n  = 0;
    rad_op  op = 0;

    int  declare(RadBuilder* b, const Geom& g, const ActQ& act, int64_t width);
    /* `r0`/`rows` narrow it to a row range: in a mixed step only the prefill rows need the
     * standalone quantiser, since the recurrent path quantises in its epilogue. */
    void step(RadCtx* c, int64_t T, int64_t r0 = 0, int64_t rows = 0) const;
    /* Like step(), but explicitly ranges by `rows` via RAD_ISSUE_N for sub-batch streams where
     * `rows` differs from `batch->n_tok` (e.g. DiT timestep/stream quantisers). */
    void step_n(RadCtx* c, int64_t T, int64_t r0 = 0, int64_t rows = 0) const;
};

inline int QuantAct::declare(RadBuilder* b, const Geom& g, const ActQ& act, int64_t width) {
    a = act;
    n = width;
    /* Nothing to quantise for a bf16 model, or for an activation whose readers rotate and quantise
     * it themselves (ActQ::had): no op, and step() issues nothing. */
    if (g.w_bf16 || a.had) { op = 0; return a.x ? RAD_OK : RAD_E_INVAL; }
    if (!a.x || !a.cq() || !a.cs() || n <= 0) return RAD_E_INVAL;
    if (a.ue8m0 && a.q8_fed) return RAD_E_UNSUPPORTED;
    /* `dtype` is the input's (bf16); the op name gives the output format. An input fed at int8
     * codes is quantised by quant_act_i8g into its int8 pair, or by had_quant_act_i8g where they
     * are rotated (ActQ::q8_rot). */
    const char* qop = a.q8_fed ? (a.q8_rot ? "had_quant_act_i8g" : "quant_act_i8g") : "quant_act_fp8";
    op = decl_quant_act_ex(b, qop, g.max_tok, n, a.cg(), g.dtype, a.ue8m0, a.x, a.cq(), a.cs());
    return op ? RAD_OK : RAD_E_INVAL;
}

inline void QuantAct::step(RadCtx* c, int64_t T, int64_t r0, int64_t rows) const {
    if (!op) return;
    if (rows <= 0) rows = T - r0;
    RAD_ISSUE_N(c, op, rows, brow_slice(a.x, r0, rows, n), brow_slice(a.cq(), r0, rows, n),
                brow_slice(a.cs(), r0, rows, n / a.cg()));
}

inline void QuantAct::step_n(RadCtx* c, int64_t T, int64_t r0, int64_t rows) const {
    if (!op) return;
    if (rows <= 0) rows = T - r0;
    RAD_ISSUE_N(c, op, rows, brow_slice(a.x, r0, rows, n), brow_slice(a.cq(), r0, rows, n),
                brow_slice(a.cs(), r0, rows, n / a.cg()));
}

/* ================================== the quantiser folded into the op that produces the row
 *
 * A standalone quantiser is mostly launch cost (an 82 KiB row), and most have a producer in the
 * same block:
 *
 *     rmsnorm -> quant     the input of every attention, GDN and MLP linear
 *     silu_mul -> quant    down_proj's input
 *
 * libr4d's `rmsnorm_quant_fp8` and `gated_quant_fp8` quantise in the producer's pass. They still
 * write the bf16 output and take the codes from the bf16-rounded value, so the bytes match the
 * unfused pair exactly.
 *
 * The residual add folds in too. Every block ends with out-projection into the shared `h`,
 * all-reduce, `x += h`, and begins with a norm of `x`, so the add moves to the next block's norm,
 * which already reads both buffers; `fold` says a block has a predecessor to add. The kernel rounds
 * the sum to bf16 and stores it before normalising (unlike the int8 sibling, which keeps the more
 * accurate f32 sum), reproducing the unfused pair byte for byte. */
/* Whether the two-rank all-reduce at `T` rows uses the exact wire. Must match the plugin's
 * `all_reduce` row, which decides from the same three facts: lossy wire not accepted, a message
 * the rotation's group of 64 does not tile, or a message under the byte floor. Every rank
 * evaluates it on the same T.
 *
 * The 6-bit wire carries 2.6x fewer bytes and the fused kernel carries both payloads, so this
 * chooses the fused op's wire; `ar_fused_ok` says whether a fused form exists. The floor exists
 * because small messages (one sequence, T around 8) lose more to the rotation's arithmetic than
 * they save in bytes, while from two sequences up the compressed wire wins increasingly; 128 KiB
 * sits between the regimes.
 */
inline bool ar_wire_is_exact(const Geom& g, int64_t T) {
    if (g.world != 2) return false;
    const int64_t numel = T * g.n_embd;
    if (numel <= 0) return false;
    if (g.wire_exact) return true;
    if (numel % 64) return true;
    return numel * 2 < g.wire_min_bytes;   /* bf16 on the wire */
}

/* The compressed fused form's packing chunk, in elements. The kernel gives each block whole rows
 * (the sum of squares closes over one row), so a chunk must not straddle a row. Fixed here so
 * every rank decides identically at declare whether the op exists. */
static const int64_t kArWire6Chunk = 512;

/* Whether the all-reduce at `T` rows can be folded into the following norm: always on the exact
 * wire, on the compressed one when a chunk tiles the row. The preceding block asks the same
 * question before skipping its own collective. */
inline bool ar_fused_ok(const Geom& g, int64_t T) {
    if (g.world != 2 || T * g.n_embd <= 0) return false;
    return ar_wire_is_exact(g, T) || (g.n_embd % kArWire6Chunk) == 0;
}

/* The four-rank lossy wire's tile: tiered int8 in groups of 32 that may not straddle a shard, so a
 * message whose element count is not a multiple of 128 goes out exact. */
static const int64_t kArWideWireTile = 128;

/* The most rows a decode or verify step carries: 1 + max_spec per sequence, at most max_tok. The
 * four-rank fused write and gather are declared up to this, and ar_wide_write_exact takes no
 * larger step. */
inline int64_t ar_wide_write_rows(const Geom& g) {
    const int64_t r = g.max_seqs * (1 + (g.max_spec > 0 ? g.max_spec : 0));
    return r < g.max_tok ? r : g.max_tok;
}

/* Rows the exact fused write is declared for: every step at two ranks, decode and verify steps at
 * four (ar_wide_write_rows), none otherwise. */
inline int64_t ar_exact_write_rows(const Geom& g) {
    if (g.world == 2) return g.max_tok;
    if (g.world == 4 || g.world == 6) return ar_wide_write_rows(g);
    return 0;
}

/* Whether a four-rank step takes the fused write (ar_hc_write, exact one-shot only). Both must hold:
 *
 *   rows      T <= ar_wide_write_rows (decode and verify steps). Larger steps keep the separate
 *             `all_reduce`, whose size bands choose one-shot or two-shot. This is a cost bound,
 *             not a correctness one.
 *   exact     --tp-wire exact, or a message the four-rank lossy row sends exact anyway
 *             (not a multiple of kArWideWireTile, or under `min_bytes`).
 *
 * ar_wire_is_exact stays false off two ranks: the embedding's collective uses it to ask whether
 * layer 0's fused norm absorbs the reduction, and at four ranks none does. */
inline bool ar_wide_write_exact(const Geom& g, int64_t T) {
    if ((g.world != 4 && g.world != 6) || T < 1 || T > ar_wide_write_rows(g)) return false;
    const int64_t numel = T * g.n_embd;
    if (numel <= 0) return false;
    if (g.wire_exact) return true;
    if (g.world == 6) return false;   /* TP6 exposes exact collectives only. */
    if (numel % kArWideWireTile) return true;
    return numel * 2 < g.wire_min_bytes;   /* bf16 on the wire */
}

/* Whether a gated residual's exact fused write takes the all-reduce at T rows: at two ranks when
 * the wire is exact, at four per ar_wide_write_exact. Asked by both the write (HyperConn::ar_write)
 * and the preceding block (ar_taken with kArOutExact). */
inline bool ar_exact_write_takes(const Geom& g, int64_t T) {
    return g.world == 2 ? ar_wire_is_exact(g, T) : ar_wide_write_exact(g, T);
}

/* Which wires the consumer of a block's all-reduce takes; a block is declared without knowing what
 * follows, so the architecture tells it:
 *
 *   kArOutNorm   the next block's norm, which takes either wire it has a fused form for
 *                (ar_fused_ok);
 *   kArOutExact  a gated residual's write with the exact fused form only, so a message that would
 *                go out compressed stays with the block (ar_exact_write_takes -- at four ranks
 *                also one of a step larger than a decode or verify step);
 *   kArOutBoth   a gated residual's write with a fused form on each wire, which takes every
 *                message (HyperConn::ar_take). */
enum ArOut : int {
    kArOutNorm  = 0,
    kArOutExact = 1,
    kArOutBoth  = 2,
};

/* Whether a block skips its own all-reduce because its consumer takes it. The consumer asks the
 * same question of the same T, so exactly one of them issues it. */
inline bool ar_taken(const Geom& g, int64_t T, bool out, int take) {
    if (!out) return false;
    if (take == kArOutBoth)  return true;
    if (take == kArOutExact) return ar_exact_write_takes(g, T);
    return ar_fused_ok(g, T);
}

/* A caller that takes a block's all-reduce a piece at a time (qwen4exp_fp8's pipelined prefill).
 * A block whose last stages are per row finishes its output `rows` rows at a time and calls `done`
 * behind every piece but the last, so the caller can start that piece's reduction while the block
 * works on the next; `handed` counts the calls. A block that cannot cut its output calls nothing
 * and the caller issues every piece itself. The last piece is always the caller's: it waits for the
 * first pieces, and a wait on the second lane is a wait on everything issued there. */
struct ArPieces {
    int64_t rows = 0;
    void  (*done)(void* u, int64_t r0, int64_t n) = nullptr;
    void*   u = nullptr;
    int64_t handed = 0;
    /* Optional, on the card: {0, rows, T} for a step of one prefill sequence in two pieces, so a
     * block whose recurrence runs over cu_seqlens can run it a piece at a time (each piece the
     * chunk a span of 1 makes, the state carried through the cache) and hand off the first
     * piece's reduction before the second piece's projection. Null for any other step. */
    const int32_t* cu = nullptr;
    /* The caller normed each piece's input itself (qwen35_fp8's pipelined prefill, on the second
     * lane behind the previous block's piece), so a block with its own norm takes the piece path
     * as one with an external input does and skips that norm. */
    bool in_ready = false;
    bool cuts(int64_t T) const { return done && rows > 0 && T > rows; }
    void hand(int64_t r0, int64_t n) { done(u, r0, n); ++handed; }
};

/* Whether a MoE block's gather is folded into the following reduction (ar_gather_hc_write).
 * `rows` and `rows6` are the fused op's declared bounds on the exact and rotated wires (0 if not
 * declared), at most one MoE pass, so a served step is a single pass. The step's wire picks the
 * bound: `rows` wherever ar_exact_write_takes (at four ranks `rows6` is always 0). The block and
 * the write ask this with the same T and bounds, so they agree. */
inline bool gather_taken(const Geom& g, int64_t T, int64_t rows, int64_t rows6) {
    const int64_t r = ar_exact_write_takes(g, T) ? rows : rows6;
    return r > 0 && T <= r;
}

/* Which preceding collective a norm may absorb.
 *
 * `kArAny`: a layer boundary, where the predecessor reduced partial sums and the compressed wire is
 * acceptable.
 *
 * `kArExact`: the embedding. Its collective sums disjoint rows (one rank has the token, the others
 * zeros), so a lossy wire would only degrade an exact value at the model's input, and would differ
 * from the drafter's exact embedding reduction, hurting acceptance. A prompt of a few dozen tokens
 * crosses --tp-wire-min-kb, so allowing it changes greedy text. Exact-only keeps the decode fold
 * and leaves prefill on the standalone collective. */
enum ArFold : int {
    kArNone  = 0,
    kArAny   = 1,
    kArExact = 2,
};

/* Where trunk layer `l` of `n` does its residual add, for a trunk of fp8 blocks whose feed-forward
 * always folds its mixer's delta into its own norm (NormQuant), so a mixer never adds.
 *
 * The mixer folds its predecessor's delta unless it is layer 0 or follows a layer that kept its
 * add. A feed-forward keeps its add where something reads `x` between blocks: a drafter tap (in
 * `taps`), which must see the layer's real output, and the final norm, a plain `rmsnorm` with no
 * residual operand.
 *
 * The all-reduce moves with the add, at two ranks only (tp1 has no collective and there is no
 * fused kernel at four): a block's norm absorbs the preceding collective where it folds. Layer 0's
 * mixer does not fold but absorbs the vocab-sharded embedding's reduction (`embed_ar`), exact
 * only (kArExact). */
struct LayerFold {
    bool mix_fold   = false;
    int  mix_ar_in  = kArNone;
    bool mix_ar_out = false;   /* the mixer leaves its collective to the feed-forward's norm */
    bool mlp_add    = false;
    int  mlp_ar_in  = kArNone;
    bool mlp_ar_out = false;
};

inline LayerFold layer_fold(const Geom& g, int64_t l, int64_t n, const int* taps, int n_taps,
                            bool embed_ar) {
    auto tapped = [&](int64_t i) { return std::find(taps, taps + n_taps, (int)i) != taps + n_taps; };
    const bool tp2 = g.world == 2;
    LayerFold f;
    f.mix_fold   = l > 0 && !tapped(l - 1);
    f.mix_ar_in  = !tp2 ? kArNone : f.mix_fold ? kArAny : (l == 0 && embed_ar) ? kArExact : kArNone;
    f.mix_ar_out = tp2;
    f.mlp_add    = tapped(l) || l + 1 >= n;
    f.mlp_ar_in  = tp2 ? kArAny : kArNone;
    f.mlp_ar_out = tp2 && !f.mlp_add;
    return f;
}

struct NormQuant {
    ActQ     a{};
    rad_weight w = 0;
    /* The norm's input: the residual stream, or with a fold the previous block's delta, which the
     * op first adds into the stream (`res`). */
    rad_buf    src = 0;
    rad_buf    res = 0;
    rad_op     op = 0;
    rad_op     op_add = 0;
    /* The same op with the preceding all-reduce folded in, declared when the caller passes
     * `fuse_ar` (this norm is the collective's sole consumer). Both forms are declared and step()
     * chooses, since the wire depends on T; the predecessor asks the same question and skips its
     * own all_reduce on the same answer. */
    rad_op     op_arn = 0;
    /* The fused form on the rotated 6-bit wire, taken from the second concurrent sequence up
     * (the T * n_embd * 2-byte message then crosses --tp-wire-min-kb). The wire is a declare-time
     * parameter, hence a separate op. */
    rad_op     op_arn6 = 0;
    /* The ops write had_quant_act_i8g's rotated int8 codes into the int8 pair (ActQ::q8_rot). */
    bool       hi8 = false;
    bool       plain = false; /* a consumer keeps BF16 or quantizes its own rows */
    Geom       gm{};
    /* The row width, for turning a row slice into element offsets. */
    int64_t    n = 0;

    int  declare(RadBuilder* b, const Geom& g, rad_weight gain, rad_buf x, const ActQ& act,
                 int64_t n, rad_buf residual = 0, int64_t max_rows = 0, int fuse_ar = kArNone);
    void step(RadCtx* c, int64_t T, int64_t r0 = 0, int64_t rows = 0) const;
    /* The op this step runs: the fused form for the step's wire if declared, else the plain op. */
    rad_op pick(int64_t T) const {
        if (op_arn && ar_wire_is_exact(gm, T)) return op_arn;
        if (op_arn6 && ar_fused_ok(gm, T)) return op_arn6;
        return op;
    }
    /* Asked by the preceding block before issuing its own collective. */
    bool takes_ar(int64_t T) const { return pick(T) != op; }
    /* The plain op whatever the wire, for a caller that issued the preceding all-reduce itself
     * (qwen35_fp8's pipelined prefill, which runs it narrow beside compute). */
    void step_plain(RadCtx* c, int64_t T, int64_t r0 = 0, int64_t rows = 0) const;
};

inline int NormQuant::declare(RadBuilder* b, const Geom& g, rad_weight gain, rad_buf x,
                                 const ActQ& act, int64_t n, rad_buf residual,
                                 int64_t max_rows, int fuse_ar) {
    a = act;
    w = gain;
    src = x;
    res = residual;
    gm = g;
    this->n = n;                    /* the parameter shadows the member; the member is the pitch */
    plain = !a.cq() && !a.cs();
    op_add = op_arn = op_arn6 = 0;
    if (plain) {
        if (!src || !a.x || !w || n <= 0 || (!res && fuse_ar != kArNone))
            return RAD_E_INVAL;
        const int64_t M = max_rows > 0 ? max_rows : g.max_tok;
        if (res) {
            op_add = rw(b, RAD_OP(b, "add",
                            RAD_PARAMS(RAD_RANGE("M", 1, M), RAD_INT("n", n),
                                       RAD_STR("dtype", g.dtype)), RAD_NOWEIGHTS),
                        {res, src}, {res});
            if (!op_add) return RAD_E_INVAL;
        }
        op = rw(b, RAD_OP(b, "rmsnorm",
                    RAD_PARAMS(RAD_RANGE("M", 1, M),
                               RAD_INT("n", n), RAD_F64("eps", g.eps),
                               RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype)), RAD_WEIGHTS(w)),
                {res ? res : src}, {a.x});
        if (!op) return RAD_E_INVAL;
        if (res && fuse_ar != kArNone && g.world == 2) {
            op_arn = rw(b, RAD_OP(b, "ar_rmsnorm",
                            RAD_PARAMS(RAD_RANGE("M", 1, M), RAD_INT("n", n),
                                       RAD_F64("eps", g.eps), RAD_INT("world_size", g.world),
                                       RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd)),
                            RAD_WEIGHTS(w)),
                        {src, res}, {src, res, a.x});
            if (!op_arn) return RAD_E_INVAL;
        }
        return RAD_OK;
    }
    /* bf16 models of this family take block inputs from hc_read and declare no block norm; a
     * pre-norm bf16 model uses the bf16 blocks. */
    if (g.w_bf16) {
        fprintf(stderr, "radiance: a fused norm and quantiser was declared on a model whose "
                        "linears are bf16; its blocks take a prepared input instead\n");
        return RAD_E_UNSUPPORTED;
    }
    if (a.ue8m0) {
        fprintf(stderr, "radiance: rmsnorm_quant_fp8 has no ue8m0 form\n");
        return RAD_E_UNSUPPORTED;
    }
    /* Rotated int8 codes (ActQ::q8_rot) come from the `_had_quant_i8g` twins, into the int8
     * pair; the model checked they are declared before feeding. Otherwise E4M3, as always. */
    hi8 = a.q8_fed && a.q8_rot;
    const rad_buf cq = hi8 ? a.q8 : a.q, cs = hi8 ? a.s8 : a.s;
    if (!src || !a.x || !cq || !cs || !w || n <= 0) return RAD_E_INVAL;
    op = RAD_OP(b, hi8 ? "rmsnorm_had_quant_i8g" : "rmsnorm_quant_fp8",
                RAD_PARAMS(RAD_RANGE("M", 1, max_rows > 0 ? max_rows : g.max_tok),
                           RAD_INT("n", n), RAD_F64("eps", g.eps),
                           RAD_INT("group", a.cg()), RAD_STR("dtype", g.dtype),
                           RAD_F64("wadd", g.wadd)),
                RAD_WEIGHTS(w));
    if (!op) return RAD_E_INVAL;
    /* Arrays rather than rw(): the sets are conditional, and a braced list in a ternary is not
     * lifetime-extended. `residual` is INOUT, so it is in both sets; otherwise the planner could
     * reorder a reader around it. */
    rad_buf rd[2] = { src, res };
    rad_buf wr[4] = { cq, cs, a.x, res };
    rad_op_reads (b, op, rd, res ? 2 : 1);
    rad_op_writes(b, op, wr, res ? 4 : 3);

    /* The fused form also writes the reduced message into `src`. With a fold, `src` is `a.x`,
     * already in the write set; without one it is the residual stream, so it is added (as `res`'s
     * slot) to keep liveness correct.
     *
     * `res` is optional: the embedding's partial (vocab-sharded) lookup also needs this reduction,
     * with `x` the stream and no residual. The kernel supports it (r4d_fused_quant_fp8.hip) and the
     * schema marks `residual` optional. */
    if (fuse_ar && g.world == 2) {
        op_arn = RAD_OP(b, hi8 ? "ar_rmsnorm_had_quant_i8g" : "ar_rmsnorm_quant_fp8",
                        RAD_PARAMS(RAD_RANGE("M", 1, max_rows > 0 ? max_rows : g.max_tok),
                                   RAD_INT("n", n), RAD_F64("eps", g.eps),
                                   RAD_INT("group", a.cg()),
                                   RAD_INT("world_size", g.world),
                                   RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd)),
                        RAD_WEIGHTS(w));
        if (!op_arn) return RAD_E_INVAL;
        rad_buf wr_ar[4] = { cq, cs, a.x, res ? res : src };
        rad_op_reads (b, op_arn, rd, res ? 2 : 1);
        rad_op_writes(b, op_arn, wr_ar, 4);

        /* Only where the compressed wire is reachable and servable: a lossy payload accepted, and
         * the width tiled by the chunk (otherwise a fatal step-time shape refusal). */
        if (fuse_ar != kArExact && !g.wire_exact && (n % kArWire6Chunk) == 0) {
            op_arn6 = RAD_OP(b, hi8 ? "ar_rmsnorm_had_quant_i8g" : "ar_rmsnorm_quant_fp8",
                             RAD_PARAMS(RAD_RANGE("M", 1, max_rows > 0 ? max_rows : g.max_tok),
                                        RAD_INT("n", n), RAD_F64("eps", g.eps),
                                        RAD_INT("group", a.cg()),
                                        RAD_INT("world_size", g.world),
                                        RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd),
                                        RAD_INT("wire", 6)),
                             RAD_WEIGHTS(w));
            if (!op_arn6) return RAD_E_INVAL;
            rad_op_reads (b, op_arn6, rd, res ? 2 : 1);
            rad_op_writes(b, op_arn6, wr_ar, 4);
        }
    }
    return RAD_OK;
}

/* step() below with the plain op, whatever the wire. */
inline void NormQuant::step_plain(RadCtx* c, int64_t T, int64_t r0, int64_t rows) const {
    if (rows <= 0) rows = T - r0;
    if (plain) {
        if (op_add)
            RAD_ISSUE_N(c, op_add, rows, brow_slice(res, r0, rows, n),
                        brow_slice(src, r0, rows, n), brow_slice(res, r0, rows, n));
        RAD_ISSUE_N(c, op, rows, brow_slice(res ? res : src, r0, rows, n), RAD_W(w),
                    brow_slice(a.x, r0, rows, n));
        return;
    }

    RAD_ISSUE_N(c, op, rows, brow_slice(src, r0, rows, n),
                res ? brow_slice(res, r0, rows, n) : RAD_NONE, RAD_W(w),
                brow_slice(hi8 ? a.q8 : a.q, r0, rows, n),
                brow_slice(hi8 ? a.s8 : a.s, r0, rows, n / (hi8 ? a.g8 : (int64_t)RAD_SCALE_GROUP)),
                brow_slice(a.x, r0, rows, n));
}

/* `r0`/`rows` select a row slice, defaulting to the whole step (`brow_slice` at offset 0 equals
 * `brows`). Slicing lets a block run in passes (the routed feed-forward). Each slice must land in
 * the same bucket-table band as the whole (core/runtime/ctx.h), or a different kernel with a
 * different summation order would run. */
inline void NormQuant::step(RadCtx* c, int64_t T, int64_t r0, int64_t rows) const {
    if (rows <= 0) rows = T - r0;
    if (plain) {
        if (op_arn && ar_wire_is_exact(gm, T)) {
            RAD_ISSUE_N(c, op_arn, rows, brow_slice(src, r0, rows, n),
                        brow_slice(res, r0, rows, n), RAD_W(w), brow_slice(a.x, r0, rows, n));
            return;
        }
        if (op_add)
            RAD_ISSUE_N(c, op_add, rows, brow_slice(res, r0, rows, n),
                        brow_slice(src, r0, rows, n), brow_slice(res, r0, rows, n));
        RAD_ISSUE_N(c, op, rows, brow_slice(res ? res : src, r0, rows, n), RAD_W(w),
                    brow_slice(a.x, r0, rows, n));
        return;
    }

    RAD_ISSUE_N(c, takes_ar(T) ? pick(rows) : op, rows, brow_slice(src, r0, rows, n),
                res ? brow_slice(res, r0, rows, n) : RAD_NONE, RAD_W(w),
                brow_slice(hi8 ? a.q8 : a.q, r0, rows, n),
                brow_slice(hi8 ? a.s8 : a.s, r0, rows, n / (hi8 ? a.g8 : (int64_t)RAD_SCALE_GROUP)),
                brow_slice(a.x, r0, rows, n));
}

/* rmsnorm + QuantAct, fused into rmsnorm_had_quant_i8g when rotated i8 is declared. */
struct NormQuantPair {
    rad_op   op_norm = 0;
    QuantAct q{};
    bool     fused = false;

    int declare(RadBuilder* b, const Geom& g, rad_weight gain, rad_buf src, const ActQ& a,
                int64_t n) {
        fused = false;
        if (a.q8_fed && a.q8_rot && rad_op_declared(b, "rmsnorm_had_quant_i8g") != 0) {
            op_norm = rw(b,
                         RAD_OP(b, "rmsnorm_had_quant_i8g",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", n),
                                           RAD_F64("eps", g.eps), RAD_INT("group", a.cg()),
                                           RAD_STR("dtype", "bf16"), RAD_F64("wadd", 0.0)),
                                RAD_WEIGHTS(gain)),
                         { src }, { a.cq(), a.cs(), a.x });
            fused = op_norm != 0;
            return op_norm ? RAD_OK : RAD_E_INVAL;
        }
        op_norm = rw(b,
                     RAD_OP(b, "rmsnorm",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", n),
                                       RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(gain)),
                     { src }, { a.x });
        if (!op_norm) return RAD_E_INVAL;
        return q.declare(b, g, a, n);
    }

    void step(RadCtx* c, int64_t T, rad_weight gain, rad_buf src, const ActQ& a) const {
        if (fused) {
            RAD_ISSUE_N(c, op_norm, T, brows(src, T), RAD_NONE, RAD_W(gain), brows(a.cq(), T),
                        brows(a.cs(), T), brows(a.x, T));
        } else {
            RAD_ISSUE_N(c, op_norm, T, brows(src, T), RAD_W(gain), brows(a.x, T));
            q.step(c, T);
        }
    }
};

/* Gate activation then quantise, over a [gate|up] input. `act` names the gate: "silu" for
 * down_proj's input, "sigmoid" for a gated attention o_proj's. */
struct GateQuant {
    ActQ a{};
    rad_op op = 0;
    /* The swiglu_clamped path (`limit` > 0): `op` writes the clamped bf16 product and `op_quant`
     * quantises it into the codes; with `clamped_fused`, `op` is `swiglu_clamped_quant_fp8` doing
     * both and `op_quant` is unset. */
    rad_op op_quant = 0;
    bool clipped = false;
    /* Set before declare: serve the clamped path as one `swiglu_clamped_quant_fp8` where a loaded
     * library declares it and it resolves (E4M3 codes), or as one `swiglu_clamped_had_quant_i8g`
     * (rotated int8 codes, the GLM plugin's). Byte-identical to the pair either way. */
    bool fuse_clamped = false;
    bool clamped_fused = false;
    /* Whether the bf16 product is written. A consumer of the bf16 value must request it
     * (docs/OPS.md), but a block-fp8 down_proj reads only codes and scales; only one that reads
     * the bf16 plane (LinearQ::reads_x) needs it. Skipping it saves [T, n_ff] per layer (18.2 GB
     * over a 16k prefill). Left out of the write list, not just passed absent, so the plan is
     * accurate. */
    bool   want_x = true;
    /* The output width; `gate_up` is 2n wide. */
    int64_t n = 0;
    /* `silu_mul` into the bf16 plane alone, for a model whose linears are bf16 (Geom::w_bf16). */
    bool   bf16 = false;
    /* If the fused rotated SiLU op is unavailable, `op` writes the bf16 product with `silu_mul`.
     * `op_q` then rotates and quantises it with `had_quant_act_fp8` or `had_quant_act_i8g`. */
    rad_op op_q = 0;
    /* act "relu2" (Nemotron-H's ungated experts): `gate_up` is one part, n wide, and `op` is
     * act_mul's relu over it twice, relu(x)^2 into the bf16 plane, which `op_q` quantises (rotated
     * for a rotated weight). No fused form yet: the plane is written either way.
     *
     * With `limit` > 0 the ungated product is Mistral's tanh-clamped one instead (NemoChonk's
     * routed, shared and dense feed-forwards; the MistralLarge5 specification):
     * `relu2_clamped`, max(limit tanh(x / limit), 0)^2, a single-operand op (`relu2_unary`). */
    bool   ungated = false;
    bool   relu2_unary = false;
    /* Set before declare, with "relu2" and a limit: round the clamp to the plane's dtype before
     * squaring (`relu2_clamped`'s `round`), the routed-expert reference (per the reference MoE).
     * Off: f32 throughout and one rounding, the dense/shared-expert kernel (ML5/mlp.py:17-35). */
    bool   relu2_round = false;
    /* Optional 1-element i32 active-row count (e.g., eoff[ne] on expert-parallel MoE) read by
     * relu2_clamped_quant_fp8 to skip empty routed tail slots. Set before declare. */
    rad_buf active_rows_buf = 0;
    int64_t active_rows_off = 0;
    bool    clamped_fp8 = false;

    /* Set before declare: the product in bf16 alone, as for bf16 linears, for a consumer that
     * quantises its input itself (an int8 linear's op_q). */
    bool silu_only = false;

    /* act "situ" (ERNIE-5.5's SituAndMul): `op` is situ_mul over [gate|up] into the bf16 plane,
     * and when not bf16/silu_only, `op_q` is quant_act_fp8 over it at the pair's group (and ue8m0
     * for MXFP8 per-32 expert inputs). The constants are set before declare. */
    bool   situ = false;
    double situ_beta = 4.0, situ_linear_beta = 25.0;

    /* `step`: with `limit`, clip after the SiLU (`swiglu_step`, Ling-3.0) rather than before it
     * (`swiglu_clamped`, GLM-5.3). `alpha > 0`: GPT-OSS clamped SwiGLU (`swiglu_oss`) with
     * `(up + 1) * gate * sigmoid(alpha * gate)`. Neither has a fused quantiser, so the pair runs. */
    int  declare(RadBuilder* b, const Geom& g, rad_buf gate_up, const ActQ& act, int64_t n,
                 const char* act_name = "silu", int64_t max_rows = 0, bool bf16_out = true,
                 bool rot = false, double limit = 0, bool step = false, double alpha = 0);
    void step(RadCtx* c, rad_buf gate_up, int64_t T, int64_t r0 = 0, int64_t rows = 0) const;
};

/* `rot` selects a different op (`gated_had_quant_fp8`), whose rotated codes only a weight stored
 * with the matching rotation can read; used for the routed MoE down projection at four bits. The
 * bf16 output is unrotated either way. */
inline int GateQuant::declare(RadBuilder* b, const Geom& g, rad_buf gate_up, const ActQ& act,
                                 int64_t n, const char* act_name, int64_t max_rows,
                                 bool bf16_out, bool rot, double limit, bool step, double alpha) {
    a = act;
    want_x = bf16_out;
    op_quant = 0;
    this->n = n;
    /* bf16 linears and `silu_only` read the product itself: `silu_mul` into the bf16 plane only,
     * and no rotation. */
    bf16 = g.w_bf16 || silu_only;
    clipped = limit > 0;
    clamped_fused = false;
    clamped_fp8 = false;
    if (!std::isfinite(limit) || limit < 0) return RAD_E_INVAL;
    ungated = std::strcmp(act_name, "relu2") == 0;
    situ = std::strcmp(act_name, "situ") == 0;
    if (situ) {
        if (!gate_up || (want_x && !a.x) || n <= 0 || clipped || rot || (a.q8_fed && a.ue8m0) ||
            !(situ_beta > 0) || !(situ_linear_beta > 0) || (!bf16 && (!a.cq() || !a.cs()))) {
            fprintf(stderr, "radiance: a SiTU gate is situ_mul over [gate|up] into the bf16 plane, "
                            "then an activation quantiser; unclamped, unrotated E4M3, positive "
                            "betas\n");
            return RAD_E_INVAL;
        }
        const int64_t rows = max_rows > 0 ? max_rows : g.max_tok;
        const bool hi8 = !bf16 && a.q8_fed && a.q8_rot;
        if (hi8 && rad_op_declared(b, "gated_had_quant_i8g")) {
            op_q = 0;
            op = RAD_OP_OPT(b, "gated_had_quant_i8g",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                       RAD_INT("group", a.cg()), RAD_STR("dtype", g.dtype),
                                       RAD_STR("act", "situ"), RAD_F64("gate_cap", situ_beta),
                                       RAD_F64("up_cap", situ_linear_beta)),
                            RAD_NOWEIGHTS);
            if (op) {
                if (want_x && !a.x) return RAD_E_INVAL;
                const rad_buf wr[3] = { a.cq(), a.cs(), a.x };
                rad_op_reads(b, op, &gate_up, 1);
                rad_op_writes(b, op, wr, want_x ? 3 : 2);
                return RAD_OK;
            }
        }
        if (!bf16 && !a.q8_fed && a.cg() == 32 && rad_op_declared(b, "gated_quant_fp8")) {
            op_q = 0;
            const RadParam ps[8] = {
                RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_INT("group", a.cg()),
                RAD_STR("dtype", g.dtype), RAD_STR("act", "situ"),
                RAD_F64("gate_cap", situ_beta), RAD_F64("up_cap", situ_linear_beta),
                RAD_INT("ue8m0", 1),
            };
            op = rad_decl_op_optional(b, "gated_quant_fp8", ps, a.ue8m0 ? 8 : 7, RAD_NOWEIGHTS);
            if (op) {
                if (want_x && !a.x) return RAD_E_INVAL;
                const rad_buf wr[3] = { a.cq(), a.cs(), a.x };
                rad_op_reads(b, op, &gate_up, 1);
                rad_op_writes(b, op, wr, want_x ? 3 : 2);
                return RAD_OK;
            }
        }
        if (!a.x) {
            fprintf(stderr, "radiance: a SiTU gate requires a.x without gated_had_quant_i8g\n");
            return RAD_E_INVAL;
        }
        want_x = true;
        op = rw(b, RAD_OP(b, "situ_mul",
                   RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                              RAD_F64("gate_cap", situ_beta), RAD_F64("up_cap", situ_linear_beta),
                              RAD_STR("dtype", g.dtype)),
                   RAD_NOWEIGHTS),
               { gate_up }, { a.x });
        op_q = 0;
        if (!op) return RAD_E_INVAL;
        if (bf16) return RAD_OK;
        if (a.q8_fed) {
            const char* qn = a.q8_rot ? "had_quant_act_i8g" : "quant_act_i8g";
            op_q = rw(b, RAD_OP(b, qn,
                         RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                    RAD_INT("group", a.cg()), RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                     { a.x }, { a.cq(), a.cs() });
        } else {
            op_q = decl_quant_act_ex(b, "quant_act_fp8", rows, n, a.cg(), g.dtype, a.ue8m0, a.x,
                                     a.q, a.s);
        }
        return op_q ? RAD_OK : RAD_E_INVAL;
    }
    if (ungated) {
        /* A clamp is the tanh-clamped form; `step` and `alpha` are SwiGLU's and mean nothing here. */
        if (!gate_up || (want_x && !a.x) || n <= 0 || step || alpha != 0.0 ||
            (!bf16 && (!a.cq() || !a.cs())) || (rot && a.q8_fed))
            return RAD_E_INVAL;
        const int64_t rows = max_rows > 0 ? max_rows : g.max_tok;
        if (clipped && !bf16 && !rot && !a.q8_fed && a.ue8m0 && a.cg() == 32 && (n & 31) == 0 &&
            rad_op_declared(b, "relu2_clamped_quant_fp8")) {
            op = RAD_OP(b, "relu2_clamped_quant_fp8",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                   RAD_F64("limit", limit), RAD_INT("round", relu2_round ? 1 : 0),
                                   RAD_INT("group", a.cg()), RAD_INT("ue8m0", 1),
                                   RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS);
            if (op) {
                const rad_buf rd[2] = { gate_up, active_rows_buf };
                const rad_buf wr[3] = { a.cq(), a.cs(), a.x };
                rad_op_reads(b, op, rd, active_rows_buf ? 2 : 1);
                rad_op_writes(b, op, wr, want_x ? 3 : 2);
                clamped_fused = true;
                clamped_fp8 = true;
                return RAD_OK;
            }
        }
        const bool g_ok = (a.cg() == 128 && (n & 127) == 0) ||
                          (a.cg() == 256 && (n & 255) == 0);
        if (clipped && !bf16 && !rot && a.q8_fed && a.q8_rot && g_ok &&
            rad_op_declared(b, "relu2_clamped_had_quant_i8g")) {
            op = RAD_OP_OPT(b, "relu2_clamped_had_quant_i8g",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                       RAD_F64("limit", limit), RAD_INT("round", relu2_round ? 1 : 0),
                                       RAD_INT("group", a.cg()), RAD_STR("dtype", g.dtype)),
                            RAD_NOWEIGHTS);
            if (op) {
                const rad_buf wr[3] = { a.cq(), a.cs(), a.x };
                rad_op_reads(b, op, &gate_up, 1);
                rad_op_writes(b, op, wr, want_x ? 3 : 2);
                clamped_fused = true;
                clamped_fp8 = false;
                return RAD_OK;
            }
        }
        if (!a.x) return RAD_E_INVAL;
        want_x = true;
        relu2_unary = clipped;
        const RadParam pc[5] = { RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                 RAD_F64("limit", limit), RAD_STR("dtype", g.dtype),
                                 RAD_INT("round", 1) };
        op = clipped
            ? rw(b, rad_decl_op(b, "relu2_clamped", pc, relu2_round ? 5 : 4, RAD_NOWEIGHTS),
                 { gate_up }, { a.x })
            : rw(b, RAD_OP(b, "act_mul",
                     RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_STR("act", "relu"),
                                RAD_STR("dtype", g.dtype)),
                     RAD_NOWEIGHTS),
                 { gate_up }, { a.x });
        if (!op) return RAD_E_INVAL;
        if (bf16) return RAD_OK;
        /* Fed rotated int8 (ActQ::q8_rot: a rotated down projection under an int8 routed
         * arm), had_quant_act_i8g at the pair's group. E4M3 under E8M0 scales (ActQ::ue8m0, an
         * MXFP4 expert's per-32 activation) takes quant_act_fp8's ue8m0 form. */
        const char* qn = rot ? "had_quant_act_fp8"
                       : a.q8_fed ? (a.q8_rot ? "had_quant_act_i8g" : "quant_act_i8g")
                                  : "quant_act_fp8";
        op_q = decl_quant_act_ex(b, qn, rows, n, a.cg(), g.dtype,
                                 a.ue8m0 && !rot && !a.q8_fed, a.x, a.cq(), a.cs());
        return op_q ? RAD_OK : RAD_E_INVAL;
    }
    if (clipped) {
        /* The clamp writes the bf16 plane and a quantiser reads it: E4M3, plain int8, or the
         * rotated int8 codes an i8a8h consumer reads (had_quant_act_i8g at that consumer's
         * group, the quantiser the rotated trunk's other inputs use). Against the unclamped
         * gated_had_quant_i8g that is one launch more, in the clamped layers only. No clamp
         * with `silu_only`, and none into a rotated E4M3 consumer (`rot`). */
        if (!gate_up || !a.x || n <= 0 || rot || silu_only || std::strcmp(act_name, "silu"))
            return RAD_E_INVAL;
        const bool hi8 = a.q8_fed && a.q8_rot;
        const int64_t rows = max_rows > 0 ? max_rows : g.max_tok;
        const bool oss = alpha > 0.0;
        if (fuse_clamped && !step && !oss && !bf16 && !a.q8_fed && a.cq() && a.cs() &&
            rad_op_declared(b, "swiglu_clamped_quant_fp8")) {
            op =
                RAD_OP(b, "swiglu_clamped_quant_fp8",
                       RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_F64("limit", limit),
                                  RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", g.dtype)),
                       RAD_NOWEIGHTS);
            if (op) {
                const rad_buf wr[3] = { a.cq(), a.cs(), a.x };
                rad_op_reads(b, op, &gate_up, 1);
                rad_op_writes(b, op, wr, want_x ? 3 : 2);
                clamped_fused = true;
                clamped_fp8 = false;
                return RAD_OK;
            }
        }
        /* Its rotated int8 twin, for an i8a8h consumer: declared only by the GLM kernel plugin
         * (plugin/glm), byte-identical to swiglu_clamped + had_quant_act_i8g at the consumer's
         * group. Without that plugin the pair below is issued as before. */
        if (fuse_clamped && !step && !oss && !bf16 && hi8 && a.cq() && a.cs() &&
            rad_op_declared(b, "swiglu_clamped_had_quant_i8g")) {
            op = RAD_OP(b, "swiglu_clamped_had_quant_i8g",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                   RAD_F64("limit", limit), RAD_INT("group", a.cg()),
                                   RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS);
            if (op) {
                const rad_buf wr[3] = { a.cq(), a.cs(), a.x };
                rad_op_reads(b, op, &gate_up, 1);
                rad_op_writes(b, op, wr, want_x ? 3 : 2);
                clamped_fused = true;
                clamped_fp8 = false;
                return RAD_OK;
            }
        }
        want_x = true;
        op = oss
            ? rw(b,
                 RAD_OP(b, "swiglu_oss",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                   RAD_F64("alpha", alpha), RAD_F64("limit", limit),
                                   RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                 { gate_up }, { a.x })
            : rw(b,
                 RAD_OP(b, step ? "swiglu_step" : "swiglu_clamped",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                   RAD_F64("limit", limit), RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                 { gate_up }, { a.x });
        if (!bf16) {
            if (!a.cq() || !a.cs()) return RAD_E_INVAL;
            const char* qn = hi8 ? "had_quant_act_i8g" : a.q8_fed ? "quant_act_i8g"
                                                                  : "quant_act_fp8";
            op_quant =
                rw(b,
                   RAD_OP(b, qn,
                          RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                     RAD_INT("group", a.cg()), RAD_STR("dtype", g.dtype)),
                          RAD_NOWEIGHTS),
                   { a.x }, { a.cq(), a.cs() });
            if (!op_quant) return RAD_E_INVAL;
        }
        return op?RAD_OK:RAD_E_INVAL;
    }
    if (bf16) {
        if (!gate_up || !a.x || n <= 0 || rot || std::strcmp(act_name, "silu") != 0) {
            fprintf(stderr, "radiance: a bf16 gate is silu over [gate|up] into a bf16 plane; "
                            "asked for '%s'%s\n", act_name, rot ? " rotated" : "");
            return RAD_E_INVAL;
        }
        want_x = true;
        op = rw(b, RAD_OP(b, "silu_mul",
                   RAD_PARAMS(RAD_RANGE("M", 1, max_rows > 0 ? max_rows : g.max_tok),
                              RAD_INT("n", n), RAD_STR("dtype", g.dtype)),
                   RAD_NOWEIGHTS),
               { gate_up }, { a.x });
        return op ? RAD_OK : RAD_E_INVAL;
    }
    if (a.ue8m0) {
        fprintf(stderr, "radiance: fused gated quantisers have no ue8m0 form\n");
        return RAD_E_UNSUPPORTED;
    }
    if (!gate_up || !a.x || !a.cq() || !a.cs() || n <= 0) return RAD_E_INVAL;
    /* Rotated codes feed a four-bit expert, which reads E4M3 only. */
    if (rot && a.q8_fed) return RAD_E_INVAL;
    /* Rotated int8 codes (ActQ::q8_rot) feed a down projection stored at i8a8h. */
    const bool hi8 = a.q8_fed && a.q8_rot;
    const int64_t rows = max_rows > 0 ? max_rows : g.max_tok;
    const char* gq = hi8 ? "gated_had_quant_i8g" : rot ? "gated_had_quant_fp8" : "gated_quant_fp8";
    if ((!rot && !hi8) || rad_op_declared(b, gq))
        op = RAD_OP(b, gq,
                    RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                               RAD_INT("group", a.cg()), RAD_STR("dtype", g.dtype),
                               RAD_STR("act", act_name)),
                    RAD_NOWEIGHTS);
    /* The rotated op's chain, which writes the bf16 plane whether or not a consumer asked. */
    if (!op && (rot || hi8) && std::strcmp(act_name, "silu") == 0) {
        want_x = true;
        op = rw(b, RAD_OP(b, "silu_mul",
                   RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_STR("dtype", g.dtype)),
                   RAD_NOWEIGHTS),
               { gate_up }, { a.x });
        op_q = rw(b, RAD_OP(b, hi8 ? "had_quant_act_i8g" : "had_quant_act_fp8",
                     RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                RAD_INT("group", a.cg()), RAD_STR("dtype", g.dtype)),
                     RAD_NOWEIGHTS),
                 { a.x }, { a.cq(), a.cs() });
        return op && op_q ? RAD_OK : RAD_E_INVAL;
    }
    if (!op) return RAD_E_INVAL;
    const rad_buf wr[3] = { a.cq(), a.cs(), a.x };
    rad_op_reads (b, op, &gate_up, 1);
    rad_op_writes(b, op, wr, want_x ? 3 : 2);
    return RAD_OK;
}

inline void GateQuant::step(RadCtx* c, rad_buf gate_up, int64_t T, int64_t r0,
                               int64_t rows) const {
    if (rows <= 0) rows = T - r0;
    if (ungated) {
        if (clamped_fused) {
            if (clamped_fp8) {
                RAD_ISSUE_N(c, op, rows, brow_slice(gate_up, r0, rows, n),
                            brow_slice(a.cq(), r0, rows, n),
                            brow_slice(a.cs(), r0, rows, n / a.cg()),
                            want_x ? brow_slice(a.x, r0, rows, n) : RAD_NONE,
                            active_rows_buf ? brow_slice(active_rows_buf, active_rows_off, 1, 1)
                                            : RAD_NONE);
            } else {
                RAD_ISSUE_N(c, op, rows, brow_slice(gate_up, r0, rows, n),
                            brow_slice(a.cq(), r0, rows, n),
                            brow_slice(a.cs(), r0, rows, n / a.cg()),
                            want_x ? brow_slice(a.x, r0, rows, n) : RAD_NONE);
            }
            return;
        }
        if (relu2_unary)
            RAD_ISSUE_N(c, op, rows, brow_slice(gate_up, r0, rows, n), brow_slice(a.x, r0, rows, n));
        else
            RAD_ISSUE_N(c, op, rows, brow_slice(gate_up, r0, rows, n),
                        brow_slice(gate_up, r0, rows, n), brow_slice(a.x, r0, rows, n));
        if (op_q)
            RAD_ISSUE_N(c, op_q, rows, brow_slice(a.x, r0, rows, n),
                        brow_slice(a.cq(), r0, rows, n),
                        brow_slice(a.cs(), r0, rows, n / a.cg()));
        return;
    }
    if (clamped_fused) {
        RAD_ISSUE_N(c, op, rows, brow_slice(gate_up, r0, rows, 2 * n),
                    brow_slice(a.cq(), r0, rows, n),
                    brow_slice(a.cs(), r0, rows, n / a.cg()),
                    want_x ? brow_slice(a.x, r0, rows, n) : RAD_NONE);
        return;
    }
    if (clipped) {
        RAD_ISSUE_N(c, op, rows, brow_slice(gate_up, r0, rows, 2 * n),
                    brow_slice(a.x, r0, rows, n));
        if (op_quant)
            RAD_ISSUE_N(c, op_quant, rows, brow_slice(a.x, r0, rows, n),
                        brow_slice(a.cq(), r0, rows, n),
                        brow_slice(a.cs(), r0, rows, n / a.cg()));
        return;
    }
    if (bf16 || op_q) {
        RAD_ISSUE_N(c, op, rows, brow_slice(gate_up, r0, rows, 2 * n), brow_slice(a.x, r0, rows, n));
        if (op_q)
            RAD_ISSUE_N(c, op_q, rows, brow_slice(a.x, r0, rows, n),
                        brow_slice(a.cq(), r0, rows, n),
                        brow_slice(a.cs(), r0, rows, n / a.cg()));
        return;
    }
    RAD_ISSUE_N(c, op, rows, brow_slice(gate_up, r0, rows, 2 * n),
                brow_slice(a.cq(), r0, rows, n),
                brow_slice(a.cs(), r0, rows, n / a.cg()),
                want_x ? brow_slice(a.x, r0, rows, n) : RAD_NONE);
}

/* A linear's stacked row parts (RadWeightDecl::row_parts) in weight rows (`w`) and in the rows of
 * its scale plane (`s`, `div` times fewer). */
struct RowParts {
    int64_t w[RAD_MAX_ROW_PARTS] = {0}, s[RAD_MAX_ROW_PARTS] = {0};
    int     n = 0;

    /* Refuses more than RAD_MAX_ROW_PARTS parts, or a part that is not whole `unit`-row tiles
     * (`tile` names them), since a row shard cuts the weight at part boundaries. */
    int set(std::initializer_list<int64_t> parts, int64_t unit, int64_t div, const char* base,
            const char* tile) {
        n = 0;
        for (int64_t p : parts) {
            if (n >= RAD_MAX_ROW_PARTS) return RAD_E_INVAL;
            if (p % unit) {
                fprintf(stderr, "radiance: '%s' stacks a %lld-row part, which is not a whole "
                                "number of %lld-row %s; it cannot be row-sharded\n",
                        base, (long long)p, (long long)unit, tile);
                return RAD_E_INVAL;
            }
            w[n] = p;
            s[n] = p / div;
            ++n;
        }
        return RAD_OK;
    }
};

/* ================================================================== one block-scaled linear */
struct LinearQ {
    rad_weight w = 0, ws = 0;
    rad_op     op = 0;
    int64_t    N = 0, K = 0;
    /* Weight rows per scale-plane row: RAD_SCALE_GROUP for block fp8, 1 otherwise. Row spans on
     * `ws` are converted with it (declare, span_parts). */
    int64_t    ws_row_div = 1;
    /* Plain bf16 weight read by `gemm_nt` over the bf16 activation (Geom::w_bf16): no scale plane,
     * no quantiser. */
    bool       bf16 = false;
    /* A GGUF weight in llama.cpp's blocks (rad_ggml.h), read by `gemm_nt_ggml` over the bf16
     * activation like `bf16`: the type's name, and the values one block covers along K. */
    const char* ggml = nullptr;
    int64_t    ggml_block = 0;
    /* Symmetric INT4/INT8 with F16 group scales, like the dense Gemma W4A8 grid.
     * Its WMMA activation order and one F32 scale per row differ from i8a8h. */
    bool       row_i8 = false;
    rad_buf    row_q = 0, row_scale = 0;
    /* Block-fp8 weight whose scale plane is f32 rather than bf16 (GLM's checkpoints), read by
     * `gemm_nt_q` at dtype fp8a8f32. Read from the weight's encoding. */
    bool       f32_scale = false;
    /* Int8 weight read by `gemm_nt_q` at dtype i8a8: i8 codes with a bf16 scale per row per 128 of
     * K (libquant `codes=i8 group=128 scale=bf16`), against an i8 activation with an f32 scale per
     * (row, 128). A quarter of E4M3's error at the same bytes, and iu8 WMMA runs at the fp8 rate.
     * `op_q` (quant_act_i8g) writes the activation codes from the bf16 plane when the producer
     * writes E4M3. Read from the weight's encoding. */
    bool       i8 = false;
    rad_op     op_q = 0;
    /* The input is rotated into the weight's Hadamard basis before op_q (ActQ::had). */
    rad_op     op_had = 0;
    /* An int8 weight stored rotated (i8a8h, or a rotated four- or five-bit one): its activation
     * codes are in the 128-wide Hadamard domain, whoever wrote them (had_quant_act_i8g or a
     * rotating producer). */
    bool       i8_rot = false;
    /* With i8_rot: an IQR weight (libr4d's r4d_iqr.h), whose codes decode where they are read: a
     * u6 code under a zero, a table, a grid or a trellis. Read from the weight's encoding. */
    bool       iqr = false;
    /* A 4-bit weight with a zero point and no rotation (linear_is_w4): the int4 W4A16 releases.
     * At or below `w4_split` rows the w4a16_asym GEMM `op` reads the input's bf16 plane and
     * narrows it on load; above it `op_q` quantises it to int8 with a scale per (row, 128)
     * (`a8q`, `a8s`) for the w4a8i8_asym GEMM `op2`. */
    bool       w4 = false;
    int64_t    w4_split = 0;
    rad_buf    a8q = 0, a8s = 0;
    rad_op     op2 = 0;
    /* probe() found an int8 weight; lets a model learn its trunk's format from one linear before
     * declaring activation buffers (ActQ::declare_qs's `i8`). */
    bool       probed_i8 = false;
    /* With probed_i8: the weight's scale group along K (linear_w8h_group), which the model's int8
     * activation pairs must share (ActQ::g8). */
    int64_t    probed_g8 = RAD_SCALE_GROUP;
    /* Whether this linear's block-fp8 GEMM takes the short-prompt split rule
     * (`gemm_nt_q_short`, narrow_ksplit's `short_unsplit`): at N <= 512, K <= 5120 and 41..64 rows
     * the split's per-slice floors dominate, so the row runs unsplit. Opt-in, so every other
     * caller keeps the split and its bits. Set before declare(). */
    bool       short_split = false;
    /* Whether this linear reads the input's bf16 plane, known from probe() before the producer is
     * declared. A producer writes the bf16 plane only when asked, so the block must ask for it when
     * this is set; otherwise the linear reads unwritten arena bytes. */
    bool       reads_x = false;
    bool       mapped  = false;   /* probe() made the name map; declare() does not make it again */
    /* The stored weight this linear's views take when it is not `<base>.weight`: a second linear
     * over one container entry, e.g. a whole projection beside its tensor-parallel slice. Set
     * before declare(); no name map is made, and only block fp8 is served this way. */
    const char* stored = nullptr;
    /* The weight's access class (rad_builder.h): read every pass by default; a linear run once a
     * request (an encoder's) says so, which lets placement keep it off the card. Set before
     * declare(). */
    int        access  = RAD_ACCESS_PER_TOKEN;
    /* Lower bound on M for the GEMM op; set before declare() when a smaller band is split out. */
    int64_t    min_rows = 1;
    /* When > K, the input activation's full row width and starting column for a RAD_SHARD_COL
     * GEMM reading an unsplit activation buffer (e.g. ErnieMoe fc2 over latent_norm). */
    int64_t    a_full_k = 0, a_col_off = 0;
    /* Metadata saved by declare() so declare_alias() can mirror the base weight's types and op. */
    uint32_t   w_dtype = 0, ws_dtype = 0;
    int64_t    ws_cols = 0, w_group = RAD_SCALE_GROUP, w_rb_val = 0;
    char       qdt_name[32]{};

    /* Declares the name map and reads the weight's format (reads_x, probed_i8). `base` and `src`
     * are the same as for declare(). */
    int  probe(RadBuilder* b, Names& nm, const Geom& g, const char* base,
               std::initializer_list<const char*> src);

    /* Zero-copy row-sharded alias over a whole weight declared by `whole`, issuing over `[min_r,
     * max_r]` rows of `y`. Only bf16, i8a8/i8a8h, and block-fp8 single-part weights are supported. */
    int  declare_alias(RadBuilder* b, Names& nm, const Geom& g, const char* base,
                       const LinearQ& whole, int64_t n_out, int64_t row_off, int shard,
                       RadWeightGroup grp, const ActQ& a, rad_buf y,
                       int64_t min_r = 1, int64_t max_r = 1,
                       int64_t span_lo = 0, int64_t span_hi = 0);

    /* `base` is the declared name without suffix ("blk.7.ffn_gate_up"); the logical weight is
     * `<base>.weight` with views `.weight` (codes) and `.scale`. `src` is one checkpoint name, or
     * several concatenated along dim 0; block-fp8 scale planes concatenate with them, so each part
     * must be a whole number of 128-row blocks ([17408,5120] x 2 -> [34816,5120] with scales
     * [136,40] x 2 -> [272,40]).
     *
     * `span_lo`/`span_hi` (when hi is set): this rank's uneven slice of the split dimension in
     * model units (rows of each row part for RAD_SHARD_ROW, columns for RAD_SHARD_COL), whole scale
     * blocks; n_out / n_in is already its width (rad_weight_shard_span). */
    int  declare(RadBuilder* b, Names& nm, const Geom& g, const char* base,
                 int64_t n_out, int64_t n_in, int shard, RadWeightGroup grp,
                 std::initializer_list<const char*> src,
                 const ActQ& a, rad_buf y, int64_t max_rows = 0,
                 std::initializer_list<int64_t> row_parts = {},
                 int64_t span_lo = 0, int64_t span_hi = 0);
    /* gemm_nt_q over this weight, M in [lo, hi]. */
    rad_op decl_gemm_q(RadBuilder* b, int64_t lo, int64_t hi, int64_t group, const char* dtype,
                       std::initializer_list<rad_weight> wts, std::initializer_list<rad_buf> reads,
                       rad_buf y) const;
    /* Rows [r0, r0 + rows) of the input into the same rows of `y`, or from row `y0` of `y` when
     * that is set: a rank's run of a step's rows written to a buffer sized for the run. */
    void step(RadCtx* c, const ActQ& a, rad_buf y, int64_t T, int64_t r0 = 0,
              int64_t rows = 0, int64_t y0 = -1, bool codes_ready = false) const;
    /* A span per stacked row part (rad_weight_shard_span_parts), in weight rows; the scale plane
     * gets the same spans in its rows. Call after declare(). With a 1/128 plane every span and
     * total must be whole scale blocks. */
    int  span_parts(RadBuilder* b, const int64_t* lo, const int64_t* hi, const int64_t* total,
                    int n) const {
        RAD_ARCH_TRY(rad_weight_shard_span_parts(b, w, lo, hi, total, n));
        if (!ws) return RAD_OK;
        if (ws_row_div == 1) return rad_weight_shard_span_parts(b, ws, lo, hi, total, n);
        int64_t slo[RAD_MAX_ROW_PARTS], shi[RAD_MAX_ROW_PARTS], stot[RAD_MAX_ROW_PARTS];
        for (int g = 0; g < n && g < RAD_MAX_ROW_PARTS; ++g) {
            if (lo[g] % ws_row_div || hi[g] % ws_row_div || total[g] % ws_row_div) {
                fprintf(stderr, "radiance: a part span [%lld, %lld) of %lld rows is not whole "
                                "%lld-row scale blocks\n", (long long)lo[g], (long long)hi[g],
                        (long long)total[g], (long long)ws_row_div);
                return RAD_E_INVAL;
            }
            slo[g] = lo[g] / ws_row_div;
            shi[g] = hi[g] / ws_row_div;
            stot[g] = total[g] / ws_row_div;
        }
        return rad_weight_shard_span_parts(b, ws, slo, shi, stot, n);
    }
};

/* A linear's name map, declared before its weight because the weight's encoding is looked up
 * through it (rad_weight_encoding). One source is copied; several are concatenated along dim 0
 * (with block-fp8 scale planes, so each part must be whole 128-row blocks). */
inline int map_linear(RadBuilder* b, const char* wn, std::initializer_list<const char*> src) {
    if (src.size() == 1) return map_copy(b, wn, *src.begin());
    RadNameMap mw = map_base(wn, RAD_MAP_CONCAT);
    int i = 0;
    for (const char* q : src) {
        if (i >= 8) return RAD_E_INVAL;
        mw.src[i++] = q;
    }
    mw.n_src = i;
    mw.concat_dim = 0;
    return rad_decl_name_map(b, &mw);
}

inline bool enc_affine_scale(const RadEncoding& e, int n_planes, const char* xform,
                             uint32_t sc_dt, int64_t b0, int64_t b1,
                             const RadEncPlane** sc_out = nullptr) {
    if (!rad_enc_is(&e, "affine") || e.n_planes != n_planes || e.plane[0].block[1] != 1)
        return false;
    if (xform ? std::strncmp(e.transform, xform, RAD_ENC_STR) != 0 : e.transform[0] != 0)
        return false;
    const RadEncPlane* sc = rad_enc_plane(&e, "scale");
    if (!sc || sc->dtype != sc_dt || sc->block[0] != b0 || sc->block[1] != b1) return false;
    if (sc_out) *sc_out = sc;
    return true;
}

inline bool linear_is_row_i8(const RadEncoding& e) {
    return (e.plane[0].dtype == RAD_I4 || e.plane[0].dtype == RAD_I8) &&
           enc_affine_scale(e, 2, nullptr, RAD_F16, 1, RAD_SCALE_GROUP);
}

inline bool linear_is_w8(const RadEncoding& e) {
    return e.plane[0].dtype == RAD_I8 &&
           enc_affine_scale(e, 2, nullptr, RAD_BF16, 1, RAD_SCALE_GROUP);
}

inline bool linear_is_grid_w4(const RadEncoding& e) { return linear_is_row_i8(e); }

inline bool linear_is_asym(const RadEncoding& e, uint32_t code_dtype) {
    if (e.plane[0].dtype != code_dtype ||
        !enc_affine_scale(e, 3, nullptr, RAD_F16, 1, RAD_SCALE_GROUP))
        return false;
    const RadEncPlane* zp = rad_enc_plane(&e, "zero");
    return zp && zp->dtype == RAD_U8 && zp->block[0] == 1 && zp->block[1] == RAD_SCALE_GROUP;
}

/* The same planes rotated by the unnormalised 128-wide Hadamard along K, the 1/128 in the scale
 * (libquant's `transform=fwht128`), served at i8a8h behind had_quant_act_i8g. */
/* How a weight served at i8a8h stores its codes on the same grid (a bf16 scale per [1 x 128],
 * /fwht128): int8, or a narrower form kept at its codes' width in VRAM and decoded by the GEMM that
 * reads it (libr4d's gemm_iqr rows) -- signed 2..7-bit codes; unsigned codes less a zero point per
 * [1 x 128]; unsigned codes indexing an int8 codebook; the codes a bitshift trellis shifts in down
 * each column ("trellis", whose scale may also be an E4M3 one per [1 x 128] under an f32 or bf16
 * second level, the bf16 of their product). Each decodes to the int8 grid's values exactly. */
enum class W8hForm { None, I8, Signed, Zero, Table, Grid, Trellis };
/* A computed trellis (libquant's tcq_code=mad) carries its code's constants as one more plane,
 * "trellis.mad", which the GEMM reads instead of the table. */
inline int linear_w8h_mad(const RadEncoding& e) { return rad_enc_plane(&e, "trellis.mad") ? 1 : 0; }
/* A trellis under one f32 scale a row times one f32 a 128-K block for all rows (libquant's
 * tcq_colf): "scale" [1 x whole] and "scale.col" [whole x 128], one view. */
inline bool linear_w8h_rowf(const RadEncoding& e) {
    const RadEncPlane* sc = rad_enc_plane(&e, "scale");
    const RadEncPlane* cf = rad_enc_plane(&e, "scale.col");
    return rad_enc_is(&e, "trellis") && sc && cf && sc->kind == RAD_PLANE_TILED &&
           sc->dtype == RAD_F32 && sc->block[0] == 1 && sc->block[1] == 0 &&
           cf->kind == RAD_PLANE_TILED && cf->dtype == RAD_F32 && cf->block[0] == 0 &&
           cf->block[1] == RAD_SCALE_GROUP && !rad_enc_plane(&e, "scale.1");
}
/* A trellis weight's scale in two levels: E4M3 per [1 x 128] under "scale.1" for the tensor or
 * the row. */
inline bool linear_w8h_scale2(const RadEncoding& e) {
    const RadEncPlane* sc = rad_enc_plane(&e, "scale");
    const RadEncPlane* s2 = rad_enc_plane(&e, "scale.1");
    return rad_enc_is(&e, "trellis") && e.n_planes - linear_w8h_mad(e) == 4 && sc && s2 &&
           sc->dtype == RAD_F8E4M3 &&
           s2->kind == RAD_PLANE_TILED && (s2->dtype == RAD_F32 || s2->dtype == RAD_BF16) &&
           (s2->block[0] == 0 || s2->block[0] == 1) && s2->block[1] == 0;
}
/* IQ8R: int8 codes rotated 128 wide with a u8 scale per [1 x 256] under one bf16 scale a row
 * (libquant `codes=i8 group=256 scale=u8 scale2=bf16 block2=1x* transform=fwht128`), served as the
 * I8 form at twice the scale group. */
inline bool linear_is_iq8r(const RadEncoding& e) {
    if (!rad_enc_is(&e, "affine") || e.n_planes != 3 ||
        std::strncmp(e.transform, "fwht128", RAD_ENC_STR) != 0)
        return false;
    const RadEncPlane* sc = rad_enc_plane(&e, "scale");
    const RadEncPlane* s2 = rad_enc_plane(&e, "scale.1");
    return e.plane[0].dtype == RAD_I8 && e.plane[0].block[1] == 1 && sc && sc->dtype == RAD_U8 &&
           sc->kind == RAD_PLANE_TILED && sc->block[0] == 1 && sc->block[1] == RAD_I8_GROUP_WIDE &&
           s2 && s2->dtype == RAD_BF16 && s2->kind == RAD_PLANE_TILED && s2->block[0] == 1 &&
           s2->block[1] == 0;
}
/* The scale group along K of a weight served at i8a8 / i8a8h. */
inline int64_t linear_w8h_group(const RadEncoding& e) {
    return linear_is_iq8r(e) ? (int64_t)RAD_I8_GROUP_WIDE : (int64_t)RAD_SCALE_GROUP;
}
inline W8hForm linear_w8h_form(const RadEncoding& e, const char* xform = "fwht128") {
    if (linear_is_iq8r(e)) return xform[0] ? W8hForm::I8 : W8hForm::None;
    const bool trellis = rad_enc_is(&e, "trellis");
    if ((!rad_enc_is(&e, "affine") && !trellis) ||
        std::strncmp(e.transform, xform, RAD_ENC_STR) != 0)
        return W8hForm::None;
    const RadEncPlane* sc = rad_enc_plane(&e, "scale");
    const bool two = linear_w8h_scale2(e), rowf = linear_w8h_rowf(e);
    if (!sc || (sc->dtype != RAD_BF16 && !two && !rowf) || sc->block[0] != 1 ||
        sc->block[1] != (rowf ? 0 : RAD_SCALE_GROUP))
        return W8hForm::None;
    const uint32_t cd = e.plane[0].dtype;
    /* A vector grid: one code a [1 x V] run of columns, an i8 grid {E x V}. */
    if (e.n_planes == 3 && e.plane[0].block[1] > 1) {
        const RadEncPlane* gr = rad_enc_plane(&e, "grid");
        return gr && gr->kind == RAD_PLANE_TABLE && gr->dtype == RAD_I8 &&
                       gr->extent[1] == e.plane[0].block[1] && RAD_SCALE_GROUP % gr->extent[1] == 0
                   ? W8hForm::Grid : W8hForm::None;
    }
    const bool sgn = cd == RAD_I2 || cd == RAD_I3 || cd == RAD_I4 || cd == RAD_I5 || cd == RAD_I6 ||
                     cd == RAD_I7;
    const bool uns = cd == RAD_U1 || cd == RAD_U2 || cd == RAD_U3 || cd == RAD_U4 || cd == RAD_U5 ||
                     cd == RAD_U6 || cd == RAD_U7 || cd == RAD_U8;
    if (e.plane[0].block[1] != 1) return W8hForm::None;
    if (e.n_planes == 2) return cd == RAD_I8 ? W8hForm::I8 : sgn ? W8hForm::Signed : W8hForm::None;
    if (e.n_planes - (trellis ? linear_w8h_mad(e) + (rowf ? 1 : 0) : 0) != (two ? 4 : 3) || !uns)
        return W8hForm::None;
    /* A trellis: the codes a bitshift trellis shifts in down each column, an i8 value a state. */
    if (trellis) {
        const RadEncPlane* tp = rad_enc_plane(&e, "trellis");
        if (!tp) return W8hForm::None;
        const int64_t S = tp->extent[0];
        return tp->kind == RAD_PLANE_TABLE && tp->dtype == RAD_I8 && tp->extent[1] == 1 &&
                       tp->block[0] > 0 && S > ((int64_t)1 << rad_dtype_bits(cd)) && S <= 65536 &&
                       (S & (S - 1)) == 0
                   ? W8hForm::Trellis : W8hForm::None;
    }
    const RadEncPlane* zp = rad_enc_plane(&e, "zero");
    if (zp && cd != RAD_U1 && cd != RAD_U8 && (zp->dtype == cd || zp->dtype == RAD_U8) &&
        zp->block[0] == 1 && zp->block[1] == RAD_SCALE_GROUP)
        return W8hForm::Zero;
    const RadEncPlane* tb = rad_enc_plane(&e, "table");
    if (tb && tb->kind == RAD_PLANE_TABLE && tb->dtype == RAD_I8 && tb->extent[0] == 1 &&
        tb->extent[1] >= 2 && tb->extent[1] <= ((int64_t)1 << rad_dtype_bits(cd)))
        return W8hForm::Table;
    return W8hForm::None;
}
inline bool linear_is_w8h(const RadEncoding& e) { return linear_w8h_form(e) != W8hForm::None; }
/* The same table form with no transform, read at i8a8 against plain int8 codes: unsigned codes of
 * one to eight bits indexing an i8 table, a bf16 scale per [1 x 128] (a ternary weight's u2 codes
 * over {-1, 0, 1, 2}). */
inline bool linear_is_w8t(const RadEncoding& e) { return linear_w8h_form(e, "") == W8hForm::Table; }

/* A rotated plain-int8 weight: affine, fwht128, i8 codes [x 1] with a bf16 scale per [1 x 128],
 * two planes and nothing else (not IQ8R's u8 per 256 under a bf16 second level, nor narrower IQR
 * codes, asymmetric or ParoQuant weights). What gemm_nt_q_multi fuses three of (the gated
 * attention's q|k|v, DFlash2's k|v). */
inline bool rotated_plain_i8_enc(const RadEncoding& e) {
    if (!rad_enc_is(&e, "affine") || e.n_planes != 2) return false;
    if (std::strncmp(e.transform, "fwht128", RAD_ENC_STR) != 0) return false;
    const RadEncPlane* c = rad_enc_plane(&e, "codes");
    const RadEncPlane* s = rad_enc_plane(&e, "scale");
    return c && s && c->dtype == RAD_I8 && c->block[1] == 1 &&
           s->dtype == RAD_BF16 && s->block[0] == 1 && s->block[1] == RAD_SCALE_GROUP;
}

/* A rotated asymmetric weight at four or five bits: u4 or u5 codes, an f16 scale and a u8 (or
 * code-width) zero point per 128 of K under the 128-wide Hadamard (libquant `codes=u5 zero=u8
 * group=128 scale=f16 transform=fwht128`). Read by gemm_nt_q at w4a8i8_asym / w5a8i8 over the
 * rotated int8 codes an i8a8h trunk's producers write, so it mixes with i8a8h linears in one trunk.
 * The scale carries the transform's 1/128, as an i8a8h weight's does. */
inline bool linear_is_wnh(const RadEncoding& e) {
    const uint32_t cd = e.plane[0].dtype;
    if ((cd != RAD_U4 && cd != RAD_U5) ||
        !enc_affine_scale(e, 3, "fwht128", RAD_F16, 1, RAD_SCALE_GROUP))
        return false;
    const RadEncPlane* zp = rad_enc_plane(&e, "zero");
    return zp && (zp->dtype == RAD_U8 || zp->dtype == cd) && zp->block[0] == 1 &&
           zp->block[1] == RAD_SCALE_GROUP;
}

/* Whether a trunk whose first linear probed as `e` is rotated int8 -- w8h or wnh -- and if so
 * how wide its activation codes' scale group is: 256 for IQ8R, 128 for the other rotated forms
 * (linear_w8h_group spells the rule). An arch learns this by probing layer 0's q projection
 * before declaring activations; the probe and the fields are the arch's, the question belongs
 * beside the predicates it is made of. */
inline bool trunk_rotation(const RadEncoding& e, int64_t* g8) {
    if (!linear_is_w8h(e) && !linear_is_wnh(e)) return false;
    *g8 = linear_w8h_group(e);
    return true;
}

/* The OCP-MXFP4 weight LinearQ serves at mxfp4a8: e2m1 codes and an E8M0 exponent per [1 x 32],
 * no transform (libr4d's MXFP4 layout hook). */
enum { RAD_MX_GROUP = 32 };
inline bool linear_is_mxfp4(const RadEncoding& e) {
    return e.plane[0].dtype == RAD_FP4E2M1 &&
           enc_affine_scale(e, 2, nullptr, RAD_E8M0, 1, RAD_MX_GROUP);
}

/* M2XFP4 (arXiv 2601.19213, weight-side Sg-EM): the MXFP4 weight plus one metadata byte per group
 * of 32, four 2-bit subgroup extra mantissas that refine the scale to (1 + k/4) . 2^E. The
 * exponent byte carries the adaptive bias; the GEMM applies nothing beyond the planes. */
inline bool linear_is_m2xfp4(const RadEncoding& e) {
    if (!rad_enc_is(&e, "m2xfp4") || e.n_planes != 3 || e.transform[0]) return false;
    const RadEncPlane *sc = rad_enc_plane(&e, "scale"), *mt = rad_enc_plane(&e, "meta");
    return e.plane[0].dtype == RAD_FP4E2M1 && e.plane[0].block[0] == 1 &&
           e.plane[0].block[1] == 1 && sc && sc->dtype == RAD_E8M0 && sc->block[0] == 1 &&
           sc->block[1] == RAD_MX_GROUP && mt && mt->dtype == RAD_U8 && mt->block[0] == 1 &&
           mt->block[1] == RAD_MX_GROUP;
}

/* A rotated weight (ParoQuant): an affine encoding in the basis of a "givens" transform, with the
 * rotation tables as planes (int32 column pairs, f32 angles, f32 channel scales; one set per part
 * of a fused projection). The GEMM reads the codes as stored; the activation is rotated first. */
inline bool linear_is_givens(const RadEncoding& e) {
    if (!rad_enc_is(&e, "affine") || std::strncmp(e.transform, "givens", RAD_ENC_STR) != 0) return false;
    if (!rad_enc_valid(&e)) return false;
    const RadEncPlane *pr = rad_enc_plane(&e, "t.pairs"), *an = rad_enc_plane(&e, "t.angle"),
                      *rs = rad_enc_plane(&e, "t.scale");
    return pr && an && rs && pr->dtype == RAD_I32 && an->dtype == RAD_F32 && rs->dtype == RAD_F32;
}

/* A rotated weight with OCP-MXFP4 codes and exponents, read like the plain MXFP4 weight. */
inline bool linear_is_paro_mxfp4(const RadEncoding& e) {
    const RadEncPlane* sc = rad_enc_plane(&e, "scale");
    return linear_is_givens(e) && e.plane[0].dtype == RAD_FP4E2M1 && e.plane[0].block[1] == 1 && sc &&
           sc->dtype == RAD_E8M0 && sc->block[0] == 1 && sc->block[1] == RAD_MX_GROUP;
}

/* A rotated weight with M2XFP4 planes (ParoQuant's `m2xfp4` grid): the scheme's three planes in
 * the basis of a "givens" transform, whose tables are views of the weight's planes. Read like the
 * plain M2XFP4 weight -- the meta plane rides the weight operand's stored blob -- over an
 * activation the rotation makes, as linear_is_paro_mxfp4's is. */
inline bool linear_is_paro_m2xfp4(const RadEncoding& e) {
    if (!rad_enc_is(&e, "m2xfp4") || std::strncmp(e.transform, "givens", RAD_ENC_STR) != 0 ||
        !rad_enc_valid(&e) || e.n_planes < 6)
        return false;
    const RadEncPlane *sc = rad_enc_plane(&e, "scale"), *mt = rad_enc_plane(&e, "meta"),
                      *pr = rad_enc_plane(&e, "t.pairs"), *an = rad_enc_plane(&e, "t.angle"),
                      *rs = rad_enc_plane(&e, "t.scale");
    return pr && an && rs && pr->dtype == RAD_I32 && an->dtype == RAD_F32 && rs->dtype == RAD_F32 &&
           e.plane[0].dtype == RAD_FP4E2M1 && e.plane[0].block[0] == 1 &&
           e.plane[0].block[1] == 1 && sc && sc->dtype == RAD_E8M0 && sc->block[0] == 1 &&
           sc->block[1] == RAD_MX_GROUP && mt && mt->dtype == RAD_U8 && mt->block[0] == 1 &&
           mt->block[1] == RAD_MX_GROUP;
}

/* The weight formats rad-convert reads and the engine does not serve: block fp8 (E4M3
 * codes under a scale per 128 x 128), OCP MXFP4, M2XFP4 and the ParoQuant-rotated forms of the
 * last two. The format's name, or nullptr for one that is served. */
inline const char* linear_retired(const RadEncoding& e) {
    if (linear_is_paro_m2xfp4(e)) return "ParoQuant M2XFP4";
    if (linear_is_paro_mxfp4(e))  return "ParoQuant MXFP4";
    if (linear_is_givens(e))      return "ParoQuant";
    if (linear_is_m2xfp4(e))      return "M2XFP4";
    if (linear_is_mxfp4(e))       return "MXFP4";
    const RadEncPlane* sc = rad_enc_plane(&e, "scale");
    if (rad_enc_is(&e, "affine") && e.n_planes == 2 && !e.transform[0] &&
        e.plane[0].dtype == RAD_F8E4M3 && sc && (sc->dtype == RAD_BF16 || sc->dtype == RAD_F32) &&
        sc->block[0] == RAD_SCALE_GROUP && sc->block[1] == RAD_SCALE_GROUP)
        return "block fp8";
    return nullptr;
}

/* The refusal of a weight stored in one of them, by name, with what serves the model instead. */
inline int linear_refuse_retired(const char* weight, const char* format) {
    fprintf(stderr, "radiance: '%s' is stored as %s, which this build does not serve. Convert "
                    "the checkpoint again with an int8 recipe (the IQ8R ones in data/recipes); if "
                    "the weight belongs to the container's drafter, `num-speculative-tokens: 0` "
                    "serves the model without it\n", weight, format);
    return RAD_E_UNSUPPORTED;
}

/* A 4-bit weight with a zero point and no transform: u4 codes, an f16 scale and a u4 or u8 zero
 * point per 128 of K (libquant `codes=u4 zero=u4 group=128 scale=f16`, or rad-convert's import rule
 * over an int4 release). At decode w4a16_asym narrows the BF16 input to F16 on load; larger
 * batches use w4a8i8_asym over an int8 activation, the rotated int4's GEMMs with no rotation. */
inline bool linear_is_w4(const RadEncoding& e) {
    if (!rad_enc_is(&e, "affine") || e.n_planes != 3 || e.transform[0]) return false;
    const RadEncPlane *sc = rad_enc_plane(&e, "scale"), *zp = rad_enc_plane(&e, "zero");
    return e.plane[0].dtype == RAD_U4 && e.plane[0].block[1] == 1 && sc && zp &&
           sc->dtype == RAD_F16 && sc->block[0] == 1 && sc->block[1] == RAD_SCALE_GROUP &&
           (zp->dtype == RAD_U4 || zp->dtype == RAD_U8) && zp->block[0] == 1 &&
           zp->block[1] == RAD_SCALE_GROUP;
}

inline int LinearQ::probe(RadBuilder* b, Names& nm, const Geom& g, const char* base,
                            std::initializer_list<const char*> src) {
    if (src.size() == 0) return RAD_E_INVAL;
    const char* wn = nm.f("%s.weight", base);
    RAD_ARCH_TRY(map_linear(b, wn, src));
    mapped = true;
    RadEncoding enc{};
    const bool known = weight_enc(b, wn, &enc);
    const bool plain = known && rad_enc_is(&enc, "plain") && enc.n_planes == 1 &&
                       enc.plane[0].dtype == RAD_BF16;
    probed_i8 = known && (linear_is_w8(enc) || linear_is_w8t(enc) || linear_is_w8h(enc) ||
                          linear_is_wnh(enc));
    probed_g8 = known ? linear_w8h_group(enc) : (int64_t)RAD_SCALE_GROUP;
    /* llama.cpp's blocks are read against the bf16 plane, as a bf16 weight is. */
    const bool blocks = known && ggml_type_of(enc);
    reads_x = g.w_bf16 || plain || probed_i8 || blocks ||
              (known && (linear_is_w4(enc) || linear_is_row_i8(enc)));
    return RAD_OK;
}

inline rad_op LinearQ::decl_gemm_q(RadBuilder* b, int64_t lo, int64_t hi, int64_t group,
                                   const char* dtype, std::initializer_list<rad_weight> wts,
                                   std::initializer_list<rad_buf> reads, rad_buf y) const {
    const RadParam ps[] = { RAD_RANGE("M", lo, hi), RAD_INT("N", N), RAD_INT("K", K),
                            RAD_INT("group", group), RAD_STR("dtype", dtype) };
    return rw(b, rad_decl_op(b, "gemm_nt_q", ps, (int)(sizeof ps / sizeof ps[0]), wts.begin(),
                             (int)wts.size()),
              reads, { y });
}

/* Shared quantised-weight view builders for LinearQ::declare and DenseQ::declare. */
inline int decl_w8h_views(RadBuilder* b, const char* wn, const char* sn, const RadEncoding& enc,
                          int64_t N, int64_t K, int64_t wg, bool asym, int access, int shard,
                          RadWeightGroup grp, const RowParts& rp, rad_weight* w_out,
                          rad_weight* ws_out, bool* two_out = nullptr, int64_t* w_rb_out = nullptr) {
    const W8hForm form = linear_is_w8t(enc) ? W8hForm::Table : linear_w8h_form(enc);
    const RadEncPlane* tpl = rad_enc_plane(&enc, "trellis");
    if (w_rb_out) *w_rb_out = (form == W8hForm::Trellis && tpl && tpl->block[1] > 1) ? tpl->block[1] : 0;
    const char* cv = form == W8hForm::Zero    ? "codes,zero"
                   : form == W8hForm::Table   ? "codes,table"
                   : form == W8hForm::Grid    ? "codes,grid"
                   : form == W8hForm::Trellis ? (linear_w8h_mad(enc) ? "codes,trellis,trellis.mad"
                                                                     : "codes,trellis")
                                              : "codes";
    const bool iq8r = linear_is_iq8r(enc);
    const bool two  = linear_w8h_scale2(enc) || linear_w8h_rowf(enc) || iq8r;
    if (two_out) *two_out = two;
    *w_out = decl_view(b, wn, nullptr, cv, enc.plane[0].dtype, { N, K }, access, shard, grp,
                       rp.w, rp.n);
    *ws_out = asym ? decl_view(b, sn, wn, "scale,zero", RAD_F16, { N, K }, access, shard, grp,
                               rp.w, rp.n)
            : linear_w8h_rowf(enc)
                ? decl_view(b, sn, wn, "scale,scale.col", RAD_F32, { N, K }, access, shard, grp,
                            rp.w, rp.n)
            : two
                ? decl_view(b, sn, wn, "scale,scale.1", iq8r ? RAD_U8 : RAD_F8E4M3, { N, K },
                            access, shard, grp, rp.w, rp.n)
                : decl_view(b, sn, wn, "scale", RAD_BF16, { N, K / wg }, access, shard, grp,
                            rp.w, rp.n);
    return *w_out && *ws_out ? RAD_OK : RAD_E_INVAL;
}

inline int decl_block_fp8_views(RadBuilder* b, const char* base, const char* wn, const char* sn,
                                const char* stored, const char* sw, uint32_t scale_dt, int64_t N,
                                int64_t K, int access, int shard, RadWeightGroup grp,
                                std::initializer_list<int64_t> row_parts, rad_weight* w_out,
                                rad_weight* ws_out) {
    if (N % RAD_SCALE_GROUP || K % RAD_SCALE_GROUP) {
        fprintf(stderr, "radiance: '%s' is %lldx%lld per rank, which is not a whole number of "
                        "%dx%d scale blocks. A block-scaled fp8 weight cannot be split inside a "
                        "block; use a bf16 linear here or a world_size that divides cleanly\n",
                base, (long long)N, (long long)K, RAD_SCALE_GROUP, RAD_SCALE_GROUP);
        return RAD_E_INVAL;
    }
    RowParts rp;
    RAD_ARCH_TRY(rp.set(row_parts, RAD_SCALE_GROUP, RAD_SCALE_GROUP, base, "scale blocks"));
    *w_out  = decl_view(b, wn, stored, "codes", RAD_F8E4M3, { N, K }, access, shard, grp,
                        rp.w, rp.n);
    *ws_out = decl_view(b, sn, sw, "scale", scale_dt, { scale_groups(N), scale_groups(K) },
                        access, shard, grp, rp.s, rp.n);
    return *w_out && *ws_out ? RAD_OK : RAD_E_INVAL;
}

inline int LinearQ::declare(RadBuilder* b, Names& nm, const Geom& g, const char* base,
                              int64_t n_out, int64_t n_in, int shard, RadWeightGroup grp,
                              std::initializer_list<const char*> src,
                              const ActQ& a, rad_buf y, int64_t max_rows,
                              std::initializer_list<int64_t> row_parts,
                              int64_t span_lo, int64_t span_hi) {
    N = n_out;
    K = n_in;
    if (N <= 0 || K <= 0 || src.size() == 0) return RAD_E_INVAL;
    if (a_full_k > 0 && (a_full_k < K + a_col_off || a_col_off < 0)) return RAD_E_INVAL;
    const int64_t lo = min_rows > 1 ? min_rows : 1;

    /* Name map first: the weight's encoding, looked up through it, picks the branch below. */
    const char* wn = nm.f("%s.weight", base);
    if (!mapped && !stored) RAD_ARCH_TRY(map_linear(b, wn, src));
    const char* sw = stored ? stored : wn;
    RadEncoding enc{};
    const bool known = weight_enc(b, sw, &enc);
    const bool plain = known && rad_enc_is(&enc, "plain") && enc.n_planes == 1 &&
                       enc.plane[0].dtype == RAD_BF16;
    /* A quantised linear inside a model that also holds bf16 linears (DeepSeek's mixed trunk)
     * takes its own form; only an unquantised weight is read at bf16. */
    const bool quant = known && (linear_is_w8(enc) || linear_is_w8t(enc) || linear_is_w8h(enc) ||
                                 linear_is_wnh(enc));

    /* An input in the weight's own Hadamard basis (ActQ::had) reaches it as plain int8 codes of
     * the rotated row, so the weight is one of the unrotated int8 forms; any other would read the
     * unrotated row and answer with fluent noise. An adapter's delta would meet the rotated row. */
    if (a.had) {
        if (!known || !(linear_is_w8(enc) || linear_is_w8t(enc)) || stored || a_full_k > K ||
            (shard == RAD_SHARD_COL && g.world > 1)) {
            char en[256] = "of no known encoding";
            if (known) rad_enc_format(&enc, en, sizeof en);
            fprintf(stderr, "radiance: '%s' is %s, and a linear in this model's %lld-wide Hadamard "
                            "basis reads a whole row at int8 codes: i8*bf16[1x128], or u<n> codes "
                            "over an i8 table with a bf16[1x128] scale, neither rotated again\n",
                    wn, en, (long long)a.had);
            return RAD_E_DTYPE;
        }
        for (const char* s : src)
            if (s && rad_lora_source_targeted(b, s)) {
                fprintf(stderr, "radiance: a runtime LoRA adapter targets '%s', which is stored in "
                                "a %lld-wide Hadamard basis its delta is not in\n", s,
                        (long long)a.had);
                return RAD_E_UNSUPPORTED;
            }
    }

    /* ---- A GGUF weight, imported as its type's planes: `gemm_nt_ggml` over `a.x`, the planes
     * relayouted into llama.cpp's native blocks at load (docs/OPS.md). Ahead of the bf16 branch,
     * since a bf16 model (g.w_bf16) imported from a GGUF ships its linears this way. A block's
     * values run along K, so row parts and row slices apply as for bf16; a column slice (and this
     * rank's K) must be whole blocks. */
    ggml = known ? ggml_type_of(enc, &ggml_block) : nullptr;
    if (ggml) {
        if (stored) {
            fprintf(stderr, "radiance: '%s' views '%s', which only a block-fp8 linear may\n", wn,
                    stored);
            return RAD_E_INVAL;
        }
        if (!a.x) {
            fprintf(stderr, "radiance: '%s' is llama.cpp's %s blocks and its input has no bf16 "
                            "plane in this model\n", wn, ggml);
            return RAD_E_DTYPE;
        }
        const bool col = shard == RAD_SHARD_COL && span_hi > 0;
        if (K % ggml_block || (col && (span_lo % ggml_block || span_hi % ggml_block))) {
            fprintf(stderr, "radiance: '%s' is %s, whose blocks cover %lld of K, and this rank "
                            "reads %lld columns%s\n", wn, ggml, (long long)ggml_block,
                    (long long)K, col ? " from a slice that cuts a block" : "");
            return RAD_E_INVAL;
        }
        RowParts rp;
        RAD_ARCH_TRY(rp.set(row_parts, 1, 1, base, "rows"));
        w = decl_w_n(b, wn, ggml_codes_dtype(enc), { N, K }, access, shard, grp, 0, rp.w, rp.n);
        if (!w) return RAD_E_INVAL;
        if (span_hi > 0) RAD_ARCH_TRY(rad_weight_shard_span(b, w, span_lo, span_hi));
        op = rw(b, RAD_OP(b, "gemm_nt_ggml",
                   RAD_PARAMS(RAD_RANGE("M", lo, max_rows > 0 ? max_rows : g.max_tok),
                              RAD_INT("N", N), RAD_INT("K", K), RAD_STR("type", ggml),
                              RAD_STR("dtype", g.dtype)),
                   RAD_WEIGHTS(w)),
               { a.x }, { y });
        return op ? RAD_OK : RAD_E_INVAL;
    }

    if (known && !plain)
        if (const char* gone = linear_retired(enc);
            gone && !(g.native_fp && std::strcmp(gone, "block fp8") == 0))
            return linear_refuse_retired(sw, gone);

    /* ---- bf16 weight, `gemm_nt` over `a.x`: every linear of a bf16 model, or one a quantised
     * container keeps at checkpoint precision (e.g. the QSA indexer's projection, whose top-k is a
     * hard choice; 20 MB to keep exact). Row parts and uneven slices apply without block
     * constraints. */
    bf16 = plain || (g.w_bf16 && !quant);
    if (bf16) {
        if (stored) {
            fprintf(stderr, "radiance: '%s' views '%s', which only a block-fp8 linear "
                            "may\n", wn, stored);
            return RAD_E_INVAL;
        }
        if (known && !plain) {
            char en[256];
            rad_enc_format(&enc, en, sizeof en);
            fprintf(stderr, "radiance: '%s' is %s, but this linear runs as a plain bf16 GEMM "
                            "(a bf16 model, or a block that keeps its linears bf16); the "
                            "container must store it bf16\n", wn, en);
            return RAD_E_DTYPE;
        }
        /* A bf16 weight needs the input's bf16 plane, which a quantised model's producer may not
         * write (a gated quantiser writes only codes). */
        if (!a.x) {
            fprintf(stderr, "radiance: '%s' is plain bf16 and its input has no bf16 plane in this "
                            "model; quantise it with its neighbours\n", wn);
            return RAD_E_DTYPE;
        }
        RowParts rp;
        RAD_ARCH_TRY(rp.set(row_parts, 1, 1, base, "rows"));
        w_dtype = RAD_BF16;
        w = decl_w_n(b, wn, RAD_BF16, { N, K }, access, shard, grp, 0, rp.w, rp.n);
        if (!w) return RAD_E_INVAL;
        if (span_hi > 0) RAD_ARCH_TRY(rad_weight_shard_span(b, w, span_lo, span_hi));
        op = rw(b, RAD_OP(b, "gemm_nt",
                   RAD_PARAMS(RAD_RANGE("M", lo, max_rows > 0 ? max_rows : g.max_tok),
                              RAD_INT("N", N), RAD_INT("K", K), RAD_STR("dtype", g.dtype)),
                   RAD_WEIGHTS(w)),
               { a.x }, { y });
        return op ? RAD_OK : RAD_E_INVAL;
    }

    if (known && linear_is_row_i8(enc)) {
        if (stored || !a.x || N % 16 || K % RAD_SCALE_GROUP) return RAD_E_INVAL;
        RowParts parts;
        RAD_ARCH_TRY(parts.set(row_parts, 16, 1, base, "weight rows"));
        w = decl_view(b, wn, nullptr, "codes", enc.plane[0].dtype, {N, K},
                      access, shard, grp, parts.w, parts.n);
        ws = decl_view(b, nm.f("%s.scale", base), wn, "scale", RAD_F16,
                       {N, K / RAD_SCALE_GROUP}, access, shard, grp, parts.w, parts.n);
        if (!w || !ws) return RAD_E_INVAL;
        if (span_hi > 0) {
            const bool col = shard == RAD_SHARD_COL;
            if (col && (span_lo % RAD_SCALE_GROUP || span_hi % RAD_SCALE_GROUP))
                return RAD_E_SHAPE;
            RAD_ARCH_TRY(rad_weight_shard_span(b, w, span_lo, span_hi));
            RAD_ARCH_TRY(rad_weight_shard_span(b, ws, col ? span_lo / RAD_SCALE_GROUP : span_lo,
                                              col ? span_hi / RAD_SCALE_GROUP : span_hi));
        }
        const int64_t rows = max_rows > 0 ? max_rows : g.max_tok;
        row_q = decl_b(b, nm.f("%s.row_q", base), RAD_I8, {rows, K});
        row_scale = decl_b(b, nm.f("%s.row_scale", base), RAD_F32, {rows, 1});
        op_q = rw(b, RAD_OP(b, "quant_act_i8",
                       RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", K),
                                  RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", g.dtype)),
                       RAD_NOWEIGHTS), {a.x}, {row_q, row_scale});
        op = decl_gemm_q(b, 1, rows, RAD_SCALE_GROUP,
                         enc.plane[0].dtype == RAD_I4 ? "w4a8" : "w8a8",
                         {w, ws}, {row_q, row_scale}, y);
        row_i8 = true;
        return row_q && row_scale && op_q && op ? RAD_OK : RAD_E_INVAL;
    }

    /* ---- int8 weight, `gemm_nt_q` at i8a8 over the input's `a.q8` / `a.s8`. The scale plane is
     * one bf16 per row per 128 of K: row parts and row slices apply as is, column slices in groups
     * of 128. The codes come from the producer (ActQ::q8_fed) or from op_q over `a.x` (probe()
     * set reads_x). The model must have declared the pair (ActQ::declare_qs's `i8`).
     *
     * A rotated weight (i8a8h) takes had_quant_act_i8g instead. It reads a producer's codes only
     * when they are rotated too (ActQ::q8_rot, a `_had_quant_i8g` producer); a plain int8 weight
     * only when they are not. A rotated four- or five-bit asymmetric weight (linear_is_wnh) reads
     * the same rotated codes at w4a8i8_asym / w5a8i8, through two views: codes, and (scale, zero)
     * as `b_scale` at the logical extents. */
    const bool asym = known && linear_is_wnh(enc);
    const bool rot8 = known && (linear_is_w8h(enc) || asym);
    i8 = known && (linear_is_w8(enc) || linear_is_w8t(enc) || rot8);
    i8_rot = i8 && rot8;
    if (i8) {
        if (stored) {
            fprintf(stderr, "radiance: '%s' views '%s', which only a block-fp8 linear "
                            "may\n", wn, stored);
            return RAD_E_INVAL;
        }
        if (a.q8_fed && rot8 != a.q8_rot) {
            fprintf(stderr, "radiance: '%s' is a%s int8 weight and its input is fed codes its "
                            "producer wrote %s\n", wn, rot8 ? " rotated" : " plain",
                    rot8 ? "unrotated" : "rotated");
            return RAD_E_DTYPE;
        }
        /* The bf16 plane only when this linear quantises it itself. */
        if (!a.q8 || !a.s8 || (!a.q8_fed && !a.x)) {
            fprintf(stderr, "radiance: '%s' is an int8 weight and its input lacks the int8 code "
                            "pair%s (the model declared its input before learning the trunk is "
                            "int8)\n", wn, a.q8_fed ? "" : " or the bf16 plane it quantises");
            return RAD_E_DTYPE;
        }
        /* The scale group: 128, or 256 for IQ8R, which the input's int8 pair must share. */
        const int64_t wg = linear_w8h_group(enc);
        if (wg != a.g8) {
            fprintf(stderr, "radiance: '%s' has a scale per %lld columns and its input's int8 codes "
                            "one per %lld; a trunk mixes IQ8R and 128-group int8 weights\n",
                    wn, (long long)wg, (long long)a.g8);
            return RAD_E_DTYPE;
        }
        if (N % 16 || K % wg) {
            fprintf(stderr, "radiance: '%s' is %lldx%lld per rank; an int8 weight takes rows in "
                            "16s and K in whole %lld-column scale groups\n",
                    base, (long long)N, (long long)K, (long long)wg);
            return RAD_E_INVAL;
        }
        RowParts rp;
        RAD_ARCH_TRY(rp.set(row_parts, 1, 1, base, "rows"));
        const char* sn = nm.f("%s.scale", base);
        const W8hForm form = linear_w8h_form(enc);
        iqr = rot8 && !asym && (form == W8hForm::Signed || form == W8hForm::Zero ||
                                form == W8hForm::Table || form == W8hForm::Grid ||
                                form == W8hForm::Trellis);
        const bool iq8r = linear_is_iq8r(enc);
        w_dtype = enc.plane[0].dtype;
        w_group = wg;
        bool two = false;
        int64_t w_rb = 0;
        RAD_ARCH_TRY(decl_w8h_views(b, wn, sn, enc, N, K, wg, asym, access, shard, grp, rp,
                                    &w, &ws, &two, &w_rb));
        ws_dtype = asym ? (uint32_t)RAD_F16
                 : linear_w8h_rowf(enc) ? (uint32_t)RAD_F32
                 : two ? (uint32_t)(iq8r ? RAD_U8 : RAD_F8E4M3)
                       : (uint32_t)RAD_BF16;
        ws_cols = (asym || linear_w8h_rowf(enc) || two) ? K : (K / wg);
        const bool trb = w_rb > 0;
        const RadEncPlane* tpl = trb ? rad_enc_plane(&enc, "trellis") : nullptr;
        if (span_hi > 0) {
            /* The (scale, zero) and (scale, scale.1) views are at the logical extents, sliced as
             * the codes are. */
            const bool col = shard == RAD_SHARD_COL && !asym && !two;
            if (col && (span_lo % wg || span_hi % wg)) {
                fprintf(stderr, "radiance: '%s' is sliced [%lld, %lld) on this rank, which cuts a "
                                "%lld-column scale group\n", base, (long long)span_lo,
                        (long long)span_hi, (long long)wg);
                return RAD_E_INVAL;
            }
            RAD_ARCH_TRY(rad_weight_shard_span(b, w, span_lo, span_hi));
            if ((asym || two) && shard == RAD_SHARD_COL && (span_lo % wg || span_hi % wg)) {
                fprintf(stderr, "radiance: '%s' is sliced [%lld, %lld) on this rank, which cuts a "
                                "%lld-column scale group\n", base, (long long)span_lo,
                        (long long)span_hi, (long long)wg);
                return RAD_E_INVAL;
            }
            RAD_ARCH_TRY(rad_weight_shard_span(b, ws, col ? span_lo / wg : span_lo,
                                               col ? span_hi / wg : span_hi));
        }
        const int64_t hi = max_rows > 0 ? max_rows : g.max_tok;
        if (a_full_k > K && !a.q8_fed) return RAD_E_INVAL;
        if (a.had) {
            op_had = decl_had_rotate(b, hi, K, a.had, false, g.dtype, a.had_sg, a.x, a.r);
            if (!op_had) return RAD_E_INVAL;
        }
        if (!a.q8_fed)
            op_q = decl_quant_act(b, rot8 ? "had_quant_act_i8g" : "quant_act_i8g", hi, K, wg,
                                  a.had ? a.r : a.x, a.q8, a.s8);
        const char* qdt = asym ? (enc.plane[0].dtype == RAD_U5 ? "w5a8i8" : "w4a8i8_asym")
                               : rot8 ? "i8a8h" : "i8a8";
        std::snprintf(qdt_name, sizeof qdt_name, "%s", qdt);
        w_rb_val = trb ? tpl->block[1] : 0;
        /* A trellis on an int8 grid of several rows a scale (libquant's tcq_rb) says how many
         * (`w_rb`), which a GEMM's fold may read as one scale a block of rows. */
        op = trb ? rw(b, RAD_OP(b, "gemm_nt_q",
                          RAD_PARAMS(RAD_RANGE("M", lo, hi), RAD_INT("N", N), RAD_INT("K", K),
                                     RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", qdt),
                                     RAD_INT("w_rb", tpl->block[1])),
                          RAD_WEIGHTS(w, ws)),
                      { a.q8, a.s8 }, { y })
                 : decl_gemm_q(b, lo, hi, wg, qdt, { w, ws }, { a.q8, a.s8 }, y);
        return (op_q || a.q8_fed) && op ? RAD_OK : RAD_E_INVAL;
    }

    /* ---- 4-bit weight with a zero point and no rotation: the rotated int4's two GEMMs over this
     * linear's BF16 input. At or below kSplit rows (the skinny F16 kernel's ceiling) the GEMM
     * narrows that input on load; above it, where that kernel is bound by the F16 matrix
     * instruction, the input is quantised to int8 with an F32 scale per
     * (row, 128) for w4a8i8_asym. Two views: codes, and (scale, zero) as `b_scale`, both at the
     * logical extents, so row parts and spans apply to both as they are; a column slice must be
     * whole 128s, the scale group. */
    w4 = known && linear_is_w4(enc);
    if (w4) {
        if (stored) {
            fprintf(stderr, "radiance: '%s' views '%s', which only a block-fp8 linear "
                            "may\n", wn, stored);
            return RAD_E_INVAL;
        }
        if (!a.x) {
            fprintf(stderr, "radiance: '%s' is a 4-bit weight, read from its input's bf16 plane, "
                            "and its input has none\n", wn);
            return RAD_E_DTYPE;
        }
        if (N % 16 || K % RAD_SCALE_GROUP) {
            fprintf(stderr, "radiance: '%s' is %lldx%lld per rank; a 4-bit weight takes rows in "
                            "16s and K in whole %d-column groups\n",
                    base, (long long)N, (long long)K, RAD_SCALE_GROUP);
            return RAD_E_INVAL;
        }
        RowParts rp;
        RAD_ARCH_TRY(rp.set(row_parts, 1, 1, base, "rows"));
        w  = decl_view(b, wn, nullptr, "codes", RAD_U4, { N, K }, access, shard, grp, rp.w, rp.n);
        ws = decl_view(b, nm.f("%s.scale", base), wn, "scale,zero", RAD_F16, { N, K }, access,
                       shard, grp, rp.w, rp.n);
        if (!w || !ws) return RAD_E_INVAL;
        if (span_hi > 0) {
            if (shard == RAD_SHARD_COL &&
                (span_lo % RAD_SCALE_GROUP || span_hi % RAD_SCALE_GROUP)) {
                fprintf(stderr, "radiance: '%s' is sliced [%lld, %lld) on this rank, which cuts a "
                                "%d-column scale group\n", base, (long long)span_lo,
                        (long long)span_hi, RAD_SCALE_GROUP);
                return RAD_E_INVAL;
            }
            RAD_ARCH_TRY(rad_weight_shard_span(b, w, span_lo, span_hi));
            RAD_ARCH_TRY(rad_weight_shard_span(b, ws, span_lo, span_hi));
        }
        const int64_t hi = max_rows > 0 ? max_rows : g.max_tok;
        const int64_t kSplit = 64;
        const int64_t f16_hi = hi > kSplit ? kSplit : hi;
        op = decl_gemm_q(b, 1, f16_hi, RAD_SCALE_GROUP, "w4a16_asym", { w, ws }, { a.x }, y);
        if (!op) return RAD_E_INVAL;
        if (hi > kSplit) {
            w4_split = kSplit;
            a8q = decl_b(b, nm.f("%s.a8q", base), RAD_I8, { hi, K });
            a8s = decl_b(b, nm.f("%s.a8s", base), RAD_F32, { hi, K / RAD_SCALE_GROUP });
            if (!a8q || !a8s) return RAD_E_INVAL;
            op_q = rw(b, RAD_OP(b, "quant_act_i8g",
                         RAD_PARAMS(RAD_RANGE("M", kSplit + 1, hi), RAD_INT("n", K),
                                    RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                      { a.x }, { a8q, a8s });
            op2 = decl_gemm_q(b, kSplit + 1, hi, RAD_SCALE_GROUP, "w4a8i8_asym", { w, ws },
                              { a8q, a8s }, y);
            if (!op_q || !op2) return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    /* The remaining formats read the E4M3 pair, which an int8-fed input lacks (a trunk mixing
     * formats that the model's probe did not detect). */
    if (a.q8_fed) {
        fprintf(stderr, "radiance: '%s' is not an int8 weight, and its input is fed int8 codes "
                        "because this model's trunk is int8; quantise it with its neighbours\n", wn);
        return RAD_E_DTYPE;
    }

    /* Block fp8 is the last form; any other encoding is refused by name with the ones read. */
    if (known) {
        const RadEncPlane* sc = rad_enc_plane(&enc, "scale");
        if (!rad_enc_is(&enc, "affine") || enc.n_planes != 2 || enc.transform[0] ||
            enc.plane[0].dtype != RAD_F8E4M3 || !sc ||
            (sc->dtype != RAD_BF16 && sc->dtype != RAD_F32) ||
            sc->block[0] != RAD_SCALE_GROUP || sc->block[1] != RAD_SCALE_GROUP) {
            char en[256];
            rad_enc_format(&enc, en, sizeof en);
            fprintf(stderr, "radiance: '%s' is %s, which this model's linears do not read; they "
                            "read bf16, fp8_e4m3*bf16[128x128] or *f32[128x128], i8*bf16[1x128], "
                            "fp4_e2m1*e8m0[1x32], u4*f16[1x128]-u4[1x128] (or a u8 zero) and the "
                            "ParoQuant forms. A recipe rule stores the weight in one of them "
                            "(docs/TOOLS.md, the import rule for a shipped int4 grid)\n", wn, en);
            return RAD_E_DTYPE;
        }
    }

    const char* sn = nm.f("%s.scale", base);
    const auto* fp8_scale = known ? rad_enc_plane(&enc, "scale") : nullptr;
    f32_scale = fp8_scale && fp8_scale->dtype == RAD_F32;
    w_dtype = RAD_F8E4M3;
    w_group = RAD_SCALE_GROUP;
    ws_row_div = RAD_SCALE_GROUP;
    ws_dtype = f32_scale ? (uint32_t)RAD_F32 : (uint32_t)RAD_BF16;
    ws_cols = scale_groups(K);
    std::snprintf(qdt_name, sizeof qdt_name, "%s", f32_scale ? "fp8a8f32" : "fp8a8");
    RAD_ARCH_TRY(decl_block_fp8_views(b, base, wn, sn, stored, sw, f32_scale ? RAD_F32 : RAD_BF16,
                                      N, K, access, shard, grp, row_parts, &w, &ws));
    /* An uneven slice; the scale plane takes the same slice in blocks. */
    if (span_hi > 0) {
        if (span_lo % RAD_SCALE_GROUP || span_hi % RAD_SCALE_GROUP) {
            fprintf(stderr, "radiance: '%s' is sliced [%lld, %lld) on this rank, which cuts a %d-"
                            "wide scale block\n", base, (long long)span_lo, (long long)span_hi,
                    RAD_SCALE_GROUP);
            return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(rad_weight_shard_span(b, w, span_lo, span_hi));
        RAD_ARCH_TRY(rad_weight_shard_span(b, ws, span_lo / RAD_SCALE_GROUP,
                                           span_hi / RAD_SCALE_GROUP));
    }

    /* `M` ranges over the token count and selects libr4d's narrow (M <= 16) or tiled kernel. A
     * caller with a tighter bound (the lm_head, over sampled rows only) passes `max_rows`, so the
     * narrow kernel's split-K scratch is not sized for max_tok. */
    const int64_t hi = max_rows > 0 ? max_rows : g.max_tok;
    op = rw(b, RAD_OP(b, short_split && !f32_scale ? "gemm_nt_q_short" : "gemm_nt_q",
               RAD_PARAMS(RAD_RANGE("M", lo, hi), RAD_INT("N", N), RAD_INT("K", K),
                          RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", f32_scale?"fp8a8f32":"fp8a8")),
               RAD_WEIGHTS(w, ws)),
           { a.q, a.s }, { y });
    return RAD_OK;
}

inline int LinearQ::declare_alias(RadBuilder* b, Names& nm, const Geom& g, const char* base,
                                  const LinearQ& whole, int64_t n_out, int64_t row_off, int shard,
                                  RadWeightGroup grp, const ActQ& a, rad_buf y,
                                  int64_t min_r, int64_t max_r,
                                  int64_t span_lo, int64_t span_hi) {
    if (!b || !base || !whole.w || whole.K <= 0 || n_out <= 0 || row_off < 0 ||
        row_off + n_out > whole.N || whole.w4 || whole.row_i8 || whole.ggml || whole.op_q ||
        (!whole.bf16 && !whole.ws) || shard == RAD_SHARD_COL)
        return RAD_E_INVAL;
    N = n_out;
    K = whole.K;
    access = whole.access;
    bf16 = whole.bf16;
    i8 = whole.i8;
    i8_rot = whole.i8_rot;
    iqr = whole.iqr;
    f32_scale = whole.f32_scale;
    ws_row_div = whole.ws_row_div;
    w_dtype = whole.w_dtype;
    ws_dtype = whole.ws_dtype;
    ws_cols = whole.ws_cols;
    w_group = whole.w_group;
    w_rb_val = whole.w_rb_val;
    short_split = whole.short_split;
    min_rows = min_r > 1 ? min_r : 1;
    std::snprintf(qdt_name, sizeof qdt_name, "%s", whole.qdt_name);

    const char* wn = nm.f("%s.weight", base);
    w = decl_w_alias(b, whole.w, wn, w_dtype, { N, K }, access, shard, grp, row_off);
    if (!w) return RAD_E_INVAL;
    if (span_hi > 0) RAD_ARCH_TRY(rad_weight_shard_span(b, w, span_lo, span_hi));
    if (whole.ws) {
        if (ws_row_div <= 0 || row_off % ws_row_div || N % ws_row_div) return RAD_E_INVAL;
        ws = decl_w_alias(b, whole.ws, nm.f("%s.scale", base), ws_dtype,
                          { N / ws_row_div, ws_cols }, access, shard, grp, row_off / ws_row_div);
        if (!ws) return RAD_E_INVAL;
        if (span_hi > 0) {
            if (span_lo % ws_row_div || span_hi % ws_row_div) return RAD_E_INVAL;
            RAD_ARCH_TRY(rad_weight_shard_span(b, ws, span_lo / ws_row_div, span_hi / ws_row_div));
        }
    }
    const int64_t hi = max_r > 0 ? max_r : g.max_tok;
    if (bf16) {
        if (!a.x) return RAD_E_DTYPE;
        op = rw(b, RAD_OP(b, "gemm_nt",
                          RAD_PARAMS(RAD_RANGE("M", min_rows, hi), RAD_INT("N", N),
                                     RAD_INT("K", K), RAD_STR("dtype", g.dtype)),
                          RAD_WEIGHTS(w)),
                { a.x }, { y });
        return op ? RAD_OK : RAD_E_INVAL;
    }
    if (i8) {
        if (!a.q8 || !a.s8) return RAD_E_DTYPE;
        op = w_rb_val > 1
            ? rw(b, RAD_OP(b, "gemm_nt_q",
                           RAD_PARAMS(RAD_RANGE("M", min_rows, hi), RAD_INT("N", N),
                                      RAD_INT("K", K), RAD_INT("group", RAD_SCALE_GROUP),
                                      RAD_STR("dtype", qdt_name), RAD_INT("w_rb", w_rb_val)),
                           RAD_WEIGHTS(w, ws)),
                 { a.q8, a.s8 }, { y })
            : decl_gemm_q(b, min_rows, hi, w_group, qdt_name, { w, ws }, { a.q8, a.s8 }, y);
        return op ? RAD_OK : RAD_E_INVAL;
    }
    if (!a.q || !a.s) return RAD_E_DTYPE;
    op = rw(b, RAD_OP(b, short_split && !f32_scale ? "gemm_nt_q_short" : "gemm_nt_q",
                      RAD_PARAMS(RAD_RANGE("M", min_rows, hi), RAD_INT("N", N), RAD_INT("K", K),
                                 RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", qdt_name)),
                      RAD_WEIGHTS(w, ws)),
            { a.q, a.s }, { y });
    return op ? RAD_OK : RAD_E_INVAL;
}

/* `gemm_nt_q` has seven positional operands; the optional `a_sum` and `b_ref` after `y` (for
 * asymmetric integer and mxfp4 grids) are passed as RAD_NONE when unused, since the runtime checks
 * the operand count against the schema (core/runtime/issue.cpp). */
inline void LinearQ::step(RadCtx* c, const ActQ& a, rad_buf y, int64_t T, int64_t r0,
                            int64_t rows, int64_t y0, bool codes_ready) const {
    if (rows <= 0) rows = T - r0;
    const int64_t yr = y0 < 0 ? r0 : y0;
    auto in_slice = [&](rad_buf h, int64_t div) {
        return a_full_k > K ? bcol_at(h, r0, a_full_k / div, a_col_off / div, K / div, rows)
                            : brow_slice(h, r0, rows, K / div);
    };
    if (row_i8) {
        RAD_ISSUE_N(c, op_q, rows, brow_slice(a.x, r0, rows, K),
                    brow_slice(row_q, 0, rows, K), brow_slice(row_scale, 0, rows, 1), RAD_NONE);
        RAD_ISSUE_N(c, op, rows, brow_slice(row_q, 0, rows, K),
                    brow_slice(row_scale, 0, rows, 1), RAD_W(w), RAD_W(ws),
                    brow_slice(y, yr, rows, N), RAD_NONE, RAD_NONE);
        return;
    }
    if (bf16 || ggml) {
        RAD_ISSUE_N(c, op, rows, in_slice(a.x, 1), RAD_W(w), brow_slice(y, yr, rows, N));
        return;
    }
    if (i8) {
        if (op_had && !codes_ready)
            RAD_ISSUE_N(c, op_had, rows, brow_slice(a.x, r0, rows, K),
                        a.had_sg ? RAD_W(a.had_sg) : RAD_NONE, brow_slice(a.r, r0, rows, K));
        if (op_q && !codes_ready)
            RAD_ISSUE_N(c, op_q, rows, brow_slice(op_had ? a.r : a.x, r0, rows, K),
                        brow_slice(a.q8, r0, rows, K), brow_slice(a.s8, r0, rows, K / a.g8));
        RAD_ISSUE_N(c, op, rows, in_slice(a.q8, 1), in_slice(a.s8, a.g8),
                    RAD_W(w), RAD_W(ws), brow_slice(y, yr, rows, N), RAD_NONE, RAD_NONE);
        return;
    }
    /* The 4-bit weight's copies of the input start at their buffers' first row: they live only
     * between the two ops issued here. */
    if (w4 && w4_split && rows > w4_split) {
        RAD_ISSUE_N(c, op_q, rows, brow_slice(a.x, r0, rows, K), brow_slice(a8q, 0, rows, K),
                    brow_slice(a8s, 0, rows, K / RAD_SCALE_GROUP));
        RAD_ISSUE_N(c, op2, rows, brow_slice(a8q, 0, rows, K),
                    brow_slice(a8s, 0, rows, K / RAD_SCALE_GROUP), RAD_W(w), RAD_W(ws),
                    brow_slice(y, yr, rows, N), RAD_NONE, RAD_NONE);
        return;
    }
    if (w4) {
        RAD_ISSUE_N(c, op, rows, brow_slice(a.x, r0, rows, K), RAD_NONE, RAD_W(w), RAD_W(ws),
                    brow_slice(y, yr, rows, N), RAD_NONE, RAD_NONE);
        return;
    }
    RAD_ISSUE_N(c, op, rows, in_slice(a.q, 1), in_slice(a.s, RAD_SCALE_GROUP),
                RAD_W(w), RAD_W(ws), brow_slice(y, yr, rows, N), RAD_NONE, RAD_NONE);
}

/* ================================================== an fp8 weight with no op of its own
 *
 * LinearQ's views without the GEMM, for blocks that declare their own op over the weight: the
 * DFlash2 and DSpark drafters' projections, shipped bf16 and made block fp8 by the recipe (read
 * whole every decode step, and drafts are verified).
 *
 * Views are declared at what they select ([N][K] E4M3 codes, [N/128][K/128] BF16 scales), the
 * shapes libr4d checks before running. Row parts are rows for the weight and 128-row blocks for
 * the plane, as in LinearQ; parts must be whole blocks.
 */
struct DenseQ {
    rad_weight w = 0, s = 0;
    /* Or OCP-MXFP4 when the container holds that (`codes=fp4_e2m1 group=32 scale=e8m0`): e2m1
     * codes, the E8M0 plane, and that plane again as the per-row reference.
     * Blocks declare the GEMM with `gemm()` and pass `bref()` as its last operand, so either format
     * works against the same E4M3 activation pair. */
    rad_weight ref = 0;
    bool       mx = false;
    /* Or a weight served at i8a8h (linear_w8h_form: IQ8R, rotated int8, or narrower IQR forms) or
     * rotated asymmetric 4/5-bit (linear_is_wnh: w4a8i8_asym / w5a8i8), its views as LinearQ
     * declares them. It reads an INT8 activation pair with one scale per (row, `g8`) under the
     * same rotation (had_quant_act_i8g at that group); the block declares that pair where it would
     * the E4M3 one. `w_rb`: a trellis on a grid of several rows a scale says how many. */
    bool       w8h = false;
    bool       w8h_two = false;
    uint32_t   asym_dt = 0;
    int64_t    g8 = RAD_SCALE_GROUP;
    int64_t    w_rb = 0;
    /* Set before declare by a block that declares the int8 activation pair such a weight reads;
     * any other block's activations are E4M3, so declare refuses the weight there. */
    bool       w8h_ok = false;

    /* `mapped`: the caller made the name map already, to ask the encoding before choosing this
     * struct over another grid's -- a COPY map declared twice is refused (rad_builder.cpp). */
    int declare(RadBuilder* b, Names& nm, const char* base, int64_t N, int64_t K,
                int access, int shard, RadWeightGroup grp,
                std::initializer_list<const char*> src,
                std::initializer_list<int64_t> row_parts = {}, bool mapped = false);
    /* The views of a weight served at i8a8h (`enc`'s linear_w8h_form is not None) under the names
     * `wn` (the codes, the name map's entry) and `sn` (the scale), for a block whose weights are
     * not named `<base>.weight`; sets w, s, g8 and w_rb and declares no name map. declare() takes
     * this branch for such an encoding. */
    int declare_w8h(RadBuilder* b, const char* wn, const char* sn, const RadEncoding& enc,
                    int64_t N, int64_t K, int access, int shard, RadWeightGroup grp,
                    std::initializer_list<int64_t> row_parts = {});
    /* Rows [lo, hi) of the stored block-fp8 weight `src_wn` (codes and scale plane; mapped by
     * whoever declared it), read as an [hi - lo, K] weight named `<base>`: a row slice that need
     * not be a rank's even share, and may be the same rows on every rank. Whole 128-row blocks,
     * so each slice's codes and scales are the stored ones. fp8 only: an MXFP4 linear's GEMM
     * splits K by its own rule. A slice issued with `gemm(..., split_n)` set to the stored width
     * computes the stored linear's outputs to the bit. */
    int declare_slice(RadBuilder* b, Names& nm, const char* base, const char* src_wn, int64_t lo,
                      int64_t hi, int64_t K, int access, RadWeightGroup grp) {
        if (lo < 0 || hi <= lo || lo % RAD_SCALE_GROUP || hi % RAD_SCALE_GROUP ||
            K % RAD_SCALE_GROUP)
            return RAD_E_INVAL;
        mx  = false;
        ref = 0;
        const char* wn = nm.f("%s.weight", base);
        const char* sn = nm.f("%s.scale", base);
        const bool own = !std::strcmp(wn, src_wn);   /* the stored weight's own name */
        w = decl_view(b, wn, own ? nullptr : src_wn, "codes", RAD_F8E4M3, { hi - lo, K }, access,
                      RAD_SHARD_ROW, grp);
        s = decl_view(b, sn, src_wn, "scale", RAD_BF16, { scale_groups(hi - lo), scale_groups(K) },
                      access, RAD_SHARD_ROW, grp);
        if (!w || !s) return RAD_E_INVAL;
        RAD_ARCH_TRY(rad_weight_shard_span(b, w, lo, hi));
        return rad_weight_shard_span(b, s, lo / RAD_SCALE_GROUP, hi / RAD_SCALE_GROUP);
    }
    /* This rank's rows [lo, hi) of a RAD_SHARD_ROW weight where the even shard is the wrong cut: a
     * KV head replicated over ranks (Geom::kv_off), the same rows on every rank that shares it.
     * Call after declare(), whose N is already hi - lo. The fp8 scale plane takes the span in its
     * 128-row blocks; the MXFP4 planes and a rotated int8 weight's scale (declare_w8h: [N][K/g8])
     * are one row a weight row, as in LinearQ. */
    int span(RadBuilder* b, int64_t lo, int64_t hi) const {
        RAD_ARCH_TRY(rad_weight_shard_span(b, w, lo, hi));
        if (w8h) return rad_weight_shard_span(b, s, lo, hi);
        if (mx) {
            RAD_ARCH_TRY(rad_weight_shard_span(b, s, lo, hi));
            return rad_weight_shard_span(b, ref, lo, hi);
        }
        if (lo % RAD_SCALE_GROUP || hi % RAD_SCALE_GROUP) {
            fprintf(stderr, "radiance: a row span [%lld, %lld) is not whole %d-row scale blocks\n",
                    (long long)lo, (long long)hi, RAD_SCALE_GROUP);
            return RAD_E_INVAL;
        }
        return rad_weight_shard_span(b, s, lo / RAD_SCALE_GROUP, hi / RAD_SCALE_GROUP);
    }
    /* This rank's columns [lo, hi) of a RAD_SHARD_COL rotated int8 weight where the even shard
     * cuts a scale group. The (scale, scale.1) IQ8R view is at logical extents, sliced as codes
     * are; single-scale views are sliced in scale groups. */
    int col_span(RadBuilder* b, int64_t lo, int64_t hi) const {
        if (!w8h) return RAD_E_UNSUPPORTED;
        if (lo % g8 || hi % g8) {
            fprintf(stderr, "radiance: a column span [%lld, %lld) cuts a %lld-column scale group\n",
                    (long long)lo, (long long)hi, (long long)g8);
            return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(rad_weight_shard_span(b, w, lo, hi));
        return rad_weight_shard_span(b, s, w8h_two ? lo : lo / g8, w8h_two ? hi : hi / g8);
    }
    /* `gemm_nt_q` over this weight, `fp8a8`, `i8a8h` or `mxfp4a8` as it was declared, ranged
     * M 1..hi. `split_n`, when set, is the stored width a row slice takes its K split from
     * (docs/OPS.md). */
    rad_op gemm(RadBuilder* b, int64_t hi, int64_t N, int64_t K,
                std::initializer_list<rad_buf> reads, std::initializer_list<rad_buf> writes,
                int64_t split_n = 0) const {
        const int64_t grp = w8h ? g8 : mx ? (int64_t)RAD_MX_GROUP : (int64_t)RAD_SCALE_GROUP;
        const char*   dt  = asym_dt ? (asym_dt == RAD_U5 ? "w5a8i8" : "w4a8i8_asym")
                                    : w8h ? "i8a8h" : mx ? "mxfp4a8" : "fp8a8";
        RadParam ps[6] = { RAD_RANGE("M", 1, hi), RAD_INT("N", N), RAD_INT("K", K),
                           RAD_INT("group", grp), RAD_STR("dtype", dt), {} };
        int np = 5;
        if (w8h && w_rb > 0)       ps[np++] = RAD_INT("w_rb", w_rb);
        else if (!w8h && !mx && split_n > 0) ps[np++] = RAD_INT("split_n", split_n);
        const rad_weight ws[3] = { w, s, ref };
        return rw(b, rad_decl_op(b, "gemm_nt_q", ps, np, ws, mx ? 3 : 2), reads, writes);
    }
    /* The op's trailing `b_ref` operand: the reference view for MXFP4, absent otherwise. */
    RadOperand bref() const { return mx ? RAD_W(ref) : RAD_NONE; }
};

inline int DenseQ::declare(RadBuilder* b, Names& nm, const char* base, int64_t N, int64_t K,
                             int access, int shard, RadWeightGroup grp,
                             std::initializer_list<const char*> src,
                             std::initializer_list<int64_t> row_parts, bool mapped) {
    if (N <= 0 || K <= 0 || src.size() == 0) return RAD_E_INVAL;

    /* ---- OCP-MXFP4, from the weight's encoding. The exponent grid is one row tall, so
     * parts need only whole 16-row tiles; K takes whole 128s for the activation's per-(row, 128)
     * scale. */
    {
        const char* wn = nm.f("%s.weight", base);
        if (!mapped) RAD_ARCH_TRY(map_linear(b, wn, src));
        RadEncoding enc{};
        const bool known = weight_enc(b, wn, &enc);
        mx = known && linear_is_mxfp4(enc);
        /* Plain MXFP4 is still read here: the published IQR-V4 containers carry their DFlash2
         * drafter in it. */
        if (known && !mx)
            if (const char* gone = linear_retired(enc)) return linear_refuse_retired(wn, gone);
        const bool asym = known && linear_is_wnh(enc);
        const W8hForm form = known ? linear_w8h_form(enc) : W8hForm::None;
        w8h = form != W8hForm::None || asym;
        if (w8h && !w8h_ok) {
            fprintf(stderr, "radiance: '%s' is a rotated quantised weight, which reads an int8 "
                            "activation; this block quantises its activations to E4M3 and takes "
                            "block fp8 or MXFP4 weights\n", base);
            return RAD_E_DTYPE;
        }
        if (w8h)
            return declare_w8h(b, wn, nm.f("%s.scale", base), enc, N, K, access, shard, grp,
                               row_parts);
        if (mx) {
            if (N % 16 || K % RAD_SCALE_GROUP) {
                fprintf(stderr, "radiance: '%s' is %lldx%lld per rank; an MXFP4 weight takes rows "
                                "in 16s and K in whole %d-column activation scale blocks\n",
                        base, (long long)N, (long long)K, RAD_SCALE_GROUP);
                return RAD_E_INVAL;
            }
            RowParts rp;
            RAD_ARCH_TRY(rp.set(row_parts, 16, 1, base, "MXFP4 tiles"));
            w   = decl_view(b, wn, nullptr, "codes", RAD_FP4E2M1, { N, K },
                            access, shard, grp, rp.w, rp.n);
            s   = decl_view(b, nm.f("%s.scale", base), wn, "scale", RAD_E8M0, { N, K / RAD_MX_GROUP },
                            access, shard, grp, rp.w, rp.n);
            ref = decl_view(b, nm.f("%s.ref", base), wn, "scale", RAD_E8M0, { N, K / RAD_MX_GROUP },
                            access, shard, grp, rp.w, rp.n);
            return w && s && ref ? RAD_OK : RAD_E_INVAL;
        }
    }
    const char* wn = nm.f("%s.weight", base);
    const char* sn = nm.f("%s.scale",  base);   /* the name map was made above */
    return decl_block_fp8_views(b, base, wn, sn, nullptr, wn, RAD_BF16, N, K, access, shard, grp,
                                row_parts, &w, &s);
}

inline int DenseQ::declare_w8h(RadBuilder* b, const char* wn, const char* sn,
                               const RadEncoding& enc, int64_t N, int64_t K, int access, int shard,
                               RadWeightGroup grp, std::initializer_list<int64_t> row_parts) {
    const bool asym = linear_is_wnh(enc);
    if (linear_w8h_form(enc) == W8hForm::None && !asym) return RAD_E_DTYPE;
    mx      = false;
    ref     = 0;
    w8h     = true;
    asym_dt = asym ? enc.plane[0].dtype : 0;
    g8      = linear_w8h_group(enc);
    if (N % 16 || K % g8) {
        fprintf(stderr, "radiance: '%s' is %lldx%lld per rank; a rotated int8 weight takes "
                        "rows in 16s and K in whole %lld-column scale groups\n",
                wn, (long long)N, (long long)K, (long long)g8);
        return RAD_E_INVAL;
    }
    RowParts rp;
    RAD_ARCH_TRY(rp.set(row_parts, 16, 1, wn, "int8 tiles"));
    return decl_w8h_views(b, wn, sn, enc, N, K, g8, asym, access, shard, grp, rp,
                          &w, &s, &w8h_two, &w_rb);
}

/* gate_up, silu_mul and the E4M3 quantiser in one GEMM epilogue (`gemm_nt_q_gated`, an fp8a8
 * tile over a block-fp8 [2n, K] weight), declared for M up to min(rows, 64): the kernel refuses M
 * past that band, unless the caller asks for the wide row (`wide`), whose gated prefill tile
 * serves every M. Optional: when it does not resolve the caller's unfused ops run, and the issue
 * site checks `*gated_rows`, set to the band only when the op exists. */
inline rad_op decl_gated_fold(RadBuilder* b, int64_t rows, int64_t N, int64_t K, rad_weight w,
                              rad_weight ws, std::initializer_list<rad_buf> reads,
                              std::initializer_list<rad_buf> writes, int64_t* gated_rows,
                              bool wide = false) {
    const int64_t hi = wide ? rows : (rows < 64 ? rows : 64);
    if (hi <= 0) return 0;
    const rad_op op = rw(b, RAD_OP_OPT(b, wide ? "gemm_nt_q_gated_wide" : "gemm_nt_q_gated",
                             RAD_PARAMS(RAD_RANGE("M", 1, hi), RAD_INT("N", N), RAD_INT("K", K),
                                        RAD_INT("group", RAD_SCALE_GROUP),
                                        RAD_STR("dtype", "fp8a8"),
                                        RAD_STR("act", "silu")),
                             RAD_WEIGHTS(w, ws)),
                         reads, writes);
    if (op) *gated_rows = hi;
    return op;
}

/* The same fold over an OCP-MXFP4 [2n, K] gate_up weight (`gemm_nt_q_gated_mx`: codes, the E8M0
 * plane and that plane again as the per-row reference), declared for M up to min(rows, 16):
 * libr4d's gated_gemv serves 1..8 rows and gated_gemv_wide 9..64, each byte-identical to its band's
 * GEMM row (gemv, gemv_wide) followed by gated_quant_fp8. Capped at 16 rather than 64 because at
 * 32+ rows the fused wide kernel regresses against the unfused pair. The wide row refuses a short
 * K (decode_shortk's corner), so where 1..16 does not resolve the band drops to 1..8 rather than
 * lose the fold. Optional like decl_gated_fold, and asked for only when a loaded library declares
 * the op: libref does not, so a CPU-only engine takes the pair without ever naming it. */
inline rad_op decl_gated_fold_mx(RadBuilder* b, int64_t rows, int64_t N, int64_t K, rad_weight w,
                                 rad_weight ws, rad_weight wref,
                                 std::initializer_list<rad_buf> reads,
                                 std::initializer_list<rad_buf> writes, int64_t* gated_rows) {
    if (rows <= 0 || N % 256 || K % RAD_SCALE_GROUP) return 0;
    if (!rad_op_declared(b, "gemm_nt_q_gated_mx")) return 0;
    for (const int64_t band : { (int64_t)16, (int64_t)8 }) {
        const int64_t hi = rows < band ? rows : band;
        const rad_op op = rw(b, RAD_OP_OPT(b, "gemm_nt_q_gated_mx",
                                 RAD_PARAMS(RAD_RANGE("M", 1, hi), RAD_INT("N", N), RAD_INT("K", K),
                                            RAD_INT("group", RAD_MX_GROUP),
                                            RAD_STR("dtype", "mxfp4a8"), RAD_STR("act", "silu")),
                                 RAD_WEIGHTS(w, ws, wref)),
                             reads, writes);
        if (op) {
            *gated_rows = hi;
            return op;
        }
        if (hi <= 8) break;
    }
    return 0;
}

/* The same fold over an IQR [2n, K] gate_up weight under the rotated int8 trunk (`gemm_nt_q_gated`
 * at i8a8h: the codes and scale views gemm_nt_q reads, the input's and the output's int8 pairs, both
 * in the Hadamard domain), declared for M up to min(rows, 16): libr4d's gemm_iqr_gated serves its
 * GEMV and 16-token tile, each byte-identical to the GEMM row of its band followed by
 * gated_had_quant_i8g. Optional like decl_gated_fold, and asked for only when a loaded library
 * declares the op at that dtype: a CPU-only engine takes the pair. */
inline rad_op decl_gated_fold_iqr(RadBuilder* b, int64_t rows, int64_t N, int64_t K, rad_weight w,
                                  rad_weight ws, std::initializer_list<rad_buf> reads,
                                  std::initializer_list<rad_buf> writes, int64_t* gated_rows) {
    if (rows <= 0 || N % 256 || K % 256) return 0;
    const int64_t hi = rows < 16 ? rows : 16;
    const rad_op op = rw(b, RAD_OP_OPT(b, "gemm_nt_q_gated",
                             RAD_PARAMS(RAD_RANGE("M", 1, hi), RAD_INT("N", N), RAD_INT("K", K),
                                        RAD_INT("group", RAD_SCALE_GROUP),
                                        RAD_STR("dtype", "i8a8h"),
                                        RAD_STR("act", "silu")),
                             RAD_WEIGHTS(w, ws)),
                         reads, writes);
    if (op) *gated_rows = hi;
    return op;
}

/* Same fold over a plain rotated int8 [2n, K] gate_up weight (i8a8h, group 128), up to 64 rows. */
inline rad_op decl_gated_fold_i8(RadBuilder* b, int64_t rows, int64_t N, int64_t K, rad_weight w,
                                 rad_weight ws, std::initializer_list<rad_buf> reads,
                                 std::initializer_list<rad_buf> writes, int64_t* gated_rows) {
    if (rows <= 0 || N % 256 || K % RAD_SCALE_GROUP) return 0;
    const int64_t hi = rows < 64 ? rows : 64;
    const rad_op op = rw(b, RAD_OP_OPT(b, "gemm_nt_q_gated",
                             RAD_PARAMS(RAD_RANGE("M", 1, hi), RAD_INT("N", N), RAD_INT("K", K),
                                        RAD_INT("group", RAD_SCALE_GROUP),
                                        RAD_STR("dtype", "i8a8h"),
                                        RAD_STR("act", "silu")),
                             RAD_WEIGHTS(w, ws)),
                         reads, writes);
    if (op) *gated_rows = hi;
    return op;
}

/* ================================================== a calibration tap */
/* One tap of the GPTQ calibration (calib_dir): the Gram of a linear's bf16 input, summed over the
 * corpus in a PERSIST [K, K] f32 buffer that calib_write() saves. The buffer is arena memory, which
 * is not zeroed when it is allocated, and gram_accum adds to what it finds: the first live step
 * zeroes it. */
struct CalibTap {
    rad_buf h = 0;
    rad_op  op = 0;
    int64_t K = 0;
    mutable bool zeroed = false;   /* step() is const to the plugins' step functions */
    /* RADIANCE_CALIB_ROWS: the row sample of this input, beside the Gram (rad_calib_rows.h). */
    mutable CalibRows rows;

    int declare(RadBuilder* b, Names& nm, int64_t max_tok, const char* name, rad_buf a, int64_t k) {
        K = k;
        zeroed = false;
        rows = CalibRows{};
        h = decl_b(b, nm.f("%s.gram", name), RAD_F32, { k, k }, RAD_BUF_PERSIST);
        if (!h) return RAD_E_INVAL;
        op = rw(b, RAD_OP(b, "gram_accum",
                    RAD_PARAMS(RAD_RANGE("M", 1, max_tok), RAD_INT("n", k),
                               RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", "bf16")),
                    RAD_NOWEIGHTS),
                { a, h }, { h });
        return op ? RAD_OK : RAD_E_INVAL;
    }
    /* gram_accum takes a, a_scale?, h: no scale for a bf16 input. */
    /* The zeroing goes on the rank's stream, lane 0's: a tap must be stepped on lane 0, as every
     * caller's is (the plugins that use a second lane turn it off under calibration). */
    bool ensure_zeroed(RadCtx* c) const {
        if (zeroed) return true;
        if (rad_memset_async(rad_buf_ptr(c, h), 0, K * K * 4, rad_stream(c)) < 0) {
            rad_step_fail(c, "calibration: zeroing a Gram accumulator failed");
            return false;
        }
        zeroed = true;
        return true;
    }
    void step(RadCtx* c, rad_buf a, int64_t T, bool live) const {
        if (!op || !live || !ensure_zeroed(c)) return;
        rows.offer_bf16(c, a, 0, T, K, K);
        RAD_ISSUE_N(c, op, T, brows(a, T), RAD_NONE, brows(h, K));
    }
    /* The rows [first, first + n) only: the routed arm issues row chunks, not whole buffers. */
    void step_rows(RadCtx* c, rad_buf a, int64_t first, int64_t n, int64_t pitch, bool live) const {
        if (!op || !live || !ensure_zeroed(c)) return;
        rows.offer_bf16(c, a, first, n, K, pitch);
        RAD_ISSUE_N(c, op, n, brow_slice(a, first, n, pitch), RAD_NONE, brows(h, K));
    }
    /* The row sample's file, written where the plugin writes this tap's Gram and under the same
     * stem (`rows.r<rank>.<stem>.bin` beside `gram.r<rank>.<stem>.bin`: the plugin calls this with
     * the stem it just gave calib_write(), once per stem when one input has several Grams, and a
     * column-split input's stem ends `.part`, so its file holds this rank's columns only). A tap
     * that kept no rows writes nothing. `last` false keeps the sample for the next stem of the same
     * input; the last write lets go of it. */
    bool write_rows(RadCtx* c, const char* dir, const char* stem, bool last = true,
                    uint32_t domain = 0) const {
        const bool ok = rows.write(dir, stem, rad_rank(c), domain);
        if (last) rows.release();
        return ok;
    }
};

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_LINEAR_H */
