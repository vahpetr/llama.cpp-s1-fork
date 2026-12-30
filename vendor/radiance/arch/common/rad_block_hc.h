/* rad_block_hc.h -- the gated residual (hyper-connection) Qwen4-Exp uses instead of a pre-norm
 * and a residual add.
 *
 * ============================== THE RESIDUAL STREAM IS `hc` TIMES AS WIDE ==============================
 *
 * hidden_size 2560 at hc_count 4 gives a 10240-wide stream, entered as four identical copies of
 * the embedding, carried through all 48 layers, and collapsed at the end by a connection with no
 * write half. Each of the 96 blocks (attention or delta net, then feed-forward) reads a 2560 mix
 * of the four streams and writes its output back into all four; both halves are data-dependent:
 *
 *     read    N      = grouped_rmsnorm(h)    one rsqrt per 2560 stream, one 10240 gain, `1 + w`
 *             g      = sigmoid(mix_up @ silu(mix_down @ N / hc))
 *             x      = mean over the four streams of g * N            -> the block's input
 *             inj[s] = 2 * sigmoid(inject_w[s] . N / hc)              -> four scalars in (0, 2)
 *     write   h[s]  += inj[s] * y                                     for each stream s
 *
 * docs/OPS.md's `hc_read` / `hc_write` rows state the same and name what a second implementation
 * must match: the mix is a mean, each gate argument has its own `/ hc`, and the write adds into
 * the unnormed stream.
 *
 * One struct declares both halves because they share weights and buffers and must pair: each
 * write consumes the `inj` of its own read.
 *
 * Cost: the arithmetic is small (2 x 10240 x 320 + 4 x 10240 = 6.6M MACs per token, about one
 * expert pair); the cost is launches, 96 connections per step. So the read emits the fp8 form of
 * `x` itself instead of a following `quant_act_fp8`, and the write could later be folded into the
 * producing block's epilogue.
 *
 * Nothing is sharded: the residual stream is replicated (spec §9), and so are these weights
 * (6.7 MB per connection at bf16, 1.3 GB over the model). Sharding the low-rank gate would add an
 * all-reduce between `mix_down` and `mix_up`, 96 more small collectives per step.
 */
#ifndef RAD_BLOCK_HC_H
#define RAD_BLOCK_HC_H

#include "rad_linear.h"

#include <vector>

namespace rad {
namespace arch {

/* Initialises the wide stream with hc identical copies of the embedding, one launch per step.
 * Separate from the embedding lookup, whose output width is n_embd. The copies diverge at the
 * first write, which uses a different gain per stream. */
struct HcEnter {
    Geom    g{};
    int64_t hc = 0;
    rad_buf x = 0, h = 0;
    rad_op  op = 0;

    int declare(RadBuilder* b, const Geom& geom, int64_t hc_, rad_buf x_, rad_buf h_) {
        g = geom; hc = hc_; x = x_; h = h_;
        if (hc <= 1 || !x || !h) return RAD_E_INVAL;
        op = rw(b, RAD_OP(b, "hc_enter",
                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                              RAD_INT("hc", hc), RAD_STR("dtype", g.dtype)),
                   RAD_NOWEIGHTS),
               {x}, {h});
        return op ? RAD_OK : RAD_E_INVAL;
    }

    void step(RadCtx* c_, int64_t T) const {
        RAD_ISSUE_N(c_, op, T, brows(x, T), brows(h, T));
    }
};

struct HyperConn {
    struct Config {
        int64_t hc      = 0;    /* streams; the reference refuses hc <= 1 and so does this */
        int64_t lowrank = 0;    /* the read gate's waist */
        /* Whether the connection has a write half. The final mixer does not: it collapses the
         * stream into the hidden state the lm_head reads. */
        int     inject  = 1;
        /* Whether the read also emits the block input's fp8 codes. Not for the final mixer, whose
         * consumer (the lm_head) reads bf16. */
        int     quant   = 1;
        /* Whether the write also performs the all-reduce of the block's output; the block then
         * skips its own on every step takes_ar() accepts. The block's partial sum is the write's
         * input buffer, so this saves a launch. */
        int     reduce  = 0;
        /* Whether the read also emits Hadamard-rotated codes of the block input, for a consumer
         * whose weight carries the rotation (MoeQ's rotated expert plane). Produced in the
         * plain codes' finisher, so requires `quant`; the consumer declares no quantiser. */
        int     rotate  = 0;
        /* Whether the plain codes are int8 (q8/s8) rather than E4M3 (q/s), for int8 trunk linears
         * (LinearQ::i8). The rotated codes take the same dtype (had_quant_act_i8g's beside int8,
         * had_quant_act_fp8's beside E4M3), so `Wire::rq` is declared to match. */
        int     codes_i8 = 0;
        /* The most rows one read is declared for, 0 for max_tok; a wider step reads in pieces
         * (read_pieces). The read's scratch is sized for its band (some 22 KiB a row at
         * Flash-Next's shape, on every lane with a scratch region), so a model that reads a wider
         * step in pieces anyway declares the band no wider than a piece. */
        int64_t read_rows = 0;
    };

    struct Wire {
        rad_buf h   = 0;    /* [max_tok, hc * n_embd]  the wide stream, updated in place */
        ActQ  x{};        /* [max_tok, n_embd]       the block input; q/s unused if !quant */
        rad_buf inj = 0;    /* [max_tok, hc]           the per-branch write gains */
        rad_buf rq  = 0;    /* [max_tok, n_embd]       the rotated codes, when `rotate` */
        rad_buf rs  = 0;    /* [max_tok, n_embd/128]   and their scales */
    };

    struct Src {
        const char* norm      = nullptr;   /* hc_norm.weight,                [hc*n_embd] */
        const char* mix_down  = nullptr;   /* input_mix_weight_down.weight,  [lowrank, hc*n_embd] */
        const char* mix_up    = nullptr;   /* input_mix_weight_up.weight,    [hc*n_embd, lowrank] */
        const char* inject_w  = nullptr;   /* block_inject_weight.weight,    [hc, hc*n_embd] */
    };

    Geom   g{};
    Config c{};
    Wire   w{};

    rad_weight w_norm = 0, w_down = 0, w_up = 0, w_inj = 0;
    /* Whether the mixing matrices are E4M3 rows with a per-group scale rather than bf16 (OPS.md's
     * `mix`), read from their encoding at declare. */
    bool       mix_e4m3 = false;
    rad_op     op_read = 0, op_write = 0;
    /* hc_write_read: the previous connection's write folded into this read (declare_wread), over
     * rows [1, wread_rows]; 0 when not declared or not served. `inj_prev` is the previous
     * connection's gains, which must not be this connection's own `inj`. */
    rad_op     op_wread = 0;
    rad_buf    inj_prev = 0;
    int64_t    wread_rows = 0;
    rad_buf    wr_[6] = { 0, 0, 0, 0, 0, 0 };
    int        n_wr_ = 0;
    /* The block input's own int8 pair is the rotated one (ActQ::q8_rot, a trunk stored rotated):
     * the read writes its rotated codes directly there and omits plain codes. */
    bool       xrot = false;
    /* The write with the all-reduce folded in; 0 when not requested or not served.
     * `op_ar_write6` is the same on the rotated 6-bit wire, declared only when a lossy payload is
     * accepted and issued on the steps ar_wire_is_exact rejects (every trunk all-reduce at a
     * prefill chunk); its payload is 2.6x smaller. */
    rad_op     op_ar_write = 0;
    rad_op     op_ar_write6 = 0;
    /* The same with the MoE gather folded in front: the block leaves its routed experts' rows
     * unsummed, and the reduction's message is their sum. Declared by declare_gather() after the
     * block, whose buffers it reads; `gather_rows` is its bound, 0 when not declared or not
     * served (see gather_taken). */
    struct GatherSrc {
        rad_buf ye = 0, ew = 0, sorted = 0, sh = 0, sg = 0;   /* sh and sg: the shared arm, or 0 */
        int64_t top_k = 0;
        int64_t rows = 0;                                      /* one pass of the block, at most */
    };
    GatherSrc  gsrc{};
    rad_op     op_ar_gather_write = 0, op_ar_gather_write6 = 0;
    int64_t    gather_rows = 0, gather_rows6 = 0;

    int64_t hn() const { return c.hc * g.n_embd; }
    /* The reducing write for this step's wire, or 0 when that wire has no fused form (then the
     * block's own collective runs before the plain write). At four ranks there is no rotated
     * form, so steps ar_exact_write_takes declines get 0. */
    rad_op ar_write(int64_t T) const {
        return ar_exact_write_takes(g, T) ? op_ar_write : op_ar_write6;
    }
    /* Whether this step's write reduces the block's output. The block asks the same of the same T
     * (ar_taken with ar_take()) before skipping its own collective. */
    bool takes_ar(int64_t T) const { return ar_write(T) != 0; }
    /* Which wires this write takes, for the block. The rotated form exists only beside the exact
     * one, so together they take every message. */
    int ar_take() const { return op_ar_write6 ? kArOutBoth : kArOutExact; }
    bool takes_gather(int64_t T) const {
        return takes_ar(T) && gather_taken(g, T, gather_rows, gather_rows6);
    }

    /* `name` is the declared prefix -- "blk.7.attn_hc" -- and `src` the checkpoint side. */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, const char* name,
                const Config& cfg, const Wire& wire, const Src& src);

    int  declare_gather(RadBuilder* b, const GatherSrc& src);
    int  declare_wread(RadBuilder* b, rad_buf inj_prev_, int64_t rows);
    /* Whether `prev`'s write can ride this connection's read of the whole step [0, T): one piece,
     * no checkpoint cut, and `prev` the connection whose gains and output this read consumes. */
    bool wread_takes(const HyperConn& prev, int64_t T, int64_t cut) const {
        return op_wread && T >= 1 && T <= wread_rows && prev.op_write && !prev.takes_ar(T)
               && prev.w.inj == inj_prev && prev.w.x.x == w.x.x && prev.w.h == w.h
               && (c.read_rows <= 0 || T <= c.read_rows) && (cut <= 0 || cut >= T);
    }
    void wread(RadCtx* c_, int64_t T) const;

    void read (RadCtx* c_, int64_t T, int64_t r0, int64_t rows) const;
    void write(RadCtx* c_, int64_t T, int64_t r0, int64_t rows) const;
    /* The read over rows [0, T), in pieces of Config::read_rows where it is set; one read
     * otherwise. The read's down product splits K by how many row tiles it is handed
     * (hc_down_kchunk in libr4d), so one read over twice the rows sums in a different order than
     * two reads over half of them; reading a wide step in pieces computes what the narrower steps
     * did. */
    void read_pieces(RadCtx* c_, int64_t T) const { read_span(c_, T, 0, T); }
    /* The same with a boundary at `cut` (a checkpoint inside the step, RadBatch::ckpt_cut): rows
     * [0, cut) are read as a chunk of `cut` rows reads them, then [cut, T) on their own; 0 is
     * none. */
    void read_pieces(RadCtx* c_, int64_t T, int64_t cut) const {
        if (cut <= 0 || cut >= T) { read_span(c_, T, 0, T); return; }
        read_span(c_, T, 0, cut);
        read_span(c_, T, cut, T);
    }
    /* Rows [a, b) in pieces of Config::read_rows from `a`; one read where they fit in one. */
    void read_span(RadCtx* c_, int64_t T, int64_t a, int64_t b) const {
        const int64_t piece = c.read_rows;
        auto one = [&](int64_t r0, int64_t n) { read(c_, T, r0, n); };
        if (piece <= 0 || b - a <= piece) { one(a, b - a); return; }
        for (int64_t r0 = a; r0 < b; r0 += piece) one(r0, b - r0 < piece ? b - r0 : piece);
    }
};

inline int HyperConn::declare(RadBuilder* b, Names& nm, const Geom& geom, const char* name,
                              const Config& cfg, const Wire& wire, const Src& src) {
    g = geom; c = cfg; w = wire;
    if (c.hc <= 1 || c.lowrank <= 0 || g.n_embd <= 0) {
        fprintf(stderr, "radiance: %s: hc = %lld, lowrank = %lld -- a gated residual needs hc > 1 "
                        "and a positive waist\n",
                name, (long long)c.hc, (long long)c.lowrank);
        return RAD_E_INVAL;
    }
    if (!src.norm || !src.mix_down || !src.mix_up) return RAD_E_INVAL;
    /* The inject weight and the `inj` buffer must both be present or both absent. */
    if (c.inject && (!src.inject_w || !w.inj)) {
        fprintf(stderr, "radiance: %s: inject is on but %s is missing\n", name,
                src.inject_w ? "the inj buffer" : "block_inject_weight");
        return RAD_E_INVAL;
    }
    if (!c.inject && (src.inject_w || w.inj)) {
        fprintf(stderr, "radiance: %s: inject is off, so neither block_inject_weight nor an inj "
                        "buffer may be passed\n", name);
        return RAD_E_INVAL;
    }
    if (c.quant && (c.codes_i8 ? (!w.x.q8 || !w.x.s8) : (!w.x.q || !w.x.s))) return RAD_E_INVAL;
    /* A trunk whose int8 linears are stored rotated reads the rotated codes alone: `x`'s int8 pair
     * is then that pair (ActQ::q8_rot), and every reader of the block input -- the trunk's
     * projections and the rotated experts -- takes it. The read derives the rotated codes in its
     * plain codes' finisher, so the plain ones still have somewhere to go: a pair of this
     * connection's own that nothing reads. */
    xrot = c.quant && c.codes_i8 && w.x.q8_rot;
    if (xrot && c.rotate) {
        fprintf(stderr, "radiance: %s: the block input's own codes are the rotated ones "
                        "(ActQ::q8_rot), so there is no second rotated pair to ask for\n", name);
        return RAD_E_INVAL;
    }
    if (c.rotate && (!c.quant || !w.rq || !w.rs)) {
        fprintf(stderr, "radiance: %s: the rotated codes need the plain ones (quant) and the "
                        "rq/rs pair on the wire\n", name);
        return RAD_E_INVAL;
    }
    if (!w.h || !w.x.x) return RAD_E_INVAL;

    const int64_t HN = hn();

    /* Maps first: weight encodings are looked up through them. */
    const char* nn = nm.f("%s_norm.weight", name);
    const char* dn = nm.f("%s_down.weight", name);
    const char* un = nm.f("%s_up.weight", name);
    const char* in = nm.f("%s_inject.weight", name);
    RAD_ARCH_TRY(map_copy(b, nn, src.norm));
    RAD_ARCH_TRY(map_copy(b, dn, src.mix_down));
    RAD_ARCH_TRY(map_copy(b, un, src.mix_up));
    if (c.inject) RAD_ARCH_TRY(map_copy(b, in, src.inject_w));

    /* The mixing matrices are bf16 or E4M3 rows with a per-group scale (lowrank 320 is 2.5 scale
     * blocks, so 128x128 tiles do not fit). Each is declared over all its planes at the codes'
     * dtype; both must share one format for the read kernel. */
    uint32_t mdt = weight_codes_dtype(b, dn, RAD_BF16);
    if (weight_codes_dtype(b, un, RAD_BF16) != mdt || (mdt != RAD_BF16 && mdt != RAD_F8E4M3)) {
        fprintf(stderr, "radiance: %s: the mixing matrices are %s and %s; a connection reads both "
                        "as bf16 or both as E4M3 rows\n", name,
                rad_dtype_name(mdt), rad_dtype_name(weight_codes_dtype(b, un, RAD_BF16)));
        return RAD_E_DTYPE;
    }
    /* Optional load-time BF16 -> E4M3 quantisation of the HC mixing matrices: halves the
     * 640 MiB/step HC weight stream (to 320 MiB/step) and unlocks WMMA Form G + Kernel B3. */
    static const bool hc_quant_e4m3 = [] {
        const char* e = std::getenv("RADIANCE_HC_QUANT_E4M3");
        return e && e[0] == '1' && !e[1];
    }();
    if (hc_quant_e4m3 && mdt == RAD_BF16 && c.hc >= 2 && c.hc <= 4
        && (g.n_embd % 512) == 0 && (c.lowrank % 64) == 0 && c.lowrank <= 512) {
        mdt = RAD_F8E4M3;
    }
    mix_e4m3 = mdt == RAD_F8E4M3;

    /* F32 like every norm gain in this tree. */
    w_norm = decl_w(b, nn, RAD_F32, {HN}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    w_down = decl_w(b, dn, mdt, {c.lowrank, HN}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                    grp_model());
    w_up   = decl_w(b, un, mdt, {HN, c.lowrank}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                    grp_model());
    if (c.inject)
        w_inj = decl_w(b, in, RAD_BF16, {c.hc, HN}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                       grp_model());
    if (!w_norm || !w_down || !w_up || (c.inject && !w_inj)) return RAD_E_INVAL;

    /* `inject` and `group` are declared as 0 when off, not omitted: kernel rows constrain them, and
     * an absent key fails every constraint.
     *
     * RAD_WEIGHTS expands to two arguments, so the weight list is built as an array. A missing
     * inject weight shortens the list; a zero weight handle would be a declaration failure. */
    const rad_weight wts[4] = { w_norm, w_down, w_up, w_inj };
    const int n_wts = c.inject ? 4 : 3;

    /* Outputs are x, inj?, codes?, scales?, rotated pair?. The write set is positional with
     * optional outputs at the tail, so an absent one shortens the list. */
    rad_buf wr[6] = { w.x.x, 0, 0, 0, 0, 0 };
    int n_wr = 1;
    if (c.inject) wr[n_wr++] = w.inj;
    if (xrot) {
        if (w.x.g8 != RAD_SCALE_GROUP) return RAD_E_INVAL;
        wr[n_wr++] = w.x.q8; wr[n_wr++] = w.x.s8;
    } else {
        if (c.quant)  {
            if (c.codes_i8 && w.x.g8 != RAD_SCALE_GROUP) return RAD_E_INVAL;
            wr[n_wr++] = c.codes_i8 ? w.x.q8 : w.x.q; wr[n_wr++] = c.codes_i8 ? w.x.s8 : w.x.s;
        }
        if (c.rotate) { wr[n_wr++] = w.rq;  wr[n_wr++] = w.rs; }
    }

    std::vector<RadParam> rp = {
        RAD_RANGE("M", 1, c.read_rows > 0 && c.read_rows < g.max_tok ? c.read_rows : g.max_tok),
        RAD_INT("n", g.n_embd),
        RAD_INT("hc", c.hc), RAD_INT("lowrank", c.lowrank),
        RAD_F64("eps", g.eps), RAD_STR("dtype", g.dtype),
        RAD_F64("wadd", g.wadd), RAD_INT("inject", c.inject ? 1 : 0),
        RAD_INT("group", c.quant ? RAD_SCALE_GROUP : 0),
        RAD_INT("rotate", (c.rotate || xrot) ? 1 : 0),
        RAD_STR("mix", mix_e4m3 ? "e4m3" : "bf16"),
    };
    if (rad_deterministic_on()) rp.push_back(RAD_INT("det", 1));
    op_read = rad_decl_op(b, "hc_read", rp.data(), (int)rp.size(), wts, n_wts);
    if (!op_read) return RAD_E_INVAL;
    {
        const rad_buf rd[1] = { w.h };
        rad_op_reads (b, op_read, rd, 1);
        rad_op_writes(b, op_read, wr, n_wr);
    }
    for (int i = 0; i < 6; ++i) wr_[i] = wr[i];
    n_wr_ = n_wr;

    if (c.inject) {
        op_write = rw(b, RAD_OP(b, "hc_write",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                    RAD_INT("hc", c.hc), RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                     {w.x.x, w.inj, w.h}, {w.h});
        if (!op_write) return RAD_E_INVAL;
        /* An unresolved handle is 0, not an error: without the fused kernel the pair runs and
         * takes_ar() always answers no. At four ranks only the exact form exists, declared over the
         * decode and verify rows. `wire` 0 is stated, not omitted, because rows constrain it. */
        /* A library set none of whose rows is the fused write (Vega 20's, RDNA2's: libv20 or
         * libr2d with libgeneric) does not know the op's name at all, which declare refuses as a
         * misspelling rather than leaving the handle 0, so ask first. */
        const int64_t ar_rows = ar_exact_write_rows(g);
        if (c.reduce && ar_rows >= 1 && rad_op_declared(b, "ar_hc_write"))
            op_ar_write = rw(b, RAD_OP_OPT(b, "ar_hc_write",
                                RAD_PARAMS(RAD_RANGE("M", 1, ar_rows), RAD_INT("n", g.n_embd),
                                           RAD_INT("hc", c.hc), RAD_INT("world_size", g.world),
                                           RAD_STR("dtype", g.dtype), RAD_INT("wire", 0)),
                                RAD_NOWEIGHTS),
                             {w.x.x, w.inj, w.h}, {w.x.x, w.h});
        /* The rotated form at two ranks only: there is no four-rank form on that wire
         * (docs/OPS.md), and an unresolvable op would be reported at startup as an unservable
         * band. */
        if (op_ar_write && !g.wire_exact && g.world == 2)
            op_ar_write6 = rw(b, RAD_OP_OPT(b, "ar_hc_write",
                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                            RAD_INT("hc", c.hc), RAD_INT("world_size", g.world),
                                            RAD_STR("dtype", g.dtype), RAD_INT("wire", 6)),
                                 RAD_NOWEIGHTS),
                              {w.x.x, w.inj, w.h}, {w.x.x, w.h});
    }
    return RAD_OK;
}

inline int HyperConn::declare_gather(RadBuilder* b, const GatherSrc& src) {
    if (!op_ar_write || src.top_k <= 0 || !src.ye || !src.ew || !src.sorted) return RAD_OK;
    /* Two, four or six ranks. At four and six only the exact form exists (op_ar_write6 is 0).
     * Other widths keep the block's own gather and both bounds stay 0. */
    if (g.world != 2 && g.world != 4 && g.world != 6) return RAD_OK;
    if (!rad_op_declared(b, "ar_gather_hc_write")) return RAD_OK;   /* as ar_hc_write, above */
    const bool shared = src.sh && src.sg;
    gsrc = src;
    /* Up to one pass's rows, capped at the write's own bound (ar_exact_write_rows): prefill chunks
     * at two ranks, decode and verify steps at four. The kernel reads its slots from an LDS table
     * at decode and from an inverse table at a chunk. */
    int64_t rows = src.rows;
    const int64_t ar_rows = ar_exact_write_rows(g);
    if (rows > ar_rows) rows = ar_rows;
    if (rows < 1) return RAD_OK;
    const rad_buf rd[8] = { src.ye, src.ew, src.sorted, w.x.x, w.inj, w.h, src.sh, src.sg };
    const rad_buf wr[2] = { w.x.x, w.h };
    /* One op per wire, the rotated form only beside the rotated write. An unresolved handle is 0:
     * the block keeps its gather and that wire's bound stays 0. */
    op_ar_gather_write = RAD_OP_OPT(b, "ar_gather_hc_write",
                                RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                           RAD_INT("hc", c.hc), RAD_INT("top_k", src.top_k),
                                           RAD_INT("world_size", g.world),
                                           RAD_STR("dtype", g.dtype),
                                           RAD_STR("act", shared ? "sigmoid" : "none"),
                                           RAD_INT("wire", 0)),
                                RAD_NOWEIGHTS);
    if (op_ar_gather_write) {
        RAD_ARCH_TRY(rad_op_reads (b, op_ar_gather_write, rd, shared ? 8 : 6));
        RAD_ARCH_TRY(rad_op_writes(b, op_ar_gather_write, wr, 2));
        gather_rows = rows;
    }
    if (op_ar_write6) {
        op_ar_gather_write6 = RAD_OP_OPT(b, "ar_gather_hc_write",
                                     RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                                RAD_INT("hc", c.hc), RAD_INT("top_k", src.top_k),
                                                RAD_INT("world_size", g.world),
                                                RAD_STR("dtype", g.dtype),
                                                RAD_STR("act", shared ? "sigmoid" : "none"),
                                                RAD_INT("wire", 6)),
                                     RAD_NOWEIGHTS);
        if (op_ar_gather_write6) {
            RAD_ARCH_TRY(rad_op_reads (b, op_ar_gather_write6, rd, shared ? 8 : 6));
            RAD_ARCH_TRY(rad_op_writes(b, op_ar_gather_write6, wr, 2));
            gather_rows6 = rows;
        }
    }
    return RAD_OK;
}

/* Declared right after this connection's read, so the previous connection's gains stay live up to
 * it in declaration order. A connection without a write half, an undeclared op (e.g. backends
 * without hc_write_read), or an unresolved op leaves op_wread 0 and the pair runs unfused. */
inline int HyperConn::declare_wread(RadBuilder* b, rad_buf inj_prev_, int64_t rows) {
    if (!c.inject || !inj_prev_ || inj_prev_ == w.inj || rows < 1) return RAD_OK;
    if (!rad_op_declared(b, "hc_write_read")) return RAD_OK;
    if (rows > g.max_tok) rows = g.max_tok;
    if (c.read_rows > 0 && rows > c.read_rows) rows = c.read_rows;
    const rad_weight wts[4] = { w_norm, w_down, w_up, w_inj };
    std::vector<RadParam> wrp = {
        RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
        RAD_INT("hc", c.hc), RAD_INT("lowrank", c.lowrank),
        RAD_F64("eps", g.eps), RAD_STR("dtype", g.dtype),
        RAD_F64("wadd", g.wadd), RAD_INT("inject", 1),
        RAD_INT("group", c.quant ? RAD_SCALE_GROUP : 0),
        RAD_INT("rotate", (c.rotate || xrot) ? 1 : 0),
        RAD_STR("mix", mix_e4m3 ? "e4m3" : "bf16"),
    };
    if (rad_deterministic_on()) wrp.push_back(RAD_INT("det", 1));
    op_wread = rad_decl_op_optional(b, "hc_write_read", wrp.data(), (int)wrp.size(), wts, 4);
    if (!op_wread) return RAD_OK;
    const rad_buf rd[3] = { w.h, w.x.x, inj_prev_ };
    rad_buf wr[7];
    for (int i = 0; i < n_wr_; ++i) wr[i] = wr_[i];
    wr[n_wr_] = w.h;
    RAD_ARCH_TRY(rad_op_reads (b, op_wread, rd, 3));
    RAD_ARCH_TRY(rad_op_writes(b, op_wread, wr, n_wr_ + 1));
    inj_prev   = inj_prev_;
    wread_rows = rows;
    return RAD_OK;
}

/* The previous connection's write and this read over rows [0, T) in one op; `x` holds the previous
 * block's output on entry (the buffer both connections share). */
inline void HyperConn::wread(RadCtx* c_, int64_t T) const {
    const int64_t HN = hn();
    RAD_ISSUE_N(c_, op_wread, T,
                brow_slice(w.h, 0, T, HN), RAD_W(w_norm), RAD_W(w_down), RAD_W(w_up),
                RAD_W(w_inj),
                brow_slice(w.x.x, 0, T, g.n_embd),
                brow_slice(w.inj, 0, T, c.hc),
                (c.quant && !xrot) ? brow_slice(c.codes_i8 ? w.x.q8 : w.x.q, 0, T,
                                                g.n_embd) : RAD_NONE,
                (c.quant && !xrot) ? brow_slice(c.codes_i8 ? w.x.s8 : w.x.s, 0, T,
                                                scale_groups(g.n_embd)) : RAD_NONE,
                (c.rotate || xrot) ? brow_slice(xrot ? w.x.q8 : w.rq, 0, T, g.n_embd)
                                   : RAD_NONE,
                (c.rotate || xrot) ? brow_slice(xrot ? w.x.s8 : w.rs, 0, T,
                                                scale_groups(g.n_embd)) : RAD_NONE,
                brow_slice(inj_prev, 0, T, c.hc));
}

inline void HyperConn::read(RadCtx* c_, int64_t T, int64_t r0, int64_t rows) const {
    (void)T;
    const int64_t HN = hn();
    RAD_ISSUE_N(c_, op_read, rows,
                brow_slice(w.h, r0, rows, HN), RAD_W(w_norm), RAD_W(w_down), RAD_W(w_up),
                c.inject ? RAD_W(w_inj) : RAD_NONE,
                brow_slice(w.x.x, r0, rows, g.n_embd),
                c.inject ? brow_slice(w.inj, r0, rows, c.hc) : RAD_NONE,
                (c.quant && !xrot) ? brow_slice(c.codes_i8 ? w.x.q8 : w.x.q, r0, rows,
                                                g.n_embd) : RAD_NONE,
                (c.quant && !xrot) ? brow_slice(c.codes_i8 ? w.x.s8 : w.x.s, r0, rows,
                                                scale_groups(g.n_embd)) : RAD_NONE,
                (c.rotate || xrot) ? brow_slice(xrot ? w.x.q8 : w.rq, r0, rows, g.n_embd)
                                   : RAD_NONE,
                (c.rotate || xrot) ? brow_slice(xrot ? w.x.s8 : w.rs, r0, rows,
                                                scale_groups(g.n_embd)) : RAD_NONE);
}

/* ================================================================== control-vector steering
 *
 * Project / Add steering (`hc_project`) and CAST v3 sequence-latched + per-token gated steering
 * (`HcCastRoute`, `HcCastAdd`, `HcTokenGate*`, `HcCastTgateAdd`) are unified under `HcProject` so
 * every architecture plugin supporting `RadArchProbe::control_vector_ok` dispatches all modes
 * through one declaration and step site. */

/* Sequence-latched CAST router (run once per step at `cv->cast_router_layer`).
 * Reads `h` on rows where `(on[r] & 0xF) == 1` (last prefill token), computes centered-normalized
 * linear scores against `cv->cast_router` (mu, W, bias), optionally checks OOD distance, and
 * latches `cast_seq_route[slot]` (plus optional `cast_route_trace`) on device. */
struct HcCastRoute {
    rad_op       op = 0;
    const float* rtbl = nullptr;
    int32_t*     seq_route = nullptr;
    const float* ood_basis = nullptr;
    const float* ood_whiten = nullptr;
    float*       route_trace = nullptr;
    rad_buf      on = 0;
    rad_buf      h = 0;
    int64_t      n = 0, hc = 0, n_routes = 0, max_slots = 0, rtbl_elems = 0;
    int64_t      ood_rank = 0;

    int declare(RadBuilder* b, const char* name, const Geom& g, int64_t layer,
                const RadControlVector* cv, rad_buf mask, rad_buf stream, int64_t hc_streams) {
        if (!b || !mask || !stream || !cv || cv->mode != RAD_CVEC_MODE_CAST) return RAD_OK;
        if (cv->cast_n_routes <= 0 || !cv->cast_router || !cv->cast_seq_route ||
            layer != cv->cast_router_layer)
            return RAD_OK;
        if (cv->cast_n_experts > 0 && cv->rank != hc_streams * cv->cast_n_experts) {
            fprintf(stderr, "radiance: %s: CAST router expects hc=%lld (rank=%lld, n_experts=%lld), "
                            "model has hc=%lld\n",
                    name, (long long) (cv->rank / cv->cast_n_experts), (long long) cv->rank,
                    (long long) cv->cast_n_experts, (long long) hc_streams);
            return RAD_E_INVAL;
        }
        n           = g.n_embd;
        hc          = hc_streams;
        n_routes    = cv->cast_n_routes;
        max_slots   = cv->cast_max_slots;
        rtbl_elems  = (1 + n_routes) * hc * n + n_routes;
        rtbl        = cv->cast_router;
        seq_route   = cv->cast_seq_route;
        ood_basis   = cv->cast_ood_basis;
        ood_whiten  = cv->cast_ood_whiten;
        route_trace = cv->cast_route_trace;
        ood_rank    = (ood_basis && cv->cast_ood_rank > 0) ? cv->cast_ood_rank : 0;
        on          = mask;
        h           = stream;

        std::vector<RadParam> params = {
            RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_routes", n_routes), RAD_INT("max_slots", max_slots),
            RAD_F64("min_margin", (double) cv->cast_min_margin),
            RAD_STR("dtype", g.dtype)
        };
        if (ood_rank > 0 || ood_whiten || cv->cast_ood_max_dist > 0.0f) {
            const int64_t ood_norm = (cv->cast_ood_whiten_mode == 2) ? 0 : 1;
            params.push_back(RAD_INT("ood_rank", ood_rank));
            params.push_back(RAD_F64("ood_max_dist",
                                     cv->cast_ood_max_dist > 0.0f ? (double) cv->cast_ood_max_dist : -1.0));
            params.push_back(RAD_INT("ood_norm", ood_norm));
        }

        op = rw(b, rad_decl_op(b, "hc_cast_route", params.data(), (int) params.size(),
                               nullptr, 0),
                {h, mask}, {});
        if (!op) {
            fprintf(stderr, "radiance: %s: hc_cast_route resolves to no kernel\n", name);
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    void step(RadCtx* c_, const RadBatch* batch, int64_t r0, int64_t rows) const {
        if (!op || !batch || !(batch->control_vector & 5)) return;
        RAD_ISSUE_N(c_, op, rows,
                    brow_slice(h, r0, rows, hc * n),
                    praw(rtbl, RAD_F32, rtbl_elems),
                    praw((const int32_t*) rad_buf_ptr(c_, on) + r0, RAD_I32, rows),
                    praw(seq_route, RAD_I32, max_slots),
                    ood_basis ? praw(ood_basis, RAD_F32, ood_rank * hc * n) : RAD_NONE,
                    ood_whiten ? praw(ood_whiten, RAD_F32, hc * n) : RAD_NONE,
                    route_trace ? praw(route_trace, RAD_F32, max_slots * 6) : RAD_NONE);
    }
};

/* Sequence-latched CAST steering: looks up `route = seq_route[slot]` and
 * `expert = rmap[route * 3 + (phase - 2)]`, and steers `h` (additive, norm-preserving,
 * clamped norm-preserving, or geodesic cosine clamp via optional `ecfg`). */
struct HcCastAdd {
    rad_op         op = 0;
    const float*   dir = nullptr;
    const int32_t* rmap = nullptr;
    const int32_t* seq_route = nullptr;
    const float*   ecfg = nullptr;
    rad_buf        on = 0;
    rad_buf        h = 0;
    int64_t        n = 0, hc = 0, n_routes = 0, n_experts = 0, max_slots = 0;

    static bool eligible(const Geom& g, int64_t layer, const RadControlVector* cv) {
        if (!cv || cv->mode != RAD_CVEC_MODE_CAST) return false;
        if (cv->cast_n_routes <= 0 || cv->cast_n_experts <= 0 || !cv->dir ||
            !cv->cast_rmap || !cv->cast_seq_route)
            return false;
        if (layer <= 0 || layer >= cv->n_layers || layer >= g.n_layer) return false;
        const float scale = cv->scales ? cv->scales[(size_t) layer] : 0.0f;
        return scale != 0.0f;
    }

    int declare(RadBuilder* b, const char* name, const Geom& g, int64_t layer,
                const RadControlVector* cv, rad_buf mask, rad_buf stream, int64_t hc_streams) {
        if (!b || !mask || !stream || !eligible(g, layer, cv)) return RAD_OK;
        if (cv->rank != hc_streams * cv->cast_n_experts) {
            fprintf(stderr, "radiance: %s: CAST steering rank=%lld does not match hc=%lld * n_experts=%lld\n",
                    name, (long long) cv->rank, (long long) hc_streams, (long long) cv->cast_n_experts);
            return RAD_E_INVAL;
        }
        const float scale = cv->scales[(size_t) layer];

        n         = g.n_embd;
        hc        = hc_streams;
        n_routes  = cv->cast_n_routes;
        n_experts = cv->cast_n_experts;
        max_slots = cv->cast_max_slots;
        dir       = cv->dir + (size_t) (layer * cv->rank) * (size_t) n;
        rmap      = cv->cast_rmap;
        seq_route = cv->cast_seq_route;
        ecfg      = cv->cast_expert_target
                        ? (cv->cast_expert_target + (size_t) (layer * n_experts * 4))
                        : nullptr;
        on        = mask;
        h         = stream;

        op = rw(b, RAD_OP(b, "hc_cast_add",
                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", n), RAD_INT("hc", hc),
                              RAD_INT("n_routes", n_routes), RAD_INT("n_experts", n_experts),
                              RAD_INT("max_slots", max_slots),
                              RAD_F64("scale", (double) scale), RAD_STR("dtype", g.dtype)),
                   RAD_NOWEIGHTS),
               {h, mask}, {h});
        if (!op) {
            fprintf(stderr, "radiance: %s: hc_cast_add resolves to no kernel\n", name);
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    void step(RadCtx* c_, const RadBatch* batch, int64_t r0, int64_t rows) const {
        if (!op || !batch || !(batch->control_vector & 3)) return;
        RAD_ISSUE_N(c_, op, rows,
                    brow_slice(h, r0, rows, hc * n),
                    praw(dir, RAD_F32, n_experts * hc * n),
                    praw((const int32_t*) rad_buf_ptr(c_, on) + r0, RAD_I32, rows),
                    praw(seq_route, RAD_I32, max_slots),
                    praw(rmap, RAD_I32, n_routes * 3),
                    ecfg ? praw(ecfg, RAD_F32, n_experts * 4) : RAD_NONE);
    }
};

/* Per-token soft-ramp multi-gate evaluator (emitted at each distinct `gate_layer` before steering). */
struct HcTokenGateEval {
    rad_op       op = 0;
    const float* gtbl = nullptr;
    const float* gcfg = nullptr;
    rad_buf      on = 0;
    rad_buf      h = 0;
    rad_buf      row_gates = 0;
    int64_t      n = 0, hc = 0, n_gates = 0, gtbl_elems = 0;

    bool active() const { return op != 0; }

    static rad_buf declare_row_gates(RadBuilder* b, const char* name, const Geom& g,
                                     const RadControlVector* cv) {
        if (!b || g.n_embd <= 0 || g.max_tok <= 0) return 0;
        if (!cv || cv->tgate_n_gates <= 0 || !cv->tgate_tbl || !cv->tgate_cfg || !cv->tgate_dir)
            return 0;
        if (cv->n_embd != g.n_embd) return 0;
        RadBufDecl d{};
        d.dtype    = RAD_F32;
        d.rank     = 2;
        d.shape[0] = g.max_tok;
        d.shape[1] = cv->tgate_n_gates;
        d.kind     = RAD_BUF_TRANSIENT;
        d.domain   = RAD_DOMAIN_DEVICE;
        return rad_decl_buffer(b, name, &d);
    }

    static int32_t eval_mask_for_layer(const RadControlVector* cv, int64_t layer) {
        if (!cv || cv->tgate_n_gates <= 0) return 0;
        const int64_t ng = cv->tgate_n_gates;
        if (cv->tgate_gate_layers[0] > 0) {
            int32_t mask = 0;
            for (int64_t g = 0; g < ng && g < RAD_CONTROL_VECTOR_MAX_TOKEN_GATES; ++g) {
                const int32_t gl = cv->tgate_gate_layers[g] > 0
                                       ? cv->tgate_gate_layers[g]
                                       : (int32_t) cv->tgate_gate_layer;
                if (gl == layer) mask |= (1 << g);
            }
            return mask;
        }
        return (layer == cv->tgate_gate_layer) ? ((1 << ng) - 1) : 0;
    }

    int declare(RadBuilder* b, const char* name, const Geom& g, int64_t layer,
                const RadControlVector* cv, rad_buf mask, rad_buf stream, rad_buf rg_buf,
                int64_t hc_streams) {
        if (!b || !mask || !stream || !rg_buf || !cv || cv->tgate_n_gates <= 0) return RAD_OK;
        if (!cv->tgate_tbl || !cv->tgate_cfg) return RAD_OK;
        const int32_t eval_mask = eval_mask_for_layer(cv, layer);
        if (eval_mask == 0) return RAD_OK;
        if (hc_streams < 1 || cv->tgate_n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES)
            return RAD_E_INVAL;
        n          = g.n_embd;
        hc         = hc_streams;
        n_gates    = cv->tgate_n_gates;
        gtbl_elems = 2 * n_gates * hc * n;
        gtbl       = cv->tgate_tbl;
        gcfg       = cv->tgate_cfg;
        on         = mask;
        h          = stream;
        row_gates  = rg_buf;

        std::vector<RadParam> params = {
            RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_gates", n_gates), RAD_STR("dtype", g.dtype)
        };
        const int32_t all_mask = (1 << n_gates) - 1;
        if (eval_mask != all_mask) params.push_back(RAD_INT("eval_mask", eval_mask));
        if (cv->tgate_has_pid != 0) params.push_back(RAD_INT("raw_mode", 1));

        op = rw(b, rad_decl_op(b, "hc_token_gate_eval", params.data(), (int) params.size(),
                               nullptr, 0),
                {h, mask}, {row_gates});
        if (!op) {
            fprintf(stderr, "radiance: %s: hc_token_gate_eval resolves to no kernel\n", name);
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    void step(RadCtx* c_, const RadBatch* batch, int64_t r0, int64_t rows) const {
        if (!op || !batch || !(batch->control_vector & 3)) return;
        RAD_ISSUE_N(c_, op, rows,
                    brow_slice(h, r0, rows, hc * n),
                    praw(gtbl, RAD_F32, gtbl_elems),
                    praw(gcfg, RAD_F32, n_gates * 5),
                    praw((const int32_t*) rad_buf_ptr(c_, on) + r0, RAD_I32, rows),
                    brow_slice(row_gates, r0, rows, n_gates));
    }
};

/* Rollback-exact device-side rolling-window leaky-PID post-processor for `hc_token_gate_eval`. */
struct HcTokenGatePid {
    rad_op       op = 0;
    const float* pid_cfg = nullptr;
    const float* gcfg = nullptr;
    float*       pid_state = nullptr;
    rad_buf      on = 0;
    rad_buf      row_gates = 0;
    int64_t      n_gates = 0, max_slots = 0, pid_hist = RAD_CONTROL_VECTOR_PID_HIST;

    bool active() const { return op != 0; }

    int declare(RadBuilder* b, const char* name, const Geom& g, int64_t layer,
                const RadControlVector* cv, rad_buf mask, rad_buf rg_buf) {
        if (!b || !mask || !rg_buf || !cv || cv->tgate_n_gates <= 0) return RAD_OK;
        if (cv->tgate_has_pid == 0 || !cv->tgate_pid_cfg || !cv->tgate_pid_state || !cv->tgate_cfg)
            return RAD_OK;
        const int32_t eval_mask = HcTokenGateEval::eval_mask_for_layer(cv, layer);
        if (eval_mask == 0) return RAD_OK;
        n_gates   = cv->tgate_n_gates;
        max_slots = cv->cast_max_slots > 0 ? cv->cast_max_slots : 256;
        pid_hist  = RAD_CONTROL_VECTOR_PID_HIST;
        pid_cfg   = cv->tgate_pid_cfg;
        gcfg      = cv->tgate_cfg;
        pid_state = cv->tgate_pid_state;
        on        = mask;
        row_gates = rg_buf;

        std::vector<RadParam> params = {
            RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_gates", n_gates),
            RAD_INT("max_slots", max_slots), RAD_INT("pid_hist", pid_hist)
        };
        const int32_t all_mask = (1 << n_gates) - 1;
        if (eval_mask != all_mask) params.push_back(RAD_INT("eval_mask", eval_mask));

        op = rw(b, rad_decl_op(b, "hc_token_gate_pid", params.data(), (int) params.size(),
                               nullptr, 0),
                {row_gates, mask}, {row_gates});
        if (!op) {
            fprintf(stderr, "radiance: %s: hc_token_gate_pid resolves to no kernel\n", name);
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    void step(RadCtx* c_, const RadBatch* batch, int64_t r0, int64_t rows) const {
        if (!op || !batch || !(batch->control_vector & 3)) return;
        RAD_ISSUE_N(c_, op, rows,
                    brow_slice(row_gates, r0, rows, n_gates),
                    praw(pid_cfg, RAD_F32, n_gates * 5),
                    praw(gcfg, RAD_F32, n_gates * 5),
                    praw((const int32_t*) rad_buf_ptr(c_, on) + r0, RAD_I32, rows),
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                    batch->num_accepted ? praw(batch->num_accepted, RAD_I32, batch->n_seq) : RAD_NONE,
                    praw(pid_state, RAD_F32, max_slots * n_gates * pid_hist * 2));
    }
};

/* Per-token multi-gate steering on each layer in the union of gate layer ranges. */
struct HcTokenGateAdd {
    rad_op       op = 0;
    const float* dir = nullptr;
    const float* gsteer = nullptr;
    rad_buf      row_gates = 0;
    rad_buf      h = 0;
    int64_t      n = 0, hc = 0, n_gates = 0;

    bool active() const { return op != 0; }

    static int32_t gate_mask_for_layer(const RadControlVector* cv, int64_t layer) {
        if (!cv || cv->tgate_n_gates <= 0) return 0;
        const int64_t ng = cv->tgate_n_gates;
        if (cv->tgate_gate_last[0] > 0) {
            int32_t mask = 0;
            for (int64_t g = 0; g < ng && g < RAD_CONTROL_VECTOR_MAX_TOKEN_GATES; ++g) {
                const int32_t gf = cv->tgate_gate_first[g] > 0
                                       ? cv->tgate_gate_first[g] : (int32_t) cv->tgate_first;
                const int32_t gl = cv->tgate_gate_last[g] > 0
                                       ? cv->tgate_gate_last[g] : (int32_t) cv->tgate_last;
                if (layer >= gf && layer <= gl) mask |= (1 << g);
            }
            return mask;
        }
        return (layer >= cv->tgate_first && layer <= cv->tgate_last) ? ((1 << ng) - 1) : 0;
    }

    static bool eligible(const Geom& g, int64_t layer, const RadControlVector* cv) {
        if (!cv || cv->tgate_n_gates <= 0 || !cv->tgate_dir || layer <= 0 || layer >= g.n_layer)
            return false;
        if (layer < cv->tgate_first || layer > cv->tgate_last || cv->tgate_scale == 0.0f)
            return false;
        return gate_mask_for_layer(cv, layer) != 0;
    }

    int declare(RadBuilder* b, const char* name, const Geom& g, int64_t layer,
                const RadControlVector* cv, rad_buf stream, rad_buf rg_buf, int64_t hc_streams) {
        if (!b || !stream || !rg_buf || !eligible(g, layer, cv)) return RAD_OK;
        const int32_t gate_mask = gate_mask_for_layer(cv, layer);
        if (hc_streams < 1 || cv->tgate_n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES)
            return RAD_E_INVAL;

        n         = g.n_embd;
        hc        = hc_streams;
        n_gates   = cv->tgate_n_gates;
        dir       = cv->tgate_dir + (size_t) ((layer - cv->tgate_first) * n_gates * hc) * (size_t) n;
        gsteer    = cv->tgate_target ? (cv->tgate_target + (size_t) (layer * n_gates * 4)) : nullptr;
        row_gates = rg_buf;
        h         = stream;

        std::vector<RadParam> params = {
            RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_gates", n_gates), RAD_F64("scale", (double) cv->tgate_scale),
            RAD_STR("dtype", g.dtype)
        };
        const int32_t all_mask = (1 << n_gates) - 1;
        if (gate_mask != all_mask) params.push_back(RAD_INT("gate_mask", gate_mask));

        op = rw(b, rad_decl_op(b, "hc_token_gate_add", params.data(), (int) params.size(),
                               nullptr, 0),
                {h, row_gates}, {h});
        if (!op) {
            fprintf(stderr, "radiance: %s: hc_token_gate_add resolves to no kernel\n", name);
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    void step(RadCtx* c_, const RadBatch* batch, int64_t r0, int64_t rows) const {
        if (!op || !batch || !(batch->control_vector & 3)) return;
        RAD_ISSUE_N(c_, op, rows,
                    brow_slice(h, r0, rows, hc * n),
                    praw(dir, RAD_F32, n_gates * hc * n),
                    brow_slice(row_gates, r0, rows, n_gates),
                    gsteer ? praw(gsteer, RAD_F32, n_gates * 4) : RAD_NONE);
    }
};

/* Fused CAST sequence-latched + per-token multi-gate steering on shared layers. */
struct HcCastTgateAdd {
    rad_op         op = 0;
    const float*   dir = nullptr;
    const int32_t* rmap = nullptr;
    const int32_t* seq_route = nullptr;
    const float*   ecfg = nullptr;
    const float*   tdir = nullptr;
    const float*   gsteer = nullptr;
    rad_buf        on = 0;
    rad_buf        row_gates = 0;
    rad_buf        h = 0;
    int64_t        n = 0, hc = 0, n_routes = 0, n_experts = 0, max_slots = 0, n_gates = 0;

    int declare(RadBuilder* b, const char* name, const Geom& g, int64_t layer,
                const RadControlVector* cv, rad_buf mask, rad_buf stream, rad_buf rg_buf,
                int64_t hc_streams) {
        if (!b || !mask || !stream || !rg_buf) return RAD_OK;
        if (!HcCastAdd::eligible(g, layer, cv) || !HcTokenGateAdd::eligible(g, layer, cv))
            return RAD_OK;
        const int32_t gate_mask = HcTokenGateAdd::gate_mask_for_layer(cv, layer);
        if (hc_streams < 1 || cv->tgate_n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES)
            return RAD_E_INVAL;
        if (cv->rank != hc_streams * cv->cast_n_experts) {
            fprintf(stderr, "radiance: %s: CAST steering rank=%lld does not match hc=%lld * n_experts=%lld\n",
                    name, (long long) cv->rank, (long long) hc_streams, (long long) cv->cast_n_experts);
            return RAD_E_INVAL;
        }

        n         = g.n_embd;
        hc        = hc_streams;
        n_routes  = cv->cast_n_routes;
        n_experts = cv->cast_n_experts;
        max_slots = cv->cast_max_slots;
        n_gates   = cv->tgate_n_gates;
        dir       = cv->dir + (size_t) (layer * cv->rank) * (size_t) n;
        rmap      = cv->cast_rmap;
        seq_route = cv->cast_seq_route;
        ecfg      = cv->cast_expert_target
                        ? (cv->cast_expert_target + (size_t) (layer * n_experts * 4))
                        : nullptr;
        tdir      = cv->tgate_dir + (size_t) ((layer - cv->tgate_first) * n_gates * hc) * (size_t) n;
        gsteer    = cv->tgate_target ? (cv->tgate_target + (size_t) (layer * n_gates * 4)) : nullptr;
        on        = mask;
        row_gates = rg_buf;
        h         = stream;

        std::vector<RadParam> params = {
            RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_routes", n_routes), RAD_INT("n_experts", n_experts),
            RAD_INT("max_slots", max_slots), RAD_INT("n_gates", n_gates),
            RAD_F64("scale", (double) cv->scales[(size_t) layer]),
            RAD_F64("tscale", (double) cv->tgate_scale),
            RAD_STR("dtype", g.dtype)
        };
        const int32_t all_mask = (1 << n_gates) - 1;
        if (gate_mask != all_mask) params.push_back(RAD_INT("gate_mask", gate_mask));

        op = rw(b, rad_decl_op(b, "hc_cast_tgate_add", params.data(), (int) params.size(),
                               nullptr, 0),
                {h, mask, row_gates}, {h});
        if (!op) {
            fprintf(stderr, "radiance: %s: hc_cast_tgate_add resolves to no kernel\n", name);
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    void step(RadCtx* c_, const RadBatch* batch, int64_t r0, int64_t rows) const {
        if (!op || !batch || !(batch->control_vector & 3)) return;
        RAD_ISSUE_N(c_, op, rows,
                    brow_slice(h, r0, rows, hc * n),
                    praw(dir, RAD_F32, n_experts * hc * n),
                    praw((const int32_t*) rad_buf_ptr(c_, on) + r0, RAD_I32, rows),
                    praw(seq_route, RAD_I32, max_slots),
                    praw(rmap, RAD_I32, n_routes * 3),
                    praw(tdir, RAD_F32, n_gates * hc * n),
                    brow_slice(row_gates, r0, rows, n_gates),
                    ecfg ? praw(ecfg, RAD_F32, n_experts * 4) : RAD_NONE,
                    gsteer ? praw(gsteer, RAD_F32, n_gates * 4) : RAD_NONE);
    }
};

/* Unified per-layer control-vector dispatcher (Project/Add + CAST v3 router/steering/gates). */
struct HcProject {
    rad_op          op = 0;          /* hc_project op for Project / Add modes */
    const float*    dir = nullptr;
    rad_buf         on = 0;
    rad_buf         h = 0;
    int64_t         n = 0, hc = 0, max_tok = 0;
    int             ps = 0;
    HcCastRoute     cast_route{};
    HcTokenGateEval tgate_eval{};
    HcTokenGatePid  tgate_pid{};
    HcCastTgateAdd  cast_tgate_add{};
    HcCastAdd       cast_add{};
    HcTokenGateAdd  tgate_add{};

    bool steered() const {
        return op != 0 || cast_route.op != 0 || tgate_eval.op != 0 || tgate_pid.op != 0 ||
               cast_tgate_add.op != 0 || cast_add.op != 0 || tgate_add.op != 0;
    }

    static bool layer_active(const RadControlVector* cv, int64_t layer) {
        if (!cv || layer <= 0 || layer >= cv->n_layers) return false;
        if (cv->scales && cv->scales[(size_t) layer] != 0.0f) return true;
        if (cv->mode == RAD_CVEC_MODE_CAST && cv->cast_n_routes > 0 &&
            layer == cv->cast_router_layer)
            return true;
        if (HcTokenGateEval::eval_mask_for_layer(cv, layer) != 0) return true;
        if (HcTokenGateAdd::gate_mask_for_layer(cv, layer) != 0) return true;
        return false;
    }

    static rad_buf declare_mask(RadBuilder* b, const char* name, const Geom& g,
                                const RadControlVector* cv) {
        if (!b || g.n_embd <= 0 || g.max_tok <= 0) return 0;
        if (!cv || (!cv->dir && !cv->tgate_tbl) || cv->n_layers <= 0) return 0;
        if (cv->n_embd != g.n_embd) {
            fprintf(stderr, "radiance: %s: the control vector is %lld wide and this model's "
                            "residual streams are %lld; not steering it\n",
                    name, (long long) cv->n_embd, (long long) g.n_embd);
            return 0;
        }
        RadBufDecl d{};
        d.dtype    = RAD_I32;
        d.rank     = 2;
        d.shape[0] = g.max_tok;
        d.shape[1] = 2;
        d.kind     = RAD_BUF_DERIVED;
        d.domain   = RAD_DOMAIN_DEVICE;
        d.derive   = "projection_on_rows";
        return rad_decl_buffer(b, name, &d);
    }

    static rad_buf declare_row_gates(RadBuilder* b, const char* name, const Geom& g,
                                     const RadControlVector* cv) {
        return HcTokenGateEval::declare_row_gates(b, name, g, cv);
    }

    int declare(RadBuilder* b, const char* name, const Geom& g, int64_t layer,
                const RadControlVector* cv, rad_buf mask, rad_buf stream, int64_t hc_streams,
                int64_t k = 0, rad_buf row_gates = 0) {
        if (!b || !mask || !stream || !cv || hc_streams < 1) return RAD_OK;
        if (layer <= 0 || layer >= cv->n_layers || layer >= g.n_layer) return RAD_OK;

        if (cv->mode == RAD_CVEC_MODE_CAST) {
            if (k != 0) return RAD_OK;
            RAD_ARCH_TRY(cast_route.declare(b, name, g, layer, cv, mask, stream, hc_streams));
            if (row_gates) {
                RAD_ARCH_TRY(tgate_eval.declare(b, name, g, layer, cv, mask, stream, row_gates,
                                                hc_streams));
                RAD_ARCH_TRY(tgate_pid.declare(b, name, g, layer, cv, mask, row_gates));
            }
            const bool can_cast  = HcCastAdd::eligible(g, layer, cv);
            const bool can_tgate = row_gates && HcTokenGateAdd::eligible(g, layer, cv);
            if (can_cast && can_tgate) {
                RAD_ARCH_TRY(cast_tgate_add.declare(b, name, g, layer, cv, mask, stream,
                                                    row_gates, hc_streams));
            } else {
                if (can_cast)
                    RAD_ARCH_TRY(cast_add.declare(b, name, g, layer, cv, mask, stream, hc_streams));
                if (can_tgate)
                    RAD_ARCH_TRY(tgate_add.declare(b, name, g, layer, cv, stream, row_gates,
                                                   hc_streams));
            }
            return RAD_OK;
        }

        if (k == 0 && row_gates && cv->tgate_n_gates > 0) {
            RAD_ARCH_TRY(tgate_eval.declare(b, name, g, layer, cv, mask, stream, row_gates,
                                            hc_streams));
            RAD_ARCH_TRY(tgate_pid.declare(b, name, g, layer, cv, mask, row_gates));
            RAD_ARCH_TRY(tgate_add.declare(b, name, g, layer, cv, stream, row_gates, hc_streams));
        }

        if (!cv->dir) return RAD_OK;
        const int64_t rank = cv->rank > 0 ? cv->rank : 1;
        const int64_t per  = cv->per_stream ? hc_streams : 1;
        if (rank % per != 0) {
            fprintf(stderr, "radiance: %s: a per-stream control vector of %lld rows a layer does "
                            "not split into %lld streams\n",
                    name, (long long) rank, (long long) hc_streams);
            return RAD_E_INVAL;
        }
        if (k < 0 || k >= rank / per) return RAD_OK;
        const float scale = cv->scales ? cv->scales[(size_t) layer] : 0.0f;
        if (scale == 0.0f) return RAD_OK;

        n       = g.n_embd;
        hc      = hc_streams;
        max_tok = g.max_tok;
        on      = mask;
        h       = stream;
        ps      = cv->per_stream ? 1 : 0;
        dir     = cv->dir + (size_t) ((layer * rank) + (k * per)) * (size_t) n;

        std::vector<RadParam> params = {
            RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_F64("scale", (double) scale), RAD_STR("dtype", g.dtype)
        };
        if (ps) params.push_back(RAD_INT("vsep", n));
        op = rw(b, rad_decl_op(b, "hc_project", params.data(), (int) params.size(), nullptr, 0),
                {h, mask}, {h});
        if (!op) {
            fprintf(stderr, "radiance: %s: hc_project resolves to no kernel at n %lld, hc %lld -- "
                            "this rank cannot serve the control vector\n",
                    name, (long long) n, (long long) hc);
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    void step(RadCtx* c_, const RadBatch* batch, int64_t r0, int64_t rows) const {
        if (!batch || !batch->control_vector) return;
        cast_route.step(c_, batch, r0, rows);
        tgate_eval.step(c_, batch, r0, rows);
        if (tgate_pid.active() && r0 == 0 && rows == batch->n_tok)
            tgate_pid.step(c_, batch, r0, rows);
        cast_tgate_add.step(c_, batch, r0, rows);
        cast_add.step(c_, batch, r0, rows);
        tgate_add.step(c_, batch, r0, rows);
        if (!op) return;
        const int32_t* mask = (const int32_t*) rad_buf_ptr(c_, on);
        if (batch->control_vector & 1) {
            RAD_ISSUE_N(c_, op, rows,
                        brow_slice(h, r0, rows, hc * n),
                        praw(dir, RAD_F32, ps ? n * hc : n),
                        praw(mask + r0, RAD_I32, rows));
        }
        if (batch->control_vector & 2) {
            RAD_ISSUE_N(c_, op, rows,
                        brow_slice(h, r0, rows, hc * n),
                        praw(dir, RAD_F32, ps ? n * hc : n),
                        praw(mask + max_tok + r0, RAD_I32, rows));
        }
    }
};

/* The block's output `y` is read from `w.x.x`, the buffer the read wrote the block's input to:
 * every block leaves its delta in the activation its norm produced, and the input is dead by
 * then. */
inline void HyperConn::write(RadCtx* c_, int64_t T, int64_t r0, int64_t rows) const {
    if (!op_write) return;
    if (takes_gather(T)) {
        const int64_t k = gsrc.top_k;
        const bool shared = gsrc.sh && gsrc.sg;
        const rad_op op = ar_exact_write_takes(g, T) ? op_ar_gather_write : op_ar_gather_write6;
        RAD_ISSUE_N(c_, op, rows,
                    brows(gsrc.ye, rows * k), brow_slice(gsrc.ew, r0, rows, k),
                    brows(gsrc.sorted, rows * k),
                    shared ? brow_slice(gsrc.sh, r0, rows, g.n_embd) : RAD_NONE,
                    shared ? brow_slice(gsrc.sg, r0, rows, 1) : RAD_NONE,
                    brow_slice(w.x.x, r0, rows, g.n_embd),
                    brow_slice(w.inj, r0, rows, c.hc),
                    brow_slice(w.h, r0, rows, hn()));
        return;
    }
    RAD_ISSUE_N(c_, takes_ar(T) ? ar_write(T) : op_write, rows,
                brow_slice(w.x.x, r0, rows, g.n_embd),
                brow_slice(w.inj, r0, rows, c.hc),
                brow_slice(w.h, r0, rows, hn()));
}

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_HC_H */
