/* rad_qsa.h -- Qwen4-Exp's QSA indexer: decides which blocks of key history a full-attention
 * layer's attention reads.
 *
 * docs/QSA.md has the design; this is the declaration side. The kernels are libr4d's
 * `qsa_block_key`, `qsa_score` and `qsa_select`; the sparse attention is the ordinary `attn_paged`
 * issued with the selection in place of the sequence's block table (both plain operands, so core/
 * knows nothing of QSA).
 *
 * Contents: the projection and query path, the block-key path with its two states, and the score
 * and selection. Below `budget + ratio - 1` tokens of context every visible block is selected, so
 * the sparse path must reproduce the dense path's text byte for byte; that is the test for any
 * change here. A step entirely at or below that bound therefore needs no selection at all, and
 * step() issues only the block-key path for it (its `use`; docs/QSA.md, "Below the bound").
 */
#ifndef RAD_QSA_H
#define RAD_QSA_H

#include <arch/rad_arch.h>
#include <arch/rad_linear.h>

#include <atomic>

namespace rad {
namespace arch {

struct QsaIndexer {
    struct Config {
        int64_t     heads    = 0;   /* indexer_n_heads      -- 4 */
        int64_t     head_dim = 0;   /* indexer_head_dim     -- 128 */
        int64_t     ratio    = 0;   /* indexer_compress_ratio -- 4 tokens a block */
        int64_t     budget   = 0;   /* indexer_budget       -- 2048 tokens, so 512 blocks */
        int64_t     rot      = 0;   /* the layer's rotary width, shared by the indexer */
        const char* mode     = "neox";
        /* Checkpoint names. Absent means this layer has no indexer and declare() is a no-op.
         * `k_proj` is for a container that stores the query and the raw key projections apart
         * (llama.cpp's `indexer.q_proj` / `indexer.k_proj`); the fused `qk_proj` is then the
         * query half alone and the two are joined along rows. */
        const char* qk_proj  = nullptr;
        const char* k_proj   = nullptr;
        const char* q_norm   = nullptr;
        const char* k_norm   = nullptr;
        /* Derived; set by the caller because they size buffers it declares. */
        int64_t     topk       = 0;   /* budget / ratio -- blocks the selection keeps */
        int64_t     max_blocks = 0;   /* max_ctx / ratio -- the widest block table */
        int64_t     max_work   = 0;   /* ceil(max_tok / ratio) + max_seqs */
        /* The tail's ring length, `ratio + max_spec`. A ring of `ratio` indexed by `pos % ratio`
         * fails under speculation: the next step restarts at the first rejected position, so
         * overwritten slots are needed again (at ratio 4, depth 3, positions 9..12 write slots
         * 1,2,3,0 and 12 overwrites the slot of 8; accepting one then rebuilds block 2 from token
         * 12, corrupting that block key permanently). A step can still owe positions
         * [p0 - ratio + 1, p0 + n_spec], so `ratio + max_spec` slots keep every owed position. */
        int64_t     ring       = 0;   /* ratio + max_spec */
        /* The attention group, whose page ids the selection outputs. The block-key group is
         * declared on first use (see declare()). */
        rad_kvgroup kv_attn    = 0;
        /* The tail's group: one RAD_KV_LINEAR state per sequence per layer, `ring` rows of
         * `head_dim` (a KV group because it is per-sequence state; see Wire). */
        rad_kvgroup kv_tail    = 0;
        /* Whether anything reads the selection. False on the dense path; the stateful block-key
         * half still runs so the sparse path can later read the history, but score and select (the
         * indexer's largest ops) are skipped. Declared either way, so the graph and buffer plan do
         * not depend on it. */
        bool        emit_sel   = true;
        /* The rows the score plane was declared with, 0 for max_tok. Fewer only where a step
         * wider than them is one sequence (RadBuildCtx::max_mixed_tok); such a step scores and
         * selects in windows of this many rows (step()). */
        int64_t     plane_rows = 0;
    };

    /* `qk` is the whole projection (`heads` query heads, then one raw key head); `q` is the query
     * heads normed and rotated, contiguous.
     *
     * The raw key is not normed or rotated here: it is pooled over `ratio` tokens first, and the
     * pooled result is normed and rotated at the block's first token's position (`qsa_block_key`),
     * unlike the q path. */
    struct Wire {
        rad_buf qk = 0;   /* [max_tok, (heads + 1) * head_dim] */
        rad_buf q  = 0;   /* [max_tok, heads * head_dim] */
        /* These buffers are within-step scratch shared by every layer. The tail is not here: it
         * carries an unfinished block's raw index keys across steps, per layer (each layer has its
         * own `index_qk_proj`, the MTP head included) and per sequence (batch rows are step-local
         * and shift between steps). A KV group has a stable per-sequence slot, zeroed on hand-out
         * and checkpointed with the linear state by the prefix cache, so the tail is
         * `Config::kv_tail` (RAD_KV_LINEAR), bound to this layer in declare(). */
        rad_buf stage = 0;   /* [max_work * ratio, head_dim] */
        rad_buf page  = 0;   /* [max_work]      i32 */
        rad_buf bpos  = 0;   /* [max_work] i32, or [max_work, 3] under M-RoPE */
        rad_buf nc    = 0;   /* [max_seqs]      i32 */
        /* The selection, one row per query, not per sequence (the same at decode; at prefill each
         * query of a chunk selects from the shared history, docs/QSA.md, "Per-query selection"). `sel` and
         * `seqused` replace the sequence's block table and length for the sparse attention.
         *
         * `score` is the largest: max_tok * max_ctx/ratio floats, 134 MB at a 2048-token chunk
         * and 64K context, one buffer for the whole model. A step of one sequence is tiled on the
         * query axis when it is wider than the plane (Config::plane_rows): a window of it is a
         * sequence of its own rows. A step of several is not: that would need a per-token
         * sequence id operand (from qsa_work), since `cu` is absolute over the batch. */
        rad_buf score = 0;   /* [max_tok, max_blocks] f32 */
        rad_buf sel   = 0;   /* [max_tok, topk + 1]   i32 */
        rad_buf nsel  = 0;   /* [max_tok]             i32 */
        rad_buf sequ  = 0;   /* [max_tok]             i32 */
        /* The model's cos/sin plane, [rope_table_rows, rot], or 0 if it builds none. Filled once a
         * step by `rope_table` for the attention block; the indexer rotates at the same `rot`,
         * `theta` and `scale`. Without it the unfused per-head norms run. */
        rad_buf cos_sin = 0;
    };

    Geom       g{};
    Config     c{};
    Wire       w{};
    int        layer = 0;
    rad_weight  w_qn = 0, w_kn = 0;
    LinearQ   proj{};
    rad_kvgroup kv_bk = 0;
    rad_op      op_norm = 0, op_rope = 0, op_qprep = 0;
    /* Most rows `op_qprep` may be issued over (0 when not declared): `qk_fuse_rows`, a correctness
     * bound, since the cos/sin table is filled only for steps at or under it. */
    int64_t     qprep_rows = 0;
    rad_op      op_work = 0, op_bkey = 0, op_tail = 0, op_wpt = 0, op_score = 0, op_select = 0;

    bool on() const { return op_rope != 0; }

    /* `bk` is the block-key KV group, created on first use and shared by all QSA layers (hence
     * in/out). It must be declared immediately before `qsa_block_key`: `Builder::find_kv_consumer`
     * binds a group to the first later-declared op with a `block_size`. */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Config& cfg,
                const Wire& wire, const ActQ& in, rad_kvgroup* bk);
    /* `win_cu`, device: {0, plane_rows}, the one sequence of a window of a step wider than the
     * score plane (Config::plane_rows); null where no step is.
     *
     * `use` is what the layer's attention reads of the selection this step (QsaUse, rad_arch.h;
     * AttnGatedQ::qsa_use): the default issues the query, the scores and the selection as every
     * step did before. `first` is whether this is the first full-attention layer the pass issues:
     * at or below the bound the selection is made there once and read by every layer after it (the
     * buffers are the model's, live across its layers, and nothing else writes them). The default
     * makes it at every layer. */
    void step(RadCtx* c, const ActQ& in, const RadBatch* batch,
              const int32_t* win_cu = nullptr, int use = kQsaSelect, bool first = true) const;
    /* Stores the pass's block keys and tail exactly as step() does, with no query, score or
     * selection (see AttnGatedQ::store_kv). */
    void store(RadCtx* c, const ActQ& in, const RadBatch* batch) const;
    /* `part` 0 issues all of it; 1, 2 and 3 its three stages apart and in that order (the work
     * list, the block keys, the tail store), for a caller that issues them behind another block's
     * launches (deferrable, below). */
    bool store_keys(RadCtx* c, const RadBatch* batch, int part = 0) const;
    /* Whether this step's keys and tail may be issued behind the attention block's launches
     * instead of in front of them (SideOps, rad_arch.h): nothing reads a selection of this
     * layer's (`use` as step() resolves it), so the attention reads nothing the three ops write.
     * The caller answers for the buffers (Wire: qk, stage, page, bpos, nc excluded from
     * sharing). */
    bool deferrable(const RadBatch* batch, int use, bool first) const {
        if (!on() || qsa_eager()) return false;
        /* step() stores no keys for a batch without the attention's group; leave that to it. */
        if (!kv_batch(batch, c.kv_attn)) return false;
        if (use == kQsaOnce) use = first ? kQsaSelect : kQsaUnread;
        return use == kQsaUnread;
    }
    /* What step() issues on a deferrable step, a piece at a time: the projection, then
     * store_keys's stages 1..3. */
    void step_proj(RadCtx* c, const ActQ& in, const RadBatch* batch) const {
        proj.step(c, in, w.qk, batch->n_tok);
    }
    void step_part(RadCtx* c, const RadBatch* batch, int part) const {
        (void)store_keys(c, batch, part);
    }
};

inline int QsaIndexer::declare(RadBuilder* b, Names& nm, const Geom& geom, int l,
                               const Config& cfg, const Wire& wire, const ActQ& in,
                               rad_kvgroup* bk) {
    g = geom; c = cfg; w = wire; layer = l;
    if (!c.qk_proj || !c.q_norm) return RAD_OK;          /* no indexer on this layer */
    if (c.heads <= 0 || c.head_dim <= 0 || c.ratio <= 0 || c.budget <= 0) return RAD_E_INVAL;
    if (!w.qk || !w.q) return RAD_E_INVAL;
    /* The layer's rotary width must fit inside the index head (as the checkpoint's validator also
     * requires). */
    if (c.rot < 0 || c.rot > c.head_dim || (c.rot & 1)) return RAD_E_SHAPE;

    const int64_t nw = (c.heads + 1) * c.head_dim;       /* the projection width */

    if (c.k_proj)
        RAD_ARCH_TRY(proj.declare(b, nm, g, nm.f("blk.%d.qsa_qk", l), nw, g.n_embd,
                                  RAD_SHARD_NONE, grp_layer(l), { c.qk_proj, c.k_proj }, in, w.qk));
    else
        RAD_ARCH_TRY(proj.declare(b, nm, g, nm.f("blk.%d.qsa_qk", l), nw, g.n_embd,
                                  RAD_SHARD_NONE, grp_layer(l), { c.qk_proj }, in, w.qk));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.qsa_q_norm.weight", l), c.q_norm));
    w_qn = decl_w(b, nm.f("blk.%d.qsa_q_norm.weight", l), RAD_F32, { c.head_dim },
                  RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    if (!w_qn) return RAD_E_INVAL;

    /* Unfused, one norm op is issued once per head: in `qk` (`heads + 1` heads wide) the query
     * heads are 128 apart within a token and 640 apart across tokens, which no rank-2 view can
     * express, but a one-head column slice can. It writes a contiguous `q` that the rope takes
     * whole. For 128-wide rows these launches are nearly all overhead.
     *
     * `op_qprep` fuses them (five launches to one) using `qk_norm_rope_gate`'s k side: it reads
     * [tokens, heads, head_dim] at the operand's row pitch, writes heads contiguously, and rounds
     * the norm to bf16 before rotating. With no gate, `n_head` 0 selects that half and passes no
     * q operands. It needs the model's cos/sin table (same `rot`, `theta`, `scale` as the
     * attention block) and is used only up to `qk_fuse_rows`, a correctness bound: the table is
     * filled only for steps that small, so a larger step would rotate by stale angles. The bound
     * comes from the same function as the attention block's. */
    const bool qprep_neox = !std::strcmp(c.mode, "neox") || !std::strcmp(c.mode, "mrope") ||
                            g.rope_mc;
    qprep_rows = qk_fuse_rows(g);
    if (w.cos_sin && qprep_neox && qprep_rows > 0 && (c.head_dim % 32) == 0 &&
        rad_op_declared(b, "qk_norm_rope_gate"))
        op_qprep = rw(b, RAD_OP(b, "qk_norm_rope_gate",
                         RAD_PARAMS(RAD_RANGE("M", 1, qprep_rows),
                                    RAD_INT("head_dim", c.head_dim), RAD_INT("n_head", 0),
                                    RAD_INT("n_head_kv", c.heads), RAD_INT("rot", c.rot),
                                    RAD_STR("q_dtype", g.dtype), RAD_F64("eps", g.eps),
                                    RAD_F64("wadd", g.wadd_qk), RAD_INT("cs_f32", 1)),
                         RAD_WEIGHTS(w_qn)),
                     {w.qk, w.cos_sin}, {w.q});

    op_norm = rw(b, RAD_OP(b, "rmsnorm",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", c.head_dim),
                               RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd_qk),
                               RAD_STR("dtype", g.dtype)),
                    RAD_WEIGHTS(w_qn)),
                {w.qk}, {w.q});
    op_rope = rw(b, decl_rope(b, g, g.max_tok, c.head_dim, c.heads, 0, c.rot, c.mode),
                {w.q}, {w.q});

    /* ---- the block-key path. Nothing below reads anything above except `w.qk`'s raw-key half. */
    if (!c.k_norm || !w.stage || !c.topk || !c.max_blocks || !c.max_work)
        return RAD_E_INVAL;
    if (!c.kv_tail || c.ring < c.ratio) return RAD_E_INVAL;
    /* This layer's tail state: the caller's group holds one state per sequence per bound layer. */
    RAD_ARCH_TRY(rad_bind_layer_kv(b, l, c.kv_tail));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.qsa_k_norm.weight", l), c.k_norm));
    w_kn = decl_w(b, nm.f("blk.%d.qsa_k_norm.weight", l), RAD_F32, { c.head_dim },
                  RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    if (!w_kn) return RAD_E_INVAL;

    op_work = rw(b, RAD_OP(b, "qsa_work",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", c.head_dim),
                               RAD_INT("ratio", c.ratio), RAD_INT("ring", c.ring),
                               RAD_INT("seqs", g.max_seqs),
                               RAD_INT("work", c.max_work), RAD_STR("dtype", g.dtype)),
                    RAD_NOWEIGHTS),
                {w.qk}, {w.stage, w.page, w.bpos, w.nc});

    /* The block-key group, declared immediately before its consumer (see the declaration). One KV
     * head, `block_size` = ratio and `head_dim` = n / (2 * ratio) make a page hold exactly one
     * block key of `n` values, one page per `ratio` tokens. */
    if (*bk == 0) {
        if ((c.head_dim % (2 * c.ratio)) != 0) return RAD_E_SHAPE;
        RadKVGroupDecl d{};
        d.kind      = RAD_KV_FULL;
        d.dtype     = RAD_BF16;
        d.n_head_kv = 1;
        d.head_dim  = c.head_dim / (2 * c.ratio);
        *bk = rad_decl_kv_group(b, nm.f("kv_qsa_bkey"), &d);
        if (!*bk) return RAD_E_INVAL;
        /* Every rank holds the one block-key head whole (the indexer is not head-split). */
        RAD_ARCH_TRY(rad_kv_group_head_span(b, *bk, 0, 1));
        /* qsa_score reads every complete block of the history each step, so this group stays resident
         * and holds every sequence's context while a sibling streams (kvstream/carve.h). */
        RAD_ARCH_TRY(rad_kv_group_dense_read(b, *bk));
    }
    kv_bk = *bk;
    /* Under M-RoPE a block key rotates at its first token's three components, which qsa_work
     * writes into a [work, 3] `bpos` when given the step's rotary planes. */
    {
        const RadParam ps[] = { RAD_RANGE("M", 1, c.max_work), RAD_INT("n", c.head_dim),
                                RAD_INT("ratio", c.ratio), RAD_INT("rotary_dim", c.rot),
                                RAD_INT("block_size", c.ratio),
                                RAD_F64("eps", g.eps), RAD_F64("theta", g.theta),
                                RAD_F64("scale", g.rope_scale), RAD_F64("wadd", g.wadd_qk),
                                RAD_STR("dtype", g.dtype), RAD_STR("mode", g.rope_mode),
                                RAD_STR("sections", g.rope_sections) };
        const int n_ps = (int)(sizeof ps / sizeof ps[0]) - (g.rope_mc ? 0 : 2);
        op_bkey = rw(b, decl_rotary(b, g, "qsa_block_key", ps, n_ps, &w_kn, 1),
                     {w.stage, w.page, w.bpos}, {});
    }
    RAD_ARCH_TRY(rad_bind_layer_kv(b, l, kv_bk));

    op_tail = rw(b, RAD_OP(b, "qsa_tail_store",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", c.head_dim),
                               RAD_INT("ratio", c.ratio), RAD_INT("ring", c.ring),
                               RAD_INT("seqs", g.max_seqs),
                               RAD_STR("dtype", g.dtype)),
                    RAD_NOWEIGHTS),
                {w.qk}, {});

    /* Fused key-side pass (qsa_work + qsa_block_key + bounded qsa_tail_store) in one launch on
     * RDNA4, eliminating the staging buffer round-trip and two dispatch barriers. Declared
     * optional after qsa_block_key so kv_qsa_bkey keeps qsa_block_key as its KV consumer and
     * other backends or shapes fall back cleanly to the three unfused ops above. */
    op_wpt = 0;
    const bool wpt_mode_ok = !g.rope_mc ||
                             !std::strcmp(g.rope_mode, "mrope") ||
                             !std::strcmp(g.rope_mode, "imrope");
    if (!std::strcmp(g.dtype, "bf16") && (c.head_dim == 128 || c.head_dim == 256) &&
        c.ratio == 4 && c.rot >= 0 && c.rot <= c.head_dim && (c.rot & 1) == 0 &&
        wpt_mode_ok && rad_op_declared(b, "qsa_work_bkey_tail")) {
        const RadParam ps[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", c.head_dim),
                                RAD_INT("ratio", c.ratio), RAD_INT("ring", c.ring),
                                RAD_INT("seqs", g.max_seqs), RAD_INT("work", c.max_work),
                                RAD_INT("rotary_dim", c.rot),
                                RAD_F64("eps", g.eps), RAD_F64("theta", g.theta),
                                RAD_F64("scale", g.rope_scale), RAD_F64("wadd", g.wadd_qk),
                                RAD_STR("dtype", g.dtype), RAD_STR("mode", g.rope_mode),
                                RAD_STR("sections", g.rope_sections) };
        const int n_ps = (int)(sizeof ps / sizeof ps[0]) - (g.rope_mc ? 0 : 2);
        const rad_op h = decl_rotary(b, g, "qsa_work_bkey_tail", ps, n_ps, &w_kn, 1,
                                     /*optional=*/true);
        if (h && rad_op_resolved(b, h))
            op_wpt = rw(b, h, {w.qk}, {w.page, w.bpos, w.nc});
    }

    /* M is queries for both, up to a whole prefill chunk: the selection is per query. */
    op_score = rw(b, RAD_OP(b, "qsa_score",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", c.head_dim),
                                RAD_INT("heads", c.heads), RAD_INT("blocks", c.max_blocks),
                                RAD_INT("seqs", g.max_seqs), RAD_STR("dtype", g.dtype),
                                RAD_INT("ratio", c.ratio)),
                     RAD_NOWEIGHTS),
                 {w.q, w.nc}, {w.score});
    op_select = rw(b, RAD_OP(b, "qsa_select",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                 RAD_INT("blocks", c.max_blocks), RAD_INT("topk", c.topk),
                                 RAD_INT("ratio", c.ratio), RAD_INT("seqs", g.max_seqs)),
                      RAD_NOWEIGHTS),
                  {w.score, w.nc}, {w.sel, w.nsel, w.sequ});

    /* When the attention group streams, the attention block resolves `sel` to ring slots after its
     * layer's store (AttnGatedQ::step); prefill runs on the stage and never resolves. */
    return RAD_OK;
}

/* Stores the block keys of the blocks the pass completes and the tail of raw keys after them,
 * from the projection's raw-key head. False when the step has no batch for the indexer's
 * groups. */
inline bool QsaIndexer::store_keys(RadCtx* c_, const RadBatch* batch, int part) const {
    const int64_t T = batch->n_tok, S = batch->n_seq;
    const int64_t nw = (c.heads + 1) * c.head_dim;
    const int64_t koff = c.heads * c.head_dim;   /* the raw-key head, after the query heads */
    const RadKVGroupBatch* bkb = kv_batch(batch, kv_bk);
    const RadKVGroupBatch* tlb = kv_batch(batch, c.kv_tail);
    if (!bkb || !tlb) return false;
    /* Column 0 of the state row is the committed slot; the row is wider when speculating (linear
     * groups get a second copy), so use the batch's pitch. */
    const int64_t tw = tlb->state_index_pitch > 0 ? tlb->state_index_pitch : 1;

    /* Invariant: the work list runs before the tail store. The gather reads a completing block's
     * raw keys, up to `ratio - 1` of which are in the tail from earlier steps and are about to be
     * overwritten. The ring also spaces overwrites by `ring` positions, but the order still decides
     * what a straddling block reads. */
    const int64_t work = (T + c.ratio - 1) / c.ratio + S;
    /* Block positions: one component per block, or three under M-RoPE with planes. Under M-RoPE
     * `bpos` is [max_work, 3]; this step passes [work, 3], or only column 0 when the pass has no
     * planes (qsa_work then writes component 0 and the block key reads the one-component form). */
    const bool mc = g.rope_mc && batch->rope_pos;
    RadOperand bpos = g.rope_mc ? RAD_B_COL(w.bpos, 0, mc ? 3 : 1) : brows(w.bpos, work);
    if (g.rope_mc) bpos.rows = work;

    const bool has_ckpt = S == 1 && batch->ckpt_cut > 0 && batch->ckpt_cut < T && batch->ckpt_cu;
    if (op_wpt && !has_ckpt) {
        if (part == 1) return true;
        if (part == 0 || part == 2)
            RAD_ISSUE_N(c_, op_wpt, T,
                        bcol_at(w.qk, 0, nw, koff, c.head_dim, T),
                        praw(batch->positions, RAD_I32, T),
                        praw(batch->cu_seqlens, RAD_I32, S + 1),
                        kv_cache(c.kv_tail, layer),
                        praw2(tlb->state_index, RAD_I32, S, tw),
                        praw2(bkb->block_table, RAD_I32, S, bkb->block_table_pitch),
                        RAD_W(w_kn),
                        mc ? praw2(batch->rope_pos, RAD_I32, 3, T) : RAD_NONE,
                        brows(w.page, work),
                        bpos,
                        brows(w.nc, S),
                        kv_cache(kv_bk, layer));
        if (part == 2) return true;
        /* Sequences with t1 - t0 <= ring - ratio + 1 already parked their tail alias-free inside
         * op_wpt; wider chunks finish the tail store in op_tail behind it. */
        const int64_t max_q = batch->max_q_len > 0 ? batch->max_q_len : T;
        if (max_q > c.ring - c.ratio + 1)
            RAD_ISSUE_N(c_, op_tail, T,
                        bcol_at(w.qk, 0, nw, koff, c.head_dim, T),
                        praw(batch->positions, RAD_I32, T),
                        praw(batch->cu_seqlens, RAD_I32, S + 1),
                        kv_cache(c.kv_tail, layer),
                        praw2(tlb->state_index, RAD_I32, S, tw));
        return true;
    }

    if (part <= 1)
        RAD_ISSUE_N(c_, op_work, T,
                    bcol_at(w.qk, 0, nw, koff, c.head_dim, T),
                    praw(batch->positions, RAD_I32, T),
                    praw(batch->cu_seqlens, RAD_I32, S + 1),
                    kv_cache(c.kv_tail, layer),
                    praw2(tlb->state_index, RAD_I32, S, tw),
                    praw2(bkb->block_table, RAD_I32, S, bkb->block_table_pitch),
                    mc ? praw2(batch->rope_pos, RAD_I32, 3, T) : RAD_NONE,
                    brows(w.stage, work * c.ratio), brows(w.page, work), bpos,
                    brows(w.nc, S));
    if (part == 1) return true;
    if (part == 0 || part == 2)
        RAD_ISSUE_N(c_, op_bkey, work,
                    brows(w.stage, work * c.ratio), RAD_W(w_kn),
                    brows(w.page, work), bpos,
                    kv_cache(kv_bk, layer));
    if (part == 2) return true;
    if (S == 1 && batch->ckpt_cut > 0 && batch->ckpt_cut < T && batch->ckpt_cu) {
        /* A checkpoint inside the step (RadBatch::ckpt_cut): the ring over the rows before it,
         * the snapshot, then the rest -- the ring a chunk ending there leaves, and after both
         * the ring the whole step leaves (a row writes its own position's slot). */
        const int64_t ck = batch->ckpt_cut;
        for (int64_t p = 0; p < 2; ++p) {
            RAD_ISSUE_N(c_, op_tail, p == 0 ? ck : T - ck,
                        bcol_at(w.qk, 0, nw, koff, c.head_dim, T),
                        praw(batch->positions, RAD_I32, T),
                        praw(batch->ckpt_cu + p, RAD_I32, 2),
                        kv_cache(c.kv_tail, layer),
                        praw2(tlb->state_index, RAD_I32, S, tw));
            if (p == 0) rad_ckpt_snap(c_, c.kv_tail, layer);
        }
    } else
        RAD_ISSUE_N(c_, op_tail, T,
                    bcol_at(w.qk, 0, nw, koff, c.head_dim, T),
                    praw(batch->positions, RAD_I32, T),
                    praw(batch->cu_seqlens, RAD_I32, S + 1),
                    kv_cache(c.kv_tail, layer),
                    praw2(tlb->state_index, RAD_I32, S, tw));
    return true;
}

inline void QsaIndexer::store(RadCtx* c_, const ActQ& in, const RadBatch* batch) const {
    if (!on()) return;
    proj.step(c_, in, w.qk, batch->n_tok);
    (void)store_keys(c_, batch);
}

inline void QsaIndexer::step(RadCtx* c_, const ActQ& in, const RadBatch* batch,
                             const int32_t* win_cu, int use, bool first) const {
    if (!on()) return;
    const int64_t T = batch->n_tok, S = batch->n_seq;
    const int64_t qw = c.heads * c.head_dim;
    const int64_t nw = (c.heads + 1) * c.head_dim;

    /* What the attention reads this step (QsaUse); anything asked of a step that cannot give it is
     * the full issue, which every reader accepts.
     *
     * kQsaOnce: the attention reads a selection on a step entirely at or below the exactness
     * bound. A row there has at most `topk` complete blocks, so qsa_select takes every one whose
     * key is not 0 -- every block with a page and a score that is a number, whatever the number --
     * and what it writes (the pages in block order, the partial page, their count, seqused) is a
     * function of the positions and the block table: the same bytes from every layer's scores. So
     * the pass's first full-attention layer issues the selection in full, and
     * every later layer reads that one and issues none of its own: no query, no score. */
    if (use == kQsaOnce) use = first ? kQsaSelect : kQsaUnread;
    if (use != kQsaUnread) use = kQsaSelect;
    /* RADIANCE_DEBUG_QSA_EAGER: every layer issues its own query, score and select. */
    if (qsa_eager()) use = kQsaSelect;

    /* The projection always: its raw-key head is the block keys' and the tail's. */
    proj.step(c_, in, w.qk, T);
    /* The query heads are read by the score alone. */
    if (use == kQsaSelect) {
    /* One fused launch or `heads` + 1 unfused. The fused form takes the whole projection at its
     * row pitch and writes the query heads contiguous and rotated. `n_head` 0 is the k-only form:
     * no q_gate, q_w or q_out, and `gate_out` absent. `T <= qprep_rows` is a correctness bound
     * (see declare()). */
    if (op_qprep && T <= qprep_rows && !rope_mixed(batch)) {
        RAD_ISSUE_N(c_, op_qprep, T,
                    RAD_NONE, brows(w.qk, T), RAD_B(w.cos_sin), rope_pos1(batch, T),
                    RAD_NONE, RAD_W(w_qn),
                    RAD_NONE, brows(w.q, T), RAD_NONE);
    } else {
        for (int64_t h = 0; h < c.heads; ++h)
            RAD_ISSUE_N(c_, op_norm, T,
                        bcol_at(w.qk, 0, nw, h * c.head_dim, c.head_dim, T), RAD_W(w_qn),
                        bcol_at(w.q,  0, qw, h * c.head_dim, c.head_dim, T));
        RAD_ISSUE_N(c_, op_rope, T, brows(w.q, T), rope_posmc(g, batch, T));
    }
    }

    /* The keys first: the selection below reads the blocks they complete. The stateful half runs
     * whatever the attention reads: later steps score the block keys and build on the tail. */
    const RadKVGroupBatch* bkb = kv_batch(batch, kv_bk);
    const RadKVGroupBatch* atb = kv_batch(batch, c.kv_attn);
    if (!atb || !store_keys(c_, batch)) return;

    /* Score and select per query: both ops take `cu`, the block table stays per sequence, and `m`
     * is a query row, so each query of a prefill chunk selects from the shared history, as the
     * checkpoint does. */
    if (!c.emit_sel) return;
    /* Nothing reads a selection of this layer's: the step is at or below the exactness bound and
     * its attention reads the block table, or the selection the pass's first full-attention layer
     * made (AttnGatedQ::qsa_use). */
    if (use == kQsaUnread) return;

    /* Narrow the score columns to the live history. Both kernels size their grid from the
     * operand's width (the live count is device data), so the full `max_ctx` width would make a
     * 2000-token prompt walk 50000 block slots; the pitch stays declared, only the column count
     * moves.
     *
     * This must be an upper bound: an underestimate silently drops blocks. A query has at most
     * (position + 1) / ratio complete blocks; positions are bounded by the host context bound plus
     * the step's tokens plus the draft window; the +1 keeps `n < nb` so the partial page `bt[n]`
     * is readable. */
    const int64_t reach = (int64_t)batch->max_ctx_len + batch->n_tok + batch->n_spec + c.ratio;
    int64_t live = reach / c.ratio + 1;
    if (live > c.max_blocks) live = c.max_blocks;
    if (live < 1) live = 1;

    /* A step wider than the score plane is one sequence (Config::plane_rows), scored and selected
     * in windows of the plane's rows from the front, the last one ending at the step's end and
     * overlapping the one before. A window is handed as a sequence of its own rows (`win_cu` =
     * {0, rows}). Every operand a query row reads is its own (query, position, selection) and the
     * block table and complete-block count are the step's, so each row is scored and selected as
     * in one pass over the step, and a row two windows share is written twice with the same
     * bytes. */
    const int64_t PR = c.plane_rows > 0 ? c.plane_rows : T;
    if (T > PR) {
        if (S != 1 || !win_cu) {
            rad_step_fail(c_, "qsa: a step wider than the score plane must be one sequence with "
                              "its window bounds (RadBuildCtx::max_mixed_tok)");
            return;
        }
        for (int64_t w0 = 0; w0 < T; w0 += PR) {
            const int64_t wn = T - w0 < PR ? T - w0 : PR;
            const int32_t* wcu = wn == PR ? win_cu : (win_cu + 3);
            const int64_t reach_w =
                (int64_t)batch->max_ctx_len + w0 + wn + batch->n_spec + c.ratio;
            int64_t live_w = reach_w / c.ratio + 1;
            if (live_w > live) live_w = live;
            if (live_w < 1) live_w = 1;
            RAD_ISSUE_N(c_, op_score, wn,
                        brow_slice(w.q, w0, wn, qw), kv_cache(kv_bk, layer),
                        praw2(bkb->block_table, RAD_I32, S, bkb->block_table_pitch),
                        praw(wcu, RAD_I32, 2), brows(w.nc, S),
                        bcol_at(w.score, 0, c.max_blocks, 0, live_w, wn),
                        praw(batch->positions + w0, RAD_I32, wn));
            RAD_ISSUE_N(c_, op_select, wn,
                        bcol_at(w.score, 0, c.max_blocks, 0, live_w, wn),
                        praw2(atb->block_table, RAD_I32, S, atb->block_table_pitch),
                        brows(w.nc, S), praw(batch->positions + w0, RAD_I32, wn),
                        praw(wcu, RAD_I32, 2),
                        brow_slice(w.sel, w0, wn, c.topk + 1), brow_slice(w.nsel, w0, wn, 1),
                        brow_slice(w.sequ, w0, wn, 1));
        }
        return;
    }
    RAD_ISSUE_N(c_, op_score, T,
                brows(w.q, T), kv_cache(kv_bk, layer),
                praw2(bkb->block_table, RAD_I32, S, bkb->block_table_pitch),
                praw(batch->cu_seqlens, RAD_I32, S + 1), brows(w.nc, S),
                bcol_at(w.score, 0, c.max_blocks, 0, live, T),
                praw(batch->positions, RAD_I32, T));
    RAD_ISSUE_N(c_, op_select, T,
                bcol_at(w.score, 0, c.max_blocks, 0, live, T),
                praw2(atb->block_table, RAD_I32, S, atb->block_table_pitch),
                brows(w.nc, S), praw(batch->positions, RAD_I32, T),
                praw(batch->cu_seqlens, RAD_I32, S + 1),
                brows(w.sel, T), brows(w.nsel, T), brows(w.sequ, T));

    /* RADIANCE_DEBUG_QSA: prints the first few selections (nc, nsel, sequ, leading sel and score
     * entries) to tell a divergence from intended dropping (`nc` above `topk`). Synchronises the
     * stream; off unless set. */
    static const bool dbg = std::getenv("RADIANCE_DEBUG_QSA") != nullptr;
    if (dbg) {
        static std::atomic<int> seen{0};
        if (seen.fetch_add(1) < 6) {
            rad_stream_sync(rad_stream(c_));
            std::vector<int32_t> hnc(1), hns(1), hsu(1), hsel(8);
            std::vector<float>   hsc(8);
            rad_memcpy_async(hnc.data(), rad_buf_ptr(c_, w.nc),   4, rad_stream(c_));
            rad_memcpy_async(hns.data(), rad_buf_ptr(c_, w.nsel), 4, rad_stream(c_));
            rad_memcpy_async(hsu.data(), rad_buf_ptr(c_, w.sequ), 4, rad_stream(c_));
            rad_memcpy_async(hsel.data(), rad_buf_ptr(c_, w.sel), 32, rad_stream(c_));
            rad_memcpy_async(hsc.data(), rad_buf_ptr(c_, w.score), 32, rad_stream(c_));
            rad_stream_sync(rad_stream(c_));
            std::fprintf(stderr, "D qsa L%d nc=%d nsel=%d sequ=%d sel[%d %d %d %d] "
                                 "score[%.4g %.4g %.4g %.4g]\n", layer,
                         hnc[0], hns[0], hsu[0], hsel[0], hsel[1], hsel[2], hsel[3],
                         hsc[0], hsc[1], hsc[2], hsc[3]);
        }
    }
}

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_QSA_H */
