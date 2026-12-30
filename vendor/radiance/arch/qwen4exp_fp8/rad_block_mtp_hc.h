/* rad_block_mtp_hc.h -- the multi-token-prediction head of a model whose residual stream is `hc`
 * times the model width.
 *
 * ============================== DIFFERENCES FROM rad_block_mtp_q.h ==============================
 *
 * That file serves Qwen3.5 / Qwen3-Next / Qwen3.6, whose head is a pre-norm layer reading the
 * trunk's [n_embd] hidden state. Qwen4-Exp's head has the same indexing and passes but lives in
 * the wide stream:
 *
 *   10240-wide input             `mtp.pre_fc_norm_hidden.weight` is [hc * n_embd]: the head
 *                               continues from the trunk's wide stream before the output mixer,
 *                               not `last_hidden_state`.
 *   two fc matrices              `mtp.fc_hidden` and `mtp.fc_embedding`, both [n_embd, n_embd], so
 *                               no concatenation: the hidden matrix is applied to each
 *                               sub-stream and the embedding product broadcast into all of them
 *                               (docs/OPS.md's `mtp_enter` row).
 *   gated residuals, no norms    `mtp.layers.0.attn_hyper_connection` and `.mlp_hyper_connection`,
 *                               as in a trunk layer; no `input_layernorm` or
 *                               `post_attention_layernorm`.
 *   its own mixer                `mtp.hyper_connection_mixer`, a connection with no write half
 *                               that collapses the wide stream for the lm_head (the model's 98th
 *                               connection, shaped like the trunk's final one).
 *
 * ============================== THE INDEXING ==============================
 *
 *     head index i    reads  hidden(i) and embed(token at i + 1)
 *                     writes its K and V at KV position i, with rope position i
 *                     predicts the token at i + 2
 *
 * DeepSeek-V3's layout: the head runs over the trunk's position indices and the shift is only in
 * which token is embedded. An off-by-one shows only as collapsed acceptance.
 *
 * ============================== THE TWO KINDS OF PASS ==============================
 *
 * By the sign of `RadBatch::draft_pass` (details in rad_block_mtp_q.h):
 *
 *   < 0   History pass, one row per token, continuing from the trunk's wide stream. It writes the
 *         head's own K and V, which nothing else writes. It is also draft round 1 for drafting
 *         sequences: it ends in the lm_head over their rows (RadBatch::draft_out_ids) and hands
 *         their wide state on as the carry.
 *   > 1   Draft round, one row per sequence, continuing from the head's own stream.
 *
 * ============================== THE CARRY ==============================
 *
 * `hin` is what a round continues from and `hw` the head's own stream. They cannot share a buffer:
 * `mtp_enter` reads the whole wide row for every output channel, so in-place writes would clobber
 * unread input. (The pre-norm head's carry is written by a different op, `mtp.norm`; here the
 * round ends with the mlp connection's in-place write.) A `cast` copies `hw` to `hin` between
 * rounds (a 20 KB row at decode), skipped on the last round. A drafting history pass instead
 * gathers its round-1 rows and copies them back to the front of `hw`, where the mixer reads them.
 *
 * ============================== THE KV CACHE ==============================
 *
 * The head's attention is bound to the trunk's full-attention group as one more layer, at
 * absolute index n_layer, sharing its slot mapping and block table; a rejected draft's entry is
 * overwritten by the next step's token at the same address (see rad_block_mtp_q.h). The group's
 * page grows from 12 layers to 13 (8% more attention KV), only when speculation is declared.
 *
 * ============================== BUFFERS ==============================
 *
 * The layer reuses the trunk's working buffers (`attn_qg`, the expert planes, the narrow block
 * input), which are dead once the trunk step is committed; a second set would be 150 MiB. Only
 * the wide stream, the carry, the embedding and the logits path are its own.
 *
 * Invariant: declare this block after the trunk's last op. Declaration order is the buffer
 * planner's liveness (core/build/rad_bufplan.cpp); declared mid-trunk, the head would share bytes
 * with live trunk buffers (symptom: correct output, zero acceptance).
 */
#ifndef RAD_BLOCK_MTP_HC_H
#define RAD_BLOCK_MTP_HC_H

#include <arch/rad_block_attn_gated_q.h>
#include <arch/rad_block_hc.h>
#include <arch/rad_block_moe_q.h>
#include <arch/rad_block_mtp_q.h>     /* mtp_draft_head_q2(): one reading of the 2-bit head */
#include "rad_spechub.h"           /* RAD_MTP_COUPLE_*: the coupling wire */
#include "rad_qsa.h"
#include <arch/rad_block_vit.h>
#include <arch/rad_draft_head.h>

namespace rad {
namespace arch {

/* Candidates the coarse 2-bit head proposes for exact rescoring (`logit_rerank` against the
 * full-precision head) before column 0 is read. The 2-bit head's top-1 differs from the exact one
 * often enough to cost acceptance; 8 is the reference implementation's value, which recovered
 * 99.63% agreement with the exact argmax, at R rows of the weight per draft row (40 KB against
 * 318 MB).
 *
 * Both 4 and 16 give lower acceptance than 8: acceptance is agreement with the trunk, while the
 * rescore maximises the head's own preference, so beyond some width the coarse ranking is a useful
 * restriction. */
static constexpr int64_t kDraftTopR = 8;

struct MtpHcBlock {
    struct Wire {
        /* [max_tok, hc * n_embd] the trunk's wide stream for the step just run; a pass names the
         * rows it wants through out_ids. */
        rad_buf src  = 0;
        rad_buf hin  = 0;   /* [max_tok, hc * n_embd]  what this round continues from */
        rad_buf hw   = 0;   /* [max_tok, hc * n_embd]  the head's own wide stream */
        rad_buf e    = 0;   /* [max_tok, n_embd]       the input token's embedding */
        rad_buf inj  = 0;   /* [max_tok, hc]           both connections' write gains */
        rad_buf hout = 0;   /* [max_logit_rows, n_embd]  the mixer's output, the lm_head's input */
        rad_buf logits = 0; /* [max_logit_rows, n_vocab] the trunk's, shared */
        ActQ  x{};        /* the narrow block input, the trunk's */
        /* The 2-bit draft head's working set, sized at max_logit_rows (only drafting rows reach
         * it). */
        rad_buf dq = 0, ds = 0, dsum = 0, dlog = 0, didx = 0, dval = 0;
        /* Vocab-parallel pairs, declared only when the head is sharded: (int32 id, f32 value)
         * pairs stored as f32, this rank's top-R and the all-gathered world * R. */
        rad_buf dpair = 0, dgath = 0;
        /* --draft-coupling: [max_seqs] draws and [depth, max_seqs] states, both PERSIST across
         * the serial passes (round 1 resets the logical stream, not the plane). */
        rad_buf couple_draws = 0, couple_state = 0;
        AttnGatedQ::Wire attn{};
        MoeQ::Wire       mlp{};
        QsaIndexer::Wire   qsa{};
    };

    struct Src {
        const char* fc_hidden          = nullptr;
        const char* fc_embedding       = nullptr;
        const char* pre_norm_hidden    = nullptr;
        const char* pre_norm_embedding = nullptr;
        HyperConn::Src    hc_attn{}, hc_mlp{}, hc_mix{};
        AttnGatedQ::Src attn{};
        MoeQ::Src       mlp{};
        /* The indexer's names and geometry; `qk_proj` null declares no indexer at all. */
        QsaIndexer::Config qsa{};
    };

    Geom    g{};
    Wire    w{};
    int     layer  = 0;
    int64_t rows   = 0;
    int     depth  = 0;    /* rounds this deployment runs; decides whether the carry is needed */
    int64_t ngroup = 0;    /* the pre-fc norm's groups: hc, one rsqrt per sub-stream */
    bool    q2     = false;
    /* The 2-bit draft head's name. The plugin passes it to mtp_draft_head_q2 (which declares the
     * map) and declares the head's buffers if that returns true. */
    static const char* head_name(Names& nm) { return nm.f("mtp.draft_head.weight"); }

    rad_weight w_tok = 0, w_lm = 0, w_fc_h = 0, w_fc_e = 0, w_pre_h = 0, w_pre_e = 0;
    DraftHeadQ2 dhead{};

    HyperConn    hc_attn{}, hc_mlp{}, mixer{};
    AttnGatedQ attn{};
    QsaIndexer   qsa{};
    /* The indexer's window bounds for a pass wider than its score plane (QsaIndexer::step), set by
     * the caller before step(); null where no pass is. */
    const int32_t* qsa_win_cu = nullptr;
    MoeQ       mlp{};

    rad_op op_gather = 0, op_embed = 0, op_embed_ar = 0, op_enter = 0, op_carry = 0;
    /* The selected draft calibration also records the bf16 attention input shared by
     * qg/k/v, independently of the expert gate's later input. */
    rad_buf b_attn_gram = 0;
    rad_op op_attn_gram = 0;
    const char* attn_gram_stem = nullptr;
    mutable int64_t attn_gram_rows = 0;
    mutable bool attn_gram_done = false;

    /* Media rows over the head's embedding (see MtpBlockQ::media). Set before declare when the
     * program has an encoder. */

    bool       media = false;

    MediaRows  mrows{};
    rad_op op_dsel = 0, op_dback = 0;
    rad_op op_logits = 0;
    /* --draft-coupling: one op a round. The ABI freezes `round` as a parameter, so a round
     * cannot be an operand and each gets its own declared op. */
    rad_op op_couple[RAD_MTP_COUPLE_MAX_ROUNDS] = {};

    /* rad_arch.h's vocab-head rule, asked through the block by whoever sizes `dlog` and the pair
     * planes. */
    static bool head_sharded(const Geom& g) {
        if (vocab_head_sharded(g)) return true;
        /* TP6's final vocabulary shard is shorter. Every boundary must still
         * preserve a whole 16-row packed tile; row_topk carries explicit ids. */
        if (g.world != 6 || g.rank < 0 || g.rank >= g.world ||
            g.n_vocab != shard_extent(g.n_vocab_all, g.world, g.rank) ||
            g.vocab_off != shard_begin(g.n_vocab_all, g.world, g.rank)) return false;
        for (int r = 0; r < g.world; ++r)
            if (shard_extent(g.n_vocab_all, g.world, r) <= 0 ||
                shard_extent(g.n_vocab_all, g.world, r) % 16 ||
                shard_begin(g.n_vocab_all, g.world, r) % 16) return false;
        return true;
    }
    static int64_t head_rows(const Geom& g) { return head_sharded(g) ? g.n_vocab : g.n_vocab_all; }

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup kv,
                 rad_kvgroup* qsa_bk, int64_t rotary_dim, rad_weight tok_embd, rad_weight lm_head,
                 const HyperConn::Config& hc, int draft_depth, const Wire& wire, const Src& src);
    void step(RadCtx* c, const RadBatch* batch) const;
};

inline int MtpHcBlock::declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup kv,
                               rad_kvgroup* qsa_bk, int64_t rotary_dim, rad_weight tok_embd,
                               rad_weight lm_head, const HyperConn::Config& hc, int draft_depth,
                               const Wire& wire, const Src& src) {
    g = geom; w = wire; layer = l; w_tok = tok_embd; w_lm = lm_head;
    rows = g.max_tok; depth = draft_depth;
    /* The pre-fc norm over the wide stream is grouped, one rsqrt per sub-stream, like every gated
     * residual here. A flat norm (ngroup = 1) fits the same [hc*n] gain and passes per-op checks,
     * but degrades MTP acceptance because each sub-stream must be normalised independently. */
    ngroup = hc.hc;
    if (rows <= 0 || !w_tok || !w_lm || hc.hc <= 1) return RAD_E_INVAL;
    if (!w.src || !w.hin || !w.hw || !w.e || !w.hout) return RAD_E_INVAL;
    const int64_t HN = hc.hc * g.n_embd;

    /* ---- the entry's four weights, all replicated: two gains over the replicated stream, and two
     * fc matrices whose column shard would save 13 MB per rank at an all-reduce per round. */
    const char* nph = nm.f("mtp.pre_fc_norm_hidden.weight");
    const char* npe = nm.f("mtp.pre_fc_norm_embedding.weight");
    const char* nfh = nm.f("mtp.fc_hidden.weight");
    const char* nfe = nm.f("mtp.fc_embedding.weight");
    RAD_ARCH_TRY(map_copy(b, nph, src.pre_norm_hidden));
    RAD_ARCH_TRY(map_copy(b, npe, src.pre_norm_embedding));
    RAD_ARCH_TRY(map_copy(b, nfh, src.fc_hidden));
    RAD_ARCH_TRY(map_copy(b, nfe, src.fc_embedding));
    /* The entry matrices are bf16 or E4M3 rows with a per-group scale (OPS.md's `fc` on
     * mtp_enter), declared over all planes at the codes' dtype; both must match. */
    const uint32_t fdt = weight_codes_dtype(b, nfh, RAD_BF16);
    if (weight_codes_dtype(b, nfe, RAD_BF16) != fdt || (fdt != RAD_BF16 && fdt != RAD_F8E4M3)) {
        fprintf(stderr, "radiance: the MTP head's fc_hidden is %s and fc_embedding %s; the entry "
                        "reads both as bf16 or both as E4M3 rows\n", rad_dtype_name(fdt),
                rad_dtype_name(weight_codes_dtype(b, nfe, RAD_BF16)));
        return RAD_E_DTYPE;
    }
    w_pre_h = decl_w(b, nph, RAD_F32, {HN}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_pre_e = decl_w(b, npe, RAD_F32, {g.n_embd}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                     grp_layer(l));
    w_fc_h  = decl_w(b, nfh, fdt, {g.n_embd, g.n_embd}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                     grp_layer(l));
    w_fc_e  = decl_w(b, nfe, fdt, {g.n_embd, g.n_embd}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                     grp_layer(l));
    if (!w_pre_h || !w_pre_e || !w_fc_h || !w_fc_e) return RAD_E_INVAL;

    /* Separate gather_rows and embed_lookup ops over the trunk's buffers and weights, because
     * they write different buffers and liveness comes from each op's read/write sets. */
    op_gather = rw(b, RAD_OP(b, "gather_rows",
                       RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", HN),
                                  RAD_STR("dtype", g.dtype)),
                       RAD_NOWEIGHTS),
                   {w.src}, {w.hin});
    op_embed = rw(b, RAD_OP(b, "embed_lookup",
                     RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n_embd", g.n_embd),
                                RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                RAD_INT("vocab_offset", g.vocab_off)),
                     RAD_WEIGHTS(w_tok)),
                 {}, {w.e});
    if (media) RAD_ARCH_TRY(mrows.declare(b, rows, g.n_embd, w.e));
    /* The trunk's table is vocab-sharded, so the lookup is partial and needs an exact
     * all-reduce. */
    if (g.world > 1)
        op_embed_ar = decl_all_reduce_exact(b, g, w.e, g.n_embd, rows, g.dtype);

    op_enter = rw(b, RAD_OP(b, "mtp_enter",
                     RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                RAD_INT("hc", hc.hc), RAD_F64("eps", g.eps),
                                RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd),
                                RAD_INT("ngroup", ngroup),
                                RAD_STR("fc", fdt == RAD_F8E4M3 ? "e4m3" : "bf16")),
                     RAD_WEIGHTS(w_pre_h, w_pre_e, w_fc_h, w_fc_e)),
                 {w.hin, w.e}, {w.hw});
    if (!op_gather || !op_embed || !op_enter) return RAD_E_INVAL;

    /* ---- the layer, as a trunk full-attention layer at index n_layer: gated residual, gated
     * attention with its indexer, gated residual, routed feed-forward. Declared in step()'s issue
     * order. */
    RAD_ARCH_TRY(hc_attn.declare(b, nm, g, nm.f("mtp.attn_hc"), hc, HyperConn::Wire{w.hw, w.x, w.inj},
                                 src.hc_attn));
    if (src.mlp.cfg.calib) {
        /* Only a BF16 source supplies domain-0 inputs for this calibration. The input
         * is replicated, so each TP rank records the same width and GPTQ sums them. */
        if (!src.mlp.cfg.expert_bf16 || !w.attn.h.x) return RAD_E_UNSUPPORTED;
        attn_gram_stem = nm.f("blk.%d.attn_qg", l);
        b_attn_gram = decl_b(b, nm.f("blk.%d.mtp_attn_gram", l), RAD_F32,
                             {g.n_embd, g.n_embd}, RAD_BUF_PERSIST);
        op_attn_gram = rw(b, RAD_OP(b, "gram_accum",
                              RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                         RAD_INT("group", RAD_SCALE_GROUP),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                          {w.attn.h.x, b_attn_gram}, {b_attn_gram});
        if (!b_attn_gram || !op_attn_gram) return RAD_E_INVAL;
    }
    RAD_ARCH_TRY(rad_bind_layer_kv(b, l, kv));
    attn.ar_out_take = hc_attn.ar_take();
    RAD_ARCH_TRY(attn.declare(b, nm, g, l, kv, rotary_dim, w.attn, src.attn,
                              false, false, kArNone, hc_attn.op_ar_write != 0));
    if (src.qsa.qk_proj)
        RAD_ARCH_TRY(qsa.declare(b, nm, g, l, src.qsa, w.qsa, w.attn.h, qsa_bk));
    /* ---- round 1's rows of a history pass (RadBatch::draft_out_ids), moved before the
     * feed-forward, which then runs on them only: gathered into `hin` and copied back to the
     * front of `hw` (an in-place gather could overwrite unread rows). */
    op_dsel = rw(b, RAD_OP(b, "gather_rows",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", HN),
                               RAD_STR("dtype", g.dtype)),
                    RAD_NOWEIGHTS),
                {w.hw}, {w.hin});
    op_dback = cast_op(b, g.max_logit_rows, HN, g.dtype, g.dtype, w.hin, w.hw);
    if (!op_dsel || !op_dback) return RAD_E_INVAL;

    /* The connection's read also writes the rotated expert input, as on the trunk. */
    HyperConn::Config mcfg = hc;
    HyperConn::Wire   mwire{w.hw, w.x, w.inj};
    if (src.mlp.cfg.expert_rot && !w.x.q8_rot) {
        mcfg.rotate = 1;
        mwire.rq = w.mlp.hr.cq();
        mwire.rs = w.mlp.hr.cs();
    }
    RAD_ARCH_TRY(hc_mlp.declare(b, nm, g, nm.f("mtp.ffn_hc"), mcfg, mwire, src.hc_mlp));
    mlp.ar_out_take = hc_mlp.ar_take();
    mlp.hr_in = mcfg.rotate != 0;
    RAD_ARCH_TRY(mlp.declare(b, nm, g, l, w.mlp, src.mlp, false, false, kArNone,
                             hc_mlp.op_ar_write != 0));
    /* The following write takes the MoE gather where it can, as on the trunk. */
    {
        HyperConn::GatherSrc gs{};
        gs.ye     = mlp.w.edn;
        gs.ew     = mlp.w.ew;
        gs.sorted = mlp.w.sorted;
        if (mlp.gfold) { gs.sh = mlp.w.sout; gs.sg = mlp.w.sgate; }
        gs.top_k  = mlp.c.top_k;
        gs.rows   = mlp.c.rows;
        RAD_ARCH_TRY(hc_mlp.declare_gather(b, gs));
        mlp.gather_out_rows  = hc_mlp.gather_rows;
        mlp.gather_out_rows6 = hc_mlp.gather_rows6;
    }

    /* ---- the carry (see the header: `mtp_enter` cannot run in place). */
    op_carry = cast_op(b, rows, HN, g.dtype, g.dtype, w.hw, w.hin);

    /* ---- the head's mixer: a connection with no write half that collapses the wide stream for
     * the lm_head, which reads bf16, so no fp8 codes. */
    {
        HyperConn::Config mc = hc;
        mc.inject = 0;
        mc.quant  = 0;
        HyperConn::Wire mixw{};
        mixw.h = w.hw; mixw.x.x = w.hout;      /* q/s deliberately absent */
        RAD_ARCH_TRY(mixer.declare(b, nm, g, nm.f("mtp.output_hc"), mc, mixw, src.hc_mix));
    }

    /* The trunk's lm_head over the head's hidden state, banded at the logits buffer's extent (one
     * row per drafting sequence). */
    op_logits = rw(b, RAD_OP(b, "logits_gemm",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                 RAD_INT("n_vocab", g.n_vocab),
                                 RAD_INT("n_embd", g.n_embd), RAD_STR("dtype", g.dtype)),
                      RAD_WEIGHTS(w_lm)),
                  {w.hout}, {w.logits});
    if (!op_carry || !op_logits) return RAD_E_INVAL;

    /* ---- The 2-bit draft head (rationale in rad_block_mtp_q.h): fewer bytes per draft round,
     * at the cost of acceptance only. */
    enum { MTP_W2_GROUP = 128 };
    /* R is kDraftTopR. It must also be at least 2: `ar_gather_2rank` needs rows of whole 16-byte
     * words and a pair is 8 bytes. The engine reads column 0 through `proposal_pitch`. */
    q2 = w.dq && w.ds && w.dsum && w.dlog && w.didx && w.dval;
    if (q2) {
        /* Vocab-parallel when possible (159 MB a round instead of 318). Bypassing the sampler, it
         * uses the same three ops as rad_block_dspark.h: a top-R reporting global ids, an
         * all_gather of (id, value) pairs, and a merge giving exactly the unsharded top-R. */
        const bool dh_shard = head_sharded(g) && w.dpair && w.dgath;
        const int  dh_split = dh_shard ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        const int64_t hrows = dh_shard ? g.n_vocab : g.n_vocab_all;
        /* Its own stored weight made from the trunk's lm_head by the recipe (`u2*f16+u8[1x128]`),
         * name map declared by mtp_draft_head_q2. The GEMM takes codes as one operand and the
         * scale/zero planes as the other. */
        const char* dhn = head_name(nm);
        RAD_ARCH_TRY(dhead.declare_weights(b, dhn, nm.f("mtp.draft_head.scale"),
                                           hrows, g.n_embd, dh_split, grp_layer(l)));
        if (dh_shard && g.world == 6) {
            /* TP6's ragged vocabulary shards: this rank's rows of the draft head. */
            RAD_ARCH_TRY(rad_weight_shard_span(b, dhead.w_dh, g.vocab_off, g.vocab_off + g.n_vocab));
            RAD_ARCH_TRY(rad_weight_shard_span(b, dhead.w_dhs, g.vocab_off, g.vocab_off + g.n_vocab));
        }
        RAD_ARCH_TRY(dhead.declare_gemm(b, g, g.max_logit_rows, hrows,
                                        w.hout, w.dq, w.ds, w.dsum, w.dlog));
        RAD_ARCH_TRY(dhead.topk.declare_topk(b, g, g.max_logit_rows, hrows, kDraftTopR,
                                             g.dtype, dh_shard, w.dlog, w.didx, w.dval, w.dpair));
        const bool rerank = dh_shard || g.world <= 1;
        if (rerank)
            RAD_ARCH_TRY(dhead.declare_rerank(b, g, g.max_logit_rows, kDraftTopR, g.n_vocab,
                                              dh_shard, w_lm, w.hout, w.didx, w.dval, w.dpair));
        RAD_ARCH_TRY(dhead.topk.declare_gather_merge(b, g, g.max_logit_rows, kDraftTopR,
                                                     g.dtype, w.dpair, w.dgath, w.didx, w.dval));
        /* The coupled proposal: one op a round, after the final rerank/merge, over the shortlist
         * whose column 0 is the proposal. Linear chains only: x is a token, while a tree reads
         * column 0 as a parent index. The engine refuses other drafters; this check keeps a
         * mismatched declaration from writing tokens into a tree plane. */
        if (w.couple_draws || w.couple_state) {
            if (!w.couple_draws || !w.couple_state || depth < 1 ||
                depth > RAD_MTP_COUPLE_MAX_ROUNDS || !dhead.op_drerank ||
                (g.world > 1 && !dhead.topk.op_merge))
                return RAD_E_UNSUPPORTED;
            for (int round = 1; round <= depth; ++round) {
                op_couple[round - 1] = rw(b, RAD_OP(b, "mtp_couple_propose",
                    /* The whole vocabulary: `row_topk` reports global ids and the merge keeps
                     * them, while `g.n_vocab` is this rank's shard. */
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs), RAD_INT("n_vocab", g.n_vocab_all),
                               RAD_INT("round", round), RAD_INT("max_rounds", depth)),
                    RAD_NOWEIGHTS),
                    { w.didx, w.dval, w.couple_draws }, { w.didx, w.couple_state });
                if (!op_couple[round - 1]) return RAD_E_INVAL;
            }
        }
    }
    /* Keep the carry `hin` live through the head's last op: it is written before the mixer and
     * lm_head run, and the planner could otherwise give its bytes to them (silently lowering
     * acceptance). */
    {
        rad_op last = op_logits;
        if (q2) last = dhead.topk.op_merge ? dhead.topk.op_merge
                     : dhead.op_drerank ? dhead.op_drerank : dhead.topk.op_topk;
        if (op_couple[0]) last = op_couple[depth - 1];
        if (rad_op_reads(b, last, &w.hin, 1) < 0) return RAD_E_INVAL;
    }
    return RAD_OK;
}

/* One pass of the head over the scheduler's batch for it: n_tok rows, `token_ids` already shifted
 * one position on (sched/batch.cpp, token_at), `positions` the head's indices, and the KV group
 * batch carrying each row's slot, so the attention layer needs no special case. */
inline void MtpHcBlock::step(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok;
    const int     r = batch->draft_pass;
    /* Expert calibration needs real draft-layer inputs, not the trunk's Hessian. In a
     * selected calibration layer, run the history's teacher-forced rows through the full
     * draft block before selecting the rows needed by the drafter. Normal inference and
     * a tap that has reached its target retain the ordinary history-only fast path. */
    const bool tap_history = r < 0 && mlp.c.calib && !mlp.calib_done;
    /* serial_batch names one trunk hidden row per history token. Refuse an incomplete
     * gather instead of silently calibrating stale hin rows if that contract changes. */
    if (tap_history && (batch->n_out != T || !batch->out_ids)) {
        rad_step_fail(c, "MTP calibration needs one trunk hidden row per history token");
        return;
    }

    /* The history pass continues from the trunk's wide stream; later rounds from the head's,
     * which the carry left in the same buffer. */
    if (r == 1) {
        rad_step_fail(c, "the MTP head was handed a draft-round-1 pass: that round is carried by "
                         "the history pass (RadBatch::draft_out_ids) and has no pass of its own");
        return;
    }
    if (r < 0 && batch->n_out > 0)
        RAD_ISSUE_N(c, op_gather, batch->n_out,
                    RAD_B(w.src), praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(w.hin, batch->n_out));

    RAD_ISSUE(c, op_embed, praw(batch->token_ids, RAD_I32, T), RAD_W(w_tok), brows(w.e, T));
    mrows.step(c, batch, w.e, T);
    if (op_embed_ar)
        RAD_ISSUE_N(c, op_embed_ar, (int64_t)T * g.n_embd, brows(w.e, T), RAD_NONE);

    RAD_ISSUE(c, op_enter, brows(w.hin, T), brows(w.e, T), RAD_W(w_pre_h), RAD_W(w_pre_e),
              RAD_W(w_fc_h), RAD_W(w_fc_e), brows(w.hw, T));

    hc_attn.read_pieces(c, T);
    if (tap_history && op_attn_gram && !attn_gram_done) {
        if (attn_gram_rows == 0)
            rad_memset_async(rad_buf_ptr(c, b_attn_gram), 0,
                             g.n_embd * g.n_embd * 4, rad_stream(c));
        RAD_ISSUE_N(c, op_attn_gram, T, brows(w.attn.h.x, T), RAD_NONE,
                    brows(b_attn_gram, g.n_embd));
        attn_gram_rows += T;
        if (attn_gram_rows >= calib_target()) {
            if (!calib_write(c, b_attn_gram, g.n_embd, attn_gram_rows, attn_gram_stem, 0)) {
                rad_step_fail(c, "MTP calibration could not write its attention input Gram");
                return;
            }
            attn_gram_done = true;
        }
    }

    /* A history pass with no drafting rows (every prefill chunk but a prompt's last) only stores
     * the head's state: K and V, and the indexer's block keys and tail. `n_draft_out` is the same
     * on every rank, so skipped collectives match. */
    if (r < 0 && batch->n_draft_out <= 0 && !tap_history) {
        qsa.store(c, attn.w.h, batch);
        attn.store_kv(c, batch);
        return;
    }

    /* The indexer runs first because the attention reads its selection; `w.h` is already final,
     * written by the connection above. */
    qsa.step(c, attn.w.h, batch, qsa_win_cu, attn.qsa_use(batch));
    attn.step(c, batch);

    hc_attn.write(c, T, 0, T);

    /* A history pass with drafting rows continues on those rows alone (round 1): they are moved
     * to the front of `hw` and the rest of the head runs over them. */
    int64_t L = T;                      /* the rows the stream goes on with */
    if (r < 0 && !tap_history) {
        L = batch->n_draft_out;
        RAD_ISSUE_N(c, op_dsel, L, RAD_B(w.hw), praw(batch->draft_out_ids, RAD_I32, L),
                    brows(w.hin, L));
        RAD_ISSUE_N(c, op_dback, L, brows(w.hin, L), brows(w.hw, L));
    }

    hc_mlp.read_pieces(c, L);
    mlp.step_rows(c, L);
    hc_mlp.write(c, L, 0, L);

    if (tap_history) {
        /* History-only chunks have no proposal. For the last chunk, select the same
         * round-1 rows the ordinary path would have selected before its feed-forward. */
        L = batch->n_draft_out;
        if (L <= 0) return;
        RAD_ISSUE_N(c, op_dsel, L, RAD_B(w.hw), praw(batch->draft_out_ids, RAD_I32, L),
                    brows(w.hin, L));
        RAD_ISSUE_N(c, op_dback, L, brows(w.hin, L), brows(w.hw, L));
    }

    /* The carry, only if a later round reads it: a history pass is round 1, followed by round 2
     * when depth > 1; the last round is followed by a trunk step. */
    if (r < 0 ? depth > 1 : r < depth)
        RAD_ISSUE_N(c, op_carry, L, brows(w.hw, L), brows(w.hin, L));

    mixer.read(c, L, 0, L);
    if (q2) {
        dhead.step_logits(c, L, w.hout, w.dq, w.ds, w.dsum, w.dlog);
        dhead.step_topk_rerank_merge(c, L, w.hout, w.dlog, w.didx, w.dval, w.dpair, w.dgath, w_lm);
        /* After the final reranked shortlist: column 0 is what ADV_TAKE reads, and a sampled row
         * replaces it with its x. Round 1 runs in the history pass (r < 0), later rounds in their
         * own passes. */
        if (op_couple[0]) {
            const int round = r < 0 ? 1 : r;
            if (round < 1 || round > depth) {
                rad_step_fail(c, "MTP coupled round exceeds the declared draft depth");
                return;
            }
            RAD_ISSUE_N(c, op_couple[round - 1], L, brows(w.didx, L), brows(w.dval, L),
                        praw(batch->seq_ids, RAD_I32, batch->n_seq),
                        brows(w.couple_draws, L), RAD_B(w.couple_state));
        }
    } else {
        RAD_ISSUE_N(c, op_logits, L, brows(w.hout, L), RAD_W(w_lm), brows(w.logits, L));
    }
}

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_MTP_HC_H */
