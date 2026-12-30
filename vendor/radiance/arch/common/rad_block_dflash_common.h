/* rad_block_dflash_common.h -- shared machinery for DFlash (v1/DSpark) and DFlash2 drafters.
 *
 * Factors the encoding/meta/tap helpers, KV/RoPE/rmsnorm/quant/embed/attn/selector op builders,
 * and shared context-pass / DraftHeadQ2 helpers used identically by rad_block_dflash1.h and
 * rad_block_dflash2.h.
 */
#ifndef RAD_BLOCK_DFLASH_COMMON_H
#define RAD_BLOCK_DFLASH_COMMON_H

#include "rad_arch.h"
#include "rad_draft_head.h"
#include "rad_linear.h"

#include <climits>
#include <cstdio>
#include <cstring>
#include <initializer_list>

namespace rad {
namespace arch {

/* Block fp8 as libr4d's fp8a8 GEMMs read it: fp8_e4m3 codes, a bf16 scale per 128x128 block. */
inline bool block_fp8_128(const RadEncoding& e) {
    const RadEncPlane* sc = rad_enc_plane(&e, "scale");
    return rad_enc_is(&e, "affine") && e.n_planes == 2 && !e.transform[0] &&
           e.plane[0].dtype == RAD_F8E4M3 && sc && sc->dtype == RAD_BF16 &&
           sc->block[0] == RAD_SCALE_GROUP && sc->block[1] == RAD_SCALE_GROUP;
}

/* Int8 on the w8a8 grid: i8 codes and an f16 scale per [1 x 128], no transform. */
inline bool linear_w8a8(const RadEncoding& e) {
    if (!rad_enc_is(&e, "affine") || e.n_planes != 2 || e.transform[0]) return false;
    const RadEncPlane* sc = rad_enc_plane(&e, "scale");
    return e.plane[0].dtype == RAD_I8 && e.plane[0].block[1] == 1 && sc && sc->dtype == RAD_F16 &&
           sc->block[0] == 1 && sc->block[1] == RAD_SCALE_GROUP;
}

/* Which DFlash drafter the container carries under `draft.`: 1 = v1, 2 = DFlash2, 0 = none. */
inline int dflash_kind(const RadModelMeta* meta) {
    const char* da = rad_meta_gets(meta, "draft.architectures", "");
    if (!da || !std::strstr(da, "DFlash")) return 0;
    return std::strstr(da, "DFlash2") ? 2 : 1;
}

/* The block a DFlash checkpoint was trained at, 0 where it states none. */
inline long long dflash_block(const RadModelMeta* meta) {
    long long bs = rad_meta_geti(meta, "draft.block_size", 0);
    if (bs <= 0) bs = rad_meta_geti(meta, "draft.dflash_config.block_size", 0);
    return bs > 0 ? bs : 0;
}

inline long long dflash_meta_geti(const RadModelMeta* meta, const char* key,
                                  long long dflt, bool speculators) {
    char k[160];
    if (speculators) {
        std::snprintf(k, sizeof k, "draft.%s", key);
        const long long v = rad_meta_geti(meta, k, LLONG_MIN);
        if (v != LLONG_MIN) return v;
    }
    std::snprintf(k, sizeof k, "draft.dflash_config.%s", key);
    return rad_meta_geti(meta, k, dflt);
}

inline RadOperand wrow_slice(rad_weight h, int64_t first, int64_t n, int64_t pitch) {
    RadOperand o = RAD_W(h);
    o.offset = first * pitch;
    o.rows   = n;
    return o;
}

inline int dflash_probe_i8(RadBuilder* b, Names& nm, const char* pfx, const char* ck,
                           bool* i8, int64_t* g8) {
    const char* fwn = nm.f("%s.fc.weight", pfx);
    RAD_ARCH_TRY(map_linear(b, fwn, { nm.ckpt("%s.fc.weight", ck) }));
    RadEncoding fe{};
    *i8 = weight_enc(b, fwn, &fe) && linear_is_w8h(fe);
    *g8 = *i8 ? linear_w8h_group(fe) : (int64_t)RAD_SCALE_GROUP;
    return RAD_OK;
}

inline rad_op dflash_decl_rmsnorm(RadBuilder* b, const Geom& g, int64_t rows, int64_t n,
                                  double wadd, const char* dtype, rad_weight w,
                                  rad_buf in, rad_buf out, double mult = 1.0) {
    if (mult != 1.0)
        return rw(b, RAD_OP(b, "rmsnorm",
                     RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                RAD_F64("eps", g.eps), RAD_F64("wadd", wadd),
                                RAD_F64("mult", mult), RAD_STR("dtype", dtype)),
                     RAD_WEIGHTS(w)), {in}, {out});
    return rw(b, RAD_OP(b, "rmsnorm",
                 RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                            RAD_F64("eps", g.eps), RAD_F64("wadd", wadd),
                            RAD_STR("dtype", dtype)),
                 RAD_WEIGHTS(w)), {in}, {out});
}

inline rad_op dflash_decl_quant(RadBuilder* b, const char* qop, int64_t rows, int64_t n,
                                int64_t grp, const char* dtype,
                                rad_buf in, rad_buf q, rad_buf s) {
    return rw(b, RAD_OP(b, qop,
                 RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                            RAD_INT("group", grp), RAD_STR("dtype", dtype)),
                 RAD_NOWEIGHTS), {in}, {q, s});
}

inline rad_op dflash_decl_rope(RadBuilder* b, const Geom& g, int64_t rows, int64_t nh,
                               rad_buf buf, bool partial = false, int64_t rot = 0) {
    if (partial)
        return rw(b, decl_rope(b, g, rows, g.head_dim, nh, 0, rot, "neox"), {buf}, {buf});
    return rw(b, decl_rotary(b, g, "rope",
                     RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", g.head_dim),
                                RAD_INT("n_head", nh), RAD_INT("n_head_kv", 0),
                                RAD_F64("theta", g.theta), RAD_F64("scale", g.rope_scale),
                                RAD_STR("mode", "neox")),
                     RAD_NOWEIGHTS), {buf}, {buf});
}

inline rad_op dflash_decl_kv_store(RadBuilder* b, const Geom& g, rad_kvgroup kv, int64_t rows,
                                   int64_t n_head_kv, rad_buf kb, rad_buf vb) {
    return rw(b, RAD_OP(b, "kv_store",
                 RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", g.head_dim),
                            RAD_INT("n_head_kv", n_head_kv),
                            RAD_INT("block_size", rad_kv_block_size(b, kv)),
                            RAD_STR("kv_dtype", g.kv_dtype)),
                 RAD_NOWEIGHTS), {kb, vb}, {});
}

inline rad_op dflash_decl_embed(RadBuilder* b, const Geom& g, int64_t rows, double escale,
                                const char* dtype, rad_weight w_tok, rad_buf dst) {
    if (escale != 1.0)
        return rw(b, RAD_OP(b, "embed_lookup",
                     RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n_embd", g.n_embd),
                                RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", dtype),
                                RAD_INT("vocab_offset", g.vocab_off), RAD_F64("mult", escale)),
                     RAD_WEIGHTS(w_tok)), {}, {dst});
    return rw(b, RAD_OP(b, "embed_lookup",
                 RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n_embd", g.n_embd),
                            RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", dtype),
                            RAD_INT("vocab_offset", g.vocab_off)),
                 RAD_WEIGHTS(w_tok)), {}, {dst});
}

inline rad_op dflash_decl_attn_paged(RadBuilder* b, const Geom& g, int64_t block, int causal,
                                     int64_t window, rad_buf qb, rad_buf ab,
                                     rad_weight w_sink = 0) {
    if (w_sink)
        return rw(b, RAD_OP(b, "attn_paged_sink",
                     RAD_PARAMS(RAD_RANGE("q_len", 1, block), RAD_INT("head_dim", g.head_dim),
                                RAD_INT("gqa", g.gqa()), RAD_INT("causal", causal),
                                RAD_INT("window", window), RAD_INT("n_head", g.n_head),
                                RAD_INT("block_size", RAD_KV_BLOCK),
                                RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                                RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                     RAD_WEIGHTS(w_sink)), {qb}, {ab});
    return rw(b, RAD_OP(b, "attn_paged",
                 RAD_PARAMS(RAD_RANGE("q_len", 1, block), RAD_INT("head_dim", g.head_dim),
                            RAD_INT("gqa", g.gqa()), RAD_INT("causal", causal),
                            RAD_INT("window", window), RAD_INT("n_head", g.n_head),
                            RAD_INT("block_size", RAD_KV_BLOCK),
                            RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                            RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                 RAD_NOWEIGHTS), {qb}, {ab});
}

inline rad_op dflash_decl_select(RadBuilder* b, const Geom& g, int64_t steps, int64_t top_k,
                                 int64_t rank, int64_t stride, rad_weight w_pred,
                                 rad_weight w_succ, std::initializer_list<rad_buf> reads,
                                 rad_buf tokens) {
    return rw(b, RAD_OP(b, "dflash_select",
                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs), RAD_INT("steps", steps),
                            RAD_INT("top_k", top_k), RAD_INT("rank", rank),
                            RAD_INT("n_vocab", g.n_vocab_all),
                            RAD_INT("anchor_stride", stride), RAD_STR("dtype", g.dtype)),
                 RAD_WEIGHTS(w_pred, w_succ)), reads, {tokens});
}

inline rad_op dflash_decl_tree(RadBuilder* b, const Geom& g, int64_t steps, int64_t top_k,
                               int64_t rank, int64_t stride, int64_t nodes, double temp,
                               rad_weight w_pred, rad_weight w_succ,
                               std::initializer_list<rad_buf> reads,
                               rad_buf tokens, rad_buf parents) {
    const rad_op h = RAD_OP(b, "dflash_tree",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs), RAD_INT("steps", steps),
                                       RAD_INT("top_k", top_k), RAD_INT("rank", rank),
                                       RAD_INT("n_vocab", g.n_vocab_all),
                                       RAD_INT("anchor_stride", stride),
                                       RAD_INT("nodes", nodes), RAD_F64("temp", temp),
                                       RAD_STR("dtype", g.dtype)),
                            RAD_WEIGHTS(w_pred, w_succ));
    return (h && rad_op_resolved(b, h)) ? rw(b, h, reads, {tokens, parents}) : (rad_op)0;
}

inline void dflash_decl_act_pair(RadBuilder* b, Names& nm, const char* qname, const char* sname,
                                 uint32_t dqt, int64_t dqg, int64_t rows, int64_t cols,
                                 rad_buf* q, rad_buf* s) {
    *q = decl_b(b, nm.f("%s", qname), dqt,     {rows, cols});
    *s = decl_b(b, nm.f("%s", sname), RAD_F32, {rows, (cols + dqg - 1) / dqg});
}

inline int dflash_decl_drafter(RadBuilder* b, const char* name, int depth, int64_t block,
                               rad_buf proposal, int64_t pitch, int64_t window,
                               int32_t mask_token, const char* log_prefix) {
    if (mask_token < 0) {
        fprintf(stderr, "%s: the %s checkpoint declares no mask_token_id\n", log_prefix, name);
        return RAD_E_FORMAT;
    }
    RadDrafterDecl drf{};
    drf.name           = name;
    drf.kind           = RAD_DRAFT_BLOCK;
    drf.depth          = depth;
    drf.block          = block;
    drf.proposal       = proposal;
    drf.proposal_pitch = pitch;
    drf.window         = window;
    drf.mask_token     = mask_token;
    return rad_declare_drafter(b, &drf);
}

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_DFLASH_COMMON_H */
