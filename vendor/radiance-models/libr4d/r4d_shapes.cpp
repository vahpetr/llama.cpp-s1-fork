/* r4d_shapes.cpp -- libr4d RadShapeFn hooks.
 * Shared host implementation lives in kernelcommon/rad_gpu_shapes.h. */

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "r4d_plugin.h"
#include "rad_sample.h"
#include "rad_kv_fp8.h"

#define RAD_SHAPES_PFX    r4d
#define RAD_SHAPES_UPFX   R4D
#define RAD_SHAPES_IS_R4D 1

#include "rad_gpu_shapes.h"

/* DeepSeek-V4.1's ops and the GEMMs over llama.cpp's native blocks, using the helpers above. */
#define R4D_PICK RAD_SHAPE_PICK
#include "r4d_ds41_elem_shapes.inc"
#include "r4d_ds41_sparse_shapes.inc"
#include "r4d_ds41_ggml_shapes.inc"
#include "r4d_ds41_walk_shapes.inc"

/* had_rotate: libref's ref_had_rotate_shape, x, the signs (one i8 a column), y. */
extern "C" int r4d_shape_had_rotate(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), blk = pi(p, n_p, "block");
    if (M <= 0 || n <= 0 || blk < 2 || (blk & (blk - 1)) || n % blk) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, n), opd((uint32_t)RAD_I8, 1, n), opd(D, M, n) };
    R4D_PICK(l);
}

/* Decompressed MLA prefill ops (Ling-3.0, bailing_hybrid). */
extern "C" int r4d_shape_mla_expand_paged(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), L = pi(p, n_p, "latent_dim"),
                  R = pi(p, n_p, "rope_dim"), bs = pi(p, n_p, "block_size"),
                  off = pi(p, n_p, "offset", 0), ns = pi(p, n_p, "n_seq", 1);
    if (M <= 0 || h <= 0 || L <= 0 || R <= 0 || bs <= 0 || off < 0 || ns <= 0)
        return RAD_E_UNSUPPORTED;
    const int64_t blocks = (off + M + bs - 1) / bs;
    const int64_t pages = ns * ((M + bs - 1) / bs);
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, blocks, 1, bs, L + R),
                                opd_idx(ns, blocks, blocks),
                                opd_idx(ns, 0, 0, off + M),
                                opd((uint32_t)RAD_BF16, h * 256, L),
                                opd((uint32_t)RAD_BF16, pages, h, bs, 512),
                                opd_idx(2, 0, off + M),
                                opd_idx(ns, 0, 0, M) };
    R4D_PICK(list);
}
extern "C" int r4d_shape_mla_gate_slice(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), d = pi(p, n_p, "in_dim");
    if (M <= 0 || h <= 0 || d <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, h, d), opd_none(),
                                opd((uint32_t)RAD_BF16, M, h, 128) };
    R4D_PICK(list);
}
extern "C" int r4d_shape_mla_q_pack(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads");
    if (M <= 0 || h <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, h * 128),
                                opd((uint32_t)RAD_BF16, M, h * 64),
                                opd((uint32_t)RAD_BF16, M, h * 256) };
    R4D_PICK(list);
}
extern "C" int r4d_shape_mla_expand_rows(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), L = pi(p, n_p, "latent_dim"),
                  R = pi(p, n_p, "rope_dim"), bs = pi(p, n_p, "block_size", 16),
                  ns = pi(p, n_p, "n_seq", 1);
    if (M <= 0 || h <= 0 || L <= 0 || R <= 0 || bs <= 0 || ns <= 0) return RAD_E_UNSUPPORTED;
    const int64_t pages = ns * ((M + bs - 1) / bs);
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, L + R),
                                opd((uint32_t)RAD_BF16, h * 256, L),
                                opd_idx(ns + 1, 0, M, -1, RAD_OPD_F_IDX_CU),
                                opd((uint32_t)RAD_BF16, pages, h, bs, 512),
                                opd_idx(ns, pages, pages) };
    R4D_PICK(list);
}
extern "C" int r4d_shape_attn_partial(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), d = pi(p, n_p, "head_dim"),
                  bs = pi(p, n_p, "block_size"), ns = pi(p, n_p, "n_seq", 1);
    if (M <= 0 || h <= 0 || d <= 0 || bs <= 0 || ns <= 0) return RAD_E_UNSUPPORTED;
    int64_t ctx = pi(p, n_p, "ctx", 0);
    if (ctx < M) ctx = M;
    const int64_t nblk = (ctx + bs - 1) / bs;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, h, d),
                                opd((uint32_t)RAD_BF16, nblk, h, bs, 2 * d),
                                opd_idx(ns, nblk, nblk),
                                opd_idx(ns, 0, 0, ctx),
                                opd_idx(ns + 1, 0, M, -1, RAD_OPD_F_IDX_CU),
                                opd((uint32_t)RAD_F32, M * h * (d + 2)) };
    R4D_PICK(list);
}
extern "C" int r4d_shape_attn_partial_merge(const RadParam* p, int n_p, int operand,
                                            RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), d = pi(p, n_p, "head_dim");
    if (M <= 0 || h <= 0 || d <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_F32, M * h * (d + 2)),
                                opd((uint32_t)RAD_F32, M * h * (d + 2)) };
    R4D_PICK(list);
}
extern "C" int r4d_shape_attn_combine(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), d = pi(p, n_p, "head_dim");
    if (M <= 0 || h <= 0 || d <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_F32, M * h * (d + 2)),
                                opd((uint32_t)RAD_BF16, M, h, d) };
    R4D_PICK(list);
}

/* Fused QSA key-side pass: k [M, n], pos [M], cu [seqs+1], state [seqs, 1, ring, n],
 * sidx [seqs, 1], bt [seqs, blocks], w [n] f32, rope [3, M] (optional), page [work],
 * bpos [work] or [work, 3], nc [seqs], cache [blocks, n]. */
extern "C" int r4d_shape_qsa_work_bkey_tail(const RadParam* p, int n_p, int operand,
                                            RadOpdDesc* out) {
    const int64_t M     = pi(p, n_p, "M");
    const int64_t n     = pi(p, n_p, "n");
    const int64_t ratio = pi(p, n_p, "ratio", 4);
    const int64_t ring  = pi(p, n_p, "ring", ratio);
    const int64_t seqs  = pi(p, n_p, "seqs", 1);
    int64_t       work  = pi(p, n_p, "work", 0);
    if (M <= 0 || n <= 0 || ratio <= 0 || ring < ratio || seqs <= 0) return RAD_E_UNSUPPORTED;
    if (work < seqs) work = (M + ratio - 1) / ratio + seqs;
    const int64_t blocks = std::max<int64_t>(work, M);
    const char* mode = r4d_pgets(p, n_p, "mode");
    const bool mc = mode && (std::strcmp(mode, "mrope") == 0 || std::strcmp(mode, "imrope") == 0 ||
                             std::strcmp(mode, "imrope_gptj") == 0);
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc list[] = {
        opd(D, M, n),
        opd_idx(M, 0, blocks * ratio),
        opd_idx(seqs + 1, 0, M + 1, -1, RAD_OPD_F_IDX_CU),
        opd(D, seqs, 1, ring, n),
        opd_idx(seqs, 1, seqs),
        opd_idx(seqs, blocks, blocks),
        opd((uint32_t)RAD_F32, n),
        mc ? opd_idx(3, M, blocks * ratio) : opd_none(),
        opd((uint32_t)RAD_I32, work),
        mc ? opd((uint32_t)RAD_I32, work, 3) : opd((uint32_t)RAD_I32, work),
        opd((uint32_t)RAD_I32, seqs),
        opd(D, blocks, n),
    };
    R4D_PICK(list);
}

/* Fused DFlash2 prepare conv + 128-wide FWHT + i8g quantisation:
 * x [T, H], delta [T, taps*NG], base [taps, H], q [T, H] i8, scale [T, H/group] f32. */
extern "C" int r4d_shape_dflash_conv_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                   RadOpdDesc* out) {
    const int64_t T    = pi(p, n_p, "T");
    const int64_t H    = pi(p, n_p, "hidden_size");
    const int64_t taps = pi(p, n_p, "taps");
    const int64_t NG   = pi(p, n_p, "NG");
    const int64_t grp  = pi(p, n_p, "group", 128);
    if (T <= 0 || H <= 0 || taps <= 0 || NG <= 0 || grp <= 0 || (H % grp) != 0)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc list[] = {
        opd(D, T, H),
        opd(D, T, taps * NG),
        opd(D, taps, H),
        opd((uint32_t)RAD_I8, T, H),
        opd((uint32_t)RAD_F32, T, H / grp),
    };
    R4D_PICK(list);
}

/* Fused DFlash2 finish conv + in-place residual add + RMSNorm:
 * src [T, H], delta [T, taps*NG], base [taps, H], x [T, H], w [H] f32, y [T, H]. */
extern "C" int r4d_shape_dflash_conv_add_rmsnorm(const RadParam* p, int n_p, int operand,
                                                 RadOpdDesc* out) {
    const int64_t T    = pi(p, n_p, "T");
    const int64_t H    = pi(p, n_p, "hidden_size");
    const int64_t taps = pi(p, n_p, "taps");
    const int64_t NG   = pi(p, n_p, "NG");
    if (T <= 0 || H <= 0 || taps <= 0 || NG <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc list[] = {
        opd(D, T, H),
        opd(D, T, taps * NG),
        opd(D, taps, H),
        opd(D, T, H),
        opd((uint32_t)RAD_F32, H),
        opd(D, T, H),
    };
    R4D_PICK(list);
}

/* ================================================================== Hy4-Flash RDNA4 shapes */
#ifndef R4D_FP8_BLOCK
#define R4D_FP8_BLOCK 128
#endif

#include "r4d_row_i8_geom.h"
static int shape_qsa_norm_work_pool_tail(const RadParam* p, int n_p, int operand, RadOpdDesc* out,
                                         bool fp8) {
    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    const int64_t r = pi(p, n_p, "ratio", 4);
    const int64_t g = pi(p, n_p, "ring", r);
    const int64_t s = pi(p, n_p, "seqs", 1);
    const int64_t W = pi(p, n_p, "work", 1);
    if (n <= 0 || r <= 0 || g < r || s <= 0 || W <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const char* mode = rad_param_gets(p, n_p, "mode", "gptj");
    const bool im = !std::strcmp(mode, "imrope") || !std::strcmp(mode, "imrope_gptj");
    const RadOpdDesc l[] = {
        opd(D, M, n),
        opd_idx(M, 1, M, -1, RAD_OPD_F_IDX_CU),
        opd_idx(s + 1, 1, M + 1, -1, RAD_OPD_F_IDX_CU),
        opd(D, s, 1, g, n),
        opd_idx(s, 1, s),
        opd_idx(s, W, W),
        opd((uint32_t)RAD_F32, n, n),
        opd((uint32_t)RAD_F32, n, n),
        opd((uint32_t)RAD_F32, r, n),
        opd((uint32_t)RAD_F32, n),
        im ? opd_idx(3, M, M) : opd_none(),
        opd((uint32_t)RAD_I32, W),
        im ? opd_idx(W, 3, M) : opd_idx(W, 0, M),
        opd((uint32_t)RAD_I32, s),
        fp8 ? opd((uint32_t)RAD_U8, W, 1, r, 34) : opd(D, W, 1, r, n / r),
        opd((uint32_t)RAD_F32, n),
    };
    R4D_PICK(l);
}


extern "C" int r4d_shape_attn_kv_sink(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), N = pi(p, n_p, "N"), h = pi(p, n_p, "heads"),
                  d = pi(p, n_p, "head_dim");
    if (M <= 0 || h <= 0 || d <= 0 || N < M) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_BF16, M, h, d),
        opd((uint32_t)RAD_BF16, N, h, d),
        opd((uint32_t)RAD_BF16, N, h, d),
        opd_idx(2, 0, M, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd_idx(2, 0, N, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd((uint32_t)RAD_F32, h),
        opd((uint32_t)RAD_BF16, M, h, d),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_dfly_sel(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), blocks = pi(p, n_p, "blocks"), bin = pi(p, n_p, "blocks_in"),
                  ratio = pi(p, n_p, "ratio");
    long long r2 = 0, sb = 0;
    if (M <= 0 || blocks <= 0 || bin <= 0 || ratio <= 0 || blocks < bin + 2 ||
        !r4d_mul_ok(2LL, ratio, &r2))
        return RAD_E_UNSUPPORTED;
    const int64_t S = std::max<int64_t>(1, std::min<int64_t>(pi(p, n_p, "seqs", 1), M));
    if (!r4d_mul_ok(S, blocks, &sb)) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd_idx(M, bin, sb),                          /* sel -- page ids, by trunk row */
        opd_idx(M, 0, bin + 1),                       /* nsel -- 0 .. blocks_in */
        opd_idx(S, 0, M),                             /* src -- trunk rows */
        opd_idx(S, blocks, sb),                       /* bt -- page ids */
        opd_idx(M, 0, r2),                            /* pos */
        opd_idx(S + 1, 0, 0, -1, RAD_OPD_F_IDX_CU),   /* cu */
        opd((uint32_t)RAD_I32, M, blocks),
        opd((uint32_t)RAD_I32, M),
        opd((uint32_t)RAD_I32, M),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_engram_gate(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    long long hcn = 0;
    if (!r4d_mul_ok(hc, n, &hcn)) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, hcn), opd(D, M, n), opd_idx(M, 0, 0, 1), opd(D, hcn),
        opd(D, hcn), opd(D, n), opd(D, hcn), opd(D, M, hcn) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_engram_gate_ihc_attn(const RadParam* p, int n_p, int operand,
                                              RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc"),
                  rows = pi(p, n_p, "rows"), group = pi(p, n_p, "group", 0);
    if (M <= 0 || n <= 0 || hc < 1 || (rows != hc && rows != 2 * hc)) return RAD_E_UNSUPPORTED;
    if (group != 0 && (group != R4D_FP8_BLOCK || (n % R4D_FP8_BLOCK) != 0))
        return RAD_E_UNSUPPORTED;
    long long hcn = 0;
    if (!r4d_mul_ok(hc, n, &hcn)) return RAD_E_UNSUPPORTED;
    const bool post = rows == 2 * hc;
    const bool codes = group == R4D_FP8_BLOCK;
    const uint32_t D = dt_act(p, n_p, "dtype"), F = (uint32_t)RAD_F32;
    const RadOpdDesc l[] = { opd(D, M, hcn), opd(D, M, n), opd_idx(M, 0, 0, 1), opd(D, hcn),
        opd(D, hcn), opd(D, n), opd(D, hcn), opd(D, M, hcn), opd(F, rows, hcn),
        opd(F, post ? 2 : 1), opd(F, rows), opd(F, n), opd(D, M, n),
        post ? opd(F, M, hc) : opd_none(), opd(D, M, n),
        codes ? opd((uint32_t)RAD_I8, M, n) : opd_none(),
        codes ? opd(F, M, n / R4D_FP8_BLOCK) : opd_none() };
    R4D_PICK(l);
}

extern "C" int r4d_shape_engram_ids(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), heads = pi(p, n_p, "heads"), ngram = pi(p, n_p, "ngram"),
                  msize = pi(p, n_p, "map_size");
    if (ngram < 2 || ngram > 8 || heads < 1 || heads % (ngram - 1) || msize < 1)
        return RAD_E_UNSUPPORTED;
    const int64_t ctx = ngram - 1, depth = ctx - 1 + M;
    auto idx64 = [](int64_t n, int64_t max, int64_t konst) {
        RadOpdDesc d = opd((uint32_t)RAD_I64, n);
        d.fill = RAD_FILL_INDEX;
        d.idx_max = max;
        d.idx_const = konst;
        return d;
    };
    const RadOpdDesc l[] = { opd_idx(M, 0, msize), opd_idx(1, depth, msize),
        opd_idx(2, 0, M, -1, RAD_OPD_F_IDX_CU), opd_idx(M, 0, 0, 1 << 20),
        opd_idx(msize, 0, 1000), idx64(ngram, 0, 1000003), idx64(heads, 0, 997),
        idx64(heads, 0, -1), opd_idx(1, 0, 0, M), opd_none(), opd((uint32_t)RAD_I32, M, heads),
        opd((uint32_t)RAD_I32, M), opd_none() };
    R4D_PICK(l);
}

extern "C" int r4d_shape_engram_ids_multi(const RadParam* p, int n_p, int operand,
                                          RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), heads = pi(p, n_p, "heads"), ngram = pi(p, n_p, "ngram"),
                  msize = pi(p, n_p, "map_size"), n_layers = pi(p, n_p, "n_layers");
    if (ngram < 2 || ngram > 8 || heads < 1 || heads % (ngram - 1) || msize < 1 || n_layers < 1)
        return RAD_E_UNSUPPORTED;
    long long nlm = 0;
    if (!r4d_mul_ok(n_layers, M, &nlm)) return RAD_E_UNSUPPORTED;
    const int64_t ctx = ngram - 1, depth = ctx - 1 + M;
    auto idx64_2d = [](int64_t n0, int64_t n1, int64_t max, int64_t konst) {
        RadOpdDesc d = opd((uint32_t)RAD_I64, n0, n1);
        d.fill = RAD_FILL_INDEX;
        d.idx_max = max;
        d.idx_const = konst;
        return d;
    };
    const RadOpdDesc l[] = { opd_idx(M, 0, msize), opd_idx(1, depth, msize),
        opd_idx(2, 0, M, -1, RAD_OPD_F_IDX_CU), opd_idx(M, 0, 0, 1 << 20),
        opd_idx(n_layers, msize, 1000), idx64_2d(n_layers, ngram, 0, 1000003),
        idx64_2d(n_layers, heads, 0, 997), idx64_2d(n_layers, heads, 0, -1),
        opd_idx(1, 0, 0, M), opd_none(), opd((uint32_t)RAD_I32, nlm, heads),
        opd((uint32_t)RAD_I32, M), opd_none() };
    R4D_PICK(l);
}

extern "C" int r4d_shape_engram_norm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), H = pi(p, n_p, "heads"), n = pi(p, n_p, "n");
    long long hn = 0;
    if (!r4d_mul_ok(H, n, &hn)) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, hn), opd(D, hn), opd(D, M, hn) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_gate_mul(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n), opd(D, M, n) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_ihc_post(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    long long hcn = 0;
    if (!r4d_mul_ok(hc, n, &hcn)) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, n), opd((uint32_t)RAD_F32, M, hc), opd(D, M, hcn) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_ihc_pre(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc"),
                  rows = pi(p, n_p, "rows");
    long long hcn = 0, hc2 = 0;
    if (hc < 1 || !r4d_mul_ok(2LL, hc, &hc2) || (rows != hc && rows != hc2) ||
        !r4d_mul_ok(hc, n, &hcn))
        return RAD_E_UNSUPPORTED;
    const bool post = rows == hc2;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, hcn), opd((uint32_t)RAD_F32, rows, hcn),
        opd((uint32_t)RAD_F32, post ? 2 : 1), opd((uint32_t)RAD_F32, rows), opd(D, M, n),
        post ? opd((uint32_t)RAD_F32, M, hc) : opd_none() };
    R4D_PICK(l);
}

extern "C" int r4d_shape_mla_attn_paged_sink(const RadParam* p, int n_p, int operand,
                                             RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), L = pi(p, n_p, "latent_dim"),
                  R = pi(p, n_p, "rope_dim"), bs = pi(p, n_p, "block_size");
    if (M <= 0 || h <= 0 || L <= 0 || R <= 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    /* The cache row: bf16's L + R columns, or, the int8 latent row's bytes, which the
     * readers of r4d_mla_sink.hip take at `kv_dtype i8` (kv_store_i8 writes them). */
    const uint32_t KV = dt_act(p, n_p, "kv_dtype");
    int64_t kvrow = L + R;
    if (KV == (uint32_t)RAD_I8) {
        kvrow = r4d_row_i8::row_elems((L + R) / 2, R);
        if (kvrow <= 0) return RAD_E_UNSUPPORTED;
    }
    int64_t ctx = pi(p, n_p, "ctx", 0);
    if (ctx < M) ctx = M;
    const int64_t blocks = (ctx + bs - 1) / bs;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, h, L),
                                opd((uint32_t)RAD_BF16, M, h, R),
                                opd(KV, blocks, 1, bs, kvrow),
                                opd_idx(1, blocks, blocks),
                                opd_idx(1, 0, 0, ctx),
                                opd_idx(2, 0, M + 1, -1, (uint32_t)RAD_OPD_F_IDX_CU),
                                opd((uint32_t)RAD_F32, h),
                                opd((uint32_t)RAD_BF16, M, h, L),
                                /* the folded rotary's positions (optional): this geometry is the
                                 * one without them, so q_rope arrives rotated */
                                opd_none() };
    R4D_PICK(list);
}

extern "C" int r4d_shape_mla_attn_sel_sink(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), L = pi(p, n_p, "latent_dim"),
                  R = pi(p, n_p, "rope_dim"), B = pi(p, n_p, "blocks"),
                  bs = pi(p, n_p, "block_size");
    long long bm = 0, bbs = 0;
    if (M <= 0 || h <= 0 || L <= 0 || R <= 0 || B <= 0 || bs <= 0 ||
        !r4d_mul_ok(B, M, &bm) || !r4d_mul_ok(B, bs, &bbs))
        return RAD_E_UNSUPPORTED;
    const int64_t pages = std::max<int64_t>(2, bm);
    /* kv_dtype as the paged sink's: bf16 columns, or the int8 latent row's bytes. */
    const uint32_t KV = dt_act(p, n_p, "kv_dtype");
    int64_t kvrow = L + R;
    if (KV == (uint32_t)RAD_I8) {
        kvrow = r4d_row_i8::row_elems((L + R) / 2, R);
        if (kvrow <= 0) return RAD_E_UNSUPPORTED;
    }
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, h, L),
                                opd((uint32_t)RAD_BF16, M, h, R),
                                opd(KV, pages, 1, bs, kvrow),
                                opd_idx(M, B, pages),
                                opd_idx(M, 0, 0, bbs),
                                opd((uint32_t)RAD_F32, h),
                                opd((uint32_t)RAD_BF16, M, h, L),
                                opd_none() };             /* the folded rotary's positions */
    R4D_PICK(list);
}

extern "C" int r4d_shape_mla_expand_gate(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), kd = pi(p, n_p, "k_dim"),
                  vd = pi(p, n_p, "v_dim"), l = pi(p, n_p, "latent_dim");
    long long kdv = 0, hkdv = 0, hvd = 0;
    if (!r4d_add_ok(kd, vd, &kdv) || !r4d_mul_ok(h, kdv, &hkdv) || !r4d_mul_ok(h, vd, &hvd))
        return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc d[] = { opd(D, M, h, l), opd(D, hkdv, l), opd(D, M, hvd),
        opd(D, M, h, vd) };
    R4D_PICK(d);
}

extern "C" int r4d_shape_mla_expand_gate_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                       RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), kd = pi(p, n_p, "k_dim"),
                  vd = pi(p, n_p, "v_dim"), l = pi(p, n_p, "latent_dim"),
                  g = pi(p, n_p, "group", R4D_FP8_BLOCK);
    const uint32_t D = dt_act(p, n_p, "dtype");
    long long kdv = 0, hkdv = 0, hvd = 0;
    if (g != R4D_FP8_BLOCK || !r4d_add_ok(kd, vd, &kdv) || !r4d_mul_ok(h, kdv, &hkdv) ||
        !r4d_mul_ok(h, vd, &hvd) || (hvd % g))
        return RAD_E_UNSUPPORTED;
    const RadOpdDesc d[] = { opd(D, M, h, l), opd(D, hkdv, l), opd(D, M, hvd),
        opd((uint32_t)RAD_I8, M, hvd), opd((uint32_t)RAD_F32, M, hvd / g), opd(D, M, hvd) };
    R4D_PICK(d);
}

extern "C" int r4d_shape_mla_kv_split(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), kd = pi(p, n_p, "k_dim"),
                  vd = pi(p, n_p, "v_dim"), r = pi(p, n_p, "rope_dim");
    long long kdv = 0, hkdv = 0, kdr = 0, hvd = 0;
    if (!r4d_add_ok(kd, vd, &kdv) || !r4d_mul_ok(h, kdv, &hkdv) ||
        !r4d_add_ok(kd, r, &kdr) || !r4d_mul_ok(h, vd, &hvd))
        return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, hkdv), opd(D, M, r), opd(D, M, h, kdr),
        opd(D, M, h, vd) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_mla_project_kv(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), kd = pi(p, n_p, "k_dim"),
                  vd = pi(p, n_p, "v_dim"), l = pi(p, n_p, "latent_dim");
    const char* mode = rad_param_gets(p, n_p, "mode", "");
    const bool absorb = !std::strcmp(mode, "absorb");
    if (!absorb && std::strcmp(mode, "expand")) return RAD_E_UNSUPPORTED;
    long long kdv = 0, hkdv = 0;
    if (!r4d_add_ok(kd, vd, &kdv) || !r4d_mul_ok(h, kdv, &hkdv)) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc d[] = { opd(D, M, h, absorb ? kd : l), opd(D, hkdv, l),
        opd(D, M, h, absorb ? l : vd) };
    R4D_PICK(d);
}

extern "C" int r4d_shape_qsa_norm_work_pool_tail(const RadParam* p, int n_p, int operand,
                                                  RadOpdDesc* out) {
    return shape_qsa_norm_work_pool_tail(p, n_p, operand, out, false);
}

extern "C" int r4d_shape_qsa_norm_work_pool_tail_fp8(const RadParam* p, int n_p, int operand,
                                                      RadOpdDesc* out) {
    return shape_qsa_norm_work_pool_tail(p, n_p, operand, out, true);
}

extern "C" int r4d_shape_qsa_work_pool_tail(const RadParam* p, int n_p, int operand,
                                            RadOpdDesc* out) {

    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    const int64_t r = pi(p, n_p, "ratio", 4);
    const int64_t g = pi(p, n_p, "ring", r);
    const int64_t s = pi(p, n_p, "seqs", 1);
    const int64_t W = pi(p, n_p, "work", 1);
    if (n <= 0 || r <= 0 || g < r || s <= 0 || W <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    /* The kernel tells its two position forms apart by `mode` (r4d_qsa_work_pool_tail_bf16.hip):
     * under M-RoPE `bpos` carries the group's three components (`qsa_work`'s [work, 3]) and the
     * rotary plane is an operand, while under gptj each work item has one position and the step has
     * no plane. Describing the gptj form under imrope would hand the kernel a shape it refuses.
     */
    const char* mode = rad_param_gets(p, n_p, "mode", "gptj");
    const bool im = !std::strcmp(mode, "imrope") || !std::strcmp(mode, "imrope_gptj");
    const RadOpdDesc l[] = {
        opd(D, M, n),                  /* k */
        /* Positions and cu_seqlens drawn as runs (`RAD_OPD_F_IDX_CU`, 0 .. M), which is the one
         * batch a drawn case can make legal here: the work list's bounds come off the positions
         * (`lo`, `hi`, and the `k` row a block reads is `t0 + first - p0`), so a token at a
         * position the step does not hold sends the gather past `k`'s rows -- measured on gfx1201
         * as a GPU memory fault in rad-kbench's draw of a uniform one. */
        opd_idx(M, 1, M, -1, RAD_OPD_F_IDX_CU),
        opd_idx(s + 1, 1, M + 1, -1, RAD_OPD_F_IDX_CU),
        opd(D, s, 1, g, n),            /* the tail state, [slots, heads, ring, n] */
        opd_idx(s, 1, s),              /* the state row, one column */
        opd_idx(s, W, W),              /* the block-key block table */
        opd((uint32_t)RAD_F32, n, n),  /* wv */
        opd((uint32_t)RAD_F32, n, n),  /* wg */
        opd((uint32_t)RAD_F32, r, n),  /* ape */
        opd((uint32_t)RAD_F32, n),     /* gain: one row, as the kernel reads it */
        im ? opd_idx(3, M, M) : opd_none(),   /* rope: the step's three planes, or none */
        opd((uint32_t)RAD_I32, W),     /* page */
        im ? opd_idx(W, 3, M) : opd_idx(W, 0, M),   /* bpos: [work, 3] under M-RoPE */
        opd((uint32_t)RAD_I32, s),     /* nc */
        opd(D, W, 1, r, n / r),        /* cache: the pool's page, at most `work` of them */
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_rmsnorm_ihc_junction(const RadParam* p, int n_p, int operand,
                                              RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc"),
                  rows = pi(p, n_p, "rows"), tail = pi(p, n_p, "tail", 1);
    long long hcn = 0, hc2 = 0;
    if (hc < 1 || !r4d_mul_ok(2LL, hc, &hc2) || (tail && rows != hc && rows != hc2) ||
        !r4d_mul_ok(hc, n, &hcn))
        return RAD_E_UNSUPPORTED;
    const bool post = rows == hc2;
    const bool codes = pi(p, n_p, "group", 0) == R4D_FP8_BLOCK;
    const uint32_t D = dt_act(p, n_p, "dtype"), F = (uint32_t)RAD_F32;
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n), opd(F, n), opd(F, M, hc), opd(D, M, hcn),
        tail ? opd(F, rows, hcn) : opd_none(), tail ? opd(F, post ? 2 : 1) : opd_none(),
        tail ? opd(F, rows) : opd_none(), tail ? opd(F, n) : opd_none(),
        tail ? opd(D, M, n) : opd_none(), opd(D, M, n), tail ? opd(D, M, n) : opd_none(),
        tail && codes ? opd((uint32_t)RAD_I8, M, n) : opd_none(),
        tail && codes ? opd((uint32_t)RAD_F32, M, n / R4D_FP8_BLOCK) : opd_none() };
    R4D_PICK(l);
}

/* CAST steering shape hooks. */
extern "C" int r4d_shape_hc_cast_route(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    const int64_t nr = pi(p, n_p, "n_routes"), ms = pi(p, n_p, "max_slots");
    const int64_t ood_rank = pi(p, n_p, "ood_rank", 0);
    if (M <= 0 || n <= 0 || hc < 1 || nr <= 0 || ms <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, hc * n),
        opd((uint32_t)RAD_F32, (1 + nr) * hc * n + nr),
        opd_idx(M, 1, 1, 0),
        opd_idx(ms, 1, nr, 0),
        ood_rank > 0 ? opd((uint32_t)RAD_F32, ood_rank, hc * n) : opd_none(),
        opd_none(),
        opd_none(),
    };
    R4D_PICK(l);
}
extern "C" int r4d_shape_hc_cast_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    const int64_t nr = pi(p, n_p, "n_routes"), ne = pi(p, n_p, "n_experts"), ms = pi(p, n_p, "max_slots");
    if (M <= 0 || n <= 0 || hc < 1 || nr <= 0 || ne <= 0 || ms <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, hc * n),
        opd((uint32_t)RAD_F32, ne * hc, n),
        opd_idx(M, 1, 1, 0),
        opd_idx(ms, 1, nr, 0),
        opd_idx(nr * 3, 1, ne, 0),
        opd_none(),
    };
    R4D_PICK(l);
}
extern "C" int r4d_shape_hc_token_gate_eval(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    const int64_t ng = pi(p, n_p, "n_gates");
    if (M <= 0 || n <= 0 || hc < 1 || ng <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, hc * n),
        opd((uint32_t)RAD_F32, 2 * ng * hc * n),
        opd((uint32_t)RAD_F32, ng, 5),
        opd_idx(M, 1, 1, 0),
        opd((uint32_t)RAD_F32, M, ng),
    };
    R4D_PICK(l);
}
extern "C" int r4d_shape_hc_token_gate_pid(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), ng = pi(p, n_p, "n_gates");
    const int64_t ms = pi(p, n_p, "max_slots"), ph = pi(p, n_p, "pid_hist", 65);
    if (M <= 0 || ng <= 0 || ms <= 0 || ph <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F32, M, ng),
        opd((uint32_t)RAD_F32, ng, 5),
        opd((uint32_t)RAD_F32, ng, 5),
        opd_idx(M, 1, 1, 0),
        opd_idx(2, 1, M, -1, RAD_OPD_F_IDX_CU),
        opd_idx(1, 1, ph, 1),
        opd((uint32_t)RAD_F32, ms, ng, ph, 2),
    };
    R4D_PICK(l);
}
extern "C" int r4d_shape_hc_token_gate_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    const int64_t ng = pi(p, n_p, "n_gates");
    if (M <= 0 || n <= 0 || hc < 1 || ng <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, hc * n),
        opd((uint32_t)RAD_F32, ng * hc, n),
        opd((uint32_t)RAD_F32, M, ng),
        opd_none(),
    };
    R4D_PICK(l);
}
extern "C" int r4d_shape_hc_cast_tgate_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    const int64_t nr = pi(p, n_p, "n_routes"), ne = pi(p, n_p, "n_experts");
    const int64_t ms = pi(p, n_p, "max_slots"), ng = pi(p, n_p, "n_gates");
    if (M <= 0 || n <= 0 || hc < 1 || nr <= 0 || ne <= 0 || ms <= 0 || ng <= 0)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, hc * n),
        opd((uint32_t)RAD_F32, ne * hc, n),
        opd_idx(M, 1, 1, 0),
        opd_idx(ms, 1, nr, 0),
        opd_idx(nr * 3, 1, ne, 0),
        opd((uint32_t)RAD_F32, ng * hc, n),
        opd((uint32_t)RAD_F32, M, ng),
        opd_none(),
        opd_none(),
    };
    R4D_PICK(l);
}
extern "C" int r4d_shape_moe_gemm_i8_gated(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t N0 = pi(p, n_p, "N"), K0 = pi(p, n_p, "K");
    const int64_t N1 = pi(p, n_p, "N_odd", N0), K1 = pi(p, n_p, "K_odd", K0);
    const int64_t ne = pi(p, n_p, "n_expert");
    const int64_t k  = pi(p, n_p, "top_k");
    int64_t g = pi(p, n_p, "group", 128);
    if (M <= 0 || ne <= 0 || k <= 0 || N0 <= 0 || K0 <= 0 || N1 <= 0 || K1 <= 0)
        return RAD_E_UNSUPPORTED;
    if (g <= 0) g = 128;
    const int64_t N = N0 > N1 ? N0 : N1, K = K0 > K1 ? K0 : K1;
    if (N % 256 || K % g) return RAD_E_UNSUPPORTED;
    const int64_t ne0 = (ne + 1) / 2, ne1 = ne / 2;
    const int64_t ag = pi(p, n_p, "a_group", g) > 0 ? pi(p, n_p, "a_group", g) : g;
    const int64_t ff = N / 2;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_I8, M, K),
        opd((uint32_t)RAD_F32, M, (K + ag - 1) / ag),
        opd((uint32_t)RAD_I8, ne0, N0, K0),
        opd((uint32_t)RAD_BF16, ne0, N0, (K0 + g - 1) / g),
        opd_idx(M * k, 0, M * k, -1),
        opd_idx(ne + 1, 0, M * k + 1, -1),
        opd((uint32_t)RAD_I8, ne1, N1, K1),
        opd((uint32_t)RAD_BF16, ne1, N1, (K1 + g - 1) / g),
        opd((uint32_t)RAD_I8, M * k, ff),
        opd((uint32_t)RAD_F32, M * k, ff / 128),
        opd_none(),
    };
    R4D_PICK(l);
}

/* NemoChonk's wide residual (r4d_nemochonk_elem_bf16.hip), as libref describes it (ref_shapes.cpp):
 * the streams [M, streams n] and one logit a stream for each of the port's weights. */
extern "C" int r4d_shape_wres_read(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams", 3);
    if (M <= 0 || n <= 0 || s <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, s * n), opd((uint32_t)RAD_F32, s), opd(D, M, n) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_relu2_clamped_quant_fp8(const RadParam* p, int n_p, int operand,
                                                 RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), g = pi(p, n_p, "group", 32);
    if (M <= 0 || n <= 0 || g <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = (n + g - 1) / g;
    const RadOpdDesc l[] = { opd(D, M, n), opd((uint32_t)RAD_F8E4M3, M, n),
                             opd((uint32_t)RAD_F32, M, ng), opd(D, M, n),
                             opd((uint32_t)RAD_I32, 1) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_relu2_clamped_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                     RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = n / g;
    const RadOpdDesc l[] = { opd(D, M, n), opd((uint32_t)RAD_I8, M, n),
                             opd((uint32_t)RAD_F32, M, ng), opd(D, M, n) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_wres_read_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                 RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams"),
                  g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || s <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = n / g;
    const RadOpdDesc l[] = { opd(D, M, s * n), opd((uint32_t)RAD_F32, s), opd((uint32_t)RAD_F32, n),
                             opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng),
                             opd(D, M, n) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_wres_read_had_quant_i8g_dual(const RadParam* p, int n_p, int operand,
                                                      RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams"),
                  g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || s <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = n / g;
    const RadOpdDesc l[] = {
        opd(D, M, s * n),
        opd((uint32_t)RAD_F32, s), opd((uint32_t)RAD_F32, n),
        opd((uint32_t)RAD_F32, s), opd((uint32_t)RAD_F32, n),
        opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng), opd(D, M, n),
        opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng), opd(D, M, n),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_gdp_gate_norm_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                     RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = n / g;
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n), opd((uint32_t)RAD_F32, n),
                             opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng),
                             opd(D, M, n) };
    R4D_PICK(l);
}
extern "C" int r4d_shape_wres_write(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams", 3);
    if (M <= 0 || n <= 0 || s <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n), opd((uint32_t)RAD_F32, s),
                             opd((uint32_t)RAD_F32, s), opd(D, M, s * n) };
    R4D_PICK(l);
}
extern "C" int r4d_shape_ar_wres_write_read_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                          RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams", 3),
                  g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || s <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = n / g;
    const RadOpdDesc l[] = {
        opd(D, M, n),
        opd(D, M, n),
        opd((uint32_t)RAD_F32, s),
        opd((uint32_t)RAD_F32, s),
        opd(D, M, s * n),
        opd((uint32_t)RAD_F32, s),
        opd((uint32_t)RAD_F32, n),
        opd((uint32_t)RAD_I8, M, n),
        opd((uint32_t)RAD_F32, M, ng),
        opd(D, M, n),
        opd((uint32_t)RAD_F32, s),
        opd((uint32_t)RAD_F32, n),
        opd((uint32_t)RAD_I8, M, n),
        opd((uint32_t)RAD_F32, M, ng),
        opd(D, M, n),
    };
    R4D_PICK(l);
}
extern "C" int r4d_shape_ar_gather_rmsnorm_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                         RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), k = pi(p, n_p, "top_k"),
                  g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || k <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = n / g;
    const RadOpdDesc l[] = {
        opd(D, M * k, n),
        opd((uint32_t)RAD_F32, M, k),
        opd((uint32_t)RAD_I32, M * k),
        opd((uint32_t)RAD_F32, n),
        opd((uint32_t)RAD_I8, M, n),
        opd((uint32_t)RAD_F32, M, ng),
        opd(D, M, n),
        opd(D, M, n),
    };
    R4D_PICK(l);
}
extern "C" int r4d_shape_router_sigmoid_gemm_topk_scatter(const RadParam* p, int n_p, int operand,
                                                          RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t K  = pi(p, n_p, "K");
    const int64_t ne = pi(p, n_p, "n_expert");
    const int64_t k  = pi(p, n_p, "top_k");
    if (M <= 0 || M > 64 || K <= 0 || (K % 16) != 0 || ne <= 0 || ne > 512 || k <= 0 || k > 32 ||
        k > ne || M * k > 1024)
        return RAD_E_UNSUPPORTED;
    const int64_t nl = pi(p, n_p, "n_local", ne);
    if (nl <= 0 || nl > ne) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, K),
        opd(D, ne, K),
        opd((uint32_t)RAD_F32, ne),
        opd((uint32_t)RAD_F32, M, ne),
        opd((uint32_t)RAD_I32, M, k),
        opd((uint32_t)RAD_F32, M, k),
        opd((uint32_t)RAD_I32, M * k),
        opd((uint32_t)RAD_I32, nl + 1),
        opd((uint32_t)RAD_I32, nl),
        opd((uint32_t)RAD_I32, M * k),
    };
    R4D_PICK(l);
}
#undef R4D_PICK
