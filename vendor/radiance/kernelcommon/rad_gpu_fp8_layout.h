/* rad_gpu_fp8_layout.h -- shared host FP8 / I8 / HC weight layout hooks for libr4d and libhalo.
 *
 * Pure host C++ (zero GPU device code). Included by libr4d/r4d_fp8_layout.cpp and
 * libhalo/halo_fp8_layout.cpp after defining:
 *   RAD_FP8L_PFX     lowercase prefix (r4d, halo)
 *   RAD_FP8L_UPFX    uppercase prefix (R4D, HALO)
 *   RAD_FP8L_IS_R4D  1 for libr4d, 0 for libhalo
 */
#ifndef RAD_GPU_FP8_LAYOUT_H
#define RAD_GPU_FP8_LAYOUT_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#define RAD_FP8L_CAT2(a, b) a##_##b
#define RAD_FP8L_CAT(a, b)  RAD_FP8L_CAT2(a, b)
#define RAD_FP8L_FN(name)   RAD_FP8L_CAT(RAD_FP8L_PFX, name)
#define RAD_FP8L_SYM(name)  RAD_FP8L_CAT(RAD_FP8L_UPFX, name)

/* Operand indices of `gemm_nt_q`. The schema is positional, so these must follow its order in
 * r4d_rows.cpp / halo_rows.cpp. */
enum { FL_A = 0, FL_ASCALE = 1, FL_B = 2, FL_BSCALE = 3, FL_Y = 4 };

/* K span of one fragment-order tile. */
#if RAD_FP8L_IS_R4D
enum { RAD_FP8L_SYM(SUPER_K) = RAD_FP8L_FN(fp8)::kSuperK };
#else
enum { RAD_FP8L_SYM(FP8_SUPER_K) = RAD_FP8L_FN(fp8)::kSuperK };
#endif

namespace {

/* Walks the fragment-order plane front to back, eight bytes at a time, passing each word's
 * row-major offset in the [N][K] weight; used in both directions. A fragment is eight consecutive
 * k of one row (r4d_fp8_frag.h frag_src over j = 0..7), so it moves as one word. Placing each byte
 * separately would dominate the CPU cost of loading a model. */
template <typename Move>
void frag_walk(long long N, long long K, Move move) {
    constexpr int kLanes = RAD_FP8L_FN(fp8)::kTileBytes / RAD_FP8L_FN(fp8)::kLaneBytes;
    constexpr int kFrags = RAD_FP8L_FN(fp8)::kLaneBytes / 8;
    const long long ksuper = K / RAD_FP8L_FN(fp8)::kSuperK;
    int64_t at = 0;
    for (long long rt = 0; rt < N / RAD_FP8L_FN(fp8)::kFragRows; ++rt)
        for (long long ks = 0; ks < ksuper; ++ks)
            for (int lane = 0; lane < kLanes; ++lane)
                for (int t = 0; t < kFrags; ++t, at += 8) {
                    int64_t row, k;
                    RAD_FP8L_FN(fp8)::frag_src(rt, ks, lane, t, 0, &row, &k);
                    move(at, row * K + k);
                }
}

#if RAD_FP8L_IS_R4D
/* frag_walk's forward direction a 16-row tile at a time (r4d_hsimd, by CPU level): the load
 * path of every int8 GEMM weight. */
void frag_tiles(const uint8_t* s, long long N, long long K, uint8_t* d) {
    const long long ksuper = K / RAD_FP8L_FN(fp8)::kSuperK;
    for (long long rt = 0; rt < N / RAD_FP8L_FN(fp8)::kFragRows; ++rt)
        RAD_FP8L_FN(hsimd)::fp8_frag_tile(s + rt * RAD_FP8L_FN(fp8)::kFragRows * K, K, ksuper,
                                 d + rt * RAD_FP8L_FN(fp8)::kFragRows * K);
}

struct FGeom { long long N, K, sk; };
#else
struct FGeom { long long N, K, sn, sk; };
#endif

int fgeom(const RadParam* p, int n_p, FGeom* g) {
    g->N = RAD_FP8L_FN(pgeti_or)(p, n_p, "N", 0);
    g->K = RAD_FP8L_FN(pgeti_or)(p, n_p, "K", 0);
    if (g->N <= 0 || g->K <= 0) return RAD_E_SHAPE;
    /* The block is compiled into the kernels as `>> 7`. The constraint table already refuses
     * other groups; this catches a caller that invokes the hook without selection. */
#if RAD_FP8L_IS_R4D
    if (RAD_FP8L_FN(pgeti_or)(p, n_p, "group", RAD_FP8L_SYM(I8_GROUP)) != RAD_FP8L_SYM(I8_GROUP)) return RAD_E_SHAPE;
    g->sk = (g->K + RAD_FP8L_SYM(I8_GROUP) - 1) / RAD_FP8L_SYM(I8_GROUP);
#else
    if (RAD_FP8L_FN(pgeti_or)(p, n_p, "group", RAD_FP8L_SYM(FP8_BLOCK)) != RAD_FP8L_SYM(FP8_BLOCK)) return RAD_E_SHAPE;
    g->sn = (g->N + RAD_FP8L_SYM(FP8_BLOCK) - 1) / RAD_FP8L_SYM(FP8_BLOCK);
    g->sk = (g->K + RAD_FP8L_SYM(FP8_BLOCK) - 1) / RAD_FP8L_SYM(FP8_BLOCK);
#endif
    return RAD_OK;
}

void ffill(RadLayout* out, const char* tag, uint32_t dt, long long d0, long long d1,
           long long bytes) {
    std::memset(out, 0, sizeof(*out));
    out->tag = tag;
    out->dtype = dt;
    out->rank = 2;
    out->shape[0] = d0;
    out->shape[1] = d1;
#if RAD_FP8L_IS_R4D
    out->align = 16;   /* 16-byte loads; see the padding note in r4d_lm_row.h */
#else
    out->align = 16;   /* 16-byte loads; see the padding note in halo_fp8_lm.h */
#endif
    out->bytes = bytes;
}


/* `logits_gemm` names its geometry `n_vocab` and `n_embd` where the GEMMs say N and K. */
int lgeom(const RadParam* p, int n_p, FGeom* g) {
    g->N = RAD_FP8L_FN(pgeti_or)(p, n_p, "n_vocab", 0);
    g->K = RAD_FP8L_FN(pgeti_or)(p, n_p, "n_embd", 0);
    if (g->N <= 0 || g->K <= 0) return RAD_E_SHAPE;
#if RAD_FP8L_IS_R4D
    if (g->K % RAD_FP8L_SYM(I8_GROUP)) return RAD_E_SHAPE;
    g->sk = g->K / RAD_FP8L_SYM(I8_GROUP);
    return RAD_OK;
}

/* Operand 1 is the weight; see oLogits in r4d_rows.cpp. */
#else
    if (g->K % RAD_FP8L_SYM(FP8_BLOCK)) return RAD_E_SHAPE;
    g->sn = (g->N + RAD_FP8L_SYM(FP8_BLOCK) - 1) / RAD_FP8L_SYM(FP8_BLOCK);
    g->sk = g->K / RAD_FP8L_SYM(FP8_BLOCK);
    return RAD_OK;
}

/* Operand 1 is the weight; see oLogits in halo_rows.cpp. */
#endif
enum { LGL_X = 0, LGL_W = 1, LGL_Y = 2 };

/* Operand indices of hc_read -- see oHcRead in r4d_rows.cpp. */
enum { HCL_DOWN = 2, HCL_UP = 3 };

struct HGeom { long long rows, K, G; };

int hgeom(const RadParam* p, int n_p, int operand, HGeom* g) {
    const long long n  = RAD_FP8L_FN(pgeti_or)(p, n_p, "n", 0);
    const long long hc = RAD_FP8L_FN(pgeti_or)(p, n_p, "hc", 0);
    const long long lr = RAD_FP8L_FN(pgeti_or)(p, n_p, "lowrank", 0);
    if (n <= 0 || hc <= 0 || lr <= 0) return RAD_E_SHAPE;
    if (operand == HCL_DOWN)    { g->rows = lr;     g->K = hc * n; g->G = RAD_FP8L_FN(hc8)::down_group(g->K); }
    else if (operand == HCL_UP) { g->rows = hc * n; g->K = lr;     g->G = RAD_FP8L_FN(hc8)::up_group(g->K); }
    else return RAD_E_UNSUPPORTED;
    if (!RAD_FP8L_FN(hc8)::group_ok(g->K, g->G)) return RAD_E_SHAPE;
    return RAD_OK;
}

#if RAD_FP8L_IS_R4D
enum { MTL_FCH = 4, MTL_FCE = 5 };   /* oMtpEnter in r4d_rows.cpp */
#else
enum { MTL_FCH = 4, MTL_FCE = 5 };   /* oMtpEnter in halo_rows.cpp */
#endif

int mgeom(const RadParam* p, int n_p, int operand, HGeom* g) {
    if (operand != MTL_FCH && operand != MTL_FCE) return RAD_E_UNSUPPORTED;
    const long long n = RAD_FP8L_FN(pgeti_or)(p, n_p, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    g->rows = n; g->K = n; g->G = RAD_FP8L_FN(hc8)::kDownGroup;
    if (!RAD_FP8L_FN(hc8)::group_ok(g->K, g->G)) return RAD_E_SHAPE;
    return RAD_OK;
}

}  /* namespace */

/* ==================================================================== the hooks
 *
 * Each checks the encoding its kernel reads and refuses any other with RAD_E_DTYPE (the
 * declare-time error for a mis-converted container). They move bits and choose none. */

#if RAD_FP8L_IS_R4D
/* ---- the int8 twin: i8 codes in the same fragment order as E4M3, with a bf16 scale per row per
 * 128 K.
 *
 * The scale plane is tile-major, [N/16][K/128][16]: the sixteen rows of a fragment tile side by
 * side for one 128-K block. On the narrow path a lane's eight accumulator rows are eight
 * consecutive rows of one tile, so their scales are one 16-byte load. A row-major plane needs
 * eight scattered loads, which if-converted into every k step cost the decode kernel 70% at
 * M = 4. The prefill tile reads one row's scale per lane and works with either form.
 *
 * `i8a8h` is the same planes holding a weight rotated by the unnormalised 128-wide Hadamard along
 * K, the 1/128 in its scale (libquant's `transform=fwht128`), to be met by had_quant_act_i8g's
 * activation. The bytes cannot tell the two apart, so each dtype accepts only its own transform
 * and the rotated codes carry a tag of their own.
 *
 * Int8 codes only. A narrower weight on the same grid (the IQR forms) is kept at its codes' width
 * and read by the gemm_iqr rows (r4d_iqr_layout.cpp). */
#else
namespace {

/* gemm_nt_q's block-fp8 weight: e4m3 codes with a bf16 scale per 128x128 block. */
bool fp8_block_enc(const RadEncoding* e) {
    return RAD_FP8L_FN(enc)::affine(e, RAD_F8E4M3, RAD_BF16, RAD_FP8L_SYM(FP8_BLOCK), RAD_FP8L_SYM(FP8_BLOCK));
}

int fp8_enc_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                   const int* sel, const RadTensor* pl, int n, RadLayout* out, bool frag) {
    if (!out || !pl) return RAD_E_INVAL;
    FGeom g;
    const int rc = fgeom(p, n_p, &g);
    if (rc != RAD_OK) return rc;
    if (operand != FL_B && operand != FL_BSCALE) return RAD_E_UNSUPPORTED;
    if (!fp8_block_enc(enc)) return RAD_E_DTYPE;
    if (operand == FL_BSCALE) {
        if (!RAD_FP8L_FN(enc)::selects(enc, sel, n, "scale") || !RAD_FP8L_FN(enc)::dims(pl[0], g.sn, g.sk))
            return RAD_E_SHAPE;
        return RAD_E_UNSUPPORTED;                      /* the checkpoint's own bf16 plane */
    }
    if (!RAD_FP8L_FN(enc)::selects(enc, sel, n, "codes") || !RAD_FP8L_FN(enc)::dims(pl[0], g.N, g.K))
        return RAD_E_SHAPE;
    if (!frag) return RAD_E_UNSUPPORTED;               /* row-major, as the matvec reads it */
    if (g.K % RAD_FP8L_SYM(FP8_SUPER_K) || g.N % RAD_FP8L_FN(fp8)::kFragRows) return RAD_E_SHAPE;
    ffill(out, "r4d.fp8.w.frag64", RAD_F8E4M3, g.N, g.K, RAD_FP8L_FN(fp8)::frag_bytes(g.N, g.K));
    return RAD_OK;
}

}  /* namespace */

extern "C" int RAD_FP8L_FN(rad_layout_fp8_block)(const RadParam* p, int n_p, int operand,
                                            const RadEncoding* enc, const int* sel,
                                            const RadTensor* pl, int n, RadLayout* out) {
    return fp8_enc_layout(p, n_p, operand, enc, sel, pl, n, out, true);
}

extern "C" int RAD_FP8L_FN(rad_layout_fp8_rowmajor)(const RadParam* p, int n_p, int operand,
                                               const RadEncoding* enc, const int* sel,
                                               const RadTensor* pl, int n, RadLayout* out) {
    return fp8_enc_layout(p, n_p, operand, enc, sel, pl, n, out, false);
}

extern "C" int RAD_FP8L_FN(rad_relayout_fp8_block)(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel,
                                          const RadTensor* pl, int n, void* dst,
                                          int64_t dst_bytes) {
    RadLayout L;
    const int rc = fp8_enc_layout(p, n_p, operand, enc, sel, pl, n, &L, true);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != L.bytes || !pl[0].data) return RAD_E_SHAPE;
    const uint8_t* s = (const uint8_t*)pl[0].data;
    uint8_t* d = (uint8_t*)dst;
    frag_walk(pl[0].shape[0], pl[0].shape[1],
              [&](int64_t at, int64_t from) { std::memcpy(d + at, s + from, 8); });
    return RAD_OK;
}

extern "C" int RAD_FP8L_FN(rad_unrelayout_fp8_block)(const RadParam* p, int n_p, int operand,
                                            const RadEncoding* enc, const int* sel,
                                            const void* src, int64_t src_bytes,
                                            const RadTensor* pl, int n) {
    RadLayout L;
    const int rc = fp8_enc_layout(p, n_p, operand, enc, sel, pl, n, &L, true);
    if (rc != RAD_OK) return rc;
    if (src_bytes != L.bytes || !pl[0].data) return RAD_E_SHAPE;
    const uint8_t* s = (const uint8_t*)src;
    uint8_t* d = (uint8_t*)pl[0].data;
    frag_walk(pl[0].shape[0], pl[0].shape[1],
              [&](int64_t at, int64_t from) { std::memcpy(d + from, s + at, 8); });
    return RAD_OK;
}

/* ---- the int8 twin: i8 codes in the same fragment order as E4M3, with a bf16 scale per row per
 * 128 K.
 *
 * The scale plane is tile-major, [N/16][K/128][16]: the sixteen rows of a fragment tile side by
 * side for one 128-K block. On the narrow path a lane's eight accumulator rows are eight
 * consecutive rows of one tile, so their scales are one 16-byte load. A row-major plane needs
 * eight scattered loads, which if-converted into every k step cost the decode kernel 70% at
 * M = 4. The prefill tile reads one row's scale per lane and works with either form.
 *
 * `i8a8h` is the same planes holding a weight rotated by the unnormalised 128-wide Hadamard along
 * K, the 1/128 in its scale (libquant's `transform=fwht128`), to be met by had_quant_act_i8g's
 * activation. The bytes cannot tell the two apart, so each dtype accepts only its own transform
 * and the rotated codes carry a tag of their own. */
#endif
namespace {
bool i8_rotated(const RadParam* p, int n_p) {
    const char* d = RAD_FP8L_FN(pgets)(p, n_p, "dtype");
    return d && std::strcmp(d, "i8a8h") == 0;
}

/* int8 codes with a bf16 scale per (row, 128), at transform `tr`. */
bool i8_codes(const RadEncoding* enc, const char* tr) {
#if RAD_FP8L_IS_R4D
    return RAD_FP8L_FN(enc)::affine(enc, RAD_I8, RAD_BF16, 1, RAD_FP8L_SYM(I8_GROUP), RAD_DT_INVALID, tr);
}

/* IQ8R: int8 codes rotated 128 wide, a u8 scale per (row, 256) under one bf16 scale a row
 * (libquant's `codes=i8 group=256 scale=u8 scale2=bf16 block2=1x* transform=fwht128`). A weight
 * element is code * scale * scale.1. */
#else
    return RAD_FP8L_FN(enc)::affine(enc, RAD_I8, RAD_BF16, 1, RAD_FP8L_SYM(FP8_BLOCK), RAD_DT_INVALID, tr);
}

/* IQ8R: int8 codes rotated 128 wide, a u8 scale per (row, 256) under one bf16 scale a row
 * (libquant's `codes=i8 group=256 scale=u8 scale2=bf16 block2=1x* transform=fwht128`). A weight
 * element is code * scale * scale.1. libr4d's test, by the rename transform. */
#endif
bool iq8r_codes(const RadEncoding* enc) {
    if (!enc || !rad_enc_is(enc, "affine") || enc->n_planes != 3 ||
        std::strncmp(enc->transform, "fwht128", RAD_ENC_STR) != 0)
        return false;
    if (enc->plane[0].dtype != RAD_I8 || enc->plane[0].block[1] != 1) return false;
    const int s = rad_enc_find(enc, "scale"), s2 = rad_enc_find(enc, "scale.1");
    return s >= 0 && enc->plane[s].dtype == RAD_U8 && enc->plane[s].kind == RAD_PLANE_TILED &&
           enc->plane[s].block[0] == 1 && enc->plane[s].block[1] == RAD_FP8L_SYM(I8_GROUP_WIDE) &&
           s2 >= 0 && enc->plane[s2].dtype == RAD_BF16 && enc->plane[s2].kind == RAD_PLANE_TILED &&
           enc->plane[s2].block[0] == 1 && enc->plane[s2].block[1] == 0;
}

/* The scale group is 128, or 256 for IQ8R (the rotation stays 128 wide). The kernels take it as a
 * template argument, so no other width has a layout. Either way the kernels read one bf16 scale
 * per (row, group), tile-major: IQ8R's is the product of its two stored levels, rounded once. */
int i8_enc_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                  const RadTensor* pl, int n, RadLayout* out) {
    if (!out || !pl) return RAD_E_INVAL;
    FGeom g;
    g.N = RAD_FP8L_FN(pgeti_or)(p, n_p, "N", 0);
    g.K = RAD_FP8L_FN(pgeti_or)(p, n_p, "K", 0);
#if RAD_FP8L_IS_R4D
    const long long group = RAD_FP8L_FN(pgeti_or)(p, n_p, "group", RAD_FP8L_SYM(I8_GROUP));
    if (g.N <= 0 || g.K <= 0 || (group != RAD_FP8L_SYM(I8_GROUP) && group != RAD_FP8L_SYM(I8_GROUP_WIDE)))
        return RAD_E_SHAPE;
#else
    const long long group = RAD_FP8L_FN(pgeti_or)(p, n_p, "group", RAD_FP8L_SYM(FP8_BLOCK));
    if (g.N <= 0 || g.K <= 0 || (group != RAD_FP8L_SYM(FP8_BLOCK) && group != RAD_FP8L_SYM(I8_GROUP_WIDE)))
        return RAD_E_SHAPE;
    g.sn = (g.N + RAD_FP8L_SYM(FP8_BLOCK) - 1) / RAD_FP8L_SYM(FP8_BLOCK);
#endif
    g.sk = (g.K + group - 1) / group;
    if (operand != FL_B && operand != FL_BSCALE) return RAD_E_UNSUPPORTED;
    const bool rot = i8_rotated(p, n_p);
    const bool wide = group == RAD_FP8L_SYM(I8_GROUP_WIDE);
    if (wide ? !(rot && iq8r_codes(enc)) : !i8_codes(enc, rot ? "fwht128" : "")) return RAD_E_DTYPE;
    if (operand == FL_BSCALE) {
        if (wide) {
            if (!RAD_FP8L_FN(enc)::selects(enc, sel, n, "scale", "scale.1") ||
                !RAD_FP8L_FN(enc)::dims(pl[0], g.N, g.sk) || !RAD_FP8L_FN(enc)::dims(pl[1], g.N, 1))
                return RAD_E_SHAPE;
        } else if (!RAD_FP8L_FN(enc)::selects(enc, sel, n, "scale") || !RAD_FP8L_FN(enc)::dims(pl[0], g.N, g.sk)) {
            return RAD_E_SHAPE;
        }
        if (g.N % RAD_FP8L_FN(fp8)::kFragRows) return RAD_E_SHAPE;
        ffill(out, wide ? "r4d.iq8r.s.t16" : "r4d.i8.s.t16", RAD_BF16, g.N, g.sk, g.N * g.sk * 2);
        return RAD_OK;
    }
    if (!RAD_FP8L_FN(enc)::selects(enc, sel, n, "codes") || !RAD_FP8L_FN(enc)::dims(pl[0], g.N, g.K))
        return RAD_E_SHAPE;
#if RAD_FP8L_IS_R4D
    if (g.K % RAD_FP8L_SYM(SUPER_K) || g.N % RAD_FP8L_FN(fp8)::kFragRows) return RAD_E_SHAPE;
#else
    if (g.K % RAD_FP8L_SYM(FP8_SUPER_K) || g.N % RAD_FP8L_FN(fp8)::kFragRows) return RAD_E_SHAPE;
#endif
    ffill(out, rot ? "r4d.i8h.w.frag64" : "r4d.i8.w.frag64", RAD_I8, g.N, g.K,
          RAD_FP8L_FN(fp8)::frag_bytes(g.N, g.K));
    return RAD_OK;
}
}  /* namespace */

extern "C" int RAD_FP8L_FN(rad_layout_i8_block)(const RadParam* p, int n_p, int operand,
                                       const RadEncoding* enc, const int* sel,
                                       const RadTensor* pl, int n, RadLayout* out) {
    return i8_enc_layout(p, n_p, operand, enc, sel, pl, n, out);
}

#if RAD_FP8L_IS_R4D
namespace {
enum { RAD_FP8L_SYM(FP8_BLOCK) = RAD_FP8L_SYM(I8_GROUP) };

bool fp8_block_enc(const RadEncoding* e) {
    return RAD_FP8L_FN(enc)::affine(e, RAD_F8E4M3, RAD_BF16, RAD_FP8L_SYM(FP8_BLOCK), RAD_FP8L_SYM(FP8_BLOCK));
}

int fp8_enc_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                   const int* sel, const RadTensor* pl, int n, RadLayout* out) {
    if (!out || !pl) return RAD_E_INVAL;
    FGeom g;
    const int rc = fgeom(p, n_p, &g);
    if (rc != RAD_OK) return rc;
    if (operand != FL_B && operand != FL_BSCALE) return RAD_E_UNSUPPORTED;
    if (!fp8_block_enc(enc)) return RAD_E_DTYPE;
    const long long sn = (g.N + RAD_FP8L_SYM(FP8_BLOCK) - 1) / RAD_FP8L_SYM(FP8_BLOCK);
    if (operand == FL_BSCALE) {
        if (!RAD_FP8L_FN(enc)::selects(enc, sel, n, "scale") || !RAD_FP8L_FN(enc)::dims(pl[0], sn, g.sk))
            return RAD_E_SHAPE;
        return RAD_E_UNSUPPORTED;                      /* the checkpoint's own bf16 plane */
    }
    if (!RAD_FP8L_FN(enc)::selects(enc, sel, n, "codes") || !RAD_FP8L_FN(enc)::dims(pl[0], g.N, g.K))
        return RAD_E_SHAPE;
    if (g.K % RAD_FP8L_SYM(SUPER_K) || g.N % RAD_FP8L_FN(fp8)::kFragRows) return RAD_E_SHAPE;
    ffill(out, "r4d.fp8.w.frag64", RAD_F8E4M3, g.N, g.K, RAD_FP8L_FN(fp8)::frag_bytes(g.N, g.K));
    return RAD_OK;
}
}  /* namespace */

extern "C" int RAD_FP8L_FN(rad_layout_fp8_block)(const RadParam* p, int n_p, int operand,
                                        const RadEncoding* enc, const int* sel,
                                        const RadTensor* pl, int n, RadLayout* out) {
    return fp8_enc_layout(p, n_p, operand, enc, sel, pl, n, out);
}

extern "C" int RAD_FP8L_FN(rad_relayout_fp8_block)(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel,
                                          const RadTensor* pl, int n, void* dst,
                                          int64_t dst_bytes) {
    RadLayout L;
    const int rc = fp8_enc_layout(p, n_p, operand, enc, sel, pl, n, &L);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != L.bytes || !pl[0].data) return RAD_E_SHAPE;
    const uint8_t* s = (const uint8_t*)pl[0].data;
    uint8_t* d = (uint8_t*)dst;
    frag_walk(pl[0].shape[0], pl[0].shape[1],
              [&](int64_t at, int64_t from) { std::memcpy(d + at, s + from, 8); });
    return RAD_OK;
}

extern "C" int RAD_FP8L_FN(rad_unrelayout_fp8_block)(const RadParam* p, int n_p, int operand,
                                            const RadEncoding* enc, const int* sel,
                                            const void* src, int64_t src_bytes,
                                            const RadTensor* pl, int n) {
    RadLayout L;
    const int rc = fp8_enc_layout(p, n_p, operand, enc, sel, pl, n, &L);
    if (rc != RAD_OK) return rc;
    if (src_bytes != L.bytes || !pl[0].data) return RAD_E_SHAPE;
    const uint8_t* s = (const uint8_t*)src;
    uint8_t* d = (uint8_t*)pl[0].data;
    frag_walk(pl[0].shape[0], pl[0].shape[1],
              [&](int64_t at, int64_t from) { std::memcpy(d + from, s + at, 8); });
    return RAD_OK;
}

/* gemm_nt_q_multi's weights: operand 6 + 2 i is slice i's codes and 7 + 2 i its scale
 * (oGemmNtQMulti in r4d_rows.cpp), each in gemm_nt_q's stored form at that slice's N, so a
 * weight the single linear also reads is stored once. */
namespace {
int i8_multi_args(const RadParam* p, int n_p, int operand, std::vector<RadParam>* pp, int* opd) {
    static const char* const kN[5] = { "N0", "N1", "N2", "N3", "N4" };
    const int i = (operand - 6) / 2;
    if (operand < 6 || i >= 5) return RAD_E_UNSUPPORTED;
    const long long Ni = RAD_FP8L_FN(pgeti_or)(p, n_p, kN[i], 0);
    if (Ni <= 0) return RAD_E_SHAPE;
    pp->assign(p, p + n_p);
    bool set = false;
    for (RadParam& q : *pp)
        if (q.key && std::strcmp(q.key, "N") == 0) { q.kind = RAD_P_INT; q.ival = Ni; set = true; }
    if (!set) {
        RadParam q{};
        q.key = "N";
        q.kind = RAD_P_INT;
        q.ival = Ni;
        pp->push_back(q);
    }
    *opd = (operand - 6) % 2 ? FL_BSCALE : FL_B;
    return RAD_OK;
}
}  /* namespace */

extern "C" int RAD_FP8L_FN(rad_layout_i8_multi)(const RadParam* p, int n_p, int operand,
                                       const RadEncoding* enc, const int* sel,
                                       const RadTensor* pl, int n, RadLayout* out) {
    std::vector<RadParam> pp;
    int opd = 0;
    const int rc = i8_multi_args(p, n_p, operand, &pp, &opd);
    if (rc != RAD_OK) return rc;
    return RAD_FP8L_FN(rad_layout_i8_block)(pp.data(), (int)pp.size(), opd, enc, sel, pl, n, out);
}

extern "C" int RAD_FP8L_FN(rad_relayout_i8_multi)(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* pl, int n, void* dst,
                                         int64_t dst_bytes) {
    std::vector<RadParam> pp;
    int opd = 0;
    const int rc = i8_multi_args(p, n_p, operand, &pp, &opd);
    if (rc != RAD_OK) return rc;
    return RAD_FP8L_FN(rad_relayout_i8_block)(pp.data(), (int)pp.size(), opd, enc, sel, pl, n, dst,
                                     dst_bytes);
}

extern "C" int RAD_FP8L_FN(rad_unrelayout_i8_multi)(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const void* src, int64_t src_bytes,
                                           const RadTensor* pl, int n) {
    std::vector<RadParam> pp;
    int opd = 0;
    const int rc = i8_multi_args(p, n_p, operand, &pp, &opd);
    if (rc != RAD_OK) return rc;
    return RAD_FP8L_FN(rad_unrelayout_i8_block)(pp.data(), (int)pp.size(), opd, enc, sel, src, src_bytes,
                                       pl, n);
}

/* The same int8 weight at one scale per (row, 128 of K), both planes row-major as stored: what
 * the grouped expert GEMM reads, which stages a run's rows through LDS and gains nothing from a
 * permutation. An expert then goes from the container or a host pool to the kernel unchanged. */
#else
/* The same int8 weight at one scale per (row, 128 of K), both planes row-major as stored: what
 * the grouped expert GEMM reads, which stages a run's rows through LDS and gains nothing from a
 * permutation. An expert then goes from the container or a host pool to the kernel unchanged.
 * libr4d's hook, by the rename transform. */
#endif
extern "C" int RAD_FP8L_FN(rad_layout_i8_rowmajor)(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel,
                                          const RadTensor* pl, int n, RadLayout*) {
    if (!pl) return RAD_E_INVAL;
    FGeom g;
    const int rc = fgeom(p, n_p, &g);
    if (rc != RAD_OK) return rc;
    if (operand != FL_B && operand != FL_BSCALE) return RAD_E_UNSUPPORTED;
    if (!i8_codes(enc, i8_rotated(p, n_p) ? "fwht128" : "")) return RAD_E_DTYPE;
    if (operand == FL_BSCALE
            ? !RAD_FP8L_FN(enc)::selects(enc, sel, n, "scale") || !RAD_FP8L_FN(enc)::dims(pl[0], g.N, g.sk)
            : !RAD_FP8L_FN(enc)::selects(enc, sel, n, "codes") || !RAD_FP8L_FN(enc)::dims(pl[0], g.N, g.K))
        return RAD_E_SHAPE;
    return RAD_E_UNSUPPORTED;                          /* the stored plane, as it is */
}

extern "C" int RAD_FP8L_FN(rad_relayout_i8_block)(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* pl, int n, void* dst,
                                         int64_t dst_bytes) {
    RadLayout L;
    const int rc = i8_enc_layout(p, n_p, operand, enc, sel, pl, n, &L);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != L.bytes || !pl[0].data) return RAD_E_SHAPE;
    if (operand == FL_BSCALE) {
        const long long N = pl[0].shape[0], nkb = pl[0].shape[1];
        uint16_t* d = (uint16_t*)dst;
        if (n == 2) {
            /* IQ8R: the two levels' product, the one bf16 the fold multiplies by. */
            if (!pl[1].data) return RAD_E_SHAPE;
            for (long long r = 0; r < N; ++r) {
                const uint8_t* s1 = RAD_FP8L_FN(enc)::row(pl[0], r);
                const float s2 = rad_load_f32(pl[1].data, RAD_BF16, r);
                for (long long kb = 0; kb < nkb; ++kb)
                    rad_store_f32(d, RAD_BF16, ((r / 16) * nkb + kb) * 16 + r % 16,
                                  (float)s1[kb] * s2);
            }
            return RAD_OK;
        }
        const uint16_t* s = (const uint16_t*)pl[0].data;
        for (long long r = 0; r < N; ++r)
            for (long long kb = 0; kb < nkb; ++kb)
                d[((r / 16) * nkb + kb) * 16 + r % 16] = s[r * nkb + kb];
        return RAD_OK;
    }
#if RAD_FP8L_IS_R4D
    frag_tiles((const uint8_t*)pl[0].data, pl[0].shape[0], pl[0].shape[1], (uint8_t*)dst);
#else
    const uint8_t* s = (const uint8_t*)pl[0].data;
    uint8_t* d = (uint8_t*)dst;
    frag_walk(pl[0].shape[0], pl[0].shape[1],
              [&](int64_t at, int64_t from) { std::memcpy(d + at, s + from, 8); });
#endif
    return RAD_OK;
}

extern "C" int RAD_FP8L_FN(rad_unrelayout_i8_block)(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const void* src, int64_t src_bytes,
                                           const RadTensor* pl, int n) {
    RadLayout L;
    const int rc = i8_enc_layout(p, n_p, operand, enc, sel, pl, n, &L);
    if (rc != RAD_OK) return rc;
    if (src_bytes != L.bytes || !pl[0].data) return RAD_E_SHAPE;
    if (operand == FL_BSCALE) {
        /* IQ8R's product does not come apart into its two stored levels. */
        if (n == 2) return RAD_E_UNSUPPORTED;
        const long long N = pl[0].shape[0], nkb = pl[0].shape[1];
        const uint16_t* s = (const uint16_t*)src;
        uint16_t* d = (uint16_t*)pl[0].data;
        for (long long r = 0; r < N; ++r)
            for (long long kb = 0; kb < nkb; ++kb)
                d[r * nkb + kb] = s[((r / 16) * nkb + kb) * 16 + r % 16];
        return RAD_OK;
    }
    const uint8_t* s = (const uint8_t*)src;
    uint8_t* d = (uint8_t*)pl[0].data;
    frag_walk(pl[0].shape[0], pl[0].shape[1],
              [&](int64_t at, int64_t from) { std::memcpy(d + from, s + at, 8); });
    return RAD_OK;
}

/* ---- the lm_head: each row's int8 codes, then its bf16 scales, then the alignment pad. */
namespace {
/* The int8 head (logits_gemm_i8): i8 codes with a bf16 scale per row per 128 columns, each row's
 * tail holding its own scales. */
int lm_enc_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
#if RAD_FP8L_IS_R4D
                  const RadTensor* pl, int n, RadLayout* out, FGeom* gout) {
#else
                  const RadTensor* pl, int n, RadLayout* out, FGeom* gout, bool i8 = false) {
#endif
    if (!out || !pl) return RAD_E_INVAL;
    if (operand != LGL_W) return RAD_E_UNSUPPORTED;
    FGeom g;
    const int rc = lgeom(p, n_p, &g);
    if (rc != RAD_OK) return rc;
#if RAD_FP8L_IS_R4D
    if (!i8_codes(enc, "")) return RAD_E_DTYPE;
#else
    if (i8 ? !RAD_FP8L_FN(enc)::affine(enc, RAD_I8, RAD_BF16, 1, RAD_FP8L_SYM(FP8_BLOCK)) : !fp8_block_enc(enc))
        return RAD_E_DTYPE;
#endif
    if (!RAD_FP8L_FN(enc)::selects(enc, sel, n, "codes", "scale")) return RAD_E_SHAPE;
#if RAD_FP8L_IS_R4D
    if (!RAD_FP8L_FN(enc)::dims(pl[0], g.N, g.K) || !RAD_FP8L_FN(enc)::dims(pl[1], g.N, g.sk)) return RAD_E_SHAPE;
    const long long stride = RAD_FP8L_FN(lm)::lm_row_bytes(g.K);
    ffill(out, "r4d.i8lm.r128", RAD_I8, g.N, stride, g.N * stride);
#else
    if (!RAD_FP8L_FN(enc)::dims(pl[0], g.N, g.K) || !RAD_FP8L_FN(enc)::dims(pl[1], i8 ? g.N : g.sn, g.sk))
        return RAD_E_SHAPE;
    const long long stride = RAD_FP8L_FN(fp8)::lm_row_bytes(g.K);
    ffill(out, i8 ? "r4d.i8lm.r128" : "r4d.fp8lm.b128", i8 ? RAD_I8 : RAD_F8E4M3, g.N, stride,
          g.N * stride);
#endif
    if (gout) *gout = g;
    return RAD_OK;
}
}  /* namespace */
#if !RAD_FP8L_IS_R4D

extern "C" int RAD_FP8L_FN(rad_layout_fp8_logits)(const RadParam* p, int n_p, int operand,
                                             const RadEncoding* enc, const int* sel,
                                             const RadTensor* pl, int n, RadLayout* out) {
    return lm_enc_layout(p, n_p, operand, enc, sel, pl, n, out, nullptr);
}

extern "C" int RAD_FP8L_FN(rad_relayout_fp8_logits)(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const RadTensor* pl, int n, void* dst,
                                           int64_t dst_bytes) {
    RadLayout L;
    FGeom g;
    const int rc = lm_enc_layout(p, n_p, operand, enc, sel, pl, n, &L, &g);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != L.bytes || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;
    const long long stride = RAD_FP8L_FN(fp8)::lm_row_bytes(g.K);
    const uint8_t* codes = (const uint8_t*)pl[0].data;
    const uint16_t* sc = (const uint16_t*)pl[1].data;
    uint8_t* d = (uint8_t*)dst;
    std::memset(d, 0, (size_t)dst_bytes);
    for (long long r = 0; r < g.N; ++r) {
        uint8_t* row = d + r * stride;
        std::memcpy(row, codes + r * g.K, (size_t)g.K);
        std::memcpy(row + g.K, sc + (r / RAD_FP8L_SYM(FP8_BLOCK)) * g.sk, (size_t)(2 * g.sk));
    }
    return RAD_OK;
}

extern "C" int RAD_FP8L_FN(rad_unrelayout_fp8_logits)(const RadParam* p, int n_p, int operand,
                                             const RadEncoding* enc, const int* sel,
                                             const void* src, int64_t src_bytes,
                                             const RadTensor* pl, int n) {
    RadLayout L;
    FGeom g;
    const int rc = lm_enc_layout(p, n_p, operand, enc, sel, pl, n, &L, &g);
    if (rc != RAD_OK) return rc;
    if (src_bytes != L.bytes || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;
    const long long stride = RAD_FP8L_FN(fp8)::lm_row_bytes(g.K);
    const uint8_t* s = (const uint8_t*)src;
    uint8_t* codes = (uint8_t*)pl[0].data;
    uint16_t* sc = (uint16_t*)pl[1].data;
    for (long long r = 0; r < g.N; ++r) {
        std::memcpy(codes + r * g.K, s + r * stride, (size_t)g.K);
        if (r % RAD_FP8L_SYM(FP8_BLOCK) == 0)
            std::memcpy(sc + (r / RAD_FP8L_SYM(FP8_BLOCK)) * g.sk, s + r * stride + g.K, (size_t)(2 * g.sk));
    }
    return RAD_OK;
}
#endif

extern "C" int RAD_FP8L_FN(rad_layout_i8_logits)(const RadParam* p, int n_p, int operand,
                                        const RadEncoding* enc, const int* sel,
                                        const RadTensor* pl, int n, RadLayout* out) {
#if RAD_FP8L_IS_R4D
    return lm_enc_layout(p, n_p, operand, enc, sel, pl, n, out, nullptr);
#else
    return lm_enc_layout(p, n_p, operand, enc, sel, pl, n, out, nullptr, true);
#endif
}

extern "C" int RAD_FP8L_FN(rad_relayout_i8_logits)(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel,
                                          const RadTensor* pl, int n, void* dst,
                                          int64_t dst_bytes) {
    RadLayout L;
    FGeom g;
#if RAD_FP8L_IS_R4D
    const int rc = lm_enc_layout(p, n_p, operand, enc, sel, pl, n, &L, &g);
#else
    const int rc = lm_enc_layout(p, n_p, operand, enc, sel, pl, n, &L, &g, true);
#endif
    if (rc != RAD_OK) return rc;
    if (dst_bytes != L.bytes || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;
#if RAD_FP8L_IS_R4D
    const long long stride = RAD_FP8L_FN(lm)::lm_row_bytes(g.K);
#else
    const long long stride = RAD_FP8L_FN(fp8)::lm_row_bytes(g.K);
#endif
    const uint8_t* codes = (const uint8_t*)pl[0].data;
    const uint16_t* sc = (const uint16_t*)pl[1].data;
    uint8_t* d = (uint8_t*)dst;
#if RAD_FP8L_IS_R4D
    /* Each row written once: its codes, its scales, then the padding cleared. */
    const long long used = g.K + 2 * g.sk;
#else
    std::memset(d, 0, (size_t)dst_bytes);
#endif
    for (long long r = 0; r < g.N; ++r) {
        uint8_t* row = d + r * stride;
        std::memcpy(row, codes + r * g.K, (size_t)g.K);
        std::memcpy(row + g.K, sc + r * g.sk, (size_t)(2 * g.sk));
#if RAD_FP8L_IS_R4D
        if (stride > used) std::memset(row + used, 0, (size_t)(stride - used));
    }
    if (dst_bytes > g.N * stride) std::memset(d + g.N * stride, 0, (size_t)(dst_bytes - g.N * stride));
#else
    }
#endif
    return RAD_OK;
}

extern "C" int RAD_FP8L_FN(rad_unrelayout_i8_logits)(const RadParam* p, int n_p, int operand,
                                            const RadEncoding* enc, const int* sel,
                                            const void* src, int64_t src_bytes,
                                            const RadTensor* pl, int n) {
    RadLayout L;
    FGeom g;
#if RAD_FP8L_IS_R4D
    const int rc = lm_enc_layout(p, n_p, operand, enc, sel, pl, n, &L, &g);
#else
    const int rc = lm_enc_layout(p, n_p, operand, enc, sel, pl, n, &L, &g, true);
#endif
    if (rc != RAD_OK) return rc;
    if (src_bytes != L.bytes || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;
#if RAD_FP8L_IS_R4D
    const long long stride = RAD_FP8L_FN(lm)::lm_row_bytes(g.K);
#else
    const long long stride = RAD_FP8L_FN(fp8)::lm_row_bytes(g.K);
#endif
    const uint8_t* s = (const uint8_t*)src;
    uint8_t* codes = (uint8_t*)pl[0].data;
    uint16_t* sc = (uint16_t*)pl[1].data;
    for (long long r = 0; r < g.N; ++r) {
        std::memcpy(codes + r * g.K, s + r * stride, (size_t)g.K);
        std::memcpy(sc + r * g.sk, s + r * stride + g.K, (size_t)(2 * g.sk));
    }
    return RAD_OK;
}

/* ---- hc_read's mixing matrices and mtp_enter's fc: e4m3 codes with an f32 scale per group of
 * the row, the scales in the row's tail and the row padded to 16 bytes. */
namespace {
static inline float hc_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

static inline uint8_t hc_f32_to_e4m3fn(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof u);
    const uint8_t sign = (uint8_t)((u >> 24) & 0x80u);
    const uint32_t au = u & 0x7FFFFFFFu;
    if (au > 0x7F800000u) return (uint8_t)(sign | 0x7Fu); /* NaN -> E4M3FN NaN */
    float ax;
    std::memcpy(&ax, &au, sizeof ax);
    if (!(ax > 0.0f)) return sign;
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    if (ax < 0.015625f) {
        int m = (int)std::lrintf(ax * 512.0f);
        if (m >= 8) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | (uint8_t)m);
    }
    int exp_e = (int)((au >> 23) & 0xFFu) - 127 + 7;
    const uint32_t mant = au & 0x7FFFFFu;
    const uint32_t round_bit = 1u << 19;
    const uint32_t sticky = mant & (round_bit - 1u);
    const uint32_t lsb = (mant >> 20) & 1u;
    uint32_t m3 = (mant >> 20) + (((mant & round_bit) && (sticky || lsb)) ? 1u : 0u);
    if (m3 == 8u) { m3 = 0u; ++exp_e; }
    if (exp_e >= 15 && m3 >= 7u) { exp_e = 15; m3 = 6u; }
    return (uint8_t)(sign | (uint8_t)((exp_e << 3) | m3));
}

int hcrows_enc_layout(const HGeom& g, const char* tag, const RadEncoding* enc, const int* sel,
                      const RadTensor* pl, int n, RadLayout* out) {
    if (!out || !pl) return RAD_E_INVAL;
    const long long stride = RAD_FP8L_FN(hc8)::row_bytes(g.K, g.G);
    /* Allow on-the-fly BF16 -> E4M3 group-quantisation when the model stores plain BF16 HC weights
     * and the arch requests E4M3 (RADIANCE_HC_QUANT_E4M3=1). */
    if (n == 1 && pl[0].dtype == RAD_BF16
        && (!enc || enc->scheme[0] == '\0' || std::strcmp(enc->scheme, "plain") == 0)) {
        if (!RAD_FP8L_FN(enc)::dims(pl[0], g.rows, g.K)) return RAD_E_SHAPE;
        ffill(out, tag, RAD_F8E4M3, g.rows, stride, g.rows * stride);
        return RAD_OK;
    }
    if (!RAD_FP8L_FN(enc)::affine(enc, RAD_F8E4M3, RAD_F32, 1, g.G)) return RAD_E_DTYPE;
    if (!RAD_FP8L_FN(enc)::selects(enc, sel, n, "codes", "scale")) return RAD_E_SHAPE;
    if (!RAD_FP8L_FN(enc)::dims(pl[0], g.rows, g.K) || !RAD_FP8L_FN(enc)::dims(pl[1], g.rows, g.K / g.G))
        return RAD_E_SHAPE;
    ffill(out, tag, RAD_F8E4M3, g.rows, stride, g.rows * stride);
    return RAD_OK;
}

int hcrows_relayout(const HGeom& g, const RadTensor* pl, void* dst, int64_t dst_bytes) {
    const long long stride = RAD_FP8L_FN(hc8)::row_bytes(g.K, g.G), ng = g.K / g.G;
    if (dst_bytes != g.rows * stride || !pl[0].data) return RAD_E_SHAPE;
    uint8_t* d = (uint8_t*)dst;
    if (pl[0].dtype == RAD_BF16) {
        const uint16_t* src = (const uint16_t*)pl[0].data;
        const long long used = g.K + 4 * ng;
        for (long long r = 0; r < g.rows; ++r) {
            const uint16_t* srow = src + r * g.K;
            uint8_t* row = d + r * stride;
            float* sc = (float*)(row + g.K);
            for (long long gi = 0; gi < ng; ++gi) {
                const long long base = gi * g.G;
                float amax = 0.0f;
                for (long long j = 0; j < g.G; ++j) {
                    const float v = std::fabs(hc_bf16_to_f32(srow[base + j]));
                    if (v > amax) amax = v;
                }
                const float scale = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
                const float inv = 1.0f / scale;
                sc[gi] = scale;
                for (long long j = 0; j < g.G; ++j)
                    row[base + j] = hc_f32_to_e4m3fn(hc_bf16_to_f32(srow[base + j]) * inv);
            }
            if (stride > used) std::memset(row + used, 0, (size_t)(stride - used));
        }
        return RAD_OK;
    }
    if (!pl[1].data) return RAD_E_SHAPE;
    const uint8_t* codes = (const uint8_t*)pl[0].data;
    const float* sc = (const float*)pl[1].data;
#if RAD_FP8L_IS_R4D
    /* Each row written once: its codes, its scales, then the padding cleared. */
    const long long used = g.K + 4 * ng;
#else
    std::memset(d, 0, (size_t)dst_bytes);
#endif
    for (long long r = 0; r < g.rows; ++r) {
#if RAD_FP8L_IS_R4D
        uint8_t* row = d + r * stride;
        std::memcpy(row, codes + r * g.K, (size_t)g.K);
        std::memcpy(row + g.K, sc + r * ng, (size_t)(4 * ng));
        if (stride > used) std::memset(row + used, 0, (size_t)(stride - used));
#else
        std::memcpy(d + r * stride, codes + r * g.K, (size_t)g.K);
        std::memcpy(d + r * stride + g.K, sc + r * ng, (size_t)(4 * ng));
#endif
    }
    return RAD_OK;
}

int hcrows_unrelayout(const HGeom& g, const void* src, int64_t src_bytes, const RadTensor* pl, int n) {
    if (n < 2 || pl[0].dtype == RAD_BF16) return RAD_E_UNSUPPORTED;
    const long long stride = RAD_FP8L_FN(hc8)::row_bytes(g.K, g.G), ng = g.K / g.G;
    if (src_bytes != g.rows * stride || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;
    const uint8_t* s = (const uint8_t*)src;
    for (long long r = 0; r < g.rows; ++r) {
        std::memcpy((uint8_t*)pl[0].data + r * g.K, s + r * stride, (size_t)g.K);
        std::memcpy((float*)pl[1].data + r * ng, s + r * stride + g.K, (size_t)(4 * ng));
    }
    return RAD_OK;
}

const char* hc_tag(int operand) {
#if RAD_FP8L_IS_R4D
    return operand == HCL_DOWN ? "r4d.hc.e4m3.g128" : "r4d.hc.e4m3.q4";
#else
    return operand == HCL_DOWN ? "halo.hc.e4m3.g128" : "halo.hc.e4m3.q4";
#endif
}
}  /* namespace */

extern "C" int RAD_FP8L_FN(rad_layout_hc_e4m3)(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel,
                                          const RadTensor* pl, int n, RadLayout* out) {
    HGeom g;
    const int rc = hgeom(p, n_p, operand, &g);
    if (rc != RAD_OK) return rc;
    return hcrows_enc_layout(g, hc_tag(operand), enc, sel, pl, n, out);
}

extern "C" int RAD_FP8L_FN(rad_relayout_hc_e4m3)(const RadParam* p, int n_p, int operand,
                                        const RadEncoding* enc, const int* sel,
                                        const RadTensor* pl, int n, void* dst, int64_t dst_bytes) {
    HGeom g;
    RadLayout L;
    int rc = hgeom(p, n_p, operand, &g);
    if (rc == RAD_OK) rc = hcrows_enc_layout(g, hc_tag(operand), enc, sel, pl, n, &L);
    return rc != RAD_OK ? rc : hcrows_relayout(g, pl, dst, dst_bytes);
}

extern "C" int RAD_FP8L_FN(rad_unrelayout_hc_e4m3)(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel, const void* src,
                                          int64_t src_bytes, const RadTensor* pl, int n) {
    HGeom g;
    RadLayout L;
    int rc = hgeom(p, n_p, operand, &g);
    if (rc == RAD_OK) rc = hcrows_enc_layout(g, hc_tag(operand), enc, sel, pl, n, &L);
    return rc != RAD_OK ? rc : hcrows_unrelayout(g, src, src_bytes, pl, n);
}

extern "C" int RAD_FP8L_FN(rad_layout_mtp_e4m3)(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const RadTensor* pl, int n, RadLayout* out) {
    HGeom g;
    const int rc = mgeom(p, n_p, operand, &g);
    if (rc != RAD_OK) return rc;
    return hcrows_enc_layout(g, "r4d.mtp.e4m3.g128", enc, sel, pl, n, out);
}

extern "C" int RAD_FP8L_FN(rad_relayout_mtp_e4m3)(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* pl, int n, void* dst, int64_t dst_bytes) {
    HGeom g;
    RadLayout L;
    int rc = mgeom(p, n_p, operand, &g);
    if (rc == RAD_OK) rc = hcrows_enc_layout(g, "r4d.mtp.e4m3.g128", enc, sel, pl, n, &L);
    return rc != RAD_OK ? rc : hcrows_relayout(g, pl, dst, dst_bytes);
}

extern "C" int RAD_FP8L_FN(rad_unrelayout_mtp_e4m3)(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const void* src, int64_t src_bytes,
                                           const RadTensor* pl, int n) {
    HGeom g;
    RadLayout L;
    int rc = mgeom(p, n_p, operand, &g);
    if (rc == RAD_OK) rc = hcrows_enc_layout(g, "r4d.mtp.e4m3.g128", enc, sel, pl, n, &L);
    return rc != RAD_OK ? rc : hcrows_unrelayout(g, src, src_bytes, pl, n);
}

/* ================================================================= embed_lookup_q's table
 *
 * The gather reads the table as stored, so this hook only checks that it can: E4M3 codes with one
 * bf16 scale for the whole table (`fp8_e4m3*bf16[*x*]`, the n-gram table's recipe), or plain bf16
 * as the checkpoint ships it. libavx's host gather (avx_layout_ngram) accepts the same two forms
 * with the same checks, so neither refuses at declare a table the other reads. */
extern "C" int RAD_FP8L_FN(rad_layout_embed_q)(const RadParam* p, int n_p, int operand,
                                      const RadEncoding* enc, const int* sel,
                                      const RadTensor* pl, int n, RadLayout* out) {
    (void)out;
    enum { EQ_WTE = 1, EQ_SCALE = 2 };
    if (operand != EQ_WTE && operand != EQ_SCALE) return RAD_E_UNSUPPORTED;
    const long long rows = rad_param_geti(p, n_p, "n_vocab", 0);
    const long long dim  = rad_param_geti(p, n_p, "n_embd", 0);
    if (rows <= 0 || dim <= 0) return RAD_E_SHAPE;
    if (rad_enc_is(enc, "plain") && enc->n_planes == 1 && enc->plane[0].dtype == RAD_BF16) {
        if (operand != EQ_WTE) return RAD_E_DTYPE;
        if (n != 1 || !pl || !RAD_FP8L_FN(enc)::dims(pl[0], rows, dim)) return RAD_E_SHAPE;
        return RAD_E_UNSUPPORTED;
    }
    const RadEncPlane* sc = rad_enc_plane(enc, "scale");
    if (!rad_enc_is(enc, "affine") || enc->n_planes != 2 || enc->transform[0] ||
        enc->plane[0].dtype != RAD_F8E4M3 || !sc || sc->dtype != RAD_BF16 || sc->block[0] != 0 ||
        sc->block[1] != 0)
        return RAD_E_DTYPE;
    if (n != 1 || !pl || !sel) return RAD_E_SHAPE;
    if (!RAD_FP8L_FN(enc)::selects(enc, sel, n, operand == EQ_WTE ? "codes" : "scale")) return RAD_E_SHAPE;
    if (!RAD_FP8L_FN(enc)::dims(pl[0], operand == EQ_WTE ? rows : 1, operand == EQ_WTE ? dim : 1))
        return RAD_E_SHAPE;
    return RAD_E_UNSUPPORTED;
}
#if RAD_FP8L_IS_R4D

/* ================================================================= embed_lookup's table
 *
 * The bf16 gather reads a plain bf16 table as stored; a table on the int8 grid is the IQR gather's
 * (embed_lookup_iqr, r4d_iqr_layout.cpp), kept at its codes' width. */
extern "C" int RAD_FP8L_FN(rad_layout_embed_bf16)(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* pl, int n, RadLayout* out) {
    (void)p; (void)n_p; (void)sel; (void)pl; (void)n; (void)out;
    enum { E_WTE = 1 };
    if (operand != E_WTE) return RAD_E_UNSUPPORTED;
    return rad_enc_is(enc, "plain") ? RAD_E_UNSUPPORTED : RAD_E_DTYPE;
}
#endif

#undef RAD_FP8L_SYM
#undef RAD_FP8L_FN
#undef RAD_FP8L_CAT
#undef RAD_FP8L_CAT2

#endif /* RAD_GPU_FP8_LAYOUT_H */
