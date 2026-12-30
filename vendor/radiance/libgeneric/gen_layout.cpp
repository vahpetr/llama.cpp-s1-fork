/* gen_layout.cpp -- host-only weight layout and relayout hooks for libgeneric's embed_lookup
 * and logit_rerank rows. Uses the canonical packed-weight tags ("r4d.fp8lm.b128",
 * "r4d.i8lm.r128", "r4d.iqr.embed", "r4d.iqr.lm") so weights packed for chip-specific
 * logits_gemm rows are shared directly with libgeneric's rerank and embedding rows.
 */

#include "gen_plugin.h"
#include "gen_iqr.h"
#include "rad_encoding.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

using namespace gen_iqr;

namespace {

constexpr int64_t kFp8Block = 128;

inline int64_t lm_row_bytes(int64_t K) {
    return ((K + 2 * (K / kFp8Block) + 15) / 16) * 16;
}

inline int64_t pgeti(const RadParam* p, int n_p, const char* k, int64_t dflt = 0) {
    return rad_param_geti(p, n_p, k, dflt);
}

inline const char* enc_role(const RadEncoding* e, const int* sel, int i) {
    return (e && sel && sel[i] >= 0 && sel[i] < e->n_planes) ? e->plane[sel[i]].role : "";
}

inline bool enc_selects(const RadEncoding* e, const int* sel, int n, const char* a,
                        const char* b = nullptr) {
    const int want = b ? 2 : 1;
    if (n != want) return false;
    if (std::strncmp(enc_role(e, sel, 0), a, RAD_ENC_STR) != 0) return false;
    return !b || std::strncmp(enc_role(e, sel, 1), b, RAD_ENC_STR) == 0;
}

inline const uint8_t* enc_row(const RadTensor& t, int64_t r) {
    return (const uint8_t*)t.data + r * rad_dtype_bytes(t.dtype, t.shape[1]);
}

inline bool enc_dims(const RadTensor& t, int64_t rows, int64_t cols) {
    return t.rank == 2 && t.shape[0] == rows && t.shape[1] == cols;
}

inline bool enc_affine(const RadEncoding* e, uint32_t codes, uint32_t scale, int64_t br, int64_t bc,
                       const char* transform = "") {
    if (!e || !rad_enc_is(e, "affine")) return false;
    if (std::strncmp(e->transform, transform, RAD_ENC_STR) != 0) return false;
    if (e->n_planes != 2) return false;
    if (e->plane[0].dtype != codes || e->plane[0].block[1] != 1) return false;
    const int s = rad_enc_find(e, "scale");
    return s >= 0 && e->plane[s].dtype == scale && e->plane[s].kind == RAD_PLANE_TILED &&
           e->plane[s].block[0] == br && e->plane[s].block[1] == bc;
}

void lfill(RadLayout* out, const char* tag, uint32_t dt, int64_t d0, int64_t d1, int64_t bytes) {
    std::memset(out, 0, sizeof(*out));
    out->tag = tag;
    out->dtype = dt;
    out->rank = 2;
    out->shape[0] = d0;
    out->shape[1] = d1;
    out->align = 256;
    out->bytes = bytes;
}

/* ==================================================================== fp8 / i8 logits head */

struct FGeom { int64_t N, K, sn, sk; };

int lgeom(const RadParam* p, int n_p, FGeom* g) {
    g->N = pgeti(p, n_p, "n_vocab", 0);
    g->K = pgeti(p, n_p, "n_embd", 0);
    if (g->N <= 0 || g->K <= 0 || g->K % kFp8Block) return RAD_E_SHAPE;
    g->sn = (g->N + kFp8Block - 1) / kFp8Block;
    g->sk = g->K / kFp8Block;
    return RAD_OK;
}

int lm_enc_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                  const RadTensor* pl, int n, RadLayout* out, FGeom* gout, bool i8) {
    enum { LGL_W = 1 };
    if (!out || !pl) return RAD_E_INVAL;
    if (operand != LGL_W) return RAD_E_UNSUPPORTED;
    FGeom g;
    const int rc = lgeom(p, n_p, &g);
    if (rc != RAD_OK) return rc;
    if (i8 ? !enc_affine(enc, RAD_I8, RAD_BF16, 1, kFp8Block)
           : !enc_affine(enc, RAD_F8E4M3, RAD_BF16, kFp8Block, kFp8Block))
        return RAD_E_DTYPE;
    if (!enc_selects(enc, sel, n, "codes", "scale")) return RAD_E_SHAPE;
    if (!enc_dims(pl[0], g.N, g.K) || !enc_dims(pl[1], i8 ? g.N : g.sn, g.sk)) return RAD_E_SHAPE;
    const int64_t stride = lm_row_bytes(g.K);
    lfill(out, i8 ? "r4d.i8lm.r128" : "r4d.fp8lm.b128", i8 ? RAD_I8 : RAD_F8E4M3, g.N, stride,
          g.N * stride);
    if (gout) *gout = g;
    return RAD_OK;
}

/* ==================================================================== IQR helpers */

int log2_exact(int64_t v) {
    if (v <= 0 || (v & (v - 1))) return -1;
    int l = 0;
    while (((int64_t)1 << l) < v) ++l;
    return l;
}

int unsigned_bits(uint32_t dt) {
    static const uint32_t kU[] = { RAD_U1, RAD_U2, RAD_U3, RAD_U4, RAD_U5, RAD_U6, RAD_U7, RAD_U8 };
    for (int i = 0; i < 8; ++i)
        if (dt == kU[i]) return i + 1;
    return 0;
}

int signed_bits(uint32_t dt) {
    static const uint32_t kS[] = { RAD_I2, RAD_I3, RAD_I4, RAD_I5, RAD_I6, RAD_I7 };
    for (int i = 0; i < 6; ++i)
        if (dt == kS[i]) return i + 2;
    return 0;
}

bool scale_form(const RadEncoding* enc, int want_planes, uint32_t* out) {
    const RadEncPlane* sc = rad_enc_plane(enc, "scale");
    const RadEncPlane* s2 = rad_enc_plane(enc, "scale.1");
    if (sc && sc->kind == RAD_PLANE_TILED && sc->block[0] == 1 && sc->block[1] == 0 &&
        sc->dtype == RAD_F32 && !s2) {
        const RadEncPlane* cf = rad_enc_plane(enc, "scale.col");
        if (cf && (cf->kind != RAD_PLANE_TILED || cf->dtype != RAD_F32 || cf->block[0] != 0 ||
                   cf->block[1] != 128))
            return false;
        if (enc->n_planes != want_planes + (cf ? 1 : 0)) return false;
        *out = kRowF32;
        return true;
    }
    if (!sc || sc->kind != RAD_PLANE_TILED || sc->block[0] != 1 || sc->block[1] != 128)
        return false;
    if (!s2) {
        if (sc->dtype != RAD_BF16 || enc->n_planes != want_planes) return false;
        *out = kBf16;
        return true;
    }
    if (sc->dtype != RAD_F8E4M3 || enc->n_planes != want_planes + 1) return false;
    if (s2->kind != RAD_PLANE_TILED || (s2->dtype != RAD_F32 && s2->dtype != RAD_BF16) ||
        s2->block[1] != 0 || (s2->block[0] != 0 && s2->block[0] != 1))
        return false;
    *out = s2->block[0] == 0 ? kE4m3Tensor : kE4m3Row;
    return true;
}

bool classify(const RadEncoding* enc, const char* tr, Form* f, int64_t* entries) {
    *f = Form{};
    *entries = 0;
    if (!enc || std::strncmp(enc->transform, tr, RAD_ENC_STR) != 0) return false;
    const RadEncPlane& cp = enc->plane[0];
    if (std::strncmp(cp.role, "codes", RAD_ENC_STR) != 0) return false;
    if (rad_enc_is(enc, "trellis")) {
        const RadEncPlane* tp = rad_enc_plane(enc, "trellis");
        const RadEncPlane* mp = rad_enc_plane(enc, "trellis.mad");
        const int b = unsigned_bits(cp.dtype);
        uint32_t sc = 0;
        if (!tp || !b || cp.block[0] != 1 || cp.block[1] != 1 || !scale_form(enc, mp ? 4 : 3, &sc))
            return false;
        if (mp && (mp->kind != RAD_PLANE_TABLE || mp->dtype != RAD_U32 || mp->extent[0] != 2 ||
                   mp->extent[1] != 1))
            return false;
        const int L = log2_exact(tp->extent[0]);
        const int lrun = log2_exact(tp->block[0]);
        const int lrb = tp->block[1] > 1 ? log2_exact(tp->block[1]) : 0;
        if (tp->kind != RAD_PLANE_TABLE || tp->dtype != RAD_I8 || tp->extent[1] != 1 || L <= b ||
            L > (mp ? 16 : 14) || lrun < 4 || lrb < 0 || lrb > lrun)
            return false;
        f->kind = mp ? kTrellisMad : kTrellis; f->bits = (uint32_t)b; f->L = (uint32_t)L;
        f->lrun = (uint32_t)lrun; f->lrb = (uint32_t)lrb; f->scale = sc;
        *entries = tp->extent[0];
        return span(*f) <= 16;
    }
    if (!rad_enc_is(enc, "affine")) return false;
    uint32_t sc = 0;
    if (cp.block[0] != 1) return false;
    if (cp.block[1] > 1) {
        const RadEncPlane* gr = rad_enc_plane(enc, "grid");
        const int b = unsigned_bits(cp.dtype) ? unsigned_bits(cp.dtype)
                    : cp.dtype == RAD_U9 ? 9 : cp.dtype == RAD_U10 ? 10 : cp.dtype == RAD_U11 ? 11
                    : cp.dtype == RAD_U12 ? 12 : 0;
        const int lv = log2_exact(cp.block[1]);
        if (!gr || !b || lv < 1 || lv > 2 || !scale_form(enc, 3, &sc) || sc != kBf16 ||
            gr->kind != RAD_PLANE_TABLE || gr->dtype != RAD_I8 || gr->extent[1] != cp.block[1] ||
            gr->extent[0] < 1 || gr->extent[0] > ((int64_t)1 << b) ||
            ((int64_t)1 << b) * cp.block[1] > 16384)
            return false;
        f->kind = kGrid; f->bits = (uint32_t)b; f->lv = (uint32_t)lv; f->scale = kBf16;
        *entries = gr->extent[0];
        return true;
    }
    if (const int b = signed_bits(cp.dtype)) {
        if (!scale_form(enc, 2, &sc) || sc != kBf16) return false;
        f->kind = kSigned; f->bits = (uint32_t)b;
        return true;
    }
    const int b = unsigned_bits(cp.dtype);
    if (!b || b > 8 || (b == 8 && !rad_enc_plane(enc, "zero"))) return false;
    if (const RadEncPlane* zp = rad_enc_plane(enc, "zero")) {
        if (!scale_form(enc, 3, &sc) || sc != kBf16 || !unsigned_bits(zp->dtype) ||
            zp->block[0] != 1 || zp->block[1] != 128)
            return false;
        f->kind = kZero; f->bits = (uint32_t)b;
        return true;
    }
    if (const RadEncPlane* tp = rad_enc_plane(enc, "table")) {
        if (!scale_form(enc, 3, &sc) || sc != kBf16 || tp->kind != RAD_PLANE_TABLE ||
            tp->dtype != RAD_I8 || tp->extent[0] != 1 || tp->extent[1] < 2 ||
            tp->extent[1] > ((int64_t)1 << b))
            return false;
        f->kind = kTable; f->bits = (uint32_t)b;
        *entries = tp->extent[1];
        return true;
    }
    return false;
}

struct Planes {
    const RadTensor *codes = nullptr, *aux = nullptr, *scale = nullptr, *scale2 = nullptr,
                    *mad = nullptr, *colf = nullptr;
};

bool planes_of(const RadEncoding* enc, const int* sel, const RadTensor* pl, int n, Planes* o) {
    if (!sel || !pl) return false;
    for (int i = 0; i < n; ++i) {
        const char* r = enc_role(enc, sel, i);
        if (!std::strncmp(r, "codes", RAD_ENC_STR)) o->codes = &pl[i];
        else if (!std::strncmp(r, "scale", RAD_ENC_STR)) o->scale = &pl[i];
        else if (!std::strncmp(r, "scale.1", RAD_ENC_STR)) o->scale2 = &pl[i];
        else if (!std::strncmp(r, "trellis.mad", RAD_ENC_STR)) o->mad = &pl[i];
        else if (!std::strncmp(r, "scale.col", RAD_ENC_STR)) o->colf = &pl[i];
        else if (!std::strncmp(r, "zero", RAD_ENC_STR) || !std::strncmp(r, "table", RAD_ENC_STR) ||
                 !std::strncmp(r, "grid", RAD_ENC_STR) || !std::strncmp(r, "trellis", RAD_ENC_STR))
            o->aux = &pl[i];
        else return false;
    }
    return true;
}

uint16_t own_scale(const Form& f, const Planes& v, int64_t r, int64_t kb) {
    if (f.scale == kBf16) return ((const uint16_t*)enc_row(*v.scale, r))[kb];
    const uint8_t e = enc_row(*v.scale, r)[kb];
    const float s2 = rad_load_f32(v.scale2->data, v.scale2->dtype, f.scale == kE4m3Row ? r : 0);
    const float x = s2 * rad_fp8e4m3_to_f32(e);
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

int embed_view(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
               const RadTensor* pl, int n, Form* f, int64_t* entries, Planes* v, int64_t* rows,
               int64_t* dim) {
    enum { EL_WTE = 1 };
    if (operand != EL_WTE) return RAD_E_UNSUPPORTED;
    *rows = pgeti(p, n_p, "n_vocab", 0);
    *dim = pgeti(p, n_p, "n_embd", 0);
    if (*rows <= 0 || *dim <= 0 || *dim % 128) return RAD_E_SHAPE;
    if (!enc || rad_enc_is(enc, "plain")) return RAD_E_DTYPE;
    const bool rot = !std::strncmp(enc->transform, "fwht128", RAD_ENC_STR);
    const RadEncPlane& cp = enc->plane[0];
    uint32_t sc = 0;
    if (!std::strncmp(cp.role, "codes", RAD_ENC_STR) && cp.dtype == RAD_I8 &&
        rad_enc_is(enc, "affine") && (rot || enc->transform[0] == '\0') &&
        cp.block[0] == 1 && cp.block[1] == 1 && scale_form(enc, 2, &sc) && sc == kBf16) {
        *f = Form{};
        *entries = 0;
        f->kind = kSigned;
        f->bits = 8;
    } else if (!classify(enc, rot ? "fwht128" : "", f, entries)) {
        return RAD_E_DTYPE;
    }
    f->rot = rot ? 1u : 0u;
    if (!embed_built(word(*f))) return RAD_E_DTYPE;
    if (!planes_of(enc, sel, pl, n, v) || !v->codes || !v->scale) return RAD_E_SHAPE;
    if ((f->kind != kSigned) != (v->aux != nullptr)) return RAD_E_SHAPE;
    if ((f->scale != kBf16) != (v->scale2 != nullptr)) return RAD_E_SHAPE;
    const int64_t nkb = *dim / 128;
    if (!enc_dims(*v->codes, *rows, code_cols(*f, *dim)) || !enc_dims(*v->scale, *rows, nkb))
        return RAD_E_SHAPE;
    if (f->kind == kTrellis && *rows % (1ll << f->lrun)) return RAD_E_SHAPE;
    if (f->kind == kZero && !enc_dims(*v->aux, *rows, nkb)) return RAD_E_SHAPE;
    return RAD_OK;
}

int lm_view(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
            const RadTensor* pl, int n, Form* f, int64_t* entries, Planes* v, int64_t* rows,
            int64_t* dim) {
    enum { LG_W = 1 };
    if (operand != LG_W) return RAD_E_UNSUPPORTED;
    *rows = pgeti(p, n_p, "n_vocab", 0);
    *dim = pgeti(p, n_p, "n_embd", 0);
    if (*rows <= 0 || *dim <= 0 || *dim % 128) return RAD_E_SHAPE;
    if (!classify(enc, "", f, entries) || !lm_built(word(*f))) return RAD_E_DTYPE;
    if (!planes_of(enc, sel, pl, n, v) || !v->codes || !v->scale || !v->aux) return RAD_E_SHAPE;
    if (!enc_dims(*v->codes, *rows, *dim) || !enc_dims(*v->scale, *rows, *dim / 128))
        return RAD_E_SHAPE;
    return RAD_OK;
}

}  /* namespace */

/* ==================================================================== exported layout hooks */

extern "C" int gen_rad_layout_embed_bf16(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* pl, int n, RadLayout* out) {
    (void)p; (void)n_p; (void)sel; (void)pl; (void)n; (void)out;
    enum { E_WTE = 1 };
    if (operand != E_WTE) return RAD_E_UNSUPPORTED;
    return rad_enc_is(enc, "plain") ? RAD_E_UNSUPPORTED : RAD_E_DTYPE;
}

extern "C" int gen_rad_layout_embed_q(const RadParam* p, int n_p, int operand,
                                      const RadEncoding* enc, const int* sel,
                                      const RadTensor* pl, int n, RadLayout* out) {
    (void)out;
    enum { EQ_WTE = 1, EQ_SCALE = 2 };
    if (operand != EQ_WTE && operand != EQ_SCALE) return RAD_E_UNSUPPORTED;
    const int64_t rows = pgeti(p, n_p, "n_vocab", 0);
    const int64_t dim  = pgeti(p, n_p, "n_embd", 0);
    if (rows <= 0 || dim <= 0) return RAD_E_SHAPE;
    if (rad_enc_is(enc, "plain") && enc->n_planes == 1 && enc->plane[0].dtype == RAD_BF16) {
        if (operand != EQ_WTE) return RAD_E_DTYPE;
        if (n != 1 || !pl || !enc_dims(pl[0], rows, dim)) return RAD_E_SHAPE;
        return RAD_E_UNSUPPORTED;
    }
    const RadEncPlane* sc = rad_enc_plane(enc, "scale");
    /* One scale for the table (`block` 0 x 0), or one a row (`block` 1 x *, Engram's tables). */
    const bool per_row = sc && sc->block[0] == 1 && sc->block[1] == 0;
    if (!rad_enc_is(enc, "affine") || enc->n_planes != 2 || enc->transform[0] ||
        enc->plane[0].dtype != RAD_F8E4M3 || !sc ||
        !(sc->dtype == RAD_BF16 || (per_row && sc->dtype == RAD_F32)) ||
        (!per_row && (sc->block[0] != 0 || sc->block[1] != 0)))
        return RAD_E_DTYPE;
    if (n != 1 || !pl || !sel) return RAD_E_SHAPE;
    if (!enc_selects(enc, sel, n, operand == EQ_WTE ? "codes" : "scale")) return RAD_E_SHAPE;
    if (!enc_dims(pl[0], operand == EQ_WTE || per_row ? rows : 1, operand == EQ_WTE ? dim : 1))
        return RAD_E_SHAPE;
    return RAD_E_UNSUPPORTED;
}

extern "C" int gen_rad_layout_fp8_logits(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* pl, int n, RadLayout* out) {
    return lm_enc_layout(p, n_p, operand, enc, sel, pl, n, out, nullptr, false);
}

extern "C" int gen_rad_relayout_fp8_logits(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const RadTensor* pl, int n, void* dst,
                                           int64_t dst_bytes) {
    RadLayout L;
    FGeom g;
    const int rc = lm_enc_layout(p, n_p, operand, enc, sel, pl, n, &L, &g, false);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != L.bytes || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;
    const int64_t stride = lm_row_bytes(g.K);
    const uint8_t* codes = (const uint8_t*)pl[0].data;
    const uint16_t* sc = (const uint16_t*)pl[1].data;
    uint8_t* d = (uint8_t*)dst;
    std::memset(d, 0, (size_t)dst_bytes);
    for (int64_t r = 0; r < g.N; ++r) {
        uint8_t* row = d + r * stride;
        std::memcpy(row, codes + r * g.K, (size_t)g.K);
        std::memcpy(row + g.K, sc + (r / kFp8Block) * g.sk, (size_t)(2 * g.sk));
    }
    return RAD_OK;
}

extern "C" int gen_rad_unrelayout_fp8_logits(const RadParam* p, int n_p, int operand,
                                             const RadEncoding* enc, const int* sel,
                                             const void* src, int64_t src_bytes,
                                             const RadTensor* pl, int n) {
    RadLayout L;
    FGeom g;
    const int rc = lm_enc_layout(p, n_p, operand, enc, sel, pl, n, &L, &g, false);
    if (rc != RAD_OK) return rc;
    if (src_bytes != L.bytes || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;
    const int64_t stride = lm_row_bytes(g.K);
    const uint8_t* s = (const uint8_t*)src;
    uint8_t* codes = (uint8_t*)pl[0].data;
    uint16_t* sc = (uint16_t*)pl[1].data;
    for (int64_t r = 0; r < g.N; ++r) {
        std::memcpy(codes + r * g.K, s + r * stride, (size_t)g.K);
        if (r % kFp8Block == 0)
            std::memcpy(sc + (r / kFp8Block) * g.sk, s + r * stride + g.K, (size_t)(2 * g.sk));
    }
    return RAD_OK;
}

extern "C" int gen_rad_layout_i8_logits(const RadParam* p, int n_p, int operand,
                                        const RadEncoding* enc, const int* sel,
                                        const RadTensor* pl, int n, RadLayout* out) {
    return lm_enc_layout(p, n_p, operand, enc, sel, pl, n, out, nullptr, true);
}

extern "C" int gen_rad_relayout_i8_logits(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel,
                                          const RadTensor* pl, int n, void* dst,
                                          int64_t dst_bytes) {
    RadLayout L;
    FGeom g;
    const int rc = lm_enc_layout(p, n_p, operand, enc, sel, pl, n, &L, &g, true);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != L.bytes || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;
    const int64_t stride = lm_row_bytes(g.K);
    const uint8_t* codes = (const uint8_t*)pl[0].data;
    const uint16_t* sc = (const uint16_t*)pl[1].data;
    uint8_t* d = (uint8_t*)dst;
    const int64_t used = g.K + 2 * g.sk;
    for (int64_t r = 0; r < g.N; ++r) {
        uint8_t* row = d + r * stride;
        std::memcpy(row, codes + r * g.K, (size_t)g.K);
        std::memcpy(row + g.K, sc + r * g.sk, (size_t)(2 * g.sk));
        if (stride > used) std::memset(row + used, 0, (size_t)(stride - used));
    }
    if (dst_bytes > g.N * stride)
        std::memset(d + g.N * stride, 0, (size_t)(dst_bytes - g.N * stride));
    return RAD_OK;
}

extern "C" int gen_rad_unrelayout_i8_logits(const RadParam* p, int n_p, int operand,
                                            const RadEncoding* enc, const int* sel,
                                            const void* src, int64_t src_bytes,
                                            const RadTensor* pl, int n) {
    RadLayout L;
    FGeom g;
    const int rc = lm_enc_layout(p, n_p, operand, enc, sel, pl, n, &L, &g, true);
    if (rc != RAD_OK) return rc;
    if (src_bytes != L.bytes || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;
    const int64_t stride = lm_row_bytes(g.K);
    const uint8_t* s = (const uint8_t*)src;
    uint8_t* codes = (uint8_t*)pl[0].data;
    uint16_t* sc = (uint16_t*)pl[1].data;
    for (int64_t r = 0; r < g.N; ++r) {
        std::memcpy(codes + r * g.K, s + r * stride, (size_t)g.K);
        std::memcpy(sc + r * g.sk, s + r * stride + g.K, (size_t)(2 * g.sk));
    }
    return RAD_OK;
}

extern "C" int gen_rad_layout_iqr_embed(const RadParam* p, int n_p, int operand,
                                        const RadEncoding* enc, const int* sel, const RadTensor* pl,
                                        int n, RadLayout* out) {
    if (!out) return RAD_E_INVAL;
    Form f;
    int64_t entries = 0, rows = 0, dim = 0;
    Planes v;
    const int rc = embed_view(p, n_p, operand, enc, sel, pl, n, &f, &entries, &v, &rows, &dim);
    if (rc != RAD_OK) return rc;
    lfill(out, "r4d.iqr.embed", GEN_DT_IQR_W | word(f), rows, dim, embed_off(f, rows, dim).bytes);
    return RAD_OK;
}

extern "C" int gen_rad_relayout_iqr_embed(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel,
                                          const RadTensor* pl, int n, void* dst,
                                          int64_t dst_bytes) {
    Form f;
    int64_t entries = 0, rows = 0, dim = 0;
    Planes v;
    const int rc = embed_view(p, n_p, operand, enc, sel, pl, n, &f, &entries, &v, &rows, &dim);
    if (rc != RAD_OK) return rc;
    const EmbedOff o = embed_off(f, rows, dim);
    if (dst_bytes != o.bytes || !v.codes->data || !v.scale->data || (v.aux && !v.aux->data) ||
        (v.scale2 && !v.scale2->data))
        return RAD_E_SHAPE;
    uint8_t* d = (uint8_t*)dst;
    const int64_t nkb = dim / 128, crow = rad_dtype_bytes(v.codes->dtype, v.codes->shape[1]);
    if (crow != o.codes_row) return RAD_E_SHAPE;
    std::memcpy(d, v.codes->data, (size_t)(rows * crow));
    if (dst_bytes > rows * crow) std::memset(d + rows * crow, 0, (size_t)(dst_bytes - rows * crow));
    uint8_t* aux = d + o.aux;
    if (f.kind == kTable || f.kind == kGrid || f.kind == kTrellis) {
        const int64_t na = f.kind == kGrid ? entries << f.lv : entries;
        const int8_t* t = (const int8_t*)v.aux->data;
        for (int64_t i = 0; i < na; ++i)
            if (t[i] < -127) return RAD_E_FORMAT;
        std::memcpy(aux, t, (size_t)na);
    } else if (f.kind == kZero) {
        const int zb = unsigned_bits(v.aux->dtype);
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t kb = 0; kb < nkb; ++kb)
                aux[r * nkb + kb] = (uint8_t)rad_load_bits(enc_row(*v.aux, r), zb, kb);
    }
    const int64_t sb = f.scale == kBf16 ? 2 : 1;
    for (int64_t r = 0; r < rows; ++r)
        std::memcpy(d + o.sc + r * nkb * sb, enc_row(*v.scale, r), (size_t)(nkb * sb));
    if (f.scale != kBf16) {
        float* s2 = (float*)(d + o.s2);
        for (int64_t r = 0; r < (f.scale == kE4m3Row ? rows : 1); ++r)
            s2[r] = rad_load_f32(v.scale2->data, v.scale2->dtype, r);
    }
    if (f.lrb) {
        uint16_t* bp = (uint16_t*)(d + o.blk);
        const int64_t rb = 1ll << f.lrb;
        for (int64_t b = 0; b < rows / rb; ++b)
            for (int64_t kb = 0; kb < nkb; ++kb) {
                uint16_t m = 0;
                for (int64_t r = b * rb; r < b * rb + rb; ++r)
                    m = std::max(m, own_scale(f, v, r, kb));
                bp[b * nkb + kb] = m;
            }
    }
    return RAD_OK;
}

extern "C" int gen_rad_layout_iqr_logits(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* pl, int n, RadLayout* out) {
    if (!out) return RAD_E_INVAL;
    Form f;
    int64_t entries = 0, rows = 0, dim = 0;
    Planes v;
    const int rc = lm_view(p, n_p, operand, enc, sel, pl, n, &f, &entries, &v, &rows, &dim);
    if (rc != RAD_OK) return rc;
    lfill(out, "r4d.iqr.lm", GEN_DT_IQR_W | word(f), rows, lm_row(f, dim), lm_bytes(f, rows, dim));
    return RAD_OK;
}

extern "C" int gen_rad_relayout_iqr_logits(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const RadTensor* pl, int n, void* dst,
                                           int64_t dst_bytes) {
    Form f;
    int64_t entries = 0, rows = 0, dim = 0;
    Planes v;
    const int rc = lm_view(p, n_p, operand, enc, sel, pl, n, &f, &entries, &v, &rows, &dim);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != lm_bytes(f, rows, dim) || !v.codes->data || !v.scale->data || !v.aux->data)
        return RAD_E_SHAPE;
    uint8_t* d = (uint8_t*)dst;
    const int64_t stride = lm_row(f, dim), cb = dim / 8 * f.bits, nkb = dim / 128;
    const int64_t used = cb + 2 * nkb;
    for (int64_t r = 0; r < rows; ++r) {
        uint8_t* row = d + r * stride;
        std::memcpy(row, enc_row(*v.codes, r), (size_t)cb);
        std::memcpy(row + cb, enc_row(*v.scale, r), (size_t)(2 * nkb));
        if (stride > used) std::memset(row + used, 0, (size_t)(stride - used));
    }
    if (dst_bytes > rows * stride)
        std::memset(d + rows * stride, 0, (size_t)(dst_bytes - rows * stride));
    const int8_t* t = (const int8_t*)v.aux->data;
    for (int64_t i = 0; i < entries; ++i)
        if (t[i] < -127) return RAD_E_FORMAT;
    std::memcpy(d + lm_tab(f, rows, dim), t, (size_t)entries);
    return RAD_OK;
}

extern "C" int gen_rad_unrelayout_iqr_logits(const RadParam* p, int n_p, int operand,
                                             const RadEncoding* enc, const int* sel,
                                             const void* src, int64_t src_bytes,
                                             const RadTensor* pl, int n) {
    Form f;
    int64_t entries = 0, rows = 0, dim = 0;
    Planes v;
    const int rc = lm_view(p, n_p, operand, enc, sel, pl, n, &f, &entries, &v, &rows, &dim);
    if (rc != RAD_OK) return rc;
    if (src_bytes != lm_bytes(f, rows, dim) || !v.codes->data || !v.scale->data || !v.aux->data)
        return RAD_E_SHAPE;
    const uint8_t* s = (const uint8_t*)src;
    const int64_t stride = lm_row(f, dim), cb = dim / 8 * f.bits, nkb = dim / 128;
    for (int64_t r = 0; r < rows; ++r) {
        std::memcpy((uint8_t*)v.codes->data + r * cb, s + r * stride, (size_t)cb);
        std::memcpy((uint8_t*)v.scale->data + r * nkb * 2, s + r * stride + cb, (size_t)(2 * nkb));
    }
    std::memcpy(v.aux->data, s + lm_tab(f, rows, dim), (size_t)entries);
    return RAD_OK;
}
