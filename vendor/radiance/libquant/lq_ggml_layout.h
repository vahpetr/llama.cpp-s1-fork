/* lq_ggml_layout.h -- shared GGML native-block layout/relayout/unrelayout hooks for host plugins.
 *
 * Used by libavx/avx_registry.cpp and libref/ref_ggml.cpp (guarded by *_HAVE_GGML). Both host
 * libraries store the same native llama.cpp blocks under the same "ggml_<name>" tag.
 */
#ifndef LQ_GGML_LAYOUT_H
#define LQ_GGML_LAYOUT_H

#include "lq_ggml_dequant.h"
#include "lq_ggml_planes.h"
#include "rad_abi.h"
#include "rad_encoding.h"
#include "rad_plugin.h"

#include <cstdint>
#include <cstring>

namespace lq {
namespace ggml {

static inline const PlaneKind* ggml_kind_named(const char* s) {
    if (!s) return nullptr;
    for (uint32_t t = 0; t < 64; ++t) {
        const PlaneKind* k = plane_kind(t);
        if (k && !std::strcmp(k->name, s) && pack_of(t) && dequant_of(t)) return k;
    }
    return nullptr;
}

static inline int64_t ggml_pint(const RadParam* p, int n_p, const char* key) {
    const RadParam* q = rad_param_find(p, n_p, key);
    if (!q) return 0;
    if (q->kind == RAD_P_RANGE) return (int64_t)q->ihi;
    return q->kind == RAD_P_INT ? (int64_t)q->ival : 0;
}

/* The values a weight row holds: `K` for the GEMMs, `n_embd` for the vocabulary ops. */
static inline int64_t ggml_row_len(const RadParam* p, int n_p) {
    const int64_t K = ggml_pint(p, n_p, "K");
    return K > 0 ? K : ggml_pint(p, n_p, "n_embd");
}

/* The selection must be exactly the type's encoding, every plane in order. */
static inline int ggml_check(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                             const int* sel, int n_planes, const PlaneKind** out) {
    const RadParam* t = rad_param_find(p, n_p, "type");
    const PlaneKind* k = ggml_kind_named(t && t->kind == RAD_P_STR ? t->sval : nullptr);
    if (operand != 1 || !k || !enc || !sel) return RAD_E_DTYPE;
    const RadEncoding want = encoding_of(k->type);
    if (!rad_enc_equal(enc, &want) || n_planes != want.n_planes) return RAD_E_DTYPE;
    for (int i = 0; i < n_planes; ++i)
        if (sel[i] != i) return RAD_E_SHAPE;
    *out = k;
    return RAD_OK;
}

/* Plane i's row r, or null for a TABLE or per-tensor plane (pack and unpack do not touch those). */
static inline uint8_t* ggml_plane_row(const RadEncoding* enc, const RadTensor* planes, int i,
                                      int64_t r) {
    const RadEncPlane& pl = enc->plane[i];
    if (pl.kind == RAD_PLANE_TABLE || (pl.block[0] == 0 && pl.block[1] == 0)) return nullptr;
    const int64_t cols = planes[i].rank >= 2 ? planes[i].shape[1] : 0;
    return (uint8_t*)planes[i].data + r * rad_enc_row_bytes(pl.dtype, cols);
}

static inline int lq_ggml_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                 const int* sel, const RadTensor* planes, int n_planes,
                                 RadLayout* out) {
    if (n_planes <= 1) return RAD_E_UNSUPPORTED;
    const PlaneKind* k = nullptr;
    const int rc = ggml_check(p, n_p, operand, enc, sel, n_planes, &k);
    if (rc < 0) return rc;
    const int64_t K = ggml_row_len(p, n_p), rows = planes[0].rank >= 1 ? planes[0].shape[0] : 0;
    if (K <= 0 || K % k->block || rows <= 0) return RAD_E_SHAPE;
    std::memset(out, 0, sizeof *out);
    out->tag = k->tag;
    out->dtype = RAD_U8;
    out->rank = 2;
    out->shape[0] = rows;
    out->shape[1] = K / k->block * (int64_t)k->block_bytes;
    out->align = 64;
    out->bytes = out->shape[0] * out->shape[1];
    return RAD_OK;
}

static inline int lq_ggml_relayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                   const int* sel, const RadTensor* planes, int n_planes,
                                   void* dst, int64_t dst_bytes) {
    if (n_planes <= 1) return RAD_E_UNSUPPORTED;
    const PlaneKind* k = nullptr;
    const int rc = ggml_check(p, n_p, operand, enc, sel, n_planes, &k);
    if (rc < 0) return rc;
    const int64_t K = ggml_row_len(p, n_p), rows = planes[0].rank >= 1 ? planes[0].shape[0] : 0;
    const int64_t nb = K / k->block, rb = nb * (int64_t)k->block_bytes;
    if (K <= 0 || K % k->block || rows <= 0 || dst_bytes < rows * rb) return RAD_E_SHAPE;
    const PackFn pack = pack_of(k->type);
    const uint8_t* row[RAD_ENC_MAX_PLANES];
    for (int64_t r = 0; r < rows; ++r) {
        for (int i = 0; i < n_planes; ++i) row[i] = ggml_plane_row(enc, planes, i, r);
        pack(row, nb, (uint8_t*)dst + r * rb);
    }
    return RAD_OK;
}

static inline int lq_ggml_unrelayout(const RadParam* p, int n_p, int operand,
                                     const RadEncoding* enc, const int* sel, const void* src,
                                     int64_t src_bytes, const RadTensor* planes, int n_planes) {
    if (n_planes <= 1) return RAD_E_UNSUPPORTED;
    const PlaneKind* k = nullptr;
    const int rc = ggml_check(p, n_p, operand, enc, sel, n_planes, &k);
    if (rc < 0) return rc;
    const int64_t K = ggml_row_len(p, n_p), rows = planes[0].rank >= 1 ? planes[0].shape[0] : 0;
    const int64_t nb = K / k->block, rb = nb * (int64_t)k->block_bytes;
    if (K <= 0 || K % k->block || rows <= 0 || src_bytes < rows * rb) return RAD_E_SHAPE;
    uint8_t* row[RAD_ENC_MAX_PLANES];
    void* all[RAD_ENC_MAX_PLANES];
    for (int i = 0; i < n_planes; ++i) all[i] = planes[i].data;
    for (int64_t r = 0; r < rows; ++r) {
        for (int i = 0; i < n_planes; ++i) row[i] = ggml_plane_row(enc, planes, i, r);
        k->unpack((const uint8_t*)src + r * rb, nb, row);
    }
    write_shared(k->type, *enc, all);
    return RAD_OK;
}

}  /* namespace ggml */
}  /* namespace lq */

#endif /* LQ_GGML_LAYOUT_H */
