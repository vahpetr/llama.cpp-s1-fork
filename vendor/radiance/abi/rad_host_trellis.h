/* rad_host_trellis.h -- the host gemm_nt_q view of a column trellis.
 *
 * The codes stay packed. A state is the low L bits of the codes up to and including
 * this row, wrapping within the same run. libref and libavx share the stored form,
 * but recover the states independently. See libquant/lq_grid.cpp, grid_tcq_decode.
 */
#ifndef RAD_HOST_TRELLIS_H
#define RAD_HOST_TRELLIS_H

#include "rad_host_common.h"
#include "rad_planes.h"

namespace rad_host_trellis {

constexpr uint32_t kCodes = RAD_DT_PLUGIN_BASE + 128;
constexpr int kGroup = 128;
constexpr int kStateBits = 16;  /* at most this many u1 codes per state */

static inline int code_bits(uint32_t dt) {
    int sign = 0;
    const int b = dt == RAD_U8 ? 8 : rad_dtype_packed_int(dt, &sign);
    return !sign && b <= 8 ? b : 0;
}

/* How many successive codes make up a state. Only the low L bits survive. */
static inline int span(int64_t states, int bits) {
    if (!bits || states <= (1 << bits) || states > (1 << kStateBits) || (states & (states - 1)))
        return 0;
    int n = 1;
    while ((1 << (bits * n)) < states) ++n;
    return n;
}

static inline bool matrix(const RadTensor& t, uint32_t dt, int64_t rows, int64_t cols) {
    return t.dtype == dt && t.rank == 2 && t.shape[0] == rows && t.shape[1] == cols;
}

static inline int layout(const RadParam* p, int np, int operand, const RadEncoding* enc,
                         const int* sel, const RadTensor* t, int n, RadLayout* out) {
    if (!sel || !t || !out || n < 1) return RAD_E_INVAL;
    if (enc->n_planes < 3 || enc->n_planes > RAD_ENC_MAX_PLANES) return RAD_E_DTYPE;
    const auto* tr = rad_enc_plane(enc, "trellis");
    const auto* mad = rad_enc_plane(enc, "trellis.mad");
    const auto* sc = rad_enc_plane(enc, "scale");
    const auto* col = rad_enc_plane(enc, "scale.col");
    const auto* s2 = rad_enc_plane(enc, "scale.1");
    const auto& c = enc->plane[0];
    if (!tr || !sc || (col && s2) || enc->n_planes != 3 + !!mad + !!col + !!s2 ||
        std::strcmp(rad_param_gets(p, np, "dtype", ""), "i8a8h") ||
        rad_param_geti(p, np, "group", 0) != kGroup || rad_enc_fwht(enc) != kGroup ||
        std::strncmp(c.role, "codes", RAD_ENC_STR) || c.kind != RAD_PLANE_TILED ||
        c.block[0] != 1 || c.block[1] != 1 || tr->kind != RAD_PLANE_TABLE ||
        tr->dtype != RAD_I8 || tr->extent[1] != 1 || tr->block[1] != 1 ||
        (mad && (mad->kind != RAD_PLANE_TABLE || mad->dtype != RAD_U32 ||
                 mad->extent[0] != 2 || mad->extent[1] != 1)))
        return RAD_E_DTYPE;
    /* The three scale views of decl_w8h_views in arch/common/rad_linear.h. */
    if (sc->kind != RAD_PLANE_TILED || sc->block[0] != 1 ||
        sc->block[1] != (col ? 0 : kGroup) ||
        sc->dtype != (col ? RAD_F32 : s2 ? RAD_F8E4M3 : RAD_BF16) ||
        (col && (col->kind != RAD_PLANE_TILED || col->dtype != RAD_F32 ||
                 col->block[0] != 0 || col->block[1] != kGroup)) ||
        (s2 && (s2->kind != RAD_PLANE_TILED || (s2->dtype != RAD_F32 && s2->dtype != RAD_BF16) ||
                (s2->block[0] != 0 && s2->block[0] != 1) || s2->block[1] != 0)))
        return RAD_E_DTYPE;

    const int64_t N = rad_param_geti(p, np, "N", 0), K = rad_param_geti(p, np, "K", 0);
    const int64_t T = tr->block[0], S = tr->extent[0];
    const int width = span(S, code_bits(c.dtype));
    if (!width) return RAD_E_DTYPE;
    /* Leave room for the largest table and the joined header, constants and
     * padding. Each run, including a short final run, must contain its seam. */
    constexpr int64_t overhead = 2 * (1 << kStateBits);
    if (N <= 0 || K <= 0 || K % kGroup || K > INT64_MAX / 8 ||
        N > (INT64_MAX - overhead) / K || T < width ||
        (N % T && N % T < width) || rad_param_geti(p, np, "w_rb", 0) > 1 ||
        rad_param_geti(p, np, "pb1", 0) || rad_param_geti(p, np, "pb2", 0))
        return RAD_E_SHAPE;
    if (operand == 3) {
        if (n != (col || s2 ? 2 : 1) || sel[0] != sc - enc->plane ||
            (n == 2 && sel[1] != (col ? col : s2) - enc->plane))
            return RAD_E_DTYPE;
        if (!matrix(t[0], sc->dtype, N, col ? 1 : K / kGroup) ||
            (col && !matrix(t[1], RAD_F32, 1, K / kGroup)) ||
            (s2 && !matrix(t[1], s2->dtype, s2->block[0] ? N : 1, 1)))
            return RAD_E_SHAPE;
        return rad_planes_layout(enc, sel, t, n, out);  /* one BF16 plane stays as is */
    }
    if (n != (mad ? 3 : 2) || sel[0] != 0 || sel[1] != tr - enc->plane ||
        (mad && sel[2] != mad - enc->plane))
        return RAD_E_DTYPE;
    if (!matrix(t[0], c.dtype, N, K) || !matrix(t[1], RAD_I8, S, 1) ||
        (mad && !matrix(t[2], RAD_U32, 2, 1)))
        return RAD_E_SHAPE;
    const int st = rad_planes_layout(enc, sel, t, n, out);
    if (st != RAD_OK) return st;
    out->tag = "host.trellis";
    out->dtype = kCodes;
    return RAD_OK;
}

/* A TABLE entry normally repeats its extents in block[]. Keep the trellis run
 * length there instead. The table extents are still in rows/cols. The plane
 * offsets and contents are unchanged, so rad_planes_unrelayout is its inverse. */
static inline int relayout(const RadEncoding* enc, const int* sel, const RadTensor* t, int n,
                           void* dst, int64_t bytes) {
    if (n == 3) {
        /* The fast path computes the values, the reference reads the table.
         * Enforce their agreement once at load, as the device layouts do. */
        if (!t[1].data || !t[2].data) return RAD_E_INVAL;
        uint32_t ab[2];
        std::memcpy(ab, t[2].data, sizeof ab);
        const auto* lut = static_cast<const int8_t*>(t[1].data);
        for (uint32_t s = 0; s < t[1].shape[0]; ++s) {
            const uint32_t h = (s * (ab[0] & 0xffffffu) + ab[1]) & 0x3f3f3f3fu;
            const int v = (h & 255) + ((h >> 8) & 255) + ((h >> 16) & 255) + (h >> 24);
            if (lut[s] != v - 126) return RAD_E_FORMAT;
        }
    }
    const int st = rad_planes_relayout(enc, sel, t, n, dst, bytes);
    if (st != RAD_OK) return st;
    auto* entries = reinterpret_cast<RadPlanesEntry*>(static_cast<uint8_t*>(dst) +
                                                       sizeof(RadPlanesHeader));
    entries[1].block[0] = enc->plane[sel[1]].block[0];
    return RAD_OK;
}

struct View {
    const uint8_t* codes = nullptr;
    const int8_t* lut = nullptr;
    const uint32_t* mad = nullptr;
    int64_t run = 0, pitch = 0, groups = 0;
    int bits = 0, width = 0;
    uint32_t mask = 0;
    const RadTensor* bf = nullptr;
    const float *row = nullptr, *col = nullptr;
    const uint8_t* fp8 = nullptr;
    const void* second = nullptr;
    uint32_t second_dt = 0;
    bool per_row = false;

    float scale(int64_t n, int64_t g) const {
        if (bf) return rad_load_f32(bf->data, RAD_BF16, n * bf->stride[0] + g * bf->stride[1]);
        if (row) return row[n] * col[g];
        const float s = rad_load_f32(fp8, RAD_F8E4M3, n * groups + g);
        return rad_bf16_to_f32(rad_f32_to_bf16(s * rad_load_f32(second, second_dt, per_row ? n : 0)));
    }

    int bind(const RadArgs* a, int64_t M, int64_t N, int64_t K) {
        const RadTensor &x = a->t[0], &sx = a->t[1], &w = a->t[2], &sw = a->t[3], &y = a->t[4];
        if (!sx.data || !sw.data) return RAD_E_INVAL;
        if (std::strcmp(rad_host::p_str(a, "dtype", ""), "i8a8h") ||
            x.dtype != RAD_I8 || sx.dtype != RAD_F32 ||
            (y.dtype != RAD_BF16 && y.dtype != RAD_F32 && y.dtype != RAD_F16))
            return RAD_E_DTYPE;
        groups = K / kGroup;
        if (K % kGroup || !groups || rad_host::p_int(a, "group", 0) != kGroup ||
            rad_host::p_int(a, "pb1", 0) || rad_host::p_int(a, "pb2", 0) ||
            rad_host::p_int(a, "w_rb", 0) > 1 || rad_tensor_numel(&sx) < M * groups ||
            rad_tensor_numel(&y) != M * N)
            return RAD_E_SHAPE;

        const RadPlanesEntry *c = nullptr, *t = nullptr, *ab = nullptr;
        codes = static_cast<const uint8_t*>(rad_planes_find(w.data, "codes", &c));
        lut = static_cast<const int8_t*>(rad_planes_find(w.data, "trellis", &t));
        mad = static_cast<const uint32_t*>(rad_planes_find(w.data, "trellis.mad", &ab));
        if (!codes || !lut || t->dtype != RAD_I8 || t->cols != 1 || t->row_bytes != 1 ||
            t->block[1] != 1 || (mad && (ab->dtype != RAD_U32 || ab->rows != 2 ||
                                         ab->cols != 1 || ab->row_bytes != 4)))
            return RAD_E_DTYPE;
        bits = code_bits(c->dtype);
        width = span(t->rows, bits);
        if (!width) return RAD_E_DTYPE;
        mask = (uint32_t)(t->rows - 1);
        run = t->block[0];
        pitch = c->row_bytes;
        if (c->rows != N || c->cols != K || pitch != rad_dtype_bytes(c->dtype, K) ||
            run < width || (N % run && N % run < width))
            return RAD_E_SHAPE;

        if (sw.dtype == RAD_BF16) {
            if (!matrix(sw, RAD_BF16, N, groups)) return RAD_E_SHAPE;
            bf = &sw;
        } else if (sw.dtype == RAD_F32 || sw.dtype == RAD_F8E4M3) {
            if (!matrix(sw, sw.dtype, N, K)) return RAD_E_SHAPE;
            const RadPlanesEntry *s = nullptr, *s2 = nullptr;
            const void* first = rad_planes_find(sw.data, "scale", &s);
            if (!first || s->rows != N || s->dtype != sw.dtype) return RAD_E_SHAPE;
            if (sw.dtype == RAD_F32) {
                row = static_cast<const float*>(first);
                col = static_cast<const float*>(rad_planes_find(sw.data, "scale.col", &s2));
                if (!col || s->cols != 1 || s2->rows != 1 || s2->cols != groups || s2->dtype != RAD_F32)
                    return RAD_E_SHAPE;
            } else {
                fp8 = static_cast<const uint8_t*>(first);
                second = rad_planes_find(sw.data, "scale.1", &s2);
                if (!second || s->cols != groups || (s2->rows != N && s2->rows != 1) || s2->cols != 1 ||
                    (s2->dtype != RAD_BF16 && s2->dtype != RAD_F32))
                    return RAD_E_SHAPE;
                per_row = s2->rows == N;
                second_dt = s2->dtype;
            }
        } else return RAD_E_DTYPE;
        return RAD_OK;
    }
};

}  /* namespace rad_host_trellis */
#endif
