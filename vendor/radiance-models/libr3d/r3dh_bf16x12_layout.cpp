/* r3dh_bf16x12_layout.cpp -- the bf16x12 weight's layout / relayout / unrelayout hooks, for
 * gemm_bf16x12_nt_m16, _m64 and _tiled.
 *
 * Hand-port of kernelcommon/rad_gpu_layout.h's bf16x12 section (the shared implementation libr4d's
 * and libhalo's layout units compile), for libr3d's NATURAL-k-order stored form: the four regions
 * hold libquant's planes as they are (r3dh_args.h's region comment states the deviation and why --
 * libr4d stores the gfx12 WMMA B fragment's order, which here would be a gather the kernel cannot
 * avoid; natural order is gfx11's fragment order, r3dh_wmma.h). What the port keeps is everything
 * that is not the permutation: the encoding the rows read (libquant's bf16x12, four planes), the
 * refusals (an index past the table, an offset above its block's E, a raw block whose codes or
 * index padding are not zero), and the whole-table-on-every-rank rule. Within a block the value at
 * k sits at SM byte k, its offset at bit 4*(k&1) of D byte k>>1, and in a table row at entry k --
 * the order r3dh_gemm_bf16x12_nt_m64.hip states and reads. Host-only C++. */
#include "r3dh_args.h"
#include "r3dh_enc.h"

#include <cstdint>
#include <cstring>

namespace {

constexpr int X12_B = 1;   /* gemm_nt's weight operand */

/* The encoding libquant writes for a table of `cap` rows, the only one these rows read. */
RadEncoding x12_encoding(int64_t cap) {
    RadEncoding e;
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "bf16x12");
    rad_enc_add_plane(&e, "codes", RAD_U8, 1, 1);
    rad_enc_add_plane(&e, "d", RAD_U4, 1, 1);
    rad_enc_add_plane(&e, "e", RAD_U8, 1, R3DH_X12_BLOCK);
    rad_enc_add_table(&e, "esc", RAD_BF16, cap, R3DH_X12_BLOCK);
    return e;
}

struct X12Geom { long long N, K, cap; R3dhX12Regions r; };

const uint8_t* pdata(const RadTensor& t) { return (const uint8_t*)t.data; }

bool x12_dims(const RadTensor& t, int64_t rows, int64_t cols) {
    return t.rank == 2 && t.shape[0] == rows && t.shape[1] == cols;
}

void x12_fill(RadLayout* o, const char* tag, uint32_t dtype, long long r0, long long r1,
              long long bytes) {
    std::memset(o, 0, sizeof(*o));
    o->tag = tag;
    o->dtype = dtype;
    o->rank = 2;
    o->shape[0] = r0;
    o->shape[1] = r1;
    o->align = R3DH_X12_ALIGN;
    o->bytes = bytes;
}

/* The weight is every plane of a bf16x12 encoding, in order, at this rank's [N, K]. */
int x12_enc_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                   const RadTensor* pl, int n, RadLayout* out, X12Geom* gout) {
    if (!out || !pl) return RAD_E_INVAL;
    if (operand != X12_B) return RAD_E_UNSUPPORTED;
    if (!enc || !rad_enc_is(enc, "bf16x12") || enc->n_planes != 4) return RAD_E_DTYPE;
    const long long cap = enc->plane[3].extent[0];
    const RadEncoding want = x12_encoding(cap);
    if (!rad_enc_equal(enc, &want)) return RAD_E_DTYPE;
    const long long N = r3dh_pgeti_or(p, n_p, "N", 0), K = r3dh_pgeti_or(p, n_p, "K", 0);
    if (N <= 0 || K <= 0 || K % R3DH_X12_BLOCK || n != 4 || !sel) return RAD_E_SHAPE;
    static const char* const roles[4] = { "codes", "d", "e", "esc" };
    for (int i = 0; i < 4; ++i)
        if (std::strncmp(r3dh_enc::role(enc, sel, i), roles[i], RAD_ENC_STR) != 0)
            return RAD_E_SHAPE;
    if (!x12_dims(pl[0], N, K) || !x12_dims(pl[1], N, K) ||
        !x12_dims(pl[2], N, K / R3DH_X12_BLOCK) || !x12_dims(pl[3], cap, R3DH_X12_BLOCK))
        return RAD_E_SHAPE;
    const X12Geom g = { N, K, cap, r3dh_x12_regions(N, K, cap) };
    x12_fill(out, "r3d.bf16x12", R3DH_DT_BF16X12, N, K, g.r.bytes);
    if (gout) *gout = g;
    return RAD_OK;
}

}  /* namespace */

extern "C" int r3dh_rad_layout_bf16x12(const RadParam* p, int n_p, int operand,
                                       const RadEncoding* enc, const int* sel,
                                       const RadTensor* pl, int n, RadLayout* out) {
    return x12_enc_layout(p, n_p, operand, enc, sel, pl, n, out, nullptr);
}

/* The planes into the four regions. The stored form is the planes themselves, region by region
 * (each on its own alignment), so the copy is a copy; what is checked is what the kernel would
 * misread: an index past the table (a read past the buffer), an offset above its block's E (an
 * exponent that borrows into the sign), and a raw block whose codes or index padding are not zero,
 * which the inverse could not give back. */
extern "C" int r3dh_rad_relayout_bf16x12(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* pl, int n, void* dst,
                                         int64_t dst_bytes) {
    RadLayout L;
    X12Geom g;
    const int rc = x12_enc_layout(p, n_p, operand, enc, sel, pl, n, &L, &g);
    if (rc != RAD_OK) return rc;
    if (!dst || dst_bytes != L.bytes) return RAD_E_SHAPE;
    for (int i = 0; i < 4; ++i)
        if (!pl[i].data) return RAD_E_INVAL;
    uint8_t* const o = (uint8_t*)dst;
    std::memset(o, 0, (size_t)dst_bytes);
    const long long N = g.N, K = g.K, nb = K / R3DH_X12_BLOCK;
    const uint8_t* const ep = pdata(pl[2]);
    std::memcpy(o + g.r.e, ep, (size_t)(N * nb));
    for (long long r = 0; r < N; ++r)
        for (long long b = 0; b < nb; ++b) {
            const unsigned E = ep[r * nb + b];
            const uint8_t* c = pdata(pl[0]) + r * K + b * R3DH_X12_BLOCK;
            const uint8_t* d = pdata(pl[1]) + r * (K / 2) + b * (R3DH_X12_BLOCK / 2);
            uint8_t* sm = o + g.r.sm + r * K + b * R3DH_X12_BLOCK;
            uint8_t* dd = o + g.r.d + r * (K / 2) + b * (R3DH_X12_BLOCK / 2);
            if (E == 0xFFu) {
                uint32_t idx;
                std::memcpy(&idx, d, 4);
                if ((long long)idx >= g.cap) return RAD_E_FORMAT;
                for (int i = 0; i < R3DH_X12_BLOCK; ++i)
                    if (c[i]) return RAD_E_FORMAT;
                for (int i = 4; i < R3DH_X12_BLOCK / 2; ++i)
                    if (d[i]) return RAD_E_FORMAT;
                std::memcpy(dd, d, R3DH_X12_BLOCK / 2);   /* the index and its zeros, as stored */
                continue;
            }
            unsigned top = 0;
            for (int i = 0; i < R3DH_X12_BLOCK / 2; ++i) {
                const unsigned lo = d[i] & 0xFu, hi = (unsigned)d[i] >> 4;
                top = lo > top ? lo : top;
                top = hi > top ? hi : top;
            }
            if (top > E) return RAD_E_FORMAT;
            std::memcpy(sm, c, R3DH_X12_BLOCK);
            std::memcpy(dd, d, R3DH_X12_BLOCK / 2);
        }
    /* The whole table, row by row, as it is: a share's blocks index it as numbered for the whole
     * weight. */
    std::memcpy(o + g.r.esc, pdata(pl[3]), (size_t)(g.cap * R3DH_X12_BLOCK * 2));
    return RAD_OK;
}

/* Its inverse: the regions back into the planes, the same copies. */
extern "C" int r3dh_rad_unrelayout_bf16x12(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel, const void* src,
                                           int64_t src_bytes, const RadTensor* pl, int n) {
    RadLayout L;
    X12Geom g;
    const int rc = x12_enc_layout(p, n_p, operand, enc, sel, pl, n, &L, &g);
    if (rc != RAD_OK) return rc;
    if (!src || src_bytes != L.bytes) return RAD_E_SHAPE;
    for (int i = 0; i < 4; ++i)
        if (!pl[i].data) return RAD_E_INVAL;
    const uint8_t* const s = (const uint8_t*)src;
    const long long N = g.N, K = g.K, nb = K / R3DH_X12_BLOCK;
    uint8_t* const ep = (uint8_t*)pl[2].data;
    std::memcpy(ep, s + g.r.e, (size_t)(N * nb));
    for (long long r = 0; r < N; ++r)
        for (long long b = 0; b < nb; ++b) {
            uint8_t* c = (uint8_t*)pl[0].data + r * K + b * R3DH_X12_BLOCK;
            uint8_t* d = (uint8_t*)pl[1].data + r * (K / 2) + b * (R3DH_X12_BLOCK / 2);
            const uint8_t* sm = s + g.r.sm + r * K + b * R3DH_X12_BLOCK;
            const uint8_t* dd = s + g.r.d + r * (K / 2) + b * (R3DH_X12_BLOCK / 2);
            if (ep[r * nb + b] == 0xFFu) {
                std::memset(c, 0, R3DH_X12_BLOCK);
                std::memset(d, 0, R3DH_X12_BLOCK / 2);
                std::memcpy(d, dd, 4);                   /* the index, from its first copy */
                continue;
            }
            std::memcpy(c, sm, R3DH_X12_BLOCK);
            std::memcpy(d, dd, R3DH_X12_BLOCK / 2);
        }
    uint8_t* const esc = (uint8_t*)pl[3].data;
    std::memcpy(esc, s + g.r.esc, (size_t)(g.cap * R3DH_X12_BLOCK * 2));
    return RAD_OK;
}