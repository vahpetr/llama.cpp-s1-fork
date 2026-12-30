/* gen_hc_layout.cpp -- the stored form of hc_read's E4M3 mixing matrices for gen_hc.hip.
 *
 * The rows libr4d and libhalo read (kernelcommon/rad_gpu_hc_fp8.h): a row is its K E4M3 codes,
 * its K/G f32 scales (G = 128 for mix_down, K/4 for mix_up), then zeros to a 16-byte boundary.
 * Built from the container's affine codes + scale planes, or quantised here from a plain bf16
 * matrix, exactly as kernelcommon/rad_gpu_fp8_layout.h does for those libraries; this copy is
 * pure host code with no fragment-order GEMM layouts behind it, which libgeneric has no use for.
 * The tags are libr4d's (as gen_layout.cpp's are): the stored bytes are identical.
 */
#include "gen_plugin.h"
#include "rad_plugin.h"
#include "rad_gpu_enc.h"
#include "rad_gpu_hc_fp8.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

enum { HCL_DOWN = 2, HCL_UP = 3 };   /* hc_read's operand order (docs/OPS.md) */

struct HGeom { long long rows, K, G; };

long long pgeti(const RadParam* p, int n_p, const char* k) { return rad_param_geti(p, n_p, k, 0); }

int hgeom(const RadParam* p, int n_p, int operand, HGeom* g) {
    const long long n = pgeti(p, n_p, "n"), hc = pgeti(p, n_p, "hc"), lr = pgeti(p, n_p, "lowrank");
    if (n <= 0 || hc <= 0 || lr <= 0) return RAD_E_SHAPE;
    if (operand == HCL_DOWN) {
        g->rows = lr; g->K = hc * n; g->G = rad_gpu_hc8::down_group(g->K);
    } else if (operand == HCL_UP) {
        g->rows = hc * n; g->K = lr; g->G = rad_gpu_hc8::up_group(g->K);
    } else {
        return RAD_E_UNSUPPORTED;
    }
    return rad_gpu_hc8::group_ok(g->K, g->G) ? RAD_OK : RAD_E_SHAPE;
}

float bf2f(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

/* f32 -> E4M3-fn, round to nearest even, saturating at 448 (rad_gpu_fp8_layout.h's). */
uint8_t f2e4m3(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof u);
    const uint8_t sign = (uint8_t)((u >> 24) & 0x80u);
    const uint32_t au = u & 0x7FFFFFFFu;
    if (au > 0x7F800000u) return (uint8_t)(sign | 0x7Fu);
    float ax;
    std::memcpy(&ax, &au, sizeof ax);
    if (!(ax > 0.0f)) return sign;
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    if (ax < 0.015625f) {
        const int m = (int)std::lrintf(ax * 512.0f);
        return (uint8_t)(sign | (m >= 8 ? 0x08u : (uint8_t)m));
    }
    int e = (int)((au >> 23) & 0xFFu) - 127 + 7;
    const uint32_t mant = au & 0x7FFFFFu, rb = 1u << 19, sticky = mant & (rb - 1u);
    uint32_t m3 = (mant >> 20) + (((mant & rb) && (sticky || ((mant >> 20) & 1u))) ? 1u : 0u);
    if (m3 == 8u) { m3 = 0u; ++e; }
    if (e >= 15 && m3 >= 7u) { e = 15; m3 = 6u; }
    return (uint8_t)(sign | (uint8_t)((e << 3) | m3));
}

/* libr4d's tags: the bytes are the same, so a selection that mixes this library's hc rows with
 * libr4d's shares one stored weight. */
const char* tag(int operand) { return operand == HCL_DOWN ? "r4d.hc.e4m3.g128" : "r4d.hc.e4m3.q4"; }

int enc_layout(const HGeom& g, int operand, const RadEncoding* enc, const int* sel,
               const RadTensor* pl, int n, RadLayout* out) {
    if (!out || !pl) return RAD_E_INVAL;
    const long long stride = rad_gpu_hc8::row_bytes(g.K, g.G);
    const bool plain = n == 1 && pl[0].dtype == RAD_BF16 &&
                       (!enc || enc->scheme[0] == '\0' || !std::strcmp(enc->scheme, "plain"));
    if (plain) {
        if (!rad_gpu_enc::dims(pl[0], g.rows, g.K)) return RAD_E_SHAPE;
    } else {
        if (!rad_gpu_enc::affine(enc, RAD_F8E4M3, RAD_F32, 1, g.G)) return RAD_E_DTYPE;
        if (!rad_gpu_enc::selects(enc, sel, n, "codes", "scale")) return RAD_E_SHAPE;
        if (!rad_gpu_enc::dims(pl[0], g.rows, g.K) || !rad_gpu_enc::dims(pl[1], g.rows, g.K / g.G))
            return RAD_E_SHAPE;
    }
    std::memset(out, 0, sizeof(*out));
    out->tag = tag(operand);
    out->dtype = RAD_F8E4M3;
    out->rank = 2;
    out->shape[0] = g.rows;
    out->shape[1] = stride;
    out->align = 16;
    out->bytes = g.rows * stride;
    return RAD_OK;
}

}  // namespace

extern "C" int gen_rad_layout_hc_e4m3(const RadParam* p, int n_p, int operand,
                                      const RadEncoding* enc, const int* sel, const RadTensor* pl,
                                      int n, RadLayout* out) {
    HGeom g;
    const int rc = hgeom(p, n_p, operand, &g);
    return rc != RAD_OK ? rc : enc_layout(g, operand, enc, sel, pl, n, out);
}

extern "C" int gen_rad_relayout_hc_e4m3(const RadParam* p, int n_p, int operand,
                                        const RadEncoding* enc, const int* sel,
                                        const RadTensor* pl, int n, void* dst, int64_t dst_bytes) {
    HGeom g;
    RadLayout L;
    int rc = hgeom(p, n_p, operand, &g);
    if (rc == RAD_OK) rc = enc_layout(g, operand, enc, sel, pl, n, &L);
    if (rc != RAD_OK) return rc;
    const long long stride = rad_gpu_hc8::row_bytes(g.K, g.G), ng = g.K / g.G;
    if (dst_bytes != g.rows * stride || !pl[0].data) return RAD_E_SHAPE;
    uint8_t* d = (uint8_t*)dst;
    std::memset(d, 0, (size_t)dst_bytes);
    if (pl[0].dtype == RAD_BF16) {
        const uint16_t* src = (const uint16_t*)pl[0].data;
        for (long long r = 0; r < g.rows; ++r) {
            const uint16_t* srow = src + r * g.K;
            uint8_t* row = d + r * stride;
            float* sc = (float*)(row + g.K);
            for (long long gi = 0; gi < ng; ++gi) {
                const long long base = gi * g.G;
                float amax = 0.0f;
                for (long long j = 0; j < g.G; ++j) amax = std::fmax(amax, std::fabs(bf2f(srow[base + j])));
                const float scale = amax > 0.0f ? amax / 448.0f : 1.0f, inv = 1.0f / scale;
                sc[gi] = scale;
                for (long long j = 0; j < g.G; ++j) row[base + j] = f2e4m3(bf2f(srow[base + j]) * inv);
            }
        }
        return RAD_OK;
    }
    if (n < 2 || !pl[1].data) return RAD_E_SHAPE;
    const uint8_t* codes = (const uint8_t*)pl[0].data;
    const float* sc = (const float*)pl[1].data;
    for (long long r = 0; r < g.rows; ++r) {
        std::memcpy(d + r * stride, codes + r * g.K, (size_t)g.K);
        std::memcpy(d + r * stride + g.K, sc + r * ng, (size_t)(4 * ng));
    }
    return RAD_OK;
}

extern "C" int gen_rad_unrelayout_hc_e4m3(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel, const void* src,
                                          int64_t src_bytes, const RadTensor* pl, int n) {
    HGeom g;
    RadLayout L;
    int rc = hgeom(p, n_p, operand, &g);
    if (rc == RAD_OK) rc = enc_layout(g, operand, enc, sel, pl, n, &L);
    if (rc != RAD_OK) return rc;
    if (n < 2 || pl[0].dtype == RAD_BF16) return RAD_E_UNSUPPORTED;
    const long long stride = rad_gpu_hc8::row_bytes(g.K, g.G), ng = g.K / g.G;
    if (src_bytes != g.rows * stride || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;
    const uint8_t* s = (const uint8_t*)src;
    for (long long r = 0; r < g.rows; ++r) {
        std::memcpy((uint8_t*)pl[0].data + r * g.K, s + r * stride, (size_t)g.K);
        std::memcpy((float*)pl[1].data + r * ng, s + r * stride + g.K, (size_t)(4 * ng));
    }
    return RAD_OK;
}
