/* lq_ggml_dequant.cpp -- llama.cpp's dequantize_row_<type> (lq_ggml_dequant.h).
 *
 * Ported from ggml/src/ggml-quants.c (llama.cpp, MIT; the same upstream as lq_ggml_port), keeping
 * each loop's arithmetic in its order so every value is the one llama.cpp computes: d is widened
 * to f32 first, then multiplied as written there.
 */
#include "lq_ggml_dequant.h"
#include "lq_ggml_port.h"

#include <cstring>

namespace lq::ggml {

float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, bits;
    if (e == 0x1F) {
        bits = s | 0x7F800000u | (m << 13);                 /* inf / nan */
    } else if (e != 0) {
        bits = s | ((e + 112u) << 23) | (m << 13);          /* normal */
    } else if (m == 0) {
        bits = s;                                            /* zero */
    } else {                                                 /* subnormal: normalise */
        e = 113;
        while (!(m & 0x400u)) {
            m <<= 1;
            --e;
        }
        bits = s | (e << 23) | ((m & 0x3FFu) << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

namespace {

inline void scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

/* The types lq_ggml_port.h has no block for (it quantises only the others): ggml-common.h's layouts,
 * ggml.h's type numbers, and ggml-impl.h's scale decoders. */
constexpr uint32_t TYPE_TQ1_0 = 34, TYPE_TQ2_0 = 35, TYPE_MXFP4 = 39, TYPE_Q1_0 = 41;

constexpr int QK1_0 = 128;
struct block_q1_0 {
    ggml_half d;
    uint8_t qs[QK1_0 / 8];
};
static_assert(sizeof(block_q1_0) == sizeof(ggml_half) + QK1_0 / 8, "wrong q1_0 block size/padding");

constexpr int QK_MXFP4 = 32;
struct block_mxfp4 {
    uint8_t e;                  // E8M0
    uint8_t qs[QK_MXFP4 / 2];
};
static_assert(sizeof(block_mxfp4) == sizeof(uint8_t) + QK_MXFP4 / 2, "wrong mxfp4 block size/padding");

struct block_tq1_0 {
    uint8_t qs[(QK_K - 4 * QK_K / 64) / 5];   // 5 values per byte
    uint8_t qh[QK_K / 64];                     // 4 values per byte
    ggml_half d;
};
static_assert(sizeof(block_tq1_0) == sizeof(ggml_half) + QK_K / 64 + (QK_K - 4 * QK_K / 64) / 5, "wrong tq1_0 block size/padding");

struct block_tq2_0 {
    uint8_t qs[QK_K / 4];
    ggml_half d;
};
static_assert(sizeof(block_tq2_0) == sizeof(ggml_half) + QK_K / 4, "wrong tq2_0 block size/padding");

const int8_t kvalues_mxfp4[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

/* 2^(x-128), the E8M0 scale halved to match kvalues_mxfp4's doubled E2M1 values. */
inline float e8m0_to_fp32_half(uint8_t x) {
    const uint32_t bits = x < 2 ? 0x00200000u << x : (uint32_t)(x - 1) << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

void dq_q4_0(const void* v, float* y, int64_t k) {
    const block_q4_0* x = (const block_q4_0*)v;
    const int64_t nb = k / QK4_0;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = f16_to_f32(x[i].d);
        for (int j = 0; j < QK4_0 / 2; ++j) {
            y[i * QK4_0 + j]              = d * (float)((int)(x[i].qs[j] & 0x0F) - 8);
            y[i * QK4_0 + j + QK4_0 / 2]  = d * (float)((int)(x[i].qs[j] >> 4)   - 8);
        }
    }
}

void dq_q4_1(const void* v, float* y, int64_t k) {
    const block_q4_1* x = (const block_q4_1*)v;
    const int64_t nb = k / QK4_1;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = f16_to_f32(x[i].d), m = f16_to_f32(x[i].m);
        for (int j = 0; j < QK4_1 / 2; ++j) {
            y[i * QK4_1 + j]              = d * (float)(x[i].qs[j] & 0x0F) + m;
            y[i * QK4_1 + j + QK4_1 / 2]  = d * (float)(x[i].qs[j] >> 4)   + m;
        }
    }
}

void dq_q5_0(const void* v, float* y, int64_t k) {
    const block_q5_0* x = (const block_q5_0*)v;
    const int64_t nb = k / QK5_0;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = f16_to_f32(x[i].d);
        uint32_t qh;
        std::memcpy(&qh, x[i].qh, sizeof qh);
        for (int j = 0; j < QK5_0 / 2; ++j) {
            const int lo = (int)((x[i].qs[j] & 0x0F) | (((qh >> j) & 1u) << 4)) - 16;
            const int hi = (int)((x[i].qs[j] >> 4)   | (((qh >> (j + 16)) & 1u) << 4)) - 16;
            y[i * QK5_0 + j]              = d * (float)lo;
            y[i * QK5_0 + j + QK5_0 / 2]  = d * (float)hi;
        }
    }
}

void dq_q5_1(const void* v, float* y, int64_t k) {
    const block_q5_1* x = (const block_q5_1*)v;
    const int64_t nb = k / QK5_1;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = f16_to_f32(x[i].d), m = f16_to_f32(x[i].m);
        uint32_t qh;
        std::memcpy(&qh, x[i].qh, sizeof qh);
        for (int j = 0; j < QK5_1 / 2; ++j) {
            const int lo = (int)((x[i].qs[j] & 0x0F) | (((qh >> j) & 1u) << 4));
            const int hi = (int)((x[i].qs[j] >> 4)   | (((qh >> (j + 16)) & 1u) << 4));
            y[i * QK5_1 + j]              = d * (float)lo + m;
            y[i * QK5_1 + j + QK5_1 / 2]  = d * (float)hi + m;
        }
    }
}

void dq_q8_0(const void* v, float* y, int64_t k) {
    const block_q8_0* x = (const block_q8_0*)v;
    const int64_t nb = k / QK8_0;
    for (int64_t i = 0; i < nb; i++) {
        const float d = f16_to_f32(x[i].d);
        for (int j = 0; j < QK8_0; ++j) y[i * QK8_0 + j] = x[i].qs[j] * d;
    }
}

/* llama.cpp's dequantize_row_q1_0. */
void dq_q1_0(const void* v, float* y, int64_t k) {
    const block_q1_0* x = (const block_q1_0*)v;
    const int64_t nb = k / QK1_0;
    for (int64_t i = 0; i < nb; i++) {
        const float d = f16_to_f32(x[i].d);
        const float neg_d = -d;
        for (int j = 0; j < QK1_0; ++j) {
            const uint8_t bit = (x[i].qs[j / 8] >> (j % 8)) & 1;
            y[i * QK1_0 + j] = bit ? d : neg_d;
        }
    }
}

void dq_mxfp4(const void* v, float* y, int64_t k) {
    const block_mxfp4* x = (const block_mxfp4*)v;
    const int64_t nb = k / QK_MXFP4;
    for (int64_t i = 0; i < nb; i++) {
        const float d = e8m0_to_fp32_half(x[i].e);
        for (int j = 0; j < QK_MXFP4 / 2; ++j) {
            const int8_t x0 = kvalues_mxfp4[x[i].qs[j] & 0x0F];
            const int8_t x1 = kvalues_mxfp4[x[i].qs[j] >> 4];
            y[i * QK_MXFP4 + j + 0]              = x0 * d;
            y[i * QK_MXFP4 + j + QK_MXFP4 / 2]   = x1 * d;
        }
    }
}

void dq_q4_K(const void* v, float* y, int64_t k) {
    const block_q4_K* x = (const block_q4_K*)v;
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* q = x[i].qs;
        const float d = f16_to_f32(x[i].d);
        const float min = f16_to_f32(x[i].dmin);
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < QK_K; j += 64) {
            scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc, m1 = min * m;
            scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4)   - m2;
            q += 32;
            is += 2;
        }
    }
}

void dq_q5_K(const void* v, float* y, int64_t k) {
    const block_q5_K* x = (const block_q5_K*)v;
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t* ql = x[i].qs;
        const uint8_t* qh = x[i].qh;
        const float d = f16_to_f32(x[i].d);
        const float min = f16_to_f32(x[i].dmin);
        int is = 0;
        uint8_t sc, m;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = min * m;
            scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

void dq_q6_K(const void* v, float* y, int64_t k) {
    const block_q6_K* x = (const block_q6_K*)v;
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        const float d = f16_to_f32(x[i].d);
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t* sc = x[i].scales;
        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

void dq_iq4_nl(const void* v, float* y, int64_t k) {
    const block_iq4_nl* x = (const block_iq4_nl*)v;
    const int64_t nb = k / QK4_NL;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t* qs = x[i].qs;
        const float d = f16_to_f32(x[i].d);
        for (int j = 0; j < QK4_NL / 2; ++j) {
            y[j + 0] = d * kvalues_iq4nl[qs[j] & 0xf];
            y[j + QK4_NL / 2] = d * kvalues_iq4nl[qs[j] >> 4];
        }
        y += QK4_NL;
    }
}

void dq_iq2_xxs(const void* v, float* y, int64_t k) {
    const block_iq2_xxs* x = (const block_iq2_xxs*)v;
    const int64_t nb = k / QK_K;
    uint32_t aux32[2];
    const uint8_t* aux8 = (const uint8_t*)aux32;
    for (int64_t i = 0; i < nb; i++) {
        const float d = f16_to_f32(x[i].d);
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            std::memcpy(aux32, x[i].qs + 4 * ib32, 2 * sizeof(uint32_t));
            const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = (const uint8_t*)(iq2xxs_grid + aux8[l]);
                const uint8_t signs = ksigns_iq2xs[(aux32[1] >> 7 * l) & 127];
                for (int j = 0; j < 8; ++j) y[j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                y += 8;
            }
        }
    }
}

void dq_iq3_xxs(const void* v, float* y, int64_t k) {
    const block_iq3_xxs* x = (const block_iq3_xxs*)v;
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        const float d = f16_to_f32(x[i].d);
        const uint8_t* qs = x[i].qs;
        const uint8_t* scales_and_signs = qs + QK_K / 4;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            uint32_t aux32;
            std::memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof aux32);
            const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
                const uint8_t* grid1 = (const uint8_t*)(iq3xxs_grid + qs[2 * l + 0]);
                const uint8_t* grid2 = (const uint8_t*)(iq3xxs_grid + qs[2 * l + 1]);
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    y[j + 4] = db * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8;
        }
    }
}

void dq_iq1_s(const void* v, float* y, int64_t k) {
    const block_iq1_s* x = (const block_iq1_s*)v;
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        const float d = f16_to_f32(x[i].d);
        const uint8_t* qs = x[i].qs;
        const uint16_t* qh = x[i].qh;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const float dl = d * (2 * ((qh[ib] >> 12) & 7) + 1);
            const float delta = qh[ib] & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 4; ++l) {
                const int8_t* grid = (const int8_t*)(iq1s_grid + (qs[l] | (((qh[ib] >> 3 * l) & 7) << 8)));
                for (int j = 0; j < 8; ++j) y[j] = dl * (grid[j] + delta);
                y += 8;
            }
            qs += 4;
        }
    }
}

void dq_q2_K(const void* v, float* y, int64_t k) {
    const block_q2_K* x = (const block_q2_K*)v;
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        const float d = f16_to_f32(x[i].d);
        const float min = f16_to_f32(x[i].dmin);
        const uint8_t* q = x[i].qs;
        int is = 0;
        float dl, ml;
        for (int n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = x[i].scales[is++];
                dl = d * (sc & 0xF);
                ml = min * (sc >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t)((q[l] >> shift) & 3)) - ml;

                sc = x[i].scales[is++];
                dl = d * (sc & 0xF);
                ml = min * (sc >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t)((q[l + 16] >> shift) & 3)) - ml;

                shift += 2;
            }
            q += 32;
        }
    }
}

void dq_q3_K(const void* v, float* y, int64_t k) {
    const block_q3_K* x = (const block_q3_K*)v;
    const int64_t nb = k / QK_K;
    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;
    uint32_t aux[4];
    const int8_t* scales = (const int8_t*)aux;
    for (int64_t i = 0; i < nb; i++) {
        const float d_all = f16_to_f32(x[i].d);
        const uint8_t* q = x[i].qs;
        const uint8_t* hm = x[i].hmask;
        uint8_t m = 1;
        std::memcpy(aux, x[i].scales, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        int is = 0;
        float dl;
        for (int n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l)
                    *y++ = dl * ((int8_t)((q[l + 0] >> shift) & 3) - ((hm[l + 0] & m) ? 0 : 4));

                dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l)
                    *y++ = dl * ((int8_t)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));

                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
}

void dq_iq2_xs(const void* v, float* y, int64_t k) {
    const block_iq2_xs* x = (const block_iq2_xs*)v;
    const int64_t nb = k / QK_K;
    float db[2];
    for (int64_t i = 0; i < nb; i++) {
        const float d = f16_to_f32(x[i].d);
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            db[0] = d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f;
            db[1] = d * (0.5f + (x[i].scales[ib32] >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = (const uint8_t*)(iq2xs_grid + (x[i].qs[4 * ib32 + l] & 511));
                const uint8_t signs = ksigns_iq2xs[x[i].qs[4 * ib32 + l] >> 9];
                for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                y += 8;
            }
        }
    }
}

void dq_iq2_s(const void* v, float* y, int64_t k) {
    const block_iq2_s* x = (const block_iq2_s*)v;
    const int64_t nb = k / QK_K;
    float db[2];
    for (int64_t i = 0; i < nb; i++) {
        const float d = f16_to_f32(x[i].d);
        const uint8_t* qs = x[i].qs;
        const uint8_t* qh = x[i].qh;
        const uint8_t* signs = qs + QK_K / 8;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            db[0] = d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f;
            db[1] = d * (0.5f + (x[i].scales[ib32] >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const float dl = db[l / 2];
                const uint8_t* grid = (const uint8_t*)(iq2s_grid + (qs[l] | (qh[ib32] << (8 - 2 * l) & 0x300)));
                for (int j = 0; j < 8; ++j) y[j] = dl * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
                y += 8;
            }
            qs += 4;
            signs += 4;
        }
    }
}

void dq_iq3_s(const void* v, float* y, int64_t k) {
    const block_iq3_s* x = (const block_iq3_s*)v;
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        const float d = f16_to_f32(x[i].d);
        const uint8_t* qs = x[i].qs;
        const uint8_t* qh = x[i].qh;
        const uint8_t* signs = x[i].signs;
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const float db1 = d * (1 + 2 * (x[i].scales[ib32 / 2] & 0xf));
            const float db2 = d * (1 + 2 * (x[i].scales[ib32 / 2] >> 4));
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid1 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)));
                const uint8_t* grid2 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db1 * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    y[j + 4] = db1 * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8;
            signs += 4;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid1 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)));
                const uint8_t* grid2 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db2 * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    y[j + 4] = db2 * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qh += 2;
            qs += 8;
            signs += 4;
        }
    }
}

void dq_iq4_xs(const void* v, float* y, int64_t k) {
    const block_iq4_xs* x = (const block_iq4_xs*)v;
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t* qs = x[i].qs;
        const float d = f16_to_f32(x[i].d);
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const int ls = ((x[i].scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((x[i].scales_h >> 2 * ib) & 3) << 4);
            const float dl = d * (ls - 32);
            for (int j = 0; j < 16; ++j) {
                y[j + 0] = dl * kvalues_iq4nl[qs[j] & 0xf];
                y[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
            }
            y += 32;
            qs += 16;
        }
    }
}

void dq_iq1_m(const void* v, float* y, int64_t k) {
    const block_iq1_m* x = (const block_iq1_m*)v;
    const int64_t nb = k / QK_K;
    float delta[4];
    uint16_t idx[4];
    iq1m_scale_t scale;
    for (int64_t i = 0; i < nb; i++) {
        uint16_t sc[4];
        std::memcpy(sc, x[i].scales, sizeof sc);
        scale.u16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
        const float d = f16_to_f32(scale.f16);
        const uint8_t* qs = x[i].qs;
        const uint8_t* qh = x[i].qh;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
            const float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
            idx[0] = (uint16_t)(qs[0] | ((qh[0] << 8) & 0x700));
            idx[1] = (uint16_t)(qs[1] | ((qh[0] << 4) & 0x700));
            idx[2] = (uint16_t)(qs[2] | ((qh[1] << 8) & 0x700));
            idx[3] = (uint16_t)(qs[3] | ((qh[1] << 4) & 0x700));
            delta[0] = qh[0] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[1] = qh[0] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[2] = qh[1] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[3] = qh[1] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 2; ++l) {
                const int8_t* grid = (const int8_t*)(iq1s_grid + idx[l]);
                for (int j = 0; j < 8; ++j) y[j] = dl1 * (grid[j] + delta[l]);
                y += 8;
            }
            for (int l = 2; l < 4; ++l) {
                const int8_t* grid = (const int8_t*)(iq1s_grid + idx[l]);
                for (int j = 0; j < 8; ++j) y[j] = dl2 * (grid[j] + delta[l]);
                y += 8;
            }
            qs += 4;
            qh += 2;
        }
    }
}

void dq_tq1_0(const void* v, float* y, int64_t k) {
    const block_tq1_0* x = (const block_tq1_0*)v;
    const int64_t nb = k / QK_K;
    const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
    for (int64_t i = 0; i < nb; ++i) {
        const float d = f16_to_f32(x[i].d);
        for (size_t j = 0; j < sizeof(x->qs) - sizeof(x->qs) % 32; j += 32) {
            for (size_t n = 0; n < 5; ++n) {
                for (size_t m = 0; m < 32; ++m) {
                    uint8_t q = (uint8_t)(x[i].qs[j + m] * pow3[n]);
                    int16_t xi = (int16_t)(((uint16_t)q * 3) >> 8);
                    *y++ = (float)(xi - 1) * d;
                }
            }
        }
        for (size_t j = sizeof(x->qs) - sizeof(x->qs) % 32; j < sizeof(x->qs); j += 16) {
            for (size_t n = 0; n < 5; ++n) {
                for (size_t m = 0; m < 16; ++m) {
                    uint8_t q = (uint8_t)(x[i].qs[j + m] * pow3[n]);
                    int16_t xi = (int16_t)(((uint16_t)q * 3) >> 8);
                    *y++ = (float)(xi - 1) * d;
                }
            }
        }
        for (size_t n = 0; n < 4; ++n) {
            for (size_t j = 0; j < sizeof(x->qh); ++j) {
                uint8_t q = (uint8_t)(x[i].qh[j] * pow3[n]);
                int16_t xi = (int16_t)(((uint16_t)q * 3) >> 8);
                *y++ = (float)(xi - 1) * d;
            }
        }
    }
}

void dq_tq2_0(const void* v, float* y, int64_t k) {
    const block_tq2_0* x = (const block_tq2_0*)v;
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = f16_to_f32(x[i].d);
        for (size_t j = 0; j < sizeof(x->qs); j += 32) {
            for (size_t l = 0; l < 4; ++l) {
                for (size_t m = 0; m < 32; ++m) {
                    int8_t q = (int8_t)((x[i].qs[j + m] >> (l * 2)) & 3);
                    *y++ = (float)(q - 1) * d;
                }
            }
        }
    }
}

void dq_q2_0(const void* v, float* y, int64_t k) {
    const uint8_t* b = (const uint8_t*)v;
    for (int64_t i = 0; i < k / 64; ++i, b += 18) {
        uint16_t h;
        std::memcpy(&h, b, 2);
        const float d = f16_to_f32(h);
        for (int j = 0; j < 64; ++j)
            y[i * 64 + j] = (float)((int)((b[2 + j / 4] >> (j % 4 * 2)) & 3) - 1) * d;
    }
}

struct Entry { uint32_t type; DequantFn fn; };
const Entry kDequant[] = {
    { GGML_TYPE_Q4_0,    dq_q4_0 },
    { GGML_TYPE_Q4_1,    dq_q4_1 },
    { GGML_TYPE_Q5_0,    dq_q5_0 },
    { GGML_TYPE_Q5_1,    dq_q5_1 },
    { GGML_TYPE_Q8_0,    dq_q8_0 },
    { GGML_TYPE_Q4_K,    dq_q4_K },
    { GGML_TYPE_Q5_K,    dq_q5_K },
    { GGML_TYPE_Q6_K,    dq_q6_K },
    { GGML_TYPE_IQ4_NL,  dq_iq4_nl },
    { GGML_TYPE_IQ2_XXS, dq_iq2_xxs },
    { GGML_TYPE_IQ3_XXS, dq_iq3_xxs },
    { GGML_TYPE_IQ1_S,   dq_iq1_s },
    { GGML_TYPE_Q2_K,    dq_q2_K },
    { GGML_TYPE_Q3_K,    dq_q3_K },
    { GGML_TYPE_IQ2_XS,  dq_iq2_xs },
    { GGML_TYPE_IQ2_S,   dq_iq2_s },
    { GGML_TYPE_IQ3_S,   dq_iq3_s },
    { GGML_TYPE_IQ4_XS,  dq_iq4_xs },
    { GGML_TYPE_IQ1_M,   dq_iq1_m },
    { TYPE_Q1_0,         dq_q1_0 },
    { TYPE_TQ1_0,        dq_tq1_0 },
    { TYPE_TQ2_0,        dq_tq2_0 },
    { TYPE_MXFP4,        dq_mxfp4 },
    { TYPE_Q2_0,         dq_q2_0 },
};

}  /* namespace */

DequantFn dequant_of(uint32_t type) {
    for (const Entry& e : kDequant)
        if (e.type == type) return e.fn;
    return nullptr;
}

}  /* namespace lq::ggml */
