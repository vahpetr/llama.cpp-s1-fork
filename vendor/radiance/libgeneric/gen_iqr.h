/* gen_iqr.h -- portable IQR form, geometry, and byte-offset helpers for libgeneric.
 * Matches r4d_iqr.h / halo_iqr.h / r3dh_iqr.h (same private dtype bases and Form bit-packing). */
#pragma once
#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP__)
#define GEN_IQR_HD __host__ __device__
#else
#define GEN_IQR_HD
#endif

namespace gen_iqr {

enum Kind : uint32_t { kSigned = 1, kZero = 2, kTable = 3, kGrid = 4, kTrellis = 5, kTrellisMad = 6 };
enum Scale : uint32_t { kBf16 = 0, kE4m3Tensor = 1, kE4m3Row = 2, kRowF32 = 3 };

constexpr uint32_t GEN_DT_IQR_W = 0x40000000u, GEN_DT_IQR_S = 0x50000000u;
constexpr uint32_t kWordMask = 0x0FFFFFFFu;

struct Form {
    uint32_t kind = 0;
    uint32_t bits = 0;
    uint32_t lv = 0;
    uint32_t L = 0;
    uint32_t lrb = 0;
    uint32_t scale = 0;
    uint32_t lrun = 0;
    uint32_t rot = 0;
};

GEN_IQR_HD constexpr uint32_t word(const Form& f) {
    return (f.kind & 15u) | (f.bits & 31u) << 4 | (f.lv & 7u) << 9 | (f.L & 31u) << 12 |
           (f.lrb & 7u) << 17 | (f.scale & 3u) << 20 | (f.lrun & 15u) << 22 | (f.rot & 1u) << 26;
}
GEN_IQR_HD constexpr Form form(uint32_t w) {
    Form f;
    f.kind = w & 15u;
    f.bits = (w >> 4) & 31u;
    f.lv = (w >> 9) & 7u;
    f.L = (w >> 12) & 31u;
    f.lrb = (w >> 17) & 7u;
    f.scale = (w >> 20) & 3u;
    f.lrun = (w >> 22) & 15u;
    f.rot = (w >> 26) & 1u;
    return f;
}
inline bool is_weight_dtype(uint32_t dt) { return (dt & ~kWordMask) == GEN_DT_IQR_W; }
inline bool is_scale_dtype(uint32_t dt) { return (dt & ~kWordMask) == GEN_DT_IQR_S; }

GEN_IQR_HD constexpr bool is_trellis(uint32_t kind) { return kind == kTrellis || kind == kTrellisMad; }

GEN_IQR_HD constexpr uint32_t lane_bits(const Form& f) {
    return f.kind == kGrid ? (64u >> f.lv) * f.bits : 64u * f.bits;
}
GEN_IQR_HD constexpr int64_t unit_bytes(const Form& f) { return 4 * (int64_t)lane_bits(f); }
GEN_IQR_HD constexpr int64_t codes_bytes(const Form& f, int64_t N, int64_t K) {
    return (N / 16) * (K / 128) * unit_bytes(f);
}
GEN_IQR_HD constexpr int64_t align256(int64_t b) { return (b + 255) / 256 * 256; }
GEN_IQR_HD constexpr int64_t aux_off(const Form& f, int64_t N, int64_t K) {
    return align256(codes_bytes(f, N, K) + 16);
}
GEN_IQR_HD constexpr int64_t aux_bytes(const Form& f, int64_t N, int64_t K) {
    return f.kind == kTable ? 256
         : f.kind == kGrid ? ((int64_t)1 << f.bits) << f.lv
         : f.kind == kTrellis ? (int64_t)1 << f.L
         : f.kind == kTrellisMad ? 8
         : f.kind == kZero ? N * (K / 128)
         : 0;
}
GEN_IQR_HD constexpr int64_t s1_bytes(const Form& f, int64_t N, int64_t K) {
    return f.scale == kRowF32 ? N * 4 : N * (K / 128) * (f.scale == kBf16 ? 2 : 1);
}
GEN_IQR_HD constexpr int64_t s2_off(const Form& f, int64_t N, int64_t K) {
    return align256(s1_bytes(f, N, K));
}
GEN_IQR_HD constexpr int64_t s2_bytes(const Form& f, int64_t N) {
    return f.scale == kE4m3Tensor ? 16 : f.scale == kE4m3Row ? 4 * N : 0;
}
GEN_IQR_HD constexpr int64_t blk_off(const Form& f, int64_t N, int64_t K) {
    return s2_off(f, N, K) + align256(s2_bytes(f, N));
}

#define GEN_IQR_EMBED_FORMS(X)                                                                    \
    X(kTable, 2, 0, 0, 0, kBf16, 0) X(kTable, 3, 0, 0, 0, kBf16, 0)                              \
    X(kTable, 4, 0, 0, 0, kBf16, 0) X(kTable, 5, 0, 0, 0, kBf16, 0)                              \
    X(kTable, 2, 0, 0, 0, kBf16, 1) X(kTable, 3, 0, 0, 0, kBf16, 1)                              \
    X(kTable, 4, 0, 0, 0, kBf16, 1) X(kTable, 5, 0, 0, 0, kBf16, 1)                              \
    X(kZero, 6, 0, 0, 0, kBf16, 0) X(kZero, 7, 0, 0, 0, kBf16, 0)                                \
    X(kZero, 8, 0, 0, 0, kBf16, 0) X(kSigned, 8, 0, 0, 0, kBf16, 0)                              \
    X(kTrellis, 2, 0, 12, 0, kE4m3Tensor, 1) X(kTrellis, 3, 0, 12, 0, kE4m3Tensor, 1)             \
    X(kTrellis, 4, 0, 12, 0, kE4m3Tensor, 1) X(kTrellis, 5, 0, 12, 0, kE4m3Tensor, 1)             \
    X(kTrellis, 6, 0, 12, 0, kE4m3Tensor, 1) X(kTrellis, 7, 0, 12, 0, kE4m3Tensor, 1)

GEN_IQR_HD constexpr uint32_t kernel_word(uint32_t w) {
    return word(Form{ form(w).kind, form(w).bits, form(w).lv, form(w).L, form(w).lrb,
                      form(w).scale, 0, form(w).rot });
}
GEN_IQR_HD constexpr bool embed_built(uint32_t w) {
#define GEN_IQR_EIS(k, b, lv, l, lrb, sc, r) \
    kernel_word(w) == word(Form{ k, b, lv, l, lrb, sc, 0, r }) ||
    return GEN_IQR_EMBED_FORMS(GEN_IQR_EIS) false;
#undef GEN_IQR_EIS
}

struct EmbedOff { int64_t codes_row, aux, sc, s2, blk, bytes; };
GEN_IQR_HD constexpr int64_t code_cols(const Form& f, int64_t K) {
    return f.kind == kGrid ? K >> f.lv : K;
}
GEN_IQR_HD constexpr EmbedOff embed_off(const Form& f, int64_t rows, int64_t K) {
    EmbedOff o{};
    o.codes_row = (code_cols(f, K) * f.bits + 7) / 8;
    o.aux = align256(rows * o.codes_row + 16);
    const int64_t aux_b = f.kind == kZero ? rows * (K / 128) : aux_bytes(f, rows, K);
    o.sc = o.aux + align256(aux_b + 16);
    o.s2 = o.sc + align256(rows * (K / 128) * (f.scale == kBf16 ? 2 : 1));
    o.blk = o.s2 + align256(s2_bytes(f, rows));
    o.bytes = o.blk + (f.lrb ? align256((rows >> f.lrb) * (K / 128) * 2) : 0);
    return o;
}

GEN_IQR_HD constexpr int64_t lm_row(const Form& f, int64_t K) {
    return (K / 8 * f.bits + 2 * (K / 128) + 15) / 16 * 16;
}
GEN_IQR_HD constexpr int64_t lm_tab(const Form& f, int64_t N, int64_t K) {
    return align256(N * lm_row(f, K));
}
GEN_IQR_HD constexpr int64_t lm_bytes(const Form& f, int64_t N, int64_t K) {
    return lm_tab(f, N, K) + 256;
}
GEN_IQR_HD constexpr bool lm_built(uint32_t w) {
    return form(w).kind == kTable && form(w).bits >= 2 && form(w).bits <= 6 &&
           form(w).scale == kBf16 && !form(w).rot && !form(w).lrb;
}
GEN_IQR_HD constexpr uint32_t span(const Form& f) { return (f.L + f.bits - 1) / f.bits; }

}  // namespace gen_iqr
