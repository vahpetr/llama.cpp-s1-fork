/* avx_trellis.cpp -- packed IQR gemm_nt_q. Walk a column's trellis once
 * per output tile. Multiply the MAD bytes directly for one token or decode
 * a panel of 128-wide int8 rows on the stack and reuse it across M rows.
 */
#include "avx_gemm.h"

#include <algorithm>

namespace avx {
inline namespace AVX_SUFFIX {
namespace {

using rad_host_trellis::View;
constexpr int G = rad_host_trellis::kGroup;
constexpr int NR = 64, MR = 32;

#if AVX_LEVEL >= 2
static inline __m128i sum4(__m256i a, __m256i b, __m256i c, __m256i d) {
    const __m256i z = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
    return _mm_add_epi32(_mm256_castsi256_si128(z), _mm256_extracti128_si256(z, 1));
}

static inline void add4(__m128i dot, float sa, const float* sb, float* sums) {
    const __m128 v = _mm_mul_ps(_mm_cvtepi32_ps(dot), _mm_set1_ps(sa));
    _mm_storeu_ps(sums, _mm_add_ps(_mm_mul_ps(v, _mm_loadu_ps(sb)), _mm_loadu_ps(sums)));
}

/* Each 128-bit lane holds 16 columns, split over two vectors of eight words.
 * The u5/u6 loads overlap so even the last group reads exactly 4*Bits bytes.
 * Shuffle each code's two source bytes into a word. Multiplication shifts
 * the code to the top of its word, discarding the bits of the next code. */
template<int Bits>
static inline void unpack32(const uint8_t* p, __m256i& lo, __m256i& hi) {
    const auto first = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    if constexpr (Bits == 4) {
        const __m256i v = _mm256_cvtepu8_epi16(first);
        const __m256i codes = _mm256_and_si256(_mm256_or_si256(v, _mm256_slli_epi16(v, 4)),
                                                _mm256_set1_epi16(0x0f0f));
        lo = _mm256_unpacklo_epi8(codes, _mm256_setzero_si256());
        hi = _mm256_unpackhi_epi8(codes, _mm256_setzero_si256());
    } else {
        static constexpr auto map = [] {
            struct Map { uint8_t pick[32]; uint16_t mul[16]; } m{};
            for (int i = 0; i < 16; ++i) {
                const int bit = (i % 8) * Bits;
                const int byte = (i < 8 ? 0 : 16 - 2 * Bits) + bit / 8;
                m.pick[2 * i] = (uint8_t)byte;
                m.pick[2 * i + 1] = (uint8_t)(byte + 1);
                m.mul[i] = (uint16_t)(1 << (16 - Bits - bit % 8));
            }
            return m;
        }();
        const __m128i last = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 4 * Bits - 16));
        const __m256i src = _mm256_inserti128_si256(_mm256_castsi128_si256(first), last, 1);
        const __m256i idx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(map.pick));
        const __m256i mul = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(map.mul));
        auto unpack = [&](const __m256i pick) {
            return _mm256_srli_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(src, pick), mul), 16 - Bits);
        };
        lo = unpack(idx);
        hi = unpack(_mm256_add_epi8(idx, _mm256_set1_epi8(Bits)));
    }
}

/* A MAD weight is the sum of four six-bit bytes minus 126. Pair the bytes
 * under ones for a panel, or under the repeated activation for a dot. */
template<int Bits, class Emit>
static inline void mad32(const View& w, const uint8_t* const* rows, int64_t offset, int count,
                         __m256i x0, __m256i x1, __m256i x2, __m256i x3, Emit emit) {
    const __m256i a = _mm256_set1_epi32(w.mad[0] & 0xffffff);
    const __m256i b = _mm256_set1_epi32((int)w.mad[1]);
    const __m256i mask = _mm256_set1_epi16((short)w.mask);
    const __m256i zero = _mm256_setzero_si256();
    const auto pairs = [&](__m256i s, __m256i x) {
        const __m256i h = _mm256_add_epi32(_mm256_mullo_epi32(s, a), b);
        return _mm256_maddubs_epi16(_mm256_and_si256(h, _mm256_set1_epi32(0x3f3f3f3f)), x);
    };
    __m256i s0 = zero, s1 = zero;
    for (int i = 1 - w.width; i < count; ++i) {
        __m256i lo, hi;
        unpack32<Bits>(rows[i] + offset, lo, hi);
        s0 = _mm256_or_si256(_mm256_slli_epi16(s0, Bits), lo);
        s1 = _mm256_or_si256(_mm256_slli_epi16(s1, Bits), hi);
        if (i < 0) continue;
        lo = _mm256_and_si256(s0, mask);
        hi = _mm256_and_si256(s1, mask);
        emit(i, pairs(_mm256_unpacklo_epi16(lo, zero), x0), pairs(_mm256_unpackhi_epi16(lo, zero), x1),
                pairs(_mm256_unpacklo_epi16(hi, zero), x2), pairs(_mm256_unpackhi_epi16(hi, zero), x3));
    }
}

#if AVX_LEVEL == 3
/* A MAD state yields four bytes in [0, 63]. VNNI multiplies all four by
 * the signed activation in a single dot, before subtracting 126 * sum(x).
 * For a panel the multiplier is one and the subtraction is per weight. */
#define IQ_VNNI __attribute__((target("avx512vnni")))

static inline __m256i fold512(__m512i x) {
    return _mm256_add_epi32(_mm512_castsi512_si256(x), _mm512_extracti64x4_epi64(x, 1));
}

static inline __m512i mad_bytes(__m512i s, __m512i a, __m512i b) {
    const auto h = _mm512_add_epi32(_mm512_mullo_epi32(s, a), b);
    return _mm512_and_si512(h, _mm512_set1_epi32(0x3f3f3f3f));
}

static inline bool has_vnni() {
    static const bool available = __builtin_cpu_supports("avx512vnni");
    return available;
}

/* Read 64 codes into two vectors. For u5 and u6 reuse the two exact-width
 * loads of unpack32, retaining its per-lane byte order. */
template<int Bits>
static inline void unpack64(const uint8_t* p, __m512i& lo, __m512i& hi) {
    if constexpr (Bits == 4) {
        const auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        const auto v = _mm512_cvtepu8_epi16(q);
        const auto codes = _mm512_and_si512(_mm512_or_si512(v, _mm512_slli_epi16(v, 4)),
                                             _mm512_set1_epi16(0x0f0f));
        lo = _mm512_unpacklo_epi8(codes, _mm512_setzero_si512());
        hi = _mm512_unpackhi_epi8(codes, _mm512_setzero_si512());
    } else {
        __m256i l0, h0, l1, h1;
        unpack32<Bits>(p, l0, h0);
        unpack32<Bits>(p + 4 * Bits, l1, h1);
        lo = _mm512_inserti64x4(_mm512_castsi256_si512(l0), l1, 1);
        hi = _mm512_inserti64x4(_mm512_castsi256_si512(h0), h1, 1);
    }
}

template<int Bits, bool Direct>
IQ_VNNI static void mad512(const View& w, const uint8_t* const* rows, int64_t offset, int count,
                            int8_t panel[][G], const int8_t* x = nullptr, float sa = 0,
                            const float* sb = nullptr, float* sums = nullptr) {
    const auto a = _mm512_set1_epi32(w.mad[0] & 0xffffff);
    const auto b = _mm512_set1_epi32((int)w.mad[1]);
    const auto mask = _mm512_set1_epi16((short)w.mask);
    const auto zero = _mm512_setzero_si512();
    __m512i dots[NR];
    auto bias = zero;
    for (int j = 0; j < G; j += 64) {
        auto x0 = _mm512_set1_epi8(1), x1 = x0, x2 = x0, x3 = x0;
        if constexpr (Direct) {
            const auto v = _mm512_loadu_si512(x + j);
            bias = _mm512_dpbusd_epi32(bias, _mm512_set1_epi8(126), v);
            const auto lo = _mm512_unpacklo_epi8(v, v), hi = _mm512_unpackhi_epi8(v, v);
            x0 = _mm512_unpacklo_epi16(lo, lo);
            x1 = _mm512_unpackhi_epi16(lo, lo);
            x2 = _mm512_unpacklo_epi16(hi, hi);
            x3 = _mm512_unpackhi_epi16(hi, hi);
        }
        auto s0 = zero, s1 = zero;
        for (int i = 1 - w.width; i < count; ++i) {
            __m512i lo, hi;
            unpack64<Bits>(rows[i] + offset + j / 8 * Bits, lo, hi);
            s0 = _mm512_or_si512(_mm512_slli_epi16(s0, Bits), lo);
            s1 = _mm512_or_si512(_mm512_slli_epi16(s1, Bits), hi);
            if (i < 0) continue;
            lo = _mm512_and_si512(s0, mask);
            hi = _mm512_and_si512(s1, mask);
            const auto h0 = mad_bytes(_mm512_unpacklo_epi16(lo, zero), a, b);
            const auto h1 = mad_bytes(_mm512_unpackhi_epi16(lo, zero), a, b);
            const auto h2 = mad_bytes(_mm512_unpacklo_epi16(hi, zero), a, b);
            const auto h3 = mad_bytes(_mm512_unpackhi_epi16(hi, zero), a, b);
            if constexpr (Direct) {
                const auto p0 = _mm512_dpbusd_epi32(j ? dots[i] : zero, h0, x0);
                const auto p1 = _mm512_dpbusd_epi32(zero, h2, x2);
                const auto p2 = _mm512_dpbusd_epi32(p0, h1, x1);
                const auto p3 = _mm512_dpbusd_epi32(p1, h3, x3);
                dots[i] = _mm512_add_epi32(p2, p3);
            } else {
                const auto u = _mm512_packs_epi32(_mm512_dpbusd_epi32(zero, h0, x0),
                                                  _mm512_dpbusd_epi32(zero, h1, x1));
                const auto v2 = _mm512_packs_epi32(_mm512_dpbusd_epi32(zero, h2, x2),
                                                   _mm512_dpbusd_epi32(zero, h3, x3));
                const auto off = _mm512_set1_epi16(126);
                _mm512_storeu_si512(panel[i] + j, _mm512_packs_epi16(_mm512_sub_epi16(u, off),
                                                                     _mm512_sub_epi16(v2, off)));
            }
        }
    }
    if constexpr (Direct) {
        const auto m = fold512(bias);
        const auto adj = sum4(m, m, m, m);
        for (int i = 0; i < count; i += 4) {
            const auto dot = sum4(fold512(dots[i]), fold512(dots[i + 1]),
                                  fold512(dots[i + 2]), fold512(dots[i + 3]));
            add4(_mm_sub_epi32(dot, adj), sa, sb + i, sums + i);
        }
    }
}

/* VNNI takes unsigned x signed bytes. Toggle the high bit of each
 * signed weight and remove the constant contribution once per group. */
IQ_VNNI static inline __m256i panel_dot512(const int8_t* b, __m512i x0, __m512i x1, __m512i adj) {
    const auto sign = _mm512_set1_epi8(-128);
    const auto w0 = _mm512_xor_si512(_mm512_loadu_si512(b), sign);
    const auto w1 = _mm512_xor_si512(_mm512_loadu_si512(b + 64), sign);
    return fold512(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(adj, w0, x0), w1, x1));
}

IQ_VNNI static void accumulate512(const int8_t* x, const int8_t panel[][G], int count,
                                  float sa, const float* sb, float* sums) {
    const auto sign = _mm512_set1_epi8(-128);
    const auto x0 = _mm512_loadu_si512(x), x1 = _mm512_loadu_si512(x + 64);
    const auto z = _mm512_setzero_si512();
    const auto adj = _mm512_sub_epi32(z, _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(z, sign, x0), sign, x1));
    for (int i = 0; i < count; i += 4) {
        const auto dot = sum4(panel_dot512(panel[i], x0, x1, adj), panel_dot512(panel[i + 1], x0, x1, adj),
                              panel_dot512(panel[i + 2], x0, x1, adj), panel_dot512(panel[i + 3], x0, x1, adj));
        add4(dot, sa, sb + i, sums + i);
    }
}
#undef IQ_VNNI
#endif

template<int Bits>
static void decode_mad(const View& w, const uint8_t* const* rows, int64_t offset,
                       int count, int8_t panel[][G]) {
#if AVX_LEVEL == 3
    if (has_vnni()) return mad512<Bits, false>(w, rows, offset, count, panel);
#endif
    const __m256i one = _mm256_set1_epi8(1), bias = _mm256_set1_epi16(126);
    for (int j = 0; j < G; j += 32) {
        mad32<Bits>(w, rows, offset + j / 8 * Bits, count, one, one, one, one,
            [&](int i, __m256i a, __m256i b, __m256i c, __m256i d) {
                const auto x = _mm256_sub_epi16(_mm256_hadd_epi16(a, b), bias);
                const auto y = _mm256_sub_epi16(_mm256_hadd_epi16(c, d), bias);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(panel[i] + j), _mm256_packs_epi16(x, y));
            });
    }
}

/* For a single token there is no panel reuse. Multiply each activation by all
 * four MAD bytes and subtract 126 * sum(x) once per group. Two byte pairs
 * still fit in a signed word: 4 * 63 * 128 = 32256. count is a multiple of 4. */
template<int Bits>
static void gemv_mad(const View& w, const uint8_t* const* rows, int64_t offset, int count,
                     const int8_t* x, float sa, const float* sb, float* sums) {
#if AVX_LEVEL == 3
    if (has_vnni()) return mad512<Bits, true>(w, rows, offset, count, nullptr, x, sa, sb, sums);
#endif
    __m256i dots[NR];
    __m256i bias = _mm256_setzero_si256();
    const __m256i one = _mm256_set1_epi16(1);
    for (int j = 0; j < G; j += 32) {
        const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + j));
        const auto adj = _mm256_maddubs_epi16(_mm256_set1_epi8(126), v);
        bias = _mm256_add_epi32(bias, _mm256_madd_epi16(adj, one));
        const auto lo = _mm256_unpacklo_epi8(v, v), hi = _mm256_unpackhi_epi8(v, v);
        mad32<Bits>(w, rows, offset + j / 8 * Bits, count,
            _mm256_unpacklo_epi16(lo, lo), _mm256_unpackhi_epi16(lo, lo),
            _mm256_unpacklo_epi16(hi, hi), _mm256_unpackhi_epi16(hi, hi),
            [&](int i, __m256i a, __m256i b, __m256i c, __m256i d) {
                const auto u = _mm256_madd_epi16(_mm256_add_epi16(a, b), one);
                const auto h = _mm256_madd_epi16(_mm256_add_epi16(c, d), one);
                const auto z = _mm256_add_epi32(u, h);
                dots[i] = j ? _mm256_add_epi32(dots[i], z) : z;
            });
    }
    const __m128i adj = sum4(bias, bias, bias, bias);
    for (int i = 0; i < count; i += 4) {
        const auto dot = sum4(dots[i], dots[i + 1], dots[i + 2], dots[i + 3]);
        add4(_mm_sub_epi32(dot, adj), sa, sb + i, sums + i);
    }
}
#endif

static void decode(const View& w, const uint8_t* const* rows, int64_t offset,
                   int count, int8_t panel[][G]) {
#if AVX_LEVEL >= 2
    if (w.mad) {
        if (w.bits == 4) return decode_mad<4>(w, rows, offset, count, panel);
        if (w.bits == 5) return decode_mad<5>(w, rows, offset, count, panel);
        if (w.bits == 6) return decode_mad<6>(w, rows, offset, count, panel);
    }
#endif
    uint16_t state[G]{};
    for (int i = 1 - w.width; i < count; ++i)
        for (int j = 0; j < G; ++j) {
            const uint32_t code = rad_load_bits(rows[i] + offset, w.bits, j);
            state[j] = (uint16_t)(((state[j] << w.bits) | code) & w.mask);
            if (i >= 0) panel[i][j] = w.lut[state[j]];
        }
}

#if AVX_LEVEL >= 2
template<bool Mad>
static inline __m256i dot8(const int8_t* x, const int8_t* b) {
    __m256i sum = _mm256_setzero_si256();
    if constexpr (Mad) {
        /* MAD values are in [-126,126]. Moving x's sign to b is exact even
         * for x=-128, and each maddubs pair fits in i16 (2 * 128 * 126). */
        for (int j = 0; j < G; j += 32) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + j));
            const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + j));
            const __m256i d = _mm256_maddubs_epi16(_mm256_abs_epi8(v), _mm256_sign_epi8(w, v));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(d, _mm256_set1_epi16(1)));
        }
    } else {
        /* A literal table can use the entire signed byte range. */
        for (int j = 0; j < G; j += 16) {
            const auto u = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + j));
            const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + j));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_cvtepi8_epi16(u),
                                                         _mm256_cvtepi8_epi16(v)));
        }
    }
    return sum;
}
#endif

template<bool Mad>
static inline void accumulate(const int8_t* x, const int8_t panel[][G], int count,
                              float sa, const float* sb, float* sums) {
#if AVX_LEVEL == 3
    if (has_vnni() && count % 4 == 0) return accumulate512(x, panel, count, sa, sb, sums);
#endif
    int i = 0;
#if AVX_LEVEL >= 2
    /* Reduce four dots together, then apply the scales once per dot. */
    for (; i + 4 <= count; i += 4) {
        const auto s = sum4(dot8<Mad>(x, panel[i]), dot8<Mad>(x, panel[i + 1]),
                            dot8<Mad>(x, panel[i + 2]), dot8<Mad>(x, panel[i + 3]));
        add4(s, sa, sb + i, sums + i);
    }
#endif
    for (; i < count; ++i) {
        int dot = 0;
        for (int j = 0; j < G; ++j) dot += x[j] * panel[i][j];
        sums[i] += (float)dot * sa * sb[i];
    }
}

}  /* namespace */

int gemm_trellis(const RadArgs* a, int64_t M, int64_t N, int64_t K) {
    View w;
    const int rc = w.bind(a, M, N, K);
    if (rc != RAD_OK) return rc;
    const RadTensor *x = &a->t[0], *sx = &a->t[1], *y = &a->t[4];

    AVX_PARALLEL_FOR_IF(N * K >= 65536)
    for (int64_t base = 0; base < N; base += NR) {
        const int64_t end = std::min(N, base + NR);
        for (int64_t n = base; n < end;) {
            /* Restart at a tile boundary from the preceding codes. Only
             * wrap at a run boundary, including a short final run. */
            const int64_t start = n - n % w.run;
            const int64_t len = std::min(N - start, w.run);
            const int count = (int)(std::min(end, start + len) - n);
            const uint8_t* ptr[NR + rad_host_trellis::kStateBits];
            auto** rows = ptr + rad_host_trellis::kStateBits;
            for (int i = 1 - w.width; i < count; ++i) {
                const int64_t r = n + i;
                rows[i] = w.codes + (r < start ? r + len : r) * w.pitch;
            }
            for (int64_t m = 0; m < M; m += MR) {
                const int mrows = (int)std::min<int64_t>(M - m, MR);
                float sums[MR][NR];
                for (int r = 0; r < mrows; ++r) std::fill_n(sums[r], count, 0.0f);
                for (int64_t k = 0; k < K; k += G) {
                    const int64_t offset = k / 8 * w.bits;
                    float sb[NR];
                    for (int i = 0; i < count; ++i) sb[i] = w.scale(n + i, k / G);
#if AVX_LEVEL >= 2
                    if (M == 1 && w.mad && count % 4 == 0 && laststride(x) == 1) {
                        const auto* ar = static_cast<const int8_t*>(x->data) + k;
                        const float sa = ldt(sx, k / G * laststride(sx));
                        switch (w.bits) {
                        case 4: gemv_mad<4>(w, rows, offset, count, ar, sa, sb, sums[0]); continue;
                        case 5: gemv_mad<5>(w, rows, offset, count, ar, sa, sb, sums[0]); continue;
                        case 6: gemv_mad<6>(w, rows, offset, count, ar, sa, sb, sums[0]); continue;
                        }
                    }
#endif
                    alignas(64) int8_t panel[NR][G];
                    decode(w, rows, offset, count, panel);
                    for (int r = 0; r < mrows; ++r) {
                        const auto* ar = static_cast<const int8_t*>(x->data) +
                                         rowoff(x, m + r, K) + k * laststride(x);
                        int8_t packed[G];
                        if (laststride(x) != 1) {
                            for (int j = 0; j < G; ++j) packed[j] = ar[j * laststride(x)];
                            ar = packed;
                        }
                        const float sa = ldt(sx, rowoff(sx, m + r, K / G) + k / G * laststride(sx));
                        if (w.mad) accumulate<true>(ar, panel, count, sa, sb, sums[r]);
                        else accumulate<false>(ar, panel, count, sa, sb, sums[r]);
                    }
                }
                for (int r = 0; r < mrows; ++r) {
                    const int64_t off = rowoff(y, m + r, N);
                    for (int i = 0; i < count; ++i)
                        stt(y, off + (n + i) * laststride(y), sums[r][i]);
                }
            }
            n += count;
        }
    }
    return RAD_OK;
}

}  /* inline namespace AVX_SUFFIX */
}  /* namespace avx */
