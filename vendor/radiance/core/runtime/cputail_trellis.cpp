/* cputail_trellis.cpp -- the CPU tail's kernels for RAD_CPU_TAIL_FMT_TRELLIS_GATED: a routed expert
 * of Qwen3.8-Flash-Next's IQR-V4 container, whose gate_up is a computed trellis (rad_gpu_iqr.h:
 * kTrellisMad, f32 row scales, fmt 11 in rad_block_moe_q.h) and whose down is the w4nl64a8h
 * codebook (E4M3 scale a 64 of K under a fixed 2^-13, fmt 5). Both are read as the pool holds them,
 * which is the card's relayout: a trellis weight is [N/16][K/128] units of 16 rows x 128 columns, a
 * column's 16 codes (row 15 first) in 16 * B contiguous bits (rad_gpu_iqr.h "the codes: lane
 * segments"), and a down row is K/2 bytes of nibbles shuffled inside each dword
 * (rad_gpu_layout.h moew4_permute). Nothing is relaid at load.
 *
 * Arithmetic (the integer parts are exact, as in avx_trellis.cpp and ref_moe.cpp):
 *   gate_up: a state is the L low bits of the column's codes up to and including the row (the run
 *   wraps at its first rows, tail-biting); its value is bytesum((s * A + B) & 0x3F3F3F3F) - 126, an
 *   integer dotted with the int8 activations; one f32 per row and per 128-block scale it.
 *   down: the codebook at its int8 levels (6 17 29 42 58 74 95 116, negated for codes 8-15, as the
 *   card reads it against int8 activations), so a 64-group's sum is an exact integer; times the
 *   activation scale of its 128 and the weight's E4M3 scale under 2^-13 and the levels' unit. */
#include "cputail_state.h"

#include "rad_core.h"
#include "rad_plugin.h"
#include "rad_internal.h"

#include "../../kernelcommon/rad_gpu_iqr.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <string>
#include <vector>

namespace rad {

namespace {

using namespace rad_gpu_iqr;

/* The card reads the codebook against int8 activations at int8 levels (libr4d/r4d_args.h kW4nlI8,
 * its unit kW4nlI8Unit folded into the scale, r4d_moe.hip:853 kSubScale); the CPU reads the same so
 * the two compute alike. */
constexpr int8_t kDownLevels[8] = { 6, 17, 29, 42, 58, 74, 95, 116 };
constexpr float  kDownSubScale = 0x1p-13f * 0.18965f;   /* kW4G64Scale * kW4nlI8Unit */

/* ---- the stored forms ----------------------------------------------------------------------- */

struct Trellis {
    int      B = 0, L = 0, lrun = 0;
    int64_t  N = 0, K = 0, nkb = 0, ub = 0, tpr = 0;   /* tiles a run */
    uint32_t A = 0, Bc = 0;
    const uint8_t* codes = nullptr;
    const float*   rs = nullptr;                     /* the rows' f32 scales */
    const float*   cf = nullptr;                     /* the blocks' f32 factors */
};

Trellis trellis_view(const CtJob& jb, int64_t N, int64_t K, uint32_t word) {
    Trellis t;
    const Form f = form(word);
    t.B = (int)f.bits;
    t.L = (int)f.L;
    t.lrun = (int)f.lrun;
    t.N = N; t.K = K; t.nkb = K / 128;
    t.ub = unit_bytes(f);
    t.tpr = ((int64_t)1 << f.lrun) / 16;
    t.codes = (const uint8_t*)(uintptr_t)jb.gu;
    uint32_t ab[2];
    std::memcpy(ab, t.codes + aux_off(f, N, K), sizeof ab);
    t.A = ab[0] & 0xFFFFFFu;                         /* the product reads each factor's low 24 bits */
    t.Bc = ab[1];
    const uint8_t* S = (const uint8_t*)(uintptr_t)jb.gus;
    t.rs = (const float*)S;
    t.cf = (const float*)(S + cf_off(f, N, K));
    return t;
}

/* The tile above tile `rt` in its run, the codes that follow its own in every column's stream. */
inline int64_t tile_above(const Trellis& t, int64_t rt) {
    return rt % t.tpr == 0 ? rt + t.tpr - 1 : rt - 1;
}

inline int mad_value(uint32_t st, uint32_t a, uint32_t b) {
    const uint32_t h = (st * a + b) & 0x3F3F3F3Fu;
    return (int)((h & 0xFFu) + ((h >> 8) & 0xFFu) + ((h >> 16) & 0xFFu) + (h >> 24)) - 126;
}

/* ---- scalar reference, gate_up -------------------------------------------------------------- */

/* The state of row `r` (0..15) of tile `rt` at column `col` of block `kb`, by the layout's own
 * definition: the L bits starting at the row's code in the column's stream, which is the 16 * B
 * bits of this tile's unit and then the first ones of the tile above's. */
uint32_t state_ref(const Trellis& t, int64_t rt, int64_t kb, int col, int r) {
    const uint8_t* cur = t.codes + (rt * t.nkb + kb) * t.ub;
    const uint8_t* up = t.codes + (tile_above(t, rt) * t.nkb + kb) * t.ub;
    const int64_t base = (int64_t)col * 16 * t.B;
    const int64_t off = (int64_t)(15 - r) * t.B;
    uint32_t v = 0;
    for (int i = 0; i < t.L; ++i) {
        const int64_t p = off + i;
        const uint8_t* src = p < 16 * t.B ? cur : up;
        const int64_t bit = base + (p < 16 * t.B ? p : p - 16 * t.B);
        v |= (uint32_t)((src[bit >> 3] >> (bit & 7)) & 1u) << i;
    }
    return v;
}

void gu_scalar(const CtJob& jb, int64_t n0, int64_t n1, int64_t N, int64_t K, const CtRows& a,
               const CtFmtParams& fp, float* out) {
    const Trellis t = trellis_view(jb, N, K, fp.gu_word);
    for (int64_t n = n0; n < n1; ++n) {
        const int64_t rt = n / 16;
        const int r = (int)(n % 16);
        for (int ar = 0; ar < a.nr; ++ar) {
            float acc = 0.f;
            for (int64_t kb = 0; kb < t.nkb; ++kb) {
                int32_t dot = 0;
                for (int c = 0; c < 128; ++c)
                    dot += mad_value(state_ref(t, rt, kb, c, r), t.A, t.Bc) *
                           (int32_t)a.aq[ar][kb * 128 + c];
                acc += (float)dot * (a.asc[ar][kb >> a.ash] * t.cf[kb]);
            }
            out[(size_t)ar * kCtChunkMax + (size_t)(n - n0)] = acc * t.rs[n];
        }
    }
}

/* ---- scalar reference, down ----------------------------------------------------------------- */

inline int down_level(int code) { return code < 8 ? (int)kDownLevels[code] : -(int)kDownLevels[code - 8]; }

/* Element `e` of a row's K: the stored nibble (a dword of four bytes holds elements 0-3 in the low
 * nibbles and 4-7 in the high ones). */
inline int down_code(const uint8_t* row, int64_t e) {
    const uint8_t b = row[(e >> 3) * 4 + (e & 3)];
    return ((e >> 2) & 1) ? (b >> 4) : (b & 15);
}

const float* e4m3_table() {
    static const std::vector<float> t = [] {
        std::vector<float> v(256);
        for (int i = 0; i < 256; ++i) v[(size_t)i] = rad_fp8e4m3_to_f32((uint8_t)i);
        return v;
    }();
    return t.data();
}

void dn_scalar(const CtJob& jb, int64_t n0, int64_t n1, int64_t N, int64_t K, const CtRows& a,
               const CtFmtParams&, float* out) {
    (void)N;
    const uint8_t* W = (const uint8_t*)(uintptr_t)jb.dn;
    const uint8_t* S = (const uint8_t*)(uintptr_t)jb.dns;
    const float* tab = e4m3_table();
    const int64_t ng = K / 64;
    for (int64_t n = n0; n < n1; ++n) {
        const uint8_t* row = W + n * (K / 2);
        for (int ar = 0; ar < a.nr; ++ar) {
            float acc = 0.f;
            for (int64_t g = 0; g < ng; ++g) {
                int32_t sub = 0;
                for (int j = 0; j < 64; ++j)
                    sub += down_level(down_code(row, g * 64 + j)) * (int32_t)a.aq[ar][g * 64 + j];
                const float sb = tab[S[n * ng + g]] * kDownSubScale;
                acc += (float)sub * (a.asc[ar][(g >> 1)] * sb);
            }
            out[(size_t)ar * kCtChunkMax + (size_t)(n - n0)] = acc;
        }
    }
}

/* ---- AVX2 ------------------------------------------------------------------------------------ */

#define CT_AVX2 __attribute__((target("avx2,fma")))

/* Per width B (code bits): the byte shuffles and shifts that cut the 16 states of a column out of
 * its 16 * B bits (and the low 16 bits of the tile above's), for rows 0-7 and 8-15. Row r's state
 * starts at bit (15 - r) * B: four bytes from its byte, shifted right by its bit within it. */
template <int B>
struct Cut {
    uint8_t  pick[2][32];
    uint32_t shift[2][8];
    uint8_t  keep[16];       /* the first 2 * B bytes of the column's own bits */
    uint8_t  graft[16];      /* where the tile above's first two bytes go: bytes 2B and 2B + 1 */
    constexpr Cut() : pick{}, shift{}, keep{}, graft{} {
        for (int h = 0; h < 2; ++h)
            for (int i = 0; i < 8; ++i) {
                const int r = h * 8 + i, bit = (15 - r) * B, byte = bit >> 3;
                const int lane = i >> 2;                 /* the 128-bit half this row sits in */
                const int at = lane * 16 + (i & 3) * 4;
                for (int k = 0; k < 4; ++k) pick[h][at + k] = (uint8_t)(byte + k);
                shift[h][i] = (uint32_t)(bit & 7);
            }
        for (int i = 0; i < 16; ++i) {
            keep[i] = i < 2 * B ? 0xFF : 0;
            graft[i] = (i == 2 * B) ? 0 : (i == 2 * B + 1) ? 1 : 0x80;
        }
    }
};

/* The activations of block kb for NR rows as int16 pairs (a, a) in dwords, and their sums. */
template <int NR>
CT_AVX2 inline void expand_acts(const CtRows& a, int r0, int64_t kb, uint32_t* pair /*[NR][128]*/,
                                int32_t* sum /*[NR]*/) {
    for (int r = 0; r < NR; ++r) {
        const int8_t* q = a.aq[r0 + r] + kb * 128;
        __m256i s = _mm256_setzero_si256();
        for (int j = 0; j < 128; j += 8) {
            const __m256i x = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(q + j)));
            s = _mm256_add_epi32(s, x);
            _mm256_storeu_si256((__m256i*)(pair + (size_t)r * 128 + j),
                                _mm256_or_si256(_mm256_and_si256(x, _mm256_set1_epi32(0xFFFF)),
                                                _mm256_slli_epi32(x, 16)));
        }
        __m128i h = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
        h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4E));
        h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0xB1));
        sum[r] = _mm_cvtsi128_si32(h);
    }
}

/* Weight rows [n0, n1) of the trellis, NR activation rows from r0. The loop is blocks outermost, so
 * a run's tiles (and the tile above of the first) are read at one block together. */
template <int B, int NR>
CT_AVX2 void gu_tiles(const Trellis& t, int64_t n0, int64_t n1, const CtRows& a, int r0, float* out) {
    static constexpr Cut<B> cut;
    const __m256i p0 = _mm256_loadu_si256((const __m256i*)cut.pick[0]);
    const __m256i p1 = _mm256_loadu_si256((const __m256i*)cut.pick[1]);
    const __m256i sh0 = _mm256_loadu_si256((const __m256i*)cut.shift[0]);
    const __m256i sh1 = _mm256_loadu_si256((const __m256i*)cut.shift[1]);
    const __m128i keep = _mm_loadu_si128((const __m128i*)cut.keep);
    const __m128i graft = _mm_loadu_si128((const __m128i*)cut.graft);
    const __m256i lmask = _mm256_set1_epi32((int)((1u << t.L) - 1u));
    const __m256i va = _mm256_set1_epi32((int)t.A), vb = _mm256_set1_epi32((int)t.Bc);
    const __m256i m3f = _mm256_set1_epi32(0x3F3F3F3F), ones8 = _mm256_set1_epi8(1);
    const int64_t t0 = n0 / 16, t1 = (n1 + 15) / 16;
    const int nt = (int)(t1 - t0);
    float res[kCtChunkMax / 16][NR][16] = {};
    alignas(32) uint32_t pair[NR][128];
    int32_t sum[NR];
    for (int64_t kb = 0; kb < t.nkb; ++kb) {
        expand_acts<NR>(a, r0, kb, &pair[0][0], sum);
        for (int ti = 0; ti < nt; ++ti) {
            const int64_t rt = t0 + ti;
            const uint8_t* cur = t.codes + (rt * t.nkb + kb) * t.ub;
            const uint8_t* up = t.codes + (tile_above(t, rt) * t.nkb + kb) * t.ub;
            __m256i acc0[NR], acc1[NR];
            for (int r = 0; r < NR; ++r) acc0[r] = acc1[r] = _mm256_setzero_si256();
            for (int c = 0; c < 128; ++c) {
                const __m128i own = _mm_loadu_si128((const __m128i*)(cur + c * 2 * B));
                const __m128i abv = _mm_loadu_si128((const __m128i*)(up + c * 2 * B));
                const __m128i col = _mm_or_si128(_mm_and_si128(own, keep),
                                                 _mm_shuffle_epi8(abv, graft));
                const __m256i vv = _mm256_broadcastsi128_si256(col);
                __m256i s0 = _mm256_srlv_epi32(_mm256_shuffle_epi8(vv, p0), sh0);
                __m256i s1 = _mm256_srlv_epi32(_mm256_shuffle_epi8(vv, p1), sh1);
                s0 = _mm256_and_si256(s0, lmask);
                s1 = _mm256_and_si256(s1, lmask);
                const __m256i h0 = _mm256_and_si256(_mm256_add_epi32(_mm256_mullo_epi32(s0, va), vb), m3f);
                const __m256i h1 = _mm256_and_si256(_mm256_add_epi32(_mm256_mullo_epi32(s1, va), vb), m3f);
                const __m256i m0 = _mm256_maddubs_epi16(h0, ones8);
                const __m256i m1 = _mm256_maddubs_epi16(h1, ones8);
                for (int r = 0; r < NR; ++r) {
                    const __m256i av = _mm256_set1_epi32((int)pair[r][c]);
                    acc0[r] = _mm256_add_epi32(acc0[r], _mm256_madd_epi16(m0, av));
                    acc1[r] = _mm256_add_epi32(acc1[r], _mm256_madd_epi16(m1, av));
                }
            }
            for (int r = 0; r < NR; ++r) {
                const __m256i corr = _mm256_set1_epi32(126 * sum[r]);
                const __m256 f = _mm256_set1_ps(a.asc[r0 + r][kb >> a.ash] * t.cf[kb]);
                float* d = &res[ti][r][0];
                _mm256_storeu_ps(d, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(acc0[r], corr)), f,
                                                    _mm256_loadu_ps(d)));
                _mm256_storeu_ps(d + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(acc1[r], corr)), f,
                                                        _mm256_loadu_ps(d + 8)));
            }
        }
    }
    for (int ti = 0; ti < nt; ++ti)
        for (int r = 0; r < NR; ++r)
            for (int i = 0; i < 16; ++i) {
                const int64_t n = (t0 + ti) * 16 + i;
                if (n >= n0 && n < n1)
                    out[(size_t)(r0 + r) * kCtChunkMax + (size_t)(n - n0)] = res[ti][r][i] * t.rs[n];
            }
}

template <int B>
CT_AVX2 void gu_avx2_b(const Trellis& t, int64_t n0, int64_t n1, const CtRows& a, float* out) {
    int r = 0;
    for (; r + 4 <= a.nr; r += 4) gu_tiles<B, 4>(t, n0, n1, a, r, out);
    switch (a.nr - r) {
    case 3: gu_tiles<B, 3>(t, n0, n1, a, r, out); break;
    case 2: gu_tiles<B, 2>(t, n0, n1, a, r, out); break;
    case 1: gu_tiles<B, 1>(t, n0, n1, a, r, out); break;
    default: break;
    }
}

void gu_avx2(const CtJob& jb, int64_t n0, int64_t n1, int64_t N, int64_t K, const CtRows& a,
             const CtFmtParams& fp, float* out) {
    const Trellis t = trellis_view(jb, N, K, fp.gu_word);
    switch (t.B) {
    case 3: gu_avx2_b<3>(t, n0, n1, a, out); break;
    case 4: gu_avx2_b<4>(t, n0, n1, a, out); break;
    case 5: gu_avx2_b<5>(t, n0, n1, a, out); break;
    case 6: gu_avx2_b<6>(t, n0, n1, a, out); break;
    default: break;                         /* bind refused every other width */
    }
}

/* Down, AVX2. Per 8 bytes (16 weights): the nibbles of the two dwords put in natural order, one
 * byte lookup of the signed int8 level, widened to int16, one madd against the activations; a 64-group's int32 lanes are scaled and added to an f32 vector, reduced once a row. */
template <int NR>
CT_AVX2 void dn_rows(const CtJob& jb, int64_t n0, int64_t n1, int64_t K, const CtRows& a, int r0,
                     float* out) {
    const uint8_t* W = (const uint8_t*)(uintptr_t)jb.dn;
    const uint8_t* S = (const uint8_t*)(uintptr_t)jb.dns;
    const float* tab = e4m3_table();
    alignas(16) int8_t tlo[16];
    for (int c = 0; c < 16; ++c) tlo[c] = (int8_t)down_level(c);
    const __m128i TLO = _mm_load_si128((const __m128i*)tlo);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const int64_t ng = K / 64;
    for (int64_t n = n0; n < n1; ++n) {
        const uint8_t* row = W + n * (K / 2);
        __m256 f[NR];
        for (int r = 0; r < NR; ++r) f[r] = _mm256_setzero_ps();
        for (int64_t g = 0; g < ng; ++g) {
            __m256i acc[NR];
            for (int r = 0; r < NR; ++r) acc[r] = _mm256_setzero_si256();
            for (int j = 0; j < 4; ++j) {
                const __m128i x = _mm_loadl_epi64((const __m128i*)(row + g * 32 + j * 8));
                const __m128i lo = _mm_and_si128(x, m0f);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(x, 4), m0f);
                const __m128i nat = _mm_unpacklo_epi32(lo, hi);
                const __m256i w = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(TLO, nat));
                for (int r = 0; r < NR; ++r) {
                    const __m256i av = _mm256_cvtepi8_epi16(
                        _mm_loadu_si128((const __m128i*)(a.aq[r0 + r] + g * 64 + j * 16)));
                    acc[r] = _mm256_add_epi32(acc[r], _mm256_madd_epi16(w, av));
                }
            }
            const float sb = tab[S[n * ng + g]] * kDownSubScale;
            for (int r = 0; r < NR; ++r)
                f[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[r]),
                                       _mm256_set1_ps(a.asc[r0 + r][g >> 1] * sb), f[r]);
        }
        for (int r = 0; r < NR; ++r) {
            __m128 h = _mm_add_ps(_mm256_castps256_ps128(f[r]), _mm256_extractf128_ps(f[r], 1));
            h = _mm_add_ps(h, _mm_movehl_ps(h, h));
            h = _mm_add_ss(h, _mm_movehdup_ps(h));
            out[(size_t)(r0 + r) * kCtChunkMax + (size_t)(n - n0)] = _mm_cvtss_f32(h);
        }
    }
}

void dn_avx2(const CtJob& jb, int64_t n0, int64_t n1, int64_t, int64_t K, const CtRows& a,
             const CtFmtParams&, float* out) {
    int r = 0;
    for (; r + 4 <= a.nr; r += 4) dn_rows<4>(jb, n0, n1, K, a, r, out);
    switch (a.nr - r) {
    case 3: dn_rows<3>(jb, n0, n1, K, a, r, out); break;
    case 2: dn_rows<2>(jb, n0, n1, K, a, r, out); break;
    case 1: dn_rows<1>(jb, n0, n1, K, a, r, out); break;
    default: break;
    }
}

/* The activations of both projections are copied as they are; the weights' forms need no bias. */
void trellis_prep(const int8_t* q, int n, int8_t* dst, int32_t*) { std::memcpy(dst, q, (size_t)n); }

const CtKernel kTrellisKernels[] = {
    { RAD_CPU_TAIL_FMT_TRELLIS_GATED, 3, "trellis AVX2", trellis_prep, gu_avx2, dn_avx2 },
    { RAD_CPU_TAIL_FMT_TRELLIS_GATED, kCtLvScalar, "trellis scalar", trellis_prep, gu_scalar, dn_scalar },
};

/* ---- binding ---------------------------------------------------------------------------------- */

bool ends_with(const std::string& s, const char* suf) {
    const size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

int trellis_bind_part(const WeightInfo& wi, int part, int64_t fc, int64_t embd, CtFmtParams* fp,
                      std::string* why) {
    const int64_t got = wi.stored_bytes > 0 ? wi.stored_bytes : wi.logical_bytes;
    if (part == 0 || part == 1) {
        const int64_t N = 2 * fc, K = embd;
        const uint32_t dt = wi.stored_dtype;
        const bool is_w = is_weight_dtype(dt), is_s = is_scale_dtype(dt);
        if (part == 0 ? !is_w : !is_s) {
            *why = fmt("stored as %s (layout '%s'), the CPU reads an IQR %s plane",
                       rad_dtype_name(wi.stored_dtype), wi.layout_tag.c_str(),
                       part == 0 ? "trellis codes" : "trellis scales");
            return wi.layout_tag.empty() ? 3 : 2;
        }
        const uint32_t word = dt & kWordMask;
        const Form f = form(word);
        if (f.kind != kTrellisMad || f.scale != kRowF32 || f.lrb != 0 || f.bits < 3 || f.bits > 6 ||
            f.L <= f.bits || f.L > 16 || f.lrun < 4 || f.lrun > 10 || f.rot != 0 ||
            (part == 1 && word != fp->gu_word)) {
            *why = fmt("IQR form 0x%x (kind %u, %u bits, state %u, run 2^%u, scale %u) is not one the "
                       "CPU reads (a computed trellis, 3-6 bit codes, f32 row scales%s)", (unsigned)word,
                       f.kind, f.bits, f.L, f.lrun, f.scale,
                       part == 1 ? ", the codes' form" : "");
            return 3;
        }
        if (N % ((int64_t)1 << f.lrun) != 0) {
            *why = fmt("%lld gate_up rows are not whole runs of %d rows", (long long)N, 1 << f.lrun);
            return 4;
        }
        const int64_t want = part == 0 ? weight_bytes(f, N, K) : scale_bytes(f, N, K);
        if (got != want) {
            *why = fmt("%lld bytes, the CPU reads %lld", (long long)got, (long long)want);
            return 4;
        }
        if (part == 0) fp->gu_word = word;
        return 0;
    }
    /* down: the codebook's codes and E4M3 scales as libr4d's layout hook made them */
    const bool codes = part == 2;
    const char* tag = codes ? "moew4nh64.w" : "moew4nh64.s";
    if (!ends_with(wi.layout_tag, tag)) {
        *why = fmt("laid out as '%s', the CPU reads '%s' (the w4nl64 codebook at E4M3 scales a 64 of K)",
                   wi.layout_tag.empty() ? "(as it is)" : wi.layout_tag.c_str(), tag);
        return 2;
    }
    if (fc % 128 != 0) {
        *why = fmt("class width %lld is not a multiple of 128", (long long)fc);
        return 4;
    }
    const int64_t want = codes ? embd * (fc / 2) : embd * (fc / 64);
    if (got != want) {
        *why = fmt("%lld bytes, the CPU reads %lld", (long long)got, (long long)want);
        return 4;
    }
    return 0;
}

const CtFormat kTrellisFormat = {
    RAD_CPU_TAIL_FMT_TRELLIS_GATED, "IQR-V4 trellis gate_up + w4nl64 down", false, 0, 0, 128, 64,
    trellis_bind_part
};

}  // namespace

const CtKernel* ct_trellis_kernels(int* n) {
    *n = (int)(sizeof kTrellisKernels / sizeof kTrellisKernels[0]);
    return kTrellisKernels;
}

const CtFormat* ct_trellis_format(int format) {
    return format == RAD_CPU_TAIL_FMT_TRELLIS_GATED ? &kTrellisFormat : nullptr;
}

}  // namespace rad
