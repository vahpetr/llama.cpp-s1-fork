/* r3dh_hsimd_kernels.cpp -- the per-level bodies behind r3dh_hsimd.h. Compiled once per level with
 * R3DH_HSIMD_LEVEL=0..4 and matching -m flags (cmake/RadSimdLevels.cmake); names carry the level's
 * suffix and r3dh_hsimd.cpp holds the table. Every body moves bits and is exact: each level gives
 * the scalar level's bytes on every input.
 *
 * The trellis tile is three passes over a 16-row x 128-K unit, all in L1: each row's 128 B-bit
 * codes are unpacked to bytes, the 16 x 128 byte matrix is transposed with its rows reversed (the
 * stored order is column-major, row 15 first), and the 2048 bytes are packed back to B bits, which
 * is the unit: lane l's segment is columns 4l .. 4l + 3, 16 codes each, so the transposed matrix's
 * rows in order are the segments in order.
 */
#include "r3dh_hsimd.h"

#include <cstring>

#if R3DH_HSIMD_LEVEL >= 1
#include <immintrin.h>
#endif

#if   R3DH_HSIMD_LEVEL == 0
#define R3DH_HSIMD_SUFFIX _sc
#elif R3DH_HSIMD_LEVEL == 1
#define R3DH_HSIMD_SUFFIX _s4
#elif R3DH_HSIMD_LEVEL == 2
#define R3DH_HSIMD_SUFFIX _v1
#elif R3DH_HSIMD_LEVEL == 3
#define R3DH_HSIMD_SUFFIX _v2
#elif R3DH_HSIMD_LEVEL == 4
#define R3DH_HSIMD_SUFFIX _v3
#else
#error "R3DH_HSIMD_LEVEL out of range"
#endif

#define R3DH_HSIMD_CAT2(a, b) a##b
#define R3DH_HSIMD_CAT(a, b)  R3DH_HSIMD_CAT2(a, b)
#define R3DH_HSIMD_FN(name)   R3DH_HSIMD_CAT(r3dh_hsimd_##name, R3DH_HSIMD_SUFFIX)

namespace {

/* `n` bytes from L1 scratch to a destination the host never reads back (a pinned staging ring or a
 * pool slot the card reads), with streaming stores where both are aligned: an ordinary store first
 * reads each destination line in, which during a restore is DRAM traffic beside the drive's DMA.
 * The caller fences once (stream_fence) before the bytes are handed on. */
inline bool stream_copy(uint8_t* d, const uint8_t* s, int64_t n) {
#if R3DH_HSIMD_LEVEL == 4
    if ((((uintptr_t)d | (uintptr_t)s | (uintptr_t)n) & 63) == 0) {
        for (int64_t i = 0; i < n; i += 64)
            _mm512_stream_si512((__m512i*)(d + i), _mm512_load_si512((const __m512i*)(s + i)));
        return true;
    }
#elif R3DH_HSIMD_LEVEL == 3
    if ((((uintptr_t)d | (uintptr_t)s | (uintptr_t)n) & 31) == 0) {
        for (int64_t i = 0; i < n; i += 32)
            _mm256_stream_si256((__m256i*)(d + i), _mm256_load_si256((const __m256i*)(s + i)));
        return true;
    }
#elif R3DH_HSIMD_LEVEL >= 1
    if ((((uintptr_t)d | (uintptr_t)s | (uintptr_t)n) & 15) == 0) {
        for (int64_t i = 0; i < n; i += 16)
            _mm_stream_si128((__m128i*)(d + i), _mm_load_si128((const __m128i*)(s + i)));
        return true;
    }
#endif
    std::memcpy(d, s, (size_t)n);
    return false;
}

/* Orders the streaming stores before whatever publishes the bytes. */
inline void stream_fence(bool streamed) {
#if R3DH_HSIMD_LEVEL >= 1
    if (streamed) _mm_sfence();
#else
    (void)streamed;
#endif
}

/* A row's codes for one unit: 128 codes, 16 B bytes. */
constexpr int kCodes = 128;

#if R3DH_HSIMD_LEVEL == 0
/* 128 codes of B bits from `s` to one byte each. */
void unpack_row(const uint8_t* s, int B, uint8_t* u) {
    const uint64_t m = (1u << B) - 1u;
    for (int g = 0; g < kCodes / 8; ++g) {
        uint64_t x = 0;
        std::memcpy(&x, s + g * B, (size_t)B);
        for (int i = 0; i < 8; ++i) u[g * 8 + i] = (uint8_t)((x >> (i * B)) & m);
    }
}
/* T[k][q] = U[15 - q][k]. */
void transpose_rev(const uint8_t (*U)[kCodes], uint8_t* T) {
    for (int k = 0; k < kCodes; ++k)
        for (int q = 0; q < 16; ++q) T[k * 16 + q] = U[15 - q][k];
}
/* `n` bytes of B-bit values to the stream, eight values (B bytes) at a time. */
void pack(const uint8_t* t, int n, int B, uint8_t* out) {
    for (int g = 0; g < n / 8; ++g) {
        uint64_t x = 0;
        for (int i = 0; i < 8; ++i) x |= (uint64_t)t[g * 8 + i] << (i * B);
        std::memcpy(out + g * B, &x, (size_t)B);
    }
}
#else
/* 128-bit lanes, shared by every vector level: one lane unpacks 16 codes (2B bytes) or packs 16
 * bytes. Unpacking spreads the lane's two B-byte halves to its 64-bit halves, then halves each
 * width in turn (64 -> 32 -> 16 -> 8 bits a field); packing runs the same steps backwards. The
 * shift counts follow B, so they go in a register. */
struct Lanes {
    __m128i up_idx, pk_idx, c4, c2, c1, c32, c16, c8;
    __m128i m4, m2, m1, k32, k16, k8;
    explicit Lanes(int B) {
        alignas(16) int8_t u[16], p[16];
        for (int i = 0; i < 16; ++i) {
            u[i] = (int8_t)(i < 8 ? (i < B ? i : -128) : (i - 8 < B ? B + (i - 8) : -128));
            p[i] = (int8_t)(i < B ? i : i < 2 * B ? 8 + (i - B) : -128);
        }
        up_idx = _mm_load_si128((const __m128i*)u);
        pk_idx = _mm_load_si128((const __m128i*)p);
        c4 = _mm_cvtsi32_si128(4 * B);
        c2 = _mm_cvtsi32_si128(2 * B);
        c1 = _mm_cvtsi32_si128(B);
        c32 = _mm_cvtsi32_si128(32);
        c16 = _mm_cvtsi32_si128(16);
        c8 = _mm_cvtsi32_si128(8);
        m4 = _mm_set1_epi64x((long long)((1ull << (4 * B)) - 1ull));
        m2 = _mm_set1_epi32((int)((1u << (2 * B)) - 1u));
        m1 = _mm_set1_epi16((short)((1u << B) - 1u));
        k32 = _mm_set1_epi64x(0xFFFFFFFFll);
        k16 = _mm_set1_epi32(0xFFFF);
        k8 = _mm_set1_epi16(0xFF);
    }
};
#endif

#if R3DH_HSIMD_LEVEL == 1 || R3DH_HSIMD_LEVEL == 2
inline __m128i unpack16(const Lanes& L, __m128i x) {
    x = _mm_shuffle_epi8(x, L.up_idx);
    x = _mm_or_si128(_mm_and_si128(x, L.m4), _mm_sll_epi64(_mm_srl_epi64(x, L.c4), L.c32));
    x = _mm_or_si128(_mm_and_si128(x, L.m2), _mm_sll_epi32(_mm_srl_epi32(x, L.c2), L.c16));
    return _mm_or_si128(_mm_and_si128(x, L.m1), _mm_sll_epi16(_mm_srl_epi16(x, L.c1), L.c8));
}
inline __m128i pack16(const Lanes& L, __m128i x) {
    x = _mm_or_si128(_mm_and_si128(x, L.k8), _mm_sll_epi16(_mm_srl_epi16(x, L.c8), L.c1));
    x = _mm_or_si128(_mm_and_si128(x, L.k16), _mm_sll_epi32(_mm_srl_epi32(x, L.c16), L.c2));
    x = _mm_or_si128(_mm_and_si128(x, L.k32), _mm_sll_epi64(_mm_srl_epi64(x, L.c32), L.c4));
    return _mm_shuffle_epi8(x, L.pk_idx);
}
/* `s` may be read 16 bytes past each group: the caller pads where the plane ends. */
void unpack_row(const Lanes& L, const uint8_t* s, int B, uint8_t* u) {
    for (int g = 0; g < kCodes / 16; ++g)
        _mm_storeu_si128((__m128i*)(u + g * 16),
                         unpack16(L, _mm_loadu_si128((const __m128i*)(s + g * 2 * B))));
}
/* Four rounds of interleaving rows i and i + 8 transpose a 16 x 16 byte block: each round rotates
 * an element's 8-bit (row, column) address left by one bit. */
void transpose_rev(const uint8_t (*U)[kCodes], uint8_t* T) {
    for (int c = 0; c < kCodes / 16; ++c) {
        __m128i x[16], y[16];
        for (int q = 0; q < 16; ++q) x[q] = _mm_loadu_si128((const __m128i*)(U[15 - q] + 16 * c));
        for (int round = 0; round < 4; ++round) {
            for (int i = 0; i < 8; ++i) {
                y[2 * i] = _mm_unpacklo_epi8(x[i], x[i + 8]);
                y[2 * i + 1] = _mm_unpackhi_epi8(x[i], x[i + 8]);
            }
            for (int i = 0; i < 16; ++i) x[i] = y[i];
        }
        for (int j = 0; j < 16; ++j) _mm_storeu_si128((__m128i*)(T + (16 * c + j) * 16), x[j]);
    }
}
/* Writes up to 16 bytes past the 2B n / 16 the stream holds: `out` has room. */
void pack(const Lanes& L, const uint8_t* t, int n, int B, uint8_t* out) {
    for (int g = 0; g < n / 16; ++g)
        _mm_storeu_si128((__m128i*)(out + g * 2 * B),
                         pack16(L, _mm_loadu_si128((const __m128i*)(t + g * 16))));
}
#elif R3DH_HSIMD_LEVEL == 3
inline __m256i bc(__m128i x) { return _mm256_broadcastsi128_si256(x); }
inline __m256i unpack32(const Lanes& L, __m256i x) {
    x = _mm256_shuffle_epi8(x, bc(L.up_idx));
    x = _mm256_or_si256(_mm256_and_si256(x, bc(L.m4)),
                        _mm256_sll_epi64(_mm256_srl_epi64(x, L.c4), L.c32));
    x = _mm256_or_si256(_mm256_and_si256(x, bc(L.m2)),
                        _mm256_sll_epi32(_mm256_srl_epi32(x, L.c2), L.c16));
    return _mm256_or_si256(_mm256_and_si256(x, bc(L.m1)),
                           _mm256_sll_epi16(_mm256_srl_epi16(x, L.c1), L.c8));
}
inline __m256i pack32(const Lanes& L, __m256i x) {
    x = _mm256_or_si256(_mm256_and_si256(x, bc(L.k8)),
                        _mm256_sll_epi16(_mm256_srl_epi16(x, L.c8), L.c1));
    x = _mm256_or_si256(_mm256_and_si256(x, bc(L.k16)),
                        _mm256_sll_epi32(_mm256_srl_epi32(x, L.c16), L.c2));
    x = _mm256_or_si256(_mm256_and_si256(x, bc(L.k32)),
                        _mm256_sll_epi64(_mm256_srl_epi64(x, L.c32), L.c4));
    return _mm256_shuffle_epi8(x, bc(L.pk_idx));
}
void unpack_row(const Lanes& L, const uint8_t* s, int B, uint8_t* u) {
    for (int g = 0; g < kCodes / 16; g += 2) {
        const __m256i x = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(s + g * 2 * B))),
            _mm_loadu_si128((const __m128i*)(s + (g + 1) * 2 * B)), 1);
        _mm256_storeu_si256((__m256i*)(u + g * 16), unpack32(L, x));
    }
}
/* Two 16 x 16 blocks at once, one a 128-bit lane. */
void transpose_rev(const uint8_t (*U)[kCodes], uint8_t* T) {
    for (int c = 0; c < kCodes / 16; c += 2) {
        __m256i x[16], y[16];
        for (int q = 0; q < 16; ++q)
            x[q] = _mm256_loadu_si256((const __m256i*)(U[15 - q] + 16 * c));
        for (int round = 0; round < 4; ++round) {
            for (int i = 0; i < 8; ++i) {
                y[2 * i] = _mm256_unpacklo_epi8(x[i], x[i + 8]);
                y[2 * i + 1] = _mm256_unpackhi_epi8(x[i], x[i + 8]);
            }
            for (int i = 0; i < 16; ++i) x[i] = y[i];
        }
        for (int j = 0; j < 16; ++j) {
            _mm_storeu_si128((__m128i*)(T + (16 * c + j) * 16),
                             _mm256_castsi256_si128(x[j]));
            _mm_storeu_si128((__m128i*)(T + (16 * (c + 1) + j) * 16),
                             _mm256_extracti128_si256(x[j], 1));
        }
    }
}
void pack(const Lanes& L, const uint8_t* t, int n, int B, uint8_t* out) {
    for (int g = 0; g < n / 16; g += 2) {
        const __m256i x = pack32(L, _mm256_loadu_si256((const __m256i*)(t + g * 16)));
        _mm_storeu_si128((__m128i*)(out + g * 2 * B), _mm256_castsi256_si128(x));
        _mm_storeu_si128((__m128i*)(out + (g + 1) * 2 * B),
                         _mm256_extracti128_si256(x, 1));
    }
}
#elif R3DH_HSIMD_LEVEL == 4
inline __m512i bc(__m128i x) { return _mm512_broadcast_i32x4(x); }
inline __m512i unpack64(const Lanes& L, __m512i x) {
    x = _mm512_shuffle_epi8(x, bc(L.up_idx));
    x = _mm512_or_si512(_mm512_and_si512(x, bc(L.m4)),
                        _mm512_sll_epi64(_mm512_srl_epi64(x, L.c4), L.c32));
    x = _mm512_or_si512(_mm512_and_si512(x, bc(L.m2)),
                        _mm512_sll_epi32(_mm512_srl_epi32(x, L.c2), L.c16));
    return _mm512_or_si512(_mm512_and_si512(x, bc(L.m1)),
                           _mm512_sll_epi16(_mm512_srl_epi16(x, L.c1), L.c8));
}
inline __m512i pack64(const Lanes& L, __m512i x) {
    x = _mm512_or_si512(_mm512_and_si512(x, bc(L.k8)),
                        _mm512_sll_epi16(_mm512_srl_epi16(x, L.c8), L.c1));
    x = _mm512_or_si512(_mm512_and_si512(x, bc(L.k16)),
                        _mm512_sll_epi32(_mm512_srl_epi32(x, L.c16), L.c2));
    x = _mm512_or_si512(_mm512_and_si512(x, bc(L.k32)),
                        _mm512_sll_epi64(_mm512_srl_epi64(x, L.c32), L.c4));
    return _mm512_shuffle_epi8(x, bc(L.pk_idx));
}
void unpack_row(const Lanes& L, const uint8_t* s, int B, uint8_t* u) {
    for (int g = 0; g < kCodes / 16; g += 4) {
        __m512i x = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*)(s + g * 2 * B)));
        x = _mm512_inserti32x4(x, _mm_loadu_si128((const __m128i*)(s + (g + 1) * 2 * B)), 1);
        x = _mm512_inserti32x4(x, _mm_loadu_si128((const __m128i*)(s + (g + 2) * 2 * B)), 2);
        x = _mm512_inserti32x4(x, _mm_loadu_si128((const __m128i*)(s + (g + 3) * 2 * B)), 3);
        _mm512_storeu_si512(u + g * 16, unpack64(L, x));
    }
}
/* Four 16 x 16 blocks at once, one a 128-bit lane. */
void transpose_rev(const uint8_t (*U)[kCodes], uint8_t* T) {
    for (int c = 0; c < kCodes / 16; c += 4) {
        __m512i x[16], y[16];
        for (int q = 0; q < 16; ++q) x[q] = _mm512_loadu_si512(U[15 - q] + 16 * c);
        for (int round = 0; round < 4; ++round) {
            for (int i = 0; i < 8; ++i) {
                y[2 * i] = _mm512_unpacklo_epi8(x[i], x[i + 8]);
                y[2 * i + 1] = _mm512_unpackhi_epi8(x[i], x[i + 8]);
            }
            for (int i = 0; i < 16; ++i) x[i] = y[i];
        }
        for (int j = 0; j < 16; ++j) {
            _mm_storeu_si128((__m128i*)(T + (16 * c + j) * 16),
                             _mm512_extracti32x4_epi32(x[j], 0));
            _mm_storeu_si128((__m128i*)(T + (16 * (c + 1) + j) * 16),
                             _mm512_extracti32x4_epi32(x[j], 1));
            _mm_storeu_si128((__m128i*)(T + (16 * (c + 2) + j) * 16),
                             _mm512_extracti32x4_epi32(x[j], 2));
            _mm_storeu_si128((__m128i*)(T + (16 * (c + 3) + j) * 16),
                             _mm512_extracti32x4_epi32(x[j], 3));
        }
    }
}
void pack(const Lanes& L, const uint8_t* t, int n, int B, uint8_t* out) {
    for (int g = 0; g < n / 16; g += 4) {
        const __m512i x = pack64(L, _mm512_loadu_si512(t + g * 16));
        _mm_storeu_si128((__m128i*)(out + g * 2 * B), _mm512_extracti32x4_epi32(x, 0));
        _mm_storeu_si128((__m128i*)(out + (g + 1) * 2 * B), _mm512_extracti32x4_epi32(x, 1));
        _mm_storeu_si128((__m128i*)(out + (g + 2) * 2 * B), _mm512_extracti32x4_epi32(x, 2));
        _mm_storeu_si128((__m128i*)(out + (g + 3) * 2 * B), _mm512_extracti32x4_epi32(x, 3));
    }
}
#endif

}  // namespace

extern "C" void R3DH_HSIMD_FN(iqr_trellis_tile)(const uint8_t* rows, int64_t rb, int B,
                                                int64_t nkb, uint8_t* out) {
    alignas(64) uint8_t U[16][kCodes];
    alignas(64) uint8_t T[kCodes * 16];
    const int64_t per = 16 * B, ub = 256 * B;
#if R3DH_HSIMD_LEVEL >= 1
    alignas(64) uint8_t pad[16 * 8 + 64];   /* a row's 16 B bytes with room to read past */
    alignas(64) uint8_t pk[256 * 8 + 64];   /* a unit with room to write past */
    const Lanes L(B);
    bool streamed = false;
#endif
    for (int64_t kb = 0; kb < nkb; ++kb) {
        for (int r = 0; r < 16; ++r) {
            const uint8_t* s = rows + r * rb + kb * per;
#if R3DH_HSIMD_LEVEL == 0
            unpack_row(s, B, U[r]);
#else
            /* The vector unpack reads up to 16 bytes past a group; only the tile's last row of
             * its last unit may end where the plane does. */
            if (r == 15 && kb == nkb - 1) {
                std::memcpy(pad, s, (size_t)per);
                s = pad;
            }
            unpack_row(L, s, B, U[r]);
#endif
        }
        transpose_rev(U, T);
#if R3DH_HSIMD_LEVEL == 0
        pack(T, kCodes * 16, B, out + kb * ub);
#else
        pack(L, T, kCodes * 16, B, pk);
        streamed |= stream_copy(out + kb * ub, pk, ub);
#endif
    }
#if R3DH_HSIMD_LEVEL >= 1
    stream_fence(streamed);
#endif
}
