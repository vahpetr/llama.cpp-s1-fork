/* rad_kv_i4r.h -- the rotated low-bit KV caches, defined once: `kv-cache-dtype: i4r` (RAD_I4R, 4-bit
 * codes) and `i6r` (RAD_I6R, 6-bit codes). One format at two code widths.
 *
 * A token's row in one head of such a group is head_dim * bits / 4 + 4 bytes (rad_kv_row_elems,
 * rad_kvr_row_bytes): head_dim + 4 at i4r, 1.5 head_dim + 4 at i6r (260 and 388 at 256):
 *
 *   [0, HD/2)              K's codes' low four bits, element 2j in bits 0-3 of byte j, 2j+1 in 4-7
 *   [HD/2, HD)             V's, the same packing
 *   i6r only:
 *   [HD, HD + HD/4)        K's codes' high two bits, a dword a sixteen-element chunk: byte j of
 *                          chunk t holds element 16t+2j in bits 0-1, 16t+2j+1 in 2-3, 16t+8+2j in
 *                          4-5 and 16t+9+2j in 6-7 (rad_kvr_hi_byte / _shift)
 *   [HD + HD/4, 3HD/2)     V's
 *   then                   K's scale, f16; V's scale, f16
 *
 * The low nibbles sit exactly where i4r's codes do, so a reader takes the same aligned dword for a
 * lane's eight elements at either width, and i6r adds one aligned dword a sixteen-element chunk
 * (libr4d's k6_v4 high-bit word: one mask and shift put the pairs beside the nibbles, r4d_dt16.h).
 * Four codes in three bytes would put a lane's eight elements on a 2-byte boundary across two
 * dwords, a read gfx1201 splits; the planes cost the same 0.75 bytes an element.
 *
 * What is stored is not the head's K (or V) but its rotation y = R x, R = H D / sqrt(HD): D flips
 * the sign of element i where bit i of RAD_KV_I4R_SIGNS is set, H is the Sylvester Hadamard matrix
 * of order HD (a power of two, at most 256). R is orthogonal, so a reader needs no per-token
 * inverse: q . k = (R q) . (R k) and sum_i a_i v_i = R^T sum_i a_i (R v_i). An attention over an
 * i4r or i6r group rotates its query once and un-rotates its output once a (token, head) row; its operands
 * and its output stay in the model's basis, as at every other cache dtype.
 *
 * The rotation spreads a few large channels (keys' outliers are per channel and survive RoPE as a
 * pair of channels) over the whole head, so one scale a head suffices. D matters: a component that
 * is constant over the head's channels (a shared bias) is one Walsh function, and H alone would
 * put all of it into one coefficient.
 *
 * A code c (two's complement, -8..7 at i4r, -32..31 at i6r) stands for (c + 0.5) * scale: 16 or 64
 * levels, symmetric, no zero (a midrise quantiser, ~10% less mean square error than the fifteen
 * levels of a midtread one on Gaussian data). The scale is the one of sixteen candidates, absmax
 * times rad_kvr_cand(bits, j) for j = 0..15 rounded to f16 ((32 - j) / 240 at i4r, (128 - j) / 4032
 * at i6r; clamped at 8192 and 2048 so the top level stays an f16), whose codes give the smallest
 * squared error over the head; the first such candidate on a tie. Clipping the largest values
 * trades their error for a finer step everywhere else (about 25% less error than absmax / 7.5 on
 * Gaussian rows at i4r; at i6r the best clip is a few percent). A code is floor(y * (1 / scale))
 * clamped to the width's range; a zero scale stores codes 0 (values 0).
 *
 * Every step is in f32 with one IEEE rounding an operation, in an order a GPU wave reproduces; the
 * two products that feed a sum (a level less its value, a square added to the error) are explicit
 * fused multiply-adds, so a compiler's contraction setting cannot change them: the transform's
 * stages by ascending stride with (a + b, a - b) butterflies, then the multiply by 1 / sqrt(HD) (exact at HD 4^k); a candidate's error summed per lane over its
 * HD/32 contiguous elements, then over lanes by an xor butterfly 1, 2, 4, 8, 16. A store kernel
 * that follows this writes the same bytes as rad_kvr_quant at its width.
 *
 * The rotation is switchable for an ablation, process-wide: RADIANCE_KV_I4R_ROTATE=kv (the default)
 * rotates K and V, =k K only (the query is still rotated, the output is not un-rotated), =none
 * neither (plain per-head int4 or int6, the same layout and the same scale search). Every library in the
 * process reads the one variable (rad_kv_i4r_rot_mask), so the store and every reader agree; a cache
 * written under one setting is meaningless under another, so it is a test switch, not a deployment
 * knob, and the host tier must not outlive a change (a restart drops it).
 *
 * Header-only C, no allocation: libref, libavx, the tests and the libr4d selftest share it. */
#ifndef RAD_KV_I4R_H
#define RAD_KV_I4R_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "rad_plugin.h"   /* rad_f32_to_f16, rad_f16_to_f32 */

#ifdef __cplusplus
extern "C" {
#endif

#define RAD_KV_I4R_MAX_HD 256
#define RAD_KV_I4R_LANES  32
#define RAD_KV_I4R_CANDS  16

/* D: bit i set flips element i. Fixed forever: a cache written under one table is read under it
 * (splitmix64 from 0x4934524b56313234, "I4RKV124"). */
static const uint32_t RAD_KV_I4R_SIGNS[8] = {
    0xa80e5d37u, 0xa09eeca0u, 0x74da0220u, 0x1e739660u,
    0x63a4ec35u, 0x42061f18u, 0x392919a2u, 0xb850ed2eu
};

/* A token's row in a head, bytes. */
static inline int64_t rad_kv_i4r_row_bytes(int64_t head_dim) { return head_dim + 4; }   /* i4r */
/* The head widths the format is defined at: a power of two, 32 to 256. */
static inline int rad_kv_i4r_hd_ok(int64_t head_dim) {
    return head_dim >= 32 && head_dim <= RAD_KV_I4R_MAX_HD && (head_dim & (head_dim - 1)) == 0;
}
static inline int rad_kv_i4r_flip(int i) { return (int)((RAD_KV_I4R_SIGNS[i >> 5] >> (i & 31)) & 1u); }

/* 1 / sqrt(n) as f32: exact at 4^k (64: 1/8, 256: 1/16). */
static inline float rad_kv_i4r_norm(int n) { return 1.0f / sqrtf((float)n); }

/* The unnormalised Walsh-Hadamard transform in place, stages by ascending stride. */
static inline void rad_kv_i4r_wht(float* v, int n) {
    for (int h = 1; h < n; h <<= 1)
        for (int i = 0; i < n; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j]     = a + b;
                v[j + h] = a - b;
            }
}
/* y = R x in place: flip, transform, normalise. */
static inline void rad_kv_i4r_fwd(float* v, int n) {
    for (int i = 0; i < n; ++i) if (rad_kv_i4r_flip(i)) v[i] = -v[i];
    rad_kv_i4r_wht(v, n);
    const float s = rad_kv_i4r_norm(n);
    for (int i = 0; i < n; ++i) v[i] = v[i] * s;
}
/* x = R^T y in place: transform, normalise, flip. */
static inline void rad_kv_i4r_inv(float* v, int n) {
    rad_kv_i4r_wht(v, n);
    const float s = rad_kv_i4r_norm(n);
    for (int i = 0; i < n; ++i) {
        v[i] = v[i] * s;
        if (rad_kv_i4r_flip(i)) v[i] = -v[i];
    }
}

/* Which halves are rotated: bit 0 K, bit 1 V (RAD_KV_I4R_ROT_K / _V). From RADIANCE_KV_I4R_ROTATE,
 * read once: "kv" or unset 3, "k" 1, "none" or "0" 0, anything else 3. */
enum { RAD_KV_I4R_ROT_K = 1, RAD_KV_I4R_ROT_V = 2 };
static inline int rad_kv_i4r_rot_parse(const char* e) {
    if (!e || !*e) return 3;
    if (!strcmp(e, "k")) return 1;
    if (!strcmp(e, "none") || !strcmp(e, "0")) return 0;
    return 3;
}
static inline int rad_kv_i4r_rot_mask(void) {
    static int m = -1;
    int v = __atomic_load_n(&m, __ATOMIC_ACQUIRE);
    if (v < 0) {
        v = rad_kv_i4r_rot_parse(getenv("RADIANCE_KV_I4R_ROTATE"));
        __atomic_store_n(&m, v, __ATOMIC_RELEASE);
    }
    return v;
}
static inline const char* rad_kv_i4r_rot_name(int m) {
    return m == 3 ? "K and V rotated" : m == 1 ? "K rotated, V plain" : m == 0 ? "plain (unrotated)"
                                                                            : "V rotated, K plain";
}

/* ---- the code width: i4r (4 bits) and i6r (6 bits) -----------------------------------------
 *
 * Every function below takes the code width `bits`, 4 or 6; the rad_kv_i4r_* names at the end are
 * the 4-bit forms. A width is the dtype's (rad_kvr_bits): one rotation, one row order, one scale
 * search, two packings of the low four bits and, at 6, a plane of the high two. */
static inline int rad_kvr_bits(uint32_t dtype) {
    return dtype == RAD_I4R ? 4 : dtype == RAD_I6R ? 6 : 0;
}
/* A token's row in a head, bytes: the codes of K and V, then two f16 scales. */
static inline int64_t rad_kvr_row_bytes(int64_t head_dim, int bits) {
    return head_dim * bits / 4 + 4;
}
/* Where a half's (0 K, 1 V) low nibbles, high pairs (6 bits only) and scale start in a row. */
static inline int64_t rad_kvr_lo_off(int64_t n, int half) { return (int64_t)half * (n / 2); }
static inline int64_t rad_kvr_hi_off(int64_t n, int half) { return n + (int64_t)half * (n / 4); }
static inline int64_t rad_kvr_scale_off(int64_t n, int bits, int half) {
    return n * bits / 4 + 2 * half;
}
/* The codes, two's complement: -8..7 at 4 bits, -32..31 at 6. */
static inline int rad_kvr_cmin(int bits) { return -(1 << (bits - 1)); }
static inline int rad_kvr_cmax(int bits) { return (1 << (bits - 1)) - 1; }
/* Candidate j's multiplier on the absmax, as f32: (T - j) / (T * (2^(bits-1) - 0.5)), T 32 at 4
 * bits ((32 - j) / 240: absmax down to 17/32 of it) and 128 at 6 ((128 - j) / 4032: down to
 * 113/128). Sixty-four levels want little clipping: on Gaussian and Laplace heads of 256 the best
 * candidate is within the first eight (T 64 loses 0.5% and T 32 1.8% of the error to T 128). */
static inline float rad_kvr_cand(int bits, int j) {
    return bits == 6 ? (float)(128 - j) / 4032.0f : (float)(32 - j) / 240.0f;
}
/* The scale's ceiling: the top level, (2^(bits-1) - 0.5) times it, must stay an f16 (8192 * 7.5,
 * 2048 * 31.5). */
static inline float rad_kvr_smax(int bits) { return bits == 6 ? 2048.0f : 8192.0f; }
/* A candidate scale, rounded to f16 and clamped. */
static inline uint16_t rad_kvr_scale_of(float amax, int bits, int j) {
    float s = amax * rad_kvr_cand(bits, j);
    if (s > rad_kvr_smax(bits)) s = rad_kvr_smax(bits);
    return rad_f32_to_f16(s);
}
/* y's code against a scale (as f32) and its reciprocal. */
static inline int rad_kvr_code_of(float y, float s, float inv, int bits) {
    if (!(s > 0.0f)) return 0;
    float c = floorf(y * inv);
    if (!(c == c)) return 0;
    if (c < (float)rad_kvr_cmin(bits)) c = (float)rad_kvr_cmin(bits);
    if (c > (float)rad_kvr_cmax(bits)) c = (float)rad_kvr_cmax(bits);
    return (int)c;
}
static inline float rad_kvr_level(int c, float s) { return ((float)c + 0.5f) * s; }

/* Element d's place in a high-pair plane: byte 4 (d / 16) + (d % 8) / 2, bit 4 ((d / 8) % 2) +
 * 2 (d % 2) -- a dword a sixteen-element chunk, libr4d's k6_v4 high-bit word, so a lane holding
 * eight contiguous elements widens them with one mask and shift (r4d_dt16.h). */
static inline int rad_kvr_hi_byte(int d) { return 4 * (d >> 4) + ((d & 7) >> 1); }
static inline int rad_kvr_hi_shift(int d) { return 4 * ((d >> 3) & 1) + 2 * (d & 1); }

/* Element d's code from a half's planes: `lo` its nibbles, `hi` its high pairs (6 bits only). */
static inline int rad_kvr_code_at(const uint8_t* lo, const uint8_t* hi, int bits, int d) {
    int u = (lo[d >> 1] >> ((d & 1) * 4)) & 15;
    if (bits == 6) {
        u |= ((hi[rad_kvr_hi_byte(d)] >> rad_kvr_hi_shift(d)) & 3) << 4;
        return u >= 32 ? u - 64 : u;
    }
    return u >= 8 ? u - 16 : u;
}

/* Quantise a rotated head y[0..n): n/2 nibble bytes at `lo`, at 6 bits n/4 high-pair bytes at `hi`
 * (unused at 4, may be null), the f16 scale returned. */
static inline uint16_t rad_kvr_quant(const float* y, int n, int bits, uint8_t* lo, uint8_t* hi) {
    const int vpl = n / RAD_KV_I4R_LANES;
    float am = 0.0f;
    for (int i = 0; i < n; ++i) am = fmaxf(am, fabsf(y[i]));
    uint16_t best = 0;
    float berr = 0.0f;
    for (int j = 0; j < RAD_KV_I4R_CANDS; ++j) {
        const uint16_t sh = rad_kvr_scale_of(am, bits, j);
        const float s = rad_f16_to_f32(sh), inv = s > 0.0f ? 1.0f / s : 0.0f;
        float lane[RAD_KV_I4R_LANES];
        for (int l = 0; l < RAD_KV_I4R_LANES; ++l) {
            float e = 0.0f;
            for (int k = 0; k < vpl; ++k) {
                const float x = y[l * vpl + k];
                const float d = s > 0.0f
                    ? fmaf((float)rad_kvr_code_of(x, s, inv, bits) + 0.5f, s, -x) : -x;
                e = fmaf(d, d, e);
            }
            lane[l] = e;
        }
        for (int m = 1; m < RAD_KV_I4R_LANES; m <<= 1) {
            float nx[RAD_KV_I4R_LANES];
            for (int l = 0; l < RAD_KV_I4R_LANES; ++l) nx[l] = lane[l] + lane[l ^ m];
            memcpy(lane, nx, sizeof lane);
        }
        if (j == 0 || lane[0] < berr) { berr = lane[0]; best = sh; }
    }
    const float s = rad_f16_to_f32(best), inv = s > 0.0f ? 1.0f / s : 0.0f;
    if (bits == 6) memset(hi, 0, (size_t)n / 4);
    for (int i = 0; i < n; i += 2) {
        const int c0 = rad_kvr_code_of(y[i], s, inv, bits), c1 = rad_kvr_code_of(y[i + 1], s, inv, bits);
        lo[i >> 1] = (uint8_t)(((unsigned)c0 & 15u) | (((unsigned)c1 & 15u) << 4));
        if (bits == 6) {
            hi[rad_kvr_hi_byte(i)]     |= (uint8_t)((((unsigned)c0 >> 4) & 3u) << rad_kvr_hi_shift(i));
            hi[rad_kvr_hi_byte(i + 1)] |= (uint8_t)((((unsigned)c1 >> 4) & 3u) << rad_kvr_hi_shift(i + 1));
        }
    }
    return best;
}

/* One head of K (half 0) or V (half 1) into its token's row `row` (rad_kvr_row_bytes): x is the
 * head in the model's basis, rotated first when `rot` is set. Touches only that half's bytes. */
static inline void rad_kvr_put_rot(uint8_t* row, int n, int bits, int half, const float* x, int rot) {
    float y[RAD_KV_I4R_MAX_HD];
    memcpy(y, x, (size_t)n * sizeof(float));
    if (rot) rad_kv_i4r_fwd(y, n);
    const uint16_t sh = rad_kvr_quant(y, n, bits, row + rad_kvr_lo_off(n, half),
                                      bits == 6 ? row + rad_kvr_hi_off(n, half) : (uint8_t*)0);
    memcpy(row + rad_kvr_scale_off(n, bits, half), &sh, 2);
}
/* ... rotated as the process's setting says (rad_kv_i4r_rot_mask). */
static inline void rad_kvr_put(uint8_t* row, int n, int bits, int half, const float* x) {
    rad_kvr_put_rot(row, n, bits, half, x, (rad_kv_i4r_rot_mask() >> half) & 1);
}
/* The scale of K (half 0) or V (half 1) in a row. */
static inline float rad_kvr_scale(const uint8_t* row, int n, int bits, int half) {
    uint16_t h;
    memcpy(&h, row + rad_kvr_scale_off(n, bits, half), 2);
    return rad_f16_to_f32(h);
}
/* Element d's code of K (half 0) or V (half 1) in a row. */
static inline int rad_kvr_code(const uint8_t* row, int n, int bits, int half, int d) {
    return rad_kvr_code_at(row + rad_kvr_lo_off(n, half),
                           bits == 6 ? row + rad_kvr_hi_off(n, half) : (const uint8_t*)0, bits, d);
}
/* A row's K or V in the rotated basis: y[d] = (c + 0.5) * scale. */
static inline void rad_kvr_get_rot(const uint8_t* row, int n, int bits, int half, float* y) {
    const float s = rad_kvr_scale(row, n, bits, half);
    for (int d = 0; d < n; ++d) y[d] = rad_kvr_level(rad_kvr_code(row, n, bits, half, d), s);
}
/* ... and in the model's basis (un-rotated where `rot` says it was stored rotated). */
static inline void rad_kvr_get_mode(const uint8_t* row, int n, int bits, int half, float* x, int rot) {
    rad_kvr_get_rot(row, n, bits, half, x);
    if (rot) rad_kv_i4r_inv(x, n);
}
static inline void rad_kvr_get(const uint8_t* row, int n, int bits, int half, float* x) {
    rad_kvr_get_mode(row, n, bits, half, x, (rad_kv_i4r_rot_mask() >> half) & 1);
}

/* ---- the 4-bit forms (i4r) ------------------------------------------------------------------ */
static inline float rad_kv_i4r_cand(int j) { return rad_kvr_cand(4, j); }
static inline uint16_t rad_kv_i4r_scale_of(float amax, int j) { return rad_kvr_scale_of(amax, 4, j); }
static inline int rad_kv_i4r_code_of(float y, float s, float inv) { return rad_kvr_code_of(y, s, inv, 4); }
static inline float rad_kv_i4r_level(int c, float s) { return rad_kvr_level(c, s); }
/* Quantise a rotated head y[0..n): n/2 code bytes at `codes`, the f16 scale returned. */
static inline uint16_t rad_kv_i4r_quant(const float* y, int n, uint8_t* codes) {
    return rad_kvr_quant(y, n, 4, codes, (uint8_t*)0);
}
/* Element d's code (two's complement nibble) from a code plane. */
static inline int rad_kv_i4r_code(const uint8_t* codes, int d) {
    return rad_kvr_code_at(codes, (const uint8_t*)0, 4, d);
}
static inline void rad_kv_i4r_put_rot(uint8_t* row, int n, int half, const float* x, int rot) {
    rad_kvr_put_rot(row, n, 4, half, x, rot);
}
static inline void rad_kv_i4r_put(uint8_t* row, int n, int half, const float* x) {
    rad_kvr_put(row, n, 4, half, x);
}
static inline float rad_kv_i4r_scale(const uint8_t* row, int n, int half) {
    return rad_kvr_scale(row, n, 4, half);
}
static inline void rad_kv_i4r_get_rot(const uint8_t* row, int n, int half, float* y) {
    rad_kvr_get_rot(row, n, 4, half, y);
}
static inline void rad_kv_i4r_get_mode(const uint8_t* row, int n, int half, float* x, int rot) {
    rad_kvr_get_mode(row, n, 4, half, x, rot);
}
static inline void rad_kv_i4r_get(const uint8_t* row, int n, int half, float* x) {
    rad_kvr_get(row, n, 4, half, x);
}

#ifdef __cplusplus
}
#endif
#endif /* RAD_KV_I4R_H */
