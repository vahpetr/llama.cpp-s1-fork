/* rad_host_common.h -- shared host-plugin helpers for libavx and libref.
 *
 * Both host plugins link only abi/, so keeping the genuinely identical scalar, addressing, packed
 * code, parameter, integer-access and scale-grid helpers here guarantees one definition across
 * both CPU libraries. Every helper is `static inline` in a header so each translation unit
 * compiles it with its own flags (libref with -ffp-contract=off, libavx per ISA level).
 */
#ifndef RAD_HOST_COMMON_H
#define RAD_HOST_COMMON_H

#include "rad_abi.h"
#include "rad_plugin.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace rad_host {

/* ================================================================== scalar transcendentals
 * Evaluated in double and rounded once to float. glibc's float routines differ between releases
 * (2.41 made log1pf, tanhf and erff correctly rounded), whereas the double routines are stable,
 * so the rounded float agrees across hosts. */
static inline float exp(float x)   { return (float)std::exp((double)x); }
static inline float log(float x)   { return (float)std::log((double)x); }
static inline float log1p(float x) { return (float)std::log1p((double)x); }
static inline float tanh(float x)  { return (float)std::tanh((double)x); }
static inline float erf(float x)   { return (float)std::erf((double)x); }
static inline float sin(float x)   { return (float)std::sin((double)x); }
static inline float cos(float x)   { return (float)std::cos((double)x); }
static inline float pow(float b, float e) { return (float)std::pow((double)b, (double)e); }

/* ================================================================== tensor addressing */

static inline int64_t numel(const RadTensor* t) {
    if (!t || !t->data || t->rank == 0) return 0;
    int64_t n = 1;
    for (uint32_t i = 0; i < t->rank; ++i) n *= t->shape[i];
    return n;
}

static inline int64_t laststride(const RadTensor* t) {
    return t->rank ? t->stride[t->rank - 1] : 1;
}

/* Element offset of the `lin`-th element in row-major logical order. */
static inline int64_t offlin(const RadTensor* t, int64_t lin) {
    if (t->rank == 0) return lin;
    int64_t acc = 1;
    bool c = true;
    for (int i = (int)t->rank - 1; i >= 0; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) { c = false; break; }
        acc *= t->shape[i];
    }
    if (c) return lin;
    int64_t off = 0;
    for (int i = (int)t->rank - 1; i >= 0; --i) {
        int64_t s = t->shape[i];
        if (s <= 0) return 0;
        off += (lin % s) * t->stride[i];
        lin /= s;
    }
    return off;
}

/* Element offset of logical row `r` read as [rows, cols], cols being the last dimension. */
static inline int64_t rowoff(const RadTensor* t, int64_t r, int64_t cols) {
    if (t->rank >= 2 && t->shape[t->rank - 1] == cols) {
        int64_t off = 0;
        for (int i = (int)t->rank - 2; i >= 0; --i) {
            int64_t s = t->shape[i];
            if (s <= 0) return 0;
            off += (r % s) * t->stride[i];
            r /= s;
        }
        return off;
    }
    return r * cols;
}

static inline int64_t rows_of(const RadTensor* t, int64_t n) { return n > 0 ? numel(t) / n : 0; }

/* The pitch in elements of the rows of an operand read as [rows, n] that rowoff would place as if
 * dense: one whose last axis is not n. The leading axis's stride where the trailing axes hold one
 * dense row of n (a per-head [T, heads, head_dim] buffer read whole as [T, heads * head_dim], or a
 * row slice of one), n where the operand is dense, -1 where no single pitch describes its rows (a
 * column slice of such a buffer). 0 where rowoff places the rows itself: rank 1, or the last axis
 * n. A row's elements are then laststride apart, as rowoff's are. The operands libr4d's and
 * libgeneric's row kernels take (r4d_rows_pitch, gen_rows_pitch). */
static inline int64_t rows_pitch(const RadTensor* t, int64_t n) {
    if (!t || n <= 0 || t->rank < 2 || t->shape[t->rank - 1] == n) return 0;
    if (t->stride[t->rank - 1] != 1) return -1;
    int64_t acc = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return -1;
        acc *= t->shape[i];
    }
    if (acc == n) return t->stride[0];
    return t->shape[0] == 1 || t->stride[0] == acc ? n : -1;
}

/* The operand's row count, with the ranged parameter as a ceiling. */
static inline int64_t band_rows(int64_t from_operand, int64_t band) {
    if (from_operand <= 0) return 0;
    return (band > 0 && from_operand > band) ? 0 : from_operand;
}

/* Block size implied by a scale grid of `blocks` pieces over `ext` elements: the power of two
 * whose ceiling division gives `blocks`, or the smallest block giving `blocks` pieces. */
static inline int64_t grid_block(int64_t ext, int64_t blocks) {
    if (ext <= 0) return 1;
    if (blocks <= 1) return ext;
    const int64_t lo = (ext + blocks - 1) / blocks;
    int64_t b = 1;
    while (b < lo) b <<= 1;
    return (ext + b - 1) / b == blocks ? b : lo;
}

/* Row stride of a tensor read as [rows, cols], folding trailing dimensions until they span cols. */
static inline int64_t row_stride(const RadTensor* t, int64_t cols) {
    if (!t || t->rank < 2) return cols;
    int64_t span = 1;
    for (int i = (int)t->rank - 1; i >= 0; --i) {
        span *= t->shape[i];
        if (span == cols) return (i > 0) ? t->stride[i - 1] : cols;
        if (span > cols) break;
    }
    return t->stride[t->rank - 2];
}

/* Expert e of a RAD_OPD_WTAB operand (pointer table marked by stride[0] == 0, or stacked rank-3
 * tensor). Returns entry e as a rank-(rank-1) tensor, or a null-data tensor on mismatch. */
static inline RadTensor expert_entry(const RadTensor* w, int64_t e) {
    RadTensor t{};
    if (!w || !w->data || w->rank < 2 || e < 0 || e >= w->shape[0]) return t;
    t.dtype = w->dtype;
    t.rank  = w->rank - 1;
    for (uint32_t d = 0; d + 1 < w->rank; ++d) {
        t.shape[d]  = w->shape[d + 1];
        t.stride[d] = w->stride[d + 1];
    }
    if (w->stride[0] == 0) {
        void* const* tab = (void* const*)w->data;
        t.data = tab[e];
    } else {
        const int64_t bits = rad_dtype_bits(w->dtype);
        const int64_t nbits = bits * w->stride[0] * e;
        if (bits <= 0 || (nbits & 7)) return t;
        t.data = (void*)((const char*)w->data + (nbits >> 3));
    }
    return t;
}

/* ================================================================== packed code helpers */

/* OCP MXFP4 element (e2m1): sign in bit 3, exponent in 2:1, mantissa in bit 0. */
static inline float mxfp4_elem_to_f32(uint8_t nib) {
    static const float kMag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    const float v = kMag[nib & 0x7u];
    return (nib & 0x8u) ? -v : v;
}

static inline float w4_code(const void* p, int64_t i) {
    const uint8_t b = ((const uint8_t*)p)[i >> 1];
    const uint8_t n = (i & 1) ? (uint8_t)(b >> 4) : (uint8_t)(b & 0xf);
    return (float)((int)(n ^ 0x8u) - 8);
}

static inline float w2_code(const void* p, int64_t i) {
    const uint8_t b = ((const uint8_t*)p)[i >> 2];
    const uint8_t c = (uint8_t)((b >> (2 * (i & 3))) & 0x3u);
    return (float)((int)(c ^ 0x2u) - 2);
}

static inline float mxfp4_code(const void* p, int64_t i) {
    const uint8_t b = ((const uint8_t*)p)[i >> 1];
    return mxfp4_elem_to_f32((i & 1) ? (uint8_t)(b >> 4) : (uint8_t)(b & 0xf));
}

/* Store a packed code's low `bits` into element `i` of a bit stream, lowest bits first. The
 * atomics touch only this element's bits, so rows written by different threads may share a byte. */
static inline void st_packed(void* p, int64_t i, int bits, unsigned c) {
    const int per = 8 / bits;
    uint8_t* b = (uint8_t*)p + i / per;
    const int sh = (int)(i % per) * bits;
    const uint8_t mask = (uint8_t)(((1u << bits) - 1u) << sh);
    __atomic_fetch_and(b, (uint8_t)~mask, __ATOMIC_RELAXED);
    __atomic_fetch_or(b, (uint8_t)((c << sh) & mask), __ATOMIC_RELAXED);
}

/* The e2m1 code nearest `v` (ties to the even code), saturating at 6; NaN is +0. */
static inline unsigned e2m1_code(float v) {
    static const float kMag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    if (v != v) return 0u;
    const unsigned sign = std::signbit(v) ? 8u : 0u;
    const float a = std::fabs(v);
    unsigned best = 0;
    for (unsigned c = 1; c < 8; ++c) {
        const float d = std::fabs(kMag[c] - a), db = std::fabs(kMag[best] - a);
        if (d < db || (d == db && (c & 1u) == 0u)) best = c;
    }
    return sign | best;
}

/* quant_act_i8's step order: bits 2 and 3 of column c swapped. Self-inverse. */
static inline int64_t i8_step_pos(int64_t c) {
    return (c & ~(int64_t)12) | ((c & 4) << 1) | ((c & 8) >> 1);
}

/* The gemm_nt_q dtypes whose activation uses quant_act_i8's step order. */
static inline bool i8_steps_dtype(const char* dt) {
    static const char* const kDtypes[] = { "w4a8", "w4a8_asym", "w8a8", "w2a8" };
    for (const char* d : kDtypes)
        if (dt && std::strcmp(dt, d) == 0) return true;
    return false;
}

/* ================================================================== lax parameter readers
 * Accept a RANGE or a string spelling of an integer, since a tool or test may call a launch
 * directly with no declare to enforce the type. */
static inline const RadParam* p_find(const RadArgs* a, const char* k) {
    return a ? rad_param_find(a->p, a->n_p, k) : nullptr;
}

static inline long long p_int(const RadArgs* a, const char* k, long long dflt) {
    const RadParam* p = p_find(a, k);
    if (!p) return dflt;
    if (p->kind == RAD_P_INT)   return p->ival;
    if (p->kind == RAD_P_RANGE) return p->ihi;
    if (p->kind == RAD_P_STR && p->sval) return std::strtoll(p->sval, nullptr, 10);
    return dflt;
}

static inline const char* p_str(const RadArgs* a, const char* k, const char* dflt) {
    const RadParam* p = p_find(a, k);
    if (!p) return dflt;
    if (p->kind == RAD_P_STR && p->sval) return p->sval;
    return dflt;
}

static inline float p_f32(const RadArgs* a, const char* k, float dflt) {
    const RadParam* p = p_find(a, k);
    if (!p) return dflt;
    if (p->kind == RAD_P_F64)   return (float)p->dval;
    if (p->kind == RAD_P_STR && p->sval) return (float)std::strtod(p->sval, nullptr);
    if (p->kind == RAD_P_INT)   return (float)p->ival;
    if (p->kind == RAD_P_RANGE) return (float)p->ihi;
    return dflt;
}

/* An enumerated parameter spelled as a name or integer; an unknown name returns -1. */
static inline int p_enum(const RadArgs* a, const char* k, const char* const* names, int n,
                         int dflt) {
    const RadParam* p = p_find(a, k);
    if (!p) return dflt;
    if (p->kind == RAD_P_STR && p->sval) {
        for (int i = 0; i < n; ++i)
            if (names[i] && std::strcmp(names[i], p->sval) == 0) return i;
        return -1;
    }
    if (p->kind == RAD_P_INT) return (int)p->ival;
    return dflt;
}

/* ================================================================== integer element access */

static inline int64_t ld_int(uint32_t dt, const void* p, int64_t i) {
    switch (dt) {
        case RAD_I32:  return (int64_t)((const int32_t*)p)[i];
        case RAD_U32:  return (int64_t)((const uint32_t*)p)[i];
        case RAD_I64:  return ((const int64_t*)p)[i];
        case RAD_I16:  return (int64_t)((const int16_t*)p)[i];
        case RAD_I8:   return (int64_t)((const int8_t*)p)[i];
        case RAD_U8:   return (int64_t)((const uint8_t*)p)[i];
        case RAD_BOOL: return ((const uint8_t*)p)[i] ? 1 : 0;
        case RAD_F32:  return (int64_t)((const float*)p)[i];
        default:       return 0;
    }
}

static inline void st_int(uint32_t dt, void* p, int64_t i, int64_t v) {
    switch (dt) {
        case RAD_I32: ((int32_t*)p)[i] = (int32_t)v; break;
        case RAD_U32: ((uint32_t*)p)[i] = (uint32_t)v; break;
        case RAD_I64: ((int64_t*)p)[i] = v; break;
        case RAD_I16: ((int16_t*)p)[i] = (int16_t)v; break;
        case RAD_I8:  ((int8_t*)p)[i]  = (int8_t)v; break;
        case RAD_U8:  ((uint8_t*)p)[i] = (uint8_t)v; break;
        default:      rad_store_f32(p, dt, i, (float)v); break;
    }
}

/* ================================================================== scale grid metadata builder */

template <class ScalesT>
static inline ScalesT make_scales(const RadTensor* s, int64_t rows, int64_t K, bool mxfp4_weight) {
    ScalesT q{};
    q.rblk = 1;
    if (!s || !s->data || rows <= 0 || numel(s) <= 0) {
        q.p = nullptr; q.group = K; q.dt = RAD_F32; return q;
    }
    q.p  = s->data;
    q.dt = s->dtype;
    int64_t groups = 0;
    if (s->rank >= 2) {
        const int64_t srows = s->shape[s->rank - 2];
        q.rblk = srows >= rows ? 1 : grid_block(rows, srows);
        groups = s->shape[s->rank - 1];
        q.rs   = s->stride[s->rank - 2];
        q.cs   = s->stride[s->rank - 1];
    } else {
        const int64_t nel = numel(s);
        if (nel >= rows) {
            groups = nel / rows;
            q.rs   = groups;
        } else {
            groups = 1;
            q.rblk = grid_block(rows, nel);
            q.rs   = 1;
        }
        q.cs = 1;
    }
    q.group = grid_block(K, groups);
    q.e8m0  = mxfp4_weight && (s->dtype == RAD_U8);
    return q;
}

}  /* namespace rad_host */

#endif /* RAD_HOST_COMMON_H */
