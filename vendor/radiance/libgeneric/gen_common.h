/* gen_common.h -- hardware-neutral HIP device + argument helpers for libgeneric. */
#ifndef GEN_COMMON_H
#define GEN_COMMON_H

#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <tuple>

#include "rad_abi.h"
#include "rad_plugin.h"

using gen_u16 = uint16_t;

#define GEN_W4_GROUP 128
#ifndef GEN_I8_GROUP
#define GEN_I8_GROUP 128
#endif
#define GEN_NTILE    16

/* Streamed KV store claim (banked QFN cd7ecdb3): when writing a block's first row and the block
 * is not resident yet, claim its own identity slot if free or already holding it (kv_resolve step 4
 * rule). Idempotent across threads; a slot held by another block is left alone for kv_resolve. */
__device__ __forceinline__ bool gen_kv_stream_first(const int32_t* __restrict__ slot,
                                                    uint32_t tok, int32_t s, uint32_t off) {
    return off == 0u || (tok >= off && slot[tok - off] == s - (int32_t)off);
}

__device__ __forceinline__ int32_t gen_kv_stream_claim(int32_t* __restrict__ res,
                                                       int32_t* __restrict__ slot_block,
                                                       uint32_t blk, uint32_t slots, int32_t rs,
                                                       bool first) {
    if (!slot_block || !first || (rs >= 0 && (uint32_t)rs < slots) || blk >= slots) return rs;
    const int32_t own = atomicCAS(&slot_block[blk], -1, (int32_t)blk);
    if (own != -1 && own != (int32_t)blk) return rs;
    const int32_t r = atomicCAS(&res[blk], -1, (int32_t)blk);
    if (r == -1 || r == (int32_t)blk) return (int32_t)blk;
    if (own == -1) atomicCAS(&slot_block[blk], (int32_t)blk, -1);
    return r;
}

struct GenSpecDraw {
    uint32_t tok;
    uint32_t tok_excl;
    float    p_query;
};

__device__ __forceinline__ float gen_bf2f(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}
__device__ __forceinline__ float bf2f(uint16_t b) { return gen_bf2f(b); }
__device__ __forceinline__ float bf16_to_f32(uint16_t b) { return gen_bf2f(b); }

__device__ __forceinline__ uint16_t gen_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16(float f) { return gen_f2bf(f); }

__device__ __forceinline__ uint32_t bf16_hi_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    return u + 0x7fffu + ((u >> 16) & 1u);
}
__device__ __forceinline__ uint32_t bf16_hi_rne_nan(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t r = u + 0x7fffu + ((u >> 16) & 1u), q = u | 0x400000u;
    return f != f ? q : r;
}
__device__ __forceinline__ uint32_t bf16_pack_hi(uint32_t lo, uint32_t hi) {
    return __builtin_amdgcn_perm(hi, lo, 0x07060302u);
}
__device__ __forceinline__ uint32_t bf16x2_rne(float lo, float hi) {
    return bf16_pack_hi(bf16_hi_rne(lo), bf16_hi_rne(hi));
}
__device__ __forceinline__ uint32_t bf16x2_rne_nan(float lo, float hi) {
    return bf16_pack_hi(bf16_hi_rne_nan(lo), bf16_hi_rne_nan(hi));
}
__device__ __forceinline__ float bf16w_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16w_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

typedef __attribute__((address_space(1))) const uint16_t* gen_gu16;
__device__ __forceinline__ uint32_t ldg_u16(const uint16_t* p) { return *(gen_gu16)p; }

/* 32-lane sub-warp reductions; work on both wave32 (RDNA) and wave64 (CDNA). */
__device__ __forceinline__ float gen_wave_sum32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float gen_wave_max32(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

template <int WIDTH>
__device__ __forceinline__ float gen_xor_sum32(float v) {
    if constexpr (WIDTH >= 2)  v += __shfl_xor(v, 1, 32);
    if constexpr (WIDTH >= 4)  v += __shfl_xor(v, 2, 32);
    if constexpr (WIDTH >= 8)  v += __shfl_xor(v, 4, 32);
    if constexpr (WIDTH >= 16) v += __shfl_xor(v, 8, 32);
    if constexpr (WIDTH >= 32) v += __shfl_xor(v, 16, 32);
    return v;
}

template <int N>
__device__ __forceinline__ unsigned long long gen_xor_lane_u64(unsigned long long v) {
    const uint32_t lo = (uint32_t)__shfl_xor((int)(uint32_t)v, N, 32);
    const uint32_t hi = (uint32_t)__shfl_xor((int)(uint32_t)(v >> 32), N, 32);
    return ((unsigned long long)hi << 32) | lo;
}

__device__ __forceinline__ uint32_t gen_wave_prefix_u32(uint32_t x, int lane) {
    uint32_t v;
    v = (uint32_t)__shfl_up((int)x, 1, 32);  if (lane >= 1)  x += v;
    v = (uint32_t)__shfl_up((int)x, 2, 32);  if (lane >= 2)  x += v;
    v = (uint32_t)__shfl_up((int)x, 4, 32);  if (lane >= 4)  x += v;
    v = (uint32_t)__shfl_up((int)x, 8, 32);  if (lane >= 8)  x += v;
    v = (uint32_t)__shfl_up((int)x, 16, 32); if (lane >= 16) x += v;
    return x;
}

__device__ __forceinline__ uint32_t gen_wave_suffix_u32(uint32_t x, int lane) {
    uint32_t v;
    v = (uint32_t)__shfl_down((int)x, 1, 32);  if (lane + 1 < 32)  x += v;
    v = (uint32_t)__shfl_down((int)x, 2, 32);  if (lane + 2 < 32)  x += v;
    v = (uint32_t)__shfl_down((int)x, 4, 32);  if (lane + 4 < 32)  x += v;
    v = (uint32_t)__shfl_down((int)x, 8, 32);  if (lane + 8 < 32)  x += v;
    v = (uint32_t)__shfl_down((int)x, 16, 32); if (lane + 16 < 32) x += v;
    return x;
}

__host__ __device__ __forceinline__ int gen_act_threads(int M, int K) {
    if (M <= 32) return 1024;
    const int lim = K >= 8192 ? (1 << 24) : (K >= 4096 ? 120 : 72);
    return M <= lim ? 512 : 256;
}

constexpr uint32_t kGenSumLanes = 256;

template <typename T, typename F>
__device__ __forceinline__ float gen_lanes_sumsq(const T* row, uint32_t n, F f) {
    float ss = 0.0f;
    if (threadIdx.x >= kGenSumLanes) return ss;
    uint32_t i = threadIdx.x;
    for (; i + 7 * kGenSumLanes < n; i += 8 * kGenSumLanes) {
        float v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = f(row[i + k * kGenSumLanes]);
#pragma unroll
        for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
    }
    for (; i < n; i += kGenSumLanes) { const float v = f(row[i]); ss += v * v; }
    return ss;
}

constexpr uint32_t kGenCliffWaves  = 2048;
constexpr uint32_t kGenCliffWindow = 32;
__host__ __device__ __forceinline__ uint32_t gen_cliff_rows(uint32_t rows, uint32_t per_row,
                                                            uint32_t waves) {
    if ((uint64_t)per_row * waves % kGenCliffWaves == 0) return rows;
    uint32_t r = rows;
    for (int i = 0; i < 64; ++i, ++r) {
        const uint64_t w = (uint64_t)r * per_row * waves % kGenCliffWaves;
        if (w != 0 && w <= kGenCliffWaves - kGenCliffWindow) return r;
    }
    return rows;
}

__device__ __forceinline__ uint32_t gen_q8_pack4_i8(float a, float b, float c, float d, float inv) {
    const int ia = (int)rintf(fminf(fmaxf(a * inv, -127.0f), 127.0f));
    const int ib = (int)rintf(fminf(fmaxf(b * inv, -127.0f), 127.0f));
    const int ic = (int)rintf(fminf(fmaxf(c * inv, -127.0f), 127.0f));
    const int id = (int)rintf(fminf(fmaxf(d * inv, -127.0f), 127.0f));
    return ((uint32_t)ia & 0xFFu) | (((uint32_t)ib & 0xFFu) << 8) |
           (((uint32_t)ic & 0xFFu) << 16) | (((uint32_t)id & 0xFFu) << 24);
}

/* Portable software f32 -> E4M3-fn (matches abi/rad_plugin.h rad_f32_to_fp8e4m3: RTNE in normal
 * and subnormal branches, saturating at +-448, NaN -> 0x7f). Works identically on gfx9/11/12. */
__device__ __forceinline__ uint32_t gen_f32_to_e4m3(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    const uint32_t s = (u >> 24) & 0x80u;
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return s | 0x7fu;
    if (a >= 0x43e00000u) return s | 0x7eu;
    const int e = (int)(a >> 23) - 127;
    uint32_t m = a & 0x7fffffu;
    if (e < -10) return s;
    if (e < -6) {
        const int sh = -6 - e + 20;
        m |= 0x800000u;
        const uint32_t lo = m & ((1u << sh) - 1u);
        uint32_t q = m >> sh;
        const uint32_t half = 1u << (sh - 1);
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return s | q;
    }
    uint32_t q = m >> 20;
    const uint32_t lo = m & 0xfffffu;
    if (lo > 0x80000u || (lo == 0x80000u && (q & 1u))) ++q;
    int ee = e + 7;
    if (q == 0x8u) { q = 0; ++ee; }
    if (ee > 15 || (ee == 15 && q >= 7u)) return s | 0x7eu;
    return s | ((uint32_t)ee << 3) | q;
}

/* Portable software E4M3-fn -> f32 (matches abi/rad_plugin.h rad_fp8e4m3_to_f32 bit for bit,
 * all 256 codes). Branch-free, for cards with no FP8 conversion (Vega 20): a normal code's
 * exponent and mantissa are the f32's shifted into place with the bias moved by 120, a
 * subnormal's value is its mantissa times 2^-9 (exact, so no f32 denormal is ever formed), and
 * 0x7f / 0xff are NaN. */
__device__ __forceinline__ float gen_e4m3_to_f32(uint32_t b) {
    const uint32_t em = b & 0x7fu;
    const float nrm = __uint_as_float((em + (120u << 3)) << 20);
    const float sub = (float)em * 0x1p-9f;
    uint32_t u = __float_as_uint(em < 8u ? sub : nrm);
    u = em == 0x7fu ? 0x7fc00000u : u;
    return __uint_as_float(u | ((b & 0x80u) << 24));
}

__device__ __forceinline__ float gen_bscale(uint32_t b) {
    return __uint_as_float((b & 0xffffu) << 16);
}

static inline int64_t gen_lm_row_bytes(int64_t K) {
    const int64_t used = K + 2 * (K / 128);
    return (used + 15) & ~(int64_t)15;
}

template <bool I8>
__device__ __forceinline__ constexpr float gen_q8_top() {
    return I8 ? 127.0f : 448.0f;
}

template <bool I8>
__device__ __forceinline__ uint32_t gen_q8_pack4(float a, float b, float c, float d, float inv) {
    if constexpr (I8) {
        return gen_q8_pack4_i8(a, b, c, d, inv);
    } else {
        const uint32_t b0 = gen_f32_to_e4m3(fminf(fmaxf(a * inv, -448.0f), 448.0f));
        const uint32_t b1 = gen_f32_to_e4m3(fminf(fmaxf(b * inv, -448.0f), 448.0f));
        const uint32_t b2 = gen_f32_to_e4m3(fminf(fmaxf(c * inv, -448.0f), 448.0f));
        const uint32_t b3 = gen_f32_to_e4m3(fminf(fmaxf(d * inv, -448.0f), 448.0f));
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

template <uint32_t THR>
__device__ __forceinline__ void gen_q8_row_i8g(const uint16_t* row, signed char* __restrict__ q,
                                               float* __restrict__ s, uint32_t n) {
    const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5;
    for (uint32_t kb = wave; kb < n / 128u; kb += THR / 32u) {
        const uint32_t c0 = kb * 128u + lane * 4u;
        float v[4];
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = __uint_as_float((uint32_t)row[c0 + j] << 16);
            m = fmaxf(m, fabsf(v[j]));
        }
        m = gen_wave_max32(m);
        float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
        float inv = 0.0f;
        if (!(sc > 0.0f) || !isfinite(sc)) { sc = 1.0f; inv = 0.0f; }
        else { inv = 1.0f / sc; }
        if (lane == 0) s[kb] = sc;
        *(uint32_t*)(q + c0) = gen_q8_pack4_i8(v[0], v[1], v[2], v[3], inv);
    }
}

static inline int gen_refused(int code, const char*, int) { return code; }
#define GEN_NO(code) gen_refused((code), __FILE__, __LINE__)

static inline int gen_raw_status(int rc, const char* file, int line) {
    if (rc == 0) return RAD_OK;
    return gen_refused(rc < 0 ? RAD_E_SHAPE : RAD_E_DEVICE, file, line);
}
#define GEN_RAW(rc) gen_raw_status((rc), __FILE__, __LINE__)

static inline int gen_dt(const RadTensor* t, uint32_t want) {
    if (!t) return RAD_OK;
    return t->dtype == want ? RAD_OK : RAD_E_DTYPE;
}
#define GEN_DT(t, want) \
    do { const int _d = gen_dt((t), (want)); if (_d != RAD_OK) return GEN_NO(_d); } while (0)

static inline const RadTensor* gen_opt(const RadArgs* a, int i) {
    if (!a || !a->t || i < 0 || i >= a->n_t || !a->t[i].data) return nullptr;
    return &a->t[i];
}

static inline int gen_geti(const RadArgs* a, const char* k, long long* out) {
    if (!a || !k || !out) return 0;
    const RadParam* p = rad_param_find(a->p, a->n_p, k);
    if (!p || p->kind != RAD_P_INT) return 0;
    *out = p->ival;
    return 1;
}

static inline long long gen_geti_or(const RadArgs* a, const char* k, long long dflt) {
    return a ? rad_param_geti(a->p, a->n_p, k, dflt) : dflt;
}

static inline const char* gen_gets(const RadArgs* a, const char* k) {
    return a ? rad_param_gets(a->p, a->n_p, k, nullptr) : nullptr;
}

static inline double gen_getf(const RadArgs* a, const char* k, double dflt) {
    if (!a || !k) return dflt;
    for (int i = 0; i < a->n_p; ++i) {
        if (!a->p[i].key || strcmp(a->p[i].key, k) != 0) continue;
        if (a->p[i].kind == RAD_P_F64) return a->p[i].dval;
        if (a->p[i].kind == RAD_P_INT) return (double)a->p[i].ival;
        if (a->p[i].kind == RAD_P_STR && a->p[i].sval && a->p[i].sval[0]) {
            char* end = nullptr;
            const double v = strtod(a->p[i].sval, &end);
            return (end && end != a->p[i].sval) ? v : dflt;
        }
        return dflt;
    }
    return dflt;
}

static inline int gen_act_code(const RadArgs* a, const char* key, const char* alt, int dflt) {
    if (const char* s = gen_gets(a, key)) {
        if (!strcmp(s, "silu") || !strcmp(s, "swish")) return 0;
        if (!strcmp(s, "sigmoid")) return 1;
        return -1;
    }
    if (alt && a) {
        const RadParam* p = rad_param_find(a->p, a->n_p, alt);
        if (p && p->kind == RAD_P_INT) return (p->ival == 0 || p->ival == 1) ? (int)p->ival : -1;
    }
    return dflt;
}

#define GEN_TRY(tag, call)                                                                         \
    do {                                                                                           \
        try { (call); } catch (const std::exception&) { return GEN_NO(RAD_E_SHAPE); }              \
        const hipError_t _e = hipGetLastError();                                                   \
        if (_e != hipSuccess) return GEN_NO(RAD_E_DEVICE);                                         \
    } while (0)

static inline long long gen_numel(const RadTensor* t) {
    return t ? rad_tensor_numel(t) : 0;
}

static inline int gen_contig(const RadTensor* t) {
    return t ? rad_tensor_is_contiguous(t) : 0;
}

static inline int gen_aligned(const void* p, unsigned bytes) {
    return ((uintptr_t)p & (uintptr_t)(bytes - 1u)) == 0;
}

static inline const void* gen_p(const RadTensor* t)  { return t ? t->data : nullptr; }
static inline void*       gen_wp(const RadTensor* t) { return t ? t->data : nullptr; }
static inline long gen_addr(const RadTensor* t) { return t ? (long)(uintptr_t)t->data : 0L; }

static inline int gen_rows_of(const RadTensor* t, long long* rows, long long* width) {
    if (!t || t->rank < 1) return RAD_E_SHAPE;
    const long long k = t->shape[t->rank - 1];
    long long m = 1;
    for (uint32_t d = 0; d + 1 < t->rank; ++d) m *= t->shape[d];
    if (m <= 0 || k <= 0) return RAD_E_SHAPE;
    *rows = m;
    *width = k;
    return RAD_OK;
}

static inline int gen_rows_of_n(const RadTensor* t, const RadArgs* a,
                                long long* rows, long long* width) {
    const long long n = gen_geti_or(a, "n", 0);
    if (t && n > 0) {
        long long e = 1;
        for (uint32_t i = 0; i < t->rank; ++i) e *= t->shape[i];
        if (e >= n && e % n == 0) { *width = n; *rows = e / n; return RAD_OK; }
    }
    return gen_rows_of(t, rows, width);
}

static inline long long gen_dim(const RadTensor* t, int i) {
    if (!t || i < 0 || (uint32_t)i >= t->rank) return 0;
    return t->shape[i];
}

static inline long long gen_stride(const RadTensor* t, int i) {
    if (!t || i < 0 || (uint32_t)i >= t->rank) return 0;
    return t->stride[i];
}

static inline long long gen_row_pitch(const RadTensor* t) {
    if (!t || t->rank == 0) return -1;
    if (t->rank == 1) return 1;
    long long acc = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return -1;
        acc *= t->shape[i];
    }
    return t->stride[0];
}

static inline long long gen_rows_pitch(const RadTensor* t, long long n, long long* rows) {
    if (!t || t->rank < 1 || n <= 0) return -1;
    const long long nel = rad_tensor_numel(t);
    if (nel % n) return -1;
    *rows = nel / n;
    if (t->rank == 1) return n;
    if (t->shape[t->rank - 1] == n) {
        if (t->stride[t->rank - 1] != 1) return -1;
        if (t->rank == 2) return t->stride[0];
        /* For rank >= 3, rows are folded over dims [0 .. rank-2]; outer strides must be uniform
         * with respect to the row pitch stride[rank-2]. */
        long long pitch = t->stride[t->rank - 2];
        if (t->shape[t->rank - 2] == 1) {
            /* Find the innermost non-unit outer dim for the row stride. */
            for (int i = (int)t->rank - 3; i >= 0; --i) {
                if (t->shape[i] != 1) { pitch = t->stride[i]; break; }
            }
        }
        long long acc = pitch;
        for (int i = (int)t->rank - 2; i >= 0; --i) {
            if (t->shape[i] != 1 && t->stride[i] != acc) return -1;
            acc *= t->shape[i];
        }
        return pitch;
    }
    if (rad_tensor_is_contiguous(t)) return n;
    long long trail = 1;
    for (int i = 1; i < (int)t->rank; ++i) trail *= t->shape[i];
    return trail == n ? gen_row_pitch(t) : -1;
}

template <class... P, class... A>
inline int gen_emit(RadStream stream, void (*kernel)(P...), dim3 grid, dim3 block,
                    uint32_t shared_bytes, const A&... args) {
    static_assert(sizeof...(P) == sizeof...(A),
                  "a kernel argument list must match the kernel's parameter list");
    const void* func = (const void*)kernel;
    std::tuple<P...> vals(static_cast<P>(args)...);
    void* params[sizeof...(P) + 1];
    std::apply([&](P&... v) {
#if defined(__has_builtin)
#if __has_builtin(__builtin_clear_padding)
        (__builtin_clear_padding(&v), ...);
#endif
#endif
        int i = 0;
        ((params[i++] = (void*)&v), ...);
    }, vals);
    params[sizeof...(P)] = nullptr;
    return hipLaunchKernel(func, grid, block, params, shared_bytes,
                           (hipStream_t)stream) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

#define GEN_KNAME(...) __VA_ARGS__
#ifndef GEN_KLAUNCH
#define GEN_KLAUNCH(kernel, grid, block, stream, ...) kernel<<<grid, block, 0, stream>>>(__VA_ARGS__)
#endif
#ifndef GEN_DYN_LDS
#define GEN_DYN_LDS(type, name) extern __shared__ type name[]
#endif
#ifndef GEN_EMIT
#define GEN_EMIT(stream, kernel, grid, block, lds, ...) \
    gen_emit((stream), (kernel), (grid), (block), (uint32_t)(lds), __VA_ARGS__)
#endif

/* LDS-only workgroup barrier: avoids gfx12 global L0/L1 invalidation on __syncthreads(). */
__device__ __forceinline__ void gen_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

#endif  /* GEN_COMMON_H */
