/* avx_common.h -- helpers every kernel in this plugin needs that the ABI does not provide.
 *
 * rad_plugin.h already has the parameter readers, the absent-operand rule, the row-pitch helper
 * and the narrowing conversions. This header adds three things:
 *
 *   Scratch arena. Every kernel converts rows to f32 before computing (avx_vec.h), so it needs row
 *   scratch. RadArgs::scratch does not fit: it is one buffer sized at declare, while the outer loop
 *   runs under OpenMP with a thread count unknown at declare. A thread_local arena grows to a
 *   high-water mark and is reused, so the hot path does not allocate (libref does the same).
 *
 *   Operand addressing. Every extent comes from a RadTensor, never from a parameter: a ranged
 *   parameter is collapsed to a band, so a loop bounded by `M` would run to the band's upper bound
 *   and walk off the arena (libref/ref_ops.h).
 *
 *   Threading. OpenMP over the outer dimension only, one thread owning whole output rows, no
 *   reduction() clause. Results are bit-identical across thread counts, so two runs of the same
 *   binary agree regardless of machine load and measurements stay comparable.
 */
#ifndef RAD_AVX_COMMON_H
#define RAD_AVX_COMMON_H

#include "rad_abi.h"
#include "rad_host_common.h"
#include "rad_plugin.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>

/* Scalar transcendentals as libref evaluates them: in double, rounded once to float (abi/rad_host_common.h). */
static inline float sc_exp(float x)   { return rad_host::exp(x); }
static inline float sc_log(float x)   { return rad_host::log(x); }
static inline float sc_log1p(float x) { return rad_host::log1p(x); }
static inline float sc_tanh(float x)  { return rad_host::tanh(x); }
static inline float sc_erf(float x)   { return rad_host::erf(x); }
static inline float sc_sin(float x)   { return rad_host::sin(x); }
static inline float sc_cos(float x)   { return rad_host::cos(x); }
static inline float sc_pow(float b, float e) { return rad_host::pow(b, e); }

#ifdef _OPENMP
#include <omp.h>
#include <atomic>
#include <cstdio>
/* The checker's override, set through avx_par_force (avx_isa.h): 0, or the team size every
 * parallel region takes whatever its work threshold. Defined in avx_dispatch.cpp; one relaxed load
 * per region. */
extern std::atomic<int> avx_par_threads;
/* Process-wide physical core count cached once in avx_dispatch.cpp (0 when OMP_NUM_THREADS is set
 * or topology cannot be read). */
extern int avx_physical_cores();
static inline bool avx_par_forced() {
    return avx_par_threads.load(std::memory_order_relaxed) > 0;
}
/* One team thread per physical core, not per logical CPU. These kernels are FMA- or
 * bandwidth-bound, so an SMT sibling adds little, and the engine runs its own threads (stream
 * workers, scheduler, HTTP server) beside the team. A team as wide as the logical CPU count makes
 * team barriers wait on descheduled threads: on a 16-core, 32-thread part a 576-token encoder
 * step takes 0.75 s at 32 threads and 0.09 s at 16. Cores are counted over the process affinity
 * mask, so a pinned or containerised engine uses what it was given. OMP_NUM_THREADS, when set,
 * wins, and a thread that asked for fewer (omp_set_num_threads) gets fewer. */
static inline int avx_team_size() {
    if (const int forced = avx_par_threads.load(std::memory_order_relaxed); forced > 0)
        return forced;
    const int cores = avx_physical_cores();
    const int asked = omp_get_max_threads();
    return cores > 0 && cores < asked ? cores : asked;
}
#define AVX_PRAGMA(x) _Pragma(#x)
#define AVX_PARALLEL_FOR AVX_PRAGMA(omp parallel for schedule(static) num_threads(avx_team_size()))
/* Parallelise the outer loop only when the work pays for a fork/join, which costs a few
 * microseconds; `rad-avx-bench --threads` measures the crossover. `cond` is pasted into the
 * pragma text, so it must contain no comma. avx_par_force overrides it, so the checker runs every
 * parallel body with several threads at its small geometries. */
#define AVX_PARALLEL_FOR_IF(cond) \
    AVX_PRAGMA(omp parallel for schedule(static) if((cond) || avx_par_forced()) \
               num_threads(avx_team_size()))
#else
#define AVX_PARALLEL_FOR
#define AVX_PARALLEL_FOR_IF(cond)
#endif

/* Elements of output a launch must touch before a parallel region pays for itself. Used as
 * AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN). */
#define AVX_PAR_MIN 16384

namespace avx {

/* ================================================================== scratch
 * Aligned to 64 so a 512-bit aligned load is legal off it at every level. Returns a buffer of at
 * least `n` floats, valid until the next call on this thread that asks for more. */
float*   scratch_f32(size_t n);
/* Independent second and third buffers, for kernels with several rows live at once (gate and up,
 * a and b, x and residual). */
float*   scratch_f32_b(size_t n);
float*   scratch_f32_c(size_t n);
void*    scratch_raw(size_t bytes);

/* ================================================================== shared host helpers
 * Addressing, packed codes, lax parameter readers and integer access live in abi/rad_host_common.h
 * so libavx and libref share one definition. */
using rad_host::numel;
using rad_host::laststride;
using rad_host::offlin;
using rad_host::rowoff;
using rad_host::rows_of;
using rad_host::rows_pitch;
using rad_host::band_rows;
using rad_host::grid_block;
using rad_host::row_stride;
using rad_host::expert_entry;
using rad_host::w4_code;
using rad_host::w2_code;
using rad_host::mxfp4_code;
using rad_host::st_packed;
using rad_host::e2m1_code;
using rad_host::i8_step_pos;
using rad_host::i8_steps_dtype;
using rad_host::p_find;
using rad_host::p_int;
using rad_host::p_str;
using rad_host::p_f32;
using rad_host::p_enum;

/* One element as f32 and back:
 *  - Packed codes. rad_load_f32 returns 0 for W4, W2 and MXFP4 (an unreadable dtype is a
 *    refusal), so strided or odd-offset reads of packed weights decode here.
 *  - Integer and packed-code stores to the dtypes listed in st_elem round to the nearest code and
 *    saturate, NaN storing 0, as libref's st_dt does; every other dtype (u16, bool, the floats)
 *    is rad_store_f32's. */
static inline float ld_elem(const void* p, uint32_t dt, int64_t i) {
    switch (dt) {
        case RAD_I4:      return w4_code(p, i);
        case RAD_I2:      return w2_code(p, i);
        case RAD_FP4E2M1: return mxfp4_code(p, i);
        default:          return rad_load_f32(p, dt, i);
    }
}

/* Round to nearest-even and clamp to [lo, hi], in double so that every bound of every integer
 * width up to 32 bits is exact. NaN is 0. */
static inline double round_sat(float v, double lo, double hi) {
    if (std::isnan(v)) return 0.0;
    const double r = (double)std::nearbyintf(v);
    return r < lo ? lo : (r > hi ? hi : r);
}

static inline void st_elem(void* p, uint32_t dt, int64_t i, float v) {
    switch (dt) {
        /* Packed codes: the nearest code, saturated, so a code ld_elem read stores back as itself
         * (a gather or scatter of packed rows moves them exactly). */
        case RAD_I4: st_packed(p, i, 4, (unsigned)(int)round_sat(v, -8.0, 7.0) & 0xFu); break;
        case RAD_I2: st_packed(p, i, 2, (unsigned)(int)round_sat(v, -2.0, 1.0) & 0x3u); break;
        case RAD_FP4E2M1: st_packed(p, i, 4, e2m1_code(v)); break;
        case RAD_I8:  ((int8_t*)p)[i]   = (int8_t)round_sat(v, -128.0, 127.0); break;
        case RAD_U8:  ((uint8_t*)p)[i]  = (uint8_t)round_sat(v, 0.0, 255.0); break;
        case RAD_I16: ((int16_t*)p)[i]  = (int16_t)round_sat(v, -32768.0, 32767.0); break;
        case RAD_I32: ((int32_t*)p)[i]  = (int32_t)round_sat(v, -2147483648.0, 2147483647.0); break;
        case RAD_U32: ((uint32_t*)p)[i] = (uint32_t)round_sat(v, 0.0, 4294967295.0); break;
        case RAD_I64: {
            /* 2^63 is the first float past the int64 range, so it is tested by comparison
             * rather than used as a clamp value. */
            const double r = round_sat(v, -9223372036854775808.0, 9223372036854775808.0);
            ((int64_t*)p)[i] = r >= 9223372036854775808.0 ? INT64_MAX : (int64_t)r;
            break;
        }
        default: rad_store_f32(p, dt, i, v); break;
    }
}

static inline float ldt(const RadTensor* t, int64_t off) { return ld_elem(t->data, t->dtype, off); }
static inline void  stt(const RadTensor* t, int64_t off, float v) {
    st_elem(t->data, t->dtype, off, v);
}

/* `v` rounded through a store and load of dtype `dt` (libref's round_dt). */
static inline float narrow1(uint32_t dt, float v) {
    uint32_t buf[2] = { 0, 0 };
    rad_store_f32(buf, dt, 0, v);
    return rad_load_f32(buf, dt, 0);
}

/* True when the row's elements are contiguous. A dense row converts with one call and is read as
 * a flat f32 array; any other row goes through the strided gather. Nearly every operand is dense;
 * docs/OPS.md names the exceptions. */
static inline bool dense_row(const RadTensor* t) { return laststride(t) == 1; }

static inline int64_t ld_int_dt(uint32_t dt, const void* p, int64_t i) {
    return rad_host::ld_int(dt, p, i);
}

static inline void st_int_dt(uint32_t dt, void* p, int64_t i, int64_t v) {
    rad_host::st_int(dt, p, i, v);
}

static inline int64_t ldi(const RadTensor* t, int64_t off) {
    return ld_int_dt(t->dtype, t->data, off);
}

/* Address of the byte holding element i, for dtypes whose element is not a whole byte. Packed
 * codes are otherwise read through row_to_f32; `dequant` uses this to address a group start. */
static inline const void* byte_at(const void* base, uint32_t dt, int64_t i) {
    const uint8_t* b = (const uint8_t*)base;
    switch (dt) {
        case RAD_I4:    case RAD_FP4E2M1: return b + (i >> 1);
        case RAD_I2:                    return b + (i >> 2);
        default:                        return b + i * (size_t)(rad_dtype_bits(dt) / 8);
    }
}

static inline bool mul2_ok(int64_t a, int64_t b, int64_t* out) {
    return a > 0 && b > 0 && !__builtin_mul_overflow(a, b, out);
}
static inline bool mul3_ok(int64_t a, int64_t b, int64_t c, int64_t* out) {
    int64_t ab = 0;
    return mul2_ok(a, b, &ab) && c > 0 && !__builtin_mul_overflow(ab, c, out);
}
static inline bool add2_ok(int64_t a, int64_t b, int64_t* out) {
    return a >= 0 && b >= 0 && !__builtin_add_overflow(a, b, out);
}
constexpr float kRowRotScale = 0.08838834764831845f;
static inline int64_t row_i8_bytes(int64_t L, int64_t R) {
    return L + 4 * (L / 128) + 2 * R;
}
static inline bool numel_ok(const RadTensor* t, int64_t* out) {
    if (!t || !t->data || t->rank == 0 || t->rank > RAD_MAX_RANK) return false;
    int64_t n = 1;
    for (uint32_t i = 0; i < t->rank; ++i) {
        if (t->shape[i] <= 0 || __builtin_mul_overflow(n, t->shape[i], &n)) return false;
    }
    *out = n;
    return true;
}

}  /* namespace avx */
#endif /* RAD_AVX_COMMON_H */
