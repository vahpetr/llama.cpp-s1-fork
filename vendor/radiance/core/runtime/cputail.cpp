/* cputail.cpp -- the CPU tail's host half: Ctx::ct_* and the worker pool. See cputail.h. */
#include "ctx.h"
#include "cputail_state.h"
#include "rad_internal.h"
#include "rad_plugin.h"
#include "wtab.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cctype>
#include <cmath>
#include <cpuid.h>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <x86intrin.h>   /* _mm_monitorx / _mm_mwaitx: clang declares them here, not in immintrin.h */
#include <linux/futex.h>
#include <fstream>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <sys/syscall.h>
#include <unistd.h>
#include <unordered_map>

#if !(defined(RAD_HAVE_HIP) && RAD_HAVE_HIP)
extern "C" int rad_ct_wall_clock_khz(int) { return 100000; }
extern "C" int rad_ct_pci_bus_id(int, char*, int) { return -1; }
extern "C" int rad_ct_post_launch(int32_t*, int32_t*, int32_t*, int, int, void* const*, rad::CtPools,
                                  const int8_t*, const float*, int, int, int, int, int, int,
                                  rad::CtBox*, const uint32_t*, rad::CtCtl*, int, int, int, int,
                                  void*) {
    return -1;
}
extern "C" int rad_ct_merge_launch(rad::CtCtl*, const uint32_t*, const uint16_t*, uint16_t*, int,
                                   int, rad::CtStats*, const rad::CtBox*, float*,
                                   unsigned long long, int, void*) {
    return -1;
}
#endif

namespace rad {

namespace {

constexpr int kGuChunk = 32;     /* gate_up weight rows an item */
constexpr int kDnChunk = 64;     /* down weight rows an item */
constexpr uint32_t kNapCycles = 20000;   /* MWAITX timer, TSC cycles (~4 us) */

int env_int(const char* k, int dflt) {
    const char* v = std::getenv(k);
    return v && *v ? std::atoi(v) : dflt;
}

bool ct_have_mwaitx() {
    static const bool have = [] {
        unsigned a, b, c, d;
        return __get_cpuid(0x80000001u, &a, &b, &c, &d) && ((c >> 29) & 1u);
    }();
    return have;
}
__attribute__((target("mwaitx"))) void ct_arm(const volatile void* line) {
    _mm_monitorx(const_cast<void*>(line), 0, 0);
}
__attribute__((target("mwaitx"))) void ct_nap() { _mm_mwaitx(2, 0, kNapCycles); }

/* Intel's form of the same nap (WAITPKG: Tremont, Alder Lake and later): UMONITOR on the line,
 * UMWAIT in C0.2 until a store there or the TSC deadline. */
bool ct_have_waitpkg() {
    static const bool have = [] {
        unsigned a, b, c, d;
        return __get_cpuid_count(7, 0, &a, &b, &c, &d) && ((c >> 5) & 1u);
    }();
    return have;
}
__attribute__((target("waitpkg"))) void ct_arm_u(const volatile void* line) {
    _umonitor(const_cast<void*>(line));
}
__attribute__((target("waitpkg"))) void ct_nap_u() { (void)_umwait(0, __rdtsc() + kNapCycles); }

void futex_wait(std::atomic<uint32_t>* w, uint32_t v, long ms) {
    timespec ts{ ms / 1000, (ms % 1000) * 1000000L };
    syscall(SYS_futex, (uint32_t*)w, FUTEX_WAIT_PRIVATE, v, &ts, nullptr, 0);
}
void futex_wake_all(std::atomic<uint32_t>* w) {
    syscall(SYS_futex, (uint32_t*)w, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

/* Waits until done() or *stop; spins a while, then naps with MWAITX on `line` (a store there wakes
 * it). Every ~1 ms of naps it asks idle(), which may block the thread on a futex (and must return
 * promptly once work can come); the handoff stays a spin while steps are in flight. */
template <class Done, class Idle>
bool ct_wait(const volatile void* line, Done done, Idle idle, const std::atomic<bool>& stop) {
    if (stop.load(std::memory_order_acquire)) return false;
    for (int i = 0; i < 4000; ++i) {
        if (done()) return true;
        _mm_pause();
    }
    if (stop.load(std::memory_order_acquire)) return false;
    const int nap = ct_have_mwaitx() ? 1 : ct_have_waitpkg() ? 2 : 0;
    const uint32_t idle_mask = nap ? 255u : 4095u;
    for (uint32_t k = 1;; ++k) {
        if (nap) {
            if (nap == 1) ct_arm(line); else ct_arm_u(line);
            if (done()) return true;
            if (stop.load(std::memory_order_acquire)) return false;
            if (nap == 1) ct_nap(); else ct_nap_u();
        } else {
            _mm_pause();
        }
        if (done()) return true;
        if (stop.load(std::memory_order_acquire)) return false;
        if ((k & idle_mask) == 0) {
            idle();
            if (stop.load(std::memory_order_acquire)) return false;
            if (done()) return true;
        }
    }
}

inline float bfr(float f) { return rad_bf16_to_f32(rad_f32_to_bf16(f)); }

void fwht128(float* v) {
    for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
}

/* Signed activation codes and per-lane 128*sum(a) bias for each 128-element block (n % 128 == 0).
 * Biasing weights to unsigned (w ^ 0x80) and subtracting this per-lane bias avoids int8_t(-128)
 * negation overflow when a < 0 and w == -128 (clamp=full). */
__attribute__((target("avx512f,avx512bw,avx512vnni"))) void prep_row(const int8_t* q, int n,
                                                                     int8_t* dst_q,
                                                                     int32_t* bias) {
    const __m512i z = _mm512_setzero_si512();
    const __m512i c128 = _mm512_set1_epi8((char)0x80);
    for (int i = 0; i < n; i += 128) {
        const __m512i a0 = _mm512_loadu_si512((const void*)(q + i));
        const __m512i a1 = _mm512_loadu_si512((const void*)(q + i + 64));
        _mm512_storeu_si512((void*)(dst_q + i), a0);
        _mm512_storeu_si512((void*)(dst_q + i + 64), a1);
        __m512i bsum = _mm512_dpbusd_epi32(z, c128, a0);
        bsum = _mm512_dpbusd_epi32(bsum, c128, a1);
        _mm512_storeu_si512((void*)(bias + (i / 128) * 16), bsum);
    }
}

/* out[r] = sum over nb 128-blocks of dot(a_r, w) * asc_r[b >> ash] * wsc[b], for R rows. The int8
 * product uses unsigned-biased weights (w ^ 0x80) against signed a_r (VNNI u8 x s8) minus the
 * precomputed per-lane 128*sum(a_r), exact across the full [-128, 127] x [-128, 127] range. */
template <int R>
__attribute__((target("avx512f,avx512bw,avx512vnni"))) inline void dot_rows(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const int32_t* const* abias, const float* const* asc, int ash, float* out) {
    __m512 f[R];
    for (int r = 0; r < R; ++r) f[r] = _mm512_setzero_ps();
    const __m512i z = _mm512_setzero_si512();
    const __m512i c80 = _mm512_set1_epi8((char)0x80);
    for (int b = 0; b < nb; ++b) {
        const __m512i w0 = _mm512_xor_si512(_mm512_loadu_si512((const void*)(w + b * 128)), c80);
        const __m512i w1 = _mm512_xor_si512(_mm512_loadu_si512((const void*)(w + b * 128 + 64)), c80);
        const float wsc = rad_bf16_to_f32(ws[b]);
        for (int r = 0; r < R; ++r) {
            const __m512i a0 = _mm512_loadu_si512((const void*)(aq[r] + b * 128));
            const __m512i a1 = _mm512_loadu_si512((const void*)(aq[r] + b * 128 + 64));
            const __m512i bs = _mm512_loadu_si512((const void*)(abias[r] + b * 16));
            __m512i acc = _mm512_dpbusd_epi32(z, w0, a0);
            acc = _mm512_dpbusd_epi32(acc, w1, a1);
            acc = _mm512_sub_epi32(acc, bs);
            f[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(asc[r][b >> ash] * wsc),
                                   f[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = _mm512_reduce_add_ps(f[r]);
}

/* dot_rows over any number of rows, four at a time. */
__attribute__((target("avx512f,avx512bw,avx512vnni"))) void dot_any(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const int32_t* const* abias, const float* const* asc, int ash, int nr, float* out) {
    int r = 0;
    for (; r + 4 <= nr; r += 4) dot_rows<4>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r);
    switch (nr - r) {
    case 3: dot_rows<3>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    case 2: dot_rows<2>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    case 1: dot_rows<1>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    default: break;
    }
}

/* The same three on AVX-VNNI (VEX-encoded VPDPBUSD at 256 bits: Intel Alder Lake and later client
 * parts, Arrow Lake, Sierra Forest, and Zen 5 without AVX-512), for hosts without AVX-512 VNNI. A
 * 128-block is four 32-byte loads; its per-lane bias is 8 lanes, kept in the first half of the same
 * 16-lane slot so the buffers keep one layout. The arithmetic is the same exact u8 x s8 trick. */
__attribute__((target("avx2,fma,avxvnni"))) void prep_row_256(const int8_t* q, int n,
                                                              int8_t* dst_q, int32_t* bias) {
    const __m256i c128 = _mm256_set1_epi8((char)0x80);
    for (int i = 0; i < n; i += 128) {
        __m256i bsum = _mm256_setzero_si256();
        for (int k = 0; k < 4; ++k) {
            const __m256i a = _mm256_loadu_si256((const __m256i*)(q + i + 32 * k));
            _mm256_storeu_si256((__m256i*)(dst_q + i + 32 * k), a);
            bsum = _mm256_dpbusd_avx_epi32(bsum, c128, a);
        }
        _mm256_storeu_si256((__m256i*)(bias + (i / 128) * 16), bsum);
    }
}

__attribute__((target("avx2,fma"))) inline float hsum_256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

template <int R>
__attribute__((target("avx2,fma,avxvnni"))) inline void dot_rows_256(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const int32_t* const* abias, const float* const* asc, int ash, float* out) {
    __m256 f[R];
    for (int r = 0; r < R; ++r) f[r] = _mm256_setzero_ps();
    const __m256i c80 = _mm256_set1_epi8((char)0x80);
    for (int b = 0; b < nb; ++b) {
        __m256i wv[4];
        for (int k = 0; k < 4; ++k)
            wv[k] = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(w + b * 128 + 32 * k)), c80);
        const float wsc = rad_bf16_to_f32(ws[b]);
        for (int r = 0; r < R; ++r) {
            __m256i acc = _mm256_setzero_si256();
            for (int k = 0; k < 4; ++k)
                acc = _mm256_dpbusd_avx_epi32(
                    acc, wv[k], _mm256_loadu_si256((const __m256i*)(aq[r] + b * 128 + 32 * k)));
            acc = _mm256_sub_epi32(acc, _mm256_loadu_si256((const __m256i*)(abias[r] + b * 16)));
            f[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(asc[r][b >> ash] * wsc),
                                   f[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum_256(f[r]);
}

__attribute__((target("avx2,fma,avxvnni"))) void dot_any_256(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const int32_t* const* abias, const float* const* asc, int ash, int nr, float* out) {
    int r = 0;
    for (; r + 4 <= nr; r += 4) dot_rows_256<4>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r);
    switch (nr - r) {
    case 3: dot_rows_256<3>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    case 2: dot_rows_256<2>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    case 1: dot_rows_256<1>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    default: break;
    }
}

/* The same on plain AVX2 + FMA (no VNNI: Xeons before Cascade Lake, AMD Zen 1 to 3). Both operands
 * span the full int8 range, so neither the |w| x sign(a) form (wrong for -128 x -128) nor the biased
 * u8 form (int16 saturation in maddubs) is exact. Both sides are sign-extended to int16 and
 * multiplied pairwise with madd, which sums two products (at most 2 * 16384) into an exact int32.
 * The bias slots are not used. */
__attribute__((target("avx2,fma"))) void prep_row_avx2(const int8_t* q, int n, int8_t* dst_q) {
    std::memcpy(dst_q, q, (size_t)n);
}

template <int R>
__attribute__((target("avx2,fma"))) inline void dot_rows_avx2(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq, const float* const* asc,
    int ash, float* out) {
    __m256 f[R];
    for (int r = 0; r < R; ++r) f[r] = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        __m256i wv[8];
        for (int k = 0; k < 8; ++k)
            wv[k] = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(w + b * 128 + 16 * k)));
        const float wsc = rad_bf16_to_f32(ws[b]);
        for (int r = 0; r < R; ++r) {
            __m256i acc = _mm256_setzero_si256();
            for (int k = 0; k < 8; ++k) {
                const __m256i av = _mm256_cvtepi8_epi16(
                    _mm_loadu_si128((const __m128i*)(aq[r] + b * 128 + 16 * k)));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(wv[k], av));
            }
            f[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(asc[r][b >> ash] * wsc),
                                   f[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum_256(f[r]);
}

__attribute__((target("avx2,fma"))) void dot_any_avx2(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq, const float* const* asc,
    int ash, int nr, float* out) {
    int r = 0;
    for (; r + 4 <= nr; r += 4) dot_rows_avx2<4>(w, ws, nb, aq + r, asc + r, ash, out + r);
    switch (nr - r) {
    case 3: dot_rows_avx2<3>(w, ws, nb, aq + r, asc + r, ash, out + r); break;
    case 2: dot_rows_avx2<2>(w, ws, nb, aq + r, asc + r, ash, out + r); break;
    case 1: dot_rows_avx2<1>(w, ws, nb, aq + r, asc + r, ash, out + r); break;
    default: break;
    }
}

/* The kernels the host runs (ct_isa()): 2 AVX-512 VNNI, 1 AVX-VNNI, 3 plain AVX2. */
inline void prep_sel(int isa, const int8_t* q, int n, int8_t* dst_q, int32_t* bias) {
    if (isa == 2) prep_row(q, n, dst_q, bias);
    else if (isa == 3) prep_row_avx2(q, n, dst_q);
    else prep_row_256(q, n, dst_q, bias);
}
inline void dot_sel(int isa, const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
                    const int32_t* const* abias, const float* const* asc, int ash, int nr,
                    float* out) {
    if (isa == 2) dot_any(w, ws, nb, aq, abias, asc, ash, nr, out);
    else if (isa == 3) dot_any_avx2(w, ws, nb, aq, asc, ash, nr, out);
    else dot_any_256(w, ws, nb, aq, abias, asc, ash, nr, out);
}

/* The int8 rotated, gated-silu format's kernels, one set a level: weight rows [n0, n1) of one
 * projection, each dotted with every row of `a` (the rows share the weight read), the same loop the
 * workers ran before the format table. W is [N rows][K] int8 codes and S [N][K / 128] bf16. */
template <int ISA>
void int8_rows(const int8_t* W, const uint16_t* S, int64_t n0, int64_t n1, int64_t K,
               const CtRows& a, int ash, float* out) {
    const int nb = (int)(K / 128);
    RAD_NOINIT float o[kCtMaxSlots];   /* dot_sel sets o[0, a.nr), all that is read */
    for (int64_t n = n0; n < n1; ++n) {
        dot_sel(ISA, W + n * K, S + n * nb, nb, a.aq, a.abias, a.asc, ash, a.nr, o);
        for (int r = 0; r < a.nr; ++r) out[(size_t)r * kCtChunkMax + (size_t)(n - n0)] = o[r];
    }
}
template <int ISA>
void int8_gu(const CtJob& jb, int64_t n0, int64_t n1, int64_t, int64_t K, const CtRows& a,
             const CtFmtParams&, float* out) {
    int8_rows<ISA>((const int8_t*)(uintptr_t)jb.gu, (const uint16_t*)(uintptr_t)jb.gus, n0, n1, K, a,
                   a.ash, out);
}
template <int ISA>
void int8_dn(const CtJob& jb, int64_t n0, int64_t n1, int64_t, int64_t K, const CtRows& a,
             const CtFmtParams&, float* out) {
    /* The down projection's activations are quantised a 128 whatever the pass's a_group. */
    int8_rows<ISA>((const int8_t*)(uintptr_t)jb.dn, (const uint16_t*)(uintptr_t)jb.dns, n0, n1, K, a,
                   0, out);
}
void int8_prep_vnni512(const int8_t* q, int n, int8_t* d, int32_t* b) { prep_row(q, n, d, b); }
void int8_prep_vnni256(const int8_t* q, int n, int8_t* d, int32_t* b) { prep_row_256(q, n, d, b); }
void int8_prep_avx2(const int8_t* q, int n, int8_t* d, int32_t*) { prep_row_avx2(q, n, d); }

const CtKernel kInt8Kernels[] = {
    { RAD_CPU_TAIL_FMT_INT8_GATED, 2, "int8 AVX-512 VNNI", int8_prep_vnni512, int8_gu<2>, int8_dn<2> },
    { RAD_CPU_TAIL_FMT_INT8_GATED, 1, "int8 AVX-VNNI", int8_prep_vnni256, int8_gu<1>, int8_dn<1> },
    { RAD_CPU_TAIL_FMT_INT8_GATED, 3, "int8 AVX2", int8_prep_avx2, int8_gu<3>, int8_dn<3> },
};

struct CtGroupRegistry {
    std::mutex mu;
    std::unordered_map<const void*, std::weak_ptr<std::atomic<int>>> map;
};
CtGroupRegistry& ct_groups() {
    static auto* reg = new CtGroupRegistry();
    return *reg;
}

}  // namespace

namespace {
/* Which of the int8 form's levels the host has: [2] AVX-512 VNNI, [1] AVX-VNNI, [3] plain AVX2. */
struct CtHostLevels {
    bool has[4] = {};
    int best() const { return has[2] ? 2 : has[1] ? 1 : has[3] ? 3 : 0; }
};
CtHostLevels ct_host_levels() {
    CtHostLevels h;
    h.has[2] = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vnni");
    unsigned a0 = 0, b0 = 0, c0 = 0, d0 = 0;
    const bool has_7_1 = __get_cpuid_count(7, 0, &a0, &b0, &c0, &d0) && a0 >= 1u;
    unsigned a = 0, b = 0, c = 0, d = 0;
    h.has[3] = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    h.has[1] = h.has[3] && has_7_1 && __get_cpuid_count(7, 1, &a, &b, &c, &d) && ((a >> 4) & 1u);
    return h;
}
const char* ct_level_name(int level) {
    return level == 2 ? "avx512" : level == 1 ? "avx2" : level == 3 ? "avx2-plain" : "none";
}
}  // namespace

const CtKernel* ct_int8_kernels(int* n) {
    *n = (int)(sizeof kInt8Kernels / sizeof kInt8Kernels[0]);
    return kInt8Kernels;
}

const CtKernel* ct_find_kernel(int format, int isa) {
    auto in = [&](const CtKernel* t, int n, int level) -> const CtKernel* {
        for (int i = 0; i < n; ++i)
            if (t[i].format == format && t[i].level == level) return &t[i];
        return nullptr;
    };
    int n = 0;
    const CtKernel* tabs[3] = { ct_int8_kernels(&n), nullptr, nullptr };
    int ns[3] = { n, 0, 0 };
    tabs[1] = ct_trellis_kernels(&ns[1]);
    tabs[2] = ct_mxfp4_kernels(&ns[2]);
    for (int pass = 0; pass < 2; ++pass) {
        /* The exact level first; a host with a VNNI level also runs the plain AVX2 entry. */
        const int want = pass == 0 ? isa : 3;
        if (pass == 1 && isa != 1 && isa != 2) break;
        for (int t = 0; t < 3; ++t)
            if (const CtKernel* k = in(tabs[t], ns[t], want)) return k;
    }
    /* RADIANCE_CPU_TAIL_ISA=scalar asks for the plain C++ reference, which only some formats have. A
     * format without one runs the host's best level instead, and the log says so once a format. */
    if (isa == kCtLvScalar) {
        const int best = ct_host_levels().best();
        if (best > 0) {
            static std::atomic<unsigned> told{0};
            const unsigned bit = 1u << ((unsigned)format & 31u);
            if (!(told.fetch_or(bit) & bit))
                RAD_WARN("cpu tail: expert format %d has no scalar kernel (RADIANCE_CPU_TAIL_ISA=scalar); "
                         "it runs the host's best level, %s", format, ct_level_name(best));
            return ct_find_kernel(format, best);
        }
    }
    return nullptr;
}

namespace {
/* The int8 format's weights: plain row-major int8 codes and bf16 1x128 scales, no relayout. */
int int8_bind_part(const WeightInfo& wi, int k, int64_t fc, int64_t embd, CtFmtParams*,
                   std::string* why) {
    const uint32_t want_dt = (k == 0 || k == 2) ? (uint32_t)RAD_I8 : (uint32_t)RAD_BF16;
    const int64_t want_b = (k == 0) ? (2 * fc * embd)
                         : (k == 1) ? (2 * fc * (embd / 128) * 2)
                         : (k == 2) ? (embd * fc)
                                    : (embd * (fc / 128) * 2);
    const int64_t got_b = wi.stored_bytes > 0 ? wi.stored_bytes : wi.logical_bytes;
    if (!wi.layout_tag.empty()) {
        *why = fmt("laid out for its kernel ('%s'); the CPU reads plain row-major "
                   "int8 codes and bf16 1x128 scales", wi.layout_tag.c_str());
        return 2;
    }
    if (wi.decl.dtype != want_dt) {
        *why = fmt("%s, the CPU reads %s", rad_dtype_name(wi.decl.dtype), rad_dtype_name(want_dt));
        return 3;
    }
    if (got_b != want_b) {
        *why = fmt("%lld bytes, the CPU reads %lld", (long long)got_b, (long long)want_b);
        return 4;
    }
    return 0;
}

const CtFormat kFormats[] = {
    { RAD_CPU_TAIL_FMT_INT8_GATED, "int8 rotated, gated silu", true, 0, 0, kGuChunk, kDnChunk,
      int8_bind_part },
};
}  // namespace

const CtFormat* ct_find_format(int format) {
    for (const CtFormat& f : kFormats)
        if (f.format == format) return &f;
    if (const CtFormat* f = ct_trellis_format(format)) return f;
    return ct_mxfp4_format(format);
}

int ct_isa() {
    static const int isa = [] {
        const CtHostLevels h = ct_host_levels();
        const char* want = std::getenv("RADIANCE_CPU_TAIL_ISA");
        if (!want || !*want) return h.best();
        const int ask = std::strcmp(want, "avx2") == 0         ? 1
                        : std::strcmp(want, "avx2-plain") == 0 ? 3
                        : std::strcmp(want, "avx512") == 0     ? 2
                        : std::strcmp(want, "scalar") == 0     ? kCtLvScalar
                                                               : -1;
        if (ask < 0) {
            RAD_WARN("cpu tail: RADIANCE_CPU_TAIL_ISA=%s is not a level (avx512, avx2, "
                     "avx2-plain, scalar); using the host's best, %s", want,
                     ct_level_name(h.best()));
            return h.best();
        }
        if (ask != kCtLvScalar && !h.has[ask]) {
            RAD_WARN("cpu tail: RADIANCE_CPU_TAIL_ISA=%s asks for a level this host lacks; the tail "
                     "stays off", want);
            return 0;
        }
        return ask;
    }();
    return isa;
}

namespace {
/* A level the int8 kernels run: the three above. Any other number (a level only another expert
 * format has) runs the host's best level and says so once, since the kernels below are chosen by
 * a plain test and would otherwise execute instructions the host may lack. */
int ct_int8_level(int isa) {
    if (isa == 1 || isa == 2 || isa == 3) return isa;
    static std::atomic<bool> told{false};
    const int best = ct_host_levels().best();
    if (!told.exchange(true))
        RAD_WARN("cpu tail: the int8 form has no kernel at level %d; using the host's best, %s", isa,
                 ct_level_name(best));
    return best;
}
}  // namespace

void ct_dot_test(int isa, const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* a,
                 const float* const* asc, int nr, float* out) {
    isa = ct_int8_level(isa);
    std::vector<int8_t> q((size_t)nr * nb * 128);
    std::vector<int32_t> bias((size_t)nr * nb * 16);
    std::vector<const int8_t*> aq((size_t)nr);
    std::vector<const int32_t*> ab((size_t)nr);
    for (int r = 0; r < nr; ++r) {
        aq[(size_t)r] = q.data() + (size_t)r * nb * 128;
        ab[(size_t)r] = bias.data() + (size_t)r * nb * 16;
        prep_sel(isa, a[r], nb * 128, q.data() + (size_t)r * nb * 128, bias.data() + (size_t)r * nb * 16);
    }
    dot_sel(isa, w, ws, nb, aq.data(), ab.data(), asc, 0, nr, out);
}

std::vector<int> ct_parse_cpulist(const std::string& s) {
    std::vector<int> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ',' || s[i] == ' ' || s[i] == '\n')) ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') break;
        long lo = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') lo = lo * 10 + (s[i++] - '0');
        long hi = lo;
        if (i < s.size() && s[i] == '-') {
            ++i;
            hi = 0;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') hi = hi * 10 + (s[i++] - '0');
        }
        if (hi < lo || hi >= CPU_SETSIZE) break;
        for (long c = lo; c <= hi; ++c) out.push_back((int)c);
    }
    return out;
}

int ct_worker_cpu_list(const std::vector<int>& cpus, int rank, int nthr, int id) {
    if (rank < 0 || nthr <= 0 || id < 0 || id >= nthr) return -1;
    const int64_t k = (int64_t)rank * nthr + id;
    return k < (int64_t)cpus.size() ? cpus[(size_t)k] : -1;
}

int ct_pci_numa_node(const std::string& bus) {
    if (bus.empty()) return -1;
    std::string b = bus;
    for (char& ch : b) ch = (char)std::tolower((unsigned char)ch);
    std::ifstream f("/sys/bus/pci/devices/" + b + "/numa_node");
    int n = -1;
    if (!(f >> n) || n < 0) return -1;
    return n;
}

std::vector<int> ct_place_cpus(const CtTopo& t, int slot, int nthr, std::string* how) {
    std::vector<int> out((size_t)std::max(nthr, 0), -1);
    std::vector<int> pool;
    char buf[160];
    if (t.node >= 0) {
        for (int c : t.allowed)
            if (std::find(t.node_cpus.begin(), t.node_cpus.end(), c) != t.node_cpus.end()) pool.push_back(c);
        if (pool.empty()) {
            pool = t.allowed;
            std::snprintf(buf, sizeof buf, "node %d has no allowed CPU, so remote", t.node);
        } else {
            std::snprintf(buf, sizeof buf, "node %d of the card", t.node);
        }
    } else {
        pool = t.allowed;
        std::snprintf(buf, sizeof buf, "card node unknown, all allowed CPUs");
    }
    if (how) *how = buf;
    std::sort(pool.begin(), pool.end());
    auto core_of = [&](int c) { auto it = t.core.find(c); return it == t.core.end() ? c : it->second; };
    std::vector<int> first, rest;   /* one thread a core, then the siblings */
    std::vector<int> seen;
    for (int c : pool) {
        const int k = core_of(c);
        if (std::find(seen.begin(), seen.end(), k) == seen.end()) { seen.push_back(k); first.push_back(c); }
        else rest.push_back(c);
    }
    if (slot < 0 || nthr <= 0) return out;
    /* The first core stays with the engine's own threads, as the old scheme left CPU 8r. */
    if ((int)first.size() > nthr) first.erase(first.begin());
    std::vector<int> order = first;
    order.insert(order.end(), rest.begin(), rest.end());
    for (int i = 0; i < nthr; ++i) {
        const int64_t k = (int64_t)slot * nthr + i;
        if (k < (int64_t)order.size()) out[(size_t)i] = order[(size_t)k];
    }
    return out;
}

namespace {
/* A hybrid Intel host lists its core types under /sys/devices/cpu_core (P) and cpu_atom (E). The
 * tail's workers go on one type (RADIANCE_CPU_TAIL_CORES=e, the default, or p), the engine's own
 * host threads keep the other; empty on a host with one core type. */
std::vector<int> ct_hybrid_cpus() {
    auto rd = [](const char* p) {
        std::ifstream f(p);
        std::string s;
        std::getline(f, s);
        return ct_parse_cpulist(s);
    };
    const std::vector<int> pc = rd("/sys/devices/cpu_core/cpus");
    const std::vector<int> ec = rd("/sys/devices/cpu_atom/cpus");
    if (pc.empty() || ec.empty()) return {};
    const char* want = std::getenv("RADIANCE_CPU_TAIL_CORES");
    return want && (want[0] == 'p' || want[0] == 'P') ? pc : ec;
}
}  // namespace

int ct_worker_cpu(int rank, int nthr, int id, int base, int ncpus) {
    if (rank < 0 || nthr <= 0 || id < 0 || id >= nthr) return -1;
    if (base < 0) return -1;   /* the default placement is ct_place_cpus */
    const int64_t cpu = (int64_t)base + (int64_t)rank * nthr + id;
    if (cpu < 0 || cpu >= CPU_SETSIZE) return -1;
    if (ncpus > 0 && cpu >= ncpus) return -1;
    return (int)cpu;
}

unsigned long long ct_watchdog_ticks(int watchdog_ms, int wall_khz, unsigned long long* eff_khz) {
    const unsigned long long khz = wall_khz > 0 ? (unsigned long long)wall_khz : 100000ull;
    const unsigned long long ms = (unsigned long long)std::clamp(watchdog_ms, 1, 5000);
    if (eff_khz) *eff_khz = khz;
    return ms * khz;
}

std::shared_ptr<std::atomic<int>> ct_group_dead_acquire(const void* key) {
    if (!key) return std::make_shared<std::atomic<int>>(0);
    auto& g = ct_groups();
    std::lock_guard<std::mutex> lk(g.mu);
    auto& wp = g.map[key];
    if (auto sp = wp.lock()) return sp;
    auto sp = std::make_shared<std::atomic<int>>(0);
    wp = sp;
    return sp;
}

void ct_group_dead_release(const void* key, std::shared_ptr<std::atomic<int>>& sp) {
    if (!key) { sp.reset(); return; }
    auto& g = ct_groups();
    std::lock_guard<std::mutex> lk(g.mu);
    sp.reset();
    auto it = g.map.find(key);
    if (it != g.map.end() && it->second.expired()) g.map.erase(it);
}

void ct_stop_workers(CtState& x) {
    x.stop.store(true, std::memory_order_seq_cst);
    x.kick.fetch_add(1, std::memory_order_seq_cst);
    futex_wake_all(&x.kick);
    /* Thread 0 sets `go_stop`, increments `go`, and wakes helper threads before returning so
     * helpers cannot deadlock at a barrier on an in-flight layer or stall for 1 s in futex_wait. */
    for (auto& t : x.thr)
        if (t.joinable()) t.join();
    x.thr.clear();
}

/* The int8 and trellis forms' epilogue: silu(gate) * up, rounded as the card stores it, the 128
 * rotation, and one int8 quantiser a 128 (what the card's own rotated quantiser makes). */
static void ct_epi_silu_i8(CtState& x, int64_t ti, int64_t fc) {
    const int64_t wmax = x.wmax;
    const float* g = x.gbuf.data() + (size_t)ti * x.g_str;
    /* fc is a multiple of 128 within kCtMaxFf (ct_post_refusal 9, 10 and 14; the formats that use this
     * epilogue set no max_ff): v is set on [0, fc) before the rotation reads it a 128 at a time, and q
     * on [0, fc) before the kernel's prep. */
    RAD_NOINIT float v[kCtMaxFf];
    for (int64_t i = 0; i < fc; ++i) {
        const float gt = g[i], up = g[wmax + i];
        v[i] = bfr(gt / (1.0f + std::exp(-gt)) * up);
    }
    RAD_NOINIT int8_t q[kCtMaxFf];
    for (int64_t b0 = 0; b0 < fc; b0 += 128) {
        fwht128(v + b0);
        float amax = 0.f;
        for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(v[b0 + i]));
        const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f;
        const float inv = 1.0f / sc;
        for (int i = 0; i < 128; ++i) {
            float c = v[b0 + i] * inv;
            c = c > 127.f ? 127.f : (c < -127.f ? -127.f : c);
            q[b0 + i] = (int8_t)std::nearbyint(c);
        }
        x.q_sc[(size_t)ti * x.q_sc_str + b0 / 128] = sc;
    }
    x.kern->prep(q, (int)fc, x.q_q.data() + (size_t)ti * x.q_str,
                 x.q_bias.data() + (size_t)ti * x.q_bias_str);
}

/* Sets the layer's strides and epilogue from its format (thread 0, before `go`). A format that leaves
 * the descriptor's fields zero gets the int8 form's, which are the kCtMax* widths. */
static void ct_layer_strides(CtState& x, const CtFormat* cf, int box_group) {
    const int64_t ffw = cf && cf->max_ff > 0 ? std::min<int64_t>(cf->max_ff, kCtWideFf) : kCtMaxFf;
    const int am = cf && cf->act_mul > 0 ? std::min(cf->act_mul, kCtActMulMax) : 1;
    const int qg = cf && cf->q_group > 0 ? cf->q_group : 128;
    const int ag = cf && cf->a_group > 0 ? cf->a_group : (box_group == 256 ? 256 : 128);
    x.gu_chunk = cf ? cf->gu_chunk : x.gu_chunk;
    x.dn_chunk = cf ? cf->dn_chunk : x.dn_chunk;
    x.a_group = ag;
    x.gu_mult = cf && cf->gu_mult > 0 ? cf->gu_mult : 2;
    x.a_str = kCtMaxEmbd * am;
    x.a_sc_str = kCtMaxEmbd / (ag == 32 ? 32 : 128);
    x.q_str = (int)ffw * am;
    x.q_bias_str = (int)ffw / 8;
    x.q_sc_str = (int)ffw / qg;
    x.g_str = (int)ffw * x.gu_mult;
    x.epi = cf && cf->epi ? cf->epi : ct_epi_silu_i8;
    x.epi_part = cf && cf->epi_part && cf->epi_chunk > 0 ? cf->epi_part : nullptr;
    x.epi_chunk = x.epi_part ? cf->epi_chunk : 0;
    x.epi_per = x.epi_part ? std::max<int>(1, (int)((x.wmax + x.epi_chunk - 1) / x.epi_chunk)) : 1;
}

/* The pool's main loop; `id` 0 waits for the mailbox. */
void ct_worker(CtState& x, int id) {
    char nm[16];
    std::snprintf(nm, sizeof nm, "rad-ct%d.%d", x.rank, id);
    pthread_setname_np(pthread_self(), nm);
    {
        const int base = env_int("RADIANCE_CPU_TAIL_CPU0", -1);
        const long ncpu_l = sysconf(_SC_NPROCESSORS_ONLN);
        const int ncpus = ncpu_l > 0 ? (int)std::min<long>(ncpu_l, INT_MAX) : 0;
        static const std::vector<int> hybrid = ct_hybrid_cpus();
        int cpu;
        if (base >= 0)
            cpu = ct_worker_cpu(x.rank, x.nthr, id, base, ncpus);
        else if (!hybrid.empty())
            cpu = ct_worker_cpu_list(hybrid, x.rank, x.nthr, id);
        else
            cpu = (size_t)id < x.cpus.size() ? x.cpus[(size_t)id] : -1;
        if (cpu >= 0) {
            cpu_set_t s;
            CPU_ZERO(&s);
            CPU_SET(cpu, &s);
            const int rc = pthread_setaffinity_np(pthread_self(), sizeof s, &s);
            if (rc != 0)
                RAD_WARN("rank %d: cpu tail: worker %d could not be pinned to CPU %d (%s); it runs "
                         "wherever the process may", x.rank, id, cpu, std::strerror(rc));
        }
    }
    uint32_t last = 0;
    uint64_t epoch = 0;
    const int n_thr = x.nthr;
    const int isa = ct_isa();
    (void)isa;
    auto barrier = [&] {
        const uint64_t target = (++epoch) * (uint64_t)n_thr;
        x.bar.fetch_add(1, std::memory_order_acq_rel);
        while (x.bar.load(std::memory_order_acquire) < target) _mm_pause();
    };
    auto wake_helpers_stop = [&] {
        x.go_stop.store(true, std::memory_order_release);
        x.go.fetch_add(1, std::memory_order_seq_cst);
        futex_wake_all(&x.go);
    };
    for (;;) {
        uint32_t seq = 0;
        uint64_t t0 = 0;
        if (id == 0) {
            if (x.stop.load(std::memory_order_acquire)) { wake_helpers_stop(); return; }
            CtBox* b = x.box;
            auto load_seq = [&] { return __atomic_load_n(&b->seq, __ATOMIC_ACQUIRE); };
            auto idle = [&] {
                if (!x.eng_idle.load(std::memory_order_acquire)) return;
                const uint64_t since = x.idle_since_ns.load(std::memory_order_acquire);
                const uint64_t now = rad_mono_ns();
                if (now < since || now - since < x.idle_ns) return;
                /* Asleep until a step is issued; the 1 s timeout only re-checks the mailbox. */
                x.t0_sleeping.store(1);
                bool slept = false;
                for (;;) {
                    const uint32_t k = x.kick.load();
                    if (!x.eng_idle.load() || load_seq() != last || x.stop.load()) break;
                    slept = true;
                    futex_wait(&x.kick, k, 1000);
                }
                x.t0_sleeping.store(0);
                if (slept) {
                    ++x.t0_sleeps;
                    if (load_seq() != last) ++x.t0_late;
                }
            };
            if (!ct_wait(&b->seq, [&] { return load_seq() != last; }, idle, x.stop)) {
                wake_helpers_stop();
                return;
            }
            if (x.stop.load(std::memory_order_acquire)) { wake_helpers_stop(); return; }
            t0 = rad_mono_ns();
            seq = load_seq();
            /* The layer's work. */
            x.n_jobs = std::clamp<int>((int)b->n_jobs, 0, kCtMaxJobs);
            x.rows = std::clamp<int>((int)b->rows, 0, kCtMaxRows);
            x.top_k = b->top_k; x.layer = b->layer;
            x.n_embd = std::clamp<int>((int)b->n_embd, 0, kCtMaxEmbd);
            x.a_group = b->a_group == 256 ? 256 : 128;
            const CtLayer& L = x.layers[(size_t)std::clamp(x.layer, 0, kCtMaxLayers - 1)];
            x.wq[0] = L.wq[0]; x.wq[1] = L.wq[1]; x.wmax = L.wmax;
            x.kern = ct_find_kernel(L.format, isa);
            x.fp = L.fp;
            ct_layer_strides(x, ct_find_format(L.format), b->a_group);
            int ti = 0, ia = 0, ic = 0;
            for (int j = 0; j < x.n_jobs; ++j) {
                x.jobs[j] = b->jobs[j];
                const CtJob& jb = x.jobs[j];
                x.job_ti[j] = ti;
                x.item0[0][j] = ia;
                x.item0[2][j] = ic;
                ia += (int)((x.gu_mult * x.wq[jb.cls & 1] + x.gu_chunk - 1) / x.gu_chunk);
                ic += (x.n_embd + x.dn_chunk - 1) / x.dn_chunk;
                for (int i = 0; i < jb.n && ti < kCtMaxSlots; ++i) {
                    const int row = jb.row0 + i;
                    if (row < 0 || row >= kCtMaxSlots) continue;
                    x.ti_row[ti] = row;
                    x.ti_job[ti] = j;
                    x.ti_tok[ti] = std::clamp(b->slot[row] / std::max(1, x.top_k), 0,
                                              std::max(0, x.rows - 1));
                    ++ti;
                }
            }
            x.job_ti[x.n_jobs] = ti;
            x.item0[0][x.n_jobs] = ia;
            x.item0[2][x.n_jobs] = ic;
            x.n_tail = ti;
            /* The activation rows, once: signed codes, per-lane bias, and scales. */
            const int nas = x.n_embd / x.a_group;
            for (int r = 0; r < x.rows; ++r) {
                x.kern->prep(b->aq + (size_t)r * x.n_embd, x.n_embd,
                             x.a_q.data() + (size_t)r * x.a_str,
                             x.a_bias.data() + (size_t)r * (kCtMaxEmbd / 8));
                for (int s = 0; s < nas; ++s)
                    x.a_sc[(size_t)r * x.a_sc_str + s] = b->as[(size_t)r * nas + s];
                if (const CtFormat* cf = ct_find_format(L.format); cf && cf->scan_act) {
                    const int bad = cf->scan_act(b->aq + (size_t)r * x.n_embd, x.n_embd,
                                                 x.a_sc.data() + (size_t)r * x.a_sc_str);
                    if (bad > 0) {
                        x.nan_codes += (uint64_t)bad;
                        if (!x.nan_said) {
                            x.nan_said = true;
                            RAD_WARN("rank %d: cpu tail: layer %d token row %d: %d NaN activation codes (E4M3 "
                                     "S1111111) in the card's quantised input; the CPU carries NaN into that "
                                     "row's outputs, as the card's matrix unit does (said once a rank; the "
                                     "total is in the tail's stats line)", x.rank, x.layer, r, bad);
                        }
                    }
                }
            }
            x.n_items[0] = ia; x.n_items[1] = ti * x.epi_per; x.n_items[2] = ic;
            for (int p = 0; p < 3; ++p) x.base[p] = x.items[p].load(std::memory_order_relaxed);
            /* The test hook: one late answer, which the merge must survive. */
            if (x.stall_layer >= 0 && !x.stalled && x.rank == 0 && x.layer == x.stall_layer &&
                x.n_layers >= x.stall_after) {
                x.stalled = true;
                const int ms = x.stall_ms > 0 ? x.stall_ms
                                              : ct_late_ms(x, x.layers[(size_t)x.layer].format);
                RAD_WARN("rank %d: cpu tail TEST STALL (RADIANCE_CPU_TAIL_TEST_STALL): the workers "
                         "sleep %d ms at layer %d, mailbox %u", x.rank, ms, x.layer, seq);
                std::this_thread::sleep_for(std::chrono::milliseconds(ms));
            }
            x.last_go_ns.store(rad_mono_ns(), std::memory_order_release);
            x.go.store(seq, std::memory_order_seq_cst);
            if (x.sleepers.load(std::memory_order_seq_cst) > 0) futex_wake_all(&x.go);
        } else {
            auto idle = [&] {
                const uint64_t now = rad_mono_ns();
                const uint64_t last_go = x.last_go_ns.load(std::memory_order_acquire);
                if (now < last_go || now - last_go < x.idle_ns) return;
                x.sleepers.fetch_add(1, std::memory_order_seq_cst);
                while (x.go.load(std::memory_order_seq_cst) == last)
                    futex_wait(&x.go, last, 1000);
                x.sleepers.fetch_sub(1, std::memory_order_seq_cst);
            };
            if (!ct_wait(&x.go, [&] { return x.go.load(std::memory_order_acquire) != last; }, idle,
                         x.go_stop))
                return;
            if (x.go_stop.load(std::memory_order_acquire)) return;
            seq = x.go.load(std::memory_order_acquire);
        }
        last = seq;
        const int64_t wmax = x.wmax;
        const int n_embd = x.n_embd;
        const int ash = x.a_group == 256 ? 1 : 0;

        /* Phase A: gate_up, items of kGuChunk weight rows of one job. */
        for (;;) {
            const int64_t k = (int64_t)(x.items[0].fetch_add(1, std::memory_order_relaxed) - x.base[0]);
            if (k >= x.n_items[0]) break;
            int j = 0;
            while (j + 1 < x.n_jobs && x.item0[0][j + 1] <= k) ++j;
            const CtJob& jb = x.jobs[j];
            const int64_t fc = x.wq[jb.cls & 1];
            const int64_t n0 = (k - x.item0[0][j]) * x.gu_chunk;
            const int64_t n1 = std::min<int64_t>(n0 + x.gu_chunk, x.gu_mult * fc);
            const int nr = x.job_ti[j + 1] - x.job_ti[j];
            /* Rows [0, nr) of these are set here and the kernels read no others. */
            RAD_NOINIT const int8_t* aq[kCtMaxSlots];
            RAD_NOINIT const int32_t* abias[kCtMaxSlots];
            RAD_NOINIT const float* asc[kCtMaxSlots];
            for (int r = 0; r < nr; ++r) {
                const int t = x.ti_tok[x.job_ti[j] + r];
                aq[r] = x.a_q.data() + (size_t)t * x.a_str;
                abias[r] = x.a_bias.data() + (size_t)t * (kCtMaxEmbd / 8);
                asc[r] = x.a_sc.data() + (size_t)t * x.a_sc_str;
            }
            /* Every format's kernels set out[r * kCtChunkMax + n - n0] for r in [0, nr) and n in [n0, n1)
             * (n1 - n0 <= the format's chunk <= kCtChunkMax), and that is all that is read. */
            RAD_NOINIT float out[(size_t)kCtMaxSlots * kCtChunkMax];
            const CtRows ar{ aq, abias, asc, nr, ash };
            x.kern->gu(jb, n0, n1, x.gu_mult * fc, n_embd, ar, x.fp, out);
            for (int64_t n = n0; n < n1; ++n) {
                const int64_t col = (n / fc) * wmax + (n % fc);
                for (int r = 0; r < nr; ++r)
                    x.gbuf[(size_t)(x.job_ti[j] + r) * x.g_str + col] =
                        bfr(out[(size_t)r * kCtChunkMax + (size_t)(n - n0)]);
            }
        }
        barrier();

        /* Phase B: per tail row, the format's epilogue between the projections (silu(gate) * up, the
         * rotation and the int8 quantiser for the int8 and trellis forms), or per epi_chunk columns
         * of a tail row for a format whose epilogue is local to them. */
        for (;;) {
            const int64_t k = (int64_t)(x.items[1].fetch_add(1, std::memory_order_relaxed) - x.base[1]);
            if (k >= x.n_items[1]) break;
            const int64_t ti = k / x.epi_per;
            const int64_t fc = x.wq[x.jobs[x.ti_job[ti]].cls & 1];
            if (!x.epi_part) {
                x.epi(x, ti, fc);
                continue;
            }
            const int64_t c0 = (k % x.epi_per) * x.epi_chunk;
            if (c0 < fc) x.epi_part(x, ti, fc, c0, std::min<int64_t>(c0 + x.epi_chunk, fc));
        }
        barrier();

        /* Phase C: down, items of kDnChunk weight rows of one job, bf16 rows into the plane. */
        for (;;) {
            const int64_t k = (int64_t)(x.items[2].fetch_add(1, std::memory_order_relaxed) - x.base[2]);
            if (k >= x.n_items[2]) break;
            int j = 0;
            while (j + 1 < x.n_jobs && x.item0[2][j + 1] <= k) ++j;
            const CtJob& jb = x.jobs[j];
            const int64_t fc = x.wq[jb.cls & 1];
            const int64_t n0 = (k - x.item0[2][j]) * x.dn_chunk;
            const int64_t n1 = std::min<int64_t>(n0 + x.dn_chunk, n_embd);
            const int nr = x.job_ti[j + 1] - x.job_ti[j];
            RAD_NOINIT const int8_t* aq[kCtMaxSlots];      /* as in phase A: rows [0, nr) */
            RAD_NOINIT const int32_t* abias[kCtMaxSlots];
            RAD_NOINIT const float* asc[kCtMaxSlots];
            for (int r = 0; r < nr; ++r) {
                const int ti = x.job_ti[j] + r;
                aq[r] = x.q_q.data() + (size_t)ti * x.q_str;
                abias[r] = x.q_bias.data() + (size_t)ti * x.q_bias_str;
                asc[r] = x.q_sc.data() + (size_t)ti * x.q_sc_str;
            }
            RAD_NOINIT float out[(size_t)kCtMaxSlots * kCtChunkMax];   /* as in phase A */
            const CtRows ar{ aq, abias, asc, nr, 0 };
            x.kern->dn(jb, n0, n1, n_embd, fc, ar, x.fp, out);
            for (int64_t n = n0; n < n1; ++n)
                for (int r = 0; r < nr; ++r)
                    x.plane[(size_t)x.ti_row[x.job_ti[j] + r] * n_embd + n] =
                        rad_f32_to_bf16(out[(size_t)r * kCtChunkMax + (size_t)(n - n0)]);
        }
        barrier();

        if (id == 0) {
            _mm_sfence();
            __atomic_store_n(x.done, seq, __ATOMIC_RELEASE);
            const uint64_t t1 = rad_mono_ns();
            ++x.n_layers;
            x.n_jobs_tot += (uint64_t)x.n_jobs;
            x.n_rows_tot += (uint64_t)x.n_tail;
            for (int j = 0; j < x.n_jobs; ++j) {
                const int64_t fc = x.wq[x.jobs[j].cls & 1];
                const CtFormat* lf = ct_find_format(x.layers[(size_t)std::clamp(x.layer, 0, kCtMaxLayers - 1)].format);
                x.bytes_tot += (uint64_t)(lf && lf->expert_bytes ? lf->expert_bytes(fc, n_embd)
                                          : (2 * fc * n_embd + (int64_t)n_embd * fc) * 33 / 32);
            }
            x.busy_us += (double)(t1 - t0) * 1e-3;
            if (t1 - x.last_log_ns > 20000000000ull) {
                x.last_log_ns = t1;
                const double rel = x.hst->sum_r2 > 0 ? std::sqrt(x.hst->sum_d2 / x.hst->sum_r2) : 0;
                RAD_INFO("rank %d: cpu tail: %llu layers, %.2f experts and %.2f rows a layer, "
                         "%.1f us a layer, %.1f GB/s; merge timeouts %llu; idle sleeps %llu, "
                         "late wakes %llu%s",
                         x.rank, (unsigned long long)x.n_layers,
                         (double)x.n_jobs_tot / (double)x.n_layers,
                         (double)x.n_rows_tot / (double)x.n_layers, x.busy_us / (double)x.n_layers,
                         x.busy_us > 0 ? (double)x.bytes_tot / (x.busy_us * 1e3) : 0.0,
                         (unsigned long long)x.hst->timeouts, (unsigned long long)x.t0_sleeps,
                         (unsigned long long)x.t0_late, x.nan_codes ? fmt("; NaN activation codes %llu", (unsigned long long)x.nan_codes).c_str() : "");
                if (x.check)
                    RAD_INFO("rank %d: cpu tail check: %llu rows against the card, rel l2 %.3e, "
                             "max abs %.3e", x.rank, (unsigned long long)x.hst->checked_rows, rel,
                             x.hst->max_abs);
            }
        }
    }
}

namespace {
/* Active tail instances that took a slice: the node they sit on and their slot among that node's. */
std::mutex g_place_mu;
std::map<const CtState*, std::pair<int, int>> g_place;

/* The default placement for `x` (its card is `device`): fills x.cpus and logs it. Nothing to do
 * when RADIANCE_CPU_TAIL_CPU0 or a hybrid host's core lists decide. */
void ct_choose_cpus(CtState& x, int device) {
    x.cpus.clear();
    if (env_int("RADIANCE_CPU_TAIL_CPU0", -1) >= 0 || !ct_hybrid_cpus().empty()) return;
    CtTopo t;
    cpu_set_t as;
    CPU_ZERO(&as);
    if (sched_getaffinity(0, sizeof as, &as) == 0)
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &as)) t.allowed.push_back(c);
    char bus[64] = {0};
    if (rad_ct_pci_bus_id(device, bus, (int)sizeof bus) == 0) t.node = ct_pci_numa_node(bus);
    if (t.node >= 0) {
        std::ifstream f("/sys/devices/system/node/node" + std::to_string(t.node) + "/cpulist");
        std::string s;
        std::getline(f, s);
        t.node_cpus = ct_parse_cpulist(s);
    }
    for (int c : t.allowed) {
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
        std::string s;
        std::getline(f, s);
        const std::vector<int> sib = ct_parse_cpulist(s);
        t.core[c] = sib.empty() ? c : *std::min_element(sib.begin(), sib.end());
    }
    int slot = 0;
    {
        std::lock_guard<std::mutex> lk(g_place_mu);
        g_place.erase(&x);
        for (const auto& kv : g_place)
            if (kv.second.first == t.node) slot = std::max(slot, kv.second.second + 1);
        g_place[&x] = { t.node, slot };
    }
    std::string how;
    x.cpus = ct_place_cpus(t, slot, x.nthr, &how);
    std::string list;
    int pinned = 0;
    for (int c : x.cpus) {
        if (c < 0) continue;
        list += (list.empty() ? "" : ",") + std::to_string(c);
        ++pinned;
    }
    if (pinned < x.nthr)
        RAD_WARN("rank %d: cpu tail: only %d of %d workers have a CPU of their own (%zu allowed CPUs, "
                 "%d slot(s) before this rank); the rest run wherever the process may",
                 x.rank, pinned, x.nthr, t.allowed.size(), slot);
    RAD_INFO("rank %d: cpu tail: workers on CPUs %s (%s)", x.rank, list.empty() ? "none" : list.c_str(),
             how.c_str());
}
}  // namespace

void Ctx::ct_open(const uint64_t* lo, const uint64_t* hi, int n) {
    if (ct_ || device_is_host()) return;
#if !(defined(RAD_HAVE_HIP) && RAD_HAVE_HIP)
    /* The post/merge kernels are HIP-only. */
    (void)lo; (void)hi; (void)n;
#else
    if (ct_isa() == 0) {
        RAD_WARN("rank %d: cpu tail off: no usable kernel level (the host has no AVX2 + FMA, or "
                 "RADIANCE_CPU_TAIL_ISA asks for one it lacks)", rank_);
        return;
    }
    RAD_INFO("rank %d: cpu tail: %s kernels", rank_,
             ct_isa() == 2   ? "AVX-512 VNNI"
             : ct_isa() == 1 ? "AVX-VNNI (256-bit)"
             : ct_isa() == kCtLvScalar ? "scalar reference"
                             : "AVX2 (no VNNI)");
    auto x = std::make_unique<CtState>();
    x->rank = rank_;
    x->nthr = std::clamp(env_int("RADIANCE_CPU_TAIL_THREADS", 7), 1, 32);
    x->cap = std::clamp(env_int("RADIANCE_CPU_TAIL_MAX", kCtMaxJobs), 0, kCtMaxJobs);
    x->check = env_int("RADIANCE_CPU_TAIL_CHECK", 0) != 0;
    x->idle_ns = (uint64_t)std::max(1, env_int("RADIANCE_CPU_TAIL_IDLE_MS", 50)) * 1000000ull;
    x->stall_layer = env_int("RADIANCE_CPU_TAIL_TEST_STALL", -1);
    x->stall_after = (uint64_t)std::max(0, env_int("RADIANCE_CPU_TAIL_TEST_STALL_AFTER", 20000));
    const int watchdog_ms = env_int("RADIANCE_CPU_TAIL_WATCHDOG_MS", 2000);
    x->max_timeouts = std::max(1, env_int("RADIANCE_CPU_TAIL_MAX_TIMEOUTS", 3));
    x->rescue = env_int("RADIANCE_CPU_TAIL_RESCUE", 0) != 0;
    for (int i = 0; i < n && x->pools.n < kCtMaxPools; ++i) {
        if (hi[i] <= lo[i]) continue;
        x->pools.lo[x->pools.n] = lo[i];
        x->pools.hi[x->pools.n] = hi[i];
        ++x->pools.n;
    }
    if (x->pools.n == 0) return;
    if (rad_dev_set(device_) < 0) return;
    x->limit = ct_watchdog_ticks(watchdog_ms, rad_ct_wall_clock_khz(device_), &x->wall_khz);
    x->rescue_limit = ct_watchdog_ticks(env_int("RADIANCE_CPU_TAIL_RESCUE_MS", 5000),
                                        rad_ct_wall_clock_khz(device_));
    x->box   = (CtBox*)rad_dev_alloc((int64_t)sizeof(CtBox), RAD_MEM_HOST_PINNED);
    x->done  = (uint32_t*)rad_dev_alloc(64, RAD_MEM_HOST_PINNED);
    x->plane = (uint16_t*)rad_dev_alloc((int64_t)kCtMaxSlots * kCtMaxEmbd * 2, RAD_MEM_HOST_PINNED);
    x->maps  = (void**)rad_dev_alloc((int64_t)kCtMaxLayers * kCtMaxNe * 4 * 8, RAD_MEM_HOST_PINNED);
    x->hst   = (CtStats*)rad_dev_alloc((int64_t)sizeof(CtStats), RAD_MEM_HOST_PINNED);
    x->ctl   = (CtCtl*)rad_dev_alloc((int64_t)sizeof(CtCtl), RAD_MEM_DEVICE);
    x->fb    = (float*)rad_dev_alloc((int64_t)kCtMaxSlots * 2 * kCtFbFf * 4, RAD_MEM_DEVICE);
    const bool ok = x->box && x->done && x->plane && x->maps && x->hst && x->ctl && x->fb &&
                    rad_dev_device_ptr(x->box) == (void*)x->box &&
                    rad_dev_device_ptr((void*)(uintptr_t)x->pools.lo[0]) ==
                        (void*)(uintptr_t)x->pools.lo[0] &&
                    rad_memset_async(x->ctl, 0, sizeof(CtCtl), stream_) >= 0 &&
                    rad_stream_sync(stream_) >= 0;
    if (!ok) {
        RAD_WARN("rank %d: cpu tail off: no pinned memory for it, or the card does not address "
                 "the host pool at its host address", rank_);
        ct_free(*x);
        return;
    }
    std::memset((void*)x->box, 0, sizeof(CtBox));
    std::memset(x->done, 0, 64);
    std::memset(x->plane, 0, (size_t)kCtMaxSlots * kCtMaxEmbd * 2);
    std::memset((void*)x->maps, 0, (size_t)kCtMaxLayers * kCtMaxNe * 4 * 8);
    std::memset((void*)x->hst, 0, sizeof(CtStats));
    x->layers.resize(kCtMaxLayers);
    /* Sized for the widest form any format asks for (CtFormat: act_mul, max_ff, a_group, q_group). */
    x->a_q.assign((size_t)kCtMaxRows * kCtMaxEmbd * kCtActMulMax, 0);
    x->a_bias.assign((size_t)kCtMaxRows * (kCtMaxEmbd / 8), 0);
    x->a_sc.assign((size_t)kCtMaxRows * (kCtMaxEmbd / 32), 0.f);
    x->gbuf.assign((size_t)kCtMaxSlots * kCtWideFf, 0.f);
    x->q_q.assign((size_t)kCtMaxSlots * kCtWideFf * kCtActMulMax, 0);
    x->q_bias.assign((size_t)kCtMaxSlots * (kCtWideFf / 8), 0);
    x->q_sc.assign((size_t)kCtMaxSlots * (kCtWideFf / 32), 0.f);
    x->last_log_ns = rad_mono_ns();
    x->group_key = registry_;
    x->group_dead = ct_group_dead_acquire(x->group_key);
    CtState* xs = x.get();
    RAD_INFO("rank %d: cpu tail armed (each layer in the form it binds as: int8 rotated, IQR-V4 trellis or MXFP4): %d workers once a layer binds, at "
             "most %d experts a layer%s, %d pool range(s), "
             "workers block after %llu ms idle, watchdog %llu ms (%llu kHz wall clock) then the "
             "card recomputes, off after %d timeouts%s",
             rank_, xs->nthr, xs->cap, xs->check ? ", CHECK mode (the card computes them too)" : "",
             xs->pools.n, (unsigned long long)(xs->idle_ns / 1000000ull),
             xs->limit / xs->wall_khz, xs->wall_khz, xs->max_timeouts,
             xs->stall_layer >= 0 ? fmt(", TEST STALL armed at layer %d after %llu layers",
                                        xs->stall_layer, (unsigned long long)xs->stall_after).c_str()
                                  : "");
    if (xs->rescue)
        RAD_INFO("rank %d: cpu tail: RADIANCE_CPU_TAIL_RESCUE=1: formats with no on-card recompute "
                 "yet are served; their merge waits up to %llu ms for the CPU, and a CPU later than "
                 "that fails the running requests", rank_,
                 xs->rescue_limit / xs->wall_khz);
    ct_ = std::move(x);
#endif
}

void Ctx::ct_free(CtState& x) {
    for (void* p : { (void*)x.box, (void*)x.done, (void*)x.plane, (void*)x.maps, (void*)x.hst })
        if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
    if (x.ctl) rad_dev_free(x.ctl, RAD_MEM_DEVICE);
    if (x.fb) rad_dev_free(x.fb, RAD_MEM_DEVICE);
}

void Ctx::ct_close() {
    if (!ct_) return;
    CtState& x = *ct_;
    if (stream_) rad_stream_sync(stream_);
    if (lane1_) rad_stream_sync(lane1_);
    ct_stop_workers(x);
    if (x.n_layers) {
        const double rel = x.hst->sum_r2 > 0 ? std::sqrt(x.hst->sum_d2 / x.hst->sum_r2) : 0;
        RAD_INFO("rank %d: cpu tail: %llu layers, %.2f experts a layer, %.1f us a layer, merge "
                 "timeouts %llu; check rows %llu rel l2 %.3e max abs %.3e", x.rank,
                 (unsigned long long)x.n_layers, (double)x.n_jobs_tot / (double)x.n_layers,
                 x.busy_us / (double)x.n_layers, (unsigned long long)x.hst->timeouts,
                 (unsigned long long)x.hst->checked_rows, rel, x.hst->max_abs);
    }
    ct_group_dead_release(x.group_key, x.group_dead);
    {
        std::lock_guard<std::mutex> lk(g_place_mu);
        g_place.erase(&x);
    }
    ct_free(x);
    ct_.reset();
}

namespace {
/* The reasons past ct_post_refusal's numbers: the pass's buffers (Ctx::ct_post), then
 * Ctx::ct_bind's per expert, kCtWhyBind + 0..7 (6: no on-card recompute and no rescue switch, 7: no
 * kernel at the host's level). One bit each in CtState::told. */
constexpr int kCtWhyBufs = kCtPostLimits + 1;
constexpr int kCtWhyBind = kCtPostLimits + 2;
constexpr int kCtWhyWait = kCtPostLimits + 10;
static_assert(kCtWhyWait < 32 && kCtWhyBind + 7 < kCtWhyWait, "CtState::told has a bit a reason");

/* True the first time this rank meets reason `no`: a reason is said once. */
bool ct_first(CtState& x, int no) {
    const uint32_t bit = 1u << no;
    if (x.told & bit) return false;
    x.told |= bit;
    return true;
}
}  // namespace

int ct_post_refusal(const RadCpuTail& d, std::string* why) {
    const long long l = d.layer, r = d.rows, k = d.top_k, ne = d.n_reg, e = d.n_embd,
                    ag = d.a_group, w = d.wmax, q0 = d.wq[0], q1 = d.wq[1];
    /* The line is made only when asked for: a refused layer is refused at every issue. */
    auto no = [why](int n, auto&& say) {
        if (why) *why = say();
        return n;
    };
    if (l < 0 || l >= kCtMaxLayers)
        return no(1, [&] {
            return fmt("layer %lld is outside [0, kCtMaxLayers %d)", l, kCtMaxLayers);
        });
    if (r <= 0 || r > kCtMaxRows)
        return no(2, [&] { return fmt("rows %lld is outside [1, kCtMaxRows %d]", r, kCtMaxRows); });
    if (r * k > kCtMaxSlots)
        return no(3, [&] {
            return fmt("rows %lld x top_k %lld = %lld > kCtMaxSlots %d", r, k, r * k, kCtMaxSlots);
        });
    if (ne <= 0 || ne > kCtMaxNe)
        return no(4, [&] { return fmt("n_reg %lld is outside [1, kCtMaxNe %d]", ne, kCtMaxNe); });
    const CtFormat* cf = ct_find_format(d.format);
    if (!cf)
        return no(15, [&] { return fmt("expert format %d has no CPU kernel", (int)d.format); });
    const long long max_embd = cf->max_embd > 0 ? cf->max_embd : kCtMaxEmbd;
    const long long max_ff = cf->max_ff > 0 ? cf->max_ff : kCtMaxFf;
    if (e > max_embd)
        return no(5, [&] { return fmt("n_embd %lld > %s %lld", e,
                                          cf->max_embd > 0 ? "the format's widest" : "kCtMaxEmbd", max_embd); });
    if (e % 128)
        return no(6, [&] { return fmt("n_embd %lld is not a multiple of 128", e); });
    if (cf->a_group > 0 ? ag != cf->a_group : (ag != 128 && ag != 256))
        return no(7, [&] {
            return cf->a_group > 0 ? fmt("a_group %lld is not the %d the format reads", ag, cf->a_group)
                                   : fmt("a_group %lld is neither 128 nor 256", ag);
        });
    if (e % ag)
        return no(8, [&] { return fmt("n_embd %lld is not a multiple of a_group %lld", e, ag); });
    if (w > max_ff)
        return no(9, [&] { return fmt("wmax %lld > %s %lld", w,
                                          cf->max_ff > 0 ? "the format's widest" : "kCtMaxFf", max_ff); });
    if (q0 % 128 || q1 % 128)
        return no(10, [&] {
            return fmt("class widths %lld and %lld are not multiples of 128", q0, q1);
        });
    if (!d.parts)
        return no(11, [&] { return fmt("layer %lld passed no expert handles", l); });
    /* The merge's on-card fallback bounds a layer only for a format it recomputes. */
    if (cf->card_fallback && e > kCtFbEmbd)
        return no(12, [&] {
            return fmt("n_embd %lld > kCtFbEmbd %d, the widest the merge's on-card fallback serves",
                       e, kCtFbEmbd);
        });
    if (cf->card_fallback && w > kCtFbFf)
        return no(13, [&] {
            return fmt("wmax %lld > kCtFbFf %d, the widest expert class on a rank the merge's "
                       "on-card fallback serves; more ranks narrow it", w, kCtFbFf);
        });
    if (q0 > w || q1 > w)
        return no(14, [&] {
            return fmt("class widths %lld and %lld are not within wmax %lld", q0, q1, w);
        });
    return 0;
}

void ct_layer_bind(CtLayer& L, bool all, int64_t n_ok) {
    if (!all) return;
    L.bound = true;
    L.n_ok = n_ok;
}

/* The layer's map from expert place to its four table entries; false until every table is bound,
 * and `n_ok` the experts it serves. Host memory only, so it may run inside a recorded pass. An
 * expert whose weights the CPU cannot read stays on the card (a null entry): once the layer binds,
 * the first such reason is said once a rank with the count, and when it is every expert, that the
 * layer is not posted (ct_layer_posts). */
bool Ctx::ct_bind(int layer, const RadCpuTail& d, int64_t* n_ok) {
    CtState& x = *ct_;
    void** map = x.maps + (size_t)layer * kCtMaxNe * 4;
    bool all = true;
    static const char* const kPart[4] = { "gate_up codes", "gate_up scales", "down codes",
                                          "down scales" };
    int64_t n_off = 0;
    int off_no = 0;
    std::string off_why;
    auto off = [&](int no, int64_t e, int k, auto&& say) {
        ++n_off;
        if (!off_no && !((x.told >> (kCtWhyBind + no)) & 1u)) {
            off_no = kCtWhyBind + no;
            off_why = fmt("expert %lld's %s: %s", (long long)e, k >= 0 ? kPart[k] : "weights",
                          say().c_str());
        }
    };
    /* What holds for every expert of the format: a kernel at the host's level, and a way to answer
     * a late CPU (the card's recompute, or the rescue switch). */
    const CtFormat* cf = ct_find_format(d.format);
    int fmt_no = 0;
    std::string fmt_why;
    if (!cf || !ct_find_kernel(d.format, ct_isa())) {
        fmt_no = 7;
        fmt_why = fmt("no CPU kernel for expert format %d at level %d (RADIANCE_CPU_TAIL_ISA)",
                      (int)d.format, ct_isa());
    } else if (!cf->card_fallback && !x.rescue) {
        fmt_no = 6;
        fmt_why = fmt("format '%s' has no on-card recompute for a late CPU yet, so it is opt-in: "
                      "RADIANCE_CPU_TAIL_RESCUE=1 serves it, and a CPU later than "
                      "RADIANCE_CPU_TAIL_RESCUE_MS then fails the running requests", cf->name);
    }
    for (int64_t e = 0; e < d.n_reg; ++e) {
        void** ent[4] = {};
        int32_t part_slots[4] = { -1, -1, -1, -1 };
        CtFmtParams ef;
        const int64_t fc = d.wq[e & 1];
        bool usable = fc > 0 && d.n_embd > 0 && program_ != nullptr && fmt_no == 0;
        if (fmt_no) off(fmt_no, e, -1, [&] { return fmt_why; });
        else if (!usable)
            off(0, e, -1, [&] {
                return fmt("class width %lld, n_embd %lld%s", (long long)fc, (long long)d.n_embd,
                           program_ ? "" : ", no program");
            });
        for (int k = 0; k < 4 && usable; ++k) {
            const rad_weight w = d.parts[e * 4 + k];
            if (!w || (size_t)w >= wmemb_head_.size() || wmemb_head_[w] < 0 ||
                (size_t)w >= program_->weights.size()) {
                usable = false;
                off(1, e, k, [&] {
                    return fmt("weight %u is not in a weight table", (unsigned)w);
                });
                break;
            }
            /* The format's own view of how the weight is stored (int8: plain row-major codes and
             * bf16 1x128 scales; the others read what their layout hook made). */
            const WeightInfo& wi = program_->weights[(size_t)w];
            std::string why;
            if (const int no = cf->bind_part(wi, k, fc, d.n_embd, &ef, &why)) {
                usable = false;
                off(no, e, k, [&] { return why; });
                break;
            }
            /* A weight read by two ops is in two tables (MoeQ's moe_gemm_q and the fused
             * moe_gemm_q_gated or moe_gemm_q_relu2_fp8 list one run of gate_up); the mover keeps
             * the entry current in every table that has been made. The chain holds the newest
             * member first. */
            int32_t chain[4];
            int nt = 0;
            for (int32_t mi = wmemb_head_[w]; mi >= 0; mi = wmemb_[(size_t)mi].next) {
                if (nt < 4) chain[nt] = mi;
                ++nt;
            }
            if (nt > 2) {
                usable = false;
                off(5, e, k, [&] { return std::string("in more than two weight tables"); });
                break;
            }
            /* Of the tables that list the weight, the one made first that exists now: a table is
             * made at its op's first issue, and a pass the tail posts issues the plain form while
             * a pass it leaves issues the fused one, so the plain table may never be made. */
            bool made[2] = { false, false };
            for (int i = 0; i < nt; ++i) {
                const WeightTable& ti = wtabs_[(size_t)wmemb_[(size_t)chain[i]].slot];
                made[i] = ti.dev && ti.checked;
            }
            const int pick = ct_pick_made(made, nt);
            if (pick < 0) { all = false; usable = false; break; }
            const WMemb& m = wmemb_[(size_t)chain[pick]];
            const WeightTable& t = wtabs_[(size_t)m.slot];
            ent[k] = (void**)t.dev + m.entry;
            part_slots[k] = m.slot;
        }
        /* Every expert of a layer is stored in the one form its kernels were told. */
        if (usable) {
            CtLayer& Ly = x.layers[(size_t)layer];
            if (!Ly.fp_set) {
                Ly.fp = ef;
                Ly.fp_set = true;
            } else if (Ly.fp.gu_word != ef.gu_word || Ly.fp.dn_word != ef.dn_word) {
                usable = false;
                off(3, e, -1, [&] {
                    return fmt("stored in another form than the layer's first expert (0x%x against "
                               "0x%x)", (unsigned)ef.gu_word, (unsigned)Ly.fp.gu_word);
                });
            }
        }
        if (usable) {
            ++*n_ok;
            std::vector<int32_t>& sl = x.layers[(size_t)layer].slots;
            for (int k = 0; k < 4; ++k)
                if (part_slots[k] >= 0 && std::find(sl.begin(), sl.end(), part_slots[k]) == sl.end())
                    sl.push_back(part_slots[k]);
        }
        for (int k = 0; k < 4; ++k)
            __atomic_store_n(&map[e * 4 + k], usable ? (void*)ent[k] : nullptr, __ATOMIC_RELAXED);
    }
    /* A table not made yet is no reason: the layer binds at a later issue and is counted then. */
    if (all && off_no && ct_first(x, off_no)) {
        if (*n_ok == 0)
            RAD_WARN("rank %d: cpu tail: layer %d stays on the card: none of its %lld experts can "
                     "be served: %s (said once a rank and reason)", x.rank, layer,
                     (long long)d.n_reg, off_why.c_str());
        else
            RAD_WARN("rank %d: cpu tail: layer %d binds, but %lld of %lld experts stay on the "
                     "card: %s (said once a rank and reason)", x.rank, layer, (long long)n_off,
                     (long long)d.n_reg, off_why.c_str());
    }
    return all;
}

/* table_refresh's patch walk for ct_post, which runs ahead of the GEMM that owns the table: an
 * entry that has no pointer yet (a file-tier unit the stager has not staged) is written null, so
 * ct_post leaves that expert on the card, instead of failing the step; those still-null entries
 * remain in t.pend so the GEMM's own refresh after the stager patches them again, while tables
 * whose entries all resolved non-null clear t.full/t.pend so subsequent taped plays skip them. */
int Ctx::ct_refresh_live(WeightTable& t) {
    if (!t.checked || !t.dev) return RAD_OK;
    WtabBatch own;
    WtabBatch& b = wtab_gather_ ? wtab_acc_ : own;
    const size_t slot = (size_t)(&t - wtabs_.data());
    std::vector<int32_t> still_null;
    auto one = [&](int64_t e) -> int {
        if (e < 0 || e >= t.n) return RAD_OK;
        void* p = resolve_weight((rad_weight)(t.first + e));   /* null: not staged yet */
        if (!p) still_null.push_back((int32_t)e);
        return wtab_append(b, slot, e, p);
    };
    if (t.full) {
        for (int64_t e = 0; e < t.n; ++e) RAD_TRY(one(e));
    } else {
        for (int32_t e : t.pend) RAD_TRY(one(e));
    }
    if (!wtab_gather_) RAD_TRY(wtab_dispatch(b));
    t.full = false;
    t.pend = std::move(still_null);
    return RAD_OK;
}

/* One weight table brought up to the mover's residency ahead of the post, recorded on a tape as a
 * kTapeCtTable step (the play refreshes the same table again). */
int Ctx::ct_refresh_slot(int32_t slot) {
    if (slot < 0 || (size_t)slot >= wtabs_.size()) return RAD_OK;
    WeightTable& t = wtabs_[(size_t)slot];
    if (rec_) {
        tape_cut();
        TapeStep st;
        st.kind = kTapeCtTable;
        st.lane = (uint8_t)lane_;
        st.opd = 1;
        st.a = slot;
        st.b = 0;
        rec_->steps.push_back(st);
        tape_pause(true);
    }
    int rc = RAD_OK;
    if (t.full || !t.pend.empty()) rc = ct_refresh_live(t);
    if (rec_) tape_pause(false);
    return rc;
}

int Ctx::ct_post(const RadCpuTail* d) {
    if (!ct_ || !d) return 0;
    CtState& x = *ct_;
    /* Outside what the merge's fallback serves: the layer stays on the card, and the first layer
     * refused for a reason says it. */
    if (const int no = ct_post_refusal(*d, nullptr)) {
        std::string why;
        if (ct_first(x, no) && ct_post_refusal(*d, &why))
            RAD_WARN("rank %d: cpu tail: layer %d stays on the card: %s (said once a rank and "
                     "reason)", rank_, d->layer, why.c_str());
        return 0;
    }
    CtLayer& L = x.layers[(size_t)d->layer];
    if (!L.seen) {
        L.wq[0] = d->wq[0]; L.wq[1] = d->wq[1]; L.wmax = d->wmax;
        L.format = d->format;
        L.seen = true;
    }
    if (!L.bound) {
        L.slots.clear();
        int64_t n_ok = 0;
        const bool all = ct_bind(d->layer, *d, &n_ok);
        ct_layer_bind(L, all, n_ok);
        if (!L.bound) {
            /* Before the GEMMs' first issue: the pass stays on the card, and no recording of it is
             * kept (the next issue refreshes and posts; see ct_unready_). */
            ct_unready_ = true;
            if (++L.unready == kCtWaitWarn && ct_first(x, kCtWhyWait))
                RAD_WARN("rank %d: cpu tail: layer %d still waits for its GEMM tables after %d "
                         "posts: no table that lists its weights has been made (said once a rank "
                         "and reason)", rank_, d->layer, kCtWaitWarn);
            return 0;
        }
        if (ct_layer_posts(L) && !x.started) {
            x.started = true;
            CtState* xs = &x;
            ct_choose_cpus(*xs, device_);
            for (int i = 0; i < xs->nthr; ++i) xs->thr.emplace_back([xs, i] { ct_worker(*xs, i); });
            RAD_INFO("rank %d: cpu tail: %d workers started at layer %d", rank_, xs->nthr,
                     d->layer);
        }
    }
    /* No expert of this layer can be served (ct_bind said why): the layer stays on the card as if
     * the tail were off, its routed GEMM in whichever form it would take. */
    if (!ct_layer_posts(L)) return 0;
    /* A format with no on-card recompute (served only under the rescue switch): this layer's merge,
     * the next one issued, goes without the fallback's buffer and waits up to the rescue limit. */
    const CtFormat* cf = ct_find_format(L.format);
    x.no_fb = cf && !cf->card_fallback;
    /* The card's entries as the mover has them now, not as the last pass left them (an expert
     * promoted out of the pool since may have its old slot refilled): a table is otherwise
     * refreshed only at its GEMM's issue, after this post. A host step on a tape (kTapeCtTable).
     * A file-tier entry not staged yet reads null: that expert stays on the card. */
    for (int32_t slot : L.slots) RAD_TRY(ct_refresh_slot(slot));
    int32_t* eoff = (int32_t*)buf_ptr(d->eoff);
    int32_t* sorted = (int32_t*)buf_ptr(d->sorted);
    int32_t* inv = d->inv ? (int32_t*)buf_ptr(d->inv) : nullptr;
    const char* aq = (const char*)buf_ptr(d->aq);
    const char* as = (const char*)buf_ptr(d->as);
    if (!eoff || !sorted || !aq || !as || (d->inv && !inv)) {
        if (ct_first(x, kCtWhyBufs))
            RAD_WARN("rank %d: cpu tail: layer %d stays on the card: the pass's %s buffer has no "
                     "address (said once a rank and reason)", rank_, d->layer,
                     !eoff ? "eoff" : !sorted ? "sorted" : !aq ? "aq" : !as ? "as" : "inv");
        return 0;
    }
    const int64_t n_as = d->n_embd / d->a_group;
    if (rad_ct_post_launch(eoff, sorted, inv, (int)(d->rows * d->top_k), (int)d->n_reg,
                           (void* const*)(x.maps + (size_t)d->layer * kCtMaxNe * 4), x.pools,
                           (const int8_t*)(aq + d->r0 * d->n_embd),
                           (const float*)(as + d->r0 * n_as * 4), (int)d->rows, (int)d->n_embd,
                           (int)n_as, (int)d->top_k, x.cap, x.check, x.box, x.done, x.ctl, d->layer,
                           (int)d->wq[0], (int)d->wq[1], (int)d->wmax, (void*)cur_stream()))
        return RAD_E_DEVICE;
    return 1;
}

int Ctx::ct_merge(rad_buf edn, int64_t n_embd) {
    if (!ct_) return RAD_OK;
    CtState& x = *ct_;
    uint16_t* y = (uint16_t*)buf_ptr(edn);
    if (!y) return RAD_E_INVAL;
    if (rad_ct_merge_launch(x.ctl, x.done, x.plane, y, (int)n_embd, x.check, x.hst, x.box,
                            x.no_fb ? nullptr : x.fb, x.no_fb ? x.rescue_limit : x.limit,
                            x.max_timeouts, (void*)cur_stream()))
        return RAD_E_DEVICE;
    return RAD_OK;
}

void Ctx::ct_kick() {
    CtState& x = *ct_;
    x.eng_idle.store(0);
    x.kick.fetch_add(1);
    if (x.t0_sleeping.load()) futex_wake_all(&x.kick);
}

void Ctx::ct_idle() {
    if (!ct_) return;
    CtState& x = *ct_;
    if (!x.eng_idle.load()) {
        x.idle_since_ns.store(rad_mono_ns());
        x.eng_idle.store(1);
    }
}

/* Reconciles this rank's `hst->dead` with its engine's shared `group_dead` so sibling TP ranks of
 * the same engine stay on the same path without poisoning unrelated engines in a fleet process.
 * Returns true once when a peer rank switched off first and this rank must write `ctl->dead`. */
bool ct_poll_dead(CtState& x) {
    auto* gdead = x.group_dead.get();
    if (!x.dead_told && __atomic_load_n(&x.hst->dead, __ATOMIC_ACQUIRE)) {
        x.dead_told = true;
        const unsigned long long t = __atomic_load_n(&x.hst->timeouts, __ATOMIC_RELAXED);
        RAD_ERR("rank %d: cpu tail: %llu merge timeouts; the tail is off for this engine "
                "(pure GPU path from here on)", x.rank, t);
        if (gdead) gdead->store(1, std::memory_order_release);
        return false;
    }
    if (!x.dead_told && gdead && gdead->load(std::memory_order_acquire)) {
        x.dead_told = true;
        return true;
    }
    return false;
}

int ct_late_ms(const CtState& x, int format) {
    const CtFormat* cf = ct_find_format(format);
    const unsigned long long lim = cf && !cf->card_fallback ? x.rescue_limit : x.limit;
    return (int)(lim / x.wall_khz) + 500;
}

bool ct_poll_timeouts(CtState& x) {
    const unsigned long long t = __atomic_load_n(&x.hst->timeouts, __ATOMIC_ACQUIRE);
    if (t == x.told_timeouts) return false;
    const uint32_t lost = __atomic_load_n(&x.hst->lost, __ATOMIC_RELAXED);
    const bool rows_lost = lost != x.told_lost;
    const std::string more = t - x.told_timeouts > 1
        ? fmt("; %llu events since the last step", t - x.told_timeouts) : std::string();
    const double waited = (double)x.hst->wait_ticks / (double)x.wall_khz;
    const unsigned long long limit = x.hst->limit_ticks / x.wall_khz;
    if (rows_lost)
        RAD_ERR("rank %d: cpu tail: the merge at layer %d waited %.0f ms for the CPU workers (limit "
                "%llu ms, RADIANCE_CPU_TAIL_RESCUE_MS) and the card has no recompute for this form: the rows of "
                "its %u CPU experts are missing, so the running requests are failed (event %llu of "
                "%d before the tail switches off%s)", x.rank, x.hst->err_layer, waited, limit,
                x.hst->fallback_jobs, t, x.max_timeouts, more.c_str());
    else
        RAD_WARN("rank %d: cpu tail: the merge at layer %d waited %.0f ms for the CPU workers (limit "
                 "%llu ms); the card %s its %u CPU experts, the step's output is unaffected (event "
                 "%llu of %d before the tail switches off%s)", x.rank, x.hst->err_layer, waited,
                 limit, x.check ? "computes all rows in check mode, so also those of" : "recomputed",
                 x.hst->fallback_jobs, t, x.max_timeouts, more.c_str());
    x.told_timeouts = t;
    x.told_lost = lost;
    return rows_lost;
}

/* After a step's collect: one line per merge that ran past its limit, one ERR when the tail switched
 * itself off. True when rows were lost (ct_poll_timeouts). */
bool Ctx::ct_poll() {
    if (!ct_) return false;
    CtState& x = *ct_;
    /* A step was just collected, so the one issued behind it is starting on the card: keep the
     * mailbox watched (a kick at issue alone can be older than idle_ns when the step ahead of it
     * ran long, e.g. a prefill chunk). */
    ct_kick();
    const bool rows_lost = ct_poll_timeouts(x);
    if (ct_poll_dead(x)) {
        if (rad_memset_async(&x.ctl->dead, 1, sizeof(uint32_t), stream_) < 0)
            RAD_ERR("rank %d: cpu tail: could not switch this rank off with the other (memset failed)", rank_);
        else
            RAD_ERR("rank %d: cpu tail: another rank switched its tail off; this rank is off too for "
                    "this engine (pure GPU path from here on)", rank_);
    }
    return rows_lost;
}

}  /* namespace rad */
