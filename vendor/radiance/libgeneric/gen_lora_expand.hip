/* gen_lora_expand.hip -- lora_expand, hardware-neutral:
 *
 *     y[m, n] = y[m, n] + scale[s, n] * sum_j t[m, j] * B[s, n, j]      s = slot[m] in [0, S)
 *
 * libr4d, libhalo, libr3d and libcdna carry this row in their own tables; libv20 (gfx906) and
 * libr2d (gfx1030..gfx1036) do not, so an architecture that issues lora_expand (runtime LoRA, or
 * d1set's answer-slot dot products) had no row on those cards. This is libcdna's scalar row
 * (itself a port of libr4d's) without anything wave-size-specific: one thread an output element,
 * j ascending, the product and the add each rounded (fp contract off), one rounding into y. Those
 * are libref's bytes, so the row is exact against the reference on any card.
 *
 * A row whose slot is outside [0, S) is a base row: its `y` is neither read nor written (y + 0
 * would turn -0 into +0).
 *
 * Operands are read as libref reads them (libref/ref_lora.cpp): M is y's element count over N with
 * the ranged parameter as a ceiling, y's row pitch is rad_host::row_stride, and lora_b is read
 * through its own strides at rank 3 and as a dense [S, N, R] otherwise.
 */
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstring>

#include "gen_common.h"
#include "rad_host_common.h"

#pragma clang fp contract(off)

namespace gen_lora {

enum { kBF16 = 0, kF16 = 1, kF32 = 2 };
enum { kLT = 256 };

struct ExpandArgs {
    const float*    t;    long long t_rs, t_cs;
    const int32_t*  slot; long long slot_st;
    const uint16_t* lb;   long long lb_s0, lb_s1, lb_s2;
    const float*    sc;   long long sc_rs, sc_cs;
    void*           y;    long long y_rs, y_cs;
    long long       N, ntiles;
    int             R, S;
};

/* The ABI's f16 conversions (rad_f16_to_f32 / rad_f32_to_f16, round to nearest even), restated on
 * the device so a f16 `y` rounds as libref's does. */
__device__ inline float h2f(uint16_t h)
{
    const unsigned s = (unsigned)(h >> 15) << 31;
    const unsigned e = ((unsigned)h >> 10) & 0x1fu;
    unsigned m = (unsigned)h & 0x3ffu, u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            int sh = 0;
            while (!(m & 0x400u)) { m <<= 1; ++sh; }
            m &= 0x3ffu;
            u = s | ((unsigned)(127 - 15 - sh + 1) << 23) | (m << 13);
        }
    } else if (e == 0x1fu) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e - 15u + 127u) << 23) | (m << 13);
    }
    return __uint_as_float(u);
}

__device__ inline uint16_t f2h(float f)
{
    const unsigned u = __float_as_uint(f);
    const unsigned s = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a >= 0x7f800000u)
        return (uint16_t)(s | 0x7c00u | (a > 0x7f800000u ? ((a >> 13) & 0x3ffu) | 0x200u : 0u));
    if (a >= 0x47800000u) return (uint16_t)(s | 0x7c00u);
    if (a < 0x33000000u) return (uint16_t)s;
    const int e = (int)(a >> 23) - 127;
    unsigned m = a & 0x7fffffu;
    if (e < -14) {
        const int sh = -14 - e + 13;
        m |= 0x800000u;
        const unsigned lo = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        unsigned q = m >> sh;
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return (uint16_t)(s | q);
    }
    unsigned q = m >> 13, he = (unsigned)(e + 15);
    const unsigned lo = m & 0x1fffu;
    if (lo > 0x1000u || (lo == 0x1000u && (q & 1u))) ++q;
    if (q == 0x400u) { q = 0; ++he; }
    if (he >= 0x1fu) return (uint16_t)(s | 0x7c00u);
    return (uint16_t)(s | (he << 10) | q);
}

/* One thread an output element over a flat grid of M row strips of kLT columns. Nothing here
 * depends on the wave size or on M, so a row's bytes are the same alone or in a batch. */
template <int YDT>
__global__ __launch_bounds__(kLT) void expand_kernel(ExpandArgs A)
{
    const long long b = blockIdx.x;
    const long long m = b / A.ntiles;
    const long long n = (b - m * A.ntiles) * kLT + threadIdx.x;
    if (n >= A.N) return;
    const int s = A.slot[m * A.slot_st];
    if (s < 0 || s >= A.S) return;                   /* a base row: y not read, not written */
    const float* trow = A.t + m * A.t_rs;
    const uint16_t* brow = A.lb + (long long)s * A.lb_s0 + n * A.lb_s1;
    float acc = 0.0f;
    for (int j = 0; j < A.R; ++j)
        acc += trow[(long long)j * A.t_cs] * gen_bf2f(brow[(long long)j * A.lb_s2]);
    const float d = A.sc[(long long)s * A.sc_rs + n * A.sc_cs] * acc;
    const long long o = m * A.y_rs + n * A.y_cs;
    if (YDT == kBF16) {
        uint16_t* y = (uint16_t*)A.y + o;
        *y = gen_f2bf(gen_bf2f(*y) + d);
    } else if (YDT == kF16) {
        uint16_t* y = (uint16_t*)A.y + o;
        *y = f2h(h2f(*y) + d);
    } else {
        float* y = (float*)A.y + o;
        *y = *y + d;
    }
}

const RadTensor* present(const RadArgs* a, int i)
{
    const RadTensor* t = gen_opt(a, i);
    return t && t->data ? t : nullptr;
}

/* The op's `dtype` names y's dtype when given. */
bool dtype_agrees(const RadArgs* a, uint32_t dt)
{
    const char* d = gen_gets(a, "dtype");
    if (!d) return true;
    if (!std::strcmp(d, "bf16")) return dt == RAD_BF16;
    if (!std::strcmp(d, "f16"))  return dt == RAD_F16;
    if (!std::strcmp(d, "f32"))  return dt == RAD_F32;
    return false;
}

/* `t` read as [rows, cols] (libref's as_mat): the column stride its last, the row pitch
 * rad_host::row_stride. */
void as_mat(const RadTensor* t, int64_t cols, long long* rs, long long* cs)
{
    *rs = t->rank < 2 ? cols : rad_host::row_stride(t, cols);
    *cs = t->rank < 2 ? 1 : t->stride[t->rank - 1];
}

/* A per-row index: rank 1 at its stride, otherwise dense (libref's offlin on a dense tensor). */
bool slot_stride(const RadTensor* t, long long* st)
{
    if (t->rank == 1) { *st = t->stride[0]; return true; }
    long long acc = 1;
    for (int i = (int)t->rank - 1; i >= 0; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return false;
        acc *= t->shape[i];
    }
    *st = 1;
    return true;
}

}  // namespace gen_lora

/* operands: t, slot, lora_b, scale, y (inout). */
extern "C" int gen_rad_lora_expand(const RadArgs* a, RadStream stream)
{
    using namespace gen_lora;
    if (!a || a->n_t < 5) return GEN_NO(RAD_E_INVAL);
    const RadTensor *T = present(a, 0), *SL = present(a, 1), *LB = present(a, 2);
    const RadTensor *SC = present(a, 3), *Y = present(a, 4);
    if (!T || !SL || !LB || !SC || !Y) return GEN_NO(RAD_E_INVAL);
    const long long N = gen_geti_or(a, "N", 0), R = gen_geti_or(a, "R", 0);
    const long long S = gen_geti_or(a, "S", 0);
    if (N <= 0 || R <= 0 || S <= 0 || R > (1 << 16) || S > (1 << 20)) return GEN_NO(RAD_E_SHAPE);
    int ydt;
    switch (Y->dtype) {
        case RAD_BF16: ydt = kBF16; break;
        case RAD_F16:  ydt = kF16;  break;
        case RAD_F32:  ydt = kF32;  break;
        default:       return GEN_NO(RAD_E_DTYPE);
    }
    if (!dtype_agrees(a, Y->dtype)) return GEN_NO(RAD_E_DTYPE);
    if (T->dtype != RAD_F32 || SC->dtype != RAD_F32 || LB->dtype != RAD_BF16 ||
        SL->dtype != RAD_I32)
        return GEN_NO(RAD_E_DTYPE);

    const long long M = rad_host::band_rows(rad_host::numel(Y) / N, gen_geti_or(a, "M", 0));
    if (M <= 0) return GEN_NO(RAD_E_SHAPE);                /* zero rows is not a call */
    if (rad_host::numel(T) < M * R || rad_host::numel(SL) < M ||
        rad_host::numel(LB) < S * N * R || rad_host::numel(SC) < S * N || M > 0x7fffffff)
        return GEN_NO(RAD_E_SHAPE);

    ExpandArgs P{};
    P.t = (const float*)T->data;
    as_mat(T, R, &P.t_rs, &P.t_cs);
    P.slot = (const int32_t*)SL->data;
    if (!slot_stride(SL, &P.slot_st)) return GEN_NO(RAD_E_STRIDE);
    P.lb = (const uint16_t*)LB->data;
    if (LB->rank == 3) {
        P.lb_s0 = LB->stride[0]; P.lb_s1 = LB->stride[1]; P.lb_s2 = LB->stride[2];
    } else {
        P.lb_s0 = N * R; P.lb_s1 = R; P.lb_s2 = 1;
    }
    P.sc = (const float*)SC->data;
    P.sc_rs = SC->rank >= 2 ? SC->stride[SC->rank - 2] : N;
    P.sc_cs = SC->rank >= 2 ? SC->stride[SC->rank - 1] : 1;
    P.y = Y->data;
    as_mat(Y, N, &P.y_rs, &P.y_cs);
    P.N = N; P.ntiles = (N + kLT - 1) / kLT; P.R = (int)R; P.S = (int)S;
    if (M * P.ntiles > 0x7fffffff) return GEN_NO(RAD_E_SHAPE);

    const dim3 grid((unsigned)(M * P.ntiles));
    hipStream_t s = (hipStream_t)stream;
    switch (ydt) {
        case kBF16: GEN_KLAUNCH(GEN_KNAME(expand_kernel<kBF16>), grid, dim3(kLT), s, P); break;
        case kF16:  GEN_KLAUNCH(GEN_KNAME(expand_kernel<kF16>),  grid, dim3(kLT), s, P); break;
        default:    GEN_KLAUNCH(GEN_KNAME(expand_kernel<kF32>),  grid, dim3(kLT), s, P); break;
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}
