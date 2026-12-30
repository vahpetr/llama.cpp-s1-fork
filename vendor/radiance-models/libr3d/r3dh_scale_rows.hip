/* Ported from libhalo/halo_scale_rows_bf16.hip (itself derived from libr4d/r4d_moe.hip by the
 * libhalo rename transform, 2026-10-26, then ported to gfx1151): the shared expert's one-scalar
 * row gate, verbatim but for the halo_ -> r3dh_ rename, save the vectorised row access below: a
 * row whose x, ad and y starts are 16-byte aligned moves eight bf16 per iteration as one uint4
 * load and store, with a scalar tail for n % 8 and the scalar loop for misaligned rows. Only the
 * load/store granularity changes -- the arithmetic and its rounding points are the scalar loop's,
 * so the output stays bitwise identical. */
#include "r3dh_args.h"
#include "r3dh_common.h"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstring>

namespace {

/* This unit's own error check: a raw negative hipError_t becomes the row's RAD_E_* code. */
#define R3DH_SR_CHK() do { hipError_t e_ = hipGetLastError();                    \
                           if (e_ != hipSuccess) return R3DH_NO(RAD_E_DEVICE); } while (0)

/* ================================================================== scale_rows
 *
 * y[m, i] = x[m, i] * act(s[m]). One workgroup per row, grid-strided along it, with the scalar read
 * once. Used only for the shared expert's gate; docs/OPS.md explains why `mul` cannot serve it.
 * Memory access is vectorised: the row pitches are runtime values, so a row start can sit at an
 * odd element offset; each row first checks that its x, ad and y starts are all 16-byte aligned.
 * An aligned row runs eight bf16 per thread per iteration -- one uint4 load of x, of ad in the
 * fused form, and one uint4 store of y -- plus a scalar tail for the row's n % 8 remainder; a
 * misaligned row runs the scalar loop instead. The vectorisation changes load/store granularity
 * only: every element is still bf16_to_f32(x)*v rounded once to bf16 via f32_to_bf16, and in the
 * fused form the bf16 product added to bf16(ad) and rounded again, exactly where the scalar loop
 * rounded them, in the same order. */
/* With `ad`, the fused gate-and-add form `y = bf16(x * act(s)) + ad`. The middle narrow matches the
 * unfused pair, which stores the product as bf16 before adding; an f32 product would change the
 * last bit of every channel. */
template <uint32_t NTHR>
__global__ __launch_bounds__(NTHR) void scale_rows_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ sc,
    const uint16_t* __restrict__ ad, uint16_t* __restrict__ y,
    uint32_t n, uint32_t x_ld, uint32_t s_ld, uint32_t a_ld, uint32_t y_ld, int sig) {
    const uint32_t m = blockIdx.x;   /* the grid is dim3((unsigned)M): every block owns its row */
    const float v0 = bf16_to_f32(sc[(size_t)m * s_ld]);
    const float v  = sig ? (1.0f / (1.0f + __expf(-v0))) : v0;
    const size_t rowx = (size_t)m * x_ld, rowy = (size_t)m * y_ld;
    const size_t rowa = ad ? (size_t)m * a_ld : 0;
    const bool vec = (reinterpret_cast<uintptr_t>(x + rowx) & 15) == 0
                  && (reinterpret_cast<uintptr_t>(y + rowy) & 15) == 0
                  && (!ad || (reinterpret_cast<uintptr_t>(ad + rowa) & 15) == 0);
    if (vec) {
        const uint32_t nvec = n / 8;   /* whole 16-byte chunks; each chunk starts 8-aligned */
        for (uint32_t c = threadIdx.x; c < nvec; c += NTHR) {
            const uint4 xv = *reinterpret_cast<const uint4*>(x + rowx + (size_t)c * 8);
            uint16_t xh[8] = { (uint16_t)(xv.x & 0xffffu), (uint16_t)(xv.x >> 16),
                               (uint16_t)(xv.y & 0xffffu), (uint16_t)(xv.y >> 16),
                               (uint16_t)(xv.z & 0xffffu), (uint16_t)(xv.z >> 16),
                               (uint16_t)(xv.w & 0xffffu), (uint16_t)(xv.w >> 16) };
            uint16_t ah[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            if (ad) {
                const uint4 av = *reinterpret_cast<const uint4*>(ad + rowa + (size_t)c * 8);
                ah[0] = (uint16_t)(av.x & 0xffffu); ah[1] = (uint16_t)(av.x >> 16);
                ah[2] = (uint16_t)(av.y & 0xffffu); ah[3] = (uint16_t)(av.y >> 16);
                ah[4] = (uint16_t)(av.z & 0xffffu); ah[5] = (uint16_t)(av.z >> 16);
                ah[6] = (uint16_t)(av.w & 0xffffu); ah[7] = (uint16_t)(av.w >> 16);
            }
            uint16_t yh[8];
#pragma unroll
            for (uint32_t j = 0; j < 8; ++j) {
                const uint16_t p = f32_to_bf16(bf16_to_f32(xh[j]) * v);
                yh[j] = ad ? f32_to_bf16(bf16_to_f32(p) + bf16_to_f32(ah[j])) : p;
            }
            /* The pairs back into four words, little-endian, as one 16-byte store. */
            *reinterpret_cast<uint4*>(y + rowy + (size_t)c * 8) = make_uint4(
                (uint32_t)yh[0] | ((uint32_t)yh[1] << 16),
                (uint32_t)yh[2] | ((uint32_t)yh[3] << 16),
                (uint32_t)yh[4] | ((uint32_t)yh[5] << 16),
                (uint32_t)yh[6] | ((uint32_t)yh[7] << 16));
        }
        for (uint32_t i = nvec * 8 + threadIdx.x; i < n; i += NTHR) {   /* the row's n % 8 tail */
            const uint16_t p = f32_to_bf16(bf16_to_f32(x[(size_t)m * x_ld + i]) * v);
            y[(size_t)m * y_ld + i] =
                ad ? f32_to_bf16(bf16_to_f32(p) + bf16_to_f32(ad[(size_t)m * a_ld + i])) : p;
        }
    } else {
        for (uint32_t i = threadIdx.x; i < n; i += NTHR) {
            const uint16_t p = f32_to_bf16(bf16_to_f32(x[(size_t)m * x_ld + i]) * v);
            y[(size_t)m * y_ld + i] =
                ad ? f32_to_bf16(bf16_to_f32(p) + bf16_to_f32(ad[(size_t)m * a_ld + i])) : p;
        }
    }
}

}  /* namespace */

extern "C" int r3dh_rad_scale_rows(const RadArgs* a, RadStream s) {
    const RadTensor* x  = r3dh_opt(a, 0);
    const RadTensor* sc = r3dh_opt(a, 1);
    const RadTensor* ad = r3dh_opt(a, 2);          /* optional: the fused gate-and-add form */
    const RadTensor* y  = r3dh_opt(a, 3);
    if (!x || !sc || !y || !x->data || !sc->data || !y->data) return R3DH_NO(RAD_E_INVAL);
    if (ad && !ad->data) ad = nullptr;
    if (x->dtype != RAD_BF16 || sc->dtype != RAD_BF16 || y->dtype != RAD_BF16)
        return R3DH_NO(RAD_E_DTYPE);
    if (ad && ad->dtype != RAD_BF16) return R3DH_NO(RAD_E_DTYPE);
    const long long n = r3dh_geti_or(a, "n", 0);
    if (n <= 0) return R3DH_NO(RAD_E_SHAPE);
    /* Read as a name, not via r3dh_act_code (whose vocabulary is silu/sigmoid, not sigmoid/none), so
     * "none" is distinguishable from a typo. An unknown name is refused. */
    const char* act = r3dh_gets(a, "act");
    const int sig = (act && !std::strcmp(act, "sigmoid")) ? 1 : 0;
    if (act && std::strcmp(act, "sigmoid") && std::strcmp(act, "none")) return R3DH_NO(RAD_E_INVAL);

    long long M = 0;
    const long long y_ld = r3dh_rows_pitch(y, n, &M);
    if (y_ld < 0 || M <= 0) return R3DH_NO(RAD_E_STRIDE);
    long long Mx = 0;
    const long long x_ld = r3dh_rows_pitch(x, n, &Mx);
    if (x_ld < 0 || Mx < M) return R3DH_NO(RAD_E_STRIDE);
    if (r3dh_numel(sc) < M) return R3DH_NO(RAD_E_SHAPE);
    long long a_ld = 0;
    if (ad) {
        long long Ma = 0;
        a_ld = r3dh_rows_pitch(ad, n, &Ma);
        if (a_ld < 0 || Ma < M) return R3DH_NO(RAD_E_STRIDE);
    }
    /* One scalar per row, as [M] or [M, 1]; the row stride is dim 0's in both. */
    const long long s_ld = r3dh_stride(sc, 0) > 0 ? r3dh_stride(sc, 0) : 1;

    hipLaunchKernelGGL((scale_rows_kernel<256>), dim3((unsigned)M), dim3(256), 0, (hipStream_t)s,
                       (const uint16_t*)x->data, (const uint16_t*)sc->data,
                       ad ? (const uint16_t*)ad->data : nullptr, (uint16_t*)y->data,
                       (uint32_t)n, (uint32_t)x_ld, (uint32_t)(s_ld ? s_ld : 1),
                       (uint32_t)a_ld, (uint32_t)y_ld, sig);
    R3DH_SR_CHK();
    return RAD_OK;
}