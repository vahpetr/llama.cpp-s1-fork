/* r3dh_gated_quant.hip -- gated_had_quant_i8g at group 128 for any n that is a multiple of 128: the gated product (silu or
 * sigmoid, times up, rounded once to bf16), the width-128 Hadamard, per-group int8 with an f32 scale per (row, 128).
 *
 * Copied from libhalo/halo_fused_quant_fp8.hip (helpers :46-130, gated_quant_fp8_kernel :251-294), verbatim but for the
 * halo_ -> r3dh_ rename and ONE changed line: libhalo's group loop `for (kb = wave; ...; kb += blockDim.x / kWave)` is a
 * single-pass guard fed by blockIdx.y, because a DPP exchange (r3dh_fwht_wave, wave_max) in a loop body miscompiles on gfx1102.
 * The entry below is glue in the shape of libhalo's rad_gated_quant_fp8 (halo_fused_quant_fp8.hip:1153) for this one form. Its first
 * caller is the gated IQR GEMM's second launch (r3dh_gemm_iqr.hip). r3d_gated_had_quant_i8g.hip (n == 128 or group 256) is separate.
 */
#include "r3dh_args.h"
#include "r3dh_chain.h"
#include "r3dh_common.h"
#include "r3dh_emit.h"
#include "r3dh_fwht.h"
#include "r3dh_q8.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

constexpr uint32_t kWave = 32;
constexpr uint32_t kGroup = 128;

__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }

// Round-to-nearest-even, as every bf16 store in this library rounds.
__device__ __forceinline__ uint16_t f2bf(float f) {
    const uint32_t u = __float_as_uint(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Both reductions use DPP and permlanex16 (r3dh_xor_lane, r3dh_wave_sum) rather than `__shfl_xor`,
// which gfx1201 lowers to ds_bpermute_b32, an LDS round trip per stage. Same partners in the same
// order, so the same bits.
__device__ __forceinline__ float wave_max(float v) {
    v = fmaxf(v, r3dh_xor_lane<16>(v));
    v = fmaxf(v, r3dh_xor_lane<8>(v));
    v = fmaxf(v, r3dh_xor_lane<4>(v));
    v = fmaxf(v, r3dh_xor_lane<2>(v));
    v = fmaxf(v, r3dh_xor_lane<1>(v));
    return v;
}

template <uint32_t NW>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    v = r3dh_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

// Quantise one 128-column group from the four bf16-rounded values a lane owns. The clamp in
// q8_pack4 is required (see r3dh_q8.h): v_cvt_pk_fp8_f32 returns NaN out of range, and
// `amax * (1/scale)` can land an ulp above 448.
//
// I8 writes int8 codes at amax / 127 instead (r3dh_q8.h), the same codes quant_act_i8g produces.
template <bool I8 = false>
__device__ __forceinline__ void quant_group(const float v[4], float* __restrict__ s,
                                            uint8_t* __restrict__ q, size_t s_at, uint32_t c0,
                                            uint32_t n, uint32_t lane) {
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
    if (lane == 0) s[s_at] = sc;
    const float inv = 1.0f / sc;
    const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
    // A ragged last group is written zero-padded, as in r3dh_quant_act_fp8; the caller owns `n`
    // rounded up to 4 bytes of `q`.
    if (c0 < n) *(uint32_t*)(q + c0) = pk;
}

// One scale group of SUB 128-column blocks (SUB 2: IQ8R's 256-wide group, int8 only): `v[h]` are
// the lane's four values of block h, already rotated where the form rotates (the rotation stays 128
// wide). One amax over the whole group, one scale, then each block's codes at its own `c0[h]`.
// libr4d's helper, by the rename transform.
template <bool I8, uint32_t SUB>
__device__ __forceinline__ void quant_groups(const float (&v)[SUB][4], float* __restrict__ s,
                                             uint8_t* __restrict__ q, size_t s_at,
                                             const uint32_t (&c0)[SUB], uint32_t n, uint32_t lane) {
    static_assert(SUB == 1 || (SUB == 2 && I8), "a 256 group is the int8 quantiser's");
    if constexpr (SUB == 1) {
        quant_group<I8>(v[0], s, q, s_at, c0[0], n, lane);
    } else {
        float m = 0.0f;
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h)
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v[h][0]), fabsf(v[h][1])),
                               fmaxf(fabsf(v[h][2]), fabsf(v[h][3]))));
        m = wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
        if (lane == 0) s[s_at] = sc;
        const float inv = 1.0f / sc;
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h) {
            const uint32_t pk = q8_pack4<I8>(v[h][0], v[h][1], v[h][2], v[h][3], inv);
            if (c0[h] < n) *(uint32_t*)(q + c0[h]) = pk;
        }
    }
}
template <int ACT, bool ROT = false, bool I8 = false, uint32_t SUB = 1, class CH = HaloUnchained>
__global__ __launch_bounds__(1024) void gated_quant_fp8_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y, uint8_t* __restrict__ q,
    float* __restrict__ s, uint32_t n, uint32_t nkb, uint32_t gu_ld, uint32_t y_ld,
    uint32_t q_ld, uint32_t s_ld) {
    if constexpr (CH::on) r3dh_chain_wait();
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint16_t* __restrict__ gr = gu + (size_t)row * gu_ld;
    uint16_t* __restrict__ yr = y ? y + (size_t)row * y_ld : nullptr;
    uint8_t*  __restrict__ qr = q + (size_t)row * q_ld;

    if (const uint32_t kb = blockIdx.y * (blockDim.x / kWave) + wave; kb < nkb) {
        float v[SUB][4];
        uint32_t c0[SUB];
#pragma unroll
        for (uint32_t b = 0; b < SUB; ++b) {
            c0[b] = (kb * SUB + b) * kGroup + lane * 4u;
#pragma unroll
            for (int j = 0; j < 4; ++j) v[b][j] = 0.0f;
            // One branch for all four columns; see norm_quant_row.
            if (c0[b] < n) {
                uint16_t gb[4], ub[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    gb[j] = gr[c0[b] + j];
                    ub[j] = gr[n + c0[b] + j];
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float g = bf2f(gb[j]);
                    float a;
                    if constexpr (ACT == 4) {
                        const float k0 = 0.7978845608028654f, k1 = 0.044715f;
                        a = 0.5f * g * (1.0f + tanhf(k0 * (g + k1 * g * g * g)));
                    } else {
                        a = ACT == 0 ? g / (1.0f + expf(-g)) : 1.0f / (1.0f + expf(-g));
                    }
                    const uint16_t h = f2bf(a * bf2f(ub[j]));
                    if (yr) yr[c0[b] + j] = h;
                    v[b][j] = bf2f(h);
                }
            }
            // The rotated launcher requires n % 128 == 0, so no rotated group contains padding.
            if constexpr (ROT) r3dh_fwht_wave<(int)kGroup>(v[b], (int)lane);
        }
        quant_groups<I8, SUB>(v, s, qr, (size_t)row * s_ld + kb, c0, n, lane);
    }
    if constexpr (CH::on) r3dh_chain_done();
}
}  // namespace

/* gu [M][2n] bf16 (gate then up), q [M][n] i8, sc [M][n/128] f32, y [M][n] bf16 optional; act silu or sigmoid. */
extern "C" int r3dh_rad_gated_had_quant_i8g(const RadArgs* a, RadStream stream) {
    const RadTensor* gu = r3dh_opt(a, 0);
    const RadTensor* q  = r3dh_opt(a, 1);
    const RadTensor* sc = r3dh_opt(a, 2);
    const RadTensor* y  = r3dh_opt(a, 3);
    if (!gu || !q || !sc) return R3DH_NO(RAD_E_INVAL);
    if (gu->dtype != RAD_BF16 || q->dtype != RAD_I8 || sc->dtype != RAD_F32) return R3DH_NO(RAD_E_DTYPE);
    if (gu->rank != 2 || q->rank != 2 || sc->rank != 2) return R3DH_NO(RAD_E_SHAPE);
    if (y && (y->rank != 2 || y->dtype != RAD_BF16)) return R3DH_NO(RAD_E_SHAPE);
    const long long M = gu->shape[0], n = q->shape[1];
    if (M < 1 || n < (long long)kGroup || n % (long long)kGroup) return R3DH_NO(RAD_E_SHAPE);
    if (r3dh_geti_or(a, "group", 128) != 128) return R3DH_NO(RAD_E_SHAPE);
    const long long nkb = n / (long long)kGroup;
    if (gu->shape[1] != 2 * n || q->shape[0] != M) return R3DH_NO(RAD_E_SHAPE);
    if (sc->shape[0] != M || sc->shape[1] != nkb) return R3DH_NO(RAD_E_SHAPE);
    if (y && (y->shape[0] != M || y->shape[1] != n)) return R3DH_NO(RAD_E_SHAPE);
    const long long gp = r3dh_row_pitch(gu), qp = r3dh_row_pitch(q), sp = r3dh_row_pitch(sc);
    const long long yp = y ? r3dh_row_pitch(y) : 0;
    if (gp < 0 || qp < 0 || sp < 0 || yp < 0) return R3DH_NO(RAD_E_STRIDE);
    if (r3dh_getf(a, "gate_cap", 0.0) != 0.0 || r3dh_getf(a, "up_cap", 0.0) != 0.0)
        return R3DH_NO(RAD_E_UNSUPPORTED);
    const char* act = r3dh_gets(a, "act");
    int mode = 0;
    if (act && *act) {
        if (0 == std::strcmp(act, "sigmoid")) mode = 1;
        else if (0 == std::strcmp(act, "gelu_tanh")) mode = 4;
        else if (0 != std::strcmp(act, "silu")) return R3DH_NO(RAD_E_UNSUPPORTED);
    }
    const unsigned waves = (unsigned)std::min<long long>(nkb, 8);
    const dim3 grid((unsigned)M, (unsigned)((nkb + waves - 1) / waves)), block(waves * kWave);
    auto go = [&](auto kernel) {
        return R3DH_EMIT(stream, kernel, grid, block, 0, (const uint16_t*)gu->data,
                         (uint16_t*)(y ? y->data : nullptr), (uint8_t*)q->data, (float*)sc->data,
                         (uint32_t)n, (uint32_t)nkb, (uint32_t)gp, (uint32_t)(y ? yp : n),
                         (uint32_t)qp, (uint32_t)sp);
    };
    /* The chained form at decode heights (r3dh_chain.h), where the row resolved with `chain` (libhalo's rule for the rotated forms: M <= 64 * 16, a row a (token, head) pair). Every block, including those past the last group, runs the wait and the add. */
    if (r3dh_geti_or(a, "chain", 0) != 0 && M <= 64 * 16) {
        if (mode == 0) return go(gated_quant_fp8_kernel<0, true, true, 1u, r4dchain>);
        if (mode == 1) return go(gated_quant_fp8_kernel<1, true, true, 1u, r4dchain>);
        return go(gated_quant_fp8_kernel<4, true, true, 1u, r4dchain>);
    }
    if (mode == 0) return go(gated_quant_fp8_kernel<0, true, true, 1u, HaloUnchained>);
    if (mode == 1) return go(gated_quant_fp8_kernel<1, true, true, 1u, HaloUnchained>);
    return go(gated_quant_fp8_kernel<4, true, true, 1u, HaloUnchained>);
}
