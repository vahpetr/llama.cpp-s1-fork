/* gen_gram_accum_fp8.hip -- scalar H += X^T X in f32 over E4M3, int8, or bf16 activations.
 * Hardware-neutral (portable software E4M3 decode); libr4d keeps its WMMA bf16 override. */
#include "gen_common.h"

namespace {

constexpr int kTile    = 64;
constexpr int kThreads = 256;
constexpr int kMB      = 32;    // M rows staged a pass; 2 * 32 * 64 * 4 = 16 KiB of LDS
constexpr int kTT      = 4;

enum GramMode : int { kGramE4M3 = 0, kGramI8 = 1, kGramBf16 = 2 };

template <int MODE>
__global__ __launch_bounds__(kThreads) void gram_accum_kernel(
    const void* __restrict__ qv, const float* __restrict__ sc, float* __restrict__ h,
    uint32_t M, uint32_t K, uint32_t q_ld, uint32_t s_ld, uint32_t h_ld, uint32_t grp,
    uint32_t upper) {
    if (upper && blockIdx.y < blockIdx.x) return;

    __shared__ float sa[kMB][kTile];
    __shared__ float sb[kMB][kTile];

    const uint32_t k1_0 = blockIdx.x * (uint32_t)kTile;
    const uint32_t k2_0 = blockIdx.y * (uint32_t)kTile;
    const uint32_t tx = threadIdx.x & 15u, ty = threadIdx.x >> 4;   // 16 x 16
    const uint32_t g1 = MODE == kGramBf16 ? 0u : k1_0 / grp;
    const uint32_t g2 = MODE == kGramBf16 ? 0u : k2_0 / grp;

    float acc[kTT][kTT];
#pragma unroll
    for (int i = 0; i < kTT; ++i)
#pragma unroll
        for (int j = 0; j < kTT; ++j) acc[i][j] = 0.0f;

    for (uint32_t m0 = 0; m0 < M; m0 += (uint32_t)kMB) {
        __syncthreads();
        for (uint32_t idx = threadIdx.x; idx < (uint32_t)(kMB * kTile / 4);
             idx += (uint32_t)kThreads) {
            const uint32_t mi = idx >> 4, cq = (idx & 15u) * 4u;
            const uint32_t m = m0 + mi;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            if (m < M) {
                const size_t qrow = (size_t)m * q_ld;
                const uint32_t c1 = k1_0 + cq, c2 = k2_0 + cq;
                if constexpr (MODE == kGramBf16) {
                    if (c1 < K) {
                        const uint2 w = *(const uint2*)((const uint16_t*)qv + qrow + c1);
                        a0 = bf16_to_f32((uint16_t)w.x); a1 = bf16_to_f32((uint16_t)(w.x >> 16));
                        a2 = bf16_to_f32((uint16_t)w.y); a3 = bf16_to_f32((uint16_t)(w.y >> 16));
                    }
                    if (c2 < K) {
                        const uint2 w = *(const uint2*)((const uint16_t*)qv + qrow + c2);
                        b0 = bf16_to_f32((uint16_t)w.x); b1 = bf16_to_f32((uint16_t)(w.x >> 16));
                        b2 = bf16_to_f32((uint16_t)w.y); b3 = bf16_to_f32((uint16_t)(w.y >> 16));
                    }
                } else {
                    if (c1 < K) {
                        const uint32_t w = *(const uint32_t*)((const uint8_t*)qv + qrow + c1);
                        const float s = sc[(size_t)m * s_ld + g1];
                        if constexpr (MODE == kGramI8) {
                            a0 = (float)(int8_t)(w & 0xffu) * s;
                            a1 = (float)(int8_t)(w >> 8) * s;
                            a2 = (float)(int8_t)(w >> 16) * s;
                            a3 = (float)(int8_t)(w >> 24) * s;
                        } else {
                            a0 = gen_e4m3_to_f32(w & 0xffu) * s;
                            a1 = gen_e4m3_to_f32((w >> 8) & 0xffu) * s;
                            a2 = gen_e4m3_to_f32((w >> 16) & 0xffu) * s;
                            a3 = gen_e4m3_to_f32((w >> 24) & 0xffu) * s;
                        }
                    }
                    if (c2 < K) {
                        const uint32_t w = *(const uint32_t*)((const uint8_t*)qv + qrow + c2);
                        const float s = sc[(size_t)m * s_ld + g2];
                        if constexpr (MODE == kGramI8) {
                            b0 = (float)(int8_t)(w & 0xffu) * s;
                            b1 = (float)(int8_t)(w >> 8) * s;
                            b2 = (float)(int8_t)(w >> 16) * s;
                            b3 = (float)(int8_t)(w >> 24) * s;
                        } else {
                            b0 = gen_e4m3_to_f32(w & 0xffu) * s;
                            b1 = gen_e4m3_to_f32((w >> 8) & 0xffu) * s;
                            b2 = gen_e4m3_to_f32((w >> 16) & 0xffu) * s;
                            b3 = gen_e4m3_to_f32((w >> 24) & 0xffu) * s;
                        }
                    }
                }
            }
            sa[mi][cq + 0] = a0; sa[mi][cq + 1] = a1; sa[mi][cq + 2] = a2; sa[mi][cq + 3] = a3;
            sb[mi][cq + 0] = b0; sb[mi][cq + 1] = b1; sb[mi][cq + 2] = b2; sb[mi][cq + 3] = b3;
        }
        __syncthreads();

        const uint32_t rows = M - m0 < (uint32_t)kMB ? M - m0 : (uint32_t)kMB;
        for (uint32_t r = 0; r < rows; ++r) {
            float u[kTT], v[kTT];
#pragma unroll
            for (int i = 0; i < kTT; ++i) u[i] = sa[r][ty * kTT + i];
#pragma unroll
            for (int j = 0; j < kTT; ++j) v[j] = sb[r][tx * kTT + j];
#pragma unroll
            for (int i = 0; i < kTT; ++i)
#pragma unroll
                for (int j = 0; j < kTT; ++j) acc[i][j] = fmaf(u[i], v[j], acc[i][j]);
        }
    }

#pragma unroll
    for (int i = 0; i < kTT; ++i) {
        const uint32_t k1 = k1_0 + ty * kTT + (uint32_t)i;
        if (k1 >= K) continue;
#pragma unroll
        for (int j = 0; j < kTT; ++j) {
            const uint32_t k2 = k2_0 + tx * kTT + (uint32_t)j;
            if (k2 < K) h[(size_t)k1 * h_ld + k2] += acc[i][j];
        }
    }
}

int gram_accum_codes(bool i8, long q, long s, long h, int M, int K, int grp, int q_ld, int s_ld,
                     int h_ld, int upper, long stream) {
    if (!q || !s || !h) return -1;
    if (M <= 0 || K <= 0) return -2;
    if (K % 4) return -3;
    if (grp <= 0 || (grp % kTile)) return -5;
    if (!q_ld) q_ld = K;
    if (q_ld % 4) return -6;
    if (!s_ld) s_ld = (K + grp - 1) / grp;
    if (!h_ld) h_ld = K;
    const uint32_t nt = (uint32_t)((K + kTile - 1) / kTile);
    if (i8)
        hipLaunchKernelGGL(gram_accum_kernel<kGramI8>, dim3(nt, nt), dim3(kThreads), 0,
                           (hipStream_t)stream, (const void*)q, (const float*)s, (float*)h,
                           (uint32_t)M, (uint32_t)K, (uint32_t)q_ld, (uint32_t)s_ld,
                           (uint32_t)h_ld, (uint32_t)grp, (uint32_t)(upper != 0));
    else
        hipLaunchKernelGGL(gram_accum_kernel<kGramE4M3>, dim3(nt, nt), dim3(kThreads), 0,
                           (hipStream_t)stream, (const void*)q, (const float*)s, (float*)h,
                           (uint32_t)M, (uint32_t)K, (uint32_t)q_ld, (uint32_t)s_ld,
                           (uint32_t)h_ld, (uint32_t)grp, (uint32_t)(upper != 0));
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

int gram_accum_bf16_scalar(long a, long h, int M, int K, int a_ld, int h_ld, int upper,
                           long stream) {
    if (!a || !h) return -1;
    if (M <= 0 || K <= 0) return -2;
    if (K % 4) return -3;
    if (!a_ld) a_ld = K;
    if (a_ld % 4 || (a % 8)) return -6;
    if (!h_ld) h_ld = K;
    const uint32_t nt = (uint32_t)((K + kTile - 1) / kTile);
    hipLaunchKernelGGL(gram_accum_kernel<kGramBf16>, dim3(nt, nt), dim3(kThreads), 0,
                       (hipStream_t)stream, (const void*)a, (const float*)nullptr, (float*)h,
                       (uint32_t)M, (uint32_t)K, (uint32_t)a_ld, 0u, (uint32_t)h_ld, 1u,
                       (uint32_t)(upper != 0));
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

}  // namespace

enum { GA_Q = 0, GA_S = 1, GA_H = 2 };

extern "C" int gen_rad_gram_accum(const RadArgs* a, RadStream s) {
    const RadTensor* q = gen_opt(a, GA_Q);
    const RadTensor* sc = gen_opt(a, GA_S);
    const RadTensor* h = gen_opt(a, GA_H);
    if (!q || !sc || !h) return GEN_NO(RAD_E_INVAL);
    if ((q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8) || sc->dtype != RAD_F32 ||
        h->dtype != RAD_F32)
        return GEN_NO(RAD_E_DTYPE);
    if (q->rank < 2 || sc->rank != 2 || h->rank != 2) return GEN_NO(RAD_E_SHAPE);
    const long long M = q->shape[0];
    if (M < 1 || gen_numel(q) % M) return GEN_NO(RAD_E_SHAPE);
    const long long K = gen_numel(q) / M;
    const long long grp = gen_geti_or(a, "group", GEN_I8_GROUP);
    const long long nkb = (K + grp - 1) / grp;
    if (sc->shape[0] != M || sc->shape[1] != nkb) return GEN_NO(RAD_E_SHAPE);
    if (h->shape[0] != K || h->shape[1] != K) return GEN_NO(RAD_E_SHAPE);
    const long long qp = gen_row_pitch(q), sp = gen_row_pitch(sc), hp = gen_row_pitch(h);
    if (qp < 0 || sp < 0 || hp < 0) return GEN_NO(RAD_E_STRIDE);
    const int e = gram_accum_codes(q->dtype == RAD_I8, gen_addr(q), gen_addr(sc), gen_addr(h),
                                   (int)M, (int)K, (int)grp, (int)qp, (int)sp, (int)hp,
                                   (int)gen_geti_or(a, "upper", 0), (long)(uintptr_t)s);
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

extern "C" int gen_rad_gram_accum_bf16(const RadArgs* a, RadStream s) {
    const RadTensor* x = gen_opt(a, GA_Q);
    const RadTensor* h = gen_opt(a, GA_H);
    if (!x || !h) return GEN_NO(RAD_E_INVAL);
    if (gen_opt(a, GA_S)) return GEN_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || h->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    if (x->rank < 2 || h->rank != 2) return GEN_NO(RAD_E_SHAPE);
    const long long M = x->shape[0];
    if (M < 1 || gen_numel(x) % M) return GEN_NO(RAD_E_SHAPE);
    const long long K = gen_numel(x) / M;
    if (h->shape[0] != K || h->shape[1] != K) return GEN_NO(RAD_E_SHAPE);
    const long long xp = gen_row_pitch(x), hp = gen_row_pitch(h);
    if (xp < 0 || hp < 0) return GEN_NO(RAD_E_STRIDE);
    const int e = gram_accum_bf16_scalar(gen_addr(x), gen_addr(h), (int)M, (int)K, (int)xp,
                                         (int)hp, (int)gen_geti_or(a, "upper", 0),
                                         (long)(uintptr_t)s);
    return e == 0 ? RAD_OK : GEN_NO(RAD_E_SHAPE);
}
