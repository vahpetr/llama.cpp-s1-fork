// gen_gemm_bf16_nt_bias.hip -- gemm_nt_bias at bf16 for any K: C = res + act(A @ W^T + bias) with
// bf16 A, W, res and C, a bf16 or f32 bias and f32 accumulation. The chip libraries' bf16 rows stage
// 16-byte chunks and take K a multiple of 8; this one reads elements, so it serves what they refuse:
// an image filter's first 3x3 convolution over RGB (K 27) and DAT's 180-wide linears and
// convolutions (K 180, 1620).
//
// Each output sums a * b over ascending k from zero, as libref's gemm_plain does. A bf16 product is
// exact in f32, so fmaf rounds once where libref's separate multiply and add round once, and the
// sum is libref's bit for bit. The epilogue is libref's: the biased product, the activation of it
// and the residual sum each rounded to bf16.
//
// A block a 64 x 64 output tile over 16-deep K slabs staged in LDS as f32; a thread 4 x 4 outputs,
// rows and columns 16 apart. The grid is one-dimensional (gen_filter.hip says why).
#include "gen_plugin.h"
#include "gen_common.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstring>

#pragma clang fp contract(off)

namespace {

constexpr int kBM = 64, kBN = 64, kBK = 16, kThr = 256;

// libref's gemm_epilogue activations, as libr4d's vit_act: 1 exact GELU, 2 tanh GELU, 3 leaky
// ReLU at 0.2, 4 Mish (softplus x above 20), 5 sigmoid, 6 leaky ReLU at 0.01.
__device__ __forceinline__ float act_of(int act, float x) {
    switch (act) {
        case 1: return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));
        case 2: {
            const float k0 = 0.7978845608028654f, k1 = 0.044715f;
            return 0.5f * x * (1.0f + tanhf(k0 * (x + k1 * x * x * x)));
        }
        case 3: return x < 0.0f ? __fmul_rn(0.2f, x) : x;
        case 4: return x * tanhf(x > 20.0f ? x : log1pf(expf(x)));
        case 5: return 1.0f / (1.0f + expf(-x));
        case 6: return x < 0.0f ? __fmul_rn(0.01f, x) : x;
        default: return x;
    }
}

__device__ __forceinline__ float rd(float v) { return bf16_to_f32(f32_to_bf16(v)); }

// `R` may be `C` itself: each element is read by the thread that stores it, before the store.
__global__ __launch_bounds__(kThr) void gemm_bf16_bias_kernel(
    const uint16_t* __restrict__ A, long long lda, const uint16_t* __restrict__ W,
    const void* __restrict__ bias, int bias_f32, const uint16_t* R, long long ldr, uint16_t* C,
    long long ldc, int M, int N, int K, int tiles_n, int act) {
    __shared__ float As[kBK][kBM];
    __shared__ float Ws[kBK][kBN];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int m0 = (int)(blockIdx.x / tiles_n) * kBM, n0 = (int)(blockIdx.x % tiles_n) * kBN;

    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += kBK) {
        // Slab element e = tid + 256 q: row e / 16, k e % 16, so a wave reads along k.
#pragma unroll
        for (int q = 0; q < kBM * kBK / kThr; ++q) {
            const int e = tid + kThr * q, r = e / kBK, kk = e % kBK;
            const int m = m0 + r, n = n0 + r, k = k0 + kk;
            As[kk][r] = (m < M && k < K) ? bf16_to_f32(A[(long long)m * lda + k]) : 0.0f;
            Ws[kk][r] = (n < N && k < K) ? bf16_to_f32(W[(long long)n * K + k]) : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kBK; ++kk) {
            float a[4], w[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { a[i] = As[kk][ty + 16 * i]; w[i] = Ws[kk][tx + 16 * i]; }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], w[j], acc[i][j]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + ty + 16 * i;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tx + 16 * j;
            if (n >= N) continue;
            float v = acc[i][j];
            if (bias)
                v = __fadd_rn(v, bias_f32 ? ((const float*)bias)[n]
                                          : bf16_to_f32(((const uint16_t*)bias)[n]));
            v = rd(v);
            if (act) v = rd(act_of(act, v));
            if (R) v = __fadd_rn(bf16_to_f32(R[(long long)m * ldr + n]), v);
            C[(long long)m * ldc + n] = f32_to_bf16(v);
        }
    }
}

enum { GB_A = 0, GB_W, GB_BIAS, GB_RES, GB_Y };

}  // namespace

extern "C" int gen_rad_gemm_bf16_nt_bias(const RadArgs* a, RadStream stream) {
    const RadTensor* A = gen_opt(a, GB_A);
    const RadTensor* W = gen_opt(a, GB_W);
    const RadTensor* B = gen_opt(a, GB_BIAS);
    const RadTensor* R = gen_opt(a, GB_RES);
    const RadTensor* Y = gen_opt(a, GB_Y);
    if (!A || !W || !Y) return GEN_NO(RAD_E_INVAL);
    if (A->dtype != RAD_BF16 || W->dtype != RAD_BF16 || Y->dtype != RAD_BF16)
        return GEN_NO(RAD_E_DTYPE);
    if (B && B->dtype != RAD_BF16 && B->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    if (R && R->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    if (!gen_contig(W) || (B && !gen_contig(B))) return GEN_NO(RAD_E_STRIDE);

    const long long K = gen_geti_or(a, "K", gen_dim(W, (int)W->rank - 1));
    const long long N = gen_geti_or(a, "N", gen_numel(W) / (K > 0 ? K : 1));
    if (K <= 0 || N <= 0 || gen_numel(W) < N * K || (B && gen_numel(B) < N)) return GEN_NO(RAD_E_SHAPE);
    long long M = 0, Ma = 0, Mr = 0;
    const long long ldc = gen_rows_pitch(Y, N, &M);
    const long long lda = gen_rows_pitch(A, K, &Ma);
    const long long ldr = R ? gen_rows_pitch(R, N, &Mr) : 0;
    if (ldc < 0 || lda < 0 || ldr < 0) return GEN_NO(RAD_E_STRIDE);
    if (M <= 0 || Ma < M || (R && Mr < M)) return GEN_NO(RAD_E_SHAPE);
    const long long tiles_n = (N + kBN - 1) / kBN, tiles = tiles_n * ((M + kBM - 1) / kBM);
    if (M > 0x7fffffffll || N > 0x7fffffffll || K > 0x7fffffffll || tiles > 0x7fffffffll)
        return GEN_NO(RAD_E_SHAPE);

    const char* act_s = gen_gets(a, "act");
    int act = 0;
    if (act_s && *act_s) {
        if (!std::strcmp(act_s, "gelu")) act = 1;
        else if (!std::strcmp(act_s, "gelu_tanh")) act = 2;
        else if (!std::strcmp(act_s, "lrelu")) act = 3;
        else if (!std::strcmp(act_s, "mish")) act = 4;
        else if (!std::strcmp(act_s, "sigmoid")) act = 5;
        else if (!std::strcmp(act_s, "lrelu001")) act = 6;
        else if (std::strcmp(act_s, "none")) return GEN_NO(RAD_E_SCHEMA);
    }
    const int rc = GEN_EMIT(stream, gemm_bf16_bias_kernel, dim3((unsigned)tiles), dim3(kThr), 0,
                            (const uint16_t*)gen_addr(A), lda, (const uint16_t*)gen_addr(W),
                            (const void*)gen_addr(B), (int)(B && B->dtype == RAD_F32),
                            (const uint16_t*)gen_addr(R), ldr, (uint16_t*)gen_addr(Y), ldc, (int)M,
                            (int)N, (int)K, (int)tiles_n, act);
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}
