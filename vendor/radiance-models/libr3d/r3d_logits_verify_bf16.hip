// r3d_logits_verify_bf16.hip - logits_gemm over a bf16 head at M <= 16 (the verify step):
// each wave streams a weight row once for all M activation rows; activations stage through LDS.
#include "r3d.h"
#include "r3d_args.h"
#include "r3d_launch.h"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace {

#if defined(RAD_HIP_STRICT_BUILTINS)
typedef short  lv_bf162 __attribute__((ext_vector_type(2)));
#else
typedef __bf16 lv_bf162 __attribute__((ext_vector_type(2)));
#endif

constexpr int kThreads = 256, kWaves = 8, kWave = 32, kKC = 512, kCPW = 4;

template <int MT>
__global__ void __launch_bounds__(kThreads)
logits_verify_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                     float* __restrict__ y, int M, int N, int K, int x_ld, int y_ld) {
    __shared__ __align__(16) uint16_t sX[MT * kKC];

    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;

    int n[kCPW], nrow[kCPW];
    bool live[kCPW];
#pragma unroll
    for (int c = 0; c < kCPW; ++c) {
        n[c] = blockIdx.x * 32 + wave * kCPW + c;
        live[c] = n[c] < N;
        nrow[c] = live[c] ? n[c] : N - 1;
    }

    float acc[kCPW][MT];
#pragma unroll
    for (int c = 0; c < kCPW; ++c)
#pragma unroll
        for (int i = 0; i < MT; ++i) acc[c][i] = 0.f;

    constexpr int kT = kKC / 256;

    for (int k0 = 0; k0 < K; k0 += kKC) {
        uint4 wv[kT][kCPW];
#pragma unroll
        for (int t = 0; t < kT; ++t) {
            const int k = k0 + t * 256 + lane * 8;
            if (k < K) {
#pragma unroll
                for (int c = 0; c < kCPW; ++c)
                    wv[t][c] = *(const uint4*)(w + (long long)nrow[c] * K + k);
            } else {
#pragma unroll
                for (int c = 0; c < kCPW; ++c) wv[t][c] = make_uint4(0, 0, 0, 0);
            }
        }

        for (int idx = threadIdx.x; idx < MT * (kKC / 8); idx += kThreads) {
            const int r = idx / (kKC / 8);
            const int c8 = idx % (kKC / 8);
            const int k = k0 + c8 * 8;
            const int rr = r < M ? r : M - 1;
            uint4 v = (k < K) ? *(const uint4*)(x + (long long)rr * x_ld + k)
                              : make_uint4(0, 0, 0, 0);
            *(uint4*)(sX + r * kKC + c8 * 8) = v;
        }
        __syncthreads();

#pragma unroll
        for (int t = 0; t < kT; ++t) {
            const int k = k0 + t * 256 + lane * 8;
            if (k < K) {
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    const uint4 av = *(const uint4*)(sX + i * kKC + t * 256 + lane * 8);
                    const lv_bf162* ap = (const lv_bf162*)&av;
#pragma unroll
                    for (int c = 0; c < kCPW; ++c) {
                        const lv_bf162* wp = (const lv_bf162*)&wv[t][c];
#pragma unroll
                        for (int p = 0; p < 4; ++p)
                            acc[c][i] = __builtin_amdgcn_fdot2_f32_bf16(ap[p], wp[p], acc[c][i],
                                                                        false);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int c = 0; c < kCPW; ++c) {
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            float v = acc[c][i];
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
            if (lane == 0 && live[c] && i < M)
                y[(long long)i * y_ld + n[c]] = v;
        }
    }
}

int logits_verify_run(const RadArgs* a, RadStream s) {
    const RadTensor* X = r3d_opt(a, 0);
    const RadTensor* W = r3d_opt(a, 1);
    const RadTensor* Y = r3d_opt(a, 2);
    if (!X || !W || !Y) return R3D_NO(RAD_E_INVAL);
    if (X->dtype != RAD_BF16 || W->dtype != RAD_BF16 || Y->dtype != RAD_F32)
        return R3D_NO(RAD_E_DTYPE);
    if (!r3d_contig(W)) return R3D_NO(RAD_E_STRIDE);

    const long long K = r3d_geti_or(a, "n_embd", r3d_dim(X, 1));
    const long long N = r3d_geti_or(a, "n_vocab", r3d_dim(W, 0));
    if (K <= 0 || (K % 8) || N <= 0) return R3D_NO(RAD_E_SHAPE);

    long long M = 0, My = 0;
    const long long x_ld = r3d_rows_pitch(X, K, &M);
    const long long y_ld = r3d_rows_pitch(Y, N, &My);
    if (x_ld < 0 || y_ld < 0) return R3D_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M || M > 16) return R3D_NO(RAD_E_SHAPE);
    if (x_ld % 8) return R3D_NO(RAD_E_ALIGN);
    if (!r3d_aligned(X->data, 16) || !r3d_aligned(W->data, 16)) return R3D_NO(RAD_E_ALIGN);

    const uint16_t* xp = (const uint16_t*)r3d_p(X);
    const uint16_t* wp = (const uint16_t*)r3d_p(W);
    float* yp = (float*)r3d_p(Y);

    const dim3 grid((unsigned)((N + 31) / 32));
    const dim3 block(kThreads);
    const int mt = M <= 1 ? 1 : M <= 2 ? 2 : M <= 4 ? 4 : M <= 8 ? 8 : 16;
#define LV_LAUNCH(MT)                                                                         \
    R3D_KLAUNCH(logits_verify_kernel<MT>, grid, block, (hipStream_t)s, xp, wp, yp, (int)M,   \
                (int)N, (int)K, (int)x_ld, (int)y_ld)
    switch (mt) {
        case 1: LV_LAUNCH(1); break;
        case 2: LV_LAUNCH(2); break;
        case 4: LV_LAUNCH(4); break;
        case 8: LV_LAUNCH(8); break;
        default: LV_LAUNCH(16); break;
    }
#undef LV_LAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

}  /* namespace */

extern "C" int r3d_rad_logits_gemm_verify_bf16(const RadArgs* a, RadStream s) {
    return logits_verify_run(a, s);
}
