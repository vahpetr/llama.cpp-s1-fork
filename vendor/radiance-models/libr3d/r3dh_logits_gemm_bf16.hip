#include "r3dh_args.h"
#include "r3dh_common.h"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace {
constexpr uint32_t kWave    = 32;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kWaves   = kThreads / kWave;
constexpr uint32_t kLgRows = 8;    // rows held in registers at once
constexpr uint32_t kLgVec  = 8;    // bf16 per 128-bit load

__global__ __launch_bounds__(kThreads) void logits_gemm_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ w, float* __restrict__ c,
    uint32_t M, uint32_t K, uint32_t N, uint32_t a_ld, uint32_t c_ld) {
    __shared__ float lds[kWaves][kLgRows];
    const uint32_t j = blockIdx.x;
    if (j >= N) return;
    const uint16_t* __restrict__ wj = w + (size_t)j * K;

    for (uint32_t r0 = 0; r0 < M; r0 += kLgRows) {
        const uint32_t nr = (M - r0) < kLgRows ? (M - r0) : kLgRows;
        float acc[kLgRows];
#pragma unroll
        for (uint32_t i = 0; i < kLgRows; ++i) acc[i] = 0.0f;

        for (uint32_t k = threadIdx.x * kLgVec; k < K; k += kThreads * kLgVec) {
            uint16_t wv[kLgVec];
#pragma unroll
            for (uint32_t p = 0; p < kLgVec; ++p) wv[p] = wj[k + p];
            for (uint32_t i = 0; i < nr; ++i) {
                const uint16_t* __restrict__ ar = a + (size_t)(r0 + i) * a_ld + k;
                float s = 0.0f;
#pragma unroll
                for (uint32_t p = 0; p < kLgVec; ++p) s += bf16_to_f32(ar[p]) * bf16_to_f32(wv[p]);
                acc[i] += s;
            }
        }

        for (uint32_t i = 0; i < nr; ++i) {
            float v = acc[i];
            v = r3dh_wave_sum(v);
            const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
            if (lane == 0) lds[wave][i] = v;
        }
        __syncthreads();
        if (threadIdx.x < nr) {
            float v = 0.0f;
#pragma unroll
            for (uint32_t q = 0; q < kWaves; ++q) v += lds[q][threadIdx.x];
            c[(size_t)(r0 + threadIdx.x) * c_ld + j] = v;
        }
        __syncthreads();
    }
}

// The same projection with each wave taking four whole vocabulary columns, for a head where the
// 256-thread block per column is the cost: at n_embd 4096 a thread of that kernel makes two 16-byte
// weight loads before the block-wide sum, and each row widens both operands for its own product.
//
// BYTE-IDENTICAL to logits_gemm_kernel: lane l of a wave runs, in turn, threads 32q + l of that
// kernel's block for q = 0..7 -- the same 8-wide k chunks, each summed from 0 and added to the
// thread's accumulator in k order -- reduces each q with the same lane butterfly, and adds the
// eight wave sums in q order from 0. Only where the threads run changes, and bf16 widens to f32
// exactly, so each weight is widened once for every row and each activation once for every
// column. A q's loads (four columns and up to kLgRows rows, two chunks each) are issued before its
// arithmetic.
constexpr uint32_t kLgCols = 4, kLgKi = 2;   // columns a wave; 2048-wide chunks of n_embd 4096
__global__ __launch_bounds__(kThreads) void logits_gemm_cols_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ w, float* __restrict__ c,
    uint32_t M, uint32_t N, uint32_t a_ld, uint32_t c_ld) {
    constexpr uint32_t C = kLgCols, KI = kLgKi, K = KI * kThreads * kLgVec, V = KI * kLgVec;
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint32_t j0 = (blockIdx.x * kWaves + wave) * C;
    if (j0 >= N) return;
    for (uint32_t r0 = 0; r0 < M; r0 += kLgRows) {
        const uint32_t nr = (M - r0) < kLgRows ? (M - r0) : kLgRows;
        float v[C][kLgRows];
#pragma unroll
        for (uint32_t x = 0; x < C; ++x)
#pragma unroll
            for (uint32_t i = 0; i < kLgRows; ++i) v[x][i] = 0.0f;
#pragma unroll 1
        for (uint32_t q = 0; q < kWaves; ++q) {
            const uint32_t k0 = (q * kWave + lane) * kLgVec;
            uint4 wv[C][KI], av[kLgRows][KI];
#pragma unroll
            for (uint32_t x = 0; x < C; ++x) {
                const uint16_t* wr = w + (size_t)(j0 + x < N ? j0 + x : N - 1) * K + k0;
#pragma unroll
                for (uint32_t t = 0; t < KI; ++t)
                    wv[x][t] = *(const uint4*)(wr + t * kThreads * kLgVec);
            }
#pragma unroll
            for (uint32_t i = 0; i < kLgRows; ++i) {
                if (i >= nr) break;
                const uint16_t* ar = a + (size_t)(r0 + i) * a_ld + k0;
#pragma unroll
                for (uint32_t t = 0; t < KI; ++t)
                    av[i][t] = *(const uint4*)(ar + t * kThreads * kLgVec);
            }
            float wf[C][V];
#pragma unroll
            for (uint32_t x = 0; x < C; ++x)
#pragma unroll
                for (uint32_t t = 0; t < KI; ++t) {
                    const uint32_t ww[4] = { wv[x][t].x, wv[x][t].y, wv[x][t].z, wv[x][t].w };
#pragma unroll
                    for (uint32_t p = 0; p < kLgVec; ++p)
                        wf[x][t * kLgVec + p] = bf16_to_f32((uint16_t)(ww[p / 2] >> (16 * (p & 1))));
                }
#pragma unroll
            for (uint32_t i = 0; i < kLgRows; ++i) {
                if (i >= nr) break;
                float af[V];
#pragma unroll
                for (uint32_t t = 0; t < KI; ++t) {
                    const uint32_t aw[4] = { av[i][t].x, av[i][t].y, av[i][t].z, av[i][t].w };
#pragma unroll
                    for (uint32_t p = 0; p < kLgVec; ++p)
                        af[t * kLgVec + p] = bf16_to_f32((uint16_t)(aw[p / 2] >> (16 * (p & 1))));
                }
#pragma unroll
                for (uint32_t x = 0; x < C; ++x) {
                    float acc = 0.0f;
#pragma unroll
                    for (uint32_t t = 0; t < KI; ++t) {
                        float s = 0.0f;
#pragma unroll
                        for (uint32_t p = 0; p < kLgVec; ++p)
                            s += af[t * kLgVec + p] * wf[x][t * kLgVec + p];
                        acc += s;
                    }
                    v[x][i] += r3dh_wave_sum(acc);
                }
            }
        }
#pragma unroll
        for (uint32_t x = 0; x < C; ++x) {
            float out = 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < kLgRows; ++i)
                if (i == lane) out = v[x][i];
            if (lane < nr && j0 + x < N) c[(size_t)(r0 + lane) * c_ld + j0 + x] = out;
        }
    }
}

}  // namespace

//   a  [M][K]       bf16, `a_ld` elements a row (0 = K)
//   w  [N][K]       bf16, tight
//   c  [M][N]       f32,  `c_ld` elements a row (0 = N)
extern "C" int r3dh_logits_gemm_bf16(long a, long w, long c, int M, int K, int N,
                                    int a_ld, int c_ld, long stream) {
    if (!a || !w || !c) return -1;
    if (M <= 0 || K <= 0 || N <= 0) return -2;
    if (K % (int)kLgVec) return -3;      // a thread owns eight columns; see the kernel
    if (!a_ld) a_ld = K;
    if (!c_ld) c_ld = N;
    hipLaunchKernelGGL(logits_gemm_kernel, dim3((uint32_t)N), dim3(kThreads), 0,
                       (hipStream_t)stream, (const uint16_t*)a, (const uint16_t*)w, (float*)c,
                       (uint32_t)M, (uint32_t)K, (uint32_t)N, (uint32_t)a_ld, (uint32_t)c_ld);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// The column form; n_embd must be 4096 and an activation row whole 16 bytes.
extern "C" int r3dh_logits_gemm_bf16_cols(long a, long w, long c, int M, int K, int N, int a_ld,
                                         int c_ld, long stream) {
    if (!a || !w || !c) return -1;
    if (M <= 0 || N <= 0) return -2;
    if (!a_ld) a_ld = K;
    if (!c_ld) c_ld = N;
    if (K != (int)(kLgKi * kThreads * kLgVec) || a_ld % (int)kLgVec) return -3;
    const uint32_t per = kWaves * kLgCols;
    hipLaunchKernelGGL(logits_gemm_cols_kernel, dim3(((uint32_t)N + per - 1) / per), dim3(kThreads),
                       0, (hipStream_t)stream, (const uint16_t*)a, (const uint16_t*)w, (float*)c,
                       (uint32_t)M, (uint32_t)N, (uint32_t)a_ld, (uint32_t)c_ld);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

/* bf16 is the only activation width this kernel reads. */
static inline int dt_bf16(const RadTensor* t) {
    return (t && t->dtype == RAD_BF16) ? RAD_OK : RAD_E_DTYPE;
}
#define R3DH_NEED(x) do { const int _s = (x); if (_s != RAD_OK) return R3DH_NO(_s); } while (0)

enum { LG_X = 0, LG_W, LG_Y };

extern "C" int r3dh_rad_logits_gemm(const RadArgs* a, RadStream s) {
    const RadTensor* x = r3dh_opt(a, LG_X);
    const RadTensor* w = r3dh_opt(a, LG_W);
    const RadTensor* y = r3dh_opt(a, LG_Y);
    if (!x || !w || !y) return R3DH_NO(RAD_E_INVAL);
    R3DH_NEED(dt_bf16(x));
    R3DH_NEED(dt_bf16(w));
    /* f32 output, checked. */
    if (y->dtype != RAD_F32) return R3DH_NO(RAD_E_DTYPE);
    if (!r3dh_contig(w)) return R3DH_NO(RAD_E_STRIDE);

    const long long n_vocab = r3dh_geti_or(a, "n_vocab", r3dh_dim(w, 0));
    const long long n_embd  = r3dh_geti_or(a, "n_embd", r3dh_dim(w, 1));
    if (n_vocab <= 0 || n_embd <= 0) return R3DH_NO(RAD_E_SHAPE);
    if (w->rank != 2 || w->shape[0] != n_vocab || w->shape[1] != n_embd)
        return R3DH_NO(RAD_E_SHAPE);

    long long M = 0, My = 0;
    const long long x_ld = r3dh_rows_pitch(x, n_embd, &M);
    const long long y_ld = r3dh_rows_pitch(y, n_vocab, &My);
    if (x_ld < 0 || y_ld < 0) return R3DH_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R3DH_NO(RAD_E_SHAPE);
    if (!r3dh_aligned(x->data, 16) || !r3dh_aligned(w->data, 16)) return R3DH_NO(RAD_E_ALIGN);

    return r3dh_logits_gemm_bf16(r3dh_addr(x), r3dh_addr(w), r3dh_addr(y), (int)M, (int)n_embd,
                                (int)n_vocab, (int)x_ld, (int)y_ld,
                                (long)(uintptr_t)s) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* logits_gemm_bf16_cols: the operands and checks above, then the column form at the n_embd of its
 * row's constraint, with the activation's rows whole 16 bytes. */
extern "C" int r3dh_rad_logits_gemm_cols(const RadArgs* a, RadStream s) {
    const RadTensor* x = r3dh_opt(a, LG_X);
    const RadTensor* w = r3dh_opt(a, LG_W);
    const RadTensor* y = r3dh_opt(a, LG_Y);
    if (!x || !w || !y) return R3DH_NO(RAD_E_INVAL);
    R3DH_NEED(dt_bf16(x));
    R3DH_NEED(dt_bf16(w));
    if (y->dtype != RAD_F32) return R3DH_NO(RAD_E_DTYPE);
    if (!r3dh_contig(w)) return R3DH_NO(RAD_E_STRIDE);
    const long long n_vocab = r3dh_geti_or(a, "n_vocab", r3dh_dim(w, 0));
    const long long n_embd  = r3dh_geti_or(a, "n_embd", r3dh_dim(w, 1));
    if (n_vocab <= 0 || n_embd != 4096) return R3DH_NO(RAD_E_SHAPE);
    if (w->rank != 2 || w->shape[0] != n_vocab || w->shape[1] != n_embd)
        return R3DH_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = r3dh_rows_pitch(x, n_embd, &M);
    const long long y_ld = r3dh_rows_pitch(y, n_vocab, &My);
    if (x_ld < 0 || y_ld < 0) return R3DH_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R3DH_NO(RAD_E_SHAPE);
    if (!r3dh_aligned(x->data, 16) || !r3dh_aligned(w->data, 16) || x_ld % 8)
        return R3DH_NO(RAD_E_ALIGN);
    return r3dh_logits_gemm_bf16_cols(r3dh_addr(x), r3dh_addr(w), r3dh_addr(y), (int)M, (int)n_embd,
                                      (int)n_vocab, (int)x_ld, (int)y_ld,
                                      (long)(uintptr_t)s) == 0 ? RAD_OK : RAD_E_DEVICE;
}
