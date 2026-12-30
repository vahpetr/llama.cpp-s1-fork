/* r3d_gemm_dt16_nt_m16_wmma.hip -- the wave-matrix arm of the skinny bf16/f16 GEMM, M <= 16.
 *
 *   y[M,N] = a[M,K] @ b[N,K]^T, f32 accumulate, narrowed once by the store.
 *
 * The dot2 arm (r3d_gemm_dt16_nt_m16.hip) owns one output element a lane and folds k in
 * ascending pairs; this arm issues V_WMMA_F32_16X16X16_{BF16,F16} over a 16x16x16 tile, a wave a
 * tile, and the two arms are two points of the row's `impl` axis.
 *
 * One wave owns a 16x16 output tile and walks k in 16-wide steps, one wmma a step:
 *   A fragment: lane L holds row L % 16 of the tile, 16 elements in eight packed VGPRs
 *   B fragment: lane L holds column L % 16 of the tile, 16 elements in eight packed VGPRs
 *   C/D:        lane L, VGPR g holds D[g * 2 + L / 16][L % 16], eight f32 a lane
 *
 * Activation is staged in LDS in its native 16-bit format (16 x 128, pitch 68 dwords, 4.25 KiB);
 * weights stream from global. Split-K requires K % (sk * 16) == 0.
 */

#include <hip/hip_runtime.h>

#include "r3d.h"
#include "r3d_common.h"
#include "r3d_launch.h"

#include <algorithm>

namespace {

constexpr int kBlockThreads = 256;           // eight waves, the default
constexpr int kWaves        = kBlockThreads / kWave;
constexpr int kKTile        = 128;           // k a staged tile covers, eight wmma steps
constexpr int kAPitch       = kKTile / 2 + 4;   // dwords a staged a row, the dot2 arm's 68
constexpr int kUnit         = 16;            // k a wmma step consumes: a slab's law

#define R3D_U16(w) ((short)((w) & 0xffffu)), ((short)((w) >> 16))
#define R3D_F16(w) __builtin_bit_cast(_Float16, (uint16_t)((w) & 0xffffu)), \
                   __builtin_bit_cast(_Float16, (uint16_t)((w) >> 16))

struct Bf16WmmaDT {
    static __device__ __forceinline__ v8float step(
        r3d_u32x4 a0, r3d_u32x4 a1, r3d_u32x4 b0, r3d_u32x4 b1, v8float acc)
    {
        const v16short fa = v16short{ R3D_U16(a0.x), R3D_U16(a0.y), R3D_U16(a0.z),
                                      R3D_U16(a0.w), R3D_U16(a1.x), R3D_U16(a1.y),
                                      R3D_U16(a1.z), R3D_U16(a1.w) };
        const v16short fb = v16short{ R3D_U16(b0.x), R3D_U16(b0.y), R3D_U16(b0.z),
                                      R3D_U16(b0.w), R3D_U16(b1.x), R3D_U16(b1.y),
                                      R3D_U16(b1.z), R3D_U16(b1.w) };
        return wmma_bf16(fa, fb, acc);
    }
    static __device__ __forceinline__ uint16_t from_f32(float v) { return f32_to_bf16(v); }
};

struct F16WmmaDT {
    static __device__ __forceinline__ v8float step(
        r3d_u32x4 a0, r3d_u32x4 a1, r3d_u32x4 b0, r3d_u32x4 b1, v8float acc)
    {
        const v16half fa = v16half{ R3D_F16(a0.x), R3D_F16(a0.y), R3D_F16(a0.z),
                                    R3D_F16(a0.w), R3D_F16(a1.x), R3D_F16(a1.y),
                                    R3D_F16(a1.z), R3D_F16(a1.w) };
        const v16half fb = v16half{ R3D_F16(b0.x), R3D_F16(b0.y), R3D_F16(b0.z),
                                    R3D_F16(b0.w), R3D_F16(b1.x), R3D_F16(b1.y),
                                    R3D_F16(b1.z), R3D_F16(b1.w) };
        return wmma_f16(fa, fb, acc);
    }
    static __device__ __forceinline__ uint16_t from_f32(float v) { return f32_to_f16(v); }
};

#undef R3D_U16
#undef R3D_F16

template <bool NT>
__device__ __forceinline__ r3d_u32x4 ldw(const uint16_t* p)
{
    if constexpr (NT) return *(const __attribute__((address_space(1))) r3d_u32x4*)p;
    else return __builtin_bit_cast(r3d_u32x4, *(const uint4*)p);
}

template <typename DT, bool NT, bool SPLIT>
__global__ __launch_bounds__(kBlockThreads) R3D_WAVES(8) void gemm_m16_wmma_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    uint16_t* __restrict__ Y, float* __restrict__ Part,
    int M, int N, int K, int a_ld, int y_ld, int w_ld, int kslab)
{
    __shared__ uint32_t s_a[16 * kAPitch];

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & (kWave - 1);
    const uint32_t wave  = tid / kWave;
    const uint32_t waves = blockDim.x / kWave;
    const uint32_t r     = lane & 15;

    const uint32_t n0 = ((uint32_t)blockIdx.x * waves + wave) * 16 + r;
    const int n_real = (int)(n0 < (uint32_t)N ? n0 : (uint32_t)(N - 1));

    const int kbeg = (int)blockIdx.y * kslab;
    const int kend = kbeg + kslab < K ? kbeg + kslab : K;

    const uint16_t* w = B + (size_t)n_real * w_ld;
    v8float acc = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

    for (int kt = kbeg; kt < kend; kt += kKTile) {
        const int kl = std::min(kKTile, kend - kt);

        const int nu = (kl + 7) / 8;
        for (int i = (int)tid; i < 16 * nu; i += (int)blockDim.x) {
            const int row = i / nu, c = (i % nu) * 8;
            const int rr = row < M ? row : M - 1;
            const uint16_t* src = A + (size_t)rr * a_ld + kt + c;
            uint32_t* dst = s_a + (size_t)row * kAPitch + c / 2;
            if (c + 8 <= kl) {
                const r3d_u32x4 q = *(const __attribute__((address_space(1))) r3d_u32x4*)src;
                *(r3d_u32x4*)dst = q;
            } else {
                uint32_t p[4] = { 0, 0, 0, 0 };
                for (int e = 0; e < kl - c; e += 2) {
                    const uint32_t lo = ldg_u16(src + e);
                    const uint32_t hi = (e + 1 < kl - c) ? ldg_u16(src + e + 1) : 0u;
                    p[e / 2] = lo | (hi << 16);
                }
                for (int e = 0; e < (kl - c + 1) / 2; ++e) dst[e] = p[e];
            }
        }
        group_barrier();

        const uint32_t* ap = s_a + (size_t)r * kAPitch;
        for (int k = 0; k < kl; k += 16) {
            const r3d_u32x4 a0 = *(const r3d_u32x4*)(ap + k / 2);
            const r3d_u32x4 a1 = *(const r3d_u32x4*)(ap + k / 2 + 4);
            const r3d_u32x4 b0 = ldw<NT>(w + kt + k);
            const r3d_u32x4 b1 = ldw<NT>(w + kt + k + 8);
            acc = DT::step(a0, a1, b0, b1, acc);
        }
        group_barrier();
    }

    const bool keep = (n0 < (uint32_t)N);
    if (!keep) return;
    for (int g = 0; g < 8; ++g) {
        const int m = g * 2 + (int)(lane >> 4);
        if (m >= M) continue;
        if constexpr (SPLIT)
            Part[((size_t)blockIdx.y * M + m) * N + n0] = acc[g];
        else
            Y[(size_t)m * y_ld + n0] = DT::from_f32(acc[g]);
    }
}

template <typename DT>
__global__ __launch_bounds__(kBlockThreads) R3D_WAVES(8) void gemm_m16_wmma_split_reduce(
    const float* __restrict__ Part, uint16_t* __restrict__ Y, int M, int N, int y_ld, int sk)
{
    const int mn = M * N;
    const int stride = gridDim.x * kBlockThreads;
    for (int i = blockIdx.x * kBlockThreads + threadIdx.x; i < mn; i += stride) {
        const int m = i / N, n = i - m * N;
        const float* p = Part + (size_t)m * N + n;
        float v = p[0];
        for (int s = 1; s < sk; ++s) v = v + p[(size_t)s * M * N];
        Y[(size_t)m * y_ld + n] = DT::from_f32(v);
    }
}

template <typename DT>
int gemm_nt_m16_wmma_impl(long a, long b, long y, int M, int N, int K, int a_ld,
                          int y_ld, int sk, int wv, int nt, long scratch, long stream)
{
    if (!a || !b || !y) return -1;
    if (M < 1 || N < 1 || K < 1) return -2;
    if (M > 16) return -2;
    if (!a_ld) a_ld = K;
    if (!y_ld) y_ld = N;
    if (sk == 0) {
        static const int kLadder[] = { 16, 8, 4, 2, 1 };
        for (int s : kLadder)
            if (s > 1 ? K % ((long long)s * kUnit) == 0 : true) { sk = s; break; }
    }
    if (sk < 1) return -2;
    if (K % ((long long)sk * kUnit)) return -2;
    if (sk > 1 && !scratch) return -1;
    if (wv <= 0) wv = kWaves;
    if (wv != 1 && wv != 2 && wv != 4 && wv != kWaves) return -2;

    const int kslab = K / sk;

#define R3D_WNT(NTV)                                                                           \
    do {                                                                                        \
        const int nt_ = (N + 15) / 16;                                                          \
        const dim3 grid((nt_ + wv - 1) / wv, (unsigned)sk), block((unsigned)(wv * kWave));      \
        if (sk > 1) {                                                                           \
            R3D_KLAUNCH(R3D_KNAME((gemm_m16_wmma_kernel<DT, NTV, true>)), grid, block,          \
                        (hipStream_t)stream, (const uint16_t*)a, (const uint16_t*)b,            \
                        (uint16_t*)y, (float*)scratch, M, N, K, a_ld, y_ld, K, kslab);          \
            const int mn = M * N;                                                               \
            const int nb = std::min((mn + kBlockThreads - 1) / kBlockThreads, 4096);            \
            R3D_KLAUNCH(R3D_KNAME((gemm_m16_wmma_split_reduce<DT>)), dim3(nb),                  \
                        dim3(kBlockThreads), (hipStream_t)stream, (const float*)scratch,        \
                        (uint16_t*)y, M, N, y_ld, sk);                                          \
        } else {                                                                                \
            R3D_KLAUNCH(R3D_KNAME((gemm_m16_wmma_kernel<DT, NTV, false>)), grid, block,         \
                        (hipStream_t)stream, (const uint16_t*)a, (const uint16_t*)b,            \
                        (uint16_t*)y, (float*)nullptr, M, N, K, a_ld, y_ld, K, kslab);          \
        }                                                                                       \
    } while (0)
    if (nt) R3D_WNT(true);
    else R3D_WNT(false);
#undef R3D_WNT
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

}  // namespace

extern "C" int r3d_gemm_nt_bf16_m16_wmma(long a, long b, long y, int M, int N, int K, int a_ld,
                                         int y_ld, int sk, int wv, int nt, long scratch,
                                         long stream)
{
    return gemm_nt_m16_wmma_impl<Bf16WmmaDT>(a, b, y, M, N, K, a_ld, y_ld, sk, wv, nt, scratch,
                                             stream);
}

extern "C" int r3d_gemm_nt_f16_m16_wmma(long a, long b, long y, int M, int N, int K, int a_ld,
                                        int y_ld, int sk, int wv, int nt, long scratch,
                                        long stream)
{
    return gemm_nt_m16_wmma_impl<F16WmmaDT>(a, b, y, M, N, K, a_ld, y_ld, sk, wv, nt, scratch,
                                            stream);
}
