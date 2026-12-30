/* r3d_gemm_dt16_nt_m16.hip -- the skinny bf16/f16 GEMM, M <= 16.
 *
 *   y[M,N] = a[M,K] @ b[N,K]^T, f32 accumulate, narrowed once by the store.
 *
 * One output element per lane, walking k ascending. A wave covers MT activation rows by 32/MT
 * weight rows: lane l owns (m = l % MT, n = n0 + l / MT). Activation is staged in LDS (MT x 128,
 * pitch 68 dwords); for bf16, staging and weight loads widen bf16x2 -> f16x2 via bf16x2_to_f16x2
 * for dot4_f16x4, while f16 feeds dot4_f16x4 directly. Split-K reduces f32 partials in ascending
 * split order; impl == 1 dispatches to the WMMA arm (r3d_gemm_dt16_nt_m16_wmma.hip).
 */

#include <hip/hip_runtime.h>

#include "r3d.h"
#include "r3d_common.h"
#include "r3d_launch.h"

#include <algorithm>

extern "C" int r3d_gemm_nt_bf16_m16_wmma(long a, long b, long y, int M, int N, int K, int a_ld,
                                         int y_ld, int sk, int wv, int nt, long scratch,
                                         long stream);
extern "C" int r3d_gemm_nt_f16_m16_wmma(long a, long b, long y, int M, int N, int K, int a_ld,
                                        int y_ld, int sk, int wv, int nt, long scratch,
                                        long stream);

namespace {

constexpr int kBlockThreads = 256;           // eight waves, the default
constexpr int kWaves        = kBlockThreads / kWave;
constexpr int kKTile        = 128;           // k covered by one staged tile of a
constexpr int kAPitch       = kKTile / 2 + 4;   // dwords per staged row of a
constexpr int kMTMax        = 16;            // the band's upper bound
constexpr int kUnit         = 8;

inline int pick_sk(long long K, int maxsk)
{
    static const int kLadder[] = { 16, 8, 4, 2, 1 };
    for (int s : kLadder)
        if (s <= maxsk && K % ((long long)s * kUnit) == 0) return s;
    return 1;
}

struct Bf16DotDT {
    static inline bool is_dt(const RadTensor* t) { return r3d_is_bf16(t); }
    static __device__ __forceinline__ uint32_t to_f16x2(uint32_t w) { return bf16x2_to_f16x2(w); }
    static __device__ __forceinline__ r3d_u32x4 to_f16x8(r3d_u32x4 q)
    {
        return r3d_u32x4{ bf16x2_to_f16x2(q.x), bf16x2_to_f16x2(q.y),
                          bf16x2_to_f16x2(q.z), bf16x2_to_f16x2(q.w) };
    }
    static __device__ __forceinline__ float to_f32(uint16_t x) { return bf16_to_f32(x); }
    static __device__ __forceinline__ uint16_t from_f32(float v) { return f32_to_bf16(v); }
    static inline int call_wmma(long a, long b, long y, int M, int N, int K, int a_ld, int y_ld,
                                int sk, int wv, int nt, long scratch, long stream)
    {
        return r3d_gemm_nt_bf16_m16_wmma(a, b, y, M, N, K, a_ld, y_ld, sk, wv, nt, scratch,
                                         stream);
    }
};

struct F16DotDT {
    static inline bool is_dt(const RadTensor* t) { return r3d_is_f16(t); }
    static __device__ __forceinline__ uint32_t to_f16x2(uint32_t w) { return w; }
    static __device__ __forceinline__ r3d_u32x4 to_f16x8(r3d_u32x4 q) { return q; }
    static __device__ __forceinline__ float to_f32(uint16_t x) { return f16_to_f32(x); }
    static __device__ __forceinline__ uint16_t from_f32(float v) { return f32_to_f16(v); }
    static inline int call_wmma(long a, long b, long y, int M, int N, int K, int a_ld, int y_ld,
                                int sk, int wv, int nt, long scratch, long stream)
    {
        return r3d_gemm_nt_f16_m16_wmma(a, b, y, M, N, K, a_ld, y_ld, sk, wv, nt, scratch, stream);
    }
};

template <bool NT>
__device__ __forceinline__ r3d_u32x4 ldw(const uint16_t* p)
{
    if constexpr (NT) return *(const __attribute__((address_space(1))) r3d_u32x4*)p;
    else return __builtin_bit_cast(r3d_u32x4, *(const uint4*)p);
}

__device__ __forceinline__ r3d_u32x4 lds_a(const uint32_t* p)
{
    return *(const r3d_u32x4*)p;
}

template <typename DT, int MT, bool NT, bool SPLIT>
__global__ __launch_bounds__(kBlockThreads) R3D_WAVES(8) void gemm_m16_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    uint16_t* __restrict__ Y, float* __restrict__ Part,
    int M, int N, int K, int a_ld, int y_ld, int w_ld, int kslab)
{
    __shared__ uint32_t s_a[kMTMax * kAPitch];

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & (kWave - 1);
    const uint32_t wave  = tid / kWave;
    const uint32_t waves = blockDim.x / kWave;
    constexpr uint32_t kNT = kWave / MT;

    const uint32_t n0 = ((uint32_t)blockIdx.x * waves + wave) * kNT + lane / MT;
    const uint32_t m  = lane & (MT - 1);
    const int n_real = (int)(n0 < (uint32_t)N ? n0 : (uint32_t)(N - 1));
    const int m_real = (int)(m < (uint32_t)M ? m : (uint32_t)(M - 1));

    const int kbeg = (int)blockIdx.y * kslab;
    const int kend = kbeg + kslab < K ? kbeg + kslab : K;

    const uint16_t* w = B + (size_t)n_real * w_ld;
    float acc = 0.0f;

    for (int kt = kbeg; kt < kend; kt += kKTile) {
        const int kl = std::min(kKTile, kend - kt);

        const int nu = (kl + 7) / 8;
        for (int i = (int)tid; i < MT * nu; i += (int)blockDim.x) {
            const int r = i / nu, c = (i % nu) * 8;
            const int rr = r < M ? r : M - 1;
            const uint16_t* src = A + (size_t)rr * a_ld + kt + c;
            uint32_t* dst = s_a + (size_t)r * kAPitch + c / 2;
            if (c + 8 <= kl) {
                const r3d_u32x4 q = *(const __attribute__((address_space(1))) r3d_u32x4*)src;
                *(r3d_u32x4*)dst = DT::to_f16x8(q);
            } else {
                uint32_t p[4] = { 0, 0, 0, 0 };
                for (int e = 0; e < kl - c; e += 2) {
                    const uint32_t lo = ldg_u16(src + e);
                    const uint32_t hi = (e + 1 < kl) ? ldg_u16(src + e + 1) : 0u;
                    p[e / 2] = DT::to_f16x2(lo | (hi << 16));
                }
                for (int e = 0; e < (kl - c + 1) / 2; ++e) dst[e] = p[e];
            }
        }
        group_barrier();

        const uint32_t* ap = s_a + (size_t)m * kAPitch;
        const int kf = kl & ~7;
        for (int k = 0; k < kf; k += 8) {
            const r3d_u32x4 aw = lds_a(ap + k / 2);
            const r3d_u32x4 bw = DT::to_f16x8(ldw<NT>(w + kt + k));
            acc = dot4_f16x4(aw.x, aw.y, bw.x, bw.y, acc);
            acc = dot4_f16x4(aw.z, aw.w, bw.z, bw.w, acc);
        }
        for (int k = kf; k < kl; ++k)
            acc = acc + DT::to_f32((uint16_t)ldg_u16(A + (size_t)m_real * a_ld + kt + k))
                      * DT::to_f32((uint16_t)ldg_u16(w + kt + k));
        group_barrier();
    }

    const bool keep = (n0 < (uint32_t)N) && (m < (uint32_t)M);
    if (!keep) return;
    if constexpr (SPLIT) {
        Part[((size_t)blockIdx.y * M + m) * N + n0] = acc;
    } else {
        Y[(size_t)m * y_ld + n0] = DT::from_f32(acc);
    }
}

template <typename DT>
__global__ __launch_bounds__(kBlockThreads) R3D_WAVES(8) void gemm_split_reduce(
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
int gemm_nt_m16_impl(long a, long b, long y, int M, int N, int K, int a_ld,
                     int y_ld, int sk, int wv, int nt, long scratch, long stream)
{
    if (!a || !b || !y) return -1;
    if (M < 1 || N < 1 || K < 1) return -2;
    if (M > kMTMax) return -2;
    if (!a_ld) a_ld = K;
    if (!y_ld) y_ld = N;
    if (sk == 0) sk = pick_sk(K, 16);
    if (sk < 1) return -2;
    if (K % ((long long)sk * kUnit)) return -2;
    if (sk > 1 && !scratch) return -1;
    if (wv <= 0) wv = kWaves;
    if (wv != 1 && wv != 2 && wv != 4 && wv != kWaves) return -2;

    const int mt = M <= 1 ? 1 : M <= 2 ? 2 : M <= 4 ? 4 : M <= 8 ? 8 : kMTMax;
    const int kslab = K / sk;

#define R3D_M16_NT(MTV, NTV)                                                                    \
    do {                                                                                        \
        const int nt_ = (N + (kWave / MTV) - 1) / (kWave / MTV);                                \
        const dim3 grid((nt_ + wv - 1) / wv, (unsigned)sk), block((unsigned)(wv * kWave));      \
        if (sk > 1) {                                                                           \
            R3D_KLAUNCH(R3D_KNAME((gemm_m16_kernel<DT, MTV, NTV, true>)), grid, block,          \
                        (hipStream_t)stream, (const uint16_t*)a, (const uint16_t*)b,            \
                        (uint16_t*)y, (float*)scratch, M, N, K, a_ld, y_ld, K, kslab);          \
            const int mn = M * N;                                                               \
            const int nb = std::min((mn + kBlockThreads - 1) / kBlockThreads, 4096);            \
            R3D_KLAUNCH(R3D_KNAME((gemm_split_reduce<DT>)), dim3(nb), dim3(kBlockThreads),      \
                        (hipStream_t)stream, (const float*)scratch, (uint16_t*)y, M, N, y_ld,   \
                        sk);                                                                    \
        } else {                                                                                \
            R3D_KLAUNCH(R3D_KNAME((gemm_m16_kernel<DT, MTV, NTV, false>)), grid, block,         \
                        (hipStream_t)stream, (const uint16_t*)a, (const uint16_t*)b,            \
                        (uint16_t*)y, (float*)nullptr, M, N, K, a_ld, y_ld, K, kslab);          \
        }                                                                                       \
    } while (0)
#define R3D_M16_MT(MTV) do { if (nt) R3D_M16_NT(MTV, true); else R3D_M16_NT(MTV, false); } while (0)
    switch (mt) {
        case 1:  R3D_M16_MT(1);  break;
        case 2:  R3D_M16_MT(2);  break;
        case 4:  R3D_M16_MT(4);  break;
        case 8:  R3D_M16_MT(8);  break;
        default: R3D_M16_MT(16); break;
    }
#undef R3D_M16_MT
#undef R3D_M16_NT
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

enum { G_A = 0, G_B, G_Y };

template <typename DT>
int rad_gemm_nt_m16_impl(const RadArgs* a, RadStream s)
{
    const RadTensor* A = r3d_opt(a, G_A);
    const RadTensor* B = r3d_opt(a, G_B);
    const RadTensor* Y = r3d_opt(a, G_Y);
    if (!A || !B || !Y) return R3D_NO(RAD_E_INVAL);
    if (!DT::is_dt(A) || !DT::is_dt(B) || !DT::is_dt(Y)) return R3D_NO(RAD_E_DTYPE);

    const long long K = r3d_geti_or(a, "K", r3d_dim(B, (int)B->rank - 1));
    const long long N = r3d_geti_or(a, "N", r3d_dim(B, (int)B->rank - 2));
    if (K < 1 || N < 1) return R3D_NO(RAD_E_SHAPE);
    const long long nel = r3d_numel(Y);
    if (nel < N || nel % N) return R3D_NO(RAD_E_SHAPE);
    const long long M = nel / N;
    if (M < 1 || M > kMTMax) return R3D_NO(RAD_E_SHAPE);
    if (r3d_numel(A) < M * K || r3d_numel(B) < N * K) return R3D_NO(RAD_E_SHAPE);

    long long arows = 0, yrows = 0;
    const long long a_ld = r3d_rows_pitch(A, K, &arows);
    const long long y_ld = r3d_rows_pitch(Y, N, &yrows);
    if (a_ld < 0 || y_ld < 0) return R3D_NO(RAD_E_STRIDE);
    if (arows < M || yrows < M) return R3D_NO(RAD_E_SHAPE);
    if (!r3d_contig(B)) return R3D_NO(RAD_E_STRIDE);
    if (a_ld % 8) return R3D_NO(RAD_E_STRIDE);
    if (!r3d_aligned(A->data, 16) || !r3d_aligned(B->data, 16)) return R3D_NO(RAD_E_ALIGN);

    R3dGemmCfg c;
    r3d_cfg_gemm(a, &c);
    if (c.impl == 1) {
        const int e = DT::call_wmma(r3d_addr(A), r3d_addr(B), r3d_addr(Y), (int)M, (int)N, (int)K,
                                    (int)a_ld, (int)y_ld, c.sk, c.wv, c.nt,
                                    (long)(uintptr_t)a->scratch, (long)(uintptr_t)s);
        if (e == 0) return RAD_OK;
        return R3D_NO(e == -1 ? RAD_E_INVAL : e == -2 ? RAD_E_SHAPE
                                            : e == -3 ? RAD_E_STRIDE : RAD_E_DEVICE);
    }
    int wv = c.wv > 0 ? c.wv : kWaves;
    if (wv > kWaves) wv = kWaves;
    if (wv != 1 && wv != 2 && wv != 4 && wv != kWaves) return R3D_NO(RAD_E_SHAPE);
    int sk = c.sk > 0 ? c.sk : pick_sk(K, 16);
    if (sk > 16) return R3D_NO(RAD_E_SHAPE);
    if (K % ((long long)sk * kUnit)) return R3D_NO(RAD_E_SHAPE);
    if (sk > 1) {
        const long long need = (long long)sk * M * N * 4;
        if (!a->scratch || a->scratch_bytes < need) return R3D_NO(RAD_E_SCRATCH);
    }

    const int e = gemm_nt_m16_impl<DT>(r3d_addr(A), r3d_addr(B), r3d_addr(Y), (int)M, (int)N,
                                       (int)K, (int)a_ld, (int)y_ld, sk, wv, c.nt,
                                       (long)(uintptr_t)(sk > 1 ? a->scratch : nullptr),
                                       (long)(uintptr_t)s);
    if (e == 0) return RAD_OK;
    return R3D_NO(e == -1 ? RAD_E_INVAL : e == -2 ? RAD_E_SHAPE
                          : e == -3 ? RAD_E_STRIDE : RAD_E_DEVICE);
}

}  // namespace

extern "C" int r3d_gemm_nt_bf16_m16(long a, long b, long y, int M, int N, int K, int a_ld,
                                    int y_ld, int sk, int wv, int nt, long scratch, long stream)
{
    return gemm_nt_m16_impl<Bf16DotDT>(a, b, y, M, N, K, a_ld, y_ld, sk, wv, nt, scratch, stream);
}

extern "C" int r3d_rad_gemm_nt_bf16_m16(const RadArgs* a, RadStream s)
{
    return rad_gemm_nt_m16_impl<Bf16DotDT>(a, s);
}

extern "C" int r3d_gemm_nt_f16_m16(long a, long b, long y, int M, int N, int K, int a_ld,
                                   int y_ld, int sk, int wv, int nt, long scratch, long stream)
{
    return gemm_nt_m16_impl<F16DotDT>(a, b, y, M, N, K, a_ld, y_ld, sk, wv, nt, scratch, stream);
}

extern "C" int r3d_rad_gemm_nt_f16_m16(const RadArgs* a, RadStream s)
{
    return rad_gemm_nt_m16_impl<F16DotDT>(a, s);
}
