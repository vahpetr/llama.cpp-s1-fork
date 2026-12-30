/* r3d_gemm_w4a8_skinny.hip -- gemm_nt_q at dtype=w4a8, decode heights: one wave streams
 * columns once for all M rows, x staged in LDS, weight loads issued before the barrier.
 *
 * Layout: a block serves 8 waves, each wave 2*CPW columns (half selects the lane's half of
 * the pair), so 16*CPW columns a block. A lane owns 32 codes of one 128-group (seg = lane & 15,
 * four lanes per group), for CPW columns and all MT rows. One step covers kKC = 512 codes
 * (four groups); the weight read is once per (column, step) for the whole MT-row tile, and the
 * activation is staged row-major in sX. Each lane accumulates sum(int32 group sub-sum * f16
 * group scale) in f32 with one fma per step; after K the 16 lanes of a half are summed with a
 * fixed xor tree, then the row's activation scale is applied once and the result is narrowed to
 * bf16 at the store. When the weight row pitch b_rb is a multiple of 1024 bytes, blocks rotate
 * their starting K step by blockIdx.x modulo the slice's step count and rows are interleaved
 * across blocks (j * gridDim.x + blockIdx.x), so concurrent blocks do not stream the same
 * power-of-two-strided addresses in lockstep. A launch splits K into up to 8 slices
 * (w4a8_skinny_reduce adds them in slice order) when the weight is large or the wave-matrix
 * arm runs. M >= 9 takes the wave-matrix arm: w4a8_skinny_wmma_kernel, one 16x16 tile a
 * wave over the same staged X and weight stream.
 */

#include "r3d_common.h"
#include "r3d_codecs.h"
#include "r3d_launch.h"
#include "r3d_args.h"
#include <map>
#include <mutex>
#include <cstdlib>
#include <atomic>

namespace {

constexpr int kThreads = 256;
constexpr int kWaves    = 8;
constexpr int kWave     = 32;
constexpr int kKC       = 512;
constexpr int kGroup    = 128;
constexpr int kMTMax    = 16;

__device__ __forceinline__ uint32_t i4x4_to_i8x4(uint32_t u)
{
    const uint32_t x = (u & 0xFu) | ((u & 0xF0u) << 4) | ((u & 0xF00u) << 8) | ((u & 0xF000u) << 12);
    return ((x ^ 0x08080808u) + 0x78787878u) ^ 0x80808080u;
}

__device__ __forceinline__ int sdot8(int a, int b, int c)
{
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

typedef unsigned int sk_v4u __attribute__((ext_vector_type(4)));

template <int MT, int CPW>
__global__ void __launch_bounds__(kThreads)
w4a8_skinny_kernel(const int8_t* a, const float* sa, const uint8_t* b, int b_rb,
                   const uint16_t* sb, int sb_rb, uint16_t* y, int M, int N, int K,
                   int a_ld, int y_ld, float* part, int zs, int stag)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int half = lane >> 4;
    const int seg = lane & 15;
    const int grp = seg >> 2;
    (void)grp;
    const int nstep = (K + kKC - 1) / kKC;
    const int kbeg = (int)((long long)blockIdx.y * nstep / zs) * kKC;
    const int kend = min(K, (int)((long long)(blockIdx.y + 1) * nstep / zs) * kKC);
    const int ns = (kend - kbeg + kKC - 1) / kKC;
    const int rot = (stag && ns > 1) ? (int)(blockIdx.x % (unsigned)ns) : 0;

    int n[CPW];
    bool live[CPW];
    int nrow[CPW];
#pragma unroll
    for (int c = 0; c < CPW; ++c) {
        const int j = wave * 2 * CPW + c * 2 + half;
        n[c] = stag ? j * (int)gridDim.x + (int)blockIdx.x : (int)blockIdx.x * 16 * CPW + j;
        live[c] = n[c] < N;
        nrow[c] = live[c] ? n[c] : N - 1;
    }

    __shared__ __align__(16) int8_t sX[MT * kKC];
    __shared__ float sSa[MT];
    if (tid < MT) sSa[tid] = tid < M ? sa[tid] : 0.0f;

    float acc[CPW][MT] = {0};

    uint4 wv[CPW], wn[CPW];
    float sc[CPW], sn[CPW];

#define R3D_WLOAD(KB, WV, SC)                                                                       \
    do {                                                                                            \
        const int kk_ = (KB) + seg * 32;                                                            \
        _Pragma("unroll")                                                                           \
        for (int c = 0; c < CPW; ++c) {                                                             \
            if (kk_ < K && live[c])                                                                 \
                { typedef unsigned int v4u_ __attribute__((ext_vector_type(4))); const v4u_ t_ = __builtin_nontemporal_load((const v4u_*)(b + (long long)nrow[c] * b_rb + kk_ / 2)); WV[c] = make_uint4(t_.x, t_.y, t_.z, t_.w); } \
            else                                                                                    \
                WV[c] = make_uint4(0, 0, 0, 0);                                                     \
            SC[c] = (kk_ < K) ? f16_to_f32(sb[(long long)nrow[c] * sb_rb + kk_ / kGroup]) : 0.0f;   \
        }                                                                                           \
    } while (0)

    R3D_WLOAD(kbeg + rot * kKC, wv, sc);

    for (int i = 0; i < ns; ++i) {
        const int k0 = kbeg + ((i + rot) % ns) * kKC;
        /* stage x: one dword a row at a time, step-major order into sX */
        for (int i = tid; i < MT * (kKC / 4); i += kThreads) {
            const int r = i / (kKC / 4);
            const int d = i % (kKC / 4);
            const int kd = k0 + 4 * d;
            uint32_t w = 0;
            if (r < M && kd < K)
                w = *(const uint32_t*)(a + (long long)r * a_ld + kd);
            ((uint32_t*)sX)[r * (kKC / 4) + d] = w;
        }
        __syncthreads();

        /* software pipeline: next step's weights in flight during this step's compute */
        if (i + 1 < ns) R3D_WLOAD(kbeg + ((i + 1 + rot) % ns) * kKC, wn, sn);

        uint32_t wd[CPW][8];
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            wd[c][0] = i4x4_to_i8x4(wv[c].x & 0xFFFFu);
            wd[c][1] = i4x4_to_i8x4(wv[c].x >> 16);
            wd[c][2] = i4x4_to_i8x4(wv[c].y & 0xFFFFu);
            wd[c][3] = i4x4_to_i8x4(wv[c].y >> 16);
            wd[c][4] = i4x4_to_i8x4(wv[c].z & 0xFFFFu);
            wd[c][5] = i4x4_to_i8x4(wv[c].z >> 16);
            wd[c][6] = i4x4_to_i8x4(wv[c].w & 0xFFFFu);
            wd[c][7] = i4x4_to_i8x4(wv[c].w >> 16);
        }

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const uint4 xa = *(const uint4*)(((const uint32_t*)sX) + m * (kKC / 4) + seg * 8);
            const uint4 xb = *(const uint4*)(((const uint32_t*)sX) + m * (kKC / 4) + seg * 8 + 4);
            const int x[8] = { (int)xa.x, (int)xa.z, (int)xa.y, (int)xa.w,
                               (int)xb.x, (int)xb.z, (int)xb.y, (int)xb.w };
#pragma unroll
            for (int c = 0; c < CPW; ++c) {
                int s = 0;
#pragma unroll
                for (int q = 0; q < 8; ++q)
                    s = sdot8(x[q], (int)wd[c][q], s);
                acc[c][m] = __builtin_fmaf((float)s, sc[c], acc[c][m]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            wv[c] = wn[c];
            sc[c] = sn[c];
        }
    }
#undef R3D_WLOAD

#pragma unroll
    for (int c = 0; c < CPW; ++c) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = acc[c][m];
            v += __shfl_xor(v, 1, 32);
            v += __shfl_xor(v, 2, 32);
            v += __shfl_xor(v, 4, 32);
            v += __shfl_xor(v, 8, 32);
            acc[c][m] = v * sSa[m];
        }
    }

    if (seg == 0) {
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            if (live[c]) {
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < M) {
                        if (zs == 1)
                            y[(long long)m * y_ld + n[c]] = f32_to_bf16(acc[c][m]);
                        else
                            part[((long long)blockIdx.y * M + m) * N + n[c]] = acc[c][m];
                    }
                }
            }
        }
    }
}

/* wave-matrix arm for M 9..16. One wave owns 16 columns (one wave of the 16x16 tile per
 * 16-group); X is staged as MT=16 rows in LDS and read as the A fragments, the weight's 128-code
 * group decoded to 8 B fragments and consumed by 8 chained iu8 WMMAs. Two group loads are in
 * flight ahead of the current group (the group + 2 load is issued before the group's WMMAs). */
__global__ void __launch_bounds__(kThreads)
w4a8_skinny_wmma_kernel(const int8_t* a, const float* sa, const uint8_t* b, int b_rb,
                        const uint16_t* sb, int sb_rb, uint16_t* y, int M, int N, int K,
                        int a_ld, int y_ld, float* part, int zs, int stag)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int col = ((int)blockIdx.x * 8 + wave) * 16 + (lane & 15);
    const bool live = col < N;
    const int nrow = live ? col : N - 1;
    const int nstep = (K + kKC - 1) / kKC;
    const int kbeg = (int)((long long)blockIdx.y * nstep / zs) * kKC;
    const int kend = min(K, (int)((long long)(blockIdx.y + 1) * nstep / zs) * kKC);
    const int ns = (kend - kbeg + kKC - 1) / kKC;
    const int rot = (stag && ns > 1) ? (int)(blockIdx.x % (unsigned)ns) : 0;

    __shared__ __align__(16) int8_t sX[16 * kKC];
    __shared__ float sSa[16];
    if (tid < 16) sSa[tid] = tid < M ? sa[tid] : 0.0f;

    float acc[8] = {0};
    sk_v4u raw[2][4];
    uint16_t sc[2];

#define R3D_WMMA_LOAD(DSTRAW, DSTSC, G)                                                           \
    do {                                                                                          \
        const int gk_ = k0 + (G) * kGroup;                                                        \
        if (live && gk_ < K) {                                                                    \
            const uint8_t* p_ = b + (long long)nrow * b_rb + (gk_ >> 1);                          \
            DSTRAW[0] = __builtin_nontemporal_load((const sk_v4u*)p_);                            \
            DSTRAW[1] = __builtin_nontemporal_load((const sk_v4u*)(p_ + 16));                     \
            DSTRAW[2] = __builtin_nontemporal_load((const sk_v4u*)(p_ + 32));                     \
            DSTRAW[3] = __builtin_nontemporal_load((const sk_v4u*)(p_ + 48));                     \
            DSTSC = __builtin_nontemporal_load((const uint16_t*)(sb + (long long)nrow * sb_rb   \
                                                                 + gk_ / kGroup));               \
        } else {                                                                                  \
            DSTRAW[0] = sk_v4u(0u); DSTRAW[1] = sk_v4u(0u);                                       \
            DSTRAW[2] = sk_v4u(0u); DSTRAW[3] = sk_v4u(0u);                                       \
            DSTSC = 0;                                                                            \
        }                                                                                         \
    } while (0)

    for (int i = 0; i < ns; ++i) {
        const int k0 = kbeg + ((i + rot) % ns) * kKC;
        R3D_WMMA_LOAD(raw[0], sc[0], 0);
        R3D_WMMA_LOAD(raw[1], sc[1], 1);
        /* stage x: one dword a row at a time, step-major order into sX */
        for (int j = tid; j < 16 * (kKC / 4); j += kThreads) {
            const int r = j / (kKC / 4);
            const int d = j % (kKC / 4);
            const int kd = k0 + 4 * d;
            uint32_t w = 0;
            if (r < M && kd < K)
                w = *(const uint32_t*)(a + (long long)r * a_ld + kd);
            ((uint32_t*)sX)[r * (kKC / 4) + d] = w;
        }
        __syncthreads();

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int s = g & 1;
            const float wsc = f16_to_f32(sc[s]);
            v4int bf[8];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const sk_v4u rw = raw[s][q];
                bf[2 * q] = v4int{ (int)i4x4_to_i8x4(rw.x & 0xFFFFu), (int)i4x4_to_i8x4(rw.x >> 16),
                                   (int)i4x4_to_i8x4(rw.y & 0xFFFFu), (int)i4x4_to_i8x4(rw.y >> 16) };
                bf[2 * q + 1] = v4int{ (int)i4x4_to_i8x4(rw.z & 0xFFFFu), (int)i4x4_to_i8x4(rw.z >> 16),
                                       (int)i4x4_to_i8x4(rw.w & 0xFFFFu), (int)i4x4_to_i8x4(rw.w >> 16) };
            }
            if (g + 2 < 4) R3D_WMMA_LOAD(raw[s], sc[s], g + 2);
            v8int rawacc = v8int(0);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint4 xm = *(const uint4*)(sX + (lane & 15) * kKC + g * kGroup + ks * 16);
                const v4int af = v4int{ (int)xm.x, (int)xm.z, (int)xm.y, (int)xm.w };
                rawacc = wmma_i8(af, bf[ks], rawacc);
            }
#pragma unroll
            for (int t = 0; t < 8; ++t)
                acc[t] = __builtin_fmaf((float)rawacc[t], wsc, acc[t]);
        }
        __syncthreads();
    }
#undef R3D_WMMA_LOAD

#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int m = 2 * t + (lane >> 4);
        if (live && m < M) {
            const float v = acc[t] * sSa[m];
            if (zs == 1)
                y[(long long)m * y_ld + col] = f32_to_bf16(v);
            else
                part[((long long)blockIdx.y * M + m) * N + col] = v;
        }
    }
}

__global__ void __launch_bounds__(256)
w4a8_skinny_reduce(const float* part, uint16_t* y, int M, int N, int y_ld, int zs)
{
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= (long long)M * N) return;
    const int m = (int)(i / N), n = (int)(i % N);
    float v = 0.0f;
    for (int z = 0; z < zs; ++z) v += part[((long long)z * M + m) * N + n];
    y[(long long)m * y_ld + n] = f32_to_bf16(v);
}

static std::atomic<int> s_force_zs{0};
/* Test hook, found by the selftest with dlsym: 1..8 forces that split factor (clamped to the step
 * count) so the reduce kernel is checked on small shapes; 0 restores the heuristic. */
extern "C" void r3d_w4a8_skinny_force_split(int zs) { s_force_zs.store(zs); }

static std::mutex s_part_mu;
static std::map<std::pair<int, long>, std::pair<float*, size_t>> s_part;

static float* skinny_part(long stream, size_t bytes)
{
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return nullptr;
    /* the default stream names a different queue on each device, so the stream alone is not a key */
    if (bytes < ((size_t)32 << 20)) bytes = (size_t)32 << 20;  /* one fixed 32 MiB buffer (8 splits x 16 rows x 64K cols) so the pointer never moves under a recorded pass */
    std::lock_guard<std::mutex> lk(s_part_mu);
    const std::pair<int, long> key(dev, stream);
    auto it = s_part.find(key);
    if (it != s_part.end() && it->second.second >= bytes) return it->second.first;
    if (it != s_part.end()) {
        if (it->second.first) {
            (void)hipDeviceSynchronize();
            (void)hipFree(it->second.first);
        }
        float* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) {
            s_part.erase(it);
            return nullptr;
        }
        it->second = std::make_pair(p, bytes);
        return p;
    }
    float* p = nullptr;
    if (hipMalloc(&p, bytes) != hipSuccess) return nullptr;
    s_part.emplace(key, std::make_pair(p, bytes));
    return p;
}

static constexpr long long kSplitMinWeightBytes = 32ll << 20;  /* below this the weight fits a short stream: split-K measured slower at 13.6 MB (4096x6656, 6656x4096) and faster at 66.5 MB (down) */
int w4a8_skinny_launch(long a, long a_scale, long b, long b_scale, long y,
                       int M, int N, int K, int a_ld, int y_ld, long long b_rb,
                       long long sb_rb, long stream)
{
    if (!a || !a_scale || !b || !b_scale || !y) return -1;
    if (M < 1 || N < 1 || K < 1) return -2;
    if (M > kMTMax) return -2;
    if (K % kGroup) return -2;
    int mt = 1;
    while (mt < M && mt < kMTMax) mt *= 2;
    if (!a_ld) a_ld = K;
    if (!y_ld) y_ld = N;
    if (a_ld % 4) return -3;
    if (y_ld < N) return -3;
    if (!b_rb) b_rb = K / 2;
    if (b_rb < K / 2) return -3;
    if (b_rb & 15) return -5;
    if (!sb_rb) sb_rb = K / kGroup;
    if (sb_rb < K / kGroup) return -3;
    if (((uintptr_t)a & 3u) || ((uintptr_t)b & 15u)) return -5;

    int cpw = 1;
    if ((N + 32 - 1) / 32 >= 384) cpw = 2;
    const bool use_wmma = M >= 9;  /* the wave-matrix arm from 9 rows */
    const int blocks = use_wmma ? (N + 127) / 128 : (N + 16 * cpw - 1) / (16 * cpw);
    const int stag = ((b_rb & 1023) == 0) ? 1 : 0;  /* stagger only when the row pitch is a multiple of 1 KiB: K=4096 (2048 B) yes; K=6656 (3328 B) and K=19968 (9984 B) no, they regressed */
    const int nstep = (K + kKC - 1) / kKC;
    int zs = 1;
    if (use_wmma || (long long)N * K / 2 >= kSplitMinWeightBytes)
        while (zs < 8 && (use_wmma ? blocks * zs * 2 <= 256 && (K / 128) / (zs * 2) >= 12 : blocks * zs < 768 && nstep / (zs * 2) >= 3)) zs *= 2;  /* WMMA wants ~256 blocks and >= 12 groups a split */
    { const int fz = s_force_zs.load(); if (fz >= 1 && fz <= 8) zs = fz < nstep ? fz : nstep; }
    while (zs > 1 && (size_t)zs * (size_t)M * (size_t)N * 4u > ((size_t)32 << 20)) zs /= 2;
    float* part = nullptr;
    if (zs > 1) {
        part = skinny_part(stream, (size_t)zs * M * N * 4);
        if (!part) return -4;
    }

#define R3D_SKINNY_LAUNCH(MT, CPW)                                                                     \
    do {                                                                                               \
        const dim3 grid((N + 16 * CPW - 1) / (16 * CPW), (unsigned)zs);                               \
        R3D_KLAUNCH(R3D_KNAME((w4a8_skinny_kernel<MT, CPW>)), grid, dim3(kThreads), (hipStream_t)stream, \
                    (const int8_t*)a, (const float*)a_scale, (const uint8_t*)b, (int)b_rb,              \
                    (const uint16_t*)b_scale, (int)sb_rb, (uint16_t*)y, M, N, K, a_ld, y_ld, part, zs, stag); \
    } while (0)
#define R3D_SKINNY_SWITCH(MT)                                    \
    case MT:                                                     \
        switch (cpw) {                                           \
            case 4: R3D_SKINNY_LAUNCH(MT, 4); break;             \
            case 2: R3D_SKINNY_LAUNCH(MT, 2); break;             \
            default: R3D_SKINNY_LAUNCH(MT, 1); break;            \
        }                                                        \
        break;
    if (use_wmma) {
        const dim3 grid((N + 127) / 128, (unsigned)zs);
        R3D_KLAUNCH(R3D_KNAME(w4a8_skinny_wmma_kernel), grid, dim3(kThreads), (hipStream_t)stream,
                    (const int8_t*)a, (const float*)a_scale, (const uint8_t*)b, (int)b_rb,
                    (const uint16_t*)b_scale, (int)sb_rb, (uint16_t*)y, M, N, K, a_ld, y_ld, part, zs, stag);
    } else switch (mt) {
        R3D_SKINNY_SWITCH(1)
        R3D_SKINNY_SWITCH(2)
        R3D_SKINNY_SWITCH(4)
        R3D_SKINNY_SWITCH(8)
        default: R3D_SKINNY_SWITCH(16)
    }
    if (zs > 1) {
        R3D_KLAUNCH(R3D_KNAME(w4a8_skinny_reduce), dim3(((long long)M * N + 255) / 256), dim3(256),
                    (hipStream_t)stream, (const float*)part, (uint16_t*)y, M, N, y_ld, zs);
    }
#undef R3D_SKINNY_SWITCH
#undef R3D_SKINNY_LAUNCH
    return hipGetLastError() == hipSuccess ? 0 : -4;
}
extern "C" int r3d_rad_gemm_nt_q_w4a8_skinny(const RadArgs* a, RadStream s)
{
    if (!a) return R3D_NO(RAD_E_INVAL);
    const char* dt = r3d_gets(a, "dtype");
    if (dt && std::strcmp(dt, "w4a8") != 0) return R3D_NO(RAD_E_DTYPE);

    const RadTensor* A = r3d_opt(a, 0);
    const RadTensor* AS = r3d_opt(a, 1);
    const RadTensor* B = r3d_opt(a, 2);
    const RadTensor* BS = r3d_opt(a, 3);
    const RadTensor* Y = r3d_opt(a, 4);
    const RadTensor* ASUM = r3d_opt(a, 5);
    const RadTensor* BREF = r3d_opt(a, 6);
    if (!r3d_p(A) || !r3d_p(AS) || !r3d_p(B) || !r3d_p(BS) || !r3d_p(Y))
        return R3D_NO(RAD_E_INVAL);
    if (r3d_has(ASUM) || r3d_has(BREF)) return R3D_NO(RAD_E_DTYPE);   /* symmetric: nothing to remove */

    if (!r3d_is_i8(A)) return R3D_NO(RAD_E_DTYPE);
    if (!r3d_is_f32(AS)) return R3D_NO(RAD_E_DTYPE);
    if (B->dtype != RAD_I4) return R3D_NO(RAD_E_DTYPE);
    if (BS->dtype != RAD_F16) return R3D_NO(RAD_E_DTYPE);
    if (!r3d_is_bf16(Y)) return R3D_NO(RAD_E_DTYPE);

    const long long N = r3d_geti_or(a, "N", 0), K = r3d_geti_or(a, "K", 0);
    if (N < 1 || K < 1) return R3D_NO(RAD_E_SHAPE);
    if (K % kGroup) return R3D_NO(RAD_E_SHAPE);

    const long long ynel = r3d_numel(Y);
    if (ynel % N) return R3D_NO(RAD_E_SHAPE);
    const long long M = ynel / N;
    if (M < 1 || M > kMTMax) return R3D_NO(RAD_E_SHAPE);

    if (r3d_numel(A) < M * K) return R3D_NO(RAD_E_SHAPE);
    if (r3d_numel(AS) < M) return R3D_NO(RAD_E_SHAPE);
    if (r3d_numel(B) < N * K) return R3D_NO(RAD_E_SHAPE);
    if (r3d_numel(BS) < N * (K / kGroup)) return R3D_NO(RAD_E_SHAPE);

    const long long ap = r3d_row_pitch(A);
    if (ap < K || ap % 4) return R3D_NO(RAD_E_STRIDE);
    if (!r3d_contig(B)) return R3D_NO(RAD_E_STRIDE);
    long long yrows = 0;
    const long long yp = r3d_rows_pitch(Y, N, &yrows);
    if (yp < N) return R3D_NO(RAD_E_STRIDE);
    if (!r3d_aligned(r3d_p(A), 4) || !r3d_aligned(r3d_p(B), 16)) return R3D_NO(RAD_E_ALIGN);

    const long long bbr = r3d_row_pitch(B) / 2;   /* I4 pitch is in elements, two per byte */
    const int rc = w4a8_skinny_launch(r3d_addr(A), r3d_addr(AS), r3d_addr(B), r3d_addr(BS),
                                          r3d_addr(Y), (int)M, (int)N, (int)K, (int)ap, (int)yp,
                                          bbr, (long long)r3d_row_pitch(BS), (long)s);
    if (rc == -1) return R3D_NO(RAD_E_INVAL);
    if (rc == -2) return R3D_NO(RAD_E_SHAPE);
    if (rc == -3) return R3D_NO(RAD_E_STRIDE);
    if (rc == -5) return R3D_NO(RAD_E_ALIGN);
    if (rc == -4) return R3D_NO(RAD_E_DEVICE);
    return RAD_OK;
}

}   // namespace
