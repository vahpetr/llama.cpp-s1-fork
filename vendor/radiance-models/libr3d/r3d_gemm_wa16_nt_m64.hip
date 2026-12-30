/* r3d_gemm_wa16_nt_m64.hip -- the 4-bit and 5-bit-weight, f16-activation GEMM, M <= 64.
 *
 *   y[M,N] = a[M,K] @ dequant(wq[, hi])[N,K]^T, f32 accumulate, narrowed once by the store.
 *
 * Bits == 4 (w4a16_asym): unsigned 4-bit codes, f16 scale and u8 zero per 128 of K.
 * Bits == 5 (w5a16):      4-bit low codes + fifth-bit hi plane [N/16][K/2] u32, f16 scale and
 *                         u8 zero (0..31) per 128 of K.
 *
 * The 4-bit row's activation may be bf16 (LinearQ's w4 and G4Linear's a4 at decode heights): the LDS
 * stage narrows it, once a block, with the cast kernel's rounding (gen_encoder_bf16.hip).
 *
 * Preserves the exact block-cooperative LDS A stage, pinned barriers, runtime trip counts,
 * per-bit dequant loops, and 128-VGPR ceiling npw==4 && mb>1 refusal.
 */

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#include "r3d.h"
#include "r3d_common.h"
#include "r3d_launch.h"
#include "r3d_codecs.h"
#include "rad_planes.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>

namespace {

constexpr int kMaxM   = 64;    // the band's upper bound
constexpr int kGroup  = 128;   // K per (scale, zero)
constexpr int kStep   = 16;    // k a wmma step (a B fragment) covers
constexpr int kWave32 = 32;
constexpr int kAPitch = 68;    // dwords per staged A row (128 + 8 f16, the m16 pitch)

#define R3D_WA16_F16(w) __builtin_bit_cast(_Float16, (uint16_t)((w) & 0xffffu)), \
                        __builtin_bit_cast(_Float16, (uint16_t)((w) >> 16))

__device__ __forceinline__ v16half dequant4(unsigned w0, unsigned w1, int z)
{
    const int c0  = (int)(w0        & 0xFu) - z, c1  = (int)((w0 >> 4)  & 0xFu) - z;
    const int c2  = (int)((w0 >> 8)  & 0xFu) - z, c3  = (int)((w0 >> 12) & 0xFu) - z;
    const int c4  = (int)((w0 >> 16) & 0xFu) - z, c5  = (int)((w0 >> 20) & 0xFu) - z;
    const int c6  = (int)((w0 >> 24) & 0xFu) - z, c7  = (int)((w0 >> 28) & 0xFu) - z;
    const int c8  = (int)(w1        & 0xFu) - z, c9  = (int)((w1 >> 4)  & 0xFu) - z;
    const int c10 = (int)((w1 >> 8)  & 0xFu) - z, c11 = (int)((w1 >> 12) & 0xFu) - z;
    const int c12 = (int)((w1 >> 16) & 0xFu) - z, c13 = (int)((w1 >> 20) & 0xFu) - z;
    const int c14 = (int)((w1 >> 24) & 0xFu) - z, c15 = (int)((w1 >> 28) & 0xFu) - z;
    return v16half{ __float2half((float)c0),  __float2half((float)c1),
                    __float2half((float)c2),  __float2half((float)c3),
                    __float2half((float)c4),  __float2half((float)c5),
                    __float2half((float)c6),  __float2half((float)c7),
                    __float2half((float)c8),  __float2half((float)c9),
                    __float2half((float)c10), __float2half((float)c11),
                    __float2half((float)c12), __float2half((float)c13),
                    __float2half((float)c14), __float2half((float)c15) };
}

__device__ __forceinline__ v16half dequant5(unsigned w0, unsigned w1, unsigned hb0,
                                            unsigned hb1, int z)
{
    const unsigned h0 = hb0 & 0xFFu, h1 = hb1 & 0xFFu;
    const int c0  = (int)((w0 & 0xFu)         | (((h0 >> 0) & 1u) << 4)) - z;
    const int c1  = (int)(((w0 >> 4) & 0xFu)  | (((h0 >> 2) & 1u) << 4)) - z;
    const int c2  = (int)(((w0 >> 8) & 0xFu)  | (((h0 >> 4) & 1u) << 4)) - z;
    const int c3  = (int)(((w0 >> 12) & 0xFu) | (((h0 >> 6) & 1u) << 4)) - z;
    const int c4  = (int)(((w0 >> 16) & 0xFu) | (((h1 >> 0) & 1u) << 4)) - z;
    const int c5  = (int)(((w0 >> 20) & 0xFu) | (((h1 >> 2) & 1u) << 4)) - z;
    const int c6  = (int)(((w0 >> 24) & 0xFu) | (((h1 >> 4) & 1u) << 4)) - z;
    const int c7  = (int)(((w0 >> 28) & 0xFu) | (((h1 >> 6) & 1u) << 4)) - z;
    const int c8  = (int)((w1 & 0xFu)         | (((h0 >> 1) & 1u) << 4)) - z;
    const int c9  = (int)(((w1 >> 4) & 0xFu)  | (((h0 >> 3) & 1u) << 4)) - z;
    const int c10 = (int)(((w1 >> 8) & 0xFu)  | (((h0 >> 5) & 1u) << 4)) - z;
    const int c11 = (int)(((w1 >> 12) & 0xFu) | (((h0 >> 7) & 1u) << 4)) - z;
    const int c12 = (int)(((w1 >> 16) & 0xFu) | (((h1 >> 1) & 1u) << 4)) - z;
    const int c13 = (int)(((w1 >> 20) & 0xFu) | (((h1 >> 3) & 1u) << 4)) - z;
    const int c14 = (int)(((w1 >> 24) & 0xFu) | (((h1 >> 5) & 1u) << 4)) - z;
    const int c15 = (int)(((w1 >> 28) & 0xFu) | (((h1 >> 7) & 1u) << 4)) - z;
    return v16half{ __float2half((float)c0),  __float2half((float)c1),
                    __float2half((float)c2),  __float2half((float)c3),
                    __float2half((float)c4),  __float2half((float)c5),
                    __float2half((float)c6),  __float2half((float)c7),
                    __float2half((float)c8),  __float2half((float)c9),
                    __float2half((float)c10), __float2half((float)c11),
                    __float2half((float)c12), __float2half((float)c13),
                    __float2half((float)c14), __float2half((float)c15) };
}

/* Four dwords of bf16 pairs as f16 pairs, rounded to nearest even, subnormals kept. */
__device__ __forceinline__ r3d_u32x4 narrow_bf16x8(r3d_u32x4 v)
{
    const auto two = [](uint32_t w) {
        const _Float16 lo = (_Float16)__builtin_bit_cast(float, w << 16);
        const _Float16 hi = (_Float16)__builtin_bit_cast(float, w & 0xffff0000u);
        return (uint32_t)__builtin_bit_cast(uint16_t, lo) |
               ((uint32_t)__builtin_bit_cast(uint16_t, hi) << 16);
    };
    return r3d_u32x4{ two(v.x), two(v.y), two(v.z), two(v.w) };
}

#define R3D_BARRIER() do { __syncthreads(); asm volatile("" ::: "memory"); } while (0)

template <int Bits, int MT, int NPW, bool NT, bool BF>
__global__ __launch_bounds__(1024, 1) void r3d_wa16_m64_kernel(
    const unsigned short* __restrict__ A, const unsigned char* __restrict__ Wq,
    const unsigned char* __restrict__ Bsz, size_t off_scale, size_t off_zero, size_t off_hi,
    __hip_bfloat16* __restrict__ C, float* __restrict__ Scr,
    int M, int K, int N, int a_ld, int y_ld, int WV, int SK, int MTb)
{
    __shared__ uint32_t s_a[16 * kAPitch];

    const int tid = threadIdx.x, wave = tid / kWave32, lane = tid % kWave32;
    const int col_local = wave;
    const int ksplit = blockIdx.y % SK;
    const int nt0 = (blockIdx.x * WV + col_local) * NPW;
    const int mt0 = (blockIdx.y / SK) * MT;
    const int Ks = K / SK;
    const int steps = Ks / kStep;
    const int kbase = ksplit * Ks;
    const int G = K / kGroup;

    v8float acc[NPW][MT];
#pragma unroll
    for (int j = 0; j < NPW; j++)
#pragma unroll
        for (int i = 0; i < MT; i++) acc[j][i] = (v8float)(0.f);

    /* Every wave participates in the K loop and its workgroup barriers; out-of-range
     * column tiles clamp to ntlast and are suppressed at the store. */
    {
        const int ntlast = N / 16 - 1;
        const unsigned char* pw[NPW];
        const unsigned short* ps[NPW];
        const unsigned char* pz[NPW];
        size_t hibase[NPW];
#pragma unroll
        for (int j = 0; j < NPW; j++) {
            const int t = (nt0 + j) < ntlast ? (nt0 + j) : ntlast;
            const size_t row = (size_t)t * 16 + (lane & 15);
            pw[j] = Wq + row * (K / 2) + kbase / 2;
            ps[j] = (const unsigned short*)(Bsz + off_scale) + row * G;
            pz[j] = (Bsz + off_zero) + row * G;
            if constexpr (Bits == 5)
                hibase[j] = (size_t)t * (K / 2) * 4;
        }

        const int spg = kGroup / kStep;
        const int spg_rt = (K % kGroup) + kGroup / kStep;
        const int ngroups = steps / spg;

        for (int i = 0; i < MT; i++) {
            const int mrow_base = (mt0 + i) * 16;
            for (int g = 0; g < ngroups; g++) {
                const int kslab = kbase + g * kGroup;
                const int nu = (K % kGroup) + kGroup / 8;
                const int nunits = 16 * nu;
                const int nwaves = (int)blockDim.x / kWave32;
                const int nstride = (int)blockDim.x;
                const int niter = (nunits + nstride - 1) / nstride;
#pragma unroll 1
                for (int w = 0; w < nwaves; w++) {
                    const int wtid = w * kWave32 + lane;
#pragma unroll 1
                    for (int k = 0; k < niter; k++) {
                        const int ui = wtid + k * nstride;
                        const bool active = Bits == 5 ? (ui < nunits && (w * kWave32) <= tid)
                                                      : (ui < nunits);
                        if (active) {
                            const int row = ui / nu, c = (ui % nu) * 8;
                            const int mrow = mrow_base + row;
                            const int mr = mrow < M ? mrow : M - 1;
                            const unsigned short* src = A + (size_t)(mr * a_ld + kslab + c);
                            uint32_t* dst = s_a + (size_t)row * kAPitch + c / 2;
                            const r3d_u32x4 v = *(const r3d_u32x4*)src;
                            if constexpr (BF) *(r3d_u32x4*)dst = narrow_bf16x8(v);
                            else              *(r3d_u32x4*)dst = v;
                        }
                    }
                }
                R3D_BARRIER();

                float sc[NPW];
                int z[NPW];
                const int g_abs = kbase / kGroup + g;
#pragma unroll
                for (int j = 0; j < NPW; j++) {
                    sc[j] = f16_to_f32((uint16_t)ps[j][(size_t)g_abs]);
                    z[j] = (int)pz[j][(size_t)g_abs];
                }

                v8float g_acc[NPW];
                if constexpr (Bits == 4) {
                    for (int s = 0; s < spg_rt; s++) {
                        const int u = g * spg + s;
                        unsigned long long wb[NPW];
#pragma unroll
                        for (int j = 0; j < NPW; j++) {
                            wb[j] = NT ? __builtin_nontemporal_load((const unsigned long long*)(pw[j] + 8 * u))
                                       : *(const unsigned long long*)(pw[j] + 8 * u);
                        }
#pragma unroll
                        for (int j = 0; j < NPW; j++) {
                            const v16half bfrag =
                                dequant4((unsigned)wb[j], (unsigned)(wb[j] >> 32), z[j]);
                            const uint32_t* ap = s_a + (size_t)(lane & 15) * kAPitch + s * 8;
                            const r3d_u32x4 a0 = *(const r3d_u32x4*)ap;
                            const r3d_u32x4 a1 = *(const r3d_u32x4*)(ap + 4);
                            const v16half afrag = v16half{ R3D_WA16_F16(a0.x), R3D_WA16_F16(a0.y),
                                                           R3D_WA16_F16(a0.z), R3D_WA16_F16(a0.w),
                                                           R3D_WA16_F16(a1.x), R3D_WA16_F16(a1.y),
                                                           R3D_WA16_F16(a1.z), R3D_WA16_F16(a1.w) };
                            g_acc[j] = s == 0 ? wmma_f16(afrag, bfrag, (v8float)(0.f))
                                              : wmma_f16(afrag, bfrag, g_acc[j]);
                        }
                    }
                } else {
                    const int kb0 = kbase / (kGroup / 2) + 2 * g;
#pragma unroll
                    for (int j = 0; j < NPW; j++) g_acc[j] = (v8float)(0.f);
                    for (int b2 = 0; b2 < 2; b2++) {
                        for (int j = 0; j < NPW; j++) {
                            const unsigned char* p0 = (const unsigned char*)(Bsz + off_hi)
                                + hibase[j]
                                + (size_t)(kb0 + b2) * kWave32 * 4 + (lane & 15) * 4;
                            const unsigned char* p1 = p0 + 16 * 4;
                            for (int sb = 0; sb < 4; sb++) {
                                const int s = 4 * b2 + sb;
                                const int u = g * spg + s;
                                const unsigned long long wbj =
                                    NT ? __builtin_nontemporal_load((const unsigned long long*)(pw[j] + 8 * u))
                                       : *(const unsigned long long*)(pw[j] + 8 * u);
                                const unsigned hb0 = (unsigned)*(p0 + sb);
                                const unsigned hb1 = (unsigned)*(p1 + sb);
                                const v16half bfrag =
                                    dequant5((unsigned)wbj, (unsigned)(wbj >> 32), hb0, hb1, z[j]);
                                const uint32_t* ap = s_a + (size_t)(lane & 15) * kAPitch + s * 8;
                                const r3d_u32x4 a0 = *(const r3d_u32x4*)ap;
                                const r3d_u32x4 a1 = *(const r3d_u32x4*)(ap + 4);
                                const v16half afrag = v16half{ R3D_WA16_F16(a0.x), R3D_WA16_F16(a0.y),
                                                               R3D_WA16_F16(a0.z), R3D_WA16_F16(a0.w),
                                                               R3D_WA16_F16(a1.x), R3D_WA16_F16(a1.y),
                                                               R3D_WA16_F16(a1.z), R3D_WA16_F16(a1.w) };
                                g_acc[j] = wmma_f16(afrag, bfrag, g_acc[j]);
                            }
                        }
                    }
                }
                for (int j = 0; j < NPW; j++)
                    for (int e = 0; e < kWave32 / 4; e++)
                        acc[j][i][e] = fmaf(g_acc[j][e], sc[j], acc[j][i][e]);
                R3D_BARRIER();
            }
        }
    }

    const int ncols = WV * NPW;
    for (int i = 0; i < MT; i++) {
        const int m0 = (mt0 + i) * 16;
        for (int j = 0; j < NPW; j++) {
            const int n0 = (nt0 + j) * 16;
            const int col_g = blockIdx.x * ncols + (col_local * NPW + j);
            for (int e = 0; e < kWave32 / 4; e++) {
                const int m = m0 + 2 * e + (lane >> 4);
                const int n = n0 + (lane & 15);
                if (SK == 1) {
                    if (m < M && n < N)
                        ((uint16_t*)C)[(size_t)m * y_ld + n] = f32_to_bf16(acc[j][i][e]);
                } else {
                    if (col_g < N / 16 && mt0 + i < MTb) {
                        const size_t o =
                            (((size_t)col_g * SK + ksplit) * MTb + (mt0 + i)) * 256 + (e * kWave32 + lane);
                        Scr[o] = acc[j][i][e];
                    }
                }
            }
        }
    }
}
#undef R3D_WA16_F16

__global__ void r3d_wa16_split_reduce(const float* __restrict__ Scr,
                                      __hip_bfloat16* __restrict__ C,
                                      int M, int N, int y_ld, int SK, int MTb, int ntiles)
{
    const int total = ntiles * MTb * 256;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += gridDim.x * blockDim.x) {
        const int tile = idx / 256, off = idx % 256;
        const int i = tile % MTb, col_g = tile / MTb;
        float v = 0.f;
        for (int s = 0; s < SK; s++)
            v += Scr[(((size_t)col_g * SK + s) * MTb + i) * 256 + off];
        const int l = off & 31, e = off >> 5;
        const int m = i * 16 + 2 * e + (l >> 4), n = col_g * 16 + (l & 15);
        if (m < M && n < N) ((uint16_t*)C)[(size_t)m * y_ld + n] = f32_to_bf16(v);
    }
}

struct Wa16Scratch { float* ptr = nullptr; size_t bytes = 0; };
static std::mutex s_scratch_mu;
static std::map<std::pair<int, hipStream_t>, Wa16Scratch> s_scratch_pools;

template <int Bits>
int launch_wa16_m64(long a, long wq, long bsz, size_t off_scale, size_t off_zero, size_t off_hi,
                    long y, int M, int N, int K, int a_ld, int y_ld,
                    int wv, int sk, int mb, int npw, int nt, int acc, long stream,
                    void* scratch_buf = nullptr, size_t scratch_bytes = 0, bool bf = false)
{
    if (!a || !wq || !bsz || !y) return -1;
    if (M < 1 || M > kMaxM) return -2;
    if (N < 16 || N % 16) return -2;
    if (K < kGroup || K % kGroup) return -2;
    if (wv <= 0) wv = 8;
    if (sk <= 0) sk = 1;
    if (mb <= 0) mb = 1;
    if (npw <= 0) npw = 1;
    if constexpr (Bits == 4) {
        if (acc < 0) acc = 0;
        if (acc > 1) return -2;
        if (acc == 1) return -2;
    } else {
        (void)acc;
    }
    if (wv > 32 || sk > 32) return -2;
    if (mb < 1 || mb > 4) return -2;
    if (npw != 1 && npw != 4) return -2;
    if (K % (sk * kGroup)) return -2;
    if (npw == 4 && mb > 1) return -2;

    const int ntiles = N / 16, mtiles = (M + 15) / 16;
    const int ncols = wv * npw;
    const dim3 grid((ntiles + ncols - 1) / ncols, ((mtiles + mb - 1) / mb) * sk),
               block(wv * kWave32);

    float* scr = nullptr;
    std::unique_lock<std::mutex> scratch_lk(s_scratch_mu, std::defer_lock);
    if (sk > 1) {
        const size_t bytes = (size_t)ntiles * (size_t)sk * (size_t)mtiles * 256 * sizeof(float);
        if (scratch_buf && scratch_bytes >= bytes) {
            scr = (float*)scratch_buf;
        } else {
            scratch_lk.lock();
            int dev = 0;
            (void)hipGetDevice(&dev);
            auto& entry = s_scratch_pools[std::make_pair(dev, (hipStream_t)stream)];
            if (bytes > entry.bytes) {
                if (entry.ptr) {
                    (void)hipStreamSynchronize((hipStream_t)stream);
                    (void)hipFree(entry.ptr);
                    entry.ptr = nullptr;
                    entry.bytes = 0;
                }
                if (hipMalloc(&entry.ptr, bytes) != hipSuccess) {
                    entry.ptr = nullptr;
                    entry.bytes = 0;
                    return -4;
                }
                entry.bytes = bytes;
            }
            scr = entry.ptr;
        }
    }

#define R3D_WAL(MT, NP, TT)                                                                     \
    do { if constexpr (Bits == 4) { if (bf) { R3D_WAL_BF(MT, NP, TT, true); break; } }          \
         R3D_WAL_BF(MT, NP, TT, false); } while (0)
#define R3D_WAL_BF(MT, NP, TT, BF)                                                              \
    R3D_KLAUNCH_S(R3D_KNAME((r3d_wa16_m64_kernel<Bits, MT, NP, TT, BF>)), grid, block, 0,       \
                  (hipStream_t)stream, (const unsigned short*)a, (const unsigned char*)wq,      \
                  (const unsigned char*)bsz, off_scale, off_zero, off_hi, (__hip_bfloat16*)y,   \
                  scr, M, K, N, a_ld, y_ld, wv, sk, mtiles)
#define R3D_WAL_MB(NP, TT)                                                                      \
    do { switch (mb) {                                                                          \
        case 1:  R3D_WAL(1, NP, TT); break;                                                     \
        case 2:  R3D_WAL(2, NP, TT); break;                                                     \
        case 3:  R3D_WAL(3, NP, TT); break;                                                     \
        default: R3D_WAL(4, NP, TT); break; } } while (0)
    if (npw == 1) { if (nt) R3D_WAL_MB(1, true); else R3D_WAL_MB(1, false); }
    else          { if (nt) R3D_WAL_MB(4, true); else R3D_WAL_MB(4, false); }
#undef R3D_WAL_MB
#undef R3D_WAL
#undef R3D_WAL_BF
    if (hipGetLastError() != hipSuccess) return -4;

    if (sk > 1) {
        const int total = ntiles * mtiles * 256;
        const int rblock = 256;
        const int rgrid = (total + rblock - 1) / rblock;
        R3D_KLAUNCH_S(R3D_KNAME((r3d_wa16_split_reduce)), dim3(rgrid), rblock, 0,
                      (hipStream_t)stream, scr, (__hip_bfloat16*)y, M, N, y_ld, sk, mtiles, ntiles);
    }
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

enum { Q_A = 0, Q_ASCALE, Q_B, Q_BSCALE, Q_Y, Q_ASUM, Q_BREF };

template <int Bits>
int rad_gemm_nt_q_wa16_m64_impl(const RadArgs* a, RadStream s)
{
    if (!a) return R3D_NO(RAD_E_INVAL);
    const char* dt = r3d_gets(a, "dtype");
    const char* want_dt = Bits == 4 ? "w4a16_asym" : "w5a16";
    if (!dt || std::strcmp(dt, want_dt) != 0) return R3D_NO(RAD_E_DTYPE);

    const RadTensor* A  = r3d_opt(a, Q_A);
    const RadTensor* AS = r3d_opt(a, Q_ASCALE);
    const RadTensor* B  = r3d_opt(a, Q_B);
    const RadTensor* BS = r3d_opt(a, Q_BSCALE);
    const RadTensor* Y  = r3d_opt(a, Q_Y);
    const RadTensor* AU = r3d_opt(a, Q_ASUM);
    const RadTensor* BR = r3d_opt(a, Q_BREF);
    if (!r3d_p(A) || !r3d_p(B) || !r3d_p(BS) || !r3d_p(Y)) return R3D_NO(RAD_E_INVAL);
    if (r3d_has(AS) || r3d_has(AU) || r3d_has(BR)) return R3D_NO(RAD_E_DTYPE);
    const bool bf = Bits == 4 && r3d_is_bf16(A);
    if (!r3d_is_f16(A) && !bf) return R3D_NO(RAD_E_DTYPE);
    if (B->dtype != RAD_U4) return R3D_NO(RAD_E_DTYPE);
    if (!r3d_is_bf16(Y)) return R3D_NO(RAD_E_DTYPE);

    const long long N = r3d_geti_or(a, "N", 0), K = r3d_geti_or(a, "K", 0);
    if (N < 1 || K < 1) return R3D_NO(RAD_E_SHAPE);
    if (N % 16) return R3D_NO(RAD_E_SHAPE);
    if (K % kGroup) return R3D_NO(RAD_E_SHAPE);

    const long long ynel = r3d_numel(Y);
    if (ynel % N) return R3D_NO(RAD_E_SHAPE);
    const long long M = ynel / N;
    if (M < 1 || M > kMaxM) return R3D_NO(RAD_E_SHAPE);

    if (r3d_numel(A) < M * K) return R3D_NO(RAD_E_SHAPE);
    if constexpr (Bits == 4) {
        if (r3d_numel(B) < (N * K) / 2) return R3D_NO(RAD_E_SHAPE);
    } else {
        if (r3d_numel(B) < N * K) return R3D_NO(RAD_E_SHAPE);
    }

    const RadPlanesEntry* es = nullptr, *ez = nullptr, *eh = nullptr;
    const uint8_t* sc_b = (const uint8_t*)rad_planes_find(r3d_p(BS), "scale", &es);
    const uint8_t* z_b  = (const uint8_t*)rad_planes_find(r3d_p(BS), "zero", &ez);
    const uint8_t* h_b  = nullptr;
    if constexpr (Bits == 5) {
        h_b = (const uint8_t*)rad_planes_find(r3d_p(BS), "hi", &eh);
        if (!sc_b || !z_b || !h_b || es->dtype != RAD_F16 || ez->dtype != RAD_U8 ||
            eh->dtype != RAD_U32)
            return R3D_NO(RAD_E_DTYPE);
        if (es->rows < N || ez->rows < N || es->cols < K / kGroup || ez->cols < K / kGroup)
            return R3D_NO(RAD_E_SHAPE);
        if (eh->rows < N / 16) return R3D_NO(RAD_E_SHAPE);
    } else {
        if (!sc_b || !z_b || es->dtype != RAD_F16 || ez->dtype != RAD_U8)
            return R3D_NO(RAD_E_DTYPE);
        if (es->rows < N || ez->rows < N) return R3D_NO(RAD_E_SHAPE);
    }

    const long long ap = r3d_row_pitch(A);
    if (ap < K) return R3D_NO(RAD_E_STRIDE);
    if (!r3d_contig(B)) return R3D_NO(RAD_E_STRIDE);
    long long yrows = 0;
    const long long yp = r3d_rows_pitch(Y, N, &yrows);
    if (yp < N || yrows < M) return R3D_NO(RAD_E_STRIDE);
    if (!r3d_aligned(r3d_p(A), 16) || !r3d_aligned(r3d_p(B), 8)) return R3D_NO(RAD_E_ALIGN);
    if constexpr (Bits == 5) {
        if (!r3d_aligned(h_b, 4)) return R3D_NO(RAD_E_ALIGN);
    }

    const int wv  = (int)r3d_geti_or(a, "wv", 8);
    const int sk  = (int)r3d_geti_or(a, "sk", 1);
    const int mb  = (int)r3d_geti_or(a, "mb", 1);
    const int npw = (int)r3d_geti_or(a, "npw", 1);
    const int nt  = (int)r3d_geti_or(a, "nt", 1);
    const int acc = Bits == 4 ? (int)r3d_geti_or(a, "acc", 0) : 0;

    const size_t off_s = (size_t)(sc_b - (const uint8_t*)r3d_p(BS));
    const size_t off_z = (size_t)(z_b - (const uint8_t*)r3d_p(BS));
    const size_t off_h = Bits == 5 ? (size_t)(h_b - (const uint8_t*)r3d_p(BS)) : 0;

    const int e = launch_wa16_m64<Bits>(r3d_addr(A), r3d_addr(B), r3d_addr(BS),
                                        off_s, off_z, off_h,
                                        r3d_addr(Y), (int)M, (int)N, (int)K, (int)ap, (int)yp,
                                        wv, sk, mb, npw, nt, acc, (long)(uintptr_t)s,
                                        a->scratch, (size_t)(a->scratch_bytes > 0 ? a->scratch_bytes : 0), bf);
    if (e == 0) return RAD_OK;
    return R3D_NO(e == -1 ? RAD_E_INVAL : e == -2 ? RAD_E_SHAPE : RAD_E_DEVICE);
}

template <int Bits>
int layout_gemm_nt_q_wa16_impl(const RadParam* p, int n_p, int operand,
                               const RadEncoding* enc, const int* sel,
                               const RadTensor* pl, int n, RadLayout* out)
{
    if (n < 2 || operand != Q_BSCALE) return RAD_E_UNSUPPORTED;
    const char* d = r3d_pgets(p, n_p, "dtype");
    const char* want_dt = Bits == 4 ? "w4a16_asym" : "w5a16";
    if (!d || std::strcmp(d, want_dt) != 0) return RAD_E_DTYPE;
    const long long group = r3d_pgeti_or(p, n_p, "group", kGroup);
    if (group <= 0) return RAD_E_DTYPE;
    if (!enc || !rad_enc_is(enc, "affine")) return RAD_E_DTYPE;
    if (enc->transform[0] && std::strncmp(enc->transform, "givens", RAD_ENC_STR) != 0)
        return RAD_E_DTYPE;
    if (enc->n_planes < 3) return RAD_E_DTYPE;
    constexpr int kWantN = Bits == 4 ? 2 : 3;
    if (n != kWantN) return RAD_E_DTYPE;
    const char* want[3] = { "scale", "zero", "hi" };
    for (int i = 0; i < kWantN; ++i) {
        if (sel[i] < 0 || sel[i] >= enc->n_planes) return RAD_E_DTYPE;
        if (std::strncmp(enc->plane[sel[i]].role, want[i], RAD_ENC_STR) != 0)
            return RAD_E_DTYPE;
    }
    int codes = -1;
    for (int i = 0; i < enc->n_planes; ++i)
        if (std::strncmp(enc->plane[i].role, "codes", RAD_ENC_STR) == 0) { codes = i; break; }
    if (codes < 0 || enc->plane[codes].dtype != RAD_U4 ||
        enc->plane[codes].block[0] != 1 || enc->plane[codes].block[1] != 1)
        return RAD_E_DTYPE;
    for (int i = 0; i < kWantN; ++i) {
        const RadEncPlane* q = &enc->plane[sel[i]];
        if (q->kind != RAD_PLANE_TILED) return RAD_E_DTYPE;
        if (i < 2 && (q->block[0] != 1 || q->block[1] != group)) return RAD_E_DTYPE;
        if (i == 0 && q->dtype != RAD_F16) return RAD_E_DTYPE;
        if (i == 1 && q->dtype != RAD_U8) return RAD_E_DTYPE;
        if (i == 2 && q->dtype != RAD_U32) return RAD_E_DTYPE;
    }
    if constexpr (Bits == 5) {
        const long long N = r3d_pgeti_or(p, n_p, "N", 0), K = r3d_pgeti_or(p, n_p, "K", 0);
        if (N > 0 && K > 0) {
            const RadTensor* h = &pl[sel[2]];
            if (h->rank < 2 || h->shape[0] < N / 16 || h->shape[1] < K / 2)
                return RAD_E_SHAPE;
        }
    }
    return rad_planes_layout(enc, sel, pl, n, out);
}

}  // namespace

extern "C" int64_t r3d_scratch_gemm_nt_q_wa16_m64(const RadArgs* a)
{
    if (!a) return 0;
    const long long N = rad_param_getdim(a->p, a->n_p, "N", 0);
    const long long M = rad_param_getdim(a->p, a->n_p, "M", kMaxM);
    const long long K = rad_param_getdim(a->p, a->n_p, "K", 0);
    if (N < 16 || M < 1) return 0;
    /* Sized for the widest legal split (tGemmM64 explores sk up to 32), because rad-tune and
     * declare call scratch() once before sweeping sk candidates. */
    const long long max_sk = K >= kGroup ? std::min<long long>(32, K / kGroup) : 32;
    if (max_sk <= 1) return 0;
    const long long ntiles = N / 16;
    const long long mtiles = (std::min<long long>(M, kMaxM) + 15) / 16;
    return ntiles * max_sk * mtiles * 256 * (int64_t)sizeof(float);
}

extern "C" int r3d_gemm_nt_q_w4a16_m64(long a, long wq, long bsz, size_t off_scale,
                                       size_t off_zero, long y, int M, int N, int K,
                                       int a_ld, int y_ld,
                                       int wv, int sk, int mb, int npw, int nt, int acc,
                                       long stream)
{
    return launch_wa16_m64<4>(a, wq, bsz, off_scale, off_zero, 0, y, M, N, K, a_ld, y_ld,
                              wv, sk, mb, npw, nt, acc, stream);
}

extern "C" int r3d_rad_gemm_nt_q_w4a16_m64(const RadArgs* a, RadStream s)
{
    return rad_gemm_nt_q_wa16_m64_impl<4>(a, s);
}

extern "C" int r3d_layout_gemm_nt_q_w4a16(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel,
                                          const RadTensor* pl, int n, RadLayout* out)
{
    return layout_gemm_nt_q_wa16_impl<4>(p, n_p, operand, enc, sel, pl, n, out);
}

extern "C" int r3d_relayout_gemm_nt_q_w4a16(const RadParam* p, int n_p, int operand,
                                            const RadEncoding* enc, const int* sel,
                                            const RadTensor* pl, int n, void* dst,
                                            int64_t dst_bytes)
{
    (void)p; (void)n_p;
    if (operand != Q_BSCALE) return RAD_E_UNSUPPORTED;
    return rad_planes_relayout(enc, sel, pl, n, dst, dst_bytes);
}

extern "C" int r3d_gemm_nt_q_w5a16_m64(long a, long wq, long bsz, size_t off_scale,
                                       size_t off_zero, size_t off_hi, long y, int M, int N,
                                       int K, int a_ld, int y_ld,
                                       int wv, int sk, int mb, int npw, int nt,
                                       long stream)
{
    return launch_wa16_m64<5>(a, wq, bsz, off_scale, off_zero, off_hi, y, M, N, K, a_ld, y_ld,
                              wv, sk, mb, npw, nt, 0, stream);
}

extern "C" int r3d_rad_gemm_nt_q_w5a16_m64(const RadArgs* a, RadStream s)
{
    return rad_gemm_nt_q_wa16_m64_impl<5>(a, s);
}

extern "C" int r3d_layout_gemm_nt_q_w5a16(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel,
                                          const RadTensor* pl, int n, RadLayout* out)
{
    return layout_gemm_nt_q_wa16_impl<5>(p, n_p, operand, enc, sel, pl, n, out);
}

extern "C" int r3d_relayout_gemm_nt_q_w5a16(const RadParam* p, int n_p, int operand,
                                            const RadEncoding* enc, const int* sel,
                                            const RadTensor* pl, int n, void* dst,
                                            int64_t dst_bytes)
{
    (void)p; (void)n_p;
    if (operand != Q_BSCALE) return RAD_E_UNSUPPORTED;
    return rad_planes_relayout(enc, sel, pl, n, dst, dst_bytes);
}
