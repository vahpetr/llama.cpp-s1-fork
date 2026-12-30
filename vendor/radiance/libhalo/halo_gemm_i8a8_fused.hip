/* halo_gemm_i8a8_fused.hip - fused int8 GEMM epilogues on gfx1151:
 *   - gemm_i8a8_quant_fp8     (gemm_nt_q_quant_fp8):     i8x8 GEMM + per-32 E4M3 quantisation
 *   - gemm_i8a8_relu2_had_i8g (gemm_nt_q_relu2_had_i8g): i8x8 GEMM + clamped relu^2 + FWHT-128 + i8g
 *
 * Both rows use zero global scratch and zero atomic counters across the entire M = 1..64 band:
 *   - Fast GEMV path (M <= 8, 16B-aligned A, fits 64 KiB LDS): same 2-stage-prefetched sudot4
 *     fragment-order weight stream as halo_gemm_i8v_body (~200-217 GB/s cold DRAM on Strix Halo),
 *     with even TPB >= 2 (32+ cols/block) for quant_fp8 and TPB == 8 (exact 128 cols/block) for
 *     relu2_had_i8g so each workgroup finishes its epilogue directly in LDS + registers.
 *   - WMMA path (M = 9..64 or GEMV fallback): 16x16x16 iu8 WMMA tile (same fragment-order weight
 *     layout) with wpb even >= 2 for quant_fp8 and wpb == 8 (128 cols/block) for relu2_had_i8g.
 */

#include "halo.h"
#include "halo_args.h"
#include "halo_chain.h"
#include "halo_common.h"
#include "halo_emit.h"
#include "halo_fwht.h"
#include "halo_launch.h"
#include "halo_q8.h"
#include "halo_wmma.h"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int kWave = 32;
constexpr int kBlock = 128;
constexpr int kI8vMaxM = 8;
constexpr int kI8vMaxLds = 65536;
constexpr int kI8vD = 2;
constexpr int kI8vWaves = 320;

typedef int v4i_ __attribute__((ext_vector_type(4)));
typedef int v8i_ __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int i8f_dot4(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

__device__ __forceinline__ float i8f_ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    const uint32_t raw_b = __float_as_uint(raw);
    const uint32_t bits = raw_b < 0x7f000000u ? raw_b : 0x7f000000u;
    return __uint_as_float((bits + 0x7fffffu) & 0x7f800000u);
}

__device__ __forceinline__ float i8f_ue8m0_inv(float sc) {
    const uint32_t sb = __float_as_uint(sc);
    return __uint_as_float(sb == 0x7f000000u ? 0x00400000u : (0x7f000000u - sb));
}

__device__ __forceinline__ float i8f_wave_max(float v) {
    v = fmaxf(v, halo_xor_lane<16>(v));
    v = fmaxf(v, halo_xor_lane<8>(v));
    v = fmaxf(v, halo_xor_lane<4>(v));
    v = fmaxf(v, halo_xor_lane<2>(v));
    v = fmaxf(v, halo_xor_lane<1>(v));
    return v;
}

__device__ __forceinline__ float i8f_relu2c(float v_bf16, float limit, float inv_limit, int round) {
    const float vp = (v_bf16 <= 0.0f) ? 0.0f : v_bf16;
    const float x = inv_limit != 0.0f ? (vp * inv_limit) : (vp / limit);
    const float e = __builtin_amdgcn_exp2f(x * (-2.8853900817779268147f));
    const float big_t = (1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e);
    float t = limit * (x < 0.004f ? x : big_t);
    if (round) t = bf16w_hi(bf16_hi_rne_nan(t));
    return t * t;
}

static inline long long i8f_rows_pitch(const RadTensor* t, long long width, long long* m_out) {
    if (!t || t->rank < 1) return -1;
    if (t->rank == 1) {
        if (t->shape[0] != width || t->stride[0] != 1) return -1;
        *m_out = 1;
        return width;
    }
    long long trail = 1;
    for (int i = 1; i < (int)t->rank; ++i) {
        if (t->shape[i] != 1 && t->stride[i] != trail) {
            /* check inner-to-outer below */
        }
        trail *= t->shape[i];
    }
    if (trail != width) return -1;
    long long acc = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return -1;
        acc *= t->shape[i];
    }
    const long long ld = t->stride[0];
    if (ld < width) return -1;
    *m_out = t->shape[0];
    return ld;
}

/* ============================================================================
 * Fast GEMV path (M <= 8): 2-stage prefetched sudot4 + single-WG LDS epilogue
 * ============================================================================ */
enum EpilogueMode { EP_QUANT_FP8 = 0, EP_RELU2_HAD_I8G = 1 };

template <int MR, EpilogueMode EP>
__device__ __forceinline__ void i8v_fused_body(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        uint8_t* __restrict__ Q, float* __restrict__ Qs, uint16_t* __restrict__ Yb,
        int M, int K, int N, int a_ld, int sa_ld, int q_ld, int s_ld, int y_ld,
        int SK, int TPB, int ue8m0, float limit, float inv_limit, int round) {
    HALO_DYN_LDS(uint4, lds4);
    uint8_t* const xs = (uint8_t*)lds4;
    float* const red = (float*)(xs + (size_t)M * K);

    const int lane = threadIdx.x & (kWave - 1);
    const int wave = threadIdx.x >> 5;
    const int waves = TPB * SK;
    const int c = lane & 15;
    const int p = lane >> 4;
    const int tlocal = wave / SK;
    const int ks = wave % SK;
    const int tile = (int)blockIdx.x * TPB + tlocal;
    const bool live = tile < N / 16;
    const int ts = live ? tile : 0;

    const int Kb = K / SK;
    const int kbase = ks * Kb;
    const int ng = Kb / 128;
    const int nkb = K / 128;

    struct Slot { uint4 w[4]; float wsc, as[MR]; };
    const uint8_t* const wt = W + (size_t)ts * (K >> 6) * 1024 + c * 32 + p * 16;
    const uint16_t* const wst = Ws + (size_t)ts * nkb * 16 + c;
    const int rot = (ts % ng);
    auto gmap = [&](int g) __attribute__((always_inline)) {
        return g + rot < ng ? g + rot : g + rot - ng;
    };
    auto load = [&](Slot& s, int g) __attribute__((always_inline)) {
        const int k0 = kbase + gmap(g) * 128;
        const int gabs = k0 >> 7;
        const uint8_t* const ch = wt + (size_t)(k0 >> 6) * 1024;
        s.w[0] = halo_ldg((const uint4*)ch);
        s.w[1] = halo_ldg((const uint4*)(ch + 512));
        s.w[2] = halo_ldg((const uint4*)(ch + 1024));
        s.w[3] = halo_ldg((const uint4*)(ch + 1536));
        s.wsc = __uint_as_float((uint32_t)halo_ldg(wst + (size_t)gabs * 16) << 16);
#pragma unroll
        for (int m = 0; m < MR; ++m)
            s.as[m] = halo_ldg(Ascale + (size_t)(m < M ? m : M - 1) * sa_ld + gabs);
    };

    constexpr int STG = MR > 4 ? 16 : 8;
    const int total = M * (K / 16);
    const int per_row = K / 16;
    uint4 stg[STG];
#pragma unroll
    for (int j = 0; j < STG; ++j) {
        int i = (int)threadIdx.x + j * (int)blockDim.x;
        i = i < total ? i : total - 1;
        const int m = i / per_row;
        const int q = i - m * per_row;
        stg[j] = halo_ldg((const uint4*)(A + (size_t)m * a_ld + q * 16));
    }

    Slot r[kI8vD];
#pragma unroll
    for (int d = 0; d < kI8vD; ++d) load(r[d], d < ng ? d : ng - 1);

#pragma unroll
    for (int j = 0; j < STG; ++j) {
        int i = (int)threadIdx.x + j * (int)blockDim.x;
        i = i < total ? i : total - 1;
        lds4[i] = stg[j];
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

    float acc[MR];
    int part[MR];
#pragma unroll
    for (int m = 0; m < MR; ++m) { acc[m] = 0.0f; part[m] = 0; }

    for (int g0 = 0; g0 < ng; g0 += kI8vD) {
#pragma unroll
        for (int d = 0; d < kI8vD; ++d) {
            const int g = g0 + d;
            if (g < ng) {
                const int k0 = kbase + gmap(g) * 128;
#pragma unroll
                for (int m = 0; m < MR; ++m) {
                    const uint8_t* const xr = xs + (size_t)(m < M ? m : M - 1) * K + k0 + p * 32;
#pragma unroll
                    for (int c2 = 0; c2 < 2; ++c2) {
                        const uint4 a0 = *(const uint4*)(xr + c2 * 64);
                        const uint4 a1 = *(const uint4*)(xr + c2 * 64 + 16);
                        const uint4 lo = r[d].w[2 * c2];
                        const uint4 hi = r[d].w[2 * c2 + 1];
                        int t = part[m];
                        t = i8f_dot4((int)lo.x, (int)a0.x, t);
                        t = i8f_dot4((int)lo.y, (int)a0.y, t);
                        t = i8f_dot4((int)hi.x, (int)a0.z, t);
                        t = i8f_dot4((int)hi.y, (int)a0.w, t);
                        t = i8f_dot4((int)lo.z, (int)a1.x, t);
                        t = i8f_dot4((int)lo.w, (int)a1.y, t);
                        t = i8f_dot4((int)hi.z, (int)a1.z, t);
                        t = i8f_dot4((int)hi.w, (int)a1.w, t);
                        part[m] = t;
                    }
                }
#pragma unroll
                for (int m = 0; m < MR; ++m) {
                    const int sum = part[m] + __shfl_xor(part[m], 16, 32);
                    acc[m] = fmaf((float)sum, r[d].as[m] * r[d].wsc, acc[m]);
                    part[m] = 0;
                }
            }
            load(r[d], g + kI8vD < ng ? g + kI8vD : ng - 1);
        }
    }

    if (SK > 1) {
        if (p == 0) {
#pragma unroll
            for (int m = 0; m < MR; ++m) red[((size_t)wave * 16 + c) * MR + m] = acc[m];
        }
        __syncthreads();
        if (ks == 0) {
            for (int s2 = 1; s2 < SK; ++s2) {
#pragma unroll
                for (int m = 0; m < MR; ++m)
                    acc[m] += red[((size_t)(wave + s2) * 16 + c) * MR + m];
            }
        }
    }

    /* Wait until all waves finish reading xs/red before reusing lds4 for the epilogue buffer. */
    __syncthreads();
    float* const ep = (float*)lds4;
    const int blk_cols = TPB * 16;

    if (live && ks == 0 && p == 0) {
        const int n = tile * 16 + c;
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            if (m < M) {
                if constexpr (EP == EP_QUANT_FP8) {
                    const uint16_t b = (uint16_t)(bf16_hi_rne_nan(acc[m]) >> 16);
                    if (Yb) Yb[(size_t)m * y_ld + n] = b;
                    ep[(size_t)m * blk_cols + tlocal * 16 + c] = bf16_to_f32(b);
                } else {
                    const float v_bf = bf16w_hi(bf16_hi_rne_nan(acc[m]));
                    const float r2 = i8f_relu2c(v_bf, limit, inv_limit, round);
                    const uint16_t b = (uint16_t)(bf16_hi_rne_nan(r2) >> 16);
                    if (Yb) Yb[(size_t)m * y_ld + n] = b;
                    ep[(size_t)m * 128 + tlocal * 16 + c] = bf16_to_f32(b);
                }
            }
        }
    }
    __syncthreads();

    if constexpr (EP == EP_QUANT_FP8) {
        const int ng32 = TPB >> 1;
        const int total_g = M * ng32;
        for (int idx = wave; idx < total_g; idx += waves) {
            const int m = idx / ng32;
            const int g = idx - m * ng32;
            const int col0 = ((int)blockIdx.x * TPB + g * 2) * 16;
            if (col0 >= N) continue;
            const float v = ep[(size_t)m * blk_cols + g * 32 + lane];
            const float am = i8f_wave_max(fabsf(v));
            const float raw = am * (1.0f / 448.0f);
            const float sc = am > 0.0f ? (ue8m0 ? i8f_ue8m0_ceil(raw) : raw) : 1.0f;
            if (lane == 0) Qs[(size_t)m * s_ld + (col0 >> 5)] = sc;
            const float inv = ue8m0 ? i8f_ue8m0_inv(sc) : (1.0f / sc);
            Q[(size_t)m * q_ld + col0 + lane] = (uint8_t)q8_pack4<false>(v, 0.0f, 0.0f, 0.0f, inv);
        }
    } else {
        const int col0 = (int)blockIdx.x * 128;
        for (int m = wave; m < M; m += waves) {
            const float* const row = ep + (size_t)m * 128 + lane * 4;
            float v[4] = { row[0], row[1], row[2], row[3] };
            halo_fwht_wave<128>(v, lane);
            float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            am = i8f_wave_max(am);
            const float sc = am > 0.0f ? am * (1.0f / 127.0f) : 1.0f;
            if (lane == 0) Qs[(size_t)m * s_ld + (int)blockIdx.x] = sc;
            *(uint32_t*)(Q + (size_t)m * q_ld + col0 + lane * 4) =
                q8_pack4<true>(v[0], v[1], v[2], v[3], 1.0f / sc);
        }
    }
}

template <int MR, EpilogueMode EP, class CH>
__global__ __launch_bounds__(512) void i8v_fused_kernel(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        uint8_t* __restrict__ Q, float* __restrict__ Qs, uint16_t* __restrict__ Yb,
        int M, int K, int N, int a_ld, int sa_ld, int q_ld, int s_ld, int y_ld,
        int SK, int TPB, int ue8m0, float limit, float inv_limit, int round) {
    if constexpr (CH::on) halo_chain_wait();
    i8v_fused_body<MR, EP>(A, Ascale, W, Ws, Q, Qs, Yb, M, K, N, a_ld, sa_ld, q_ld, s_ld, y_ld,
                           SK, TPB, ue8m0, limit, inv_limit, round);
    if constexpr (CH::on) halo_chain_done();
}

/* ============================================================================
 * WMMA path (M = 1..64 general): iu8 16x16x16 WMMA + single-WG LDS epilogue
 *   EP_QUANT_FP8:     wpb = BW / SK is even >= 2 (each block owns wpb/2 groups of 32 cols)
 *   EP_RELU2_HAD_I8G: wpb = BW / SK == 8         (each block owns exact 128-col FWHT group)
 * ============================================================================ */
template <int MT, int BW, EpilogueMode EP>
__device__ __forceinline__ void i8_wmma_fused_body(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        uint8_t* __restrict__ Q, float* __restrict__ Qs, uint16_t* __restrict__ Yb,
        int M, int K, int N, int a_ld, int sa_ld, int q_ld, int s_ld, int y_ld,
        int SK, int ue8m0, float limit, float inv_limit, int round) {
    HALO_DYN_LDS(float, red);
    const int lane = threadIdx.x & (kWave - 1);
    const int wave = threadIdx.x >> 5;
    const int wpb = BW / SK;
    const int ctile = wave / SK;
    const int ks = wave % SK;
    const int slot = lane & 15;
    const int n = ((int)blockIdx.x * wpb + ctile) * 16 + slot;
    const bool nlive = n < N;
    const int ns = nlive ? n : 0;

    const int Kb = K / SK;
    const int kbase = ks * Kb;
    const int ngroups = Kb / 128;
    const int nkb = K / 128;
    const float wsc0 = nlive ? 1.0f : 0.0f;

    const uint8_t* Ap[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int m = (int)blockIdx.y * (MT * 16) + t * 16 + slot;
        const int mr = m < M ? m : M - 1;
        Ap[t] = A + (size_t)mr * a_ld + kbase;
    }

    v8f acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = (v8f)0.0f;

    v8i_ tmp[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) tmp[t] = (v8i_)0;

    /* Flip adjacent 128-K (2,048 B = 8-channel) groups per ((tile) ^ ks) parity so waves
     * spread across all 16 LPDDR5X channels when K % 256 == 0 while keeping activation L2
     * locality tight and zero modulo/branch overhead. */
    const int half128 = (ngroups & 1) == 0 ? (((ns >> 4) ^ ks) & 1) : 0;
    for (int g = 0; g < ngroups; ++g) {
        const int gp = g ^ half128;
        const int k0 = gp * 128;
        const int gabs = (kbase >> 7) + gp;
        uint4 lo2[4], hi2[4];
#pragma unroll
        for (int c2 = 0; c2 < 2; ++c2) {
            const int kabs = kbase + k0 + c2 * 64;
            const uint8_t* const ch =
                W + ((size_t)(ns >> 4) * (K >> 6) + (kabs >> 6)) * 1024 + slot * 32;
            lo2[2 * c2]     = *(const uint4*)ch;
            lo2[2 * c2 + 1] = *(const uint4*)(ch + 16);
            hi2[2 * c2]     = *(const uint4*)(ch + 16 * 32);
            hi2[2 * c2 + 1] = *(const uint4*)(ch + 16 * 32 + 16);
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            v4i_ bf;
            {
                const uint4 l = lo2[u >> 1];
                const uint4 h = hi2[u >> 1];
                bf[0] = (int)((u & 1) ? l.z : l.x);
                bf[1] = (int)((u & 1) ? l.w : l.y);
                bf[2] = (int)((u & 1) ? h.z : h.x);
                bf[3] = (int)((u & 1) ? h.w : h.y);
            }
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                v4i_ af;
                __builtin_memcpy(&af, Ap[t] + k0 + u * 16, 16);
                tmp[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, bf, tmp[t],
                                                                    false);
            }
        }
        const float wsc =
            wsc0 * __uint_as_float((uint32_t)Ws[((size_t)(ns >> 4) * nkb + gabs) * 16 + slot] << 16);
#pragma unroll
        for (int t = 0; t < MT; ++t) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                int mr = (int)blockIdx.y * (MT * 16) + t * 16 + 2 * e + (lane >> 4);
                mr = mr < M ? mr : M - 1;
                const float sc = Ascale[(size_t)mr * sa_ld + gabs] * wsc;
                acc[t][e] = fmaf((float)tmp[t][e], sc, acc[t][e]);
            }
            tmp[t] = (v8i_)0;
        }
    }

    const int blk_cols = wpb * 16;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (SK > 1) {
            float* const mine = red + ((size_t)wave * kWave + lane) * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) mine[e] = acc[t][e];
            __syncthreads();
            if (ks == 0) {
                for (int s2 = 1; s2 < SK; ++s2) {
                    const float* const o = red + ((size_t)(wave + s2) * kWave + lane) * 8;
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[t][e] += o[e];
                }
            }
            __syncthreads();
        }

        const int m_base = (int)blockIdx.y * (MT * 16) + t * 16;
        const int m_cnt = M > m_base ? (M - m_base < 16 ? M - m_base : 16) : 0;
        if (m_cnt <= 0) continue;

        /* Stage this 16-row tile into LDS `red[16][blk_cols]`. */
        if (nlive && ks == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = 2 * e + (lane >> 4);
                if (r < m_cnt) {
                    const int m = m_base + r;
                    if constexpr (EP == EP_QUANT_FP8) {
                        const uint16_t b = (uint16_t)(bf16_hi_rne_nan(acc[t][e]) >> 16);
                        if (Yb) Yb[(size_t)m * y_ld + n] = b;
                        red[(size_t)r * blk_cols + ctile * 16 + slot] = bf16_to_f32(b);
                    } else {
                        const float v_bf = bf16w_hi(bf16_hi_rne_nan(acc[t][e]));
                        const float r2 = i8f_relu2c(v_bf, limit, inv_limit, round);
                        const uint16_t b = (uint16_t)(bf16_hi_rne_nan(r2) >> 16);
                        if (Yb) Yb[(size_t)m * y_ld + n] = b;
                        red[(size_t)r * 128 + ctile * 16 + slot] = bf16_to_f32(b);
                    }
                }
            }
        }
        __syncthreads();

        if constexpr (EP == EP_QUANT_FP8) {
            const int ng32 = wpb >> 1;
            const int total_g = m_cnt * ng32;
            for (int idx = wave; idx < total_g; idx += BW) {
                const int r = idx / ng32;
                const int g = idx - r * ng32;
                const int col0 = ((int)blockIdx.x * wpb + g * 2) * 16;
                if (col0 >= N) continue;
                const int m = m_base + r;
                const float v = red[(size_t)r * blk_cols + g * 32 + lane];
                const float am = i8f_wave_max(fabsf(v));
                const float raw = am * (1.0f / 448.0f);
                const float sc = am > 0.0f ? (ue8m0 ? i8f_ue8m0_ceil(raw) : raw) : 1.0f;
                if (lane == 0) Qs[(size_t)m * s_ld + (col0 >> 5)] = sc;
                const float inv = ue8m0 ? i8f_ue8m0_inv(sc) : (1.0f / sc);
                Q[(size_t)m * q_ld + col0 + lane] =
                    (uint8_t)q8_pack4<false>(v, 0.0f, 0.0f, 0.0f, inv);
            }
        } else {
            const int col0 = (int)blockIdx.x * 128;
            for (int r = wave; r < m_cnt; r += BW) {
                const int m = m_base + r;
                const float* const row = red + (size_t)r * 128 + lane * 4;
                float v[4] = { row[0], row[1], row[2], row[3] };
                halo_fwht_wave<128>(v, lane);
                float am =
                    fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                am = i8f_wave_max(am);
                const float sc = am > 0.0f ? am * (1.0f / 127.0f) : 1.0f;
                if (lane == 0) Qs[(size_t)m * s_ld + (int)blockIdx.x] = sc;
                *(uint32_t*)(Q + (size_t)m * q_ld + col0 + lane * 4) =
                    q8_pack4<true>(v[0], v[1], v[2], v[3], 1.0f / sc);
            }
        }
        if (t + 1 < MT) __syncthreads();
    }
}

template <int MT, int BW, EpilogueMode EP, class CH>
__global__ __launch_bounds__(BW * 32) void i8_wmma_fused_kernel(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        uint8_t* __restrict__ Q, float* __restrict__ Qs, uint16_t* __restrict__ Yb,
        int M, int K, int N, int a_ld, int sa_ld, int q_ld, int s_ld, int y_ld,
        int SK, int ue8m0, float limit, float inv_limit, int round) {
    if constexpr (CH::on) halo_chain_wait();
    i8_wmma_fused_body<MT, BW, EP>(A, Ascale, W, Ws, Q, Qs, Yb, M, K, N, a_ld, sa_ld, q_ld, s_ld,
                                   y_ld, SK, ue8m0, limit, inv_limit, round);
    if constexpr (CH::on) halo_chain_done();
}

/* ---- Dispatch helpers ---- */
static int pick_i8v_sk_quant(int K, int N) {
    const int tiles = N / 16;
    const int nu = K / 128;
    if (tiles >= 256) return 1;
    int best = 1;
    for (int s = 1; s <= 8 && 2 * s <= nu; ++s) {
        if (nu % s) continue;
        best = s;
        if ((long)tiles * s >= kI8vWaves) break;
    }
    return best;
}

static int launch_i8v_fused(EpilogueMode ep, const uint8_t* A, const float* As, const uint8_t* W,
                            const uint16_t* Ws, uint8_t* Q, float* Qs, uint16_t* Yb,
                            int M, int K, int N, int a_ld, int sa_ld, int q_ld, int s_ld, int y_ld,
                            int ue8m0, float limit, float inv_limit, int round,
                            hipStream_t stream, bool chain) {
    if (M > kI8vMaxM || (a_ld % 16) != 0 || ((uintptr_t)A % 16) != 0) return -1;
    const int MR = M <= 4 ? M : 8;
    const int stg = MR > 4 ? 16 : 8;
    const int need = (M * (K / 16) + kWave * stg - 1) / (kWave * stg);
    const int nu = K / 128;

    int SK = 1;
    int tpb = 2;
    if (ep == EP_QUANT_FP8) {
        SK = pick_i8v_sk_quant(K, N);
        if (M > 4 && SK > 4) SK = 4;
        while (SK > 8 || (nu % SK) != 0) --SK;
        const int want = need > 4 ? need : 4;
        tpb = (want + SK - 1) / SK;
        if (tpb < 2) tpb = 2;
        if (tpb & 1) ++tpb;
        while (tpb * SK > 16 && SK > 1) {
            do { --SK; } while (SK > 1 && (nu % SK) != 0);
            tpb = (want + SK - 1) / SK;
            if (tpb < 2) tpb = 2;
            if (tpb & 1) ++tpb;
        }
    } else {
        tpb = 8;
        SK = ((N / 128) < 24 && (nu % 2) == 0) ? 2 : 1;
        if (tpb * SK < need) {
            if (need <= 16 && (nu % 2) == 0) SK = 2;
            else return -1;
        }
    }

    const int waves = tpb * SK;
    if (waves > 16) return -1;
    const size_t gemv_smem = (size_t)M * K + (SK > 1 ? (size_t)waves * 16 * MR * sizeof(float) : 0);
    const size_t ep_smem = (size_t)MR * (tpb * 16) * sizeof(float);
    const size_t smem = gemv_smem > ep_smem ? gemv_smem : ep_smem;
    if (smem > (size_t)kI8vMaxLds) {
        if (ep == EP_RELU2_HAD_I8G && SK == 2 && need <= 8) {
            SK = 1;
            const int w1 = tpb;
            const size_t g1 = (size_t)M * K;
            const size_t s1 = g1 > ep_smem ? g1 : ep_smem;
            if (s1 > (size_t)kI8vMaxLds) return -1;
            const int nb = (N / 16 + tpb - 1) / tpb;
#define I8FV1(MR_, CH_)                                                                            \
    hipLaunchKernelGGL((i8v_fused_kernel<MR_, EP_RELU2_HAD_I8G, CH_>), dim3(nb), dim3(w1 * 32),   \
                       s1, stream, A, As, W, Ws, Q, Qs, Yb, M, K, N, a_ld, sa_ld, q_ld, s_ld,     \
                       y_ld, 1, tpb, ue8m0, limit, inv_limit, round)
#define I8FM1(CH_)                                                                                 \
    do {                                                                                           \
        switch (MR) {                                                                              \
            case 1: I8FV1(1, CH_); break;                                                          \
            case 2: I8FV1(2, CH_); break;                                                          \
            case 3: I8FV1(3, CH_); break;                                                          \
            case 4: I8FV1(4, CH_); break;                                                          \
            default: I8FV1(8, CH_); break;                                                         \
        }                                                                                          \
    } while (0)
            if (chain) I8FM1(r4dchain);
            else       I8FM1(HaloUnchained);
#undef I8FM1
#undef I8FV1
            return hipGetLastError() == hipSuccess ? 0 : -5;
        }
        return -1;
    }

    const int nblocks = (N / 16 + tpb - 1) / tpb;
#define I8FV(MR_, EP_, CH_)                                                                        \
    hipLaunchKernelGGL((i8v_fused_kernel<MR_, EP_, CH_>), dim3(nblocks), dim3(waves * 32), smem,  \
                       stream, A, As, W, Ws, Q, Qs, Yb, M, K, N, a_ld, sa_ld, q_ld, s_ld, y_ld,   \
                       SK, tpb, ue8m0, limit, inv_limit, round)
#define I8FM(EP_, CH_)                                                                             \
    do {                                                                                           \
        switch (MR) {                                                                              \
            case 1: I8FV(1, EP_, CH_); break;                                                      \
            case 2: I8FV(2, EP_, CH_); break;                                                      \
            case 3: I8FV(3, EP_, CH_); break;                                                      \
            case 4: I8FV(4, EP_, CH_); break;                                                      \
            default: I8FV(8, EP_, CH_); break;                                                     \
        }                                                                                          \
    } while (0)
    if (ep == EP_QUANT_FP8) {
        if (chain) I8FM(EP_QUANT_FP8, r4dchain);
        else       I8FM(EP_QUANT_FP8, HaloUnchained);
    } else {
        if (chain) I8FM(EP_RELU2_HAD_I8G, r4dchain);
        else       I8FM(EP_RELU2_HAD_I8G, HaloUnchained);
    }
#undef I8FM
#undef I8FV
    return hipGetLastError() == hipSuccess ? 0 : -5;
}

static int launch_i8_wmma_fused(EpilogueMode ep, const uint8_t* A, const float* As,
                                const uint8_t* W, const uint16_t* Ws, uint8_t* Q, float* Qs,
                                uint16_t* Yb, int M, int K, int N, int a_ld, int sa_ld, int q_ld,
                                int s_ld, int y_ld, int ue8m0, float limit, float inv_limit,
                                int round, hipStream_t stream, bool chain) {
    const int MT = M <= 16 ? 1 : M <= 32 ? 2 : M <= 48 ? 3 : 4;
    const int mtiles = (M + MT * 16 - 1) / (MT * 16);
    const int nu = K / 128;

    int bw = 16;
    int SK = 1;
    if (ep == EP_QUANT_FP8) {
        SK = (MT == 1 && K <= 4096 && (nu % 4) == 0) ? 4
           : ((nu % 2) == 0 && (N / 16) < 256)       ? 2
                                                     : 1;
        while (SK > 1 && ((nu % SK) != 0 || (bw / SK) < 2 || ((bw / SK) & 1))) SK /= 2;
        if (MT == 1 && bw / 2 >= SK * 2 && ((N / 16) / (bw / SK)) < 40) bw /= 2;
    } else {
        if ((nu % 2) == 0 && (N / 128) <= 64) {
            bw = 16;
            SK = 2;
        } else {
            bw = 8;
            SK = 1;
        }
    }
    const int wpb = bw / SK;
    const int nblocks = (N / 16 + wpb - 1) / wpb;
    const size_t red_smem = SK > 1 ? (size_t)bw * kWave * 8 * sizeof(float) : 0;
    const size_t ep_smem = (size_t)16 * (wpb * 16) * sizeof(float);
    const size_t smem = red_smem > ep_smem ? red_smem : ep_smem;

#define I8WF(MT_, BW_, EP_, CH_)                                                                   \
    hipLaunchKernelGGL((i8_wmma_fused_kernel<MT_, BW_, EP_, CH_>), dim3(nblocks, mtiles),         \
                       dim3((BW_) * 32), smem, stream, A, As, W, Ws, Q, Qs, Yb, M, K, N, a_ld,    \
                       sa_ld, q_ld, s_ld, y_ld, SK, ue8m0, limit, inv_limit, round)
#define I8W_MT(BW_, EP_, CH_)                                                                      \
    do {                                                                                           \
        switch (MT) {                                                                              \
            case 1: I8WF(1, BW_, EP_, CH_); break;                                                 \
            case 2: I8WF(2, BW_, EP_, CH_); break;                                                 \
            case 3: I8WF(3, BW_, EP_, CH_); break;                                                 \
            default: I8WF(4, BW_, EP_, CH_); break;                                                \
        }                                                                                          \
    } while (0)
#define I8W_BW(EP_, CH_)                                                                           \
    do {                                                                                           \
        if (bw == 8) I8W_MT(8, EP_, CH_);                                                          \
        else         I8W_MT(16, EP_, CH_);                                                         \
    } while (0)
    if (ep == EP_QUANT_FP8) {
        if (chain) I8W_BW(EP_QUANT_FP8, r4dchain);
        else       I8W_BW(EP_QUANT_FP8, HaloUnchained);
    } else {
        if (chain) I8W_BW(EP_RELU2_HAD_I8G, r4dchain);
        else       I8W_BW(EP_RELU2_HAD_I8G, HaloUnchained);
    }
#undef I8W_BW
#undef I8W_MT
#undef I8WF
    return hipGetLastError() == hipSuccess ? 0 : -5;
}

}  // namespace

extern "C" int halo_rad_gemm_i8a8_quant_fp8(const RadArgs* a, RadStream stream) {
    const RadTensor* at = halo_opt(a, 0);
    const RadTensor* as = halo_opt(a, 1);
    const RadTensor* wt = halo_opt(a, 2);
    const RadTensor* ws = halo_opt(a, 3);
    const RadTensor* qt = halo_opt(a, 4);
    const RadTensor* qs = halo_opt(a, 5);
    const RadTensor* yb = halo_opt(a, 6);
    if (!at || !as || !wt || !ws || !qt || !qs) return HALO_NO(RAD_E_INVAL);
    if (!at->data || !as->data || !wt->data || !ws->data || !qt->data || !qs->data)
        return HALO_NO(RAD_E_INVAL);
    if (at->dtype != RAD_I8 || as->dtype != RAD_F32 || wt->dtype != RAD_I8 ||
        ws->dtype != RAD_BF16 || qt->dtype != RAD_F8E4M3 || qs->dtype != RAD_F32)
        return HALO_NO(RAD_E_DTYPE);
    if (yb && (!yb->data || yb->dtype != RAD_BF16)) return HALO_NO(RAD_E_DTYPE);

    const long long N = halo_geti_or(a, "N", 0);
    const long long K = halo_geti_or(a, "K", 0);
    const long long group = halo_geti_or(a, "group", kBlock);
    const long long out_group = halo_geti_or(a, "out_group", 32);
    const int ue8m0 = halo_geti_or(a, "ue8m0", 0) != 0 ? 1 : 0;
    const char* dtype = halo_gets(a, "dtype");
    if (N <= 0 || K <= 0 || (N % 32) || (K % kBlock) || group != kBlock || out_group != 32)
        return HALO_NO(RAD_E_SHAPE);
    if (dtype && std::strcmp(dtype, "i8a8h")) return HALO_NO(RAD_E_UNSUPPORTED);

    long long M = 0, Ms = 0, Mq = 0, Mqs = 0, My = 0;
    const long long a_ld  = i8f_rows_pitch(at, K, &M);
    const long long sa_ld = i8f_rows_pitch(as, K / kBlock, &Ms);
    const long long q_ld  = i8f_rows_pitch(qt, N, &Mq);
    const long long s_ld  = i8f_rows_pitch(qs, N / 32, &Mqs);
    const long long y_ld  = yb ? i8f_rows_pitch(yb, N, &My) : 0;
    if (a_ld < 0 || sa_ld < 0 || q_ld < 0 || s_ld < 0 || y_ld < 0 ||
        M < 1 || M > 64 || Ms < M || Mq < M || Mqs < M || (yb && My < M))
        return HALO_NO(RAD_E_STRIDE);
    if ((a_ld & 7) || (q_ld & 3) || ((uintptr_t)at->data & 7) || ((uintptr_t)wt->data & 15) ||
        ((uintptr_t)qt->data & 3))
        return HALO_NO(RAD_E_ALIGN);

    const bool chain = halo_geti_or(a, "chain", 0) != 0;
    hipStream_t st = (hipStream_t)stream;
    int rc = launch_i8v_fused(EP_QUANT_FP8, (const uint8_t*)at->data, (const float*)as->data,
                              (const uint8_t*)wt->data, (const uint16_t*)ws->data,
                              (uint8_t*)qt->data, (float*)qs->data,
                              yb ? (uint16_t*)yb->data : nullptr,
                              (int)M, (int)K, (int)N, (int)a_ld, (int)sa_ld, (int)q_ld, (int)s_ld,
                              (int)y_ld, ue8m0, 0.0f, 0.0f, 0, st, chain);
    if (rc == -1) {
        rc = launch_i8_wmma_fused(EP_QUANT_FP8, (const uint8_t*)at->data, (const float*)as->data,
                                  (const uint8_t*)wt->data, (const uint16_t*)ws->data,
                                  (uint8_t*)qt->data, (float*)qs->data,
                                  yb ? (uint16_t*)yb->data : nullptr,
                                  (int)M, (int)K, (int)N, (int)a_ld, (int)sa_ld, (int)q_ld,
                                  (int)s_ld, (int)y_ld, ue8m0, 0.0f, 0.0f, 0, st, chain);
    }
    return rc == 0 ? RAD_OK : HALO_NO(RAD_E_DEVICE);
}

extern "C" int64_t halo_rad_gemm_i8a8_relu2_had_i8g_scratch(const RadArgs* a) {
    (void)a;
    return 0;
}

extern "C" int halo_rad_gemm_i8a8_relu2_had_i8g(const RadArgs* a, RadStream stream) {
    const RadTensor* at = halo_opt(a, 0);
    const RadTensor* as = halo_opt(a, 1);
    const RadTensor* wt = halo_opt(a, 2);
    const RadTensor* ws = halo_opt(a, 3);
    const RadTensor* qt = halo_opt(a, 4);
    const RadTensor* qs = halo_opt(a, 5);
    const RadTensor* yb = halo_opt(a, 6);
    if (!at || !as || !wt || !ws || !qt || !qs) return HALO_NO(RAD_E_INVAL);
    if (!at->data || !as->data || !wt->data || !ws->data || !qt->data || !qs->data)
        return HALO_NO(RAD_E_INVAL);
    if (at->dtype != RAD_I8 || as->dtype != RAD_F32 || wt->dtype != RAD_I8 ||
        ws->dtype != RAD_BF16 || qt->dtype != RAD_I8 || qs->dtype != RAD_F32)
        return HALO_NO(RAD_E_DTYPE);
    if (yb && (!yb->data || yb->dtype != RAD_BF16)) return HALO_NO(RAD_E_DTYPE);

    const long long N = halo_geti_or(a, "N", 0);
    const long long K = halo_geti_or(a, "K", 0);
    const long long group = halo_geti_or(a, "group", kBlock);
    const double limit = halo_getf(a, "limit", 0.0);
    const int round = halo_geti_or(a, "round", 0) != 0 ? 1 : 0;
    const char* dtype = halo_gets(a, "dtype");
    if (N <= 0 || K <= 0 || (N % kBlock) || (K % kBlock) || group != kBlock ||
        !std::isfinite(limit) || !(limit > 0.0))
        return HALO_NO(RAD_E_SHAPE);
    if (dtype && std::strcmp(dtype, "i8a8h")) return HALO_NO(RAD_E_UNSUPPORTED);

    long long M = 0, Ms = 0, Mq = 0, Mqs = 0, My = 0;
    const long long a_ld  = i8f_rows_pitch(at, K, &M);
    const long long sa_ld = i8f_rows_pitch(as, K / kBlock, &Ms);
    const long long q_ld  = i8f_rows_pitch(qt, N, &Mq);
    const long long s_ld  = i8f_rows_pitch(qs, N / 128, &Mqs);
    const long long y_ld  = yb ? i8f_rows_pitch(yb, N, &My) : 0;
    if (a_ld < 0 || sa_ld < 0 || q_ld < 0 || s_ld < 0 || y_ld < 0 ||
        M < 1 || M > 64 || Ms < M || Mq < M || Mqs < M || (yb && My < M))
        return HALO_NO(RAD_E_STRIDE);
    if ((a_ld & 7) || (q_ld & 3) || ((uintptr_t)at->data & 7) || ((uintptr_t)wt->data & 15) ||
        ((uintptr_t)qt->data & 3))
        return HALO_NO(RAD_E_ALIGN);

    const float lf = (float)limit;
    int ex = 0;
    const float inv_limit = std::frexp(lf, &ex) == 0.5f && ex > -125 && ex < 126
                                ? std::ldexp(1.0f, 1 - ex)
                                : 0.0f;

    const bool chain = halo_geti_or(a, "chain", 0) != 0;
    hipStream_t st = (hipStream_t)stream;
    int rc = launch_i8v_fused(EP_RELU2_HAD_I8G, (const uint8_t*)at->data, (const float*)as->data,
                              (const uint8_t*)wt->data, (const uint16_t*)ws->data,
                              (uint8_t*)qt->data, (float*)qs->data,
                              yb ? (uint16_t*)yb->data : nullptr,
                              (int)M, (int)K, (int)N, (int)a_ld, (int)sa_ld, (int)q_ld, (int)s_ld,
                              (int)y_ld, 0, lf, inv_limit, round, st, chain);
    if (rc == -1) {
        rc = launch_i8_wmma_fused(EP_RELU2_HAD_I8G, (const uint8_t*)at->data,
                                  (const float*)as->data, (const uint8_t*)wt->data,
                                  (const uint16_t*)ws->data, (uint8_t*)qt->data, (float*)qs->data,
                                  yb ? (uint16_t*)yb->data : nullptr,
                                  (int)M, (int)K, (int)N, (int)a_ld, (int)sa_ld, (int)q_ld,
                                  (int)s_ld, (int)y_ld, 0, lf, inv_limit, round, st, chain);
    }
    return rc == 0 ? RAD_OK : HALO_NO(RAD_E_DEVICE);
}
