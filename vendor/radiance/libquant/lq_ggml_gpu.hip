/* lq_ggml_gpu.hip -- GGML IQ2_XXS/IQ3_XXS on the card. See lq_ggml_gpu.h.
 *
 * One workgroup holds eight 256-value blocks; each block is eight lanes, one lane per 32-value
 * group. The lane runs llama.cpp's group search in the host's order, writes its grid/sign bytes,
 * and the workgroup reduces the eight group scales to the block's d and scale bits. The host then
 * unpacks the returned GGUF blocks into planes exactly as the host loop does.
 *
 * The search is a copy of lq_ggml_port.cpp's quantize_row_iq2_xxs_impl/iq3_xxs_impl, so the card
 * must write the host's bytes. libquant is built with -ffp-contract=off; this file additionally
 * builds without fast-math and uses the host's f16/nearest_int bit tricks.
 */
#include "hip/hip_runtime.h"

#include "lq_ggml_gpu.h"
#include "lq_ggml_port.h"
#include "lq_gpu.h"
#include "rad_plugin.h"

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

namespace lq::ggml {

namespace {

constexpr int kBlock = 256;
constexpr int kGroup = 32;
constexpr int kGroups = kBlock / kGroup;
constexpr int kBlocksPerWg = 8;
constexpr int kWgThreads = kBlocksPerWg * kGroups;

#define DMAX(a, b) ((a) > (b) ? (a) : (b))
#define FDIV(a, b) __fdiv_rn((a), (b))

__device__ __forceinline__ int dmin_i(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int dmax_i(int a, int b) { return a > b ? a : b; }

/* ggml-quants.c's nearest_int: the magic-number round lq_ggml_port.cpp uses. */
__device__ __forceinline__ int nearest_int_d(float fval) {
    const int i = __float_as_int(fval + 12582912.0f);
    return (i & 0x007fffff) - 0x00400000;
}

/* ggml-impl.h's fp32->fp16 round-to-nearest-even conversion, the same as lq_ggml_port.cpp's. */
__device__ __forceinline__ uint16_t fp16_d(float f) {
    const float scale_to_inf = 0x1.0p+112f;
    const float scale_to_zero = 0x1.0p-110f;
    float base = (fabsf(f) * scale_to_inf) * scale_to_zero;

    const uint32_t w = __float_as_uint(f);
    const uint32_t shl1_w = w + w;
    const uint32_t sign = w & 0x80000000u;
    uint32_t bias = shl1_w & 0xFF000000u;
    if (bias < 0x71000000u) bias = 0x71000000u;

    base = __uint_as_float((bias >> 1) + 0x07800000u) + base;
    const uint32_t bits = __float_as_uint(base);
    const uint32_t exp_bits = (bits >> 13) & 0x00007C00u;
    const uint32_t mantissa_bits = bits & 0x00000FFFu;
    const uint32_t nonsign = exp_bits + mantissa_bits;
    return (uint16_t)((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}

/* ggml-quants.c's make_qp_quants, exactly. */
__device__ __forceinline__ float make_qp_quants_d(int n, int nmax, const float * x, int8_t * L,
                                                  const float * quant_weights) {
    float max = 0;
    for (int i = 0; i < n; ++i) max = DMAX(max, x[i]);
    if (max < 1e-15f) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        return 0.0f;
    }
    float iscale = FDIV((float)nmax, max);
    for (int i = 0; i < n; ++i) L[i] = (int8_t)nearest_int_d(iscale * x[i]);
    float scale = FDIV(1.0f, iscale);
    float best_mse = 0;
    for (int i = 0; i < n; ++i) {
        /* Host make_qp_quants takes uint8_t L: nearest_int may return -1 and host wraps it to 255. */
        const float diff = x[i] - scale * (float)(uint8_t)L[i];
        const float w = quant_weights[i];
        best_mse += w * diff * diff;
    }
    for (int is = -4; is <= 4; ++is) {
        if (is == 0) continue;
        const float iscale_is = FDIV((0.1f * is + (float)nmax), max);
        const float scale_is = FDIV(1.0f, iscale_is);
        float mse = 0;
        for (int i = 0; i < n; ++i) {
            int l = nearest_int_d(iscale_is * x[i]);
            l = dmin_i(nmax, l);
            const float diff = x[i] - scale_is * l;
            const float w = quant_weights[i];
            mse += w * diff * diff;
        }
        if (mse < best_mse) {
            best_mse = mse;
            iscale = iscale_is;
        }
    }
    float sumlx = 0;
    float suml2 = 0;
    for (int i = 0; i < n; ++i) {
        int l = nearest_int_d(iscale * x[i]);
        l = dmin_i(nmax, l);
        L[i] = (int8_t)l;
        const float w = quant_weights[i];
        sumlx += w * x[i] * l;
        suml2 += w * l * l;
    }
    for (int itry = 0; itry < 5; ++itry) {
        int n_changed = 0;
        for (int i = 0; i < n; ++i) {
            const float w = quant_weights[i];
            /* Host reads L through uint8_t here too; an int8 -1 would subtract the wrong residual. */
            float slx = sumlx - w * x[i] * (float)(uint8_t)L[i];
            float sl2 = suml2 - w * (float)(uint8_t)L[i] * (float)(uint8_t)L[i];
            if (slx > 0 && sl2 > 0) {
                int new_l = nearest_int_d(FDIV(x[i] * sl2, slx));
                new_l = dmin_i(nmax, new_l);
                // Host L is uint8_t, so its -1 is already 255 for this comparison too.
                if (new_l != (int)(uint8_t)L[i]) {
                    slx += w * x[i] * new_l;
                    sl2 += w * new_l * new_l;
                    if (slx * slx * suml2 > sumlx * sumlx * sl2) {
                        L[i] = (int8_t)new_l;
                        sumlx = slx;
                        suml2 = sl2;
                        ++n_changed;
                    }
                }
            }
        }
        if (!n_changed) break;
    }
    return suml2 > 0.0f ? FDIV(sumlx, suml2) : 0.0f;
}

/* iq2_find_best_neighbour / iq3_find_best_neighbour, exactly. */
template <int N, typename GridT>
__device__ __forceinline__ int find_best_iq(const uint16_t * neighbours, const GridT * grid,
                                            const float * xval, const float * weight, float scale,
                                            int8_t * L) {
    const int num_neighbors = neighbours[0];
    float best_d2 = FLT_MAX;
    int grid_index = -1;
    for (int j = 1; j <= num_neighbors; ++j) {
        const int8_t * pg = (const int8_t *)(grid + neighbours[j]);
        float d2 = 0;
        for (int i = 0; i < N; ++i) {
            const float q = pg[i];
            const float diff = scale * q - xval[i];
            d2 += weight[i] * diff * diff;
        }
        if (d2 < best_d2) {
            best_d2 = d2;
            grid_index = neighbours[j];
        }
    }
    if (grid_index < 0) grid_index = num_neighbors > 0 ? neighbours[1] : 0;
    const int8_t * pg = (const int8_t *)(grid + grid_index);
    for (int i = 0; i < N; ++i) L[i] = (int8_t)((pg[i] - 1) / 2);
    return grid_index;
}

/* Even-parity sign folding for a 32-value group; returns max(xval). */
__device__ __forceinline__ float iq_flip_signs(const float * xb, const float * weight,
                                               float * xval, uint8_t * signs) {
    for (int k = 0; k < 4; ++k) {
        int nflip = 0;
        uint8_t s = 0;
        for (int i = 0; i < 8; ++i) {
            if (!__builtin_signbit(xb[8 * k + i])) {   /* -0 keeps its sign: lq_ggml_port.cpp iq2_xxs */
                xval[8 * k + i] = xb[8 * k + i];
            } else {
                xval[8 * k + i] = -xb[8 * k + i];
                ++nflip;
                s |= (uint8_t)(1u << i);
            }
        }
        if (nflip % 2) {
            int imin = 0;
            float min = weight[8 * k] * xb[8 * k] * xb[8 * k];
            for (int i = 1; i < 8; ++i) {
                const float ax = weight[8 * k + i] * xb[8 * k + i] * xb[8 * k + i];
                if (ax < min) {
                    min = ax;
                    imin = i;
                }
            }
            xval[8 * k + imin] = -xval[8 * k + imin];
            s ^= (uint8_t)(1u << imin);
        }
        signs[k] = s & 127;
    }
    float max = xval[0];
    for (int i = 1; i < 32; ++i) max = DMAX(max, xval[i]);
    return max;
}

__device__ __forceinline__ void iq_sum_q(const float * weight, const float * xval,
                                         const int8_t * L, float & sumqx, float & sumq2) {
    sumqx = 0;
    sumq2 = 0;
    for (int i = 0; i < 32; ++i) {
        const float w = weight[i];
        const float q = (float)(2 * L[i] + 1);
        sumqx += w * xval[i] * q;
        sumq2 += w * q * q;
    }
}

__device__ __forceinline__ float iq_abs_scale(float scale, uint8_t * signs) {
    if (scale < 0) {
        scale = -scale;
        for (int k = 0; k < 4; ++k) signs[k] = (uint8_t)((~signs[k]) & 127);
    }
    return scale;
}

template <int N, int Shift, int LMax, typename GridT>
__device__ __forceinline__ int iq_quant_sub(const float * xval, const float * waux,
                                            const GridT * grid, const int * map,
                                            const uint16_t * neighbours, float id, float scale,
                                            int8_t * L, bool * on_grid = nullptr) {
    uint16_t u = 0;
    for (int i = 0; i < N; ++i) {
        int l = nearest_int_d(0.5f * (id * xval[i] - 1));
        l = dmax_i(0, dmin_i(LMax, l));
        L[i] = (int8_t)l;
        u |= (uint16_t)((uint16_t)l << (Shift * i));
    }
    int grid_index = map[u];
    if (on_grid) *on_grid = (grid_index >= 0);
    if (grid_index < 0)
        grid_index = find_best_iq<N>(neighbours - grid_index - 1, grid, xval, waux, scale, L);
    return grid_index;
}

/* One IQ2_XXS 32-value group. qs is the group's 8-byte q2 slot; returns the group scale and
 * leaves the scale nibble zero. */
__device__ __forceinline__ float iq2_group(const float * xb, const float * qw, float sigma2,
                                           const uint64_t * grid, const int * map,
                                           const uint16_t * neighbours, uint8_t * qs) {
    float weight[32], xval[32], waux[32];
    int8_t L[32], Laux[32];
    uint8_t signs[4];

    for (int i = 0; i < 32; ++i) weight[i] = qw[i] * sqrtf(sigma2 + xb[i] * xb[i]);
    for (int i = 0; i < 32; ++i) waux[i] = sqrtf(weight[i]);

    const float max = iq_flip_signs(xb, weight, xval, signs);
    if (max < 1e-15f) {
        for (int i = 0; i < 8; ++i) qs[i] = 0;
        return 0.0f;
    }

    float scale = make_qp_quants_d(32, 4, xval, L, weight);
    const float eff_max = scale * 3.0f;
    if (eff_max <= 0) {
        for (int i = 0; i < 8; ++i) qs[i] = 0;
        return 0.0f;
    }

    float best = 0;
    for (int is = -6; is <= 6; ++is) {
        const float id = FDIV((5.0f + (float)is * 0.1f), eff_max);
        const float this_scale = FDIV(1.0f, id);
        for (int k = 0; k < 4; ++k)
            (void)iq_quant_sub<8, 2, 2>(xval + 8 * k, waux + 8 * k, grid, map, neighbours, id,
                                        this_scale, Laux + 8 * k);
        float sumqx, sumq2;
        iq_sum_q(weight, xval, Laux, sumqx, sumq2);
        if (sumq2 > 0 && sumqx * sumqx > best * sumq2) {
            scale = FDIV(sumqx, sumq2);
            best = scale * sumqx;
            for (int i = 0; i < 32; ++i) L[i] = Laux[i];
        }
    }

    if (scale > 0) {
        const float id = FDIV(1.0f, scale);
        for (int k = 0; k < 4; ++k) {
            const int grid_index = iq_quant_sub<8, 2, 2>(xval + 8 * k, waux + 8 * k, grid, map,
                                                         neighbours, id, scale, L + 8 * k);
            const int8_t * pg = (const int8_t *)(grid + grid_index);
            for (int i = 0; i < 8; ++i) L[8 * k + i] = (int8_t)((pg[i] - 1) / 2);
        }
        float sumqx, sumq2;
        iq_sum_q(weight, xval, L, sumqx, sumq2);
        if (sumq2 > 0) scale = FDIV(sumqx, sumq2);
    }
    scale = iq_abs_scale(scale, signs);

    uint32_t lo = 0, hi = 0;
    for (int k = 0; k < 4; ++k) {
        uint16_t u = 0;
        for (int i = 0; i < 8; ++i) u |= (uint16_t)((uint16_t)L[8 * k + i] << (2 * i));
        lo |= (uint32_t)map[u] << (8 * k);
        hi |= (uint32_t)signs[k] << (7 * k);
    }
    for (int b = 0; b < 4; ++b) {
        qs[b] = (uint8_t)((lo >> (8 * b)) & 255);
        qs[4 + b] = (uint8_t)((hi >> (8 * b)) & 255);
    }
    return scale;
}

/* One IQ3_XXS 32-value group. qs is the group's 8-byte q3 slot, sign_scale its packed sign/scale
 * word; returns the group scale. */
__device__ __forceinline__ float iq3_group(const float * xb, const float * qw, float sigma2,
                                           const uint32_t * grid, const int * map,
                                           const uint16_t * neighbours, uint8_t * qs,
                                           uint8_t * sign_scale) {
    float weight[32], xval[32], waux[32];
    int8_t L[32], Laux[32];
    uint8_t signs[4];
    bool on_grid[8], on_aux[8];

    // Host memset(L, 0, 32) before the IQ3 grid search; leave no lane undefined.
    for (int i = 0; i < 32; ++i) L[i] = 0;

    for (int i = 0; i < 32; ++i) {
        /* Host IQ3 uses sqrtf; __fsqrt_rn differs on real imatrix values and can change a grid pick. */
        weight[i] = qw ? qw[i] * sqrtf(sigma2 + xb[i] * xb[i]) : xb[i] * xb[i];
    }
    for (int i = 0; i < 32; ++i) waux[i] = sqrtf(weight[i]);

    const float max = iq_flip_signs(xb, weight, xval, signs);
    if (max < 1e-8f) {
        for (int i = 0; i < 8; ++i) qs[i] = 0;
        for (int i = 0; i < 4; ++i) sign_scale[i] = 0;
        return 0.0f;
    }

    for (int k = 0; k < 8; ++k) on_grid[k] = true;
    float best = 0;
    float scale = FDIV(max, 15.0f);
    for (int is = -15; is <= 15; ++is) {
        const float id = FDIV((15.0f + (float)is * 0.2f), max);
        const float this_scale = FDIV(1.0f, id);
        for (int k = 0; k < 8; ++k)
            (void)iq_quant_sub<4, 3, 7>(xval + 4 * k, waux + 4 * k, grid, map, neighbours, id,
                                        this_scale, Laux + 4 * k, &on_aux[k]);
        float sumqx, sumq2;
        iq_sum_q(weight, xval, Laux, sumqx, sumq2);
        if (sumq2 > 0 && sumqx * sumqx > best * sumq2) {
            scale = FDIV(sumqx, sumq2);
            best = scale * sumqx;
            for (int i = 0; i < 32; ++i) L[i] = Laux[i];
            for (int k = 0; k < 8; ++k) on_grid[k] = on_aux[k];
        }
    }

    int n_not_ongrid = 0;
    for (int k = 0; k < 8; ++k)
        if (!on_grid[k]) ++n_not_ongrid;
    if (n_not_ongrid > 0 && scale > 0) {
        const float id = FDIV(1.0f, scale);
        for (int k = 0; k < 8; ++k)
            if (!on_grid[k])
                (void)iq_quant_sub<4, 3, 7>(xval + 4 * k, waux + 4 * k, grid, map, neighbours, id,
                                            scale, L + 4 * k);
        float sumqx, sumq2;
        iq_sum_q(weight, xval, L, sumqx, sumq2);
        if (sumq2 > 0) scale = FDIV(sumqx, sumq2);
    }
    scale = iq_abs_scale(scale, signs);

    for (int k = 0; k < 8; ++k) {
        uint16_t u = 0;
        for (int i = 0; i < 4; ++i) u |= (uint16_t)((uint16_t)L[4 * k + i] << (3 * i));
        qs[k] = (uint8_t)map[u];
    }
    uint32_t w = (uint32_t)signs[0] | ((uint32_t)signs[1] << 7) |
                 ((uint32_t)signs[2] << 14) | ((uint32_t)signs[3] << 21);
    for (int b = 0; b < 4; ++b) sign_scale[b] = (uint8_t)((w >> (8 * b)) & 255);
    return scale;
}

struct GgmlArgs {
    const float * src;
    void * dst;
    const float * imp;
    const void * grid;
    const int * map;
    const uint16_t * neighbours;
    int64_t nrow;
    int64_t n_per_row;
    int64_t nblocks_per_row;
    int64_t total_blocks;
};

template <bool IsIQ3>
__global__ void __launch_bounds__(kWgThreads) ggml_iq_xxs_kernel(GgmlArgs a) {
    constexpr int64_t kBlockBytes = IsIQ3 ? 98 : 66;
    const int lane = threadIdx.x & 7;
    const int bg = threadIdx.x >> 3;
    const int64_t b = (int64_t)blockIdx.x * kBlocksPerWg + bg;
    const bool valid = b < a.total_blocks;

    __shared__ float sigma[kBlocksPerWg];
    __shared__ float group_scale[kBlocksPerWg][kGroups];
    __shared__ float block_d[kBlocksPerWg];

    const int64_t row = valid ? b / a.nblocks_per_row : 0;
    const int64_t blk = valid ? b % a.nblocks_per_row : 0;
    const float * xbl = valid ? a.src + row * a.n_per_row + blk * kBlock : nullptr;
    const float * qw = valid && a.imp ? a.imp + blk * kBlock + lane * kGroup : nullptr;
    uint8_t * qsblock = valid ? (uint8_t *)a.dst + b * kBlockBytes + 2 : nullptr;

    if (valid && lane == 0) {
        float sum = 0;
#pragma unroll 1
        for (int i = 0; i < kBlock; ++i) sum += xbl[i] * xbl[i];
        if constexpr (IsIQ3)
            sigma[bg] = (2.0f * sum) / (float)kBlock;
        else
            sigma[bg] = sum / (float)kBlock;
    }
    __syncthreads();

    if (valid) {
        if constexpr (IsIQ3) {
            group_scale[bg][lane] = iq3_group(xbl + lane * kGroup, qw, sigma[bg],
                                              (const uint32_t *)a.grid, a.map, a.neighbours,
                                              qsblock + lane * 8, qsblock + 64 + lane * 4);
        } else {
            group_scale[bg][lane] = iq2_group(xbl + lane * kGroup, qw, sigma[bg],
                                              (const uint64_t *)a.grid, a.map, a.neighbours,
                                              qsblock + lane * 8);
        }
    }
    __syncthreads();

    if (valid && lane == 0) {
        float m = 0;
        for (int i = 0; i < kGroups; ++i) m = DMAX(m, group_scale[bg][i]);
        uint16_t * d_dst = (uint16_t *)((uint8_t *)a.dst + b * kBlockBytes);
        if (m > 0) {
            block_d[bg] = FDIV(m, 31.0f);
            if constexpr (IsIQ3)
                *d_dst = fp16_d(block_d[bg] * 1.0125f);
            else
                *d_dst = fp16_d(block_d[bg]);
        } else {
            block_d[bg] = 0.0f;
            *d_dst = fp16_d(0.0f);
        }
    }
    __syncthreads();

    if (valid && block_d[bg] > 0) {
        uint8_t * dst_byte = IsIQ3 ? (qsblock + 64 + lane * 4 + 3) : (qsblock + lane * 8 + 7);
        const float id = FDIV(1.0f, block_d[bg]);
        int l = nearest_int_d(0.5f * (id * group_scale[bg][lane] - 1));
        l = dmax_i(0, dmin_i(15, l));
        *dst_byte |= (uint8_t)(l << 4);
    } else if (valid) {
        for (int i = 0; i < 8; ++i) qsblock[lane * 8 + i] = 0;
        if constexpr (IsIQ3)
            for (int i = 0; i < 4; ++i) qsblock[64 + lane * 4 + i] = 0;
    }
}

template <typename T>
struct DevBuf {
    T * p = nullptr;
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() { if (p) (void)hipFree(p); }
    int alloc(size_t n) {
        if (n == 0) return 0;
        return hipMalloc((void **)&p, n) == hipSuccess ? 0 : -1;
    }
};

struct PinnedBuf {
    void * p = nullptr;
    PinnedBuf() = default;
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;
    ~PinnedBuf() { if (p) (void)hipHostFree(p); }
    int alloc(size_t n) {
        if (n == 0) return 0;
        return hipHostMalloc(&p, n, hipHostMallocDefault) == hipSuccess ? 0 : -1;
    }
};

int card_for_thread() {
    const int n = gpu_device_count();
    if (n <= 0) return -1;
    static thread_local int card = -1;
    bool valid = false;
    for (int i = 0; i < n; ++i)
        if (gpu_device(i) == card) { valid = true; break; }
    if (!valid) {
        static std::atomic<unsigned> turn{0};
        card = gpu_device((int)(turn.fetch_add(1, std::memory_order_relaxed) % (unsigned)n));
    }
    return card;
}

/* Serializes non-blocking HIP stream creation and kernel submission across cards so concurrent
 * worker threads never trigger ROCm 7's internal hipStreamCreate vs hipLaunchKernel lazy-load
 * lock-order deadlock; hipStreamSynchronize runs outside this lock so cards execute in parallel. */
std::mutex& hip_submit_mu() {
    static std::mutex m;
    return m;
}

bool fail(std::string * why, const char * msg, hipError_t e = hipSuccess) {
    if (why) {
        *why = msg;
        if (e != hipSuccess) *why += ": " + std::string(hipGetErrorString(e));
    }
    return false;
}

}  /* namespace */

bool gpu_available() { return gpu_enabled() && gpu_device_count() > 0; }

/* The entry the host wrapper calls. */
int quantize_gpu(enum ggml_type type, const float * src, void * dst, int64_t nrow,
                 int64_t n_per_row, const float * imp, std::string * why) {
    if (!gpu_available()) return RAD_E_UNSUPPORTED;
    if (!src || !dst) return RAD_E_INVAL;
    if (type != GGML_TYPE_IQ2_XXS && type != GGML_TYPE_IQ3_XXS) return RAD_E_UNSUPPORTED;
    if (type == GGML_TYPE_IQ2_XXS && !imp) return RAD_E_UNSUPPORTED;
    if (nrow <= 0 || n_per_row <= 0 || n_per_row % kBlock) return RAD_E_UNSUPPORTED;

    SearchTables tb{};
    if (!ggml_search_tables(type, &tb) || !tb.grid || !tb.map || !tb.neighbours)
        return RAD_E_UNSUPPORTED;

    const int card = card_for_thread();
    if (card < 0) return RAD_E_UNSUPPORTED;
    hipError_t e = hipSetDevice(card);
    if (e != hipSuccess) { fail(why, "selecting card", e); return RAD_E_DEVICE; }

    const int64_t blocks_per_row = n_per_row / kBlock;
    if (nrow > INT64_MAX / n_per_row || nrow > INT64_MAX / blocks_per_row) return RAD_E_UNSUPPORTED;
    const int64_t blocks = nrow * blocks_per_row;
    const int64_t wg = (blocks + kBlocksPerWg - 1) / kBlocksPerWg;
    if (wg <= 0 || wg > INT32_MAX) return RAD_E_UNSUPPORTED;
    const int64_t row_bytes = (int64_t)ggml_row_size(type, n_per_row);
    if (row_bytes <= 0 || nrow > INT64_MAX / row_bytes ||
        (uint64_t)(nrow * n_per_row) > SIZE_MAX / sizeof(float))
        return RAD_E_UNSUPPORTED;
    const size_t in_bytes = (size_t)(nrow * n_per_row) * sizeof(float);
    const size_t out_bytes = (size_t)(nrow * row_bytes);
    const size_t imp_bytes = (size_t)n_per_row * sizeof(float);
    const size_t grid_bytes = (size_t)tb.grid_size * (type == GGML_TYPE_IQ2_XXS ? 8 : 4);
    const size_t map_bytes = (size_t)tb.map_size * sizeof(int);
    const size_t neigh_bytes = (size_t)tb.neighbours_size * sizeof(uint16_t);
    const size_t aux_bytes = grid_bytes + map_bytes + neigh_bytes + (imp ? imp_bytes : 0);

    PinnedBuf pin_in, pin_out, pin_aux;
    DevBuf<uint8_t> d_in, d_out, d_grid, d_map, d_neigh, d_imp;
    if (pin_in.alloc(in_bytes) || pin_out.alloc(out_bytes) || pin_aux.alloc(aux_bytes) ||
        d_in.alloc(in_bytes) || d_out.alloc(out_bytes) || d_grid.alloc(grid_bytes) ||
        d_map.alloc(map_bytes) || d_neigh.alloc(neigh_bytes) ||
        (imp && d_imp.alloc(imp_bytes))) {
        (void)hipGetLastError();
        fail(why, "allocating card buffers");
        return RAD_E_UNSUPPORTED;   /* host fallback */
    }

    std::memcpy(pin_in.p, src, in_bytes);
    uint8_t* aux_p = (uint8_t*)pin_aux.p;
    uint8_t* pin_grid = aux_p; aux_p += grid_bytes;
    uint8_t* pin_map = aux_p; aux_p += map_bytes;
    uint8_t* pin_neigh = aux_p; aux_p += neigh_bytes;
    uint8_t* pin_imp = imp ? aux_p : nullptr;
    std::memcpy(pin_grid, tb.grid, grid_bytes);
    std::memcpy(pin_map, tb.map, map_bytes);
    std::memcpy(pin_neigh, tb.neighbours, neigh_bytes);
    if (imp) std::memcpy(pin_imp, imp, imp_bytes);

    hipStream_t stream = nullptr;
    const char* err_msg = nullptr;
    {
        std::lock_guard<std::mutex> lk(hip_submit_mu());
        e = hipSetDevice(card);
        if (e != hipSuccess) { fail(why, "selecting card", e); return RAD_E_DEVICE; }
        e = hipStreamCreateWithFlags(&stream, hipStreamNonBlocking);
        if (e != hipSuccess) { fail(why, "creating stream", e); return RAD_E_DEVICE; }

        if ((e = hipMemcpyAsync(d_in.p, pin_in.p, in_bytes, hipMemcpyHostToDevice, stream)) != hipSuccess)
            err_msg = "copying rows to card";
        else if (imp && (e = hipMemcpyAsync(d_imp.p, pin_imp, imp_bytes, hipMemcpyHostToDevice, stream)) != hipSuccess)
            err_msg = "copying imatrix";
        else if ((e = hipMemcpyAsync(d_grid.p, pin_grid, grid_bytes, hipMemcpyHostToDevice, stream)) != hipSuccess)
            err_msg = "copying grid";
        else if ((e = hipMemcpyAsync(d_map.p, pin_map, map_bytes, hipMemcpyHostToDevice, stream)) != hipSuccess)
            err_msg = "copying grid map";
        else if ((e = hipMemcpyAsync(d_neigh.p, pin_neigh, neigh_bytes, hipMemcpyHostToDevice, stream)) != hipSuccess)
            err_msg = "copying neighbours";
        else {
            GgmlArgs a{};
            a.src = (const float *)d_in.p;
            a.dst = d_out.p;
            a.imp = imp ? (const float *)d_imp.p : nullptr;
            a.grid = d_grid.p;
            a.map = (const int *)d_map.p;
            a.neighbours = (const uint16_t *)d_neigh.p;
            a.nrow = nrow;
            a.n_per_row = n_per_row;
            a.nblocks_per_row = blocks_per_row;
            a.total_blocks = blocks;

            (void)hipGetLastError();
            if (type == GGML_TYPE_IQ2_XXS)
                hipLaunchKernelGGL(HIP_KERNEL_NAME(ggml_iq_xxs_kernel<false>), dim3((unsigned)wg),
                                   dim3(kWgThreads), 0, stream, a);
            else
                hipLaunchKernelGGL(HIP_KERNEL_NAME(ggml_iq_xxs_kernel<true>), dim3((unsigned)wg),
                                   dim3(kWgThreads), 0, stream, a);
            e = hipGetLastError();
            if (e != hipSuccess)
                err_msg = "launching kernel";
            else if ((e = hipMemcpyAsync(pin_out.p, d_out.p, out_bytes, hipMemcpyDeviceToHost, stream)) != hipSuccess)
                err_msg = "copying blocks back";
        }
    }
    if (err_msg) {
        fail(why, err_msg, e);
        (void)hipStreamSynchronize(stream);
        (void)hipStreamDestroy(stream);
        return RAD_E_DEVICE;
    }
    e = hipStreamSynchronize(stream);
    if (e != hipSuccess) {
        fail(why, "waiting for card", e);
        (void)hipStreamDestroy(stream);
        return RAD_E_DEVICE;
    }
    e = hipStreamDestroy(stream);
    if (e != hipSuccess) { fail(why, "destroying stream", e); return RAD_E_DEVICE; }
    std::memcpy(dst, pin_out.p, out_bytes);
    return RAD_OK;
}

}  /* namespace lq::ggml */
