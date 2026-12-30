#include <hip/hip_runtime.h>
#include "gen_common.h"
#include "gen_chain.h"
#include "gen_fwht.h"
#include <climits>

__device__ __forceinline__ uint32_t gen_e4m3_pack4(float a, float b, float c, float d, float inv) {
    return gen_f32_to_e4m3(a * inv) | (gen_f32_to_e4m3(b * inv) << 8) |
           (gen_f32_to_e4m3(c * inv) << 16) | (gen_f32_to_e4m3(d * inv) << 24);
}

namespace {
__device__ __forceinline__ void dsa_query_body(const uint16_t* x, uint8_t* q, float* scale,
                                               long xp, long qp, long sp, int rows) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= rows) return;
    float v[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) v[d] = bf16_to_f32(x[(long)r * xp + lane * 4 + d]);
    gen_fwht_wave<128>(v, lane);
    float am = 1e-4f;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        v[d] = bf16_to_f32(f32_to_bf16(v[d] * 0.08838834764831845f));
        am = fmaxf(am, fabsf(v[d]));
    }
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) am = fmaxf(am, __shfl_xor(am, mask, 32));
    float sc = 1.0f, inv = 0.0f;
    if (isfinite(am)) {
        const float q = am * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(q);
        const uint32_t e = (bits & 0x7f800000u) + ((bits & 0x7fffffu) ? 0x800000u : 0u);
        if (e > 0u && e <= 0x7f000000u) {
            sc = __uint_as_float(e);
            inv = 1.0f / sc;
        }
    }
    if (!lane) scale[(long)r * sp] = sc;
    const uint32_t packed = gen_e4m3_pack4(v[0], v[1], v[2], v[3], inv);
    uint8_t* dst = q + (long)r * qp + lane * 4;
    if (((uintptr_t)dst & 3) == 0)
        *(uint32_t*)dst = packed;
    else {
#pragma unroll
        for (int d = 0; d < 4; ++d) dst[d] = (uint8_t)(packed >> (8 * d));
    }
}
template <class CH = GenUnchained>
__global__ void dsa_query_kernel(const uint16_t* x, uint8_t* q, float* scale, long xp, long qp,
                                 long sp, int rows) {
    if constexpr (CH::on) gen_chain_wait();
    dsa_query_body(x, q, scale, xp, qp, sp, rows);
    if constexpr (CH::on) gen_chain_done();
}
int query_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    RadTensor x = a->t[0];
    const auto &q = a->t[1], &s = a->t[2];
    if (x.dtype != RAD_BF16 || q.dtype != RAD_F8E4M3 || s.dtype != RAD_F32) return RAD_E_DTYPE;
    if (!x.data || !q.data || !s.data) return RAD_E_INVAL;
    if (gen_geti_or(a, "n", 0) != 128) return RAD_E_SHAPE;
    if (x.rank == 2 && x.shape[1] > 128 && x.shape[1] % 128 == 0 && x.stride[1] == 1 &&
        x.stride[0] == x.shape[1]) {
        x.shape[0] *= x.shape[1] / 128;
        x.shape[1] = 128;
        x.stride[0] = 128;
    }
    if (x.rank != 2 || q.rank != 2 || s.rank != 2 ||
        x.shape[0] < 1 || x.shape[0] > INT_MAX - 3 || x.shape[1] != 128 ||
        q.shape[0] != x.shape[0] || q.shape[1] != 128 || s.shape[0] != x.shape[0] ||
        s.shape[1] != 1 || x.stride[1] != 1 || q.stride[1] != 1 || s.stride[1] != 1 ||
        x.stride[0] < 128 || q.stride[0] < 128 || s.stride[0] < 1)
        return RAD_E_SHAPE;
    /* Chain at decode/verify heights (up to 32 tokens x 64 index heads = 2048 rows). */
    const bool chain = gen_geti_or(a, "chain", 0) != 0 && x.shape[0] <= 2048;
    return GEN_EMIT(stream,
                    (chain ? dsa_query_kernel<r4dchain> : dsa_query_kernel<GenUnchained>),
                    dim3((x.shape[0] + 3) / 4), dim3(128), 0,
                    (const uint16_t*)x.data, (uint8_t*)q.data, (float*)s.data, x.stride[0],
                    q.stride[0], s.stride[0], (int)x.shape[0]);
}

/* One wave per pool: all softmax channels and the full Hadamard stay in registers. */
__device__ __forceinline__ void dsa_pool_body(const uint16_t* kg, const float* ape, uint8_t* q,
                                              float* scale, const int* page, uint8_t* cache,
                                              long kp, long ap, long qp, long sp, long pp, long cp,
                                              int rows, int pages) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= rows) return;
    float v[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const int col = lane * 4 + d;
        float g[4], mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            g[j] = bf16_to_f32(kg[((long)r * 4 + j) * kp + 128 + col]) + ape[(long)j * ap + col];
            mx = fmaxf(mx, g[j]);
        }
        float num = 0, den = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p = isinf(mx) ? ((mx > 0.0f && g[j] == mx) ? 1.0f : 0.0f) : expf(g[j] - mx);
            num += p * bf16_to_f32(kg[((long)r * 4 + j) * kp + col]);
            den += p;
        }
        v[d] = bf16_to_f32(f32_to_bf16(den > 0.0f ? num / den : 0.0f));
    }
    gen_fwht_wave<128>(v, lane);
    float am = 1e-4f;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        v[d] = bf16_to_f32(f32_to_bf16(v[d] * 0.08838834764831845f));
        am = fmaxf(am, fabsf(v[d]));
    }
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) am = fmaxf(am, __shfl_xor(am, mask, 32));
    float sc = 1.0f, inv = 0.0f;
    if (isfinite(am)) {
        const float q = am * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(q);
        const uint32_t e = (bits & 0x7f800000u) + ((bits & 0x7fffffu) ? 0x800000u : 0u);
        if (e > 0u && e <= 0x7f000000u) {
            sc = __uint_as_float(e);
            inv = 1.0f / sc;
        }
    }
    if (!lane) scale[(long)r * sp] = sc;
    const uint32_t packed = gen_e4m3_pack4(v[0], v[1], v[2], v[3], inv);
    uint8_t* dst = q + (long)r * qp + lane * 4;
    if (((uintptr_t)dst & 3) == 0)
        *(uint32_t*)dst = packed;
    else {
#pragma unroll
        for (int d = 0; d < 4; ++d) dst[d] = (uint8_t)(packed >> (8 * d));
    }
    if (cache) {
        const int p = page[(long)r * pp];
        if (p >= 0 && p < pages) {
            uint8_t* out = cache + (long)p * cp;
            *(uint32_t*)(out + lane * 4) = packed;
            if (!lane) *(float*)(out + 128) = sc;
        }
    }
}
template <class CH = GenUnchained>
__global__ void dsa_pool_kernel(const uint16_t* kg, const float* ape, uint8_t* q, float* scale,
                                const int* page, uint8_t* cache, long kp, long ap, long qp, long sp,
                                long pp, long cp, int rows, int pages) {
    if constexpr (CH::on) gen_chain_wait();
    dsa_pool_body(kg, ape, q, scale, page, cache, kp, ap, qp, sp, pp, cp, rows, pages);
    if constexpr (CH::on) gen_chain_done();
}
int pool_body(const RadArgs* a, RadStream stream) {
    if (gen_geti_or(a, "block_size", 4) != 4) return RAD_E_SHAPE;
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const auto &kg = a->t[0], &ape = a->t[1], &q = a->t[2], &s = a->t[3];
    const auto *page = rad_arg_in(a, 4), *cache = rad_arg_in(a, 5);
    if ((page != nullptr) != (cache != nullptr)) return RAD_E_INVAL;
    if (cache &&
        (page->dtype != RAD_I32 || page->rank != 1 || page->shape[0] != q.shape[0] ||
         page->stride[0] < 1 || cache->dtype != RAD_U8 || cache->rank != 4 || cache->shape[0] < 1 ||
         cache->shape[0] > INT_MAX || cache->shape[1] != 1 || cache->shape[2] != 4 ||
         cache->shape[3] != 34 || cache->stride[3] != 1 || cache->stride[2] != 34 ||
         cache->stride[0] < 136 || cache->stride[0] % 4 || ((uintptr_t)cache->data & 3)))
        return RAD_E_SHAPE;
    if (kg.dtype != RAD_BF16 || ape.dtype != RAD_F32 || q.dtype != RAD_F8E4M3 || s.dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (gen_geti_or(a, "n", 0) != 128 || gen_geti_or(a, "ratio", 0) != 4 || kg.rank != 2 ||
        ape.rank != 2 || q.rank != 2 || s.rank != 2 || !kg.data || !ape.data || !q.data ||
        !s.data || q.shape[0] < 1 || q.shape[0] > INT_MAX / 4 || kg.shape[0] != q.shape[0] * 4 ||
        kg.shape[1] != 256 || ape.shape[0] != 4 || ape.shape[1] != 128 || q.shape[1] != 128 ||
        s.shape[0] != q.shape[0] || s.shape[1] != 1 || kg.stride[1] != 1 || ape.stride[1] != 1 ||
        q.stride[1] != 1 || s.stride[1] != 1 || kg.stride[0] < 256 || ape.stride[0] < 128 ||
        q.stride[0] < 128 || s.stride[0] < 1)
        return RAD_E_SHAPE;
    const bool chain = gen_geti_or(a, "chain", 0) != 0 && gen_chain_rows_ok(q.shape[0]);
    return GEN_EMIT(
        stream, (chain ? dsa_pool_kernel<r4dchain> : dsa_pool_kernel<GenUnchained>),
        dim3((q.shape[0] + 3) / 4), dim3(128), 0, (const uint16_t*)kg.data,
        (const float*)ape.data, (uint8_t*)q.data, (float*)s.data,
        page ? (const int*)page->data : nullptr, cache ? (uint8_t*)cache->data : nullptr,
        kg.stride[0], ape.stride[0], q.stride[0], s.stride[0], page ? page->stride[0] : 0,
        cache ? cache->stride[0] : 0, (int)q.shape[0], cache ? (int)cache->shape[0] : 0);
}
}
extern "C" int gen_rad_dsa_pool(const RadArgs* a, RadStream stream) { return pool_body(a, stream); }
extern "C" int gen_rad_dsa_query(const RadArgs* a, RadStream stream) {
    return query_body(a, stream);
}
