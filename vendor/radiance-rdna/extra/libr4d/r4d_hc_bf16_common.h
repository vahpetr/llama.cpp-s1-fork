// r4d_hc_bf16_common.h -- shared constants, inline device helpers, and hidden cross-TU entry
// points between r4d_hc_bf16.hip (per-row / decode) and r4d_hc_bf16_tiled.hip (tiled / prefill).
#pragma once

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include "r4d.h"
#include "r4d_emit.h"
#include "r4d_gdn_args.h"
#include "r4d_common.h"
#include "r4d_chain.h"
#include "r4d_gdn_wmma.h"
#include "r4d_fwht.h"
#include "r4d_hc_fp8.h"
#include "r4d_q8.h"

namespace r4d_hc {

constexpr int  kWave        = 32;
constexpr int  kThreads     = 256;
constexpr int  kWaves       = kThreads / kWave;
constexpr int  kHcMax       = 8;      // streams; the reference refuses hc <= 1 and nothing needs > 8
constexpr int  kUpTB        = 128;    // channels a workgroup owns -- and one fp8 scale group
constexpr int  kFp8Grp      = 128;
constexpr int  kHcGTile     = 16;     // W_down columns a decode form G/S block owns
constexpr unsigned kHcGTilesMax = 192;
constexpr unsigned kHcSyncCtr   = 3 + kHcGTilesMax;
constexpr unsigned kMaxMixCtr   = 2048;

constexpr int  kTNT         = 64;
constexpr int  kTKT         = 64;
constexpr int  kTAP         = kTKT + 4;
constexpr long kTileMinRows = 64;
constexpr long kNdFuseRows  = 64;
constexpr long kDecMinRows  = 9;
constexpr long kFusedMaxRows = 8;
constexpr int  kWideRT      = 128;
constexpr int  kWideNT      = 112;
constexpr int  kWideCH      = 16;
constexpr int  kMidNT       = 32;
constexpr long kPf2MinRows  = 512;
constexpr long kMtpPrefillRows = 32;
constexpr float kRcpTop     = 0x1p120f;

__device__ __forceinline__ float sigmoidf_(float v) { return 1.0f / (1.0f + __expf(-v)); }
__device__ __forceinline__ float siluf_(float v)    { return v * sigmoidf_(v); }
__device__ __forceinline__ unsigned rcp_tie_dist(float r) {
    return (__float_as_uint(r) - 0x7fffu) & 0xffffu;
}
__device__ __forceinline__ float nbf(float v) { return bf2f(f2bf(v)); }

__device__ __forceinline__ uint4 f2bf8(const float (&f)[8]) {
    return make_uint4(f2bf2(f[0], f[1]), f2bf2(f[2], f[3]), f2bf2(f[4], f[5]), f2bf2(f[6], f[7]));
}
__device__ __forceinline__ void bf8_f(uint4 v, float (&f)[8]) {
    f[0] = bf16w_lo(v.x); f[1] = bf16w_hi(v.x); f[2] = bf16w_lo(v.y); f[3] = bf16w_hi(v.y);
    f[4] = bf16w_lo(v.z); f[5] = bf16w_hi(v.z); f[6] = bf16w_lo(v.w); f[7] = bf16w_hi(v.w);
}
__device__ __forceinline__ void bf8_f(r4d_u32x4 v, float (&f)[8]) {
    f[0] = bf16w_lo(v.x); f[1] = bf16w_hi(v.x); f[2] = bf16w_lo(v.y); f[3] = bf16w_hi(v.y);
    f[4] = bf16w_lo(v.z); f[5] = bf16w_hi(v.z); f[6] = bf16w_lo(v.w); f[7] = bf16w_hi(v.w);
}

typedef __attribute__((address_space(1))) const unsigned short* hc_gu16;
__device__ __forceinline__ uint32_t bfw(const unsigned short* p) { return *(hc_gu16)p; }
__device__ __forceinline__ float    bfw_f(uint32_t w)            { return __uint_as_float(w << 16); }

__device__ __forceinline__ void e4m3x8(uint32_t lo, uint32_t hi, float* f) {
    const v2f a = __builtin_amdgcn_cvt_pk_f32_fp8((int)lo, false);
    const v2f b = __builtin_amdgcn_cvt_pk_f32_fp8((int)lo, true);
    const v2f c = __builtin_amdgcn_cvt_pk_f32_fp8((int)hi, false);
    const v2f d = __builtin_amdgcn_cvt_pk_f32_fp8((int)hi, true);
    f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
    f[4] = c.x; f[5] = c.y; f[6] = d.x; f[7] = d.y;
}

__device__ __forceinline__ void bf16x8(const uint4& v, float* f) {
    const uint32_t w[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i]     = __uint_as_float(w[i] << 16);
        f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

__device__ __forceinline__ uint4 e4m3x8_bf16(const unsigned char* __restrict__ codes, float sc) {
    const uint2 c = *(const uint2*)codes;
    float f[8];
    e4m3x8(c.x, c.y, f);
#pragma unroll
    for (int e = 0; e < 8; ++e) f[e] *= sc;
    return f2bf8(f);
}

__device__ __forceinline__ float wave_sum(float v) { return r4d_wave_sum(v); }

__device__ __forceinline__ void hc_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

using hc_v4u = unsigned int __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 hc_nt_load_u4(const void* p) {
    const hc_v4u v = __builtin_nontemporal_load((const hc_v4u*)p);
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void hc_nt_store_u4(void* p, uint4 u) {
    const hc_v4u v = { u.x, u.y, u.z, u.w };
    __builtin_nontemporal_store(v, (hc_v4u*)p);
}

template <bool I8>
__device__ __forceinline__ void hc_rot_group(float* v, int lane, unsigned char* qg, float* sg) {
    r4d_fwht_wave<kUpTB>(v, lane);
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
    m = r4d_wave_max(m);
    constexpr float kTop = I8 ? 127.0f : 448.0f;
    const float sc = m > 0.0f ? m * (1.0f / kTop) : 1.0f;
    if (lane == 0) *sg = sc;
    const float inv = 1.0f / sc;
    if constexpr (I8) {
        unsigned b = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            b |= ((unsigned)(int)rintf(fminf(fmaxf(v[j] * inv, -127.0f), 127.0f)) & 0xFFu) << (8 * j);
        *(unsigned*)(qg + lane * 4) = b;
        return;
    }
    int pk = 0;
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[0] * inv, -448.0f), 448.0f),
                                         fminf(fmaxf(v[1] * inv, -448.0f), 448.0f), pk, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[2] * inv, -448.0f), 448.0f),
                                         fminf(fmaxf(v[3] * inv, -448.0f), 448.0f), pk, true);
    *(unsigned*)(qg + lane * 4) = (unsigned)pk;
}

__device__ __forceinline__ void hc_role_wait(unsigned int* __restrict__ sync, unsigned na,
                                             unsigned nb_all) {
    if (threadIdx.x == 0) {
        const unsigned long t0 = wall_clock64();
        while (__hip_atomic_load(&sync[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < na) {
            __builtin_amdgcn_s_sleep(1);
            if (wall_clock64() - t0 > 50000000ull) __builtin_trap();
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        if (__hip_atomic_fetch_add(&sync[2], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u
            == nb_all) {
            __hip_atomic_store(&sync[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&sync[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&sync[2], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
    r4d_chain_acquire(true);
}

__attribute__((visibility("hidden"))) unsigned int* hc_mix_ctr(RadStream s);
__attribute__((visibility("hidden"))) long long mtp_prefill_bytes(long long rows, long long n,
                                                                  long long hc);
__attribute__((visibility("hidden"))) long long hc_u_rows(long long M, long long lr, long long hc);
__attribute__((visibility("hidden"))) long long hc_part_bytes(long long M, long long lr,
                                                              long long HN, int decode_form);

__attribute__((visibility("hidden"))) int mtp_enter_tiled_run(
    const RadArgs* a, RadStream stream, bool f8, long long rows, long long n, long long hc,
    long long hrow, long long erow, long long xrow, long long fld, long long ngroup,
    float eps, float wadd,
    const RadTensor* h, const RadTensor* e, const RadTensor* wh, const RadTensor* we,
    const RadTensor* fch, const RadTensor* fce, const RadTensor* x);

__attribute__((visibility("hidden"))) int hc_read_tiled_run(
    const RadArgs* a, RadStream s, bool chain, bool f8, bool i8, bool any_q,
    int prefill_form, int decode_form,
    long long rows, long long n, long long hc, long long lr, long long HN,
    long long dld, long long uld, long long hrow, long long xrow, long long irow,
    long long qrow, long long srow, long long rqrow, long long rsrow,
    long long ubytes, long long fixed, float eps, float wadd,
    unsigned short* dbuf, float* scale, unsigned short* ubuf,
    const RadTensor* h, const RadTensor* w, const RadTensor* down, const RadTensor* up,
    const RadTensor* injw, const RadTensor* x, const RadTensor* inj,
    const RadTensor* q, const RadTensor* qs, const RadTensor* rq, const RadTensor* rqs,
    bool* out_fused);

}  // namespace r4d_hc
