/* r3d_quant_pow2_e4m3.hip -- NemoChonk's power-of-two E4M3 quantisers (libref/ref_sdsa.cpp), the
 * gfx11 copy of libr4d/r4d_quant_pow2_e4m3.hip. gfx11 has no v_cvt_pk_fp8_f32, so the codes go
 * through r3dh_fp8::cvt_pk_fp8_f32, the software encoder with that instruction's shape; with the
 * clamp in front the bytes are the instruction's (rad_gpu_fp8_wmma_gfx11.h). Otherwise unchanged:
 *
 *   r3d_rad_dsa_quant_pow2   dsa_quant: rows of n bf16 to E4M3 codes + one f32 scale a row (the
 *                            lightning indexer's q per (token, head) and k per token)
 *   r3d_rad_kv_store_fp8ds   kv_store_fp8ds: one K/V head into the 528-byte FP8 row
 *                            [K e4m3 | V e4m3 | f32 scale per 128-wide group]
 *   r3d_rad_kv_store_streamed_fp8ds
 *                            kv_store_streamed_fp8ds: same row bytes into both the host mirror
 *                            and resident ring slot (block_size == 1 only)
 *
 * All three are libref's bytes: the scale is ceil_pow2(max(amax, floor) / 448) from the f32 bits
 * ((u + 0x7FFFFF) & 0x7F800000), the quotient correctly rounded (__fdiv_rn: amax * (1/448) differs
 * when amax/448 is a power of two), and since the scale is a power of two x * (1/scale) is exact, so
 * the only rounding is the encoder's nearest-even on the clamped value. The clamp is also what
 * keeps the conversion from returning NaN for an out-of-range input (libr4d's r4d_q8.h).
 *
 * One wave a row (dsa_quant) or a 128-wide group (kv_store_fp8ds), amax by a wave butterfly. These
 * are bandwidth ops of a few hundred bytes a row; nothing here is worth an LDS stage.
 *
 * Differences from libref that a legal call never sees: a slot past the cache (libref refuses the
 * whole launch with RAD_E_SHAPE) stores nothing here, since a kernel cannot fail a launch after
 * reading device memory; and a NaN input codes as clamp's -448 rather than NaN.
 */
#include "r3dh_common.h"
#include "r3dh_args.h"
#include "r3dh_fp8_wmma.h"   /* cvt_pk_fp8_f32: gfx11 has no v_cvt_pk_fp8_f32 */
#include "r3dh_emit.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace {

constexpr float kE4m3Max = 448.0f;
constexpr int   kGroup   = 128;

__device__ __forceinline__ float ceil_pow2_bits(float x) {
    const uint32_t u = (__builtin_bit_cast(uint32_t, x) + 0x7FFFFFu) & 0x7F800000u;
    return __builtin_bit_cast(float, u);
}

/* scale and its inverse for a group's amax (libref group_scale) */
__device__ __forceinline__ float pow2_scale(float amax, float floor_amax, float* inv) {
    const float s = ceil_pow2_bits(__fdiv_rn(fmaxf(amax, floor_amax), kE4m3Max));
    *inv = s == 0.0f ? 0.0f : __fdiv_rn(1.0f, s);
    return s;
}

__device__ __forceinline__ float clamp448(float x) { return fminf(fmaxf(x, -kE4m3Max), kE4m3Max); }

/* four values to four E4M3 codes, little-endian in a dword */
__device__ __forceinline__ uint32_t code4(float a, float b, float c, float d, float inv) {
    int pk = r3dh_fp8::cvt_pk_fp8_f32(clamp448(a * inv), clamp448(b * inv), 0, false);
    pk = r3dh_fp8::cvt_pk_fp8_f32(clamp448(c * inv), clamp448(d * inv), pk, true);
    return (uint32_t)pk;
}
__device__ __forceinline__ uint8_t code1(float a, float inv) {
    return (uint8_t)(r3dh_fp8::cvt_pk_fp8_f32(clamp448(a * inv), 0.0f, 0, false) & 0xff);
}

/* libref's RowsOf: logical row i of a [rows, k * n] tensor read as k rows of n each */
struct Rows {
    long per, rs, piece;
    __host__ __device__ long off(long i) const { return (i / per) * rs + (i % per) * piece; }
};

/* Rows of n from a rank-2 or singleton-head rank-3 [M, 1, n] tensor, as libref's rows_of_n. */
long rows_of_n(const RadTensor* t, long n, Rows* r) {
    if (!t) return 0;
    if (t->rank == 3 && t->shape[0] >= 1 && t->shape[1] == 1 && t->shape[2] == n &&
        t->stride[2] == 1 && t->stride[0] >= n) {
        r->per = 1;
        r->rs = (long)t->stride[0];
        r->piece = n;
        return (long)t->shape[0];
    }
    if (t->rank != 2 || t->shape[0] < 1 || t->shape[1] < n || t->shape[1] % n ||
        t->stride[1] != 1 || t->stride[0] < t->shape[1])
        return 0;
    r->per = (long)(t->shape[1] / n);
    r->rs = (long)t->stride[0];
    r->piece = n;
    return (long)t->shape[0] * r->per;
}

/* ====================================================================== dsa_quant */

/* VEC: n % 128 == 0 with every row's x 8-byte and q 4-byte aligned, four values a lane a step;
 * otherwise one value a lane a step. */
template <bool VEC>
__global__ __launch_bounds__(128) void dsa_quant_pow2_kernel(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    Rows xr, Rows qr, Rows sr, int M, int n, float floor_amax) {
    const int lane = (int)threadIdx.x & 31;
    const int row  = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (row >= M) return;
    const uint16_t* xp = x + xr.off(row);
    uint8_t* qp = q + qr.off(row);
    float amax = 0.0f;
    if constexpr (VEC) {
        for (int d = lane * 4; d < n; d += 128) {
            const uint2 w = *(const uint2*)(xp + d);
            amax = fmaxf(amax, fabsf(__uint_as_float(w.x << 16)));
            amax = fmaxf(amax, fabsf(__uint_as_float(w.x & 0xffff0000u)));
            amax = fmaxf(amax, fabsf(__uint_as_float(w.y << 16)));
            amax = fmaxf(amax, fabsf(__uint_as_float(w.y & 0xffff0000u)));
        }
    } else {
        for (int d = lane; d < n; d += 32) amax = fmaxf(amax, fabsf(bf16_to_f32(xp[d])));
    }
    amax = r3dh_wave_max(amax);
    float inv = 0.0f;
    const float sc = pow2_scale(amax, floor_amax, &inv);
    if (lane == 0) s[sr.off(row)] = sc;
    if constexpr (VEC) {
        for (int d = lane * 4; d < n; d += 128) {
            const uint2 w = *(const uint2*)(xp + d);
            *(uint32_t*)(qp + d) = code4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u),
                                         __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u),
                                         inv);
        }
    } else {
        for (int d = lane; d < n; d += 32) qp[d] = code1(bf16_to_f32(xp[d]), inv);
    }
}

/* ====================================================================== kv_store_fp8ds */

template <class T> __device__ __forceinline__ float ld_val(const T* p, long i);
template <> __device__ __forceinline__ float ld_val<uint16_t>(const uint16_t* p, long i) {
    return bf16_to_f32(p[i]);
}
template <> __device__ __forceinline__ float ld_val<_Float16>(const _Float16* p, long i) {
    return (float)p[i];
}
template <> __device__ __forceinline__ float ld_val<float>(const float* p, long i) { return p[i]; }

/* One workgroup a token, a wave a 128-wide group (K's groups, then V's), each lane four values.
 * ALIGNED: the cache row's codes and scales can be written as dwords. */
template <class T, bool ALIGNED>
__global__ __launch_bounds__(128) void kv_store_fp8ds_kernel(
    const T* __restrict__ k, const T* __restrict__ v, const void* __restrict__ sm, int sm64,
    uint8_t* __restrict__ kv, Rows kr, Rows vr, long sm_s, int D, int bs, long slots,
    long kv_p, long kv_t) {
    const int lane = (int)threadIdx.x & 31, wave = (int)threadIdx.x >> 5;
    const long t = blockIdx.x;
    const long sl = sm64 ? ((const int64_t*)sm)[t * sm_s] : (long)((const int32_t*)sm)[t * sm_s];
    if (sl < 0 || sl >= slots) return;
    uint8_t* dst = kv + (sl / bs) * kv_p + (sl % bs) * kv_t;
    const int groups = 2 * D / kGroup, half = groups / 2;
    for (int g = wave; g < groups; g += 4) {
        const bool is_v = g >= half;
        const T* src = (is_v ? v + vr.off(t) : k + kr.off(t)) + (long)(g % half) * kGroup + lane * 4;
        const float a = ld_val(src, 0), b = ld_val(src, 1), c = ld_val(src, 2), d = ld_val(src, 3);
        const float amax = r3dh_wave_max(fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d))));
        float inv = 0.0f;
        const float sc = pow2_scale(amax, 0.0f, &inv);
        const uint32_t w = code4(a, b, c, d, inv);
        uint8_t* cp = dst + g * kGroup + lane * 4;
        uint8_t* sp = dst + 2 * D + 4 * g;
        if constexpr (ALIGNED) {
            *(uint32_t*)cp = w;
            if (lane == 0) *(float*)sp = sc;
        } else {
            cp[0] = (uint8_t)w; cp[1] = (uint8_t)(w >> 8); cp[2] = (uint8_t)(w >> 16);
            cp[3] = (uint8_t)(w >> 24);
            if (lane == 0) {
                const uint32_t sb = __float_as_uint(sc);
                sp[0] = (uint8_t)sb; sp[1] = (uint8_t)(sb >> 8); sp[2] = (uint8_t)(sb >> 16);
                sp[3] = (uint8_t)(sb >> 24);
            }
        }
    }
}

/* The same row bytes written to both streamed planes. The host mirror is addressed by the token's
 * block identity and is always written; the ring is written only when the residency map names a
 * slot. Quantization happens once, so both rows are byte-identical to kv_store_fp8ds. */
template <class T, bool AL>
__global__ __launch_bounds__(128) void kv_store_streamed_fp8ds_kernel(
    const T* __restrict__ k, const T* __restrict__ v, const int32_t* __restrict__ sm,
    uint8_t* __restrict__ kv, int32_t* __restrict__ res, uint8_t* __restrict__ host,
    int32_t* __restrict__ sb, Rows kr, Rows vr, int M, int D, int bs, long blocks,
    long slots, long kv_p, long kv_t, long h_p) {
    const int lane = (int)threadIdx.x & 31, wave = (int)threadIdx.x >> 5;
    const long t = (long)blockIdx.x;
    if (t >= (long)M) return;
    const int32_t sl = sm[t];
    if (sl < 0) return;
    const long blk = (long)((uint32_t)sl / (uint32_t)bs), off = (long)((uint32_t)sl % (uint32_t)bs);
    if (blk >= blocks) return;

    uint8_t* const m = host + blk * h_p + off * (long)(2 * D + 4 * (2 * D / kGroup));
    __shared__ int32_t s_rs;
    if (threadIdx.x == 0) {
        int32_t rs = res[blk];
        if (sb)
            rs = r3d_kv_stream_claim(res, sb, (uint32_t)blk, (uint32_t)slots,
                                     rs, r3d_kv_stream_first(sm, (uint32_t)t, sl, (uint32_t)off));
        s_rs = rs;
    }
    __syncthreads();
    const int32_t rs = s_rs;
    uint8_t* const c = (rs >= 0 && (uint32_t)rs < (uint32_t)slots)
                           ? kv + (long)rs * kv_p + off * kv_t : nullptr;

    const int groups = 2 * D / kGroup, half = groups / 2;
    for (int g = wave; g < groups; g += 4) {
        const bool is_v = g >= half;
        const T* src = (is_v ? v + vr.off(t) : k + kr.off(t)) + (long)(g % half) * kGroup + lane * 4;
        const float a = ld_val(src, 0), b = ld_val(src, 1), cv = ld_val(src, 2), d = ld_val(src, 3);
        const float amax = r3dh_wave_max(fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(cv), fabsf(d))));
        float inv = 0.0f;
        const float sc = pow2_scale(amax, 0.0f, &inv);
        const uint32_t w = code4(a, b, cv, d, inv);
        auto put = [&](uint8_t* dst) {
            uint8_t* cp = dst + g * kGroup + lane * 4;
            uint8_t* sp = dst + 2 * D + 4 * g;
            if constexpr (AL) {
                *(uint32_t*)cp = w;
                if (!lane) *(float*)sp = sc;
            } else {
                __builtin_memcpy(cp, &w, 4);
                if (!lane) __builtin_memcpy(sp, &sc, 4);
            }
        };
        put(m);
        if (c) put(c);
    }
}

} /* namespace */

extern "C" int r3d_rad_dsa_quant_pow2(const RadArgs* a, RadStream s) {
    const RadTensor* x  = r3dh_opt(a, 0);
    const RadTensor* q  = r3dh_opt(a, 1);
    const RadTensor* sc = r3dh_opt(a, 2);
    if (!x || !q || !sc) return R3DH_NO(RAD_E_INVAL);
    const long n = (long)r3dh_geti_or(a, "n", 0);
    const double fl = r3dh_getf(a, "floor", 0.0);
    if (n < 1 || n > 4096 || !std::isfinite(fl) || fl < 0.0) return R3DH_NO(RAD_E_SHAPE);
    if (x->dtype != RAD_BF16 || q->dtype != RAD_F8E4M3 || sc->dtype != RAD_F32)
        return R3DH_NO(RAD_E_DTYPE);
    Rows xr{}, qr{}, sr{};
    const long xn = rows_of_n(x, n, &xr), qn = rows_of_n(q, n, &qr), sn = rows_of_n(sc, 1, &sr);
    if (xn < 1 || qn < xn || sn < xn) return R3DH_NO(RAD_E_SHAPE);
    const long M = std::min<long>(xn, (long)r3dh_geti_or(a, "M", xn));
    if (M < 1 || M > (long)INT_MAX - 3) return R3DH_NO(RAD_E_SHAPE);
    const bool vec = n % 128 == 0 && ((uintptr_t)x->data & 7) == 0 && xr.rs % 4 == 0 &&
                     xr.piece % 4 == 0 && ((uintptr_t)q->data & 3) == 0 && qr.rs % 4 == 0 &&
                     qr.piece % 4 == 0;
    const dim3 grid((unsigned)((M + 3) / 4));
    if (vec)
        return R3DH_EMIT(s, dsa_quant_pow2_kernel<true>, grid, dim3(128), 0,
                        (const uint16_t*)x->data, (uint8_t*)q->data, (float*)sc->data, xr, qr, sr,
                        (int)M, (int)n, (float)fl);
    return R3DH_EMIT(s, dsa_quant_pow2_kernel<false>, grid, dim3(128), 0,
                    (const uint16_t*)x->data, (uint8_t*)q->data, (float*)sc->data, xr, qr, sr,
                    (int)M, (int)n, (float)fl);
}

extern "C" int r3d_rad_kv_store_fp8ds(const RadArgs* a, RadStream s) {
    const RadTensor* k  = r3dh_opt(a, 0);
    const RadTensor* v  = r3dh_opt(a, 1);
    const RadTensor* sm = r3dh_opt(a, 2);
    const RadTensor* kv = r3dh_opt(a, 3);
    if (!k || !v || !sm || !kv) return R3DH_NO(RAD_E_INVAL);
    const long D = (long)r3dh_geti_or(a, "head_dim", 0), bs = (long)r3dh_geti_or(a, "block_size", 0);
    if (D < kGroup || D % kGroup || D > 32 * kGroup || bs < 1) return R3DH_NO(RAD_E_SHAPE);
    if ((k->dtype != RAD_BF16 && k->dtype != RAD_F16 && k->dtype != RAD_F32) || v->dtype != k->dtype)
        return R3DH_NO(RAD_E_DTYPE);
    if (kv->dtype != RAD_U8 || (sm->dtype != RAD_I32 && sm->dtype != RAD_I64))
        return R3DH_NO(RAD_E_DTYPE);
    const long groups = 2 * D / kGroup, row = 2 * D + 4 * groups;
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] < row || kv->stride[3] != 1 || kv->stride[2] < row ||
        kv->stride[0] < bs * kv->stride[2])
        return R3DH_NO(RAD_E_SHAPE);
    if (sm->rank < 1) return R3DH_NO(RAD_E_SHAPE);
    /* the slot map is read as a vector: libref reads it linearly (offlin), so require rank 1 or a
     * contiguous trailing axis */
    long M_t = 1;
    for (uint32_t i = 0; i < sm->rank; ++i) M_t *= (long)sm->shape[i];
    if (sm->rank != 1 && sm->stride[sm->rank - 1] != 1) return R3DH_NO(RAD_E_SHAPE);
    for (int i = (int)sm->rank - 2; i >= 0; --i)
        if (sm->stride[i] != sm->stride[i + 1] * sm->shape[i + 1]) return R3DH_NO(RAD_E_SHAPE);
    const long M = std::min<long>(M_t, (long)r3dh_geti_or(a, "M", M_t));
    if (M < 1 || M > INT_MAX) return R3DH_NO(RAD_E_SHAPE);
    Rows kr{}, vr{};
    if (rows_of_n(k, D, &kr) < M || rows_of_n(v, D, &vr) < M) return R3DH_NO(RAD_E_SHAPE);
    const long sm_s = (long)sm->stride[sm->rank - 1];
    const long slots = (long)kv->shape[0] * bs;
    const bool al = ((uintptr_t)kv->data & 3) == 0 && kv->stride[0] % 4 == 0 && kv->stride[2] % 4 == 0;
    const int sm64 = sm->dtype == RAD_I64;
    auto go = [&](auto tag, auto alt) -> int {
        using T = decltype(tag);
        constexpr bool AL = decltype(alt)::value;
        return R3DH_EMIT(s, (kv_store_fp8ds_kernel<T, AL>), dim3((unsigned)M), dim3(128), 0,
                        (const T*)k->data, (const T*)v->data, (const void*)sm->data, sm64,
                        (uint8_t*)kv->data, kr, vr, sm_s, (int)D, (int)bs, slots,
                        (long)kv->stride[0], (long)kv->stride[2]);
    };
    using AT = std::true_type;
    using AF = std::false_type;
    if (k->dtype == RAD_BF16) return al ? go(uint16_t{}, AT{}) : go(uint16_t{}, AF{});
    if (k->dtype == RAD_F16) return al ? go(_Float16{}, AT{}) : go(_Float16{}, AF{});
    return al ? go(float{}, AT{}) : go(float{}, AF{});
}

extern "C" int r3d_rad_kv_store_streamed_fp8ds(const RadArgs* a, RadStream s) {
    const RadTensor* k  = r3dh_opt(a, 0);
    const RadTensor* v  = r3dh_opt(a, 1);
    const RadTensor* sm = r3dh_opt(a, 2);
    const RadTensor* kv = r3dh_opt(a, 3);
    const RadTensor* res = r3dh_opt(a, 4);
    const RadTensor* host = r3dh_opt(a, 5);
    const RadTensor* sb = r3dh_opt(a, 6);
    if (!k || !v || !sm || !kv || !res || !host) return R3DH_NO(RAD_E_INVAL);

    const long D = (long)r3dh_geti_or(a, "head_dim", 0);
    const long nkv = (long)r3dh_geti_or(a, "n_head_kv", 1);
    const long bs = (long)r3dh_geti_or(a, "block_size", 0);
    const long rope_dim = (long)r3dh_geti_or(a, "rope_dim", 0);
    if (rope_dim != 0) return R3DH_NO(RAD_E_UNSUPPORTED);
    // Single-token pages match core/kvstream/plan.cpp and avoid cross-workgroup
    // multi-token residency claim races.
    if (D < kGroup || D % kGroup || D > 32 * kGroup || nkv != 1 || bs != 1)
        return R3DH_NO(RAD_E_SHAPE);
    if ((k->dtype != RAD_BF16 && k->dtype != RAD_F16 && k->dtype != RAD_F32) ||
        v->dtype != k->dtype || sm->dtype != RAD_I32 || kv->dtype != RAD_U8 ||
        res->dtype != RAD_I32 || host->dtype != RAD_U8 || (sb && sb->dtype != RAD_I32))
        return R3DH_NO(RAD_E_DTYPE);

    const unsigned kv_align = k->dtype == RAD_F32 ? 4u : 2u;
    if (!r3dh_aligned(k->data, kv_align) || !r3dh_aligned(v->data, kv_align) ||
        !r3dh_aligned(sm->data, 4u) || !r3dh_aligned(res->data, 4u) ||
        (sb && !r3dh_aligned(sb->data, 4u)))
        return R3DH_NO(RAD_E_STRIDE);

    const long groups = 2 * D / kGroup, row = 2 * D + 4 * groups;
    const long h_row = row * bs;
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] != row || kv->stride[3] != 1 || kv->stride[2] != row ||
        kv->stride[0] != bs * row)
        return R3DH_NO(RAD_E_SHAPE);
    if (res->rank != 1 || !r3dh_contig(res) || host->rank != 2 || !r3dh_contig(host) ||
        host->shape[0] < 1 || host->shape[1] != h_row || host->stride[0] != h_row)
        return R3DH_NO(RAD_E_SHAPE);
    if (sm->rank != 1 || !r3dh_contig(sm)) return R3DH_NO(RAD_E_SHAPE);

    const long M = std::min<long>(r3dh_numel(sm), (long)r3dh_geti_or(a, "M", r3dh_numel(sm)));
    if (M < 1 || M > (long)(UINT32_MAX / 128u)) return R3DH_NO(RAD_E_SHAPE);
    Rows kr{}, vr{};
    if (rows_of_n(k, (int)D, &kr) < M || rows_of_n(v, (int)D, &vr) < M)
        return R3DH_NO(RAD_E_SHAPE);

    const long blocks = (long)host->shape[0], slots = (long)kv->shape[0];
    if (slots > INT_MAX || r3dh_numel(res) < blocks ||
        (sb && (sb->rank != 1 || !r3dh_contig(sb) || r3dh_numel(sb) < slots)))
        return R3DH_NO(RAD_E_SHAPE);

    const bool al = ((uintptr_t)kv->data & 3) == 0 && ((uintptr_t)host->data & 3) == 0 &&
                    kv->stride[0] % 4 == 0 && kv->stride[2] % 4 == 0;
    const dim3 grid((unsigned)M);
    auto go = [&](auto tag, auto alt) -> int {
        using T = decltype(tag);
        constexpr bool AL = decltype(alt)::value;
        return R3DH_EMIT(s, (kv_store_streamed_fp8ds_kernel<T, AL>), grid, dim3(128), 0,
                        (const T*)k->data, (const T*)v->data, (const int32_t*)sm->data,
                        (uint8_t*)kv->data, (int32_t*)res->data, (uint8_t*)host->data,
                        (int32_t*)(sb ? sb->data : nullptr), kr, vr, (int)M, (int)D, (int)bs,
                        blocks, slots, (long)kv->stride[0], (long)kv->stride[2], h_row);
    };
    using AT = std::true_type;
    using AF = std::false_type;
    if (k->dtype == RAD_BF16) return al ? go(uint16_t{}, AT{}) : go(uint16_t{}, AF{});
    if (k->dtype == RAD_F16) return al ? go(_Float16{}, AT{}) : go(_Float16{}, AF{});
    return al ? go(float{}, AT{}) : go(float{}, AF{});
}
