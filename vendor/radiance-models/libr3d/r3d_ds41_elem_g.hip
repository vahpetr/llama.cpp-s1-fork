// R3D -- DeepSeek-V4.1's elem ops, worker G-tail's ledger, ported from libr4d/r4d_ds41_elem.hip.
// This part of the family: stream_gate_add (batch D1), the quant_roundtrip bodies (batch D2,
// landed bitwise against libref's ref_quant_roundtrip), the rope_rows_roundtrip bodies (batch
// D2b, the fused chains) and the two router bodies (batch D3). Batch D2c (rmsnorm_rope_roundtrip)
// is ESCALATED, not landed -- see the notes' STOP POINT #8 entry.
//
// FILE NAMING (disclosed per the STOP POINT #4 collision note): port2/h-mla-ds41 already owns
// libr3d/r3d_ds41_elem.hip with worker H's eight OTHER ds41 bodies (token_map, ds41_rope_rows,
// ds41_vit_rope2d, ds41_pack3x3, ds41_span_rows, embed_lookup_planes, entry_store, softmax_pool,
// plus the mHC family). None of the nine g-tail rows is in that file, and the two branches merge
// at integration, so this slice takes a distinct name -- r3d_ds41_elem_g.hip -- and stays additive
// instead of colliding on r3d_ds41_elem.hip. Same class as the #937/#944 rebase surfaces.
//
// Two deliberate departures from the r4d source, both the style ref port2/h-mla-ds41's own calls:
//  * The chained-launch path (the CH template, R4D_CH_EMIT, r4d_chain_wait/done, the "chain" arg)
//    is dropped: the r3d plugin does not issue chained launches. The kernels' bodies are unchanged;
//    the plain launch is what runs.
//  * stream_gate's sigmoid exp is the double routine rounded once (ds_exp_ref's form) rather than
//    r4d's float-float fast table. r4d's table is documented bit-for-bit identical to the double
//    routine for every input (checked exhaustively on gfx1201 over all 2^32 floats), so the results
//    are the same bits; the fast table is a gfx1201 FP64-rate optimisation gfx11 (1/16 FP64) does
//    not need at one exp per (row, stream).
#include "r3d.h"
#include "r3d_args.h"
#include "r3d_common.h"
#include "r3d_codecs.h"
#include "r3d_launch.h"
#include "r3d_plugin.h"

#include <hip/hip_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

/* The launch r4d_emit gives: status from hipGetLastError, returned straight from the body. */
#define ELEM_EMIT(stream, kern, grid, block, ...)                                             \
    do {                                                                                       \
        kern<<<grid, block, 0, (hipStream_t)stream>>>(__VA_ARGS__);                            \
        if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;                              \
    } while (0)

/* ==================================================================== libref's scalar rules */

// rad_f32_to_bf16 (abi/rad_plugin.h): round to nearest even, a NaN quieted rather than rounded.
__device__ __forceinline__ uint16_t ds_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float ds_bf(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }

// std::max(a, b) as libstdc++ evaluates it (a NaN `b` is dropped by max, which fmaxf would not
// reproduce).
__device__ __forceinline__ float ds_max(float a, float b) { return (a < b) ? b : a; }

// The double routine rounded once, as libref's contract states them. (r4d's float-float fast
// table is bit-for-bit this for every input; see the header note.)
__device__ __forceinline__ float ds_exp(float x) { return (float)exp((double)x); }

// std::max(a, b) and std::clamp as libstdc++ evaluates them (a NaN `b` is dropped by max, kept by
// clamp), which fmaxf/fminf would not reproduce.
__device__ __forceinline__ float ds_clamp(float v, float lo, float hi) {
    return v < lo ? lo : (hi < v ? hi : v);
}

// rad_fp8e4m3_to_f32.
__device__ __forceinline__ float ds_e4m3(uint32_t b) {
    const uint32_t s = (b >> 7) << 31;
    const uint32_t e = (b >> 3) & 0xfu;
    uint32_t m = b & 0x7u, u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            int sh = 0;
            while (!(m & 0x8u)) { m <<= 1; ++sh; }
            m &= 0x7u;
            u = s | ((uint32_t)(127 - 6 - sh) << 23) | (m << 20);
        }
    } else if (e == 0xfu && m == 0x7u) {
        u = s | 0x7fc00000u;
    } else {
        u = s | ((e - 7u + 127u) << 23) | (m << 20);
    }
    return __uint_as_float(u);
}

// rad_f32_to_fp8e4m3: RNE, saturating at 448, NaN to 0x7f.
__device__ __forceinline__ uint32_t ds_to_e4m3(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t s = (u >> 24) & 0x80u;
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return s | 0x7fu;
    if (a >= 0x43e00000u) return s | 0x7eu;
    const int e = (int)(a >> 23) - 127;
    uint32_t m = a & 0x7fffffu;
    if (e < -10) return s;
    if (e < -6) {
        const int sh = -6 - e + 20;
        m |= 0x800000u;
        const uint32_t lo = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        uint32_t q = m >> sh;
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return s | q;
    }
    uint32_t q = m >> 20;
    const uint32_t lo = m & 0xfffffu;
    int ee = e + 7;
    if (lo > 0x80000u || (lo == 0x80000u && (q & 1u))) ++q;
    if (q == 0x8u) { q = 0; ++ee; }
    if (ee > 15 || (ee == 15 && q >= 7u)) return s | 0x7eu;
    return s | ((uint32_t)ee << 3) | q;
}

/* ==================================================================== host-side operand checks */

// An index operand read as libref's offlin(t, m): element m at m * step. Contiguous, or one
// non-unit axis with its stride. (Back with its first user: fz_rope_args reads positions.)
bool lin_step(const RadTensor& t, long* step) {
    if (!t.data || t.rank == 0) return false;
    if (rad_tensor_is_contiguous(&t)) { *step = 1; return true; }
    int nd = 0, d = 0;
    for (uint32_t i = 0; i < t.rank; ++i)
        if (t.shape[i] != 1) { ++nd; d = (int)i; }
    if (nd != 1) return false;
    *step = (long)t.stride[d];
    return true;
}
// [rows, cols] with a unit inner stride; the row pitch is stride[0].
bool mat(const RadTensor& t, uint32_t dt, long rows, long cols) {
    return t.data && t.dtype == dt && t.rank == 2 && t.shape[0] == rows && t.shape[1] == cols &&
           t.stride[1] == 1 && t.stride[0] >= cols;
}
long last_stride(const RadTensor& t) { return t.rank ? (long)t.stride[t.rank - 1] : 1; }
unsigned grid_rows(long rows) { return (unsigned)(rows < 65535 ? rows : 65535); }

/* ==================================================================== stream_gate_add
 * One workgroup a (row, stream): the three sums over the stream's n values (a lane's strided
 * partial, the wave butterfly, the eight waves in order), the gate on one lane, then the write.
 * The reduction's order is this kernel's own (r4d_wave_sum is r3d_common.h's wave_sum, the same
 * DPP butterfly in the same order); libref's serial f32 sum is a different rounding, so the row
 * is a tolerance contract, checked as such in the selftest's value section. */

__global__ __launch_bounds__(256) void stream_gate_kernel(const uint16_t* h, long hp,
                                                          const uint16_t* k, long kp,
                                                          const uint16_t* v, long vp,
                                                          const float* w, long wst, uint16_t* out,
                                                          long op, int n, long rows, float eps,
                                                          float ge, const int32_t* mask) {
    __shared__ float red[3][8];
    __shared__ float gate_s;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, s = blockIdx.x;
    const float* ws = w + (long)s * n * wst;
    for (long r = blockIdx.y; r < rows; r += gridDim.y) {
        /* Image-span rows (mask != 0) take no Engram update: the reference zeros that gate. */
        if (mask && mask[r]) {
            const uint16_t* src = h + r * hp + (long)s * n;
            uint16_t* dst = out + r * op + (long)s * n;
            for (int i = tid; i < n; i += 256) dst[i] = src[i];
            continue;
        }
        const uint16_t* hr = h + r * hp + (long)s * n;
        const uint16_t* kr = k + r * kp + (long)s * n;
        float sh = 0, sk = 0, dot = 0;
        for (int i = tid; i < n; i += 256) {
            const float hv = ds_bf(hr[i]), kv = ds_bf(kr[i]);
            sh += hv * hv;
            sk += kv * kv;
            dot += hv * ws[(long)i * wst] * kv;
        }
        sh = wave_sum(sh);
        sk = wave_sum(sk);
        dot = wave_sum(dot);
        if (!lane) {
            red[0][wave] = sh;
            red[1][wave] = sk;
            red[2][wave] = dot;
        }
        __syncthreads();
        if (!tid) {
            float a = 0, b = 0, c = 0;
            for (int q = 0; q < 8; ++q) {
                a += red[0][q];
                b += red[1][q];
                c += red[2][q];
            }
            const float rstd =
                (1.0f / sqrtf(a / (float)n + eps)) * (1.0f / sqrtf(b / (float)n + eps));
            c = c * rstd * (1.0f / sqrtf((float)n));
            const float t = copysignf(sqrtf(ds_max(fabsf(c), ge)), c);
            gate_s = 1.0f / (1.0f + ds_exp(-t));
        }
        __syncthreads();
        const float g = gate_s;
        const uint16_t* vr = v + r * vp;
        uint16_t* orow = out + r * op + (long)s * n;
        for (int i = tid; i < n; i += 256) orow[i] = ds_bf16(ds_bf(hr[i]) + g * ds_bf(vr[i]));
        __syncthreads();
    }
}

int stream_gate_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor &h = a->t[0], &k = a->t[1], &v = a->t[2], &w = a->t[3], &out = a->t[4];
    const long n = (long)r3d_geti_or(a, "n", 0), hc = (long)r3d_geti_or(a, "hc", 0);
    const float eps = (float)r3d_getf(a, "eps", -1.0), ge = (float)r3d_getf(a, "gate_eps", -1.0);
    if (n < 1 || hc < 1 || hc > 16 || n * hc > INT_MAX || !(eps >= 0) || !(ge >= 0) ||
        h.rank != 2 || h.shape[0] < 1)
        return R3D_NO(RAD_E_SHAPE);
    const long rows = h.shape[0];
    if (h.dtype != RAD_BF16 || k.dtype != RAD_BF16 || v.dtype != RAD_BF16 || w.dtype != RAD_F32 ||
        out.dtype != RAD_BF16)
        return R3D_NO(RAD_E_DTYPE);
    if (!mat(h, RAD_BF16, rows, hc * n) || !mat(k, RAD_BF16, rows, hc * n) ||
        !mat(v, RAD_BF16, rows, n) || !mat(out, RAD_BF16, rows, hc * n) || !w.data ||
        rad_tensor_numel(&w) != hc * n || !(w.rank == 1 || rad_tensor_is_contiguous(&w)))
        return R3D_NO(RAD_E_SHAPE);
    const int32_t* mask = a->n_t >= 6 && a->t[5].data ? (const int32_t*)a->t[5].data : nullptr;
    ELEM_EMIT(stream, stream_gate_kernel, dim3((unsigned)hc, grid_rows(rows)), dim3(256),
              (const uint16_t*)h.data, (long)h.stride[0], (const uint16_t*)k.data,
              (long)k.stride[0], (const uint16_t*)v.data, (long)v.stride[0], (const float*)w.data,
              last_stride(w), (uint16_t*)out.data, (long)out.stride[0], (int)n, rows, eps, ge,
              mask);
    return RAD_OK;
}

/* ==================================================================== quant_roundtrip
 * A block's amax, its scale and the round trip of each value, as ref_quant_roundtrip's
 * block_scale and roundtrip (libref/ref_sparse_kv.cpp:38-56, the same formulas the r4d port
 * states as libref's own). A power-of-two block up to 32 is a lane group (one value a thread, the
 * max over the group's lanes); any other block is one thread a block. amax is a max, so both give
 * the same bits -- and r3d_common.h's r3d_xor_max<W> is r4d's r4d_xor_max<W> (the same fmaxf
 * butterfly, same order), so the group reduction is bit-identical too. The row is a BITWISE
 * contract: the kernel's x bytes must equal libref's byte for byte (the harness checks exactly
 * that; a mismatch means the row is not landed). */

enum { kFp8 = 0, kFp4 = 1 };
enum { kUe8m0 = 0, kE4m3 = 1, kScaleF32 = 2 };

__device__ __forceinline__ int ds_ceil_log2(float v) {
    const uint32_t u = __float_as_uint(v);
    return (int)((u >> 23) & 0xffu) - 127 + ((u & 0x7fffffu) ? 1 : 0);
}
__device__ __forceinline__ float ds_pow2(int e) { return __uint_as_float((uint32_t)(e + 127) << 23); }

__device__ __forceinline__ float block_scale(float amax, int fmt, int sc) {
    if (fmt == kFp8) {
        amax = ds_max(amax, 1e-4f);
        const float inv = 1.0f / 448.0f;
        return sc == kUe8m0 ? ds_pow2(ds_ceil_log2(amax * inv)) : amax * inv;
    }
    if (sc == kE4m3) {
        amax = ds_max(amax, 6.0f * 0x1p-9f);
        return ds_e4m3(ds_to_e4m3(amax / 6.0f));
    }
    amax = ds_max(amax, 6.0f * 0x1p-126f);
    const float inv = 1.0f / 6.0f;
    return sc == kUe8m0 ? ds_pow2(ds_ceil_log2(amax * inv)) : amax * inv;
}

// ref e2m1_code then mxfp4_elem_to_f32: the nearest of the eight magnitudes, ties to the even
// code, the sign kept (so -0 for a small negative), NaN to +0.
__device__ __forceinline__ float ds_e2m1_rt(float v) {
    if (v != v) return 0.0f;
    const bool neg = (__float_as_uint(v) >> 31) != 0;
    const float a = fabsf(v);
    const float mag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    float bm = 0.0f;
#pragma unroll
    for (int c = 1; c < 8; ++c) {
        const float d = fabsf(mag[c] - a), db = fabsf(bm - a);
        if (d < db || (d == db && (c & 1) == 0)) bm = mag[c];
    }
    return neg ? -bm : bm;
}

__device__ __forceinline__ float roundtrip(float v, float scale, int fmt) {
    if (fmt == kFp8) return ds_e4m3(ds_to_e4m3(ds_clamp(v / scale, -448.0f, 448.0f))) * scale;
    return ds_e2m1_rt(ds_clamp(v / scale, -6.0f, 6.0f)) * scale;
}

template <int B>
__global__ __launch_bounds__(256) void quant_group_kernel(uint16_t* x, long xp, int n, long rows,
                                                          int fmt, int sc) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    const bool in = col < n;
    for (long r = blockIdx.y; r < rows; r += gridDim.y) {
        uint16_t* row = x + r * xp;
        const float v = in ? ds_bf(row[col]) : 0.0f;
        float a = fabsf(v);
        a = a == a ? a : 0.0f;  // std::max(amax, NaN) keeps amax: a NaN never wins
        const float amax = r3d_xor_max<B>(a);
        if (in) row[col] = ds_bf16(roundtrip(v, block_scale(amax, fmt, sc), fmt));
    }
}

__device__ __forceinline__ void quant_serial_run(uint16_t* x, long xp, int n, int block, long rows,
                                                 int fmt, int sc) {
    const int b = blockIdx.x * 256 + threadIdx.x;
    if (b >= n / block) return;
    for (long r = blockIdx.y; r < rows; r += gridDim.y) {
        uint16_t* p = x + r * xp + (long)b * block;
        float amax = 0;
        for (int i = 0; i < block; ++i) amax = ds_max(amax, fabsf(ds_bf(p[i])));
        const float s = block_scale(amax, fmt, sc);
        for (int i = 0; i < block; ++i) p[i] = ds_bf16(roundtrip(ds_bf(p[i]), s, fmt));
    }
}
__global__ __launch_bounds__(256) void quant_serial_kernel(uint16_t* x, long xp, int n, int block,
                                                           long rows, int fmt, int sc) {
    quant_serial_run(x, xp, n, block, rows, fmt, sc);
}

int quant_rt_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 1 || !a->t[0].data) return RAD_E_INVAL;
    const RadTensor& x = a->t[0];
    const long n = (long)r3d_geti_or(a, "n", 0), block = (long)r3d_geti_or(a, "block", 0);
    const char* fs = r3d_gets(a, "format");
    const char* ss = r3d_gets(a, "scale");
    if (!fs || !ss) return R3D_NO(RAD_E_UNSUPPORTED);
    int fmt, sc;
    if (!std::strcmp(fs, "fp8_e4m3")) fmt = kFp8;
    else if (!std::strcmp(fs, "fp4_e2m1")) fmt = kFp4;
    else return R3D_NO(RAD_E_UNSUPPORTED);
    if (!std::strcmp(ss, "ue8m0")) sc = kUe8m0;
    else if (!std::strcmp(ss, "e4m3") && fmt == kFp4) sc = kE4m3;
    else if (!std::strcmp(ss, "f32") && fmt == kFp8) sc = kScaleF32;
    else return R3D_NO(RAD_E_UNSUPPORTED);
    if (n < 1 || block < 1 || n % block || n > INT_MAX || x.rank != 2 || x.shape[0] < 1 ||
        x.shape[1] != n)
        return R3D_NO(RAD_E_SHAPE);
    if (x.dtype != RAD_BF16) return R3D_NO(RAD_E_DTYPE);
    const long rows = x.shape[0];
    if (!mat(x, RAD_BF16, rows, n)) return R3D_NO(RAD_E_SHAPE);
    uint16_t* xd = (uint16_t*)x.data;
    const long xp = (long)x.stride[0];
    const dim3 grid((unsigned)((n + 255) / 256), grid_rows(rows));
#define QRT_GROUP(B)                                                                               \
    case B:                                                                                        \
        ELEM_EMIT(stream, (quant_group_kernel<B>), grid, dim3(256), xd, xp, (int)n, rows, fmt, sc); \
        return RAD_OK
    switch (block) {
        QRT_GROUP(1);
        QRT_GROUP(2);
        QRT_GROUP(4);
        QRT_GROUP(8);
        QRT_GROUP(16);
        QRT_GROUP(32);
        default: break;
    }
#undef QRT_GROUP
    const long nb = n / block;
    ELEM_EMIT(stream, quant_serial_kernel,
              dim3((unsigned)((nb + 255) / 256), grid_rows(rows)), dim3(256), xd, xp, (int)n,
              (int)block, rows, fmt, sc);
    return RAD_OK;
}

/* ==================================================================== router_scored_topk / _vl
 * Worker G-tail's ds41 ledger, batch D3: correction-bias routing over sigmoid, sqrt(softplus) or
 * softmax scores (r4d_ds41_elem.hip :1426-1656). One wave a row; a lane owns the experts
 * lane, lane+32, ... (OWN of them); the score, the bias add, the k-round selection (the rank key's
 * total order: descending rank, ties to the lower index -- the same order libref's pick_topk's
 * strict-greater scan produces) and the unbiased weights are the kernel's own.
 *
 * DEPARTURE (the style ref port2/h-mla-ds41's own call, its softmax_pool precedent): r4d's
 * ds_exp_n / ds_log1p_n float-float fast tables are dropped and the double routines rounded once
 * run instead (ds_exp above, ds_log1p below). r4d's tables are documented bit-for-bit identical
 * to the double routines for EVERY input (checked exhaustively on gfx1201 over all 2^32 floats),
 * so the results are the same bits; the fast table is a gfx1201 FP64-rate optimisation gfx11 (1/16
 * FP64) does not need at these sizes. A perf follow-up, not a correctness gap.
 * r4d_wave_max is r3d_common.h's wave_max (the same fmaxf butterfly); r4d_xor_lane_u64<N> is
 * r3d_common.h's (the same half-exchange). The chained-launch path is dropped per the file's
 * standing call. */

enum { kSigmoid = 0, kSqrtSoftplus = 1, kSoftmax = 2 };

__device__ __forceinline__ float ds_log1p(float x) { return (float)log1p((double)x); }

// The rank key: the order-preserving float->u32 map over the high half, the inverted index over
// the low -- a total order (descending rank, ties to the lower index); -inf ranks out (key 0).
__device__ __forceinline__ unsigned long long ds_rank_key(float rank, int e) {
    uint32_t u = __float_as_uint(rank);
    if (u == 0x80000000u) u = 0;
    const uint32_t k = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return rank > -INFINITY ? ((unsigned long long)k << 32) | (uint32_t)~e : 0ull;
}
__device__ __forceinline__ unsigned long long ds_wave_max_u64(unsigned long long b) {
    unsigned long long o;
    o = r3d_xor_lane_u64<16>(b);
    b = b > o ? b : o;
    o = r3d_xor_lane_u64<8>(b);
    b = b > o ? b : o;
    o = r3d_xor_lane_u64<4>(b);
    b = b > o ? b : o;
    o = r3d_xor_lane_u64<2>(b);
    b = b > o ? b : o;
    o = r3d_xor_lane_u64<1>(b);
    b = b > o ? b : o;
    return b;
}

#define DS_ROUTER_SCORED_PARAMS                                                                  \
    const float* logits, long lp, const float* bias, long bp, const float* bias_vl, long bpv,   \
        const int32_t* mask, long mp, int32_t* ids, long ip, float* weights, long wp, long m,   \
        int ne, int k, int norm, float factor
template <int OWN, int SCORE, bool VariableLen>
__device__ __forceinline__ void router_scored_run(DS_ROUTER_SCORED_PARAMS) {
    const int lane = threadIdx.x & 31;
    const long r = (long)blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= m) return;
    const float* bsel = bias;
    long bs = bp;
    if constexpr (VariableLen) {
        if (mask[r * mp] != 0) {
            bsel = bias_vl;
            bs = bpv;
        }
    }
    float p[OWN], bv[OWN];  // every load first (a clamped index past ne, its value dropped)
#pragma unroll
    for (int i = 0; i < OWN; ++i) {
        const int e = lane + 32 * i, ec = e < ne ? e : 0;
        const float x = logits[r * lp + ec];
        bv[i] = bsel[(long)ec * bs];
        p[i] = e < ne ? x : 0.0f;
    }
    if (SCORE == kSoftmax) {
        float mx = -INFINITY;
#pragma unroll
        for (int i = 0; i < OWN; ++i)
            if (lane + 32 * i < ne) mx = fmaxf(mx, p[i]);
        mx = wave_max(mx);
#pragma unroll
        for (int i = 0; i < OWN; ++i) p[i] = lane + 32 * i < ne ? ds_exp(p[i] - mx) : 0.0f;
        float den = 0.0f;
#pragma unroll
        for (int i = 0; i < OWN; ++i)
            for (int l = 0; l < 32; ++l)
                if (32 * i + l < ne)
                    den += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(p[i]), l));
#pragma unroll
        for (int i = 0; i < OWN; ++i) p[i] = p[i] / den;
    } else if (SCORE == kSigmoid) {
        float t[OWN];
#pragma unroll
        for (int i = 0; i < OWN; ++i) t[i] = -p[i];
        for (int i = 0; i < OWN; ++i) t[i] = ds_exp(t[i]);   // ds_exp_n: bit-for-bit the same
#pragma unroll
        for (int i = 0; i < OWN; ++i) p[i] = 1.0f / (1.0f + t[i]);
    } else {
        float t[OWN];
#pragma unroll
        for (int i = 0; i < OWN; ++i) t[i] = p[i];
        for (int i = 0; i < OWN; ++i) t[i] = ds_exp(t[i]);   // ds_exp_n / ds_log1p_n, bit-for-bit
        for (int i = 0; i < OWN; ++i) t[i] = ds_log1p(t[i]);
#pragma unroll
        for (int i = 0; i < OWN; ++i) p[i] = sqrtf(p[i] > 20.0f ? p[i] : t[i]);
    }
    unsigned long long key[OWN];
#pragma unroll
    for (int i = 0; i < OWN; ++i) {
        const int e = lane + 32 * i;
        key[i] = e < ne ? ds_rank_key(p[i] + bv[i], e) : 0ull;
    }
    unsigned long long below = ~0ull, mine = 0;
    for (int j = 0; j < k; ++j) {
        unsigned long long best = 0;
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const unsigned long long c = key[i] < below ? key[i] : 0ull;
            best = c > best ? c : best;
        }
        best = ds_wave_max_u64(best);
        if (lane == j) mine = best;
        below = best;
    }
    const int e = mine ? (int)~(uint32_t)mine : 0;
    float chosen = 0;
#pragma unroll
    for (int i = 0; i < OWN; ++i) {
        const float v = __shfl(p[i], e & 31, 32);
        if ((e >> 5) == i) chosen = v;
    }
    float total = 0;
    for (int j = 0; j < k; ++j)
        total += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(chosen), j));
    const float mult = norm ? factor / (total + 1e-20f) : factor;
    if (lane < k) {
        ids[r * ip + lane] = e;
        weights[r * wp + lane] = chosen * mult;
    }
}
template <int OWN, int SCORE, bool VariableLen>
__global__ __launch_bounds__(128) void router_scored_kernel(DS_ROUTER_SCORED_PARAMS) {
    router_scored_run<OWN, SCORE, VariableLen>(logits, lp, bias, bp, bias_vl, bpv, mask, mp, ids,
                                               ip, weights, wp, m, ne, k, norm, factor);
}
#undef DS_ROUTER_SCORED_PARAMS

template <int SCORE, bool VariableLen = false>
int router_emit(RadStream stream, const RadTensor& lg, const RadTensor& bias, const float* bias_vl,
                long bpv, const int32_t* mask, long mp, const RadTensor& ids, const RadTensor& w,
                int ne, int k, int norm, float factor) {
    const long m = lg.shape[0];
    const dim3 grid((unsigned)((m + 3) / 4));
#define ROUTER(OWN)                                                                              \
    ELEM_EMIT(stream, (router_scored_kernel<OWN, SCORE, VariableLen>), grid, dim3(128),          \
              (const float*)lg.data, (long)lg.stride[0], (const float*)bias.data,                \
              (long)bias.stride[0], bias_vl, bpv, mask, mp, (int32_t*)ids.data,                  \
              (long)ids.stride[0], (float*)w.data, (long)w.stride[0], m, ne, k, norm, factor);  \
    return RAD_OK
    /* The braces are load-bearing: ROUTER is TWO statements (the launch + `return RAD_OK`), and
     * r4d's R4D_CH_EMIT is ONE (`return R4D_CH_EMIT(...)`). Without them the `return RAD_OK` is
     * orphaned from the `if` -- for ne > 128 the first `if` is false, its launch is skipped, and
     * the orphaned return fires, so NO kernel launches and the body returns RAD_OK with the ids
     * plane untouched (the device round gt7 saw exactly that: ne 256/300/512 left the -1 canary).
     * The braces keep each launch+return inside its own `if`. */
    if (ne <= 128) { ROUTER(4); }
    if (ne <= 256) { ROUTER(8); }
    if (ne <= 384) { ROUTER(12); }
    ROUTER(16);
#undef ROUTER
}

int router_scored_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const char* sc = r3d_gets(a, "score");
    if (!sc) return R3D_NO(RAD_E_UNSUPPORTED);
    int score;
    if (!std::strcmp(sc, "sigmoid")) score = kSigmoid;
    else if (!std::strcmp(sc, "sqrtsoftplus")) score = kSqrtSoftplus;
    else if (!std::strcmp(sc, "softmax")) score = kSoftmax;
    else return R3D_NO(RAD_E_UNSUPPORTED);
    const RadTensor &lg = a->t[0], &bias = a->t[1], &ids = a->t[2], &w = a->t[3];
    const long ne = (long)r3d_geti_or(a, "n_expert", 0), k = (long)r3d_geti_or(a, "top_k", 0);
    const float factor = (float)r3d_getf(a, "route_scale", 0);
    const int norm = r3d_geti_or(a, "norm", 0) != 0 ? 1 : 0;
    if (ne < 1 || ne > 512 || k < 1 || k > 32 || k > ne || !std::isfinite(factor) || factor <= 0 ||
        !lg.data || !bias.data || !ids.data || !w.data || lg.rank != 2 || lg.shape[0] < 1 ||
        lg.shape[1] != ne || bias.rank != 1 || bias.shape[0] != ne || ids.rank != 2 ||
        w.rank != 2 || ids.shape[0] != lg.shape[0] || w.shape[0] != lg.shape[0] ||
        ids.shape[1] != k || w.shape[1] != k)
        return R3D_NO(RAD_E_SHAPE);
    if (lg.dtype != RAD_F32 || bias.dtype != RAD_F32 || ids.dtype != RAD_I32 || w.dtype != RAD_F32)
        return R3D_NO(RAD_E_DTYPE);
    if (lg.stride[1] != 1 || ids.stride[1] != 1 || w.stride[1] != 1) return R3D_NO(RAD_E_SHAPE);
    switch (score) {
        case kSigmoid:
            return router_emit<kSigmoid>(stream, lg, bias, nullptr, 0, nullptr, 0, ids, w, (int)ne,
                                         (int)k, norm, factor);
        case kSqrtSoftplus:
            return router_emit<kSqrtSoftplus>(stream, lg, bias, nullptr, 0, nullptr, 0, ids, w,
                                              (int)ne, (int)k, norm, factor);
        default:
            return router_emit<kSoftmax>(stream, lg, bias, nullptr, 0, nullptr, 0, ids, w, (int)ne,
                                         (int)k, norm, factor);
    }
}

/* router_scored_topk (above) with HF's per-row bias swap: a row whose `mask` is nonzero selects by
 * bias_vl, others by bias. Shares router_scored_kernel<OWN, SCORE, true>. */
template <int SCORE>
int router_vl_emit(RadStream stream, const RadTensor& lg, const RadTensor& bias, const RadTensor& vl,
                   const RadTensor& mask, const RadTensor& ids, const RadTensor& w, int ne, int k,
                   int norm, float factor) {
    return router_emit<SCORE, true>(stream, lg, bias, (const float*)vl.data, (long)vl.stride[0],
                                    (const int32_t*)mask.data, (long)mask.stride[0], ids, w, ne, k,
                                    norm, factor);
}

int router_scored_vl_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 6) return RAD_E_INVAL;
    const char* sc = r3d_gets(a, "score");
    if (!sc) return R3D_NO(RAD_E_UNSUPPORTED);
    int score;
    if (!std::strcmp(sc, "sigmoid")) score = kSigmoid;
    else if (!std::strcmp(sc, "sqrtsoftplus")) score = kSqrtSoftplus;
    else if (!std::strcmp(sc, "softmax")) score = kSoftmax;
    else return R3D_NO(RAD_E_UNSUPPORTED);
    const RadTensor &lg = a->t[0], &bias = a->t[1], &vl = a->t[2], &mask = a->t[3], &ids = a->t[4],
                    &w = a->t[5];
    const long ne = (long)r3d_geti_or(a, "n_expert", 0), k = (long)r3d_geti_or(a, "top_k", 0);
    const float factor = (float)r3d_getf(a, "route_scale", 0);
    const int norm = r3d_geti_or(a, "norm", 0) != 0 ? 1 : 0;
    if (ne < 1 || ne > 512 || k < 1 || k > 32 || k > ne || !std::isfinite(factor) || factor <= 0 ||
        !lg.data || !bias.data || !vl.data || !mask.data || !ids.data || !w.data || lg.rank != 2 ||
        lg.shape[0] < 1 || lg.shape[1] != ne || bias.rank != 1 || bias.shape[0] != ne ||
        vl.rank != 1 || vl.shape[0] != ne || mask.rank != 1 || mask.shape[0] < lg.shape[0] ||
        ids.rank != 2 || w.rank != 2 || ids.shape[0] != lg.shape[0] || w.shape[0] != lg.shape[0] ||
        ids.shape[1] != k || w.shape[1] != k)
        return R3D_NO(RAD_E_SHAPE);
    if (lg.dtype != RAD_F32 || bias.dtype != RAD_F32 || vl.dtype != RAD_F32 ||
        ids.dtype != RAD_I32 || w.dtype != RAD_F32 || mask.dtype != RAD_I32)
        return R3D_NO(RAD_E_DTYPE);
    if (lg.stride[1] != 1 || ids.stride[1] != 1 || w.stride[1] != 1) return R3D_NO(RAD_E_SHAPE);
    switch (score) {
        case kSigmoid:
            return router_vl_emit<kSigmoid>(stream, lg, bias, vl, mask, ids, w, (int)ne, (int)k,
                                            norm, factor);
        case kSqrtSoftplus:
            return router_vl_emit<kSqrtSoftplus>(stream, lg, bias, vl, mask, ids, w, (int)ne, (int)k,
                                                 norm, factor);
        default:
            return router_vl_emit<kSoftmax>(stream, lg, bias, vl, mask, ids, w, (int)ne, (int)k,
                                            norm, factor);
    }
}

/* ==================================================================== rope_rows_roundtrip
 * The fused chains (r4d_ds41_elem.hip :1776-1830, :2117-2263). The rope stage is rope_rows' own
 * launch (r4d's rope_rows_body :586 -- the rope_rows OP's body, NOT worker H's ds41_rope_rows row,
 * which lives in his own file); the roundtrip is that launch followed by quant_rt_body, or -- when
 * a gptj pair sits on one wave's even/odd lanes (head_dim and off even, a power-of-two block up
 * to 32) -- rope and quant in ONE pass (rope_rt_kernel), the same bits: the partner value arrives
 * by a lane shuffle, the rotated pair is rounded to bf16 exactly as the two-launch path stores it,
 * and the quant group is the same B adjacent columns (r3d_xor_max<B>, the same butterfly). The
 * cos_sin table is the caller's: the kernel reads it, it does not compute frequencies (libref's
 * ref_rope is the theta form and does not read a table; the harness's oracle applies this file's
 * own rope law to the table it supplies, then libref's ref_quant_roundtrip over the result). */

struct FzRope {
    const float* cs;
    long cp, cst;
    const int32_t* pos;
    long ps, tab_rows;
    int hd, half, off, pairs, gptj;
    float sign;
};

// quant_rt_body's format and scale names.
bool fz_quant_fmt(const RadArgs* a, int* fmt, int* sc) {
    const char* fs = r3d_gets(a, "format");
    const char* ss = r3d_gets(a, "scale");
    if (!fs || !ss) return false;
    if (!std::strcmp(fs, "fp8_e4m3")) *fmt = kFp8;
    else if (!std::strcmp(fs, "fp4_e2m1")) *fmt = kFp4;
    else return false;
    if (!std::strcmp(ss, "ue8m0")) *sc = kUe8m0;
    else if (!std::strcmp(ss, "e4m3") && *fmt == kFp4) *sc = kE4m3;
    else if (!std::strcmp(ss, "f32") && *fmt == kFp8) *sc = kScaleF32;
    else return false;
    return true;
}

// rope_rows_body's checks over `x` [M, nh*hd] and its cos_sin / positions, into an FzRope.
int fz_rope_args(const RadArgs* a, const RadTensor& x, const RadTensor& cs, const RadTensor& pos,
                 long M, FzRope* r) {
    const long nh = (long)r3d_geti_or(a, "n_head", 0), hd = (long)r3d_geti_or(a, "head_dim", 0);
    const long rot = (long)r3d_geti_or(a, "rot", 0), off = (long)r3d_geti_or(a, "off", -1);
    const long inv = (long)r3d_geti_or(a, "inverse", -1);
    const char* mode = r3d_gets(a, "mode");
    if (!mode) return RAD_E_UNSUPPORTED;
    const bool gptj = !std::strcmp(mode, "gptj");
    if (!gptj && std::strcmp(mode, "neox")) return RAD_E_UNSUPPORTED;
    if (nh < 1 || hd < 2 || rot < 2 || (rot & 1) || off < 0 || off + rot > hd ||
        (inv != 0 && inv != 1) || nh * hd > INT_MAX)
        return RAD_E_SHAPE;
    if (x.dtype != RAD_BF16 || cs.dtype != RAD_F32 || pos.dtype != RAD_I32) return RAD_E_DTYPE;
    long ps;
    if (!mat(x, RAD_BF16, M, nh * hd) || !cs.data || cs.rank != 2 || cs.shape[1] != rot ||
        rad_tensor_numel(&pos) != M || !lin_step(pos, &ps))
        return RAD_E_SHAPE;
    r->cs = (const float*)cs.data;
    r->cp = (long)cs.stride[0];
    r->cst = (long)cs.stride[1];
    r->pos = (const int32_t*)pos.data;
    r->ps = ps;
    r->tab_rows = (long)cs.shape[0];
    r->hd = (int)hd;
    r->half = (int)(rot / 2);
    r->off = (int)off;
    r->pairs = (int)(nh * (rot / 2));
    r->gptj = gptj ? 1 : 0;
    r->sign = inv ? -1.0f : 1.0f;
    return RAD_OK;
}

/* One thread a rotated pair of a row, rows over grid.y. */
__device__ __forceinline__ void rope_rows_run(uint16_t* x, long xp, const float* cs, long cp,
                                              long cst, const int32_t* pos, long ps, long M,
                                              long tab_rows, int hd, int half, int off, int pairs,
                                              int gptj, float sign) {
    const int q = blockIdx.x * 256 + threadIdx.x;
    if (q >= pairs) return;
    const int hh = q / half, i = q - hh * half;
    const long ia = (long)hh * hd + off + (gptj ? 2 * i : i), ib = gptj ? ia + 1 : ia + half;
    for (long m = blockIdx.y; m < M; m += gridDim.y) {
        const long p = pos[m * ps];
        if (p < 0 || p >= tab_rows) continue;
        const float c = cs[p * cp + (long)i * cst], s = sign * cs[p * cp + (long)(half + i) * cst];
        uint16_t* row = x + m * xp;
        const float va = ds_bf(row[ia]), vb = ds_bf(row[ib]);
        row[ia] = ds_bf16(va * c - vb * s);
        row[ib] = ds_bf16(va * s + vb * c);
    }
}
__global__ __launch_bounds__(256) void rope_rows_kernel(uint16_t* x, long xp, const float* cs,
                                                        long cp, long cst, const int32_t* pos,
                                                        long ps, long M, long tab_rows, int hd,
                                                        int half, int off, int pairs, int gptj,
                                                        float sign) {
    rope_rows_run(x, xp, cs, cp, cst, pos, ps, M, tab_rows, hd, half, off, pairs, gptj, sign);
}

int rope_rows_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3 || !a->t[0].data || !a->t[1].data || !a->t[2].data) return RAD_E_INVAL;
    const RadTensor &x = a->t[0], &cs = a->t[1], &pos = a->t[2];
    const long nh = (long)r3d_geti_or(a, "n_head", 0), hd = (long)r3d_geti_or(a, "head_dim", 0);
    const long rot = (long)r3d_geti_or(a, "rot", 0), off = (long)r3d_geti_or(a, "off", -1);
    const long inv = (long)r3d_geti_or(a, "inverse", -1);
    const char* mode = r3d_gets(a, "mode");
    if (!mode) return R3D_NO(RAD_E_UNSUPPORTED);
    const bool gptj = !std::strcmp(mode, "gptj");
    if (!gptj && std::strcmp(mode, "neox")) return R3D_NO(RAD_E_UNSUPPORTED);
    if (nh < 1 || hd < 2 || rot < 2 || (rot & 1) || off < 0 || off + rot > hd ||
        (inv != 0 && inv != 1) || nh * hd > INT_MAX)
        return R3D_NO(RAD_E_SHAPE);
    if (x.dtype != RAD_BF16 || cs.dtype != RAD_F32 || pos.dtype != RAD_I32) return R3D_NO(RAD_E_DTYPE);
    if (x.rank != 2 || x.shape[0] < 1) return R3D_NO(RAD_E_SHAPE);
    const long M = x.shape[0];
    long ps;
    if (!mat(x, RAD_BF16, M, nh * hd) || cs.rank != 2 || cs.shape[1] != rot ||
        rad_tensor_numel(&pos) != M || !lin_step(pos, &ps))
        return R3D_NO(RAD_E_SHAPE);
    const long half = rot / 2, pairs = nh * half;
    ELEM_EMIT(stream, rope_rows_kernel, dim3((unsigned)((pairs + 255) / 256), grid_rows(M)),
              dim3(256), (uint16_t*)x.data, (long)x.stride[0], (const float*)cs.data,
              (long)cs.stride[0], (long)cs.stride[1], (const int32_t*)pos.data, ps, M,
              (long)cs.shape[0], (int)hd, (int)half, (int)off, (int)pairs, gptj ? 1 : 0,
              inv ? -1.0f : 1.0f);
    return RAD_OK;
}

/* x [M, n_head*head_dim] in place, cos_sin, positions. The lane-group form needs a gptj pair on
 * one wave's even/odd lanes (head_dim and off even, the row's constraints) and a power-of-two block
 * up to 32; any other geometry runs rope_rows then quant_roundtrip as two launches, the same bits.
 * The fused kernel's rope output is rounded to bf16 before the quant reads it (ds_bf over
 * ds_bf16), exactly as the two-launch path's stored-then-read value -- one source of truth for
 * both paths, and the harness checks both against the same oracle. */
template <int B>
__global__ __launch_bounds__(256) void rope_rt_kernel(uint16_t* x, long xp, int n, long rows,
                                                      FzRope r, int fmt, int sc) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    const bool in = col < n;
    const int hh = col / r.hd, d = col - hh * r.hd - r.off;
    const bool rot = in && d >= 0 && d < 2 * r.half;
    const int i = d >> 1;
    const bool is_a = (d & 1) == 0;
    for (long m = blockIdx.y; m < rows; m += gridDim.y) {
        uint16_t* row = x + m * xp;
        const uint32_t h = in ? (uint32_t)row[col] : 0u;
        const uint32_t hp = (uint32_t)__shfl_xor((int)h, 1);
        float v = ds_bf((uint16_t)h);
        const long p = r.pos[m * r.ps];
        if (rot && p >= 0 && p < r.tab_rows) {
            const float c = r.cs[p * r.cp + (long)i * r.cst];
            const float sn = r.sign * r.cs[p * r.cp + (long)(r.half + i) * r.cst];
            const float va = is_a ? v : ds_bf((uint16_t)hp), vb = is_a ? ds_bf((uint16_t)hp) : v;
            v = ds_bf(is_a ? ds_bf16(va * c - vb * sn) : ds_bf16(va * sn + vb * c));
        }
        float a = fabsf(v);
        a = a == a ? a : 0.0f;
        const float amax = r3d_xor_max<B>(a);
        if (in) row[col] = ds_bf16(roundtrip(v, block_scale(amax, fmt, sc), fmt));
    }
}

int rope_rt_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3 || !a->t[0].data || !a->t[1].data || !a->t[2].data) return RAD_E_INVAL;
    const RadTensor &x = a->t[0], &cs = a->t[1], &pos = a->t[2];
    if (x.rank != 2 || x.shape[0] < 1) return R3D_NO(RAD_E_SHAPE);
    const long M = (long)x.shape[0];
    FzRope r;
    const int rc = fz_rope_args(a, x, cs, pos, M, &r);
    if (rc != RAD_OK) return R3D_NO(rc);
    const long n = (long)r.hd * (r.pairs / r.half);
    const long block = (long)r3d_geti_or(a, "block", 0);
    int fmt, sc;
    if (!fz_quant_fmt(a, &fmt, &sc)) return R3D_NO(RAD_E_UNSUPPORTED);
    if (block < 1 || n % block) return R3D_NO(RAD_E_SHAPE);
    const bool lanes = r.gptj && !(r.hd & 1) && !(r.off & 1) &&
                       (block == 1 || block == 2 || block == 4 || block == 8 || block == 16 ||
                        block == 32);
    if (!lanes) {
        const int rr = rope_rows_body(a, stream);
        if (rr != RAD_OK) return rr;
        RadParam pp[24];
        if (a->n_p > 23) return R3D_NO(RAD_E_INVAL);
        std::memcpy(pp, a->p, sizeof(RadParam) * (size_t)a->n_p);
        RadParam& pn = pp[a->n_p];
        std::memset(&pn, 0, sizeof pn);
        pn.key = "n";
        pn.kind = RAD_P_INT;
        pn.ival = n;
        RadArgs q = *a;
        q.p = pp;
        q.n_p = a->n_p + 1;
        return quant_rt_body(&q, stream);
    }
    const dim3 grid((unsigned)((n + 255) / 256), grid_rows(M));
    uint16_t* xd = (uint16_t*)x.data;
    const long xp = (long)x.stride[0];
#define FZ_RRT(B)                                                                                 \
    case B:                                                                                       \
        ELEM_EMIT(stream, (rope_rt_kernel<B>), grid, dim3(256), xd, xp, (int)n, M, r, fmt, sc);  \
        return RAD_OK
    switch (block) {
        FZ_RRT(1);
        FZ_RRT(2);
        FZ_RRT(4);
        FZ_RRT(8);
        FZ_RRT(16);
        FZ_RRT(32);
        default: break;
    }
#undef FZ_RRT
    return R3D_NO(RAD_E_SHAPE);
}

}  // namespace

extern "C" int r3d_rad_stream_gate_add(const RadArgs* a, RadStream s) {
    return stream_gate_body(a, s);
}
extern "C" int r3d_rad_quant_roundtrip(const RadArgs* a, RadStream s) {
    return quant_rt_body(a, s);
}
extern "C" int r3d_rad_rope_rows_roundtrip(const RadArgs* a, RadStream s) {
    return rope_rt_body(a, s);
}
extern "C" int r3d_rad_router_scored_topk(const RadArgs* a, RadStream s) {
    return router_scored_body(a, s);
}
extern "C" int r3d_rad_router_scored_topk_vl(const RadArgs* a, RadStream s) {
    return router_scored_vl_body(a, s);
}