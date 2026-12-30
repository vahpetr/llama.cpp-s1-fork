// R3D -- DeepSeek-V4.1's elem ops, ported from libr4d/r4d_ds41_elem.hip (worker H's ledger:
// token_map, ds41_rope_rows, ds41_vit_rope2d, ds41_pack3x3, ds41_span_rows,
// embed_lookup_planes, entry_store, softmax_pool). Each kernel rounds where its libref function
// does; every product and sum is the one libref forms, unfused, in f32.
//
// Two deliberate departures from the r4d source, both disclosed:
//  * The chained-launch path (the CH template, R4D_CH_EMIT, r4d_chain_wait_vec/done, the "chain"
//    arg) is dropped: the r3d plugin does not issue chained launches, and the DSA port made the
//    same call. The kernels' bodies are unchanged; the plain launch is what runs.
//  * softmax_pool's exp is the double routine rounded once (libref's own contract path,
//    ds_exp_ref) rather than r4d's float-float fast table. r4d's table is documented bit-for-bit
//    identical to the double routine for every input, so the results are the same bits; the fast
//    table is a gfx1201 FP64-rate optimisation that gfx11 (1/16 FP64) does not need at these
//    sizes. A perf follow-up, not a correctness gap.
//
// entry_store's fp8 formats (e4m3_e4m3_16 / e4m3_ue8m0_32) use abi/rad_kv_fp8.h's own packer,
// as in r4d -- libref's bytes.
#include "r3d.h"
#include "r3d_args.h"
#include "r3d_common.h"
#include "r3d_codecs.h"
#include "r3d_launch.h"
#include "r3d_plugin.h"
#include "rad_kv_fp8.h"

#include <hip/hip_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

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

// rad_f16_to_f32, bit for bit (subnormals renormalised, a NaN's payload kept).
__device__ __forceinline__ float ds_f16(uint16_t h) {
    const uint32_t s = (uint32_t)(h >> 15) << 31;
    const uint32_t e = (uint32_t)(h >> 10) & 0x1fu;
    uint32_t m = (uint32_t)h & 0x3ffu, u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            int sh = 0;
            while (!(m & 0x400u)) { m <<= 1; ++sh; }
            m &= 0x3ffu;
            u = s | ((uint32_t)(127 - 15 - sh + 1) << 23) | (m << 13);
        }
    } else if (e == 0x1fu) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e - 15u + 127u) << 23) | (m << 13);
    }
    return __uint_as_float(u);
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

// ref e8m0_to_f32: 2^(e-127), 0xff NaN (e 0 is the subnormal 2^-127).
__device__ __forceinline__ float ds_e8m0(uint32_t e) {
    if (e == 0xffu) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(e ? e << 23 : 0x00400000u);
}

// std::max(a, b) and std::clamp as libstdc++ evaluates them (a NaN `b` is dropped by max, kept by
// clamp), which fmaxf/fminf would not reproduce.
__device__ __forceinline__ float ds_max(float a, float b) { return (a < b) ? b : a; }
__device__ __forceinline__ float ds_clamp(float v, float lo, float hi) {
    return v < lo ? lo : (hi < v ? hi : v);
}

// The double routine rounded once, as libref's contract states them.
__device__ __forceinline__ float ds_exp(float x) { return (float)exp((double)x); }
__device__ __forceinline__ float ds_log1p(float x) { return (float)log1p((double)x); }

// An element of a float plane of any of the dtypes ld_dt reads that these ops accept.
__device__ __forceinline__ float ds_ld(uint32_t dt, const void* p, long i) {
    switch (dt) {
        case RAD_F32:    return ((const float*)p)[i];
        case RAD_F16:    return ds_f16(((const uint16_t*)p)[i]);
        case RAD_BF16:   return ds_bf(((const uint16_t*)p)[i]);
        case RAD_F8E4M3: return ds_e4m3(((const uint8_t*)p)[i]);
        case RAD_E8M0:   return ds_e8m0(((const uint8_t*)p)[i]);
        case RAD_I8:     return (float)((const int8_t*)p)[i];
        case RAD_U8:     return (float)((const uint8_t*)p)[i];
        default:         return 0.0f;
    }
}

/* ==================================================================== host-side operand checks */

// An index operand read as libref's offlin(t, m): element m at m * step. Contiguous, or one
// non-unit axis with its stride.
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

/* ==================================================================== token_map */

__global__ __launch_bounds__(256) void token_map_kernel(const int32_t* ids, long is,
                                                        const int32_t* tab, long ts, int32_t* y,
                                                        long ys, long M, long nv) {
    for (long m = (long)blockIdx.x * 256 + threadIdx.x; m < M; m += (long)gridDim.x * 256) {
        const long id = ids[m * is];
        y[m * ys] = id < 0 || id >= nv ? -1 : tab[id * ts];
    }
}

int token_map_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3 || !a->t[0].data || !a->t[1].data || !a->t[2].data) return RAD_E_INVAL;
    const RadTensor &x = a->t[0], &tab = a->t[1], &y = a->t[2];
    const long nv = (long)r3d_geti_or(a, "n_vocab", 0);
    const long M = (long)rad_tensor_numel(&x);
    if (nv < 1 || rad_tensor_numel(&tab) != nv || M < 1 || rad_tensor_numel(&y) != M)
        return R3D_NO(RAD_E_SHAPE);
    if (x.dtype != RAD_I32 || tab.dtype != RAD_I32 || y.dtype != RAD_I32) return R3D_NO(RAD_E_DTYPE);
    long is, ts, ys;
    if (!lin_step(x, &is) || !lin_step(tab, &ts) || !lin_step(y, &ys)) return R3D_NO(RAD_E_SHAPE);
    const long blocks = (M + 255) / 256;
    ELEM_EMIT(stream, token_map_kernel,
              dim3((unsigned)(blocks < 65535 ? blocks : 65535)), dim3(256),
              (const int32_t*)x.data, is, (const int32_t*)tab.data, ts, (int32_t*)y.data,
              ys, M, nv);
    return RAD_OK;
}

/* ==================================================================== ds41_rope_rows
 * One thread a rotated pair of a row, rows over grid.y. */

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
    ELEM_EMIT(stream, rope_rows_kernel,
              dim3((unsigned)((pairs + 255) / 256), grid_rows(M)), dim3(256),
              (uint16_t*)x.data, (long)x.stride[0], (const float*)cs.data,
              (long)cs.stride[0], (long)cs.stride[1], (const int32_t*)pos.data, ps, M,
              (long)cs.shape[0], (int)hd, (int)half, (int)off, (int)pairs, gptj ? 1 : 0,
              inv ? -1.0f : 1.0f);
    return RAD_OK;
}

/* ==================================================================== softmax_pool
 * One thread a channel of a window: the ratio rows' max, the denominator, then the weighted sum,
 * each in row order; the exp is recomputed for the third pass (the same value). */

__device__ __forceinline__ void softmax_pool_run(const float* st, long sp, uint16_t* out, long op,
                                                 const int32_t* page, long pgs, int n,
                                                 int ratio, long W) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= n) return;
    for (long w = blockIdx.y; w < W; w += gridDim.y) {
        if (page && page[w * pgs] < 0) continue;
        const float* b = st + w * ratio * sp;
        float mx = -INFINITY;
        for (int i = 0; i < ratio; ++i) mx = ds_max(mx, b[i * sp + n + c]);
        float den = 0;
        for (int i = 0; i < ratio; ++i) den += ds_exp(b[i * sp + n + c] - mx);
        float acc = 0;
        for (int i = 0; i < ratio; ++i) acc += ds_exp(b[i * sp + n + c] - mx) / den * b[i * sp + c];
        out[w * op + c] = ds_bf16(acc);
    }
}
__global__ __launch_bounds__(256) void softmax_pool_kernel(const float* st, long sp, uint16_t* out,
                                                           long op, const int32_t* page, long pgs,
                                                           int n, int ratio, long W) {
    softmax_pool_run(st, sp, out, op, page, pgs, n, ratio, W);
}

int softmax_pool_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 2 || !a->t[0].data || !a->t[1].data) return RAD_E_INVAL;
    const RadTensor &st = a->t[0], &out = a->t[1];
    const RadTensor* page = a->n_t > 2 && a->t[2].data ? &a->t[2] : nullptr;
    const long n = (long)r3d_geti_or(a, "n", 0), ratio = (long)r3d_geti_or(a, "ratio", 0);
    if (n < 1 || n > INT_MAX / 2 || ratio < 1 || ratio > 64 || st.rank != 2 || out.rank != 2 ||
        out.shape[0] < 1 || out.shape[1] != n || st.shape[0] != out.shape[0] * ratio ||
        st.shape[1] != 2 * n || (page && rad_tensor_numel(page) < out.shape[0]))
        return R3D_NO(RAD_E_SHAPE);
    if (st.dtype != RAD_F32 || out.dtype != RAD_BF16 || (page && page->dtype != RAD_I32))
        return R3D_NO(RAD_E_DTYPE);
    const long W = out.shape[0];
    long pgs = 0;
    if (!mat(st, RAD_F32, W * ratio, 2 * n) || !mat(out, RAD_BF16, W, n) ||
        (page && !lin_step(*page, &pgs)))
        return R3D_NO(RAD_E_SHAPE);
    ELEM_EMIT(stream, softmax_pool_kernel,
              dim3((unsigned)((n + 255) / 256), grid_rows(W)), dim3(256),
              (const float*)st.data, (long)st.stride[0], (uint16_t*)out.data,
              (long)out.stride[0], page ? (const int32_t*)page->data : nullptr, pgs,
              (int)n, (int)ratio, W);
    return RAD_OK;
}

/* ==================================================================== entry_store
 * One thread an element; a block's n values land at pg * n as libref writes them. */

__device__ __forceinline__ void entry_store_run(const uint16_t* x, long xp, const int32_t* page,
                                                long pgs, uint16_t* cache, long blocks,
                                                int n, long W) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    for (long w = blockIdx.y; w < W; w += gridDim.y) {
        const long pg = page[w * pgs];
        if (pg < 0 || pg >= blocks) continue;
        cache[pg * n + i] = ds_bf16(ds_bf(x[w * xp + i]));
    }
}
__global__ __launch_bounds__(256) void entry_store_kernel(const uint16_t* x, long xp,
                                                          const int32_t* page, long pgs,
                                                          uint16_t* cache, long blocks, int n,
                                                          long W) {
    entry_store_run(x, xp, page, pgs, cache, blocks, n, W);
}

/* format e4m3_e4m3_16 / e4m3_ue8m0_32: one thread a block of an entry packs it with
 * rad_kv_fp8.h's own code (libref's bytes); the entry's last thread zeroes its padding. */
__device__ __forceinline__ void entry_store_fp8_run(const uint16_t* x, long xp,
                                                    const int32_t* page, long pgs, uint8_t* cache,
                                                    long blocks, int n, long ne, int f, long W) {
    const int nb = (int)rad_kvf_block(f), nblk = n / nb;
    const int b = blockIdx.x * 256 + threadIdx.x;
    if (b >= nblk) return;
    for (long w = blockIdx.y; w < W; w += gridDim.y) {
        const long pg = page[w * pgs];
        if (pg < 0 || pg >= blocks) continue;
        float v[32];
        const uint16_t* xr = x + w * xp + (long)b * nb;
        for (int i = 0; i < nb; ++i) v[i] = ds_bf(xr[i]);
        uint8_t c[32];
        uint8_t* e = cache + pg * ne;
        e[n + b] = rad_kvf_pack_block(f, v, c);
        for (int i = 0; i < nb; ++i) e[(long)b * nb + i] = c[i];
        if (b == nblk - 1)
            for (long i = n + nblk; i < ne; ++i) e[i] = 0;
    }
}
__global__ __launch_bounds__(256) void entry_store_fp8_kernel(const uint16_t* x, long xp,
                                                              const int32_t* page, long pgs,
                                                              uint8_t* cache, long blocks, int n,
                                                              long ne, int f, long W) {
    entry_store_fp8_run(x, xp, page, pgs, cache, blocks, n, ne, f, W);
}

int entry_store_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3 || !a->t[0].data || !a->t[1].data || !a->t[2].data) return RAD_E_INVAL;
    const RadTensor &x = a->t[0], &page = a->t[1], &cache = a->t[2];
    const long n = (long)r3d_geti_or(a, "n", 0), bs = (long)r3d_geti_or(a, "block_size", 0);
    const int f = rad_kvf_parse(r3d_gets(a, "format"));
    if (f < 0) return R3D_NO(RAD_E_UNSUPPORTED);
    const long ne = f ? (long)rad_kvf_bytes(f, n) : n;
    if (n < 1 || n > INT_MAX || ne < 1 || bs < 1 || x.rank != 2 || x.shape[0] < 1 || x.shape[1] != n ||
        rad_tensor_numel(&page) < x.shape[0] || cache.rank != 4 || cache.shape[2] != bs ||
        cache.shape[1] * cache.shape[2] * cache.shape[3] != ne)
        return R3D_NO(RAD_E_SHAPE);
    if (x.dtype != RAD_BF16 || page.dtype != RAD_I32 || cache.dtype != (f ? RAD_F8E4M3 : RAD_BF16))
        return R3D_NO(RAD_E_DTYPE);
    const long W = x.shape[0];
    long pgs;
    if (!mat(x, RAD_BF16, W, n) || !lin_step(page, &pgs)) return R3D_NO(RAD_E_SHAPE);
    if (f) {
        if (!rad_tensor_is_contiguous(&cache)) return R3D_NO(RAD_E_SHAPE);
        const long nblk = n / rad_kvf_block(f);
        ELEM_EMIT(stream, entry_store_fp8_kernel,
                  dim3((unsigned)((nblk + 255) / 256), grid_rows(W)), dim3(256),
                  (const uint16_t*)x.data, (long)x.stride[0], (const int32_t*)page.data,
                  pgs, (uint8_t*)cache.data, (long)cache.shape[0], (int)n, ne, f, W);
        return RAD_OK;
    }
    ELEM_EMIT(stream, entry_store_kernel,
              dim3((unsigned)((n + 255) / 256), grid_rows(W)), dim3(256),
              (const uint16_t*)x.data, (long)x.stride[0], (const int32_t*)page.data, pgs,
              (uint16_t*)cache.data, (long)cache.shape[0], (int)n, W);
    return RAD_OK;
}

/* ==================================================================== embed_lookup_planes
 * One thread an output column: the token's code nibble (or byte), its table value if any, the
 * group's scale, the multiplier -- each product in f32, narrowed once. */

__device__ __forceinline__ void embed_planes_run(const int32_t* tok, long ts, const uint8_t* codes,
                                                 long rb, uint32_t cdt, const void* scale,
                                                 uint32_t sdt, long sp, long ss, const void* table,
                                                 uint32_t tdt, uint16_t* x, long xp, int E,
                                                 int G, long V, long voff, float mult, long M) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= E) return;
    for (long m = blockIdx.y; m < M; m += gridDim.y) {
        const long id = (long)tok[m * ts] - voff;
        float val = 0.0f;
        if (id >= 0 && id < V) {
            const uint8_t* row = codes + id * rb;
            int code;
            if (cdt == RAD_I8) {
                code = (int)(int8_t)row[i];
            } else if (cdt == RAD_U8) {
                code = (int)row[i];
            } else {
                const int u = (row[i >> 1] >> ((i & 1) * 4)) & 15;
                code = cdt == RAD_I4 ? (u ^ 8) - 8 : u;
            }
            const float v = table ? ds_ld(tdt, table, code) : (float)code;
            val = v * ds_ld(sdt, scale, id * sp + (long)(i / G) * ss) * mult;
        }
        x[m * xp + i] = ds_bf16(val);
    }
}
__global__ __launch_bounds__(256) void embed_planes_kernel(const int32_t* tok, long ts,
                                                           const uint8_t* codes, long rb,
                                                           uint32_t cdt, const void* scale,
                                                           uint32_t sdt, long sp, long ss,
                                                           const void* table, uint32_t tdt,
                                                           uint16_t* x, long xp, int E, int G,
                                                           long V, long voff, float mult, long M) {
    embed_planes_run(tok, ts, codes, rb, cdt, scale, sdt, sp, ss, table, tdt, x, xp, E, G, V, voff,
                     mult, M);
}

bool float_plane_dt(uint32_t dt) {
    return dt == RAD_F32 || dt == RAD_F16 || dt == RAD_BF16 || dt == RAD_F8E4M3 || dt == RAD_E8M0;
}
bool table_dt(uint32_t dt) {
    return dt == RAD_F32 || dt == RAD_F16 || dt == RAD_BF16 || dt == RAD_F8E4M3 || dt == RAD_I8 ||
           dt == RAD_U8;
}

int embed_planes_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5 || !a->t[0].data || !a->t[1].data || !a->t[2].data || !a->t[4].data)
        return RAD_E_INVAL;
    const RadTensor &tok = a->t[0], &cd = a->t[1], &sc = a->t[2], &tb = a->t[3], &x = a->t[4];
    const bool tab = tb.data != nullptr;
    const long E = (long)r3d_geti_or(a, "n_embd", 0), V = (long)r3d_geti_or(a, "n_vocab", 0);
    const long G = (long)r3d_geti_or(a, "group", 0), voff = (long)r3d_geti_or(a, "vocab_offset", 0);
    const float mult = (float)r3d_getf(a, "mult", 1.0);
    if (E <= 0 || E > INT_MAX || V <= 0 || G <= 0 || E % G || voff < 0 || cd.rank != 2 ||
        cd.shape[0] < V || cd.shape[1] != E || sc.rank != 2 || sc.shape[0] < V ||
        sc.shape[1] != E / G)
        return R3D_NO(RAD_E_SHAPE);
    const uint32_t cdt = cd.dtype;
    const int bits = (cdt == RAD_U4 || cdt == RAD_I4) ? 4 : (cdt == RAD_U8 || cdt == RAD_I8) ? 8 : 0;
    if (!bits) return R3D_NO(RAD_E_DTYPE);
    if (tab && (cdt == RAD_I4 || cdt == RAD_I8 || rad_tensor_numel(&tb) < (int64_t)1 << bits))
        return R3D_NO(RAD_E_DTYPE);
    if (!float_plane_dt(sc.dtype) || (tab && !table_dt(tb.dtype)) || tok.dtype != RAD_I32 ||
        x.dtype != RAD_BF16)
        return R3D_NO(RAD_E_DTYPE);
    const long rb = (long)rad_dtype_bytes(cdt, E);
    const long nx = (long)rad_tensor_numel(&x);
    if (rb <= 0 || nx < E || nx % E) return R3D_NO(RAD_E_SHAPE);
    const long M = nx / E;
    long xp;
    if (x.rank == 2 && x.shape[1] == E) {
        if (x.stride[1] != 1) return R3D_NO(RAD_E_SHAPE);
        xp = (long)x.stride[0];
    } else if (rad_tensor_is_contiguous(&x)) {
        xp = E;
    } else {
        return R3D_NO(RAD_E_SHAPE);
    }
    long ts;
    if (rad_tensor_numel(&tok) < M || !lin_step(tok, &ts)) return R3D_NO(RAD_E_SHAPE);
    ELEM_EMIT(stream, embed_planes_kernel,
              dim3((unsigned)((E + 255) / 256), grid_rows(M)), dim3(256),
              (const int32_t*)tok.data, ts, (const uint8_t*)cd.data, rb, cdt,
              (const void*)sc.data, sc.dtype, (long)sc.stride[0], (long)sc.stride[1],
              tab ? (const void*)tb.data : nullptr, tab ? tb.dtype : 0u,
              (uint16_t*)x.data, xp, (int)E, (int)G, V, voff, mult, M);
    return RAD_OK;
}

/* ===================== ds41_vit_rope2d / ds41_pack3x3 (the tower's own geometry, ref_pixtral.cpp)
 * rope2d: one workgroup a row. Each column i of the rotary half carries (axis, j) -- axis = i /
 * (D/4) picks coord[0] or coord[1], and the angle is pos * theta^(-2j/(D/2)) -- so the two axes
 * ride one ladder as HF's apply_rotary does. Both q and k are rotated, v is untouched, and each
 * product narrows once. pack3x3: one workgroup an output row; the workgroup first walks the
 * segments' grids (h*w patches each, ceil(h/K) * ceil(w/K) rows each) to find its segment and
 * cell, then fills K*K*N values, zeros where the padded grid runs past the true grid. */

template <uint32_t DT>
__device__ __forceinline__ void ds_put(void* p, long i, float v) {
    if (DT == RAD_BF16) ((uint16_t*)p)[i] = ds_bf16(v);
    else ((float*)p)[i] = v;
}

template <uint32_t DT>
__global__ __launch_bounds__(64) void ds41_vit_rope2d_kernel(void* x, long xp, const int32_t* crd,
                                                             long ca, long cb, long m, int D, int H,
                                                             float theta) {
    const long p = blockIdx.x;
    if (p >= m) return;
    const int rot = D / 2, quad = D / 4;
    const int row = crd[0 * ca + p * cb], col = crd[1 * ca + p * cb];
    for (int h = 0; h < 2 * H; ++h)
        for (int i = threadIdx.x; i < rot; i += blockDim.x) {
            const int axis = i / quad, j = i % quad;
            const float pos = (float)(axis ? col : row);
            const float inv = 1.0f / __powf(theta, (float)(2 * j) / (float)rot);
            const float ang = pos * inv;
            const float c = cosf(ang), s = sinf(ang);
            const long u = p * xp + (long)(h * D + i), v = u + rot;
            const float a = ds_ld(DT, x, u), b = ds_ld(DT, x, v);
            ds_put<DT>(x, u, a * c - b * s);
            ds_put<DT>(x, v, b * c + a * s);
        }
}

template <uint32_t DT>
__global__ __launch_bounds__(256) void ds41_pack3x3_kernel(const void* x, long xp,
                                                           const int32_t* crd, long ca, long cb,
                                                           void* y, long yp, long M, long N, int K) {
    const long r = blockIdx.x;
    long p = 0, rr = 0, h = 0, w = 0, seg = 0;
    int oy = 0, ox = 0;
    while (p < M) {
        const long hh = crd[2 * ca + p * cb], ww = crd[3 * ca + p * cb];
        if (hh <= 0 || ww <= 0) break;
        const long oh = (hh + K - 1) / K, ow = (ww + K - 1) / K;
        if (r < rr + oh * ow) {
            seg = p;
            h = hh;
            w = ww;
            oy = (int)((r - rr) / ow);
            ox = (int)((r - rr) % ow);
            break;
        }
        rr += oh * ow;
        p += hh * ww;
    }
    const long nb = (long)K * K * (long)N;
    /* Column order is the checkpoint's (channel, kernel row, kernel column): one merged block's
     * row is N pixels' worth of K*K patches, pixel-major, matching HF's unfold of the
     * (channel, row, col) view -- not patch-major. */
    for (long j = threadIdx.x; j < nb; j += blockDim.x) {
        const long cell = j % (long)(K * K), jj = j / (long)(K * K);
        const long yy = (long)oy * K + cell / K, xx = (long)ox * K + cell % K;
        float v = 0.0f;
        if (yy < h && xx < w) v = ds_ld(DT, x, (seg + yy * w + xx) * xp + jj);
        ds_put<DT>(y, r * yp + j, v);
    }
}

int vit_rope2d_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 2 || !a->t[0].data || !a->t[1].data) return RAD_E_INVAL;
    const RadTensor &x = a->t[0], &crd = a->t[1];
    /* The ranged M in the args is the band's upper bound, not this issue's rows. The view's
     * leading dimension is the count (brows / praw2). */
    const long m = x.rank == 2 ? (long)x.shape[0] : 0;
    const int D = (int)r3d_geti_or(a, "head_dim", 0), H = (int)r3d_geti_or(a, "n_head", 0);
    const float theta = (float)r3d_getf(a, "theta", 0);
    if (m < 1 || D < 4 || D % 4 || H < 1 || !std::isfinite(theta) || theta <= 0)
        return R3D_NO(RAD_E_SHAPE);
    if (x.rank != 2 || x.shape[0] < m || x.shape[1] != (long)3 * H * D || crd.rank != 2 ||
        crd.shape[0] < 2 || crd.shape[1] < m)
        return R3D_NO(RAD_E_SHAPE);
    if (crd.dtype != RAD_I32 || (x.dtype != RAD_BF16 && x.dtype != RAD_F32))
        return R3D_NO(RAD_E_DTYPE);
    const dim3 grid((unsigned)m);
    if (x.dtype == RAD_BF16)
        ELEM_EMIT(stream, ds41_vit_rope2d_kernel<RAD_BF16>, grid, dim3(64), x.data,
                  (long)x.stride[0], (const int32_t*)crd.data, (long)crd.stride[0],
                  (long)crd.stride[1], m, D, H, theta);
    else
        ELEM_EMIT(stream, ds41_vit_rope2d_kernel<RAD_F32>, grid, dim3(64), x.data,
                  (long)x.stride[0], (const int32_t*)crd.data, (long)crd.stride[0],
                  (long)crd.stride[1], m, D, H, theta);
    return RAD_OK;
}

/* ds41_span_rows: copy the three learned vectors into the typed-row table (row 0 start, 2
 * newline, 3 end; row 1 is the encoder's own rows and is not written). No arithmetic: one bf16
 * pair moves per element. */
__global__ __launch_bounds__(256) void ds41_span_rows_kernel(
    const uint16_t* __restrict__ s, const uint16_t* __restrict__ nl,
    const uint16_t* __restrict__ e, uint16_t* __restrict__ y, unsigned n, unsigned pitch) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        y[i] = s[i];
        y[2u * pitch + i] = nl[i];
        y[3u * pitch + i] = e[i];
    }
}

int span_rows_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4 || !a->t[0].data || !a->t[1].data || !a->t[2].data || !a->t[3].data)
        return R3D_NO(RAD_E_INVAL);
    const RadTensor &s = a->t[0], &nl = a->t[1], &e = a->t[2], &y = a->t[3];
    const long n = (long)r3d_geti_or(a, "n", 0);
    if (n < 1 || y.rank != 2 || y.shape[0] != 4 || y.shape[1] != n) return R3D_NO(RAD_E_SHAPE);
    if (y.dtype != RAD_BF16 || s.dtype != RAD_BF16 || nl.dtype != RAD_BF16 || e.dtype != RAD_BF16)
        return R3D_NO(RAD_E_DTYPE);
    if (y.stride[1] != 1 || y.stride[0] <= 0) return R3D_NO(RAD_E_SHAPE);
    if (rad_tensor_numel(&s) < n || rad_tensor_numel(&nl) < n || rad_tensor_numel(&e) < n)
        return R3D_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)((n + 255) / 256));
    ELEM_EMIT(stream, ds41_span_rows_kernel, grid, dim3(256), (const uint16_t*)s.data,
              (const uint16_t*)nl.data, (const uint16_t*)e.data,
              (uint16_t*)y.data, (unsigned)n, (unsigned)y.stride[0]);
    return RAD_OK;
}

int pack3x3_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3 || !a->t[0].data || !a->t[1].data || !a->t[2].data) return RAD_E_INVAL;
    const RadTensor &x = a->t[0], &crd = a->t[1], &y = a->t[2];
    const long m = x.rank == 2 ? (long)x.shape[0] : 0, N = (long)r3d_geti_or(a, "n", 0);
    const int K = (int)r3d_geti_or(a, "merge", 0);
    if (m < 1 || N < 1 || K < 2 || x.rank != 2 || x.shape[0] != m || x.shape[1] != N ||
        crd.rank != 2 || crd.shape[0] != 4 || crd.shape[1] != m || y.rank != 2 ||
        y.shape[1] != N * K * K) {
        return R3D_NO(RAD_E_SHAPE);
    }
    if (crd.dtype != RAD_I32 || x.dtype != y.dtype || (x.dtype != RAD_BF16 && x.dtype != RAD_F32))
        return R3D_NO(RAD_E_DTYPE);
    if (y.stride[1] != 1 || x.stride[1] != 1) return R3D_NO(RAD_E_SHAPE);
    /* The output row count is the issue's own view row count: the engine computes `rows` from the
     * segment grids (the same h and w values the coordinates carry) and passes it as y.shape[0].
     * Do NOT walk crd here. The host wrapper runs while the asynchronous coordinate upload may
     * still be in flight, so reading a raw device pointer returns the previous pass's
     * bytes (or zeros), and a computed `rows` of 0 aborts a valid step and stops the engine.
     * The device kernel walks crd at execution time, after the copy lands. */
    const long rows = (long)y.shape[0];
    if (rows < 1 || rows > m) return R3D_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)rows);
    if (x.dtype == RAD_BF16)
        ELEM_EMIT(stream, ds41_pack3x3_kernel<RAD_BF16>, grid, dim3(256), x.data,
                  (long)x.stride[0], (const int32_t*)crd.data, (long)crd.stride[0],
                  (long)crd.stride[1],
                  y.data, (long)y.stride[0], m, N, K);
    else
        ELEM_EMIT(stream, ds41_pack3x3_kernel<RAD_F32>, grid, dim3(256), x.data,
                  (long)x.stride[0], (const int32_t*)crd.data, (long)crd.stride[0],
                  (long)crd.stride[1], y.data,
                  (long)y.stride[0], m, N, K);
    return RAD_OK;
}

}  // namespace

extern "C" int r3d_rad_token_map(const RadArgs* a, RadStream s) { return token_map_body(a, s); }
extern "C" int r3d_rad_ds41_rope_rows(const RadArgs* a, RadStream s) { return rope_rows_body(a, s); }
extern "C" int r3d_rad_ds41_vit_rope2d(const RadArgs* a, RadStream s) { return vit_rope2d_body(a, s); }
extern "C" int r3d_rad_ds41_pack3x3(const RadArgs* a, RadStream s) { return pack3x3_body(a, s); }
extern "C" int r3d_rad_ds41_span_rows(const RadArgs* a, RadStream s) { return span_rows_body(a, s); }
extern "C" int r3d_rad_embed_lookup_planes(const RadArgs* a, RadStream s) { return embed_planes_body(a, s); }
extern "C" int r3d_rad_entry_store(const RadArgs* a, RadStream s) { return entry_store_body(a, s); }
extern "C" int r3d_rad_softmax_pool(const RadArgs* a, RadStream s) { return softmax_pool_body(a, s); }