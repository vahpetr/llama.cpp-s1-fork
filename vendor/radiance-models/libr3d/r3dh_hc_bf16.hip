// r3dh_hc_bf16.hip -- the gated residual (hyper-connections): hc_enter and hc_write.
//
// Qwen4-Exp carries a residual stream `hc` times the model width, with no pre-norm and no residual
// add: every block reads a data-dependent mix of the hc sub-streams and writes its output back into
// all of them with hc data-dependent gains. Schema: docs/OPS.md; composition:
// arch/common/rad_block_hc.h.
//
// `hc_enter` starts the stream (the embedding lookup's result copied into every sub-stream), and
// `hc_write` adds a block's gated product back into every sub-stream, in place on the unnormed
// stream. `hc_project` is the control vector's projection over the streams.
//
// Returns a negative code instead of throwing, for the reason given in r3dh_gemm_fp8a8.hip.
#include "r3dh_chain.h"
#include "r3dh.h"
#include "r3dh_args.h"
#include "r3dh_emit.h"
#include "r3dh_common.h"
#include "r3dh_gdn_args.h"
#include "r3dh_gdn_wmma.h"
#include <cstdint>

namespace {

constexpr int kWave    = 32;
constexpr int kThreads = 256;
constexpr int kWaves   = kThreads / kWave;
constexpr int kHcMax   = 8;      // streams; the reference refuses hc <= 1 and nothing needs > 8

/* ============================================================== hc_enter
 *
 * h[c][i] = x[i] for every stream. One launch per step; its own op because the embedding lookup's
 * weight is [vocab, n] and a wide output would need a different weight shape. */
__global__ __launch_bounds__(kThreads)
void hc_enter_kernel(const unsigned short* __restrict__ x, unsigned short* __restrict__ h,
                     long rows, long n, int hc, long xrow, long hrow) {
    const long r = blockIdx.x;
    if (r >= rows) return;
    const unsigned short* xp = x + r * xrow;
    unsigned short*       hp = h + r * hrow;
    for (long i = (long)blockIdx.y * kThreads + threadIdx.x; i < n; i += (long)gridDim.y * kThreads) {
        const unsigned short v = xp[i];
        for (int c = 0; c < hc; ++c) hp[(long)c * n + i] = v;
    }
}

/* ============================================================== hc_write
 *
 * h[c][i] += inj[c] * y[i], in place on the unnormed stream: the read's normalisation feeds the
 * block input and gates only, never the residual. */
__device__ __forceinline__ void hc_write_kernel_body(const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,
                     unsigned short* __restrict__ h,
                     long rows, long n, int hc, long yrow, long irow, long hrow) {
    const long r = blockIdx.x;
    if (r >= rows) return;
    /* Gains go through LDS, not a register array: with a runtime `hc`, `g[c]` would be a dynamic
     * private index, which the compiler spills to scratch. */
    __shared__ float s_g[kHcMax];
    if ((int)threadIdx.x < hc) s_g[threadIdx.x] = bf2f(inj[r * irow + threadIdx.x]);
    __syncthreads();
    const unsigned short* yp = y + r * yrow;
    unsigned short*       hp = h + r * hrow;
    for (long i = (long)blockIdx.y * kThreads + threadIdx.x; i < n; i += (long)gridDim.y * kThreads) {
        const float v = bf2f(yp[i]);
        for (int c = 0; c < hc; ++c) {
            unsigned short* p = hp + (long)c * n + i;
            *p = f2bf(bf2f(*p) + s_g[c] * v);
        }
    }
}

/* hc_write_kernel's chained form (r3dh_chain.h): the body above, bracketed so every block waits once and adds once. */
template <class CH = HaloUnchained>
__global__ __launch_bounds__(kThreads)
void hc_write_kernel(const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,
                     unsigned short* __restrict__ h,
                     long rows, long n, int hc, long yrow, long irow, long hrow) {
    if (CH::on) r3dh_chain_wait();
    hc_write_kernel_body(y, inj, h, rows, n, hc, yrow, irow, hrow);
    if (CH::on) r3dh_chain_done();
}

/* ============================================================== hc_project
 *
 * The control vector (core/cvec.h): h[s] -= scale * (h[s] . v) * v for each of the hc streams of a
 * row whose `on` flag is 1 -- llama.cpp's `--cvec-mode project`, issued after a layer's write into
 * the stream. ONE direction for every stream: the dot is per stream, against the same v. One
 * workgroup per (row, stream), and a zero flag is not read and not written, so an unprojected
 * request's stream is the stock model's.
 *
 * A nonzero flag also names the row's direction and mode: positive `sw` projects along the n
 * floats at `v + (sw - 1)` (1 is `v` itself), negative `sw` adds `scale * d` with `d` at
 * `v + (-sw - 1)` (-1 is `v` itself). With control-vector slots each row of one launch reads its
 * own slot's block of the table, and projection and additive rows may share one launch. */
__global__ __launch_bounds__(kThreads)
void hc_project_kernel(unsigned short* __restrict__ h, const float* __restrict__ v,
                       const int32_t* __restrict__ on, long rows, long n, long hrow, long vsep,
                       float scale) {
    const long r = blockIdx.x;
    if (r >= rows) return;
    const int32_t sw = on[r];
    if (sw == 0) return;                   /* a row's switch: the whole workgroup takes it */
    unsigned short* hp = h + r * hrow + (long)blockIdx.y * n;
    if (sw < 0) {
        const float* __restrict__ d = v + (-(long)sw - 1) + (long)blockIdx.y * vsep;
        for (long i = threadIdx.x; i < n; i += kThreads)
            hp[i] = f2bf(bf2f(hp[i]) + scale * d[i]);
        return;
    }
    const float* __restrict__ d = v + ((long)sw - 1) + (long)blockIdx.y * vsep; /* this row's direction */

    float acc = 0.0f;
    for (long i = threadIdx.x; i < n; i += kThreads) acc += bf2f(hp[i]) * d[i];
    /* A wave sums itself and the waves meet in LDS, at kWave 32: the shuttle is the wave's own
     * width here, not the 64 a 64-wide __shfl_down would assume but gfx12 does not run. */
    __shared__ float s_g[kWaves];
    const float w = r3dh_wave_sum(acc);
    if ((threadIdx.x % kWave) == 0) s_g[threadIdx.x / kWave] = w;
    __syncthreads();
    if (threadIdx.x == 0) {
        float g = 0.0f;
        for (int k = 0; k < kWaves; ++k) g += s_g[k];
        s_g[0] = g * scale;
    }
    __syncthreads();

    const float g = s_g[0];
    for (long i = threadIdx.x; i < n; i += kThreads) hp[i] = f2bf(bf2f(hp[i]) - g * d[i]);
}
}  // namespace

enum { HCE_X = 0, HCE_H };
enum { HCW_Y = 0, HCW_INJ, HCW_H };

static int hc_common(const RadArgs* a, const RadTensor* h, long long* rows, long long* n,
                     long long* hc, long long* hrow, long long hc_min = 2) {
    *n  = r3dh_geti_or(a, "n", 0);
    *hc = r3dh_geti_or(a, "hc", 0);
    if (*n <= 0 || *hc < hc_min || *hc > kHcMax) return R3DH_NO(RAD_E_SHAPE);
    const long long HN = *n * *hc;
    *hrow = r3dh_rows_pitch(h, HN, rows);
    if (*hrow < 0 || *rows <= 0) return R3DH_NO(RAD_E_STRIDE);
    return RAD_OK;
}

extern "C" int r3d_rad_hc_enter(const RadArgs* a, RadStream s) {
    const RadTensor* x = r3dh_opt(a, HCE_X);
    const RadTensor* h = r3dh_opt(a, HCE_H);
    if (!x || !h) return R3DH_NO(RAD_E_INVAL);
    R3DH_DT(x, RAD_BF16); R3DH_DT(h, RAD_BF16);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    long long xrows = 0;
    const long long xrow = r3dh_rows_pitch(x, n, &xrows);
    if (xrow < 0 || xrows < rows) return R3DH_NO(RAD_E_STRIDE);

    const unsigned blocks = (unsigned)((n + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(hc_enter_kernel, dim3((unsigned)rows, blocks), dim3(kThreads), 0,
                       (hipStream_t)s, (const unsigned short*)x->data, (unsigned short*)h->data,
                       (long)rows, (long)n, (int)hc, (long)xrow, (long)hrow);
    return hipGetLastError() == hipSuccess ? RAD_OK : R3DH_NO(RAD_E_DEVICE);
}

extern "C" int r3d_rad_hc_write(const RadArgs* a, RadStream stream) {
    const RadTensor* y   = r3dh_opt(a, HCW_Y);
    const RadTensor* inj = r3dh_opt(a, HCW_INJ);
    const RadTensor* h   = r3dh_opt(a, HCW_H);
    if (!y || !inj || !h) return R3DH_NO(RAD_E_INVAL);
    R3DH_DT(y, RAD_BF16); R3DH_DT(inj, RAD_BF16); R3DH_DT(h, RAD_BF16);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    long long yrows = 0, irows = 0;
    const long long yrow = r3dh_rows_pitch(y, n, &yrows);
    const long long irow = r3dh_rows_pitch(inj, hc, &irows);
    if (yrow < 0 || irow < 0 || yrows < rows || irows < rows) return R3DH_NO(RAD_E_STRIDE);

    const unsigned blocks = (unsigned)((n + kThreads - 1) / kThreads);
    /* The chained form (r3dh_chain.h) where the row resolved with `chain`. */
#define R3DH_HCW(CH)                                                                              \
    R3DH_EMIT(stream, hc_write_kernel<CH>, dim3((unsigned)rows, blocks), dim3(kThreads), 0,       \
              (const unsigned short*)y->data, (const unsigned short*)inj->data,                   \
              (unsigned short*)h->data, (long)rows, (long)n, (int)hc, (long)yrow, (long)irow,      \
              (long)hrow)
    const int erc = r3dh_geti_or(a, "chain", 0) != 0 && rows <= 64 ? R3DH_HCW(r4dchain)
                                                                  : R3DH_HCW(HaloUnchained);
#undef R3DH_HCW
    return erc;
}

enum { HCP_H = 0, HCP_V, HCP_ON };

/* The control vector's projection. `v` is one layer's unit direction, [n], used for EVERY stream
 * (the dot is per stream against the same direction): a [hc, n] table is refused here rather than
 * read as one direction a stream, which is what a per-stream offset would silently do. */
extern "C" int r3d_rad_hc_project(const RadArgs* a, RadStream stream) {
    const RadTensor* h  = r3dh_opt(a, HCP_H);
    const RadTensor* v  = r3dh_opt(a, HCP_V);
    const RadTensor* on = r3dh_opt(a, HCP_ON);
    if (!h || !v || !on) return R3DH_NO(RAD_E_INVAL);
    R3DH_DT(h, RAD_BF16); R3DH_DT(v, RAD_F32); R3DH_DT(on, RAD_I32);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1);
    if (rc != RAD_OK) return rc;
    const long long vsep = r3dh_geti_or(a, "vsep", 0);
    if (vsep != 0 && vsep != n) return R3DH_NO(RAD_E_SHAPE);
    long long vrows = 0, onrows = 0;
    if (r3dh_rows_pitch(v, n, &vrows) < 0 || (vsep == 0 ? vrows != 1 : vrows < hc))
        return R3DH_NO(RAD_E_STRIDE);
    if (r3dh_rows_pitch(on, 1, &onrows) < 0 || onrows < rows) return R3DH_NO(RAD_E_STRIDE);

    return R3DH_EMIT(stream, hc_project_kernel, dim3((unsigned)rows, (unsigned)hc), dim3(kThreads),
                    0, (unsigned short*)h->data, (const float*)v->data,
                    (const int32_t*)on->data, (long)rows, (long)n, (long)hrow, (long)vsep,
                    (float)r3dh_getf(a, "scale", 1.0));
}
