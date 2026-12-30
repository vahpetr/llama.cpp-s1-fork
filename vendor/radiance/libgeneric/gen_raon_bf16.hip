/* gen_raon_bf16.hip -- Raon-1's multi-stream residual (Raon_mHC) and the RDA erase/write fold.
 *
 * All three Raon_mHC ops run on the card: the selector and the two stream rewrites, with
 * libref/ref_raon_mhc.cpp the oracle for each and libref/ref_rda.cpp the oracle for the V
 * scale. The rounding discipline follows the references: the gates and chart matrix are read
 * as the stored f32 the route writes, the streams and branch as stored bf16, the products and
 * sums run in f32, and the store is the op's one rounding to the model dtype.
 */
#include "gen_plugin.h"
#include "gen_common.h"

#include <hip/hip_runtime.h>
#include <cmath>

namespace {

constexpr int kThreads    = 256;
constexpr int kMaxStreams = 8;  // the arch block refuses streams outside 2..8
constexpr int kMaxSel     = 2 * kMaxStreams + (kMaxStreams - 1) * (kMaxStreams - 1);

__device__ __forceinline__ float rr_sig(float x) {
    return 1.0f / (1.0f + (float)std::exp((double)-x));
}

/* raon_mhc_route: grid (1, rows), thread 0 owns the f64 squared norm and the Helmert chart,
 * threads 1..sel own the selector columns (model-dtype GEMM rounded to bf16 before the scale). */
__global__ __launch_bounds__(kThreads)
void raon_mhc_route_kernel(const unsigned short* __restrict__ stream,
                           const unsigned short* __restrict__ fn,
                           const float* __restrict__ scale, const float* __restrict__ base,
                           float* __restrict__ hpre, float* __restrict__ hpost,
                           float* __restrict__ hres,
                           long rows, long n, int s, float eps, float pf,
                           long srow, long frow, long hrow, long prow, long rrow) {
    const long hn = n * s;
    const int nm = s - 1, m = nm * nm, sel = 2 * s + m;
    __shared__ float s_q[kMaxStreams][kMaxStreams - 1];
    __shared__ float s_b[kMaxStreams][kMaxStreams];
    __shared__ float s_z[kMaxSel];
    __shared__ float s_inv;
    if (threadIdx.x == 0) {
        for (int i = 0; i < kMaxStreams; ++i)
            for (int c = 0; c < kMaxStreams - 1; ++c) s_q[i][c] = 0.0f;
        for (int k = 1; k < s; ++k) {
            for (int i = 0; i < k; ++i) s_q[i][k - 1] = 1.0f;
            s_q[k][k - 1] = -(float)k;
            const float sc = 1.0f / std::sqrt((float)k * (float)(k + 1));
            for (int i = 0; i < s; ++i) s_q[i][k - 1] *= sc;
        }
        const float invs = 1.0f / (float)s;
        for (int i = 0; i < s; ++i)
            for (int j = 0; j < s; ++j)
                s_b[i][j] = 0.5f * ((i == j) ? 1.0f + invs : invs);
    }
    for (long r = (long)blockIdx.y; r < rows; r += (long)gridDim.y) {
        const unsigned short* sp = stream + r * srow;
        if (threadIdx.x == 0) {
            double sq = 0.0;
            for (long i = 0; i < hn; ++i) {
                const double v = (double)bf16_to_f32(sp[i]);
                sq += v * v;
            }
            s_inv = 1.0f / std::sqrt((float)(sq / (double)hn) + eps);
        }
        if (threadIdx.x > 0 && (int)threadIdx.x <= sel) {
            const unsigned short* fp = fn + ((long)threadIdx.x - 1) * frow;
            float acc = 0.0f;
            for (long i = 0; i < hn; ++i) acc += bf16_to_f32(sp[i]) * bf16_to_f32(fp[i]);
            s_z[threadIdx.x - 1] = bf16_to_f32(f32_to_bf16(acc));
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const float inv = s_inv;
            const float alp = scale[0], app = scale[1], az = scale[2], gam = rr_sig(scale[3]);
            for (int k = 0; k < sel; ++k) s_z[k] *= inv;
            float* hp = hpre + r * hrow;
            float* ho = hpost + r * prow;
            for (int c = 0; c < s; ++c) {
                hp[c] = rr_sig(alp * s_z[c] + base[c]);
                ho[c] = pf * rr_sig(app * s_z[s + c] + base[s + c]);
            }
            float tz[kMaxStreams - 1][kMaxStreams - 1];
            for (int k = 0; k < nm; ++k)
                for (int b = 0; b < nm; ++b)
                    tz[k][b] = az * s_z[2 * s + k * nm + b] + base[2 * s + k * nm + b];
            float mq[kMaxStreams][kMaxStreams - 1];
            for (int i = 0; i < s; ++i)
                for (int b = 0; b < nm; ++b) {
                    float acc = 0.0f;
                    for (int k = 0; k < nm; ++k) acc += s_q[i][k] * tz[k][b];
                    mq[i][b] = acc;
                }
            float e[kMaxStreams][kMaxStreams];
            for (int i = 0; i < s; ++i)
                for (int j = 0; j < s; ++j) {
                    float acc = 0.0f;
                    for (int k = 0; k < nm; ++k) acc += mq[i][k] * s_q[j][k];
                    e[i][j] = acc;
                }
            float rho = 0.0f;
            for (int k = 0; k < s * s; ++k) {
                const float v = -e[k / s][k % s] / s_b[k / s][k % s];
                if (v > rho) rho = v;
            }
            const float esc = 1.0f / (1.0f + rho);
            float* hr = hres + r * rrow;
            for (int i = 0; i < s; ++i)
                for (int j = 0; j < s; ++j) {
                    const float phi = s_b[i][j] + esc * e[i][j];
                    hr[i * s + j] = (1.0f - gam) * (i == j ? 1.0f : 0.0f) + gam * phi;
                }
        }
        __syncthreads();
    }
}

/* raon_mhc_agg: x[i] = sum_c h_pre[c] * stream[c][i], one rounding at the store. */
__global__ __launch_bounds__(kThreads)
void raon_mhc_agg_kernel(const unsigned short* __restrict__ stream, const float* __restrict__ hpre,
                         unsigned short* __restrict__ y,
                         long rows, long n, int s, long srow, long hrow, long yrow) {
    __shared__ float s_g[kMaxStreams];
    for (long r = (long)blockIdx.y; r < rows; r += (long)gridDim.y) {
        if ((int)threadIdx.x < s) s_g[threadIdx.x] = hpre[r * hrow + threadIdx.x];
        __syncthreads();
        const unsigned short* sp = stream + r * srow;
        unsigned short*       yp = y + r * yrow;
        for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < n; i += (long)gridDim.x * kThreads) {
            float acc = 0.0f;
            for (int c = 0; c < s; ++c) acc += s_g[c] * bf16_to_f32(sp[(long)c * n + i]);
            yp[i] = f32_to_bf16(acc);
        }
        __syncthreads();
    }
}

/* raon_mhc_mix: out[i][k] = h_post[i] * branch[k] + sum_j h_res[i][j] * stream[j][k]. */
__global__ __launch_bounds__(kThreads)
void raon_mhc_mix_kernel(const unsigned short* __restrict__ stream,
                         const unsigned short* __restrict__ branch,
                         const float* __restrict__ hpost, const float* __restrict__ hres,
                         unsigned short* __restrict__ out,
                         long rows, long n, int s, long srow, long brow, long prow, long rrow,
                         long orow) {
    __shared__ float s_post[kMaxStreams];
    __shared__ float s_res[kMaxStreams][kMaxStreams];
    const long bps = (n + kThreads - 1) / kThreads;
    const int  i   = blockIdx.x / bps;
    const long k0  = ((long)blockIdx.x - (long)i * bps) * kThreads + threadIdx.x;
    for (long r = (long)blockIdx.y; r < rows; r += (long)gridDim.y) {
        for (int t = threadIdx.x; t < s; t += kThreads) s_post[t] = hpost[r * prow + t];
        for (int t = threadIdx.x; t < s * s; t += kThreads) s_res[t / s][t % s] = hres[r * rrow + t];
        __syncthreads();
        const unsigned short* sp = stream + r * srow;
        const unsigned short* bp = branch + r * brow;
        unsigned short*       op = out + r * orow;
        for (long k = k0; k < n; k += bps * kThreads) {
            float acc = s_post[i] * bf16_to_f32(bp[k]);
            for (int j = 0; j < s; ++j) acc += s_res[i][j] * bf16_to_f32(sp[(long)j * n + k]);
            op[(long)i * n + k] = f32_to_bf16(acc);
        }
        __syncthreads();
    }
}

/* rda_v_scale: o[i] = v[i] * exp(logsigmoid(beta + delta) - logsigmoid(beta)), per (row, head). */
__device__ __forceinline__ float rv_logsig(float x) {
    const float e = (x >= 0.0f) ? (float)exp(-(double)x) : (float)exp((double)x);
    const float l = (float)log1p((double)e);
    return (x >= 0.0f) ? -l : x - l;
}

__global__ __launch_bounds__(kThreads)
void rda_v_scale_kernel(const unsigned short* __restrict__ v, const float* __restrict__ beta,
                        const float* __restrict__ delta, unsigned short* __restrict__ o,
                        long rows, long H, long D, long vrow, long brow, long drow, long orow) {
    const int h = (int)blockIdx.x;
    __shared__ float s_scale;
    for (long r = (long)blockIdx.y; r < rows; r += (long)gridDim.y) {
        if (threadIdx.x == 0) {
            const float b = beta[r * brow + h];
            const float d = delta[r * drow + h];
            s_scale = (float)exp((double)(rv_logsig(b + d) - rv_logsig(b)));
        }
        __syncthreads();
        const unsigned short* vp = v + r * vrow + (long)h * D;
        unsigned short*       op = o + r * orow + (long)h * D;
        for (long i = threadIdx.x; i < D; i += kThreads) op[i] = f32_to_bf16(bf16_to_f32(vp[i]) * s_scale);
        __syncthreads();
    }
}

}  // namespace

extern "C" int gen_rad_raon_mhc_route(const RadArgs* a, RadStream stream) {
    const RadTensor *stm = gen_opt(a, 0), *fn = gen_opt(a, 1), *scale = gen_opt(a, 2),
                    *base = gen_opt(a, 3), *hpre = gen_opt(a, 4), *hpost = gen_opt(a, 5),
                    *hres = gen_opt(a, 6);
    if (!stm || !fn || !scale || !base || !hpre || !hpost || !hres) return GEN_NO(RAD_E_INVAL);
    GEN_DT(stm, RAD_BF16); GEN_DT(fn, RAD_BF16); GEN_DT(scale, RAD_F32); GEN_DT(base, RAD_F32);
    GEN_DT(hpre, RAD_F32); GEN_DT(hpost, RAD_F32); GEN_DT(hres, RAD_F32);
    const long long n = gen_geti_or(a, "n", 0), s = gen_geti_or(a, "streams", 0);
    if (n <= 0 || s < 2 || s > kMaxStreams) return GEN_NO(RAD_E_SHAPE);
    const float eps = (float)gen_getf(a, "eps", 1e-5), pf = (float)gen_getf(a, "post_factor", 2.0);
    const long long sel = 2 * s + (s - 1) * (s - 1);
    long long rows = 0, fnrows = 0, prows = 0, orows = 0, rrows = 0;
    const long long srow = gen_rows_pitch(stm, n * s, &rows);
    const long long frow = gen_rows_pitch(fn, n * s, &fnrows);
    const long long hrow = gen_rows_pitch(hpre, s, &prows);
    const long long prow = gen_rows_pitch(hpost, s, &orows);
    const long long rrow = gen_rows_pitch(hres, s * s, &rrows);
    if (srow < 0 || frow < 0 || hrow < 0 || prow < 0 || rrow < 0 || rows <= 0 || fnrows < sel ||
        prows < rows || orows < rows || rrows < rows)
        return GEN_NO(RAD_E_STRIDE);
    if (gen_numel(scale) < 4 || gen_numel(base) < sel || !gen_contig(scale) || !gen_contig(base))
        return GEN_NO(RAD_E_SHAPE);

    const unsigned gy = (unsigned)(rows < 65535 ? rows : 65535);
    return GEN_EMIT(stream, raon_mhc_route_kernel, dim3(1, gy), dim3(kThreads), 0,
                    (const unsigned short*)stm->data, (const unsigned short*)fn->data,
                    (const float*)scale->data, (const float*)base->data,
                    (float*)hpre->data, (float*)hpost->data, (float*)hres->data,
                    (long)rows, (long)n, (int)s, eps, pf,
                    (long)srow, (long)frow, (long)hrow, (long)prow, (long)rrow);
}

extern "C" int gen_rad_raon_mhc_agg(const RadArgs* a, RadStream stream) {
    const RadTensor *stm = gen_opt(a, 0), *hpre = gen_opt(a, 1), *y = gen_opt(a, 2);
    if (!stm || !hpre || !y) return GEN_NO(RAD_E_INVAL);
    GEN_DT(stm, RAD_BF16); GEN_DT(hpre, RAD_F32); GEN_DT(y, RAD_BF16);
    const long long n = gen_geti_or(a, "n", 0), s = gen_geti_or(a, "streams", 0);
    if (n <= 0 || s < 2 || s > kMaxStreams) return GEN_NO(RAD_E_SHAPE);
    long long rows = 0, srows = 0, yrows = 0;
    const long long srow = gen_rows_pitch(stm, n * s, &srows);
    const long long hrow = gen_rows_pitch(hpre, s, &rows);
    const long long yrow = gen_rows_pitch(y, n, &yrows);
    if (rows <= 0) return GEN_NO(RAD_E_SHAPE);
    if (srow < 0 || hrow < 0 || yrow < 0 || srows < rows || yrows < rows)
        return GEN_NO(RAD_E_STRIDE);

    const unsigned blocks = (unsigned)((n + kThreads - 1) / kThreads);
    const unsigned gy = (unsigned)(rows < 65535 ? rows : 65535);
    return GEN_EMIT(stream, raon_mhc_agg_kernel, dim3(blocks, gy), dim3(kThreads), 0,
                    (const unsigned short*)stm->data, (const float*)hpre->data,
                    (unsigned short*)y->data, (long)rows, (long)n, (int)s,
                    (long)srow, (long)hrow, (long)yrow);
}

extern "C" int gen_rad_raon_mhc_mix(const RadArgs* a, RadStream stream) {
    const RadTensor *stm = gen_opt(a, 0), *br = gen_opt(a, 1), *hpost = gen_opt(a, 2),
                    *hres = gen_opt(a, 3), *out = gen_opt(a, 4);
    if (!stm || !br || !hpost || !hres || !out) return GEN_NO(RAD_E_INVAL);
    GEN_DT(stm, RAD_BF16); GEN_DT(br, RAD_BF16); GEN_DT(hpost, RAD_F32); GEN_DT(hres, RAD_F32);
    GEN_DT(out, RAD_BF16);
    const long long n = gen_geti_or(a, "n", 0), s = gen_geti_or(a, "streams", 0);
    if (n <= 0 || s < 2 || s > kMaxStreams) return GEN_NO(RAD_E_SHAPE);
    long long rows = 0, srows = 0, brows = 0, prows = 0, rrows = 0;
    const long long srow = gen_rows_pitch(stm, n * s, &srows);
    const long long brow = gen_rows_pitch(br, n, &brows);
    const long long prow = gen_rows_pitch(hpost, s, &prows);
    const long long rrow = gen_rows_pitch(hres, s * s, &rrows);
    const long long orow = gen_rows_pitch(out, n * s, &rows);
    if (rows <= 0) return GEN_NO(RAD_E_SHAPE);
    if (srow < 0 || brow < 0 || prow < 0 || rrow < 0 || orow < 0 || srows < rows ||
        brows < rows || prows < rows || rrows < rows)
        return GEN_NO(RAD_E_STRIDE);

    const unsigned bps = (unsigned)((n + kThreads - 1) / kThreads);
    const unsigned gy = (unsigned)(rows < 65535 ? rows : 65535);
    return GEN_EMIT(stream, raon_mhc_mix_kernel, dim3((unsigned)s * bps, gy),
                    dim3(kThreads), 0,
                    (const unsigned short*)stm->data, (const unsigned short*)br->data,
                    (const float*)hpost->data, (const float*)hres->data,
                    (unsigned short*)out->data, (long)rows, (long)n, (int)s,
                    (long)srow, (long)brow, (long)prow, (long)rrow, (long)orow);
}

extern "C" int gen_rad_rda_v_scale(const RadArgs* a, RadStream stream) {
    const RadTensor *v = gen_opt(a, 0), *beta = gen_opt(a, 1), *delta = gen_opt(a, 2),
                    *o = gen_opt(a, 3);
    if (!v || !beta || !delta || !o) return GEN_NO(RAD_E_INVAL);
    GEN_DT(v, RAD_BF16); GEN_DT(beta, RAD_F32); GEN_DT(delta, RAD_F32); GEN_DT(o, RAD_BF16);
    const long long H = gen_geti_or(a, "heads", 0), D = gen_geti_or(a, "head_v", 0);
    if (H <= 0 || D <= 0) return GEN_NO(RAD_E_SHAPE);
    long long rows = 0, orows = 0, brows = 0, drows = 0;
    const long long vrow = gen_rows_pitch(v, H * D, &rows);
    const long long orow = gen_rows_pitch(o, H * D, &orows);
    const long long brow = gen_rows_pitch(beta, H, &brows);
    const long long drow = gen_rows_pitch(delta, H, &drows);
    if (rows <= 0) return GEN_NO(RAD_E_SHAPE);
    if (vrow < 0 || orow < 0 || brow < 0 || drow < 0 || orows < rows || brows < rows ||
        drows < rows)
        return GEN_NO(RAD_E_STRIDE);

    const unsigned gy = (unsigned)(rows < 65535 ? rows : 65535);
    return GEN_EMIT(stream, rda_v_scale_kernel, dim3((unsigned)H, gy), dim3(kThreads),
                    0, (const unsigned short*)v->data, (const float*)beta->data,
                    (const float*)delta->data, (unsigned short*)o->data,
                    (long)rows, (long)H, (long)D, (long)vrow, (long)brow, (long)drow, (long)orow);
}
