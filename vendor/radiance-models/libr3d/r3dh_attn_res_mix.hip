/* Ported from libr4d/r4d_inkling.hip's attn_res_mix3/4 section, verbatim but for the
 * r4d_ -> r3dh_ rename (wave 2, worker F; P1 rows): the kernels are pure scalar (no
 * WMMA, no gfx12 intrinsic), so the body is unchanged; the chain tag keeps libr4d's
 * spelling (r3dh_chain.h defines r4dchain / HaloUnchained). The file's other Inkling
 * fusions (loop_ctl, plane_copy, kv_clip, qr_l2_clip) are not on this ledger and are
 * not ported. libr4d is the control for the rows. */
#include "r3dh_args.h"
#include "r3dh_chain.h"
#include "r3dh_common.h"
#include "r3dh_emit.h"
#include "rad_plugin.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace {

#define R3DH_INK_CHK() do { hipError_t e_ = hipGetLastError();                        \
                           if (e_ != hipSuccess) return R3DH_NO(RAD_E_DEVICE); } while (0)


__device__ __forceinline__ uint4 ink_ld_u4(const void* p) {
    return *(const uint4*)p;
}

__device__ __forceinline__ void ink_st_u4(void* p, uint4 v) {
    *(uint4*)p = v;
}


constexpr int kMixThr      = 256;
constexpr int kMixWaves    = kMixThr / 32;
constexpr int kMixFastK    = 5;
constexpr int kMixMaxK     = 16;
constexpr int kMixMaxElem  = 12;   /* 12 * 256 = 3072 */
constexpr int kMixVec8Elem = 2;    /* 2 * 8 * 256 = 4096 */

__device__ __forceinline__ uint16_t ink_tobf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

template <int NQ>
struct MultiMixArgs {
    const uint16_t* st;
    long long st_ps, st_rs;
    const uint16_t* cur;
    long long cur_rs;
    const float* q[NQ];
    const void*  w[NQ];
    uint16_t*    y[NQ];
    long long    y_rs[NQ];
    int M, n, nS, has_w, w_bf16;
    float eps;
};

template <int NQ>
__device__ __forceinline__ float mix_load_w(const MultiMixArgs<NQ>& A, int qi, int c) {
    return A.w_bf16 ? bf16_to_f32(((const uint16_t*)A.w[qi])[c]) : ((const float*)A.w[qi])[c];
}

template <int NQ>
__device__ __forceinline__ float mix_val(const MultiMixArgs<NQ>& A, int t, int i, int c) {
    return i < A.nS ? bf16_to_f32(A.st[i * A.st_ps + t * A.st_rs + c])
                    : bf16_to_f32(A.cur[t * A.cur_rs + c]);
}

template <int NQ>
__device__ __forceinline__ void attn_res_multi_fast_body(MultiMixArgs<NQ> A) {
    constexpr int kRedCols = kMixFastK + NQ * kMixFastK;
    __shared__ float s_red[kMixWaves][kRedCols];
    __shared__ float s_pr[NQ][kMixFastK];
    __shared__ float s_wsm[NQ][kMixWaves];
    __shared__ float s_rq[NQ];

    const int t = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (t >= A.M) return;
    const int lane = tid & 31, wave = tid >> 5;
    const int K = A.nS + 1, n = A.n;

    float val[kMixFastK][kMixMaxElem];
    float ss[kMixFastK];
    float dot[NQ][kMixFastK];
#pragma unroll
    for (int i = 0; i < kMixFastK; ++i) {
        ss[i] = 0.0f;
#pragma unroll
        for (int q = 0; q < NQ; ++q) dot[q][i] = 0.0f;
    }

#pragma unroll
    for (int e = 0; e < kMixMaxElem; ++e) {
        const int c = tid + e * kMixThr;
        if (c < n) {
            float qv[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) qv[q] = A.q[q][c];
#pragma unroll
            for (int i = 0; i < kMixFastK; ++i) {
                if (i < K) {
                    const float x = mix_val(A, t, i, c);
                    val[i][e] = x;
                    ss[i] += x * x;
#pragma unroll
                    for (int q = 0; q < NQ; ++q) dot[q][i] += x * qv[q];
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < kMixFastK; ++i) {
        if (i < K) {
            const float rs = r3dh_wave_sum(ss[i]);
            if (lane == 0) s_red[wave][i] = rs;
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float ds = r3dh_wave_sum(dot[q][i]);
                if (lane == 0) s_red[wave][kMixFastK + q * kMixFastK + i] = ds;
            }
        }
    }
    lds_barrier();

    if (tid == 0) {
        float rstd[kMixFastK];
        for (int i = 0; i < K; ++i) {
            float tot = 0.0f;
            for (int w = 0; w < kMixWaves; ++w) tot += s_red[w][i];
            rstd[i] = 1.0f / sqrtf(tot / (float)n + A.eps);
        }
        const float inv_sqrt_n = 1.0f / sqrtf((float)n);
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float sc[kMixFastK];
            for (int i = 0; i < K; ++i) {
                float tot = 0.0f;
                for (int w = 0; w < kMixWaves; ++w) tot += s_red[w][kMixFastK + q * kMixFastK + i];
                sc[i] = tot * rstd[i] * inv_sqrt_n;
            }
            float mx = sc[0];
            for (int i = 1; i < K; ++i) mx = fmaxf(mx, sc[i]);
            float den = 0.0f;
            for (int i = 0; i < K; ++i) {
                sc[i] = expf(sc[i] - mx);
                den += sc[i];
            }
            const float inv_den = 1.0f / den;
            for (int i = 0; i < K; ++i) s_pr[q][i] = (sc[i] * inv_den) * rstd[i];
        }
    }
    lds_barrier();

#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        if (A.has_w) {
            float mval[kMixMaxElem];
            float sm = 0.0f;
#pragma unroll
            for (int e = 0; e < kMixMaxElem; ++e) {
                const int c = tid + e * kMixThr;
                if (c < n) {
                    float m = 0.0f;
#pragma unroll
                    for (int i = 0; i < kMixFastK; ++i)
                        if (i < K) m += s_pr[q][i] * val[i][e];
                    mval[e] = m;
                    sm += m * m;
                }
            }
            sm = r3dh_wave_sum(sm);
            if (lane == 0) s_wsm[q][wave] = sm;
            lds_barrier();
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < kMixWaves; ++w) tot += s_wsm[q][w];
                s_rq[q] = 1.0f / sqrtf(tot / (float)n + A.eps);
            }
            lds_barrier();
            const float rq = s_rq[q];
#pragma unroll
            for (int e = 0; e < kMixMaxElem; ++e) {
                const int c = tid + e * kMixThr;
                if (c < n)
                    A.y[q][t * A.y_rs[q] + c] = ink_tobf(mval[e] * rq * mix_load_w(A, q, c));
            }
        } else {
#pragma unroll
            for (int e = 0; e < kMixMaxElem; ++e) {
                const int c = tid + e * kMixThr;
                if (c < n) {
                    float m = 0.0f;
#pragma unroll
                    for (int i = 0; i < kMixFastK; ++i)
                        if (i < K) m += s_pr[q][i] * val[i][e];
                    A.y[q][t * A.y_rs[q] + c] = ink_tobf(m);
                }
            }
        }
    }
}

template <int NQ>
__device__ __forceinline__ void attn_res_multi_gen_body(MultiMixArgs<NQ> A) {
    __shared__ float s_w[kMixWaves];
    __shared__ float s_rstd[kMixMaxK];
    __shared__ float s_pr[NQ][kMixMaxK];
    __shared__ float s_rq[NQ];

    const int t = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (t >= A.M) return;
    const int lane = tid & 31, wave = tid >> 5;
    const int K = A.nS + 1, n = A.n;
    const float inv_sqrt_n = 1.0f / sqrtf((float)n);

    for (int i = 0; i < K; ++i) {
        float ss = 0.0f;
        for (int c = tid; c < n; c += kMixThr) {
            const float x = mix_val(A, t, i, c);
            ss += x * x;
        }
        ss = r3dh_wave_sum(ss);
        if (lane == 0) s_w[wave] = ss;
        lds_barrier();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < kMixWaves; ++w) tot += s_w[w];
            s_rstd[i] = 1.0f / sqrtf(tot / (float)n + A.eps);
        }
        lds_barrier();
    }

    for (int q = 0; q < NQ; ++q) {
        float sc[kMixMaxK];
        for (int i = 0; i < K; ++i) {
            float d = 0.0f;
            for (int c = tid; c < n; c += kMixThr)
                d += mix_val(A, t, i, c) * A.q[q][c];
            d = r3dh_wave_sum(d);
            if (lane == 0) s_w[wave] = d;
            lds_barrier();
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < kMixWaves; ++w) tot += s_w[w];
                sc[i] = tot * s_rstd[i] * inv_sqrt_n;
            }
            lds_barrier();
        }
        if (tid == 0) {
            float mx = sc[0];
            for (int i = 1; i < K; ++i) mx = fmaxf(mx, sc[i]);
            float den = 0.0f;
            for (int i = 0; i < K; ++i) {
                sc[i] = expf(sc[i] - mx);
                den += sc[i];
            }
            const float inv_den = 1.0f / den;
            for (int i = 0; i < K; ++i) s_pr[q][i] = (sc[i] * inv_den) * s_rstd[i];
        }
        lds_barrier();
    }

    for (int q = 0; q < NQ; ++q) {
        if (A.has_w) {
            float sm = 0.0f;
            for (int c = tid; c < n; c += kMixThr) {
                float m = 0.0f;
                for (int i = 0; i < K; ++i) m += s_pr[q][i] * mix_val(A, t, i, c);
                sm += m * m;
            }
            sm = r3dh_wave_sum(sm);
            if (lane == 0) s_w[wave] = sm;
            lds_barrier();
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < kMixWaves; ++w) tot += s_w[w];
                s_rq[q] = 1.0f / sqrtf(tot / (float)n + A.eps);
            }
            lds_barrier();
            const float rq = s_rq[q];
            for (int c = tid; c < n; c += kMixThr) {
                float m = 0.0f;
                for (int i = 0; i < K; ++i) m += s_pr[q][i] * mix_val(A, t, i, c);
                A.y[q][t * A.y_rs[q] + c] = ink_tobf(m * rq * mix_load_w(A, q, c));
            }
        } else {
            for (int c = tid; c < n; c += kMixThr) {
                float m = 0.0f;
                for (int i = 0; i < K; ++i) m += s_pr[q][i] * mix_val(A, t, i, c);
                A.y[q][t * A.y_rs[q] + c] = ink_tobf(m);
            }
        }
    }
}

template <int NQ>
__device__ __forceinline__ void attn_res_multi_vec8_body(MultiMixArgs<NQ> A) {
    constexpr int kRedCols = kMixFastK + NQ * kMixFastK;
    __shared__ float s_red[kMixWaves][kRedCols];
    __shared__ float s_pr[NQ][kMixFastK];
    __shared__ float s_wsm[NQ][kMixWaves];
    __shared__ float s_rq[NQ];

    const int t = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (t >= A.M) return;
    const int lane = tid & 31, wave = tid >> 5;
    const int K = A.nS + 1, n = A.n;

    uint4 raw[kMixFastK][kMixVec8Elem];
    float ss[kMixFastK];
    float dot[NQ][kMixFastK];
#pragma unroll
    for (int i = 0; i < kMixFastK; ++i) {
        ss[i] = 0.0f;
#pragma unroll
        for (int q = 0; q < NQ; ++q) dot[q][i] = 0.0f;
    }

#pragma unroll
    for (int e = 0; e < kMixVec8Elem; ++e) {
        const int c8 = (tid + e * kMixThr) * 8;
        if (c8 < n) {
            float4 q0[NQ], q1[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                q0[q] = *(const float4*)(A.q[q] + c8);
                q1[q] = *(const float4*)(A.q[q] + c8 + 4);
            }
#pragma unroll
            for (int i = 0; i < kMixFastK; ++i) {
                if (i < K) {
                    const uint16_t* ptr = (i < A.nS)
                        ? (A.st + i * A.st_ps + t * A.st_rs + c8)
                        : (A.cur + t * A.cur_rs + c8);
                    const uint4 v = ink_ld_u4(ptr);
                    raw[i][e] = v;
                    const float x0 = bf16w_lo(v.x), x1 = bf16w_hi(v.x);
                    const float x2 = bf16w_lo(v.y), x3 = bf16w_hi(v.y);
                    const float x4 = bf16w_lo(v.z), x5 = bf16w_hi(v.z);
                    const float x6 = bf16w_lo(v.w), x7 = bf16w_hi(v.w);
                    ss[i] += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 +
                             x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7;
#pragma unroll
                    for (int q = 0; q < NQ; ++q) {
                        dot[q][i] += x0 * q0[q].x + x1 * q0[q].y + x2 * q0[q].z + x3 * q0[q].w +
                                     x4 * q1[q].x + x5 * q1[q].y + x6 * q1[q].z + x7 * q1[q].w;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < kMixFastK; ++i) {
        if (i < K) {
            const float rs = r3dh_wave_sum(ss[i]);
            if (lane == 0) s_red[wave][i] = rs;
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float ds = r3dh_wave_sum(dot[q][i]);
                if (lane == 0) s_red[wave][kMixFastK + q * kMixFastK + i] = ds;
            }
        }
    }
    lds_barrier();

    if (tid == 0) {
        float rstd[kMixFastK];
        for (int i = 0; i < K; ++i) {
            float tot = 0.0f;
            for (int w = 0; w < kMixWaves; ++w) tot += s_red[w][i];
            rstd[i] = 1.0f / sqrtf(tot / (float)n + A.eps);
        }
        const float inv_sqrt_n = 1.0f / sqrtf((float)n);
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float sc[kMixFastK];
            for (int i = 0; i < K; ++i) {
                float tot = 0.0f;
                for (int w = 0; w < kMixWaves; ++w) tot += s_red[w][kMixFastK + q * kMixFastK + i];
                sc[i] = tot * rstd[i] * inv_sqrt_n;
            }
            float mx = sc[0];
            for (int i = 1; i < K; ++i) mx = fmaxf(mx, sc[i]);
            float den = 0.0f;
            for (int i = 0; i < K; ++i) {
                sc[i] = expf(sc[i] - mx);
                den += sc[i];
            }
            const float inv_den = 1.0f / den;
            for (int i = 0; i < K; ++i) s_pr[q][i] = (sc[i] * inv_den) * rstd[i];
        }
    }
    lds_barrier();

    auto mix8 = [&](int q, int e, float (&m)[8]) {
#pragma unroll
        for (int k = 0; k < 8; ++k) m[k] = 0.0f;
#pragma unroll
        for (int i = 0; i < kMixFastK; ++i) {
            if (i < K) {
                const float pr = s_pr[q][i];
                const uint4 v  = raw[i][e];
                m[0] += pr * bf16w_lo(v.x); m[1] += pr * bf16w_hi(v.x);
                m[2] += pr * bf16w_lo(v.y); m[3] += pr * bf16w_hi(v.y);
                m[4] += pr * bf16w_lo(v.z); m[5] += pr * bf16w_hi(v.z);
                m[6] += pr * bf16w_lo(v.w); m[7] += pr * bf16w_hi(v.w);
            }
        }
    };

#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        if (A.has_w) {
            float sm = 0.0f;
#pragma unroll
            for (int e = 0; e < kMixVec8Elem; ++e) {
                const int c8 = (tid + e * kMixThr) * 8;
                if (c8 < n) {
                    float m[8];
                    mix8(q, e, m);
#pragma unroll
                    for (int k = 0; k < 8; ++k) sm += m[k] * m[k];
                }
            }
            sm = r3dh_wave_sum(sm);
            if (lane == 0) s_wsm[q][wave] = sm;
            lds_barrier();
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < kMixWaves; ++w) tot += s_wsm[q][w];
                s_rq[q] = 1.0f / sqrtf(tot / (float)n + A.eps);
            }
            lds_barrier();
            const float rq = s_rq[q];
#pragma unroll
            for (int e = 0; e < kMixVec8Elem; ++e) {
                const int c8 = (tid + e * kMixThr) * 8;
                if (c8 < n) {
                    float m[8];
                    mix8(q, e, m);
                    if (A.w_bf16) {
                        const uint4 vw = ink_ld_u4((const uint16_t*)A.w[q] + c8);
                        ink_st_u4(A.y[q] + t * A.y_rs[q] + c8, make_uint4(
                            bf16x2_rne(m[0] * rq * bf16w_lo(vw.x), m[1] * rq * bf16w_hi(vw.x)),
                            bf16x2_rne(m[2] * rq * bf16w_lo(vw.y), m[3] * rq * bf16w_hi(vw.y)),
                            bf16x2_rne(m[4] * rq * bf16w_lo(vw.z), m[5] * rq * bf16w_hi(vw.z)),
                            bf16x2_rne(m[6] * rq * bf16w_lo(vw.w), m[7] * rq * bf16w_hi(vw.w))));
                    } else {
                        const float4 w0 = *(const float4*)((const float*)A.w[q] + c8);
                        const float4 w1 = *(const float4*)((const float*)A.w[q] + c8 + 4);
                        ink_st_u4(A.y[q] + t * A.y_rs[q] + c8, make_uint4(
                            bf16x2_rne(m[0] * rq * w0.x, m[1] * rq * w0.y),
                            bf16x2_rne(m[2] * rq * w0.z, m[3] * rq * w0.w),
                            bf16x2_rne(m[4] * rq * w1.x, m[5] * rq * w1.y),
                            bf16x2_rne(m[6] * rq * w1.z, m[7] * rq * w1.w)));
                    }
                }
            }
        } else {
#pragma unroll
            for (int e = 0; e < kMixVec8Elem; ++e) {
                const int c8 = (tid + e * kMixThr) * 8;
                if (c8 < n) {
                    float m[8];
                    mix8(q, e, m);
                    ink_st_u4(A.y[q] + t * A.y_rs[q] + c8, make_uint4(
                        bf16x2_rne(m[0], m[1]), bf16x2_rne(m[2], m[3]),
                        bf16x2_rne(m[4], m[5]), bf16x2_rne(m[6], m[7])));
                }
            }
        }
    }
}

template <int NQ, class CH>
__global__ __launch_bounds__(kMixThr) void attn_res_multi_vec8_kernel(MultiMixArgs<NQ> A) {
    if (CH::on) r3dh_chain_wait();
    attn_res_multi_vec8_body<NQ>(A);
    if (CH::on) r3dh_chain_done();
}

template <int NQ, class CH>
__global__ __launch_bounds__(kMixThr) void attn_res_multi_fast_kernel(MultiMixArgs<NQ> A) {
    if (CH::on) r3dh_chain_wait();
    attn_res_multi_fast_body<NQ>(A);
    if (CH::on) r3dh_chain_done();
}

template <int NQ, class CH>
__global__ __launch_bounds__(kMixThr) void attn_res_multi_gen_kernel(MultiMixArgs<NQ> A) {
    if (CH::on) r3dh_chain_wait();
    attn_res_multi_gen_body<NQ>(A);
    if (CH::on) r3dh_chain_done();
}

bool ink_vec_1d(const RadTensor* t, long long n, uint32_t expected_dt, int allow_bf16_or_f32) {
    if (!t || !t->data) return false;
    if (allow_bf16_or_f32) {
        if (t->dtype != RAD_BF16 && t->dtype != RAD_F32) return false;
    } else if (t->dtype != expected_dt) {
        return false;
    }
    if (t->rank == 1) return t->shape[0] == n && t->stride[0] == 1;
    if (t->rank == 2) return t->shape[0] == 1 && t->shape[1] == n && t->stride[1] == 1;
    return false;
}

template <int NQ>
int attn_res_multi_launch(const RadArgs* a, RadStream stream, bool allow_w) {
    const long long n     = r3dh_geti_or(a, "n", 0);
    const long long nS    = r3dh_geti_or(a, "n_state", -1);
    const long long m_cap = r3dh_geti_or(a, "M", 0);
    if (n <= 0 || nS < 0 || nS + 1 > kMixMaxK) return R3DH_NO(RAD_E_SHAPE);

    const RadTensor* st  = nS > 0 ? r3dh_opt(a, 0) : nullptr;
    const RadTensor* cur = r3dh_opt(a, 1);
    if (!cur || !cur->data) return R3DH_NO(RAD_E_INVAL);
    if (cur->dtype != RAD_BF16) return R3DH_NO(RAD_E_DTYPE);
    long long cur_rows = 0;
    const long long cur_rs = r3dh_rows_pitch(cur, n, &cur_rows);
    if (cur_rs < 0) return R3DH_NO(RAD_E_STRIDE);
    const long long M = (m_cap > 0 && cur_rows > m_cap) ? m_cap : cur_rows;
    if (M <= 0) return R3DH_NO(RAD_E_SHAPE);

    long long st_ps = 0, st_rs = 0;
    if (nS > 0) {
        if (!st || !st->data) return R3DH_NO(RAD_E_INVAL);
        if (st->dtype != RAD_BF16) return R3DH_NO(RAD_E_DTYPE);
        if (st->rank != 3 || st->stride[2] != 1 || st->shape[0] < nS ||
            st->shape[1] < M || st->shape[2] != n)
            return R3DH_NO(RAD_E_SHAPE);
        st_ps = st->stride[0];
        st_rs = st->stride[1];
    }

    MultiMixArgs<NQ> A{};
    A.st     = nS > 0 ? (const uint16_t*)st->data : nullptr;
    A.st_ps  = st_ps;
    A.st_rs  = st_rs;
    A.cur    = (const uint16_t*)cur->data;
    A.cur_rs = cur_rs;
    A.M      = (int)M;
    A.n      = (int)n;
    A.nS     = (int)nS;
    A.eps    = (float)r3dh_getf(a, "eps", 1e-6);

    for (int i = 0; i < NQ; ++i) {
        const RadTensor* q = r3dh_opt(a, 2 + i);
        const RadTensor* y = r3dh_opt(a, 2 + NQ + i);
        if (!q || !q->data || !y || !y->data) return R3DH_NO(RAD_E_INVAL);
        if (q->dtype != RAD_F32) return R3DH_NO(RAD_E_DTYPE);
        if (y->dtype != RAD_BF16) return R3DH_NO(RAD_E_DTYPE);
        if (!ink_vec_1d(q, n, RAD_F32, 0)) return R3DH_NO(RAD_E_SHAPE);
        long long yr = 0;
        const long long y_rs = r3dh_rows_pitch(y, n, &yr);
        if (y_rs < 0) return R3DH_NO(RAD_E_STRIDE);
        if (yr < M) return R3DH_NO(RAD_E_SHAPE);
        A.q[i]    = (const float*)q->data;
        A.y[i]    = (uint16_t*)y->data;
        A.y_rs[i] = y_rs;
    }

    if (allow_w) {
        int n_have = 0;
        uint32_t w_dt = 0;
        for (int i = 0; i < NQ; ++i) {
            const RadTensor* w = r3dh_opt(a, 2 + 2 * NQ + i);
            if (!w || !w->data) continue;
            if (!ink_vec_1d(w, n, 0, 1)) return R3DH_NO(RAD_E_SHAPE);
            if (n_have == 0) w_dt = w->dtype;
            else if (w->dtype != w_dt) return R3DH_NO(RAD_E_DTYPE);
            A.w[i] = w->data;
            ++n_have;
        }
        if (n_have != 0 && n_have != NQ) return R3DH_NO(RAD_E_INVAL);
        A.has_w  = (n_have == NQ) ? 1 : 0;
        A.w_bf16 = (w_dt == RAD_BF16) ? 1 : 0;
    }

    const bool chain = r3dh_geti_or(a, "chain", 0) != 0;
    bool vec8_ok = (nS + 1) <= kMixFastK && (n % 8) == 0 && n <= kMixVec8Elem * 8 * kMixThr &&
                   rad_ptr_aligned(cur->data, 16) && (cur_rs % 8) == 0 &&
                   (nS == 0 || (rad_ptr_aligned(st->data, 16) && (st_ps % 8) == 0 && (st_rs % 8) == 0));
    for (int i = 0; i < NQ && vec8_ok; ++i) {
        vec8_ok = rad_ptr_aligned(A.q[i], 16) && rad_ptr_aligned(A.y[i], 16) &&
                  (A.y_rs[i] % 8) == 0 && (!A.has_w || rad_ptr_aligned(A.w[i], 16));
    }
    const bool fast  = (nS + 1) <= kMixFastK && n <= kMixMaxElem * kMixThr;
    int emit_rc;
    if (vec8_ok) {
        emit_rc = R3DH_EMIT(stream,
                           (chain ? attn_res_multi_vec8_kernel<NQ, r4dchain>
                                  : attn_res_multi_vec8_kernel<NQ, HaloUnchained>),
                           dim3((unsigned)M), dim3(kMixThr), 0, A);
    } else if (fast) {
        emit_rc = R3DH_EMIT(stream,
                           (chain ? attn_res_multi_fast_kernel<NQ, r4dchain>
                                  : attn_res_multi_fast_kernel<NQ, HaloUnchained>),
                           dim3((unsigned)M), dim3(kMixThr), 0, A);
    } else {
        emit_rc = R3DH_EMIT(stream,
                           (chain ? attn_res_multi_gen_kernel<NQ, r4dchain>
                                  : attn_res_multi_gen_kernel<NQ, HaloUnchained>),
                           dim3((unsigned)M), dim3(kMixThr), 0, A);
    }
    if (emit_rc != RAD_OK) return emit_rc;
    R3DH_INK_CHK();
    return RAD_OK;
}

}  // namespace

extern "C" int r3dh_rad_attn_res_mix3(const RadArgs* a, RadStream stream) {
    return attn_res_multi_launch<3>(a, stream, true);
}

extern "C" int r3dh_rad_attn_res_mix4(const RadArgs* a, RadStream stream) {
    return attn_res_multi_launch<4>(a, stream, false);
}
