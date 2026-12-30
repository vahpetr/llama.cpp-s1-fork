/* gen_norm_join_bf16.hip -- Gemma 4's sandwich-norm joins, hardware-neutral across gfx9/11/12. */
#include "gen_common.h"
#include "gen_chain.h"
#include "gen_fwht.h"
#include "gen_plugin.h"

namespace gen_join {

constexpr int kThreads = 256;
constexpr int kWaves = kThreads / 32;
constexpr int kMaxPer = 24;         /* elements a thread holds: n <= 6144 */

__device__ __forceinline__ float bf2f_j(uint16_t h) { return __uint_as_float((unsigned)h << 16); }
__device__ __forceinline__ uint16_t f2bf_j(float f) {
    const unsigned u = __float_as_uint(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float rbf(float f) { return bf2f_j(f2bf_j(f)); }
__device__ __forceinline__ int lane_id() { return (int)(threadIdx.x & 31u); }

__device__ __forceinline__ float block_sum(float v, float* lds) {
    v = gen_wave_sum32(v);
    const int lane = lane_id(), wave = (int)(threadIdx.x >> 5);
    __syncthreads();
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < kWaves; ++w) s += lds[w];
    return s;
}

__device__ __forceinline__ void block_sum2(float& a, float& b, float* lds) {
    a = gen_wave_sum32(a);
    b = gen_wave_sum32(b);
    const int lane = lane_id(), wave = (int)(threadIdx.x >> 5);
    __syncthreads();
    if (lane == 0) { lds[wave] = a; lds[kWaves + wave] = b; }
    __syncthreads();
    float sa = 0.0f, sb = 0.0f;
#pragma unroll
    for (int w = 0; w < kWaves; ++w) { sa += lds[w]; sb += lds[kWaves + w]; }
    a = sa;
    b = sb;
}

__device__ __forceinline__ float norm_factor(float ss, int n, float eps) {
    return rsqrtf(ss / (float)n + eps);
}

template <uint32_t THR>
__device__ __forceinline__ void q8_row_had_i8g(const uint16_t* row, signed char* __restrict__ q,
                                               float* __restrict__ s, uint32_t n) {
    const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5;
    for (uint32_t kb = wave; kb < n / 128u; kb += THR / 32u) {
        const uint32_t c0 = kb * 128u + lane * 4u;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __uint_as_float((uint32_t)row[c0 + j] << 16);
        gen_fwht_wave<128>(v, (int)lane);
        float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        m = gen_wave_max32(m);
        const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
        if (lane == 0) s[kb] = sc;
        *(uint32_t*)(q + c0) = gen_q8_pack4_i8(v[0], v[1], v[2], v[3], 1.0f / sc);
    }
}

struct NormArgs {
    const uint16_t* a;  long long a_ld;
    const uint16_t* d;  long long d_ld;
    const uint16_t* r;  long long r_ld;
    uint16_t*       x;  long long x_ld;
    uint16_t*       y;  long long y_ld;
    const float*    w0;
    const float*    w1;
    const float*    w2;
    const float*    w3;
    const uint16_t* s;
    uint16_t*       rt; long long rt_ld;
    uint8_t*        q;  long long q_ld;
    float*          qs; long long qs_ld;
    float mult;
    int   n;
    float eps;
};

template <int PER, int ROUTE, class CH = GenUnchained>
__global__ __launch_bounds__(kThreads) void norm_add_norm_kernel(NormArgs A) {
    if constexpr (CH::on) gen_chain_wait();
    __shared__ float lds[kWaves];
    __shared__ float gmax[ROUTE == 1 ? PER * kWaves : 1];
    __shared__ uint16_t erow[ROUTE == 2 ? PER * kThreads : 1];
    const int tid = (int)threadIdx.x, n = A.n;
    const long long m = (long long)blockIdx.x;
    const uint16_t* ar = A.a + m * A.a_ld;
    uint16_t* xr = A.x + m * A.x_ld;
    uint16_t* yr = A.y + m * A.y_ld;

    float av[PER], xv[PER], wa[PER], wy[PER], wr[ROUTE ? PER : 1], we[ROUTE ? PER : 1];
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int i = tid + k * kThreads;
        const bool in = i < n;
        av[k] = in ? bf2f_j(ar[i]) : 0.0f;
        xv[k] = in ? bf2f_j(xr[i]) : 0.0f;
        wa[k] = in ? A.w0[i] : 0.0f;
        wy[k] = in ? A.w1[i] : 0.0f;
        if constexpr (ROUTE) {
            wr[k] = in ? A.w2[i] : 0.0f;
            we[k] = in ? A.w3[i] : 0.0f;
        }
    }
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < PER; ++k) ss += av[k] * av[k];
    const float sa = norm_factor(block_sum(ss, lds), n, A.eps);
    ss = 0.0f;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int i = tid + k * kThreads;
        if (i < n) {
            const float t = rbf((av[k] * sa) * wa[k]);
            xv[k] = rbf(xv[k] + t);
            xr[i] = f2bf_j(xv[k]);
        }
        ss += xv[k] * xv[k];
    }
    const float sx = norm_factor(block_sum(ss, lds), n, A.eps);
    uint16_t* rr = ROUTE ? A.rt + m * A.rt_ld : nullptr;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int i = tid + k * kThreads;
        if (i < n) {
            yr[i] = f2bf_j((xv[k] * sx) * wy[k]);
            if constexpr (ROUTE) {
                rr[i] = f2bf_j(((xv[k] * sx) * wr[k]) * A.mult);
                const uint16_t he = f2bf_j((xv[k] * sx) * we[k]);
                av[k] = bf2f_j(he);
                if constexpr (ROUTE == 2) erow[i] = he;
            }
        } else if constexpr (ROUTE) {
            av[k] = 0.0f;
        }
    }
    if constexpr (ROUTE == 2) {
        __syncthreads();
        q8_row_had_i8g<kThreads>(erow, (signed char*)(A.q + m * A.q_ld), A.qs + m * A.qs_ld,
                                 (uint32_t)n);
    }
    if constexpr (ROUTE == 1) {
        const int wave = tid >> 5, half = tid >> 7;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const float mx = gen_wave_max32(fabsf(av[k]));
            if (lane_id() == 0) gmax[k * kWaves + wave] = mx;
        }
        __syncthreads();
        uint8_t* qr = A.q + m * A.q_ld;
        float* sr = A.qs + m * A.qs_ld;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int i = tid + k * kThreads;
            if (i >= n) continue;
            const float* g = gmax + k * kWaves + 4 * half;
            const float am = fmaxf(fmaxf(g[0], g[1]), fmaxf(g[2], g[3]));
            const float sc = am > 0.0f ? am * (1.0f / 448.0f) : 1.0f;
            const float inv = 1.0f / sc;
            const float v = fminf(fmaxf(av[k] * inv, -448.0f), 448.0f);
            qr[i] = (uint8_t)gen_f32_to_e4m3(v);
            if ((tid & 127) == 0) sr[i >> 7] = sc;
        }
    }
    if constexpr (CH::on) gen_chain_done();
}

template <int PER, bool NEXT, class CH = GenUnchained>
__global__ __launch_bounds__(kThreads) void join_add_scale_kernel(NormArgs A) {
    if constexpr (CH::on) gen_chain_wait();
    __shared__ float lds[2 * kWaves];
    const int tid = (int)threadIdx.x, n = A.n;
    const long long m = (long long)blockIdx.x;
    const uint16_t* dr = A.d + m * A.d_ld;
    const uint16_t* rr = A.r + m * A.r_ld;
    uint16_t* xr = A.x + m * A.x_ld;

    float dv[PER], rv[PER], xo[PER], wd[PER], wr[PER], wj[PER], wn[NEXT ? PER : 1];
    const float sc = bf2f_j(*A.s);
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int i = tid + k * kThreads;
        const bool in = i < n;
        dv[k] = in ? bf2f_j(dr[i]) : 0.0f;
        rv[k] = in ? bf2f_j(rr[i]) : 0.0f;
        xo[k] = in ? bf2f_j(xr[i]) : 0.0f;
        wd[k] = in ? A.w0[i] : 0.0f;
        wr[k] = in ? A.w1[i] : 0.0f;
        wj[k] = in ? A.w2[i] : 0.0f;
        if constexpr (NEXT) wn[k] = in ? A.w3[i] : 0.0f;
    }
    float sd2 = 0.0f, sr2 = 0.0f;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        sd2 += dv[k] * dv[k];
        sr2 += rv[k] * rv[k];
    }
    block_sum2(sd2, sr2, lds);
    const float sd = norm_factor(sd2, n, A.eps);
    const float sr = norm_factor(sr2, n, A.eps);
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int i = tid + k * kThreads;
        if (i < n) {
            const float u = rbf((dv[k] * sd) * wd[k]);
            const float v = rbf((rv[k] * sr) * wr[k]);
            dv[k] = rbf(u + v);
        }
        ss += dv[k] * dv[k];
    }
    const float sj = norm_factor(block_sum(ss, lds), n, A.eps);
    ss = 0.0f;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int i = tid + k * kThreads;
        if (i < n) {
            const float j = rbf((dv[k] * sj) * wj[k]);
            const float x1 = rbf(xo[k] + j);
            const uint16_t xn = f2bf_j(x1 * sc);
            xr[i] = xn;
            rv[k] = bf2f_j(xn);
        } else {
            rv[k] = 0.0f;
        }
        if (NEXT) ss += rv[k] * rv[k];
    }
    if (NEXT) {
        const float sn = norm_factor(block_sum(ss, lds), n, A.eps);
        uint16_t* yr = A.y + m * A.y_ld;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int i = tid + k * kThreads;
            if (i < n) yr[i] = f2bf_j((rv[k] * sn) * wn[k]);
        }
    }
    if constexpr (CH::on) gen_chain_done();
}

static bool rows_as(const RadTensor* t, uint32_t dt, int64_t n, int64_t* rows, int64_t* ld) {
    if (!t || t->dtype != dt || t->rank < 1) return false;
    if (rad_tensor_lastdim(t) != n || (t->stride[t->rank - 1] != 1)) return false;
    *rows = rad_tensor_rows(t);
    *ld = rad_tensor_row_pitch(t);
    return *ld >= n || *rows <= 1;
}
static bool rows_of(const RadTensor* t, int64_t n, int64_t* rows, int64_t* ld) {
    return rows_as(t, RAD_BF16, n, rows, ld);
}
static bool gain(const RadTensor* w, int64_t n) {
    return w && w->dtype == RAD_F32 && rad_tensor_numel(w) == n &&
           (w->rank == 0 || w->stride[w->rank - 1] == 1);
}

static int params(const RadArgs* a, int64_t* n, float* eps) {
    *n = rad_args_geti_or(a, "n", 0);
    *eps = (float)rad_args_getf_or(a, "eps", 1e-6);
    if (*n <= 0 || *n > (int64_t)kThreads * kMaxPer) return RAD_E_SHAPE;
    return RAD_OK;
}

}  /* namespace gen_join */

extern "C" {

int gen_rad_norm_add_norm_bf16(const RadArgs* a, RadStream stream) {
    using namespace gen_join;
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    int64_t n = 0;
    float eps = 0.0f;
    if (int rc = params(a, &n, &eps)) return rc;
    const RadTensor *A_ = rad_arg_in(a, 0), *Wa = rad_arg_in(a, 1), *X = rad_arg_in(a, 2),
                    *Wy = rad_arg_in(a, 3), *Y = rad_arg_in(a, 4);
    if (!A_ || !X || !Y) return RAD_E_INVAL;
    if (!gain(Wa, n) || !gain(Wy, n)) return RAD_E_DTYPE;
    int64_t ra = 0, la = 0, rx = 0, lx = 0, ry = 0, ly = 0;
    if (!rows_of(A_, n, &ra, &la) || !rows_of(X, n, &rx, &lx) || !rows_of(Y, n, &ry, &ly))
        return RAD_E_SHAPE;
    const int64_t M = rx;
    if (M <= 0) return RAD_OK;
    if (ra < M || ry < M || M > 0x7fffffff) return RAD_E_SHAPE;
    NormArgs P{};
    P.a = (const uint16_t*)A_->data; P.a_ld = la;
    P.x = (uint16_t*)X->data;        P.x_ld = lx;
    P.y = (uint16_t*)Y->data;        P.y_ld = ly;
    P.w0 = (const float*)Wa->data;   P.w1 = (const float*)Wy->data;
    P.n = (int)n; P.eps = eps;
    const bool chain = gen_geti_or(a, "chain", 0) != 0 && gen_chain_rows_ok(M);
    int rc;
    if (n <= (int64_t)kThreads * 12)
        rc = GEN_EMIT(stream,
                      (chain ? norm_add_norm_kernel<12, 0, r4dchain>
                             : norm_add_norm_kernel<12, 0, GenUnchained>),
                      dim3((unsigned)M), dim3(kThreads), 0, P);
    else
        rc = GEN_EMIT(stream,
                      (chain ? norm_add_norm_kernel<kMaxPer, 0, r4dchain>
                             : norm_add_norm_kernel<kMaxPer, 0, GenUnchained>),
                      dim3((unsigned)M), dim3(kThreads), 0, P);
    return rc == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

}  /* extern "C" */

static int norm_add_norm_route(const RadArgs* a, RadStream stream, bool i8) {
    using namespace gen_join;
    if (!a || a->n_t < 10) return RAD_E_INVAL;
    int64_t n = 0;
    float eps = 0.0f;
    if (int rc = params(a, &n, &eps)) return rc;
    if (n % 128 || rad_args_geti_or(a, "group", 0) != 128) return RAD_E_SHAPE;
    const RadTensor *A_ = rad_arg_in(a, 0), *Wa = rad_arg_in(a, 1), *X = rad_arg_in(a, 2),
                    *Wy = rad_arg_in(a, 3), *Y = rad_arg_in(a, 4), *Wr = rad_arg_in(a, 5),
                    *R = rad_arg_in(a, 6), *We = rad_arg_in(a, 7), *Q = rad_arg_in(a, 8),
                    *S = rad_arg_in(a, 9);
    if (!A_ || !X || !Y || !R || !Q || !S) return RAD_E_INVAL;
    if (!gain(Wa, n) || !gain(Wy, n) || !gain(Wr, n) || !gain(We, n)) return RAD_E_DTYPE;
    int64_t ra = 0, la = 0, rx = 0, lx = 0, ry = 0, ly = 0, rr = 0, lr = 0, rq = 0, lq = 0,
            rs = 0, ls = 0;
    if (!rows_of(A_, n, &ra, &la) || !rows_of(X, n, &rx, &lx) || !rows_of(Y, n, &ry, &ly) ||
        !rows_of(R, n, &rr, &lr) || !rows_as(Q, i8 ? RAD_I8 : RAD_F8E4M3, n, &rq, &lq) ||
        !rows_as(S, RAD_F32, n / 128, &rs, &ls))
        return RAD_E_SHAPE;
    const int64_t M = rx;
    if (M <= 0) return RAD_OK;
    if (ra < M || ry < M || rr < M || rq < M || rs < M || M > 0x7fffffff) return RAD_E_SHAPE;
    NormArgs P{};
    P.a = (const uint16_t*)A_->data; P.a_ld = la;
    P.x = (uint16_t*)X->data;        P.x_ld = lx;
    P.y = (uint16_t*)Y->data;        P.y_ld = ly;
    P.rt = (uint16_t*)R->data;       P.rt_ld = lr;
    P.q = (uint8_t*)Q->data;         P.q_ld = lq;
    P.qs = (float*)S->data;          P.qs_ld = ls;
    P.w0 = (const float*)Wa->data;   P.w1 = (const float*)Wy->data;
    P.w2 = (const float*)Wr->data;   P.w3 = (const float*)We->data;
    P.mult = (float)rad_args_getf_or(a, "mult", 1.0);
    P.n = (int)n; P.eps = eps;
    const bool narrow = n <= (int64_t)kThreads * 12;
    const bool chain = gen_geti_or(a, "chain", 0) != 0 && gen_chain_rows_ok(M);
    int rc;
    if (narrow && i8)
        rc = GEN_EMIT(stream,
                      (chain ? norm_add_norm_kernel<12, 2, r4dchain>
                             : norm_add_norm_kernel<12, 2, GenUnchained>),
                      dim3((unsigned)M), dim3(kThreads), 0, P);
    else if (narrow)
        rc = GEN_EMIT(stream,
                      (chain ? norm_add_norm_kernel<12, 1, r4dchain>
                             : norm_add_norm_kernel<12, 1, GenUnchained>),
                      dim3((unsigned)M), dim3(kThreads), 0, P);
    else if (i8)
        rc = GEN_EMIT(stream,
                      (chain ? norm_add_norm_kernel<kMaxPer, 2, r4dchain>
                             : norm_add_norm_kernel<kMaxPer, 2, GenUnchained>),
                      dim3((unsigned)M), dim3(kThreads), 0, P);
    else
        rc = GEN_EMIT(stream,
                      (chain ? norm_add_norm_kernel<kMaxPer, 1, r4dchain>
                             : norm_add_norm_kernel<kMaxPer, 1, GenUnchained>),
                      dim3((unsigned)M), dim3(kThreads), 0, P);
    return rc == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" {

int gen_rad_norm_add_norm_route_bf16(const RadArgs* a, RadStream stream) {
    return norm_add_norm_route(a, stream, false);
}
int gen_rad_norm_add_norm_route_i8g_bf16(const RadArgs* a, RadStream stream) {
    return norm_add_norm_route(a, stream, true);
}

int gen_rad_join_add_scale_bf16(const RadArgs* a, RadStream stream) {
    using namespace gen_join;
    if (!a || a->n_t < 7) return RAD_E_INVAL;
    int64_t n = 0;
    float eps = 0.0f;
    if (int rc = params(a, &n, &eps)) return rc;
    const RadTensor *D = rad_arg_in(a, 0), *Wd = rad_arg_in(a, 1), *R = rad_arg_in(a, 2),
                    *Wr = rad_arg_in(a, 3), *Wj = rad_arg_in(a, 4), *X = rad_arg_in(a, 5),
                    *Sc = rad_arg_in(a, 6);
    if (!D || !R || !X || !Sc) return RAD_E_INVAL;
    if (!gain(Wd, n) || !gain(Wr, n) || !gain(Wj, n)) return RAD_E_DTYPE;
    if (Sc->dtype != RAD_BF16 || rad_tensor_numel(Sc) != 1) return RAD_E_DTYPE;
    const RadTensor *Wn = a->n_t > 7 ? rad_arg_in(a, 7) : nullptr,
                    *Y  = a->n_t > 8 ? rad_arg_in(a, 8) : nullptr;
    if (!Wn != !Y) return RAD_E_INVAL;
    if (Wn && !gain(Wn, n)) return RAD_E_DTYPE;
    int64_t rd = 0, ld = 0, rr = 0, lr = 0, rx = 0, lx = 0, ry = 0, ly = 0;
    if (!rows_of(D, n, &rd, &ld) || !rows_of(R, n, &rr, &lr) || !rows_of(X, n, &rx, &lx))
        return RAD_E_SHAPE;
    if (Y && !rows_of(Y, n, &ry, &ly)) return RAD_E_SHAPE;
    const int64_t M = rx;
    if (M <= 0) return RAD_OK;
    if (rd < M || rr < M || (Y && ry < M) || M > 0x7fffffff) return RAD_E_SHAPE;
    NormArgs P{};
    P.d = (const uint16_t*)D->data;  P.d_ld = ld;
    P.r = (const uint16_t*)R->data;  P.r_ld = lr;
    P.x = (uint16_t*)X->data;        P.x_ld = lx;
    P.w0 = (const float*)Wd->data;   P.w1 = (const float*)Wr->data;   P.w2 = (const float*)Wj->data;
    P.s = (const uint16_t*)Sc->data;
    if (Y) { P.w3 = (const float*)Wn->data; P.y = (uint16_t*)Y->data; P.y_ld = ly; }
    P.n = (int)n; P.eps = eps;
    const bool narrow = n <= (int64_t)kThreads * 12;
    const bool chain = gen_geti_or(a, "chain", 0) != 0 && gen_chain_rows_ok(M);
    int rc;
    if (narrow && Y)
        rc = GEN_EMIT(stream,
                      (chain ? join_add_scale_kernel<12, true, r4dchain>
                             : join_add_scale_kernel<12, true, GenUnchained>),
                      dim3((unsigned)M), dim3(kThreads), 0, P);
    else if (narrow)
        rc = GEN_EMIT(stream,
                      (chain ? join_add_scale_kernel<12, false, r4dchain>
                             : join_add_scale_kernel<12, false, GenUnchained>),
                      dim3((unsigned)M), dim3(kThreads), 0, P);
    else if (Y)
        rc = GEN_EMIT(stream,
                      (chain ? join_add_scale_kernel<kMaxPer, true, r4dchain>
                             : join_add_scale_kernel<kMaxPer, true, GenUnchained>),
                      dim3((unsigned)M), dim3(kThreads), 0, P);
    else
        rc = GEN_EMIT(stream,
                      (chain ? join_add_scale_kernel<kMaxPer, false, r4dchain>
                             : join_add_scale_kernel<kMaxPer, false, GenUnchained>),
                      dim3((unsigned)M), dim3(kThreads), 0, P);
    return rc == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

}  /* extern "C" */
