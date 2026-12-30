/* gen_upscaler_cold.hip -- hardware-neutral video latent upscaler ops (non-WMMA):
 * conv3d_plain, group_norm, tconv_dw, resize_bilinear, patch_fold, flow_renoise, cond_aug.
 * WMMA conv3d_ndhwc stays in libr4d/r4d_upscaler.hip and libhalo/halo_upscaler.hip. */
#include "gen_common.h"
#include "rad_philox.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int kT = 256;

__device__ __forceinline__ void ld8(const uint16_t* p, float* f) {
    const uint4 u = *(const uint4*)p;
    f[0] = bf16w_lo(u.x); f[1] = bf16w_hi(u.x); f[2] = bf16w_lo(u.y); f[3] = bf16w_hi(u.y);
    f[4] = bf16w_lo(u.z); f[5] = bf16w_hi(u.z); f[6] = bf16w_lo(u.w); f[7] = bf16w_hi(u.w);
}
__device__ __forceinline__ void ld8(const float* p, float* f) {
    const float4 a = *(const float4*)p, b = *(const float4*)(p + 4);
    f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w; f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
}
__device__ __forceinline__ void st8(uint16_t* p, const float* f) {
    uint4 u;
    u.x = bf16x2_rne(f[0], f[1]);
    u.y = bf16x2_rne(f[2], f[3]);
    u.z = bf16x2_rne(f[4], f[5]);
    u.w = bf16x2_rne(f[6], f[7]);
    *(uint4*)p = u;
}
__device__ __forceinline__ void st8(float* p, const float* f) {
    *(float4*)p = make_float4(f[0], f[1], f[2], f[3]);
    *(float4*)(p + 4) = make_float4(f[4], f[5], f[6], f[7]);
}
__device__ __forceinline__ void ld4(const uint16_t* p, float* f) {
    const uint2 u = *(const uint2*)p;
    f[0] = bf16w_lo(u.x); f[1] = bf16w_hi(u.x); f[2] = bf16w_lo(u.y); f[3] = bf16w_hi(u.y);
}
__device__ __forceinline__ void ld4(const float* p, float* f) {
    const float4 a = *(const float4*)p;
    f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w;
}
__device__ __forceinline__ void st4(uint16_t* p, const float* f) {
    *(uint2*)p = make_uint2(bf16x2_rne(f[0], f[1]), bf16x2_rne(f[2], f[3]));
}
__device__ __forceinline__ void st4(float* p, const float* f) {
    *(float4*)p = make_float4(f[0], f[1], f[2], f[3]);
}
__device__ __forceinline__ void ld2(const uint16_t* p, float* f) {
    const uint32_t u = *(const uint32_t*)p;
    f[0] = bf16w_lo(u); f[1] = bf16w_hi(u);
}
__device__ __forceinline__ void ld2(const float* p, float* f) {
    const float2 a = *(const float2*)p;
    f[0] = a.x; f[1] = a.y;
}
__device__ __forceinline__ void st2(uint16_t* p, const float* f) {
    *(uint32_t*)p = bf16x2_rne(f[0], f[1]);
}
__device__ __forceinline__ void st2(float* p, const float* f) {
    *(float2*)p = make_float2(f[0], f[1]);
}
__device__ __forceinline__ void ld1(const uint16_t* p, float* f) { f[0] = bf2f(p[0]); }
__device__ __forceinline__ void ld1(const float* p, float* f) { f[0] = p[0]; }
__device__ __forceinline__ void st1(uint16_t* p, const float* f) { p[0] = f32_to_bf16(f[0]); }
__device__ __forceinline__ void st1(float* p, const float* f) { p[0] = f[0]; }

template <int CW, typename T> __device__ __forceinline__ void ldc(const T* p, float* f) {
    if constexpr (CW == 8) ld8(p, f);
    else if constexpr (CW == 4) ld4(p, f);
    else if constexpr (CW == 2) ld2(p, f);
    else ld1(p, f);
}
template <int CW, typename T> __device__ __forceinline__ void stc(T* p, const float* f) {
    if constexpr (CW == 8) st8(p, f);
    else if constexpr (CW == 4) st4(p, f);
    else if constexpr (CW == 2) st2(p, f);
    else st1(p, f);
}
template <int CW> __device__ __forceinline__ void ldcw(const void* p, bool f32, int c, float* f) {
    if (f32) ldc<CW>((const float*)p + c, f);
    else     ldc<CW>((const uint16_t*)p + c, f);
}

__device__ __forceinline__ bool volume_of(const int* geom, long long rows, int* T, int* H, int* W,
                                          long long* vol) {
    *T = geom[0];
    *H = geom[1];
    *W = geom[2];
    if (*T <= 0 || *H <= 0 || *W <= 0) return false;
    *vol = (long long)*T * *H * *W;
    return *vol <= rows;
}

template <bool RGB>
__global__ __launch_bounds__(kT) void conv3d_plain_kernel(
    const uint16_t* x, const float* w, const float* bias, const int* geom, const uint16_t* res,
    uint16_t* y, int cin, int cout, long long ldx, long long ldr, long long ldy, long long cap) {
    const long long t = geom[0], h = geom[1], width = geom[2];
    if (t <= 0 || h <= 0 || width <= 0 || t > cap / h / width) return;
    const long long id = (long long)blockIdx.x * kT + threadIdx.x;
    const long long row = id / cout;
    if (row >= t * h * width) return;
    const int oc = id % cout;
    float sum = 0;
    if constexpr (RGB) {
        if (h < 2 || width < 2) return;
        const long long plane = h * width;
        const long long frame = row / plane;
        const long long iy = (row / width) % h, ix = row % width;
        for (int dt = 0; dt < 3; ++dt) {
            const long long z = frame + dt - 2;
            if (z < 0) continue;
            for (int dy = 0; dy < 3; ++dy) {
                long long py = iy + dy - 1;
                if (py < 0) py = 1;
                else if (py == h) py = h - 2;
                for (int dx = 0; dx < 3; ++dx) {
                    long long px = ix + dx - 1;
                    if (px < 0) px = 1;
                    else if (px == width) px = width - 2;
                    const auto* pixel = x + (z * plane + py * width + px) * ldx;
                    const auto* tap = w + oc * 81 + dt * 9 + dy * 3 + dx;
                    for (int c = 0; c < 3; ++c)
                        sum = fmaf(bf2f(pixel[c]), tap[c * 27], sum);
                }
            }
        }
    } else {
        const auto* pixel = x + row * ldx;
        const auto* weights = w + (long long)oc * cin;
        for (int c = 0; c < cin; ++c) sum = fmaf(bf2f(pixel[c]), weights[c], sum);
    }
    float value = sum + bias[oc];
    if (res) value = bf2f((uint16_t)bf16x2_rne(value, 0)) + bf2f(res[row * ldr + oc]);
    y[row * ldy + oc] = (uint16_t)bf16x2_rne(value, 0);
}

constexpr int kGnParts = 1024;

__device__ __forceinline__ void chan_merge(float& n, float& mean, float& m2, float nb, float mb,
                                           float m2b) {
    if (nb == 0.0f) return;
    if (n == 0.0f) { n = nb; mean = mb; m2 = m2b; return; }
    const float nab = n + nb;
    const float f = nb / nab;
    const float d = mb - mean;
    mean = mean + d * f;
    m2 = m2 + m2b + d * d * n * f;
    n = nab;
}

template <typename TX, int CW>
__global__ __launch_bounds__(kT) void gn_part_kernel(const TX* __restrict__ x,
                                                     float* __restrict__ stats, int M, int groups,
                                                     int tpr, int cpt, int tpg, int ldx, int rpp) {
    __shared__ float sh[3][kT];
    const int tid = threadIdx.x;
    const int slots = kT / tpr;
    const int c = tid % tpr, slot = tid / tpr;
    const int p = blockIdx.x;
    const int r0 = p * rpp, r1 = min(M, r0 + rpp);
    float cnt = 0.0f, s1 = 0.0f, s2 = 0.0f, shift = 0.0f;
    if (slot < slots)
        for (int r = r0 + slot; r < r1; r += slots)
            for (int q = 0; q < cpt; ++q) {
                float v[CW];
                ldc<CW>(x + (size_t)r * ldx + (c * cpt + q) * CW, v);
                if (cnt == 0.0f) shift = v[0];
#pragma unroll
                for (int j = 0; j < CW; ++j) {
                    const float d = v[j] - shift;
                    s1 += d;
                    s2 += d * d;
                }
                cnt += (float)CW;
            }
    float mean = 0.0f, m2 = 0.0f;
    if (cnt > 0.0f) {
        const float q = s1 / cnt;
        mean = shift + q;
        m2 = fmaxf(s2 - s1 * q, 0.0f);
    }
    sh[0][tid] = cnt;
    sh[1][tid] = mean;
    sh[2][tid] = m2;
    __syncthreads();
    for (int g = tid; g < groups; g += kT) {
        float N = 0.0f, Mn = 0.0f, Q = 0.0f;
        for (int s = 0; s < slots; ++s)
            for (int k = 0; k < tpg; ++k) {
                const int t = s * tpr + g * tpg + k;
                chan_merge(N, Mn, Q, sh[0][t], sh[1][t], sh[2][t]);
            }
        float* o = stats + 2 * groups + ((size_t)g * kGnParts + p) * 3;
        o[0] = N;
        o[1] = Mn;
        o[2] = Q;
    }
}

__global__ __launch_bounds__(kT) void gn_final_kernel(float* __restrict__ stats, int groups,
                                                      int parts, float count, float eps) {
    __shared__ float sh[3][kT];
    const int g = blockIdx.x, tid = threadIdx.x;
    const float* P = stats + 2 * groups + (size_t)g * kGnParts * 3;
    float N = 0.0f, Mn = 0.0f, Q = 0.0f;
    for (int p = tid; p < parts; p += kT) chan_merge(N, Mn, Q, P[3 * p], P[3 * p + 1], P[3 * p + 2]);
    sh[0][tid] = N;
    sh[1][tid] = Mn;
    sh[2][tid] = Q;
    __syncthreads();
    for (int s = kT / 2; s > 0; s >>= 1) {
        if (tid < s) {
            float a = sh[0][tid], b = sh[1][tid], q = sh[2][tid];
            chan_merge(a, b, q, sh[0][tid + s], sh[1][tid + s], sh[2][tid + s]);
            sh[0][tid] = a;
            sh[1][tid] = b;
            sh[2][tid] = q;
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float var = sh[2][0] / count;
        stats[2 * g] = sh[1][0];
        stats[2 * g + 1] = 1.0f / sqrtf(var + eps);
    }
}

template <typename TX, typename TY, int CW>
__global__ __launch_bounds__(kT) void gn_apply_kernel(
    const TX* x, TY* y, const void* __restrict__ w, const void* __restrict__ b,
    const void* __restrict__ mod, const float* __restrict__ stats, int M, int n, int cpr,
    int gs8, int ldx, int ldy, int wf, int bf, int modk, int silu) {
    const long long i = (long long)blockIdx.x * kT + threadIdx.x;
    const int r = (int)(i / cpr);
    if (r >= M) return;
    const int ck = (int)(i - (long long)r * cpr), c = ck * CW;
    const int g = ck / gs8;
    const float mean = stats[2 * g], rstd = stats[2 * g + 1];
    float v[CW], wv[CW], bv[CW];
    ldc<CW>(x + (size_t)r * ldx + c, v);
    ldcw<CW>(w, wf != 0, c, wv);
    ldcw<CW>(b, bf != 0, c, bv);
#pragma unroll
    for (int j = 0; j < CW; ++j) v[j] = (v[j] - mean) * rstd * wv[j] + bv[j];
    if (modk) {
        float sc[CW], sf[CW];
        ldcw<CW>(mod, modk == 2, c, sc);
        ldcw<CW>(mod, modk == 2, n + c, sf);
#pragma unroll
        for (int j = 0; j < CW; ++j) v[j] = v[j] * (1.0f + sc[j]) + sf[j];
    }
    if (silu) {
#pragma unroll
        for (int j = 0; j < CW; ++j) v[j] = v[j] / (1.0f + expf(-v[j]));
    }
    stc<CW>(y + (size_t)r * ldy + c, v);
}

constexpr int kTdK = 5;
constexpr int kTdFB = 4;

__global__ __launch_bounds__(kT) void tconv_dw_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, const uint16_t* __restrict__ b,
    uint16_t* __restrict__ y, const int* __restrict__ geom, int Mcap, int xrows, int n, int ldx,
    int ldy) {
    int gT, gH, gW;
    long long vol;
    if (!volume_of(geom, xrows, &gT, &gH, &gW, &vol)) return;
    const int Mv = vol < (long long)Mcap ? (int)vol : Mcap;
    const int P = gH * gW, cpr = n / 8;
    const long long pairs = (long long)P * cpr;
    constexpr int H = kTdK / 2, WIN = kTdFB + kTdK - 1;
    for (long long q = (long long)blockIdx.x * kT + threadIdx.x; q < pairs;
         q += (long long)gridDim.x * kT) {
        const int p = (int)(q / cpr), c = (int)(q % cpr) * 8;
        float wv[8][kTdK], bv[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
#pragma unroll
            for (int j = 0; j < kTdK; ++j) wv[e][j] = bf2f(w[(size_t)(c + e) * kTdK + j]);
        }
        ld8(b + c, bv);
        uint4 win[WIN];
#pragma unroll
        for (int i = 0; i < WIN; ++i) win[i] = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int i = H; i < kTdK - 1; ++i)
            if (i - H < gT) win[i] = *(const uint4*)(x + ((size_t)(i - H) * P + p) * ldx + c);
        for (int t0 = 0; t0 < gT; t0 += kTdFB) {
#pragma unroll
            for (int i = kTdK - 1; i < WIN; ++i) {
                const int f = t0 - H + i;
                win[i] = f < gT ? *(const uint4*)(x + ((size_t)f * P + p) * ldx + c)
                                : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (int s = 0; s < kTdFB; ++s) {
                const int t = t0 + s;
                const long long row = (long long)t * P + p;
                if (t >= gT || row >= Mv) break;
                float acc[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
#pragma unroll
                for (int j = 0; j < kTdK; ++j) {
                    const int f = t + j - H;
                    if (f < 0 || f >= gT) continue;
                    float xv[8];
                    const uint4 u = win[s + j];
                    xv[0] = bf16w_lo(u.x); xv[1] = bf16w_hi(u.x); xv[2] = bf16w_lo(u.y);
                    xv[3] = bf16w_hi(u.y); xv[4] = bf16w_lo(u.z); xv[5] = bf16w_hi(u.z);
                    xv[6] = bf16w_lo(u.w); xv[7] = bf16w_hi(u.w);
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[e] = acc[e] + wv[e][j] * xv[e];
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[e] = acc[e] + bv[e];
                st8(y + (size_t)row * ldy + c, acc);
            }
#pragma unroll
            for (int i = 0; i < kTdK - 1; ++i) win[i] = win[i + kTdFB];
        }
    }
}

__device__ __forceinline__ void bil_axis(int o, int in, int out, int* i0, int* i1, float* l0,
                                         float* l1) {
    const float s = (float)in / (float)out;
    float src = s * ((float)o + 0.5f) - 0.5f;
    src = src < 0.0f ? 0.0f : src;
    *i0 = (int)src;
    *i1 = *i0 + (*i0 < in - 1 ? 1 : 0);
    *l1 = src - (float)*i0;
    *l0 = 1.0f - *l1;
}

template <typename TV>
__global__ __launch_bounds__(kT) void resize_bilinear_kernel(
    const TV* __restrict__ x, TV* __restrict__ y, const int* __restrict__ geom, long long cap,
    long long xrows, int cpr, int ldx, int ldy) {
    const int T = geom[0], h = geom[1], w = geom[2], H = geom[3], W = geom[4];
    if (T <= 0 || h <= 0 || w <= 0 || H <= 0 || W <= 0) return;
    if ((long long)T * h * w > xrows) return;
    const long long rows = (long long)T * H * W;
    const long long id = (long long)blockIdx.x * kT + threadIdx.x;
    const long long r = id / cpr;
    if (r >= rows || r >= cap) return;
    const int c = (int)(id % cpr) * 8;
    const int t = (int)(r / ((long long)H * W));
    const int rem = (int)(r - (long long)t * H * W);
    const int oi = rem / W, oj = rem - oi * W;
    int i0, i1, j0, j1;
    float ly0, ly1, lx0, lx1;
    bil_axis(oi, h, H, &i0, &i1, &ly0, &ly1);
    bil_axis(oj, w, W, &j0, &j1, &lx0, &lx1);
    const size_t f0 = (size_t)t * h * w;
    float a[8], b[8], d[8], e[8], o[8];
    ld8(x + (f0 + (size_t)i0 * w + j0) * ldx + c, a);
    ld8(x + (f0 + (size_t)i0 * w + j1) * ldx + c, b);
    ld8(x + (f0 + (size_t)i1 * w + j0) * ldx + c, d);
    ld8(x + (f0 + (size_t)i1 * w + j1) * ldx + c, e);
#pragma unroll
    for (int k = 0; k < 8; ++k)
        o[k] = ly0 * (lx0 * a[k] + lx1 * b[k]) + ly1 * (lx0 * d[k] + lx1 * e[k]);
    st8(y + (size_t)r * ldy + c, o);
}

constexpr int kMaxChan = 64;
struct ChanList { float v[kMaxChan]; };

template <typename TX>
__global__ __launch_bounds__(kT) void patch_fold_kernel(
    const TX* __restrict__ x, const int* __restrict__ geom, float* __restrict__ y, ChanList mul,
    ChanList add, int C, int pt, int ph, int pw, int ldx, int ldy, long long cap, long long xrows) {
    const int F = geom[0], Hp = geom[1], Wp = geom[2];
    if (F <= 0 || Hp <= 0 || Wp <= 0) return;
    const long long Hv = (long long)Hp * ph, Wv = (long long)Wp * pw;
    if ((long long)F * pt * Hv * Wv > xrows) return;
    const int K = C * pt * ph * pw;
    const long long rows = (long long)F * Hp * Wp;
    const long long id = (long long)blockIdx.x * kT + threadIdx.x;
    const long long r = id / K;
    if (r >= rows || r >= cap) return;
    const int col = (int)(id % K);
    const int c = col / (pt * ph * pw), sub = col % (pt * ph * pw);
    const int a = sub / (ph * pw), bb = (sub / pw) % ph, d = sub % pw;
    const long long f = r / ((long long)Hp * Wp), i = (r / Wp) % Hp, j = r % Wp;
    const long long vox = ((f * pt + a) * Hv + i * ph + bb) * Wv + j * pw + d;
    float v;
    if constexpr (sizeof(TX) == 2) v = bf2f(x[vox * ldx + c]);
    else                           v = x[vox * ldx + c];
    y[r * ldy + col] = v * mul.v[c] + add.v[c];
}

__global__ __launch_bounds__(kT) void flow_renoise_kernel(
    const float* __restrict__ sigma, const uint32_t* __restrict__ seed, float* __restrict__ x,
    int n, int ldx, long long total, unsigned long long stream) {
    const long long id = (long long)blockIdx.x * kT + threadIdx.x;
    if (id >= total) return;
    const long long k = id / n;
    const int c = (int)(id % n);
    const float s = sigma[0];
    const uint64_t sd = (uint64_t)seed[0] | ((uint64_t)seed[1] << 32);
    const float z = rad_philox_normal_s(sd, stream, (uint64_t)id);
    float* p = x + k * ldx + c;
    const float a = (1.0f - s) * *p;
    const float bz = s * z;
    *p = a + bz;
}

__global__ __launch_bounds__(kT) void cond_aug_kernel(
    const uint32_t* __restrict__ seed, float* __restrict__ x, float a, float oma,
    int n, int ldx, long long total, unsigned long long stream) {
    const long long id = (long long)blockIdx.x * kT + threadIdx.x;
    if (id >= total) return;
    const long long k = id / n;
    const int c = (int)(id % n);
    const uint64_t sd = (uint64_t)seed[0] | ((uint64_t)seed[1] << 32);
    const float z = rad_philox_normal_s(sd, stream, (uint64_t)id);
    float* p = x + k * ldx + c;
    const float av = a * *p;
    const float bz = oma * z;
    *p = av + bz;
}

inline bool is_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }
inline bool is_f32(const RadTensor* t) { return t && t->dtype == RAD_F32; }
inline bool is_i32(const RadTensor* t) { return t && t->dtype == RAD_I32; }

inline bool rows8(const RadTensor* t, long long n, long long* rows, long long* ld) {
    if (!t || n <= 0 || (n & 7)) return false;
    *ld = gen_rows_pitch(t, n, rows);
    return *ld >= 0 && !(*ld & 7) && !((uintptr_t)t->data & 15);
}

int parse_f32_list(const char* s, float* out, int max) {
    int n = 0;
    while (s && *s) {
        char* end = nullptr;
        const double v = std::strtod(s, &end);
        if (end == s) break;
        if (n == max) return max + 1;
        out[n++] = (float)v;
        s = end;
    }
    return n;
}

enum { C3_X = 0, C3_W, C3_B, C3_GEOM, C3_RES, C3_Y };
enum { GN_X = 0, GN_W, GN_B, GN_MOD, GN_STATS, GN_Y };
enum { TD_X = 0, TD_W, TD_B, TD_GEOM, TD_Y };
enum { RB_X = 0, RB_GEOM, RB_Y };
enum { PF_X = 0, PF_GEOM, PF_Y };
enum { FR_SIGMA = 0, FR_SEED, FR_X };
enum { CA_SEED = 0, CA_X };

}  // namespace

extern "C" int gen_rad_conv3d_plain(const RadArgs* a, RadStream stream) {
    const RadTensor *x = gen_opt(a, C3_X), *w = gen_opt(a, C3_W), *b = gen_opt(a, C3_B);
    const RadTensor *geom = gen_opt(a, C3_GEOM), *res = gen_opt(a, C3_RES), *y = gen_opt(a, C3_Y);
    if (!x || !w || !b || !geom || !y) return GEN_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(y) || !is_f32(w) || !is_f32(b) ||
        !is_i32(geom) || (res && !is_bf16(res)))
        return GEN_NO(RAD_E_DTYPE);
    const long long cin = gen_geti_or(a, "cin", 0), cout = gen_geti_or(a, "cout", 0);
    const long long k = gen_geti_or(a, "k", 0), kt = gen_geti_or(a, "kt", 0);
    const bool rgb = k == 3 && kt == 3 && cin == 3;
    const int padded = rgb ? 1 : 0;
    const char* pad = gen_gets(a, "pad");
    const char* tpad = gen_gets(a, "tpad");
    if ((!rgb && (k != 1 || kt != 1)) || cin <= 0 || cout <= 0 || cin > 16384 || cout > 16384 ||
        gen_geti_or(a, "stride", 1) != 1 || gen_geti_or(a, "stride_t", 1) != 1 ||
        gen_geti_or(a, "causal", 0) != padded || gen_geti_or(a, "reflect", 0) != padded ||
        (pad && std::strcmp(pad, "same")) || (tpad && std::strcmp(tpad, "zero")) ||
        gen_geti_or(a, "tpre", 0) != 0 ||
        gen_numel(w) != cout * cin * (rgb ? 27 : 1) ||
        gen_numel(b) < cout || gen_numel(geom) < 3)
        return GEN_NO(RAD_E_SHAPE);
    if (!gen_contig(w) || !gen_contig(b) || !gen_contig(geom)) return GEN_NO(RAD_E_STRIDE);
    long long rx = 0, ry = 0, rr = 0;
    const long long ldx = gen_rows_pitch(x, cin, &rx);
    const long long ldy = gen_rows_pitch(y, cout, &ry);
    const long long ldr = res ? gen_rows_pitch(res, cout, &rr) : 0;
    if (ldx < 0 || ldy < 0 || ldr < 0) return GEN_NO(RAD_E_STRIDE);
    long long cap = rx < ry ? rx : ry;
    if (res && rr < cap) cap = rr;
    if (cap <= 0 || cap > ((1ll << 31) - kT) / cout) return GEN_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)((cap * cout + kT - 1) / kT));
    const auto* xp = (const uint16_t*)gen_p(x);
    const auto* wp = (const float*)gen_p(w);
    const auto* bp = (const float*)gen_p(b);
    const auto* gp = (const int*)gen_p(geom);
    const auto* rp = (const uint16_t*)gen_p(res);
    auto* yp = (uint16_t*)gen_wp(y);
    if (rgb) return GEN_EMIT(stream, conv3d_plain_kernel<true>, grid, dim3(kT), 0,
                             xp, wp, bp, gp, rp, yp, (int)cin, (int)cout, ldx, ldr, ldy, cap);
    return GEN_EMIT(stream, conv3d_plain_kernel<false>, grid, dim3(kT), 0,
                    xp, wp, bp, gp, rp, yp, (int)cin, (int)cout, ldx, ldr, ldy, cap);
}

extern "C" int gen_rad_group_norm(const RadArgs* a, RadStream stream) {
    const RadTensor *x = gen_opt(a, GN_X), *w = gen_opt(a, GN_W), *b = gen_opt(a, GN_B);
    const RadTensor *mod = gen_opt(a, GN_MOD), *st = gen_opt(a, GN_STATS), *y = gen_opt(a, GN_Y);
    if (!x || !w || !b || !st || !y) return GEN_NO(RAD_E_INVAL);
    if ((!is_bf16(x) && !is_f32(x)) || (!is_bf16(y) && !is_f32(y)) || (!is_bf16(w) && !is_f32(w)) ||
        (!is_bf16(b) && !is_f32(b)) || (mod && !is_bf16(mod) && !is_f32(mod)) || !is_f32(st))
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), groups = gen_geti_or(a, "groups", 0);
    const char* act = gen_gets(a, "act");
    int silu = 0;
    if (act && *act) {
        if (!std::strcmp(act, "silu")) silu = 1;
        else if (std::strcmp(act, "none")) return GEN_NO(RAD_E_INVAL);
    }
    if (groups <= 0 || groups > kT || n <= 0 || n % groups)
        return GEN_NO(RAD_E_SHAPE);
    const long long cg = n / groups;
    const int CW = cg % 8 == 0 ? 8 : cg % 4 == 0 ? 4 : cg % 2 == 0 ? 2 : 1;
    const int cpr = (int)(n / CW), gs8 = (int)(cg / CW);
    int cpt = 1;
    while (cpr / cpt > kT || gs8 % cpt) ++cpt;
    const int tpr = cpr / cpt, tpg = gs8 / cpt;
    if (gen_numel(w) < n || gen_numel(b) < n || (mod && gen_numel(mod) < 2 * n) ||
        gen_numel(st) < groups * (2 + 3 * kGnParts))
        return GEN_NO(RAD_E_SHAPE);
    if (!gen_contig(w) || !gen_contig(b) || (mod && !gen_contig(mod)) || !gen_contig(st) ||
        !gen_aligned(gen_p(w), 16) || !gen_aligned(gen_p(b), 16) || !gen_aligned(gen_p(mod), 16))
        return GEN_NO(RAD_E_STRIDE);
    long long rx = 0, ldx = 0, ry = 0, ldy = 0;
    if (!rows8(x, n, &rx, &ldx) || !rows8(y, n, &ry, &ldy)) return GEN_NO(RAD_E_STRIDE);
    const long long M = ry;
    if (M <= 0 || M > rx || M > ry || M * cg >= (1ll << 31)) return GEN_NO(RAD_E_SHAPE);
    const int slots = kT / tpr;
    long long rpp = (M + kGnParts - 1) / kGnParts;
    rpp = (rpp + slots - 1) / slots * slots;
    const int parts = (int)((M + rpp - 1) / rpp);
    float* S = (float*)gen_wp(st);
    const float eps = (float)gen_getf(a, "eps", 1e-5);
    int rc;
#define GN_P(TX, C4)                                                                              \
    rc = GEN_EMIT(stream, (gn_part_kernel<TX, C4>), dim3((unsigned)parts), dim3(kT), 0,           \
                  (const TX*)gen_p(x), S, (int)M, (int)groups, tpr, cpt, tpg, (int)ldx, (int)rpp)
    if (is_f32(x)) {
        if (CW == 8)      GN_P(float, 8);
        else if (CW == 4) GN_P(float, 4);
        else if (CW == 2) GN_P(float, 2);
        else              GN_P(float, 1);
    } else {
        if (CW == 8)      GN_P(uint16_t, 8);
        else if (CW == 4) GN_P(uint16_t, 4);
        else if (CW == 2) GN_P(uint16_t, 2);
        else              GN_P(uint16_t, 1);
    }
#undef GN_P
    if (rc != RAD_OK) return GEN_NO(rc);
    rc = GEN_EMIT(stream, gn_final_kernel, dim3((unsigned)groups), dim3(kT), 0, S, (int)groups,
                  parts, (float)(M * cg), eps);
    if (rc != RAD_OK) return GEN_NO(rc);
    const int modk = !mod ? 0 : is_f32(mod) ? 2 : 1;
    const dim3 grid((unsigned)((M * cpr + kT - 1) / kT));
#define GN_A2(TX, TY, C4)                                                                         \
    return GEN_EMIT(stream, (gn_apply_kernel<TX, TY, C4>), grid, dim3(kT), 0, (const TX*)gen_p(x),\
                    (TY*)gen_wp(y), gen_p(w), gen_p(b), gen_p(mod), (const float*)S, (int)M,      \
                    (int)n, cpr, gs8, (int)ldx, (int)ldy, (int)is_f32(w), (int)is_f32(b),         \
                    modk, silu)
#define GN_A(TX, TY)                                                                              \
    do { if (CW == 8) GN_A2(TX, TY, 8);                                                           \
         else if (CW == 4) GN_A2(TX, TY, 4);                                                      \
         else if (CW == 2) GN_A2(TX, TY, 2);                                                      \
         else GN_A2(TX, TY, 1); } while (0)
    if (is_f32(x)) {
        if (is_f32(y)) GN_A(float, float);
        GN_A(float, uint16_t);
    }
    if (is_f32(y)) GN_A(uint16_t, float);
    GN_A(uint16_t, uint16_t);
#undef GN_A
#undef GN_A2
}

extern "C" int gen_rad_tconv_dw(const RadArgs* a, RadStream stream) {
    const RadTensor *x = gen_opt(a, TD_X), *w = gen_opt(a, TD_W), *b = gen_opt(a, TD_B);
    const RadTensor *geom = gen_opt(a, TD_GEOM), *y = gen_opt(a, TD_Y);
    if (!x || !w || !b || !geom || !y) return GEN_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(w) || !is_bf16(b) || !is_bf16(y) || !is_i32(geom))
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), k = gen_geti_or(a, "k", 0);
    if (n <= 0 || (n & 7) || k != kTdK || gen_numel(w) < n * k || gen_numel(b) < n ||
        gen_numel(geom) < 3)
        return GEN_NO(RAD_E_SHAPE);
    if (!gen_contig(w) || !gen_contig(b) || !gen_contig(geom) || !gen_aligned(gen_p(b), 16))
        return GEN_NO(RAD_E_STRIDE);
    long long rx = 0, ldx = 0, ry = 0, ldy = 0;
    if (!rows8(x, n, &rx, &ldx) || !rows8(y, n, &ry, &ldy)) return GEN_NO(RAD_E_STRIDE);
    const long long M = ry;
    if (M <= 0 || rx * ldx >= (1ll << 40)) return GEN_NO(RAD_E_SHAPE);
    const long long pairs = M * (n / 8);
    const unsigned blocks = (unsigned)std::min<long long>((pairs + kT - 1) / kT, 2048);
    return GEN_EMIT(stream, tconv_dw_kernel, dim3(blocks), dim3(kT), 0,
                    (const uint16_t*)gen_p(x), (const uint16_t*)gen_p(w),
                    (const uint16_t*)gen_p(b), (uint16_t*)gen_wp(y), (const int*)gen_p(geom),
                    (int)M, (int)std::min<long long>(rx, (1ll << 31) - 1), (int)n, (int)ldx,
                    (int)ldy);
}

extern "C" int gen_rad_resize_bilinear(const RadArgs* a, RadStream stream) {
    const RadTensor *x = gen_opt(a, RB_X), *geom = gen_opt(a, RB_GEOM), *y = gen_opt(a, RB_Y);
    if (!x || !geom || !y) return GEN_NO(RAD_E_INVAL);
    if ((!is_bf16(x) && !is_f32(x)) || x->dtype != y->dtype || !is_i32(geom))
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0);
    if (n <= 0 || (n & 7) || gen_numel(geom) < 5) return GEN_NO(RAD_E_SHAPE);
    if (!gen_contig(geom)) return GEN_NO(RAD_E_STRIDE);
    long long rx = 0, ldx = 0, ry = 0, ldy = 0;
    if (!rows8(x, n, &rx, &ldx) || !rows8(y, n, &ry, &ldy)) return GEN_NO(RAD_E_STRIDE);
    const long long M = ry;
    if (M <= 0) return GEN_NO(RAD_E_SHAPE);
    const long long total = M * (n / 8);
    const dim3 grid((unsigned)((total + kT - 1) / kT));
    if (is_f32(x))
        return GEN_EMIT(stream, resize_bilinear_kernel<float>, grid, dim3(kT), 0,
                        (const float*)gen_p(x), (float*)gen_wp(y), (const int*)gen_p(geom), M, rx,
                        (int)(n / 8), (int)ldx, (int)ldy);
    return GEN_EMIT(stream, resize_bilinear_kernel<uint16_t>, grid, dim3(kT), 0,
                    (const uint16_t*)gen_p(x), (uint16_t*)gen_wp(y), (const int*)gen_p(geom), M,
                    rx, (int)(n / 8), (int)ldx, (int)ldy);
}

extern "C" int gen_rad_patch_fold(const RadArgs* a, RadStream stream) {
    const RadTensor *x = gen_opt(a, PF_X), *geom = gen_opt(a, PF_GEOM), *y = gen_opt(a, PF_Y);
    if (!x || !geom || !y) return GEN_NO(RAD_E_INVAL);
    if ((!is_f32(x) && !is_bf16(x)) || !is_f32(y) || !is_i32(geom)) return GEN_NO(RAD_E_DTYPE);
    const long long C = gen_geti_or(a, "C", 0), pt = gen_geti_or(a, "pt", 0);
    const long long ph = gen_geti_or(a, "ph", 0), pw = gen_geti_or(a, "pw", 0);
    ChanList mul{}, add{};
    if (C <= 0 || C > kMaxChan || pt <= 0 || ph <= 0 || pw <= 0 ||
        parse_f32_list(gen_gets(a, "mul"), mul.v, kMaxChan) != C ||
        parse_f32_list(gen_gets(a, "add"), add.v, kMaxChan) != C || gen_numel(geom) < 3)
        return GEN_NO(RAD_E_SHAPE);
    const long long K = C * pt * ph * pw;
    long long rx = 0, ry = 0;
    const long long ldx = gen_rows_pitch(x, C, &rx), ldy = gen_rows_pitch(y, K, &ry);
    if (ldx < 0 || ldy < 0 || !gen_contig(geom)) return GEN_NO(RAD_E_STRIDE);
    const long long M = ry;
    if (M <= 0 || rx <= 0) return GEN_NO(RAD_E_SHAPE);
    const long long total = M * K;
    const dim3 grid((unsigned)((total + kT - 1) / kT));
    if (is_f32(x))
        return GEN_EMIT(stream, patch_fold_kernel<float>, grid, dim3(kT), 0,
                        (const float*)gen_p(x), (const int*)gen_p(geom), (float*)gen_wp(y), mul,
                        add, (int)C, (int)pt, (int)ph, (int)pw, (int)ldx, (int)ldy, M, rx);
    return GEN_EMIT(stream, patch_fold_kernel<uint16_t>, grid, dim3(kT), 0,
                    (const uint16_t*)gen_p(x), (const int*)gen_p(geom), (float*)gen_wp(y), mul,
                    add, (int)C, (int)pt, (int)ph, (int)pw, (int)ldx, (int)ldy, M, rx);
}

extern "C" int gen_rad_flow_renoise(const RadArgs* a, RadStream stream) {
    const RadTensor *sg = gen_opt(a, FR_SIGMA), *seed = gen_opt(a, FR_SEED), *x = gen_opt(a, FR_X);
    if (!sg || !seed || !x) return GEN_NO(RAD_E_INVAL);
    if (!is_f32(sg) || !is_f32(x) || (seed->dtype != RAD_U32 && seed->dtype != RAD_I32))
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), sm = gen_geti_or(a, "stream", 0);
    if (n <= 0 || sm < 0 || gen_numel(sg) < 1 || gen_numel(seed) < 2) return GEN_NO(RAD_E_SHAPE);
    long long rx = 0;
    const long long ldx = gen_rows_pitch(x, n, &rx);
    if (ldx < 0 || !gen_contig(seed)) return GEN_NO(RAD_E_STRIDE);
    const long long M = rx;
    if (M <= 0) return GEN_NO(RAD_E_SHAPE);
    const long long total = M * n;
    return GEN_EMIT(stream, flow_renoise_kernel, dim3((unsigned)((total + kT - 1) / kT)), dim3(kT),
                    0, (const float*)gen_p(sg), (const uint32_t*)gen_p(seed), (float*)gen_wp(x),
                    (int)n, (int)ldx, total, (unsigned long long)sm);
}

extern "C" int gen_rad_cond_aug(const RadArgs* a, RadStream stream) {
    const RadTensor *seed = gen_opt(a, CA_SEED), *x = gen_opt(a, CA_X);
    if (!seed || !x) return GEN_NO(RAD_E_INVAL);
    if (!is_f32(x) || (seed->dtype != RAD_U32 && seed->dtype != RAD_I32))
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), sm = gen_geti_or(a, "stream", 0);
    const double aug = gen_getf(a, "aug", -1.0);
    if (n <= 0 || sm < 0 || !(aug >= 0.0 && aug < 1.0) || gen_numel(seed) < 2)
        return GEN_NO(RAD_E_SHAPE);
    long long rx = 0;
    const long long ldx = gen_rows_pitch(x, n, &rx);
    if (ldx < 0 || !gen_contig(seed)) return GEN_NO(RAD_E_STRIDE);
    const long long M = rx;
    if (M <= 0) return GEN_NO(RAD_E_SHAPE);
    const long long total = M * n;
    const float av = (float)aug, omv = (float)(1.0 - aug);
    return GEN_EMIT(stream, cond_aug_kernel, dim3((unsigned)((total + kT - 1) / kT)), dim3(kT),
                    0, (const uint32_t*)gen_p(seed), (float*)gen_wp(x), av, omv,
                    (int)n, (int)ldx, total, (unsigned long long)sm);
}
