// r4d_conv2d_nhwc.hip -- the image decoder's convolution, gfx1201: an implicit GEMM over
// (tap, channel) with the weight stored tap-major, plus the direct form for an input whose channel
// count is not a multiple of eight.
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_gdn_wmma.h"

#include <cstdint>
#include <cstring>

namespace {

constexpr int kT = 256;

__device__ __forceinline__ void ld8(const uint16_t* p, float* f) {
    const uint4 u = *(const uint4*)p;
    f[0] = bf16w_lo(u.x); f[1] = bf16w_hi(u.x); f[2] = bf16w_lo(u.y); f[3] = bf16w_hi(u.y);
    f[4] = bf16w_lo(u.z); f[5] = bf16w_hi(u.z); f[6] = bf16w_lo(u.w); f[7] = bf16w_hi(u.w);
}
__device__ __forceinline__ void st8(uint16_t* p, const float* f) {
    uint4 u;
    u.x = (uint32_t)f32_to_bf16(f[0]) | ((uint32_t)f32_to_bf16(f[1]) << 16);
    u.y = (uint32_t)f32_to_bf16(f[2]) | ((uint32_t)f32_to_bf16(f[3]) << 16);
    u.z = (uint32_t)f32_to_bf16(f[4]) | ((uint32_t)f32_to_bf16(f[5]) << 16);
    u.w = (uint32_t)f32_to_bf16(f[6]) | ((uint32_t)f32_to_bf16(f[7]) << 16);
    *(uint4*)p = u;
}

inline int st_of(hipError_t e) { return e == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE); }
inline unsigned blocks_for(int64_t n) { return (unsigned)((n + kT - 1) / kT); }
inline bool is_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }

inline bool image_of(const RadTensor* t, long long c, long long* H, long long* W,
                     bool pitched = false) {
    if (!t || t->rank != 2 || c <= 0 || t->shape[1] % c || t->stride[1] != 1 ||
        (pitched ? t->stride[0] < t->shape[1] : t->stride[0] != t->shape[1]))
        return false;
    *H = t->shape[0];
    *W = t->shape[1] / c;
    return true;
}

// ---------------------------------------------------------------------------- conv2d_nhwc
// An implicit GEMM: y[pixel][cout] = sum over (tap, cin) of x_virtual[pixel's tap][cin] *
// w[cout][tap][cin]. The weight is stored tap-major (r4d_layout.cpp relayouts PyTorch's
// [cout][cin][k][k] at load), so K runs over taps then channels and a 64-wide K tile of the image
// is eight 16-byte reads of NHWC rows; no im2col buffer.
//
// The block is r4d_gemm_bf16_nt_tiled's: eight waves, an activation tile of BP pixels and a weight
// tile of BC output channels staged through LDS 64 K at a time, with the next tile's loads in
// flight under the current WMMA. The weight is the WMMA's A operand and the pixels its B, so a
// lane's accumulator is eight consecutive output channels of one pixel and the store is 16 bytes.
//
// An eight-channel input chunk never straddles a tap because cin is a multiple of eight (the shim
// sends anything else to the direct kernel); a chunk past the image, K or the last pixel is zeros.
//
// Kernel size and upsampling are template parameters (KS, UP; 0 reads the argument): at runtime
// they cost two integer divisions per staged chunk (~500 integer instructions beside 48 WMMA a
// wave), at 3 and 2 a multiply-shift and a shift.
#define CV_BK 64
#define CV_PITCH (CV_BK + 8)

template <int TP, int TC, int KS, int UP>
__global__ __launch_bounds__(256) void conv_igemm_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ bias, uint16_t* __restrict__ y, int Hv, int Wv, int cin, int Wo,
    int cout, int k, int stride, int up, int pt, int pl, int x_ld, int y_ld, int Mpx, int K) {
    constexpr int BP = 2 * TP * 16, BC = 4 * TC * 16;
    constexpr int CPR = CV_BK / 8;
    constexpr int AL = BP * CPR / 256, WL = BC * CPR / 256;
    static_assert(AL >= 1 && WL >= 1, "every thread stages whole chunks");
    __shared__ __attribute__((aligned(16))) uint16_t sA[BP * CV_PITCH];
    __shared__ __attribute__((aligned(16))) uint16_t sW[BC * CV_PITCH];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wp = wave / 4, wc = wave % 4;
    const int p0 = blockIdx.x * BP, c0 = blockIdx.y * BC;
    const int kq = KS ? KS : k, kk2 = kq * kq;

    int a_oy[AL], a_ox[AL], a_t[AL], a_ci[AL];
    bool a_ok[AL];
    uint16_t* adst[AL];
    #pragma unroll
    for (int i = 0; i < AL; ++i) {
        const int c = tid + 256 * i, r = c / CPR, e = (c % CPR) * 8;
        const int m = p0 + r;
        a_ok[i] = m < Mpx;
        const int mm = a_ok[i] ? m : 0;
        a_oy[i] = mm / Wo;
        a_ox[i] = mm % Wo;
        a_t[i] = e / cin;
        a_ci[i] = e % cin;
        adst[i] = sA + r * CV_PITCH + e;
    }
    size_t w_off[WL];
    int w_e[WL];
    bool w_ok[WL];
    uint16_t* wdst[WL];
    #pragma unroll
    for (int i = 0; i < WL; ++i) {
        const int c = tid + 256 * i, r = c / CPR, e = (c % CPR) * 8;
        const int co = c0 + r;
        w_ok[i] = co < cout;
        w_off[i] = (size_t)(w_ok[i] ? co : 0) * K + e;
        w_e[i] = e;
        wdst[i] = sW + r * CV_PITCH + e;
    }
    const r4d_u32x4 zero = {0u, 0u, 0u, 0u};
    auto loadA = [&](int i) -> r4d_u32x4 {
        if (!a_ok[i] || a_t[i] >= kk2) return zero;
        const int kh = a_t[i] / kq, kw = a_t[i] - kh * kq;
        const int iy = a_oy[i] * stride + kh - pt, ix = a_ox[i] * stride + kw - pl;
        if (iy < 0 || iy >= Hv || ix < 0 || ix >= Wv) return zero;
        /* Both are non-negative here, so a halving is a shift. */
        const int sy = UP == 1 ? iy : UP == 2 ? (iy >> 1) : iy / up;
        const int sx = UP == 1 ? ix : UP == 2 ? (ix >> 1) : ix / up;
        return *(const r4d_u32x4*)(x + (size_t)sy * x_ld + (size_t)sx * cin + a_ci[i]);
    };
    auto loadW = [&](int i, int kt) -> r4d_u32x4 {
        if (!w_ok[i] || kt * CV_BK + w_e[i] >= K) return zero;
        return *(const r4d_u32x4*)(w + w_off[i] + (size_t)kt * CV_BK);
    };

    const uint16_t* fa = sA + (wp * TP * 16 + (lane & 15)) * CV_PITCH + 4 * (lane >> 4);
    const uint16_t* fw = sW + (wc * TC * 16 + (lane & 15)) * CV_PITCH + 4 * (lane >> 4);

    v8f acc[TC][TP];
    #pragma unroll
    for (int j = 0; j < TC; ++j)
        #pragma unroll
        for (int i = 0; i < TP; ++i) acc[j][i] = (v8f)(0.f);

    r4d_u32x4 ra[AL], rw[WL];
    #pragma unroll
    for (int i = 0; i < AL; ++i) ra[i] = loadA(i);
    #pragma unroll
    for (int i = 0; i < WL; ++i) rw[i] = loadW(i, 0);

    const int nk = (K + CV_BK - 1) / CV_BK;
    for (int kt = 0; kt < nk; ++kt) {
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < AL; ++i) *(r4d_u32x4*)adst[i] = ra[i];
        #pragma unroll
        for (int i = 0; i < WL; ++i) *(r4d_u32x4*)wdst[i] = rw[i];
        __syncthreads();
        if (kt + 1 < nk) {
            #pragma unroll
            for (int i = 0; i < AL; ++i) {
                a_ci[i] += CV_BK;
                while (a_ci[i] >= cin) { a_ci[i] -= cin; ++a_t[i]; }
                ra[i] = loadA(i);
            }
            #pragma unroll
            for (int i = 0; i < WL; ++i) rw[i] = loadW(i, kt + 1);
        }
        #pragma unroll
        for (int s = 0; s < CV_BK / 16; ++s) {
            v8bf af[TP], wf[TC];
            #pragma unroll
            for (int i = 0; i < TP; ++i) af[i] = fragP(fa + i * 16 * CV_PITCH + s * 16);
            #pragma unroll
            for (int j = 0; j < TC; ++j) wf[j] = fragP(fw + j * 16 * CV_PITCH + s * 16);
            #pragma unroll
            for (int j = 0; j < TC; ++j)
                #pragma unroll
                for (int i = 0; i < TP; ++i) acc[j][i] = mma(wf[j], af[i], acc[j][i]);
        }
    }

    #pragma unroll
    for (int j = 0; j < TC; ++j)
        #pragma unroll
        for (int i = 0; i < TP; ++i) {
            const int px = p0 + (wp * TP + i) * 16 + (lane & 15);
            const int co = c0 + (wc * TC + j) * 16 + 8 * (lane >> 4);
            if (px >= Mpx || co >= cout) continue;
            const int oy = px / Wo, ox = px % Wo;
            uint16_t* dst = y + (size_t)oy * y_ld + (size_t)ox * cout + co;
            if (co + 8 <= cout && ((uintptr_t)dst & 15) == 0 &&
                ((uintptr_t)(bias + co) & 15) == 0) {
                float f[8], b[8];
                ld8(bias + co, b);
                #pragma unroll
                for (int e = 0; e < 8; ++e) f[e] = acc[j][i][e] + b[e];
                st8(dst, f);
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e)
                    if (co + e < cout) dst[e] = f32_to_bf16(acc[j][i][e] + bf2f(bias[co + e]));
            }
        }
}

// The direct form, for an input whose channel count is not a multiple of eight (an RGBA image
// into the first layer): a thread an output element, f32 over (tap, cin), the same tap-major
// weight.
__global__ __launch_bounds__(kT) void conv_direct_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ bias, uint16_t* __restrict__ y, int Hv, int Wv, int cin, int Wo,
    int cout, int k, int stride, int up, int pt, int pl, int x_ld, int y_ld, int64_t total) {
    const int64_t t = (int64_t)blockIdx.x * kT + threadIdx.x;
    if (t >= total) return;
    const int co = (int)(t % cout);
    const int64_t px = t / cout;
    const int oy = (int)(px / Wo), ox = (int)(px % Wo);
    const int K = k * k * cin;
    float acc = 0.0f;
    for (int kh = 0; kh < k; ++kh) {
        const int iy = oy * stride + kh - pt;
        if (iy < 0 || iy >= Hv) continue;
        for (int kw = 0; kw < k; ++kw) {
            const int ix = ox * stride + kw - pl;
            if (ix < 0 || ix >= Wv) continue;
            const uint16_t* xp = x + (size_t)(iy / up) * x_ld + (size_t)(ix / up) * cin;
            const uint16_t* wp = w + (size_t)co * K + (size_t)(kh * k + kw) * cin;
            for (int ci = 0; ci < cin; ++ci) acc += bf2f(wp[ci]) * bf2f(xp[ci]);
        }
    }
    y[(size_t)oy * y_ld + (size_t)ox * cout + co] = f32_to_bf16(acc + bf2f(bias[co]));
}

}  // namespace

extern "C" int r4d_rad_conv2d_nhwc(const RadArgs* a, RadStream s) {
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *b = r4d_opt(a, 2), *y = r4d_opt(a, 3);
    if (!x || !w || !b || !y) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(w) || !is_bf16(b) || !is_bf16(y)) return R4D_NO(RAD_E_DTYPE);
    const long long cin = r4d_geti_or(a, "cin", 0), cout = r4d_geti_or(a, "cout", 0);
    const long long k = r4d_geti_or(a, "k", 0), stride = r4d_geti_or(a, "stride", 1);
    const long long up = r4d_geti_or(a, "up", 1);
    const char* pad = r4d_gets(a, "pad");
    const bool down = pad && !std::strcmp(pad, "down");
    const bool causal = pad && !std::strcmp(pad, "causal");
    if (pad && !down && !causal && std::strcmp(pad, "same")) return R4D_NO(RAD_E_INVAL);
    if (cin <= 0 || cout <= 0 || k <= 0 || stride <= 0 || up <= 0) return R4D_NO(RAD_E_SHAPE);
    long long Hin = 0, Win = 0, Ho = 0, Wo = 0;
    /* y may be a column slice of wider rows (a channel written into its own columns): both kernels
     * store at its row pitch. */
    if (!image_of(x, cin, &Hin, &Win) || !image_of(y, cout, &Ho, &Wo, true))
        return R4D_NO(RAD_E_SHAPE);
    const long long Hv = Hin * up, Wv = Win * up;
    /* Rows padded above `pt` and below `pb`, columns `pl` left and `pr` right. */
    const long long pt = down ? 0 : causal ? k - 1 : k / 2, pb = down ? 1 : causal ? 0 : k / 2;
    const long long pl = down ? 0 : k / 2, pr = down ? 1 : k / 2;
    if ((Hv + pt + pb - k) / stride + 1 != Ho || (Wv + pl + pr - k) / stride + 1 != Wo)
        return R4D_NO(RAD_E_SHAPE);
    const long long K = k * k * cin;
    if (r4d_numel(w) < cout * K || r4d_numel(b) < cout) return R4D_NO(RAD_E_SHAPE);
    const long long Mpx = Ho * Wo;
    if (Mpx <= 0 || Mpx >= (1ll << 31) || (long long)Ho * Wo * cout >= (1ll << 40))
        return R4D_NO(RAD_E_SHAPE);
    hipStream_t st = (hipStream_t)s;
    if (cin % 8 || ((uintptr_t)x->data & 15) || ((uintptr_t)w->data & 15)) {
        const long long total = Mpx * cout;
        hipLaunchKernelGGL(conv_direct_kernel, dim3(blocks_for(total)), dim3(kT), 0, st,
                           (const uint16_t*)x->data, (const uint16_t*)w->data,
                           (const uint16_t*)b->data, (uint16_t*)y->data, (int)Hv, (int)Wv,
                           (int)cin, (int)Wo, (int)cout, (int)k, (int)stride, (int)up, (int)pt,
                           (int)pl, (int)x->stride[0], (int)y->stride[0], (int64_t)total);
        return st_of(hipGetLastError());
    }
    auto fits = [cout](long long bc) {
        const long long padded = (cout + bc - 1) / bc * bc;
        return (padded - cout) * 3 < padded;
    };
#define R4D_CONV(TP, TC, KS, UP)                                                                 \
    hipLaunchKernelGGL((conv_igemm_kernel<TP, TC, KS, UP>),                                      \
                       dim3((unsigned)((Mpx + 2 * TP * 16 - 1) / (2 * TP * 16)),                  \
                            (unsigned)((cout + 4 * TC * 16 - 1) / (4 * TC * 16))),               \
                       dim3(256), 0, st, (const uint16_t*)x->data, (const uint16_t*)w->data,     \
                       (const uint16_t*)b->data, (uint16_t*)y->data, (int)Hv, (int)Wv, (int)cin, \
                       (int)Wo, (int)cout, (int)k, (int)stride, (int)up, (int)pt, (int)pl,       \
                       (int)x->stride[0], (int)y->stride[0], (int)Mpx, (int)K)
#define R4D_CONV_K(TP, TC)                                                                       \
    if (k == 3 && up == 1)      R4D_CONV(TP, TC, 3, 1);                                          \
    else if (k == 3 && up == 2) R4D_CONV(TP, TC, 3, 2);                                          \
    else if (k == 1 && up == 1) R4D_CONV(TP, TC, 1, 1);                                          \
    else                        R4D_CONV(TP, TC, 0, 0)
    if (fits(192))      { R4D_CONV_K(4, 3); }
    else if (fits(128)) { R4D_CONV_K(4, 2); }
    else                { R4D_CONV_K(4, 1); }
#undef R4D_CONV_K
#undef R4D_CONV
    return st_of(hipGetLastError());
}
