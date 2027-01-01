// R4D -- the audio generator's ops (docs/OPS.md, "Audio generation"): a vocoder's 1-D
// convolutions and snake activation, the guided top-k sampler a frame's codes are drawn with, a
// frame's residual-code embedding and conditioning row, and the window ops of a denoiser that
// runs over overlapping runs of frames.
//
// Each kernel rounds where its libref function does (libref/ref_audio.cpp). Only reduction order
// differs (a WMMA tile here, a sequential sum there), so a sum can land one bf16 step apart.
//
// Sequenced operands follow every sequenced op here: `cu_seqlens` holds row indices of the
// operands themselves, and each sequence is padded on its own.
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_f32_tile.h"
#include "r4d_gdn_wmma.h"
#include "rad_philox.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace {


constexpr int kT = 256;

/* One workgroup a (query, head), <=512 keys. Only the reference encoder uses this f32
 * attention path; its sequence is at most 250 rows, so no quadratic global score plane. */
__device__ __forceinline__ float bfr(float v) { return bf2f(f32_to_bf16(v)); }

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

// The sequence that owns row r: linear, because a vocoder pass has two (a stereo pair) and a
// window pass a handful.
__device__ __forceinline__ int seq_of(const int* cu, int n_seq, int r) {
    int s = 0;
    while (s + 1 < n_seq && cu[s + 1] <= r) ++s;
    return s;
}

__device__ __forceinline__ uint64_t seed_of(const uint32_t* seed, int e) {
    return (uint64_t)seed[2 * e] | ((uint64_t)seed[2 * e + 1] << 32);
}

// ---------------------------------------------------------------------------- conv1d
// An implicit GEMM, r4d_gen.hip's conv_igemm_kernel cut to one dimension: y[row][cout] = sum
// over (tap, cin) of x[row * stride + tap * dil - pad][cin] * w[cout][tap][cin], the weight stored
// tap-major (r4d_layout.cpp relayouts PyTorch's [cout][cin][k] at load), so a 64-wide K tile is
// eight 16-byte reads of input rows. A chunk outside its row's sequence reads zeros, which is the
// per-sequence padding. Eight waves, BP rows x BC output channels a block, the next K tile's
// loads in flight under the current WMMA.
#define C1_BK 64
#define C1_PITCH (C1_BK + 8)

// The output activation: 0 none, 1 tanh, 2 a clamp to [-1, 1] (a vocoder's output clamp), which
// leaves a NaN a NaN as libref's comparisons do (fminf / fmaxf would return the bound).
__device__ __forceinline__ float conv_act(float v, int act) {
    if (act == 1) return tanhf(v);
    if (act == 2) return v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : v);
    return v;
}

/* Output row `row` reads input row row * st + tap * dil - pad, zero outside its sequence. */
template <int TP, int TC>
__global__ __launch_bounds__(256) void conv1d_igemm_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ bias, const uint16_t* __restrict__ res,
    const int* __restrict__ cu, uint16_t* __restrict__ y, int n_seq, int r_beg, int r_end,
    int cin, int cout, int k, int dil, int pad, int stride, int cdiv, int x_ld, int y_ld,
    int res_ld, int act) {
    constexpr int BP = 2 * TP * 16, BC = 4 * TC * 16;
    constexpr int CPR = C1_BK / 8;
    constexpr int AL = BP * CPR / 256, WL = BC * CPR / 256;
    static_assert(AL >= 1 && WL >= 1, "every thread stages whole chunks");
    __shared__ __attribute__((aligned(16))) uint16_t sA[BP * C1_PITCH];
    __shared__ __attribute__((aligned(16))) uint16_t sW[BC * C1_PITCH];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wp = wave / 4, wc = wave % 4;
    const int p0 = r_beg + blockIdx.x * BP, c0 = blockIdx.y * BC;
    const int K = k * cin;

    int a_row[AL], a_t[AL], a_ci[AL], a_s0[AL], a_s1[AL];
    bool a_ok[AL];
    uint16_t* adst[AL];
    #pragma unroll
    for (int i = 0; i < AL; ++i) {
        const int c = tid + 256 * i, r = c / CPR, e = (c % CPR) * 8;
        const int m = p0 + r;
        const int key = m * stride * cdiv;
        a_ok[i] = m < r_end && key >= cu[0] && key < cu[n_seq];
        a_row[i] = a_ok[i] ? m : r_beg;
        const int sq = seq_of(cu, n_seq, a_row[i] * stride * cdiv);
        a_s0[i] = cu[sq] / cdiv;
        a_s1[i] = cu[sq + 1] / cdiv;
        a_t[i] = e / cin;
        a_ci[i] = e % cin;
        adst[i] = sA + r * C1_PITCH + e;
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
        wdst[i] = sW + r * C1_PITCH + e;
    }
    const r4d_u32x4 zero = {0u, 0u, 0u, 0u};
    auto loadA = [&](int i) -> r4d_u32x4 {
        if (!a_ok[i] || a_t[i] >= k) return zero;
        const int ir = a_row[i] * stride + a_t[i] * dil - pad;
        if (ir < a_s0[i] || ir >= a_s1[i]) return zero;
        return *(const r4d_u32x4*)(x + (size_t)ir * x_ld + a_ci[i]);
    };
    auto loadW = [&](int i, int kt) -> r4d_u32x4 {
        if (!w_ok[i] || kt * C1_BK + w_e[i] >= K) return zero;
        return *(const r4d_u32x4*)(w + w_off[i] + (size_t)kt * C1_BK);
    };

    const uint16_t* fa = sA + (wp * TP * 16 + (lane & 15)) * C1_PITCH + 4 * (lane >> 4);
    const uint16_t* fw = sW + (wc * TC * 16 + (lane & 15)) * C1_PITCH + 4 * (lane >> 4);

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

    const int nk = (K + C1_BK - 1) / C1_BK;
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
                a_ci[i] += C1_BK;
                while (a_ci[i] >= cin) { a_ci[i] -= cin; ++a_t[i]; }
                ra[i] = loadA(i);
            }
            #pragma unroll
            for (int i = 0; i < WL; ++i) rw[i] = loadW(i, kt + 1);
        }
        #pragma unroll
        for (int s = 0; s < C1_BK / 16; ++s) {
            v8bf af[TP], wf[TC];
            #pragma unroll
            for (int i = 0; i < TP; ++i) af[i] = fragP(fa + i * 16 * C1_PITCH + s * 16);
            #pragma unroll
            for (int j = 0; j < TC; ++j) wf[j] = fragP(fw + j * 16 * C1_PITCH + s * 16);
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
            const int row = p0 + (wp * TP + i) * 16 + (lane & 15);
            const int co = c0 + (wc * TC + j) * 16 + 8 * (lane >> 4);
            const int key = row * stride * cdiv;
            if (row >= r_end || co >= cout || key < cu[0] || key >= cu[n_seq]) continue;
            uint16_t* dst = y + (size_t)row * y_ld + co;
            float f[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float v = acc[j][i][e];
                if (co + e < cout) {
                    if (bias) v += bf2f(bias[co + e]);
                    if (res) v += bf2f(res[(size_t)row * res_ld + co + e]);
                    v = conv_act(v, act);
                }
                f[e] = v;
            }
            if (co + 8 <= cout && ((uintptr_t)dst & 15) == 0) {
                st8(dst, f);
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e)
                    if (co + e < cout) dst[e] = f32_to_bf16(f[e]);
            }
        }
}

// The direct form, for a channel count the tiled kernel does not take (a cin not a multiple of
// eight, or a handful of output channels -- a vocoder's last conv has one): a thread an output
// element, f32 over (tap, cin), the same tap-major weight.
__global__ __launch_bounds__(kT) void conv1d_direct_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ bias, const uint16_t* __restrict__ res,
    const int* __restrict__ cu, uint16_t* __restrict__ y, int n_seq, int r_beg, int r_end,
    int cin, int cout, int k, int dil, int pad, int stride, int cdiv, int x_ld, int y_ld,
    int res_ld, int act) {
    const int64_t t = (int64_t)blockIdx.x * kT + threadIdx.x;
    const int64_t total = (int64_t)(r_end - r_beg) * cout;
    if (t >= total) return;
    const int co = (int)(t % cout);
    const int row = r_beg + (int)(t / cout);
    const int key = row * stride * cdiv;
    if (key < cu[0] || key >= cu[n_seq]) return;
    const int sq = seq_of(cu, n_seq, key);
    const int s0 = cu[sq] / cdiv, s1 = cu[sq + 1] / cdiv;
    float acc = 0.0f;
    for (int kk = 0; kk < k; ++kk) {
        const int ir = row * stride + kk * dil - pad;
        if (ir < s0 || ir >= s1) continue;
        const uint16_t* xp = x + (size_t)ir * x_ld;
        const uint16_t* wp = w + ((size_t)co * k + kk) * cin;
        for (int ci = 0; ci < cin; ++ci) acc += bf2f(wp[ci]) * bf2f(xp[ci]);
    }
    if (bias) acc += bf2f(bias[co]);
    if (res) acc += bf2f(res[(size_t)row * res_ld + co]);
    acc = conv_act(acc, act);
    y[(size_t)row * y_ld + co] = f32_to_bf16(acc);
}

// ---------------------------------------------------------------------------- conv_t1d
// The transposed convolution of kernel `taps` s (two taps or one), stride s, padding P
// ((k - s) / 2, or 0 for the causal form) as s convolutions of `taps` taps, one a grid slice
// (blockIdx.z is the phase r): output row lo = q s + r - P of a sequence of L input rows reads
// x[q - t] for each tap t (PyTorch's tap r + t s). For a phase below P the q that land inside the
// sequence are 1..L, otherwise 0..L-1, so each phase has L output rows, one per input row: the M
// dimension is the input rows, as for conv1d. The weight is relayouted to [s][cout][taps][cin],
// which does not depend on P.
template <int TP, int TC>
__global__ __launch_bounds__(256) void conv_t1d_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ bias, const int* __restrict__ cu, uint16_t* __restrict__ y,
    int n_seq, int r_beg, int r_end, int cin, int cout, int s, int P, int taps, int x_ld,
    int y_ld) {
    constexpr int BP = 2 * TP * 16, BC = 4 * TC * 16;
    constexpr int CPR = C1_BK / 8;
    constexpr int AL = BP * CPR / 256, WL = BC * CPR / 256;
    static_assert(AL >= 1 && WL >= 1, "every thread stages whole chunks");
    __shared__ __attribute__((aligned(16))) uint16_t sA[BP * C1_PITCH];
    __shared__ __attribute__((aligned(16))) uint16_t sW[BC * C1_PITCH];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wp = wave / 4, wc = wave % 4;
    const int p0 = r_beg + blockIdx.x * BP, c0 = blockIdx.y * BC;
    const int ph = blockIdx.z, qoff = ph < P ? 1 : 0;
    const int K = taps * cin;
    const uint16_t* wph = w + (size_t)ph * cout * K;

    int a_q[AL], a_t[AL], a_ci[AL], a_s0[AL], a_len[AL];
    bool a_ok[AL];
    uint16_t* adst[AL];
    #pragma unroll
    for (int i = 0; i < AL; ++i) {
        const int c = tid + 256 * i, r = c / CPR, e = (c % CPR) * 8;
        const int m = p0 + r;
        a_ok[i] = m < r_end && m >= cu[0] && m < cu[n_seq];
        const int mm = a_ok[i] ? m : r_beg;
        const int sq = seq_of(cu, n_seq, mm);
        a_s0[i] = cu[sq];
        a_len[i] = cu[sq + 1] - cu[sq];
        a_q[i] = mm - cu[sq] + qoff;
        a_t[i] = e / cin;
        a_ci[i] = e % cin;
        adst[i] = sA + r * C1_PITCH + e;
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
        wdst[i] = sW + r * C1_PITCH + e;
    }
    const r4d_u32x4 zero = {0u, 0u, 0u, 0u};
    auto loadA = [&](int i) -> r4d_u32x4 {
        if (!a_ok[i] || a_t[i] >= taps) return zero;
        const int qi = a_q[i] - a_t[i];
        if (qi < 0 || qi >= a_len[i]) return zero;
        return *(const r4d_u32x4*)(x + (size_t)(a_s0[i] + qi) * x_ld + a_ci[i]);
    };
    auto loadW = [&](int i, int kt) -> r4d_u32x4 {
        if (!w_ok[i] || kt * C1_BK + w_e[i] >= K) return zero;
        return *(const r4d_u32x4*)(wph + w_off[i] + (size_t)kt * C1_BK);
    };

    const uint16_t* fa = sA + (wp * TP * 16 + (lane & 15)) * C1_PITCH + 4 * (lane >> 4);
    const uint16_t* fw = sW + (wc * TC * 16 + (lane & 15)) * C1_PITCH + 4 * (lane >> 4);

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

    const int nk = (K + C1_BK - 1) / C1_BK;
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
                a_ci[i] += C1_BK;
                while (a_ci[i] >= cin) { a_ci[i] -= cin; ++a_t[i]; }
                ra[i] = loadA(i);
            }
            #pragma unroll
            for (int i = 0; i < WL; ++i) rw[i] = loadW(i, kt + 1);
        }
        #pragma unroll
        for (int ss = 0; ss < C1_BK / 16; ++ss) {
            v8bf af[TP], wf[TC];
            #pragma unroll
            for (int i = 0; i < TP; ++i) af[i] = fragP(fa + i * 16 * C1_PITCH + ss * 16);
            #pragma unroll
            for (int j = 0; j < TC; ++j) wf[j] = fragP(fw + j * 16 * C1_PITCH + ss * 16);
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
            const int m = p0 + (wp * TP + i) * 16 + (lane & 15);
            const int co = c0 + (wc * TC + j) * 16 + 8 * (lane >> 4);
            if (m >= r_end || co >= cout || m < cu[0] || m >= cu[n_seq]) continue;
            const int sq = seq_of(cu, n_seq, m);
            const int q = m - cu[sq] + qoff;
            const int orow = cu[sq] * s + q * s + ph - P;
            uint16_t* dst = y + (size_t)orow * y_ld + co;
            float f[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) f[e] = acc[j][i][e] + (co + e < cout ? bf2f(bias[co + e]) : 0.f);
            if (co + 8 <= cout && ((uintptr_t)dst & 15) == 0) {
                st8(dst, f);
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e)
                    if (co + e < cout) dst[e] = f32_to_bf16(f[e]);
            }
        }
}


// ---------------------------------------------------------------------------- shims
inline int st_of(hipError_t e) { return e == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE); }
inline unsigned blocks_for(int64_t n) { return (unsigned)((n + kT - 1) / kT); }
inline bool is_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }
inline bool is_i32(const RadTensor* t) { return t && t->dtype == RAD_I32; }
inline bool is_f32(const RadTensor* t) { return t && t->dtype == RAD_F32; }

// conv1d's `act` as conv_act's code, -1 for a name it does not know. Absent is none.
inline int conv1d_act(const char* act) {
    if (!act || !std::strcmp(act, "none")) return 0;
    if (!std::strcmp(act, "tanh")) return 1;
    if (!std::strcmp(act, "clamp")) return 2;
    return -1;
}

}  // namespace

// The conv shims grid over the rows of the operand they were handed (the output's for conv1d, the
// input's for conv_t1d), which is the pass's own row count: cu_seqlens lives on the device, so its
// ends are not read here, and its sequences start at row 0 and cover those rows.
extern "C" int r4d_rad_conv1d(const RadArgs* a, RadStream s) {
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *cu = r4d_opt(a, 2);
    const RadTensor *res = r4d_opt(a, 3), *y = r4d_opt(a, 4), *b = r4d_opt(a, 5);
    if (!x || !w || !cu || !y) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(w) || (b && !is_bf16(b)) || !is_bf16(y) || (res && !is_bf16(res)) ||
        !is_i32(cu))
        return R4D_NO(RAD_E_DTYPE);
    const long long cin = r4d_geti_or(a, "cin", 0), cout = r4d_geti_or(a, "cout", 0);
    const long long k = r4d_geti_or(a, "k", 0), dil = r4d_geti_or(a, "dil", 1);
    const long long causal = r4d_geti_or(a, "causal", 0);
    /* Two strided forms: the causal one (its own left pad, `cu_div` bounds) and, with `pad`, a
     * zero-padded one over one sequence of all of x -- an audio encoder's downsample, or a
     * symmetric temporal kernel over the mel bins at a stride of one, which is what ref_conv1d's
     * own comment names and what Cohere Transcribe 2's boundary head asks for. The kernels below
     * read `row * stride + tap * dil - pad` and take any stride; only this did not. */
    const long long st = r4d_geti_or(a, "stride", 1), pp = r4d_geti_or(a, "pad", -1);
    const long long cd = r4d_geti_or(a, "cu_div", 1);
    const int act = conv1d_act(r4d_gets(a, "act"));
    if (act < 0) return R4D_NO(RAD_E_INVAL);
    const bool padded = pp >= 0;
    if (cin <= 0 || cout <= 0 || k <= 0 || (!causal && st <= 1 && (k & 1) == 0) || dil <= 0 ||
        causal < 0 || causal > 1 || st < 1 || (pp >= 0 && (causal || cd != 1)) ||
        (st > 1 && pp < 0 && (!causal || dil * (k - 1) + 1 < st)) || cd < 1)
        return R4D_NO(RAD_E_SHAPE);
    long long rx = 0, ry = 0, rr = 0;
    const long long xl = r4d_rows_pitch(x, cin, &rx), yl = r4d_rows_pitch(y, cout, &ry);
    const long long rl = res ? r4d_rows_pitch(res, cout, &rr) : 0;
    if (xl < 0 || yl < 0 || rl < 0) return R4D_NO(RAD_E_STRIDE);
    const long long n_seq = r4d_numel(cu) - 1;
    if (n_seq <= 0 || ry <= 0 || (!padded && rx < ry * st) || (res && rr < ry) ||
        r4d_numel(w) < cout * cin * k || (b && r4d_numel(b) < cout))
        return R4D_NO(RAD_E_SHAPE);
    /* The padded form's output rows are PyTorch's (rx and ry are rows, xl and yl pitches).
     *
     * Any number of segments, as ref serves: loadA clamps every tap to its own segment's bounds
     * -- ir outside [cu[sq], cu[sq + 1)) reads zero -- so a clip the audio processor cut into
     * two segments is one pass. A STRIDE is the exception, and only a stride: with more than one
     * segment a stride's output rows do not tile the input's, each segment's count rounding down
     * on its own. cu's values are not read here at all; it is a device operand and the kernel is
     * the only place they are known.
     *
     * An input shorter than the kernel's reach, which PyTorch refuses, gets libref's rows: the
     * formula's quotient rounds toward zero, so a reach past the padded input by less than a stride
     * is one row over zeros, and a longer one no row (refused above as ry <= 0). */
    if (padded && (ry != (rx + 2 * pp - dil * (k - 1) - 1) / st + 1 || (st > 1 && n_seq != 1)))
        return R4D_NO(RAD_E_SHAPE);
    const uint16_t* bp = b ? (const uint16_t*)b->data : nullptr;
    /* Both kernels read input row row * stride + tap * dil - pad: half the reach a side, all of
     * it on the left less the stride for the causal form, or the explicit `pad`. */
    const int pad = (int)(padded ? pp : (causal ? dil * (k - 1) + 1 - st : dil * (k - 1) / 2));
    const int cdiv = (int)(padded ? 1 : cd);
    const bool tiled = (cin % 8) == 0 && cout >= 16 && (xl % 8) == 0 &&
                       ((uintptr_t)x->data & 15) == 0 && ((uintptr_t)w->data & 15) == 0;
    const uint16_t* rp = res ? (const uint16_t*)res->data : nullptr;
    if (tiled) {
        // 128 rows a block; 128 output channels where there are that many, else 64.
        if (cout >= 128) {
            constexpr int TP = 4, TC = 2, BP = 128, BC = 128;
            hipLaunchKernelGGL((conv1d_igemm_kernel<TP, TC>),
                               dim3((unsigned)((ry + BP - 1) / BP), (unsigned)((cout + BC - 1) / BC)),
                               dim3(256), 0, (hipStream_t)s, (const uint16_t*)x->data,
                               (const uint16_t*)w->data, bp, rp,
                               (const int*)cu->data, (uint16_t*)y->data, (int)n_seq, 0, (int)ry,
                               (int)cin, (int)cout, (int)k, (int)dil, pad, (int)st, (int)cdiv,
                               (int)xl, (int)yl, (int)rl, act);
        } else {
            constexpr int TP = 4, TC = 1, BP = 128, BC = 64;
            hipLaunchKernelGGL((conv1d_igemm_kernel<TP, TC>),
                               dim3((unsigned)((ry + BP - 1) / BP), (unsigned)((cout + BC - 1) / BC)),
                               dim3(256), 0, (hipStream_t)s, (const uint16_t*)x->data,
                               (const uint16_t*)w->data, bp, rp,
                               (const int*)cu->data, (uint16_t*)y->data, (int)n_seq, 0, (int)ry,
                               (int)cin, (int)cout, (int)k, (int)dil, pad, (int)st, (int)cdiv,
                               (int)xl, (int)yl, (int)rl, act);
        }
    } else {
        hipLaunchKernelGGL(conv1d_direct_kernel, dim3(blocks_for(ry * cout)), dim3(kT), 0,
                           (hipStream_t)s, (const uint16_t*)x->data, (const uint16_t*)w->data,
                           bp, rp, (const int*)cu->data, (uint16_t*)y->data,
                           (int)n_seq, 0, (int)ry, (int)cin, (int)cout, (int)k, (int)dil, pad,
                           (int)st, (int)cdiv, (int)xl, (int)yl, (int)rl, act);
    }
    return st_of(hipGetLastError());
}

extern "C" int r4d_rad_conv_t1d(const RadArgs* a, RadStream s) {
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *b = r4d_opt(a, 2), *cu = r4d_opt(a, 3);
    const RadTensor *y = r4d_opt(a, 4);
    if (!x || !w || !b || !cu || !y) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(w) || !is_bf16(b) || !is_bf16(y) || !is_i32(cu))
        return R4D_NO(RAD_E_DTYPE);
    const long long cin = r4d_geti_or(a, "cin", 0), cout = r4d_geti_or(a, "cout", 0);
    const long long st = r4d_geti_or(a, "stride", 0);
    /* Kernel 2 stride (two taps) or stride (one); without `pad`, the symmetric (k - stride) / 2,
     * which needs k - stride even. */
    const long long kw = r4d_geti_or(a, "k", 2 * st), pad = r4d_geti_or(a, "pad", -1);
    const long long P = pad >= 0 ? pad : (kw - st) / 2;
    if (cin <= 0 || cout <= 0 || st <= 0 || (kw != st && kw != 2 * st) ||
        (pad < 0 && ((kw - st) & 1)) || P >= st || (cin % 8))
        return R4D_NO(RAD_E_SHAPE);
    const int taps = (int)(kw / st);
    long long rx = 0, ry = 0;
    const long long xl = r4d_rows_pitch(x, cin, &rx), yl = r4d_rows_pitch(y, cout, &ry);
    if (xl < 0 || yl < 0 || (xl % 8) || ((uintptr_t)x->data & 15) || ((uintptr_t)w->data & 15))
        return R4D_NO(RAD_E_STRIDE);
    const long long n_seq = r4d_numel(cu) - 1;
    if (n_seq <= 0 || rx <= 0 || ry < rx * st || r4d_numel(w) < cin * cout * kw ||
        r4d_numel(b) < cout)
        return R4D_NO(RAD_E_SHAPE);
    if (cout >= 128) {
        constexpr int TP = 4, TC = 2, BP = 128, BC = 128;
        hipLaunchKernelGGL((conv_t1d_kernel<TP, TC>),
                           dim3((unsigned)((rx + BP - 1) / BP), (unsigned)((cout + BC - 1) / BC),
                                (unsigned)st),
                           dim3(256), 0, (hipStream_t)s, (const uint16_t*)x->data,
                           (const uint16_t*)w->data, (const uint16_t*)b->data, (const int*)cu->data,
                           (uint16_t*)y->data, (int)n_seq, 0, (int)rx, (int)cin, (int)cout, (int)st,
                           (int)P, taps, (int)xl, (int)yl);
    } else {
        constexpr int TP = 4, TC = 1, BP = 128, BC = 64;
        hipLaunchKernelGGL((conv_t1d_kernel<TP, TC>),
                           dim3((unsigned)((rx + BP - 1) / BP), (unsigned)((cout + BC - 1) / BC),
                                (unsigned)st),
                           dim3(256), 0, (hipStream_t)s, (const uint16_t*)x->data,
                           (const uint16_t*)w->data, (const uint16_t*)b->data, (const int*)cu->data,
                           (uint16_t*)y->data, (int)n_seq, 0, (int)rx, (int)cin, (int)cout, (int)st,
                           (int)P, taps, (int)xl, (int)yl);
    }
    return st_of(hipGetLastError());
}
