// Halo -- the audio generator's ops (docs/OPS.md, "Audio generation"): a vocoder's 1-D
// convolutions and snake activation, the guided top-k sampler a frame's codes are drawn with, a
// frame's residual-code embedding and conditioning row, and the window ops of a denoiser that
// runs over overlapping runs of frames.
//
// Each kernel rounds where its libref function does (libref/ref_audio.cpp). Only reduction order
// differs (a WMMA tile here, a sequential sum there), so a sum can land one bf16 step apart.
//
// Sequenced operands follow every sequenced op here: `cu_seqlens` holds row indices of the
// operands themselves, and each sequence is padded on its own.
#include "halo.h"
#include "halo_args.h"
#include "halo_common.h"
#include "halo_f32_tile.h"
#include "halo_gdn_wmma.h"
#include "rad_philox.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace {
// gfx1151: bf16 -> f32 as a shift (every bf16 is a float). libr4d's r4d_gdn_wmma.h carried this
// name; libhalo's halo_gdn_wmma.h is the RDNA3.5 fragment layer and does not, and the other
// libhalo units define it locally the same way.
__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }


constexpr int kT = 256;

__global__ void encoder_rope(float* x, const int* positions, int heads, int pitch,
                            float theta, float scale) {
    const int r = blockIdx.x;
    for (int k = threadIdx.x; k < heads * 32; k += 256) {
        const int h = k / 32, j = k % 32;
        float* row = x + (size_t)r * pitch + h * 64;
        const float angle = positions[r] / scale / powf(theta, (2.0f * j) / 64.0f);
        float sn, cs;
        sincosf(angle, &sn, &cs);
        const float a = row[j], b = row[j + 32];
        row[j] = a * cs - b * sn; row[j + 32] = a * sn + b * cs;
    }
}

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
// An implicit GEMM, halo_gen.hip's conv_igemm_kernel cut to one dimension: y[row][cout] = sum
// over (tap, cin) of x[row * stride + tap * dil - pad][cin] * w[cout][tap][cin], the weight stored
// tap-major (halo_layout.cpp relayouts PyTorch's [cout][cin][k] at load), so a 64-wide K tile is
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

// The tiled form on WMMA, for cin a multiple of 8 and 16 output channels or more:
// halo_gemm_bf16_nt_tiled's block (eight waves, a (BM/2) x (BN/4) patch a wave, a 64-wide K tile
// staged through LDS, the next tile's loads in flight under the current WMMA) with its A gathered.
// K is the (tap, cin) pairs, cin innermost, so a 16-byte chunk of a K tile is eight channels of
// one tap of one input row: chunk (m, kk) reads x[m * stride + (kk / cin) * dil - pad][kk % cin],
// zero outside m's sequence and past K (a K that is not whole tiles, 7 x 96). Every load is issued
// at an address clamped into x and the zero selected after it, as Conv1dRows does. Rows past the
// last output row or channels past cout re-read a valid one and are never stored. Its sums differ
// from the direct form's in order only (fp32 WMMA products, one bf16 rounding at the end).
// `res` may be `y` itself: each element is read by the lane that stores it, before the store.
template <int TM, int TN>
__global__ __launch_bounds__(256) void conv1d_wmma_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ bias, const uint16_t* res, const int* __restrict__ cu,
    uint16_t* y, int n_seq, int rows, int x_rows, int cin, int cout, int k, int dil, int pad,
    int stride, int cdiv, int x_ld, int y_ld, int res_ld, int act) {
    constexpr int BM = 2 * TM * 16, BN = 4 * TN * 16;
    constexpr int CPR = C1_BK / 8;                      // 16-byte chunks a staged row
    constexpr int AL = BM * CPR / 256, WL = BN * CPR / 256;
    static_assert(AL >= 1 && WL >= 1 && BM * CPR % 256 == 0 && BN * CPR % 256 == 0,
                  "a tile is whole 16-byte chunks for every thread");
    __shared__ __attribute__((aligned(16))) unsigned short sA[BM * C1_PITCH];
    __shared__ __attribute__((aligned(16))) unsigned short sW[BN * C1_PITCH];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave / 4, wn = wave % 4;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int K = k * cin;

    // A chunk keeps its output row for the whole K walk: its sequence bounds and first input row
    // are found once.
    int abase[AL], as0[AL], as1[AL], ae[AL];
    unsigned short* adst[AL];
#pragma unroll
    for (int i = 0; i < AL; ++i) {
        const int c = tid + 256 * i, r = c / CPR, e = (c % CPR) * 8;
        const int m = m0 + r, mc = m < rows ? m : rows - 1;
        const int key = mc * stride * cdiv;
        const bool in_batch = m < rows && key >= cu[0] && key < cu[n_seq];
        const int sq = in_batch ? seq_of(cu, n_seq, key) : 0;
        as0[i] = cu[sq] / cdiv;
        as1[i] = in_batch ? cu[sq + 1] / cdiv : as0[i];   // a row outside the batch reads zeros
        abase[i] = mc * stride - pad;
        ae[i] = e;
        adst[i] = sA + r * C1_PITCH + e;
    }
    unsigned woff[WL];
    int we[WL];
    unsigned short* wdst[WL];
#pragma unroll
    for (int i = 0; i < WL; ++i) {
        const int c = tid + 256 * i, r = c / CPR, e = (c % CPR) * 8;
        const int gr = n0 + r < cout ? n0 + r : cout - 1;
        woff[i] = (unsigned)gr * (unsigned)K + (unsigned)e;
        we[i] = e;
        wdst[i] = sW + r * C1_PITCH + e;
    }
    const halo_u32x4 zero = { 0u, 0u, 0u, 0u };
    auto load_a = [&](int i, int k0) -> halo_u32x4 {
        const int kk = k0 + ae[i];
        const int kc = kk < K ? kk : K - 8;
        const int t = kc / cin, ci = kc - t * cin;
        const int ir = abase[i] + t * dil;
        const int irc = ir < 0 ? 0 : (ir >= x_rows ? x_rows - 1 : ir);
        const halo_u32x4 v = *(const halo_u32x4*)(x + (size_t)irc * x_ld + ci);
        return kk < K && ir >= as0[i] && ir < as1[i] ? v : zero;
    };
    auto load_w = [&](int i, int k0) -> halo_u32x4 {
        const int kk = k0 + we[i];
        const halo_u32x4 v = *(const halo_u32x4*)(w + woff[i] + (kk < K ? k0 : K - 8 - we[i]));
        return kk < K ? v : zero;
    };

    const unsigned short* fa = sA + (wm * TM * 16 + (lane & 15)) * C1_PITCH;
    const unsigned short* fw = sW + (wn * TN * 16 + (lane & 15)) * C1_PITCH;
    v8f acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = (v8f)(0.f);

    halo_u32x4 ra[AL], rw[WL];
#pragma unroll
    for (int i = 0; i < AL; ++i) ra[i] = load_a(i, 0);
#pragma unroll
    for (int i = 0; i < WL; ++i) rw[i] = load_w(i, 0);
    const int nk = (K + C1_BK - 1) / C1_BK;
    for (int kt = 0; kt < nk; ++kt) {
        __syncthreads();                                // the previous tile's fragments are read
#pragma unroll
        for (int i = 0; i < AL; ++i) *(halo_u32x4*)adst[i] = ra[i];
#pragma unroll
        for (int i = 0; i < WL; ++i) *(halo_u32x4*)wdst[i] = rw[i];
        __syncthreads();
        if (kt + 1 < nk) {
            const int k1 = (kt + 1) * C1_BK;
#pragma unroll
            for (int i = 0; i < AL; ++i) ra[i] = load_a(i, k1);
#pragma unroll
            for (int i = 0; i < WL; ++i) rw[i] = load_w(i, k1);
        }
#pragma unroll
        for (int s = 0; s < C1_BK / 16; ++s) {
            v16bf af[TM], bf[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) af[i] = fragP(fa + i * 16 * C1_PITCH + s * 16);
#pragma unroll
            for (int j = 0; j < TN; ++j) bf[j] = fragP(fw + j * 16 * C1_PITCH + s * 16);
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = mma(af[i], bf[j], acc[i][j]);
            __builtin_amdgcn_sched_group_barrier(0x100, TM + TN, 0);    /* DS reads */
            __builtin_amdgcn_sched_group_barrier(0x008, TM * TN, 0);    /* WMMA */
        }
    }

    // Lane l holds column (l & 15) of a tile and rows accRow(l, e).
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + (wn * TN + j) * 16 + (lane & 15);
            const int mb = m0 + (wm * TM + i) * 16;
            if (n >= cout) continue;
            const float bv = bias ? bf2f(bias[n]) : 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = mb + accRow(lane, e);
                const int key = m * stride * cdiv;
                if (m >= rows || key < cu[0] || key >= cu[n_seq]) continue;
                float v = acc[i][j][e] + bv;
                if (res) v += bf2f(res[(size_t)m * res_ld + n]);
                y[(size_t)m * y_ld + n] = f32_to_bf16(conv_act(v, act));
            }
        }
}

// ---------------------------------------------------------------------------- conv_t1d
// The transposed convolution of kernel `taps` s (two taps or one), stride s, padding P
// ((k - s) / 2, or 0 for the causal form) as s convolutions of `taps` taps, one a grid slice
// (blockIdx.z is the phase r): output row lo = q s + r - P of a sequence of L input rows reads
// x[q - t] for each tap t (PyTorch's tap r + t s). For a phase below P the q that land inside the
// sequence are 1..L, otherwise 0..L-1, so each phase has L output rows, one per input row: the M
// dimension is the input rows, as for conv1d. The weight is relayouted to [s][cout][taps][cin],
// which does not depend on P.


// ---------------------------------------------------------------------------- shims
inline int st_of(hipError_t e) { return e == hipSuccess ? RAD_OK : HALO_NO(RAD_E_DEVICE); }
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
extern "C" int halo_rad_conv1d(const RadArgs* a, RadStream s) {
    const RadTensor *x = halo_opt(a, 0), *w = halo_opt(a, 1), *cu = halo_opt(a, 2);
    const RadTensor *res = halo_opt(a, 3), *y = halo_opt(a, 4), *b = halo_opt(a, 5);
    if (!x || !w || !cu || !y) return HALO_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(w) || (b && !is_bf16(b)) || !is_bf16(y) || (res && !is_bf16(res)) ||
        !is_i32(cu))
        return HALO_NO(RAD_E_DTYPE);
    const long long cin = halo_geti_or(a, "cin", 0), cout = halo_geti_or(a, "cout", 0);
    const long long k = halo_geti_or(a, "k", 0), dil = halo_geti_or(a, "dil", 1);
    const long long causal = halo_geti_or(a, "causal", 0);
    /* Two strided forms: the causal one (its own left pad, `cu_div` bounds) and, with `pad`, a
     * zero-padded one over one sequence of all of x (an audio encoder's downsample). */
    const long long st = halo_geti_or(a, "stride", 1), pp = halo_geti_or(a, "pad", -1);
    const long long cd = halo_geti_or(a, "cu_div", 1);
    const int act = conv1d_act(halo_gets(a, "act"));
    if (act < 0) return HALO_NO(RAD_E_INVAL);
    const bool padded = pp >= 0 && st > 1;
    if (cin <= 0 || cout <= 0 || k <= 0 || (!causal && st <= 1 && (k & 1) == 0) || dil <= 0 ||
        causal < 0 || causal > 1 || st < 1 || (pp >= 0 && (st <= 1 || causal || cd != 1)) ||
        (st > 1 && pp < 0 && (!causal || dil * (k - 1) + 1 < st)) || cd < 1)
        return HALO_NO(RAD_E_SHAPE);
    long long rx = 0, ry = 0, rr = 0;
    const long long xl = halo_rows_pitch(x, cin, &rx), yl = halo_rows_pitch(y, cout, &ry);
    const long long rl = res ? halo_rows_pitch(res, cout, &rr) : 0;
    if (xl < 0 || yl < 0 || rl < 0) return HALO_NO(RAD_E_STRIDE);
    const long long n_seq = halo_numel(cu) - 1;
    if (n_seq <= 0 || ry <= 0 || (!padded && rx < ry * st) || (res && rr < ry) ||
        halo_numel(w) < cout * cin * k || (b && halo_numel(b) < cout))
        return HALO_NO(RAD_E_SHAPE);
    /* The padded form's output rows are PyTorch's (rx and ry are rows, xl and yl pitches); libref
     * checks that the sequence covers x. */
    if (padded) {
        if (n_seq != 1 || rx + 2 * pp < dil * (k - 1) + 1 ||
            ry != (rx + 2 * pp - dil * (k - 1) - 1) / st + 1)
            return HALO_NO(RAD_E_SHAPE);
    }
    const uint16_t* bp = b ? (const uint16_t*)b->data : nullptr;
    /* Both kernels read input row row * stride + tap * dil - pad: half the reach a side, all of
     * it on the left less the stride for the causal form, or the explicit `pad`. */
    const int pad = (int)(padded ? pp : (causal ? dil * (k - 1) + 1 - st : dil * (k - 1) / 2));
    const int cdiv = (int)(padded ? 1 : cd);
    const uint16_t* rp = res ? (const uint16_t*)res->data : nullptr;
    /* The WMMA form (conv1d_wmma_kernel) wherever its 16-byte chunks are aligned whole channel
     * runs: cin and x's pitch multiples of 8, x 16-byte aligned, 16 output channels or more. The
     * direct kernel takes the rest (a vocoder's last convolution, one channel out); it was the whole
     * convolution on gfx1151 before, at ~30 GFLOP/s, 134 ms for one of Breeze-TTS-2's 512-row
     * 768-channel k7 layers. */
    const long long x_rows = rx;
    const bool tiled = cin % 8 == 0 && xl % 8 == 0 && cout >= 16 && x_rows > 0 &&
                       halo_aligned(x->data, 16) && halo_aligned(w->data, 16) &&
                       cout * cin * k < (1ll << 32);
    if (tiled) {
        const long long g = ((cout + 127) / 128) * ((ry + 127) / 128);
        const bool big = g >= 32;            /* halo_gemm_bf16_nt_tiled_arm's rule */
        const int bm = big ? 128 : 64, bn = big ? 128 : 64;
        const dim3 grid((unsigned)((cout + bn - 1) / bn), (unsigned)((ry + bm - 1) / bm));
#define C1_LAUNCH(TM, TN)                                                                          \
        hipLaunchKernelGGL((conv1d_wmma_kernel<TM, TN>), grid, dim3(256), 0, (hipStream_t)s,       \
                           (const uint16_t*)x->data, (const uint16_t*)w->data, bp, rp,             \
                           (const int*)cu->data, (uint16_t*)y->data, (int)n_seq, (int)ry,          \
                           (int)x_rows, (int)cin, (int)cout, (int)k, (int)dil, pad, (int)st,       \
                           cdiv, (int)xl, (int)yl, (int)rl, act)
        if (big) C1_LAUNCH(4, 2); else C1_LAUNCH(2, 1);
#undef C1_LAUNCH
        return st_of(hipGetLastError());
    }
    hipLaunchKernelGGL(conv1d_direct_kernel, dim3(blocks_for(ry * cout)), dim3(kT), 0,
                       (hipStream_t)s, (const uint16_t*)x->data, (const uint16_t*)w->data,
                       bp, rp, (const int*)cu->data, (uint16_t*)y->data,
                       (int)n_seq, 0, (int)ry, (int)cin, (int)cout, (int)k, (int)dil, pad,
                       (int)st, (int)cdiv, (int)xl, (int)yl, (int)rl, act);
    return st_of(hipGetLastError());
}


/* The f32 rows. The weight is the _f32 layout hooks' (tap-major for conv1d, phase-major with
 * ceil(k / stride) taps for conv_t1d). The column tile is the narrowest of 128, 64 and 32 that
 * covers cout in as few workgroups; fewer than 16 channels take the direct conv1d kernel. */

extern "C" int halo_rad_encoder_rope(const RadArgs* a, RadStream s) {
    const auto *x = halo_opt(a, 0), *p = halo_opt(a, 1);
    if (!x || !p || !is_f32(x) || !is_i32(p)) return HALO_NO(RAD_E_DTYPE);
    const long long nh = halo_geti_or(a, "n_head", 0), nk = halo_geti_or(a, "n_head_kv", 0);
    const char* mode = halo_gets(a, "mode");
    if (halo_geti_or(a, "head_dim", 0) != 64 || halo_geti_or(a, "rotary_dim", 64) != 64 ||
        nh < 1 || nh > 64 || nk != nh || !mode || std::strcmp(mode, "neox") || p->rank != 1 ||
        halo_gets(a, "sections") || halo_getf(a, "yarn_factor", 0) != 0 ||
        halo_getf(a, "llama3_factor", 0) != 0) return HALO_NO(RAD_E_UNSUPPORTED);
    long long rx = 0;
    const auto xp = halo_rows_pitch(x, 3 * nh * 64, &rx), rows = halo_numel(p);
    if (xp < 0 || !halo_contig(p)) return HALO_NO(RAD_E_STRIDE);
    const float theta = halo_getf(a, "theta", 10000), scale = halo_getf(a, "scale", 1);
    if (rows < 1 || rows > 65535 || rx < rows || xp > 0x7fffffffll || !(theta > 0) || !(scale > 0))
        return HALO_NO(RAD_E_SHAPE);
    hipLaunchKernelGGL(encoder_rope, dim3((unsigned)rows), dim3(kT), 0, (hipStream_t)s,
        (float*)x->data, (const int*)p->data, (int)(nh + nk), (int)xp, theta, scale);
    return st_of(hipGetLastError());
}
