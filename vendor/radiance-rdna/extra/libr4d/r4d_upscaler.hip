// R4D -- a video latent upscaler's ops (docs/OPS.md, "The latent upscaler"): MiniMax-H3's 3D-conv
// latent resizer, a stack of 3x3x3 convolutions over 512-channel voxel rows with group norms,
// depthwise temporal convolutions and one spatial resize between two resolutions, plus the patch
// fold back to the latent's own rows and the re-noising of a clean latent.
//
// Activations are voxel rows: row (t, y, x) row-major over (frames, rows, columns), channels
// innermost. A request's volume is a device operand (`geom`, i32), never a parameter, so every
// kernel reads it on the device; one the operands cannot hold writes nothing, and rows past what
// the volume and the output hold are left alone.
//
// Each kernel rounds where its libref function does (libref/ref_video.cpp), under the library's
// -ffp-contract=off: the convolutions accumulate in f32 in their own order and round once (twice
// with the residual), the group norm's statistics are f32 merges in a fixed order, and the resize,
// the fold and the re-noise are the reference's arithmetic in its order (the noise through the
// device's log, sin and cos).
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_emit.h"
#include "r4d_common.h"
#include "r4d_gdn_wmma.h"
#include "rad_philox.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int kT = 256;

// The volume a request runs at: (T, H, W) and its row count, or false for a geometry the operands
// cannot hold (`rows` rows of the input).
__device__ __forceinline__ bool volume_of(const int* geom, long long rows, int* T, int* H, int* W,
                                          long long* vol) {
    *T = geom[0];
    *H = geom[1];
    *W = geom[2];
    if (*T <= 0 || *H <= 0 || *W <= 0) return false;
    *vol = (long long)*T * *H * *W;
    return *vol <= rows;
}

// An implicit GEMM over voxel rows: y[voxel][cout] = sum over (tap, cin) of x[voxel's tap
// neighbour][cin] * w[cout][tap][cin], the weight stored tap-major (r4d_layout.cpp relayouts
// PyTorch's [cout][cin][3][3][3] at load), so K = 27 cin runs over taps then channels and a 64-wide
// K tile of a voxel is eight 16-byte reads of one neighbour row. No im2col buffer.
//
// The block is gemm_nt_bias's large-grid tile (vit_gemm_wa_kernel, r4d_vit_bf16.hip): 128 output
// channels x 128 voxels, eight waves as 4 (weight) x 2 (voxels), a wave 2 x 4 WMMA tiles. The
// weight is the WMMA's A operand, read from global straight into registers; the voxels are its B
// operand, staged through LDS (double-buffered, one barrier a tile) and read by the four waves that
// share their rows. Staging both operands through LDS would take all of gfx1201's LDS bandwidth
// (64 bytes a clock per CU) at one WMMA every 16 clocks per SIMD; this costs 256 bytes of fragment
// reads and 64 of stores per WMMA, the weight's bytes coming through the vector cache. A lane's
// accumulator is eight consecutive output channels of one voxel, so the bias, the residual and the
// store are 16-byte accesses.
//
// K is relabelled inside a staged tile as gemm_nt_bias does (lane half h, k step s and element e
// hold k = 32h + 8s + e of the tile, in both operands), so a lane's weight fragments for a tile are
// one 64-byte run of its row and its voxel fragment one 16-byte LDS read; the summation order is
// that permutation's.
//
// The gather reads x as a raw buffer, whose reads at or past its size return zeros, so a neighbour
// outside the volume is the offset kOob and is staged with no select. A thread stages one 16-byte
// chunk column of four voxel rows, so it decomposes its four voxels into (t, y, x) once. With cin a
// multiple of 64 (C64) a K tile lies inside one tap: the four neighbours' byte offsets are
// recomputed only when the tap changes, every cin / 64 tiles, from a block-uniform (dt, dy, dx),
// and the tile's channel offset rides in the load's scalar offset. Otherwise (the 24-channel input)
// each chunk's tap follows its own K, every tile. The weight is a raw buffer too, the tile's K in
// the load's scalar offset and a chunk's in its immediate (the 24-channel input reads it through a
// guarded load instead, its last tile running past K), so neither operand's addresses cost vector
// arithmetic per tile.
//
// `tpad` pads the frames other than with zeros (LTX-2's VAE): 1 replicate, the frame clamped into
// the volume; 2 causal, output frame t's tap dt reading frame max(t + dt - 1 - tpre, 0), so the
// output has tpre more frames than the input. A neighbour's frame is resolved when its offset is,
// once a tap.
//
// Measured on the R9700 at 300 W, warm, against gemm_nt_bias at bf16 at the same M, N and K = 27
// cin: 512 -> 512 at 84 x 48 x 37 148 TFLOP/s (the GEMM 146), at 42 x 24 x 37 149 (145). A
// select-and-pointer form of the gather runs 136 and 134: its loop issues twice the GEMM's vector
// instructions. The weight through global loads at a uniform base is 0.2-1% slower;
// raster groups of 4 or 16 bands are within noise of 8. 512 -> 24 (the output convolution) runs at
// 30 with 13/16 of its 128-wide channel tile idle, a few milliseconds of a whole upscale.
constexpr uint32_t kCTW = 2, kCTA = 4, kCWW = 4, kCWA = 2;
constexpr uint32_t kCBN = kCWW * kCTW * 16, kCBM = kCWA * kCTA * 16;   // channels x voxels
constexpr uint32_t kCThreads = kCWW * kCWA * 32;
constexpr uint32_t kCFK = 64;                                          // K a staged tile
constexpr uint32_t kCPB = kCFK * 2 + 16;                               // LDS row pitch, bytes
constexpr uint32_t kCCPR = kCFK * 2 / 16;                              // 16-byte chunks a row
constexpr uint32_t kCRS = kCThreads / kCCPR;                           // rows one staging pass
constexpr uint32_t kCSPT = kCBM / kCRS;                                // rows a thread stages
constexpr uint32_t kCWC = kCFK / 16;                                   // a lane's weight chunks
constexpr uint32_t kCGroup = 8;                                        // voxel bands a raster group
constexpr int kTaps = 27;
static_assert(kCBM % kCRS == 0, "whole rows a thread");
constexpr uint32_t kOob = 0xFFFF0000u;   // past every x the shim accepts, after any added offset
// gfx12's raw-buffer descriptor word 3 (composable_kernel's for gfx11 and gfx12): offsets checked
// against the size, reads out of range returning zero.
constexpr int kBufWord3 = 0x31004000;

template <bool RES>
__device__ __forceinline__ unsigned short conv_finish(float acc, float bv, unsigned short r) {
    unsigned short t = f32_to_bf16(acc + bv);
    if constexpr (RES) t = f32_to_bf16(bf2f(r) + bf2f(t));
    return t;
}

/* Floor division by b > 0 of a possibly negative a. */
__device__ __forceinline__ int idiv_dev(int a, int b) {
    return a >= 0 ? a / b : -((-a + b - 1) / b);
}

/* `vec` (host-checked): y, res and the bias take 16-byte accesses at every eight-column boundary.
 * `xrows` bounds the volume the device geometry may name, `xbytes` is x's extent (at most kOob)
 * and `Mcap` bounds the rows written; `tpad` and `tpre` as above.
 *
 * `GEN`, for any stride, `causal`, `down` or reflect (the encoder's forms): a staged voxel is one
 * of the (T2, H2, W2) output, its base source coordinate the stride less the pad, and with `refl`
 * a tap is mirrored into the volume (torch's reflect, the volume checked by the launcher). */
template <bool C64, bool RES, bool BF32, bool GEN>
__global__ __launch_bounds__(kCThreads) R4D_WAVES(6) void conv3d_kernel(
    const unsigned short* __restrict__ X, const unsigned short* __restrict__ Wt,
    const void* __restrict__ bias, const unsigned short* R, unsigned short* C,
    const int* __restrict__ geom, unsigned ldx, unsigned ldr, unsigned ldc, int Mcap, int xrows,
    unsigned xbytes, int cin, int N, unsigned vec, int st, int sp, int ft, int bk, int pt,
    int pb, int pl, int pr, int refl, int tpad, int tpre) {
    typedef r4d_u32x4 U4;
    __shared__ __attribute__((aligned(16))) unsigned char s_a[2][kCBM * kCPB];

    int gT, gH, gW;
    long long vol;
    if (!volume_of(geom, xrows, &gT, &gH, &gW, &vol)) return;
    const int HW = gH * gW;
    int H2 = gH, W2 = gW;
    long long Mv64 = vol + (long long)tpre * HW;
    if constexpr (GEN) {
        const int T2 = idiv_dev(gT + ft + bk - 3, st) + 1;
        H2 = idiv_dev(gH + pt + pb - 3, sp) + 1;
        W2 = idiv_dev(gW + pl + pr - 3, sp) + 1;
        if (T2 <= 0 || H2 <= 0 || W2 <= 0) return;
        Mv64 = (long long)T2 * H2 * W2;
    }
    const int OHW = H2 * W2;
    const int Mv = Mv64 < (long long)Mcap ? (int)Mv64 : Mcap;

    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t ww = wave % kCWW, wa = wave / kCWW;

    // Grouped raster, as gemm_nt_bias's: kCGroup voxel bands sweep the channels together, so the
    // bands' shared halo rows and a channel slice's weight stay in L2 between them.
    uint32_t bm = blockIdx.x, bn = blockIdx.y;
    if (gridDim.x > kCGroup) {
        const uint32_t per = kCGroup * gridDim.y;
        const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
        const uint32_t first = (lin / per) * kCGroup, r = lin % per;
        const uint32_t gm = min(gridDim.x - first, kCGroup);
        bm = first + r % gm;
        bn = r / gm;
    }
    const uint32_t m0 = bm * kCBM, n0 = bn * kCBN;
    if (m0 >= (uint32_t)Mv) return;

    // This thread's staged rows and their voxels; a row past the volume sits outside every frame.
    // The voxel's row, or with GEN its base source coordinate.
    const uint32_t ch = tid % kCCPR;
    int vm[kCSPT], vt[kCSPT], vy[kCSPT], vx[kCSPT];
    uint32_t adst[kCSPT];
#pragma unroll
    for (uint32_t i = 0; i < kCSPT; ++i) {
        const uint32_t r = tid / kCCPR + kCRS * i;
        const int m = (int)(m0 + r);
        adst[i] = r * kCPB + ch * 16u;
        if constexpr (GEN) {
            vm[i] = -4;   // frame: fails every tap's bounds
            vt[i] = 0;    // row
            vy[i] = 0;    // column
            if (m < Mv) {
                const int t = m / OHW, rem = m - t * OHW, yy = rem / W2;
                vm[i] = t * st - ft;
                vt[i] = yy * sp - pt;
                vy[i] = (rem - yy * W2) * sp - pl;
            }
        } else {
            vm[i] = m;
            vt[i] = -4;
            vy[i] = 0;
            vx[i] = 0;
            if (m < Mv) {
                vt[i] = m / HW;
                const int rem = m - vt[i] * HW;
                vy[i] = rem / gW;
                vx[i] = rem - vy[i] * gW;
            }
        }
    }
    // The four neighbours' byte offsets at a tap, kOob outside the volume; with C64 they include
    // the thread's chunk column.
    const __amdgpu_buffer_rsrc_t xr =
        __builtin_amdgcn_make_buffer_rsrc(const_cast<unsigned short*>(X), 0, (int)xbytes, kBufWord3);
    uint32_t off[kCSPT];
    auto at_tap = [&](int tap) {
        if constexpr (GEN) {
            const int dt = tap / 9, dy = (tap / 3) % 3, dx = tap % 3;   // the base has the pads
#pragma unroll
            for (uint32_t i = 0; i < kCSPT; ++i) {
                int tz = vm[i] + dt;
                int sy = vt[i] + dy, sx = vy[i] + dx;
                if (tpad) tz = min(max(tz, 0), gT - 1);
                if (refl) {   // a mirror with no repeated edge
                    if (sy < 0) sy = -sy; else if (sy >= gH) sy = 2 * gH - 2 - sy;
                    if (sx < 0) sx = -sx; else if (sx >= gW) sx = 2 * gW - 2 - sx;
                }
                const bool ok = tap < kTaps && (unsigned)tz < (unsigned)gT &&
                                (unsigned)sy < (unsigned)gH && (unsigned)sx < (unsigned)gW;
                off[i] = ok
                    ? (uint32_t)(((long long)tz * gH + sy) * gW + sx) * ldx * 2u +
                          (C64 ? ch * 16u : 0u)
                    : kOob;
            }
        } else {
            const int dt = tap / 9 - 1, dy = (tap / 3) % 3 - 1, dx = tap % 3 - 1;
            const int delta = dt * HW + dy * gW + dx;
#pragma unroll
            for (uint32_t i = 0; i < kCSPT; ++i) {
                int ft = vt[i] + dt;
                if (tpad == 1) ft = min(max(ft, 0), gT - 1);
                else if (tpad == 2) ft = max(ft - 1 - tpre, 0);
                const bool ok = tap < kTaps && vt[i] >= 0 && (unsigned)ft < (unsigned)gT &&
                                (unsigned)(vy[i] + dy) < (unsigned)gH &&
                                (unsigned)(vx[i] + dx) < (unsigned)gW;
                const int src = tpad ? (ft * gH + vy[i] + dy) * gW + vx[i] + dx : vm[i] + delta;
                off[i] = ok ? (uint32_t)src * ldx * 2u + (C64 ? ch * 16u : 0u) : kOob;
            }
        }
    };

    // Weight: lane row (l & 15) of each tile, elements [32h, 32h + 32) of the staged tile, as byte
    // offsets to which a tile adds its K. Rows past N re-read row N-1; nothing past N is stored.
    const uint32_t K = (uint32_t)kTaps * (uint32_t)cin;
    const __amdgpu_buffer_rsrc_t wr = __builtin_amdgcn_make_buffer_rsrc(
        const_cast<unsigned short*>(Wt), 0, (int)((uint32_t)N * K * 2u), kBufWord3);
    uint32_t woff[kCTW];
#pragma unroll
    for (uint32_t i = 0; i < kCTW; ++i)
        woff[i] = min(n0 + (ww * kCTW + i) * 16u + (lane & 15u), (uint32_t)N - 1u) * K * 2u +
                  (lane >> 4) * kCFK;
    const uint32_t frow = (wa * kCTA * 16u + (lane & 15u)) * kCPB + (lane >> 4) * kCFK;

    v8f acc[kCTW][kCTA];
#pragma unroll
    for (uint32_t i = 0; i < kCTW; ++i)
#pragma unroll
        for (uint32_t j = 0; j < kCTA; ++j) acc[i][j] = (v8f)(0.f);

    auto mma_tile = [&](const unsigned char* sa, const U4 (&cur)[kCTW][kCWC]) {
#pragma unroll
        for (uint32_t s = 0; s < kCWC; ++s) {
            v8bf bfr_[kCTA];
#pragma unroll
            for (uint32_t j = 0; j < kCTA; ++j)
                bfr_[j] = __builtin_bit_cast(v8bf, *(const U4*)(sa + frow + j * 16u * kCPB + s * 16u));
#pragma unroll
            for (uint32_t i = 0; i < kCTW; ++i) {
                const v8bf af = __builtin_bit_cast(v8bf, cur[i][s]);
#pragma unroll
                for (uint32_t j = 0; j < kCTA; ++j) acc[i][j] = mma(af, bfr_[j], acc[i][j]);
            }
        }
    };

    // The K walk: C64 counts a tap's channel tiles (uniform); otherwise each thread follows its
    // chunk's (tap, channel) and the last tile may run past K, its weight chunks zeroed there.
    const uint32_t nk = (K + kCFK - 1u) / kCFK;
    const uint32_t ctiles = (uint32_t)cin / kCFK;
    int tap = 0;
    uint32_t cc = 0, ci = 0;
    if constexpr (C64) {
        at_tap(0);
    } else {
        tap = (int)(ch * 8u / (uint32_t)cin);
        ci = ch * 8u - (uint32_t)tap * (uint32_t)cin;
        at_tap(tap);
    }
    auto advance = [&]() {
        if constexpr (C64) {
            if (++cc == ctiles) {
                cc = 0;
                at_tap(++tap);
            }
        } else {
            ci += kCFK;
            while (ci >= (uint32_t)cin) { ci -= (uint32_t)cin; ++tap; }
            at_tap(tap);
        }
    };

    U4 pa[kCSPT], w0[kCTW][kCWC], w1[kCTW][kCWC];
    const U4 zero = (U4)(0u);
    /* Every load is issued unconditionally (the last tile's prefetch re-reads the last tile), so
     * the loop's waits count exactly. */
    auto load = [&](uint32_t k0, U4 (&w)[kCTW][kCWC]) {
#pragma unroll
        for (uint32_t i = 0; i < kCSPT; ++i) {
            if constexpr (C64)
                pa[i] = __builtin_amdgcn_raw_buffer_load_b128(xr, (int)off[i], (int)(cc * kCFK * 2u), 0);
            else
                pa[i] = __builtin_amdgcn_raw_buffer_load_b128(xr, (int)(off[i] + ci * 2u), 0, 0);
        }
        const unsigned char* const wb = (const unsigned char*)Wt + (size_t)k0 * 2u;
#pragma unroll
        for (uint32_t i = 0; i < kCTW; ++i)
#pragma unroll
            for (uint32_t c = 0; c < kCWC; ++c) {
                if constexpr (C64) {
                    w[i][c] = __builtin_amdgcn_raw_buffer_load_b128(wr, (int)(woff[i] + c * 16u),
                                                                    (int)(k0 * 2u), 0);
                } else {
                    const bool in = k0 + (lane >> 4) * (kCFK / 2u) + c * 8u < K;
                    w[i][c] = in ? *(const U4*)(wb + (in ? woff[i] + c * 16u : 0u)) : zero;
                }
            }
    };
    auto stage = [&](uint32_t buf) {
        unsigned char* const sa = s_a[buf];
#pragma unroll
        for (uint32_t i = 0; i < kCSPT; ++i) *(U4*)(sa + adst[i]) = pa[i];
    };
    auto tile = [&](uint32_t t, uint32_t buf, U4 (&cur)[kCTW][kCWC], U4 (&nxt)[kCTW][kCWC]) {
        stage(buf);
        lds_barrier();
        if (t + 1u < nk) advance();
        load(min(t + 1u, nk - 1u) * kCFK, nxt);
        mma_tile(s_a[buf], cur);
    };
    load(0, w0);
    uint32_t t = 0;
    for (; t + 1u < nk; t += 2u) {
        tile(t, 0, w0, w1);
        tile(t + 1u, 1, w1, w0);
    }
    if (t < nk) tile(t, 0, w0, w1);

    // D is [channel][voxel]: eight consecutive channels of one output row a lane a tile. The
    // residual is read by the thread that stores the same element, so it may alias y.
#pragma unroll
    for (uint32_t i = 0; i < kCTW; ++i)
#pragma unroll
        for (uint32_t j = 0; j < kCTA; ++j) {
            const uint32_t m = m0 + (wa * kCTA + j) * 16u + (lane & 15u);
            const uint32_t n = n0 + (ww * kCTW + i) * 16u + (lane >> 4) * 8u;
            if (m >= (uint32_t)Mv) continue;
            const v8f v = acc[i][j];
            if (vec && n + 8u <= (uint32_t)N) {
                float bv[8];
                if constexpr (BF32) {
                    const float4 b0 = *(const float4*)((const float*)bias + n);
                    const float4 b1 = *(const float4*)((const float*)bias + n + 4);
                    bv[0] = b0.x; bv[1] = b0.y; bv[2] = b0.z; bv[3] = b0.w;
                    bv[4] = b1.x; bv[5] = b1.y; bv[6] = b1.z; bv[7] = b1.w;
                } else {
                    const uint4 b = *(const uint4*)((const unsigned short*)bias + n);
                    const uint32_t d[4] = { b.x, b.y, b.z, b.w };
#pragma unroll
                    for (uint32_t e = 0; e < 8; ++e) bv[e] = bf2f((unsigned short)(d[e / 2] >> (16 * (e % 2))));
                }
                uint32_t rr[4] = { 0u, 0u, 0u, 0u };
                if constexpr (RES) {
                    const uint4 r4 = *(const uint4*)(R + (size_t)m * ldr + n);
                    rr[0] = r4.x; rr[1] = r4.y; rr[2] = r4.z; rr[3] = r4.w;
                }
                uint32_t o[4];
#pragma unroll
                for (uint32_t e = 0; e < 8; e += 2)
                    o[e / 2] = (uint32_t)conv_finish<RES>(v[e], bv[e], (unsigned short)rr[e / 2]) |
                               ((uint32_t)conv_finish<RES>(v[e + 1], bv[e + 1],
                                                           (unsigned short)(rr[e / 2] >> 16)) << 16);
                *(uint4*)(C + (size_t)m * ldc + n) = make_uint4(o[0], o[1], o[2], o[3]);
            } else {
#pragma unroll
                for (uint32_t e = 0; e < 8; ++e) {
                    if (n + e >= (uint32_t)N) continue;
                    const float bv = BF32 ? ((const float*)bias)[n + e]
                                          : bf2f(((const unsigned short*)bias)[n + e]);
                    const unsigned short r = RES ? R[(size_t)m * ldr + n + e] : (unsigned short)0;
                    C[(size_t)m * ldc + n + e] = conv_finish<RES>(v[e], bv, r);
                }
            }
        }
}

inline bool is_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }
inline bool is_f32(const RadTensor* t) { return t && t->dtype == RAD_F32; }
inline bool is_i32(const RadTensor* t) { return t && t->dtype == RAD_I32; }

// A row-major operand's row count and pitch, the pitch a multiple of eight elements and the base
// 16-byte aligned, so a row's eight-element chunks are 16- or 32-byte accesses.
inline bool rows8(const RadTensor* t, long long n, long long* rows, long long* ld) {
    if (!t || n <= 0 || (n & 7)) return false;
    *ld = r4d_rows_pitch(t, n, rows);
    return *ld >= 0 && !(*ld & 7) && !((uintptr_t)t->data & 15);
}

}  // namespace

// ============================================================== the plugin ABI entry points

/* ------------------------------------------------------------------ conv3d_ndhwc */
enum { C3_X = 0, C3_W, C3_B, C3_GEOM, C3_RES, C3_Y };

extern "C" int r4d_rad_conv3d_ndhwc(const RadArgs* a, RadStream stream) {
    const RadTensor *x = r4d_opt(a, C3_X), *w = r4d_opt(a, C3_W), *b = r4d_opt(a, C3_B);
    const RadTensor *geom = r4d_opt(a, C3_GEOM), *res = r4d_opt(a, C3_RES), *y = r4d_opt(a, C3_Y);
    if (!x || !w || !b || !geom || !y) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(w) || !is_bf16(y) || (!is_bf16(b) && !is_f32(b)) ||
        !is_i32(geom) || (res && !is_bf16(res)))
        return R4D_NO(RAD_E_DTYPE);
    const long long cin = r4d_geti_or(a, "cin", 0), cout = r4d_geti_or(a, "cout", 0);
    /* 3 x 3 x 3 only: the tap decode is the kernel's constant. */
    if (r4d_geti_or(a, "k", 3) != 3 || r4d_geti_or(a, "kt", 3) != 3) return R4D_NO(RAD_E_SHAPE);
    if (cin <= 0 || cout <= 0 || (cin & 7)) return R4D_NO(RAD_E_SHAPE);
    /* The encoder's CausalConv3d forms (GEN above); the pads are k / 2 = 1, or kt - 1 = 2 in
     * front with `causal`. */
    const long long sp = r4d_geti_or(a, "stride", 1), st = r4d_geti_or(a, "stride_t", 1);
    const long long causal = r4d_geti_or(a, "causal", 0), reflect = r4d_geti_or(a, "reflect", 0);
    const char* pads = r4d_gets(a, "pad");
    if (pads && std::strcmp(pads, "same") && std::strcmp(pads, "down")) return R4D_NO(RAD_E_SHAPE);
    const bool down = pads && !std::strcmp(pads, "down");
    if (sp <= 0 || st <= 0 || sp > (1ll << 30) || st > (1ll << 30) || (causal && causal != 1) ||
        (reflect && reflect != 1))
        return R4D_NO(RAD_E_SHAPE);
    const bool gen = sp != 1 || st != 1 || causal || down || reflect;
    const int pt = down ? 0 : 1, pl = down ? 0 : 1, pb = 1, pr = 1;
    const long long K = (long long)kTaps * cin;
    if (r4d_numel(w) < cout * K || r4d_numel(b) < cout || r4d_numel(geom) < 3)
        return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(w) || !r4d_contig(b) || !r4d_contig(geom)) return R4D_NO(RAD_E_STRIDE);
    const char* tp = r4d_gets(a, "tpad");
    int tpad = 0;
    if (tp && *tp) {
        if (!std::strcmp(tp, "replicate")) tpad = 1;
        else if (!std::strcmp(tp, "causal")) tpad = 2;
        else if (std::strcmp(tp, "zero")) return R4D_NO(RAD_E_INVAL);
    }
    const long long tpre = r4d_geti_or(a, "tpre", 0);
    if (tpre < 0 || tpre > 64 || (tpre && tpad != 2) || (causal && tpad))
        return R4D_NO(RAD_E_INVAL);
    /* GEN's time pads: `causal` and `tpad` causal pad the front only, `tpre` frames more. */
    const int ft = causal ? 2 : tpad == 2 ? 2 + (int)tpre : 1;
    const int bk = causal || tpad == 2 ? 0 : 1;
    long long rx = 0, ldx = 0, ry = 0, rr = 0;
    if (!rows8(x, cin, &rx, &ldx) || !r4d_aligned(r4d_p(w), 16)) return R4D_NO(RAD_E_STRIDE);
    const long long ldy = r4d_rows_pitch(y, cout, &ry);
    const long long ldr = res ? r4d_rows_pitch(res, cout, &rr) : 0;
    if (ldy < 0 || ldr < 0) return R4D_NO(RAD_E_STRIDE);
    /* The rows written are the device volume's, as libref's; the outputs bound them (and the
     * grid), M is not read. */
    long long Mcap = ry;
    if (res && Mcap > rr) Mcap = rr;
    /* Byte offsets into x and the weight are 32-bit; x's extent (its last row ends at cin) is
     * the gather's buffer size, below the out-of-range offset. */
    const long long xbytes = ((rx - 1) * ldx + cin) * 2;
    if (Mcap <= 0 || rx <= 0 || xbytes > (long long)kOob || cout * K * 2 >= (1ll << 32) ||
        Mcap >= (1ll << 31) || cin > 16384)
        return R4D_NO(RAD_E_SHAPE);
    auto Xp = (const unsigned short*)r4d_p(x);
    auto Wp = (const unsigned short*)r4d_p(w);
    auto Rp = (const unsigned short*)r4d_p(res);
    auto Cp = (unsigned short*)r4d_wp(y);
    const void* Bp = r4d_p(b);
    const unsigned vec = (ldy % 8) == 0 && r4d_aligned(Cp, 16) && r4d_aligned(Bp, 16) &&
                         (!res || ((ldr % 8) == 0 && r4d_aligned(Rp, 16)));
    const dim3 grid((unsigned)((Mcap + kCBM - 1) / kCBM), (unsigned)((cout + kCBN - 1) / kCBN));
    const bool c64 = cin % kCFK == 0, bf32 = is_f32(b);
#define C3_L(G, C6, RS, BF)                                                                       \
    return R4D_EMIT(stream, (conv3d_kernel<C6, RS, BF, G>), grid, dim3(kCThreads), 0, Xp, Wp,     \
                    Bp, Rp, Cp, (const int*)r4d_p(geom), (unsigned)ldx, (unsigned)ldr,            \
                    (unsigned)ldy, (int)Mcap, (int)rx, (unsigned)xbytes, (int)cin, (int)cout,     \
                    vec, (int)st, (int)sp, ft, bk, pt, pb, pl, pr, (int)reflect, tpad,            \
                    (int)tpre)
#define C3_RES(G, C6, BF) do { if (res) C3_L(G, C6, true, BF); C3_L(G, C6, false, BF); } while (0)
#define C3_BF(G, C6) do { if (bf32) C3_RES(G, C6, true); C3_RES(G, C6, false); } while (0)
#define C3_C6(G) do { if (c64) C3_BF(G, true); C3_BF(G, false); } while (0)
    if (gen) C3_C6(true);
    C3_C6(false);
#undef C3_C6
#undef C3_BF
#undef C3_RES
#undef C3_L
}

