// Halo -- a video latent upscaler's ops (docs/OPS.md, "The latent upscaler"): MiniMax-H3's 3D-conv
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
#include "halo.h"
#include "halo_args.h"
#include "halo_emit.h"
#include "halo_common.h"
#include "halo_gdn_wmma.h"
#include "rad_philox.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {
// gfx1151: bf16 -> f32 as a shift (every bf16 is a float); libr4d's r4d_gdn_wmma.h carried this
// name, libhalo's halo_gdn_wmma.h is the RDNA3.5 fragment layer and does not, and the other libhalo
// units define it locally the same way.
__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }


constexpr int kT = 256;

// Eight consecutive values of a bf16 or f32 row as floats, and a store rounded to its dtype.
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
// Four- and two-channel forms of the above, and a chunk of CW (8, 4 or 2) channels through them.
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
template <int CW, typename T> __device__ __forceinline__ void ldc(const T* p, float* f) {
    if constexpr (CW == 8) ld8(p, f);
    else if constexpr (CW == 4) ld4(p, f);
    else ld2(p, f);
}
template <int CW, typename T> __device__ __forceinline__ void stc(T* p, const float* f) {
    if constexpr (CW == 8) st8(p, f);
    else if constexpr (CW == 4) st4(p, f);
    else st2(p, f);
}
// CW per-channel values of an f32 or bf16 vector, its dtype known only at run time.
template <int CW> __device__ __forceinline__ void ldcw(const void* p, bool f32, int c, float* f) {
    if (f32) ldc<CW>((const float*)p + c, f);
    else     ldc<CW>((const uint16_t*)p + c, f);
}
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

// ---------------------------------------------------------------------------- conv3d_ndhwc
// An implicit GEMM over voxel rows: y[voxel][cout] = sum over (tap, cin) of x[voxel's tap
// neighbour][cin] * w[cout][tap][cin], the weight stored tap-major (halo_layout.cpp relayouts
// PyTorch's [cout][cin][3][3][3] at load), so K = 27 cin runs over taps then channels and a 64-wide
// K tile of a voxel is eight 16-byte reads of one neighbour row. No im2col buffer.
//
// The block is gemm_nt_bias's large-grid tile (vit_gemm_wa_kernel, halo_vit_bf16.hip): 128 output
// channels x 128 voxels, eight waves as 4 (weight) x 2 (voxels), a wave 2 x 4 WMMA tiles. The
// weight is the WMMA's A operand, read from global straight into registers; the voxels are its B
// operand, staged through LDS (double-buffered, one barrier a tile) and read by the four waves that
// share their rows. Staging both operands through LDS would take all of gfx1201's LDS bandwidth
// (64 bytes a clock per CU) at one WMMA every 16 clocks per SIMD; this costs 256 bytes of fragment
// reads and 64 of stores per WMMA, the weight's bytes coming through the vector cache.
//
// gfx1151 (this port) changes the two fragment facts and nothing else -- halo_dt16.h states them:
//
//   * a lane's A/B fragment is 32 bytes, the WHOLE 16-wide k run (element e is k = e), where gfx1201
//     holds 8 values at k = 32h + 8s + e. The relabelling libr4d does inside a staged tile is
//     therefore not replaced but DROPPED: a K step is the 16 consecutive k at byte offset s*32 of
//     both operands, a lane's weight bytes for a tile are the whole 16-byte-chunk run of its row
//     (kCWC = kCFK / 8 chunks, no `+ (lane>>4) * kCFK` half term), the LDS fragment row loses the
//     same term, and the four K steps of a tile run in ascending k order -- so the summation order
//     is the natural one, not gfx1201's permutation.
//   * the accumulator's element e is D[2e + (lane>>4)][lane & 15]: eight rows of ONE column at
//     stride two, where gfx1201 gets eight consecutive rows. accPack (halo_gdn_wmma.h) exchanges
//     the half-pair's four dwords, which leaves each lane holding the eight consecutive channels it
//     stores -- the same single 16-byte store libr4d writes, for four v_permlanex16. The bias is
//     added in ELEMENT order before the pack (so both halves of the wave feed one 16-channel tile)
//     and the residual is read at the store's own offset, after it. accPack is a wave-wide shuffle,
//     so it is taken by all 32 lanes and only the store is guarded; its condition (vec, the bias
//     alignment, and the 16-channel tile inside N) is wave-uniform, which is what makes that safe.
//
// The gather: a neighbour outside the volume is the offset kOob and is staged as zeros. libr4d read
// x through a raw-buffer descriptor whose out-of-range reads return zero; this port does not lean
// on that (gfx1151 raw-buffer descriptors are not what gfx1201's are), so the sentinel is COMPARED
// and the load skipped. Every staged load is then either inside x or not issued: `ok` bounds the
// neighbour by the volume, and a thread's 16-byte chunk column is inside a row because cin is a
// multiple of 8. A thread stages one 16-byte chunk column of four voxel rows, so it decomposes its
// four voxels into (t, y, x) once. With cin a multiple of 64 (C64) a K tile lies inside one tap: the
// four neighbours' byte offsets are recomputed only when the tap changes, every cin / 64 tiles,
// from a block-uniform (dt, dy, dx), and the tile's channel offset is added at the load.
// Otherwise (the 24-channel input) each chunk's tap follows its own K, every tile, and the last
// tile reads the weight through a guarded load (a chunk is taken only whole inside K).
//
// `tpad` pads the frames other than with zeros (LTX-2's VAE): 1 replicate, the frame clamped into
// the volume; 2 causal, output frame t's tap dt reading frame max(t + dt - 1 - tpre, 0), so the
// output has tpre more frames than the input. A neighbour's frame is resolved when its offset is,
// once a tap. `GEN` (any stride, `causal`, `down` or reflect) is the encoder's forms: a staged
// voxel is one of the (T2, H2, W2) output, its base source coordinate the stride less the pad, and
// with `refl` a tap is mirrored into the volume.
//
// libr4d measured the gfx1201 form on the R9700 at 300 W, warm, against gemm_nt_bias at bf16 at the
// same M, N and K = 27 cin: 512 -> 512 at 84 x 48 x 37 148 TFLOP/s (the GEMM 146), at 42 x 24 x 37
// 149 (145); a select-and-pointer gather ran 136 and 134; raster groups of 4 or 16 bands were
// within noise of 8; 512 -> 24 (the output convolution) runs at 30 with 13/16 of its 128-wide
// channel tile idle. None of that was re-measured on this part: the `--perf` rows of
// halo_selftest print the number here.
constexpr uint32_t kCTW = 2, kCTA = 4, kCWW = 4, kCWA = 2;
constexpr uint32_t kCBN = kCWW * kCTW * 16, kCBM = kCWA * kCTA * 16;   // channels x voxels
constexpr uint32_t kCThreads = kCWW * kCWA * 32;
constexpr uint32_t kCFK = 64;                                          // K a staged tile
constexpr uint32_t kCPB = kCFK * 2 + 16;                               // LDS row pitch, bytes
constexpr uint32_t kCCPR = kCFK * 2 / 16;                              // 16-byte chunks a row
constexpr uint32_t kCRS = kCThreads / kCCPR;                           // rows one staging pass
constexpr uint32_t kCSPT = kCBM / kCRS;                                // rows a thread stages
constexpr uint32_t kCNS = kCFK / 16;                                   // 16-wide k steps a tile
constexpr uint32_t kCWC = kCFK * 2 / 16;                               // a lane's weight chunks
constexpr uint32_t kCGroup = 8;                                        // voxel bands a raster group
constexpr int kTaps = 27;
static_assert(kCBM % kCRS == 0, "whole rows a thread");
static_assert(kCWC == 2 * kCNS, "a 16-wide k step is two 16-byte chunks on gfx1151");
constexpr uint32_t kOob = 0xFFFF0000u;   // past every x the shim accepts, after any added offset

template <bool RES>
__device__ __forceinline__ unsigned short conv_finish(float acc, float bv, unsigned short r) {
    unsigned short t = f32_to_bf16(acc + bv);
    if constexpr (RES) t = f32_to_bf16(bf2f(r) + bf2f(t));
    return t;
}

/* conv_finish's second rounding on a packed bf16 pair (one dword), for the accPack store: `t` is
 * round(acc + bias) and `r` the residual, both two bf16 in a dword. */
__device__ __forceinline__ uint32_t conv_finish2(uint32_t t, uint32_t r) {
    const float lo = bf2f((unsigned short)(r & 0xFFFFu)) + bf2f((unsigned short)(t & 0xFFFFu));
    const float hi = bf2f((unsigned short)(r >> 16)) + bf2f((unsigned short)(t >> 16));
    return bf16x2_rne(lo, hi);
}

/* One output channel of a 16-channel bias tile read as eight dwords (`c` in [0, 16)). */
__device__ __forceinline__ float bfchan(const uint32_t w[8], int c) {
    return bf2f((unsigned short)(w[c >> 1] >> (16 * (c & 1))));
}

/* The bias of the lane's eight tile channels in ELEMENT order (channel 2e + (lane>>4)): the tile's
 * sixteen values are two 16-byte reads (four 16-byte ones when the bias is f32), so a lane never
 * issues a scalar bias load. `n` must be a multiple of 16 and n + 16 <= N (the caller's condition). */
template <bool BF32>
__device__ __forceinline__ void conv_bias8(const void* bias, uint32_t n, uint32_t lane,
                                           float bv[8]) {
    const int h = (int)(lane >> 4);
    if constexpr (BF32) {
        const float* b = (const float*)bias + n;
        float g[16];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 u = *(const float4*)(b + 4 * q);
            g[4 * q + 0] = u.x; g[4 * q + 1] = u.y; g[4 * q + 2] = u.z; g[4 * q + 3] = u.w;
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) bv[e] = g[2 * e + h];
    } else {
        const uint16_t* b = (const uint16_t*)bias + n;
        uint32_t w[8];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const halo_u32x4 u = *(const halo_u32x4*)(b + 8 * q);
            w[4 * q + 0] = u.x; w[4 * q + 1] = u.y; w[4 * q + 2] = u.z; w[4 * q + 3] = u.w;
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) bv[e] = bfchan(w, 2 * e + h);
    }
}

/* Floor division by b > 0 of a possibly negative a. */
__device__ __forceinline__ int idiv_dev(int a, int b) {
    return a >= 0 ? a / b : -((-a + b - 1) / b);
}

/* `vec` (host-checked): y, res and the bias take 16-byte accesses at every eight-column boundary.
 * `xrows` bounds the volume the device geometry may name and `Mcap` bounds the rows written;
 * `tpad` and `tpre` as above. */
template <bool C64, bool RES, bool BF32, bool GEN>
__global__ __launch_bounds__(kCThreads) void conv3d_kernel(
    const unsigned short* __restrict__ X, const unsigned short* __restrict__ Wt,
    const void* __restrict__ bias, const unsigned short* R, unsigned short* C,
    const int* __restrict__ geom, unsigned ldx, unsigned ldr, unsigned ldc, int Mcap, int xrows,
    int cin, int N, unsigned vec, int st, int sp, int ft, int bk, int pt, int pb, int pl, int pr,
    int refl, int tpad, int tpre) {
    typedef halo_u32x4 U4;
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
    // the thread's chunk column. Read with a compare rather than a raw-buffer descriptor: the
    // gather never issues a load at a kOob offset (see the section comment).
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
                int ft_ = vt[i] + dt;
                if (tpad == 1) ft_ = min(max(ft_, 0), gT - 1);
                else if (tpad == 2) ft_ = max(ft_ - 1 - tpre, 0);
                const bool ok = tap < kTaps && vt[i] >= 0 && (unsigned)ft_ < (unsigned)gT &&
                                (unsigned)(vy[i] + dy) < (unsigned)gH &&
                                (unsigned)(vx[i] + dx) < (unsigned)gW;
                const int src = tpad ? (ft_ * gH + vy[i] + dy) * gW + vx[i] + dx : vm[i] + delta;
                off[i] = ok ? (uint32_t)src * ldx * 2u + (C64 ? ch * 16u : 0u) : kOob;
            }
        }
    };

    // Weight: lane row (l & 15) of each tile, the tile's whole 64 K -- eight 16-byte chunks, no
    // half-wave term on gfx1151. Rows past N re-read row N-1; nothing past N is stored.
    const uint32_t K = (uint32_t)kTaps * (uint32_t)cin;
    uint32_t woff[kCTW];
#pragma unroll
    for (uint32_t i = 0; i < kCTW; ++i)
        woff[i] = min(n0 + (ww * kCTW + i) * 16u + (lane & 15u), (uint32_t)N - 1u) * K * 2u;
    // The LDS fragment row of a voxel tile, at the un-split k offset.
    const uint32_t frow = (wa * kCTA * 16u + (lane & 15u)) * kCPB;

    v8f acc[kCTW][kCTA];
#pragma unroll
    for (uint32_t i = 0; i < kCTW; ++i)
#pragma unroll
        for (uint32_t j = 0; j < kCTA; ++j) acc[i][j] = (v8f)(0.f);

    auto mma_tile = [&](const unsigned char* sa, const U4 (&cur)[kCTW][kCWC]) {
#pragma unroll
        for (uint32_t s = 0; s < kCNS; ++s) {
            v16bf bfr_[kCTA];
#pragma unroll
            for (uint32_t j = 0; j < kCTA; ++j) {
                union { U4 u[2]; v16bf f; } q;   // the lane's whole 16-wide k run: 32 bytes
                q.u[0] = *(const U4*)(sa + frow + j * 16u * kCPB + s * 32u);
                q.u[1] = *(const U4*)(sa + frow + j * 16u * kCPB + s * 32u + 16u);
                bfr_[j] = q.f;
            }
#pragma unroll
            for (uint32_t i = 0; i < kCTW; ++i) {
                union { U4 u[2]; v16bf f; } qa;
                qa.u[0] = cur[i][s * 2u];
                qa.u[1] = cur[i][s * 2u + 1u];
                const v16bf af = qa.f;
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
            const uint32_t o = off[i];
            if (o == kOob) { pa[i] = zero; continue; }
            pa[i] = *(const U4*)((const unsigned char*)X + o + (C64 ? cc * kCFK * 2u : ci * 2u));
        }
        const unsigned char* const wb = (const unsigned char*)Wt + (size_t)k0 * 2u;
#pragma unroll
        for (uint32_t i = 0; i < kCTW; ++i)
#pragma unroll
            for (uint32_t c = 0; c < kCWC; ++c) {
                if constexpr (C64) {
                    w[i][c] = *(const U4*)(wb + woff[i] + c * 16u);
                } else {
                    const bool in = k0 + c * 8u + 8u <= K;
                    w[i][c] = in ? *(const U4*)(wb + woff[i] + c * 16u) : zero;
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

    // D is [channel][voxel]: this lane's element e is channel 2e + (lane>>4) of the 16-channel tile
    // and its column (lane & 15) is the voxel. accPack hands each lane its own eight consecutive
    // channels back, so the residual is read at the store's offset and may alias y. `fast` is
    // wave-uniform (n, vec and N are), and the pack is taken outside the voxel guard so all 32 lanes
    // reach the shuffle.
#pragma unroll
    for (uint32_t i = 0; i < kCTW; ++i) {
        const uint32_t n = n0 + (ww * kCTW + i) * 16u;
        const uint32_t crown = 8u * (lane >> 4);
        const bool fast = vec && n + 16u <= (uint32_t)N;
#pragma unroll
        for (uint32_t j = 0; j < kCTA; ++j) {
            const uint32_t m = m0 + (wa * kCTA + j) * 16u + (lane & 15u);
            const v8f v = acc[i][j];
            uint4 o = make_uint4(0u, 0u, 0u, 0u);   // this lane's eight channels, packed
            if (fast) {
                float bv[8], f[8];
                conv_bias8<BF32>(bias, n, lane, bv);
#pragma unroll
                for (uint32_t e = 0; e < 8; ++e) f[e] = v[e] + bv[e];
                o = accPack(f, (int)lane);
            }
            if (m >= (uint32_t)Mv) continue;
            if (fast) {
                if constexpr (RES) {
                    const uint4 r4 = *(const uint4*)(R + (size_t)m * ldr + n + crown);
                    o.x = conv_finish2(o.x, r4.x);
                    o.y = conv_finish2(o.y, r4.y);
                    o.z = conv_finish2(o.z, r4.z);
                    o.w = conv_finish2(o.w, r4.w);
                }
                *(uint4*)(C + (size_t)m * ldc + n + crown) = o;
            } else {
#pragma unroll
                for (uint32_t e = 0; e < 8; ++e) {
                    const uint32_t co = n + 2u * e + (lane >> 4u);
                    if (co >= (uint32_t)N) continue;
                    const float bv = BF32 ? ((const float*)bias)[co]
                                          : bf2f(((const unsigned short*)bias)[co]);
                    const unsigned short r = RES ? R[(size_t)m * ldr + co] : (unsigned short)0;
                    C[(size_t)m * ldc + co] = conv_finish<RES>(v[e], bv, r);
                }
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
    *ld = halo_rows_pitch(t, n, rows);
    return *ld >= 0 && !(*ld & 7) && !((uintptr_t)t->data & 15);
}

// A space-separated list of floats kept in f32, as libref's parse_f32_list.
}  // namespace

// ============================================================== the plugin ABI entry points

/* ------------------------------------------------------------------ conv3d_ndhwc */
enum { C3_X = 0, C3_W, C3_B, C3_GEOM, C3_RES, C3_Y };

/* The volume is a device operand (geom, i32), so every shape check the volume implies is the
 * kernel's. What is checked here is what the operands and the launch must satisfy: the pitches, the
 * 16-byte alignment of the weight and of the vector-stored operands, the 32-bit offset range (a
 * gathered neighbour is a byte offset into x, and it must stay clear of the kOob sentinel), and the
 * CausalConv3d forms' pads. libr4d's checks are kept one for one. */
extern "C" int halo_rad_conv3d_ndhwc(const RadArgs* a, RadStream stream) {
    const RadTensor *x = halo_opt(a, C3_X), *w = halo_opt(a, C3_W), *b = halo_opt(a, C3_B);
    const RadTensor *geom = halo_opt(a, C3_GEOM), *res = halo_opt(a, C3_RES), *y = halo_opt(a, C3_Y);
    if (!x || !w || !b || !geom || !y) return HALO_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(w) || !is_bf16(y) || (!is_bf16(b) && !is_f32(b)) ||
        !is_i32(geom) || (res && !is_bf16(res)))
        return HALO_NO(RAD_E_DTYPE);
    const long long cin = halo_geti_or(a, "cin", 0), cout = halo_geti_or(a, "cout", 0);
    /* 3 x 3 x 3 only: the tap decode is the kernel's constant. */
    if (halo_geti_or(a, "k", 3) != 3 || halo_geti_or(a, "kt", 3) != 3) return HALO_NO(RAD_E_SHAPE);
    if (cin <= 0 || cout <= 0 || (cin & 7)) return HALO_NO(RAD_E_SHAPE);
    /* The encoder's CausalConv3d forms (GEN); the pads are k / 2 = 1, or kt - 1 = 2 in front with
     * `causal`. */
    const long long sp = halo_geti_or(a, "stride", 1), st = halo_geti_or(a, "stride_t", 1);
    const long long causal = halo_geti_or(a, "causal", 0), reflect = halo_geti_or(a, "reflect", 0);
    const char* pads = halo_gets(a, "pad");
    if (pads && std::strcmp(pads, "same") && std::strcmp(pads, "down"))
        return HALO_NO(RAD_E_SHAPE);
    const bool down = pads && !std::strcmp(pads, "down");
    if (sp <= 0 || st <= 0 || sp > (1ll << 30) || st > (1ll << 30) || (causal && causal != 1) ||
        (reflect && reflect != 1))
        return HALO_NO(RAD_E_SHAPE);
    const bool gen = sp != 1 || st != 1 || causal || down || reflect;
    const int pt = down ? 0 : 1, pl = down ? 0 : 1, pb = 1, pr = 1;
    const long long K = (long long)kTaps * cin;
    if (halo_numel(w) < cout * K || halo_numel(b) < cout || halo_numel(geom) < 3)
        return HALO_NO(RAD_E_SHAPE);
    if (!halo_contig(w) || !halo_contig(b) || !halo_contig(geom)) return HALO_NO(RAD_E_STRIDE);
    const char* tp = halo_gets(a, "tpad");
    int tpad = 0;
    if (tp && *tp) {
        if (!std::strcmp(tp, "replicate")) tpad = 1;
        else if (!std::strcmp(tp, "causal")) tpad = 2;
        else if (std::strcmp(tp, "zero")) return HALO_NO(RAD_E_INVAL);
    }
    const long long tpre = halo_geti_or(a, "tpre", 0);
    if (tpre < 0 || tpre > 64 || (tpre && tpad != 2) || (causal && tpad)) return HALO_NO(RAD_E_INVAL);
    /* GEN's time pads: `causal` and `tpad` causal pad the front only, `tpre` frames more. */
    const int ft = causal ? 2 : tpad == 2 ? 2 + (int)tpre : 1;
    const int bk = causal || tpad == 2 ? 0 : 1;
    long long rx = 0, ldx = 0, ry = 0, rr = 0;
    if (!rows8(x, cin, &rx, &ldx) || !halo_aligned(halo_p(w), 16)) return HALO_NO(RAD_E_STRIDE);
    const long long ldy = halo_rows_pitch(y, cout, &ry);
    const long long ldr = res ? halo_rows_pitch(res, cout, &rr) : 0;
    if (ldy < 0 || ldr < 0) return HALO_NO(RAD_E_STRIDE);
    /* The rows written are the device volume's, as libref's; the outputs bound them (and the grid),
     * M is not read. */
    long long Mcap = ry;
    if (res && Mcap > rr) Mcap = rr;
    /* Byte offsets into x and the weight are 32-bit; x's extent (its last row ends at cin) must stay
     * below the out-of-volume sentinel. */
    const long long xbytes = ((rx - 1) * ldx + cin) * 2;
    if (Mcap <= 0 || rx <= 0 || xbytes > (long long)kOob || cout * K * 2 >= (1ll << 32) ||
        Mcap >= (1ll << 31) || cin > 16384)
        return HALO_NO(RAD_E_SHAPE);
    auto Xp = (const unsigned short*)halo_p(x);
    auto Wp = (const unsigned short*)halo_p(w);
    auto Rp = (const unsigned short*)halo_p(res);
    auto Cp = (unsigned short*)halo_wp(y);
    const void* Bp = halo_p(b);
    const unsigned vec = (ldy % 8) == 0 && halo_aligned(Cp, 16) && halo_aligned(Bp, 16) &&
                         (!res || ((ldr % 8) == 0 && halo_aligned(Rp, 16)));
    const dim3 grid((unsigned)((Mcap + kCBM - 1) / kCBM), (unsigned)((cout + kCBN - 1) / kCBN));
    const bool c64 = cin % kCFK == 0, bf32 = is_f32(b);
#define C3_L(G, C6, RS, BF)                                                                       \
    return HALO_EMIT(stream, (conv3d_kernel<C6, RS, BF, G>), grid, dim3(kCThreads), 0, Xp, Wp,    \
                    Bp, Rp, Cp, (const int*)halo_p(geom), (unsigned)ldx, (unsigned)ldr,          \
                    (unsigned)ldy, (int)Mcap, (int)rx, (int)cin, (int)cout, vec, (int)st,        \
                    (int)sp, ft, bk, pt, pb, pl, pr, (int)reflect, tpad, (int)tpre)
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


