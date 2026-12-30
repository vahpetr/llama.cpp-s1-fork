#include "rad_unipc_math.h"
#include "rad_wan_vae.h"
#include "rad_wan_dit.h"
// libgeneric -- the video generator's ops (docs/OPS.md, "Video generation"): a diffusion transformer's
// modulated RMS norm and its sampler step, the video decoder's patch unfold, the tiles it runs
// over, their stitch back into frames and their rotary positions; the video encoder's plan, cut
// and blend for a picture bigger than one volume; and its soundtrack decoder's alias-free
// SnakeBeta (docs/OPS.md, "Audio generation").
//
// Each kernel rounds where its libref function does (libref/ref_gen.cpp, libref/ref_video.cpp,
// libref/ref_audio.cpp), under the library's -ffp-contract=off. The norm's sum of squares is a
// block sum here and a sequential one there, so a norm output can land one bf16 step apart, and
// sin and exp are the device's; every other value is the reference's arithmetic in its order.
//
// A request's latent geometry is a device operand (`geom`), never a parameter, so the decoder's
// kernels read it on the device and recompute an axis's tile layout from its length there. Rows
// past what the geometry writes are left alone.
#include "gen_plugin.h"
#include "gen_common.h"
#include "gen_fwht.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace {

constexpr int kT = 256;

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

// The entry that owns row r of a cu_seqlens partition: linear, because a step has three
// segments and a vocoder pass two channels.
__device__ __forceinline__ int seq_of(const int* cu, int n_seq, int r) {
    int s = 0;
    while (s + 1 < n_seq && cu[s + 1] <= r) ++s;
    return s;
}

// A sum over the 256 threads, every thread receiving it. `sh` is 8 floats of LDS.
__device__ __forceinline__ float block_sum(float v, float* sh) {
    v = gen_wave_sum32(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.0f;
    #pragma unroll
    for (int i = 0; i < kT / 32; ++i) t += sh[i];
    return t;
}

// A value of a bf16 or f32 operand, and a store rounded to it.
__device__ __forceinline__ float ldv(const uint16_t* p, int64_t i) { return bf2f(p[i]); }
__device__ __forceinline__ float ldv(const float* p, int64_t i) { return p[i]; }
__device__ __forceinline__ void stv(uint16_t* p, int64_t i, float v) { p[i] = f32_to_bf16(v); }
__device__ __forceinline__ void stv(float* p, int64_t i, float v) { p[i] = v; }
__device__ __forceinline__ float rdv(const uint16_t*, float v) { return bfr(v); }
__device__ __forceinline__ float rdv(const float*, float v) { return v; }

// ---------------------------------------------------------------------------- rms_mod
// The gated residual of the branch before, then the RMS norm with a gain and the entry's shift and
// scale, a workgroup a row: libref's rms_mod_row with the residual and the chain rounded to bf16.
// With QUANT the chain feeds quant_act_fp8 as ln_mod_quant_fp8 does (gen_gen.hip): a 128-column
// group is sixteen consecutive lanes, so its amax is a half-wave reduction, and the codes are
// gen_q8.h's. `s` is a column slice of the modulation table, [shift | scale] in each entry's row.
constexpr int kRmChunks = 4;   // 8-wide chunks a thread keeps: n <= kT * 8 * 4 = 8192

// QMODE: 0 writes the bf16 chain to `z`, 1 also quantises it to E4M3 (q, scale), 2 to int8, the
// two differing only in gen_q8.h's `q8_top` and `q8_pack4`. 3 is rms_mod_had_quant_i8g,
// had_quant_act_i8g's quantiser: the bf16-rounded chain rotated by the 128-wide Hadamard where it
// lies, eight columns a lane and sixteen lanes a block (strides 1, 2, 4 in the lane, then 8 to 64
// across lanes, gen_fwht_wave's order, so the sums are the standalone kernel's), then int8 codes
// under one scale per (row, 128 * SUB): SUB 2 is IQ8R's 256-wide group, a whole wave. `z` receives
// the unrotated chain.
template <bool GATED, int QMODE, int SUB = 1>
__global__ __launch_bounds__(kT) void rms_mod_kernel(
    const uint16_t* __restrict__ yd, const uint16_t* __restrict__ g, const uint16_t* __restrict__ s,
    const uint16_t* __restrict__ w, const int* __restrict__ cu, uint16_t* __restrict__ x,
    uint8_t* __restrict__ q, float* __restrict__ qs, uint16_t* __restrict__ z, int n, int n_seq,
    float eps, int y_ld, int g_ld, int s_ld, int x_ld, int q_ld, int qs_ld, int z_ld, float wadd,
    int once, int layer, int none, const int* __restrict__ colmap) {
    __shared__ float sh[kT / 32];
    const int r = blockIdx.x;
    int e = seq_of(cu, n_seq, r);
    // Optional: `cu` may bound more groups than the modulation table has rows (groups that share
    // a cell share a row), so the map turns a group into its row; without it the group is the row.
    if (colmap) e = colmap[e];
    uint16_t* xr = x + (size_t)r * x_ld;
    float v[kRmChunks][8];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < kRmChunks; ++k) {
        const int i = ((int)threadIdx.x + k * kT) * 8;
        if (i < n) {
            float f[8];
            ld8(xr + i, f);
            if (GATED) {
                float a[8], b[8];
                ld8(yd + (size_t)r * y_ld + i, a);
                ld8(g + (size_t)e * g_ld + i, b);
                #pragma unroll
                for (int j = 0; j < 8; ++j) f[j] = f[j] + bfr(b[j] * a[j]);
                st8(xr + i, f);
                #pragma unroll
                for (int j = 0; j < 8; ++j) f[j] = bfr(f[j]);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) { v[k][j] = f[j]; ss += f[j] * f[j]; }
        }
    }
    /* A LayerNorm centres first: the mean's block sum, then the centred squares'. */
    float mu = 0.0f;
    if (layer) {
        float sm = 0.0f;
        #pragma unroll
        for (int k = 0; k < kRmChunks; ++k) {
            const int i = ((int)threadIdx.x + k * kT) * 8;
            if (i < n) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) sm += v[k][j];
            }
        }
        mu = block_sum(sm, sh) / (float)n;
        __syncthreads();
        ss = 0.0f;
        #pragma unroll
        for (int k = 0; k < kRmChunks; ++k) {
            const int i = ((int)threadIdx.x + k * kT) * 8;
            if (i < n) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) { v[k][j] -= mu; ss += v[k][j] * v[k][j]; }
            }
        }
    }
    /* `none`: no norm (libref's n2 = x); the flag is the same for the whole workgroup. */
    const float rs = none ? 1.0f : 1.0f / sqrtf(block_sum(ss, sh) / (float)n + eps);
    const uint16_t* sr = s + (size_t)e * s_ld;
    #pragma unroll
    for (int k = 0; k < kRmChunks; ++k) {
        const int i = ((int)threadIdx.x + k * kT) * 8;
        if (i >= n) break;
        float shf[8], scf[8], wf[8], o[8];
        ld8(sr + i, shf);
        ld8(sr + n + i, scf);
        if (w) ld8(w + i, wf);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float n1 = once ? v[k][j] * rs : bfr(v[k][j] * rs);
            const float n2 = w ? bfr(n1 * (wf[j] + wadd)) : bfr(v[k][j] * rs);
            o[j] = bfr(bfr(n2 * bfr(1.0f + scf[j])) + shf[j]);
        }
        if (z) st8(z + (size_t)r * z_ld + i, o);
        if (QMODE) {
            if constexpr (QMODE == 3) {
                #pragma unroll
                for (int h = 1; h < 8; h <<= 1) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        if ((j & h) == 0) {
                            const float a = o[j], b = o[j + h];
                            o[j] = a + b;
                            o[j + h] = a - b;
                        }
                }
                const int lane = (int)threadIdx.x & 31;
                gen_fwht_xstage<8, 1>(o, lane);
                gen_fwht_xstage<8, 2>(o, lane);
                gen_fwht_xstage<8, 4>(o, lane);
                gen_fwht_xstage<8, 8>(o, lane);
            }
            float m = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) m = fmaxf(m, fabsf(o[j]));
            m = fmaxf(m, __shfl_xor(m, 8, 32));
            m = fmaxf(m, __shfl_xor(m, 4, 32));
            m = fmaxf(m, __shfl_xor(m, 2, 32));
            m = fmaxf(m, __shfl_xor(m, 1, 32));
            if constexpr (SUB == 2) m = fmaxf(m, __shfl_xor(m, 16, 32));
            const float sc = m > 0.0f ? m * (1.0f / gen_q8_top<QMODE >= 2>()) : 1.0f;
            const float inv = 1.0f / sc;
            if ((threadIdx.x & (16 * SUB - 1)) == 0) qs[(size_t)r * qs_ld + i / (128 * SUB)] = sc;
            *(uint2*)(q + (size_t)r * q_ld + i) =
                make_uint2(gen_q8_pack4<QMODE >= 2>(o[0], o[1], o[2], o[3], inv),
                           gen_q8_pack4<QMODE >= 2>(o[4], o[5], o[6], o[7], inv));
        }
    }
}

// ---------------------------------------------------------------------------- flow_x0_step
// One sampler step a lane value: the clean estimate d = x + (1 - t) v, then x' = r x + (1 - r) d
// with r = sigma_next / sigma, every product and sum one f32 rounding.
template <typename TV>
__global__ __launch_bounds__(kT) void flow_x0_kernel(
    const TV* __restrict__ v, const float* __restrict__ t, const float* __restrict__ sg,
    const float* __restrict__ sgn, float* __restrict__ x, int n, int v_ld, int x_ld, int64_t total) {
    const int64_t id = (int64_t)blockIdx.x * kT + threadIdx.x;
    if (id >= total) return;
    const int64_t r = id / n;
    const int c = (int)(id % n);
    const float st = 1.0f - t[0];
    const float ra = sgn[0] / sg[0];
    const float omr = 1.0f - ra;
    float* xp = x + r * x_ld + c;
    const float xv = *xp;
    const float d = xv + st * ldv(v, r * v_ld + c);
    *xp = ra * xv + omr * d;
}

// ---------------------------------------------------------------------------- flow_res_multistep
// The second-order step on the clean estimate d = x + sigma v: x' = r x + hb1 d + hb2 x0, x0 the
// last step's estimate, which d then replaces. With order < 2 it is Euler, x' = r x + (1 - r) d.
template <typename TV>
__global__ __launch_bounds__(kT) void flow_rm_kernel(
    const TV* __restrict__ v, float* __restrict__ x0, const float* __restrict__ sg,
    const float* __restrict__ rr, const float* __restrict__ hb1, const float* __restrict__ hb2,
    const float* __restrict__ ord, float* __restrict__ x, int n, int v_ld, int x_ld, int x0_ld,
    int64_t total) {
    const int64_t id = (int64_t)blockIdx.x * kT + threadIdx.x;
    if (id >= total) return;
    const int64_t r = id / n;
    const int c = (int)(id % n);
    const float sgv = sg[0];
    const float ra = rr[0];
    const float b1 = hb1[0];
    const float b2 = hb2[0];
    const bool two = ord[0] >= 1.5f;
    const float omr = 1.0f - ra;
    float* xp = x + r * x_ld + c;
    float* op = x0 + r * x0_ld + c;
    const float xv = *xp;
    const float d = xv + sgv * ldv(v, r * v_ld + c);
    *xp = two ? ra * xv + b1 * d + b2 * (*op) : ra * xv + omr * d;
    *op = d;
}

// ---------------------------------------------------------------------------- patch_unfold
// The two parameter lists of the latent's statistics, f32 kernel arguments.
constexpr int kMaxChan = 64;
struct ChanList { float v[kMaxChan]; };

// A thread a voxel channel: y[(t, yy, xx), c] = f32(f32(x[patch, (c, sub)] * mul[c]) + add[c]).
__global__ __launch_bounds__(kT) void patch_unfold_kernel(
    const float* __restrict__ x, const int* __restrict__ geom, float* __restrict__ y, ChanList mul,
    ChanList add, int C, int pt, int ph, int pw, int x_ld, int y_ld, int64_t cap, int64_t x_rows) {
    const int64_t id = (int64_t)blockIdx.x * kT + threadIdx.x;
    const int F = geom[0], Hp = geom[1], Wp = geom[2];
    const int64_t Hv = (int64_t)Hp * ph, Wv = (int64_t)Wp * pw;
    const int64_t rows = (int64_t)F * pt * Hv * Wv;
    if (id >= cap || id >= rows * C || (int64_t)F * Hp * Wp > x_rows) return;
    const int64_t r = id / C;
    const int c = (int)(id % C);
    const int64_t tt = r / (Hv * Wv), yy = (r / Wv) % Hv, xx = r % Wv;
    const int64_t patch = ((tt / pt) * Hp + yy / ph) * Wp + xx / pw;
    const int64_t sub = ((tt % pt) * ph + yy % ph) * pw + xx % pw;
    y[r * y_ld + c] = x[patch * x_ld + c * pt * ph * pw + sub] * mul.v[c] + add.v[c];
}

// ---------------------------------------------------------------------------- the tile layout
// diffusers' _split_tiles in latent units (libref's split_tiles), in closed form: the tile count
// is the fewest whose overlaps are all at least `overlap`; the slack tile n - overlap (n - 1) - len
// goes to the overlaps one unit at a time from the first, so overlap i is overlap + q + (i < rr)
// with q, rr the slack's quotient and remainder by n - 1. A tile at least as long as the axis is
// one tile, a layout only when it is exactly as long.
struct Tiles {
    int n = 0, q = 0, rr = 0, tile = 0, overlap = 0;
    __device__ int ov(int i) const { return overlap + q + (i < rr ? 1 : 0); }
    __device__ int start(int i) const { return i * (tile - overlap - q) - min(i, rr); }
};

__device__ __forceinline__ Tiles split_tiles(int len, int tile, int overlap) {
    Tiles t;
    t.tile = tile;
    t.overlap = overlap;
    if (len <= 0 || tile <= 0 || overlap < 0 || overlap >= tile) return t;
    if (tile >= len) {
        t.n = len == tile ? 1 : 0;
        return t;
    }
    int n = (len + tile - 1) / tile;
    while (tile * n - overlap * (n - 1) < len) ++n;
    const int rem = tile * n - overlap * (n - 1) - len;
    t.n = n;
    t.q = rem / (n - 1);
    t.rr = rem % (n - 1);
    return t;
}

// The encoder's split over one axis (libref's split_tiles_axis): the decoder's split above, except
// that an axis no longer than a tile is one tile, short if need be. A lone tile starts at 0 with no
// overlap, which the closed form already gives at n = 1.
__device__ __forceinline__ Tiles split_tiles_axis(int len, int tile, int overlap) {
    if (tile >= len && len > 0 && tile > 0 && overlap >= 0 && overlap < tile) {
        Tiles t;
        t.n = 1;
        t.tile = tile;
        t.overlap = overlap;
        return t;
    }
    return split_tiles(len, tile, overlap);
}

// ---------------------------------------------------------------------------- vtile_gather
// A workgroup a tile row: its voxel from x, a register token from `reg`, or zeros.
template <typename TX, typename TR, typename TY>
__global__ __launch_bounds__(kT) void vtile_gather_kernel(
    const TX* __restrict__ x, const TR* __restrict__ reg, const int* __restrict__ geom,
    TY* __restrict__ y, int n, int tile, int overlap, int frames, int period, int n_reg, int x_ld,
    int reg_ld, int y_ld, int64_t x_rows) {
    const int row = blockIdx.x;
    const int H = geom[1], W = geom[2];
    if (geom[0] != frames || (int64_t)frames * H * W > x_rows) return;
    const Tiles ty = split_tiles(H, tile, overlap), tx = split_tiles(W, tile, overlap);
    if (ty.n == 0 || tx.n == 0 || row >= ty.n * tx.n * period) return;
    const int k = row / period, p = row % period;
    const int vox = frames * tile * tile;
    TY* yr = y + (size_t)row * y_ld;
    if (p < vox) {
        const int t = p / (tile * tile), iy = (p / tile) % tile, ix = p % tile;
        const int64_t src = ((int64_t)t * H + ty.start(k / tx.n) + iy) * W + tx.start(k % tx.n) + ix;
        const TX* xr = x + src * x_ld;
        for (int c = threadIdx.x; c < n; c += kT) stv(yr, c, ldv(xr, c));
    } else if (p < vox + n_reg) {
        const TR* rr = reg + (size_t)(p - vox) * reg_ld;
        for (int c = threadIdx.x; c < n; c += kT) stv(yr, c, ldv(rr, c));
    } else {
        for (int c = threadIdx.x; c < n; c += kT) stv(yr, c, 0.0f);
    }
}

// ---------------------------------------------------------------------------- vtile_stitch
// A thread a (pixel, colour) over every frame the chunk writes, so a pixel's reads of `prev`
// precede its writes of it in one thread: the kept frames, blended with the previous chunk's
// tail unless first, then the tail handed on (and written when last). The blends round to x's
// dtype and the tail is stored at prev's, as libref's ref_vtile_stitch.
struct PixList { float mean[3], stdv[3]; };

template <typename TX, typename TP>
__global__ __launch_bounds__(kT) void vtile_stitch_kernel(
    const TX* __restrict__ x, const int* __restrict__ geom, TP* __restrict__ prev,
    uint8_t* __restrict__ y, PixList pl, int tile, int overlap, int S, int pt, int skip, int keep,
    int blend, int period, int x_ld, int p_ld, int y_ld, int64_t cap, int64_t x_rows,
    int64_t p_rows) {
    const int frames = geom[0], H = geom[1], W = geom[2];
    const bool first = geom[3] != 0, last = geom[4] != 0;
    const int64_t Hp = (int64_t)H * S, Wp = (int64_t)W * S, npx = Hp * Wp;
    const int64_t id = (int64_t)blockIdx.x * kT + threadIdx.x;
    if (id >= npx * 3 || 2 * skip + keep + blend > frames * pt || period < frames * tile * tile)
        return;
    const int64_t fout = keep + (last ? blend : 0);
    if (fout * npx > cap) return;
    const Tiles ty = split_tiles(H, tile, overlap), tx = split_tiles(W, tile, overlap);
    if (ty.n == 0 || tx.n == 0 || (int64_t)ty.n * tx.n * period > x_rows ||
        (int64_t)blend * npx > p_rows)
        return;
    const int c = (int)(id / npx);
    const int64_t px = id % npx;
    const int Y = (int)(px / Wp), X = (int)(px % Wp);
    // The owner tile of the pixel's row and column, and its offset in it.
    int i = 0, j = 0;
    while (i + 1 < ty.n && Y >= ty.start(i + 1) * S) ++i;
    while (j + 1 < tx.n && X >= tx.start(j + 1) * S) ++j;
    const int ly = Y - ty.start(i) * S, lx = X - tx.start(j) * S;
    const int ev = i > 0 ? ty.ov(i - 1) * S : 0, eh = j > 0 ? tx.ov(j - 1) * S : 0;
    auto rd = [&](float v) { return rdv(x, v); };
    auto wb = [&](int p, int e) { return rd((float)p / (float)e); };
    auto wa = [&](int p, int e) { return rd(1.0f - rd((float)p / (float)e)); };
    auto T = [&](int ti, int tj, int ay, int ax, int fc) {
        const int64_t row = (int64_t)(ti * tx.n + tj) * period +
                            ((fc / pt) * tile + ay / S) * tile + ax / S;
        const int col = ((c * pt + fc % pt) * S + ay % S) * S + ax % S;
        return ldv(x, row * x_ld + col);
    };
    auto stitch = [&](int fc) {
        float v = T(i, j, ly, lx, fc);
        if (ly < ev) {
            const float up = T(i - 1, j, ly + tile * S - ev, lx, fc);
            v = rd(rd(up * wa(ly, ev)) + rd(v * wb(ly, ev)));
        }
        if (lx < eh) {
            const float left = T(i, j - 1, ly, lx + tile * S - eh, fc);
            v = rd(rd(left * wa(lx, eh)) + rd(v * wb(lx, eh)));
        }
        return v;
    };
    auto byte = [&](int f, float v) {
        float p = v * pl.stdv[c] + pl.mean[c];
        p = p < 0.0f ? 0.0f : (p > 1.0f ? 1.0f : p);
        p = p * 255.0f;
        float r = p != p ? 0.0f : rintf(p);
        r = r < 0.0f ? 0.0f : (r > 255.0f ? 255.0f : r);
        y[(f * npx + px) * y_ld + c] = (uint8_t)r;
    };
    for (int k = 0; k < keep; ++k) {
        float v = stitch(skip + k);
        if (!first && k < blend) {
            const float pv = ldv(prev, (k * npx + px) * p_ld + c);
            v = rd(rd(pv * wa(k, blend)) + rd(v * wb(k, blend)));
        }
        byte(k, v);
    }
    for (int k = 0; k < blend; ++k) {
        const float v = stitch(2 * skip + keep + k);
        if (last) byte(keep + k, v);
        stv(prev, (k * npx + px) * p_ld + c, v);
    }
}

// ---------------------------------------------------------------------------- the tiled encoder
// A one-frame media larger than a tile is encoded as vae.py's `tiled_encode` does: the plan, the
// cut and the blend (libref's ref_vtile_plan/crop/join); the encoder is the per-level ops, issued
// per tile.

// A thread a (tile, entry): the tile's first pixel, its pixel extent and the six level volumes,
// as ref_vtile_plan's row of 22 i32.
__global__ __launch_bounds__(kT) void vtile_plan_kernel(
    const int* __restrict__ geom, int* __restrict__ y, int tile, int overlap, int ratio, int y_ld,
    int64_t M, int64_t y_rows) {
    const int64_t id = (int64_t)blockIdx.x * kT + threadIdx.x;
    const int H = geom[1], W = geom[2];
    if (id >= M * 22 || id >= y_rows * 22 || H <= 0 || W <= 0 || H % ratio || W % ratio) return;
    const Tiles ty = split_tiles_axis(H / ratio, tile, overlap);
    const Tiles tx = split_tiles_axis(W / ratio, tile, overlap);
    if (ty.n == 0 || tx.n == 0) return;
    const int64_t t = id / 22;
    const int c = (int)(id % 22);
    const int nh = ty.n, nw = tx.n;
    if (t >= (int64_t)nh * nw) return;
    const int i = (int)(t / nw), j = (int)(t % nw);
    const int th = min(tile, H / ratio - ty.start(i)) * ratio;
    const int tw = min(tile, W / ratio - tx.start(j)) * ratio;
    int v;
    if (c < 4) {
        v = c == 0 ? ty.start(i) * ratio : c == 1 ? tx.start(j) * ratio : c == 2 ? th : tw;
    } else {
        const int L = (c - 4) / 3, k = (c - 4) % 3, d = 1 << min(L, 4);
        v = k == 0 ? 1 : k == 1 ? th / d : tw / d;
    }
    y[t * y_ld + c] = v;
}

// A thread a tile pixel row: its plane row copied. The tile is found by walking the tiles' sizes,
// at most a hundred of them (libref's upper_bound over the same prefix sums).
template <typename T>
__global__ __launch_bounds__(kT) void vtile_crop_kernel(
    const T* __restrict__ x, const int* __restrict__ geom, T* __restrict__ y, int tile,
    int overlap, int ratio, int x_ld, int y_ld, int64_t M, int64_t x_rows, int64_t y_rows) {
    const int64_t r = (int64_t)blockIdx.x * kT + threadIdx.x;
    const int H = geom[1], W = geom[2];
    if (r >= M || r >= y_rows || H <= 0 || W <= 0 || H % ratio || W % ratio) return;
    const Tiles ty = split_tiles_axis(H / ratio, tile, overlap);
    const Tiles tx = split_tiles_axis(W / ratio, tile, overlap);
    if (ty.n == 0 || tx.n == 0 || (int64_t)H * W > x_rows) return;
    const int nh = ty.n, nw = tx.n;
    int t = -1;
    int64_t acc = 0, k = 0;
    for (int tt = 0; tt < nh * nw; ++tt) {
        const int64_t sz = (int64_t)min(tile, H / ratio - ty.start(tt / nw)) * ratio *
                           min(tile, W / ratio - tx.start(tt % nw)) * ratio;
        if (r < acc + sz) { t = tt; k = r - acc; break; }
        acc += sz;
    }
    if (t < 0) return;  // r past the tiles' sum: M was not it
    const int tw = min(tile, W / ratio - tx.start(t % nw)) * ratio;
    const int64_t src = ((int64_t)ty.start(t / nw) * ratio + k / tw) * W +
                        (int64_t)tx.start(t % nw) * ratio + k % tw;
    for (int c = 0; c < 3; ++c) stv(y + r * (int64_t)y_ld, c, ldv(x + src * (int64_t)x_ld, c));
}

// A thread a canvas row: its tile's moments blended with the unblended top, then left neighbour,
// every product and sum rounded to x's dtype (ref_vtile_join). A thread a (row, channel) would
// repeat the tile walk n times.
template <typename T>
__global__ __launch_bounds__(kT) void vtile_join_kernel(
    const T* __restrict__ x, const int* __restrict__ geom, T* __restrict__ y, int tile,
    int overlap, int n, int x_ld, int y_ld, int64_t M, int64_t x_rows, int64_t y_rows) {
    const int64_t r = (int64_t)blockIdx.x * kT + threadIdx.x;
    const int H = geom[1], W = geom[2];
    if (r >= M || r >= y_rows || r >= (int64_t)H * W || H <= 0 || W <= 0) return;
    const Tiles ty = split_tiles_axis(H, tile, overlap), tx = split_tiles_axis(W, tile, overlap);
    if (ty.n == 0 || tx.n == 0) return;
    const int nh = ty.n, nw = tx.n;
    // The tiles' row extents and their prefix sums, in tile-major order.
    const int64_t ext_y = nh == 1 ? H : (int64_t)tile * nh, ext_x = nw == 1 ? W : (int64_t)tile * nw;
    if (ext_y * ext_x > x_rows) return;
    auto sz = [&](int ii, int jj) {
        return (int64_t)min(tile, H - ty.start(ii)) * min(tile, W - tx.start(jj));
    };
    auto off = [&](int ii, int jj) {
        int64_t a = 0;
        for (int t = 0; t < ii * nw + jj; ++t) a += sz(t / nw, t % nw);
        return a;
    };
    const int Y = (int)(r / W), X = (int)(r % W);
    int i = 0;
    while (i + 1 < nh && Y >= ty.start(i + 1)) ++i;
    int j = 0;
    while (j + 1 < nw && X >= tx.start(j + 1)) ++j;
    const int ly = Y - ty.start(i), lx = X - tx.start(j);
    const int ev = i > 0 ? ty.ov(i - 1) : 0, eh = j > 0 ? tx.ov(j - 1) : 0;
    const int64_t own = off(i, j), up = i > 0 ? off(i - 1, j) : 0, left = j > 0 ? off(i, j - 1) : 0;
    // A tile's width: this tile and the one above share a column (`own_w`, short only in the last
    // column); the left neighbour's column is never the last, so it is `tile` wide.
    const int own_w = min(tile, W - tx.start(j));
    const auto fetch = [&](int64_t base, int w, int ay, int ax, int c) {
        return ldv(x, (base + (int64_t)ay * w + ax) * x_ld + c);
    };
    auto rd = [&](float v) { return rdv(x, v); };
    auto wb = [&](int p, int e) { return rd((float)p / (float)e); };
    auto wa = [&](int p, int e) { return rd(1.0f - rd((float)p / (float)e)); };
    for (int c = 0; c < n; ++c) {
        float v = fetch(own, own_w, ly, lx, c);
        if (ly < ev)
            v = rd(rd(fetch(up, own_w, ly + tile - ev, lx, c) * wa(ly, ev)) + rd(v * wb(ly, ev)));
        if (lx < eh)
            v = rd(rd(fetch(left, tile, ly, lx + tile - eh, c) * wa(lx, eh)) + rd(v * wb(lx, eh)));
        stv(y + r * (int64_t)y_ld, c, v);
    }
}

// ---------------------------------------------------------------------------- grid_pos3
// A thread a row: its token's three centred, scaled coordinates, or zeros past the tile's tokens.
__global__ __launch_bounds__(kT) void grid_pos3_kernel(
    float* __restrict__ y, int T, int H, int W, int period, float scale, int M, int rs, int cs) {
    const int m = blockIdx.x * kT + threadIdx.x;
    if (m >= M) return;
    const int k = m % period;
    float p[3] = { 0.0f, 0.0f, 0.0f };
    if (k < T * H * W) {
        const int cc[3] = { k / (H * W), (k / W) % H, k % W }, nn[3] = { T, H, W };
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            const float qq = ((float)cc[a] + 0.5f) / (float)nn[a];
            p[a] = scale * (2.0f * qq - 1.0f);
        }
    }
    #pragma unroll
    for (int a = 0; a < 3; ++a) y[(size_t)a * rs + (size_t)m * cs] = p[a];
}

// ---------------------------------------------------------------------------- the Sol decoder
template <typename TX, typename TY>
__device__ __forceinline__ void sol_copy_row(TY* __restrict__ yr, const TX* __restrict__ xr,
                                             int n) {
    if constexpr (std::is_same<TX, TY>::value) {
        constexpr int kVec = (int)(sizeof(uint4) / sizeof(TY));
        if ((n & (kVec - 1)) == 0 &&
            (((uintptr_t)xr | (uintptr_t)yr) & (sizeof(uint4) - 1)) == 0) {
            const int nv = n / kVec;
            const uint4* xv = (const uint4*)xr;
            uint4* yv = (uint4*)yr;
            for (int i = threadIdx.x; i < nv; i += kT) yv[i] = xv[i];
            return;
        }
    }
    for (int c = threadIdx.x; c < n; c += kT) stv(yr, c, ldv(xr, c));
}

// A workgroup a row: its voxel from x, a register token from `reg`, or zeros.
template <typename TX, typename TR, typename TY>
__global__ __launch_bounds__(kT) void sol_gather_kernel(
    const TX* __restrict__ x, const TR* __restrict__ reg, const int* __restrict__ geom,
    TY* __restrict__ y, int n, int x_ld, int reg_ld, int y_ld, int64_t x_rows) {
    const int row = blockIdx.x;
    const int frames = geom[0], H = geom[1], W = geom[2];
    if (frames <= 0 || H <= 0 || W <= 0) return;
    const int64_t vox = (int64_t)frames * H * W;
    if (row >= vox + 5 || vox > x_rows) return;
    TY* yr = y + (size_t)row * y_ld;
    if (row < vox) {
        sol_copy_row(yr, x + (size_t)row * x_ld, n);
    } else if (row < vox + 4) {
        sol_copy_row(yr, reg + (size_t)(row - vox) * reg_ld, n);
    } else {
        constexpr int kVec = (int)(sizeof(uint4) / sizeof(TY));
        if ((n & (kVec - 1)) == 0 && ((uintptr_t)yr & (sizeof(uint4) - 1)) == 0) {
            const int nv = n / kVec;
            uint4* yv = (uint4*)yr;
            for (int i = threadIdx.x; i < nv; i += kT) yv[i] = make_uint4(0, 0, 0, 0);
        } else {
            for (int c = threadIdx.x; c < n; c += kT) stv(yr, c, 0.0f);
        }
    }
}

// A thread a row: its window-local centred, scaled coordinates, or zeros past the voxels.
// Odd layers shift the window by `shift` (space) and `tshift` (time): coordinates are
// taken modulo the window / 5-latent block after adding the shift.
__global__ __launch_bounds__(kT) void sol_pos3_kernel(
    const int* __restrict__ geom, float* __restrict__ y, int win, float scale, int M, int rs,
    int cs, int shift, int tshift) {
    const int m = blockIdx.x * kT + threadIdx.x;
    if (m >= M) return;
    const int frames = geom[0], H = geom[1], W = geom[2];
    float p[3] = { 0.0f, 0.0f, 0.0f };
    if (frames > 0 && H > 0 && W > 0 && m < (int64_t)frames * H * W) {
        const int cc[3] = { (m / (H * W) + tshift) % 5, ((m / W) % H + shift) % win,
                            (m % W + shift) % win };
        const int nn[3] = { 5, win, win };
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            const float qq = ((float)cc[a] + 0.5f) / (float)nn[a];
            p[a] = scale * (2.0f * qq - 1.0f);
        }
    }
    #pragma unroll
    for (int a = 0; a < 3; ++a) y[(size_t)a * rs + (size_t)m * cs] = p[a];
}

__global__ void sol_cu_kernel(const int* __restrict__ geom, int* __restrict__ y) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        y[0] = 0;
        y[1] = geom[0] * geom[1] * geom[2] + 5;
    }
}

// A thread a (pixel, colour): every output frame of the block, the first 3 trimmed.
template <typename TX>
__global__ __launch_bounds__(kT) void sol_stitch_kernel(
    const TX* __restrict__ x, const int* __restrict__ geom, uint8_t* __restrict__ y,
    PixList pl, int S, int pt, int x_ld, int y_ld, int64_t x_rows, int64_t cap) {
    const int frames = geom[0], H = geom[1], W = geom[2];
    if (frames <= 0 || H <= 0 || W <= 0 || pt < 4 || S <= 0) return;
    if ((int64_t)frames * H * W > x_rows) return;
    const int64_t Hp = (int64_t)H * S, Wp = (int64_t)W * S, npx = Hp * Wp;
    const int64_t fout = (int64_t)frames * pt - 3;
    if (fout <= 0 || fout * npx > cap) return;
    const int64_t id = (int64_t)blockIdx.x * kT + threadIdx.x;
    if (id >= npx * 3) return;
    const int c = (int)(id / npx);
    const int64_t px = id % npx;
    const int Y = (int)(px / Wp), X = (int)(px % Wp);
    const int h = Y / S, w = X / S, by = Y % S, bx = X % S;
    for (int64_t k = 0; k < fout; ++k) {
        const int64_t fc = k + 3, t = fc / pt, sub = fc % pt;
        const int64_t row = (t * H + h) * W + w;
        const int64_t col = (int64_t)c * pt * S * S + sub * S * S + by * S + bx;
        float p = ldv(x, row * x_ld + col) * pl.stdv[c] + pl.mean[c];
        p = !(p > 0.0f) ? 0.0f : (p > 1.0f ? 1.0f : p);
        float r = rintf(p * 255.0f);
        r = r < 0.0f ? 0.0f : (r > 255.0f ? 255.0f : r);
        y[(k * npx + px) * y_ld + c] = (uint8_t)r;
    }
}

// Band i's [lo, hi) span of an axis of length n, shifted by `shift` (half a window on odd
// layers): [max(i win - shift, 0), min((i + 1) win - shift, n)).
__device__ __forceinline__ void sol_band(int i, int win, int shift, int n, int* lo, int* hi) {
    *lo = max(i * win - shift, 0);
    *hi = min((i + 1) * win - shift, n);
}

// A workgroup an output row: its (t, h, w) source row in the (t, h, w) + globals layout.
// Windows are (time band, row band, column band); `tshift` splits time into bands of 5
// latents (odd layers: 2, so a block's last two latents window separately). With `globals`
// set, each window segment ends with the 5 global rows copied from the tail of x, so the
// window's q rows also attend to the globals.
template <typename TX, typename TY>
__global__ __launch_bounds__(kT) void sol_perm_kernel(
    const TX* __restrict__ x, const int* __restrict__ geom, TY* __restrict__ y, int n, int win,
    int x_ld, int y_ld, int64_t x_rows, int64_t y_rows, int shift, int tshift, int globals) {
    const int64_t row = blockIdx.x;
    if (row >= y_rows) return;
    const int frames = geom[0], H = geom[1], W = geom[2];
    if (frames <= 0 || H <= 0 || W <= 0) return;
    const int ntb = (frames + tshift + 4) / 5;
    const int nbh = (H + shift + win - 1) / win, nbw = (W + shift + win - 1) / win;
    const int64_t vox = (int64_t)frames * H * W;
    int64_t rem = row, src = -1;
    for (int tb = 0; tb < ntb && src < 0; ++tb) {
        int t0, t1;
        sol_band(tb, 5, tshift, frames, &t0, &t1);
        if (t1 <= t0) continue;
        for (int bi = 0; bi < nbh && src < 0; ++bi) {
            int h0, h1;
            sol_band(bi, win, shift, H, &h0, &h1);
            for (int bj = 0; bj < nbw && src < 0; ++bj) {
                int w0, w1;
                sol_band(bj, win, shift, W, &w0, &w1);
                const int64_t sz = (int64_t)(t1 - t0) * (h1 - h0) * (w1 - w0);
                if (rem < sz) {
                    const int64_t hw = (int64_t)(h1 - h0) * (w1 - w0);
                    const int t = t0 + (int)(rem / hw);
                    const int64_t r = rem % hw;
                    const int h = h0 + (int)(r / (w1 - w0)), w = w0 + (int)(r % (w1 - w0));
                    src = ((int64_t)t * H + h) * W + w;
                } else if (globals && rem < sz + 5) {
                    src = vox + (rem - sz);
                } else {
                    rem -= sz + (globals ? 5 : 0);
                }
            }
        }
    }
    if (src < 0 || src >= x_rows) return;
    sol_copy_row(y + row * y_ld, x + src * x_ld, n);
}

// A workgroup an output (t, h, w) row: its window-major input row. Windows are
// (time band, row band, column band); `tshift` splits time into bands of 5 latents.
// With `globals` set, each window segment carries 5 extra rows after its tokens, skipped here.
template <typename TX, typename TY>
__global__ __launch_bounds__(kT) void sol_unperm_kernel(
    const TX* __restrict__ x, const int* __restrict__ geom, TY* __restrict__ y, int n, int win,
    int x_ld, int y_ld, int64_t x_rows, int64_t y_rows, int shift, int tshift, int globals) {
    const int64_t row = blockIdx.x;
    if (row >= y_rows) return;
    const int frames = geom[0], H = geom[1], W = geom[2];
    if (frames <= 0 || H <= 0 || W <= 0) return;
    if (row >= (int64_t)frames * H * W) return;
    const int t = (int)(row / ((int64_t)H * W));
    const int64_t r = row % ((int64_t)H * W);
    const int h = (int)(r / W), w = (int)(r % W);
    const int tb = (t + tshift) / 5;
    const int bi = (h + shift) / win, bj = (w + shift) / win;
    const int nbh = (H + shift + win - 1) / win, nbw = (W + shift + win - 1) / win;
    int64_t off = 0;
    for (int a = 0; a < tb; ++a) {
        int t0, t1;
        sol_band(a, 5, tshift, frames, &t0, &t1);
        if (t1 <= t0) continue;
        for (int i = 0; i < nbh; ++i) {
            int h0, h1;
            sol_band(i, win, shift, H, &h0, &h1);
            for (int j = 0; j < nbw; ++j) {
                int w0, w1;
                sol_band(j, win, shift, W, &w0, &w1);
                off += (int64_t)(t1 - t0) * (h1 - h0) * (w1 - w0) + (globals ? 5 : 0);
            }
        }
    }
    {
        int t0, t1;
        sol_band(tb, 5, tshift, frames, &t0, &t1);
        for (int i = 0; i < bi; ++i) {
            int h0, h1;
            sol_band(i, win, shift, H, &h0, &h1);
            for (int j = 0; j < nbw; ++j) {
                int w0, w1;
                sol_band(j, win, shift, W, &w0, &w1);
                off += (int64_t)(t1 - t0) * (h1 - h0) * (w1 - w0) + (globals ? 5 : 0);
            }
        }
        int h0, h1;
        sol_band(bi, win, shift, H, &h0, &h1);
        for (int j = 0; j < bj; ++j) {
            int w0, w1;
            sol_band(j, win, shift, W, &w0, &w1);
            off += (int64_t)(t1 - t0) * (h1 - h0) * (w1 - w0) + (globals ? 5 : 0);
        }
    }
    int h0, h1, w0, w1, t0, t1;
    sol_band(bi, win, shift, H, &h0, &h1);
    sol_band(bj, win, shift, W, &w0, &w1);
    sol_band(tb, 5, tshift, frames, &t0, &t1);
    const int64_t src = off + ((int64_t)(t - t0) * (h1 - h0) + (h - h0)) * (w1 - w0) +
                        (w - w0);
    if (src >= x_rows) return;
    sol_copy_row(y + row * y_ld, x + src * x_ld, n);
}

__global__ void sol_wcu_kernel(const int* __restrict__ geom, int* __restrict__ y, int win,
                               int shift, int tshift, int globals, int64_t y_cap) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int frames = geom[0], H = geom[1], W = geom[2];
    if (frames <= 0 || H <= 0 || W <= 0) return;
    const int ntb = (frames + tshift + 4) / 5;
    const int nbh = (H + shift + win - 1) / win, nbw = (W + shift + win - 1) / win;
    int64_t acc = 0;
    int64_t i = 0;
    if (i < y_cap) y[i++] = 0;
    for (int tb = 0; tb < ntb; ++tb) {
        int t0, t1;
        sol_band(tb, 5, tshift, frames, &t0, &t1);
        if (t1 <= t0) continue;
        for (int bi = 0; bi < nbh; ++bi) {
            int h0, h1;
            sol_band(bi, win, shift, H, &h0, &h1);
            for (int bj = 0; bj < nbw; ++bj) {
                int w0, w1;
                sol_band(bj, win, shift, W, &w0, &w1);
                acc += (int64_t)(t1 - t0) * (h1 - h0) * (w1 - w0) + (globals ? 5 : 0);
                if (i < y_cap) y[i++] = (int)acc;
            }
        }
    }
}

// A fused qkv row from per-head [q|k|v] triples to global thirds [q;k;v]: a workgroup a row.
template <typename TX, typename TY>
__global__ __launch_bounds__(kT) void sol_qkv_perm_kernel(
    const TX* __restrict__ x, TY* __restrict__ y, int n, int hd, int nh, int x_ld, int y_ld,
    int64_t x_rows, int64_t y_rows) {
    const int64_t row = blockIdx.x;
    if (row >= y_rows || row >= x_rows) return;
    const TX* xr = x + row * x_ld;
    TY* yr = y + row * y_ld;
    if constexpr (std::is_same<TX, TY>::value) {
        constexpr int kVec = (int)(sizeof(uint4) / sizeof(TY));
        if ((hd & (kVec - 1)) == 0 &&
            (((uintptr_t)xr | (uintptr_t)yr) & (sizeof(uint4) - 1)) == 0) {
            const int hdv = hd / kVec, nv = 3 * nh * hdv;
            const uint4* xv = (const uint4*)xr;
            uint4* yv = (uint4*)yr;
            for (int c = threadIdx.x; c < nv; c += kT) {
                const int h = c / (3 * hdv), rem = c % (3 * hdv);
                const int p = rem / hdv, j = rem % hdv;
                yv[p * nh * hdv + h * hdv + j] = xv[c];
            }
            return;
        }
    }
    for (int c = threadIdx.x; c < n; c += kT) {
        const int h = c / (3 * hd), rem = c % (3 * hd);
        const int p = rem / hd, j = rem % hd;
        stv(yr, p * nh * hd + h * hd + j, ldv(xr, c));
    }
}

// ---------------------------------------------------------------------------- snake_aa
// A thread an output (row, channel) of a sequence: the `k` activations its low-pass filter reads,
// each the upsampled value at that position through SnakeBeta, recomputed per output rather than
// staged (an activation is read by k / ratio outputs). Indices and orders are libref's
// ref_snake_aa: the replicate pad P = k / ratio - 1, the upsampler's crop, the low-pass's left pad
// k / 2 (one less for an even k), each sum in ascending tap.
constexpr int kMaxTaps = 32;

__global__ __launch_bounds__(kT) void snake_aa_kernel(
    const float* __restrict__ x, const float* __restrict__ al, const float* __restrict__ be,
    const float* __restrict__ fu, const float* __restrict__ fd, const int* __restrict__ cu,
    float* __restrict__ y, int n, int R, int k, int lg, int n_seq, int x_ld, int y_ld,
    int64_t cap) {
    __shared__ float sfu[kMaxTaps], sfd[kMaxTaps];
    if ((int)threadIdx.x < k) {
        sfu[threadIdx.x] = fu[threadIdx.x];
        sfd[threadIdx.x] = fd[threadIdx.x];
    }
    __syncthreads();
    const int64_t id = (int64_t)blockIdx.x * kT + threadIdx.x;
    const int r0 = cu[0], r1 = cu[n_seq];
    if (id >= cap || id >= (int64_t)(r1 - r0) * n) return;
    const int row = r0 + (int)(id / n), c = (int)(id % n);
    const int e = seq_of(cu, n_seq, row);
    const int s0 = cu[e], L = cu[e + 1] - s0, o = row - s0;
    const int P = k / R - 1, crop = P * R + (k - R) / 2, pad = k / 2 - (k % 2 == 0 ? 1 : 0);
    const float A = lg ? expf(al[c]) : al[c];
    const float B = lg ? expf(be[c]) : be[c];
    const float ib = 1.0f / (B + 1e-9f);
    const int LR = L * R;
    float acc = 0.0f;
    for (int jt = 0; jt < k; ++jt) {
        const int m = min(max(o * R + jt - pad, 0), LR - 1);
        const int oo = crop + m;
        const int i_lo = oo < k ? 0 : (oo - k) / R + 1;
        const int i_hi = min(oo / R, L + 2 * P - 1);
        float u = 0.0f;
        for (int ii = i_lo; ii <= i_hi; ++ii) {
            const int qrow = min(max(ii - P, 0), L - 1);
            u += sfu[oo - ii * R] * x[(size_t)(s0 + qrow) * x_ld + c];
        }
        u = (float)R * u;
        const float sn = sinf(u * A);
        acc += sfd[jt] * (u + ib * (sn * sn));
    }
    y[(size_t)row * y_ld + c] = acc;
}

inline unsigned blocks_for(int64_t n) { return (unsigned)((n + kT - 1) / kT); }

inline bool is_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }
inline bool is_f32(const RadTensor* t) { return t && t->dtype == RAD_F32; }
inline bool is_i32(const RadTensor* t) { return t && t->dtype == RAD_I32; }

// A row-major operand's row count and pitch, with the pitch a multiple of eight elements so a row
// is read 16 bytes at a time.
inline bool rows8(const RadTensor* t, long long n, long long* rows, long long* ld) {
    if (!t || n <= 0 || (n & 7)) return false;
    *ld = gen_rows_pitch(t, n, rows);
    return *ld >= 0 && !(*ld & 7) && !((uintptr_t)t->data & 15);
}

// A space-separated list of floats kept in f32, as libref's parse_f32_list.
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

__global__ void wan_rope_table(const int32_t* dims, float* table, int64_t rows, int64_t table_ld) {
    using namespace rad_wan_dit;
    int64_t height, width, actual_rows;
    if (!latent_grid(dims, height, width, actual_rows) || actual_rows != rows) return;
    const int64_t row = blockIdx.x;
    const int pair = threadIdx.x;
    const int axis = pair_axis(pair), count = axis == 0 ? time_pairs : spatial_pairs;
    const double inverse = 1.0 / pow(10000.0, (double)pair_in_axis(pair, axis) / count);
    const double angle = coordinate(row, axis, height, width) * inverse;
    float* dst = table + row * table_ld + 2 * pair;
    dst[0] = static_cast<float>(cos(angle));
    dst[1] = static_cast<float>(sin(angle));
}

template<typename T>
__device__ __forceinline__ void wan_turn(T* x, float co, float si) {
    const float re = ldv(x, 0), im = ldv(x, 1);
    stv(x, 0, re * co - im * si);
    stv(x, 1, im * co + re * si);
}

template<typename T>
__global__ __launch_bounds__(kT) void wan_rope(
    T* q, T* k, const float* table, int64_t total, int row_width,
    int64_t q_ld, int64_t k_ld, int64_t table_ld) {
    for (int64_t i = (int64_t)blockIdx.x * kT + threadIdx.x; i < total;
         i += (int64_t)gridDim.x * kT) {
        const int64_t row = i / (row_width / 2);
        const int col = 2 * static_cast<int>(i % (row_width / 2));
        const float* cs = table + row * table_ld + col % rad_wan_dit::head_width;
        wan_turn(q + row * q_ld + col, cs[0], cs[1]);
        wan_turn(k + row * k_ld + col, cs[0], cs[1]);
    }
}

unsigned wan_blocks(int64_t total) {
    const int64_t blocks = (total + kT - 1) / kT;
    return static_cast<unsigned>(blocks > 65535 ? 65535 : blocks);
}

template<typename Out>
__global__ __launch_bounds__(kT) void wan_mod_norm(
    const float* x, const float* time, const float* table, const int32_t* split,
    Out* y, int rows, int n, int group, bool round, float eps, int64_t xp, int64_t tp, int64_t yp) {
    __shared__ float sums[kT / 32];
    const int row = blockIdx.x;
    const int first = split ? *split : rows;
    if (first < 0 || first > rows) return;
    x += row * xp;
    y += row * yp;
    time += row >= first ? tp : 0;
    const bool head = group == -1;
    const float* shift_time = time + (head ? 0 : group * n);
    const float* scale_time = time + (head ? 0 : (group + 1) * n);
    const float* shift_weight = table + (head ? 0 : group * n);
    const float* scale_weight = shift_weight + n;
    float mean = 0.0f;
    for (int c = threadIdx.x; c < n; c += kT) mean += x[c];
    mean = block_sum(mean, sums) / n;
    // Finish consuming the first set of LDS partials before reusing it.
    __syncthreads();
    float variance = 0.0f;
    for (int c = threadIdx.x; c < n; c += kT) {
        const float centered = x[c] - mean;
        variance += centered * centered;
    }
    const float inverse = rsqrtf(block_sum(variance, sums) / n + eps);
    for (int c = threadIdx.x; c < n; c += kT) {
        const float norm = (x[c] - mean) * inverse;
        const float scale = scale_weight[c] + scale_time[c];
        const float shift = shift_weight[c] + shift_time[c];
        stv(y, c, (round ? bfr(norm) : norm) * (1.0f + scale) + shift);
    }
}

__global__ __launch_bounds__(kT) void wan_gated_add(
    float* x, const uint16_t* update, const float* time, const float* table, const int32_t* split,
    int rows, int n, int gate, int64_t xp, int64_t up, int64_t tp) {
    const int first = split ? *split : rows;
    if (first < 0 || first > rows) return;
    const int64_t total = (int64_t)rows * n;
    for (int64_t i = (int64_t)blockIdx.x * kT + threadIdx.x; i < total;
         i += (int64_t)gridDim.x * kT) {
        const int64_t row = i / n, c = i % n;
        float v = bf2f(update[row * up + c]);
        if (gate != -1) {
            const int64_t off = gate * n + c;
            v *= table[off] + time[(row >= first ? tp : 0) + off];
        }
        x[row * xp + c] += v;
    }
}


template<typename Src>
__global__ __launch_bounds__(kT) void wan_unpatch(
    const Src* src, const int* geom, float* dst, int64_t patch_rows, int channels,
    int64_t src_ld, int64_t dst_ld) {
    int64_t height, width, rows;
    if (!rad_wan_dit::latent_grid(geom, height, width, rows) || rows != patch_rows) return;
    const int64_t total = 4 * rows * channels;
    for (int64_t i = (int64_t)blockIdx.x * kT + threadIdx.x; i < total;
         i += (int64_t)gridDim.x * kT) {
        const int64_t row = i / channels, channel = i % channels;
        const int64_t at = rad_wan_dit::unpack_offset(row, channel, height, width, channels, src_ld);
        dst[row * dst_ld + channel] = ldv(src, at);
    }
}


__global__ void wan_vae_frame_cu(const int32_t* geom, int32_t* out, int n) {
    const int i = threadIdx.x;
    int64_t plane = 0;
    if (i < n)
        out[i] = rad_wan_vae::frame_plane(geom, n, plane) ? static_cast<int32_t>(i * plane) : 0;
}

template<bool Temporal>
__global__ __launch_bounds__(kT) void wan_vae_history(
    const uint16_t* x, uint16_t* cache, uint16_t* out, int64_t plane, int64_t frames, int64_t n,
    int64_t x_ld, int64_t h_ld, int64_t y_ld, bool reset) {
    for (int64_t i = (int64_t)blockIdx.x * kT + threadIdx.x; i < plane * n;
         i += (int64_t)gridDim.x * kT)
        rad_wan_vae::history_cell<Temporal>(x, cache, out, i / n, i % n, plane, frames,
                                            x_ld, h_ld, y_ld, reset);
}

__global__ __launch_bounds__(kT) void wan_vae_expand(
    const uint16_t* x, const int32_t* geom, uint16_t* y, int64_t rows, int64_t expanded,
    int cin, int cout, int st, int s, int drop, bool temporal, int64_t x_ld, int64_t y_ld) {
    if (!rad_wan_vae::check_expand_grid(geom, rows, expanded, st, s, drop)) return;
    const int64_t height = geom[1], width = geom[2], total = expanded * cout;
    for (int64_t i = (int64_t)blockIdx.x * kT + threadIdx.x; i < total;
         i += (int64_t)gridDim.x * kT) {
        const int64_t row = i / cout, c = i % cout;
        const int64_t at = rad_wan_vae::expand_offset(row, c, height, width, cin, cout,
                                                      st, s, drop, temporal, x_ld);
        y[row * y_ld + c] = x[at];
    }
}


template <typename TV>
__global__ __launch_bounds__(kT) void flow_unipc_kernel(
    const TV* __restrict__ v, const float* __restrict__ coeff, float* __restrict__ history,
    float* __restrict__ x, const TV* __restrict__ negative, const float* __restrict__ guidance,
    int64_t n, int64_t v_ld, int64_t h_ld, int64_t x_ld, int64_t negative_ld, int64_t total) {
    const int64_t id = static_cast<int64_t>(blockIdx.x) * kT + threadIdx.x;
    if (id >= total) return;
    const int64_t row = id / n;
    const int64_t col = id % n;
    float& sample = x[row * x_ld + col];
    float* hist = history + row * h_ld + col;
    float velocity = ldv(v, row * v_ld + col);
    if (negative) {
        const float unconditioned = ldv(negative, row * negative_ld + col);
        velocity = unconditioned + guidance[0] * (velocity - unconditioned);
    }
    sample = rad_unipc::advance(coeff, sample, velocity, hist[0], hist[n], hist[2 * n]);
}

}  // namespace

// ============================================================== the plugin ABI entry points

#define VID_NEED(x) do { const int _s = (x); if (_s != RAD_OK) return GEN_NO(_s); } while (0)

template <typename T> struct TypeTag { using type = T; };

template <typename Fn>
static int dispatch_f32_bf16(bool f32, Fn&& fn) {
    return f32 ? fn(TypeTag<float>{}) : fn(TypeTag<uint16_t>{});
}

static int rms_mod_launch(const RadArgs* a, RadStream st, int qmode) {
    const RadTensor *y = gen_opt(a, 0), *g = gen_opt(a, 1), *sc = gen_opt(a, 2);
    const RadTensor *w = gen_opt(a, 3), *cu = gen_opt(a, 4), *x = gen_opt(a, 5);
    const RadTensor* q = qmode ? gen_opt(a, 6) : nullptr;
    const RadTensor* qs = qmode ? gen_opt(a, 7) : nullptr;
    const RadTensor* z = gen_opt(a, qmode ? 8 : 6);
    const RadTensor* cm = gen_opt(a, qmode ? 9 : 7);
    if (!sc || !cu || !x || (qmode ? (!q || !qs) : !z)) return GEN_NO(RAD_E_INVAL);
    const bool gated = gen_geti_or(a, "gated", 0) != 0;
    if (gated && (!y || !g)) return GEN_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(sc) || (w && !is_bf16(w)) || !is_i32(cu) ||
        (gated && (!is_bf16(y) || !is_bf16(g))) || (z && !is_bf16(z)) ||
        (qmode && (q->dtype != (qmode >= 2 ? RAD_I8 : RAD_F8E4M3) || qs->dtype != RAD_F32)))
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), grp = qmode ? gen_geti_or(a, "group", 0) : 128;
    if (n <= 0 || (n & 7) || n > (long long)kT * 8 * kRmChunks ||
        (qmode && (n % grp || (grp != 128 && !(qmode == 3 && grp == 256)))))
        return GEN_NO(RAD_E_SHAPE);
    long long rx = 0, xl = 0, ry = 0, yl = 0, rg = 0, gl = 0, rs = 0, sl = 0, rz = 0, zl = 0;
    long long rq = 0, rqs = 0, ql = 0, qsl = 0;
    if (!rows8(x, n, &rx, &xl) || !rows8(sc, 2 * n, &rs, &sl) || !gen_contig(cu) ||
        (w && (!gen_contig(w) || ((uintptr_t)w->data & 15))) ||
        (gated && (!rows8(y, n, &ry, &yl) || !rows8(g, n, &rg, &gl))) ||
        (z && !rows8(z, n, &rz, &zl)))
        return GEN_NO(RAD_E_STRIDE);
    if (qmode) {
        ql = gen_rows_pitch(q, n, &rq);
        qsl = gen_rows_pitch(qs, n / grp, &rqs);
        if (ql < 0 || (ql & 7) || ((uintptr_t)q->data & 7) || qsl < 0) return GEN_NO(RAD_E_STRIDE);
    }
    const long long n_seq = gen_numel(cu) - 1, rows = qmode ? rq : rz;
    if (cm && (!is_i32(cm) || !gen_contig(cm) || gen_numel(cm) < n_seq))
        return GEN_NO(RAD_E_SHAPE);
    if (rows <= 0 || n_seq <= 0 || rx < rows || (!cm && rs < n_seq) || (w && gen_numel(w) < n) ||
        (qmode && rqs < rows) || (gated && (ry < rows || (!cm && rg < n_seq))) || (z && rz < rows))
        return GEN_NO(RAD_E_SHAPE);
    const float eps = (float)gen_getf(a, "eps", 1e-6), wadd = (float)gen_getf(a, "wadd", 0.0);
    const int once = (int)gen_geti_or(a, "norm_once", 0);
    const char* nk = gen_gets(a, "norm");
    const int layer = nk && !std::strcmp(nk, "layer"), none = nk && !std::strcmp(nk, "none");
    if ((nk && !layer && !none && std::strcmp(nk, "rms")) || (none && w)) return GEN_NO(RAD_E_INVAL);
    auto* kern = (qmode == 3 && grp == 256) ? (gated ? rms_mod_kernel<true, 3, 2> : rms_mod_kernel<false, 3, 2>)
               : (qmode == 3) ? (gated ? rms_mod_kernel<true, 3, 1> : rms_mod_kernel<false, 3, 1>)
               : (qmode == 2) ? (gated ? rms_mod_kernel<true, 2, 1> : rms_mod_kernel<false, 2, 1>)
               : (qmode == 1) ? (gated ? rms_mod_kernel<true, 1, 1> : rms_mod_kernel<false, 1, 1>)
               : (gated ? rms_mod_kernel<true, 0, 1> : rms_mod_kernel<false, 0, 1>);
    return gen_emit(st, kern, dim3((unsigned)rows), dim3(kT), 0,
                    gated ? (const uint16_t*)y->data : nullptr,
                    gated ? (const uint16_t*)g->data : nullptr, (const uint16_t*)sc->data,
                    w ? (const uint16_t*)w->data : nullptr, (const int*)cu->data,
                    (uint16_t*)x->data, qmode ? (uint8_t*)q->data : nullptr,
                    qmode ? (float*)qs->data : nullptr, z ? (uint16_t*)z->data : nullptr, (int)n,
                    (int)n_seq, eps, (int)yl, (int)gl, (int)sl, (int)xl, (int)ql, (int)qsl, (int)zl,
                    wadd, once, layer, none, cm ? (const int*)cm->data : nullptr);
}

extern "C" int gen_rad_rms_mod(const RadArgs* a, RadStream s) { return rms_mod_launch(a, s, 0); }
extern "C" int gen_rad_rms_mod_quant_fp8(const RadArgs* a, RadStream s) { return rms_mod_launch(a, s, 1); }
extern "C" int gen_rad_rms_mod_quant_i8(const RadArgs* a, RadStream s) { return rms_mod_launch(a, s, 2); }
extern "C" int gen_rad_rms_mod_had_quant_i8g(const RadArgs* a, RadStream s) { return rms_mod_launch(a, s, 3); }

extern "C" int gen_rad_flow_x0_step(const RadArgs* a, RadStream s) {
    const RadTensor *v = gen_opt(a, 0), *t = gen_opt(a, 1), *sg = gen_opt(a, 2);
    const RadTensor *sgn = gen_opt(a, 3), *x = gen_opt(a, 4);
    if (!v || !t || !sg || !sgn || !x) return GEN_NO(RAD_E_INVAL);
    if (!is_f32(x) || !is_f32(t) || !is_f32(sg) || !is_f32(sgn) || (!is_f32(v) && !is_bf16(v)))
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0);
    long long rx = 0, rv = 0;
    const long long xl = n > 0 ? gen_rows_pitch(x, n, &rx) : -1;
    const long long vl = n > 0 ? gen_rows_pitch(v, n, &rv) : -1;
    if (xl < 0 || vl < 0) return GEN_NO(RAD_E_STRIDE);
    if (rx <= 0 || rv < rx || gen_numel(t) < 1 || gen_numel(sg) < 1 || gen_numel(sgn) < 1)
        return GEN_NO(RAD_E_SHAPE);
    const int64_t total = (int64_t)rx * n;
    return dispatch_f32_bf16(is_f32(v), [&](auto tag) {
        using TV = typename decltype(tag)::type;
        return gen_emit(s, flow_x0_kernel<TV>, dim3(blocks_for(total)), dim3(kT), 0,
                        (const TV*)v->data, (const float*)t->data, (const float*)sg->data,
                        (const float*)sgn->data, (float*)x->data, (int)n, (int)vl, (int)xl, total);
    });
}

extern "C" int gen_rad_flow_res_multistep(const RadArgs* a, RadStream s) {
    const RadTensor *v = gen_opt(a, 0), *x0 = gen_opt(a, 1), *sg = gen_opt(a, 2);
    const RadTensor *rr = gen_opt(a, 3), *hb1 = gen_opt(a, 4), *hb2 = gen_opt(a, 5);
    const RadTensor *ord = gen_opt(a, 6), *x = gen_opt(a, 7);
    if (!v || !x0 || !sg || !rr || !hb1 || !hb2 || !ord || !x) return GEN_NO(RAD_E_INVAL);
    if (!is_f32(x) || !is_f32(x0) || !is_f32(sg) || !is_f32(rr) || !is_f32(hb1) || !is_f32(hb2) ||
        !is_f32(ord) || (!is_f32(v) && !is_bf16(v)))
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0);
    long long rx = 0, rv = 0, rx0 = 0;
    const long long xl = n > 0 ? gen_rows_pitch(x, n, &rx) : -1;
    const long long vl = n > 0 ? gen_rows_pitch(v, n, &rv) : -1;
    const long long x0l = n > 0 ? gen_rows_pitch(x0, n, &rx0) : -1;
    if (xl < 0 || vl < 0 || x0l < 0) return GEN_NO(RAD_E_STRIDE);
    if (rx <= 0 || rv < rx || rx0 < rx || gen_numel(sg) < 1 || gen_numel(rr) < 1 ||
        gen_numel(hb1) < 1 || gen_numel(hb2) < 1 || gen_numel(ord) < 1)
        return GEN_NO(RAD_E_SHAPE);
    const int64_t total = (int64_t)rx * n;
    return dispatch_f32_bf16(is_f32(v), [&](auto tag) {
        using TV = typename decltype(tag)::type;
        return gen_emit(s, flow_rm_kernel<TV>, dim3(blocks_for(total)), dim3(kT), 0,
                        (const TV*)v->data, (float*)x0->data, (const float*)sg->data,
                        (const float*)rr->data, (const float*)hb1->data, (const float*)hb2->data,
                        (const float*)ord->data, (float*)x->data, (int)n, (int)vl, (int)xl,
                        (int)x0l, total);
    });
}

extern "C" int gen_rad_patch_unfold(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *geom = gen_opt(a, 1), *y = gen_opt(a, 2);
    if (!x || !geom || !y) return GEN_NO(RAD_E_INVAL);
    if (!is_f32(x) || !is_f32(y) || !is_i32(geom)) return GEN_NO(RAD_E_DTYPE);
    const long long C = gen_geti_or(a, "C", 0), pt = gen_geti_or(a, "pt", 0);
    const long long ph = gen_geti_or(a, "ph", 0), pw = gen_geti_or(a, "pw", 0);
    ChanList mul{}, add{};
    if (C <= 0 || C > kMaxChan || pt <= 0 || ph <= 0 || pw <= 0 ||
        parse_f32_list(gen_gets(a, "mul"), mul.v, kMaxChan) != C ||
        parse_f32_list(gen_gets(a, "add"), add.v, kMaxChan) != C || gen_numel(geom) < 3)
        return GEN_NO(RAD_E_SHAPE);
    long long rx = 0, ry = 0;
    const long long xl = gen_rows_pitch(x, C * pt * ph * pw, &rx), yl = gen_rows_pitch(y, C, &ry);
    if (xl < 0 || yl < 0 || !gen_contig(geom)) return GEN_NO(RAD_E_STRIDE);
    if (ry <= 0 || rx <= 0) return GEN_NO(RAD_E_SHAPE);
    const int64_t cap = (int64_t)ry * C;
    return gen_emit(s, patch_unfold_kernel, dim3(blocks_for(cap)), dim3(kT), 0,
                    (const float*)x->data, (const int*)geom->data, (float*)y->data, mul, add,
                    (int)C, (int)pt, (int)ph, (int)pw, (int)xl, (int)yl, cap, (int64_t)rx);
}

extern "C" int gen_rad_vtile_gather(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *reg = gen_opt(a, 1), *geom = gen_opt(a, 2);
    const RadTensor* y = gen_opt(a, 3);
    if (!x || !reg || !geom || !y) return GEN_NO(RAD_E_INVAL);
    if ((!is_f32(x) && !is_bf16(x)) || (!is_f32(reg) && !is_bf16(reg)) ||
        (!is_f32(y) && !is_bf16(y)) || !is_i32(geom))
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), tile = gen_geti_or(a, "tile", 0);
    const long long overlap = gen_geti_or(a, "overlap", 0), frames = gen_geti_or(a, "frames", 0);
    const long long period = gen_geti_or(a, "period", 0), n_reg = gen_geti_or(a, "n_reg", 0);
    if (n <= 0 || tile <= 0 || frames <= 0 || n_reg < 0 || overlap < 0 || overlap >= tile ||
        period < frames * tile * tile + n_reg || gen_numel(geom) < 3)
        return GEN_NO(RAD_E_SHAPE);
    long long rx = 0, rr = 0, ry = 0;
    const long long xl = gen_rows_pitch(x, n, &rx), rl = gen_rows_pitch(reg, n, &rr);
    const long long yl = gen_rows_pitch(y, n, &ry);
    if (xl < 0 || rl < 0 || yl < 0 || !gen_contig(geom)) return GEN_NO(RAD_E_STRIDE);
    if (ry <= 0 || rr < n_reg) return GEN_NO(RAD_E_SHAPE);
    return dispatch_f32_bf16(is_f32(x), [&](auto tx) {
        return dispatch_f32_bf16(is_f32(reg), [&](auto tr) {
            return dispatch_f32_bf16(is_f32(y), [&](auto ty) {
                using TX = typename decltype(tx)::type;
                using TR = typename decltype(tr)::type;
                using TY = typename decltype(ty)::type;
                return gen_emit(s, vtile_gather_kernel<TX, TR, TY>, dim3((unsigned)ry), dim3(kT), 0,
                                (const TX*)x->data, (const TR*)reg->data, (const int*)geom->data,
                                (TY*)y->data, (int)n, (int)tile, (int)overlap, (int)frames,
                                (int)period, (int)n_reg, (int)xl, (int)rl, (int)yl, (int64_t)rx);
            });
        });
    });
}

extern "C" int gen_rad_vtile_stitch(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *geom = gen_opt(a, 1), *prev = gen_opt(a, 2);
    const RadTensor* y = gen_opt(a, 3);
    if (!x || !geom || !prev || !y) return GEN_NO(RAD_E_INVAL);
    if ((!is_f32(x) && !is_bf16(x)) || (!is_f32(prev) && !is_bf16(prev)) || y->dtype != RAD_U8 ||
        !is_i32(geom))
        return GEN_NO(RAD_E_DTYPE);
    const long long tile = gen_geti_or(a, "tile", 0), overlap = gen_geti_or(a, "overlap", 0);
    const long long S = gen_geti_or(a, "scale", 0), pt = gen_geti_or(a, "pt", 0);
    const long long skip = gen_geti_or(a, "skip", 0), keep = gen_geti_or(a, "keep", 0);
    const long long blend = gen_geti_or(a, "blend", 0), period = gen_geti_or(a, "period", 0);
    PixList pl{};
    if (tile <= 0 || overlap < 0 || overlap >= tile || S <= 0 || pt <= 0 || skip < 0 ||
        keep <= 0 || blend < 0 || blend > keep || period <= 0 ||
        parse_f32_list(gen_gets(a, "mean"), pl.mean, 3) != 3 ||
        parse_f32_list(gen_gets(a, "std"), pl.stdv, 3) != 3 || gen_numel(geom) < 5)
        return GEN_NO(RAD_E_SHAPE);
    const long long cols = 3 * pt * S * S;
    long long rx = 0, rp = 0, ry = 0;
    const long long xl = gen_rows_pitch(x, cols, &rx), pl_ld = gen_rows_pitch(prev, 3, &rp);
    const long long yl = gen_rows_pitch(y, 3, &ry);
    if (xl < 0 || pl_ld < 0 || yl < 0 || !gen_contig(geom)) return GEN_NO(RAD_E_STRIDE);
    if (ry <= 0 || rx < period) return GEN_NO(RAD_E_SHAPE);
    const int64_t total = (ry / keep) * 3;
    return dispatch_f32_bf16(is_f32(x), [&](auto tx) {
        return dispatch_f32_bf16(is_f32(prev), [&](auto tp) {
            using TX = typename decltype(tx)::type;
            using TP = typename decltype(tp)::type;
            return gen_emit(s, vtile_stitch_kernel<TX, TP>, dim3(blocks_for(total)), dim3(kT), 0,
                            (const TX*)x->data, (const int*)geom->data, (TP*)prev->data,
                            (uint8_t*)y->data, pl, (int)tile, (int)overlap, (int)S, (int)pt,
                            (int)skip, (int)keep, (int)blend, (int)period, (int)xl, (int)pl_ld,
                            (int)yl, (int64_t)ry, (int64_t)rx, (int64_t)rp);
        });
    });
}

extern "C" int gen_rad_vtile_plan(const RadArgs* a, RadStream s) {
    const RadTensor *geom = gen_opt(a, 0), *y = gen_opt(a, 1);
    if (!geom || !y) return GEN_NO(RAD_E_INVAL);
    if (!is_i32(geom) || !is_i32(y)) return GEN_NO(RAD_E_DTYPE);
    const long long M = gen_geti_or(a, "M", 0), tile = gen_geti_or(a, "tile", 0);
    const long long overlap = gen_geti_or(a, "overlap", 0), ratio = gen_geti_or(a, "ratio", 0);
    if (M <= 0 || tile <= 0 || overlap < 0 || overlap >= tile || ratio <= 0 ||
        gen_numel(geom) < 3)
        return GEN_NO(RAD_E_SHAPE);
    long long ry = 0;
    const long long yl = gen_rows_pitch(y, 22, &ry);
    if (yl < 0 || !gen_contig(geom)) return GEN_NO(RAD_E_STRIDE);
    if (ry <= 0 || (M > 0 && ry > M)) return GEN_NO(RAD_E_SHAPE);
    return gen_emit(s, vtile_plan_kernel, dim3(blocks_for(ry * 22)), dim3(kT), 0,
                    (const int*)geom->data, (int*)y->data, (int)tile, (int)overlap, (int)ratio,
                    (int)yl, ry, ry);
}

static int vtile_crop_join_launch(const RadArgs* a, RadStream s, bool is_join) {
    const RadTensor *x = gen_opt(a, 0), *geom = gen_opt(a, 1), *y = gen_opt(a, 2);
    if (!x || !geom || !y) return GEN_NO(RAD_E_INVAL);
    if ((!is_f32(x) && !is_bf16(x)) || x->dtype != y->dtype || !is_i32(geom))
        return GEN_NO(RAD_E_DTYPE);
    const long long M = gen_geti_or(a, "M", 0), tile = gen_geti_or(a, "tile", 0);
    const long long overlap = gen_geti_or(a, "overlap", 0);
    const long long p4 = gen_geti_or(a, is_join ? "n" : "ratio", 0);
    if (M <= 0 || tile <= 0 || overlap < 0 || overlap >= tile || p4 <= 0 || gen_numel(geom) < 3)
        return GEN_NO(RAD_E_SHAPE);
    const long long cols = is_join ? p4 : 3;
    long long rx = 0, ry = 0;
    const long long xl = gen_rows_pitch(x, cols, &rx), yl = gen_rows_pitch(y, cols, &ry);
    if (xl < 0 || yl < 0 || !gen_contig(geom)) return GEN_NO(RAD_E_STRIDE);
    if (ry <= 0 || (M > 0 && ry > M)) return GEN_NO(RAD_E_SHAPE);
    return dispatch_f32_bf16(is_f32(x), [&](auto tag) {
        using T = typename decltype(tag)::type;
        auto* kern = is_join ? vtile_join_kernel<T> : vtile_crop_kernel<T>;
        return gen_emit(s, kern, dim3(blocks_for(ry)), dim3(kT), 0, (const T*)x->data,
                        (const int*)geom->data, (T*)y->data, (int)tile, (int)overlap, (int)p4,
                        (int)xl, (int)yl, ry, rx, ry);
    });
}

extern "C" int gen_rad_vtile_crop(const RadArgs* a, RadStream s) { return vtile_crop_join_launch(a, s, false); }
extern "C" int gen_rad_vtile_join(const RadArgs* a, RadStream s) { return vtile_crop_join_launch(a, s, true); }

extern "C" int gen_rad_grid_pos3(const RadArgs* a, RadStream s) {
    const RadTensor* y = gen_opt(a, 0);
    if (!y) return GEN_NO(RAD_E_INVAL);
    if (!is_f32(y)) return GEN_NO(RAD_E_DTYPE);
    const long long T = gen_geti_or(a, "T", 0), H = gen_geti_or(a, "H", 0);
    const long long W = gen_geti_or(a, "W", 0), period = gen_geti_or(a, "period", 0);
    if (T <= 0 || H <= 0 || W <= 0 || period < T * H * W || y->rank != 2 || y->shape[0] < 3)
        return GEN_NO(RAD_E_SHAPE);
    const long long M = y->shape[1];
    if (M <= 0) return GEN_NO(RAD_E_SHAPE);
    return gen_emit(s, grid_pos3_kernel, dim3(blocks_for(M)), dim3(kT), 0, (float*)y->data, (int)T,
                    (int)H, (int)W, (int)period, (float)gen_getf(a, "scale", 1.0), (int)M,
                    (int)y->stride[0], (int)y->stride[1]);
}

extern "C" int gen_rad_sol_gather(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *reg = gen_opt(a, 1), *geom = gen_opt(a, 2);
    const RadTensor* y = gen_opt(a, 3);
    if (!x || !reg || !geom || !y) return GEN_NO(RAD_E_INVAL);
    if ((!is_f32(x) && !is_bf16(x)) || (!is_f32(reg) && !is_bf16(reg)) ||
        (!is_f32(y) && !is_bf16(y)) || !is_i32(geom))
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0);
    if (n <= 0 || gen_numel(geom) < 3) return GEN_NO(RAD_E_SHAPE);
    long long rx = 0, rr = 0, ry = 0;
    const long long xl = gen_rows_pitch(x, n, &rx), rl = gen_rows_pitch(reg, n, &rr);
    const long long yl = gen_rows_pitch(y, n, &ry);
    if (xl < 0 || rl < 0 || yl < 0 || !gen_contig(geom)) return GEN_NO(RAD_E_STRIDE);
    if (ry < 6 || rr < 4 || rx < 1) return GEN_NO(RAD_E_SHAPE);
    return dispatch_f32_bf16(is_f32(x), [&](auto tx) {
        return dispatch_f32_bf16(is_f32(reg), [&](auto tr) {
            return dispatch_f32_bf16(is_f32(y), [&](auto ty) {
                using TX = typename decltype(tx)::type;
                using TR = typename decltype(tr)::type;
                using TY = typename decltype(ty)::type;
                return gen_emit(s, sol_gather_kernel<TX, TR, TY>, dim3((unsigned)ry), dim3(kT), 0,
                                (const TX*)x->data, (const TR*)reg->data, (const int*)geom->data,
                                (TY*)y->data, (int)n, (int)xl, (int)rl, (int)yl, (int64_t)rx);
            });
        });
    });
}

extern "C" int gen_rad_sol_pos3(const RadArgs* a, RadStream s) {
    const RadTensor *geom = gen_opt(a, 0), *y = gen_opt(a, 1);
    if (!geom || !y) return GEN_NO(RAD_E_INVAL);
    if (!is_f32(y) || !is_i32(geom)) return GEN_NO(RAD_E_DTYPE);
    const long long win = gen_geti_or(a, "win", 16);
    const long long shift = gen_geti_or(a, "shift", 0), tshift = gen_geti_or(a, "tshift", 0);
    if (win <= 0 || shift < 0 || tshift < 0 || gen_numel(geom) < 3 || y->rank != 2 ||
        y->shape[0] < 3)
        return GEN_NO(RAD_E_SHAPE);
    const long long M = y->shape[1];
    if (M <= 0 || !gen_contig(geom)) return GEN_NO(RAD_E_SHAPE);
    return gen_emit(s, sol_pos3_kernel, dim3(blocks_for(M)), dim3(kT), 0, (const int*)geom->data,
                    (float*)y->data, (int)win, (float)gen_getf(a, "scale", 1.0), (int)M,
                    (int)y->stride[0], (int)y->stride[1], (int)shift, (int)tshift);
}

extern "C" int gen_rad_sol_cu(const RadArgs* a, RadStream s) {
    const RadTensor *geom = gen_opt(a, 0), *y = gen_opt(a, 1);
    if (!geom || !y) return GEN_NO(RAD_E_INVAL);
    if (!is_i32(geom) || !is_i32(y)) return GEN_NO(RAD_E_DTYPE);
    if (gen_numel(geom) < 3 || gen_numel(y) < 2 || !gen_contig(geom) || !gen_contig(y))
        return GEN_NO(RAD_E_SHAPE);
    return gen_emit(s, sol_cu_kernel, dim3(1), dim3(1), 0, (const int*)geom->data,
                    (int*)y->data);
}

extern "C" int gen_rad_sol_stitch(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *geom = gen_opt(a, 1), *y = gen_opt(a, 2);
    if (!x || !geom || !y) return GEN_NO(RAD_E_INVAL);
    if ((!is_f32(x) && !is_bf16(x)) || y->dtype != RAD_U8 || !is_i32(geom))
        return GEN_NO(RAD_E_DTYPE);
    const long long S = gen_geti_or(a, "scale", 0), pt = gen_geti_or(a, "pt", 0);
    PixList pl{};
    if (S <= 0 || pt < 4 || parse_f32_list(gen_gets(a, "mean"), pl.mean, 3) != 3 ||
        parse_f32_list(gen_gets(a, "std"), pl.stdv, 3) != 3 || gen_numel(geom) < 3)
        return GEN_NO(RAD_E_SHAPE);
    const long long cols = 3 * pt * S * S;
    long long rx = 0, ry = 0;
    const long long xl = gen_rows_pitch(x, cols, &rx), yl = gen_rows_pitch(y, 3, &ry);
    if (xl < 0 || yl < 0 || !gen_contig(geom)) return GEN_NO(RAD_E_STRIDE);
    if (ry < (pt - 3) * S * S || rx < 6) return GEN_NO(RAD_E_SHAPE);
    /* Each spatial pixel has at least (pt - 3) frames in y and 1 latent row in x (plus 5 globals):
     * bound the launch by min(ry / (pt - 3), (rx - 5) * S * S) * 3. */
    const int64_t max_px = std::min<int64_t>(ry / (pt - 3), (rx - 5) * S * S);
    const int64_t total = std::max<int64_t>(1, max_px * 3);
    return dispatch_f32_bf16(is_f32(x), [&](auto tx) {
        using TX = typename decltype(tx)::type;
        return gen_emit(s, sol_stitch_kernel<TX>, dim3(blocks_for(total)), dim3(kT), 0,
                        (const TX*)x->data, (const int*)geom->data, (uint8_t*)y->data, pl,
                        (int)S, (int)pt, (int)xl, (int)yl, (int64_t)rx, (int64_t)ry);
    });
}

extern "C" int gen_rad_sol_qkv_perm(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *y = gen_opt(a, 1);
    if (!x || !y) return GEN_NO(RAD_E_INVAL);
    if ((!is_f32(x) && !is_bf16(x)) || (!is_f32(y) && !is_bf16(y))) return GEN_NO(RAD_E_DTYPE);
    const long long hd = gen_geti_or(a, "head_dim", 0), nh = gen_geti_or(a, "n_head", 0);
    if (hd <= 0 || nh <= 0 || x->rank < 2 || y->rank < 2) return GEN_NO(RAD_E_SHAPE);
    const long long n = 3 * nh * hd;
    long long rx = 0, ry = 0;
    const long long xl = gen_rows_pitch(x, n, &rx), yl = gen_rows_pitch(y, n, &ry);
    if (xl < 0 || yl < 0) return GEN_NO(RAD_E_STRIDE);
    const long long M = gen_geti_or(a, "M", 0);
    if (M <= 0 || rx < M || ry < M) return GEN_NO(RAD_E_SHAPE);
    return dispatch_f32_bf16(is_f32(x), [&](auto tx) {
        return dispatch_f32_bf16(is_f32(y), [&](auto ty) {
            using TX = typename decltype(tx)::type;
            using TY = typename decltype(ty)::type;
            return gen_emit(s, sol_qkv_perm_kernel<TX, TY>, dim3((unsigned)M),
                            dim3(kT), 0, (const TX*)x->data, (TY*)y->data, (int)n, (int)hd,
                            (int)nh, (int)xl, (int)yl, (int64_t)rx, (int64_t)ry);
        });
    });
}

extern "C" int gen_rad_sol_perm(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *geom = gen_opt(a, 1), *y = gen_opt(a, 2);
    if (!x || !geom || !y) return GEN_NO(RAD_E_INVAL);
    if ((!is_f32(x) && !is_bf16(x)) || (!is_f32(y) && !is_bf16(y)) || !is_i32(geom))
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), win = gen_geti_or(a, "win", 16);
    const long long shift = gen_geti_or(a, "shift", 0), tshift = gen_geti_or(a, "tshift", 0);
    if (n <= 0 || win <= 0 || shift < 0 || shift >= win || tshift < 0 || tshift >= 5 ||
        gen_numel(geom) < 3)
        return GEN_NO(RAD_E_SHAPE);
    long long rx = 0, ry = 0;
    const long long xl = gen_rows_pitch(x, n, &rx), yl = gen_rows_pitch(y, n, &ry);
    if (xl < 0 || yl < 0 || !gen_contig(geom)) return GEN_NO(RAD_E_STRIDE);
    if (rx < 6 || ry <= 0) return GEN_NO(RAD_E_SHAPE);
    return dispatch_f32_bf16(is_f32(x), [&](auto tx) {
        return dispatch_f32_bf16(is_f32(y), [&](auto ty) {
            using TX = typename decltype(tx)::type;
            using TY = typename decltype(ty)::type;
            return gen_emit(s, sol_perm_kernel<TX, TY>, dim3((unsigned)ry), dim3(kT), 0,
                            (const TX*)x->data, (const int*)geom->data, (TY*)y->data, (int)n,
                            (int)win, (int)xl, (int)yl, (int64_t)rx, (int64_t)ry,
                            (int)shift, (int)tshift, (int)gen_geti_or(a, "globals", 0));
        });
    });
}

extern "C" int gen_rad_sol_unperm(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *geom = gen_opt(a, 1), *y = gen_opt(a, 2);
    if (!x || !geom || !y) return GEN_NO(RAD_E_INVAL);
    if ((!is_f32(x) && !is_bf16(x)) || (!is_f32(y) && !is_bf16(y)) || !is_i32(geom))
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), win = gen_geti_or(a, "win", 16);
    const long long shift = gen_geti_or(a, "shift", 0), tshift = gen_geti_or(a, "tshift", 0);
    if (n <= 0 || win <= 0 || shift < 0 || shift >= win || tshift < 0 || tshift >= 5 ||
        gen_numel(geom) < 3)
        return GEN_NO(RAD_E_SHAPE);
    long long rx = 0, ry = 0;
    const long long xl = gen_rows_pitch(x, n, &rx), yl = gen_rows_pitch(y, n, &ry);
    if (xl < 0 || yl < 0 || !gen_contig(geom)) return GEN_NO(RAD_E_STRIDE);
    if (rx <= 0 || ry <= 0) return GEN_NO(RAD_E_SHAPE);
    return dispatch_f32_bf16(is_f32(x), [&](auto tx) {
        return dispatch_f32_bf16(is_f32(y), [&](auto ty) {
            using TX = typename decltype(tx)::type;
            using TY = typename decltype(ty)::type;
            return gen_emit(s, sol_unperm_kernel<TX, TY>, dim3((unsigned)ry), dim3(kT), 0,
                            (const TX*)x->data, (const int*)geom->data, (TY*)y->data, (int)n,
                            (int)win, (int)xl, (int)yl, (int64_t)rx, (int64_t)ry,
                            (int)shift, (int)tshift, (int)gen_geti_or(a, "globals", 0));
        });
    });
}

extern "C" int gen_rad_sol_wcu(const RadArgs* a, RadStream s) {
    const RadTensor *geom = gen_opt(a, 0), *y = gen_opt(a, 1);
    if (!geom || !y) return GEN_NO(RAD_E_INVAL);
    if (!is_i32(geom) || !is_i32(y)) return GEN_NO(RAD_E_DTYPE);
    const long long win = gen_geti_or(a, "win", 16);
    const long long shift = gen_geti_or(a, "shift", 0), tshift = gen_geti_or(a, "tshift", 0);
    if (win <= 0 || shift < 0 || shift >= win || tshift < 0 || tshift >= 5 ||
        gen_numel(geom) < 3 || gen_numel(y) < 2 || !gen_contig(geom) || !gen_contig(y))
        return GEN_NO(RAD_E_SHAPE);
    return gen_emit(s, sol_wcu_kernel, dim3(1), dim3(1), 0, (const int*)geom->data,
                    (int*)y->data, (int)win, (int)shift, (int)tshift,
                    (int)gen_geti_or(a, "globals", 0), (int64_t)gen_numel(y));
}

extern "C" int gen_rad_snake_aa(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *al = gen_opt(a, 1), *be = gen_opt(a, 2);
    const RadTensor *fu = gen_opt(a, 3), *fd = gen_opt(a, 4), *cu = gen_opt(a, 5);
    const RadTensor* y = gen_opt(a, 6);
    if (!x || !al || !be || !fu || !fd || !cu || !y) return GEN_NO(RAD_E_INVAL);
    if (!is_f32(x) || !is_f32(y) || !is_f32(al) || !is_f32(be) || !is_f32(fu) || !is_f32(fd) ||
        !is_i32(cu))
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0), R = gen_geti_or(a, "ratio", 0);
    const long long k = gen_geti_or(a, "k", 0), lg = gen_geti_or(a, "log", 0);
    if (n <= 0 || R <= 0 || k < R || k > kMaxTaps || lg < 0 || lg > 1 || gen_numel(al) < n ||
        gen_numel(be) < n || gen_numel(fu) < k || gen_numel(fd) < k)
        return GEN_NO(RAD_E_SHAPE);
    if (!gen_contig(al) || !gen_contig(be) || !gen_contig(fu) || !gen_contig(fd) || !gen_contig(cu))
        return GEN_NO(RAD_E_STRIDE);
    long long rx = 0, ry = 0;
    const long long xl = gen_rows_pitch(x, n, &rx), yl = gen_rows_pitch(y, n, &ry);
    if (xl < 0 || yl < 0) return GEN_NO(RAD_E_STRIDE);
    const long long n_seq = gen_numel(cu) - 1;
    if (n_seq <= 0 || ry <= 0 || rx < ry) return GEN_NO(RAD_E_SHAPE);
    const int64_t cap = (int64_t)ry * n;
    return gen_emit(s, snake_aa_kernel, dim3(blocks_for(cap)), dim3(kT), 0, (const float*)x->data,
                    (const float*)al->data, (const float*)be->data, (const float*)fu->data,
                    (const float*)fd->data, (const int*)cu->data, (float*)y->data, (int)n, (int)R,
                    (int)k, (int)lg, (int)n_seq, (int)xl, (int)yl, cap);
}

extern "C" int gen_rad_wan_rope_table(const RadArgs* a, RadStream s) {
    using namespace rad_wan_dit;
    const RadTensor *geom = gen_opt(a, 0), *out = gen_opt(a, 1);
    if (!geom || !out) return GEN_NO(RAD_E_INVAL);
    if (gen_geti_or(a, "M", 0) <= 0) return GEN_NO(RAD_E_SHAPE);
    const int64_t rows = out->shape[0];
    if (rows > INT32_MAX) return GEN_NO(RAD_E_SHAPE);
    VID_NEED(check_grid(geom));
    VID_NEED(check_matrix(out, RAD_F32, rows, head_width));
    return gen_emit(s, wan_rope_table, dim3(static_cast<unsigned>(rows)), dim3(pairs), 0,
                    static_cast<const int32_t*>(geom->data), static_cast<float*>(out->data), rows,
                    out->stride[0]);
}

extern "C" int gen_rad_wan_rope(const RadArgs* a, RadStream s) {
    using namespace rad_wan_dit;
    const RadTensor *q = gen_opt(a, 0), *k = gen_opt(a, 1), *table = gen_opt(a, 2);
    if (!q || !k || !table) return GEN_NO(RAD_E_INVAL);
    if (gen_geti_or(a, "M", 0) <= 0) return GEN_NO(RAD_E_SHAPE);
    const int64_t rows = q->shape[0], heads = gen_geti_or(a, "heads", 0);
    if (heads < 1 || heads > 128 || rows > INT32_MAX) return GEN_NO(RAD_E_SHAPE);
    const int width = static_cast<int>(heads * head_width);
    if (q->dtype != RAD_F32 && q->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    VID_NEED(check_matrix(q, q->dtype, rows, width));
    VID_NEED(check_matrix(k, q->dtype, rows, width));
    VID_NEED(check_matrix(table, RAD_F32, rows, head_width));
    const int64_t total = rows * (width / 2);
    return dispatch_f32_bf16(q->dtype == RAD_F32, [&](auto tag) {
        using T = typename decltype(tag)::type;
        return gen_emit(s, wan_rope<T>, dim3(wan_blocks(total)), dim3(kT), 0,
                        static_cast<T*>(q->data), static_cast<T*>(k->data),
                        static_cast<const float*>(table->data), total, width, q->stride[0],
                        k->stride[0], table->stride[0]);
    });
}

extern "C" int gen_rad_wan_mod_norm(const RadArgs* a, RadStream s) {
    using namespace rad_wan_dit;
    const RadTensor *x = gen_opt(a, 0), *time = gen_opt(a, 1), *table = gen_opt(a, 2),
                    *split = gen_opt(a, 3), *y = gen_opt(a, 4);
    if (!x || !time || !table || !y) return GEN_NO(RAD_E_INVAL);
    if (gen_geti_or(a, "M", 0) <= 0) return GEN_NO(RAD_E_SHAPE);
    const int64_t n = gen_geti_or(a, "n", 0), rows = x->shape[0], group = gen_geti_or(a, "group", 0);
    const bool head = group == -1, round = gen_geti_or(a, "round_norm", 0) != 0;
    const float eps = gen_getf(a, "eps", 1e-6);
    if (n < 1 || n > 4096 || rows > INT32_MAX || (group != -1 && group != 0 && group != 3) ||
        !(eps > 0) || !std::isfinite(eps)) return GEN_NO(RAD_E_SHAPE);
    if (y->dtype != RAD_BF16 && y->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    VID_NEED(check_matrix(x, RAD_F32, rows, n));
    VID_NEED(check_matrix(y, y->dtype, rows, n));
    VID_NEED(check_modulation(time, table, split, n, head));
    return dispatch_f32_bf16(y->dtype == RAD_F32, [&](auto tag) {
        using T = typename decltype(tag)::type;
        return gen_emit(s, wan_mod_norm<T>, dim3(static_cast<unsigned>(rows)), dim3(kT), 0,
                        static_cast<const float*>(x->data), static_cast<const float*>(time->data),
                        static_cast<const float*>(table->data),
                        split ? static_cast<const int32_t*>(split->data) : nullptr,
                        static_cast<T*>(y->data), (int)rows, (int)n, (int)group, round, eps,
                        x->stride[0], time->stride[0], y->stride[0]);
    });
}

extern "C" int gen_rad_wan_gated_add(const RadArgs* a, RadStream s) {
    using namespace rad_wan_dit;
    const RadTensor *x = gen_opt(a, 0), *update = gen_opt(a, 1), *time = gen_opt(a, 2),
                    *table = gen_opt(a, 3), *split = gen_opt(a, 4);
    if (!x || !update) return GEN_NO(RAD_E_INVAL);
    if (gen_geti_or(a, "M", 0) <= 0) return GEN_NO(RAD_E_SHAPE);
    const int64_t n = gen_geti_or(a, "n", 0), rows = x->shape[0], gate = gen_geti_or(a, "gate", -1);
    const bool gated = gate != -1;
    if (n < 1 || n > 4096 || rows > INT32_MAX || (gated && gate != 2 && gate != 5))
        return GEN_NO(RAD_E_SHAPE);
    if (gated ? (!time || !table) : (time || table || split)) return GEN_NO(RAD_E_INVAL);
    VID_NEED(check_matrix(x, RAD_F32, rows, n));
    VID_NEED(check_matrix(update, RAD_BF16, rows, n));
    if (gated) VID_NEED(check_modulation(time, table, split, n, false));
    return gen_emit(s, wan_gated_add, dim3(wan_blocks(rows * n)), dim3(kT), 0,
                    static_cast<float*>(x->data), static_cast<const uint16_t*>(update->data),
                    time ? static_cast<const float*>(time->data) : nullptr,
                    table ? static_cast<const float*>(table->data) : nullptr,
                    split ? static_cast<const int32_t*>(split->data) : nullptr, (int)rows, (int)n,
                    (int)gate, x->stride[0], update->stride[0], time ? time->stride[0] : 0);
}

extern "C" int gen_rad_wan_unpatch(const RadArgs* a, RadStream s) {
    using namespace rad_wan_dit;
    const RadTensor *src = gen_opt(a, 0), *geom = gen_opt(a, 1), *out = gen_opt(a, 2);
    if (!src || !geom || !out) return GEN_NO(RAD_E_INVAL);
    if (gen_geti_or(a, "M", 0) <= 0) return GEN_NO(RAD_E_SHAPE);
    const int64_t channels = gen_geti_or(a, "n", 0), rows = src->shape[0];
    if (src->dtype != RAD_F32 && src->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    if (channels < 1 || channels > 1024 ||
        rows < 1 || rows > (int64_t)max_axis * max_axis * max_axis) return GEN_NO(RAD_E_SHAPE);
    VID_NEED(check_grid(geom));
    VID_NEED(check_matrix(src, src->dtype, rows, 4 * channels));
    VID_NEED(check_matrix(out, RAD_F32, 4 * rows, channels));
    return dispatch_f32_bf16(src->dtype == RAD_F32, [&](auto tag) {
        using T = typename decltype(tag)::type;
        return gen_emit(s, wan_unpatch<T>, dim3(wan_blocks(4 * rows * channels)), dim3(kT), 0,
                        static_cast<const T*>(src->data), static_cast<const int*>(geom->data),
                        static_cast<float*>(out->data), rows, static_cast<int>(channels),
                        src->stride[0], out->stride[0]);
    });
}

extern "C" int gen_rad_wan_vae_frame_cu(const RadArgs* a, RadStream s) {
    const RadTensor *geom = gen_opt(a, 0), *y = gen_opt(a, 1);
    if (!geom || !y) return GEN_NO(RAD_E_INVAL);
    if (gen_geti_or(a, "M", 0) <= 0) return GEN_NO(RAD_E_SHAPE);
    VID_NEED(rad_wan_dit::check_grid(geom));
    if (y->dtype != RAD_I32) return GEN_NO(RAD_E_DTYPE);
    if (y->rank != 1 || y->shape[0] < 2 || y->shape[0] > rad_wan_vae::max_chunk_frames + 1)
        return GEN_NO(RAD_E_SHAPE);
    if (y->stride[0] != 1) return GEN_NO(RAD_E_STRIDE);
    return gen_emit(s, wan_vae_frame_cu, dim3(1), dim3(32), 0,
                    static_cast<const int32_t*>(geom->data), static_cast<int32_t*>(y->data),
                    static_cast<int>(y->shape[0]));
}

extern "C" int gen_rad_wan_vae_history(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *history = gen_opt(a, 1), *out = gen_opt(a, 2);
    if (!x || !history || !out) return GEN_NO(RAD_E_INVAL);
    if (gen_geti_or(a, "M", 0) <= 0) return GEN_NO(RAD_E_SHAPE);
    const int64_t mode = gen_geti_or(a, "temporal", 0), reset = gen_geti_or(a, "reset", 0);
    if ((mode != 0 && mode != 1) || (reset != 0 && reset != 1)) return GEN_NO(RAD_E_INVAL);
    int64_t plane, frames;
    VID_NEED(rad_wan_vae::check_history(x, history, out, mode != 0, plane, frames));
    const int64_t n = x->shape[1];
    auto* kern = mode ? wan_vae_history<true> : wan_vae_history<false>;
    return gen_emit(s, kern, dim3(wan_blocks(plane * n)), dim3(kT), 0,
                    static_cast<const uint16_t*>(x->data), static_cast<uint16_t*>(history->data),
                    static_cast<uint16_t*>(out->data), plane, frames, n, x->stride[0],
                    history->stride[0], out->stride[0], reset != 0);
}

extern "C" int gen_rad_wan_vae_expand(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *geom = gen_opt(a, 1), *out = gen_opt(a, 2);
    if (!x || !geom || !out) return GEN_NO(RAD_E_INVAL);
    if (gen_geti_or(a, "M", 0) <= 0) return GEN_NO(RAD_E_SHAPE);
    const int64_t cin = gen_geti_or(a, "cin", 0), cout = gen_geti_or(a, "cout", 0);
    const int64_t st = gen_geti_or(a, "st", 1), spatial = gen_geti_or(a, "s", 1),
                  drop = gen_geti_or(a, "drop", 0), mode = gen_geti_or(a, "temporal", 0);
    if (mode != 0 && mode != 1) return GEN_NO(RAD_E_INVAL);
    VID_NEED(rad_wan_dit::check_grid(geom));
    VID_NEED(rad_wan_vae::check_expand(x, out, cin, cout, st, spatial, drop, mode != 0));
    const int64_t rows = x->shape[0], expanded = out->shape[0];
    return gen_emit(s, wan_vae_expand, dim3(wan_blocks(expanded * cout)), dim3(kT), 0,
                    static_cast<const uint16_t*>(x->data), static_cast<const int32_t*>(geom->data),
                    static_cast<uint16_t*>(out->data), rows, expanded, (int)cin, (int)cout, (int)st,
                    (int)spatial, (int)drop, mode != 0, x->stride[0], out->stride[0]);
}

extern "C" int gen_rad_flow_unipc_step(const RadArgs* a, RadStream s) {
    const RadTensor *v = gen_opt(a, 0), *coeff = gen_opt(a, 1);
    const RadTensor *history = gen_opt(a, 2), *x = gen_opt(a, 3);
    if (!v || !coeff || !history || !x) return GEN_NO(RAD_E_INVAL);
    if ((!is_f32(v) && !is_bf16(v)) || !is_f32(coeff) || !is_f32(history) || !is_f32(x))
        return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(a, "n", 0);
    if (n <= 0 || n > INT32_MAX / 3 || coeff->rank != 1 ||
        coeff->shape[0] != rad_unipc::COUNT) return GEN_NO(RAD_E_SHAPE);
    if (v->rank != 2 || x->rank != 2 || history->rank != 2 ||
        v->shape[1] != n || x->shape[1] != n || history->shape[1] != 3 * n)
        return GEN_NO(RAD_E_SHAPE);
    const int64_t xl = x->stride[0], vl = v->stride[0], hl = history->stride[0];
    if (v->stride[1] != 1 || x->stride[1] != 1 || history->stride[1] != 1 ||
        vl < n || xl < n || hl < 3 * n || coeff->stride[0] != 1)
        return GEN_NO(RAD_E_STRIDE);
    const int64_t rx = x->shape[0];
    if (rx <= 0 || v->shape[0] < rx || history->shape[0] < rx ||
        rx > static_cast<int64_t>(INT32_MAX) * kT / n ||
        rx > (INT64_MAX - n) / xl || rx > (INT64_MAX - n) / vl ||
        rx > (INT64_MAX - 3 * n) / hl)
        return GEN_NO(RAD_E_SHAPE);
    const RadTensor *negative = gen_opt(a, 4), *guidance = gen_opt(a, 5);
    if (bool(negative) != bool(guidance)) return GEN_NO(RAD_E_INVAL);
    int64_t negative_ld = 0;
    if (negative) {
        if (negative->dtype != v->dtype || !is_f32(guidance)) return GEN_NO(RAD_E_DTYPE);
        if (negative->rank != 2 || negative->shape[0] < rx || negative->shape[1] != n ||
            guidance->rank != 1 || guidance->shape[0] != 1) return GEN_NO(RAD_E_SHAPE);
        negative_ld = negative->stride[0];
        if (negative->stride[1] != 1 || negative_ld < n) return GEN_NO(RAD_E_STRIDE);
        if (rx > (INT64_MAX - n) / negative_ld) return GEN_NO(RAD_E_SHAPE);
    }
    const int64_t total = rx * n;
    return dispatch_f32_bf16(is_f32(v), [&](auto tag) {
        using TV = typename decltype(tag)::type;
        return gen_emit(s, flow_unipc_kernel<TV>, dim3(blocks_for(total)), dim3(kT), 0,
                        (const TV*)v->data, (const float*)coeff->data, (float*)history->data,
                        (float*)x->data, negative ? (const TV*)negative->data : nullptr,
                        guidance ? (const float*)guidance->data : nullptr, n, vl, hl, xl,
                        negative_ld, total);
    });
}
