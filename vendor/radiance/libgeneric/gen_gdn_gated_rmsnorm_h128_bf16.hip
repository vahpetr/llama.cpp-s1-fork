// gen_gdn_gated_rmsnorm_h128_bf16.hip -- the gated RMS norm a gated-delta-net layer applies to its own
// output before the output projection:
//
//     out[r][d] = x[r][d] . rsqrt(mean_d(x[r][:]^2) + eps) . w[d] . act(z[r][d])
//
// one row per (token, head), 128 wide. Replaces FLA's `rmsnorm_fn` (mamba/ops/layernorm_gated).
//
// A separate kernel because the chunked scan's workgroup owns only 64 of a row's 128 v channels
// (BV=64; 128 would leave 24 workgroups on 64 CUs). The decode recurrent update owns whole rows and
// fuses this into its epilogue (gen_gdn_recurrent_update_k128_v128_bf16_fp32state.hip).
//
// One wave per row, four channels per lane: a barrier-free five-shuffle reduction, and one 8-byte
// access per lane for each load and the store.
#include <hip/hip_runtime.h>
#include "gen_chain.h"
#include "gen_common.h"

#define GN_D    128             // channels per row
#define GN_DPL    4             // channels per lane
#define GN_NW     8             // rows in flight per workgroup

__device__ __forceinline__ float gn_act(float z, int kind) {
  const float s = 1.0f / (1.0f + __expf(-z));
  return kind ? s : z * s;      // 1 = sigmoid, 0 = silu / swish
}

template <int ACT>
__device__ __forceinline__
void gen_gdn_gated_rmsnorm_body(const unsigned short* __restrict__ x,
                                const unsigned short* __restrict__ z,
                                const float* __restrict__ w,
                                unsigned short* __restrict__ o,
                                long rows, long xrow, long zrow, long orow,
                                long zheads, long ztok, float eps)
{
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const long r = (long)blockIdx.x * GN_NW + warp;
  if (r >= rows) return;
  const int d0 = lane * GN_DPL;
  // The gate may be a column view of a fused [q|k|v|z] projection: within a token the `zheads`
  // gate rows are `zrow` apart and the next token is `ztok` away. zheads <= 0 is the flat case.
  const long zoff = zheads > 0 ? (r / zheads) * ztok + (r % zheads) * zrow : r * zrow;

  const ushort4 xv = *(const ushort4*)(x + r * xrow + d0);
  float v[GN_DPL] = {bf2f(xv.x), bf2f(xv.y), bf2f(xv.z), bf2f(xv.w)};

  float ss = 0.0f;
#pragma unroll
  for (int c = 0; c < GN_DPL; ++c) ss += v[c] * v[c];
  ss = gen_wave_sum32(ss);
  const float scale = __frsqrt_rn(ss * (1.0f / GN_D) + eps);

  const ushort4 zv = *(const ushort4*)(z + zoff + d0);
  const float zz[GN_DPL] = {bf2f(zv.x), bf2f(zv.y), bf2f(zv.z), bf2f(zv.w)};
  const float4 ww = *(const float4*)(w + d0);
  const float wv[GN_DPL] = {ww.x, ww.y, ww.z, ww.w};

  unsigned short out[GN_DPL];
#pragma unroll
  for (int c = 0; c < GN_DPL; ++c)
    out[c] = gen_f2bf(v[c] * scale * wv[c] * gn_act(zz[c], ACT));
  *(ushort4*)(o + r * orow + d0) = make_ushort4(out[0], out[1], out[2], out[3]);
}

template <int ACT, class CH = GenUnchained>
__global__ __launch_bounds__(GN_NW * 32)
void gen_gdn_gated_rmsnorm_kernel(const unsigned short* __restrict__ x,
                                  const unsigned short* __restrict__ z,
                                  const float* __restrict__ w,
                                  unsigned short* __restrict__ o,
                                  long rows, long xrow, long zrow, long orow,
                                  long zheads, long ztok, float eps)
{
  if constexpr (CH::on) gen_chain_wait();
  gen_gdn_gated_rmsnorm_body<ACT>(x, z, w, o, rows, xrow, zrow, orow, zheads, ztok, eps);
  if constexpr (CH::on) gen_chain_done();
}

static int gen_gdn_gated_rmsnorm_emit(const void* x, const void* z, const void* w,
                                      void* o, long rows, long xrow, long zrow,
                                      long orow, long zheads, long ztok, int width,
                                      float eps, int act, void* stream, bool chain)
{
  if (width != GN_D) return -1;
  dim3 grid((unsigned)((rows + GN_NW - 1) / GN_NW)), blk(GN_NW * 32);
  auto* kern = act ? (chain ? gen_gdn_gated_rmsnorm_kernel<1, r4dchain>
                            : gen_gdn_gated_rmsnorm_kernel<1, GenUnchained>)
                   : (chain ? gen_gdn_gated_rmsnorm_kernel<0, r4dchain>
                            : gen_gdn_gated_rmsnorm_kernel<0, GenUnchained>);
  return gen_emit((RadStream)stream, kern, grid, blk, 0,
                  (const unsigned short*)x, (const unsigned short*)z, (const float*)w,
                  (unsigned short*)o, rows, xrow, zrow, orow, zheads, ztok, eps) == RAD_OK ? 0 : -1;
}

extern "C" int gen_gdn_gated_rmsnorm_h128_bf16(const void* x, const void* z, const void* w,
                                               void* o, long rows, long xrow, long zrow,
                                               long orow, long zheads, long ztok, int width,
                                               float eps, int act, void* stream)
{
  return gen_gdn_gated_rmsnorm_emit(x, z, w, o, rows, xrow, zrow, orow, zheads, ztok,
                                    width, eps, act, stream, false);
}

// ============================================================== the plugin ABI entry points
// Shared operand helpers: gen_gdn_args.h.
/* ------------------------------------------------------------------ gated rms norm */

enum { GN_X = 0, GN_Z, GN_W, GN_O };

static inline long long gn_row_pitch(const RadTensor* t, long long width) {
    if (!t || t->rank < 1) return -1;
    if (t->shape[t->rank - 1] == width) {
        if (t->stride[t->rank - 1] != 1) return -1;
        return t->rank >= 2 ? t->stride[t->rank - 2] : width;
    }
    return gen_contig(t) ? width : -1;
}

extern "C" int gen_rad_gdn_gated_rmsnorm(const RadArgs* a, RadStream s) {
    const RadTensor* x = gen_opt(a, GN_X);
    const RadTensor* z = gen_opt(a, GN_Z);
    const RadTensor* w = gen_opt(a, GN_W);
    const RadTensor* o = gen_opt(a, GN_O);
    /* bf16 x, z, out; fp32 weight. */
    GEN_DT(x, RAD_BF16); GEN_DT(z, RAD_BF16); GEN_DT(o, RAD_BF16); GEN_DT(w, RAD_F32);
    if (!x || !z || !w || !o) return GEN_NO(RAD_E_INVAL);
    if (x->rank < 2 || z->rank < 2 || o->rank < 2) return GEN_NO(RAD_E_SHAPE);

    if (!gen_contig(w)) return GEN_NO(RAD_E_STRIDE);

    /* One row is one (token, head). x and out are [tokens, heads, channels] (rank 3, as the chunk
     * scan requires) while the gate may be the flat [tokens, heads*channels] projection. So the
     * width comes from `channels` (or x's last axis), the row count from x, and each operand's
     * pitch between consecutive (token, head) rows is read per its shape. */
    const long long width = gen_geti_or(a, "channels", x->shape[x->rank - 1]);
    if (width <= 0 || gen_numel(x) % width) return GEN_NO(RAD_E_SHAPE);
    const long long rows = gen_numel(x) / width;
    if (gen_numel(z) < rows * width || gen_numel(o) < rows * width) return GEN_NO(RAD_E_SHAPE);

    const long long xrow = gn_row_pitch(x, width);
    const long long orow = gn_row_pitch(o, width);
    if (xrow < 0 || orow < 0) return GEN_NO(RAD_E_STRIDE);

    /* The gate may also be a column slice of a wider [q|k|v|z] row (fp8 delta net): heads are
     * `width` apart within a token and tokens are the slice's stride apart, so the kernel also
     * takes the head count. zheads stays 0 for the flat layouts. */
    long long zrow = gn_row_pitch(z, width), zheads = 0, ztok = 0;
    if (zrow < 0 && z->rank == 2 && z->stride[1] == 1 && z->shape[1] % width == 0) {
        zheads = z->shape[1] / width;
        ztok   = z->stride[0];
        zrow   = width;
        /* The gate's head count must divide the row count and match x's head axis if it has one;
         * a mismatch would silently interleave rows. */
        if (zheads <= 0 || rows % zheads) return GEN_NO(RAD_E_SHAPE);
        if (x->rank >= 3 && x->shape[x->rank - 2] != zheads) return GEN_NO(RAD_E_SHAPE);
    }
    if (zrow < 0) return GEN_NO(RAD_E_STRIDE);

    const float eps = (float)gen_getf(a, "eps", 1e-6);
    /* "silu" (0) or "sigmoid" (1). */
    const int   act = gen_act_code(a, "act", nullptr, -1);
    if (act != 0 && act != 1) return GEN_NO(RAD_E_INVAL);

    const bool chain = gen_geti_or(a, "chain", 0) != 0 && x->shape[0] <= 64;
    return GEN_RAW(gen_gdn_gated_rmsnorm_emit(x->data, z->data, w->data, o->data,
                                              (long)rows, (long)xrow, (long)zrow,
                                              (long)orow, (long)zheads, (long)ztok,
                                              (int)width, eps, act, s, chain));
}

