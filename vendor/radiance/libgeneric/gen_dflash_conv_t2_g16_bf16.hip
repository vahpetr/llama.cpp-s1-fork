#include "gen_common.h"
// DFlash2 grouped dynamic depthwise convolution, fused.
//
// Device math is in gen_dflash_conv_body.h (HIP-header-free for standalone ISA review).
#include <hip/hip_runtime.h>
#include "gen_dflash_conv_body.h"
#include "gen_chain.h"

#define DFC_THREADS 128
#define DFC_VEC     8      // bf16 lanes per thread: one dwordx4 in and one out

template <int TAPS, int GROUP>
__global__ __launch_bounds__(DFC_THREADS) void gen_dflash_conv_kernel(
    const gen_u16* __restrict__ x, const gen_u16* __restrict__ delta,
    const gen_u16* __restrict__ base, gen_u16* __restrict__ out,
    int H, int dpitch, int NG, int vpr, int blockmask)
{
  const int hv = blockIdx.x * DFC_THREADS + threadIdx.x;
  gen_dflash_conv_body<TAPS, GROUP>(x, delta, base, out, H, dpitch, NG, vpr,
                                    blockmask, blockIdx.y, hv);
}

// The chained form (r4d_chain.h): the body returns for lanes past the row, the block still adds.
template <int TAPS, int GROUP>
__global__ __launch_bounds__(DFC_THREADS) void r4dchain_dflash_conv(
    const gen_u16* __restrict__ x, const gen_u16* __restrict__ delta,
    const gen_u16* __restrict__ base, gen_u16* __restrict__ out,
    int H, int dpitch, int NG, int vpr, int blockmask)
{
  gen_chain_wait_vec();
  const int hv = blockIdx.x * DFC_THREADS + threadIdx.x;
  gen_dflash_conv_body<TAPS, GROUP>(x, delta, base, out, H, dpitch, NG, vpr,
                                    blockmask, blockIdx.y, hv);
  gen_chain_done();
}

// x     [T, H]        bf16, row pitch H
// delta [T, taps, NG] bf16, row pitch dpitch: a slice of the [T, 2, taps, NG] kernel projection,
//                     so dpitch is 2*taps*NG. The packed pitch (taps*NG) would silently read the
//                     other half's coefficients.
// base  [taps, H]     bf16, contiguous
// out   [T, H]        bf16. Must not alias x: tap 1 of row t reads input row t-1.
static int dflash_conv_launch(const void* x, const void* delta, const void* base, void* out,
                              int T, int H, int dpitch, int NG, int taps, int group,
                              int block_size, void* stream, bool chain);
extern "C" int gen_dflash_conv_t2_g16_bf16(
    const void* x, const void* delta, const void* base, void* out,
    int T, int H, int dpitch, int NG, int taps, int group, int block_size, void* stream)
{
  return dflash_conv_launch(x, delta, base, out, T, H, dpitch, NG, taps, group, block_size,
                            stream, false);
}
/* `chain`: the chained form at decode heights (gen_rad_dflash_conv passes the row's parameter). */
static int dflash_conv_launch(const void* x, const void* delta, const void* base, void* out,
                              int T, int H, int dpitch, int NG, int taps, int group,
                              int block_size, void* stream, bool chain)
{
  if ((taps != 2 && taps != 4) || group != 16) return -1;
  if (H % (group * DFC_VEC) || NG != H / group) return -1;
  if (block_size < 1 || (block_size & (block_size - 1))) return -1;  // body masks: pow2 only
  if (T <= 0) return 0;

  const int vpr = H / DFC_VEC;
  dim3 grid((vpr + DFC_THREADS - 1) / DFC_THREADS, T), blk(DFC_THREADS);
  const bool ch = chain && T <= 64;
  if (taps == 4) {
    hipLaunchKernelGGL((ch ? r4dchain_dflash_conv<4, 16> : gen_dflash_conv_kernel<4, 16>),
                       grid, blk, 0, (hipStream_t)stream,
                       (const gen_u16*)x, (const gen_u16*)delta, (const gen_u16*)base,
                       (gen_u16*)out, H, dpitch, NG, vpr, block_size - 1);
  } else {
    hipLaunchKernelGGL((ch ? r4dchain_dflash_conv<2, 16> : gen_dflash_conv_kernel<2, 16>),
                       grid, blk, 0, (hipStream_t)stream,
                       (const gen_u16*)x, (const gen_u16*)delta, (const gen_u16*)base,
                       (gen_u16*)out, H, dpitch, NG, vpr, block_size - 1);
  }
  return (int)hipGetLastError();
}

// ============================================================== the plugin ABI entry points
// Shared operand helpers: r4d_gdn_args.h.
/* ------------------------------------------------------------------ dflash conv */

enum { DC_X = 0, DC_DELTA, DC_BASE, DC_OUT };

extern "C" int gen_rad_dflash_conv(const RadArgs* a, RadStream s) {
    const RadTensor* x  = gen_opt(a, DC_X);
    const RadTensor* d  = gen_opt(a, DC_DELTA);
    const RadTensor* bs = gen_opt(a, DC_BASE);
    const RadTensor* o  = gen_opt(a, DC_OUT);
    if (!x || !d || !bs || !o) return GEN_NO(RAD_E_INVAL);
    if (x->rank != 2 || o->rank != 2 || d->rank < 2) return GEN_NO(RAD_E_SHAPE);
    if (!gen_contig(x) || !gen_contig(o) || !gen_contig(bs)) return GEN_NO(RAD_E_STRIDE);

    /* out must not overlap x (the kernel reads x while writing out); nothing downstream checks it. */
    const long long T = x->shape[0];
    const long long H = x->shape[1];
    if (o->shape[0] != T || o->shape[1] != H) return GEN_NO(RAD_E_SHAPE);
    const size_t x_bytes = (size_t)T * (size_t)H * 2u;
    const uintptr_t x_lo = (uintptr_t)x->data, o_lo = (uintptr_t)o->data;
    if (x_lo < o_lo + x_bytes && o_lo < x_lo + x_bytes) return GEN_NO(RAD_E_INVAL);

    /* delta is a slice of the [T, 2, taps, NG] projection: its row pitch (from stride[0]) is
     * 2*taps*NG, not the slice width. */
    const long long dpitch = gen_row_pitch(d);
    if (dpitch < 0) return GEN_NO(RAD_E_STRIDE);

    const int taps  = (int)gen_geti_or(a, "taps", 2);
    const int group = (int)gen_geti_or(a, "group_size", 16);
    const int NG    = (int)gen_geti_or(a, "NG", 0);
    const int bsz   = (int)gen_geti_or(a, "block_size", 0);
    if (NG <= 0 || bsz <= 0) return GEN_NO(RAD_E_INVAL);
    /* The kernel masks with block_size-1, so block_size must be a power of two; a row constraint
     * cannot express that, so it is checked here. */
    if (bsz & (bsz - 1)) return GEN_NO(RAD_E_INVAL);
    if (dpitch != 2LL * taps * NG) return GEN_NO(RAD_E_STRIDE);

    return GEN_RAW(dflash_conv_launch(x->data, d->data, bs->data, o->data, (int)T,
                                      (int)H, (int)dpitch, NG, taps, group, bsz, s,
                                      gen_geti_or(a, "chain", 0) != 0));
}

