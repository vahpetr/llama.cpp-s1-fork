/* Ported from libr4d/r4d_gemm_bf16x12_nt_m64.hip: the bf16 GEMMs over a bf16x12 weight at M <= 16,
 * any M (skinny) and the prefill band, with the fragment algebra rewritten for gfx11 and the stored
 * weight's planes in natural k order (r3dh_args.h's region comment states the deviation and why:
 * gfx11's WMMA B fragment is a lane's whole 16-wide k run, so natural order IS this part's fragment
 * order; libr4d stores the gfx12 fragment's order, which here would cost a gather per element).
 * Throw tags keep the source's "r4d" wording per the port fidelity precedent; the decode arithmetic
 * (sign-and-mantissa byte, 4-bit exponent offset, block exponent, escape table) is libr4d's. */
// r3dh_gemm_bf16x12_nt_m64.hip - gemm_bf16x12_nt_m16, _m64 and _tiled: the bf16 GEMMs over a
// bf16x12 weight, gfx11.
//
// C[M,N] = A[M,K] @ W[N,K]^T, bf16 in and out, fp32 accumulate, with W in libquant's bf16x12 (a
// bf16 weight in 12.25 bits a value, losslessly; libquant/lq_bf16x12.cpp) as the rows' layout hook
// stores it (r3dh_bf16x12_layout.cpp): four regions of one buffer (r3dh_args.h, r3dh_x12_regions),
// in blocks of 32 along K, per row:
//   E:  1 byte a block, its largest exponent field. 0xFF marks a raw block.
//   SM: 1 byte an element, sign << 7 | mantissa.
//   D:  4 bits an element, E minus its exponent field (0..15).
// A block whose exponent fields span more than 15, or hold an inf or a NaN, is raw: its 32 bf16 sit
// in the escape table, 64 bytes a row, and its 16 D bytes hold its table index in the first four.
// Qwen3.8-27B's trunk weights have no zeros, subnormals or infinities, and 0.133% of their blocks
// are raw.
//
// The order inside a block is the natural k order: element k of a row's block sits at SM byte k,
// its offset at bit 4*(k&1) of D byte k>>1. The gfx11 WMMA B fragment (r3dh_wmma.h: lane l holds
// col l % 16 and k = e of a 16-k step, the whole run in one lane) is built from it directly: for
// k step t (0, 1) and fragment element e (0..15), the element at k = 16t + e is
//   - SM byte 16t + e of the block's 32, so the fragment is four contiguous SM dwords and two D
//     dwords per step, and fragment dword J (elements 2J and 2J+1) takes SM byte pair 2(J&1) of
//     SM dword J>>1 and D byte J&3 of D dword J>>2 -- the same one-shift-and-a-mask decode as
//     libr4d's, at the natural-order bit placements.
// The escape table holds a raw block's 32 bf16 in the same k order, so a raw fragment is two
// contiguous 16-byte loads. Rows are K, K/2 and K/32 bytes in SM, D and E.
//
// The rest is r3dh_gemm_bf16_nt_m64_kernel's: WV column tiles x SK k-splits waves, the same WMMA
// sequence in the same k order, the same LDS reduction in wave order and the same output rounding.
// The B fragments are bit for bit the bf16 weights, so C is byte-identical to gemm_nt_bf16_m64_halo's
// at the same WV, SK and MB. One constraint more: K % (SK * 32) == 0, so a split holds whole blocks.
//
// The prefill row, gemm_bf16x12_nt_tiled, rebuilds the weight in its scratch as the [N][K] bf16
// matrix and runs halo_gemm_bf16_nt_tiled over it, at the split this file's rows take. So its C is
// gemm_nt_bf16_tiled_halo's over the decoded weight at that split, and gemm_bf16x12_nt_m64's at
// any K.
#include "r3dh.h"
#include "r3dh_launch.h"   // R3DH_DYN_LDS: tests/r3dh_emu runs this unit on the host
#include "r3dh_gemm_args.h"
#include "r3dh_gdn_wmma.h"
#include "r3dh_chain.h"
#include <hip/hip_bf16.h>
#include <cstdint>
#include <stdexcept>

#define WAVE32 32
#define R3DH_X12_MAX_M 65536

// The tiled row's fall-through helpers live in libhalo now (halo_gemm_bf16_nt_tiled.hip, declared
// C-linkage in halo.h), compiled into libr3d directly; the extern "C" spellings match.
extern "C" int halo_gemm_bf16_nt_tiled_arm(int M, int N);
extern "C" int halo_gemm_bf16_nt_tiled(long a, long w, long c, int M, int K, int N, int SK, int tile,
                                       long stream);

// Global-address-space pointers, as r3dh_gemm_bf16_nt_m64.hip holds them (a generic pointer makes
// the loads flat_load, which on RDNA also increments dscnt). The 16-byte element is a clang vector,
// not HIP's uint4 struct, which cannot be assigned from an address-space-qualified source.
typedef unsigned int r3dh_x12_u4 __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(1))) const r3dh_x12_u4* r3dh_x12_g16;
typedef __attribute__((address_space(1))) const unsigned long long* r3dh_x12_g8;
typedef __attribute__((address_space(1))) const unsigned char* r3dh_x12_g1;

// r3dh_gemm_bf16_nt_m64.hip's fragU, for the activation: k step `u` of a K-contiguous row -- the
// fragment is the step's whole 16-wide k run, 32 contiguous bytes (r3dh_wmma.h), where libr4d's
// gfx12 form is two 8-byte halves sixteen bytes apart.
typedef unsigned r3dh_x12_u4v __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(1))) const r3dh_x12_u4v* r3dh_x12_gu4;

__device__ __forceinline__ v16bf r3dh_x12_fragA(r3dh_x12_gu4 p, int u) {
  union { r3dh_x12_u4v w[2]; v16bf f; } x;
  x.w[0] = p[2 * u];
  x.w[1] = p[2 * u + 1];
  return x.f;
}

// Fragment dword J (elements 2J and 2J+1 of the 16-wide k step) from the SM dword holding them
// (byte pair 2(J&1) of SM dword J>>1), the step's D dword holding byte J&3, and E2 = E << 7 |
// E << 23. The perm writes each SM byte twice, so one mask keeps a mantissa (bits 0-6) and a sign
// (the copy's bit 7, bit 15). Element 2J's offset is the D byte's low nibble, 2J+1's its high: one
// shift and a mask place each in its half's exponent field. E >= each offset, so no borrow crosses
// the halves.
template <int J>
__device__ __forceinline__ unsigned r3dh_x12_dword(unsigned s, unsigned dq, unsigned e2) {
  constexpr unsigned b = 2 * (J & 1);
  constexpr unsigned sel = b | b << 8 | (b + 1) << 16 | (b + 1) << 24;
  const unsigned t = __builtin_amdgcn_perm(0u, s, sel);
  const unsigned db = (dq >> (8 * (J & 3))) & 0xFFu;
  const unsigned off = ((db & 0xFu) << 7) | ((db >> 4) << 23);
  return (t & 0x807F807Fu) | (e2 - off);
}

__device__ __forceinline__ v16bf r3dh_x12_frag(unsigned s0, unsigned s1, unsigned s2, unsigned s3,
                                                unsigned dq0, unsigned dq1, unsigned e2) {
  union { unsigned w[8]; v16bf f; } x;
  x.w[0] = r3dh_x12_dword<0>(s0, dq0, e2);
  x.w[1] = r3dh_x12_dword<1>(s0, dq0, e2);
  x.w[2] = r3dh_x12_dword<2>(s1, dq0, e2);
  x.w[3] = r3dh_x12_dword<3>(s1, dq0, e2);
  x.w[4] = r3dh_x12_dword<4>(s2, dq1, e2);
  x.w[5] = r3dh_x12_dword<5>(s2, dq1, e2);
  x.w[6] = r3dh_x12_dword<6>(s3, dq1, e2);
  x.w[7] = r3dh_x12_dword<7>(s3, dq1, e2);
  return x.f;
}

// One block's two B fragments (k steps 0 and 1): `sm0`/`sm1` its 32 SM bytes as two 16-byte loads,
// `dd0`/`dd1` its 16 D bytes as two 8-byte loads, `e` the block's E. A raw block reads the escape
// table's entry instead -- its 32 bf16 in k order, two 16-byte loads a step; on Qwen3.8-27B about
// 2% of a wave's blocks have a raw row. The block's first D dword holds the table index (r4d's
// stored form repeats it in all four D dwords so a gfx12 lane half finds it in its own eight bytes;
// the natural order needs no such repetition).
__device__ __forceinline__ void r3dh_x12_block(r3dh_x12_u4 sm0, r3dh_x12_u4 sm1,
                                                unsigned long long dd0, unsigned long long dd1,
                                                unsigned e, const unsigned char* esc,
                                                v16bf& b0, v16bf& b1) {
  const unsigned e2 = e * 0x00800080u;
  b0 = r3dh_x12_frag(sm0.x, sm0.y, sm0.z, sm0.w, (unsigned)dd0, (unsigned)(dd0 >> 32), e2);
  b1 = r3dh_x12_frag(sm1.x, sm1.y, sm1.z, sm1.w, (unsigned)dd1, (unsigned)(dd1 >> 32), e2);
  if (e == 0xFFu) {
    const unsigned idx = (unsigned)dd0;
    r3dh_x12_g16 p = (r3dh_x12_g16)(const r3dh_x12_u4*)(esc + (size_t)idx * 64);
    union { r3dh_x12_u4 u[2]; v16bf f; } r0, r1;
    r0.u[0] = p[0];
    r0.u[1] = p[1];
    r1.u[0] = p[2];
    r1.u[1] = p[3];
    b0 = r0.f;
    b1 = r1.f;
  }
}

// KU is r3dh_gemm_bf16_nt_m64's k-step unroll; an iteration covers KB blocks.
constexpr int KU = 8;
constexpr int KB = KU / 2;

// PRE loads the iteration's activation fragments with its plane loads. Without it LLVM issues each
// block's activation loads after that block's raw-block branch, so an iteration waits on the cache
// four times; with it they cost MT * 32 VGPRs, so it is built for MT <= 2 only (the decode band).
// CHAIN brackets the body with the chained launch's wait and add (r3dh_chain.h), as in
// r3dh_gemm_bf16_nt_m64_body; no block returns early. r3dh_gemm_bf16x12_nt_m64_kernel and
// r3dh_r4dchain_gemm_bf16x12_nt_m64 below wrap it.
template <int MT, bool PRE, bool CHAIN>
__device__ __forceinline__ void r3dh_gemm_bf16x12_nt_m64_body(
    const unsigned short* __restrict__ A, const unsigned char* __restrict__ SM,
    const unsigned char* __restrict__ D, const unsigned char* __restrict__ E,
    const unsigned char* __restrict__ ESC, __hip_bfloat16* __restrict__ C,
    int M, int K, int N, int WV, int SK) {
  if (CHAIN) r3dh_chain_wait();
  R3DH_DYN_LDS(float, red);              // WV*SK*256 floats: one 16x16 tile per (column, split)
  const int tid = threadIdx.x, wave = tid / WAVE32, lane = tid % WAVE32;
  const int col_local = wave / SK, ksplit = wave % SK;
  const int nt = blockIdx.x * WV + col_local;
  const int n0 = nt * 16;
  const int mt0 = blockIdx.y * MT;
  const int Ks = K / SK, nblk = Ks / 32, kbase = ksplit * Ks;

  v8f acc[MT];
#pragma unroll
  for (int i = 0; i < MT; i++) acc[i] = (v8f)(0.f);

  // 32-bit byte offsets for the planes and element offsets for the activation, turned into
  // pointers once, as in r3dh_gemm_bf16_nt_m64. Rows past N re-read the last row (never stored);
  // rowGo clamps them (r3dh_gdn_wmma.h). The planes' row strides are their bytes per row: K, K/2
  // and K/32.
  const unsigned smoff = rowGo((unsigned)K, n0, N - 1, lane) + (unsigned)kbase;
  const unsigned doff = rowGo((unsigned)(K / 2), n0, N - 1, lane) + (unsigned)(kbase / 2);
  const unsigned eoff = rowGo((unsigned)(K / 32), n0, N - 1, lane) + (unsigned)(kbase / 32);
  unsigned aoff[MT];
#pragma unroll
  for (int i = 0; i < MT; i++)
    aoff[i] = rowGo((unsigned)K, (mt0 + i) * 16, M - 1, lane) + (unsigned)kbase;

  if (n0 < N) {
    r3dh_x12_g16 psm = (r3dh_x12_g16)(const r3dh_x12_u4*)(SM + smoff);
    r3dh_x12_g8 pd = (r3dh_x12_g8)(const unsigned long long*)(D + doff);
    r3dh_x12_g1 pe = (r3dh_x12_g1)(E + eoff);
    r3dh_x12_gu4 pa[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) pa[i] = (r3dh_x12_gu4)(const r3dh_x12_u4v*)(A + aoff[i]);
    int b = 0;
    for (; b + KB <= nblk; b += KB) {
      // The iteration's plane loads first, so a raw block's branch cannot hold back the next
      // block's loads. A block is 32 SM bytes, 16 D bytes and one E byte; gfx11's fragment is the
      // whole k run, so every lane reads the block's whole planes (libr4d splits them by lane
      // half, which here would be a gather).
      r3dh_x12_u4 sm[KB][2];
      unsigned long long dd[KB][2];
      unsigned ex[KB];
      v16bf av[PRE ? MT : 1][PRE ? KU : 1];
#pragma unroll
      for (int j = 0; j < KB; j++) {
        sm[j][0] = psm[2 * j];
        sm[j][1] = psm[2 * j + 1];
        dd[j][0] = pd[2 * j];
        dd[j][1] = pd[2 * j + 1];
        ex[j] = pe[j];
      }
      if constexpr (PRE) {
#pragma unroll
        for (int i = 0; i < MT; i++)
#pragma unroll
          for (int u = 0; u < KU; u++) av[i][u] = r3dh_x12_fragA(pa[i], u);
      }
#pragma unroll
      for (int j = 0; j < KB; j++) {
        v16bf b0, b1;
        r3dh_x12_block(sm[j][0], sm[j][1], dd[j][0], dd[j][1], ex[j], ESC, b0, b1);
#pragma unroll
        for (int i = 0; i < MT; i++)
          acc[i] = mma(PRE ? av[i][2 * j] : r3dh_x12_fragA(pa[i], 2 * j), b0, acc[i]);
#pragma unroll
        for (int i = 0; i < MT; i++)
          acc[i] = mma(PRE ? av[i][2 * j + 1] : r3dh_x12_fragA(pa[i], 2 * j + 1), b1, acc[i]);
      }
      psm += 2 * KB;
      pd += 2 * KB;
      pe += KB;
#pragma unroll
      for (int i = 0; i < MT; i++) pa[i] += KU * 2;
    }
    for (; b < nblk; b++) {
      v16bf b0, b1;
      r3dh_x12_block(psm[0], psm[1], pd[0], pd[1], pe[0], ESC, b0, b1);
#pragma unroll
      for (int i = 0; i < MT; i++) acc[i] = mma(r3dh_x12_fragA(pa[i], 0), b0, acc[i]);
#pragma unroll
      for (int i = 0; i < MT; i++) acc[i] = mma(r3dh_x12_fragA(pa[i], 1), b1, acc[i]);
      psm += 2;
      pd += 2;
      pe += 1;
#pragma unroll
      for (int i = 0; i < MT; i++) pa[i] += 4;
    }
  }

  // r3dh_gemm_bf16_nt_m64_kernel's reduction and store, unchanged: one row tile at a time through
  // the LDS, the splits summed in wave order, the gfx11 D mapping's row (accRow, r3dh_gdn_wmma.h).
  const int slot = (col_local * SK + ksplit) * 256;
  const int nthreads = WV * SK * WAVE32;
#pragma unroll
  for (int i = 0; i < MT; i++) {
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; e++) red[slot + e * WAVE32 + lane] = acc[i][e];   // conflict-free
    __syncthreads();
    for (int idx = tid; idx < WV * 256; idx += nthreads) {
      const int col = idx >> 8, off = idx & 255;
      float v = 0.f;
      for (int s = 0; s < SK; s++) v += red[(col * SK + s) * 256 + off];
      const int l = off & 31;
      const int n = (blockIdx.x * WV + col) * 16 + (l & 15);
      const int m = (mt0 + i) * 16 + accRow(l, off >> 5);
      // The language's float-to-bf16 conversion on purpose; the header's f2bf rounds half away
      // from zero.
      if (n < N && m < M) C[(size_t)m * N + n] = (__hip_bfloat16)v;
    }
  }
  if (CHAIN) r3dh_chain_done();
}

template <int MT, bool PRE>
__global__ __launch_bounds__(1024) void r3dh_gemm_bf16x12_nt_m64_kernel(
    const unsigned short* __restrict__ A, const unsigned char* __restrict__ SM,
    const unsigned char* __restrict__ D, const unsigned char* __restrict__ E,
    const unsigned char* __restrict__ ESC, __hip_bfloat16* __restrict__ C,
    int M, int K, int N, int WV, int SK) {
  r3dh_gemm_bf16x12_nt_m64_body<MT, PRE, false>(A, SM, D, E, ESC, C, M, K, N, WV, SK);
}
template <int MT, bool PRE>
__global__ __launch_bounds__(1024) void r3dh_r4dchain_gemm_bf16x12_nt_m64(
    const unsigned short* __restrict__ A, const unsigned char* __restrict__ SM,
    const unsigned char* __restrict__ D, const unsigned char* __restrict__ E,
    const unsigned char* __restrict__ ESC, __hip_bfloat16* __restrict__ C,
    int M, int K, int N, int WV, int SK) {
  r3dh_gemm_bf16x12_nt_m64_body<MT, PRE, true>(A, SM, D, E, ESC, C, M, K, N, WV, SK);
}

// grid = ceil(ceil(N/16)/WV) x ceil(ceil(M/16)/MB) blocks; block = WV*SK waves, as in
// r3dh_gemm_bf16_nt_m64. `pre` picks the PRE form, which exists at MB <= 2. `chain` the chained
// form: the grid covers every row in one launch, so a chained op publishes one completion.
static void x12_launch(long a, long sm, long d, long e, long esc, long c, int M, int K, int N,
                       int WV, int SK, int MB, bool pre, bool chain, long stream) {
  if (M < 1 || M > R3DH_X12_MAX_M)
    throw std::runtime_error("r4d gemm_bf16x12_nt_m64: M out of range");
  if (SK < 1 || K % (SK * 32))
    throw std::runtime_error("r4d gemm_bf16x12_nt_m64: K must be divisible by SK*32");
  if (WV < 1 || WV * SK * WAVE32 > 1024)
    throw std::runtime_error("r4d gemm_bf16x12_nt_m64: threads/block > 1024");
  if (MB < 1 || MB > 4) throw std::runtime_error("r4d gemm_bf16x12_nt_m64: MB must be 1..4");
  if (pre && MB > 2) throw std::runtime_error("r4d gemm_bf16x12_nt_m64: the PRE form is MB <= 2");
  const int ntiles = (N + 15) / 16, mtiles = (M + 15) / 16;
  dim3 grid((ntiles + WV - 1) / WV, (mtiles + MB - 1) / MB), block(WV * SK * WAVE32);
  size_t smem = (size_t)WV * SK * 256 * sizeof(float);
  auto Ap = (const unsigned short*)a;
  auto Sp = (const unsigned char*)sm;
  auto Dp = (const unsigned char*)d;
  auto Ep = (const unsigned char*)e;
  auto Xp = (const unsigned char*)esc;
  auto Cp = (__hip_bfloat16*)c;
  hipStream_t st = (hipStream_t)stream;
#define LAUNCH(MT, PRE)                                                                            \
  hipLaunchKernelGGL((chain ? r3dh_r4dchain_gemm_bf16x12_nt_m64<MT, PRE>                           \
                            : r3dh_gemm_bf16x12_nt_m64_kernel<MT, PRE>),                           \
                     grid, block, smem, st, Ap, Sp, Dp, Ep, Xp, Cp, M, K, N, WV, SK)
  switch (MB * 2 + (pre ? 1 : 0)) {
    case 2: LAUNCH(1, false); break;
    case 3: LAUNCH(1, true); break;
    case 4: LAUNCH(2, false); break;
    case 5: LAUNCH(2, true); break;
    case 6: LAUNCH(3, false); break;
    case 8: LAUNCH(4, false); break;
    default: throw std::runtime_error("r4d gemm_bf16x12_nt_m64: MB unsupported");
  }
#undef LAUNCH
}

// ============================================================== the prefill row's unpack
//
// The weight as the row-major [N][K] bf16 matrix gemm_nt_bf16_tiled_halo reads, one thread a block.
// The regions are row-major with rows of K, K/2 and K/32 bytes and no block crosses a row, so
// block i's planes sit at bytes 32i, 16i and i, and its values at bf16 32i. Its two B fragments
// are r3dh_x12_block's, both k steps; fragment t holds k = 16t .. 16t + 15, so the output's 16
// bf16 of step t are the fragment's 32 bytes, stored as two 16-byte chunks. Three 16-byte loads
// and a byte in, four 16-byte stores out.
typedef __attribute__((address_space(1))) r3dh_x12_u4* r3dh_x12_o16;

__global__ __launch_bounds__(256) void r3dh_bf16x12_unpack_kernel(
    const unsigned char* __restrict__ SM, const unsigned char* __restrict__ D,
    const unsigned char* __restrict__ E, const unsigned char* __restrict__ ESC,
    r3dh_x12_u4* __restrict__ W, unsigned nblk) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nblk) return;
  r3dh_x12_g16 psm = (r3dh_x12_g16)(const r3dh_x12_u4*)(SM + (size_t)i * 32);
  const r3dh_x12_u4 sm0 = psm[0], sm1 = psm[1];
  const r3dh_x12_u4 dd = ((r3dh_x12_g16)(const r3dh_x12_u4*)(D + (size_t)i * 16))[0];
  const unsigned e = ((r3dh_x12_g1)(E + i))[0];
  union { unsigned w[8]; v16bf f; } f[2];   // [k step]
  r3dh_x12_block(sm0, sm1, (unsigned long long)dd.y << 32 | dd.x,
                 (unsigned long long)dd.w << 32 | dd.z, e, ESC, f[0].f, f[1].f);
  r3dh_x12_o16 o = (r3dh_x12_o16)(W + (size_t)i * 4);
  o[0] = r3dh_x12_u4{ f[0].w[0], f[0].w[1], f[0].w[2], f[0].w[3] };
  o[1] = r3dh_x12_u4{ f[0].w[4], f[0].w[5], f[0].w[6], f[0].w[7] };
  o[2] = r3dh_x12_u4{ f[1].w[0], f[1].w[1], f[1].w[2], f[1].w[3] };
  o[3] = r3dh_x12_u4{ f[1].w[4], f[1].w[5], f[1].w[6], f[1].w[7] };
}

// grid = ceil(nblk / 256) blocks of 256 threads. The launch's HIP error.
static int x12_unpack(long sm, long d, long e, long esc, long w, long long nblk, long stream) {
  hipLaunchKernelGGL(r3dh_bf16x12_unpack_kernel, dim3((unsigned)((nblk + 255) / 256)), dim3(256), 0,
                     (hipStream_t)stream, (const unsigned char*)sm, (const unsigned char*)d,
                     (const unsigned char*)e, (const unsigned char*)esc, (r3dh_x12_u4*)w,
                     (unsigned)nblk);
  return (int)hipGetLastError();
}

// ============================================================== the plugin ABI entry points
//
// The operand reader and the split law are r3dh_gemm_args.h's, at the unit of a 32-block. At
// K = 5120, 8704 and 3072 its legal splits are the same at 16 and at 32, so an untuned row runs
// gemm_bf16_nt_m64's untuned splits there and gives its bytes.
extern "C" int r3dh_rad_gemm_bf16x12_m64(const RadArgs* a, RadStream s) {
  GemmOps g;
  int rc = gemm_ops(a, &g, 0);
  if (rc != RAD_OK) return rc;
  // Any other weight would be read as planes it does not hold.
  if (g.b->dtype != R3DH_DT_BF16X12) return R3DH_NO(RAD_E_DTYPE);
  // The kernel's plane offsets are 32-bit: the last weight row has to be addressable.
  if (g.M > R3DH_X12_MAX_M || g.K % R3DH_X12_BLOCK || g.N * g.K >= (1ll << 32))
    return R3DH_NO(RAD_E_SHAPE);
  Cfg c;
  rc = cfg_for(a, g.K, g.M, R3DH_X12_BLOCK, BR_FLAT, &c, (g.N + 15) / 16);  // "K divisible by SK*32"
  if (rc != RAD_OK) return rc;
  bool pre = false;
  switch (r3dh_cfg_bf16x12_form(a)) {
    case 0: pre = c.mb <= 2; break;
    case 1: break;
    case 2:
      // Refused rather than run plain, so a tuner never records a form that did not run.
      if (c.mb > 2) return R3DH_NO(RAD_E_UNSUPPORTED);
      pre = true;
      break;
    default: return R3DH_NO(RAD_E_INVAL);
  }
  // The row's chained form where the core chains it (kChained, r3d_rows.cpp), at decode heights
  // only, as gemm_bf16_nt_m64 (M <= 64): a wider grid's waiting blocks would hold room its
  // predecessor needs. A plain launch on a chained row is safe, since the backend chains a packet
  // by its kernel's name. A launch from outside the engine carries no record, so the chained form
  // runs as the plain one there.
  const bool chain = r3dh_geti_or(a, "chain", 0) != 0 && g.M <= 64;
  const R3dhX12Regions rg = r3dh_x12_regions(g.N, g.K, 0);
  const long w = r3dh_addr(g.b);
  R3DH_TRY("gemm_bf16x12_nt_m64",
      x12_launch(r3dh_addr(g.a), w + rg.sm, w + rg.d, w + rg.e, w + rg.esc, r3dh_addr(g.y),
                 (int)g.M, (int)g.K, (int)g.N, c.wv, c.sk, c.mb, pre, chain,
                 (long)(uintptr_t)s));
  return RAD_OK;
}

// The M <= 16 band's row, as gemm_nt_bf16_m16_halo is gemm_nt_bf16_m64_halo's: the same launch
// under its own tuning entry.
extern "C" int r3dh_rad_gemm_bf16x12_m16(const RadArgs* a, RadStream s) {
  return r3dh_rad_gemm_bf16x12_m64(a, s);
}

// The prefill band's row: the weight unpacked into the op's scratch, then gemm_nt_bf16_tiled_halo
// over it at the split gemm_bf16x12_nt_m64 takes untuned (the law at the unit of a 32-block), so
// the two packed rows agree at any K. At K = 5120, 8704 and 3072 that is the tiled row's own
// split, so an untuned prefill gives the bf16 row's bytes. Whatever the tiled launcher would
// refuse is refused before the unpack runs.
extern "C" int r3dh_rad_gemm_bf16x12_tiled(const RadArgs* a, RadStream s) {
  GemmOps g;
  int rc = gemm_ops(a, &g, 0);
  if (rc != RAD_OK) return rc;
  if (g.b->dtype != R3DH_DT_BF16X12) return R3DH_NO(RAD_E_DTYPE);
  // The tiled kernel's 64-deep K tile and 32-bit element offsets, and the unpack's block index.
  if (g.K < 64 || g.K % 64 || g.M * g.K >= (1ll << 32) || g.N * g.K >= (1ll << 32))
    return R3DH_NO(RAD_E_SHAPE);
  if (!a->scratch || a->scratch_bytes < 2 * g.N * g.K) return R3DH_NO(RAD_E_SCRATCH);
  if (!r3dh_aligned(a->scratch, 16)) return R3DH_NO(RAD_E_ALIGN);
  Cfg c;
  rc = cfg_for(a, g.K, g.M, R3DH_X12_BLOCK, BR_FLAT, &c, (g.N + 15) / 16);
  if (rc != RAD_OK) return rc;
  int tile = (int)r3dh_geti_or(a, "tile", 0);
  if (tile == 0) tile = halo_gemm_bf16_nt_tiled_arm((int)g.M, (int)g.N);
  if (tile != 1 && tile != 2) return R3DH_NO(RAD_E_SHAPE);
  const R3dhX12Regions rg = r3dh_x12_regions(g.N, g.K, 0);
  const long w = r3dh_addr(g.b), wb = (long)(uintptr_t)a->scratch, st = (long)(uintptr_t)s;
  if (x12_unpack(w + rg.sm, w + rg.d, w + rg.e, w + rg.esc, wb, g.N * (g.K / R3DH_X12_BLOCK), st))
    return R3DH_NO(RAD_E_DEVICE);
  const int e = halo_gemm_bf16_nt_tiled(r3dh_addr(g.a), wb, r3dh_addr(g.y), (int)g.M, (int)g.K,
                                        (int)g.N, c.sk, tile, st);
  return e == 0 ? RAD_OK : R3DH_NO(e < 0 ? RAD_E_SHAPE : RAD_E_DEVICE);
}

// The op's scratch: the weight in bf16, N x K x 2 bytes, at any row count. Qwen3.8-27B's gate|up at
// TP2 (17408 x 5120) takes the most, 170 MiB.
extern "C" int64_t r3dh_rad_gemm_bf16x12_tiled_scratch(const RadArgs* a) {
  const long long N = r3dh_geti_or(a, "N", 0), K = r3dh_geti_or(a, "K", 0);
  return N > 0 && K > 0 ? (int64_t)(2 * N * K) : 0;
}