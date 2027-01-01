#pragma once
// r4d_ar_arc2.h: two-rank slot layout and wave-coalesced pack/sum/unpack over the lossless bf16
// chunk codec (r4d_ar_arc.h, ~12.1 bits a value). Shared by the two-rank fused writes
// (r4d_ar_oneshot_2rank_exact.hip) and the fused all-reduce + norm + quant kernels
// (r4d_fused_quant.hip).
//
// A slot holds one coded message of n16 chunks (16-byte words), n16 a multiple of 32:
//
//   packed  u32[3 * n16]   at 0            three dwords a chunk
//   bases   u32[n16 / 32]  at 12 * n16     a base-exponent byte for each group of 8 chunks
//   spill   u32[n16]       behind, 16-byte aligned: the fourth dword of a raw group's chunks
//
// A wave codes 32 consecutive chunks and redistributes the packed dwords among its lanes so each
// store is 128 contiguous bytes. Groups that do not code (subnormal, inf/NaN, or exponent span
// past 14: base byte 0xFF) travel raw in the same layout with their fourth dword in `spill`.
//
// The push check (r4d_ar_seq.h) sums mix(dword, position) over the transmitted dwords across
// separate index spaces for packed, bases and spill.
#include <hip/hip_runtime.h>
#include <cstddef>
#include "r4d_ar_arc.h"
#include "r4d_ar_seq.h"

struct R4dArc2 { unsigned* packed; unsigned* bases; unsigned* spill; };

__host__ __device__ constexpr size_t r4d_arc2_spill_off(long n16) {
  return ((size_t)12 * n16 + (size_t)n16 / 8 + 15) & ~(size_t)15;
}
// Bytes of a coded message of n16 chunks, n16 a multiple of 32.
__host__ __device__ constexpr size_t r4d_arc2_bytes(long n16) {
  return r4d_arc2_spill_off(n16) + (size_t)4 * n16;
}
__device__ __forceinline__ R4dArc2 r4d_arc2_at(const void* p, int n16) {
  char* b = (char*)p;
  return R4dArc2{(unsigned*)b, (unsigned*)(b + (size_t)12 * n16),
                 (unsigned*)(b + r4d_arc2_spill_off(n16))};
}
#define R4D_ARC2_BASES 0x40000000u   // the push check's index spaces of the bases and the spill,
#define R4D_ARC2_SPILL 0x80000000u   // apart from the packed dwords' (under 2^30)

// Code this lane's chunk `v` of the wave's chunks [k0, k0 + 32) into the peer's slot; every lane of
// the wave calls. Returns the lane's share of the push check.
__device__ __forceinline__ unsigned r4d_arc2_put(const R4dArc2& d, int k0, int4 v) {
  const int lane = (int)(threadIdx.x & 31u);
  R4dArcEnc e = r4d_arc_enc(v, true);
  const bool raw = e.base == 0xFFu;      /* uniform over the lane's group of 8 */
  if (raw) { e.w[0] = (unsigned)v.x; e.w[1] = (unsigned)v.y; e.w[2] = (unsigned)v.z; }
  unsigned h = 0u;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int p = 32 * j + lane, sl = p / 3, wi = p - sl * 3;
    const unsigned a0 = r4d_arc_shfl(e.w[0], sl), a1 = r4d_arc_shfl(e.w[1], sl);
    const unsigned a2 = r4d_arc_shfl(e.w[2], sl);
    const unsigned val = wi == 0 ? a0 : wi == 1 ? a1 : a2;
    const unsigned at = 3u * (unsigned)k0 + (unsigned)p;
    d.packed[at] = val;
    h += r4d_archk_mix(val, at);
  }
  const unsigned b0 = r4d_arc_shfl(e.base, 0), b1 = r4d_arc_shfl(e.base, 8);
  const unsigned b2 = r4d_arc_shfl(e.base, 16), b3 = r4d_arc_shfl(e.base, 24);
  if (lane == 0) {
    const unsigned bw = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    d.bases[k0 >> 5] = bw;
    h += r4d_archk_mix(bw, R4D_ARC2_BASES + (unsigned)(k0 >> 5));
  }
  if (raw) {
    d.spill[k0 + lane] = (unsigned)v.w;
    h += r4d_archk_mix((unsigned)v.w, R4D_ARC2_SPILL + (unsigned)(k0 + lane));
  }
  return h;
}
// The reader's share of the push check over the wave's chunks [k0, k0 + 32): the dwords
// r4d_arc2_get is about to load, in the writer's index spaces.
__device__ __forceinline__ unsigned r4d_arc2_sum(const R4dArc2& s, int k0) {
  const int lane = (int)(threadIdx.x & 31u);
  const unsigned bw = s.bases[k0 >> 5];
  unsigned h = lane == 0 ? r4d_archk_mix(bw, R4D_ARC2_BASES + (unsigned)(k0 >> 5)) : 0u;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const unsigned at = 3u * (unsigned)k0 + (unsigned)(32 * j + lane);
    h += r4d_archk_mix(s.packed[at], at);
  }
  if (((bw >> ((lane >> 3) * 8)) & 0xffu) == 0xFFu)
    h += r4d_archk_mix(s.spill[k0 + lane], R4D_ARC2_SPILL + (unsigned)(k0 + lane));
  return h;
}
// This lane's chunk of the wave's chunks [k0, k0 + 32) back from a slot; every lane calls.
__device__ __forceinline__ int4 r4d_arc2_get(const R4dArc2& s, int k0) {
  const int lane = (int)(threadIdx.x & 31u);
  unsigned ld[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) ld[j] = s.packed[3u * (unsigned)k0 + (unsigned)(32 * j + lane)];
  const unsigned base = (s.bases[k0 >> 5] >> ((lane >> 3) * 8)) & 0xffu;
  unsigned w[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int q = 3 * lane + i, sl = q & 31, j = q >> 5;
    const unsigned a0 = r4d_arc_shfl(ld[0], sl), a1 = r4d_arc_shfl(ld[1], sl);
    const unsigned a2 = r4d_arc_shfl(ld[2], sl);
    w[i] = j == 0 ? a0 : j == 1 ? a1 : a2;
  }
  if (base == 0xFFu)
    return make_int4((int)w[0], (int)w[1], (int)w[2], (int)s.spill[k0 + lane]);
  return r4d_arc_dec(w, base);
}
