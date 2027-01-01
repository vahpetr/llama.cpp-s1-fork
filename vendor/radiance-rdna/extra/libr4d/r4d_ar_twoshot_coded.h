#pragma once
// r4d_ar_twoshot_coded.h: the coded two-shot's data movement between its handshakes
// (r4d_ar_twoshot_Nrank_exact.hip, the coded form). Split out so tests/r4d_emu can run it: the
// emulator runs one block at a time and cannot spin on a peer's flag, so the test runs every rank's
// step in turn with the handshakes as barriers between the steps.
//
// The steps are the plain lockstep kernel's, a piece at a time: step 0 pushes piece 0's first hop;
// step 1 + j pushes piece j + 1's first hop, reduces piece j and sends it on, and assembles piece
// j - 1; step pieces + 1 assembles the last piece. Each rank's step s may start once every rank
// has finished step s - 1 (the handshake). A thread codes, reads and writes the same chunks in
// every step, so the in-place form is safe as in the plain kernel.
#include <hip/hip_bf16.h>
#include "r4d_ar_arc.h"

template <int WS>
struct R4dArCodedTs {
  const int4* in;
  int4* out;
  int4* peer[WS - 1];      // each peer's scratch base
  int peer_rank[WS - 1];
  const int4* mine;        // this rank's scratch base
  int off[WS + 1];         // shard s: chunks [off[s], off[s + 1]), whole waves of 32
  int sl;                  // the longest shard: every region is laid out for it
  long slot16;             // slot stride, 16-byte words; slot (parity, source) of a scratch
  int rank, parity, pieces;

  __device__ __forceinline__ int len(int s) const { return off[s + 1] - off[s]; }
  __device__ __forceinline__ R4dArcRegion region(const int4* base, int src, bool b) const {
    const char* p = (const char*)(base + ((long)parity * WS + src) * slot16);
    return r4d_arc_region(p + (b ? r4d_ar_coded_region_bytes(sl) : 0L), sl);
  }

  /* Block b of nb owns shard-local chunks [w0, w1), piece j [w0 + j * pw, ...): whole waves, as in
   * the plain kernel's split of the longest shard. */
  struct Span { int w0, w1, pw; };
  __device__ __forceinline__ Span span(int b, int nb) const {
    int w = (sl + nb - 1) / nb;
    w = (w + 31) & ~31;
    const int w0 = b * w, w1 = w0 + w < sl ? w0 + w : sl;
    int pw = (w + pieces - 1) / pieces;
    pw = (pw + 31) & ~31;
    return Span{w0, w1, pw};
  }

  // A wave's loop over chunks [p0, lim) of a shard, k the thread's chunk: every lane runs every
  // round (the codec's shuffles span the wave), past the end as `valid` false.
  template <class F>
  __device__ __forceinline__ void waves(int p0, int lim, F f) const {
    const int tid = threadIdx.x, nt = blockDim.x, lane = tid & 31;
    for (int k = p0 + tid; k - lane < lim; k += nt) f(k, k - lane, k < lim);
  }

  // Phase 1: my contribution to each peer-owned shard, coded into the owner's region A for me.
  __device__ void push(const Span& sp, int j) const {
    const int p0 = sp.w0 + j * sp.pw, p1 = p0 + sp.pw < sp.w1 ? p0 + sp.pw : sp.w1;
    for (int p = 0; p < WS - 1; ++p) {
      const int owner = peer_rank[p];
      const int4* src = in + off[owner];
      R4dArcRegion dst[1] = {region(peer[p], rank, false)};
      const int lim = p1 < len(owner) ? p1 : len(owner);
      waves(p0, lim, [&](int k, int k0, bool valid) {
        const int4 v = valid ? src[k] : make_int4(0, 0, 0, 0);
        r4d_arc_put<1>(dst, k0, r4d_arc_enc(v, valid), v, valid);
      });
    }
  }
  // My shard's fold (fp32 from 0.0f in ascending rank, my own contribution raw from the input),
  // into my output and, coded once, into every peer's region B for me.
  __device__ void reduce(const Span& sp, int j) const {
    const int p0 = sp.w0 + j * sp.pw, p1 = p0 + sp.pw < sp.w1 ? p0 + sp.pw : sp.w1;
    const int lim = p1 < len(rank) ? p1 : len(rank);
    R4dArcRegion srcA[WS], dstB[WS - 1];
    for (int r = 0; r < WS; ++r) srcA[r] = region(mine, r, false);
    for (int p = 0; p < WS - 1; ++p) dstB[p] = region(peer[p], rank, true);
    const int4* own = in + off[rank];
    int4* my_out = out + off[rank];
    waves(p0, lim, [&](int k, int k0, bool valid) {
      float acc[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
#pragma unroll
      for (int r = 0; r < WS; ++r) {
        const int4 v = r == rank ? (valid ? own[k] : make_int4(0, 0, 0, 0))
                                 : r4d_arc_get(srcA[r], k0, valid);
        const __hip_bfloat16* pv = reinterpret_cast<const __hip_bfloat16*>(&v);
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] += (float)pv[e];
      }
      int4 o;
      __hip_bfloat16* po = reinterpret_cast<__hip_bfloat16*>(&o);
#pragma unroll
      for (int e = 0; e < 8; ++e) po[e] = (__hip_bfloat16)acc[e];
      if (valid) my_out[k] = o;
      r4d_arc_put<WS - 1>(dstB, k0, r4d_arc_enc(o, valid), o, valid);
    });
  }
  // Every peer-owned shard from my region B.
  __device__ void assemble(const Span& sp, int j) const {
    const int p0 = sp.w0 + j * sp.pw, p1 = p0 + sp.pw < sp.w1 ? p0 + sp.pw : sp.w1;
    for (int p = 0; p < WS - 1; ++p) {
      const int owner = peer_rank[p];
      const R4dArcRegion src = region(mine, owner, true);
      int4* dst = out + off[owner];
      const int lim = p1 < len(owner) ? p1 : len(owner);
      waves(p0, lim, [&](int k, int k0, bool valid) {
        const int4 v = r4d_arc_get(src, k0, valid);
        if (valid) dst[k] = v;
      });
    }
  }
  // Step s of 0 .. pieces + 1, as the header describes.
  __device__ void step(const Span& sp, int s) const {
    if (s == 0) { push(sp, 0); return; }
    const int j = s - 1;
    if (j < pieces) {
      if (j + 1 < pieces) push(sp, j + 1);
      reduce(sp, j);
    }
    if (j > 0) assemble(sp, j - 1);
  }
};
