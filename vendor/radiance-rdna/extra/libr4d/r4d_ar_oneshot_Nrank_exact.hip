// r4d_ar_oneshot_Nrank_exact.hip: r4d_ar_oneshot_3rank_exact, r4d_ar_oneshot_4rank_exact,
// r4d_ar_oneshot_8rank_exact -- one-shot P2P push all-reduce, 3, 4 or 8 ranks, gfx1201. WS is
// compile-time; the 2-rank kernel has its own file.
//
// Per-block handshake: block b waits only on the peers' block b, so push and reduce overlap.
// Scratch slot per (parity, source), flag per (block, source). The reduce is fp32 in ascending
// rank order with one rounding at the store; any other order makes ranks diverge. A stuck
// handshake traps. Sends (ws-1)*N bytes per rank, so it serves small, latency-bound messages; the
// two-shot covers larger sizes.
//
// Also r4d_ar_hc_write_4rank (the same one-shot with hc_write as epilogue) and
// r4d_ar_gather_hc_write_4rank (that plus moe_gather as prologue), exact wire only, each with a
// chained form (r4d_chain.h) and a register form for decode and verify steps (the two-rank
// r4d_ar_hc_write_reg_kernel's, at width).
//
// The IPC helpers live in r4d_ar_oneshot_2rank_exact.hip; this unit links beside it.
#include "r4d.h"
#include "r4d_chain.h"
#include <cstring>
#include "r4d_ar_wide.h"
#include "r4d_ar_hc.h"      // the gather and hc write words, shared with the two-rank fused forms
#include <stdexcept>
#include <string>

// src[] is pre-ordered by global rank with our own entry pointing at the local input, so the
// accumulate order is identical on every rank and there is no branch here.
template <typename T, int LANES, int WS>
__device__ __forceinline__ int4 ar_vsum(const int4* const* __restrict__ src, int k) {
  float acc[LANES];
#pragma unroll
  for (int j = 0; j < LANES; ++j) acc[j] = 0.0f;
#pragma unroll
  for (int r = 0; r < WS; ++r) {
    const int4 v = src[r][k];
    const T* pv = reinterpret_cast<const T*>(&v);
#pragma unroll
    for (int j = 0; j < LANES; ++j) acc[j] += r4d_ar_to_f(pv[j]);
  }
  int4 o;
  T* po = reinterpret_cast<T*>(&o);
#pragma unroll
  for (int j = 0; j < LANES; ++j) r4d_ar_from_f(acc[j], po[j]);
  return o;
}

template <typename T, int LANES, int WS, class CH = R4dUnchained>
__global__ void r4d_ar_oneshot_wide_exact_kernel(
    const int4* __restrict__ in4, R4DArWidePeers<int4, WS - 1> peers,
    const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, int4* __restrict__ out4,
    unsigned int* __restrict__ seq_ctrs, int n16, int slot_stride16, int rank,
    int drain, int acq, int pub, long long* gate, unsigned int* gate_ctr) {
  if (CH::on) r4d_chain_wait();
  constexpr int NPEERS = WS - 1;
  // The reduce holds WS source words live per output word, so the 2x unroll spills at ws=8.
  constexpr int RU = (WS <= 4) ? 2 : 1;

  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);  // device-resident, replay-safe
  const unsigned int s = s_seq;
  const int parity = (int)s_slot;

  const int w = (n16 + nb - 1) / nb;
  const int start = b * w;
  int end = start + w; if (end > n16) end = n16;

  // Every peer lays its scratch out identically, so one index serves all of them.
  int4* ps[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    ps[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride16;

  // Push, 4x unrolled; loaded words are reused across peers so the input is read once.
  {
    int k = start + tid;
    for (; k + 3 * nt < end; k += 4 * nt) {
      const int4 v0 = in4[k], v1 = in4[k + nt], v2 = in4[k + 2 * nt], v3 = in4[k + 3 * nt];
#pragma unroll
      for (int p = 0; p < NPEERS; ++p) {
        ps[p][k] = v0; ps[p][k + nt] = v1; ps[p][k + 2 * nt] = v2; ps[p][k + 3 * nt] = v3;
      }
    }
    for (; k < end; k += nt) {
      const int4 v = in4[k];
#pragma unroll
      for (int p = 0; p < NPEERS; ++p) ps[p][k] = v;
    }
  }

  // Flags use the 2*seq space shared by the wide family (the two-shot's half-step is 2s-1, its
  // full step 2s), so one flag/seq/scratch set serves a mixed kernel stream. Each AR writes only
  // its (parity, source) slot, the handshake keeps any rank at most one AR ahead, and the caller
  // sizes the stride for the largest family in the mix, so neighbouring ARs never overlap.
  r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);
  // Every peer's push for this launch has landed and my own retired behind its flag store, so
  // the link is free for the reduce: the last block here ends the engine's hold (r4d_ar_seq.h).
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  // Our own contribution comes from the input; slot[my rank] in my scratch is never written.
  const int4* src[WS];
#pragma unroll
  for (int r = 0; r < WS; ++r)
    src[r] = (r == rank) ? in4
                         : (my_base + ((size_t)parity * WS + r) * (size_t)slot_stride16);
  {
    int k = start + tid;
    if (RU == 2) {
      for (; k + nt < end; k += 2 * nt) {
        out4[k]      = ar_vsum<T, LANES, WS>(src, k);
        out4[k + nt] = ar_vsum<T, LANES, WS>(src, k + nt);
      }
    }
    for (; k < end; k += nt) out4[k] = ar_vsum<T, LANES, WS>(src, k);
  }
  if (CH::on) r4d_chain_done();
}

// The same one-shot with the gated residual write as its epilogue, bf16 only. `y` is the message
// and is reduced in place. Up to the reduce it must match the kernel above step for step (seq take,
// handshake value 2*s, (parity, source) slots, block partition), because both may run on one
// instance's buffers in one stream. The reduce is the same ar_vsum, so the stored word matches the
// plain all-reduce bit for bit; then h[r][c*n + i] += inj[r][c] * y[r][i] in hc_write's arithmetic
// (r4d_ar_hc_write_word, as in the two-rank r4d_ar_hc_write_kernel).
//
// In place is safe: a thread reads every source of word k before storing it, its block pushed the
// word before the handshake, and no peer reads this rank's `y`. A word never straddles a row
// (n is a multiple of eight), so the thread that reduces it owns every stream element behind it.
//
// CH `r4dchain`: the chained form (r4d_chain.h); no block returns early.
template <int WS, class CH>
__global__ void r4d_ar_hc_write_wide_kernel(
    int4* __restrict__ y4, R4DArWidePeers<int4, WS - 1> peers, const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    const unsigned short* __restrict__ inj, unsigned short* __restrict__ h, int n16, int n,
    int hc, long irow, long hrow, int slot_stride16, int rank, int drain, int acq, int pub,
    long long* gate, unsigned int* gate_ctr) {
  constexpr int NPEERS = WS - 1;
  if (CH::on) r4d_chain_wait();

  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);  // device-resident, replay-safe
  const unsigned int s = s_seq;
  const int parity = (int)s_slot;

  const int w = (n16 + nb - 1) / nb;
  const int start = b * w;
  int end = start + w; if (end > n16) end = n16;

  int4* ps[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    ps[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride16;

  {
    int k = start + tid;
    for (; k + 3 * nt < end; k += 4 * nt) {
      const int4 v0 = y4[k], v1 = y4[k + nt], v2 = y4[k + 2 * nt], v3 = y4[k + 3 * nt];
#pragma unroll
      for (int p = 0; p < NPEERS; ++p) {
        ps[p][k] = v0; ps[p][k + nt] = v1; ps[p][k + 2 * nt] = v2; ps[p][k + 3 * nt] = v3;
      }
    }
    for (; k < end; k += nt) {
      const int4 v = y4[k];
#pragma unroll
      for (int p = 0; p < NPEERS; ++p) ps[p][k] = v;
    }
  }

  r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);
  // The two-rank fused write's release, at width: the reduce and the hc write behind it are
  // local VRAM traffic, so the last block here ends the engine's hold (r4d_ar_seq.h).
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  const int4* src[WS];
#pragma unroll
  for (int r = 0; r < WS; ++r)
    src[r] = (r == rank) ? (const int4*)y4
                         : (my_base + ((size_t)parity * WS + r) * (size_t)slot_stride16);

  const int wpr = n >> 3;                 // 16B words a row
  for (int k = start + tid; k < end; k += nt) {
    const int4 v = ar_vsum<__hip_bfloat16, 8, WS>(src, k);
    y4[k] = v;
    const int row = k / wpr, i0 = (k - row * wpr) * 8;
    r4d_ar_hc_write_word(inj, h, row, i0, n, hc, irow, hrow,
                         reinterpret_cast<const unsigned short*>(&v));
  }
  if (CH::on) r4d_chain_done();
}

// The same write with the MoE gather as its prologue, bf16 only; the four-rank form of the two-rank
// r4d_ar_gather_hc_write_kernel. `y` is produced, not read: r4d_ar_gather_word sums each word back
// to token order from the routed experts' rows, stores it as this rank's message and pushes it to
// every peer. From the handshake on it is the kernel above (own word read from y, stored by the
// same thread before the handshake), so the bytes equal moe_gather, the four-rank exact all-reduce
// and hc_write run separately.
//
// Slot table as in the two-rank kernel: without INV a block's rows (at most R4D_ARG_ROWS; the
// launcher sizes the grid for it) find their slots once, in LDS, in one pass over the sorted list;
// with INV they read the inverse table r4d_ar_gather_inv built beforehand.
//
// CH `r4dchain`: the chained form (r4d_chain.h), table form only (the inverse table is a launch
// of its own in front, which stays plain); no block returns early.
template <int WS, bool INV, class CH>
__global__ void r4d_ar_gather_hc_write_wide_kernel(
    int4* __restrict__ y4, R4DArWidePeers<int4, WS - 1> peers, const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    const unsigned short* __restrict__ inj, unsigned short* __restrict__ h, int n16, int n,
    int hc, long irow, long hrow, int slot_stride16, int rank, int drain, int acq, int pub,
    R4dArGather G, const int* __restrict__ inv, long long* gate, unsigned int* gate_ctr) {
  constexpr int NPEERS = WS - 1;
  if (CH::on) r4d_chain_wait();

  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  __shared__ int   s_i[R4D_ARG_ROWS * R4D_ARG_SLOTS];
  __shared__ float s_w[R4D_ARG_ROWS * R4D_ARG_SLOTS];
  __shared__ float s_g[R4D_ARG_ROWS];
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);  // device-resident, replay-safe
  const unsigned int s = s_seq;
  const int parity = (int)s_slot;

  const int w = (n16 + nb - 1) / nb;
  const int start = b * w;
  int end = start + w; if (end > n16) end = n16;
  const int wpr = n >> 3;                 // 16B words a row
  const int row_lo = start / wpr;
  const int nrow = end > start ? (end - 1) / wpr - row_lo + 1 : 0;
  const int K = G.top_k;

  int4* ps[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    ps[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride16;

  /* Slot table. A slot no sorted row claims reads -1, so clear and scan are separated by a
   * barrier, as in moe_gather. */
  if (!INV) {
    for (int x = tid; x < nrow * K; x += nt) s_i[x] = -1;
    __syncthreads();
    {
      const int lo = row_lo * K, hi = (row_lo + nrow) * K;
      for (int i = tid; i < G.T; i += nt) {
        const int f = G.sorted[i];
        if (f >= lo && f < hi) s_i[f - lo] = i;
      }
    }
    for (int x = tid; x < nrow * K; x += nt)
      s_w[x] = bf2f(G.ew[(long)(row_lo + x / K) * G.ew_ld + x % K]);
    if (G.sh)
      for (int r = tid; r < nrow; r += nt) {
        const float v0 = bf2f(G.sg[(long)(row_lo + r) * G.sg_ld]);
        s_g[r] = G.sig ? (1.0f / (1.0f + __expf(-v0))) : v0;
      }
    __syncthreads();
  }

  /* Gather one word per thread per pass; keep it and push it to every peer. */
  for (int k = start + tid; k < end; k += nt) {
    const int row = k / wpr, i0 = (k - row * wpr) * 8;
    const int4 out = r4d_ar_gather_word<INV>(G, inv, s_i, s_w, s_g, row, row - row_lo, i0);
    y4[k] = out;
#pragma unroll
    for (int p = 0; p < NPEERS; ++p) ps[p][k] = out;
  }

  r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);
  // As in the kernel this is the gather form of: from the handshake on, the reduce and the
  // write are local, so the last block here ends the engine's hold (r4d_ar_seq.h).
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  const int4* src[WS];
#pragma unroll
  for (int r = 0; r < WS; ++r)
    src[r] = (r == rank) ? (const int4*)y4
                         : (my_base + ((size_t)parity * WS + r) * (size_t)slot_stride16);

  for (int k = start + tid; k < end; k += nt) {
    const int4 v = ar_vsum<__hip_bfloat16, 8, WS>(src, k);
    y4[k] = v;
    const int row = k / wpr, i0 = (k - row * wpr) * 8;
    r4d_ar_hc_write_word(inj, h, row, i0, n, hc, irow, hrow,
                         reinterpret_cast<const unsigned short*>(&v));
  }
  if (CH::on) r4d_chain_done();
}

// ---- The register form of the two four-rank fused writes, for decode and verify steps: every
// thread owns at most one word of its block (the launcher's rule, ar4_reg_fits: four blocks of 1024
// threads hold 16 rows of a 2048 residual, 12 of 2560). The two-rank r4d_ar_hc_write_reg_kernel at
// width. Such a launch is a chain of dependent round trips rather than a stream of bytes, and with
// three peers a rank waits on the slowest of three flags, so each round trip saved counts:
//
//  * Each peer's link is woken before the block waits for its turn (r4d_ar_wide_link_wake), so
//    the idle-link penalty (r4d_ar_link_wake, r4d_ar_seq.h) overlaps the counters and the loads.
//  * The word of `y` (or the gathered word), the row's gains and the word's stream words are loaded
//    before the first atomic returns and stay in registers: the push does not wait for the parity
//    and then a load, and nothing but the three peer words is read behind the handshake.
//  * The handshake's barriers are LDS-only (r4d_ar_handshake_lds), each wave having waited for
//    its own stores first.
//
// The seq take, the flag value 2*s, the (parity, source) slots, the block partition and the fold
// (fp32 from zero, ascending rank, one bf16 rounding) are the plain kernels', so the bytes are too,
// and either form may follow the other on one instance, or run on another rank against it.
// P2P instances only: the entry keeps the host mailbox on the plain kernels.

// The wake word of a wide instance: the first word of the line behind the flags and the check
// words (r4d_ar_entry.hip sizes every flags allocation with it). Nothing reads it; the store
// only puts traffic on the path to each peer ahead of the push. One lane, three relaxed stores.
template <int WS, typename S, int NPEERS>
__device__ __forceinline__ void r4d_ar_wide_link_wake(const R4DArWidePeers<S, NPEERS>& peers) {
  if (threadIdx.x != 0) return;
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    __hip_atomic_store(&peers.flags[p][(size_t)(WS + 2) * R4D_AR_WIDE_MAX_BLOCKS], blockIdx.x,
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

// r4d_ar_handshake with LDS-only barriers. The plain handshake's first __syncthreads is what makes
// every wave's pushes complete before the first thread's flag release; here each wave waits for
// its own stores (s_wait_storecnt 0, or the full system fence at drain 1) and the barrier orders
// LDS only, so it does not wait on the counters' atomics or drop the vector caches. The publish,
// the poll and the acquire behind it are the plain handshake's.
template <int WS, typename S, int NPEERS>
__device__ __forceinline__ void r4d_ar_handshake_lds(const R4DArWidePeers<S, NPEERS>& peers,
                                                     unsigned int* __restrict__ my_flags, int b,
                                                     int rank, unsigned int val, int drain,
                                                     int acq, int pub) {
  if (drain == 1) __threadfence_system();
  else asm volatile("s_wait_storecnt 0x0" ::: "memory");
  r4d_lds_barrier();
  const int tid = threadIdx.x;
  if (tid == 0) {
    if (drain == 2) __threadfence_system();
    if (pub) {
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
#pragma unroll
      for (int p = 0; p < NPEERS; ++p)
        r4d_ar_store_sys_rlx(&peers.flags[p][(size_t)b * WS + rank], val);
    } else {
#pragma unroll
      for (int p = 0; p < NPEERS; ++p)
        r4d_ar_store_sys_rel(&peers.flags[p][(size_t)b * WS + rank], val);
    }
  }
  if (tid < NPEERS) {
    const unsigned int* f = &my_flags[(size_t)b * WS + peers.rank[tid]];
    unsigned long long z = 0;
    while ((int)(r4d_ar_load_sys_rlx(f) - val) < 0) {
      __builtin_amdgcn_s_sleep(2);
      if (++z > R4D_AR_SPIN_MAX) __builtin_trap();  // lockstep violation
    }
  }
  r4d_lds_barrier();
  r4d_ar_acquire(acq);
}

// ar_vsum over words already in registers: own[] in rank order, the same fp32 adds from zero in
// ascending rank and the same single rounding, so the stored word is ar_vsum's bit for bit.
template <int WS>
__device__ __forceinline__ int4 ar_vsum_words(const R4dArI4 (&wv)[WS]) {
  float acc[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
#pragma unroll
  for (int r = 0; r < WS; ++r) {
    const unsigned int wu[4] = {(unsigned int)wv[r].x, (unsigned int)wv[r].y,
                                (unsigned int)wv[r].z, (unsigned int)wv[r].w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      acc[2 * q + 0] += bf2f((unsigned short)(wu[q] & 0xFFFFu));
      acc[2 * q + 1] += bf2f((unsigned short)(wu[q] >> 16));
    }
  }
  unsigned int ou[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const unsigned short lo = f2bf(acc[2 * q + 0]);
    const unsigned short hi = f2bf(acc[2 * q + 1]);
    ou[q] = (unsigned int)lo | ((unsigned int)hi << 16);
  }
  return make_int4((int)ou[0], (int)ou[1], (int)ou[2], (int)ou[3]);
}

// The fold and the write behind the handshake, shared by both register kernels: the three peer
// words from this rank's slots, this rank's own word from the register it was pushed from.
template <int WS>
__device__ __forceinline__ void r4d_ar_wide_reg_finish(int4* __restrict__ y4,
                                                       const int4* __restrict__ my_base,
                                                       unsigned short* __restrict__ h, int k,
                                                       int row, int i0, int n, int hc, long hrow,
                                                       int parity, int rank, int slot_stride16,
                                                       const int4& v, R4dArHcPre& pre) {
  R4dArI4 wv[WS];
#pragma unroll
  for (int r = 0; r < WS; ++r)
    wv[r] = (r == rank) ? R4dArI4(v)
                        : R4dArI4(my_base[((size_t)parity * WS + r) * (size_t)slot_stride16 + k]);
  const int4 o = ar_vsum_words<WS>(wv);
  y4[k] = o;
  r4d_ar_hc_write_apply_i4(h, row, i0, n, hc, hrow, o, pre);
}

template <int WS, class CH>
__global__ void r4d_ar_hc_write_wide_reg_kernel(
    int4* __restrict__ y4, R4DArWidePeers<int4, WS - 1> peers, const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    const unsigned short* __restrict__ inj, unsigned short* __restrict__ h, int n16, int n,
    int hc, long irow, long hrow, int slot_stride16, int rank, int drain, int acq, int pub,
    long long* gate, unsigned int* gate_ctr) {
  constexpr int NPEERS = WS - 1;
  r4d_ar_wide_link_wake<WS>(peers);
  if (CH::on) r4d_chain_wait();
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x;
  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  const int w = (n16 + nb - 1) / nb;      // 16B words per block, at most the block's threads
  const int start = b * w;
  int end = start + w; if (end > n16) end = n16;
  const int k = start + tid;
  const bool live = k < end;
  const int kk = live ? k : 0;            // a thread without a word reads word 0 and drops it
  const int wpr = n >> 3;                 // 16B words a row
  const int row = kk / wpr, i0 = (kk - row * wpr) * 8;

  /* Everything that does not depend on the peers, issued before the first atomic returns. */
  const int4 v = y4[kk];
  R4dArHcPre pre;
  r4d_ar_hc_write_load(inj, h, row, i0, n, hc, irow, hrow, pre);

  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);  // device-resident, replay-safe
  const unsigned int s = s_seq;
  const int parity = (int)s_slot;

  if (live) {
#pragma unroll
    for (int p = 0; p < NPEERS; ++p)
      peers.scratch[p][((size_t)parity * WS + rank) * (size_t)slot_stride16 + k] = v;
  }
  r4d_ar_handshake_lds<WS>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  if (live)
    r4d_ar_wide_reg_finish<WS>(y4, my_base, h, k, row, i0, n, hc, hrow, parity, rank,
                               slot_stride16, v, pre);
  if (CH::on) r4d_chain_done();
}

// The gather's write in the register form: the LDS slot table as the table form of
// r4d_ar_gather_hc_write_wide_kernel builds it, then one word a thread, gathered, pushed to every
// peer and kept. Decode table only (no inverse table).
template <int WS, class CH>
__global__ void r4d_ar_gather_hc_write_wide_reg_kernel(
    int4* __restrict__ y4, R4DArWidePeers<int4, WS - 1> peers, const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    const unsigned short* __restrict__ inj, unsigned short* __restrict__ h, int n16, int n,
    int hc, long irow, long hrow, int slot_stride16, int rank, int drain, int acq, int pub,
    R4dArGather G, long long* gate, unsigned int* gate_ctr) {
  constexpr int NPEERS = WS - 1;
  r4d_ar_wide_link_wake<WS>(peers);
  if (CH::on) r4d_chain_wait();
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  __shared__ int   s_i[R4D_ARG_ROWS * R4D_ARG_SLOTS];
  __shared__ float s_w[R4D_ARG_ROWS * R4D_ARG_SLOTS];
  __shared__ float s_g[R4D_ARG_ROWS];
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  const int w = (n16 + nb - 1) / nb;      // 16B words per block, at most the block's threads
  const int start = b * w;
  int end = start + w; if (end > n16) end = n16;
  const int wpr = n >> 3;                 // 16B words a row
  const int row_lo = start / wpr;
  const int nrow = end > start ? (end - 1) / wpr - row_lo + 1 : 0;
  const int K = G.top_k;
  const int k = start + tid;
  const bool live = k < end;
  const int kk = live ? k : (end > start ? start : 0);   // a thread without a word drops its loads
  const int row = kk / wpr, i0 = (kk - row * wpr) * 8;

  R4dArHcPre pre;
  r4d_ar_hc_write_load(inj, h, row, i0, n, hc, irow, hrow, pre);

  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);  // device-resident, replay-safe
  const unsigned int s = s_seq;
  const int parity = (int)s_slot;

  /* Slot table, as the table form's. */
  for (int x = tid; x < nrow * K; x += nt) s_i[x] = -1;
  __syncthreads();
  {
    const int lo = row_lo * K, hi = (row_lo + nrow) * K;
    for (int i = tid; i < G.T; i += nt) {
      const int f = G.sorted[i];
      if (f >= lo && f < hi) s_i[f - lo] = i;
    }
  }
  for (int x = tid; x < nrow * K; x += nt)
    s_w[x] = bf2f(G.ew[(long)(row_lo + x / K) * G.ew_ld + x % K]);
  if (G.sh)
    for (int r = tid; r < nrow; r += nt) {
      const float v0 = bf2f(G.sg[(long)(row_lo + r) * G.sg_ld]);
      s_g[r] = G.sig ? (1.0f / (1.0f + __expf(-v0))) : v0;
    }
  __syncthreads();

  int4 v = make_int4(0, 0, 0, 0);
  if (live) {
    v = r4d_ar_gather_word<false>(G, nullptr, s_i, s_w, s_g, row, row - row_lo, i0);
#pragma unroll
    for (int p = 0; p < NPEERS; ++p)
      peers.scratch[p][((size_t)parity * WS + rank) * (size_t)slot_stride16 + k] = v;
  }
  r4d_ar_handshake_lds<WS>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  if (live)
    r4d_ar_wide_reg_finish<WS>(y4, my_base, h, k, row, i0, n, hc, hrow, parity, rank,
                               slot_stride16, v, pre);
  if (CH::on) r4d_chain_done();
}

// --- host side ---
template <int WS>
static void ar_wide_launch(const long* peer_scratch, const long* peer_flags, long my_scratch,
                           long my_flags, long seq_ctrs, long slot_stride16, long inp, long out,
                           long n_elem, long dtype, long rank, long stream_i, long nblocks,
                           long nthreads, long drain, long acq, long pub, long gate,
                           long gate_ctr, long chain = 0) {
  constexpr int NPEERS = WS - 1;
  static_assert(NPEERS <= R4D_AR_WIDE_MAX_PEERS, "npeers exceeds the peer bundle bound");

  if (rank < 0 || rank >= WS)
    throw std::runtime_error("all_reduce: rank " + std::to_string(rank) +
                             " out of range for the " + std::to_string(WS) +
                             " ranks this entry point is compiled for");

  const int esize = (dtype == 2) ? 4 : 2;
  const long nbytes = (long)n_elem * esize;
  if (nbytes % 16 != 0) throw std::runtime_error("all_reduce: n_elem*esize not 16B-aligned");
  const long n16l = nbytes / 16;
  if (n16l > (long)slot_stride16)
    throw std::runtime_error("all_reduce: message (" + std::to_string(n16l) +
                             " 16B words) exceeds the per-source slot stride (" +
                             std::to_string(slot_stride16) + ")");
  const int n16 = (int)n16l;

  int nb = (int)nblocks;
  if (nb < 1) nb = R4D_AR_NB_DESIGN;
  if (nb > n16) nb = n16;
  if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;

  R4DArWidePeers<int4, NPEERS> peers{};
  for (int i = 0; i < NPEERS; ++i) {
    if (!peer_scratch[i] || !peer_flags[i])
      throw std::runtime_error("all_reduce: null peer scratch/flag pointer at index " +
                               std::to_string(i));
    peers.scratch[i] = (int4*)peer_scratch[i];
    peers.flags[i] = (unsigned int*)peer_flags[i];
    peers.rank[i] = (i < (int)rank) ? i : i + 1;
  }

  // Checked against the allocations: scratch backs 2*WS slots of the stride, flags one word per
  // (block, source rank), seq a handshake and a parity word per block of capacity (r4d_ar_seq.h).
  const long slot_bytes = 2L * WS * (long)slot_stride16 * 16;
  const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
  r4d_ar_check_extent(my_scratch, slot_bytes, "all_reduce", "my_scratch");
  r4d_ar_check_extent(my_flags, flag_bytes, "all_reduce", "my_flags");
  r4d_ar_check_extent(seq_ctrs, 2L * R4D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                      "all_reduce", "seq_ctrs");
  for (int i = 0; i < NPEERS; ++i) {
    r4d_ar_check_extent(peer_scratch[i], slot_bytes, "all_reduce", "peer scratch");
    r4d_ar_check_extent(peer_flags[i], flag_bytes, "all_reduce", "peer flags");
  }

  hipStream_t st = (hipStream_t)stream_i;
#define R4D_AR_WIDE_LAUNCH(T, LN)                                                     \
  do {                                                                                 \
    if (chain)                                                                         \
      r4d_ar_oneshot_wide_exact_kernel<T, LN, WS, r4dchain><<<nb, nt, 0, st>>>(        \
          (const int4*)inp, peers, (const int4*)my_scratch, (unsigned int*)my_flags,   \
          (int4*)out, (unsigned int*)seq_ctrs, n16, (int)slot_stride16, (int)rank,     \
          (int)drain, (int)acq, (int)pub, (long long*)gate, (unsigned int*)gate_ctr);  \
    else                                                                               \
      r4d_ar_oneshot_wide_exact_kernel<T, LN, WS, R4dUnchained><<<nb, nt, 0, st>>>(    \
          (const int4*)inp, peers, (const int4*)my_scratch, (unsigned int*)my_flags,   \
          (int4*)out, (unsigned int*)seq_ctrs, n16, (int)slot_stride16, (int)rank,     \
          (int)drain, (int)acq, (int)pub, (long long*)gate, (unsigned int*)gate_ctr);  \
  } while (0)
  if (dtype == 0) R4D_AR_WIDE_LAUNCH(__hip_bfloat16, 8);
  else if (dtype == 1) R4D_AR_WIDE_LAUNCH(__half, 8);
  else if (dtype == 2) R4D_AR_WIDE_LAUNCH(float, 4);
  else throw std::runtime_error("all_reduce: bad dtype");
#undef R4D_AR_WIDE_LAUNCH
}

// Three ranks: the same kernel at WS=3; nothing in it assumes a power of two. Needed for 3-card
// systems because a residual width of 2560 does not split evenly three ways for the two-shot.
void r4d_ar_oneshot_3rank_exact(long peer_scratch0, long peer_scratch1,
                                long peer_flags0, long peer_flags1,
                                long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
                                long inp, long out, long n_elem, long dtype, long rank,
                                long stream, long nblocks, long nthreads, long drain, long acq,
                                long pub, long chain) {
  const long ps[2] = {peer_scratch0, peer_scratch1};
  const long pf[2] = {peer_flags0, peer_flags1};
  /* No link gate at three ranks: the row answers 1, the engine releases by barrier. */
  ar_wide_launch<3>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, inp, out, n_elem,
                    dtype, rank, stream, nblocks, nthreads, drain, acq, pub, 0L, 0L, chain);
}

void r4d_ar_oneshot_4rank_exact(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                long peer_flags0, long peer_flags1, long peer_flags2,
                                long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
                                long inp, long out, long n_elem, long dtype, long rank,
                                long stream, long nblocks, long nthreads, long drain, long acq,
                                long pub, long gate, long gate_ctr, long chain) {
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  ar_wide_launch<4>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, inp, out, n_elem,
                    dtype, rank, stream, nblocks, nthreads, drain, acq, pub, gate, gate_ctr, chain);
}

void r4d_ar_oneshot_8rank_exact(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                long peer_scratch3, long peer_scratch4, long peer_scratch5,
                                long peer_scratch6, long peer_flags0, long peer_flags1,
                                long peer_flags2, long peer_flags3, long peer_flags4,
                                long peer_flags5, long peer_flags6, long my_scratch,
                                long my_flags, long seq_ctrs, long slot_stride16, long inp,
                                long out, long n_elem, long dtype, long rank, long stream,
                                long nblocks, long nthreads, long drain, long acq, long pub,
                                long chain) {
  const long ps[7] = {peer_scratch0, peer_scratch1, peer_scratch2, peer_scratch3,
                      peer_scratch4, peer_scratch5, peer_scratch6};
  const long pf[7] = {peer_flags0, peer_flags1, peer_flags2, peer_flags3,
                      peer_flags4, peer_flags5, peer_flags6};
  /* No link gate at eight ranks: the row answers 1, the engine releases by barrier. */
  ar_wide_launch<8>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, inp, out, n_elem,
                    dtype, rank, stream, nblocks, nthreads, drain, acq, pub, 0L, 0L, chain);
}

// r4d_ar4_form_pin: the form of the four-rank fused writes at a message of one word a thread. -1
// is the launchers' rule (the register form on a P2P instance), 0 pins the plain kernels, 1 the
// register form where it fits. A test hook (r4d_selftest compares the forms byte for byte);
// nothing else sets it.
static int g_ar4_form = -1;
extern "C" void r4d_ar4_form_pin(int form) { g_ar4_form = form; }
// Whether a launch takes the register form: allowed by the caller (`reg`, which the entry gives
// only for a P2P instance), not pinned off, one word a thread at the plain launch's grid, and the
// streams within the registers' bound. Every rank decides from the same M, n and grid.
static bool ar4_reg_fits(long reg, int n16, int nb, int nt, long hc) {
  return reg && g_ar4_form != 0 && nb > 0 && (n16 + nb - 1) / nb <= nt && hc <= R4D_ARHC_MAX;
}

// ar_wide_launch's checks plus the fused write's two shape rules.
template <int WS>
static void ar_hc_write_wide_launch(const long* peer_scratch, const long* peer_flags,
                                    long my_scratch, long my_flags, long seq_ctrs,
                                    long slot_stride16, long y, long inj, long h, long M, long n,
                                    long hc, long irow, long hrow, long rank, long stream_i,
                                    long nblocks, long nthreads, long drain, long acq, long pub,
                                    long gate, long gate_ctr, long chain, long reg) {
  constexpr int NPEERS = WS - 1;
  static_assert(NPEERS <= R4D_AR_WIDE_MAX_PEERS, "npeers exceeds the peer bundle bound");

  if (rank < 0 || rank >= WS)
    throw std::runtime_error("ar_hc_write: rank " + std::to_string(rank) +
                             " out of range for the " + std::to_string(WS) +
                             " ranks this entry point is compiled for");
  if (M <= 0 || n <= 0 || n % 8)
    throw std::runtime_error("ar_hc_write: n must be a positive multiple of 8");
  if (hc < 1 || hrow % 8)
    throw std::runtime_error("ar_hc_write: the streams must be whole 16B words");

  const long n16l = M * n / 8;            // bf16: eight elements a 16B word
  if (n16l > (long)slot_stride16)
    throw std::runtime_error("ar_hc_write: message (" + std::to_string(n16l) +
                             " 16B words) exceeds the per-source slot stride (" +
                             std::to_string(slot_stride16) + ")");
  const int n16 = (int)n16l;

  int nb = (int)nblocks;
  if (nb < 1) nb = R4D_AR_NB_DESIGN;
  if (nb > n16) nb = n16;
  if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;

  R4DArWidePeers<int4, NPEERS> peers{};
  for (int i = 0; i < NPEERS; ++i) {
    if (!peer_scratch[i] || !peer_flags[i])
      throw std::runtime_error("ar_hc_write: null peer scratch/flag pointer at index " +
                               std::to_string(i));
    peers.scratch[i] = (int4*)peer_scratch[i];
    peers.flags[i] = (unsigned int*)peer_flags[i];
    peers.rank[i] = (i < (int)rank) ? i : i + 1;
  }

  const long slot_bytes = 2L * WS * (long)slot_stride16 * 16;
  const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
  r4d_ar_check_extent(my_scratch, slot_bytes, "ar_hc_write", "my_scratch");
  r4d_ar_check_extent(my_flags, flag_bytes, "ar_hc_write", "my_flags");
  r4d_ar_check_extent(seq_ctrs, 2L * R4D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                      "ar_hc_write", "seq_ctrs");
  for (int i = 0; i < NPEERS; ++i) {
    r4d_ar_check_extent(peer_scratch[i], slot_bytes, "ar_hc_write", "peer scratch");
    r4d_ar_check_extent(peer_flags[i], flag_bytes, "ar_hc_write", "peer flags");
  }

  /* The register form's wake word, behind the flags and the check words (r4d_ar_entry.hip). */
  const long wake_bytes = ((long)(WS + 2) * R4D_AR_WIDE_MAX_BLOCKS + 1) * (long)sizeof(unsigned int);

  hipStream_t st = (hipStream_t)stream_i;
  if (ar4_reg_fits(reg, n16, nb, nt, hc)) {
    for (int i = 0; i < NPEERS; ++i)
      r4d_ar_check_extent(peer_flags[i], wake_bytes, "ar_hc_write", "peer flags (wake word)");
#define R4D_ARHW4R(CH_)                                                                         \
    r4d_ar_hc_write_wide_reg_kernel<WS, CH_><<<nb, nt, 0, st>>>(                                \
        (int4*)y, peers, (const int4*)my_scratch, (unsigned int*)my_flags,                     \
        (unsigned int*)seq_ctrs, (const unsigned short*)inj, (unsigned short*)h, n16, (int)n,  \
        (int)hc, irow, hrow, (int)slot_stride16, (int)rank, (int)drain, (int)acq, (int)pub,    \
        (long long*)gate, (unsigned int*)gate_ctr)
    if (chain) R4D_ARHW4R(r4dchain); else R4D_ARHW4R(R4dUnchained);
#undef R4D_ARHW4R
    return;
  }
#define R4D_ARHW4(CH_)                                                                          \
  r4d_ar_hc_write_wide_kernel<WS, CH_><<<nb, nt, 0, st>>>(                                      \
      (int4*)y, peers, (const int4*)my_scratch, (unsigned int*)my_flags, (unsigned int*)seq_ctrs, \
      (const unsigned short*)inj, (unsigned short*)h, n16, (int)n, (int)hc, irow, hrow,        \
      (int)slot_stride16, (int)rank, (int)drain, (int)acq, (int)pub, (long long*)gate,        \
      (unsigned int*)gate_ctr)
  if (chain) R4D_ARHW4(r4dchain); else R4D_ARHW4(R4dUnchained);
#undef R4D_ARHW4
}

void r4d_ar_hc_write_4rank(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                           long peer_flags0, long peer_flags1, long peer_flags2,
                           long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
                           long y, long inj, long h, long M, long n, long hc, long irow,
                           long hrow, long rank, long stream, long nblocks, long nthreads,
                           long drain, long acq, long pub, long gate, long gate_ctr, long chain,
                           long reg) {
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  ar_hc_write_wide_launch<4>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, y, inj, h,
                             M, n, hc, irow, hrow, rank, stream, nblocks, nthreads, drain, acq,
                             pub, gate, gate_ctr, chain, reg);
}

void r4d_ar_hc_write_6rank(long peer_scratch0, long peer_scratch1, long peer_scratch2, long peer_scratch3, long peer_scratch4,
                           long peer_flags0, long peer_flags1, long peer_flags2, long peer_flags3, long peer_flags4,
                           long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
                           long y, long inj, long h, long M, long n, long hc, long irow,
                           long hrow, long rank, long stream, long nblocks, long nthreads,
                           long drain, long acq, long pub, long gate, long gate_ctr) {
  const long ps[5] = {peer_scratch0, peer_scratch1, peer_scratch2, peer_scratch3, peer_scratch4};
  const long pf[5] = {peer_flags0, peer_flags1, peer_flags2, peer_flags3, peer_flags4};
  ar_hc_write_wide_launch<6>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, y, inj, h,
                             M, n, hc, irow, hrow, rank, stream, nblocks, nthreads, drain, acq,
                             pub, gate, gate_ctr, /*chain=*/0, /*reg=*/0);
}

// ar_hc_write_wide_launch's checks plus the gather's, and the two-rank gather's grid rule: enough
// blocks that none spans more than R4D_ARG_ROWS rows, or, when that exceeds the requested count and
// `inv` is given, the requested count over the inverse table. Every rank makes the same choice from
// the same M, n and scratch.
template <int WS>
static void ar_gather_hc_write_wide_launch(
    const long* peer_scratch, const long* peer_flags, long my_scratch, long my_flags,
    long seq_ctrs, long slot_stride16, long y, long inj, long h, long M, long n, long hc,
    long irow, long hrow, long ye, long ew, long sorted, long sh, long sg, long ye_ld,
    long ew_ld, long sh_ld, long sg_ld, long top_k, long sig, long rank, long stream_i,
    long nblocks, long nthreads, long drain, long acq, long pub, long inv, long gate,
    long gate_ctr, long chain, long reg) {
  constexpr int NPEERS = WS - 1;
  static_assert(NPEERS <= R4D_AR_WIDE_MAX_PEERS, "npeers exceeds the peer bundle bound");

  if (rank < 0 || rank >= WS)
    throw std::runtime_error("ar_gather_hc_write: rank " + std::to_string(rank) +
                             " out of range for the " + std::to_string(WS) +
                             " ranks this entry point is compiled for");
  if (M <= 0 || n <= 0 || n % 8)
    throw std::runtime_error("ar_gather_hc_write: n must be a positive multiple of 8");
  if (hc < 1 || hrow % 8)
    throw std::runtime_error("ar_gather_hc_write: the streams must be whole 16B words");
  if (top_k < 1 || top_k > R4D_ARG_SLOTS)
    throw std::runtime_error("ar_gather_hc_write: top_k " + std::to_string(top_k) +
                             " outside 1.." + std::to_string(R4D_ARG_SLOTS));
  if (!ye || !ew || !sorted || ye_ld % 8 || (sh && sh_ld < n) || (sh != 0) != (sg != 0))
    throw std::runtime_error("ar_gather_hc_write: the gather's operands are not 16B rows");

  const long n16l = M * n / 8;            // bf16: eight elements a 16B word
  if (n16l > (long)slot_stride16)
    throw std::runtime_error("ar_gather_hc_write: message (" + std::to_string(n16l) +
                             " 16B words) exceeds the per-source slot stride (" +
                             std::to_string(slot_stride16) + ")");
  const int n16 = (int)n16l;
  const int wpr = (int)(n / 8);

  int nb = (int)nblocks;
  if (nb < 1) nb = R4D_AR_NB_DESIGN;
  if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
  /* A block of w words starting anywhere touches at most 2 + (w - 2) / wpr rows (1 for w == 1),
   * which is <= R4D_ARG_ROWS whenever w <= (R4D_ARG_ROWS - 1) * wpr. Keep chained decode steps
   * on the single-launch LDS-table form whenever nb_min fits the flag table. */
  const int wmax = (R4D_ARG_ROWS - 1) * wpr;
  const int nb_min = (n16 + wmax - 1) / wmax;
  const bool by_inv = inv != 0 && nb_min > nb && (!chain || M > 64 || nb_min > R4D_AR_WIDE_MAX_BLOCKS);
  if (!by_inv && nb < nb_min) nb = nb_min;
  if (nb > n16) nb = n16;
  if (nb > R4D_AR_WIDE_MAX_BLOCKS)
    throw std::runtime_error("ar_gather_hc_write: the slot table needs " + std::to_string(nb) +
                             " blocks, above the " + std::to_string(R4D_AR_WIDE_MAX_BLOCKS) +
                             " the flags hold, and no inverse table was given");
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;

  R4DArWidePeers<int4, NPEERS> peers{};
  for (int i = 0; i < NPEERS; ++i) {
    if (!peer_scratch[i] || !peer_flags[i])
      throw std::runtime_error("ar_gather_hc_write: null peer scratch/flag pointer at index " +
                               std::to_string(i));
    peers.scratch[i] = (int4*)peer_scratch[i];
    peers.flags[i] = (unsigned int*)peer_flags[i];
    peers.rank[i] = (i < (int)rank) ? i : i + 1;
  }

  const long slot_bytes = 2L * WS * (long)slot_stride16 * 16;
  const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
  r4d_ar_check_extent(my_scratch, slot_bytes, "ar_gather_hc_write", "my_scratch");
  r4d_ar_check_extent(my_flags, flag_bytes, "ar_gather_hc_write", "my_flags");
  r4d_ar_check_extent(seq_ctrs, 2L * R4D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                      "ar_gather_hc_write", "seq_ctrs");
  for (int i = 0; i < NPEERS; ++i) {
    r4d_ar_check_extent(peer_scratch[i], slot_bytes, "ar_gather_hc_write", "peer scratch");
    r4d_ar_check_extent(peer_flags[i], flag_bytes, "ar_gather_hc_write", "peer flags");
  }

  /* Zeroed including padding: the struct is passed by value, so its tail padding is part of the
   * kernel-argument bytes a recorded pass's audit compares. */
  R4dArGather G;
  std::memset(&G, 0, sizeof G);
  G.ye = (const unsigned short*)ye;
  G.ew = (const unsigned short*)ew;
  G.sorted = (const int*)sorted;
  G.sh = (const unsigned short*)sh;
  G.sg = (const unsigned short*)sg;
  G.ye_ld = ye_ld; G.ew_ld = ew_ld; G.sh_ld = sh_ld; G.sg_ld = sg_ld;
  G.top_k = (int)top_k; G.T = (int)(M * top_k); G.sig = (int)sig;

  hipStream_t st = (hipStream_t)stream_i;
  /* The inverse table's two launches stay plain; the table form has a chained form and, at one
   * word a thread, a register form. */
  if (by_inv) {
    const int irc = r4d_ar_gather_inv(inv, sorted, (long)G.T, stream_i);
    if (irc != 0)
      throw std::runtime_error("ar_gather_hc_write: the inverse table's launch failed (" +
                               std::to_string(irc) + ")");
    r4d_ar_gather_hc_write_wide_kernel<WS, true, R4dUnchained><<<nb, nt, 0, st>>>(
        (int4*)y, peers, (const int4*)my_scratch, (unsigned int*)my_flags,
        (unsigned int*)seq_ctrs, (const unsigned short*)inj, (unsigned short*)h, n16, (int)n,
        (int)hc, irow, hrow, (int)slot_stride16, (int)rank, (int)drain, (int)acq, (int)pub, G,
        (const int*)inv, (long long*)gate, (unsigned int*)gate_ctr);
    return;
  }
  if (ar4_reg_fits(reg, n16, nb, nt, hc)) {
    const long wake_bytes =
        ((long)(WS + 2) * R4D_AR_WIDE_MAX_BLOCKS + 1) * (long)sizeof(unsigned int);
    for (int i = 0; i < NPEERS; ++i)
      r4d_ar_check_extent(peer_flags[i], wake_bytes, "ar_gather_hc_write",
                          "peer flags (wake word)");
#define R4D_ARGHW4R(CH_)                                                                        \
    r4d_ar_gather_hc_write_wide_reg_kernel<WS, CH_><<<nb, nt, 0, st>>>(                         \
        (int4*)y, peers, (const int4*)my_scratch, (unsigned int*)my_flags,                     \
        (unsigned int*)seq_ctrs, (const unsigned short*)inj, (unsigned short*)h, n16, (int)n,  \
        (int)hc, irow, hrow, (int)slot_stride16, (int)rank, (int)drain, (int)acq, (int)pub, G, \
        (long long*)gate, (unsigned int*)gate_ctr)
    if (chain) R4D_ARGHW4R(r4dchain); else R4D_ARGHW4R(R4dUnchained);
#undef R4D_ARGHW4R
    return;
  }
#define R4D_ARGHW4(CH_)                                                                         \
  r4d_ar_gather_hc_write_wide_kernel<WS, false, CH_><<<nb, nt, 0, st>>>(                        \
      (int4*)y, peers, (const int4*)my_scratch, (unsigned int*)my_flags,                       \
      (unsigned int*)seq_ctrs, (const unsigned short*)inj, (unsigned short*)h, n16, (int)n,    \
      (int)hc, irow, hrow, (int)slot_stride16, (int)rank, (int)drain, (int)acq, (int)pub, G,   \
      nullptr, (long long*)gate, (unsigned int*)gate_ctr)
  if (chain) R4D_ARGHW4(r4dchain); else R4D_ARGHW4(R4dUnchained);
#undef R4D_ARGHW4
}

void r4d_ar_gather_hc_write_4rank(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                  long peer_flags0, long peer_flags1, long peer_flags2,
                                  long my_scratch, long my_flags, long seq_ctrs,
                                  long slot_stride16, long y, long inj, long h, long M, long n,
                                  long hc, long irow, long hrow, long ye, long ew, long sorted,
                                  long sh, long sg, long ye_ld, long ew_ld, long sh_ld,
                                  long sg_ld, long top_k, long sig, long rank, long stream,
                                  long nblocks, long nthreads, long drain, long acq, long pub,
                                  long inv, long gate, long gate_ctr, long chain, long reg) {
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  ar_gather_hc_write_wide_launch<4>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, y,
                                    inj, h, M, n, hc, irow, hrow, ye, ew, sorted, sh, sg, ye_ld,
                                    ew_ld, sh_ld, sg_ld, top_k, sig, rank, stream, nblocks,
                                    nthreads, drain, acq, pub, inv, gate, gate_ctr, chain, reg);
}

void r4d_ar_gather_hc_write_6rank(long peer_scratch0, long peer_scratch1, long peer_scratch2, long peer_scratch3, long peer_scratch4,
                                  long peer_flags0, long peer_flags1, long peer_flags2, long peer_flags3, long peer_flags4,
                                  long my_scratch, long my_flags, long seq_ctrs,
                                  long slot_stride16, long y, long inj, long h, long M, long n,
                                  long hc, long irow, long hrow, long ye, long ew, long sorted,
                                  long sh, long sg, long ye_ld, long ew_ld, long sh_ld,
                                  long sg_ld, long top_k, long sig, long rank, long stream,
                                  long nblocks, long nthreads, long drain, long acq, long pub,
                                  long inv, long gate, long gate_ctr) {
  const long ps[5] = {peer_scratch0, peer_scratch1, peer_scratch2, peer_scratch3, peer_scratch4};
  const long pf[5] = {peer_flags0, peer_flags1, peer_flags2, peer_flags3, peer_flags4};
  ar_gather_hc_write_wide_launch<6>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, y,
                                    inj, h, M, n, hc, irow, hrow, ye, ew, sorted, sh, sg, ye_ld,
                                    ew_ld, sh_ld, sg_ld, top_k, sig, rank, stream, nblocks,
                                    nthreads, drain, acq, pub, inv, gate, gate_ctr, /*chain=*/0, /*reg=*/0);
}

void r4d_ar_wide_dims(int* max_blocks, int* nb_design, int* max_peers) {
  if (max_blocks) *max_blocks = R4D_AR_WIDE_MAX_BLOCKS;
  if (nb_design) *nb_design = R4D_AR_NB_DESIGN;
  if (max_peers) *max_peers = R4D_AR_WIDE_MAX_PEERS;
}

void r4d_ar_oneshot_6rank_exact(long peer_scratch0, long peer_scratch1, long peer_scratch2, long peer_scratch3, long peer_scratch4,
                                long peer_flags0, long peer_flags1, long peer_flags2, long peer_flags3, long peer_flags4,
                                long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
                                long inp, long out, long n_elem, long dtype, long rank,
                                long stream, long nblocks, long nthreads, long drain, long acq,
                                long pub) {
  const long ps[5] = {peer_scratch0, peer_scratch1, peer_scratch2, peer_scratch3, peer_scratch4};
  const long pf[5] = {peer_flags0, peer_flags1, peer_flags2, peer_flags3, peer_flags4};
  /* No link gate at six ranks: the row answers 1, the engine releases by barrier. */
  ar_wide_launch<6>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, inp, out, n_elem,
                    dtype, rank, stream, nblocks, nthreads, drain, acq, pub, 0L, 0L);
}
