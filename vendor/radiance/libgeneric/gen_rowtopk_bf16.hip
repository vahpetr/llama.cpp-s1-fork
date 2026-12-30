// gen_rowtopk_bf16.hip - gen_rowtopk_bf16: exact per-row top-R of a wide bf16 matrix.
//
// Purpose: a quantised draft head produces coarse logits over a vocabulary shard, and only the
// best few dozen are rescored exactly. A general top-k costs more than that saves: torch.topk over
// a 15520-wide array takes 132 us at M=64 in three kernels, and several times that over a full
// 124160-wide row.
//
// Two stages, because scanning and selecting want opposite shapes. Reading the matrix wants
// thousands of waves in flight; selection is a chain of dependent cross-lane steps (~300 cycles a
// round), too costly to run thousands of times. On a 15.9 MB matrix with a 25 us roofline:
//
//     256-thread blocks, R=32 rounds, two barriers a round     75.6 us   (chain, plus barriers)
//     one wave per chunk, R=32 rounds, no barrier              68.5 us   (chain, or too few waves)
//
// So stage 1 runs many waves with a short chain (one wave per (row, chunk), keeping the chunk's
// top-RC), and stage 2 runs one wave per row over the nch*RC survivors with the full R-round chain.
//
//   * A lane keeps its own top-PT in registers, sorted. Insertion is guarded by one compare
//     against the tail, so most elements cost one instruction; only a placing element pays the
//     branch-free shift. No LDS candidate array.
//   * A round only removes a list head: the winner is the head of exactly one lane's list, so that
//     lane shifts its own registers. Nothing is re-read per round.
//   * One wave per block, so a round is five xor-butterfly steps and no barrier.
//
// The key is one 64-bit integer, so a round is a plain max. The high 32 bits are the float's
// order-preserving image (invert all bits if negative, set the sign bit if not), the low 32 are
// ~index, so a larger key is a larger value and, on a tie, the lower column (a dense top-k's tie
// rule). The index also makes every key distinct, so a round identifies its winner by equality.
//
// PT bounds how many relevant candidates one lane's slice can hold:
//
//   * Stage 1 gives a lane every 32nd eight-column group, and PT must cover a whole vector load:
//     eight bf16 arrive at once, so PT=4 can lose a candidate to a single load (and does disagree
//     with torch.topk on smooth data). PT=8 places one load in full; beyond that a chunk would need
//     nine of its own top-RC in one of 32 slices.
//   * Stage 2's slice is not random: stage 1 writes chunk-major, so at stride 32 with RC=32 lane 0
//     receives every chunk's maximum, exactly where the row's top-R concentrates. Stage 2 therefore
//     uses PT = 32 >= R: one lane can hold the entire answer, so it is exact for any distribution.
//
// RC is the only possible approximation, and the caller's choice. A chunk hands on its top-RC, so
// the row's top-R survives unless more than RC of it falls in one chunk. RC=R is exact for any
// data; a smaller RC shortens stage 1's chain at a risk that falls fast with the chunk count (at
// R=32, RC=8 and 64 chunks it takes nine of the 32 in one sixty-fourth of the row). A caller that
// rescores exactly then loses a candidate, not correctness.
#include "gen_common.h"
#include "gen_chain.h"
#include "gen_iqr.h"
#include <hip/hip_bf16.h>
#include <cstdint>

#define GEN_TOPK_WAVE  32
#define GEN_TOPK_PT2   32      // stage 2: >= R, so a lane can hold the whole answer

typedef unsigned u4v_tk __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(1))) const u4v_tk* gen_tk_gv4;

#define GEN_TOPK_WPB 8        // max independent waves per block: one chunk each, no barrier between
#define GEN_TOPK_UNROLL 4     // vector loads issued before any of them is consumed
#define GEN_TOPK_CH_U32 65528 // max chunk width whose local index fits in 16 bits with key != 0

__device__ __forceinline__ unsigned long long tk_key(unsigned short bf, unsigned idx) {
  unsigned u = (unsigned)bf << 16;
  u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return ((unsigned long long)u << 32) | (unsigned)(0xFFFFFFFFu - idx);
}

__device__ __forceinline__ float tk_val(unsigned long long k) {
  unsigned u = (unsigned)(k >> 32);
  u = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u;
  return __uint_as_float(u);
}

__device__ __forceinline__ int tk_idx(unsigned long long k) {
  return (int)(0xFFFFFFFFu - (unsigned)(k & 0xFFFFFFFFull));
}

__device__ __forceinline__ uint32_t tk_max_u32(uint32_t a, uint32_t b) { return a > b ? a : b; }
__device__ __forceinline__ uint32_t tk_min_u32(uint32_t a, uint32_t b) { return a < b ? a : b; }

// Order-preserving 16-bit image of two packed bf16 values. Matches the high 16 bits of tk_key
// across all 65,536 bit patterns (+-0, +-inf, +-NaN, subnormals).
__device__ __forceinline__ uint32_t tk_ord16x2(uint32_t w) {
  const uint32_t s = w & 0x80008000u;
  const uint32_t m = (s - (s >> 15)) | 0x80008000u;
  return w ^ m;
}

__device__ __forceinline__ uint32_t tk_ord16(unsigned short bf) {
  return (bf & 0x8000u) ? ((uint32_t)bf ^ 0xFFFFu) : ((uint32_t)bf | 0x8000u);
}

__device__ __forceinline__ uint32_t tk_max8_ord16(uint32_t o0, uint32_t o1,
                                                  uint32_t o2, uint32_t o3) {
  const uint32_t lo01 = tk_max_u32(o0 & 0xFFFFu, o1 & 0xFFFFu);
  const uint32_t lo23 = tk_max_u32(o2 & 0xFFFFu, o3 & 0xFFFFu);
  const uint32_t hi01 = tk_max_u32(o0 & 0xFFFF0000u, o1 & 0xFFFF0000u);
  const uint32_t hi23 = tk_max_u32(o2 & 0xFFFF0000u, o3 & 0xFFFF0000u);
  return tk_max_u32(tk_max_u32(lo01, lo23), tk_max_u32(hi01, hi23) >> 16);
}

// Exact wave-wide lower bound on the chunk's RC-th largest ord16 key (RC <= 32). Every lane's
// top16 comes from a distinct column; within each group of G >= RC lanes, min(top16) is beaten
// or tied by at least G distinct elements, so the max across the 32/G groups is <= the RC-th key.
__device__ __forceinline__ uint32_t tk_wave_floor16(uint32_t top16, int RC) {
  uint32_t m = top16;
  if (RC <= 1) {
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 1, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 2, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 4, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 8, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 16, 32));
    return m;
  }
  if (RC <= 2) {
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 1, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 2, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 4, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 8, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 16, 32));
    return m;
  }
  if (RC <= 4) {
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 1, 32));
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 2, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 4, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 8, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 16, 32));
    return m;
  }
  if (RC <= 8) {
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 1, 32));
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 2, 32));
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 4, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 8, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 16, 32));
    return m;
  }
  if (RC <= 16) {
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 1, 32));
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 2, 32));
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 4, 32));
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 8, 32));
    m = tk_max_u32(m, (uint32_t)__shfl_xor((int)m, 16, 32));
    return m;
  }
  if (RC <= 32) {
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 1, 32));
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 2, 32));
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 4, 32));
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 8, 32));
    m = tk_min_u32(m, (uint32_t)__shfl_xor((int)m, 16, 32));
    return m;
  }
  return 0u;
}

__device__ __forceinline__ unsigned long long tk_expand_u32(uint32_t w32, unsigned c0) {
  if (!w32) return 0ull;
  const uint32_t o16 = w32 >> 16;
  const uint32_t u = (o16 & 0x8000u) ? (o16 << 16) : ((o16 << 16) | 0xFFFFu);
  const unsigned idx = c0 + (0xFFFFu - (w32 & 0xFFFFu));
  return ((unsigned long long)u << 32) | (unsigned)(0xFFFFFFFFu - idx);
}

// 32-lane sub-warp ballot and 64-bit shuffles (portable across wave32 and wave64).
__device__ __forceinline__ uint32_t tk_ballot32(bool cond) {
  const unsigned long long m = __ballot(cond);
  if (warpSize == 64) return (uint32_t)(m >> (threadIdx.x & 32));
  return (uint32_t)m;
}

__device__ __forceinline__ unsigned long long gen_shfl_u64(unsigned long long v, int src) {
  const uint32_t lo = (uint32_t)__shfl((int)(uint32_t)v, src, 32);
  const uint32_t hi = (uint32_t)__shfl((int)(uint32_t)(v >> 32), src, 32);
  return ((unsigned long long)hi << 32) | lo;
}

__device__ __forceinline__ unsigned long long gen_shfl_up_u64(unsigned long long v, unsigned d) {
  const uint32_t lo = (uint32_t)__shfl_up((int)(uint32_t)v, d, 32);
  const uint32_t hi = (uint32_t)__shfl_up((int)(uint32_t)(v >> 32), d, 32);
  return ((unsigned long long)hi << 32) | lo;
}

// The larger of this lane's key and its partner's at lane ^ N, read through DPP or permlanex16
// (see gen_xor_lane).
template <int N>
__device__ __forceinline__ unsigned long long tk_xor_max(unsigned long long m) {
  const unsigned long long p = gen_xor_lane_u64<N>(m);
  return p > m ? p : m;
}

template <int N>
__device__ __forceinline__ uint32_t tk_xor_max32(uint32_t m) {
  const uint32_t p = (uint32_t)__shfl_xor((int)m, N, 32);
  return tk_max_u32(p, m);
}

// Wave-local bitonic sort and streaming top-R merge over 64-bit keys (zero per-lane array).
template <int D>
__device__ __forceinline__ unsigned long long tk_bitonic_step(
    unsigned long long v, bool asc, int lane) {
  const unsigned long long p = gen_xor_lane_u64<D>(v);
  const bool keep_hi = ((lane & D) != 0) == asc;
  return ((p > v) == keep_hi) ? p : v;
}

__device__ __forceinline__ unsigned long long tk_bitonic_merge32(
    unsigned long long v, bool asc, int lane) {
  v = tk_bitonic_step<16>(v, asc, lane);
  v = tk_bitonic_step<8>(v, asc, lane);
  v = tk_bitonic_step<4>(v, asc, lane);
  v = tk_bitonic_step<2>(v, asc, lane);
  v = tk_bitonic_step<1>(v, asc, lane);
  return v;
}

__device__ __forceinline__ unsigned long long tk_bitonic_sort16(
    unsigned long long v, bool asc, int lane) {
  v = tk_bitonic_step<1>(v, (lane & 2) != 0, lane);
  const bool d4 = (lane & 4) != 0;
  v = tk_bitonic_step<2>(v, d4, lane);
  v = tk_bitonic_step<1>(v, d4, lane);
  const bool d8 = (lane & 8) != 0;
  v = tk_bitonic_step<4>(v, d8, lane);
  v = tk_bitonic_step<2>(v, d8, lane);
  v = tk_bitonic_step<1>(v, d8, lane);
  v = tk_bitonic_step<8>(v, asc, lane);
  v = tk_bitonic_step<4>(v, asc, lane);
  v = tk_bitonic_step<2>(v, asc, lane);
  v = tk_bitonic_step<1>(v, asc, lane);
  return v;
}

__device__ __forceinline__ unsigned long long tk_bitonic_sort32(
    unsigned long long v, bool asc, int lane) {
  v = tk_bitonic_sort16(v, (lane & 16) != 0, lane);
  return tk_bitonic_merge32(v, asc, lane);
}

__device__ __forceinline__ void tk_wave_insert_one(
    unsigned long long& a, unsigned long long k1, int lane) {
  const unsigned long long prev = gen_shfl_up_u64(a, 1u);
  const bool gt = (k1 > a);
  const bool prev_gt = (lane > 0) && (k1 > prev);
  a = gt ? (prev_gt ? prev : k1) : a;
}

// Merge one 32-lane batch of keys into the wave's descending sorted top-R state `a`, skipping
// batches where no key beats the current R-th largest key `thresh`.
__device__ __forceinline__ void tk_wave_merge32(
    unsigned long long& a, unsigned long long& thresh, unsigned long long k, int R, int lane) {
  const bool hit = (k > thresh);
  const uint32_t mask = tk_ballot32(hit);
  if (!mask) return;
  const uint32_t m1 = mask & (mask - 1u);
  if (m1 == 0u) {
    tk_wave_insert_one(a, gen_shfl_u64(k, __builtin_ctz(mask)), lane);
  } else if ((m1 & (m1 - 1u)) == 0u) {
    const unsigned long long k0 = gen_shfl_u64(k, __builtin_ctz(mask));
    const unsigned long long k1 = gen_shfl_u64(k, __builtin_ctz(m1));
    tk_wave_insert_one(a, k0, lane);
    tk_wave_insert_one(a, k1, lane);
  } else {
    unsigned long long b = hit ? k : 0ull;
    b = tk_bitonic_sort32(b, true, lane);
    a = (a > b) ? a : b;
    a = tk_bitonic_merge32(a, false, lane);
  }
  thresh = gen_shfl_u64(a, R - 1);
}

// The insert's only guard is its own key compare. Every stage and the merge rank on the key
// alone, so they agree on one total order (including ties and NaN).
template <int PT>
__device__ __forceinline__ void tk_insert(unsigned long long* t, unsigned long long k) {
  if (k > t[PT - 1]) {
    unsigned long long c = k;
#pragma unroll
    for (int q = 0; q < PT; q++) {
      const unsigned long long hi = t[q] > c ? t[q] : c;
      c = t[q] > c ? c : t[q];
      t[q] = hi;
    }
  }
}

template <int PT>
__device__ __forceinline__ void tk_insert32(uint32_t* t, uint32_t k) {
  if (k > t[PT - 1]) {
    uint32_t c = k;
#pragma unroll
    for (int q = 0; q < PT; q++) {
      const uint32_t hi = tk_max_u32(t[q], c);
      c = tk_min_u32(t[q], c);
      t[q] = hi;
    }
  }
}

template <int PT>
__device__ __forceinline__ void tk_insert_vec8_u32(
    uint32_t* t, const u4v_tk& p, unsigned local_base, uint32_t wave_floor) {
  const uint32_t o0 = tk_ord16x2(p[0]);
  const uint32_t o1 = tk_ord16x2(p[1]);
  const uint32_t o2 = tk_ord16x2(p[2]);
  const uint32_t o3 = tk_ord16x2(p[3]);
  const uint32_t thr = tk_max_u32(wave_floor, t[PT - 1] >> 16);
  if (tk_max8_ord16(o0, o1, o2, o3) < thr) return;
  const uint32_t os[4] = { o0, o1, o2, o3 };
#pragma unroll
  for (int e = 0; e < 4; e++) {
    const uint32_t lo = os[e] & 0xFFFFu;
    if (lo >= thr)
      tk_insert32<PT>(t, (lo << 16) | (0xFFFFu - (local_base + 2u * e)));
    const uint32_t hi = os[e] >> 16;
    if (hi >= thr)
      tk_insert32<PT>(t, (os[e] & 0xFFFF0000u) | (0xFFFFu - (local_base + 2u * e + 1u)));
  }
}

// One reduction round over the wave: every lane gets the winner and its owner drops its head. No
// LDS and no barrier.
template <int PT>
__device__ __forceinline__ unsigned long long tk_round(unsigned long long* t) {
  unsigned long long m = t[0];
  m = tk_xor_max<16>(m);
  m = tk_xor_max<8>(m);
  m = tk_xor_max<4>(m);
  m = tk_xor_max<2>(m);
  m = tk_xor_max<1>(m);
  if (m && t[0] == m) {
#pragma unroll
    for (int q = 0; q < PT - 1; q++) t[q] = t[q + 1];
    t[PT - 1] = 0ull;
  }
  return m;
}

template <int PT>
__device__ __forceinline__ uint32_t tk_round32(uint32_t* t) {
  uint32_t m = t[0];
  m = tk_xor_max32<16>(m);
  m = tk_xor_max32<8>(m);
  m = tk_xor_max32<4>(m);
  m = tk_xor_max32<2>(m);
  m = tk_xor_max32<1>(m);
  if (m && t[0] == m) {
#pragma unroll
    for (int q = 0; q < PT - 1; q++) t[q] = t[q + 1];
    t[PT - 1] = 0u;
  }
  return m;
}

// Compact 32-bit stage-1 body for CH <= 65528: packs (ord16, ~local_idx) into one uint32_t so
// per-lane lists, inserts, and wave reductions run in 32-bit registers and single-cycle max/min,
// with a 16-bit vector pre-filter against max(wave_floor, t[PT - 1] >> 16).
template <int PT>
__device__ __forceinline__ void gen_rowtopk_stage1_u32_body(
    const unsigned short* __restrict__ Y, unsigned long long* __restrict__ P,
    int N, int RC, int NCH, int CH) {
  const int m = blockIdx.y;
  const int c = blockIdx.x * (int)(blockDim.x >> 5) + (int)(threadIdx.x >> 5);
  if (c >= NCH) return;
  const int lane = threadIdx.x & 31;
  const int c0 = c * CH;
  int c1 = c0 + CH;
  if (c1 > N) c1 = N;

  uint32_t t[PT];
#pragma unroll
  for (int q = 0; q < PT; q++) t[q] = 0u;

  const unsigned short* row = Y + (size_t)m * N;
  const int v0 = c0 >> 3, v1 = c1 >> 3;
  const int step = GEN_TOPK_WAVE * 2;
  int vb = v0;
  uint32_t wave_floor = 0u;
  for (; vb + step <= v1; vb += step) {
    const int v = vb + lane;
    const u4v_tk p0 = *(gen_tk_gv4)(row + (size_t)v * 8);
    const u4v_tk p1 = *(gen_tk_gv4)(row + (size_t)(v + GEN_TOPK_WAVE) * 8);
    tk_insert_vec8_u32<PT>(t, p0, (unsigned)((v - v0) * 8), wave_floor);
    tk_insert_vec8_u32<PT>(t, p1, (unsigned)((v + GEN_TOPK_WAVE - v0) * 8), wave_floor);
    wave_floor = tk_wave_floor16(t[0] >> 16, RC);
  }
  for (int v = vb + lane; v < v1; v += GEN_TOPK_WAVE) {
    const u4v_tk p = *(gen_tk_gv4)(row + (size_t)v * 8);
    tk_insert_vec8_u32<PT>(t, p, (unsigned)((v - v0) * 8), wave_floor);
  }
  for (int i = (v1 << 3) + lane; i < c1; i += GEN_TOPK_WAVE) {
    const uint32_t o = tk_ord16(row[i]);
    if (o >= wave_floor)
      tk_insert32<PT>(t, (o << 16) | (0xFFFFu - (unsigned)(i - c0)));
  }

  unsigned long long* out = P + ((size_t)m * NCH + c) * RC;
  if (RC <= GEN_TOPK_WAVE) {
    uint32_t win = 0u;
    for (int r = 0; r < RC; r++) {
      const uint32_t w = tk_round32<PT>(t);
      if (lane == r) win = w;
    }
    if (lane < RC) out[lane] = tk_expand_u32(win, (unsigned)c0);
  } else {
    for (int r = 0; r < RC; r++) {
      const uint32_t w = tk_round32<PT>(t);
      if (lane == 0) out[r] = tk_expand_u32(w, (unsigned)c0);
    }
  }
}

template <int PT>
__global__ __launch_bounds__(GEN_TOPK_WAVE * GEN_TOPK_WPB) void gen_rowtopk_stage1_u32_kernel(
    const unsigned short* __restrict__ Y, unsigned long long* __restrict__ P,
    int N, int RC, int NCH, int CH) {
  gen_rowtopk_stage1_u32_body<PT>(Y, P, N, RC, NCH, CH);
}

template <int PT>
__global__ __launch_bounds__(GEN_TOPK_WAVE * GEN_TOPK_WPB) void r4dchain_rowtopk_stage1_u32(
    const unsigned short* __restrict__ Y, unsigned long long* __restrict__ P,
    int N, int RC, int NCH, int CH) {
  gen_chain_wait_vec();
  gen_rowtopk_stage1_u32_body<PT>(Y, P, N, RC, NCH, CH);
  gen_chain_done();
}

// 64-bit fallback stage-1 body for chunks wider than GEN_TOPK_CH_U32 (e.g. explicit nch = 1 on
// a large N). Uses the same 16-bit vector pre-filter and wave-floor bound.
template <int PT>
__device__ __forceinline__ void gen_rowtopk_stage1_body(
    const unsigned short* __restrict__ Y, unsigned long long* __restrict__ P,
    int N, int RC, int NCH, int CH) {
  const int m = blockIdx.y;
  const int c = blockIdx.x * (int)(blockDim.x >> 5) + (int)(threadIdx.x >> 5);
  if (c >= NCH) return;
  const int lane = threadIdx.x & 31;
  const int c0 = c * CH;
  int c1 = c0 + CH;
  if (c1 > N) c1 = N;

  unsigned long long t[PT];
#pragma unroll
  for (int q = 0; q < PT; q++) t[q] = 0ull;

  const unsigned short* row = Y + (size_t)m * N;
  const int v0 = c0 >> 3, v1 = c1 >> 3;
  const int step = GEN_TOPK_WAVE * 2;
  int vb = v0;
  uint32_t wave_floor = 0u;
  auto insert_vec8_u64 = [&](const u4v_tk& p, unsigned base) {
    const uint32_t o0 = tk_ord16x2(p[0]);
    const uint32_t o1 = tk_ord16x2(p[1]);
    const uint32_t o2 = tk_ord16x2(p[2]);
    const uint32_t o3 = tk_ord16x2(p[3]);
    const uint32_t thr = tk_max_u32(wave_floor, (uint32_t)(t[PT - 1] >> 48));
    if (tk_max8_ord16(o0, o1, o2, o3) < thr) return;
#pragma unroll
    for (int e = 0; e < 4; e++) {
      tk_insert<PT>(t, tk_key((unsigned short)(p[e] & 0xFFFFu), base + 2u * e));
      tk_insert<PT>(t, tk_key((unsigned short)(p[e] >> 16), base + 2u * e + 1u));
    }
  };
  for (; vb + step <= v1; vb += step) {
    const int v = vb + lane;
    const u4v_tk p0 = *(gen_tk_gv4)(row + (size_t)v * 8);
    const u4v_tk p1 = *(gen_tk_gv4)(row + (size_t)(v + GEN_TOPK_WAVE) * 8);
    insert_vec8_u64(p0, (unsigned)(v * 8));
    insert_vec8_u64(p1, (unsigned)((v + GEN_TOPK_WAVE) * 8));
    wave_floor = tk_wave_floor16((uint32_t)(t[0] >> 48), RC);
  }
  for (int v = vb + lane; v < v1; v += GEN_TOPK_WAVE) {
    const u4v_tk p = *(gen_tk_gv4)(row + (size_t)v * 8);
    insert_vec8_u64(p, (unsigned)(v * 8));
  }
  for (int i = (v1 << 3) + lane; i < c1; i += GEN_TOPK_WAVE) {
    if (tk_ord16(row[i]) >= wave_floor)
      tk_insert<PT>(t, tk_key(row[i], (unsigned)i));
  }

  unsigned long long* out = P + ((size_t)m * NCH + c) * RC;
  if (RC <= GEN_TOPK_WAVE) {
    unsigned long long win = 0ull;
    for (int r = 0; r < RC; r++) {
      const unsigned long long w = tk_round<PT>(t);
      if (lane == r) win = w;
    }
    if (lane < RC) out[lane] = win;
  } else {
    for (int r = 0; r < RC; r++) {
      const unsigned long long w = tk_round<PT>(t);
      if (lane == 0) out[r] = w;
    }
  }
}
template <int PT>
__global__ __launch_bounds__(GEN_TOPK_WAVE * GEN_TOPK_WPB) void gen_rowtopk_stage1_kernel(
    const unsigned short* __restrict__ Y, unsigned long long* __restrict__ P,
    int N, int RC, int NCH, int CH) {
    gen_rowtopk_stage1_body<PT>(Y, P, N, RC, NCH, CH);
}
template <int PT>
__global__ __launch_bounds__(GEN_TOPK_WAVE * GEN_TOPK_WPB) void r4dchain_rowtopk_stage1(
    const unsigned short* __restrict__ Y, unsigned long long* __restrict__ P,
    int N, int RC, int NCH, int CH) {
    gen_chain_wait_vec();
    gen_rowtopk_stage1_body<PT>(Y, P, N, RC, NCH, CH);
    gen_chain_done();
}

// `off` is the first global column this rank's plane stands for, and `OP` the optional (id, value)
// pair plane an all-gather moves: eight bytes an entry, an int32 id in the first float slot, the
// layout core/sample/sampler.h holds as buf_pairs_. Both are inert at off = 0 with OP null, which
// is the single-rank launch bit for bit.
//
// An empty slot is not token `off`. A chunk that ran out of candidates leaves a zero key; OI gets
// column 0 for it, without the offset, so a pad cannot look like this rank's first real token. The
// pair plane writes -1, the sentinel the merge drops (not -INFINITY, a valid masked logit).
// Maintains the exact descending top-R across the 32 lanes in one 64-bit register per lane via
// ballot-filtered streaming bitonic merges (zero per-lane candidate array, coalesced output writes).
__device__ __forceinline__ void gen_rowtopk_stage2_body(
    const unsigned long long* __restrict__ P, float* __restrict__ OV, int* __restrict__ OI,
    float* __restrict__ OP, int off, int R, int n) {
  const int m = blockIdx.x;
  const int lane = threadIdx.x;

  unsigned long long a = 0ull;
  unsigned long long thresh = 0ull;
  const unsigned long long* const p = P + (size_t)m * n;

  int base = 0;
  constexpr int STEP = GEN_TOPK_WAVE * GEN_TOPK_UNROLL;
  for (; base + STEP <= n; base += STEP) {
    unsigned long long kv[GEN_TOPK_UNROLL];
#pragma unroll
    for (int u = 0; u < GEN_TOPK_UNROLL; u++)
      kv[u] = p[base + u * GEN_TOPK_WAVE + lane];
#pragma unroll
    for (int u = 0; u < GEN_TOPK_UNROLL; u++)
      tk_wave_merge32(a, thresh, kv[u], R, lane);
  }
  for (; base < n; base += GEN_TOPK_WAVE) {
    const unsigned long long k = (base + lane < n) ? p[base + lane] : 0ull;
    tk_wave_merge32(a, thresh, k, R, lane);
  }

  if (lane < R) {
    const float v = a ? tk_val(a) : -INFINITY;
    OV[(size_t)m * R + lane] = v;
    OI[(size_t)m * R + lane] = a ? tk_idx(a) + off : 0;
    if (OP) {
      float* const q = OP + ((size_t)m * R + lane) * 2;
      const int id = a ? tk_idx(a) + off : -1;
      __builtin_memcpy(q, &id, sizeof(int));
      q[1] = v;
    }
  }
}
__global__ __launch_bounds__(GEN_TOPK_WAVE) void gen_rowtopk_stage2_kernel(
    const unsigned long long* __restrict__ P, float* __restrict__ OV, int* __restrict__ OI,
    float* __restrict__ OP, int off, int R, int n) {
    gen_rowtopk_stage2_body(P, OV, OI, OP, off, R, n);
}
__global__ __launch_bounds__(GEN_TOPK_WAVE) void r4dchain_rowtopk_stage2(
    const unsigned long long* __restrict__ P, float* __restrict__ OV, int* __restrict__ OI,
    float* __restrict__ OP, int off, int R, int n) {
    gen_chain_wait_vec();
    gen_rowtopk_stage2_body(P, OV, OI, OP, off, R, n);
    gen_chain_done();
}

// Chunks are a multiple of eight columns so stage 1 stays on the vector load; the last one is
// clamped to N rather than padded (a padded tail would need a mask per element). The caller sizes
// `partial` from gen_rowtopk_bf16_chunks, so the rounding lives here only.
static int rowtopk_chunk_width(int N, int NCH) {
  const int CH = ((N + NCH - 1) / NCH + 7) & ~7;
  return CH < 8 ? 8 : CH;
}

int gen_rowtopk_bf16_chunks(int N, int NCH) {
  const int CH = rowtopk_chunk_width(N, NCH);
  return (N + CH - 1) / CH;
}

// Spread chunks across CUs at small M while keeping the block count <= 64 (inside chain_room)
// and wpb >= 2 (full wave64 on CDNA, full WGP spread on RDNA4).
static int rowtopk_stage1_wpb(int M, int nch) {
  if ((long long)M * nch <= 256) {
    if ((long long)M * ((nch + 1) / 2) <= 64) return 2;
    if ((long long)M * ((nch + 3) / 4) <= 64) return 4;
  }
  return GEN_TOPK_WPB;
}

// The top-R over one rank's slice of a wider plane: `off` is the slice's first global column, and
// `outp` (optional, 0 for none) is the M*R (int32 id, float value) pair plane an all-gather moves
// so ranks can agree on a global top-R without gathering the plane.
static int rowtopk_bf16_sharded_emit(long y, long partial, long outv, long outi, long outp,
                                     int M, int N, int R, int RC, int NCH, int PT1, int off,
                                     RadStream stream, bool chain = false) {
  int emit_rc = RAD_OK;
  // R <= PT2 is what makes stage 2 exact for any candidates; a real limit, so checked, not
  // clamped.
  if (M < 1 || M > 65535 || N < 1 || N % 8 || R < 1 || R > GEN_TOPK_PT2 || RC < 1 ||
      RC > PT1 * GEN_TOPK_WAVE || NCH < 1)
    return GEN_NO(RAD_E_SHAPE);
  const int CH  = rowtopk_chunk_width(N, NCH);
  const int nch = (N + CH - 1) / CH;
  const int wpb = rowtopk_stage1_wpb(M, nch);
  const dim3 g1((unsigned)((nch + wpb - 1) / wpb), (unsigned)M);
  const dim3 b1((unsigned)(GEN_TOPK_WAVE * wpb));
  const bool use_u32 = (CH <= GEN_TOPK_CH_U32);
#define GEN_TK_S1(PT)                                                                             \
  emit_rc = GEN_EMIT(stream,                                                                      \
                     use_u32 ? (chain ? r4dchain_rowtopk_stage1_u32<PT>                           \
                                      : gen_rowtopk_stage1_u32_kernel<PT>)                        \
                             : (chain ? r4dchain_rowtopk_stage1<PT>                               \
                                      : gen_rowtopk_stage1_kernel<PT>),                           \
                     g1, b1, 0,                                                                   \
                     (const unsigned short*)y, (unsigned long long*)partial, N, RC, nch, CH)
  switch (PT1) {
    case 2: GEN_TK_S1(2); break;
    case 4: GEN_TK_S1(4); break;
    case 8: GEN_TK_S1(8); break;
    case 16: GEN_TK_S1(16); break;
    default: return GEN_NO(RAD_E_INVAL);
  }
#undef GEN_TK_S1
  if (emit_rc != RAD_OK) return emit_rc;
  return GEN_EMIT(stream, (chain ? r4dchain_rowtopk_stage2 : gen_rowtopk_stage2_kernel),
                  dim3((unsigned)M), dim3(GEN_TOPK_WAVE), 0,
                  (const unsigned long long*)partial, (float*)outv, (int*)outi,
                  (float*)outp, off, R, nch * RC);
}

// ============================================================ the vocab-parallel merge
//
// The other half of a sharded top-R. Each rank ran the two stages over its own slice and wrote an
// [M, R, 2] pair plane (int32 global id, float value); an all-gather concatenated those into
// [M, W*R, 2] with rank r's at [r*R, (r+1)*R). This picks the R largest of the W*R and writes them
// in stage 2's (idx, val) form.
//
// The key is the same 64-bit integer, built from the float's bits, so a round is a plain max and
// ties break on the lower id, which makes this equal to a top-R over the unsharded plane. A pad
// carries id -1 and is skipped (a sentinel, since -INFINITY is a legitimate masked logit).
//
// One wave per row over W*R entries via wave-local bitonic sort/merge (zero per-lane array,
// coalesced 8B pair loads and parallel output stores).
__device__ __forceinline__ unsigned long long tk_key_f32(float v, unsigned id) {
  unsigned u = __float_as_uint(v);
  u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return ((unsigned long long)u << 32) | (unsigned)(0xFFFFFFFFu - id);
}

// The body; the plain kernel and its chained form (gen_chain.h) wrap it below.
__device__ __forceinline__ void gen_rowtopk_merge_body(
    const float* __restrict__ G, float* __restrict__ OV, int* __restrict__ OI, int R, int n) {
  const int m = blockIdx.x;
  const int lane = threadIdx.x;
  const float* const row = G + (size_t)m * n * 2;
  const bool aligned8 = ((uintptr_t)G & 7u) == 0u;

  auto load_key = [&](int i) -> unsigned long long {
    if (i >= n) return 0ull;
    int id;
    float v;
    if (aligned8) {
      const uint2 pr = *(const uint2*)(row + (size_t)i * 2);
      id = (int)pr.x;
      v = __uint_as_float(pr.y);
    } else {
      __builtin_memcpy(&id, row + (size_t)i * 2, sizeof(int));
      v = row[(size_t)i * 2 + 1];
    }
    return id < 0 ? 0ull : tk_key_f32(v, (unsigned)id);
  };

  unsigned long long a = load_key(lane);
  if (n <= 16) {
    a = tk_bitonic_sort16(a, false, lane);
  } else {
    a = tk_bitonic_sort32(a, false, lane);
    if (n > 32) {
      unsigned long long thresh = gen_shfl_u64(a, R - 1);
      for (int base = 32; base < n; base += GEN_TOPK_WAVE)
        tk_wave_merge32(a, thresh, load_key(base + lane), R, lane);
    }
  }

  if (lane < R) {
    OV[(size_t)m * R + lane] = a ? tk_val(a) : -INFINITY;
    OI[(size_t)m * R + lane] = a ? tk_idx(a) : -1;
  }
}
__global__ __launch_bounds__(GEN_TOPK_WAVE) void gen_rowtopk_merge_kernel(
    const float* __restrict__ G, float* __restrict__ OV, int* __restrict__ OI, int R, int n) {
    gen_rowtopk_merge_body(G, OV, OI, R, n);
}
__global__ __launch_bounds__(GEN_TOPK_WAVE) void r4dchain_rowtopk_merge(
    const float* __restrict__ G, float* __restrict__ OV, int* __restrict__ OI, int R, int n) {
    gen_chain_wait_vec();
    gen_rowtopk_merge_body(G, OV, OI, R, n);
    gen_chain_done();
}


enum { T_X = 0, T_IDX, T_VAL, T_PAIRS, T_IDS };

static int topk_params(const RadArgs* a,
                       const RadTensor** x, const RadTensor** idx, const RadTensor** val,
                       long long* M, long long* N, long long* R, int* RC, int* NCH, int* PT1) {
    *x   = gen_opt(a, T_X);
    *idx = gen_opt(a, T_IDX);
    *val = gen_opt(a, T_VAL);
    /* The scratch sizer runs at declare, with no tensors, through this same function. `M` and `N`
     * are declared parameters of this op for that reason (spec §2.1) and serve as the fallback;
     * when the tensor is present it wins, since a band ceiling is only an upper bound. */
    if (*x) {
        if ((*x)->rank != 2 || !gen_contig(*x)) return GEN_NO(RAD_E_STRIDE);
        *M = (*x)->shape[0];
        *N = (*x)->shape[1];
    } else {
        *M = gen_geti_or(a, "M", 0);
        *N = gen_geti_or(a, "N", 0);
    }
    *R = gen_geti_or(a, "R", 0);
    if (*M < 1 || *N < 1) return GEN_NO(RAD_E_SHAPE);
    if (*N % 8) return GEN_NO(RAD_E_SHAPE);
    if (*R < 1 || *R > 32) return GEN_NO(RAD_E_SHAPE);

    const int cfg_pt1 = (int)gen_geti_or(a, "pt1", 8);
    const int cfg_nch = (int)gen_geti_or(a, "nch", 0);
    *PT1 = cfg_pt1;
    if (*PT1 != 2 && *PT1 != 4 && *PT1 != 8 && *PT1 != 16) return GEN_NO(RAD_E_INVAL);
    *RC  = (int)*R;
    if (*RC > *PT1 * 32) return GEN_NO(RAD_E_SHAPE);
    /* NCH is a requested chunk count. 0 means one chunk per 2048 columns, at least one, the shape
     * the MoE router this kernel serves runs. */
    *NCH = cfg_nch > 0 ? cfg_nch : (int)((*N + 2047) / 2048);
    if (*NCH < 1) *NCH = 1;
    return RAD_OK;
}

extern "C" int64_t gen_rad_rowtopk_scratch(const RadArgs* a) {
    const RadTensor *x, *idx, *val;
    long long M, N, R;
    int RC, NCH, PT1;
    int rc = topk_params(a, &x, &idx, &val, &M, &N, &R, &RC, &NCH, &PT1);
    if (rc != RAD_OK) return rc;
    /* The chunk width is rounded inside rowtopk_chunk_width, so the count is queried here.
     * For wide unconfigured planes at small R, reserve enough partial slots for 1024-column chunks
     * at M <= 2 so decode rows can saturate all CUs without overflowing the declared band scratch. */
    const int nch = gen_rowtopk_bf16_chunks((int)N, NCH);
    int64_t total_chunks = (int64_t)M * nch;
    if (gen_geti_or(a, "nch", 0) <= 0 && N >= 32768 && R <= 16) {
        const int nch_wide = gen_rowtopk_bf16_chunks((int)N, (int)((N + 1023) / 1024));
        const int64_t m_cap = M < 2 ? M : 2;
        if (m_cap * nch_wide > total_chunks) total_chunks = m_cap * nch_wide;
    }
    return total_chunks * RC * (int64_t)sizeof(unsigned long long);
}

extern "C" int gen_rad_rowtopk(const RadArgs* a, RadStream stream) {
    const RadTensor *x, *idx, *val;
    long long M, N, R;
    int RC, NCH, PT1;
    int rc = topk_params(a, &x, &idx, &val, &M, &N, &R, &RC, &NCH, &PT1);
    if (rc != RAD_OK) return rc;
    if (!x || !idx || !val) return GEN_NO(RAD_E_INVAL);
    if (!gen_contig(idx) || !gen_contig(val)) return GEN_NO(RAD_E_STRIDE);

    int nch = gen_rowtopk_bf16_chunks((int)N, NCH);
    int64_t need = (int64_t)M * nch * RC * (int64_t)sizeof(unsigned long long);
    if (!a->scratch || a->scratch_bytes < need) return GEN_NO(RAD_E_SCRATCH);
    if (gen_geti_or(a, "nch", 0) <= 0 && M <= 2 && N >= 32768 && R <= 16) {
        const int req_wide = (int)((N + 1023) / 1024);
        const int nch_wide = gen_rowtopk_bf16_chunks((int)N, req_wide);
        const int64_t need_wide = (int64_t)M * nch_wide * RC * (int64_t)sizeof(unsigned long long);
        if (a->scratch_bytes >= need_wide) {
            NCH = req_wide;
            nch = nch_wide;
            need = need_wide;
        }
    }
    (void)nch;
    (void)need;

    /* The vocab-parallel form; both halves optional. `vocab_off` shifts the reported columns to
     * global ids, and `pairs` is the [M, R, 2] plane an all_gather moves. Absent and zero is the
     * single-rank launch, bit for bit. */
    const RadTensor* pairs = gen_opt(a, T_PAIRS);
    const long long off = gen_geti_or(a, "vocab_off", 0);
    if (off < 0) return GEN_NO(RAD_E_SHAPE);
    /* An `ids` table (a shortlist head) is the f32 form's: its heads write f32 logits. */
    if (gen_opt(a, T_IDS)) return GEN_NO(RAD_E_UNSUPPORTED);
    if (pairs) {
        if (pairs->dtype != RAD_F32 || !gen_contig(pairs)) return GEN_NO(RAD_E_STRIDE);
        if (gen_numel(pairs) < M * R * 2) return GEN_NO(RAD_E_SHAPE);
    }

    /* The chained forms at decode heights, where the row resolved with `chain`. */
    const bool ch = gen_geti_or(a, "chain", 0) != 0 && M <= 64;
    return rowtopk_bf16_sharded_emit(gen_addr(x), (long)(uintptr_t)a->scratch, gen_addr(val),
                                     gen_addr(idx), pairs ? gen_addr(pairs) : 0,
                                     (int)M, (int)N, (int)R, RC, NCH, PT1, (int)off, stream, ch);
}

/* ------------------------------------------------------------------ row_topk_merge
 *
 * The R largest of the all-gathered per-rank candidate sets. No variants and no scratch: one wave
 * per row over world_size * R pairs, so its cost is its launch; it only has to be exact. */
// Up to eight shards of eight candidates span at most two slots in each lane.
// Keep the original wave rounds, including the simultaneous retirement
// of identical winners held by multiple lanes on duplicate-id inputs.
template <class CH>
__global__ __launch_bounds__(32) void dsp8_merge(unsigned count, const float* __restrict__ G,
                                                 float* __restrict__ OV, int* __restrict__ OI) {
    if (CH::on) gen_chain_wait_vec();
    const unsigned lane = threadIdx.x;
    unsigned long long t[2] = {0ull, 0ull};
    for (unsigned i = lane; i < count; i += 32) {
        int id;
        __builtin_memcpy(&id, G + 2 * i, sizeof(int));
        if (id >= 0) tk_insert<2>(t, tk_key_f32(G[2 * i + 1], (unsigned)id));
    }
    unsigned long long out = 0ull;
#pragma unroll
    for (unsigned i = 0; i < 8; i++) {
        const auto k = tk_round<2>(t);
        if (i == lane) out = k;
    }
    if (lane < 8) {
        OI[lane] = out ? tk_idx(out) : -1;
        OV[lane] = out ? tk_val(out) : -INFINITY;
    }
    if (CH::on) gen_chain_done();
}

extern "C" int gen_rad_rowtopk_merge(const RadArgs* a, RadStream s) {
    const RadTensor* g   = gen_opt(a, 0);
    const RadTensor* idx = gen_opt(a, 1);
    const RadTensor* val = gen_opt(a, 2);
    if (!g || !idx || !val) return GEN_NO(RAD_E_INVAL);
    if (g->dtype != RAD_F32 || !gen_contig(g)) return GEN_NO(RAD_E_STRIDE);
    if (!gen_contig(idx) || !gen_contig(val)) return GEN_NO(RAD_E_STRIDE);

    /* M comes from the operand: the `M` parameter is a band ceiling, and the gathered plane is
     * narrowed to the step's rows, so sizing the checks by the parameter would refuse real calls.
     * The parameter is the fallback for a sizing query made before there are tensors. */
    const long long M = (g->rank >= 1) ? g->shape[0] : gen_geti_or(a, "M", 0);
    const long long R = gen_geti_or(a, "R", 0);
    const long long W = gen_geti_or(a, "world_size", 0);
    if (M < 1 || R < 1 || W < 1) return GEN_NO(RAD_E_SHAPE);
    if (R > 32) return GEN_NO(RAD_E_SHAPE);
    if (gen_numel(g) < M * W * R * 2) return GEN_NO(RAD_E_SHAPE);
    if (gen_numel(idx) < M * R || gen_numel(val) < M * R) return GEN_NO(RAD_E_SHAPE);

    /* R <= PT2 makes the merge exact for any candidates (one lane can hold the whole answer). */
    const bool ch = gen_geti_or(a, "chain", 0) != 0 && M <= 64;
    if (M == 1 && W <= 8 && R == 8 && idx->dtype == RAD_I32 && val->dtype == RAD_F32)
        return GEN_EMIT(s, (ch ? dsp8_merge<r4dchain> : dsp8_merge<GenUnchained>), dim3(1), dim3(32), 0,
                        unsigned(W * R), (const float*)g->data, (float*)val->data, (int*)idx->data);
    return GEN_EMIT(s, (ch ? r4dchain_rowtopk_merge : gen_rowtopk_merge_kernel), dim3((unsigned)M),
                    dim3(GEN_TOPK_WAVE), 0, (const float*)g->data, (float*)val->data,
                    (int*)idx->data, (int)R, (int)(W * R));
}


/* ================================================================== row_topk over f32
 *
 * The same op over an f32 matrix: a GGUF head's logits (logits_gemm_ggml stores f32), as DSpark's
 * drafter reads them. It computes ref_row_topk's answer for any data but NaN:
 *
 *   * Exact by construction. A chunk keeps its top-R (RC = R) and every lane's list is PT >= R
 *     deep, so no distribution of a chunk's top-R over the lanes can lose one; stage 2 is PT2 = 32
 *     >= R deep for the same reason. No tunable trades that away.
 *   * libref compares floats, so -0 and +0 are one value and tie on the lower column. The key
 *     orders -0 as +0 (tk_key_f32z), and stage 2 reads the winner's value back from `x`, so the
 *     reported value keeps its own sign.
 *   * An unfilled slot (N < R) reports libref's id -1 in `idx` and `pairs` and -inf in `val`;
 *     `vocab_off` shifts real columns only.
 *   * Any N: shards of an uneven vocabulary need not be a multiple of the vector width. Each chunk
 *     reads its 16-byte-aligned middle as float4 with a scalar head and tail; any row pitch.
 *
 * NaN is outside the contract: the key orders a positive NaN above +inf, while ref_row_topk's float
 * compares give no total order with one present. */
#define GEN_TOPK_F32_CH 1024   // columns a stage-1 chunk: 4 KB, eight float4 loads a lane

__device__ __forceinline__ unsigned long long tk_key_f32z(float v, unsigned idx) {
  unsigned u = __float_as_uint(v);
  if ((u << 1) == 0u) u = 0u;                       // -0 orders as +0, as a float compare sees it
  u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return ((unsigned long long)u << 32) | (unsigned)(0xFFFFFFFFu - idx);
}

// Single-sequence Markov proposal top-8. The key, scratch, id,
// padding, and signed-zero behavior are shared with gen_rowtopk_f32_*.
using dsp8_key = unsigned long long;

template <int MASK, int DIR> __device__ __forceinline__ dsp8_key dsp8_pair(dsp8_key x, unsigned lane) {
    const auto other = gen_xor_lane_u64<MASK>(x);
    return ((lane & DIR) == 0) == (x >= other) ? x : other;
}

__device__ __forceinline__ dsp8_key dsp8_halve(dsp8_key x, unsigned lane) {
    x = dsp8_pair<4, 4>(x, lane);
    x = dsp8_pair<2, 2>(x, lane);
    return dsp8_pair<1, 1>(x, lane);
}

// Each 8-lane group is sorted descending. Compare to the reversed
// neighboring group and keep the larger half. The survivors form a
// bitonic sequence and the three compare-exchanges restore the order.
// The second half holds the same eight winners after the bitonic merge.
__device__ __forceinline__ dsp8_key dsp8_merge32(dsp8_key x, unsigned lane) {
    x = dsp8_halve(tk_xor_max<15>(x), lane);
    return dsp8_halve(tk_xor_max<23>(x), lane);
}

__device__ __forceinline__ dsp8_key dsp8_sort32(dsp8_key x, unsigned lane) {
    x = dsp8_pair<1, 1>(x, lane);
    x = dsp8_pair<3, 2>(x, lane);
    x = dsp8_pair<1, 1>(x, lane);
    x = dsp8_pair<7, 4>(x, lane);
    x = dsp8_pair<2, 2>(x, lane);
    x = dsp8_pair<1, 1>(x, lane);
    return dsp8_merge32(x, lane);
}

// Eight waves each have eight sorted winners in lanes [0,7]. Return the
// block's sorted top eight in wave zero. One barrier, 512 bytes of LDS.
__device__ __forceinline__ dsp8_key dsp8_block(dsp8_key x, unsigned lane, dsp8_key* partial) {
    if (lane < 8) partial[(threadIdx.x >> 5) * 8 + lane] = x;
    __syncthreads();
    if (threadIdx.x >= 32) return 0ull;
    auto lo = dsp8_merge32(partial[lane], lane);
    auto hi = dsp8_merge32(partial[lane + 32], lane);
    return dsp8_halve(tk_xor_max<15>((lane & 8) ? hi : lo), lane);
}

__global__ __launch_bounds__(256) void dsp8_s1(const float* __restrict__ X, dsp8_key* __restrict__ P,
                                               int n) {
    __shared__ dsp8_key partial[64];
    const unsigned lane = threadIdx.x & 31;
    const unsigned base = blockIdx.x * 1024 + threadIdx.x;
    dsp8_key keys[4];
#pragma unroll
    for (unsigned i = 0; i < 4; i++) {
        unsigned col = base + i * 256;
        keys[i] = col < (unsigned)n ? tk_key_f32z(X[col], col) : 0ull;
    }
#pragma unroll
    for (unsigned i = 0; i < 4; i++)
        keys[i] = dsp8_sort32(keys[i], lane);
    auto x = (lane & 16) ? ((lane & 8) ? keys[3] : keys[2]) : ((lane & 8) ? keys[1] : keys[0]);
    x = dsp8_block(dsp8_merge32(x, lane), lane, partial);
    if (threadIdx.x < 8) P[blockIdx.x * 8 + lane] = x;
}

__global__ __launch_bounds__(256) void dsp8_s2(const dsp8_key* __restrict__ P,
                                               const float* __restrict__ X, int count, int off,
                                               int* __restrict__ OI, float* __restrict__ OV,
                                               float* __restrict__ OP,
                                               const int* __restrict__ IDS) {
    __shared__ dsp8_key partial[64];
    const unsigned lane = threadIdx.x & 31;
    const auto key = threadIdx.x < (unsigned)count ? P[threadIdx.x] : 0ull;
    auto winners = dsp8_merge32(key, lane);
    // Wider shards have up to 512 tile winners. Both halves contain
    // complete groups of eight, with empty groups padded by zero.
    if (count > 256) {
        unsigned i = threadIdx.x + 256;
        auto other = dsp8_merge32(i < (unsigned)count ? P[i] : 0ull, lane);
        winners = dsp8_halve(tk_xor_max<15>((lane & 8) ? other : winners), lane);
    }
    const auto w = dsp8_block(winners, lane, partial);
    if (threadIdx.x < 8) {
        // Eligible shards have >=8 columns. Read the original word,
        // preserving the sign of zero and any NaN payload.
        const int col = tk_idx(w);
        const int id = IDS ? IDS[col] : (col + off);
        const float v = X[col];
        OI[lane] = id;
        OV[lane] = v;
        __builtin_memcpy(OP + 2 * lane, &id, sizeof(int));
        OP[2 * lane + 1] = v;
    }
}

template <int PT>
__global__ __launch_bounds__(GEN_TOPK_WAVE * GEN_TOPK_WPB) void gen_rowtopk_f32_stage1_kernel(
    const float* __restrict__ X, unsigned long long* __restrict__ P, long long ld, int N, int R,
    int NCH, int CH) {
  const int m = blockIdx.y;
  const int c = blockIdx.x * (int)(blockDim.x >> 5) + (int)(threadIdx.x >> 5);
  if (c >= NCH) return;
  const int lane = threadIdx.x & 31;
  const int c0 = c * CH;
  const int c1 = c0 + CH < N ? c0 + CH : N;

  unsigned long long t[PT];
#pragma unroll
  for (int q = 0; q < PT; q++) t[q] = 0ull;

  const float* const row = X + (size_t)m * (size_t)ld;
  // The aligned middle [h, h + 4 nv) as float4, the columns either side one at a time.
  int h = c0 + (int)(((16u - (unsigned)((uintptr_t)(row + c0) & 15u)) & 15u) >> 2);
  if (h > c1) h = c1;
  const int nv = (c1 - h) >> 2;
  const int tail = h + 4 * nv;
  for (int i = c0 + lane; i < h; i += GEN_TOPK_WAVE)
    tk_insert<PT>(t, tk_key_f32z(row[i], (unsigned)i));
  const float4* const rv = (const float4*)(row + h);
  const int step = GEN_TOPK_WAVE * GEN_TOPK_UNROLL;
  int v = lane;
  for (; v + step - GEN_TOPK_WAVE < nv; v += step) {
    float4 p[GEN_TOPK_UNROLL];
#pragma unroll
    for (int u = 0; u < GEN_TOPK_UNROLL; u++) p[u] = rv[v + u * GEN_TOPK_WAVE];
#pragma unroll
    for (int u = 0; u < GEN_TOPK_UNROLL; u++) {
      const unsigned base = (unsigned)(h + 4 * (v + u * GEN_TOPK_WAVE));
      tk_insert<PT>(t, tk_key_f32z(p[u].x, base));
      tk_insert<PT>(t, tk_key_f32z(p[u].y, base + 1));
      tk_insert<PT>(t, tk_key_f32z(p[u].z, base + 2));
      tk_insert<PT>(t, tk_key_f32z(p[u].w, base + 3));
    }
  }
  for (; v < nv; v += GEN_TOPK_WAVE) {
    const float4 p = rv[v];
    const unsigned base = (unsigned)(h + 4 * v);
    tk_insert<PT>(t, tk_key_f32z(p.x, base));
    tk_insert<PT>(t, tk_key_f32z(p.y, base + 1));
    tk_insert<PT>(t, tk_key_f32z(p.z, base + 2));
    tk_insert<PT>(t, tk_key_f32z(p.w, base + 3));
  }
  for (int i = tail + lane; i < c1; i += GEN_TOPK_WAVE)
    tk_insert<PT>(t, tk_key_f32z(row[i], (unsigned)i));

  unsigned long long* const out = P + ((size_t)m * NCH + c) * R;
  unsigned long long win = 0ull;
  for (int r = 0; r < R; r++) {
    const unsigned long long w = tk_round<PT>(t);
    if (lane == r) win = w;
  }
  if (lane < R) out[lane] = win;
}

__global__ __launch_bounds__(GEN_TOPK_WAVE) void gen_rowtopk_f32_stage2_kernel(
    const unsigned long long* __restrict__ P, const float* __restrict__ X, long long ld,
    float* __restrict__ OV, int* __restrict__ OI, float* __restrict__ OP, long long off, int R,
    int n, const int* __restrict__ IDS) {
  const int m = blockIdx.x;
  const int lane = threadIdx.x;

  unsigned long long a = 0ull;
  unsigned long long thresh = 0ull;
  const unsigned long long* const p = P + (size_t)m * n;

  int base = 0;
  constexpr int STEP = GEN_TOPK_WAVE * GEN_TOPK_UNROLL;
  for (; base + STEP <= n; base += STEP) {
    unsigned long long kv[GEN_TOPK_UNROLL];
#pragma unroll
    for (int u = 0; u < GEN_TOPK_UNROLL; u++)
      kv[u] = p[base + u * GEN_TOPK_WAVE + lane];
#pragma unroll
    for (int u = 0; u < GEN_TOPK_UNROLL; u++)
      tk_wave_merge32(a, thresh, kv[u], R, lane);
  }
  for (; base < n; base += GEN_TOPK_WAVE) {
    const unsigned long long k = (base + lane < n) ? p[base + lane] : 0ull;
    tk_wave_merge32(a, thresh, k, R, lane);
  }

  if (lane < R) {
    // A zero key is an empty slot (the row has fewer than R columns), libref's id -1.
    const int   col = a ? tk_idx(a) : -1;
    const float v   = a ? X[(size_t)m * (size_t)ld + col] : -INFINITY;
    const int   id  = !a ? -1 : IDS ? IDS[col] : (int)((long long)col + off);
    OV[(size_t)m * R + lane] = v;
    OI[(size_t)m * R + lane] = id;
    if (OP) {
      float* const q = OP + ((size_t)m * R + lane) * 2;
      __builtin_memcpy(q, &id, sizeof(int));
      q[1] = v;
    }
  }
}

/* Reads the operands (or, for the scratch sizer at declare, the M/N params). */
static int topk_f32_params(const RadArgs* a, const RadTensor** x, long long* M, long long* N,
                           long long* ld, long long* R) {
  *x = gen_opt(a, T_X);
  *R = gen_geti_or(a, "R", 0);
  if (*x) {
    if ((*x)->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    *N = gen_geti_or(a, "N", (*x)->rank >= 1 ? (*x)->shape[(*x)->rank - 1] : 0);
    if (*N < 1) return GEN_NO(RAD_E_SHAPE);
    *ld = gen_rows_pitch(*x, *N, M);
    if (*ld < 0) return GEN_NO(RAD_E_STRIDE);
  } else {
    *M = gen_geti_or(a, "M", 0);
    *N = gen_geti_or(a, "N", 0);
    *ld = *N;
  }
  if (*M < 1 || *M > 65535 || *N < 1 || *N > 0x7FFFFFFFLL - GEN_TOPK_F32_CH)
    return GEN_NO(RAD_E_SHAPE);
  if (*R < 1 || *R > GEN_TOPK_PT2) return GEN_NO(RAD_E_SHAPE);
  return RAD_OK;
}

extern "C" int64_t gen_rad_rowtopk_f32_scratch(const RadArgs* a) {
  const RadTensor* x;
  long long M, N, ld, R;
  const int rc = topk_f32_params(a, &x, &M, &N, &ld, &R);
  if (rc != RAD_OK) return rc;
  const long long nch = (N + GEN_TOPK_F32_CH - 1) / GEN_TOPK_F32_CH;
  return (int64_t)M * nch * R * (int64_t)sizeof(unsigned long long);
}

extern "C" int gen_rad_rowtopk_f32(const RadArgs* a, RadStream stream) {
  const RadTensor* x;
  long long M, N, ld, R;
  int rc = topk_f32_params(a, &x, &M, &N, &ld, &R);
  if (rc != RAD_OK) return rc;
  const RadTensor* idx   = gen_opt(a, T_IDX);
  const RadTensor* val   = gen_opt(a, T_VAL);
  const RadTensor* pairs = gen_opt(a, T_PAIRS);
  if (!x || !idx || !val) return GEN_NO(RAD_E_INVAL);
  if (idx->dtype != RAD_I32 || val->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
  if (!gen_contig(idx) || !gen_contig(val)) return GEN_NO(RAD_E_STRIDE);
  if (gen_numel(idx) < M * R || gen_numel(val) < M * R) return GEN_NO(RAD_E_SHAPE);
  if (pairs) {
    if (pairs->dtype != RAD_F32 || !gen_contig(pairs)) return GEN_NO(RAD_E_STRIDE);
    if (gen_numel(pairs) < M * R * 2) return GEN_NO(RAD_E_SHAPE);
  }
  const long long off = gen_geti_or(a, "vocab_off", 0);
  /* `ids`: column c reports ids[c] (a shortlist head's token ids) in place of c + vocab_off. */
  const RadTensor* ids = gen_opt(a, T_IDS);
  if (ids && (ids->dtype != RAD_I32 || !gen_contig(ids) || gen_numel(ids) < N))
    return GEN_NO(RAD_E_SHAPE);

  const int nch = (int)((N + GEN_TOPK_F32_CH - 1) / GEN_TOPK_F32_CH);
  const int64_t need = (int64_t)M * nch * R * (int64_t)sizeof(unsigned long long);
  if (!a->scratch || a->scratch_bytes < need) return GEN_NO(RAD_E_SCRATCH);
  unsigned long long* const part = (unsigned long long*)a->scratch;

  if (M == 1 && R == 8 && pairs && N >= 8 && nch <= 64 &&
      (ids || (off >= 0 && off <= 0x7fffffffLL - (N - 1))) &&
      GEN_TOPK_F32_CH == 1024) {
      rc = GEN_EMIT(stream, dsp8_s1, dim3((unsigned)nch), dim3(256), 0, (const float*)x->data, part,
                    (int)N);
      if (rc != RAD_OK) return rc;
      return GEN_EMIT(stream, dsp8_s2, dim3(1), dim3(256), 0, (const unsigned long long*)part,
                      (const float*)x->data, nch * 8, (int)off, (int*)idx->data, (float*)val->data,
                      (float*)pairs->data, ids ? (const int*)ids->data : (const int*)nullptr);
  }

  const int wpb = rowtopk_stage1_wpb((int)M, nch);
  const dim3 g1((unsigned)((nch + wpb - 1) / wpb), (unsigned)M);
  const dim3 b1((unsigned)(GEN_TOPK_WAVE * wpb));
  if (R <= 8)
    rc = GEN_EMIT(stream, gen_rowtopk_f32_stage1_kernel<8>, g1, b1, 0, (const float*)x->data,
                  part, ld, (int)N, (int)R, nch, (int)GEN_TOPK_F32_CH);
  else if (R <= 16)
    rc = GEN_EMIT(stream, gen_rowtopk_f32_stage1_kernel<16>, g1, b1, 0, (const float*)x->data,
                  part, ld, (int)N, (int)R, nch, (int)GEN_TOPK_F32_CH);
  else
    rc = GEN_EMIT(stream, gen_rowtopk_f32_stage1_kernel<32>, g1, b1, 0, (const float*)x->data,
                  part, ld, (int)N, (int)R, nch, (int)GEN_TOPK_F32_CH);
  if (rc != RAD_OK) return rc;
  return GEN_EMIT(stream, gen_rowtopk_f32_stage2_kernel, dim3((unsigned)M), dim3(GEN_TOPK_WAVE), 0,
                  (const unsigned long long*)part, (const float*)x->data, ld, (float*)val->data,
                  (int*)idx->data, pairs ? (float*)pairs->data : (float*)nullptr, off, (int)R,
                  nch * (int)R, ids ? (const int*)ids->data : (const int*)nullptr);
}

// ============================================================== logit_rerank
//
// Exact second half of a coarse top-R: scores R candidates per row against the full-precision
// head (E4M3, INT8, IQR, or BF16), then re-sorts on the exact values.
#define GEN_RERANK_MAX_WPB 16
#define GEN_RERANK_U       6

#define GEN_LOGIT_RERANK_PARAMS                                                                 \
    const unsigned short* __restrict__ X, const int* __restrict__ IN,                           \
    const unsigned char* __restrict__ W, int* __restrict__ OI, float* __restrict__ OV,          \
    float* __restrict__ OP, int R, long K, long voff, long nv, long w_ld

template <bool I8, uint32_t TB = 0, bool BF = false>
__device__ __forceinline__ void gen_logit_rerank_body(GEN_LOGIT_RERANK_PARAMS) {
  __shared__ float s_sc[GEN_TOPK_PT2];
  __shared__ int   s_id[GEN_TOPK_PT2];
  __shared__ int   s_in[GEN_TOPK_PT2];

  const int  m    = blockIdx.x;
  const int  lane = threadIdx.x & (GEN_TOPK_WAVE - 1);
  const int  wv   = threadIdx.x >> 5;
  const int  wpb  = (int)(blockDim.x >> 5);
  const unsigned short* const xr = X + (size_t)m * K;

  // Coalesced vector load of candidate ids into LDS: keeps every load behind gen_chain_wait_vec()
  // in the vector cache and isolates IN reads from OI writes when IN and OI alias.
  if (wv == 0 && lane < R) s_in[lane] = IN[(size_t)m * R + lane];
  gen_lds_barrier();

  for (int r = wv; r < R; r += wpb) {
    const int  gid = s_in[r];
    const long loc = (long)gid - voff;
    const bool own = gid >= 0 && loc >= 0 && loc < nv;
    float acc = 0.0f;
    if constexpr (BF) {
      if (own) {
        const unsigned short* const wr = (const unsigned short*)(W + (size_t)loc * w_ld);
        if ((K & 7) == 0 && ((uintptr_t)X & 15u) == 0u && ((uintptr_t)W & 15u) == 0u) {
          float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
          for (long k = 8L * lane; k < K; k += 256L) {
            const uint4 wv4 = *(const uint4*)(wr + k);
            const uint4 xv4 = *(const uint4*)(xr + k);
            p0 = fmaf(bf16w_lo(wv4.x), bf16w_lo(xv4.x), p0);
            p1 = fmaf(bf16w_hi(wv4.x), bf16w_hi(xv4.x), p1);
            p2 = fmaf(bf16w_lo(wv4.y), bf16w_lo(xv4.y), p2);
            p3 = fmaf(bf16w_hi(wv4.y), bf16w_hi(xv4.y), p3);
            p0 = fmaf(bf16w_lo(wv4.z), bf16w_lo(xv4.z), p0);
            p1 = fmaf(bf16w_hi(wv4.z), bf16w_hi(xv4.z), p1);
            p2 = fmaf(bf16w_lo(wv4.w), bf16w_lo(xv4.w), p2);
            p3 = fmaf(bf16w_hi(wv4.w), bf16w_hi(xv4.w), p3);
          }
          acc = gen_wave_sum32((p0 + p1) + (p2 + p3));
        } else {
          for (long k = lane; k < K; k += GEN_TOPK_WAVE)
            acc = fmaf(bf16_to_f32(wr[k]), bf16_to_f32(xr[k]), acc);
          acc = gen_wave_sum32(acc);
        }
      }
    } else if (own) {
      const unsigned char* const wr = W + (size_t)loc * w_ld;
      const unsigned short* const sr = (const unsigned short*)(wr + (TB ? K / 8 * TB : K));
      [[maybe_unused]] const int8_t* const tab =
          (const int8_t*)(W + ((size_t)nv * w_ld + 255) / 256 * 256);
      const bool ord = (K & 511) == 0;
      bool vec = false;
      if constexpr (TB == 0) vec = ord && ((uintptr_t)X & 15u) == 0u && ((uintptr_t)W & 15u) == 0u;
      if constexpr (TB == 0) {
        if (vec) {
          // Issue up to GEN_RERANK_U * 512 bytes (3072 B) of cold weight codes and their 24 BF16
          // scales in one DRAM burst; xr is hot in L0/L2 and loaded one step at a time to keep
          // VGPRs low (~48) with zero spills.
          for (long k_base = 0; k_base < K; k_base += 512L * GEN_RERANK_U) {
            const long kb_base = k_base >> 7;
            const long rem_kb  = (K - k_base) >> 7;
            const uint32_t s_lane = (lane < 4 * GEN_RERANK_U && lane < rem_kb)
                                  ? (uint32_t)sr[kb_base + lane] : 0u;
            uint4 cw_v[GEN_RERANK_U];
#pragma unroll
            for (int u = 0; u < GEN_RERANK_U; u++) {
              const long k_step = k_base + 512L * u;
              if (k_step < K) cw_v[u] = *(const uint4*)(wr + k_step + 16L * lane);
            }
#pragma unroll
            for (int u = 0; u < GEN_RERANK_U; u++) {
              const long k_step = k_base + 512L * u;
              if (k_step < K) {
                const long k = k_step + 16L * lane;
                const uint4 xv0 = *(const uint4*)(xr + k);
                const uint4 xv1 = *(const uint4*)(xr + k + 8);
                const uint32_t cw[4] = { cw_v[u].x, cw_v[u].y, cw_v[u].z, cw_v[u].w };
                const uint32_t xw[8] = { xv0.x, xv0.y, xv0.z, xv0.w,
                                         xv1.x, xv1.y, xv1.z, xv1.w };
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll
                for (int d = 0; d < 4; d++) {
                  float f0, f1, f2, f3;
                  if constexpr (I8) {
                    f0 = (float)((int)(cw[d] << 24) >> 24);
                    f1 = (float)((int)(cw[d] << 16) >> 24);
                    f2 = (float)((int)(cw[d] << 8)  >> 24);
                    f3 = (float)((int)cw[d]         >> 24);
                  } else {
                    f0 = gen_e4m3_to_f32(cw[d] & 0xffu);
                    f1 = gen_e4m3_to_f32((cw[d] >> 8) & 0xffu);
                    f2 = gen_e4m3_to_f32((cw[d] >> 16) & 0xffu);
                    f3 = gen_e4m3_to_f32((cw[d] >> 24) & 0xffu);
                  }
                  p0 = fmaf(f0, bf16w_lo(xw[2 * d]),     p0);
                  p1 = fmaf(f1, bf16w_hi(xw[2 * d]),     p1);
                  p2 = fmaf(f2, bf16w_lo(xw[2 * d + 1]), p2);
                  p3 = fmaf(f3, bf16w_hi(xw[2 * d + 1]), p3);
                }
                const uint32_t sv = (uint32_t)__shfl((int)s_lane, (lane >> 3) + 4 * u, 32);
                acc = fmaf((p0 + p1) + (p2 + p3), gen_bscale(sv), acc);
              }
            }
          }
        }
      }
      // Same 4-accumulator FMA tree as the vectorized I8 path so IQR and I8 stay bit-identical.
      for (long k0 = 16L * lane; ord && !vec && k0 < K; k0 += 512L) {
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll
        for (int d = 0; d < 4; d++) {
          float f[4];
#pragma unroll
          for (int q = 0; q < 4; q++) {
            const long k = k0 + 4 * d + q;
            if constexpr (TB != 0) {
              const long bit = k * (long)TB;
              const uint32_t wv_b = (uint32_t)wr[bit >> 3] | (uint32_t)wr[(bit >> 3) + 1] << 8;
              f[q] = (float)tab[(wv_b >> (bit & 7)) & ((1u << TB) - 1u)];
            } else {
              f[q] = I8 ? (float)(int8_t)wr[k] : gen_e4m3_to_f32((uint32_t)wr[k]);
            }
          }
          p0 = fmaf(f[0], bf16_to_f32(xr[k0 + 4 * d + 0]), p0);
          p1 = fmaf(f[1], bf16_to_f32(xr[k0 + 4 * d + 1]), p1);
          p2 = fmaf(f[2], bf16_to_f32(xr[k0 + 4 * d + 2]), p2);
          p3 = fmaf(f[3], bf16_to_f32(xr[k0 + 4 * d + 3]), p3);
        }
        acc = fmaf((p0 + p1) + (p2 + p3), gen_bscale(sr[k0 / 128]), acc);
      }
      for (long k = ord ? K : lane; k < K; k += GEN_TOPK_WAVE) {
        float c;
        if constexpr (TB != 0) {
          const long bit = k * (long)TB;
          const uint32_t wv_b = (uint32_t)wr[bit >> 3] | (uint32_t)wr[(bit >> 3) + 1] << 8;
          c = (float)tab[(wv_b >> (bit & 7)) & ((1u << TB) - 1u)];
        } else {
          c = I8 ? (float)(int8_t)wr[k] : gen_e4m3_to_f32((uint32_t)wr[k]);
        }
        acc = fmaf(c * gen_bscale(sr[k / 128]), bf16_to_f32(xr[k]), acc);
      }
      acc = gen_wave_sum32(acc);
    }
    if (lane == 0) { s_sc[r] = own ? acc : -INFINITY; s_id[r] = own ? gid : -1; }
  }
  gen_lds_barrier();
  if (wv != 0) return;

  unsigned long long k = (lane < R && s_id[lane] >= 0)
                       ? tk_key_f32(s_sc[lane], (unsigned)s_id[lane]) : 0ull;
  k = (R <= 16) ? tk_bitonic_sort16(k, false, lane) : tk_bitonic_sort32(k, false, lane);

  if (lane < R) {
    const float v = k ? tk_val(k) : -INFINITY;
    const int   i = k ? tk_idx(k) : -1;
    OV[(size_t)m * R + lane] = v;
    OI[(size_t)m * R + lane] = i;
    if (OP) {
      float* const p = OP + ((size_t)m * R + lane) * 2;
      __builtin_memcpy(p, &i, sizeof i);
      p[1] = v;
    }
  }
}

template <bool I8, uint32_t TB, class CH, bool BF = false>
__global__ __launch_bounds__(GEN_TOPK_WAVE * GEN_RERANK_MAX_WPB)
void gen_logit_rerank_kernel(GEN_LOGIT_RERANK_PARAMS) {
  if (CH::on) gen_chain_wait_vec();
  gen_logit_rerank_body<I8, TB, BF>(X, IN, W, OI, OV, OP, R, K, voff, nv, w_ld);
  if (CH::on) gen_chain_done();
}
#undef GEN_LOGIT_RERANK_PARAMS

static int logit_rerank_emit(long x, long idx_in, long head, long outi, long outv, long outp,
                             int M, int R, long K, long voff, long nv, RadStream stream,
                             bool i8, uint32_t tb = 0, bool chain = false, bool bf = false) {
  gen_iqr::Form tf;
  tf.bits = tb;
  const long w_ld = bf ? 2 * K : tb ? (long)gen_iqr::lm_row(tf, K) : gen_lm_row_bytes(K);
  if (M < 1 || R < 1 || K < 1 || nv < 1 || R > GEN_TOPK_PT2) return GEN_NO(RAD_E_SHAPE);
  // 8 waves/block covers R <= 8 at 1 wave/candidate; 16 waves/block covers R > 8 while staying
  // inside chain_room (<= 384 waves) when M <= 20.
  const int wpb = (R <= 8 || (chain && M > 20)) ? 8 : GEN_RERANK_MAX_WPB;
#define GEN_RERANK_CH(I8, TB, CH_, BF)                                                          \
  GEN_EMIT(stream, (gen_logit_rerank_kernel<I8, TB, CH_, BF>), dim3((unsigned)M),               \
           dim3((unsigned)(GEN_TOPK_WAVE * wpb)), 0, (const unsigned short*)x,                  \
           (const int*)idx_in, (const unsigned char*)head, (int*)outi, (float*)outv,            \
           (float*)outp, R, K, voff, nv, w_ld)
#define GEN_RERANK_EMIT(I8, TB)                                                                 \
  (chain ? GEN_RERANK_CH(I8, TB, r4dchain, false) : GEN_RERANK_CH(I8, TB, GenUnchained, false))
  const int rc = bf ? GEN_RERANK_CH(false, 0, GenUnchained, true)
               : tb == 2u ? GEN_RERANK_EMIT(true, 2) : tb == 3u ? GEN_RERANK_EMIT(true, 3)
               : tb == 4u ? GEN_RERANK_EMIT(true, 4) : tb == 5u ? GEN_RERANK_EMIT(true, 5)
               : tb == 6u ? GEN_RERANK_EMIT(true, 6)
               : i8 ? GEN_RERANK_EMIT(true, 0) : GEN_RERANK_EMIT(false, 0);
#undef GEN_RERANK_EMIT
#undef GEN_RERANK_CH
  return rc;
}

static int rad_logit_rerank(const RadArgs* a, RadStream stream, bool i8, bool iqr = false,
                            bool bf = false) {
    const RadTensor* x   = gen_opt(a, 0);
    const RadTensor* w   = gen_opt(a, 1);
    const RadTensor* in  = gen_opt(a, 2);
    const RadTensor* idx = gen_opt(a, 3);
    const RadTensor* val = gen_opt(a, 4);
    const RadTensor* pr  = gen_opt(a, 5);
    if (!x || !in || !w || !idx || !val) return GEN_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    uint32_t tb = 0;
    if (bf) {
        if (w->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    } else if (iqr) {
        if (!gen_iqr::is_weight_dtype(w->dtype) || !gen_iqr::lm_built(w->dtype & gen_iqr::kWordMask))
            return GEN_NO(RAD_E_DTYPE);
        tb = gen_iqr::form(w->dtype & gen_iqr::kWordMask).bits;
    } else if (w->dtype != (i8 ? RAD_I8 : RAD_F8E4M3) && w->dtype != RAD_BF16) {
        return GEN_NO(RAD_E_DTYPE);
    }
    if (in->dtype != RAD_I32 || idx->dtype != RAD_I32 || val->dtype != RAD_F32)
        return GEN_NO(RAD_E_DTYPE);
    if (pr && pr->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    if (!gen_contig(x) || !gen_contig(in) || !gen_contig(w) || !gen_contig(idx) ||
        !gen_contig(val) || (pr && !gen_contig(pr))) return GEN_NO(RAD_E_STRIDE);

    const long long K    = gen_geti_or(a, "n_embd", 0);
    const long long NV   = gen_geti_or(a, "n_vocab", 0);
    const long long R    = gen_geti_or(a, "R", 0);
    const long long voff = gen_geti_or(a, "vocab_off", 0);
    if (K < 1 || NV < 1 || R < 1) return GEN_NO(RAD_E_SHAPE);
    if (R > 32) return GEN_NO(RAD_E_SHAPE);
    const long long M = (x->rank >= 1) ? x->shape[0] : gen_geti_or(a, "M", 0);
    if (M < 1) return GEN_NO(RAD_E_SHAPE);
    if (gen_numel(x) < M * K || gen_numel(in) < M * R) return GEN_NO(RAD_E_SHAPE);
    if (gen_numel(idx) < M * R || gen_numel(val) < M * R) return GEN_NO(RAD_E_SHAPE);
    if (pr && gen_numel(pr) < M * R * 2) return GEN_NO(RAD_E_SHAPE);
    if (bf) {
        if (gen_numel(w) < NV * K) return GEN_NO(RAD_E_SHAPE);
    } else if (K % 128) {
        return GEN_NO(RAD_E_SHAPE);
    }

    return logit_rerank_emit(gen_addr(x), gen_addr(in), gen_addr(w), gen_addr(idx), gen_addr(val),
                             pr ? gen_addr(pr) : 0, (int)M, (int)R, (long)K, (long)voff, (long)NV,
                             stream, i8, tb, !bf && gen_geti_or(a, "chain", 0) != 0 && M <= 64, bf);
}

extern "C" int gen_rad_logit_rerank(const RadArgs* a, RadStream stream) {
    return rad_logit_rerank(a, stream, false);
}
extern "C" int gen_rad_logit_rerank_i8(const RadArgs* a, RadStream stream) {
    return rad_logit_rerank(a, stream, true);
}
extern "C" int gen_rad_logit_rerank_iqr(const RadArgs* a, RadStream stream) {
    return rad_logit_rerank(a, stream, true, true);
}
extern "C" int gen_rad_logit_rerank_bf16(const RadArgs* a, RadStream stream) {
    return rad_logit_rerank(a, stream, false, false, true);
}
