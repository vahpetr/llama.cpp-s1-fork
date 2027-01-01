// r4d_ar_oneshot_2rank_exact.hip: multi-block one-shot P2P-BAR all-reduce and fused collective
// writes, strictly two ranks, for dual R9700 (gfx1201/RDNA4, PCIe). Pure HIP behind the C ABI in
// r4d.h; the caller passes raw pointers, element count, dtype and stream.
//
// Design:
//  * Push: each rank writes its input into the peer's IPC scratch, then reduces local input +
//    peer data (now in its own scratch) into out. Only scratch and flags are IPC-shared; input and
//    output stay local, so graph capture needs no buffer registration.
//  * Multi-block with per-chunk flags and no grid barrier: block b owns a contiguous chunk of 16B
//    words, pushes it, sets peer_flags[b], spins on my_flags[b] and reduces its chunk.
//  * Graph-safe: seq is a device-resident per-block counter the kernel increments. Both ranks run
//    the same launch sequence (SPMD), so seq_ctr[b] stays in lockstep across ranks.
//  * Reuse: scratch is double-buffered by a per-launch parity (r4d_ar_seq.h).
//  * Packed kernarg structs: every collective kernel takes a single packed argument struct at
//    kernarg offset 0 and reloads phase-local pointers from scalar L1 via kernarg_segment_ptr so
//    SGPR usage stays well below the 106-SGPR hardware limit with zero SGPR/VGPR spills.
//  * Fast paths:
//    - Register-cached P2P decode/small-message path for all_reduce (<= 4 words/thread, right-sized
//      grid/block, link wake, overlapped seq/parity atomics, LDS-only DPP handshake, single-read
//      in4/ms, r4d_chain_wait_vec).
//    - Lossless coded staged P2P prefill path for BF16 all_reduce, hc_write, gather_hc_write, and
//      wres_write (r4d_arc2 ~12.1 b/val, single-loop push(j)->publish(j)->fold(j-1) pipeline,
//      single-pass checksum+decode register cache, LDS-only DPP barriers).
#include "r4d.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_ar_seq.h"
#include "r4d_ar_hc.h"      // the gather word and the hc write word, shared with the rotated wire
#include "r4d_ar_wres.h"    // NemoChonk wide-residual write fused with the two-rank exact all-reduce
#include "r4d_ar_arc.h"     // the lossless chunk codec of the coded pushes
#include "r4d_ar_arc2.h"    // two-rank coded slot layout and wave-coalesced pack/sum/unpack
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>

#define R4D_AR_SPIN_MAX 4000000000ULL
#define R4D_AR_MAX_BLOCKS 512
#define R4D_ARC_STAGES_MAX 16
#define HIPOK(e) do { hipError_t _e = (e); if (_e == hipErrorOutOfMemory) throw std::bad_alloc(); \
    if (_e != hipSuccess) \
        throw std::runtime_error(std::string("hip: ") + hipGetErrorString(_e)); } while (0)

namespace {

constexpr uint32_t kWave = 32u;

/* Packed kernel-argument blocks placed at kernarg offset 0. Accessing each sub-phase through the
 * *_karg() helpers reloads only that phase's pointers and strides from scalar L1 instead of
 * holding every phase's arguments live simultaneously across handshake and pipeline loops. */
struct ArExactKargs {
  const int4*   in4;
  int4*         peer_base;
  const int4*   my_base;
  int4*         out4;
  unsigned int* peer_flags;
  unsigned int* my_flags;
  unsigned int* seq_ctrs;
  long          stage;
  int           n16;
  int           slot_stride16;
  int           drain;
  int           acq;
  unsigned int  nbw;
  int           S;
};
static_assert(sizeof(ArExactKargs) <= RAD_CHAIN_KARG_OFF, "ArExactKargs overlaps chain record");

struct ArHcKargs {
  R4dArGather           G;
  int4*                 y4;
  int4*                 peer_base;
  const int4*           my_base;
  unsigned int*         peer_flags;
  unsigned int*         my_flags;
  unsigned int*         seq_ctrs;
  const unsigned short* inj;
  unsigned short*       h;
  const int*            inv;
  long long*            gate;
  unsigned int*         gate_ctr;
  long                  irow;
  long                  hrow;
  long                  stage;
  int                   n16;
  int                   n;
  int                   hc;
  int                   slot_stride16;
  int                   drain;
  int                   acq;
  unsigned int          nbw;
  int                   S;
};
static_assert(sizeof(ArHcKargs) <= RAD_CHAIN_KARG_OFF, "ArHcKargs overlaps chain record");

struct ArWresKargs {
  const int4*     u4;
  const int4*     u2_4;
  int4*           peer_base;
  const int4*     my_base;
  unsigned int*   peer_flags;
  unsigned int*   my_flags;
  unsigned int*   seq_ctrs;
  const void*     wl;
  const void*     rl;
  unsigned short* s_buf;
  long long*      gate;
  unsigned int*   gate_ctr;
  long            sld;
  long            wst;
  long            rst;
  long            stage;
  int             n16;
  int             n;
  int             ns;
  int             wbf16;
  int             rbf16;
  float           mf;
  int             slot_stride16;
  int             drain;
  int             acq;
  unsigned int    nbw;
  int             S;
};
static_assert(sizeof(ArWresKargs) <= RAD_CHAIN_KARG_OFF, "ArWresKargs overlaps chain record");

typedef const __attribute__((address_space(4))) ArExactKargs ArExactKargsKarg;
typedef const __attribute__((address_space(4))) ArHcKargs    ArHcKargsKarg;
typedef const __attribute__((address_space(4))) ArWresKargs  ArWresKargsKarg;
using ArExactKarg = ArExactKargsKarg*;
using ArHcKarg    = ArHcKargsKarg*;
using ArWresKarg  = ArWresKargsKarg*;

__device__ __forceinline__ ArExactKarg ar_exact_karg() {
  ArExactKarg p = (ArExactKarg)__builtin_amdgcn_kernarg_segment_ptr();
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("" : "+s"(p));
#endif
  return p;
}

__device__ __forceinline__ ArHcKarg ar_hc_karg() {
  ArHcKarg p = (ArHcKarg)__builtin_amdgcn_kernarg_segment_ptr();
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("" : "+s"(p));
#endif
  return p;
}

__device__ __forceinline__ R4dArGather ar_load_gather(ArHcKarg k) {
  return R4dArGather{ k->G.ye, k->G.ew, k->G.sorted, k->G.sh, k->G.sg,
                      k->G.ye_ld, k->G.ew_ld, k->G.sh_ld, k->G.sg_ld,
                      k->G.top_k, k->G.T, k->G.sig };
}

__device__ __forceinline__ ArWresKarg ar_wres_karg() {
  ArWresKarg p = (ArWresKarg)__builtin_amdgcn_kernarg_segment_ptr();
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("" : "+s"(p));
#endif
  return p;
}

__device__ __forceinline__ void store_sys_rel(unsigned int* p, unsigned int v) {
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ unsigned int ar_wave_sum_u32(unsigned int h) {
  h += r4d_xor_lane_u32<16>(h);
  h += r4d_xor_lane_u32<8>(h);
  h += r4d_xor_lane_u32<4>(h);
  h += r4d_xor_lane_u32<2>(h);
  h += r4d_xor_lane_u32<1>(h);
  return h;
}

__device__ __forceinline__ r4d_u32x4 ar_i4_to_u4(int4 v) {
  return r4d_u32x4{ (uint32_t)v.x, (uint32_t)v.y, (uint32_t)v.z, (uint32_t)v.w };
}

__device__ __forceinline__ int4 ar_u4_to_i4(r4d_u32x4 v) {
  return make_int4((int)v[0], (int)v[1], (int)v[2], (int)v[3]);
}

__device__ __forceinline__ unsigned int ar_archk_u4v(r4d_u32x4 v, unsigned int e) {
  return r4d_archk_mix(v[0], e) + r4d_archk_mix(v[1], e + 1u) +
         r4d_archk_mix(v[2], e + 2u) + r4d_archk_mix(v[3], e + 3u);
}

[[maybe_unused]] __device__ __forceinline__ float rd_to_f(const float& x) { return x; }
[[maybe_unused]] __device__ __forceinline__ float rd_to_f(const __half& x) { return __half2float(x); }
[[maybe_unused]] __device__ __forceinline__ float rd_to_f(const __hip_bfloat16& x) { return (float)x; }
[[maybe_unused]] __device__ __forceinline__ void rd_from_f(float v, float& o) { o = v; }
[[maybe_unused]] __device__ __forceinline__ void rd_from_f(float v, __half& o) { o = __float2half(v); }
[[maybe_unused]] __device__ __forceinline__ void rd_from_f(float v, __hip_bfloat16& o) { o = (__hip_bfloat16)v; }

/* Whole-32-bit exact bf16x8 add matching (__hip_bfloat16)((float)a + (float)b) bit-for-bit. */
__device__ __forceinline__ r4d_u32x4 ar_add_bf16x8_u4(const r4d_u32x4& a, const r4d_u32x4& b) {
  return r4d_u32x4{
    bf16x2_rne_nan(bf16w_lo(a[0]) + bf16w_lo(b[0]), bf16w_hi(a[0]) + bf16w_hi(b[0])),
    bf16x2_rne_nan(bf16w_lo(a[1]) + bf16w_lo(b[1]), bf16w_hi(a[1]) + bf16w_hi(b[1])),
    bf16x2_rne_nan(bf16w_lo(a[2]) + bf16w_lo(b[2]), bf16w_hi(a[2]) + bf16w_hi(b[2])),
    bf16x2_rne_nan(bf16w_lo(a[3]) + bf16w_lo(b[3]), bf16w_hi(a[3]) + bf16w_hi(b[3]))
  };
}

template <typename T, int LANES>
__device__ __forceinline__ r4d_u32x4 vadd_u4(const r4d_u32x4& a, const r4d_u32x4& b) {
  int4 ra = ar_u4_to_i4(a);
  int4 rb = ar_u4_to_i4(b);
  int4 r;
  const T* pa = reinterpret_cast<const T*>(&ra);
  const T* pb = reinterpret_cast<const T*>(&rb);
  T* pr = reinterpret_cast<T*>(&r);
#pragma unroll
  for (int j = 0; j < LANES; ++j) rd_from_f(rd_to_f(pa[j]) + rd_to_f(pb[j]), pr[j]);
  return ar_i4_to_u4(r);
}

template <>
__device__ __forceinline__ r4d_u32x4 vadd_u4<__hip_bfloat16, 8>(const r4d_u32x4& a,
                                                                const r4d_u32x4& b) {
  return ar_add_bf16x8_u4(a, b);
}

template <>
__device__ __forceinline__ r4d_u32x4 vadd_u4<float, 4>(const r4d_u32x4& a, const r4d_u32x4& b) {
  return r4d_u32x4{
    __float_as_uint(__uint_as_float(a[0]) + __uint_as_float(b[0])),
    __float_as_uint(__uint_as_float(a[1]) + __uint_as_float(b[1])),
    __float_as_uint(__uint_as_float(a[2]) + __uint_as_float(b[2])),
    __float_as_uint(__uint_as_float(a[3]) + __uint_as_float(b[3]))
  };
}

__device__ __forceinline__ r4d_u32x4 ar_wres_u_word_u4(const r4d_u32x4* __restrict__ u4,
                                                       const r4d_u32x4* __restrict__ u2_4, int k) {
  const r4d_u32x4 a = u4[k];
  return u2_4 ? ar_add_bf16x8_u4(a, u2_4[k]) : a;
}

/* Single-pass coded checksum + decode over wave chunks [k0, k0 + 32): reads the fine-grained
 * peer slot once instead of once for r4d_arc2_sum and again for r4d_arc2_get. Bit-identical to
 * r4d_arc2_sum + r4d_arc2_get in r4d_ar_arc2.h. */
__device__ __forceinline__ r4d_u32x4 ar_arc2_sum_get(
    const R4dArc2& s, int k0, unsigned int& hh) {
  const int lane = (int)(threadIdx.x & 31u);
  const unsigned bw = s.bases[k0 >> 5];
  if (lane == 0) hh += r4d_archk_mix(bw, R4D_ARC2_BASES + (unsigned)(k0 >> 5));
  unsigned ld[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const unsigned at = 3u * (unsigned)k0 + (unsigned)(32 * j + lane);
    ld[j] = s.packed[at];
    hh += r4d_archk_mix(ld[j], at);
  }
  const unsigned base = (bw >> ((lane >> 3) * 8)) & 0xffu;
  unsigned sp = 0u;
  if (base == 0xFFu) {
    sp = s.spill[k0 + lane];
    hh += r4d_archk_mix(sp, R4D_ARC2_SPILL + (unsigned)(k0 + lane));
  }
  unsigned w[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int q = 3 * lane + i, sl = q & 31, j = q >> 5;
    const unsigned a0 = r4d_arc_shfl(ld[0], sl);
    const unsigned a1 = r4d_arc_shfl(ld[1], sl);
    const unsigned a2 = r4d_arc_shfl(ld[2], sl);
    w[i] = (j == 0) ? a0 : (j == 1) ? a1 : a2;
  }
  if (base == 0xFFu) return r4d_u32x4{ w[0], w[1], w[2], sp };
  return ar_i4_to_u4(r4d_arc_dec(w, base));
}

/* LDS-only DPP publish of a block/stage push checksum and release flag. */
__device__ __forceinline__ void ar_archk_publish(
    unsigned int hck, unsigned int* peer_flags, unsigned int nbw,
    unsigned int slot, unsigned int v, unsigned int seq, int drain,
    bool late, unsigned int* s_ck_put, uint32_t nw) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & (kWave - 1u);
  const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
  hck = ar_wave_sum_u32(hck);
  if (lane == 0u) s_ck_put[wave] = hck;
  if (drain == 1 || late) __threadfence_system();
  else asm volatile("s_wait_storecnt 0x0" ::: "memory");
  r4d_lds_barrier();
  if (tid == 0u) {
    unsigned int t = 0u;
    for (uint32_t w = 0u; w < nw; ++w) t += s_ck_put[w];
    unsigned int* const cw = r4d_archk_word(peer_flags, nbw, slot, v);
    if (late) {
      store_sys_rel(cw, t + seq * R4D_ARCHK_SALT);
    } else {
      __hip_atomic_store(cw, t + seq * R4D_ARCHK_SALT, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_SYSTEM);
      if (drain == 2) __threadfence_system();
      store_sys_rel(&peer_flags[v], seq);
    }
  }
}

/* LDS-only DPP push-check wait matching r4d_archk_wait (r4d_ar_seq.h). */
template <typename F>
__device__ __forceinline__ void ar_archk_wait(
    unsigned int* my_flags, unsigned int nbw, unsigned int slot,
    unsigned int v, unsigned int seq, unsigned int* s_ck_chk,
    unsigned int& s_ck_ok, uint32_t nw, const F& rehash) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & (kWave - 1u);
  const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
  const unsigned long long t0 = (tid == 0u) ? wall_clock64() : 0ull;
  for (;;) {
    const unsigned int want = (tid == 0u)
        ? __hip_atomic_load(r4d_archk_word(my_flags, nbw, slot, v),
                            __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
        : 0u;
    unsigned int h = 0u;
    rehash(h);
    h = ar_wave_sum_u32(h);
    if (lane == 0u) s_ck_chk[wave] = h;
    r4d_lds_barrier();
    if (tid == 0u) {
      unsigned int t = 0u;
      for (uint32_t w = 0u; w < nw; ++w) t += s_ck_chk[w];
      const bool ok = (t + seq * R4D_ARCHK_SALT == want);
      if (!ok && wall_clock64() - t0 > R4D_ARCHK_DEADLINE) __builtin_trap();
      s_ck_ok = ok ? 1u : 0u;
    }
    r4d_lds_barrier();
    if (s_ck_ok) return;
    r4d_lds_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    __builtin_amdgcn_s_sleep(2);
  }
}

/* Word handshake identical to r4d_ar_word_handshake, using DPP wave sums and invoking `prefetch`
 * after pushing and publishing peer_flags[b] and before spinning on my_flags[b]. */
template <typename P, typename PRE, typename F>
__device__ __forceinline__ void ar_word_handshake_prefetch(
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int nbw,
    unsigned int slot, unsigned int b, unsigned int seq, int drain,
    uint32_t nw, const P& push, const PRE& prefetch, const F& rehash) {
  __shared__ unsigned int s_wput[32];
  __shared__ unsigned int s_wchk[32];
  __shared__ unsigned int s_wok;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & (kWave - 1u);
  const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
  const bool late = (drain == 4);
  if (late) {
    if (tid == 0u) store_sys_rel(&peer_flags[b], seq);
    const unsigned long long t0 = wall_clock64();
    while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
  }
  unsigned int hck = 0u;
  push(hck);
  hck = ar_wave_sum_u32(hck);
  if (lane == 0u) s_wput[wave] = hck;
  if (drain == 1 || late) __threadfence_system();
  else asm volatile("s_wait_storecnt 0x0" ::: "memory");
  r4d_lds_barrier();
  if (tid == 0u) {
    unsigned int t = 0u;
    for (uint32_t w = 0u; w < nw; ++w) t += s_wput[w];
    unsigned int* const cw = r4d_archk_word(peer_flags, nbw, slot, b);
    if (late) {
      store_sys_rel(cw, t + seq * R4D_ARCHK_SALT);
    } else {
      __hip_atomic_store(cw, t + seq * R4D_ARCHK_SALT, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_SYSTEM);
      if (drain == 2) __threadfence_system();
      store_sys_rel(&peer_flags[b], seq);
    }
  }
  prefetch();
  if (tid == 0u) {
    unsigned long long z = 0;
    while (r4d_ar_seq_behind(__hip_atomic_load(&my_flags[b], __ATOMIC_RELAXED,
                                               __HIP_MEMORY_SCOPE_SYSTEM), seq)) {
      if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
    }
  }
  r4d_lds_barrier();
  const unsigned long long t0 = (tid == 0u) ? wall_clock64() : 0ull;
  for (;;) {
    const unsigned int want = (tid == 0u)
        ? __hip_atomic_load(r4d_archk_word(my_flags, nbw, slot, b),
                            __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
        : 0u;
    unsigned int h = 0u;
    rehash(h);
    h = ar_wave_sum_u32(h);
    if (lane == 0u) s_wchk[wave] = h;
    r4d_lds_barrier();
    if (tid == 0u) {
      unsigned int t = 0u;
      for (uint32_t w = 0u; w < nw; ++w) t += s_wchk[w];
      const bool ok = (t + seq * R4D_ARCHK_SALT == want);
      if (!ok && wall_clock64() - t0 > R4D_ARCHK_DEADLINE) __builtin_trap();
      s_wok = ok ? 1u : 0u;
    }
    r4d_lds_barrier();
    if (s_wok) return;
    r4d_lds_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    __builtin_amdgcn_s_sleep(2);
  }
}

/* Lane-indexed wide-residual write coefficients loaded into LDS once per workgroup: keeps
 * R4dArWresCoeff (16 SGPRs) out of live SGPRs and ensures vector-only loads (zero s_load) behind
 * r4d_chain_wait_vec(). s_cf[0][k] = beta_k, s_cf[1][k] = gamma_k. */
__device__ __forceinline__ void ar_wres_load_cf(
    ArWresKarg K, float s_cf[2][R4D_ARWRES_MAX]) {
  const uint32_t tid = threadIdx.x;
  if (tid < 2u * (uint32_t)R4D_ARWRES_MAX) {
    const int which = (int)(tid >> 3);
    const int k = (int)(tid & 7u);
    float v = 0.0f;
    if (k < K->ns) {
      if (which == 0) {
        v = arw_rnd(2.0f * arw_sigm(arw_coef_at(K->wl, K->wbf16, K->wst, k)));
      } else {
        const float fg = K->mf * arw_sigm(-arw_coef_at(K->rl, K->rbf16, K->rst, k));
        v = arw_rnd(1.0f - fg);
      }
    }
    s_cf[which][k] = v;
  }
}

/* Wave-1 variant (requires nt >= 64) so wave 0 does not stall on logit loads before polling. */
__device__ __forceinline__ void ar_wres_load_cf_w1(
    ArWresKarg K, float s_cf[2][R4D_ARWRES_MAX]) {
  const uint32_t ctid = threadIdx.x - kWave;
  if (ctid < 2u * (uint32_t)R4D_ARWRES_MAX) {
    const int which = (int)(ctid >> 3);
    const int k = (int)(ctid & 7u);
    float v = 0.0f;
    if (k < K->ns) {
      if (which == 0) {
        v = arw_rnd(2.0f * arw_sigm(arw_coef_at(K->wl, K->wbf16, K->wst, k)));
      } else {
        const float fg = K->mf * arw_sigm(-arw_coef_at(K->rl, K->rbf16, K->rst, k));
        v = arw_rnd(1.0f - fg);
      }
    }
    s_cf[which][k] = v;
  }
}

/* Whole-32-bit exact single-stream wide-residual update matching r4d_ar_wres.h bit-for-bit. */
__device__ __forceinline__ r4d_u32x4 ar_wres_update_stream(
    const float uv[8], const r4d_u32x4& in_s, float g, float b) {
  const float sb[8] = {
    bf16w_lo(in_s[0]), bf16w_hi(in_s[0]),
    bf16w_lo(in_s[1]), bf16w_hi(in_s[1]),
    bf16w_lo(in_s[2]), bf16w_hi(in_s[2]),
    bf16w_lo(in_s[3]), bf16w_hi(in_s[3])
  };
  uint32_t nhi[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const float kept = __uint_as_float(bf16_hi_rne_nan(sb[q] * g) & 0xFFFF0000u);
    const float add = uv[q] * b;
    nhi[q] = bf16_hi_rne_nan(kept + add);
  }
  return r4d_u32x4{
    bf16_pack_hi(nhi[0], nhi[1]), bf16_pack_hi(nhi[2], nhi[3]),
    bf16_pack_hi(nhi[4], nhi[5]), bf16_pack_hi(nhi[6], nhi[7])
  };
}

__device__ __forceinline__ void ar_wres_word_lds(
    unsigned short* __restrict__ s_buf, int row, int i0, int n, int ns, long sld,
    const r4d_u32x4& u_word, const float s_cf[2][R4D_ARWRES_MAX]) {
  const float uv[8] = {
    bf16w_lo(u_word[0]), bf16w_hi(u_word[0]),
    bf16w_lo(u_word[1]), bf16w_hi(u_word[1]),
    bf16w_lo(u_word[2]), bf16w_hi(u_word[2]),
    bf16w_lo(u_word[3]), bf16w_hi(u_word[3])
  };
  unsigned short* const srow = s_buf + (long)row * sld + i0;
  if (ns == 3) {
    r4d_u32x4* const p0 = reinterpret_cast<r4d_u32x4*>(srow);
    r4d_u32x4* const p1 = reinterpret_cast<r4d_u32x4*>(srow + (long)n);
    r4d_u32x4* const p2 = reinterpret_cast<r4d_u32x4*>(srow + 2L * (long)n);
    const r4d_u32x4 s0 = *p0, s1 = *p1, s2 = *p2;
    *p0 = ar_wres_update_stream(uv, s0, s_cf[1][0], s_cf[0][0]);
    *p1 = ar_wres_update_stream(uv, s1, s_cf[1][1], s_cf[0][1]);
    *p2 = ar_wres_update_stream(uv, s2, s_cf[1][2], s_cf[0][2]);
  } else {
    for (int k = 0; k < ns; ++k) {
      r4d_u32x4* const sp = reinterpret_cast<r4d_u32x4*>(srow + (long)k * n);
      *sp = ar_wres_update_stream(uv, *sp, s_cf[1][k], s_cf[0][k]);
    }
  }
}

}  // namespace

// ========================================================================= all_reduce (2-rank)

// Register-cached P2P decode / small-message exact all-reduce (<= 4 words/thread).
// Overlaps returning seq/parity atomics with in4 loads, defers parity tail updates into the PCIe
// RTT, caches peer scratch directly in registers during the push check (zero second read of in4 or
// ms), and uses r4d_chain_wait_vec() (zero non-karg scalar loads). Safe in place (in4 == out4).
template <typename T, int LANES, int WPT, class CH>
__global__ __launch_bounds__(1024) void r4d_ar_oneshot_2rank_exact_reg_kernel(ArExactKargs K_arg) {
  (void)K_arg;
  {
    const ArExactKarg Kw = ar_exact_karg();
    r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
  }
  if (CH::on) r4d_chain_wait();
  __shared__ unsigned int s_seq, s_slot;
  const int b = (int)blockIdx.x, nb = (int)gridDim.x;
  const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
  const uint32_t nw = (uint32_t)(nt >> 5);

  int start, end;
  r4d_u32x4 v[WPT];
  {
    const ArExactKarg K0 = ar_exact_karg();
    unsigned int seq_old = 0u, slot_old = 0u;
    if (tid == 0) seq_old = atomicAdd(&K0->seq_ctrs[b], 1u);
    if (tid == (int)kWave) slot_old = atomicAdd(&K0->seq_ctrs[K0->nbw + (unsigned)b], 1u);
    const int n16 = K0->n16;
    const int w = (n16 + nb - 1) / nb;
    start = b * w;
    end = start + w;
    if (end > n16) end = n16;
    const r4d_u32x4* const in4 = reinterpret_cast<const r4d_u32x4*>(K0->in4);
#pragma unroll
    for (int p = 0; p < WPT; ++p) {
      const int k = start + p * nt + tid;
      v[p] = (k < end) ? in4[k] : r4d_u32x4{ 0u, 0u, 0u, 0u };
    }
    if (tid == 0) s_seq = seq_old + 1u;
    if (tid == (int)kWave) s_slot = (slot_old + 1u) & 1u;
    r4d_lds_barrier();
  }

  r4d_u32x4 m[WPT];
#pragma unroll
  for (int p = 0; p < WPT; ++p) m[p] = r4d_u32x4{ 0u, 0u, 0u, 0u };

  {
    const ArExactKarg Kh = ar_exact_karg();
    const unsigned int sq = s_seq;
    const unsigned int slot = s_slot;
    r4d_u32x4* const ps =
        reinterpret_cast<r4d_u32x4*>(Kh->peer_base + (size_t)slot * Kh->slot_stride16);
    const r4d_u32x4* const ms =
        reinterpret_cast<const r4d_u32x4*>(Kh->my_base + (size_t)slot * Kh->slot_stride16);
    ar_word_handshake_prefetch(
        Kh->peer_flags, Kh->my_flags, Kh->nbw, slot, (unsigned)b, sq, Kh->drain, nw,
        [&](unsigned int& hh) {
#pragma unroll
          for (int p = 0; p < WPT; ++p) {
            const int k = start + p * nt + tid;
            if (k < end) {
              ps[k] = v[p];
              hh += ar_archk_u4v(v[p], 4u * (unsigned)k);
            }
          }
        },
        [&]() {
          if (tid >= (int)kWave) {
            const ArExactKarg Kp = ar_exact_karg();
            unsigned int* const par = Kp->seq_ctrs + Kp->nbw;
            const uint32_t ctid = (uint32_t)tid - kWave;
            const uint32_t nt_tail = (uint32_t)nt - kWave;
            for (unsigned int j = (unsigned)b + (ctid + 1u) * (unsigned)nb; j < Kp->nbw;
                 j += nt_tail * (unsigned)nb)
              atomicAdd(&par[j], 1u);
          }
        },
        [&](unsigned int& hh) {
#pragma unroll
          for (int p = 0; p < WPT; ++p) {
            const int k = start + p * nt + tid;
            if (k < end) {
              m[p] = ms[k];
              hh += ar_archk_u4v(m[p], 4u * (unsigned)k);
            }
          }
        });
  }

  {
    const ArExactKarg Ko = ar_exact_karg();
    r4d_u32x4* const out4 = reinterpret_cast<r4d_u32x4*>(Ko->out4);
#pragma unroll
    for (int p = 0; p < WPT; ++p) {
      const int k = start + p * nt + tid;
      if (k < end) out4[k] = vadd_u4<T, LANES>(v[p], m[p]);
    }
  }
  if (CH::on) r4d_chain_done();
}

// Staged lossless coded P2P prefill exact all-reduce (BF16 only, S = 1..16).
// Single pipelined push(j) -> publish(j) -> fold(j - 1) loop with double-buffered checksum LDS,
// single-pass ar_arc2_sum_get register cache (up to 6 passes/stage), and LDS-only DPP barriers.
// Safe in place (in4 == out4) because stage ranges are disjoint and fold(j - 1) follows push(j - 1).
template <class CH>
__global__ __launch_bounds__(1024) void r4d_ar_oneshot_2rank_exact_coded_staged_kernel(
    ArExactKargs K_arg) {
  (void)K_arg;
  {
    const ArExactKarg Kw = ar_exact_karg();
    r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
  }
  if (CH::on) r4d_chain_wait();
  __shared__ unsigned int s_seqv[R4D_ARC_STAGES_MAX], s_slot;
  __shared__ unsigned int s_ck_put[2][32], s_ck_chk[32], s_ck_ok;
  const int b = (int)blockIdx.x, nb = (int)gridDim.x;
  const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
  const int lane = tid & 31;
  const uint32_t nw = (uint32_t)(nt >> 5);

  int start, end, ws, S;
  {
    const ArExactKarg K0 = ar_exact_karg();
    S = K0->S;
    unsigned int* const seq_ctrs = K0->seq_ctrs;
    const unsigned int nbw = K0->nbw;
    unsigned int* const par = seq_ctrs + nbw;
    unsigned int seq_old = 0u, slot_old = 0u;
    if (tid < S) seq_old = atomicAdd(&seq_ctrs[b * S + tid], 1u);
    if (tid == (int)kWave) slot_old = atomicAdd(&par[b], 1u);
    const int n16 = K0->n16;
    const int w = ((n16 + nb - 1) / nb + 31) & ~31;
    start = b * w;
    if (start > n16) start = n16;
    end = start + w;
    if (end > n16) end = n16;
    ws = ((w + S - 1) / S + 31) & ~31;
    if (tid < S) s_seqv[tid] = seq_old + 1u;
    if (tid == (int)kWave) s_slot = (slot_old + 1u) & 1u;
    for (unsigned int j = (unsigned)b + (unsigned)(tid + 1) * (unsigned)nb; j < nbw;
         j += (unsigned)nt * (unsigned)nb)
      atomicAdd(&par[j], 1u);
    r4d_lds_barrier();
  }

  auto lo_of = [&](int j) { const int x = start + j * ws; return x < end ? x : end; };

  if (S == 1) {
    const ArExactKarg Kl = ar_exact_karg();
    if (Kl->drain == 4) {
      if (tid == 0) store_sys_rel(&Kl->peer_flags[b], s_seqv[0]);
      const unsigned long long t0 = wall_clock64();
      while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
    }
  }

#pragma nounroll
  for (int step = 0; step <= S; ++step) {
    if (step < S) {
      const int j = step;
      const int s0 = lo_of(j), e = lo_of(j + 1);
      unsigned int hck = 0u;
      {
        const ArExactKarg Kp = ar_exact_karg();
        const R4dArc2 ps =
            r4d_arc2_at(Kp->peer_base + (size_t)s_slot * Kp->slot_stride16, Kp->n16);
        const int4* const in4 = Kp->in4;
        for (int k = s0 + tid; k < e; k += nt)
          hck += r4d_arc2_put(ps, k - lane, in4[k]);
      }
      {
        const ArExactKarg Kpub = ar_exact_karg();
        const unsigned int v = (unsigned)(b * S + j);
        const int drain = Kpub->drain;
        ar_archk_publish(hck, Kpub->peer_flags, Kpub->nbw, s_slot, v, s_seqv[j], drain,
                         (S == 1 && drain == 4), s_ck_put[j & 1], nw);
      }
    }
    if (step > 0) {
      const int j = step - 1;
      const int s0 = lo_of(j), e = lo_of(j + 1);
      constexpr int kCacheP = 6;
      r4d_u32x4 pv0 = {}, pv1 = {}, pv2 = {}, pv3 = {}, pv4 = {}, pv5 = {};
      {
        const ArExactKarg Kw = ar_exact_karg();
        const unsigned int v = (unsigned)(b * S + j);
        const unsigned int sq = s_seqv[j];
        const unsigned int slot = s_slot;
        const R4dArc2 ms =
            r4d_arc2_at(Kw->my_base + (size_t)slot * Kw->slot_stride16, Kw->n16);
        if (tid == 0) {
          unsigned long long z = 0;
          while (r4d_ar_seq_behind(__hip_atomic_load(&Kw->my_flags[v], __ATOMIC_RELAXED,
                                                     __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
            if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
            __builtin_amdgcn_s_sleep(1);
          }
        }
        r4d_lds_barrier();
        if (Kw->acq) __threadfence_system();
        ar_archk_wait(Kw->my_flags, Kw->nbw, slot, v, sq, s_ck_chk, s_ck_ok, nw,
                      [&](unsigned int& hh) {
          int pass = 0;
          for (int k = s0 + tid; k < e; k += nt, ++pass) {
            if (pass < kCacheP) {
              const r4d_u32x4 dec = ar_arc2_sum_get(ms, k - lane, hh);
              if (pass == 0)      pv0 = dec;
              else if (pass == 1) pv1 = dec;
              else if (pass == 2) pv2 = dec;
              else if (pass == 3) pv3 = dec;
              else if (pass == 4) pv4 = dec;
              else                pv5 = dec;
            } else {
              hh += r4d_arc2_sum(ms, k - lane);
            }
          }
        });
      }
      {
        const ArExactKarg Kd = ar_exact_karg();
        const r4d_u32x4* const in4 = reinterpret_cast<const r4d_u32x4*>(Kd->in4);
        r4d_u32x4* const out4 = reinterpret_cast<r4d_u32x4*>(Kd->out4);
        const R4dArc2 ms =
            r4d_arc2_at(Kd->my_base + (size_t)s_slot * Kd->slot_stride16, Kd->n16);
        int pass = 0;
        for (int k = s0 + tid; k < e; k += nt, ++pass) {
          r4d_u32x4 pv;
          if (pass < kCacheP) {
            if (pass == 0)      pv = pv0;
            else if (pass == 1) pv = pv1;
            else if (pass == 2) pv = pv2;
            else if (pass == 3) pv = pv3;
            else if (pass == 4) pv = pv4;
            else                pv = pv5;
          } else {
            pv = ar_i4_to_u4(r4d_arc2_get(ms, k - lane));
          }
          out4[k] = ar_add_bf16x8_u4(in4[k], pv);
        }
      }
    }
  }
  if (CH::on) r4d_chain_done();
}

// Multi-block one-shot plain / host-mailbox all-reduce fallback. Each block owns words
// [start, end) of the 16B-word space and drives its own flag handshake; no cross-block sync.
template <typename T, int LANES, class CH>
__global__ __launch_bounds__(1024) void r4d_ar_oneshot_2rank_exact_kernel(ArExactKargs K_arg) {
  (void)K_arg;
  {
    const ArExactKarg Kw = ar_exact_karg();
    if (!Kw->stage) r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
  }
  if (CH::on) r4d_chain_wait();
  __shared__ unsigned int s_seq, s_slot;
  __shared__ unsigned int s_ck_put[32], s_ck_chk[32], s_ck_ok;
  const int b = (int)blockIdx.x, nb = (int)gridDim.x;
  const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
  const uint32_t nw = (uint32_t)(nt >> 5);

  int start, end;
  {
    const ArExactKarg K0 = ar_exact_karg();
    r4d_ar_seq_take(K0->seq_ctrs, K0->nbw, s_seq, s_slot);
    const int n16 = K0->n16;
    const int w = (n16 + nb - 1) / nb;
    start = b * w;
    end = start + w;
    if (end > n16) end = n16;
  }

  {
    const ArExactKarg Kh = ar_exact_karg();
    const unsigned int sq = s_seq;
    const unsigned int slot = s_slot;
    r4d_u32x4* const ps =
        reinterpret_cast<r4d_u32x4*>(Kh->peer_base + (size_t)slot * Kh->slot_stride16);
    const r4d_u32x4* const ms =
        reinterpret_cast<const r4d_u32x4*>(Kh->my_base + (size_t)slot * Kh->slot_stride16);
    const r4d_u32x4* const in4 = reinterpret_cast<const r4d_u32x4*>(Kh->in4);
    const long md = r4d_archk_md(Kh->stage, Kh->my_base);
    const int drain = Kh->drain;

    if (drain == 4) {
      if (tid == 0) store_sys_rel(&Kh->peer_flags[b], sq);
      const unsigned long long t0 = wall_clock64();
      while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
    }
    unsigned int hck = 0u;
    int k = start + tid;
    for (; k + 3 * nt < end; k += 4 * nt) {
      const r4d_u32x4 v0 = in4[k], v1 = in4[k + nt];
      const r4d_u32x4 v2 = in4[k + 2 * nt], v3 = in4[k + 3 * nt];
      ps[k] = v0; ps[k + nt] = v1; ps[k + 2 * nt] = v2; ps[k + 3 * nt] = v3;
      hck += ar_archk_u4v(v0, 4u * (unsigned)k) + ar_archk_u4v(v1, 4u * (unsigned)(k + nt)) +
             ar_archk_u4v(v2, 4u * (unsigned)(k + 2 * nt)) +
             ar_archk_u4v(v3, 4u * (unsigned)(k + 3 * nt));
    }
    for (; k < end; k += nt) {
      const r4d_u32x4 v = in4[k];
      ps[k] = v;
      hck += ar_archk_u4v(v, 4u * (unsigned)k);
    }
    ar_archk_publish(hck, Kh->peer_flags, Kh->nbw, slot, (unsigned)b, sq, drain,
                     drain == 4, s_ck_put, nw);
    if (tid == 0) {
      unsigned long long z = 0;
      while (r4d_ar_seq_behind(__hip_atomic_load(&Kh->my_flags[b], __ATOMIC_RELAXED,
                                                 __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
        if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
        __builtin_amdgcn_s_sleep(1);
      }
    }
    r4d_lds_barrier();
    if (Kh->acq) __threadfence_system();
    ar_archk_wait(Kh->my_flags, Kh->nbw, slot, (unsigned)b, sq, s_ck_chk, s_ck_ok, nw,
                  [&](unsigned int& h) {
      for (int kk = start + tid; kk < end; kk += nt)
        h += ar_archk_u4v(r4d_archk_keep(&ms[kk], md), 4u * (unsigned)kk);
    });
    if (md) __syncthreads();
  }

  {
    const ArExactKarg Ko = ar_exact_karg();
    const r4d_u32x4* const in4 = reinterpret_cast<const r4d_u32x4*>(Ko->in4);
    r4d_u32x4* const out4 = reinterpret_cast<r4d_u32x4*>(Ko->out4);
    const r4d_u32x4* const ms0 =
        reinterpret_cast<const r4d_u32x4*>(Ko->my_base + (size_t)s_slot * Ko->slot_stride16);
    const r4d_u32x4* const ms = r4d_archk_moved(ms0, r4d_archk_md(Ko->stage, Ko->my_base));
    int k = start + tid;
    for (; k + 3 * nt < end; k += 4 * nt) {
      out4[k]          = vadd_u4<T, LANES>(in4[k],          ms[k]);
      out4[k + nt]     = vadd_u4<T, LANES>(in4[k + nt],     ms[k + nt]);
      out4[k + 2 * nt] = vadd_u4<T, LANES>(in4[k + 2 * nt], ms[k + 2 * nt]);
      out4[k + 3 * nt] = vadd_u4<T, LANES>(in4[k + 3 * nt], ms[k + 3 * nt]);
    }
    for (; k < end; k += nt) out4[k] = vadd_u4<T, LANES>(in4[k], ms[k]);
  }
  if (CH::on) r4d_chain_done();
}

// ========================================================================= ar_hc_write (2-rank)

// All-reduce with gated residual write epilogue (plain / host-mailbox fallback).
template <class CH>
__global__ __launch_bounds__(1024) void r4d_ar_hc_write_kernel(ArHcKargs K_arg) {
  (void)K_arg;
  {
    const ArHcKarg Kw = ar_hc_karg();
    if (!Kw->stage) r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
  }
  if (CH::on) r4d_chain_wait();
  __shared__ unsigned int s_seq, s_slot;
  __shared__ unsigned int s_ck_put[32], s_ck_chk[32], s_ck_ok;
  __shared__ long long s_gate_word;
  const int b = (int)blockIdx.x, nb = (int)gridDim.x;
  const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
  const uint32_t nw = (uint32_t)(nt >> 5);

  int start, end;
  {
    const ArHcKarg K0 = ar_hc_karg();
    const long long gw = r4d_ar_link_word(K0->gate, (unsigned int)tid);
    if (tid == 0) s_gate_word = gw;
    r4d_ar_seq_take(K0->seq_ctrs, K0->nbw, s_seq, s_slot);
    const int n16 = K0->n16;
    const int w = (n16 + nb - 1) / nb;
    start = b * w;
    end = start + w;
    if (end > n16) end = n16;
  }

  {
    const ArHcKarg Kh = ar_hc_karg();
    const unsigned int sq = s_seq;
    const unsigned int slot = s_slot;
    r4d_u32x4* const ps =
        reinterpret_cast<r4d_u32x4*>(Kh->peer_base + (size_t)slot * Kh->slot_stride16);
    const r4d_u32x4* const ms =
        reinterpret_cast<const r4d_u32x4*>(Kh->my_base + (size_t)slot * Kh->slot_stride16);
    const r4d_u32x4* const y4 = reinterpret_cast<const r4d_u32x4*>(Kh->y4);
    const long md = r4d_archk_md(Kh->stage, Kh->my_base);
    unsigned int hck = 0u;
    int k = start + tid;
    for (; k + 3 * nt < end; k += 4 * nt) {
      const r4d_u32x4 v0 = y4[k], v1 = y4[k + nt];
      const r4d_u32x4 v2 = y4[k + 2 * nt], v3 = y4[k + 3 * nt];
      ps[k] = v0; ps[k + nt] = v1; ps[k + 2 * nt] = v2; ps[k + 3 * nt] = v3;
      hck += ar_archk_u4v(v0, 4u * (unsigned)k) + ar_archk_u4v(v1, 4u * (unsigned)(k + nt)) +
             ar_archk_u4v(v2, 4u * (unsigned)(k + 2 * nt)) +
             ar_archk_u4v(v3, 4u * (unsigned)(k + 3 * nt));
    }
    for (; k < end; k += nt) {
      const r4d_u32x4 v = y4[k];
      ps[k] = v;
      hck += ar_archk_u4v(v, 4u * (unsigned)k);
    }
    ar_archk_publish(hck, Kh->peer_flags, Kh->nbw, slot, (unsigned)b, sq, Kh->drain, false,
                     s_ck_put, nw);
    if (tid == 0) {
      unsigned long long z = 0;
      while (r4d_ar_seq_behind(__hip_atomic_load(&Kh->my_flags[b], __ATOMIC_RELAXED,
                                                 __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
        if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
        __builtin_amdgcn_s_sleep(1);
      }
    }
    r4d_lds_barrier();
    if (Kh->acq) __threadfence_system();
    ar_archk_wait(Kh->my_flags, Kh->nbw, slot, (unsigned)b, sq, s_ck_chk, s_ck_ok, nw,
                  [&](unsigned int& h) {
      for (int kk = start + tid; kk < end; kk += nt)
        h += ar_archk_u4v(r4d_archk_keep(&ms[kk], md), 4u * (unsigned)kk);
    });
    if (md) __syncthreads();
    r4d_ar_link_landed(Kh->gate, (tid == 0) ? s_gate_word : 0LL, Kh->gate_ctr,
                       (unsigned int)nb, (unsigned int)tid);
  }

  {
    const ArHcKarg Ke = ar_hc_karg();
    r4d_u32x4* const y4 = reinterpret_cast<r4d_u32x4*>(Ke->y4);
    const r4d_u32x4* const ms0 =
        reinterpret_cast<const r4d_u32x4*>(Ke->my_base + (size_t)s_slot * Ke->slot_stride16);
    const r4d_u32x4* const ms = r4d_archk_moved(ms0, r4d_archk_md(Ke->stage, Ke->my_base));
    const int n = Ke->n;
    const int wpr = n >> 3;
    for (int k = start + tid; k < end; k += nt) {
      const r4d_u32x4 r = ar_add_bf16x8_u4(y4[k], ms[k]);
      y4[k] = r;
      const int row = k / wpr, i0 = (k - row * wpr) * 8;
      const int4 ri = ar_u4_to_i4(r);
      r4d_ar_hc_write_word(Ke->inj, Ke->h, row, i0, n, Ke->hc, Ke->irow, Ke->hrow,
                           reinterpret_cast<const unsigned short*>(&ri));
    }
  }
  if (CH::on) r4d_chain_done();
}

/* inv[f] = i for every sorted row i holding slot f, -1 for a slot no row holds. */
__global__ __launch_bounds__(1024) void r4d_ar_gather_inv_kernel(
    int* __restrict__ inv, const int* __restrict__ sorted, int T) {
  for (int x = threadIdx.x; x < T; x += blockDim.x) inv[x] = -1;
  __syncthreads();
  for (int i = threadIdx.x; i < T; i += blockDim.x) {
    const int f = sorted[i];
    if (f >= 0 && f < T) inv[f] = i;
  }
}

__global__ __launch_bounds__(256) void r4d_ar_gather_inv_clear_kernel(int* __restrict__ inv,
                                                                      int T) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < T) inv[i] = -1;
}

__global__ __launch_bounds__(256) void r4d_ar_gather_inv_scatter_kernel(
    int* __restrict__ inv, const int* __restrict__ sorted, int T) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < T) {
    const int f = sorted[i];
    if (f >= 0 && f < T) inv[f] = i;
  }
}

static inline void r4d_launch_gather_inv(int* inv, const int* sorted, int T, hipStream_t st) {
  if (T > 4096) {
    const int nb = (T + 255) / 256;
    r4d_ar_gather_inv_clear_kernel<<<nb, 256, 0, st>>>(inv, T);
    r4d_ar_gather_inv_scatter_kernel<<<nb, 256, 0, st>>>(inv, sorted, T);
  } else {
    r4d_ar_gather_inv_kernel<<<1, 1024, 0, st>>>(inv, sorted, T);
  }
}

// MoE gather + all-reduce + gated residual write (plain / host-mailbox fallback).
template <bool INV, class CH>
__global__ __launch_bounds__(1024) void r4d_ar_gather_hc_write_kernel(ArHcKargs K_arg) {
  (void)K_arg;
  {
    const ArHcKarg Kw = ar_hc_karg();
    if (!Kw->stage) r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
  }
  if (CH::on) r4d_chain_wait();
  constexpr int kTab = INV ? 1 : (R4D_ARG_ROWS * R4D_ARG_SLOTS);
  constexpr int kRow = INV ? 1 : R4D_ARG_ROWS;
  __shared__ unsigned int s_seq, s_slot;
  __shared__ unsigned int s_ck_put[32], s_ck_chk[32], s_ck_ok;
  __shared__ long long s_gate_word;
  __shared__ int   s_i[kTab];
  __shared__ float s_w[kTab];
  __shared__ float s_g[kRow];
  const int b = (int)blockIdx.x, nb = (int)gridDim.x;
  const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
  const uint32_t nw = (uint32_t)(nt >> 5);

  int start, end, row_lo, nrow;
  {
    const ArHcKarg K0 = ar_hc_karg();
    const long long gw = r4d_ar_link_word(K0->gate, (unsigned int)tid);
    if (tid == 0) s_gate_word = gw;
    r4d_ar_seq_take(K0->seq_ctrs, K0->nbw, s_seq, s_slot);
    const int n16 = K0->n16;
    const int w = (n16 + nb - 1) / nb;
    start = b * w;
    end = start + w;
    if (end > n16) end = n16;
    const int wpr = K0->n >> 3;
    row_lo = start / wpr;
    nrow = end > start ? (end - 1) / wpr - row_lo + 1 : 0;
  }

  if constexpr (!INV) {
    const ArHcKarg Kt = ar_hc_karg();
    const R4dArGather G = ar_load_gather(Kt);
    const int K = G.top_k;
    for (int x = tid; x < nrow * K; x += nt) s_i[x] = -1;
    r4d_lds_barrier();
    {
      const int lo = row_lo * K, hi = (row_lo + nrow) * K;
      for (int i = tid; i < G.T; i += nt) {
        const int f = G.sorted[i];
        if (f >= lo && f < hi) s_i[f - lo] = i;
      }
    }
    for (int x = tid; x < nrow * K; x += nt)
      s_w[x] = bf2f(G.ew[(long)(row_lo + x / K) * G.ew_ld + x % K]);
    if (G.sh) {
      for (int r = tid; r < nrow; r += nt) {
        const float v0 = bf2f(G.sg[(long)(row_lo + r) * G.sg_ld]);
        s_g[r] = G.sig ? (1.0f / (1.0f + __expf(-v0))) : v0;
      }
    }
    r4d_lds_barrier();
  }

  unsigned int hck = 0u;
  {
    const ArHcKarg Kp = ar_hc_karg();
    const R4dArGather G = ar_load_gather(Kp);
    int4* const y4 = Kp->y4;
    int4* const ps = Kp->peer_base + (size_t)s_slot * Kp->slot_stride16;
    const int wpr = Kp->n >> 3;
    for (int k = start + tid; k < end; k += nt) {
      const int row = k / wpr, i0 = (k - row * wpr) * 8;
      const int4 out = r4d_ar_gather_word<INV>(G, Kp->inv, s_i, s_w, s_g, row, row - row_lo, i0);
      y4[k] = out;
      ps[k] = out;
      hck += r4d_archk_u4(out, 4u * (unsigned)k);
    }
  }

  {
    const ArHcKarg Kh = ar_hc_karg();
    const unsigned int sq = s_seq;
    const unsigned int slot = s_slot;
    const r4d_u32x4* const ms =
        reinterpret_cast<const r4d_u32x4*>(Kh->my_base + (size_t)slot * Kh->slot_stride16);
    const long md = r4d_archk_md(Kh->stage, Kh->my_base);
    ar_archk_publish(hck, Kh->peer_flags, Kh->nbw, slot, (unsigned)b, sq, Kh->drain, false,
                     s_ck_put, nw);
    if (tid == 0) {
      unsigned long long z = 0;
      while (r4d_ar_seq_behind(__hip_atomic_load(&Kh->my_flags[b], __ATOMIC_RELAXED,
                                                 __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
        if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
        __builtin_amdgcn_s_sleep(1);
      }
    }
    r4d_lds_barrier();
    if (Kh->acq) __threadfence_system();
    ar_archk_wait(Kh->my_flags, Kh->nbw, slot, (unsigned)b, sq, s_ck_chk, s_ck_ok, nw,
                  [&](unsigned int& h) {
      for (int k = start + tid; k < end; k += nt)
        h += ar_archk_u4v(r4d_archk_keep(&ms[k], md), 4u * (unsigned)k);
    });
    if (md) __syncthreads();
    r4d_ar_link_landed(Kh->gate, (tid == 0) ? s_gate_word : 0LL, Kh->gate_ctr,
                       (unsigned int)nb, (unsigned int)tid);
  }

  {
    const ArHcKarg Ke = ar_hc_karg();
    r4d_u32x4* const y4 = reinterpret_cast<r4d_u32x4*>(Ke->y4);
    const r4d_u32x4* const ms0 =
        reinterpret_cast<const r4d_u32x4*>(Ke->my_base + (size_t)s_slot * Ke->slot_stride16);
    const r4d_u32x4* const ms = r4d_archk_moved(ms0, r4d_archk_md(Ke->stage, Ke->my_base));
    const int n = Ke->n;
    const int wpr = n >> 3;
    for (int k = start + tid; k < end; k += nt) {
      const r4d_u32x4 r = ar_add_bf16x8_u4(y4[k], ms[k]);
      y4[k] = r;
      const int row = k / wpr, i0 = (k - row * wpr) * 8;
      const int4 ri = ar_u4_to_i4(r);
      r4d_ar_hc_write_word(Ke->inj, Ke->h, row, i0, n, Ke->hc, Ke->irow, Ke->hrow,
                           reinterpret_cast<const unsigned short*>(&ri));
    }
  }
  if (CH::on) r4d_chain_done();
}

// Register form of ar_hc_write (P2P decode / verify, <= 1 word/thread).
// Overlaps seq/parity atomics with y4 load and defers gate/parity/pre loads into the PCIe RTT.
template <class CH>
__global__ __launch_bounds__(1024) void r4d_ar_hc_write_reg_kernel(ArHcKargs K_arg) {
  (void)K_arg;
  {
    const ArHcKarg Kw = ar_hc_karg();
    r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
  }
  if (CH::on) r4d_chain_wait();
  __shared__ unsigned int s_seq, s_slot;
  __shared__ long long s_gate_word;
  const int b = (int)blockIdx.x, nb = (int)gridDim.x;
  const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
  const uint32_t nw = (uint32_t)(nt >> 5);

  int k, row, i0;
  bool live;
  r4d_u32x4 v;
  {
    const ArHcKarg K0 = ar_hc_karg();
    unsigned int seq_old = 0u, slot_old = 0u;
    if (tid == 0) seq_old = atomicAdd(&K0->seq_ctrs[b], 1u);
    if (tid == (int)kWave) slot_old = atomicAdd(&K0->seq_ctrs[K0->nbw + (unsigned)b], 1u);
    const int n16 = K0->n16;
    const int w = (n16 + nb - 1) / nb;
    const int start = b * w;
    int end = start + w;
    if (end > n16) end = n16;
    k = start + tid;
    live = (k < end);
    const int kk = live ? k : 0;
    const int wpr = K0->n >> 3;
    row = kk / wpr;
    i0 = (kk - row * wpr) * 8;
    v = reinterpret_cast<const r4d_u32x4*>(K0->y4)[kk];
    if (tid == 0) s_seq = seq_old + 1u;
    if (tid == (int)kWave) s_slot = (slot_old + 1u) & 1u;
    r4d_lds_barrier();
  }

  R4dArHcPre pre;
  r4d_u32x4 m = { 0u, 0u, 0u, 0u };
  {
    const ArHcKarg Kh = ar_hc_karg();
    const unsigned int sq = s_seq;
    const unsigned int slot = s_slot;
    r4d_u32x4* const ps =
        reinterpret_cast<r4d_u32x4*>(Kh->peer_base + (size_t)slot * Kh->slot_stride16);
    const r4d_u32x4* const ms =
        reinterpret_cast<const r4d_u32x4*>(Kh->my_base + (size_t)slot * Kh->slot_stride16);
    ar_word_handshake_prefetch(
        Kh->peer_flags, Kh->my_flags, Kh->nbw, slot, (unsigned)b, sq, Kh->drain, nw,
        [&](unsigned int& hh) {
          if (live) {
            ps[k] = v;
            hh = ar_archk_u4v(v, 4u * (unsigned)k);
          }
        },
        [&]() {
          const ArHcKarg Kp = ar_hc_karg();
          if (tid == (int)kWave) {
            s_gate_word = Kp->gate
                ? __hip_atomic_load(Kp->gate, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
                : 0LL;
          }
          if (tid >= (int)kWave) {
            unsigned int* const par = Kp->seq_ctrs + Kp->nbw;
            const uint32_t ctid = (uint32_t)tid - kWave;
            const uint32_t nt_tail = (uint32_t)nt - kWave;
            for (unsigned int j = (unsigned)b + (ctid + 1u) * (unsigned)nb; j < Kp->nbw;
                 j += nt_tail * (unsigned)nb)
              atomicAdd(&par[j], 1u);
          }
          r4d_ar_hc_write_load(Kp->inj, Kp->h, row, i0, Kp->n, Kp->hc, Kp->irow, Kp->hrow, pre);
        },
        [&](unsigned int& hh) {
          if (live) {
            m = ms[k];
            hh += ar_archk_u4v(m, 4u * (unsigned)k);
          }
        });
    r4d_ar_link_landed(Kh->gate, (tid == 0) ? s_gate_word : 0LL, Kh->gate_ctr,
                       (unsigned int)nb, (unsigned int)tid);
  }

  if (live) {
    const ArHcKarg Ke = ar_hc_karg();
    const r4d_u32x4 r = ar_add_bf16x8_u4(v, m);
    reinterpret_cast<r4d_u32x4*>(Ke->y4)[k] = r;
    r4d_ar_hc_write_apply_i4(Ke->h, row, i0, Ke->n, Ke->hc, Ke->hrow, ar_u4_to_i4(r), pre);
  }
  if (CH::on) r4d_chain_done();
}

// Register form of ar_gather_hc_write (P2P decode / verify, <= 1 word/thread, LDS slot table).
// Overlaps seq/parity atomics with LDS slot-table clear and defers gate/parity/pre loads into the
// PCIe RTT so gather_word and R4dArHcPre register lifetimes never overlap.
template <class CH>
__global__ __launch_bounds__(1024) void r4d_ar_gather_hc_write_reg_kernel(ArHcKargs K_arg) {
  (void)K_arg;
  {
    const ArHcKarg Kw = ar_hc_karg();
    r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
  }
  if (CH::on) r4d_chain_wait();
  __shared__ unsigned int s_seq, s_slot;
  __shared__ long long s_gate_word;
  __shared__ int   s_i[R4D_ARG_ROWS * R4D_ARG_SLOTS];
  __shared__ float s_w[R4D_ARG_ROWS * R4D_ARG_SLOTS];
  __shared__ float s_g[R4D_ARG_ROWS];
  const int b = (int)blockIdx.x, nb = (int)gridDim.x;
  const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
  const uint32_t nw = (uint32_t)(nt >> 5);

  int k, row_lo, nrow, row, i0;
  bool live;
  {
    const ArHcKarg K0 = ar_hc_karg();
    unsigned int seq_old = 0u, slot_old = 0u;
    if (tid == 0) seq_old = atomicAdd(&K0->seq_ctrs[b], 1u);
    if (tid == (int)kWave) slot_old = atomicAdd(&K0->seq_ctrs[K0->nbw + (unsigned)b], 1u);
    const int n16 = K0->n16;
    const int w = (n16 + nb - 1) / nb;
    const int start = b * w;
    int end = start + w;
    if (end > n16) end = n16;
    const int wpr = K0->n >> 3;
    row_lo = start / wpr;
    nrow = end > start ? (end - 1) / wpr - row_lo + 1 : 0;
    k = start + tid;
    live = (k < end);
    const int kk = live ? k : (end > start ? start : 0);
    row = kk / wpr;
    i0 = (kk - row * wpr) * 8;
    const int K = K0->G.top_k;
    for (int x = tid; x < nrow * K; x += nt) s_i[x] = -1;
    if (tid == 0) s_seq = seq_old + 1u;
    if (tid == (int)kWave) s_slot = (slot_old + 1u) & 1u;
    r4d_lds_barrier();
  }

  r4d_u32x4 v = { 0u, 0u, 0u, 0u };
  {
    const ArHcKarg Kg = ar_hc_karg();
    const R4dArGather G = ar_load_gather(Kg);
    const int K = G.top_k;
    const int lo = row_lo * K, hi = (row_lo + nrow) * K;
    for (int i = tid; i < G.T; i += nt) {
      const int f = G.sorted[i];
      if (f >= lo && f < hi) s_i[f - lo] = i;
    }
    for (int x = tid; x < nrow * K; x += nt)
      s_w[x] = bf2f(G.ew[(long)(row_lo + x / K) * G.ew_ld + x % K]);
    if (G.sh) {
      for (int r = tid; r < nrow; r += nt) {
        const float v0 = bf2f(G.sg[(long)(row_lo + r) * G.sg_ld]);
        s_g[r] = G.sig ? (1.0f / (1.0f + __expf(-v0))) : v0;
      }
    }
    r4d_lds_barrier();
    if (live)
      v = ar_i4_to_u4(r4d_ar_gather_word<false>(G, nullptr, s_i, s_w, s_g, row, row - row_lo, i0));
  }

  R4dArHcPre pre;
  r4d_u32x4 m = { 0u, 0u, 0u, 0u };
  {
    const ArHcKarg Kh = ar_hc_karg();
    const unsigned int sq = s_seq;
    const unsigned int slot = s_slot;
    r4d_u32x4* const ps =
        reinterpret_cast<r4d_u32x4*>(Kh->peer_base + (size_t)slot * Kh->slot_stride16);
    const r4d_u32x4* const ms =
        reinterpret_cast<const r4d_u32x4*>(Kh->my_base + (size_t)slot * Kh->slot_stride16);
    ar_word_handshake_prefetch(
        Kh->peer_flags, Kh->my_flags, Kh->nbw, slot, (unsigned)b, sq, Kh->drain, nw,
        [&](unsigned int& hh) {
          if (live) {
            ps[k] = v;
            hh = ar_archk_u4v(v, 4u * (unsigned)k);
          }
        },
        [&]() {
          const ArHcKarg Kp = ar_hc_karg();
          if (tid == (int)kWave) {
            s_gate_word = Kp->gate
                ? __hip_atomic_load(Kp->gate, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
                : 0LL;
          }
          if (tid >= (int)kWave) {
            unsigned int* const par = Kp->seq_ctrs + Kp->nbw;
            const uint32_t ctid = (uint32_t)tid - kWave;
            const uint32_t nt_tail = (uint32_t)nt - kWave;
            for (unsigned int j = (unsigned)b + (ctid + 1u) * (unsigned)nb; j < Kp->nbw;
                 j += nt_tail * (unsigned)nb)
              atomicAdd(&par[j], 1u);
          }
          r4d_ar_hc_write_load(Kp->inj, Kp->h, row, i0, Kp->n, Kp->hc, Kp->irow, Kp->hrow, pre);
        },
        [&](unsigned int& hh) {
          if (live) {
            m = ms[k];
            hh += ar_archk_u4v(m, 4u * (unsigned)k);
          }
        });
    r4d_ar_link_landed(Kh->gate, (tid == 0) ? s_gate_word : 0LL, Kh->gate_ctr,
                       (unsigned int)nb, (unsigned int)tid);
  }

  if (live) {
    const ArHcKarg Ke = ar_hc_karg();
    const r4d_u32x4 r = ar_add_bf16x8_u4(v, m);
    reinterpret_cast<r4d_u32x4*>(Ke->y4)[k] = r;
    r4d_ar_hc_write_apply_i4(Ke->h, row, i0, Ke->n, Ke->hc, Ke->hrow, ar_u4_to_i4(r), pre);
  }
  if (CH::on) r4d_chain_done();
}

// Staged lossless coded form of hc_write (MODE 0) and gather_hc_write (MODE 1 LDS table, MODE 2
// inverse table), handling S = 1 (including drain 4 late-push test) through S = 16 in a single
// pipelined push(j) -> publish(j) -> fold(j - 1) loop with single-pass checksum+decode caching.
template <int MODE, class CH>
__global__ __launch_bounds__(1024) void r4d_ar_hc_write_coded_staged_kernel(ArHcKargs K_arg) {
  (void)K_arg;
  {
    const ArHcKarg Kw = ar_hc_karg();
    r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
  }
  if (CH::on) r4d_chain_wait();
  constexpr int kTab = (MODE == 1) ? (R4D_ARG_ROWS * R4D_ARG_SLOTS) : 1;
  constexpr int kRow = (MODE == 1) ? R4D_ARG_ROWS : 1;
  __shared__ unsigned int s_seqv[R4D_ARC_STAGES_MAX], s_slot;
  __shared__ unsigned int s_ck_put[2][32], s_ck_chk[32], s_ck_ok;
  __shared__ long long s_gate_word;
  __shared__ int   s_i[kTab];
  __shared__ float s_w[kTab];
  __shared__ float s_g[kRow];
  const int b = (int)blockIdx.x, nb = (int)gridDim.x;
  const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
  const int lane = tid & 31;
  const uint32_t nw = (uint32_t)(nt >> 5);

  int start, end, ws, row_lo, nrow, S;
  {
    const ArHcKarg K0 = ar_hc_karg();
    S = K0->S;
    unsigned int* const seq_ctrs = K0->seq_ctrs;
    const unsigned int nbw = K0->nbw;
    unsigned int* const par = seq_ctrs + nbw;
    unsigned int seq_old = 0u, slot_old = 0u;
    if (tid < S) seq_old = atomicAdd(&seq_ctrs[b * S + tid], 1u);
    if (tid == (int)kWave) slot_old = atomicAdd(&par[b], 1u);
    const long long gw = r4d_ar_link_word(K0->gate, (unsigned int)tid);
    const int n16 = K0->n16;
    const int w = ((n16 + nb - 1) / nb + 31) & ~31;
    start = b * w;
    if (start > n16) start = n16;
    end = start + w;
    if (end > n16) end = n16;
    ws = ((w + S - 1) / S + 31) & ~31;
    const int wpr = K0->n >> 3;
    row_lo = start / wpr;
    nrow = end > start ? (end - 1) / wpr - row_lo + 1 : 0;
    if (tid == 0) s_gate_word = gw;
    if (tid < S) s_seqv[tid] = seq_old + 1u;
    if (tid == (int)kWave) s_slot = (slot_old + 1u) & 1u;
    for (unsigned int j = (unsigned)b + (unsigned)(tid + 1) * (unsigned)nb; j < nbw;
         j += (unsigned)nt * (unsigned)nb)
      atomicAdd(&par[j], 1u);
    r4d_lds_barrier();
  }

  if constexpr (MODE == 1) {
    const ArHcKarg Kt = ar_hc_karg();
    const R4dArGather G = ar_load_gather(Kt);
    const int K = G.top_k;
    for (int x = tid; x < nrow * K; x += nt) s_i[x] = -1;
    r4d_lds_barrier();
    {
      const int lo = row_lo * K, hi = (row_lo + nrow) * K;
      for (int i = tid; i < G.T; i += nt) {
        const int f = G.sorted[i];
        if (f >= lo && f < hi) s_i[f - lo] = i;
      }
    }
    for (int x = tid; x < nrow * K; x += nt)
      s_w[x] = bf2f(G.ew[(long)(row_lo + x / K) * G.ew_ld + x % K]);
    if (G.sh) {
      for (int r = tid; r < nrow; r += nt) {
        const float v0 = bf2f(G.sg[(long)(row_lo + r) * G.sg_ld]);
        s_g[r] = G.sig ? (1.0f / (1.0f + __expf(-v0))) : v0;
      }
    }
    r4d_lds_barrier();
  }

  auto lo_of = [&](int j) { const int x = start + j * ws; return x < end ? x : end; };

  if (S == 1) {
    const ArHcKarg Kl = ar_hc_karg();
    if (Kl->drain == 4) {
      if (tid == 0) store_sys_rel(&Kl->peer_flags[b], s_seqv[0]);
      const unsigned long long t0 = wall_clock64();
      while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
    }
  }

#pragma nounroll
  for (int step = 0; step <= S; ++step) {
    if (step < S) {
      const int j = step;
      const int s0 = lo_of(j), e = lo_of(j + 1);
      unsigned int hck = 0u;
      {
        const ArHcKarg Kp = ar_hc_karg();
        const R4dArc2 ps =
            r4d_arc2_at(Kp->peer_base + (size_t)s_slot * Kp->slot_stride16, Kp->n16);
        int4* const y4 = Kp->y4;
        if constexpr (MODE == 0) {
          for (int k = s0 + tid; k < e; k += nt)
            hck += r4d_arc2_put(ps, k - lane, y4[k]);
        } else {
          const R4dArGather G = ar_load_gather(Kp);
          const int wpr = Kp->n >> 3;
          for (int k = s0 + tid; k < e; k += nt) {
            const int row = k / wpr, i0 = (k - row * wpr) * 8;
            const int4 v =
                r4d_ar_gather_word<MODE == 2>(G, Kp->inv, s_i, s_w, s_g, row, row - row_lo, i0);
            y4[k] = v;
            hck += r4d_arc2_put(ps, k - lane, v);
          }
        }
      }
      {
        const ArHcKarg Kpub = ar_hc_karg();
        const unsigned int v = (unsigned)(b * S + j);
        const int drain = Kpub->drain;
        ar_archk_publish(hck, Kpub->peer_flags, Kpub->nbw, s_slot, v, s_seqv[j], drain,
                         (S == 1 && drain == 4), s_ck_put[j & 1], nw);
      }
    }
    if (step > 0) {
      const int j = step - 1;
      const int s0 = lo_of(j), e = lo_of(j + 1);
      constexpr int kCacheP = 4;
      r4d_u32x4 pv0 = {}, pv1 = {}, pv2 = {}, pv3 = {};
      {
        const ArHcKarg Kw = ar_hc_karg();
        const unsigned int v = (unsigned)(b * S + j);
        const unsigned int sq = s_seqv[j];
        const unsigned int slot = s_slot;
        const R4dArc2 ms =
            r4d_arc2_at(Kw->my_base + (size_t)slot * Kw->slot_stride16, Kw->n16);
        if (tid == 0) {
          unsigned long long z = 0;
          while (r4d_ar_seq_behind(__hip_atomic_load(&Kw->my_flags[v], __ATOMIC_RELAXED,
                                                     __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
            if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
            __builtin_amdgcn_s_sleep(1);
          }
        }
        r4d_lds_barrier();
        if (Kw->acq) __threadfence_system();
        ar_archk_wait(Kw->my_flags, Kw->nbw, slot, v, sq, s_ck_chk, s_ck_ok, nw,
                      [&](unsigned int& hh) {
          int pass = 0;
          for (int k = s0 + tid; k < e; k += nt, ++pass) {
            if (pass < kCacheP) {
              const r4d_u32x4 dec = ar_arc2_sum_get(ms, k - lane, hh);
              if (pass == 0)      pv0 = dec;
              else if (pass == 1) pv1 = dec;
              else if (pass == 2) pv2 = dec;
              else                pv3 = dec;
            } else {
              hh += r4d_arc2_sum(ms, k - lane);
            }
          }
        });
        if (j == S - 1) {
          r4d_ar_link_landed(Kw->gate, (tid == 0) ? s_gate_word : 0LL, Kw->gate_ctr,
                             (unsigned int)nb, (unsigned int)tid);
        }
      }
      {
        const ArHcKarg Kd = ar_hc_karg();
        r4d_u32x4* const y4 = reinterpret_cast<r4d_u32x4*>(Kd->y4);
        const R4dArc2 ms =
            r4d_arc2_at(Kd->my_base + (size_t)s_slot * Kd->slot_stride16, Kd->n16);
        const int n = Kd->n;
        const int wpr = n >> 3;
        int pass = 0;
        for (int k = s0 + tid; k < e; k += nt, ++pass) {
          r4d_u32x4 pv;
          if (pass < kCacheP) {
            if (pass == 0)      pv = pv0;
            else if (pass == 1) pv = pv1;
            else if (pass == 2) pv = pv2;
            else                pv = pv3;
          } else {
            pv = ar_i4_to_u4(r4d_arc2_get(ms, k - lane));
          }
          const r4d_u32x4 r = ar_add_bf16x8_u4(y4[k], pv);
          y4[k] = r;
          const int row = k / wpr, i0 = (k - row * wpr) * 8;
          const int4 ri = ar_u4_to_i4(r);
          r4d_ar_hc_write_word(Kd->inj, Kd->h, row, i0, n, Kd->hc, Kd->irow, Kd->hrow,
                               reinterpret_cast<const unsigned short*>(&ri));
        }
      }
    }
  }
  if (CH::on) r4d_chain_done();
}

// ========================================================================= ar_wres_write (2-rank)

// Register form of ar_wres_write (P2P decode / verify, <= 1 word/thread).
// Uses scalar-named sp0..sp2 for ns <= 3 (zero VGPR scratch), lane-indexed s_cf in LDS (zero
// non-karg scalar loads behind r4d_chain_wait_vec()), and defers coeff/gate/parity/S loads into
// the PCIe RTT.
template <class CH>
__global__ __launch_bounds__(1024) void r4d_ar_wres_write_reg_kernel(ArWresKargs K_arg) {
  (void)K_arg;
  {
    const ArWresKarg Kw = ar_wres_karg();
    r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
  }
  if (CH::on) r4d_chain_wait();
  __shared__ unsigned int s_seq, s_slot;
  __shared__ float s_cf[2][R4D_ARWRES_MAX];
  __shared__ long long s_gate_word;
  const int b = (int)blockIdx.x, nb = (int)gridDim.x;
  const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
  const uint32_t nw = (uint32_t)(nt >> 5);

  int k, row, i0;
  bool live;
  r4d_u32x4 v;
  {
    const ArWresKarg K0 = ar_wres_karg();
    unsigned int seq_old = 0u, slot_old = 0u;
    if (tid == 0) seq_old = atomicAdd(&K0->seq_ctrs[b], 1u);
    if (tid == (int)kWave) slot_old = atomicAdd(&K0->seq_ctrs[K0->nbw + (unsigned)b], 1u);
    const int n16 = K0->n16;
    const int w = (n16 + nb - 1) / nb;
    const int start = b * w;
    int end = start + w;
    if (end > n16) end = n16;
    k = start + tid;
    live = (k < end);
    const int kk = live ? k : 0;
    const int wpr = K0->n >> 3;
    row = kk / wpr;
    i0 = (kk - row * wpr) * 8;
    const r4d_u32x4* const u4 = reinterpret_cast<const r4d_u32x4*>(K0->u4);
    const r4d_u32x4* const u2_4 = reinterpret_cast<const r4d_u32x4*>(K0->u2_4);
    v = ar_wres_u_word_u4(u4, u2_4, kk);
    if (tid == 0) s_seq = seq_old + 1u;
    if (tid == (int)kWave) s_slot = (slot_old + 1u) & 1u;
    r4d_lds_barrier();
  }

  r4d_u32x4 sp0 = {}, sp1 = {}, sp2 = {};
  r4d_u32x4 m = { 0u, 0u, 0u, 0u };
  {
    const ArWresKarg Kh = ar_wres_karg();
    const unsigned int sq = s_seq;
    const unsigned int slot = s_slot;
    r4d_u32x4* const ps =
        reinterpret_cast<r4d_u32x4*>(Kh->peer_base + (size_t)slot * Kh->slot_stride16);
    const r4d_u32x4* const ms =
        reinterpret_cast<const r4d_u32x4*>(Kh->my_base + (size_t)slot * Kh->slot_stride16);
    ar_word_handshake_prefetch(
        Kh->peer_flags, Kh->my_flags, Kh->nbw, slot, (unsigned)b, sq, Kh->drain, nw,
        [&](unsigned int& hh) {
          if (live) {
            ps[k] = v;
            hh = ar_archk_u4v(v, 4u * (unsigned)k);
          }
        },
        [&]() {
          const ArWresKarg Kp = ar_wres_karg();
          ar_wres_load_cf_w1(Kp, s_cf);
          if (tid == (int)kWave) {
            s_gate_word = Kp->gate
                ? __hip_atomic_load(Kp->gate, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
                : 0LL;
          }
          if (tid >= (int)kWave) {
            unsigned int* const par = Kp->seq_ctrs + Kp->nbw;
            const uint32_t ctid = (uint32_t)tid - kWave;
            const uint32_t nt_tail = (uint32_t)nt - kWave;
            for (unsigned int j = (unsigned)b + (ctid + 1u) * (unsigned)nb; j < Kp->nbw;
                 j += nt_tail * (unsigned)nb)
              atomicAdd(&par[j], 1u);
          }
          if (live && Kp->ns <= 3) {
            const unsigned short* const srow = Kp->s_buf + (long)row * Kp->sld + i0;
            const long stride_n = (long)Kp->n;
            const int ns = Kp->ns;
            if (ns > 0) sp0 = *reinterpret_cast<const r4d_u32x4*>(srow);
            if (ns > 1) sp1 = *reinterpret_cast<const r4d_u32x4*>(srow + stride_n);
            if (ns > 2) sp2 = *reinterpret_cast<const r4d_u32x4*>(srow + 2L * stride_n);
          }
        },
        [&](unsigned int& hh) {
          if (live) {
            m = ms[k];
            hh += ar_archk_u4v(m, 4u * (unsigned)k);
          }
        });
    r4d_ar_link_landed(Kh->gate, (tid == 0) ? s_gate_word : 0LL, Kh->gate_ctr,
                       (unsigned int)nb, (unsigned int)tid);
  }

  if (live) {
    const ArWresKarg Ke = ar_wres_karg();
    const r4d_u32x4 r = ar_add_bf16x8_u4(v, m);
    const int ns = Ke->ns;
    if (ns <= 3) {
      const float uv[8] = {
        bf16w_lo(r[0]), bf16w_hi(r[0]),
        bf16w_lo(r[1]), bf16w_hi(r[1]),
        bf16w_lo(r[2]), bf16w_hi(r[2]),
        bf16w_lo(r[3]), bf16w_hi(r[3])
      };
      unsigned short* const srow = Ke->s_buf + (long)row * Ke->sld + i0;
      const long stride_n = (long)Ke->n;
      if (ns > 0)
        *reinterpret_cast<r4d_u32x4*>(srow) =
            ar_wres_update_stream(uv, sp0, s_cf[1][0], s_cf[0][0]);
      if (ns > 1)
        *reinterpret_cast<r4d_u32x4*>(srow + stride_n) =
            ar_wres_update_stream(uv, sp1, s_cf[1][1], s_cf[0][1]);
      if (ns > 2)
        *reinterpret_cast<r4d_u32x4*>(srow + 2L * stride_n) =
            ar_wres_update_stream(uv, sp2, s_cf[1][2], s_cf[0][2]);
    } else {
      ar_wres_word_lds(Ke->s_buf, row, i0, Ke->n, ns, Ke->sld, r, s_cf);
    }
  }
  if (CH::on) r4d_chain_done();
}

// Plain / host-mailbox fallback of ar_wres_write.
template <class CH>
__global__ __launch_bounds__(1024) void r4d_ar_wres_write_kernel(ArWresKargs K_arg) {
  (void)K_arg;
  {
    const ArWresKarg Kw = ar_wres_karg();
    if (!Kw->stage) r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
  }
  if (CH::on) r4d_chain_wait();
  __shared__ unsigned int s_seq, s_slot;
  __shared__ unsigned int s_ck_put[32], s_ck_chk[32], s_ck_ok;
  __shared__ float s_cf[2][R4D_ARWRES_MAX];
  __shared__ long long s_gate_word;
  const int b = (int)blockIdx.x, nb = (int)gridDim.x;
  const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
  const uint32_t nw = (uint32_t)(nt >> 5);

  int start, end;
  {
    const ArWresKarg K0 = ar_wres_karg();
    const long long gw = r4d_ar_link_word(K0->gate, (unsigned int)tid);
    if (tid == 0) s_gate_word = gw;
    ar_wres_load_cf(K0, s_cf);
    r4d_ar_seq_take(K0->seq_ctrs, K0->nbw, s_seq, s_slot);
    const int n16 = K0->n16;
    const int w = (n16 + nb - 1) / nb;
    start = b * w;
    end = start + w;
    if (end > n16) end = n16;
  }

  {
    const ArWresKarg Kh = ar_wres_karg();
    const unsigned int sq = s_seq;
    const unsigned int slot = s_slot;
    r4d_u32x4* const ps =
        reinterpret_cast<r4d_u32x4*>(Kh->peer_base + (size_t)slot * Kh->slot_stride16);
    const r4d_u32x4* const ms =
        reinterpret_cast<const r4d_u32x4*>(Kh->my_base + (size_t)slot * Kh->slot_stride16);
    const r4d_u32x4* const u4 = reinterpret_cast<const r4d_u32x4*>(Kh->u4);
    const r4d_u32x4* const u2_4 = reinterpret_cast<const r4d_u32x4*>(Kh->u2_4);
    const long md = r4d_archk_md(Kh->stage, Kh->my_base);
    const int drain = Kh->drain;
    if (drain == 4) {
      if (tid == 0) store_sys_rel(&Kh->peer_flags[b], sq);
      const unsigned long long t0 = wall_clock64();
      while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
    }
    unsigned int hck = 0u;
    for (int k = start + tid; k < end; k += nt) {
      const r4d_u32x4 v = ar_wres_u_word_u4(u4, u2_4, k);
      ps[k] = v;
      hck += ar_archk_u4v(v, 4u * (unsigned)k);
    }
    ar_archk_publish(hck, Kh->peer_flags, Kh->nbw, slot, (unsigned)b, sq, drain,
                     drain == 4, s_ck_put, nw);
    if (tid == 0) {
      unsigned long long z = 0;
      while (r4d_ar_seq_behind(__hip_atomic_load(&Kh->my_flags[b], __ATOMIC_RELAXED,
                                                 __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
        if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
        __builtin_amdgcn_s_sleep(1);
      }
    }
    r4d_lds_barrier();
    if (Kh->acq) __threadfence_system();
    ar_archk_wait(Kh->my_flags, Kh->nbw, slot, (unsigned)b, sq, s_ck_chk, s_ck_ok, nw,
                  [&](unsigned int& h) {
      for (int k = start + tid; k < end; k += nt)
        h += ar_archk_u4v(r4d_archk_keep(&ms[k], md), 4u * (unsigned)k);
    });
    if (md) __syncthreads();
    r4d_ar_link_landed(Kh->gate, (tid == 0) ? s_gate_word : 0LL, Kh->gate_ctr,
                       (unsigned int)nb, (unsigned int)tid);
  }

  {
    const ArWresKarg Ke = ar_wres_karg();
    const r4d_u32x4* const u4 = reinterpret_cast<const r4d_u32x4*>(Ke->u4);
    const r4d_u32x4* const u2_4 = reinterpret_cast<const r4d_u32x4*>(Ke->u2_4);
    const r4d_u32x4* const ms0 =
        reinterpret_cast<const r4d_u32x4*>(Ke->my_base + (size_t)s_slot * Ke->slot_stride16);
    const r4d_u32x4* const ms = r4d_archk_moved(ms0, r4d_archk_md(Ke->stage, Ke->my_base));
    const int n = Ke->n;
    const int wpr = n >> 3;
    for (int k = start + tid; k < end; k += nt) {
      const r4d_u32x4 lv = ar_wres_u_word_u4(u4, u2_4, k);
      const r4d_u32x4 r = ar_add_bf16x8_u4(lv, ms[k]);
      const int row = k / wpr, i0 = (k - row * wpr) * 8;
      ar_wres_word_lds(Ke->s_buf, row, i0, n, Ke->ns, Ke->sld, r, s_cf);
    }
  }
  if (CH::on) r4d_chain_done();
}

// Staged lossless coded form of ar_wres_write (S = 1..16, single-loop pipeline with single-pass
// checksum+decode caching and LDS coefficients).
template <class CH>
__global__ __launch_bounds__(1024) void r4d_ar_wres_write_coded_staged_kernel(ArWresKargs K_arg) {
  (void)K_arg;
  {
    const ArWresKarg Kw = ar_wres_karg();
    r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
  }
  if (CH::on) r4d_chain_wait();
  __shared__ unsigned int s_seqv[R4D_ARC_STAGES_MAX], s_slot;
  __shared__ unsigned int s_ck_put[2][32], s_ck_chk[32], s_ck_ok;
  __shared__ float s_cf[2][R4D_ARWRES_MAX];
  __shared__ long long s_gate_word;
  const int b = (int)blockIdx.x, nb = (int)gridDim.x;
  const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
  const int lane = tid & 31;
  const uint32_t nw = (uint32_t)(nt >> 5);

  int start, end, ws, S;
  {
    const ArWresKarg K0 = ar_wres_karg();
    S = K0->S;
    unsigned int* const seq_ctrs = K0->seq_ctrs;
    const unsigned int nbw = K0->nbw;
    unsigned int* const par = seq_ctrs + nbw;
    unsigned int seq_old = 0u, slot_old = 0u;
    if (tid < S) seq_old = atomicAdd(&seq_ctrs[b * S + tid], 1u);
    if (tid == (int)kWave) slot_old = atomicAdd(&par[b], 1u);
    const long long gw = r4d_ar_link_word(K0->gate, (unsigned int)tid);
    ar_wres_load_cf(K0, s_cf);
    const int n16 = K0->n16;
    const int w = ((n16 + nb - 1) / nb + 31) & ~31;
    start = b * w;
    if (start > n16) start = n16;
    end = start + w;
    if (end > n16) end = n16;
    ws = ((w + S - 1) / S + 31) & ~31;
    if (tid == 0) s_gate_word = gw;
    if (tid < S) s_seqv[tid] = seq_old + 1u;
    if (tid == (int)kWave) s_slot = (slot_old + 1u) & 1u;
    for (unsigned int j = (unsigned)b + (unsigned)(tid + 1) * (unsigned)nb; j < nbw;
         j += (unsigned)nt * (unsigned)nb)
      atomicAdd(&par[j], 1u);
    r4d_lds_barrier();
  }

  auto lo_of = [&](int j) { const int x = start + j * ws; return x < end ? x : end; };

  if (S == 1) {
    const ArWresKarg Kl = ar_wres_karg();
    if (Kl->drain == 4) {
      if (tid == 0) store_sys_rel(&Kl->peer_flags[b], s_seqv[0]);
      const unsigned long long t0 = wall_clock64();
      while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
    }
  }

#pragma nounroll
  for (int step = 0; step <= S; ++step) {
    if (step < S) {
      const int j = step;
      const int s0 = lo_of(j), e = lo_of(j + 1);
      unsigned int hck = 0u;
      {
        const ArWresKarg Kp = ar_wres_karg();
        const R4dArc2 ps =
            r4d_arc2_at(Kp->peer_base + (size_t)s_slot * Kp->slot_stride16, Kp->n16);
        const r4d_u32x4* const u4 = reinterpret_cast<const r4d_u32x4*>(Kp->u4);
        const r4d_u32x4* const u2_4 = reinterpret_cast<const r4d_u32x4*>(Kp->u2_4);
        for (int k = s0 + tid; k < e; k += nt) {
          const r4d_u32x4 v = ar_wres_u_word_u4(u4, u2_4, k);
          hck += r4d_arc2_put(ps, k - lane, ar_u4_to_i4(v));
        }
      }
      {
        const ArWresKarg Kpub = ar_wres_karg();
        const unsigned int v = (unsigned)(b * S + j);
        const int drain = Kpub->drain;
        ar_archk_publish(hck, Kpub->peer_flags, Kpub->nbw, s_slot, v, s_seqv[j], drain,
                         (S == 1 && drain == 4), s_ck_put[j & 1], nw);
      }
    }
    if (step > 0) {
      const int j = step - 1;
      const int s0 = lo_of(j), e = lo_of(j + 1);
      constexpr int kCacheP = 4;
      r4d_u32x4 pv0 = {}, pv1 = {}, pv2 = {}, pv3 = {};
      {
        const ArWresKarg Kw = ar_wres_karg();
        const unsigned int v = (unsigned)(b * S + j);
        const unsigned int sq = s_seqv[j];
        const unsigned int slot = s_slot;
        const R4dArc2 ms =
            r4d_arc2_at(Kw->my_base + (size_t)slot * Kw->slot_stride16, Kw->n16);
        if (tid == 0) {
          unsigned long long z = 0;
          while (r4d_ar_seq_behind(__hip_atomic_load(&Kw->my_flags[v], __ATOMIC_RELAXED,
                                                     __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
            if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
            __builtin_amdgcn_s_sleep(1);
          }
        }
        r4d_lds_barrier();
        if (Kw->acq) __threadfence_system();
        ar_archk_wait(Kw->my_flags, Kw->nbw, slot, v, sq, s_ck_chk, s_ck_ok, nw,
                      [&](unsigned int& hh) {
          int pass = 0;
          for (int k = s0 + tid; k < e; k += nt, ++pass) {
            if (pass < kCacheP) {
              const r4d_u32x4 dec = ar_arc2_sum_get(ms, k - lane, hh);
              if (pass == 0)      pv0 = dec;
              else if (pass == 1) pv1 = dec;
              else if (pass == 2) pv2 = dec;
              else                pv3 = dec;
            } else {
              hh += r4d_arc2_sum(ms, k - lane);
            }
          }
        });
        if (j == S - 1) {
          r4d_ar_link_landed(Kw->gate, (tid == 0) ? s_gate_word : 0LL, Kw->gate_ctr,
                             (unsigned int)nb, (unsigned int)tid);
        }
      }
      {
        const ArWresKarg Kd = ar_wres_karg();
        const r4d_u32x4* const u4 = reinterpret_cast<const r4d_u32x4*>(Kd->u4);
        const r4d_u32x4* const u2_4 = reinterpret_cast<const r4d_u32x4*>(Kd->u2_4);
        const R4dArc2 ms =
            r4d_arc2_at(Kd->my_base + (size_t)s_slot * Kd->slot_stride16, Kd->n16);
        const int n = Kd->n;
        const int wpr = n >> 3;
        int pass = 0;
        for (int k = s0 + tid; k < e; k += nt, ++pass) {
          r4d_u32x4 pv;
          if (pass < kCacheP) {
            if (pass == 0)      pv = pv0;
            else if (pass == 1) pv = pv1;
            else if (pass == 2) pv = pv2;
            else                pv = pv3;
          } else {
            pv = ar_i4_to_u4(r4d_arc2_get(ms, k - lane));
          }
          const r4d_u32x4 lv = ar_wres_u_word_u4(u4, u2_4, k);
          const r4d_u32x4 r = ar_add_bf16x8_u4(lv, pv);
          const int row = k / wpr, i0 = (k - row * wpr) * 8;
          ar_wres_word_lds(Kd->s_buf, row, i0, n, Kd->ns, Kd->sld, r, s_cf);
        }
      }
    }
  }
  if (CH::on) r4d_chain_done();
}

// ========================================================================= stage / form policies

static int g_ar_stages_pin = -1;
extern "C" void r4d_ar_coded_stages_pin(int stages) { g_ar_stages_pin = stages; }
static int ar_coded_stages(int n16, int nb, unsigned nbw, bool gather = false) {
  constexpr int  kStages = 8, kStagesG = 6;
  constexpr long kMin16 = 4096L * 1024L / 16L, kMin16G = 6144L * 1024L / 16L;
  static_assert(kStages <= R4D_ARC_STAGES_MAX && kStagesG <= R4D_ARC_STAGES_MAX,
                "the staged form's parts fit its flag layout");
  int s;
  if (g_ar_stages_pin >= 0) {
    s = g_ar_stages_pin > R4D_ARC_STAGES_MAX ? R4D_ARC_STAGES_MAX : g_ar_stages_pin;
  } else if (gather) {
    s = n16 >= kMin16G ? kStagesG : 0;
  } else {
    s = n16 >= kMin16 ? kStages : 0;
  }
  int S = s;
  while (S > 1 && (long)nb * S > (long)nbw) --S;
  return S >= 2 ? S : 0;
}

/* Whether a message of n16 chunks fits the coded form in a slot of `slot_stride16` words on a P2P
 * instance (`stage` 0): whole waves' chunks, and the coded image within the slot. */
int r4d_ar_coded2_ok(long n16, long slot_stride16, long stage) {
  return n16 > 0 && n16 % 32 == 0 && !stage &&
         r4d_arc2_bytes(n16) <= (size_t)slot_stride16 * 16;
}
/* Bytes a slot needs to hold the coded form of any message of up to n16 chunks. */
long r4d_ar_coded2_bytes(long n16) { return (long)r4d_arc2_bytes((n16 + 31) / 32 * 32); }

/* Test hooks (r4d_selftest). */
static int g_ar_form = -1;
extern "C" void r4d_ar_form_pin(int form) { g_ar_form = form; }

static int g_ar_late_push = 0;
extern "C" void r4d_ar_late_push_pin(int on) { g_ar_late_push = on; }

static bool ar_reg_form(int n16, int nb, int nt, long hc, long stage) {
  return g_ar_form != 0 && (n16 + nb - 1) / nb <= nt && hc <= R4D_ARHC_MAX && !stage;
}

// ========================================================================= IPC / P2P helpers

static_assert(sizeof(hipIpcMemHandle_t) <= R4D_AR_HANDLE_BYTES,
              "ipc handle larger than the ABI buffer");

long r4d_ar_ipc_alloc(long size, int finegrained, char* out_handle, int* out_len) {
  void* p = nullptr;
  if (finegrained) HIPOK(hipExtMallocWithFlags(&p, size, hipDeviceMallocFinegrained));
  else HIPOK(hipMalloc(&p, size));
  HIPOK(hipMemset(p, 0, size));
  // The zeroes must land before the pointer reaches a peer, or its first push or flag store could
  // race the queued memset.
  HIPOK(hipStreamSynchronize(nullptr));
  if (out_handle && out_len) {
    hipIpcMemHandle_t h;
    if (hipIpcGetMemHandle(&h, p) == hipSuccess) {
      std::memcpy(out_handle, &h, sizeof(h));
      *out_len = (int)sizeof(h);
    } else {
      (void)hipGetLastError();
      std::memset(out_handle, 0, R4D_AR_HANDLE_BYTES);
      *out_len = 0;
    }
  }
  return (long)p;
}

typedef unsigned r4d_u4v __attribute__((ext_vector_type(4)));

__global__ __launch_bounds__(256) void r4d_p2p_copy2d_k(const r4d_u4v* __restrict__ src,
                                                        r4d_u4v* __restrict__ dst, long spitch16,
                                                        long dpitch16, long wpr, int height) {
  const long cstride = (long)gridDim.x * blockDim.x;
  for (int r = blockIdx.y; r < height; r += gridDim.y) {
    const r4d_u4v* s = src + (long)r * spitch16;
    r4d_u4v* d = dst + (long)r * dpitch16;
    for (long c = (long)blockIdx.x * blockDim.x + threadIdx.x; c < wpr; c += cstride) d[c] = s[c];
  }
}

int r4d_p2p_copy2d_kernel(long dst, long src, long dpitch, long spitch, long width, long height,
                          int bx, int by, int threads, long stream) {
  if ((dst | src | dpitch | spitch | width) & 15L) return -1;
  if (height <= 0 || width <= 0) return 0;
  if (threads <= 0 || threads > 256 || (threads & 31)) return -2;
  const long wpr = width / 16;
  if (bx <= 0) bx = (int)((wpr + threads - 1) / threads);
  if (bx > 64) bx = 64;
  if (by <= 0) by = (int)height;
  if (by > (int)height) by = (int)height;
  if (by > 65535) by = 65535;
  hipLaunchKernelGGL(r4d_p2p_copy2d_k, dim3(bx, by), dim3(threads), 0, (hipStream_t)stream,
                     (const r4d_u4v*)src, (r4d_u4v*)dst, spitch / 16, dpitch / 16, wpr,
                     (int)height);
  hipError_t e = hipGetLastError();
  return e == hipSuccess ? 0 : -100 - (int)e;
}

__global__ void r4d_p2p_fence_kernel() { __threadfence_system(); }

int r4d_p2p_fence(long stream) {
  hipLaunchKernelGGL(r4d_p2p_fence_kernel, dim3(1), dim3(1), 0, (hipStream_t)stream);
  hipError_t e = hipGetLastError();
  return e == hipSuccess ? 0 : -100 - (int)e;
}

int r4d_p2p_copy2d(long dst, long src, long dpitch, long spitch, long width, long height,
                   long stream) {
  hipError_t e = hipMemcpy2DAsync((void*)dst, (size_t)dpitch, (const void*)src, (size_t)spitch,
                                  (size_t)width, (size_t)height, hipMemcpyDeviceToDevice,
                                  (hipStream_t)stream);
  return e == hipSuccess ? 0 : -100 - (int)e;
}

void r4d_ar_ipc_free(long p) { if (p) (void)hipFree((void*)p); }

long r4d_ar_host_alloc(long size) {
  void* p = nullptr;
  HIPOK(hipHostMalloc(&p, size, hipHostMallocCoherent | hipHostMallocMapped |
                                    hipHostMallocPortable));
  std::memset(p, 0, (size_t)size);
  void* d = nullptr;
  const hipError_t e = hipHostGetDevicePointer(&d, p, 0);
  if (e != hipSuccess || d != p) {
    (void)hipHostFree(p);
    throw std::runtime_error(e != hipSuccess
        ? std::string("host mailbox: no card address: ") + hipGetErrorString(e)
        : std::string("host mailbox: the card address differs from the CPU address"));
  }
  return (long)p;
}
void r4d_ar_host_free(long p) { if (p) (void)hipHostFree((void*)p); }

void r4d_ar_ipc_enable_peer(long peer) {
  hipError_t e = hipDeviceEnablePeerAccess((int)peer, 0);
  if (e == hipErrorPeerAccessAlreadyEnabled) { (void)hipGetLastError(); return; }
  if (e != hipSuccess)
    throw std::runtime_error(std::string("enable_peer: ") + hipGetErrorString(e));
}

// ========================================================================= C ABI Launchers

void r4d_ar_hc_write(long peer_scratch, long my_scratch, long peer_flags, long my_flags,
                     long seq_ctrs, long slot_stride16, long y, long inj, long h, long M, long n,
                     long hc, long irow, long hrow, long stream_i, long nblocks, long nthreads,
                     long drain, long acq, long gate, long gate_ctr, long stage, long chain,
                     long coded) {
  hipStream_t st = (hipStream_t)stream_i;
  if (n <= 0 || M <= 0 || n % 8)
    throw std::runtime_error("ar_hc_write: n must be a positive multiple of 8");
  if (hc < 1 || hrow % 8)
    throw std::runtime_error("ar_hc_write: the streams must be whole 16B words");
  if (M * n * 2 / 16 > slot_stride16)
    throw std::runtime_error("ar_hc_write: message larger than a slot");
  const int n16 = (int)(M * n * 2 / 16);
  int nb = (int)nblocks;
  if (nb < 1) nb = 1;
  if (nb > n16) nb = n16;
  if (nb > R4D_AR_MAX_BLOCKS) nb = R4D_AR_MAX_BLOCKS;
  const unsigned nbw = (unsigned)r4d_ar_max_blocks();
  if ((unsigned)nb > nbw) nb = (int)nbw;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  nt &= ~31;

  ArHcKargs K;
  std::memset(&K, 0, sizeof(K));
  K.y4            = (int4*)y;
  K.peer_base     = (int4*)peer_scratch;
  K.my_base       = (const int4*)my_scratch;
  K.peer_flags    = (unsigned int*)peer_flags;
  K.my_flags      = (unsigned int*)my_flags;
  K.seq_ctrs      = (unsigned int*)seq_ctrs;
  K.inj           = (const unsigned short*)inj;
  K.h             = (unsigned short*)h;
  K.gate          = (long long*)gate;
  K.gate_ctr      = (unsigned int*)gate_ctr;
  K.irow          = irow;
  K.hrow          = hrow;
  K.stage         = stage;
  K.n16           = n16;
  K.n             = (int)n;
  K.hc            = (int)hc;
  K.slot_stride16 = (int)slot_stride16;
  K.drain         = (int)drain;
  K.acq           = (int)acq;
  K.nbw           = nbw;
  K.S             = 1;

  if (coded && r4d_ar_coded2_ok(n16, slot_stride16, stage)) {
    if (nb > n16 / 32) nb = n16 / 32;
    if (g_ar_late_push) K.drain = 4;
    const int stg = (K.drain == 4) ? 0 : ar_coded_stages(n16, nb, nbw);
    K.S = stg ? stg : 1;
    if (chain) r4d_ar_hc_write_coded_staged_kernel<0, r4dchain><<<nb, nt, 0, st>>>(K);
    else       r4d_ar_hc_write_coded_staged_kernel<0, R4dUnchained><<<nb, nt, 0, st>>>(K);
    return;
  }
  if (ar_reg_form(n16, nb, nt, hc, stage)) {
    if (g_ar_late_push) K.drain = 4;
    if (chain) r4d_ar_hc_write_reg_kernel<r4dchain><<<nb, nt, 0, st>>>(K);
    else       r4d_ar_hc_write_reg_kernel<R4dUnchained><<<nb, nt, 0, st>>>(K);
    return;
  }
  if (chain) r4d_ar_hc_write_kernel<r4dchain><<<nb, nt, 0, st>>>(K);
  else       r4d_ar_hc_write_kernel<R4dUnchained><<<nb, nt, 0, st>>>(K);
}

int r4d_ar_gather_hc_write(long peer_scratch, long my_scratch, long peer_flags, long my_flags,
                           long seq_ctrs, long slot_stride16, long y, long inj, long h, long M,
                           long n, long hc, long irow, long hrow, long ye, long ew, long sorted,
                           long sh, long sg, long ye_ld, long ew_ld, long sh_ld, long sg_ld,
                           long top_k, long sig, long stream_i, long nblocks, long nthreads,
                           long drain, long acq, long inv, long gate, long gate_ctr, long stage,
                           long chain, long coded) {
  hipStream_t st = (hipStream_t)stream_i;
  if (n <= 0 || M <= 0 || n % 8 || hc < 1 || hrow % 8) return -1;
  if (top_k < 1 || top_k > R4D_ARG_SLOTS) return -2;
  if (ye_ld % 8 || (sh && sh_ld < n)) return -3;
  if (M * n * 2 / 16 > slot_stride16) return -5;
  const int n16 = (int)(M * n * 2 / 16);
  const int wpr = (int)(n / 8);
  const unsigned nbw = (unsigned)r4d_ar_max_blocks();
  int nb = (int)nblocks;
  if (nb < 1) nb = 1;
  int wmax = (R4D_ARG_ROWS - 1) * wpr;
  const int wmax_c = ((R4D_ARG_ROWS - 1) * wpr) & ~31;
  bool cod = coded && r4d_ar_coded2_ok(n16, slot_stride16, stage);
  if (cod && wmax_c >= 32) wmax = wmax_c;
  else if (cod && inv != 0 && n16 > nb) wmax = 1;
  else cod = false;
  const int nb_min = (n16 + wmax - 1) / wmax;
  const int nb_lim = R4D_AR_MAX_BLOCKS < (int)nbw ? R4D_AR_MAX_BLOCKS : (int)nbw;
  const bool by_inv = inv != 0 && nb_min > nb && (!chain || cod || M > 64 || nb_min > nb_lim);
  if (!by_inv && nb < nb_min) nb = nb_min;
  if (nb > n16) nb = n16;
  if (cod && nb > n16 / 32) nb = n16 / 32;
  if (nb > R4D_AR_MAX_BLOCKS || (unsigned)nb > nbw) return -4;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  nt &= ~31;

  ArHcKargs K;
  std::memset(&K, 0, sizeof(K));
  K.G.ye          = (const unsigned short*)ye;
  K.G.ew          = (const unsigned short*)ew;
  K.G.sorted      = (const int*)sorted;
  K.G.sh          = (const unsigned short*)sh;
  K.G.sg          = (const unsigned short*)sg;
  K.G.ye_ld       = ye_ld;
  K.G.ew_ld       = ew_ld;
  K.G.sh_ld       = sh_ld;
  K.G.sg_ld       = sg_ld;
  K.G.top_k       = (int)top_k;
  K.G.T           = (int)(M * top_k);
  K.G.sig         = (int)sig;
  K.y4            = (int4*)y;
  K.peer_base     = (int4*)peer_scratch;
  K.my_base       = (const int4*)my_scratch;
  K.peer_flags    = (unsigned int*)peer_flags;
  K.my_flags      = (unsigned int*)my_flags;
  K.seq_ctrs      = (unsigned int*)seq_ctrs;
  K.inj           = (const unsigned short*)inj;
  K.h             = (unsigned short*)h;
  K.inv           = by_inv ? (const int*)inv : nullptr;
  K.gate          = (long long*)gate;
  K.gate_ctr      = (unsigned int*)gate_ctr;
  K.irow          = irow;
  K.hrow          = hrow;
  K.stage         = stage;
  K.n16           = n16;
  K.n             = (int)n;
  K.hc            = (int)hc;
  K.slot_stride16 = (int)slot_stride16;
  K.drain         = (int)drain;
  K.acq           = (int)acq;
  K.nbw           = nbw;
  K.S             = 1;

  if (cod) {
    if (g_ar_late_push) K.drain = 4;
    const int stg = (K.drain == 4) ? 0 : ar_coded_stages(n16, nb, nbw, true);
    K.S = stg ? stg : 1;
    if (by_inv) {
      r4d_launch_gather_inv((int*)inv, (const int*)sorted, K.G.T, st);
      r4d_ar_hc_write_coded_staged_kernel<2, R4dUnchained><<<nb, nt, 0, st>>>(K);
    } else if (chain) {
      r4d_ar_hc_write_coded_staged_kernel<1, r4dchain><<<nb, nt, 0, st>>>(K);
    } else {
      r4d_ar_hc_write_coded_staged_kernel<1, R4dUnchained><<<nb, nt, 0, st>>>(K);
    }
  } else if (!by_inv && ar_reg_form(n16, nb, nt, hc, stage)) {
    if (g_ar_late_push) K.drain = 4;
    if (chain) r4d_ar_gather_hc_write_reg_kernel<r4dchain><<<nb, nt, 0, st>>>(K);
    else       r4d_ar_gather_hc_write_reg_kernel<R4dUnchained><<<nb, nt, 0, st>>>(K);
  } else if (by_inv) {
    r4d_launch_gather_inv((int*)inv, (const int*)sorted, K.G.T, st);
    r4d_ar_gather_hc_write_kernel<true, R4dUnchained><<<nb, nt, 0, st>>>(K);
  } else if (chain) {
    r4d_ar_gather_hc_write_kernel<false, r4dchain><<<nb, nt, 0, st>>>(K);
  } else {
    r4d_ar_gather_hc_write_kernel<false, R4dUnchained><<<nb, nt, 0, st>>>(K);
  }
  return (int)hipGetLastError();
}

int r4d_ar_gather_inv(long inv, long sorted, long T, long stream_i) {
  if (!inv || !sorted || T < 1) return -1;
  r4d_launch_gather_inv((int*)inv, (const int*)sorted, (int)T, (hipStream_t)stream_i);
  return (int)hipGetLastError();
}

void r4d_ar_oneshot_2rank_exact(long peer_scratch, long my_scratch, long peer_flags,
                                long my_flags, long seq_ctrs, long slot_stride16,
                                long inp, long out, long n_elem, long dtype,
                                long stream_i, long nblocks, long nthreads,
                                long drain, long acq, long stage, long chain) {
  hipStream_t st = (hipStream_t)stream_i;
  if (dtype < 0 || dtype > 2) throw std::runtime_error("all_reduce: bad dtype");
  const int esize = (dtype == 2) ? 4 : 2;
  const long nbytes = (long)n_elem * esize;
  if (nbytes % 16 != 0) throw std::runtime_error("all_reduce: n_elem*esize not 16B-aligned");
  if (nbytes / 16 > slot_stride16) throw std::runtime_error("all_reduce: message larger than a slot");
  const int n16 = (int)(nbytes / 16);
  if (n16 <= 0) return;
  int nb = (int)nblocks;
  if (nb < 1) nb = 1;
  if (nb > n16) nb = n16;
  if (nb > R4D_AR_MAX_BLOCKS) nb = R4D_AR_MAX_BLOCKS;
  const unsigned nbw = (unsigned)r4d_ar_max_blocks();
  if ((unsigned)nb > nbw) nb = (int)nbw;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  nt &= ~31;
  if (g_ar_late_push) drain = 4;

  ArExactKargs K;
  std::memset(&K, 0, sizeof(K));
  K.in4           = (const int4*)inp;
  K.peer_base     = (int4*)peer_scratch;
  K.my_base       = (const int4*)my_scratch;
  K.out4          = (int4*)out;
  K.peer_flags    = (unsigned int*)peer_flags;
  K.my_flags      = (unsigned int*)my_flags;
  K.seq_ctrs      = (unsigned int*)seq_ctrs;
  K.stage         = stage;
  K.n16           = n16;
  K.slot_stride16 = (int)slot_stride16;
  K.drain         = (int)drain;
  K.acq           = (int)acq;
  K.nbw           = nbw;
  K.S             = 1;

  /* 1. Lossless coded staged P2P prefill path (BF16, >= 512 KiB). */
  if (dtype == 0 && !stage && g_ar_form != 0 && n16 >= 32768 &&
      r4d_ar_coded2_ok(n16, slot_stride16, stage)) {
    int nb_c = nb;
    if (nb_c > n16 / 32) nb_c = n16 / 32;
    int S = 1;
    if (K.drain != 4 && !chain) {
      if (g_ar_stages_pin >= 0) {
        S = g_ar_stages_pin <= 1 ? 1
          : (g_ar_stages_pin > R4D_ARC_STAGES_MAX ? R4D_ARC_STAGES_MAX : g_ar_stages_pin);
      } else {
        S = (n16 >= 262144) ? 16 : (n16 >= 131072) ? 8 : 4;
      }
      while (S > 1 && (long)nb_c * S > (long)nbw) --S;
    }
    K.S = S;
    if (chain) r4d_ar_oneshot_2rank_exact_coded_staged_kernel<r4dchain><<<nb_c, nt, 0, st>>>(K);
    else       r4d_ar_oneshot_2rank_exact_coded_staged_kernel<R4dUnchained><<<nb_c, nt, 0, st>>>(K);
    return;
  }

  /* 2. Register-cached P2P decode / small-message path (<= 4 words/thread, right-sized grid). */
  if (!stage && g_ar_form != 0) {
    int nb_r = nb;
    if (n16 <= 384) {
      nb_r = 1;
    } else if (n16 <= 1536) {
      const int nb_opt = (n16 + 383) / 384;
      if (nb_r > nb_opt) nb_r = nb_opt;
    }
    const int w = (n16 + nb_r - 1) / nb_r;
    if (w <= 4 * nt) {
      int wpt = (w + nt - 1) / nt;
      if (wpt == 3) wpt = 4;
      int nt_r = (((w + wpt - 1) / wpt) + 31) & ~31;
      if (nt_r < 64) nt_r = 64;
      /* Keep chained grids inside the 384-wave unbarred occupancy room on 64 CUs. */
      if (chain && nb_r * (nt_r >> 5) > 384) {
        if (wpt < 2 && (w + 1) / 2 <= 1024) {
          wpt = 2;
          nt_r = (((w + 1) / 2) + 31) & ~31;
          if (nt_r < 64) nt_r = 64;
        }
        if (nb_r * (nt_r >> 5) > 384 && wpt < 4 && (w + 3) / 4 <= 1024) {
          wpt = 4;
          nt_r = (((w + 3) / 4) + 31) & ~31;
          if (nt_r < 64) nt_r = 64;
        }
      }
#define LR(T, LN, W_, CH_) \
  r4d_ar_oneshot_2rank_exact_reg_kernel<T, LN, W_, CH_><<<nb_r, nt_r, 0, st>>>(K)
#define LRW(T, LN, CH_) \
  do { if (wpt == 1) LR(T, LN, 1, CH_); else if (wpt == 2) LR(T, LN, 2, CH_); \
       else LR(T, LN, 4, CH_); } while (0)
#define LRC(T, LN) do { if (chain) LRW(T, LN, r4dchain); else LRW(T, LN, R4dUnchained); } while (0)
      if (dtype == 0)      LRC(__hip_bfloat16, 8);
      else if (dtype == 1) LRC(__half, 8);
      else                 LRC(float, 4);
#undef LRC
#undef LRW
#undef LR
      return;
    }
  }

  /* 3. Plain / host-mailbox fallback. */
#define LK(T, LN, CH_) r4d_ar_oneshot_2rank_exact_kernel<T, LN, CH_><<<nb, nt, 0, st>>>(K)
#define L(T, LN) do { if (chain) LK(T, LN, r4dchain); else LK(T, LN, R4dUnchained); } while (0)
  if (dtype == 0)      L(__hip_bfloat16, 8);
  else if (dtype == 1) L(__half, 8);
  else                 L(float, 4);
#undef L
#undef LK
}

void r4d_ar_wres_write(long peer_scratch, long my_scratch, long peer_flags, long my_flags,
                       long seq_ctrs, long slot_stride16, long u, long u2, long wl, long rl,
                       long s_buf, long M, long n, long ns, long sld, long wbf16, long wst,
                       long rbf16, long rst, double mf, long stream_i, long nblocks, long nthreads,
                       long drain, long acq, long gate, long gate_ctr, long stage, long chain,
                       long coded) {
  hipStream_t st = (hipStream_t)stream_i;
  if (n <= 0 || M <= 0 || n % 8)
    throw std::runtime_error("ar_wres_write: n must be a positive multiple of 8");
  if (ns < 1 || ns > R4D_ARWRES_MAX || sld % 8)
    throw std::runtime_error("ar_wres_write: bad streams or sld");
  if (M * n * 2 / 16 > slot_stride16)
    throw std::runtime_error("ar_wres_write: message larger than a slot");
  const int n16 = (int)(M * n * 2 / 16);
  int nb = (int)nblocks;
  if (nb < 1) nb = 1;
  if (nb > n16) nb = n16;
  if (nb > R4D_AR_MAX_BLOCKS) nb = R4D_AR_MAX_BLOCKS;
  const unsigned nbw = (unsigned)r4d_ar_max_blocks();
  if ((unsigned)nb > nbw) nb = (int)nbw;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  nt &= ~31;

  ArWresKargs K;
  std::memset(&K, 0, sizeof(K));
  K.u4            = (const int4*)u;
  K.u2_4          = (const int4*)u2;
  K.peer_base     = (int4*)peer_scratch;
  K.my_base       = (const int4*)my_scratch;
  K.peer_flags    = (unsigned int*)peer_flags;
  K.my_flags      = (unsigned int*)my_flags;
  K.seq_ctrs      = (unsigned int*)seq_ctrs;
  K.wl            = (const void*)wl;
  K.rl            = (const void*)rl;
  K.s_buf         = (unsigned short*)s_buf;
  K.gate          = (long long*)gate;
  K.gate_ctr      = (unsigned int*)gate_ctr;
  K.sld           = sld;
  K.wst           = wst;
  K.rst           = rst;
  K.stage         = stage;
  K.n16           = n16;
  K.n             = (int)n;
  K.ns            = (int)ns;
  K.wbf16         = (int)wbf16;
  K.rbf16         = (int)rbf16;
  K.mf            = (float)mf;
  K.slot_stride16 = (int)slot_stride16;
  K.drain         = (int)drain;
  K.acq           = (int)acq;
  K.nbw           = nbw;
  K.S             = 1;

  if (coded && r4d_ar_coded2_ok(n16, slot_stride16, stage)) {
    if (nb > n16 / 32) nb = n16 / 32;
    if (g_ar_late_push) K.drain = 4;
    const int stg = (K.drain == 4) ? 0 : ar_coded_stages(n16, nb, nbw);
    K.S = stg ? stg : 1;
    if (chain) r4d_ar_wres_write_coded_staged_kernel<r4dchain><<<nb, nt, 0, st>>>(K);
    else       r4d_ar_wres_write_coded_staged_kernel<R4dUnchained><<<nb, nt, 0, st>>>(K);
    return;
  }
  if (ar_reg_form(n16, nb, nt, ns, stage)) {
    if (g_ar_late_push) K.drain = 4;
    if (chain) r4d_ar_wres_write_reg_kernel<r4dchain><<<nb, nt, 0, st>>>(K);
    else       r4d_ar_wres_write_reg_kernel<R4dUnchained><<<nb, nt, 0, st>>>(K);
    return;
  }
  if (chain) r4d_ar_wres_write_kernel<r4dchain><<<nb, nt, 0, st>>>(K);
  else       r4d_ar_wres_write_kernel<R4dUnchained><<<nb, nt, 0, st>>>(K);
}
