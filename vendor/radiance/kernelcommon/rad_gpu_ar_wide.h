// rad_gpu_ar_wide.h -- shared transport of the wide (ws>2) all-reduce family.
// Included by libr4d/r4d_ar_wide.h and libhalo/halo_ar_wide.h with RAD_ARW_PFX / RAD_ARW_UPFX /
// RAD_ARW_PEERS_T defined.
#ifndef RAD_ARW_CAT2
#define RAD_ARW_CAT2(a, b) a##b
#define RAD_ARW_CAT(a, b) RAD_ARW_CAT2(a, b)
#endif
#define RAD_ARW_F(x) RAD_ARW_CAT(RAD_ARW_PFX, _ar_##x)
#define RAD_ARW_P(x) RAD_ARW_CAT(RAD_ARW_PFX, _##x)
#define RAD_ARW_U(x) RAD_ARW_CAT(RAD_ARW_UPFX, _AR_##x)
#pragma once
// rad_gpu_ar_wide.h: shared transport of the wide (ws>2) all-reduce family. Every wide kernel
// (one-shot exact, two-shot exact, two-shot ti8) publishes in the 2*seq flag space (the two-shots
// add the 2s-1 half-step), advances seq_ctrs[b] once per AR (a two-shot in pieces by its piece
// count, reserving the extra flag values it publishes), and lays scratch out as 2*ws slots of
// one stride (parity x source rank). The parity is the launch's, from the parity counters in
// RAD_ARW_F(seq).h, so seq_ctrs is 2 * RAD_ARW_U(WIDE_MAX_BLOCKS) words. The constants sizing the shared
// flag/seq/scratch set are defined only here so they cannot drift apart.
//
// The 2-rank pair is not here: it has its own flag layout (one word per block, no ws stride), an
// acquire-on-load spin and its own block ceiling.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <stdexcept>
#include <string>

// Constants R4D_AR_* / HALO_AR_* are defined in the backend wrapper header before this include.

// Ascending peer rank throughout; rank[] maps a spin lane to its global source rank. The
// scratch word type is the one per-family difference (int4 exact wire, char ti8 wire).
template <typename S, int NPEERS>
struct RAD_ARW_PEERS_T {
  S* scratch[NPEERS];
  unsigned int* flags[NPEERS];
  int rank[NPEERS];
};

__device__ __forceinline__ void RAD_ARW_F(store_sys_rel)(unsigned int* p, unsigned int v) {
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void RAD_ARW_F(store_sys_rlx)(unsigned int* p, unsigned int v) {
  __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ unsigned int RAD_ARW_F(load_sys_rlx)(const unsigned int* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ float RAD_ARW_F(to_f)(const float& x) { return x; }
__device__ __forceinline__ float RAD_ARW_F(to_f)(const __half& x) { return __half2float(x); }
__device__ __forceinline__ float RAD_ARW_F(to_f)(const __hip_bfloat16& x) { return (float)x; }
__device__ __forceinline__ void RAD_ARW_F(from_f)(float v, float& o) { o = v; }
__device__ __forceinline__ void RAD_ARW_F(from_f)(float v, __half& o) { o = __float2half(v); }
__device__ __forceinline__ void RAD_ARW_F(from_f)(float v, __hip_bfloat16& o) { o = (__hip_bfloat16)v; }

// drain: 0 none, 1 all-thread threadfence_system, 2 single-thread (applied by the publisher
// inside the handshake), 3 s_wait_storecnt 0.
__device__ __forceinline__ void RAD_ARW_F(drain)(int drain) {
  if (drain == 1) __threadfence_system();
#if defined(__GFX12__)
  else if (drain == 3) asm volatile("s_wait_storecnt 0x0" ::: "memory");
#elif defined(__GFX10__) || defined(__GFX11__)
  else if (drain == 3) asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#else
  else if (drain == 3) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
}
// acq: 0 acquire-only fence (global_inv, no writeback half), 1 full threadfence_system,
// 2 none -- fine-grained scratch only.
__device__ __forceinline__ void RAD_ARW_F(acquire)(int acq) {
  if (acq == 1) __threadfence_system();
  else if (acq != 2) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}

// Publish `val` to every peer's flag word [b][rank], then wait until each of this block's own
// words has reached or passed it (peers may be a step ahead; counters only grow). One spin lane
// per source, wrap-safe monotonic compare, never equality. Every rank publishes before it waits,
// so there is no cycle; a handshake that cannot complete traps.
//
// `tl`, when not null, takes two wall-clock stamps: when the whole block has issued and drained
// its stores, and when every peer's flag has been seen. A diagnostic: the eight-rank two-shot
// passes it only for a launch asking for its timeline (RAD_ARW_F(tl_stamp)).
template <int WS, typename S, int NPEERS>
__device__ __forceinline__ void RAD_ARW_F(handshake)(const RAD_ARW_PEERS_T<S, NPEERS>& peers,
                                                 unsigned int* __restrict__ my_flags, int b,
                                                 int rank, unsigned int val, int drain, int acq,
                                                 int pub, long long* tl = nullptr) {
  RAD_ARW_F(drain)(drain);
  __syncthreads();
  const int tid = threadIdx.x;
  if (tl && tid == 0) tl[0] = (long long)wall_clock64();
  if (tid == 0) {
    if (drain == 2) __threadfence_system();
    if (pub) {
      // One system writeback for the whole publish, then relaxed stores. Per-peer release stores
      // would add writebacks that order nothing, since the flags go to different peers.
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
#pragma unroll
      for (int p = 0; p < NPEERS; ++p)
        RAD_ARW_F(store_sys_rlx)(&peers.flags[p][(size_t)b * WS + rank], val);
    } else {
#pragma unroll
      for (int p = 0; p < NPEERS; ++p)
        RAD_ARW_F(store_sys_rel)(&peers.flags[p][(size_t)b * WS + rank], val);
    }
  }
  if (tid < NPEERS) {
    const unsigned int* f = &my_flags[(size_t)b * WS + peers.rank[tid]];
    unsigned long long z = 0;
    while ((int)(RAD_ARW_F(load_sys_rlx)(f) - val) < 0) {
      __builtin_amdgcn_s_sleep(2);
      if (++z > RAD_ARW_U(SPIN_MAX)) __builtin_trap();  // lockstep violation
    }
  }
  __syncthreads();
  if (tl && tid == 0) tl[1] = (long long)wall_clock64();
  RAD_ARW_F(acquire)(acq);
}

// The two halves of RAD_ARW_F(handshake), for a kernel that tells its peers how far it has come before
// it needs to know how far they have (the eight-rank two-shot's split form). Publish: once this
// block's stores have drained, every peer's word [b][rank] takes `val`.
template <int WS, typename S, int NPEERS>
__device__ __forceinline__ void RAD_ARW_F(publish)(const RAD_ARW_PEERS_T<S, NPEERS>& peers, int b,
                                               int rank, unsigned int val, int drain, int pub) {
  RAD_ARW_F(drain)(drain);
  __syncthreads();
  if (threadIdx.x == 0) {
    if (drain == 2) __threadfence_system();
    if (pub) {
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
#pragma unroll
      for (int p = 0; p < NPEERS; ++p)
        RAD_ARW_F(store_sys_rlx)(&peers.flags[p][(size_t)b * WS + rank], val);
    } else {
#pragma unroll
      for (int p = 0; p < NPEERS; ++p)
        RAD_ARW_F(store_sys_rel)(&peers.flags[p][(size_t)b * WS + rank], val);
    }
  }
}

// Await: wait until each of this block's words from every peer has reached `val`, then acquire
// what they published before it. `tl` as RAD_ARW_F(handshake)'s, stamped on entry and on release.
template <int WS, typename S, int NPEERS>
__device__ __forceinline__ void RAD_ARW_F(await)(const RAD_ARW_PEERS_T<S, NPEERS>& peers,
                                             unsigned int* __restrict__ my_flags, int b,
                                             unsigned int val, int acq, long long* tl = nullptr) {
  const int tid = threadIdx.x;
  if (tl && tid == 0) tl[0] = (long long)wall_clock64();
  if (tid < NPEERS) {
    const unsigned int* f = &my_flags[(size_t)b * WS + peers.rank[tid]];
    unsigned long long z = 0;
    while ((int)(RAD_ARW_F(load_sys_rlx)(f) - val) < 0) {
      __builtin_amdgcn_s_sleep(2);
      if (++z > RAD_ARW_U(SPIN_MAX)) __builtin_trap();  // lockstep violation
    }
  }
  __syncthreads();
  if (tl && tid == 0) tl[1] = (long long)wall_clock64();
  RAD_ARW_F(acquire)(acq);
}

// The two-shot timeline (layout in RAD_ARW_F(shards).h), one stamp of the device wall clock.
static_assert(RAD_ARW_U(TL_BLOCKS) == RAD_ARW_U(WIDE_MAX_BLOCKS), "RAD_ARW_F(shards).h restates the ceiling");
__device__ __forceinline__ void RAD_ARW_F(tl_stamp)(long long* tl, int i) {
  if (tl && threadIdx.x == 0) tl[i] = (long long)wall_clock64();
}

// Host side: checks stride and grid against the real allocations. Every scratch, flag and seq
// pointer comes from hipMalloc / hipIpcOpenMemHandle, so the runtime can report its extent; a
// pointer it cannot size is refused.
inline void RAD_ARW_F(check_extent)(long p, long need, const char* prefix, const char* what) {
  hipDeviceptr_t base = nullptr;
  size_t sz = 0;
  hipError_t e = hipMemGetAddressRange(&base, &sz, (hipDeviceptr_t)(uintptr_t)p);
  if (e != hipSuccess)
    throw std::runtime_error(std::string(prefix) + ": " + what +
                             " is not an allocation the runtime can size (" +
                             hipGetErrorString(e) + ")");
  const long avail = (long)(((char*)base + sz) - (char*)(uintptr_t)p);
  if (avail < need)
    throw std::runtime_error(std::string(prefix) + ": " + what + " backs " +
                             std::to_string(avail) + " bytes from the given pointer, needs " +
                             std::to_string(need));
}

#undef RAD_ARW_F
#undef RAD_ARW_P
#undef RAD_ARW_U
