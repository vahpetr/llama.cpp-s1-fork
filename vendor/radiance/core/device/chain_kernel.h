/* chain_kernel.h -- the chained form's wait and completion for the core's own kernels
 * (RadKernelChainFn, abi/rad_abi.h).
 *
 * The backend gives a kernel named r4dchain* a record at RAD_CHAIN_KARG_OFF and drops its barrier
 * bit behind another chained kernel. Before the first read one lane waits for the queue's counter
 * to reach the record's target; after the last write the block releases and adds 1. A record that
 * does not check out means: run plain. Every block must reach rad_chain_done exactly once.
 */
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

#include "rad_abi.h"

struct RadChainRec {
    unsigned long long  magic, target;
    unsigned long long* ctr;
    unsigned long long  check;
};

__device__ __forceinline__ const RadChainRec* rad_chain_rec() {
    const RadChainRec* r = (const RadChainRec*)((const char*)__builtin_amdgcn_kernarg_segment_ptr() +
                                                RAD_CHAIN_KARG_OFF);
    const unsigned long long magic = r->magic, target = r->target, check = r->check;
    if (magic != RAD_CHAIN_MAGIC ||
        check != (magic ^ target ^ (unsigned long long)(uintptr_t)r->ctr ^ RAD_CHAIN_CHECK))
        return nullptr;
    return r;
}

__device__ __forceinline__ void rad_chain_wait_vec() {
    const RadChainRec* r = rad_chain_rec();
    if (!r) return;
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0)
        while (__hip_atomic_load(r->ctr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < r->target)
            __builtin_amdgcn_s_sleep(1);
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

__device__ __forceinline__ void rad_chain_wait() {
    const RadChainRec* r = rad_chain_rec();
    if (!r) return;
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0)
        while (__hip_atomic_load(r->ctr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < r->target)
            __builtin_amdgcn_s_sleep(1);
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    /* The fence empties the vector caches. A load every lane shares may be a scalar one, and the
     * scalar data cache still holds what a launch read from the address before the launch in front
     * of this one wrote it: only the packet processor's acquire empties that cache, and it runs
     * when the kernel is launched, before the launch in front has written.
     *
     * On gfx10 and gfx11 a scalar miss goes on to the GL1, and the fence empties the GL1 with
     * buffer_gl1_inv, an instruction of the vector memory path. A scalar load right behind it
     * still found the line a launch earlier had left there: on an RX 7900 XT, in a copy of
     * tests/device_test.cpp's chained probe, up to 1.6% of the readers in a run saw the previous
     * launch's value. s_gl1_inv empties the GL1 from the scalar path, ahead of the scalar cache,
     * and no reader saw a stale value with it.
     *
     * The compiler does not track inline-asm s_dcache_inv as an SMEM op and inserts no wait before
     * later scalar loads, so wait explicitly for the invalidation to complete. */
#if defined(__GFX12__)
    asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
#elif defined(__GFX10__) || defined(__GFX11__)
    asm volatile("s_gl1_inv\n\ts_dcache_inv\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
#else
    asm volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
#endif
}

__device__ __forceinline__ void rad_chain_done() {
    const RadChainRec* r = rad_chain_rec();
    if (!r) return;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0)
        __hip_atomic_fetch_add(r->ctr, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
