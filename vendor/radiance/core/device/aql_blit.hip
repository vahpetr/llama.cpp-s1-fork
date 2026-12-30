/* aql_blit.hip -- copy and fill kernels behind rad_memcpy_async, rad_memcpy_2d_async and
 * rad_memset_async on the AQL backend.
 *
 * A copy is a kernel on the stream's own queue, like HIP's blit path. The DMA engine would be a
 * second queue to order against with signals, and its latency exceeds a small copy's run time.
 * Every address is GPU-reachable (device, peer or pinned host memory); the caller stages
 * pageable host memory.
 *
 * The launchers go through hipLaunchKernel, which the backend intercepts, so these kernels are
 * dispatched like any kernel library's.
 */
#include <hip/hip_runtime.h>

#include <cstdint>

#include "aql.h"
#include "chain_kernel.h"
#include "cvt.h"
#include "device.h"

namespace {

constexpr int kThreads = 256;
constexpr uint64_t kMaxBlocks = 2048;

typedef unsigned u32x4 __attribute__((ext_vector_type(4)));

/* Four loads in flight per thread before the first store: a copy from pinned host memory is
 * link-latency bound, and one outstanding load per thread leaves most of the link idle. */
__global__ __launch_bounds__(kThreads) void aql_copy16(const u32x4* __restrict__ src,
                                                       u32x4* __restrict__ dst, uint64_t n) {
    const uint64_t stride = (uint64_t)gridDim.x * kThreads;
    uint64_t i = (uint64_t)blockIdx.x * kThreads + threadIdx.x;
    for (; i + 3 * stride < n; i += 4 * stride) {
        const u32x4 a = src[i], b = src[i + stride], c = src[i + 2 * stride], d = src[i + 3 * stride];
        dst[i] = a; dst[i + stride] = b; dst[i + 2 * stride] = c; dst[i + 3 * stride] = d;
    }
    for (; i < n; i += stride) dst[i] = src[i];
}

/* aql_copy16 as a chained form (chain_kernel.h), launched where launches chain: a card-side copy
 * between two kernels of a pass (a routed layer's counts into the core's row) then costs no
 * barrier on either side. */
__global__ __launch_bounds__(kThreads) void r4dchain_copy16(const u32x4* __restrict__ src,
                                                            u32x4* __restrict__ dst, uint64_t n) {
    rad_chain_wait_vec();
    const uint64_t stride = (uint64_t)gridDim.x * kThreads;
    uint64_t i = (uint64_t)blockIdx.x * kThreads + threadIdx.x;
    for (; i + 3 * stride < n; i += 4 * stride) {
        const u32x4 a = src[i], b = src[i + stride], c = src[i + 2 * stride], d = src[i + 3 * stride];
        dst[i] = a; dst[i + stride] = b; dst[i + 2 * stride] = c; dst[i + 3 * stride] = d;
    }
    for (; i < n; i += stride) dst[i] = src[i];
    rad_chain_done();
}

/* A copy across the link (pinned host memory) is one workgroup of four waves.
 *
 * The link delivers ~29 GB/s regardless of grid size, so the copy should hold as few waves as
 * possible: every wave it holds is denied to compute kernels for the copy's duration (a wide link
 * copy beside each layer slows a staged prefill by ~15%). Link bandwidth by grid, one card,
 * 89 MB from pinned host memory:
 *
 *     16 x 256 threads, 4 loads in flight    28.9 GB/s
 *      1 x 256 threads, 16 in flight         28.9
 *      1 x 128 threads, 16 in flight         28.9           <- this
 *      1 x  64 threads, 16 in flight         16.8
 *      1 x  64 threads,  8 in flight         10.4
 *
 * 32 KiB in flight is several times the link's bandwidth-delay product; fewer threads leave the
 * link idle and 32 loads per thread spill. Non-temporal loads and stores make no difference.
 *
 * The last round clamps its load indices instead of guarding them, so all its loads are in flight
 * at once; a guarded load waits for the one before it. */
constexpr int kLinkThreads = 128, kLinkDepth = 16;
constexpr uint64_t kLinkByteBlocks = 16;

__global__ __launch_bounds__(kLinkThreads) void aql_copy_link(const u32x4* __restrict__ src,
                                                              u32x4* __restrict__ dst, uint64_t n) {
    uint64_t i = threadIdx.x;
    for (; i + (uint64_t)(kLinkDepth - 1) * kLinkThreads < n; i += (uint64_t)kLinkDepth * kLinkThreads) {
        u32x4 v[kLinkDepth];
#pragma unroll
        for (int k = 0; k < kLinkDepth; ++k) v[k] = src[i + (uint64_t)k * kLinkThreads];
#pragma unroll
        for (int k = 0; k < kLinkDepth; ++k) dst[i + (uint64_t)k * kLinkThreads] = v[k];
    }
    if (i >= n) return;
    u32x4 v[kLinkDepth];
#pragma unroll
    for (int k = 0; k < kLinkDepth; ++k) {
        const uint64_t j = i + (uint64_t)k * kLinkThreads;
        v[k] = src[j < n ? j : n - 1];
    }
#pragma unroll
    for (int k = 0; k < kLinkDepth; ++k) {
        const uint64_t j = i + (uint64_t)k * kLinkThreads;
        if (j < n) dst[j] = v[k];
    }
}

__global__ __launch_bounds__(kThreads) void aql_copy1(const unsigned char* __restrict__ src,
                                                      unsigned char* __restrict__ dst, uint64_t n) {
    const uint64_t stride = (uint64_t)gridDim.x * kThreads;
    for (uint64_t i = (uint64_t)blockIdx.x * kThreads + threadIdx.x; i < n; i += stride)
        dst[i] = src[i];
}

__global__ __launch_bounds__(kThreads) void aql_copy2d16(const u32x4* __restrict__ src,
                                                         u32x4* __restrict__ dst, uint64_t spitch16,
                                                         uint64_t dpitch16, uint64_t w16,
                                                         uint64_t height, unsigned gx, unsigned gy) {
    const uint64_t bx = blockIdx.x % gx, by = blockIdx.x / gx;
    const uint64_t cstride = (uint64_t)gx * kThreads;
    for (uint64_t r = by; r < height; r += gy) {
        const u32x4* s = src + r * spitch16;
        u32x4* d = dst + r * dpitch16;
        for (uint64_t c = bx * kThreads + threadIdx.x; c < w16; c += cstride)
            d[c] = s[c];
    }
}

__global__ __launch_bounds__(kThreads) void r4dchain_copy2d16(const u32x4* __restrict__ src,
                                                              u32x4* __restrict__ dst,
                                                              uint64_t spitch16, uint64_t dpitch16,
                                                              uint64_t w16, uint64_t height,
                                                              unsigned gx, unsigned gy) {
    rad_chain_wait_vec();
    const uint64_t bx = blockIdx.x % gx, by = blockIdx.x / gx;
    const uint64_t cstride = (uint64_t)gx * kThreads;
    for (uint64_t r = by; r < height; r += gy) {
        const u32x4* s = src + r * spitch16;
        u32x4* d = dst + r * dpitch16;
        for (uint64_t c = bx * kThreads + threadIdx.x; c < w16; c += cstride)
            d[c] = s[c];
    }
    rad_chain_done();
}

__global__ __launch_bounds__(kThreads) void aql_copy2d1(const unsigned char* __restrict__ src,
                                                        unsigned char* __restrict__ dst,
                                                        uint64_t spitch, uint64_t dpitch,
                                                        uint64_t width, uint64_t height,
                                                        unsigned gx, unsigned gy) {
    const uint64_t bx = blockIdx.x % gx, by = blockIdx.x / gx;
    const uint64_t cstride = (uint64_t)gx * kThreads;
    for (uint64_t r = by; r < height; r += gy) {
        const unsigned char* s = src + r * spitch;
        unsigned char* d = dst + r * dpitch;
        for (uint64_t c = bx * kThreads + threadIdx.x; c < width; c += cstride)
            d[c] = s[c];
    }
}

/* Ranged copy: the first `prefix_blocks` workgroups copy the prefix as aql_copy16 does, and each
 * later workgroup copies one range. Ranges are only 4-byte aligned, so they move in words, 16 per
 * thread per round, with all loads issued before the first store (each is a read across the
 * link). Loads past the range end clamp to its last word instead of branching, since a guarded
 * load waits for the one before it. */
constexpr int kRangeWords = 16;

__global__ __launch_bounds__(kThreads) void aql_copy_ranges(const u32x4* __restrict__ src16,
                                                            u32x4* __restrict__ dst16, uint64_t n16,
                                                            unsigned prefix_blocks,
                                                            const RadCopyRange* __restrict__ r) {
    if (blockIdx.x < prefix_blocks) {
        const uint64_t stride = (uint64_t)prefix_blocks * kThreads;
        uint64_t i = (uint64_t)blockIdx.x * kThreads + threadIdx.x;
        for (; i + 3 * stride < n16; i += 4 * stride) {
            const u32x4 a = src16[i], b = src16[i + stride], c = src16[i + 2 * stride],
                        d = src16[i + 3 * stride];
            dst16[i] = a; dst16[i + stride] = b; dst16[i + 2 * stride] = c; dst16[i + 3 * stride] = d;
        }
        for (; i < n16; i += stride) dst16[i] = src16[i];
        return;
    }
    const RadCopyRange g = r[blockIdx.x - prefix_blocks];
    const unsigned* s4 = (const unsigned*)((const char*)src16 + g.src);
    unsigned* d4 = (unsigned*)((char*)dst16 + g.dst);
    const int64_t n = g.bytes / 4;
    for (int64_t base = 0; base < n; base += (int64_t)kThreads * kRangeWords) {
        unsigned v[kRangeWords];
#pragma unroll
        for (int k = 0; k < kRangeWords; ++k) {
            const int64_t w = base + (int64_t)k * kThreads + threadIdx.x;
            v[k] = s4[w < n ? w : n - 1];
        }
#pragma unroll
        for (int k = 0; k < kRangeWords; ++k) {
            const int64_t w = base + (int64_t)k * kThreads + threadIdx.x;
            if (w < n) d4[w] = v[k];
        }
    }
}

__global__ __launch_bounds__(kThreads) void aql_fill16(u32x4* __restrict__ dst, unsigned v,
                                                       uint64_t n) {
    const uint64_t stride = (uint64_t)gridDim.x * kThreads;
    const u32x4 w = { v, v, v, v };
    for (uint64_t i = (uint64_t)blockIdx.x * kThreads + threadIdx.x; i < n; i += stride) dst[i] = w;
}

__global__ __launch_bounds__(kThreads) void r4dchain_fill16(u32x4* __restrict__ dst, unsigned v,
                                                            uint64_t n) {
    rad_chain_wait_vec();
    const uint64_t stride = (uint64_t)gridDim.x * kThreads;
    const u32x4 w = { v, v, v, v };
    for (uint64_t i = (uint64_t)blockIdx.x * kThreads + threadIdx.x; i < n; i += stride) dst[i] = w;
    rad_chain_done();
}

__global__ __launch_bounds__(kThreads) void aql_fill1(unsigned char* __restrict__ dst,
                                                      unsigned char v, uint64_t n) {
    const uint64_t stride = (uint64_t)gridDim.x * kThreads;
    for (uint64_t i = (uint64_t)blockIdx.x * kThreads + threadIdx.x; i < n; i += stride) dst[i] = v;
}

/* Converting pitched copy (rad_memcpy_2d_cvt_async): f32 to bf16 or f16 and back, through cvt.h so
 * the host backend rounds the same. `F16` picks f16 for the narrow side, bf16 otherwise.
 *
 * The vector form converts 8 elements a thread a round: 32 bytes on the f32 side, 16 on the narrow
 * side, so every access is a 16-byte one. It needs both bases and both pitches 16-byte aligned and
 * a row a multiple of 8 elements; anything else takes the element form. Pitches are in 16-byte
 * units for the vector form and in bytes for the element form. */
template <bool F16>
__device__ inline unsigned cvt_narrow(unsigned f32_bits) {
    const float f = rad_cvt::real(f32_bits);
    return F16 ? rad_cvt::f32_to_f16_sat(f) : rad_cvt::f32_to_bf16(f);
}
template <bool F16>
__device__ inline unsigned cvt_widen(unsigned h) {
    const uint16_t x = (uint16_t)h;
    return rad_cvt::bits(F16 ? rad_cvt::f16_to_f32(x) : rad_cvt::bf16_to_f32(x));
}

template <bool F16>
__global__ __launch_bounds__(kThreads) void aql_narrow2d8(const u32x4* __restrict__ src,
                                                          u32x4* __restrict__ dst,
                                                          uint64_t spitch16, uint64_t dpitch16,
                                                          uint64_t n8, uint64_t height,
                                                          unsigned gx, unsigned gy) {
    const uint64_t bx = blockIdx.x % gx, by = blockIdx.x / gx;
    const uint64_t cstride = (uint64_t)gx * kThreads;
    for (uint64_t r = by; r < height; r += gy) {
        const u32x4* s = src + r * spitch16;
        u32x4* d = dst + r * dpitch16;
        for (uint64_t c = bx * kThreads + threadIdx.x; c < n8; c += cstride) {
            const u32x4 a = s[2 * c], b = s[2 * c + 1];
            u32x4 o;
            o.x = cvt_narrow<F16>(a.x) | cvt_narrow<F16>(a.y) << 16;
            o.y = cvt_narrow<F16>(a.z) | cvt_narrow<F16>(a.w) << 16;
            o.z = cvt_narrow<F16>(b.x) | cvt_narrow<F16>(b.y) << 16;
            o.w = cvt_narrow<F16>(b.z) | cvt_narrow<F16>(b.w) << 16;
            d[c] = o;
        }
    }
}

template <bool F16>
__global__ __launch_bounds__(kThreads) void aql_widen2d8(const u32x4* __restrict__ src,
                                                         u32x4* __restrict__ dst, uint64_t spitch16,
                                                         uint64_t dpitch16, uint64_t n8,
                                                         uint64_t height, unsigned gx,
                                                         unsigned gy) {
    const uint64_t bx = blockIdx.x % gx, by = blockIdx.x / gx;
    const uint64_t cstride = (uint64_t)gx * kThreads;
    for (uint64_t r = by; r < height; r += gy) {
        const u32x4* s = src + r * spitch16;
        u32x4* d = dst + r * dpitch16;
        for (uint64_t c = bx * kThreads + threadIdx.x; c < n8; c += cstride) {
            const u32x4 v = s[c];
            u32x4 a, b;
            a.x = cvt_widen<F16>(v.x & 0xffffu); a.y = cvt_widen<F16>(v.x >> 16);
            a.z = cvt_widen<F16>(v.y & 0xffffu); a.w = cvt_widen<F16>(v.y >> 16);
            b.x = cvt_widen<F16>(v.z & 0xffffu); b.y = cvt_widen<F16>(v.z >> 16);
            b.z = cvt_widen<F16>(v.w & 0xffffu); b.w = cvt_widen<F16>(v.w >> 16);
            d[2 * c] = a;
            d[2 * c + 1] = b;
        }
    }
}

template <bool NARROW, bool F16>
__global__ __launch_bounds__(kThreads) void aql_cvt2d1(const unsigned char* __restrict__ src,
                                                       unsigned char* __restrict__ dst,
                                                       uint64_t spitch, uint64_t dpitch, uint64_t n,
                                                       uint64_t height, unsigned gx, unsigned gy) {
    const uint64_t bx = blockIdx.x % gx, by = blockIdx.x / gx;
    const uint64_t cstride = (uint64_t)gx * kThreads;
    for (uint64_t r = by; r < height; r += gy) {
        const unsigned char* s = src + r * spitch;
        unsigned char* d = dst + r * dpitch;
        for (uint64_t c = bx * kThreads + threadIdx.x; c < n; c += cstride) {
            if (NARROW) ((uint16_t*)d)[c] = (uint16_t)cvt_narrow<F16>(((const unsigned*)s)[c]);
            else        ((unsigned*)d)[c] = cvt_widen<F16>(((const uint16_t*)s)[c]);
        }
    }
}

inline unsigned blocks_for(uint64_t n, uint64_t per_block, uint64_t cap = kMaxBlocks) {
    uint64_t b = (n + per_block - 1) / per_block;
    if (b < 1) b = 1;
    if (b > cap) b = cap;
    return (unsigned)b;
}

inline bool aligned16(uint64_t v) { return (v & 15u) == 0; }

inline int launched() { return hipGetLastError() == hipSuccess ? 0 : -1; }

}  // namespace

extern "C" int rad_aql_blit_copy(void* dst, const void* src, uint64_t bytes, void* stream,
                                 bool link) {
    if (bytes == 0) return 0;
    const hipStream_t s = (hipStream_t)stream;
    if (aligned16((uint64_t)(uintptr_t)dst | (uint64_t)(uintptr_t)src | bytes)) {
        const uint64_t n = bytes / 16;
        if (link)
            hipLaunchKernelGGL(aql_copy_link, dim3(1), dim3(kLinkThreads), 0, s,
                               (const u32x4*)src, (u32x4*)dst, n);
        else if (rad_dev_chain_enabled())
            hipLaunchKernelGGL(r4dchain_copy16, dim3(blocks_for(n, 4 * kThreads)), dim3(kThreads),
                               0, s, (const u32x4*)src, (u32x4*)dst, n);
        else
            hipLaunchKernelGGL(aql_copy16, dim3(blocks_for(n, 4 * kThreads)), dim3(kThreads), 0,
                               s, (const u32x4*)src, (u32x4*)dst, n);
    } else {
        /* Unaligned: byte copies have one byte per thread in flight, so across the link they
         * use 16 workgroups instead of the aligned path's one. */
        const uint64_t cap = link ? kLinkByteBlocks : kMaxBlocks;
        hipLaunchKernelGGL(aql_copy1, dim3(blocks_for(bytes, 4 * kThreads, cap)), dim3(kThreads),
                           0, s, (const unsigned char*)src, (unsigned char*)dst, bytes);
    }
    return launched();
}

extern "C" int rad_aql_blit_copy2d(void* dst, uint64_t dpitch, const void* src, uint64_t spitch,
                                   uint64_t width, uint64_t height, void* stream) {
    if (width == 0 || height == 0) return 0;
    const hipStream_t s = (hipStream_t)stream;
    const unsigned by = (unsigned)(height < 65535 ? height : 65535);
    if (aligned16((uint64_t)(uintptr_t)dst | (uint64_t)(uintptr_t)src | dpitch | spitch | width)) {
        const uint64_t w16 = width / 16;
        const unsigned gx = blocks_for(w16, kThreads);
        const uint64_t total = (uint64_t)gx * by;
        if (rad_dev_chain_enabled() && height <= 64 && total <= 256)
            hipLaunchKernelGGL(r4dchain_copy2d16, dim3((unsigned)total), dim3(kThreads), 0, s,
                               (const u32x4*)src, (u32x4*)dst, spitch / 16, dpitch / 16, w16,
                               height, gx, by);
        else
            hipLaunchKernelGGL(aql_copy2d16, dim3((unsigned)total), dim3(kThreads), 0, s,
                               (const u32x4*)src, (u32x4*)dst, spitch / 16, dpitch / 16, w16,
                               height, gx, by);
    } else {
        const unsigned gx = blocks_for(width, kThreads);
        hipLaunchKernelGGL(aql_copy2d1, dim3(gx * by), dim3(kThreads), 0, s,
                           (const unsigned char*)src, (unsigned char*)dst, spitch, dpitch, width,
                           height, gx, by);
    }
    return launched();
}

namespace {
template <bool NARROW, bool F16>
void launch_cvt2d(void* dst, uint64_t dpitch, const void* src, uint64_t spitch, uint64_t n,
                  uint64_t height, hipStream_t s) {
    const unsigned by = (unsigned)(height < 65535 ? height : 65535);
    if (n % 8 == 0 &&
        aligned16((uint64_t)(uintptr_t)dst | (uint64_t)(uintptr_t)src | dpitch | spitch)) {
        const uint64_t n8 = n / 8;
        const unsigned gx = blocks_for(n8, kThreads);
        const dim3 grid(gx * by);
        if (NARROW)
            hipLaunchKernelGGL(aql_narrow2d8<F16>, grid, dim3(kThreads), 0, s, (const u32x4*)src,
                               (u32x4*)dst, spitch / 16, dpitch / 16, n8, height, gx, by);
        else
            hipLaunchKernelGGL(aql_widen2d8<F16>, grid, dim3(kThreads), 0, s, (const u32x4*)src,
                               (u32x4*)dst, spitch / 16, dpitch / 16, n8, height, gx, by);
    } else {
        const unsigned gx = blocks_for(n, kThreads);
        hipLaunchKernelGGL((aql_cvt2d1<NARROW, F16>), dim3(gx * by), dim3(kThreads), 0, s,
                           (const unsigned char*)src, (unsigned char*)dst, spitch, dpitch, n,
                           height, gx, by);
    }
}
}  // namespace

/* The pair was checked by the caller (rad_cvt::pair_ok), and the element form needs each side's
 * base and pitch aligned to its own element. */
extern "C" int rad_aql_blit_cvt2d(void* dst, uint64_t dpitch, int dst_dtype, const void* src,
                                  uint64_t spitch, int src_dtype, uint64_t n, uint64_t height,
                                  void* stream) {
    if (n == 0 || height == 0) return 0;
    const hipStream_t s = (hipStream_t)stream;
    const bool narrow = src_dtype == RAD_F32;
    const bool f16 = (narrow ? dst_dtype : src_dtype) == RAD_F16;
    if (narrow && f16)       launch_cvt2d<true, true>(dst, dpitch, src, spitch, n, height, s);
    else if (narrow)         launch_cvt2d<true, false>(dst, dpitch, src, spitch, n, height, s);
    else if (f16)            launch_cvt2d<false, true>(dst, dpitch, src, spitch, n, height, s);
    else                     launch_cvt2d<false, false>(dst, dpitch, src, spitch, n, height, s);
    return launched();
}

extern "C" int rad_aql_blit_ranges(void* dst, const void* src, uint64_t prefix,
                                   const RadCopyRange* ranges, int n, void* stream) {
    const uint64_t n16 = prefix / 16;
    const unsigned pb = n16 ? blocks_for(n16, 4 * kThreads) : 0;
    if (pb == 0 && n == 0) return 0;
    hipLaunchKernelGGL(aql_copy_ranges, dim3(pb + (unsigned)n), dim3(kThreads), 0,
                       (hipStream_t)stream, (const u32x4*)src, (u32x4*)dst, n16, pb, ranges);
    return launched();
}

/* aql::chain_probe's pair (aql.h). The reader's load has one address for the whole wave and
 * nothing in the kernel writes there, so the compiler makes it a scalar load: served from the
 * scalar data cache, which the wait must have emptied (chain_kernel.h) for the kernel to see the
 * store in front of it. */
namespace {
__global__ __launch_bounds__(64) void r4dchain_probe_store(unsigned* __restrict__ x, unsigned v) {
    rad_chain_wait();
    x[threadIdx.x] = v;
    rad_chain_done();
}
__global__ __launch_bounds__(32) void r4dchain_probe_load(const unsigned* __restrict__ x,
                                                          unsigned* __restrict__ seen) {
    rad_chain_wait();
    const unsigned v = x[0];
    if (threadIdx.x == 0) seen[blockIdx.x] = v;
    rad_chain_done();
}
/* aql::chain_marks's kernel: where it stores comes from its arguments alone. */
__global__ __launch_bounds__(32) void r4dchain_probe_mark(unsigned* __restrict__ seen, unsigned v) {
    rad_chain_wait();
    if (threadIdx.x == 0) seen[v - 1u] = v;
    rad_chain_done();
}

/* aql::chain_asks's kernel: a card-side copy like r4dchain_copy16 that says whether there was a
 * chain record in its argument slot when it started. A block that found none counts nothing in
 * rad_chain_done, so it counts by the address in its arguments instead and the launches behind
 * it do not wait for it for good. */
__global__ __launch_bounds__(kThreads) void r4dchain_probe_ask(const u32x4* __restrict__ src,
                                                               u32x4* __restrict__ dst, uint64_t n,
                                                               unsigned* __restrict__ seen, unsigned v,
                                                               unsigned long long* __restrict__ ctr) {
    const bool found = rad_chain_rec() != nullptr;
    rad_chain_wait();
    const uint64_t stride = (uint64_t)gridDim.x * kThreads;
    for (uint64_t i = (uint64_t)blockIdx.x * kThreads + threadIdx.x; i < n; i += stride) dst[i] = src[i];
    if (threadIdx.x == 0)
        __hip_atomic_fetch_or(&seen[v - 1u], found ? v : (v | 0x80000000u), __ATOMIC_RELAXED,
                              __HIP_MEMORY_SCOPE_AGENT);
    rad_chain_done();
    if (!found && threadIdx.x == 0)
        __hip_atomic_fetch_add(ctr, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
}  // namespace

extern "C" int rad_aql_probe_ask(const void* src, void* dst, uint64_t bytes, unsigned* seen, unsigned v,
                                 unsigned long long* ctr, void* stream) {
    const uint64_t n = bytes / 16;
    hipLaunchKernelGGL(r4dchain_probe_ask, dim3(blocks_for(n, 4 * kThreads)), dim3(kThreads), 0,
                       (hipStream_t)stream, (const u32x4*)src, (u32x4*)dst, n, seen, v, ctr);
    return launched();
}

extern "C" int rad_aql_probe_mark(unsigned* seen, unsigned v, void* stream) {
    hipLaunchKernelGGL(r4dchain_probe_mark, dim3(1), dim3(32), 0, (hipStream_t)stream, seen, v);
    return launched();
}

extern "C" int rad_aql_probe_store(unsigned* x, unsigned v, void* stream) {
    hipLaunchKernelGGL(r4dchain_probe_store, dim3(1), dim3(64), 0, (hipStream_t)stream, x, v);
    return launched();
}

extern "C" int rad_aql_probe_load(const unsigned* x, unsigned* seen, unsigned blocks, void* stream) {
    if (blocks == 0) return 0;
    hipLaunchKernelGGL(r4dchain_probe_load, dim3(blocks), dim3(32), 0, (hipStream_t)stream, x, seen);
    return launched();
}

extern "C" int rad_aql_blit_fill(void* dst, int value, uint64_t bytes, void* stream) {
    if (bytes == 0) return 0;
    const hipStream_t s = (hipStream_t)stream;
    const unsigned char b = (unsigned char)value;
    if (aligned16((uint64_t)(uintptr_t)dst | bytes)) {
        const unsigned v = 0x01010101u * b;
        const uint64_t n = bytes / 16;
        if (rad_dev_chain_enabled())
            hipLaunchKernelGGL(r4dchain_fill16, dim3(blocks_for(n, 4 * kThreads)), dim3(kThreads), 0, s,
                               (u32x4*)dst, v, n);
        else
            hipLaunchKernelGGL(aql_fill16, dim3(blocks_for(n, 4 * kThreads)), dim3(kThreads), 0, s,
                               (u32x4*)dst, v, n);
    } else {
        hipLaunchKernelGGL(aql_fill1, dim3(blocks_for(bytes, 4 * kThreads)), dim3(kThreads), 0, s,
                           (unsigned char*)dst, b, bytes);
    }
    return launched();
}
