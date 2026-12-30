// [TAG_RAD1_GPU] DIAG 0615. Single-device, single-stream offline tests.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace radgpu {

inline void check(hipError_t code) {
    if (code != hipSuccess) {
        throw std::runtime_error(std::string("HIP: ") + hipGetErrorString(code));
    }
}

// Each caller budgets its complete working set before constructing the
// runtime. Enforce that bound again at every allocation. Counters exclude
// the driver's own allocations and count only explicit data transfers.
struct runtime {
    const size_t limit;
    size_t allocated = 0, h2d = 0, d2h = 0;
    hipStream_t stream = nullptr;

    explicit runtime(size_t limit_bytes) : limit(limit_bytes) {
        int id = 0;
        hipDeviceProp_t prop{};
        check(hipGetDevice(&id));
        check(hipGetDeviceProperties(&prop,id));
        const std::string arch(prop.gcnArchName);
        if (arch.substr(0,arch.find(':')) != "gfx1151" || prop.warpSize != 32) {
            throw std::runtime_error("expected gfx1151 wave32");
        }
        check(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    }

    runtime(const runtime &) = delete;
    runtime & operator=(const runtime &) = delete;

    ~runtime() {
        (void) hipStreamSynchronize(stream);
        for (auto * p : blocks) {
            (void) hipFree(p);
        }
        (void) hipStreamDestroy(stream);
    }

    void * alloc(size_t n) {
        if (!n || n > limit-allocated) {
            throw std::runtime_error("HIP test allocation exceeds budget");
        }
        blocks.push_back(nullptr);
        check(hipMalloc(&blocks.back(),n));
        allocated += n;
        return blocks.back();
    }

    void upload(void * dst, const void * src, size_t n) {
        check(hipMemcpyAsync(dst,src,n,hipMemcpyHostToDevice,stream));
        check(hipStreamSynchronize(stream));
        h2d += n;
    }

    void download(void * dst, const void * src, size_t n) {
        check(hipMemcpyAsync(dst,src,n,hipMemcpyDeviceToHost,stream));
        check(hipStreamSynchronize(stream));
        d2h += n;
    }

private:
    std::vector<void *> blocks;
};

// Untied affine I8 output, packed [N/32,K,32] with [N/32,K/128,32]
// scale planes. One lane per logit keeps the CPU's ordered float sum.
static __global__ void head32(const int8_t * w, const float * s, const float * x, float * y, int n, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) {
        return;
    }
    const int lane = row%32;
    w += size_t(row-lane)*k + lane;
    s += size_t(row-lane)*(k/128) + lane;
    float sum = 0;
    for (int b = 0; b < k/128; ++b) {
        const float scale = s[b*32];
#pragma unroll 8
        for (int j = b*128; j < (b+1)*128; ++j) {
            sum += x[j]*(float(w[j*32])*scale);
        }
    }
    y[row] = sum;
}

inline void launch_head(const int8_t * w, const float * s, const float * x, float * y,
                        int n, int k, hipStream_t stream) {
    if (n <= 0 || n%32 || k <= 0 || k%128) {
        throw std::invalid_argument("invalid affine I8 head shape");
    }
    head32<<<(n+127)/128,128,0,stream>>>(w,s,x,y,n,k);
    check(hipGetLastError());
}

} // namespace radgpu
