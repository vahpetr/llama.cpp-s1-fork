// R4D -- index utilities used by Hy4Flash (extracted from r4d_audio.hip): iota and sub_i32.
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"

namespace {

constexpr int kT = 256;

static inline bool is_i32(const RadTensor* t) { return t && t->dtype == RAD_I32; }
static inline unsigned blocks_for(long long n) { return (unsigned)((n + kT - 1) / kT); }
static inline int st_of(hipError_t e) { return e == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE); }

template <class CH>
__global__ __launch_bounds__(kT) void iota_kernel(int* __restrict__ y, int n, int start, int step,
                                                  int period) {
    if (CH::on) r4d_chain_wait();
    const int i = blockIdx.x * kT + threadIdx.x;
    if (i < n) y[i] = start + (period > 0 ? i % period : i) * step;
    if (CH::on) r4d_chain_done();
}

__global__ __launch_bounds__(kT) void sub_i32_kernel(const int* __restrict__ x,
                                                     const int* __restrict__ s, int* __restrict__ y,
                                                     int n) {
    const int j = blockIdx.x * kT + threadIdx.x;
    if (j < n) y[j] = x[j] - s[0];
}

}  // namespace

extern "C" int r4d_rad_iota(const RadArgs* a, RadStream s) {
    const RadTensor* y = r4d_opt(a, 0);
    if (!y) return R4D_NO(RAD_E_INVAL);
    if (!is_i32(y)) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(y)) return R4D_NO(RAD_E_STRIDE);
    const long long n = r4d_numel(y), period = r4d_geti_or(a, "period", 0);
    const long long start = r4d_geti_or(a, "start", 0), step = r4d_geti_or(a, "step", 1);
    if (n <= 0 || period < 0 || !r4d_i32_ok(n) || !r4d_i32_ok(start) ||
        !r4d_i32_ok(step) || !r4d_i32_ok(period))
        return R4D_NO(RAD_E_SHAPE);
    const bool ch = r4d_geti_or(a, "chain", 0) != 0 && n <= 4096;   /* decode heights */
    hipLaunchKernelGGL(ch ? iota_kernel<r4dchain> : iota_kernel<R4dUnchained>, dim3(blocks_for(n)),
                       dim3(kT), 0, (hipStream_t)s, (int*)y->data,
                       (int)n, (int)start, (int)step, (int)period);
    return st_of(hipGetLastError());
}

extern "C" int r4d_rad_sub_i32(const RadArgs* a, RadStream s) {
    const RadTensor *x = r4d_opt(a, 0), *sc = r4d_opt(a, 1), *y = r4d_opt(a, 2);
    if (!x || !sc || !y) return R4D_NO(RAD_E_INVAL);
    if (!is_i32(x) || !is_i32(sc) || !is_i32(y)) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(x) || !r4d_contig(y)) return R4D_NO(RAD_E_STRIDE);
    const long long n = r4d_numel(y);
    if (n <= 0 || r4d_numel(x) < n || r4d_numel(sc) < 1 || !r4d_i32_ok(n))
        return R4D_NO(RAD_E_SHAPE);
    hipLaunchKernelGGL(sub_i32_kernel, dim3(blocks_for(n)), dim3(kT), 0, (hipStream_t)s,
                       (const int*)x->data, (const int*)sc->data, (int*)y->data, (int)n);
    return st_of(hipGetLastError());
}
