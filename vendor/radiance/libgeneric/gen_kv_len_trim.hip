// gen_kv_len_trim.hip - gen_rad_kv_len_trim: a batch's per-sequence context lengths less `trim`.
//
// The 31B's prefill overlap runs attention per slice of a one-sequence step: slice A's rows are the
// step's first rows, so its attention must see the context ending at its own last row, not the
// step's (rows past it are not yet in the cache, and their positions are counted from the end).
// `trim` is the rows after the slice, a runtime count. A launch sees its op's parameters collapsed
// to the band's upper bound (RadArgs.p), so the count is the extent of operand `tail`, those rows'
// positions, whose values are never read; the ranged parameter only picks the band.
#include "gen_common.h"
#include <cstdint>

namespace {

__global__ __launch_bounds__(64) void kv_len_trim_kernel(const int32_t* __restrict__ in,
                                                         int32_t* __restrict__ out, int n,
                                                         int trim) {
    const int i = (int)blockIdx.x * 64 + (int)threadIdx.x;
    if (i < n) {
        const int v = in[i] - trim;
        out[i] = v > 0 ? v : 0;
    }
}

}  // namespace

extern "C" int gen_rad_kv_len_trim(const RadArgs* a, RadStream stream) {
    const RadTensor* in   = gen_opt(a, 0);
    const RadTensor* tail = gen_opt(a, 1);
    const RadTensor* out  = gen_opt(a, 2);
    if (!in || !tail || !out || !in->data || !out->data) return GEN_NO(RAD_E_INVAL);
    if (in->dtype != RAD_I32 || out->dtype != RAD_I32) return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_numel(in);
    if (n < 1 || n > 0x7fffffffLL || gen_numel(out) < n) return GEN_NO(RAD_E_SHAPE);
    const long long trim = tail->rank ? gen_numel(tail) : 0;
    if (trim < 0 || trim > 0x7fffffffLL) return GEN_NO(RAD_E_SHAPE);
    const unsigned grid = (unsigned)((n + 63) / 64);
    return GEN_EMIT(stream, kv_len_trim_kernel, dim3(grid), dim3(64), 0, (const int32_t*)in->data,
                    (int32_t*)out->data, (int)n, (int)trim);
}
