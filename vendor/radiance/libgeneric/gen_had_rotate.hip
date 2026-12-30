// gen_had_rotate.hip -- had_rotate (docs/OPS.md): each row's `block`-wide groups by the orthonormal
// Walsh-Hadamard transform, the signs before it, or with `inverse` after it. The input of a linear
// stored in prism-ml's Walsh-Hadamard basis (Ternary Bonsai), and a row looked up from
// a table stored so.
//
// libref's ref_had_rotate bit for bit: the bf16 input widened, times its sign (exact), the
// butterflies at ascending strides in f32 (gen_fwht.h, the pairing of libref's fwht and libr4d's
// r4d_fwht_wave), one multiply by the f32 1/sqrt(block) the host computes as libref does, the sign
// (inverse), and one round to bf16 (RNE, a NaN quieted, as rad_f32_to_bf16).
//
// One 32-lane group a (row, group): `block`/32 contiguous values a lane in registers, the cross-lane
// stages by __shfl_xor at width 32, so wave32 and wave64 parts run it alike. A group reads its
// values before its first exchange and writes them after its last, so y may be x.
#include "gen_common.h"
#include "gen_fwht.h"

#include <climits>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kHrThreads = 256;              // eight 32-lane groups a workgroup
constexpr int kHrGroups = kHrThreads / 32;

__device__ __forceinline__ float hr_bf(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }

// rad_f32_to_bf16 (abi/rad_plugin.h): round to nearest even, a NaN quieted rather than rounded.
__device__ __forceinline__ uint16_t hr_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

template <int BLK>
__global__ __launch_bounds__(kHrThreads) void gen_had_rotate_kernel(
    const uint16_t* x, long long x_ld, const int8_t* __restrict__ sg, uint16_t* y, long long y_ld,
    int nblk, long long tasks, float scale, int inverse) {
    constexpr int VPL = BLK / 32;
    const long long task = (long long)blockIdx.x * kHrGroups + (threadIdx.x >> 5);
    if (task >= tasks) return;               // a whole 32-lane group leaves together
    const int lane = (int)(threadIdx.x & 31);
    const long long row = task / nblk;
    const int col0 = (int)(task % nblk) * BLK + lane * VPL;
    const uint16_t* xr = x + row * x_ld + col0;
    float v[VPL];
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        v[j] = hr_bf(xr[j]);
        if (sg && !inverse) v[j] = v[j] * (float)sg[col0 + j];
    }
    gen_fwht_wave<BLK>(v, lane);
    uint16_t* yr = y + row * y_ld + col0;
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        float o = v[j] * scale;
        if (sg && inverse) o = o * (float)sg[col0 + j];
        yr[j] = hr_bf16(o);
    }
}

}  // namespace

// Operands: x, signs (optional), y. `block` 128, 256, 512 or 1024 dividing n; x and y bf16 with any
// row pitch (y may be x), the signs i8 [1, n] or [n].
extern "C" int gen_rad_had_rotate(const RadArgs* args, RadStream stream) {
    const RadTensor *x = gen_opt(args, 0), *sg = gen_opt(args, 1), *y = gen_opt(args, 2);
    if (!x || !y) return GEN_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    if (sg && sg->dtype != RAD_I8) return GEN_NO(RAD_E_DTYPE);
    const long long n = gen_geti_or(args, "n", 0), blk = gen_geti_or(args, "block", 0);
    const long long inv = gen_geti_or(args, "inverse", 0);
    if (blk != 128 && blk != 256 && blk != 512 && blk != 1024) return GEN_NO(RAD_E_SHAPE);
    if (n <= 0 || n % blk || n > INT_MAX) return GEN_NO(RAD_E_SHAPE);
    if (inv != 0 && inv != 1) return GEN_NO(RAD_E_INVAL);
    long long rx = 0, ry = 0;
    const long long x_ld = gen_rows_pitch(x, n, &rx), y_ld = gen_rows_pitch(y, n, &ry);
    if (x_ld < 0 || y_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (ry <= 0 || rx < ry) return GEN_NO(RAD_E_SHAPE);
    if (sg && (rad_tensor_numel(sg) != n || !gen_contig(sg))) return GEN_NO(RAD_E_SHAPE);
    const int nblk = (int)(n / blk);
    const long long tasks = ry * nblk;
    const long long wgs = (tasks + kHrGroups - 1) / kHrGroups;
    if (wgs <= 0 || (uint64_t)wgs > 0xFFFFFFFFull / (uint64_t)kHrThreads)
        return GEN_NO(RAD_E_SHAPE);
    const float scale = (float)(1.0 / std::sqrt((double)blk));
    const int8_t* sp = sg ? (const int8_t*)gen_p(sg) : nullptr;
    const dim3 grid((unsigned)wgs), block(kHrThreads);
#define GEN_HR(B)                                                                                  \
    GEN_EMIT(stream, gen_had_rotate_kernel<B>, grid, block, 0, (const uint16_t*)gen_p(x), x_ld,    \
             sp, (uint16_t*)gen_wp(y), y_ld, nblk, tasks, scale, (int)inv)
    int rc;
    switch (blk) {
        case 128: rc = GEN_HR(128); break;
        case 256: rc = GEN_HR(256); break;
        case 512: rc = GEN_HR(512); break;
        default:  rc = GEN_HR(1024); break;
    }
#undef GEN_HR
    return rc == RAD_OK ? RAD_OK : GEN_NO(rc);
}
