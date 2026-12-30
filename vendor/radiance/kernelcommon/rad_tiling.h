/* rad_tiling.h -- shared LDS swizzle for tiled f16/dot2_f16x2 rows (libr3d, libcdna).
 *
 * Granularity is eight elements (16 bytes at f16). XORing with (row & 7) spreads 32-row wavefront
 * reads across distinct LDS banks; masking with (pitch / 8 - 1) keeps the index within the row.
 */
#ifndef RAD_TILING_H
#define RAD_TILING_H

namespace {

__device__ __forceinline__ int srow(int row, int c8, int pitch) {
    return row * pitch + (((c8 ^ (row & 7)) & (pitch / 8 - 1)) << 3);
}

__device__ __forceinline__ int srow_pair(int row, int kc, int pitch) {
    return srow(row, kc >> 3, pitch) + (kc & 7);
}

}  // namespace

#endif /* RAD_TILING_H */
