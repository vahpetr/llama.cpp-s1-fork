/* r3dh_hsimd.h -- libr3d's host-side SIMD for the load-time IQR trellis relayout, dispatched by
 * CPU feature as the core's util/simd.h is: the plugin runs on machines it was not built on, so no
 * -march=native. r3dh_hsimd_kernels.cpp is compiled once per level into separate objects with
 * their own -m flags (cmake/RadSimdLevels.cmake); r3dh_hsimd.cpp (baseline, no -m flags) picks one
 * at first use through __builtin_cpu_supports, which also checks the OS has enabled the register
 * state.
 *
 * Every level is exact: all of them produce the scalar level's bytes on every input.
 *
 * Levels, as util/simd.h: 0 scalar, 1 SSE4.1/4.2, 2 AVX (integer work in 128-bit halves), 3 AVX2,
 * 4 AVX-512 F/BW/DQ/VL. On a non-x86 build only the scalar level exists.
 */
#pragma once

#include <cstdint>

namespace r3dh_hsimd {

enum Level { kScalar = 0, kSse4 = 1, kAvx = 2, kAvx2 = 3, kAvx512 = 4, kLevels = 5 };

/* The highest level this CPU and OS can execute, computed once. */
int         detect_level();
/* The level in use (detect_level() unless forced). */
int         level();
const char* level_name(int lvl);
/* Forces a level, clamped to detect_level(); for tests only. Returns the level now in use. */
int         force_level(int lvl);

/* One 16-row tile of an IQR trellis weight into its `nkb` stored units (the IQR layout's "the
 * codes: lane segments"): `rows` is the tile's first row of B-bit codes (2 <= B <= 7, LSB first),
 * rows `rb` bytes apart; unit kb, at `out` + kb * 256 * B, holds for each lane l and column
 * e = 0..3 the 16 codes of column 128 kb + 4 l + e bottom-up (row 15 first). Reads only the tile's
 * own bytes. */
void iqr_trellis_tile(const uint8_t* rows, int64_t rb, int B, int64_t nkb, uint8_t* out);

}  // namespace r3dh_hsimd
