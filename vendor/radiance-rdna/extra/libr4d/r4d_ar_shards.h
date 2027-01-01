#pragma once
#include "../kernelcommon/rad_gpu_ar_shards.h"
enum {
  R4D_AR8_FORM_LOCKSTEP = RAD_GPU_AR8_FORM_LOCKSTEP,
  R4D_AR8_FORM_RING     = RAD_GPU_AR8_FORM_RING,
  R4D_AR8_FORM_SPLIT    = RAD_GPU_AR8_FORM_SPLIT,
  R4D_AR_SHARD_WEIGHT_MAX    = RAD_GPU_AR_SHARD_WEIGHT_MAX,
  R4D_AR8_MIN_ELEMS_DEFAULT  = RAD_GPU_AR8_MIN_ELEMS_DEFAULT,
  R4D_AR8_WEIGHTS_AUTO       = RAD_GPU_AR8_WEIGHTS_AUTO,
  R4D_AR8_WEIGHTS_EVEN       = RAD_GPU_AR8_WEIGHTS_EVEN,
  R4D_AR8_WEIGHTS_SET        = RAD_GPU_AR8_WEIGHTS_SET,
  R4D_AR_TL_WORDS            = RAD_GPU_AR_TL_WORDS,
  R4D_AR_TL_BLOCKS           = RAD_GPU_AR_TL_BLOCKS,
};
struct R4DAr8Settings : RadGpuAr8Settings {};
inline int  r4d_ar8_auto_pieces(long long numel) { return rad_gpu_ar8_auto_pieces(numel); }
inline int  r4d_ar8_form_parse(const char* s) { return rad_gpu_ar8_form_parse(s); }
inline bool r4d_ar_shard_weights_parse(const char* s, int ws, int* w) { return rad_gpu_ar_shard_weights_parse(s, ws, w); }
inline long r4d_ar_shard_table(long n16, int ws, const int* w, long* off) { return rad_gpu_ar_shard_table(n16, ws, w, off); }
inline long r4d_ar_shard_max_bound(long n16, int ws, const int* w) { return rad_gpu_ar_shard_max_bound(n16, ws, w); }

// Coded two-shot layout helpers (r4d_ar_arc.h + r4d_ar_twoshot_coded.h): whole waves of 32
// 16-byte chunks per shard so weighted shards and piecing keep coalesced P2P writes.
#ifdef __HIPCC__
#define R4D_AR_HD __host__ __device__
#else
#define R4D_AR_HD
#endif
R4D_AR_HD constexpr long r4d_ar_coded_shadow_off(long SL) {
  return (12 * SL + SL / 8 + 15) & ~15L;
}
R4D_AR_HD constexpr long r4d_ar_coded_region_bytes(long SL) {
  return (r4d_ar_coded_shadow_off(SL) + 16 * SL + 255) & ~255L;
}
#undef R4D_AR_HD
inline long r4d_ar_coded_shard_table(long n16, int ws, const int* w, long* off) {
  if (n16 <= 0 || n16 % 32) return -1;
  const long sh = r4d_ar_shard_table(n16 / 32, ws, w, off);
  for (int s = 0; s <= ws; ++s) off[s] *= 32;
  return sh * 32;
}
inline bool r4d_ar_coded_fits(long n16, int ws, const int* w, long slot_bytes) {
  long off[17];
  if (!w && n16 < 32L * ws) return false;
  const long sh = r4d_ar_coded_shard_table(n16, ws, w, off);
  return sh > 0 && 2 * r4d_ar_coded_region_bytes(sh) <= slot_bytes;
}
