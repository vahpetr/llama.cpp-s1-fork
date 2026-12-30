#pragma once
#include "../kernelcommon/rad_gpu_ar_shards.h"
enum {
  HALO_AR8_FORM_LOCKSTEP = RAD_GPU_AR8_FORM_LOCKSTEP,
  HALO_AR8_FORM_RING     = RAD_GPU_AR8_FORM_RING,
  HALO_AR8_FORM_SPLIT    = RAD_GPU_AR8_FORM_SPLIT,
  HALO_AR_SHARD_WEIGHT_MAX    = RAD_GPU_AR_SHARD_WEIGHT_MAX,
  HALO_AR8_MIN_ELEMS_DEFAULT  = RAD_GPU_AR8_MIN_ELEMS_DEFAULT,
  HALO_AR8_WEIGHTS_AUTO       = RAD_GPU_AR8_WEIGHTS_AUTO,
  HALO_AR8_WEIGHTS_EVEN       = RAD_GPU_AR8_WEIGHTS_EVEN,
  HALO_AR8_WEIGHTS_SET        = RAD_GPU_AR8_WEIGHTS_SET,
  HALO_AR_TL_WORDS            = RAD_GPU_AR_TL_WORDS,
  HALO_AR_TL_BLOCKS           = RAD_GPU_AR_TL_BLOCKS,
};
struct HaloAr8Settings : RadGpuAr8Settings {};
inline int  halo_ar8_auto_pieces(long long numel) { return rad_gpu_ar8_auto_pieces(numel); }
inline int  halo_ar8_form_parse(const char* s) { return rad_gpu_ar8_form_parse(s); }
inline bool halo_ar_shard_weights_parse(const char* s, int ws, int* w) { return rad_gpu_ar_shard_weights_parse(s, ws, w); }
inline long halo_ar_shard_table(long n16, int ws, const int* w, long* off) { return rad_gpu_ar_shard_table(n16, ws, w, off); }
inline long halo_ar_shard_max_bound(long n16, int ws, const int* w) { return rad_gpu_ar_shard_max_bound(n16, ws, w); }
