#pragma once
#include "halo_common.h"
#include "halo_moe_sort.h"
#define RAD_RT_NS      halo_routertopk
#define RAD_RT_SORT_NS halo_moesort
#define RAD_RT_XOR_U32 halo_xor_lane_u32
#define RAD_RT_XOR     halo_xor_lane
#define RAD_RT_WSUM    halo_wave_sum
#include "../kernelcommon/rad_gpu_router_topk_gfx11.h"
#undef RAD_RT_NS
#undef RAD_RT_SORT_NS
#undef RAD_RT_XOR_U32
#undef RAD_RT_XOR
#undef RAD_RT_WSUM
