#pragma once
#include "r3dh_common.h"
#include "r3dh_moe_sort.h"
#define RAD_RT_NS      r3dh_routertopk
#define RAD_RT_SORT_NS r3dh_moesort
#define RAD_RT_XOR_U32 r3dh_xor_lane_u32
#define RAD_RT_XOR     r3dh_xor_lane
#define RAD_RT_WSUM    r3dh_wave_sum
#include "../kernelcommon/rad_gpu_router_topk_gfx11.h"
#undef RAD_RT_NS
#undef RAD_RT_SORT_NS
#undef RAD_RT_XOR_U32
#undef RAD_RT_XOR
#undef RAD_RT_WSUM
