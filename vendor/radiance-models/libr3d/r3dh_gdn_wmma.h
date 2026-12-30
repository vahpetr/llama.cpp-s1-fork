#pragma once
#include "r3dh_common.h"
#include "r3dh_wmma.h"
#define RAD_GFX11_XOR_LANE_U32 r3dh_xor_lane_u32
#include "../kernelcommon/rad_gpu_gdn_wmma_gfx11.h"
#undef RAD_GFX11_XOR_LANE_U32
