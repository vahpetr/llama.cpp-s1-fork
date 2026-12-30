#pragma once
#include "halo_common.h"
#include "halo_wmma.h"
#define RAD_GFX11_XOR_LANE_U32 halo_xor_lane_u32
#include "../kernelcommon/rad_gpu_gdn_wmma_gfx11.h"
#undef RAD_GFX11_XOR_LANE_U32
