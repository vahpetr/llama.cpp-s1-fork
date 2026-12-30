#pragma once
#include "halo_common.h"
#define RAD_GPU_FWHT_XOR halo_xor_lane
#include "../kernelcommon/rad_gpu_fwht_gfx11.h"
#undef RAD_GPU_FWHT_XOR
#define halo_fwht_xstage rad_gpu_fwht_xstage
#define halo_fwht_wave   rad_gpu_fwht_wave
#define halo_fwht_part   rad_gpu_fwht_part
