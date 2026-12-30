#pragma once
#include "halo_common.h"
#ifdef HALO_FP8_SWIZ
#define RAD_GFX11_FP8_SWIZ HALO_FP8_SWIZ
#endif
#ifdef HALO_FP8_DEQ
#define RAD_GFX11_FP8_DEQ HALO_FP8_DEQ
#endif
#include "../kernelcommon/rad_gpu_wmma_gfx11.h"
