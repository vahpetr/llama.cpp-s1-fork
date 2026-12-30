#pragma once
#include "halo_args.h"
#include "halo_common.h"
#define RAD_MS_NS   halo_moesort
#define RAD_MS_GETS halo_gets
#define RAD_MS_NO   HALO_NO
#include "../kernelcommon/rad_gpu_moe_sort_gfx11.h"
#undef RAD_MS_NS
#undef RAD_MS_GETS
#undef RAD_MS_NO
