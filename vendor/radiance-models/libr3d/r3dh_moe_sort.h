#pragma once
#include "r3dh_args.h"
#include "r3dh_common.h"
#define RAD_MS_NS   r3dh_moesort
#define RAD_MS_GETS r3dh_gets
#define RAD_MS_NO   R3DH_NO
#include "../kernelcommon/rad_gpu_moe_sort_gfx11.h"
#undef RAD_MS_NS
#undef RAD_MS_GETS
#undef RAD_MS_NO
