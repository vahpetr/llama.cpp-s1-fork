#pragma once
#include "r3dh_iqr.h"
#include "r3dh_common.h"
#include "r3dh_fp8_wmma.h"
#define RAD_GPU_IQR_LDG r3dh_ldg
#include "../kernelcommon/rad_gpu_iqr_dec.h"
#undef RAD_GPU_IQR_LDG
namespace r3dh_iqr_dev { using namespace rad_gpu_iqr_dev; }
