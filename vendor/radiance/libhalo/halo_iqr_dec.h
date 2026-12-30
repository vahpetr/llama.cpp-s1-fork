#pragma once
#include "halo_iqr.h"
#include "halo_common.h"
#include "halo_fp8_wmma.h"
#define RAD_GPU_IQR_LDG halo_ldg
#include "../kernelcommon/rad_gpu_iqr_dec.h"
#undef RAD_GPU_IQR_LDG
namespace halo_iqr_dev { using namespace rad_gpu_iqr_dev; }
