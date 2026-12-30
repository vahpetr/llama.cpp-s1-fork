#pragma once
#include "../kernelcommon/rad_gpu_iqr.h"
#define R3DH_IQR_HD          RAD_GPU_IQR_HD
#define R3DH_IQR_FORMS(X)    RAD_GPU_IQR_V4_FORMS(X) RAD_GPU_IQR_V1_TABLE_FORMS(X)
#define R3DH_IQR_EMBED_FORMS RAD_GPU_IQR_EMBED_FORMS
namespace r3dh_iqr {
using namespace rad_gpu_iqr;
constexpr uint32_t R3DH_DT_IQR_W = RAD_GPU_DT_IQR_W;
constexpr uint32_t R3DH_DT_IQR_S = RAD_GPU_DT_IQR_S;
RAD_GPU_IQR_HD constexpr bool built(uint32_t w) {
    return rad_gpu_iqr::built_v4(w) || rad_gpu_iqr::built_v1_table(w);
}
}  // namespace r3dh_iqr
