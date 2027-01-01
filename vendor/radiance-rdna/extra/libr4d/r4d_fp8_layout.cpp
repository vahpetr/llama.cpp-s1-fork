/* r4d_fp8_layout.cpp -- libr4d FP8 / I8 / HC weight layout hooks.
 * Shared host implementation lives in kernelcommon/rad_gpu_fp8_layout.h. */

#include "r4d_plugin.h"
#include "r4d_fp8_frag.h"
#include "r4d_lm_row.h"
#include "r4d_hc_fp8.h"
#include "r4d_enc.h"
#include "r4d_hsimd.h"

#define RAD_FP8L_PFX    r4d
#define RAD_FP8L_UPFX   R4D
#define RAD_FP8L_IS_R4D 1

#include "../kernelcommon/rad_gpu_fp8_layout.h"
