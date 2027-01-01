/* r4d_layout.cpp -- libr4d weight layout / relayout / unrelayout hooks.
 * Shared host implementation lives in kernelcommon/rad_gpu_layout.h. */

#include "r4d_plugin.h"
#include "r4d_hsimd.h"
#include "r4d_par.h"
#include "r4d_enc.h"

#define RAD_LAYOUT_PFX    r4d
#define RAD_LAYOUT_UPFX   R4D
#define RAD_LAYOUT_IS_R4D 1

#include "../kernelcommon/rad_gpu_layout.h"
