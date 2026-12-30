/* halo_layout.cpp -- libhalo weight layout / relayout / unrelayout hooks.
 * Shared host implementation lives in kernelcommon/rad_gpu_layout.h. */

#include "halo_plugin.h"
#include "halo_enc.h"

#define RAD_LAYOUT_PFX    halo
#define RAD_LAYOUT_UPFX   HALO
#define RAD_LAYOUT_IS_R4D 0

#include "rad_gpu_layout.h"
