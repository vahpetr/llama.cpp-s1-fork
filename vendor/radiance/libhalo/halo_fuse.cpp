/* halo_fuse.cpp -- libhalo RadFuseFn hooks.
 * Shared host implementation lives in kernelcommon/rad_gpu_fuse.h. */

#include "halo_plugin.h"

#define RAD_FUSE_PFX     halo
#define RAD_FUSE_UPFX    HALO
#define RAD_FUSE_IS_R4D  0
#define RAD_FUSE_AR_ONLY 0

#include "rad_gpu_fuse.h"
