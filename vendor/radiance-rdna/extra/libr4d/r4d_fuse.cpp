/* r4d_fuse.cpp -- libr4d RadFuseFn hooks.
 * Shared host implementation lives in kernelcommon/rad_gpu_fuse.h. */

#include "r4d_plugin.h"

#define RAD_FUSE_PFX     r4d
#define RAD_FUSE_UPFX    R4D
#define RAD_FUSE_IS_R4D  1
#define RAD_FUSE_AR_ONLY 0

#include "rad_gpu_fuse.h"
