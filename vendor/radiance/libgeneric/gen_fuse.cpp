/* gen_fuse.cpp -- libgeneric RadFuseFn hooks.
 * Shared host implementation lives in kernelcommon/rad_gpu_fuse.h. */

#include "gen_plugin.h"
#include "rad_plugin.h"

#define RAD_FUSE_PFX      gen
#define RAD_FUSE_UPFX     GEN
#define RAD_FUSE_IS_R4D   0
#define RAD_FUSE_AR_ONLY  0
#define RAD_FUSE_GEN_ONLY 1

#include "rad_gpu_fuse.h"
