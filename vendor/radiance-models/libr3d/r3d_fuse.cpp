/* r3d_fuse.cpp -- libr3d RadFuseFn hooks (collective fusions).
 * Shared host implementation lives in kernelcommon/rad_gpu_fuse.h. */

#include "r3d_plugin.h"

#define RAD_FUSE_PFX     r3d
#define RAD_FUSE_UPFX    R3D
#define RAD_FUSE_IS_R4D  0
/* Wave-2 batch 11: was 1 (wave 1 scoped r3d to the two collective fusions). The gate_quant_fp8
 * row's `replaces` hook needs the shared non-AR vocabulary; the AR hooks below are outside the
 * !RAD_FUSE_AR_ONLY gate, so they stay instantiated either way. libhalo compiles the identical
 * IS_R4D=0 / AR_ONLY=0 set (halo_fuse.cpp), so the combination is proven. */
#define RAD_FUSE_AR_ONLY 0

#include "rad_gpu_fuse.h"
