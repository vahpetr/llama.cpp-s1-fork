/* r3dh_iqr_layout.cpp -- libr3d (r3dh) IQR weight layout / relayout / unrelayout hooks.
 * Shared host implementation lives in kernelcommon/rad_iqr_layout.h. */

#include "r3dh_args.h"
#include "rad_encoding.h"
#include "r3dh_iqr.h"
#include "r3dh_fp8_frag.h"
#include "r3dh_enc.h"
#include "r3dh_hsimd.h"
#include "r3dh_par.h"

#define RAD_IQR_PFX              r3dh
#define RAD_IQR_UPFX             R3DH
#define RAD_IQR_TAG_PFX          "r3dh"
#define RAD_IQR_USE_HSIMD_PAR    1
#define RAD_IQR_WITH_VOCAB       1
#define RAD_IQR_HALO_EMBED_CHECK 1

#include "../kernelcommon/rad_iqr_layout.h"
