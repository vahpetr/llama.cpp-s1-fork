/* r4d_iqr_layout.cpp -- libr4d IQR weight layout / relayout / unrelayout hooks.
 * Shared host implementation lives in kernelcommon/rad_iqr_layout.h. */

#include "r4d_plugin.h"
#include "r4d_iqr.h"
#include "r4d_fp8_frag.h"
#include "r4d_enc.h"
#include "r4d_hsimd.h"
#include "r4d_par.h"

#define RAD_IQR_PFX              r4d
#define RAD_IQR_UPFX             R4D
#define RAD_IQR_TAG_PFX          "r4d"
#define RAD_IQR_USE_HSIMD_PAR    1
#define RAD_IQR_WITH_VOCAB       1
#define RAD_IQR_HALO_EMBED_CHECK 0
#define RAD_IQR_CHECK_MOE_PARTS  1

#include "../kernelcommon/rad_iqr_layout.h"
