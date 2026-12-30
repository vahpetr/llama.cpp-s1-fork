/* halo_iqr_layout.cpp -- libhalo IQR weight layout / relayout / unrelayout hooks.
 * Shared host implementation lives in kernelcommon/rad_iqr_layout.h. */

#include "halo_plugin.h"
#include "halo_iqr.h"
#include "halo_fp8_frag.h"
#include "halo_enc.h"

#define RAD_IQR_PFX              halo
#define RAD_IQR_UPFX             HALO
#define RAD_IQR_TAG_PFX          "r4d"
#define RAD_IQR_USE_HSIMD_PAR    0
#define RAD_IQR_WITH_VOCAB       1
#define RAD_IQR_HALO_EMBED_CHECK 1

#include "rad_iqr_layout.h"
