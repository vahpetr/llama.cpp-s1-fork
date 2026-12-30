/* halo_ar_entry.hip -- libhalo all-reduce host shims and init/fini.
 * Shared host implementation lives in kernelcommon/rad_ar_entry.h. */

#include "halo_args.h"
#include "halo.h"
#include "halo_ar_shards.h"
#include "halo_ar_links.h"

#define RAD_AR_PFX      halo
#define RAD_AR_UPFX     HALO
#define RAD_AR_TAG      "halo"
#define RAD_AR_LINK_T   HaloArLink
#define RAD_AR_AR8SET_T HaloAr8Settings
#define RAD_AR_CFG_T    HaloArCfg
#define RAD_AR_EXTENDED 0

#include "rad_ar_entry.h"
