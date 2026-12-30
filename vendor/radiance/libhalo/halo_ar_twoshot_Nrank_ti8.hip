#include "halo.h"
#include "halo_ar_ti8.h"
#include "halo_ar_wide.h"
#define RAD_AR_PFX     halo
#define RAD_AR_UPFX    HALO
#define RAD_AR_PEERS_T HaloArWidePeers
#include "../kernelcommon/rad_gpu_ar_twoshot_Nrank_ti8.h"
