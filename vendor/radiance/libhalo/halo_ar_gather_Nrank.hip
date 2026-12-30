#include "halo.h"
#include "halo_ar_wide.h"
#include "halo_chain.h"
#define RAD_AR_PFX     halo
#define RAD_AR_UPFX    HALO
#define RAD_AR_PEERS_T HaloArWidePeers
#include "../kernelcommon/rad_gpu_ar_gather_Nrank.h"
