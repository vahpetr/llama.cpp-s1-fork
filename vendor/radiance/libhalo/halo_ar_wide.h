#pragma once
#include "halo_ar_seq.h"
#include "halo_ar_shards.h"
#define HALO_AR_SPIN_MAX 4000000000ULL
#define HALO_AR_WIDE_MAX_BLOCKS 64
#define HALO_AR_NB_DESIGN 16
#define HALO_AR_WIDE_MAX_PEERS 7
#define RAD_ARW_PFX     halo
#define RAD_ARW_UPFX    HALO
#define RAD_ARW_PEERS_T HaloArWidePeers
#include "../kernelcommon/rad_gpu_ar_wide.h"
#undef RAD_ARW_PFX
#undef RAD_ARW_UPFX
#undef RAD_ARW_PEERS_T
