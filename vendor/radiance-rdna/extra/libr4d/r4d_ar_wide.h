#pragma once
#include "r4d_ar_seq.h"
#include "r4d_ar_shards.h"
#define R4D_AR_SPIN_MAX 4000000000ULL
#define R4D_AR_WIDE_MAX_BLOCKS 64
#define R4D_AR_NB_DESIGN 16
#define R4D_AR_WIDE_MAX_PEERS 7
#define RAD_ARW_PFX     r4d
#define RAD_ARW_UPFX    R4D
#define RAD_ARW_PEERS_T R4DArWidePeers
#include "../kernelcommon/rad_gpu_ar_wide.h"
#undef RAD_ARW_PFX
#undef RAD_ARW_UPFX
#undef RAD_ARW_PEERS_T
