#pragma once
#include "../kernelcommon/rad_gpu_ar_links.h"
struct HaloArLink : RadGpuArLink {};
inline double halo_ar_link_gbs(const HaloArLink& l) { return rad_gpu_ar_link_gbs(l); }
inline std::string halo_ar_sysfs_line(const std::string& path) { return rad_gpu_ar_sysfs_line(path); }
inline bool halo_ar_is_bdf(const std::string& s) { return rad_gpu_ar_is_bdf(s); }
inline bool halo_ar_link_bottleneck(const std::string& root, const std::string& bdf, HaloArLink* out) { return rad_gpu_ar_link_bottleneck(root, bdf, out); }
inline bool halo_ar_weights_from_rates(const double* gbs, int ws, int* w) { return rad_gpu_ar_weights_from_rates(gbs, ws, w); }
inline bool halo_ar_weights_duplex(const double* gbs, int ws, int* w) { return rad_gpu_ar_weights_duplex(gbs, ws, w); }
