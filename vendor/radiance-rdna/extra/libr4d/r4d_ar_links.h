#pragma once
#include "../kernelcommon/rad_gpu_ar_links.h"
struct R4DArLink : RadGpuArLink {};
inline double r4d_ar_link_gbs(const R4DArLink& l) { return rad_gpu_ar_link_gbs(l); }
inline std::string r4d_ar_sysfs_line(const std::string& path) { return rad_gpu_ar_sysfs_line(path); }
inline bool r4d_ar_is_bdf(const std::string& s) { return rad_gpu_ar_is_bdf(s); }
inline bool r4d_ar_link_bottleneck(const std::string& root, const std::string& bdf, R4DArLink* out) { return rad_gpu_ar_link_bottleneck(root, bdf, out); }
inline bool r4d_ar_weights_from_rates(const double* gbs, int ws, int* w) { return rad_gpu_ar_weights_from_rates(gbs, ws, w); }
inline bool r4d_ar_weights_duplex(const double* gbs, int ws, int* w) { return rad_gpu_ar_weights_duplex(gbs, ws, w); }
