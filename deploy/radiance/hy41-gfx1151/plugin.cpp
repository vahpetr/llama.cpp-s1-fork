// SPDX-License-Identifier: Apache-2.0
// Isolated Radiance kernel plugin. No change to platform, model or dispatch libraries.
#include "r4d_plugin.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "rad_row_macros.h"
#include <dirent.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>

static_assert(RAD_ABI_VERSION == 54, "audit changed Radiance ABI");
// r4d_emit's recorder remains disabled. No global process hook is installed.
const void** r4d_dispatch_log = nullptr;
int r4d_dispatch_n = 0;
int r4d_dispatch_cap = 0;

namespace {
#include "rows.inc"
const RadKernelSchemaSubset& schemas() {
    static const auto subset = rad_build_kernel_schema_subset(kernels, NELEM(kernels));
    return subset;
}
}
extern "C" uint32_t rad_plugin_abi_version() { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info() {
    static const RadPluginInfo info = {RAD_PLUGIN_KERNEL, "libhy1151", "0.1.0",
        "Hy4.1 Flash wave32 MLA, exact indexer, iHC, Engram", "gfx1151"};
    return &info;
}
extern "C" int rad_kernel_schema_count() { return schemas().count; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    return i >= 0 && i < rad_kernel_schema_count() ? schemas().items[i] : nullptr;
}
extern "C" int rad_kernel_count() { return NELEM(kernels); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return i >= 0 && i < rad_kernel_count() ? &kernels[i] : nullptr;
}
extern "C" int rad_kernel_concurrent(int i) { return rad_kernel_at(i) != nullptr; }
extern "C" int rad_plugin_open() {
    if (access("/dev/kfd", R_OK|W_OK)) return RAD_E_UNSUPPORTED;
    const std::string base = "/sys/class/kfd/kfd/topology/nodes";
    DIR* dir = opendir(base.c_str());
    if (!dir) return RAD_E_UNSUPPORTED;
    bool found = false;
    while (dirent* d = readdir(dir)) {
        if (d->d_name[0] == '.') continue;
        FILE* f = std::fopen((base+"/"+d->d_name+"/properties").c_str(),"r");
        if (!f) continue;
        char key[64]; unsigned long long value = 0;
        while (std::fscanf(f,"%63s %llu",key,&value)==2)
            if (!std::strcmp(key,"gfx_target_version") && value == 110501) found=true;
        std::fclose(f);
    }
    closedir(dir);
    return found ? RAD_OK : RAD_E_UNSUPPORTED;
}
