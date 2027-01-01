// SPDX-License-Identifier: Apache-2.0
#include "rad_abi.h"
#include <cstdio>
#include <cstring>
#include <dlfcn.h>

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    void *lib = dlopen(argv[1], RTLD_LAZY | RTLD_LOCAL);
    if (!lib) { std::fprintf(stderr,"%s\n",dlerror()); return 1; }
    const auto version = reinterpret_cast<decltype(&rad_plugin_abi_version)>(dlsym(lib, "rad_plugin_abi_version"));
    const auto info = reinterpret_cast<decltype(&rad_plugin_info)>(dlsym(lib, "rad_plugin_info"));
    if (!version || !info || version() != RAD_ABI_VERSION) return 1;
    const auto *meta = info();
    if (!meta || meta->kind != RAD_PLUGIN_KERNEL || !meta->name || !meta->build_target ||
        std::strcmp(meta->name,argv[2]) || std::strcmp(meta->build_target,argv[3])) return 1;
    std::printf("%s ABI %u %s\n",meta->name,version(),meta->build_target);
    return 0;
}
