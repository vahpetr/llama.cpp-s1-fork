#pragma once

// [TAG_DSV41_KV_GGML_RADV] Private to the test library and its single hardware runner.
#include "ggml-vulkan-dsv41.h"
#include "ggml-vulkan-options.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

namespace dsv41_vk {
inline bool radv_environment() {
    const auto exact = [](const char * name, const char * value) {
        const char * found = std::getenv(name);
        return found && !std::strcmp(found, value);
    };
    if (geteuid() == 0 || !exact("VK_DRIVER_FILES", "/usr/share/vulkan/icd.d/radeon_icd.json") ||
        !exact("GGML_VK_VISIBLE_DEVICES", "0") || !ggml_vk_options::strict_uma_heap_split().enabled) {
        return false;
    }
    for (const char * name : {"VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES", "VK_INSTANCE_LAYERS",
                              "VK_LOADER_DRIVERS_SELECT", "VK_LOADER_DRIVERS_DISABLE", "VK_LAYER_PATH",
                              "RADV_FORCE_FAMILY", "AMD_VULKAN_ICD", "GGML_VK_PREFER_HOST_MEMORY",
                              "GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM", "GGML_VK_ALLOW_SYSMEM_FALLBACK",
                              "GGML_VK_ENABLE_MEMORY_PRIORITY", "GGML_VK_KEEPALIVE"}) {
        if (std::getenv(name)) return false;
    }
    struct stat s {};
    for (const char * path : {"/dev/kfd", "/dev/nvidiactl", "/dev/dri/card0"}) {
        if (lstat(path, &s) == 0 || errno != ENOENT) return false;
    }
    return lstat("/dev/dri/renderD128", &s) == 0 && S_ISCHR(s.st_mode) &&
           major(s.st_rdev) == 226 && minor(s.st_rdev) == 128;
}

[[noreturn]] inline void refuse_radv(const char * reason) {
    std::fprintf(stderr, "kv_ggml_radv denied=%s\n", reason);
    std::fflush(stderr);
    std::_Exit(3);
}

// Completed helper calls in the physical diagnostic process. No installed API.
GGML_BACKEND_API bool radv_counts(ggml_backend_t backend, uint32_t (&counts)[5]);
} // namespace dsv41_vk
