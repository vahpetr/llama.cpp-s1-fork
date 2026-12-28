#pragma once
// [TAG_DSV41_KV_RADV] Extra checks for the standalone hardware diagnostic.
#include <cerrno>
#include <sys/stat.h>
#include <sys/sysmacros.h>

namespace kv_radv {
#include "dsv41-kv-radv-spv.inc"
static_assert(sizeof(modules)/sizeof(modules[0]) == 4);

inline bool cached_coherent(uint flags) {
    // HOST_VISIBLE | HOST_COHERENT | HOST_CACHED, optionally DEVICE_LOCAL.
    // In particular, do not opt into AMD coherent memory types.
    return flags == 14u || flags == 15u;
}

inline bool absent(const char * path) {
    struct stat s{};
    return lstat(path, &s) < 0 && errno == ENOENT;
}

inline bool environment() {
    const char * icd = std::getenv("VK_DRIVER_FILES");
    if (!icd || std::strcmp(icd, "/usr/share/vulkan/icd.d/radeon_icd.json")) return false;
    for (auto key : {"VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES", "VK_INSTANCE_LAYERS",
                     "VK_LOADER_DRIVERS_SELECT", "VK_LOADER_DRIVERS_DISABLE", "VK_LAYER_PATH",
                     "RADV_FORCE_FAMILY", "AMD_VULKAN_ICD"}) if (std::getenv(key)) return false;
    struct stat s{};
    return geteuid() != 0 && !lstat("/dev/dri/renderD128", &s) && S_ISCHR(s.st_mode) &&
           major(s.st_rdev) == 226 && minor(s.st_rdev) == 128 &&
           absent("/dev/kfd") && absent("/dev/nvidiactl") && absent("/dev/dri/card0");
}

inline bool fits(const VkPhysicalDeviceLimits & l, size_t bytes, size_t offset) {
    return l.maxStorageBufferRange >= bytes && l.minStorageBufferOffsetAlignment &&
           offset % l.minStorageBufferOffsetAlignment == 0 &&
           l.maxPerStageDescriptorStorageBuffers >= 4 && l.maxDescriptorSetStorageBuffers >= 4 &&
           l.maxPerStageResources >= 4 && l.maxBoundDescriptorSets >= 1 && l.maxPushConstantsSize >= sizeof(params) &&
           l.maxComputeSharedMemorySize >= 4096 && l.maxComputeWorkGroupInvocations >= 64 &&
           l.maxComputeWorkGroupSize[0] >= 64 && l.maxComputeWorkGroupCount[0] >= 78 &&
           l.maxComputeWorkGroupCount[1] >= 3 && l.maxComputeWorkGroupCount[2] >= 1 &&
           l.maxMemoryAllocationCount >= 4;
}

inline void require_environment() {
    if (!environment()) {
        std::fputs("kv_radv denied=environment\n", stderr);
        std::_Exit(3);
    }
}

inline void identify(VkPhysicalDevice gpu, VkDriverId driver, const VkPhysicalDeviceProperties & dev,
                     size_t bytes, size_t offset) {
    REQUIRE(driver == VK_DRIVER_ID_MESA_RADV && dev.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
    REQUIRE(dev.vendorID == 0x1002 && dev.deviceID == 0x1586 && dev.apiVersion >= VK_API_VERSION_1_2);
    REQUIRE(fits(dev.limits, bytes, offset));
    uint count = 0;
    VK_OK(vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, nullptr));
    REQUIRE(count && count <= 1024);
    std::vector<VkExtensionProperties> exts(count);
    VK_OK(vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, exts.data()));
    REQUIRE(count == exts.size() && std::any_of(exts.begin(), exts.end(), [](const auto & e) {
        return !std::strcmp(e.extensionName, VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME);
    }));
    VkPhysicalDeviceDrmPropertiesEXT drm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props.pNext = &drm;
    vkGetPhysicalDeviceProperties2(gpu, &props);
    REQUIRE(drm.hasRender && drm.renderMajor == 226 && drm.renderMinor == 128);
    std::printf("hardware=radv api=%u driver=%u vendor=%u device=%u\n",
                dev.apiVersion, dev.driverVersion, dev.vendorID, dev.deviceID);
}

inline uint memory_type(const VkPhysicalDeviceMemoryProperties & types, const VkMemoryRequirements & req,
                        size_t bytes) {
    REQUIRE(types.memoryTypeCount <= 32 && types.memoryHeapCount <= VK_MAX_MEMORY_HEAPS);
    REQUIRE(req.size >= bytes && req.size <= 2*bytes && req.alignment && req.size % req.alignment == 0);
    for (uint i = 0; i < types.memoryTypeCount; ++i) {
        const auto & t = types.memoryTypes[i];
        if ((req.memoryTypeBits & (1u << i)) && cached_coherent(t.propertyFlags) &&
            t.heapIndex < types.memoryHeapCount && types.memoryHeaps[t.heapIndex].size >= req.size) return i;
    }
    REQUIRE(false);
    return 0;
}
} // namespace kv_radv
