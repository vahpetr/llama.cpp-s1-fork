#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace llama_moe_direct {

constexpr size_t chunk = 2ull*1024*1024;

// [TAG_MOE_DIRECT_HOST] Some Linux Vulkan mappings reject O_DIRECT reads with EFAULT.
inline bool use_cpu_stage(const char * value, bool fixed_banks, const char * backend) {
#if defined(__linux__)
    return fixed_banks && value && !std::strcmp(value, "1") && backend && !std::strcmp(backend, "Vulkan");
#else
    (void) value;
    (void) fixed_banks;
    (void) backend;
    return false;
#endif
}

inline bool valid(size_t align) {
    return align && align <= chunk && !(align & (align - 1));
}

// If the filesystem explicitly reports no DIO support, do not guess.
// Without STATX_DIOALIGN the file wrapper's conservative alignment still applies.
inline size_t alignment(size_t fallback, bool reported, size_t mem, size_t offset) {
    if (!reported) return valid(fallback) ? fallback : 0;
    return valid(mem) && valid(offset) ? std::max(mem, offset) : 0;
}

// Keep the original allocation as owner. Use only its aligned interior and
// reject wraparound, a short backend allocation or a non-power-of-two stride.
inline bool region(uintptr_t base, size_t available, size_t align, size_t bytes, size_t & shift) {
    if (!base || !valid(align) || !bytes || bytes % align || available > UINTPTR_MAX - base) return false;
    shift = (align - base % align) % align;
    return shift <= available && bytes <= available - shift;
}

inline bool piece(uintptr_t base, size_t offset, size_t length, size_t need, size_t align, size_t skew, size_t n) {
    return valid(align) && base && !(base % align) && !(offset % align) && !(length % align) &&
           length <= chunk && length <= UINTPTR_MAX - base && length <= SIZE_MAX - offset &&
           need <= length && skew < align && skew < need && n && n <= need - skew;
}

} // namespace llama_moe_direct
