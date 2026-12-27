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

// [TAG_MOE_UMA_UPLOAD] The experiment requires explicit host lookups and direct reads.
inline bool uma_profile(const char * backend, bool fixed, const char * host, const char * io,
                        const char * graph, const char * warmup) {
    return use_cpu_stage(host, fixed, backend) && io && !std::strcmp(io, "1") &&
           graph && !std::strcmp(graph, "0") && warmup && !std::strcmp(warmup, "0");
}

inline bool bank_shape(size_t stride, int64_t rows, size_t bytes) {
    return stride && rows > 0 && uint64_t(rows) <= SIZE_MAX/stride && bytes == size_t(rows)*stride;
}

inline bool bank_piece(size_t bytes, size_t spare, size_t offset, size_t n) {
    return spare && spare < bytes && offset < bytes - spare && n && n <= bytes - spare - offset;
}

// Strictly increasing expert IDs and the inverse map prove that each destination slot is unique.
template<class LRU, class Fills>
bool bank_plan(const LRU & lru, int32_t il, const Fills & fills) {
    if (il < 0 || size_t(il) >= lru.slot_map.size() || !lru.slot_map[il] || lru.n_slots <= 0 ||
        size_t(lru.n_slots) != lru.key_of.size()) return false;
    int32_t prev = -1;
    for (const auto & f : fills) {
        if (f.expert <= prev || f.expert >= lru.n_expert || f.slot < 0 || f.slot >= lru.n_slots ||
            lru.slot_map[il][f.expert] != f.slot || lru.key_of[f.slot] != lru.make_key(il, f.expert)) return false;
        prev = f.expert;
    }
    return true;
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
