#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

// Worst-case row count for a graph reservation, never a request to write rows.
// The generic estimate includes a spare partial block per sequence. At ratio
// one there is no partial block. A 32-token Vulkan ubatch can write only 32
// rows and the in-place store cannot be moved off its preallocated device.
inline std::size_t dsv4_reserve_blocks(std::uint32_t tokens, std::uint32_t ratio,
                                      std::uint32_t sequences, std::uint32_t streams,
                                      bool native) {
    if (native) {
        if (sequences != 1 || streams != 1 || tokens > 32 || (ratio != 1 && ratio != 2)) {
            throw std::invalid_argument("unsupported DSV41 Vulkan KV reservation");
        }
        if (ratio == 1) {
            return tokens;
        }
    }
    return std::size_t(tokens)/ratio + sequences;
}
