#pragma once
#include <cstddef>
#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace rad::ds41vision {
inline size_t budget() noexcept {
#ifndef RAD_HAVE_VISION_DIGEST
    return 0;
#else
    static const size_t bytes = []() -> size_t {
        const char* s = std::getenv("RADIANCE_DS41_VISION_MIB");
        if (!s || !*s) return 256u * 1024 * 1024;
        char* end = nullptr;
        const long n = std::strtol(s, &end, 10);
        return *end || n < 1 || n > 1024 ? 0 : (size_t)n * 1024 * 1024;
    }();
    return bytes;
#endif
}

// Each pool job owns one socket including its entire HTTP keepalive loop.
// Never use a client-provided header, a reused peer port or a worker id as a connection id.
inline std::atomic<uint64_t> next_socket{1};
inline thread_local uint64_t socket_id = 0;
struct Connection {
    Connection() { if (budget()) socket_id = next_socket.fetch_add(1, std::memory_order_relaxed); }
    ~Connection() { socket_id = 0; }
};
}
