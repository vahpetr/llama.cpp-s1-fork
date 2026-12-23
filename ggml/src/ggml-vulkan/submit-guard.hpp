#pragma once

#include "ggml-backend.h"
#include <thread>

// Per backend, like the command pool. Never replace another scope's callback.
struct vk_submit_guard {
    ggml_backend_submit_guard * current = nullptr;
    std::thread::id owner;
    uint32_t queued = 0;

    bool set(ggml_backend_submit_guard * g, bool enable) {
        if (!g || (enable ? current || !g->should_abort || !g->node_interval :
                          g != current || owner != std::this_thread::get_id())) {
            return false;
        }
        current = enable ? g : nullptr;
        owner = enable ? std::this_thread::get_id() : std::thread::id();
        queued = 0;
        return true;
    }

    // Only called after closing & submitting an entire command buffer. Poll at
    // each boundary and pace the producer so it cannot submit the whole graph
    // before the first cancellation. Never split a node or a fused operation.
    template<class Pace, class Drain>
    bool stop(uint32_t nodes, uint32_t remaining, Pace pace, Drain drain) {
        if (!current || owner != std::this_thread::get_id()) { return false; }
        auto & g = *current;
        ++g.submits;
        g.nodes += nodes;
        queued += nodes;
        const auto cancelled = [&] {
            try { return g.should_abort(g.user_data); } catch (...) { return true; }
        };
        if (!cancelled()) {
            if (queued < g.node_interval || !remaining) { return false; }
            queued = 0;
            ++g.waits;
            const int64_t start = ggml_time_us();
            pace();
            g.wait_us += ggml_time_us() - start;
            if (!cancelled()) { return false; }
        }
        const int64_t start = ggml_time_us();
        drain();
        g.drain_us += ggml_time_us() - start;
        g.remaining = remaining;
        return true;
    }
};
