#pragma once

#include <cstdint>
#include <cstddef>

// [TAG_LIVE_ADMISSION] Only sparse targets have a physical growth forecast.
// Check every real prompt before selecting a slot, including its first
// possible continuation row. A generation limit is not a reservation.
struct server_memory_admission {
    bool enabled = false;
    int64_t last_us = -1;

    static uint64_t request_cells(uint64_t prompt, int32_t predict) {
        return prompt + (predict != 0 && prompt < UINT64_MAX ? 1 : 0);
    }

    template <class Checkpoints>
    static size_t checkpoint_charge(const Checkpoints & saved) {
        size_t bytes = 1; // strict headroom above the configured floor, even before the first measurement
        for (const auto & c : saved) {
            const size_t n = c.size();
            if (n > bytes) { bytes = n; }
        }
        return bytes;
    }

    // Refresh on a long PP or TG even when placement stays inside a
    // committed page. The allocator still checks EVERY physical growth.
    // No queue locks or partially prepared batches during these checks.
    template <class Probe, class Shed, class Pause>
    bool check(int64_t now_us, bool request, uint64_t cells, Probe probe, Shed shed, Pause pause) {
        if (!enabled) { return true; }
        if (!request && last_us >= 0 && now_us >= last_us && now_us - last_us < 1000000) { return true; }
        last_us = now_us;
        if (probe(cells)) { return true; }
        shed();
        for (int attempt = 0; attempt < 3; ++attempt) {
            pause(100);
            if (probe(cells)) { return true; }
        }
        last_us = -1;
        return false;
    }
};
