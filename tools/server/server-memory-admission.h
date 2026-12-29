#pragma once

#include "../../ggml/src/ggml-vulkan/sparse-kv-guard.hpp"

#include <cstdint>
#include <cstddef>
#include <cstring>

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

    // [TAG_SPARSE_IDLE_RECLAIM] A live memory refusal is the only event
    // granting this permission. A slot number alone is never an owner.
    struct interrupted {
        int task = -1;
        uint64_t generation = 0;

        bool matches(int previous, uint64_t epoch, bool busy, bool pinned, bool pending) const {
            return task >= 0 && previous == task && generation && generation == epoch && !busy && !pinned && !pending;
        }
    };

    struct recovery {
        ggml_vk_sparse_kv_report before, after;
        uint64_t released = 0, temporary = 0;
        bool attempted = false, admitted = false;

        // The ordinary probe already accounts for retained pages. Dropping
        // the entire prompt forfeits every shared row. Charge the full cold
        // bind once, with no credit for optional checkpoints or host caches.
        bool fits(uint64_t host) {
            const auto & b = before;
            if (attempted || !b.valid || !b.reason || !b.requested || b.resident <= b.requested || b.growth ||
                    (std::strcmp(b.reason, "MemAvailable") && std::strcmp(b.reason, "FREEPLUS") &&
                     std::strcmp(b.reason, "GTT")) ||
                    host > UINT64_MAX - b.scratch || host + b.scratch > UINT64_MAX - b.temporary) {
                return false;
            }
            temporary = host + b.scratch + b.temporary;
            return ggml_vk_sparse_kv_fits(b, b.resident, b.requested, temporary);
        }

        template <class Owns, class Drop, class Probe>
        bool try_once(uint64_t host, Owns owns, Drop drop, Probe probe) {
            if (!fits(host) || !owns()) { return false; }
            const auto & b = before;
            attempted = true;
            if (!drop(b.resident)) {
                after = b;
                after.reason = "allocator";
                return false;
            }
            released = b.resident;
            // A successful unbind need not be visible in the OS counters
            // immediately. Never use the forecast as evidence of admission.
            if (!probe(after) || !after.valid || after.reason || after.resident ||
                    after.step != b.step || after.requested != b.requested || after.growth != b.requested) {
                return false;
            }
            after.temporary = temporary;
            after.reason = ggml_vk_sparse_kv_constraint(after, 0, after.growth, temporary);
            admitted = !after.reason;
            return admitted;
        }
    };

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
