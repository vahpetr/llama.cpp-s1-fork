#pragma once

#include "ggml-backend.h"
#include <atomic>
#include <vulkan/vulkan_core.h>

// [TAG_DEVICE_LOST] No dependency on the executable or a specific model.
// The optional handler is set before any model is loaded. It also runs
// for a concurrent observer before another queue submission can be made.
struct ggml_vk_device_loss {
    std::atomic<ggml_backend_device_lost_callback_t> callback{nullptr};
    std::atomic<bool> terminal{false};

    void report() {
        if (auto cb = callback.load(std::memory_order_acquire)) {
            terminal.store(true, std::memory_order_release);
            cb();
        }
    }

    void check(VkResult result) {
        if (result == VK_ERROR_DEVICE_LOST) { report(); }
    }

    void before_submit() {
        if (terminal.load(std::memory_order_acquire)) { report(); }
    }
};
