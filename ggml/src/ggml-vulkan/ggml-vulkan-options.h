#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ggml_vk_options {

// Keep option parsing independent of device discovery and never print an environment value.
[[noreturn]] inline void reject(const char * tag, const char * reason) {
    std::fprintf(stderr, "%s denied=%s\n", tag, reason);
    std::fflush(stderr);
    std::_Exit(3);
}

inline bool force_scalar_fa() {
    const char * current = std::getenv("GGML_VK_FA_FORCE_SCALAR");
    const char * legacy  = std::getenv("GGML_VK_S1_FA_SCALAR");
    if (current && legacy && std::strcmp(current, legacy)) {
        reject("vk_fa_force_scalar", "conflict");
    }
    if (current && std::strcmp(current, "0") && std::strcmp(current, "1")) {
        reject("vk_fa_force_scalar", "option");
    }
    // Older builds treated every value except the literal "1" as off.
    const char * value = current ? current : legacy;
    return value && std::strcmp(value, "1") == 0;
}

struct heap_split {
    bool enabled;
    const char * tag;
};

inline const heap_split & strict_uma_heap_split() {
    static const heap_split option = [] {
        const char * current = std::getenv("GGML_VK_STRICT_UMA_HEAP_SPLIT");
        const char * legacy  = std::getenv("GGML_VK_S1_STRICT_GTT");
        // Existing controllers parse the original prefix, including on refusal.
        const char * tag = legacy ? "s1_gtt" : "vk_uma_heap_split";
        if (current && legacy && std::strcmp(current, legacy)) {
            reject(tag, "conflict");
        }
        const char * value = current ? current : legacy;
        if (value && std::strcmp(value, "1")) {
            reject(tag, "option");
        }
        return heap_split{value != nullptr, tag};
    }();
    return option;
}

} // namespace ggml_vk_options
