#pragma once

#include "llama-ext.h"
#include "llama-kv-cache.h"

// Layout-specific admission for the hybrid-index append provider.
namespace llama_q38_tool {
inline bool route_qsa(uint32_t n) {
    return n >= 65536 - llama_tool_delta_limits::batch_rows;
}

inline bool growth(uint32_t n, uint32_t before, uint32_t after) {
    constexpr uint32_t limit = llama_tool_delta_limits::max_input;
    constexpr uint32_t rows = llama_tool_delta_limits::batch_rows;
    constexpr uint32_t step = llama_sparse_kv::step;
    if (!n || n > limit - rows || before < n || before % step || before > limit + step) { return false; }
    const uint32_t cover = ((n - 1) / step + 1) * step;
    return before <= cover + step && after == before + (n + rows > before ? step : 0);
}
}
