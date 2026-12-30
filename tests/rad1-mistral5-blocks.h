// [TAG_RAD1_BLOCKS] DIAG 0614. Single-stream CPU oracle for short text runs.
#pragma once

#include "rad1-catalog.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace rad1_m5 {

constexpr size_t vocabulary_size = 262144;
constexpr size_t full_depth = 40;
enum class trunk_cache { none, gdp, all_fwht };

struct result {
    std::vector<float> logits;
    uint64_t bytes = 0;
    uint64_t digest = 0;
    size_t expert_calls = 0;
    size_t states = 0;
    size_t kv_rows = 0;
    double head_ms = 0;
};

class session {
    struct impl;
    std::unique_ptr<impl> data;
public:
    session(const rad1_reader & reader, size_t depth, bool cache_head = false,
            trunk_cache cache = trunk_cache::none, bool simd_mxfp4 = false);
    ~session();
    // Calls must follow prompt order. Emit logits for the last prompt token
    // and for each generated token. Partial-stack probes never emit logits.
    result step(uint32_t token, bool emit);
};

void block_selftest();

} // namespace rad1_m5
