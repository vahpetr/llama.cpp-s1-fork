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

#ifdef RAD1_M5_GPU
// [TAG_RAD1_GPU] Only the offline HIP comparator captures these CPU rows.
struct layer_trace {
    std::vector<float> streams, conv, state, scores, probabilities;
    std::vector<int32_t> routes;
    std::vector<uint8_t> kv, index;
};
enum class encoding { bf16, f32, fwht, mx4, logits };
const char * gpu_pattern(const rad1_reader & reader);
void gpu_validate(const rad1_reader & reader, const std::string & name, encoding fmt, size_t n, size_t k);
std::vector<float> gpu_activation_table();
#endif

#ifdef RAD1_M5_GGML
// [TAG_RAD1_M5_ROUTE] Incoming streams after the first three mixers.
void route_inputs(const rad1_reader & reader, const std::vector<float> & incoming,
                  std::vector<float> & shortcut, std::vector<float> & latent);
// [TAG_RAD1_MX4] Independent 0614 scalar path for the GGML backend tests.
std::vector<float> mx4_reference(const std::vector<float> & x, const rad1_matrix & w);
#endif

struct result {
#ifdef RAD1_M5_GPU
    std::vector<layer_trace> trace;
#endif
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
