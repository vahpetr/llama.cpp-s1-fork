// [TAG_RAD1_CPU] Test-only Mistral 5 Nano GDP output projection.
#pragma once

#include "rad1-catalog.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rad1_m5 {

constexpr size_t n = 3072;
constexpr size_t k = 1536;
constexpr size_t group = 128;
constexpr size_t groups = k / group;
constexpr const char * weight_name = "blk.0.gdp_out.weight";

struct projection {
    explicit projection(const rad1_matrix & weight, size_t batch, bool accelerate = true);
    void run(const float * x, float * y, size_t batch);

    // Check activation codes, scales and the result before the BF16 store separately.
    std::vector<int8_t> codes;
    std::vector<float> scales;
    std::vector<float> sums;
    bool vnni = false;

private:
    std::vector<uint8_t> weights;
    std::vector<float> weight_scales;
    std::vector<int32_t> correction;

    void quantize(const float * x, size_t batch);
    void scalar(size_t batch);
    template<int rows> void tile(size_t first);
};

} // namespace rad1_m5
