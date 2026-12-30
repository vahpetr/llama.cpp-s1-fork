// [TAG_RAD1_CPU] Test-only Qwen3.8 Flash-Next IQR V4, one routed expert.
#pragma once

#include "rad1-catalog.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace q38 {

using bytes = std::vector<uint8_t>;
using floats = std::vector<float>;

void require(bool ok, const char * why);
std::vector<rad1_matrix> load(const char * path); // nullptr for a tiny synthetic pair
bool avx2();
void fwht(float * v); // 128 values, unnormalised
void silu_up(const float * gu, float * mid, size_t width, size_t batch);

struct activations {
    std::vector<int8_t> codes;
    floats scales; // one per 128 columns
    void quantize(const float * x, size_t count);
    floats logical() const;
};

// [TAG_RAD1_BLOCKS] Check a loaded routed expert or U5 trunk before packing.
void validate_projection(rad1_matrix & m, bool down, bool trunk);

// One CPU cache entry. The exact W4NL table times 8 needs a signed ninth bit.
// 'tail' instead selects the integer approximation of Radiance's CPU tail.
struct weights {
    size_t rows, cols;
    bool gate;
    std::vector<int8_t> narrow;
    std::vector<int16_t> wide;
    floats scales;
    weights(const rad1_matrix & m, bool tail = false);
    void project(const activations & a, float * out, size_t batch, bool fast, bool verify = false) const;
    size_t size() const { return narrow.size() + 2 * wide.size() + 4 * scales.size(); }
};

// Host mirrors for the diagnostic HIP kernels, before the final BF16 store.
floats trellis_wave(const weights & w, const activations & a, bool donor_bias);
void round_bf16(floats & x);
floats hip_input(size_t cols, int test);

// Layout consumed by both CPU tail and HIP. One matrix per instance.
struct device_weights {
    bytes codes, scales;
    explicit device_weights(const rad1_matrix & m);
};

#ifdef RAD1_QWEN38_UPSTREAM
floats upstream_decode(const rad1_matrix & m);
void upstream_project(const device_weights & w, bool gate, size_t rows, size_t cols,
                      const activations & a, float * out, size_t batch);
#endif

} // namespace q38
