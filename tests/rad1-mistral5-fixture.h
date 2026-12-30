// [TAG_RAD1_CPU] Deterministic rows shared by the standalone GDP checks.
#pragma once

#include "rad1-mistral5.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>

namespace rad1_m5 {

inline rad1_matrix load(const char * path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open Mistral 5 Nano RAD1");
    }
    auto matrices = load_rad1(input, "mistrallarge5", {weight_name});
    return std::move(matrices.at(0));
}

inline std::vector<float> activations(size_t batch) {
    std::vector<float> x(k*batch);
    uint32_t state = 0x7f37a95bu;
    for (float & v : x) {
        state = 1664525u*state + 1013904223u;
        v = float(int(state >> 16) - 32768)/32768.0f;
    }
    // A half-integer tie, an all-zero group and an impulse across a group boundary.
    std::fill_n(x.begin(), 3*group, 0.0f);
    x[0] = 63.75f;
    x[1] = 63.25f;
    x[2*group] = -1.0f;
    return x;
}

} // namespace rad1_m5
