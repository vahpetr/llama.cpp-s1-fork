#pragma once

#include <cstdint>
#include <istream>
#include <sstream>
#include <string>

// Private registry result shared by the Vulkan pool and the server. All sizes
// are bytes. A valid measurement can still be below one of the guard floors.
struct ggml_vk_sparse_kv_report {
    uint64_t available = 0, freeplus = 0, reserve = 0, swap = 0;
    uint64_t limit = 0, used = 0;
    uint64_t resident = 0, requested = 0, growth = 0, step = 0;
    uint64_t temporary = 0, scratch = 0;
    double psi = -1;
    const char * reason = nullptr;
    bool valid = false;
};

// Evaluate the measured and projected paths with identical floors. Device
// growth consumes UMA once. A host copy consumes host headroom only.
inline const char * ggml_vk_sparse_kv_constraint(const ggml_vk_sparse_kv_report & r, uint64_t reclaim,
                                                 uint64_t growth, uint64_t temporary) {
    if (reclaim > r.used || growth > r.limit || r.used - reclaim > r.limit - growth) {
        return "GTT";
    }
    if (!(r.psi >= 0 && r.psi < 15.0)) { return "PSI"; }
    if (r.swap < (8192ULL << 20)) { return "SwapFree"; }
    if (temporary > UINT64_MAX - growth) { return "invalid host copy"; }
    const uint64_t need = growth + temporary;
    auto room = [=](uint64_t current, uint64_t floor) {
        return reclaim <= UINT64_MAX - current && current + reclaim >= need && current + reclaim - need >= floor;
    };
    if (!room(r.freeplus, 6144ULL << 20)) { return "FREEPLUS"; }
    if (!room(r.available, r.reserve > r.step ? r.reserve : r.step)) { return "MemAvailable"; }
    return nullptr;
}

// Preflight only. The caller must re-sample after unbinding the pages.
inline bool ggml_vk_sparse_kv_fits(const ggml_vk_sparse_kv_report & r, uint64_t reclaim,
                                   uint64_t cold, uint64_t temporary) {
    return r.valid && r.step && r.limit && reclaim <= r.resident && !(reclaim % r.step) && !(cold % r.step) &&
           !ggml_vk_sparse_kv_constraint(r, reclaim, cold, temporary);
}

// Private to the s1 sparse allocator. Keep the same FREEPLUS definition and
// host floors as scripts/bench/runbook-guard.sh. A positive MemAvailable must
// cover this transaction and max(one step, configured reserve). Host-only
// copies count against host headroom, not the device GTT allocation.
inline const char * ggml_vk_sparse_kv_admission(std::istream & mem, std::istream & psi, std::istream & gtt,
                                                const char * bar, uint64_t bytes, uint64_t step,
                                                const char * reserve_mib = nullptr, uint64_t host_copy = 0,
                                                ggml_vk_sparse_kv_report * out = nullptr) {
    ggml_vk_sparse_kv_report sample;
    auto & r = out ? *out : sample;
    r = {};
    r.step = step;
    r.growth = bytes;
    r.temporary = host_copy;
    uint64_t reserve = 0;
    if (reserve_mib) {
        if (!*reserve_mib) { return r.reason = "missing RAM reserve"; }
        for (; *reserve_mib; ++reserve_mib) {
            const char c = *reserve_mib;
            if (c < '0' || c > '9' || reserve > ((UINT64_MAX >> 20) - (c - '0'))/10) {
                return r.reason = "invalid RAM reserve";
            }
            reserve = reserve*10 + (c - '0');
        }
        reserve <<= 20;
    }
    r.reserve = reserve > step ? reserve : step;
    uint64_t limit = 0;
    if (!bar || !*bar) {
        return r.reason = "missing GTT limit";
    }
    for (; *bar; ++bar) {
        if (*bar < '0' || *bar > '9' || limit > ((UINT64_MAX >> 20) - (*bar - '0'))/10) {
            return r.reason = "invalid GTT limit";
        }
        limit = limit*10 + (*bar - '0');
    }
    if (!limit) { return r.reason = "invalid GTT limit"; }
    r.limit = limit << 20;
    if ((gtt >> std::ws).peek() == '-' || !(gtt >> r.used) || !(gtt >> std::ws).eof()) {
        return r.reason = "invalid GTT";
    }
    std::string line;
    while (std::getline(psi, line)) {
        if (line.compare(0, 11, "full avg10=") == 0) {
            std::istringstream value(line.substr(11));
            if (!(value >> r.psi) || value.peek() != ' ') {
                return r.reason = "invalid PSI";
            }
            break;
        }
    }
    if (!(r.psi >= 0 && r.psi <= 100.0)) {
        return r.reason = "invalid PSI";
    }
    static const char * const names[] = { "MemFree:", "Active(file):", "Inactive(file):", "SReclaimable:",
                                          "SwapFree:", "MemAvailable:" };
    uint64_t values[6] = {};
    unsigned mask = 0;
    while (std::getline(mem, line) && mask != 63) {
        for (unsigned i = 0; i < 6; ++i) {
            if (line.compare(0, std::char_traits<char>::length(names[i]), names[i]) != 0) {
                continue;
            }
            std::istringstream value(line);
            std::string name, unit;
            if ((mask & (1u << i)) || line.find('-') != std::string::npos || !(value >> name >> values[i] >> unit) ||
                    name != names[i] || unit != "kB" || values[i] > (UINT64_MAX >> 12)) {
                return r.reason = "invalid meminfo";
            }
            mask |= 1u << i;
        }
    }
    if (mask != 63) {
        return r.reason = "incomplete meminfo";
    }
    r.swap = values[4] << 10;
    r.freeplus = (values[0] + values[1] + values[2] + values[3]) << 10;
    r.available = values[5] << 10;
    r.valid = true;
    return r.reason = ggml_vk_sparse_kv_constraint(r, 0, bytes, host_copy);
}
