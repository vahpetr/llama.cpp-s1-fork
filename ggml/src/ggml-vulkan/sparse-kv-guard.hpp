#pragma once

#include <cstdint>
#include <istream>
#include <sstream>
#include <string>

// Private to the s1 sparse allocator. Keep the same FREEPLUS definition and
// host floors as scripts/bench/runbook-guard.sh. A positive MemAvailable must
// cover this transaction and max(one step, configured reserve). Host-only
// copies count against host headroom, not the device GTT allocation.
inline const char * ggml_vk_sparse_kv_admission(std::istream & mem, std::istream & psi, std::istream & gtt,
                                                const char * bar, uint64_t bytes, uint64_t step,
                                                const char * reserve_mib = nullptr, uint64_t host_copy = 0) {
    uint64_t reserve = 0;
    if (reserve_mib) {
        if (!*reserve_mib) { return "missing RAM reserve"; }
        for (; *reserve_mib; ++reserve_mib) {
            const char c = *reserve_mib;
            if (c < '0' || c > '9' || reserve > ((UINT64_MAX >> 20) - (c - '0'))/10) {
                return "invalid RAM reserve";
            }
            reserve = reserve*10 + (c - '0');
        }
        reserve <<= 20;
    }
    uint64_t limit = 0, used = 0;
    if (!bar || !*bar) {
        return "missing GTT limit";
    }
    for (; *bar; ++bar) {
        if (*bar < '0' || *bar > '9' || limit > ((UINT64_MAX >> 20) - (*bar - '0'))/10) {
            return "invalid GTT limit";
        }
        limit = limit*10 + (*bar - '0');
    }
    if (!limit || !(gtt >> used) || !(gtt >> std::ws).eof() || bytes > (limit << 20) || used > (limit << 20) - bytes) {
        return "GTT";
    }
    std::string line;
    double full = -1;
    while (std::getline(psi, line)) {
        if (line.compare(0, 11, "full avg10=") == 0) {
            std::istringstream value(line.substr(11));
            if (!(value >> full) || value.peek() != ' ') {
                return "invalid PSI";
            }
            break;
        }
    }
    if (!(full >= 0 && full < 15.0)) {
        return "PSI";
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
            if ((mask & (1u << i)) || !(value >> name >> values[i] >> unit) ||
                    name != names[i] || unit != "kB" || values[i] > (UINT64_MAX >> 12)) {
                return "invalid meminfo";
            }
            mask |= 1u << i;
        }
    }
    if (mask != 63) {
        return "incomplete meminfo";
    }
    if (values[4] < 8192*1024) {
        return "SwapFree";
    }
    if (host_copy > UINT64_MAX - bytes) { return "invalid host copy"; }
    bytes += host_copy;
    const uint64_t freeplus = (values[0] + values[1] + values[2] + values[3]) << 10;
    if (freeplus < bytes || freeplus - bytes < (6144ULL << 20)) {
        return "FREEPLUS";
    }
    const uint64_t available = values[5] << 10;
    if (available < bytes || available - bytes < step || available - bytes < reserve) {
        return "MemAvailable";
    }
    return nullptr;
}
