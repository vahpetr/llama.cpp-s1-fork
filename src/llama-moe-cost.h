#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

// [TAG_MOE_CACHE_COST] Compare eviction candidates by direct read cost.
// The only measured quantity is worker service time for a complete direct read
// of one expert. No credit for upload time, page faults, or overlapping batches.
namespace llama_moe_cost {

enum class mode { off, shadow, active };

inline mode parse(const char * value) {
    if (!value || !*value || !strcmp(value, "off")) return mode::off;
    if (!strcmp(value, "shadow")) return mode::shadow;
    if (!strcmp(value, "active")) return mode::active;
    throw std::invalid_argument("invalid LLAMA_MOE_CACHE_COST mode");
}

constexpr int64_t max_us = 60000000;
constexpr int64_t ttl_us = 120000000;
constexpr size_t max_keys = 524288;

template<class Clock, class Read>
bool timed(Clock now, Read read, uint32_t & elapsed) {
    const int64_t start = now();
    const bool success = read();
    const int64_t end = now();
    elapsed = success && start >= 0 && end > start && end - start <= max_us ? uint32_t(end - start) : 0;
    return success;
}

struct charge {
    uint64_t bytes = 0;
    uint32_t us = 0;
    bool valid = true;

    void add(uint64_t n, uint32_t dt) {
        if (!n || !dt || n > UINT64_MAX - bytes || dt > max_us - us) {
            valid = false;
            return;
        }
        bytes += n;
        us += dt;
    }

    uint32_t complete(uint64_t expected) const {
        return valid && expected && bytes == expected ? us : 0;
    }
};

struct history {
    struct reading { int64_t at; uint32_t us; };
    std::array<reading, 3> samples = {};

    void record(int64_t at, uint32_t us) {
        if (at < 0 || !us || us > max_us || at < samples[2].at) {
            samples = {};
            return;
        }
        samples = {{samples[1], samples[2], {at, us}}};
    }

    bool fresh(int64_t now) const {
        return samples[0].us && now >= samples[2].at && now - samples[0].at <= ttl_us;
    }

    bool dearer(const history & other, int64_t now) const {
        if (!fresh(now) || !other.fresh(now)) return false;
        uint32_t least = UINT32_MAX;
        uint32_t most = 0;
        for (size_t i = 0; i < samples.size(); ++i) {
            least = std::min(least, samples[i].us);
            most = std::max(most, other.samples[i].us);
        }
        return least > 2ull*most + 50;
    }
};

struct controller {
    mode policy = mode::off;
    std::vector<history> costs;
    uint64_t bytes = 0;
    int64_t start = 0;
    // [TAG_MOE_MULTI_VICTIM] Plan bounded sets of misses before replacing any slot.
    static constexpr size_t limit = 8;
    size_t count = 0;
    std::array<int32_t, limit> baseline = {};
    std::array<int32_t, limit> proposed = {};

    void init(mode m, size_t keys, uint64_t size) {
        if (!keys || keys > max_keys || !size) throw std::invalid_argument("invalid MoE cost geometry");
        policy = m;
        bytes = size;
        if (policy != mode::off) costs.resize(keys);
    }

    void begin(int64_t now) {
        start = now;
        count = 0;
    }

    int32_t slot(size_t i) const {
        return policy == mode::active ? proposed[i] : baseline[i];
    }

    // Only the chosen heads advance. The ordinary inserts would also be
    // selected, so they cannot affect the order of the remaining candidates.
    template<class Lru>
    bool plan(const Lru & lru, int32_t il) {
        const size_t n = lru.misses.size();
        if (policy == mode::off || lru.n_filled != lru.n_slots || !n || n > limit) return false;
        int32_t cursor[Lru::n_class];
        std::copy_n(lru.head, Lru::n_class, cursor);
        for (size_t i = 0; i < n; ++i) {
            const int32_t s = lru.victim(il, cursor);
            if (lru.key_of[s] < 0) return false;
            baseline[i] = proposed[i] = s;
            cursor[lru.list_of[s]] = lru.next[s];
        }
        count = n;
        auto age = [&](int32_t k) { return lru.clock[lru.key_layer(k)] - lru.last_use[k]; };
        auto joined = [&](size_t i, int32_t a, int32_t b) {
            return lru.misses[i+1] - lru.misses[i] == 1 && b - a == 1;
        };
        // Reserve every ordinary destination, all hits and each earlier
        // alternative. Preserve the exact boundaries of all upload runs.
        for (size_t i = 0; i < n; ++i) {
            const int32_t s = baseline[i];
            const int32_t a = lru.key_of[s];
            const int64_t d = age(a);
            if (d < 2 || d > 256 || !costs[a].fresh(start)) continue;
            if ((i && joined(i-1, baseline[i-1], s)) ||
                    (i+1 < n && joined(i, s, baseline[i+1]))) continue;
            int budget = 8;
            for (int32_t t = lru.next[s]; t >= 0 && budget-- > 0; t = lru.next[t]) {
                const int32_t b = lru.key_of[t];
                if (b < 0 || lru.is_selected(il, b) ||
                        std::find(baseline.begin(), baseline.begin()+n, t) != baseline.begin()+n ||
                        std::find(proposed.begin(), proposed.begin()+i, t) != proposed.begin()+i) continue;
                if ((i && joined(i-1, proposed[i-1], t)) ||
                        (i+1 < n && joined(i, t, baseline[i+1]))) continue;
                const int64_t other = age(b);
                if (other < 2 || other < d - d/4 || other > d || !costs[a].dearer(costs[b], start)) continue;
                proposed[i] = t;
                break;
            }
        }
        return true;
    }
};

// Optional numeric companion to MCT1. No names, paths, prompts, token IDs, or
// text from the request. An absent END or a failed reader invalidates replay.
struct journal {
    FILE * file = nullptr;
    uint64_t count = 0;
    bool valid = true;

    ~journal() {
        if (file) {
            if (valid && !ferror(file)) fprintf(file, "END %llu\n", (unsigned long long) count);
            fclose(file);
        }
    }

    void open(const char * path, mode policy, size_t groups) {
        file = fopen(path, "wbx");
        if (!file) throw std::runtime_error("cannot create new synthetic MoE cost trace");
        fprintf(file, "MCOST2 %d %zu\n", int(policy), groups);
    }

    void group(size_t ig, int32_t slots, uint64_t bytes) {
        fprintf(file, "G %zu %d %llu\n", ig, slots, (unsigned long long) bytes);
    }

    template<class Lru, class Fills>
    void finish(controller & ctl, const Lru & lru, int32_t il, int32_t ig, int64_t n_tokens, size_t hits,
                const Fills & fills, const std::vector<charge> & work, int64_t now) {
        if (file) {
            fprintf(file, "R %llu %d %d %lld %zu %zu %lld %lld\n",
                    (unsigned long long) count++, il, ig, (long long) n_tokens, hits, fills.size(),
                    (long long) ctl.start, (long long) now);
        }
        for (size_t i = 0; i < fills.size(); ++i) {
            const auto & f = fills[i];
            // Charge a run to its first row. Never train per-key costs with
            // a merged read or a multi-token sample.
            auto joined = [&](size_t j) {
                return fills[j+1].expert - fills[j].expert == 1 && fills[j+1].slot - fills[j].slot == 1;
            };
            size_t rows = i && joined(i-1) ? 0 : 1;
            if (rows) while (i+rows < fills.size() && joined(i+rows-1)) ++rows;
            const uint32_t us = rows && ctl.bytes <= UINT64_MAX/rows && i < work.size() && now >= ctl.start
                              ? work[i].complete(ctl.bytes*rows) : 0;
            ctl.costs[lru.make_key(il, f.expert)].record(now, rows == 1 && n_tokens == 1 ? us : 0);
            if (file) fprintf(file, "F %d %d %d %d %u\n", f.expert, f.slot,
                              i < ctl.count ? ctl.baseline[i] : f.slot, i < ctl.count ? ctl.proposed[i] : f.slot, us);
        }
    }
};

} // namespace llama_moe_cost
