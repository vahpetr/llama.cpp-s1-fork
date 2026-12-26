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
    int32_t baseline = -1;
    int32_t alternate = -1;

    void init(mode m, size_t keys, uint64_t size) {
        if (!keys || keys > max_keys || !size) throw std::invalid_argument("invalid MoE cost geometry");
        policy = m;
        bytes = size;
        if (policy != mode::off) costs.resize(keys);
    }

    void begin(int64_t now) {
        start = now;
        baseline = alternate = -1;
    }

    // One adjustment, one miss, one frequency class. Stay near the original
    // recency boundary. Never touch the current selection or an unused slot.
    template<class Lru>
    int32_t choose(const Lru & lru, int32_t il, int32_t slot) {
        if (policy == mode::off || lru.n_filled != lru.n_slots || lru.misses.size() != 1) return slot;
        const int32_t a = lru.key_of[slot];
        if (a < 0 || !costs[a].fresh(start)) return slot;
        const int64_t age = lru.clock[lru.key_layer(a)] - lru.last_use[a];
        if (age < 2 || age > 256) return slot;
        int budget = 8;
        for (int32_t s = lru.next[slot]; s >= 0 && budget-- > 0; s = lru.next[s]) {
            const int32_t b = lru.key_of[s];
            if (b < 0 || lru.is_selected(il, b)) continue;
            const int64_t other = lru.clock[lru.key_layer(b)] - lru.last_use[b];
            if (other < 2 || other < age - age/4 || other > age || !costs[a].dearer(costs[b], start)) continue;
            baseline = slot;
            alternate = s;
            return policy == mode::active ? s : slot;
        }
        return slot;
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
        fprintf(file, "MCOST1 %d %zu\n", int(policy), groups);
    }

    void group(size_t ig, int32_t slots, uint64_t bytes) {
        fprintf(file, "G %zu %d %llu\n", ig, slots, (unsigned long long) bytes);
    }

    template<class Lru, class Fills>
    void finish(controller & ctl, const Lru & lru, int32_t il, int32_t ig, int64_t n_tokens, size_t hits,
                const Fills & fills, const std::vector<charge> & work, int64_t now) {
        if (file) {
            fprintf(file, "R %llu %d %d %lld %zu %zu %lld %lld %d %d\n",
                    (unsigned long long) count++, il, ig, (long long) n_tokens, hits, fills.size(),
                    (long long) ctl.start, (long long) now, ctl.baseline, ctl.alternate);
        }
        for (size_t i = 0; i < fills.size(); ++i) {
            const auto & f = fills[i];
            const uint32_t us = n_tokens == 1 && i < work.size() && now >= ctl.start ? work[i].complete(ctl.bytes) : 0;
            ctl.costs[lru.make_key(il, f.expert)].record(now, us);
            if (file) fprintf(file, "F %d %d %u\n", f.expert, f.slot, us);
        }
    }
};

} // namespace llama_moe_cost
