// [TAG_RAD1_GPU] DIAG 0615. Host policy for bounded Flash-Next expert pairs.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace q38 {

// [TAG_RAD1_GPU_TUNE] The alternate route enters once every three runs,
// after two passes on A. The cache survives across independent sequences.
inline bool alternate_run(int run) { return run%3 == 0; }

// [TAG_RAD1_GPU_BATCH] DIAG 0617. ABBAAB or its inverse. Each arm gets
// one initial pass followed by two warm passes in opposite orders.
inline int paired_batch(int initial, int run) {
    return (run-1)%4 == 1 || (run-1)%4 == 2 ? 17-initial : initial;
}

struct route_summary {
    uint64_t hash = 14695981039346656037ull;
    size_t unique = 0, cumulative = 0;

    // ids is layer-major, then token-major, then rank-major. Count logical
    // (layer, expert) keys including the protected BF16 pairs.
    route_summary(const std::vector<int> & ids, size_t depth, size_t choices, std::vector<uint8_t> & seen) {
        if (!depth || !choices || ids.empty() || ids.size()%depth || seen.size() != depth*choices) {
            throw std::invalid_argument("invalid route dimensions");
        }
        std::vector<uint8_t> current(seen.size());
        const size_t stride = ids.size()/depth;
        for (size_t j = 0; j < ids.size(); ++j) {
            if (ids[j] < 0 || size_t(ids[j]) >= choices) {
                throw std::invalid_argument("invalid logical route ID");
            }
            const size_t key = (j/stride)*choices+ids[j];
            hash = (hash^key)*1099511628211ull;
            unique += !current[key];
            current[key] = seen[key] = 1;
        }
        cumulative = std::count(seen.begin(),seen.end(),uint8_t(1));
    }
};

// Every finite BF16 router vector has exactly one ID at each rank.
// Count better IDs independently, preserving the reference's tie break.
#if defined(__HIP__) || defined(__HIPCC__)
__host__ __device__
#endif
inline int router_rank(const float * logits, int count, int i, int top) {
    int rank = 0;
    const float x = logits[i];
    for (int j = 0; j < count && rank < top; ++j) {
        rank += logits[j] > x || (logits[j] == x && j < i);
    }
    return rank;
}

struct pair_cache {
    struct result {
        int index;
        bool hit;
    };

    // At 128 slots, a 48-layer LRU sweep evicts every packed pair before
    // its next use on decode. Instead, keep frequently reused keys
    // plus an LRU window of at least one route for the rest. The latter
    // can cover all visits to one layer on short, layer-major prompts.
    pair_cache(int slots, int layers, int choices, int top, int prompt)
        : entries(slots), index(layers*choices,-1), visits(layers*choices) {
        if (slots < top || top <= 0 || !prompt) {
            throw std::invalid_argument("insufficient expert pair slots");
        }
        if (slots < layers*top) {
            hot = slots-std::min(top*prompt,std::max(top,slots/2));
        }
    }

    // Pin admitted keys through the current layer. LRU cannot recycle a
    // selected pointer before its use, since the window holds >= top keys.
    void begin_layer() { pinned = stamp; }

    result acquire(int key) {
        int & here = index.at(key);
        ++visits[key];
        const bool hit = here >= 0;
        if (!hit) {
            int victim = -1;
            uint32_t minimum = visits[key];
            for (int i = 0; i < hot; ++i) {
                const auto & e = entries[i];
                if (e.key < 0) {
                    victim = i;
                    break;
                }
                if (e.used <= pinned && visits[e.key] < minimum) {
                    minimum = visits[e.key];
                    victim = i;
                }
            }
            if (victim < 0) {
                auto it = std::min_element(entries.begin()+hot,entries.end(),[](auto & a, auto & b) {
                    return a.used < b.used;
                });
                victim = int(it-entries.begin());
            }
            auto & old = entries[victim];
            if (old.key >= 0) {
                index[old.key] = -1;
            }
            old.key = key;
            here = victim;
        }
        entries[here].used = ++stamp;
        return {here,hit};
    }

private:
    struct slot {
        int key = -1;
        size_t used = 0;
    };
    std::vector<slot> entries;
    std::vector<int> index;
    std::vector<uint32_t> visits;
    int hot = 0;
    size_t stamp = 0, pinned = 0;
};

} // namespace q38
