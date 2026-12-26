#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

namespace server_cost {

enum class mode { off, shadow, active };

inline mode parse(const char * name) {
    if (name && !std::strcmp(name, "shadow")) { return mode::shadow; }
    if (name && !std::strcmp(name, "active")) { return mode::active; }
    return mode::off;
}

// Process-local revisions, never hashes of user input or file names. Both
// must refer to a successful real load followed by the same checkpoint rewind.
struct source {
    uint64_t entry = 0;
    uint64_t checkpoint = 0;
    int depth = -1;

    bool same(source s) const {
        return depth > 0 && entry && checkpoint &&
               depth == s.depth && entry == s.entry && checkpoint == s.checkpoint;
    }
};

struct sample {
    int64_t at;
    int size;
    int kept;
    int64_t setup_us;
    int64_t pp_us;
    int64_t load_us;
    source origin;
};

struct series {
    int count = 0;
    int64_t sum = 0, low = 0, high = 0;
    void add(int64_t t) {
        low = count ? std::min(low, t) : t;
        high = std::max(high, t);
        sum += t;
        ++count;
    }
    int64_t mean() const { return count ? sum / count : -1; }
    int64_t spread() const { return count ? high - low : -1; }
};

struct forecast {
    int ram_depth = -1, disk_depth = -1;
    series ram, disk, full, io;

    int64_t disk_us() const { return disk.count && io.count ? disk.mean() + io.mean() : -1; }
    bool profitable() const {
        // Equal physical state and an identical number of PP rows cancel the
        // common work. Charge the full observed load range plus a 5 ms margin.
        return ram_depth > 0 && ram_depth == disk_depth && ram.count >= 3 &&
               io.count >= 3 && io.low > io.spread() + 5000 && disk_us() > ram.mean();
    }
    bool choose(mode policy, source retained, source candidate, bool verified) const {
        return policy == mode::active && verified && retained.same(candidate) &&
               candidate.depth == ram_depth && profitable();
    }
};

constexpr int64_t ttl_us = 120000000;
struct history {
    std::array<sample, 32> rows{};
    size_t next = 0;

    void record(sample s) {
        if (s.at <= 0 || s.kept < 0 || s.kept >= s.size || s.pp_us <= 0 || s.pp_us > ttl_us ||
            s.setup_us < 0 || s.setup_us > ttl_us || s.load_us < 0 || s.load_us > ttl_us) { return; }
        rows[next] = s;
        next = (next + 1) % rows.size();
    }

    forecast estimate(int64_t now, int n, int live, source disk) const {
        forecast f;
        f.ram_depth = live;
        f.disk_depth = disk.depth;
        for (const auto & r : rows) {
            if (!r.at || r.at > now || now - r.at > ttl_us || n <= r.kept) { continue; }
            const int64_t rows_in = r.size - r.kept, want = n - r.kept;
            // Interpolate PP only within 1/8 of the observed row count at
            // the same depth. Setup (checkpoint restore, initial copy) is fixed.
            if (want * 8 < rows_in * 7 || want * 8 > rows_in * 9) { continue; }
            const int64_t cost = r.setup_us + r.pp_us * want / rows_in;
            if (r.kept == 0) { f.full.add(cost); }
            if (r.kept == live) { f.ram.add(cost); }
            if (r.kept == disk.depth) { f.disk.add(cost); }
            // Only exact, repeated work with the same entry supports a bypass.
            if (r.load_us && r.kept == disk.depth && r.origin.entry == disk.entry &&
                    r.origin.checkpoint == disk.checkpoint && r.size == n) { f.io.add(r.load_us); }
        }
        return f;
    }
};

struct request {
    int task = -1;
    int live = -1;
    int size = 0;
    source disk;
    int64_t wait_us = 0, save_us = 0, read_us = 0, rewind_us = 0;
    int64_t start = 0, decode = 0, first = 0;
    int64_t estimate_us = -1;
    bool bypass = false;
};

struct tracker {
    mode policy = mode::off;
    history recent;
    source retained;
    request run;

    void cancel() {
        retained = {};
        run = {};
    }
    // H must still be the same untouched first checkpoint from the actual
    // successful load. A different checkpoint at H is not interchangeable.
    void rewound(int restored, bool intact) {
        if (run.read_us) { retained = run.disk; }
        if (!intact || restored != retained.depth) { retained = {}; }
    }
    void changed(int64_t pos) {
        if (pos <= retained.depth) { retained = {}; }
    }
};

} // namespace server_cost
