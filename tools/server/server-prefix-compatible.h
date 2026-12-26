#pragma once

#include "server-cache-cost.h"
#include "server-prefix-checkpoint.h"
#include "../../ggml/src/ggml-vulkan/sparse-kv-guard.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <list>
#include <new>
#include <utility>

// [TAG_COMPATIBLE_PREFIX] One opportunity while the original KV is still live.
// No tokens, model names, persisted identifiers, extra splits or tensor copies.
namespace server_compatible {

using server_prefix::mode;

inline size_t budget(const char * value) {
    if (!value || *value < '1' || *value > '9') { return 0; }
    constexpr size_t maximum = std::numeric_limits<size_t>::max() >> 20;
    size_t n = 0;
    for (; *value; ++value) {
        if (*value < '0' || *value > '9' || n > (maximum - size_t(*value - '0')) / 10) { return 0; }
        n = n*10 + (*value - '0');
    }
    return n << 20;
}

// Keep the host floors of the allocator, even though the node itself is
// retained on the host. On UMA a failed reading must never authorize extra
// RAM. Only a host allocation can be needed for a replacement node.
// This adds no GTT bytes or reservation. The normal allocator checks
// its own future growth independently.
inline bool room(std::istream & mem, std::istream & psi, std::istream & gtt,
                 const char * bar, size_t bytes, const char * reserve = nullptr) {
    if (reserve) {
        return bytes && !ggml_vk_sparse_kv_admission(mem, psi, gtt, bar, 0, 0, reserve, bytes);
    }
    return bytes && !ggml_vk_sparse_kv_admission(mem, psi, gtt, bar, 0, bytes);
}

// The prompt packer and the proof use exactly the same two tail boundaries.
inline int tail_rows(int batch, int ubatch) { return int(std::min<int64_t>(batch, 4LL + ubatch)); }
inline bool tail_break(int remaining, int batch, int ubatch) {
    return remaining == tail_rows(batch, ubatch) || remaining == std::min(batch, 4);
}

// For text from zero to the FIRST user there are no earlier user/pin cuts.
// A complete non-mixed physical batch ends at B, at the first tail cut, or
// at H. The final four rows must be outside the prefix. A cut already on a
// batch boundary does not create another graph. No token-count approximation.
struct shape {
    int h = 0, batch = 0, cut = 0;
    static shape plan(int n, int h, int batch, int ubatch) {
        if (h < 2 || n < 4 || h > n - 4 || batch <= 0 || batch > ubatch) { return {}; }
        const int cut = n - tail_rows(batch, ubatch);
        return {h, batch, cut > 0 && cut < h && cut % batch != 0 ? cut : 0};
    }
    bool same(shape other) const {
        return h > 0 && other.h == h && other.batch == batch && other.cut == cut;
    }
    int rows(int start) const {
        if (start < 0 || start >= h) { return 0; }
        return std::min(batch, (cut > start ? cut : h) - start);
    }
};

struct recording {
    shape plan;
    int end = 0;
    int64_t start_us = 0;
    int64_t prefix_us = 0;

    bool pending() const { return end < plan.h; }
    void graph(int pos, int rows, bool exact, int64_t start) {
        if (!exact || end != pos || rows <= 0 || rows != plan.rows(pos)) {
            *this = {};
            return;
        }
        if (end == 0) { start_us = start; }
        end += rows;
    }
    void captured(int64_t h, int64_t now) {
        if (h == plan.h && h == end && start_us > 0 && now > start_us &&
                now - start_us <= server_cost::ttl_us) {
            prefix_us = now - start_us;
        }
    }
};

// Charge what we could have avoided up to the synchronized H snapshot, not
// the whole PP and not disk IO (the normal disk path always gets first pick).
// One observation per evicted anchor. A missed opportunity has zero benefit
// but still pays for retaining the buffer. A ghost hit can reopen admission.
struct observation {
    int64_t at = 0;
    shape key;
    bool possible = false;
    int64_t prefix_us = 0, extra_us = 0, rewind_us = -1;
};

struct estimate {
    int trials = 0, hits = 0;
    server_cost::series pp, rewind, overhead;
    bool allow() const {
        if (trials < 3) { return true; } // empty budget only, collect evidence
        if (!hits) { return false; }
        if (rewind.count < 3) { return true; }
        // Use the worst measured cost of a hit and the lowest measured PP
        // benefit. Amortize actual retention work over hits AND misses.
        return (pp.low - rewind.high) * hits > overhead.sum;
    }
};

struct history {
    std::array<observation, 32> samples{};
    size_t next = 0;
    void record(observation o) {
        if (o.at <= 0 || o.key.h <= 0 || o.prefix_us <= 0 || o.prefix_us > server_cost::ttl_us ||
                o.extra_us < 0 || o.extra_us > server_cost::ttl_us ||
                o.rewind_us < -1 || o.rewind_us > server_cost::ttl_us) { return; }
        samples[next] = o;
        next = (next+1) % samples.size();
    }
    estimate value(shape key, int64_t now) const {
        estimate v;
        for (const auto & o : samples) {
            if (!key.same(o.key) || o.at > now || now - o.at > server_cost::ttl_us) { continue; }
            ++v.trials;
            v.overhead.add(o.extra_us);
            if (o.possible) {
                ++v.hits;
                v.pp.add(o.prefix_us);
                if (o.rewind_us >= 0) { v.rewind.add(o.rewind_us); }
            }
        }
        return v;
    }
};

struct opportunity {
    shape source;
    int owner = -1;
    int64_t prefix_us = 0, extra_us = 0, expires = 0;
    bool eligible(shape target, int previous, int64_t now, int matched, bool miss) const {
        return miss && owner >= 0 && owner == previous && now > 0 && now <= expires &&
                matched >= source.h && source.same(target);
    }
};

// A ghost and at most one movable list node. The ordinary list always
// chooses and retires its own victims. An offer expires before the next
// task can produce another one: two owners can never trade their state.
template<class Checkpoint>
struct lease {
    mode policy = mode::off;
    size_t limit = 0;
    recording trace;
    history recent;
    opportunity held;
    std::list<Checkpoint> buffer;
    size_t charged = 0;
    shape incoming;
    bool possible = false, selected = false;
    int64_t rewind_us = -1;
    observation result;

    void discard() {
        held = {};
        trace = {};
        buffer.clear();
        charged = 0;
        possible = selected = false;
        rewind_us = -1;
        incoming = {};
    }

    bool offer(Checkpoint & c, int task, int64_t now, size_t bytes, bool headroom) {
        if (held.owner >= 0 || trace.prefix_us <= 0 || trace.plan.h != c.n_tokens ||
                c.id_task != task || task < 0 || now <= 0) { return false; }
        held = {trace.plan, task, trace.prefix_us, 0, now + server_cost::ttl_us};
        charged = bytes;
        if (policy == mode::active && headroom && bytes && bytes <= limit && recent.value(held.source, now).allow()) {
            try {
                buffer.emplace_back(std::move(c));
            } catch (const std::bad_alloc &) {
                // No node: the ordinary recycling and eviction still apply.
            }
        }
        return true;
    }

    bool select(std::list<Checkpoint> & live, int owner, int64_t now, int depth, bool ready) {
        possible = held.eligible(incoming, owner, now, depth, ready);
        if (!possible || buffer.empty() || selected) { return false; }
        // Called only on a proven full reset, after the normal deep lookup.
        // All later positions will now be invalidated by the ordinary trim.
        live.splice(live.begin(), buffer);
        selected = true;
        return true;
    }

    void consumed(int64_t now, int actual) {
        if (held.owner >= 0 && held.expires >= now && (!selected || actual == held.source.h)) {
            result = {now, held.source, possible, held.prefix_us, held.extra_us, rewind_us};
        }
        const auto next = incoming;
        discard();
        if (actual == 0) { trace.plan = next; }
    }

    void release(bool completed) {
        if (!completed) { discard(); }
        if (completed && result.at) { recent.record(result); }
        result = {};
    }
};

} // namespace server_compatible
