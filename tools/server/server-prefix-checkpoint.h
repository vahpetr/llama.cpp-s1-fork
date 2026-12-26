#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <vector>

// [TAG_PREFIX_CHECKPOINT] No token data, tensor pointers or persisted metadata.
// Only the eviction rule changes. Restore, validation, invalidation, spills
// and the locations of checkpoint captures remain the server's responsibility.
namespace server_prefix {

enum class mode { off, shadow, active };

inline mode parse(const char * value) {
    if (value && !std::strcmp(value, "shadow")) { return mode::shadow; }
    if (value && !std::strcmp(value, "active")) { return mode::active; }
    return mode::off;
}

inline int64_t candidate(int64_t first_user, bool disk, int64_t step) {
    // A BOS alone cannot pay for a rewind. With a disk tier the deep store
    // already handles longer initial anchors, from step (inclusive) onwards.
    return first_user > 1 && (!disk || first_user < step) ? first_user : -1;
}

struct point {
    int64_t n_tokens;
    int id_task;
    int pos_min;
    int pos_max;
};

// Deduplication happens first in the caller. Both the actual list and the
// other policy's positions go through exactly the same spacing/capacity rules.
template<class List, class Drop>
void retire(List & list, size_t cap, int64_t step, int task, int64_t pinned, int64_t keep, Drop drop) {
    int64_t last = -1;
    for (auto it = list.begin(); list.size() + 1 >= cap && it != list.end();) {
        if (it->id_task != task && last >= 0 && it->n_tokens <= last + step &&
            it->n_tokens != pinned && it->n_tokens != keep) {
            drop(*it, false);
            it = list.erase(it);
        } else {
            last = it->n_tokens;
            ++it;
        }
    }
    // [TAG_CKPT_PIN_RESTORED] Prefer the restored checkpoint even over the
    // optional anchor. Never reorder the list or trade either newest entry.
    while (list.size() >= cap) {
        auto victim = list.begin();
        if (list.size() > 1 && victim->n_tokens == pinned) { ++victim; }
        if (victim->n_tokens == keep && list.size() >= 4) {
            auto alt = std::next(victim);
            if (alt->n_tokens == pinned) { ++alt; }
            if (alt->n_tokens < std::prev(list.end(), 2)->n_tokens) { victim = alt; }
        }
        drop(*victim, true);
        list.erase(victim);
    }
}

struct comparison {
    int64_t keep = -1;
    int64_t victim = -1;
    int64_t base = 0;
    int64_t alt = 0;
    bool known = false;
};

// Simulate only the other RAM list for one prompt, and only from the
// first possible eviction. Its sole consumer is a diagnostic on the next
// prompt. A projection never authorizes a restore or a disk read.
struct ghost {
    int64_t anchor = -1;
    std::vector<point> other;

    template<class List>
    void prepare(const List & live, mode policy, int64_t keep, point next,
                 size_t cap, int64_t step, int64_t pinned) {
        if (other.empty()) {
            if (live.size() + 1 < cap || std::none_of(live.begin(), live.end(),
                    [&](const auto & c) { return c.n_tokens == keep; })) { return; }
            other.reserve(cap);
            anchor = keep;
            for (const auto & c : live) {
                other.push_back({ c.n_tokens, c.id_task, c.pos_min, c.pos_max });
            }
        }
        retire(other, cap, step, next.id_task, pinned, policy == mode::shadow ? keep : -1, [](auto &, bool) {});
        other.push_back(next);
    }

    template<class List>
    comparison compare(const List & live, mode policy, int next, int threshold, bool disk, int64_t step) const {
        comparison r;
        if (other.empty()) { return r; }
        const auto contains = [](const auto & list, int64_t n) {
            return std::any_of(list.begin(), list.end(), [&](const auto & c) { return c.n_tokens == n; });
        };
        // Both arms start from the same incoming state. Report only an
        // actual difference, even when capture happened repeatedly.
        auto project = [&](const auto & base, const auto & alt) {
            if (contains(base, anchor) || !contains(alt, anchor)) { return; }
            r.keep = anchor;
            auto a = alt.begin();
            for (const auto & c : base) {
                while (a != alt.end() && a->n_tokens < c.n_tokens) { ++a; }
                if (a == alt.end() || a->n_tokens != c.n_tokens) { r.victim = c.n_tokens; }
            }
            r.known = true;
            auto rewind = [&](const auto & list) -> int64_t {
                // Same text-only guards and effective position as the live selector.
                // When either arm could go deeper on disk the RAM comparison is
                // incomplete. Never attribute those positions as a gain or loss.
                for (auto it = list.rbegin(); it != list.rend(); ++it) {
                    if (it->pos_max > next || !(it->pos_min < threshold || it->pos_min == 0)) { continue; }
                    if (it->n_tokens > next || (disk && next - it->n_tokens > step)) { r.known = false; }
                    return std::min<int64_t>(it->n_tokens, std::min(next, std::max(it->pos_min + 1, it->pos_max)));
                }
                if (disk && next + 1LL > step) { r.known = false; }
                return 0;
            };
            r.base = rewind(base);
            r.alt = rewind(alt);
        };
        if (policy == mode::active) { project(other, live); }
        else { project(live, other); }
        return r;
    }
};

} // namespace server_prefix
