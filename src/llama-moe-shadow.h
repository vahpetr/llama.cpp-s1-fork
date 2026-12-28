#pragma once

#include "llama-moe-banks.h"
#include "llama-moe-lru.h"

#include <bitset>
#include <locale>
#include <sstream>

namespace {

// [TAG_MOE_SHADOW_BANKS] CPU metadata only. Never copy a live LRU: its slot
// pointers refer to tensors. No token, expert, layer or slot IDs in the report.
class moe_bank_shadow {
    using fill = moe_cache_lru::fill;
    using layout = llama_moe_banks::layout;
    using part = llama_moe_banks::part;

    static constexpr int layers = 40, experts = 384, width = 6, max_ids = 32*width;
    static constexpr uint64_t stride = 16404480;
    static constexpr int phases = 5, rounds = 19; // PP2, PPn + 8 TG1, PPn + 8 TG1
    static constexpr int sizes[] = {16, 32, 48, 64};

    struct counters {
        uint64_t hits = 0, first = 0, reload = 0, runs = 0;

        uint64_t bytes() const { return (first + reload)*stride; }

        void put(std::ostream & out) const {
            out << '[' << hits << ',' << first << ',' << reload << ',' << bytes() << ','
                << hits*1000000/(hits + first + reload) << ',' << runs << ']';
        }
    };

    struct group_stats {
        std::array<counters, phases> counts;
        std::bitset<layers*experts> loaded;

        void add(int phase, int il, size_t hits, const std::vector<fill> & fills) {
            counters & c = counts[phase];
            c.hits += hits;
            for (size_t i = 0; i < fills.size(); ++i) {
                const auto & f = fills[i];
                const size_t key = il*experts + f.expert;
                if (loaded[key]) {
                    ++c.reload;
                } else {
                    loaded.set(key);
                    ++c.first;
                }
                if (!i || f.expert != fills[i-1].expert + 1 || f.slot != fills[i-1].slot + 1) ++c.runs;
            }
        }
    };

    struct bank {
        moe_cache_lru lru;
        std::vector<int32_t> slots;
        group_stats stats;

        void init(const part & p) {
            lru.init(layers, experts, p.slots);
            lru.uniq.reserve(max_ids);
            lru.misses.reserve(max_ids);
            slots.assign(p.count*experts, lru.empty);
            for (int i = 0; i < p.count; ++i) lru.slot_map[p.first + i] = slots.data() + i*experts;
        }
    };
    struct scenario {
        std::vector<part> parts;
        std::vector<bank> banks;
        std::array<int, layers> group;
    };

    std::array<scenario, 4> simulations;
    std::vector<group_stats> actual;
    std::vector<fill> fills, cpu;
    int live = -1, calls = 0, pp = 0;
    bool valid = true;

    static bool equal(const std::vector<fill> & a, const std::vector<fill> & b) {
        return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](const fill & x, const fill & y) {
            return x.expert == y.expert && x.slot == y.slot;
        });
    }

    bool observe(int il, int ig, int64_t n, const std::vector<int32_t> & ids, size_t hits,
                 const std::vector<fill> & issued, size_t bytes) {
        const int round = calls/layers;
        if (round >= rounds || il != calls%layers || n < 1 || n > 32 || ids.size() != size_t(n)*width ||
            simulations[live].group[il] != ig || bytes != issued.size()*stride ||
            std::any_of(ids.begin(), ids.end(), [](int32_t e) { return e < 0 || e >= experts; })) return false;

        if (calls == layers && n >= 8) pp = int(n);
        const int phase = round == 0 ? 0 : round == 1 ? 1 : round <= 9 ? 2 : round == 10 ? 3 : 4;
        if (n != (phase == 0 ? 2 : phase%2 ? pp : 1)) return false;

        const auto none = [](size_t) -> size_t { return 0; };
        for (size_t s = 0; s < simulations.size(); ++s) {
            scenario & sim = simulations[s];
            bank & b = sim.banks[sim.group[il]];
            size_t h;
            if (!b.lru.plan(il, ids.data(), ids.size(), n, width, 0, none, fills, cpu, h) ||
                    !cpu.empty() || h + fills.size() != b.lru.uniq.size()) return false;
            if (int(s) == live && (h != hits || !equal(fills, issued))) return false;
            b.stats.add(phase, il, h, fills);
        }
        actual[ig].add(phase, il, hits, issued);
        ++calls;
        return true;
    }

    void write(std::ostream & out, int s, bool real) const {
        const scenario & sim = simulations[s];
        out << '[' << sizes[s] << ",[";
        for (size_t i = 0; i < sim.parts.size(); ++i) {
            const auto & p = sim.parts[i];
            const auto & stats = real ? actual[i] : sim.banks[i].stats;
            if (i) out << ',';
            out << '[' << p.count << ',' << p.slots;
            for (const auto & c : stats.counts) {
                out << ',';
                c.put(out);
            }
            out << ']';
        }
        out << "]]";
    }

public:
    moe_bank_shadow(const moe_bank_shadow &) = delete;
    moe_bank_shadow & operator=(const moe_bank_shadow &) = delete;

    moe_bank_shadow(layout g, const std::vector<part> & placed) {
        if (g.n_layer != layers || g.n_expert != experts || g.n_used != width || g.n_zero || g.n_scalar ||
            g.limit != (4095ull << 20) || g.strides != std::vector<uint64_t>{5068800,5068800,6266880}) {
            throw std::invalid_argument("invalid MoE bank shadow layout");
        }
        const uint64_t budget = g.budget;
        for (size_t i = 0; i < simulations.size(); ++i) {
            scenario & sim = simulations[i];
            g.budget = uint64_t(sizes[i]) << 30;
            sim.parts = llama_moe_banks::plan(g);
            if (budget == g.budget) {
                live = int(i);
                if (placed.size() != sim.parts.size() ||
                    !std::equal(placed.begin(), placed.end(), sim.parts.begin(), [](const part & a, const part & b) {
                        return a.first == b.first && a.count == b.count && a.slots == b.slots;
                    })) throw std::invalid_argument("invalid MoE bank shadow placement");
            }
            sim.banks.resize(sim.parts.size());
            for (size_t j = 0; j < sim.parts.size(); ++j) {
                const part & p = sim.parts[j];
                if (p.slots < max_ids) throw std::invalid_argument("small MoE shadow bank");
                sim.banks[j].init(p);
                std::fill_n(sim.group.begin() + p.first, p.count, int(j));
            }
        }
        if (live < 0) throw std::invalid_argument("invalid MoE bank shadow size");
        actual.resize(placed.size());
        fills.reserve(max_ids);
    }

    // One callback per canonical layer, after the normal upload and map update.
    // Reject the report only. Never feed an alternate decision to the cache.
    void record(int il, int ig, int64_t n, const std::vector<int32_t> & ids, size_t hits,
                const std::vector<fill> & issued, size_t bytes) {
        valid = valid && observe(il, ig, n, ids, hits, issued, bytes);
    }

    std::string report(bool ready, uint64_t direct, uint64_t hits, uint64_t misses) const {
        if (!ready || !valid || calls != layers*rounds) return "invalid";
        uint64_t h = 0, m = 0;
        for (const auto & a : actual) {
            for (const auto & c : a.counts) {
                h += c.hits;
                m += c.first + c.reload;
            }
        }
        if (h != hits || m != misses || m*stride != direct) return "invalid";
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << "{\"v\":1,\"pp\":" << pp << ",\"actual\":";
        write(out, live, true);
        out << ",\"projected\":[";
        for (size_t i = 0; i < simulations.size(); ++i) {
            if (i) out << ',';
            write(out, int(i), false);
        }
        out << "]}";
        return out ? out.str() : "invalid";
    }
};

} // namespace
