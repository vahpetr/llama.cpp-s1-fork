#pragma once

#include "llama-moe-banks.h"
#include "llama-moe-lru.h"

#include <array>
#include <bitset>
#include <ctime>
#include <locale>
#include <sstream>
#include <string>

namespace {

// [TAG_MOE_RETENTION] The live policy and the audit have separate switches.
// Neither is a replacement for the existing bank-size or cost diagnostics.
struct moe_policy_options {
    enum class mode { lru = 0, normal = 128, medium = 512, extended = 1024 };
    static constexpr mode modes[] = {mode::normal, mode::medium, mode::extended, mode::lru};
    bool enabled = false;
    mode active = mode::normal;
    int pp = 0;
    int requests = 0;

    // Choose once per callback. The default instantiation keeps the original
    // use(), including its FMA, and the device tables never change.
    template<typename F>
    static bool plan(mode m, moe_cache_lru & cache, int il, const std::vector<int32_t> & ids,
                     int64_t n, int used, int zero, F && n_cpu,
                     std::vector<moe_cache_lru::fill> & issued, std::vector<moe_cache_lru::fill> & cpu,
                     size_t & hits, llama_moe_cost::controller * cost = nullptr) {
        if (m == mode::normal) {
            return cache.plan(il, ids.data(), ids.size(), n, used, zero, n_cpu, issued, cpu, hits, cost);
        }
        if (zero || cost) throw std::invalid_argument("invalid MoE retention split");
        auto update = [&](int layer, int key) {
            if (m == mode::lru) {
                cache.crf[key] = 1.0f; // one list in batch promotion order
            } else {
                const int64_t elapsed = cache.clock[layer] - cache.last_use[key];
                cache.crf[key] = std::fma(cache.crf[key], std::exp2(-elapsed/float(int(m))), 1.0f);
            }
            cache.last_use[key] = cache.clock[layer];
        };
        return cache.plan(il, ids.data(), ids.size(), n, used, zero, n_cpu, issued, cpu, hits, cost, update);
    }

    static const char * name(mode m) {
        switch (m) {
            case mode::normal:   return "128";
            case mode::medium:   return "512";
            case mode::extended: return "1024";
            case mode::lru:      return "lru";
        }
        throw std::invalid_argument("invalid MoE retention policy");
    }

    static moe_policy_options parse(const char * policy, const char * audit) {
        moe_policy_options p;
        p.enabled = policy || audit;
        if (policy) {
            bool found = false;
            for (mode m : modes) {
                if (!strcmp(policy, name(m))) {
                    p.active = m;
                    found = true;
                }
            }
            if (!found) throw std::invalid_argument("invalid MoE retention policy");
        }
        if (audit) {
            for (int n : {8, 16, 32, 64, 128, 256, 512, 1024, 1536, 2048, 3072, 4096}) {
                for (int k = 1; k <= (n <= 128 ? 2 : 1); ++k) {
                    if (std::to_string(n) + "x" + std::to_string(k) == audit) {
                        p.pp = n;
                        p.requests = k;
                        return p;
                    }
                }
            }
            throw std::invalid_argument("invalid MoE policy audit shape");
        }
        return p;
    }

    int chunks() const { return (pp + 31)/32; }
    int rounds() const { return 1 + requests*(chunks() + 8); }
    int phase(int round, int64_t n) const {
        if (round == 0) return n == 2 ? 0 : -1;
        if (round < 0 || round >= rounds()) return -1;
        const int steps = chunks() + 8;
        const int request = (round - 1)/steps;
        const bool prefill = (round - 1)%steps < chunks();
        if (n != (prefill ? std::min(pp, 32) : 1)) return -1;
        return 2*request + (prefill ? 1 : 2);
    }

    static void validate(const llama_moe_banks::layout & g, const std::vector<llama_moe_banks::part> & parts) {
        if (g.n_layer != 40 || g.n_expert != 384 || g.n_used != 6 || g.n_zero || g.n_scalar ||
            g.limit != (4095ull << 20) || g.budget != (64ull << 30) ||
            g.strides != std::vector<uint64_t>{5068800,5068800,6266880} || parts.size() != 7) {
            throw std::invalid_argument("invalid MoE retention layout");
        }
        int first = 0;
        for (size_t i = 0; i < parts.size(); ++i) {
            const auto & p = parts[i];
            if (p.first != first || p.count != (i < 5 ? 6 : 5) || p.slots != (i < 3 ? 598 : 597)) {
                throw std::invalid_argument("invalid MoE retention placement");
            }
            first += p.count;
        }
    }
};

// Only the normal host callback sees the device tensor. This observer is
// passed the synchronized selection and checks the issued fills after upload.
class moe_policy_shadow {
    using fill = moe_cache_lru::fill;
    using part = llama_moe_banks::part;
    static constexpr int layers = 40, experts = 384, width = 6, max_ids = width*32;
    static constexpr uint64_t stride = 16404480;

    struct totals {
        struct counter {
            uint64_t hit = 0, first = 0, reload = 0, runs = 0;
        };
        std::array<counter, 5> phase;
        std::bitset<layers*experts> loaded;

        void add(int phase_id, int il, size_t hits, const std::vector<fill> & fills) {
            counter & a = phase[phase_id];
            a.hit += hits;
            for (size_t i = 0; i < fills.size(); ++i) {
                const auto f = fills[i];
                const size_t key = il*experts + f.expert;
                if (loaded.test(key)) ++a.reload;
                else ++a.first;
                loaded.set(key);
                if (!i || f.expert != fills[i-1].expert + 1 || f.slot != fills[i-1].slot + 1) ++a.runs;
            }
        }

        void write(std::ostream & out, int count) const {
            out << '[';
            for (int i = 0; i < count; ++i) {
                const counter & a = phase[i];
                if (i) out << ',';
                out << '[' << a.hit << ',' << a.first << ',' << a.reload << ','
                    << (a.first + a.reload)*stride << ',' << a.runs << ']';
            }
            out << ']';
        }
    };

    struct bank {
        moe_cache_lru lru;
        std::vector<int32_t> slots;

        void init(const part & p) {
            // Local layer indices retain the same list order, age and clocks.
            lru.init(p.count, experts, p.slots);
            lru.uniq.reserve(max_ids);
            lru.misses.reserve(max_ids);
            slots.assign(p.count*experts, lru.empty);
            for (int j = 0; j < p.count; ++j) lru.slot_map[j] = slots.data() + j*experts;
        }
    };
    struct scenario {
        std::array<bank, 7> banks;
        totals stats;
    };

    moe_policy_options options;
    std::array<scenario, 4> simulations;
    std::array<int, layers> group;
    std::array<int, layers> local;
    totals actual;
    std::vector<fill> fills, cpu;
    int calls = 0;
    uint64_t cpu_ns = 0, max_cpu_ns = 0;
    bool valid = true;

    static bool thread_time(uint64_t & ns) {
#if defined(__linux__) && defined(CLOCK_THREAD_CPUTIME_ID)
        struct timespec t;
        if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t) != 0) return false;
        ns = uint64_t(t.tv_sec)*1000000000 + t.tv_nsec;
        return true;
#else
        (void) ns;
        return false;
#endif
    }

    bool observe(int il, int ig, int64_t n, const std::vector<int32_t> & ids,
                 size_t hits, const std::vector<fill> & issued, size_t bytes) {
        const int phase = options.phase(calls/layers, n);
        if (phase < 0 || il != calls%layers || ig != group[il] || ids.size() != size_t(n)*width ||
            issued.size() > ids.size() || bytes != issued.size()*stride ||
            std::any_of(ids.begin(), ids.end(), [](int32_t e) { return e < 0 || e >= experts; })) return false;

        for (size_t i = 0; i < simulations.size(); ++i) {
            scenario & sim = simulations[i];
            auto & lru = sim.banks[ig].lru;
            size_t h;
            if (!options.plan(options.modes[i], lru, local[il], ids, n, width, 0,
                              [](size_t) -> size_t { return 0; }, fills, cpu, h) ||
                    !cpu.empty() || h + fills.size() != lru.uniq.size()) return false;
            if (options.active == options.modes[i] && (h != hits || fills.size() != issued.size() ||
                    !std::equal(fills.begin(), fills.end(), issued.begin(), [](const fill & a, const fill & b) {
                        return a.expert == b.expert && a.slot == b.slot;
                    }))) return false;
            sim.stats.add(phase, il, h, fills);
        }
        actual.add(phase, il, hits, issued);
        ++calls;
        return true;
    }

public:
    moe_policy_shadow(const moe_policy_shadow &) = delete;
    moe_policy_shadow & operator=(const moe_policy_shadow &) = delete;

    moe_policy_shadow(const moe_policy_options & opts, const llama_moe_banks::layout & g,
                      const std::vector<part> & parts) : options(opts) {
        if (!opts.pp || !opts.requests) throw std::invalid_argument("missing MoE policy audit shape");
        moe_policy_options::validate(g, parts);
        for (size_t i = 0; i < parts.size(); ++i) {
            const part & p = parts[i];
            for (int j = 0; j < p.count; ++j) {
                group[p.first + j] = int(i);
                local[p.first + j] = j;
            }
            for (auto & sim : simulations) sim.banks[i].init(p);
        }
        fills.reserve(max_ids);
    }

    void record(int il, int ig, int64_t n, const std::vector<int32_t> & ids,
                size_t hits, const std::vector<fill> & issued, size_t bytes) {
        if (!valid) return;
        uint64_t start, end;
        valid = thread_time(start) && observe(il, ig, n, ids, hits, issued, bytes) &&
                thread_time(end) && end >= start;
        if (valid) {
            cpu_ns += end - start;
            max_cpu_ns = std::max(max_cpu_ns, end - start);
        }
    }

    std::string report(bool ready, uint64_t direct, uint64_t hits, uint64_t misses) const {
        if (!ready || !valid || calls != layers*options.rounds()) return "invalid";
        uint64_t h = 0, m = 0;
        for (const auto & a : actual.phase) {
            h += a.hit;
            m += a.first + a.reload;
        }
        if (h != hits || m != misses || m*stride != direct) return "invalid";
        const int count = 1 + 2*options.requests;
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << "{\"v\":2,\"pp\":" << options.pp << ",\"requests\":" << options.requests
            << ",\"active\":\"" << options.name(options.active) << "\",\"calls\":" << calls
            << ",\"cpu_ns\":" << cpu_ns << ",\"max_cpu_ns\":" << max_cpu_ns << ",\"actual\":";
        actual.write(out, count);
        out << ",\"projected\":{";
        for (size_t i = 0; i < simulations.size(); ++i) {
            if (i) out << ',';
            out << '"' << options.name(options.modes[i]) << "\":";
            simulations[i].stats.write(out, count);
        }
        out << "}}";
        return out ? out.str() : "invalid";
    }
};

} // namespace
