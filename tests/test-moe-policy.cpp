#include "../src/llama-moe-policy.h"

#include <iostream>

namespace {
using options = moe_policy_options;
using mode = options::mode;
using fill = moe_cache_lru::fill;
constexpr uint64_t stride = 16404480;

void check(bool ok) {
    if (!ok) throw std::runtime_error("MoE retention check failed");
}

template<class F> void reject(F fn) {
    try {
        fn();
    } catch (const std::invalid_argument &) {
        return;
    }
    check(false);
}

llama_moe_banks::layout geometry() {
    return {40, 384, 6, 0, 256, 4095ull << 20, 64ull << 30, 0, {5068800,5068800,6266880}};
}

void shapes() {
    const auto normal = options::parse(nullptr, nullptr);
    check(!normal.enabled && normal.active == mode::normal && !normal.pp);
    for (mode m : options::modes) {
        const auto solo = options::parse(options::name(m), nullptr);
        check(solo.enabled && solo.active == m && solo.requests == 0);
    }
    for (const char * policy : {"", "0", "0128", "128 ", "1", "2048", "-1", "LRU"}) {
        reject([&] { options::parse(policy, nullptr); });
    }
    for (const char * shape : {"", "1x1", "8x0", "8x3", "08x2", "128", "128x2 ", "4096x2", "8192x1"}) {
        reject([&] { options::parse(nullptr, shape); });
    }
    auto g = geometry();
    auto parts = llama_moe_banks::plan(g);
    options::validate(g, parts);
    reject([&] { moe_policy_shadow ignored(normal, g, parts); });
    g.budget >>= 1;
    reject([&] { options::validate(g, parts); });
    g = geometry();
    ++g.strides[0];
    reject([&] { options::validate(g, parts); });
    ++parts.back().slots;
    reject([&] { options::validate(geometry(), parts); });
    check(options::parse(nullptr, "8x2").rounds() == 19);
    check(options::parse(nullptr, "128x2").rounds() == 25);
    check(options::parse(nullptr, "4096x1").rounds() == 137);
}

// Compare the ordinary template with unset and explicit 128 on every step,
// including CRF bits, inverse maps, clocks and the full eviction order.
void unchanged() {
    std::array<moe_cache_lru,3> cache;
    std::array<std::array<std::array<int32_t,32>,2>,3> map;
    for (size_t j = 0; j < cache.size(); ++j) {
        cache[j].init(2, 32, 24);
        for (size_t i = 0; i < map[j].size(); ++i) {
            map[j][i].fill(24);
            cache[j].slot_map[i] = map[j][i].data();
        }
    }
    const auto host = [](size_t) -> size_t { return 0; };
    for (int step = 0; step < 512; ++step) {
        const int il = step % 2, n = step%5 ? 32 : 1;
        std::vector<int32_t> ids(n*6);
        for (int k = 0; k < n*6; ++k) ids[k] = (step*7 + k%17)%32;
        std::vector<fill> issued, cpu;
        size_t hits;
        auto & a = cache[0];
        check(a.plan(il, ids.data(), ids.size(), n, 6, 0, host, issued, cpu, hits) && cpu.empty());
        for (int j = 1; j <= 2; ++j) {
            auto & b = cache[j];
            const auto o = options::parse(j == 1 ? nullptr : "128", nullptr);
            std::vector<fill> other;
            size_t h;
            check(options::plan(o.active, b, il, ids, n, 6, 0, host, other, cpu, h));
            check(hits == h && cpu.empty() && issued.size() == other.size());
            for (size_t k = 0; k < issued.size(); ++k) {
                check(issued[k].expert == other[k].expert && issued[k].slot == other[k].slot);
            }
            check(map[0] == map[j] && a.key_of == b.key_of && a.prev == b.prev && a.next == b.next &&
                  a.list_of == b.list_of && a.clock == b.clock && a.last_use == b.last_use &&
                  a.n_filled == b.n_filled && !memcmp(a.crf.data(), b.crf.data(), a.crf.size()*sizeof(float)) &&
                  !memcmp(a.head, b.head, sizeof(a.head)) && !memcmp(a.tail, b.tail, sizeof(a.tail)));
        }
    }
}

// Two slots, one distinct expert per 32-token batch. Golden slot histories
// distinguish all four policies, including history retained across evictions.
void victims() {
    const int route[] = {0,0,0,0,2,3,3,3,2,3,1,1,2,3,0,0,1,1,0,2,0,1,0,2,2,1,2,3,2,0,3,1};
    const char * expected[] = {
        "00001111010010110010101001010110", "00001111010010110010101001010100",
        "00001111010010110010101001010101", "00001000101101001101010110101010",
    };
    int index = 0;
    for (mode m : options::modes) {
        moe_cache_lru live;
        live.init(1, 4, 2);
        int32_t map[] = {2,2,2,2};
        live.slot_map[0] = map;
        std::string result;
        for (int e : route) {
            std::vector<int32_t> ids(32, e);
            size_t hits;
            std::vector<fill> issued, cpu;
            check(options::plan(m, live, 0, ids, 32, 1, 0,
                                [](size_t) -> size_t { return 0; }, issued, cpu, hits));
            check(hits + issued.size() == 1 && cpu.empty() && live.key_of.at(map[e]) == e);
            result += char('0' + map[e]);
        }
        check(result == expected[index++]);
    }
}

enum fault { none, wrong_order, wrong_group, missing, reordered, wrong_slot, wrong_expert,
             wrong_hit, wrong_bytes, bad_id, short_ids, wrong_n, extra };

// The live reference uses full global-layer maps as in llama-moe-cache.cpp.
// The four audit maps have only the layers belonging to their bank.
std::string run(const char * shape, mode policy, bool mixed, fault bad = none, int shift = 0) {
    const auto opts = options::parse(options::name(policy), shape);
    const auto g = geometry();
    const auto parts = llama_moe_banks::plan(g);
    moe_policy_shadow audit(opts, g, parts);
    std::array<moe_cache_lru,7> live;
    std::array<std::array<int32_t,384>,40> maps;
    std::array<int,40> group;
    for (size_t i = 0; i < parts.size(); ++i) {
        auto & b = live[i];
        const auto p = parts[i];
        b.init(40, 384, p.slots);
        for (int il = p.first; il < p.first + p.count; ++il) {
            group[il] = int(i);
            maps[il].fill(p.slots);
            b.slot_map[il] = maps[il].data();
        }
    }

    std::vector<int> sizes = {2};
    for (int k = 0; k < opts.requests; ++k) {
        for (int left = opts.pp; left > 0; left -= 32) sizes.push_back(std::min(left, 32));
        sizes.insert(sizes.end(), 8, 1);
    }

    uint64_t hit = 0, miss = 0;
    std::vector<fill> issued, cpu;
    std::vector<int32_t> ids;
    int round = 0;
    for (int n : sizes) {
        for (int il = 0; il < 40; ++il) {
            const int ig = group[il];
            ids.resize(n*6);
            for (int j = 0; j < n*6; ++j) {
                // Three persistent and three cycling choices per token.
                ids[j] = !mixed ? j%6 + shift : j%6 < 3 ? j%6 :
                         3 + (round*47 + il*13 + j/6*3 + j%6 - 3)%381;
            }
            size_t hits;
            check(options::plan(policy, live[ig], il, ids, n, 6, 0,
                                [](size_t) -> size_t { return 0; }, issued, cpu, hits));
            check(cpu.empty());
            hit += hits;
            miss += issued.size();
            if (bad == missing && size_t(round + 1) == sizes.size() && il == 39) continue;
            const auto fault_here = !round && !il ? bad : none;
            if (fault_here == reordered) std::swap(issued.at(0), issued.at(1));
            if (fault_here == wrong_slot) ++issued.at(0).slot;
            if (fault_here == wrong_expert) ++issued.at(0).expert;
            if (fault_here == bad_id) ids[0] = 384;
            if (fault_here == short_ids) ids.pop_back();
            const auto before = maps[il];
            audit.record(il + (fault_here == wrong_order), ig + (fault_here == wrong_group),
                         n + (fault_here == wrong_n), ids, hits + (fault_here == wrong_hit), issued,
                         issued.size()*stride + (fault_here == wrong_bytes));
            check(before == maps[il]);
        }
        ++round;
    }
    if (bad == extra) audit.record(0, 0, 1, {0,1,2,3,4,5}, 6, {}, 0);
    check(audit.report(false, miss*stride, hit, miss) == "invalid");
    check(audit.report(true, miss*stride, hit + 1, miss) == "invalid");
    check(audit.report(true, miss*stride + 1, hit, miss) == "invalid");
    check(audit.report(true, miss*stride, hit, miss + 1) == "invalid");
    auto result = audit.report(true, miss*stride, hit, miss);
    if (bad != none) {
        check(result == "invalid");
        return result;
    }

    const auto start = result.find(",\"cpu_ns\":");
    const auto peak = result.find(",\"max_cpu_ns\":");
    const auto end = result.find(",\"actual\":");
    check(start < peak && peak < end && end < result.size());
    const uint64_t cpu_ns = std::stoull(result.substr(start + strlen(",\"cpu_ns\":")));
    const uint64_t peak_ns = std::stoull(result.substr(peak + strlen(",\"max_cpu_ns\":")));
    check(cpu_ns >= peak_ns && cpu_ns > 0);
    check(result.find("\"calls\":" + std::to_string(sizes.size()*40) + ",") != std::string::npos);
    if (mixed && opts.pp == 4096) std::cout << result << '\n';
    result.erase(start, end - start);
    if (!mixed) {
        std::string record = "[[0,240,0,3937075200,40]";
        for (int k = 0; k < opts.requests; ++k) {
            record += ",[" + std::to_string(opts.chunks()*240) + ",0,0,0,0],[1920,0,0,0,0]";
        }
        record += "]";
        std::string expected = "{\"v\":2,\"pp\":" + std::to_string(opts.pp) +
            ",\"requests\":" + std::to_string(opts.requests) + ",\"active\":\"" + options::name(policy) +
            "\",\"calls\":" + std::to_string(40*sizes.size()) + ",\"actual\":" + record +
            ",\"projected\":{\"128\":" + record + ",\"512\":" + record +
            ",\"1024\":" + record + ",\"lru\":" + record + "}}";
        check(result == expected);
    }
    return result;
}

void matrix() {
    for (const char * shape : {"8x2", "16x2", "32x2", "64x2", "128x2", "4096x1"}) {
        check(run(shape, mode::normal, false) == run(shape, mode::normal, false, none, 100));
    }
    for (fault e : {wrong_order, wrong_group, missing, reordered, wrong_slot, wrong_expert,
                    wrong_hit, wrong_bytes, bad_id, short_ids, wrong_n, extra}) {
        run("16x2", mode::normal, false, e);
    }
    for (const char * shape : {"128x2", "4096x1"}) {
        std::string projected;
        for (mode m : options::modes) {
            const auto report = run(shape, m, true);
            const auto start = report.find("\"projected\":");
            if (projected.empty()) projected = report.substr(start);
            check(projected == report.substr(start));
            const auto item = projected.find(std::string("\"") + options::name(m) + "\":") + strlen(options::name(m)) + 3;
            const auto records = report.substr(report.find("\"actual\":") + 9, start - report.find("\"actual\":") - 10);
            check(projected.substr(item, records.size()) == records);
        }
    }
}
} // namespace

int main() {
    shapes();
    unchanged();
    victims();
    matrix();
    std::cout << "PASS MoE retention and policy audit\n";
}
