#include "../src/llama-moe-shadow.h"

namespace {
using llama_moe_banks::layout;
using llama_moe_banks::part;
using fill = moe_cache_lru::fill;

void check(bool ok) {
    if (!ok) throw std::runtime_error("MoE bank shadow regression");
}

layout profile(int gib) {
    return {40, 384, 6, 0, 256, 4095ull << 20, uint64_t(gib) << 30, 0, {5068800,5068800,6266880}};
}

std::vector<int> slots(int gib) {
    switch (gib) {
        case 16: return {523,522};
        case 32: return {523,523,522,522};
        case 48: return {628,627,627,627,627};
        case 64: return {598,598,598,597,597,597,597};
    }
    throw std::runtime_error("bad fixture");
}

constexpr uint64_t stride = 16404480;

enum route { constant, streaming, mixed, renamed };

// Streaming visits 18 disjoint selections, then the first again. Until
// the last step each key stays in class zero, so a FIFO cursor also predicts
// contiguous upload runs. The other routes fit even in the smallest bank.
std::string expected(int gib, route selection) {
    const auto sizes = slots(gib);
    const int groups = int(sizes.size());
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << '[' << gib << ",[";
    for (int i = 0; i < groups; ++i) {
        const int rows = 40/groups + (i < 40%groups);
        if (i) out << ',';
        out << '[' << rows << ',' << sizes[i];
        int cursor = 0, round = 0;
        for (int steps : {1,1,8,1,8}) {
            uint64_t hits = 0, first = 0, reload = 0, runs = 0;
            for (int t = 0; t < steps; ++t, ++round) {
                for (int layer = 0; layer < rows; ++layer) {
                    if ((selection == mixed || selection == renamed) && (round == 1 || round == 10)) {
                        hits += round == 1 ? 3 : 9;
                        if (round == 1) {
                            first += 6;
                            runs += 3;
                            cursor += 6;
                        }
                    } else if ((selection != streaming && round > 0) || (round == 18 && 108*rows <= sizes[i])) {
                        hits += 6;
                    } else {
                        if (round == 18) reload += 6;
                        else first += 6;
                        runs += 1 + (cursor + 6 > sizes[i]);
                        cursor = (cursor+6)%sizes[i];
                    }
                }
            }
            const int distinct = (selection == mixed || selection == renamed) && (round == 2 || round == 11) ? 9 : 6;
            const uint64_t requests = distinct*rows*steps;
            check(hits + first + reload == requests);
            out << ",[" << hits << ',' << first << ',' << reload << ',' << (first+reload)*stride
                << ',' << (hits*1000000/requests) << ',' << runs << ']';
        }
        out << ']';
    }
    out << "]]";
    return out.str();
}

enum fault { clean, order, group, hit, expert, slot, length, repeat, decode, count, bad_id, short_pair, extra, useful, reordered };

std::string exercise(int gib, int pp, route selection, fault bad = clean) {
    const auto g = profile(gib);
    const auto parts = llama_moe_banks::plan(g);
    moe_bank_shadow shadow(g, parts);
    std::vector<moe_cache_lru> live(parts.size());
    std::array<std::array<int32_t,384>,40> maps;
    std::array<int,40> group_of{};
    for (size_t i = 0; i < parts.size(); ++i) {
        const auto & p = parts[i];
        live[i].init(40,384,p.slots);
        for (int j = p.first; j < p.first+p.count; ++j) {
            group_of[j] = int(i);
            maps[j].fill(p.slots);
            live[i].slot_map[j] = maps[j].data();
        }
    }

    uint64_t hits = 0, misses = 0;
    for (int round = 0; round < 19; ++round) {
        int n = !round ? 2 : (round == 1 || round == 10) ? pp : 1;
        // Keep six IDs per token even when the phase itself has the wrong length.
        if (!round && bad == length) n = 1;
        if (round == 4 && bad == decode) n = 2;
        if (round == 10 && bad == repeat) n = 8;
        const bool diverse = (selection == mixed || selection == renamed) && (round == 1 || round == 10);
        const int shift = selection == renamed ? 100 : 0;
        const int pair[] = {382,371,4,0,372,361, 360,371,373,5,361,372};
        std::vector<int32_t> ids(n*6);
        for (int j = 0; j < n*6; ++j) {
            const int e = pair[j%12];
            ids[j] = diverse ? e - (e >= 360 ? shift : 0) : (selection == streaming ? (round%18)*6 : 0) + j%6;
        }
        for (int il = 0; il < 40; ++il) {
            int ig = group_of[il];
            std::vector<fill> f, cpu;
            size_t h;
            auto & b = live[ig];
            check(b.plan(il,ids.data(),ids.size(),n,6,0,[](size_t) -> size_t { return 0; },f,cpu,h));
            check(cpu.empty() && h + f.size() == (diverse ? 9u : 6u));
            if (diverse && round == 1) {
                // Three hits, then three contiguous runs of 2, 3 and 1 fills.
                const int sorted[] = {360,361,371,372,373,382};
                check(h == 3 && f.size() == 6);
                for (int j = 0; j < 6; ++j) {
                    check(f[j].expert == sorted[j] - shift);
                    check(f[j].slot == 6*(parts[ig].count + il - parts[ig].first) + j);
                }
                if (!il && bad == reordered) std::swap(f[0], f[1]);
            }
            hits += h;
            misses += f.size();
            if (!round && !il) {
                if (bad == expert) ++f.front().expert;
                if (bad == slot) ++f.front().slot;
                if (bad == hit) ++h;
                if (bad == group) ++ig;
                if (bad == count) ids.pop_back();
                if (bad == bad_id) ids[0] = 384;
            }
            const auto before = maps;
            if (bad != short_pair || round != 18 || il != 39) {
                shadow.record(il + (bad == order && !round && !il), ig, n, ids, h, f,
                              stride*f.size() + (bad == useful && !round && !il));
            }
            check(before == maps);
            if (!round && !il && (bad == count || bad == bad_id)) ids = {0,1,2,3,4,5,0,1,2,3,4,5};
        }
    }
    if (bad == extra) shadow.record(0,0,1,{0,1,2,3,4,5},6,{},0);
    const auto result = shadow.report(true,misses*stride,hits,misses);
    if (bad != clean || pp < 8 || pp > 32) {
        check(result == "invalid");
        return result;
    }
    check(hits == (selection != streaming ? 4320u : gib == 64 ? 60u : 0u));
    if (selection == mixed || selection == renamed) check(misses == 480);
    const auto prefix = "{\"v\":1,\"pp\":" + std::to_string(pp) + ",\"actual\":" + expected(gib,selection);
    check(result == prefix + ",\"projected\":[" + expected(16,selection) + "," + expected(32,selection) + "," +
          expected(48,selection) + "," + expected(64,selection) + "]}");
    check(shadow.report(false,misses*stride,hits,misses) == "invalid");
    check(shadow.report(true,misses*stride-1,hits,misses) == "invalid");
    check(shadow.report(true,misses*stride,hits+1,misses) == "invalid");
    check(shadow.report(true,misses*stride,hits,misses+1) == "invalid");
    return result;
}

void reject(layout g, const std::vector<part> & placed) {
    try {
        moe_bank_shadow shadow(g, placed);
    } catch (const std::invalid_argument &) {
        return;
    }
    check(false);
}
} // namespace

int main() {
    for (int gib : {16,32,48,64}) {
        for (route selection : {constant,streaming}) exercise(gib,16,selection);
    }
    // Relabel all six cold IDs without changing adjacency or hits. The
    // complete report must be byte-identical across the two routes.
    check(exercise(16,16,mixed) == exercise(16,16,renamed));
    exercise(16,16,mixed,reordered);
    for (int n : {7,8,17,32,33}) exercise(16,n,streaming);
    for (fault f : {order,group,hit,expert,slot,length,repeat,decode,count,bad_id,short_pair,extra,useful}) {
        exercise(16,16,streaming,f);
    }
    const auto g = profile(16);
    auto p = llama_moe_banks::plan(g);
    reject(profile(20),p);
    auto other = g;
    other.n_zero = 1;
    reject(other,p);
    other = g;
    ++other.strides[0];
    reject(other,p);
    other = g;
    --other.limit;
    reject(other,p);
    ++p[0].slots;
    reject(g,p);
    p.pop_back();
    reject(g,p);
}
