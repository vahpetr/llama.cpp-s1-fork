#pragma once

// Two layers share a bank. Read identifiable bytes and assign a deterministic
// service time only after the whole decision. The file is synthetic.
namespace {
struct multi_fixture {
    using row = fixture::row;
    using fill = fixture::fill;
    using ids = std::vector<int32_t>;
    moe_cache_lru lru;
    std::array<std::array<int32_t,64>,2> map;
    std::array<row,16> bank;
    controller ctl;
    journal log;
    int64_t now = 1, total = 0;
    size_t fills = 0, hits = 0, proposals = 0, runs = 0;
    FILE * file = nullptr;
    FILE * mct = nullptr;
    static constexpr int width = 8;

    template<class T> void emit(T v) { check(fwrite(&v, sizeof(v), 1, mct) == 1); }

    explicit multi_fixture(mode policy, const char * path = nullptr) {
        lru.init(2, 64, 16);
        ctl.init(policy, 128, sizeof(row));
        file = tmpfile();
        check(file);
        for (int il = 0; il < 2; ++il) {
            map[il].fill(16);
            lru.slot_map[il] = map[il].data();
            for (int e = 0; e < 64; ++e) {
                row bytes;
                bytes.fill(1 + lru.make_key(il,e));
                check(fwrite(bytes.data(), sizeof(bytes), 1, file) == 1);
            }
        }
        check(!fflush(file));
        if (path) {
            mct = fopen(path, "wbx");
            check(mct);
            log.open((std::string(path) + ".cost").c_str(), policy, 1);
            log.group(0, 16, sizeof(row));
            check(fwrite("MCT1", 1, 4, mct) == 4);
            for (int32_t v : {2, width, 1, 0, 64, 2, 0, 1}) emit(v);
            emit(1.0); emit(1.0);
            emit(uint64_t(6144)); emit(uint64_t(6144)); emit(uint64_t(4));
            emit(int32_t(2)); emit(uint64_t(16)); emit(uint64_t(32));
        }
    }

    ~multi_fixture() {
        fclose(file);
        if (mct && fclose(mct)) log.valid = false;
    }

    size_t step(const ids & chosen, int layer = 0, int tokens = 1, int pricey = 16) {
        // Independent, ordinary plan on the identical pre-lookup bank.
        auto before = map;
        auto plain = lru;
        for (int il = 0; il < 2; ++il) plain.slot_map[il] = before[il].data();
        const auto old = map;
        const int used = int(chosen.size())/tokens;
        auto pick = [&](moe_cache_lru & state, controller * cost) {
            std::vector<fill> out, cpu;
            size_t hit;
            auto none = [](size_t) -> size_t { return 0; };
            check(state.plan(layer, chosen.data(), chosen.size(), tokens, used, 0, none, out, cpu, hit, cost));
            check(cpu.empty() && hit + out.size() == state.uniq.size());
            return out;
        };
        const auto ref = pick(plain, nullptr);
        ctl.begin(now);
        const auto plan = pick(lru, ctl.policy == mode::off ? nullptr : &ctl);
        check(ref.size() == plan.size() && plain.crf == lru.crf && plain.clock == lru.clock);
        if (mct) {
            emit(int32_t(layer)); emit(int32_t(used)); emit(int32_t(chosen.size()));
            for (auto e : chosen) emit(e);
        }
        auto linked = [](const std::vector<fill> & list, size_t i) {
            return list[i].expert == list[i-1].expert + 1 && list[i].slot == list[i-1].slot + 1;
        };
        size_t changed = 0;
        for (size_t i = 0; i < plan.size(); ++i) {
            check(plan[i].expert == ref[i].expert);
            if (i) check(linked(plan,i) == linked(ref,i));
            if (ctl.count) {
                check(ctl.count == plan.size() && ctl.baseline[i] == ref[i].slot);
                check(plan[i].slot == ctl.slot(i));
                if (ctl.proposed[i] != ref[i].slot) {
                    for (auto f : ref) check(f.slot != ctl.proposed[i]);
                    for (auto e : chosen) check(old[layer][e] != ctl.proposed[i]);
                    ++changed;
                }
            } else check(plan[i].slot == ref[i].slot);
        }
        std::vector<charge> work(plan.size());
        for (size_t i = 0; i < plan.size();) {
            size_t n = 1;
            while (i+n < plan.size() && linked(plan,i+n)) ++n;
            const int key = lru.make_key(layer, plan[i].expert);
            check(!fseek(file, long(sizeof(row))*key, SEEK_SET));
            check(fread(&bank[plan[i].slot], sizeof(row), n, file) == n);
            uint32_t us = 0;
            for (size_t j = 0; j < n; ++j) {
                const int k = key + int(j);
                us += (k == pricey || k == pricey+2) ? 1000 : 20;
            }
            work[i].add(n*sizeof(row), us);
            total += us;
            now += us;
            ++runs;
            i += n;
        }
        const size_t hit = lru.uniq.size() - plan.size();
        if (ctl.policy != mode::off) log.finish(ctl,lru,layer,0,tokens,hit,plan,work,now);
        for (int e : chosen) {
            check(map[layer][e] < 16);
            if (old[layer][e] < 16) check(map[layer][e] == old[layer][e]);
        }
        for (int il = 0; il < 2; ++il) for (int e = 0; e < 64; ++e) {
            const int s = map[il][e];
            if (s < 16) {
                const int k = lru.make_key(il,e);
                check(lru.key_of[s] == k && bank[s].front() == k+1 && bank[s].back() == k+1);
            }
        }
        for (int s = 0; s < 16; ++s) {
            const int k = lru.key_of[s];
            if (k >= 0) check(map[k/64][k%64] == s);
        }
        proposals += changed;
        hits += hit;
        fills += plan.size();
        return changed;
    }
};

static void test_multi(const char * path) {
    using ids = multi_fixture::ids;
    static_assert(sizeof(controller::baseline) + sizeof(controller::proposed) == 64, "bounded plan");
    for (int scenario = 0; scenario < 8; ++scenario) {
        multi_fixture base(mode::off), shadow(mode::shadow), active(mode::active, scenario ? nullptr : path);
        auto step = [&](ids input, int layer = 0, int tokens = 1, int pricey = 16) {
            base.step(input,layer,tokens,pricey);
            shadow.step(input,layer,tokens,pricey);
            check(base.lru.key_of == shadow.lru.key_of && base.map == shadow.map);
            check(base.total == shadow.total && base.runs == shadow.runs);
            return active.step(input,layer,tokens,pricey);
        };
        // At the decision, the oldest eight rows are exactly two calls old.
        for (int i = 0; i < 9; ++i) {
            ids x;
            for (int e = 0; e < 8; ++e) x.push_back((i%3)*16 + e*2);
            check(!step(x));
        }
        if (scenario == 3) active.now += ttl_us+1;
        if (scenario == 4) active.ctl.costs[16].record(active.now, 0);
        const auto charge = active.total;
        const auto baseline = base.total;
        const auto n = scenario == 2 ? step({48,49,50,51,32,34}) :
                       scenario == 5 ? step({48,50,52,54,56,58}, 1) :
                       scenario == 6 ? step({48,50,52,54,56,58,60,62,1}) :
                       scenario == 7 ? step({48,50,52,54,56,58}, 1, 2) :
                                       step({48,50,52,54,32,34});
        check(n == (scenario == 0 || scenario == 1 || scenario == 5 ? 2 : scenario == 4 ? 1 : 0));
        if (scenario == 0) check(shadow.proposals == 2);
        if (scenario == 0 || scenario == 1 || scenario == 5) {
            const bool reversal = scenario == 1;
            const int next = reversal ? 24 : 16;
            step({next,next+2,32,34,36,38},0,1,next);
            check(reversal ? active.total > base.total : active.total < base.total);
            printf("multi scenario=%d proposals=%zu fills=%zu/%zu runs=%zu/%zu simulated_us=%lld/%lld pair_us=%lld/%lld\n",
                   scenario, n, base.fills, active.fills, base.runs, active.runs, (long long) base.total,
                   (long long) active.total, (long long) (base.total-baseline), (long long) (active.total-charge));
        }
    }
    multi_fixture base(mode::off), shadow(mode::shadow), active(mode::active);
    uint32_t state = 17;
    for (int i = 0; i < 4096; ++i) {
        ids x;
        for (int j = 0; j < 1+(i%8); ++j) {
            state = 1664525u*state + 1013904223u;
            x.push_back(int(state >> 26));
        }
        for (auto f : {&base,&shadow,&active}) f->step(x, i%2);
        check(base.map == shadow.map && base.lru.key_of == shadow.lru.key_of);
    }
    printf("mixed n=4096 proposals=%zu fills=%zu/%zu simulated_us=%lld/%lld plan_bytes=%zu controller_bytes=%zu\n",
           active.proposals,base.fills,active.fills,(long long)base.total,(long long)active.total,
           sizeof(controller::baseline)+sizeof(controller::proposed)+sizeof(size_t),sizeof(controller));
}

} // namespace
