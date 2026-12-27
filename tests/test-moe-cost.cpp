#include "../src/llama-moe-lru.h"
#include "../src/llama-moe-direct.h"

#include <string>

using namespace llama_moe_cost;

#define check(x) do { if (!(x)) throw std::runtime_error("MoE cost check failed: " #x); } while (0)

static void test_direct() {
    using namespace llama_moe_direct;
    constexpr size_t block = 1u << 20;
    constexpr size_t ring = 32*chunk;
    // [TAG_MOE_DIRECT_HOST] The staging override is specific to Linux Vulkan fixed banks.
#if defined(__linux__)
    check(use_cpu_stage("1", true, "Vulkan"));
#else
    check(!use_cpu_stage("1", true, "Vulkan"));
#endif
    check(!use_cpu_stage(nullptr, true, "Vulkan"));
    check(!use_cpu_stage("1", false, "Vulkan"));
    check(!use_cpu_stage("1", true, nullptr));
    for (const char * name : {"CPU", "CUDA", "Vulkan0", "vulkan"}) {
        check(!use_cpu_stage("1", true, name));
    }
    for (const char * value : {"", "0", "01", " 1", "1x", "true"}) {
        check(!use_cpu_stage(value, true, "Vulkan"));
    }
    check(alignment(block, true, 512, 512) == 512);
    check(alignment(block, true, 4096, 512) == 4096);
    check(alignment(block, true, 512, 4096) == 4096);
    check(alignment(block, false, 0, 0) == block);
    check(!alignment(block, true, 0, 0) && !alignment(block, true, 512, 768));
    check(!alignment(chunk + 1, false, 0, 0) && !alignment(block, true, 4*block, 512));
    size_t shift;
    // Synthetic Q3_K and MXFP4 ranges after coalescing six cold misses.
    check(region(block + 64, ring + 511, 512, ring, shift) && shift == 448);
    check(piece(block + 64 + shift, 2406912, 338432, 338432, 512, 160, 6*56320));
    check(piece(block + 64 + shift + chunk, 3414528, 338432, 338432, 512, 160, 6*56320));
    check(piece(block + 64 + shift + 2*chunk, 2884096, 418304, 418304, 512, 160, 6*69632));
    check(!piece(block + 64, 2406912, 338432, 338432, 512, 160, 6*56320));
    for (size_t a : { size_t(512), block, chunk }) {
        const uintptr_t base = 4*block + 1;
        check(!region(base, ring + a - 2, a, ring, shift));
        check(region(base, ring + a - 1, a, ring, shift) && shift == a - 1);
        for (size_t i = 0; i < 32; ++i) {
            const uintptr_t slot = base + shift + chunk*i;
            check(piece(slot, chunk, chunk, chunk, a, a - 1, chunk - a + 1));
            check(piece(slot, 0, a, 17, a, 9, 8)); // aligned request spanning EOF
            check(!piece(slot, 0, a, 17, a, 9, 9));
            check(!piece(slot + 1, 0, a, a, a, 0, 1));
            check(!piece(slot, 1, a, a, a, 0, 1));
            check(!piece(slot, 0, a - 1, a - 1, a, 0, 1));
            check(!piece(slot, SIZE_MAX - a + 1, a, a, a, 0, 1));
        }
    }
    check(!region(UINTPTR_MAX - 100, ring, block, ring, shift));
    check(!region(0, ring, block, ring, shift));
    check(!piece(block, 0, 2*chunk, chunk, block, 0, chunk));
}

static void test_uma() {
    using namespace llama_moe_direct;
#if defined(__linux__)
    check(uma_profile("Vulkan", true, "1", "1", "0", "0"));
#else
    check(!uma_profile("Vulkan", true, "1", "1", "0", "0"));
#endif
    check(!uma_profile("CPU", true, "1", "1", "0", "0"));
    check(!uma_profile("Vulkan", false, "1", "1", "0", "0"));
    check(!uma_profile("Vulkan", true, nullptr, "1", "0", "0"));
    check(!uma_profile("Vulkan", true, "1", "01", "0", "0"));
    check(!uma_profile("Vulkan", true, "1", "1", "1", "0"));
    check(!uma_profile("Vulkan", true, "1", "1", "0", nullptr));
    check(bank_shape(chunk, 3, 3*chunk));
    check(!bank_shape(0, 3, 0) && !bank_shape(1, -1, SIZE_MAX));
    check(!bank_shape(SIZE_MAX, 2, SIZE_MAX - 1) && !bank_shape(chunk, 3, 3*chunk - 1));
    check(bank_piece(3*chunk, chunk, chunk, chunk));
    check(!bank_piece(3*chunk, chunk, chunk, chunk + 1));
    check(!bank_piece(3*chunk, chunk, 2*chunk, 1));
    check(!bank_piece(chunk, chunk, 0, 1) && !bank_piece(chunk, chunk + 1, 0, 1));
    check(!bank_piece(3*chunk, chunk, SIZE_MAX, 2) && !bank_piece(3*chunk, chunk, 1, SIZE_MAX));

    moe_cache_lru lru;
    lru.init(2, 4, 2);
    int32_t map[] = {1, 2, 0, 2};
    lru.slot_map[1] = map;
    lru.key_of = {6, 4};
    using plan = std::vector<moe_cache_lru::fill>;
    const plan valid = {{0, 1}, {2, 0}};
    check(bank_plan(lru, 1, valid) && !bank_plan(lru, 0, valid));
    check(!bank_plan(lru, 1, plan{{0, 1}, {0, 1}}));
    check(!bank_plan(lru, 1, plan{{2, 0}, {0, 1}}));
    check(!bank_plan(lru, 1, plan{{4, 0}}) && !bank_plan(lru, 1, plan{{1, 2}}));
    map[2] = 1;
    check(!bank_plan(lru, 1, plan{{0, 1}, {2, 1}}));
    map[2] = 0;
    lru.key_of[0] = 2;
    check(!bank_plan(lru, 1, valid));
}

static void test_bounds() {
    check(parse(nullptr) == mode::off && parse("off") == mode::off);
    check(parse("active") == mode::active && parse("shadow") == mode::shadow);
    try { parse("1"); check(false); } catch (const std::invalid_argument &) {}
    charge c;
    c.add(16, 5);
    check(!c.complete(48));
    c.add(32, 8);
    check(c.complete(48) == 13);
    c.add(1, 0);
    check(!c.complete(48));
    c = {};
    c.add(UINT64_MAX, 1);
    c.add(1, 1);
    check(!c.valid);
    c = {};
    c.add(1, max_us);
    c.add(1, 1);
    check(!c.valid);
    for (int64_t gap : { int64_t(-1), int64_t(0), max_us + 1, INT64_MAX }) {
        int64_t time = 0;
        uint32_t us = 7;
        check(timed([&]{ return time; }, [&]{ time = gap; return true; }, us) && !us);
        check(!timed([&]{ return time; }, []{ return false; }, us) && !us);
    }
    history hi, low;
    for (int i = 0; i < 3; ++i) {
        check(!hi.dearer(low, 3));
        hi.record(i, 101);
        low.record(i, 25);
    }
    check(hi.dearer(low, 3) && !hi.dearer(low, 1));
    check(!hi.dearer(low, ttl_us + 1));
    hi.record(4, 100);
    check(!hi.dearer(low, 4));
    hi.record(5, 0);
    check(!hi.fresh(5));
}

// One physical layer, eight 48-byte records, four slots, two adjacent projections.
// Read real file bytes, inject deterministic worker times independently of CPU load.
struct fixture {
    using fill = moe_cache_lru::fill;
    using row = std::array<unsigned char, 48>;
    moe_cache_lru lru;
    std::array<int32_t, 8> slots;
    std::array<row, 4> bank = {};
    std::array<row, 8> weights = {};
    controller ctl;
    journal log;
    FILE * file;
    FILE * mct = nullptr;
    int64_t now = 1;
    int changed = 0;
    int64_t total = 0;
    int32_t protected_key = -1;
    bool ordinary;

    template<class T>
    void emit(T v) { check(fwrite(&v, sizeof(v), 1, mct) == 1); }

    explicit fixture(mode m, bool ordinary = false, const char * path = nullptr) : ordinary(ordinary) {
        lru.init(1, 8, 4);
        slots.fill(4);
        lru.slot_map[0] = slots.data();
        ctl.init(m, 8, 48);
        file = tmpfile();
        check(file);
        for (size_t i = 0; i < weights.size(); ++i) {
            weights[i].fill((unsigned char) (1 + i));
            check(fwrite(weights[i].data(), 48, 1, file) == 1);
        }
        check(!fflush(file));
        if (path) {
            mct = fopen(path, "wbx");
            check(mct);
            log.open((std::string(path) + ".cost").c_str(), m, 1);
            log.group(0, 4, 48);
            check(fwrite("MCT1", 1, 4, mct) == 4);
            for (int32_t v : { 1, 1, 1, 0, 8, 1, 0 }) emit(v);
            emit(1.0); emit(1.0);
            emit(uint64_t(384)); emit(uint64_t(384)); emit(uint64_t(4));
            emit(int32_t(2)); emit(uint64_t(16)); emit(uint64_t(32));
        }
    }

    ~fixture() {
        fclose(file);
        if (mct && fclose(mct)) log.valid = false;
    }

    bool step(std::vector<int32_t> ids, int expensive, int64_t n_tokens = 1, bool failed = false) {
        const auto before = slots;
        const auto keys = lru.key_of;
        const int32_t n_used = n_tokens ? int32_t(ids.size()/n_tokens) : 0;
        ctl.begin(now);
        std::vector<fill> fills, cpu;
        size_t hits;
        auto none = [](size_t) -> size_t { return 0; };
        if (!lru.plan(0, ids.data(), ids.size(), n_tokens, n_used, 0, none, fills, cpu, hits, ordinary ? nullptr : &ctl)) {
            check(before == slots && lru.key_of == keys && fills.empty());
            return false;
        }
        check(cpu.empty());
        check(llama_moe_direct::bank_plan(lru, 0, fills));
        if (mct) {
            emit(int32_t(0)); emit(n_used); emit(int32_t(ids.size()));
            for (auto id : ids) emit(id);
        }
        protected_key = -1;
        for (size_t i = 0; i < ctl.count; ++i) {
            const bool apply = ctl.policy == mode::active;
            check(fills[i].slot == (apply ? ctl.proposed[i] : ctl.baseline[i]));
            if (ctl.baseline[i] == ctl.proposed[i]) continue;
            protected_key = keys[ctl.baseline[i]];
            changed++;
        }
        std::vector<charge> work(fills.size());
        for (size_t i = 0; i < fills.size(); ++i) {
            const auto & f = fills[i];
            const int dt = f.expert == expensive ? 1000 : 20;
            check(!fseek(file, 48*f.expert, SEEK_SET));
            uint32_t us = 0;
            const bool ok = timed([&]{ return now; }, [&] {
                now += dt;
                if (failed) return false;
                return fread(bank[f.slot].data(), 48, 1, file) == 1;
            }, us);
            if (!ok) {
                check(failed && !us);
                bank[f.slot] = weights[f.expert]; // original fallback upload
            }
            total += dt;
            // Do not attribute a merged multi-expert read.
            if (fills.size() == 1 && ok) work[i].add(48, us);
        }
        if (ctl.policy != mode::off) log.finish(ctl, lru, 0, 0, n_tokens, hits, fills, work, now);
        for (int id : ids) {
            if (before[id] < 4) check(before[id] == slots[id]);
            check(slots[id] < 4 && bank[slots[id]] == weights[id]);
        }
        for (int s = 0; s < 4; ++s) {
            const int id = lru.key_of[s];
            if (id >= 0) check(slots[id] == s && bank[s] == weights[id]);
        }
        return true;
    }
};

static void test_work(const char * path) {
    fixture base(mode::off, true), off(mode::off), shadow(mode::shadow), active(mode::active, false, path);
    check(off.ctl.costs.empty());
    for (int hot : {0, 2}) {
        const int prior = active.changed;
        // A long shift makes all earlier measurements stale, even if the
        // previous working set was still resident.
        active.now += ttl_us + 1;
        shadow.now += ttl_us + 1;
        for (int i = 0; i < 2000; ++i) {
            const int id = hot + (i % 5);
            const int pricey = hot + hot;
            for (fixture * f : { &base, &off, &shadow, &active }) check(f->step({ id }, pricey));
            check(base.slots == off.slots && base.slots == shadow.slots);
            check(base.lru.key_of == shadow.lru.key_of && base.lru.crf == active.lru.crf);
            if (active.protected_key >= 0) check(active.protected_key == pricey);
        }
        fprintf(stderr, "phase=%d previous=%d active=%d shadow=%d\n", hot, prior, active.changed, shadow.changed);
        check(active.changed > prior);
    }
    check(shadow.changed > 0 && active.total < base.total && off.total == base.total && shadow.total == base.total);
    printf("causal lookups=4000 shadow=%d active=%d simulated_worker_us=%lld->%lld\n",
           shadow.changed, active.changed, (long long) base.total, (long long) active.total);

    fixture ties(mode::active);
    check(ties.step({}, -1, 0));
    check(!ties.step({ 0, 1, 2, 3, 4 }, 0));
    for (int i = 0; i < 300; ++i) check(ties.step({ i % 5 }, -1));
    check(ties.changed == 0);
    check(ties.step({ 5, 6, 5 }, 6) && !ties.ctl.costs[6].fresh(ties.now));
    check(ties.step({ 7 }, 7, 1, true) && !ties.ctl.costs[7].samples[2].us);
    check(ties.step({ 1, 2, 3, 4 }, 4, 2));
    check(!ties.step({ 1, 2, 3, 4, 5 }, 0));
    for (int i = 0; i < 2000; ++i) {
        const int a = (i/20) % 8;
        check(ties.step({a, (a + 3) % 8, (a + 1 + i % 6) % 8}, 2));
    }
}

#include "test-moe-multi.h"

int main(int argc, char ** argv) {
    if (argc == 3 && !strcmp(argv[1], "--multi-trace") && *argv[2]) {
        test_multi(argv[2]);
        return 0;
    }
    if (argc != 1 && (argc != 3 || strcmp(argv[1], "--synthetic-trace") || !*argv[2])) return 2;
    test_direct();
    test_uma();
    test_bounds();
    test_work(argc == 3 ? argv[2] : nullptr);
    test_multi(nullptr);
    puts("MoE cost checks passed");
    return 0;
}
