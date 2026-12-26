#include "server-cache-cost.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(e) do { if (!(e)) { fprintf(stderr, "%d: %s\n", __LINE__, #e); std::exit(1); } } while (false)
using namespace server_cost;

int main() {
    CHECK(parse("active") == mode::active && parse("shadow") == mode::shadow);
    CHECK(parse(nullptr) == mode::off && parse("Active") == mode::off && parse("1") == mode::off);
    history h;
    const source from{ 11, 17, 2304 };
    const int n = 6200;
    const int64_t now = 1000000000;
    auto quote = [&]() { return h.estimate(now, n, 2304, from); };
    CHECK(!quote().profitable() && quote().full.mean() < 0);
    h.record({now-1000, n, 0, 0, 620000, 0, {}});
    h.record({now-900, n, 1000, 200, 520000, 0, {}});
    h.record({now-800, n, 2304, 100, 389600, 61000, from});
    h.record({now-700, n, 2304, 100, 389600, 60000, from});
    CHECK(!quote().profitable() && quote().io.count == 2);
    h.record({now-600, n, 2304, 100, 389600, 59000, from});
    const auto p = quote();
    CHECK(p.ram.mean() == 389700 && p.disk_us() == 449700 && p.full.mean() == 620000);
    CHECK(p.io.spread() == 2000 && p.profitable());
    CHECK(p.choose(mode::active, from, from, true));
    CHECK(!p.choose(mode::shadow, from, from, true) && !p.choose(mode::off, from, from, true));
    CHECK(!p.choose(mode::active, from, from, false));
    CHECK(!p.choose(mode::active, {11, 16, 2304}, from, true)); // checkpoint replaced
    CHECK(!p.choose(mode::active, {12, 17, 2304}, from, true)); // different disk branch
    CHECK(!p.choose(mode::active, {11, 17, 2303}, from, true));
    CHECK(!p.choose(mode::active, {}, from, true));
    tracker t;
    t.run.disk = from;
    t.rewound(2304, true);
    CHECK(!t.retained.same(from)); // no successful load
    t.run.read_us = 10000;
    t.rewound(2304, true);
    t.run = {};
    t.rewound(2304, true);
    t.changed(2305);
    CHECK(t.retained.same(from));
    t.changed(2304);
    CHECK(!t.retained.same(from));
    t.retained = from;
    t.rewound(2304, false);
    CHECK(!t.retained.same(from));
    t.retained = from;
    t.rewound(2303, true);
    CHECK(!t.retained.same(from));
    t.retained = from;
    t.cancel();
    CHECK(!t.retained.same(from));
    const auto unequal = h.estimate(now, n, 1000, from);
    CHECK(unequal.ram.mean() == 520200 && unequal.disk_us() == 449700);
    CHECK(!unequal.choose(mode::active, from, from, true));
    CHECK(!h.estimate(now, n, 2304, { 12, 17, 2304 }).profitable());
    CHECK(!h.estimate(now, n + 1, 2304, from).profitable());
    CHECK(!h.estimate(now + ttl_us, n, 2304, from).profitable());
    CHECK(!h.estimate(now - 2000, n, 2304, from).profitable());
    h.record({now-500, n, 2304, 100, 389600, 999000, from}); // unstable IO
    CHECK(!quote().profitable());
    for (int i = 0; i < 64; ++i) {
        h.record({now - 64 + i, n, 2304, 100, 389600, 500, from});
    }
    CHECK(!quote().profitable() && quote().io.count == 32);
    h = {};
    h.record({now, 0, 0, 0, 1, 1, from});
    h.record({now, n, n, 0, 1, 1, from});
    h.record({now, n, 2304, 0, 0, 1, from});
    h.record({now, n, 2304, -1, 1, 1, from});
    h.record({now, n, 2304, 1, INT64_MAX, 1, from});
    CHECK(quote().io.count == 0 && quote().ram.mean() == -1);
    puts("cache cost: measured PP, IO, uncertainty, exact lineage, missing, stale, invalid and shadow OK");
}
