#include "server-prefix-compatible.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(e) do { if (!(e)) { fprintf(stderr, "%d: %s\n", __LINE__, #e); std::exit(1); } } while (false)

using namespace server_compatible;
struct checkpoint {
    int n_tokens, id_task;
    std::vector<uint8_t> data;
};

static void shapes() {
    const shape long_a = shape::plan(17649, 2523, 2048, 2048);
    const shape short_b = shape::plan(3346, 2523, 2048, 2048);
    const shape long_b = shape::plan(5191, 2523, 2048, 2048);
    CHECK(long_a.same(long_b) && !long_a.same(short_b));
    CHECK(short_b.rows(0) == 1298 && short_b.rows(1298) == 1225);
    CHECK(long_a.rows(0) == 2048 && long_a.rows(2048) == 475);
    CHECK(shape::plan(9019,1258,2048,2048).same(shape::plan(1930,1258,2048,2048)));
    CHECK(!shape::plan(2122,1600,2048,512).h); // split ubatches unsupported
    CHECK(!shape::plan(41,38,64,64).h && !shape::plan(41,1,64,64).h);
    for (int batch : {3, 16, 113, 2048}) {
        for (int n = 6; n < 4*batch + 6; ++n) {
            const int h = n/2-1;
            const auto s = shape::plan(n,h,batch,batch);
            int prev = 0;
            for (int i = 1; i <= h; ++i) {
                if (i == h || i-prev == batch || tail_break(n-i,batch,batch)) {
                    CHECK(s.rows(prev) == i-prev);
                    prev = i;
                }
            }
        }
    }
    recording good{long_a};
    good.graph(0,2048,true,1);
    good.graph(2048,475,true,2);
    good.captured(2523,10);
    CHECK(good.prefix_us == 9);
    for (int bad = 0; bad < 5; ++bad) {
        recording probe{long_a};
        probe.graph(0, bad == 0 ? 1298 : 2048, bad != 1, 1);
        probe.graph(bad == 2 ? 2047 : 2048,475,bad != 3,2);
        probe.captured(bad == 4 ? 2524 : 2523,10);
        CHECK(probe.prefix_us == 0);
    }
}

static void single_use(mode policy, size_t bytes, int request, bool match, bool reset, bool completed) {
    constexpr int h = 2523;
    lease<checkpoint> p;
    p.policy = policy;
    p.limit = 128;
    p.trace = {shape::plan(17649,h,2048,2048),h,10,500};
    std::list<checkpoint> list{{h,1,{1,2,3}},{8137,1,{}},{13922,1,{}},{15601,1,{}}};
    const auto * data = list.front().data.data();
    server_prefix::retire(list, 4, 4096, 1, -1, -1, [&](checkpoint & c, bool) {
        CHECK(p.offer(c,1,100,bytes,true));
    });
    list.push_back({17645,1,{}});
    CHECK(list.size() == 4 && list.front().n_tokens == 8137); // no competing victim
    const bool stored = policy == mode::active && bytes <= p.limit;
    CHECK(stored == !p.buffer.empty());
    checkpoint other{h,1,{4,5}};
    CHECK(!p.offer(other,1,101,2,true) && other.data.size() == 2);
    p.release(completed);
    p.incoming = shape::plan(request,h,2048,2048);
    const bool use = completed && stored && request == 5191 && match && reset;
    CHECK(p.select(list,match ? 1 : 2,200,2571,reset) == use);
    if (use) {
        CHECK(list.front().data.data() == data && list.front().n_tokens == h);
        CHECK(!p.select(list,1,201,2571,true));
        p.rewind_us = 20;
    } else {
        CHECK(list.size() == 4 && list.front().n_tokens == 8137);
    }
    p.consumed(202,use ? h : reset ? 0 : 8137);
    CHECK(p.buffer.empty() && p.held.owner < 0 && !p.select(list,1,203,2571,true));
    p.release(true);
    CHECK(p.recent.next == size_t(completed));
}

static void feedback() {
    const shape key = shape::plan(5191,2523,2048,2048);
    history h;
    for (int i = 0; i < 3; ++i) {
        CHECK(h.value(key,100).allow());
        h.record({50,key,false,100,4,-1});
    }
    CHECK(!h.value(key,100).allow());
    h.record({60,key,true,100,0,-1}); // achievable ghost: re-open measurement
    CHECK(h.value(key,100).allow());
    for (int i = 0; i < 3; ++i) { h.record({70,key,true,100,4,10}); }
    CHECK(h.value(key,100).allow());
    h.record({80,key,true,100,4,120}); // observed regression
    CHECK(!h.value(key,100).allow());
    CHECK(h.value(shape::plan(3346,2523,2048,2048),100).trials == 0);
    CHECK(h.value(key,server_cost::ttl_us+101).trials == 0);
    CHECK(h.value(key,1).trials == 0);
    h.record({90,key,true,0,0,0});
    h.record({90,key,true,200,-1,0});
    CHECK(h.value(key,100).trials == 8);
    for (int i = 0; i < 35; ++i) { h.record({90,key,true,100,4,12}); }
    CHECK(h.value(key,100).trials == 32 && h.value(key,100).allow());
    opportunity o{key,1,25,0,50};
    CHECK(!o.eligible(key,1,51,2523,true) && !o.eligible(key,1,10,2522,true));
}

static void pressure() {
    auto can = [](const char * full, int avail, int free, int swap, int used) {
        std::stringstream m, p, g;
        m << "MemFree: " << free*1024 << " kB\nActive(file): 0 kB\nInactive(file): 0 kB\n"
          << "SReclaimable: 0 kB\nSwapFree: " << swap*1024 << " kB\nMemAvailable: " << avail*1024 << " kB\n";
        p << "full avg10=" << full << " avg60=0.00\n";
        g << (uint64_t(used)<<20);
        return room(m,p,g,"8192",128u<<20);
    };
    CHECK(can("0.00",128,6144,8192,8192)); // no GTT charge for a RAM node
    CHECK(!can("15.0",256,6272,8192,8064));
    CHECK(!can("nan",256,6272,8192,8064));
    CHECK(!can("0.00",127,6272,8192,8064));
    CHECK(!can("0.00",256,6143,8192,8064));
    CHECK(!can("0.00",256,6272,8191,8064));
    CHECK(!can("0.00",256,6272,8192,8193));
    std::stringstream empty;
    CHECK(!room(empty,empty,empty,nullptr,1));
    lease<checkpoint> p;
    p.policy = mode::active;
    p.limit = 128;
    p.trace = {shape::plan(17649,2523,2048,2048),2523,10,500};
    checkpoint c{2523,1,{1}};
    CHECK(p.offer(c,1,100,128,false) && p.buffer.empty() && c.data.size() == 1);
}

int main() {
    pressure();
    CHECK(budget("128") == (128u<<20) && !budget(nullptr) && !budget("0"));
    for (const char * bad : {"-1", "+2", " 3", "12 ", "01", "on", "18446744073709551616"}) {
        CHECK(!budget(bad));
    }
    shapes();
    for (mode policy : {mode::shadow,mode::active}) {
        for (int request : {3346,5191}) {
            for (int i = 0; i < 16; ++i) {
                single_use(policy,i&1 ? 128 : 129,request,i&2,i&4,i&8);
            }
        }
    }
    feedback();
    puts("compatible prefix: shapes, 64 lifetime cases, unchanged victims, budget, feedback OK");
}
