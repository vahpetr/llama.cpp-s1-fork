#include "server-prefix-checkpoint.h"

#include <cstdio>
#include <cstdlib>
#include <list>

#define CHECK(e) do { if (!(e)) { fprintf(stderr, "%d: %s\n", __LINE__, #e); std::exit(1); } } while (false)

using namespace server_prefix;
using ring = std::list<point>;

static const auto discard = [](auto &, bool) {};

// Compare the unprotected path with the pre-policy code at every limit,
// including the restored pin, previous tasks and the two entries at the end.
static void legacy() {
    for (int count = 0; count <= 9; ++count) {
        for (int limit = 1; limit <= 9; ++limit) {
            for (int pin = -1; pin < count; ++pin) {
                for (int split = 0; split <= count; ++split) {
                    ring old;
                    for (int i = 0; i < count; ++i) {
                        old.push_back({ 10 * i, i < split ? 1 : 2, 0, 10 * i - 1 });
                    }
                    ring current = old;
                    int64_t last = -1;
                    for (auto it = old.begin(); old.size() + 1 >= (size_t) limit && it != old.end();) {
                        if (it->id_task != 2 && last >= 0 && it->n_tokens <= last + 10 && it->n_tokens != 10 * pin) {
                            it = old.erase(it);
                        } else {
                            last = it++->n_tokens;
                        }
                    }
                    while (old.size() >= (size_t) limit) {
                        auto victim = old.begin();
                        if (old.size() > 1 && victim->n_tokens == 10 * pin) { ++victim; }
                        old.erase(victim);
                    }
                    retire(current, limit, 10, 2, 10 * pin, -1, discard);
                    CHECK(current.size() == old.size());
                    for (const auto & p : old) {
                        CHECK(current.front().n_tokens == p.n_tokens);
                        current.pop_front();
                    }
                }
            }
        }
    }
}

static void branch(mode policy, bool swa, bool long_history) {
    ring checkpoints;
    ghost other;
    const int h = 3072;
    for (int n : { h, 7488, 12032, 16384, 18428, 24576 }) {
        if (n == 24576 && !long_history) { break; }
        point p{ n, 1, swa ? n - 2048 : n - 1, n - 1 };
        other.prepare(checkpoints, policy, h, p, 4, 4096, -1);
        retire(checkpoints, 4, 4096, 1, -1, policy == mode::active ? h : -1, discard);
        checkpoints.push_back(p);
        CHECK(checkpoints.size() <= 4);
    }
    const int v = long_history ? 12032 : 7488;
    const int offset = swa ? 1 : 0;
    CHECK(checkpoints.front().n_tokens == (policy == mode::active ? h : v));
    auto probe = [&](int depth, int window) {
        return other.compare(checkpoints, policy, depth, std::max(0, depth - window), false, 4096);
    };
    const int window = swa ? 2048 : 0;
    auto win = probe(h + 64, window);
    CHECK(win.known && win.keep == h && win.victim == v);
    CHECK(win.base == 0 && win.alt == h - offset);
    auto loss = probe(v + 64, window);
    CHECK(loss.known && loss.base == v - offset && loss.alt == h - offset);
    auto early = probe(100, window);
    CHECK(early.known && early.base == 0 && early.alt == 0);
    auto late = probe(18000, window);
    CHECK(late.known && late.base == late.alt);
    if (swa) { CHECK(probe(h, 2048).alt == 0); } // strict lower window bound
    CHECK(!other.compare(checkpoints, policy, v + 64, v + 64 - window, true, 4096).known);
    CHECK(other.compare(checkpoints, policy, h + 64, h + 64 - window, true, 4096).known);
    other = {};
    CHECK(!other.compare(checkpoints, policy, h + 64, h + 64, false, 4096).known);
}

int main() {
    CHECK(parse(nullptr) == mode::off && parse("off") == mode::off && parse("1") == mode::off);
    CHECK(parse("activeX") == mode::off && parse("active") == mode::active && parse("shadow") == mode::shadow);
    CHECK(candidate(1, true, 4096) == -1 && candidate(4095, true, 4096) == 4095);
    CHECK(candidate(4096, true, 4096) == -1 && candidate(8192, false, 4096) == 8192);
    legacy();
    for (auto p : { mode::shadow, mode::active }) {
        for (bool swa : {false, true}) {
            for (bool longer : {false, true}) { branch(p, swa, longer); }
        }
    }
    ring spacing{{100,1,0,99}, {110,1,0,109}, {300,2,0,299}};
    retire(spacing, 4, 10, 2, -1, 110, discard);
    CHECK(spacing.size() == 3);
    ring pin{{100,1,0,99}, {200,1,0,199}, {300,1,0,299}, {400,1,0,399}};
    retire(pin, 4, 10, 2, 200, 100, discard);
    CHECK(pin.size() == 3 && pin.front().n_tokens == 200 && pin.back().n_tokens == 400);
    puts("prefix checkpoint: legacy, restored pin, spacing, hybrid/SWA, repeated pressure and ghost gain/loss OK");
}
