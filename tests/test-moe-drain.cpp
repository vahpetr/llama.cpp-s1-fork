// Standalone CPU checks. No external files or named sockets.
#include "../src/llama-moe-drain.h"
#include "../src/llama-moe-cache.h"

#ifdef LLAMA_MOE_PREAD_SUPPORTED
#include <cstdio>
#include <memory>
#include <string>

namespace {
using namespace llama_moe_drain;
using namespace llama_moe_pread;
#define check(x) do { if (!(x)) throw std::runtime_error("drain check failed: " #x); } while (0)

struct fixture {
    std::mutex m;
    std::condition_variable work, done;
    observer journal;
    int mem = memfd_create("", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    int s[2]{-1,-1};
    uint64_t cookie = 0;
    std::unique_ptr<gate> g;
    explicit fixture(bool start = true, bool v2 = true) {
        check(mem >= 3 && !fchmod(mem, 0600) && !ftruncate(mem, v2 ? sizeof(layout_v2) : sizeof(layout)));
        check(!fcntl(mem, F_ADD_SEALS, seals));
        journal.attach(std::to_string(mem).c_str(), v2);
        for (unsigned i = 0; i < 8; ++i) {
            std::thread([&, i] { journal.start(i); }).join();
        }
        check(journal.ready());
        check(!socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, s));
        g = std::make_unique<gate>(m, work, done, journal);
        if (!start) return;
        g->start(std::to_string(s[0]).c_str());
        packet p = get();
        packet expect{magic, hello, p[2]};
        expect[23] = getpid();
        check(p == expect && p[2] != 0);
        cookie = p[2];
    }
    ~fixture() {
        g.reset();
        close(mem);
        close(s[0]);
        if (s[1] >= 0) close(s[1]);
    }
    void put(const packet & p, size_t n = sizeof(packet)) {
        check(send(s[1], p.data(), n, MSG_NOSIGNAL) == ssize_t(n));
    }
    packet get() {
        pollfd f{s[1], POLLIN, 0};
        check(poll(&f, 1, 1000) == 1 && (f.revents & POLLIN));
        packet p{};
        check(recv(s[1], p.data(), sizeof(p), MSG_TRUNC) == ssize_t(sizeof(p)));
        return p;
    }
    packet request(uint64_t id = 1) const {
        const auto t = now();
        return {magic, hold, cookie, id, t, t + budget};
    }
    void denied(uint64_t code) {
        std::unique_lock<std::mutex> l(m);
        check(done.wait_for(l, std::chrono::seconds(1), [&] { return g->error_code(); }));
        check(g->error_code() == code);
        g->fail(dispatch);
        check(!g->take(0) && g->error_code() == code);
    }
    packet cancel_request(uint64_t id) const {
        packet p{magic, cancel, cookie, id};
        p[23] = 37;
        return p;
    }
    // Scanner stand-in. Only the time ordering and the echo are tested here.
    packet resume_request(packet p) {
        check(p[1] == ack);
        p[1] = resume;
        p[18] = now();
        p[19] = now();
        std::this_thread::sleep_for(std::chrono::microseconds(1100));
        p[20] = now();
        p[21] = now();
        p[22] = now();
        return p;
    }
};

void rejected_start() {
    for (int i = 0; i < 3; ++i) {
        fixture f(false, i != 0);
        const int fd = i == 1 ? f.mem : f.s[0];
        if (i == 2) { close(f.s[1]); f.s[1] = -1; }
        bool refused = false;
        try { f.g->start(std::to_string(fd).c_str()); }
        catch (const std::exception &) { refused = true; }
        check(refused);
    }
}

void barrier(bool cancel_active) {
    fixture f;
    size_t blocked = 0;
    bool release = false;
    std::thread readers[8];
    // Hold each call inside the real v2 journal, then release all eight.
    for (unsigned i = 0; i < 8; ++i) {
        readers[i] = std::thread([&, i] {
            std::unique_lock<std::mutex> l(f.m);
            check(f.g->take(i));
            const bool ok = f.g->read(i, 512, 512, {}, l, [&] {
                std::unique_lock<std::mutex> x(f.m);
                ++blocked;
                f.done.notify_all();
                f.work.wait(x, [&] { return release || f.g->error_code(); });
                return 512;
            });
            f.g->finish(i, ok);
        });
    }
    {
        std::unique_lock<std::mutex> l(f.m);
        check(f.done.wait_for(l, std::chrono::seconds(1), [&] { return blocked == 8; }));
    }
    packet p = f.request();
    f.put(p);
    for (;;) {
        std::unique_lock<std::mutex> l(f.m);
        if (f.g->held()) break;
        check(now() < p[5]);
        f.done.wait_for(l, std::chrono::microseconds(100));
    }
    pollfd ready{f.s[1], POLLIN, 0};
    check(!poll(&ready, 1, 0));
    if (cancel_active) {
        f.put(f.cancel_request(1));
    } else {
        std::lock_guard<std::mutex> l(f.m);
        release = true;
        f.work.notify_all();
    }
    for (auto & reader : readers) reader.join();
    const packet a = f.get();
    if (cancel_active) {
        f.denied(cancelled + 37);
        check(a[1] == failed && a[3] == 1 && a[23] == cancelled + 37);
        return;
    }
    p[1] = ack;
    p[6] = a[6];
    p[7] = a[7];
    p[8] = 8;
    p[9] = 255;
    for (unsigned i = 0; i < 8; ++i) p[10+i] = 2;
    check(a == p && a[6] >= a[4] && a[7] >= a[6] && a[7] < a[5]);
    const packet r = f.resume_request(a);
    f.put(r);
    const packet result = f.get();
    packet expected = r;
    expected[1] = resumed;
    expected[23] = result[23];
    check(result == expected && result[23] >= r[22] && result[23] < r[5]);
    {
        std::unique_lock<std::mutex> l(f.m);
        check(!f.g->held() && f.g->take(0));
        const eof_record tail{1, 2, 128, 0};
        const bool ok = f.g->read(0, 512, 128, tail, l, [] { return 128; });
        f.g->finish(0, ok);
        check(ok && !f.g->error_code());
    }
    f.put(f.request(2));
    const auto a2 = f.get();
    check(a2[1] == ack && a2[3] == 2 && a2[8] == 9 && !a2[9] && a2[10] == 4);
    f.put(r); // replay a receipt from the preceding epoch
    f.denied(malformed);
}

void refusals() {
    // llama_init_from_model catches std::exception on a transport error
    // between HELLO and the first graph.
    bool caught = false;
    try { throw llama_moe_drain_error{peer}; }
    catch (const std::exception & e) { caught = e.what()[0] != 0; }
    check(caught);
    { fixture f; } // no HOLD, normal shutdown
    { fixture f; f.put(f.request()); check(f.get()[1] == ack); } // joined during HOLD
    { fixture f; f.put(f.cancel_request(0)); f.denied(cancelled + 37); }
    { fixture f; close(f.s[1]); f.s[1] = -1; f.denied(peer); }
    { fixture f; f.put(f.request(), 16); f.denied(peer); }
    { fixture f; f.put(f.request()); check(f.get()[1] == ack); f.denied(expired); }
    {
        fixture f;
        {
            std::lock_guard<std::mutex> l(f.m);
            check(f.g->take(0));
        }
        f.put(f.request());
        f.denied(expired); // no return, no ACK
        const auto p = f.get();
        check(p[1] == failed && p[23] == expired);
    }
    {
        fixture f;
        auto p = f.request();
        p[4] += budget;
        p[5] += budget;
        f.put(p);
        f.denied(malformed); // future start
    }
    {
        fixture f;
        f.put(f.request());
        auto r = f.resume_request(f.get());
        r[20] = r[19] + 999999;
        f.put(r);
        f.denied(malformed);
    }
    for (unsigned i : {0, 1, 2, 3, 4, 5, 6, 23}) {
        fixture f;
        auto p = f.request();
        ++p[i];
        f.put(p);
        f.denied(malformed);
    }
    for (unsigned i : {2, 3, 4, 6, 7, 8, 9, 10, 17, 18, 19, 20, 21, 22, 23}) {
        fixture f;
        f.put(f.request());
        auto r = f.resume_request(f.get());
        if (i < 18 || i == 23) ++r[i];
        else r[i] = 0;
        f.put(r);
        f.denied(malformed);
    }
    for (int rc : {-1, 0, 96, 128}) {
        fixture f;
        std::unique_lock<std::mutex> l(f.m);
        unsigned calls = 0;
        check(f.g->take(0));
        const bool ok = f.g->read(0, 512, 512, {}, l, [&] { ++calls; errno = EINTR; return rc; });
        f.g->finish(0, ok);
        check(calls == 1 && !ok && f.g->error_code() == read_error && !f.g->take(1));
    }
    { fixture f; f.journal.fault(2); f.put(f.request()); f.denied(publication); }
    {
        fixture f;
        std::lock_guard<std::mutex> l(f.m);
        check(f.g->take(1));
        f.g->finish(1, true); // no publication
        check(f.g->error_code() == publication);
    }
}

} // namespace

int main() {
    rejected_start();
    barrier(false);
    barrier(true);
    refusals();
    std::puts("PASS test-moe-drain");
}
#else
int main() { return 77; }
#endif
