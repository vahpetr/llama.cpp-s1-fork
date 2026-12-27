// [TAG_MOE_PREAD] Standalone Linux test. All input and observation files are anonymous.
#include "../src/llama-moe-pread.h"

#include <array>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>

#ifdef LLAMA_MOE_PREAD_SUPPORTED

using namespace llama_moe_pread;

#define check(x) do { if (!(x)) throw std::runtime_error("pread check failed: " #x); } while (0)

struct fixture {
    const int fd = memfd_create("", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    const std::string number = std::to_string(fd);

    fixture(size_t size = sizeof(layout), int flags = seals) {
        check(fd >= 3 && !fchmod(fd, 0600) && !ftruncate(fd, size));
        if (flags) check(!fcntl(fd, F_ADD_SEALS, flags));
    }

    ~fixture() { close(fd); }

    template<class T> T get(size_t offset) const {
        T item;
        check(pread(fd, &item, sizeof(item), offset) == ssize_t(sizeof(item)));
        return item;
    }

    void reject() const {
        try {
            observer bad;
            bad.attach(number.c_str());
        } catch (const std::invalid_argument &) {
            return;
        }
        check(false);
    }
};

static void descriptors() {
    check(parse_fd(nullptr) < 0 && parse_fd("3") == 3 && parse_fd("2147483647") == INT_MAX);
    for (const char * name : {"", "0", "1", "2", "03", "+3", "-3", " 3", "3 ", "3x", "2147483648"}) {
        check(parse_fd(name) < 0);
    }
    fixture(sizeof(layout) - 1).reject();
    fixture(sizeof(layout) + 1).reject();
    for (int missing : { F_SEAL_SHRINK, F_SEAL_GROW, F_SEAL_SEAL }) {
        fixture(sizeof(layout), seals ^ missing).reject();
    }
    fixture(sizeof(layout), seals | F_SEAL_WRITE).reject();
    fixture bad;
    check(!fchmod(bad.fd, 0640));
    bad.reject();
    check(!fchmod(bad.fd, 0600));
    check(!fcntl(bad.fd, F_SETFL, O_APPEND));
    bad.reject();
    check(!fcntl(bad.fd, F_SETFL, 0));
    check(pwrite(bad.fd, "X", 1, sizeof(layout) - 1) == 1);
    bad.reject();
    check(bad.get<uint32_t>(0) == 0);
}

static void workers() {
    fixture file;
    fixture input(512);
    std::array<std::thread, lanes> threads;
    std::array<uint32_t, lanes> tids{};
    std::mutex guard;
    std::condition_variable done;
    bool go = false;
    {
        observer log;
        log.attach(file.number.c_str());
        check(file.get<uint32_t>(0) == 1 && !log.ready());
        file.reject();
        for (uint32_t i = 0; i < lanes; ++i) {
            threads[i] = std::thread([&, i] {
                std::unique_lock<std::mutex> lock(guard);
                tids[i] = uint32_t(syscall(SYS_gettid));
                log.start(i);
                done.notify_all();
                done.wait(lock, [&] { return go; });
                lock.unlock();
                const size_t base = 4096 + i*capacity*sizeof(event);
                char buffer[1024];
                check(log.call(i, 1024, [&] {
                    event e = file.get<event>(base);
                    check(e.stamp == 1 && e.start_ns && !e.end_ns && e.count == 1024);
                    check(file.get<lane>(64 + 64*i).stamp == e.stamp);
                    return pread(input.fd, buffer, sizeof(buffer), 0);
                }) == 512);
                check(log.call(i, 512, [&] { return pread(input.fd, buffer, 512, 512); }) == 0);
                check(log.call(i, 512, [] { errno = EINTR; return -1; }) == -1 && errno == EINTR);
                check(log.call(i, 512, [&] { return pread(-1, buffer, 512, 0); }) == -1 && errno == EBADF);
                const int counts[] = { 512, 0, -1, -1 };
                const int errors[] = { 0, 0, EINTR, EBADF };
                uint64_t last = 0;
                for (uint32_t j = 0; j < 4; ++j) {
                    event e = file.get<event>(base + j*sizeof(event));
                    check(e.stamp == 2*(j + 1) && e.count == (j ? 512u : 1024u));
                    check(e.rc == counts[j] && int(e.error) == errors[j] && !e.reserved);
                    check(last <= e.start_ns && e.start_ns <= e.end_ns);
                    last = e.end_ns;
                }
                for (uint32_t j = 4; j <= capacity; ++j) {
                    check(log.call(i, 512, [&] { return pread(input.fd, buffer, 512, 0); }) == 512);
                }
            });
        }
        {
            std::unique_lock<std::mutex> lock(guard);
            done.wait(lock, [&] { return log.ready(); });
            const std::array<uint32_t, 8> expected = { 2, 1, uint32_t(getpid()), 8, 4096, 40, 8, 4096 };
            const auto header = file.get<std::array<uint32_t, 8>>(0);
            check(header == expected);
            go = true;
        }
        done.notify_all();
        for (auto & thread : threads) thread.join();
        for (uint32_t i = 0; i < lanes; ++i) {
            lane w = file.get<lane>(64 + i*64);
            check(w.tid == tids[i] && !w.fault && w.stamp == 2*(capacity + 1));
            for (uint32_t j = 0; j < i; ++j) check(tids[i] != tids[j]);
            event e = file.get<event>(4096 + i*capacity*sizeof(event));
            check(e.stamp == w.stamp && e.count == 512 && e.rc == 512 && !e.error && !e.reserved);
        }
    }
    check(file.get<uint32_t>(0) == 3);
    file.reject();
}

int main() {
    descriptors();
    workers();
    std::puts("PASS test-moe-pread");
}
#else
int main() { return 77; }
#endif
