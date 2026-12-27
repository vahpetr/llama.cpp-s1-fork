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

    void reject(bool extended = false) const {
        try {
            observer bad;
            bad.attach(number.c_str(), extended);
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

// [TAG_MOE_PREAD_EOF] Anonymous inputs model the return sizes of two unaligned file ends.
static void file_ends() {
    check(!use_eof(nullptr, nullptr) && !use_eof("3", "1") && use_eof("3", "2"));
    for (const char * version : {"", "0", "02", "3", "2x", "2"}) {
        try {
            use_eof(std::strcmp(version, "2") ? "3" : nullptr, version);
            check(false);
        } catch (const std::invalid_argument &) {}
    }
    fixture().reject(true);
    fixture bad(sizeof(layout_v2));
    bad.reject();
    check(pwrite(bad.fd, "X", 1, sizeof(layout_v2)-1) == 1);
    bad.reject(true);

    fixture file(sizeof(layout_v2));
    observer log;
    log.attach(file.number.c_str(), true);
    check(log.extended() && file.get<uint32_t>(4) == 2);
    log.start(0);
    uint32_t slot = 0;
    char buf[1024];
    for (uint32_t missing : {384, 416}) {
        const uint32_t need = sizeof(buf) - missing;
        const uint32_t size = 512 + need;
        fixture input(size);
        struct stat st;
        check(!fstat(input.fd, &st));
        eof_record tail{};
        check(!describe_eof(input.fd, size+1, 512, 1024, need+1, 512, tail));
        check(!describe_eof(input.fd, size, 512, 1024, need-1, 512, tail));
        check(!describe_eof(input.fd, size, 513, 1024, need-1, 512, tail));
        check(!describe_eof(-1, size, 512, 1024, need, 512, tail));
        check(describe_eof(input.fd, size, 512, 1024, need, 512, tail));
        const auto inspect = [&](bool eof) {
            const auto e = file.get<event>(4096 + slot*sizeof(event));
            const auto r = file.get<eof_record>(sizeof(layout) + slot*sizeof(eof_record));
            check(e.count == sizeof(buf) && !e.error && e.reserved == (eof ? need : 0));
            if (eof) {
                check(r.dev == st.st_dev && r.ino == st.st_ino && r.size == size && r.offset == 512);
                check(r.size - r.offset == e.reserved);
            } else {
                check(!r.dev && !r.ino && !r.size && !r.offset);
            }
            return e;
        };
        const auto read = [&] { return pread(input.fd, buf, sizeof(buf), 512); };
        check(log.call(0, sizeof(buf), [&] {
            check(inspect(true).stamp == 2*slot+1); // already published before the read
            return read();
        }, tail) == need);
        event e = inspect(true);
        check(e.stamp == 2*slot+2 && e.rc == int(need));
        ++slot;
        check(log.call(0, sizeof(buf), [&] { return int(need)-1; }, tail) == need-1);
        check(inspect(true).rc < int(need));
        ++slot;
        check(log.call(0, sizeof(buf), read) == need);
        check(inspect(false).rc < int(sizeof(buf))); // a short return cannot create an EOF record
        ++slot;
    }
    for (; slot <= capacity; ++slot) {
        check(log.call(0, 512, [] { return 512; }) == 512);
    }
    const auto reused = file.get<eof_record>(sizeof(layout));
    check(!reused.dev && !reused.ino && !reused.size && !reused.offset && !file.get<event>(4096).reserved);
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
    file_ends();
    workers();
    std::puts("PASS test-moe-pread");
}
#else
int main() { return 77; }
#endif
