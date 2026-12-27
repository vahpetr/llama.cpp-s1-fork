#pragma once

// [TAG_MOE_DRAIN] Optional controller of a single direct reader. See docs/s1/DRAIN.md.
#include "llama-moe-pread.h"

#ifdef LLAMA_MOE_PREAD_SUPPORTED
#include <array>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <poll.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <thread>

namespace llama_moe_drain {

using packet = std::array<uint64_t, 24>;
static_assert(sizeof(packet) == 192 && llama_moe_pread::lanes == 8);
constexpr uint64_t magic = 0x5331445241494e01ULL;
constexpr uint64_t budget = 25000000;
enum op : uint64_t { hello = 1, hold, ack, resume, resumed, cancel, failed };
enum error : uint64_t { peer = 1, malformed, expired, publication, read_error, dispatch, stalled, cancelled = 256 };

inline uint64_t now() noexcept {
    timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) return 0;
    return uint64_t(t.tv_sec)*1000000000 + t.tv_nsec;
}

inline bool channel(int fd) {
    int type = 0;
    socklen_t len = sizeof(type);
    sockaddr addr{};
    socklen_t local = sizeof(addr), remote = sizeof(addr);
    ucred cred{};
    socklen_t size = sizeof(cred);
    return fd >= 3 && !getsockopt(fd, SOL_SOCKET, SO_TYPE, &type, &len) && type == SOCK_SEQPACKET &&
        !getsockname(fd, &addr, &local) && local == sizeof(sa_family_t) && addr.sa_family == AF_UNIX &&
        !getpeername(fd, &addr, &remote) && remote == sizeof(sa_family_t) && addr.sa_family == AF_UNIX &&
        !getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &size) && cred.uid == geteuid();
}

// All state transitions use the same lock as n_taken. Only the broker consumes commands.
// A worker may be descheduled just before entering pread. Its ticket still blocks ACK.
class gate {
    std::mutex & mutex;
    std::condition_variable & work;
    std::condition_variable & done;
    llama_moe_pread::observer & journal;
    int fd = -1;
    std::thread broker;
    bool stop = false;
    uint64_t cookie = 0, epoch = 0, last = 0, until = 0;
    uint64_t first_error = 0, taken = 0, active = 0;
    uint64_t issued[8]{};

    bool send_packet(const packet & p) const noexcept {
        return send(fd, p.data(), sizeof(p), MSG_DONTWAIT | MSG_NOSIGNAL) == ssize_t(sizeof(p));
    }

    bool receive(packet & p) const noexcept {
        iovec vec{p.data(), sizeof(p)};
        msghdr msg{};
        msg.msg_iov = &vec;
        msg.msg_iovlen = 1;
        return recvmsg(fd, &msg, MSG_DONTWAIT) == ssize_t(sizeof(p)) && !(msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC));
    }

    bool valid_time(uint64_t t) {
        if (t && t < until) return true;
        fail(expired);
        return false;
    }

    bool stable() const {
        for (size_t i = 0; i < 8; ++i) {
            if (!journal.complete(i, issued[i])) return false;
        }
        return true;
    }

    void abort_packet(const packet & p) {
        packet c{magic, cancel, cookie, epoch};
        c[23] = p[23];
        fail(c == p && p[23] && p[23] <= 255 ? cancelled + p[23] : uint64_t(malformed));
    }

    // While draining, only cancellation is valid. Do not wait for a blocked
    // reader to finish in order to notice a disconnect or a cancellation.
    bool interrupted() {
        pollfd f{fd, POLLIN, 0};
        const int n = poll(&f, 1, 0);
        if (!n) return false;
        packet p{};
        if (n > 0 && (f.revents & POLLIN) && receive(p)) abort_packet(p);
        else fail(peer);
        return true;
    }

    void command(const packet & p, packet & proof, std::unique_lock<std::mutex> & lock) {
        if (p[1] == cancel) {
            abort_packet(p);
            return;
        }
        if (!until) {
            const packet h{magic, hold, cookie, epoch + 1, p[4], p[5]};
            if (h != p || epoch == UINT64_MAX || p[4] <= last || p[5] <= p[4] || p[5] - p[4] != budget) {
                fail(malformed);
                return;
            }
            until = p[5];
            ++epoch;
            proof = p;
            proof[1] = ack;
            proof[6] = now();
            if (!valid_time(proof[6])) return;
            if (p[4] > proof[6]) {
                fail(malformed);
                return;
            }
            proof[8] = taken;
            proof[9] = active;
            while (active && !stop && !first_error) {
                const uint64_t t = now();
                if (!valid_time(t) || interrupted()) return;
                done.wait_for(lock, std::chrono::nanoseconds(until - t < 500000 ? until - t : 500000));
            }
            if (stop || first_error || interrupted()) return;
            if (!stable()) {
                fail(publication);
                return;
            }
            for (size_t i = 0; i < 8; ++i) proof[10 + i] = 2*issued[i];
            proof[7] = now();
            if (valid_time(proof[7]) && !send_packet(proof)) fail(peer);
            return;
        }
        // The controller independently verifies both complete scans, including identity,
        // I/O and D evidence. Check their ordering and the frozen publication here.
        packet r = proof;
        r[1] = resume;
        for (size_t i = 18; i <= 22; ++i) r[i] = p[i];
        const uint64_t t = now();
        if (!valid_time(t)) return;
        if (p != r || p[18] < proof[7] || p[19] <= p[18] || p[20] < p[19] ||
                p[20] - p[19] < 1000000 || p[21] <= p[20] || p[22] < p[21] || p[22] > t) {
            fail(malformed);
            return;
        }
        if (active || !stable()) {
            fail(publication);
            return;
        }
        if (interrupted()) return;
        r[1] = resumed;
        r[23] = now();
        if (!valid_time(r[23])) return;
        if (!send_packet(r)) {
            fail(peer);
            return;
        }
        last = now();
        if (!valid_time(last)) return;
        until = 0;
        work.notify_all();
        done.notify_all();
    }

    void run() {
        std::unique_lock<std::mutex> lock(mutex);
        packet proof{};
        while (!stop && !first_error) {
            const uint64_t t = now();
            if (until && !valid_time(t)) break;
            const timespec delay{0, until ? long(until - t) : 50000000L};
            pollfd f{fd, POLLIN, 0};
            lock.unlock();
            const int n = ppoll(&f, 1, &delay, nullptr);
            const int err = errno;
            lock.lock();
            if (stop || first_error) break;
            if (!n || (n < 0 && err == EINTR)) continue;
            packet p{};
            if (n < 0 || !(f.revents & POLLIN) || !receive(p) || (p[1] != cancel && f.revents != POLLIN)) {
                fail(peer);
                break;
            }
            command(p, proof, lock);
        }
        if (first_error && !stop) {
            packet p{magic, failed, cookie, epoch};
            p[23] = first_error;
            send_packet(p);
        }
    }

public:
    gate(std::mutex & m, std::condition_variable & w, std::condition_variable & d, llama_moe_pread::observer & j)
        : mutex(m), work(w), done(d), journal(j) {}

    // Called after the 8 workers register and before the first upload.
    void start(const char * value) {
        const int source = llama_moe_pread::parse_fd(value);
        if (fd >= 0 || !journal.extended() || !stable() || !channel(source) ||
                getrandom(&cookie, sizeof(cookie), GRND_NONBLOCK) != sizeof(cookie) || !cookie ||
                !(last = now()) || (fd = fcntl(source, F_DUPFD_CLOEXEC, 3)) < 0) {
            throw std::invalid_argument("invalid MoE drain channel or journal");
        }
        packet hi{magic, hello, cookie};
        hi[23] = getpid();
        if (!send_packet(hi)) throw std::runtime_error("cannot send MoE drain hello");
        broker = std::thread([this] { run(); });
    }

    ~gate() {
        if (fd < 0) return;
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
            shutdown(fd, SHUT_RDWR);
            done.notify_all();
        }
        if (broker.joinable()) broker.join();
        close(fd);
    }

    // Reader mutex required for each of the following methods.
    bool held() const { return until != 0; }
    uint64_t error_code() const { return first_error; }

    void fail(uint64_t reason) {
        if (!first_error) first_error = reason;
        done.notify_all();
        work.notify_all();
    }

    bool take(unsigned i) {
        if (first_error || held() || (active & (1u << i)) || issued[i] >= UINT64_MAX/2 || taken == UINT64_MAX) {
            fail(dispatch);
            return false;
        }
        active |= 1u << i;
        ++issued[i];
        ++taken;
        return true;
    }

    template<class Read>
    bool read(unsigned i, uint32_t count, size_t need, const llama_moe_pread::eof_record & tail,
              std::unique_lock<std::mutex> & lock, Read fn) {
        const ssize_t n = journal.call(i, count, [&] {
            lock.unlock(); // ticket and start stamp visible before HOLD
            return fn();
        }, tail);
        lock.lock();
        // EINTR and short reads are terminal. A retry would be a new issuance.
        return n > 0 && size_t(n) == need;
    }

    void finish(unsigned i, bool ok) {
        if (!ok) fail(read_error);
        if (!(active & (1u << i)) || !journal.complete(i, issued[i])) fail(publication);
        active &= ~(1u << i);
        done.notify_all();
    }
};

} // namespace llama_moe_drain
#endif
