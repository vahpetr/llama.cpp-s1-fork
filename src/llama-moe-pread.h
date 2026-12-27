#pragma once

// [TAG_MOE_PREAD] Optional, process-local diagnostic for the direct reader.
// The controller owns the anonymous file and supplies a separate one for each reader.
#if defined(__linux__) && defined(__x86_64__) && defined(__GNUC__)
#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <new>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#if defined(F_GET_SEALS) && defined(SYS_gettid)
#define LLAMA_MOE_PREAD_SUPPORTED

namespace llama_moe_pread {

constexpr uint32_t lanes = 8;
constexpr uint32_t capacity = 4096;
constexpr int seals = F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW;

struct event {
    uint64_t stamp, start_ns, end_ns;
    uint32_t count;
    int32_t  rc;
    uint32_t error, reserved;
};

struct alignas(64) lane {
    uint32_t tid, fault;
    uint64_t stamp;
};

struct layout {
    uint32_t state, version, pid, workers, slots, stride, registered, header;
    lane worker[lanes];
    alignas(4096) event records[lanes][capacity];
};

static_assert(sizeof(event) == 40 && sizeof(lane) == 64 && offsetof(layout, worker) == 64);
static_assert(offsetof(layout, records) == 4096 && sizeof(layout) == 1314816);
static_assert(__atomic_always_lock_free(8, nullptr));

inline int parse_fd(const char * value) {
    if (!value || *value < '1' || *value > '9') return -1;
    int fd = 0;
    while (*value) {
        const int digit = *value++ - '0';
        if (digit < 0 || digit > 9 || fd > (INT_MAX - digit)/10) return -1;
        fd = fd*10 + digit;
    }
    return fd >= 3 ? fd : -1;
}

class observer {
    layout * data = nullptr;
    uint32_t workers = 0;
    bool published = false;

    static uint64_t now() noexcept {
        timespec ts;
        if (clock_gettime(CLOCK_MONOTONIC, &ts)) return 0;
        return uint64_t(ts.tv_sec)*1000000000 + ts.tv_nsec;
    }

public:
    observer() = default;
    observer(const observer &) = delete;
    observer & operator=(const observer &) = delete;

    ~observer() {
        if (data) {
            // The reader joins all workers before destroying the mapping.
            if (published) __atomic_store_n(&data->state, 3u, __ATOMIC_RELEASE);
            munmap(data, sizeof(layout));
        }
    }

    void attach(const char * value) {
        const int fd = parse_fd(value);
        struct stat st;
        struct statfs fs;
        if (data || fd < 0 || fstat(fd, &st) || st.st_mode != (S_IFREG | 0600) || st.st_uid != geteuid() ||
                st.st_nlink != 0 || st.st_size != sizeof(layout) || (fcntl(fd, F_GETFL) & (O_ACCMODE | O_APPEND)) != O_RDWR ||
                fstatfs(fd, &fs) || fs.f_type != 0x01021994 /* TMPFS_MAGIC */ || fcntl(fd, F_GET_SEALS) != seals) {
            throw std::invalid_argument("invalid MoE pread descriptor");
        }
        void * mem = mmap(nullptr, sizeof(layout), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (mem == MAP_FAILED) throw std::runtime_error("cannot map MoE pread diagnostics");
        // Check the backing bytes before starting any C++ object lifetimes.
        const auto * raw = static_cast<const unsigned char *>(mem);
        size_t i = 0;
        while (i < sizeof(layout) && !raw[i]) ++i;
        uint32_t expected = 0;
        if (i != sizeof(layout) || !__atomic_compare_exchange_n(static_cast<uint32_t *>(mem), &expected,
                                                                1u, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            munmap(mem, sizeof(layout));
            throw std::invalid_argument("MoE pread descriptor already used");
        }
        data = ::new(mem) layout;
        __atomic_store_n(&data->state, 1u, __ATOMIC_RELEASE);
        data->version = 1;
        data->pid     = getpid();
        data->workers = lanes;
        data->slots   = capacity;
        data->stride  = sizeof(event);
        data->registered = 0;
        data->header  = offsetof(layout, records);
        for (lane & w : data->worker) w = {};
    }

    // Called under the reader mutex. No work is dispatched until all TIDs are known.
    void start(uint32_t index) noexcept {
        const long tid = syscall(SYS_gettid);
        if (tid > 0) data->worker[index].tid = uint32_t(tid);
        data->registered = ++workers;
    }

    bool ready() {
        if (workers != lanes) return false;
        for (const lane & w : data->worker) {
            if (!w.tid) throw std::runtime_error("missing MoE reader TID");
        }
        __atomic_store_n(&data->state, 2u, __ATOMIC_RELEASE);
        published = true;
        return true;
    }

    // One writer per lane. Invalidate the slot before reuse. Only an unchanged
    // nonzero even stamp publishes a complete event. Readers must check for gaps.
    template<class Read>
    ssize_t call(uint32_t index, uint32_t count, Read read) noexcept {
        lane & w = data->worker[index];
        const uint64_t last = __atomic_load_n(&w.stamp, __ATOMIC_RELAXED);
        if ((last & 1) || last > UINT64_MAX - 2) {
            __atomic_store_n(&w.fault, 1u, __ATOMIC_RELEASE);
            return read();
        }
        event & e = data->records[index][(last/2) % capacity];
        __atomic_exchange_n(&e.stamp, 0, __ATOMIC_ACQ_REL);
        e.end_ns = 0;
        e.count = count;
        e.rc = 0;
        e.error = 0;
        e.reserved = 0;
        e.start_ns = now();
        __atomic_store_n(&e.stamp, last + 1, __ATOMIC_RELEASE);
        __atomic_store_n(&w.stamp, last + 1, __ATOMIC_RELEASE);
        const ssize_t rc = read();
        const int saved = errno;
        const uint64_t end = now();
        __atomic_exchange_n(&e.stamp, 0, __ATOMIC_ACQ_REL);
        e.end_ns = end;
        e.rc = int32_t(rc);
        e.error = rc < 0 ? saved : 0;
        if (!e.start_ns || end < e.start_ns) __atomic_store_n(&w.fault, 1u, __ATOMIC_RELEASE);
        __atomic_store_n(&e.stamp, last + 2, __ATOMIC_RELEASE);
        __atomic_store_n(&w.stamp, last + 2, __ATOMIC_RELEASE);
        errno = saved;
        return rc;
    }
};

} // namespace llama_moe_pread
#endif
#endif
