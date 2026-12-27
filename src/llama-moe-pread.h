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

// [TAG_MOE_PREAD_EOF] Version 2 appends a table indexed by the same lane and slot.
struct eof_record {
    uint64_t dev, ino, size, offset;
};

struct layout_v2 {
    layout base;
    eof_record tails[lanes][capacity];
};

static_assert(sizeof(eof_record) == 32 && offsetof(layout_v2, tails) == sizeof(layout));
static_assert(sizeof(layout_v2) == 2363392);

inline bool use_eof(const char * fd, const char * version) {
    if (!version) return false;
    if (!fd || (std::strcmp(version, "1") && std::strcmp(version, "2"))) {
        throw std::invalid_argument("invalid MoE pread version or missing descriptor");
    }
    return version[0] == '2';
}

// Check the open source before pread. Its return value cannot establish the file boundary.
inline bool describe_eof(int fd, uint64_t size, uint64_t offset, size_t count, size_t need,
                         size_t align, eof_record & out) noexcept {
    struct stat st;
    if (!align || offset % align || count % align || !need || need >= count || count - need >= align ||
            offset >= size || size - offset != need || fstat(fd, &st) || !S_ISREG(st.st_mode) ||
            st.st_size <= 0 || uint64_t(st.st_size) != size) return false;
    out = { st.st_dev, st.st_ino, size, offset };
    return true;
}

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
    layout_v2 * v2 = nullptr;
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
            munmap(data, v2 ? sizeof(layout_v2) : sizeof(layout));
        }
    }

    void attach(const char * value, bool extended = false) {
        const size_t bytes = extended ? sizeof(layout_v2) : sizeof(layout);
        const int fd = parse_fd(value);
        struct stat st;
        struct statfs fs;
        if (data || fd < 0 || fstat(fd, &st) || st.st_mode != (S_IFREG | 0600) || st.st_uid != geteuid() ||
                st.st_nlink != 0 || st.st_size != off_t(bytes) || (fcntl(fd, F_GETFL) & (O_ACCMODE | O_APPEND)) != O_RDWR ||
                fstatfs(fd, &fs) || fs.f_type != 0x01021994 /* TMPFS_MAGIC */ || fcntl(fd, F_GET_SEALS) != seals) {
            throw std::invalid_argument("invalid MoE pread descriptor");
        }
        void * mem = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (mem == MAP_FAILED) throw std::runtime_error("cannot map MoE pread diagnostics");
        // Check the backing bytes before starting any C++ object lifetimes.
        const auto * raw = static_cast<const unsigned char *>(mem);
        size_t i = 0;
        while (i < bytes && !raw[i]) ++i;
        uint32_t expected = 0;
        if (i != bytes || !__atomic_compare_exchange_n(static_cast<uint32_t *>(mem), &expected,
                                                                1u, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            munmap(mem, bytes);
            throw std::invalid_argument("MoE pread descriptor already used");
        }
        if (extended) {
            v2 = ::new(mem) layout_v2;
            data = &v2->base;
        } else {
            data = ::new(mem) layout;
        }
        __atomic_store_n(&data->state, 1u, __ATOMIC_RELEASE);
        data->version = extended ? 2 : 1;
        data->pid     = getpid();
        data->workers = lanes;
        data->slots   = capacity;
        data->stride  = sizeof(event);
        data->registered = 0;
        data->header  = offsetof(layout, records);
        for (lane & w : data->worker) w = {};
    }

    bool extended() const noexcept { return v2 != nullptr; }

    // Under the direct reader lock, after the worker published its return.
    bool complete(size_t index, uint64_t count) const noexcept {
        if (!v2 || !published || __atomic_load_n(&data->state, __ATOMIC_ACQUIRE) != 2 ||
                __atomic_load_n(&data->worker[index].fault, __ATOMIC_ACQUIRE) ||
                __atomic_load_n(&data->worker[index].stamp, __ATOMIC_ACQUIRE) != 2*count) return false;
        if (!count) return true;
        const event & e = data->records[index][(count - 1) % capacity];
        return __atomic_load_n(&e.stamp, __ATOMIC_ACQUIRE) == 2*count && !e.error && e.rc > 0 &&
            uint32_t(e.rc) == (e.reserved ? e.reserved : e.count) && e.start_ns && e.end_ns >= e.start_ns;
    }

    void fault(uint32_t index) noexcept {
        __atomic_store_n(&data->worker[index].fault, 1u, __ATOMIC_RELEASE);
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
    ssize_t call(uint32_t index, uint32_t count, Read read, const eof_record & tail = {}) noexcept {
        lane & w = data->worker[index];
        const uint64_t last = __atomic_load_n(&w.stamp, __ATOMIC_RELAXED);
        if ((last & 1) || last > UINT64_MAX - 2) {
            __atomic_store_n(&w.fault, 1u, __ATOMIC_RELEASE);
            return read();
        }
        const size_t slot = (last/2) % capacity;
        event & e = data->records[index][slot];
        __atomic_exchange_n(&e.stamp, 0, __ATOMIC_ACQ_REL);
        e.end_ns = 0;
        e.count = count;
        e.rc = 0;
        e.error = 0;
        e.reserved = 0;
        if (v2) {
            v2->tails[index][slot] = tail;
            e.reserved = uint32_t(tail.size - tail.offset);
        }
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
