/* directio.h -- the file tier's reader (spec §5.4): O_DIRECT reads into pinned buffers, used by
 * the weight tier and the KV tier.
 *
 * The page cache is avoided for two reasons:
 *   - it is a second copy of every byte already headed for a pinned buffer;
 *   - it evicts. A large tier read through the page cache throws out the mapped `.rad` pool's
 *     pages, which shows up later as an untraceable decode stall.
 *
 * O_DIRECT requires the file offset, transfer length and buffer address to be block-aligned.
 * rad_dev_alloc memory is (host.cpp) and .rad pads movement units to RAD_ALIGN_UNIT
 * (rad_format.h), so every mover read takes the unbounced path. The bounce is for other callers.
 */
#pragma once
#include <atomic>
#include <cstdint>

namespace rad {

/* Bytes the drive has returned through this reader, monotonically. The stall watchdog (aql.cpp)
 * counts this alongside an engine's queues' read indices: per-engine buckets keep one model's
 * file-tier reads from hiding a hung engine, while owner 0 reads the process total. */
constexpr int kDioOwnerSlots = 64;
inline std::atomic<uint64_t> dio_progress{0};
inline std::atomic<uint64_t> dio_progress_owner[kDioOwnerSlots]{};

inline uint64_t dio_progress_for(int owner) {
    if (owner > 0)
        return dio_progress_owner[(unsigned)owner % kDioOwnerSlots].load(std::memory_order_relaxed);
    return dio_progress.load(std::memory_order_relaxed);
}

enum {
    RAD_DIO_READ   = 1,
    RAD_DIO_WRITE  = 2,      /* implies read: a partial block is a read-modify-write */
    RAD_DIO_CREATE = 4,
    RAD_DIO_TRUNC  = 8,

    /* Open buffered when the filesystem refuses O_DIRECT, instead of failing. Off by default: a
     * silent buffered fallback makes the weight tier ~3x slower and is invisible in a profile.
     * For tests, which run on whatever /tmp is. */
    RAD_DIO_ALLOW_BUFFERED = 16,

    /* Open directly without O_DIRECT (intentionally using the Linux page cache, no warning). */
    RAD_DIO_BUFFERED = 32,

    /* Refuse to follow a symlink at the final path component (for private spill/park files). */
    RAD_DIO_NOFOLLOW = 64,
};

class DirectFile {
public:
    DirectFile() = default;
    ~DirectFile();
    DirectFile(const DirectFile&)            = delete;
    DirectFile& operator=(const DirectFile&) = delete;

    /* RAD_OK, or a negative RAD_E_*. `flags` is the RAD_DIO_* set above. */
    int  open(const char* path, int flags);
    /* Create a new visible named file at `path` (O_CREAT | O_EXCL | O_RDWR, plus O_DIRECT unless
     * RAD_DIO_BUFFERED is set; falls back to buffered I/O when RAD_DIO_ALLOW_BUFFERED is set and
     * the filesystem refuses O_DIRECT). On EEXIST, preserves errno == EEXIST and returns RAD_E_IO
     * without logging an error so callers can retry with a new filename. */
    int  open_named(const char* path, int flags);
    void close();

    bool    is_open() const { return fd_ >= 0; }
    /* Whether the open actually got O_DIRECT. False only under RAD_DIO_ALLOW_BUFFERED. */
    bool    direct() const  { return direct_; }
    int     fd() const      { return fd_; }
    int64_t size() const;
    /* True when the open descriptor refers to a regular file owned by the current effective UID
     * with no group or world write permissions. Optionally returns its (st_dev, st_ino). */
    bool    is_owned_regular(uint64_t* dev = nullptr, uint64_t* ino = nullptr) const;

    /* Exact reads and writes: a short transfer is RAD_E_IO, never a partial success, so callers
     * need no byte-count check.
     *
     * Thread safety: concurrent read_at()/write_at() calls on the same DirectFile are safe ONLY
     * when every call takes the aligned fast path (off, bytes, and dst/src address are all
     * multiples of alignment()), where each call issues a stateless pread/pwrite. Misaligned calls
     * share the unsynchronized internal bounce buffer and are NOT thread-safe. */
    int  read_at(void* dst, int64_t off, int64_t bytes);
    /* An extent rounded out to the alignment, which may end past end of file: the rounding of a
     * range in the file's last, partial block. Reads `bytes` (or to end of file) and succeeds when
     * at least the first `need` bytes arrived, so the rounding never needs the file to be padded. */
    int  read_covering(void* dst, int64_t off, int64_t bytes, int64_t need);
    int  write_at(const void* src, int64_t off, int64_t bytes);

    /* The alignment every fast-path extent must satisfy. A fixed 4096 rather than the device's
     * logical block size (often 512, see STATX_DIOALIGN): it covers every real requirement, equals
     * RAD_ALIGN_UNIT, and keeps behaviour independent of the filesystem. */
    static constexpr int64_t alignment() { return 4096; }

private:
    int  bounce_ready();

    int      fd_      = -1;
    bool     direct_  = false;
    uint8_t* bounce_  = nullptr;
    int64_t  bounce_bytes_ = 0;
};

}  /* namespace rad */
