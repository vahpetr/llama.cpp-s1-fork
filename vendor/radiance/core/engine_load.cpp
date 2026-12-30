/* engine_load.cpp -- weight loading, relayout, refill, host-pool filling, and expert profile load.
 *
 * Extracted from core/engine_bringup.cpp; also included directly by loader unit tests under
 * RAD_LOADER_INTERNALS_TEST to test the private transfer/fill helpers.
 */
#include "engine_priv.h"
#include "rad_internal.h"
#include "engine_hostmem.h"
#include "build/rad_build.h"
#include "device/device.h"
#include "device/directio.h"
#include "format/radfile.h"
#include "format/share.h"
#include "format/table_copy.h"
#include "format/table_share.h"
#include "rad_plugin.h"

#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <thread>
#include <utility>
#include <vector>

namespace rad {

#ifdef RAD_LOADER_INTERNALS_TEST
/* The actual private helpers, with distinct linkage for backend-failure injection. */
namespace loader_test {
#endif

/* ================================================================== 6. load */
/* Weights are filled according to the plan. The mover has already reserved every slot and
 * published each weight's address, so this copies this rank's shard of each declared weight from
 * its container entry into place.
 *
 * The container holds whole weights (unless converted pre-sharded) and the plugin declared
 * dimensions already divided (spec §9), so slicing happens here, the only place that knows a
 * weight is part of a larger one. A row shard is a contiguous range of dim 0; a column shard
 * needs a 2D copy. */

/* One run of container bytes and its destination, emitted by the walk and consumed by the sweep.
 * `ny == 1` with `span == wb` is one contiguous range; otherwise a column share of `ny` pieces of
 * `wb` bytes every `sp`. With `stage >= 0` it fills that staged weight's input at offset `dst`
 * instead of the weight's home. */
struct LoadRun {
    int64_t  foff;      /* first container byte the run reads */
    int64_t  span;      /* container bytes it covers, its own internal gaps included */
    uint8_t* dst;       /* the destination, or the offset into the staged input */
    int64_t  wb;        /* bytes in one contiguous piece */
    int64_t  sp;        /* container bytes from the start of one piece to the next */
    int64_t  ny;        /* how many pieces */
    int32_t  rank;      /* which rank's stream carries the copy */
    int32_t  dev;       /* the destination is device memory; 0 is a host pool and a plain memcpy */
    int32_t  stage;     /* the staged weight it fills, or -1 */
};

/* ================================================================== the relayout pool
 *
 * Weights the loader must rearrange (spec §4.3): the resolved kernel stores something other than
 * the canonical planes (a fragment order, a per-row scale tail), or the declaration converts bf16
 * to f32, or f32 to bf16. The sweep copies the weight's planes into a host input; once all bytes
 * arrive, a worker produces the stored form, directly into its host pool slot or, for VRAM,
 * into the pool's pinned ring (PinRing), which the copies to the card read. A weight whose planes
 * all lie in one window is relaid from the window instead, with no input (plan_direct): read in
 * place when each plane is one dense run (a whole model at --tp 1, a row share at more), gathered
 * into the worker's scratch first when it is not (a column share, a fused tensor's two blocks)
 * and is small enough. A larger one is still gathered into an input.
 *
 * It must keep pace with the disk (Qwen3.8-27B-FP8 rearranges 24 GiB of 29 per load; one thread
 * runs at a fraction of 7 GB/s), so it is a thread pool and the sweep only reads. The copies out
 * of sweep windows (into staged inputs or host pool slots) are also the pool's, done before any
 * relayout, because a window cannot be refilled until they finish.
 *
 * The pool holds a bounded amount, since staged inputs are host copies and a model exceeds host
 * memory. A new input waits for room only while finished work will free some (an incomplete
 * weight cannot be relaid, so waiting on it would deadlock); otherwise it is taken anyway. */
struct StagedWeight {
    const Program* prog = nullptr;
    size_t   wi = 0;
    int      device = 0;
    uint8_t* dst = nullptr;     /* where the stored form goes */
    bool     dev = false;       /* ...in device memory */
    int64_t  in_bytes = 0;
    int64_t  plane_off[RAD_ENC_MAX_PLANES] = {0};
    int64_t  remaining = 0;     /* bytes the sweep has yet to deliver */
    bool     reserved = false;  /* its input counts against the pool's budget */
    uint8_t* in = nullptr;      /* its input: in the pool's region, or its own allocation */
    bool     own = false;       /* ...its own, because the region had no hole that size */
    /* A checkpoint weight has no sweep: the worker fills its input from the mapped tensors
     * itself, so reads run on all workers in parallel. */
    std::function<int(uint8_t* in)> fill;
    /* A refill's: only the parts of the stored form inside these sorted [lo, hi) ranges are
     * written (the rest of the weight lies in memory that is not this refill's); null writes it
     * whole. */
    const std::vector<std::pair<uint8_t*, uint8_t*>>* clip = nullptr;
    /* Relaid straight out of a sweep window, with no copy into an input: every plane is one dense
     * run, and all of them lie in container bytes [direct_lo, direct_hi), plane k from
     * plane_foff[k]. direct_lo < 0 when the planes need gathering. RelayoutPool::plan_direct. */
    int64_t  direct_lo = -1, direct_hi = -1;
    int64_t  plane_foff[RAD_ENC_MAX_PLANES] = {0};
    bool     direct_issued = false;   /* sweep thread: its job went to the pool */
    /* A weight whose runs all lie in [direct_lo, direct_hi) but are not one dense run a plane (a
     * column share, a fused tensor's two blocks): its runs, gathered by the worker that relays it
     * into scratch of its own just before the relayout. Empty for a dense direct weight. */
    std::vector<LoadRun> gather;

    /* Places the input's `n` planes one after another, each 64-byte aligned, and sets in_bytes
     * and remaining. Returns the planes' dense bytes. */
    int64_t lay_out_planes(const PlaneShare* sh, int n) {
        int64_t at = 0, dense = 0;
        for (int k = 0; k < n; ++k) {
            plane_off[k] = at;
            at += align_up(sh[k].dense_bytes(), 64);
            dense += sh[k].dense_bytes();
        }
        in_bytes = at;
        remaining = dense;
        return dense;
    }
};

/* Pinned staging kept between sweeps. Pinning faults and zeroes the pages and then locks them for
 * every card, under the process's memory map lock, and a process that parks models sweeps on every
 * restore. While it is on, a freed ring or ordinary window goes back here, up to two sweeps' worth;
 * a window widened for one wide weight is not worth holding. */
namespace {
std::mutex g_sweep_mu;
bool g_sweep_keep = false;
std::map<int64_t, std::vector<void*>> g_sweep_kept;
constexpr size_t kSweepKeepRing = 2, kSweepKeepWindows = 16;
constexpr int64_t kSweepRingBytes = 1ll << 30, kSweepWindowMax = 128ll << 20;

void* sweep_take(int64_t bytes) {
    {
        std::lock_guard<std::mutex> lk(g_sweep_mu);
        auto it = g_sweep_kept.find(bytes);
        if (it != g_sweep_kept.end() && !it->second.empty()) {
            void* p = it->second.back();
            it->second.pop_back();
            return p;
        }
    }
    return rad_dev_alloc(bytes, RAD_MEM_HOST_PINNED);
}

void sweep_give(void* p, int64_t bytes) {
    if (!p) return;
    {
        std::lock_guard<std::mutex> lk(g_sweep_mu);
        if (g_sweep_keep && (bytes == kSweepRingBytes || bytes <= kSweepWindowMax)) {
            auto& v = g_sweep_kept[bytes];
            if (v.size() < (bytes == kSweepRingBytes ? kSweepKeepRing : kSweepKeepWindows)) {
                v.push_back(p);
                return;
            }
        }
    }
    rad_dev_free(p, RAD_MEM_HOST_PINNED);
}
}  // namespace

#ifndef RAD_LOADER_INTERNALS_TEST
void sweep_buffers_keep(bool on) {
    std::map<int64_t, std::vector<void*>> drop;
    {
        std::lock_guard<std::mutex> lk(g_sweep_mu);
        g_sweep_keep = on;
        if (!on) drop.swap(g_sweep_kept);
    }
    for (auto& [bytes, v] : drop)
        for (void* p : v) rad_dev_free(p, RAD_MEM_HOST_PINNED);
}

void sweep_buffers_trim() {
    std::map<int64_t, std::vector<void*>> drop;
    {
        std::lock_guard<std::mutex> lk(g_sweep_mu);
        drop.swap(g_sweep_kept);
    }
    for (auto& [bytes, v] : drop)
        for (void* p : v) rad_dev_free(p, RAD_MEM_HOST_PINNED);
}
#endif


/* The parts of [dst, dst + n) inside the sorted, disjoint ranges `clip`, as (offset, bytes). */
static std::vector<std::pair<int64_t, int64_t>> clip_parts(
        const std::vector<std::pair<uint8_t*, uint8_t*>>& clip, const uint8_t* dst, int64_t n) {
    std::vector<std::pair<int64_t, int64_t>> out;
    auto it = std::upper_bound(clip.begin(), clip.end(), std::make_pair(const_cast<uint8_t*>(dst), (uint8_t*)nullptr));
    if (it != clip.begin()) --it;
    for (; it != clip.end() && it->first < dst + n; ++it) {
        const uint8_t* a = std::max<const uint8_t*>(it->first, dst);
        const uint8_t* b = std::min<const uint8_t*>(it->second, dst + n);
        if (b > a) out.push_back({ a - dst, b - a });
    }
    return out;
}

/* The relayout pool's way to the cards: one ring of pinned host memory every worker lays its output
 * out into, and the copies to the cards read straight out of it. Each piece taken is held until
 * the copies made out of it have run: pieces go back in the order they were taken, the oldest
 * waited for (its event) only when the ring has no room for the next. The host's memory
 * bandwidth bounds a load's rate (every pass over a weight's bytes costs a read and a write of
 * all of them), and output laid out anywhere else pays another pass to reach pinned memory
 * (q27's 106 MiB gate-up weights: 0.4 s of a 2.6 s restore).
 *
 * A piece larger than half the ring is not taken whole; its weight is laid out in host memory and
 * goes up in pieces of kChunk. */
class PinRing {
public:
    static constexpr int64_t kBytes = 1ll << 30;
    static constexpr int64_t kChunk = 16ll << 20;
    /* Pieces held at once. Each holds an event made for host waits, whose records take the
     * driver's interrupt signals, a pool of a few thousand per process: small weights (a MoE's
     * experts, ~300 KiB) would hold thousands and exhaust it. */
    static constexpr size_t kMaxLive = 128;

    struct Piece {
        uint8_t* p = nullptr;
        int64_t  n = 0;
        int64_t  slot = -1;
        explicit operator bool() const { return p != nullptr; }
    };

    ~PinRing() {
        (void)drain();
        if (pin_.joinable()) pin_.join();
        for (size_t d = 0; d < free_ev_.size(); ++d)
            for (RadEvent e : free_ev_[d]) { rad_dev_set((int)d); rad_event_destroy(e); }
        for (int d = 0; d < n_dev_; ++d)
            if (up_[(size_t)d].st) { rad_dev_set(d); rad_stream_destroy(up_[(size_t)d].st); }
        sweep_give(base_, cap_);
    }

    /* Pinning a gigabyte takes ~50 ms, so it runs beside the sweep's first reads; the first take
     * waits for it. */
    void start(int devices, bool any) {
        n_dev_ = devices;
        up_.reset(new Uplink[(size_t)devices]);
        free_ev_.resize((size_t)devices);
        started_ = true;
        if (!any) {
            ready_ = true;
            return;
        }
        pin_ = std::thread([this] {
            /* Less where the host cannot pin a gigabyte; the pieces only wait more. */
            void* b = nullptr;
            int64_t cap = kBytes;
            while (!(b = sweep_take(cap)) && cap > (64ll << 20)) cap /= 2;
            std::lock_guard<std::mutex> lk(mu_);
            base_ = (uint8_t*)b;
            cap_ = b ? cap : 0;
            ready_ = true;
            cv_.notify_all();
        });
    }

    int64_t largest() const { return kBytes / 2; }

    /* `n` bytes, waiting for room; empty when there is no pinned memory at all. */
    Piece take(int64_t n) {
        n = align_up(std::max<int64_t>(n, 1), 256);
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return ready_; });
        if (!base_ || n > cap_ / 2) return {};
        for (;;) {
            int64_t off = -1;
            /* Held: [tail, head) unwrapped; else [tail, cap) and [0, head), full at head == tail. */
            if (live_.empty()) {
                head_ = 0;
                off = 0;
            } else {
                const int64_t tail = live_.front().off;
                if (head_ > tail) {
                    if (cap_ - head_ >= n) off = head_;
                    else if (tail >= n) off = 0;
                } else if (tail - head_ >= n) {
                    off = head_;
                }
            }
            if (off >= 0 && live_.size() < kMaxLive) {
                live_.push_back({ off, n, -1, nullptr, false, false });
                head_ = off + n;
                return { base_ + off, n, seq0_ + (int64_t)live_.size() - 1 };
            }
            /* No room: the oldest piece goes back once its copies have run. */
            retire_oldest(lk);
        }
    }

    /* Bytes [off, off + n) of `pc` up to `dst` on card `device`. */
    int send(Piece& pc, uint8_t* dst, int64_t off, int64_t n, int device) {
        if (device < 0 || device >= n_dev_) return RAD_E_INVAL;
        RAD_TRY(rad_dev_set(device));
        Uplink& u = up_[(size_t)device];
        std::lock_guard<std::mutex> lk(u.mu);
        if (!u.st) RAD_TRY(rad_stream_create(&u.st, 0));
        {
            std::lock_guard<std::mutex> lk2(mu_);
            live_at(pc.slot).dev = device; // preserve ownership even if submission reports failure
        }
        if (const int rc = rad_memcpy_async(dst, pc.p + off, n, u.st); rc < 0) {
            /* Ordinary copies belong to this stream, including any prefix submitted before
             * an error. Do not call fence_upload here: this thread already holds u.mu. */
            if (rad_stream_sync(u.st) < 0)
                fatal("load: failed upload did not drain; refusing to recycle its staging");
            std::lock_guard<std::mutex> lk2(mu_);
            if (status_ == RAD_OK) status_ = rc;
            return rc;
        }
        return RAD_OK;
    }

    /* `pc` is done with: after the copies sent out of it, it may be taken again. */
    int give(Piece& pc) {
        if (!pc) return RAD_OK;
        int dev = -1;
        RadEvent ev = nullptr;
        int rc = RAD_OK;
        {
            std::lock_guard<std::mutex> lk(mu_);
            dev = live_at(pc.slot).dev;
            if (dev >= 0) {
                if (free_ev_[(size_t)dev].empty()) {
                    RadEvent e = nullptr;
                    rc = rad_dev_set(dev);
                    if (rc >= 0) rc = rad_event_create(&e);
                    if (rc >= 0) free_ev_[(size_t)dev].push_back(e);
                }
                if (rc >= 0) {
                    ev = free_ev_[(size_t)dev].back();
                    free_ev_[(size_t)dev].pop_back();
                }
            }
        }
        if (ev) {
            Uplink& u = up_[(size_t)dev];
            std::lock_guard<std::mutex> lk(u.mu);
            rc = rad_event_record(ev, u.st);
        }
        if (rc < 0) {
            /* Resolve the piece and wake takers even when no event could be made. A missing or
             * failed event is never permission to reuse bytes still read by the upload stream. */
            fence_upload(dev);
            if (ev) rad_event_destroy(ev);
            ev = nullptr;
        }
        std::lock_guard<std::mutex> lk(mu_);
        Live& l = live_at(pc.slot);
        l.ev = ev;
        if (rc < 0 && status_ == RAD_OK) status_ = rc;
        l.given = true;
        cv_.notify_all();
        pc = {};
        return rc;
    }

    /* Every copy out of the ring has run. */
    int drain() {
        if (!started_) return RAD_OK;
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return ready_; });
        while (!live_.empty()) {
            retire_oldest(lk);
        }
        return status_;
    }

private:
    /* One stream per card shared by all workers. Each stream is a hardware queue on this backend,
     * and a stream per worker per card means ~20 time-sliced queues per card (workers spent three
     * quarters of a Flash-Next load waiting). One copy already saturates the link. */
    struct Uplink {
        std::mutex mu;
        RadStream  st = nullptr;
    };
    struct Live {
        int64_t  off, n;
        int      dev;       /* the card its copies went to, -1 for none */
        RadEvent ev;        /* recorded after them */
        bool     given;     /* its worker is done with it */
        bool     syncing;   /* a taker waits for its event */
    };

    /* Called without mu_: send takes the upload lock before the ring lock. Only a completed
     * stream can replace the completion proof an event failed to provide. */
    void fence_upload(int device) {
        if (device < 0 || device >= n_dev_)
            fatal("load: an upload has no completion stream; refusing to recycle its staging");
        Uplink& u = up_[(size_t)device];
        std::lock_guard<std::mutex> lk(u.mu);
        const int selected = rad_dev_set(device);
        const int synced = u.st ? rad_stream_sync(u.st) : RAD_E_STATE;
        if (selected < 0 || synced < 0)
            fatal("load: upload stream did not drain; refusing to recycle its staging");
    }

    Live& live_at(int64_t slot) { return live_[(size_t)(slot - seq0_)]; }
    /* Under the lock: the front piece's copies have run. */
    void retire_front() {
        Live& f = live_.front();
        if (f.ev) free_ev_[(size_t)f.dev].push_back(f.ev);
        live_.pop_front();
        ++seq0_;
        if (live_.empty()) head_ = 0;
        cv_.notify_all();
    }

    /* Under the lock, with a piece held: waits for the front piece's copies to be issued, or
     * (the caller loops) syncs and retires it, recording the first failure. */
    void retire_oldest(std::unique_lock<std::mutex>& lk) {
        Live& f = live_.front();
        if (!f.given || f.syncing) { cv_.wait(lk); return; }
        f.syncing = true;
        const RadEvent ev = f.ev;
        const int dev = f.dev;
        lk.unlock();
        const int rc = ev ? rad_event_sync(ev) : RAD_OK;
        if (rc < 0) {
            fence_upload(dev);
            if (ev) rad_event_destroy(ev);
        }
        lk.lock();
        if (rc < 0) live_.front().ev = nullptr;
        if (rc < 0 && status_ == RAD_OK) status_ = rc;
        retire_front();
    }

    std::unique_ptr<Uplink[]> up_;
    int n_dev_ = 0;
    bool started_ = false;
    std::thread pin_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool ready_ = false;
    uint8_t* base_ = nullptr;
    int64_t cap_ = 0, head_ = 0;
    int64_t seq0_ = 0;                      /* the slot number of live_.front() */
    std::deque<Live> live_;
    std::vector<std::vector<RadEvent>> free_ev_;
    int status_ = RAD_OK;
};

class RelayoutPool {
public:
    explicit RelayoutPool(std::vector<StagedWeight>& items)
        : items_(items), once_(new std::once_flag[items.size()]),
          left_(new std::atomic<int64_t>[items.size()]) {
        for (size_t i = 0; i < items.size(); ++i) left_[i].store(items[i].remaining, std::memory_order_relaxed);
    }
    ~RelayoutPool() {
        finish();
        for (StagedWeight& s : items_) if (s.own) {
            if (bounded_host_inputs_) std::free(s.in);
            else delete[] s.in;
        }
        if (region_) ::munmap(region_, (size_t)budget_);
    }

    /* Inputs share one budget-sized region, reused as weights finish: fresh memory per input
     * would page-fault every 4 KiB, which dominates load CPU time. An input with no hole its size
     * (larger than the budget, or fragmentation) gets its own allocation. */
    void start(int threads, int64_t budget, bool bounded_host_inputs = false) {
        budget_ = budget;
        bounded_host_inputs_ = bounded_host_inputs;
        void* p = bounded_host_inputs_ ? MAP_FAILED : ::mmap(nullptr, (size_t)budget_, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            region_ = (uint8_t*)p;
            ::madvise(p, (size_t)budget_, MADV_HUGEPAGE);
            holes_[0] = budget_;
        }
        int devs = 1;
        bool any = false;
        for (const StagedWeight& w : items_)
            if (w.dev) {
                any = true;
                devs = std::max(devs, w.device + 1);
            }
        ring_.start(devs, any);
        for (int t = 0; t < threads; ++t) threads_.emplace_back([this] { worker(); });
    }

    /* Sweep thread: reserve budget for a staged weight's input when a run first reaches it. Only
     * the accounting happens here; input() allocates on a worker, because an mmap this size
     * contends with the workers' munmaps and faults and would stall the sweep. */
    void reserve(int i) {
        StagedWeight& s = items_[(size_t)i];
        if (s.reserved) return;
        std::unique_lock<std::mutex> lk(mu_);
        room_.wait(lk, [&] { return held_ + s.in_bytes <= budget_ || pending_ == 0 || failed_; });
        held_ += s.in_bytes;
        if (held_ > peak_) peak_ = held_;
        s.reserved = true;
    }

    /* `n` more bytes of input `i` arrived; called by any worker. Counted without the lock, which
     * only the last piece of a weight takes (a MoE's restore is hundreds of thousands of pieces,
     * and every worker and the sweep contend for it). */
    void arrived(int i, int64_t n) {
        if (left_[(size_t)i].fetch_sub(n, std::memory_order_acq_rel) - n > 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        pending_ += items_[(size_t)i].in_bytes;
        queue_.push_back(i);
        work_.notify_one();
    }

    /* A copy out of sweep window `slot` (first byte at file offset `w0`): the part of run `q` in
     * file range [j0, j1). A staged run lands in its weight's input (reserved first); any other
     * run has a host destination. */
    struct Copy { const uint8_t* win; int64_t w0, j0, j1; LoadRun q; int slot; bool direct = false; };

    /* Sweep thread, before the reads: which staged weights are relaid straight out of a window
     * (StagedWeight::direct_lo). The input copy is a memcpy of every byte relaid into memory the
     * cache does not hold, and the input goes through memory once more when the relayout reads
     * it; while the cores are that busy, the reads' completions wait for a core and the drive
     * idles. A weight whose planes are not each one dense run is still relaid from its window,
     * gathered into the worker's own scratch first (StagedWeight::gather), when it is at most
     * kGatherMax: scratch that size stays in the core's cache between the gather and the
     * relayout, so the weight crosses memory once, as a dense one does. */
    static constexpr int64_t kGatherMax = 4ll << 20;
    void plan_direct(const std::vector<LoadRun>& runs) {
        std::vector<uint32_t> seen(items_.size(), 0);
        std::vector<int64_t> bytes(items_.size(), 0);
        std::vector<char> bad(items_.size(), 0), dense(items_.size(), 1);
        for (const LoadRun& q : runs) {
            if (q.stage < 0) continue;
            const size_t i = (size_t)q.stage;
            StagedWeight& s = items_[i];
            if (s.fill) {
                bad[i] = 1;
                continue;
            }
            const WeightInfo& w = s.prog->weights[s.wi];
            int k = -1;
            for (int p = 0; p < w.n_sel; ++p)
                if (s.plane_off[p] == (int64_t)(intptr_t)q.dst) k = p;
            if (k >= 0 && !(q.ny > 1 && q.sp != q.wb) && !((seen[i] >> k) & 1u)) {
                seen[i] |= 1u << k;
                s.plane_foff[k] = q.foff;
            } else {
                dense[i] = 0;
            }
            bytes[i] += q.ny * q.wb;
            s.direct_lo = s.direct_lo < 0 ? q.foff : std::min(s.direct_lo, q.foff);
            s.direct_hi = std::max(s.direct_hi, q.foff + q.span);
        }
        std::vector<char> gather(items_.size(), 0);
        bool any = false;
        for (size_t i = 0; i < items_.size(); ++i) {
            StagedWeight& s = items_[i];
            const int n = s.prog->weights[s.wi].n_sel;
            const bool whole = seen[i] == (n >= 32 ? ~0u : (1u << n) - 1u);
            if (bad[i] || bytes[i] != s.remaining || s.direct_lo < 0) {
                s.direct_lo = s.direct_hi = -1;
            } else if (!(dense[i] && whole)) {
                if (s.in_bytes > kGatherMax) s.direct_lo = s.direct_hi = -1;
                else { gather[i] = 1; any = true; }
            }
        }
        if (!any) return;
        for (const LoadRun& q : runs)
            if (q.stage >= 0 && gather[(size_t)q.stage]) items_[(size_t)q.stage].gather.push_back(q);
    }
    /* Sweep thread: where to end a window segment that must be cut at file offset `c1` of the
     * sorted runs [i, j), so that no direct weight is split, since a split one goes through an
     * input: the start of the earliest such weight running past `c1`, or `c1` if that leaves the
     * segment [c0, ...) nothing. A direct weight longer than `window` is split wherever it falls. */
    int64_t cut_between_weights(const std::vector<LoadRun>& runs, size_t i, size_t j, int64_t c0,
                                int64_t c1, int64_t window) const {
        int64_t cut = c1;
        for (bool moved = true; moved;) {
            moved = false;
            size_t k = (size_t)(std::lower_bound(runs.begin() + (std::ptrdiff_t)i,
                                                 runs.begin() + (std::ptrdiff_t)j, cut,
                                                 [](const LoadRun& q, int64_t at) { return q.foff < at; }) -
                                runs.begin());
            for (; k > i; --k) {
                const LoadRun& q = runs[k - 1];
                if (q.foff + window < cut) break;
                if (q.stage < 0) continue;
                const StagedWeight& s = items_[(size_t)q.stage];
                if (s.direct_lo >= 0 && s.direct_lo < cut && s.direct_hi > cut &&
                    s.direct_hi - s.direct_lo <= window) {
                    cut = s.direct_lo;
                    moved = true;
                    break;
                }
            }
        }
        return cut > c0 ? cut : c1;
    }
    /* Sweep thread: staged weight `i` and a window segment holding container bytes [c0, c1). 1:
     * relay it straight out of this window (once); -1: that job was issued already; 0: its planes
     * are copied into its input. Every run of a direct weight lies in the one segment, so the
     * answer for a run does not depend on which of its weight's runs comes first. */
    int direct(int i, int64_t c0, int64_t c1) {
        StagedWeight& s = items_[(size_t)i];
        if (s.direct_issued) return -1;
        if (s.direct_lo < 0 || s.direct_lo < c0 || s.direct_hi > c1) return 0;
        s.direct_issued = true;
        return 1;
    }

    /* Sweep thread: the number of windows it reads into. */
    void windows(int n) {
        std::lock_guard<std::mutex> lk(mu_);
        out_.assign((size_t)n, 0);
    }
    /* Sweep thread: the copies out of window `slot` gathered so far, handed over under one lock;
     * `v` is left empty. */
    void copy_batch(std::vector<Copy>& v, int slot) {
        if (v.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            out_[(size_t)slot] += (int)v.size();
            copies_.insert(copies_.end(), v.begin(), v.end());
        }
        if (v.size() == 1) work_.notify_one();
        else work_.notify_all();
        v.clear();
    }
    /* Sweep thread: whether a staged weight's input still needs reserve(). */
    bool unreserved(int i) const { return !items_[(size_t)i].reserved; }
    /* Sweep thread: wait until no copy from window `slot` is outstanding. A failed pool still
     * retires its copies, so this always returns. */
    void drain(int slot) {
        std::unique_lock<std::mutex> lk(mu_);
        drained_.wait(lk, [&] { return out_[(size_t)slot] == 0; });
    }

    int finish() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            done_ = true;
        }
        work_.notify_all();
        for (std::thread& t : threads_) t.join();
        threads_.clear();
        /* The copies still in flight out of the ring. */
        if (const int rs = ring_.drain(); rs < 0 && status_ == RAD_OK) status_ = rs;
        /* Every staged weight must have been delivered; otherwise its slot holds whatever memory
         * held before (often zeros, so the bug can go unnoticed). */
        if (status_ == RAD_OK && !audited_) {
            audited_ = true;
            int64_t undelivered = 0;
            for (size_t i = 0; i < items_.size(); ++i) {
                const StagedWeight& s = items_[i];
                const int64_t left = left_[i].load(std::memory_order_acquire);
                if (left > 0) {
                    if (undelivered < 4)
                        RAD_ERR("load: '%s' was staged and nothing delivered its %s: its slot was "
                                "never written", s.prog->weights[s.wi].name.c_str(),
                                humanb(left).c_str());
                    ++undelivered;
                }
            }
            if (undelivered) {
                RAD_ERR("load: %lld staged weight(s) were never delivered; the model cannot run",
                        (long long)undelivered);
                status_ = RAD_E_STATE;
            }
        }
        return status_;
    }

    bool failed() const { return failed_; }
    int64_t peak() const { return peak_; }
    bool host_outputs_only() const {
        return std::none_of(items_.begin(), items_.end(), [](const StagedWeight& w) { return w.dev; });
    }
    bool bounded_host_inputs() const { return bounded_host_inputs_; }
    static int check_host_fill(const std::vector<StagedWeight>& items, int64_t budget) {
        if (budget < 0) return RAD_E_INVAL;
        int64_t input_bytes = 0;
        for (const StagedWeight& s : items) {
            if (!s.prog || s.wi >= s.prog->weights.size() || !s.clip) return RAD_E_STATE;
            if (s.in_bytes < 0 || s.in_bytes > budget - input_bytes || s.in_bytes > INT64_MAX - 4095)
                return RAD_E_FULL;
            const int64_t rounded = std::max(align_up(s.in_bytes, (int64_t)4096), (int64_t)4096);
            if (rounded > budget - input_bytes) return RAD_E_FULL;
            input_bytes += rounded;
            const WeightInfo& w = s.prog->weights[s.wi];
            const auto parts = clip_parts(*s.clip, s.dst, w.stored_bytes);
            const bool partial = !(parts.size() == 1 && parts[0].first == 0 && parts[0].second == w.stored_bytes);
            if (partial && (!w.identity || w.widen || w.narrow) && w.stored_bytes > kHostOutputBytes)
                return RAD_E_FULL;
        }
        return RAD_OK;
    }

private:
    friend struct LoaderTransferTestAccess;
    void worker() {
        for (;;) {
            int i = -1;
            Copy c{};
            bool cp = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                work_.wait(lk, [&] { return !copies_.empty() || !queue_.empty() || done_; });
                if (!copies_.empty()) {
                    c = copies_.front();
                    copies_.pop_front();
                    cp = true;
                } else if (!queue_.empty()) {
                    i = queue_.front();
                    queue_.pop_front();
                } else {
                    break;
                }
            }
            if (cp) {
                if (!failed_) {
                    try {
                        if (c.direct) relay_direct(c);
                        else take(c);
                    } catch (const std::bad_alloc&) {
                        std::lock_guard<std::mutex> lk(mu_);
                        if (!failed_) { failed_ = true; status_ = RAD_E_NOMEM; }
                        room_.notify_all();
                    }
                }
                std::lock_guard<std::mutex> lk(mu_);
                --out_[(size_t)c.slot];
                drained_.notify_all();
                continue;
            }
            StagedWeight& s = items_[(size_t)i];
            int st = RAD_E_STATE;
            try {
                if (!failed_) input(i);
                const uint8_t* src[RAD_ENC_MAX_PLANES] = {};
                if (s.in)
                    for (int k = 0; k < s.prog->weights[s.wi].n_sel; ++k) src[k] = s.in + s.plane_off[k];
                st = failed_ ? RAD_E_STATE : run(s, src);
            } catch (const std::bad_alloc&) {
                st = RAD_E_NOMEM;
            }
            if (s.own) {
                if (bounded_host_inputs_) std::free(s.in);
                else delete[] s.in;
                s.in = nullptr; s.own = false;
            }
            std::lock_guard<std::mutex> lk(mu_);
            if (s.in) give_back(s.in - region_, align_up(s.in_bytes, kHole));
            s.in = nullptr;
            held_    -= s.in_bytes;
            pending_ -= s.in_bytes;
            if (st < 0 && !failed_) { failed_ = true; status_ = st; }
            room_.notify_all();
        }
    }

    /* A staged weight's input, created once by the first worker to need it, in the first region
     * hole that fits. */
    uint8_t* input(int i) {
        StagedWeight& s = items_[(size_t)i];
        std::call_once(once_[(size_t)i], [&] {
            const int64_t n = align_up(s.in_bytes, kHole);
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (auto it = holes_.begin(); it != holes_.end(); ++it) {
                    if (it->second < n) continue;
                    s.in = region_ + it->first;
                    if (it->second > n) holes_[it->first + n] = it->second - n;
                    holes_.erase(it);
                    return;
                }
            }
            s.in = bounded_host_inputs_
                       ? (uint8_t*)std::aligned_alloc((size_t)kHole, (size_t)std::max(n, kHole))
                       : new (std::nothrow) uint8_t[(size_t)std::max<int64_t>(s.in_bytes, 1)];
            s.own = s.in != nullptr;
            if (!s.in) {
                std::lock_guard<std::mutex> lk(mu_);
                if (!failed_) { failed_ = true; status_ = RAD_E_NOMEM; }
                room_.notify_all();
            }
        });
        return s.in;
    }

    /* Under the lock: free [off, off + n) of the region, merging with adjacent holes. */
    void give_back(int64_t off, int64_t n) {
        auto next = holes_.lower_bound(off);
        if (next != holes_.end() && off + n == next->first) {
            n += next->second;
            next = holes_.erase(next);
        }
        if (next != holes_.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == off) { prev->second += n; return; }
        }
        holes_[off] = n;
    }

    /* Copy each piece of the run that falls in the copy's file range: dense in the destination,
     * one row of a column share at a time. */
    void take(const Copy& c) {
        const LoadRun& q = c.q;
        uint8_t* base = q.stage >= 0 ? input(q.stage) : q.dst;
        if (!base) return;
        if (q.stage >= 0) base += (intptr_t)q.dst;
        int64_t got = 0;
        for (int64_t y = c.j0 > q.foff && q.sp > 0 ? (c.j0 - q.foff) / q.sp : 0; y < q.ny; ++y) {
            const int64_t ps = q.foff + y * q.sp;
            if (ps >= c.j1) break;
            const int64_t lo = ps > c.j0 ? ps : c.j0;
            const int64_t hi = ps + q.wb < c.j1 ? ps + q.wb : c.j1;
            if (hi <= lo) continue;
            std::memcpy(base + y * q.wb + (lo - ps), c.win + (lo - c.w0), (size_t)(hi - lo));
            got += hi - lo;
        }
        if (q.stage >= 0 && got) arrived(q.stage, got);
    }

    /* A direct weight (plan_direct), relaid from the window its planes were read into; the
     * window is refilled only after this returns. */
    void relay_direct(const Copy& c) {
        StagedWeight& s = items_[(size_t)c.q.stage];
        const uint8_t* src[RAD_ENC_MAX_PLANES] = {};
        const int np = s.prog->weights[s.wi].n_sel;
        if (s.gather.empty()) {
            for (int k = 0; k < np; ++k) src[k] = c.win + (s.plane_foff[k] - c.w0);
        } else {
            uint8_t* in = scratch(s.in_bytes);
            if (!in) {
                std::lock_guard<std::mutex> lk(mu_);
                if (!failed_) { failed_ = true; status_ = RAD_E_NOMEM; }
                return;
            }
            for (const LoadRun& q : s.gather) {
                const uint8_t* from = c.win + (q.foff - c.w0);
                uint8_t* to = in + (intptr_t)q.dst;
                if (q.ny <= 1 || q.sp == q.wb) std::memcpy(to, from, (size_t)(q.ny * q.wb));
                else for (int64_t y = 0; y < q.ny; ++y)
                    std::memcpy(to + y * q.wb, from + y * q.sp, (size_t)q.wb);
            }
            for (int k = 0; k < np; ++k) src[k] = in + s.plane_off[k];
        }
        left_[(size_t)c.q.stage].store(0, std::memory_order_release);
        const int st = run(s, src);
        if (st < 0) {
            std::lock_guard<std::mutex> lk(mu_);
            if (!failed_) { failed_ = true; status_ = st; }
        }
    }

    /* The calling worker's gather scratch, at least `n` bytes and page-aligned as an input is;
     * it lives as long as the worker. */
    static uint8_t* scratch(int64_t n) {
        struct Buf {
            uint8_t* p = nullptr;
            int64_t  n = 0;
            ~Buf() { std::free(p); }
        };
        thread_local Buf b;
        if (b.n < n || !b.p) {
            std::free(b.p);
            b.n = std::max(align_up(n, kHole), kHole);
            b.p = (uint8_t*)std::aligned_alloc((size_t)kHole, (size_t)b.n);
            if (!b.p) b.n = 0;
        }
        return b.p;
    }

    /* Bytes [0, n) of host memory `src` up to `dst` on `device`, through ring pieces. */
    int upload(uint8_t* dst, const uint8_t* src, int64_t n, int device) {
        for (int64_t off = 0; off < n;) {
            const int64_t c = std::min(n - off, PinRing::kChunk);
            PinRing::Piece pc = ring_.take(c);
            if (!pc) return RAD_E_NOMEM;
            std::memcpy(pc.p, src + off, (size_t)c);
            const int st = ring_.send(pc, dst + off, 0, c, device);
            const int gs = ring_.give(pc);
            RAD_TRY(st);
            RAD_TRY(gs);
            off += c;
        }
        return RAD_OK;
    }

    /* Plane k of `s` is read from src[k]: its input, or the sweep window it is in. Relayouts only
     * read their planes, so a window other ranks copy from as well can be one. */
    int run(StagedWeight& s, const uint8_t* const* src) {
        const WeightInfo& w = s.prog->weights[s.wi];
        if (s.fill) {
            const int fs = s.fill(s.in);
            if (fs < 0) return fs;
        }
        const int64_t n = w.stored_bytes;
        std::vector<std::pair<int64_t, int64_t>> parts;
        if (s.clip) parts = clip_parts(*s.clip, s.dst, n);
        else parts.push_back({ 0, n });
        if (parts.empty()) return RAD_OK;
        /* Stored as read (only reached by a weight with no sweep, no dtype conversion). */
        if (w.identity && !w.widen && !w.narrow) {
            int us = RAD_OK;
            for (const auto& [off, len] : parts) {
                if (!s.dev) std::memcpy(s.dst + off, src[0] + off, (size_t)len);
                else if ((us = upload(s.dst + off, src[0] + off, len, s.device)) < 0) break;
            }
            if (us < 0) RAD_ERR("load: '%s': the upload to device %d failed: %s", w.name.c_str(),
                                s.device, rad_strerror(us));
            return us;
        }
        RadTensor pt[RAD_ENC_MAX_PLANES];
        weight_planes(w, pt);
        for (int k = 0; k < w.n_sel; ++k) pt[k].data = const_cast<uint8_t*>(src[k]);
        /* Laid out in a ring piece the copies read directly; one larger than a piece can be laid
         * out in host memory and goes up a chunk at a time. */
        std::unique_ptr<uint8_t[]> tmp;
        PinRing::Piece pc;
        uint8_t* out = s.dst;
        std::unique_lock<std::mutex> host_output(host_output_mu_, std::defer_lock);
        std::unique_ptr<uint8_t, decltype(&std::free)> host_tmp(nullptr, &std::free);
        const bool partial_host = !s.dev &&
            !(parts.size() == 1 && parts[0].first == 0 && parts[0].second == n);
        if (partial_host) {
            /* A layout hook writes a whole weight; neighbouring chunks may be unmapped. Keep
             * one bounded output scratch, within kRefillHost's allowance, then clip CPU writes.
             * Oversized background batches stay available for an ordinary demand restore. */
            if (n > kHostOutputBytes) return RAD_E_FULL;
            host_output.lock();
            host_tmp.reset((uint8_t*)std::aligned_alloc((size_t)kHole,
                                                        (size_t)std::max(align_up(n, kHole), kHole)));
            if (!host_tmp) return RAD_E_NOMEM;
            out = host_tmp.get();
        }
        if (s.dev) {
            if (n <= ring_.largest()) pc = ring_.take(n);
            if (pc) {
                out = pc.p;
            } else {
                tmp.reset(new (std::nothrow) uint8_t[(size_t)std::max<int64_t>(n, 1)]);
                if (!tmp) return RAD_E_NOMEM;
                out = tmp.get();
            }
        }

        int st = RAD_OK;
        const char* who = "the loader";
        if (w.widen || w.narrow) {
            /* Exact: every bf16 and f16 value is representable in f32, and f32 rounds to bf16 to
             * nearest even. */
            const int64_t cnt = w.sel_rows[0] * w.sel_cols[0];
            const int64_t esz = (int64_t)rad_dtype_bytes(w.stored_dtype, 1);
            if (cnt * esz != n) {
                st = RAD_E_SHAPE;
            } else if (pt[0].dtype == RAD_BF16 && w.stored_dtype == RAD_F32) {
                const auto* sp = static_cast<const uint16_t*>(pt[0].data);
                auto* dp = reinterpret_cast<float*>(out);
                for (int64_t e = 0; e < cnt; ++e) dp[e] = rad_bf16_to_f32(sp[e]);
            } else if (pt[0].dtype == RAD_F32 && w.stored_dtype == RAD_BF16) {
                const auto* sp = static_cast<const float*>(pt[0].data);
                auto* dp = reinterpret_cast<uint16_t*>(out);
                for (int64_t e = 0; e < cnt; ++e) dp[e] = rad_f32_to_bf16(sp[e]);
            } else {
                for (int64_t e = 0; e < cnt; ++e)
                    rad_store_f32(out, w.stored_dtype, e,
                                  rad_load_f32(pt[0].data, pt[0].dtype, e));
            }
        } else {
            const Resolved& r = s.prog->ops[(size_t)w.lay_op].bands[(size_t)w.lay_band].dom[w.lay_dom];
            const RadKernelInfo* ki = r.row->info;
            who = ki->name;
            st = ki->relayout ? ki->relayout(r.geom.params(), r.geom.n_params(), w.lay_operand,
                                             &w.enc, w.sel, pt, w.n_sel, out, n)
                              : RAD_E_UNSUPPORTED;
        }
        if (st < 0) {
            (void)ring_.give(pc);
            char e[256];
            rad_enc_format(&w.enc, e, sizeof e);
            RAD_ERR("load: %s could not produce '%s' (%s) from %s: %s", who, w.name.c_str(),
                    w.layout_tag.empty() ? "widened" : w.layout_tag.c_str(), e, rad_strerror(st));
            return st;
        }
        if (s.dev) {
            for (const auto& [o, len] : parts) {
                st = pc ? ring_.send(pc, s.dst + o, o, len, s.device) : upload(s.dst + o, out + o, len, s.device);
                if (st < 0) break;
            }
            const int gs = ring_.give(pc);
            if (st == RAD_OK) st = gs;
            if (st < 0) RAD_ERR("load: '%s': the upload to device %d failed: %s", w.name.c_str(),
                                s.device, rad_strerror(st));
        } else if (partial_host) {
            for (const auto& [off, len] : parts)
                std::memcpy(s.dst + off, out + off, (size_t)len);
        }
        return st;
    }

    std::vector<StagedWeight>& items_;
    std::unique_ptr<std::once_flag[]> once_;   /* per item: its input is made once */
    std::unique_ptr<std::atomic<int64_t>[]> left_;   /* per item: bytes the sweep has yet to deliver */
    PinRing                    ring_;
    static constexpr int64_t kHostOutputBytes = (int64_t)1 << 30;
    std::mutex                 host_output_mu_;
    static constexpr int64_t kHole = 4096;     /* every input starts on a page of its own */
    uint8_t*                   region_ = nullptr;
    std::map<int64_t, int64_t> holes_;        /* the region's free ranges, offset -> bytes */
    std::vector<std::thread>   threads_;
    std::mutex                 mu_;
    std::condition_variable    work_, room_, drained_;
    std::deque<int>            queue_;
    std::deque<Copy>           copies_;
    std::vector<int>           out_;      /* copies outstanding out of each sweep window */
    int64_t budget_ = 0, held_ = 0, pending_ = 0, peak_ = 0;
    bool done_ = false;
    bool bounded_host_inputs_ = false;
    bool audited_ = false;   /* finish() runs its delivery audit once; the destructor calls it again */
    std::atomic<bool> failed_{false};
    int status_ = RAD_OK;
};

/* Engines loading side by side share the drive and the relayout workers, so sweeps that run at
 * once each take about as long as all of them together, and every model is late. One sweep of
 * kGateBytes or more reads at a time, the smallest waiting first, so small models are serving
 * while a large one still reads; a sweep below kGateBytes never waits. */
class SweepGate {
public:
    static constexpr int64_t kGateBytes = (int64_t)2 << 30;
    void enter(int64_t bytes) {
        if (bytes < kGateBytes) return;
        std::unique_lock<std::mutex> lk(mu_);
        const auto me = waiting_.insert({ bytes, seq_++ }).first;
        cv_.wait(lk, [&] { return !busy_ && waiting_.begin() == me; });
        waiting_.erase(me);
        busy_ = true;
    }
    void leave(int64_t bytes) {
        if (bytes < kGateBytes) return;
        std::lock_guard<std::mutex> lk(mu_);
        busy_ = false;
        cv_.notify_all();
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::set<std::pair<int64_t, uint64_t>> waiting_;
    uint64_t seq_ = 0;
    bool busy_ = false;
};
static SweepGate g_sweep_gate;

/* One pass over the container, serving every rank. The runs (declaration order, grouped by rank)
 * are sorted by file offset into one front-to-back sweep: read a window, hand it to every rank
 * that wants a piece, move on.
 *
 *   - The file is read once; replicated weights (gigabytes on a large container) are not read
 *     once per rank.
 *   - Reads are sequential, which one thread can sustain at the NVMe rate, provided they bypass
 *     the page cache: a buffered pread copies every byte on this thread and caps the rate at
 *     about two thirds (half with the relayout pool's copies). O_DIRECT DMAs into the window.
 *   - Copies overlap reads: a ring of pinned windows with one event per rank each, so reading one
 *     window overlaps the DMAs and pool memcpys out of the others. Serialising, or waiting on the
 *     stream instead of the event, costs about a fifth of the load rate.
 *
 * Pinned host memory is portable across devices in one process, so one window feeds every
 * card. */
[[maybe_unused]] static int sweep_container(RadFile* file, std::vector<LoadRun>& runs,
                           const std::vector<int>& devices, RelayoutPool* pool,
                           int64_t* read_out, const std::function<int()>& before_writes = {},
                           LoadProgress* progress = nullptr) {
    *read_out = 0;
    if (runs.empty()) return RAD_OK;

    /* Sort by file offset into a reading order; the span tie-break makes the order total, so the
     * same load always issues copies in the same sequence. */
    std::sort(runs.begin(), runs.end(), [](const LoadRun& a, const LoadRun& b) {
        if (a.foff != b.foff) return a.foff < b.foff;
        return a.span > b.span;
    });
    const bool host_only = pool->bounded_host_inputs();
    if (host_only) {
        if (!pool->host_outputs_only() ||
            std::any_of(runs.begin(), runs.end(), [](const LoadRun& r) { return r.dev; }))
            return RAD_E_INVAL;
        /* The preflight bounds all staged inputs together. Avoid per-worker direct-gather
         * scratch, which otherwise survives until its worker exits and adds to that bound. */
    } else pool->plan_direct(runs);

    /* Bytes the sweep reads, for the progress line: the union of the runs (not their sum under TP,
     * nor the file size, since the mapped tier is excluded). */
    int64_t want_bytes = 0;
    {
        int64_t hi = -1;
        for (const LoadRun& q : runs) {
            const int64_t a = q.foff, b = a + q.span;
            if (a > hi)      { want_bytes += b - a; hi = b; }
            else if (b > hi) { want_bytes += b - hi; hi = b; }
        }
    }

    g_sweep_gate.enter(want_bytes);
    struct Leave { int64_t n; ~Leave() { g_sweep_gate.leave(n); } } leave{ want_bytes };

    int64_t window = 64 << 20;
    /* Widen the window to hold the widest strided piece. Slicing is correct at any width (a cut
     * piece is copied in two halves), but a narrower window doubles the copies. In practice no
     * piece approaches 64 MiB. */
    int64_t widest = 0;
    for (const LoadRun& q : runs) if (q.ny > 1 && q.wb > widest) widest = q.wb;
    if (!host_only && widest > window) window = align_up(widest, 4096);

    /* Read through gaps up to kSegGap instead of starting another read: with reads queued at
     * depth six, a quarter megabyte is about what another read costs the drive. A segment starts
     * in a window only where at least kSegMin of it fits (or the rest of its stretch). */
    constexpr int64_t kSegGap = 256 << 10;
    constexpr int64_t kSegMin = 4 << 20;

    /* Eight windows: host copies out of a window are worker memcpys, so a window is free only once
     * the workers have taken their pieces, and the ring bounds how far reads run ahead. Copies are
     * cut at kPiece so one window spreads over several workers. kReaders threads read segments
     * ahead of the thread that issues the copies, so the drive is never left idle while copies
     * are issued or a window waits for its copies: a window goes back to the readers kLag windows
     * after its copies were issued, which leaves the readers up to kWin - kLag windows ahead. Six
     * keep the drive busy on a window of small segments too (scattered experts, ~300 KiB). */
    constexpr int     kWin   = 8;
    constexpr int     kReaders = 6;
    constexpr size_t  kLag   = 3;
    constexpr int64_t kPiece = 8 << 20;
    constexpr int64_t kBlk   = DirectFile::alignment();
    auto take_window = [&]() -> void* {
        return host_only ? std::aligned_alloc((size_t)kBlk, (size_t)(window + 2 * kBlk))
                         : sweep_take(window + 2 * kBlk);
    };
    auto give_window = [&](void* p) {
        if (host_only) std::free(p);
        else sweep_give(p, window + 2 * kBlk);
    };
    DirectFile dio;
    const size_t nr = devices.size();
    std::vector<RadStream> st(nr, nullptr);
    std::vector<RadEvent>  ev(kWin * nr, nullptr);
    std::vector<char>      live(kWin * nr, 0), touched(nr, 0);
    void*    buf[kWin] = {};
    pool->windows(kWin);
    std::atomic<int64_t> read_bytes{0};
    double   read_s = 0;     /* the part of the sweep's wall time some read was in flight */

    const int rc = [&]() -> int {
        for (size_t k = 0; k < nr; ++k) {
            if (host_only) continue;
            /* Streams and events belong to the device current at creation, so bind it here; the
             * copies themselves need no bind, since a stream carries its device. */
            RAD_TRY(rad_dev_set(devices[k]));
            RAD_TRY(rad_stream_create(&st[k], 0));
            for (int b = 0; b < kWin; ++b) RAD_TRY(rad_event_create(&ev[(size_t)b * nr + k]));
        }
        /* O_DIRECT needs block-aligned offset, length and buffer, while a chunk falls wherever its
         * runs do, so a window is read from the block below the chunk to the block above it (two
         * blocks wider). A filesystem that refuses O_DIRECT is read buffered. Opened here once so
         * a file that cannot be read fails before any window is pinned; the readers open their
         * own. */
        RAD_TRY(dio.open(file->path(), RAD_DIO_READ | RAD_DIO_ALLOW_BUFFERED));
        /* The first window is pinned here and the others by a helper while the first reads run
         * (below, `pinner`): a window takes ~7 ms to pin (its pages faulted and zeroed, then
         * locked for every card), and all eight ahead of the first read cost every sweep ~60 ms
         * with the drive idle. */
        auto no_window = [&] {
            RAD_ERR("load: no %s pinned staging window (the load needs %d); free host memory",
                    humanb(window).c_str(), kWin);
        };
        const auto pin0 = std::chrono::steady_clock::now();
        buf[0] = take_window();
        if (!buf[0]) { no_window(); return RAD_E_NOMEM; }
        if (const double ps = std::chrono::duration<double>(std::chrono::steady_clock::now() - pin0).count(); ps > 1.0)
            RAD_WARN("load: pinning the first %s staging window took %.1f s", humanb(window).c_str(), ps);

        /* Read segment [c0, c1) into window `b` at block offset `woff`, its first byte at
         * woff + c0 % kBlk. Whole blocks up to the file's last full block; only the tail past it
         * uses DirectFile's bounce. When read buffered, drop the segment's pages afterwards, or
         * tens of gigabytes of dead cache force reclaim that the reads then wait on. */
        const int64_t whole = file->size() / kBlk * kBlk;
        auto fill = [&](DirectFile& f, int b, int64_t woff, int64_t c0, int64_t c1) -> int {
            const int64_t a0 = c0 / kBlk * kBlk;
            const int64_t a1 = std::min(align_up(c1, kBlk), whole);
            uint8_t* w = (uint8_t*)buf[b] + woff;
            if (a1 > a0) RAD_TRY(f.read_at(w, a0, a1 - a0));
            if (c1 > a1) RAD_TRY(f.read_at(w + (a1 - a0), a1, c1 - a1));
            read_bytes += c1 - c0;
            if (progress) progress->read += c1 - c0;
            if (!f.direct()) file->drop_range(c0, c1 - c0);
            return RAD_OK;
        };

        /* Issue the part of a run that lies in chunk [c0, c1). Chunks are file ranges, not runs, so
         * runs over the same entry (a column-sharded weight's per-rank runs, half a row apart)
         * share one read. Pieces wholly inside the chunk go as one 2D copy; only a piece cut by a
         * chunk boundary is copied separately. */
        /* Each verbatim copy is recorded as the source of the bytes it lands on, so a park can
         * check the card against the container instead of writing them out (dev_page_source). */
        const int fid = dev_page_file(file->path());
        const uint8_t* win_now = nullptr;   /* the window being issued and its file offset */
        int64_t        c0_now = 0;
        auto foff_of = [&](const uint8_t* src) { return c0_now + (int64_t)(src - win_now); };
        auto one = [&](const LoadRun& q, uint8_t* dst, const uint8_t* src, int64_t len) -> int {
            touched[(size_t)q.rank] = 1;
            dev_page_source(dst, fid, foff_of(src), len, 1, 0);
            return rad_memcpy_async(dst, src, len, st[(size_t)q.rank]);
        };
        auto many = [&](const LoadRun& q, uint8_t* dst, const uint8_t* src, int64_t n) -> int {
            touched[(size_t)q.rank] = 1;
            dev_page_source(dst, fid, foff_of(src), q.wb, n, q.sp);
            return rad_memcpy_2d_async(dst, q.wb, src, q.sp, q.wb, n, st[(size_t)q.rank]);
        };
        /* The host copies of the read being issued, handed to the pool together. */
        std::vector<RelayoutPool::Copy> gathered;
        auto issue = [&](const LoadRun& q, const uint8_t* win, int64_t c0, int64_t c1,
                         int slot) -> int {
            /* Host destinations are memcpys done by the pool's workers: a staged run into its
             * weight's input (counted as arrived), any other into its host pool slot. */
            if (q.stage >= 0 || !q.dev) {
                if (pool->failed()) return RAD_E_STATE;
                if (q.stage >= 0) {
                    const int d = pool->direct(q.stage, c0, c1);
                    if (d < 0) return RAD_OK;
                    if (d > 0) {
                        gathered.push_back({ win, c0, c0, c1, q, slot, true });
                        return RAD_OK;
                    }
                }
                /* reserve() may wait for finished work to free room: what is gathered goes to the
                 * workers first. */
                if (q.stage >= 0 && pool->unreserved(q.stage)) {
                    pool->copy_batch(gathered, slot);
                    pool->reserve(q.stage);
                }
                const int64_t a = q.foff > c0 ? q.foff : c0;
                const int64_t z = q.foff + q.span < c1 ? q.foff + q.span : c1;
                for (int64_t j0 = a; j0 < z; j0 += kPiece)
                    gathered.push_back({ win, c0, j0, j0 + kPiece < z ? j0 + kPiece : z, q, slot });
                return RAD_OK;
            }
            if (q.ny <= 1) {
                const int64_t lo = q.foff > c0 ? q.foff : c0;
                const int64_t hi = q.foff + q.wb < c1 ? q.foff + q.wb : c1;
                if (hi <= lo) return RAD_OK;
                return one(q, q.dst + (lo - q.foff), win + (lo - c0), hi - lo);
            }
            int64_t y = c0 > q.foff && q.sp > 0 ? (c0 - q.foff) / q.sp : 0;
            while (y < q.ny) {
                const int64_t ps = q.foff + y * q.sp;
                if (ps >= c1) break;
                const int64_t lo = ps > c0 ? ps : c0;
                const int64_t hi = ps + q.wb < c1 ? ps + q.wb : c1;
                if (hi <= lo) { ++y; continue; }
                if (lo == ps && hi == ps + q.wb) {
                    int64_t n = 1;
                    while (y + n < q.ny && q.foff + (y + n) * q.sp + q.wb <= c1) ++n;
                    RAD_TRY(many(q, q.dst + y * q.wb, win + (ps - c0), n));
                    y += n;
                } else {
                    RAD_TRY(one(q, q.dst + y * q.wb + (lo - ps), win + (lo - c0), hi - lo));
                    ++y;
                }
            }
            return RAD_OK;
        };
        /* Before reusing a window, wait for the copies issued from it a ring turn ago: by event,
         * not stream sync (the stream also holds the other windows' copies this read should
         * overlap), and for the pool's memcpys out of it. */
        auto acquire = [&](int b) -> int {
            for (size_t k = 0; k < nr; ++k)
                if (live[(size_t)b * nr + k]) {
                    RAD_TRY(rad_event_sync(ev[(size_t)b * nr + k]));
                    live[(size_t)b * nr + k] = 0;
                }
            pool->drain(b);
            return RAD_OK;
        };
        auto release = [&](int b) -> int {
            for (size_t k = 0; k < nr; ++k)
                if (touched[k]) {
                    RAD_TRY(rad_event_record(ev[(size_t)b * nr + k], st[k]));
                    live[(size_t)b * nr + k] = 1;
                    touched[k] = 0;
                }
            return RAD_OK;
        };

        const auto t0 = std::chrono::steady_clock::now();
        int64_t    last_note = 0;
        /* Progress lines name a container offset, which `rad-info -v` maps back to a weight, to
         * localise a stalled sweep. Every 8 GiB by default; RADIANCE_DEBUG_LOAD_EVERY_MIB sets a
         * finer interval. */
        int64_t kNoteEvery = 8LL << 30;
        if (const char* e = getenv("RADIANCE_DEBUG_LOAD_EVERY_MIB")) {
            const long long v = atoll(e);
            if (v > 0) kNoteEvery = (int64_t)v << 20;
        }
        /* The reads, in file order. A window is filled by one or more segments, each one read
         * of a stretch of file: runs chain into a segment across gaps up to kSegGap, which cost
         * less to read through than to break the read at; a larger gap ends the segment and the
         * next goes on in the same window, packed. A restore that refills scattered experts (a
         * MoE whose park took 64 MiB chunks of its expert pool) reads 16 GiB for the 13 it needs;
         * read through gaps up to 4 MiB it would read 36. A stretch longer than a window is read
         * window by window. `i`, `j`: the runs of the segment's chain. */
        struct Seg { int64_t c0, c1, woff; size_t i, j; size_t read; };
        struct Read { size_t s0, s1; int left; const uint8_t* win; };
        std::vector<Seg> segs;
        std::vector<Read> reads;
        {
            Read cur{ 0, 0, 0, nullptr };
            int64_t used = 0;
            const int64_t cap = window + 2 * kBlk;   /* a window's pinned bytes */
            auto close = [&] {
                if (cur.s1 > cur.s0) {
                    cur.left = (int)(cur.s1 - cur.s0);
                    reads.push_back(cur);
                }
                cur = Read{ segs.size(), segs.size(), 0, nullptr };
                used = 0;
            };
            for (size_t i = 0; i < runs.size();) {
                const int64_t g0 = runs[i].foff;
                int64_t g1 = g0 + runs[i].span;
                size_t  j  = i + 1;
                for (; j < runs.size(); ++j) {
                    if (runs[j].foff - g1 > kSegGap) break;
                    g1 = std::max(g1, runs[j].foff + runs[j].span);
                }
                for (int64_t c0 = g0; c0 < g1;) {
                    /* A segment takes its stretch's whole blocks: up to two more than its bytes. */
                    const int64_t fit = cap - used - 2 * kBlk;
                    if (fit < std::min(g1 - c0, kSegMin) && used > 0) { close(); continue; }
                    int64_t c1 = std::min(g1, c0 + fit);
                    if (c1 < g1) c1 = pool->cut_between_weights(runs, i, j, c0, c1, window);
                    segs.push_back({ c0, c1, used, i, j, reads.size() });
                    cur.s1 = segs.size();
                    used += align_up(c1, kBlk) - c0 / kBlk * kBlk;
                    c0 = c1;
                    if (c0 < g1) close();
                }
                i = j;
            }
            close();
            for (size_t r = 0; r < reads.size(); ++r)
                for (size_t k = reads[r].s0; k < reads[r].s1; ++k) segs[k].read = r;
        }
        if (progress) {
            /* What the readers will count: the segments, gaps read through included. */
            int64_t n = 0;
            for (const Seg& sg : segs) n += sg.c1 - sg.c0;
            progress->total = n;
        }

        /* The readers take segments in file order, the segments of read k going into window
         * k % kWin once the issuing thread has posted it (its window's previous copies are
         * done); a read is filled when its last segment is. Each reader has its own descriptor,
         * since DirectFile's tail bounce is per object. */
        std::mutex rmu;
        std::condition_variable rcv;
        /* Windows [0, pinned) are pinned. A reader waits for the window it fills; the issue loop
         * only ever sees windows a reader filled. */
        int pinned = 1;
        size_t posted = std::min(reads.size(), (size_t)kWin), taken = 0;
        std::vector<char> filled(reads.size(), 0);
        int rerr = RAD_OK, inflight = 0;
        bool rstop = false;
        auto busy0 = std::chrono::steady_clock::now();
        auto reader = [&] {
            DirectFile f;
            const int orc = f.open(file->path(), RAD_DIO_READ | RAD_DIO_ALLOW_BUFFERED);
            for (;;) {
                size_t k;
                {
                    std::unique_lock<std::mutex> lk(rmu);
                    rcv.wait(lk, [&] {
                        return rstop || rerr < 0 || taken >= segs.size() ||
                               (segs[taken].read < posted && (int)(segs[taken].read % kWin) < pinned);
                    });
                    if (rstop || rerr < 0 || taken >= segs.size()) return;
                    k = taken++;
                    if (inflight++ == 0) busy0 = std::chrono::steady_clock::now();
                }
                const Seg& sg = segs[k];
                const int rc = orc < 0 ? orc : fill(f, (int)(sg.read % kWin), sg.woff, sg.c0, sg.c1);
                {
                    std::lock_guard<std::mutex> lk(rmu);
                    if (--inflight == 0)
                        read_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - busy0).count();
                    Read& rd = reads[sg.read];
                    if (--rd.left == 0) {
                        rd.win = (const uint8_t*)buf[sg.read % kWin];
                        filled[sg.read] = 1;
                    }
                    if (rc < 0 && rerr == RAD_OK) rerr = rc;
                }
                rcv.notify_all();
            }
        };
        std::vector<std::thread> rth;
        std::thread pinner;
        /* Whatever way the issue loop ends, stop the pinner and readers before freeing windows. */
        struct Join {
            std::mutex& mu; std::condition_variable& cv; bool& stop;
            std::thread& pin; std::vector<std::thread>& th;
            ~Join() {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    stop = true;
                }
                cv.notify_all();
                if (pin.joinable()) pin.join();
                for (auto& t : th) t.join();
            }
        } join{ rmu, rcv, rstop, pinner, rth };
        for (int t = 0; t < kReaders; ++t) rth.emplace_back(reader);
        /* Only the windows the reads use: a short refill (a model coming back mostly from host
         * copies) reads into one or two, and pinning the rest would zero their pages beside the
         * copies to the card for nothing. Pinned with the device the first window was, since
         * pinning prefers that card's NUMA node; joined, whatever way the issue loop ends, before
         * the windows are freed. */
        const int want = (int)std::min<size_t>((size_t)kWin, reads.size());
        const int pin_dev = devices.empty() ? -1 : devices.back();
        if (want > 1) {
            pinner = std::thread([&, want, pin_dev] {
                if (pin_dev >= 0) (void)rad_dev_set(pin_dev);
                for (int b = 1; b < want; ++b) {
                    {
                        std::lock_guard<std::mutex> lk(rmu);
                        if (rstop || rerr < 0) return;
                    }
                    void* p = take_window();
                    {
                        std::lock_guard<std::mutex> lk(rmu);
                        if (!p) {
                            if (rerr == RAD_OK) rerr = RAD_E_NOMEM;
                        } else {
                            buf[b] = p;
                            pinned = b + 1;
                        }
                    }
                    rcv.notify_all();
                    if (!p) { no_window(); return; }
                }
            });
        }

        /* `lo` is the first unfinished run of the segment's chain. Runs are sorted by offset, so
         * one that ends before the segment is done for good and the scan never goes back. */
        size_t lo = 0, group = SIZE_MAX;
        for (size_t k = 0; k < reads.size(); ++k) {
            {
                std::unique_lock<std::mutex> lk(rmu);
                rcv.wait(lk, [&] { return filled[k] || rerr < 0; });
                if (rerr < 0) return rerr;
            }
            const Read& rd = reads[k];
            const int slot = (int)(k % kWin);
            /* Nothing is written to a destination before the first read is issued: the copies are
             * issued here and the relayout workers start from what this hands them. */
            if (k == 0 && before_writes) {
                const auto bw0 = std::chrono::steady_clock::now();
                RAD_TRY(before_writes());
                if (const double bs = std::chrono::duration<double>(std::chrono::steady_clock::now() - bw0).count(); bs > 1.0)
                    RAD_WARN("load: the first copies waited %.1f s for the clears of the memory they write", bs);
            }
            for (size_t si = rd.s0; si < rd.s1; ++si) {
                const Seg& sg = segs[si];
                if (sg.i != group) { group = sg.i; lo = sg.i; }
                while (lo < sg.j && runs[lo].foff + runs[lo].span <= sg.c0) ++lo;
                /* The segment's first byte: its blocks start at the window offset. */
                const uint8_t* at = rd.win + sg.woff + (sg.c0 - sg.c0 / kBlk * kBlk);
                win_now = at;
                c0_now = sg.c0;
                for (size_t q = lo; q < sg.j && runs[q].foff < sg.c1; ++q)
                    RAD_TRY(issue(runs[q], at, sg.c0, sg.c1, slot));
            }
            pool->copy_batch(gathered, slot);
            RAD_TRY(release(slot));
            /* The window issued kLag reads ago goes back to the readers once its copies are done. */
            if (k >= kLag) {
                const size_t old = k - kLag;
                RAD_TRY(acquire((int)(old % kWin)));
                {
                    std::lock_guard<std::mutex> lk(rmu);
                    posted = std::max(posted, std::min(reads.size(), old + kWin));
                }
                rcv.notify_all();
            }

            if (read_bytes - last_note >= kNoteEvery) {
                last_note = read_bytes;
                const double sec = std::chrono::duration<double>(
                                       std::chrono::steady_clock::now() - t0).count();
                RAD_INFO("load: %s of %s read, %.1f GB/s, at container offset %lld",
                         humanb(read_bytes).c_str(), humanb(want_bytes).c_str(),
                         read_bytes / (sec > 0 ? sec : 1) / 1e9, (long long)segs[rd.s1 - 1].c1);
            }
        }

        /* The last host synchronisation before serving (spec §5.4). */
        for (size_t k = 0; k < nr; ++k) if (st[k]) {
            if (k < devices.size()) RAD_TRY(rad_dev_set(devices[k]));
            RAD_TRY(rad_stream_sync(st[k]));
        }
        for (int b = 0; b < kWin; ++b) pool->drain(b);

        const double s = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - t0).count();
        /* Wall time vs disk time: when they match, the sweep is at the drive's ceiling; the
         * difference is copies that did not overlap a read (host memcpys, the issue loop). */
        RAD_INFO("load: one pass over the container, %s read in %.1f s (%.1f GB/s) for %zu "
                 "rank(s); %.1f s of that was the disk (%.1f GB/s)",
                 humanb(read_bytes).c_str(), s, read_bytes / (s > 0 ? s : 1) / 1e9, nr,
                 read_s, read_bytes / (read_s > 0 ? read_s : 1) / 1e9);
        return RAD_OK;
    }();

    /* Release the page cache of weights never read from the file again. The mapped tier's pages
     * stay (RadFile::keep_cached, named where load_weights publishes a mapped weight): an n-gram
     * table is gathered from its mapping on every step, and with its pages dropped the first long
     * prefill after each load or restore faults them back from the drive (a 103 GiB table: 1460
     * against 1998 tok/s on a 24k prompt). */
    file->drop_blob_cache();
    /* Drain before freeing: a sweep that failed part-way may have copies outstanding. */
    if (rc < 0) {
        int fence = RAD_OK;
        for (size_t k = 0; k < nr; ++k) if (st[k]) {
            const int selected = rad_dev_set(devices[k]);
            const int synced = rad_stream_sync(st[k]);
            if (fence >= 0 && (selected < 0 || synced < 0))
                fence = selected < 0 ? selected : synced;
        }
        if (fence < 0)
            fatal("load: failed sweep streams did not drain; refusing to recycle their pinned windows");
    }
    for (int b = 0; b < kWin; ++b) pool->drain(b);
    for (int b = 0; b < kWin; ++b) give_window(buf[b]);
    for (size_t k = 0; k < nr; ++k) {
        if (k < devices.size()) (void)rad_dev_set(devices[k]);
        for (int b = 0; b < kWin; ++b) {
            RadEvent& e = ev[(size_t)b * nr + k];
            if (e) { rad_event_destroy(e); e = nullptr; }
        }
        if (st[k]) { rad_stream_destroy(st[k]); st[k] = nullptr; }
    }
    if (!devices.empty()) (void)rad_dev_set(devices[0]);
    *read_out = read_bytes;
    return rc;
}

/* Read one rank's share of a checkpoint weight's selected planes from the mapped tensors into
 * `in` at the pool's offsets: whole rows in one read, a column share a block of rows at a time.
 * A reshaped whole plane has the same bytes, so it is read in the checkpoint's rows. */
#ifdef RAD_LOADER_INTERNALS_TEST
} /* namespace loader_test */
#else
static int fill_from_checkpoint(const CkptWeight& cw, const std::vector<PlaneShare>& shares,
                                const std::vector<int>& sel, const std::vector<int64_t>& offs,
                                const std::string& name, uint8_t* in) {
    std::vector<uint8_t> rows;
    std::string why;
    for (size_t k = 0; k < shares.size(); ++k) {
        const PlaneShare& sh = shares[k];
        uint8_t* at = in + offs[k];
        const RadEncPlane& p = cw.enc.plane[sel[k]];
        int64_t pr = 0, pc = 0;
        rad_enc_plane_dims(&p, cw.rows, cw.cols, &pr, &pc);
        const int64_t crb = rad_enc_row_bytes(p.dtype, pc);
        for (const PlaneShare::Rect& q : sh.rects) {
            if (q.rows <= 0) continue;
            if (q.byte0 == 0 && q.bytes == sh.row_bytes) {
                const int64_t off = q.row0 * sh.row_bytes, n = q.rows * sh.row_bytes;
                if (crb <= 0 || off % crb || n % crb) {
                    RAD_ERR("load: '%s': rows [%lld, %lld) of its '%s' plane do not fall on the "
                            "checkpoint's rows", name.c_str(), (long long)q.row0,
                            (long long)(q.row0 + q.rows), p.role);
                    return RAD_E_SHAPE;
                }
                if (ckpt_plane_rows(cw, sel[k], off / crb, n / crb, at, &why) != RAD_OK) {
                    RAD_ERR("load: '%s': %s", name.c_str(), why.c_str());
                    return RAD_E_FORMAT;
                }
                at += n;
                continue;
            }
            const int64_t step = std::max<int64_t>(1, (64ll << 20) / std::max<int64_t>(crb, 1));
            for (int64_t r0 = 0; r0 < q.rows; r0 += step) {
                const int64_t nr = std::min(step, q.rows - r0);
                rows.resize((size_t)(nr * crb));
                if (ckpt_plane_rows(cw, sel[k], q.row0 + r0, nr, rows.data(), &why) != RAD_OK) {
                    RAD_ERR("load: '%s': %s", name.c_str(), why.c_str());
                    return RAD_E_FORMAT;
                }
                for (int64_t r = 0; r < nr; ++r) {
                    std::memcpy(at, rows.data() + r * crb + q.byte0, (size_t)q.bytes);
                    at += q.bytes;
                }
            }
        }
    }
    return RAD_OK;
}

/* --weight-sidecar: this rank's share of a sidecar entry's selected planes, out of the sidecar's mapping, laid
 * out as the sweep lays a container entry's (each rectangle's rows packed, the planes at `offs`). */
static int fill_from_sidecar(const RadFile& side, const RadFileEntry& se, const std::vector<PlaneShare>& shares,
                             const std::vector<int>& sel, const std::vector<int64_t>& offs, const std::string& name,
                             uint8_t* in) {
    for (size_t k = 0; k < shares.size(); ++k) {
        const PlaneShare& sh = shares[k];
        const RadFilePlane& pk = side.plane(se, sel[k]);
        const uint8_t* base = side.data(pk);
        uint8_t* at = in + offs[k];
        for (const PlaneShare::Rect& q : sh.rects) {
            if (q.rows <= 0) continue;
            const int64_t a = q.row0 * sh.row_bytes + q.byte0, len = (q.rows - 1) * sh.row_bytes + q.bytes;
            if (a < 0 || len < 0 || a > (int64_t)pk.bytes - len) {
                RAD_ERR("load: '%s' would read [%lld, %lld) of a %llu-byte '%s' plane of the weight sidecar %s",
                        name.c_str(), (long long)a, (long long)(a + len), (unsigned long long)pk.bytes,
                        side.encoding(se).plane[sel[k]].role, side.path());
                return RAD_E_FORMAT;
            }
            if (q.byte0 == 0 && q.bytes == sh.row_bytes) {
                std::memcpy(at, base + a, (size_t)(q.rows * q.bytes));
                at += q.rows * q.bytes;
                continue;
            }
            for (int64_t y = 0; y < q.rows; ++y) {
                std::memcpy(at, base + a + y * sh.row_bytes, (size_t)q.bytes);
                at += q.bytes;
            }
        }
    }
    return RAD_OK;
}

/* The runs and the staged weight (when it is relaid, widened or narrowed) that fill weight `wi` of
 * `prog` on rank `rank` from container entry `ent`, its shares `sh`, into `dst0`: stored as is, the
 * share goes from the file to the destination; otherwise it is staged plane by plane for the
 * relayout pool, which writes the destination. Every source range must lie inside its plane:
 * offsets depend on the rank index (rank 0 always starts at the plane's start, so it never
 * exercises the arithmetic), and an overrun would read the wrong weight. The load's walk and a
 * restore's refill (Engine::refill_weights) both plan through here. */
int Engine::expert_profile_load() {
    if (cfg_.expert_profile.empty() || !expert_profile_.empty()) return RAD_OK;
    int32_t trunk = -1;
    const int pr = xs_profile_load(cfg_.expert_profile, &expert_profile_, &trunk);
    if (pr < 0) return pr;
    /* A profile from another model would rank its layers onto this one's. */
    if (trunk >= 0 && trunk != (int32_t)meta_.n_layers) {
        RAD_ERR("--expert-profile: %s counts %d trunk layers and this model has %d: it was "
                "recorded on another model", cfg_.expert_profile.c_str(), (int)trunk,
                (int)meta_.n_layers);
        expert_profile_.clear();
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

int Engine::profile_to_local(const Program& prog, const RadFileProfile* prof, int64_t n,
                             std::vector<RadFileProfile>* out) const {
    out->clear();
    /* (layer, model expert) -> the rank's index: every weight of a unit names one expert. */
    std::map<std::pair<int32_t, int32_t>, int32_t> local;
    for (size_t w = 1; w < prog.weights.size(); ++w) {
        const WeightInfo& wi = prog.weights[w];
        const int32_t l = wi.decl.group.layer, e = wi.decl.group.expert;
        if (l < 0 || e < 0) continue;
        const RadFileEntry* fe = file_ ? file_->find(wi.source) : nullptr;
        if (!fe || fe->layer != l || fe->expert < 0) continue;
        local.emplace(std::make_pair(l, (int32_t)fe->expert), e);
    }
    if (local.empty()) return RAD_E_NOTFOUND;
    for (int64_t i = 0; i < n; ++i) {
        auto it = local.find(std::make_pair(prof[i].layer, prof[i].expert));
        if (it == local.end()) continue;
        RadFileProfile p = prof[i];
        p.expert = it->second;
        out->push_back(p);
    }
    return RAD_OK;
}

static int plan_container_weight(RadFile& file, const RadFileEntry& ent, const Program& prog,
                                 size_t wi, const PlaneShare* sh, int rank, int device,
                                 uint8_t* dst0, bool dev, std::vector<LoadRun>& runs,
                                 std::vector<StagedWeight>& staged, int64_t* total) {
    const WeightInfo& w = prog.weights[wi];
    const RadFileEntry* e = &ent;
    const int64_t file_bytes = file.size();
    int32_t stage = -1;
    if (!w.identity || w.widen || w.narrow) {
        stage = (int32_t)staged.size();
        staged.emplace_back();
        StagedWeight& sw = staged.back();
        sw.prog = &prog;
        sw.wi = wi;
        sw.device = device;
        sw.dst = dst0;
        sw.dev = dev;
        (void)sw.lay_out_planes(sh, w.n_sel);
    } else if (sh[0].dense_bytes() != w.stored_bytes) {
        RAD_ERR("rank %d: '%s': this rank's share is %lld bytes and the slot %lld", rank,
                w.name.c_str(), (long long)sh[0].dense_bytes(), (long long)w.stored_bytes);
        return RAD_E_FORMAT;
    }
    for (int k = 0; k < w.n_sel; ++k) {
        const RadFilePlane& pk = file.plane(*e, w.sel[k]);
        int64_t doff = stage >= 0 ? staged[(size_t)stage].plane_off[k] : 0;
        for (const PlaneShare::Rect& q : sh[k].rects) {
            if (q.rows <= 0) continue;
            const int64_t foff = (int64_t)pk.offset + q.row0 * sh[k].row_bytes + q.byte0;
            const int64_t len = (q.rows - 1) * sh[k].row_bytes + q.bytes;
            if (foff < 0 || len < 0 || foff > file_bytes - len ||
                pk.bytes > (uint64_t)INT64_MAX - pk.offset ||
                foff > (int64_t)(pk.offset + pk.bytes) - len) {
                RAD_ERR("rank %d: '%s' would read [%lld, %lld), outside its '%s' plane "
                        "[%llu, %llu)", rank, w.name.c_str(), (long long)foff,
                        (long long)(foff + len), file.encoding(*e).plane[w.sel[k]].role,
                        (unsigned long long)pk.offset, (unsigned long long)(pk.offset + pk.bytes));
                return RAD_E_FORMAT;
            }
            uint8_t* dst = stage >= 0 ? (uint8_t*)(intptr_t)doff : dst0 + doff;
            const bool dense = q.byte0 == 0 && q.bytes == sh[k].row_bytes;
            if (dense)
                runs.push_back(LoadRun{ foff, q.rows * q.bytes, dst, q.rows * q.bytes,
                                        q.rows * q.bytes, 1, rank, stage >= 0 ? 0 : (dev ? 1 : 0), stage });
            else
                runs.push_back(LoadRun{ foff, len, dst, q.bytes, sh[k].row_bytes, q.rows, rank,
                                        stage >= 0 ? 0 : (dev ? 1 : 0), stage });
            *total += q.rows * q.bytes;
            doff += q.rows * q.bytes;
        }
    }
    return RAD_OK;
}

static int relayout_worker_count() {
    const unsigned hw = std::thread::hardware_concurrency();
    return (int)std::max(2u, std::min(16u, hw > 2 ? hw - 2 : 2u));
}

int Engine::load_weights() {
    int64_t total = 0, n_loaded = 0, n_missing = 0;
    /* Counted apart from `n_loaded`: mapped weights are published in place, not loaded. */
    int64_t n_mapped = 0, mapped_bytes = 0;
    /* Of the container's own bytes, what the mapped tier reads: left in the page cache. */
    int64_t mapped_kept = 0;
    /* --weight-sidecar: weights a sidecar's entry stands in for (also in n_loaded / total). */
    int64_t n_side = 0, side_bytes = 0;

    /* Two phases. The walk decides which rank wants which bytes, where they land, and what is
     * refused, without touching the disk; sweep_container then reads the container once in file
     * order (reading per rank in declaration order would run far below the sequential rate and
     * read replicated weights once per rank). */
    std::vector<LoadRun> runs;
    std::vector<StagedWeight> staged;
    int64_t n_out = 0;      /* destination overruns reported, capped */

    /* ============================================================== the walk */
    std::unordered_map<std::string, std::pair<const void*, const void*>> shared_towers;
    for (auto& r : ranks_) {
        LogRank lr(r->index);
        /* Bind before allocating for this rank (as in plan()). */
        RAD_TRY(rad_dev_set(r->device));

        /* The container is the file tier (--weights-disk-tier places units on Tier::SSD), so the
         * mover needs its path. It reads the container with O_DIRECT: weights are RAD_ALIGN_UNIT-
         * aligned (rad_format.h), DirectFile's alignment, so stages take the no-bounce path. */
        MoverConfig mc{};
        mc.container_path = file_ ? cfg_.model : std::string();
        /* The lent slots kept free for swaps follow the swaps asked for (mover.h): a rank that
         * holds nearly all its experts gets the idle ones back as residents. */
        mc.turnover_adaptive = true;
        /* Copyless-resident experts: keep a host copy of every movable expert for life, so a
         * demotion is a copyless drop (no D2H). --copyless-residents. */
        mc.copyless_residents = cfg_.copyless_residents;
        mc.shared_towers = &shared_towers;
        mc.rank = r->index;
        RAD_TRY(r->mover.init(r->program, r->plan, mc, &r->pools));
        /* What the mover took, before the first copy. Its slabs are allocated in init, so the pool
         * is as full as it will get; a load stopping with zero free is a placement failure, not
         * a loader one. */
        RAD_INFO("load: rank %d, mover took %s, weights pool %s free of %s", r->index,
                 humanb(r->pools.weights().used()).c_str(),
                 humanb(r->pools.weights().avail()).c_str(),
                 humanb(r->pools.weights().used() + r->pools.weights().avail()).c_str());

        /* The heat engine, bound to the same plan. On a static plan (all_vram, --deterministic) it
         * returns RAD_OK with `enabled() == false`. */
        RAD_TRY(r->heat.init(r->plan, HeatParams{}));

        /* Every destination must lie inside the weights pool. A copy past its end targets memory
         * the process does not own, which on this driver does not fault: the copy never completes
         * and the host spins in the runtime, like a hang. Checked for every copy before any
         * starts. */
        const uint8_t* wp_lo = (const uint8_t*)r->pools.weights().base();
        const uint8_t* wp_hi = wp_lo + r->pools.weights().bytes();
        auto dst_fits = [&](const void* p, int64_t len, const char* nm) {
            const uint8_t* q = (const uint8_t*)p;
            if (!wp_lo || (q >= wp_lo && q + len <= wp_hi)) return true;
            if (++n_out <= 8)
                RAD_ERR("rank %d: '%s' writes %lld bytes at %p, which is outside the %s weights "
                        "pool [%p, %p). The slot was carved from somewhere else, or past the end.",
                        r->index, nm, (long long)len, p,
                        humanb(r->pools.weights().bytes()).c_str(), (const void*)wp_lo,
                        (const void*)wp_hi);
            return false;
        };

        std::vector<uint8_t> shared_tower_w(r->program.weights.size(), 0);
        if (r->index > 0) {
            for (const MoveUnit& mu : r->plan.units) {
                if (!mu.shared_tower) continue;
                for (rad_weight wi : mu.weights)
                    if (wi > 0 && (size_t)wi < shared_tower_w.size()) shared_tower_w[(size_t)wi] = 1;
            }
        }
        /* --vision-tower-placement disk: a tower weight is read for an encode, not at load, so
         * its unit has no slot and no address here. The loader still fills in its tier, site and
         * plane offsets above, which Engine::load_towers reads it by. */
        std::vector<uint8_t> disk_tower_w(r->program.weights.size(), 0);
        for (const MoveUnit& mu : r->plan.units) {
            if (!mu.tower_disk) continue;
            for (rad_weight wi : mu.weights)
                if (wi > 0 && (size_t)wi < disk_tower_w.size()) disk_tower_w[(size_t)wi] = 1;
        }
        for (size_t i = 1; i < r->program.weights.size(); ++i) {
            WeightInfo& w = r->program.weights[i];
            if (w.alias_of > 0) continue;
            /* The planes' source: a container entry or the checkpoint tensors declare resolved,
             * giving the encoding and logical shape the share is cut in. With --weight-sidecar, a weight
             * sidecar's entry stands in for the container's of the same name (open_weight_sidecar);
             * its planes are staged like a checkpoint's, read by the workers, not the sweep. */
            const RadFileEntry* se = side_ ? side_->find(w.source) : nullptr;
            const RadFileEntry* e = se ? nullptr : file_ ? file_->find(w.source) : nullptr;
            const CkptWeight* cw = ckpt_src_ ? ckpt_src_->find(w.source) : nullptr;
            if (!e && !cw && !se) {
                if (w.decl.optional) continue;
                const std::string why = ckpt_src_ ? ckpt_src_->missing(w.source) : std::string();
                if (!why.empty())
                    RAD_ERR("rank %d: '%s' was declared over '%s', and %s", r->index,
                            w.name.c_str(), w.source.c_str(), why.c_str());
                else
                    RAD_ERR("rank %d: '%s' was declared over '%s', which is not in %s",
                            r->index, w.name.c_str(), w.source.c_str(), cfg_.model.c_str());
                ++n_missing;
                continue;
            }
            const RadEncoding& src_enc = se ? side_->encoding(*se) : e ? file_->encoding(*e) : cw->enc;
            const uint32_t src_rank = se ? se->rank : e ? e->rank : cw->rank;
            const int64_t* src_shape = se ? se->shape : e ? e->shape : cw->shape;

            /* The source must hold the encoding declare saw (rad_weight_encoding) and every layout
             * hook answered for; otherwise refuse rather than relayout the wrong bytes. */
            if (!rad_enc_equal(&src_enc, &w.enc)) {
                char want[256], have[256];
                rad_enc_format(&w.enc, want, sizeof want);
                rad_enc_format(&src_enc, have, sizeof have);
                RAD_ERR("rank %d: '%s' was declared against '%s' as %s, and %s holds it as %s",
                        r->index, w.name.c_str(), w.source.c_str(), want,
                        se ? side_->path() : cfg_.model.c_str(), have);
                return RAD_E_FORMAT;
            }

            /* Copy the planner's decision (Plan::weight[], a parallel array) onto WeightInfo.
             * Ctx::bind_weights picks RAD_DOMAIN_HOST only when every weight operand has
             * Site::Host, so without this host-site execution is unreachable. file_offset (the
             * selected plane's) is what Mover::stage preads for a weight read in place
             * (weight_file_direct); unset, it would read the file header. Set before the residency
             * lookup, because a file-tier weight has no address yet and `continue`s below. */
            w.tier        = r->plan.weight[i].tier;
            w.site        = r->plan.weight[i].site;
            w.slab_slot   = r->plan.weight[i].slab_slot;
            for (int k = 0; k < RAD_ENC_MAX_PLANES; ++k) w.file_plane_offset[k] = 0;
            if (e) {
                for (int k = 0; k < w.n_sel && k < RAD_ENC_MAX_PLANES; ++k)
                    w.file_plane_offset[k] = file_->plane(*e, w.sel[k]).offset;
            }
            w.file_offset = w.file_plane_offset[0];
            const bool direct = weight_file_direct(w, cfg_.tp);
            const bool relaid = e && !se && weight_file_relaid(r->program, w, cfg_.tp);
            if (se && (w.tier == Tier::Mapped || w.tier == Tier::SSD)) {
                RAD_ERR("rank %d: '%s' comes from the weight sidecar %s (--weight-sidecar) and was "
                        "placed on the %s tier, which reads the container where it lies; a sidecar's "
                        "weight is loaded into a pool", r->index, w.name.c_str(), side_->path(),
                        tier_name(w.tier));
                return RAD_E_STATE;
            }
            if ((w.tier == Tier::Mapped && (!direct || !e)) ||
                (w.tier == Tier::SSD && ((!direct && !relaid) || !e))) {
                RAD_ERR("rank %d: '%s' was placed on the %s tier, which reads the container where "
                        "it lies, and its stored form is not the container's (%s)", r->index,
                        w.name.c_str(), tier_name(w.tier),
                        w.widen ? "widened at load"
                                : w.narrow ? "narrowed at load"
                                           : w.identity ? "a shard of it"
                                                        : w.layout_tag.c_str());
                return RAD_E_STATE;
            }
            if (relaid) {
                for (int k = 0; k < w.n_sel; ++k) {
                    const RadFilePlane& pk = file_->plane(*e, w.sel[k]);
                    const int64_t want = weight_plane_bytes(w, k);
                    if (want <= 0 || (int64_t)pk.bytes != want) {
                        RAD_ERR("rank %d: '%s' plane %d ('%s') in container has %llu bytes, "
                                "expected %lld", r->index, w.name.c_str(), k,
                                file_->encoding(*e).plane[w.sel[k]].role,
                                (unsigned long long)pk.bytes, (long long)want);
                        return RAD_E_FORMAT;
                    }
                }
            }

            /* The mapped tier is published, not loaded: the container stays mmapped for the
             * engine's life (core/format/radfile.cpp), and the sweep never reads these bytes.
             * Publish through the residency table too, not only WeightInfo::ptr, because
             * Ctx::resolve_weight reads the table whenever a mover exists. */
            if (w.tier == Tier::Mapped) {
                const RadFilePlane& p0 = file_->plane(*e, w.sel[0]);
                const int64_t n = (int64_t)p0.bytes;
                if (n != w.stored_bytes) {
                    RAD_ERR("'%s': the container's '%s' plane has %lld bytes, the declaration "
                            "wants %lld", w.name.c_str(), file_->encoding(*e).plane[w.sel[0]].role,
                            (long long)n, (long long)w.stored_bytes);
                    return RAD_E_FORMAT;
                }
                w.ptr = (void*)file_->data(p0);
                w.host_ptr = w.ptr;
                /* --ngram-placement ram: the gather reads a copy instead of the mapping: pinned
                 * memory for a device kernel on the zero-copy site, or locked memory for the host
                 * gather. If auto's copy fails, the table stays in the container (a card's gather
                 * moves to the host); if `ram` was asked for, startup fails. */
                if (cfg_.ngram_resolved == TablePlacement::Ram &&
                    is_ngram_table(r->program, (rad_weight)i)) {
                    const bool card = w.site == Site::DeviceZeroCopy;
                    void* copy = nullptr;
                    std::string why;
                    const int cs = copy_table((const uint8_t*)w.ptr, n, (int64_t)p0.offset, card,
                                              &copy, &why);
                    if (cs == RAD_OK) {
                        void* on_card = card ? rad_dev_device_ptr(copy) : nullptr;
                        w.ptr = on_card ? on_card : copy;
                        w.host_ptr = copy;
                        r->mover.publish_mapped((rad_weight)i, w.ptr);
                        continue;   /* reported once, by copy_table, and not as mapped */
                    }
                    const char* into = card ? "pinned" : "locked";
                    if (cfg_.ngram_placement == TablePlacement::Ram) {
                        RAD_ERR("--ngram-placement ram: '%s' could not be copied into %s memory: "
                                "%s", w.name.c_str(), into, why.c_str());
                        return cs;
                    }
                    if (card && !ngram_gather_to_host()) {
                        RAD_ERR("--ngram-placement auto: '%s' could not be copied into pinned "
                                "memory (%s), and no loaded kernel plugin gathers it on the host, "
                                "which is what reads it from the container", w.name.c_str(),
                                why.c_str());
                        return cs;
                    }
                    RAD_WARN("--ngram-placement auto: '%s' could not be copied into %s memory "
                             "(%s); it is read from the container%s", w.name.c_str(), into,
                             why.c_str(), card ? " by the host gather" : "");
                    cfg_.ngram_resolved = TablePlacement::Disk;
                    decide("--ngram-placement", "disk",
                           fmt("auto chose a %s copy in RAM, which could not be made (%s); the "
                               "rows are read from the container%s", into, why.c_str(),
                               card ? " by the host gather" : ""));
                }
                /* --ngram-placement disk=DIR: the table's own file instead of the container. */
                if (cfg_.ngram_resolved == TablePlacement::Disk && !cfg_.ngram_disk_dir.empty() &&
                    is_ngram_table(r->program, (rad_weight)i) && n >= kTableShareMin) {
                    void* m = nullptr;
                    for (size_t k = 0; k < table_files_.size() && !m; ++k)
                        if (table_file_src_[k] == w.host_ptr) m = table_files_[k].base;
                    std::string why;
                    if (!m) {
                        const int fs = table_file_map((const uint8_t*)w.ptr, n, (int64_t)p0.offset,
                                                      &m, &why);
                        if (fs != RAD_OK) {
                            RAD_ERR("--ngram-placement disk=%s: '%s': %s",
                                    cfg_.ngram_disk_dir.c_str(), w.name.c_str(), why.c_str());
                            return fs;
                        }
                        table_file_src_.push_back(w.host_ptr);
                    }
                    w.ptr = m;
                    w.host_ptr = m;
                }
                /* No readahead on a mapped weight: a host kernel gathers a few rows from a table
                 * too large to be resident, so the default 128 KiB readahead would read 32 pages
                 * for a row of a few hundred bytes. MADV_RANDOM is per range, so the rest of the
                 * container keeps sequential readahead. The effect shows only with a cold cache. */
                posix_madvise(w.ptr, (size_t)n, POSIX_MADV_RANDOM);
                if (file_) mapped_kept = file_->keep_cached(w.host_ptr, n);
                r->mover.publish_mapped((rad_weight)i, w.ptr);
                ++n_mapped;
                mapped_bytes += n;
                continue;
            }

            if (disk_tower_w[i]) continue;
            const WeightSlot* slot = r->mover.residency()->lookup((rad_weight)i);
            if (!slot || !slot->ptr) {
                /* A file-tier unit has no address until the mover stages it (spec §5.4). */
                if (w.tier == Tier::SSD) continue;
                RAD_ERR("rank %d: '%s' has no address after mover init", r->index, w.name.c_str());
                return RAD_E_STATE;
            }

            /* The address must also land on WeightInfo: with everything in VRAM, Ctx has no
             * residency table and Ctx::resolve_weight reads WeightInfo::ptr
             * (core/runtime/issue.cpp). `generation` is not bumped, since bind_weights first runs
             * after this, in Ctx::init. */
            w.ptr = slot->ptr;

            /* Replicated encoder-tower units on rank > 0 reuse rank 0's pinned host copy, which
             * rank 0 already loaded above; skip reading and overwriting it. */
            if (shared_tower_w[i]) continue;

            /* Host-pool destinations stay a memcpy. The pool is pinned and device-mapped
             * (core/mem/pools.cpp), but an async host-to-host copy on this stack is the same memcpy
             * behind a stream, not a DMA, so streaming it would not overlap it with reads. */
            const bool dev = w.tier == Tier::VRAM;
            if (dev && !dst_fits(slot->ptr, w.stored_bytes, w.name.c_str())) return RAD_E_STATE;

            /* This rank's share of the selected planes (format/share.h). */
            PlaneShare sh[RAD_ENC_MAX_PLANES];
            std::string why;
            if (weight_share(w, src_enc, src_rank, src_shape, cfg_.tp, r->index, sh, &why) !=
                RAD_OK) {
                RAD_ERR("rank %d: '%s' at --tp %d: %s", r->index, w.name.c_str(), cfg_.tp,
                        why.c_str());
                return RAD_E_SHAPE;
            }

            /* From a checkpoint every weight is staged and read by its worker (no sweep); the pool
             * stores it as is, widened, or relaid. So is a weight a sidecar's entry stands in for
             * (--weight-sidecar): its worker copies this rank's share out of the sidecar's mapping, and
             * the sweep, which reads only the container, delivers it afterwards. */
            if (!e) {
                StagedWeight sw;
                sw.prog = &r->program;
                sw.wi = i;
                sw.device = r->device;
                sw.dst = (uint8_t*)slot->ptr;
                sw.dev = dev;
                total += sw.lay_out_planes(sh, w.n_sel);
                if (w.identity && !w.widen && !w.narrow &&
                    sh[0].dense_bytes() != w.stored_bytes) {
                    RAD_ERR("rank %d: '%s': this rank's share is %lld bytes and the slot %lld",
                            r->index, w.name.c_str(), (long long)sh[0].dense_bytes(),
                            (long long)w.stored_bytes);
                    return RAD_E_FORMAT;
                }
                std::vector<PlaneShare> shares(sh, sh + w.n_sel);
                std::vector<int> sel(w.sel, w.sel + w.n_sel);
                std::vector<int64_t> offs(sw.plane_off, sw.plane_off + w.n_sel);
                const std::string name = w.name;
                if (se) {
                    const RadFile* sf = side_.get();
                    sw.fill = [sf, se, shares, sel, offs, name](uint8_t* in) -> int {
                        return fill_from_sidecar(*sf, *se, shares, sel, offs, name, in);
                    };
                    ++n_side;
                    for (int k = 0; k < w.n_sel; ++k) side_bytes += sh[k].dense_bytes();
                } else {
                    sw.fill = [cw, shares, sel, offs, name](uint8_t* in) -> int {
                        return fill_from_checkpoint(*cw, shares, sel, offs, name, in);
                    };
                }
                staged.push_back(std::move(sw));
                ++n_loaded;
                continue;
            }

            RAD_TRY(plan_container_weight(*file_, *e, r->program, i, sh, r->index, r->device,
                                          (uint8_t*)slot->ptr, dev, runs, staged, &total));
            ++n_loaded;
        }
        for (size_t i = 1; i < r->program.weights.size(); ++i) {
            WeightInfo& w = r->program.weights[i];
            if (w.alias_of == 0 || w.alias_of >= r->program.weights.size()) continue;
            const WeightInfo& bw = r->program.weights[w.alias_of];
            w.tier = bw.tier;
            w.site = bw.site;
            w.slab_slot = bw.slab_slot;
            w.ptr = bw.ptr ? (uint8_t*)bw.ptr + w.alias_byte_off : nullptr;
            w.host_ptr = bw.host_ptr ? (uint8_t*)bw.host_ptr + w.alias_byte_off : nullptr;
            r->mover.publish_mapped((rad_weight)i, w.ptr);
        }
    }

    /* --vision-tower-placement disk: rank 0's tower units, and on every rank the unit that holds
     * the same weights, by name (the plans come from one program, so a unit's first weight
     * names it on each). The units are laid out in one buffer in rank 0's order. */
    disk_towers_.clear();
    if (cfg_.tower_resolved == TablePlacement::Disk && !ranks_.empty()) {
        const Plan& p0 = ranks_[0]->plan;
        int64_t off = 0;
        for (size_t u = 0; u < p0.units.size(); ++u) {
            const MoveUnit& mu = p0.units[u];
            if (!mu.tower_disk) continue;
            DiskTower t;
            t.key     = mu.weights.empty() ? std::string() : ranks_[0]->program.weights[mu.weights[0]].name;
            t.weights = mu.weights;
            t.offset  = off;
            t.bytes   = align_up(mu.bytes, (int64_t)RAD_ALIGN_UNIT);
            off += t.bytes;
            for (const auto& r : ranks_) {
                int32_t found = -1;
                for (size_t v = 0; v < r->plan.units.size(); ++v) {
                    const MoveUnit& mv = r->plan.units[v];
                    if (mv.tower_disk && !mv.weights.empty() &&
                        r->program.weights[mv.weights[0]].name == t.key) {
                        found = (int32_t)v;
                        break;
                    }
                }
                t.unit.push_back(found);
            }
            disk_towers_.push_back(std::move(t));
        }
        for (const DiskTower& t : disk_towers_)
            for (int32_t v : t.unit)
                if (v < 0) {
                    RAD_ERR("--vision-tower-placement disk: encoder tower '%s' is on no unit of a "
                            "rank", t.key.c_str());
                    return RAD_E_STATE;
                }
        RAD_INFO("--vision-tower-placement disk: %zu encoder tower unit(s), %s, read from %s for "
                 "each encode", disk_towers_.size(), humanb(off).c_str(), cfg_.model.c_str());
    }

    if (n_missing) {
        RAD_ERR("%lld declared weights are absent from the container; the model cannot run",
                (long long)n_missing);
        return RAD_E_NOTFOUND;
    }

    /* ============================================================== the sweep */
    std::vector<int> devices;
    devices.reserve(ranks_.size());
    for (auto& r : ranks_) devices.push_back(r->device);
    int64_t read_bytes = 0;
    int64_t staged_bytes = 0;
    for (const StagedWeight& sw : staged) staged_bytes += sw.in_bytes;
    RelayoutPool pool(staged);
    /* Started even with nothing staged: the same workers fill host pool slots. */
    const int workers = relayout_worker_count();
    pool.start(workers, 4ll << 30);
    const auto rt0 = std::chrono::steady_clock::now();
    int sw_st = RAD_OK;
    load_progress_.phase = LoadProgress::kReading;
    if (file_) {
        sw_st = sweep_container(file_.get(), runs, devices, &pool, &read_bytes, {}, &load_progress_);
        /* --weight-sidecar: the sidecar's weights, which no sweep run delivers (they alone carry a fill
         * in a container's load), to the workers once the container is read. */
        for (size_t k = 0; k < staged.size() && sw_st == RAD_OK && !pool.failed(); ++k) {
            if (!staged[k].fill) continue;
            const int64_t n = staged[k].remaining;
            pool.reserve((int)k);
            pool.arrived((int)k, n);
        }
    } else {
        /* Every weight to the workers in declaration order, as the budget allows. Counted as it
         * is handed over, so the count runs ahead of the workers' reads by up to that budget. */
        int64_t all = 0;
        for (const StagedWeight& sw : staged) all += sw.remaining;
        load_progress_.total = all;
        for (size_t k = 0; k < staged.size() && !pool.failed(); ++k) {
            const int64_t n = staged[k].remaining;
            pool.reserve((int)k);
            pool.arrived((int)k, n);
            read_bytes += n;
            load_progress_.read += n;
        }
    }
    const int pool_st = pool.finish();
    RAD_TRY(sw_st);
    RAD_TRY(pool_st);
    load_progress_.phase = LoadProgress::kStarting;
    if (!staged.empty() && file_)
        RAD_INFO("load: %zu weight(s), %s of planes, rearranged for their kernels by %d worker(s) "
                 "behind the read, %s held at most; done %.1f s after the read began",
                 staged.size(), humanb(staged_bytes).c_str(), workers, humanb(pool.peak()).c_str(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - rt0).count());
    else if (!staged.empty())
        RAD_INFO("load: %zu weight(s), %s, read out of the checkpoint and laid out for their "
                 "kernels by %d worker(s), %s held at most, in %.1f s", staged.size(),
                 humanb(staged_bytes).c_str(), workers, humanb(pool.peak()).c_str(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - rt0).count());

    RAD_INFO("load: %lld weights, %s placed from %s of %s read", (long long)n_loaded,
             humanb(total).c_str(), humanb(read_bytes).c_str(),
             file_ ? "container" : "checkpoint");
    if (side_)
        RAD_INFO("load: %lld weight share(s), %s, read from the weight sidecar %s instead of the container "
                 "(--weight-sidecar; summed over ranks)", (long long)n_side, humanb(side_bytes).c_str(),
                 side_->path());
    if (n_mapped)
        /* Summed over ranks, which map the same file, so under TP the resident bytes are this
         * divided by --tp; the message says so. */
        RAD_INFO("load: %lld weight(s), %s, read in place from the container's mapping -- not "
                 "copied and charged to no pool%s; %s of the container stays page-cached for them",
                 (long long)n_mapped, humanb(mapped_bytes).c_str(),
                 cfg_.tp > 1 ? " (summed over ranks, which map the same file: the resident bytes "
                               "are that divided by --tp)" : "",
                 humanb(mapped_kept).c_str());
    return RAD_OK;
}

int Engine::refill_weights(const std::vector<PageSpan>& spans, const char* what,
                           const std::function<int()>& before_writes,
                           RefillDestination destination) {
    if (spans.empty()) return RAD_OK;
    if (!file_) {
        RAD_ERR("restore: %zu stretch(es) of weights to refill and no container to refill them from",
                spans.size());
        return RAD_E_STATE;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const bool host_only = destination == RefillDestination::Host;
    std::vector<LoadRun> runs;
    std::vector<StagedWeight> staged;
    int64_t total = 0, n_weights = 0;
    /* Each rank's stretches, sorted: the overlap test, and the clip every write of the refill
     * keeps to, so a weight that runs past them leaves the memory beyond alone (not this
     * refill's: on the card already, or a parked chunk with nothing mapped at it). Not resized
     * once filled: the staged weights point into it. */
    std::vector<std::vector<std::pair<uint8_t*, uint8_t*>>> clips(ranks_.size());
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        auto& r = ranks_[ri];
        LogRank lr(r->index);
        RAD_TRY(rad_dev_set(r->device));
        std::vector<std::pair<uint8_t*, uint8_t*>>& on = clips[ri];
        for (const PageSpan& s : spans)
            if (s.device == r->device) on.push_back({ (uint8_t*)s.p, (uint8_t*)s.p + s.bytes });
        if (on.empty()) continue;
        std::sort(on.begin(), on.end());
        auto touches = [&](const uint8_t* lo, int64_t n) {
            auto it = std::upper_bound(on.begin(), on.end(),
                                       std::make_pair(const_cast<uint8_t*>(lo + n), const_cast<uint8_t*>(lo + n)));
            return it != on.begin() && std::prev(it)->second > lo;
        };
        for (size_t i = 1; i < r->program.weights.size(); ++i) {
            const WeightInfo& w = r->program.weights[i];
            if (w.tier == Tier::Mapped || w.alias_of > 0) continue;
            /* Where the weight is now: its residency, which follows the expert slab's moves (the
             * load gave every weight one). Never WeightInfo::ptr, which keeps the load's address:
             * a unit the park dropped from the slab no longer owns that slot. */
            const WeightSlot* slot = r->mover.residency()->lookup((rad_weight)i);
            const uint8_t* at = slot ? (const uint8_t*)slot->ptr : nullptr;
            if (!at || !touches(at, w.stored_bytes)) continue;
            /* --weight-sidecar: a weight the sidecar stood in for at load is refilled from the sidecar too. */
            const RadFileEntry* se = side_ ? side_->find(w.source) : nullptr;
            const RadFileEntry* e = se ? nullptr : file_->find(w.source);
            if (!e && !se) {
                RAD_ERR("restore: '%s' is in memory paged back empty and its source '%s' is not in %s",
                        w.name.c_str(), w.source.c_str(), cfg_.model.c_str());
                return RAD_E_NOTFOUND;
            }
            PlaneShare sh[RAD_ENC_MAX_PLANES];
            std::string why;
            if (weight_share(w, se ? side_->encoding(*se) : file_->encoding(*e), se ? se->rank : e->rank,
                             se ? se->shape : e->shape, cfg_.tp, r->index, sh, &why) != RAD_OK) {
                RAD_ERR("restore: rank %d: '%s' at --tp %d: %s", r->index, w.name.c_str(), cfg_.tp,
                        why.c_str());
                return RAD_E_SHAPE;
            }
            if (se) {
                /* Staged as load_weights stages it, its worker copying the share out of the
                 * sidecar's mapping, and clipped to this refill's stretches like any staged weight;
                 * delivered after the sweep, which reads only the container. */
                StagedWeight sw;
                sw.prog = &r->program;
                sw.wi = i;
                sw.device = r->device;
                sw.dst = const_cast<uint8_t*>(at);
                sw.dev = !host_only;
                sw.clip = &on;
                total += sw.lay_out_planes(sh, w.n_sel);
                std::vector<PlaneShare> shares(sh, sh + w.n_sel);
                std::vector<int> sel(w.sel, w.sel + w.n_sel);
                std::vector<int64_t> offs(sw.plane_off, sw.plane_off + w.n_sel);
                const std::string name = w.name;
                const RadFile* sf = side_.get();
                sw.fill = [sf, se, shares, sel, offs, name](uint8_t* in) -> int {
                    return fill_from_sidecar(*sf, *se, shares, sel, offs, name, in);
                };
                staged.push_back(std::move(sw));
                ++n_weights;
                continue;
            }
            const size_t run0 = runs.size(), staged0 = staged.size();
            RAD_TRY(plan_container_weight(*file_, *e, r->program, i, sh, r->index, r->device,
                                          const_cast<uint8_t*>(at), !host_only, runs, staged, &total));
            if (staged.size() > staged0) staged.back().clip = &on;
            /* A run stored as is keeps to the clip: its rows, or the parts of them, inside it. */
            std::vector<LoadRun> cut;
            for (size_t k = run0; k < runs.size(); ++k) {
                const LoadRun q = runs[k];
                if (q.stage >= 0) { cut.push_back(q); continue; }
                for (const auto& [a, len] : clip_parts(on, q.dst, q.ny * q.wb)) {
                    int64_t o = a;
                    const int64_t end = a + len;
                    while (o < end) {
                        const int64_t y = o / q.wb, b0 = o % q.wb;
                        if (b0 == 0 && end - o >= q.wb) {
                            /* whole rows */
                            const int64_t ny = std::min<int64_t>((end - o) / q.wb, q.ny - y);
                            cut.push_back(LoadRun{ q.foff + y * q.sp, (ny - 1) * q.sp + q.wb, q.dst + o,
                                                   q.wb, q.sp, ny, q.rank, q.dev, -1 });
                            o += ny * q.wb;
                        } else {
                            const int64_t b1 = std::min<int64_t>(q.wb, b0 + (end - o));
                            cut.push_back(LoadRun{ q.foff + y * q.sp + b0, b1 - b0, q.dst + o, b1 - b0,
                                                   b1 - b0, 1, q.rank, q.dev, -1 });
                            o += b1 - b0;
                        }
                    }
                }
            }
            runs.resize(run0);
            runs.insert(runs.end(), cut.begin(), cut.end());
            ++n_weights;
        }
    }
    std::vector<int> devices;
    for (auto& r : ranks_) devices.push_back(r->device);
    if (host_only) {
        /* This optional batch owns at most 2 GiB of inputs in total (no mapped input arena or
         * per-worker gather scratch), 1 GiB of serialized partial-output scratch, and eight
         * fixed 64 MiB ordinary read windows. Leave the rest of kRefillHost for metadata.
         * Reject before mapping destination chunks; ordinary demand restores retain their path. */
        const int checked = RelayoutPool::check_host_fill(staged, kRefillStaging);
        if (checked < 0) {
            if (checked == RAD_E_FULL)
                device_set_error("host fill: this batch exceeds the bounded reconstruction staging; "
                                 "its remaining chunks stay on the drive for demand restore");
            return checked;
        }
        if (before_writes) RAD_TRY(before_writes());
    }
    RelayoutPool pool(staged);
    const int workers = relayout_worker_count();
    pool.start(workers, kRefillStaging, host_only);
    bool bw_called = host_only || !before_writes;
    auto bw_once = [&]() -> int {
        if (bw_called) return RAD_OK;
        bw_called = true;
        return before_writes();
    };
    int64_t read_bytes = 0;
    int sw_st = sweep_container(file_.get(), runs, devices, &pool, &read_bytes,
                               host_only || !before_writes ? std::function<int()>{} : std::function<int()>(bw_once));
    /* --weight-sidecar: the sidecar's weights after the sweep, as load_weights delivers them. A sweep with
     * no runs never called before_writes, so it is called here before their first write (or after the
     * loop if neither container runs nor sidecar weights were present). */
    for (size_t k = 0; k < staged.size() && sw_st == RAD_OK && !pool.failed(); ++k) {
        if (!staged[k].fill) continue;
        if (!bw_called) {
            if ((sw_st = bw_once()) != RAD_OK) break;
        }
        const int64_t n = staged[k].remaining;
        pool.reserve((int)k);
        pool.arrived((int)k, n);
    }
    if (sw_st == RAD_OK && !pool.failed() && !bw_called) sw_st = bw_once();
    const int pool_st = pool.finish();
    RAD_TRY(sw_st);
    RAD_TRY(pool_st);
    /* The sweep's copies ran on its own streams, which it synchronised; the relayout pool's
     * uploads are flushed by finish(). Nothing of the refill is still in flight. */
    int64_t span_bytes = 0;
    for (const PageSpan& s : spans) span_bytes += s.bytes;
    RAD_INFO("%s: %lld weight(s) (%zu laid out again) refilled %s paged back empty, %s read "
             "from the container in %.2f s", what, (long long)n_weights, staged.size(),
             humanb(span_bytes).c_str(), humanb(read_bytes).c_str(),
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return RAD_OK;
}

int64_t Engine::fill_host(int64_t max_bytes) {
    EngineScope es(owner_, cfg_.served_model_name.c_str());
    int64_t n = 0;
    {
        TpCardPause pause(rank_devices());
        n = dev_page_fill_host(owner_, max_bytes);
    }
    if (n < 0 || n >= max_bytes || !file_) return n;
    std::vector<PageSpan> pend = dev_page_refill_chunks(owner_);
    if (pend.empty()) return n;
    /* The first chunks in address order, up to the batch: the refill writes only inside them
     * (refill_weights clips every write), so a weight running into the next batch's chunks is
     * read for this one's part of it and again for the rest. */
    std::sort(pend.begin(), pend.end(), [](const PageSpan& x, const PageSpan& y) {
        return x.device != y.device ? x.device < y.device : x.p < y.p;
    });
    std::vector<PageSpan> chosen;
    int64_t got = 0;
    for (const PageSpan& c : pend) {
        if (got >= max_bytes - n) break;
        chosen.push_back(c);
        got += c.bytes;
    }

    if (chosen.empty()) return n;
    /* Adjacent chunks as one stretch for the refill. */
    std::vector<PageSpan> spans;
    for (const PageSpan& c : chosen) {
        if (!spans.empty() && spans.back().device == c.device && spans.back().p + spans.back().bytes == c.p)
            spans.back().bytes += c.bytes;
        else
            spans.push_back(c);
    }
    bool mapped = false;
    const int rc = refill_weights(spans, "host fill", [&] {
        TpCardPause pause(rank_devices());
        const int status = dev_page_fill_begin(owner_, chosen);
        mapped = status >= 0;
        return status;
    }, RefillDestination::Host);
    if (mapped) {
        TpCardPause pause(rank_devices());
        dev_page_fill_end(owner_, chosen, rc == RAD_OK);
    }
    return rc < 0 ? rc : n + got;
}


#endif /* !RAD_LOADER_INTERNALS_TEST */

#ifndef RAD_LOADER_INTERNALS_TEST
/* --vision-tower-placement disk. Between images the encoder towers are in the container only.
 * Before an encode this reads them the way the load reads a host-pool unit: rank 0's program and
 * its share of every plane, through the same run planner and relayout workers, into one pinned
 * buffer that every rank reads zero-copy. Called on the step thread while every rank waits
 * between steps, so the publishes below land before any of them issues the encode. */
int Engine::load_towers(std::string* why) {
    if (disk_towers_.empty() || tower_buf_.p) return RAD_OK;
    if (!file_) {
        if (why) *why = "the model was not loaded from a container";
        return RAD_E_STATE;
    }
    if (side_) {
        if (why) *why = "the model's weights come from a sidecar";
        return RAD_E_STATE;
    }
    int64_t want = 0;
    for (const DiskTower& t : disk_towers_) want = std::max(want, t.offset + t.bytes);
    bool reserved = false;
    {
        TpCardPause pause(rank_devices());
        reserved = tower_buf_.reserve(align_up(want, (int64_t)RAD_ALIGN_UNIT));
    }
    if (!reserved) {
        if (why) *why = fmt("%s of pinned host memory could not be locked", humanb(want).c_str());
        return RAD_E_NOMEM;
    }
    const auto t0 = std::chrono::steady_clock::now();
    Rank& r0 = *ranks_[0];
    const Plan& p0 = r0.plan;
    std::vector<LoadRun> runs;
    std::vector<StagedWeight> staged;
    int64_t total = 0;
    auto undo = [&](int rc, const std::string& w) {
        if (why) *why = w;
        TpCardPause pause(rank_devices());
        tower_buf_.reset();
        return rc;
    };
    for (const DiskTower& t : disk_towers_) {
        const MoveUnit& mu = p0.units[(size_t)t.unit[0]];
        uint8_t* base = (uint8_t*)tower_buf_.p + t.offset;
        for (size_t k = 0; k < mu.weights.size(); ++k) {
            const size_t i = (size_t)mu.weights[k];
            const WeightInfo& w = r0.program.weights[i];
            if (w.alias_of > 0) continue;
            const RadFileEntry* e = file_->find(w.source);
            if (!e) return undo(RAD_E_NOTFOUND, fmt("'%s' is not in the container", w.source.c_str()));
            PlaneShare sh[RAD_ENC_MAX_PLANES];
            std::string err;
            if (weight_share(w, file_->encoding(*e), e->rank, e->shape, cfg_.tp, 0, sh, &err) != RAD_OK)
                return undo(RAD_E_SHAPE, fmt("'%s': %s", w.name.c_str(), err.c_str()));
            const int rc = plan_container_weight(*file_, *e, r0.program, i, sh, 0, r0.device,
                                                 base + mu.offset[k], /*dev=*/false, runs, staged, &total);
            if (rc != RAD_OK) return undo(rc, fmt("'%s': %s", w.name.c_str(), rad_strerror(rc)));
        }
    }
    /* The sweep reads through pinned staging windows and copies from them into place, so every
     * byte crosses memory twice and half a GiB of windows is pinned first. A run that lands in
     * host memory, is one dense stretch, and is block-aligned at both ends goes straight from the
     * drive into the buffer instead; the loader's own file tier reads that way (FileTier::read).
     * What does not qualify keeps the sweep. */
    std::vector<LoadRun> direct, windowed;
    const int64_t B = DirectFile::alignment();
    int64_t direct_bytes = 0;
    for (const LoadRun& q : runs) {
        const int64_t bytes = (q.ny - 1) * q.sp + q.wb;
        const bool ok = q.stage < 0 && q.dev == 0 && q.sp == q.wb && bytes == q.ny * q.wb &&
                        q.foff % B == 0 && bytes % B == 0 &&
                        (uintptr_t)q.dst % (uintptr_t)B == 0;
        if (ok) direct_bytes += bytes;
        (ok ? direct : windowed).push_back(q);
    }
    int64_t read_bytes = 0;
    if (!direct.empty()) {
        std::sort(direct.begin(), direct.end(),
                  [](const LoadRun& a, const LoadRun& b) { return a.foff < b.foff; });
        const int nthreads = (int)std::max(1, std::min<int>(4, (int)(std::thread::hardware_concurrency() / 4)));
        /* Contiguous stretches of file per thread, equal in bytes: each reads its range in order. */
        std::vector<int> cut((size_t)nthreads + 1, (int)direct.size());
        {
            int64_t sofar = 0, t = 0;
            cut[0] = 0;
            for (size_t i = 0; i < direct.size(); ++i) {
                sofar += (direct[i].ny - 1) * direct[i].sp + direct[i].wb;
                while (t + 1 < nthreads && sofar >= direct_bytes * (t + 1) / nthreads) cut[++t] = (int)i + 1;
            }
        }
        std::vector<int> rc((size_t)nthreads, RAD_OK);
        std::vector<std::thread> th;
        for (int t = 0; t < nthreads; ++t) {
            if (cut[(size_t)t + 1] <= cut[(size_t)t]) continue;
            th.emplace_back([&, t] {
                DirectFile f;
                int r = f.open(cfg_.model.c_str(), RAD_DIO_READ);
                for (int i = cut[(size_t)t]; r == RAD_OK && i < cut[(size_t)t + 1]; ++i) {
                    const LoadRun& q = direct[(size_t)i];
                    r = f.read_at(q.dst, q.foff, (q.ny - 1) * q.sp + q.wb);
                }
                rc[(size_t)t] = r;
            });
        }
        for (std::thread& x : th) x.join();
        for (int r : rc)
            if (r != RAD_OK) return undo(r, fmt("%s of %s read straight from the container: %s",
                                                humanb(direct_bytes).c_str(), humanb(total).c_str(),
                                                rad_strerror(r)));
        read_bytes += direct_bytes;
    }
    if (!windowed.empty() || !staged.empty()) {
        std::vector<int> devices;
        for (auto& r : ranks_) devices.push_back(r->device);
        RelayoutPool pool(staged);
        const unsigned hw = std::thread::hardware_concurrency();
        const int workers = (int)std::max(2u, std::min(16u, hw > 2 ? hw - 2 : 2u));
        pool.start(workers, 4ll << 30);
        int64_t windowed_bytes = 0;
        int sw_st = RAD_OK;
        {
            TpCardPause pause(rank_devices());
            sw_st = sweep_container(file_.get(), windowed, devices, &pool, &windowed_bytes);
        }
        const int pool_st = pool.finish();
        read_bytes += windowed_bytes;
        if (sw_st != RAD_OK || pool_st != RAD_OK) {
            const int rc = sw_st != RAD_OK ? sw_st : pool_st;
            return undo(rc, fmt("%s of %s read: %s", humanb(read_bytes).c_str(),
                                humanb(total).c_str(), rad_strerror(rc)));
        }
    }
    /* The bytes are in place: every rank's tower weights resolve to the buffer from now.. */
    const void* dev = rad_dev_device_ptr(tower_buf_.p);
    if (!dev) dev = tower_buf_.p;
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        Rank& r = *ranks_[ri];
        for (const DiskTower& t : disk_towers_) {
            const int32_t u = t.unit[ri];
            r.mover.set_tower_address(u, (const uint8_t*)tower_buf_.p + t.offset,
                                      (const uint8_t*)dev + t.offset);
            const MoveUnit& mu = r.plan.units[(size_t)u];
            for (size_t k = 0; k < mu.weights.size(); ++k) {
                void* p = (void*)((uint8_t*)dev + t.offset + mu.offset[k]);
                const rad_weight w = mu.weights[k];
                if ((size_t)w < r.program.weights.size()) r.program.weights[(size_t)w].ptr = p;
                r.ctx.set_weight_data(w, p);
            }
        }
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    RAD_INFO("--vision-tower-placement disk: read the encoder towers, %s of planes in %.2f s "
             "(%.1f GB/s; %s straight from the container, the rest through staging windows), %s "
             "pinned for the encode", humanb(read_bytes).c_str(), s,
             s > 0 ? (double)read_bytes / 1e9 / s : 0.0, humanb(direct_bytes).c_str(),
             humanb(tower_buf_.bytes).c_str());
    return RAD_OK;
}

int64_t Engine::tower_hold_ms() {
    static const int64_t ms = [] {
        const char* v = std::getenv("RADIANCE_TOWER_DISK_HOLD_MS");
        return v && *v ? std::atoll(v) : 30000;
    }();
    return ms;
}

bool Engine::tower_hold_expired() const {
    return tower_buf_.p &&
           std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - tower_last_use_).count() >= (double)tower_hold_ms();
}

void Engine::tower_idle_tick() {
    if (!tower_buf_.p) return;
    if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tower_last_use_).count()
        < (double)tower_hold_ms())
        return;
    release_towers();
}

/* The encode is over on every rank (the caller's streams are drained; this syncs them again
 * before the address goes): the towers return to the container. Nothing is written back; an
 * encoder tower is read-only. */
void Engine::release_towers() {
    if (!tower_buf_.p) return;
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        Rank& r = *ranks_[ri];
        rad_stream_sync(r.ctx.stream());
        for (const DiskTower& t : disk_towers_) {
            const int32_t u = t.unit[ri];
            r.mover.set_tower_address(u, nullptr, nullptr);
            const MoveUnit& mu = r.plan.units[(size_t)u];
            for (rad_weight w : mu.weights) {
                if ((size_t)w < r.program.weights.size()) r.program.weights[(size_t)w].ptr = nullptr;
                r.ctx.set_weight_data(w, nullptr);
            }
        }
    }
    {
        TpCardPause pause(rank_devices());
        tower_buf_.reset();
    }
    RAD_INFO("--vision-tower-placement disk: the encoder towers released");
}

#endif /* !RAD_LOADER_INTERNALS_TEST */

}  /* namespace rad */
