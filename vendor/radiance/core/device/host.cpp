/* host.cpp -- the host device backend.
 *
 * A primary development target, not a fallback: without ROCm the whole engine (builder, planner,
 * mover, scheduler, KV manager, tokeniser, sampler host reference, server) runs and is tested
 * through these calls (docs/IMPLEMENTATION.md). It is also where RAD_DOMAIN_HOST kernels run when
 * the planner puts a layer on the CPU (spec §5.1).
 *
 * The streams are real: each is an in-order queue with its own worker thread, and an event is a
 * sequence number the stream reaches. Inline "async" calls would let ordering bugs (a missing
 * rad_event_wait, a buffer reused before a copy landed) pass here and corrupt a real device.
 *
 * No allocation on the step path: the queue is a fixed-capacity ring of POD tasks, not
 * std::function, which would heap-allocate inside rad_memcpy_async.
 */
#include "device.h"
#include "cvt.h"
#include "../rad_internal.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

namespace rad {
namespace {

using Clock = std::chrono::steady_clock;

/* Every allocation kind is page-aligned host memory. 4096 is RAD_ALIGN_UNIT and the O_DIRECT
 * buffer alignment (directio.cpp), so pools here are file-tier targets without a bounce. */
constexpr int64_t kAlign = 4096;

/* Per-stream queue depth: enough that a layer's mover transfers plus compute issues never hit
 * backpressure, small enough for a ring of a few tens of KiB. Enqueue onto a full ring blocks, as
 * on a saturated hardware queue. */
constexpr size_t kQueueDepth = 1024;

/* libr4d all-reduce supports at most 8 ranks (spec §9), so more fake devices are useless. */
constexpr int kMaxFakeDevices = 8;

/* ------------------------------------------------------------------ events */

/* An event is two sequence numbers: `recorded` advances on the host at rad_event_record,
 * `completed` on the stream worker when it reaches that record. Complete when completed has caught
 * up, so re-recording makes it pending again, as in HIP.
 *
 * `refs` counts the handle plus every queued task naming the event. HIP allows destroying an event
 * whose record or wait is still queued; freeing it at destroy would leave the worker locking a
 * freed mutex and wedge the stream. */
struct HostEvent {
    std::mutex              m;
    std::condition_variable cv;
    uint64_t                recorded  = 0;
    uint64_t                completed = 0;
    Clock::time_point       stamp{};        /* when the worker reached the most recent record */
    std::atomic<int>        refs{1};
    bool                    host = false;   /* RAD_EVENT_HOST_WAIT */
};

void event_retain(HostEvent* e) { e->refs.fetch_add(1, std::memory_order_relaxed); }

/* The last reference, handle or task, frees it. */
void event_release(HostEvent* e) {
    if (e->refs.fetch_sub(1, std::memory_order_acq_rel) == 1) delete e;
}

/* ------------------------------------------------------------------ tasks */

struct Task {
    enum Kind : uint8_t { Copy, Copy2D, Cvt2D, Ranges, Memset, Record, Wait, Stop };
    Kind        kind = Stop;
    void*       dst  = nullptr;
    const void* src  = nullptr;
    int64_t     a = 0, b = 0, c = 0, d = 0;
    const void* aux = nullptr;
    HostEvent*  ev  = nullptr;
    uint64_t    seq = 0;
};

/* ------------------------------------------------------------------ streams */

struct HostStream {
    std::mutex              m;
    std::condition_variable cv_work;   /* worker waits on this for a task or a stop */
    std::condition_variable cv_room;   /* producers wait on this when the ring is full */
    std::condition_variable cv_done;   /* rad_stream_sync waits on this */

    std::vector<Task> ring;
    size_t            head = 0;        /* next slot to pop  */
    size_t            tail = 0;        /* next slot to push */
    size_t            count = 0;

    uint64_t submitted = 0;            /* tasks ever pushed */
    uint64_t retired   = 0;            /* tasks ever finished executing */
    int      sync_waiters = 0;         /* h_stream_sync calls inside cv_done.wait */
    int      room_waiters = 0;         /* stream_push calls inside cv_room.wait */
    int      gates     = 0;            /* closed gates (rad_stream_gate) queued on this stream */

    std::thread worker;
};

void stream_run(HostStream* s);

/* Push one task, blocking while the ring is full. Fails only behind a closed gate: the ring cannot
 * drain until the host opens it, and the host is the caller. Destroy queues its stop behind
 * submitted work, so there is no closing state.
 *
 * For Task::Record, e->recorded is incremented under s->m after ring space is secured so a
 * rejected push cannot leave the event permanently pending. For gates, s->gates is incremented
 * under the same s->m lock so a concurrent h_stream_sync cannot capture a gated task with gates==0. */
int stream_push(HostStream* s, Task t, bool is_gate = false) {
    std::unique_lock<std::mutex> lk(s->m);
    if (s->count >= s->ring.size() && s->gates > 0) {
        device_set_error("a submission onto a full stream behind a closed gate: open the gate "
                         "(rad_gate_open) first");
        return RAD_E_STATE;
    }
    ++s->room_waiters;
    s->cv_room.wait(lk, [s] { return s->count < s->ring.size(); });
    --s->room_waiters;
    if (t.kind == Task::Record) {
        std::lock_guard<std::mutex> elk(t.ev->m);
        t.seq = ++t.ev->recorded;
    }
    /* The worker can only be asleep on cv_work when the ring was empty, so only that push pays
     * the futex wake; its wait re-tests the predicate under the lock, so a wake it did not need
     * (it was already running) is the only kind this can lose. */
    const bool was_empty = s->count == 0;
    s->ring[s->tail] = t;
    s->tail = (s->tail + 1) % s->ring.size();
    ++s->count;
    ++s->submitted;
    if (is_gate) ++s->gates;
    lk.unlock();
    if (was_empty) s->cv_work.notify_one();
    return RAD_OK;
}

/* Pop the head task, with the stream lock held. Notifies are the caller's, after the unlock:
 * cv_room is only worth a wake while a producer is asleep on it (room_waiters). Every pop
 * wakes one while any is: a pop that only wakes on leaving a full ring loses the second of two
 * producers behind it, when the next pop comes before the first one has pushed. */
Task stream_pop_locked(HostStream* s, bool* wake_room) {
    *wake_room = s->room_waiters > 0;
    Task t = s->ring[s->head];
    s->head = (s->head + 1) % s->ring.size();
    --s->count;
    return t;
}

/* rad_memcpy_2d_cvt_async's rows, element by element through cvt.h, as the card's kernel converts
 * them. The pair was checked when the task was queued. */
void cvt_rows(const Task& t) {
    const int dt = (int)(t.seq >> 32), st = (int)(t.seq & 0xffffffffu);
    for (int64_t r = 0; r < t.d; ++r) {
        uint8_t* d = (uint8_t*)t.dst + r * t.a;
        const uint8_t* s = (const uint8_t*)t.src + r * t.b;
        if (st == RAD_F32) {
            const float* x = (const float*)s;
            uint16_t* y = (uint16_t*)d;
            for (int64_t i = 0; i < t.c; ++i)
                y[i] = dt == RAD_BF16 ? rad_cvt::f32_to_bf16(x[i]) : rad_cvt::f32_to_f16_sat(x[i]);
        } else {
            const uint16_t* x = (const uint16_t*)s;
            float* y = (float*)d;
            for (int64_t i = 0; i < t.c; ++i)
                y[i] = st == RAD_BF16 ? rad_cvt::bf16_to_f32(x[i]) : rad_cvt::f16_to_f32(x[i]);
        }
    }
}

void stream_run(HostStream* s) {
    Task t;
    bool have = false;   /* t holds a task popped under the previous task's retire lock */
    for (;;) {
        if (!have) {
            bool wake_room = false;
            {
                std::unique_lock<std::mutex> lk(s->m);
                s->cv_work.wait(lk, [s] { return s->count > 0; });
                t = stream_pop_locked(s, &wake_room);
            }
            if (wake_room) s->cv_room.notify_one();
        }
        have = false;

        bool done = false;
        switch (t.kind) {
            case Task::Copy:
                std::memcpy(t.dst, t.src, (size_t)t.a);
                break;

            case Task::Copy2D:
                /* a = dpitch, b = spitch, c = width bytes, d = height rows. */
                for (int64_t r = 0; r < t.d; ++r)
                    std::memcpy((uint8_t*)t.dst + r * t.a, (const uint8_t*)t.src + r * t.b,
                                (size_t)t.c);
                break;

            case Task::Cvt2D:
                /* a = dpitch, b = spitch, c = elements a row, d = rows; seq = the dtype pair. */
                cvt_rows(t);
                break;

            case Task::Ranges: {
                /* a = prefix bytes, b = range count; the list is read now, as the device's is. */
                std::memcpy(t.dst, t.src, (size_t)t.a);
                const RadCopyRange* r = (const RadCopyRange*)t.aux;
                for (int64_t i = 0; i < t.b; ++i)
                    std::memcpy((uint8_t*)t.dst + r[i].dst, (const uint8_t*)t.src + r[i].src,
                                (size_t)r[i].bytes);
                break;
            }

            case Task::Memset:
                std::memset(t.dst, (int)t.a, (size_t)t.b);
                break;

            case Task::Record: {
                std::lock_guard<std::mutex> lk(t.ev->m);
                if (t.seq > t.ev->completed) {
                    t.ev->completed = t.seq;
                    t.ev->stamp     = Clock::now();
                }
                t.ev->cv.notify_all();
                break;
            }

            case Task::Wait: {
                /* The stream blocks, not a host thread (spec §5.4). Waiting on an event recorded
                 * later on this same stream wedges it, as it would a hardware queue. */
                std::unique_lock<std::mutex> lk(t.ev->m);
                t.ev->cv.wait(lk, [&t] { return t.ev->completed >= t.seq; });
                break;
            }

            case Task::Stop:
                done = true;
                break;
        }
        /* After the event lock is released: this may be the last reference. */
        if (t.ev) event_release(t.ev);

        /* Retire this task and take the next under the same lock, so a busy stream pays one lock
         * a task instead of two. cv_done is only worth a futex wake when a sync is actually
         * asleep on it (sync_waiters, under this lock; the wait's predicate is re-tested under
         * the lock too, so no retire can be missed). */
        bool notify_done = false, wake_room = false;
        {
            std::lock_guard<std::mutex> lk(s->m);
            ++s->retired;
            notify_done = s->sync_waiters > 0;
            if (!done && s->count > 0) {
                t = stream_pop_locked(s, &wake_room);
                have = true;
            }
        }
        if (notify_done) s->cv_done.notify_all();
        if (wake_room) s->cv_room.notify_one();
        if (done) return;
    }
}

/* ------------------------------------------------------------------ allocation bookkeeping */

struct AllocRec {
    int64_t bytes = 0;
    int     kind  = 0;
    int     device = 0;
};

std::mutex&                               alloc_mutex() { static std::mutex m; return m; }
std::unordered_map<void*, AllocRec>&      alloc_table() {
    static std::unordered_map<void*, AllocRec> t;
    return t;
}

/* Per-device VRAM accounting, so vram_free moves and the planner's fit checks are exercised
 * (spec §5.3). */
std::atomic<int64_t> g_used[kMaxFakeDevices];

/* A mutex-guarded map is fine: allocation happens at load and pool construction, never inside
 * rad_arch_step. */
void alloc_note(void* p, int64_t bytes, int kind, int device) {
    std::lock_guard<std::mutex> lk(alloc_mutex());
    alloc_table()[p] = AllocRec{bytes, kind, device};
}

/* The record of allocation `p`, removed from the table when `take`. */
bool alloc_find(void* p, AllocRec* out, bool take = false) {
    std::lock_guard<std::mutex> lk(alloc_mutex());
    auto it = alloc_table().find(p);
    if (it == alloc_table().end()) return false;
    *out = it->second;
    if (take) alloc_table().erase(it);
    return true;
}

/* ------------------------------------------------------------------ devices */

int64_t env_i64(const char* key, int64_t dflt) {
    const char* v = std::getenv(key);
    if (!v || !*v) return dflt;
    char* end = nullptr;
    long long n = std::strtoll(v, &end, 10);
    if (end == v || n < 0) {
        RAD_WARN("%s=\"%s\" is not a non-negative integer; using %lld", key, v, (long long)dflt);
        return dflt;
    }
    return (int64_t)n;
}

int host_count() {
    /* Memoised so the count cannot change under a rank thread. RADIANCE_HOST_DEVICES fakes
     * several devices in one address space for testing tensor parallel without cards (spec §9). */
    static int n = [] {
        int64_t v = env_i64("RADIANCE_HOST_DEVICES", 1);
        if (v < 1) v = 1;
        if (v > kMaxFakeDevices) {
            RAD_WARN("RADIANCE_HOST_DEVICES=%lld clamped to %d", (long long)v, kMaxFakeDevices);
            v = kMaxFakeDevices;
        }
        if (v > 1) RAD_INFO("device: host backend presenting %lld fake devices", (long long)v);
        return (int)v;
    }();
    return n;
}

/* Per-thread, matching hipSetDevice: one thread per rank, one device per rank (spec §1). */
thread_local int t_device = 0;

int64_t physical_ram() {
    long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    if (pages <= 0 || page <= 0) return 8ll << 30;
    return (int64_t)pages * (int64_t)page;
}

/* The fake per-device VRAM budget. Read on every call so a test can change it. Default: half of
 * physical RAM, split across the fake devices so their sum is loadable. */
int64_t host_vram_bytes() {
    int64_t mib = env_i64("RADIANCE_HOST_VRAM_MIB", 0);
    if (mib > 0) return mib << 20;
    return (physical_ram() / 2) / host_count();
}

const char* cpu_model() {
    static std::string s = [] {
        std::string out = "host cpu";
        FILE* f = std::fopen("/proc/cpuinfo", "r");
        if (!f) return out;
        char line[512];
        while (std::fgets(line, sizeof line, f)) {
            if (std::strncmp(line, "model name", 10) != 0) continue;
            const char* c = std::strchr(line, ':');
            if (!c) break;
            ++c;
            while (*c == ' ' || *c == '\t') ++c;
            out.assign(c);
            while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) out.pop_back();
            break;
        }
        std::fclose(f);
        return out;
    }();
    return s.c_str();
}

/* ------------------------------------------------------------------ the fourteen calls */

int h_count(void) { return host_count(); }

int h_set(int device) {
    if (device < 0 || device >= host_count()) {
        device_set_error("rad_dev_set(%d): host backend has %d device(s)", device, host_count());
        return RAD_E_INVAL;
    }
    t_device = device;
    return RAD_OK;
}

int h_props(int device, RadDeviceProps* out) {
    if (!out) return RAD_E_INVAL;
    if (device < 0 || device >= host_count()) {
        device_set_error("rad_dev_props(%d): host backend has %d device(s)", device, host_count());
        return RAD_E_INVAL;
    }
    std::memset(out, 0, sizeof *out);
    snprintf(out->name, sizeof out->name, "%s", cpu_model());
    snprintf(out->arch, sizeof out->arch, "host");
    out->device_id = device;

    /* Hardware threads split across fake devices, like the budget. */
    unsigned hw = std::thread::hardware_concurrency();
    out->n_cu = (int)((hw ? hw : 1u) / (unsigned)host_count());
    if (out->n_cu < 1) out->n_cu = 1;

    /* A host lane is one element wide. */
    out->warp_size = 1;

    out->vram_bytes = host_vram_bytes();
    int64_t used = g_used[device].load(std::memory_order_relaxed);
    out->vram_free = out->vram_bytes > used ? out->vram_bytes - used : 0;

    /* A CPU has no LDS. Nonzero because budget arithmetic divides by it; a conventional
     * per-workgroup figure, not a limit host kernels should honour. */
    out->lds_bytes = 64 * 1024;

    /* All fake devices share one address space. */
    out->supports_p2p = 1;
    out->is_host_backend = 1;
    return RAD_OK;
}

int h_enable_peer(int self, int peer) {
    if (self < 0 || self >= host_count() || peer < 0 || peer >= host_count()) {
        device_set_error("rad_dev_enable_peer(%d, %d): host backend has %d device(s)",
                         self, peer, host_count());
        return RAD_E_INVAL;
    }
    return RAD_OK;   /* one address space; nothing to enable */
}

/* Every allocation here is host memory, and large ones are written whole soon after: on a host
 * whose transparent huge pages are madvise-only (Ubuntu's default) each 4 KiB page is a fault of
 * its own, ~2.5 us on a Threadripper 3960X, and device_test's paging cases spent 26 s of system
 * time in 10.4M of them. Asking for huge pages over the 2 MiB-aligned interior makes that one
 * fault per 2 MiB. Advice only: refused or ignored, nothing changes but the speed. */
inline void advise_huge(void* addr, int64_t bytes) {
#ifdef MADV_HUGEPAGE
    constexpr uintptr_t kHuge = (uintptr_t)2 << 20;
    const uintptr_t lo = ((uintptr_t)addr + kHuge - 1) & ~(kHuge - 1);
    const uintptr_t hi = ((uintptr_t)addr + (uintptr_t)bytes) & ~(kHuge - 1);
    if (hi > lo) (void)::madvise((void*)lo, (size_t)(hi - lo), MADV_HUGEPAGE);
#else
    (void)addr; (void)bytes;
#endif
}


void* h_alloc(int64_t bytes, int kind) {
    if (bytes <= 0) {
        device_set_error("rad_dev_alloc(%lld): size must be positive", (long long)bytes);
        return nullptr;
    }
    if (kind < RAD_MEM_DEVICE || kind > RAD_MEM_HOST_MAPPED) {
        device_set_error("rad_dev_alloc: unknown memory kind %d", kind);
        return nullptr;
    }
    void* p = nullptr;
    /* All kinds are the same memory here, but the kind is recorded so mismatched frees are
     * caught. The size is rounded up to whole pages so DirectFile can read an aligned superset
     * into it without overrunning. */
    if (posix_memalign(&p, (size_t)kAlign, (size_t)align_up(bytes, kAlign)) != 0 || !p) {
        device_set_error("rad_dev_alloc(%lld, kind=%d): out of host memory",
                         (long long)bytes, kind);
        return nullptr;
    }
    advise_huge(p, bytes);
    int dev = t_device;
    alloc_note(p, bytes, kind, dev);
    if (kind == RAD_MEM_DEVICE) g_used[dev].fetch_add(bytes, std::memory_order_relaxed);
    return p;
}

void h_free(void* p, int kind) {
    if (!p) return;
    AllocRec r;
    if (!alloc_find(p, &r, /*take=*/true)) {
        /* Not ours: freeing it would corrupt the heap, so refuse and warn. */
        RAD_WARN("rad_dev_free(%p, kind=%d): pointer was not allocated by the device layer",
                 p, kind);
        return;
    }
    if (r.kind != kind)
        RAD_WARN("rad_dev_free(%p): freed as kind %d, allocated as kind %d", p, kind, r.kind);
    if (r.kind == RAD_MEM_DEVICE) g_used[r.device].fetch_sub(r.bytes, std::memory_order_relaxed);
    std::free(p);
}

/* Host and device views are the same pointer (spec §5.1 zero-copy is trivial here). Null for a
 * pointer the device layer did not allocate. */
void* h_host_ptr(void* p) {
    if (!p) return nullptr;
    AllocRec r;
    return alloc_find(p, &r) ? p : nullptr;
}
void* h_device_ptr(void* p) { return h_host_ptr(p); }

int h_stream_create(RadStream* out, int high_priority) {
    if (!out) return RAD_E_INVAL;
    /* Priority is ignored: raising a thread's scheduling class needs privileges and buys nothing
     * on a one-thread queue. */
    (void)high_priority;
    auto* s = new (std::nothrow) HostStream();
    if (!s) { device_set_error("rad_stream_create: out of memory"); return RAD_E_NOMEM; }
    s->ring.resize(kQueueDepth);
    s->worker = std::thread(stream_run, s);
    *out = (RadStream)s;
    return RAD_OK;
}

void h_stream_destroy(RadStream st) {
    if (!st) return;
    auto* s = (HostStream*)st;
    Task t;
    t.kind = Task::Stop;
    /* Queued behind submitted work, so destroy drains rather than discards. */
    stream_push(s, t);
    if (s->worker.joinable()) s->worker.join();
    delete s;
}

int h_stream_sync(RadStream st) {
    if (!st) {
        device_set_error("rad_stream_sync: null stream");
        return RAD_E_INVAL;
    }
    auto* s = (HostStream*)st;
    std::unique_lock<std::mutex> lk(s->m);
    if (s->gates > 0) {
        device_set_error("rad_stream_sync: the stream waits at a closed gate, which only "
                         "rad_gate_open releases");
        return RAD_E_STATE;
    }
    /* Waits only for work submitted before this call, as hipStreamSynchronize does; the
     * scheduler relies on sync returning while another thread keeps pushing. */
    const uint64_t target = s->submitted;
    ++s->sync_waiters;
    s->cv_done.wait(lk, [s, target] { return s->retired >= target; });
    --s->sync_waiters;
    return RAD_OK;
}

/* RAD_EVENT_LOCAL is meaningless here; RAD_EVENT_HOST_WAIT is kept so event_sync refuses events
 * created without it, as on a card. */
int h_event_create(RadEvent* out, unsigned flags) {
    if (!out) return RAD_E_INVAL;
    auto* e = new (std::nothrow) HostEvent();
    if (!e) { device_set_error("rad_event_create: out of memory"); return RAD_E_NOMEM; }
    e->host = (flags & RAD_EVENT_HOST_WAIT) != 0;
    *out = (RadEvent)e;
    return RAD_OK;
}

/* Drops the handle; queued tasks keep the event alive (see HostEvent). */
void h_event_destroy(RadEvent ev) { if (ev) event_release((HostEvent*)ev); }

int h_event_record(RadEvent ev, RadStream st) {
    if (!ev || !st) {
        device_set_error("rad_event_record: null %s", ev ? "stream" : "event");
        return RAD_E_INVAL;
    }
    auto* e = (HostEvent*)ev;
    Task t;
    t.kind = Task::Record;
    t.ev   = e;
    event_retain(e);
    const int rc = stream_push((HostStream*)st, t);
    if (rc < 0) event_release(e);
    return rc;
}

int h_event_wait(RadStream st, RadEvent ev) {
    if (!ev || !st) {
        device_set_error("rad_event_wait: null %s", ev ? "stream" : "event");
        return RAD_E_INVAL;
    }
    auto* e = (HostEvent*)ev;
    uint64_t target;
    {
        std::lock_guard<std::mutex> lk(e->m);
        target = e->recorded;
    }
    /* Waiting on a never-recorded event is a no-op, matching hipStreamWaitEvent; the mover relies
     * on it. */
    if (target == 0) return RAD_OK;
    Task t;
    t.kind = Task::Wait;
    t.ev   = e;
    t.seq  = target;
    event_retain(e);
    const int rc = stream_push((HostStream*)st, t);
    if (rc < 0) event_release(e);
    return rc;
}

int h_event_query(RadEvent ev) {
    if (!ev) return RAD_E_INVAL;
    auto* e = (HostEvent*)ev;
    std::lock_guard<std::mutex> lk(e->m);
    return e->completed >= e->recorded ? 1 : 0;
}

/* Host kernels read host memory directly, so there is nothing to make visible. */
void h_host_wrote(void) {}

int h_event_sync(RadEvent ev) {
    if (!ev) return RAD_E_INVAL;
    auto* e = (HostEvent*)ev;
    if (!e->host) {
        device_set_error("rad_event_sync: the event was made without RAD_EVENT_HOST_WAIT");
        return RAD_E_INVAL;
    }
    std::unique_lock<std::mutex> lk(e->m);
    const uint64_t target = e->recorded;
    e->cv.wait(lk, [e, target] { return e->completed >= target; });
    return RAD_OK;
}

int h_event_elapsed_ms(RadEvent a, RadEvent b, float* out) {
    if (!a || !b || !out) return RAD_E_INVAL;
    /* An event's stamp, if it was recorded and has completed. */
    auto stamp = [](RadEvent ev, Clock::time_point* t) {
        auto* e = (HostEvent*)ev;
        std::lock_guard<std::mutex> lk(e->m);
        if (e->recorded == 0 || e->completed < e->recorded) return false;
        *t = e->stamp;
        return true;
    };
    Clock::time_point ta, tb;
    if (!stamp(a, &ta) || !stamp(b, &tb)) return RAD_E_STATE;
    *out = std::chrono::duration<float, std::milli>(tb - ta).count();
    return RAD_OK;
}

/* A null stream is refused on both backends. HIP's stream 0 implicitly synchronises with every
 * blocking stream, which spec §5.4 forbids for transfers; accepting it here would hide such a
 * caller until it ran on a card. */
int check_stream(RadStream s, const char* who) {
    if (s) return RAD_OK;
    device_set_error("%s: null stream -- radiance does not use the default stream, "
                     "create one with rad_stream_create", who);
    return RAD_E_INVAL;
}

int h_memcpy_async(void* dst, const void* src, int64_t bytes, RadStream st) {
    RAD_TRY(check_stream(st, "rad_memcpy_async"));
    if (bytes == 0) return RAD_OK;
    if (!dst || !src || bytes < 0) {
        device_set_error("rad_memcpy_async(%p <- %p, %lld): invalid argument",
                         dst, src, (long long)bytes);
        return RAD_E_INVAL;
    }
    Task t;
    t.kind = Task::Copy;
    t.dst = dst;
    t.src = src;
    t.a = bytes;
    return stream_push((HostStream*)st, t);
}

int h_memcpy_2d_async(void* dst, int64_t dpitch, const void* src, int64_t spitch,
                      int64_t width, int64_t height, RadStream st) {
    RAD_TRY(check_stream(st, "rad_memcpy_2d_async"));
    if (width == 0 || height == 0) return RAD_OK;
    if (!dst || !src || width < 0 || height < 0 || dpitch < width || spitch < width) {
        device_set_error("rad_memcpy_2d_async: w=%lld h=%lld dpitch=%lld spitch=%lld "
                         "-- a pitch shorter than the row is a caller bug",
                         (long long)width, (long long)height,
                         (long long)dpitch, (long long)spitch);
        return RAD_E_INVAL;
    }
    Task t;
    t.kind = Task::Copy2D;
    t.dst = dst;
    t.src = src;
    t.a = dpitch;
    t.b = spitch;
    t.c = width;
    t.d = height;
    return stream_push((HostStream*)st, t);
}

int h_memcpy_2d_cvt_async(void* dst, int64_t dpitch, int dst_dtype, const void* src,
                          int64_t spitch, int src_dtype, int64_t n, int64_t height, RadStream st) {
    RAD_TRY(check_stream(st, "rad_memcpy_2d_cvt_async"));
    if (!rad_cvt::pair_ok(dst_dtype, src_dtype)) {
        device_set_error("rad_memcpy_2d_cvt_async: no conversion from dtype %d to %d (f32 to "
                         "bf16 or f16 and back)", src_dtype, dst_dtype);
        return RAD_E_UNSUPPORTED;
    }
    if (n == 0 || height == 0) return RAD_OK;
    const int64_t dw = rad_dtype_bytes((uint32_t)dst_dtype, n);
    const int64_t sw = rad_dtype_bytes((uint32_t)src_dtype, n);
    const int64_t de = rad_dtype_bytes((uint32_t)dst_dtype, 1);
    const int64_t se = rad_dtype_bytes((uint32_t)src_dtype, 1);
    if (!dst || !src || n < 0 || height < 0 || dpitch < dw || spitch < sw ||
        ((uint64_t)(uintptr_t)dst | (uint64_t)dpitch) % (uint64_t)de ||
        ((uint64_t)(uintptr_t)src | (uint64_t)spitch) % (uint64_t)se) {
        device_set_error("rad_memcpy_2d_cvt_async(%p <- %p): n=%lld h=%lld dpitch=%lld "
                         "spitch=%lld -- each side's base and pitch on its element, and no pitch "
                         "shorter than its row", dst, src, (long long)n, (long long)height,
                         (long long)dpitch, (long long)spitch);
        return RAD_E_INVAL;
    }
    Task t;
    t.kind = Task::Cvt2D;
    t.dst = dst;
    t.src = src;
    t.a = dpitch;
    t.b = spitch;
    t.c = n;
    t.d = height;
    t.seq = (uint64_t)(uint32_t)dst_dtype << 32 | (uint32_t)src_dtype;
    return stream_push((HostStream*)st, t);
}

int h_memcpy_ranges_async(void* dst, const void* src, int64_t prefix, const RadCopyRange* ranges,
                          int n, RadStream st) {
    RAD_TRY(check_stream(st, "rad_memcpy_ranges_async"));
    /* The card's copy kernel moves 16-byte pieces (aql.cpp, a_memcpy_ranges_async), so the same
     * calls are refused here: a caller passing the host suite must run on a card. Whether the
     * memory is pinned cannot be told on this backend. */
    if (!dst || !src || prefix < 0 || (prefix & 15) || n < 0 || (n > 0 && !ranges)) {
        device_set_error("rad_memcpy_ranges_async(%p <- %p, prefix %lld (a multiple of 16), %d "
                         "ranges): invalid argument", dst, src, (long long)prefix, n);
        return RAD_E_INVAL;
    }
    if (prefix == 0 && n == 0) return RAD_OK;
    if (((uintptr_t)dst | (uintptr_t)src) & 15) {
        device_set_error("rad_memcpy_ranges_async(%p <- %p): both bases must be 16-byte aligned",
                         dst, src);
        return RAD_E_UNSUPPORTED;
    }
    Task t;
    t.kind = Task::Ranges;
    t.dst = dst;
    t.src = src;
    t.a = prefix;
    t.b = n;
    t.aux = ranges;
    return stream_push((HostStream*)st, t);
}

/* One copy task per segment, in list order. The list is read at the call, as on the device. */
int h_memcpy_list_async(const RadCopySeg* segs, int n, unsigned, RadStream st) {
    RAD_TRY(check_stream(st, "rad_memcpy_list_async"));
    if (n < 0 || (n > 0 && !segs)) {
        device_set_error("rad_memcpy_list_async: %d segments at %p", n, (const void*)segs);
        return RAD_E_INVAL;
    }
    for (int i = 0; i < n; ++i) RAD_TRY(h_memcpy_async(segs[i].dst, segs[i].src, segs[i].bytes, st));
    return RAD_OK;
}

int h_memset_async(void* dst, int value, int64_t bytes, RadStream st) {
    RAD_TRY(check_stream(st, "rad_memset_async"));
    if (bytes == 0) return RAD_OK;
    if (!dst || bytes < 0) {
        device_set_error("rad_memset_async(%p, %lld): invalid argument", dst, (long long)bytes);
        return RAD_E_INVAL;
    }
    Task t;
    t.kind = Task::Memset;
    t.dst = dst;
    t.a = value & 0xff;
    t.b = bytes;
    return stream_push((HostStream*)st, t);
}

/* ------------------------------------------------------------------ gates */
/* A gate is a wait task on an event whose one record only the host completes: recorded is 1 from
 * the start and rad_gate_open sets completed. The task holds a reference, so the event outlives
 * the handle until the worker has passed it. */
struct HostGate {
    HostEvent*  e = nullptr;
    HostStream* s = nullptr;
};

int h_stream_gate(RadStream st, void** out) {
    RAD_TRY(check_stream(st, "rad_stream_gate"));
    if (!out) return RAD_E_INVAL;
    auto* s = (HostStream*)st;
    auto* e = new (std::nothrow) HostEvent();
    auto* g = new (std::nothrow) HostGate();
    if (!e || !g) {
        delete e;
        delete g;
        device_set_error("rad_stream_gate: out of memory");
        return RAD_E_NOMEM;
    }
    e->recorded = 1;
    Task t;
    t.kind = Task::Wait;
    t.ev   = e;
    t.seq  = 1;
    event_retain(e);
    const int rc = stream_push(s, t, /*is_gate=*/true);
    if (rc < 0) {
        event_release(e);
        event_release(e);
        delete g;
        return rc;
    }
    g->e = e;
    g->s = s;
    *out = g;
    return RAD_OK;
}

int h_gate_open(void* p) {
    auto* g = (HostGate*)p;
    if (!g || !g->e) return RAD_E_INVAL;
    {
        std::lock_guard<std::mutex> lk(g->e->m);
        g->e->completed = 1;
    }
    g->e->cv.notify_all();
    {
        std::lock_guard<std::mutex> lk(g->s->m);
        --g->s->gates;
    }
    event_release(g->e);
    delete g;
    return RAD_OK;
}

int64_t h_gate_room(RadStream st) {
    if (!st) return 0;
    auto* s = (HostStream*)st;
    std::lock_guard<std::mutex> lk(s->m);
    return (int64_t)(s->ring.size() - s->count);
}

/* ------------------------------------------------------------------ elastic memory */
/* Elastic memory via mmap, the same mechanism as the card's VMM: PROT_NONE reserves address space
 * without pages, MAP_FIXED read/write backs a granule, and PROT_NONE over it returns the pages.
 * Decommitted ranges come back zeroed and addresses never move, as on the HIP path.
 *
 * The granule is the pool alignment (the card's 2 MiB), not the 4 KiB page, so pool sizing that
 * passes here does not strand memory on a card. */
constexpr int64_t kVmemGranule = RAD_ALIGN_POOL;

int64_t h_vmem_granularity(void) { return kVmemGranule; }

/* Each reservation's card, recorded at reserve: the thread that later commits into a pool, or
 * releases it at teardown, may have selected another card, and the pages count against the card
 * the range was reserved for (as the AQL backend's VRes does). Keyed by base. */
struct VRange { char* end; int device; };
std::mutex                   g_vres_mu;
std::map<const char*, VRange> g_vres;

int vmem_device_of(const void* addr) {
    std::lock_guard<std::mutex> lk(g_vres_mu);
    auto it = g_vres.upper_bound((const char*)addr);
    if (it == g_vres.begin()) return t_device;
    --it;
    return (const char*)addr < it->second.end ? it->second.device : t_device;
}

void* h_vmem_reserve(int64_t bytes, int64_t align) {
    if (bytes <= 0) return nullptr;
    if (align < kVmemGranule) align = kVmemGranule;
    /* Over-reserve by one alignment and unmap the head and tail, so the range is exactly
     * [base, base+bytes) and release is one munmap with no side table. */
    const size_t raw_len = (size_t)(bytes + align);
    void* raw = ::mmap(nullptr, raw_len, PROT_NONE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (raw == MAP_FAILED) {
        device_set_error("vmem_reserve(%lld): mmap failed", (long long)bytes);
        return nullptr;
    }
    char* base = (char*)align_up((int64_t)(uintptr_t)raw, align);
    const size_t head = (size_t)(base - (char*)raw);
    if (head) ::munmap(raw, head);
    const size_t tail = raw_len - head - (size_t)bytes;
    if (tail) ::munmap(base + bytes, tail);
    {
        std::lock_guard<std::mutex> lk(g_vres_mu);
        g_vres[base] = VRange{ base + bytes, t_device };
    }
    return base;
}

/* Ranges backed as host memory (h_vmem_commit_host): disjoint [lo, hi) intervals not counted
 * as the device's. */
std::mutex                       g_hostkind_mu;
std::map<uintptr_t, uintptr_t>   g_hostkind;

void hostkind_insert_locked(uintptr_t lo, uintptr_t hi) {
    if (lo >= hi) return;
    auto it = g_hostkind.upper_bound(lo);
    if (it != g_hostkind.begin()) {
        auto prev = std::prev(it);
        if (prev->second >= lo) it = prev;
    }
    while (it != g_hostkind.end() && it->first <= hi) {
        lo = std::min(lo, it->first);
        hi = std::max(hi, it->second);
        it = g_hostkind.erase(it);
    }
    g_hostkind.emplace(lo, hi);
}

int64_t hostkind_remove_locked(uintptr_t lo, uintptr_t hi) {
    if (lo >= hi) return 0;
    int64_t removed = 0;
    auto it = g_hostkind.upper_bound(lo);
    if (it != g_hostkind.begin()) {
        auto prev = std::prev(it);
        if (prev->second > lo) it = prev;
    }
    while (it != g_hostkind.end() && it->first < hi) {
        const uintptr_t ilo = it->first, ihi = it->second;
        const uintptr_t olo = std::max(lo, ilo), ohi = std::min(hi, ihi);
        if (olo < ohi) removed += (int64_t)(ohi - olo);
        it = g_hostkind.erase(it);
        if (ilo < lo) g_hostkind.emplace(ilo, lo);
        if (ihi > hi) g_hostkind.emplace(hi, ihi);
    }
    return removed;
}

void hostkind_collect_locked(uintptr_t lo, uintptr_t hi,
                             std::vector<std::pair<uintptr_t, uintptr_t>>& rel) {
    auto it = g_hostkind.upper_bound(lo);
    if (it != g_hostkind.begin()) {
        auto prev = std::prev(it);
        if (prev->second > lo) it = prev;
    }
    for (; it != g_hostkind.end() && it->first < hi; ++it) {
        const uintptr_t olo = std::max(lo, it->first), ohi = std::min(hi, it->second);
        if (olo < ohi) rel.emplace_back(olo - lo, ohi - lo);
    }
}

void hostkind_insert(uintptr_t lo, uintptr_t hi) {
    std::lock_guard<std::mutex> lk(g_hostkind_mu);
    hostkind_insert_locked(lo, hi);
}

int64_t hostkind_remove(uintptr_t lo, uintptr_t hi) {
    std::lock_guard<std::mutex> lk(g_hostkind_mu);
    return hostkind_remove_locked(lo, hi);
}

void h_vmem_release(void* base, int64_t bytes) {
    if (!base || bytes <= 0) return;
    {
        std::lock_guard<std::mutex> lk(g_vres_mu);
        g_vres.erase((const char*)base);
    }
    if ((uintptr_t)base <= UINTPTR_MAX - (uintptr_t)bytes)
        (void)hostkind_remove((uintptr_t)base, (uintptr_t)base + (uintptr_t)bytes);
    ::munmap(base, (size_t)bytes);
}

int h_vmem_commit(void* addr, int64_t bytes) {
    if (!addr || bytes <= 0 || (uintptr_t)addr > UINTPTR_MAX - (uintptr_t)bytes) return RAD_E_INVAL;
    void* p = ::mmap(addr, (size_t)bytes, PROT_READ | PROT_WRITE,
                     MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p != addr) {
        device_set_error("vmem_commit(%p, %lld): mmap failed", addr, (long long)bytes);
        return RAD_E_NOMEM;
    }
    advise_huge(addr, bytes);
    const uintptr_t lo = (uintptr_t)addr;
    (void)hostkind_remove(lo, lo + (uintptr_t)bytes);
    g_used[vmem_device_of(addr)].fetch_add(bytes, std::memory_order_relaxed);
    return RAD_OK;
}

/* Pages are what an mmap backs, so a run is one commit and any part of it decommits alone. */
int h_vmem_commit_units(void* addr, int64_t bytes, int64_t unit) {
    if (unit <= 0 || bytes % unit) return RAD_E_INVAL;
    return h_vmem_commit(addr, bytes);
}

int h_vmem_decommit(void* addr, int64_t bytes) {
    if (!addr || bytes <= 0 || (uintptr_t)addr > UINTPTR_MAX - (uintptr_t)bytes) return RAD_E_INVAL;
    /* MAP_FIXED rather than munmap: a hole in the reservation could be handed to an unrelated
     * mmap. */
    void* p = ::mmap(addr, (size_t)bytes, PROT_NONE,
                     MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p != addr) {
        device_set_error("vmem_decommit(%p, %lld): mmap failed", addr, (long long)bytes);
        return RAD_E_INVAL;
    }
    const uintptr_t lo = (uintptr_t)addr;
    const int64_t host_bytes = hostkind_remove(lo, lo + (uintptr_t)bytes);
    const int64_t dev_bytes = bytes - host_bytes;
    if (dev_bytes > 0) g_used[vmem_device_of(addr)].fetch_sub(dev_bytes, std::memory_order_relaxed);
    return RAD_OK;
}

/* Host memory is all there is here: the same pages as a commit, not charged to the device. */
int h_vmem_commit_host(void* addr, int64_t bytes) {
    if (!addr || bytes <= 0 || (uintptr_t)addr > UINTPTR_MAX - (uintptr_t)bytes) return RAD_E_INVAL;
    void* p = ::mmap(addr, (size_t)bytes, PROT_READ | PROT_WRITE,
                     MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p != addr) {
        device_set_error("vmem_commit_host(%p, %lld): mmap failed", addr, (long long)bytes);
        return RAD_E_NOMEM;
    }
    advise_huge(addr, bytes);
    const uintptr_t lo = (uintptr_t)addr;
    hostkind_insert(lo, lo + (uintptr_t)bytes);
    return RAD_OK;
}

/* The pages move with mremap, through a spare range, so each keeps its bytes and its kind. */
int h_vmem_swap(void* a, void* b, int64_t bytes) {
    if (!a || !b || bytes <= 0) return RAD_E_INVAL;
    const uintptr_t ua = (uintptr_t)a, ub = (uintptr_t)b, un = (uintptr_t)bytes;
    if (ua > UINTPTR_MAX - un || ub > UINTPTR_MAX - un) return RAD_E_INVAL;
    if (ua == ub) return RAD_OK;
    if (!(ua + un <= ub || ub + un <= ua)) {
        device_set_error("vmem_swap(%p, %p, %lld): overlapping ranges", a, b, (long long)bytes);
        return RAD_E_INVAL;
    }
    const size_t n = (size_t)bytes;
    void* t = ::mmap(nullptr, n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (t == MAP_FAILED) return RAD_E_NOMEM;
    if (::mremap(a, n, n, MREMAP_MAYMOVE | MREMAP_FIXED, t) != t) {
        ::munmap(t, n);
        device_set_error("vmem_swap(%p, %p, %lld): mremap failed", a, b, (long long)bytes);
        return RAD_E_INVAL;
    }
    if (::mremap(b, n, n, MREMAP_MAYMOVE | MREMAP_FIXED, a) != a) {
        if (::mremap(t, n, n, MREMAP_MAYMOVE | MREMAP_FIXED, a) != a)
            fatal("vmem_swap: failed to restore %p after partial mremap", a);
        device_set_error("vmem_swap(%p, %p, %lld): mremap failed", a, b, (long long)bytes);
        return RAD_E_INVAL;
    }
    if (::mremap(t, n, n, MREMAP_MAYMOVE | MREMAP_FIXED, b) != b) {
        if (::mremap(a, n, n, MREMAP_MAYMOVE | MREMAP_FIXED, b) != b ||
            ::mremap(t, n, n, MREMAP_MAYMOVE | MREMAP_FIXED, a) != a)
            fatal("vmem_swap: failed to restore %p and %p after partial mremap", a, b);
        device_set_error("vmem_swap(%p, %p, %lld): mremap failed", a, b, (long long)bytes);
        return RAD_E_INVAL;
    }
    int64_t host_a = 0, host_b = 0;
    {
        std::lock_guard<std::mutex> lk(g_hostkind_mu);
        std::vector<std::pair<uintptr_t, uintptr_t>> ra, rb;
        hostkind_collect_locked(ua, ua + un, ra);
        hostkind_collect_locked(ub, ub + un, rb);
        (void)hostkind_remove_locked(ua, ua + un);
        (void)hostkind_remove_locked(ub, ub + un);
        for (const auto& r : ra) {
            host_a += (int64_t)(r.second - r.first);
            hostkind_insert_locked(ub + r.first, ub + r.second);
        }
        for (const auto& r : rb) {
            host_b += (int64_t)(r.second - r.first);
            hostkind_insert_locked(ua + r.first, ua + r.second);
        }
    }
    const int dev_a = vmem_device_of(a), dev_b = vmem_device_of(b);
    if (dev_a != dev_b && host_a != host_b) {
        const int64_t diff = host_a - host_b;
        g_used[dev_a].fetch_add(diff, std::memory_order_relaxed);
        g_used[dev_b].fetch_sub(diff, std::memory_order_relaxed);
    }
    return RAD_OK;
}

/* Commit already maps read/write, so this is a no-op mprotect. It is implemented anyway so the
 * host suite exercises the ranges VMem computes for the card. */
int h_vmem_protect(void* addr, int64_t bytes) {
    if (!addr || bytes <= 0) return RAD_E_INVAL;
    if (::mprotect(addr, (size_t)bytes, PROT_READ | PROT_WRITE) != 0) {
        device_set_error("vmem_protect(%p, %lld): mprotect failed", addr, (long long)bytes);
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

int h_vram_used(int device, int64_t* out) {
    if (!out || device < 0 || device >= host_count()) return RAD_E_INVAL;
    *out = g_used[device].load(std::memory_order_relaxed);
    return RAD_OK;
}

const DeviceBackend g_host = {
    "host",
    h_count, h_set, h_props, h_enable_peer,
    h_alloc, h_free, h_host_ptr, h_device_ptr,
    h_stream_create, h_stream_destroy, h_stream_sync,
    h_event_create, h_event_destroy, h_event_record, h_event_wait,
    h_event_query, h_event_sync, h_event_elapsed_ms,
    h_host_wrote,
    h_memcpy_async, h_memcpy_2d_async, h_memset_async, h_memcpy_ranges_async,
    h_memcpy_list_async,
    nullptr, nullptr,   /* no DMA engine, so no link to hold */
    /* No recorded passes: host streams run work as issued. */
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,

    /* Elastic memory: see above. */
    h_vmem_granularity, h_vmem_reserve, h_vmem_release, h_vmem_commit, h_vmem_decommit,
    h_vmem_protect,

    h_vram_used,
    nullptr, nullptr,            /* no device code to register */
    nullptr, nullptr,            /* not integrated graphics; one address space */
    nullptr, nullptr, nullptr,   /* no PCI address, runtime or DMA engine */
    /* No expert prefetch. */
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,

    h_stream_gate, h_gate_open, h_gate_room,
    nullptr,                     /* event_dma: no DMA queue */
    nullptr,                     /* map_file */
    nullptr,                     /* stuck_ms */
    h_vmem_commit_host, h_vmem_swap,
    h_vmem_commit_units,
    nullptr,                     /* vmem_trim: keeps nothing */
    nullptr, nullptr,            /* peer_launch, cards_claim */
    nullptr, nullptr,            /* stream_counts, stream_trim */
    h_memcpy_2d_cvt_async,
};

}  /* namespace */

const DeviceBackend* host_backend(void) { return &g_host; }

}  /* namespace rad */
