/* fleet/fleet.cpp -- the models of one configuration, served by one process (fleet/fleet.h). */
#include "fleet/fleet.h"
#include "fleet/broker.h"
#include "fleet/caps_cache.h"
#include "fleet/policy.h"
#include "engine.h"
#include "engine_hostmem.h"
#include "gpu_family.h"
#include "hf_model.h"
#include "rad_internal.h"
#include "server/front.h"
#include "server/history.h"
#include "server/metrics.h"
#include "util/stallwatch.h"

#include "rad_device.h"
#include "device/device.h"

#include "util/json.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <chrono>
#include <set>
#include <condition_variable>
#include <csignal>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <pthread.h>
#include <mutex>
#include <optional>
#include <thread>

#include <sys/stat.h>
#include <sys/statvfs.h>
#ifdef __linux__
#include <sys/statfs.h>
#endif
#include <unistd.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif

namespace rad::fleet {

namespace {

/* Returns idle pinned staging pools (sweep rings/windows and paging scratch) and unused glibc
 * arena pages to the OS so an idle fleet or tight host-pin check does not lose GiBs to
 * process-lifetime caches. */
void trim_host_caches(bool drop_pinned_pools) {
    if (drop_pinned_pools) {
        sweep_buffers_trim();
        (void)dev_page_trim_scratch();
    }
#ifdef __GLIBC__
    (void)::malloc_trim(0);
#endif
}

using json = rad::Json;

/* SIGINT and SIGTERM are handled so every `~Engine` runs: --profile-ops prints its table, the
 * placement summary prints, and in-flight requests drain instead of being cut. SIGHUP re-reads the
 * file. The handler only stores to lock-free atomics and the scheduler thread does the work,
 * because stopping takes locks and joins threads, which is not async-signal-safe. A second SIGINT
 * or SIGTERM gets the default disposition, so the operator can still force an immediate kill. */
std::atomic<bool> g_stop{false};
std::atomic<bool> g_hup{false};
void on_stop(int) { g_stop.store(true, std::memory_order_relaxed); }
void on_hup(int) { g_hup.store(true, std::memory_order_relaxed); }

/* The listener's settings. Every model carries the same server keys (the loader writes them into
 * each model's options), so the first model's are the process's. Worker threads cover every
 * model's admission ceiling, as one server's cover its own, plus the requests that wait for a
 * model to load. */
server::TransportOptions transport_options(const FleetConfig& fc) {
    const Config& c = fc.models.front().cfg;
    server::TransportOptions t;
    t.host = c.host;
    t.port = c.port;
    t.n_threads = server::idle_workers(c.http_threads);
    t.api_key = c.api_key;
    t.cors = c.cors;
    t.keyless_remote_access = c.keyless_remote_access;
    t.read_timeout_s = c.http_read_timeout_s;
    t.write_timeout_s = c.http_write_timeout_s;
    t.keep_alive_timeout_s = c.http_keep_alive_timeout_s;
    t.max_body_bytes = (size_t)c.http_max_body_mib << 20;
    t.trusted_proxies = c.trusted_proxies;
    const int64_t spare = 64;
    int64_t depth = 0;
    for (const ModelEntry& m : fc.models)
        depth += m.cfg.max_queued_requests > 0 ? m.cfg.max_queued_requests : m.cfg.max_seqs * 8;
    t.max_threads = depth + spare;
    t.max_queued = spare;
    return t;
}

/* The bytes a model's weights take on disk: its container, or the files of a checkpoint
 * directory. The card choice's first guess at a model never loaded before. */
int64_t source_bytes(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::is_regular_file(path, ec)) return (int64_t)fs::file_size(path, ec);
    int64_t n = 0;
    if (fs::is_directory(path, ec))
        for (const auto& f : fs::recursive_directory_iterator(path, ec))
            if (f.is_regular_file(ec)) n += (int64_t)f.file_size(ec);
    return n;
}

/* The bytes a model is first planned to take on each card: its last claim, the claim its
 * configuration fixes, or for a model never loaded before its share of what it reads from disk
 * and a GiB. */
int64_t first_guess(int64_t last_claim, const Config& cfg) {
    int64_t guess = last_claim;
    if (cfg.given.count("--gpu-memory-mib")) guess = cfg.gpu_memory_mib * kMiB;
    if (guess <= 0) guess = source_bytes(cfg.model) / std::max(cfg.tp, 1) + 1024 * kMiB;
    return guess;
}

std::string cards_str(const std::vector<int>& v) {
    std::string s;
    for (int c : v) s += (s.empty() ? "" : ",") + std::to_string(c);
    return s;
}

double secs_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

/* Whether any of `cards` is a card of `need`. */
bool touches(const std::vector<int>& cards, const std::map<int, int64_t>& need) {
    for (int c : cards)
        if (need.count(c)) return true;
    return false;
}

/* The models a Resident stands for: its together group's members, or itself alone. */
std::vector<size_t> unit_ids(const Resident& r) {
    return r.members.empty() ? std::vector<size_t>{ r.id } : r.members;
}

/* The least VRAM of any of `cards`, INT64_MAX when none reports it. */
int64_t smallest_card(const std::vector<int>& cards) {
    int64_t n = INT64_MAX;
    for (int c : cards) {
        RadDeviceProps p{};
        if (rad_dev_props(c, &p) == RAD_OK && p.vram_bytes > 0) n = std::min(n, p.vram_bytes);
    }
    return n;
}

/* One number from a sysfs file, -1 when the file cannot be read. */
double sysfs_number(const std::string& path) {
    std::ifstream f(path);
    double v = -1;
    return f >> v ? v : -1;
}

/* Resolve a labelled hwmon sensor path `<hwmon>/<kind>N_input` once per card. */
std::string hwmon_labelled_path(const std::string& hwmon, const char* kind, const char* label) {
    for (int i = 1; i <= 8; ++i) {
        const std::string t = hwmon + "/" + kind + std::to_string(i);
        std::ifstream f(t + "_label");
        std::string l;
        if (!(f >> l) || l != label) continue;
        return t + "_input";
    }
    return {};
}

struct HwmonPaths {
    bool present = false;
    std::string power_avg, power_in, temp, temp_mem, sclk, mclk, pwm, pwm_max, fan_rpm;
};

HwmonPaths probe_hwmon_paths(const std::string& dev) {
    namespace fs = std::filesystem;
    HwmonPaths p;
    if (dev.empty()) return p;
    std::error_code ec;
    for (const auto& h : fs::directory_iterator(dev + "/hwmon", ec)) {
        const std::string hp = h.path().string();
        p.present = true;
        p.power_avg = hp + "/power1_average";
        p.power_in = hp + "/power1_input";
        p.temp = hwmon_labelled_path(hp, "temp", "junction");
        if (p.temp.empty()) p.temp = hp + "/temp1_input";
        p.temp_mem = hwmon_labelled_path(hp, "temp", "mem");
        p.sclk = hwmon_labelled_path(hp, "freq", "sclk");
        p.mclk = hwmon_labelled_path(hp, "freq", "mclk");
        p.pwm = hp + "/pwm1";
        p.pwm_max = hp + "/pwm1_max";
        p.fan_rpm = hp + "/fan1_input";
        break;
    }
    return p;
}

/* The current level of a pp_dpm_* clock table, in MHz: the line the driver marks with `*`
 * ("1: 2683Mhz *"). -1 when the file cannot be read or marks no line. */
double dpm_current_mhz(const std::string& path) {
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.find('*') == std::string::npos) continue;
        const size_t colon = line.find(':');
        if (colon == std::string::npos) return -1;
        char* end = nullptr;
        const double v = std::strtod(line.c_str() + colon + 1, &end);
        return end != line.c_str() + colon + 1 ? v : -1;
    }
    return -1;
}

/* What the driver reports of a card right now: busy shares, power, temperatures, clocks and fan, on
 * the routes of a dashboard being watched and nowhere on a request's path. A figure the driver does
 * not report adds no key: mem_busy_percent is missing on some amdgpu and kernel pairs, and a card
 * with no fan of its own (a passive one) has no pwm1. The clocks are the hwmon averages, else the
 * current DPM level, which is coarser: a level is a ceiling the firmware may run under. */
bool card_suspended(const std::string& dev) {
    if (dev.empty()) return false;
    std::ifstream in(dev + "/power/runtime_status");
    std::string st;
    return (in >> st) && (st == "suspended" || st == "suspending");
}

void card_telemetry(const std::string& dev, const HwmonPaths& hp, json& o) {
    if (dev.empty()) return;
    if (const double busy = sysfs_number(dev + "/gpu_busy_percent"); busy >= 0) o["busy"] = busy / 100.0;
    if (const double busy = sysfs_number(dev + "/mem_busy_percent"); busy >= 0) o["mem_busy"] = busy / 100.0;
    double sclk_hz = -1, mclk_hz = -1;
    if (hp.present) {
        double uw = sysfs_number(hp.power_avg);
        if (uw < 0) uw = sysfs_number(hp.power_in);
        if (uw >= 0) o["power_w"] = uw / 1e6;
        if (!hp.temp.empty()) {
            if (const double mc = sysfs_number(hp.temp); mc >= 0) o["temp_c"] = mc / 1000.0;
        }
        if (!hp.temp_mem.empty()) {
            if (const double mc = sysfs_number(hp.temp_mem); mc >= 0) o["temp_mem_c"] = mc / 1000.0;
        }
        if (!hp.sclk.empty()) sclk_hz = sysfs_number(hp.sclk);
        if (!hp.mclk.empty()) mclk_hz = sysfs_number(hp.mclk);
        const double pwm = sysfs_number(hp.pwm), pwm_max = sysfs_number(hp.pwm_max);
        if (pwm >= 0 && pwm_max > 0) o["fan_pct"] = std::min(100.0, pwm / pwm_max * 100.0);
        else if (const double rpm = sysfs_number(hp.fan_rpm); rpm >= 0) o["fan_rpm"] = rpm;
    }
    const double sclk = sclk_hz >= 0 ? sclk_hz / 1e6 : dpm_current_mhz(dev + "/pp_dpm_sclk");
    const double mclk = mclk_hz >= 0 ? mclk_hz / 1e6 : dpm_current_mhz(dev + "/pp_dpm_mclk");
    if (sclk >= 0) o["sclk_mhz"] = sclk;
    if (mclk >= 0) o["mclk_mhz"] = mclk;
}

/* A fleet's hardware queues are opened while their card has room, never on a full one.
 *
 * A new queue's context save area is a range of shared virtual memory that the driver prefetches
 * into VRAM while it holds the process's memory map lock. On a full card that prefetch evicts
 * another such range and waits for the eviction, whose worker needs the same lock: with any other
 * thread waiting to change the map, neither moves until a kernel timeout, minutes later. A fleet's
 * cards fill up, and its restores open streams, so a queue opened late is opened on a full card.
 *
 * Closing a drained stream keeps its queue for the card's next stream, so a stream opens a queue
 * only when none is kept. Before each load, while the room made for the model is still free,
 * Fleet::reopen_queues reserves up to kReserveQueues on the chosen cards only. A cold fleet
 * opens none. The model's own streams take from them as it starts (two a rank, a
 * third where it runs a second lane), and what is left serves the streams of a restore and its
 * fills, which live for seconds. Each queue takes about 41 MiB of VRAM for as long as it is open
 * (24 of them 0.99 GiB of a card, measured), so no more are opened ahead once a card has
 * kMaxQueuesAhead: a file with that many streams at once opens the rest as its streams ask.
 * One model never parks, so its cards see no restores and it opens what it uses.
 *
 * A model that leaves a card quiet closes them back to what the fleet keeps at its tightest, on a
 * park as on an unload, so the reserve is never the reason the next entry cannot land: an entry
 * that claims a whole card (`gpu-memory-mib`) is short of exactly the reserve's bytes on its way
 * back on, and the card is emptiest, and so the safest moment to open late, the moment it is left.
 * The next bring-up opens what its own reservation leaves room for (Fleet::reopen_queues clips on
 * it).
 *
 * `memory.queue-reserve` sets this reserve from the file (Fleet::queue_reserve_), for a fleet whose
 * entries claim whole cards; the tightest value stays 1, since a card with nothing ready opens its
 * next stream's queue on whatever the resident model has left of the card, which is the case this
 * reserve exists to avoid. */
constexpr int64_t kQueueBytes     = 41 * kMiB;
constexpr int     kReserveQueues  = 8;
constexpr int     kMaxQueuesAhead = 24;
/* What a model that needs nearly all of its cards leaves kept (Fleet::close_idle_queues), and what
 * a model leaves on the cards it goes away from; the fleet clamps it to its own reserve. */
constexpr int     kKeepQueues     = 4;
static_assert(kMaxQueuesAhead == 24, "config.cpp bounds memory.queue-reserve at 24, this ceiling");

/* Usable compute queues on a card reporting `hqds` hardware compute queue slots (`num_cp_queues`),
 * leaving one slot for ROCr's own internal compute queue so MES never oversubscribes and time-slices
 * active dual-lane streams (observed on 4-HQD gfx1201: 9 queues on 4 HQDs added +25 us/kernel and
 * +130 us per dual-lane overlap). 0 when the backend does not report HQDs. */
int usable_cp_queues(int hqds) { return hqds > 0 ? std::max(1, hqds - 1) : 0; }

struct CardQueueLimits {
    int reserve = kReserveQueues;
    int cap     = kMaxQueuesAhead;
    int keep    = kKeepQueues;
};

CardQueueLimits card_queue_limits(int hqds, int64_t explicit_reserve) {
    CardQueueLimits lim;
    if (explicit_reserve > 0) {
        lim.reserve = (int)std::min<int64_t>(explicit_reserve, kMaxQueuesAhead);
        lim.cap     = kMaxQueuesAhead;
    } else if (const int usable = usable_cp_queues(hqds); usable > 0) {
        lim.reserve = std::min(kReserveQueues, usable);
        lim.cap     = std::min(kMaxQueuesAhead, usable);
    }
    lim.keep = std::min(kKeepQueues, lim.reserve);
    return lim;
}

/* `more` queues opened on card `c` beside the `idle` it keeps; how many were. A stream takes a
 * kept queue before it opens one, so the kept ones are held while the new ones are opened. */
int open_queues(int c, int more, int idle) {
    const int was = dev_current();
    if (more <= 0 || rad_dev_set(c) < 0) return 0;
    std::vector<RadStream> st((size_t)(more + idle), nullptr);
    size_t made = 0;
    while (made < st.size() && rad_stream_create(&st[made], 0) == RAD_OK) ++made;
    const int opened = std::max((int)made - idle, 0);
    if (made < st.size())
        RAD_WARN("fleet: card %d opened %d of %d queues ahead of its streams (%s)", c, opened, more,
                 rad_dev_last_error());
    for (size_t k = 0; k < made; ++k) rad_stream_destroy(st[k]);
    if (was >= 0) (void)rad_dev_set(was);
    return opened;
}

/* A flag raised for the life of a scope. */
struct Raised {
    std::atomic<bool>& f;
    explicit Raised(std::atomic<bool>& x) : f(x) { f.store(true); }
    ~Raised() { f.store(false); }
};

/* A count of work in flight, held for the life of a scope. */
struct InFlight {
    std::atomic<int>& n;
    explicit InFlight(std::atomic<int>& x) : n(x) { n.fetch_add(1); }
    ~InFlight() { n.fetch_sub(1); }
};

/* Set when a background write's thread returns, whichever way it returns. */
struct SetOnExit {
    std::atomic<bool>& e;
    ~SetOnExit() { e.store(true, std::memory_order_release); }
};

/* Re-entrant clock for swap-hold: the outermost wait starts it and clears it on exit. */
struct WaitClock {
    std::atomic<uint64_t>& t;
    bool mine = false;
    explicit WaitClock(std::atomic<uint64_t>& at) : t(at) {
        uint64_t zero = 0;
        mine = t.compare_exchange_strong(zero, rad_mono_ns());
    }
    ~WaitClock() { if (mine) t.store(0); }
};

}  // namespace

std::string unsupported(const FleetConfig& fc) {
    std::string out;
    auto add = [&](const std::string& k) { out += (out.empty() ? "" : ", ") + k; };
    for (const ModelEntry& m : fc.models) {
        if (m.flex.kv_weight != 1.0) add("models." + m.name + ".flex.kv.weight");
        if (m.park.vram != ParkSpec::Vram::None) add("models." + m.name + ".park.vram");
    }
    return out;
}

namespace {

/* The host memory still to be had, in bytes: the host's MemAvailable, or less where a memory
 * cgroup the process is in (a container's --memory) leaves less, since its OOM killer acts on
 * the cgroup's limit whatever the host has free. A park never leaves less than the host floor
 * (memory.host-floor-mib, Fleet::host_floor_) of it, whatever the budget says: pinned pages cannot
 * be reclaimed, and a host out of them stops responding. */
int64_t host_available() {
    long long kb = -1;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof line, f))
            if (std::sscanf(line, "MemAvailable: %lld kB", &kb) == 1) break;
        std::fclose(f);
    }
    return std::min(kb < 0 ? INT64_MAX : (int64_t)kb * 1024, cgroup_least_room());
}
/* Host room a fill from the drive leaves for the next load's pools and staging. */
constexpr int64_t kFillSlack = (int64_t)2 << 30;
/* dev_page_promote's unit: the paging chunk. */
constexpr int64_t kPromoteChunk = (int64_t)64 << 20;

class Fleet final {
public:
    explicit Fleet(FleetConfig fc);
    int run();

private:
    friend struct FleetClaimTestAccess;
    friend struct FleetConfigCheckTestAccess;
    friend struct FleetHostFillTestAccess;
    friend struct FleetHostFloorTestAccess;
    friend struct FleetLoadCancelTestAccess;
    friend struct FleetLoadRetryTestAccess;
    friend struct FleetMemoryTestAccess;
    friend struct FleetReloadTestAccess;
    friend struct FleetSwapHoldTestAccess;
    friend struct FleetWaitOrderTestAccess;
    struct Model;

    /* The broker one load hands its engine: the fleet's grant, for that model. */
    struct LoadBroker final : VramBroker {
        Fleet* f = nullptr;
        Model* m = nullptr;
        int grant(const VramAsk& ask, VramGrant* g, std::string* why) override { return f->grant(*m, ask, g, why); }
        bool host_room(int64_t bytes) override {
            return f->load_host_room(*m, bytes, 0, /*reserve=*/true);
        }
        bool host_pools_room() override {
            const int64_t own = m->pools_held.load();
            return f->load_host_room(*m, own, own);
        }
        int64_t host_margin() override {
            return f->host_floor_ + std::max<int64_t>(f->host_reserve_.load() - m->pools_held.load(), 0);
        }
        bool reclaim_host_room(int64_t bytes, int64_t margin) override {
            return f->reclaim_host_room(*m, bytes, margin);
        }
        int64_t flex_kv_max_tokens() override {
            return m->entry.flex.kv_max_tokens >= 0 ? m->entry.flex.kv_max_tokens : -1;
        }
        bool    flex_grow(const std::vector<int>& c, int64_t b) override { return f->flex_grow(c, b); }
        void    flex_done() override { f->flex_done(); }
        int64_t flex_room(const std::vector<int>& c) override { return f->flex_room(c); }
        int64_t flex_experts_max_bytes() override {
            return m->entry.flex.experts_max_mib >= 0 ? m->entry.flex.experts_max_mib * kMiB : -1;
        }
    };

    /* What a model is doing, at most one thing at a time, so no other work on it starts meanwhile.
     * kEvict: it leaves or gives room (its ttl ran out, an admin park, or another worker taking
     * room from it). kUnloadIdle: --prefix-cache-ttl-stop reached; a one-model process exits after
     * the graceful unload rather than keeping an empty listener. */
    enum Op { kIdle = 0, kLoad, kRestore, kEvict, kUnload, kUnloadIdle, kFill, kYield };
    /* Who asked a load or restore to stop: none, an admin load's client that left (it stops only
     * if still nothing demands the model at its next safe point), the same once that point has
     * stopped it (it stays stopped), or an unload (it stops). */
    enum Cancel { kCancelNone = 0, kCancelUnwanted, kCancelStopped, kCancelAlways };

    struct Model {
        ModelEntry entry;
        std::shared_ptr<Engine>            engine;
        std::unique_ptr<LoadBroker>        broker;
        std::thread                        serve;
        std::shared_ptr<std::atomic<bool>> ended;
        std::atomic<int>                   op{ kIdle };
        std::atomic<bool>                  waiting{ false };   /* in make_room_waiting */
        std::atomic<bool>                  waiting_host{ false };   /* in load_host_room's wait */
        /* When this model began waiting for room (VRAM or host), 0 while it is not waiting. */
        std::atomic<uint64_t>              wait_since_ns{ 0 };
        /* Loaded by the warm-up and named by no request since (§8.6): its load takes room only
         * from free memory and other such models, and gives up quietly where there is none. */
        std::atomic<bool>                  warm{ false };
        uint64_t                           warm_uses = 0;      /* its uses (leases) when the warm-up began it */
        /* Between its engine's creation and its grant: a load waiting for the bring-up lock that
         * a granting load holds, so never something that grant may wait for. */
        std::atomic<bool>                  starting{ false };
        /* What host_reserve_ counts for this model's load in flight. */
        std::atomic<int64_t>               pools_held{ 0 };
        /* Its grant found the room held by loads still waiting for the bring-up lock it held:
         * the start ends, and the load is asked for again once they are in. */
        std::atomic<bool>                  room_retry{ false };
        int                                room_retries = 0;
        /* Consecutive insufficient_memory failures; drives exponential retry cooldown in fail(). */
        int                                oom_streak = 0;
        /* Its load ended to start again: asked for once its op is idle, since the loop passes
         * over a demand for a model that is loading. */
        bool                               load_again = false;
        /* Its start's host memory can never be had (never_fits): why, for its failure. */
        std::string                        no_room;
        /* Its load or restore is to stop at its next safe point (cancel_load, stop_here): a
         * Cancel; cleared, under mu_, as the op ends (finish_cancel). */
        std::atomic<int>                   cancel{ 0 };
        std::thread                        worker;
        uint64_t                           seq = 0;
        /* Under mu_ (HTTP threads read them). */
        std::vector<int> cards, last_cards;
        int64_t     charge = 0;          /* largest fixed charge, for load and scalar reports */
        std::map<int, int64_t> card_charge; /* fixed charge by card */
        int64_t     claim = 0;           /* its grant, or the guess before one; never the raise */
        /* A one-step model serving with weights read in place from host memory because its cards
         * had no room for them (§7.5): they are not room owed to its cards, and they move on only
         * into free memory. */
        bool        in_place = false;
        double      load_s = 0, park_s = 0, restore_s = 0;
        int64_t     filled = 0;          /* bytes read into host memory from the disk tier, this park */
        int64_t     max_in_flight_override = 0; /* set via POST /admin/models/<name>/max-in-flight */
        uint64_t    promote_ns = 0;      /* when a pass last tried to move its live rest onto the cards */
        double      fill_s = 0;
        /* kYield: what to free on each card, and for whose experts (Fleet::xflex_tick). */
        std::map<int, int64_t> yield_want;
        std::string yield_for;
        uint64_t    yield_ns = 0;         /* when it was last asked to yield */
        int64_t     loads = 0, unloads = 0, failures = 0, parks = 0, restores = 0;
        std::string error, error_code;
        bool        resident = false;    /* serving */
        bool        parked = false;      /* held, with part or all of it off the cards */
        int64_t     cancels = 0;         /* loads and restores stopped by cancel_load */
        std::map<int, int64_t> out;      /* parked: bytes off each card */
        uint64_t    parked_ns = 0;
        uint64_t    on_ns = 0;            /* when it last came onto its cards (load or restore) */
        /* Seconds its last page-in took: with what a park would write, a model whose way out and
         * back costs more than loading it again unloads instead of parking (Fleet::park). */
        double      trip_s = 0;
        /* memory.disk-tier: the background write of its parked host copies (dev_page_spill). */
        mutable std::mutex spill_mu;
        std::thread spill;
        std::shared_ptr<std::atomic<bool>> spill_abort, spill_done;
        std::shared_ptr<std::atomic<bool>> spill_end;   /* its thread has returned, done or not */
        std::atomic<bool> pinned{ false };

        /* Fresh flags for a new background write (caller holds spill_mu). */
        void new_spill_flags() {
            spill_abort = std::make_shared<std::atomic<bool>>(false);
            spill_done = std::make_shared<std::atomic<bool>>(false);
            spill_end = std::make_shared<std::atomic<bool>>(false);
        }
        /* Its background work (a spill, or a live restore's rest moving on) is still running. */
        bool spilling() const {
            std::lock_guard<std::mutex> lk(spill_mu);
            return spill.joinable() && spill_end && !spill_end->load(std::memory_order_acquire);
        }
        int64_t charge_on(int card) const {
            const auto it = card_charge.find(card);
            return it == card_charge.end() ? charge : it->second;
        }

        int64_t most_on() const {
            int64_t bytes = 0;
            for (int c : cards) {
                const auto it = out.find(c);
                const int64_t away = parked && it != out.end() ? it->second : 0;
                bytes = std::max(bytes, charge_on(c) - away);
            }
            return bytes;
        }

        /* The most of it parked off any one card. */
        int64_t most_out() const {
            int64_t o = 0;
            for (auto& [c, n] : out) o = std::max(o, n);
            return o;
        }
    };

    /* A load in flight: its claim on each card until its start returns, less what its engine has
     * allocated so far (dev_owner_bytes), so other loads and restores do not plan into it. */
    struct Reservation {
        const Model* m = nullptr;
        int owner = 0;
        std::vector<int> cards;
        int64_t claim = 0;
        std::vector<int64_t> expert_extra; /* bytes in cards order, empty for a common claim */
    };

    void   loop();
    Model* find(const std::string& name);
    void   demand(const std::string& name);
    void   post(std::function<void(bool)> f);
    bool   start_op(Model& m, int op);
    void   load_op(Model& m);
    void   restore_op(Model& m);
    void   park_op(Model& m, const std::string& why);
    void   fill_op(Model& m);
    bool   quiet();
    void   warm_tick();
    void   fill_tick();
    void   promote_tick();
    /* An idle model makes way for a busy tiered model's experts (§6.7). */
    void   xflex_tick();
    /* Tells the Front which pool members have room (§8.5): room_beside_busy for each. */
    void   pool_tick();
    /* Whether `m`, not serving, could come onto its cards now without a busy model leaving: the
     * plan its load would make with every busy model kept, and no busy exclusive partner. */
    bool   room_beside_busy(Model& m, const std::vector<CardRoom>* cached_rooms = nullptr);
    void   yield_op(Model& m);
    int    grant(Model& m, const VramAsk& ask, VramGrant* grant, std::string* why);
    bool   flex_grow(const std::vector<int>& cards, int64_t bytes);
    void   flex_done();
    void   settle_flex();
    int64_t flex_room(const std::vector<int>& cards);

    /* Room decisions; under room_mu_. */
    int    make_room(Model& m, const std::map<int, int64_t>& need, std::string* why,
                     int64_t min_floor = 0);
    /* make_room, retried while what stands in the way is passing (another model loading,
     * restoring or leaving on those cards, or its reserved room), up to the load timeout (or
     * `max_ms`, when shorter). Called without room_mu_ held. `commit` runs under the room lock in
     * the same hold as the make_room that found the room, so no other load can take that room
     * before the caller's reservation says it is taken. `settle`: the commit sizes the claim by
     * the cards' room, so it waits for their free figure as the fallback does. */
    int    make_room_waiting(Model& m, const std::map<int, int64_t>& need, std::string* why,
                             const std::function<void()>& commit = {}, int64_t max_ms = -1,
                             const std::function<bool()>& fallback = {}, bool settle = false,
                             int64_t min_floor = 0);
    /* 2: something on those cards is passing (a load, restore or park in flight, reserved room, a
     * model inside its quantum, the exclusive partner it gives way to); 1: only other models
     * waiting for room are; 0: nothing. */
    int    passing_on(const Model& m, const std::map<int, int64_t>& need);
    /* Whether `m`, on its cards and serving, is inside its quantum: the time it keeps its cards
     * against other models' demands once it came on, so a model under load serves a batch
     * instead of giving its cards back for each request of another (ping-pong). Four times what
     * coming back costs it, within [5 s, 30 s]. */
    bool   in_quantum(const Model& m, const server::Front::Activity& a, uint64_t now) const;
    /* in_quantum, or swap-hold: `m` is busy and `waiter` has waited less than swap-hold. */
    bool   swap_held(const Model& m, const server::Front::Activity& a, const Model* waiter, uint64_t now) const;
    bool   take_from(Model& victim, const std::map<int, int64_t>& want, const std::string& why);
    bool   unload(Model& m, int64_t drain_ms, const std::string& why);
    /* 1 when `want` left, 0 when less could leave (nothing more to page out), -1 when the model
     * should unload instead (a park would cost more than its reload) or the park failed. */
    int    park(Model& m, const std::map<int, int64_t>& want, const std::string& why);
    void   reclaim_flex(const Model& m, const std::map<int, int64_t>& need);
    /* Host room for `need` bytes: kept copies go, then parked copies already on disk. With `force`
     * (a load about to pin its pools), parked copies not yet on disk are written there at once,
     * or their models unload without a disk tier. */
    /* `own` is what `need` may draw on of the reservation that counts it already. */
    bool   make_host_room(int64_t need, const Model* keep, bool force = false, bool unload_parked = false,
                          bool take_busy = false, int64_t own = 0, bool evict = true,
                          int64_t floor_override = -1);
    bool   reclaim_host_room(Model& m, int64_t bytes, int64_t margin);
    /* Parked models give back their snapshot stores, in `parked` order, until `fits()` is true. */
    bool   release_spares(const std::vector<Model*>& parked, const std::function<bool()>& fits);
    bool   load_host_room(Model& m, int64_t need, int64_t own = 0, bool reserve = false);
    bool   loading_beside(const Model& m);
    bool   alone_on_host(const Model& m);
    bool   host_wait_ahead(const Model& m);
    std::string never_fits(const Model& m, int64_t need, bool* permanent = nullptr);
    /* Something waits for `m`: a request queued or in flight, an admin load still connected, or
     * its pin. Takes mu_. */
    bool   demanded(const Model& m);
    /* On the loop thread: asks the load or restore of `name` in flight to stop (Model::cancel)
     * and, when nothing demands it, drops its load not started yet. With `unwanted`, nothing at
     * all when something demands it. True when one in flight was asked. */
    bool   cancel_load(const std::string& name, bool unwanted);
    /* A safe point of a load or restore: true when it is to stop here (Model::cancel), and at
     * every later one. */
    bool   stop_here(Model& m);
    /* The load or restore asked to stop has stopped or ended; see its definition. */
    void   finish_cancel(Model& m);
    void   stay_cold(Model& m);
    int64_t host_held();
    int64_t host_room();
    void   join_spill_locked(Model& m);
    void   join_spill(Model& m);
    void   start_spill(Model& m);
    /* The chunks a live restore left in host memory move onto the cards, in the background. */
    void   start_promote(Model& m);
    void   wake_together_partners(const Model& m);
    std::string check_model_cards(const ModelEntry& e) const;
    void   refresh_out(Model& m);
    void   wait_pages(const std::map<int, int64_t>& before, const std::map<int, int64_t>& expect);
    void   trim_spares(const std::vector<int>& cards);
    enum class CardUse { Empty, Parked, Resident, InFlight };
    CardUse card_use(int card, const Model* but) const;
    bool   card_quiet(int card, const Model* but) const {
        const auto use = card_use(card, but);
        return use == CardUse::Empty || use == CardUse::Parked;
    }
    bool   card_empty(int card, const Model* but) const { return card_use(card, but) == CardUse::Empty; }
    bool   reclaim_card(int card, const Model* departing);
    void   reclaim_cards(const Model& departing, const std::vector<int>& cards);
    void   reclaim_tick();
    /* Whether an op can put work on a card the model is not already on. */
    static bool op_may_place(int op);
    int    close_idle_queues(const Model& m, const std::map<int, int64_t>& need);
    void   reopen_queues(const std::vector<int>& cards);
    /* A model that leaves cards quiet closes their kept queues back to `keep` (< 0: each card's
     * HQD-aware keep count); the number closed. */
    int    trim_quiet_queues(Model& m, const std::vector<int>& cards, int keep, const char* why);
    CardQueueLimits queue_limits(int card) const {
        return card_queue_limits(dev_cp_queues(card), fc_.queue_reserve);
    }

    void   fail(Model& m, const std::string& why, const char* code);
    bool   choose_cards(Model& m, const Config& cfg, std::vector<int>* out, std::string* why);
    /* The cards `m` may be placed on: its own list (models.NAME.cards), else the fleet's
     * auto-placement pool (discrete cards when discrete cards exist, so an iGPU is never auto-
     * chosen beside a dGPU unless a model explicitly pins it). */
    const std::vector<int>& default_cards() const {
        return auto_cards_.empty() ? cards_ : auto_cards_;
    }
    const std::vector<int>& cards_of(const Model& m) const {
        return m.entry.cards.empty() ? default_cards() : m.entry.cards;
    }
    std::string arch_of(int card) const {
        auto it = inventory_.find(card);
        return it == inventory_.end() ? std::string() : it->second.arch;
    }
    /* Group `cards` by GPU family (gpu_family.h: gfx1200 and gfx1201 are one family) in first-seen
     * order; each engine's TP ranks must share one family, and each rank then runs the code objects
     * built for its own card. */
    std::vector<std::vector<int>> group_by_arch(const std::vector<int>& cards) const {
        std::vector<std::string> order;
        std::map<std::string, std::vector<int>> by;
        for (int c : cards) {
            const std::string a = gfx_family_key(arch_of(c));
            if (!by.count(a)) order.push_back(a);
            by[a].push_back(c);
        }
        std::vector<std::vector<int>> groups;
        groups.reserve(order.size());
        for (const std::string& a : order) groups.push_back(std::move(by[a]));
        return groups;
    }
    std::vector<CardRoom> rooms();
    /* The bytes a model may still claim on `card`: free past the headroom and what is pending. */
    int64_t room_on(int card);
    int64_t headroom_on(int card) const;
    int64_t pending_on(int card);
    /* rooms() covers `need` on every card in it, without anything leaving. */
    bool   fits_free(const std::map<int, int64_t>& need);
    /* The least room on any of `cards`. */
    int64_t free_room(const std::vector<int>& cards);
    std::vector<Resident> residents(const Model* except);
    void   reap();
    void   ttl_tick();
    /* --prefix-cache-ttl-stop: unload an idle model at its prefix-cache TTL instead of letting
     * the engine expire the cached conversations. */
    void   prefix_ttl_tick();
    /* Why reload would refuse `text` as the fleet's file, or empty with it parsed into *out;
     * `origin` names the text in messages. Changes nothing: reload acts on it and
     * POST /admin/reload/check answers with it. */
    std::string check(const std::string& text, const std::string& origin, FleetConfig* out,
                      bool dry_run = false);
    std::string reload();
    void   stop_all();
    void   add_routes();
    /* Whether `q`'s caller may reach the fleet's admin routes: everyone who pays the api key, or
     * -- keyless -- the local operator on the three-leg rule (loopback, no foreign Origin, pinned
     * Host). One predicate, read by add_routes' guard and the front's operator rule alike. */
    bool   operator_ok(const server::HttpRequest& q) const;
    json   status(bool probe_idle_cards = true);
    void   history_loop();
    struct View;
    json   describe_locked(const Model& m) const;
    json   placement_locked(const Model& m, const View& v) const;
    std::string describe(const std::string& name);
    void   recompute_headroom_locked();
    const HwmonPaths& hwmon_for(const std::string& sysfs) const;
    /* Front::set_counter's server for a model not loaded (Engine::prompt_server), built once per
     * identity of its entry (CapsCache::identity: its flags, cards and file). A model that has
     * none is remembered as such, so its file is read once. */
    std::shared_ptr<server::Server> counter(const std::string& name);
    /* Adapters a resident model serves from memory: the names /v1/models lists as its cards. */
    std::vector<std::string> adapters_of(const std::string& name);
    std::string metrics();
    std::vector<std::string> group_partners(const std::string& name, Group::Kind kind) const;
    bool   cards_to_itself(const std::string& name, const std::vector<int>& cards) const;
    void   keep_partners(const Model& m, std::vector<Resident>* res) const;
    std::vector<size_t> exclusive_victims(const Model& m);
    bool exclusive_partner_yields(const Model& m, std::string* who = nullptr);
    int64_t free_on(int card) const;
    bool   use_broker() const { return models_.size() > 1; }

    /* The configuration, read and replaced by the scheduler thread (and the load workers it joins
     * before a reload swaps it). Other threads read only `view_` and `op_`. */
    FleetConfig       fc_;
    /* What the HTTP threads read of fc_. `op_` never changes (reload refuses a server: change), so
     * the per-request operator rule reads it without a lock; `view_` changes on reload. */
    struct OperatorView {
        std::string              host, api_key;
        std::vector<std::string> allow_hosts;
        bool                     keyless_remote_access = false;
    };
    struct View {
        std::vector<Group> groups;
        std::string        disk_tier, path;
        int64_t            load_timeout_ms = 0;
        int64_t            drain_timeout_ms = 0;
        int64_t            max_in_flight = 0;
    };
    const OperatorView op_;
    /* What each model did when it last opened, across restarts (server.capabilities-cache). */
    CapsCache          caps_cache_;
    /* counter()'s servers, the few last asked; each holds a vocabulary and a compiled template. */
    struct Counter {
        std::string                     identity;
        std::shared_ptr<server::Server> srv;
        uint64_t                        used_ns = 0;
    };
    std::mutex                     counters_mu_;
    std::map<std::string, Counter> counters_;
    /* Startup-immutable (reload refuses card-headroom-mib changes), read locklessly from engines
     * and background threads so `fc_ = std::move(nf)` in reload() cannot race on it. */
    const std::map<int, int64_t> card_headroom_mib_;
    /* memory.host-floor-mib in bytes: host memory loads and parks leave free. Startup-immutable
     * (reload refuses a change), for the same reason. */
    const int64_t      host_floor_;
    mutable std::mutex view_mu_;
    View               view_;
    View   view() const { std::lock_guard<std::mutex> lk(view_mu_); return view_; }
    void   publish_view();
    /* The dashboard's hour of history (server/history.h), sampled by history_loop(). */
    server::History   history_;
    const std::chrono::steady_clock::time_point started_ = std::chrono::steady_clock::now();
    server::Front     front_;
    std::vector<int>  cards_;                /* all usable cards in the fleet (incl. iGPU for pinning) */
    std::vector<int>  auto_cards_;           /* default pool for unpinned models (discrete-only when any dGPU exists) */
    /* Immutable after discovery. Even resolving an ordinal to a PCI address enters HIP. */
    struct CardInfo {
        std::string arch, name, sysfs;
        int64_t vram = 0;
    };
    std::map<int, CardInfo> inventory_;
    mutable std::mutex hwmon_mu_;
    mutable std::map<std::string, HwmonPaths> hwmon_cache_;
    std::atomic<int64_t> headroom_{ 96 * kMiB };
    /* memory.queue-reserve: what each card holds ready, and the most an offload or a last-resort
     * trim leaves behind (never more than the reserve, so a small reserve means small standing
     * holdings rather than a reserve the trims overshoot). */
    int               queue_reserve_ = kReserveQueues;
    int               queue_keep_    = kKeepQueues;
    /* §8.6: the models still to warm, in order (under mu_; the scheduler thread changes it). */
    std::deque<std::string> warm_;
    std::string             warming_;     /* the one loading now, under mu_ */
    std::atomic<uint64_t>   fill_wait_ns_{ 0 };   /* no host fill before this (rad_mono_ns) */
    uint64_t                xflex_ns_ = 0;        /* xflex_tick's last pass */
    uint64_t                pool_ns_ = 0;         /* pool_tick's last pass */
    int64_t                 warm_unloads_ = -1;   /* unloads when the warm-up began */
    int64_t           host_budget_ = 0;    /* memory.host-mib, or 75% of the host: all pinned memory */
    std::atomic<int64_t> host_reserve_{0}; /* host memory loads in flight will pin */
    std::atomic<int>  loads_in_flight_{0};
    std::atomic<uint64_t> seq_{0};

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::recursive_mutex room_mu_;
    std::set<int>       pending_reclaim_;   /* under room_mu_; independent of model lifetime */
    std::mutex          flex_mu_;
    std::atomic<int>    flex_landing_{0};   /* flex_grow grants not yet backed (flex_done) */
    std::map<int, int64_t> flex_pending_;   /* under flex_mu_: bytes granted since flex_landing_>0 */
    std::vector<std::unique_ptr<Model>> models_;
    std::vector<std::string>            demands_;
    bool                                loop_stopped_ = false;
    std::deque<std::function<void(bool)>> cmds_;
    std::vector<Reservation>            reserved_;   /* under mu_ */
    /* Under mu_: admin load requests still connected and waiting, by model. */
    std::map<std::string, int>          admin_waits_;
    /* Loop thread: demands cancel_load dropped, taken out of the round's work. */
    std::vector<std::string>            dropped_;
};

Fleet::Fleet(FleetConfig fc)
    : fc_(std::move(fc)),
      op_{ fc_.models.front().cfg.host, fc_.models.front().cfg.api_key,
           fc_.models.front().cfg.allow_hosts, fc_.models.front().cfg.keyless_remote_access },
      caps_cache_(fc_.capabilities_cache),
      card_headroom_mib_(fc_.card_headroom_mib),
      host_floor_(fc_.host_floor_mib * kMiB),
      front_(transport_options(fc_), fc_.keepalive_ms) {
    publish_view();
    dev_stuck_exit_ms.store(fc_.stuck_exit_ms, std::memory_order_relaxed);
    dev_pinned_numa_node.store(fc_.pinned_numa_node, std::memory_order_relaxed);
    dev_pinned_numa_bind.store(fc_.pinned_numa_bind, std::memory_order_relaxed);
    sweep_buffers_keep(fc_.keep_sweep_buffers_enabled());
    if (fc_.pinned_numa_node >= 0)
        RAD_INFO("memory: pinned host memory %s NUMA node %d (memory.pinned-numa-node), "
                 "not the node nearest each card",
                 fc_.pinned_numa_bind ? "binds to" : "prefers", fc_.pinned_numa_node);
    else if (fc_.pinned_numa_bind)
        RAD_INFO("memory: pinned host memory binds to each card's NUMA node "
                 "(memory.pinned-numa-policy: bind)");
    for (const ModelEntry& e : fc_.models) {
        models_.push_back(std::make_unique<Model>());
        models_.back()->entry = e;
        models_.back()->pinned.store(e.pin, std::memory_order_release);
    }
    recompute_headroom_locked();
    if (fc_.queue_reserve > 0) {
        queue_reserve_ = (int)std::min<int64_t>(fc_.queue_reserve, kMaxQueuesAhead);
        queue_keep_ = std::min(kKeepQueues, queue_reserve_);
    }
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
    const int64_t host = pages > 0 && page > 0 ? (int64_t)pages * page : 0;
    const int64_t room = std::min(host, cgroup_least_room());
    if (fc_.host_mib > 0) {
        host_budget_ = fc_.host_mib * kMiB;
    } else {
        /* Three quarters of the host for everything the process pins (parked copies and the
         * engines' own pinned pools); the rest is the system's. Loads read the container with
         * direct I/O, so the page cache needs little, and host_room keeps the host floor of
         * MemAvailable free whatever the budget says. In a memory cgroup with less room than the
         * host has (a container's --memory), three quarters of that room. */
        host_budget_ = room / 4 * 3;
    }
    /* The floor holds while the fleet serves more than one model (use_broker); a reload can add
     * the second, so the file's value is checked whatever the count. A floor the host cannot leave
     * free pins nothing: every load is refused, each with the floor as its reason, and this says
     * so once before the first. */
    if (room > 0 && host_floor_ >= room)
        RAD_WARN("memory: memory.host-floor-mib keeps %s of host memory free and %s has %s: while "
                 "more than one model is configured, no model can pin host memory and every load "
                 "will be refused", humanb(host_floor_).c_str(),
                 room < host ? "the process's memory cgroup" : "the host", humanb(room).c_str());
    else if (fc_.host_floor_mib < kDefaultHostFloorMib)
        RAD_WARN("memory: the fleet keeps %s of host memory free beside what it pins "
                 "(memory.host-floor-mib, while more than one model is configured), below the "
                 "default %s; pinned memory cannot be reclaimed, so with too little free while "
                 "models swap the host can stop responding",
                 humanb(host_floor_).c_str(), humanb(kDefaultHostFloorMib * kMiB).c_str());
}

void Fleet::recompute_headroom_locked() {
    bool any = false;
    int64_t head = 0;
    for (const ModelEntry& e : fc_.models) {
        if (!e.cfg.given.count("--gpu-memory-mib")) {
            head = std::max(head, e.cfg.gpu_headroom_mib * kMiB);
            any = true;
        }
    }
    headroom_.store(any ? head : 96 * kMiB, std::memory_order_release);
}

const HwmonPaths& Fleet::hwmon_for(const std::string& sysfs) const {
    {
        std::lock_guard<std::mutex> lk(hwmon_mu_);
        if (const auto it = hwmon_cache_.find(sysfs); it != hwmon_cache_.end()) return it->second;
    }
    HwmonPaths probed = probe_hwmon_paths(sysfs);
    std::lock_guard<std::mutex> lk(hwmon_mu_);
    return hwmon_cache_.emplace(sysfs, std::move(probed)).first->second;
}

void Fleet::publish_view() {
    View v{ fc_.groups, fc_.disk_tier, fc_.path, fc_.load_timeout_ms, fc_.drain_timeout_ms,
            fc_.max_in_flight };
    std::lock_guard<std::mutex> lk(view_mu_);
    view_ = std::move(v);
}

Fleet::Model* Fleet::find(const std::string& name) {
    for (auto& m : models_)
        if (m->entry.name == name) return m.get();
    return nullptr;
}

void Fleet::demand(const std::string& name) {
    std::lock_guard<std::mutex> lk(mu_);
    if (std::find(demands_.begin(), demands_.end(), name) == demands_.end()) demands_.push_back(name);
    cv_.notify_all();
}

void Fleet::post(std::function<void(bool)> f) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!loop_stopped_) {
            cmds_.push_back(std::move(f));
            cv_.notify_all();
            return;
        }
    }
    f(false);
}

int64_t Fleet::free_on(int card) const {
    RadDeviceProps p{};
    if (rad_dev_props(card, &p) < 0) return 0;
    return p.vram_free;
}

int64_t Fleet::pending_on(int card) {
    int64_t n = 0;
    std::lock_guard<std::mutex> lk(mu_);
    for (const Reservation& r : reserved_) {
        const auto it = std::find(r.cards.begin(), r.cards.end(), card);
        if (r.claim <= 0 || it == r.cards.end()) continue;
        const int64_t extra = r.expert_extra.empty() ? 0 : r.expert_extra[it - r.cards.begin()];
        n += std::max<int64_t>(r.claim + extra -
                              (r.owner ? dev_owner_bytes(r.owner, card) : 0), 0);
    }
    /* A serving model's chunks still read from host memory are on their way back to this card,
     * unless they stay there until free memory takes them (in place, §7.5). */
    for (const auto& m : models_)
        if (m->engine && m->resident && !m->parked && !m->in_place)
            n += dev_page_live_bytes(m->engine->owner(), card);
    return n;
}

/* Read MemTotal from /proc/meminfo once (bytes), or -1 if unreadable. */
static int64_t fleet_mem_total_bytes() {
    static const int64_t cached = []() -> int64_t {
        FILE* f = std::fopen("/proc/meminfo", "r");
        if (!f) return -1;
        char buf[256];
        int64_t bytes = -1;
        while (std::fgets(buf, sizeof buf, f)) {
            long long kb = 0;
            if (std::sscanf(buf, "MemTotal: %lld kB", &kb) == 1 && kb > 0) {
                bytes = (int64_t)kb * 1024;
                break;
            }
        }
        std::fclose(f);
        return bytes;
    }();
    return cached;
}

/* What a card keeps free: its own reserve where memory.card-headroom-mib names it, else the
 * headroom every card keeps (or 1/8 of system RAM on integrated GPUs, matching single-engine
 * vram_budget's host reserve on unified memory). */
int64_t Fleet::headroom_on(int card) const {
    const auto it = card_headroom_mib_.find(card);
    if (it != card_headroom_mib_.end()) return it->second * kMiB;
    int64_t h = headroom_.load(std::memory_order_acquire);
    if (dev_integrated(card)) {
        const int64_t mem = fleet_mem_total_bytes();
        if (mem > 0) h = std::max(h, mem / 8);
    }
    return h;
}

int64_t Fleet::room_on(int card) {
    return std::max<int64_t>(free_on(card) - headroom_on(card) - pending_on(card), 0);
}

std::vector<CardRoom> Fleet::rooms() {
    std::vector<CardRoom> v;
    for (int c : cards_) v.push_back({ c, room_on(c) });
    return v;
}

bool Fleet::fits_free(const std::map<int, int64_t>& need) {
    for (const auto& [c, bytes] : need)
        if (bytes > room_on(c)) return false;
    return true;
}

int64_t Fleet::free_room(const std::vector<int>& cards) {
    int64_t n = INT64_MAX;
    for (int c : cards) n = std::min(n, room_on(c));
    return n == INT64_MAX ? 0 : n;
}

std::vector<Resident> Fleet::residents(const Model* except) {
    std::vector<Resident> v;
    const uint64_t now = rad_mono_ns();
    /* The Front's activity is read without mu_ held: the Front calls demand() under its own lock,
     * so taking the two the other way round could deadlock. */
    std::vector<server::Front::Activity> act(models_.size());
    for (size_t i = 0; i < models_.size(); ++i) act[i] = front_.activity(models_[i]->entry.name);
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < models_.size(); ++i) {
        const Model& m = *models_[i];
        if (&m == except || !m.engine || (!m.resident && !m.parked)) continue;
        if (m.op.load() != kIdle) continue;   /* busy with work of its own */
        const server::Front::Activity& a = act[i];
        Resident r;
        r.id = i;
        r.cards = m.cards;
        /* A parked model gives only what of it is still pageable on each card: the rest is small
         * allocations that leave only with the whole model (make_room's last resort). */
        const std::map<int, int64_t> mapped =
            m.parked ? dev_page_mapped_bytes(m.engine->owner()) : std::map<int, int64_t>{};
        for (int c : m.cards) {
            const auto it = mapped.find(c);
            /* Weights read in place are not on the card, and not owed to it. */
            const int64_t away = m.in_place ? dev_page_live_bytes(m.engine->owner(), c) : 0;
            r.charges.push_back(m.parked ? (it == mapped.end() ? 0 : it->second)
                                         : m.charge_on(c) + m.engine->flex_bytes() - away);
        }
        r.charge = r.charges.empty() ? 0 : r.charges[0];
        r.parked = m.parked;
        r.priority = m.entry.priority;
        r.pin = m.entry.pin;
        r.busy = a.leases > 0 || a.waiting > 0;
        r.keep = swap_held(m, a, except, now);
        r.idle_s = a.last_used_ns && now > a.last_used_ns ? (double)(now - a.last_used_ns) * 1e-9 : 0;
        r.restore_s = m.parked ? std::max(m.restore_s, 0.1) : (m.load_s > 0 ? m.load_s : 5.0);
        v.push_back(r);
    }
    /* A together group leaves as one (docs/MULTIMODEL.md §8.5). */
    for (const Group& g : fc_.groups) {
        if (g.kind != Group::Kind::Together) continue;
        std::vector<size_t> at;
        for (size_t i = 0; i < v.size(); ++i) {
            bool match = false;
            for (size_t id : unit_ids(v[i])) {
                if (std::find(g.members.begin(), g.members.end(), models_[id]->entry.name) !=
                    g.members.end()) {
                    match = true;
                    break;
                }
            }
            if (match) at.push_back(i);
        }
        if (at.size() < 2) continue;
        Resident u = v[at[0]];
        u.members.clear();
        u.charges.clear();
        u.cards.clear();
        std::map<int, int64_t> per;
        for (size_t i : at) {
            const Resident& r = v[i];
            const std::vector<size_t> ids = unit_ids(r);
            u.members.insert(u.members.end(), ids.begin(), ids.end());
            for (int c : r.cards) per[c] += r.gives(c);
            u.priority = std::max(u.priority, r.priority);
            u.pin = u.pin || r.pin;
            u.busy = u.busy || r.busy;
            u.keep = u.keep || r.keep;
            u.parked = u.parked && r.parked;
            u.idle_s = std::min(u.idle_s, r.idle_s);
            if (i != at[0]) u.restore_s += r.restore_s;
        }
        for (auto& [c, b] : per) { u.cards.push_back(c); u.charges.push_back(b); }
        for (size_t k = at.size(); k-- > 0;) v.erase(v.begin() + (long)at[k]);
        v.push_back(u);
    }
    return v;
}

void Fleet::keep_partners(const Model& m, std::vector<Resident>* res) const {
    const std::vector<std::string> partners = group_partners(m.entry.name, Group::Kind::Together);
    for (Resident& r : *res) {
        for (size_t id : unit_ids(r))
            if (std::find(partners.begin(), partners.end(), models_[id]->entry.name) != partners.end())
                r.keep = true;
    }
}

std::vector<std::string> Fleet::group_partners(const std::string& name, Group::Kind kind) const {
    std::vector<std::string> out;
    for (const Group& g : view().groups) {
        if (g.kind != kind) continue;
        if (std::find(g.members.begin(), g.members.end(), name) == g.members.end()) continue;
        for (const std::string& o : g.members)
            if (o != name && std::find(out.begin(), out.end(), o) == out.end()) out.push_back(o);
    }
    return out;
}

/* No other model can be resident on `cards` beside model `name`: each one that may be placed on
 * any of them (its models.NAME.cards, else the auto-placement pool) is an exclusive partner of
 * it. Read from the current config snapshot. */
bool Fleet::cards_to_itself(const std::string& name, const std::vector<int>& cards) const {
    const auto& snap = view();
    std::vector<std::string> excl;
    for (const Group& g : snap.groups)
        if (g.kind == Group::Kind::Exclusive &&
            std::find(g.members.begin(), g.members.end(), name) != g.members.end())
            excl.insert(excl.end(), g.members.begin(), g.members.end());
    for (const ModelEntry& e : fc_.models) {
        if (e.name == name || std::find(excl.begin(), excl.end(), e.name) != excl.end()) continue;
        for (int c : e.cards.empty() ? default_cards() : e.cards)
            if (std::find(cards.begin(), cards.end(), c) != cards.end()) return false;
    }
    return true;
}

std::vector<size_t> Fleet::exclusive_victims(const Model& m) {
    std::vector<size_t> forced;
    std::lock_guard<std::mutex> lk(mu_);
    for (const std::string& p : group_partners(m.entry.name, Group::Kind::Exclusive))
        for (size_t i = 0; i < models_.size(); ++i)
            if (models_[i]->entry.name == p && models_[i]->engine && !models_[i]->parked)
                forced.push_back(i);
    return forced;
}

bool Fleet::exclusive_partner_yields(const Model& m, std::string* who) {
    auto has_reservation = [&](const Model* target) {
        std::lock_guard<std::mutex> lk(mu_);
        for (const Reservation& r : reserved_)
            if (r.m == target && r.claim > 0) return true;
        return false;
    };
    const bool m_committed = m.starting.load() || m.pools_held.load() > 0 || has_reservation(&m);
    for (const std::string& p : group_partners(m.entry.name, Group::Kind::Exclusive)) {
        Model* pm = find(p);
        if (!pm || pm == &m) continue;
        const int pop = pm->op.load();
        if (pop != kLoad && pop != kRestore) continue;
        const bool pm_committed =
            pm->starting.load() || pm->pools_held.load() > 0 || has_reservation(pm);
        const bool m_yields = (pm_committed && !m_committed) ||
            (pm_committed == m_committed &&
             (m.entry.priority < pm->entry.priority ||
              (m.entry.priority == pm->entry.priority && m.entry.name > pm->entry.name)));
        if (m_yields) {
            if (who) *who = p;
            return true;
        }
    }
    return false;
}

bool Fleet::choose_cards(Model& m, const Config& cfg, std::vector<int>* out, std::string* why) {
    const int tp = std::max(cfg.tp, 1);
    const std::vector<int>& may = cards_of(m);
    if (tp > (int)may.size()) {
        *why = "tp " + std::to_string(tp) + " needs " + std::to_string(tp) + " cards; " +
               std::to_string(may.size()) + " are available";
        return false;
    }
    /* An engine's TP ranks must all share one GPU family: partition candidate cards by family
     * (gfx1200 + gfx1201 count as one) and consider only groups with at least `tp` cards. */
    std::vector<std::vector<int>> groups = group_by_arch(may);
    groups.erase(std::remove_if(groups.begin(), groups.end(),
                                [tp](const std::vector<int>& g) { return (int)g.size() < tp; }),
                 groups.end());
    if (groups.empty()) {
        *why = "tp " + std::to_string(tp) + " needs " + std::to_string(tp) +
               " cards of one GPU family; no available family has enough";
        return false;
    }
    if (!use_broker()) {
        out->assign(groups.front().begin(), groups.front().begin() + tp);
        return true;
    }
    /* The room plan and the fallback below see only cards of one GPU family within what this
     * model may use, so a model is never planned onto another card or split across families. */
    const std::vector<CardRoom> all_rooms = rooms();
    const int64_t guess = first_guess(m.claim, cfg);
    std::vector<Resident> res = residents(&m);
    keep_partners(m, &res);
    const std::vector<size_t> forced = exclusive_victims(m);

    bool have_plan = false;
    RoomPlan best_plan;
    int best_prefer_hits = -1;
    for (const std::vector<int>& grp : groups) {
        std::vector<CardRoom> open;
        for (const CardRoom& c : all_rooms)
            if (std::find(grp.begin(), grp.end(), c.card) != grp.end()) open.push_back(c);
        if ((int)open.size() < tp) continue;
        int64_t grp_guess = guess;
        if (m.claim == 0) {
            if (const int64_t smallest = smallest_card(grp); smallest != INT64_MAX)
                grp_guess = std::min(grp_guess, smallest / 10 * 9);
        }
        RoomPlan plan;
        std::string w;
        if (!plan_room(open, res, tp, grp_guess, m.entry.priority, forced, m.last_cards, nullptr,
                       &plan, &w))
            continue;
        int hits = 0;
        for (int c : plan.cards)
            if (std::find(m.last_cards.begin(), m.last_cards.end(), c) != m.last_cards.end())
                ++hits;
        if (!have_plan || plan.displaced < best_plan.displaced ||
            (plan.displaced == best_plan.displaced &&
             (hits > best_prefer_hits ||
              (hits == best_prefer_hits && plan.cards < best_plan.cards)))) {
            have_plan = true;
            best_plan = std::move(plan);
            best_prefer_hits = hits;
        }
    }
    if (have_plan) {
        *out = best_plan.cards;
        return true;
    }

    /* Fallback when plan_room could not fit any group: pick the homogeneous group whose `tp`
     * roomiest cards have the largest bottleneck room. */
    bool have_fallback = false;
    int64_t best_bottleneck = INT64_MIN;
    std::vector<int> best_cards;
    for (const std::vector<int>& grp : groups) {
        std::vector<std::pair<int64_t, int>> by;
        for (const CardRoom& c : all_rooms) {
            if (std::find(grp.begin(), grp.end(), c.card) == grp.end()) continue;
            int64_t room = c.free;
            for (const Resident& r : res)
                if (!r.pin && !r.keep && r.priority <= m.entry.priority) room += r.gives(c.card);
            by.push_back({ -room, c.card });
        }
        if ((int)by.size() < tp) continue;
        std::sort(by.begin(), by.end());
        const int64_t bottleneck = -by[(size_t)(tp - 1)].first;
        std::vector<int> cand;
        cand.reserve((size_t)tp);
        for (int i = 0; i < tp; ++i) cand.push_back(by[(size_t)i].second);
        std::sort(cand.begin(), cand.end());
        if (!have_fallback || bottleneck > best_bottleneck ||
            (bottleneck == best_bottleneck && cand < best_cards)) {
            have_fallback = true;
            best_bottleneck = bottleneck;
            best_cards = std::move(cand);
        }
    }
    if (!have_fallback) {
        *why = "no homogeneous card group has " + std::to_string(tp) + " cards";
        return false;
    }
    *out = std::move(best_cards);
    return true;
}

/* Memory a cache or an expert slab may grow into: what the card has free past the headroom, the
 * loads in flight and a margin for what engines allocate on first use. Nothing while a model
 * loads, comes back or waits for room. */
int64_t Fleet::flex_room(const std::vector<int>& cards) {
    if (loads_in_flight_.load(std::memory_order_acquire) > 0) return 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& m : models_)
            if (m->waiting.load(std::memory_order_acquire)) return 0;
    }
    int64_t room = INT64_MAX;
    for (int c : cards)
        room = std::min(room, free_on(c) - (headroom_on(c) + 512 * kMiB) - pending_on(c));
    return room == INT64_MAX ? 0 : std::max<int64_t>(room, 0);
}

bool Fleet::flex_grow(const std::vector<int>& cards, int64_t bytes) {
    std::lock_guard<std::mutex> lk(flex_mu_);
    if (bytes <= 0 || cards.empty()) return false;
    if (loads_in_flight_.load(std::memory_order_acquire) > 0) return false;
    {
        std::lock_guard<std::mutex> mlk(mu_);
        for (auto& m : models_)
            if (m->waiting.load(std::memory_order_acquire)) return false;
    }
    for (int c : cards) {
        const auto it = flex_pending_.find(c);
        const int64_t pending = it != flex_pending_.end() ? it->second : 0;
        const int64_t avail = free_on(c) - (headroom_on(c) + 512 * kMiB) - pending_on(c) - pending;
        if (avail < bytes) return false;
    }
    for (int c : cards) flex_pending_[c] += bytes;
    flex_landing_.fetch_add(1, std::memory_order_acq_rel);
    return true;
}

void Fleet::flex_done() {
    if (flex_landing_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lk(flex_mu_);
        if (flex_landing_.load(std::memory_order_acquire) == 0) flex_pending_.clear();
    }
}

/* A load or restore, its in-flight count raised (flex_room refuses from then on): growth granted
 * before that is still being backed, and the free memory the room plan reads does not show it yet.
 * The lock orders this after any grant under way; a grant after it sees the count and refuses. */
void Fleet::settle_flex() {
    { std::lock_guard<std::mutex> lk(flex_mu_); }
    const auto t0 = std::chrono::steady_clock::now();
    while (flex_landing_.load(std::memory_order_acquire) > 0 && secs_since(t0) < 2.0)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

/* ------------------------------------------------------------------ room */

void Fleet::wait_pages(const std::map<int, int64_t>& before, const std::map<int, int64_t>& expect) {
    /* The driver returns a freed buffer's pages once its fences have signalled, on a worker of
     * its own, so the card's free figure trails the frees by up to a second or so. The next
     * decision reads that figure, so wait for nine tenths of what each card gave (at most two
     * seconds). Only cards that gave a paging chunk or more are waited on: another model's
     * allocation lowers the free figure of a card this one gave nothing on, and that never comes
     * back, and the few MiB a fully parked model still held (16 MiB of Hunyuan3D-2's 5 GiB) are
     * within what the others move the figure by, so waiting for them ran out the two seconds. */
    constexpr int64_t kWorthWaiting = (int64_t)64 << 20;
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        bool back = true;
        for (auto& [c, e] : expect) {
            const auto it = before.find(c);
            if (e >= kWorthWaiting && it != before.end() && free_on(c) < it->second + e * 9 / 10)
                back = false;
        }
        if (back || secs_since(t0) > 2.0) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

/* The spare device memory the backend kept from parks on `cards` (it counts as free) back to the
 * driver, and the free figure waited for as after a park. Before a fresh load, whose runtime
 * allocates outside the elastic calls, and after a page-in, which took what it could use. */
void Fleet::trim_spares(const std::vector<int>& cards) {
    std::map<int, int64_t> before, gave;
    for (int c : cards) {
        const int64_t f = free_on(c);
        const int64_t g = dev_vmem_trim(c);
        if (g > 0) { before[c] = f - g; gave[c] = g; }
    }
    if (!gave.empty()) wait_pages(before, gave);
}

/* Top up the chosen cards' queue reserves under room_mu_, after making room for the load
 * and before the engine takes it. */
void Fleet::reopen_queues(const std::vector<int>& cards) {
    if (fc_.models.size() < 2) return;
    for (int c : cards) {
        int open = 0, idle = 0;
        dev_stream_counts(c, &open, &idle);
        const CardQueueLimits lim = queue_limits(c);
        int more = std::min(lim.reserve - idle, lim.cap - open);
        more = (int)std::min<int64_t>(more, room_on(c) / kQueueBytes);
        if (more <= 0) continue;
        const int n = open_queues(c, more, idle);
        if (n > 0)
            RAD_INFO("fleet: card %d: %d queue(s) opened ahead of its next streams (%d open now)",
                     c, n, open + n);
    }
}

/* Whether an op of a model's can put work on a card it is not already on. Only a load or a
 * restore chooses cards, and while either is in flight the cards it chose are not yet known, so
 * both answer for every card. A park, an unload, a yield, a fill or a promote works on the cards
 * the model already holds. */
bool Fleet::op_may_place(int op) {
    return op == kLoad || op == kRestore;
}

/* Placements in flight answer for every card until their ranks are known. Other operations
 * block only their own cards. A parked engine can spare excess queues, but still owns its
 * recorded passes and needs a reserve to restore. */
Fleet::CardUse Fleet::card_use(int c, const Model* but) const {
    std::lock_guard<std::mutex> lk(mu_);
    CardUse use = CardUse::Empty;
    for (const auto& o : models_) {
        if (o.get() == but) continue;
        if (o->starting.load()) return CardUse::InFlight;
        const bool near = o->cards.empty() ||
                          std::find(o->cards.begin(), o->cards.end(), c) != o->cards.end();
        if (const int op = o->op.load(); op != kIdle && (op_may_place(op) || near))
            return CardUse::InFlight;
        if (o->engine && near) {
            if (!o->parked) return CardUse::Resident;
            use = CardUse::Parked;
        }
    }
    return use;
}

/* Under room_mu_ from the ownership check through the trim. A new resident takes over the
 * reserve and will reclaim it on its own departure. Only transient blockers need a retry. */
bool Fleet::reclaim_card(int c, const Model* departing) {
    switch (card_use(c, departing)) {
    case CardUse::InFlight: return false;
    case CardUse::Resident: return true;
    case CardUse::Parked:
        (void)dev_stream_trim(c, queue_limits(c).keep);
        return true;
    case CardUse::Empty: return dev_trim_idle(c);
    }
    return false;
}

void Fleet::reclaim_cards(const Model& departing, const std::vector<int>& cards) {
    std::lock_guard<std::recursive_mutex> room(room_mu_);
    for (int c : cards) {
        if (reclaim_card(c, &departing)) pending_reclaim_.erase(c);
        else pending_reclaim_.insert(c);
    }
}

void Fleet::reclaim_tick() {
    std::unique_lock<std::recursive_mutex> room(room_mu_, std::try_to_lock);
    if (!room.owns_lock()) return;
    for (auto it = pending_reclaim_.begin(); it != pending_reclaim_.end();) {
        if (reclaim_card(*it, nullptr)) it = pending_reclaim_.erase(it);
        else ++it;
    }
}

/* The last thing `m` can be given on the cards it is short on: their kept queues, closed down to
 * kKeepQueues; the number closed. MiniMax-H3 takes 29.2 GiB of a 31.9 GiB card and its plugin
 * 1.4 GiB more, so with eight kept queues on the card and what earlier models left behind there
 * it was refused although every other model had unloaded for it. Closing a queue beside a busy
 * one can reset the card (core/device/aql.cpp, g_spare), so only where `m` is the one model that
 * could launch there, and it is stopped at its grant; the device refuses while any queue of the
 * card holds a packet. The next load opens them again (reopen_queues). */
int Fleet::close_idle_queues(const Model& m, const std::map<int, int64_t>& need) {
    std::lock_guard<std::recursive_mutex> room(room_mu_);
    int n = 0;
    std::vector<int> closed;
    for (auto& [c, bytes] : need) {
        if (room_on(c) >= bytes || !card_quiet(c, &m)) continue;
        int k = dev_stream_trim(c, queue_limits(c).keep);
        if (room_on(c) < bytes && card_empty(c, &m))
            k += dev_stream_trim(c, 0);
        if (k > 0) {
            n += k;
            closed.push_back(c);
        }
    }
    if (n > 0)
        RAD_INFO("model %s: %d kept queue(s) closed on card(s) %s for the room they held (%s)",
                 m.entry.name.c_str(), n, cards_str(closed).c_str(),
                 humanb((int64_t)n * kQueueBytes).c_str());
    return n;
}

/* Card `c`'s kept queues, closed down to `keep` while nothing can launch on it; the number
 * closed, over `cards`. `m` is the model that just left (it answers for nothing on them). */
int Fleet::trim_quiet_queues(Model& m, const std::vector<int>& cards, int keep, const char* why) {
    std::lock_guard<std::recursive_mutex> room(room_mu_);
    int n = 0;
    int kept_max = 0;
    std::vector<int> closed;
    for (int c : cards)
        if (card_quiet(c, &m)) {
            const int target = keep < 0 ? queue_limits(c).keep : keep;
            const int k = dev_stream_trim(c, target);
            if (k > 0) {
                n += k;
                kept_max = std::max(kept_max, target);
                closed.push_back(c);
            }
        }
    if (n > 0)
        RAD_INFO("model %s: %s, %d kept queue(s) closed on card(s) %s (%s of the cards left free, "
                 "%d kept for the next streams)",
                 m.entry.name.c_str(), why, n, cards_str(closed).c_str(),
                 humanb((int64_t)n * kQueueBytes).c_str(), kept_max);
    return n;
}

static std::map<int, int64_t> parked_need_bytes(const Engine* e, bool live = false) {
    if (!e) return {};
    std::map<int, int64_t> out = dev_page_out_bytes(e->owner(), live);
    for (const auto& [c, b] : e->parked_ar_bytes()) out[c] += b;
    return out;
}
void Fleet::refresh_out(Model& m) {
    std::map<int, int64_t> out = parked_need_bytes(m.engine.get());
    std::lock_guard<std::mutex> lk(mu_);
    m.out = out;
}

/* Two passes. The experts' flex of any model goes first, whatever its priority: it grew into
 * memory nobody held, and giving it back is an address change for each unit (§6.7). Then the
 * caches' flex of models of no higher priority, as §6.4 orders it. */
void Fleet::reclaim_flex(const Model& m, const std::map<int, int64_t>& need) {
    auto short_by = [&] {
        int64_t sh = 0;
        for (auto& [c, n] : need) sh = std::max(sh, n - room_on(c));
        return sh;
    };
    int64_t sh = short_by();
    for (int pass = 0; pass < 2 && sh > 0; ++pass) {
        const bool experts = pass == 0;
        struct Cand { Model* m; int priority; int leases; };
        std::vector<Cand> c;
        for (auto& mp : models_) {
            Model& o = *mp;
            if (&o == &m || o.op.load() != kIdle || !o.engine || o.parked || !o.resident) continue;
            if (experts ? o.engine->expert_flex_bytes() <= 0
                        : o.entry.priority > m.entry.priority || o.engine->flex_bytes() <= 0)
                continue;
            if (touches(o.cards, need))
                c.push_back(Cand{ &o, o.entry.priority, (int)front_.activity(o.entry.name).leases });
        }
        std::sort(c.begin(), c.end(), [](const Cand& a, const Cand& b) {
            if (a.priority != b.priority) return a.priority < b.priority;
            return a.leases < b.leases;
        });
        for (const Cand& item : c) {
            Model* o = item.m;
            if (sh <= 0) break;
            const bool preempt = !experts && o->entry.priority < m.entry.priority;
            const int64_t got = o->engine->flex_release(sh, preempt, 10000, /*kv=*/!experts);
            if (got < 0) {
                RAD_WARN("model %s: flex recall failed; no released memory is credited: %s",
                         o->entry.name.c_str(), rad_strerror((int)got));
                continue;
            }
            if (got > 0) {
                RAD_INFO("model %s: gave back %s of its %s flex for %s", o->entry.name.c_str(),
                         humanb(got).c_str(), experts ? "experts'" : "cache's", m.entry.name.c_str());
                for (int i = 0; i < 100 && short_by() > sh - got * 9 / 10; ++i)
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            sh = short_by();
        }
    }
}

/* `need` bytes free on each card of the map for `m`: flex first, then the policy's models leave,
 * each only as much as is still missing (docs/MULTIMODEL.md §7: partial parking). */
int Fleet::make_room(Model& m, const std::map<int, int64_t>& need, std::string* why,
                     int64_t min_floor) {
    std::lock_guard<std::recursive_mutex> room(room_mu_);
    reclaim_flex(m, need);
    std::vector<int> cards;
    int64_t worst = 0;
    for (auto& [c, n] : need) { cards.push_back(c); worst = std::max(worst, n); }
    auto shortfall = [&] {
        std::map<int, int64_t> sh;
        for (const auto& [c, n] : need) {
            const int64_t s = n - room_on(c);
            if (s > 0) sh[c] = s;
        }
        return sh;
    };
    /* If an exclusive partner is currently loading or restoring, wait for it rather than racing
     * both onto the cards simultaneously. */
    std::string partner;
    if (exclusive_partner_yields(m, &partner)) {
        *why = "exclusive partner '" + partner + "' is currently loading";
        return RAD_E_NOMEM;
    }
    std::vector<size_t> forced = exclusive_victims(m);
    /* A warm load (§8.6) displaces only other warm models: a model a request has used stays. */
    const bool warm = m.warm.load();
    if (warm)
        for (size_t v : forced)
            if (!models_[v]->warm.load()) {
                *why = models_[v]->entry.name + " is in use and shares an exclusive group with it";
                return RAD_E_NOMEM;
            }
    /* Before evicting any working model, refuse immediately if any target card's physical capacity
     * minus headroom cannot hold its requested claim even when completely empty. */
    auto card_cap = [&](int c) -> int64_t {
        auto it = inventory_.find(c);
        if (it != inventory_.end() && it->second.vram > 0) return it->second.vram;
        RadDeviceProps p{};
        if (rad_dev_props(c, &p) == RAD_OK && p.vram_bytes > 0) return p.vram_bytes;
        return 0;
    };
    for (const auto& [c, n] : need) {
        const int64_t floor_n = min_floor > 0 ? std::min(n, min_floor) : n;
        const int64_t cap = card_cap(c);
        if (cap > 0) {
            const int64_t avail_cap = std::max<int64_t>(cap - headroom_on(c), 0);
            if (avail_cap < floor_n) {
                *why = "it needs " + std::to_string((floor_n + kMiB - 1) / kMiB) + " MiB on card " +
                       std::to_string(c) + " and at most " +
                       std::to_string(avail_cap / kMiB) +
                       " MiB can be made free there even after evicting every eligible model";
                return RAD_E_NOMEM;
            }
        }
    }
    bool emptying = false;
    for (int attempt = 0; attempt < 6; ++attempt) {
        std::map<int, int64_t> sh = shortfall();
        if (sh.empty() && forced.empty()) return RAD_OK;
        std::vector<Resident> res = residents(&m);
        keep_partners(m, &res);
        if (warm)
            for (Resident& r : res)
                for (size_t id : unit_ids(r))
                    if (!models_[id]->warm.load()) r.keep = true;
        RoomPlan plan;
        std::string w;
        if (!plan_room(rooms(), res, (int)cards.size(), worst, m.entry.priority, forced, {}, &cards,
                       &plan, &w, &need)) {
            std::string staying;
            for (const Resident& r : res) {
                const auto ids = unit_ids(r);
                const bool is_forced = std::any_of(ids.begin(), ids.end(), [&](size_t id) {
                    return std::find(forced.begin(), forced.end(), id) != forced.end();
                });
                if ((touches(r.cards, need) || is_forced) &&
                    (r.pin || r.keep || r.priority > m.entry.priority))
                    staying += (staying.empty() ? "" : ", ") + models_[r.id]->entry.name;
            }
            *why = "it needs " + std::to_string((worst + kMiB - 1) / kMiB) + " MiB on card(s) " +
                   cards_str(cards) + " and that much cannot be made free there" +
                   (staying.empty() ? std::string() : "; staying: " + staying);
            /* By the ledger the models that may leave do not hold enough. A model also holds
             * memory the ledger does not give it back for (what a park leaves of it on the card,
             * its plugin's own buffers), which comes free only when it unloads: a model that
             * needs nearly all of its cards, MiniMax-H3's 29.2 GiB of 31.9, was refused beside
             * ten parked models that held under a GiB each. With nothing staying, every model on
             * these cards parks and the last resort below unloads them before the demand fails.
             * For a warm load nothing stays only when every model here is itself warm (the rest
             * are kept above), so it takes the same step over them. */
            bool other_reserved = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (const Reservation& r : reserved_)
                    if (r.m != &m && r.claim > 0 && (r.cards.empty() || touches(r.cards, need))) {
                        other_reserved = true;
                        break;
                    }
            }
            if (!staying.empty() || other_reserved || passing_on(m, need) == 2) return RAD_E_NOMEM;
            /* Upper-bound check before destructively emptying working models: if a card's current
             * room plus every evictable model's bytes and idle kept queues (capped by card capacity
             * minus headroom) still falls short of need[c], evicting working models cannot make the
             * request fit, so refuse immediately without disturbing resident models. */
            const auto together_m = group_partners(m.entry.name, Group::Kind::Together);
            for (const auto& [c, n] : need) {
                int64_t max_avail = room_on(c);
                std::vector<std::pair<int, int64_t>> evictable;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    for (const auto& mp : models_) {
                        const Model& o = *mp;
                        if (&o == &m || !o.engine) continue;
                        if (o.pinned.load(std::memory_order_acquire) ||
                            o.entry.priority > m.entry.priority ||
                            (warm && !o.warm.load()) ||
                            std::find(together_m.begin(), together_m.end(), o.entry.name) !=
                                together_m.end())
                            continue;
                        if (std::find(o.cards.begin(), o.cards.end(), c) == o.cards.end()) continue;
                        int64_t ledger_b = o.charge_on(c);
                        if (o.parked) {
                            const auto oit = o.out.find(c);
                            ledger_b = std::max<int64_t>(
                                ledger_b - (oit == o.out.end() ? 0 : oit->second), 0);
                        }
                        evictable.emplace_back(o.engine->owner(), ledger_b);
                    }
                }
                for (const auto& [owner, ledger_b] : evictable)
                    max_avail += std::max<int64_t>(dev_owner_bytes(owner, c), ledger_b);
                int q_open = 0, q_idle = 0;
                dev_stream_counts(c, &q_open, &q_idle);
                const int q_reclaim = std::max(q_open, q_idle);
                if (q_reclaim > 0) max_avail += (int64_t)q_reclaim * kQueueBytes;
                const int64_t cap = card_cap(c);
                if (cap > 0)
                    max_avail = std::min(max_avail, std::max<int64_t>(cap - headroom_on(c), 0));
                const int64_t floor_n = min_floor > 0 ? std::min(n, min_floor) : n;
                if (max_avail < floor_n) {
                    *why = "it needs " + std::to_string((floor_n + kMiB - 1) / kMiB) +
                           " MiB on card " + std::to_string(c) + " and at most " +
                           std::to_string(max_avail / kMiB) +
                           " MiB can be made free there even after evicting every eligible model";
                    return RAD_E_NOMEM;
                }
            }
            for (const Resident& r : res) {
                const auto ids = unit_ids(r);
                const bool must = std::any_of(ids.begin(), ids.end(), [&](size_t id) {
                    return std::find(forced.begin(), forced.end(), id) != forced.end();
                });
                const bool touches_unit = must || touches(r.cards, need);
                for (size_t id : ids) {
                    Model& victim = *models_[id];
                    int expect = kIdle;
                    if (!victim.op.compare_exchange_strong(expect, kEvict)) continue;
                    if (victim.engine && !victim.parked && touches_unit)
                        (void)take_from(victim, {}, "making room for " + m.entry.name);
                    victim.op.store(kIdle);
                }
            }
            emptying = true;
            break;
        }
        bool moved = false;
        std::vector<std::string> evicted_together;
        for (size_t v : plan.victims) {
            Model& victim = *models_[v];
            const bool must = std::find(forced.begin(), forced.end(), v) != forced.end();
            const bool partner_evicted =
                std::find(evicted_together.begin(), evicted_together.end(), victim.entry.name) !=
                evicted_together.end();
            sh = shortfall();
            if (sh.empty() && !must && !partner_evicted) break;
            /* What it gives: the shortfall on its cards, a little over so the next decision is not
             * a granule short; all of it when an exclusive group or together-group eviction sends it away. */
            std::map<int, int64_t> want;
            if (!must && !partner_evicted)
                for (int c : victim.cards)
                    if (sh.count(c)) want[c] = sh[c] + 256 * kMiB;
            int expect = kIdle;
            if (!victim.op.compare_exchange_strong(expect, kEvict)) continue;
            std::string why_evict = "making room for " + m.entry.name;
            if (must) {
                for (const Group& g : view().groups) {
                    if (g.kind != Group::Kind::Exclusive) continue;
                    const bool has_m = std::find(g.members.begin(), g.members.end(), m.entry.name) != g.members.end();
                    const bool has_v = std::find(g.members.begin(), g.members.end(), victim.entry.name) != g.members.end();
                    if (has_m && has_v) {
                        why_evict = "exclusive group '" + g.name + "' with " + m.entry.name;
                        break;
                    }
                }
            }
            const bool took = take_from(victim, want, why_evict);
            moved = took || moved;
            if (took) {
                for (const std::string& p : group_partners(victim.entry.name, Group::Kind::Together))
                    evicted_together.push_back(p);
            }
            victim.op.store(kIdle);
        }
        forced = exclusive_victims(m);
        if (!moved) break;   /* nobody could give more: the last resort below */
    }
    /* Last resort: parked models on these cards unload (what stays of them on the card is all that
     * is left to free), longest parked first. Never unload pinned models or together: partners. */
    const auto together = group_partners(m.entry.name, Group::Kind::Together);
    std::vector<Model*> parked;
    for (auto& mp : models_) {
        Model& o = *mp;
        if (&o == &m || o.op.load() != kIdle || !o.engine || !o.parked ||
            o.entry.priority > m.entry.priority || o.pinned.load(std::memory_order_acquire) ||
            std::find(together.begin(), together.end(), o.entry.name) != together.end())
            continue;
        if (touches(o.cards, need)) parked.push_back(&o);
    }
    /* A warm load unloads only parked models the warm-up brought in and no request has named:
     * one loaded later in the file, parked in part to make room for this one, would otherwise
     * leave the first model of the file cold. */
    if (warm)
        parked.erase(std::remove_if(parked.begin(), parked.end(),
                                    [](Model* o) { return !o->warm.load(); }),
                     parked.end());
    std::sort(parked.begin(), parked.end(), [](Model* a, Model* b) { return a->parked_ns < b->parked_ns; });
    /* Only if what they still hold closes the gap: unloading them for less loses their copies
     * and frees nothing that matters (another model's room is what is missing). When the cards
     * are being emptied the ledger has already said it cannot tell. */
    if (!emptying) {
        const std::map<int, int64_t> sh = shortfall();
        for (auto& [c, n] : sh) {
            int64_t gives = 0;
            for (Model* o : parked) {
                if (std::find(o->cards.begin(), o->cards.end(), c) == o->cards.end()) continue;
                const auto it = o->out.find(c);
                gives += std::max<int64_t>(o->charge_on(c) - (it == o->out.end() ? 0 : it->second), 0);
            }
            if (gives < n) parked.clear();
        }
    }
    for (Model* o : parked) {
        if (shortfall().empty()) break;
        int expect = kIdle;
        if (!o->op.compare_exchange_strong(expect, kUnload)) continue;
        unload(*o, 0, "making room for " + m.entry.name);
        o->op.store(kIdle);
    }
    forced = exclusive_victims(m);
    if (shortfall().empty() && forced.empty()) return RAD_OK;
    *why = !forced.empty()
        ? "an exclusive group partner of " + m.entry.name + " could not be evicted"
        : "the models that may leave did not free enough on card(s) " + cards_str(cards);
    return RAD_E_NOMEM;
}

bool Fleet::in_quantum(const Model& m, const server::Front::Activity& a, uint64_t now) const {
    if (m.parked || !m.resident || !m.engine || m.pinned.load(std::memory_order_acquire)) return false;
    /* A job with no open request (a video) cannot be parked mid-way, and unloading throws away
     * what it has done, minutes of work: the model stays until the job ends. */
    if (m.engine->background_jobs() > 0) return true;
    if (a.leases <= 0 && a.waiting <= 0) return false;
    const double back = m.restore_s > 0 ? m.restore_s : (m.load_s > 0 ? m.load_s : 5.0);
    const double q = std::min(30.0, std::max(5.0, 4.0 * back));
    return now > m.on_ns && (double)(now - m.on_ns) * 1e-9 < q;
}

bool Fleet::swap_held(const Model& m, const server::Front::Activity& a, const Model* waiter, uint64_t now) const {
    if (in_quantum(m, a, now)) return true;
    if (fc_.swap_hold_ms <= 0 || !waiter || m.parked || !m.resident || !m.engine ||
        m.pinned.load(std::memory_order_acquire))
        return false;
    if (a.leases <= 0 && a.waiting <= 0) return false;
    /* `since == 0` occurs during card selection (choose_cards) before a load wait begins;
     * `since > now` handles a clock started after `now` was captured. */
    const uint64_t since = waiter->wait_since_ns.load(std::memory_order_relaxed);
    return since == 0 || since > now || (now - since) / 1000000ull < (uint64_t)fc_.swap_hold_ms;
}

int Fleet::passing_on(const Model& m, const std::map<int, int64_t>& need) {
    /* The exclusive partner it gives way to is passing: it waits for that load to be in, however
     * long, rather than start beside it. A partner's load that gives way to it waits for it and is
     * not. Once it starts, its grant waits as before. */
    if (!m.starting.load() && exclusive_partner_yields(m)) return 2;
    const uint64_t now = rad_mono_ns();
    std::vector<server::Front::Activity> act(models_.size());
    for (size_t i = 0; i < models_.size(); ++i) act[i] = front_.activity(models_[i]->entry.name);
    std::lock_guard<std::mutex> lk(mu_);
    /* A model with no cards yet is loading and may land on any. */
    auto near = [&](const std::vector<int>& cards) {
        return cards.empty() || touches(cards, need);
    };
    const std::vector<std::string> excl = group_partners(m.entry.name, Group::Kind::Exclusive);
    bool waiters = false;
    for (auto& o : models_) {
        if (o.get() == &m || o->op.load() == kIdle || o->starting.load() || !near(o->cards)) continue;
        if (o->op.load() == kLoad &&
            std::find(excl.begin(), excl.end(), o->entry.name) != excl.end())
            continue;
        if (o->waiting.load() || o->waiting_host.load()) waiters = true;
        else return 2;
    }
    for (size_t i = 0; i < models_.size(); ++i)
        if (models_[i].get() != &m && near(models_[i]->cards) && swap_held(*models_[i], act[i], &m, now))
            return 2;
    for (const Reservation& r : reserved_)
        if (r.m != &m && r.claim > 0 && !r.m->starting.load() && near(r.cards)) return 2;
    return waiters ? 1 : 0;
}

int Fleet::make_room_waiting(Model& m, const std::map<int, int64_t>& need, std::string* why,
                             const std::function<void()>& commit, int64_t max_ms,
                             const std::function<bool()>& fallback, bool settle,
                             int64_t min_floor) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto until = t0 + std::chrono::milliseconds(
        max_ms >= 0 ? std::min<int64_t>(max_ms, fc_.load_timeout_ms) : fc_.load_timeout_ms);
    auto still_since = t0;
    bool said = false, closed_queues = false;
    const Raised flag(m.waiting);
    const WaitClock wait_clock(m.wait_since_ns);
    /* The cards' free figures at the last look. Memory a model gave back is counted free only as
     * the driver's wipe reaches it, some GiB a second: after the tens of GiB a large model's
     * room takes (every other model unloaded for MiniMax-H3) the figure rises for longer than
     * the three seconds below, and a demand that gave up then was refused room that was on its
     * way. A figure still rising is something passing. */
    std::map<int, int64_t> free_was;
    for (auto& [c, n] : need) free_was[c] = free_on(c);
    /* The fallback (cap on an empty card) and a `settle` commit size the claim by the cards' free
     * room, so wait until the free figure stops rising for 250 ms before committing or capping. */
    auto rose = t0 - std::chrono::seconds(1);
    std::chrono::steady_clock::time_point held{};
    std::map<int, int64_t> free_last = free_was;
    for (;;) {
        if (stop_here(m)) {
            *why = "its load was cancelled";
            return RAD_E_NOMEM;
        }
        int rc;
        bool hold = false;
        {
            std::lock_guard<std::recursive_mutex> room(room_mu_);
            auto look = [&] {
                const auto now = std::chrono::steady_clock::now();
                for (auto& [c, f] : free_last) {
                    const int64_t n = free_on(c);
                    if (n > f + 16 * kMiB) {
                        rose = now;
                        f = n;
                    } else if (n < f) {
                        f = n;
                    }
                }
                return now;
            };
            (void)look();
            rc = make_room(m, need, why, min_floor);
            const auto now = look();
            bool still = max_ms == 0 || g_stop.load() || stop_here(m) ||
                         now - rose >= std::chrono::milliseconds(250) ||
                         now + std::chrono::milliseconds(100) > until;
            if (!still && rc >= 0 && settle) {
                if (held == std::chrono::steady_clock::time_point{}) held = now;
                still = now - held >= std::chrono::seconds(2);
            }
            if (rc >= 0 && settle && !still) hold = true;
            else if (rc >= 0 && commit) commit();
            else if (rc < 0 && fallback && still && fallback()) rc = RAD_OK;
        }
        if (hold) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }
        if (rc >= 0 || g_stop.load() || std::chrono::steady_clock::now() > until) return rc;
        for (auto& [c, was] : free_was) {
            const int64_t f = free_on(c);
            if (f > was + 16 * kMiB) {
                still_since = std::chrono::steady_clock::now();
                was = f;
            } else if (f < was) {
                was = f;
            }
        }
        /* Nothing passing there: the residents cannot give it room. The fleet changes from one
         * moment to the next under load (a request ends, a quantum runs out), so that has to hold
         * for a few seconds before the demand fails. Only other models waiting for room: they may
         * be waiting on this one, and one of them gets room as the others' work ends, so that is
         * given a while to sort itself out, not the whole timeout. */
        const int p = passing_on(m, need);
        const auto now = std::chrono::steady_clock::now();
        if (p != 0) still_since = now;
        /* Nothing passing and the figures still for half a second: the kept queues of the cards
         * it has to itself go, once, before the wait for others that are not there. */
        if (!closed_queues && p == 0 && now - still_since > std::chrono::milliseconds(500) &&
            close_idle_queues(m, need) > 0) {
            closed_queues = true;
            still_since = now;
            continue;
        }
        if ((p == 0 && now - still_since > std::chrono::seconds(3)) ||
            (p == 1 && now - t0 > std::chrono::seconds(20)))
            return rc;
        if (!said) {
            std::vector<int> cards;
            for (auto& [c, n] : need) cards.push_back(c);
            RAD_INFO("model %s: waiting for room on card(s) %s while other models come and go (%s)",
                     m.entry.name.c_str(), cards_str(cards).c_str(), why->c_str());
            said = true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

/* `victim` gives `want` (empty: all of it) by parking that much where it can, else by unloading. */
bool Fleet::take_from(Model& victim, const std::map<int, int64_t>& want, const std::string& why) {
    const int r = victim.entry.park.ram != ParkSpec::Ram::Never ? park(victim, want, why) : -1;
    if (r > 0) return true;
    /* Short: what is left of it on the card is not pageable; make_room unloads a parked model
     * only as the last resort, so it keeps its copy. */
    if (r == 0) return false;
    return unload(victim, fc_.drain_timeout_ms, why);
}

int Fleet::park(Model& m, const std::map<int, int64_t>& want, const std::string& why) {
    std::lock_guard<std::recursive_mutex> room(room_mu_);
    if (!m.engine) return -1;
    join_spill(m);
    int64_t dev_b = 0, host_b = 0;
    dev_page_stats(m.engine->owner(), &dev_b, &host_b);
    int64_t asked = 0;
    for (auto& [c, n] : want) asked += n;
    if (want.empty()) asked = dev_b;
    /* The copies this park makes: what it takes past the chunks that need none (dropped ones,
     * sealed ones already copied). Host room for them, kept copies of others going first; past the
     * budget they go to the disk tier, and without one the park stops where host memory does. */
    const int64_t uncopied = dev_page_uncopied(m.engine->owner());
    const int64_t copy = std::min(uncopied, std::max<int64_t>(asked - (dev_b - uncopied), 0));
    /* Room for the copy from what costs nothing to give (kept copies, snapshot stores, parked
     * copies with another copy), never from other parked models: unloading them for it took every
     * parked model off the host for one model's few GiB, and that model unloaded all the same
     * when the room was still short. */
    (void)make_host_room(copy, &m, false, false, false, 0, /*evict=*/false);
    const int64_t to_disk = std::max<int64_t>(copy - host_room(), 0);
    /* Writing to disk costs the load waiting on this room now, and reading it back costs the
     * model's own return; a model that loads from its container faster than the two together
     * unloads instead. */
    constexpr double kDiskWrite = 1.5e9, kDiskRead = 6.5e9;
    if (to_disk > 0 &&
        (fc_.disk_tier.empty() ||
         (double)to_disk / kDiskWrite + (double)to_disk / kDiskRead > std::max(m.load_s, 1.0))) {
        RAD_INFO("model %s: parking would write %s to disk and read it back, longer than its %.1f s "
                 "load; it unloads", m.entry.name.c_str(), humanb(to_disk).c_str(), m.load_s);
        return -1;
    }
    /* Its way back, from measured times: its last page-in and this park's disk writes, against its
     * load. Waits for room or for requests to drain are not counted: a load waits for those as
     * well. A park of under a quarter of it goes ahead regardless, since so small a part is
     * mostly unmapped against copies it has already. */
    const double trip = m.trip_s + (double)to_disk / kDiskWrite;
    int64_t whole = 0;
    for (int c : m.cards) whole += m.charge_on(c);
    if (trip > 1.2 * m.load_s && m.load_s > 0 && (want.empty() || asked * 4 >= whole)) {
        RAD_INFO("model %s: its return would take %.1f s (its last page-in and what this park "
                 "writes), its load %.1f s; it unloads", m.entry.name.c_str(), trip, m.load_s);
        return -1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::map<int, int64_t> before;
    for (int c : m.cards) before[c] = free_on(c);
    PageOut req;
    req.want = want;
    req.host_budget = host_room();
    req.dir = fc_.disk_tier;
    /* park: {weights: ram}: the weights its container rebuilds take host copies with what is left
     * past the park's own copies (those have no other, so they come first), less a slack for the
     * load this park makes room for. Nothing is evicted for them: they are copies of copies. */
    if (m.entry.park.weights == ParkSpec::Weights::Ram)
        req.refill_budget = std::max<int64_t>(req.host_budget - copy - kFillSlack, 0);
    PageResult got;
    std::string w;
    if (const int rc = m.engine->park(fc_.drain_timeout_ms, req, &got, &w); rc < 0) {
        RAD_WARN("model %s: could not park (%s)", m.entry.name.c_str(), w.c_str());
        return -1;
    }
    const auto t_freed = std::chrono::steady_clock::now();
    wait_pages(before, got.freed);
    const double settle_s = secs_since(t_freed);
    refresh_out(m);
    /* Short: some card freed more than 512 MiB less than it was asked for. make_room's asks carry
     * 256 MiB of slack, so a card short by up to as much again still counts as done. */
    bool short_of = false;
    for (auto& [c, n] : want) {
        const auto it = got.freed.find(c);
        if ((it == got.freed.end() ? 0 : it->second) + 512 * kMiB < n) short_of = true;
    }
    const bool was = m.parked;
    {
        std::lock_guard<std::mutex> lk(mu_);
        m.parked = true;
        m.resident = false;
        m.park_s = secs_since(t0);
        m.parked_ns = rad_mono_ns();
        ++m.parks;
        if (!was) { m.filled = 0; m.fill_s = 0; }
    }
    front_.set_parked(m.entry.name, true);
    int64_t out_total = 0;
    for (auto& [c, n] : m.out) out_total += n;
    RAD_INFO("model %s: %s in %.2f s (%s): %s off its cards; this time %s dropped, %s against "
             "earlier copies, %s against its container, %s copied to host memory, %s to disk "
             "(rest %.2f s, slab %.2f s, page-out %.2f s, the cards' free figure %.2f s); the fleet "
             "pins %s of %s",
             m.entry.name.c_str(), was ? "parked further" : want.empty() ? "parked" : "parked in part",
             m.park_s, why.c_str(), humanb(out_total).c_str(), humanb(got.dropped).c_str(),
             humanb(got.reused).c_str(), humanb(got.file).c_str(), humanb(got.host).c_str(),
             humanb(got.disk).c_str(),
             got.quiet_s, got.slab_s, got.out_s, settle_s, humanb(host_held()).c_str(),
             humanb(host_budget_).c_str());
    /* Its queues go with it: a parked model holds none, and the card is empty of work, which is
     * the one moment a queue may be destroyed without risk. Four are left for its restore's own
     * streams (two a rank, a third where it runs a second lane). */
    (void)trim_quiet_queues(m, m.cards, -1, "parked");
    if (got.host > 0) start_spill(m);
    return short_of ? 0 : 1;
}

bool Fleet::unload(Model& m, int64_t drain_ms, const std::string& why) {
    std::lock_guard<std::recursive_mutex> room(room_mu_);
    join_spill(m);
    if (!m.engine) return true;
    if (m.engine->memory_fence_status() < 0 && !m.engine->stopping() &&
        m.engine->retry_memory_fence() < 0) {
        RAD_ERR("model %s: unload refused: a failed device fence still protects its memory",
                m.entry.name.c_str());
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    RAD_INFO("model %s: unloading: %s", m.entry.name.c_str(), why.c_str());
    const int64_t held0 = host_held(), avail0 = host_available();
    std::map<int, int64_t> before;
    for (int c : m.cards) before[c] = free_on(c);
    /* What the engine holds on each card is at most its charge less what a park took off, and
     * at most what it has backed: a cache that grows (flex) holds less than its claim, and waiting
     * for the claim to come back ran out the two seconds wait_pages allows on every such unload. */
    std::map<int, int64_t> expect;
    const int owner = m.engine->owner();
    for (int c : m.cards) {
        const auto it = m.out.find(c);
        const int64_t out = m.parked && it != m.out.end() ? it->second : 0;
        expect[c] = std::min(std::max<int64_t>(m.charge_on(c) - out, 0), dev_owner_bytes(owner, c));
    }
    m.engine->request_stop(drain_ms);
    if (m.serve.joinable()) m.serve.join();
    if (m.engine->prepare_unload() < 0) {
        /* All producers are joined, but the device can still read the allocations. Keeping
         * this process serving other engines would conceal a terminal device failure. */
        front_.fail(m.entry.name, "device streams did not drain during unload", "load_failed", 15000);
        fatal("model %s: refusing unsafe unload after producer shutdown; exiting for restart",
              m.entry.name.c_str());
    }
    std::shared_ptr<Engine> gone;
    {
        std::lock_guard<std::mutex> lk(mu_);
        gone = std::move(m.engine);
    }
    gone.reset();
    front_.detach(m.entry.name, 0);
    front_.set_parked(m.entry.name, false);
    wait_pages(before, expect);
    std::vector<int> was_on;
    bool any_engine = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        m.resident = false;
        m.parked = false;
        m.in_place = false;
        m.out.clear();
        was_on.swap(m.cards);
        ++m.unloads;
        for (const auto& o : models_)
            if (o->engine) { any_engine = true; break; }
    }
    trim_host_caches(/*drop_pinned_pools=*/!any_engine);
    reclaim_cards(m, was_on);
    /* Available memory that rose by less than the pinned memory let go is host memory the
     * process still holds outside its own accounting (driver-side buffers, say). */
    RAD_INFO("model %s: unloaded in %.2f s; host: %.2f GiB pinned let go, %.2f GiB more available",
             m.entry.name.c_str(), secs_since(t0), (double)(held0 - host_held()) / (1 << 30),
             (double)(host_available() - avail0) / (1 << 30));
    return true;
}

void Fleet::join_spill_locked(Model& m) {
    if (!m.spill.joinable()) return;
    if (m.spill_abort) m.spill_abort->store(true);
    m.spill.join();
}

void Fleet::join_spill(Model& m) {
    std::lock_guard<std::mutex> lk(m.spill_mu);
    join_spill_locked(m);
}

/* After a park whose copies went to host memory: they are written to the disk tier in the
 * background (paused while a model loads, since its container reads share the drive), so a later
 * squeeze on host memory lets them go instead of the model. */
void Fleet::start_spill(Model& m) {
    if (fc_.disk_tier.empty() || !m.engine) return;
    struct statvfs st {};
    if (statvfs(fc_.disk_tier.c_str(), &st) != 0) return;
    if ((int64_t)st.f_bavail * (int64_t)st.f_frsize < ((int64_t)24 << 30)) return;
    const int owner = m.engine->owner();
    const std::string dir = fc_.disk_tier, name = m.entry.name;
    std::atomic<int>* loading = &loads_in_flight_;
    std::lock_guard<std::mutex> lk(m.spill_mu);
    join_spill_locked(m);
    m.new_spill_flags();
    m.spill = std::thread([owner, dir, name, loading, abort = m.spill_abort, done = m.spill_done,
                           end = m.spill_end] {
        const SetOnExit ended{ *end };
        const int64_t n = dev_page_spill(owner, dir, [loading, abort] {
            return abort->load() ? -1 : loading->load(std::memory_order_acquire) > 0 ? 1 : 0;
        });
        done->store(n >= 0);
        if (n < 0 && !abort->load())
            RAD_WARN("model %s: writing its parked copy to %s failed: %s", name.c_str(), dir.c_str(),
                     rad_dev_last_error());
    });
}

/* After a live restore, in the background: its rest moves onto the cards. */
void Fleet::start_promote(Model& m) {
    if (!m.engine) return;
    const int owner = m.engine->owner();
    const std::string name = m.entry.name;
    Engine* const eng = m.engine.get();   /* park and unload join this thread first */
    /* Weights read in place move on only into free memory, never into room another model is
     * owed; unbounded otherwise (the restore's room holds them). */
    std::vector<int> promote_cards;
    std::function<int64_t()> cap = [] { return INT64_MAX; };
    {
        std::lock_guard<std::mutex> lk(mu_);
        promote_cards = m.cards;
        if (m.in_place) cap = [this, cards = m.cards] { return free_room(cards); };
    }
    const bool capped = cap() != INT64_MAX;
    std::lock_guard<std::mutex> slk(m.spill_mu);
    join_spill_locked(m);
    m.new_spill_flags();
    m.spill = std::thread([this, owner, name, eng, promote_cards, cap, capped, abort = m.spill_abort, done = m.spill_done,
                           end = m.spill_end] {
        const SetOnExit ended{ *end };
        /* A GiB at a time, each batch swapped in between two steps. One that finds no device
         * memory leaves the rest in host memory for now: the model serves on, slower, and the
         * next restore or a later pass moves it. */
        const auto t0 = std::chrono::steady_clock::now();
        int64_t moved = 0;
        int fails = 0;
        while (!abort->load()) {
            /* A capped pass runs under the room lock. A load or restore frees room and backs it
             * under that lock, and a restore holds no reservation: free memory read beside it is
             * the room it just made, and a pass there left it short of its own commit. While
             * another holds the lock the pass waits; a try, since park and unload join this
             * thread with the lock held. */
            std::unique_lock<std::recursive_mutex> held(room_mu_, std::defer_lock);
            if (capped && !held.try_lock()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                continue;
            }
            /* A pass may take one 64 MiB chunk past what it is given. Cap each batch at 1 GiB
             * even when uncapped so park/unload join_spill() never waits behind a multi-second
             * promotion and live decode stays responsive. */
            constexpr int64_t kPromoteBatch = (int64_t)1 << 30;
            const int64_t room = cap();
            if (room < kPromoteChunk) break;
            const int64_t batch = room == INT64_MAX ? kPromoteBatch
                                                    : std::min(room - kPromoteChunk, kPromoteBatch);
            const int64_t n = dev_page_promote(
                owner, batch,
                [eng](const std::function<int()>& fn) { return eng->run_quiet(fn); },
                [promote_cards](const std::function<int()>& fn) { return run_with_card_pause(promote_cards, fn); },
                [promote_cards](const std::function<int()>& fn) { return run_with_step_lock(promote_cards, fn); });
            if (n == 0) break;
            if (n < 0) {
                if (++fails > 50) break;
                if (held.owns_lock()) held.unlock();
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                continue;
            }
            moved += n;
        }
        const int64_t rest = dev_page_live_bytes(owner);
        if (rest == 0 && !abort->load()) {
            std::lock_guard<std::mutex> lk(mu_);
            if (Model* mp = find(name); mp && mp->engine.get() == eng) mp->in_place = false;
        }
        if (moved > 0 || !capped)
            RAD_INFO("model %s: %s moved onto its cards in %.1f s while it served%s", name.c_str(),
                     humanb(moved).c_str(), secs_since(t0),
                     rest > 0 ? (", " + humanb(rest) + " still read from host memory").c_str() : "");
        done->store(!abort->load());
    });
}

/* All the pinned host memory the process holds (§6.5): its allocations, the host copies of parked
 * and kept chunks (host-backed mappings, not allocations), and what loads in flight will pin. */
int64_t Fleet::host_held() {
    int64_t pinned = 0, mapped = 0, n = 0;
    rad_dev_alloc_totals(RAD_MEM_HOST_PINNED, &pinned, &n);
    rad_dev_alloc_totals(RAD_MEM_HOST_MAPPED, &mapped, &n);
    return pinned + mapped + dev_page_host_bytes() + host_reserve_.load();
}

int64_t Fleet::host_room() {
    return std::max<int64_t>(std::min(host_budget_ - host_held(),
                                      host_available() - host_reserve_.load() - host_floor_), 0);
}

bool Fleet::release_spares(const std::vector<Model*>& parked, const std::function<bool()>& fits) {
    std::lock_guard<std::recursive_mutex> room(room_mu_);
    for (Model* m : parked) {
        if (fits()) return true;
        int expect = kIdle;
        if (!m->op.compare_exchange_strong(expect, kEvict)) continue;
        const int64_t n = (m->engine && m->parked) ? m->engine->release_host_spare() : 0;
        m->op.store(kIdle);
        if (n > 0)
            RAD_INFO("model %s: its snapshot store's %s of pinned host memory released while it is "
                     "parked", m->entry.name.c_str(), humanb(n).c_str());
    }
    return fits();
}

/* Another model's load or return is in flight: its host pins are counted twice until it ends (its
 * reservation and what it has pinned so far), so host room read beside it is short of the truth. */
bool Fleet::loading_beside(const Model& m) {
    std::lock_guard<std::recursive_mutex> room(room_mu_);
    for (auto& o : models_) {
        const int op = o->op.load();
        if (o.get() != &m && (op == kLoad || op == kRestore)) return true;
    }
    return false;
}

/* No other model holds an engine and none is coming or going: nothing is left that could give host
 * memory back. */
bool Fleet::alone_on_host(const Model& m) {
    std::lock_guard<std::recursive_mutex> room(room_mu_);
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& o : models_)
        if (o.get() != &m && (o->op.load() != kIdle || o->engine)) return false;
    return true;
}

/* Another load, begun before this one, waits for host memory: neither can take room from the
 * other while both are in flight, so the later one gives way. */
bool Fleet::host_wait_ahead(const Model& m) {
    std::lock_guard<std::recursive_mutex> room(room_mu_);
    const uint64_t mine = m.wait_since_ns.load();
    for (auto& o : models_) {
        if (o.get() == &m || !o->waiting_host.load()) continue;
        /* A model yielding to an exclusive partner before reserving host memory is waiting for its
         * partner to load, not for host room; letting it block host_wait_ahead deadlocks both the
         * partner and any later load on the fleet. */
        if (o->pools_held.load() == 0 && exclusive_partner_yields(*o)) continue;
        const uint64_t since = o->wait_since_ns.load();
        if (mine == 0 || since < mine || (since == mine && std::less<const Model*>()(o.get(), &m)))
            return true;
    }
    return false;
}

/* Why a load of `m` that pins `need` in all cannot fit in host RAM, or empty.
 * With `permanent == nullptr`: only counts pinned models (permanent "unsupported" check).
 * With `permanent != nullptr`: also checks unpinned higher-priority models so `load_op` fails
 * immediately with retryable "insufficient_memory" (503) instead of evicting innocent lower-
 * priority models and stalling for load_timeout_ms. */
std::string Fleet::never_fits(const Model& m, int64_t need, bool* permanent) {
    std::lock_guard<std::recursive_mutex> room(room_mu_);
    std::lock_guard<std::mutex> lk(mu_);
    int64_t kept_pinned = 0, kept_prio = 0;
    for (auto& o : models_) {
        if (o.get() == &m) continue;
        const int64_t held =
            std::max(o->engine ? o->engine->host_pinned_bytes() : 0, o->pools_held.load());
        if (o->pinned.load(std::memory_order_acquire)) kept_pinned += held;
        else if (o->entry.priority > m.entry.priority) kept_prio += held;
    }
    const int64_t avail = host_available() + host_held() - host_reserve_.load() - host_floor_;
    const int64_t most_pinned = avail - kept_pinned;
    if (need > most_pinned) {
        if (permanent) *permanent = true;
        return "it pins " + humanb(need) + " of host memory and at most " +
               humanb(std::max<int64_t>(most_pinned, 0)) +
               " could ever be made free above the host's floor (" +
               humanb(host_floor_) + ", memory.host-floor-mib)";
    }
    if (permanent && need > avail - kept_pinned - kept_prio) {
        *permanent = false;
        return "it pins " + humanb(need) + " of host memory and only " +
               humanb(std::max<int64_t>(avail - kept_pinned - kept_prio, 0)) +
               " is free beside higher-priority models above the host's floor (" +
               humanb(host_floor_) + ", memory.host-floor-mib)";
    }
    if (permanent) *permanent = false;
    return {};
}

/* Room to pin `need` during a load. As in the load's first wait, beside another load in flight
 * parked and idle models go only after ten seconds, once a load counted twice has passed. A load
 * that has to wait while an earlier one waits ends its start instead, and starts again once that
 * one is in. */
bool Fleet::load_host_room(Model& m, int64_t need, int64_t own, bool reserve) {
    // A new pool must reserve the room in the same critical section that found it. A check
    // of already reserved pools (own) does not count them a second time.
    auto commit_reservation = [&] {
        if (!reserve) return;
        m.pools_held.fetch_add(need);
        host_reserve_.fetch_add(need);
    };
    m.no_room.clear();
    {
        /* There already: a warm-up needs no budget for a pin that leaves the host its floor. */
        std::lock_guard<std::recursive_mutex> room(room_mu_);
        if (host_available() - host_reserve_.load() + own - host_floor_ >= need) {
            commit_reservation();
            return true;
        }
    }
    /* Never there: it fails at once, evicting nothing, and no later load gives way to it. */
    m.no_room = never_fits(m, need + (own > 0 ? 0 : m.pools_held.load()));
    if (!m.no_room.empty()) {
        RAD_INFO("model %s: %s", m.entry.name.c_str(), m.no_room.c_str());
        return false;
    }
    /* Before its grant a load holds a guess of VRAM, which what pins this memory may be waiting
     * for (a parked model coming back): they would wait for each other. The guess goes while it
     * waits; the grant makes room for the exact claim. */
    if (own == 0) {
        std::lock_guard<std::mutex> lk(mu_);
        for (Reservation& r : reserved_)
            if (r.m == &m) r.claim = 0;
    }
    const bool warm = m.warm.load();
    Engine* const eng = m.engine.get();
    if (eng) eng->bringup_pause();
    bool ok = false;
    /* Holding no VRAM it can wait as long as for VRAM. Past its grant, a minute at most: it holds its
     * VRAM here, which what pins the memory may be waiting for, and the failed start lets go of it. */
    const int64_t tries = warm ? 1 : own == 0 ? std::max<int64_t>(fc_.load_timeout_ms / 200, 300) : 300;
    const WaitClock wait_clock(m.wait_since_ns);
    const Raised flag(m.waiting_host);
    for (int64_t i = 0; i < tries && !ok && !g_stop.load() && !stop_here(m); ++i) {
        if (!warm && host_wait_ahead(m)) {
            RAD_INFO("model %s: an earlier load waits for host memory; this one starts again once "
                     "that one is in", m.entry.name.c_str());
            m.room_retry.store(true);
            break;
        }
        /* As in load_op: without a load in flight beside this one the figure is exact, and parked
         * and idle models give their host memory at once. */
        const bool exact = !warm && !loading_beside(m);
        {
            std::lock_guard<std::recursive_mutex> room(room_mu_);
            ok = make_host_room(need, &m, !warm, !warm && (exact || i >= 50),
                                !warm && (i >= 150 || (exact && i >= 10)), own);
            if (ok) commit_reservation();
        }
        if (ok) break;
        /* What the checks above see: the host's figure, and the floor with what loads in flight
         * have counted on, less this load's own part of that. */
        const std::string avail = humanb(host_available());
        const std::string kept = humanb(host_floor_ + host_reserve_.load() - own);
        if (i + 1 >= tries) {
            RAD_INFO("model %s: %s of host memory to pin could not be made free (%s available, %s of "
                     "it kept free, memory.host-floor-mib)", m.entry.name.c_str(), humanb(need).c_str(),
                     avail.c_str(), kept.c_str());
            break;
        }
        if (i == 0)
            RAD_INFO("model %s: waiting for %s of host memory to pin (%s available, %s of it kept "
                     "free, memory.host-floor-mib)", m.entry.name.c_str(), humanb(need).c_str(),
                     avail.c_str(), kept.c_str());
        /* A host that every other model has left has no more to give, and the rest of the load
         * timeout would pass with nothing changing. */
        if ((i >= 150 || (exact && i >= 10)) && alone_on_host(m)) {
            RAD_INFO("model %s: %s of host memory to pin is not there with every other model "
                     "unloaded (%s available, %s of it kept free, memory.host-floor-mib)",
                     m.entry.name.c_str(), humanb(need).c_str(), avail.c_str(), kept.c_str());
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    if (eng) eng->bringup_resume();
    return ok;
}

bool Fleet::reclaim_host_room(Model& m, int64_t bytes, int64_t margin) {
    /* Called from an HTTP worker holding a Front lease: never block on room_mu_ (unload/park/reload
     * hold room_mu_ while draining Front leases, which would AB-BA deadlock). */
    if (g_stop.load() || front_.stopping()) return false;
    std::unique_lock<std::recursive_mutex> room(room_mu_, std::try_to_lock);
    if (!room.owns_lock()) return false;
    return make_host_room(bytes, &m, /*force=*/true, /*unload_parked=*/true, /*take_busy=*/false,
                          /*own=*/0, /*evict=*/true, std::max<int64_t>(margin, 0));
}

bool Fleet::make_host_room(int64_t need, const Model* keep, bool force, bool unload_parked, bool take_busy,
                           int64_t own, bool evict, int64_t floor_override) {
    std::lock_guard<std::recursive_mutex> room(room_mu_);
    const View snap = view();
    /* A load is held to the host's floor alone; the budget (--host-mib) is what parks' copies may
     * fill, and pinned tables past it are no reason to clear out the other models. */
    const int64_t floor = floor_override >= 0 ? floor_override : host_floor_;
    auto fits = [&] {
        return force ? host_available() - host_reserve_.load() + own - floor >= need
                     : host_room() >= need;
    };
    if (fits()) return true;
    /* Idle staging pools (sweep rings/windows, paging scratch) and glibc arenas first: they belong
     * to no model and returning them costs no eviction. Pause active GPU steps around the
     * pinned-pool unlocks so KFD never evicts running kernels mid-flight. */
    (void)run_with_all_cards_pause([&] {
        trim_host_caches(/*drop_pinned_pools=*/true);
        return RAD_OK;
    });
    if (fits()) return true;
    /* Kept copies first: they cost the next park a copy, nothing more. */
    for (auto& m : models_) {
        if (m.get() == keep || m->op.load() != kIdle || !m->engine || m->parked) continue;
        (void)run_with_card_pause(m->cards, [&] {
            dev_page_drop_copies(m->engine->owner());
            return RAD_OK;
        });
        if (fits()) return true;
    }
    std::vector<Model*> parked;
    for (auto& m : models_)
        if (m.get() != keep && m->op.load() == kIdle && m->engine && m->parked) parked.push_back(m.get());
    std::sort(parked.begin(), parked.end(), [](Model* a, Model* b) { return a->parked_ns < b->parked_ns; });
    const auto together = keep ? group_partners(keep->entry.name, Group::Kind::Together)
                               : std::vector<std::string>{};
    auto may_unload_one = [&](const Model* m) {
        if (!m || m == keep) return false;
        if (m->pinned.load(std::memory_order_acquire)) return false;
        if (keep && m->entry.priority > keep->entry.priority) return false;
        if (std::find(together.begin(), together.end(), m->entry.name) != together.end())
            return false;
        return true;
    };
    auto may_unload = [&](const Model* m) {
        if (!may_unload_one(m)) return false;
        for (const std::string& p : group_partners(m->entry.name, Group::Kind::Together)) {
            Model* pm = find(p);
            if (!pm || pm == m || !pm->engine) continue;
            if (pm->op.load() != kIdle || !may_unload_one(pm)) return false;
        }
        return true;
    };
    auto may_unload_parked = [&](const Model* m) {
        if (!may_unload(m)) return false;
        const uint64_t now = rad_mono_ns();
        for (const std::string& p : group_partners(m->entry.name, Group::Kind::Together)) {
            Model* pm = find(p);
            if (!pm || pm == m || !pm->engine || pm->parked || !pm->resident) continue;
            const auto pa = front_.activity(pm->entry.name);
            const bool p_at_work = pa.leases > 0 || pa.waiting > 0 ||
                                   pm->engine->background_jobs() > 0;
            if (p_at_work) {
                if (!take_busy || swap_held(*pm, pa, keep, now)) return false;
            } else if (!(pa.last_used_ns >= pm->on_ns ||
                         (now > pm->on_ns && now - pm->on_ns > 10000000000ull))) {
                if (!take_busy) return false;
            }
        }
        return true;
    };
    auto unload_together_partners = [&](Model* m, const char* why) {
        for (const std::string& p : group_partners(m->entry.name, Group::Kind::Together)) {
            Model* pm = find(p);
            if (!pm || pm == m || !pm->engine) continue;
            int pexpect = kIdle;
            if (!pm->op.compare_exchange_strong(pexpect, kUnload)) continue;
            join_spill(*pm);
            /* Always pass drain_timeout_ms for resident partners so requests that arrived while
             * the primary model unloaded are drained rather than forcibly aborted. */
            const int64_t pdrain = (!pm->parked && pm->resident) ? snap.drain_timeout_ms : 0;
            unload(*pm, pdrain, why);
            pm->op.store(kIdle);
        }
    };
    /* Parked models' snapshot stores next: pinning one again costs its restore a fraction of a
     * second (Engine::release_host_spare). */
    (void)release_spares(parked, fits);
    if (fits()) return true;
    /* Parked host copies with another copy (on the drive, or the container a weights pool is
     * refilled from) let their host memory go, longest parked first. */
    for (Model* m : parked) {
        int expect = kIdle;
        if (!m->op.compare_exchange_strong(expect, kEvict)) continue;
        if (m->engine && m->parked) {
            join_spill(*m);
            (void)run_with_card_pause(m->cards, [&] {
                dev_page_drop_host(m->engine->owner());
                return RAD_OK;
            });
        }
        m->op.store(kIdle);
        if (fits()) return true;
    }
    /* Without a disk tier the longest-parked models unload. With one, a park that finds no host
     * room writes straight to disk instead. Not for a park's own copy (`evict` false): the model
     * being parked unloads when its copy has no room, which costs one model its place where this
     * cost every parked one theirs. */
    if ((snap.disk_tier.empty() || force) && evict)
        for (Model* m : parked) {
            int expect = kIdle;
            if (!m->op.compare_exchange_strong(expect, kUnload)) continue;
            bool gone = false;
            if (!snap.disk_tier.empty()) {
                /* The background spill pauses while a model loads, so it is done here. */
                join_spill(*m);
                const auto t0 = std::chrono::steady_clock::now();
                const int64_t n = dev_page_spill(m->engine->owner(), snap.disk_tier);
                if (n >= 0) {
                    (void)run_with_card_pause(m->cards, [&] {
                        dev_page_drop_host(m->engine->owner());
                        return RAD_OK;
                    });
                    if (n > 0)
                        RAD_INFO("model %s: %s of its parked copies written to disk in %.1f s for host room",
                                 m->entry.name.c_str(), humanb(n).c_str(), secs_since(t0));
                } else if (may_unload_parked(m)) {
                    gone = unload(*m, 0, "its host memory is wanted and its copies could not go to disk");
                }
            } else if (may_unload_parked(m)) {
                gone = unload(*m, 0, "its host memory is wanted for another park");
            }
            m->op.store(kIdle);
            if (gone) unload_together_partners(m, "together partner unloaded for host memory");
            if (fits()) return true;
        }
    /* Last, what parked models still pin (an expert pool, a KV tier's arena): a parked model comes
     * back by loading, and the load asking for this could not start at all otherwise. */
    if (unload_parked)
        for (Model* m : parked) {
            if (!may_unload_parked(m)) continue;
            int expect = kIdle;
            if (!m->op.compare_exchange_strong(expect, kUnload)) continue;
            join_spill(*m);
            const bool gone = unload(*m, 0, "a load needs the host memory it pins");
            m->op.store(kIdle);
            if (gone) unload_together_partners(m, "together partner unloaded for host memory");
            if (fits()) return true;
        }
    /* And a resident model with nothing to do, least recently used first, unless it outranks the
     * model loading. With `take_busy`, also one at work whose quantum has run out, as for VRAM: two
     * models that cannot share the host would otherwise never take turns. */
    if (unload_parked) {
        const uint64_t now = rad_mono_ns();
        std::vector<Model*> idle, busy;
        for (auto& m : models_) {
            if (m.get() == keep || !m->engine || m->parked || !m->resident ||
                m->op.load() != kIdle || !may_unload(m.get()))
                continue;
            const auto a = front_.activity(m->entry.name);
            bool partner_busy = false, partner_held = false;
            for (const std::string& p : group_partners(m->entry.name, Group::Kind::Together)) {
                Model* pm = find(p);
                if (!pm || pm == m.get() || !pm->engine || pm->parked || !pm->resident) continue;
                const auto pa = front_.activity(pm->entry.name);
                const bool p_at_work = pa.leases > 0 || pa.waiting > 0 ||
                                       pm->engine->background_jobs() > 0;
                if (p_at_work) {
                    partner_busy = true;
                    if (swap_held(*pm, pa, keep, now)) partner_held = true;
                }
            }
            if (!partner_busy && a.leases == 0 && a.waiting == 0 && m->engine->background_jobs() == 0) {
                /* Just arrived and not yet used: the requests it came for are on their way. One
                 * that has answered since it came on is idle. */
                if (a.last_used_ns >= m->on_ns || (now > m->on_ns && now - m->on_ns > 10000000000ull))
                    idle.push_back(m.get());
            } else if (take_busy && !partner_held && !swap_held(*m, a, keep, now)) {
                /* `keep` is the waiting model whose wait_since_ns bounds swap-hold. */
                busy.push_back(m.get());
            }
        }
        /* What frees the most first: unloading a small model for a load that wants tens of GiB
         * costs its next request a load and brings the room no nearer. Snapshot keys before sort. */
        struct HostCand { Model* m; int64_t pinned; uint64_t last_used_ns; bool busy; };
        auto sort_cands = [&](const std::vector<Model*>& src, bool is_busy) {
            std::vector<HostCand> out;
            out.reserve(src.size());
            for (Model* m : src)
                out.push_back(HostCand{ m, m->engine ? m->engine->host_pinned_bytes() : 0,
                                        front_.activity(m->entry.name).last_used_ns, is_busy });
            std::sort(out.begin(), out.end(), [](const HostCand& a, const HostCand& b) {
                if (a.pinned != b.pinned) return a.pinned > b.pinned;
                return a.last_used_ns < b.last_used_ns;
            });
            return out;
        };
        std::vector<HostCand> ordered = sort_cands(idle, false);
        std::vector<HostCand> ordered_busy = sort_cands(busy, true);
        ordered.insert(ordered.end(), ordered_busy.begin(), ordered_busy.end());
        for (const HostCand& hc : ordered) {
            Model* m = hc.m;
            if (!m->engine) continue;
            const bool at_work = hc.busy;
            int expect = kIdle;
            if (!m->op.compare_exchange_strong(expect, kUnload)) continue;
            join_spill(*m);
            const bool gone = unload(*m, at_work ? snap.drain_timeout_ms : 0,
                                     "a load needs the host memory it pins");
            m->op.store(kIdle);
            if (gone) unload_together_partners(m, "together partner unloaded for host memory");
            if (fits()) return true;
        }
    }
    return fits();
}

/* ------------------------------------------------------------------ work */

int Fleet::grant(Model& m, const VramAsk& ask, VramGrant* grant, std::string* why) {
    const Config& cfg = m.entry.cfg;
    int64_t claim = 0;
    if (cfg.given.count("--gpu-memory-mib")) {
        claim = cfg.gpu_memory_mib * kMiB;
        if (claim < ask.need) {
            *why = "gpu-memory-mib " + std::to_string(cfg.gpu_memory_mib) + " is below the " +
                   std::to_string((ask.need + kMiB - 1) / kMiB) + " MiB it needs";
            return RAD_E_NOMEM;
        }
    } else {
        claim = flex_claim(ask.need, ask.want, ask.kv_fixed, ask.kv_ceiling, ask.kv_one,
                           ask.max_tokens, ask.experts, ask.expert_floor, m.entry.flex.kv_min_tokens,
                           m.entry.flex.experts_min_mib);
        /* If a model's one-sequence KV floor (kv_one) pushes its claim past the entire physical
         * card (e.g. an image generator with default max-model-len on a 32 GiB card), no eviction
         * can ever satisfy `claim`. Cap upfront to the card's usable VRAM when the hard floor
         * (without kv_one) fits, so make_room() plans an achievable eviction instead of failing
         * and ping-ponging across cards. */
        const int64_t card_cap = smallest_card(ask.cards);
        int64_t max_hr = 0;
        for (int c : ask.cards) max_hr = std::max(max_hr, headroom_on(c));
        const int64_t cap_minus_hr =
            card_cap != INT64_MAX ? std::max<int64_t>(card_cap - max_hr, 0) : INT64_MAX;
        if (ask.kv_one > ask.kv_fixed && card_cap != INT64_MAX && claim > cap_minus_hr) {
            const int64_t hard_floor = std::max<int64_t>(ask.need - ask.kv_one + ask.kv_fixed, 0);
            const int64_t usable = std::max<int64_t>(card_cap - max_hr - 1024 * kMiB, 0);
            if (usable >= hard_floor + kMiB) {
                RAD_INFO("model %s: fleet claim capped from %s to %s for card(s) %s "
                         "(below one full-length sequence's cache floor; cache will size to fit)",
                         m.entry.name.c_str(), humanb(claim).c_str(), humanb(usable).c_str(),
                         cards_str(ask.cards).c_str());
                claim = usable;
            }
        }
        /* The same cap for a model whose layers stream: a dense, KV-less generator under an
         * explicit --placement layer_offload spills the tail of its layers to the host pool, so
         * its statics are not a hard floor and the claim can be capped to the card's usable VRAM
         * when the on-card minimum (spill_floor: model-level weights + staging ring) fits. The
         * engine then streams whatever the grant does not hold (assign_layer_offload). An LLM
         * (kv_one > 0) takes the cap above; spill_floor is 0 for every other model. Both caps sit in
         * this branch, so neither runs for a claim pinned by --gpu-memory-mib: that is taken as
         * given, and a pinned claim below the model's need is refused above rather than capped. */
        if (ask.spill_floor > 0 && card_cap != INT64_MAX && claim > cap_minus_hr) {
            const int64_t usable = std::max<int64_t>(card_cap - max_hr - 1024 * kMiB, 0);
            if (usable >= ask.spill_floor + kMiB) {
                RAD_INFO("model %s: fleet claim capped from %s to %s for card(s) %s "
                         "(a layer_offload model streams the layers the grant does not hold)",
                         m.entry.name.c_str(), humanb(claim).c_str(), humanb(usable).c_str(),
                         cards_str(ask.cards).c_str());
                claim = usable;
            }
        }
    }
    /* The model now holds the lock itself, so it stops counting as a bring-up in progress and
     * its provisional reservation is dropped while it plans the exact claim. */
    m.starting.store(false);
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (Reservation& r : reserved_)
            if (r.m == &m) r.claim = 0;
    }
    /* What the engine has allocated before its grant counts against its own claim already. */
    std::map<int, int64_t> need;
    for (int c : ask.cards)
        need[c] = std::max<int64_t>(claim - dev_owner_bytes(m.engine ? m.engine->owner() : 0, c), 0);
    auto commit_claim = [&](int64_t granted) {
        grant->common = granted;
        /* The caller holds room_mu_, and this model's guess is already cleared.
         * Reserve only the surplus over the most constrained card, never evict for it.
         * A first-use margin leaves room for driver growth beyond the plan. */
        if (ask.extra_expert_room && ask.cards.size() > 1 && ask.want > granted &&
            m.entry.flex.experts_max_mib < 0 &&
            std::any_of(ask.cards.begin(), ask.cards.end(),
                        [&](int c) { return card_headroom_mib_.count(c) != 0; })) {
            const int owner = m.engine ? m.engine->owner() : 0;
            grant->expert_extra.reserve(ask.cards.size());
            for (int c : ask.cards)
                grant->expert_extra.push_back(room_on(c) + (owner ? dev_owner_bytes(owner, c) : 0));
            const int64_t least = *std::min_element(grant->expert_extra.begin(),
                                                    grant->expert_extra.end());
            for (int64_t& room : grant->expert_extra) {
                const int64_t extra = std::min({room - least, room - granted - 256 * kMiB,
                                                ask.want - granted});
                room = std::max<int64_t>(extra / kMiB, 0) * kMiB;
            }
        }
        std::lock_guard<std::mutex> lk(mu_);
        m.claim = claim;
        for (Reservation& r : reserved_)
            if (r.m == &m) {
                r.owner = m.engine ? m.engine->owner() : 0;
                r.cards = ask.cards;
                r.claim = granted;
                r.expert_extra = grant->expert_extra;
            }
    };
    /* A model no other model can be beside (cards_to_itself) is granted what it can use, up to
     * what its cards hold, without raising m.claim for subsequent load planning. */
    bool may_raise = !cfg.given.count("--gpu-memory-mib") && ask.want > claim &&
                     !ask.cards.empty() && cards_to_itself(m.entry.name, ask.cards);
    for (int c : ask.cards)
        if (dev_integrated(c)) may_raise = false;
    auto widened = [&]() -> int64_t {
        if (!may_raise) return claim;
        trim_spares(ask.cards);
        const int owner = m.engine ? m.engine->owner() : 0;
        int64_t avail = INT64_MAX;
        for (int c : ask.cards)
            avail = std::min(avail, room_on(c) + (owner ? dev_owner_bytes(owner, c) : 0));
        const int64_t w = std::min(ask.want, avail - 256 * kMiB);
        if (w <= claim) return claim;
        RAD_INFO("model %s: fleet claim raised from %s to %s on card(s) %s (no other model can be "
                 "on them; it could use %s)",
                 m.entry.name.c_str(), humanb(claim).c_str(), humanb(w).c_str(),
                 cards_str(ask.cards).c_str(), humanb(ask.want).c_str());
        return w;
    };
    /* A model whose one-sequence KV floor (kv_one) pushes its claim past an entire empty card
     * (e.g. an image generator with default max-model-len 33600 on a 32 GiB card) cannot satisfy
     * make_room even after evicting every other model on its cards. The same holds for a model
     * whose layers stream (spill_floor): its statics are not a hard floor, so its claim can be
     * capped to the empty card's room. Run this check inside
     * make_room_waiting under the SAME room_mu_ hold as make_room() so no parked model can
     * restore onto the newly emptied card during a 3-second unreserved wait gap. */
    auto try_empty_card_cap = [&]() -> bool {
        if (g_stop.load() || cfg.given.count("--gpu-memory-mib") ||
            (ask.kv_one <= ask.kv_fixed && ask.spill_floor <= 0) || ask.cards.empty())
            return false;
        const auto excl = group_partners(m.entry.name, Group::Kind::Exclusive);
        bool others = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto& mp : models_) {
                const Model& o = *mp;
                if (&o == &m) continue;
                const bool is_excl =
                    std::find(excl.begin(), excl.end(), o.entry.name) != excl.end();
                const int oop = o.op.load();
                const bool active_op = (oop == kLoad || oop == kRestore) &&
                                       !o.waiting.load() && !o.waiting_host.load();
                if ((o.resident && (touches(o.cards, need) || is_excl)) ||
                    (o.parked && is_excl) ||
                    (active_op && (touches(o.cards, need) || is_excl))) {
                    others = true;
                    break;
                }
            }
            for (const Reservation& r : reserved_)
                if (r.m != &m && r.claim > 0 && touches(r.cards, need)) {
                    others = true;
                    break;
                }
        }
        if (others) return false;
        trim_spares(ask.cards);
        (void)close_idle_queues(m, need);
        const uint32_t owner = m.engine ? m.engine->owner() : 0;
        auto measure_avail = [&]() {
            int64_t a = INT64_MAX;
            for (int c : ask.cards)
                a = std::min(a, room_on(c) + dev_owner_bytes(owner, c));
            return a;
        };
        int64_t avail = measure_avail();
        if (avail < claim) {
            /* The card is empty and m's own claim already budgets its hardware queues; closing
             * kept queues down to 0 avoids double-counting queue_keep_ (~164 MiB) against avail. */
            if (trim_quiet_queues(m, ask.cards, 0, "empty card room") > 0)
                avail = measure_avail();
        }
        if (avail >= claim) {
            commit_claim(claim);
            return true;
        }
        const int64_t hard_floor =
            ask.spill_floor > 0
                ? std::min(ask.spill_floor, ask.need)
                : std::max<int64_t>(ask.need - ask.kv_one + ask.kv_fixed, 0);
        if (avail < claim && avail >= hard_floor + kMiB) {
            /* Leave a small cushion for VRAM fragmentation when paging back in after park;
             * models that never park (park: unload) or tiered MoEs whose experts need every MiB
             * of the empty card take avail directly (room_on already reserves headroom). */
            const int64_t cushion =
                (m.entry.park.ram == ParkSpec::Ram::Never || ask.expert_floor > 0) ? 0 : 256 * kMiB;
            const int64_t capped = std::max(avail - cushion, hard_floor + kMiB);
            RAD_INFO("model %s: fleet claim capped from %s to %s on empty card(s) %s %s",
                     m.entry.name.c_str(), humanb(claim).c_str(), humanb(capped).c_str(),
                     cards_str(ask.cards).c_str(),
                     ask.spill_floor > 0
                         ? "(a layer_offload model streams the layers the grant does not hold)"
                         : "(below one full-length sequence's cache floor; cache will size to fit)");
            claim = capped;
            commit_claim(claim);
            return true;
        }
        return false;
    };
    /* Waiting for room, the engine lets other engines' bring-ups go on (it takes the lock back
     * before it carries on). */
    Engine* const eng = m.engine.get();
    if (eng) eng->bringup_pause();
    const int64_t grant_min_floor =
        (!cfg.given.count("--gpu-memory-mib") &&
         (ask.kv_one > ask.kv_fixed || ask.spill_floor > 0))
            ? ((ask.spill_floor > 0
                    ? std::min(ask.spill_floor, ask.need)
                    : std::max<int64_t>(ask.need - ask.kv_one + ask.kv_fixed, 0)) +
               kMiB)
            : 0;
    int wrc = make_room_waiting(m, need, why, [&] { commit_claim(widened()); },
                                m.warm.load() ? 0 : -1, try_empty_card_cap, may_raise,
                                grant_min_floor);
    if (wrc < 0 && !g_stop.load() && cards_of(m).size() > ask.cards.size()) {
        /* If another card can now serve this model (either because we just learned a larger real
         * claim than the initial file-size guess, or because a higher-priority/pinned model landed
         * on ask.cards while we were starting), retry load_op() so choose_cards() moves to it.
         * Never ping-pong across equal-sized cards when claim exceeds the physical card capacity. */
        const int64_t cap = smallest_card(ask.cards);
        const int64_t learned = (cap != INT64_MAX) ? std::min(claim, cap) : claim;
        std::lock_guard<std::recursive_mutex> room(room_mu_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (learned > m.claim) m.claim = learned;
        }
        std::vector<int> alt;
        std::string alt_why;
        if (choose_cards(m, m.entry.cfg, &alt, &alt_why) && alt != ask.cards) {
            const int64_t alt_cap = smallest_card(alt);
            if (claim <= cap || (alt_cap != INT64_MAX && alt_cap >= claim))
                m.room_retry.store(true);
        }
    }
    if (eng) eng->bringup_resume();
    if (wrc < 0) {
        const int64_t cap = smallest_card(ask.cards);
        if (cap == INT64_MAX || claim <= cap) {
            const auto excl = group_partners(m.entry.name, Group::Kind::Exclusive);
            std::lock_guard<std::mutex> lk(mu_);
            for (const Reservation& r : reserved_)
                if (r.m != &m && r.claim > 0 && r.m->starting.load() && touches(r.cards, need))
                    m.room_retry.store(true);
            for (const auto& mp : models_) {
                const Model& o = *mp;
                if (&o == &m) continue;
                if (std::find(excl.begin(), excl.end(), o.entry.name) != excl.end() &&
                    (o.starting.load() || o.op.load() == kLoad || o.op.load() == kRestore))
                    m.room_retry.store(true);
            }
        }
        return wrc;
    }
    return RAD_OK;
}

/* A failed start's kind (Front::fail): out of room, its weights unreadable, a model this build or
 * these cards cannot run, or anything else. */
static const char* load_code(int s) {
    switch (s) {
    case RAD_E_NOMEM: case RAD_E_FULL: return "insufficient_memory";
    case RAD_E_IO: case RAD_E_NOTFOUND: case RAD_E_FORMAT: return "weights_unavailable";
    case RAD_E_SHAPE: case RAD_E_DTYPE: case RAD_E_NOKERNEL: case RAD_E_NOSCHEMA: case RAD_E_SCHEMA:
    case RAD_E_ABI: case RAD_E_UNSUPPORTED: return "unsupported";
    default: return "load_failed";
    }
}

void Fleet::fail(Model& m, const std::string& why, const char* code) {
    m.room_retries = 0;
    /* A warm load that finds no room is not a failure: nobody asked for the model yet. */
    if (m.warm.exchange(false)) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            m.resident = false;
            m.cards.clear();
        }
        RAD_INFO("warm-up: %s stays cold: %s", m.entry.name.c_str(), why.c_str());
        front_.abandon(m.entry.name);
        return;
    }
    const bool oom = code && std::strcmp(code, "insufficient_memory") == 0;
    int64_t retry_ms = 15000;
    {
        std::lock_guard<std::mutex> lk(mu_);
        m.error = why;
        m.error_code = code;
        ++m.failures;
        m.resident = false;
        m.cards.clear();
        if (oom) retry_ms = std::min<int64_t>(300000, 15000LL << std::min(m.oom_streak++, 4));
        else     m.oom_streak = 0;
    }
    RAD_ERR("model %s: not loaded: %s", m.entry.name.c_str(), why.c_str());
    front_.fail(m.entry.name, why, code, retry_ms);
}

bool Fleet::demanded(const Model& m) {
    if (m.pinned.load(std::memory_order_acquire)) return true;
    const server::Front::Activity a = front_.activity(m.entry.name);
    if (a.leases > 0 || a.waiting > 0) return true;
    std::lock_guard<std::mutex> lk(mu_);
    return admin_waits_.count(m.entry.name) > 0;
}

bool Fleet::cancel_load(const std::string& name, bool unwanted) {
    Model* m = find(name);
    if (!m) return false;
    const bool wanted = demanded(*m);
    if (unwanted && wanted) return false;
    std::lock_guard<std::mutex> lk(mu_);
    /* Not started yet (queued, or behind work of its own): its demand goes. A request waiting
     * asks again on its own (Front::wait), so this is only done when none does. */
    if (!wanted) {
        demands_.erase(std::remove(demands_.begin(), demands_.end(), name), demands_.end());
        dropped_.push_back(name);
    }
    const int op = m->op.load();
    if (op != kLoad && op != kRestore) return false;
    const int kind = unwanted ? kCancelUnwanted : kCancelAlways;
    if (m->cancel.load() < kind) m->cancel.store(kind);
    return true;
}

bool Fleet::stop_here(Model& m) {
    int c = m.cancel.load();
    /* A request that came since the admin load's client left keeps the load. */
    if (c == kCancelUnwanted) {
        const int to = demanded(m) ? kCancelNone : kCancelStopped;
        if (m.cancel.compare_exchange_strong(c, to)) c = to;
    }
    return c != kCancelNone;
}

void Fleet::stay_cold(Model& m) {
    m.room_retries = 0;
    m.load_again = false;
    m.warm.store(false);
    {
        std::lock_guard<std::mutex> lk(mu_);
        m.resident = false;
        m.cards.clear();
    }
    front_.abandon(m.entry.name);
}

/* Called as the op ends with Model::cancel raised, at a safe point or after the op came through
 * all of them. An unload's cancel unloads what was built, draining what it served meanwhile; a
 * device fence that refuses keeps it serving. An admin client's that left keeps a model that came
 * in, or stayed parked. Either leaves one with nothing built cold. */
void Fleet::finish_cancel(Model& m) {
    const int kind = m.cancel.load();
    m.load_again = false;
    if (m.engine && kind == kCancelAlways) (void)unload(m, fc_.drain_timeout_ms, "its load was cancelled");
    bool stopped = false;
    if (!m.engine) {
        stay_cold(m);
        RAD_INFO("model %s: its load was cancelled; it stays cold", m.entry.name.c_str());
        stopped = true;
    } else if (m.parked) {
        /* A restore that stopped, or whose unload a fence refused: parked again, not loading. */
        front_.abandon(m.entry.name);
        front_.set_parked(m.entry.name, true);
        RAD_INFO("model %s: its restore was cancelled; it stays parked", m.entry.name.c_str());
        stopped = kind != kCancelAlways;
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (stopped) ++m.cancels;
    int expect = kind;
    m.cancel.compare_exchange_strong(expect, kCancelNone);
}

bool Fleet::start_op(Model& m, int op) {
    int expect = kIdle;
    if (!m.op.compare_exchange_strong(expect, op)) return false;
    if (op == kLoad || op == kRestore) front_.loading(m.entry.name);
    if (m.worker.joinable()) m.worker.join();
    m.worker = std::thread([this, &m, op] {
        if (op == kLoad) load_op(m);
        else if (op == kRestore) restore_op(m);
        else if (op == kEvict) park_op(m, "idle for its ttl");
        else if (op == kUnloadIdle) {
            const bool gone = unload(m, fc_.drain_timeout_ms,
                                     "its prefix cache went unused for its ttl");
            /* A one-model process leaves entirely, so the idle server gives its cards back and
             * the launcher starts a fresh one on the next request. A multi-model process keeps
             * serving the others; this model comes back on demand. */
            if (gone && models_.size() == 1 && !g_stop.load() &&
                !m.pinned.load(std::memory_order_acquire)) {
                const server::Front::Activity a = front_.activity(m.entry.name);
                if (a.leases == 0 && a.waiting == 0) {
                    RAD_INFO("model %s: prefix cache idle; stopping the server (the next request "
                             "loads it again)", m.entry.name.c_str());
                    g_stop.store(true);
                }
            }
        }
        else if (op == kFill) fill_op(m);
        else if (op == kYield) yield_op(m);
        /* A cancel asked up to the moment the op goes idle is seen here, past the last safe point. */
        for (;;) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (m.cancel.load() == kCancelNone) {
                    m.op.store(kIdle);
                    break;
                }
            }
            finish_cancel(m);
        }
        if (std::exchange(m.load_again, false)) demand(m.entry.name);
        std::lock_guard<std::mutex> lk(mu_);
        cv_.notify_all();
    });
    return true;
}

void Fleet::park_op(Model& m, const std::string& why) {
    if (!m.engine || m.parked) return;
    if (m.entry.park.ram == ParkSpec::Ram::Never || park(m, {}, why) < 0) unload(m, fc_.drain_timeout_ms, why);
}

/* A parked model's chunks whose only copy is on the drive come into host memory a batch at a
 * time while the fleet is quiet (§8.6), so its next restore copies over the link. They are
 * copies of copies: make_host_room lets them go first. */
void Fleet::fill_op(Model& m) {
    if (!m.engine || !m.parked) return;
    // Size and reserve the fill together with parks and load reservations. The transfer itself
    // runs without room_mu_: a slow drive must not hold up another model's room decision.
    std::unique_lock<std::recursive_mutex> room_lock(room_mu_);
    /* A GiB at a time: a restore asked for meanwhile waits for one batch at most. */
    constexpr int64_t kBatch = (int64_t)1 << 30;
    if (host_room() - kFillSlack - Engine::kRefillHost < kBatch) {
        /* Snapshot stores of parked models are worth less than weights on the drive: pinning one
         * again takes a fraction of a second, reading a GiB back from the drive far longer. */
        std::vector<Model*> parked;
        for (auto& o : models_)
            if (o->engine && o->parked && (o.get() == &m || o->op.load() == kIdle)) parked.push_back(o.get());
        (void)release_spares(parked, [&] {
            return host_room() >= kBatch + kFillSlack + Engine::kRefillHost;
        });
    }
    /* The fill's own refill holds up to Engine::kRefillHost while it runs. */
    const int64_t room = host_room() - kFillSlack - Engine::kRefillHost;
    /* No room: asked again after a while, not every scheduler round. */
    if (room < kBatch / 4) {
        fill_wait_ns_.store(rad_mono_ns() + 5000000000ull);
        return;
    }
    const int64_t budget = std::min(room, kBatch);
    const int64_t reserved = budget + Engine::kRefillHost;
    host_reserve_.fetch_add(reserved);
    room_lock.unlock();
    const auto t0 = std::chrono::steady_clock::now();
    int64_t n;
    {
        struct FillReservation {
            std::atomic<int64_t>& total;
            int64_t bytes;
            ~FillReservation() { total.fetch_sub(bytes); }
        } hold{ host_reserve_, reserved };
        n = m.engine->fill_host(budget);
    }
    if (n < 0) {
        RAD_WARN("model %s: reading its parked copy into host memory failed: %s", m.entry.name.c_str(),
                 rad_dev_last_error());
        std::lock_guard<std::mutex> lk(mu_);
        m.filled = -1;   /* not tried again this park */
        return;
    }
    /* Every chunk filled has its drive copy, so the host copies may go whenever host memory is
     * wanted. */
    {
        std::lock_guard<std::mutex> slk(m.spill_mu);
        if (!m.spill.joinable() || (m.spill_end && m.spill_end->load())) {
            if (m.spill.joinable()) m.spill.join();
            m.spill_done = std::make_shared<std::atomic<bool>>(true);
        }
    }
    const int64_t rest = dev_page_fillable(m.engine->owner());
    std::lock_guard<std::mutex> lk(mu_);
    m.filled += n;
    m.fill_s += secs_since(t0);
    if (rest == 0 || host_room() - kFillSlack < kBatch / 4)
        RAD_INFO("model %s: %s of its parked copy read into host memory in %.1f s%s", m.entry.name.c_str(),
                 humanb(m.filled).c_str(), m.fill_s,
                 rest > 0 ? (", " + humanb(rest) + " left on the drive (host memory is full)").c_str() : "");
}

void Fleet::restore_op(Model& m) {
    if (!m.engine) {
        load_op(m);
        return;
    }
    if (!m.parked) return;
    const auto t0 = std::chrono::steady_clock::now();
    front_.loading(m.entry.name);
    std::optional<InFlight> in_flight;
    in_flight.emplace(loads_in_flight_);
    settle_flex();
    join_spill(m);
    std::map<int, int64_t> need = parked_need_bytes(m.engine.get());
    /* A one-step model (§7.5) whose cards lack the room for all of it right now serves at once,
     * its weights parked in host memory read in place, rather than wait for room or move another
     * model for it: each of its requests reads them over the link once, as the restore would. */
    bool in_place = false;
    if (m.engine->one_step() && m.entry.park.restore == ParkSpec::Restore::Auto) {
        const std::map<int, int64_t> part = parked_need_bytes(m.engine.get(), true);
        in_place = part != need && !fits_free(need);
        if (in_place) need = part;
    }
    std::string why;
    /* A parked model comes back on its own cards. A fresh load could pick others, but needs as
     * much room; it is worth it only where other homogeneous card choices exist, and only after a
     * while. */
    size_t eligible = 0;
    for (const auto& grp : group_by_arch(cards_of(m)))
        if (grp.size() >= m.cards.size()) eligible += grp.size();
    const bool elsewhere = eligible > m.cards.size();
    std::unique_lock<std::recursive_mutex> room(room_mu_, std::defer_lock);
    int rrc = RAD_OK;
    bool yielded = false;
    /* Held across restore_op (including any fallback into load_op) so one request's total wait
     * never gets a second swap-hold window. */
    const WaitClock wait_clock(m.wait_since_ns);
    for (;;) {
        /* Until it has given way, it waits a short while at a time, so the check below runs. */
        (void)make_room_waiting(m, need, &why, {}, yielded ? -1 : 2000);
        /* Asked to stop (finish_cancel decides what becomes of it). */
        if (stop_here(m)) return;
        room.lock();
        rrc = make_room(m, need, &why);
        if (rrc >= 0 || g_stop.load()) break;
        const double waited = secs_since(t0);
        /* If every card `need` asks for is already empty of all other models, first trim kept
         * queues all the way to 0; if the old parked footprint still exceeds the empty card's
         * current free VRAM (e.g. one-time ROCr runtime/code-object growth from other models),
         * waiting until load_timeout cannot free more memory -- fall back to a fresh load now. */
        bool all_empty = !need.empty();
        for (const auto& [c, _] : need)
            if (!card_empty(c, &m)) { all_empty = false; break; }
        if (all_empty && close_idle_queues(m, need) > 0) {
            rrc = make_room(m, need, &why);
            if (rrc >= 0 || g_stop.load()) break;
        }
        if ((all_empty && waited > 3.0) || (elsewhere && waited > 20.0) ||
            waited * 1000.0 > (double)fc_.load_timeout_ms)
            break;
        /* Two returning models can each hold what is left of them where the other needs room,
         * and neither leaves while it waits: this one gives all of its part on the cards up and
         * waits on. If both do, whichever asks next has the room. */
        if (!yielded && waited > 2.0) {
            yielded = true;
            RAD_INFO("model %s: waiting to come back beside another model that waits; it parks "
                     "the rest of itself meanwhile", m.entry.name.c_str());
            (void)park(m, {}, "giving way to another model's return");
            /* A yielding park may launch a background disk-tier spill thread; join it before
             * continuing so it can never outlive the unpark below. */
            join_spill(m);
            need = parked_need_bytes(m.engine.get(), in_place);
        }
        room.unlock();
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    /* Stopping: it stays parked, rather than start a fresh load the shutdown would wait for. */
    if (rrc < 0 && g_stop.load()) {
        room.unlock();
        return;
    }
    if (rrc < 0) {
        RAD_INFO("model %s: no room to come back on card(s) %s (%s); it loads fresh",
                 m.entry.name.c_str(), cards_str(m.cards).c_str(), why.c_str());
        if (!unload(m, 0, "it could not come back on its cards")) {
            front_.fail(m.entry.name, "device fence prevents restore reload", "load_failed", 15000);
            return;
        }
        room.unlock();
        in_flight.reset();
        load_op(m);
        return;
    }
    const double room_s = secs_since(t0);
    /* Guarantee no background spill thread from an earlier or yielding park is running across
     * unpark() / unpark_live(). */
    join_spill(m);
    std::string w;
    /* Its snapshot store (if a squeeze on host memory released it) and the refill staging buffer
     * both pin host memory inside unpark(). Make room aggressively (spilling parked copies to
     * disk and unloading idle models if needed) and reserve the combined amount; if the host
     * still cannot stay above host_floor_, unload and hand off to load_op() rather than pinning
     * straight into the kernel OOM killer. */
    const int64_t pin = m.engine->host_spare_released();
    const int64_t need_host = pin + Engine::kRefillHost;
    if (!make_host_room(need_host, &m, /*force=*/true, /*unload_parked=*/true)) {
        RAD_INFO("model %s: no host room for %s restore pin above host floor; it loads fresh",
                 m.entry.name.c_str(), humanb(need_host).c_str());
        if (!unload(m, 0, "no host room for its restore")) {
            front_.fail(m.entry.name, "device fence prevents restore reload", "load_failed", 15000);
            return;
        }
        room.unlock();
        in_flight.reset();
        load_op(m);
        return;
    }
    /* park.restore live, or a one-step model read in place: it serves at once, what is parked in
     * host memory read in place until it is moved. */
    int64_t live = 0;
    host_reserve_.fetch_add(need_host);
    const int urc = m.entry.park.restore == ParkSpec::Restore::Live || in_place
                        ? m.engine->unpark_live(&w, &live)
                        : m.engine->unpark(&w);
    host_reserve_.fetch_sub(need_host);
    if (urc < 0) {
        RAD_ERR("model %s: could not come back: %s", m.entry.name.c_str(), w.c_str());
        if (!unload(m, 0, "it could not come back")) {
            front_.fail(m.entry.name, "device fence prevents restore reload", "load_failed", 15000);
            return;
        }
        room.unlock();
        in_flight.reset();
        load_op(m);
        return;
    }
    /* What came back onto the cards: in place, `need` already left out what stays in host memory. */
    int64_t back = in_place ? 0 : -live;
    for (auto& [c, n] : need) back += n;
    const double took = secs_since(t0);
    {
        std::lock_guard<std::mutex> lk(mu_);
        m.parked = false;
        m.resident = true;
        m.out.clear();
        m.in_place = in_place && live > 0;
        m.restore_s = took;
        m.on_ns = rad_mono_ns();
        m.trip_s = took - room_s + (double)live / 25e9;   /* and the move behind it, over the link */
        ++m.restores;
        m.oom_streak = 0;
        m.seq = ++seq_;
    }
    trim_spares(m.cards);
    room.unlock();
    RAD_INFO("model %s: back on card(s) %s in %.2f s (%s moved back; room %.2f s, page-in %.2f s)%s",
             m.entry.name.c_str(), cards_str(m.cards).c_str(), took, humanb(back).c_str(), room_s,
             took - room_s,
             live <= 0  ? ""
             : in_place ? ("; serving, " + humanb(live) + " read in place from host memory (no room for it "
                           "on its cards)").c_str()
                        : ("; serving, " + humanb(live) + " read from host memory until it is moved").c_str());
    if (live > 0) start_promote(m);
    wake_together_partners(m);
}

void Fleet::wake_together_partners(const Model& m) {
    bool yielding = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& op : models_)
            if (op.get() != &m && op->waiting.load(std::memory_order_acquire) &&
                op->entry.priority >= m.entry.priority) {
                yielding = true;
                break;
            }
    }
    if (!yielding)
        for (const std::string& p : group_partners(m.entry.name, Group::Kind::Together))
            demand(p);
}

std::string Fleet::check_model_cards(const ModelEntry& e) const {
    for (int c : e.cards)
        if (std::find(cards_.begin(), cards_.end(), c) == cards_.end())
            return "models." + e.name + ": cards lists " + std::to_string(c) +
                   ", which is not a usable card here";
    const std::vector<int>& avail = e.cards.empty() ? default_cards() : e.cards;
    if (!avail.empty()) {
        size_t max_same_arch = 0;
        for (const auto& grp : group_by_arch(avail))
            max_same_arch = std::max(max_same_arch, grp.size());
        const int tp = std::max(e.cfg.tp, 1);
        if (tp > (int)max_same_arch) {
            if (tp <= (int)avail.size())
                return "models." + e.name + ": tp " + std::to_string(tp) + " needs " +
                       std::to_string(tp) + " cards of one GPU family; at most " +
                       std::to_string(max_same_arch) + " share a family among " +
                       cards_str(avail);
            return "models." + e.name + ": tp " + std::to_string(tp) + " needs " +
                   std::to_string(tp) + " cards; " + std::to_string(avail.size()) +
                   " are available";
        }
    }
    return {};
}

void Fleet::load_op(Model& m) {
    const std::string name = m.entry.name;
    const auto t0 = std::chrono::steady_clock::now();
    front_.loading(name);
    Config cfg = m.entry.cfg;
    cfg.card_headroom_mib = card_headroom_mib_;
    if (cfg.proceed_incompatible) Engine::print_unsupported_banner();
    if (!resolve_hf_model(cfg)) {
        fail(m, "its repository could not be fetched (see the log)", "weights_unavailable");
        return;
    }
    if (stop_here(m)) return;
    const InFlight in_flight(loads_in_flight_);
    settle_flex();
    { std::lock_guard<std::mutex> lk(flex_mu_); }   /* a growth already decided lands first */
    std::vector<int> chosen;
    std::string why;
    /* Its room on `chosen` until its start returns (Reservation); one per model. */
    auto reserve = [&](int64_t claim) {
        std::lock_guard<std::mutex> lk(mu_);
        for (const Reservation& r : reserved_)
            if (r.m == &m) return;
        Reservation r;
        r.m = &m;
        r.cards = chosen;
        r.claim = claim;
        reserved_.push_back(r);
    };
    auto drop_reservation = [&] {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < reserved_.size(); ++i)
            if (reserved_[i].m == &m) { reserved_.erase(reserved_.begin() + (long)i); break; }
    };
    /* Its host pools, and a GiB for the load's staging windows and the small pinned buffers of
     * bring-up. */
    const int64_t pools = cfg.host_pool_mib * kMiB * std::max(cfg.tp, 1) + ((int64_t)1 << 30);
    struct Unreserve {
        std::atomic<int64_t>* r;
        std::atomic<int64_t>* mine;
        ~Unreserve() { r->fetch_sub(mine->exchange(0)); }
    } unreserve{ &host_reserve_, &m.pools_held };
    /* One WaitClock spans the entire load_op after choose_cards (host-pool wait, VRAM-guess wait,
     * and grant/host waits during engine bring-up) so sequential waits share one swap-hold bound. */
    std::optional<WaitClock> wait_clock;
    {
        std::unique_lock<std::recursive_mutex> room(room_mu_);
        if (!choose_cards(m, cfg, &chosen, &why)) {
            fail(m, why, "unsupported");
            return;
        }
        wait_clock.emplace(m.wait_since_ns);
        if (use_broker()) {
            /* The engine pins its own host pools at bring-up (an expert host pool on every rank,
             * a checkpoint store): parked copies make way first, so the host keeps its floor. A
             * load that cannot have that room does not start: pinning past the floor gets the
             * process killed by the kernel. The budget is what parks' copies may fill; a load is
             * held to the floor alone. A load in flight counts twice until it ends (its
             * reservation and the pools it has already pinned), so the room is waited for, for as
             * long as VRAM's: a model at work holds its memory until its work ends. This comes before
             * any VRAM is reserved: a load holding VRAM while it waits for host memory, and a parked
             * model pinning that memory while it waits for that VRAM, would wait for each other.
             * Beside a load waiting for host memory it does not start either: two that cannot
             * both fit would wait for each other until both time out. One that could not have the
             * room with every model it may take from unloaded fails at once, evicting nothing. */
            bool perm = false;
            if (std::string w = never_fits(m, pools, &perm); !w.empty()) {
                room.unlock();
                fail(m, w, perm ? "unsupported" : "insufficient_memory");
                return;
            }
            int64_t free_host = 0;
            bool excl_blocked = false;
            const bool warm = m.warm.load();
            const int64_t host_tries = warm ? 1 : std::max<int64_t>(fc_.load_timeout_ms / 200, 1);
            {
                /* Raise waiting_host while polling so passing_on() sees this load as waiting
                 * (not passing) and /admin/fleet reports the wait reason. Serialize exclusive
                 * partners before reserving host pools so two cold exclusive models never deadlock
                 * holding host memory while waiting on each other for VRAM. */
                const Raised host_flag(m.waiting_host);
                for (int64_t i = 0; i < host_tries && !stop_here(m); ++i) {
                    excl_blocked = exclusive_partner_yields(m);
                    if (excl_blocked) {
                        if (g_stop.load() || warm) break;
                        room.unlock();
                        std::this_thread::sleep_for(std::chrono::milliseconds(200));
                        room.lock();
                        continue;
                    }
                    /* A load in flight counts twice, so beside one parked models go only once that
                     * has had time to pass. With none in flight the figure is exact and they go at
                     * once: a load does not wait ten seconds for memory an idle model pins. */
                    const bool exact = !loading_beside(m);
                    (void)make_host_room(pools, &m, !warm, !warm && (exact || i >= 50),
                                         !warm && (i >= 150 || (exact && i >= 10)));
                    free_host = host_available() - host_reserve_.load() - host_floor_;
                    if ((free_host >= pools && !host_wait_ahead(m)) || g_stop.load() || warm) break;
                    /* Every other model is unloaded: the host has no more to give. */
                    if (exact && i >= 10 && alone_on_host(m)) break;
                    room.unlock();
                    std::this_thread::sleep_for(std::chrono::milliseconds(200));
                    room.lock();
                }
            }
            if (stop_here(m)) {
                room.unlock();
                return;
            }
            if (g_stop.load()) {
                room.unlock();
                return;
            }
            if (excl_blocked) {
                room.unlock();
                if (!demanded(m)) {
                    front_.abandon(name);
                } else if (m.room_retries < 1 && !warm) {
                    ++m.room_retries;
                    if (!stop_here(m) && !g_stop.load() && demanded(m))
                        m.load_again = true;
                    else if (!stop_here(m))
                        front_.abandon(name);
                } else {
                    fail(m, "an exclusive partner is still loading", "load_timeout");
                }
                return;
            }
            if (free_host < pools) {
                const std::string w = "it pins " + humanb(pools) + " of host memory and only " +
                                      humanb(std::max<int64_t>(free_host, 0)) +
                                      " can be made free above the host's floor (" + humanb(host_floor_) +
                                      ", memory.host-floor-mib)";
                room.unlock();
                fail(m, w, "insufficient_memory");
                return;
            }
            m.pools_held.store(pools);
            host_reserve_.fetch_add(pools);
        }
        /* Room for the guess before the start: kernels allocate while the model declares (a
         * collective's buffers), before the grant could make room for the exact claim. Room
         * another model's load or park holds for the moment is waited for, not failed on. */
        if (use_broker()) {
            int64_t guess = first_guess(m.claim, cfg);
            /* A tiered plan keeps most of a large container in host memory, so the container is
             * no guess of its share of a card: never more than nine tenths of the smallest card. */
            if (const int64_t smallest = smallest_card(chosen); smallest != INT64_MAX)
                guess = std::min(guess, smallest / 10 * 9);
            std::map<int, int64_t> need;
            for (int c : chosen) need[c] = guess;
            std::string w;
            room.unlock();
            /* Its guess is reserved as soon as the room is found, so a load starting beside it
             * does not choose the same room; the grant replaces it with the exact claim. */
            const int grc = make_room_waiting(m, need, &w, [&] { reserve(guess); },
                                              m.warm.load() ? 0 : -1);
            room.lock();
            if (g_stop.load()) {
                room.unlock();
                return;
            }
            if (stop_here(m)) {
                drop_reservation();
                room.unlock();
                return;
            }
            if (grc < 0 && m.warm.load()) {
                room.unlock();
                fail(m, w, "insufficient_memory");
                return;
            }
            /* Never fall through and launch concurrently beside an active exclusive partner:
             * release our host reservation and retry once the partner clears while still demanded. */
            if (grc < 0 && (exclusive_partner_yields(m) || !exclusive_victims(m).empty())) {
                drop_reservation();
                room.unlock();
                if (m.room_retries < 20 && demanded(m)) {
                    ++m.room_retries;
                    std::this_thread::sleep_for(std::chrono::milliseconds(500));
                    if (!stop_here(m) && !g_stop.load() && demanded(m)) {
                        m.load_again = true;
                    } else if (!stop_here(m)) {
                        front_.abandon(name);
                    }
                } else if (!demanded(m)) {
                    front_.abandon(name);
                } else {
                    fail(m, w.empty() ? "exclusive partner is still active" : w, "insufficient_memory");
                }
                return;
            }
            /* No room found: reserved all the same, since it starts anyway. */
            reserve(guess);
        }
        trim_spares(chosen);
        reopen_queues(chosen);
    }
    cfg.devices = chosen;
    cfg.report_once = m.loads > 0;
    RAD_INFO("model %s: loading on card(s) %s", name.c_str(), cards_str(chosen).c_str());
    auto e = std::make_shared<Engine>(cfg);
    if (use_broker()) {
        m.broker = std::make_unique<LoadBroker>();
        m.broker->f = this;
        m.broker->m = &m;
        e->set_broker(m.broker.get());
    }
    e->set_front(&front_, m.entry.aliases);
    {
        std::lock_guard<std::mutex> lk(mu_);
        m.engine = e;   /* the grant reads its owner id */
    }
    const Raised starting(m.starting);
    std::map<int, int64_t> start_free;
    for (int c : chosen) start_free[c] = free_on(c);
    auto watch = std::make_unique<StallWatch>("startup", 120000);
    m.room_retry.store(false);
    m.no_room.clear();
    const int s = e->start();
    if (s < 0) {
        watch.reset();
        /* Host memory it can never have (never_fits): a model this host cannot run, never started
         * again. */
        const int st = m.no_room.empty() ? s : RAD_E_UNSUPPORTED;
        /* Out of memory while other loads were starting beside it: the room it was granted was
         * someone's in flight, so it starts again rather than fail what is queued for it. */
        const bool beside = st == RAD_E_NOMEM && loads_in_flight_.load() > 1;
        /* Stopped (cancel): it neither starts again nor fails. Decided here, once. */
        const bool stop = stop_here(m);
        const bool want_retry = (m.room_retry.exchange(false) || beside) && m.room_retries < 20 &&
                                !m.warm.load() && m.no_room.empty() && !stop;
        const bool retry = want_retry && demanded(m);
        const bool abandon_undemanded = want_retry && !demanded(m);
        if (!retry && !abandon_undemanded && !m.warm.load() && !stop) e->print_startup_report(s);
        drop_reservation();
        std::map<int, int64_t> held;
        for (int c : chosen) held[c] = dev_owner_bytes(e->owner(), c);
        bool any_engine = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            m.engine.reset();
            for (const auto& o : models_)
                if (o->engine) { any_engine = true; break; }
        }
        e.reset();
        wait_pages(start_free, held);
        trim_host_caches(/*drop_pinned_pools=*/!any_engine);
        reclaim_cards(m, chosen);
        if (stop) return;
        if (abandon_undemanded) {
            front_.abandon(name);
            return;
        }
        if (retry) {
            ++m.room_retries;
            RAD_INFO("model %s: its room is held by loads that start after it; it starts again once "
                     "they are in", name.c_str());
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            if (!stop_here(m) && !g_stop.load() && demanded(m)) {
                m.load_again = true;
            } else if (!stop_here(m)) {
                front_.abandon(name);
            }
            return;
        }
        fail(m,
             m.no_room.empty() ? std::string("startup failed with ") + rad_strerror(st) + " (see the log)"
                               : std::exchange(m.no_room, {}),
             load_code(st));
        return;
    }
    m.room_retries = 0;
    auto measure_charge = [&](int owner, std::map<int, int64_t>* card_charge) -> int64_t {
        int64_t charge = 0;
        for (int c : chosen) {
            const int64_t held = std::max<int64_t>(dev_owner_bytes(owner, c),
                                                   m.broker ? m.claim : 0);
            card_charge->emplace(c, held);
            charge = std::max(charge, held);
        }
        return charge;
    };
    if (m.cancel.load() == kCancelAlways) {
        std::map<int, int64_t> card_charge;
        const int64_t charge = measure_charge(e->owner(), &card_charge);
        {
            std::lock_guard<std::mutex> lk(mu_);
            m.cards = chosen;
            m.charge = charge;
            m.card_charge = std::move(card_charge);
        }
        drop_reservation();
        return;
    }
    {
        int64_t cap = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            cap = m.max_in_flight_override > 0 ? m.max_in_flight_override : fc_.max_in_flight;
        }
        if (cap > 0 && e->max_seqs() > 0)
            (void)e->set_max_in_flight(std::min<int64_t>(cap, e->max_seqs()));
    }
    Engine* raw = e.get();
    m.ended = std::make_shared<std::atomic<bool>>(false);
    m.serve = std::thread([raw, done = m.ended, w = std::move(watch)]() mutable {
        const int rc = raw->serve(std::move(w));
        if (rc < 0 && !raw->startup_report_printed()) raw->print_startup_report(rc);
        done->store(true);
    });
    while (!raw->serving() && !m.ended->load() && !g_stop.load())
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    drop_reservation();
    if (!raw->serving()) {
        e->request_stop(0);
        if (m.serve.joinable()) m.serve.join();
        {
            std::lock_guard<std::mutex> lk(mu_);
            m.engine.reset();
        }
        e.reset();
        front_.detach(name, 0);
        reclaim_cards(m, chosen);
        if (stop_here(m)) return;
        fail(m, "it stopped before it served (see the log)", "load_failed");
        return;
    }
    /* What it holds on each card: everything its engine allocated, never below the grant. */
    std::map<int, int64_t> card_charge;
    const int64_t charge = measure_charge(raw->owner(), &card_charge);
    const double took = secs_since(t0);
    {
        std::lock_guard<std::mutex> lk(mu_);
        m.cards = chosen;
        m.last_cards = chosen;
        m.charge = charge;
        m.card_charge = std::move(card_charge);
        m.load_s = took;
        m.on_ns = rad_mono_ns();
        ++m.loads;
        m.oom_streak = 0;
        m.error.clear();
        m.error_code.clear();
        m.resident = true;
        m.parked = false;
        m.in_place = false;
        m.out.clear();
        m.seq = ++seq_;
    }
    RAD_INFO("model %s: loaded on card(s) %s in %.1f s, holding %s a card (paging owner %d)", name.c_str(),
             cards_str(chosen).c_str(), took, humanb(m.charge).c_str(), m.engine ? m.engine->owner() : 0);
    wake_together_partners(m);
}

/* Nothing waits and nothing moves: no request queued for a model, no load, restore or park
 * running, no background write. */
bool Fleet::quiet() {
    if (loads_in_flight_.load() > 0) return false;
    for (auto& mp : models_) {
        const Model& m = *mp;
        if (m.op.load() != kIdle) return false;
        if (m.spilling()) return false;
        const server::Front::Activity a = front_.activity(m.entry.name);
        if (a.waiting > 0) return false;
    }
    return true;
}

/* §8.6: the next model of the warm-up loads while the fleet is quiet. It stops for good once a
 * load would have nowhere to put what it displaces, or once a warm load made something unload. */
void Fleet::warm_tick() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!warming_.empty()) {
            Model* w = find(warming_);
            if (w && w->op.load() != kIdle) return;
            warming_.clear();
        }
        if (warm_.empty()) return;
    }
    int64_t unloads = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& mp : models_) unloads += mp->unloads;
    }
    auto stop = [&](const std::string& why) {
        RAD_INFO("warm-up: stops: %s", why.c_str());
        std::lock_guard<std::mutex> lk(mu_);
        warm_.clear();
    };
    if (warm_unloads_ >= 0 && unloads > warm_unloads_) return stop("a warm load made another model unload");
    if (!quiet()) return;
    for (;;) {
        std::string name;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (warm_.empty()) break;
            name = warm_.front();
            warm_.pop_front();
        }
        Model* m = find(name);
        if (!m || m->engine || m->entry.pin) continue;
        /* What it displaces needs no room elsewhere: a parked model's weights leave by an
         * unmap and come back from their container (dev_page_refilled), and its KV cache and
         * transients are dropped. A warm load that still made something unload ends the warm-up
         * above. */
        if (warm_unloads_ < 0) warm_unloads_ = unloads;
        m->warm_uses = front_.activity(name).uses;
        m->warm.store(true);
        size_t left;
        {
            std::lock_guard<std::mutex> lk(mu_);
            left = warm_.size();
        }
        RAD_INFO("warm-up: loading %s (%zu more after it)", name.c_str(), left);
        if (!start_op(*m, kLoad)) {
            m->warm.store(false);
            continue;
        }
        std::lock_guard<std::mutex> lk(mu_);
        warming_ = name;
        return;
    }
    RAD_INFO("warm-up: every model has been loaded once");
}

/* §8.6: a parked model with copies only on the drive gets host memory while the fleet is quiet,
 * the highest priority first, then the most recently used. */
void Fleet::fill_tick() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!warm_.empty() || !warming_.empty()) return;
    }
    if (rad_mono_ns() < fill_wait_ns_.load() || !quiet()) return;
    Model* best = nullptr;
    uint64_t best_used = 0;
    for (auto& mp : models_) {
        Model& m = *mp;
        if (m.op.load() != kIdle || !m.engine || !m.parked || m.filled < 0) continue;
        if (m.spilling()) continue;
        if (dev_page_fillable(m.engine->owner()) <= 0) continue;
        const uint64_t used = front_.activity(m.entry.name).last_used_ns;
        if (!best || m.entry.priority > best->entry.priority ||
            (m.entry.priority == best->entry.priority && used > best_used)) {
            best = &m;
            best_used = used;
        }
    }
    if (best) {
        /* Optional warming commits host mappings and submits copies. Do not start another batch
         * while a response holds any engine: "quiet" above excludes pending lifecycle work,
         * not active serving. A request arriving after this check may overlap the current batch;
         * the next batch waits for it. Demand-driven restore is unaffected. */
        for (const auto& model : models_)
            if (front_.activity(model->entry.name).leases > 0) return;
        (void)start_op(*best, kFill);
    }
}

/* A live restore's rest that found no device memory (an allocation of another model's took it
 * meanwhile) is tried again every few seconds, while the model serves from host memory. */
void Fleet::promote_tick() {
    const uint64_t now = rad_mono_ns();
    for (auto& mp : models_) {
        std::unique_lock<std::recursive_mutex> room(room_mu_, std::try_to_lock);
        if (!room.owns_lock()) return;
        Model& m = *mp;
        if (m.op.load() != kIdle || !m.engine || !m.resident || m.parked) continue;
        if (now - m.promote_ns < 5000000000ull) continue;
        if (m.spilling()) continue;
        if (dev_page_live_bytes(m.engine->owner()) <= 0) continue;
        bool in_place;
        std::vector<int> cards;
        {
            std::lock_guard<std::mutex> lk(mu_);
            in_place = m.in_place;
            cards = m.cards;
        }
        if (in_place && free_room(cards) < kPromoteChunk) continue;
        m.promote_ns = now;
        start_promote(m);
    }
}

/* Once a second. A busy model whose expert slab could grow and finds no free memory on its cards
 * (Engine::expert_flex_wanted) takes room from a neighbour that has been idle a long time: one
 * that may park to host memory, of no higher priority, outside its together group, with no
 * request for at least 30 s and thirty times what its way back costs. A park of only what the
 * slab wants, so the neighbour's next request pays a short restore and takes the room back first
 * (reclaim_flex). A grown slab speeds a tiered model's decode by up to a tenth (two R9700 cards),
 * so the bar is set where the neighbour's restore is rare against that. One neighbour at a time,
 * each asked at most once a minute. */
void Fleet::xflex_tick() {
    const uint64_t now = rad_mono_ns();
    if (now - xflex_ns_ < 1000000000ull) return;
    xflex_ns_ = now;
    if (loads_in_flight_.load() > 0) return;
    for (auto& mp : models_)
        if (mp->op.load() == kYield) return;
    std::unique_lock<std::recursive_mutex> room(room_mu_, std::try_to_lock);
    if (!room.owns_lock()) return;
    for (auto& mp : models_) {
        Model& m = *mp;
        if (m.op.load() != kIdle || !m.engine || m.parked || !m.resident) continue;
        const int64_t w = m.engine->expert_flex_wanted();
        if (w <= 0) continue;
        if (front_.activity(m.entry.name).leases <= 0) continue;
        const std::vector<std::string> partners = group_partners(m.entry.name, Group::Kind::Together);
        /* Card lists change under mu_ on the workers (a load, an unload). */
        std::vector<std::vector<int>> cards(models_.size());
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (size_t i = 0; i < models_.size(); ++i) cards[i] = models_[i]->cards;
        }
        const std::vector<int>& mine = cards[(size_t)(&mp - &models_[0])];
        Model* pick = nullptr;
        double pick_idle = 0;
        for (auto& op : models_) {
            Model& o = *op;
            if (&o == &m || o.op.load() != kIdle || !o.engine || o.parked || !o.resident) continue;
            if (o.entry.pin || o.pinned.load(std::memory_order_acquire) ||
                o.entry.priority > m.entry.priority) continue;
            if (o.entry.park.ram == ParkSpec::Ram::Never) continue;
            if (std::find(partners.begin(), partners.end(), o.entry.name) != partners.end()) continue;
            if (o.yield_ns && now - o.yield_ns < 60000000000ull) continue;
            bool shared = false;
            for (int c : cards[(size_t)(&op - &models_[0])])
                shared = shared || std::find(mine.begin(), mine.end(), c) != mine.end();
            if (!shared) continue;
            const server::Front::Activity a = front_.activity(o.entry.name);
            if (a.leases > 0 || a.waiting > 0 || o.engine->background_jobs() > 0) continue;
            /* Never park one member of an active/protected together group under xflex pressure. */
            bool partner_protected = false;
            for (const std::string& p : group_partners(o.entry.name, Group::Kind::Together)) {
                Model* pm = find(p);
                if (!pm || pm == &o || !pm->engine || pm->parked) continue;
                const server::Front::Activity pa = front_.activity(pm->entry.name);
                if (pm->op.load() != kIdle || pm->entry.pin ||
                    pm->pinned.load(std::memory_order_acquire) ||
                    pm->entry.priority > m.entry.priority || pa.leases > 0 || pa.waiting > 0 ||
                    pm->engine->background_jobs() > 0) {
                    partner_protected = true;
                    break;
                }
            }
            if (partner_protected) continue;
            const uint64_t since = std::max(a.last_used_ns, o.on_ns);
            const double idle = since && now > since ? (double)(now - since) * 1e-9 : 0;
            const double back = std::max(o.restore_s, o.trip_s);
            if (idle < std::max(30.0, 30.0 * back)) continue;
            if (!pick || idle > pick_idle) { pick = &o; pick_idle = idle; }
        }
        if (!pick) continue;
        {
            std::lock_guard<std::mutex> lk(mu_);
            pick->yield_want.clear();
            for (int c : pick->cards)
                if (std::find(mine.begin(), mine.end(), c) != mine.end()) pick->yield_want[c] = w;
            pick->yield_for = m.entry.name;
            pick->yield_ns = now;
        }
        if (start_op(*pick, kYield)) return;
    }
}

void Fleet::pool_tick() {
    const uint64_t now = rad_mono_ns();
    if (fc_.virtuals.empty() || now - pool_ns_ < 500ull * 1000 * 1000) return;
    pool_ns_ = now;
    std::vector<CardRoom> all;
    bool have_rooms = false;
    for (const VirtualEntry& v : fc_.virtuals)
        for (const std::string& n : v.members)
            if (Model* m = find(n)) {
                bool check = false;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    check = (!m->engine || m->parked) && m->op.load() == kIdle;
                }
                if (!check) {
                    front_.set_room(n, false);
                    continue;
                }
                if (!have_rooms) {
                    all = rooms();
                    have_rooms = true;
                }
                front_.set_room(n, room_beside_busy(*m, &all));
            }
}

bool Fleet::room_beside_busy(Model& m, const std::vector<CardRoom>* cached_rooms) {
    int64_t claim = 0;
    std::vector<int> last;
    bool parked = false;
    int parked_owner = -1;
    std::vector<int> parked_cards;
    std::map<int, int64_t> parked_ar;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if ((m.engine && !m.parked) || m.op.load() != kIdle) return false;
        claim = m.claim;
        last = m.last_cards;
        if (m.parked && m.engine) {
            parked = true;
            parked_owner = m.engine->owner();
            parked_cards = m.cards;
            parked_ar = m.engine->parked_ar_bytes();
        }
    }
    const int tp = std::max(m.entry.cfg.tp, 1);
    std::vector<Resident> res = residents(&m);
    for (Resident& r : res) r.keep = r.keep || r.busy;
    keep_partners(m, &res);
    /* An exclusive partner leaves whatever happens: there is no room while one is busy, or at
     * work of its own (absent from the residents). */
    const std::vector<size_t> forced = exclusive_victims(m);
    for (size_t id : forced) {
        bool can_leave = false;
        for (const Resident& r : res) {
            const std::vector<size_t> ids = unit_ids(r);
            if (std::find(ids.begin(), ids.end(), id) != ids.end())
                can_leave = !r.busy && !r.pin && !r.keep && r.priority <= m.entry.priority;
        }
        if (!can_leave) return false;
    }
    const std::vector<CardRoom> owned = cached_rooms ? std::vector<CardRoom>() : rooms();
    const std::vector<CardRoom>& all = cached_rooms ? *cached_rooms : owned;
    if (parked && parked_owner >= 0 && !parked_cards.empty()) {
        std::map<int, int64_t> need = dev_page_out_bytes(
            parked_owner, m.entry.park.restore == ParkSpec::Restore::Live);
        for (const auto& [c, b] : parked_ar) need[c] += b;
        int64_t need_per_card = 0;
        for (const auto& [c, bytes] : need) need_per_card = std::max(need_per_card, bytes);
        RoomPlan plan;
        std::string why;
        if (plan_room(all, res, (int)parked_cards.size(), need_per_card, m.entry.priority, forced,
                      last, &parked_cards, &plan, &why, &need))
            return true;
    }
    const int64_t guess = first_guess(claim, m.entry.cfg);
    for (const std::vector<int>& grp : group_by_arch(cards_of(m))) {
        std::vector<CardRoom> open;
        for (const CardRoom& c : all)
            if (std::find(grp.begin(), grp.end(), c.card) != grp.end()) open.push_back(c);
        int64_t grp_guess = guess;
        if (claim == 0) {
            if (const int64_t smallest = smallest_card(grp); smallest != INT64_MAX)
                grp_guess = std::min(grp_guess, smallest / 10 * 9);
        }
        RoomPlan plan;
        std::string why;
        if ((int)open.size() >= tp && plan_room(open, res, tp, grp_guess, m.entry.priority, forced,
                                                last, nullptr, &plan, &why))
            return true;
    }
    return false;
}

void Fleet::yield_op(Model& m) {
    std::map<int, int64_t> want;
    std::string who;
    {
        std::lock_guard<std::mutex> lk(mu_);
        want = m.yield_want;
        who = m.yield_for;
    }
    if (!m.engine || m.parked || want.empty()) return;
    /* A park that would cost more than reloading it is not worth a faster slab: it stays. */
    (void)park(m, want, "idle while " + who + "'s experts can use its room");
}

void Fleet::reap() {
    for (auto& mp : models_) {
        Model& m = *mp;
        if (m.op.load() != kIdle) continue;
        std::unique_lock<std::recursive_mutex> room(room_mu_, std::try_to_lock);
        if (!room.owns_lock()) return;
        if (m.op.load() != kIdle || !m.engine || !m.ended || !m.ended->load()) continue;
        int idle = kIdle;
        if (!m.op.compare_exchange_strong(idle, kUnload)) continue;
        if (m.engine && m.ended && m.ended->load()) {
            if (m.serve.joinable()) m.serve.join();
            join_spill(m);   /* the background copy thread holds the engine */
            if (m.engine->prepare_unload() < 0) {
                front_.fail(m.entry.name, "device streams did not drain during unload",
                            "load_failed", 15000);
                fatal("model %s: refusing unsafe reap after producer shutdown; exiting for restart",
                      m.entry.name.c_str());
            }
            std::shared_ptr<Engine> gone;
            std::vector<int> was_on;
            {
                std::lock_guard<std::mutex> lk(mu_);
                gone = std::move(m.engine);
                m.resident = false;
                m.parked = false;
                m.out.clear();
                was_on.swap(m.cards);
                m.in_place = false;
            }
            gone.reset();
            front_.detach(m.entry.name, 0);
            reclaim_cards(m, was_on);
            fail(m, "it stopped while serving (see the log)", "load_failed");
        }
        m.op.store(kIdle);
    }
}

/* --prefix-cache-ttl-stop: normal TTL expiry still discards older conversations, but the engine
 * keeps the last cached conversation instead of expiring it and reports that here. The idle model is then
 * unloaded gracefully: unload() drains it, serve() writes --prefix-cache-save, and the next request
 * loads the model and its cache again. Every other expired entry still leaves as usual. A together
 * group leaves as one, as for the model ttl below; a kept (pinned or held) model and a parked one
 * stay. */
void Fleet::prefix_ttl_tick() {
    for (auto& mp : models_) {
        std::unique_lock<std::recursive_mutex> room(room_mu_, std::try_to_lock);
        if (!room.owns_lock()) return;
        Model& m = *mp;
        const Config& c = m.entry.cfg;
        if (!c.prefix_cache_ttl_stop || c.prefix_cache_ttl <= 0 || c.prefix_cache_save.empty())
            continue;
        if (m.op.load() != kIdle || !m.engine || m.parked || m.entry.pin) continue;
        if (!m.engine->prefix_ttl_stop_pending()) continue;
        const server::Front::Activity a = front_.activity(m.entry.name);
        if (a.leases > 0 || a.waiting > 0 || m.engine->background_jobs() > 0) continue;
        /* A together group leaves as one: do not unload while a loaded partner is active, has no
         * prefix-cache-ttl-stop of its own, or has not reached its own last-entry expiry. */
        bool partner_kept = false;
        for (const std::string& p : group_partners(m.entry.name, Group::Kind::Together)) {
            Model* pm = find(p);
            if (!pm || pm == &m) continue;
            if (pm->op.load() != kIdle) { partner_kept = true; break; }
            if (!pm->engine || pm->parked) continue;
            if (pm->entry.pin) { partner_kept = true; break; }
            const Config& pc = pm->entry.cfg;
            if (!pc.prefix_cache_ttl_stop || pc.prefix_cache_ttl <= 0 ||
                pc.prefix_cache_save.empty()) {
                partner_kept = true;
                break;
            }
            const server::Front::Activity pa = front_.activity(pm->entry.name);
            if (pa.leases > 0 || pa.waiting > 0 ||
                (pm->engine && pm->engine->background_jobs() > 0)) {
                partner_kept = true;
                break;
            }
            if (!pm->engine->prefix_ttl_stop_pending()) {
                partner_kept = true;
                break;
            }
        }
        if (partner_kept) continue;
        RAD_INFO("model %s: its last cached KV conversation would expire (prefix-cache-ttl): unloading it "
                 "gracefully instead of discarding the last cache", m.entry.name.c_str());
        (void)start_op(m, kUnloadIdle);
    }
}

void Fleet::ttl_tick() {
    const uint64_t now = rad_mono_ns();
    for (auto& mp : models_) {
        std::unique_lock<std::recursive_mutex> room(room_mu_, std::try_to_lock);
        if (!room.owns_lock()) return;
        Model& m = *mp;
        if (m.op.load() != kIdle || !m.engine || m.parked || m.entry.pin || m.entry.ttl_ms <= 0) continue;
        const server::Front::Activity a = front_.activity(m.entry.name);
        if (a.leases > 0 || a.waiting > 0 || !a.last_used_ns ||
            (m.engine && m.engine->background_jobs() > 0)) continue;
        if (now <= a.last_used_ns || now - a.last_used_ns < (uint64_t)m.entry.ttl_ms * 1000000ull) continue;
        /* A together group leaves as one: do not TTL-evict while any loaded partner is still
         * active or within its TTL window. */
        bool partner_kept = false;
        for (const std::string& p : group_partners(m.entry.name, Group::Kind::Together)) {
            Model* pm = find(p);
            if (!pm || pm == &m) continue;
            if (pm->op.load() != kIdle) { partner_kept = true; break; }
            if (!pm->engine || pm->parked) continue;
            if (pm->entry.pin) { partner_kept = true; break; }
            const server::Front::Activity pa = front_.activity(pm->entry.name);
            if (pa.leases > 0 || pa.waiting > 0 || (pm->engine && pm->engine->background_jobs() > 0)) {
                partner_kept = true;
                break;
            }
            if (pm->entry.ttl_ms <= 0 || !pa.last_used_ns || now <= pa.last_used_ns ||
                now - pa.last_used_ns < (uint64_t)pm->entry.ttl_ms * 1000000ull) {
                partner_kept = true;
                break;
            }
        }
        if (partner_kept) continue;
        start_op(m, kEvict);
    }
}

std::string Fleet::check(const std::string& text, const std::string& origin, FleetConfig* out,
                         bool dry_run) {
    FleetConfig& nf = *out;
    {
        LogErrors errors;
        if (fleet::parse(text, origin, &nf, dry_run) != RAD_OK)
            return "the file does not load: " + errors.text();
    }
    if (const std::string u = unsupported(nf); !u.empty())
        return "this build does not act on " + u + " yet";
    const Config& a = fc_.models.front().cfg;
    const Config& b = nf.models.front().cfg;
    const bool api_key_changed = dry_run && !b.api_key_env.empty()
                                     ? (a.api_key_env != b.api_key_env)
                                     : (a.api_key != b.api_key || a.api_key_env != b.api_key_env);
    if (a.host != b.host || a.port != b.port || api_key_changed ||
        a.radiance_home != b.radiance_home || a.kernel_hierarchy != b.kernel_hierarchy ||
        a.http_threads != b.http_threads || a.cors != b.cors || a.allow_hosts != b.allow_hosts ||
        a.keyless_remote_access != b.keyless_remote_access ||
        a.http_read_timeout_s != b.http_read_timeout_s ||
        a.http_write_timeout_s != b.http_write_timeout_s ||
        a.http_keep_alive_timeout_s != b.http_keep_alive_timeout_s ||
        a.http_max_body_mib != b.http_max_body_mib ||
        a.trusted_proxies != b.trusted_proxies ||
        nf.keepalive_ms != fc_.keepalive_ms ||
        nf.capabilities_cache != fc_.capabilities_cache ||
        nf.cards != fc_.cards)
        return "server: and cards: changes need a restart";
    /* Validate plugin-options only after confirming radiance_home / kernel_hierarchy did not
     * change, and never dlopen() during HTTP dry-run checks. Avoid reading the process plugin
     * registry while a concurrent Engine::start() may be appending to it. */
    {
        bool has_plugin_opts = false;
        for (const ModelEntry& e : nf.models)
            if (!e.cfg.plugin_options.empty()) { has_plugin_opts = true; break; }
        if (dry_run && has_plugin_opts && loads_in_flight_.load(std::memory_order_acquire) > 0)
            return "a model load is in flight; retry reload check once it finishes";
        LogErrors errors;
        if (check_plugin_options(nf, false, /*allow_dlopen=*/!dry_run) != RAD_OK)
            return errors.text().empty()
                       ? "plugin-options do not match what the plugins declare (see the log)"
                       : "plugin-options do not match what the plugins declare: " + errors.text();
    }
    /* A loaded single-model engine has already split its pools against these reserves. */
    if (nf.card_headroom_mib != fc_.card_headroom_mib)
        return "memory.card-headroom-mib changes need a restart";
    if (nf.host_mib != fc_.host_mib || nf.host_floor_mib != fc_.host_floor_mib ||
        nf.queue_reserve != fc_.queue_reserve)
        return "memory.host-mib, memory.host-floor-mib and memory.queue-reserve changes need a restart";
    for (const ModelEntry& e : nf.models)
        if (std::string err = check_model_cards(e); !err.empty()) return err;
    for (const auto& [c, mib] : nf.card_headroom_mib)
        if (std::find(cards_.begin(), cards_.end(), c) == cards_.end())
            return "memory.card-headroom-mib names card " + std::to_string(c) +
                   ", which is not a card this fleet uses";
    return {};
}

std::string Fleet::reload() {
    std::string text;
    if (!read_file_bytes(fc_.path, &text))
        return fc_.path + ": cannot read the configuration: " + std::strerror(errno);
    FleetConfig nf;
    if (std::string r = check(text, fc_.path, &nf); !r.empty()) return r;
    if (nf.log_set) log_set_level(nf.log);
    /* Work in flight finishes first, bounded so /admin/reload cannot wedge Fleet::loop() for
     * minutes behind a model waiting on load-timeout for room. */
    const auto wait_t0 = std::chrono::steady_clock::now();
    for (auto& m : models_) {
        while (m->op.load() != kIdle) {
            if (secs_since(wait_t0) > 5.0)
                return "model '" + m->entry.name + "' is busy; retry reload once it finishes";
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (m->worker.joinable()) m->worker.join();
        join_spill(*m);
    }
    std::vector<std::string> keep;
    for (const ModelEntry& e : nf.models) keep.push_back(e.name);
    /* Perform all required unloads before mutating models_, front_, history_, or fc_, so a device
     * memory fence preventing one model's unload leaves fleet and front state completely intact. */
    for (auto& mp : models_) {
        Model& m = *mp;
        if (std::find(keep.begin(), keep.end(), m.entry.name) != keep.end()) continue;
        if (!unload(m, fc_.drain_timeout_ms, "removed from the file"))
            return "model " + m.entry.name + ": device fence prevents removal";
    }
    auto is_reconfigured = [](const ModelEntry& a, const ModelEntry& b) {
        return a.args != b.args || a.cards != b.cards ||
               !same_option_values(a.cfg.plugin_options, b.cfg.plugin_options);
    };
    for (const ModelEntry& e : nf.models) {
        Model* m = find(e.name);
        if (!m) continue;
        if (is_reconfigured(m->entry, e) && !unload(*m, fc_.drain_timeout_ms, "its configuration changed"))
            return "model " + m->entry.name + ": device fence prevents reconfiguration";
    }
    /* Serialize models_/entry/fc_ mutations against live reclaim_host_room() / make_host_room(). */
    {
        std::lock_guard<std::recursive_mutex> room(room_mu_);
        for (size_t i = 0; i < models_.size();) {
            Model& m = *models_[i];
            if (std::find(keep.begin(), keep.end(), m.entry.name) != keep.end()) { ++i; continue; }
            /* A name the new file turned into a virtual id keeps its Front entry so the virtual
             * registration below flips it in place with no 404 window. */
            if (!std::any_of(nf.virtuals.begin(), nf.virtuals.end(),
                             [&](const VirtualEntry& v) { return v.name == m.entry.name; }))
                front_.remove(m.entry.name);
            history_.forget(m.entry.name);
            RAD_INFO("model %s: removed", m.entry.name.c_str());
            std::lock_guard<std::mutex> lk(mu_);
            models_.erase(models_.begin() + (long)i);
        }
        for (const ModelEntry& e : nf.models) {
            Model* m = find(e.name);
            const bool required = e.preloads(nf.models.size());
            if (!m) {
                auto nm = std::make_unique<Model>();
                nm->entry = e;
                nm->pinned.store(e.pin, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    models_.push_back(std::move(nm));
                }
                /* Empty members: a name a reload turned back into a model loses its routing in the
                 * same lock hold that registers it -- no request can see it registered but unrouted. */
                front_.add(e.name, e.aliases, nf.load_timeout_ms, required, {},
                           e.cfg.control_vector_slots > 0, e.cfg.max_ctx, false, e.capabilities,
                           e.cfg.lora, e.metadata, e.request_defaults);
                front_.seed_caps(e.name, caps_cache_.recall(e));
                RAD_INFO("model %s: added", e.name.c_str());
                continue;
            }
            const bool reconfigured = is_reconfigured(m->entry, e);
            if (reconfigured) {
                RAD_INFO("model %s: reconfigured", e.name.c_str());
                std::lock_guard<std::mutex> lk(mu_);
                m->claim = 0;
            }
            std::shared_ptr<Engine> live_eng;
            {
                std::lock_guard<std::mutex> lk(mu_);
                m->entry = e;
                m->pinned.store(e.pin, std::memory_order_release);
                live_eng = m->engine;
            }
            if (live_eng) live_eng->set_front_aliases(e.aliases);
            front_.update(e.name, e.aliases, nf.load_timeout_ms, required,
                          e.cfg.control_vector_slots > 0, e.cfg.max_ctx, e.capabilities, reconfigured,
                          e.cfg.lora, e.metadata, e.request_defaults);
            front_.seed_caps(e.name, caps_cache_.recall(e));
        }
        /* Virtual ids follow the file: (re)register the ones it names, drop the ones it does not. */
        for (const VirtualEntry& v : nf.virtuals) {
            front_.add(v.name, v.aliases, nf.load_timeout_ms, false, v.members, false, 0, v.balance,
                       {}, {}, v.metadata, v.request_defaults);
            front_.set_spill(v.name, v.spill);
        }
        for (const VirtualEntry& v : fc_.virtuals)
            if (!std::any_of(nf.virtuals.begin(), nf.virtuals.end(),
                             [&](const VirtualEntry& w) { return w.name == v.name; }) &&
                /* A name the new file turned back into a model keeps its entry: the model loop
                 * above re-registered it and cleared its routing. Removing it here would 404 the
                 * model the file just described. */
                !std::any_of(nf.models.begin(), nf.models.end(),
                             [&](const ModelEntry& m) { return m.name == v.name; })) {
                front_.remove(v.name, /*abort_waiters=*/true);
                RAD_INFO("virtual id %s: removed", v.name.c_str());
            }
        {
            std::lock_guard<std::mutex> lk(mu_);
            fc_ = std::move(nf);
            recompute_headroom_locked();
            if (!fc_.warm_up) warm_.clear();
        }
        publish_view();
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& mp : models_) {
            if (!mp->engine || mp->max_in_flight_override > 0 || mp->engine->max_seqs() <= 0)
                continue;
            const int64_t target = fc_.max_in_flight > 0
                ? std::min<int64_t>(fc_.max_in_flight, mp->engine->max_seqs())
                : mp->engine->max_seqs();
            (void)mp->engine->set_max_in_flight(target);
        }
    }
    dev_stuck_exit_ms.store(fc_.stuck_exit_ms, std::memory_order_relaxed);
    dev_pinned_numa_node.store(fc_.pinned_numa_node, std::memory_order_relaxed);
    dev_pinned_numa_bind.store(fc_.pinned_numa_bind, std::memory_order_relaxed);
    sweep_buffers_keep(fc_.keep_sweep_buffers_enabled());
    for (const ModelEntry& e : fc_.models)
        if (e.pin || e.preload == ModelEntry::Preload::Yes) demand(e.name);
    RAD_INFO("reload: %s applied, %zu model(s)", fc_.path.c_str(), fc_.models.size());
    return "";
}

std::shared_ptr<server::Server> Fleet::counter(const std::string& name) {
    ModelEntry e;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const Model* m = find(name);
        if (!m) return nullptr;
        e = m->entry;
    }
    /* Empty when the file is not there to read (a repository not fetched yet). */
    const std::string id = CapsCache::identity(e);
    if (id.empty()) return nullptr;
    {
        std::lock_guard<std::mutex> lk(counters_mu_);
        if (auto it = counters_.find(name); it != counters_.end() && it->second.identity == id) {
            it->second.used_ns = rad_mono_ns();
            return it->second.srv;
        }
    }
    /* Build outside counters_mu_ so tokenizer parsing and template compilation do not block
     * concurrent /tokenize lookups for already-cached models. */
    std::shared_ptr<server::Server> built;
    const int rc = Engine::prompt_server(e.cfg, &built);
    std::lock_guard<std::mutex> lk(counters_mu_);
    Counter& c = counters_[name];
    if (c.identity != id) {
        c.identity = id;
        c.srv = std::move(built);
        if (rc == RAD_OK)
            RAD_INFO("model %s: prompt token counts come from its tokenizer while it is not loaded",
                     name.c_str());
    }
    c.used_ns = rad_mono_ns();
    const std::shared_ptr<server::Server> s = c.srv;
    constexpr size_t kKeep = 4;
    while (counters_.size() > kKeep)
        counters_.erase(std::min_element(counters_.begin(), counters_.end(),
                                         [](const auto& a, const auto& b) {
                                             return a.second.used_ns < b.second.used_ns;
                                         }));
    return s;
}

json Fleet::describe_locked(const Model& m) const {
    json j = json::object();
    j["priority"] = m.entry.priority;
    j["pinned"] = m.entry.pin;
    j["tp"] = m.entry.cfg.tp;
    if (m.resident || m.parked) {
        j["cards"] = m.cards;
        const int64_t out = m.most_out();
        j["vram_bytes_per_card"] = m.most_on();
        if (m.parked) j["parked_bytes_per_card"] = out;
        if (m.engine && m.resident) {
            j["flex_bytes_per_card"] = m.engine->flex_bytes();
            j["expert_flex_bytes_per_card"] = m.engine->expert_flex_bytes();
        }
    }
    /* What it holds on each card now, whatever its state: its claim and what its cache grew
     * by while it serves (less the weights it reads in place from host memory), what a park
     * left of it on that card, or, while it loads, what it has backed so far. A page that adds
     * these up per card is left with what no model holds. */
    if (m.engine) {
        json by = json::object();
        const int owner = m.engine->owner();
        if (m.resident || m.parked) {
            int64_t live_total = 0;
            json live_by = json::object();
            for (int c : m.cards) {
                int64_t n = 0;
                if (m.parked) {
                    const auto it = m.out.find(c);
                    n = m.charge_on(c) - (it == m.out.end() ? 0 : it->second);
                } else {
                    const int64_t live = dev_page_live_bytes(owner, c);
                    if (live > 0) {
                        live_total += live;
                        live_by[std::to_string(c)] = live;
                    }
                    n = m.charge_on(c) + m.engine->flex_bytes() - (m.in_place ? live : 0);
                }
                by[std::to_string(c)] = std::max<int64_t>(n, 0);
            }
            if (m.resident) {
                j["host_read_bytes"] = live_total;
                if (!live_by.empty()) j["host_read_bytes_by_card"] = live_by;
            }
        } else {
            for (int c : cards_)
                if (const int64_t n = dev_owner_bytes(owner, c); n > 0) by[std::to_string(c)] = n;
        }
        if (!by.empty()) j["vram_bytes_by_card"] = by;
    }
    /* An engine neither serving nor parked is loading: how far its start has come. */
    if (m.engine && !m.resident && !m.parked) {
        static const char* const kPhases[] = { "preparing", "reading", "starting" };
        const LoadProgress& p = m.engine->load_progress();
        json lp = { { "phase", kPhases[p.phase.load()] } };
        /* The total before the count: a count read after it is never past it. */
        if (const int64_t total = p.total.load(); total > 0) {
            lp["read_bytes"] = p.read.load();
            lp["total_bytes"] = total;
        }
        j["load_progress"] = lp;
    }
    j["parks"] = m.parks;
    j["restores"] = m.restores;
    if (m.park_s > 0) j["park_seconds"] = m.park_s;
    if (m.restore_s > 0) j["restore_seconds"] = m.restore_s;
    j["loads"] = m.loads;
    j["unloads"] = m.unloads;
    if (m.load_s > 0) j["load_seconds"] = m.load_s;
    if (m.entry.ttl_ms > 0) j["ttl_seconds"] = (double)m.entry.ttl_ms / 1000.0;
    if (!m.error.empty()) {
        j["error"] = m.error;
        j["error_code"] = m.error_code;
    }
    return j;
}

std::string Fleet::describe(const std::string& name) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& mp : models_)
        if (mp->entry.name == name) return describe_locked(*mp).dump();
    return "{}";
}

/* The adapter names a resident model serves from memory. A parked or loading engine serves none
 * through this name: nothing answers a request to a child while the parent is not open. */
std::vector<std::string> Fleet::adapters_of(const std::string& name) {
    std::shared_ptr<Engine> eng;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& mp : models_)
            if (mp->entry.name == name && mp->resident && mp->engine) {
                eng = mp->engine;
                break;
            }
    }
    return eng ? eng->lora_names() : std::vector<std::string>{};
}

/* What /admin/fleet says beyond describe(), which also feeds every /v1/models card: where the
 * model's bytes are, its file and the policy it was configured with. */
json Fleet::placement_locked(const Model& m, const View& v) const {
    static const char* const kOps[] = { "", "loading", "restoring", "leaving", "unloading",
                                        "unloading", "filling", "yielding" };
    static_assert(sizeof kOps / sizeof *kOps == kYield + 1, "kOps must match Model::Op");
    json j = json::object();
    const ModelEntry& e = m.entry;
    j["file"] = std::filesystem::path(e.cfg.model).filename().string();
    if (!e.aliases.empty()) j["aliases"] = e.aliases;
    if (const int op = m.op.load(); op > 0 && op <= kYield) j["doing"] = kOps[op];
    if (m.waiting.load()) j["waiting_for"] = "accelerator";
    else if (m.waiting_host.load()) j["waiting_for"] = "host memory";
    if (m.in_place) j["in_place"] = true;
    if (m.warm.load()) j["warm"] = true;
    if (m.charge > 0) j["charge_bytes_per_card"] = m.charge;
    if (m.engine) {
        int64_t dev = 0, host = 0;
        dev_page_stats(m.engine->owner(), &dev, &host);
        j["host_bytes"] = host;
        /* What it pins beside its copies while it has an engine: its host pools, its tables in
         * host memory and its prefix cache's host tier. */
        j["host_pinned_bytes"] = m.engine->host_pinned_bytes();
        if (m.engine->max_seqs() > 0) {
            j["max_in_flight"] = m.engine->max_in_flight();
            j["max_num_seqs"]  = m.engine->max_seqs();
        }
        if (m.parked) j["drive_bytes"] = dev_page_fillable(m.engine->owner());
    } else if (e.cfg.max_seqs > 0) {
        const int64_t cap = m.max_in_flight_override > 0 ? m.max_in_flight_override
                                                         : v.max_in_flight;
        j["max_in_flight"] = cap > 0 ? std::min<int64_t>(cap, e.cfg.max_seqs) : e.cfg.max_seqs;
        j["max_num_seqs"]  = e.cfg.max_seqs;
    }
    j["park"] = {
        { "ram", e.park.ram == ParkSpec::Ram::Required ? "required"
                 : e.park.ram == ParkSpec::Ram::Never  ? "never" : "allowed" },
        { "restore", e.park.restore == ParkSpec::Restore::Full ? "full"
                     : e.park.restore == ParkSpec::Restore::Live ? "live" : "auto" },
        { "vram", e.park.vram == ParkSpec::Vram::Statics ? "statics"
                  : e.park.vram == ParkSpec::Vram::Mib   ? "mib" : "none" },
        { "weights", e.park.weights == ParkSpec::Weights::Ram ? "ram" : "container" }
    };
    return j;
}

std::string Fleet::metrics() {
    std::string o;
    /* Read before mu_ is taken: the Front calls demand() under its own lock. */
    std::vector<std::pair<std::string, server::Front::Activity>> act;
    for (const std::string& name : front_.names()) act.emplace_back(name, front_.activity(name));
    o += "# HELP radiance_fleet_wait_seconds How long requests waited for their model to open (a "
         "load or a restore; 0 when it was open).\n# TYPE radiance_fleet_wait_seconds histogram\n";
    for (const auto& [name, a] : act) {
        const std::string lbl = "model=\"" + server::esc_label(name) + "\"";
        for (size_t k = 0; k < server::Front::kWaitLe.size(); ++k)
            o += "radiance_fleet_wait_seconds_bucket{" + lbl + ",le=\"" +
                 fmt("%g", server::Front::kWaitLe[k]) + "\"} " + std::to_string(a.wait_le[k]) + "\n";
        o += "radiance_fleet_wait_seconds_bucket{" + lbl + ",le=\"+Inf\"} " + std::to_string(a.waits) + "\n";
        o += "radiance_fleet_wait_seconds_sum{" + lbl + "} " + fmt("%.3f", a.wait_s) + "\n";
        o += "radiance_fleet_wait_seconds_count{" + lbl + "} " + std::to_string(a.waits) + "\n";
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto family = [&](const char* name, const char* type, const char* help,
                      const std::function<std::string(const Model&)>& v) {
        o += std::string("# HELP ") + name + " " + help + "\n# TYPE " + name + " " + type + "\n";
        for (auto& m : models_)
            o += std::string(name) + "{model=\"" + server::esc_label(m->entry.name) + "\"} " +
                 v(*m) + "\n";
    };
    family("radiance_fleet_model_resident", "gauge", "Whether the model is serving (1) or not (0).",
           [](const Model& m) { return std::string(m.resident ? "1" : "0"); });
    family("radiance_fleet_model_parked", "gauge", "Whether the model is parked, in part or whole (1) or not (0).",
           [](const Model& m) { return std::string(m.parked ? "1" : "0"); });
    family("radiance_fleet_restore_seconds", "gauge", "How long the model's last return from parking took.",
           [](const Model& m) { return std::to_string(m.restore_s); });
    family("radiance_fleet_loads_total", "counter", "Loads of the model since the process started.",
           [](const Model& m) { return std::to_string(m.loads); });
    family("radiance_fleet_unloads_total", "counter", "Unloads of the model since the process started.",
           [](const Model& m) { return std::to_string(m.unloads); });
    family("radiance_fleet_parks_total", "counter", "Parks of the model, in part or whole.",
           [](const Model& m) { return std::to_string(m.parks); });
    family("radiance_fleet_load_failures_total", "counter", "Failed loads of the model.",
           [](const Model& m) { return std::to_string(m.failures); });
    family("radiance_fleet_load_seconds", "gauge", "How long the model's last load took.",
           [](const Model& m) { return std::to_string(m.load_s); });
    family("radiance_fleet_vram_bytes", "gauge", "VRAM the model holds on each of its cards.",
           [](const Model& m) {
               if (!m.resident && !m.parked) return std::string("0");
               return std::to_string(m.most_on());
           });
    family("radiance_fleet_host_read_bytes", "gauge",
           "Bytes of the model's weights currently read from host memory in place.",
           [](const Model& m) {
               if (!m.engine || !m.resident) return std::string("0");
               return std::to_string(std::max<int64_t>(dev_page_live_bytes(m.engine->owner()), 0));
           });
    return o;
}

/* The history's sampler (server/history.h): once a second the fleet's status and the /stats of
 * every open model, read in-process as a dashboard read, which is not a use of the model. On its
 * own thread, so a load or a restore the scheduler is busy with leaves no hole in the charts.
 * While a page is being watched (it asked within the last three seconds) the same two are read
 * and kept five times a second, so its charts move as its tables do; unwatched, a row a second.
 * A model seen open for the first time since it closed gets a row at once, so one that came,
 * answered and left between two seconds still has its figures. */
void Fleet::history_loop() {
    /* At the ordinary priority, although about a millisecond of work a second would not be missed
     * at the lowest: a sample holds the front's lock for an instant, and a thread the kernel may
     * leave waiting for a core while it holds that lock would hold up every request's admission. */
    (void)pthread_setname_np(pthread_self(), "rad-history");
    using clock = std::chrono::steady_clock;
    auto next_row = clock::now();
    std::set<std::string> open;   /* the models that had a row since they last opened */
    /* The adapter children sampled under each model's name, so that their series close with the
     * model and a child no longer served is dropped. */
    std::map<std::string, std::set<std::string>> kids;
    while (!g_stop.load() && !front_.stopping()) {
        const double t = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
        const bool watched = history_.watched(3.0);
        const bool due = clock::now() >= next_row;
        const bool row = due || watched;
        if (row) {
            const json f = status(/*probe_idle_cards=*/watched);
            history_.fleet_sample(f, t, f.dump());
        }
        for (const std::string& n : front_.names()) {
            /* A virtual id owns no engine and no stats: its member is sampled under its own
             * name already, and a second copy of those numbers would only double the charts. */
            if (front_.is_virtual(n)) continue;
            const bool is_open = front_.activity(n).state == server::Front::State::Open;
            if (!is_open) {
                if (open.erase(n) || row) {
                    history_.model_closed(n);
                    for (const std::string& c : kids[n]) history_.model_closed(c);
                }
                continue;
            }
            const bool first = !open.count(n);
            if (!row && !first) continue;
            std::string body = front_.peek(n, "/stats");
            if (body.empty()) continue;
            const json s = json::parse(body, nullptr, false);
            if (!s.is_object()) continue;
            /* status() lists each adapter of this model as a child; a child owns no engine, and
             * the parent's stats are exactly what a request to the child runs on -- the same
             * tokens, the same queue, the same seconds. Sample the child under its own name with
             * the parent's body so the child's charts draw what its name actually drives. */
            std::set<std::string> now;
            for (const std::string& a : adapters_of(n)) now.insert(n + ":" + a);
            for (const std::string& c : kids[n])
                if (!now.count(c)) history_.forget(c);
            for (const std::string& c : now) history_.model_sample(c, s, t, body);
            kids[n] = std::move(now);
            history_.model_sample(n, s, t, std::move(body));
            open.insert(n);
        }
        if (due) {
            next_row += std::chrono::seconds(1);
            /* After a stall the next row is a second from now, not a burst to catch up. */
            if (clock::now() > next_row) next_row = clock::now() + std::chrono::seconds(1);
        }
        const auto tick = clock::now() + std::chrono::milliseconds(200);
        while (clock::now() < std::min(tick, next_row) && !g_stop.load() && !front_.stopping())
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

/* What /admin/fleet answers: every model with its state, bytes and policy, every card with its
 * telemetry, the groups, the host budget and the warm-up queue. */
json Fleet::status(bool probe_idle_cards) {
    const View v = view();
    json models = json::array();
    for (const std::string& n : front_.names()) {
        const server::Front::Activity a = front_.activity(n);
        json j = json::object();
        std::shared_ptr<Engine> eng;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (const Model* m = find(n)) {
                j = describe_locked(*m);
                j.update(placement_locked(*m, v));
                if (m->resident && m->engine) eng = m->engine;
            }
        }
        j["id"] = n;
        j["state"] = server::Front::state_name(a.state);
        j["in_flight"] = a.leases;
        j["waiting"] = a.waiting;
        /* A model that is not serving and waits for room is shown as waiting, whatever it was
         * doing when the wait began (a load, a return from its park). */
        if (j.contains("waiting_for") && a.state != server::Front::State::Open) j["state"] = "waiting";
        if (const std::string caps = front_.capabilities(n); !caps.empty()) {
            json parsed = json::parse(caps, nullptr, false);
            if (!parsed.is_discarded() && parsed.is_object()) j["capabilities"] = std::move(parsed);
        }
        models.push_back(j);
        /* Runtime LoRA: an adapter is a model as far as choosing one goes, and /v1/models lists
         * each as a child under `base:adapter` (server.cpp). The fleet view must say the same,
         * or a view built on it is blind to what this machine answers to. A child owns nothing:
         * no cards, no bytes, no policy of its own. Its state is the parent's, because the parent
         * is what serves it; its in-flight count is its own -- the leases taken under its name
         * (Front::adapter_leases) -- so a view can tell which adapter is running. A request for
         * the base names no adapter and lights up no child, and one adapter's traffic never
         * lights up another's. Its waiting is the parent's queue: while the parent is not open
         * nothing reaches any child. */
        const std::vector<std::string> adapters = eng ? eng->lora_names() : std::vector<std::string>{};
        for (const std::string& ad_name : adapters) {
            json ad;
            ad["id"]        = n + ":" + ad_name;
            ad["parent"]    = n;
            ad["adapter"]   = true;
            ad["state"]     = j["state"];
            ad["in_flight"] = front_.adapter_leases(n, ad_name);
            ad["waiting"]   = j["waiting"];
            models.push_back(std::move(ad));
        }
    }
    json cards = json::array();
    for (int c : cards_) {
        const CardInfo& info = inventory_.at(c);
        const bool suspended = card_suspended(info.sysfs);
        const bool empty = card_empty(c, nullptr);
        const bool probe = !suspended && (!empty || probe_idle_cards);
        json o = { { "card", c }, { "vram_bytes", info.vram }, { "name", info.name } };
        /* Compare the process with physical use, not the placement budget: free_on counts
         * reusable pages as free and applies the driver's allocation limit. Both counters
         * are passive, including on a suspended card. Missing is not zero. */
        int64_t used = 0, process = 0;
        const bool measured = dev_vram_used(c, &used) == RAD_OK;
        if (measured) o["used_bytes"] = used;
        if (dev_process_vram(c, &process) == RAD_OK) o["process_bytes"] = process;
        if ((empty || suspended) && measured) {
            o["free_bytes"] = std::max<int64_t>(info.vram - used, 0);
        } else if (probe) {
            o["free_bytes"] = free_on(c);
        } else {
            o["free_bytes"] = info.vram;
        }
        if (suspended) {
            o["suspended"] = true;
            o["busy"] = 0.0;
        }
        int q_open = 0, q_idle = 0;
        dev_stream_counts(c, &q_open, &q_idle);
        o["queues"] = q_open;
        o["queues_idle"] = q_idle;
        o["queue_bytes"] = (int64_t)q_open * kQueueBytes;
        if (probe && !card_suspended(info.sysfs)) card_telemetry(info.sysfs, hwmon_for(info.sysfs), o);
        cards.push_back(std::move(o));
    }
    json groups = json::array();
    for (const Group& g : v.groups)
        groups.push_back({ { "name", g.name },
                           { "kind", g.kind == Group::Kind::Together ? "together" : "exclusive" },
                           { "members", g.members } });
    /* `held_bytes` is all the process pins now (pools, tables, cache tiers, snapshot stores and
     * the copies), without what loads in flight have reserved: a load's pools are in its
     * reservation and, as it pins them, in the total as well, so the ledger's own figure reads a
     * load's pools twice until it ends. `copies_bytes` is the parked and kept copies alone. */
    json host = { { "budget_bytes", host_budget_ }, { "copies_bytes", dev_page_host_bytes() },
                  { "held_bytes", host_held() - host_reserve_.load() } };
    if (!v.disk_tier.empty()) host["disk_tier"] = v.disk_tier;
    json warm = json::object();
    {
        std::lock_guard<std::mutex> lk(mu_);
        warm["queued"] = warm_.size();
        warm["loading"] = warming_.empty() ? json() : json(warming_);
        int64_t fill = 0;
        for (auto& m : models_)
            if (m->engine && m->parked && m->filled >= 0) fill += dev_page_fillable(m->engine->owner());
        warm["drive_only_bytes"] = fill;
    }
    return json{ { "version", RAD_VERSION }, { "uptime_s", secs_since(started_) }, { "models", models },
                { "cards", cards }, { "groups", groups }, { "host", host }, { "warm_up", warm } };
}

bool Fleet::operator_ok(const server::HttpRequest& q) const {
    return op_.api_key.empty()
        ? server::local_operator(q, op_.host, op_.allow_hosts, op_.keyless_remote_access)
        : (q.authenticated || q.raw_peer.empty());
}

void Fleet::add_routes() {
    /* The fleet's own routes. Without a bearer key they answer the local operator only, on the
     * very rule the engine's other admin routes apply: loopback socket, no foreign Origin, and a
     * Host that names this box. The socket alone forges -- a rebinding page or a localhost proxy
     * is loopback for any caller -- so all three legs are read here too (docs/GUIDE.md). */
    auto guard = [this](const server::HttpRequest& q) -> std::optional<server::HttpResponse> {
        if (operator_ok(q))
            return std::nullopt;
        return server::HttpResponse::json_body(
            403, server::error_body(q.path, 403, "permission_error",
                                    "the fleet's admin routes answer the local operator only "
                                    "unless an api key is configured"));
    };
    auto ok = [](json j) { return server::HttpResponse::json_body(200, j.dump()); };
    auto bad = [](const server::HttpRequest& q, int st, const std::string& m) {
        return server::HttpResponse::json_body(st, server::error_body(q.path, st, "invalid_request_error", m));
    };
    front_.route("GET", "/admin/fleet", [this, guard, ok](const server::HttpRequest& q) {
        if (auto g = guard(q)) return *g;
        return ok(status());
    });
    /* The dashboard's history (server/history.h): with `model` the hour of that model's figures,
     * its finished requests and, as `live`, its latest /stats object; without it the fleet's, with
     * /admin/fleet's object as `live`. `since` (unix seconds) asks for what came after. Every byte
     * comes from the sampler's last read, so a page that polls this reads nothing of the engine:
     * it neither brings a model back nor costs a running one anything. A model's history is as
     * open as its /stats, whose figures it repeats, and the fleet's as guarded as /admin/fleet:
     * a browser the fleet view is refused to still draws the server's own model from it. */
    front_.route("GET", "/history", [this, guard, ok](const server::HttpRequest& q) {
        double since = 0;
        if (auto it = q.query.find("since"); it != q.query.end()) since = std::strtod(it->second.c_str(), nullptr);
        if (auto it = q.query.find("model"); it != q.query.end() && !it->second.empty()) {
            std::string body = history_.model_body(it->second, since);
            if (!operator_ok(q)) {
                try {
                    json h = json::parse(body);
                    if (h.is_object() && h.contains("live") && h["live"].is_object() &&
                        h["live"].contains("control_vector") && h["live"]["control_vector"].is_object()) {
                        json& cv = h["live"]["control_vector"];
                        cv.erase("file");
                        cv.erase("source");
                        if (cv.contains("slots") && cv["slots"].is_array()) {
                            for (json& sl : cv["slots"]) {
                                if (sl.is_object()) { sl.erase("file"); sl.erase("source"); }
                            }
                        }
                        body = h.dump();
                    }
                } catch (const std::exception&) {}
            }
            return server::HttpResponse::json_body(200, std::move(body));
        }
        if (auto g = guard(q)) return *g;
        return server::HttpResponse::json_body(200, history_.fleet_body(since));
    });
    /* A command run by the scheduler thread, its answer awaited. */
    auto run_cmd = [this](std::function<std::string()> f, int64_t wait_ms) -> std::pair<bool, std::string> {
        auto p = std::make_shared<std::promise<std::string>>();
        std::future<std::string> fu = p->get_future();
        post([p, f](bool run) { p->set_value(run ? f() : std::string("server is stopping")); });
        if (fu.wait_for(std::chrono::milliseconds(wait_ms)) != std::future_status::ready)
            return { false, "still running" };
        return { true, fu.get() };
    };
    front_.route("POST", "/admin/models/:name/:action",
                 [this, guard, ok, bad, run_cmd](const server::HttpRequest& q) {
        if (auto g = guard(q)) return *g;
        const std::string name = q.param("name"), action = q.param("action");
        bool known = false;
        for (const std::string& n : front_.names()) known |= n == name;
        if (!known) return bad(q, 404, "no model '" + name + "' is configured");
        if (front_.is_virtual(name)) {
            std::string members;
            for (const std::string& m : front_.virtual_members(name))
                members += (members.empty() ? "" : ", ") + m;
            return bad(q, 409, "'" + name + "' is a virtual id: load, park, unload, pin or unpin "
                                          "one of its members" +
                                          (members.empty() ? "" : " (" + members + ")"));
        }
        if (action == "load") {
            front_.retry(name);
            /* Waits for the load unless ?wait=0. */
            if (q.query.count("wait") && q.query.at("wait") == "0") {
                demand(name);
                return server::HttpResponse::json_body(202, json({ { "id", name }, { "state", "loading" } }).dump());
            }
            /* While it waits, the load is demanded (Fleet::demanded); a client that leaves takes
             * that with it, and a load nothing else waits for stops. */
            int64_t cancels = 0;
            {
                std::lock_guard<std::mutex> lk(mu_);
                ++admin_waits_[name];
                if (Model* m = find(name)) cancels = m->cancels;
            }
            auto release = [this, name](Fleet*) {
                std::lock_guard<std::mutex> lk(mu_);
                if (--admin_waits_[name] <= 0) admin_waits_.erase(name);
            };
            std::unique_ptr<Fleet, decltype(release)> admin_wait(this, release);
            demand(name);
            const auto until = std::chrono::steady_clock::now() +
                               std::chrono::milliseconds(view().load_timeout_ms);
            for (;;) {
                if (q.peer_gone()) {
                    admin_wait.reset();
                    post([this, name](bool run) {
                        if (run && cancel_load(name, /*unwanted=*/true))
                            RAD_INFO("model %s: its admin load's client left and nothing else waits "
                                     "for it; the load stops", name.c_str());
                    });
                    return server::HttpResponse::text(499, "client closed");
                }
                if (g_stop.load() || front_.stopping())
                    return bad(q, 503, "server is stopping");
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    const Model* m = find(name);
                    if (!m) return bad(q, 404, "no model '" + name + "' is configured");
                    if (m->cancels != cancels) return bad(q, 409, "its load was cancelled");
                }
                const server::Front::Activity a = front_.activity(name);
                if (a.state == server::Front::State::Open) break;
                if (a.state == server::Front::State::Failed) {
                    std::lock_guard<std::mutex> lk(mu_);
                    Model* m = find(name);
                    return bad(q, 503, "it did not load: " + (m ? m->error : std::string("?")));
                }
                if (std::chrono::steady_clock::now() > until) return bad(q, 503, "it did not load in time");
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            return ok({ { "id", name }, { "state", "resident" } });
        }
        if (action == "unload" || action == "park") {
            const bool unl = action == "unload";
            int64_t cancels = 0;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (const Model* m = find(name)) cancels = m->cancels;
            }
            const auto r = run_cmd([this, name, unl] {
                Model* m = find(name);
                /* A load or restore in flight stops at its next safe point and the model is
                 * unloaded (finish_cancel); one not started yet is dropped. */
                if (unl && m) {
                    const int op = m->op.load();
                    if (m->entry.pin && (op == kLoad || op == kRestore)) return std::string("pinned");
                    if (cancel_load(name, /*unwanted=*/false)) return std::string("cancelling");
                }
                if (!m || !m->engine) return std::string(unl ? "" : "not loaded");
                if (m->entry.pin) return std::string("pinned");
                /* Never wedge Fleet::loop() for minutes behind a model that is waiting on room
                 * or running a long load/restore: wait briefly, then return 409 busy. */
                for (int i = 0; i < 100 && m->op.load() != kIdle; ++i)
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                int expect = kIdle;
                if (!m->op.compare_exchange_strong(expect, unl ? kUnload : kEvict)) return std::string("busy");
                std::string res;
                if (unl) {
                    if (!unload(*m, fc_.drain_timeout_ms, "asked by the admin route"))
                        res = "device fence prevents unload; memory remains owned";
                }
                else if (!m->parked && park(*m, {}, "asked by the admin route") < 0) res = "could not park (see the log)";
                m->op.store(kIdle);
                return res;
            }, view().drain_timeout_ms + 120000);
            if (!r.first)
                return server::HttpResponse::json_body(202, json({ { "id", name }, { "state", unl ? "unloading" : "parking" } }).dump());
            if (r.second == "cancelling") {
                const auto until = std::chrono::steady_clock::now() +
                                   std::chrono::milliseconds(view().drain_timeout_ms + 120000);
                for (;;) {
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        const Model* m = find(name);
                        if (!m) break;
                        if (m->cancel.load() == kCancelNone) {
                            /* An unload's cancel counts once the engine is gone (finish_cancel). */
                            if (m->cancels == cancels)
                                return bad(q, 409, "model '" + name + "': device fence prevents unload; "
                                                   "memory remains owned");
                            break;
                        }
                    }
                    if (std::chrono::steady_clock::now() > until || g_stop.load())
                        return server::HttpResponse::json_body(202, json({ { "id", name }, { "state", "unloading" } }).dump());
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
                return ok({ { "id", name }, { "state", "cold" } });
            }
            if (r.second == "pinned") return bad(q, 409, "model '" + name + "' is pinned; unpin it first");
            if (!r.second.empty()) return bad(q, 409, "model '" + name + "': " + r.second);
            return ok({ { "id", name }, { "state", unl ? "cold" : "parked" } });
        }
        if (action == "pin" || action == "unpin") {
            const bool pin = action == "pin";
            const auto r = run_cmd([this, name, pin] {
                std::lock_guard<std::mutex> lk(mu_);
                Model* m = find(name);
                if (!m) return std::string("not_found");
                m->entry.pin = pin;
                m->pinned.store(pin, std::memory_order_release);
                return std::string();
            }, 600000);
            if (!r.first)
                return server::HttpResponse::json_body(202, json({ { "id", name }, { "pinned", pin },
                                                                   { "state", "pending" } }).dump());
            if (r.second == "not_found") return bad(q, 404, "no model '" + name + "' is configured");
            if (!r.second.empty()) return bad(q, 503, r.second);
            if (pin) demand(name);
            return ok({ { "id", name }, { "pinned", pin } });
        }
        if (action == "max-in-flight") {
            if (q.body.size() > 4096)
                return bad(q, 400, "request body too large");
            const json body = json::parse(q.body, nullptr, false);
            if (body.is_discarded() || !body.is_object() ||
                !body.contains("max_in_flight") || !body["max_in_flight"].is_number_integer())
                return bad(q, 400, "body must be a JSON object with an integer `max_in_flight`");
            const int64_t want = body["max_in_flight"].get<int64_t>();
            int64_t ceiling = 0;
            std::shared_ptr<Engine> eng;
            {
                std::lock_guard<std::mutex> lk(mu_);
                Model* m = find(name);
                if (!m) return bad(q, 404, "no model '" + name + "' is configured");
                eng = m->engine;
                ceiling = eng ? eng->max_seqs() : m->entry.cfg.max_seqs;
                if (ceiling <= 0)
                    return bad(q, 409, "model '" + name + "' has no resolved max_num_seqs yet; load it first");
                if (want < 1 || want > ceiling)
                    return bad(q, 400, fmt("max_in_flight must be between 1 and max_num_seqs (%lld)",
                                           (long long)ceiling));
                m->max_in_flight_override = want;
            }
            if (eng) (void)eng->set_max_in_flight(want);
            const server::Front::Activity act = front_.activity(name);
            return ok({ { "id", name }, { "max_in_flight", want }, { "max_num_seqs", ceiling },
                        { "waiting", act.waiting } });
        }
        return bad(q, 404, "no admin action '" + action + "'; load, park, unload, pin, unpin or max-in-flight");
    });
    front_.route("POST", "/admin/reload", [this, guard, ok, bad, run_cmd](const server::HttpRequest& q) {
        if (auto g = guard(q)) return *g;
        const auto r = run_cmd([this] { return reload(); }, 3600000);
        if (!r.second.empty()) return bad(q, 400, "reload refused: " + r.second);
        return ok({ { "reloaded", view().path } });
    });
    /* What reload would make of the body as the file, without writing it or touching the fleet:
     * the models and virtual names it would serve, or reload's refusal. The body is the YAML
     * itself. */
    front_.route("POST", "/admin/reload/check", [this, guard, ok, bad, run_cmd](const server::HttpRequest& q) {
        if (auto g = guard(q)) return *g;
        constexpr size_t kMaxCheckBytes = 1u << 20;
        if (q.body.size() > kMaxCheckBytes)
            return bad(q, 413, "reload check body exceeds 1 MiB");
        auto out = std::make_shared<json>(json{ { "models", json::array() }, { "virtual", json::array() } });
        const auto r = run_cmd([this, out, text = q.body] {
            FleetConfig nf;
            const std::string why = check(text, "<request body>", &nf, /*dry_run=*/true);
            if (why.empty()) {
                for (const ModelEntry& e : nf.models) (*out)["models"].push_back(e.name);
                for (const VirtualEntry& v : nf.virtuals) (*out)["virtual"].push_back(v.name);
            }
            return why;
        }, 600000);
        if (!r.second.empty()) return bad(q, 400, "reload refused: " + r.second);
        return ok(*out);
    });
}

void Fleet::loop() {
    std::vector<std::string> waiting;   /* demanded while busy: asked again each round */
    while (!g_stop.load() && !front_.stopping()) {
        std::deque<std::function<void(bool)>> cmds;
        std::vector<std::string> want;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait_for(lk, std::chrono::milliseconds(100), [&] {
                return !cmds_.empty() || !demands_.empty() || g_stop.load() || g_hup.load();
            });
            cmds.swap(cmds_);
            want.swap(demands_);
        }
        if (g_hup.exchange(false)) {
            const std::string r = reload();
            if (!r.empty()) RAD_ERR("reload refused: %s", r.c_str());
        }
        for (auto& f : cmds) f(true);
        for (const std::string& n : waiting)
            if (std::find(want.begin(), want.end(), n) == want.end()) want.push_back(n);
        waiting.clear();
        for (const std::string& n : dropped_) want.erase(std::remove(want.begin(), want.end(), n), want.end());
        dropped_.clear();
        for (const std::string& n : want) {
            if (g_stop.load()) break;
            Model* m = find(n);
            if (!m) continue;
            const int op = m->op.load();
            if (op == kLoad || op == kRestore) continue;
            if (op != kIdle) {
                /* Mid-park (kEvict/kYield) or mid-unload (kUnload): m->engine is still non-null
                 * and !m->parked until the op finishes, so keep the demand queued instead of
                 * silently dropping single-shot /load, /pin, or together-partner wakeups. */
                waiting.push_back(n);
                continue;
            }
            bool has_engine = false, is_parked = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                has_engine = m->engine != nullptr;
                is_parked = m->parked;
            }
            if (has_engine && !is_parked) continue;   /* serving already */
            /* Every model's work runs on its own worker: a restore never waits behind a load. */
            if (!start_op(*m, has_engine && is_parked ? kRestore : kLoad)) waiting.push_back(n);
        }
        for (auto& m : models_) {
            if (m->op.load() == kIdle && m->worker.joinable()) m->worker.join();
            if (std::unique_lock<std::mutex> slk(m->spill_mu, std::try_to_lock); slk.owns_lock() &&
                m->spill.joinable() && m->spill_end && m->spill_end->load())
                m->spill.join();
        }
        reap();
        reclaim_tick();
        prefix_ttl_tick();
        ttl_tick();
        /* A request for a warm model makes it an ordinary one. */
        for (auto& m : models_)
            if (m->warm.load()) {
                const server::Front::Activity a = front_.activity(m->entry.name);
                if (a.leases > 0 || a.waiting > 0 || a.uses != m->warm_uses) m->warm.store(false);
            }
        warm_tick();
        fill_tick();
        promote_tick();
        xflex_tick();
        pool_tick();
    }
    std::deque<std::function<void(bool)>> leftover;
    {
        std::lock_guard<std::mutex> lk(mu_);
        loop_stopped_ = true;
        leftover.swap(cmds_);
    }
    for (auto& f : leftover) f(false);
}

void Fleet::stop_all() {
    /* Signal the front to unblock any threads waiting in Front::lease() / partner_candidates()
     * before joining model serve threads (whose detach() waits for active request leases). */
    front_.begin_stop();
    for (auto& m : models_) {
        while (m->op.load() != kIdle) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        if (m->worker.joinable()) m->worker.join();
        join_spill(*m);
    }
    for (auto& m : models_)
        if (m->engine) m->engine->request_stop(fc_.drain_timeout_ms);
    for (auto& m : models_)
        if (m->serve.joinable()) m->serve.join();
    front_.stop();
    /* Reverse load order: a later engine may share the plugin set an earlier one loaded. */
    std::vector<Model*> order;
    for (auto& m : models_)
        if (m->engine) order.push_back(m.get());
    std::sort(order.begin(), order.end(), [](Model* a, Model* b) { return a->seq > b->seq; });
    for (Model* m : order) {
        std::lock_guard<std::mutex> lk(mu_);
        m->engine.reset();
    }
    sweep_buffers_keep(false);
}

int Fleet::run() {
    /* A fleet process may span multiple GPU architectures (e.g. RDNA4 for prefill and Vega 20 for
     * decode, or an APU iGPU alongside a dGPU). Each individual engine still enforces a single
     * homogeneous architecture across its own TP ranks (Engine::start and Fleet::choose_cards).
     * Integrated GPUs stay available for explicit `models.NAME.cards` pinning, while unpinned
     * models auto-place only onto discrete cards whenever discrete cards are present. */
    std::vector<int> usable;
    if (Engine::usable_cards(&usable, -1, /*all_arches=*/true) < 0) {
        RAD_ERR("no usable card");
        return 1;
    }
    for (int c : usable) {
        RadDeviceProps p{};
        if (rad_dev_props(c, &p) != RAD_OK) {
            RAD_ERR("could not read properties of card %d", c);
            return 1;
        }
        const std::string bdf = dev_pci_address(c);
        inventory_[c] = { p.arch, p.name, bdf.empty() ? "" : "/sys/bus/pci/devices/" + bdf,
                          p.vram_bytes };
    }
    cards_ = usable;
    if (!fc_.cards.empty()) {
        cards_.clear();
        for (int c : fc_.cards) {
            if (std::find(usable.begin(), usable.end(), c) == usable.end()) {
                RAD_ERR("%s: cards lists %d, which is not a usable card here",
                        fc_.path.c_str(), c);
                return 2;
            }
            cards_.push_back(c);
        }
    }
    auto_cards_.clear();
    if (!fc_.cards.empty()) {
        auto_cards_ = cards_;
    } else {
        for (int c : cards_)
            if (!dev_integrated(c)) auto_cards_.push_back(c);
        if (auto_cards_.empty()) auto_cards_ = cards_;
    }
    for (const auto& [c, mib] : fc_.card_headroom_mib) {
        if (std::find(cards_.begin(), cards_.end(), c) == cards_.end()) {
            RAD_ERR("%s: memory.card-headroom-mib names card %d, which is not a card this fleet "
                    "uses", fc_.path.c_str(), c);
            return 2;
        }
        RAD_INFO("fleet: card %d keeps %lld MiB free (memory.card-headroom-mib)", c, (long long)mib);
    }
    for (const ModelEntry& e : fc_.models)
        if (std::string err = check_model_cards(e); !err.empty()) {
            RAD_ERR("%s", err.c_str());
            return 2;
        }

    /* Park files a process that died left in the disk tier:
     * radiance-park-PID-N.bin (pageable chunks) and radiance-vmem-PID-N.bin (elastic ranges)
     * of a PID that no longer runs. */
    if (!fc_.disk_tier.empty()) {
#ifdef __linux__
        struct statfs sfs {};
        if (statfs(fc_.disk_tier.c_str(), &sfs) == 0 &&
            ((long)sfs.f_type == 0x01021994L || (long)sfs.f_type == 0x858458f6L)) {
            RAD_WARN("memory.disk-tier: %s is on a tmpfs/ramfs (backed by host RAM); "
                     "spilled park and prefix-cache files consume host RAM beside pinned memory "
                     "and can trigger OOM unless memory.host-mib leaves headroom for them",
                     fc_.disk_tier.c_str());
        }
#endif
        namespace fs = std::filesystem;
        std::error_code ec;
        for (const auto& f : fs::directory_iterator(fc_.disk_tier, ec)) {
            const std::string n = f.path().filename().string();
            long long pid = 0;
            if ((std::sscanf(n.c_str(), "radiance-park-%lld-", &pid) == 1 ||
                 std::sscanf(n.c_str(), "radiance-vmem-%lld-", &pid) == 1) && pid > 0 &&
                kill((pid_t)pid, 0) != 0 && errno == ESRCH) {
                struct stat st{};
                if (::lstat(f.path().c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
                    st.st_uid == ::geteuid())
                    fs::remove(f.path(), ec);
            }
        }
    }
    struct sigaction sa {};
    sa.sa_handler = on_stop;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESETHAND;      /* a second one takes the default disposition and kills */
    sigaction(SIGINT,  &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    struct sigaction sh {};
    sh.sa_handler = on_hup;
    sigemptyset(&sh.sa_mask);
    sigaction(SIGHUP, &sh, nullptr);

    /* Several models share the log: each line carries the model it is about. */
    if (fc_.models.size() > 1) log_model_tags(true);

    /* Pinned models, models with `preload: true`, and the lone model of a one-model file (unless
     * `preload: false`) load before the listener opens; every other model loads on demand. */
    std::vector<std::string> preload;
    for (const ModelEntry& e : fc_.models) {
        const bool required = e.preloads(fc_.models.size());
        front_.add(e.name, e.aliases, fc_.load_timeout_ms, required, {},
                   e.cfg.control_vector_slots > 0, e.cfg.max_ctx, false, e.capabilities,
                   e.cfg.lora, e.metadata, e.request_defaults);
        front_.seed_caps(e.name, caps_cache_.recall(e));
        if (required) preload.push_back(e.name);
    }
    /* Virtual ids (docs/MULTIMODEL.md §8.5) join after the models: their members must be entries
     * too, and a virtual name of its own loads nothing until a request routes through it. */
    for (const VirtualEntry& v : fc_.virtuals) {
        front_.add(v.name, v.aliases, fc_.load_timeout_ms, false, v.members, false, 0, v.balance,
                   {}, {}, v.metadata, v.request_defaults);
        front_.set_spill(v.name, v.spill);
    }
    front_.set_demand([this](const std::string& n) { demand(n); });
    front_.set_caps_learnt([this](const std::string& n, const std::string& caps) {
        caps_cache_.remember(n, caps);
    });
    /* The guarded routes wake models only for callers their own handlers would admit: the same
     * operator_ok predicate add_routes' guard reads, keyed deployments always. */
    front_.set_operator_rule([this](const server::HttpRequest& q) { return operator_ok(q); });
    front_.set_describe([this](const std::string& n) { return describe(n); });
    front_.set_counter([this](const std::string& n) { return counter(n); });
    front_.set_metrics([this] { return metrics(); });
    add_routes();
    const std::string load_mode =
        preload.empty() ? "each loads when a request first names it"
                        : (std::to_string(preload.size()) + " load now, the rest on demand");
    if (fc_.models.size() >= 2) {
        int show_reserve = queue_reserve_;
        const auto& report_cards = default_cards();
        if (fc_.queue_reserve == 0 && !report_cards.empty()) {
            int eff = 0;
            for (int c : report_cards) eff = std::max(eff, queue_limits(c).reserve);
            if (eff > 0) show_reserve = eff;
        }
        RAD_INFO("fleet: %zu model(s) on card(s) %s; queue-reserve up to %d hardware queue(s) "
                 "(%s) per selected card at load time; %s",
                 fc_.models.size(), cards_str(cards_).c_str(), show_reserve,
                 humanb((int64_t)show_reserve * kQueueBytes).c_str(), load_mode.c_str());
        if (fc_.queue_reserve > 0) {
            for (int c : cards_) {
                const int hqds = dev_cp_queues(c);
                const int usable = usable_cp_queues(hqds);
                if (usable > 0 && queue_reserve_ > usable)
                    RAD_WARN("fleet: card %d has %d hardware compute queue slot(s) (%d usable "
                             "beside the runtime's own); memory.queue-reserve %d oversubscribes "
                             "them and can force MES time-slicing",
                             c, hqds, usable, queue_reserve_);
            }
        }
    } else {
        RAD_INFO("fleet: %zu model(s) on card(s) %s; %s",
                 fc_.models.size(), cards_str(cards_).c_str(), load_mode.c_str());
    }

    sweep_buffers_keep(fc_.keep_sweep_buffers_enabled());

    size_t up = 0;
    for (const std::string& n : preload) {
        if (g_stop.load()) break;
        Model* m = find(n);
        if (!m) continue;
        m->op.store(kLoad);
        load_op(*m);
        m->op.store(kIdle);
        if (m->engine) ++up;
    }
    if (g_stop.load() || (!preload.empty() && up == 0)) {
        if (!g_stop.load()) RAD_ERR("no model started");
        stop_all();
        return g_stop.load() ? 0 : 1;
    }

    /* §8.6: the rest load in the background, lowest priority first (later in the file first among
     * equals), so the models that matter most are the ones still on the cards at the end. */
    if (fc_.warm_up && models_.size() > 1) {
        std::vector<size_t> order;
        for (size_t i = 0; i < models_.size(); ++i)
            if (!models_[i]->entry.pin &&
                models_[i]->entry.preload != ModelEntry::Preload::No &&
                !models_[i]->engine)
                order.push_back(i);
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const int pa = models_[a]->entry.priority, pb = models_[b]->entry.priority;
            return pa != pb ? pa < pb : a > b;
        });
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i : order) warm_.push_back(models_[i]->entry.name);
    }

    std::atomic<int> listen_rc{RAD_OK};
    std::thread listener([this, &listen_rc] {
        listen_rc.store(front_.run());
        if (listen_rc.load() < 0) g_stop.store(true);
    });
    std::thread history([this] { history_loop(); });
    loop();
    RAD_INFO("stopping: draining in-flight requests");
    if (history.joinable()) history.join();
    stop_all();
    if (listener.joinable()) listener.join();
    return listen_rc.load() < 0 ? 1 : 0;
}

}  // namespace

int run(FleetConfig& fc) {
    Fleet f(std::move(fc));
    return f.run();
}

}  // namespace rad::fleet
