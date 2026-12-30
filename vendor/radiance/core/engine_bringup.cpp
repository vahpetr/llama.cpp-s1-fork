/* engine_bringup.cpp -- everything the Engine does once, in order: devices, the container's
 * metadata, the plugins, declare, the placement plan, the weights, the KV pools, the rank threads
 * and the vocabulary. Each numbered section is one component doing its own job.
 *
 * Separate from engine.cpp (the hot step loop), with which it shares only the Engine's fields.
 */
#include "engine_priv.h"
#include <dlfcn.h>
#include "rad_internal.h"
/* The expert-split grammar and the routed-expert kernels' contract on a per-rank count
 * (rad_expert_split_kernel_refusal): a split no kernel can serve is refused at startup, not at the
 * first request. Shared by the core and the architecture plugins as an ABI header. */
#include <rad_expert_split.h>
#include "engine_hostmem.h"
#include "gpu_family.h"
#include "hf_model.h"
#include "kld.h"
#include "gen/driver.h"
#include "gen/audio_driver.h"
#include "gen/video_driver.h"
#include "gen/restoration_driver.h"
#include "gen/shape_driver.h"
#include "gen/filter_driver.h"

#include "build/startup.h"
#include "format/tunecache.h"
#include "build/rad_build.h"
#include "device/device.h"
#include "device/aql.h"
#include "format/radfile.h"
#include "format/rope_override.h"
#include "format/table_copy.h"
#include "format/table_share.h"
#include "rad_plugin.h"
#include "mem/vram_budget.h"
#include "kvstream/bringup.h"
#include "kvstream/plan.h"
#include "mm/media.h"
#include "runtime/arena.h"
#include "runtime/kvbind.h"
#include "runtime/xprefetch.h"
#include "sample/gbnf.h"
#include "sched/scheduler.h"
#include "text/token_view.h"
#include "text/tokenizer.h"

#include <sys/resource.h>
#include <unistd.h>

#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <map>
#include <set>
#include <functional>
#include <utility>
#include <vector>
#include <thread>
#include <atomic>
#include <exception>
#include <memory>
#include <mutex>
#include <system_error>
#include <chrono>

namespace rad {


/* ================================================================== the miss report */
/* What did not resolve, in three classes reported differently:
 *
 *   - A device miss no host kernel stands in for is a hole (Program::device_holes). A request can
 *     land in it, so the engine refuses to start; each gets its own line with the geometry and
 *     refusing constraint.
 *   - A device miss a host kernel stands in for is not a hole: the planner runs the op on the host
 *     with its weights in the container's mapping (how `embed_lookup_q` serves a table too large
 *     for VRAM). An op with no weights has nothing to place, and one whose buffers are in the
 *     card's arena cannot be read from the host, so on a card its host kernel cannot stand in
 *     (paged attention reads a VRAM cache; an image filter's convolutions read its arena).
 *   - A host miss only removes one placement option and is normal for a GPU library: one line for
 *     all of them.
 *
 * Printed alike, host misses would bury a real device hole in thousands of lines. */
namespace {

struct MissReport {
    std::vector<std::string> device;   /* one line each; the engine does not start */
    std::string              host;     /* one line, or empty */
    /* Device misses covered by a host kernel (Tier::Mapped weights); informational. */
    std::string              host_only;
    /* A hole is an all-reduce declared on the lossy wire (`exact` 0, from --tp-wire;
     * rad_builder.h). The exact wire may be served at that world size, so the refusal names the
     * flag. */
    bool                     lossy_wire = false;

    bool operator==(const MissReport& o) const {
        return device == o.device && host == o.host && host_only == o.host_only &&
               lossy_wire == o.lossy_wire;
    }
};

MissReport miss_report(const Program& p, bool host_backend) {
    MissReport r;
    std::vector<std::string>              host_ops;    /* in first-seen order */
    std::map<std::string, std::string>    host_spans;  /* op -> "M <= 64, M in (64, 512]" */

    const std::vector<const Program::Miss*> holes = p.device_holes(host_backend);
    std::set<std::pair<int32_t, std::string>> no_host;   /* (instance, band) with no host kernel */
    for (const Program::Miss& m : p.misses)
        if (m.domain == RAD_DOMAIN_HOST) no_host.emplace(m.index, m.span);
    for (const Program::Miss* m : holes) {
        long long exact = 1;
        if (m->index > 0 && (size_t)m->index < p.ops.size() &&
            p.ops[(size_t)m->index].base.get_i("exact", &exact) && exact == 0)
            r.lossy_wire = true;
        r.device.push_back(m->line());
        if (!no_host.count(std::make_pair(m->index, m->span))) {
            const bool weightless = m->index > 0 && (size_t)m->index < p.ops.size() &&
                                    p.ops[(size_t)m->index].weights.empty();
            r.device.back() += weightless
                ? " (its host kernel cannot stand in: the op has no weights for the planner to "
                  "place on the host)"
                : " (its host kernel cannot stand in: the op reads or writes buffers in the "
                  "card's memory, which the host cannot reach)";
        }
    }

    std::vector<std::string> host_only_ops;
    for (const Program::Miss& m : p.misses) {
        if (m.domain != RAD_DOMAIN_HOST) {
            if (std::find(holes.begin(), holes.end(), &m) == holes.end() &&
                std::find(host_only_ops.begin(), host_only_ops.end(), m.op) ==
                    host_only_ops.end()) host_only_ops.push_back(m.op);
            continue;
        }
        auto it = host_spans.find(m.op);
        if (it == host_spans.end()) {
            host_ops.push_back(m.op);
            host_spans.emplace(m.op, m.span);
        } else if (it->second.find(m.span) == std::string::npos) {
            it->second += ", " + m.span;
        }
    }
    if (!host_only_ops.empty()) {
        std::string names;
        for (size_t i = 0; i < host_only_ops.size(); ++i)
            names += (i ? ", " : "") + host_only_ops[i];
        r.host_only = fmt("host-only ops: %s resolved a host kernel and no device one, so the "
                          "planner places %s arithmetic on the host and its weights in the "
                          "container's mapping. Not a hole.",
                          names.c_str(), host_only_ops.size() == 1 ? "that op's" : "those ops'");
    }
    if (host_ops.empty()) return r;

    /* Op names, not bands (--debug-graph has those), up to 16. Whole-model host execution needs
     * every op covered, so the names are actionable; past 16 the list stops being useful. */
    std::string names;
    const size_t k_named = 16;
    for (size_t i = 0; i < host_ops.size() && i < k_named; ++i)
        names += (i ? ", " : "") + host_ops[i];
    if (host_ops.size() > k_named)
        names += fmt(", and %zu more", host_ops.size() - k_named);

    r.host = fmt("host-site execution: %zu of %zu declared ops have no host kernel (%s). Their "
                 "weights may still be tiered to host or SSD -- only the arithmetic is pinned to "
                 "the device. --debug-graph lists the bands.",
                 host_ops.size(), p.ops.size() - 1, names.c_str());
    return r;
}

}  /* namespace */

/* ================================================================== 1. devices */
/* The GPU family a gfx target name belongs to (gpu_family.h, shared with the fleet): chips of one
 * family share the instruction set, so one engine's ranks may span gfx1200 and gfx1201. */

/* Enumerate usable devices for an engine or fleet.
 *
 * When `all_arches` is true (fleet discovery), every readable device across architectures —
 * including integrated GPUs on APU+dGPU machines — is returned so the fleet can allow explicit
 * pinning (`models.NAME.cards`) onto an iGPU while keeping automatic placement on discrete cards
 * whenever discrete cards exist.
 *
 * When `all_arches` is false (one engine), all ranks of an engine must share one GPU family
 * (gfx_family): chips of one family share the instruction set, so a rank set may span gfx1200 and
 * gfx1201 (a 9060 XT beside a 9070 XT), each rank running the code objects built for its own card.
 * Integrated GPUs are skipped beside discrete cards unless `prefer` explicitly names an iGPU
 * (pinned via `models.NAME.cards` or `ROCR_VISIBLE_DEVICES`). Otherwise `prefer` selects its
 * family when listed, else the first kept discrete card's family. ROCR_VISIBLE_DEVICES /
 * HIP_VISIBLE_DEVICES control what the runtime exposes.
 *
 * `names` receives every device's product name by index ("" if unreadable), for
 * Engine::identify_devices, so the properties are read only once. */
static int usable_devices(std::vector<int>* out, std::string* inventory, std::string* note,
                          std::vector<std::string>* names, int prefer = -1,
                          bool all_arches = false, bool allow_explicit_igpu = false) {
    const int n = rad_dev_count();
    if (n <= 0) return RAD_E_DEVICE;
    names->assign((size_t)n, std::string());

    struct D { int i; std::string arch, fam; bool igpu; };
    std::vector<D> all;
    bool any_discrete = false;
    std::string inv;
    for (int i = 0; i < n; ++i) {
        RadDeviceProps p{};
        if (rad_dev_props(i, &p) < 0) continue;
        (*names)[(size_t)i] = p.name;
        const bool igpu = dev_integrated(i);
        inv += fmt("%s%d:%s%s", i ? " " : "", i, p.arch, igpu ? "(integrated)" : "");
        all.push_back({ i, p.arch, gfx_family(p.arch), igpu });
        any_discrete |= !igpu;
    }

    /* The first taken device's family (or exact arch, for a name with no known family); all ranks
     * must share it. `prefer`, when it names a device the first rule keeps, chooses the family. */
    std::string want;              /* the family every taken device has when !all_arches */
    bool allow_igpu = all_arches || !any_discrete || allow_explicit_igpu;
    if (!all_arches && prefer >= 0) {
        for (const D& d : all) {
            if (d.i == prefer) {
                want = d.fam.empty() ? d.arch : d.fam;
                if (d.igpu) allow_igpu = true;
                break;
            }
        }
    }
    std::string use, skip;
    std::vector<std::string> taken_arch;
    for (const D& d : all) {
        const std::string key = d.fam.empty() ? d.arch : d.fam;
        const bool take = (allow_igpu || !d.igpu) &&
                          (all_arches || want.empty() || want == key);
        if (take && !all_arches && want.empty()) want = key;
        std::string& into = take ? use : skip;
        into += fmt("%s%d:%s", into.empty() ? "" : " ", d.i, d.arch.c_str());
        if (take) {
            out->push_back(d.i);
            if (!all_arches &&
                std::find(taken_arch.begin(), taken_arch.end(), d.arch) == taken_arch.end())
                taken_arch.push_back(d.arch);
        }
    }
    *inventory = fmt("%s backend, %d device(s) [%s]", device_backend_name(), n, inv.c_str());

    /* The backend already printed the inventory (core/device/dispatch.cpp); note only devices
     * skipped by the filter, and a mixed-architecture set the filter accepted. */
    if (skip.empty()) {
        *note = std::string();
    } else {
        *note = fmt("using %zu of %d [%s], ignoring [%s]: integrated graphics beside a discrete "
                    "card, or a different GPU family from the %s, and a rank placed on one would "
                    "have no kernels behind it there. A process serves one family; the first card "
                    "`cards` lists chooses it, and ROCR_VISIBLE_DEVICES chooses the devices "
                    "explicitly",
                    out->size(), n, use.c_str(), skip.c_str(),
                    prefer >= 0 ? "first card listed" : "first card used");
    }
    if (taken_arch.size() > 1) {
        std::string arches;
        for (const std::string& a : taken_arch) arches += (arches.empty() ? "" : ", ") + a;
        if (!note->empty()) *note += ". ";
        *note += fmt("mixing architectures [%s]: one GPU family, and each rank runs the code "
                     "objects built for its own card, but a collective step waits for the "
                     "slowest card", arches.c_str());
    }
    return out->empty() ? RAD_E_DEVICE : RAD_OK;
}

int Engine::usable_cards(std::vector<int>* out, int prefer, bool all_arches) {
    std::string inventory, note;
    std::vector<std::string> names;
    out->clear();
    return usable_devices(out, &inventory, &note, &names, prefer, all_arches);
}

/* A /proc/meminfo field ("MemTotal", "MemAvailable") in bytes, or -1 when absent. */
static int64_t meminfo_bytes(const char* key) {
    std::ifstream f("/proc/meminfo");
    const std::string want = std::string(key) + ": %lld kB";
    std::string line;
    long long kb = 0;
    while (std::getline(f, line))
        if (std::sscanf(line.c_str(), want.c_str(), &kb) == 1) return (int64_t)kb * 1024;
    return -1;
}

/* The amdgpu driver's cap on the memory every process together pins: RAM less 1/64 and 1.5 GiB
 * (half of RAM less 1/64 below 3 GiB), unless amdgpu.no_system_mem_limit lifts it;
 * ttm.pages_limit does not apply. -1 when lifted (`*lifted` set) or MemTotal is unreadable. */
static int64_t amdgpu_pin_cap(bool* lifted) {
    {
        std::ifstream f("/sys/module/amdgpu/parameters/no_system_mem_limit");
        std::string v;
        *lifted = (f >> v) && (v == "Y" || v == "1");
    }
    const int64_t total = meminfo_bytes("MemTotal");
    if (*lifted || total <= 0) return -1;
    const int64_t reserve = (int64_t)3 << 29;
    const int64_t cap = total - (total >> 6);
    return cap < 2 * reserve ? cap >> 1 : cap - reserve;
}

/* Explain a refused pool allocation from the machine's current state.
 *
 * A card pool refused after the budget was measured (once, before any rank allocates) usually
 * lost the memory to another process. A host pool is pinned, once per rank, and counts against
 * amdgpu_pin_cap. */
static void report_pool_refusal(int rank, int device, const Pools& pools, const Config& cfg) {
    bool card = false, host = false;
    for (const Shortfall& f : pools.shortfalls()) (f.pool == "host_pool" ? host : card) = true;
    if (card) {
        RadDeviceProps p{};
        if (rad_dev_props(device, &p) == RAD_OK)
            RAD_ERR("card %d has %s of %s free now. Its budget was measured before any rank "
                    "allocated, so memory gone since then is another process's; rocm-smi "
                    "--showpids names it", device, humanb(p.vram_free).c_str(),
                    humanb(p.vram_bytes).c_str());
    }
    if (host) {
        int64_t pinned = 0, mapped = 0;
        rad_dev_alloc_totals(RAD_MEM_HOST_PINNED, &pinned, nullptr);
        rad_dev_alloc_totals(RAD_MEM_HOST_MAPPED, &mapped, nullptr);
        const int64_t avail = meminfo_bytes("MemAvailable");
        bool lifted = false;
        const int64_t cap = amdgpu_pin_cap(&lifted);
        /* With room under both limits the refusal is not about size; do not advise shrinking. */
        std::string tables, advice = "Lower --host-pool-mib";
        if (cfg.embedding_host_mib) {
            tables += fmt(" and the token embedding's %lld MiB", (long long)cfg.embedding_host_mib);
            advice += ", keep the embedding on the card with --embedding-placement vram";
        }
        if (cfg.tower_host_mib) {
            tables += fmt(" and the encoder towers' %lld MiB", (long long)cfg.tower_host_mib_all());
            advice += ", keep the encoder towers on the card with --vision-tower-placement vram";
        }
        const int64_t want = (int64_t)cfg.tp * (cfg.host_pool_mib + cfg.embedding_host_mib) * 1024 * 1024 +
                             cfg.tower_host_mib_all() * 1024 * 1024 + pinned + mapped;
        const bool fits = avail >= 0 && want <= avail && (lifted || (cap > 0 && want <= cap));
        RAD_ERR("host: --host-pool-mib %lld%s is %d rank(s)' pools together, %s pinned; this "
                "process had taken %s of pinned host memory before rank %d's pool. The amdgpu "
                "driver caps what every process together pins at %s, and %s of RAM is available. %s",
                (long long)(cfg.host_pool_mib * cfg.tp), tables.c_str(), cfg.tp,
                humanb((int64_t)cfg.tp * (cfg.host_pool_mib + cfg.embedding_host_mib) * 1024 * 1024 +
                       cfg.tower_host_mib_all() * 1024 * 1024).c_str(),
                humanb(pinned + mapped).c_str(), rank,
                lifted    ? "no limit (amdgpu.no_system_mem_limit)"
                : cap > 0 ? fmt("%s (RAM less 1/64 and 1.5 GiB)", humanb(cap).c_str()).c_str()
                          : "an unknown limit (MemTotal unreadable)",
                avail >= 0 ? humanb(avail).c_str() : "an unknown amount",
                fits ? "The pools fit under both, so the refusal is not one of size; the reason "
                       "the device gave is above"
                     : advice.c_str());
    }
}

/* ------------------------------------------------------------------ locked host memory */
int64_t Engine::host_margin_bytes() const {
    return std::max(host_headroom_bytes(), broker_ ? broker_->host_margin() : (int64_t)0);
}

/* The margin (--host-headroom-mib, Engine::host_headroom_bytes): host memory left free beside a
 * table locked whole -- the process's unpooled allocations, the load's staging windows, and the
 * page cache holding the container's hot pages. Without it the kernel reclaims the files the
 * engine reads, then the OOM killer runs. It is dead RAM by design; a host that can reclaim
 * cheaply trades it for pool, cache or slots. */

/* See engine_hostmem.h. */
bool lockable_room(int64_t need, int64_t still, int64_t margin, bool mlocks,
                   std::string* why) {
    long long locked_kb = 0;
    unsigned long long caps = 0;
    {
        std::ifstream f("/proc/self/status");
        std::string line;
        while (std::getline(f, line)) {
            (void)std::sscanf(line.c_str(), "VmLck: %lld", &locked_kb);
            (void)std::sscanf(line.c_str(), "CapEff: %llx", &caps);
        }
    }
    struct rlimit rl {};
    if (mlocks && !((caps >> 14) & 1) && ::getrlimit(RLIMIT_MEMLOCK, &rl) == 0 &&
        rl.rlim_cur != RLIM_INFINITY && (int64_t)rl.rlim_cur < locked_kb * 1024 + need) {
        *why = fmt("RLIMIT_MEMLOCK allows %s locked and the copy locks %s (Docker: --ulimit "
                   "memlock=-1; systemd: LimitMEMLOCK=infinity)", humanb((int64_t)rl.rlim_cur).c_str(),
                   humanb(need).c_str());
        return false;
    }
    if (const int64_t avail = meminfo_bytes("MemAvailable");
        avail >= 0 && avail - still - margin < need) {
        *why = fmt("%s of memory is available, %s more is still to be allocated (the pinned host "
                   "pools, the prefix cache's host tier, the checkpoint slots and the host "
                   "activation arenas), and this wants %s with %s to spare "
                   "(--host-headroom-mib)",
                   humanb(avail).c_str(), humanb(still).c_str(), humanb(need).c_str(),
                   humanb(margin).c_str());
        return false;
    }
    bool fits = true;
    memory_cgroups([&](const std::string& dir, int64_t room) {
        if (room - still - margin >= need) return true;
        *why = fmt("the memory cgroup at %s leaves %s, %s more is still to be allocated, "
                   "and this wants %s with %s to spare (--host-headroom-mib)", dir.c_str(),
                   humanb(room).c_str(), humanb(still).c_str(), humanb(need).c_str(),
                   humanb(margin).c_str());
        fits = false;
        return false;
    });
    return fits;
}

/* The most lockable_room(need, still, margin, false) admits, and in `limit` the bound that
 * decides it. INT64_MAX when no limit can be read. */
int64_t lockable_bytes(int64_t still, int64_t margin, std::string* limit) {
    int64_t most = INT64_MAX;
    *limit = "no readable memory limit";
    if (const int64_t avail = meminfo_bytes("MemAvailable"); avail >= 0) {
        most = avail - still - margin;
        *limit = fmt("%s of memory available, less %s still to be allocated and %s to spare",
                     humanb(avail).c_str(), humanb(still).c_str(), humanb(margin).c_str());
    }
    memory_cgroups([&](const std::string& dir, int64_t room) {
        if (room - still - margin < most) {
            most = room - still - margin;
            *limit = fmt("the memory cgroup at %s, which leaves %s, less %s still to be allocated "
                         "and %s to spare", dir.c_str(), humanb(room).c_str(),
                         humanb(still).c_str(), humanb(margin).c_str());
        }
        return true;
    });
    return std::max<int64_t>(most, 0);
}

/* The copy is table_copy_make's (core/format/table_copy.h), or for a card, table_copy_fill into
 * pinned memory every card maps (rad_dev_alloc RAD_MEM_HOST_MAPPED, locked in pieces). With
 * --ngram-placement ram=DIR the pinned memory is a file in DIR mapped shared (core/format/
 * table_share.h): this engine fills it or, if another engine did, checks samples of it against the
 * container, and pins it either way. Only a table of kTableShareMin or more is shared: the gather's
 * scale is an n-gram weight too, since it moves with the table between gather sites, and as a file
 * its two bytes would cost the 2 MiB header and a 2 MiB page. One copy per container address,
 * shared by every rank; freed in ~Engine. */
int Engine::copy_table(const uint8_t* src, int64_t n, int64_t foff, bool card, void** out,
                       std::string* why) {
    for (const auto& c : table_copy_of_)
        if (c.first == src) { *out = c.second; return RAD_OK; }
    const auto t0 = std::chrono::steady_clock::now();
    auto since = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    void* base = nullptr;
    if (card && !cfg_.ngram_share_dir.empty() && n >= kTableShareMin) {
        const std::string id = table_share_id(file_->path(), foff, n);
        if (id.empty()) {
            *why = fmt("the container %s cannot be stat'ed, which names the shared table",
                       file_->path());
            return RAD_E_IO;
        }
        TableShare s;
        int rc = table_share_open(cfg_.ngram_share_dir, id, n, &s, why);
        if (rc != RAD_OK) return rc;
        {
            TpCardPause pause({});
            base = rad_dev_map_file(s.fd, kTableShareHeader, n);
        }
        if (!base) {
            *why = fmt("pinning %s of %s: %s", humanb(n).c_str(), s.path.c_str(),
                       rad_dev_last_error());
            table_share_close(&s);
            return RAD_E_NOMEM;
        }
        if (s.filler) {
            rc = table_copy_fill(*file_, src, n, foff, static_cast<uint8_t*>(base), why);
            if (rc == RAD_OK) rc = table_share_mark_ready(&s, n, id, why);
        } else {
            rc = table_copy_check(src, n, static_cast<const uint8_t*>(base), why);
            if (rc != RAD_OK)
                *why = fmt("the shared file %s does not match the container (%s)", s.path.c_str(),
                           why->c_str());
        }
        if (rc != RAD_OK) {
            {
                TpCardPause pause({});
                rad_dev_free(base, RAD_MEM_HOST_MAPPED);
            }
            table_share_close(&s);
            return rc;
        }
        card_copies_.push_back(base);
        table_shares_.push_back(s);
        RAD_INFO("placement: n-gram table in pinned memory the cards read, %s in shared file %s, "
                 "%s in %.1f s", humanb(n).c_str(), s.path.c_str(),
                 s.filler ? "filled" : "reused (probes match)", since());
    } else if (card) {
        {
            TpCardPause pause({});
            base = rad_dev_alloc(n, RAD_MEM_HOST_MAPPED);
        }
        if (!base) {
            *why = fmt("pinning %s: %s", humanb(n).c_str(), rad_dev_last_error());
            return RAD_E_NOMEM;
        }
        const int rc = table_copy_fill(*file_, src, n, foff, static_cast<uint8_t*>(base), why);
        if (rc != RAD_OK) {
            {
                TpCardPause pause({});
                rad_dev_free(base, RAD_MEM_HOST_MAPPED);
            }
            return rc;
        }
        card_copies_.push_back(base);
        RAD_INFO("placement: n-gram table copied into pinned memory the cards read, %s in %.1f s",
                 humanb(n).c_str(), since());
    } else {
        TableCopy tc;
        const int rc = table_copy_make(*file_, src, n, foff, &tc, why);
        if (rc != RAD_OK) return rc;
        table_copies_.push_back(tc);
        base = tc.base;
        RAD_INFO("placement: n-gram table copied into locked memory, %s in %.1f s",
                 humanb(n).c_str(), since());
    }
    table_copy_of_.push_back({ src, base });
    *out = base;
    return RAD_OK;
}

/* --ngram-placement disk=DIR: the container's [src, src + n) at file offset `foff` read from its own
 * file, DIR/ngram-<id>.bin (the table's bytes and nothing else, the id table_share_id's: the
 * container's path, size and mtime and the table's place in it). The first start fills it from the
 * container through a temporary name and renames it, so a file under the real name is complete; a
 * later start checks samples of it against the container. Mapped read-only in place of the
 * container's range, which is all the disk gather needs: it finds the file behind the mapping and
 * reads it directly (libavx avx_ngram.cpp, table_file). */
int Engine::table_file_map(const uint8_t* src, int64_t n, int64_t foff, void** out,
                           std::string* why) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::string id = table_share_id(file_->path(), foff, n);
    if (id.empty()) {
        *why = fmt("the container %s cannot be stat'ed, which names the table's file", file_->path());
        return RAD_E_IO;
    }
    const std::string& dir = cfg_.ngram_disk_dir;
    const std::string path = dir + (dir.back() == '/' ? "" : "/") + "ngram-" + id + ".bin";
    TableCopy c;
    bool filled = false;
    const int rc = table_file_open(*file_, src, n, foff, path, &c, &filled, why);
    if (rc != RAD_OK) return rc;
    table_files_.push_back(c);
    RAD_INFO("placement: n-gram table read from %s (%s%s, %.1f s)", path.c_str(), humanb(n).c_str(),
             filled ? ", filled from the container" : "",
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    *out = c.base;
    return RAD_OK;
}

/* When --ngram-placement auto chose a pinned copy for a card and it could not be made, move the
 * gather to the host. Every rank's n-gram weights take the host site, in both the WeightInfo
 * Ctx::init reads and the plan, so the gather and its scale move together; a copy already
 * published is host memory the host gather can read. False when no host kernel gathers the
 * table. */
bool Engine::ngram_gather_to_host() {
    for (auto& r : ranks_) {
        WeightFootprint f;
        weight_footprint(r->program, &f, TablePlacement::Vram, TablePlacement::Disk,
                         device_is_host(), file_ != nullptr);
        if (!f.ngram_host) return false;
    }
    for (auto& r : ranks_)
        for (size_t i = 1; i < r->program.weights.size(); ++i) {
            if (!is_ngram_table(r->program, (rad_weight)i)) continue;
            WeightInfo& w = r->program.weights[i];
            w.site = Site::Host;
            if (w.host_ptr) {
                w.ptr = w.host_ptr;
                r->mover.publish_mapped((rad_weight)i, w.ptr);
            }
            if (i < r->plan.weight.size()) r->plan.weight[i].site = Site::Host;
        }
    return true;
}

/* Resolve the lookup-table placements (--embedding-placement, --vision-tower-placement,
 * --ngram-placement) once for every rank before the card is split, into Config for the planner
 * and the load phase.
 *
 * Embedding: Ram (default) pins it in its own host memory beside --host-pool-mib
 * (Config::embedding_host_mib); the card reads its M rows per step over the link, freeing VRAM for
 * KV and experts. If impossible (an output head tied to the table reads it whole every step, or
 * the host lacks memory) the default falls back to the card with a reason, while an explicit `ram`
 * stops the server. There is no disk tier: the lookup writes device-domain activations.
 *
 * Encoder towers: Vram by default; Ram pins them beside the pool (Config::tower_host_mib), read
 * over the link once per image.
 *
 * N-gram table: Vram where a device kernel gathers it and it fits; Ram as a copy (pinned for the
 * device kernel, or locked for the host gather); Disk in the container, read by the host gather.
 * Each tier is refused where no kernel reads it. Auto takes the first that fits, in that order.
 * The card test: the fixed weights plus a KV pool for one --max-model-len sequence (`kv_floor`).
 * The RAM test: lockable_room after the pools still to be allocated. */
int Engine::resolve_table_placement(const std::vector<VramFacts>& facts,
                                    const std::vector<int64_t>& emb_bytes,
                                    const std::vector<WeightFootprint>& wfs, int64_t kv_floor,
                                    int64_t ngram_bytes, bool ngram_device, bool ngram_host,
                                    int64_t host_late) {
    const int64_t MiB = (int64_t)1 << 20;
    int64_t emb_max = 0;
    for (int64_t b : emb_bytes) emb_max = std::max(emb_max, b);

    TablePlacement emb = cfg_.embedding_placement;
    const bool emb_asked = cfg_.embedding_placement_given;
    std::string emb_why;
    /* Host memory the table would pin (each rank its shard) after the pools and the prefix cache's
     * host tier still to be allocated; no memlock check, since card-read pins are not charged. */
    const int64_t emb_pin = (int64_t)cfg_.tp * align_up(emb_max, (int64_t)MiB);
    const int64_t pools_still = (int64_t)cfg_.tp * cfg_.host_pool_mib * MiB +
                                cfg_.prefix_cache_mib * MiB + host_late;
    std::string emb_room_why;
    auto emb_room = [&]() {
        return lockable_room(emb_pin, pools_still, host_margin_bytes(), false, &emb_room_why);
    };
    if (emb_max == 0) {
        if (emb == TablePlacement::Ram && emb_asked) {
            RAD_ERR("--embedding-placement ram: this model has no token embedding table that only "
                    "a token gather (embed_lookup, embed_tq, embed_exl3i, embed_lookup_ggml) reads. "
                    "An output head tied to the table reads it too, and would stream it over the "
                    "link every step.");
            return RAD_E_INVAL;
        }
        emb = TablePlacement::Vram;
        emb_why = "no table only a token gather reads (an output head tied to it reads it too, "
                  "whole, every step)";
    } else if (emb == TablePlacement::Ram) {
        if (!emb_room()) {
            /* In a fleet the claim left it out already (Engine::plan): on the card it would come
             * out of the cache's floor. */
            if (emb_asked || broker_) {
                RAD_ERR("--embedding-placement ram: the token embedding (%s a rank, pinned on "
                        "every rank) cannot be held in host memory: %s. Use vram.",
                        humanb(emb_max).c_str(), emb_room_why.c_str());
                return RAD_E_NOMEM;
            }
            emb = TablePlacement::Vram;
            emb_why = "the host cannot pin it: " + emb_room_why;
        } else {
            emb_why = emb_asked ? "as asked"
                                : "pinned in host memory and read over the link in place, so its "
                                  "VRAM goes to the KV cache and the experts";
        }
    } else {
        emb_why = emb_on_card_why_.empty() ? "as asked" : emb_on_card_why_;
    }
    cfg_.embedding_resolved = emb;
    cfg_.embedding_host_mib = emb == TablePlacement::Ram ? align_up(emb_max, MiB) / MiB : 0;

    /* Encoder towers: on the card unless ram was named; then pinned or the server stops. Rank 0
     * pins the replicated units once for every rank, and each rank pins its own shard of a sharded
     * unit (an image decoder's blocks). Decided before the n-gram table, whose tests
     * need the final statics and the pools still to be allocated. A rank's tower bytes leave out
     * the lookup tables the embedding pins (tower_pin_bytes); the pin, the card test below and
     * the split in Engine::plan all read that figure. */
    std::vector<int64_t> tower_bytes;
    for (const WeightFootprint& wf : wfs) tower_bytes.push_back(tower_pin_bytes(wf, emb));
    int64_t tower_max = 0;
    for (int64_t b : tower_bytes) tower_max = std::max(tower_max, b);
    int64_t tower_shared = wfs.empty() ? 0 : wfs[0].tower_shared;
    for (const WeightFootprint& wf : wfs) tower_shared = std::min(tower_shared, wf.tower_shared);
    const TablePlacement tw = cfg_.tower_placement;
    const bool tw_off_card = tw == TablePlacement::Ram || tw == TablePlacement::Disk;
    if (tw_off_card && tower_max == 0) {
        if (cfg_.mm_max_patches == 0)
            RAD_ERR("--vision-tower-placement %s: --mm-max-patches 0 asked for no media, so "
                    "this server declares no encoder tower to place", table_placement_name(tw));
        else
            RAD_ERR("--vision-tower-placement %s: this model has no encoder tower (no weight "
                    "its architecture reads once per request)", table_placement_name(tw));
        return RAD_E_INVAL;
    }
    cfg_.tower_host_mib = tw == TablePlacement::Ram ? align_up(tower_max, MiB) / MiB : 0;
    cfg_.tower_disk_mib = tw == TablePlacement::Disk ? align_up(tower_max, MiB) / MiB : 0;
    /* Rounded down, so the ranks that share it keep room for the rest of their towers. */
    cfg_.tower_shared_mib = std::min(tower_shared / MiB, cfg_.tower_host_mib);
    if (tw == TablePlacement::Ram) {
        std::string why;
        const int64_t pin = cfg_.tower_host_mib_all() * MiB;
        if (!lockable_room(pin, pools_still + (int64_t)cfg_.tp * cfg_.embedding_host_mib * MiB,
                           host_margin_bytes(), false, &why)) {
            RAD_ERR("--vision-tower-placement ram: the encoder towers (%s across %d rank(s)) "
                    "cannot be held in host memory: %s. Use vram.", humanb(pin).c_str(), cfg_.tp,
                    why.c_str());
            return RAD_E_NOMEM;
        }
    }
    if (tw == TablePlacement::Disk && !ranks_.empty() && tower_max > 0) {
        /* The buffer a disk tower is read into exists only around Engine::run_encodes. A generator
         * has no encoder pass: its text encoder, VAE and the rest of its per-request weights are
         * read by its own conditioning and decode passes, which would find them unloaded. */
        const Program& prog = ranks_[0]->program;
        if (prog.is_generator() || prog.audio_gen.max_lanes > 0) {
            RAD_ERR("--vision-tower-placement disk: this model is a generator, and its per-request "
                    "weights (a text encoder, a VAE) are read by its own passes, which do not load "
                    "a disk tower. Use ram or vram.");
            return RAD_E_UNSUPPORTED;
        }
    }
    cfg_.tower_resolved = tw;
    if (tw == TablePlacement::Disk) {
        /* Advisory only: the read happens when an image arrives, and a request that finds the
         * room missing fails by name while text serving goes on. */
        std::string why;
        if (!lockable_room(align_up(tower_max, (int64_t)MiB), 0, host_margin_bytes(), false, &why))
            RAD_WARN("--vision-tower-placement disk: the encoder towers (%s) will not fit in host "
                     "memory for an encode on this host today: %s. A picture will be refused with "
                     "RAD_E_NOMEM until room is back.", humanb(tower_max).c_str(), why.c_str());
    }

    TablePlacement ng = cfg_.ngram_placement;
    std::string ng_why;
    /* The fastest tier with room: the card (every rank holds the whole table), then a RAM copy,
     * then the container. */
    const int64_t still = (int64_t)cfg_.tp * (cfg_.host_pool_mib + cfg_.embedding_host_mib) * MiB +
                          cfg_.tower_host_mib_all() * MiB + cfg_.prefix_cache_mib * MiB + host_late;
    int64_t need = align_up(ngram_bytes, (int64_t)2 << 20);
    const char* copy = ngram_device ? "a pinned copy the card reads" : "a locked copy";
    /* ram=DIR: the copy is a file other engines map too. One already complete costs this engine
     * no host memory for the table; a weight under kTableShareMin beside it (the scale) is a
     * private copy either way. */
    std::string share_note;
    if (!cfg_.ngram_share_dir.empty() && ngram_bytes > 0) {
        if (!ngram_device) {
            RAD_ERR("--ngram-placement ram=%s: only the pinned copy a card reads is shared, and no "
                    "loaded kernel plugin reads an n-gram table on a card (embed_lookup_q has host "
                    "kernels only), so the host gather would read a private locked copy. Use ram "
                    "or disk.", cfg_.ngram_share_dir.c_str());
            return RAD_E_INVAL;
        }
        share_note = fmt("a file in %s that other engines share", cfg_.ngram_share_dir.c_str());
        if (file_ && !ranks_.empty()) {
            const Program& prog = ranks_.front()->program;
            int64_t ready_bytes = 0;
            for (size_t i = 1; i < prog.weights.size(); ++i) {
                const WeightInfo& w = prog.weights[i];
                if (!is_ngram_table(prog, (rad_weight)i) || w.n_sel < 1) continue;
                const RadFileEntry* e = file_->find(w.source);
                if (!e) continue;
                const RadFilePlane& p0 = file_->plane(*e, w.sel[0]);
                if ((int64_t)p0.bytes < kTableShareMin) continue;
                const std::string id =
                    table_share_id(file_->path(), (int64_t)p0.offset, (int64_t)p0.bytes);
                if (table_share_is_ready(cfg_.ngram_share_dir, id, (int64_t)p0.bytes))
                    ready_bytes += (int64_t)p0.bytes;
            }
            if (ready_bytes > 0) {
                need = align_up(std::max<int64_t>(ngram_bytes - ready_bytes, 0),
                                (int64_t)2 << 20);
                share_note = fmt("complete shared file(s) in %s already hold %.2f GiB of it, which "
                                 "takes no memory of this engine's own for the table",
                                 cfg_.ngram_share_dir.c_str(),
                                 (double)ready_bytes / (double)(1ull << 30));
            }
        }
    }
    auto card_holds = [&](std::string* why) {
        std::vector<VramFacts> with = facts;
        int64_t fixed = 0;
        for (size_t i = 0; i < with.size(); ++i) {
            VramFacts& f = with[i];
            f.statics += ngram_bytes;
            if (emb == TablePlacement::Ram) f.statics -= emb_bytes[i];
            if (tw == TablePlacement::Ram) f.statics -= tower_bytes[i];
            fixed = std::max(fixed, f.statics);
        }
        /* Use `fixed`, not the trial's statics: the split clamps those to the card and would
         * stream every expert, so the trial alone cannot report a misfit. */
        VramBudget tb;
        const int st = vram_budget_trial(cfg_, with, &tb);
        const bool over = st == RAD_OK && fixed >= tb.claimable;
        /* The experts must keep a tier: when the cache lends, those the host pool cannot hold
         * have only the card. */
        const bool starved = st == RAD_OK && tb.lends && tb.expert_ceiling > 0 &&
                             tb.experts < tb.expert_floor;
        if (st == RAD_OK && !over && !starved && tb.kv >= kv_floor)
            return true;
        if (st != RAD_OK)
            *why = "the card cannot hold the other weights with it";
        else if (over)
            *why = fmt("with it the fixed weights want %s of a card that has %s to give",
                       humanb(fixed).c_str(), humanb(tb.claimable).c_str());
        else if (starved)
            *why = fmt("with it on the card the experts get %s, short of the %s the pinned host "
                       "pool cannot hold", humanb(tb.experts).c_str(),
                       humanb(tb.expert_floor).c_str());
        else
            *why = fmt("with it on the card the KV pool is %s, short of the %s one "
                       "--max-model-len sequence needs", humanb(tb.kv).c_str(),
                       humanb(kv_floor).c_str());
        return false;
    };
    if (ngram_bytes == 0) {
        if (ng != TablePlacement::Auto)
            RAD_WARN("--ngram-placement %s: this model has no n-gram table, so there is nothing to "
                     "place", table_placement_name(ng));
        ng = TablePlacement::Disk;
    } else if (ng == TablePlacement::Vram) {
        std::string why;
        if (!ngram_device) {
            RAD_ERR("--ngram-placement vram: no loaded kernel plugin reads an n-gram table on a "
                    "card (embed_lookup_q has host kernels only), so it is read from host memory "
                    "or the container: ram or disk");
            return RAD_E_INVAL;
        }
        if (!card_holds(&why)) {
            RAD_ERR("--ngram-placement vram: the n-gram table (%s, all of it on every card) does "
                    "not fit: %s. Use ram, disk or auto.", humanb(ngram_bytes).c_str(),
                    why.c_str());
            return RAD_E_NOMEM;
        }
        ng_why = "as asked";
    } else if (ng == TablePlacement::Disk) {
        if (!ngram_host) {
            RAD_ERR("--ngram-placement disk: no loaded kernel plugin gathers an n-gram table on "
                    "the host, which is what reads it from the container. Use vram, ram or auto.");
            return RAD_E_INVAL;
        }
        ng_why = "as asked";
    } else {
        std::string card_why, ram_why;
        const bool card = ng == TablePlacement::Auto && ngram_device && card_holds(&card_why);
        const bool room =
            !card && lockable_room(need, still, host_margin_bytes(), !ngram_device, &ram_why);
        if (ng == TablePlacement::Ram) {
            if (!room) {
                RAD_ERR("--ngram-placement ram: the n-gram table (%s) cannot be held in memory as "
                        "%s: %s", humanb(ngram_bytes).c_str(), copy, ram_why.c_str());
                return RAD_E_NOMEM;
            }
            ng_why = share_note.empty() ? std::string("as asked") : "as asked, as " + share_note;
        } else if (card) {
            ng = TablePlacement::Vram;
            ng_why = "the card holds it beside the other weights and a KV pool for one "
                     "--max-model-len sequence";
        } else if (room) {
            ng = TablePlacement::Ram;
            ng_why = fmt("%sthe memory%s and the cgroups allow %s",
                         ngram_device ? (card_why + "; ").c_str() : "",
                         ngram_device ? "" : ", the memlock limit", copy);
        } else if (ngram_host) {
            ng = TablePlacement::Disk;
            ng_why = fmt("%s%s does not fit: %s", ngram_device ? (card_why + "; ").c_str() : "",
                         copy, ram_why.c_str());
        } else {
            RAD_ERR("--ngram-placement auto: the n-gram table (%s) has nowhere to go: %s; %s does "
                    "not fit (%s); and no loaded kernel plugin gathers it on the host, which is "
                    "what reads it from the container", humanb(ngram_bytes).c_str(),
                    card_why.c_str(), copy, ram_why.c_str());
            return RAD_E_NOMEM;
        }
    }
    cfg_.ngram_resolved = ng;

    if (emb_max > 0)
        RAD_INFO("placement: token embedding (%s a rank) %s%s: %s", humanb(emb_max).c_str(),
                 table_placement_name(emb), emb_asked ? "" : " (default)", emb_why.c_str());
    if (ngram_bytes > 0)
        RAD_INFO("placement: n-gram table (%s) %s%s: %s", humanb(ngram_bytes).c_str(),
                 table_placement_name(ng),
                 cfg_.ngram_placement == TablePlacement::Auto ? " (auto)" : "", ng_why.c_str());
    decide("--embedding-placement", table_placement_name(emb),
           emb_max > 0 ? fmt("the table is %s a rank: %s", humanb(emb_max).c_str(), emb_why.c_str())
                       : emb_why);
    if (tower_max > 0)
        RAD_INFO("placement: encoder towers (%s a rank) %s%s", humanb(tower_max).c_str(),
                 table_placement_name(tw),
                 tw == TablePlacement::Ram ? ": pinned in host memory, read over the link once an "
                                             "image, their VRAM the KV cache's"
                                           : " (default)");
    decide("--vision-tower-placement", tower_max > 0 ? table_placement_name(tw) : "n/a",
           tower_max > 0 ? fmt("the towers are %s a rank", humanb(tower_max).c_str())
                         : std::string("this server declares no encoder tower"));
    has_ngram_ = ngram_bytes > 0;
    decide("--ngram-placement", ngram_bytes > 0 ? table_placement_name(ng) : "n/a",
           ngram_bytes > 0 ? fmt("the table is %s: %s", humanb(ngram_bytes).c_str(), ng_why.c_str())
                           : std::string("this model has no n-gram table"));
    return RAD_OK;
}

/* ================================================================== 2. metadata */
/* The model's metadata only: architecture id, dimensions, quantisation, vocab. Which weights exist
 * is the architecture plugin's answer at declare, not the container's. */
namespace {

/* A container is a file starting with the magic; anything else (a checkpoint directory, a
 * .safetensors, an index, a .gguf) is a checkpoint. A .rad path is always opened as a container,
 * so its reader reports what is wrong with it. */
bool is_container(const std::string& path) {
    if (path.size() > 4 && path.compare(path.size() - 4, 4, ".rad") == 0) return true;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint32_t magic = 0;
    const bool got = std::fread(&magic, 4, 1, f) == 1;
    std::fclose(f);
    return got && magic == RAD_MAGIC;
}

}  /* namespace */

WeightSourceFn Engine::sources() const {
    /* --weight-sidecar: a sidecar's entry answers before the container's of the same name. */
    if (file_ && side_) {
        const WeightSourceFn side = rad_container_sources(*side_), main = rad_container_sources(*file_);
        return [side, main](const std::string& name, const Program& prog, WeightSource* out) {
            const int st = side(name, prog, out);
            return st == RAD_E_NOTFOUND ? main(name, prog, out) : st;
        };
    }
    if (file_) return rad_container_sources(*file_);
    return ckpt_src_ ? ckpt_src_->fn() : WeightSourceFn{};
}

/* --weight-sidecar FILE, a container rad-sidecar wrote from the model's container: each of its
 * entries stands in for the container's entry of the same name -- the same logical rank and shape,
 * any encoding (a bf16 linear as llama.cpp's q8_0, say) -- so declare sees the sidecar's encoding
 * (rad_weight_encoding) and the load reads the sidecar's planes. Numbers are chosen offline, by the
 * quantiser rad-sidecar runs (abi/rad_abi.h: a lossy step is the quantiser's job), and served as
 * stored. Refused at open: a file that is not a container, a sidecar written from a container of
 * another size or architecture, an entry the container does not hold or holds at another rank or
 * shape, a routed expert's entry (experts sit at a fixed stride the container's own expert
 * directory addresses). Empty (the default): no second file, the container answers alone.
 * A sidecar that states sidecar.added_entries (rad-sidecar --add) also serves entries the container
 * lacks, as weights a plugin declares beyond it; one that replaces nothing is not bound to the
 * container's size. */
int Engine::open_weight_sidecar() {
    side_.reset();
    if (cfg_.weight_sidecar.empty()) return RAD_OK;
    const char* path = cfg_.weight_sidecar.c_str();
    if (!file_) {
        RAD_ERR("--weight-sidecar %s: a sidecar replaces entries of a .rad container, and %s is a "
                "checkpoint", path, cfg_.model.c_str());
        return RAD_E_INVAL;
    }
    auto side = std::make_unique<RadFile>();
    RAD_TRY(side->open(path));
    int64_t of_bytes = -1, adds = 0;
    const bool bound = side->get_i("sidecar.container_bytes", &of_bytes) && of_bytes == file_->size();
    side->get_i("sidecar.added_entries", &adds);
    const std::string a_side = side->str(side->header().arch_id), a_main = file_->str(file_->header().arch_id);
    if (a_side != a_main) {
        RAD_ERR("--weight-sidecar %s: its architecture is '%s', the container's '%s'", path,
                a_side.c_str(), a_main.c_str());
        return RAD_E_FORMAT;
    }
    if (side->entry_count() <= 0) {
        RAD_ERR("--weight-sidecar %s holds no entries", path);
        return RAD_E_FORMAT;
    }
    int64_t bytes = 0, replaced = 0, added = 0, added_bytes = 0, n_replaced = 0;
    std::map<std::string, int> forms;
    for (int64_t i = 0; i < side->entry_count(); ++i) {
        const RadFileEntry& s = side->entry(i);
        const std::string name = side->str(s.name);
        const RadFileEntry* m = file_->find(name);
        if (!m && adds > 0) {
            if (s.expert >= 0 || !rad_enc_valid(&side->encoding(s))) {
                RAD_ERR("--weight-sidecar %s: added '%s' is an expert's or carries a malformed encoding", path,
                        name.c_str());
                return RAD_E_FORMAT;
            }
            ++added;
            added_bytes += (int64_t)s.bytes;
            continue;
        }
        if (!m) {
            RAD_ERR("--weight-sidecar %s: '%s' is not an entry of %s", path, name.c_str(), cfg_.model.c_str());
            return RAD_E_NOTFOUND;
        }
        if (!bound) {
            RAD_ERR("--weight-sidecar %s: it was written from a container of %lld bytes, and %s holds %lld; "
                    "a sidecar serves only the container rad-sidecar read", path, (long long)of_bytes,
                    cfg_.model.c_str(), (long long)file_->size());
            return RAD_E_FORMAT;
        }
        ++n_replaced;
        bool same = s.rank == m->rank;
        for (uint32_t k = 0; same && k < s.rank && k < RAD_MAX_RANK; ++k) same = s.shape[k] == m->shape[k];
        if (!same) {
            RAD_ERR("--weight-sidecar %s: '%s' is a rank-%u weight there and a rank-%u one of another "
                    "shape in the container; a sidecar re-encodes a weight, it does not reshape it", path,
                    name.c_str(), (unsigned)s.rank, (unsigned)m->rank);
            return RAD_E_SHAPE;
        }
        if (s.expert >= 0 || m->expert >= 0) {
            RAD_ERR("--weight-sidecar %s: '%s' is a routed expert's weight, which the container's expert "
                    "directory addresses at a fixed stride; a sidecar replaces only other weights", path,
                    name.c_str());
            return RAD_E_INVAL;
        }
        if (!rad_enc_valid(&side->encoding(s))) {
            RAD_ERR("--weight-sidecar %s: '%s' carries a malformed encoding", path, name.c_str());
            return RAD_E_FORMAT;
        }
        char e[160];
        rad_enc_format(&side->encoding(s), e, sizeof e);
        ++forms[e];
        bytes += (int64_t)s.bytes;
        replaced += (int64_t)m->bytes;
    }
    std::string fl;
    for (const auto& [f, n] : forms) fl += fmt("%s%d x %s", fl.empty() ? "" : ", ", n, f.c_str());
    RAD_INFO("weight sidecar: %lld entries, %s in place of the container's %s, read from %s "
             "(--weight-sidecar): %s", (long long)n_replaced, humanb(bytes).c_str(),
             humanb(replaced).c_str(), path, fl.c_str());
    if (added)
        RAD_INFO("weight sidecar: %lld entries the container lacks, %s, added (sidecar.added_entries)",
                 (long long)added, humanb(added_bytes).c_str());
    side_ = std::move(side);
    return RAD_OK;
}

int Engine::read_metadata() {
    if (!is_container(cfg_.model)) {
        RAD_TRY(read_checkpoint_metadata());
        return open_weight_sidecar();   /* --weight-sidecar: refused for a checkpoint; nothing when empty */
    }
    file_ = std::make_unique<RadFile>();
    RAD_TRY(file_->open(cfg_.model.c_str()));

    const RadFileHeader& h = file_->header();
    meta_ = RadModelMeta{};
    meta_.arch_id = file_->str(h.arch_id);
    meta_.name    = file_->str(h.model_name);
    meta_.quant   = file_->str(h.quant);

    auto geti = [&](const char* k, int64_t d) { int64_t v = d; file_->get_i(k, &v); return v; };
    auto getf = [&](const char* k, double d) { double v = d; file_->get_f(k, &v); return (float)v; };

    /* Keys are RadModelMeta's field names, which rad-convert writes (normalising safetensors or
     * GGUF input) and rad-kbench and rad-tune read. GGUF spellings (`block_count`, ...) are not a
     * fallback: a file lacking these keys was not written by rad-convert and is refused below. */
    meta_.n_layers        = geti("n_layers", 0);
    meta_.n_embd          = geti("n_embd", 0);
    meta_.n_head          = geti("n_head", 0);
    meta_.n_head_kv       = geti("n_head_kv", 0);
    /* Read head_dim, never derive it: it need not equal n_embd/n_head (docs/ARCHITECTURES.md). */
    meta_.head_dim        = geti("head_dim", 0);
    meta_.n_ff            = geti("n_ff", 0);
    meta_.n_vocab         = geti("n_vocab", 0);
    meta_.n_ctx_train     = geti("n_ctx_train", 0);
    meta_.n_expert        = geti("n_expert", 0);
    meta_.n_expert_used   = geti("n_expert_used", 0);
    meta_.n_expert_shared = geti("n_expert_shared", 0);
    /* A configured expert-split whose per-rank count no routed-expert kernel accepts is refused
     * here, at startup, naming the rank, its count and the rule -- not on the first request, where
     * a rank that refuses mid-step leaves its peers waiting in the all-reduce (a 2-rank world hung
     * until the 60 s watchdog exited: 506,6 gave rank 1 six experts against top_k 10, and
     * moe_gemm_mxfp4a8 refuses `top > ne`). A list that does not parse is the block's own refusal
     * at declare (the block names it); this adds the kernel's floor, which the block does not
     * check. It runs before load_plugins(), so whether this model's architecture plugin honours
     * RadBuildCtx::expert_split is not known here; the check therefore applies to every model
     * with routed experts (n_expert > 0), whether or not its plugin reads the key. */
    if (meta_.n_expert > 0 && !cfg_.expert_split.empty()) {
        const std::string why = rad_expert_split_kernel_refusal(
            meta_.n_expert, cfg_.tp, meta_.n_expert_used, 2, cfg_.expert_split.c_str(),
            kRadExpertLimitsGroupedGemm);
        if (!why.empty()) {
            RAD_ERR("%s: %s", cfg_.model.c_str(), why.c_str());
            return RAD_E_INVAL;
        }
    }
    meta_.rms_eps         = getf("rms_eps", 1e-6);
    meta_.rope_theta      = getf("rope_theta", 10000.0);
    /* 1 (abi/rad_builder.h): rotary scaling and its type come from the free-form keys. A
     * `rope_scale` key (the factor alone) is not read. */
    meta_.rope_scale      = 1.0f;

    /* Refuse a container with no dimensions here, by name, rather than at declare. */
    if (meta_.n_layers <= 0 || meta_.n_embd <= 0 || meta_.n_head <= 0 || meta_.n_vocab <= 0) {
        RAD_ERR("%s carries no model dimensions (n_layers=%lld n_embd=%lld n_head=%lld "
                "n_vocab=%lld). A .rad written by rad-convert always does; rad-info prints what "
                "this one holds.", cfg_.model.c_str(), (long long)meta_.n_layers,
                (long long)meta_.n_embd, (long long)meta_.n_head, (long long)meta_.n_vocab);
        return RAD_E_FORMAT;
    }

    /* All other keys verbatim for the plugin. The vectors own the storage; RadModelMeta holds
     * bare pointers. */
    meta_kv_k_.clear(); meta_kv_v_.clear();
    for (int64_t i = 0; i < file_->meta_count(); ++i) {
        const RadFileKV& kv = file_->meta_at(i);
        meta_kv_k_.push_back(file_->str(kv.key));
        switch (kv.type) {
            case RAD_P_INT:  meta_kv_v_.push_back(fmt("%lld", (long long)kv.v.i)); break;
            case RAD_KV_F64: meta_kv_v_.push_back(fmt("%.17g", kv.v.f)); break;
            default:         meta_kv_v_.push_back(file_->str(kv.v.s)); break;
        }
    }
    RAD_TRY(apply_rope_scaling());
    meta_kv_kp_.clear(); meta_kv_vp_.clear();
    for (auto& s : meta_kv_k_) meta_kv_kp_.push_back(s.c_str());
    for (auto& s : meta_kv_v_) meta_kv_vp_.push_back(s.c_str());
    meta_.n_kv    = (int)meta_kv_kp_.size();
    meta_.kv_key  = meta_kv_kp_.data();
    meta_.kv_val  = meta_kv_vp_.data();

    RAD_INFO("model: %s  arch=%s  quant=%s  %lld layers  %lld ctx",
             meta_.name && *meta_.name ? meta_.name : "(unnamed)",
             meta_.arch_id, meta_.quant && *meta_.quant ? meta_.quant : "bf16",
             (long long)meta_.n_layers, (long long)meta_.n_ctx_train);
    return open_weight_sidecar();   /* --weight-sidecar; empty = RAD_OK, nothing opened */
}

/* A checkpoint served directly (spec §4.3): config.json or the GGUF header is the metadata, read
 * as rad-convert reads it, and its tensors are the weights. Only encodings served as stored are
 * answered (CheckpointSources); weights needing quantisation are refused after declare. */
int Engine::read_checkpoint_metadata() {
    ckpt_ = std::make_unique<Checkpoint>();
    RAD_TRY(ckpt_->open(cfg_.model));
    ckpt_src_ = std::make_unique<CheckpointSources>(*ckpt_);
    const MetaOwn& mo = ckpt_->meta();
    meta_ = mo.m;
    if (!meta_.name || !*meta_.name) meta_.name = meta_.arch_id;
    if (meta_.n_layers <= 0 || meta_.n_embd <= 0 || meta_.n_head <= 0 || meta_.n_vocab <= 0) {
        RAD_ERR("%s: the checkpoint's configuration states no model dimensions (n_layers=%lld "
                "n_embd=%lld n_head=%lld n_vocab=%lld)", cfg_.model.c_str(),
                (long long)meta_.n_layers, (long long)meta_.n_embd, (long long)meta_.n_head,
                (long long)meta_.n_vocab);
        return RAD_E_FORMAT;
    }
    if (meta_.n_expert > 0 && !cfg_.expert_split.empty()) {
        const std::string why = rad_expert_split_kernel_refusal(
            meta_.n_expert, cfg_.tp, meta_.n_expert_used, 2, cfg_.expert_split.c_str(),
            kRadExpertLimitsGroupedGemm);
        if (!why.empty()) {
            RAD_ERR("%s: %s", cfg_.model.c_str(), why.c_str());
            return RAD_E_INVAL;
        }
    }
    meta_kv_k_ = mo.keys;
    meta_kv_v_ = mo.vals;
    RAD_TRY(apply_rope_scaling());
    meta_kv_kp_.clear(); meta_kv_vp_.clear();
    for (auto& k : meta_kv_k_) meta_kv_kp_.push_back(k.c_str());
    for (auto& v : meta_kv_v_) meta_kv_vp_.push_back(v.c_str());
    meta_.n_kv    = (int)meta_kv_kp_.size();
    meta_.kv_key  = meta_kv_kp_.data();
    meta_.kv_val  = meta_kv_vp_.data();
    RAD_INFO("model: %s  arch=%s  quant=%s  %lld layers  %lld ctx  (checkpoint, %zu tensors, "
             "served as it stands)", meta_.name, meta_.arch_id,
             meta_.quant && *meta_.quant ? meta_.quant : "bf16", (long long)meta_.n_layers,
             (long long)meta_.n_ctx_train, ckpt_->tensors().size());
    return RAD_OK;
}

/* --rope-scaling (format/rope_override.h): write YaRN into the container's rotary keys at load,
 * where the architecture's reader takes them, so a container serves past its trained context
 * without reconversion. A drafter gets the same factor over its own trained length. Then log the
 * rotary and warn if the context exceeds its reach. */
int Engine::apply_rope_scaling() {
    RopeSpec spec;
    if (!rope_spec_parse(cfg_.rope_scaling.c_str(), &spec)) {
        RAD_ERR("--rope-scaling '%s': yarn:FACTOR (above 1) with an optional :ORIG, or none",
                cfg_.rope_scaling.c_str());
        return RAD_E_INVAL;
    }
    if (spec.kind != RopeSpec::Keep) {
        std::string why;
        if (!rope_override_group(meta_kv_k_, meta_kv_v_, spec, "", meta_.n_ctx_train, &why)) {
            RAD_ERR("--rope-scaling %s: %s", cfg_.rope_scaling.c_str(), why.c_str());
            return RAD_E_INVAL;
        }
        RopeKeys kv{ meta_kv_k_, meta_kv_v_ };
        if (kv.any_prefix("draft.")) {
            int64_t dtrain = meta_.n_ctx_train;
            if (const std::string* t = kv.get("draft.max_position_embeddings"))
                dtrain = std::atoll(t->c_str());
            if (!rope_override_group(meta_kv_k_, meta_kv_v_, spec, "draft.", dtrain, &why)) {
                RAD_ERR("--rope-scaling %s: %s", cfg_.rope_scaling.c_str(), why.c_str());
                return RAD_E_INVAL;
            }
        }
    }

    const RopeResolved r = rope_resolve(meta_kv_k_, meta_kv_v_, "");
    const long long want = cfg_.max_ctx > 0 ? (long long)cfg_.max_ctx : (long long)meta_.n_ctx_train;
    if (r.type == "yarn" && r.factor > 1.0) {
        const long long reach = (long long)(r.orig * r.factor);
        RAD_INFO("rope: YaRN factor %g over %lld trained positions -- the rotary reaches %lld; "
                 "--max-model-len %lld%s", r.factor, (long long)r.orig, reach, want,
                 spec.kind == RopeSpec::Yarn ? " (--rope-scaling)" : " (the container's own)");
        if (want > reach)
            RAD_WARN("--max-model-len %lld is past the %lld positions YaRN factor %g covers; "
                     "positions beyond them are extrapolated", want, reach, r.factor);
    } else if (meta_.n_ctx_train > 0 && want > meta_.n_ctx_train &&
               !(r.type == "linear" && r.factor > 1.0)) {
        RAD_WARN("--max-model-len %lld is past the %lld positions the model was trained on and "
                 "nothing scales its rotary, so positions beyond them are extrapolated; a model "
                 "card's YaRN extension is --rope-scaling yarn:FACTOR (docs/YARN.md)", want,
                 (long long)meta_.n_ctx_train);
    }
    return RAD_OK;
}

/* ================================================================== 3 + 4. plugins, declare */
int Engine::load_plugins() {
    int s = rad_tools_load_plugins(cfg_.radiance_home, cfg_.kernel_hierarchy,
                                   meta_.arch_id, meta_.quant ? meta_.quant : "", &plugins_,
                                   ckpt_ && ckpt_->imports() != Checkpoint::Import::None,
                                   /*load_tune=*/device_is_host());
    if (s < 0) {
        /* rad_tools_load_plugins already logged why. A checkpoint whose quantisation the import
         * refused keeps the tool's descriptor, which no plugin claims; the refusal is the reason. */
        if (ckpt_ && !ckpt_->import_refusal().empty() && plugins_.arch_plugin.empty())
            RAD_ERR("quantisation '%s' cannot be imported: %s", meta_.quant ? meta_.quant : "",
                    ckpt_->import_refusal().c_str());
        RAD_ERR("the plugins under %s did not load (above)", cfg_.radiance_home.c_str());
        return s;
    }

    reg_ = rad_tools_registry().share();
    plugins_.registry = reg_.get();
    {
        int base = 0;
        RAD_TRY(rad_engine_claim(plugins_.arch_plugin, cfg_.tp, &base));
        slot_base_ = base;
        reg_->set_tp_group(base);
    }
    /* This model's plugin options (rad_abi.h): checked against what the loaded plugins declare
     * (the fleet has done so from the file, before loading; an engine started on its own has not),
     * each plugin getting its own. An architecture plugin reads them from the meta, a kernel's
     * init from its parameters (Registry::init_instance). */
    {
        std::vector<PluginOptionSchema> declared;
        for (const Plugin& pl : reg_->plugins()) declared.push_back({ pl.name, pl.options });
        /* A plugin the file names that this machine does not load (it declined the card at open)
         * passed the fleet's check, which reads declarations without opening anything; it has
         * nothing here to receive its options, so they are set aside rather than refused. */
        PluginOptionSettings mine;
        for (const auto& [plugin, keys] : cfg_.plugin_options) {
            if (reg_->plugin(plugin)) mine[plugin] = keys;
            else RAD_WARN("plugin-options for '%s' are not applied: that plugin is not loaded here",
                          plugin.c_str());
        }
        auto resolved = std::make_shared<ResolvedPluginOptions>();
        RAD_TRY(resolve_plugin_options(declared, mine, resolved.get()));
        for (const std::string& l : describe_plugin_options(*resolved))
            RAD_INFO("plugin options: %s", l.c_str());
        reg_->set_plugin_options(resolved);
        plugin_options_ = resolved;
        const Geometry* own = resolved->params(plugins_.arch_plugin);
        meta_.options   = own ? own->params() : nullptr;
        meta_.n_options = own ? own->n_params() : 0;
    }
    /* Whether this engine serves bounded all-reduce scratch is the model's answer, not a key: the
     * block that builds the rows knows whether its pool is worth bounding
     * (RadArchProbe::ar_slots_bounded), and a model that says nothing - every model whose rows have
     * no window loop, and every plugin predating the field - is served the whole-message slots it has
     * always been served. Per engine, like the group above: two models on one box answer differently,
     * and a row that cannot window still declines on its own whatever its model asked for. */
    RadArchProbe probe{};
    (void)rad_tools_probe(plugins_, meta_, &probe, cfg_.image_gen_max_pixels,
                          cfg_.image_gen_max_refs);
    reg_->set_ar_windowed(probe.ar_slots_bounded ? 1 : 0);
    if (probe.ar_slots_bounded)
        RAD_INFO("ar scratch: bounded slots, a wider message through them in windows (this model asks)");
    /* The kernel library's card-to-card count, where it keeps one (Ctx::LinkTraffic). */
    Ctx::set_traffic_source(nullptr);
    for (const Plugin& pl : reg_->plugins()) {
        void* f = pl.handle ? dlsym(pl.handle, "r4d_ar_traffic_rank") : nullptr;
        if (f) { Ctx::set_traffic_source(reinterpret_cast<Ctx::TrafficFn>(f)); break; }
    }
    /* Parked all-reduce scratch reclamation hooks (optional; all three required). */
    ar_park_fn_ = nullptr;
    ar_parked_bytes_fn_ = nullptr;
    ar_restore_fn_ = nullptr;
    for (const Plugin& pl : reg_->plugins()) {
        if (!pl.handle) continue;
        void* fp = dlsym(pl.handle, "r4d_ar_park");
        void* fb = dlsym(pl.handle, "r4d_ar_parked_bytes");
        void* fr = dlsym(pl.handle, "r4d_ar_restore");
        if (fp && fb && fr) {
            ar_park_fn_         = reinterpret_cast<long long (*)(long long)>(fp);
            ar_parked_bytes_fn_ = reinterpret_cast<long long (*)(long long, int)>(fb);
            ar_restore_fn_      = reinterpret_cast<int (*)(long long)>(fr);
            break;
        }
    }
    const Plugin* ap = reg_->plugin(plugins_.arch_plugin);
    arch_step_ = ap ? ap->arch_step : nullptr;
    arch_pass_key_ = ap ? ap->arch_pass_key : nullptr;
    return RAD_OK;
}

RadBuildCtx Engine::build_ctx(int rank, int64_t max_tok) const {
    RadBuildCtx bc{};
    bc.rank       = rank;
    bc.slot_base  = slot_base_;
    bc.world_size = cfg_.tp;
    bc.max_tok    = max_tok;
    bc.max_seqs   = cfg_.max_seqs;
    bc.max_ctx    = cfg_.max_ctx ? cfg_.max_ctx : meta_.n_ctx_train;
    bc.max_spec   = cfg_.n_spec;
    bc.draft_head_off = cfg_.spec_ngram > 0 ? 1 : 0;
    bc.expert_split = cfg_.expert_split.empty() ? nullptr : cfg_.expert_split.c_str();
    bc.dspark_walk = cfg_.dspark_walk ? 1 : 0;
    bc.draft_tree = draft_tree_ ? 1 : 0;
    bc.trunk_shard = trunk_shard_;
    bc.attn_shard = attn_shard_;
    bc.tp_wire_lossy = cfg_.tp_wire_exact ? 0 : 1;
    /* The engine always states the KV dtype. RAD_DT_INVALID (zero) remains valid in the ABI for
     * other callers and means the plugin's default. */
    bc.kv_dtype = cfg_.kv_cache_dtype == "i8" ? RAD_I8
                : cfg_.kv_cache_dtype == "i4r" ? RAD_I4R
                : cfg_.kv_cache_dtype == "i6r" ? RAD_I6R
                : cfg_.kv_cache_dtype == "fp8" ? RAD_F8E4M3 : RAD_BF16;
    bc.tp_attn_rows = cfg_.tp_attn_rows;
    bc.weight_prefetch_off = cfg_.weight_prefetch ? 0 : 1;
    bc.calib_dir      = cfg_.calib_dir.empty() ? nullptr : cfg_.calib_dir.c_str();
    bc.calib_layer_lo = cfg_.calib_layer_lo;
    bc.calib_layer_hi = cfg_.calib_layer_hi;
    bc.calib_tokens   = calib_ ? calib_->n_tokens() : calib_tokens_;
    bc.gen_max_pixels = cfg_.image_gen_max_pixels;
    bc.gen_max_frames = cfg_.video_gen_max_frames;
    bc.gen_max_steps  = cfg_.video_gen_max_steps;
    bc.gen_max_refs   = cfg_.image_gen_max_refs;
    bc.state_dtype = cfg_.state_cache_dtype == "f16" ? RAD_F16 : 0;
    bc.draft_coupling = cfg_.draft_coupling ? 1 : 0;
    bc.tp_wire_min_bytes = cfg_.tp_wire_min_kb * 1024;
    bc.expert_file_tier = cfg_.weights_disk_tier ? 1 : 0;
    bc.scope      = "";
    bc.max_enc_patches = cfg_.mm_max_patches > 0 ? cfg_.mm_max_patches : 0;
    bc.max_audio_frames = cfg_.mm_audio_frames > 0 ? cfg_.mm_audio_frames : 0;
    /* A row at every token of the step plus the sampler's one row per sequence before them
     * (core/kld.h); KL mode has no speculation. */
    bc.max_out_rows = cfg_.kld() ? max_tok + cfg_.max_seqs : 0;
    /* Under --prefill-span every step but a lone prefill is planned at the shared budget
     * (Scheduler::step), so a wider step is one sequence; 0 without a span. */
    bc.max_mixed_tok = cfg_.prefill_span > 1 ? std::min(max_tok, prefill_shared_tok(cfg_)) : 0;
    /* --prefill-span-pass step: the routed block's pass is the whole spanned step where the plugin
     * runs such a step serially. */
    bc.span_pass_step = cfg_.prefill_span_step ? 1 : 0;
    /* --kv-resident in tokens, raised to kStreamFloorTokens as kvstream_ring_shape raises it: the
     * arch declares kv_resolve's ring depth from this, and the kernel refuses a carve deeper than
     * the declared table. */
    bc.kv_resident_blocks = cfg_.kv_resident > 0 && cfg_.kv_resident < kStreamFloorTokens
                                ? kStreamFloorTokens
                                : cfg_.kv_resident;
    /* --kv-host-tokens, only under a ring: the id space kv_resolve declares as `blocks`, which must
     * be the residency map's length (KVStreamStore::context_blocks, kvstream_id_blocks). */
    bc.kv_host_tokens = cfg_.kv_resident > 0 ? cfg_.kv_host_tokens : 0;
    /* A streamed-only op is declared only when the architecture streams and the flag asks
     * (kvstream_op_gated). */
    bc.kv_stream_ok = arch_probe_.kv_stream_ok;
    /* The control vector, when one is loaded: this rank's view, or null. A plugin reads it at
     * declare only (the direction table never changes); the per-request switch rides the derived
     * mask, not this struct. */
    if (cvec_.loaded() && rank >= 0 && rank < (int) cvec_views_.size() &&
        (cvec_views_[(size_t) rank].dir || cvec_views_[(size_t) rank].tgate_tbl))
        bc.cvec = &cvec_views_[(size_t) rank];
    return bc;
}

int Engine::cvec_slots_bringup(const std::string& file, const std::string& tried) {
    const std::string arch = meta_.arch_id ? meta_.arch_id : "";
    const int n = cfg_.control_vector_slots;
    if (!CvecSlots::fits(n, meta_.n_layers, meta_.n_embd)) {
        RAD_ERR("--control-vector-slots %d: a table of %d x %lld x %lld elements is past what a "
                "row's int32 switch can address", n, n, (long long)meta_.n_layers,
                (long long)meta_.n_embd);
        return RAD_E_INVAL;
    }
    /* No file is required unless the default is to start on; one that is found must load, and
     * fills slot 0. */
    if (file.empty() && cfg_.control_vector == "on") {
        RAD_ERR("--control-vector on with --control-vector-slots: no control vector found for the "
                "slot '%s' (looked at %s); provide the file, or start with --control-vector off and "
                "turn the default on after uploading '%s'", kCvecDefaultSlot, tried.c_str(),
                kCvecDefaultSlot);
        return RAD_E_NOTFOUND;
    }
    ControlVector cv;
    std::string why;
    if (!file.empty() &&
        control_vector_load(file, arch, meta_.n_embd, meta_.n_layers, &cv, &why) != RAD_OK) {
        RAD_ERR("--control-vector-slots: %s", why.c_str());
        return RAD_E_INVAL;
    }
    if (!file.empty() && (cv.is_cast() || cv.has_token_gates() || cv.per_stream || cv.rank > 1)) {
        RAD_ERR("--control-vector-slots: %s: CAST, per-stream, and multi-rank packages are not "
                "supported with --control-vector-slots", file.c_str());
        return RAD_E_UNSUPPORTED;
    }
    /* The whole table, each layer above 0 declared with the found file's scale where it steers and
     * 1 elsewhere: what a slot holds is folded into its rows against these
     * (control_vector_fold), and an empty slot's rows are zero. */
    std::vector<float> base = control_vector_base_scales(cv);
    if (base.empty()) {
        base.assign((size_t)meta_.n_layers, 1.0f);
        base[0] = 0.0f;
    }
    auto slots = std::make_unique<CvecSlots>(n, arch, meta_.n_embd, meta_.n_layers, base);
    ControlVector table;
    table.n_embd = meta_.n_embd;
    table.n_layers = meta_.n_layers;
    table.first = 1;
    table.last = (int)meta_.n_layers - 1;
    table.scales = base;
    table.dir.assign((size_t)n * (size_t)slots->block_elems(), 0.0f);
    if (!file.empty()) {
        std::vector<float> rows;
        int rc = control_vector_fold(cv, &rows, &why, &base);
        if (rc == RAD_OK) rc = slots->seed(kCvecDefaultSlot, cv, &why);
        if (rc != RAD_OK) {
            RAD_ERR("--control-vector-slots: %s: %s", file.c_str(), why.c_str());
            return RAD_E_INVAL;
        }
        std::copy(rows.begin(), rows.end(), table.dir.begin());
        table.n_dirs = cv.n_dirs;
        table.path = file;
    }
    cvec_ = std::move(table);
    cvec_slots_ = std::move(slots);
    return RAD_OK;
}

/* Timed 256 MiB D2D copy for load-time sharding decisions (driver clock reads idle). The best of
 * kTimed copies: an idle card's memory clock ramps over the first few, and one copy finishes
 * before it does. A headless 7900 XTX idling at 96 MHz times 315, then 382, then 703 GB/s on
 * three back-to-back copies; the display card, already at its top state, times ~717 on each. */
static int64_t measure_mem_bw(int device) {
    TpCardPause pause({ device });
    const int64_t bytes = 256LL << 20;
    if (rad_dev_set(device) < 0) return 0;
    void* src = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
    void* dst = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
    RadStream s = 0;
    RadEvent e0 = 0, e1 = 0;
    int64_t bw = 0;
    /* The two events' timestamps need CP profiling, which is off by default; on just for this copy. */
    const bool was_profiling = aql::profiling_enabled();
    aql::set_profiling_enabled(true);
    if (src && dst && rad_stream_create(&s, 0) >= 0 && rad_event_create(&e0) >= 0 &&
        rad_event_create(&e1) >= 0) {
        rad_memcpy_async(dst, src, bytes, s);       /* fault the pages in before timing them */
        if (rad_stream_sync(s) >= 0) {
            constexpr int kTimed = 5;
            for (int i = 0; i < kTimed; ++i) {
                rad_event_record(e0, s);
                rad_memcpy_async(dst, src, bytes, s);
                rad_event_record(e1, s);
                float ms = 0.f;
                if (rad_event_sync(e1) < 0 || rad_event_elapsed_ms(e0, e1, &ms) < 0 || ms <= 0.f)
                    break;
                const int64_t b = (int64_t)(2.0 * (double)bytes * 1000.0 / (double)ms);
                if (b > bw) bw = b;
            }
        }
    }
    if (e1) rad_event_destroy(e1);
    if (e0) rad_event_destroy(e0);
    if (s) rad_stream_destroy(s);
    aql::set_profiling_enabled(was_profiling);
    if (dst) rad_dev_free(dst, RAD_MEM_DEVICE);
    if (src) rad_dev_free(src, RAD_MEM_DEVICE);
    return bw;
}
ShardDecision eval_shard_decision(const char* flag, int32_t ok, int sh_world, int mode,
                                  int64_t bytes, int64_t ar_bytes, int32_t ar_hops,
                                  int64_t mem_bw, const char* bw_src, bool peer, int n_spec) {
    const int64_t wire = (peer ? 40LL : 7LL) * 1000000000LL; /* bytes a second */
    const int64_t hop_ns = peer ? 4000LL : 29000LL;
    const int64_t rows = n_spec > 0 ? 1LL + n_spec : 1LL;
    const int64_t saved =
        ok && sh_world > 1 && mem_bw > 0 && bytes > 0
            ? (int64_t)((double)bytes * (double)(sh_world - 1) / (double)sh_world * 1e9 /
                        (double)mem_bw)
            : 0;
    const int64_t cost =
        ok && sh_world > 1
            ? (int64_t)((double)ar_hops * (double)hop_ns +
                        (double)rows * (double)ar_bytes * 1e9 / (double)wire)
            : 0;
    /* Pinned host-bounce speculation measured slower with sharding due to verify barriers and
     * 7 GB/s host copies; over P2P (4 us/hop, 40 GB/s), weigh verify collectives against saved
     * step reads directly. */
    const bool drafter_veto = !peer && n_spec > 0;
    const bool on = ok && sh_world > 1 &&
                    (mode > 0 || (mode == 0 && !drafter_veto && saved > 0 && saved >= cost));
    const std::string why =
        !ok            ? fmt("this model's plugin declares no %s", flag + 2)
        : sh_world < 2 ? "one rank: there is nothing to shard across"
        : mode > 0     ? fmt("%s on", flag)
        : mode < 0     ? fmt("%s off", flag)
        : drafter_veto
                       ? "the deployment drafts a step over pinned host memory: the shard saves "
                         "weight reads once a step whatever a step verifies, and pays a "
                         "collective per layer whose payload grows with the rows it verifies and "
                         "whose handshake is one more point where the ranks wait for the busiest "
                         "of them -- measured as a loss with a drafter loaded"
        : mem_bw <= 0  ? "the backend reports no memory bandwidth for these cards, so "
                         "the saving cannot be weighed against the collective"
        : fmt("the shard leaves this rank %lld ns of weight reads a step against the %lld ns "
              "of all-reduce it adds: %d collective%s a step (%lld row%s) over %s, on cards of "
              "%.0f GB/s local bandwidth (%s)",
              (long long)saved, (long long)cost, (int)ar_hops, ar_hops > 1 ? "s" : "",
              (long long)rows, rows > 1 ? "s" : "", peer ? "peer access" : "pinned host memory",
              mem_bw / 1000000000.0, bw_src);
    return { on ? 1 : 0, why };
}

int Engine::declare() {
    /* An architecture that declares no streamed ops cannot stream, so with --kv-resident set on one
     * the flag is turned off here, with the decision named, before anything is planned for it. */
    (void)rad_tools_probe(plugins_, meta_, &arch_probe_, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
    if (cfg_.kv_resident > 0 && arch_probe_.kv_stream_ok == 0) {
        cfg_.kv_resident = 0;
        decide("--kv-resident", "0",
               std::string("architecture '") + (meta_.arch_id ? meta_.arch_id : "?") +
                   "' has no streamed KV path");
    }
    RAD_TRY(lora_targets());
    /* KL mode measures the trunk (core/kld.h): a drafter writes no scored rows and a prefix hit
     * would skip positions the reference holds, so both are off, and an explicit depth is refused
     * rather than ignored. The tower stays off the card unless --mm-max-patches is given: a corpus
     * with pictures (core/kld.h) needs it. */
    if (cfg_.kld()) {
        if (cfg_.n_spec > 0) {
            RAD_ERR("--num-speculative-tokens %d: the KL mode scores the trunk's own rows and "
                    "drafts nothing; leave it at auto or 0", cfg_.n_spec);
            return RAD_E_INVAL;
        }
        cfg_.n_spec = 0;
        cfg_.prefix_cache = false;
        if (cfg_.mm_max_patches < 0) cfg_.mm_max_patches = 0;
        decide("--num-speculative-tokens", "0", "the KL mode scores the trunk's own rows");
        prefix_off_why_ =
            "the KL mode: a prefix hit would start a document past positions the reference holds";
        decide("--no-prefix-cache", "prefix caching off", prefix_off_why_);
    }
    /* --calib-corpus: every token of the corpus through prefill exactly once, so no prefix hit
     * skips any and no drafter adds rows. Load it before declaration so a plugin knows its size
     * and can opt into a separate, proposal-free history pass (RAD_DRAFT_HISTORY). */
    if (cfg_.calib()) {
        if (cfg_.n_spec > 0) {
            RAD_ERR("--num-speculative-tokens %d: a calibration run drafts nothing; leave it at "
                    "auto or 0", cfg_.n_spec);
            return RAD_E_INVAL;
        }
        cfg_.n_spec = 0;
        cfg_.prefix_cache = false;
        if (cfg_.mm_max_patches < 0) cfg_.mm_max_patches = 0;
        decide("--num-speculative-tokens", "0", "a calibration run does not propose draft tokens");
        prefix_off_why_ = "a calibration run: a prefix hit would skip tokens the statistics must count";
        decide("--no-prefix-cache", "prefix caching off", prefix_off_why_);
        calib_ = std::make_unique<Kld>();
        RAD_TRY(calib_->load(cfg_.calib_corpus, vocab_));
        RAD_INFO("calib: %zu documents, %lld tokens from %s", calib_->n_docs(),
                 (long long)calib_->n_tokens(), cfg_.calib_corpus.c_str());
    }
    /* --kld-record beside --calib-dir: the reference's run records the statistics too, over the
     * KL corpus, whose size the plugins are told here; run_kld then feeds the documents so that
     * none is preempted. */
    if (!cfg_.kld_record.empty() && !cfg_.calib_dir.empty()) {
        Kld count;
        RAD_TRY(count.load(cfg_.kld_corpus, vocab_));
        calib_tokens_ = count.n_tokens();
        RAD_INFO("calib: recorded beside the reference, %zu documents, %lld tokens from %s",
                 count.n_docs(), (long long)calib_tokens_, cfg_.kld_corpus.c_str());
    }
    /* An image generator sizes the step itself (RadArchProbe::gen_rows): a denoise pass carries all
     * of an image's latent rows (twice with guidance), and a conditioning pass encodes every
     * reference picture of a request. Operator-given values are kept. No drafting (no tokens) and
     * no prefix cache (a conditioning is read only by its own request). */
    {
        RadArchProbe pb{};
        const int prc = rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels,
                                        cfg_.image_gen_max_refs, cfg_.video_gen_max_frames,
                                        cfg_.video_gen_max_steps);
        if (prc < 0 && (cfg_.image_gen_max_pixels > 0 || cfg_.image_gen_max_refs > 0 ||
                        cfg_.video_gen_max_frames > 0 || cfg_.video_gen_max_steps > 0))
            return prc;
        /* A single-pass model's longest request is one step (RadArchProbe::step_rows). */
        if (pb.step_rows > cfg_.max_tok && !cfg_.given.count("--max-num-batched-tokens")) {
            cfg_.max_tok = pb.step_rows;
            decide("--max-num-batched-tokens", std::to_string(cfg_.max_tok),
                   "a single-pass model: its longest request is one step");
        }
        if (pb.gen_rows > 0 && pb.gen_audio) {
            if (!cfg_.given.count("--max-num-batched-tokens")) {
                cfg_.max_tok = pb.gen_rows;
                decide("--max-num-batched-tokens", std::to_string(cfg_.max_tok),
                       "an audio generator: a window's denoising step, both branches, and a "
                       "prompt chunk of half as many rows a branch");
            }
            if (!cfg_.given.count("--max-num-seqs")) {
                cfg_.max_seqs = 8;
                decide("--max-num-seqs", "8", "an audio generator: four requests at once, two "
                       "branches each");
            }
            if (!cfg_.given.count("--max-model-len") && cfg_.max_ctx == 0) {
                cfg_.max_ctx = pb.gen_ctx > 0 ? pb.gen_ctx : pb.gen_rows;
                decide("--max-model-len", std::to_string(cfg_.max_ctx),
                       "an audio generator: the longest prompt and every frame of the longest "
                       "piece");
            }
            if (cfg_.mm_max_patches < 0) cfg_.mm_max_patches = 0;
            if (cfg_.n_spec < 0) cfg_.n_spec = 0;
            cfg_.prefix_cache = false;
        } else if (pb.gen_rows > 0 && pb.gen_filter) {
            if (!cfg_.given.count("--max-num-batched-tokens")) {
                cfg_.max_tok = pb.gen_rows;
                decide("--max-num-batched-tokens", std::to_string(cfg_.max_tok),
                       "an image filter: a tile's pixels");
            }
            if (!cfg_.given.count("--max-num-seqs")) {
                cfg_.max_seqs = 1;
                decide("--max-num-seqs", "1", "an image filter: a pass is one tile of one picture");
            }
            if (!cfg_.given.count("--max-model-len") && cfg_.max_ctx == 0) {
                cfg_.max_ctx = pb.gen_rows;
                decide("--max-model-len", std::to_string(cfg_.max_ctx), "an image filter: a tile's pixels");
            }
            if (cfg_.mm_max_patches < 0) cfg_.mm_max_patches = 0;
            if (cfg_.n_spec < 0) cfg_.n_spec = 0;
            cfg_.prefix_cache = false;
        } else if (pb.gen_rows > 0 && pb.gen_shape) {
            if (!cfg_.given.count("--max-num-batched-tokens")) {
                cfg_.max_tok = pb.gen_rows;
                decide("--max-num-batched-tokens", std::to_string(cfg_.max_tok),
                       "a shape generator: a denoising step's two branches or a query pass's "
                       "points, whichever is more");
            }
            if (!cfg_.given.count("--max-num-seqs")) {
                cfg_.max_seqs = 1;
                decide("--max-num-seqs", "1", "a shape generator: a pass is one request's");
            }
            if (!cfg_.given.count("--max-model-len") && cfg_.max_ctx == 0) {
                cfg_.max_ctx = pb.gen_rows;
                decide("--max-model-len", std::to_string(cfg_.max_ctx),
                       "a shape generator: a pass's rows");
            }
            if (cfg_.mm_max_patches < 0) cfg_.mm_max_patches = 0;
            if (cfg_.n_spec < 0) cfg_.n_spec = 0;
            cfg_.prefix_cache = false;
        } else if (pb.gen_rows > 0 && pb.gen_video) {
            if (!cfg_.given.count("--max-num-batched-tokens")) {
                cfg_.max_tok = pb.gen_rows;
                decide("--max-num-batched-tokens", std::to_string(cfg_.max_tok),
                       cfg_.video_gen_max_frames > 0
                           ? "a video generator: a denoising step carries the prompt, the "
                             "soundtrack and every patch of the largest video the "
                             "--video-gen-max-frames bound allows"
                           : "a video generator: a denoising step carries the prompt, the "
                             "soundtrack and every patch of the largest, longest video");
            }
            if (!cfg_.given.count("--max-num-seqs")) {
                cfg_.max_seqs = 1;
                decide("--max-num-seqs", "1", "a video generator: a pass is one request's");
            }
            if (!cfg_.given.count("--max-model-len") && cfg_.max_ctx == 0) {
                cfg_.max_ctx = pb.gen_rows;
                decide("--max-model-len", std::to_string(cfg_.max_ctx),
                       "a video generator: a step's rows");
            }
            /* A video generator with a vision tower takes a pass of its patches, the size its
             * plugin states. */
            if (cfg_.mm_max_patches < 0 && pb.gen_patches > 0) {
                cfg_.mm_max_patches = pb.gen_patches;
                decide("--mm-max-patches", std::to_string(cfg_.mm_max_patches),
                       "a video generator: every reference media patch of one conditioning, "
                       "the pass size the plugin states");
            }
            if (cfg_.n_spec < 0) cfg_.n_spec = 0;
            cfg_.prefix_cache = false;
        } else if (pb.gen_rows > 0) {
            if (!cfg_.given.count("--max-num-batched-tokens")) {
                cfg_.max_tok = pb.gen_rows;
                decide("--max-num-batched-tokens", std::to_string(cfg_.max_tok),
                       "an image generator: a denoise pass carries the largest image's latent "
                       "rows twice (with guidance)");
            }
            if (!cfg_.given.count("--max-num-seqs")) {
                cfg_.max_seqs = 16;
                decide("--max-num-seqs", "16", "an image generator: images in one pass");
            }
            if (!cfg_.given.count("--max-model-len") && cfg_.max_ctx == 0) {
                cfg_.max_ctx = pb.gen_rows;
                decide("--max-model-len", std::to_string(cfg_.max_ctx),
                       "an image generator: the longest conditioning, a prompt and its pictures, "
                       "as the generator's rows");
            }
            if (cfg_.mm_max_patches < 0 && pb.gen_patches > 0) {
                cfg_.mm_max_patches = pb.gen_patches;
                decide("--mm-max-patches", std::to_string(cfg_.mm_max_patches),
                       "an image generator: every reference picture of a request at once");
            }
            if (cfg_.n_spec < 0) cfg_.n_spec = 0;
            cfg_.prefix_cache = false;
        }
    }
    /* An E4M3 cache is one plugin's (RadArchProbe::kv_fp8_ok). A plugin that does not say it
     * serves one would declare a cache no attention kernel reads, so the flag is refused with the
     * cache that serves in its place. */
    if (cfg_.kv_cache_dtype == "fp8") {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        if (!pb.kv_fp8_ok) {
            RAD_ERR("--kv-cache-dtype fp8: the '%s' plugin does not serve an E4M3 cache for this "
                    "model; i8 is the 8-bit cache (int8 K and V, a scale each per token and head)",
                    plugins_.arch_plugin.c_str());
            return RAD_E_UNSUPPORTED;
        }
    }
    /* The row split is a graph only the plugin can declare, and it splits over ranks. A plugin
     * that does not say it serves it (RadArchProbe::tp_attn_rows_ok), or a single rank, would
     * serve the head split under a name that promised the other, so the flag is refused rather
     * than ignored. */
    if (cfg_.tp_attn_rows) {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        if (!pb.tp_attn_rows_ok) {
            RAD_ERR("--tp-attn-split rows: the '%s' plugin does not split attention by rows for "
                    "this model (heads does)", plugins_.arch_plugin.c_str());
            return RAD_E_UNSUPPORTED;
        }
        if (cfg_.tp < 2) {
            RAD_ERR("--tp-attn-split rows splits a prefill's attention over tensor-parallel ranks, "
                    "and --tp %d has none to split over (heads does)", cfg_.tp);
            return RAD_E_INVAL;
        }
        RAD_WARN("attention: a prefill-sized step splits by rows over the %d ranks "
                 "(--tp-attn-split rows): every card holds the attention's projections at full "
                 "width, and the result is not bit-identical to the head split", cfg_.tp);
    }
    /* Likewise an f16 recurrent state: a plugin that does not say it declares one would keep f32
     * under a flag that promised half the state memory. */
    if (cfg_.state_cache_dtype == "f16") {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        if (!pb.state_f16_ok) {
            RAD_ERR("--state-cache-dtype f16: the '%s' plugin does not declare its recurrent state "
                    "at f16 for this model (f32 does)", plugins_.arch_plugin.c_str());
            return RAD_E_UNSUPPORTED;
        }
        RAD_INFO("recurrent state cache: f16 (--state-cache-dtype), half the state memory; lossy, "
                 "the generated text differs from f32");
    }
    /* Resolved here, not at argument parsing: the plugin states its drafter's depth, and it is
     * selected only once the container is open. Every consumer of `n_spec` (buffer sizing, kernel
     * bands, the scheduler's window) runs after this. rad_arch_probe is the core's only source of
     * drafter configuration. */
    if (cfg_.n_spec < 0) {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        cfg_.n_spec = pb.draft_depth > 0 ? pb.draft_depth : 0;
        if (cfg_.n_spec > 0)
            RAD_INFO("speculation: depth %d, this drafter's own operating point "
                     "(--num-speculative-tokens N overrides it)", cfg_.n_spec);
        else
            RAD_INFO("speculation: off -- this container carries no draft head");
        decide("--num-speculative-tokens", std::to_string(cfg_.n_spec),
               cfg_.n_spec > 0 ? "the depth the drafter in this container states as its operating point"
                               : "this container carries no draft head");
    }
    /* Chained launches pay where a step's kernels have chained forms and cost where a chained
     * kernel sits between plain ones, which take the barrier bit on both sides of it. On two
     * R9700 Qwen3.8-27B's IQ8R step went from 32.1 to 22.0 ms without a drafter and from 36.5 to
     * 26.5 with DFlash2, Gemma 4 31B's int8 step from 35.8 to 27.6 and from 42.1 to 31.2 with its
     * assistant head, a Qwen3.8-Flash-Next pass under its draft head gained 10%; on 4x R9700 the
     * 26B-A4B with DFlash gained 1%; the routed Qwen3.6-35B-A3B, whose grouped GEMMs have no
     * chained form, lost 1 to 2%. So they are on only where the model's plugin measured a gain
     * (RadArchProbe::chain_pays): while its drafter decodes speculatively (RAD_CHAIN_SPEC), or
     * with and without one (RAD_CHAIN_ALWAYS). */
    {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        const bool always = pb.chain_pays == RAD_CHAIN_ALWAYS;
        const bool pays = always || (cfg_.n_spec > 0 && pb.chain_pays != RAD_CHAIN_NONE);
        /* Their packets go without the packet processor's acquire where every row that can chain
         * acquires in the kernel for all it reads (RadKernelChainFn saying 2): one row that does
         * not, from any library this engine loaded, keeps the acquire on all of them, since a
         * queue's packets are not told apart by library. */
        bool fenced = pays;
        for (const KernelRow& row : reg_->rows())
            if (row.info && reg_->row_runs_on_device(row) && row.chain && !row.chain_fenced)
                fenced = false;
        /* Off means off: told that chains pay, the row resolver would still hand `chain` to every
         * row that has a chained form, and those run slower than the plain ones for nothing. */
        const bool env_off = aql::chain_env_off();
        const char* blocked = aql::chain_blocked_why();
        rad_dev_chain_infer(pays && !env_off && !blocked ? (fenced ? 2 : 1) : 0);
        const bool on = rad_dev_chain_enabled() != 0 && !env_off && !blocked;
        const char* why = on      ? (always ? "the model's plugin measured a gain with them"
                                            : "the model's plugin measured a gain with its "
                                              "speculative drafter")
                          : !pays ? "no drafter whose plugin measured a gain with them decodes "
                                    "speculatively"
                          : env_off ? "disabled by RADIANCE_AQL_CHAIN=0"
                          : blocked ? blocked
                                    : "the device backend does not chain";
        RAD_INFO("chained launches: %s -- %s%s", on ? "on" : "off", why,
                 !on ? ""
                 : rad_dev_chain_unfenced() ? "; their packets take no acquire from the packet processor"
                                            : "; their packets keep the packet processor's acquire "
                                              "(a row that chains does not acquire for its scalar "
                                              "loads itself)");
        decide("chained launches", on ? "on" : "off", why);
    }
    /* --shard-trunk / --shard-attn auto trade: weigh saved weight reads against added collectives. */
    {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels,
                              cfg_.image_gen_max_refs);
        const int world = cfg_.tp > 1 ? cfg_.tp : 1;
        int attn_world = world;
        if (pb.attn_shard_groups > 0)
            while (attn_world > 1 && pb.attn_shard_groups % attn_world) --attn_world;
        const bool peer = p2p_measured_ >= 0 ? p2p_measured_ == 1 : cfg_.p2p != RAD_P2P_OFF;
        const bool weigh = (peer || cfg_.n_spec == 0) &&
                           ((pb.trunk_shard_ok && world > 1 && cfg_.shard_trunk == 0) ||
                            (pb.attn_shard_ok && attn_world > 1 && cfg_.shard_attn == 0));
        const std::vector<int> cards = rank_devices();
        int64_t mem_bw = 0;                 /* the slowest card in the group's local bandwidth */
        const char* bw_src = "";
        for (int r : cards) {
            /* Measured first: the driver's rated clock is what the memory is clocked at when it
             * is idle, which on the cards this was tried on reads some six times under what a
             * decode step gets out of them. */
            const int64_t measured = weigh ? measure_mem_bw(r) : 0;
            RadDeviceProps p{};
            const int64_t rated = rad_dev_props(r, &p) < 0 ? 0 : p.mem_bw_bytes_per_s;
            const int64_t bw = measured > 0 ? measured : rated;
            if (bw <= 0) continue;
            if (mem_bw == 0 || bw < mem_bw) {
                mem_bw = bw;
                bw_src = measured > 0 ? "measured by a copy"
                                      : "rated from the driver's memory clock";
            }
        }
        /* measure_mem_bw selects each card in turn; leave the thread on the first rank's. */
        if (!cards.empty()) (void)rad_dev_set(cards[0]);
        auto eval_shard = [&](const char* flag, int32_t ok, int sh_world, int mode,
                              int64_t bytes, int64_t ar_bytes, int32_t ar_hops) {
            const ShardDecision d = eval_shard_decision(flag, ok, sh_world, mode, bytes, ar_bytes,
                                                        ar_hops, mem_bw, bw_src, peer, cfg_.n_spec);
            decide(flag, d.on ? "on" : "off", d.why.c_str());
            return d.on;
        };
        trunk_shard_ = eval_shard("--shard-trunk", pb.trunk_shard_ok, world, cfg_.shard_trunk,
                                  pb.shard_bytes, pb.shard_ar_bytes, pb.shard_ar_hops);
        attn_shard_  = eval_shard("--shard-attn", pb.attn_shard_ok, attn_world, cfg_.shard_attn,
                                  pb.attn_shard_bytes, pb.attn_shard_ar_bytes,
                                  pb.attn_shard_ar_hops);
    }
    /* Trees: a block drafter's proposals verified as a tree, where the model's plugin measured a
     * gain with one (RadArchProbe::tree_pays; the Gemma 4 31B with DFlash2: +7% single-stream
     * decode, +6-9% aggregate at 1-16 users on 4x R9700) and the drafter decodes speculatively.
     * A tree changes no token, only how many drafts land a step. */
    {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        /* A tree is verified only behind a step issued ahead (step_loop). The KL mode, which issues
         * none, drafts nothing either (n_spec is 0 there by now), so this never runs under it. */
        draft_tree_ = cfg_.n_spec > 0 && pb.tree_pays != 0;
        ckpt_snap_ok_ = pb.ckpt_snap_ok != 0;
        /* The checkpoint stage (KVManager::ckpt_stage), planned before any KV plan is made, where
         * a tail snapshot can be taken inside the last chunk: the plugin cuts its step for it and
         * a hit resumes at the nearest snapshot (the exact grid snapshots where a chunk starts). */
        cfg_.ckpt_stage = ckpt_snap_ok_ && !cfg_.prefix_exact;
        if (draft_tree_) {
            const char* why = "the model's plugin measured a gain with them";
            RAD_INFO("draft trees: asked -- %s", why);
            decide("draft trees", "asked", why);
        }
    }
    /* --draft-suffix: SuffixDecoding's selector (core/sched/suffix.h). A suffix step verifies up to
     * `draft_suffix_max` rows of the sequence's own history while the head still drafts its own
     * `n_spec` rounds, so the verify window every consumer of `n_spec` sees (buffers, rings, the
     * scheduler's window) becomes the larger of the two and the head's rounds are kept apart in
     * `n_spec_head`. A serial head's chain only: a block drafter's block is fixed. It works with
     * the fixed chain, with --draft-depth adaptive (whose depth stays within the head's rounds)
     * and with the traversal verify (a suffix row binds no coupled state, so it is a leaf of the
     * walk); the block verify decides a head chain as a whole and is refused. */
    cfg_.n_spec_head = 0;
    if (cfg_.draft_suffix) {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        const char* bad = nullptr;
        if (cfg_.n_spec <= 0)                         bad = "speculation is off (this container carries no draft head)";
        else if (draft_tree_)                         bad = "it needs a drafter's chain, not a block drafter's tree";
        else if (cfg_.draft_window == DraftWindow::Adaptive)
                                                      bad = "it needs the fixed window (--draft-window fixed)";
        else if (cfg_.draft_verify_block)             bad = "it cannot be combined with --draft-verify block "
                                                            "(a suffix chain is no block; --draft-verify token | traversal)";
        if (bad) {
            RAD_ERR("--draft-suffix on: %s", bad);
            return RAD_E_UNSUPPORTED;
        }
        /* A block drafter (DFlash2): its pass and its buffers are declared for the block the
         * verify window names (num-speculative-tokens picks it), so the window stays the block's
         * and a suffix chain is cut to it. Its context pass mirrors every row the trunk verified,
         * so a suffix step leaves no hole in its cache. */
        if (pb.draft_depth_fixed && cfg_.draft_suffix_max > cfg_.n_spec) {
            RAD_WARN("--draft-suffix-max %d: a block drafter's verify window is its block, %d draft(s); "
                     "a suffix step verifies at most that many", cfg_.draft_suffix_max, cfg_.n_spec);
            cfg_.draft_suffix_max = cfg_.n_spec;
        }
        const int window = std::max(cfg_.n_spec, cfg_.draft_suffix_max);
        if (window > (int)RAD_SCHED_MAX_SPEC) {
            RAD_ERR("--draft-suffix-max %d is past the largest verify window (%d)", cfg_.draft_suffix_max,
                    (int)RAD_SCHED_MAX_SPEC);
            return RAD_E_INVAL;
        }
        cfg_.n_spec_head = cfg_.n_spec;
        cfg_.n_spec      = window;
        RAD_INFO("draft suffix: on -- a host-built step verifies up to %d row(s) of the sequence's own "
                 "history when its last %d token(s) recur (path score >= %.2f); the head drafts %d "
                 "round(s), the verify window is %d", cfg_.draft_suffix_max, cfg_.draft_suffix_min_match,
                 (double)cfg_.draft_suffix_min_score, cfg_.n_spec_head, window);
        decide("draft suffix", "on", "--draft-suffix on");
    }
    /* The vision encoder's pass size. A container records its tower in `radiance.encoder` (written
     * when the tower's weights went in); a checkpoint served directly has one if it has a
     * vision_config. 16384 patches is a 2048 x 2048 image; the reference processor allows 16x that
     * area, which would need 16x the activation memory on every card. */
    const bool explicit_text_only = cfg_.mm_max_patches == 0;
    if (cfg_.mm_max_patches < 0) {
        const char* enc = rad_meta_gets(&meta_, "radiance.encoder", "");
        /* A checkpoint's vision_config states a tower as a flat patch_size, or (Unlimited-OCR's
         * DeepEncoder) only the per-width tables under a `vision_config.image_size`. */
        const bool tower = rad_meta_geti(&meta_, "vision_config.patch_size", 0) > 0 ||
                           rad_meta_geti(&meta_, "vision_config.image_size", 0) > 0;
        cfg_.mm_max_patches = (enc && *enc) || (!file_ && tower) ? 16384 : 0;
        /* A build with no media decoder (RAD_WITH_FFMPEG) refuses every media part, so a tower it
         * loaded could never run a pass: it would only hold card memory the routed experts are
         * short of. Qwen3.8-Flash-Next at tp 2 on two R9700: 857 MiB a rank, about 800 expert
         * units a rank that the routed GEMMs then read from the pinned pool over the link instead
         * of from the card. An explicit --mm-max-patches still loads the tower. */
        const bool undecodable = cfg_.mm_max_patches > 0 && !mm::decoder_available();
        if (undecodable) cfg_.mm_max_patches = 0;
        /* Whole output rows a pass: the plugin's merge, when it states one. */
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        if (cfg_.mm_max_patches > 0 && pb.enc_merge > 1)
            cfg_.mm_max_patches -= cfg_.mm_max_patches % pb.enc_merge;
        if (undecodable)
            RAD_INFO("media: off -- the model carries a vision tower, but this build has no media "
                     "decoder (RAD_WITH_FFMPEG) and would refuse every media part, so the tower "
                     "is not loaded and its card memory goes to the experts and the cache; "
                     "--mm-max-patches N loads it all the same");
        else if (cfg_.mm_max_patches == 0 && tower)
            RAD_INFO("media: off -- the checkpoint has a vision tower but this container was "
                     "converted without its weights; convert again to serve images and video");
        decide("--mm-max-patches", std::to_string(cfg_.mm_max_patches),
               cfg_.mm_max_patches > 0
                   ? "the model carries a vision tower: 16384 patches is a 2048 x 2048 image, the "
                     "largest one encoder pass takes"
               : undecodable ? "the model carries a vision tower, but this build has no media "
                               "decoder to feed it"
               : tower ? "the checkpoint has a vision tower but this container was converted "
                         "without its weights"
                       : "the model carries no vision tower");
    }
    /* The audio encoder's pass: the plugin's longest clip, when the model file carries an audio
     * encoder (`radiance.encoder` names one) and the deployment is not text-only. Disabled when
     * --mm-max-patches 0 was requested explicitly or no media decoder is compiled in, while
     * keeping audio-only models (no vision tower) enabled when a decoder is available. */
    if (cfg_.mm_audio_frames < 0) {
        const char* enc = rad_meta_gets(&meta_, "radiance.encoder", "");
        const bool named = enc && std::strstr(enc, "audio") != nullptr;
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        const bool text_only = explicit_text_only || !mm::decoder_available();
        cfg_.mm_audio_frames = !text_only && pb.audio_frames > 0 && (named || !file_)
                                   ? pb.audio_frames : 0;
    }

    /* --prefill-interleave not given: auto:0.25, decode-only steps for a quarter of a chunk
     * step's time while prompts prefill beside decoding sequences. Not where the schedule must
     * not follow timing (--deterministic) or nothing decodes beside a prefill (a generator's
     * passes, KL mode's scoring); an explicit N or auto[:SHARE] is kept as given. */
    if (!cfg_.prefill_interleave_set) {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        const char* none = pb.gen_rows > 0 ? "a generator: its passes carry no decode rows"
                         : cfg_.kld() ? "KL mode scores documents and decodes nothing" : nullptr;
        if (none || cfg_.deterministic) {
            decide("--prefill-interleave", "0", none ? none : "--deterministic keeps a "
                   "timing-independent schedule (--prefill-interleave N or auto overrides it)");
        } else {
            cfg_.prefill_interleave = -1;
            cfg_.prefill_interleave_share = 0.25;
            decide("--prefill-interleave", "auto:0.25", "decode-only steps for a quarter of a "
                   "chunk step's time while prompts prefill beside decoding sequences");
        }
    }

    /* Control vectors are resolved before any rank declares, because the plugin reads the
     * direction table from RadBuildCtx. Only `--control-vector off|on` loads one; without it
     * nothing is looked for and the graph declares no projection op. An explicit
     * `--control-vector-file` names the file instead of discovery, and a named file that does
     * not load is refused rather than fallen back from. With the feature on, a plugin that does
     * not apply control vectors (RadArchProbe::control_vector_ok), no file found, or a file that
     * does not fit this model is refused: the operator asked for the feature. The operation's
     * parameters come from the package's own JSON. The flag's value is the request default. */
    if (cfg_.control_vector == "disabled") {
        RAD_INFO("control vectors: not loaded (no --control-vector); a request that asks for one is "
                 "refused");
    } else {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        if (!pb.control_vector_ok) {
            RAD_ERR("--control-vector %s: the '%s' plugin does not apply control vectors for this "
                    "model", cfg_.control_vector.c_str(), plugins_.arch_plugin.c_str());
            return RAD_E_UNSUPPORTED;
        }
        const std::string arch = meta_.arch_id ? meta_.arch_id : "";
        std::string proj_path, tried;
        if (!cfg_.control_vector_file.empty()) {
            proj_path = cfg_.control_vector_file;
        } else {
            /* Keyed by the model's structural identity from the container header. Checks local
             * paths, $RADIANCE_HOME/vectors/, and the persistent HF vector cache first; if not
             * cached yet, fetches StillDeadcode/radiance-vectors once via hfget.sh and retries. */
            const std::string vec_cache = hf_vectors_cache_dir(cfg_);
            (void) control_vector_discover(cfg_.model, arch, cfg_.radiance_home, &proj_path,
                                           &tried, meta_.n_embd, meta_.n_layers, vec_cache);
            if (proj_path.empty() && !vec_cache.empty()) {
                std::string fetched;
                if (hf_fetch_vectors(cfg_, &fetched) && !fetched.empty()) {
                    (void) control_vector_discover(cfg_.model, arch, cfg_.radiance_home,
                                                   &proj_path, &tried, meta_.n_embd,
                                                   meta_.n_layers, fetched);
                }
            }
        }
        std::string why;
        if (pb.control_vector_glp && cfg_.control_vector_slots > 0) {
            /* Slots fold a strength into the rows and take additive and llama.cpp files, none of
             * which a GLP fold site applies. */
            RAD_ERR("--control-vector-slots: the '%s' plugin applies GLP fold-site files, which "
                    "load only through --control-vector", plugins_.arch_plugin.c_str());
            return RAD_E_UNSUPPORTED;
        }
        if (cfg_.control_vector_slots > 0) {
            /* A table of slots, uploaded to while serving. */
            RAD_TRY(cvec_slots_bringup(proj_path, tried));
        } else if (proj_path.empty()) {
            RAD_ERR("--control-vector %s: no control vector found for this model (looked at %s)",
                    cfg_.control_vector.c_str(), tried.c_str());
            return RAD_E_NOTFOUND;
        } else if (control_vector_load(proj_path, arch, meta_.n_embd, meta_.n_layers, &cvec_,
                                       &why, {}, pb.control_vector_glp, meta_.name) != RAD_OK) {
            RAD_ERR("--control-vector %s: %s", cfg_.control_vector.c_str(), why.c_str());
            cvec_ = ControlVector{};
            return RAD_E_INVAL;
        }
    }
    if (cvec_.loaded()) {
        cvec_views_.assign(ranks_.size(), RadControlVector{});
        /* With slots each request carries its slot's salt (Request::cvec_salt). */
        cvec_salt_ = cvec_slots_ ? 0 : control_vector_salt(cvec_);
        /* The request default; --kld-record / --kld-ref score documents with it, as they serve no
         * request that could carry the field. */
        const bool default_on = cfg_.control_vector == "on";
        cvec_default_.store(default_on);
        if (cvec_.is_cast() || cvec_.has_token_gates()) {
            cvec_set_cast_mode(&cvec_cast_, true, cvec_.cast_think_after, cvec_.is_cast(),
                               control_vector_cast_trace_enabled(),
                               cvec_.cast_skip_answer_on_tools);
        } else {
            cvec_set_cast_mode(&cvec_cast_, false);
        }
        if (cvec_slots_) {
            const bool filled = cvec_slots_->has(kCvecDefaultSlot);
            RAD_INFO("control vectors: %d slots of %lld x %lld; slot '%s' %s%s -- default %s",
                     cvec_slots_->size(), (long long) cvec_.n_layers, (long long) cvec_.n_embd,
                     kCvecDefaultSlot, filled ? "holds " : "is empty",
                     filled ? cvec_.path.c_str() : " (upload one: POST /admin/control-vectors)",
                     default_on ? "ON" : "off");
            decide("control vectors", std::to_string(cvec_slots_->size()) + " slots",
                   "--control-vector-slots; uploads last until the model is unloaded");
        } else {
            RAD_INFO("control vectors: %s: %lld directions of %lld, layers %d..%d, scale %.3f -- "
                     "default %s%s",
                     cvec_.path.c_str(), (long long) cvec_.n_dirs,
                     (long long) cvec_.n_embd, cvec_.first, cvec_.last, (double) cvec_.user_scale,
                     default_on ? "ON" : "off",
                     default_on ? " (--control-vector on; a request can still say false)"
                                : " until a request asks for it (the dashboard's switch, or a request's "
                                  "`control_vector` field)");
            decide("control vectors", cvec_.path,
                   "found beside the container, in its directory, or in $RADIANCE_HOME/vectors; "
                   "requests opt in");
        }
    } else {
        cvec_default_.store(false);
        cvec_set_cast_mode(&cvec_cast_, false);
    }

    /* --expert-profile, read before the declare: the planner ranks residency by it, and a plugin
     * may derive its expert-parallel split from it (rad_expert_profile), which every rank must
     * see alike. */
    RAD_TRY(expert_profile_load());

    /* Declare once per rank (rank and world_size in RadBuildCtx; the plugin declares dimensions
     * already divided, spec §9), every rank concurrently on its own thread. Concurrency is
     * required: kernel init() runs during declare, and a collective's init is a rendezvous
     * (libr4d's all-reduce publishes its peer scratch pointer and waits for every other rank), so
     * a serial loop times out. Registry::select() and init_instance() share a mutex for this. Each
     * thread binds its device first, because the current device is thread-local and the init
     * allocates on it. */
    std::vector<int>         st(ranks_.size(), RAD_OK);
    std::vector<std::thread> th;
    th.reserve(ranks_.size());
    for (auto& rp : ranks_) {
        Rank* r = rp.get();
        th.emplace_back([this, r, &st] {
            EngineScope es(owner_, cfg_.served_model_name.c_str());
            rad_deterministic_set(cfg_.deterministic ? 1 : 0);
            const int ri = r->index;
            LogRank lr(ri);
            if (rad_dev_set(r->device) < 0) {
                RAD_ERR("rank %d: could not bind device %d to declare on", ri, r->device);
                st[(size_t)ri] = RAD_E_DEVICE;
                return;
            }
            /* This rank's copy of the control vector's directions, on the device the thread has
             * just bound. Uploaded outside the program's arena: it is not a weight (it is not in
             * the container) and not an activation (it lives for the deployment). */
            if (cvec_.loaded()) {
                const float* d = control_vector_upload(cvec_, ri);
                if (!d) {
                    st[(size_t)ri] = RAD_E_DEVICE;
                    return;
                }
                cvec_views_[(size_t)ri] = control_vector_view(cvec_, d);
            }
            const RadBuildCtx bc = build_ctx(ri, cfg_.max_tok);
            LoraDeclare ld;
            ld.cfg = &cfg_.lora;
            ld.targets = lora_targets_;
            ld.sites_out = &r->lora_sites;
            st[(size_t)ri] = rad_tools_declare(plugins_, meta_, bc, &r->program,
                                               [this, ri](RadBuilder* bb, int64_t lw) {
                                                   return declare_sampler(ri, bb, lw);
                                               },
                                               nullptr, sources(), true,
                                               cfg_.lora.enabled() ? &ld : nullptr,
                                               &expert_profile_);
        });
    }
    /* A message is a step's bf16 residual rows, so the floor is a row count: a decode step has
     * sequences x (1 + speculative depth) rows. */
    if (cfg_.tp > 1 && !cfg_.tp_wire_exact) {
        const int64_t row_bytes = meta_.n_embd > 0 ? meta_.n_embd * 2 : 1;
        const int64_t exact_rows = (cfg_.tp_wire_min_kb * 1024 + row_bytes - 1) / row_bytes - 1;
        RAD_WARN("tp wire: LOSSY (--tp-wire wht6) at %lld KiB a message and above. A cross-rank "
                 "all-reduce of that size carries a quantised payload instead of bf16 (libr4d's "
                 "is Walsh-Hadamard-rotated 6-bit at two ranks and tiered int8 at three and "
                 "four), so this process does not compute the same function the exact wire does. "
                 "Steps of at most %lld rows are exact: single-sequence decode, and a "
                 "decode step until sequences x (1 + speculative depth) passes that; prefill and "
                 "a busy decode step are lossy. --tp-wire-min-kb moves the floor.",
                 (long long)cfg_.tp_wire_min_kb, (long long)exact_rows);
    }

    for (auto& t : th) t.join();

    /* Transient OOM during kernel init (e.g. a collective scratch allocation beside another model
     * loading on the same cards) must surface as RAD_E_NOMEM before miss_report turns the refused
     * band into a permanent RAD_E_UNSUPPORTED, and must win over a peer's cascaded RAD_E_STATE. */
    for (size_t i = 0; i < st.size(); ++i) if (st[i] == RAD_E_NOMEM) return RAD_E_NOMEM;

    /* Declare always completes and reports the full miss list (spec §1 step 4), after the join and
     * in rank order so lists do not interleave. Printed once when all ranks agree (the normal
     * case); a rank that differs gets its own report. */
    {
        std::vector<MissReport> rep;
        for (auto& r : ranks_) rep.push_back(miss_report(r->program, device_is_host()));
        bool same = true;
        for (size_t i = 1; i < rep.size(); ++i) if (!(rep[i] == rep[0])) same = false;

        for (size_t i = 0; i < rep.size(); ++i) {
            if (same && i > 0) break;
            const std::string who = same && rep.size() > 1 ? fmt("all %zu ranks", rep.size())
                                                           : fmt("rank %d", ranks_[i]->index);
            if (!rep[i].device.empty()) {
                RAD_ERR("%s: %zu device band(s) resolved to no kernel -- a request that lands in "
                        "one of them cannot run:", who.c_str(), rep[i].device.size());
                for (const std::string& l : rep[i].device) RAD_ERR("    %s", l.c_str());
            }
            if (!rep[i].host_only.empty()) RAD_INFO("%s", rep[i].host_only.c_str());
            if (!rep[i].host.empty()) RAD_INFO("%s", rep[i].host.c_str());
        }
        /* A hole refuses startup: the bands come from this run's limits, so a request can land in
         * one, and that step would fail at issue and stop the engine. --debug-graph serves nothing,
         * so it continues to print the graph and reports the holes in its exit status
         * (Engine::dump). */
        for (const MissReport& m : rep)
            if (!m.device.empty() && !cfg_.debug_graph) {
                if (m.lossy_wire)
                    RAD_ERR("the band(s) above include the lossy wire --tp-wire wht6 asks for, "
                            "which the loaded kernel libraries do not implement at --tp %d; "
                            "--tp-wire exact asks for the exact one", cfg_.tp);
                RAD_ERR("not starting: the kernel libraries loaded have no kernel for the device "
                        "band(s) above, and this model needs them");
                return RAD_E_UNSUPPORTED;
            }
    }
    /* With control-vector slots one launch serves rows with different directions, which a kernel
     * must advertise. Additive steering (single-vector or slots) requires RAD_KERNEL_CAP_CVEC_ADD;
     * project-only setups without additive vectors remain compatible with older kernels. */
    if (cvec_slots_) {
        bool add_ok = true;
        std::string add_why;
        for (auto& r : ranks_) {
            r->program.cvec_slots = true;
            std::string why;
            if (control_vector_check_kernels(r->program, &why,
                                             RAD_KERNEL_CAP_CVEC_ROW_OFFSET) != RAD_OK) {
                RAD_ERR("--control-vector-slots %d: rank %d: %s", cfg_.control_vector_slots,
                        r->index, why.c_str());
                return RAD_E_UNSUPPORTED;
            }
            if (add_ok &&
                control_vector_check_kernels(r->program, &add_why,
                                             RAD_KERNEL_CAP_CVEC_ADD) != RAD_OK) {
                add_ok = false;
            }
        }
        cvec_slots_->set_allow_add(add_ok);
        int first = 0, last = 0;
        float strength = 0.0f;
        std::string source;
        CvecMode def_mode = CvecMode::Project;
        if (!add_ok &&
            cvec_slots_->info(kCvecDefaultSlot, &first, &last, &strength, &source, &def_mode) &&
            def_mode == CvecMode::Add) {
            RAD_ERR("--control-vector-slots %d: startup additive vector: %s",
                    cfg_.control_vector_slots, add_why.c_str());
            return RAD_E_UNSUPPORTED;
        }
    } else if (cvec_.loaded() && cvec_.mode == CvecMode::Add) {
        for (auto& r : ranks_) {
            std::string why;
            if (control_vector_check_kernels(r->program, &why, RAD_KERNEL_CAP_CVEC_ADD) != RAD_OK) {
                RAD_ERR("--control-vector %s: rank %d: %s", cfg_.control_vector.c_str(),
                        r->index, why.c_str());
                return RAD_E_UNSUPPORTED;
            }
        }
    }
    /* Checkpoint weights that cannot be served as stored cannot be loaded; name them all with the
     * remedy. */
    if (ckpt_src_) {
        const std::vector<std::string> no = ckpt_src_->refused();
        if (!no.empty()) {
            RAD_ERR("%zu weight(s) of %s are not in a form the engine serves as it stands -- "
                    "nothing is quantised at load. Convert the checkpoint to a container with a "
                    "recipe that says what they become (rad-convert --recipe):", no.size(),
                    cfg_.model.c_str());
            for (size_t i = 0; i < no.size() && i < 16; ++i) RAD_ERR("    %s", no[i].c_str());
            if (no.size() > 16) RAD_ERR("    ... and %zu more", no.size() - 16);
            return RAD_E_UNSUPPORTED;
        }
    }
    for (size_t i = 0; i < st.size(); ++i) if (st[i] < 0) return st[i];
    RAD_INFO("declare: %zu ops, %zu weights, %zu buffers, %zu KV groups",
             ranks_[0]->program.ops.size() - 1, ranks_[0]->program.weights.size() - 1,
             ranks_[0]->program.buffers.size() - 1, ranks_[0]->program.kv_groups.size());

    /* The draft head is exactly what the plugin declared (rad_declare_drafter). The core never
     * infers one from weight names or metadata, so third-party drafters need no core changes. */
    const Program& p0 = ranks_[0]->program;
    drafter_       = p0.drafter;
    drafter_name_  = p0.drafter_name;
    drafter_.name  = drafter_name_.c_str();
    const bool calib_history = drafter_.kind == RAD_DRAFT_HISTORY;
    if (calib_history && !cfg_.calib()) {
        RAD_ERR("'%s' history calibration requires --calib-corpus; it cannot run with "
                "--kld-record", drafter_.name);
        return RAD_E_UNSUPPORTED;
    }
    if (cfg_.n_spec <= 0 && !calib_history) drafter_ = RadDrafterDecl{};
    /* A tree drafter (rad_drafter_tree): its parents plane rides with the proposal. */
    tree_         = drafter_.kind == RAD_DRAFT_BLOCK && drafter_.depth > 0 && p0.drafter_tree;
    tree_parents_ = tree_ ? p0.drafter_parents : 0;
    /* --draft-short-from auto: a chain keeps its own block, a tree runs its short block from two
     * decoding sequences on. Its nodes are verify rows every drafting sequence pays for, which a
     * wide tree's extra nodes repay at one sequence and not at many. */
    short_from_    = cfg_.draft_short_from >= 0 ? cfg_.draft_short_from : (tree_ ? 2 : 0);
    drafter_short_ = drafter_.kind == RAD_DRAFT_BLOCK && short_from_ > 0
                   ? p0.drafter_short_block : 0;
    if (cfg_.draft_short_from > 0 && drafter_.kind == RAD_DRAFT_NONE)
        RAD_WARN("--draft-short-from %lld: this deployment runs no drafter, so there is no block "
                 "to shorten", (long long)cfg_.draft_short_from);
    else if (cfg_.draft_short_from > 0 && !drafter_short_)
        RAD_WARN("--draft-short-from %lld: '%s' %s", (long long)cfg_.draft_short_from,
                 drafter_name_.c_str(),
                 drafter_.kind == RAD_DRAFT_BLOCK ? "declares no shorter block, so it keeps its own"
                                                  : "is a serial head, which proposes no block");
    if (drafter_short_ && tree_)
        RAD_INFO("speculation: from %lld decoding sequences on, '%s' runs its short block of %lld "
                 "row(s), a tree of %lld node(s) over it", (long long)short_from_,
                 drafter_name_.c_str(), (long long)drafter_short_,
                 (long long)std::min<int64_t>(drafter_.depth, drafter_short_ - 1));
    else if (drafter_short_)
        RAD_INFO("speculation: from %lld decoding sequences on, '%s' runs its short block of %lld "
                 "row(s), %lld token(s)", (long long)short_from_,
                 drafter_name_.c_str(),
                 (long long)drafter_short_,
                 (long long)(drafter_short_ - ((drafter_.block > 0 ? drafter_.block
                                                                   : drafter_.depth + 1) -
                                               drafter_.depth)));
    if (tree_)
        RAD_INFO("speculation: '%s' proposes a tree of %d node(s); each verify follows the deepest "
                 "path the target agrees with, and that path's K and V move into place",
                 drafter_.name, drafter_.depth);
    if (cfg_.spec_ngram > 0 && drafter_.kind != RAD_DRAFT_NONE) {
        RAD_ERR("--spec-ngram drafts by prompt lookup alone, and this container declares the draft "
                "head '%s'; serve it with --num-speculative-tokens N, where prompt lookup fills in "
                "for the sequences the head declines", drafter_.name);
        return RAD_E_INVAL;
    }
    if (calib_history) {
        RAD_INFO("calib: '%s' history only; no draft proposals", drafter_.name);
    } else if (drafter_.kind != RAD_DRAFT_NONE) {
        /* A zero proposal handle means the sampler's token buffer: the head's logits go through
         * the ordinary sampler chain. */
        RAD_INFO("speculation: %s",
                 drafter_.kind == RAD_DRAFT_BLOCK
                 ? fmt("'%s' proposes %d token(s) in ONE block pass over %lld row(s) (mask id %d, "
                       "window %lld); prompt lookup fills in for any sequence it declines",
                       drafter_.name, drafter_.depth, (long long)drafter_.block,
                       (int)drafter_.mask_token, (long long)drafter_.window).c_str()
                 : fmt("'%s' drafts %d token(s) a step in %d serial pass(es); prompt lookup fills "
                       "in for any sequence it declines",
                       drafter_.name, drafter_.depth, drafter_.depth).c_str());
    } else if (cfg_.n_spec > 0 && cfg_.spec_ngram > 0) {
        /* --spec-ngram leaves the head out (RadBuildCtx::draft_head_off); the probe still names the
         * container's head, by its stated depth, though nothing declared it. */
        RAD_INFO("speculation: prompt lookup only (--spec-ngram %d) -- %s", cfg_.spec_ngram,
                 arch_probe_.draft_depth > 0
                 ? "the container's draft head is left out: not declared, loaded or placed"
                 : "this container declares no draft head");
    } else if (cfg_.n_spec > 0) {
        RAD_INFO("speculation: prompt lookup only -- this container declares no draft head");
    }
    probe_arena_levels();
    return RAD_OK;
}

/* The mebibyte between a level's highest buffer and the memory above it, which is lent or holds
 * the stager's ring: what a kernel writes past the rows it was given lands there rather than in
 * an expert's weights. */
static constexpr int64_t kArenaGuard = 1ll << 20;

/* The activation arena's smaller levels, sized by the plugin itself.
 *
 * Activations are declared for the largest step, but a decode step uses a few dozen of a prefill
 * chunk's rows, leaving most of the arena idle. The plugin declares again at smaller step sizes
 * (RadBuildCtx::shape_probe), since only its shape rules know how each buffer scales; each answer
 * with the same buffers and fewer rows becomes a level: same fixed region, transients packed lower,
 * the arena above them free while steps stay that small.
 *
 * The smallest level is at least 256 rows. A tiled kernel may write padding rows of its last tile;
 * the real size is a multiple of every tile, and levels keep that property so padding never
 * reaches the next buffer or past the level's end. Each level is 4x the one below, up to the chunk.
 *
 * Under --prefill-span there is one level more, at the shared budget (prefill_shared_tok). The
 * full plan is sized for a spanned step, which only a prefill alone in its step takes; every other
 * step is at most the shared size, and at this level the span's extra rows are lent.
 *
 * A refused level is simply dropped. */
void Engine::probe_arena_levels() {
    for (auto& r : ranks_) r->arena_levels.clear();
    RadArchProbe pb{};
    (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
    if (!pb.shape_probe_ok) {
        RAD_INFO("activation arena: not lent -- the '%s' plugin does not declare at a smaller step "
                 "size (RadArchProbe::shape_probe_ok)", plugins_.arch_plugin.c_str());
        return;
    }
    int64_t lo = 1;
    const int64_t per_seq = std::max<int64_t>(1 + std::max(cfg_.n_spec, 0), drafter_.block);
    const int64_t rows_min = cfg_.max_seqs * per_seq;
    while (lo < rows_min) lo <<= 1;
    lo = std::max<int64_t>(lo, 256);
    arena_span_rows_ = 0;
    const int64_t span_rows = cfg_.prefill_span > 1 ? prefill_shared_tok(cfg_) : 0;
    const int64_t ladder_cap = span_rows > 0 ? std::min(span_rows, cfg_.max_tok) : cfg_.max_tok;
    std::vector<int64_t> want;
    for (int64_t R = lo; R < ladder_cap; R *= 4) want.push_back(R);
    if (span_rows >= lo && span_rows < cfg_.max_tok &&
        std::find(want.begin(), want.end(), span_rows) == want.end()) {
        want.push_back(span_rows);
        std::sort(want.begin(), want.end());
    }

    /* One sizing declare per (level, rank), all in parallel: they select and initialise nothing,
     * so they share no state. */
    const size_t nl = want.size(), nr = ranks_.size();
    std::vector<ArenaLevel>  got(nl * nr);
    std::vector<std::string> why(nl * nr);
    std::vector<char>        ok(nl * nr, 0);
    {
        std::vector<std::thread> th;
        th.reserve(nl * nr);
        for (size_t l = 0; l < nl; ++l)
            for (size_t i = 0; i < nr; ++i)
                th.emplace_back([this, &want, &got, &why, &ok, l, i, nr] {
                    EngineScope es(owner_, cfg_.served_model_name.c_str());
                    rad_deterministic_set(cfg_.deterministic ? 1 : 0);
                    Rank& r = *ranks_[i];
                    LogRank lr(r.index);
                    const size_t k = l * nr + i;
                    if (rad_dev_set(r.device) < 0) {
                        why[k] = fmt("could not bind device %d", r.device);
                        return;
                    }
                    RadBuildCtx bc = build_ctx(r.index, want[l]);
                    bc.shape_probe = 1;
                    Program probe;
                    LoraDeclare ld;
                    ld.cfg = &cfg_.lora;
                    ld.targets = lora_targets_;
                    const int st = rad_tools_declare(plugins_, meta_, bc, &probe,
                                                     [this, &r](RadBuilder* bb, int64_t lw) {
                                                         return declare_sampler(r.index, bb, lw,
                                                                                true);
                                                     },
                                                     &r.program, sources(), true,
                                                     cfg_.lora.enabled() ? &ld : nullptr,
                                                     &expert_profile_);
                    if (st < 0) why[k] = fmt("the sizing declare failed: %s", rad_strerror(st));
                    else if (plan_level(r.program, probe, want[l], &got[k], &why[k]) >= 0)
                        ok[k] = 1;
                });
        for (auto& t : th) t.join();
    }

    std::string said;
    for (size_t l = 0; l < nl; ++l) {
        const int64_t R = want[l];
        size_t bad = nr;
        for (size_t i = 0; i < nr && bad == nr; ++i) if (!ok[l * nr + i]) bad = i;
        if (bad < nr) {
            RAD_WARN("activation arena: no level for %lld-token steps on rank %d -- %s",
                     (long long)R, ranks_[bad]->index, why[l * nr + bad].c_str());
            continue;
        }
        for (size_t i = 0; i < nr; ++i)
            ranks_[i]->arena_levels.push_back(std::move(got[l * nr + i]));
        if (R == span_rows) arena_span_rows_ = R;
        said += fmt("%s%lld tokens use %s", said.empty() ? "" : ", ", (long long)R,
                    humanb(ranks_[0]->arena_levels.back().end).c_str());
    }
    if (!said.empty())
        RAD_INFO("activation arena: %s of %s (the fixed region is %s); the rest is lent to the "
                 "expert slab while the steps are that small", said.c_str(),
                 humanb(ranks_[0]->program.arena_bytes).c_str(),
                 humanb(ranks_[0]->program.arena_fixed_bytes).c_str());
}

/* ================================================================== 5. plan */

/* R-SWA: a RAD_KV_RING group names its ring's W in the declaration (`window`). Tell the manager
 * before it plans, so the group is planned for per-sequence windows: sized for the whole context
 * plus one ring a sequence (the ring in the fixed costs), never capped at the declare-time
 * window, never snapshotted. Every plan (each sizing probe and the real manager) goes through
 * here, so they all plan the same bytes. */
int declare_ring_windows(KVManager& kv, const Program& prog) {
    for (size_t g = 1; g < prog.kv_groups.size(); ++g) {
        const RadKVGroupDecl& d = prog.kv_groups[g].decl;
        if (d.kind != RAD_KV_RING) continue;
        RAD_TRY(kv.declare_runtime_window((int32_t)g, d.window));
    }
    return RAD_OK;
}

int Engine::plan() {
    /* The budget is resolved once, for every rank, before any rank allocates. vram_budget_resolve
     * folds the smallest capacity with the largest program so one split fits every card, and
     * writes it into Config; per-rank resolution would let rank 1 measure a card rank 0 already
     * filled.
     *
     * All inputs exist by now: declare() has run (buffer plan, KV groups), and every kernel init
     * has run, so code objects are resident and free VRAM is the steady-state reading. */
    {
        std::vector<VramFacts> facts;
        facts.reserve(ranks_.size());
        late_step_bytes_ = late_lazy_bytes_ = late_step_host_bytes_ = 0;
        /* The lookup tables' sizes: per rank where sharded (the embedding; the towers are read
         * from `wfs`), once where not (the n-gram table, read by every rank from one mapping). */
        std::vector<int64_t> emb_bytes;
        std::vector<WeightFootprint> wfs;
        int64_t ngram_bytes = 0, kv_floor = 0;
        /* One checkpoint slot (every rank's shard) and the ranks' host activation arenas: pinned
         * after the tables are placed, outside every pool. */
        int64_t ck_slot = 0, host_arenas = 0;
        bool ngram_device = false, ngram_host = false;
        const int64_t ctx = cfg_.max_ctx ? cfg_.max_ctx : meta_.n_ctx_train;
        for (auto& r : ranks_) {
            RAD_TRY(rad_dev_set(r->device));
            VramFacts f{};
            /* One hardware queue's VRAM, measured as the difference between creating the first and
             * the second queue (the runtime's one-time setup lands on the first, and is charged to
             * `already held`). The compute stream, the mover's and a second lane are created after
             * this reading, and the driver backs each with VRAM beyond its ring. */
            {
                RadStream q[2] = { nullptr, nullptr };
                RadDeviceProps a{}, b{};
                if (rad_stream_create(&q[0], 0) >= 0 && rad_dev_props(r->device, &a) >= 0 &&
                    rad_stream_create(&q[1], 0) >= 0 && rad_dev_props(r->device, &b) >= 0)
                    f.queue_bytes = std::max<int64_t>(a.vram_free - b.vram_free, 0);
                for (RadStream s : q) if (s) rad_stream_destroy(s);
            }
            f.n_queues = 2 + (r->program.scratch_regions > 1 ? 1 : 0);
            f.queue_scratch = 0;   /* set below, once props are read */
            /* The weights' cost, split into the fixed floor and the elastic plane
             * (weight_footprint in core/place/planner.h). Per rank, so already this card's share
             * under TP. */
            WeightFootprint wf;
            weight_footprint(r->program, &wf, TablePlacement::Vram, TablePlacement::Disk,
                             device_is_host(), file_ != nullptr);
            /* The expert prefetch's stream, ring and buffers, when it can run: experts in a pinned
             * pool, one rank, not --deterministic, and a spare DMA engine (asked before the free
             * reading below, so its queue is already counted there). */
            if (wf.routed && wf.expert_unit_max > 0 && !cfg_.deterministic && cfg_.tp == 1 &&
                (cfg_.placement == "auto" || cfg_.placement == "expert_tiered") && rad_xp_supported(r->device)) {
                /* Routed layers counted as Ctx::bind_routing does, including a head past the trunk. */
                int64_t nl = r->program.meta.n_layers;
                for (const WeightInfo& w : r->program.weights)
                    if (w.decl.group.expert >= 0) nl = std::max(nl, (int64_t)w.decl.group.layer + 1);
                f.n_queues += 1;
                f.prefetch = xp_device_bytes(wf.expert_unit_max, nl);
            }
            RadDeviceProps props{};
            rad_dev_props(r->device, &props);
            f.queue_scratch = rad_dev_resident_scratch_bytes(&props);
            f.capacity = props.vram_bytes;
            f.free     = props.vram_free;
            /* Unified memory: pinned host pools share the same RAM ledger as device allocations. */
            f.unified     = props.unified != 0;
            const bool need_kv_host = !cfg_.prefix_cache_save.empty() || cfg_.handoff_pool_mib > 0;
            const int64_t kv_host_mib = need_kv_host ? cfg_.prefix_cache_mib : 0;
            f.host_pinned = f.unified ? (cfg_.host_pool_mib + kv_host_mib) * ((int64_t)1 << 20) : 0;
            /* On integrated graphics an eighth of host memory stays the host's, on top of the free
             * figure's own bound (core/device/hip.cpp), so the OS is not driven to reclaim and
             * kill. */
            if (dev_integrated(r->device)) {
                const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
                if (pages > 0 && page > 0) f.host_reserve = (int64_t)pages * page / 8;
            }
            arena_plan_bytes(r->program, nullptr, &f.arena);
            f.statics = wf.statics;
            f.experts = wf.experts;
            f.expert_spare = wf.expert_spare;
            /* This rank's routed experts under --expert-split, and the least a routed-expert
             * kernel accepts (2, or the model's top_k: the grouped MXFP4 GEMM refuses top_k >
             * n_expert). The per-card report names the smaller card's count and suggests the most
             * it could hold; both stay 0 for an even split, whose division is the block's. */
            if (wf.routed && meta_.n_expert > 0) {
                int64_t ne = 0, ne_base = 0;
                bool given = false;
                const bool ok = rad_expert_split(
                    meta_.n_expert, cfg_.tp, r->index, 2,
                    cfg_.expert_split.empty() ? nullptr : cfg_.expert_split.c_str(),
                    &ne, &ne_base, &given);
                /* A configured list's count, not an even split's: the even division is the
                 * block's own, and the core would be guessing at it. */
                if (ok && given) f.expert_count = ne;
                f.expert_least = std::max<int64_t>(2, meta_.n_expert_used);
            }
            wfs.push_back(wf);
            /* The cache lends where units move and the pool can return blocks in place. */
            f.lends = VMem::supported() && !cfg_.deterministic &&
                      (cfg_.placement == "auto" || cfg_.placement == "expert_tiered");
            emb_bytes.push_back(wf.embedding);
            ngram_bytes = std::max(ngram_bytes, wf.ngram);
            ngram_device = ngram_device || wf.ngram_device;
            ngram_host = ngram_host || wf.ngram_host;
            /* The staging region is sized only where the arena lends its top: without smaller
             * levels nothing returns it to the slab at decode, and a deterministic plan moves
             * nothing. */
            if (!r->arena_levels.empty() && !cfg_.deterministic) f.expert_layer_max = wf.expert_layer_max;
            /* A throwaway manager: plan_groups is configure()'s pure-arithmetic half and touches no
             * memory, and the real pool does not exist yet. */
            KVManager probe;
            host_arenas += arena_host_bytes(r->program);
            probe.set_drafter_window_snapshot(drafter_window_snap(r->program));
            if (declare_ring_windows(probe, r->program) == RAD_OK &&
                probe.plan_groups(r->program.kv_groups, cfg_) == RAD_OK) {
                ck_slot += probe.checkpoint_bytes();
                /* The budget must see the streamed plan before it sizes the pool: a streamed group's
                 * ceiling is max(ring, one layer of its context), not its whole cache
                 * (docs/KV-STREAMING.md §4.1). */
                RAD_TRY(kvstream_cap_probe(probe, cfg_, r->program, ctx));
                /* No prefix-cache entry holding a streamed group can be demoted (its mirror is its only
                 * cold copy), so the host tier would be pinned and never used: turned off before
                 * the tables and the checkpoint store are sized. */
                if (const int64_t off = kvstream_prefix_host_off(cfg_)) {
                    RAD_INFO("a streamed KV group has no host cache: --prefix-cache-mib %lld is off, "
                             "since no entry holding the group could be demoted",
                             (long long)off);
                }
                f.kv_ceiling = probe.ceiling(ctx);
                f.kv_fixed   = probe.fixed_bytes();
                /* One --max-model-len sequence's pool, as the inverse of the real plan: its
                 * recurrent and conv slots stay allocated with one request active, which a
                 * separate one-sequence plan would leave out. */
                const int64_t MiB = 1ll << 20;
                /* A generator's one request holds every branch at once, each up to the whole
                 * length (guided speech holds two pieces for the whole piece, so nothing in flight
                 * waits for KV). Cap at max_seqs * ctx (what f.kv_ceiling covers) so max-num-seqs 1
                 * does not ask pool_mib_for_tokens for 2 * ctx inside a 1 * ctx ceiling and drop
                 * kv_one to 0. */
                int64_t one =
                    r->program.is_audio_generator() ? ctx * (r->program.audio_gen.branches == 1 ? 1 : 2)
                    : r->program.is_generator()     ? ctx * 2
                                                    : ctx;
                const int64_t cap_tok = (int64_t)cfg_.max_seqs * ctx;
                if (cap_tok > 0 && one > cap_tok) one = cap_tok;
                const int64_t cap_mib =
                    f.kv_ceiling > 0 ? (f.kv_ceiling + MiB - 1) / MiB : (f.capacity / MiB);
                const int64_t floor_tok = one > 0 ? one : std::max<int64_t>(cfg_.max_tok, 1);
                int64_t need = probe.pool_mib_for_tokens(floor_tok, cap_mib);
                if (need < 0 && floor_tok > 1) need = probe.pool_mib_for_tokens(1, cap_mib);
                if (need >= 0) f.kv_one = need * MiB;
                /* Even if pool_mib_for_tokens fails, vram_kv must still cover fixed per-sequence
                 * recurrent/conv state so configure_kv() never fails on fixed costs in fleet mode. */
                const int64_t fixed_up = ((f.kv_fixed + MiB - 1) / MiB) * MiB;
                if (f.kv_one < fixed_up) f.kv_one = fixed_up;
                kv_floor = std::max(kv_floor, f.kv_one);
            }
            /* The step batch's device staging, reserved by the scheduler after this split: block
             * tables for max_seqs sequences at max_ctx, media staging for max_tok encoder rows.
             * State-index widths come from the probe, as the scheduler takes them from the
             * configured manager. */
            KVGeom kg = KVGeom::of(r->program.kv_groups);
            for (size_t i = 0; i < kg.g.size(); ++i) {
                const int64_t w = probe.state_index_width((int32_t)i);
                if (w > 0) kg.g[i].sidx_width = w;
            }
            f.staging = r->program.is_generator()       ? gen::Driver::device_bytes(r->program)
                      : r->program.is_audio_generator() ? gen::AudioDriver::device_bytes(r->program)
                      : r->program.is_video_generator() ? gen::VideoDriver::device_bytes(r->program)
                      : r->program.is_image_filter() ? gen::FilterDriver::device_bytes(r->program)
                      : r->program.is_shape_generator() ? gen::ShapeDriver::device_bytes(r->program)
                      : r->program.is_restoration()    ? gen::RestorationDriver::device_bytes(r->program, rad_tools_encode_geom(plugins_))
                                                        : BatchBuilder::device_bytes(r->program, cfg_, kg);
            if (f.staging < 0) return RAD_E_INVAL;
            late_step_bytes_ = std::max(late_step_bytes_, f.staging);
            /* The step batch's pinned host staging: one ring for every rank (BatchBuilder::init),
             * so the largest, not a sum. The generators run their own drivers, not the step batch. */
            const bool step_batch = !(r->program.is_generator() || r->program.is_audio_generator() ||
                                      r->program.is_video_generator() || r->program.is_image_filter() ||
                                      r->program.is_shape_generator() || r->program.is_restoration());
            if (step_batch) {
                const int64_t hb = BatchBuilder::host_bytes(r->program, cfg_, kg);
                if (hb < 0) return RAD_E_INVAL;
                late_step_host_bytes_ = std::max(late_step_host_bytes_, hb);
            }
            int64_t lazy = r->program.scratch_regions > 1 ? f.queue_bytes : 0;
            /* The KV tiers' copy staging, built by TierExec::device_init on the first copy out.
             * The cached groups are settled later, so every paged group is counted (an upper
             * bound), each with the blocks an entry at the lcm of their block sizes holds
             * (PrefixCache::entry_groups). */
            if (cfg_.prefix_cache_mib > 0) {
                int64_t entry = 0, bs = 0;
                int ng = 0;
                for (size_t g = 0; g < r->program.kv_groups.size(); ++g) {
                    const KVGroupPlan* p = probe.plan((int32_t)g);
                    if (!p || !p->paged() || p->bytes_per_block <= 0 || p->block_size <= 0) continue;
                    bs = bs > 0 ? std::lcm<int64_t>(bs, p->block_size) : p->block_size;
                }
                for (size_t g = 0; g < r->program.kv_groups.size() && bs > 0; ++g) {
                    const KVGroupPlan* p = probe.plan((int32_t)g);
                    if (!p || !p->paged() || p->bytes_per_block <= 0 || p->block_size <= 0) continue;
                    entry += p->bytes_per_block * (bs / p->block_size);
                    ng += (int)(bs / p->block_size);
                }
                const int64_t tier = TierExec::device_bytes(
                    entry, ng, TierExec::sizes(entry, ctx, bs, cfg_.handoff_pool_mib > 0));
                f.staging += tier;
                if (!cfg_.prefill_model.empty() && cfg_.handoff_p2p_mib > 0) {
                    f.staging += cfg_.handoff_p2p_mib << 20;
                    if (cfg_.handoff_p2p_mib >= 16 && probe.checkpoint_bytes() > 0) {
                        const int64_t sb = probe.checkpoint_bytes();
                        const int64_t nsnap = std::min<int64_t>(4, std::max<int64_t>(2, (128LL << 20) / sb));
                        f.staging += nsnap * sb;
                    }
                }
            }
            late_lazy_bytes_ = std::max(late_lazy_bytes_, lazy);
            facts.push_back(f);
        }
        /* The pinned host pool is the experts' other home, less the file tier's staging, which
         * Planner::plan takes first. A host-placed embedding has its own room
         * (Config::embedding_host_mib). With --weights-disk-tier on, routed experts past VRAM and
         * the host pool stream from the container a layer at a time, so VRAM needs at most the
         * file stager's two layer buffers (file_stage_vram), not every spilling expert. */
        for (size_t i = 0; i < facts.size(); ++i) {
            int64_t room = cfg_.host_pool_mib * ((int64_t)1 << 20);
            if (cfg_.weights_disk_tier)
                room -= file_stage_reserve(wfs[i].layer_unit_max, wfs[i].routed);
            const int64_t eff_room = std::max<int64_t>(room, 0);
            facts[i].expert_floor = cfg_.weights_disk_tier
                                        ? expert_vram_floor_disk(wfs[i], eff_room)
                                        : expert_vram_floor(wfs[i], eff_room);
        }
        /* Capped well below overflow, so the sums it joins stay defined: a store that large is
         * refused by name in configure_kv. Under --checkpoint-slots auto the store is sized in
         * configure_kv from the memory the tables leave, and the tables leave room for the fewest
         * slots auto resolves to. */
        const int64_t ck_n =
            cfg_.checkpoint_slots < 0 ? kCheckpointSlotsFloor : cfg_.checkpoint_slots;
        const int64_t ck_cap = INT64_MAX / 8;
        const int64_t ck_store =
            !cfg_.prefix_cache || ck_slot <= 0 || ck_n == 0 ? 0
            : ck_n > ck_cap / ck_slot ? ck_cap : ck_slot * ck_n;
        /* A prefill end's handoff pool is pinned in configure_kv too: its blocks, and a snapshot
         * for each parcel it may have out (docs/DISAGG.md). */
        const int64_t handoff_host =
            cfg_.handoff_pool_mib > 0 && cfg_.prefix_cache && cfg_.prefix_cache_mib > 0
                ? (cfg_.handoff_pool_mib << 20) +
                      ParcelPool::parcels_for(cfg_.max_seqs) * std::min(ck_slot, ck_cap / 4096)
                : 0;
        /* The direction table was allocated in declare(); it is not part of the program, and
         * claiming its bytes back keeps a deployment that offers a vector planning against the
         * same card as one that does not (VramFacts::held_out). */
        const int64_t cvec_bytes = control_vector_device_bytes(cvec_);
        for (VramFacts& f : facts) f.held_out = cvec_bytes;
        VramGrant grant;
        /* In a fleet of several models the fleet grants this engine its part of each card
         * (fleet/broker.h); everything after splits the grant as it would the card. The free
         * reading is taken again after the grant, since making room changed it. */
        if (broker_) {
            /* The tables in host memory and what startup pins beside them are settled before the
             * ask, which leaves those tables out: a load counts on this room while it waits for its
             * VRAM, perhaps for minutes, and a table moved to the card after the grant would come
             * out of the cache's floor. An embedding left to its default goes to the card when the
             * host cannot hold it; a placement asked for is refused. */
            const int64_t late = cfg_.prefix_cache_mib * ((int64_t)1 << 20) + ck_store + host_arenas +
                                 late_step_host_bytes_ +
                                 handoff_host;
            const TablePlacement emb_first = cfg_.embedding_placement;
            auto pin_for = [&](bool emb) {
                const TablePlacement at = emb ? TablePlacement::Ram : TablePlacement::Vram;
                int64_t pin = late;
                int64_t tower_pin = 0;
                for (size_t i = 0; i < wfs.size(); ++i) {
                    if (emb) pin += emb_bytes[i];
                    if (cfg_.tower_placement == TablePlacement::Ram)
                        tower_pin = std::max(tower_pin, tower_pin_bytes(wfs[i], at));
                }
                return pin + tower_pin;
            };
            const bool emb_wanted = emb_first == TablePlacement::Ram;
            if (!broker_->host_room(pin_for(emb_wanted))) {
                if (emb_wanted && !cfg_.embedding_placement_given && broker_->host_room(pin_for(false))) {
                    cfg_.embedding_placement = TablePlacement::Vram;
                    emb_on_card_why_ = "the host cannot pin it beside what the fleet holds";
                } else if (emb_wanted || cfg_.tower_placement == TablePlacement::Ram) {
                    /* The fleet's line before this one gives the figures its check saw. */
                    RAD_ERR("model %s: the tables placed in host memory cannot be pinned beside what "
                            "the fleet holds", cfg_.served_model_name.c_str());
                    return RAD_E_NOMEM;
                }
            }
            VramAsk ask;
            ask.cards = rank_devices();
            /* The tables that will sit in host memory (resolve_table_placement, after the grant)
             * are no part of what the card must hold. Asked for, a model whose encoder towers are
             * pinned could not load beside anything, its claim being larger than the card. */
            std::vector<VramFacts> on_card = facts;
            const bool emb_ram = cfg_.embedding_placement == TablePlacement::Ram;
            const TablePlacement emb_at = emb_ram ? TablePlacement::Ram : TablePlacement::Vram;
            for (size_t i = 0; i < on_card.size(); ++i) {
                if (emb_ram) on_card[i].statics -= emb_bytes[i];
                /* A disk tower is held nowhere at load, so it is no part of the card's claim
                 * either; the fleet's host-room check leaves its read out, as transient. */
                if (cfg_.tower_placement == TablePlacement::Ram ||
                    cfg_.tower_placement == TablePlacement::Disk)
                    on_card[i].statics -= tower_pin_bytes(wfs[i], emb_at);
            }
            /* Placement-floor ask: for dense models under auto/layer_offload the grant must not
             * charge static weights that placement moves to the host pool after the grant. Probe
             * each rank with the resolved table placements and host pool totals the resolver will
             * give it; the floor is the least whole-MiB weights budget whose plan fits (resident
             * layer bytes plus staging ring and slab overhead within the host room). Routed models
             * keep their existing expert floor/kv-one terms, and n-gram tables are left to the
             * resolver before the real plan. */
            bool floor_eligible = cfg_.placement == "auto" || cfg_.placement == "layer_offload";
            if (floor_eligible && ngram_bytes == 0) {
                for (const WeightFootprint& wf : wfs)
                    if (wf.routed) floor_eligible = false;
            } else {
                floor_eligible = false;
            }
            std::vector<int64_t> floor_bytes;
            bool floor_ok = false;
            std::string floor_why;
            if (floor_eligible) {
                constexpr int64_t MiB = (int64_t)1 << 20;
                Config floor_cfg = cfg_;
                const TablePlacement tw_at = cfg_.tower_placement == TablePlacement::Ram
                                               ? TablePlacement::Ram
                                               : cfg_.tower_placement == TablePlacement::Disk
                                                     ? TablePlacement::Disk
                                                     : TablePlacement::Vram;
                int64_t emb_max = 0, tower_max = 0;
                int64_t tower_shared = wfs.empty() ? 0 : wfs[0].tower_shared;
                for (size_t i = 0; i < wfs.size(); ++i) {
                    emb_max      = std::max(emb_max, emb_bytes[i]);
                    tower_max    = std::max(tower_max, tower_pin_bytes(wfs[i], emb_at));
                    tower_shared = std::min(tower_shared, wfs[i].tower_shared);
                }
                floor_cfg.embedding_resolved = emb_at;
                floor_cfg.tower_resolved     = tw_at;
                floor_cfg.embedding_host_mib =
                    emb_at == TablePlacement::Ram ? align_up(emb_max, MiB) / MiB : 0;
                floor_cfg.tower_host_mib =
                    tw_at == TablePlacement::Ram ? align_up(tower_max, MiB) / MiB : 0;
                floor_cfg.tower_disk_mib =
                    tw_at == TablePlacement::Disk ? align_up(tower_max, MiB) / MiB : 0;
                floor_cfg.tower_shared_mib =
                    std::min(tower_shared / MiB, floor_cfg.tower_host_mib);
                floor_cfg.ngram_resolved = cfg_.ngram_resolved;
                floor_bytes.reserve(ranks_.size());
                floor_ok = true;
                for (size_t i = 0; i < ranks_.size(); ++i) {
                    PlannerInput pin{};
                    pin.program    = &ranks_[i]->program;
                    pin.config     = &floor_cfg;
                    pin.rank       = ranks_[i]->index;
                    pin.world_size = cfg_.tp;
                    pin.container  = file_ != nullptr;
                    pin.file_relayout = file_ != nullptr;
                    pin.host_backend = device_is_host();
                    pin.quiet      = true;
                    Planner fp(pin);
                    int64_t fl = 0;
                    std::string fw;
                    if (fp.placement_vram_floor(floor_cfg, &fl, &fw) < 0) {
                        floor_ok = false;
                        floor_why = fw;
                        break;
                    }
                    floor_bytes.push_back(fl);
                }
            }
            vram_budget_need(on_card, &ask.need, &ask.want);
            if (floor_ok && !floor_bytes.empty()) {
                int64_t statics_max = 0, floor_max = 0;
                for (const VramFacts& f : on_card) statics_max = std::max(statics_max, f.statics);
                for (int64_t fl : floor_bytes) floor_max = std::max(floor_max, fl);
                /* A floor at or above the static bytes (all_vram fits) leaves the ask unchanged;
                 * the clamp keeps whole-MiB ceilings from nudging models that did not spill. */
                floor_max = std::min(floor_max, statics_max);
                if (floor_max < statics_max) {
                    ask.need = ask.need - statics_max + floor_max;
                    RAD_INFO("model %s: fleet ask uses placement floor %s per card in place of "
                             "static weights %s (placement offloads the difference)",
                             cfg_.served_model_name.c_str(), humanb(floor_max).c_str(),
                             humanb(statics_max).c_str());
                }
            } else if (floor_eligible && !floor_ok) {
                RAD_WARN("model %s: placement floor probe failed (%s); fleet asks full static "
                         "weights", cfg_.served_model_name.c_str(),
                         floor_why.empty() ? "unknown" : floor_why.c_str());
            }
            for (const VramFacts& f : facts) {
                ask.kv_fixed = std::max(ask.kv_fixed, f.kv_fixed);
                ask.kv_ceiling = std::max(ask.kv_ceiling, f.kv_ceiling);
                ask.kv_one = std::max(ask.kv_one, f.kv_one);
                ask.experts = std::max(ask.experts, f.experts);
                ask.expert_floor = std::max(ask.expert_floor, f.expert_floor);
            }
            /* Any KV-less program -- a video or image generator in the joint layout, which is what
             * sets it today -- under an explicit --placement layer_offload has no weights that must
             * be resident: the planner streams the tail of the layers the grant does not hold
             * (assign_layer_offload). Its ask is not a hard floor -- spill_floor is the on-card
             * minimum that still has to fit (model-level weights + staging ring), and the fleet may
             * cap the claim to the card's usable VRAM (fleet.cpp). An LLM (kv_one > 0) or a model
             * with experts never sets it. */
            if (cfg_.placement == "layer_offload") {
                for (size_t i = 0; i < facts.size() && i < wfs.size() && i < on_card.size(); ++i) {
                    if (facts[i].kv_one > 0 || facts[i].kv_ceiling > 0 || facts[i].experts > 0)
                        continue;
                    int64_t rneed = 0, rwant = 0;
                    const std::vector<VramFacts> one = { on_card[i] };
                    vram_budget_need(one, &rneed, &rwant);
                    const int64_t wf_floor = std::min(wfs[i].spill_floor, on_card[i].statics);
                    const int64_t rspill = rneed - on_card[i].statics + wf_floor;
                    ask.spill_floor = std::max(ask.spill_floor, rspill);
                }
            }
            ask.max_tokens = (int64_t)cfg_.max_seqs * ctx;
            ask.extra_expert_room = cfg_.placement == "expert_tiered" &&
                                    !cfg_.card_headroom_mib.empty() && cfg_.gpu_memory_mib <= 0;
            std::string why;
            if (const int st = broker_->grant(ask, &grant, &why); st < 0) {
                RAD_ERR("model %s: the fleet has no room for it: %s", cfg_.served_model_name.c_str(),
                        why.c_str());
                return st;
            }
            /* All that was counted on still has to be there. */
            if (!broker_->host_pools_room()) {
                RAD_ERR("model %s: the host memory it counted on cannot be pinned beside what the "
                        "fleet holds", cfg_.served_model_name.c_str());
                return RAD_E_NOMEM;
            }
            cfg_.vram_claim = grant.common;
            for (size_t i = 0; i < facts.size(); ++i) {
                RadDeviceProps props{};
                if (rad_dev_props(ranks_[i]->device, &props) >= 0) facts[i].free = props.vram_free;
            }
            decide("vram claim", humanb(grant.common),
                   fmt("granted by the fleet: needs %s, could use %s", humanb(ask.need).c_str(),
                       humanb(ask.want).c_str()));
            /* Flex: the cache reserves address space for the most it may grow to and backs only
             * the claim's share now (docs/MULTIMODEL.md §6). Not for a cache that lends its idle
             * blocks to an expert slab, which already moves its own backing. */
            bool lends_any = false;
            for (const VramFacts& f : facts) lends_any = lends_any || (f.lends && f.experts > 0);
            const int64_t fmax = broker_->flex_kv_max_tokens();
            if (fmax != 0 && !lends_any && VMem::supported() && ask.max_tokens > 0 &&
                ask.kv_ceiling > ask.kv_fixed) {
                const int64_t t = fmax < 0 ? ask.max_tokens : std::min(fmax, ask.max_tokens);
                int64_t want_reserve = ask.kv_fixed +
                                       (int64_t)((double)(ask.kv_ceiling - ask.kv_fixed) * (double)t /
                                                 (double)ask.max_tokens) +
                                       ((int64_t)64 << 20);
                /* A card cannot back more KV than its own total VRAM; capping the virtual address
                 * reservation prevents hundreds-of-GiB VA reservations and bloated host block tables
                 * when max-num-seqs * max-model-len exceeds the card. */
                int64_t max_card_total = 0;
                for (const VramFacts& f : facts) max_card_total = std::max(max_card_total, f.capacity);
                if (max_card_total > 0 && want_reserve > max_card_total)
                    want_reserve = max_card_total;
                cfg_.kv_reserve = want_reserve;
                decide("kv flex", humanb(cfg_.kv_reserve),
                       fmt("the cache may grow to %lld tokens into memory no model holds",
                           (long long)t));
            }
        }
        RAD_TRY(resolve_table_placement(facts, emb_bytes, wfs, kv_floor, ngram_bytes,
                                        ngram_device, ngram_host,
                                        ck_store + host_arenas + handoff_host +
                                            late_step_host_bytes_));
        /* --draft-expert-placement host: the drafter's experts are pinned in the host pool before
         * the strategy runs, so they leave the elastic plane the card must hold and the pool must
         * have room for them on top of the trunk's spill. The pool grows here, before the split,
         * so a drafter fits beside a trunk that already fills the card. */
        if (cfg_.draft_expert_placement == "host") {
            const int64_t MiB = (int64_t)1 << 20;
            int64_t draft_max = 0;
            for (const WeightFootprint& wf : wfs) draft_max = std::max(draft_max, wf.draft_experts);
            if (draft_max == 0 && cfg_.draft_expert_placement_given) {
                RAD_ERR("--draft-expert-placement host: this model declares no draft head with "
                        "routed experts");
                return RAD_E_INVAL;
            }
            if (draft_max > 0) {
                /* The pool grows by the drafter's bytes, and each rank's floor is recomputed
                 * against that room with the drafter out of the plane the card places. */
                const int64_t add = align_up(draft_max, MiB) / MiB;
                cfg_.host_pool_mib += add;
                for (size_t i = 0; i < facts.size(); ++i) {
                    int64_t room = cfg_.host_pool_mib * MiB;
                    if (cfg_.weights_disk_tier)
                        room -= file_stage_reserve(wfs[i].layer_unit_max, wfs[i].routed);
                    const int64_t eff_room =
                        std::max<int64_t>(room - align_up(wfs[i].draft_experts, MiB), 0);
                    facts[i].expert_floor =
                        cfg_.weights_disk_tier
                            ? expert_vram_floor_draft_hosted_disk(wfs[i], eff_room)
                            : expert_vram_floor_draft_hosted(wfs[i], eff_room);
                    facts[i].experts = std::max<int64_t>(wfs[i].experts - wfs[i].draft_experts, 0);
                }
                RAD_INFO("placement: --draft-expert-placement host pins %s of drafter experts a "
                         "rank in the host pool; --host-pool-mib grows by %lld to hold them, and "
                         "the card places only the trunk's experts",
                         humanb(draft_max).c_str(), (long long)add);
            }
        }
        /* The n-gram table was counted off the card; on it, every rank holds the whole table. */
        if (cfg_.ngram_resolved == TablePlacement::Vram)
            for (VramFacts& f : facts) f.statics += ngram_bytes;
        if (cfg_.embedding_resolved == TablePlacement::Ram)
            for (size_t i = 0; i < facts.size(); ++i) facts[i].statics -= emb_bytes[i];
        if (cfg_.tower_resolved == TablePlacement::Ram ||
            cfg_.tower_resolved == TablePlacement::Disk)
            for (size_t i = 0; i < facts.size(); ++i)
                facts[i].statics -= tower_pin_bytes(wfs[i], cfg_.embedding_resolved);
        VramBudget vb;
        RAD_TRY(vram_budget_resolve(cfg_, facts, &vb));
        xflex_claimed_ = vb.experts;
        if (!vb.report.empty()) RAD_INFO("%s", vb.report.c_str());
        decide("vram split",
               fmt("weights %s (experts %s of it), KV cache %s, a card", humanb(vb.weights).c_str(),
                   humanb(vb.experts).c_str(), humanb(vb.kv).c_str()),
               vb.report);
        /* The staging region the budget took from the experts, placed above every planned buffer:
         * the arena top that smaller levels lend. */
        if (vb.stage > 0)
            for (auto& r : ranks_) {
                int64_t dev = 0;
                arena_plan_bytes(r->program, &dev, nullptr);
                r->program.arena_stage_off   = align_up(dev, RAD_ALIGN_UNIT);
                r->program.arena_stage_bytes = vb.stage;
                r->program.arena_bytes       = r->program.arena_stage_off + vb.stage;
            }

        /* ---- uneven worlds: each rank's own pools for the common token count ------------------
         *
         * The split above is the dearest rank's, applied to every card, and one block table serves
         * every rank (configure_kv caps each at the smallest paged token count). A rank whose cache
         * costs less per token (an attention-zero rank) would page only part of the common KV pool
         * while its extra experts sit in host memory. Such a rank gets a KV pool that pages exactly
         * the common token count, and the difference goes to its weights pool, up to all of its
         * weights resident. The token count, carve, loan and dearer ranks' pools are unchanged.
         *
         * Only expert_tiered re-splits: under `auto` a grown rank could pick all_vram while its
         * peers spill, and one strategy per world keeps the movers alike. A cache that does not
         * lend (--deterministic, or no virtual memory management) is still re-split, since its
         * unpaged bytes would otherwise be wasted. When all ranks cost the same, rank_cfg_ equals
         * cfg_. A qualifying rank that is not re-split is logged once with the reason. */
        rank_cfg_.assign(ranks_.size(), cfg_);
        kv_planned_tokens_ = 0;
        /* kMiB is shared in core/rad_internal.h. */
        /* Each card sized by its own memory (core/mem/vram_budget.cpp): on cards of different
         * capacity under an uneven --expert-split, the larger card's surplus is already in its own
         * weights pool, so it keeps more experts resident. The cache stays common. This subsume the
         * arena and named-headroom re-splits below (per_card used each card's own arena and
         * headroom), so those are skipped; the cheaper-rank KV re-split still layers on top, since
         * it only shrinks this rank's cache and frees more for its weights. */
        const bool per_card = !vb.per_card.empty();
        if (per_card) {
            for (size_t i = 0; i < ranks_.size() && i < vb.per_card.size(); ++i) {
                const RankBudget& rb = vb.per_card[i];
                rank_cfg_[i].vram_weights_mib = rb.weights_mib;
                rank_cfg_[i].vram_kv_mib      = rb.kv_mib;
                RAD_INFO("vram: card %d sized by its own memory: weights %lld MiB (the common split "
                         "gave %lld), kv %lld MiB (common); %s of its experts resident%s",
                         ranks_[i]->device, (long long)rb.weights_mib,
                         (long long)cfg_.vram_weights_mib, (long long)rb.kv_mib,
                         humanb(rb.experts).c_str(),
                         rb.expert_off > 0
                             ? fmt(", %s off the card", humanb(rb.expert_off).c_str()).c_str()
                             : ", all of them");
            }
        }
        int64_t kv_max = 0;
        for (const VramFacts& f : facts) kv_max = std::max(kv_max, f.kv_ceiling);
        std::vector<size_t> cheaper;
        for (size_t i = 0; i < facts.size() && i < ranks_.size(); ++i)
            if (facts[i].kv_ceiling < kv_max) cheaper.push_back(i);
        /* Why no cheaper rank is re-split, where the reason holds for the whole world. */
        std::string kept;
        std::vector<std::unique_ptr<KVManager>> probes(ranks_.size());
        int64_t T = -1;
        if (cheaper.empty()) {
            /* Every rank's cache costs the same per token: there is nothing to re-split. */
        } else if (cfg_.placement != "expert_tiered") {
            kept = fmt("--placement %s keeps one split for every card; only expert_tiered re-splits",
                       cfg_.placement.c_str());
        } else {
            /* The token count configure_kv will settle on: the least paged token count over ranks in
             * the common pool, from the same plan and bytes (nothing reserves from a KV pool before
             * its carve). */
            for (size_t i = 0; i < ranks_.size(); ++i) {
                probes[i] = std::make_unique<KVManager>();
                probes[i]->set_drafter_window_snapshot(drafter_window_snap(ranks_[i]->program));
                if (declare_ring_windows(*probes[i], ranks_[i]->program) != RAD_OK ||
                    probes[i]->plan_groups(ranks_[i]->program.kv_groups, cfg_) != RAD_OK) {
                    kept = fmt("rank %d's KV groups did not plan", ranks_[i]->index);
                    break;
                }
                const int64_t t = probes[i]->paged_tokens(cfg_.vram_kv_mib * kMiB);
                if (t == KVManager::kUnboundedTokens) continue;
                if (T < 0 || t < T) T = t;
            }
            if (kept.empty() && T <= 0)
                kept = "no rank's cache pages a bounded token count in the common pool";
        }
        for (size_t i : cheaper) {
            const std::string costs =
                fmt("kv: rank %d's cache costs %s at the worst case where its dearest peer's costs "
                    "%s", ranks_[i]->index, humanb(facts[i].kv_ceiling).c_str(),
                    humanb(kv_max).c_str());
            if (!kept.empty()) {
                RAD_INFO("%s; its pools stay the common split: %s", costs.c_str(), kept.c_str());
                continue;
            }
            /* Exact, no margin: paged_split is monotone in the budget, so the least whole MiB that
             * pages T here pages at least T in configure_kv (same plan, same arithmetic). The
             * pool's alignment is already among the plan's fixed costs. */
            const int64_t need = probes[i]->pool_mib_for_tokens(T, cfg_.vram_kv_mib);
            if (need < 0) {
                RAD_INFO("%s; its pools stay the common split: it does not page the common %lld "
                         "tokens in the common %lld MiB", costs.c_str(), (long long)T,
                         (long long)cfg_.vram_kv_mib);
                continue;
            }
            const int64_t cap = facts[i].statics + expert_vram_floor(wfs[i], 0);
            const int64_t from_mib = rank_cfg_[i].vram_weights_mib;
            const RankSplit rs =
                vram_budget_rank_split(from_mib, cfg_.vram_kv_mib, need, cap);
            if (!rs.resplit) {
                RAD_INFO("%s; its pools stay the common split: it needs all %lld MiB of the common "
                         "pool to page the common %lld tokens", costs.c_str(),
                         (long long)cfg_.vram_kv_mib, (long long)T);
                continue;
            }
            rank_cfg_[i].vram_kv_mib      = rs.kv_mib;
            rank_cfg_[i].vram_weights_mib = rs.weights_mib;
            kv_planned_tokens_ = T;
            RAD_INFO("%s, so its KV pool pages the common %lld tokens in %lld MiB instead of %lld; "
                     "its weights pool grows %lld -> %lld MiB (every weight resident wants %s)%s",
                     costs.c_str(), (long long)T, (long long)rs.kv_mib, (long long)cfg_.vram_kv_mib,
                     (long long)from_mib, (long long)rs.weights_mib,
                     humanb(cap).c_str(),
                     rs.unusable_mib > 0
                         ? fmt(", and %lld MiB stay unclaimed", (long long)rs.unusable_mib).c_str()
                         : "");
        }
        /* A named card's larger reserve determines the common TP split. Other cards may spend
         * their additional room on experts without changing the KV coverage shared by all ranks. */
        if (!per_card && !cfg_.card_headroom_mib.empty() && cfg_.placement == "expert_tiered") {
            for (size_t i = 0; i < facts.size(); ++i) {
                const int64_t spare = broker_
                    ? (grant.expert_extra.empty() ? 0 : grant.expert_extra[i] / kMiB)
                    : vram_budget_rank_spare_mib(cfg_, facts, i);
                const int64_t cap = (facts[i].statics + expert_vram_floor(wfs[i], 0)) / kMiB;
                const int64_t add = std::min(spare,
                    std::max<int64_t>(cap - rank_cfg_[i].vram_weights_mib, 0));
                if (add <= 0) continue;
                rank_cfg_[i].vram_weights_mib += add;
                RAD_INFO("card %d uses %lld MiB of room above its own headroom for resident experts",
                         ranks_[i]->device, (long long)add);
            }
        }
        /* What each rank's host pool must hold: every weight resident, less its weights pool. */
        auto overflow_mib = [&]() {
            std::vector<int64_t> over(ranks_.size(), 0);
            for (size_t i = 0; i < ranks_.size(); ++i) {
                /* Copyless-resident model: every MOVABLE expert keeps a host copy for life,
                 * so the rank's host demand is the WHOLE expert plane. Statics stay resident
                 * in VRAM (not copied), and the host copy is IN ADDITION to the VRAM working
                 * set -- so unlike the classic overflow we must NOT subtract vram_weights
                 * here. Subtracting it caps `over` at (plane - vram) forever, which is why a
                 * larger --host-pool-mib never helped: the per-rank share is min(over, pool)
                 * and over was pinned below the plane. */
                const int64_t host_need = cfg_.copyless_residents
                                              ? wfs[i].experts
                                              : facts[i].statics + expert_vram_floor(wfs[i], 0);
                int64_t diff = std::max<int64_t>(0, host_need - (cfg_.copyless_residents ? 0 : rank_cfg_[i].vram_weights_mib * kMiB));
                if (diff > 0 && cfg_.weights_disk_tier)
                    diff += file_stage_reserve(wfs[i].layer_unit_max, wfs[i].routed);
                over[i] = (diff + kMiB - 1) / kMiB;
            }
            return over;
        };
        /* A rank whose activation arena is smaller than the dearest rank's (an attention-zero rank
         * plans no attention buffers) was charged the larger one by the common split. The
         * difference is program arithmetic, not a reading, and goes to its weights pool, up to all
         * of its weights resident: the same move as the KV re-split above. */
        for (size_t i = 0; i < facts.size() && !per_card && cfg_.placement == "expert_tiered"; ++i) {
            const int64_t saved = std::max<int64_t>(vb.arena - facts[i].arena, 0) / kMiB;
            const int64_t cap =
                (facts[i].statics + expert_vram_floor(wfs[i], 0) + kMiB - 1) / kMiB;
            const int64_t add = std::min(saved,
                std::max<int64_t>(cap - rank_cfg_[i].vram_weights_mib, 0));
            if (add <= 0) continue;
            RAD_INFO("arena: rank %d's activation arena is %s where the dearest rank's is %s, so "
                     "its weights pool grows %lld -> %lld MiB (every weight resident wants %lld "
                     "MiB)", ranks_[i]->index, humanb(facts[i].arena).c_str(),
                     humanb(vb.arena).c_str(), (long long)rank_cfg_[i].vram_weights_mib,
                     (long long)(rank_cfg_[i].vram_weights_mib + add), (long long)cap);
            rank_cfg_[i].vram_weights_mib += add;
        }
        /* ---- uneven worlds: each rank's own prefill staging ring ------------------------------
         *
         * Not reached by a world whose lending cache pays for the common ring (vram_budget.cpp).
         * The common split sized none (VramBudget::stage_per_rank): its floor was the dearest
         * rank's against an even share of the host pool, which the block below re-splits by
         * overflow. Here each rank sizes its ring against its own final weights pool. A rank with
         * every expert on the card needs none; one that leaves experts off pays for its ring with
         * expert residency, whose experts join its overflow, while the model's host pool has room
         * for them after every rank's overflow (the split below then gives each rank exactly its
         * own). The ring sits at the arena's top and is lent back to the slab at decode, as in an
         * even world. */
        std::vector<int64_t> rank_stage(ranks_.size(), 0);
        if (vb.stage_per_rank) {
            const std::vector<int64_t> over = overflow_mib();
            int64_t room = cfg_.host_pool_mib * (int64_t)ranks_.size();
            for (int64_t o : over) room -= o;
            std::string rows;
            for (size_t i = 0; i < ranks_.size(); ++i) {
                const int64_t r_on =
                    std::max<int64_t>(rank_cfg_[i].vram_weights_mib * kMiB - facts[i].statics, 0);
                const int64_t r_lend = facts[i].lends
                    ? std::max<int64_t>(0, rank_cfg_[i].vram_kv_mib * kMiB - facts[i].kv_one) : 0;
                const int64_t r_off = std::max<int64_t>(0, facts[i].experts - (r_on + r_lend));
                const bool r_heavy = facts[i].experts > 0 && r_off * 3 > facts[i].experts * 2 &&
                                     cfg_.max_tok <= 2048;
                const RankStage st = r_heavy
                    ? RankStage{ .stage = 0, .weights_mib = rank_cfg_[i].vram_weights_mib,
                                 .pool_mib = 0, .off_card = r_off, .no_room = false }
                    : vram_budget_rank_stage(
                          rank_cfg_[i].vram_weights_mib, facts[i].statics, facts[i].experts,
                          facts[i].expert_layer_max, std::max<int64_t>(room, 0));
                if (r_heavy && facts[i].expert_layer_max > 0) {
                    RAD_INFO("prefill ring: rank %d skipped (%s of %s experts off-card on "
                             "single-pass prefill; zero-copy streaming keeps the ring VRAM in "
                             "resident experts)",
                             ranks_[i]->index, humanb(r_off).c_str(),
                             humanb(facts[i].experts).c_str());
                } else if (st.stage > 0) {
                    RAD_INFO("prefill ring: rank %d leaves %s of its experts off the card, so its "
                             "ring is two buffers of %s, out of its experts: its weights pool "
                             "%lld -> %lld MiB, and its host pool holds %lld MiB more (%lld MiB of "
                             "the model's --host-pool-mib left after it)",
                             ranks_[i]->index, humanb(st.off_card).c_str(),
                             humanb(st.stage / 2).c_str(), (long long)rank_cfg_[i].vram_weights_mib,
                             (long long)st.weights_mib, (long long)st.pool_mib,
                             (long long)(room - st.pool_mib));
                    rank_cfg_[i].vram_weights_mib = st.weights_mib;
                    rank_stage[i] = st.stage;
                    room -= st.pool_mib;
                } else if (st.no_room) {
                    RAD_INFO("prefill ring: rank %d leaves %s of its experts off the card but gets "
                             "no ring: the host pool has %lld MiB left after every rank's overflow, "
                             "too little for the experts the ring would displace; a larger "
                             "--host-pool-mib makes room", ranks_[i]->index,
                             humanb(st.off_card).c_str(), (long long)std::max<int64_t>(room, 0));
                } else if (facts[i].expert_layer_max > 0) {
                    RAD_INFO("prefill ring: rank %d holds every expert on the card and needs none",
                             ranks_[i]->index);
                }
                rows += fmt("%srank %d %s", i ? ", " : "", ranks_[i]->index,
                            r_heavy ? "none (heavy spill)"
                            : st.stage > 0 ? humanb(st.stage).c_str()
                            : st.no_room ? "none (no host-pool room)" : "none (all resident)");
            }
            decide("prefill staging", rows,
                   "an uneven world: each rank's ring is sized against its own pools, out of its "
                   "own experts, which the host pool then holds");
        }
        /* Overflow-proportional host-pool re-split: when ranks hold unequal expert counts or
         * per-card VRAM, move host-pool room from ranks whose weights fit in VRAM to peers that
         * overflow. Any leftover budget inside --host-pool-mib funds spare donor pool slots so
         * initial-VRAM experts can demote while loans occupy VRAM without starving the pool. */
        if (ranks_.size() > 1 && cfg_.host_pool_mib > 0 && cfg_.placement == "expert_tiered") {
            const std::vector<int64_t> over = overflow_mib();
            const int64_t total_host = cfg_.host_pool_mib * (int64_t)ranks_.size();
            std::vector<int64_t> split;
            if (vram_budget_host_pool_split(over, total_host, &split)) {
                std::vector<int64_t> donor_cap(ranks_.size(), 0);
                for (size_t i = 0; i < ranks_.size(); ++i) {
                    if (over[i] <= 0) continue;
                    const int64_t stat_mib = (facts[i].statics + kMiB - 1) / kMiB;
                    donor_cap[i] = std::max<int64_t>(0, rank_cfg_[i].vram_weights_mib - stat_mib);
                }
                const int64_t spare_added =
                    vram_budget_host_pool_headroom(over, donor_cap, total_host, &split);
                std::string msg;
                for (size_t i = 0; i < ranks_.size(); ++i) {
                    rank_cfg_[i].host_pool_mib = split[i];
                    if (split[i] == 0 && over[i] == 0) rank_cfg_[i].weights_disk_tier = false;
                    msg += fmt("%srank %zu %lld MiB", i ? ", " : "", i, (long long)split[i]);
                }
                RAD_INFO("host pool: re-split by per-rank overflow (%s%s)", msg.c_str(),
                         spare_added > 0 ? fmt(", +%lld MiB donor headroom",
                                               (long long)spare_added).c_str()
                                         : "");
            }
        }
        /* Each rank's own ring, above every planned buffer, as the common one is placed above. */
        for (size_t i = 0; i < ranks_.size(); ++i) {
            if (rank_stage[i] <= 0) continue;
            auto& r = ranks_[i];
            int64_t dev = 0;
            arena_plan_bytes(r->program, &dev, nullptr);
            r->program.arena_stage_off   = align_up(dev, RAD_ALIGN_UNIT);
            r->program.arena_stage_bytes = rank_stage[i];
            r->program.arena_bytes       = r->program.arena_stage_off + rank_stage[i];
        }
    }

    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        auto& r = ranks_[ri];
        /* This rank's own split: cfg_ field for field unless the block above re-split it. */
        const Config& rc = rank_cfg_[ri];
        LogRank lr(r->index);
        /* This thread runs every rank's setup in turn, and rad_dev_alloc uses the current device,
         * so bind the rank's device before allocating anything for it. */
        RAD_TRY(rad_dev_set(r->device));
        RadDeviceProps props{};
        rad_dev_props(r->device, &props);

        /* Every pool is budgeted explicitly, with no profiling pass or utilisation fraction
         * (spec §6). Pools refuses by name and amount rather than shrinking anything. Pause active
         * GPU steps on this card around VMem allocation / dev_settle_maps so KFD never sends
         * REMOVE_QUEUE mid-kernel on a co-resident model. */
        int s = RAD_OK;
        {
            TpCardPause pause({ r->device });
            s = r->pools.configure(rc, props.vram_bytes, nullptr, nullptr, r->index);
        }
        RAD_INFO("pools:\n%s", r->pools.fit_report().c_str());
        if (s < 0) {
            report_pool_refusal(r->index, r->device, r->pools, rc);
            return s;
        }

        /* Under TP the placement unit is a weight shard, so each rank plans against its own
         * card's budget (spec §5.3), the split its pools were given. */
        PlannerInput in{};
        in.program    = &r->program;
        in.config     = &rc;
        in.rank       = r->index;
        in.world_size = cfg_.tp;
        if (file_ && file_->header().prof_count) {
            in.profile   = file_->profile();
            in.n_profile = (int64_t)file_->header().prof_count;
        }
        /* --expert-profile replaces the container's activation profile, which is prefill-heavy
         * while decode-hot experts differ (--expert-pin-top keeps them resident). Loaded once,
         * before the declare (expert_profile_load), so every rank ranks the same way. */
        if (!expert_profile_.empty()) {
            in.profile   = expert_profile_.data();
            in.n_profile = (int64_t)expert_profile_.size();
        }
        /* Both profiles number experts as the model does, and the planner keys a unit by its
         * group expert, the rank's own index: under expert parallelism rank r's expert e is the
         * model's base + e, or whatever the plugin's split made it. The container's directory
         * names each unit's expert (as for --expert-stats), so the entries are renumbered into
         * this rank's indices, and the experts it does not hold are dropped. */
        std::vector<RadFileProfile> local_profile;
        if (in.profile && in.n_profile > 0 && file_) {
            const int rc = profile_to_local(r->program, in.profile, in.n_profile, &local_profile);
            if (rc == RAD_OK) {
                in.profile   = local_profile.data();
                in.n_profile = (int64_t)local_profile.size();
            }
        }
        in.container = file_ != nullptr;
        in.file_relayout = file_ != nullptr;
        in.host_backend = device_is_host();
        Planner planner(in);
        s = planner.plan(&r->plan);
        if (cfg_.debug_placement || s < 0)
            fputs(r->plan.report(r->program).c_str(), stderr);
        if (s < 0) return s;
        /* The planner's slab must match the weights pool the mover fills. */
        RAD_TRY(plan_check_weights_pool(r->plan, r->pools.weights().bytes()));
        if (r->index == 0) {
            decide("--placement", strategy_name(r->plan.strategy),
                   r->plan.strategy_why.empty() ? std::string("as asked") : r->plan.strategy_why);
            /* A disk tower is in the container until an encode reads it: counted there, not as
             * host pool, though the plan files it under HostPinned for the site it is read at. */
            const int64_t host = r->plan.totals.bytes[(int)Tier::HostPinned] +
                                 r->plan.totals.bytes[(int)Tier::HostPageable] -
                                 r->plan.tower_disk_bytes;
            decide("weights by tier",
                   fmt("VRAM %s, host pool %s, container on disk %s, mapped %s (rank 0)",
                       humanb(r->plan.totals.bytes[(int)Tier::VRAM]).c_str(), humanb(host).c_str(),
                       humanb(r->plan.totals.bytes[(int)Tier::SSD] + r->plan.tower_disk_bytes).c_str(),
                       humanb(r->plan.totals.bytes[(int)Tier::Mapped]).c_str()),
                   r->plan.forced_host_used > 0
                       ? fmt("the host pool holds the %s the placement flags put there (the token "
                             "embedding, the encoder towers, the drafter's experts) beside the "
                             "weights placed in it",
                             humanb(r->plan.forced_host_used).c_str())
                       : std::string());
        }
        /* Every rank allocates its share of --host-pool-mib whole, so a re-split rank whose
         * weights all fit its grown pool still holds an empty host pool; log it. */
        if (rc.vram_kv_mib < cfg_.vram_kv_mib && rc.host_pool_mib > 0 &&
            r->plan.totals.bytes[(int)Tier::HostPinned] == 0)
            RAD_INFO("kv: rank %d's weights all fit its grown weights pool, so its pinned host pool "
                     "holds no weights; its %lld MiB stay allocated, as configured", r->index,
                     (long long)rc.host_pool_mib);
    }
    return RAD_OK;
}

/* ================================================================== 6b. KV pools */
/* The block manager owns all KV group memory (paged attention caches, GDN recurrent states, conv
 * windows), so one owner decides what a sequence holds and a freed state slot is never handed out
 * while still in use (spec §7.2).
 *
 * Runs after load, since it takes what the weight pool left, and before Ctx::init, which would
 * otherwise resolve every RAD_OPK_KV operand to null. */
/* --checkpoint-slots auto, resolved into cfg_.checkpoint_slots once a slot's size is known
 * (checkpoint_slots_auto in core/mem/prefix.h). The store is pinned for the life of the process,
 * so it takes at most an eighth of host memory, leaving the rest to the page cache a model's
 * mapped tables read through and to the host's other work. It is pinned before the host
 * activation arenas and the prefix cache's host tier, so their bytes count as still to come;
 * on a card the amdgpu pin cap bounds it too. */
int Engine::size_checkpoint_store(int64_t slot, const char* what, const std::string& stored) {
    if (slot <= 0 || !cfg_.prefix_cache) {
        cfg_.checkpoint_slots = 0;
        decide("--checkpoint-slots", "0",
               slot <= 0 ? "the model keeps no linear or sliding-window state to snapshot"
                         : "prefix caching is off (--no-prefix-cache)");
        return RAD_OK;
    }
    const int64_t ctx = cfg_.max_ctx ? cfg_.max_ctx : meta_.n_ctx_train;
    const int64_t interval = geo_.checkpoint_interval;
    const std::unique_ptr<CheckpointPolicy> pol =
        make_checkpoint_policy(cfg_.checkpoint_policy, interval);

    int64_t still = cfg_.prefix_cache_mib * ((int64_t)1 << 20) + late_step_host_bytes_;
    for (const auto& r : ranks_) still += arena_host_bytes(r->program);
    {
        /* KV-stream mirrors and a prefill end's handoff pool are pinned after this store; count
         * them now so choosing auto checkpoint slots cannot reserve away their headroom. */
        KVStreamHostUse stream_host;
        for (const auto& r : ranks_) kvstream_host_add(&stream_host, r->kv);
        still += stream_host.sum.host_bytes;
        if (cfg_.handoff_pool_mib > 0) still += (int64_t)cfg_.handoff_pool_mib << 20;
    }
    /* The fewest snapshots the store means to hold, in bytes: the count below which prefix reuse
     * is not worth the pinning. It is what the reserve below must not decide away, and it scales
     * with the model's own state -- any hybrid's linear layers, any KV encoding's mirror -- since
     * it is measured from this rank's slot and the host's own spare memory. */
    const int64_t floor_slots =
        std::min<int64_t>(checkpoint_slots_want(*pol, cfg_.max_seqs, ctx, interval),
                          kCheckpointSlotsFloor);
    const int64_t floor_bytes =
        slot > INT64_MAX / std::max<int64_t>(floor_slots, 1) ? INT64_MAX : floor_slots * slot;
    const int64_t asked = host_headroom_bytes();
    int64_t margin = asked;
    std::string limit, gave_way;
    /* What the host can pin with `marg` held free: spare memory (MemAvailable and every memory
     * cgroup), then the driver's own pin cap. Both are the host's own measurement, so a wider
     * mirror, a bigger pool or a larger slot never needs a second rule here. */
    auto room_with = [&](int64_t marg, std::string* why) {
        int64_t r = lockable_bytes(still, marg, why);
        if (!device_is_host()) {
            bool lifted = false;
            if (const int64_t cap = amdgpu_pin_cap(&lifted); cap > 0) {
                int64_t pinned = 0, mapped = 0;
                rad_dev_alloc_totals(RAD_MEM_HOST_PINNED, &pinned, nullptr);
                rad_dev_alloc_totals(RAD_MEM_HOST_MAPPED, &mapped, nullptr);
                const int64_t left = std::max<int64_t>(cap - pinned - mapped - still, 0);
                if (left < r) {
                    r = left;
                    *why = fmt("the amdgpu driver's pin cap of %s, of which this process holds %s "
                               "and still pins %s", humanb(cap).c_str(),
                               humanb(pinned + mapped).c_str(), humanb(still).c_str());
                }
            }
        }
        return r;
    };
    int64_t room = room_with(margin, &limit);
    if (const int64_t keep = host_reserve_for_floor(floor_bytes, room, margin); keep < margin) {
        /* The host has the bytes, but the reserve stood between them and a store that works.
         * Take back exactly the shortfall and say so; a host that cannot pin the floor even
         * then still gets the honest warning below. */
        const int64_t wider = room_with(keep, &limit);
        gave_way = fmt("; the host reserve gave back %s of its %s for the floor of %lld "
                       "snapshot(s), holding %s", humanb(margin - keep).c_str(),
                       humanb(asked).c_str(), (long long)floor_slots, humanb(keep).c_str());
        room = wider;
    }
    const int64_t total = meminfo_bytes("MemTotal");
    const int64_t share = total > 0 ? total / 8 : room;
    const CheckpointSlots c = checkpoint_slots_auto(*pol, cfg_.max_seqs, ctx, interval, slot,
                                                    share, room);
    cfg_.checkpoint_slots = c.slots;

    const std::string need =
        fmt("%lld a sequence for --max-num-seqs %lld: %s keeps %lld for a %lld-token session at "
            "a %lld-token interval, and one more for a running turn", (long long)c.per_seq,
            (long long)cfg_.max_seqs, pol->name(), (long long)(c.per_seq - 1), (long long)ctx,
            (long long)interval);
    std::string bound;
    if (c.bound == CheckpointSlots::Bound::Share)
        bound = fmt("; %lld wanted, held to an eighth of host memory (%s); --checkpoint-slots N "
                    "sets more", (long long)c.want, humanb(share).c_str());
    else if (c.bound == CheckpointSlots::Bound::Room)
        bound = fmt("; %lld wanted, held to what the host can pin: %s", (long long)c.want,
                    limit.c_str());
    decide("--checkpoint-slots", std::to_string(c.slots), need + bound + gave_way);
    if (c.slots == 0) {
        RAD_WARN("checkpoint slots: the host cannot pin one %s snapshot of %s: %s%s. Every prefix "
                 "hit on this model prefills from the start. Free host memory, or lower "
                 "--host-pool-mib, --prefix-cache-mib or --host-headroom-mib", what,
                 humanb(slot).c_str(), limit.c_str(), gave_way.c_str());
        return RAD_OK;
    }
    const std::string line =
        fmt("checkpoint slots: auto: %lld %s snapshot(s) of %s in pinned host memory (%s), none of "
            "it on the card%s; %s%s%s", (long long)c.slots, what, humanb(slot).c_str(),
            humanb(slot * c.slots).c_str(), stored.c_str(), need.c_str(), bound.c_str(),
            gave_way.c_str());
    if (c.slots < floor_slots || c.bound == CheckpointSlots::Bound::Room) RAD_WARN("%s", line.c_str());
    else RAD_INFO("%s", line.c_str());
    return RAD_OK;
}


/* ================================================================== start */
/* Engines of one process start side by side (docs/MULTIMODEL.md §8), but the first steps share
 * process-wide state: the plugin set's first load, kernel selection and instance init against the
 * shared registry, the fleet's grant. Those run one engine at a time; the weight load, the long
 * part, runs beside other engines'. */
static std::mutex g_bringup_mu;

void Engine::seal_base_weights() {
    /* Base weights remain reconstructible from their container when not merged in place.
     * In-place --lora-merge mutates weights directly and must not be sealed or container-refilled,
     * since live unpark promotion and sealed host copies assume immutable base weight bytes. */
    if (cfg_.lora.merge != LoraConfig::kMergeOff) return;
    for (auto& r : ranks_)
        if (char* base = static_cast<char*>(r->pools.weights().base())) {
            dev_page_seal(base);
            if (file_) dev_page_refilled(base);
        }
}

int Engine::start() {
    EngineScope es(owner_, cfg_.served_model_name.c_str());
    std::unique_lock<std::mutex> bringup(g_bringup_mu);
    bringup_lk_ = &bringup;
    struct Forget { std::unique_lock<std::mutex>*& p; ~Forget() { p = nullptr; } } forget{ bringup_lk_ };
    startup_begin_ns_ = rad_mono_ns();
    std::vector<int> devs;
    std::string inventory;
    std::string devnote;
    /* Rank tags on log lines from here on (see LogRank). Never clear once enabled in a
     * multi-model fleet so a TP1 model load does not drop rank tags from a running TP>1 model. */
    if (cfg_.tp > 1) log_rank_tags(true);

    std::vector<std::string> dev_names;
    bool allow_explicit_igpu = false;
    for (int d : cfg_.devices)
        if (dev_integrated(d)) allow_explicit_igpu = true;
    int s = usable_devices(&devs, &inventory, &devnote, &dev_names,
                           cfg_.devices.empty() ? -1 : cfg_.devices.front(),
                           false, allow_explicit_igpu);
    /* Before any refusal, so a failed startup's report still identifies the cards. */
    identify_devices(dev_names);
    if (!devnote.empty()) RAD_WARN("device: %s", devnote.c_str());
    devnote_ = devnote;
    if (s < 0) { RAD_ERR("no usable device"); return s; }

    if (!cfg_.devices.empty()) {
        /* The fleet's choice, rank i on devices[i]; each must be a usable card. */
        for (int d : cfg_.devices)
            if (std::find(devs.begin(), devs.end(), d) == devs.end()) {
                RAD_ERR("card %d is not usable here [%s]", d, inventory.c_str());
                return RAD_E_DEVICE;
            }
        devs = cfg_.devices;
    }
    if ((int)devs.size() < cfg_.tp) {
        RAD_ERR("--tp %d needs %d devices of one GPU family; %zu are usable [%s]",
                cfg_.tp, cfg_.tp, devs.size(), inventory.c_str());
        return RAD_E_DEVICE;
    }
    pair_ranks_with_links(&devs);
    /* The machine before the model: a refusal here costs a second, after the load it costs the
     * load. */
    RAD_TRY(check_configuration(devs));

    RAD_TRY(read_metadata());
    if (cfg_.max_ctx == 0)
        decide("--max-model-len", std::to_string(meta_.n_ctx_train),
               "the model's training context (--max-model-len 0)");
    /* The vocabulary and the plugins are independent reads of what read_metadata set up (the
     * container's sections or the checkpoint's fields, meta_, cfg_), and each is seconds of file
     * and CPU work: vocab runs on its own thread while the plugin libraries dlopen here, joined
     * before declare, the first step that needs both. A vocab failure is the one reported; an
     * exception crosses back unchanged. */
    int              vocab_st = RAD_OK;
    std::exception_ptr vocab_ex;
    std::thread      vocab_thread;
    bool             vocab_threaded = false;
    try {
        vocab_thread = std::thread([&] {
            EngineScope es(owner_, cfg_.served_model_name.c_str());
            try {
                vocab_st = load_vocab();
            } catch (...) {
                vocab_ex = std::current_exception();
            }
        });
        vocab_threaded = true;
    } catch (const std::system_error&) {
        vocab_st = load_vocab();
    }
    /* The plugin set is loaded once per process; on the host backend no GPU code runs at all.
     * On a GPU backend, every engine binds its own shared Registry to its first card below so
     * engines on different GPU architectures filter device rows independently. */
    if (rad_tools_registry().plugins().empty()) {
        rad_tools_registry().set_no_device_code(device_is_host());
    }
    int plugins_st = RAD_OK;
    try {
        plugins_st = load_plugins();
    } catch (...) {
        if (vocab_threaded) vocab_thread.join();
        throw;
    }
    if (vocab_threaded) vocab_thread.join();
    if (vocab_ex) std::rethrow_exception(vocab_ex);
    if (vocab_st < 0) return vocab_st;
    if (plugins_st < 0) return plugins_st;
    if (!device_is_host()) {
        const size_t n_ranks = std::min<size_t>((size_t)std::max(cfg_.tp, 1), devs.size());
        reg_->set_code_devices(std::vector<int>(devs.begin(), devs.begin() + (ptrdiff_t)n_ranks));
        const std::string key = rad_machine_key_for(devs[0]);
        const std::string rel = TuneCache::rel_path(key);
        const std::string tune = rad_home_file(cfg_.radiance_home, rel);
        const std::string tune_home = tune.substr(0, tune.size() - rel.size() - 1);
        const int n_tuned = reg_->load_tune(tune_home, key);
        if (n_tuned > 0)
            RAD_INFO("tune cache (card %d): %d row(s) from %s", devs[0], n_tuned, tune.c_str());
    }
    RAD_TRY(demote_call_delimiters());
    {
        /* The loaded libraries in selection order: as --kernels named them, or every library in
         * the home. */
        std::string libs;
        for (const PluginId& p : plugins_.kernels)
            libs += (libs.empty() ? "" : ",") + p.name + (p.version.empty() ? "" : "@" + p.version);
        decide("--kernels", libs.empty() ? "none" : libs,
               cfg_.kernel_hierarchy.empty()
                   ? "every kernel library under --radiance-home, in the loader's order (a reference "
                     "implementation last); architecture plugin " + plugins_.arch_plugin +
                         (plugins_.arch_version.empty() ? "" : "@" + plugins_.arch_version)
                   : "the libraries named, in that order; architecture plugin " + plugins_.arch_plugin +
                         (plugins_.arch_version.empty() ? "" : "@" + plugins_.arch_version));
    }

    ranks_.clear();
    for (int i = 0; i < cfg_.tp; ++i) {
        auto r = std::make_unique<Rank>();
        r->index  = i;
        r->device = devs[i];
        ranks_.push_back(std::move(r));
    }
    /* A single-rank engine can occupy wave slots on one of a peer engine's collective cards.
     * Claim every engine's cards before it creates any work on them. The backend records the
     * claim before draining outstanding work, so teardown also releases it on a drain failure. */
    cards_claimed_ = true;
    const int cs = rad_dev_cards_claim(devs.data(), cfg_.tp, 1);
    if (cs < 0) {
        RAD_ERR("device: the ranks' cards could not be claimed: %s", rad_strerror(cs));
        return cs;
    }

    /* Peer access, measured before selection. Kernels that touch another card's memory constrain
     * device.p2p (rad_types.h); if any pair of the ranks' cards cannot reach each other, they are
     * not selected and a host-memory variant takes the op (or declare names the constraint),
     * rather than an all-reduce faulting or hanging. Every ordered pair is checked, since access is
     * granted one way at a time. --p2p off forces it off; --p2p on refuses to start without it. */
    {
        long long p2p = 1;
        std::string blocked;
        for (int i = 0; i < cfg_.tp; ++i)
            for (int j = 0; j < cfg_.tp; ++j) {
                if (i == j) continue;
                const int a = dev_peer_access(devs[i], devs[j]);
                if (a < 0) {
                    RAD_ERR("device: could not ask whether card %d can reach card %d's memory: %s",
                            devs[i], devs[j], rad_dev_last_error());
                    return a;
                }
                if (a == 0) {
                    p2p = 0;
                    blocked += fmt("%s%d->%d", blocked.empty() ? "" : ", ", devs[i], devs[j]);
                }
            }
        if (cfg_.tp > 1 && cfg_.p2p == RAD_P2P_ON && !p2p) {
            RAD_ERR("device: --p2p on, but the driver reports no peer-to-peer access between cards "
                    "%s. IOMMU settings and the PCIe topology decide this, not radiance; --p2p auto "
                    "serves through host memory instead", blocked.c_str());
            return RAD_E_UNSUPPORTED;
        }
        const bool forced_off = cfg_.p2p == RAD_P2P_OFF;
        if (forced_off) p2p = 0;
        reg_->set_device_fact(RAD_FACT_P2P, p2p);
        p2p_measured_ = (int)p2p;
        p2p_blocked_ = blocked;
        if (cfg_.tp > 1)
            decide("--p2p", p2p ? "peer to peer" : "through pinned host memory",
                   p2p ? "the driver reports every pair of the ranks' cards can reach the other's memory"
                   : forced_off ? "--p2p off"
                                : "the driver reports no peer access between cards " + blocked);
        else
            decide("--p2p", "n/a", "one rank: no collective crosses a card");
        if (cfg_.tp > 1) {
            if (p2p) RAD_INFO("device: the %d cards reach each other's memory directly (peer to "
                              "peer)", cfg_.tp);
            else if (forced_off)
                RAD_INFO("device: --p2p off: the collectives exchange through pinned host memory%s",
                         blocked.empty() ? " although the driver reports peer-to-peer access"
                                         : "");
            else RAD_WARN("device: no peer-to-peer access between cards %s. The collectives "
                          "exchange through pinned host memory instead, and a kernel that needs "
                          "peer access (device.p2p == 1) is not selected; if nothing else "
                          "implements its op, startup stops below naming it. IOMMU settings and "
                          "the PCIe topology decide this, not radiance", blocked.c_str());
        }
    }

    RAD_TRY(declare());

    /* --debug-graph stops here: everything it prints is known after declare, and it must work on
     * a machine where the model does not fit. */
    if (cfg_.debug_graph) return RAD_OK;

    /* Before anything is placed or loaded, so serving at reference speed is refused up front. */
    RAD_TRY(rad_gate_reference_kernels(ranks_[0]->program, cfg_.accept_reference_kernels, "serve"));
    {
        /* Selection summary for the report: op bands served per library, and the attention rows by
         * name (the family whose choice varies with card, head width and context). */
        std::map<std::string, int> by_lib;
        std::set<std::string> attn;
        for (const OpInfo& op : ranks_[0]->program.ops)
            for (const Band& b : op.bands)
                for (int dm = 0; dm < RAD_N_DOMAINS; ++dm) {
                    const KernelRow* row = b.dom[dm].row;
                    if (!row || !row->info) continue;
                    ++by_lib[row->plugin + (dm == RAD_DOMAIN_HOST ? " (host)" : "")];
                    if (row->info->family && !std::strcmp(row->info->family, "attn"))
                        attn.insert(op.op + " -> " + row->info->name);
                }
        std::string libs, rows;
        for (const auto& [lib, n] : by_lib) libs += fmt("%s%s %d", libs.empty() ? "" : ", ", lib.c_str(), n);
        for (const std::string& a : attn) rows += (rows.empty() ? "" : "\n") + a;
        decide("kernel selection", libs.empty() ? "none" : libs + " op bands",
               rows.empty() ? std::string() : "attention:\n" + rows);
    }
    {
        /* The vocab projection's row per M band (device domain), and the rows registered for it
         * that no band selected, so an opt-in row that is registered but inactive (the WMMA row's
         * priority sits below the scalar row's by default) is visible rather than implied. */
        std::set<const KernelRow*> used;
        std::string bands_s;
        for (const OpInfo& op : ranks_[0]->program.ops) {
            if (op.op != "logits_gemm") continue;
            for (const Band& b : op.bands) {
                /* Labelled by declared op index: a drafter head's logits_gemm is its own op. */
                const KernelRow* row = b.dom[RAD_DOMAIN_DEVICE].row;
                bands_s += fmt("%s%s (op #%d) -> %s", bands_s.empty() ? "" : "\n", b.span.c_str(), (int)op.index,
                               row && row->info ? fmt("%s (%s, prio %d)", row->info->name,
                                                      row->plugin.c_str(), row->info->priority).c_str()
                                                : "none");
                if (row) used.insert(row);
            }
        }
        std::string idle;
        if (const auto* rows = reg_->rows_for("logits_gemm"))
            for (const KernelRow* r : *rows)
                if (r->info && !used.count(r) && !bands_s.empty() &&
                    r->info->domain == RAD_DOMAIN_DEVICE && reg_->row_runs_on_device(*r)) {
                    /* Only flag the opt-in as inactive where it lost on priority to a scalar row. */
                    bool wmma = false;
                    if (std::strstr(r->info->name, "wmma"))
                        for (const KernelRow* o : *rows)
                            if (o && o->info && o != r && used.count(o) && o->info->domain == RAD_DOMAIN_DEVICE &&
                                !std::strstr(o->info->name, "wmma") && r->info->priority < o->info->priority)
                                wmma = true;
                    idle += fmt("%s%s (prio %d)%s", idle.empty() ? "" : ", ", r->info->name,
                                r->info->priority, wmma ? " [WMMA opt-in: INACTIVE]" : "");
                }
        if (!bands_s.empty()) {
            RAD_INFO("logits_gemm rows by M band:\n%s%s%s", bands_s.c_str(),
                     idle.empty() ? "" : "\n  registered but not selected: ", idle.c_str());
        }
    }

    RAD_TRY(plan());
    bringup.unlock();
    /* Pause active GPU steps around load_weights(), configure_kv(), seed_host_copies(), and
     * step_state_init() so fresh model bring-up's host-pinned KFD maps/unmaps and GPU upload
     * blits never collide with or CWSR-preempt a co-resident model's active compute kernels. */
    {
        TpCardPause pause(rank_devices());
        RAD_TRY(load_weights());
    }
    // The width of an all-gather must agree even on heterogeneous devices.
    for (const auto& r : ranks_) {
        if (r->sampler.has_compact_traversal()) continue;
        for (auto& peer : ranks_) peer->sampler.disable_compact_traversal();
        break;
    }
    {
        TpCardPause pause(rank_devices());
        RAD_TRY(configure_kv());
    }

    bool stage_logged = false;
    for (auto& r : ranks_) {
        LogRank lr(r->index);
        RAD_TRY(rad_dev_set(r->device));   /* allocates on the current device; see plan() */
        CtxDesc d{};
        d.program     = &r->program;
        d.rank        = r->index;
        d.slot        = slot_base_ + r->index;
        d.world_size  = cfg_.tp;
        d.device      = r->device;
        /* Null for all-in-VRAM: the mover never runs and lookup uses WeightInfo::ptr. */
        d.residency   = r->plan.strategy == Strategy::AllVram ? nullptr : r->mover.residency();
        d.arch_step   = arch_step_;
        d.arch_pass_key = arch_pass_key_;
        d.profile_ops = cfg_.profile_ops;
        bind_kv_pools(r->program, [&](int32_t g) { return r->kv.plan(g); }, &d.kv);
        d.registry    = reg_.get();
        {
            TpCardPause pause({ r->device });
            RAD_TRY(r->ctx.init(d));
        }

        /* The mover orders every transfer against the kernels reading its slot via an event on the
         * compute stream (Mover::record_gate), which exists only after Ctx::init. Bound even for a
         * static plan, which may still stage file-tier weights on demand. */
        RAD_TRY(r->mover.bind_compute_stream(r->ctx.stream(), r->ctx.device()));
        r->mover.bind_lane1(r->ctx.lane1_slot());
        // configure_kv cannot predict whether the DMA address checks in
        // bind_compute_stream will succeed. When the mover retained its
        // maintenance stream, KV can use it without opening another queue.
        if (!r->mover.shares_compute_stream())
            r->tierx.borrow_transfer_stream(r->mover.transfer_stream(), r->ctx.stream(),
                                            *r->ctx.lane1_slot());

        /* Seed every resident movable unit's host copy from its slab, so its first demotion is a
         * copyless drop rather than a D2H (all movable experts have a pool slot). After load and
         * after the compute stream is bound, since the copy is ordered on a stream. */
        {
            TpCardPause pause({ r->device });
            RAD_TRY(r->mover.seed_host_copies());
        }

        /* The prefill stager, where the budget made room. Only a step larger than every smaller
         * arena level finds the region unlent, so that is the smallest pass it arms for. */
        if (cfg_.prefill_staging && r->program.arena_stage_bytes > 0 && r->plan.dynamic &&
            !r->arena_levels.empty()) {
            /* The smallest pass is one past every level that lends the ring. The span's shared
             * level does not: it keeps its own place for it, right above its buffers and the
             * guard, wherever that is below the region at the top (stager.h). */
            int64_t top_level = 0;
            r->arena_low_off = -1;
            for (const ArenaLevel& lv : r->arena_levels) {
                if (lv.rows != arena_span_rows_) { top_level = std::max(top_level, lv.rows); continue; }
                const int64_t off = (lv.end + kArenaGuard + RAD_ALIGN_UNIT - 1) /
                                    RAD_ALIGN_UNIT * RAD_ALIGN_UNIT;
                r->arena_low_off = std::min(off, r->program.arena_stage_off);
            }
            char* const base = (char*)r->ctx.arena_base();
            RAD_TRY(r->stager.init(r->program, r->plan, &r->mover,
                                   base + r->program.arena_stage_off,
                                   r->arena_low_off >= 0 ? base + r->arena_low_off : nullptr,
                                   r->program.arena_stage_bytes, top_level + 1));
            /* Once, from the first rank with a ring (an uneven world's ranks size their own). */
            if (r->stager.enabled() && !stage_logged) {
                stage_logged = true;
                RAD_INFO("prefill staging: a %s ring at the top of the arena; a step of more "
                         "than %lld tokens copies the pooled experts of %zu routed layers onto "
                         "the card up to %d layers ahead of the layers that read them",
                         humanb(r->stager.ring_bytes()).c_str(), (long long)top_level,
                         r->stager.n_layers(), (int)PrefillStager::lead());
            }
        }
        /* The file stager, wherever a routed expert is on the file tier (static or dynamic plan;
         * such a unit has no other address). Routing-aware reads take this
         * rank's routing reports: the trigger runs after the layer's router on the same stream. */
        RAD_TRY(r->fstager.init(r->program, r->plan, &r->mover,
                                [](void* ud, int32_t layer, int64_t* n) -> const int32_t* {
                                    return ((Ctx*)ud)->route_counts_device(layer, n);
                                },
                                &r->ctx));
        if (r->fstager.enabled() && r->index == 0)
            RAD_INFO("file stager: it covers %zu routed layers (a pool-cached unit of one may "
                     "be read from the container); each pass reads a layer's (up to %s) into one "
                     "of two VRAM buffers before its first expert op, so every step is paced by the drive%s",
                     r->fstager.n_layers(), humanb(r->plan.file_layer_max).c_str(),
                     r->fstager.whole_rows() > 0
                         ? fmt("; a pass of %lld tokens or more reads its layers whole, each "
                               "while the card computes the one before",
                               (long long)r->fstager.whole_rows()).c_str()
                         : "");
        RAD_TRY(r->lstager.init(r->program, r->plan, &r->mover));
        if (r->lstager.enabled() && r->index == 0)
            RAD_INFO("layer stager: it stages %zu dense layer(s) through the two-slot VRAM ring",
                     r->lstager.n_layers());
        {
            OpStager* active[StagerChain::kMax] = {};
            int n_active = 0;
            if (r->stager.enabled())  active[n_active++] = &r->stager;
            if (r->fstager.enabled()) active[n_active++] = &r->fstager;
            if (r->lstager.enabled()) active[n_active++] = &r->lstager;
            if (n_active == 1) {
                r->ctx.set_stager(active[0]);
            } else if (n_active > 1) {
                r->stagers.set(active[0], active[1], active[2]);
                r->ctx.set_stager(&r->stagers);
            }
        }

    }
    /* Runtime LoRA: the startup adapters, copied into their slots now that every rank's pools
     * have an address and before any step can read them. */
    RAD_TRY(lora_start());

    /* ---- the loan: the cache's idle blocks, lent to the expert slab in place -----------------
     *
     * Here because it needs the cache's carve (the addresses) and the mover's compute stream
     * (which a recall drains). Every rank lends its own pool, same geometry on every card; only a
     * plan that moves units borrows. A strip is one layer's stripe of one lendable group, lent
     * from the top, since a group's top blocks are the top of every layer's stripe. */
    for (auto& r : ranks_) {
        if (!r->heat.enabled()) continue;
        RAD_TRY(rad_dev_set(r->device));
        std::vector<LoanStrip> strips;
        for (const KVGroupPlan& p : r->kv.plans()) {
            if (!r->kv.lendable(p.index) || !p.base) continue;
            const int64_t lbpb = p.layer_bytes_per_block(), stripe = p.layer_stride();
            for (int64_t L = 0; L < p.n_layers; ++L) {
                LoanStrip st;
                st.top = (char*)p.base + L * stripe + p.pool_blocks() * lbpb;
                st.bytes = p.pool_blocks() * lbpb;
                st.unit_bytes = lbpb;
                st.unit_tokens = p.block_size;
                strips.push_back(st);
            }
        }
        RAD_TRY(r->mover.lend_from(Mover::kLendKV, strips));
        if (r->mover.flex_capacity() > 0) lending_ = true;
    }
    /* The next-layer expert prefetch, where one rank's experts sit in a pinned pool for routed GEMMs
     * to read over the link (core/runtime/xprefetch.h). Its stream and ring are in the VRAM budget
     * (xp_device_bytes, Engine::plan). Off under --deterministic, and off over several ranks: there
     * each card keeps most of its experts, a copy saves little, and a pass with the prefetch's
     * stream beside it starts every ordered dispatch about 11 us later (Qwen3.8-Flash-Next at
     * --tp 2, one sequence: 724 ordered starts a pass, 20.5 ms a step against 10.1 without it; four
     * and eight sequences 5 % and 1 % slower with it). */
    if (!cfg_.deterministic && cfg_.tp == 1)
        for (auto& r : ranks_) {
            RAD_TRY(rad_dev_set(r->device));
            uint64_t lo[kXpMaxPools], hi[kXpMaxPools], st[kXpMaxPools];
            const int n = r->mover.pool_ranges(lo, hi, st, kXpMaxPools);
            if (n > 0) {
                r->ctx.xp_open(lo, hi, st, n);
                r->xp_pool_epoch = r->mover.pool_ranges_epoch();
            }
        }
    /* The CPU tail (core/runtime/cputail.h): off unless RADIANCE_CPU_TAIL=1, and under
     * --deterministic, since its sums run in another order than the card's and which experts it
     * takes follows the residency. */
    if (const char* ct = getenv("RADIANCE_CPU_TAIL"); ct && atoi(ct) > 0) {
        if (cfg_.deterministic)
            RAD_WARN("RADIANCE_CPU_TAIL is ignored under --deterministic: the CPU tail's rows are "
                     "not bit-identical to the card's");
        else
            for (auto& r : ranks_) {
                RAD_TRY(rad_dev_set(r->device));
                uint64_t lo[kXpMaxPools], hi[kXpMaxPools];
                const int n = r->mover.pool_extents(lo, hi, kXpMaxPools);
                if (n > 0) r->ctx.ct_open(lo, hi, n);
            }
    }
    (void)rad_dev_set(ranks_[0]->device);

    /* The most the cache can hold: the whole carve, including lent blocks (a request reclaims them
     * in the same step). Tokens are the smallest over the full paged groups; a fixed-window group
     * bounds history, not capacity. A runtime-window (RAD_KV_RING) group does hold its sequences'
     * references, so it counts like a full group. /stats and /metrics report the same numbers
     * (kv_tokens_max, radiance:kv_cache_max_tokens). */
    {
        const KVManager& kv = ranks_[0]->kv;
        int64_t bytes = 0, state = 0, tokens = 0;
        /* What a token of context costs a card over every paged group (the attention cache at
         * --kv-cache-dtype plus any other paged group, such as an indexer's keys). */
        double per_tok = 0.0;
        for (const KVGroupPlan& p : kv.plans()) {
            bytes += kv.pool_bytes_carved(p.index);
            if (p.stateful()) state += kv.pool_bytes_carved(p.index);
            if (!p.paged() || (p.kind == RAD_KV_WINDOW && !p.runtime_win) || p.block_size <= 0)
                continue;
            per_tok += (double)p.bytes_per_block / (double)p.block_size;
            const int64_t t = p.n_blocks * p.block_size;
            if (tokens == 0 || t < tokens) tokens = t;
        }
        const int64_t mlen = cfg_.max_ctx > 0 ? cfg_.max_ctx : meta_.n_ctx_train;
        const int64_t lent = lending_ ? ranks_[0]->mover.flex_capacity() : 0;
        if (bytes > 0)
            decide("kv cache",
                   fmt("%s a card: %lld tokens, %.1f sessions at %lld", humanb(bytes).c_str(),
                       (long long)tokens, mlen > 0 ? (double)tokens / (double)mlen : 0.0,
                       (long long)mlen),
                   fmt("%s of it is per-sequence state; %s", humanb(state).c_str(),
                       lent > 0 ? fmt("up to %s is lent to the experts while no request holds it",
                                      humanb(lent).c_str()).c_str()
                                : "nothing is lent: it is all the cache's"));
        if (bytes > 0)
            RAD_INFO("kv: the cache can grow to %s a card -- %lld tokens of context, %.1f sessions at "
                     "%lld, %.2f KiB a token at kv-cache-dtype %s -- with every block it lends the "
                     "experts taken back; %s of that is per-sequence state, and %s",
                     humanb(bytes).c_str(), (long long)tokens,
                     mlen > 0 ? (double)tokens / (double)mlen : 0.0, (long long)mlen,
                     per_tok / 1024.0, cfg_.kv_cache_dtype.c_str(),
                     humanb(state).c_str(),
                     lent > 0 ? fmt("up to %s is lent to the experts while no request holds it",
                                    humanb(lent).c_str()).c_str()
                              : "nothing is lent: it is all the cache's");
    }

    /* ---- the top of the activation arena, lent while steps are small ----------------------
     *
     * One stretch per rank, from the arena top down to the smallest level's end plus a guard. Each
     * level lends everything above its end and guard, stated in bytes from the top. Ranks' plans
     * can differ, so each rank's amounts are its own.
     *
     * The guard (1 MiB) catches a kernel writing past its rows, which would otherwise corrupt a
     * resident expert's weights. */
    arena_rows_.clear();
    if (!ranks_.empty() && !ranks_[0]->arena_levels.empty() && ranks_[0]->heat.enabled()) {
        bool ok = true;
        for (auto& r : ranks_) {
            RAD_TRY(rad_dev_set(r->device));
            r->arena_lent.assign(1, 0);
            const Program& P = r->program;
            const int64_t top = P.arena_bytes;
            for (const ArenaLevel& lv : r->arena_levels) {
                if (r->ctx.add_level(lv.rows, lv.offset, lv.decl) < 0) { ok = false; break; }
                /* The span's shared level keeps the stager's ring above its buffers: it lends
                 * what is above the ring. */
                const bool ring = lv.rows == arena_span_rows_ && r->arena_low_off >= 0 &&
                                  r->stager.enabled();
                const int64_t edge = ring
                    ? (r->arena_low_off + P.arena_stage_bytes + RAD_ALIGN_UNIT - 1) /
                          RAD_ALIGN_UNIT * RAD_ALIGN_UNIT
                    : (lv.end + kArenaGuard + RAD_ALIGN_UNIT - 1) / RAD_ALIGN_UNIT * RAD_ALIGN_UNIT;
                r->arena_lent.push_back(top > edge ? top - edge : 0);
            }
            if (!ok) break;
            int64_t most = 0;
            for (int64_t b : r->arena_lent) most = std::max(most, b);
            if (most <= 0) continue;
            LoanStrip st;
            st.top = (char*)r->ctx.arena_base() + top;
            st.bytes = most;
            st.unit_bytes = 1;
            st.unit_tokens = 1;
            RAD_TRY(r->mover.lend_from(Mover::kLendArena, { st }));
        }
        (void)rad_dev_set(ranks_[0]->device);
        if (ok) {
            arena_rows_.push_back(cfg_.max_tok);
            for (const ArenaLevel& lv : ranks_[0]->arena_levels) arena_rows_.push_back(lv.rows);
            std::string lv;
            for (size_t k = 1; k < arena_rows_.size(); ++k)
                lv += fmt("%s%s while steps are at most %lld tokens",
                          k > 1 ? ", " : "", humanb(ranks_[0]->arena_lent[k]).c_str(),
                          (long long)arena_rows_[k]);
            RAD_INFO("activation arena: lends %s", lv.c_str());
        } else {
            RAD_WARN("activation arena: a level would not bind; nothing is lent");
            for (auto& r : ranks_) r->arena_lent.clear();
        }
    }
    /* ---- expert flex: the fleet's free VRAM, lent to the slab (docs/MULTIMODEL.md §6.7) -----
     *
     * In a fleet a tiered model's claim holds the experts the host pool cannot, and the rest are
     * read over the link wherever routing takes them. Memory no model holds can take them
     * instead. Each rank reserves address space for one slot per pooled expert (no VRAM) and lends
     * it from the top down, in bytes, as the step loop backs it (xflex_tick); the fleet takes it
     * back first when it needs room, which costs the slab an address change per unit. */
    xflex_cap_ = 0;
    if (broker_ && VMem::supported() && !ranks_.empty() && ranks_[0]->heat.enabled()) {
        /* flex.experts.max-mib bounds the experts' VRAM on a card, the claim's share included;
         * a bound the claim already spends leaves no flex, and no bound (negative) leaves the
         * slab's own ceiling. */
        int64_t cap = broker_->flex_experts_max_bytes();
        if (cap > 0) cap = std::max<int64_t>(cap - xflex_claimed_, 0);
        const int64_t g = VMem::granularity();
        if (cap != 0 && g > 0) {
            /* Reserve address space on every rank before registering any kLendFleet strip so a
             * failure on rank > 0 cannot leave a dangling strip on earlier ranks. */
            bool reserved_all = true;
            for (auto& r : ranks_) {
                RAD_TRY(rad_dev_set(r->device));
                const int64_t b = r->mover.lendable_bytes();
                if (b <= 0) { reserved_all = false; break; }
                if (const int st = r->xflex.reserve(align_up(b, g)); st < 0) {
                    RAD_WARN("expert flex: rank %d could not reserve %s of address space: %s (%s); "
                             "the slab keeps its claim", r->index, humanb(b).c_str(),
                             rad_strerror(st), rad_dev_last_error());
                    reserved_all = false;
                    break;
                }
            }
            int64_t ceil = reserved_all ? INT64_MAX : 0;
            if (reserved_all) {
                for (auto& r : ranks_) {
                    RAD_TRY(rad_dev_set(r->device));
                    LoanStrip st;
                    st.top = (char*)r->xflex.base() + r->xflex.size();
                    st.bytes = r->xflex.size();
                    st.unit_bytes = 1;
                    st.unit_tokens = 1;
                    RAD_TRY(r->mover.lend_from(Mover::kLendFleet, { st }));
                    ceil = std::min(ceil, std::min(align_up(r->mover.loan_ceiling(Mover::kLendFleet), g),
                                                   r->xflex.size()));
                }
            }
            if (ceil == INT64_MAX) ceil = 0;
            if (cap > 0) ceil = std::min(ceil, cap / g * g);
            xflex_cap_ = ceil;
            if (ceil > 0) {
                RAD_INFO("expert flex: the slab may grow by up to %s a card into memory no model of "
                         "the fleet holds, while the model is busy", humanb(ceil).c_str());
            } else {
                for (auto& r : ranks_) {
                    (void)rad_dev_set(r->device);
                    r->xflex.release();
                }
            }
            (void)rad_dev_set(ranks_[0]->device);
        }
        (void)rad_dev_set(ranks_[0]->device);
    }

    /* Immediate recall: when a request needs more cache than is in hand, rank 0's cache calls this
     * from the scheduler between dispatches, with every rank thread parked. Each rank's slab is
     * drained to the affordable loan before the blocks are handed out, and the followers' marks
     * move at once (a tier restore on a follower uses the id rank 0 just chose). */
    if (lending_)
        ranks_[0]->kv.set_reclaim([this](int64_t tokens) -> int {
            int st = RAD_OK;
            for (auto& r : ranks_) {
                if (rad_dev_set(r->device) < 0) { st = RAD_E_DEVICE; break; }
                st = r->mover.reclaim(Mover::kLendKV, tokens, &r->heat);
                if (st < 0) break;
            }
            if (st >= 0)
                for (size_t i = 1; i < ranks_.size(); ++i) {
                    KVManager& f = ranks_[i]->kv;
                    if (tokens < f.loan_tokens()) (void)f.set_loan(tokens);
                }
            (void)rad_dev_set(ranks_[0]->device);
            return st;
        });

    /* Flex growth (docs/MULTIMODEL.md §6): a request short of blocks asks the fleet for memory no
     * model holds, backs the stripes on every rank, and the followers take the new mark. A
     * refusal is RAD_E_FULL, and the request waits as on a full cache. */
    if (!lending_ && broker_ && ranks_[0]->kv.flex())
        ranks_[0]->kv.set_fleet_reclaim([this](int64_t tokens, bool* waiting_for_fleet) -> int {
            KVManager& k0 = ranks_[0]->kv;
            const int64_t cur = k0.loan_tokens();
            if (tokens >= cur) return RAD_OK;
            /* At least a quarter GiB at a time, so a growing conversation asks rarely; when the
             * fleet cannot spare that, only what the request needs. */
            const int64_t tb = std::max<int64_t>(k0.flex_token_bytes(), 1);
            int64_t to = std::max<int64_t>(0, std::min(tokens, cur - ((int64_t)256 << 20) / tb));
            const std::vector<int> cards = rank_devices();
            if (tp_step_lock_held()) return RAD_E_FULL;
            if (!broker_->flex_grow(cards, (cur - to) * tb)) {
                to = tokens;
                if (!broker_->flex_grow(cards, (cur - to) * tb)) {
                    if (waiting_for_fleet) *waiting_for_fleet = true;
                    return RAD_E_FULL;
                }
            }
            struct Landed { VramBroker* b; ~Landed() { b->flex_done(); } } landed{ broker_ };
            TpCardPause pause(cards);
            for (auto& r : ranks_) {
                int status = rad_dev_set(r->device);
                if (status >= 0) status = r->kv.flex_back(cur, to);
                if (status < 0) {
                    for (auto& q : ranks_)
                        if (rad_dev_set(q->device) < 0 || q->kv.flex_unback_above(cur) < 0)
                            fatal("flex growth rollback failed; retained mappings cannot be reused");
                    (void)rad_dev_set(ranks_[0]->device);
                    return status;
                }
            }
            for (auto& r : ranks_) (void)r->kv.set_loan(to);
            (void)rad_dev_set(ranks_[0]->device);
            return RAD_OK;
        });

    /* What the core allocated, to compare with the card's usage; the difference is the driver's
     * context and code objects and any plugin's own hipMalloc. */
    {
        int64_t dev_bytes = 0, dev_count = 0;
        rad_dev_alloc_totals(RAD_MEM_DEVICE, &dev_bytes, &dev_count);
        int64_t pooled = 0;
        for (auto& r : ranks_)
            pooled += r->pools.weights().committed() + r->pools.kv().committed();
        RAD_INFO("device allocations: %lld totalling %s, of which %s is the two pools -- the rest "
                 "is the activation arena and the step staging. Anything on the card past this is "
                 "the driver or a kernel plugin's own hipMalloc, which this cannot see.",
                 (long long)dev_count, humanb(dev_bytes).c_str(), humanb(pooled).c_str());
    }

    {
        TpCardPause pause(rank_devices());
        RAD_TRY(step_state_init());
    }

    /* ---- the budget, checked against the card --------------------------------------------
     *
     * Everything is allocated now (pools, arena, step staging, grouped-GEMM weight tables), so the
     * card should have --gpu-headroom-mib plus what the budget kept for later.
     *
     * Too little means memory taken after the budget's reading (another process, a late driver
     * allocation). It comes out of the room a kernel's first launch needs for its code object and
     * scratch, and running out faults inside the HIP runtime.
     *
     * The warning tests the room (free less what is kept for later) against the engine's own
     * first-launch allowance (the flag's default), not free memory against the flag, which would
     * move both sides equally. A short card is warned with the flag value that fixes it.
     *
     * Too much means VRAM left unused, costly when experts do not fit; up to 256 MiB of slack
     * (MiB rounding, plugin workspaces) is silent. */
    const int64_t MiB = 1024 * 1024;
    const int64_t allowance = Config{}.gpu_headroom_mib * MiB;
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        auto& r = ranks_[ri];
        const int64_t headroom = vram_budget_headroom_mib(cfg_, ri) * MiB;
        const bool named_headroom = cfg_.card_headroom_mib.count(r->device) != 0;
        const char* reserve_name = named_headroom ? "memory.card-headroom-mib" : "--gpu-headroom-mib";
        LogRank lr(r->index);
        RadDeviceProps props{};
        if (rad_dev_props(r->device, &props) < 0 || props.vram_bytes <= 0) continue;

        /* Both the headroom and the later allocations are still free here: serve() allocates
         * the step staging; the KV tiers' staging and a second lane are built on first use. */
        const int64_t late = late_step_bytes_ + late_lazy_bytes_;
        const int64_t want = headroom + late;
        const int64_t got  = props.vram_free;
        const int64_t room = got - late;
        const std::string asked =
            late > 0 ? fmt("%s (the %s %s and %s kept for the step staging and "
                           "for what is built on first use)", humanb(want).c_str(),
                           humanb(headroom).c_str(), reserve_name, humanb(late).c_str())
                     : fmt("%s %s", humanb(want).c_str(), reserve_name);
        if (room < allowance) {
            const int64_t raise_mib = (allowance - room + MiB - 1) / MiB;
            const int64_t need_head = vram_budget_headroom_mib(cfg_, ri) + raise_mib;
            const std::string fix = named_headroom
                ? fmt("Set memory.card-headroom-mib for card %d to at least %lld.", r->device,
                      (long long)need_head)
                : cfg_.gpu_memory_mib > 0
                ? fmt("Set --gpu-memory-mib to at most %lld: what is left here falls with it one "
                      "for one.",
                      (long long)(props.vram_bytes / MiB - need_head))
                : fmt("Set --gpu-headroom-mib to at least %lld: what is left here rises with it "
                      "one for one.", (long long)need_head);
            RAD_WARN("card %d settled at %s free against %s, which leaves %s for a kernel's first "
                     "launch to load its code object and size its scratch in -- under the %s this "
                     "engine allows for its own. %s %s",
                     r->device, humanb(got).c_str(), asked.c_str(),
                     humanb(std::max<int64_t>(room, 0)).c_str(), humanb(allowance).c_str(),
                     got < want
                         ? fmt("%s of the headroom was taken after the budget read the card, by "
                               "another process on it or an allocation the budget does not "
                               "count.", humanb(want - got).c_str()).c_str()
                         : "",
                     fix.c_str());
        } else if (got < want) {
            RAD_INFO("card %d settled at %s free against %s: %s of the headroom was taken after "
                     "the budget read the card, by another process on it or an allocation the "
                     "budget does not count, and %s is left for first launches",
                     r->device, humanb(got).c_str(), asked.c_str(), humanb(want - got).c_str(),
                     humanb(room).c_str());
        } else if (!broker_ && got > want + 256 * MiB) {
            /* Not a fault: neither pool could use more (e.g. a small dense model at its largest
             * context), reported on vram_budget.cpp's `unusable` line, or a re-split rank's
             * unusable remainder (the `kv: rank N ...` line). */
            const int64_t unclaimed_mib =
                (cfg_.vram_weights_mib + cfg_.vram_kv_mib) -
                (rank_cfg_[ri].vram_weights_mib + rank_cfg_[ri].vram_kv_mib);
            if (unclaimed_mib > 0)
                RAD_INFO("card %d settled at %s free against %s. The split accounted for it: %lld "
                         "MiB are what rank %d's weights could not use of what its KV pool did not "
                         "need, on the `kv: rank %d ...` line above, and the rest is the `unusable` "
                         "line of the VRAM budget.",
                         r->device, humanb(got).c_str(), asked.c_str(), (long long)unclaimed_mib,
                         r->index, r->index);
            else
                RAD_INFO("card %d settled at %s free against %s. The split accounted for it: "
                         "neither pool could address another byte, which is the `unusable` line of "
                         "the VRAM budget above.",
                         r->device, humanb(got).c_str(), asked.c_str());
        } else
            RAD_INFO("card %d settled at %s free, against %s",
                     r->device, humanb(got).c_str(), asked.c_str());
    }
    seal_base_weights();
    /* Bringup done: everything this engine loads is loaded. From here the stuck-exit watchdog
     * treats a device that advances nothing as a hang; before here it treats it as a slow load
     * (device.h's dev_engine_ready). */
    dev_engine_ready.store(true, std::memory_order_release);
    return RAD_OK;
}

const Program& Engine::program() const { return ranks_[0]->program; }

/* ================================================================== dump */
/* --debug-graph (spec §16); see Engine::dump in engine.h. */
int Engine::dump() {
    Program& p = ranks_[0]->program;
    fputs(dump_graph_str(p, nullptr).c_str(), stdout);
    if (cfg_.debug_selection) fputs(reg_->selection_table().c_str(), stdout);
    /* The exit code reports device holes by declare()'s rule (Program::device_holes). */
    for (auto& r : ranks_)
        if (!r->program.device_holes(device_is_host()).empty()) return RAD_E_NOKERNEL;
    return RAD_OK;
}

/* ================================================================== 6c. the vocabulary */

/* The vocabulary comes from the model source: the container's vocab section, a GGUF header, or
 * tokenizer.json beside a checkpoint. A missing one is refused here rather than at the first
 * request (spec §4.2, §12). */
int Engine::load_vocab() {
    RAD_TRY(read_vocab());
    return build_vocab_view();
}

/* load_vocab without the sampler's view and the grammar index (prompt_server). */
int Engine::read_vocab() {
    VocabBuild vb;
    if (file_) {
        VocabSection vs = file_->vocab();
        if (!vs) {
            RAD_ERR("%s carries no vocabulary section. A safetensors checkpoint has none of its "
                    "own, so rad-convert needs --tokenizer tokenizer.json.", cfg_.model.c_str());
            return RAD_E_FORMAT;
        }
        RAD_TRY(vocab_deserialize(file_->base(), (uint64_t)file_->size(), vs.h, vb));
    } else if (meta_textless(rad_meta_gets(&meta_, "radiance.text", nullptr))) {
        vocab_textless(vb);
    } else if (ckpt_->is_gguf()) {
        /* GGUF names its pre-tokeniser; the chain is reconstructed from the name or refused (a
         * container converted with --tokenizer bakes in the declared one). */
        RAD_TRY(vocab_from_gguf(ckpt_->gguf(), vb));
    } else {
        /* With tokenizer_config.json and chat_template.jinja: beside config.json in a model
         * repository, in a diffusers pipeline's processor/ or tokenizer/ folder. */
        const std::string tj = ckpt_->tok_dir() + "/tokenizer.json";
        if (parse_tokenizer_json(tj.c_str(), vb,
                                 uses_qwen3_embedding_tokenizer(meta_) ||
                                 uses_modernbert_tokenizer(meta_)) < 0) {
            RAD_ERR("%s: no readable tokenizer.json in %s", cfg_.model.c_str(),
                    ckpt_->tok_dir().c_str());
            return RAD_E_FORMAT;
        }
    }

    /* The operator's template replaces the container's before anything reads it, so the chat
     * endpoint and the derived reply format agree. An unreadable or empty file is refused rather
     * than silently falling back. */
    if (!cfg_.override_chat_template.empty()) {
        std::ifstream f(cfg_.override_chat_template);
        if (!f) {
            RAD_ERR("--override-chat-template %s: cannot read the file",
                    cfg_.override_chat_template.c_str());
            return RAD_E_IO;
        }
        std::ostringstream ss;
        ss << f.rdbuf();
        std::string t = ss.str();
        /* Strip trailing newlines, as for a checkpoint's chat_template.jinja, so the same file
         * renders the same prompt either way. */
        while (!t.empty() && (t.back() == '\n' || t.back() == '\r')) t.pop_back();
        if (t.find_first_not_of(" \t\r\n") == std::string::npos) {
            RAD_ERR("--override-chat-template %s: the file is empty",
                    cfg_.override_chat_template.c_str());
            return RAD_E_INVAL;
        }
        RAD_INFO("chat: template from %s (%zu bytes), in place of the container's%s",
                 cfg_.override_chat_template.c_str(), t.size(),
                 vb.chat_template.empty() ? ", which carries none" : "");
        vb.chat_template = std::move(t);
    }

    /* The checkpoint's end-of-generation ids, flattened from generation_config.json into metadata
     * as a space-separated list or one id. */
    if (const char* ids = rad_meta_gets(&meta_, "generation.eos_token_id", nullptr)) {
        const char* q = ids;
        while (*q) {
            char* end = nullptr;
            const long v = std::strtol(q, &end, 10);
            if (end == q) break;
            if (v >= 0 && v <= INT32_MAX) vb.eos_ids.push_back((int32_t)v);
            q = end;
        }
    }

    auto v = std::make_shared<Vocab>();
    RAD_TRY(v->load(std::move(vb)));
    vocab_ = v;
    vocab_own_ = v;
    if (file_ && file_->aux_vocab()) {
        VocabBuild ab;
        RAD_TRY(vocab_deserialize(file_->base(), (uint64_t)file_->size(), file_->aux_vocab().h, ab));
        auto av = std::make_shared<Vocab>();
        RAD_TRY(av->load(std::move(ab)));
        aux_vocab_ = av;
        RAD_INFO("vocab: a second vocabulary of %d tokens", aux_vocab_->n_tokens());
    }

    RAD_INFO("vocab: %d tokens, bos=%d eos=%d%s", vocab_->n_tokens(), vocab_->bos(), vocab_->eos(),
             vocab_->chat_template().empty() ? ", no chat template" : "");
    return RAD_OK;
}

/* The sampler's view of the vocabulary and the grammar engine's index over it. The index sorts
 * end-of-generation ids apart from text, so both are built again when that set changes. */
int Engine::build_vocab_view() {
    auto view = std::make_unique<TokenView>();
    RAD_TRY(view->init(vocab_));
    vocab_view_ = std::move(view);
    gbnf_limits_configure(vocab_view_.get(), (size_t)cfg_.grammar_mask_mib << 20);

    /* Build the grammar engine's vocabulary index now rather than on the first grammar request
     * (nearly every tool-calling request has one), so admission pays only for its own grammar. */
    GbnfVocabInfo gi;
    const int gs = gbnf_prepare_vocab(vocab_view_.get(), &gi);
    if (gs < 0) {
        RAD_ERR("gbnf: the vocabulary index could not be built: %s", rad_strerror(gs));
        return gs;
    }
    RAD_INFO("gbnf: vocabulary index built in %.0f ms, %s", gi.build_ms,
             humanb((int64_t)gi.bytes).c_str());
    return RAD_OK;
}


}  /* namespace rad */
