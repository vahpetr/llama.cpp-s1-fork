/* fleet/config.h -- the YAML file that configures a radiance process (docs/MULTIMODEL.md §4).
 *
 * One file names every model the process serves and the settings they share. Each former command
 * line flag is a key with the same name and no leading dashes, at the level it belongs to:
 *
 *   server:     the listener, authentication, logging and plugin search path (§4.3)
 *   cards:      the cards models may use
 *   memory:     per-card VRAM headroom and the host budgets
 *   scheduler:  load and drain timeouts, the keepalive interval
 *   defaults:   per-model keys merged under every model
 *   models:     one entry per model, keyed by its id; an entry with `pool:` and no `model:` file
 *               is a virtual id that routes requests among the listed models
 *   groups:     together / exclusive co-residency rules
 *   plugin-options:  settings the plugins declare, by plugin and key, server-wide; a model's own
 *               `plugin-options:` overlays them option by option (plugin/options.h). Not flags: a
 *               model's Config::plugin_options holds the merged text, checked against the plugins
 *               later (check_plugin_options)
 *
 * Top-level keys that start with `x-` are ignored, so a file can keep anchors there and merge them
 * into models with `<<: *name`.
 *
 * A model's keys are turned back into the flag list config_parse reads, so a key and its flag are
 * validated by the same code and cannot drift. The loader adds only what the flag table cannot
 * express: levels, the defaults merge, the fleet's own keys, and provenance (which YAML path set
 * each option, for the startup report).
 */
#pragma once
#include "rad_core.h"

#include <cstdint>
#include <cstdio>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace rad::fleet {

/* memory.host-floor-mib: the host memory, in MiB, a fleet of more than one model keeps free beside
 * everything it pins. Pinned pages cannot be reclaimed, so a swap that pins close to MemAvailable
 * can leave the host unable to respond; the floor is that margin. The default is the margin the
 * fleet always kept; below the minimum the host's own unpinned allocations and page cache have
 * too little room. The top, a pebibyte, is past any host and keeps the floor plus the loads'
 * reservations (the broker's host_margin) within an int64_t. */
constexpr int64_t kDefaultHostFloorMib = 8192;
constexpr int64_t kMinHostFloorMib     = 2048;
constexpr int64_t kMaxHostFloorMib     = (int64_t)1 << 30;

/* A model's share of the card's flex pool above its fixed part (§6.3). -1 is "not set": the
 * floor defaults to one sequence at the model's context bound and the ceiling to everything the
 * card can lend. */
struct FlexSpec {
    int64_t kv_min_tokens   = -1;
    int64_t kv_max_tokens   = -1;
    double  kv_weight       = 1.0;
    int64_t experts_min_mib = -1;
    int64_t experts_max_mib = -1;

    bool operator==(const FlexSpec&) const = default;
};

/* What a parked model keeps (§7.2). */
struct ParkSpec {
    enum class Vram { None, Statics, Mib };
    enum class Ram  { Required, Allowed, Never };
    /* How it comes back from host memory: every byte onto the card before it serves, or serving
     * at once with the rest read in place over the link while it moves (dev_page_in_live). Live
     * suits a model whose steps read a small part of what is parked (a tiered MoE's experts) or
     * that computes long per byte read; a dense model decoding reads all of it every step, so its
     * reads share the link with the move and both run slower (docs/MULTIMODEL.md §7.4). Auto is
     * Full, except that a one-step model (an embedding program) whose cards lack the room for all
     * of it serves at once with its weights read in place until free memory takes them (§7.5). */
    enum class Restore { Auto, Full, Live };
    /* Its container-backed weights: left on the drive (Container, the default: the park unmaps
     * them and the restore reads them again and lays them out), or copied to host memory while
     * the host budget has room past the park's other copies (Ram: the park copies them over the
     * link, the restore copies them back, and the copy is kept for the next park; copies that do
     * not fit, or that host room is later wanted for, fall back to the container). */
    enum class Weights { Container, Ram };
    Vram    vram     = Vram::None;
    int64_t vram_mib = 0;          /* with Vram::Mib: the head of the first-use order kept */
    Ram     ram      = Ram::Allowed;
    Restore restore  = Restore::Auto;
    Weights weights  = Weights::Container;

    bool operator==(const ParkSpec&) const = default;
};

struct ModelEntry {
    /* Whether the model loads before the listener opens and is required for /health.
     * Auto (the default) preloads pinned models and the lone model of a one-model file. */
    enum class Preload { Auto, Yes, No };

    std::string              name;       /* the model id requests name; never contains ':' */
    std::vector<std::string> aliases;
    int                      priority = 0;
    bool                     pin      = false;
    Preload                  preload  = Preload::Auto;
    /* The cards this model may be placed on, in the file's order; empty means any of the
     * fleet's. Not part of `args`: it decides where the engine runs, not how it is configured. */
    std::vector<int>         cards;
    int64_t                  ttl_ms   = 0;     /* idle time before parking; 0 = never */
    std::string              capabilities;  /* cold model card, encoded as JSON */
    FlexSpec                 flex;
    ParkSpec                 park;
    /* `metadata:`, a JSON object as text, or empty: the operator's own notes on the model, which
     * its /v1/models card carries unchanged. Nothing in the process reads them. */
    std::string              metadata;
    /* `request-defaults:`, a JSON object as text, or empty: image and video request fields a
     * request naming this model gets when it leaves them out (server/front.h fill_defaults). */
    std::string              request_defaults;

    bool preloads(size_t n_models) const {
        return pin || preload == Preload::Yes ||
               (preload == Preload::Auto && n_models == 1);
    }

    /* The flag list `cfg` was parsed from, without the program name, in a fixed order: server
     * keys, then the model's own and inherited keys sorted by name. Two entries with equal args
     * configure identical engines, which is what hot reload compares (§10). */
    std::vector<std::string> args;
    Config                   cfg;
};

struct Group {
    enum class Kind { Together, Exclusive };
    std::string              name;
    Kind                     kind = Kind::Together;
    std::vector<std::string> members;
};

/* A virtual model id (docs/MULTIMODEL.md 8.5): a `models:` entry with `pool:` and no `model:`
 * file. It configures no engine -- the Front routes requests that name it among the pooled
 * models (server/front.h add with members); the scheduler never loads, parks or evicts it. */
struct VirtualEntry {
    std::string              name;
    std::vector<std::string> aliases;
    std::vector<std::string> members;  /* the pool, in preference order: the front is preferred */
    /* balance: true -- resident members share requests, the least busy answering (the front on a
     * tie); false keeps the preference order for resident members too. */
    bool                     balance = false;
    int64_t                  spill = 0; /* pool-spill: 0 never spills */
    std::string              metadata; /* as ModelEntry::metadata */
    /* As ModelEntry::request_defaults, over the member's own. */
    std::string              request_defaults;
};

struct FleetConfig {
    std::string path;               /* the file read, for messages */

    /* server.log: Info, Debug or Trace. Unset (`log_set` false), the level RADIANCE_LOG chose
     * stands. */
    Log  log = Log::Info;
    bool log_set = false;
    /* server.capabilities-cache: a file keeping each model's capabilities from its last open
     * (fleet/caps_cache.h); empty keeps none. */
    std::string capabilities_cache;

    /* cards: empty means every card. */
    std::vector<int> cards;

    /* memory: the per-card keys travel inside every model's flag list; these are the fleet's own. */
    int64_t     host_mib = 0;       /* 0 = not set */
    /* memory.host-floor-mib: host memory loads and parks leave free while more than one model is
     * configured (kDefaultHostFloorMib). A model's bringup keeps the larger of its own
     * host-headroom-mib and the floor plus what loads in flight will pin. */
    int64_t     host_floor_mib = kDefaultHostFloorMib;
    std::string disk_tier;
    /* memory.pinned-numa-node: the NUMA node GPU-accessible pinned host memory prefers (or binds
     * to when pinned-numa-policy is bind) in place of the node nearest each card
     * (dev_pinned_numa_node); -1, the default, names none. */
    int         pinned_numa_node = -1;
    /* memory.pinned-numa-policy: false = prefer (MPOL_PREFERRED, default), true = bind
     * (MPOL_BIND, forces local page-cache reclaim instead of remote-socket spill). */
    bool        pinned_numa_bind = false;
    /* memory.keep-sweep-buffers: whether to retain the ~1.5 GiB pinned weight-loader sweep
     * staging pool (`g_sweep_kept`) between model loads for faster hot-swapping. Unset
     * (`std::nullopt`, default): enabled when the fleet declares more than one model, disabled
     * for a single-model fleet. */
    std::optional<bool> keep_sweep_buffers;
    bool keep_sweep_buffers_enabled() const {
        return keep_sweep_buffers.value_or(models.size() > 1);
    }
    /* memory.queue-reserve: the hardware queues each card keeps ready for its next stream. 0 is
     * the default (fleet.cpp kReserveQueues). Each one costs about 41 MiB of its card. */
    int64_t     queue_reserve = 0;
    /* memory.card-headroom-mib: a card's own reserve, in MiB by card ordinal, in place of the
     * gpu-headroom-mib every other card keeps (the card that drives a desktop). */
    std::map<int, int64_t> card_headroom_mib;

    /* scheduler: */
    int64_t load_timeout_ms  = 120000;
    int64_t drain_timeout_ms = 30000;
    /* While another model waits for room, a busy resident model keeps its cards and host memory
     * until it has no open or queued requests, bounded by this duration into the waiting model's
     * wait (after which eviction drains it via drain-timeout). 0: the quantum alone (default). */
    int64_t swap_hold_ms     = 0;
    int64_t keepalive_ms     = 10000;
    /* A device that has advanced nothing for this long ends the process, so a restart policy can
     * bring the server back (dev_stuck_exit_ms); 0 never. */
    int64_t stuck_exit_ms    = 60000;
    /* Once the listener is open and nothing waits, unpinned models load one at a time into free
     * VRAM and park to host memory and the disk tier as later ones displace them, so a first
     * request finds its model parked rather than cold (docs/MULTIMODEL.md §8.6). */
    bool    warm_up          = true;
    /* Live admission ceiling across models (<= each model's max-num-seqs); 0 = unset (use each
     * model's max-num-seqs). Hot-reloaded and overridden per model via POST /admin/models/<name>/max-in-flight. */
    int64_t max_in_flight    = 0;

    std::vector<ModelEntry> models;
    std::vector<Group>      groups;
    /* Virtual names (VirtualEntry); the post-pass validates each pool member against the models. */
    std::vector<VirtualEntry> virtuals;

    /* The model a name or alias resolves to, or null. */
    const ModelEntry* find(const std::string& name_or_alias) const;
};

/* Read and validate `path`. RAD_OK, or RAD_E_INVAL after RAD_ERR lines that name the file, the
 * line and the key. Nothing is half-applied: on failure *out is left as it was. */
int load(const std::string& path, FleetConfig* out);

/* The same from text already in memory; `origin` names it in messages. With `dry_run`, host
 * side effects (@FILE reads, lora-dir stat, api-key-env getenv) are skipped. */
int parse(const std::string& text, const std::string& origin, FleetConfig* out,
          bool dry_run = false);

/* The YAML equivalent of a command line, for the message that refuses the removed flags: the
 * flags as one model named after the container, server and memory keys at their levels. A word
 * that is not an option is kept as a model key, so loading the result refuses it by name. */
std::string yaml_from_args(int argc, char** argv);

/* A name a request may give as `model` (a model id or alias): not empty, and no ':' (reserved for
 * base:adapter), whitespace or control character. */
bool valid_name(const std::string& n);

/* The option keys a level holds ("server" or "memory"), without the fleet's own keys. */
std::vector<std::string> level_keys(const std::string& level);

/* The key reference `radiance --help` prints: the levels, then every key with its argument and
 * help, grouped by level. */
void print_reference(FILE* to);

/* Durations: "250ms", "30s", "30m", "2h"; a bare number is seconds. False on anything else. */
bool parse_duration_ms(const std::string& s, int64_t* out_ms);

}  // namespace rad::fleet
