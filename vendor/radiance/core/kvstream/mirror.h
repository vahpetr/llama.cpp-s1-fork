/* mirror.h -- a streamed group's host mirror and residency maps (docs/KV-STREAMING.md §4.1).
 *
 * A streamed group's device pool backs a resident window, not its context. Every block lives in a
 * pinned host mirror laid out layer-major and block-indexed like the pool, and a device residency
 * map gives each block's ring slot (-1 when absent). KVStreamStore owns the window caps, the
 * mirrors, the maps and their sizing, so mem/kv.{h,cpp} keeps one member and one call per method.
 * Only init() touches a device: it fills the maps on the stream it is given.
 */
#pragma once
#include "mem/pools.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <vector>

namespace rad {

struct KVGroupPlan;

/* What the streamed groups need, before anything is taken: `host_bytes` of pinned mirror (each rank
 * its own shard) and `map_bytes` of residency map, reverse map, slot state and control block, all
 * taken from the KV pool itself and budgeted with it. Valid between plan_groups() and carve(). */
struct KVStreamCost {
    int64_t groups     = 0;
    int64_t host_bytes = 0;
    int64_t map_bytes  = 0;
};

/* The resolve's counters for the metrics; zeros on a server that does not stream. */
struct KVStreamStats {
    int64_t  resident_blocks = 0;
    uint64_t misses = 0;        /* blocks placed in the ring by resolve launches */
    uint64_t bytes_in = 0;      /* bytes those placements copied from the host mirror */
};

/* Bytes of one streamed group's maps: the residency map (one entry a block, per layer), the
 * ring's reverse map and slot state (per layer), and the shared control block. */
int64_t kvstream_map_bytes(int64_t blocks, int64_t slots, int64_t layers);

/* The streamed groups' state by group handle: window caps, mirrors, maps and the resolve's
 * counters. A group's Map is the ABI's RadKVStream, so the run phase reads the fields alloc()
 * fills. Empty on a manager that does not stream. */
class KVStreamStore {
public:
    using Map = RadKVStream;

    KVStreamStore() {
        for (auto& x : cov_gate_)  x.store(0, std::memory_order_relaxed);
        for (auto& x : cov_ident_) x.store(1, std::memory_order_relaxed);
        for (auto& x : cov_pr_)    x.store(0, std::memory_order_relaxed);
    }
    ~KVStreamStore();

    /* The tokens of `group`'s context its device pool backs; 0 (the default) is all of it. Only the
     * named group: its neighbours (an indexer's block keys, read over the whole history) stay
     * resident. */
    void cap(int32_t group, int64_t tokens);

    /* Whether cap() narrowed `group` to a window: its block ids run over the context and only
     * `n_slots` of them are in device memory. */
    bool windowed(int32_t group) const;

    /* The window in whole blocks; at least one, since a pool that holds nothing cannot run. */
    int64_t resident_blocks(const KVGroupPlan& p) const;

    /* Blocks the group's ids run over (kvstream_id_blocks): its context, or the host token budget
     * when that is smaller. A block table is pitched for one sequence's context whatever this is;
     * the ids it names are below it. Also the dense-read floor of a streamed group's sibling
     * (kvstream/carve.h), so both run out at the same token count. */
    int64_t context_blocks(const KVGroupPlan& p, int64_t max_ctx, int64_t max_seqs) const;

    /* --kv-host-tokens: the tokens every sequence together keeps in the streamed groups' mirrors
     * (and in the dense-read floor beside them); 0, the default, is every sequence at full length.
     * Set by KVManager::plan_groups. */
    void    set_host_tokens(int64_t tokens) { host_tokens_ = tokens > 0 ? tokens : 0; }
    int64_t host_tokens() const { return host_tokens_; }

    void set_map(int32_t group, const Map& m);
    const Map* map(int32_t group) const;

    /* The ABI view of a streamed group, or null for a resident one. Its addresses are fixed from
     * bring-up, which lets a recorded pass that reads it replay. */
    const RadKVStream* view(const KVGroupPlan* p, int32_t group) const;

    KVStreamCost  cost(const std::vector<KVGroupPlan>& plans, int64_t max_ctx, int64_t max_seqs) const;

    /* Take the mirror and the maps for every streamed group. Call after plan_groups() and before
     * carve(), which refuses a streamed group with no map and whose paged split must see the maps'
     * bytes gone. The mirror is zeroed: a block nothing has written yet is still read on a miss.
     * The maps are filled by init() after the carve backs the pool. On failure the mirrors taken
     * so far are released. */
    int  alloc(const std::vector<KVGroupPlan>& plans, int64_t max_ctx, int64_t max_seqs,
               MemAllocator& host_alloc, Pool& kv_pool);

    /* Fill the maps as a resolve expects them: `res` and `slot_block` -1, `slot_state` and `ctl`
     * zero. Call after carve(), then sync `s` before the first pass. */
    int  init(const std::vector<KVGroupPlan>& plans, RadStream s);

    /* Free the mirrors; the maps go with the KV pool. Safe twice and after a failed bring-up. */
    void release(MemAllocator& host_alloc);

    KVStreamStats stats(const std::vector<KVGroupPlan>& plans) const;

    /* Covered mode (docs/KV-STREAMING.md §3.10), per-group host verdicts: gate (opened by an
     * identity hand-off fill, closed when a trunk stage pass builds or a draft stage pass runs),
     * identity latch (broken by a past-ring resolve with misses, healed by an identity hand-off),
     * and per-step-parity past-ring observation (ordered against look-ahead build). */
    void set_covered_gate(int32_t group, bool open) const;
    bool covered_gate(int32_t group) const;
    bool identity_intact(int32_t group) const;
    void reset_identity(int32_t group) const;
    void note_stream_past_ring(int32_t group, int step_parity, bool past) const;
    bool stream_past_ring(int32_t group, int step_parity) const;
    void break_identity(int32_t group);

    /* Charged by the engine, which reads the resolve's counters where a step has drained. Atomic
     * (relaxed): stats() is also read by the dashboard's snapshot on an HTTP thread while a step
     * may be in flight; only the values carry meaning, not their order. */
    void note_traffic(int64_t misses, int64_t bytes) {
        if (misses > 0) misses_.fetch_add((uint64_t)misses, std::memory_order_relaxed);
        if (bytes  > 0) bytes_in_.fetch_add((uint64_t)bytes, std::memory_order_relaxed);
    }

private:
    std::vector<int64_t>  resident_tokens_;   /* by group handle: its pool's depth in tokens */
    int64_t               host_tokens_ = 0;   /* set_host_tokens(); 0 is no budget */
    std::vector<Map>      maps_;              /* set_map(), by group handle */
    MemAllocator*         host_alloc_ = nullptr; /* allocator that backed maps_[].host */
    std::atomic<uint64_t> misses_{0};         /* note_traffic() */
    std::atomic<uint64_t> bytes_in_{0};
    static constexpr size_t kCovMaxGroups = 32;
    mutable std::array<std::atomic<uint8_t>, kCovMaxGroups>     cov_gate_;  /* by group handle: 1 after identity hand-off fill */
    mutable std::array<std::atomic<uint8_t>, kCovMaxGroups>     cov_ident_; /* by group handle: 1 while ring identity intact */
    mutable std::array<std::atomic<uint8_t>, kCovMaxGroups * 2> cov_pr_;    /* [group*2 + (step&1)]: 1 when step went past ring */
};

}  /* namespace rad */
