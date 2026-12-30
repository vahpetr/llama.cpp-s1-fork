/* tierexec.h -- executes KV tier transfers.
 *
 * core/mem/kvtier.h decides what moves and hands out TierJobs; this runs them. core/mem has no
 * stream and must not get one, because the design avoids host synchronisation on the step path
 * (spec §5.4). Same split as KVManager and BlockCopy.
 *
 * Nothing here waits on the host. Copies are enqueued and ordered by events:
 *   - a copy out waits on the transfer stream for everything the compute stream had been given
 *     when it was issued (including the step that wrote the blocks) and signals an event the
 *     engine polls between steps. The engine keeps building steps meanwhile and the scheduler
 *     lock is not held;
 *   - a restore in makes the compute stream wait for it, so the step reading the restored blocks
 *     runs after they land.
 *
 * Transfer shape. A paged pool is layer-major: layer l of group g owns
 * `[base + l*layer_stride, + layer_stride)` and a block in it is at
 * `block * layer_bytes_per_block()`. A logical block is thus `n_layers` fragments of a few hundred
 * bytes, too small to move one at a time. Within a layer, blocks are dense rows of a matrix, so
 * packing a set is `gather_rows` and restoring it is `scatter_rows`: one launch per (group, layer)
 * per staging batch.
 *
 * Staging layout. Device staging is `max_batch * entry_bytes`; one entry is [group][layer][fragment]
 * end to end, the replicated groups first. For a given (group, layer) the destination rows sit at
 * stride `entry_bytes` from a base in the first entry, which is `gather_rows`'s `y` pitch, so one
 * launch writes every entry's fragment in place and the host side is one strided copy per window
 * per run of consecutive arena slots.
 *
 * The host slot. Under tensor parallelism a slot holds the whole engine's entry. A group every
 * rank holds whole (rad_kv_group_replicated) is in the slot once, in one window at its front
 * that rank 0 writes and every rank reads back; the groups each rank holds a shard of follow,
 * one window per rank. slot_layout() is the one place the arithmetic lives.
 */
#pragma once
#include "device/device.h"
#include "mem/kv.h"
#include "mem/kvtier.h"
#include "plugin/registry.h"
#include "rad_core.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace rad {

class P2PParcelArena;

class TierExec {
    friend struct EngineMemoryTestAccess;
public:
    ~TierExec();
    /* `groups` is PrefixCache::entry_groups(): the group of each block an entry holds, in the
     * order of the entry's `blocks` vector (a group with blocks shorter than the entry is listed
     * once per block). The staging layout is derived from them here only.
     * `max_batch` is the staging buffer in entries, `max_copy` the most entries per copy out and
     * `max_chain` the longest restore chain; the index buffers are sized from the last two. */
    int  configure(Registry* reg, KVManager* kv, IdleTiers* tiers,
                   const std::vector<int32_t>& groups, int max_batch, int64_t max_copy,
                   int64_t max_chain, bool leader, int device, int64_t slot_off,
                   RadStream shared);

    /* One shared host slot across the ranks. `[0, rep_bytes)` is the replicated window, the
     * replicated cached groups in cached-group order; rank r's own groups follow at
     * `own_off[r]`, `own_bytes[r]` wide (uneven heads and rad_kv_group_zero make these differ).
     * `entry_bytes` is the largest rank's staging entry, rep_bytes + own_bytes, which sizes()
     * takes. Checked here: a group replicated on one rank is replicated, not zero and the same
     * width on every rank, since every rank reads the one window back; a violation stops bringup
     * with the group named (RAD_E_STATE). */
    struct SlotLayout {
        int64_t slot_bytes = 0;
        int64_t rep_bytes = 0;
        int64_t entry_bytes = 0;
        std::vector<int64_t> own_off, own_bytes;
        std::vector<std::string> replicated;   /* the replicated groups' names, for the report */
    };
    static int slot_layout(const std::vector<const KVManager*>& ranks,
                           const std::vector<int32_t>& groups, SlotLayout* out);
    void close();
    bool enabled() const { return enabled_; }
    // One chance to borrow a dedicated mover stream once compute binding
    // has settled ownership. Never replace a live or preselected stream.
    bool borrow_transfer_stream(RadStream stage, RadStream compute, RadStream lane1) {
        if (!enabled_ || !entry_bytes_ || shared_ || stream_ || own_stream_ ||
            !stage || !compute || stage == compute || stage == lane1) return false;
        shared_ = stage;
        return true;
    }
    std::string report() const { return report_; }

    /* configure()'s sizes from one entry's bytes on this rank, the longest context and the block
     * size, and the VRAM alloc_buffers() takes for them. The VRAM budget reserves device_bytes()
     * and bringup configures with sizes(), so the two cannot drift apart. */
    struct Sizes { int max_batch = 0; int64_t max_copy = 0, max_chain = 0; };
    /* `whole_copy`: a copy out may be a whole chain, as a restore is. A handoff's prefill end
     * copies a prompt out in one pass (the request's first token waits on it), where the idle
     * tiers' copies stay four batches (kBatchesPerCopy) so a promotion never waits long behind
     * one. Only the index buffers grow. */
    static Sizes   sizes(int64_t entry_bytes, int64_t max_ctx, int64_t block_size,
                         bool whole_copy = false);
    static constexpr int64_t kBatchesPerCopy = 4;
    static int64_t device_bytes(int64_t entry_bytes, int n_groups, const Sizes& s);

    /* Planning and transfer are separate for tensor parallelism. The policy describes conversations,
     * which are not sharded; the transfer is per rank, since each rank holds its own shard of every
     * block. The leader plans, every rank runs the same job list, and the leader reports once. A
     * follower consulting the policy itself would find records already pending and silently move
     * nothing, corrupting KV on one card only. */

    /* Direct GPU-to-GPU P2P posted-write push targets for disaggregated prefill export.
     * Each target names one decode rank's VRAM slab inside a P2PParcelArena. Empty `groups`
     * copies the full contiguous staging entry (symmetric TP); non-empty `groups` slices
     * each (group, layer) via 2D strided P2P writes (asymmetric TP=1 -> TP=W). */
    struct P2PPush {
        struct Group {
            int64_t pre_group_off = 0;
            int64_t pre_layer_bytes = 0;
            int64_t pre_slice_off = 0;
            int64_t dec_group_off = 0;
            int64_t dec_layer_bytes = 0;
            int64_t dec_slice_off = 0;
            int64_t slice_bytes = 0;   /* 0 => dec_layer_bytes */
            int64_t n_layers = 0;
        };
        struct Target {
            P2PParcelArena* arena = nullptr;
            int             dec_rank = 0;
            int64_t         dec_entry_bytes = 0;
            std::vector<Group> groups;
        };
        std::vector<Target> targets;
    };

    int64_t entry_bytes() const { return entry_bytes_; }

    /* ---------------- copy on idle ----------------
     *
     * Enqueues a batch of WriteBack jobs on this rank, ordered after everything `compute` had been
     * given; `copy_state` says when it has landed. One batch at a time: the engine issues the next
     * only after this one reports, so the staging and index buffers are reused without a wait. */
    int  issue_copy(std::vector<TierJob>& jobs, RadStream compute, HostArena* into = nullptr,
                    const P2PPush* p2p_out = nullptr, RadEvent compute_ev = nullptr);
    /* 1 when nothing is out or the last batch has landed, 0 while it is in flight, negative when
     * the transfer stream reported an error. Taking the answer clears it. */
    int  copy_state();
    /* copy_state after waiting for the batch to land, for a caller that needs the host copy
     * first (an eviction that would otherwise lose the entry). */
    int  wait_copy();
    /* Waits until everything this rank enqueued has landed. Used before a block is given back on a
     * failure path, where a late in-flight copy would overwrite its next owner's writes. */
    int quiesce();
    /* Waits only for the most recent issue_restore() event (ev_restore_) on this rank, without
     * blocking behind unrelated Mover or writeback transfers queued on the shared stream. */
    int quiesce_restore();

    /* ---------------- restore ----------------
     *
     * Enqueues a chain of ToDevice jobs in chain order and makes `compute` wait for them. The
     * leader chooses every block first, recalling the loan for the whole chain at once; a chain
     * the pool cannot hold is cut where the reservation ran out and the rest left unstarted.
     * `ok[i]` is whether job i was fully enqueued on this rank. */
    /* Asymmetric TP handoff (arbitrary M -> N prefill -> decode): maps each cached group of this
     * rank into one or more head sub-slices inside the producer's host slot. Null on same-TP. */
    struct SliceMap {
        int64_t pre_slot_bytes = 0;
        struct Piece {
            int64_t pre_group_off = 0;
            int64_t pre_layer_bytes = 0;
            int64_t pre_slice_off = 0;
            int64_t dec_slice_off = 0;
            int64_t bytes = 0;
        };
        struct Group {
            std::vector<Piece> pieces;
        };
        std::vector<Group> groups;       /* parallel to TierExec's cached groups (gi_) */
    };

    int  issue_restore(std::vector<TierJob>& jobs, RadStream compute, std::vector<char>* ok,
                       HostArena* from = nullptr, bool reserved = false,
                       const SliceMap* slice = nullptr,
                       const P2PParcelArena* p2p_in = nullptr, int p2p_rank = -1);
    /* Leader only: the block ids of a restore, chosen and reserved ahead of issue_restore, which
     * is then told `reserved` and takes the jobs as they stand (the ones past a cut carry no
     * ids). With the ids in hand every rank's enqueue is independent of the others, and a caller
     * may run them side by side, each on a thread of its own with its own copy of the jobs: the
     * enqueue of a long chain waits on the card's queue for most of the transfer's time, and a
     * handoff's import, which every decoding sequence waits behind, then costs one rank's wait
     * instead of the sum (Engine::handoff_import). */
    void reserve_restore(std::vector<TierJob>& jobs);
    /* Leader only: gives back what reserve_restore took, for a chain nothing was issued against
     * (so there is no queued transfer to wait for, unlike release_jobs). */
    void unreserve(std::vector<TierJob>& jobs);
    /* ---------------- a handoff's parcel (core/mem/parcel.h) ----------------
     *
     * issue_copy and issue_restore take the arena their jobs' `host_slot`s index: the tiers' own
     * when none is named, or a parcel pool's, whose slots are laid out as the tiers' are (the
     * engines at both ends compare layouts before either copies). A parcel's jobs have no record
     * in the policy, so nothing reports them: the caller keeps or releases the blocks a restore
     * reserved (release_jobs for the ones that failed), and a copy's slots are the parcel's. They
     * are not hashed under RADIANCE_DEBUG_TIER_VERIFY, which follows records.
     *
     * Leader only. Gives back the blocks of every job `ok` does not mark, once nothing this rank
     * queued against them can still land, and clears their ids. A fence that fails gives nothing
     * back and returns its status (report_pass's rule). The ids are every rank's, so the caller
     * stops the other ranks' transfers first (Engine::drain_tier_streams). */
    int  release_jobs(std::vector<TierJob>& jobs, const std::vector<char>& ok);
    /* Enqueue an async device-to-host copy on this rank's transfer stream (initializing the
     * stream on demand) and record `done_ev` after it. Used to persist P2P VRAM snapshots into
     * the decode PrefixCache checkpoint store off the TTFT critical path. */
    int  copy_d2h_async(void* host_dst, const void* dev_src, int64_t bytes, RadEvent done_ev);
    /* The tiers' slot size, which a foreign arena's must equal. */
    int64_t slot_bytes() const { return slot_bytes_; }
    /* Leader only. Gives back a failed restore's blocks and reports every job to the policy.
     * `now_ns` is the pass time; a promotion counts as a use. */
    int report_pass(std::vector<TierJob>& jobs, const std::vector<char>& ok, uint64_t now_ns);

    /* A lookup hit off-device: the job that would bring it back, or false when the entry is not
     * off-device or already has work outstanding. */
    bool plan_promote(const BlockHash& key, TierJob* out);           /* leader only */

    /* ---------------- RADIANCE_DEBUG_TIER_VERIFY, the replicated window ----------------
     *
     * A replicated group's bytes are the plugin's claim. Under the variable a follower gathers the
     * replicated groups it would otherwise leave to the leader into a pinned scratch beside the
     * copy and hashes them once landed; the engine, once every rank has landed, takes each sum
     * and has the leader compare it with the window it wrote. Off, a follower moves nothing for
     * the replicated groups. */
    bool verifying_replicated() const { return verify_ && rep_bytes_ > 0; }
    /* Follower: the sum of the replicated bytes it gathered for `key` in the last copy out, taken
     * once. False when there is none (not verifying, no replicated group, or not in that copy). */
    bool take_replicated_sum(const BlockHash& key, uint64_t* sum);
    /* Leader: compares `follower_sum` from rank `rank` with the window the slot holds for job
     * `j`; a mismatch is logged and counted (Stats::rep_mismatch). */
    bool verify_replicated(const TierJob& j, int rank, uint64_t follower_sum);

    struct Stats {
        int64_t passes = 0, jobs = 0, bytes_out = 0, bytes_in = 0;
        int64_t rep_checked = 0, rep_mismatch = 0;   /* verify_replicated's tallies */
    };
    const Stats& stats() const { return st_; }

private:
    struct GroupInfo {
        int32_t  g = -1;
        int64_t  n_layers = 0;
        int64_t  frag = 0;          /* layer_bytes_per_block() */
        int64_t  layer_stride = 0;
        int64_t  n_blocks = 0;
        void*    base = nullptr;
        int64_t  off = 0;           /* this group's start inside one entry's staging bytes */
        /* rad_kv_group_zero: no shard on this rank. Kept in place because a job's block ids are
         * one per cached group in the same order on every rank; it moves no bytes. */
        bool     zero = false;
        /* rad_kv_group_replicated: staged at the front of the entry and in the slot's replicated
         * window; a follower gathers it only to verify, and scatters it on every restore. */
        bool     replicated = false;
        Resolved gather, scatter;
    };

    /* Pre-allocates staging and index buffers at configure() time (no extra hardware queue). */
    int  alloc_buffers();
    /* Builds the events and transfer stream lazily on the first pass with a job, never at bringup
     * (creating an extra hardware queue eagerly slows decode even when nothing moves). */
    int  device_init();
    /* Frees events created by device_init(). */
    void release_events();
    /* Frees what alloc_buffers() and device_init() allocated; the stream is the caller's to drain first. */
    void release_device();
    /* Returns any reserved block ids held by `j` to `kv_` and clears `j.blocks`. */
    void release_job_blocks(TierJob& j);
    /* Whether every id this rank is about to address belongs to the cache. The kernels only bound
     * ids by the carve, [0, n_blocks), but blocks above live_blocks() are lent to the expert slab,
     * and a restore into one overwrites weights in use. That corrupts output silently, so it is
     * checked here, where the job can still be refused. */
    bool blocks_backed(const std::vector<int32_t>& blocks, const char* what);
    void warn_once(const char* what, int st);
    int  run_rows(const Resolved& r, bool scatter, const GroupInfo& gi, int64_t layer,
                  void* stage_base, const int32_t* d_idx, int64_t n_jobs);
    /* One strided copy per window per run of consecutive arena slots, `n` entries starting at job
     * `first` of `order`. To host when `out` (the replicated window from the leader only), from
     * host otherwise. */
    int  copy_runs(const std::vector<TierJob*>& order, size_t first, int64_t n, bool out,
                   const HostArena* arena, const SliceMap* slice = nullptr,
                   const P2PPush* p2p_out = nullptr,
                   const P2PParcelArena* p2p_in = nullptr, int p2p_rank = -1);
    /* Whether this rank gathers group `gi` for a copy out: its own groups always, a replicated
     * one as the leader or to verify. */
    bool gathers(const GroupInfo& gi) const {
        return !gi.zero && (!gi.replicated || leader_ || verify_rep_);
    }
    /* The hash of one entry as the slot holds it: the replicated window, then this rank's own. */
    uint64_t entry_sum(const char* slot) const;
    int  enqueue_copy(std::vector<TierJob>& jobs, RadStream compute, HostArena* into,
                      const P2PPush* p2p_out, RadEvent compute_ev);

    bool      enabled_ = false;
    bool      leader_ = false;   /* this rank chooses block ids; the others follow */
    /* The rows are a host library's (the host backend, where no device kernel serves them):
     * run_rows drains the stream before each launch. */
    bool      host_rows_ = false;
    std::atomic<bool> warned_{false};
    /* Separate from `warned_`: an unaddressable id is a broken invariant, not a transfer failure.
     * Logged once, since the pass retries the refusal every tick. */
    std::atomic<bool> warned_unbacked_{false};
    /* This rank's card. Allocations and launches use the current device, and the engine loop leaves
     * the last rank's device current, so it is set explicitly. */
    int       device_ = -1;
    /* This rank's windows of a shared host slot (SlotLayout): its own groups at `slot_off_`,
     * `own_bytes_` wide, and the replicated groups at the slot's front, `rep_bytes_` wide, which
     * only the leader writes. The staging entry is [replicated][own], entry_bytes_ in all. */
    int64_t   slot_off_ = 0;
    int64_t   slot_bytes_ = 0;   /* the whole shared slot */
    int64_t   rep_bytes_ = 0;
    int64_t   own_bytes_ = 0;
    Registry* reg_ = nullptr;
    KVManager* kv_ = nullptr;
    IdleTiers* tiers_ = nullptr;
    std::vector<GroupInfo> gi_;
    int64_t   entry_bytes_ = 0;
    int       max_batch_ = 0;
    int64_t   max_copy_ = 0;
    int64_t   max_chain_ = 0;
    void*     stage_ = nullptr;     /* device, max_batch_ * entry_bytes_ */
    /* ---- the block indices ----
     *
     * One region for the copy out and a ring of kRing for restores, pinned on the host and mirrored
     * on the device. A region may be refilled only after the upload that last read it has run. One
     * copy is out at a time, so its region is always free; several restores can be issued per step,
     * so each takes the next ring region and waits on its event (the upload kRing restores ago). */
    static constexpr int kRing = 4;
    int32_t*  idx_host_ = nullptr;  /* pinned: copy region, then kRing restore regions */
    int32_t*  idx_dev_ = nullptr;
    int64_t   copy_idx_ = 0;        /* entries a copy region holds, per group */
    int64_t   chain_idx_ = 0;       /* entries a restore region holds, per group */
    RadEvent  ring_ev_[kRing] = {};
    bool      ring_used_[kRing] = {};
    int       ring_next_ = 0;
    RadEvent  ev_compute_ = nullptr;  /* the compute stream, as a copy out found it */
    RadEvent  ev_copy_ = nullptr;     /* the last copy out, landed */
    RadEvent  ev_restore_ = nullptr;  /* the last restore, landed */
    bool      copy_out_ = false;
    /* Transfer stream. Each stream costs a hardware queue, and a fourth queue costs this card 65% of
     * its decode step, so the tier borrows the expert mover's maintenance stream
     * (Mover::transfer_stream) when there is one. `own_stream_` tells close() whether to destroy it. */
    RadStream stream_ = nullptr;
    RadStream shared_ = nullptr;
    bool      own_stream_ = false;
    std::vector<TierJob*> order_;
    std::vector<RadCopySeg> copy_segs_;
    /* ---- RADIANCE_DEBUG_TIER_VERIFY ----
     *
     * Round-trip check: hashes each entry going out and coming back and names the entry when they
     * differ, separating "the tier moved wrong bytes" from a downstream fault. A diagnostic, not a
     * guard: host hashing costs on every entry. Off unless set. The round trip is the leader's
     * (the map is keyed by an object followers do not own); a follower's part is the replicated
     * window, above. A copy out is hashed once landed (first seen by copy_state). */
    bool      verify_ = false;
    bool      verify_rep_ = false;    /* a follower gathering the replicated groups to verify */
    std::unordered_map<BlockHash, uint64_t, BlockHashHash> out_sum_;
    std::unordered_map<BlockHash, uint64_t, BlockHashHash> rep_sum_;   /* follower */
    struct VerifyNote { BlockHash key; int32_t host_slot = -1; int64_t ord = -1; };
    std::vector<VerifyNote> verify_pending_;
    char*     vrep_ = nullptr;        /* pinned, max_copy_ * rep_bytes_: a follower's gather */
    void      verify_note(const BlockHash& key, const char* slot);
    void      verify_check(const BlockHash& key, const char* slot);

    std::string report_;
    Stats     st_;
};

}  /* namespace rad */
