/* mover.h -- residency and the mover: where every weight unit lives and how it moves.
 *
 * Three storage tiers, one address space of slots:
 *
 *   VRAM slab: fixed-stride slots per weight class. Slots within a class are interchangeable, so
 *   a promotion is an integer swap rather than an allocation, and the slab never fragments.
 *
 *   Pinned host pool, same stride. The card reads a non-resident expert from it zero-copy
 *   inside the GEMM. It is owned here, not read through the container's mmap, because under
 *   memory pressure the kernel's paging makes decode reads several times slower, and
 *   MADV_WILLNEED makes it worse.
 *
 *   File tier: O_DIRECT reads into pinned buffers, with predictable latency and no page-cache
 *   copy. No buffered fallback: a tier whose latency depends on the page cache cannot be budgeted.
 *
 * ---- Transfers never synchronise the host ----------------------------------------------------
 *
 * The mover runs on its own stream and the compute stream waits on its events (rad_event_wait,
 * never rad_event_sync), so placement changes without serialising the step. The lead gate is a
 * host wait on how far the host runs ahead, not on a transfer (MoverConfig::max_lead_dispatches).
 *
 * ---- Shadow slots and quarantine -------------------------------------------------------------
 *
 * A promotion copies into a shadow slot (allocated, holding nothing) and only then publishes the
 * new pointer, so a slot is never overwritten while a kernel may read it. Getting this order
 * wrong does not crash; it produces fluent output that differs from run to run.
 *
 * A freed slot goes into quarantine, because kernels issued in earlier layers still name it. The
 * barrier is an event recorded on the compute stream after the publish; when it signals, every
 * launch that could name the slot has retired.
 */
#pragma once
#include "../device/device.h"
#include "../device/directio.h"
#include "../mem/pools.h"
#include "heat.h"
#include "planner.h"
#include "residency_iface.h"

#include <algorithm>
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rad {

/* ------------------------------------------------------------------ slot bookkeeping */
/* Free-list bookkeeping for the VRAM slab and the pinned host pool. Pure host state, testable
 * without a card.
 *
 * Slots are numbered in segments laid end to end. Segment 0 is the budgeted range; each later
 * one is memory another pool lends (KV cache blocks, the arena's top). Each segment has its own
 * target, below which slots may be handed out, because lenders reclaim independently.
 *
 * The lowest free slot goes first, so occupied slots pack toward a segment's bottom and its top
 * can be returned; a LIFO would keep handing out high slots. `live` is how far a segment's slots
 * exist and `target` how far they should: a shrink lowers `live` only past unheld slots, so it
 * never evicts.
 *
 * The free list is rebuilt from the held flags whenever a target moves; one carried across a
 * shrink and regrow would lose slots freed above the target. take() and add_free() stay heap
 * operations.
 */
class SlotPool {
public:
    /* Segment 0 starts with `n_live` slots, all held (the plan's resident set) until add_free()
     * releases them. `n_cap` is how far segment 0 may grow into address space the caller has
     * reserved and backs on demand; the default is no growth. */
    void init(int64_t n_live, int64_t stride, int64_t n_cap = -1) {
        stride_ = stride;
        n_ = n_cap > n_live ? n_cap : n_live;
        segs_.assign(1, Seg{ 0, n_, n_live > 0 ? n_live : 0, n_live > 0 ? n_live : 0 });
        free_.clear();
        held_.assign((size_t)(n_ > 0 ? n_ : 0), 1);
        n_usable_ = 0;
        n_held_ = n_live > 0 ? n_live : 0;
    }
    /* A segment of `n_slots` after every existing one, covering nothing and holding nothing until
     * a target reaches into it. Returns its index; slot numbers in it start at seg_lo(index). */
    int add_segment(int64_t n_slots) {
        if (n_slots < 0) n_slots = 0;
        segs_.push_back(Seg{ n_, n_ + n_slots, n_, n_ });
        held_.resize((size_t)(n_ + n_slots), 1);
        n_ += n_slots;
        return (int)segs_.size() - 1;
    }
    int64_t seg_lo(int k) const { return segs_[(size_t)k].lo; }

    void add_free(int64_t slot) {
        if (slot < 0 || slot >= n_) return;
        if (!held_[(size_t)slot]) return;
        held_[(size_t)slot] = 0;
        --n_held_;
        Seg& g = segs_[(size_t)seg_of(slot)];
        if (slot < g.target) push(slot);
        else settle(g);
    }
    bool empty() const { return n_usable_ == 0; }
    /* How many slots exist, over every segment. */
    int64_t size() const {
        int64_t n = 0;
        for (const Seg& g : segs_) n += g.live - g.lo;
        return n;
    }
    int64_t capacity() const { return n_; }
    int64_t stride() const { return stride_; }
    int64_t n_free() const { return n_usable_; }
    /* Slots in use: a resident unit, a staged one, or a copy in flight. Fill and drain decide
     * against this, because the working slots must stay free whatever the target is. */
    int64_t held() const { return n_held_; }
    /* Where segment `k`'s covered slots end, as a slot number. */
    int64_t target(int k = 0) const { return segs_[(size_t)k].target; }
    /* Whether `slot` is below its segment's target, i.e. may be handed out. */
    bool covered(int64_t slot) const {
        if (slot < 0 || slot >= n_) return false;
        return slot < segs_[(size_t)seg_of(slot)].target;
    }
    /* The lowest free covered slot, or -1. Starvation is the normal steady state: callers retry
     * on a later dispatch rather than treat -1 as an error. */
    int64_t take() {
        while (!free_.empty()) {
            std::pop_heap(free_.begin(), free_.end(), std::greater<int64_t>());
            const int64_t s = free_.back();
            free_.pop_back();
            if (!covered(s) || held_[(size_t)s]) continue;
            held_[(size_t)s] = 1;
            ++n_held_;
            --n_usable_;
            return s;
        }
        return -1;
    }

    /* Sets where segment `k`'s covered slots end, as a slot number inside it. Growing is
     * immediate (the caller has already backed the memory). Shrinking lowers `live` only past
     * slots nothing holds; the rest follows as those are released. */
    void set_target(int64_t target) { set_target(0, target); }
    void set_target(int k, int64_t target) {
        Seg& g = segs_[(size_t)k];
        g.target = target < g.lo ? g.lo : (target > g.hi ? g.hi : target);
        /* Nothing holds a slot at or past `live` (take() hands out only covered slots and `live`
         * never falls past a held one), so a set flag there only means the slot never existed. */
        for (int64_t s = g.live; s < g.target; ++s) held_[(size_t)s] = 0;
        if (g.target > g.live) g.live = g.target;
        else settle(g);
        rebuild();
    }

    /* take(), restricted to slots >= `lo`. Free slots below `lo` stay listed; there are at most
     * the working slots of them, so this is a few heap operations. */
    int64_t take_at_least(int64_t lo) {
        std::vector<int64_t> keep;
        int64_t got = -1;
        while (!free_.empty()) {
            std::pop_heap(free_.begin(), free_.end(), std::greater<int64_t>());
            const int64_t s = free_.back();
            free_.pop_back();
            if (!covered(s) || held_[(size_t)s]) continue;   /* never a slot to hand out */
            if (s < lo) { keep.push_back(s); continue; }
            held_[(size_t)s] = 1;
            ++n_held_;
            --n_usable_;
            got = s;
            break;
        }
        for (int64_t s : keep) {
            free_.push_back(s);
            std::push_heap(free_.begin(), free_.end(), std::greater<int64_t>());
        }
        return got;
    }
    /* take(), restricted to the lowest free slot `want` accepts, or -1. A linear scan; the free
     * list holds only slots passing through a swap, a few dozen. */
    template <class Want> int64_t take_where(Want want) {
        size_t best = free_.size();
        for (size_t i = 0; i < free_.size(); ++i) {
            const int64_t s = free_[i];
            if (!covered(s) || held_[(size_t)s] || !want(s)) continue;
            if (best == free_.size() || s < free_[best]) best = i;
        }
        if (best == free_.size()) return -1;
        const int64_t s = free_[best];
        const int64_t moved = free_.back();
        free_.pop_back();
        if (best < free_.size()) {
            free_[best] = moved;
            size_t idx = best;
            while (idx > 0) {
                const size_t parent = (idx - 1) >> 1;
                if (free_[idx] < free_[parent]) {
                    std::swap(free_[idx], free_[parent]);
                    idx = parent;
                } else {
                    break;
                }
            }
            const size_t sz = free_.size();
            for (;;) {
                const size_t left = (idx << 1) + 1;
                if (left >= sz) break;
                size_t small = left;
                const size_t right = left + 1;
                if (right < sz && free_[right] < free_[left]) small = right;
                if (free_[small] < free_[idx]) {
                    std::swap(free_[idx], free_[small]);
                    idx = small;
                } else {
                    break;
                }
            }
        }
        held_[(size_t)s] = 1;
        ++n_held_;
        --n_usable_;
        return s;
    }
    /* The highest held slot of segment `k` (a unit, a copy in flight, a quarantined slot), or
     * -1. Scans down from `live`. */
    int64_t top_held(int k = 0) const {
        const Seg& g = segs_[(size_t)k];
        for (int64_t s = g.live; s-- > g.lo;)
            if (held_[(size_t)s]) return s;
        return -1;
    }
    /* How many existing slots at or past `from` something holds, over every segment. */
    int64_t held_from(int64_t from) const {
        int64_t k = 0;
        for (const Seg& g : segs_)
            for (int64_t s = std::max(g.lo, from); s < g.live; ++s) k += held_[(size_t)s];
        return k;
    }
    int seg_at(int64_t slot) const { return seg_of(slot); }
    int n_segments() const { return (int)segs_.size(); }
    int64_t seg_n(int k) const { return segs_[(size_t)k].hi - segs_[(size_t)k].lo; }
    int64_t seg_held(int k) const {
        const Seg& g = segs_[(size_t)k];
        int64_t n = 0;
        for (int64_t s = g.lo; s < g.live; ++s) n += held_[(size_t)s];
        return n;
    }
    int64_t seg_free(int k) const {
        const Seg& g = segs_[(size_t)k];
        int64_t n = 0;
        for (int64_t s = g.lo; s < g.target; ++s) n += !held_[(size_t)s];
        return n;
    }
    bool seg_idle(int k) const {
        const Seg& g = segs_[(size_t)k];
        for (int64_t s = g.lo; s < g.live; ++s)
            if (held_[(size_t)s]) return false;
        return true;
    }

private:
    struct Seg { int64_t lo, hi, target, live; };
    int seg_of(int64_t slot) const {
        for (size_t k = segs_.size(); k-- > 1;)
            if (slot >= segs_[k].lo) return (int)k;
        return 0;
    }
    void push(int64_t s) {
        free_.push_back(s);
        std::push_heap(free_.begin(), free_.end(), std::greater<int64_t>());
        ++n_usable_;
    }
    void settle(Seg& g) { while (g.live > g.target && !held_[(size_t)(g.live - 1)]) --g.live; }
    /* Every covered slot that nothing holds, once each. Ascending order is already a min-heap. */
    void rebuild() {
        free_.clear();
        for (const Seg& g : segs_)
            for (int64_t s = g.lo; s < g.target; ++s)
                if (!held_[(size_t)s]) free_.push_back(s);
        n_usable_ = (int64_t)free_.size();
    }

    int64_t stride_ = 0, n_ = 0, n_usable_ = 0, n_held_ = 0;
    std::vector<Seg> segs_;
    std::vector<int64_t> free_;
    std::vector<uint8_t> held_;
};

/* ------------------------------------------------------------------ the file tier */
/* A thin wrapper over the device layer's DirectFile, which owns the O_DIRECT alignment rules
 * (the prefix cache reads the same way). This adds the tier's accounting: a file-tier read is a
 * blocking pread inside a dispatch, and the counters make its cost visible. */
class FileTier {
public:
    /* Opens the container `path` with O_DIRECT; refuses rather than fall back to buffered reads,
     * whose latency cannot be budgeted. */
    int  open(const std::string& path);
    bool ok() const { return f_.is_open(); }
    void close() { f_.close(); }

    /* One expert-sized read into a pinned buffer. Blocking and counted: a dispatch that meets a
     * file-tier unit stalls until the read returns. This is the cost the plan accepted by putting
     * the cold tail on disk; frequent reads call for a different plan, not a change here. */
    int  read(uint64_t offset, int64_t bytes, void* pinned_dst, int64_t dst_cap);

    /* RadFileEntry offsets are RAD_ALIGN_UNIT-aligned (rad_format.h), which is DirectFile's
     * alignment, so the mover's reads need no bounce buffer -- except the container's final unit,
     * whose bytes can end at an unaligned EOF (the MTP head layer's last expert); that read is
     * clamped to the file end and takes read_at's bounce path, which tolerates an EOF short read. */
    static int64_t direct_align(int64_t v) { return align_up(v, DirectFile::alignment()); }

private:
    DirectFile f_;
    int64_t    size_ = -1;      /* container size, cached at open */
};

/* ------------------------------------------------------------------ residency */
class Residency final : public ResidencyTable {
public:
    void init(const Program& prog);

    const WeightSlot* lookup(rad_weight w) const override {
        return (size_t)w < slot_.size() ? &slot_[w] : nullptr;
    }
    uint64_t epoch() const override { return epoch_; }
    const std::vector<rad_weight>& changes() const override { return changed_; }
    void clear_changes() override {
        for (rad_weight w : changed_) noted_[w] = 0;
        changed_.clear();
    }

    /* The only two writers; both bump the generation. publish() settles a slot; begin_transfer()
     * marks a copy into `ptr` in flight that the compute stream must wait on (`ready`). The run
     * phase memoises its wait per generation, so a new event at an old generation would be
     * skipped (residency_iface.h). */
    void publish(rad_weight w, void* ptr) { begin_transfer(w, ptr, nullptr); }
    void begin_transfer(rad_weight w, void* ptr, RadEvent ready);
    void settle(rad_weight w);

private:
    void note(rad_weight w) {
        if (noted_[w]) return;
        noted_[w] = 1;
        changed_.push_back(w);
    }

    std::vector<WeightSlot> slot_;
    uint64_t                epoch_ = 1;
    std::vector<rad_weight> changed_;
    std::vector<uint8_t>    noted_;
    std::vector<std::vector<rad_weight>> aliases_;
    std::vector<int64_t>                 alias_off_;
};

/* ------------------------------------------------------------------ configuration */
struct MoverConfig {
    /* Shadow and staging slot counts come from the plan (SlabClass::n_shadow, n_stage), which
     * budgets them; a second knob here could only cause an overrun.
     *
     * How far the host may run ahead of the cards, in layer dispatches. A freed slot recycles
     * only when its quarantine event on the compute stream signals, so the move rate is shadow
     * slots / compute queue depth; 0 (unbounded) queues a whole step and starves the mover. 2 is
     * the smallest depth that keeps slots recycling with a dispatch of issue margin. A per-step
     * gate does nothing, since one step is already the whole model's queued work. */
    int max_lead_dispatches = 2;

    /* Lent slots per slab class kept free for swaps to land in (Mover::balance). A knob rather
     * than a plan field because the planner charges nothing for them: they are KV cache memory,
     * free only while it lends. A class whose shadow slots the quarter-of-the-slab cap reduced
     * gets proportionally fewer, so a small loan is not left emptier than it is filled. */
    int turnover_slots = RAD_PLACE_TURNOVER_SLOTS;

    /* Whether the turnover slots a class keeps free follow the swaps the engine lately asked for
     * (Mover::swap_demand) instead of always being all of them, and the fewest it keeps then.
     *
     * The count above is three steps of the full move budget, needed when residency turns over
     * every step. A rank holding nearly all its experts swaps only a few units a step once warm,
     * so keeping the full turnover reserve free leaves experts in the host pool needlessly.
     * Following demand, a class keeps three steps of the recently proposed swap rate (a running
     * mean, so a single-step burst lands in the already-free slots), never fewer than
     * `turnover_floor`; the rest is filled like any other lent slot. A promotion that finds no
     * free slot takes all of them back for a while, by dropping the coldest lent units, an
     * address change (balance). Off by default, so a caller that sizes the turnover itself gets
     * what it set. */
    bool turnover_adaptive = false;
    int  turnover_floor = RAD_PLACE_SHADOW_SLOTS;

    /* Copyless-resident experts: every movable expert keeps a host copy (a pool slot) for life,
     * seeded from the slab at load if resident, so a demotion is a copyless drop -- no D2H. The
     * planner charges both the slab and the host copy. Off by default (classic overflow pool). */
    bool copyless_residents = false;

    /* Shared pinned host slots for replicated read-only encoder towers (populated by rank 0,
     * reused by ranks 1..tp-1 without allocating duplicate host memory). Keyed by the unit's
     * first weight name; values are {host_ptr, device_ptr}. Null disables sharing. */
    std::unordered_map<std::string, std::pair<const void*, const void*>>* shared_towers = nullptr;
    int  rank = 0;

    /* The container, for the file tier. Empty means no file tier; a unit planned there is then
     * an error. */
    std::string container_path;
    /* Pinned staging buffers for file-tier reads, one class stride each; the count the planner
     * charged to --host-pool-mib. */
    int stage_slots = RAD_PLACE_FILE_STAGE_SLOTS;
};

/* ------------------------------------------------------------------ the loan */
/* One stretch of another pool's VRAM that may be lent to the slab. The owner keeps it backed,
 * lends from the top down and states the loan in its own measure (tokens, for the KV cache). A
 * loan of T tokens is the top floor(T / unit_tokens) * unit_bytes bytes of every stretch. */
struct LoanStrip {
    char*   top = nullptr;       /* one past the stretch's highest byte */
    int64_t bytes = 0;           /* how far below `top` it runs */
    int64_t unit_bytes = 0;
    int64_t unit_tokens = 0;
};

struct MoverStats {
    uint64_t dispatches = 0;
    uint64_t promotions = 0, demotions = 0;
    uint64_t h2d_bytes = 0, d2h_bytes = 0;
    uint64_t prefetched = 0, prefetch_bytes = 0;
    /* Why a move did not go out: every move record busy, or a free list empty. These separate a
     * starved mover from a satisfied one. */
    uint64_t no_record = 0, starved_slab = 0, starved_pool = 0;
    uint64_t quarantined = 0;
    /* Demotions out of a lent slot that copied nothing (the unit kept its host copy). Also
     * counted in `demotions`. */
    uint64_t dropped = 0;
    /* Host copies given to budgeted victims (Mover::donor_slot); donors moved rather than
     * dropped by a recall or shrink; recalls that found no free slot for a donor. */
    uint64_t donated = 0, relocated = 0, stranded = 0;
    uint64_t ssd_reads = 0, ssd_bytes = 0;
    /* The staging leg of the same bytes: the file stager's copies from its pinned windows
     * into the VRAM staging buffer, which cross the link. Moves out of h2d_bytes so the
     * dashboard's Promotions row shows heat's churn, not the streaming it is spent on. */
    uint64_t ssd_staging_bytes = 0;
    /* The hot VRAM cache's leg: the same extents, staged into a slab slot
     * instead of the per-pass buffer because heat said the expert keeps routing. A promotion
     * the stager charges nothing extra to read for: the unit was read anyway. Pairs with
     * `ssd_staging_bytes`; together with it, the PCIe legs of `ssd_bytes`. */
    uint64_t ssd_promotions = 0, ssd_promoted_bytes = 0;
    /* The SSD tier's deposit leg: file reads whose bytes stayed in a
     * pool slot -- the kept-copy half of the split, like ssd_promoted_bytes, only one tier
     * down. Evictions stay pool_*: they relabel a cold pool unit -- native or deposited, the
     * container is ground truth for both -- back to the file tier, copyless, so they are the
     * pool's ledger, not SSD traffic. */
    uint64_t ssd_deposits = 0, ssd_deposit_bytes = 0, pool_evictions = 0;
    /* The prefill stager (stage_units). `stage_overflow`: units no buffer had room for, read in
     * place. `stage_copies`: copies issued; neighbouring pool slots go as one. */
    uint64_t stage_layers = 0, staged_units = 0, staged_bytes = 0, stage_overflow = 0;
    uint64_t stage_copies = 0;
    /* The file stager (stage_file_units), including the host time spent in preads and waiting
     * for a window's copies to drain. */
    uint64_t ssd_layers = 0, ssd_units = 0, ssd_read_bytes = 0, ssd_preads = 0;
    uint64_t ssd_read_ns = 0, ssd_wait_ns = 0;
    /* Routing-aware reads: units of experts whose routing count was zero at the layer's
     * trigger, not read (their weights are published at the zero region for the pass, and
     * nulled again with the staged units). Counted per read: a later slice of the layer's rows
     * that reads some of them counts the rest again. */
    uint64_t ssd_skipped_units = 0, ssd_skipped_bytes = 0;
    /* Two-frontier expert pool telemetry. All zero on expert_tiered / uniform models. */
    uint64_t pool_claims = 0, pool_returns = 0, pool_starved_full = 0, pool_claimed_bytes = 0;
    uint64_t pool_squeezes = 0;       /* async frontier compactions (Migrate top -> outer hole) */
    uint64_t pool_gap_bytes = 0;      /* live gauge: bytes between the two frontiers */
};

/* MoverStats as the mover counts it on its rank thread, readable from the HTTP thread (Relaxed,
 * heat.h); snapshot() is the plain copy the readers take. */
struct MoverCounters {
    Relaxed<uint64_t> dispatches, promotions, demotions, h2d_bytes, d2h_bytes, prefetched,
                      prefetch_bytes, no_record, starved_slab, starved_pool, quarantined, dropped,
                      donated, relocated, stranded, ssd_reads, ssd_bytes, stage_layers,
                      staged_units, staged_bytes, stage_overflow, stage_copies, ssd_staging_bytes,
                      ssd_promotions, ssd_promoted_bytes, ssd_deposits, ssd_deposit_bytes,
                      pool_evictions, ssd_layers, ssd_units, ssd_read_bytes, ssd_preads,
                      ssd_read_ns, ssd_wait_ns, ssd_skipped_units, ssd_skipped_bytes,
                      pool_claims, pool_returns, pool_starved_full, pool_claimed_bytes,
                      pool_squeezes, pool_gap_bytes;

    MoverStats snapshot() const {
        MoverStats s;
        s.dispatches         = dispatches;
        s.promotions         = promotions;
        s.demotions          = demotions;
        s.h2d_bytes          = h2d_bytes;
        s.d2h_bytes          = d2h_bytes;
        s.prefetched         = prefetched;
        s.prefetch_bytes     = prefetch_bytes;
        s.no_record          = no_record;
        s.starved_slab       = starved_slab;
        s.starved_pool       = starved_pool;
        s.quarantined        = quarantined;
        s.dropped            = dropped;
        s.donated            = donated;
        s.relocated          = relocated;
        s.stranded           = stranded;
        s.ssd_reads          = ssd_reads;
        s.ssd_bytes          = ssd_bytes;
        s.stage_layers       = stage_layers;
        s.staged_units       = staged_units;
        s.staged_bytes       = staged_bytes;
        s.stage_overflow     = stage_overflow;
        s.stage_copies       = stage_copies;
        s.ssd_staging_bytes  = ssd_staging_bytes;
        s.ssd_promotions     = ssd_promotions;
        s.ssd_promoted_bytes = ssd_promoted_bytes;
        s.ssd_deposits       = ssd_deposits;
        s.ssd_deposit_bytes  = ssd_deposit_bytes;
        s.pool_evictions     = pool_evictions;
        s.ssd_layers         = ssd_layers;
        s.ssd_units          = ssd_units;
        s.ssd_read_bytes     = ssd_read_bytes;
        s.ssd_preads         = ssd_preads;
        s.ssd_read_ns        = ssd_read_ns;
        s.ssd_wait_ns        = ssd_wait_ns;
        s.ssd_skipped_units  = ssd_skipped_units;
        s.ssd_skipped_bytes  = ssd_skipped_bytes;
        s.pool_claims        = pool_claims;
        s.pool_returns       = pool_returns;
        s.pool_starved_full  = pool_starved_full;
        s.pool_claimed_bytes = pool_claimed_bytes;
        s.pool_squeezes      = pool_squeezes;
        s.pool_gap_bytes     = pool_gap_bytes;
        return s;
    }
};

/* ------------------------------------------------------------------ the mover */
class Mover {
public:
    ~Mover();
    Mover() = default;
    Mover(const Mover&) = delete;
    Mover& operator=(const Mover&) = delete;

    /* Allocates every pool the plan asks for and assigns every unit a slot; the load phase fills
     * the published addresses. On RAD_E_NOMEM the log names the pool.
     *
     * Always pass `budget`: Pools already reserved the weights pool, so allocating beside it
     * spends the budget twice, and reserving from Pools::weights() keeps promotions out of KV
     * blocks (mem/pools.h). Null is the standalone-test path and logs a warning. */
    int init(const Program& prog, const Plan& plan, const MoverConfig& cfg, Pools* budget = nullptr);

    /* The compute stream this rank issues on. Transfers are ordered against it and the
     * quarantine barrier is recorded on it; without one the mover refuses to move. When `device`
     * has a prefetch DMA queue (rad_xp_supported), the mover shares the compute stream and sends
     * stage and swap copies to the DMA engine, eliminating the idle second compute queue. */
    int bind_compute_stream(RadStream s, int device = -1);
    /* The compute context's second lane, by address, since the context makes it on first use.
     * When DMA copies are active, the system-scope acquire after a landed copy goes on it too. */
    void bind_lane1(RadStream const* lane1) { lane1_ = lane1; }
    /* When DMA copies are active: sends any queued copies and makes the compute stream wait for
     * every DMA copy in flight, so a sync of the compute stream after this covers them. A no-op
     * otherwise. Every drain before memory leaves the card calls it first. */
    int drain_dma();
    /* Drops unissued queued copies, drains any DMA or stream copy already in flight, and forgets
     * the compute stream before its owner destroys it. An error means a copy may still be in
     * flight: the caller must not free memory it could reach. */
    int detach_compute();
    /* Whether copies go to the DMA engine (bound device supports a prefetch DMA queue). */
    bool dma_active() const { return mover_dma_; }
    /* Whether transfer_stream() is currently sharing the compute stream. */
    bool shares_compute_stream() const { return mover_shared_; }

    /* One-time fill of every resident movable unit's host copy from its slab slot, run after the
     * load phase has written the slabs and the compute stream is bound. Makes the resident's later
     * demotion a copyless drop (drop) instead of a D2H: all movable experts are one category, each
     * with a pool slot; residency is just whether they also hold a slab slot. */
    int seed_host_copies();

    /* The mover's stream, to be shared by any subsystem moving bytes off the critical path. Each
     * HIP stream costs a hardware queue, and on RDNA4 adding a fourth queue triggers hardware
     * time-slicing that degrades decode latency; the engine already uses three (compute, the
     * second compute lane, and this one).
     *
     * Null before init() and on a rank with nothing to move; the caller then uses its own stream.
     * The run phase issues here too, so a sharer's large copy delays transfers the compute stream
     * waits on; gate the two rather than add a queue. */
    RadStream transfer_stream() const { return mover_; }
    /* The stage lists (stage_units) are on no stream. wait_stage makes `s` wait for every one issued
     * so far that is still running; sync_transfers blocks until they and the mover's stream are
     * done, which a caller freeing memory they touch needs: a sync of transfer_stream() alone does
     * not cover them. */
    int wait_stage(RadStream s);
    int sync_transfers();

    ResidencyTable* residency() { return &res_; }
    /* For Tier::Mapped weights, which live in the container mapping the load phase holds: the
     * one address the mover does not own, recorded so the residency table stays the only record
     * of weight addresses. A mapped unit has no slab class, so nothing republishes over it. */
    void publish_mapped(rad_weight w, void* p) { res_.publish(w, p); }

    /* ---- the run phase, in the order a layer dispatch calls it -----------------------------
     *
     * begin_dispatch  retire what landed, gate the host's lead, record the ordering event
     * prefetch_to_op  release what this op has finished with, then start every transfer the
     *                 exact schedule says is due, while slots are free
     * issue           one heat proposal
     *
     * There is deliberately no end_dispatch: the quarantine barrier must be recorded downstream
     * of the previous dispatch's launches, which begin_dispatch's retire() is.
     *
     * A caller must issue as well as retire every dispatch. The pool free list starts empty, so a
     * loop that only retires promotes into the shadow slots once and never demotes; on the host
     * backend copies land within their dispatch, so this shows only on a real card. The compute
     * stream must also carry the dispatch's real work, or the quarantine barrier and the lead
     * gate are meaningless.
     *
     * In production, begin_dispatch and issue run once a step from Engine::tiering_dispatch,
     * since the mover relocates only between steps (Ctx::run_step syncs the residency table at
     * its top). prefetch_to_op is called only by tests/place_test.cpp; the
     * exact-schedule path is kept built and tested deliberately.
     */
    int begin_dispatch(int dispatch, HeatEngine* heat);
    int prefetch_to_op(int32_t op_index);
    int issue(const Swap& s, HeatEngine* heat);

    /* ---- the loan: VRAM another pool is not using ------------------------------------------
     *
     * An expert that does not fit the slab is read across the link on every step that routes to
     * it, so unused VRAM elsewhere is lent to the slab: the part of the KV cache's carve nothing
     * holds, and the part of the activation arena that steps smaller than the largest do not
     * reach. Both are addresses the lender already owns, so no allocation or mapping is involved.
     * Only the caller that arbitrates the whole card may lend.
     *
     * Each lender lends in its own measure (KV cache: tokens; arena: bytes) into its own slab
     * segment, and they move independently, so every call names its lender.
     *
     * A unit in a lent slot keeps its host copy (weights never change), so giving the slot back
     * is a change of address: a recall waits only for kernels to stop naming the slot.
     *
     * The fleet is the third lender (docs/MULTIMODEL.md §6.7): VRAM no model of the fleet holds,
     * backed into a range the engine reserved for it and given back when the fleet needs it. */

    enum Lender { kLendKV = 0, kLendArena = 1, kLendFleet = 2, kLenders = 3 };

    /* The bytes one stretch must span for lend_from to cut a slot for every unit it would carve
     * one for (each movable unit in the pinned pool), with each slot's alignment and the empty
     * top unit. Sizes a lender whose memory is reserved for the purpose. */
    int64_t lendable_bytes() const;

    /* Registers the stretches a lender may ever lend; once per lender, after its memory is
     * carved. Each stretch is cut into slots of each class's stride from the top down, so a small
     * loan covers a prefix of a large loan's slots and the deepest slot is given back first. */
    int     lend_from(int lender, const std::vector<LoanStrip>& strips);

    /* How much a lender lends, in its own measure. A target, not a transaction: newly covered
     * slots can be filled at once, while uncovered ones empty as their units drop and their
     * quarantine clears. loan_held() is how far into the lender's memory the slab still reaches;
     * the lender may not reuse those bytes until it has fallen to the loan. */
    /* Published capacity, distinct from physically backed pages and held units. A recall
     * must never turn surplus physical backing into a larger usable loan. */
    int64_t loan_offered(int lender) const {
        return lender >= 0 && lender < kLenders ? loan_[lender] : 0;
    }
    int     set_loan(int lender, int64_t amount);
    int64_t loan_held(int lender) const;
    int64_t loan(int lender) const { return loan_[lender]; }

    /* set_loan(), completed before returning: units past `amount` are dropped to their host
     * copies and both streams drained. A host wait, for when the lender needs more than it kept
     * in hand (a request larger than the cache's buffer, a step larger than the arena allows). */
    int     reclaim(int lender, int64_t amount, HeatEngine* heat);

    /* Empties the budgeted slab for a park (docs/MULTIMODEL.md §7): every unit in a budgeted slot
     * that has a host copy is published at that copy, and a hot-cache unit (the container is its
     * copy) goes back to the file tier; units with no other copy stay. Every loan must already be
     * recalled (reclaim to 0). Appends the slab's free stretches to `free_ranges`: their contents
     * need not be kept, and the heat engine fills the slots again as routing touches the units.
     * A host wait, like reclaim(). */
    int     drop_slab(HeatEngine* heat, std::vector<std::pair<const void*, int64_t>>* free_ranges);

    /* Bytes the lent slots hold, bytes the loans offer, and bytes every carved slot could hold.
     * The first two are stored because the HTTP thread reads them for the dashboard and only the
     * rank thread may walk the slot pools. */
    int64_t flex_used_bytes() const { return flex_used_.load(std::memory_order_relaxed); }
    int64_t flex_offered_bytes() const { return flex_offered_.load(std::memory_order_relaxed); }
    int64_t flex_capacity() const;
    /* The lent slots the fill leaves free for the engine to swap into
     * (MoverConfig::turnover_slots), summed over the slab classes. */
    int64_t turnover_slots() const {
        int64_t n = 0;
        for (const ClassPools& cp : pools_) n += cp.n_turn;
        for (const ByteArena* ar : arenas())
            if (ar->widest > 0) n += ar->turn_max / ar->widest;
        return n;
    }
    /* Their bytes. */
    int64_t turnover_bytes() const {
        int64_t n = 0;
        for (const ClassPools& cp : pools_) n += cp.n_turn * cp.stride;
        for (const ByteArena* ar : arenas()) n += ar->turn_max;
        return n;
    }
    /* The loan that covers every slot carved from this lender; more would sit empty. Zero when
     * nothing is carved. */
    int64_t loan_ceiling(int lender) const;

    /* Fills free lent slots and empties slots the loan no longer covers: the half-swaps the heat
     * engine never proposes, since its decisions need a victim. Every free slot past the turnover
     * slots is filled in one call, hottest units first, since an empty slot wastes VRAM every
     * step. The turnover slots stay free for the engine's swaps; filled, they would cap the move
     * rate at the shadow slots. When fewer than the working plus turnover slots are free, the
     * coldest lent units are dropped (an address change, never a copy). */
    int balance(HeatEngine* heat);

    /* retire() then balance() for an idle rank, so a loan made while idle is filled before the
     * next request. Call only while the rank thread is parked. */
    int idle_tick(HeatEngine* heat);
    /* The swaps the heat engine proposed this step (all classes), once a step before they are
     * issued: what the kept-free turnover follows under MoverConfig::turnover_adaptive, as running
     * means over about kTurnMean steps. The global mean feeds shared arenas; each ordinary slab
     * class follows its own mean. */
    void swap_demand(const std::vector<Swap>& proposed);
    /* Re-invalidate every range written by async mover copies since the last quiet drain, so a
     * concurrent dev_page_promote() that snapshotted gen mid-copy sees the post-drain write. */
    void flush_invalidations();
    /* The turnover slots kept free now, summed over the slab classes: turnover_slots(), or under
     * MoverConfig::turnover_adaptive what the demand asks for. */
    int64_t turnover_now() const {
        int64_t n = 0;
        for (const ClassPools& cp : pools_) n += cp.turn_now;
        for (const ByteArena* ar : arenas())
            if (ar->widest > 0) n += ar->turn_now / ar->widest;
        return n;
    }
    /* Each class's pinned pool as the card addresses it: [lo, hi) and the unit stride. At most `max`,
     * the classes with VRAM slab slots first: those are the movable units (the routed experts) the
     * callers (the expert prefetch, the CPU tail) look for, and a model with many static pooled
     * classes (an embedding, an encoder tower, a draft head) would otherwise fill `max` before the
     * expert class is reached.
     * For a two-frontier HostArena, each side reports only its live frontier stretch:
     *   - side 0: [dev, dev + used[0])
     *   - side 1: [dev + own_bytes - used[1], dev + own_bytes)
     * Both stretches are strictly disjoint (used[0] + used[1] <= own_bytes) and every live slot on
     * either side is an exact multiple of `stride` above its own `lo`. A side with used == 0 still
     * emits an empty range [x, x) with its stride so xprefetch sizes its ring for the widest side. */
    int pool_ranges(uint64_t* lo, uint64_t* hi, uint64_t* stride, int max) const {
        int n = 0;
        for (int pass = 0; pass < 2; ++pass)
            for (const ClassPools& cp : pools_) {
                if ((cp.slab_base != nullptr) != (pass == 0) || n >= max) continue;
                if (cp.host_arena && cp.host_arena->dev && cp.host_arena->own_bytes > 0 && cp.stride > 0) {
                    const uint64_t base = (uint64_t)(uintptr_t)cp.host_arena->dev;
                    if (cp.arena_side == 0) {
                        lo[n] = base;
                        hi[n] = base + (uint64_t)cp.host_arena->used[0];
                    } else {
                        hi[n] = base + (uint64_t)cp.host_arena->own_bytes;
                        lo[n] = hi[n] - (uint64_t)cp.host_arena->used[1];
                    }
                    stride[n] = (uint64_t)cp.stride;
                    ++n;
                } else if (cp.pool_dev && cp.stride > 0 && cp.pool.size() > 0) {
                    lo[n] = (uint64_t)(uintptr_t)cp.pool_dev;
                    hi[n] = lo[n] + (uint64_t)cp.pool.size() * (uint64_t)cp.stride;
                    stride[n] = (uint64_t)cp.stride;
                    ++n;
                }
            }
        return n;
    }
    /* Full device-addressable pinned pool extents [lo, hi) for membership-only consumers (cputail).
     * Each HostArena is emitted once covering [dev, dev + own_bytes) so moving frontiers stay inside. */
    int pool_extents(uint64_t* lo, uint64_t* hi, int max) const {
        int n = 0;
        for (const HostArena* har : host_arenas())
            if (har->dev && har->own_bytes > 0 && n < max) {
                lo[n] = (uint64_t)(uintptr_t)har->dev;
                hi[n] = lo[n] + (uint64_t)har->own_bytes;
                ++n;
            }
        for (const ClassPools& cp : pools_)
            if (!cp.host_arena && cp.pool_dev && cp.stride > 0 && cp.pool.size() > 0 && n < max) {
                lo[n] = (uint64_t)(uintptr_t)cp.pool_dev;
                hi[n] = lo[n] + (uint64_t)cp.pool.size() * (uint64_t)cp.stride;
                ++n;
            }
        return n;
    }
    /* Monotonic epoch bumped whenever a HostArena frontier moves (pool_ranges() changed). */
    uint64_t pool_ranges_epoch() const { return pool_ranges_epoch_; }

    /* Where a unit's bytes are right now, as a device-visible address, or null for a file-tier
     * unit that has not been staged. */
    void* unit_base(int32_t unit) const;

    /* ---- staging within a pass: the prefill stager (core/place/stager.h) ----------------------
     *
     * The only calls that change a unit's address within a step, and only the published one: the
     * unit stays in its pinned pool slot, and one routed layer's ops read a copy in a
     * caller-owned buffer.
     *
     * stage_units   copies each pooled unit of `units` with no slab slot and no copy in flight
     *               into `dst`, packed at the allocation unit; a unit with no room is read in
     *               place. Goes to the DMA engine behind the events in `after` (if set) and
     *               completes `done` (rad_memcpy_list_event); no stream is ordered with it, so
     *               whatever reads the copies waits on `done`. With nothing to copy it does
     *               neither, so the caller keeps `after` for its next call.
     *               Copies are published settled: the caller waits on `done` once instead of
     *               once per weight (a few hundred per layer).
     * unstage_units publishes those units at their pool slots again. The caller must already have
     *               ordered the next writer of `dst` behind every reader of the copies.
     * stage_need    the room stage_units would use with no cap, for sizing shares of a region;
     *               `largest`, if set, gets the largest unit's room.
     *
     * The span form packs into up to two stretches (a ring region that wraps is two).
     */
    struct StageSpan { char* dst; int64_t cap; };
    int  stage_units(const std::vector<int32_t>& units, char* dst, int64_t cap,
                     const std::vector<RadEvent>* after, RadEvent done, std::vector<int32_t>* staged);
    int  stage_units(const std::vector<int32_t>& units, const StageSpan* spans, int n_spans,
                     const std::vector<RadEvent>* after, RadEvent done, std::vector<int32_t>* staged);
    void unstage_units(const std::vector<int32_t>& staged);
    int64_t stage_need(const std::vector<int32_t>& units, int64_t* largest = nullptr) const;

    /* ---- routed layers read from the container: the file stager (core/place/stager.h) --------
     *
     * A file-tier unit has no address, but a grouped GEMM takes every expert's pointer at issue.
     * So before a routed layer's first expert op its file-tier units are read into a VRAM buffer
     * and published there; afterwards unstage_units publishes them as null again. The plan
     * charges the two buffers to the weights pool (Plan::file_stage_vram).
     *
     * stage_file_units  reads the file-tier units of `units` into `dst`, packed at RAD_ALIGN_UNIT
     *                   in the order given from `rd->used` on, through the pinned read windows:
     *                   container-order runs, each window drained to its destinations by one
     *                   copy list on the mover's stream while the next fills, behind `after` (if
     *                   set), with `done` recorded last. Published settled, so the compute
     *                   stream must wait on `done` before an op reads any of them; `rd->copied`
     *                   says whether there is anything to wait for (a hot-cache admission or a
     *                   pool deposit is a copy like a staged unit's). RAD_E_SCRATCH if the units
     *                   exceed `cap`. The reads block this thread. Appends to `rd`, so a second
     *                   call for another slice of the layer's rows adds what the first left out.
     *
     * Routing-aware reads: with `ecnt` (host, `n_expert` entries, the layer's per-expert routing
     * counts for the rows about to run), a unit whose expert is counted zero is not read: it goes
     * to `rd->skipped`, its weights are published at the zero region (valid memory a no-run
     * expert never reads through), and the caller nulls it again with the staged units. Null
     * `ecnt` reads every file-tier unit given.
     *
     * A read that finds the pool full relabels its coldest unit back to the file tier (see the
     * definition). Units of the `protect` layers (plan layer numbers; the one being read and any
     * whose ops are about to be issued) are never taken, whatever their counts.
     *
     * file_buffer       buffer 0 or 1 of the plan's two, or null when the plan has none. */
    struct FileRead {
        std::vector<int32_t> staged;     /* read into the layer buffer; nulled at release */
        std::vector<int32_t> skipped;    /* counted zero; published at the zero region */
        std::vector<int32_t> promoted;   /* read into hot-cache slots; they keep that address */
        int64_t used = 0;                /* bytes of the buffer the staged units take */
        bool    copied = false;          /* `done` is behind copies an op will read */
        void clear() {
            staged.clear(); skipped.clear(); promoted.clear();
            used = 0;
            copied = false;
        }
    };
    int   stage_file_units(const std::vector<int32_t>& units, char* dst, int64_t cap,
                           RadEvent after, RadEvent done, FileRead* rd,
                           const int32_t* ecnt = nullptr, int32_t n_expert = 0,
                           const int32_t* protect = nullptr, int n_protect = 0,
                           bool allow_deposit = true);
    char* file_buffer(int i) const {
        return (file_vram_ && (i == 0 || i == 1)) ? file_vram_ + i * file_buf_bytes_ : nullptr;
    }
    int64_t file_buffer_bytes() const { return file_vram_ ? file_buf_bytes_ : 0; }
    /* Whether any of `units` is on the file tier now (no slab slot, no pool slot): a layer with
     * none has nothing to read, and its trigger skips the read and the drain it would cost. */
    bool  on_file_tier(const std::vector<int32_t>& units) const;
    /* Whether `ecnt` (as stage_file_units takes it) routes any of `units`. */
    bool  routes_any(const std::vector<int32_t>& units, const int32_t* ecnt, int32_t n_expert) const;
    /* The units the file stager reads back when they are on the file tier: every routed unit the
     * plan put there, plus `more` (pooled and resident ones it also covers). Only a covered unit
     * may be relabelled back to the file tier to make room for a deposit, since nothing else
     * would ever read it again. Called once, at the stager's bring-up. */
    void  cover_file_units(const std::vector<int32_t>& more);

    /* ---- dense layers staged into the two-slot slab ring: LayerStager (core/place/stager.h) --
     *
     * Reserves `sc.n_stage` fixed slab slots out of `cp.slab` for exclusive LayerStager use so
     * dynamic placement can never hand them out to another unit, then copies a dense
     * Site::DeviceStaged unit from HostPinned, HostPageable, or Tier::SSD into the reserved ring
     * slot (`slab_slot` modulo `layer_stage_slots.size()`) behind `after`, records `done`, and
     * publishes settled. `republish(unit)` restores the unit's home address (pool_dev, pageable_,
     * or null for SSD) without Move::Kind::Release quarantine polling. */
    int   reserve_layer_stage(int32_t klass);
    int   stage_layer_unit(int32_t unit, int64_t slab_slot, RadEvent after, RadEvent done);
    void  republish(int32_t unit);
    /* --vision-tower-placement disk: where a disk tower unit's bytes are this moment (one pinned
     * buffer every rank reads zero-copy), or nowhere. The unit has no slot of its own. */
    void  set_tower_address(int32_t unit, const void* host, const void* dev);

    /* A snapshot by value: the counters are atomics read while the rank thread writes them. */
    MoverStats stats() const { return stats_.snapshot(); }
    std::string report() const;

private:
    /* One in-flight relocation: Free -> Copying -> Published -> Quarantine -> Free. Transfers
     * are asynchronous; every transition is made by the dispatch thread at a layer boundary. No
     * mutex on the read side (it is on every layer's critical path) and no background thread,
     * which would make placement depend on host timing. */
    struct Move {
        enum class State { Free, Copying, Published, Quarantine };
        /* Promote/Demote: the heat engine's swaps. Stage: the exact prefetch copying an offloaded
         * unit into a slot; Release: that slot returned after its last use this step. Drop: a
         * unit in a lent slot back to its kept host copy. Release and Drop copy nothing but still
         * need the quarantine, which guards issued kernels, not bytes in flight. Migrate: a donor
         * (Mover::donor_slot) from an uncovered lent slot (`slab_slot`) to a free budgeted one
         * (`to_slot`). */
        enum class Kind { Promote, Demote, Stage, Release, Drop, Migrate, Admit, Evict, Deposit, HostMigrate };
        State    state = State::Free;
        Kind     kind = Kind::Promote;
        int32_t  unit = -1;
        int64_t  slab_slot = -1;
        int64_t  pool_slot = -1;
        int64_t  to_slot = -1;
        RadEvent ev = nullptr;

        void clear() {
            state = State::Free;
            unit = -1;
            slab_slot = pool_slot = to_slot = -1;
        }
        /* Whether the move hands `slab_slot` back once its quarantine clears. An Admit keeps
         * its slot: the unit becomes the slot's resident. */
        bool frees_slab() const { return kind != Kind::Promote && kind != Kind::Stage &&
                                          kind != Kind::Admit && kind != Kind::Deposit &&
                                          kind != Kind::HostMigrate; }
    };

    struct UnitState {
        Tier    tier = Tier::VRAM;
        Site    site = Site::Device;
        int64_t slab_slot = -1;      /* index into class slab, or -1 */
        int64_t pool_slot = -1;      /* index into class host pool, or -1 */
        int64_t static_off = -1;     /* byte offset into the static VRAM region, or -1 */
        int32_t klass = -1;
        int64_t bytes = 0;
        /* Admitted into the hot VRAM cache: read from the container into a
         * slab slot and left there. Eviction is bookkeeping (kind Evict): re-tier to SSD, free
         * the slot, publish null — the container is ground truth. */
        bool    hot = false;
        /* Set on rank > 0 for replicated encoder-tower units pointing into rank 0's pinned
         * host pool (zero-copy read across all GPUs in UVA, never moved or freed here). */
        const void* shared_host = nullptr;
        const void* shared_dev  = nullptr;
    };

    /* Two-frontier opposing-ends arena: two expert size classes pack inward from
     * opposite edges of one contiguous VRAM block (`base`, `own_bytes`):
     *   - side 0 (smaller stride, e.g. 3-bit) grows right from `base`
     *   - side 1 (larger stride, e.g. 4-bit) grows left from `base + own_bytes`
     * The contiguous region between the two frontiers is ONE shared middle buffer (`gap()`),
     * serving both classes as a shared shadow runway (`mid_shadow`). Neither side has an
     * artificial resident floor lock (`n_floor = n_stage`), so boundaries float dynamically
     * with cross-class heat. Lent KV/arena strips are permanently registered in `lend` and
     * gated dynamically by `need <= loan[lender]` (never destroyed on recall). */
    struct ByteArena {
        char*   base = nullptr;
        int64_t own_bytes = 0;     /* budgeted VRAM owned by this arena */
        int64_t seg_bytes = 0;     /* low-waste lent-strip granularity */
        int64_t widest = 0;        /* larger of the two class strides */
        int64_t mid_shadow = 0;    /* shared shadow runway target (held once for both classes) */
        int64_t turn_max = 0;      /* max shared turnover bytes (adaptive on top of mid_shadow) */
        int64_t turn_now = 0;      /* current shared turnover bytes */
        int64_t used[2] = {0, 0};  /* bytes under each side's frontier */
        int     klass[2] = {-1, -1}; /* Mover::pools_ indices of side 0 and side 1 */

        int64_t gap() const { return own_bytes - used[0] - used[1]; }

        struct Lend {
            char*   base = nullptr;
            int     lender = 0;
            int64_t need = 0;      /* loan amount in lender's measure covering this strip */
            int64_t bytes = 0;     /* strip width (seg_bytes on large stretches, widest/small on remainders) */
            bool    held = false;  /* currently claimed into a class's SlotPool segment */
        };
        std::vector<Lend> lend;

        char* strip_ptr(int64_t s) const { return lend[(size_t)s].base; }
        int64_t lend_segment(char* p, int lender, int64_t need, int64_t bytes) {
            lend.push_back(Lend{ p, lender, need, bytes, false });
            return (int64_t)lend.size() - 1;
        }
        /* Lowest-need covered free strip fitting at least `min_bytes` (safest from recall first), or -1. */
        int64_t claim_free(const int64_t* loan, int64_t min_bytes) {
            int64_t best = -1;
            for (size_t i = 0; i < lend.size(); ++i) {
                const Lend& l = lend[i];
                if (l.held || l.need > loan[l.lender] || l.bytes < min_bytes) continue;
                if (best < 0 || l.need < lend[(size_t)best].need ||
                    (l.need == lend[(size_t)best].need && l.bytes > lend[(size_t)best].bytes))
                    best = (int64_t)i;
            }
            if (best >= 0) lend[(size_t)best].held = true;
            return best;
        }
        void release(int64_t s) {
            if (s >= 0 && (size_t)s < lend.size()) lend[(size_t)s].held = false;
        }
        int64_t lent_free_bytes(const int64_t* loan) const {
            int64_t b = 0;
            for (const Lend& l : lend)
                if (!l.held && l.need <= loan[l.lender]) b += l.bytes;
            return b;
        }
        int64_t lent_held_max(int lender) const {
            int64_t t = 0;
            for (const Lend& l : lend)
                if (l.held && l.lender == lender) t = std::max(t, l.need);
            return t;
        }
        int64_t lent_ceiling(int lender) const {
            int64_t t = 0;
            for (const Lend& l : lend)
                if (l.lender == lender) t = std::max(t, l.need);
            return t;
        }
        int64_t lent_used_bytes() const {
            int64_t b = 0;
            for (const Lend& l : lend) if (l.held) b += l.bytes;
            return b;
        }
        int64_t lent_offered_bytes(const int64_t* loan) const {
            int64_t b = 0;
            for (const Lend& l : lend) if (l.need <= loan[l.lender]) b += l.bytes;
            return b;
        }
        int64_t lent_total_capacity() const {
            int64_t b = 0;
            for (const Lend& l : lend) b += l.bytes;
            return b;
        }
    };

    /* Symmetric two-frontier pinned host arena for pooled classes: side 0 packs left-to-right
     * from `base`, side 1 packs right-to-left from `base + own_bytes`, so host bytes freed by
     * promotions of one size class immediately serve demotions of the other without starvation. */
    struct HostArena {
        char*   base = nullptr;
        char*   dev = nullptr;
        int64_t own_bytes = 0;
        int64_t widest = 0;
        int64_t used[2] = {0, 0};
        int     klass[2] = {-1, -1};
        int64_t gap() const { return own_bytes - used[0] - used[1]; }
    };

    /* One weight class's memory. Budgeted slots sit at a fixed stride from one base in the
     * weights pool (or from one edge of `arena` when pooled). Flex slots after them are lent
     * addresses scattered over another pool's memory, so only slot_ptr() can resolve a slot index. */
    struct ClassPools {
        SlotPool slab, pool;
        std::shared_ptr<ByteArena> arena;
        std::shared_ptr<HostArena> host_arena;
        int      arena_side = -1;      /* 0: left-to-right; 1: right-to-left */
        int64_t  own_cap = 0;          /* segment 0 slot capacity (`own_bytes / stride`) */
        int64_t  n_own = 0;            /* current frontier (segment 0 target) */
        int64_t  n_floor = 0;          /* min frontier (n_stage only; residents float freely) */
        int64_t  pool_own_cap = 0;     /* host_arena slot capacity (`host_arena->own_bytes / stride`) */
        int64_t  p_own = 0;            /* current host frontier (pool segment 0 target) */
        std::vector<int64_t> strip_idx;/* per slab segment >= 1: index into arena->lend, or -1 */
        void*    slab_base = nullptr;
        void*    pool_base = nullptr;
        void*    pool_dev = nullptr;   /* the pinned pool as the device addresses it */
        int64_t  stride = 0;
        int64_t  n_fixed = 0;          /* slots in the budgeted range; the flex ones start here */
        int64_t  n_work = 0;           /* shadow + staging: free slots the mover needs to move at all */
        int64_t  n_turn = 0;           /* lent slots kept free past those: the fill stops short
                                        * of them and balance() drops lent units to rebuild them
                                        * (MoverConfig::turnover_slots) */
        int64_t  turn_now = 0;         /* of n_turn, the slots kept free now: all of them, or
                                        * what the recent swaps ask for (swap_demand) */
        int64_t  n_donated = 0;        /* units in lent slots that gave their host copy away
                                        * (Mover::donor_slot); at most n_turn of them */
        std::vector<char*>   flex_ptr;
        /* Fixed slab slots reserved exclusively for LayerStager (never in `slab`'s free list). */
        std::vector<int64_t> layer_stage_slots;
        /* One slab segment per lender that carved slots for this class. `need[i]` is the loan,
         * in the lender's measure, that covers the segment's i-th slot; ascending. */
        struct Lent { int lender = 0; int seg = -1; int64_t first = 0; std::vector<int64_t> need; };
        std::vector<Lent>    lent;
        /* Units can sit past the loan only after a shrink, since nothing is placed in an
         * uncovered slot. Set on a shrink; cleared by a balance() sweep that removed them all. */
        bool     strand_check = true;

        char* slot_ptr(int64_t slot) const {
            if (arena) {
                if (slot < own_cap) {
                    return arena_side == 0
                               ? arena->base + slot * stride
                               : arena->base + arena->own_bytes - (slot + 1) * stride;
                }
                const int seg = slab.seg_at(slot);
                const int64_t sidx = (size_t)seg < strip_idx.size() ? strip_idx[(size_t)seg] : -1;
                if (sidx < 0) return nullptr;
                return arena->strip_ptr(sidx) + (slot - slab.seg_lo(seg)) * stride;
            }
            return slot < n_fixed ? (char*)slab_base + slot * stride
                                  : flex_ptr[(size_t)(slot - n_fixed)];
        }
        bool is_flex(int64_t slot) const { return arena ? (slot >= own_cap) : (slot >= n_fixed); }
        char* pool_ptr(int64_t slot) const {
            if (host_arena) {
                return arena_side == 0
                           ? host_arena->base + slot * stride
                           : host_arena->base + host_arena->own_bytes - (slot + 1) * stride;
            }
            return (char*)pool_base + slot * stride;
        }
        char* pool_dev_ptr(int64_t slot) const {
            if (host_arena) {
                return arena_side == 0
                           ? host_arena->dev + slot * stride
                           : host_arena->dev + host_arena->own_bytes - (slot + 1) * stride;
            }
            return (char*)pool_dev + slot * stride;
        }
        bool has_pool() const { return host_arena ? (host_arena->base != nullptr) : (pool_base != nullptr); }
        bool has_pool_dev() const { return host_arena ? (host_arena->dev != nullptr) : (pool_dev != nullptr); }
    };

    const Program* prog_ = nullptr;
    const Plan*    plan_ = nullptr;
    MoverConfig    cfg_;
    Residency      res_;
    MoverCounters  stats_;
    /* The heat engine of the dispatch in flight, bound by begin_dispatch: the file stager's
     * admission test (which units read into the hot cache) runs between dispatches on this
     * same thread. Null when heat is off — no hot cache, no evictable victims. */
    HeatEngine*    heat_ = nullptr;
    Pools*         budget_ = nullptr;
    /* True only when this object called the allocator itself (the test path). A Pool
     * reservation belongs to the Pool; freeing it here would be a double free. */
    bool           owns_memory_ = false;

    RadStream mover_ = nullptr;
    RadStream compute_ = nullptr;
    /* Completed by the latest stage list, and so by all before it; null until the first. */
    RadEvent  stage_read_ = nullptr;
    std::vector<RadEvent> stage_after_;
    bool      mover_shared_ = false;   /* mover_ is compute_ (DMA mover shares compute stream) */
    /* Copies out of pinned host memory and swap copies go to the card's prefetch DMA queue
     * (dma_copy), which waits for the compute stream via a ride, overlapping compute without a
     * second compute queue parked on an unmet barrier. */
    bool      mover_dma_ = false;
    int       device_ = -1;
    RadEvent  wb_ = nullptr;           /* recorded at system scope: writes the L2 back for the engine */
    RadStream const* lane1_ = nullptr; /* the compute context's second lane, null until it has one */
    int  dma_copy(const RadCopySeg* segs, const int32_t* recs, int n);
    int  dma_batch(const RadCopySeg* segs, const int32_t* recs, int k, int* words);
    int  dma_wait_on_stream();
    RadEvent  gate_ = nullptr;          /* recorded on compute, waited on by the mover stream */
    std::vector<RadCopySeg> stage_segs_;   /* stage_units' list, kept so a layer allocates nothing */
    struct StagePick { const char* src; int32_t u; int64_t bytes, need; char* dst; };
    std::vector<StagePick>  stage_picks_;  /* the units stage_units may take, in pool order */
    int       gate_dispatch_ = -1;

    /* A dispatch's swap copies (demotions, promotions, migrations) go to the card's DMA engine
     * (flush_moves), sent at the end of balance() and before anything reads their events: as one
     * list per move completing the move's event itself on the DMA queue (dma_batch), or on a
     * backend without a DMA queue as one list with each move's event recorded after it. */
    std::vector<RadCopySeg> move_segs_;
    std::vector<int32_t>    move_recs_;
    std::vector<std::pair<const void*, int64_t>> pending_inv_;
    bool inv_overflow_ = false;
    void note_write(const void* dst, int64_t bytes);
    void queue_move_copy(void* dst, const void* src, int64_t bytes, int rec);
    int  flush_moves();
    std::vector<ClassPools> pools_;
    std::vector<UnitState>  unit_;
    std::vector<Move>       moves_;
    /* Per unit, how many records are Copying it, so unit_in_flight() needs no walk of the
     * records. The prefill stager asks about every pooled unit it stages, and the record count
     * grows with the move budget. */
    std::vector<uint16_t>   copying_;
    /* balance()'s drop candidates, (heat, unit), kept between calls so a step allocates nothing. */
    std::vector<std::pair<float, int32_t>> drop_cand_;
    /* Reusable scratch for fill() and balance_arena() Step 5 to avoid per-step associative
     * container allocations. */
    struct FillCand { float h; int32_t layer; int32_t unit; };
    std::vector<FillCand>             fill_cand_;
    std::vector<int32_t>              fill_added_;
    std::vector<std::vector<int32_t>> fill_by_layer_;
    std::vector<int32_t>              fill_layers_;
    std::vector<std::pair<int32_t, int32_t>> fill_heap_;
    /* Running means of swaps proposed a step (swap_demand), globally for shared arenas and per
     * class for ordinary slabs, and the steps left for which a promotion that found no free slab
     * slot keeps every turnover slot free. */
    float              demand_mean_ = 0.0f;
    std::vector<float> demand_mean_by_class_;
    int64_t            turn_boost_ = 0;
    static constexpr float   kTurnMean = 64.0f;
    static constexpr int64_t kTurnBoost = 512;
    /* The most slots a class's kept-free count falls by in one balance(): each slot given up is
     * a unit copied in over the link, and all of them at once would be hundreds of copies behind
     * one step. Growing is immediate (drops cost nothing). */
    static constexpr int64_t kTurnShrink = 8;
    /* donor_slot()'s candidates per class, by layer, each layer sorted coldest first (hottest at
     * the back). Ranked once per dispatch; `at` is that dispatch. */
    struct DonorRank { int at = -1; std::vector<std::vector<std::pair<float, int32_t>>> by_layer; };
    std::vector<DonorRank> donors_;
    /* Per class, the layer of the unit each pool slot held at layout. The pool is filled in unit
     * order, so a layer's pooled units start out adjacent (pool_slot_for). */
    std::vector<std::vector<int32_t>> pool_layer_;
    int32_t n_layers_ = 0;

    void*   static_vram_ = nullptr;
    int64_t static_bytes_ = 0;
    void*   pageable_ = nullptr;
    int64_t pageable_bytes_ = 0;

    FileTier file_;
    void*    stage_ = nullptr;          /* pinned staging ring for file-tier reads */
    int64_t  stage_stride_ = 0;
    int      stage_next_ = 0;

    /* The file stager's two VRAM buffers, one allocation, and the pinned windows it reads
     * through, each with the event behind the copies out of it. */
    char*    file_vram_ = nullptr;
    int64_t  file_buf_bytes_ = 0;
    char*    windows_ = nullptr;
    int      n_windows_ = 0;
    char*    zero_region_ = nullptr;     /* zeroed host ptr: freed on destroy */
    char*    zero_region_dev_ = nullptr; /* device-visible address for dummy table entries */
    int      win_next_ = 0;
    std::vector<RadEvent> win_ev_;
    std::vector<uint8_t>  win_rec_;
    /* stage_file_units' working lists, kept so a read allocates nothing once warm. A FileExt is
     * one weight's bytes: where they are in the container and where they go -- the layer
     * buffer, a hot-cache slot (`hot`, counted as ssd_promoted_bytes) or a pool slot
     * (`deposit`, counted as ssd_deposit_bytes). */
    struct FileExt {
        int64_t foff = 0, bytes = 0;
        char*   dst = nullptr;
        bool    hot = false;
        bool    deposit = false;
        int32_t relaid = -1;
        int32_t plane = -1;
    };
    struct RelayoutJob {
        rad_weight wi = 0;
        char*   dst = nullptr;
        int64_t stored_bytes = 0;
        int64_t raw_bytes = 0;
        int32_t n_sel = 0;
        bool    hot = false;
        bool    deposit = false;
        bool    touched = false;
        int32_t done_planes = 0;
        int64_t plane_bytes[RAD_ENC_MAX_PLANES] = {0};
        int64_t buf_off[RAD_ENC_MAX_PLANES] = {0};
        int64_t done_bytes[RAD_ENC_MAX_PLANES] = {0};
        const uint8_t* win_ptr[RAD_ENC_MAX_PLANES] = {nullptr};
        std::vector<uint8_t> buf;
    };
    std::vector<FileExt>     fext_;
    std::vector<RelayoutJob> frel_;
    std::vector<int64_t>    fat_;          /* the staged units' buffer offsets */
    std::vector<char*>      fbase_;        /* the hot-cache units' slot bases */
    std::vector<int32_t>    frec_;         /* move records whose copies this read issues */
    std::vector<uint8_t>    fraw_;         /* reusable scratch buffer for relayout_weight() */
    /* The file tier's cache cycle. `file_ok_`: by unit, the file stager reads it back when it is
     * on the file tier (cover_file_units). `layer_file_`: by plan layer, the bytes of its units
     * that are on the file tier or in the hot VRAM cache (which hands them back to the file tier
     * when evicted), at the stager's packing; a relabel keeps it within `file_cap_`, the stager's
     * buffer, so any read of a layer fits. */
    std::vector<uint8_t>    file_ok_;
    std::vector<int64_t>    layer_file_;
    int64_t                 file_cap_ = 0;
    /* A full pool's relabel candidates per class, ranked once per dispatch like donors_: every
     * covered pooled unit, hottest first, so the coldest is at the back. Heat does not change
     * within a dispatch, so this picks what a scan of every unit at each read would. */
    struct VictimRank { int at = -1; std::vector<std::pair<float, int32_t>> by_heat; };
    std::vector<VictimRank> victims_;
    int32_t pick_victim(int32_t klass, const int32_t* protect, int n_protect, float below);

    /* The lead gate's ring: one event a dispatch, and a host wait on the one from
     * max_lead_dispatches ago. */
    std::vector<RadEvent> lead_;
    int                   lead_next_ = 0;
    int32_t               prefetch_cursor_ = 0;
    int32_t               last_op_ = -1;
    int                   dispatch_ = 0;

    /* Each lender's loan in its own measure, and the totals the dashboard reads. */
    int64_t              loan_[kLenders] = {};
    std::atomic<int64_t> flex_used_{0};
    std::atomic<int64_t> flex_offered_{0};
    /* Where the last free record was found. Records free up roughly in the order they were
     * taken, so starting there keeps the search short when lent slots put many in flight. */
    mutable size_t       rec_cursor_ = 0;
    uint64_t             pool_ranges_epoch_ = 1;

    int  retire(HeatEngine* heat);
    int  drain_and_retire(HeatEngine* heat);
    bool stage_pending() const;
    int  class_index(const ClassPools& cp) const;
    int  check_compute() const;
    int  record_gate();
    void* reserve(const char* what, int64_t bytes, int kind);
    int  free_move_record() const;
    int  relayout_weight(rad_weight wi, const uint8_t* const* planes, void* out) const;
    int  start_stage(int32_t unit, int64_t slab_slot);
    int  resolve_stage_source(int32_t unit, const void** src_out);
    void release_slot(int32_t unit);
    bool unit_in_flight(int32_t unit) const;
    /* Whether stage_units would copy `unit`: pooled, with no slab slot and no copy in flight. */
    bool stageable(int32_t unit) const;
    /* A unit in a lent slot back to the host copy it kept. See Move::Kind::Drop. */
    int  drop(int32_t unit, HeatEngine* heat);
    /* The pool slot a demotion copies `unit` into: one its layer's units started out in, else a
     * same-layer donor's, else any free one, else any donor's; -1 when there is none. */
    int64_t pool_slot_for(int32_t unit, HeatEngine* heat);
    /* A pool slot for a budgeted victim when none is free: the host copy of a unit in a KV-lent
     * slot, which stays in VRAM without it. From a unit of `layer`, or of any layer when
     * negative; -1 when no unit may give one. Rationale at the definition. */
    int64_t donor_slot(size_t klass, int32_t layer, HeatEngine* heat);
    /* A donor out of a lent slot into a free budgeted one, if one is free: false when none is. */
    bool migrate(int32_t unit, HeatEngine* heat);
    /* One promotion out of the unit's pool slot into `slot`, which the caller has taken. */
    int  promote_to(int32_t unit, int64_t slot);
    /* Promote the hottest pooled units of one class into up to `room` free slots. */
    int  fill(size_t klass, int64_t room, HeatEngine* heat);
    /* Two-frontier arena helpers. */
    std::vector<ByteArena*> arenas() const;
    std::vector<HostArena*> host_arenas() const;
    void    publish_gap();
    int64_t slab_take(ClassPools& cp, bool allow_shadow, bool allow_flex,
                      const std::function<bool(int64_t)>& where = {});
    void    slab_give(ClassPools& cp, int64_t slot);
    int64_t pool_take(ClassPools& cp, const std::function<bool(int64_t)>& where = {});
    void    pool_give(ClassPools& cp, int64_t slot);
    bool    host_frontier_advance(ClassPools& cp);
    void    host_frontier_retreat(ClassPools& cp);
    int     compact_host_frontier(ClassPools& cp, int max_moves, HeatEngine* heat);
    bool    frontier_advance(ClassPools& cp, bool allow_shadow);
    void    frontier_retreat(ClassPools& cp);
    bool    strip_claim(ClassPools& cp);
    void    strip_release(ClassPools& cp, int64_t slot);
    int     compact_frontier(ClassPools& cp, int max_moves, HeatEngine* heat);
    int     balance_arena(ByteArena& ar, HeatEngine* heat, bool* touched);
    void    count_flex();
};

}  /* namespace rad */
