/* stager.h -- the prefill stager: routed layers' non-resident experts copied onto the card ahead
 * of the layers that read them.
 *
 * ---- why prefill needs it ---------------------------------------------------------------------
 *
 * An expert the slab has no room for lives in the pinned host pool, and a GEMM that routes to it
 * reads it across the link in place (Site::DeviceZeroCopy). That suits decode, which reads a few
 * experts per step from the host. A prefill chunk routes to nearly every expert of every layer, so
 * each layer's entire pooled share crosses the link inside its MoE GEMMs on the critical path while
 * the rest of the layer leaves the link idle.
 *
 * So for large enough steps the stager copies the pooled experts of the layers ahead into a VRAM
 * ring while earlier layers run, publishes the copies for each layer's ops, and publishes the host
 * addresses again once those ops are issued. The bytes are the same, so output is bit-identical.
 *
 * ---- the region --------------------------------------------------------------------------------
 *
 * One region, two layers' share of the experts the budget leaves off the card, at the top of the
 * activation arena (Program::arena_stage_off, sized by vram_budget_resolve). A step smaller than
 * the arena's full plan lends that top to the expert slab, so the region belongs to the stager
 * only in full-plan steps (the ones worth staging for). The scheduler says which, per pass
 * (set_ring).
 *
 * Under --prefill-span the ring has a second place. The full plan is sized for a spanned step,
 * and a step of one interval (a chunk that shares its step, a short prompt) runs at the level of
 * that size (Engine::probe_arena_levels). That level keeps the ring right above its own buffers,
 * so everything over it, the span's extra rows included, is lent to the slab while such steps
 * run, and the step is still staged. A pass whose ring is in the other place than the last one's
 * moves it first (rebase).
 *
 * ---- why a ring, not two buffers ---------------------------------------------------------------
 *
 * Layers leave unequal parts off the card: as KV usage grows and reclaims lent slots, late
 * layers can pool roughly twice the median layer's share. With two fixed buffers, a light layer's
 * copy finishes early and the link idles, while a heavy layer's copy delays every layer after it.
 * The ring packs each layer at its own size, so copies run ahead through light layers and heavy
 * ones start early. A layer staged beyond the next one takes at most half the ring, so the next
 * layer always has the room two buffers would give it.
 *
 * ---- order and safety --------------------------------------------------------------------------
 *
 *   the pass's first op     stage the first routed layer the pass issues, and the ones after it
 *                           as far as the pace and the ring allow
 *   a layer's first op      wait on its copies; publish the host addresses of earlier layers
 *                           again; stage further layers into the freed room
 *   a layer's last op       record "free" behind it on the op's stream
 *   the pass's end          the same for anything still staged; and, when the next step continues
 *                           a prompt, stage the first layers of its trunk pass
 *
 * A layer's place in the ring is counted in bytes handed out since bring-up, so a copy finds the
 * places it overwrites from the count alone. A copy goes behind the "free" event of every earlier
 * place it laps (recorded behind that place's last reader, in this pass or an earlier one). The
 * DMA engine does that waiting and the pacing's below, not a queue
 * (rad_memcpy_list_event): a wait pending on a queue that shares a compute-processor pipe with
 * the compute queue made every kernel on it ~146 us slower while the copies ran. The layer's ops
 * wait on the copies' event through one stream wait before its first op: copies are published
 * settled (see Mover::stage_units), and only the layer's own ops resolve them.
 *
 * ---- how far ahead -----------------------------------------------------------------------------
 *
 * A layer's copies are released once the compute stream reaches the MoE of the layer kLead before
 * it (an event recorded at that layer's first op), not as soon as the ring has room: copies that
 * land long before use contend with the layers they overlap, while too short a lead stalls heavy
 * late layers. A lead of three layers covers uneven late layers without excessive early link load.
 *
 * ---- the next step's first layers --------------------------------------------------------------
 *
 * A step carrying a prompt chunk is issued only after the previous step is read back, so its first
 * layer would otherwise wait for all its own copies. When the next step continues a prompt
 * (set_next_prefill), this pass's end stages the next trunk pass's first layers, paced on this
 * pass's last layers as if the passes were one, and publishes them at once. The next trunk pass
 * adopts them when armed; an unarmed trunk pass publishes their host addresses again in
 * begin_pass, which the run phase calls before updating the weight tables. A draft pass in
 * between reads none of the trunk's layers and leaves them. They are the only thing the stager
 * keeps in the ring between steps: whoever discards that memory calls forget_ring first.
 *
 * ---- trunk only --------------------------------------------------------------------------------
 *
 * A draft head's routed layer is not staged. The head runs in its own passes; over a prefill chunk
 * (the history pass) it needs its experts only on a prompt's last chunk, for the few rows that
 * draft, so its pooled experts are read in place as at decode. The head's layer is numbered past
 * the trunk's (RadModelMeta::n_layers) and left out at bring-up; a draft pass is never armed.
 */
#pragma once
#include "../runtime/stager.h"
#include "mover.h"
#include "planner.h"

#include <deque>
#include <map>
#include <vector>

namespace rad {

/* One routed layer a stager serves: its units and the span of ops that read them. */
struct StagedLayer {
    int32_t              layer = -1;
    std::vector<int32_t> units;
    int32_t              first_op = -1, last_op = -1;
};

class PrefillStager final : public OpStager {
public:
    ~PrefillStager() override;

    /* Binds the routed layers of `plan` and the ops that read them, with `bytes` of device memory
     * at `region` as the ring -- or at `low`, the ring's place under the span's shared level, when
     * there is one (null otherwise). `min_rows` is the smallest pass it arms for. Leaves enabled()
     * false when no routed layer has a pooled unit to stage. */
    int init(const Program& prog, const Plan& plan, Mover* mover, char* region, char* low,
             int64_t bytes, int64_t min_rows);

    /* Per pass, before release: where the ring is for the step -- the region at the full plan,
     * `low` at the span's shared level -- or null when the step's level lends both. */
    void set_ring(char* base) { want_ = base; }
    /* The ring's two places: at the full plan, and at the span's shared level (the same one when
     * there is no such level). */
    char*   ring_full() const { return region_; }
    char*   ring_low() const { return low_; }
    /* Per step, before release: whether the next step continues a prompt in a pass this stager
     * arms for, so this step's trunk pass stages that pass's first layers. */
    void set_next_prefill(bool more) { next_prefill_ = more; }

    /* Between steps, before the ring's memory is given up (Engine::park discards the arena above
     * its fixed region): the layers staged early go home, so the next pass stages them again
     * instead of reading what the memory came back with. The caller drains the copies still on
     * their way. */
    void forget_ring();

    bool    enabled() const { return !layers_.empty(); }
    int64_t ring_bytes() const { return ring_; }
    /* The smallest pass, in tokens, the stager arms for; smaller steps read pooled experts in
     * place. The scheduler keeps a held-back prefill chunk at or above it
     * (Scheduler::set_stage_rows). */
    int64_t min_rows() const { return min_rows_; }
    size_t  n_layers() const { return layers_.size(); }
    static constexpr int32_t lead() { return kLead; }

    bool begin_pass(const RadBatch* b) override;
    int  before_op(rad_op h, RadStream s, bool* resync) override;
    int  after_op(rad_op h, RadStream s) override;
    int  end_pass(RadStream s) override;

private:
    using Layer = StagedLayer;
    std::vector<Layer>   layers_;      /* the routed layers, in first-op order */
    std::vector<int32_t> first_of_;    /* by op: the layer whose first op it is, or -1 */
    std::vector<int32_t> last_of_;     /* by op: the layer whose last op it is, or -1 */
    std::vector<int32_t> span_of_;     /* by op: the layer whose [first op, last op] holds it, or -1 */

    /* One layer's place in the ring. [beg, end) is in bytes handed out since bring-up; the region
     * offset is beg modulo its size, and a place never straddles the region's end. */
    struct Place {
        int32_t  li = -1;                      /* index into layers_ */
        int64_t  beg = 0, end = 0;
        RadEvent done = nullptr;               /* completed behind its copies */
        RadEvent free = nullptr;               /* behind its last reader */
        bool     free_rec = false;
        /* Its last op has been issued at least once and `free` is recorded behind it. A step
         * longer than the MoE block's pass of rows issues a layer's ops once per pass, so the last
         * op can repeat: each repeat moves `free` behind itself, and the copies are published away
         * only at the next layer's first op. */
        bool     read = false;
        bool     retired = false;              /* its units are published at their pool slots */
        std::vector<int32_t> staged;
    };
    /* More places than a two-share ring can hold at the smallest per-layer share; a full table
     * only stops copies running further ahead. */
    static constexpr int kPlaces = 16;
    Place    place_[kPlaces];
    std::deque<int32_t>  ring_order_;  /* places in the ring, oldest first; retired ones stay until lapped */
    std::vector<int32_t> spare_;       /* places not in the ring */
    std::vector<RadEvent> after_;      /* what the next copy goes behind */

    Mover*   mover_ = nullptr;
    char*    region_ = nullptr;
    char*    low_ = nullptr;           /* the ring's place at the span's shared level, or null */
    char*    base_ = nullptr;          /* where the places in the ring are */
    char*    want_ = nullptr;          /* where this pass wants it (set_ring) */
    bool     rebase_ = false;          /* the pass moves the ring before its first copy */
    RadEvent moved_c_ = nullptr;       /* behind the stage lists and the compute stream (rebase) */
    RadEvent wb_ = nullptr;            /* a pass's L2 write-back for its lists (before_op) */
    int64_t  ring_ = 0;
    int64_t  head_ = 0;                /* bytes handed out since bring-up */
    int64_t  min_rows_ = 0;

    /* The pace (see the file header): layer k's copies wait on the compute-stream event recorded
     * at the first op of layer k - kLead. A layer within kLead of the pass's first routed layer
     * goes at once. */
    static constexpr int32_t kLead = 3;
    static constexpr int kGates = 64;
    RadEvent gate_[kGates] = {};
    int32_t  gate_li_[kGates] = {};    /* the layer each gate was recorded at this pass, or -1 */
    int32_t  first_li_ = -1;           /* the pass's first routed layer */
    int32_t  last_li_ = -1;            /* the routed layer the pass started last */

    bool     armed_ = false;
    bool     next_prefill_ = false;
    bool     first_op_ = false;        /* the pass has issued nothing yet */
    int32_t  next_ = 0;                /* the next layer to stage this pass */
    /* The next trunk pass's first layers, staged at this pass's end: layers [0, n_early_). */
    int32_t  n_early_ = 0;

    enum { kStaged, kNone, kLater };
    int  stage_ahead(int32_t cur, bool* resync);
    int  stage_layer(int32_t li, bool now, RadEvent gate, int* got);
    void withdraw_early();
    int  take(int64_t want, bool partial, int32_t* out);
    int  recycle_front();
    int  rebase(RadStream s);
    void retire(Place& p);
};

/* ---- the file stager: routed layers read from the container -------------------------------------
 *
 * A routed unit on the file tier (--weights-disk-tier) has no address of its own, and a grouped
 * GEMM is handed every expert's pointer at issue. So on every pass, decode included, each routed
 * layer's file-tier units are read into one of the mover's two file buffers before the layer's
 * first expert op and published there, then published as null when the next routed layer starts.
 *
 * ---- which experts -------------------------------------------------------------------------------
 *
 * Only the experts the layer's rows route to are read. Their counts are known only once the
 * layer's router has run, so a layer is read at its own trigger, its first expert op: the counts
 * are copied back behind the router on the same stream (one drain of the stream), and a unit
 * counted zero is published at the mover's zero region instead of being read. The read cannot
 * start earlier: counts taken before the router are another layer's, or the last pass's, and a
 * truly routed expert they count zero would be computed from zeros. The card waits for every
 * read either way, so reading at the trigger costs what reading the next layer ahead behind the
 * same drain did.
 *
 * A layer the count source cannot give counts for (the first pass, before any report) is read
 * whole, and since that read needs no counts it goes ahead of time: at the pass's first op for
 * the first routed layer, at a layer's trigger for the next one, into the buffer just
 * released.
 *
 * So is every layer of a pass large enough that its rows route nearly every expert, kWholeRows
 * rows an expert on average by the model's expert count and top-k (whole_rows()). An exact read
 * takes the same bytes there, and each layer costs the card's work plus the drive's, since the
 * card idles behind the drain while the drive reads. A whole read needs no counts, so nothing
 * drains the stream, and the drive reads the next layer while the card computes the one before.
 * At 64 rows an expert, one routed an eighth as often as the average is left out of about one
 * pass in 3000, and read for nothing then. Smaller passes skip enough to pay for the drain: at
 * decode nearly every file-tier expert.
 *
 *   the pass's first op      read the first routed layer the pass issues, if it is read whole
 *   a layer's first op       release the layer before (record its buffer free on the stream,
 *                            publish null), read this layer unless read ahead, wait on its
 *                            copies, and read the next layer ahead if it is read whole -- its
 *                            copies queue behind the free event of the buffer it takes
 *   a repeat of that op      another slice of rows: read what its counts route that the earlier
 *                            slices' did not, and wait on those copies
 *   the pass's end           release whatever is still held
 *
 * A layer is released when the next one starts, not at its own last op: a routed block that slices
 * a large step into passes of `rows` tokens issues its expert ops once per slice, so a release at
 * the last op would leave the next slice reading null. Each slice routes its own rows, which is
 * why a repeat reads again.
 *
 * Every read that issued a copy is waited on, a hot-cache admission's or a pool deposit's as much
 * as a staged unit's: all are published settled, so the wait is the only thing between the GEMM
 * and the slot's previous bytes.
 *
 * The read blocks the issuing thread while the card runs what was issued before it; a reader
 * thread would gain little and add a second writer of the residency table.
 *
 * A layer is read ahead only when the pass will issue it (a bound learned per draft_pass from the
 * last pass of that kind), so a trunk pass does not read the MTP head's layer.
 *
 * ---- which units -------------------------------------------------------------------------------
 *
 * Under a dynamic plan the pool is a cache of the file tier: a deposit may relabel a pooled unit
 * back to the file tier (Mover::stage_file_units). A pooled unit the plan put in the pool is then
 * on the file tier too, so the stager covers every movable routed unit of a class with file-tier
 * units, not only the plan's file-tier ones, and tells the mover so (Mover::cover_file_units); a
 * trigger whose layer has nothing on the file tier skips the read and its drain. Where covering
 * them would interleave two layers' spans, only the plan's file-tier units are covered, and the
 * mover relabels none of the others. */
class FileStager final : public OpStager {
public:
    ~FileStager() override;

    /* Routing-aware reads: the engine binds a source of a layer's per-expert routing counts
     * (Ctx::route_counts_device). It returns the device pointer of `n_expert` i32 counts that the
     * layer's router rewrites every pass before the layer's first expert op, which is the
     * stager's trigger, or null when it has none (the layer has not reported yet) -- the stager
     * then reads the whole layer. Null `routes` reads whole layers. */
    using RouteCounts = const int32_t* (*)(void* ud, int32_t layer, int64_t* n_expert);

    /* Binds the routed layers with file-tier units and the ops that read them, over the mover's
     * two file buffers. Leaves enabled() false when no routed unit is on the file tier. Refuses a
     * plan whose routed file-tier layers are read by interleaved ops, since a file-tier unit has
     * no other address to fall back on. */
    int init(const Program& prog, const Plan& plan, Mover* mover,
             RouteCounts routes = nullptr, void* routes_ud = nullptr);

    bool    enabled() const { return !layers_.empty(); }
    size_t  n_layers() const { return layers_.size(); }
    int64_t buffer_bytes() const { return cap_; }
    /* Stream waits on the stager's copies so far, one per read that issued any. Tests read it. */
    int64_t waits() const { return waits_; }
    /* The smallest pass, in tokens, whose layers are read whole and ahead (see "which experts"),
     * or 0 when every pass is read exactly (no routing source, or the model's top-k unknown). */
    int64_t whole_rows() const { return whole_rows_; }
    static constexpr int64_t kWholeRows = 64;

    bool begin_pass(const RadBatch* b) override;
    int  before_op(rad_op h, RadStream s, bool* resync) override;
    int  end_pass(RadStream s) override;

private:
    using Layer = StagedLayer;
    int64_t              waits_ = 0;
    std::vector<Layer>   layers_;      /* the routed layers the stager covers, in first-op order */
    std::vector<int32_t> first_of_;    /* by op: the layer whose first op it is, or -1 */
    std::vector<int32_t> span_of_;     /* by op: the layer whose [first op, last op] holds it, or -1 */

    Mover*   mover_ = nullptr;
    char*    buf_[2] = { nullptr, nullptr };
    int64_t  cap_ = 0;
    RouteCounts routes_ = nullptr;     /* routing-aware reads; null reads whole layers */
    void*    routes_ud_ = nullptr;
    int32_t* scratch_ = nullptr;        /* pinned, for the trigger's blocking counts copy */
    int64_t  scratch_n_ = 0;
    /* Per buffer: what its layer's reads staged (nulled at release), skipped (likewise) and read
     * into hot-cache slots (whose publications outlive the buffer -- the slot is their address
     * until heat evicts one). */
    Mover::FileRead rd_[2];
    std::vector<int32_t> again_;        /* a repeat's candidates: the layer's skipped units */
    RadEvent done_[2] = { nullptr, nullptr };   /* behind a buffer's copies, on the mover stream */
    RadEvent free_[2] = { nullptr, nullptr };   /* behind the ops that read a buffer's layer */
    bool     free_rec_[2] = { false, false };
    bool     pending_[2] = { false, false };     /* copies no stream has waited on yet */
    int32_t  holds_[2] = { -1, -1 };             /* the layer a buffer holds, or -1 */
    int32_t  cur_ = -1;                          /* the layer whose ops are being issued */
    rad_op   cur_entry_ = RAD_NULL_HANDLE;       /* first op that entered cur_ */

    struct PassKind {
        int32_t draft = 0;
        int32_t gen = 0;
        int32_t enc = 0;
        bool operator<(const PassKind& o) const {
            if (draft != o.draft) return draft < o.draft;
            if (gen != o.gen) return gen < o.gen;
            return enc < o.enc;
        }
    };

    bool     armed_ = false;
    bool     first_op_ = false;
    PassKind pass_kind_{};
    int32_t  last_issued_ = -1;
    std::map<PassKind, int32_t> pass_last_;   /* by pass kind: the last op such a pass issued */
    int64_t  whole_rows_ = 0;
    bool     whole_ = false;                 /* this pass reads every layer whole (whole_rows) */
    bool     deposit_ = true;                /* false during pure prefill to avoid pool churn */

    bool will_issue(int32_t li) const;
    /* Whether layer `li` is read with counts, at its own trigger; otherwise it is read whole,
     * and may be read ahead. */
    bool counted(int32_t li) const;
    /* The counts of the rows about to run, copied back behind the router on `s`, or null. */
    int  counts(int32_t li, RadStream s, const int32_t** ecnt, int32_t* n_expert);
    int  start(int32_t li, RadStream s, bool* resync);
    int  top_up(int32_t li, RadStream s, bool* resync);
    int  wait(int32_t b, RadStream s);
    int  finish(int32_t b, RadStream s);
};

/* ---- the layer stager: dense layers staged into the two-slot slab ring -------------------------
 *
 * Streams non-expert Site::DeviceStaged units (Tier::SSD, Tier::HostPinned, or Tier::HostPageable)
 * through the two RAD_PLACE_STAGE_RING slab slots already allocated by Mover::init, one layer
 * ahead of execution. */
class LayerStager final : public OpStager {
public:
    ~LayerStager() override;

    int init(const Program& prog, const Plan& plan, Mover* mover);

    bool   enabled() const { return !layers_.empty(); }
    size_t n_layers() const { return layers_.size(); }

    bool begin_pass(const RadBatch* b) override;
    int  before_op(rad_op h, RadStream s, bool* resync) override;
    int  after_op(rad_op h, RadStream s) override;
    int  end_pass(RadStream s) override;

private:
    using Layer = StagedLayer;
    struct PassKey {
        int32_t draft = 0;
        int32_t gen = 0;
        int32_t enc = 0;
        bool operator<(const PassKey& o) const {
            if (draft != o.draft) return draft < o.draft;
            if (gen != o.gen) return gen < o.gen;
            return enc < o.enc;
        }
    };
    std::vector<Layer>   layers_;
    std::vector<int32_t> first_of_;
    std::vector<int32_t> last_of_;
    std::vector<int32_t> span_of_;

    Mover*   mover_ = nullptr;
    RadEvent done_[2] = { nullptr, nullptr };
    RadEvent free_[2] = { nullptr, nullptr };
    bool     free_rec_[2] = { false, false };
    bool     pending_[2] = { false, false };
    bool     read_[2] = { false, false };
    int32_t  holds_[2] = { -1, -1 };
    std::vector<int32_t> staged_[2];
    int32_t  cur_ = -1;

    bool     armed_ = false;
    bool     first_op_ = false;
    bool     hit_ = false;
    bool     may_use_ = true;
    PassKey  pass_key_{};
    std::map<PassKey, bool> pass_uses_;

    int start(int32_t li, bool* resync);
    int release_slot(int b, RadStream s, bool* resync);
};

}  /* namespace rad */
