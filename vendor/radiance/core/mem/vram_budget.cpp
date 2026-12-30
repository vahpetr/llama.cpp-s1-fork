/* vram_budget.cpp -- the budget arithmetic and its printed report. See vram_budget.h for why a
 * derived budget does not violate §6. */
#include "mem/vram_budget.h"

#include <algorithm>
#include <cmath>

namespace rad {

namespace {
/* kMiB is shared in core/rad_internal.h. */

/* Rounds down: the pools multiply MiB back up, and rounding up would ask the card for more than
 * the arithmetic found, failing at allocation with the driver's message instead of ours. */
int64_t to_mib(int64_t bytes) { return bytes > 0 ? bytes / kMiB : 0; }

/* Rounds up, for the weights budget only. The KV budget is a capacity and may be truncated; the
 * weights budget (`statics + experts`) must cover every tensor, and a dense model is budgeted its
 * static footprint to the byte. The extra MiB comes out of the headroom. */
int64_t to_mib_up(int64_t bytes) { return bytes > 0 ? (bytes + kMiB - 1) / kMiB : 0; }

/* How much the driver's own holding moves after `already_held` is read. On ROCm 7.2 the reading
 * has come in 4 MiB below what the driver later held, leaving the first kernel launches short of
 * headroom. Four times that, charged before anything is split. */
constexpr int64_t kDriverDrift = 16 * kMiB;

/* A rank's expert floor against the host room it actually gets: every expert (plus the slab's
 * spare slots) less what that room can hold, never more than all of them. The expert_vram_floor the
 * planner uses adds a two-unit churn cushion on top (core/place/planner.h); this check does not,
 * because that cushion is planning slack the engine runs without (a 32 GiB card at 492 experts ran
 * with its pool exactly full), and requiring it here refused a configuration that works. */
int64_t rank_expert_floor(int64_t experts, int64_t spare, int64_t room) {
    if (experts <= 0) return 0;
    const int64_t all = experts + spare;
    return std::min(all, std::max<int64_t>(all - room, 0));
}

/* One buffer of the prefill staging ring: a layer's share of the experts left off the card
 * (`off` of `experts`), the most one step can see, RAD_ALIGN_UNIT-aligned. */
int64_t stage_buffer(int64_t off, int64_t experts, int64_t layer_max) {
    const double f = (double)off / (double)experts;
    return ((int64_t)std::ceil(f * (double)layer_max) + RAD_ALIGN_UNIT - 1) / RAD_ALIGN_UNIT *
           RAD_ALIGN_UNIT;
}

/* The fraction of the paged (context) part of the ceiling the cache backs. The ceiling also
 * includes fixed recurrent and conv state (gigabytes per card on a hybrid model), which a ratio
 * over the whole ceiling would wrongly count as context. */
double paged_share(const VramBudget& b) {
    const double ctx = (double)(b.kv_ceiling - b.kv_fixed);
    return ctx > 0 ? std::max(0.0, (double)(b.kv - b.kv_fixed)) / ctx : 0.0;
}

int64_t rank_room(const Config& cfg, const VramFacts& f, size_t rank) {
    return f.free - std::max(vram_budget_headroom_mib(cfg, rank) * kMiB, f.host_reserve);
}

/* The full-length sessions the ceiling prices: --max-num-seqs, or under a streamed
 * --kv-host-tokens the sessions that budget holds (kvstream_id_blocks sizes the streamed group and
 * its dense-read sibling for it, so the ceiling is the budget, not every sequence). */
bool ceiling_budgeted(const Config& cfg) {
    return cfg.kv_streams && cfg.kv_host_tokens > 0 && cfg.max_ctx > 0 &&
           cfg.kv_host_tokens < cfg.max_seqs * cfg.max_ctx;
}
std::string ceiling_case(const Config& cfg) {
    if (ceiling_budgeted(cfg))
        return fmt("--kv-host-tokens %lld shared by %lld sequences of up to %lld tokens",
                   (long long)cfg.kv_host_tokens, (long long)cfg.max_seqs, (long long)cfg.max_ctx);
    return fmt("%lld sequences all at %lld tokens", (long long)cfg.max_seqs, (long long)cfg.max_ctx);
}
double ceiling_sessions(const Config& cfg) {
    if (ceiling_budgeted(cfg)) return (double)cfg.kv_host_tokens / (double)cfg.max_ctx;
    return (double)cfg.max_seqs;
}

}  /* namespace */

int64_t vram_budget_headroom_mib(const Config& cfg, size_t rank) {
    if (rank < cfg.devices.size()) {
        const auto it = cfg.card_headroom_mib.find(cfg.devices[rank]);
        if (it != cfg.card_headroom_mib.end()) return std::max<int64_t>(it->second, 0);
    }
    return std::max<int64_t>(cfg.gpu_headroom_mib, 0);
}

int64_t vram_budget_rank_spare_mib(const Config& cfg, const std::vector<VramFacts>& per_rank,
                                   size_t rank) {
    if (cfg.vram_claim > 0 || rank >= per_rank.size()) return 0;
    bool named = false;
    for (size_t i = 0; i < per_rank.size() && i < cfg.devices.size(); ++i)
        named = named || cfg.card_headroom_mib.count(cfg.devices[i]) != 0;
    if (!named) return 0;
    int64_t least = INT64_MAX;
    for (size_t i = 0; i < per_rank.size(); ++i)
        least = std::min(least, rank_room(cfg, per_rank[i], i));
    return std::max<int64_t>((rank_room(cfg, per_rank[rank], rank) - least) / kMiB, 0);
}

namespace {

/* The resolver. `log` is false for vram_budget_trial, whose split may never be used, so its
 * refusals must not print as startup failures. */
int resolve(Config& cfg, const std::vector<VramFacts>& per_rank, VramBudget* out, bool log) {
    VramBudget b;
    if (per_rank.empty()) { if (out) *out = b; return RAD_OK; }

    /* The smallest card and the largest program, since one split serves every rank. Normally a
     * no-op; a mixed pair degrades to the card that binds. An uneven world's cheaper ranks are
     * re-split afterwards (vram_budget_rank_split, from Engine::plan). */
    b.capacity   = per_rank[0].capacity;
    int64_t freeb = per_rank[0].free;
    int64_t layer_max = 0, kv_one = 0;
    for (const VramFacts& f : per_rank) {
        b.capacity   = std::min(b.capacity, f.capacity);
        freeb        = std::min(freeb, f.free);
        b.arena      = std::max(b.arena, f.arena);
        b.staging    = std::max(b.staging, f.staging);
        b.prefetch   = std::max(b.prefetch, f.prefetch);
        if ((int64_t)f.n_queues * f.queue_bytes + f.queue_scratch > b.queues) {
            b.queues      = (int64_t)f.n_queues * f.queue_bytes + f.queue_scratch;
            b.n_queues    = f.n_queues;
            b.queue_bytes = f.queue_bytes;
        }
        b.kv_ceiling = std::max(b.kv_ceiling, f.kv_ceiling);
        b.kv_fixed   = std::max(b.kv_fixed, f.kv_fixed);
        b.statics    = std::max(b.statics, f.statics);
        b.expert_ceiling = std::max(b.expert_ceiling, f.experts);
        layer_max        = std::max(layer_max, f.expert_layer_max);
        /* The rank that needs most on the card sets the floor. */
        b.expert_floor = std::max(b.expert_floor, f.expert_floor);
        kv_one = std::max(kv_one, f.kv_one);
    }
    b.lends = true;
    for (const VramFacts& f : per_rank) b.lends = b.lends && f.lends;
    /* Ranks whose program-derived terms differ: an attention-zero rank, an uneven expert split.
     * Measured terms (free VRAM, a queue's bytes) are left out, so equal ranks stay equal. */
    bool uneven = false;
    for (const VramFacts& f : per_rank) {
        const VramFacts& g = per_rank[0];
        uneven = uneven || f.experts != g.experts || f.expert_layer_max != g.expert_layer_max ||
                 f.expert_floor != g.expert_floor || f.statics != g.statics ||
                 f.kv_ceiling != g.kv_ceiling || f.arena != g.arena;
    }
    /* One RAM ledger on a unified-memory device: the pinned host pools come off the same
     * bytes as the device pools. Every rank must agree the device is unified for the
     * charge to apply (the ranks share the host on one node). */
    b.unified = true;
    for (const VramFacts& f : per_rank) {
        b.unified = b.unified && f.unified;
        if (f.unified) b.host_pinned = std::max(b.host_pinned, f.host_pinned);
    }
    if (!b.unified) b.host_pinned = 0;
    /* --gpu-memory-mib is the inverse of --gpu-headroom-mib: N + headroom = the card, in MiB.
     * Convert once the smallest rank capacity is known. A device that reports no capacity has
     * nothing to claim, so the flag does not apply. */
    /* A model in a fleet of several (docs/MULTIMODEL.md §6.3) is granted its part of each card by
     * the fleet, which keeps the headroom and knows what the other models hold. The grant is the
     * card as far as this split is concerned: nothing in it is already held, and no headroom comes
     * out of it. It must be free now; the fleet made room before granting it. */
    const int64_t phys_cap = b.capacity;
    const bool claimed = b.capacity > 0 && cfg.vram_claim > 0;
    if (claimed) {
        if (cfg.vram_claim > freeb) {
            b.report = fmt("the fleet granted %s of the card, but only %s is free",
                           humanb(cfg.vram_claim).c_str(), humanb(freeb).c_str());
            if (log) RAD_ERR("%s", b.report.c_str());
            if (out) *out = b;
            return RAD_E_NOMEM;
        }
        b.capacity = cfg.vram_claim;
        freeb = cfg.vram_claim;
    }
    if (!claimed && b.capacity > 0 && cfg.gpu_memory_mib > 0) {
        const int64_t cap_mib = b.capacity / kMiB;
        if (cfg.gpu_memory_mib > cap_mib) {
            b.report = fmt("--gpu-memory-mib %lld is above this card's %lld MiB",
                           (long long)cfg.gpu_memory_mib, (long long)cap_mib);
            if (log) RAD_ERR("%s", b.report.c_str());
            if (out) *out = b;
            return RAD_E_INVAL;
        }
        cfg.gpu_headroom_mib = cap_mib - cfg.gpu_memory_mib;
        cfg.given["--gpu-headroom-mib"] = "derived from --gpu-memory-mib";
    }
    b.headroom = 0;
    bool shared = false;
    size_t bind = 0;
    if (!claimed && b.capacity > 0) {
        int64_t least_room = INT64_MAX;
        for (size_t i = 0; i < per_rank.size(); ++i) {
            const int64_t room_i = rank_room(cfg, per_rank[i], i);
            if (room_i < least_room ||
                (room_i == least_room && per_rank[i].capacity < per_rank[bind].capacity)) {
                least_room = room_i;
                bind = i;
            }
        }
        /* Keep one common split bounded by the card with least room after its own reserve, and
         * derive capacity/headroom/free consistently from that binding rank so a larger card's
         * higher reserve cannot be charged against a smaller card's capacity. */
        const int64_t configured = vram_budget_headroom_mib(cfg, bind) * kMiB;
        shared = per_rank[bind].host_reserve > configured;
        b.capacity = per_rank[bind].capacity;
        b.headroom = std::max(configured, per_rank[bind].host_reserve);
        freeb = per_rank[bind].free;
    }

    /* A device that reports no capacity has nothing to split, and inventing one is the inference
     * §6 forbids. Each pool gets what it needs: weights what the planner copies out of the
     * container (weight_footprint), the cache its ceiling. (The host backend reports half the
     * machine's memory and is split like a card.) */
    if (b.capacity <= 0) {
        b.weights = std::max<int64_t>(b.statics + b.expert_ceiling, kMiB);
        b.kv      = std::max<int64_t>(b.kv_ceiling, kMiB);
        cfg.vram_weights_mib = to_mib_up(b.weights);
        cfg.vram_kv_mib      = to_mib_up(b.kv);
        if (log)
            b.report = fmt("the device reports no capacity: weights pool %s (what the planner "
                           "copies out of the container), cache %s (every sequence at the full "
                           "context)", humanb(cfg.vram_weights_mib * kMiB).c_str(),
                           humanb(cfg.vram_kv_mib * kMiB).c_str());
        if (out) *out = b;
        return RAD_OK;
    }

    /* The only measured term: the driver, loaded code objects and anything else on the card (e.g.
     * a desktop compositor), so it is reported on its own line rather than folded into the
     * headroom. Read after declare(), once every kernel plugin's code object is resident.
     *
     * `held_out` is taken back out: it is the engine's own allocation that the program does not
     * see (core/cvec.h's direction table), which the headroom already covers. */
    int64_t held_out = 0;
    if (!claimed) {
        held_out = per_rank[bind].held_out;
    } else {
        for (const VramFacts& f : per_rank) held_out = std::max(held_out, f.held_out);
    }
    b.already_held = std::max<int64_t>(b.capacity - freeb - held_out, 0);

    /* What is left after the fixed terms. */
    b.drift = kDriverDrift;
    b.claimable = b.capacity - (b.already_held + b.drift + b.headroom + b.arena + b.staging +
                                b.queues + b.prefetch + b.host_pinned);

    if (b.claimable < 0) {
        const char* how = cfg.gpu_memory_mib > 0
            ? "Raise --gpu-memory-mib, lower --max-num-batched-tokens (the arena scales with it), "
              "or free the card.\n"
            : "Lower --gpu-headroom-mib, lower --max-num-batched-tokens (the arena scales with it), "
              "or free the card.\n";
        /* KL mode holds a whole-vocabulary row for every scored token and lends no pool back, so
         * its fixed cost sits far above a serve's at the same flags. Without naming the split, the
         * operator has no way to know which knob to turn. */
        const char* kld_hint = cfg.kld()
            ? "KL mode holds a full-vocabulary logits row for every scored token and lends no pool "
              "back: pass --gpu-headroom-mib and --host-pool-mib explicitly, and lower "
              "--max-num-batched-tokens (the logits rows scale with it).\n"
            : "";
        const std::string host_line = b.host_pinned > 0
            ? fmt("  host pinned        %10s   (unified memory: pinned host pools share RAM)\n",
                  humanb(b.host_pinned).c_str())
            : std::string();
        b.report = fmt(
            "VRAM does not cover the fixed costs before a single pool is sized:\n"
            "  card total         %10s\n"
            "  already held       %10s   (driver context, code objects, anything else on the card)\n"
            "  driver drift       %10s   (what that moves by after it is read)\n"
            "  --gpu-headroom-mib %10s\n"
            "  activation arena   %10s   (buffer plan + kernel scratch)\n"
            "  step staging       %10s   (block tables, media and KV tier staging)\n"
            "  hardware queues    %10s   (%d at %s each, measured, + resident queue scratch)\n"
            "  expert prefetch    %10s   (its ring of expert units and buffers)\n"
            "%s"
            "  ------------------------------\n"
            "  short by           %10s\n"
            "%s",
            humanb(b.capacity).c_str(), humanb(b.already_held).c_str(), humanb(b.drift).c_str(),
            humanb(b.headroom).c_str(), humanb(b.arena).c_str(), humanb(b.staging).c_str(),
            humanb(b.queues).c_str(), b.n_queues, humanb(b.queue_bytes).c_str(),
            humanb(b.prefetch).c_str(), host_line.c_str(), humanb(-b.claimable).c_str(), how);
        if (*kld_hint) b.report += kld_hint;
        if (log) RAD_ERR("%s", b.report.c_str());
        if (out) *out = b;
        return RAD_E_NOMEM;
    }

    /* ---- the static weights come off the top, as a floor ------------------------------------ */
    const int64_t want_statics = b.statics;
    /* A dense, KV-less generator (no KV groups at all: a video/image model in the joint layout)
     * has no cache to feed and no cache floor to protect, so under any placement its weights pool
     * ends up the whole claimable (see the split below). --placement layer_offload changes nothing
     * about that; what it adds is that the planner streams the tail of the layers that no longer
     * fit (assign_layer_offload), staged one layer at a time -- which is why the warning below
     * words itself that way under that placement alone. */
    const bool no_kv = b.kv_ceiling == 0 && kv_one == 0;
    const bool streams_layers =
        cfg.placement == "layer_offload" && no_kv && want_statics > b.claimable;
    /* Clamped to the card. For a KV-less model the part that does not fit comes back as elastic and
     * joins the weights pool below, so that pool ends up the whole claimable whatever this takes
     * off (no_kv, and the division that follows). */
    b.statics = std::min(b.statics, b.claimable);
    if (want_statics >= b.claimable && b.claimable > 0) {
        /* Not fatal: the planner demotes what does not fit and the model serves slowly. Warn so
         * the slowdown is explained at startup. */
        if (log) {
            if (streams_layers)
                RAD_WARN("the static weights alone want %s of the %s this card can give: "
                         "layer_offload keeps %s of them on the card and streams the tail of the "
                         "layers that do not fit from the pinned host pool (--host-pool-mib), one "
                         "layer at a time; a bigger --host-pool-mib, more cards, or a smaller "
                         "--max-num-batched-tokens",
                         humanb(want_statics).c_str(), humanb(b.claimable).c_str(),
                         humanb(b.statics).c_str());
            else if (cfg.placement != "layer_offload" || b.claimable <= kv_one)
                RAD_WARN("the static (non-expert) weights alone want %s of the %s this card can "
                         "give, so every expert streams from host memory and the KV cache gets "
                         "nothing; use more cards or a smaller --max-num-batched-tokens",
                         humanb(want_statics).c_str(), humanb(b.claimable).c_str());
        }
    }
    /* An explicit --placement layer_offload keeps one --max-model-len sequence's cache ahead of the
     * static weights: the planner spills the layers that no longer fit to the pinned host pool and
     * stages them in each pass (assign_layer_offload). Otherwise a dense model whose weights
     * nearly fill the card could never hold one full-length sequence. */
    if (cfg.placement == "layer_offload" && kv_one > 0 && b.claimable - b.statics < kv_one) {
        b.statics = std::max<int64_t>(b.claimable - kv_one, 0);
        const int64_t spilled = want_statics - b.statics;
        if (log) RAD_INFO("layer_offload: %s of the static weights leave the card so one "
                          "--max-model-len sequence's cache (%s) fits",
                          humanb(spilled).c_str(), humanb(kv_one).c_str());
    }
    b.elastic = b.claimable - b.statics;
    if (b.elastic < 0) b.elastic = 0;

    /* The common split could not keep the experts the host pool cannot hold, when the cache lends;
     * whether that is worth a warning is decided once the per-card sizing has run: under a per-card
     * budget the common split's even host-pool share is not what every rank gets, so warning here
     * would cry wolf. */
    bool common_short = false;

    /* ---- the rest is divided ---------------------------------------------------------------- */
    {
        /* An unset cache ceiling (plan_groups failed) bounds nothing. An expert ceiling of zero is
         * real: weight_footprint always measures it. A model with no KV groups at all has no
         * cache to feed: the elastic is the weights' -- under layer_offload whatever does not fit
         * the pool streams less of the model per step, and the cache keeps its 1 MiB floor. */
        const int64_t kv_cap = no_kv ? 0 : (b.kv_ceiling > 0 ? b.kv_ceiling : b.elastic);
        int64_t kv = 0, exp = 0;
        if (no_kv) {
            kv  = 0;
            exp = std::min(b.expert_ceiling, b.elastic);
        } else if (kv_cap + b.expert_ceiling <= b.elastic) {
            /* Both fit: nothing trades. */
            kv  = kv_cap;
            exp = b.expert_ceiling;
        } else if (b.lends) {
            /* The cache lends: size it for what live requests could need; it gives back what
             * they do not. The experts keep what the host pool cannot hold. When the fleet broker
             * capped the grant below one full-length sequence's cache floor so the model fits on
             * the card, keep the expert floor intact and let the cache size to the remaining room
             * above its fixed per-sequence state. */
            exp = std::min(b.expert_floor, b.elastic);
            const int64_t kv_min =
                (claimed && b.expert_floor > 0 && b.elastic < b.expert_floor + kv_one &&
                 b.elastic - b.expert_floor >= b.kv_fixed + kMiB)
                    ? b.kv_fixed + kMiB
                    : kv_one;
            kv  = std::min(kv_cap, std::max(b.elastic - exp, kv_min));
            exp = std::min(std::max(b.expert_ceiling, b.expert_floor), b.elastic - kv);
            /* One full-length sequence wins; experts it pushes off the card have no tier and the
             * planner refuses them. Warned about below, once the per-card sizing has run, for the
             * reason above. */
            common_short = b.expert_floor > 0 && exp < b.expert_floor;
        } else {
            /* No lender: an unused block would sit empty, so experts come first and the cache
             * keeps one --max-model-len sequence. */
            kv  = std::min(kv_cap, std::max(b.elastic - b.expert_ceiling, kv_one));
            exp = std::min(b.expert_ceiling, b.elastic - kv);
        }
        if (kv > b.elastic) kv = b.elastic;
        if (exp < 0) exp = 0;
        b.experts  = exp;
        b.kv       = kv;
        b.weights  = b.statics + exp;
        /* No KV groups: the elastic the experts did not take joins the weights pool instead of
         * sitting in an empty cache, so nothing is unusable. */
        if (no_kv) b.weights += b.elastic - exp;
        b.unusable = no_kv ? 0 : std::max<int64_t>(b.elastic - kv - exp, 0);
    }
    /* The weights pool must exist even when empty (every weight read from the container's
     * mapping on the host backend), since the pools treat a zero budget as an unresolved one. One
     * MiB, out of the headroom. */
    b.weights = std::max<int64_t>(b.weights, kMiB);

    /* ---- the prefill staging region ----------------------------------------------------------
     *
     * Two layers' share of the experts left off the card, for the prefill stager's ring
     * (core/place/stager.h). It exists only for experts that do not fit, so it comes out of the
     * expert share (or, when the cache lends, the cache's). It sits at the top of the activation
     * arena, which steps smaller than the full plan lend back to the expert slab, so decode keeps
     * the residency.
     *
     * The share is what the slab alone leaves off, the most a step can see: KV and arena loans only
     * add residency. A layer larger than its share stages what fits and streams the rest.
     *
     * An uneven world under expert_tiered sizes it per rank instead (VramBudget::stage_per_rank):
     * the floor here is the dearest rank's against an even share of a host pool that is then
     * re-split by overflow, so it would refuse every rank the ring, and a rank whose experts are
     * all resident would be charged one it never fills.
     *
     * One uneven world keeps the common ring: the cache lends, the experts sit at their host-pool
     * floor, the cache can spare the ring, and the per-rank path would refuse a rank its own. That
     * path pays for a ring out of the room the host pool has left after every rank's overflow, and
     * ranks that all sit at the floor leave none whatever --host-pool-mib is: Flash-Next at two
     * ranks, whose arenas differ by two MiB, got no ring at all. The cache pays for the common one
     * there, as in an even world. A world where a rank frees pool room (an attention-zero rank with
     * every expert resident) still sizes its rings per rank. */
    bool stage_from_experts = false;
    /* When >2/3 of routed experts sit off the card at baseline residency on a single-pass prefill
     * (max_tok <= 2048), SDMA staging is link-bound below zero-copy shader read bandwidth and
     * steals ring VRAM from resident experts. Skipping the ring keeps its VRAM in b.experts while
     * leaving decode arena lending active. Multi-pass prefills (max_tok > 2048) still stage each
     * layer once across MoE passes. */
    const int64_t gross_off_card = std::max<int64_t>(0, b.expert_ceiling - b.experts);
    const bool heavy_spill =
        b.expert_ceiling > 0 && gross_off_card * 3 > b.expert_ceiling * 2 && cfg.max_tok <= 2048;
    const bool off_card =
        cfg.prefill_staging && layer_max > 0 && b.expert_ceiling > b.experts && !heavy_spill;
    if (log && layer_max > 0 && b.expert_ceiling > b.experts) {
        if (!cfg.prefill_staging)
            RAD_INFO("prefill ring: skipped (--prefill-staging off; "
                     "pooled experts read in place, keeping the ring VRAM in resident experts)");
        else if (heavy_spill)
            RAD_INFO("prefill ring: skipped (%s of %s experts off-card on single-pass prefill; "
                     "zero-copy streaming keeps the ring VRAM in resident experts)",
                     humanb(gross_off_card).c_str(), humanb(b.expert_ceiling).c_str());
    }
    const int64_t one =
        off_card ? stage_buffer(b.expert_ceiling - b.experts, b.expert_ceiling, layer_max) : 0;
    /* Engine::plan's own arithmetic for the per-rank rings, at the common split: true when some
     * rank that leaves experts off the card would get no ring. */
    auto per_rank_refuses = [&]() {
        const int64_t w_mib = to_mib_up(b.statics + b.experts);
        int64_t room = cfg.host_pool_mib * (int64_t)per_rank.size();
        for (const VramFacts& f : per_rank)
            room -= to_mib_up(std::max<int64_t>(f.statics + f.experts - w_mib * kMiB, 0));
        for (const VramFacts& f : per_rank) {
            const RankStage st = vram_budget_rank_stage(w_mib, f.statics, f.experts,
                                                        f.expert_layer_max,
                                                        std::max<int64_t>(room, 0));
            if (st.no_room) return true;
            room -= st.pool_mib;
        }
        return false;
    };
    const bool cache_pays_common = off_card && b.lends && b.experts - 2 * one < b.expert_floor &&
                                   b.kv - 2 * one >= kv_one && per_rank_refuses();
    if (off_card && cfg.placement == "expert_tiered" && uneven && !cache_pays_common) {
        b.stage_per_rank = true;
    } else if (off_card && cfg.placement != "all_vram" && cfg.placement != "layer_offload") {
        if (b.lends) {
            /* Expert residency above its host-pool floor pays first, so the cache keeps its
             * configured coverage; otherwise the cache pays. Either way the region is lent to the
             * slab in small steps. */
            if (b.experts - 2 * one >= b.expert_floor) {
                b.stage = 2 * one;
                b.experts -= b.stage;
                stage_from_experts = true;
                b.weights = std::max<int64_t>(b.statics + b.experts, kMiB);
            } else if (b.kv - 2 * one >= kv_one) {
                b.stage = 2 * one;
                b.kv   -= b.stage;
            }
        } else if (2 * one < b.experts) {
            b.stage    = 2 * one;
            b.experts -= b.stage;
            stage_from_experts = true;
            b.weights  = std::max<int64_t>(b.statics + b.experts, kMiB);
        }
    }

    /* How much of max_seqs x max_ctx the pool backs: a provisioning choice, reported, not warned
     * about. A paged cache holds only the blocks a sequence occupies (KVManager::ensure grows it,
     * and RAD_E_FULL makes the scheduler preempt), so all sequences at max_ctx at once is the
     * worst case, not the workload, and sizing for it takes VRAM from experts that do not fit.
     * The real limit, that one max-length sequence fits, is checked in configure_kv
     * (core/engine_bringup.cpp). */
    if (log && b.kv_ceiling > 0 && cfg.max_ctx > 0)
        RAD_INFO("kv: the pool backs %.0f%% of the worst case (%s), %.1f full-length sessions; a "
                 "larger --host-pool-mib gives the cache more",
                 100.0 * paged_share(b), ceiling_case(cfg).c_str(),
                 ceiling_sessions(cfg) * paged_share(b));
    /* Rounding the weights up claims up to a MiB the split did not hand out; take it back from
     * the cache so the headroom stays whole. */
    cfg.vram_weights_mib = to_mib_up(b.weights);
    const int64_t w_over = cfg.vram_weights_mib * kMiB - b.weights;
    cfg.vram_kv_mib      = to_mib(std::max<int64_t>(b.kv - w_over, 0));
    /* One --max-model-len sequence is a requirement, not a share. kv_one is the least whole MiB
     * that pages it (KVManager::pool_mib_for_tokens), so the truncation above and the MiB the
     * weights' round-up takes back leave a pool that holds the floor (b.kv == kv_one: no lender,
     * or experts that want the whole card) a MiB short of it, and every paged group short of the
     * context: ERNIE-5.5 at --max-model-len 32768, two sequences and no lender got 317 of its 318
     * MiB and paged 32640 tokens in its compressed group, 32752 in its latent ones. A streamed
     * plan's maps are charged in kv_one too. Rounded up, out of the headroom, as the weights' MiB
     * is. */
    if (kv_one > 0 && b.kv >= kv_one && cfg.vram_kv_mib * kMiB < kv_one)
        cfg.vram_kv_mib = to_mib_up(kv_one);
    /* A cache given its whole ceiling is rounded up to cover it, out of the headroom as the
     * weights' MiB is: truncated, a ceiling under a MiB would be an empty pool and one just over a
     * whole MiB a pool short of its own context. */
    if (b.kv_ceiling > 0 && b.kv >= b.kv_ceiling && cfg.vram_kv_mib * kMiB < b.kv_ceiling)
        cfg.vram_kv_mib = to_mib_up(b.kv_ceiling);
    /* A model with no KV groups (image/video generator in joint layout) still needs a 1 MiB KV
     * pool from headroom, since Pools::configure treats 0 MiB as an unresolved split and
     * KVManager::carve_into requires budget_bytes > fixed (0). */
    if (kv_one == 0 && b.kv_ceiling == 0 && cfg.vram_kv_mib <= 0)
        cfg.vram_kv_mib = 1;

    /* ---- per card: each card sized by its own memory ------------------------------------------
     *
     * The common split above is the smallest card's: one block table serves every rank, so the cache
     * and its block count are the same everywhere, and the split fits the card that binds. On cards of
     * different capacity under an uneven --expert-split, that leaves the larger card's extra memory
     * idle while its experts stream over the link. So each card is sized by its own capacity: what it
     * has above the common pools moves to its own weights pool, up to every one of its experts
     * resident plus the slab's spare slots. The KV cache stays common. Engine::plan gives rank i its
     * per_card[i] weights pool and the common cache; the host pool is re-split afterwards on the new
     * per-rank overflow, so a card that now holds all its experts gets none. Equal cards, an even
     * split, the default `off` and a fleet claim leave per_card empty, and every rank gets the same
     * split as before. */
    size_t small_card = 0;
    if (cfg.per_card_budget == "on" && !claimed && per_rank.size() > 1 &&
        cfg.placement == "expert_tiered") {
        bool expert_uneven = false, cap_differs = false;
        for (const VramFacts& f : per_rank) {
            expert_uneven = expert_uneven || f.experts != per_rank[0].experts;
            cap_differs   = cap_differs   || f.capacity != per_rank[0].capacity;
        }
        if (expert_uneven && cap_differs) {
            b.per_card.reserve(per_rank.size());
            for (size_t i = 0; i < per_rank.size(); ++i) {
                const VramFacts& f = per_rank[i];
                /* Its own fixed terms: the same ones the common split charges, from this card's
                 * readings and program rather than the worst rank's. */
                const int64_t head = std::max(vram_budget_headroom_mib(cfg, i) * kMiB,
                                              f.host_reserve);
                const int64_t held = std::max<int64_t>(f.capacity - f.free - f.held_out, 0);
                const int64_t q = (int64_t)f.n_queues * f.queue_bytes + f.queue_scratch;
                const int64_t fixed = held + b.drift + head + f.arena + f.staging + q + f.prefetch +
                                      f.host_pinned;
                b.per_card.push_back(vram_budget_rank_capacity(
                    f.capacity, fixed, f.statics, f.experts, f.expert_spare,
                    cfg.vram_weights_mib, cfg.vram_kv_mib));
                b.per_card.back().expert_count = f.expert_count;
            }
            /* The smaller card (the least capacity), the expert count it holds, whether every one
             * is resident, and the largest even count it could hold fully resident with the common
             * cache: the number to give it in --expert-split. One line, only when the cards differ
             * and both sides of the split are stated here (facts[i].expert_count). */
            for (size_t i = 1; i < per_rank.size(); ++i)
                if (per_rank[i].capacity < per_rank[small_card].capacity) small_card = i;
            const VramFacts& sf = per_rank[small_card];
            const RankBudget& sr = b.per_card[small_card];
            if (sf.expert_count > 0 && sf.experts > 0) {
                const int64_t bpe = sf.experts / sf.expert_count;   /* one expert, average */
                const int64_t room = sr.claimable - sr.statics - sr.kv_mib * kMiB - sf.expert_spare;
                b.per_card[small_card].suggested = vram_budget_suggested_experts(
                    room, bpe, std::max<int64_t>(sf.expert_least, 2));
            }
            /* The common cache must fit every card after that card's own fixed terms, its static
             * weights and its expert floor (what the host pool cannot hold). Checking only the first
             * card of least capacity misses a card that is not the smallest but still short, or a
             * tied smallest card with a bigger floor. Startup refuses here, naming the card and the
             * shortfall, rather than failing at the first allocation or mid-step.
             *
             * `facts[i].expert_floor` cannot be that floor: the engine measures it against an EVEN
             * share of --host-pool-mib, but Engine::plan then re-splits the pool by each rank's
             * overflow, so a large card is measured against a share it never gets (a 32 GiB card
             * with 492 experts was refused on an even 71,250 MiB share while the re-split gave it
             * 141,359 MiB). So recompute each rank's floor against its own post-re-split share, the
             * same arithmetic Engine::plan runs. */
            std::vector<int64_t> host_share_mib(per_rank.size(), std::max<int64_t>(cfg.host_pool_mib, 0));
            {
                std::vector<int64_t> over(per_rank.size(), 0);
                for (size_t i = 0; i < per_rank.size(); ++i) {
                    /* Every weight resident less this rank's weights pool, as Engine::plan's
                     * overflow_mib (expert_vram_floor(wf, 0) is every expert plus the spare slots).
                     * The copyless-resident and disk-tier adjustments are not modelled here; they
                     * only grow a rank's host demand, so leaving them out cannot refuse a card the
                     * engine would fit. */
                    const int64_t all = per_rank[i].statics + per_rank[i].experts +
                                        per_rank[i].expert_spare;
                    over[i] = to_mib_up(all - b.per_card[i].weights_mib * kMiB);
                }
                const int64_t total_host_mib =
                    std::max<int64_t>(cfg.host_pool_mib, 0) * (int64_t)per_rank.size();
                std::vector<int64_t> split;
                if (vram_budget_host_pool_split(over, total_host_mib, &split)) {
                    std::vector<int64_t> donor_cap(per_rank.size(), 0);
                    for (size_t i = 0; i < per_rank.size(); ++i) {
                        if (over[i] <= 0) continue;
                        const int64_t stat_mib = to_mib_up(per_rank[i].statics);
                        donor_cap[i] = std::max<int64_t>(0, b.per_card[i].weights_mib - stat_mib);
                    }
                    /* As Engine::plan: any pool left after the overflows funds spare donor slots,
                     * which only grows a share and so can only make a card fit. */
                    vram_budget_host_pool_headroom(over, donor_cap, total_host_mib, &split);
                    host_share_mib = split;
                }
            }
            for (size_t i = 0; i < per_rank.size(); ++i) {
                const VramFacts& f = per_rank[i];
                const RankBudget& r = b.per_card[i];
                const int64_t fixed_i = f.capacity - r.claimable;
                const int64_t floor_i = rank_expert_floor(f.experts, f.expert_spare,
                                                          host_share_mib[i] * kMiB);
                const int64_t need_i  = fixed_i + r.statics + floor_i + r.kv_mib * kMiB;
                /* Two MiB of rounding, as everywhere in this resolver: the pools are whole MiB. */
                if (need_i <= f.capacity + 2 * kMiB) continue;
                b.report = fmt(
                    "card rank %zu (%s) cannot hold the common KV cache: it needs %s for its "
                    "fixed costs, static weights, the experts its %s host share cannot hold (%s) and "
                    "the %s cache, but has %s, short by %s. Lower --max-model-len or --max-num-seqs "
                    "(the cache), raise --host-pool-mib (the expert floor), or give this rank "
                    "fewer experts in --expert-split",
                    i, humanb(f.capacity).c_str(), humanb(need_i).c_str(),
                    humanb(host_share_mib[i] * kMiB).c_str(), humanb(floor_i).c_str(),
                    humanb(r.kv_mib * kMiB).c_str(), humanb(f.capacity).c_str(),
                    humanb(need_i - f.capacity).c_str());
                if (log) RAD_ERR("%s", b.report.c_str());
                if (out) *out = b;
                return RAD_E_NOMEM;
            }
        }
    }

    /* The common split's shortfall against the host pool, decided now that the per-card sizing has
     * run. Without per-card sizing the common split is every rank's, so the original warning stands
     * verbatim. Under per-card sizing there is nothing left to warn about: each card's weights pool
     * exactly fills the card, so a host pool that cannot hold a rank's off-card experts makes that
     * rank's floor overflow its own card -- which the refusal above has already reported, naming the
     * card and the shortfall. Warning here would only duplicate it. */
    if (log && b.per_card.empty() && common_short)
        RAD_WARN("one --max-model-len sequence's cache (%s) leaves the experts %s, short of "
                 "the %s the pinned host pool cannot hold: raise --host-pool-mib or lower "
                 "--max-model-len",
                 humanb(kv_one).c_str(), humanb(b.experts).c_str(),
                 humanb(b.expert_floor).c_str());

    /* The report: every term in the order spent. `unclaimed` includes what to_mib truncated,
     * which stays beside the headroom. */
    const int64_t granted   = cfg.vram_weights_mib * kMiB + cfg.vram_kv_mib * kMiB;
    const int64_t unclaimed = b.capacity - b.already_held - b.drift - b.arena - b.staging - b.queues -
                              b.prefetch - b.host_pinned - b.stage - granted;
    const double  ela       = b.elastic > 0 ? (double)b.elastic : 1.0;
    const std::string cap_line = claimed
        ? fmt("  fleet claim        %10s   (of %s card total; flex grows into free VRAM)\n",
              humanb(b.capacity).c_str(), humanb(phys_cap).c_str())
        : fmt("  card total         %10s\n", humanb(b.capacity).c_str());
    b.report = fmt(
        "VRAM budget, per card:\n"
        "%s"
        "  already held       %10s   measured: driver context, code objects, anything else resident\n"
        "  driver drift       %10s   what that moves by after it is read: kept free\n"
        "  activation arena   %10s   computed from the buffer plan\n"
        "  step staging       %10s   the step batch's block tables and media staging, and the\n"
        "                                  KV tiers' copy staging\n"
        "  hardware queues    %10s   %d a card at %s each, measured: the engine's streams\n"
        "  expert prefetch    %10s   the next-layer prefetch's ring of expert units and buffers\n"
        "  %-18s %10s   %s\n"
        "  ------------------------------\n"
        "  claimable          %10s\n"
        "  static weights     %10s   %s\n"
        "  ------------------------------\n"
        "  elastic            %10s   %s\n"
        "    experts          %10s   %.0f%% of it%s\n"
        "    kv cache         %10s   %.0f%% of it%s\n"
        "%s"
        "%s"
        "  ==============================\n"
        "  vram_weights       %10s   %s\n"
        "  vram_kv            %10s   %s\n"
        "  unclaimed          %10s   the headroom, the unusable above, and what MiB rounding\n"
        "                                  could not place\n",
        cap_line.c_str(), humanb(b.already_held).c_str(), humanb(b.drift).c_str(),
        humanb(b.arena).c_str(), humanb(b.staging).c_str(),
        humanb(b.queues).c_str(), b.n_queues, humanb(b.queue_bytes).c_str(), humanb(b.prefetch).c_str(),
        shared ? "left to the host" : cfg.card_headroom_mib.empty()
            ? "--gpu-headroom-mib" : "card headroom (maximum)", humanb(b.headroom).c_str(),
        shared ? "integrated graphics: this memory is the host's"
               : "left unclaimed on purpose",
        humanb(b.claimable).c_str(),
        humanb(b.statics).c_str(),
        "off the top: every rank's own shard, and not a share of anything",
        humanb(b.elastic).c_str(),
        no_kv
            ? "no KV groups: the weights take it all, and under layer_offload the part that\n"
              "                                  does not fit the pool streams less of the model\n"
              "                                  per step"
            : b.lends
            ? "the experts keep what the host pool cannot hold; the cache takes the rest\n"
              "                                  and lends what no live request holds to the "
              "expert slab"
            : "no lender: the experts first, the cache at least one full-length sequence",
        humanb(b.experts).c_str(), 100.0 * (double)b.experts / ela,
        b.expert_ceiling == 0
            ? (no_kv
                   ? " -- a dense model with no KV groups, so this share is the weights' and\n"
                     "                                  the cache keeps its 1 MiB floor"
                   : " -- a dense model, so there is no expert plane for this share to fill and the\n"
                     "                                  cache took everything it could address")
        : (b.experts >= b.expert_ceiling)
            ? " -- the whole expert plane is resident, so more would do nothing" : "",
        humanb(b.kv).c_str(), 100.0 * (double)b.kv / ela,
        (b.kv_ceiling > 0 && b.kv >= b.kv_ceiling)
            ? fmt(" -- backs %s at once, which is the worst case and\n"
                  "                                  more would be unusable",
                  ceiling_case(cfg).c_str()).c_str()
            : (b.kv_ceiling > 0
                   /* Given as a session count, comparable with --max-num-seqs. Sessions, not
                    * running requests: prefix caching holds a finished sequence's blocks for the
                    * next turn, so multi-turn demand is live sessions. When they do not fit, the
                    * cache evicts prefixes and the next turn re-prefills its whole context
                    * (radiance:prefix_cache_evictions_total). */
                   ? fmt(" -- %.0f%% backing of the worst case (%s): %.1f full-length\n"
                         "                                  sessions. With prefix caching a "
                         "finished sequence's blocks stay held\n"
                         "                                  for reuse, so the demand is live "
                         "sessions, not running requests",
                         100.0 * paged_share(b), ceiling_case(cfg).c_str(),
                         ceiling_sessions(cfg) * paged_share(b)).c_str()
                   : ""),
        b.unusable > 0
            ? fmt("    unusable         %10s   neither side could take it: both are at their "
                  "ceiling\n", humanb(b.unusable).c_str()).c_str()
            : "",
        b.stage > 0
            ? fmt("    prefill staging  %10s   out of the %s: two buffers of one layer's "
                  "non-resident experts,\n"
                  "                                  at the arena's top and lent back to the "
                  "slab while steps are small\n", humanb(b.stage).c_str(),
                  stage_from_experts ? "experts" : "cache").c_str()
            : b.stage_per_rank
            ? "    prefill staging    per rank   the ranks differ: each sizes its own ring out of "
              "its own experts\n"
              "                                  once its pools are final (the `prefill ring:` "
              "lines)\n"
            : "",
        humanb(cfg.vram_weights_mib * kMiB).c_str(), "static + experts",
        humanb(cfg.vram_kv_mib * kMiB).c_str(), "the cache's share",
        humanb(unclaimed).c_str());
    if (b.unified)
        b.report += fmt("  unified memory: the pinned host pools (%s) are charged above, in "
                        "\"claimable\", against this same ledger\n",
                        humanb(b.host_pinned).c_str());
    if (!claimed && !cfg.card_headroom_mib.empty())
        for (size_t i = 0; i < per_rank.size() && i < cfg.devices.size(); ++i)
            b.report += fmt("  card %d reserve: %s (%s)\n", cfg.devices[i],
                            humanb(vram_budget_headroom_mib(cfg, i) * kMiB).c_str(),
                            cfg.card_headroom_mib.count(cfg.devices[i])
                                ? "memory.card-headroom-mib" : "--gpu-headroom-mib");
    /* The cards differ in capacity under an uneven --expert-split: each is sized by its own memory,
     * so print each card's own budget instead of one split every rank shares. */
    if (!b.per_card.empty()) {
        b.report += fmt("  per card: each sized by its own capacity (%zu cards of differing memory; "
                        "the cache stays common)\n", b.per_card.size());
        for (size_t i = 0; i < b.per_card.size(); ++i) {
            const RankBudget& r = b.per_card[i];
            std::string experts;
            if (r.all_resident)
                experts = fmt("%s resident, all of them", humanb(r.experts).c_str());
            else
                experts = fmt("%s resident, %s off the card", humanb(r.experts).c_str(),
                              humanb(r.expert_off).c_str());
            b.report += fmt("    card %zu %10s  claimable %10s  statics %10s  weights %10s  kv %10s"
                            "  %s%s\n",
                            i, humanb(r.capacity).c_str(), humanb(r.claimable).c_str(),
                            humanb(r.statics).c_str(), humanb(r.weights_mib * kMiB).c_str(),
                            humanb(r.kv_mib * kMiB).c_str(), experts.c_str(),
                            r.unusable_mib > 0
                                ? fmt("; %s past all-resident unallocated",
                                      humanb(r.unusable_mib * kMiB).c_str()).c_str()
                                : (r.weights_mib != r.common_weights_mib
                                       ? fmt("; +%s over the common pool",
                                             humanb((r.weights_mib - r.common_weights_mib) * kMiB)
                                                 .c_str()).c_str()
                                       : ""));
        }
        /* The line the operator acts on: which card is the smaller one, how many experts it holds
         * under the current split, whether all of them are resident, and the largest even count it
         * could hold fully resident with the common cache -- the number to give it in
         * --expert-split. Printed only when both sides of the split are stated (facts
         * .expert_count), i.e. for a configured list. */
        const RankBudget& sr = b.per_card[small_card];
        if (sr.expert_count > 0) {
            const std::string holds =
                sr.all_resident ? std::string("every one is resident, so none crosses its link")
                                : fmt("%s of them are off the card",
                                      humanb(sr.expert_off).c_str());
            if (sr.suggested > 0)
                b.report += fmt(
                    "    the smaller card is rank %zu (%s); it holds %lld of a layer's routed "
                    "experts and %s. The most it could hold fully resident with the common %s cache "
                    "is %lld experts (even, and at least the routed-expert GEMM's floor): give it "
                    "that in --expert-split, the rest to the other ranks\n",
                    small_card, humanb(sr.capacity).c_str(), (long long)sr.expert_count,
                    holds.c_str(), humanb(sr.kv_mib * kMiB).c_str(), (long long)sr.suggested);
            else
                b.report += fmt(
                    "    the smaller card is rank %zu (%s); it holds %lld of a layer's routed "
                    "experts and %s. It cannot hold even the routed-expert GEMM's least fully "
                    "resident with the common %s cache: give it no experts of its own and keep them "
                    "all on the larger cards, or free this card\n",
                    small_card, humanb(sr.capacity).c_str(), (long long)sr.expert_count,
                    holds.c_str(), humanb(sr.kv_mib * kMiB).c_str());
        }
    }

    /* Resident weights that fill everything the card gives after the arena leave the cache
     * nothing; with experts the planner streams them instead, so this is a model whose fixed
     * weights alone fill the card. */
    if (cfg.vram_kv_mib <= 0 && (kv_one > 0 || (b.kv_ceiling > 0 && b.statics >= b.claimable))) {
        b.report += fmt(
            "The KV cache gets nothing: the static weights take all %s the card can give after the "
            "activation arena (%s) and the fixed costs. Keep fewer weights on the card (--placement "
            "layer_offload, the towers in host memory), shrink the arena (--max-num-batched-tokens; "
            "an image generator's --image-gen-max-pixels and --image-gen-max-refs), or use another "
            "card.\n",
            humanb(b.claimable).c_str(), humanb(b.arena).c_str());
        if (log) RAD_ERR("%s", b.report.c_str());
        if (out) *out = b;
        return RAD_E_NOMEM;
    }

    if (out) *out = b;
    return RAD_OK;
}

}  /* namespace */

int vram_budget_resolve(Config& cfg, const std::vector<VramFacts>& per_rank, VramBudget* out) {
    return resolve(cfg, per_rank, out, true);
}

int vram_budget_trial(const Config& cfg, const std::vector<VramFacts>& per_rank, VramBudget* out) {
    Config c = cfg;
    return resolve(c, per_rank, out, false);
}

/* The largest even routed-expert count `room_bytes` holds fully resident, given one expert's bytes.
 * The floor is rounded up to an even number, since the split's step is 2; and 0 is returned when not
 * even the floor fits, so a caller never reports a count the card cannot hold. */
int64_t vram_budget_suggested_experts(int64_t room_bytes, int64_t bytes_per_expert, int64_t least) {
    if (least < 2) least = 2;
    if (least % 2) ++least;         /* even: the quantised GEMM keeps two tables by parity */
    if (bytes_per_expert <= 0) return 0;
    int64_t n = room_bytes > 0 ? room_bytes / bytes_per_expert : 0;
    n -= n % 2;
    if (n < least) return 0;        /* not even the kernels' floor fits: no count to suggest */
    return n;
}

RankBudget vram_budget_rank_capacity(int64_t capacity, int64_t fixed, int64_t statics,
                                     int64_t experts, int64_t expert_spare,
                                     int64_t common_weights_mib, int64_t common_kv_mib) {
    RankBudget r;
    r.capacity = capacity;
    r.claimable = std::max<int64_t>(capacity - std::max<int64_t>(fixed, 0), 0);
    r.statics = std::min(std::max<int64_t>(statics, 0), r.claimable);
    r.common_weights_mib = common_weights_mib;
    r.weights_mib = common_weights_mib;
    r.kv_mib = common_kv_mib;
    /* The room this card has above the common pools: its own claimable memory less what the common
     * split already gave it. weights_mib is statics + experts, so the statics are inside the pool,
     * not double counted. The card the common split was sized against has none; a larger one has its
     * extra capacity. */
    r.surplus = r.claimable - (common_weights_mib + common_kv_mib) * kMiB;
    /* The most this card can usefully hold: every one of its experts resident plus the slab's spare
     * slots, on top of its statics. Rounding the cap up is safe (a few spare bytes); the surplus is
     * rounded down so the pool never asks for more than the card gave. */
    const int64_t cap_mib =
        std::max<int64_t>(common_weights_mib,
                          to_mib_up(r.statics + std::max<int64_t>(experts, 0) +
                                    std::max<int64_t>(expert_spare, 0)));
    if (r.surplus > 0) {
        const int64_t surplus_mib = to_mib(r.surplus);
        const int64_t grown = std::min(common_weights_mib + surplus_mib, cap_mib);
        r.weights_mib = grown;
        r.unusable_mib = std::max<int64_t>(common_weights_mib + surplus_mib - cap_mib, 0);
    }
    /* Experts resident: whatever of the plane the weights pool holds past its statics. Past the
     * plane the pool holds spare slots (nothing to place); short of it, the rest streams. */
    const int64_t plane = std::max<int64_t>(experts, 0);
    const int64_t on_card = std::max<int64_t>(r.weights_mib * kMiB - r.statics, 0);
    r.experts = std::min(plane, on_card);
    r.expert_off = std::max<int64_t>(plane - r.experts, 0);
    r.all_resident = r.expert_off == 0;
    return r;
}

RankSplit vram_budget_rank_split(int64_t common_weights_mib, int64_t common_kv_mib,
                                 int64_t need_kv_mib, int64_t weights_cap_bytes) {
    RankSplit s;
    s.weights_mib = common_weights_mib;
    s.kv_mib      = common_kv_mib;
    if (need_kv_mib < 0 || need_kv_mib >= common_kv_mib) return s;
    const int64_t saved = common_kv_mib - need_kv_mib;
    /* At least the common weights pool and at most every weight resident: the weights pool is one
     * allocation, so MiB this rank could never place stay unclaimed rather than allocated empty. */
    const int64_t cap   = std::max(common_weights_mib, to_mib_up(weights_cap_bytes));
    const int64_t grown = std::min(common_weights_mib + saved, cap);
    s.kv_mib       = need_kv_mib;
    s.weights_mib  = grown;
    s.unusable_mib = saved - (grown - common_weights_mib);
    s.resplit      = true;
    return s;
}

RankStage vram_budget_rank_stage(int64_t weights_mib, int64_t statics, int64_t experts,
                                 int64_t layer_max, int64_t pool_room_mib) {
    RankStage st;
    st.weights_mib = weights_mib;
    if (experts <= 0 || layer_max <= 0) return st;
    const int64_t on_card = std::max<int64_t>(weights_mib * kMiB - statics, 0);
    st.off_card = std::max<int64_t>(experts - on_card, 0);
    if (st.off_card <= 0) return st;   /* every expert resident: nothing to stage */
    const int64_t ring = 2 * stage_buffer(st.off_card, experts, layer_max);
    /* Whole MiB, rounded up, so the weights pool plus the ring stay within the pool it had. */
    const int64_t cut = to_mib_up(ring);
    if (cut > pool_room_mib || cut * kMiB >= on_card) {
        st.no_room = true;
        return st;
    }
    st.stage       = ring;
    st.weights_mib = weights_mib - cut;
    st.pool_mib    = cut;
    return st;
}

/* What a fleet grants against (docs/MULTIMODEL.md §6.3): the same fixed terms resolve() charges,
 * plus the floor or the ceiling of the two elastic shares. */
void vram_budget_need(const std::vector<VramFacts>& per_rank, int64_t* need, int64_t* want) {
    int64_t arena = 0, staging = 0, prefetch = 0, queues = 0, statics = 0, floor = 0, kv_one = 0,
            experts = 0, expert_spare = 0, kv_ceiling = 0, host_pinned = 0;
    for (const VramFacts& f : per_rank) {
        arena = std::max(arena, f.arena);
        staging = std::max(staging, f.staging);
        prefetch = std::max(prefetch, f.prefetch);
        queues = std::max(queues, (int64_t)f.n_queues * f.queue_bytes + f.queue_scratch);
        statics = std::max(statics, f.statics);
        floor = std::max(floor, f.expert_floor);
        kv_one = std::max(kv_one, f.kv_one);
        experts = std::max(experts, f.experts);
        expert_spare = std::max(expert_spare, f.expert_spare);
        kv_ceiling = std::max(kv_ceiling, f.kv_ceiling);
        if (f.unified) host_pinned = std::max(host_pinned, f.host_pinned);
    }
    const int64_t fixed = kDriverDrift + arena + staging + prefetch + queues + host_pinned + statics;
    const int64_t exp_total = experts > 0 ? experts + expert_spare : 0;
    /* MiB of rounding on each pool, as resolve() rounds them up out of the claim. */
    *need = fixed + std::min(floor, exp_total) + kv_one + 2 * kMiB;
    *want = fixed + exp_total + std::max(kv_ceiling, kv_one) + 2 * kMiB;
}

bool vram_budget_host_pool_split(const std::vector<int64_t>& overflow_mib, int64_t total_host_mib,
                                 std::vector<int64_t>* out_mib) {
    if (!out_mib || overflow_mib.size() <= 1 || total_host_mib <= 0) return false;
    const size_t n = overflow_mib.size();
    std::vector<int64_t> over(n, 0);
    int64_t sum = 0;
    bool same = true;
    for (size_t i = 0; i < n; ++i) {
        over[i] = std::max<int64_t>(0, overflow_mib[i]);
        sum += over[i];
        if (over[i] != over[0]) same = false;
    }
    if (same || sum == 0) return false;
    if (sum <= total_host_mib) {
        *out_mib = std::move(over);
        return true;
    }
    out_mib->assign(n, 0);
    int64_t used = 0;
    for (size_t i = 0; i < n; ++i) {
        const int64_t share = (int64_t)(((__int128)total_host_mib * over[i]) / sum);
        (*out_mib)[i] = std::min(over[i], share);
        used += (*out_mib)[i];
    }
    int64_t rem = total_host_mib - used;
    while (rem > 0) {
        bool progressed = false;
        for (size_t i = 0; i < n && rem > 0; ++i) {
            if ((*out_mib)[i] < over[i]) {
                ++(*out_mib)[i];
                --rem;
                progressed = true;
            }
        }
        if (!progressed) break;
    }
    return true;
}

int64_t vram_budget_host_pool_headroom(const std::vector<int64_t>& overflow_mib,
                                       const std::vector<int64_t>& donor_cap_mib,
                                       int64_t total_host_mib, std::vector<int64_t>* host_mib) {
    if (!host_mib || host_mib->size() != overflow_mib.size() ||
        donor_cap_mib.size() != overflow_mib.size() || total_host_mib <= 0)
        return 0;
    const size_t n = overflow_mib.size();
    int64_t sum = 0, over_sum = 0, cap_sum = 0;
    std::vector<int64_t> cap(n, 0);
    for (size_t i = 0; i < n; ++i) {
        sum += std::max<int64_t>(0, (*host_mib)[i]);
        if (overflow_mib[i] > 0 && donor_cap_mib[i] > 0) {
            cap[i] = donor_cap_mib[i];
            over_sum += overflow_mib[i];
            cap_sum += cap[i];
        }
    }
    const int64_t spare = std::min(total_host_mib - sum, cap_sum);
    if (spare <= 0 || over_sum <= 0) return 0;

    int64_t given = 0;
    for (size_t i = 0; i < n; ++i) {
        if (cap[i] <= 0) continue;
        const int64_t add = std::min(cap[i], (int64_t)(((__int128)spare * overflow_mib[i]) / over_sum));
        (*host_mib)[i] += add;
        cap[i] -= add;
        given += add;
    }
    int64_t rem = spare - given;
    while (rem > 0) {
        bool progressed = false;
        for (size_t i = 0; i < n && rem > 0; ++i) {
            if (cap[i] > 0) {
                ++(*host_mib)[i];
                --cap[i];
                ++given;
                --rem;
                progressed = true;
            }
        }
        if (!progressed) break;
    }
    return given;
}

}  /* namespace rad */
