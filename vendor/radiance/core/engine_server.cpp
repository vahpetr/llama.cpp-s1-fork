/* engine_server.cpp -- Engine::run_server(): HTTP/WS server wiring, liveview/dashboard snapshots,
 * model calibration hooks, and multimodal/generator adapters. */
#include "engine_priv.h"
#include "gen/driver.h"
#include "gen/audio_driver.h"
#include "gen/video_driver.h"
#include "gen/restoration_driver.h"
#include "gen/shape_driver.h"
#include "gen/filter_driver.h"
#include "mm/processor.h"
#include "mm/media.h"
#include "build/rad_build.h"
#include "device/device.h"
#include "format/radfile.h"
#include "gen_config.h"
#include "sched/scheduler.h"
#include "server/bridges.h"
#include "server/front.h"
#include "server/server.h"
#include "server/sink.h"
#include "server/liveview.h"
#include "text/tokenizer.h"
#include "util/stallwatch.h"

#include "rad_align.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace rad {


/* The template loader warns on its own about a missing or broken template; this only decides
 * whether the chat endpoint exists. The reply format is the architecture plugin's when it declares
 * one, else derived from the template. */
bool Engine::init_chat(server::ChatTemplateBridge* chat) {
    if (!vocab_ || vocab_->chat_template().empty() ||
        chat->init(*vocab_, rad_tools_chat_format(plugins_, meta_), plugins_.arch_plugin) < 0 ||
        !chat->ready())
        return false;
    if (!cfg_.keep_tokens.empty()) chat->set_keep_tokens(*vocab_, cfg_.keep_tokens);
    return true;
}

/* What a chat request is parsed under that the configuration and the container decide. */
int Engine::chat_options(server::ServerOptions& o) {
    o.model_id = !cfg_.served_model_name.empty() ? cfg_.served_model_name
               : meta_.name && *meta_.name       ? meta_.name : "radiance";
    if (cfg_.served_model_name.empty())
        decide("--served-model-name", o.model_id,
               meta_.name && *meta_.name ? "the name the container states"
                                         : "the container states no name");
    o.max_seqs = cfg_.max_seqs;
    /* `n` fans one request out over the batch, so the default scales with --max-num-seqs; the
     * floor of 8 keeps a small batch from refusing what it would queue. */
    o.max_n    = cfg_.max_n > 0 ? (int)cfg_.max_n : (int)std::max<int64_t>(o.max_n, cfg_.max_seqs);
    if (cfg_.max_n <= 0)
        decide("--max-n", std::to_string(o.max_n), "the larger of 8 and --max-num-seqs");
    o.max_ctx  = cfg_.max_ctx ? cfg_.max_ctx : meta_.n_ctx_train;
    o.default_reasoning_effort = cfg_.reasoning_effort;
    o.reasoning_effort_map = cfg_.reasoning_effort_map;
    o.default_thinking_budget = cfg_.thinking_token_budget;
    o.reasoning_effort_budgets = cfg_.reasoning_effort_budgets;
    if (!gen_) {
        /* The four sampler defaults a file can state: the served value and, per field, its
         * source. A generator samples by its own rules and serves no text requests. */
        GenSampling stated;
        std::string src;
        o.default_sampling =
            resolve_sampling_defaults(meta_, file_ != nullptr, cfg_, &stated, &src);
        for (const GenFieldSource& f : gen_sampling_sources(stated, src, o.default_sampling, cfg_))
            decide(f.flag, f.value, f.why);
    }
    o.default_dry_breakers_set = cfg_.sample_dry_seq_breakers.has_value();
    /* -1 keeps ServerOptions' default, `auto` (0), resolved per request against the context, so
     * it needs a known context. */
    if (cfg_.default_max_tokens >= 0) o.default_max_tokens = cfg_.default_max_tokens;
    if (o.default_max_tokens == 0 && o.max_ctx <= 0) {
        RAD_ERR("a request that names no max_tokens gets what the context leaves after its prompt "
                "(--default-max-tokens auto), and this model states no context; pass "
                "--max-model-len, or --default-max-tokens N");
        return RAD_E_INVAL;
    }
    o.max_tokens_cap  = cfg_.max_tokens_cap;
    o.queue_depth     = cfg_.max_queued_requests;      /* 0: the server's 8 x max_seqs */
    o.max_stops       = cfg_.max_stop_strings;
    o.max_stop_bytes  = cfg_.max_stop_bytes;
    o.default_template_kwargs = cfg_.chat_template_kwargs;
    o.reasoning_format = cfg_.reasoning_format;
    return RAD_OK;
}

/* The model's tokenizer and template alone, built as run_server builds them; logprobs, media,
 * files, control vectors and the grammar engine are left out, so a request needing them is
 * refused here and the caller asks the loaded model instead. */
int Engine::prompt_server(const Config& cfg, std::shared_ptr<server::Server>* out) {
    struct Held {
        std::unique_ptr<server::TokenizerBridge> tok;
        server::ChatTemplateBridge               chat;
        std::unique_ptr<server::Server>          srv;
    };
    out->reset();
    Engine e(cfg);
    EngineScope es(e.owner_, cfg.served_model_name.c_str());
    RAD_TRY(e.read_metadata());
    RAD_TRY(e.read_vocab());
    auto h = std::make_shared<Held>();
    if (!e.init_chat(&h->chat)) return RAD_E_UNSUPPORTED;
    h->tok = std::make_unique<server::TokenizerBridge>(e.vocab_);
    server::ServerOptions o{};
    RAD_TRY(e.chat_options(o));
    server::Deps d{};
    d.tok  = h->tok.get();
    d.chat = &h->chat;
    h->srv = std::make_unique<server::Server>(d, o);
    /* The checks run_server stops on, and the efforts the template takes, which a render reads. */
    std::string kw_why, eff_why;
    h->srv->check_template_defaults(&kw_why, &eff_why);
    h->srv->probe_reasoning_efforts();
    if (!kw_why.empty() || !h->srv->check_reasoning_effort_map().empty() ||
        !h->srv->check_thinking_budget().empty())
        return RAD_E_INVAL;
    *out = std::shared_ptr<server::Server>(h, h->srv.get());
    return RAD_OK;
}

/* The HTTP server over the engine. `/v1/completions`, `/v1/chat/completions`, `/v1/models`,
 * `/metrics` and `/health` are live. `/v1/embeddings` answers 501 unless the program is an
 * embedding program, and so do image, video and audio content parts unless the program declared an
 * encoder that accepts them (MEDIA, below). The chat endpoint answers 501 only when the model has
 * no chat template: a guessed template is a guessed prompt format. With one, the template's
 * grammar and lazy triggers reach the sampler and its derived reply parser comes back through
 * IChatTemplate::apply. */
int Engine::run_server() {
    /* The rank-0 sampler lets admission refuse, by name, a request whose sampling stage has no
     * kernel (IScheduler::admit). The tiers are passed even when they move nothing, because they
     * hold the session table the sessions view reads. */
    server::SchedulerBridge sched_bridge(&sched_, ranks_.empty() ? nullptr : &ranks_[0]->sampler,
                                        ranks_.empty() ? nullptr : &ranks_[0]->tiers);
    /* The dashboard names LoRA slots the same way the scheduler indexes them. */
    sched_bridge.set_lora_names([this] { return lora_names(); });
    server::TokenizerBridge tok_bridge(vocab_);
    server::ChatTemplateBridge chat_bridge;
    server::GrammarBridge grammar_bridge(vocab_view_.get());

    /* One snapshot function feeds both the live view (spec §16) and the web dashboard, so they
     * cannot disagree. It runs on the drawing thread and must not slow the engine: it reads the
     * scheduler's published copy (Scheduler::publish), the driver's VRAM counter, and rank 0's
     * plan, immutable after start().
     *
     * The cards' fixed facts are read once here, before serving: rad_dev_props enters the device
     * runtime (properties, device switch, free-memory query, peer walk) and also opens the counter
     * dev_vram_used reads. */
    std::vector<server::CardStat> card_facts;
    for (const auto& r : ranks_) {
        RadDeviceProps pr{};
        if (rad_dev_props(r->device, &pr) < 0) continue;
        server::CardStat c;
        c.index      = r->device;
        c.name       = pr.name;
        c.vram_total = pr.vram_bytes;
        card_facts.push_back(std::move(c));
    }
    server::LiveView::Source snap = [this, &sched_bridge, card_facts](server::LiveSnapshot& s) {
        server::snapshot_from(sched_bridge.metrics(), &s);
        s.model = meta_.name && *meta_.name ? meta_.name : "radiance";

        s.cards.clear();
        for (const server::CardStat& f : card_facts) {
            /* vram_used is sampled per call. A card whose counter cannot be read is left out.
             * Utilisation, power and temperature stay 0 ("not sampled"): the device layer does
             * not expose them. */
            int64_t used = 0;
            if (dev_vram_used(f.index, &used) != RAD_OK) continue;
            server::CardStat c = f;
            c.vram_used = used;
            s.cards.push_back(std::move(c));
        }

        /* The expert plane from rank 0's placement plan; empty for a dense model, and the
         * renderers then omit the panel. */
        s.experts = server::ExpertPlane{};
        if (!ranks_.empty()) {
            const Plan& p = ranks_[0]->plan;
            /* Read once for both the expert and link halves of the panel, so they agree. */
            const MoverStats ms = ranks_[0]->mover.stats();
            int32_t n_layer = 0, n_expert = 0;
            for (const MoveUnit& mu : p.units)
                if (mu.expert >= 0) {
                    n_layer  = std::max(n_layer,  mu.layer + 1);
                    n_expert = std::max(n_expert, mu.expert + 1);
                }
            if (n_layer > 0 && n_expert > 0) {
                s.experts.n_layers  = n_layer;
                s.experts.n_experts = n_expert;
                s.experts.tier.assign((size_t)n_layer * (size_t)n_expert, (uint8_t)Tier::VRAM);
                /* The live tier when the heat engine runs, else the plan's (where a unit started).
                 * tier_published is the HTTP-readable mirror HeatEngine::set_tier keeps; reading
                 * the dispatch thread's own tier_ here would be a data race. */
                const HeatEngine& heat = ranks_[0]->heat;
                const bool live_tier = heat.enabled();
                s.experts.heat_enabled = live_tier;
                s.experts.layer_units.assign((size_t)n_layer, 0);
                s.experts.layer_resident.assign((size_t)n_layer, 0);
                for (size_t u = 0; u < p.units.size(); ++u) {
                    const MoveUnit& mu = p.units[u];
                    if (mu.expert < 0 || mu.layer < 0) continue;
                    const Tier t = live_tier ? heat.tier_published((int32_t)u) : mu.tier;
                    s.experts.tier[(size_t)mu.layer * (size_t)n_expert + (size_t)mu.expert]
                        = (uint8_t)t;
                    /* Count residency over units, not plane cells: the plane is a rectangle a
                     * model need not fill (a draft head's expert count can differ), and empty
                     * cells default to VRAM. */
                    const int ti = (int)t >= 0 && (int)t < kTierCount ? (int)t : (int)Tier::SSD;
                    s.experts.units[ti]++;
                    s.experts.bytes[ti] += mu.bytes;
                    s.experts.n_units++;
                    s.experts.total_bytes += mu.bytes;
                    if (mu.movable) s.experts.movable++;
                    s.experts.layer_units[(size_t)mu.layer]++;
                    if (t == Tier::VRAM) s.experts.layer_resident[(size_t)mu.layer]++;
                }
                s.experts.promotions   = (int64_t)ms.promotions;
                s.experts.demotions    = (int64_t)ms.demotions;
                s.experts.no_record    = (int64_t)ms.no_record;
                s.experts.starved_slab = (int64_t)ms.starved_slab;
                s.experts.starved_pool = (int64_t)ms.starved_pool;
                s.experts.pool_claims        = (int64_t)ms.pool_claims;
                s.experts.pool_returns       = (int64_t)ms.pool_returns;
                s.experts.pool_starved_full  = (int64_t)ms.pool_starved_full;
                s.experts.pool_squeezes      = (int64_t)ms.pool_squeezes;
                s.experts.pool_gap_bytes     = (int64_t)ms.pool_gap_bytes;
                s.experts.pool_claimed_bytes = (int64_t)ms.pool_claimed_bytes;
                s.experts.quarantined  = (int64_t)ms.quarantined;
                s.experts.stage_layers   = (int64_t)ms.stage_layers;
                s.experts.staged_units   = (int64_t)ms.staged_units;
                s.experts.staged_bytes   = (int64_t)ms.staged_bytes;
                s.experts.stage_overflow = (int64_t)ms.stage_overflow;
                s.experts.stage_copies   = (int64_t)ms.stage_copies;
                s.experts.flex_bytes    = ranks_[0]->mover.flex_used_bytes();
                s.experts.flex_capacity = ranks_[0]->mover.flex_offered_bytes();
                /* The heat engine's decision counts (the mover counts bytes): dispatches that
                 * proposed nothing and why, and whether a promotion was a first (investment) or a
                 * readmit of a just-demoted unit (pure loss). */
                const HeatStats hs = heat.stats();
                s.experts.dispatches        = (int64_t)hs.dispatches;
                s.experts.refused           = (int64_t)hs.refused;
                s.experts.no_candidate      = (int64_t)hs.no_candidate;
                s.experts.distinct_promoted = (int64_t)hs.distinct_promoted;
                s.experts.readmits          = (int64_t)hs.readmits;
                /* The routed hit rate: residency describes the plan, this describes the traffic. */
                s.experts.routed            = (int64_t)hs.routed;
                s.experts.routed_resident   = (int64_t)hs.routed_resident;

            }

            /* The link panel. All-reduce counts come from rank 0 only: the ranks are symmetric,
             * so summing would double them. Moves and streamed experts are summed over ranks:
             * each rank moves its own shard over its own link. `world` lets a reader recover the
             * per-card figure to compare against one link's ceiling. */
            s.passes.present = true;
            for (const auto& rk : ranks_) {
                const Ctx::PassCounts pc = rk->ctx.pass_counts();
                s.passes.played         += pc.played;
                s.passes.recorded       += pc.recorded;
                s.passes.audited        += pc.audited;
                s.passes.issued_unkeyed += pc.issued_unkeyed;
                s.passes.issued_refused += pc.issued_refused;
                s.passes.issued_first   += pc.issued_first;
                s.passes.dispatched     += pc.dispatched;
                s.passes.unordered      += pc.unordered;
            }

            s.link.present        = true;
            s.link.world          = (int)ranks_.size();
            s.link.ranks.clear();
            s.link.ar_calls       = ranks_[0]->ctx.ar_calls();
            s.link.ar_bytes       = ranks_[0]->ctx.ar_bytes();
            s.link.h2d_bytes = s.link.d2h_bytes = s.link.ssd_reads = 0;
            s.link.ssd_bytes = s.link.prefetched = s.link.prefetch_bytes = 0;
            s.link.stream_bytes = s.link.staged_bytes = 0;
            s.link.ssd_staging_bytes = s.link.ssd_promoted_bytes = 0;
            s.link.ssd_deposits = s.link.ssd_deposit_bytes = 0;
            s.link.pool_evictions = 0;
            s.link.kv_stream_bytes = 0;
            s.link.kv_streaming = cfg_.kv_resident > 0;   /* zeroed here if the arch refused it */
            /* The ring's depth, not the flag: KVStreamStats::resident_blocks sums the device pool
             * of every group that really runs a window under its context, so this is zero when
             * --kv-resident was asked for and nothing streams anyway. */
            s.link.kv_stream_active = ranks_[0]->kv.stream_stats().resident_blocks > 0;
            for (const auto& rk : ranks_) {
                const MoverStats rms = rk->mover.stats();
                s.link.h2d_bytes      += (int64_t)rms.h2d_bytes;
                s.link.d2h_bytes      += (int64_t)rms.d2h_bytes;
                s.link.ssd_reads      += (int64_t)rms.ssd_reads;
                s.link.ssd_bytes      += (int64_t)rms.ssd_bytes;
                s.link.ssd_staging_bytes += (int64_t)rms.ssd_staging_bytes;
                s.link.ssd_promoted_bytes += (int64_t)rms.ssd_promoted_bytes;
                s.link.ssd_deposits    += (int64_t)rms.ssd_deposits;
                s.link.ssd_deposit_bytes += (int64_t)rms.ssd_deposit_bytes;
                s.link.pool_evictions   += (int64_t)rms.pool_evictions;
                s.link.prefetched     += (int64_t)rms.prefetched;
                s.link.prefetch_bytes += (int64_t)rms.prefetch_bytes;
                s.link.staged_bytes   += (int64_t)rms.staged_bytes;
                if (rk->heat.enabled()) s.link.stream_bytes += (int64_t)rk->heat.stats().stream_bytes;
                /* Rank by rank as well (LinkStat::Rank). */
                server::LinkStat::Rank lr;
                lr.ar_calls       = rk->ctx.ar_calls();
                lr.ar_bytes       = rk->ctx.ar_bytes();
                lr.h2d_bytes      = (int64_t)rms.h2d_bytes;
                lr.d2h_bytes      = (int64_t)rms.d2h_bytes;
                lr.prefetch_bytes = (int64_t)rms.prefetch_bytes;
                lr.staged_bytes   = (int64_t)rms.staged_bytes;
                lr.promotions     = (int64_t)rms.promotions;
                lr.demotions      = (int64_t)rms.demotions;
                const bool live = rk->heat.enabled();
                if (live) {
                    const HeatStats rhs = rk->heat.stats();
                    lr.stream_bytes    = (int64_t)rhs.stream_bytes;
                    lr.routed          = (int64_t)rhs.routed;
                    lr.routed_resident = (int64_t)rhs.routed_resident;
                }
                for (size_t u = 0; u < rk->plan.units.size(); ++u) {
                    const MoveUnit& mu = rk->plan.units[u];
                    if (mu.expert < 0 || mu.layer < 0) continue;
                    const Tier t = live ? rk->heat.tier_published((int32_t)u) : mu.tier;
                    lr.units++;
                    if (t == Tier::VRAM) lr.units_vram++;
                    else if (t == Tier::HostPinned) lr.units_pinned++;
                }
                s.link.ranks.push_back(lr);
            }
            /* Card to card: what each rank's collectives sent to each rank (Ctx::traffic). */
            {
                static const char* const kRoute[] = { "oneshot", "twoshot", "twoshot_coded", "lossy", "gather" };
                const int w = (int)ranks_.size();
                std::vector<Ctx::LinkTraffic> tr;
                for (auto& rk : ranks_) tr.push_back(rk->ctx.traffic());
                s.link.ar_routes.clear();
                s.link.ar_uncounted_calls = 0;
                s.link.ar_traffic = w <= Ctx::kTrafficRanks && !tr.empty() && tr[0].present;
                if (s.link.ar_traffic) {
                    for (int i = 0; i < Ctx::kTrafficRoutes; ++i) s.link.ar_routes.push_back({ kRoute[i], 0, 0 });
                    for (int r = 0; r < w; ++r) {
                        auto& lr = s.link.ranks[(size_t)r];
                        lr.ar_to.assign((size_t)w, 0);
                        for (int q = 0; q < w; ++q) {
                            lr.ar_to[(size_t)q] = tr[(size_t)r].to[q];
                            lr.ar_out_bytes += tr[(size_t)r].to[q];
                            lr.ar_in_bytes  += tr[(size_t)q].to[r];
                        }
                        for (int i = 0; i < Ctx::kTrafficRoutes; ++i) {
                            s.link.ar_routes[(size_t)i].calls += tr[(size_t)r].route_calls[i];
                            s.link.ar_routes[(size_t)i].bytes += tr[(size_t)r].route_bytes[i];
                        }
                        s.link.ar_uncounted_calls += tr[(size_t)r].uncounted;
                    }
                }
            }
            /* KV streaming: only rank 0's resolve counters are read -- every rank sees the same
             * misses by design -- so the figure takes the world factor to reach all cards, the
             * way the summed move rows sit there. The counters ride the step's ctl read; nothing
             * here costs a step. */
            if (s.link.kv_streaming)
                s.link.kv_stream_bytes =
                    (int64_t)ranks_[0]->kv.stream_stats().bytes_in * (int64_t)ranks_.size();
        }
    };

    server::Deps d{};
    d.sched = &sched_bridge;
    d.background = &background_jobs_;
    d.front = front_;
    /* Disaggregated prefill (docs/DISAGG.md): either end only with the tiers' transfer on, which
     * is what gives the engine a parcel layout. */
    if (!gen_ && parcel_layout_.valid() &&
        (!cfg_.prefill_model.empty() || parcel_pool_)) {
        d.handoff.stats = [this] {
            const HandoffStats s = handoff_stats();
            server::HandoffCounters c;
            c.on = true;
            c.exports = s.exports;             c.export_failed = s.export_failed;
            c.export_bytes = s.export_bytes;   c.export_ns = s.export_ns;
            c.pool_bytes = s.pool.cap_bytes;   c.pool_in_use_bytes = s.pool.in_use_bytes;
            c.pool_refused = s.pool.refused;
            c.imports = s.imports;             c.import_entries = s.import_entries;
            c.import_bytes = s.import_bytes;   c.import_ns = s.import_ns;
            c.import_refused = s.import_refused; c.import_short = s.import_short;
            c.import_failed = s.import_failed;
            c.p2p_stream_chunks_out = s.p2p_stream_chunks_out;
            c.p2p_stream_chunks_in = s.p2p_stream_chunks_in;
            c.p2p_backpressure_ns = s.p2p_backpressure_ns;
            c.p2p_ring_cap_slots = s.p2p_ring_cap_slots;
            c.p2p_ring_free_slots = s.p2p_ring_free_slots;
            return c;
        };
    }
    if (!gen_ && parcel_layout_.valid()) {
        d.handoff.layout = [this] { return parcel_layout(); };
        if (!cfg_.prefill_model.empty()) {
            d.handoff.prefill_model = cfg_.prefill_model;
            d.handoff.range = [this](const std::vector<int32_t>& prompt, int64_t* from,
                                     int64_t* to) { return handoff_range(prompt, from, to); };
        }
        if (parcel_pool_) {
            d.handoff.take = [this](int64_t from, int64_t to, const ParcelLayout& want) {
                return parcel_take(from, to, want);
            };
            d.handoff.probe_prefix = [this](const std::vector<int32_t>& prompt) -> int64_t {
                if (ranks_.empty() || !ranks_[0]->prefix.enabled() || prompt.empty()) return 0;
                static const std::vector<MMContentKey> kNoMedia;
                const auto lk = sched_.hold();
                const CacheHit hit = ranks_[0]->prefix.probe_hit(prompt, kNoMedia);
                return ranks_[0]->kv.checkpoint_bytes() > 0 ? hit.n_linear_tokens : hit.n_attn_tokens;
            };
        }
    }
    d.tok   = &tok_bridge;
    d.grammar = &grammar_bridge;
    d.live  = snap;
    d.stuck_ms = [] { return dev_stuck_ms(); };
    d.save_prefix_cache = [this](const std::string& path,
                                 server::Deps::PrefixCacheSaveResult* out,
                                 std::string* why) -> int {
        PrefixSaveStats st;
        const int rc = save_prefix_cache(path, &st, why);
        if (rc == RAD_OK && out) {
            out->path      = std::move(st.path);
            out->entries   = st.entries;
            out->tokens    = st.tokens;
            out->snapshots = st.snapshots;
            out->sessions  = st.sessions;
            out->bytes     = st.bytes;
        }
        return rc;
    };
    /* The control vector, when one was found. The admin endpoint flips the
     * default through this; nothing rebuilds a graph, so a toggle takes effect on the next request
     * and leaves the running ones alone. */
    if (cvec_.loaded()) {
        d.control_vector.available  = [this] { return cvec_loaded(); };
        d.control_vector.get_default = [this] { return cvec_default_on(); };
        d.control_vector.set_default = [this](bool on) { set_cvec_default(on); };
        d.control_vector.is_add      = [this] { return !cvec_slotted() && cvec_.mode == CvecMode::Add; };
        d.control_vector.json        = [this] { return cvec_json(); };
        if (cvec_slotted()) {
            d.control_vector.acquire = [this](const std::string& n, CvecSlots::Lease* l,
                                              std::string* e) { return cvec_acquire(n, l, e); };
            d.control_vector.enable_default = [this](std::string* e) {
                return cvec_slots_->enable_default(&cvec_default_, e);
            };
            d.control_vector.list    = [this] { return cvec_list_json(); };
            d.control_vector.upload  = [this](const std::string& n, std::vector<uint8_t> b,
                                              const CvecTune& t, std::string* e) {
                return cvec_upload_bytes(n, std::move(b), t, e);
            };
            d.control_vector.upload_path = [this](const std::string& n, const std::string& p,
                                                  const CvecTune& t, std::string* e) {
                return cvec_upload_path(n, p, t, e);
            };
            d.control_vector.retune  = [this](const std::string& n, const CvecTune& t,
                                              std::string* e) { return cvec_retune(n, t, e); };
            d.control_vector.remove  = [this](const std::string& n, std::string* e) {
                return cvec_remove(n, e);
            };
        }
    }

    /* An embedding model serves /v1/embeddings and no chat. Its named prompts are the checkpoint's
     * sentence-transformers configuration (`sentence_transformers.prompts.*`); a `messages` input
     * renders through its chat template. */
    struct EmbedInfo final : server::IEmbedder {
        int64_t d = 0, n = 0;
        const RadModelMeta* meta = nullptr;
        server::IChatTemplate* tpl = nullptr;
        int64_t dim() const override { return d; }
        int64_t max_input() const override { return n; }
        bool prompt(const std::string& name, std::string* text) const override {
            const std::string key = "sentence_transformers.prompts." + name;
            const char* v = rad_meta_gets(meta, key.c_str(), nullptr);
            if (!v) return false;
            *text = v;
            return true;
        }
        std::string default_prompt() const override {
            const char* v = rad_meta_gets(meta, "sentence_transformers.default_prompt_name", "");
            return v ? std::string(v) : std::string();
        }
        server::IChatTemplate* message_template() const override { return tpl; }
        const RadModelMeta* metadata() const override { return meta; }
    } embed_info;
    embed_info.d = pooled_dim_;
    embed_info.n = cfg_.max_tok;
    embed_info.meta = &meta_;
    if (embedding_) d.embed = &embed_info;
    std::string embed_why;
    const int embed_rc = server::check_embedding_template(
        d.embed, !cfg_.override_chat_template.empty(), &embed_why);
    if (embed_rc < 0) {
        RAD_ERR("%s", embed_why.c_str());
        return embed_rc;
    }

    /* An image model's template is its conditioning network's; nothing is served as chat. */
    const bool have_tpl = !gen_ && init_chat(&chat_bridge);
    if (embedding_) {
        /* No chat endpoint: the model's template, when it has one, renders a `messages` input. */
        if (have_tpl) embed_info.tpl = &chat_bridge;
    } else if (have_tpl) {
        d.chat = &chat_bridge;
    } else if (!gen_) {
        RAD_WARN("no chat template in this container; /v1/chat/completions will answer 501 and "
                 "/v1/completions is the endpoint to use");
    }

    server::ServerOptions o{};
    o.embedding_model = embedding_;
    o.image_model = img_gen_ != nullptr;
    o.audio_model = aud_gen_ != nullptr;
    o.voice_dir = cfg_.voice_dir;
    o.aligner = cfg_.aligner;
    if (!o.aligner.empty() && !aud_gen_) {
        RAD_ERR("--aligner %s: this model makes no speech to align (it declares no audio "
                "generator)", o.aligner.c_str());
        return RAD_E_INVAL;
    }
    if (!o.voice_dir.empty()) {
        std::error_code ec;
        if (!std::filesystem::is_directory(o.voice_dir, ec)) {
            RAD_ERR("--voice-dir %s: not a directory", o.voice_dir.c_str());
            return RAD_E_INVAL;
        }
    }
    o.video_model = vid_gen_ != nullptr;
    o.shape_model = shp_gen_ != nullptr;
    o.filter_model = flt_gen_ != nullptr || restoration_ != nullptr;
    o.decision_type = rad_meta_gets(&meta_, "decision.type", "");
    /* clef's learned scalars, which the server applies to what the head returns (server/adapters/clef.h);
     * rad-convert writes them beside decision.type. */
    if (o.decision_type == "clef") {
        const char* const keys[3] = { "decision.clef.prior_logit_scale",
                                      "decision.clef.joint_logit_scale",
                                      "decision.clef.residual_gate" };
        o.clef_scalars = true;
        for (const char* k : keys) o.clef_scalars = o.clef_scalars && rad_meta_gets(&meta_, k, nullptr);
        o.clef_prior_logit_scale = rad_meta_getf(&meta_, keys[0], 0.0);
        o.clef_joint_logit_scale = rad_meta_getf(&meta_, keys[1], 0.0);
        o.clef_residual_gate     = rad_meta_getf(&meta_, keys[2], 0.0);
    }
    /* Laya's sequence lengths, special tokens and fitted temperatures, which the server builds
     * and reads each question with (server/adapters/laya.h); rad-convert writes them from the checkpoint's
     * rl_agent_config.json and tokenizer/. */
    /* Mica's calibration: one temperature, and a bias on a noul's true logit (server/adapters/mica.h). */
    /* Decider's pointer head biases and temperature, which the server applies to the head's
     * projections (server/adapters/decider.h); rad-convert writes them with --set. */
    if (o.decision_type == "decider") {
        o.decider.temperature = rad_meta_getf(&meta_, "decision.decider.temperature", 1.0);
        auto floats = [&](const char* key) {
            std::vector<double> v;
            const char* s = rad_meta_gets(&meta_, key, "");
            for (const char* p = s ? s : ""; *p;) {
                char* end = nullptr;
                const double x = std::strtod(p, &end);
                if (end == p) break;
                v.push_back(x);
                p = end;
                while (*p == ' ' || *p == ',') ++p;
            }
            return v;
        };
        o.decider.q_bias = floats("decision.decider.q_bias");
        o.decider.k_bias = floats("decision.decider.k_bias");
        if (!o.decider.ok())
            RAD_WARN("decider: decision.decider.q_bias / k_bias / temperature are incomplete "
                     "(%zu, %zu); /v1/systemone will refuse", o.decider.q_bias.size(),
                     o.decider.k_bias.size());
    }
    if (o.decision_type == "mica") {
        o.mica.temperature     = rad_meta_getf(&meta_, "decision.mica.temperature", 1.0);
        o.mica.noul_logit_bias = rad_meta_getf(&meta_, "decision.mica.noul_logit_bias", 0.0);
    }
    /* hs-decide-1-flash's request limit (server/adapters/hsdecide.h); rad-convert writes it from decision.json. */
    if (o.decision_type == "hsdecide")
        o.hsdecide_max_request_tokens = rad_meta_geti(&meta_, "decision.hsdecide.max_request_tokens", 131072);
    if (o.decision_type == "laya") {
        server::LayaSettings& l = o.laya;
        l.max_len      = rad_meta_geti(&meta_, "decision.laya.max_len", 0);
        l.head_max_len = rad_meta_geti(&meta_, "decision.laya.head_max_len", 0);
        l.cls  = (int32_t)rad_meta_geti(&meta_, "decision.laya.cls", -1);
        l.sep  = (int32_t)rad_meta_geti(&meta_, "decision.laya.sep", -1);
        l.mask = (int32_t)rad_meta_geti(&meta_, "decision.laya.mask", -1);
        l.mask_token = rad_meta_gets(&meta_, "decision.laya.mask_token", "");
        std::sscanf(rad_meta_gets(&meta_, "decision.laya.temperature", "1 1 1"), "%lf %lf %lf",
                    &l.temperature[0], &l.temperature[1], &l.temperature[2]);
        const std::string tbo = "decision.laya.temperature_by_options.";
        for (int i = 0; i < meta_.n_kv; ++i)
            if (std::strncmp(meta_.kv_key[i], tbo.c_str(), tbo.size()) == 0)
                l.temperature_by_options[meta_.kv_key[i] + tbo.size()] = std::strtod(meta_.kv_val[i], nullptr);
    }
    /* The readout models' template, temperature and answer codes (server/adapters/readout.h); rad-convert
     * writes them from decision_config.json. */
    if (o.decision_type == "readout") {
        server::ReadoutSettings& r = o.readout;
        r.tmpl = rad_meta_gets(&meta_, "decision.readout.template", "");
        r.temperature = rad_meta_getf(&meta_, "decision.readout.temperature", 1.0);
        const std::string codes = rad_meta_gets(&meta_, "decision.readout.codes", "");
        for (size_t at = 0; at < codes.size();) {
            const size_t sp = codes.find(' ', at);
            const size_t end = sp == std::string::npos ? codes.size() : sp;
            if (end > at) r.codes.push_back(codes.substr(at, end - at));
            at = end + 1;
        }
    }
    /* d1-2B's prompt settings and calibration (server/adapters/d1set.h); rad-convert writes them
     * from the checkpoint's config.json, tokenizer and calibration.json. */
    if (o.decision_type == "d1set") {
        server::D1SetSettings& d = o.d1set;
        d.bos      = rad_meta_gets(&meta_, "decision.d1set.bos", "<|startoftext|>");
        d.lead     = rad_meta_gets(&meta_, "decision.d1set.lead", "<think></think>");
        d.codes    = (int)rad_meta_geti(&meta_, "decision.d1set.codes", 1);
        d.numbers  = rad_meta_geti(&meta_, "decision.d1set.numbers", 0) != 0;
        d.set_size = (int)rad_meta_geti(&meta_, "decision.d1set.set_size", 16);
        try {
            bool over = false, deep = false;
            const server::json sp = server::json::parse_container(
                std::string(rad_meta_gets(&meta_, "decision.d1set.specials", "[]")), &over, &deep);
            if (!over && !deep && sp.is_array()) {
                for (const server::json& t : sp)
                    if (t.is_string() && t.get<std::string>().size() > 1) d.specials.push_back(t.get<std::string>());
                std::stable_sort(d.specials.begin(), d.specials.end(),
                                 [](const std::string& a, const std::string& b) { return a.size() > b.size(); });
            }
            over = deep = false;
            const server::json cal = server::json::parse_container(
                std::string(rad_meta_gets(&meta_, "decision.d1set.calibration", "{}")), &over, &deep);
            if (!over && !deep && cal.is_object()) {
                if (cal.contains("default") && cal["default"].is_number())
                    d.default_temperature = cal["default"].get<double>();
                if (cal.contains("temperatures")) d.temperatures = cal["temperatures"];
                if (cal.contains("tables")) d.tables = cal["tables"];
            }
        } catch (const std::exception& e) {
            RAD_WARN("d1set: decision.d1set.specials / calibration do not parse (%s)", e.what());
        }
        if (d.specials.empty())
            RAD_WARN("d1set: no decision.d1set.specials; a state holding a special token's text "
                     "will read as that token");
    }
    o.plugin_words = ranks_.empty() ? 0 : ranks_[0]->program.plugin_words;
    RAD_TRY(chat_options(o));
    o.control_vector_variant = cfg_.control_vector_variant;
    if (!o.control_vector_variant.empty() && o.control_vector_variant == o.model_id) {
        RAD_ERR("--control-vector-variant '%s' is the served model's own name, so a request "
                "naming it would run the default; rename it or give --served-model-name",
                o.model_id.c_str());
        return RAD_E_INVAL;
    }
    o.host     = cfg_.host;
    o.port     = cfg_.port;
    o.api_key  = cfg_.api_key;
    o.local_hosts = cfg_.allow_hosts;
    o.keyless_remote_access = cfg_.keyless_remote_access;
    o.trusted_proxies = cfg_.trusted_proxies;
    if (!gen_ && !ranks_.empty()) {
        o.kv_cache_dtype = cfg_.kv_cache_dtype;
        for (const KVGroupInfo& kg : ranks_[0]->program.kv_groups)
            if (kg.block_size > 0) { o.kv_block_size = kg.block_size; break; }
        o.prefix_cache = cfg_.prefix_cache;
        o.prefix_cache_mib = cfg_.prefix_cache_mib;
    }
    o.model_path = cfg_.model;
    /* An embedding model samples nothing, so it has no logprobs to give. */
    o.supports_logprobs = !embedding_ && ranks_[0]->sampler.has_logprobs();
    o.n_threads       = server::idle_workers(cfg_.http_threads);
    if (cfg_.http_threads <= 0)
        decide("--http-threads", std::to_string(o.n_threads),
               "one a hardware thread, at least 4");
    o.read_timeout_s  = cfg_.http_read_timeout_s;
    o.write_timeout_s = cfg_.http_write_timeout_s;
    o.keep_alive_timeout_s = cfg_.http_keep_alive_timeout_s;
    o.max_body_bytes  = (size_t)cfg_.http_max_body_mib << 20;
    o.retry_after_s   = cfg_.retry_after_s;
    o.cors            = cfg_.cors;
    {
        const std::string moved = request_overrides(cfg_);
        if (!moved.empty()) RAD_INFO("request defaults and bounds from the command line: %s",
                                     moved.c_str());
    }
    o.engine_info = engine_info();
    /* Per request, since OpInfo::issued changes once the run phase runs
     * (ServerOptions::graph_json). */
    o.graph_json  = [this] { return dump_graph_json(ranks_[0]->program, reg_.get()); };
    /* Per request, from a reading at most a second old (Engine::diagnostics_json). */
    o.diagnostics_json = [this] { return diagnostics_json(); };
    if (cfg_.lora.enabled()) {
        if (ranks_[0]->program.is_pass_driven()) {
            /* A generator's request names its adapters in `loras`; `model` stays the model. */
            o.gen_lora_acquire = [this](const std::vector<std::pair<std::string, double>>& u,
                                        int32_t* slot, std::shared_ptr<void>* hold, std::string* note,
                                        std::string* e) {
                std::vector<LoraUse> uses;
                for (const auto& [n, w] : u) uses.push_back({ n, w });
                return gen_lora_acquire(uses, slot, hold, note, e);
            };
            o.gen_lora_validate = [this](const std::vector<std::pair<std::string, double>>& choices,
                                         std::string* err) {
                std::vector<LoraUse> uses;
                for (const auto& [name, weight] : choices) uses.push_back({name, weight});
                return gen_lora_validate(uses, err);
            };
            o.gen_loras = [this] { return gen_loras(); };
            o.gen_max_loras = cfg_.lora.slots();
            o.gen_max_lora_rank = cfg_.lora.rank(true);
            o.gen_lora_merge = cfg_.lora.merge != LoraConfig::kMergeOff;
            if (!cfg_.lora.edit.empty()) o.gen_edit_loras = { { cfg_.lora.edit, cfg_.lora.edit_scale } };
        } else {
            /* `model` picks the adapter, and the served model's own name picks the base. */
            for (const auto& [name, dir] : cfg_.lora.adapters)
                if (name == o.model_id) {
                    RAD_ERR("lora: the adapter '%s' has the served model's own name, so a request "
                            "naming it would run the base; rename it or give --served-model-name",
                            name.c_str());
                    return RAD_E_INVAL;
                }
            o.lora_acquire = [this](const std::string& m, int32_t* slot, uint64_t* uid,
                                    std::shared_ptr<void>* hold) {
                return lora_acquire(m, slot, uid, hold);
            };
            o.lora_names = [this] { return lora_names(); };
        }
        o.lora_load = [this](const std::string& n, const std::string& d, std::string* e) {
            if (!cfg_.lora.dir.empty()) {
                std::error_code ec;
                const auto root = std::filesystem::canonical(cfg_.lora.dir, ec);
                const auto target = std::filesystem::canonical(d, ec);
                const auto rel = (!ec && !root.empty() && !target.empty())
                                     ? target.lexically_relative(root) : std::filesystem::path();
                if (ec || rel.empty() || rel.is_absolute() || *rel.begin() == "..") {
                    if (e) *e = "lora_path must stay inside the configured lora directory";
                    return (int)RAD_E_INVAL;
                }
                return lora_load(n, target.string(), e);
            }
            return lora_load(n, d, e);
        };
        o.lora_unload = [this](const std::string& n, std::string* e, int* in_flight) {
            return lora_unload(n, e, in_flight);
        };
    }

    /* Media, when the program declared an encoder. The processor's geometry comes from the
     * container and the encoder states its own; patch width and merge must agree, checked here
     * rather than found as garbage rows. */
    std::unique_ptr<mm::Processor> mm_proc;
    std::unique_ptr<server::MultimodalBridge> mm_bridge;
    /* The speech route's word times read the clip through these: the text model's, whose pieces
     * are the words of a language written without spaces, and the container's second vocabulary,
     * which spells the alignment labels. Both outlive the bridge below. */
    Tokenizer speech_text_tok, speech_align_tok;
    /* How the model hears, for the speech routes: the plugin's RadAudioFormat copied out. */
    server::SpeechFormat speech_fmt;
    const RadEncoderDecl& encd = ranks_[0]->program.encoder;
    if (encd.modalities != 0) {
        mm::VisionConfig vc;
        std::string why;
        if (vc.from_meta(meta_, &why) < 0) {
            RAD_ERR("the '%s' encoder has no processor: %s", ranks_[0]->program.encoder_name.c_str(),
                    why.c_str());
            return RAD_E_INVAL;
        }
        vc.max_patches = encd.max_patches;
        /* Flags override the container field by field, and the result is checked as a whole (a
         * minimum given alone can exceed the container's maximum). Flags a processor would ignore
         * are refused by name: LFM2-VL takes pictures only, and a token-budget processor (Gemma
         * 4's) sizes by soft tokens (--image-tokens, --video-max-frame-tokens), not pixel
         * bands. */
        if ((vc.family == mm::Family::Lfm2 || vc.family == mm::Family::Glm5Next ||
             vc.family == mm::Family::Inkling2 || vc.family == mm::Family::Pixtral) &&
            (cfg_.video_min_pixels || cfg_.video_max_pixels || cfg_.video_min_frames ||
             cfg_.video_max_frames || cfg_.video_fps || cfg_.video_max_frame_tokens)) {
            RAD_ERR("media: this model's processor takes pictures, not video, so the --video-* "
                    "flags do nothing on it");
            return RAD_E_INVAL;
        }
        if (vc.family == mm::Family::Gemma4) {
            /* A two-sided paged window is exact for image spans no longer than the window.
             * Limit what the processor admits if a rank cannot run the long-span variant. */
            if (encd.bidirectional) {
                for (const auto& rank : ranks_) {
                    long long window = 0;
                    bool ahead = false;
                    for (const OpInfo& op : rank->program.ops) {
                        if (op.op == "attn_paged_ahead" || op.op == "attn_paged_qrow_ahead")
                            for (const Band& b : op.bands)
                                ahead = ahead || b.dom[RAD_DOMAIN_HOST] || b.dom[RAD_DOMAIN_DEVICE];
                        if (op.op == "attn_paged" || op.op == "attn_paged_qrow") {
                            long long causal = 1, w = 0;
                            if (op.base.get_i("causal", &causal) && causal == 0 &&
                                op.base.get_i("window", &w) && w > 0)
                                window = window > 0 ? std::min(window, w) : w;
                        }
                    }
                    if (!ahead && window > 0 && window < vc.max_patches / encd.merge)
                        vc.max_patches = window * encd.merge;
                }
                if (vc.max_patches < encd.max_patches)
                    RAD_INFO("media: image spans are limited to %lld soft tokens because the "
                             "loaded kernels cannot attend beyond the sliding window",
                             (long long)(vc.max_patches / encd.merge));
            }
            if (cfg_.image_min_pixels || cfg_.image_max_pixels || cfg_.video_min_pixels ||
                cfg_.video_max_pixels || cfg_.video_min_frames) {
                RAD_ERR("media: this model's processor sizes images and video frames by a token "
                        "budget, so --image-min/max-pixels, --video-min/max-pixels and "
                        "--video-min-frames do nothing; use --image-tokens and "
                        "--video-max-frame-tokens");
                return RAD_E_INVAL;
            }
            if (cfg_.image_tokens)           vc.image_soft_tokens = *cfg_.image_tokens;
            if (cfg_.video_max_frame_tokens) vc.video_soft_tokens = *cfg_.video_max_frame_tokens;
        } else if (vc.family == mm::Family::Glm5Next) {
            /* GLM-5.3 budgets an image in tokens (max_image_tokens), so --image-tokens is its
             * ceiling and the pixel bands do not apply. */
            if (cfg_.image_min_pixels || cfg_.image_max_pixels) {
                RAD_ERR("media: this model's processor sizes images by a token budget, so "
                        "--image-min-pixels and --image-max-pixels do nothing; use "
                        "--image-tokens");
                return RAD_E_INVAL;
            }
            if (cfg_.image_tokens) vc.max_image_tokens = *cfg_.image_tokens;
        } else if (vc.family == mm::Family::Inkling2) {
            /* Inkling 2 pads rather than resizes, so only the cap in cells (--image-tokens)
             * applies; the pixel bands would do nothing. */
            if (cfg_.image_min_pixels || cfg_.image_max_pixels) {
                RAD_ERR("media: this model's processor pads a picture to whole 40-pixel cells "
                        "rather than resizing it, so --image-min-pixels and --image-max-pixels "
                        "do nothing; use --image-tokens to cap its cells");
                return RAD_E_INVAL;
            }
            if (cfg_.image_tokens) vc.max_image_tokens = *cfg_.image_tokens;
        } else if (vc.family == mm::Family::Radio) {
            /* NVIDIA's processor sizes a picture and a video frame by patch budgets
             * (min_num_patches..max_num_patches, video_target_num_patches), not pixel bands. */
            if (cfg_.image_min_pixels || cfg_.image_max_pixels || cfg_.image_tokens ||
                cfg_.video_min_pixels || cfg_.video_max_pixels || cfg_.video_max_frame_tokens) {
                RAD_ERR("media: this model's processor sizes images and video frames by its patch "
                        "budgets (min_num_patches, max_num_patches, video_target_num_patches), so "
                        "--image-min/max-pixels, --image-tokens, --video-min/max-pixels and "
                        "--video-max-frame-tokens do nothing on it");
                return RAD_E_INVAL;
            }
            if (cfg_.video_min_frames) vc.min_frames = *cfg_.video_min_frames;
        } else if (vc.apply_size_flags(cfg_, &why) < 0) {
            RAD_ERR("media: %s", why.c_str());
            return RAD_E_INVAL;
        }
        if (cfg_.video_fps)              vc.fps               = *cfg_.video_fps;
        if (cfg_.video_max_frames)       vc.max_frames        = *cfg_.video_max_frames;
        if (cfg_.max_source_pixels)      vc.max_source_pixels = *cfg_.max_source_pixels;
        if (cfg_.media_flags_set() && vc.check(&why) < 0) {
            RAD_ERR("media: the media flags and what the container states disagree: %s",
                    why.c_str());
            return RAD_E_INVAL;
        }
        /* The processor caps the image band at one encoder pass; warn if more was asked for. */
        const int64_t pass_px = encd.max_patches * vc.patch * vc.patch;
        if (cfg_.image_max_pixels && *cfg_.image_max_pixels > pass_px)
            RAD_WARN("media: --image-max-pixels %lld is above what one encoder pass takes (%lld "
                     "pixels at --mm-max-patches %lld); images are resized to at most that",
                     (long long)*cfg_.image_max_pixels, (long long)pass_px,
                     (long long)encd.max_patches);
        if (vc.patch_dim() != encd.patch_dim || (int64_t)vc.merge * vc.merge != encd.merge) {
            RAD_ERR("the container's processor cuts %lld-element patches merged %lld to a row; the "
                    "'%s' encoder takes %lld-element patches merged %lld", (long long)vc.patch_dim(),
                    (long long)vc.merge * vc.merge, ranks_[0]->program.encoder_name.c_str(),
                    (long long)encd.patch_dim, (long long)encd.merge);
            return RAD_E_INVAL;
        }
        /* An explicit budget past one pass is refused; the container's is lowered to fit
         * (Processor::init), as a pixel band is. */
        if ((vc.family == mm::Family::Glm5Next || vc.family == mm::Family::MuseGlimmer) &&
            cfg_.image_tokens &&
            (int64_t)*cfg_.image_tokens * vc.merge * vc.merge > encd.max_patches) {
            RAD_ERR("media: --image-tokens %d is more patches than one encoder pass holds "
                    "(--mm-max-patches %lld, %lld tokens)", *cfg_.image_tokens,
                    (long long)encd.max_patches,
                    (long long)(encd.max_patches / ((int64_t)vc.merge * vc.merge)));
            return RAD_E_INVAL;
        }
        if (vc.family == mm::Family::Gemma4 &&
            (int64_t)std::max(vc.image_soft_tokens, vc.video_soft_tokens) * vc.merge * vc.merge >
                vc.max_patches) {
            RAD_ERR("media: an image of %d soft tokens or a video frame of %d exceeds this "
                    "deployment's limit of %lld soft tokens per segment; lower --image-tokens "
                    "or --video-max-frame-tokens", vc.image_soft_tokens, vc.video_soft_tokens,
                    (long long)(vc.max_patches / encd.merge));
            return RAD_E_INVAL;
        }
        mm_proc = std::make_unique<mm::Processor>();
        const int pi = mm_proc->init(
            vc,
            [&tok_bridge](const std::string& t) {
                return tok_bridge.encode(t, /*add_special=*/false, /*parse_special=*/false);
            },
            [this](const std::string& t) { return vocab_->find(t); });
        if (pi < 0) {
            RAD_ERR("media: the container's processor configuration does not fit this deployment "
                    "or this vocabulary (a marker it names is missing, or a segment is larger "
                    "than one encoder pass): %s", rad_strerror(pi));
            return pi;
        }
        o.allow_image = (encd.modalities & RAD_MM_IMAGE) != 0;
        o.allow_video = (encd.modalities & RAD_MM_VIDEO) != 0;
        if (!mm::decoder_available())
            RAD_WARN("media: the '%s' encoder is loaded but this build has no media decoder "
                     "(RAD_WITH_FFMPEG), so every media part will be refused",
                     ranks_[0]->program.encoder_name.c_str());
        else if (mm_proc->config().family == mm::Family::Lfm2)
            RAD_INFO("media: images through '%s'; a picture resizes to %lld..%lld pixels, or one "
                     "past %g times that is cut into %d..%d tiles of %d pixels a side plus a "
                     "thumbnail; %lld patches a pass", ranks_[0]->program.encoder_name.c_str(),
                     (long long)mm_proc->config().image_min_pixels,
                     (long long)mm_proc->config().image_max_pixels,
                     mm_proc->config().max_pixels_tolerance, mm_proc->config().min_tiles,
                     mm_proc->config().max_tiles, mm_proc->config().tile,
                     (long long)encd.max_patches);
        else if (mm_proc->config().family == mm::Family::Glm5Next) {
            RAD_INFO("media: images through '%s'; an image becomes %d..%d tokens, padded to its "
                     "canvas rather than stretched; %lld patches a pass",
                     ranks_[0]->program.encoder_name.c_str(), mm_proc->config().min_image_tokens,
                     mm_proc->config().max_image_tokens, (long long)encd.max_patches);
            if (mm_proc->config().max_image_tokens < vc.max_image_tokens)
                RAD_INFO("media: the budget of %d tokens an image is lowered to %d, what one "
                         "encoder pass holds; --mm-max-patches %lld serves it whole",
                         vc.max_image_tokens, mm_proc->config().max_image_tokens,
                         (long long)vc.max_image_tokens * vc.merge * vc.merge);
        }
        else if (mm_proc->config().family == mm::Family::Gemma4)
            RAD_INFO("media: %s%s through '%s'; an image becomes at most %d soft tokens (a "
                     "request's image_tokens may ask for 70..1120), a video %d a frame at %.3g "
                     "frames a second, at most %d frames; %lld patches a pass",
                     o.allow_image ? "images" : "", o.allow_video ? " and video" : "",
                     ranks_[0]->program.encoder_name.c_str(), mm_proc->config().image_soft_tokens,
                     mm_proc->config().video_soft_tokens, mm_proc->config().fps,
                     mm_proc->config().max_frames, (long long)encd.max_patches);
        else if (mm_proc->config().family == mm::Family::Inkling2)
            RAD_INFO("media: images through '%s'; a picture is padded to whole %d-pixel cells, "
                     "one token a cell, at most %d cells (larger pictures shrink to that); %lld "
                     "patches a pass", ranks_[0]->program.encoder_name.c_str(),
                     mm_proc->config().factor(), mm_proc->config().max_image_tokens,
                     (long long)encd.max_patches);
        else if (mm_proc->config().family == mm::Family::Radio)
            RAD_INFO("media: %s%s through '%s'; an image becomes one tile of %d..%d patches "
                     "(a quarter as many tokens), a video frame about %d patches, %d frames a "
                     "tubelet at %.3g frames a second, at most %d frames, no pruning; %lld "
                     "patches a pass", o.allow_image ? "images" : "",
                     o.allow_video ? " and video" : "", ranks_[0]->program.encoder_name.c_str(),
                     mm_proc->config().radio_min_patches, mm_proc->config().radio_max_patches,
                     mm_proc->config().radio_video_patches, mm_proc->config().radio_tubelet,
                     mm_proc->config().fps, mm_proc->config().max_frames,
                     (long long)encd.max_patches);
        else
            RAD_INFO("media: %s%s through '%s'; an image resizes to at most %lld pixels (%lld "
                     "patches a pass), a video to %lld pixels over all its frames",
                     o.allow_image ? "images" : "", o.allow_video ? " and video" : "",
                     ranks_[0]->program.encoder_name.c_str(),
                     (long long)mm_proc->config().image_max_pixels, (long long)encd.max_patches,
                     (long long)mm_proc->config().video_max_pixels);
    }
    /* Audio, when the program declared an audio encoder: framing comes from the container; the
     * encoder states the frame width and frames per output row. */
    const RadEncoderDecl& aend = ranks_[0]->program.audio_encoder;
    if (aend.modalities != 0) {
        mm::AudioConfig ac;
        std::string why;
        if (ac.from_meta(meta_, &why) < 0) {
            RAD_ERR("the '%s' encoder has no feature extractor: %s",
                    ranks_[0]->program.audio_encoder_name.c_str(), why.c_str());
            return RAD_E_INVAL;
        }
        if (ac.n_mels != aend.patch_dim) {
            RAD_ERR("the container's feature extractor makes %d-bin frames; the '%s' encoder takes "
                    "%lld", ac.n_mels, ranks_[0]->program.audio_encoder_name.c_str(),
                    (long long)aend.patch_dim);
            return RAD_E_INVAL;
        }
        /* The tokens around a clip: the config's ids where it names them (Gemma 4's boa/eoa),
         * else the spellings the architecture plugin states (RadAudioFormat). Each must be one
         * token of this vocabulary, or the prompt would carry text where the model was trained on
         * a marker. */
        const RadAudioFormat* afmt = rad_tools_audio_format(plugins_, meta_);
        auto one_token = [&](const char* spell, int32_t* id) -> int {
            /* An encoder that cross-attends puts no clip in the token stream, so it names no
             * markers either (RadEncoderDecl::cross). */
            if (aend.cross) return RAD_OK;
            if (*id >= 0 || !spell || !*spell) return RAD_OK;
            const std::vector<int32_t> t = tok_bridge.encode(spell, /*add_special=*/false,
                                                             /*parse_special=*/true);
            if (t.size() != 1) {
                RAD_ERR("the architecture plugin spells a clip's marker '%s', which this "
                        "vocabulary reads as %zu tokens rather than one", spell, t.size());
                return RAD_E_INVAL;
            }
            *id = t[0];
            return RAD_OK;
        };
        if (afmt) {
            RAD_TRY(one_token(afmt->audio_open, &ac.tok_start));
            RAD_TRY(one_token(afmt->audio_close, &ac.tok_end));
            auto str = [](const char* p) { return std::string(p ? p : ""); };
            speech_fmt.transcribe_prompt = str(afmt->transcribe_prompt);
            speech_fmt.language_prompt   = str(afmt->language_prompt);
            speech_fmt.transcript_open   = str(afmt->transcript_open);
            speech_fmt.language_lead     = str(afmt->language_lead);
            for (uint32_t i = 0; afmt->languages && i < afmt->n_languages; ++i)
                speech_fmt.languages.emplace_back(str(afmt->languages[2 * i]),
                                                  str(afmt->languages[2 * i + 1]));
            /* Forced alignment, read only from a plugin built with those fields (struct_size). */
            if (afmt->struct_size >= offsetof(RadAudioFormat, align_unit_ms) + sizeof(uint32_t) &&
                afmt->align_prompt && *afmt->align_prompt) {
                if (!embedding_ || pooled_dim_ < RAD_ALIGN_POOLED) {
                    RAD_ERR("the architecture plugin states an alignment prompt but declares no "
                            "pooled output of %d values to answer in (rad_declare_pooled, "
                            "abi/rad_align.h)", (int)RAD_ALIGN_POOLED);
                    return RAD_E_INVAL;
                }
                RAD_TRY(one_token(afmt->align_marker, &speech_fmt.align_marker));
                speech_fmt.align_prompt  = afmt->align_prompt;
                speech_fmt.align_unit_ms = (int32_t)afmt->align_unit_ms;
            }
            speech_fmt.language_auto = str(afmt->language_auto);
            for (uint32_t i = 0; afmt->prompt_tokens && i < afmt->n_prompt_tokens; ++i)
                speech_fmt.prompt_tokens.push_back(str(afmt->prompt_tokens[i]));
        }
        if (!aend.cross && (ac.tok_start < 0 || ac.tok_end < 0)) {
            RAD_ERR("the '%s' encoder's clips have no opening or closing token: the container "
                    "names none and the architecture plugin states none (rad_arch_audio_format)",
                    ranks_[0]->program.audio_encoder_name.c_str());
            return RAD_E_INVAL;
        }
        ac.merge = (int32_t)aend.merge;
        ac.max_frames = aend.max_patches;
        if (!mm_proc) mm_proc = std::make_unique<mm::Processor>();
        if (const int rc = mm_proc->init_audio(ac, &why); rc < 0) {
            RAD_ERR("the '%s' encoder's audio front end cannot be built: %s",
                    ranks_[0]->program.audio_encoder_name.c_str(), why.c_str());
            return rc;
        }
        o.allow_audio = true;
        if (mm::decoder_available() && ac.family == mm::AudioFamily::Gemma4Unified)
            RAD_INFO("media: audio through '%s'; a clip is cut at %.3g s, a token is a frame of %d "
                     "samples (%d ms); %lld frames a pass",
                     ranks_[0]->program.audio_encoder_name.c_str(),
                     (double)mm_proc->audio_config().max_samples / (double)ac.rate, ac.frame_length,
                     ac.frame_length * 1000 / ac.rate, (long long)aend.max_patches);
        else if (mm::decoder_available())
            RAD_INFO("media: audio through '%s'; a clip is cut at %.3g s, %d mel bins a %d ms frame, "
                     "%d frames a token; %lld frames a pass",
                     ranks_[0]->program.audio_encoder_name.c_str(),
                     (double)mm_proc->audio_config().max_samples / (double)ac.rate, ac.n_mels,
                     ac.hop * 1000 / ac.rate, ac.merge, (long long)aend.max_patches);
    }
    if (mm_proc) {
        const mm::AudioConfig& mac = mm_proc->audio_config();
        if (aend.cross && aend.align_dim > 0 && !mac.align_word.empty()) {
            if (!aux_vocab_) {
                RAD_ERR("speech: '%s' times its words through a second tokenizer and %s carries "
                        "none; convert it with rad-convert --tokenizer2",
                        ranks_[0]->program.audio_encoder_name.c_str(), cfg_.model.c_str());
                return RAD_E_FORMAT;
            }
            RAD_TRY(speech_text_tok.init(vocab_));
            RAD_TRY(speech_align_tok.init(aux_vocab_));
        }
        mm_bridge = std::make_unique<server::MultimodalBridge>(
            mm_proc.get(), encd.modalities | aend.modalities, mac,
            mac.align_word.empty() ? nullptr : &speech_align_tok,
            mac.align_word.empty() ? nullptr : &speech_text_tok);
        d.mm = mm_bridge.get();
        d.align_rule = [this](const std::string& l, const std::string& t) {
            return rad_tools_align_words(plugins_, l, t);
        };
        if ((speech_fmt.transcribes() || speech_fmt.aligns()) && o.allow_audio) {
            d.speech = &speech_fmt;
            RAD_INFO("speech: %s through '%s', %zu languages",
                     speech_fmt.transcribes() ? "/v1/audio/transcriptions"
                                              : "/v1/audio/align",
                     ranks_[0]->program.audio_encoder_name.c_str(), speech_fmt.languages.size());
        }
    }

    /* Files in a chat message (--documents). A page is drawn on the vision processor's own grid
     * and within its band, so the processor's resize leaves it as drawn. */
    if (cfg_.documents) {
        server::DocOptions& dc = o.docs;
        dc.enabled = true;
        dc.layers = cfg_.document_layers == "image" ? server::DocOptions::Layers::Image
                  : cfg_.document_layers == "text"  ? server::DocOptions::Layers::Text
                                                    : server::DocOptions::Layers::Both;
        dc.text_order = cfg_.document_text_order == "stream" ? server::DocOptions::TextOrder::Stream
                                                             : server::DocOptions::TextOrder::Layout;
        dc.max_pages = cfg_.document_max_pages;
        dc.max_bytes = cfg_.document_max_mib << 20;
        dc.page_tokens = cfg_.document_page_tokens;
        dc.timeout_s = cfg_.document_timeout_s;
        dc.cache_bytes = cfg_.document_cache_mib << 20;
        if (mm_proc && o.allow_image && mm_proc->config().patch > 0) {
            const auto& pc = mm_proc->config();
            dc.step = pc.patch * std::max(pc.merge, 1);
            dc.token_pixels = (int64_t)dc.step * dc.step;
            dc.min_pixels = pc.image_min_pixels;
            dc.max_pixels = pc.image_max_pixels;
        }
    }

    /* An image generator's endpoints: the driver's queue, the declared prompts and sizes, and the
     * processor that prepares a reference picture for the conditioning network. */
    struct ImageBridge final : server::IImageGen {
        gen::Driver*         drv = nullptr;
        const mm::Processor* proc = nullptr;
        server::ImageGenInfo inf;
        Tokenizer            aux;
        bool                 has_aux = false;
        const server::ImageGenInfo& info() const override { return inf; }
        int encode_aux(const std::string& text, std::vector<int32_t>* out) const override {
            if (!has_aux) return RAD_E_UNSUPPORTED;
            out->clear();
            return aux.encode(text, *out, /*add_special=*/true, /*parse_special=*/true);
        }
        int submit(std::unique_ptr<gen::Request> r, std::string* why) override {
            return drv->submit(std::move(r), why);
        }
        int picture(const mm::Frame& f, std::shared_ptr<mm::Item>* out, std::string* why) override {
            if (!proc) {
                if (why) *why = "this model reads no pictures";
                return RAD_E_UNSUPPORTED;
            }
            return proc->image_from(f, out, why);
        }
        int64_t queued() const override { return drv->queued(); }
        int64_t running() const override { return drv->running(); }
    } image_bridge;
    if (!img_gen_ && (cfg_.image_gen_max_pixels > 0 || cfg_.image_gen_max_refs > 0))
        RAD_WARN("--image-gen-max-pixels / --image-gen-max-refs: this model makes no images; "
                 "ignored");
    if (img_gen_) {
        const Program& pg = ranks_[0]->program;
        const RadGeneratorDecl& gd = pg.generator;
        server::ImageGenInfo& in = image_bridge.inf;
        /* The bounds are the plugin's to apply: one that keeps fixed buffers is named. */
        const int64_t px = gd.max_tokens * gd.latent_scale * gd.latent_scale;
        if (cfg_.image_gen_max_pixels > 0 && px > cfg_.image_gen_max_pixels)
            RAD_WARN("--image-gen-max-pixels %lld: '%s' sizes its buffers for %lld pixels and does "
                     "not take the bound", (long long)cfg_.image_gen_max_pixels,
                     pg.gen_str.name.c_str(), (long long)px);
        if (cfg_.image_gen_max_refs > 0 && gd.max_refs > cfg_.image_gen_max_refs)
            RAD_WARN("--image-gen-max-refs %lld: '%s' takes %lld reference pictures and does not "
                     "take the bound", (long long)cfg_.image_gen_max_refs, pg.gen_str.name.c_str(),
                     (long long)gd.max_refs);
        in.name = pg.gen_str.name;
        in.tmpl_text = pg.gen_str.tmpl_text;
        in.tmpl_edit = pg.gen_str.tmpl_edit;
        in.tmpl_image = pg.gen_str.tmpl_image;
        in.tmpl_image_sep = pg.gen_str.tmpl_image_sep;
        in.drop_prefix = pg.gen_str.drop_prefix;
        in.drop_prefix_edit = pg.gen_str.drop_prefix_edit;
        in.tmpl_transparent = pg.gen_str.tmpl_transparent;
        in.latent_scale = gd.latent_scale;
        in.size_multiple = gd.size_multiple;
        in.pixel_channels = gd.pixel_channels;
        in.max_tokens = gd.max_tokens;
        /* Edits need the conditioning network to read pictures, unless only the generator's
         * own encoder reads them. */
        in.refs_encoder_only = gd.layout == RAD_GEN_LAYOUT_JOINT_STEP && in.tmpl_image.empty();
        // A JOINT_STEP image template declares grounded vision plus latent references (Krea)
        // unless vit_ref_area selects dual-resolution independent reference sizing (Qwen-Image-Edit).
        in.refs_fit_output = gd.layout == RAD_GEN_LAYOUT_JOINT_STEP && !in.refs_encoder_only &&
                             gd.vit_ref_area <= 0 && gd.vit_short_max <= 0;
        in.max_refs = mm_proc || in.refs_encoder_only ? gen::refs_within(gd, o.max_ctx) : 0;
        in.ref_shrink_only = gd.ref_shrink_only != 0;
        in.ref_area = gd.ref_area;
        in.vit_ref_area = gd.vit_ref_area;
        in.min_gen_area = gd.min_gen_area;
        in.ref_short_min = gd.ref_short_min;
        in.ref_short_max = gd.ref_short_max;
        in.vit_short_min = gd.vit_short_min;
        in.vit_short_max = gd.vit_short_max;
        in.ref_crop_top_left = gd.ref_crop_top_left != 0;
        in.ref_multiple = gd.ref_latent_scale > 0 ? gd.ref_latent_scale : gd.size_multiple;
        in.default_width = gd.default_width;
        in.default_height = gd.default_height;
        in.default_steps = gd.default_steps;
        in.max_lanes = gd.max_lanes;
        in.max_cond_tokens = img_gen_->max_cond_tokens();
        in.fixed_schedule = !pg.gen_str.sigmas.empty();
        in.fixed_steps = (int64_t)pg.gen_str.sigmas.size();
        in.default_cfg = gd.default_cfg;
        in.cfg_original = gd.cfg_original != 0;
        in.recommended = pg.gen_recommended;
        in.has_default_negative = pg.gen_str.has_default_negative;
        in.default_negative = pg.gen_str.default_negative;
        in.min_tokens = gd.min_tokens;
        in.pad_token = gd.pad_token;
        in.max_text_tokens = gd.max_text_tokens;
        in.aux_tokens = gd.aux_tokens != 0;
        in.aux_max_tokens = gd.aux_max_tokens;
        if (in.aux_tokens) {
            if (!aux_vocab_) {
                RAD_ERR("images: '%s' reads its prompt through a second tokenizer and %s carries "
                        "none; convert it with rad-convert --tokenizer2", in.name.c_str(),
                        cfg_.model.c_str());
                return RAD_E_FORMAT;
            }
            RAD_TRY(image_bridge.aux.init(aux_vocab_));
            image_bridge.has_aux = true;
        }
        in.samplers = gd.samplers;
        in.default_sampler = gd.default_sampler;
        in.default_scheduler = gd.default_scheduler;
        in.chunk_tokens = gd.chunk_tokens;
        in.chunk_bos = gd.chunk_bos;
        in.chunk_eos = gd.chunk_eos;
        in.chunk_pad = gd.pad_token;
        in.cond_opts = gd.cond_opts;
        image_bridge.drv = img_gen_;
        image_bridge.proc = mm_proc.get();
        d.images = &image_bridge;
        /* The served model id is the generator's own name (qwen-image-2.1), not the container's
         * architecture name. */
        if (cfg_.served_model_name.empty() && !in.name.empty()) {
            o.model_id = in.name;
            decide("--served-model-name", o.model_id, "an image generator: its own name");
        }
        RAD_INFO("images: '%s', %lldx%lld by default, up to %lld latent tokens, %lld picture(s) an "
                 "edit, %s", in.name.c_str(), (long long)in.default_width,
                 (long long)in.default_height, (long long)in.max_tokens, (long long)in.max_refs,
                 in.fixed_schedule ? (std::to_string(in.fixed_steps) + " fixed steps").c_str()
                                   : (std::to_string(in.default_steps) + " steps by default").c_str());
        if (in.samplers)
            RAD_INFO("images: sampler %s, scheduler %s by default", gen::sampler_name(in.default_sampler),
                     gen::scheduler_name(in.default_scheduler));
    }

    /* An audio generator's endpoint: the driver's queue, the declared prompt and limits, and the
     * plugin's rewrite of a request's texts. */
    struct AudioBridge final : server::IAudioGen {
        gen::AudioDriver*      drv = nullptr;
        const LoadedPlugins*   plugins = nullptr;
        server::AudioGenInfo   inf;
        const server::AudioGenInfo& info() const override { return inf; }
        int prepare(int field, const std::string& in, std::string* out,
                    std::string* why) const override {
            const int s = rad_tools_text_prepare(*plugins, field, in, out);
            if (s < 0 && why)
                *why = !out->empty()       ? *out
                       : s == RAD_E_INVAL ? "the model cannot take this text"
                                          : std::string(rad_strerror(s));
            return s;
        }
        int submit(std::unique_ptr<gen::AudioRequest> r, std::string* why) override {
            return drv->submit(std::move(r), why);
        }
        int64_t queued() const override { return drv->queued(); }
        int64_t running() const override { return drv->running(); }
    } audio_bridge;
    if (aud_gen_) {
        const Program& pg = ranks_[0]->program;
        const RadAudioGenDecl& ad = pg.audio_gen;
        server::AudioGenInfo& in = audio_bridge.inf;
        in.name = pg.agen_str.name;
        in.tmpl = pg.agen_str.tmpl;
        in.tmpl_plain = pg.agen_str.tmpl_plain;
        in.neg_tmpl = pg.agen_str.neg_tmpl;
        in.max_prompt = ad.max_prompt;
        in.max_frames = ad.max_frames;
        in.frame_rate_num = ad.frame_rate_num;
        in.frame_rate_den = ad.frame_rate_den;
        in.sample_rate = ad.sample_rate;
        in.channels = ad.channels;
        in.default_steps = ad.voc_chunk > 0 ? 0 : ad.default_steps;
        in.default_cfg = ad.default_cfg;
        in.max_lanes = ad.max_lanes;
        in.branches = ad.branches == 1 ? 1 : 2;
        in.input_special = ad.input_special != 0;
        in.tmpl_ref = pg.agen_str.tmpl_ref;
        in.tmpl_ref_instruct = pg.agen_str.tmpl_ref_instruct;
        in.neg_tmpl_ref = pg.agen_str.neg_tmpl_ref;
        in.ref_item = pg.agen_str.ref_item;
        in.ref_rate = ad.ref_rate;
        in.ref_hop = ad.ref_hop;
        in.ref_max_samples = ad.ref_max_samples;
        in.ref_max = ad.ref_max;
        in.ref_pad_left = ad.ref_pad_left != 0;
        in.split_words = ad.split_words;
        in.voices = pg.agen_str.voices;
        in.voice_free = pg.audio_voice_free != 0;
        in.kind = pg.audio_kind == RAD_AUDIO_MUSIC    ? "music"
                  : pg.audio_kind == RAD_AUDIO_SPEECH ? "speech"
                                                      : "";
        audio_bridge.drv = aud_gen_;
        audio_bridge.plugins = &plugins_;
        d.audio = &audio_bridge;
        if (cfg_.served_model_name.empty() && !in.name.empty()) {
            o.model_id = in.name;
            decide("--served-model-name", o.model_id, "an audio generator: its own name");
        }
        RAD_INFO("audio: '%s', %lld Hz x %lld, up to %lld frames (%lld s), %lld at once, %s",
                 in.name.c_str(), (long long)in.sample_rate, (long long)in.channels,
                 (long long)in.max_frames,
                 (long long)(in.max_frames * in.frame_rate_den / in.frame_rate_num),
                 (long long)in.max_lanes,
                 ad.voc_chunk > 0
                     ? fmt("played %lld frames at a time as they are made",
                           (long long)ad.voc_chunk).c_str()
                     : fmt("%lld steps a window by default", (long long)in.default_steps).c_str());
    }

    /* A video generator's endpoints: the driver's queue and the declared prompt, sizes and
     * lengths. */
    struct ShapeBridge final : server::IShapeGen {
        gen::ShapeDriver* drv = nullptr;
        const gen::ShapeGenInfo& info() const override { return drv->info(); }
        int submit(std::unique_ptr<gen::ShapeRequest> r, std::string* why) override {
            return drv->submit(std::move(r), why);
        }
        int64_t queued() const override { return drv->queued(); }
        int64_t running() const override { return drv->running(); }
    } shape_bridge;
    if (shp_gen_) {
        shape_bridge.drv = shp_gen_;
        d.shapes = &shape_bridge;
        const gen::ShapeGenInfo& in = shp_gen_->info();
        if (cfg_.served_model_name.empty() && !in.name.empty()) {
            o.model_id = in.name;
            decide("--served-model-name", o.model_id, "a shape generator: its own name");
        }
        RAD_INFO("shape: '%s', a %lldx%lld picture to a field sampled at %lld cells a side by "
                 "default (%lld..%lld), %lld steps by default at guidance %g",
                 in.name.c_str(), (long long)in.canvas, (long long)in.canvas,
                 (long long)in.default_resolution, (long long)in.min_resolution,
                 (long long)in.max_resolution, (long long)in.default_steps, in.default_guidance);
    }
    struct FilterBridge final : server::IImageFilter {
        gen::FilterDriver* drv = nullptr;
        const gen::FilterInfo& info() const override { return drv->info(); }
        int submit(std::unique_ptr<gen::FilterRequest> r, std::string* why) override {
            return drv->submit(std::move(r), why);
        }
        int64_t queued() const override { return drv->queued(); }
        int64_t running() const override { return drv->running(); }
    } filter_bridge;
    if (flt_gen_) {
        filter_bridge.drv = flt_gen_;
        d.filter = &filter_bridge;
        const gen::FilterInfo& in = flt_gen_->info();
        if (cfg_.served_model_name.empty() && !in.name.empty()) {
            o.model_id = in.name;
            decide("--served-model-name", o.model_id, "an image filter: its own name");
        }
        if (in.mask())
            RAD_INFO("filter: '%s', a picture's subject masked at %dx%d, up to %lld pixels",
                     in.name.c_str(), (int)in.tile, (int)in.tile, (long long)in.max_pixels);
        else
            RAD_INFO("filter: '%s', a picture to %dx its size in tiles of %d pixels (%d of halo), "
                     "up to %lld pixels", in.name.c_str(), (int)in.scale, (int)in.tile,
                     (int)in.halo, (long long)in.max_pixels);
    }
    struct VideoBridge final : server::IVideoGen {
        gen::VideoDriver*    drv = nullptr;
        server::VideoGenInfo inf;
        const server::VideoGenInfo& info() const override { return inf; }
        int submit(std::unique_ptr<gen::VideoRequest> r, std::string* why) override {
            return drv->submit(std::move(r), why);
        }
        int64_t queued() const override { return drv->queued(); }
        int64_t running() const override { return drv->running(); }
    } video_bridge;
    if (vid_gen_) {
        const Program& pg = ranks_[0]->program;
        const RadVideoGenDecl& vd = pg.video_gen;
        server::VideoGenInfo& in = video_bridge.inf;
        in.name = pg.vgen_str.name;
        in.tmpl = pg.vgen_str.tmpl;
        in.max_text = vd.max_text;
        in.fps_num = vd.fps_num;
        in.fps_den = vd.fps_den;
        in.frames_per_chunk = vd.frames_per_chunk;
        in.frames_tail = vd.frames_tail;
        in.min_chunks = vd.min_chunks;
        in.max_chunks = vd.max_chunks;
        in.max_long_chunks = pg.video_long.max_long_chunks;
        in.keyframes_with_refs = pg.video_long.keyframes_with_refs != 0;
        in.size_multiple = vd.size_multiple;
        in.min_side = vd.min_side;
        in.max_area = vd.max_area;
        in.max_aspect = vd.max_aspect;
        in.default_width = vd.default_width;
        in.default_height = vd.default_height;
        in.default_chunks = vd.default_chunks;
        in.sample_rate = vd.sample_rate;
        in.channels = vd.audio_channels;
        in.default_steps = vd.default_steps;
        in.max_steps = vd.max_steps;
        in.fixed_steps = vd.n_rungs > 0;
        in.shift_video = vd.shift_video;
        in.shift_audio = vd.shift_audio;
        in.upscale_max = vd.upscale_max;
        in.upscale_refine = vd.upscale_refine;
        in.recommended = pg.gen_recommended;
        in.step_evals = vd.sched_kind != 0;
        in.unipc_only = vd.sched_kind == RAD_VIDEO_SCHEDULE_UNIPC;
        in.samplers = gen::video_samplers(vd, pg.video_samplers);
        in.schedulers = gen::video_schedulers(vd, pg.video_samplers);
        in.guidance_cfg_only = vd.guidance == RAD_VIDEO_GUIDANCE_CFG;
        in.guidance = vd.guidance != 0;
        for (int i = 0; i < 8; ++i) in.guidance_default[i] = vd.guidance_default[i];
        in.default_negative = pg.vgen_str.default_negative;
        in.image_cond = vd.image_cond != 0;
        in.image_crf = vd.image_crf;
        in.length_head = vd.duration_out != RAD_NULL_HANDLE;
        in.decoders = pg.vgen_str.decoders;
        in.decoder_max_area = pg.vgen_str.decoder_max_area;
        if (in.image_cond && in.image_crf > 0 && !mm::h264_roundtrip_available())
            RAD_WARN("video: '%s' prepares a first frame with an H.264 round trip at crf %d, which "
                     "needs an H.264 encoder and decoder; this build's libavcodec lacks one, so "
                     "input_reference is refused", in.name.c_str(), (int)in.image_crf);
        in.max_lanes = vd.max_lanes;
        in.max_ref_images = vd.max_ref_images;
        in.max_ref_videos = vd.max_ref_videos;
        in.max_ref_audios = vd.max_ref_audios;
        in.max_enc_frames = vd.max_enc_frames;
        in.max_enc_side = vd.max_enc_side;
        in.max_enc_image_side = pg.video_enc_image_side;
        in.max_enc_samples = vd.max_enc_samples;
        in.enc_ratio = vd.enc_ratio;
        video_bridge.drv = vid_gen_;
        d.videos = &video_bridge;
        if (cfg_.served_model_name.empty() && !in.name.empty()) {
            o.model_id = in.name;
            decide("--served-model-name", o.model_id, "a video generator: its own name");
        }
        const double fps = (double)in.fps_num / (double)in.fps_den;
        RAD_INFO("video: '%s', %lldx%lld by default (up to %lld pixels), %.2f to %.2f s at %g fps "
                 "with %lld Hz x %lld sound, %lld steps by default",
                 in.name.c_str(), (long long)in.default_width, (long long)in.default_height,
                 (long long)in.max_area,
                 (double)(in.frames_per_chunk * in.min_chunks + in.frames_tail) / fps,
                 (double)(in.frames_per_chunk * in.max_chunks + in.frames_tail) / fps, fps,
                 (long long)in.sample_rate, (long long)in.channels, (long long)in.default_steps);
        if (in.upscale_max > 0.0)
            RAD_INFO("video: latent upscaling up to %gx, the last %lld evaluations at the full size "
                     "by default", in.upscale_max, (long long)in.upscale_refine);
    }

    if (encd.modalities == 0 && aend.modalities == 0 && cfg_.media_flags_set())
        RAD_WARN("media: the media flags do nothing here -- this model %s",
                 cfg_.mm_max_patches == 0 ? "is served text only (--mm-max-patches 0)"
                                          : "takes no images or video");

    struct RestorationBridge final : server::IImageFilter {
        gen::RestorationDriver* drv = nullptr;
        const gen::FilterInfo& info() const override { return drv->info(); }
        int submit(std::unique_ptr<gen::FilterRequest> r, std::string* why) override {
            return drv->submit(std::move(r), why);
        }
        int64_t queued() const override { return drv->queued(); }
        int64_t running() const override { return drv->running(); }
    } restoration_bridge;
    struct ClipBridge final : server::IRestorationGen {
        gen::RestorationDriver* drv = nullptr;
        const RadRestorationDecl& info() const override { return drv->decl(); }
        int submit(gen::ClipRestorationRequest r, std::string* why) override {
            return drv->submit(std::move(r), why);
        }
    } clip_bridge;
    if (restoration_) {
        restoration_bridge.drv = restoration_;
        d.filter = &restoration_bridge;
        clip_bridge.drv = restoration_;
        if (restoration_->decl().clip_frames) d.restoration = &clip_bridge;
        RAD_INFO("restoration: a picture to 1, 2 or 4x its size in tiles of %d pixels%s",
                 (int)restoration_->info().tile,
                 restoration_->decl().clip_frames ? ", and clips on /v1/videos" : "");
    }
    server::Server srv(d, o);
    {
        std::lock_guard<std::mutex> lk(srv_mu_);
        srv_ = &srv;
        srv_closing_ = false;
    }
    auto close_srv = [&] {
        std::unique_lock<std::mutex> lk(srv_mu_);
        srv_closing_ = true;
        srv_cv_.wait(lk, [&] { return srv_users_ == 0; });
        srv_ = nullptr;
    };
    struct ClearSrv { decltype(close_srv)& fn; ~ClearSrv() { fn(); } } clear_srv{ close_srv };
    if (cfg_.max_queued_requests <= 0)
        decide("--max-queued-requests", std::to_string(srv.queue_cap()), "8 x --max-num-seqs");

    /* A default the template refuses would 400 every chat request that relies on it. Bad
     * --chat-template-kwargs stop startup; --reasoning-effort only warns, since clients that send
     * their own effort are unaffected. */
    if (d.chat && (!cfg_.chat_template_kwargs.empty() || !cfg_.reasoning_effort.empty())) {
        std::string kw_why, eff_why;
        srv.check_template_defaults(&kw_why, &eff_why);
        if (!kw_why.empty()) {
            RAD_ERR("--chat-template-kwargs: the chat template refuses a request carrying them: %s",
                    kw_why.c_str());
            return RAD_E_INVAL;
        }
        if (!eff_why.empty())
            RAD_WARN("--reasoning-effort %s: the chat template refuses it, so every chat request "
                     "that sends no reasoning effort of its own will be answered 400: %s",
                     cfg_.reasoning_effort.c_str(), eff_why.c_str());
    }
    /* Log the efforts the template accepts (a client sending another gets this set in its 400,
     * and /server_info shows it). A map target the template refuses stops startup. */
    if (d.chat) {
        const std::vector<std::string> efforts = srv.probe_reasoning_efforts();
        std::string mapped;
        for (const auto& [from, to] : cfg_.reasoning_effort_map)
            mapped += fmt("%s%s -> %s", mapped.empty() ? "" : ", ", from.c_str(), to.c_str());
        if (!efforts.empty()) {
            std::string list;
            for (const std::string& e : efforts) list += (list.empty() ? "" : ", ") + e;
            RAD_INFO("chat: the template takes reasoning_effort %s; %s%s%s", list.c_str(),
                     server::off_efforts_note(srv.template_off_efforts(), srv.off_switch()).c_str(),
                     mapped.empty() ? "" : "; mapped: ", mapped.c_str());
            /* What a request naming no effort gets, which a client cannot see: a template may
             * render a level into a system prompt (Qwen3.8's renders xhigh). */
            const std::string& dflt = srv.template_default_effort();
            if (cfg_.reasoning_effort.empty() && !dflt.empty())
                RAD_INFO("chat: a request naming no reasoning_effort renders as '%s', the "
                         "template's own default (--reasoning-effort sets another)", dflt.c_str());
        } else {
            /* A template that takes any word publishes no set, but an operator still needs to
             * know when "none" is a level and not the thinking switch, or changes nothing. */
            if (!srv.template_off_efforts().empty() || !srv.off_switch().read)
                RAD_INFO("chat: the template takes any reasoning_effort; %s",
                         server::off_efforts_note(srv.template_off_efforts(),
                                                  srv.off_switch()).c_str());
            if (!mapped.empty()) RAD_INFO("chat: reasoning_effort mapped: %s", mapped.c_str());
        }
        if (const std::string why = srv.check_reasoning_effort_map(); !why.empty()) {
            RAD_ERR("--reasoning-effort-map %s", why.c_str());
            return RAD_E_INVAL;
        }
    }
    /* Thinking bounds the model cannot hold stop startup; they would silently apply to no
     * request. */
    if (const std::string why = srv.check_thinking_budget(); !why.empty()) {
        RAD_ERR("thinking token bounds: %s", why.c_str());
        return RAD_E_INVAL;
    }
    if (!cfg_.report_once) print_startup_report(RAD_OK);
    const char* const keyed = o.api_key.empty() ? "" : "; a bearer key is required";
    if (embedding_)
        RAD_INFO("model %s serves  (/v1/embeddings; completions and chat are 501%s)",
                 cfg_.served_model_name.c_str(), keyed);
    else if (aud_gen_)
        RAD_INFO("model %s serves  (/v1/audio/speech; completions and chat are 501%s)",
                 cfg_.served_model_name.c_str(), keyed);
    else if (vid_gen_)
        RAD_INFO("model %s serves  (/v1/videos; completions and chat are 501%s)",
                 cfg_.served_model_name.c_str(), keyed);
    else if (flt_gen_ && flt_gen_->info().mask())
        RAD_INFO("model %s serves  (/v1/images/mask, one picture's subject masked; completions "
                 "and chat are 501%s)", cfg_.served_model_name.c_str(), keyed);
    else if (flt_gen_ || restoration_)
        RAD_INFO("model %s serves  (/v1/images/edits, one picture upscaled; completions and chat "
                 "are 501%s)", cfg_.served_model_name.c_str(), keyed);
    else if (shp_gen_)
        RAD_INFO("model %s serves  (/generate, /send and /status/{uid}; completions and "
                 "chat are 501%s)", cfg_.served_model_name.c_str(), keyed);
    else if (gen_)
        RAD_INFO("model %s serves  (/v1/images/generations%s; completions and chat are "
                 "501%s)", cfg_.served_model_name.c_str(),
                 d.images && d.images->info().max_refs > 0 ? " and /v1/images/edits" : "", keyed);
    else
        RAD_INFO("model %s serves  (/v1/completions%s%s)", cfg_.served_model_name.c_str(),
                 d.chat ? "; /v1/chat/completions with tools and reasoning" : "; chat is 501",
                 keyed);

    /* The live view (spec §16, off by default): the console's throughput heartbeat
     * (core/server/liveview.h). Redirected, it prints one key=value line per interval with no
     * escape sequences; the renderer is chosen once by isatty(). LiveView holds no data and only
     * calls `snap`. Scoped here so its thread is joined before Deps goes out of scope. */
    std::unique_ptr<server::LiveView> live;
    if (cfg_.live_view) {
        live = std::make_unique<server::LiveView>(snap);
        live->start();
    }

    /* A model serves behind the process's front (server/front.h); the process's signals are the
     * fleet's (fleet/fleet.cpp). This model ends when the front stops or the fleet asks it to. */
    if (!front_) {
        RAD_ERR("model %s: no front to serve behind", cfg_.served_model_name.c_str());
        if (live) live->stop();
        return RAD_E_STATE;
    }
    /* Startup ends here; a quiet server from now on is an idle one. */
    startup_watch_.reset();
    srv.note_ready(startup_begin_ns_);
    /* With slots the upload that woke this model runs as soon as the front opens, and writes only
     * while the engine is serving. */
    if (cvec_slots_) serving_.store(true, std::memory_order_release);
    front_->attach(cfg_.served_model_name, front_aliases_copy(), &srv);
    serving_.store(true, std::memory_order_release);
    RAD_INFO("model %s: ready", cfg_.served_model_name.c_str());
    {
        std::unique_lock<std::mutex> lk(stop_mu_);
        while (!front_->stopping() && !stop_requested_.load(std::memory_order_acquire)) {
            if (loop_status_.load(std::memory_order_acquire) < 0) {
                RAD_ERR("model %s: stopping: the step loop failed with %s",
                        cfg_.served_model_name.c_str(),
                        rad_strerror(loop_status_.load(std::memory_order_acquire)));
                break;
            }
            stop_cv_.wait_for(lk, std::chrono::milliseconds(100), [&] {
                return stop_requested_.load(std::memory_order_acquire) ||
                       front_->stopping() ||
                       loop_status_.load(std::memory_order_acquire) < 0;
            });
        }
    }
    serving_.store(false, std::memory_order_release);
    /* Wait for any concurrent park/unpark to release its pin on `srv` before detaching, retiring,
     * and destroying the stack-owned Server. */
    close_srv();
    /* The responses already handed out run to their end, for as long as the stop allows: a
     * stream holds its lease until the client has it all or leaves. Past that the server ends
     * them (Server::retire stops every stream and job), and they let go at once. */
    const int64_t drain = stop_drain_ms_.load(std::memory_order_relaxed);
    if (!front_->detach(cfg_.served_model_name, (int)std::min<int64_t>(drain, INT32_MAX))) {
        RAD_WARN("model %s: responses still open after %lld ms; ending them",
                 cfg_.served_model_name.c_str(), (long long)drain);
        srv.retire();
        /* `srv` lives in this frame and a response names it to the last, so it cannot go while one
         * is held. Past five minutes the model is wedged, and the process exits as for a GPU fault
         * so a restart brings the others back. */
        for (int min = 1; !front_->detach(cfg_.served_model_name, 60000); ++min) {
            if (min >= 5)
                fatal("model %s: responses still held %d minutes after they were ended; exiting "
                      "so a restart can bring the server back", cfg_.served_model_name.c_str(), min);
            RAD_WARN("model %s: responses still held %d minute(s) after they were ended",
                     cfg_.served_model_name.c_str(), min);
        }
    }
    srv.retire();
    if (live) live->stop();
    const int st = loop_status_.load(std::memory_order_acquire);
    return st < 0 ? st : RAD_OK;
}


}  /* namespace rad */
