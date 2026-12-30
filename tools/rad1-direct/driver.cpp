// [TAG_RAD1_DIRECT] DIAG 0619. In-process inference and prefix replay for the
// imported Radiance engine. Startup and shutdown follow Radiance 9de96b5f
// core/main.cpp (Apache-2.0). Use this same file against the pinned source.
// [TAG_RAD1_MODELS] DIAG 0620. Multi-model preflight and optional serial
// MTP sweep. The control builds against the same unmodified donor headers.
#include "engine_priv.h"
#include "rad_gdp_anchor.h"
#include "rad_gdn_anchor.h"
#include "device/device.h"
#include "fleet/config.h"
#include "fleet/fleet.h"
#include "mm/media.h"
#include "server/front.h"
#include "util/json.h"
#include "util/stallwatch.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace rad {
// Use the engine's existing test seam. Only the socket-free bench owns this
// engine. Nothing outside a sweep replaces the scheduler's draft controller.
struct EngineQuietTestAccess {
    static int exchange(Engine & engine, DraftController & controller) {
        return engine.run_quiet([&]() -> int {
            auto & sched = engine.sched_;
            const auto stats = sched.metrics();
            if (stats.running || stats.queue_depth || controller.params().max_depth != engine.cfg_.n_spec) {
                return RAD_E_STATE;
            }
            const auto lock = sched.hold();
            std::swap(sched.draft(), controller);
            return RAD_OK;
        });
    }

    static DraftController snapshot(Engine & engine) {
        const auto lock = engine.sched_.hold();
        return engine.sched_.draft();
    }

    static MoverStats mover(const Engine & engine) {
        return engine.ranks_.at(0)->mover.stats();
    }
};
} // namespace rad

namespace {
using Clock = std::chrono::steady_clock;
using Ids = std::vector<int32_t>;
using rad::Json;

void require(bool ok, const std::string & why) {
    if (!ok) {
        throw std::runtime_error(why);
    }
}

void emit(const Json & row) {
    std::printf("rad1_direct=%s\n", row.dump().c_str());
    std::fflush(stdout);
}

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::string hash_ids(const Ids & ids) {
    uint64_t hash = 14695981039346656037ULL;
    for (int32_t id : ids) {
        hash = (hash ^ uint32_t(id)) * 1099511628211ULL;
    }
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx", (unsigned long long) hash);
    return hex;
}

int number(std::string_view text) {
    int value = 0;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    require(!text.empty() && text.front() != '-' && result.ec == std::errc{} && result.ptr == end,
            "expected a nonnegative decimal integer");
    return value;
}

struct Options {
    std::string config;
    std::string prompt;
    Ids input;
    Ids holdout;
    std::vector<std::string> sweep;
    int generate = 64;
    int shared = 0;
    bool plan = false;
    bool bench = false;
};

Options parse(int argc, char ** argv) {
    Options o;
    std::set<std::string> seen;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        require(seen.insert(key).second, "duplicate option");
        if (key == "--plan")  { o.plan = true; continue; }
        if (key == "--bench") { o.bench = true; continue; }
        require(++i < argc && *argv[i] && !std::string_view(argv[i]).starts_with("--"),
                "missing argument or unknown option");
        std::string_view value = argv[i];
        if (key == "--config") {
            o.config = value;
        } else if (key == "--prompt") {
            o.prompt = value;
        } else if (key == "--ids" || key == "--holdout-ids" || key == "--sweep") {
            for (;;) {
                const auto comma = value.find(',');
                const auto part = value.substr(0, comma);
                if (key == "--sweep") {
                    if (part != "adaptive") {
                        const int depth = number(part);
                        require(depth > 0 && depth <= RAD_MTP_COUPLE_MAX_ROUNDS && part == std::to_string(depth),
                                "invalid serial draft depth");
                    }
                    require(std::find(o.sweep.begin(), o.sweep.end(), part) == o.sweep.end(),
                            "duplicate sweep arm");
                    o.sweep.emplace_back(part);
                } else {
                    (key == "--ids" ? o.input : o.holdout).push_back(number(part));
                }
                if (comma == value.npos) { break; }
                value.remove_prefix(comma + 1);
            }
        } else if (key == "--shared-prefix") {
            o.shared = number(value);
        } else if (key == "--generate") {
            o.generate = number(value);
        } else {
            throw std::runtime_error("unknown option");
        }
    }
    require(!o.config.empty() && o.input.empty() != o.prompt.empty(),
            "need --config FILE and exactly one of --prompt TEXT or --ids CSV");
    require(o.generate > 0 && o.generate <= 4096, "--generate must be 1..4096");
    require(o.bench == seen.contains("--shared-prefix"), "use --shared-prefix K only with --bench");
    require(o.holdout.empty() || (o.bench && o.holdout.size() == o.input.size() && o.holdout != o.input),
            "--holdout-ids requires a different, equal-length benchmark input");
    require(o.sweep.empty() || (o.bench && o.sweep.size() >= 2 && o.sweep.front() != "adaptive"),
            "--sweep requires --bench and distinct arms starting with a fixed control");
    if (o.bench) {
        require(o.shared > 0 && size_t(o.shared) < o.input.size() && o.generate >= 32,
                "--bench needs raw IDs, a proper shared prefix and at least 32 generated tokens");
    }
    return o;
}

void validate_ids(const Ids & ids, int64_t vocab) {
    require(!ids.empty(), "empty token sequence");
    for (int id : ids) {
        require(id >= 0 && id < vocab, "token ID outside the RAD1 vocabulary");
    }
}

// Same geometry as Scheduler::init and the two serial architecture plugins.
// The loaded verify window is fixed. Refuse depths the recurrent state would
// have to cut, even on a runner doing only the CPU preflight.
int serial_limit(const rad::RadFile & file, const std::string & arch) {
    auto positive = [&](const char * key) {
        int64_t n = 0;
        if (!file.get_i(key, &n)) { n = number(file.get_s(key, "0")); }
        require(n > 0 && n <= 65536, std::string("invalid shape ") + key);
        return n;
    };
    int64_t rows;
    if (arch == "mistrallarge5") {
        rows = rad_gdp_anchor_tmax(positive("gdp.qk_head_dim"), positive("gdp.v_head_dim"),
                                   positive("gdp.num_householder"));
    } else {
        require(arch == "qwen4exp", "sweep requires a serial MTP model");
        rows = rad_gdn_anchor_tmax(positive("linear_key_head_dim"), positive("linear_value_head_dim"));
    }
    return int(std::min<int64_t>(rows - 1, RAD_MTP_COUPLE_MAX_ROUNDS));
}

std::string tier_kernel(const std::string & arch) {
    if (arch == "deepseek41") { return "libgg1151"; }
    if (arch == "hyv4flash") { return "libhy1151"; }
    return {};
}

// CPU-only plan. The optional benchmark ABI scan opens the configured
// libraries for declarations only, without registering kernels or starting
// an Engine. RadFile reads the directory and vocabulary without staging weights.
Json preflight(Options & o, rad::Config & cfg) {
    const auto start = Clock::now();
    rad::fleet::FleetConfig fleet;
    require(rad::fleet::load(o.config, &fleet) == RAD_OK, "configuration load failed");
    const auto unsupported = rad::fleet::unsupported(fleet);
    require(unsupported.empty(), "unsupported configuration " + unsupported);
    require(fleet.models.size() == 1 && (fleet.cards.empty() || fleet.cards == std::vector<int>{0}),
            "expected one model on card 0");
    require(rad::fleet::check_plugin_options(fleet, false, false) == RAD_OK, "invalid plugin options");
    cfg = std::move(fleet.models[0].cfg);
    const bool tiered = cfg.placement == "expert_tiered";
    require(cfg.tp == 1 && cfg.max_seqs == 1 && cfg.max_ctx > 0 && cfg.gpu_memory_mib > 0 &&
            (cfg.placement == "all_vram" || tiered) && cfg.n_spec >= 0, "need TP1, one sequence and explicit "
            "context, GPU memory and num-speculative-tokens");
    require(!tiered || (cfg.weights_disk_tier && cfg.host_pool_mib > 0 && cfg.host_pool_mib <= 4096 &&
            cfg.gpu_memory_mib <= 77824 && cfg.host_headroom_mib >= 10240 && cfg.max_tok <= 128 &&
            cfg.ngram_placement == rad::TablePlacement::Disk && cfg.mm_max_patches == 0 &&
            cfg.mm_audio_frames <= 0), "unsupported tiered memory or placement profile");
    require(!cfg.accept_reference_kernels && !cfg.proceed_incompatible && !cfg.debug_graph &&
            !cfg.profile_ops && !cfg.kld() && !cfg.calib() && !cfg.diagnose_mode() &&
            !cfg.autodiagnose_mode() && cfg.api_key.empty() && cfg.plugin_options.empty() &&
            cfg.prefix_cache_save.empty() && (!o.bench || cfg.prefix_cache),
            "unsupported diagnostics, overrides or cache settings");
    // Engine::declare also resolves an automatic patch count to zero on a
    // decoder-free build. resolve_table_placement rejects off-card placement
    // when no tower was declared. Compare the same text-only graph on both arms.
    const bool text_only = cfg.mm_max_patches == 0 ||
                           (cfg.mm_max_patches < 0 && !rad::mm::decoder_available());
    require(!text_only || cfg.tower_placement == rad::TablePlacement::Vram,
            "text-only config cannot place a vision tower, omit vision-tower-placement");
    require(!o.bench || (cfg.mm_max_patches == 0 && cfg.mm_audio_frames <= 0),
            "--bench requires explicit mm-max-patches 0 and no audio encoder");
    require(std::filesystem::is_regular_file(cfg.model), "expected a local RAD1 model");
    rad::RadFile file;
    require(file.open(cfg.model.c_str()) == RAD_OK && file.vocab(), "failed to read RAD1 metadata");
    const int64_t vocab = file.vocab().h->n_tokens;
    const std::string arch = file.str(file.header().arch_id);
    require(!tiered || !tier_kernel(arch).empty(), "unexpected tiered architecture");
    if (!o.sweep.empty()) {
        require(!tiered && cfg.draft_coupling && !cfg.draft_hybrid && !cfg.draft_suffix &&
                !cfg.draft_depth_adaptive && !cfg.draft_depth0 && cfg.draft_window == rad::DraftWindow::Fixed &&
                cfg.n_spec > 0 && cfg.n_spec <= serial_limit(file, arch), "incompatible serial sweep settings");
        for (const auto & arm : o.sweep) {
            require(arm == "adaptive" || number(arm) <= cfg.n_spec, "sweep exceeds loaded MTP depth");
        }
    }
    if (!o.prompt.empty()) {
        rad::VocabBuild data;
        auto v = std::make_shared<rad::Vocab>();
        rad::Tokenizer tok;
        require(rad::vocab_deserialize(file.base(), file.size(), file.vocab().h, data) == RAD_OK &&
                v->load(std::move(data)) == RAD_OK && tok.init(v) == RAD_OK &&
                tok.encode(o.prompt, o.input, true, false) == RAD_OK, "tokenization failed");
    }
    validate_ids(o.input, vocab);
    if (!o.holdout.empty()) { validate_ids(o.holdout, vocab); }
    require(int64_t(o.input.size()) + o.generate <= cfg.max_ctx, "context would overflow");
    Json plan = {
        { "event", "plan" }, { "model", cfg.served_model_name }, { "arch", arch },
        { "vocab_n", vocab }, { "gpu_memory_mib", cfg.gpu_memory_mib }, { "placement", cfg.placement },
        { "host_pool_mib", cfg.host_pool_mib }, { "host_headroom_mib", cfg.host_headroom_mib },
        { "prefix_cache_mib", cfg.prefix_cache_mib }, { "mm_max_patches", cfg.mm_max_patches },
        { "vision_tower_placement", rad::table_placement_name(cfg.tower_placement) },
        { "max_ctx", cfg.max_ctx }, { "max_tok", cfg.max_tok }, { "n_spec", cfg.n_spec },
        { "kv_cache_dtype", cfg.kv_cache_dtype }, { "checkpoint_interval", cfg.checkpoint_interval },
        { "input_n", o.input.size() }, { "input_hash", hash_ids(o.input) },
        { "shared_prefix", o.shared }, { "generate", o.generate }, { "bench", o.bench },
        { "sweep", o.sweep }, { "draft_window", rad::draft_window_name(cfg.draft_window) },
        { "weights_disk_tier", cfg.weights_disk_tier }, { "holdout_n", o.holdout.size() },
        { "holdout_hash", o.holdout.empty() ? "" : hash_ids(o.holdout) },
    };
    if (o.plan && (o.bench || tiered)) {
        std::vector<rad::PluginOptionSchema> schemas;
        require(rad::rad_tools_scan_plugin_options(cfg.radiance_home, cfg.kernel_hierarchy, &schemas) == RAD_OK,
                "benchmark plugin ABI scan failed");
        std::set<std::string> plugins;
        for (const auto & schema : schemas) { plugins.insert(schema.plugin); }
        require(plugins.contains("libhalo") && plugins.contains("libgeneric"), "missing GPU kernels");
        require(!cfg.draft_coupling || plugins.contains("spechub"), "missing spechub for draft coupling");
        require(cfg.ngram_placement != rad::TablePlacement::Disk || plugins.contains("libavx"),
                "missing libavx for the disk n-gram table");
        require(plugins.contains(arch == "qwen4exp" ? "qwen4exp_fp8" : arch),
                "missing benchmark architecture");
        require(!tiered || plugins.contains(tier_kernel(arch)), "missing tiered GPU kernels");
        plan["scanned_plugins"] = std::vector<std::string>(plugins.begin(), plugins.end());
    }
    plan["preflight_ms"] = elapsed_ms(start);
    if (!o.prompt.empty()) { plan["input_ids"] = o.input; }
    return plan;
}

Json post(rad::server::Front & front, const std::string & model, const char * path, Json body) {
    rad::server::HttpRequest req;
    req.method = "POST";
    req.path = path;
    body["model"] = model;
    req.body = body.dump();
    // Same start as the transport, once the entire request is available.
    req.t_received_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            Clock::now().time_since_epoch()).count();
    auto response = front.forward(std::move(req));
    const bool success = response.status == 200 && !response.streaming();
    if (response.on_close) { response.on_close(success); }
    if (!success) {
        throw std::runtime_error(std::string(path) + " failed, status " + std::to_string(response.status) +
                                 " " + response.body.substr(0, 512));
    }
    return Json::parse(response.body);
}

// Server::timings_of reads the engine sink's admission, first-token and
// last-token clocks. A speculative burst can share a timestamp. The first
// predicted ID belongs to prefill, so only N-1 intervals count toward TG.
Ids validate(Json & row, const Json & response, int64_t vocab, int64_t input_n, int generate,
             int shared, bool bench, int n_spec) {
    require(response.at("choices").size() == 1, "expected exactly one completion");
    const auto & choice = response.at("choices").at(0);
    const auto & usage = response.at("usage");
    row = response.at("timings");
    const int64_t cached = row.at("cache_n").get<int64_t>();
    const int64_t prompt = row.at("prompt_n").get<int64_t>();
    const int64_t count = row.at("predicted_n").get<int64_t>();
    const auto reason = choice.at("finish_reason").get<std::string>();
    require((shared ? cached > 0 && cached <= shared : cached == 0) && prompt == input_n - cached &&
            prompt > 0 && usage.at("prompt_tokens") == input_n &&
            usage.at("prompt_tokens_details").at("cached_tokens") == cached,
            "cache or prompt count mismatch, cache_n=" + std::to_string(cached) +
            " prompt_n=" + std::to_string(prompt));
    require(count > 0 && usage.at("completion_tokens") == count && usage.at("total_tokens") == input_n + count &&
            ((reason == "length" && count == generate) || (!bench && reason == "stop" && count <= generate)),
            "incomplete generation, count=" + std::to_string(count) + " reason=" + reason);
    const auto & tokens = choice.at("token_ids");
    require(tokens.is_array() && tokens.size() == size_t(count), "returned token count mismatch");
    Ids ids;
    for (const auto & token : tokens) {
        require(token.is_number_integer() && token.get<int64_t>() >= 0 && token.get<uint64_t>() < uint64_t(vocab),
                "generated ID outside the RAD1 vocabulary");
        ids.push_back(token.get<int32_t>());
    }
    const double pp = row.at("prompt_ms").get<double>();
    const double decode = row.at("predicted_ms").get<double>();
    const double ttft = row.at("ttft_ms").get<double>();
    const double total = row.at("total_ms").get<double>();
    require(pp > 0 && ttft >= pp && std::isfinite(total) && std::abs(ttft + decode - total) < 0.00001 &&
            (count == 1 ? decode == 0 : decode > 0) && row.at("preempted_ms") == 0,
            "invalid or preempted timings");
    const int64_t drafts = row.value("draft_n", int64_t(0));
    const int64_t accepted = row.value("draft_n_accepted", int64_t(0));
    require(accepted >= 0 && accepted <= drafts && (n_spec || !drafts), "invalid draft counters");
    row["draft_n"] = drafts;
    row["draft_n_accepted"] = accepted;
    row["finish_reason"] = reason;
    row["pp_tps"] = 1000.0 * prompt / pp;
    row["tg_tps"] = count > 1 ? Json(1000.0 * (count - 1) / decode) : Json(nullptr);
    row["token_ids"] = ids;
    row["output_hash"] = hash_ids(ids);
    if (!bench) { row["text"] = choice.at("text"); }
    return ids;
}

using Access = rad::EngineQuietTestAccess;

// Keep independent priors, costs and counters per (arm, case) across
// rounds. Only the head's pass budget changes in fixed mode. Ring
// sizes and the scheduler's physical ceiling remain those of the YAML.
rad::DraftController controller(rad::DraftController::Params params, const std::string & arm) {
    rad::DraftController draft;
    params.adapt = arm == "adaptive";
    params.head_depth = params.adapt ? 0 : number(arm);
    require(params.head_depth <= params.max_depth && draft.configure(params) == RAD_OK,
            "cannot configure draft window");
    return draft;
}

using SweepKey = std::pair<std::string, std::string>;
using Controllers = std::map<SweepKey, rad::DraftController>;

Controllers controllers(rad::DraftController::Params params, const std::vector<std::string> & order,
                        bool holdout) {
    Controllers states;
    for (const auto & key : order) {
        states.emplace(SweepKey{key, "A"}, controller(params, key));
        if (holdout) { states.emplace(SweepKey{key, "B"}, controller(params, key)); }
    }
    return states;
}

void draft_stats(Json & row, const rad::DraftController & before, const rad::DraftController & after) {
    std::vector<int64_t> reached, hits;
    for (int j = 0; j < after.params().max_depth; ++j) {
        reached.push_back(after.reached(j) - before.reached(j));
        hits.push_back(after.hits(j) - before.hits(j));
        require(hits.back() >= 0 && reached.back() >= hits.back() &&
                (!j || reached.back() <= hits[j - 1]) &&
                (j < after.next_depth() || !reached.back()), "invalid draft position counters");
    }
    const auto proposals = after.drafted() - before.drafted();
    require(proposals == row.at("draft_n").get<int64_t>() &&
            std::accumulate(hits.begin(), hits.end(), int64_t(0)) == row.at("draft_n_accepted").get<int64_t>() &&
            std::accumulate(reached.begin(), reached.end(), int64_t(0)) <= proposals &&
            proposals <= reached.front() * after.next_depth(), "draft counters disagree with completion");
    row["draft_reached"] = reached;
    row["draft_hits"] = hits;
}

void replay(rad::Engine & engine, rad::server::Front & front, const Options & o,
            const rad::Config & cfg, int64_t vocab) {
    const auto & model = cfg.served_model_name;
    const bool sweeping = !o.sweep.empty();
    std::string arm = cfg.draft_window == rad::DraftWindow::Adaptive ? "adaptive" : std::to_string(cfg.n_spec);
    std::string dataset = "A";
    auto reset = [&]() {
        auto body = post(front, model, "/reset_prefix_cache", Json::object());
        require(body.at("entries_dropped").get<int64_t>() >= 0, "prefix cache reset failed");
    };
    auto complete = [&](const Ids & input, int generate, const char * mode, int round, int shared = 0) {
        const auto before = sweeping ? Access::snapshot(engine) : rad::DraftController{};
        const auto response = post(front, model, "/v1/completions", {
            { "prompt", input }, { "max_tokens", generate }, { "temperature", 0.0 }, { "seed", 42 },
            { "top_p", 1.0 }, { "top_k", 0 }, { "min_p", 0.0 }, { "repetition_penalty", 1.0 },
            { "presence_penalty", 0.0 }, { "frequency_penalty", 0.0 }, { "ignore_eos", o.bench },
            { "return_token_ids", true }, { "stream", false },
        });
        Json row;
        auto ids = validate(row, response, vocab, input.size(), generate, shared, o.bench, cfg.n_spec);
        if (sweeping) {
            draft_stats(row, before, Access::snapshot(engine));
            require(row.at("cache_n") == shared, "sweep failed to reuse the exact prefix");
        }
        row["event"] = "request";
        row["round"] = round;
        row["mode"] = mode;
        row["input_n"] = input.size();
        row["input_hash"] = hash_ids(input);
        row["arm"] = arm;
        row["case"] = dataset;
        emit(row);
        return ids;
    };
    if (!o.bench) {
        complete(o.input, o.generate, "single", 0);
        return;
    }
    std::map<SweepKey, std::pair<Ids, Ids>> initial;
    auto order = sweeping ? o.sweep : std::vector<std::string>{arm};
    Controllers states;
    if (sweeping) { states = controllers(Access::snapshot(engine).params(), order, !o.holdout.empty()); }
    auto swap = [&] {
        if (sweeping) {
            require(Access::exchange(engine, states.at({arm, dataset})) == RAD_OK,
                    "draft switch requires idle engine");
        }
    };
    auto pair = [&](const Ids & input, int round) {
        swap();
        const Ids prefix(input.begin(), input.begin() + o.shared);
        reset();
        auto fresh = complete(input, o.generate, "fresh", round);
        reset();
        complete(prefix, 1, "prime", round);
        auto agent = complete(input, o.generate, "agent", round, o.shared);
        swap();
        auto & [first_fresh, first_agent] = initial[{arm, dataset}];
        if (!round) { first_fresh = fresh; first_agent = agent; }
        const int mismatch = fresh == agent ? -1 :
            int(std::mismatch(fresh.begin(), fresh.end(), agent.begin(), agent.end()).first - fresh.begin());
        emit({ { "event", "comparison" }, { "round", round }, { "equal", fresh == agent },
               { "case", dataset }, { "arm", arm },
               { "first_mismatch", mismatch }, { "fresh_repeat", first_fresh == fresh },
               { "agent_repeat", first_agent == agent } });
    };
    for (int round = 0; round < 4; ++round) {
        for (const auto & key : order) {
            arm = key;
            dataset = "A";
            pair(o.input, round);
            if (!o.holdout.empty()) {
                dataset = "B";
                pair(o.holdout, round);
            }
        }
        std::reverse(order.begin(), order.end());
    }
}

Json run(const Options & o, rad::Config cfg, Json setup) {
    const auto start = Clock::now();
    const std::string backend = rad::device_backend_name();
    RadDeviceProps device{};
    require(!rad::device_is_host() && (backend == "aql" || backend == "hip") && rad_dev_count() == 1 &&
            rad_dev_props(0, &device) == RAD_OK && !device.is_host_backend &&
            std::string_view(device.arch) == "gfx1151" && device.warp_size == 32,
            "need exactly one visible gfx1151 wave32 device");
    rad::server::Front front(rad::server::TransportOptions{}, 0);
    front.add(cfg.served_model_name, {}, 30000, true);
    rad::Engine engine(std::move(cfg));
    engine.set_front(&front, {});
    const int status = engine.start();
    if (status < 0) {
        engine.print_startup_report(status);
        throw std::runtime_error("engine start failed, status " + std::to_string(status));
    }
    const auto & active = engine.config();
    const auto & program = engine.program();
    require(active.placement == setup.at("placement").get<std::string>() &&
            active.n_spec == setup.at("n_spec").get<int>() &&
            program.meta.arch_id && setup.at("arch") == program.meta.arch_id &&
            program.device_holes(false).empty(), "unexpected engine layout, speculation or kernel holes");
    const auto & draft = program.drafter;
    require(o.sweep.empty() || (draft.kind == RAD_DRAFT_SERIAL && draft.depth == active.n_spec),
            "sweep needs a live serial head at the configured ceiling");
    const auto tier = active.placement == "expert_tiered" ? tier_kernel(program.meta.arch_id) : "";
    require(tier.empty() || (active.weights_disk_tier && active.host_pool_mib <= 4096 &&
            active.ngram_resolved == rad::TablePlacement::Disk), "tiered placement changed at startup");
    std::map<std::string, int64_t> plugins, tiers;
    for (const auto & op : program.ops) {
        for (const auto & band : op.bands) {
            if (const auto * kernel = band.dom[RAD_DOMAIN_DEVICE].row) {
                ++plugins[kernel->plugin];
            }
        }
    }
    for (const auto & w : program.weights) {
        if (!w.alias_of && w.stored_bytes > 0) {
            tiers[rad::tier_name(w.tier)] += w.stored_bytes;
        }
    }
    require(plugins.contains("libhalo"), "no libhalo device kernels resolved");
    require(tier.empty() || plugins.contains(tier), "tier-specific device kernels missing");
    setup["drafter_kind"] = draft.kind == RAD_DRAFT_SERIAL ? "serial" :
                            draft.kind == RAD_DRAFT_BLOCK ? "block" : "none";
    setup["drafter_depth"] = draft.depth;
    setup["active_host_pool_mib"] = active.host_pool_mib;
    setup["event"] = "setup";
    setup["backend"] = backend;
    setup["device"] = 0;
    setup["gpu_arch"] = device.arch;
    setup["wave"] = device.warp_size;
    setup["device_plugins"] = plugins;
    setup["weight_bytes"] = tiers;
    setup["ngram_placement"] = rad::table_placement_name(active.ngram_placement);
    setup["embedding_placement"] = rad::table_placement_name(active.embedding_placement);
    setup["ngram_resolved"] = rad::table_placement_name(active.ngram_resolved);
    setup["embedding_resolved"] = rad::table_placement_name(active.embedding_resolved);
    setup["embedding_host_mib"] = active.embedding_host_mib;
    setup["host_pinned_bytes"] = engine.host_pinned_bytes();

    // Front::run() is never called. serve() attaches the model in-process.
    // Stop the engine before joining even on a validation exception.
    std::atomic<bool> ended{false};
    int result = RAD_E_STATE;
    std::jthread worker([&](std::stop_token token) {
        std::stop_callback stop(token, [&] { engine.request_stop(); });
        result = engine.serve(nullptr);
        ended.store(true, std::memory_order_release);
    });
    while (!engine.serving()) {
        require(!ended.load(std::memory_order_acquire), "engine stopped before serving");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    setup["startup_ms"] = elapsed_ms(start);
    emit(setup);
    replay(engine, front, o, active, setup.at("vocab_n").get<int64_t>());
    worker.request_stop();
    worker.join();
    const auto counters = Access::mover(engine);
    require(result == RAD_OK && engine.memory_fence_status() == RAD_OK && engine.prepare_unload() == RAD_OK,
            "engine step loop or device fence failed");

    // An issued op whose every possible device band is a libhalo kernel
    // and whose buffers require the device cannot have run on the host.
    int issued = 0, issued_tier = 0;
    for (const auto & op : program.ops) {
        if (!op.issued || !op.device_bufs || op.bands.empty()) { continue; }
        auto only = [&](const std::string & plugin) {
            return std::all_of(op.bands.begin(), op.bands.end(), [&](const auto & band) {
                const auto * kernel = band.dom[RAD_DOMAIN_DEVICE].row;
                return kernel && kernel->plugin == plugin && !kernel->reference;
            });
        };
        if (only("libhalo")) { ++issued; }
        if (!tier.empty() && only(tier)) { ++issued_tier; }
    }
    require(issued > 0, "no issued device-only libhalo ops");
    Json done = { { "event", "done" }, { "status", "ok" }, { "issued_halo_ops", issued } };
    if (!tier.empty()) {
        require(issued_tier > 0, "no issued device-only tier kernels");
        done["issued_tier_ops"] = issued_tier;
        done["ssd_reads"] = counters.ssd_reads;
        done["ssd_bytes"] = counters.ssd_bytes;
        done["ssd_staging_bytes"] = counters.ssd_staging_bytes;
        done["ssd_preads"] = counters.ssd_preads;
        done["ssd_read_bytes"] = counters.ssd_read_bytes;
        done["ssd_skipped_units"] = counters.ssd_skipped_units;
        done["ssd_skipped_bytes"] = counters.ssd_skipped_bytes;
        done["ssd_read_ns"] = counters.ssd_read_ns;
        done["ssd_wait_ns"] = counters.ssd_wait_ns;
    }
    return done;
}

void self_test() {
    const auto response = Json::parse(R"({
        "choices":[{"finish_reason":"length","token_ids":[0,3]}],
        "usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6,
                 "prompt_tokens_details":{"cached_tokens":2}},
        "timings":{"cache_n":2,"prompt_n":2,"predicted_n":2,"draft_n":1,"draft_n_accepted":1,
                   "prompt_ms":4,"ttft_ms":6,"total_ms":11,"predicted_ms":5,"preempted_ms":0}
    })");
    Json row;
    auto check = [&](const Json & body) { return validate(row, body, 4, 4, 2, 2, true, 1); };
    require(check(response) == Ids{0, 3} && row["pp_tps"] == 500 && row["tg_tps"] == 200,
            "rate calculation failed");
    for (const auto * key : {"cache_n", "prompt_n", "predicted_n", "prompt_ms", "ttft_ms",
                             "total_ms", "predicted_ms", "draft_n", "token_ids"}) {
        auto bad = response;
        if (std::string_view(key) == "token_ids") { bad["choices"][0]["token_ids"][1] = 4; }
        else { bad["timings"][key] = 0; }
        try {
            check(bad);
        } catch (const std::exception &) {
            continue;
        }
        throw std::runtime_error(std::string("accepted malformed field ") + key);
    }
    rad::DraftController::Params params;
    params.max_depth = 5;
    auto states = controllers(params, {"2", "adaptive"}, true);
    auto & a = states.at({"adaptive", "A"});
    auto & b = states.at({"adaptive", "B"});
    b.observe(2, 1);
    b.step_time(3, 10.0);
    require(states.size() == 4 && a.drafted() == 0 && a.cost_samples(3) == 0 &&
            b.drafted() == 2 && b.cost_samples(3) == 1, "holdout influenced primary controller");
    auto fixed = controller(params, "2");
    auto adaptive = controller(params, "adaptive");
    require(fixed.next_depth() == 2 && !fixed.adaptive() && adaptive.next_depth() == 5 &&
            adaptive.adaptive(), "controller configuration failed");
    fixed.observe(2, 0);
    auto previous = fixed;
    fixed.observe(2, 1);
    fixed.observe(2, 2);
    std::swap(adaptive, fixed);
    Json counts = { { "draft_n", 4 }, { "draft_n_accepted", 3 } };
    draft_stats(counts, previous, adaptive);
    require(counts["draft_reached"] == Ids{2, 2, 0, 0, 0} && counts["draft_hits"] == Ids{2, 1, 0, 0, 0} &&
            fixed.adaptive() && fixed.drafted() == 0, "controller isolation failed");
    emit({ { "event", "self_test" }, { "status", "ok" } });
}
} // namespace

int main(int argc, char ** argv) {
    bool started = false;
    int rc = 0;
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            self_test();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::puts("llama-rad1-direct --config FILE [--plan] [--generate N] "
                      "(--prompt TEXT | --ids CSV [--bench --shared-prefix K "
                      "[--holdout-ids CSV] [--sweep 2,1,3,adaptive]])\n"
                      "llama-rad1-direct --self-test");
            return 0;
        }
        auto o = parse(argc, argv);
        rad::Config cfg;
        auto plan = preflight(o, cfg);
        if (o.plan) {
            emit(plan);
            return 0;
        }
        started = true;
        emit(run(o, std::move(cfg), std::move(plan)));
    } catch (const std::exception & e) {
        std::fprintf(stderr, "rad1-direct failed: %s\n", e.what());
        rc = started ? 1 : 2;
    }
    if (!started) { return rc; }
    // Same device-runtime teardown as the reference executable, after ~Engine.
    rad::rad_dev_flush_stamps();
    std::fflush(nullptr);
    std::_Exit(rc);
}
