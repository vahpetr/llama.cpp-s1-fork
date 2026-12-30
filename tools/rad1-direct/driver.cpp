// [TAG_RAD1_DIRECT] DIAG 0619. In-process inference and prefix replay for the
// imported Radiance engine. Startup and shutdown follow Radiance 9de96b5f
// core/main.cpp (Apache-2.0). Use this same file against the pinned source.
#include "engine.h"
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
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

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
        } else if (key == "--ids") {
            for (;;) {
                const auto comma = value.find(',');
                o.input.push_back(number(value.substr(0, comma)));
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
    require(cfg.tp == 1 && cfg.max_seqs == 1 && cfg.max_ctx > 0 && cfg.gpu_memory_mib > 0 &&
            cfg.placement == "all_vram" && cfg.n_spec >= 0, "need TP1, one sequence, all_vram and explicit "
            "context, GPU memory and num-speculative-tokens");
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
    if (!o.prompt.empty()) {
        rad::VocabBuild data;
        auto v = std::make_shared<rad::Vocab>();
        rad::Tokenizer tok;
        require(rad::vocab_deserialize(file.base(), file.size(), file.vocab().h, data) == RAD_OK &&
                v->load(std::move(data)) == RAD_OK && tok.init(v) == RAD_OK &&
                tok.encode(o.prompt, o.input, true, false) == RAD_OK, "tokenization failed");
    }
    validate_ids(o.input, vocab);
    require(int64_t(o.input.size()) + o.generate <= cfg.max_ctx, "context would overflow");
    Json plan = {
        { "event", "plan" }, { "model", cfg.served_model_name }, { "arch", file.str(file.header().arch_id) },
        { "vocab_n", vocab }, { "gpu_memory_mib", cfg.gpu_memory_mib }, { "placement", cfg.placement },
        { "host_pool_mib", cfg.host_pool_mib }, { "host_headroom_mib", cfg.host_headroom_mib },
        { "prefix_cache_mib", cfg.prefix_cache_mib }, { "mm_max_patches", cfg.mm_max_patches },
        { "vision_tower_placement", rad::table_placement_name(cfg.tower_placement) },
        { "max_ctx", cfg.max_ctx }, { "max_tok", cfg.max_tok }, { "n_spec", cfg.n_spec },
        { "kv_cache_dtype", cfg.kv_cache_dtype }, { "checkpoint_interval", cfg.checkpoint_interval },
        { "input_n", o.input.size() }, { "input_hash", hash_ids(o.input) },
        { "shared_prefix", o.shared }, { "generate", o.generate }, { "bench", o.bench },
    };
    if (o.plan && o.bench) {
        std::vector<rad::PluginOptionSchema> schemas;
        require(rad::rad_tools_scan_plugin_options(cfg.radiance_home, cfg.kernel_hierarchy, &schemas) == RAD_OK,
                "benchmark plugin ABI scan failed");
        std::set<std::string> plugins;
        for (const auto & schema : schemas) { plugins.insert(schema.plugin); }
        require(plugins.contains("libhalo") && plugins.contains("libgeneric"), "missing GPU kernels");
        require(!cfg.draft_coupling || plugins.contains("spechub"), "missing spechub for draft coupling");
        require(cfg.ngram_placement != rad::TablePlacement::Disk || plugins.contains("libavx"),
                "missing libavx for the disk n-gram table");
        const auto arch = plan.at("arch").get<std::string>();
        require((arch != "mistrallarge5" || plugins.contains("mistrallarge5")) &&
                (arch != "qwen4exp" || plugins.contains("qwen4exp_fp8")), "missing benchmark architecture");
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

void replay(rad::server::Front & front, const Options & o, const rad::Config & cfg, int64_t vocab) {
    const auto & model = cfg.served_model_name;
    auto reset = [&]() {
        auto body = post(front, model, "/reset_prefix_cache", Json::object());
        require(body.at("entries_dropped").get<int64_t>() >= 0, "prefix cache reset failed");
    };
    auto complete = [&](const Ids & input, int generate, const char * mode, int round, int shared = 0) {
        const auto response = post(front, model, "/v1/completions", {
            { "prompt", input }, { "max_tokens", generate }, { "temperature", 0.0 }, { "seed", 42 },
            { "top_p", 1.0 }, { "top_k", 0 }, { "min_p", 0.0 }, { "repetition_penalty", 1.0 },
            { "presence_penalty", 0.0 }, { "frequency_penalty", 0.0 }, { "ignore_eos", o.bench },
            { "return_token_ids", true }, { "stream", false },
        });
        Json row;
        auto ids = validate(row, response, vocab, input.size(), generate, shared, o.bench, cfg.n_spec);
        row["event"] = "request";
        row["round"] = round;
        row["mode"] = mode;
        row["input_n"] = input.size();
        row["input_hash"] = hash_ids(input);
        emit(row);
        return ids;
    };
    if (!o.bench) {
        complete(o.input, o.generate, "single", 0);
        return;
    }
    const Ids prefix(o.input.begin(), o.input.begin() + o.shared);
    Ids first_fresh, first_agent;
    for (int round = 0; round < 4; ++round) {
        reset();
        auto fresh = complete(o.input, o.generate, "fresh", round);
        reset();
        complete(prefix, 1, "prime", round);
        auto agent = complete(o.input, o.generate, "agent", round, o.shared);
        if (!round) {
            first_fresh = fresh;
            first_agent = agent;
        }
        const int mismatch = fresh == agent ? -1 :
            int(std::mismatch(fresh.begin(), fresh.end(), agent.begin(), agent.end()).first - fresh.begin());
        emit({ { "event", "comparison" }, { "round", round }, { "equal", fresh == agent },
               { "first_mismatch", mismatch }, { "fresh_repeat", first_fresh == fresh },
               { "agent_repeat", first_agent == agent } });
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
    require(active.placement == "all_vram" && active.n_spec == setup.at("n_spec").get<int>() &&
            program.meta.arch_id && setup.at("arch") == program.meta.arch_id &&
            program.device_holes(false).empty(), "unexpected engine layout, speculation or kernel holes");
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
    replay(front, o, active, setup.at("vocab_n").get<int64_t>());
    worker.request_stop();
    worker.join();
    require(result == RAD_OK && engine.memory_fence_status() == RAD_OK && engine.prepare_unload() == RAD_OK,
            "engine step loop or device fence failed");

    // An issued op whose every possible device band is a libhalo kernel
    // and whose buffers require the device cannot have run on the host.
    int issued = 0;
    for (const auto & op : program.ops) {
        if (!op.issued || !op.device_bufs || op.bands.empty()) { continue; }
        const bool halo = std::all_of(op.bands.begin(), op.bands.end(), [](const auto & band) {
            const auto * kernel = band.dom[RAD_DOMAIN_DEVICE].row;
            return kernel && kernel->plugin == "libhalo" && !kernel->reference;
        });
        if (halo) { ++issued; }
    }
    require(issued > 0, "no issued device-only libhalo ops");
    return { { "event", "done" }, { "status", "ok" }, { "issued_halo_ops", issued } };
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
                      "(--prompt TEXT | --ids CSV [--bench --shared-prefix K])\n"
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
