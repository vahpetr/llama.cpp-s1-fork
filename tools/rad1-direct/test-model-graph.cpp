// SPDX-License-Identifier: Apache-2.0
// [TAG_RAD1_TARGETS] DIAG 0621. Offline TP1 selection for the bundled text
// profiles. Based on Radiance 9de96b5f core/engine_{bringup,load}.cpp and
// tests/declare_matrix_test.cpp. No GPU access, placement or inference.
#include "build/rad_build.h"
#include "device/device.h"
#include "engine_priv.h"
#include "fleet/config.h"
#include "format/share.h"

#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <map>
#include <string>
#include <sys/stat.h>

// The tool API normally sets this before finish(). Engine::declare passes
// true to rad_tools_declare. Only this test links the wrapper, preserving
// the real sampler, operator selection and scratch sizing without init().
extern "C" int __real__ZN3rad7Builder6finishEv(rad::Builder *);
extern "C" int __wrap__ZN3rad7Builder6finishEv(rad::Builder * b) {
    b->set_instances(false);
    return __real__ZN3rad7Builder6finishEv(b);
}

namespace rad {
struct EngineQuietTestAccess {
    static bool check(const Engine & engine, bool verbose) {
        const auto & p = engine.ranks_.at(0)->program;
        const RadFile & file = *engine.file_;
        size_t found = 0, aliases = 0, optional = 0, errors = 0;
        for (size_t i = 1; i < p.weights.size(); ++i) {
            const auto & w = p.weights[i];
            if (w.alias_of > 0) { ++aliases; continue; }
            const auto * entry = file.find(w.source);
            if (!entry && w.decl.optional) { ++optional; continue; }
            PlaneShare share[RAD_ENC_MAX_PLANES];
            std::string why = entry ? "unexpected encoding" : "missing source";
            if (!entry || !rad_enc_equal(&file.encoding(*entry), &w.enc) ||
                weight_share(w, w.enc, entry->rank, entry->shape, 1, 0, share, &why) != RAD_OK) {
                if (++errors <= 10) {
                    std::fprintf(stderr, "%s -> %s: %s\n", w.name.c_str(), w.source.c_str(), why.c_str());
                }
                continue;
            }
            ++found;
        }

        const auto holes = p.device_holes(false);
        for (size_t i = 0; i < holes.size() && i < 10; ++i) {
            std::fprintf(stderr, "%s\n", holes[i]->line().c_str());
        }
        std::map<std::string, size_t> rows;
        for (const auto & op : p.ops) {
            for (const auto & band : op.bands) {
                for (int d = 0; d < RAD_N_DOMAINS; ++d) {
                    const auto * row = band.dom[d].row;
                    if (!row || !row->info) { continue; }
                    ++rows[row->plugin + (d == RAD_DOMAIN_HOST ? " host" : " device")];
                    if (verbose) {
                        std::printf("row %s %d %s %s\n", op.op.c_str(), d, row->plugin.c_str(), row->info->name);
                    }
                }
            }
        }
        for (const auto & [key, count] : rows) { std::printf("selected %s %zu\n", key.c_str(), count); }
        std::printf("weights=%zu matched=%zu aliases=%zu optional=%zu errors=%zu device_holes=%zu "
                    "drafter=%s depth=%lld\n", p.weights.size() - 1, found, aliases, optional, errors,
                    holes.size(), engine.drafter_name_.c_str(), (long long) engine.drafter_.depth);
        return errors == 0 && holes.empty() && rad_gate_reference_kernels(p, false, "declare") == RAD_OK &&
               (engine.config().n_spec <= 0 || engine.drafter_.depth > 0);
    }
};
} // namespace rad

int main(int argc, char ** argv) {
    if (argc != 2 && !(argc == 3 && std::string(argv[2]) == "--rows")) {
        std::fprintf(stderr, "usage: test-rad1-declare CONFIG [--rows]\n");
        return 2;
    }
    for (const char * path : {"/dev/kfd", "/dev/dri"}) {
        struct stat st {};
        if (lstat(path, &st) == 0 || errno != ENOENT) {
            std::fprintf(stderr, "Run this test in an environment without GPU device nodes.\n");
            return 2;
        }
    }
    rad::fleet::FleetConfig fleet;
    if (rad::fleet::load(argv[1], &fleet) != RAD_OK || fleet.models.size() != 1) { return 2; }
    auto cfg = std::move(fleet.models[0].cfg);
    cfg.debug_graph = true; // Engine::start stops after declare, before placement or weight loading.
    if (!std::filesystem::is_regular_file(cfg.model) || cfg.tp != 1 || !rad::device_is_host()) { return 2; }

    // Preload the same plugin hierarchy as the engine, keeping device rows
    // for selection. A build target string cannot establish hardware support.
    auto & registry = rad::rad_tools_registry();
    registry.set_skip_open(true);
    {
        rad::RadFile file;
        if (file.open(cfg.model.c_str()) != RAD_OK) { return 2; }
        rad::LoadedPlugins plugins;
        const auto & h = file.header();
        if (rad::rad_tools_load_plugins(cfg.radiance_home, cfg.kernel_hierarchy,
                file.str(h.arch_id), file.str(h.quant), &plugins, false, false) != RAD_OK) { return 2; }
    }
    registry.set_device_code_probe([](const rad::Plugin & p, int, std::string *) {
        return p.build_target == "gfx1151";
    });
    registry.set_code_device(0);
    rad::Engine engine(std::move(cfg));
    if (registry.no_device_code() || engine.start() != RAD_OK || !engine.config().debug_graph) { return 1; }
    return rad::EngineQuietTestAccess::check(engine, argc == 3) ? 0 : 1;
}
