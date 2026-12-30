/* fleet/plugin_options.cpp -- checking a file's plugin-options before anything is loaded
 * (fleet/fleet.h, plugin/options.h).
 */
#include "fleet/fleet.h"
#include "build/startup.h"
#include "plugin/options.h"
#include "plugin/registry.h"

#include <map>

namespace rad::fleet {

int check_plugin_options(const FleetConfig& fc, bool print, bool allow_dlopen) {
    bool any = false;
    for (const ModelEntry& m : fc.models) any |= !m.cfg.plugin_options.empty();
    if (!any) return RAD_OK;

    if (!allow_dlopen) {
        /* Dry-run HTTP validation must never dlopen() shared libraries from request data.
         * Validate against the plugins already loaded into the process registry, when present. */
        std::vector<PluginOptionSchema> declared;
        for (const Plugin& p : rad_tools_registry().plugins())
            declared.push_back({ p.name, p.options });
        if (declared.empty()) return RAD_OK;
        for (const ModelEntry& m : fc.models) {
            if (m.cfg.plugin_options.empty()) continue;
            ResolvedPluginOptions r;
            if (int s = resolve_plugin_options(declared, m.cfg.plugin_options, &r); s < 0)
                return s;
        }
        return RAD_OK;
    }

    /* The models of one file share their plugin search path (server keys), but each carries its
     * own copy, so scan once per distinct pair rather than once per model. */
    std::map<std::string, std::vector<PluginOptionSchema>> scanned;
    for (const ModelEntry& m : fc.models) {
        const Config& c = m.cfg;
        const std::string key = c.radiance_home + "\n" + join(c.kernel_hierarchy, ",");
        auto at = scanned.find(key);
        if (at == scanned.end()) {
            std::vector<PluginOptionSchema> declared;
            if (int s = rad_tools_scan_plugin_options(c.radiance_home, c.kernel_hierarchy, &declared);
                s < 0) {
                RAD_ERR("%s: the plugins under %s could not be read to check plugin-options "
                        "(above)", fc.path.c_str(), c.radiance_home.c_str());
                return RAD_E_INVAL;
            }
            at = scanned.emplace(key, std::move(declared)).first;
        }
        ResolvedPluginOptions r;
        if (int s = resolve_plugin_options(at->second, c.plugin_options, &r); s < 0) return s;
        if (!print) continue;
        for (const std::string& l : describe_plugin_options(r))
            RAD_INFO("%s: model %s plugin options: %s", fc.path.c_str(), m.name.c_str(), l.c_str());
    }
    return RAD_OK;
}

}  // namespace rad::fleet
