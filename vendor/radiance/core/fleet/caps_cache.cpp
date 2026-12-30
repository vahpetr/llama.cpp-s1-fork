/* fleet/caps_cache.cpp -- server.capabilities-cache (caps_cache.h). */
#include "fleet/caps_cache.h"
#include "fleet/config.h"
#include "rad_internal.h"
#include "util/json.h"

#include <sys/stat.h>

namespace rad {
namespace fleet {

CapsCache::CapsCache(std::string path) : path_(std::move(path)) {
    if (path_.empty()) return;
    std::string text;
    if (read_text_file(path_, text, (size_t)16 << 20) != RAD_OK) return;
    const Json j = Json::parse_container(text);
    if (!j.is_object()) {
        RAD_WARN("%s: not a capabilities cache; starting empty", path_.c_str());
        return;
    }
    for (const auto& [name, row] : j.items())
        if (row.is_object() && row.contains("identity") && row.at("identity").is_string() &&
            row.contains("caps") && row.at("caps").is_object())
            rows_[name] = { row.at("identity").get<std::string>(), row.at("caps").dump() };
}

std::string CapsCache::identity(const ModelEntry& e) {
    struct stat st{};
    if (::stat(e.cfg.model.c_str(), &st) != 0) return std::string();
    Json id = Json::object();
    id["engine"] = RAD_VERSION;
    id["args"] = e.args;
    id["cards"] = e.cards;
    if (!e.cfg.plugin_options.empty()) {
        Json po = Json::object();
        for (const auto& [plug, opts] : e.cfg.plugin_options) {
            Json sub = Json::object();
            for (const auto& [k, v] : opts) sub[k] = v.value;
            po[plug] = std::move(sub);
        }
        id["plugin_options"] = std::move(po);
    }
    id["size"] = (int64_t)st.st_size;
    id["mtime_ns"] = (int64_t)st.st_mtim.tv_sec * 1000000000 + st.st_mtim.tv_nsec;
    return id.dump();
}

std::string CapsCache::recall(const ModelEntry& e) {
    if (path_.empty()) return std::string();
    const std::string id = identity(e);
    std::lock_guard<std::mutex> lk(mu_);
    current_[e.name] = id;
    const auto it = rows_.find(e.name);
    return !id.empty() && it != rows_.end() && it->second.identity == id ? it->second.caps
                                                                          : std::string();
}

void CapsCache::remember(const std::string& name, const std::string& caps) {
    if (path_.empty()) return;
    const Json parsed = Json::parse(caps, nullptr, false);
    if (parsed.is_discarded() || !parsed.is_object()) return;
    std::lock_guard<std::mutex> lk(mu_);
    const auto id = current_.find(name);
    if (id == current_.end() || id->second.empty()) return;
    Row& row = rows_[name];
    if (row.identity == id->second && row.caps == caps) return;
    row = { id->second, caps };
    write_locked();
}

void CapsCache::write_locked() const {
    Json j = Json::object();
    for (const auto& [name, row] : rows_) {
        Json parsed = Json::parse(row.caps, nullptr, false);
        if (parsed.is_discarded() || !parsed.is_object()) continue;
        j[name] = Json{ { "identity", row.identity }, { "caps", std::move(parsed) } };
    }
    /* Written aside and renamed, so a crash leaves the old file or the new one. */
    if (write_file_atomic(path_, j.dump()) != RAD_OK)
        RAD_WARN("%s: could not write the capabilities cache", path_.c_str());
}

}  /* namespace fleet */
}  /* namespace rad */
