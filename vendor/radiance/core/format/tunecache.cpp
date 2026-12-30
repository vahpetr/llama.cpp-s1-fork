/* tunecache.cpp -- read and write the tuning cache. tunecache.h's format description is the
 * specification.
 */
#include "tunecache.h"

#include <cstdlib>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <sstream>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace rad {

namespace {
/* Split on spaces and tabs only; split_ws also splits on commas (see the caller). */
std::vector<std::string_view> split_ws_only(std::string_view s) {
    std::vector<std::string_view> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
        size_t j = i;
        while (j < s.size() && s[j] != ' ' && s[j] != '\t') ++j;
        if (j > i) out.push_back(s.substr(i, j - i));
        i = j;
    }
    return out;
}
}  /* namespace */

std::string TuneCache::rel_path(const std::string& machine) {
    return "tune/" + machine + ".tune";
}

std::string TuneCache::path_for(const std::string& home, const std::string& machine) {
    return home + "/" + rel_path(machine);
}

std::string TuneCache::now_iso8601() {
    time_t t = ::time(nullptr);
    struct tm g{};
    ::gmtime_r(&t, &g);
    char buf[32];
    ::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &g);
    return buf;
}

std::string TuneCache::canon_geometry(const Geometry& g) {
    /* Sorted by key, so the spelling is independent of parameter order (unlike Geometry::str()). */
    std::vector<std::string> kv;
    const RadParam* p = g.params();
    for (int i = 0; i < g.n_params(); ++i) {
        if (p[i].kind == RAD_P_STR)
            kv.push_back(fmt("%s=%s", p[i].key, p[i].sval ? p[i].sval : ""));
        else if (p[i].kind == RAD_P_F64)
            /* %.17g round-trips a double exactly, so keys differing only in eps or rope theta
             * stay distinct. */
            kv.push_back(fmt("%s=%.17g", p[i].key, p[i].dval));
        else
            kv.push_back(fmt("%s=%lld", p[i].key, (long long)p[i].ival));
    }
    std::sort(kv.begin(), kv.end());
    std::string out;
    for (auto& s : kv) { if (!out.empty()) out += ' '; out += s; }
    return out;
}

std::string TuneCache::canon_choice(const std::vector<std::pair<std::string, int64_t>>& c) {
    std::vector<std::string> kv;
    kv.reserve(c.size());
    for (const auto& e : c) kv.push_back(fmt("%s=%lld", e.first.c_str(), (long long)e.second));
    std::sort(kv.begin(), kv.end());
    std::string out;
    for (auto& s : kv) { if (!out.empty()) out += ','; out += s; }
    return out;
}

std::vector<std::pair<std::string, int64_t>> TuneCache::parse_choice(std::string_view s) {
    std::vector<std::pair<std::string, int64_t>> out;
    if (s == "-") return out;
    size_t i = 0;
    while (i < s.size()) {
        size_t comma = s.find(',', i);
        if (comma == std::string_view::npos) comma = s.size();
        std::string_view tok = s.substr(i, comma - i);
        const size_t eq = tok.find('=');
        if (eq != std::string_view::npos && eq > 0) {
            const std::string key(tok.substr(0, eq));
            const std::string val(tok.substr(eq + 1));
            /* strtoll, not stoll: a malformed or overflowing value drops the pair instead of throwing. */
            if (!val.empty() && (val[0] == '-' || (val[0] >= '0' && val[0] <= '9'))) {
                char* end = nullptr;
                errno = 0;
                const long long v = std::strtoll(val.c_str(), &end, 10);
                if (errno != ERANGE && end && *end == '\0' && end != val.c_str())
                    out.emplace_back(key, (int64_t)v);
            }
        }
        i = comma + 1;
    }
    return out;
}

std::string TuneCache::index_key(std::string_view k, std::string_view p, std::string_view g) {
    std::string s;
    s.reserve(k.size() + p.size() + g.size() + 2);
    s.append(k); s.push_back('\x1f');
    s.append(p); s.push_back('\x1f');
    s.append(g);
    return s;
}

const TuneRow* TuneCache::find(std::string_view k, std::string_view p, std::string_view g) const {
    auto it = index_.find(index_key(k, p, g));
    return it == index_.end() ? nullptr : &rows_[it->second];
}

void TuneCache::put(const TuneRow& r) {
    std::string key = index_key(r.kernel, r.plugin, r.geom);
    auto it = index_.find(key);
    if (it != index_.end()) { rows_[it->second] = r; return; }
    index_.emplace(std::move(key), rows_.size());
    rows_.push_back(r);
}

int TuneCache::load(const std::string& home, const std::string& machine) {
    rows_.clear();
    index_.clear();
    machine_ = machine;

    const std::string path = path_for(home, machine);
    const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        /* No cache is normal on a fresh install: every axis has a default. */
        if (errno == ENOENT) return RAD_OK;
        RAD_WARN("%s: %s", path.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    struct stat st{};
    constexpr size_t kMaxTuneBytes = (size_t)16 << 20;
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        RAD_WARN("%s: not a regular file", path.c_str());
        return RAD_E_FORMAT;
    }
    if (st.st_size < 0 || (uint64_t)st.st_size > kMaxTuneBytes) {
        ::close(fd);
        RAD_WARN("%s: tune cache exceeds %zu MiB limit", path.c_str(), (size_t)(kMaxTuneBytes >> 20));
        return RAD_E_FORMAT;
    }
    std::string content;
    content.reserve((size_t)st.st_size);
    char chunk[16384];
    for (;;) {
        const ssize_t r = ::read(fd, chunk, sizeof chunk);
        if (r < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            RAD_WARN("%s: read error", path.c_str());
            return RAD_E_IO;
        }
        if (r == 0) break;
        if ((size_t)r > kMaxTuneBytes - content.size()) {
            ::close(fd);
            RAD_WARN("%s: tune cache exceeds %zu MiB limit", path.c_str(), (size_t)(kMaxTuneBytes >> 20));
            return RAD_E_FORMAT;
        }
        content.append(chunk, (size_t)r);
    }
    ::close(fd);

    std::istringstream in(content);
    std::string line_s;
    int lineno = 0, bad = 0;
    bool saw_magic = false;

    while (std::getline(in, line_s)) {
        ++lineno;
        std::string_view s(line_s);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.remove_suffix(1);
        if (s.empty() || s[0] == '#') continue;

        /* Split on whitespace only: `split_ws` also splits on commas (for constraint sets), but a
         * choice is comma-separated ("mb=2,npw=4,sk=8"), and splitting it would shift the fields
         * and silently drop every multi-axis row. */
        auto tok = split_ws_only(s);
        /* A whitespace-only line; every branch below reads tok[0]. */
        if (tok.empty()) continue;
        if (!saw_magic) {
            if (tok.size() != 2 || tok[0] != "radtune") {
                RAD_WARN("%s:%d: not a rad-tune cache (expected 'radtune 2')", path.c_str(), lineno);
                return RAD_E_FORMAT;
            }
            if (tok[1] != "2") {
                RAD_WARN("%s: cache format version %.*s, this build reads 2 -- ignoring the cache",
                         path.c_str(), (int)tok[1].size(), tok[1].data());
                return RAD_E_FORMAT;
            }
            saw_magic = true;
            continue;
        }
        if (tok[0] == "machine") {
            /* A cache from another card is wrong, not just slow (tunecache.h): a file renamed or
             * copied to this machine's name, or a bare/malformed machine line, is refused. */
            if (tok.size() != 2 || std::string(tok[1]) != machine) {
                RAD_WARN("%s: measured on '%.*s' but this machine is '%s' -- ignoring the cache",
                         path.c_str(),
                         tok.size() >= 2 ? (int)tok[1].size() : 0,
                         tok.size() >= 2 ? tok[1].data() : "",
                         machine.c_str());
                rows_.clear();
                index_.clear();
                return RAD_E_FORMAT;
            }
            continue;
        }
        if (tok.size() < 5) { ++bad; continue; }

        TuneRow r;
        r.kernel   = std::string(tok[0]);
        r.plugin   = std::string(tok[1]);
        r.choice   = std::string(tok[2]) == "-" ? std::string() : std::string(tok[2]);
        const std::string us_s(tok[3]);
        char* us_end = nullptr;
        errno = 0;
        r.us       = std::strtod(us_s.c_str(), &us_end);
        /* save() writes an empty date as "-", as it does an empty choice. */
        r.measured = tok[4] == "-" ? std::string() : std::string(tok[4]);
        for (size_t i = 5; i < tok.size(); ++i) {
            if (i > 5) r.geom += ' ';
            r.geom.append(tok[i]);
        }
        /* Reject trailing garbage, overflow, non-positive values, nan, and inf. */
        if (errno == ERANGE || !us_end || *us_end != '\0' || us_end == us_s.c_str() ||
            !(r.us > 0.0) || !std::isfinite(r.us)) {
            ++bad;
            continue;
        }
        put(r);
    }

    if (!saw_magic) {
        RAD_WARN("%s: empty or missing the 'radtune 2' line", path.c_str());
        return RAD_E_FORMAT;
    }
    if (bad)
        RAD_WARN("%s: %d malformed row(s) ignored. A cache is an optimisation; a typo in it must "
                 "not stop a server.", path.c_str(), bad);
    RAD_DEBUG("tune cache %s: %zu row(s)", path.c_str(), rows_.size());
    return RAD_OK;
}

int TuneCache::save(const std::string& home) const {
    const std::string dir  = home + "/tune";
    const std::string path = path_for(home, machine_);

    if (::mkdir(dir.c_str(), 0755) != 0 && errno != EEXIST) {
        RAD_ERR("%s: %s", dir.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }

    /* Write exclusively to a unique temp file then rename, so an interrupted rad-tune leaves the
     * previous cache intact and a symlink at a predictable `.tmp` name cannot be clobbered. */
    static std::atomic<uint64_t> g_tune_seq{0};
    std::string tmp;
    int fd = -1;
    for (int attempt = 0; attempt < 16; ++attempt) {
        tmp = path + ".tmp." + std::to_string((long long)::getpid()) + "." +
              std::to_string((unsigned long long)rad_mono_ns()) + "." +
              std::to_string((unsigned long long)g_tune_seq.fetch_add(1, std::memory_order_relaxed));
        fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
        if (fd >= 0 || errno != EEXIST) break;
    }
    if (fd < 0) { RAD_ERR("%s: %s", tmp.c_str(), std::strerror(errno)); return RAD_E_IO; }
    FILE* f = ::fdopen(fd, "wb");
    if (!f) {
        const int err = errno;
        ::close(fd);
        ::unlink(tmp.c_str());
        RAD_ERR("%s: %s", tmp.c_str(), std::strerror(err));
        return RAD_E_IO;
    }

    ::fprintf(f, "radtune 2\n");
    ::fprintf(f, "machine %s\n", machine_.c_str());
    ::fprintf(f, "# kernel plugin choice us measured geometry\n");

    /* Sorted, so the file is stable across runs and diffs show real changes. */
    std::vector<const TuneRow*> v;
    v.reserve(rows_.size());
    for (const auto& r : rows_) v.push_back(&r);
    std::sort(v.begin(), v.end(), [](const TuneRow* a, const TuneRow* b) {
        if (a->kernel != b->kernel) return a->kernel < b->kernel;
        if (a->plugin != b->plugin) return a->plugin < b->plugin;
        return a->geom < b->geom;
    });

    auto has_ws_or_ctrl = [](const std::string& s) {
        for (unsigned char c : s)
            if (c <= 0x20 || c == 0x7f) return true;
        return false;
    };
    auto has_nl = [](const std::string& s) {
        return s.find('\n') != std::string::npos || s.find('\r') != std::string::npos;
    };
    for (const TuneRow* r : v) {
        if (r->kernel.empty() || r->plugin.empty() ||
            has_ws_or_ctrl(r->kernel) || has_ws_or_ctrl(r->plugin) ||
            has_ws_or_ctrl(r->choice) || has_ws_or_ctrl(r->measured) ||
            has_nl(r->geom)) {
            RAD_WARN("tune cache: skipping '%s' -- an empty or whitespace/control-containing "
                     "field cannot be written to a whitespace-delimited row", r->kernel.c_str());
            continue;
        }
        ::fprintf(f, "%s %s %s %.6f %s %s\n", r->kernel.c_str(), r->plugin.c_str(),
                  r->choice.empty() ? "-" : r->choice.c_str(), r->us,
                  r->measured.empty() ? "-" : r->measured.c_str(), r->geom.c_str());
    }

    const int flush_rc = ::fflush(f);
    const int close_rc = ::fclose(f);
    if (flush_rc != 0 || close_rc != 0) {
        RAD_ERR("%s: %s", tmp.c_str(), std::strerror(errno));
        ::unlink(tmp.c_str());
        return RAD_E_IO;
    }
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        RAD_ERR("%s -> %s: %s", tmp.c_str(), path.c_str(), std::strerror(errno));
        ::unlink(tmp.c_str());
        return RAD_E_IO;
    }
    return RAD_OK;
}

}  /* namespace rad */
