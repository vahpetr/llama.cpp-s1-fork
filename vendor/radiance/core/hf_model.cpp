/* hf_model.cpp -- resolve a --model that is a Hugging Face repo id (hf_model.h).
 *
 * main.cpp calls resolve_hf_model() once, between config_parse and the Engine; bring-up then sees
 * a plain file or directory. Fetching is scripts/hfget.sh (curl and jq), run as a child process
 * from libexec/radiance/ beside the binary, installed or in the build tree.
 *
 * Downloads go to the XDG cache by default, or --download-dir (vLLM's name), not $RADIANCE_HOME,
 * which is a plugin search path whose default is not user-writable.
 *
 * An unreachable hub does not stop a restart: hfget.sh exits 3 when it changed nothing on disk,
 * and the copy a complete fetch left (marked by its success manifest) is served with a warning.
 * Any other failure may leave a partial file, so nothing is served. */
#include "hf_model.h"

#include "rad_internal.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace rad {

namespace fs = std::filesystem;

namespace {

bool repo_part(const std::string& p) {
    if (p.empty() || p.front() == '.' || p.front() == '-') return false;
    for (char ch : p) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') || ch == '.' || ch == '_' || ch == '-';
        if (!ok) return false;
    }
    return true;
}

/* <exe>/../libexec/radiance/hfget.sh, which is where the install puts it and where the build
 * copies it. */
std::string hfget_path() {
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    if (n <= 0) return std::string();
    buf[n] = '\0';
    const fs::path p = fs::path(buf).parent_path() / ".." / "libexec" / "radiance" / "hfget.sh";
    std::error_code ec;
    return fs::is_regular_file(p, ec) ? p.lexically_normal().string() : std::string();
}

/* The script's exit status, or -1 when it could not be run. `rev` empty leaves the script's own
 * default: the repo's moving default branch. */
int run_hfget(const std::string& script, const std::string& repo, const std::string& dest,
              const std::string& rev) {
    const pid_t pid = fork();
    if (pid < 0) {
        RAD_ERR("hfget: fork: %s", std::strerror(errno));
        return -1;
    }
    if (pid == 0) {
        const char* argv[] = { "sh", script.c_str(), repo.c_str(), dest.c_str(),
                               rev.empty() ? nullptr : rev.c_str(), nullptr };
        execv("/bin/sh", const_cast<char* const*>(argv));
        static constexpr char kMsg[] = "hfget: execv /bin/sh failed\n";
        const ssize_t ignored = ::write(STDERR_FILENO, kMsg, sizeof(kMsg) - 1);
        (void)ignored;
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0)
        if (errno != EINTR) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

/* Nearest existing ancestor is writable and traversable by the effective user. Used to detect
 * unwritable $HOME values such as HOME=/ in non-root containers before hfget.sh fails with EACCES. */
bool path_creatable_or_writable(const fs::path& p) {
    std::error_code ec;
    fs::path cur = p;
    while (!cur.empty()) {
        if (fs::exists(cur, ec))
            return ::access(cur.c_str(), W_OK | X_OK) == 0;
        const fs::path parent = cur.parent_path();
        if (parent == cur) break;
        cur = parent;
    }
    return false;
}

std::string join_subpath(const char* base, const char* sub) {
    std::string b(base);
    while (b.size() > 1 && b.back() == '/') b.pop_back();
    if (b == "/") return std::string(sub);
    return b + sub;
}

bool safe_private_dir_or_creatable(const std::string& root, const std::string& leaf) {
    auto check_existing = [](const std::string& p) -> int {
        struct stat st{};
        if (::lstat(p.c_str(), &st) != 0) return errno == ENOENT ? 0 : -1;
        if (!S_ISDIR(st.st_mode)) return -1;
        if (st.st_uid != ::geteuid() || (st.st_mode & (S_IWGRP | S_IWOTH)) != 0) return -1;
        return ::access(p.c_str(), W_OK | X_OK) == 0 ? 1 : -1;
    };
    const int r = check_existing(root);
    if (r < 0) return false;
    if (r == 0) {
        if (::mkdir(root.c_str(), 0700) != 0 && errno != EEXIST) return false;
        if (check_existing(root) <= 0) return false;
    }
    const int l = check_existing(leaf);
    if (l < 0) return false;
    return true;
}

}  /* namespace */

bool hf_repo_id(const std::string& s) {
    std::error_code ec;
    if (s.empty() || fs::exists(s, ec)) return false;
    const size_t slash = s.find('/');
    if (slash == std::string::npos || s.find('/', slash + 1) != std::string::npos) return false;
    const std::string owner = s.substr(0, slash), name = s.substr(slash + 1);
    if (!repo_part(owner) || !repo_part(name)) return false;
    for (const char* suf : { ".rad", ".safetensors", ".gguf", ".json" })
        if (name.ends_with(suf)) return false;
    return true;
}

std::string hf_default_download_dir() {
    if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x)
        return join_subpath(x, "/radiance/hf");
    if (const char* h = std::getenv("HOME"); h && *h) {
        const std::string dir = join_subpath(h, "/.cache/radiance/hf");
        if (path_creatable_or_writable(dir)) return dir;
        const char* tmp = std::getenv("TMPDIR");
        const char* base = (tmp && *tmp) ? tmp : "/tmp";
        const std::string uid_root =
            join_subpath(base, ("/radiance-" + std::to_string((unsigned long)::geteuid())).c_str());
        const std::string fallback = uid_root + "/hf";
        if (safe_private_dir_or_creatable(uid_root, fallback)) return fallback;
        return dir;
    }
    return std::string();
}

std::string hf_served_path(const std::string& dir, std::string* why) {
    std::vector<std::string> rad;
    int64_t other_fmt = 0;
    std::error_code ec;
    for (const fs::directory_entry& e : fs::directory_iterator(dir, ec)) {
        std::error_code fe;
        if (!e.is_regular_file(fe)) continue;
        const std::string name = e.path().filename().string();
        if (name.ends_with(".rad")) rad.push_back(name);
        /* A repo fetched with hfget holds its source weights beside anything the operator or a
         * conversion added later; a container sitting among them is not self-appointing. */
        else if (name.ends_with(".safetensors") || name.ends_with(".gguf")) ++other_fmt;
    }
    if (ec) {
        if (why) *why = dir + ": " + ec.message();
        return std::string();
    }
    if (rad.empty()) return dir;
    if (rad.size() == 1) {
        if (other_fmt > 0) {
            if (why)
                *why = dir + " holds the container " + rad[0] + " beside safetensors or gguf weights; " +
                       "pass the one to serve as --model " + dir + "/<file>";
            return std::string();
        }
        return dir + "/" + rad[0];
    }
    std::string names;
    for (size_t i = 0; i < rad.size(); ++i) names += (i ? ", " : "") + rad[i];
    if (why)
        *why = dir + " holds " + std::to_string(rad.size()) + " containers (" + names +
               "); pass the one to serve as --model " + dir + "/<file>";
    return std::string();
}

bool resolve_hf_model(Config& c) {
    if (!hf_repo_id(c.model)) return true;
    const std::string repo = c.model;
    const std::string root = c.download_dir.empty() ? hf_default_download_dir() : c.download_dir;
    if (root.empty()) {
        RAD_ERR("--model %s: no download directory -- neither XDG_CACHE_HOME nor HOME is set; "
                "name one with --download-dir", repo.c_str());
        return false;
    }
    const std::string dest = root + "/" + repo;
    std::error_code ec;
    const bool cached = fs::is_regular_file(dest + "/.hfget-manifest", ec);

    const std::string script = hfget_path();
    if (script.empty()) {
        if (!cached) {
            RAD_ERR("--model %s: not a path here, and hfget.sh, which fetches a Hugging Face repo, is "
                    "not installed beside this binary (libexec/radiance/)", repo.c_str());
            return false;
        }
        RAD_WARN("model: hfget.sh is not installed beside this binary; serving cached copy of %s",
                 repo.c_str());
    } else {
        RAD_INFO("model: %s is not a path here; fetching it as a Hugging Face repo into %s",
                 repo.c_str(), dest.c_str());
        const int rc = run_hfget(script, repo, dest, c.model_revision);
        if (rc != 0) {
            if (rc == 3 && cached) {
                RAD_WARN("model: %s could not be checked for changes (hfget.sh, above); serving the "
                         "copy fetched before", repo.c_str());
            } else {
                RAD_ERR("--model %s: not a path here, and fetching it as a Hugging Face repo failed "
                        "(hfget.sh exit %d, above)", repo.c_str(), rc);
                return false;
            }
        }
    }
    std::string why;
    const std::string path = hf_served_path(dest, &why);
    if (path.empty()) {
        RAD_ERR("--model %s: %s", repo.c_str(), why.c_str());
        return false;
    }
    c.model = path;
    RAD_INFO("model: serving %s", c.model.c_str());
    return true;
}

std::string hf_vectors_cache_dir(const Config& c) {
    const std::string root = c.download_dir.empty() ? hf_default_download_dir() : c.download_dir;
    if (root.empty()) return std::string();
    return root + "/" + kHfVectorsRepo;
}

bool hf_fetch_vectors(const Config& c, std::string* out_dir) {
    if (out_dir) out_dir->clear();
    const std::string dest = hf_vectors_cache_dir(c);
    if (dest.empty()) {
        RAD_WARN("control vectors: no download cache directory (set --download-dir, XDG_CACHE_HOME, "
                 "or HOME) to fetch %s", kHfVectorsRepo);
        return false;
    }
    std::error_code ec;
    const bool cached = fs::is_regular_file(dest + "/.hfget-manifest", ec);
    const std::string script = hfget_path();
    if (script.empty()) {
        if (cached) {
            if (out_dir) *out_dir = dest;
            return true;
        }
        RAD_WARN("control vectors: hfget.sh is not installed beside this binary (libexec/radiance/), "
                 "so %s could not be fetched", kHfVectorsRepo);
        return false;
    }
    RAD_INFO("control vectors: fetching %s into %s", kHfVectorsRepo, dest.c_str());
    const int rc = run_hfget(script, kHfVectorsRepo, dest, std::string());
    if (rc != 0) {
        if (rc == 3 && cached) {
            RAD_WARN("control vectors: %s could not be checked for updates (hfget.sh, above); "
                     "using cached copy in %s", kHfVectorsRepo, dest.c_str());
        } else {
            RAD_WARN("control vectors: fetching %s failed (hfget.sh exit %d)", kHfVectorsRepo, rc);
            return false;
        }
    }
    if (out_dir) *out_dir = dest;
    return true;
}

}  /* namespace rad */
