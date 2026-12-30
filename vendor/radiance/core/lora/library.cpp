/* lora/library.cpp -- see library.h. */
#include "lora/library.h"
#include "lora/adapter.h"
#include "rad_internal.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <deque>
#include <dirent.h>
#include <fcntl.h>
#include <filesystem>
#include <mutex>
#include <set>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace rad {
namespace lora {

bool valid_name(const std::string& n) {
    if (n.empty() || n.size() > 200 || n[0] == '/' || n[0] == '.') return false;
    if (n.find("..") != std::string::npos || n.find("//") != std::string::npos) return false;
    for (char c : n)
        if (!(std::isalnum((unsigned char)c) || c == '_' || c == '-' || c == '.' || c == '/' ||
              c == ' ' || c == '(' || c == ')' || c == '+' || c == ','))
            return false;
    return true;
}

std::string discovered_path(const std::string& dir, const std::string& name) {
    if (dir.empty() || !valid_name(name)) return {};
    std::error_code ec;
    const auto root = std::filesystem::canonical(dir, ec);
    if (ec) return {};
    const auto file = std::filesystem::canonical(root / (name + ".safetensors"), ec);
    if (ec || !std::filesystem::is_regular_file(file, ec)) return {};
    const auto relative = file.lexically_relative(root);
    if (relative.empty() || *relative.begin() == "..") return {};
    return file.string();
}

std::map<std::string, std::string> discovered_adapters(const std::string& directory) {
    std::map<std::string, std::string> n;
    if (!directory.empty()) {
        /* Two levels: the directory and its subdirectories, as a UI's lora folder is laid out. */
        std::vector<std::string> dirs{ "" };
        for (size_t i = 0; i < dirs.size(); ++i) {
            const std::string rel = dirs[i];
            DIR* d = opendir((directory + "/" + rel).c_str());
            if (!d) continue;
            while (dirent* e = readdir(d)) {
                const std::string fn = e->d_name;
                if (fn.empty() || fn[0] == '.') continue;
                const std::string p = rel + fn;
                struct stat sb{};
                if (stat((directory + "/" + p).c_str(), &sb) != 0) continue;
                if (S_ISDIR(sb.st_mode)) { if (rel.empty()) dirs.push_back(p + "/"); continue; }
                const size_t k = fn.size();
                if (k > 12 && fn.compare(k - 12, 12, ".safetensors") == 0) {
                    const std::string stem = p.substr(0, p.size() - 12);
                    std::string path = discovered_path(directory, stem);
                    if (!path.empty()) n.emplace(stem, std::move(path));
                }
            }
            closedir(d);
        }
    }
    return n;
}

/* Read on every listing, as the directory is. */
static Json sidecar(const std::string& adapter) {
    constexpr size_t max_bytes = 1u << 20;
    std::filesystem::path p(adapter);
    if (p.extension() != ".safetensors") return {};
    const std::filesystem::path dir = p.parent_path();
    p.replace_extension(".metadata.json");
    std::error_code ec;
    const auto root = std::filesystem::canonical(dir, ec);
    if (ec) return {};
    const auto canon = std::filesystem::canonical(p, ec);
    if (ec) return {};
    const auto rel = canon.lexically_relative(root);
    if (rel.empty() || *rel.begin() == "..") {
        RAD_WARN("lora: %s resolves outside its adapter directory; listed without its metadata",
                 p.c_str());
        return {};
    }
    const int fd = ::open(canon.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return {};
    struct stat sb{};
    if (::fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode)) {
        ::close(fd);
        return {};
    }
    if (sb.st_size > (off_t)max_bytes) {
        ::close(fd);
        RAD_WARN("lora: %s is over %zu bytes; listed without its metadata", p.c_str(), max_bytes);
        return {};
    }
    std::string text;
    if (sb.st_size > 0) text.reserve((size_t)sb.st_size);
    char buf[16384];
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return {};
        }
        if (n == 0) break;
        if (text.size() + (size_t)n > max_bytes) {
            ::close(fd);
            RAD_WARN("lora: %s is over %zu bytes; listed without its metadata", p.c_str(),
                     max_bytes);
            return {};
        }
        text.append(buf, (size_t)n);
    }
    ::close(fd);
    Json j = Json::parse_container(text);
    if (!j.is_object()) {
        RAD_WARN("lora: %s is not a JSON object; listed without its metadata", p.c_str());
        return {};
    }
    return j;
}

/* SHA-256 (FIPS 180-4) of a file, lowercase hex; empty when it cannot be read. */
static std::string file_sha256(const std::string& path) {
    static constexpr uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2 };
    uint32_t h[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    auto block = [&](const uint8_t* p) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 |
                   (uint32_t)p[4 * i + 2] << 8 | (uint32_t)p[4 * i + 3];
        for (int i = 16; i < 64; ++i)
            w[i] = w[i - 16] + (rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)) +
                   w[i - 7] + (rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10));
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], k = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = k + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) +
                                K[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            k = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += k;
    };
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return {};
    std::vector<uint8_t> buf(1u << 20);
    uint64_t total = 0;
    size_t n = 0;
    for (;;) {
        n = std::fread(buf.data(), 1, buf.size(), fp);
        total += n;
        const size_t whole = n / 64 * 64;
        for (size_t at = 0; at < whole; at += 64) block(buf.data() + at);
        if (n < buf.size()) {
            n -= whole;
            std::memmove(buf.data(), buf.data() + whole, n);
            break;
        }
    }
    const bool failed = std::ferror(fp) != 0;
    std::fclose(fp);
    if (failed) return {};
    /* The tail, a 1 bit, zeros, and the length in bits, to a whole block or two. */
    uint8_t tail[128] = {};
    std::memcpy(tail, buf.data(), n);
    tail[n] = 0x80;
    const size_t len = n < 56 ? 64 : 128;
    for (int i = 0; i < 8; ++i) tail[len - 1 - i] = (uint8_t)((total * 8) >> (8 * i));
    for (size_t at = 0; at < len; at += 64) block(tail + at);
    char hex[65];
    for (int i = 0; i < 8; ++i) std::snprintf(hex + 8 * i, 9, "%08x", h[i]);
    return std::string(hex, 64);
}

/* Each adapter's SHA-256, kept by path while its size and modification time stay the same. Reading
 * a large file whole takes seconds, so a listing never waits for it: one background thread hashes
 * the files a listing found unhashed, and later listings state what it has finished. Never freed,
 * as the thread may outlive static destruction. */
struct Hashes {
    struct Known { int64_t size = -1, mtime_ns = 0; std::string hex; };
    std::mutex mu;
    std::map<std::string, Known> known;
    std::deque<std::string> todo;
    std::set<std::string> queued;
    bool running = false;
};
static Hashes& hashes() {
    static Hashes* h = new Hashes;
    return *h;
}

static bool file_stamp(const std::string& path, int64_t* size, int64_t* mtime_ns) {
    struct stat sb{};
    if (::stat(path.c_str(), &sb) != 0) return false;
    *size = (int64_t)sb.st_size;
    *mtime_ns = (int64_t)sb.st_mtim.tv_sec * 1000000000 + sb.st_mtim.tv_nsec;
    return true;
}

static void hash_queued() {
    Hashes& hs = hashes();
    for (;;) {
        std::string path;
        {
            std::lock_guard lock(hs.mu);
            if (hs.todo.empty()) { hs.running = false; return; }
            path = std::move(hs.todo.front());
            hs.todo.pop_front();
        }
        Hashes::Known k;
        int64_t size = -1, mtime_ns = 0;
        const bool before = file_stamp(path, &k.size, &k.mtime_ns);
        if (before) k.hex = file_sha256(path);
        /* A file rewritten while it was read is hashed again by the next listing. */
        const bool same = before && !k.hex.empty() && file_stamp(path, &size, &mtime_ns) &&
                          size == k.size && mtime_ns == k.mtime_ns;
        std::lock_guard lock(hs.mu);
        if (same) hs.known[path] = std::move(k);
        hs.queued.erase(path);
    }
}

/* The adapter's SHA-256 if it has been hashed as it is now; otherwise empty, and queued. */
static std::string adapter_sha256(const std::string& path) {
    int64_t size = -1, mtime_ns = 0;
    if (!file_stamp(path, &size, &mtime_ns)) return {};
    Hashes& hs = hashes();
    std::lock_guard lock(hs.mu);
    const auto it = hs.known.find(path);
    if (it != hs.known.end() && it->second.size == size && it->second.mtime_ns == mtime_ns)
        return it->second.hex;
    if (hs.queued.insert(path).second) {
        hs.todo.push_back(path);
        if (!hs.running) {
            hs.running = true;
            try {
                std::thread(hash_queued).detach();
            } catch (...) {
                hs.running = false;
                hs.todo.pop_back();
                hs.queued.erase(path);
            }
        }
    }
    return {};
}

Json listing(const std::map<std::string, std::string>& adapters) {
    Json data = Json::array();
    for (const auto& [name, path] : adapters) {
        Json entry = { { "id", name }, { "object", "lora" } };
        /* The largest rank among its modules, which max_lora_rank on the card bounds; left out of
         * a file this engine cannot read as an adapter. */
        AdapterFile file;
        std::string why;
        if (file.open(path, &why) == RAD_OK) {
            int64_t rank = 0;
            for (const FileModule& m : file.modules()) rank = std::max(rank, rank_bound(m));
            entry["rank"] = rank;
        }
        if (std::string sha = adapter_sha256(path); !sha.empty()) entry["sha256"] = std::move(sha);
        if (Json metadata = sidecar(path); !metadata.is_null()) entry["metadata"] = std::move(metadata);
        data.push_back(std::move(entry));
    }
    return data;
}

}  /* namespace lora */
}  /* namespace rad */
