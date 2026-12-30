/* imatrix.cpp -- the two llama.cpp imatrix formats. The newer GGUF format delegates container
 * parsing to GgufFile (text/gguf.h); the legacy binary format is walked with a bounds-checked
 * cursor. Little-endian only. Every read is bounds-checked against the mapping: the file is
 * untrusted.
 */
#include "imatrix.h"
#include "text/gguf.h"

#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rad {
namespace {

constexpr uint32_t GGML_TYPE_F32 = 0;

struct Cursor {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;

    bool take(uint64_t n, const void** out = nullptr) {
        if (!ok || (uint64_t)(end - p) < n) { ok = false; return false; }
        if (out) *out = p;
        p += n;
        return true;
    }
    template <class T> bool get(T* out) {
        const void* q = nullptr;
        if (!take(sizeof(T), &q)) return false;
        std::memcpy(out, q, sizeof(T));
        return true;
    }
};

}  /* namespace */

ImatrixFile::~ImatrixFile() { close(); }

void ImatrixFile::close() {
    if (map_) ::munmap(map_, (size_t)map_bytes_);
    if (fd_ >= 0) ::close(fd_);
    map_ = nullptr; map_bytes_ = 0; fd_ = -1;
    gguf_ = false;
    entries_.clear(); index_.clear(); owned_.clear();
    dataset_.clear(); path_.clear();
    chunk_count_ = chunk_size_ = 0;
}

int ImatrixFile::open(const std::string& path) {
    close();
    path_ = path;

    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) { RAD_ERR("%s: %s", path.c_str(), std::strerror(errno)); return RAD_E_IO; }

    struct stat st{};
    if (::fstat(fd_, &st) != 0) { RAD_ERR("%s: %s", path.c_str(), std::strerror(errno));
                                  close(); return RAD_E_IO; }
    if (!S_ISREG(st.st_mode)) { RAD_ERR("%s: not a regular file", path.c_str());
                                close(); return RAD_E_FORMAT; }
    map_bytes_ = (uint64_t)st.st_size;
    if (map_bytes_ < 8) {
        RAD_ERR("%s: %llu bytes -- too short to be an imatrix", path.c_str(),
                (unsigned long long)map_bytes_);
        close();
        return RAD_E_FORMAT;
    }

    void* m = ::mmap(nullptr, (size_t)map_bytes_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (m == MAP_FAILED) { RAD_ERR("%s: mmap: %s", path.c_str(), std::strerror(errno));
                           close(); return RAD_E_IO; }
    map_ = (uint8_t*)m;

    int s;
    if (std::memcmp(map_, "GGUF", 4) == 0) { gguf_ = true;  s = read_gguf(map_, map_bytes_); }
    else                                   { gguf_ = false; s = read_legacy(map_, map_bytes_); }
    if (s < 0) { close(); return s; }

    for (size_t i = 0; i < entries_.size(); ++i) index_.emplace(entries_[i].name, i);
    RAD_INFO("imatrix %s: %s, %zu tensor(s)%s", path.c_str(), gguf_ ? "gguf" : "legacy",
             entries_.size(),
             chunk_count_ ? fmt(", %lld chunks of %lld", (long long)chunk_count_,
                                (long long)chunk_size_).c_str() : "");
    return RAD_OK;
}

/* ------------------------------------------------------------------ legacy */
int ImatrixFile::read_legacy(const uint8_t* p, uint64_t n) {
    Cursor c{ p, p + n };

    int32_t n_entries = 0;
    const uint64_t rem = (uint64_t)(c.end - c.p);
    /* Each legacy entry carries at least 3 int32 headers (12 bytes): cap reserve() by file size. */
    if (!c.get(&n_entries) || n_entries <= 0 || n_entries > (1 << 20) ||
        (uint64_t)n_entries > rem / 12) {
        RAD_ERR("%s: not a legacy imatrix (entry count %d)", path_.c_str(), n_entries);
        return RAD_E_FORMAT;
    }

    owned_.reserve((size_t)n_entries);
    entries_.reserve((size_t)n_entries);

    for (int32_t i = 0; i < n_entries; ++i) {
        int32_t name_len = 0;
        if (!c.get(&name_len) || name_len < 0 || (uint64_t)name_len > (uint64_t)(c.end - c.p)) {
            RAD_ERR("%s: entry %d has a %d-byte name, which does not fit", path_.c_str(), i,
                    name_len);
            return RAD_E_FORMAT;
        }
        const void* np = nullptr;
        if (!c.take((uint64_t)name_len, &np)) break;
        std::string name((const char*)np, (size_t)name_len);

        int32_t ncall = 0, nval = 0;
        if (!c.get(&ncall) || !c.get(&nval) || nval < 0) {
            RAD_ERR("%s: entry '%s' is truncated", path_.c_str(), name.c_str());
            return RAD_E_FORMAT;
        }
        const void* vp = nullptr;
        if (!c.take((uint64_t)nval * sizeof(float), &vp)) {
            RAD_ERR("%s: entry '%s' claims %d values, which run past the end of the file",
                    path_.c_str(), name.c_str(), nval);
            return RAD_E_FORMAT;
        }

        /* Copied: legacy float offsets depend on the name length, so they may be unaligned. */
        owned_.emplace_back((size_t)nval);
        std::memcpy(owned_.back().data(), vp, (size_t)nval * sizeof(float));

        ImatrixEntry e;
        e.name     = std::move(name);
        e.sum2     = reinterpret_cast<const uint8_t*>(owned_.back().data());
        e.counts   = nullptr;
        e.cols     = nval;
        e.n_expert = 1;
        e.ncall    = ncall;
        entries_.push_back(std::move(e));
    }

    if (!c.ok && entries_.empty()) {
        RAD_ERR("%s: truncated before the first entry", path_.c_str());
        return RAD_E_FORMAT;
    }
    /* The legacy format has no per-expert data, so a MoE quantised with it weights every expert by
     * the layer's aggregate; warn once. */
    RAD_WARN("%s is the legacy imatrix format: it has no per-expert dimension, so every expert in "
             "a layer will be weighted by the layer's aggregate activations. Re-collect with a "
             "current llama.cpp for per-expert importance.", path_.c_str());
    return RAD_OK;
}

/* ------------------------------------------------------------------ gguf */
int ImatrixFile::read_gguf(const uint8_t* p, uint64_t n) {
    GgufFile g;
    const int rc = g.open_memory(std::vector<uint8_t>(p, p + n), path_,
                                 /*require_tensor_alignment=*/false);
    if (rc < 0) return rc;
    if (g.version() != 3) {
        RAD_ERR("%s: GGUF version %u; this reader handles 3", path_.c_str(), g.version());
        return RAD_E_FORMAT;
    }

    if (const GgufKV* kv = g.find("imatrix.chunk_count");
        kv && !kv->is_array && kv->type == GGUF_U32 && !kv->i.empty())
        chunk_count_ = kv->i[0];
    if (const GgufKV* kv = g.find("imatrix.chunk_size");
        kv && !kv->is_array && kv->type == GGUF_U32 && !kv->i.empty())
        chunk_size_ = kv->i[0];
    if (const GgufKV* kv = g.find("imatrix.datasets");
        kv && kv->is_array && kv->type == GGUF_STR && !kv->s.empty())
        dataset_ = kv->s[0];

    /* Join `<base>.in_sum2` with `<base>.counts`, in file order. `held` (parallel to entries_) is
     * how many floats each half spans in the file, for the extent checks below. */
    std::unordered_map<std::string, size_t> by_base;
    struct Held { uint64_t sum2 = 0, counts = 0; };
    std::vector<Held> held;

    for (const GgufTensor& t : g.tensors()) {
        const bool is_sum2 =
            t.name.size() > 8 && t.name.compare(t.name.size() - 8, 8, ".in_sum2") == 0;
        const bool is_counts =
            t.name.size() > 7 && t.name.compare(t.name.size() - 7, 7, ".counts") == 0;
        if (!is_sum2 && !is_counts) continue;
        if (t.ggml_type != GGML_TYPE_F32) {
            RAD_WARN("%s: '%s' is ggml type %u, not f32 -- ignored", path_.c_str(),
                     t.name.c_str(), t.ggml_type);
            continue;
        }

        /* Point into our own mmap (`p`), which outlives `g`. GgufFile::open_memory already
         * validated that [g.data_off() + t.offset, +t.bytes) lies inside [0, n). */
        const uint8_t* fp = p + g.data_off() + t.offset;
        const uint64_t numel = t.bytes / sizeof(float);

        std::string base = t.name.substr(0, t.name.size() - (is_sum2 ? 8 : 7));
        auto it = by_base.find(base);
        if (it == by_base.end()) {
            ImatrixEntry e;
            e.name = base;
            by_base.emplace(base, entries_.size());
            it = by_base.find(base);
            entries_.push_back(std::move(e));
            held.emplace_back();
        }
        ImatrixEntry& e = entries_[it->second];
        if (is_sum2) {
            e.sum2     = fp;
            e.cols     = t.n_dims > 0 ? t.ne[0] : 0;
            e.n_expert = t.n_dims > 1 ? t.ne[1] : 1;
            held[it->second].sum2 = numel;
        } else {
            e.counts = fp;
            held[it->second].counts = numel;
        }
    }

    /* The queries index by the entry's claimed dims (from .in_sum2): `importance` reads cols floats
     * at expert * cols and `count` reads counts[expert]. Check both halves actually hold that
     * much. */
    std::vector<ImatrixEntry> kept;
    kept.reserve(entries_.size());
    for (size_t k = 0; k < entries_.size(); ++k) {
        ImatrixEntry& e = entries_[k];
        /* Counts without values is a collector bug. */
        if (!e.sum2 || e.cols <= 0) {
            RAD_WARN("%s: '%s' has counts but no .in_sum2 -- dropped", path_.c_str(),
                     e.name.c_str());
            continue;
        }
        if (e.n_expert < 1 || (uint64_t)e.cols > held[k].sum2 / (uint64_t)e.n_expert) {
            RAD_WARN("%s: '%s.in_sum2' claims %lld column(s) for %lld expert(s) and holds %llu "
                     "value(s) -- dropped", path_.c_str(), e.name.c_str(), (long long)e.cols,
                     (long long)e.n_expert, (unsigned long long)held[k].sum2);
            continue;
        }
        if (e.counts && held[k].counts < (uint64_t)e.n_expert) {
            RAD_WARN("%s: '%s.counts' holds %llu value(s) for %lld expert(s) -- ignored, so this "
                     "tensor contributes no expert profile", path_.c_str(), e.name.c_str(),
                     (unsigned long long)held[k].counts, (long long)e.n_expert);
            e.counts = nullptr;
        }
        kept.push_back(std::move(e));
    }
    entries_ = std::move(kept);
    return RAD_OK;
}

/* ------------------------------------------------------------------ queries */
const ImatrixEntry* ImatrixFile::find(const std::string& name) const {
    auto it = index_.find(name);
    return it == index_.end() ? nullptr : &entries_[it->second];
}

bool ImatrixFile::importance(const std::string& name, int64_t expert,
                             std::vector<float>* out) const {
    const ImatrixEntry* e = find(name);
    if (!e || !e->sum2 || e->cols <= 0 || expert < 0 || expert >= e->n_expert) return false;
    if (!out) return true;

    const uint8_t* src = e->sum2 + (size_t)expert * (size_t)e->cols * sizeof(float);

    /* Normalise to mean 1 only. Dividing by the expert's count first would be undone by the
     * normalisation and could only flush small columns to zero. Popularity across experts is
     * `count`'s job. An all-zero row falls back to uniform weights rather than NaN. */
    out->resize((size_t)e->cols);
    std::memcpy(out->data(), src, (size_t)e->cols * sizeof(float));
    double sum = 0.0;
    for (float v : *out) {
        if (!std::isfinite(v) || v < 0.0f) {
            std::fill(out->begin(), out->end(), 1.0f);
            return true;
        }
        sum += (double)v;
    }

    const double mean = sum / (double)e->cols;
    if (!(mean > 0.0) || !std::isfinite(mean)) {
        std::fill(out->begin(), out->end(), 1.0f);
        return true;
    }
    const float inv = (float)(1.0 / mean);
    if (!(inv > 0.0f) || !std::isfinite(inv)) {
        std::fill(out->begin(), out->end(), 1.0f);
        return true;
    }
    for (float& v : *out) v *= inv;
    return true;
}

bool ImatrixFile::importance_for(const std::string& weight, int64_t cols,
                                 std::vector<float>* out) const {
    /* llama.cpp's imatrix names each entry by its tensor, `.weight` and all
     * (blk.0.attn_q.weight.in_sum2); some writers drop the suffix. Either spelling is found. */
    std::string base = weight;
    const bool suffixed = base.size() > 7 && base.compare(base.size() - 7, 7, ".weight") == 0;
    if (suffixed) base.resize(base.size() - 7);
    auto look = [&](const std::string& b) -> const ImatrixEntry* {
        if (const ImatrixEntry* e = find(b)) return e;
        return suffixed ? find(b + ".weight") : nullptr;
    };
    int64_t expert = 0;
    const ImatrixEntry* e = look(base);
    if (!e) {
        /* `<stem>.<expert>`: the last component must be a plain decimal index. */
        const size_t dot = base.find_last_of('.');
        if (dot == std::string::npos || dot + 1 == base.size()) return false;
        for (size_t i = dot + 1; i < base.size(); ++i) {
            if (base[i] < '0' || base[i] > '9' || expert > ((int64_t)1 << 40)) return false;
            expert = expert * 10 + (base[i] - '0');
        }
        base.resize(dot);
        e = look(base);
    }
    if (!e || e->cols != cols) return false;
    return importance(e->name, expert, out);
}

double ImatrixFile::count(const std::string& name, int64_t expert) const {
    const ImatrixEntry* e = find(name);
    if (!e || !e->counts || expert < 0 || expert >= e->n_expert) return 0.0;
    float v = 0.0f;
    std::memcpy(&v, e->counts + (size_t)expert * sizeof(float), sizeof v);
    return (double)v;
}

}  /* namespace rad */
