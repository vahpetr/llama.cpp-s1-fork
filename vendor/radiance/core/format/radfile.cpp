/* radfile.cpp -- the .rad reader and writer. Everything the reader assumes on the hot path, the
 * writer checks while writing and the reader re-checks at open; one file, so a layout change
 * touches both.
 */
#include "radfile.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/types.h>
#include <unistd.h>

#if defined(__linux__)
#include <sys/syscall.h>
#endif

namespace rad {

std::string rad_unit_name(int32_t layer, int32_t expert) {
    if (layer < 0)  return "model";
    if (expert < 0) return fmt("layer %d", layer);
    return fmt("layer %d expert %d", layer, expert);
}

/* ================================================================== reader */

RadFile::~RadFile() { close(); }

void RadFile::close() {
    if (base_) ::munmap(base_, (size_t)size_);
    if (fd_ >= 0) ::close(fd_);
    base_ = nullptr; size_ = 0; fd_ = -1;
    hdr_ = nullptr; meta_ = nullptr; dir_ = nullptr; planes_ = nullptr; encs_ = nullptr;
    prof_ = nullptr;
    vocab_ = VocabSection{};
    aux_vocab_ = VocabSection{};
    groups_.clear();
    by_name_.clear();
    keep_.clear();
    path_.clear();
}

int RadFile::read_at(void* dst, int64_t bytes, int64_t off) const {
    if (fd_ < 0) { RAD_ERR("read_at on a closed container"); return RAD_E_STATE; }
    if (off < 0 || bytes < 0 || off > size_ || bytes > size_ - off) {
        RAD_ERR("read_at [%lld, %lld) is outside the %lld-byte container",
                (long long)off, (long long)(off + bytes), (long long)size_);
        return RAD_E_FORMAT;
    }
    uint8_t* p = (uint8_t*)dst;
    while (bytes > 0) {
        const ssize_t got = ::pread(fd_, p, (size_t)bytes, (off_t)off);
        if (got < 0) {
            if (errno == EINTR) continue;
            RAD_ERR("%s: pread at %lld: %s", path_.c_str(), (long long)off, std::strerror(errno));
            return RAD_E_IO;
        }
        if (got == 0) {
            RAD_ERR("%s: pread at %lld returned 0 with %lld bytes still wanted",
                    path_.c_str(), (long long)off, (long long)bytes);
            return RAD_E_IO;
        }
        p += got; off += got; bytes -= got;
    }
    return RAD_OK;
}

bool rad_blob_range(const uint8_t* base, int64_t size, const void* p, int64_t n,
                    int64_t* off, int64_t* len) {
    if (!base || size <= 0 || !p || n <= 0) return false;
    const uintptr_t lo = (uintptr_t)base, a = (uintptr_t)p;
    const uint64_t hi = (uint64_t)lo + (uint64_t)size, end = (uint64_t)a + (uint64_t)n;
    if (a < lo || end > hi || end < (uint64_t)a) return false;   /* outside, or wraps */
    if (off) *off = (int64_t)(a - lo);
    if (len) *len = n;
    return true;
}

std::vector<std::pair<int64_t, int64_t>> rad_keep_complement(
    int64_t tables, int64_t size, std::vector<std::pair<int64_t, int64_t>> keep) {
    /* Clamp to the blob, drop empties, sort and merge: the caller may hand in one range per rank,
     * and every rank publishes the same table. */
    std::vector<std::pair<int64_t, int64_t>> k;
    k.reserve(keep.size());
    for (const auto& r : keep) {
        const int64_t a = std::max(r.first, tables), b = std::min(r.first + r.second, size);
        if (b > a) k.emplace_back(a, b);
    }
    std::sort(k.begin(), k.end());
    size_t m = 0;
    for (size_t i = 0; i < k.size(); ++i) {
        if (m && k[i].first <= k[m - 1].second) k[m - 1].second = std::max(k[m - 1].second, k[i].second);
        else k[m++] = k[i];
    }
    k.resize(m);
    /* Whole pages only, so a page that holds kept bytes stays: a gap's start rounds up and its
     * end rounds down (the blob's own end is the mapping's). */
    const int64_t pg = 4096;
    std::vector<std::pair<int64_t, int64_t>> out;
    auto gap = [&](int64_t a, int64_t b) {
        a = (a + pg - 1) / pg * pg;
        if (b < size) b = b / pg * pg;
        if (b > a) out.emplace_back(a, b - a);      /* (offset, bytes), as `keep` is written */
    };
    int64_t cur = tables;
    for (const auto& r : k) {
        if (r.first > cur) gap(cur, r.first);
        cur = std::max(cur, r.second);
    }
    if (cur < size) gap(cur, size);
    return out;
}

int64_t RadFile::keep_cached(const void* p, int64_t n) {
    int64_t off = 0, len = 0;
    if (rad_blob_range(base_, size_, p, n, &off, &len) &&
        std::find(keep_.begin(), keep_.end(), std::make_pair(off, len)) == keep_.end())
        keep_.emplace_back(off, len);
    int64_t kept = 0;
    for (const auto& r : keep_) kept += r.second;
    return kept;
}

void RadFile::drop_blob_cache() const {
    if (!base_ || !hdr_ || fd_ < 0) return;
    const int64_t tables = (int64_t)hdr_->data_off < size_ ? (int64_t)hdr_->data_off : size_;
    int64_t blob_end = std::min(size_, (int64_t)(hdr_->data_off + hdr_->data_bytes));
    /* Never evict a page shared with tail tables appended past the blob. */
    if (blob_end < size_) blob_end &= ~(int64_t)4095;
    if (tables >= blob_end) return;
    /* Unmap first, then drop the cache: the kernel cannot drop a page still mapped here. Only the
     * ranges that are not kept (keep_cached); with none kept this is the whole blob. */
    for (const auto& r : rad_keep_complement(tables, blob_end, keep_)) {
        ::madvise(base_ + r.first, (size_t)r.second, MADV_DONTNEED);
        ::posix_fadvise(fd_, (off_t)r.first, (off_t)r.second, POSIX_FADV_DONTNEED);
    }
}

/* Advisory, with no madvise: the load reads with pread and never maps these pages. The one region
 * read through the mapping (a Tier::Mapped table) is never passed here. */
void RadFile::drop_range(int64_t off, int64_t bytes) const {
    if (fd_ < 0 || bytes <= 0) return;
    ::posix_fadvise(fd_, (off_t)off, (off_t)bytes, POSIX_FADV_DONTNEED);
}

int RadFile::open(const char* path) {
    close();
    if (!path || !*path) return RAD_E_INVAL;
    path_ = path;

    fd_ = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) { RAD_ERR("%s: %s", path, std::strerror(errno)); return RAD_E_IO; }

    struct stat st{};
    if (::fstat(fd_, &st) != 0) { RAD_ERR("%s: %s", path, std::strerror(errno)); close(); return RAD_E_IO; }
    if (!S_ISREG(st.st_mode)) { RAD_ERR("%s: not a regular file", path); close(); return RAD_E_FORMAT; }
    size_ = (int64_t)st.st_size;
    if (size_ < (int64_t)sizeof(RadFileHeader)) {
        RAD_ERR("%s: %lld bytes is shorter than a .rad header (%zu)", path,
                (long long)size_, sizeof(RadFileHeader));
        close();
        return RAD_E_FORMAT;
    }

    void* m = ::mmap(nullptr, (size_t)size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (m == MAP_FAILED) { RAD_ERR("%s: mmap: %s", path, std::strerror(errno)); close(); return RAD_E_IO; }
    base_ = (uint8_t*)m;

    int s = validate();
    if (s < 0) { close(); return s; }

    /* The advice is deliberately asymmetric; keep it so. The tables are small and read at once,
     * so they get MADV_WILLNEED. The blob gets no advice: WILLNEED on a container larger than RAM
     * becomes a readahead storm that evicts what it just read and starves the load, and
     * MADV_SEQUENTIAL drops pages behind the pointer, which hurts when several cursors read
     * different regions. Tier::Mapped weights later advise their own range MADV_RANDOM
     * (engine_bringup.cpp), which wins for that sub-range. */
    const int64_t tables = (int64_t)hdr_->data_off < size_ ? (int64_t)hdr_->data_off : size_;
    ::madvise(base_, (size_t)tables, MADV_WILLNEED);
    /* A container extended in place (RadWriter::begin_append) keeps its tables past the blob. */
    const int64_t blob_end = (int64_t)(hdr_->data_off + hdr_->data_bytes);
    if ((int64_t)hdr_->str_off >= blob_end && blob_end < size_)
        ::madvise(base_ + (blob_end & ~(int64_t)(RAD_ALIGN_UNIT - 1)),
                  (size_t)(size_ - (blob_end & ~(int64_t)(RAD_ALIGN_UNIT - 1))), MADV_WILLNEED);
    s = index_experts();
    if (s < 0) { close(); return s; }

    by_name_.reserve((size_t)hdr_->dir_count * 2);
    for (int64_t i = 0; i < (int64_t)hdr_->dir_count; ++i)
        if (!by_name_.emplace(std::string_view(str(dir_[i].name)), i).second) {
            RAD_ERR("%s: '%s' is in the directory twice (rows %lld and %lld); a lookup by name "
                    "would serve only the first", path, str(dir_[i].name),
                    (long long)by_name_[std::string_view(str(dir_[i].name))], (long long)i);
            close();
            return RAD_E_FORMAT;
        }

    return RAD_OK;
}

/* Every header offset and count is untrusted until this has run; nothing later re-checks. */
int RadFile::validate() {
    hdr_ = (const RadFileHeader*)base_;

    if (hdr_->magic != RAD_MAGIC) {
        RAD_ERR("%s: not a .rad container (magic %08x, expected %08x)",
                path_.c_str(), hdr_->magic, RAD_MAGIC);
        return RAD_E_FORMAT;
    }
    if (hdr_->version != RAD_FORMAT_VER) {
        RAD_ERR("%s: .rad version %u, and this build reads only %u, which holds encodings rather "
                "than kernel layouts -- convert it again with rad-convert", path_.c_str(),
                hdr_->version, RAD_FORMAT_VER);
        return RAD_E_FORMAT;
    }
    if (hdr_->file_bytes > (uint64_t)size_) {
        RAD_ERR("%s: header claims %llu bytes, the file is %lld -- truncated",
                path_.c_str(), (unsigned long long)hdr_->file_bytes, (long long)size_);
        return RAD_E_FORMAT;
    }

    const uint64_t n = (uint64_t)size_;
    auto span_ok = [&](uint64_t off, uint64_t bytes) {
        return bytes == 0 ? off <= n : (off <= n && bytes <= n - off);
    };
    /* Check tables by count, never by count * sizeof: an untrusted uint64 count can wrap the
     * product (0x0AAAAAAAAAAAAAAB * 24 == 8) while the loops iterate the count. Divide into the
     * remaining space instead. */
    auto span_n = [&](uint64_t off, uint64_t count, uint64_t elem) {
        if (count == 0) return off <= n;
        return off <= n && count <= (n - off) / elem;
    };
    auto need = [&](bool ok, const char* what) {
        if (!ok) RAD_ERR("%s: %s lies outside the %lld-byte file", path_.c_str(), what,
                         (long long)size_);
        return ok;
    };

    if (!need(span_ok(hdr_->str_off, hdr_->str_bytes), "the string blob")) return RAD_E_FORMAT;
    if (hdr_->str_bytes == 0 || base_[hdr_->str_off + hdr_->str_bytes - 1] != 0) {
        RAD_ERR("%s: the string blob is empty or its last byte is not NUL, so a string offset "
                "near its end would read off the end of the mapping", path_.c_str());
        return RAD_E_FORMAT;
    }
    str_bytes_ = hdr_->str_bytes;

    if (!need(span_n(hdr_->meta_off, hdr_->meta_count, sizeof(RadFileKV)), "the metadata table"))
        return RAD_E_FORMAT;
    if (!need(span_n(hdr_->dir_off, hdr_->dir_count, sizeof(RadFileEntry)),
              "the weight directory")) return RAD_E_FORMAT;
    if (!need(span_n(hdr_->plane_off, hdr_->plane_count, sizeof(RadFilePlane)),
              "the plane table")) return RAD_E_FORMAT;
    if (!need(span_n(hdr_->enc_off, hdr_->enc_count, sizeof(RadEncoding)),
              "the encoding table")) return RAD_E_FORMAT;
    if (!need(span_n(hdr_->prof_off, hdr_->prof_count, sizeof(RadFileProfile)),
              "the expert profile")) return RAD_E_FORMAT;
    if (!need(span_ok(hdr_->vocab_off, hdr_->vocab_bytes), "the vocab section")) return RAD_E_FORMAT;
    if (!need(span_ok(hdr_->aux_vocab_off, hdr_->aux_vocab_bytes), "the second vocab section"))
        return RAD_E_FORMAT;
    if (!need(span_ok(hdr_->data_off, hdr_->data_bytes), "the data blob")) return RAD_E_FORMAT;

    if (hdr_->data_bytes && (hdr_->data_off % RAD_ALIGN_POOL) != 0) {
        RAD_ERR("%s: the data blob starts at %llu, which is not %u-aligned -- it could not be "
                "mapped with huge pages", path_.c_str(),
                (unsigned long long)hdr_->data_off, RAD_ALIGN_POOL);
        return RAD_E_FORMAT;
    }

    /* The tables are read in place through typed pointers, so each must sit on its element's
     * alignment (the writer places every one 8-aligned), as the vocab section's arrays must. */
    auto aligned = [&](uint64_t off, uint64_t count, size_t align, const char* what) {
        if (count == 0 || off % align == 0) return true;
        RAD_ERR("%s: %s starts at %llu, which is not %zu-aligned", path_.c_str(), what,
                (unsigned long long)off, align);
        return false;
    };
    if (!aligned(hdr_->meta_off, hdr_->meta_count, alignof(RadFileKV), "the metadata table") ||
        !aligned(hdr_->dir_off, hdr_->dir_count, alignof(RadFileEntry), "the weight directory") ||
        !aligned(hdr_->plane_off, hdr_->plane_count, alignof(RadFilePlane), "the plane table") ||
        !aligned(hdr_->enc_off, hdr_->enc_count, alignof(RadEncoding), "the encoding table") ||
        !aligned(hdr_->prof_off, hdr_->prof_count, alignof(RadFileProfile), "the expert profile"))
        return RAD_E_FORMAT;

    meta_ = (const RadFileKV*)(base_ + hdr_->meta_off);
    dir_  = (const RadFileEntry*)(base_ + hdr_->dir_off);
    planes_ = (const RadFilePlane*)(base_ + hdr_->plane_off);
    encs_ = (const RadEncoding*)(base_ + hdr_->enc_off);
    prof_ = (const RadFileProfile*)(base_ + hdr_->prof_off);

    for (uint64_t i = 0; i < hdr_->prof_count; ++i) {
        if (!std::isfinite(prof_[i].share) || prof_[i].share < 0.0f) {
            RAD_ERR("%s: profile entry #%llu has an invalid share", path_.c_str(),
                    (unsigned long long)i);
            return RAD_E_FORMAT;
        }
        if (prof_[i].layer < 0 || prof_[i].layer >= (1 << 20) ||
            prof_[i].expert < 0 || prof_[i].expert >= (1 << 20)) {
            RAD_ERR("%s: profile entry #%llu has out-of-range layer/expert (%d, %d)",
                    path_.c_str(), (unsigned long long)i, prof_[i].layer, prof_[i].expert);
            return RAD_E_FORMAT;
        }
    }

    auto str_ok = [&](rad_stroff o) { return o < str_bytes_; };

    if (!str_ok(hdr_->arch_id) || !str_ok(hdr_->model_name) || !str_ok(hdr_->quant) ||
        !str_ok(hdr_->recipe) ||
        !str_ok(hdr_->created_by)) {
        RAD_ERR("%s: a header string offset points outside the string blob", path_.c_str());
        return RAD_E_FORMAT;
    }

    for (uint64_t i = 0; i < hdr_->meta_count; ++i) {
        if (!str_ok(meta_[i].key) ||
            (meta_[i].type == RAD_P_STR && !str_ok(meta_[i].v.s))) {
            RAD_ERR("%s: metadata row %llu has a string offset outside the string blob",
                    path_.c_str(), (unsigned long long)i);
            return RAD_E_FORMAT;
        }
    }

    /* Refuse an encoding the core cannot read here, by index, rather than pass it to a layout
     * hook. Check NUL termination on every fixed string before handing the struct to rad_enc_valid. */
    for (uint64_t i = 0; i < hdr_->enc_count; ++i) {
        RadEncoding e;
        std::memcpy(&e, &encs_[i], sizeof e);
        if (e.n_planes < 1 || e.n_planes > RAD_ENC_MAX_PLANES ||
            e.scheme[RAD_ENC_STR - 1] || e.transform[RAD_ENC_STR - 1]) {
            RAD_ERR("%s: encoding %llu is not one the core can read", path_.c_str(),
                    (unsigned long long)i);
            return RAD_E_FORMAT;
        }
        for (int k = 0; k < e.n_planes; ++k)
            if (e.plane[k].role[RAD_ENC_STR - 1]) {
                RAD_ERR("%s: encoding %llu's plane %d has an unterminated role", path_.c_str(),
                        (unsigned long long)i, k);
                return RAD_E_FORMAT;
            }
        if (!rad_enc_valid(&e)) {
            RAD_ERR("%s: encoding %llu is not one the core can read", path_.c_str(),
                    (unsigned long long)i);
            return RAD_E_FORMAT;
        }
    }

    for (uint64_t i = 0; i < hdr_->dir_count; ++i) {
        const RadFileEntry& e = dir_[i];
        if (!str_ok(e.name) || !str_ok(e.quantizer) || !str_ok(e.options)) {
            RAD_ERR("%s: directory row %llu has a string offset outside the string blob",
                    path_.c_str(), (unsigned long long)i);
            return RAD_E_FORMAT;
        }
        if (e.rank == 0 || e.rank > RAD_MAX_RANK) {
            RAD_ERR("%s: '%s' has rank %u; the ABI allows 1..%d", path_.c_str(), str(e.name),
                    e.rank, RAD_MAX_RANK);
            return RAD_E_FORMAT;
        }
        for (uint32_t d = 0; d < e.rank; ++d)
            if (e.shape[d] <= 0) {
                RAD_ERR("%s: '%s' has extent %lld in dim %u", path_.c_str(), str(e.name),
                        (long long)e.shape[d], d);
                return RAD_E_FORMAT;
            }
        if (!span_ok(e.offset, e.bytes)) {
            RAD_ERR("%s: '%s' spans [%llu, %llu) which is outside the %lld-byte file -- truncated",
                    path_.c_str(), str(e.name), (unsigned long long)e.offset,
                    (unsigned long long)(e.offset + e.bytes), (long long)size_);
            return RAD_E_FORMAT;
        }
        if (e.bytes && (e.offset % RAD_ALIGN_UNIT) != 0) {
            RAD_ERR("%s: '%s' starts at %llu, not %u-aligned -- a transfer of it would straddle "
                    "a page boundary needlessly", path_.c_str(), str(e.name),
                    (unsigned long long)e.offset, RAD_ALIGN_UNIT);
            return RAD_E_FORMAT;
        }
        if (e.enc >= hdr_->enc_count) {
            RAD_ERR("%s: '%s' names encoding %u of %llu", path_.c_str(), str(e.name), e.enc,
                    (unsigned long long)hdr_->enc_count);
            return RAD_E_FORMAT;
        }
        const RadEncoding& enc = encs_[e.enc];
        if (e.n_planes != (uint32_t)enc.n_planes || e.plane_first > hdr_->plane_count ||
            e.n_planes > hdr_->plane_count - e.plane_first) {
            RAD_ERR("%s: '%s' names %u planes from %llu of %llu for an encoding of %d",
                    path_.c_str(), str(e.name), e.n_planes, (unsigned long long)e.plane_first,
                    (unsigned long long)hdr_->plane_count, enc.n_planes);
            return RAD_E_FORMAT;
        }
        /* Every plane is exactly its encoding's size and inside its entry, so readers slice planes
         * by arithmetic and the mover treats the entry as one span. Check shape multiplication
         * for overflow before calling rad_enc_view / rad_enc_plane_bytes. */
        int64_t rows = 1, cols = e.shape[e.rank - 1];
        for (uint32_t d = 0; d + 1 < e.rank; ++d) {
            if (__builtin_mul_overflow(rows, e.shape[d], &rows)) {
                RAD_ERR("%s: '%s' shape overflows int64", path_.c_str(), str(e.name));
                return RAD_E_FORMAT;
            }
        }
        if (rows <= 0 || cols <= 0) {
            RAD_ERR("%s: '%s' has non-positive view [%lld, %lld]", path_.c_str(), str(e.name),
                    (long long)rows, (long long)cols);
            return RAD_E_FORMAT;
        }
        for (uint32_t k = 0; k < e.n_planes; ++k) {
            const RadFilePlane& p = planes_[e.plane_first + k];
            const RadEncPlane& ep = enc.plane[k];
            int64_t pr = 0, pc = 0;
            if (ep.kind == RAD_PLANE_TABLE) {
                pr = ep.extent[0];
                pc = ep.extent[1];
            } else {
                const int64_t b0 = ep.block[0], b1 = ep.block[1];
                if (b0 < 0 || b1 < 0) {
                    RAD_ERR("%s: '%s' plane %u has negative block size", path_.c_str(), str(e.name), k);
                    return RAD_E_FORMAT;
                }
                int64_t n0 = 0, n1 = 0;
                if (b0 == 0) pr = 1;
                else if (__builtin_add_overflow(rows, b0 - 1, &n0)) {
                    RAD_ERR("%s: '%s' plane %u row count overflows", path_.c_str(), str(e.name), k);
                    return RAD_E_FORMAT;
                } else pr = n0 / b0;
                if (b1 == 0) pc = 1;
                else if (__builtin_add_overflow(cols, b1 - 1, &n1)) {
                    RAD_ERR("%s: '%s' plane %u col count overflows", path_.c_str(), str(e.name), k);
                    return RAD_E_FORMAT;
                } else pc = n1 / b1;
            }
            const int64_t bits = rad_dtype_bits(ep.dtype);
            int64_t rbits = 0, rbits7 = 0, want = 0;
            if (pr < 0 || pc < 0 || bits <= 0 ||
                __builtin_mul_overflow(bits, pc, &rbits) ||
                __builtin_add_overflow(rbits, (int64_t)7, &rbits7) ||
                __builtin_mul_overflow(pr, rbits7 / 8, &want) ||
                (int64_t)p.bytes != want || p.offset % RAD_ALIGN_SUB != 0 || p.offset < e.offset ||
                p.offset - e.offset > e.bytes || p.bytes > e.bytes - (p.offset - e.offset)) {
                RAD_ERR("%s: '%s' plane %u ('%s') is %llu bytes at %llu; its encoding over "
                        "[%lld, %lld] makes it %lld, %u-aligned inside [%llu, %llu)",
                        path_.c_str(), str(e.name), k, enc.plane[k].role,
                        (unsigned long long)p.bytes, (unsigned long long)p.offset,
                        (long long)rows, (long long)cols, (long long)want, RAD_ALIGN_SUB,
                        (unsigned long long)e.offset, (unsigned long long)(e.offset + e.bytes));
                return RAD_E_FORMAT;
            }
        }
    }

    /* ---------------------------------------------------------------- vocab */
    /* The vocab section, and the second one a generator may read its prompt through: the same
     * layout, each checked against its own extent. */
    auto read_vocab = [&](uint64_t voff, uint64_t vbytes, const char* what,
                          VocabSection* out) -> int {
        if (vbytes == 0) return RAD_OK;
        if (vbytes < sizeof(RadVocabHeader)) {
            RAD_ERR("%s: the %s section is %llu bytes, shorter than its own header (%zu)",
                    path_.c_str(), what, (unsigned long long)vbytes, sizeof(RadVocabHeader));
            return RAD_E_FORMAT;
        }
        /* The section is read in place through typed pointers, so the header and every array must
         * be aligned to their element (the writer guarantees it). */
        if (voff % alignof(RadVocabHeader) != 0) {
            RAD_ERR("%s: the %s section starts at %llu, which is not %zu-aligned", path_.c_str(),
                    what, (unsigned long long)voff, alignof(RadVocabHeader));
            return RAD_E_FORMAT;
        }
        const RadVocabHeader* v = (const RadVocabHeader*)(base_ + voff);
        /* Offset 0 means an optional array is absent (scores are unigram-only; types default to
         * normal). Nothing real lives at file offset 0. Token texts, merges and steps are not
         * optional: the writer places each one its count says exists, and a reader handed a
         * count with no array would read the file header in its place. */
        auto arr_ok = [&](uint64_t off, uint64_t bytes, size_t align, bool optional) {
            if (bytes == 0) return true;
            if (off == 0) return optional;
            return off >= voff && off - voff <= vbytes && bytes <= vbytes - (off - voff) &&
                   off % align == 0;
        };
        const uint64_t nt = v->n_tokens, nm = v->n_merges, ns = v->n_steps;
        if (!arr_ok(v->tok_text_off,  nt * sizeof(rad_stroff), alignof(rad_stroff), false) ||
            !arr_ok(v->tok_score_off, nt * sizeof(float), alignof(float), true) ||
            !arr_ok(v->tok_type_off,  nt, 1, true) ||
            !arr_ok(v->merge_off,     nm * 2 * sizeof(uint32_t), alignof(uint32_t), false) ||
            !arr_ok(v->step_off,      ns * sizeof(RadVocabStep), alignof(RadVocabStep), false)) {
            RAD_ERR("%s: the %s section's arrays do not fit inside it, or one is not aligned to its "
                    "element",
                    path_.c_str(), what);
            return RAD_E_FORMAT;
        }
        VocabSection& vs = *out;
        vs.h         = v;
        vs.tok_text  = (nt && v->tok_text_off) ? (const rad_stroff*)(base_ + v->tok_text_off) : nullptr;
        vs.tok_score = (nt && v->tok_score_off) ? (const float*)(base_ + v->tok_score_off) : nullptr;
        vs.tok_type  = (nt && v->tok_type_off)  ? (const uint8_t*)(base_ + v->tok_type_off) : nullptr;
        vs.merges    = (nm && v->merge_off) ? (const uint32_t*)(base_ + v->merge_off) : nullptr;
        vs.steps     = (ns && v->step_off) ? (const RadVocabStep*)(base_ + v->step_off) : nullptr;

        if (vs.tok_text)
            for (uint64_t i = 0; i < nt; ++i)
                if (!str_ok(vs.tok_text[i])) {
                    RAD_ERR("%s: %s token %llu points outside the string blob", path_.c_str(),
                            what, (unsigned long long)i);
                    return RAD_E_FORMAT;
                }
        if (vs.steps)
            for (uint64_t i = 0; i < ns; ++i)
                if (!str_ok(vs.steps[i].arg0) || !str_ok(vs.steps[i].arg1)) {
                    RAD_ERR("%s: %s step %llu points outside the string blob", path_.c_str(), what,
                            (unsigned long long)i);
                    return RAD_E_FORMAT;
                }
        if (vs.merges)
            for (uint64_t i = 0; i < nm * 2; ++i)
                if (vs.merges[i] >= nt) {
                    RAD_ERR("%s: %s merge %llu names token %u of %llu", path_.c_str(), what,
                            (unsigned long long)(i / 2), vs.merges[i], (unsigned long long)nt);
                    return RAD_E_FORMAT;
                }
        if (!str_ok(v->chat_template)) {
            RAD_ERR("%s: the %s section's chat template offset is outside the string blob",
                    path_.c_str(), what);
            return RAD_E_FORMAT;
        }
        return RAD_OK;
    };
    RAD_TRY(read_vocab(hdr_->vocab_off, hdr_->vocab_bytes, "vocab", &vocab_));
    RAD_TRY(read_vocab(hdr_->aux_vocab_off, hdr_->aux_vocab_bytes, "second vocab", &aux_vocab_));

    return RAD_OK;
}

/* Re-walk each layer's expert run and index it. The walk order is the invariant: experts 0..n-1
 * in directory order, each one's slots 0..n-1, no expert overlapping the one before it. Sizes and
 * encodings may differ expert to expert -- a mixed-rate table -- so a layer gets a stride only when
 * all its experts are one size; otherwise `expert_off`/`expert_unit` carry each one's extent, and
 * expert_ptr() reads the directory. Nothing on the engine's hot path uses the arithmetic. */
int RadFile::index_experts() {
    const int64_t n = (int64_t)hdr_->dir_count;
    int64_t i = 0;
    std::vector<int32_t> seen_layers;

    while (i < n) {
        if (dir_[i].expert < 0) { ++i; continue; }

        const int32_t layer = dir_[i].layer;
        if (std::find(seen_layers.begin(), seen_layers.end(), layer) != seen_layers.end()) {
            RAD_ERR("%s: layer %d's experts are not contiguous in the directory", path_.c_str(),
                    layer);
            return RAD_E_FORMAT;
        }
        seen_layers.push_back(layer);

        ExpertGroup g;
        g.layer       = layer;
        g.first_index = i;

        /* Expert 0 sets the layer's slot count. */
        int64_t j = i;
        while (j < n && dir_[j].layer == layer && dir_[j].expert == 0) ++j;
        g.n_slot = (int32_t)(j - i);
        if (g.n_slot <= 0 || g.n_slot > 8) {
            RAD_ERR("%s: layer %d expert 0 has %d slots; the directory supports 1..8",
                    path_.c_str(), layer, g.n_slot);
            return RAD_E_FORMAT;
        }
        g.base = dir_[i].offset;

        uint64_t unit_end = g.base;
        for (int32_t s = 0; s < g.n_slot; ++s) {
            const RadFileEntry& e = dir_[i + s];
            if (e.slot != s) {
                RAD_ERR("%s: layer %d expert 0's slots are %d at position %d -- the directory must "
                        "list them 0..n-1 in order", path_.c_str(), layer, e.slot, s);
                return RAD_E_FORMAT;
            }
            if (e.offset < g.base) {
                RAD_ERR("%s: layer %d expert 0 slot %d is before the expert's base", path_.c_str(),
                        layer, s);
                return RAD_E_FORMAT;
            }
            g.slot_off[s]   = e.offset - g.base;
            g.slot_bytes[s] = e.bytes;
            unit_end = std::max(unit_end, e.offset + e.bytes);
        }
        g.unit_bytes = unit_end - g.base;
        g.expert_off.push_back(g.base);
        g.expert_unit.push_back(g.unit_bytes);

        /* Every further expert must follow in order, carry the layer's slot count, and start at or
         * past the end of the expert before it. What it holds is its own; one_layout only asks
         * whether it holds it the same way expert 0 does. */
        int32_t e_id = 1;
        bool one_layout = true;
        uint64_t prev_end = unit_end;
        while (j < n && dir_[j].layer == layer && dir_[j].expert >= 0) {
            if (dir_[j].expert != e_id) {
                RAD_ERR("%s: layer %d's experts are listed out of order (expected %d, found %d)",
                        path_.c_str(), layer, e_id, dir_[j].expert);
                return RAD_E_FORMAT;
            }
            const uint64_t ebase = dir_[j].offset;
            if (ebase < prev_end) {
                RAD_ERR("%s: layer %d expert %d starts at %llu, inside or before the %llu bytes "
                        "of the expert before it, which run to %llu", path_.c_str(), layer, e_id,
                        (unsigned long long)ebase,
                        (unsigned long long)(prev_end - g.expert_off.back()),
                        (unsigned long long)prev_end);
                return RAD_E_FORMAT;
            }
            uint64_t e_end = ebase;
            /* Is this expert in the same run as the previous one -- every slot the same
             * encoding? Contiguity of runs makes that the whole test of run membership. */
            auto same_shape = [](const RadFileEntry& a, const RadFileEntry& b) {
                if (a.rank != b.rank) return false;
                for (uint32_t d = 0; d < a.rank && d < RAD_MAX_RANK; ++d)
                    if (a.shape[d] != b.shape[d]) return false;
                return true;
            };
            bool same_run = e_id > 0 && j + (int64_t)g.n_slot <= n;
            if (same_run)
                for (int32_t s = 0; s < g.n_slot && same_run; ++s)
                    same_run = dir_[j + s].enc == dir_[j - g.n_slot + s].enc &&
                               same_shape(dir_[j + s], dir_[j - g.n_slot + s]);
            for (int32_t s = 0; s < g.n_slot; ++s) {
                if (j + s >= n || dir_[j + s].layer != layer ||
                    dir_[j + s].expert != e_id || dir_[j + s].slot != s) {
                    RAD_ERR("%s: layer %d expert %d does not have the same %d slots expert 0 has",
                            path_.c_str(), layer, e_id, g.n_slot);
                    return RAD_E_FORMAT;
                }
                const RadFileEntry& e = dir_[j + s];
                if (e.offset < ebase) {
                    RAD_ERR("%s: layer %d expert %d slot %d is before the expert's base",
                            path_.c_str(), layer, e_id, s);
                    return RAD_E_FORMAT;
                }
                /* Uniformity across a run of equal encodings: a slot that shares the previous
                 * expert's encoding for that slot shares its sizes, shape and plane placements.
                 * Its POSITION inside the expert is forced too, but only between two experts of
                 * one run -- across a run boundary a slot's position shifts with the code sizes
                 * before it, which is exactly what mixing rates does. In a single-encoding layer
                 * every expert is same-run, and this chain ties the whole layer to expert 0 --
                 * the full uniformity 2.8.0's check asked for. */
                if (e_id > 0) {
                    const RadFileEntry& pe = dir_[j - g.n_slot + s];
                    const uint64_t pbase = dir_[j - g.n_slot].offset;
                    if (e.enc == pe.enc && same_shape(e, pe)) {
                        bool layout_ok = (e.bytes == pe.bytes && e.rank == pe.rank &&
                                          e.n_planes == pe.n_planes);
                        if (layout_ok && same_run)
                            layout_ok = (e.offset - ebase == pe.offset - pbase);
                        for (uint32_t d = 0; layout_ok && d < pe.rank && d < RAD_MAX_RANK; ++d)
                            if (e.shape[d] != pe.shape[d]) layout_ok = false;
                        for (uint32_t p = 0; layout_ok && p < pe.n_planes; ++p) {
                            const RadFilePlane& ep = planes_[e.plane_first + p];
                            const RadFilePlane& rp = planes_[pe.plane_first + p];
                            if (ep.bytes != rp.bytes || ep.offset - e.offset != rp.offset - pe.offset)
                                layout_ok = false;
                        }
                        if (!layout_ok) {
                            RAD_ERR("%s: layer %d expert %d slot %d shares expert %d's encoding "
                                    "but not its layout, shape, or planes -- experts of one "
                                    "encoding must share a shape and format",
                                    path_.c_str(), layer, e_id, s, e_id - 1);
                            return RAD_E_FORMAT;
                        }
                    }
                }
                if (e.offset - ebase != g.slot_off[s] || e.bytes != g.slot_bytes[s] ||
                    e.enc != dir_[g.first_index + s].enc)
                    one_layout = false;
                e_end = std::max(e_end, e.offset + e.bytes);
            }
            g.expert_off.push_back(ebase);
            g.expert_unit.push_back(e_end - ebase);
            prev_end = e_end;
            j += g.n_slot;
            ++e_id;
        }
        g.n_expert = e_id;

        /* Only a layer whose experts are laid out identically -- every slot at expert 0's offset and
         * of its size, and every base exactly one stride from the last -- gets a stride: that is
         * exactly the layout `base + id*stride + slot_off[s]` reproduces and slot_bytes[] and
         * unit_bytes describe. Anything else keeps the per-expert extents filled above, and its
         * directory rows answer for the sizes. */
        if (one_layout && g.n_expert > 1) {
            const uint64_t st = g.expert_off[1] - g.base;
            for (int32_t e = 2; e < g.n_expert && one_layout; ++e)
                if (g.expert_off[(size_t)e] != g.base + (uint64_t)e * st) one_layout = false;
        }
        if (one_layout)
            g.stride = g.n_expert > 1 ? g.expert_off[1] - g.base
                                      : align_up((int64_t)g.unit_bytes, RAD_ALIGN_UNIT);

        groups_.push_back(std::move(g));
        i = j;
    }
    return RAD_OK;
}

const RadFileEntry* RadFile::find(std::string_view name) const {
    auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : &dir_[it->second];
}

const RadFile::ExpertGroup* RadFile::group_for_layer(int32_t layer) const {
    for (const auto& g : groups_) if (g.layer == layer) return &g;
    return nullptr;
}

bool RadFile::get_i(const char* key, int64_t* out) const {
    for (uint64_t i = 0; i < hdr_->meta_count; ++i)
        if (meta_[i].type == RAD_P_INT && std::strcmp(str(meta_[i].key), key) == 0) {
            if (out) *out = meta_[i].v.i;
            return true;
        }
    return false;
}

bool RadFile::get_f(const char* key, double* out) const {
    for (uint64_t i = 0; i < hdr_->meta_count; ++i)
        if (std::strcmp(str(meta_[i].key), key) == 0) {
            if (meta_[i].type == RAD_KV_F64)      { if (out) *out = meta_[i].v.f; return true; }
            if (meta_[i].type == RAD_P_INT)       { if (out) *out = (double)meta_[i].v.i; return true; }
        }
    return false;
}

const char* RadFile::get_s(const char* key, const char* dflt) const {
    for (uint64_t i = 0; i < hdr_->meta_count; ++i)
        if (meta_[i].type == RAD_P_STR && std::strcmp(str(meta_[i].key), key) == 0)
            return str(meta_[i].v.s);
    return dflt;
}

/* ================================================================== writer */

RadWriter::~RadWriter() { if (began_) abort(); }

int RadWriter::begin(const char* path) {
    if (began_) return RAD_E_STATE;
    if (!path || !*path) return RAD_E_INVAL;

    path_       = path;
    spill_path_ = path_ + ".blob.tmp";
    sealed_ = late_ = false;

    fd_out_ = ::open(path_.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd_out_ < 0) { RAD_ERR("%s: %s", path_.c_str(), std::strerror(errno)); return RAD_E_IO; }

    /* The blob is spilled beside the target and spliced in at finish() (unless sealed): the
     * tables in front cannot be sized until every weight is added, and the blob is not held in
     * RAM. */
    fd_spill_ = ::open(spill_path_.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    spill_base_ = 0;
    if (fd_spill_ < 0) {
        RAD_ERR("%s: %s", spill_path_.c_str(), std::strerror(errno));
        ::close(fd_out_); fd_out_ = -1;
        return RAD_E_IO;
    }

    seen_expert_layers_.clear();
    cur_layer_ = cur_expert_ = grp_layer_ = -2;
    grp_n_slot_ = grp_slot_seen_ = grp_n_expert_ = 0;
    grp_prev_end_ = 0;
    began_ = true;
    resume_ = false;
    return RAD_OK;
}

/* A killed write resumed: neither file is truncated, so the planes the journal marked are still at
 * their offsets. Its spill is kept as well (a kill before seal() leaves the blob there; the seal
 * below rebases writes onto the target). The target's own tail is rewritten by finish(). */
int RadWriter::begin_resume(const char* path) {
    if (began_) return RAD_E_STATE;
    if (!path || !*path) return RAD_E_INVAL;

    path_       = path;
    spill_path_ = path_ + ".blob.tmp";
    sealed_ = late_ = false;

    /* Resume requires the existing partial output file: creating a fresh 0-byte file would let
     * journaled weights be skipped and silently zero-filled by ftruncate() on finish(). */
    fd_out_ = ::open(path_.c_str(), O_RDWR | O_CLOEXEC);
    if (fd_out_ < 0) {
        RAD_ERR("%s: cannot resume (%s); pass --no-resume to write from scratch",
                path_.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }

    fd_spill_ = ::open(spill_path_.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    spill_base_ = 0;
    if (fd_spill_ < 0) {
        RAD_ERR("%s: %s", spill_path_.c_str(), std::strerror(errno));
        ::close(fd_out_); fd_out_ = -1;
        return RAD_E_IO;
    }

    seen_expert_layers_.clear();
    cur_layer_ = cur_expert_ = grp_layer_ = -2;
    grp_n_slot_ = grp_slot_seen_ = grp_n_expert_ = 0;
    grp_prev_end_ = 0;
    began_ = true;
    resume_ = true;
    return RAD_OK;
}

/* After seal(): the weight's planes are already where finish() will find them. */
int RadWriter::mark_weight_done(int64_t idx) {
    if (!began_ || !sealed_ || idx < 0 || idx >= (int64_t)dir_.size()) return RAD_E_STATE;
    struct stat st{};
    if (::fstat(fd_out_, &st) != 0) return RAD_E_IO;
    const uint64_t fsz = st.st_size > 0 ? (uint64_t)st.st_size : 0;
    const uint64_t base = spill_base_ > 0 ? (uint64_t)spill_base_ : 0;
    for (uint32_t k = 0; k < dir_[idx].n_planes; ++k) {
        const size_t pi = (size_t)(dir_[idx].plane_first + k);
        if (fsz < base || planes_[pi].offset > fsz - base ||
            planes_[pi].bytes > fsz - base - planes_[pi].offset) {
            RAD_ERR("%s: resumed weight #%lld plane %u lies past file end (base=%llu off=%llu bytes=%llu fsz=%llu)",
                    path_.c_str(), (long long)idx, k,
                    (unsigned long long)base,
                    (unsigned long long)planes_[pi].offset,
                    (unsigned long long)planes_[pi].bytes,
                    (unsigned long long)fsz);
            return RAD_E_FORMAT;
        }
    }
    for (uint32_t k = 0; k < dir_[idx].n_planes; ++k) {
        const size_t pi = (size_t)(dir_[idx].plane_first + k);
        written_[pi] = (int64_t)planes_[pi].bytes;
    }
    return RAD_OK;
}

int RadWriter::sync() {
    if (fd_out_ < 0) return RAD_OK;
    return ::fdatasync(fd_out_) == 0 ? RAD_OK : RAD_E_IO;
}

/* Deliberate checkpoint: keep what was written for a resume, unlike abort()'s discard. */
void RadWriter::abort_keep() {
    if (fd_out_ >= 0)   ::close(fd_out_);
    if (fd_spill_ >= 0) ::close(fd_spill_);
    fd_out_ = fd_spill_ = -1;
    began_ = append_ = resume_ = false;
}

void RadWriter::abort() {
    if (!began_) return;
    if (append_) {
        /* The file is the caller's container: restore its header (a no-op unless finish_append()
         * failed in that write) and truncate the tail. */
        if (fd_out_ >= 0) {
            /* A failed restore leaves a file that is neither the old container nor the new one,
             * and the caller has only been told that the write failed. */
            const bool hdr_ok = ::pwrite(fd_out_, &old_hdr_, sizeof old_hdr_, 0) ==
                                (ssize_t)sizeof old_hdr_;
            const bool cut_ok = ::ftruncate(fd_out_, (off_t)old_size_) == 0;
            if (!hdr_ok || !cut_ok)
                RAD_ERR("%s: the append was undone only in part (%s) -- the container is damaged; "
                        "restore it from a copy", path_.c_str(),
                        !hdr_ok ? "its header could not be rewritten"
                                : "its tail could not be cut back");
            ::close(fd_out_);
        }
        if (fd_spill_ >= 0) ::close(fd_spill_);
        fd_out_ = fd_spill_ = -1;
        began_ = append_ = resume_ = false;
        return;
    }
    if (resume_) {
        /* A resumable write: both files hold every plane the journal marked, so keep them. */
        if (fd_out_ >= 0)   ::close(fd_out_);
        if (fd_spill_ >= 0) ::close(fd_spill_);
        fd_out_ = fd_spill_ = -1;
        began_ = resume_ = false;
        return;
    }
    if (fd_out_ >= 0)   ::close(fd_out_);
    if (fd_spill_ >= 0) ::close(fd_spill_);
    if (!path_.empty())       ::unlink(path_.c_str());
    if (!spill_path_.empty()) ::unlink(spill_path_.c_str());
    fd_out_ = fd_spill_ = -1;
    began_ = false;
}

/* ------------------------------------------------------------------ append in place */

/* Other processes holding the file open (/proc/<pid>/fd) or mapped (/proc/<pid>/maps). Processes
 * this user cannot inspect are not counted. */
static std::vector<long> other_users(dev_t dev, ino_t ino) {
    std::vector<long> who;
    DIR* d = ::opendir("/proc");
    if (!d) return who;
    const long me = (long)::getpid();
    while (dirent* e = ::readdir(d)) {
        char* end = nullptr;
        const long pid = std::strtol(e->d_name, &end, 10);
        if (!end || *end || pid <= 0 || pid == me) continue;
        bool hit = false;
        char dir[64];
        std::snprintf(dir, sizeof dir, "/proc/%ld/fd", pid);
        if (DIR* f = ::opendir(dir)) {
            while (dirent* x = ::readdir(f)) {
                if (x->d_name[0] == '.') continue;
                char link[384];
                std::snprintf(link, sizeof link, "%s/%s", dir, x->d_name);
                struct stat st{};
                if (::stat(link, &st) == 0 && st.st_dev == dev && st.st_ino == ino) {
                    hit = true;
                    break;
                }
            }
            ::closedir(f);
        }
        if (!hit) {
            char maps[64];
            std::snprintf(maps, sizeof maps, "/proc/%ld/maps", pid);
            if (FILE* m = std::fopen(maps, "r")) {
                char line[4096];
                while (!hit && std::fgets(line, sizeof line, m)) {
                    unsigned maj = 0, mnr = 0;
                    unsigned long long inode = 0;
                    if (std::sscanf(line, "%*s %*s %*s %x:%x %llu", &maj, &mnr, &inode) == 3 &&
                        inode == (unsigned long long)ino && maj == major(dev) && mnr == minor(dev))
                        hit = true;
                }
                std::fclose(m);
            }
        }
        if (hit) who.push_back(pid);
    }
    ::closedir(d);
    return who;
}

int RadWriter::begin_append(const char* path, const RadFile& old) {
    if (began_) return RAD_E_STATE;
    if (!path || !*path || !old.is_open()) return RAD_E_INVAL;
    path_ = path;
    spill_path_.clear();

    fd_out_ = ::open(path, O_RDWR | O_CLOEXEC);
    if (fd_out_ < 0) { RAD_ERR("%s: %s", path, std::strerror(errno)); return RAD_E_IO; }
    struct stat st{};
    if (::fstat(fd_out_, &st) != 0) {
        RAD_ERR("%s: %s", path, std::strerror(errno));
        ::close(fd_out_); fd_out_ = -1;
        return RAD_E_IO;
    }
    /* The file must be unchanged since `old` read it (header bytes and length), or the carried-over
     * directory would name the wrong bytes. */
    if (::pread(fd_out_, &old_hdr_, sizeof old_hdr_, 0) != (ssize_t)sizeof old_hdr_ ||
        std::memcmp(&old_hdr_, &old.header(), sizeof old_hdr_) != 0 ||
        (int64_t)st.st_size != old.size()) {
        RAD_ERR("%s: not the container that was read, or it changed since", path);
        ::close(fd_out_); fd_out_ = -1;
        return RAD_E_STATE;
    }
    const std::vector<long> who = other_users(st.st_dev, st.st_ino);
    if (!who.empty()) {
        RAD_ERR("%s is open in %zu other process(es), pid %ld first -- a running engine reads its "
                "header through its mapping, and extending the file rewrites that header. Stop "
                "it first.", path, who.size(), who[0]);
        ::close(fd_out_); fd_out_ = -1;
        return RAD_E_STATE;
    }

    old_size_     = (int64_t)st.st_size;
    old_data_off_ = old_hdr_.data_off;
    append_base_  = (old_size_ + (int64_t)RAD_ALIGN_POOL - 1) / RAD_ALIGN_POOL * RAD_ALIGN_POOL;
    fd_spill_ = ::dup(fd_out_);
    spill_base_ = append_base_;
    if (fd_spill_ < 0) {
        RAD_ERR("%s: %s", path, std::strerror(errno));
        ::close(fd_out_);
        fd_out_ = fd_spill_ = -1;
        return RAD_E_IO;
    }
    kept_expert_layers_.clear();
    new_expert_layers_.clear();
    seen_expert_layers_.clear();
    cur_layer_ = cur_expert_ = grp_layer_ = -2;
    grp_n_slot_ = grp_slot_seen_ = grp_n_expert_ = 0;
    grp_prev_end_ = 0;
    append_ = true;
    began_  = true;
    return RAD_OK;
}

int64_t RadWriter::add_existing(const Weight& w, const RadFile& old, const RadFileEntry& e) {
    if (!began_ || !append_) return RAD_E_STATE;
    if (w.name.empty() || names_.count(w.name)) {
        RAD_ERR("'%s': the container already holds a weight of this name", w.name.c_str());
        return RAD_E_INVAL;
    }
    if (w.expert >= 0 && new_expert_layers_.count(w.layer)) {
        RAD_ERR("'%s' is layer %d's expert %d, kept where it is, and this run writes other "
                "experts of that layer past the end: a layer is kept whole or written whole.",
                w.name.c_str(), w.layer, w.expert);
        return RAD_E_INVAL;
    }
    if (w.expert < 0) {
        const int st = check_unit_invariant(w, 0, 0);
        if (st < 0) return st;
    } else {
        if (grp_layer_ != -2 && grp_n_expert_ >= 2 && grp_slot_seen_ != grp_n_slot_) {
            RAD_ERR("'%s': layer %d expert %d has %d slots where expert 0 has %d.",
                    w.name.c_str(), grp_layer_, grp_n_expert_ - 1, grp_slot_seen_, grp_n_slot_);
            return RAD_E_INVAL;
        }
        if (seen_expert_layers_.count(w.layer) && !(cur_layer_ == w.layer && cur_expert_ >= 0)) {
            RAD_ERR("'%s': layer %d's experts are not contiguous in the directory",
                    w.name.c_str(), w.layer);
            return RAD_E_INVAL;
        }
        grp_layer_  = -2;
        cur_layer_  = w.layer;
        cur_expert_ = w.expert;
        seen_expert_layers_.insert(w.layer);
        kept_expert_layers_.insert(w.layer);
    }
    /* Bytes and encoding are the old entry's; provenance and movement group are the caller's. */
    RadFileEntry n = e;
    n.name        = intern(w.name);
    n.quantizer   = intern(w.quantizer);
    n.options     = intern(w.options);
    n.enc         = intern_encoding(old.encoding(e));
    n.layer       = w.layer;
    n.expert      = w.expert;
    n.slot        = w.slot;
    n.plane_first = (uint64_t)planes_.size();
    for (uint32_t k = 0; k < e.n_planes; ++k) {
        planes_.push_back(old.plane(e, (int)k));
        written_.push_back((int64_t)old.plane(e, (int)k).bytes);
    }
    dir_.push_back(n);
    dir_abs_.push_back(1);
    names_.insert(w.name);
    return (int64_t)dir_.size() - 1;
}

/* `e` with padding and unused plane slots zeroed, as the table holds it. */
static RadEncoding enc_normal(const RadEncoding& e) {
    RadEncoding c;
    std::memset(&c, 0, sizeof c);
    std::memcpy(c.scheme, e.scheme, sizeof c.scheme);
    std::memcpy(c.transform, e.transform, sizeof c.transform);
    c.n_planes = e.n_planes;
    for (int k = 0; k < e.n_planes && k < RAD_ENC_MAX_PLANES; ++k) c.plane[k] = e.plane[k];
    return c;
}

uint32_t RadWriter::intern_encoding(const RadEncoding& e) {
    /* Zero first so padding and unused plane slots are zeros: two converts of one checkpoint are
     * byte-identical, and stray bytes in a caller's unused slots do not create a second row. */
    const RadEncoding c = enc_normal(e);
    for (size_t i = 0; i < encs_.size(); ++i)
        if (rad_enc_equal(&encs_[i], &c)) return (uint32_t)i;
    encs_.push_back(c);
    return (uint32_t)(encs_.size() - 1);
}

rad_stroff RadWriter::intern(std::string_view s) {
    if (s.empty()) return 0;
    std::string key(s);
    auto it = strmap_.find(key);
    if (it != strmap_.end()) return it->second;
    if (sealed_) late_ = true;
    rad_stroff off = (rad_stroff)strblob_.size();
    strblob_.append(key);
    strblob_.push_back('\0');
    strmap_.emplace(std::move(key), off);
    return off;
}

void RadWriter::meta_i(std::string_view k, int64_t v) {
    if (sealed_) late_ = true;
    RadFileKV kv{}; kv.key = intern(k); kv.type = RAD_P_INT; kv.v.i = v; meta_.push_back(kv);
}
void RadWriter::meta_f(std::string_view k, double v) {
    if (sealed_) late_ = true;
    RadFileKV kv{}; kv.key = intern(k); kv.type = RAD_KV_F64; kv.v.f = v; meta_.push_back(kv);
}
void RadWriter::meta_s(std::string_view k, std::string_view v) {
    if (sealed_) late_ = true;
    RadFileKV kv{}; kv.key = intern(k); kv.type = RAD_P_STR; kv.v.s = intern(v); meta_.push_back(kv);
}

int RadWriter::meta_set_i(std::string_view k, int64_t v) {
    const auto it = strmap_.find(std::string(k));
    if (it == strmap_.end()) return RAD_E_INVAL;
    for (RadFileKV& kv : meta_)
        if (kv.key == it->second && kv.type == RAD_P_INT) { kv.v.i = v; return RAD_OK; }
    return RAD_E_INVAL;
}

void RadWriter::add_profile(int32_t layer, int32_t expert, float share) {
    if (sealed_) late_ = true;
    RadFileProfile p{}; p.layer = layer; p.expert = expert; p.share = share;
    prof_.push_back(p);
}

/* Movement-unit bookkeeping. A unit is a (layer, expert) pair for a routed expert (its gate/up/down
 * slots adjacent, since an expert is the unit of transfer) and one weight for everything else. */
int RadWriter::check_unit_invariant(const Weight& w, uint64_t off, uint64_t bytes) {
    int32_t  next_cur_layer     = cur_layer_;
    int32_t  next_cur_expert    = cur_expert_;
    int32_t  next_grp_layer     = grp_layer_;
    int32_t  next_grp_n_slot    = grp_n_slot_;
    int32_t  next_grp_slot_seen = grp_slot_seen_;
    int32_t  next_grp_n_expert  = grp_n_expert_;
    uint64_t next_grp_prev_end  = grp_prev_end_;

    const bool new_unit = (w.layer != next_cur_layer || w.expert != next_cur_expert);
    if (new_unit) { next_cur_layer = w.layer; next_cur_expert = w.expert; }

    /* Closing an active expert run: verify its last expert carried expert 0's slot count. */
    if (next_grp_layer != -2 && (w.expert < 0 || w.layer != next_grp_layer) &&
        next_grp_n_expert >= 2 && next_grp_slot_seen != next_grp_n_slot) {
        RAD_ERR("'%s': layer %d expert %d has %d slots where expert 0 has %d.",
                w.name.c_str(), next_grp_layer, next_grp_n_expert - 1, next_grp_slot_seen,
                next_grp_n_slot);
        return RAD_E_INVAL;
    }

    if (w.expert < 0) {
        cur_layer_  = next_cur_layer;
        cur_expert_ = next_cur_expert;
        grp_layer_  = -2;
        return RAD_OK;
    }

    bool new_layer = false;
    if (w.layer != next_grp_layer) {
        if (seen_expert_layers_.count(w.layer)) {
            RAD_ERR("'%s': layer %d's experts are not contiguous in the directory",
                    w.name.c_str(), w.layer);
            return RAD_E_INVAL;
        }
        if (w.expert != 0) {
            RAD_ERR("'%s': layer %d's experts start at %d. A layer's experts must be written "
                    "0..n-1 consecutively, or the directory cannot tell one layer's run from "
                    "another's.", w.name.c_str(), w.layer, w.expert);
            return RAD_E_INVAL;
        }
        new_layer          = true;
        next_grp_layer     = w.layer;
        next_grp_n_expert  = 0;
        next_grp_n_slot    = 0;
        next_grp_slot_seen = 0;
        next_grp_prev_end  = off;
    }

    if (new_unit) {
        if (w.expert != next_grp_n_expert) {
            RAD_ERR("'%s': layer %d expert %d follows expert %d. Experts must be written in "
                    "order.", w.name.c_str(), w.layer, w.expert, next_grp_n_expert - 1);
            return RAD_E_INVAL;
        }
        if (next_grp_n_expert == 1) next_grp_n_slot = next_grp_slot_seen;
        if (next_grp_n_expert >= 1 && next_grp_slot_seen != next_grp_n_slot) {
            RAD_ERR("'%s': layer %d expert %d has %d slots where expert 0 has %d.",
                    w.name.c_str(), w.layer, next_grp_n_expert - 1, next_grp_slot_seen,
                    next_grp_n_slot);
            return RAD_E_INVAL;
        }
        /* Experts may differ in size and format within a layer (a mixed-rate table), so no stride
         * and no per-slot size is enforced -- but the run may not overlap: the reader walks it in
         * directory order and each unit's bytes are its own entries. */
        if (off < next_grp_prev_end) {
            RAD_ERR("'%s': layer %d expert %d starts at %llu, inside the payload of the expert "
                    "before it, which runs to %llu.", w.name.c_str(), w.layer, w.expert,
                    (unsigned long long)off, (unsigned long long)next_grp_prev_end);
            return RAD_E_INVAL;
        }
        next_grp_slot_seen = 0;
        ++next_grp_n_expert;
    }

    if (w.slot != next_grp_slot_seen) {
        RAD_ERR("'%s': layer %d expert %d slot %d follows slot %d. Slots must be written 0..n-1.",
                w.name.c_str(), w.layer, w.expert, w.slot, next_grp_slot_seen - 1);
        return RAD_E_INVAL;
    }
    /* The reader addresses at most this many slots an expert (RadFile::ExpertGroup::slot_off). */
    constexpr int32_t kMaxSlots = (int32_t)(sizeof RadFile::ExpertGroup{}.slot_off /
                                            sizeof RadFile::ExpertGroup{}.slot_off[0]);
    if (w.slot >= kMaxSlots) {
        RAD_ERR("'%s': layer %d expert %d has more than %d slots, which the directory cannot "
                "address", w.name.c_str(), w.layer, w.expert, kMaxSlots);
        return RAD_E_INVAL;
    }

    if (off + bytes > next_grp_prev_end) next_grp_prev_end = off + bytes;
    ++next_grp_slot_seen;

    cur_layer_     = next_cur_layer;
    cur_expert_    = next_cur_expert;
    grp_layer_     = next_grp_layer;
    grp_n_slot_    = next_grp_n_slot;
    grp_slot_seen_ = next_grp_slot_seen;
    grp_n_expert_  = next_grp_n_expert;
    grp_prev_end_  = next_grp_prev_end;
    if (new_layer) seen_expert_layers_.insert(w.layer);
    return RAD_OK;
}

int64_t RadWriter::add_weight(const Weight& w) {
    if (!began_ || sealed_) return RAD_E_STATE;
    if (w.name.empty() || w.rank == 0 || w.rank > RAD_MAX_RANK) return RAD_E_INVAL;
    if (names_.count(w.name)) {
        RAD_ERR("'%s': the container already holds a weight of this name", w.name.c_str());
        return RAD_E_INVAL;
    }
    if (!rad_enc_valid(&w.enc)) {
        RAD_ERR("'%s': its encoding is not one the core can read", w.name.c_str());
        return RAD_E_INVAL;
    }
    for (uint32_t d = 0; d < w.rank; ++d)
        if (w.shape[d] <= 0) {
            RAD_ERR("'%s': extent %lld in dim %u", w.name.c_str(), (long long)w.shape[d], d);
            return RAD_E_INVAL;
        }
    if (append_ && w.expert >= 0 && kept_expert_layers_.count(w.layer)) {
        RAD_ERR("'%s' is layer %d's expert %d, and the container extended in place keeps "
                "experts of that layer: a layer is kept whole or written whole, and one "
                "written past the end joins no layer. Write the layer's whole table again, or "
                "convert to a new file.", w.name.c_str(), w.layer, w.expert);
        return RAD_E_INVAL;
    }

    /* Every entry starts on a movement-unit boundary (up to 4 KiB padding per matrix, tens of MB on
     * a large MoE) so a transfer never straddles a page needlessly. Planes follow at RAD_ALIGN_SUB
     * (a cacheline here), structure-of-arrays: codes stay dense and scales are their own stream. */
    int64_t rows = 0, cols = 0;
    rad_enc_view(w.rank, w.shape, &rows, &cols);
    const uint64_t off = (uint64_t)align_up(blob_bytes_, RAD_ALIGN_UNIT);
    uint64_t end = off;
    RadFileEntry e{};
    e.plane_first = (uint64_t)planes_.size();
    for (int k = 0; k < w.enc.n_planes; ++k) {
        const int64_t bytes = rad_enc_plane_bytes(&w.enc.plane[k], rows, cols);
        if (bytes <= 0) {
            RAD_ERR("'%s': plane %d ('%s') of its encoding has no size over [%lld, %lld]",
                    w.name.c_str(), k, w.enc.plane[k].role, (long long)rows, (long long)cols);
            planes_.resize((size_t)e.plane_first);
            written_.resize((size_t)e.plane_first);
            return RAD_E_INVAL;
        }
        RadFilePlane p{};
        p.offset = (uint64_t)align_up((int64_t)end, RAD_ALIGN_SUB);
        p.bytes  = (uint64_t)bytes;
        end = p.offset + p.bytes;
        planes_.push_back(p);
        written_.push_back(0);
    }
    const int st = check_unit_invariant(w, off, end - off);
    if (st < 0) {
        planes_.resize((size_t)e.plane_first);
        written_.resize((size_t)e.plane_first);
        return st;
    }
    if (append_ && w.expert >= 0) new_expert_layers_.insert(w.layer);

    e.name      = intern(w.name);
    e.quantizer = intern(w.quantizer);
    e.options   = intern(w.options);
    e.enc       = intern_encoding(w.enc);
    e.rank      = w.rank;
    for (uint32_t i = 0; i < RAD_MAX_RANK; ++i) e.shape[i] = i < w.rank ? w.shape[i] : 0;
    e.layer     = w.layer;
    e.expert    = w.expert;
    e.slot      = w.slot;
    e.n_planes  = (uint32_t)w.enc.n_planes;
    e.offset    = off;             /* blob-relative; finish() adds data_off */
    e.bytes     = end - off;
    blob_bytes_ = (int64_t)end;

    dir_.push_back(e);
    dir_abs_.push_back(0);
    names_.insert(w.name);
    return (int64_t)dir_.size() - 1;
}

int64_t RadWriter::add_weight(const Weight& w, const void* const* planes) {
    const int64_t idx = add_weight(w);
    if (idx < 0) return idx;
    for (int k = 0; k < w.enc.n_planes; ++k)
        RAD_TRY(write_plane(idx, k, 0, planes[k], plane_bytes(idx, k)));
    return idx;
}

int64_t RadWriter::add_same_as(const Weight& w, int64_t of) {
    if (!began_ || sealed_ || append_) return RAD_E_STATE;
    if (w.name.empty() || names_.count(w.name)) {
        RAD_ERR("'%s': the container already holds a weight of this name", w.name.c_str());
        return RAD_E_INVAL;
    }
    if (of < 0 || of >= (int64_t)dir_.size() || dir_abs_[(size_t)of] || same_as_.count(of) ||
        dir_[(size_t)of].expert >= 0 || w.expert >= 0) {
        RAD_ERR("'%s': weight #%lld is not one whose planes another name can share",
                w.name.c_str(), (long long)of);
        return RAD_E_INVAL;
    }
    const RadFileEntry& o = dir_[(size_t)of];
    const RadEncoding we = enc_normal(w.enc);
    bool same = rad_enc_valid(&w.enc) && rad_enc_equal(&encs_[o.enc], &we) && w.rank == o.rank;
    for (uint32_t i = 0; same && i < RAD_MAX_RANK; ++i)
        if ((i < w.rank ? w.shape[i] : 0) != o.shape[i]) same = false;
    if (!same) {
        RAD_ERR("'%s': its encoding or shape is not '%s''s, so it cannot share its planes",
                w.name.c_str(), strblob_.c_str() + o.name);
        return RAD_E_INVAL;
    }
    const int st = check_unit_invariant(w, 0, 0);
    if (st < 0) return st;
    RadFileEntry e = o;   /* the same offset, bytes, encoding and shape */
    e.name        = intern(w.name);
    e.quantizer   = intern(w.quantizer);
    e.options     = intern(w.options);
    e.layer       = w.layer;
    e.expert      = -1;
    e.slot        = w.slot;
    e.plane_first = (uint64_t)planes_.size();
    for (uint32_t k = 0; k < o.n_planes; ++k) {
        planes_.push_back(planes_[(size_t)(o.plane_first + k)]);
        written_.push_back(0);
    }
    dir_.push_back(e);
    dir_abs_.push_back(0);   /* blob-relative, as `of`'s: finish() moves both alike */
    same_as_.insert((int64_t)dir_.size() - 1);
    names_.insert(w.name);
    return (int64_t)dir_.size() - 1;
}

int64_t RadWriter::plane_bytes(int64_t idx, int k) const {
    if (idx < 0 || idx >= (int64_t)dir_.size() || k < 0 || (uint32_t)k >= dir_[idx].n_planes)
        return RAD_E_INVAL;
    return (int64_t)planes_[dir_[idx].plane_first + (uint64_t)k].bytes;
}

int RadWriter::write_plane(int64_t idx, int k, int64_t off, const void* data, int64_t bytes) {
    if (!began_) return RAD_E_STATE;
    if (idx < 0 || idx >= (int64_t)dir_.size() || dir_abs_[(size_t)idx] || same_as_.count(idx) ||
        k < 0 || (uint32_t)k >= dir_[idx].n_planes)
        return RAD_E_INVAL;
    const size_t pi = (size_t)(dir_[idx].plane_first + (uint64_t)k);
    const RadFilePlane& p = planes_[pi];
    if (off < 0 || bytes < 0 || (uint64_t)off > p.bytes || (uint64_t)bytes > p.bytes - (uint64_t)off ||
        (bytes > 0 && !data)) {
        RAD_ERR("weight %lld plane %d: %lld bytes at %lld do not fit its %llu", (long long)idx, k,
                (long long)bytes, (long long)off, (unsigned long long)p.bytes);
        return RAD_E_INVAL;
    }
    const uint8_t* q = (const uint8_t*)data;
    int64_t at = spill_base_ + (int64_t)p.offset + off, n = bytes;
    while (n > 0) {
        const ssize_t w = ::pwrite(fd_spill_, q, (size_t)n, (off_t)at);
        if (w < 0) {
            if (errno == EINTR) continue;
            RAD_ERR("%s: %s", append_ || sealed_ ? path_.c_str() : spill_path_.c_str(),
                    std::strerror(errno));
            return RAD_E_IO;
        }
        q += w; n -= w; at += w;
    }
    written_[pi] += bytes;
    return RAD_OK;
}

/* Every reserved byte must have been written; a short plane would be zeros indistinguishable from
 * codes. Counted, not range-tracked: overlapping writes would pass, but no producer writes a byte
 * twice. */
int RadWriter::check_complete() const {
    for (size_t i = 0; i < dir_.size(); ++i) {
        if (dir_abs_[i] || same_as_.count((int64_t)i)) continue;   /* written through another */
        for (uint32_t k = 0; k < dir_[i].n_planes; ++k) {
            const size_t pi = (size_t)(dir_[i].plane_first + k);
            if (written_[pi] != (int64_t)planes_[pi].bytes) {
                RAD_ERR("'%s' plane %u: %lld of its %llu bytes were written",
                        strblob_.c_str() + dir_[i].name, k, (long long)written_[pi],
                        (unsigned long long)planes_[pi].bytes);
                return RAD_E_STATE;
            }
        }
    }
    return RAD_OK;
}

/* A serialised vocab section's arrays rebased from section-relative to file offsets. */
static void rebase_vocab(std::vector<uint8_t>& blob, uint64_t at) {
    auto* vh = (RadVocabHeader*)blob.data();
    if (vh->tok_text_off)  vh->tok_text_off  += at;
    if (vh->tok_score_off) vh->tok_score_off += at;
    if (vh->tok_type_off)  vh->tok_type_off  += at;
    if (vh->merge_off)     vh->merge_off     += at;
    if (vh->step_off)      vh->step_off      += at;
}

static int validate_vocab_section(const void* blob, int64_t bytes) {
    if (!blob || bytes < (int64_t)sizeof(RadVocabHeader)) {
        RAD_ERR("the vocab section is %lld bytes, shorter than its own header (%zu)",
                (long long)bytes, sizeof(RadVocabHeader));
        return RAD_E_INVAL;
    }
    /* Check now what the reader would refuse at open, before a long convert is wasted. */
    const RadVocabHeader* h = (const RadVocabHeader*)blob;
    auto fits = [&](uint64_t off, uint64_t n) {
        return n == 0 || (off <= (uint64_t)bytes && n <= (uint64_t)bytes - off);
    };
    if (!fits(h->tok_text_off,  (uint64_t)h->n_tokens * sizeof(rad_stroff)) ||
        !fits(h->tok_score_off, h->tok_score_off ? (uint64_t)h->n_tokens * sizeof(float) : 0) ||
        !fits(h->tok_type_off,  h->tok_type_off ? h->n_tokens : 0) ||
        !fits(h->merge_off,     (uint64_t)h->n_merges * 2 * sizeof(uint32_t)) ||
        !fits(h->step_off,      (uint64_t)h->n_steps * sizeof(RadVocabStep)) ||
        (h->n_tokens && !h->tok_text_off) || (h->n_merges && !h->merge_off) ||
        (h->n_steps && !h->step_off)) {
        RAD_ERR("the vocab section's arrays do not fit inside its %lld bytes, or one its count "
                "names is absent. Its offsets must be "
                "SECTION-RELATIVE -- serialise with a section_file_off of 0 and let finish() "
                "rebase them.", (long long)bytes);
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

int RadWriter::set_aux_vocab_section(const void* blob, int64_t bytes) {
    if (!began_ || sealed_) return RAD_E_STATE;
    RAD_TRY(validate_vocab_section(blob, bytes));
    aux_vocab_blob_.assign((const uint8_t*)blob, (const uint8_t*)blob + bytes);
    have_aux_vocab_ = true;
    return RAD_OK;
}

int RadWriter::set_vocab_section(const void* blob, int64_t bytes) {
    if (!began_ || sealed_) return RAD_E_STATE;
    RAD_TRY(validate_vocab_section(blob, bytes));
    vocab_blob_.assign((const uint8_t*)blob, (const uint8_t*)blob + bytes);
    have_vocab_ = true;
    return RAD_OK;
}

/* ------------------------------------------------------------------ finish */
static int write_all(int fd, const void* p, int64_t n) {
    const uint8_t* q = (const uint8_t*)p;
    while (n > 0) {
        ssize_t w = ::write(fd, q, (size_t)n);
        if (w < 0) { if (errno == EINTR) continue; return RAD_E_IO; }
        q += w; n -= w;
    }
    return RAD_OK;
}

static int pwrite_all(int fd, const void* p, int64_t n, int64_t at) {
    const uint8_t* q = (const uint8_t*)p;
    while (n > 0) {
        ssize_t w = ::pwrite(fd, q, (size_t)n, (off_t)at);
        if (w < 0) { if (errno == EINTR) continue; return RAD_E_IO; }
        q += w; n -= w; at += w;
    }
    return RAD_OK;
}

static int pad_file(int fd, int64_t n) {
    static const uint8_t zero[65536] = {0};
    while (n > 0) {
        int64_t c = std::min<int64_t>(n, (int64_t)sizeof zero);
        RAD_TRY(write_all(fd, zero, c));
        n -= c;
    }
    return RAD_OK;
}

/* Sections in header order, 8-aligned, then the blob at a 2 MiB boundary so the mapping can use
 * huge pages. Interns the header's own strings, so it is the last thing that may. */
int64_t RadWriter::fill_header(RadFileHeader* hp, int64_t off) {
    auto place8 = [&](int64_t bytes) {
        off = align_up(off, 8);
        int64_t at = off;
        off += bytes;
        return at;
    };

    RadFileHeader& h = *hp;
    h = RadFileHeader{};
    h.magic       = RAD_MAGIC;
    h.version     = RAD_FORMAT_VER;
    h.arch_id     = intern(arch_);
    h.model_name  = intern(model_);
    h.quant       = intern(quant_);
    h.recipe      = intern(recipe_);
    h.created_by  = intern(created_by_);

    /* Interning is done: everything after this point only reads the blob. */
    h.str_off    = (uint64_t)place8((int64_t)strblob_.size());
    h.str_bytes  = strblob_.size();
    h.meta_off   = (uint64_t)place8((int64_t)(meta_.size() * sizeof(RadFileKV)));
    h.meta_count = meta_.size();
    h.dir_off    = (uint64_t)place8((int64_t)(dir_.size() * sizeof(RadFileEntry)));
    h.dir_count  = dir_.size();
    h.plane_off  = (uint64_t)place8((int64_t)(planes_.size() * sizeof(RadFilePlane)));
    h.plane_count= planes_.size();
    h.enc_off    = (uint64_t)place8((int64_t)(encs_.size() * sizeof(RadEncoding)));
    h.enc_count  = encs_.size();
    h.vocab_off  = (uint64_t)place8((int64_t)vocab_blob_.size());
    h.vocab_bytes= have_vocab_ ? vocab_blob_.size() : 0;
    if (have_aux_vocab_) {
        h.aux_vocab_off   = (uint64_t)place8((int64_t)aux_vocab_blob_.size());
        h.aux_vocab_bytes = aux_vocab_blob_.size();
    }
    h.prof_off   = (uint64_t)place8((int64_t)(prof_.size() * sizeof(RadFileProfile)));
    h.prof_count = prof_.size();
    return off;
}

void RadWriter::layout(RadFileHeader* hp) {
    const int64_t off = fill_header(hp, (int64_t)sizeof(RadFileHeader));
    hp->data_off   = (uint64_t)align_up(off, RAD_ALIGN_POOL);
    hp->data_bytes = (uint64_t)blob_bytes_;
    hp->file_bytes = hp->data_off + hp->data_bytes;
}

int RadWriter::seal() {
    if (!began_ || append_ || sealed_) return RAD_E_STATE;
    for (int64_t n : written_)
        if (n) {
            RAD_ERR("%s: seal() after a plane was written; the blob is already in the spill",
                    path_.c_str());
            return RAD_E_STATE;
        }
    layout(&hdr_);
    const int fd = ::dup(fd_out_);
    if (fd < 0) { RAD_ERR("%s: %s", path_.c_str(), std::strerror(errno)); return RAD_E_IO; }
    ::close(fd_spill_);
    ::unlink(spill_path_.c_str());
    spill_path_.clear();
    fd_spill_   = fd;
    spill_base_ = (int64_t)hdr_.data_off;
    sealed_     = true;
    return RAD_OK;
}

int RadWriter::finish() {
    if (!began_) return RAD_E_STATE;
    if (late_) {
        RAD_ERR("%s: a table changed after seal() fixed the layout", path_.c_str());
        abort();
        return RAD_E_STATE;
    }
    if (grp_layer_ != -2 && grp_n_expert_ >= 2 && grp_slot_seen_ != grp_n_slot_) {
        RAD_ERR("%s: layer %d expert %d has %d slots where expert 0 has %d.",
                path_.c_str(), grp_layer_, grp_n_expert_ - 1, grp_slot_seen_, grp_n_slot_);
        abort();
        return RAD_E_INVAL;
    }
    if (check_complete() < 0) { abort(); return RAD_E_STATE; }
    if (append_) return finish_append();

    RadFileHeader h{};
    if (sealed_) h = hdr_;
    else layout(&h);

    /* Blob-relative to absolute: one add each. data_off is 2 MiB-aligned and entries are 4 KiB-
     * aligned within the blob, so alignment is preserved. */
    for (auto& e : dir_) e.offset += h.data_off;
    for (auto& p : planes_) p.offset += h.data_off;
    if (have_vocab_) rebase_vocab(vocab_blob_, h.vocab_off);
    if (have_aux_vocab_) rebase_vocab(aux_vocab_blob_, h.aux_vocab_off);

    int st = RAD_OK;
    int64_t at = 0;
    auto emit = [&](const void* p, int64_t bytes, int64_t want_at) {
        if (st < 0) return;
        if (want_at > at) { st = pad_file(fd_out_, want_at - at); if (st < 0) return; at = want_at; }
        st = write_all(fd_out_, p, bytes);
        at += bytes;
    };

    emit(&h, (int64_t)sizeof h, 0);
    emit(strblob_.data(), (int64_t)strblob_.size(), (int64_t)h.str_off);
    emit(meta_.data(), (int64_t)(meta_.size() * sizeof(RadFileKV)), (int64_t)h.meta_off);
    emit(dir_.data(),  (int64_t)(dir_.size()  * sizeof(RadFileEntry)), (int64_t)h.dir_off);
    emit(planes_.data(), (int64_t)(planes_.size() * sizeof(RadFilePlane)), (int64_t)h.plane_off);
    emit(encs_.data(), (int64_t)(encs_.size() * sizeof(RadEncoding)), (int64_t)h.enc_off);
    if (have_vocab_) emit(vocab_blob_.data(), (int64_t)vocab_blob_.size(), (int64_t)h.vocab_off);
    if (have_aux_vocab_)
        emit(aux_vocab_blob_.data(), (int64_t)aux_vocab_blob_.size(),
             (int64_t)h.aux_vocab_off);
    emit(prof_.data(), (int64_t)(prof_.size() * sizeof(RadFileProfile)), (int64_t)h.prof_off);
    if (st < 0) { RAD_ERR("%s: %s", path_.c_str(), std::strerror(errno)); abort(); return st; }

    if (at < (int64_t)h.data_off) {
        st = pad_file(fd_out_, (int64_t)h.data_off - at);
        if (st < 0) { RAD_ERR("%s: %s", path_.c_str(), std::strerror(errno)); abort(); return st; }
        at = (int64_t)h.data_off;
    }

    /* Sealed: every plane is already at its final offset. Set the length explicitly, since the
     * blob's tail may be unwritten alignment. A failure of either leaves a file that is short or
     * not durable, so it fails the write rather than report a container that is not there. */
    if (sealed_) {
        if (::ftruncate(fd_out_, (off_t)h.file_bytes) != 0 || ::fsync(fd_out_) != 0) {
            RAD_ERR("%s: %s", path_.c_str(), std::strerror(errno));
            abort();
            return RAD_E_IO;
        }
        ::close(fd_out_);   fd_out_ = -1;
        ::close(fd_spill_); fd_spill_ = -1;
        began_ = false;
        return RAD_OK;
    }

    /* Splice the spill in with copy_file_range (in-kernel, reflinked on btrfs/xfs), falling back
     * to read/write where unsupported (tmpfs, older kernels). The spill is exactly the blob's
     * length. */
    if (::lseek(fd_spill_, 0, SEEK_SET) < 0) {
        RAD_ERR("%s: %s", spill_path_.c_str(), std::strerror(errno)); abort(); return RAD_E_IO;
    }
    /* The spill is freed as it is copied. Otherwise the splice needs twice the container's size
     * free (hundreds of GB) until the spill is unlinked. Punching holes behind the copy (ext4, xfs,
     * btrfs) returns blocks immediately, bounding peak disk use to one container plus a grain;
     * where unsupported, fallocate fails and the copy proceeds unchanged. */
    int64_t left = blob_bytes_;
    int64_t done = 0, punched = 0;
    auto punch_behind = [&](bool final_grain) {
#if defined(__linux__) && defined(FALLOC_FL_PUNCH_HOLE)
        /* 256 MiB grains: the syscall is negligible against the copy, as is the residual peak. */
        const int64_t grain = 256ll << 20;
        const int64_t len = done - punched;
        if (len <= 0 || (!final_grain && len < grain)) return;
        if (::fallocate(fd_spill_, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
                        (off_t)punched, (off_t)len) == 0) punched = done;
#else
        (void)final_grain;
#endif
    };

#if defined(__linux__) && defined(SYS_copy_file_range)
    while (left > 0) {
        /* An explicit input offset, so the punch and the read() fallback know where the copy
         * reached. */
        loff_t oi = (loff_t)done;
        ssize_t n = (ssize_t)syscall(SYS_copy_file_range, fd_spill_, &oi,
                                     fd_out_, (loff_t*)nullptr, (size_t)left, 0u);
        if (n <= 0) break;
        left -= n;
        done += n;
        punch_behind(false);
    }
#endif
    if (left > 0) {
        if (::lseek(fd_spill_, (off_t)done, SEEK_SET) < 0) {
            RAD_ERR("%s: %s", spill_path_.c_str(), std::strerror(errno)); abort(); return RAD_E_IO;
        }
        std::vector<uint8_t> buf(1 << 20);
        while (left > 0) {
            ssize_t r = ::read(fd_spill_, buf.data(), (size_t)std::min<int64_t>(left, (int64_t)buf.size()));
            if (r < 0) { if (errno == EINTR) continue; RAD_ERR("%s: %s", spill_path_.c_str(),
                                                               std::strerror(errno)); abort(); return RAD_E_IO; }
            if (r == 0) { RAD_ERR("%s: short read splicing the data blob", spill_path_.c_str());
                          abort(); return RAD_E_IO; }
            st = write_all(fd_out_, buf.data(), r);
            if (st < 0) { RAD_ERR("%s: %s", path_.c_str(), std::strerror(errno)); abort(); return st; }
            left -= r;
            done += r;
            punch_behind(false);
        }
    }
    punch_behind(true);

    if (::fsync(fd_out_) != 0) {
        RAD_ERR("%s: fsync: %s", path_.c_str(), std::strerror(errno));
        abort();
        return RAD_E_IO;
    }
    ::close(fd_out_);   fd_out_ = -1;
    ::close(fd_spill_); fd_spill_ = -1;
    ::unlink(spill_path_.c_str());
    began_ = false;
    return RAD_OK;
}

/* The new weights are already past the old end (write_plane()); write the tables, then the
 * header last. */
int RadWriter::finish_append() {
    blob_bytes_ = align_up(blob_bytes_, RAD_ALIGN_UNIT);
    const int64_t blob_end = append_base_ + blob_bytes_;

    RadFileHeader h{};
    const int64_t off = fill_header(&h, blob_end);

    /* The blob spans the old blob and the new weights, still pool-aligned at its start, with the
     * old tail's padding inside. */
    h.data_off   = old_data_off_;
    h.data_bytes = (uint64_t)(blob_end - (int64_t)old_data_off_);
    h.file_bytes = (uint64_t)off;

    for (size_t i = 0; i < dir_.size(); ++i)
        if (!dir_abs_[i]) dir_[i].offset += (uint64_t)append_base_;
    for (size_t i = 0; i < dir_.size(); ++i)
        if (!dir_abs_[i])
            for (uint32_t k = 0; k < dir_[i].n_planes; ++k)
                planes_[dir_[i].plane_first + k].offset += (uint64_t)append_base_;
    if (have_vocab_) rebase_vocab(vocab_blob_, h.vocab_off);
    if (have_aux_vocab_) rebase_vocab(aux_vocab_blob_, h.aux_vocab_off);

    int st = RAD_OK;
    auto put = [&](const void* p, int64_t bytes, uint64_t at) {
        if (st >= 0 && bytes > 0) st = pwrite_all(fd_out_, p, bytes, (int64_t)at);
    };
    put(strblob_.data(), (int64_t)strblob_.size(), h.str_off);
    put(meta_.data(), (int64_t)(meta_.size() * sizeof(RadFileKV)), h.meta_off);
    put(dir_.data(),  (int64_t)(dir_.size()  * sizeof(RadFileEntry)), h.dir_off);
    put(planes_.data(), (int64_t)(planes_.size() * sizeof(RadFilePlane)), h.plane_off);
    put(encs_.data(), (int64_t)(encs_.size() * sizeof(RadEncoding)), h.enc_off);
    if (have_vocab_) put(vocab_blob_.data(), (int64_t)vocab_blob_.size(), h.vocab_off);
    if (have_aux_vocab_)
        put(aux_vocab_blob_.data(), (int64_t)aux_vocab_blob_.size(),
            h.aux_vocab_off);
    put(prof_.data(), (int64_t)(prof_.size() * sizeof(RadFileProfile)), h.prof_off);
    if (st >= 0 && ::ftruncate(fd_out_, (off_t)off) != 0) st = RAD_E_IO;
    /* Make everything durable before the new header names it. */
    if (st >= 0 && ::fsync(fd_out_) != 0) st = RAD_E_IO;
    if (st < 0) { RAD_ERR("%s: %s", path_.c_str(), std::strerror(errno)); abort(); return st; }

    /* The way back: the old header and length. The old tables are still where that header
     * points, so restoring it and truncating recovers the file byte for byte. */
    {
        const std::string bak = path_ + ".pre-append";
        const std::string tmp = bak + ".tmp";
        const int fb = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        const int64_t len = old_size_;
        if (fb < 0 || write_all(fb, &old_hdr_, sizeof old_hdr_) < 0 ||
            write_all(fb, &len, sizeof len) < 0 || ::fsync(fb) != 0) {
            RAD_ERR("%s: %s", tmp.c_str(), std::strerror(errno));
            if (fb >= 0) ::close(fb);
            abort();
            return RAD_E_IO;
        }
        ::close(fb);
        if (::rename(tmp.c_str(), bak.c_str()) != 0) {
            RAD_ERR("%s: %s", bak.c_str(), std::strerror(errno));
            abort();
            return RAD_E_IO;
        }
    }

    if (pwrite_all(fd_out_, &h, (int64_t)sizeof h, 0) < 0 || ::fsync(fd_out_) != 0) {
        RAD_ERR("%s: writing the header: %s", path_.c_str(), std::strerror(errno));
        abort();
        return RAD_E_IO;
    }
    ::close(fd_out_);   fd_out_ = -1;
    ::close(fd_spill_); fd_spill_ = -1;
    began_ = append_ = false;
    return RAD_OK;
}

}  /* namespace rad */
