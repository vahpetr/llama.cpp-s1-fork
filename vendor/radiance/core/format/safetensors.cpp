/* safetensors.cpp -- the reader and its small JSON scanner. Not a general JSON parser: the header
 * is one flat object of objects with three known keys, so strings, integer arrays and nested braces
 * suffice. Anything else is an error naming the byte offset.
 */
#include "safetensors.h"
#include "util/json.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rad {
namespace {

/* ------------------------------------------------------------------ a scanner, not a parser */
struct Scan {
    const char* p;
    const char* end;
    std::string err;

    void ws() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; }
    bool eat(char c) { ws(); if (p < end && *p == c) { ++p; return true; } return false; }
    bool peek(char c) { ws(); return p < end && *p == c; }
    bool fail(const char* what, const char* base) {
        if (err.empty()) err = fmt("%s at byte %lld of the header", what, (long long)(p - base));
        return false;
    }

    /* A JSON string with the escapes that occur in these files; \u is decoded to UTF-8 because
     * tensor names are compared. */
    bool str(std::string* out, const char* base) {
        ws();
        if (p >= end || *p != '"') return fail("expected a string", base);
        ++p;
        out->clear();
        while (p < end && *p != '"') {
            if (*p != '\\') { out->push_back(*p++); continue; }
            if (++p >= end) return fail("string ends inside an escape", base);
            switch (*p++) {
                case '"':  out->push_back('"');  break;
                case '\\': out->push_back('\\'); break;
                case '/':  out->push_back('/');  break;
                case 'b':  out->push_back('\b'); break;
                case 'f':  out->push_back('\f'); break;
                case 'n':  out->push_back('\n'); break;
                case 'r':  out->push_back('\r'); break;
                case 't':  out->push_back('\t'); break;
                case 'u': {
                    auto parse_hex4 = [](const char* s, unsigned* out_cp) {
                        unsigned v = 0;
                        for (int i = 0; i < 4; ++i) {
                            const unsigned char ch = (unsigned char)s[i];
                            unsigned d;
                            if (ch >= '0' && ch <= '9') d = (unsigned)(ch - '0');
                            else if (ch >= 'a' && ch <= 'f') d = (unsigned)(ch - 'a' + 10);
                            else if (ch >= 'A' && ch <= 'F') d = (unsigned)(ch - 'A' + 10);
                            else return false;
                            v = (v << 4) | d;
                        }
                        *out_cp = v;
                        return true;
                    };
                    if (end - p < 4) return fail("truncated \\u escape", base);
                    unsigned cp = 0;
                    if (!parse_hex4(p, &cp)) return fail("invalid \\u escape", base);
                    p += 4;
                    /* Join a surrogate pair (\uD800-\uDBFF \uDC00-\uDFFF) into one codepoint;
                     * encoding the halves separately is CESU-8, which compares unequal to the same
                     * name in UTF-8. An unpaired surrogate takes the three-byte path rather than
                     * being rejected: names are matched, not validated. */
                    if (cp >= 0xD800 && cp < 0xDC00 && end - p >= 6 && p[0] == '\\' &&
                        p[1] == 'u') {
                        unsigned lo = 0;
                        if (!parse_hex4(p + 2, &lo)) return fail("invalid \\u escape", base);
                        if (lo >= 0xDC00 && lo < 0xE000) {
                            cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                            p += 6;
                        }
                    }
                    if (cp < 0x80) out->push_back((char)cp);
                    else if (cp < 0x800) {
                        out->push_back((char)(0xC0 | (cp >> 6)));
                        out->push_back((char)(0x80 | (cp & 0x3F)));
                    } else if (cp < 0x10000) {
                        out->push_back((char)(0xE0 | (cp >> 12)));
                        out->push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                        out->push_back((char)(0x80 | (cp & 0x3F)));
                    } else {
                        out->push_back((char)(0xF0 | (cp >> 18)));
                        out->push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
                        out->push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                        out->push_back((char)(0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default: return fail("unknown escape", base);
            }
        }
        if (p >= end) return fail("unterminated string", base);
        ++p;
        return true;
    }

    bool i64(int64_t* out, const char* base) {
        ws();
        const char* s = p;
        if (p < end && *p == '-') ++p;
        if (p >= end || *p < '0' || *p > '9') return fail("expected an integer", base);
        while (p < end && *p >= '0' && *p <= '9') ++p;
        const std::string tok(s, (size_t)(p - s));
        char* ep = nullptr;
        errno = 0;
        const long long v = std::strtoll(tok.c_str(), &ep, 10);
        if (errno == ERANGE || ep != tok.c_str() + tok.size())
            return fail("integer out of range", base);
        *out = (int64_t)v;
        return true;
    }

    /* Skip one value of any type, so unknown keys in a tensor object are tolerated. */
    bool skip(const char* base) {
        ws();
        if (p >= end) return fail("truncated", base);
        if (*p == '"') { std::string t; return str(&t, base); }
        if (*p == '{' || *p == '[') {
            const char open = *p, close = (open == '{') ? '}' : ']';
            int depth = 0;
            while (p < end) {
                if (*p == '"') { std::string t; if (!str(&t, base)) return false; continue; }
                if (*p == open) ++depth;
                else if (*p == close && --depth == 0) { ++p; return true; }
                ++p;
            }
            return fail("unbalanced brackets", base);
        }
        while (p < end && *p != ',' && *p != '}' && *p != ']') ++p;
        return true;
    }
};

/* safetensors dtype names to RAD dtypes. */
uint32_t st_dtype(const std::string& s) {
    if (s == "BF16") return RAD_BF16;
    if (s == "F16")  return RAD_F16;
    if (s == "F32")  return RAD_F32;
    if (s == "I8")   return RAD_I8;
    if (s == "U8")   return RAD_U8;
    if (s == "I16")  return RAD_I16;
    if (s == "I32")  return RAD_I32;
    if (s == "I64")  return RAD_I64;
    if (s == "U32")  return RAD_U32;
    if (s == "BOOL") return RAD_BOOL;
    if (s == "F8_E4M3") return RAD_F8E4M3;
    if (s == "F8_E5M2") return RAD_F8E5M2;
    /* A bare biased exponent, 2^(e-127): an MX block's shared scale (DeepSeek-V4's `.scale`
     * tensors, one per 32x32 block of an FP8 linear or per 32 of K of an fp4 expert). */
    if (s == "F8_E8M0") return RAD_E8M0;
    /* F64 has no RAD_ equivalent; refused by name at use rather than approximated. */
    return RAD_DT_INVALID;
}

}  /* namespace */

namespace {
FileRevision revision_of(const struct stat& st) {
#ifdef __APPLE__
    const auto& modified = st.st_mtimespec;
    const auto& changed = st.st_ctimespec;
#else
    const auto& modified = st.st_mtim;
    const auto& changed = st.st_ctim;
#endif
    return { static_cast<uint64_t>(st.st_dev), static_cast<uint64_t>(st.st_ino),
             static_cast<uint64_t>(st.st_size), modified.tv_sec, changed.tv_sec,
             static_cast<int32_t>(modified.tv_nsec), static_cast<int32_t>(changed.tv_nsec) };
}
} // namespace

int read_file_revision(const std::string& path, FileRevision* revision) {
    if (!revision) return RAD_E_INVAL;
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) return RAD_E_IO;
    *revision = revision_of(st);
    return RAD_OK;
}

SafeTensorsFile::~SafeTensorsFile() { close(); }

void SafeTensorsFile::close() {
    if (map_) ::munmap(map_, (size_t)map_bytes_);
    if (fd_ >= 0) ::close(fd_);
    map_ = nullptr; map_bytes_ = 0; fd_ = -1;
    snapshot_revision_ = {};
    tensors_.clear(); index_.clear(); metadata_.clear(); path_.clear();
}

int SafeTensorsFile::open(const std::string& path) {
    return open_file(path, nullptr);
}

int SafeTensorsFile::open_snapshot(const std::string& path, uint64_t max_bytes,
                                    const FileRevision* expected) {
    return open_file(path, &max_bytes, expected);
}

int SafeTensorsFile::read_snapshot(const std::string& path, uint64_t max_bytes,
                                    const FileRevision* expected) {
    struct stat before{};
    if (::fstat(fd_, &before) != 0) return RAD_E_IO;
    if (!S_ISREG(before.st_mode) || before.st_size < 8) return RAD_E_FORMAT;
    const FileRevision revision = revision_of(before);
    if (expected && revision != *expected) return RAD_E_STATE;
    const uint64_t bytes = static_cast<uint64_t>(before.st_size);
    if (bytes > max_bytes || bytes > SIZE_MAX) return RAD_E_FULL;

    void* memory = ::mmap(nullptr, static_cast<size_t>(bytes), PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (memory == MAP_FAILED) return RAD_E_NOMEM;
    map_ = static_cast<uint8_t*>(memory);
    map_bytes_ = bytes;
    for (uint64_t offset = 0; offset < bytes;) {
        const auto count = static_cast<size_t>(std::min<uint64_t>(bytes - offset, 1 << 20));
        const ssize_t got = ::pread(fd_, map_ + offset, count, static_cast<off_t>(offset));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return RAD_E_IO;
        offset += static_cast<uint64_t>(got);
    }

    /* Check both the open file and its current pathname. If the source changed
     * while copying, the caller can snapshot the new revision on retry. */
    struct stat after{}, named{};
    if (::fstat(fd_, &after) != 0 || ::stat(path.c_str(), &named) != 0) return RAD_E_IO;
    if (revision != revision_of(after) || revision != revision_of(named)) return RAD_E_STATE;
    if (::mprotect(map_, static_cast<size_t>(bytes), PROT_READ) != 0) return RAD_E_IO;
    ::close(fd_);
    fd_ = -1;
    snapshot_revision_ = revision;
    return RAD_OK;
}

int SafeTensorsFile::open_file(const std::string& path, const uint64_t* snapshot_limit,
                                const FileRevision* expected) {
    close();
    path_ = path;

    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | (snapshot_limit ? O_NONBLOCK : 0));
    if (fd_ < 0) { RAD_ERR("%s: %s", path.c_str(), std::strerror(errno)); return RAD_E_IO; }

    if (snapshot_limit) {
        const int status = read_snapshot(path, *snapshot_limit, expected);
        if (status < 0) {
            RAD_ERR("%s: could not snapshot safetensors: %s", path.c_str(), rad_strerror(status));
            close();
            return status;
        }
    } else {
        struct stat st{};
        if (::fstat(fd_, &st) != 0) { RAD_ERR("%s: %s", path.c_str(), std::strerror(errno));
                                      close(); return RAD_E_IO; }
        if (!S_ISREG(st.st_mode)) { RAD_ERR("%s: not a regular file", path.c_str());
                                    close(); return RAD_E_FORMAT; }
        map_bytes_ = (uint64_t)st.st_size;
        if (map_bytes_ < 8) {
            RAD_ERR("%s: %llu bytes -- too short to be safetensors", path.c_str(),
                    (unsigned long long)map_bytes_);
            close();
            return RAD_E_FORMAT;
        }

        void* m = ::mmap(nullptr, (size_t)map_bytes_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (m == MAP_FAILED) { RAD_ERR("%s: mmap: %s", path.c_str(), std::strerror(errno));
                               close(); return RAD_E_IO; }
        map_ = (uint8_t*)m;
        /* Shards are read front-to-back during checkpoint conversion; sequential advice widens
         * kernel readahead and drops behind pages instead of stalling on default 4 KiB faults. */
        (void)::madvise(map_, (size_t)map_bytes_, MADV_SEQUENTIAL);
        (void)::posix_fadvise(fd_, 0, (off_t)map_bytes_, POSIX_FADV_SEQUENTIAL);
    }

    uint64_t hlen = 0;
    std::memcpy(&hlen, map_, 8);
    if (hlen == 0 || hlen > map_bytes_ - 8) {
        RAD_ERR("%s: header length %llu does not fit in a %llu-byte file", path.c_str(),
                (unsigned long long)hlen, (unsigned long long)map_bytes_);
        close();
        return RAD_E_FORMAT;
    }
    const uint8_t* data_base = map_ + 8 + hlen;
    const uint64_t data_bytes = map_bytes_ - 8 - hlen;

    const char* base = (const char*)map_ + 8;
    Scan sc{ base, base + hlen, {} };

    if (!sc.eat('{')) { RAD_ERR("%s: the header is not a JSON object", path.c_str());
                        close(); return RAD_E_FORMAT; }

    while (!sc.peek('}')) {
        std::string name;
        if (!sc.str(&name, base) || !sc.eat(':')) {
            RAD_ERR("%s: %s", path.c_str(), sc.err.empty() ? "malformed header" : sc.err.c_str());
            close();
            return RAD_E_FORMAT;
        }
        if (name == "__metadata__") {
            const char* s = sc.p;
            if (!sc.skip(base)) { RAD_ERR("%s: %s", path.c_str(), sc.err.c_str());
                                  close(); return RAD_E_FORMAT; }
            metadata_.assign(s, sc.p - s);
            if (!sc.eat(',')) break;
            continue;
        }

        if (!sc.eat('{')) { RAD_ERR("%s: '%s' is not an object", path.c_str(), name.c_str());
                            close(); return RAD_E_FORMAT; }

        StTensor t;
        t.name = name;
        int64_t off_begin = -1, off_end = -1;
        bool has_dtype = false, has_shape = false, has_offsets = false;

        while (!sc.peek('}')) {
            std::string key;
            if (!sc.str(&key, base) || !sc.eat(':')) {
                RAD_ERR("%s: malformed entry for '%s'", path.c_str(), name.c_str());
                close();
                return RAD_E_FORMAT;
            }
            if (key == "dtype") {
                if (!sc.str(&t.dtype_str, base)) { RAD_ERR("%s: %s", path.c_str(), sc.err.c_str());
                                                   close(); return RAD_E_FORMAT; }
                t.dtype = st_dtype(t.dtype_str);
                has_dtype = true;
            } else if (key == "shape") {
                if (!sc.eat('[')) { RAD_ERR("%s: '%s'.shape is not an array", path.c_str(),
                                            name.c_str()); close(); return RAD_E_FORMAT; }
                while (!sc.peek(']')) {
                    int64_t d;
                    if (!sc.i64(&d, base)) { RAD_ERR("%s: %s", path.c_str(), sc.err.c_str());
                                             close(); return RAD_E_FORMAT; }
                    t.shape.push_back(d);
                    if (!sc.eat(',')) break;
                }
                if (!sc.eat(']')) { RAD_ERR("%s: '%s'.shape is unterminated", path.c_str(),
                                            name.c_str()); close(); return RAD_E_FORMAT; }
                has_shape = true;
            } else if (key == "data_offsets") {
                if (!sc.eat('[') || !sc.i64(&off_begin, base) || !sc.eat(',') ||
                    !sc.i64(&off_end, base) || !sc.eat(']')) {
                    RAD_ERR("%s: '%s'.data_offsets is not [begin, end]", path.c_str(),
                            name.c_str());
                    close();
                    return RAD_E_FORMAT;
                }
                has_offsets = true;
            } else if (!sc.skip(base)) {
                RAD_ERR("%s: %s", path.c_str(), sc.err.c_str());
                close();
                return RAD_E_FORMAT;
            }
            if (!sc.eat(',')) break;
        }
        if (!sc.eat('}')) { RAD_ERR("%s: entry for '%s' is unterminated", path.c_str(),
                                    name.c_str()); close(); return RAD_E_FORMAT; }

        if (!has_dtype || t.dtype_str.empty() || !has_shape || !has_offsets) {
            RAD_ERR("%s: entry for '%s' is missing required dtype, shape, or data_offsets",
                    path.c_str(), name.c_str());
            close();
            return RAD_E_FORMAT;
        }

        if (off_begin < 0 || off_end < off_begin || (uint64_t)off_end > data_bytes) {
            RAD_ERR("%s: '%s' spans [%lld, %lld) of a %llu-byte data section -- truncated",
                    path.c_str(), name.c_str(), (long long)off_begin, (long long)off_end,
                    (unsigned long long)data_bytes);
            close();
            return RAD_E_FORMAT;
        }
        t.offset = (uint64_t)off_begin;
        t.bytes  = (uint64_t)(off_end - off_begin);
        t.data   = data_base + t.offset;

        /* The shape must match the span: readers walk numel() elements from `data`, not
         * data_offsets, so an oversized shape reads the next tensor or past the mapping. Extents
         * are untrusted, so bound each multiply against wrap. An empty shape is a scalar. Unknown
         * dtypes are not sized here; consumers refuse them by name. */
        int64_t elems = 1;
        bool    shape_ok = true;
        for (int64_t d : t.shape) if (d < 0) shape_ok = false; else if (d == 0) elems = 0;
        for (int64_t d : t.shape) {
            if (!shape_ok || elems == 0) break;
            if (elems > INT64_MAX / d) { shape_ok = false; break; }
            elems *= d;
        }
        const int64_t want = shape_ok && t.dtype != RAD_DT_INVALID
                                 ? (elems > INT64_MAX / 64 ? -1 : rad_dtype_bytes(t.dtype, elems))
                                 : 0;
        if (!shape_ok || want < 0 ||
            (t.dtype != RAD_DT_INVALID && (uint64_t)want != t.bytes)) {
            std::string sh;
            for (size_t k = 0; k < t.shape.size(); ++k)
                sh += (k ? ", " : "") + std::to_string(t.shape[k]);
            RAD_ERR("%s: '%s' is %s [%s], which is not the %llu bytes its data_offsets span. The "
                    "header disagrees with its own data; the file is damaged or was written by a "
                    "tool that does not follow the format -- fetch or export it again.",
                    path.c_str(), name.c_str(), t.dtype_str.c_str(), sh.c_str(),
                    (unsigned long long)t.bytes);
            close();
            return RAD_E_FORMAT;
        }

        /* A JSON object's keys are unique; a header naming one tensor twice has two answers to
         * find() and is refused rather than resolved to the first. */
        if (!index_.emplace(t.name, tensors_.size()).second) {
            RAD_ERR("%s: the header names '%s' twice", path.c_str(), name.c_str());
            close();
            return RAD_E_FORMAT;
        }
        tensors_.push_back(std::move(t));

        if (!sc.eat(',')) break;
    }
    if (!sc.eat('}')) {
        RAD_ERR("%s: the header object is unterminated", path.c_str());
        close();
        return RAD_E_FORMAT;
    }

    RAD_DEBUG("%s: %zu tensor(s), %s of data", path.c_str(), tensors_.size(),
              humanb((int64_t)data_bytes).c_str());
    return RAD_OK;
}

const StTensor* SafeTensorsFile::find(const std::string& name) const {
    auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

int st_load_index(const std::string& path, std::unordered_map<std::string, std::string>* out) {
    if (!out) return RAD_E_INVAL;
    out->clear();

    const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        if (errno == ENOENT) return RAD_E_NOTFOUND;
        RAD_ERR("%s: %s", path.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        RAD_ERR("%s: not a regular file", path.c_str());
        return RAD_E_IO;
    }
    if (st.st_size < 0 || (uint64_t)st.st_size > kMaxContainerFile) {
        ::close(fd);
        RAD_ERR("%s: index exceeds %zu MiB limit", path.c_str(), (size_t)(kMaxContainerFile >> 20));
        return RAD_E_FORMAT;
    }
    std::string buf;
    buf.reserve((size_t)st.st_size);
    char chunk[65536];
    for (;;) {
        const ssize_t n = ::read(fd, chunk, sizeof chunk);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            RAD_ERR("%s: read error", path.c_str());
            return RAD_E_IO;
        }
        if (n == 0) break;
        if ((size_t)n > kMaxContainerFile - buf.size()) {
            ::close(fd);
            RAD_ERR("%s: index exceeds %zu MiB limit", path.c_str(), (size_t)(kMaxContainerFile >> 20));
            return RAD_E_FORMAT;
        }
        buf.append(chunk, (size_t)n);
    }
    ::close(fd);

    /* One key matters: "weight_map" (a top-level object of string->string entries). */
    bool over = false, deep = false;
    const Json j = Json::parse_container(buf, &over, &deep);
    if (over || deep || j.is_discarded()) {
        RAD_ERR("%s: %s", path.c_str(),
                (over || deep) ? Json::bound_why(over, deep) : "malformed index JSON");
        return RAD_E_FORMAT;
    }
    if (!j.is_object()) {
        RAD_ERR("%s: index root is not an object", path.c_str());
        return RAD_E_FORMAT;
    }
    const auto wm = j.find("weight_map");
    if (wm == j.end()) {
        RAD_ERR("%s: no \"weight_map\" object", path.c_str());
        return RAD_E_FORMAT;
    }
    if (!wm->is_object()) {
        RAD_ERR("%s: weight_map is not an object", path.c_str());
        return RAD_E_FORMAT;
    }
    for (const auto& [k, v] : wm->items()) {
        if (!v.is_string()) {
            RAD_ERR("%s: weight_map entry '%s' is not a string", path.c_str(), k.c_str());
            return RAD_E_FORMAT;
        }
        out->emplace(k, v.get_ref<const std::string&>());
    }
    RAD_DEBUG("%s: %zu tensor(s) across the shards", path.c_str(), out->size());
    return RAD_OK;
}

}  /* namespace rad */
