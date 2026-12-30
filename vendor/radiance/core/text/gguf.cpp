#include "text/gguf.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rad {

/* ------------------------------------------------------------------ dtype geometry */
/* Produced by running ggml_blck_size() and ggml_type_size() over the whole enum at llama.cpp
 * 06938ac12, so these are the values the producer used, not the documented ones; rows 42 and 43
 * from ggml.c at 1f48d0c2d, upstream's numbering since (Q2_0 is Prism's Ternary Bonsai). */
static const GgufDtype k_dtypes[] = {
    {   1,   4, "f32"     }, /*  0 */
    {   1,   2, "f16"     }, /*  1 */
    {  32,  18, "q4_0"    }, /*  2 */
    {  32,  20, "q4_1"    }, /*  3 */
    {   0,   0, nullptr   }, /*  4 removed */
    {   0,   0, nullptr   }, /*  5 removed */
    {  32,  22, "q5_0"    }, /*  6 */
    {  32,  24, "q5_1"    }, /*  7 */
    {  32,  34, "q8_0"    }, /*  8 */
    {  32,  36, "q8_1"    }, /*  9 */
    { 256,  84, "q2_K"    }, /* 10 */
    { 256, 110, "q3_K"    }, /* 11 */
    { 256, 144, "q4_K"    }, /* 12 */
    { 256, 176, "q5_K"    }, /* 13 */
    { 256, 210, "q6_K"    }, /* 14 */
    { 256, 292, "q8_K"    }, /* 15 */
    { 256,  66, "iq2_xxs" }, /* 16 */
    { 256,  74, "iq2_xs"  }, /* 17 */
    { 256,  98, "iq3_xxs" }, /* 18 */
    { 256,  50, "iq1_s"   }, /* 19 */
    {  32,  18, "iq4_nl"  }, /* 20 */
    { 256, 110, "iq3_s"   }, /* 21 */
    { 256,  82, "iq2_s"   }, /* 22 */
    { 256, 136, "iq4_xs"  }, /* 23 */
    {   1,   1, "i8"      }, /* 24 */
    {   1,   2, "i16"     }, /* 25 */
    {   1,   4, "i32"     }, /* 26 */
    {   1,   8, "i64"     }, /* 27 */
    {   1,   8, "f64"     }, /* 28 */
    { 256,  56, "iq1_m"   }, /* 29 */
    {   1,   2, "bf16"    }, /* 30 */
    {   0,   0, nullptr   }, /* 31 removed */
    {   0,   0, nullptr   }, /* 32 removed */
    {   0,   0, nullptr   }, /* 33 removed */
    { 256,  54, "tq1_0"   }, /* 34 */
    { 256,  66, "tq2_0"   }, /* 35 */
    {   0,   0, nullptr   }, /* 36 removed */
    {   0,   0, nullptr   }, /* 37 removed */
    {   0,   0, nullptr   }, /* 38 removed */
    {  32,  17, "mxfp4"   }, /* 39 */
    {  64,  36, "nvfp4"   }, /* 40 */
    { 128,  18, "q1_0"    }, /* 41 */
    {  64,  18, "q2_0"    }, /* 42 */
    {   1,   1, "f8_e4m3" }, /* 43 */
};
static const size_t k_n_dtypes = sizeof(k_dtypes) / sizeof(k_dtypes[0]);

/* Ids 42..44 as the 06938ac12 checkout numbered them: three types local to it, which upstream's
 * 42 (Q2_0) and 43 (F8_E4M3) later took over. Files it wrote stay readable: a file's numbering is
 * picked by the sizes its tensors take (pick_numbering), and a tensor of a file read the old way
 * carries kLocalTypes + its id, which nothing else uses, so no consumer takes a rad4_q8 tensor for
 * a Q2_0 one. */
constexpr uint32_t kLocalTypes = 0x10000u, kContestedLo = 42, kContestedHi = 44;
static const GgufDtype k_local_dtypes[] = {
    {  32,  34, "rad4_q8" }, /* 42 */
    {  32,  20, "rad4_q4" }, /* 43 */
    { 256, 144, "rad4_q4k"}, /* 44 */
};

const GgufDtype* gguf_dtype(uint32_t t) {
    if (t >= kLocalTypes + kContestedLo && t <= kLocalTypes + kContestedHi)
        return &k_local_dtypes[t - kLocalTypes - kContestedLo];
    if (t >= k_n_dtypes || k_dtypes[t].blck == 0) return nullptr;
    return &k_dtypes[t];
}

uint32_t gguf_to_rad_dtype(uint32_t t) {
    /* Block-quantised types are deliberately absent: a q4_K block reinterpreted as RAD_I4 would
     * load and compute, and be wrong. */
    switch (t) {
        case 0:  return RAD_F32;
        case 1:  return RAD_F16;
        case 24: return RAD_I8;
        case 25: return RAD_I16;
        case 26: return RAD_I32;
        case 27: return RAD_I64;
        case 30: return RAD_BF16;
        default: return RAD_DT_INVALID;
    }
}

/* ------------------------------------------------------------------ cursor */
/* A bounds-checked forward cursor over the mmap. Reads return false at the end of the file
 * instead of faulting, so a truncated GGUF gets an error message, not a SIGSEGV. */
namespace {
struct Cursor {
    const uint8_t* p = nullptr;
    uint64_t off = 0, end = 0;

    bool raw(void* dst, size_t n) {
        if (n > end - off) return false;
        std::memcpy(dst, p + off, n);
        off += n;
        return true;
    }
    template <class T> bool pod(T* v) { return raw(v, sizeof(T)); }

    bool str(std::string* out) {
        uint64_t n = 0;
        if (!pod(&n)) return false;
        if (n > end - off) return false;
        out->assign(reinterpret_cast<const char*>(p + off), (size_t)n);
        off += n;
        return true;
    }
};

size_t gguf_scalar_bytes(uint32_t t) {
    switch (t) {
        case GGUF_U8: case GGUF_I8: case GGUF_BOOL: return 1;
        case GGUF_U16: case GGUF_I16:               return 2;
        case GGUF_U32: case GGUF_I32: case GGUF_F32: return 4;
        case GGUF_U64: case GGUF_I64: case GGUF_F64: return 8;
        default: return 0;   /* STR and ARR are not fixed-width */
    }
}

/* Smallest encodings of a KV (key length, type, one value byte) and a tensor record (name length,
 * dimension count, type, offset). The header's counts are checked against them. */
constexpr uint64_t kMinKvBytes     = sizeof(uint64_t) + sizeof(uint32_t) + 1;
constexpr uint64_t kMinTensorBytes = sizeof(uint64_t) + 2 * sizeof(uint32_t) + sizeof(uint64_t);

/* Caps a reservation sized by a count from the file. Past the cap the table grows as entries are
 * read, so memory follows the file's content, not its claims. */
size_t reserve_hint(uint64_t n) { return (size_t)std::min<uint64_t>(n, 1u << 16); }

/* Widen one fixed-width scalar into the KV's integer or float lane. */
bool read_scalar(Cursor& c, uint32_t t, GgufKV& kv) {
    switch (t) {
        case GGUF_U8:   { uint8_t  v; if (!c.pod(&v)) return false; kv.i.push_back(v); return true; }
        case GGUF_I8:   { int8_t   v; if (!c.pod(&v)) return false; kv.i.push_back(v); return true; }
        case GGUF_BOOL: { int8_t   v; if (!c.pod(&v)) return false; kv.i.push_back(v ? 1 : 0); return true; }
        case GGUF_U16:  { uint16_t v; if (!c.pod(&v)) return false; kv.i.push_back(v); return true; }
        case GGUF_I16:  { int16_t  v; if (!c.pod(&v)) return false; kv.i.push_back(v); return true; }
        case GGUF_U32:  { uint32_t v; if (!c.pod(&v)) return false; kv.i.push_back(v); return true; }
        case GGUF_I32:  { int32_t  v; if (!c.pod(&v)) return false; kv.i.push_back(v); return true; }
        case GGUF_U64:  { uint64_t v; if (!c.pod(&v)) return false; kv.i.push_back((int64_t)v); return true; }
        case GGUF_I64:  { int64_t  v; if (!c.pod(&v)) return false; kv.i.push_back(v); return true; }
        case GGUF_F32:  { float    v; if (!c.pod(&v)) return false; kv.f.push_back(v); return true; }
        case GGUF_F64:  { double   v; if (!c.pod(&v)) return false; kv.f.push_back(v); return true; }
        case GGUF_STR:  { std::string s; if (!c.str(&s)) return false; kv.s.push_back(std::move(s)); return true; }
        default: return false;
    }
}

/* A tensor's size as blocks of `dt`: Fit::Rows when its row is not whole blocks, Fit::Wraps when
 * the product of its four file-supplied dimensions or its byte size wraps (either can wrap to a
 * small value that passes the bounds check) or the element count leaves int64, the type consumers
 * of `ne` compute it in. */
enum class Fit { Ok, Rows, Wraps };
Fit tensor_bytes(const GgufTensor& ti, const GgufDtype& dt, uint64_t* bytes) {
    if (ti.ne[0] % dt.blck != 0) return Fit::Rows;
    uint64_t nelem = 1;
    bool     wraps = false;
    for (int d = 0; d < 4; ++d)
        wraps |= __builtin_mul_overflow(nelem, (uint64_t)ti.ne[d], &nelem);
    wraps |= nelem > (uint64_t)INT64_MAX;
    wraps |= __builtin_mul_overflow(nelem / (uint64_t)dt.blck, (uint64_t)dt.block_bytes, bytes);
    return wraps ? Fit::Wraps : Fit::Ok;
}

bool contested(uint32_t t) { return t >= kContestedLo && t <= kContestedHi; }

/* Which numbering a file's ids 42..44 are in: upstream ggml's (42 Q2_0, 43 F8_E4M3, no 44) or the
 * 06938ac12 checkout's (rad4_q8, rad4_q4, rad4_q4k). Each tensor's extent tells: its bytes run to
 * the next tensor's offset (the end of the data after the last), less padding shorter than the
 * alignment, and the two readings size a tensor far apart -- Q2_0 is 18 bytes a 64 values where
 * rad4_q8 is 34 a 32, F8_E4M3 a byte a value where rad4_q4 is 20 a 32. A file is read one way: the
 * numbering every such tensor fits, which then sizes them (and, the old way, renumbers them to
 * kLocalTypes + id). A file both fit, which only tensors too small to tell apart can make, or
 * neither, is refused, not guessed. */
bool pick_numbering(std::vector<GgufTensor>& ts, uint64_t data_bytes, uint64_t alignment,
                    const std::string& path) {
    std::vector<uint64_t> offs;
    bool any = false;
    for (const GgufTensor& t : ts) {
        offs.push_back(t.offset);
        any |= contested(t.ggml_type);
    }
    if (!any) return true;
    std::sort(offs.begin(), offs.end());
    auto fits = [&](const GgufTensor& t, const GgufDtype* dt, uint64_t* bytes) {
        const auto next = std::upper_bound(offs.begin(), offs.end(), t.offset);
        const uint64_t end = next == offs.end() ? data_bytes : *next;
        const uint64_t span = end > t.offset ? end - t.offset : 0;
        return dt && tensor_bytes(t, *dt, bytes) == Fit::Ok && *bytes <= span &&
               span - *bytes < alignment;
    };
    const GgufTensor *only_up = nullptr, *only_local = nullptr, *neither = nullptr, *both = nullptr;
    for (const GgufTensor& t : ts) {
        if (!contested(t.ggml_type)) continue;
        uint64_t b = 0;
        const bool up = fits(t, gguf_dtype(t.ggml_type), &b);   /* null for 44 */
        const bool old = fits(t, &k_local_dtypes[t.ggml_type - kContestedLo], &b);
        const GgufTensor** slot = up ? (old ? &both : &only_up) : (old ? &only_local : &neither);
        if (!*slot) *slot = &t;
    }
    const bool upstream = !neither && !only_local && only_up;
    const bool local = !neither && !only_up && only_local;
    if (!upstream && !local) {
        if (neither) {
            const GgufDtype& lo = k_local_dtypes[neither->ggml_type - kContestedLo];
            const GgufDtype* u = gguf_dtype(neither->ggml_type);
            RAD_ERR("gguf: %s: tensor '%s' of type %u (%lld x %lld) fits neither upstream ggml's "
                    "%s nor the 06938ac12 checkout's %s in the bytes before the next tensor",
                    path.c_str(), neither->name.c_str(), neither->ggml_type,
                    (long long)neither->ne[1], (long long)neither->ne[0], u ? u->name : "(none)",
                    lo.name);
        } else if (only_up && only_local) {
            RAD_ERR("gguf: %s: tensor '%s' fits only upstream ggml's numbering of types 42-44 and "
                    "'%s' only the 06938ac12 checkout's; a file uses one", path.c_str(),
                    only_up->name.c_str(), only_local->name.c_str());
        } else {
            RAD_ERR("gguf: %s: its tensors of types 42-44 ('%s' first) fit both upstream ggml's "
                    "numbering (42 q2_0, 43 f8_e4m3) and the 06938ac12 checkout's (42 rad4_q8, "
                    "43 rad4_q4, 44 rad4_q4k); refusing to guess which", path.c_str(),
                    both->name.c_str());
        }
        return false;
    }
    for (GgufTensor& t : ts) {
        if (!contested(t.ggml_type)) continue;
        if (local) t.ggml_type += kLocalTypes;
        tensor_bytes(t, *gguf_dtype(t.ggml_type), &t.bytes);
    }
    if (upstream)
        RAD_INFO("gguf: %s: types 42-44 read in upstream ggml's numbering (42 q2_0, 43 f8_e4m3)",
                 path.c_str());
    else
        RAD_INFO("gguf: %s: types 42-44 read as the 06938ac12 checkout's rad4_q8, rad4_q4 and "
                 "rad4_q4k, whose sizes its tensors take", path.c_str());
    return true;
}
}  /* namespace */

/* ------------------------------------------------------------------ open */
GgufFile::~GgufFile() { close(); }

void GgufFile::close() {
    if (base_) {
        if (owned_.empty()) ::munmap(const_cast<uint8_t*>(base_), (size_t)file_bytes_);
        base_ = nullptr;
    }
    owned_.clear();
    owned_.shrink_to_fit();
    kv_.clear();
    read_.clear();
    tensors_.clear();
    kv_index_.clear();
    tensor_index_.clear();
    file_bytes_ = 0;
    data_off_ = 0;
    version_ = 0;
    alignment_ = 32;
    path_.clear();
}

int GgufFile::open(const char* path) {
    close();
    path_ = path ? path : "";

    int fd = ::open(path_.c_str(), O_RDONLY);
    if (fd < 0) {
        RAD_ERR("gguf: open %s: %s", path_.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        const int err = errno;
        ::close(fd);
        RAD_ERR("gguf: stat %s: %s", path_.c_str(), std::strerror(err));
        return RAD_E_IO;
    }
    if (st.st_size <= 0) {
        ::close(fd);
        RAD_ERR("gguf: %s is empty", path_.c_str());
        return RAD_E_IO;
    }
    void* m = ::mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);          /* the mapping keeps its own reference; the fd is not needed */
    if (m == MAP_FAILED) {
        RAD_ERR("gguf: mmap %s (%lld bytes): %s", path_.c_str(),
                (long long)st.st_size, std::strerror(errno));
        return RAD_E_IO;
    }
    base_ = static_cast<const uint8_t*>(m);
    file_bytes_ = (uint64_t)st.st_size;
    return parse();
}

int GgufFile::open_memory(std::vector<uint8_t> bytes, const std::string& label,
                          bool require_tensor_alignment) {
    close();
    path_ = label;
    if (bytes.empty()) {
        RAD_ERR("gguf: %s is empty", path_.c_str());
        return RAD_E_IO;
    }
    owned_ = std::move(bytes);
    base_ = owned_.data();
    file_bytes_ = owned_.size();
    return parse(require_tensor_alignment);
}

int GgufFile::parse(bool require_tensor_alignment) {
    /* Every refusal releases the bytes. */
    auto fail = [this] {
        close();
        return RAD_E_FORMAT;
    };

    Cursor c{ base_, 0, file_bytes_ };

    char magic[4] = { 0, 0, 0, 0 };
    uint64_t n_tensors = 0, n_kv = 0;
    if (!c.raw(magic, 4) || !c.pod(&version_) || !c.pod(&n_tensors) || !c.pod(&n_kv)) {
        RAD_ERR("gguf: %s is too short to hold a header", path_.c_str());
        return fail();
    }
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        RAD_ERR("gguf: %s is not a GGUF file (magic %02x%02x%02x%02x)", path_.c_str(),
                (unsigned)(uint8_t)magic[0], (unsigned)(uint8_t)magic[1],
                (unsigned)(uint8_t)magic[2], (unsigned)(uint8_t)magic[3]);
        return fail();
    }
    /* v1 used 32-bit counts and is no longer produced. v2 and v3 differ only in the signedness
     * of a tensor dimension, which is read as int64 either way. */
    if (version_ < 2 || version_ > 3) {
        RAD_ERR("gguf: %s is version %u; this reader handles 2 and 3", path_.c_str(), version_);
        return fail();
    }
    /* Both counts bound loops that fill heap tables, so refuse them unless the rest of the file
     * can hold every entry at its smallest encoding. */
    const uint64_t rest = c.end - c.off;
    if (n_kv > rest / kMinKvBytes || n_tensors > rest / kMinTensorBytes) {
        RAD_ERR("gguf: %s declares %llu KVs and %llu tensors in %llu bytes", path_.c_str(),
                (unsigned long long)n_kv, (unsigned long long)n_tensors,
                (unsigned long long)file_bytes_);
        return fail();
    }

    kv_.reserve(reserve_hint(n_kv));
    for (uint64_t k = 0; k < n_kv; ++k) {
        GgufKV e;
        uint32_t t = 0;
        if (!c.str(&e.key) || !c.pod(&t)) {
            RAD_ERR("gguf: %s: truncated in KV %llu", path_.c_str(), (unsigned long long)k);
            return fail();
        }
        uint64_t n = 1;
        if (t == GGUF_ARR) {
            e.is_array = true;
            if (!c.pod(&t) || !c.pod(&n)) {
                RAD_ERR("gguf: %s: truncated array header for '%s'", path_.c_str(), e.key.c_str());
                return fail();
            }
            if (t == GGUF_ARR) {
                RAD_ERR("gguf: %s: '%s' is an array of arrays, which GGUF does not define",
                        path_.c_str(), e.key.c_str());
                return fail();
            }
            /* Each element takes at least its width (a string, its length prefix), so a bogus
             * count is refused against the remaining bytes before anything is reserved for it.
             * An undefined element type is refused here for the same reason. */
            const size_t w = t == GGUF_STR ? sizeof(uint64_t) : gguf_scalar_bytes(t);
            if (!w) {
                RAD_ERR("gguf: %s: '%s' is an array of type %u, which GGUF does not define",
                        path_.c_str(), e.key.c_str(), t);
                return fail();
            }
            if (n > (c.end - c.off) / w) {
                RAD_ERR("gguf: %s: '%s' claims %llu elements, past the end of the file",
                        path_.c_str(), e.key.c_str(), (unsigned long long)n);
                return fail();
            }
        }
        e.type = t;
        if (t == GGUF_STR) e.s.reserve(reserve_hint(n));
        else if (t == GGUF_F32 || t == GGUF_F64) e.f.reserve(reserve_hint(n));
        else e.i.reserve(reserve_hint(n));

        for (uint64_t j = 0; j < n; ++j) {
            if (!read_scalar(c, t, e)) {
                RAD_ERR("gguf: %s: truncated value %llu of '%s' (type %u)", path_.c_str(),
                        (unsigned long long)j, e.key.c_str(), t);
                return fail();
            }
        }
        /* The first of duplicate keys wins, as in other readers. GGUF does not forbid
         * duplicates and a rewriter can leave one behind. */
        if (!kv_index_.count(e.key)) kv_index_[e.key] = kv_.size();
        kv_.push_back(std::move(e));
    }
    read_ = std::vector<std::atomic<bool>>(kv_.size());

    /* general.alignment moves the data section, so it is read before the directory's offsets.
     * The format's default is 32. A value that is not one integer power of two is refused, as
     * ggml's reader refuses it: no writer places the data section by it, and falling back to
     * the default would read every tensor from the wrong bytes. */
    if (const GgufKV* a = find("general.alignment")) {
        const int64_t al = !a->is_array && a->type != GGUF_BOOL && a->i.size() == 1 ? a->i[0] : 0;
        if (al <= 0 || (al & (al - 1)) != 0) {
            RAD_ERR("gguf: %s: general.alignment is not a power of two", path_.c_str());
            return fail();
        }
        alignment_ = (uint64_t)al;
    }

    tensors_.reserve(reserve_hint(n_tensors));
    for (uint64_t t = 0; t < n_tensors; ++t) {
        GgufTensor ti;
        if (!c.str(&ti.name) || !c.pod(&ti.n_dims)) {
            RAD_ERR("gguf: %s: truncated in tensor %llu", path_.c_str(), (unsigned long long)t);
            return fail();
        }
        if (ti.n_dims > 4) {
            RAD_ERR("gguf: %s: tensor '%s' has %u dimensions; GGUF allows 4",
                    path_.c_str(), ti.name.c_str(), ti.n_dims);
            return fail();
        }
        for (uint32_t d = 0; d < ti.n_dims; ++d) {
            if (!c.pod(&ti.ne[d]) || ti.ne[d] < 0) {
                RAD_ERR("gguf: %s: tensor '%s' has a bad dimension %u", path_.c_str(),
                        ti.name.c_str(), d);
                return fail();
            }
        }
        if (!c.pod(&ti.ggml_type) || !c.pod(&ti.offset)) {
            RAD_ERR("gguf: %s: truncated type/offset for '%s'", path_.c_str(), ti.name.c_str());
            return fail();
        }
        /* Ids 42..44 are sized once the whole directory is read (pick_numbering). */
        const GgufDtype* dt = contested(ti.ggml_type) ? nullptr : gguf_dtype(ti.ggml_type);
        if (!dt && !contested(ti.ggml_type)) {
            RAD_ERR("gguf: %s: tensor '%s' has dtype %u, which this build does not know",
                    path_.c_str(), ti.name.c_str(), ti.ggml_type);
            return fail();
        }
        const Fit fit = dt ? tensor_bytes(ti, *dt, &ti.bytes) : Fit::Ok;
        if (fit == Fit::Rows) {
            RAD_ERR("gguf: %s: tensor '%s' row is %lld elements, not a multiple of the %s block "
                    "of %d", path_.c_str(), ti.name.c_str(), (long long)ti.ne[0], dt->name,
                    dt->blck);
            return fail();
        }
        if (fit == Fit::Wraps) {
            RAD_ERR("gguf: %s: tensor '%s' has dimensions %lld x %lld x %lld x %lld, whose size "
                    "does not fit in 64 bits", path_.c_str(), ti.name.c_str(),
                    (long long)ti.ne[0], (long long)ti.ne[1], (long long)ti.ne[2],
                    (long long)ti.ne[3]);
            return fail();
        }
        /* A second entry under one name could never be looked up. */
        if (tensor_index_.count(ti.name)) {
            RAD_ERR("gguf: %s: tensor '%s' is listed twice", path_.c_str(), ti.name.c_str());
            return fail();
        }
        tensor_index_[ti.name] = tensors_.size();
        tensors_.push_back(std::move(ti));
    }

    data_off_ = align_up((int64_t)c.off, (int64_t)alignment_);
    /* A split GGUF's first shard may carry the metadata alone (llama.cpp's gguf-split); its padded
     * data section then starts past the end of the file and holds nothing, which is not damage. */
    if (data_off_ > file_bytes_ && tensors_.empty()) data_off_ = file_bytes_;
    if (data_off_ > file_bytes_) {
        RAD_ERR("gguf: %s: data section starts at %llu, past the end of a %llu-byte file",
                path_.c_str(), (unsigned long long)data_off_, (unsigned long long)file_bytes_);
        return fail();
    }
    if (!pick_numbering(tensors_, file_bytes_ - data_off_, alignment_, path_)) return fail();
    /* Every tensor must lie inside the file, so tensor_data() can hand out raw pointers, and
     * start on the file's alignment, as ggml's reader requires, so those pointers are aligned
     * for the vector loads of whatever reads them. */
    for (const GgufTensor& ti : tensors_) {
        if (require_tensor_alignment && ti.offset % alignment_ != 0) {
            RAD_ERR("gguf: %s: tensor '%s' starts at +%llu, off the file's %llu-byte alignment",
                    path_.c_str(), ti.name.c_str(), (unsigned long long)ti.offset,
                    (unsigned long long)alignment_);
            return fail();
        }
        if (ti.offset > file_bytes_ - data_off_ ||
            ti.bytes  > file_bytes_ - data_off_ - ti.offset) {
            RAD_ERR("gguf: %s: tensor '%s' (%llu bytes at +%llu) leaves the file",
                    path_.c_str(), ti.name.c_str(),
                    (unsigned long long)ti.bytes, (unsigned long long)ti.offset);
            return fail();
        }
    }

    RAD_DEBUG("gguf: %s v%u, %zu KVs, %zu tensors, data at +%llu, align %llu",
              path_.c_str(), version_, kv_.size(), tensors_.size(),
              (unsigned long long)data_off_, (unsigned long long)alignment_);
    return RAD_OK;
}

/* ------------------------------------------------------------------ lookup */
const GgufKV* GgufFile::find(std::string_view key) const {
    auto it = kv_index_.find(key);
    if (it == kv_index_.end()) return nullptr;
    if (it->second < read_.size()) read_[it->second].store(true, std::memory_order_relaxed);
    return &kv_[it->second];
}

std::string GgufFile::unread_summary(const std::set<std::string>& also, size_t* n) const {
    std::vector<std::pair<std::string, std::string>> groups;   /* prefix, names */
    size_t count = 0;
    for (size_t i = 0; i < kv_.size(); ++i) {
        const std::string& k = kv_[i].key;
        const auto it = kv_index_.find(k);
        if (it != kv_index_.end() && it->second != i) continue;
        if ((i < read_.size() && read_[i].load(std::memory_order_relaxed)) || also.count(k))
            continue;
        ++count;
        const size_t dot = k.rfind('.');
        const std::string prefix = dot == std::string::npos ? std::string() : k.substr(0, dot);
        const std::string name = dot == std::string::npos ? k : k.substr(dot + 1);
        auto g = std::find_if(groups.begin(), groups.end(),
                              [&](const auto& e) { return e.first == prefix; });
        if (g == groups.end()) groups.push_back({ prefix, name });
        else g->second += ", " + name;
    }
    std::string s;
    for (const auto& [prefix, names] : groups)
        s += (s.empty() ? "" : "; ") + (prefix.empty() ? names : prefix + ": " + names);
    if (n) *n = count;
    return s;
}

const GgufTensor* GgufFile::tensor(std::string_view name) const {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

bool GgufFile::get_i64(std::string_view key, int64_t* out) const {
    const GgufKV* e = find(key);
    if (!e || e->i.empty()) return false;
    *out = e->i[0];
    return true;
}

bool GgufFile::get_f64(std::string_view key, double* out) const {
    const GgufKV* e = find(key);
    if (!e || e->f.empty()) return false;
    *out = e->f[0];
    return true;
}

bool GgufFile::get_str(std::string_view key, std::string* out) const {
    const GgufKV* e = find(key);
    if (!e || e->s.empty()) return false;
    *out = e->s[0];
    return true;
}

bool GgufFile::get_strs(std::string_view key, std::vector<std::string>* out) const {
    const GgufKV* e = find(key);
    if (!e || e->type != GGUF_STR) return false;
    *out = e->s;
    return true;
}

static bool is_int_type(uint32_t t) {
    return t <= GGUF_I32 || t == GGUF_BOOL || t == GGUF_U64 || t == GGUF_I64;
}

bool GgufFile::get_i64s(std::string_view key, std::vector<int64_t>* out) const {
    const GgufKV* e = find(key);
    if (!e || !is_int_type(e->type)) return false;
    *out = e->i;
    return true;
}

bool GgufFile::get_f32s(std::string_view key, std::vector<float>* out) const {
    const GgufKV* e = find(key);
    if (!e || (e->type != GGUF_F32 && e->type != GGUF_F64)) return false;
    out->assign(e->f.begin(), e->f.end());
    return true;
}

const void* GgufFile::tensor_data(const GgufTensor& t) const {
    if (!base_) return nullptr;
    if (t.offset > file_bytes_ - data_off_ || t.bytes > file_bytes_ - data_off_ - t.offset)
        return nullptr;
    return base_ + data_off_ + t.offset;
}

}  /* namespace rad */
