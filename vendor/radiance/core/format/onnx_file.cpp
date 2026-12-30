#include "onnx_file.h"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace rad {

namespace {

/* ------------------------------------------------------------------ the wire format */
struct Pb {
    const uint8_t* p;
    const uint8_t* e;
    bool varint(uint64_t* v) {
        uint64_t r = 0;
        for (int s = 0; s < 64; s += 7) {
            if (p >= e) return false;
            const uint8_t b = *p++;
            r |= (uint64_t)(b & 0x7f) << s;
            if (!(b & 0x80)) { *v = r; return true; }
        }
        return false;
    }
    /* A field's key; false at the end, or with `bad` set on a malformed key. */
    bool key(uint32_t* field, uint32_t* wire, bool* bad) {
        if (p >= e) return false;
        uint64_t k = 0;
        if (!varint(&k) || (k >> 3) == 0 || (k >> 3) > 0x1fffffff) { *bad = true; return false; }
        *field = (uint32_t)(k >> 3);
        *wire = (uint32_t)(k & 7);
        return true;
    }
    /* A length-delimited field's bytes. */
    bool bytes(Pb* sub) {
        uint64_t n = 0;
        if (!varint(&n) || n > (uint64_t)(e - p)) return false;
        sub->p = p;
        sub->e = p + n;
        p += n;
        return true;
    }
    bool skip(uint32_t wire) {
        uint64_t v = 0;
        Pb s{};
        switch (wire) {
            case 0: return varint(&v);
            case 1: if (e - p < 8) return false; p += 8; return true;
            case 2: return bytes(&s);
            case 5: if (e - p < 4) return false; p += 4; return true;
            default: return false;
        }
    }
};

/* ONNX TensorProto.DataType to Radiance's, with the element size. */
bool onnx_dtype(uint64_t t, uint32_t* dt, uint32_t* size) {
    switch (t) {
        case 1:  *dt = RAD_F32;  *size = 4; return true;
        case 2:  *dt = RAD_U8;   *size = 1; return true;
        case 3:  *dt = RAD_I8;   *size = 1; return true;
        case 6:  *dt = RAD_I32;  *size = 4; return true;
        case 7:  *dt = RAD_I64;  *size = 8; return true;
        case 10: *dt = RAD_F16;  *size = 2; return true;
        case 16: *dt = RAD_BF16; *size = 2; return true;
        default: return false;
    }
}

struct RawTensor {
    std::string          name;
    uint64_t             type = 0;
    std::vector<int64_t> dims;
    Pb                   raw{nullptr, nullptr};     /* raw_data */
    std::vector<Pb>      float_chunks;              /* field 4: float_data (packed or unpacked) */
    std::vector<Pb>      i32_chunks;                /* field 5: int32_data (packed or unpacked) */
    std::vector<Pb>      i64_chunks;                /* field 7: int64_data (packed or unpacked) */
    bool                 external = false;
};

struct RawNode {
    std::string              name;
    std::vector<std::string> in;
};

bool parse_tensor(Pb t, RawTensor* o) {
    uint32_t f = 0, w = 0;
    bool bad = false;
    while (t.key(&f, &w, &bad)) {
        uint64_t v = 0;
        Pb s{};
        if (f == 1 && w == 0) {                       /* dims, one at a time */
            if (!t.varint(&v)) return false;
            o->dims.push_back((int64_t)v);
        } else if (f == 1 && w == 2) {                /* dims, packed */
            if (!t.bytes(&s)) return false;
            while (s.p < s.e) {
                if (!s.varint(&v)) return false;
                o->dims.push_back((int64_t)v);
            }
        } else if (f == 2 && w == 0) {
            if (!t.varint(&o->type)) return false;
        } else if (f == 8 && w == 2) {
            if (!t.bytes(&s)) return false;
            o->name.assign((const char*)s.p, (size_t)(s.e - s.p));
        } else if (f == 9 && w == 2) {
            if (!t.bytes(&o->raw)) return false;
        } else if (f == 4 && w == 2) {
            if (!t.bytes(&s) || ((s.e - s.p) % 4) != 0) return false;
            o->float_chunks.push_back(s);
        } else if (f == 4 && w == 5) {
            if (t.e - t.p < 4) return false;
            o->float_chunks.push_back(Pb{ t.p, t.p + 4 });
            t.p += 4;
        } else if (f == 5 && w == 2) {
            if (!t.bytes(&s)) return false;
            o->i32_chunks.push_back(s);
        } else if (f == 5 && w == 0) {
            const uint8_t* start = t.p;
            if (!t.varint(&v)) return false;
            o->i32_chunks.push_back(Pb{ start, t.p });
        } else if (f == 7 && w == 2) {
            if (!t.bytes(&s)) return false;
            o->i64_chunks.push_back(s);
        } else if (f == 7 && w == 0) {
            const uint8_t* start = t.p;
            if (!t.varint(&v)) return false;
            o->i64_chunks.push_back(Pb{ start, t.p });
        } else if (f == 14 && w == 0) {               /* data_location: 1 is EXTERNAL */
            if (!t.varint(&v)) return false;
            o->external = v == 1;
        } else if (f == 13 && w == 2) {               /* external_data entries */
            if (!t.skip(w)) return false;
            o->external = true;
        } else if (!t.skip(w)) {
            return false;
        }
    }
    return !bad;
}

bool parse_node(Pb n, RawNode* o) {
    uint32_t f = 0, w = 0;
    bool bad = false;
    while (n.key(&f, &w, &bad)) {
        Pb s{};
        if (w == 2 && (f == 1 || f == 3)) {
            if (!n.bytes(&s)) return false;
            std::string v((const char*)s.p, (size_t)(s.e - s.p));
            if (f == 1) o->in.push_back(std::move(v));
            else o->name = std::move(v);
        } else if (!n.skip(w)) {
            return false;
        }
    }
    return !bad;
}

/* "/head/conv1/Conv" -> "head.conv1". Empty when the node has no path. */
std::string node_path(const RawNode& n) {
    const size_t first = n.name.find_first_not_of('/');
    if (first == std::string::npos) return std::string();
    std::string s = n.name.substr(first);
    const size_t cut = s.rfind('/');
    if (cut == std::string::npos) return std::string();
    s.resize(cut);
    for (char& c : s)
        if (c == '/') c = '.';
    return s;
}

}  /* namespace */

OnnxFile::~OnnxFile() { close(); }

void OnnxFile::close() {
    if (map_) ::munmap(map_, (size_t)bytes_);
    if (fd_ >= 0) ::close(fd_);
    map_ = nullptr;
    base_ = nullptr;
    bytes_ = 0;
    fd_ = -1;
    tensors_.clear();
    owned_.clear();
}

int OnnxFile::open(const std::string& path, std::string* why) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) {
        *why = std::strerror(errno);
        return RAD_E_IO;
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0) {
        *why = std::strerror(errno);
        close();
        return RAD_E_IO;
    }
    if (!S_ISREG(st.st_mode)) {
        *why = "not a regular file";
        close();
        return RAD_E_FORMAT;
    }
    bytes_ = (uint64_t)st.st_size;
    void* m = bytes_ ? ::mmap(nullptr, (size_t)bytes_, PROT_READ, MAP_PRIVATE, fd_, 0) : MAP_FAILED;
    if (m == MAP_FAILED) {
        *why = bytes_ ? std::string("mmap: ") + std::strerror(errno) : std::string("empty file");
        close();
        return bytes_ ? RAD_E_IO : RAD_E_FORMAT;
    }
    map_ = (uint8_t*)m;
    base_ = map_;
    const int s = parse(why);
    if (s < 0) close();
    return s;
}

int OnnxFile::parse(std::string* why) {
    /* ModelProto: the graph is field 7. */
    Pb m{base_, base_ + bytes_}, graph{nullptr, nullptr};
    uint32_t f = 0, w = 0;
    bool bad = false;
    while (m.key(&f, &w, &bad)) {
        if (f == 7 && w == 2) {
            if (!m.bytes(&graph)) { bad = true; break; }
        } else if (!m.skip(w)) {
            bad = true;
            break;
        }
    }
    if (bad || !graph.p) {
        *why = bad ? "malformed protobuf in the model" : "no graph";
        return RAD_E_FORMAT;
    }
    /* GraphProto: nodes are field 1, initializers field 5. */
    std::vector<RawTensor> raw;
    std::vector<RawNode> nodes;
    while (graph.key(&f, &w, &bad)) {
        Pb s{};
        if ((f == 1 || f == 5) && w == 2) {
            if (!graph.bytes(&s)) { bad = true; break; }
            if (f == 1) {
                RawNode n;
                if (!parse_node(s, &n)) { bad = true; break; }
                nodes.push_back(std::move(n));
            } else {
                RawTensor t;
                if (!parse_tensor(s, &t)) { bad = true; break; }
                raw.push_back(std::move(t));
            }
        } else if (!graph.skip(w)) {
            bad = true;
            break;
        }
    }
    if (bad) {
        *why = "malformed protobuf in the graph";
        return RAD_E_FORMAT;
    }
    /* Each anonymous initializer's one use as a node's weight (input 1) or bias (input 2). */
    std::unordered_map<std::string, std::string> rename;
    std::unordered_map<std::string, int> uses;
    for (const RawNode& n : nodes)
        for (size_t i = 0; i < n.in.size(); ++i) {
            if (n.in[i].rfind("onnx::", 0) != 0) continue;
            ++uses[n.in[i]];
            const std::string p = node_path(n);
            if ((i == 1 || i == 2) && !p.empty()) rename[n.in[i]] = p + (i == 1 ? ".weight" : ".bias");
        }
    for (RawTensor& t : raw) {
        const std::string what = "tensor '" + t.name + "'";
        if (t.external) {
            *why = what + " keeps its values in an external file, which is not read";
            return RAD_E_UNSUPPORTED;
        }
        OnnxTensor o;
        uint32_t size = 0;
        if (!onnx_dtype(t.type, &o.dtype, &size)) {
            *why = what + " has ONNX data type " + std::to_string(t.type) + ", which is not read";
            return RAD_E_UNSUPPORTED;
        }
        if (t.dims.size() > RAD_MAX_RANK) {
            *why = what + " exceeds maximum tensor rank";
            return RAD_E_FORMAT;
        }
        uint64_t n = 1;
        for (int64_t d : t.dims) {
            if (d < 0 || (d > 0 && n > UINT64_MAX / (uint64_t)d)) {
                *why = what + " has a bad shape";
                return RAD_E_FORMAT;
            }
            n *= (uint64_t)d;
        }
        if (n > UINT64_MAX / size) {
            *why = what + " has a bad shape";
            return RAD_E_FORMAT;
        }
        o.shape = t.dims;
        o.bytes = n * size;
        if (t.raw.p) {
            if ((uint64_t)(t.raw.e - t.raw.p) != o.bytes) {
                *why = what + "'s raw_data does not fill its shape";
                return RAD_E_FORMAT;
            }
            if (((uintptr_t)t.raw.p & 15) == 0) {
                o.data = t.raw.p;
            } else {
                owned_.emplace_back(new uint8_t[o.bytes ? o.bytes : 1]);
                std::memcpy(owned_.back().get(), t.raw.p, (size_t)o.bytes);
                o.data = owned_.back().get();
            }
        } else if (!t.float_chunks.empty() || !t.i32_chunks.empty() || !t.i64_chunks.empty()) {
            const int n_fields = (!t.float_chunks.empty() ? 1 : 0) +
                                 (!t.i32_chunks.empty() ? 1 : 0) +
                                 (!t.i64_chunks.empty() ? 1 : 0);
            if (n_fields != 1) {
                *why = what + " populates multiple typed value fields";
                return RAD_E_FORMAT;
            }
            if (!t.float_chunks.empty()) {
                if (o.dtype != RAD_F32) {
                    *why = what + " stores float_data for a non-F32 tensor";
                    return RAD_E_FORMAT;
                }
                uint64_t avail = 0;
                for (const Pb& c : t.float_chunks) {
                    const uint64_t len = (uint64_t)(c.e - c.p);
                    if (len > UINT64_MAX - avail) { avail = UINT64_MAX; break; }
                    avail += len;
                }
                if (avail != o.bytes) {
                    *why = what + "'s values do not fill its shape";
                    return RAD_E_FORMAT;
                }
                owned_.emplace_back(new uint8_t[o.bytes ? o.bytes : 1]);
                uint8_t* dst = owned_.back().get();
                uint64_t off = 0;
                for (const Pb& c : t.float_chunks) {
                    const uint64_t len = (uint64_t)(c.e - c.p);
                    if (len) std::memcpy(dst + off, c.p, (size_t)len);
                    off += len;
                }
                o.data = dst;
            } else if (!t.i32_chunks.empty()) {
                if (o.dtype != RAD_I32 && o.dtype != RAD_F16 && o.dtype != RAD_BF16 &&
                    o.dtype != RAD_U8 && o.dtype != RAD_I8) {
                    *why = what + " stores int32_data for an incompatible tensor dtype";
                    return RAD_E_FORMAT;
                }
                uint64_t avail = 0;
                for (const Pb& c : t.i32_chunks) avail += (uint64_t)(c.e - c.p);
                if (n > avail) {
                    *why = what + "'s values do not fill its shape";
                    return RAD_E_FORMAT;
                }
                owned_.emplace_back(new uint8_t[o.bytes ? o.bytes : 1]);
                uint8_t* dst = owned_.back().get();
                uint64_t k = 0;
                bool ok = true;
                for (Pb s : t.i32_chunks) {
                    while (s.p < s.e) {
                        uint64_t v = 0;
                        if (k >= n || !s.varint(&v)) { ok = false; break; }
                        if (size == 4) { const int32_t x = (int32_t)v; std::memcpy(dst + 4 * k, &x, 4); }
                        else if (size == 2) { const uint16_t x = (uint16_t)v; std::memcpy(dst + 2 * k, &x, 2); }
                        else { dst[k] = (uint8_t)v; }
                        ++k;
                    }
                    if (!ok) break;
                }
                if (!ok || k != n) {
                    *why = what + "'s values do not fill its shape";
                    return RAD_E_FORMAT;
                }
                o.data = dst;
            } else {
                if (o.dtype != RAD_I64) {
                    *why = what + " stores int64_data for a non-I64 tensor";
                    return RAD_E_FORMAT;
                }
                uint64_t avail = 0;
                for (const Pb& c : t.i64_chunks) avail += (uint64_t)(c.e - c.p);
                if (n > avail) {
                    *why = what + "'s values do not fill its shape";
                    return RAD_E_FORMAT;
                }
                owned_.emplace_back(new uint8_t[o.bytes ? o.bytes : 1]);
                uint8_t* dst = owned_.back().get();
                uint64_t k = 0;
                bool ok = true;
                for (Pb s : t.i64_chunks) {
                    while (s.p < s.e) {
                        uint64_t v = 0;
                        if (k >= n || !s.varint(&v)) { ok = false; break; }
                        const int64_t x = (int64_t)v;
                        std::memcpy(dst + 8 * k, &x, 8);
                        ++k;
                    }
                    if (!ok) break;
                }
                if (!ok || k != n) {
                    *why = what + "'s values do not fill its shape";
                    return RAD_E_FORMAT;
                }
                o.data = dst;
            }
        } else if (o.bytes) {
            *why = what + " holds no values";
            return RAD_E_FORMAT;
        }
        auto it = rename.find(t.name);
        o.name = it != rename.end() && uses[t.name] == 1 ? it->second : t.name;
        tensors_.push_back(std::move(o));
    }
    /* Two tensors may not end up with one name. */
    std::unordered_map<std::string, int> seen;
    for (const OnnxTensor& o : tensors_)
        if (seen[o.name]++) {
            *why = "two tensors are named '" + o.name + "'";
            return RAD_E_FORMAT;
        }
    return RAD_OK;
}

}  /* namespace rad */
