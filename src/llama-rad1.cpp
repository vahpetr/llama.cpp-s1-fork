// [TAG_RAD1_LOADER] Share the standalone parser with the llama C API.
#include "llama-rad1.h"
#include "llama.h"
#include "llama-impl.h"
#include "rad1-catalog.h"

#include <cstring>
#include <istream>
#include <memory>
#include <stdexcept>

bool llama_rad1_signature(FILE * file) {
    std::fpos_t start;
    if (std::fgetpos(file, &start) != 0) {
        throw std::runtime_error("cannot get model file position");
    }
    char sig[4];
    const auto n = std::fread(sig, 1, sizeof(sig), file);
    if (std::fsetpos(file, &start) != 0 || std::ferror(file)) {
        throw std::runtime_error("cannot probe model file signature");
    }
    return n == sizeof(sig) && std::memcmp(sig, "RAD1", sizeof(sig)) == 0;
}

namespace {

// The reader only seeks and reads exact byte ranges. Borrow the same binary
// handle that was probed, including for non-ASCII paths opened by ggml_fopen.
class filebuf final : public std::streambuf {
    FILE * file;
public:
    explicit filebuf(FILE * fp) : file(fp) {}

    std::streamsize xsgetn(char * dst, std::streamsize n) override {
        return std::streamsize(std::fread(dst, 1, size_t(n), file));
    }

    pos_type seekpos(pos_type pos, std::ios_base::openmode mode) override {
        return seekoff(off_type(pos), std::ios::beg, mode);
    }

    pos_type seekoff(off_type off, std::ios_base::seekdir dir, std::ios_base::openmode) override {
        const int from = dir == std::ios::beg ? SEEK_SET : dir == std::ios::end ? SEEK_END : SEEK_CUR;
#ifdef _WIN32
        return _fseeki64(file, off, from) == 0 ? _ftelli64(file) : -1;
#else
        if (off_type(off_t(off)) != off || fseeko(file, off_t(off), from) != 0) {
            return pos_type(-1);
        }
        return pos_type(ftello(file));
#endif
    }
};

struct index_stream {
    filebuf buf;
    std::istream stream;
    rad1_reader reader;

    explicit index_stream(FILE * file) : buf(file), stream(&buf), reader(stream) {}
};

} // namespace

struct llama_rad1_catalog {
    llama_rad1_file file;
    index_stream index;

    explicit llama_rad1_catalog(llama_rad1_file fp) : file(std::move(fp)), index(file.get()) {}
};

std::shared_ptr<llama_rad1_catalog> llama_rad1_open_file(llama_rad1_file file) {
    return std::make_shared<llama_rad1_catalog>(std::move(file));
}

const rad1_reader & llama_rad1_reader(const llama_rad1_catalog & c) {
    return c.index.reader;
}

llama_rad1_catalog * llama_rad1_open(const char * path) {
    try {
        llama_rad1_file file(path ? ggml_fopen(path, "rb") : nullptr, std::fclose);
        if (!file) {
            throw std::runtime_error("cannot open model file");
        }
        return new llama_rad1_catalog(std::move(file));
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: RAD1: %s\n", __func__, e.what());
        return nullptr;
    }
}

void llama_rad1_free(llama_rad1_catalog * catalog) {
    delete catalog;
}

bool llama_rad1_get_info(const llama_rad1_catalog * c, llama_rad1_info * out) {
    if (!c || !out) {
        return false;
    }
    const auto & r = c->index.reader;
    const auto & v = r.vocab();
    *out = {r.architecture().c_str(), v.chat_template.c_str(), r.metadata().size(), r.tensors().size(),
            r.tokens().size(), r.merges().size(), v.steps.size(), v.bos, v.eos, v.eot, v.pad, v.unk, v.sep,
            v.add_bos, v.add_eos, v.ignore_merges};
    return true;
}

bool llama_rad1_get_metadata(const llama_rad1_catalog * c, size_t i, llama_rad1_metadata * out) {
    if (!c || !out || i >= c->index.reader.metadata().size()) {
        return false;
    }
    const auto & m = c->index.reader.metadata()[i];
    *out = {m.key.c_str(), m.type, m.integer, m.text.c_str(), m.real};
    return true;
}

bool llama_rad1_get_tensor(const llama_rad1_catalog * c, size_t i, llama_rad1_tensor * out) {
    if (!c || !out || i >= c->index.reader.tensors().size()) {
        return false;
    }
    const auto & t = c->index.reader.tensors()[i];
    *out = {t.name.c_str(), t.scheme.c_str(), t.transform.c_str(), t.quant.c_str(), t.options.c_str(),
            t.layer, t.expert, t.slot, t.enc, t.shape.size(), t.planes.size(), t.shape.data()};
    return true;
}

bool llama_rad1_get_plane(const llama_rad1_catalog * c, size_t tensor, size_t plane, llama_rad1_plane * out) {
    if (!c || !out || tensor >= c->index.reader.tensors().size()) {
        return false;
    }
    const auto & planes = c->index.reader.tensors()[tensor].planes;
    if (plane >= planes.size()) {
        return false;
    }
    const auto & p = planes[plane];
    *out = {p.role.c_str(), p.dtype, p.kind, p.br, p.bc, p.er, p.ec, p.offset, p.bytes};
    return true;
}

bool llama_rad1_get_token(const llama_rad1_catalog * c, size_t i, const char ** spelling, uint8_t * type) {
    if (!c || !spelling || !type || i >= c->index.reader.tokens().size()) {
        return false;
    }
    *spelling = c->index.reader.tokens()[i].c_str();
    *type = c->index.reader.vocab().types[i];
    return true;
}

bool llama_rad1_get_merge(const llama_rad1_catalog * c, size_t i, uint32_t * left, uint32_t * right) {
    if (!c || !left || !right || i >= c->index.reader.merges().size()) {
        return false;
    }
    const auto & m = c->index.reader.merges()[i];
    *left = m.first;
    *right = m.second;
    return true;
}

bool llama_rad1_get_step(const llama_rad1_catalog * c, size_t i, llama_rad1_step * out) {
    if (!c || !out || i >= c->index.reader.vocab().steps.size()) {
        return false;
    }
    const auto & s = c->index.reader.vocab().steps[i];
    *out = {s.kind, s.flags, s.arg0.c_str(), s.arg1.c_str(), s.iarg};
    return true;
}

bool llama_rad1_read(llama_rad1_catalog * c, size_t tensor, size_t plane, uint64_t offset, void * dst, size_t bytes) {
    llama_rad1_plane p;
    if (!dst || !bytes || bytes > (128u << 20) || !llama_rad1_get_plane(c, tensor, plane, &p) ||
        offset > p.bytes || bytes > p.bytes - offset) {
        return false;
    }
    // The catalog already bounds the absolute range by the seekable file size.
    auto & stream = c->index.stream;
    stream.clear();
    stream.seekg(std::streamoff(p.offset + offset));
    stream.read(static_cast<char *>(dst), std::streamsize(bytes));
    return stream.good();
}
