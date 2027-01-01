#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// [TAG_RAD1_CATALOG] Test-only probe. The input must be binary and seekable.
// With an output stream, emit the records in file order as TSV (byte strings
// in hex). A dump is complete only on success. Throws on malformed input.
void inspect_rad1(std::istream & input, std::ostream * dump);

// [TAG_RAD1_CPU] Selected 2-D entries, preserving wire dtype and geometry.
// Plane data stays in canonical RAD1 order, including row padding for packed codes.
struct rad1_plane {
    std::string role;
    uint32_t dtype, kind;
    uint64_t br, bc, er, ec, offset;
    std::vector<uint8_t> data;
    uint64_t bytes = 0;
};

struct rad1_matrix {
    std::string name, scheme, transform, quant, options;
    int32_t layer, expert, slot;
    uint64_t rows, cols;
    uint32_t enc;
    std::vector<rad1_plane> planes;
    std::vector<uint64_t> shape;
};

// Read exactly the requested matrices in caller order, up to 128 MiB in total.
// The caller must additionally check the shape and recipe required by its kernel.
std::vector<rad1_matrix> load_rad1(std::istream & input, const std::string & arch,
                                   const std::vector<std::string> & names);

// [TAG_RAD1_TEXT] Keep the declared BPE chain and token roles in wire order.
// The reader owns this data along with the tokens and ranked merge pairs.
struct rad1_vocab_step {
    uint32_t kind, flags;
    std::string arg0, arg1;
    int64_t iarg;
};

struct rad1_vocab {
    std::vector<uint8_t> types;
    std::vector<rad1_vocab_step> steps;
    int32_t bos = -1, eos = -1, eot = -1, pad = -1, unk = -1, sep = -1;
    bool add_bos = false, add_eos = false, ignore_merges = false;
    std::string chat_template;
    std::vector<int32_t> eos_ids;
};

// [TAG_RAD1_LOADER] Keep typed values in file order. A key (e.g. head_dim)
// can occur once per wire type in the same model.
struct rad1_metadata {
    std::string key;
    uint32_t type;
    int64_t integer = 0;
    double real = 0;
    std::string text;
};

// [TAG_RAD1_BLOCKS] Validate once. The caller owns the seekable binary stream
// and serializes access. No weight bytes are read by the constructor or info().
class rad1_reader {
public:
    struct index;
    explicit rad1_reader(std::istream & input);
    rad1_reader(std::istream & input, const std::string & arch);
    ~rad1_reader();
    const std::string & architecture() const;
    const std::vector<rad1_metadata> & metadata() const;
    const std::vector<rad1_matrix> & tensors() const;
    const rad1_matrix & info(const std::string & name) const;
    rad1_matrix load(const std::string & name) const;
    std::vector<uint8_t> slice(const std::string & name, size_t plane, uint64_t byte_offset, size_t bytes) const;
    bool has_metadata(const std::string & key) const;
    int64_t integer(const std::string & key) const;
    double real(const std::string & key) const;
    std::string str(const std::string & key) const;
    const rad1_vocab & vocab() const;
    const std::vector<std::string> & tokens() const;
    const std::vector<std::pair<uint32_t, uint32_t>> & merges() const;

private:
    std::istream & input;
    std::unique_ptr<index> db;
};
