// [TAG_RAD1_CATALOG] Independent reader for the front-table, BPE subset of RAD1 v2.
// Wire format reference: Radiance 2.14.0, 9de96b5faed138c869a36611e8f269d229454c4c,
// abi/{rad_format,rad_encoding,rad_types}.h. No native structs or engine dependencies.
#include "rad1-catalog.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <istream>
#include <map>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// [TAG_RAD1_BLOCKS] The same key may occur with different wire types.
struct rad1_reader::index {
    std::string architecture;
    std::vector<rad1_matrix> matrices;
    std::unordered_map<std::string, size_t> entries;
    std::vector<rad1_metadata> metadata;
    std::map<std::pair<std::string, uint32_t>, size_t> keys;
    rad1_vocab vocab;
    std::vector<std::string> tokens;
    std::vector<std::pair<uint32_t, uint32_t>> merges;
};

namespace {

using view = std::string_view;

void require(bool ok, const char * reason) {
    if (!ok) {
        throw std::runtime_error(reason);
    }
}

// Decode fixed-width fields without depending on host endianness or alignment.
struct record {
    view bytes;

    uint32_t u32(size_t p) const {
        const auto * a = reinterpret_cast<const unsigned char *>(bytes.data() + p);
        return uint32_t(a[0]) | uint32_t(a[1]) << 8 | uint32_t(a[2]) << 16 | uint32_t(a[3]) << 24;
    }

    uint64_t u64(size_t p) const { return u32(p) | uint64_t(u32(p + 4)) << 32; }
    int32_t  i32(size_t p) const { return int32_t(u32(p)); }
    int64_t  i64(size_t p) const { return int64_t(u64(p)); }

    view label(size_t p) const {
        const view s = bytes.substr(p, 24);
        require(s.back() == '\0', "unterminated encoding label");
        return s.substr(0, s.find('\0'));
    }
};

struct table {
    view bytes;
    size_t stride;

    size_t size() const { return bytes.size() / stride; }

    record operator[](size_t i) const {
        require(i < size(), "table index out of bounds");
        return {bytes.substr(i * stride, stride)};
    }
};

// Tables and BPE arrays in the supported layout are consecutive, with alignment gaps.
// Check count by division before any multiplication, conversion to size_t or allocation.
struct sections {
    view data;
    uint64_t next;
    uint64_t end;

    table take(uint64_t off, uint64_t count, size_t width, size_t align) {
        require(off <= end && count <= (end - off) / width, "table out of bounds");
        if (count == 0) {
            return {{}, width};
        }
        require(off >= next && off % align == 0, "overlapping or unaligned table");
        next = off + count * width;
        return {data.substr(size_t(off), size_t(count) * width), width};
    }
};

struct strings {
    view blob;
    // Bound the work and dump size even if many offsets refer to one long string.
    size_t budget = 128u << 20;

    view get(uint64_t off) {
        require(off < blob.size(), "string offset out of bounds");
        const view s = blob.substr(size_t(off));
        const size_t n = s.find('\0');
        require(n <= budget, "unterminated or excessive strings");
        budget -= n;
        return s.substr(0, n);
    }
};

std::string hex(view s) {
    constexpr char digits[] = "0123456789abcdef";
    std::string result(2 * s.size(), '0');
    for (size_t i = 0; i < s.size(); ++i) {
        const auto b = uint8_t(s[i]);
        result[2*i]     = digits[b >> 4];
        result[2*i + 1] = digits[b & 15];
    }
    return result;
}

uint64_t product(uint64_t a, uint64_t b) {
    require(b > 0 && a <= INT64_MAX / b, "shape or plane size overflow");
    return a * b;
}

uint32_t bits(uint32_t type) {
    // Core type IDs. The widths are per element, excluding all scale planes.
    static constexpr uint8_t widths[] = {
        0, 32, 16, 16, 8, 8, 0, 0, 8, 8, 16, 32, 64, 32, 8, 0,
        4, 2, 4, 4, 2, 8, 1, 3, 3, 5, 5, 6, 6, 7, 7, 9,
        10, 11, 12, 6, 6, 16, 8, 8,
    };
    require(type < sizeof(widths) && widths[type], "unsupported plane dtype");
    return widths[type];
}

record descriptor(record enc, size_t k) {
    return {enc.bytes.substr(56 + 64 * k, 64)};
}

void check_encoding(record enc, std::ostream * out) {
    const view scheme = enc.label(0);
    const view transform = enc.label(24);
    const uint32_t n = enc.u32(48);
    require(scheme == "plain" || scheme == "affine" || scheme == "trellis", "unknown encoding scheme");
    require(transform.empty() || transform == "fwht128", "unsupported transform");
    require(n >= 1 && n <= 8, "invalid encoding plane count");
    if (out) {
        *out << "E\t" << hex(scheme) << '\t' << hex(transform) << '\t' << n;
    }
    std::unordered_set<view> roles;
    const auto codes = descriptor(enc, 0);
    const int64_t width = codes.i64(40);
    require(codes.label(0) == "codes" && codes.i64(32) == 1 && width >= 1, "invalid codes plane");
    for (size_t k = 0; k < n; ++k) {
        const auto p = descriptor(enc, k);
        const auto role = p.label(0);
        const auto kind = p.u32(28);
        bits(p.u32(24));
        require(roles.insert(role).second, "duplicate plane role");
        const bool tiled = role == "codes" || role == "scale" || role == "scale.1" || role == "scale.2" ||
                           role == "scale.col" || role == "zero" || role == "min" || role == "min.1" || role == "signs";
        const bool lookup = role == "grid" || role == "table" || role == "trellis" || role == "trellis.mad";
        require((tiled && kind == 0) || (lookup && kind == 1), "unknown role or wrong plane kind");
        require(p.i64(32) >= 0 && p.i64(40) >= 0, "negative block size");
        if (lookup) {
            require(p.i64(48) > 0 && p.i64(56) > 0, "invalid table extent");
        }
        if (role == "grid") {
            require(p.i64(56) == width, "grid width mismatch");
        } else if (role == "signs") {
            require(p.u32(24) == 22 && p.i64(32) == 1 && p.i64(40) == 1, "invalid sign bits");
        } else if (role == "trellis.mad") {
            require(p.u32(24) == 13 && p.i64(48) == 2 && p.i64(56) == 1, "invalid trellis parameters");
        } else if (role == "trellis") {
            require(p.u32(24) == 8 && p.i64(56) == 1, "invalid trellis table");
        }
        if (out) {
            *out << '\t' << hex(role) << '\t' << p.u32(24) << '\t' << kind
                 << '\t' << p.i64(32) << '\t' << p.i64(40) << '\t' << p.i64(48) << '\t' << p.i64(56);
        }
    }
    if (scheme == "plain") {
        require(n == 1 && width == 1 && transform.empty(), "invalid plain encoding");
    } else if (scheme == "trellis") {
        require(width == 1 && roles.count("scale") && roles.count("trellis") && roles.count("trellis.mad") &&
                n == 4 + roles.count("scale.col"), "invalid trellis encoding");
    } else {
        require(roles.count("scale") && !roles.count("trellis") && !roles.count("trellis.mad") &&
                !roles.count("scale.col") && (width == 1 || roles.count("grid")) &&
                !(roles.count("table") && roles.count("grid")) && (!roles.count("scale.2") || roles.count("scale.1")) &&
                (!roles.count("min.1") || roles.count("min")), "invalid affine encoding");
    }
    if (out) {
        *out << '\n';
    }
}

uint64_t plane_size(record p, uint64_t rows, uint64_t cols) {
    const auto tiles = [](uint64_t n, uint64_t block) { return block ? 1 + (n - 1) / block : 1; };
    const bool lookup = p.u32(28) == 1;
    const uint64_t nr = lookup ? p.u64(48) : tiles(rows, p.u64(32));
    const uint64_t nc = lookup ? p.u64(56) : tiles(cols, p.u64(40));
    // Sub-byte codes round up separately on every row.
    const uint64_t row_bits = product(nc, bits(p.u32(24)));
    return product(nr, 1 + (row_bits - 1) / 8);
}

// Expert runs have consecutive IDs and equal slot counts. Entries within a
// run can differ in size and encoding, so never infer their offsets by stride.
void check_experts(table dir) {
    std::unordered_set<int32_t> seen;
    size_t i = 0;
    while (i < dir.size()) {
        const auto layer = dir[i].i32(80);
        if (dir[i].i32(84) == -1) {
            require(layer >= -1 && dir[i].i32(88) == 0, "invalid nonexpert entry");
            ++i;
            continue;
        }
        require(layer >= 0 && seen.insert(layer).second, "invalid or repeated expert layer");
        size_t slots = 0;
        while (i + slots < dir.size() && dir[i + slots].i32(80) == layer && dir[i + slots].i32(84) == 0) {
            ++slots;
        }
        require(slots > 0 && slots <= 8, "invalid expert slot count");
        int32_t id = 0;
        while (i < dir.size() && dir[i].i32(80) == layer && dir[i].i32(84) >= 0) {
            require(slots <= dir.size() - i, "incomplete expert");
            for (size_t j = 0; j < slots; ++j) {
                const auto e = dir[i++];
                require(e.i32(80) == layer && e.i32(84) == id && e.u32(88) == j, "invalid expert sequence");
            }
            ++id;
        }
    }
}

struct sample {
    size_t entry, plane;
    uint64_t offset, bytes;
};

std::vector<sample> directory(table dir, table encs, table planes, uint64_t start, uint64_t end,
                              strings & text, std::ostream * out, std::vector<rad1_matrix> & matrices,
                              rad1_reader::index * index) {
    check_experts(dir);
    std::unordered_set<view> names;
    std::vector<sample> samples;
    uint64_t next = start;
    uint64_t used = 0;
    uint64_t remaining = 128u << 20;
    for (size_t i = 0; i < dir.size(); ++i) {
        const auto e = dir[i];
        const auto name = text.get(e.u64(0));
        const auto quant = text.get(e.u64(8));
        const auto options = text.get(e.u64(16));
        require(!name.empty() && names.insert(name).second, "empty or duplicate tensor name");
        const auto enc = encs[e.u32(24)];
        const auto rank = e.u32(28);
        require(rank >= 1 && rank <= 6, "invalid tensor rank");
        if (out) {
            *out << "D\t" << hex(name) << '\t' << hex(quant) << '\t' << hex(options)
                 << '\t' << e.u32(24) << '\t' << rank;
        }
        uint64_t rows = 1;
        const uint64_t cols = e.u64(32 + 8 * (rank - 1));
        for (size_t d = 0; d < rank; ++d) {
            const auto dim = e.i64(32 + 8 * d);
            require(dim > 0, "invalid tensor extent");
            if (d + 1 < rank) {
                rows = product(rows, uint64_t(dim));
            }
            if (out) {
                *out << '\t' << dim;
            }
        }
        product(rows, cols);
        const auto layer = e.i32(80);
        const auto expert = e.i32(84);
        const auto n = e.u32(92);
        const auto first = e.u64(96);
        const auto off = e.u64(104);
        const auto len = e.u64(112);
        require(first == used && n == enc.u32(48) && n <= planes.size() - used, "invalid plane range");
        used += n;
        require(off >= next && off % 4096 == 0 && off <= end && len <= end - off, "tensor out of bounds");
        next = off + len;
        if (out) {
            *out << '\t' << layer << '\t' << expert << '\t' << e.i32(88) << '\t' << n
                 << '\t' << first << '\t' << off << '\t' << len;
        }
        // Some block tensors have a global placement ID (layer == -1).
        const bool selected = (layer == 0 && expert == 0) || (expert < 0 && name.substr(0, 6) == "blk.0.");
        // [TAG_RAD1_CPU] Save the caller's selection, in caller order. Do not
        // read any weights until the entire catalog has passed validation.
        rad1_matrix * matrix = nullptr;
        if (index) {
            index->entries.emplace(name, i);
            matrix = &index->matrices.emplace_back();
            matrix->name = name;
        } else {
            for (auto & m : matrices) {
                if (m.name == name) {
                    require(rank == 2, "requested tensor is not a matrix");
                    matrix = &m;
                    break;
                }
            }
        }
        if (matrix) {
            for (size_t d = 0; d < rank; ++d) {
                matrix->shape.push_back(e.u64(32 + 8*d));
            }
            matrix->scheme = enc.label(0);
            matrix->transform = enc.label(24);
            matrix->quant = quant;
            matrix->options = options;
            matrix->layer = layer;
            matrix->expert = expert;
            matrix->slot = e.i32(88);
            matrix->rows = rows;
            matrix->cols = cols;
            matrix->enc = e.u32(24);
        }
        uint64_t cursor = off;
        for (size_t k = 0; k < n; ++k) {
            const auto plane = planes[size_t(first) + k];
            const auto base = plane.u64(0);
            const auto size = plane.u64(8);
            require(base >= cursor && (k || base == off) && base % 256 == 0 && base <= next && size <= next - base,
                    "plane out of bounds");
            require(size == plane_size(descriptor(enc, k), rows, cols), "wrong plane byte count");
            cursor = base + size;
            if (matrix) {
                if (!index) {
                    require(size <= remaining, "RAD1 matrix selection exceeds 128 MiB");
                    remaining -= size;
                }
                const auto p = descriptor(enc, k);
                matrix->planes.push_back({std::string(p.label(0)), p.u32(24), p.u32(28),
                                          p.u64(32), p.u64(40), p.u64(48), p.u64(56), base,
                                          std::vector<uint8_t>(index ? 0 : size_t(size)), size});
            }
            if (selected && !index && matrices.empty()) {
                require(samples.size() < 1024, "excessive block sample count");
                samples.push_back({i, k, base, size});
            }
            if (out) {
                *out << '\t' << base << '\t' << size;
            }
        }
        require(cursor == next, "tensor length mismatch");
        if (out) {
            *out << '\n';
        }
    }
    require(used == planes.size(), "orphan planes");
    return samples;
}

// [TAG_RAD1_TEXT] generation_config.json is flattened to a decimal list in
// RAD1 metadata. A malformed list must not silently truncate the stop set.
void generation_ids(view s, uint32_t nt, std::vector<int32_t> & ids) {
    constexpr view space = " \t\r\n\f\v";
    for (size_t p = s.find_first_not_of(space); p != view::npos; p = s.find_first_not_of(space, p)) {
        uint32_t id = 0;
        const auto result = std::from_chars(s.data()+p, s.data()+s.size(), id);
        require(result.ec == std::errc{} && id < nt && ids.size() < nt, "invalid generation.eos_token_id");
        ids.push_back(int32_t(id));
        p = size_t(result.ptr - s.data());
        require(p == s.size() || space.find(s[p]) != view::npos, "invalid generation.eos_token_id");
    }
    require(!ids.empty(), "empty generation.eos_token_id");
}

void vocabulary(view prefix, uint64_t base, uint64_t length, strings & text, std::ostream * out,
                rad1_reader::index * index) {
    require(length >= 128, "truncated vocabulary");
    const record v{prefix.substr(size_t(base), 128)};
    const auto nt = v.u32(4);
    const auto nm = v.u32(8);
    const auto ns = v.u32(12);
    require(v.u32(0) == 1 && nt && v.u64(24) == 0 && v.u64(96) <= 1, "unsupported BPE vocabulary");
    // Bound the expanded C++ tables independently of the 64 MiB wire header.
    require(nt <= (1u << 20) && nm <= (2u << 20) && ns <= 256, "excessive BPE vocabulary");
    sections arrays{prefix, base + 128, base + length};
    const auto tokens = arrays.take(v.u64(16), nt, 8, 8);
    const auto types = arrays.take(v.u64(32), v.u64(32) ? nt : 0, 1, 1);
    const auto merges = arrays.take(v.u64(40), nm, 8, 4);
    const auto steps = arrays.take(v.u64(48), ns, 32, 8);
    const auto chat = text.get(v.u64(88));
    if (out) {
        *out << "V\t" << v.u32(0) << '\t' << nt << '\t' << nm << '\t' << ns;
    }
    for (size_t j = 0; j < 6; ++j) {
        const auto id = v.i32(56 + 4 * j);
        require(id == -1 || (id >= 0 && uint32_t(id) < nt), "invalid special token");
        if (out) {
            *out << '\t' << id;
        }
    }
    require(v.u32(80) <= 1 && v.u32(84) <= 1 && (!v.u32(80) || v.i32(56) >= 0) &&
            (!v.u32(84) || v.i32(60) >= 0), "invalid special token flag");
    if (index) {
        auto & b = index->vocab;
        b.bos = v.i32(56);
        b.eos = v.i32(60);
        b.eot = v.i32(64);
        b.pad = v.i32(68);
        b.unk = v.i32(72);
        b.sep = v.i32(76);
        b.add_bos = v.u32(80) != 0;
        b.add_eos = v.u32(84) != 0;
        b.ignore_merges = v.u64(96) != 0;
        b.chat_template = chat;
        b.types.reserve(nt);
        index->tokens.reserve(nt);
        index->merges.reserve(nm);
        const auto extra = index->keys.find({"generation.eos_token_id", 2});
        if (extra != index->keys.end()) {
            generation_ids(index->metadata[extra->second].text, nt, b.eos_ids);
        }
    }
    if (out) {
        *out << '\t' << v.u32(80) << '\t' << v.u32(84) << '\t' << v.u64(96) << '\t' << hex(chat) << '\n';
    }
    for (size_t i = 0; i < nt; ++i) {
        const auto type = types.size() ? uint8_t(types.bytes[i]) : 1;
        const auto token = text.get(tokens[i].u64(0));
        require((type >= 1 && type <= 4) || type == 6, "invalid token type");
        if (index) {
            index->tokens.emplace_back(token);
            index->vocab.types.push_back(uint8_t(type));
        }
        if (out) {
            *out << "T\t" << type << '\t' << hex(token) << '\n';
        }
    }
    for (size_t i = 0; i < nm; ++i) {
        const auto m = merges[i];
        require(m.u32(0) < nt && m.u32(4) < nt, "invalid merge ID");
        if (index) {
            index->merges.emplace_back(m.u32(0), m.u32(4));
        }
        if (out) {
            *out << "B\t" << m.u32(0) << '\t' << m.u32(4) << '\n';
        }
    }
    for (size_t i = 0; i < ns; ++i) {
        const auto s = steps[i];
        const auto a = text.get(s.u64(8));
        const auto b = text.get(s.u64(16));
        const auto kind = s.u32(0);
        require((kind >= 1 && kind <= 9) || (kind >= 32 && kind <= 41) || (kind >= 64 && kind <= 69),
                "unsupported tokenizer step");
        if (index) {
            index->vocab.steps.push_back({kind, s.u32(4), std::string(a), std::string(b), s.i64(24)});
        }
        if (out) {
            *out << "S\t" << kind << '\t' << s.u32(4) << '\t' << hex(a) << '\t' << hex(b)
                 << '\t' << s.i64(24) << '\n';
        }
    }
}

std::string read_at(std::istream & input, uint64_t off, size_t count) {
    std::string bytes(count, '\0');
    input.seekg(std::streamoff(off));
    input.read(bytes.data(), std::streamsize(count));
    require(input.good(), "short read");
    return bytes;
}

void read_catalog(std::istream & input, std::ostream * out, view arch, std::vector<rad1_matrix> & matrices,
                  rad1_reader::index * index = nullptr) {
    input.seekg(0, std::ios::end);
    const std::streamoff size = input.tellg();
    require(size >= 248, "truncated header");
    const auto raw = read_at(input, 0, 248);
    const record h{raw};
    require(raw.compare(0, 4, "RAD1") == 0, "wrong file signature");
    require(h.u32(4) == 2, "unsupported RAD1 version");
    require(h.u64(8) == uint64_t(size), "truncated file or size mismatch");
    const auto data = h.u64(168);
    require(data >= 248 && data <= (64u << 20) && data % (2u << 20) == 0, "invalid data offset");
    require(data < uint64_t(size) && h.u64(176) == uint64_t(size) - data, "invalid data span");
    require(h.u64(184) == 0 && h.u64(192) == 0, "auxiliary vocabulary unsupported");

    // Read the small front matter only. No process-wide mapping of the weight blob.
    const auto prefix = read_at(input, 0, size_t(data));
    sections tables{prefix, 248, data};
    strings text{tables.take(h.u64(56), h.u64(64), 1, 1).bytes};
    require(!text.blob.empty() && text.blob.front() == '\0' && text.blob.back() == '\0', "bad string blob");
    const auto meta = tables.take(h.u64(72), h.u64(80), 24, 8);
    const auto dir = tables.take(h.u64(88), h.u64(96), 136, 8);
    const auto planes = tables.take(h.u64(104), h.u64(112), 16, 8);
    const auto encs = tables.take(h.u64(120), h.u64(128), 568, 8);
    const auto vocab = tables.take(h.u64(136), h.u64(144), 1, 8);
    const auto profile = tables.take(h.u64(152), h.u64(160), 16, 8);
    require(dir.size() && encs.size() && planes.size(), "empty catalog");
    require(meta.size() <= 65536 && dir.size() <= 131072 && planes.size() <= 524288, "excessive RAD1 catalog");
    if (index) {
        index->matrices.reserve(dir.size());
        index->entries.reserve(dir.size());
        index->metadata.reserve(meta.size());
    }
    for (size_t i = 0; i < profile.size(); ++i) {
        const auto row = profile[i];
        // Signed IDs must be in [0, 2^20). Negative IDs exceed the limit as u32.
        constexpr uint32_t id_limit = 1u << 20;
        require(row.u32(0) < id_limit && row.u32(4) < id_limit, "invalid expert profile ID");
        // Non-negative, finite IEEE 754 binary32 share.
        require(row.u32(8) < 0x7f800000u || row.u32(8) == 0x80000000u, "invalid expert profile share");
    }

    if (out) {
        *out << "H\t2\t" << size;
    }
    for (size_t p = 16; p <= 48; p += 8) {
        const auto str = text.get(h.u64(p));
        if (p == 16) {
            require(!str.empty(), "missing RAD1 architecture");
            require(arch.empty() || str == arch, "wrong RAD1 architecture");
            if (index) {
                index->architecture = str;
            }
        }
        if (out) {
            *out << '\t' << hex(str);
        }
    }
    if (out) {
        *out << '\t' << meta.size() << '\t' << dir.size() << '\t' << planes.size() << '\t' << encs.size() << '\n';
    }

    // Preserve order and type, including e.g. both integer and string head_dim.
    // Validate typed keys for standalone reads as well as the library index.
    decltype(rad1_reader::index::keys) temporary_keys;
    auto & keys = index ? index->keys : temporary_keys;
    for (size_t i = 0; i < meta.size(); ++i) {
        const auto m = meta[i];
        const auto key = text.get(m.u64(0));
        const auto type = m.u32(8);
        const auto value = m.u64(16);
        require(type == 1 || type == 2 || type == 100, "unsupported metadata type");
        const auto str = type == 2 ? text.get(value) : view{};
        require(!key.empty() && keys.emplace(std::make_pair(std::string(key), type), i).second,
                "empty or duplicate typed metadata key");
        if (index) {
            auto & item = index->metadata.emplace_back();
            item.key = key;
            item.type = type;
            if (type == 1) {
                item.integer = m.i64(16);
            } else if (type == 2) {
                item.text = str;
            } else {
                static_assert(sizeof(item.real) == sizeof(value), "requires binary64");
                std::memcpy(&item.real, &value, sizeof(value));
            }
        }
        if (out) {
            *out << "M\t" << hex(key) << '\t' << type << '\t' << (type == 2 ? hex(str) : std::to_string(value)) << '\n';
        }
    }
    for (size_t i = 0; i < encs.size(); ++i) {
        check_encoding(encs[i], out);
    }
    const auto samples = directory(dir, encs, planes, data, uint64_t(size), text, out, matrices, index);
    vocabulary(prefix, h.u64(136), vocab.size(), text, out, index);

    // All bounds and geometries have been checked before any weight reads.
    for (const auto & x : samples) {
        const auto n = size_t(std::min<uint64_t>(x.bytes, 16));
        const auto first = read_at(input, x.offset, n);
        const auto last = read_at(input, x.offset + x.bytes - n, n);
        if (out) {
            *out << "X\t" << x.entry << '\t' << x.plane << '\t' << hex(first) << '\t' << hex(last) << '\n';
        }
    }
    if (out) {
        for (size_t i = 0; i < profile.size(); ++i) {
            const auto row = profile[i];
            *out << "P\t" << row.i32(0) << '\t' << row.i32(4) << '\t' << row.u32(8) << '\n';
        }
        require(out->flush().good(), "cannot write dump");
    }
}

} // namespace

void inspect_rad1(std::istream & input, std::ostream * out) {
    std::vector<rad1_matrix> none;
    read_catalog(input, out, {}, none);
}

std::vector<rad1_matrix> load_rad1(std::istream & input, const std::string & arch,
                                   const std::vector<std::string> & names) {
    require(!arch.empty() && !names.empty() && names.size() <= 32, "invalid RAD1 matrix selection");
    std::unordered_set<view> seen;
    std::vector<rad1_matrix> matrices(names.size());
    for (size_t i = 0; i < names.size(); ++i) {
        require(!names[i].empty() && seen.insert(names[i]).second, "empty or duplicate requested name");
        matrices[i].name = names[i];
    }
    read_catalog(input, nullptr, arch, matrices);
    for (const auto & m : matrices) {
        require(!m.planes.empty(), "requested RAD1 matrix missing");
    }
    for (auto & m : matrices) {
        for (auto & p : m.planes) {
            input.seekg(std::streamoff(p.offset));
            input.read(reinterpret_cast<char *>(p.data.data()), std::streamsize(p.data.size()));
            require(input.good(), "short matrix read");
        }
    }
    return matrices;
}

rad1_reader::rad1_reader(std::istream & stream) : input(stream), db(new index) {
    std::vector<rad1_matrix> none;
    read_catalog(input, nullptr, {}, none, db.get());
}

rad1_reader::rad1_reader(std::istream & stream, const std::string & arch) :
    input(stream), db(new index) {
    require(!arch.empty(), "missing RAD1 architecture");
    std::vector<rad1_matrix> none;
    read_catalog(input, nullptr, arch, none, db.get());
}

rad1_reader::~rad1_reader() = default;

const rad1_matrix & rad1_reader::info(const std::string & name) const {
    const auto it = db->entries.find(name);
    if (it == db->entries.end()) {
        throw std::runtime_error("missing RAD1 tensor " + name);
    }
    return db->matrices[it->second];
}

std::vector<uint8_t> rad1_reader::slice(const std::string & name, size_t plane,
                                        uint64_t byte_offset, size_t bytes) const {
    const auto & m = info(name);
    require(plane < m.planes.size(), "invalid RAD1 plane");
    const auto & p = m.planes[plane];
    require(bytes && bytes <= (128u << 20) && byte_offset <= p.bytes && bytes <= p.bytes-byte_offset,
            "invalid RAD1 plane slice");
    std::vector<uint8_t> result(bytes);
    input.seekg(std::streamoff(p.offset + byte_offset));
    input.read(reinterpret_cast<char *>(result.data()), std::streamsize(bytes));
    require(input.good(), "short RAD1 plane read");
    return result;
}

rad1_matrix rad1_reader::load(const std::string & name) const {
    auto m = info(name);
    size_t remaining = 128u << 20;
    for (const auto & p : m.planes) {
        require(p.bytes <= remaining, "RAD1 tensor exceeds 128 MiB");
        remaining -= size_t(p.bytes);
    }
    for (size_t i = 0; i < m.planes.size(); ++i) {
        auto & p = m.planes[i];
        p.data = slice(name, i, 0, size_t(p.bytes));
    }
    return m;
}

const std::string & rad1_reader::architecture() const { return db->architecture; }
const std::vector<rad1_metadata> & rad1_reader::metadata() const { return db->metadata; }
const std::vector<rad1_matrix> & rad1_reader::tensors() const { return db->matrices; }
bool rad1_reader::has_metadata(const std::string & key) const {
    const auto it = db->keys.lower_bound({key, 0});
    return it != db->keys.end() && it->first.first == key;
}
int64_t rad1_reader::integer(const std::string & key) const { return db->metadata[db->keys.at({key, 1})].integer; }
double rad1_reader::real(const std::string & key) const { return db->metadata[db->keys.at({key, 100})].real; }
std::string rad1_reader::str(const std::string & key) const { return db->metadata[db->keys.at({key, 2})].text; }
const rad1_vocab & rad1_reader::vocab() const { return db->vocab; }
const std::vector<std::string> & rad1_reader::tokens() const { return db->tokens; }
const std::vector<std::pair<uint32_t, uint32_t>> & rad1_reader::merges() const { return db->merges; }
