#pragma once

#include <cstdint>
#include <iosfwd>
#include <string>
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
};

struct rad1_matrix {
    std::string name, scheme, transform, quant, options;
    int32_t layer, expert, slot;
    uint64_t rows, cols;
    uint32_t enc;
    std::vector<rad1_plane> planes;
};

// Read exactly the requested matrices in caller order, up to 128 MiB in total.
// The caller must additionally check the shape and recipe required by its kernel.
std::vector<rad1_matrix> load_rad1(std::istream & input, const std::string & arch,
                                   const std::vector<std::string> & names);
