#pragma once

#include <iosfwd>

// [TAG_RAD1_CATALOG] Test-only probe. The input must be binary and seekable.
// With an output stream, emit the records in file order as TSV (byte strings
// in hex). A dump is complete only on success. Throws on malformed input.
void inspect_rad1(std::istream & input, std::ostream * dump);
