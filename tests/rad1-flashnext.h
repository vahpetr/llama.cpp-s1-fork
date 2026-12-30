// [TAG_RAD1_BLOCKS] DIAG 0614. Single-stream CPU reference for Qwen3.8 Flash-Next IQR V4.
#pragma once

#include "rad1-qwen38.h"

#include <array>
#include <string>

namespace q38 {

constexpr int vocabulary = 248320, eos_id = 248044, layers = 48;
constexpr int max_context = 2050; // only the short, dense branch of QSA

struct layer_state {
    floats convolution, recurrent, keys, values;
    std::vector<uint16_t> routed;
    uint64_t routes = 0;
};

template<typename Code>
struct packed_rows {
    std::vector<Code> codes;
    floats scales;
    size_t size() const { return sizeof(Code)*codes.size() + 4*scales.size(); }
};

using head_cache = packed_rows<int8_t>;
using mixer_cache = std::array<packed_rows<uint16_t>, 2>;

struct session {
    const rad1_reader & reader;
#ifdef RAD1_FLASHNEXT_HIP
    // [TAG_RAD1_GPU] Last row after each block, only in the HIP comparator.
    std::vector<floats> checkpoints;
#endif
    std::vector<int> tokens;
    std::vector<layer_state> state;
    std::vector<std::unique_ptr<weights>> cache;
    std::unique_ptr<head_cache> lm;
    std::vector<mixer_cache> mixers;
    floats ple;
    uint64_t route_hash = 0;
    uint64_t cache_bytes = 0;
    double head_seconds = 0;
    double head_pack_seconds = 0;
    double mixer_seconds = 0;
    double mixer_pack_seconds = 0;
    double packed_seconds = 0;
    explicit session(const rad1_reader & r, int depth, bool cache_trunk = false,
                     bool cache_head = false, bool cache_hc = false);
    size_t mixer_bytes() const;
    // One contiguous chunk, with logits (or residual for a partial stack) on its last token.
    floats forward(const std::vector<int> & ids, bool trace);
    bool same_state(const session & other) const;
};

#ifdef RAD1_FLASHNEXT_HIP
void validate_plain(const rad1_matrix & m, std::initializer_list<uint64_t> dims);
void validate_affine(const rad1_matrix & m, std::initializer_list<uint64_t> dims,
                     uint32_t type, size_t group, bool rotate);
floats ple_row(const rad1_reader & reader, const std::vector<int> & ids, size_t pos);
head_cache head_tile(const rad1_reader & reader, size_t start, size_t n);
#endif

void check_model(const rad1_reader & reader);
void check_protected(const rad1_reader & reader);
int greedy(const floats & logits, size_t valid);
void flashnext_fixture();
std::string piece(const std::string & token);
uint64_t fingerprint(const floats & v);

} // namespace q38
