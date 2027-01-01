#pragma once

// [TAG_RAD1_LOADER] Shared synthetic RAD1 v2 fixture for both entry points.
#include <cstddef>
#include <cstdint>
#include <string>

namespace rad1_fixture {

constexpr size_t meta = 288, dir = 312, planes = 584, enc = 616, vocab = 1184;
constexpr size_t profile = vocab + 192;
constexpr size_t data_start = 2u << 20;

inline void put(std::string & bytes, size_t pos, uint64_t value, size_t width = 8) {
    for (size_t j = 0; j < width; ++j) {
        bytes.at(pos + j) = char(value >> (j * 8));
    }
}

// One expert, two slots. Three u4 codes per row take two bytes, including
// the unused high nibble, so two rows occupy four bytes, not three.
inline std::string fixture() {
    std::string b(data_start + 4096 + 4, '\0');
    b.replace(0, 4, "RAD1");
    put(b, 4, 2, 4);
    put(b, 8, b.size());
    put(b, 16, 1);
    put(b, 24, 1);
    put(b, 56, 248);
    put(b, 64, 32);
    put(b, 72, meta);
    put(b, 80, 1);
    put(b, 88, dir);
    put(b, 96, 2);
    put(b, 104, planes);
    put(b, 112, 2);
    put(b, 120, enc);
    put(b, 128, 1);
    put(b, 136, vocab);
    put(b, 144, 192);
    put(b, 152, profile);
    put(b, 160, 1);
    put(b, 168, data_start);
    put(b, 176, b.size() - data_start);
    b.replace(249, 4, "test");
    b.replace(254, 1, "a");
    b.replace(256, 1, "b");
    b.replace(258, 3, "a\nb");
    put(b, meta, 1);
    put(b, meta + 8, 2, 4);
    put(b, meta + 16, 6);
    for (size_t i = 0; i < 2; ++i) {
        const size_t row = dir + 136*i;
        const size_t base = data_start + 4096*i;
        put(b, row, 6 + 2*i);
        put(b, row + 28, 2, 4);
        put(b, row + 32, 2);
        put(b, row + 40, 3);
        put(b, row + 88, i, 4);
        put(b, row + 92, 1, 4);
        put(b, row + 96, i);
        put(b, row + 104, base);
        put(b, row + 112, 4);
        put(b, planes + 16*i, base);
        put(b, planes + 16*i + 8, 4);
        b.replace(base, 4, "ABCD");
    }
    b.replace(enc, 5, "plain");
    put(b, enc + 48, 1, 4);
    b.replace(enc + 56, 5, "codes");
    put(b, enc + 80, 19, 4);
    put(b, enc + 88, 1);
    put(b, enc + 96, 1);
    put(b, vocab, 1, 4);
    put(b, vocab + 4, 2, 4);
    put(b, vocab + 8, 1, 4);
    put(b, vocab + 12, 1, 4);
    put(b, vocab + 16, vocab + 128);
    put(b, vocab + 32, vocab + 144);
    put(b, vocab + 40, vocab + 152);
    put(b, vocab + 48, vocab + 160);
    put(b, vocab + 60, 1, 4);
    put(b, vocab + 88, 10);
    put(b, vocab + 128, 6);
    put(b, vocab + 136, 8);
    put(b, vocab + 144, 1, 1);
    put(b, vocab + 145, 3, 1);
    put(b, vocab + 156, 1, 4);
    put(b, vocab + 160, 32, 4);
    put(b, profile + 8, 0x3f800000u, 4); // layer 0, expert 0, share 1.0
    return b;
}

} // namespace rad1_fixture
