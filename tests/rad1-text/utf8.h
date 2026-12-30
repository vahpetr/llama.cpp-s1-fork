// [TAG_RAD1_TEXT] DIAG 0618. Adapted from Radiance 9de96b5f.
// Copyright 2026 Deadcode and the radiance contributors, Apache-2.0.
// Private scalar helpers from core/util/simd.h and core/text/tokenizer_regex.cpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace rad1_text_impl {

inline size_t first_non_ascii(const char* p, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        if (w & 0x8080808080808080ull) break;
    }
    for (; i < n; ++i)
        if ((unsigned char)p[i] >= 0x80) return i;
    return n;
}

/* Decode one codepoint of canonical UTF-8, bounded by `avail` bytes remaining. */
inline uint32_t decode_canon(const uint8_t* p, size_t avail, uint32_t* len) {
    if (avail == 0) { *len = 0; return 0xFFFDu; }
    const uint32_t b = p[0];
    if (b < 0x80) { *len = 1; return b; }
    if (b < 0xE0) {
        if (avail < 2) { *len = 1; return 0xFFFDu; }
        *len = 2;
        return ((b & 0x1F) << 6) | (p[1] & 0x3F);
    }
    if (b < 0xF0) {
        if (avail < 3) { *len = 1; return 0xFFFDu; }
        *len = 3;
        return ((b & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F);
    }
    if (avail < 4) { *len = 1; return 0xFFFDu; }
    *len = 4;
    return ((b & 0x07) << 18) | ((p[1] & 0x3F) << 12) | ((p[2] & 0x3F) << 6) | (p[3] & 0x3F);
}

inline void append_utf8(std::string & out, uint32_t c) {
    if (c < 0x80) { out += (char)c; return; }
    if (c < 0x800) { out += (char)(0xC0 | (c >> 6)); out += (char)(0x80 | (c & 0x3F)); return; }
    if (c < 0x10000) {
        out += (char)(0xE0 | (c >> 12));
        out += (char)(0x80 | ((c >> 6) & 0x3F));
        out += (char)(0x80 | (c & 0x3F));
        return;
    }
    out += (char)(0xF0 | (c >> 18));
    out += (char)(0x80 | ((c >> 12) & 0x3F));
    out += (char)(0x80 | ((c >> 6) & 0x3F));
    out += (char)(0x80 | (c & 0x3F));
}

} // namespace rad1_text_impl
