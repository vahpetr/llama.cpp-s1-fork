// [TAG_RAD1_TEXT] DIAG 0618. Patterns from Radiance 9de96b5f,
// tests/tokenizer_fixture.h and tests/tokenizer_test.cpp.
// Copyright 2026 Deadcode and the radiance contributors, Apache-2.0.
#pragma once

#include "tokenizer_bpe.h"
#include "tokenizer_regex.h"

#include <array>
#include <utility>

struct rad1_vocab;

namespace rad1_text_impl {

inline constexpr const char * qwen_split =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
inline constexpr const char * tekken_split =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

class tokenizer {
    std::unique_ptr<TokRegex> pattern;
    std::array<int32_t, 256> byte_ids;
    std::vector<std::string> pieces;
    std::vector<uint8_t> eog;
    std::vector<std::pair<int32_t, std::string>> added;
    TokTable raw;
    MergeTable ranks;
    int32_t bos;

public:
    tokenizer(const rad1_vocab & vocab, const std::vector<std::string> & tokens,
              const std::vector<std::pair<uint32_t, uint32_t>> & merges);
    std::vector<int32_t> encode(std::string_view input) const;
    bool is_eog(int32_t id) const;
    const std::string & piece(int32_t id) const;
};

std::string emit_utf8(std::string & pending, bool final);

} // namespace rad1_text_impl
