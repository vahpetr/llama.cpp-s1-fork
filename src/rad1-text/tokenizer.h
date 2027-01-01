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

// [TAG_RAD1_VOCAB] o200k from Radiance tests/tokenizer_regex_test.cpp and
// the three ordered Split rows declared by DeepSeek V4.1 and Hy4.1.
inline constexpr const char * muse_split =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
inline constexpr const char * digits_split = "\\p{N}{1,3}";
inline constexpr const char * cjk_split = "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+";
inline constexpr const char * deepseek_split =
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_\x60{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";

class tokenizer {
    struct matcher;
    std::unique_ptr<matcher> specials;
    std::vector<std::unique_ptr<TokRegex>> patterns;
    std::array<int32_t, 256> byte_ids;
    std::vector<std::string> pieces;
    std::vector<uint8_t> eog;
    std::vector<uint8_t> types;
    TokTable raw;
    MergeTable ranks;
    int32_t bos;
    bool add_bos, ignore_merges, nfc, tekken;

public:
    tokenizer(const rad1_vocab & vocab, const std::vector<std::string> & tokens,
              const std::vector<std::pair<uint32_t, uint32_t>> & merges);
    ~tokenizer();
    std::vector<int32_t> encode(std::string_view input, bool add_special = true, bool parse_special = false) const;
    bool is_eog(int32_t id) const;
    const std::string & piece(int32_t id) const;
};

std::string emit_utf8(std::string & pending, bool final);

} // namespace rad1_text_impl
