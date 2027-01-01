# RAD1 text sources

`[TAG_RAD1_VOCAB]` extends the 0618 tokenizer for the public llama API.
Load a single RAD1 v2 file with `params.vocab_only = true`. The library
checks the exact ByteLevel chain, compiles its declared split rules, and
builds immutable token tables. Supported chains cover Flash-Next, Qwen4,
Muse Glimmer, DeepSeek V4.1 Flash, Hy4.1 Flash and Mistral 5 Nano.
The [0618 probe](../../tests/rad1-text.h) uses these same sources.

The public tokenization entry point requires canonical UTF-8. Invalid or
oversized input returns `INT32_MIN`. Detokenization also returns
`INT32_MIN` for invalid buffer arguments or output larger than
`INT32_MAX` bytes. Check the sentinel before negating a short-buffer result.
Explicit GGUF split paths must match the declared part count, with a single
path for an unsplit GGUF. The split API rejects RAD1 files.
Special parsing recognizes control
tokens only when requested. Added user-defined spellings always apply.
`llama_model_chat_template` returns the stored template. Rendering the
template, chat-specific EOG adjustments and inference are separate steps.

Run `bash tests/rad1-vocab-donor.sh BUILD_DIR MODEL.rad [MODEL.rad ...]`
from the repository root with a shared Linux libllama build. The optional
comparator uses a C++20 compiler for the original scalar tokenizer. It
checks every token spelling, EOG flag and piece, both parse and BOS flags,
all detokenization flag combinations, and the complete embedded template.

## Provenance

Adapted from [Radiance 2.14.0](https://git.stilldeadco.de/radiance/radiance-ro/src/commit/9de96b5faed138c869a36611e8f269d229454c4c)
at `9de96b5faed138c869a36611e8f269d229454c4c`.
Copyright 2026 Deadcode and the radiance contributors.
Retain the [Apache-2.0 license](../../deploy/radiance/port/LICENSE)
and [NOTICE](../../deploy/radiance/port/NOTICE) in this tree.
Radiance credits llama.cpp `06938ac129e5feee1e731323e5c37dc973de5573`
for the byte alphabet, UTF-8 helpers and BPE design. Its
[MIT license](LICENSE.ggml) accompanies this adaptation.

| Sources in Radiance | Changes here |
|---|---|
| `core/text/tokenizer.cpp`, `tokenizer_util.h`, `abi/rad_format.h` | Keep ByteLevel BPE, special-token matching, per-call word caching, right-aligned digit groups and streaming UTF-8. Limit matcher size, match count and cached words. Resolve normal merge outputs once. Reject incomplete byte alphabets, malformed input and unsupported chains. |
| `tests/tokenizer_fixture.h`, `tests/tokenizer_test.cpp`, `tests/tokenizer_regex_test.cpp`, RAD1 vocabulary steps | Check each split pattern and flag before compilation. |
| `core/text/tokenizer_bpe.{h,cpp}` | Keep the ranked linear and heap algorithms. Zero-initialize inactive slots copied when a linear merge shifts the final sentinel. |
| `core/text/tokenizer_regex.{h,cpp}`, `core/util/rad_util.cpp` | Keep the pattern compiler and DFA iterator, omit unrelated entry points, reject UTF-8 surrogates and use local diagnostics. |
| `core/text/tokenizer_nfc.{h,cpp}`, `core/text/unicode_norm.{h,cpp}` | Use private UTF-8 routines from the regex scanner and a portable ASCII scan adapted from `core/util/simd.h`. |
| `core/text/tokenizer_ucd.{h,cpp}`, `core/text/unicode_norm_data.cpp` | Preserve the generated tables described below. |

All ported translation units use the private `rad1_text_impl` namespace
and local includes. The build needs C++17 and the standard library.

## Unicode data

The two sets of tables come from the Radiance revision above. The probe
includes no Oniguruma or ICU runtime code and links neither library.

- **Classification and case folding** use [`tokenizer_ucd.cpp`](tokenizer_ucd.cpp).
  Radiance generated `core/text/tokenizer_ucd.cpp` by querying Oniguruma
  6.9.10 with [`tools/gen_tokenizer_ucd.cpp`](https://git.stilldeadco.de/radiance/radiance-ro/src/commit/9de96b5faed138c869a36611e8f269d229454c4c/tools/gen_tokenizer_ucd.cpp).
  The category test in `tests/tokenizer_test.cpp` identifies Unicode 16.0.
- **NFC normalization** uses [`unicode_norm_data.cpp`](unicode_norm_data.cpp).
  Radiance documents how it generated the decomposition, composition and
  combining class tables with ICU 78.3 (Unicode 17) in
  [`core/text/unicode_norm_data.cpp`](https://git.stilldeadco.de/radiance/radiance-ro/src/commit/9de96b5faed138c869a36611e8f269d229454c4c/core/text/unicode_norm_data.cpp).

Keep the separate [Unicode License v3](LICENSE.unicode) with the Unicode
data. This notice credits Unicode, Inc. (2016–2025) and carries the SPDX
identifier `Unicode-3.0`.
