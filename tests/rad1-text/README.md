# RAD1 text sources

The 0630 library implementation is in [src/rad1-text](../../src/rad1-text).
Forwarding files here preserve the standalone 0618 build commands.

`[TAG_RAD1_TEXT]` DIAG 0618 implements the plain UTF-8 input and output
of the Flash-Next and Mistral 5 Nano block tests. The wrapper in
[`../rad1-text.h`](../rad1-text.h) accepts an already validated reader.
It builds immutable tables once. Each response owns its partial UTF-8
sequence. Input uses the declared BOS rule and disables control parsing.
Chat rendering, stop strings and request caching are outside this probe.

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
| `core/text/tokenizer.cpp`, `tokenizer_util.h`, `abi/rad_format.h` | Keep ByteLevel BPE, literal user-defined additions, right-aligned digit groups and streaming UTF-8. Resolve normal merge outputs once. Reject incomplete byte alphabets, malformed input, unsupported chains and invalid IDs. |
| `tests/tokenizer_fixture.h`, `tests/tokenizer_test.cpp` | Check both split patterns exactly before compilation. |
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
