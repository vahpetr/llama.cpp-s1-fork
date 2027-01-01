#!/usr/bin/env bash
# [TAG_RAD1_VOCAB] Offline differential test, separate from the C++17 library.
# bash tests/rad1-vocab-donor.sh BUILD_DIR MODEL.rad [MODEL.rad ...]
set -euo pipefail
test "$#" -ge 2 || { echo "usage: $0 BUILD_DIR MODEL.rad [MODEL.rad ...]" >&2; exit 2; }
root=$(realpath "$(dirname "$0")/..")
build=$(realpath "$1")
shift
donor="$root/vendor/radiance"
test -f "$build/bin/libllama.so" || { echo "expected a shared Linux libllama build" >&2; exit 2; }
work=$(mktemp -d "$build/rad1-vocab-donor.XXXXXXXX")
echo "Building scalar tokenizer in $work"
base=(-std=c++20 -O1 -ffunction-sections -fdata-sections -fvisibility=hidden -pthread
      -I"$donor/abi" -I"$donor/core" -I"$donor/vendor")
compiler="${CXX:-c++}"
for unit in core/text/{tokenizer,tokenizer_bpe,tokenizer_nfc,tokenizer_regex,tokenizer_ucd,unicode_norm,unicode_norm_data,tokenizer_json,tokenizer_grapheme,tokenizer_grapheme_ucd} \
            core/util/{rad_util,simd} vendor/llama/src/{unicode,unicode-data}; do
    "$compiler" "${base[@]}" -c "$donor/$unit.cpp" -o "$work/${unit##*/}.o"
done
"$compiler" "${base[@]}" -DRAD_SIMD_LEVEL=0 -c "$donor/core/util/simd_kernels.cpp" -o "$work/scalar.o"
"$compiler" "${base[@]}" -I"$root/include" -I"$root/ggml/include" \
    "$root/tests/rad1-vocab-donor.cpp" "$work"/*.o -Wl,--gc-sections \
    -Wl,-rpath,"$build/bin" "$build/bin/libllama.so" -o "$work/compare"
"$work/compare" "$@"
