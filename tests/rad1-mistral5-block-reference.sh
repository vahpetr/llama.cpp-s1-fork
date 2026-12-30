#!/usr/bin/env bash
# [TAG_RAD1_BLOCKS] Optional, offline libref parity. Use a matching shared GGML build.
# bash tests/rad1-mistral5-block-reference.sh RADIANCE_SOURCE GGML_BUILD [OPTIONS] [MODEL.rad [IDS [COUNT [DEPTH]]]]
set -euo pipefail
test "$#" -ge 2 || { echo "usage: $0 RADIANCE_SOURCE GGML_BUILD [OPTIONS] [MODEL.rad [IDS [COUNT [DEPTH]]]]" >&2; exit 2; }
r=$(realpath "$1")
lib=$(realpath "$2/bin")
shift 2
options=()
while [[ ${1:-} == --* ]]; do
    options+=("$1")
    shift
done
if (( $# )); then
    model=$(realpath "$1")
    shift
    set -- "$model" "$@"
fi
set -- "${options[@]}" "$@"
cd "$(dirname "$0")/.."
rev=9de96b5faed138c869a36611e8f269d229454c4c
test "$(git -C "$r" rev-parse HEAD)" = "$rev"
git -C "$r" diff --exit-code "$rev" -- abi libref
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
compiler=${CXX:-c++}
base=(-std=c++17 -O3 -ffp-contract=off -ffunction-sections -fdata-sections -I"$r/abi" -I"$r/libref")
for src in ref_quant ref_gemm ref_wres ref_gdp ref_sdsa ref_glm ref_elementwise ref_ernie_dsa ref_moe; do
    "$compiler" "${base[@]}" -c "$r/libref/$src.cpp" -o "$tmp/$src.o"
done
"$compiler" "${base[@]}" -DRAD1_M5_BLOCK_REFERENCE -Iggml/include \
    tests/test-rad1-mistral5-blocks.cpp tests/rad1-mistral5-blocks.cpp tests/rad1-catalog.cpp \
    "$tmp"/*.o -Wl,--gc-sections -L"$lib" -Wl,-rpath,"$lib" -lggml -lggml-cpu -lggml-base \
    -o "$tmp/compare"
"$tmp/compare"
if (( $# )); then "$tmp/compare" "$@"; fi
