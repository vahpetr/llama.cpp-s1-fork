#!/usr/bin/env bash
# [TAG_RAD1_CPU] Offline single-thread comparison. Run under taskset on an AVX-512 host.
# bash tests/rad1-mistral5-reference.sh RADIANCE_SOURCE GGML_BUILD MODEL.rad
set -euo pipefail
test "$#" = 3 || { echo "usage: $0 RADIANCE_SOURCE GGML_BUILD MODEL.rad" >&2; exit 2; }
r=$(realpath "$1")
lib=$(realpath "$2/bin")
model=$(realpath "$3")
cd "$(dirname "$0")/.."
rev=9de96b5faed138c869a36611e8f269d229454c4c
test "$(git -C "$r" rev-parse HEAD)" = "$rev"
git -C "$r" diff --exit-code "$rev" -- abi libref libavx
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
compiler=${CXX:-c++}
base=(-std=c++17 -O3 -ffunction-sections -fdata-sections -I"$r/abi" -I"$r/libref" -I"$r/libavx")
# libref/CMakeLists.txt, libavx/CMakeLists.txt. No OpenMP, no plugin initialization.
for src in ref_quant ref_gemm; do
    "$compiler" "${base[@]}" -ffp-contract=off -c "$r/libref/$src.cpp" -o "$tmp/$src.o"
done
"$compiler" "${base[@]}" -c "$r/libavx/avx_dispatch.cpp" -o "$tmp/avx_dispatch.o"
for src in avx_quant avx_gemm avx_gemm_tile avx_trellis avx_support avx_planes; do
    mode=fast
    if [[ $src == avx_trellis ]]; then mode=off; fi
    "$compiler" "${base[@]}" -ffp-contract="$mode" -fno-math-errno \
        -DAVX_LEVEL=3 -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx2 -mfma -mf16c \
        -c "$r/libavx/$src.cpp" -o "$tmp/$src.o"
done
"$compiler" "${base[@]}" -ffp-contract=off -DRAD1_M5_REFERENCE -Iggml/include \
    tests/test-rad1-mistral5.cpp tests/rad1-mistral5.cpp tests/rad1-catalog.cpp \
    "$tmp"/*.o -Wl,--gc-sections -L"$lib" -Wl,-rpath,"$lib" -lggml -lggml-cpu -lggml-base \
    -o "$tmp/compare"
"$tmp/compare"
"$tmp/compare" "$model"
