#!/usr/bin/env bash
# [TAG_RAD1_CPU] Optional x86-64 AVX2+FMA oracle. Run from the fork root.
set -euo pipefail
r=$(realpath "$1")
build=$(realpath "$2")
model=$3
test "$(git -C "$r" rev-parse HEAD)" = 9de96b5faed138c869a36611e8f269d229454c4c
git -C "$r" diff --exit-code HEAD -- abi core kernelcommon libquant
c++ -std=c++17 -O3 -march=native -ffp-contract=off -ffunction-sections -fdata-sections \
    -I"$r"/abi -I"$r"/core -I"$r"/libquant -I"$r"/kernelcommon -Iggml/include \
    "$r"/core/format/encoding.cpp "$r"/libquant/lq_grid.cpp "$r"/core/runtime/cputail_trellis.cpp \
    -DRAD1_QWEN38_UPSTREAM=1 tests/test-rad1-qwen38.cpp tests/rad1-qwen38.cpp \
    tests/rad1-qwen38-upstream.cpp tests/rad1-catalog.cpp -Wl,--gc-sections \
    -L"$build/bin" -Wl,-rpath,"$build/bin" -lggml -lggml-cpu -lggml-base \
    -o "$build/bin/test-rad1-qwen38-upstream"
exec "$build/bin/test-rad1-qwen38-upstream" --bench "$model"
