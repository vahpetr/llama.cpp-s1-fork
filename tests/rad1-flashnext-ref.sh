#!/usr/bin/env bash
# [TAG_RAD1_BLOCKS] DIAG 0614. Offline operation oracle, run from the fork root.
# bash tests/rad1-flashnext-ref.sh RADIANCE BUILD --layers 4 --ids 9419,0 MODEL.rad
set -euo pipefail
r=$(realpath "$1")
build=$(realpath "$2")
shift 2
test "$(git -C "$r" rev-parse HEAD)" = 9de96b5faed138c869a36611e8f269d229454c4c
git -C "$r" diff --exit-code HEAD -- abi core libref kernelcommon libquant
c++ -std=c++17 -O3 -march=native -ffp-contract=off -ffunction-sections -fdata-sections \
    -I"$r"/abi -I"$r"/core -I"$r"/libref -I"$r"/libquant -I"$r"/kernelcommon -Iggml/include \
    -DRAD1_FLASHNEXT_REF=1 -DRAD1_QWEN38_UPSTREAM=1 \
    "$r"/core/format/encoding.cpp "$r"/libquant/lq_grid.cpp \
    "$r"/libref/ref_{attn,moe,hc,gdn,ple,ngram,gemm,quant}.cpp \
    tests/{test-rad1-flashnext,rad1-flashnext,rad1-qwen38,rad1-qwen38-upstream,rad1-catalog}.cpp \
    -Wl,--gc-sections -L"$build/bin" -Wl,-rpath,"$build/bin" -lggml -lggml-cpu -lggml-base \
    -o "$build/bin/test-rad1-flashnext-ref"
exec "$build/bin/test-rad1-flashnext-ref" "$@"
