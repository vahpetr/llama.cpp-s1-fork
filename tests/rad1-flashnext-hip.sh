#!/usr/bin/env bash
# [TAG_RAD1_GPU] DIAG 0615. Offline gfx1151 build with the fork's CPU GGML.
set -euo pipefail
test "$#" = 2 || { echo "usage: $0 ROCM_SDK BUILD" >&2; exit 2; }
sdk=$(realpath "$1")
out=$(realpath "$2/bin")
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
base=(-O3 -ffp-contract=off -fno-fast-math -DRAD1_FLASHNEXT_HIP=1 -Iggml/include -Wall -Wextra)
"$sdk/llvm/bin/clang++" -x hip --offload-arch=gfx1151 --rocm-path="$sdk" --hip-path="$sdk" \
    -I"$sdk/include" --hip-device-lib-path="$sdk/amdgcn/bitcode" -std=c++20 "${base[@]}" \
    -c tests/rad1-flashnext-hip.hip -o "$tmp/kernels.o"
# [TAG_RAD1_TEXT] DIAG 0618. CPU-only tokenizer, same sources as test-rad1-text.
c++ -std=c++17 "${base[@]}" tests/rad1-{flashnext,catalog,qwen38,text}.cpp "$tmp/kernels.o" \
    tests/rad1-text/{tokenizer,tokenizer_bpe,tokenizer_nfc,tokenizer_regex,tokenizer_ucd,unicode_norm,unicode_norm_data}.cpp \
    -L"$out" -Wl,-rpath-link,"$out" -lggml -lggml-cpu -lggml-base \
    -Wl,-rpath-link,"$sdk/lib" "$sdk/lib/libamdhip64.so.7" -o "$tmp/bench"
install -m 755 "$tmp/bench" "$out/test-rad1-flashnext-hip"
sha256sum "$out/test-rad1-flashnext-hip"
