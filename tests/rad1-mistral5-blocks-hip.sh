#!/usr/bin/env bash
# [TAG_RAD1_GPU] DIAG 0615. Offline compile, no device access or donor tree.
# bash tests/rad1-mistral5-blocks-hip.sh ROCM_SDK SHARED_CPU_BUILD
set -euo pipefail
test "$#" = 2 || { echo "usage: $0 ROCM_SDK SHARED_CPU_BUILD" >&2; exit 2; }
sdk=$(realpath "$1")
out=$(realpath "$2/bin")
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
base=(-O3 -std=c++17 -ffp-contract=off -DRAD1_M5_GPU -Iggml/include)
"$sdk/llvm/bin/clang++" -x hip --offload-arch=gfx1151 --rocm-path="$sdk" --hip-path="$sdk" \
    --hip-device-lib-path="$sdk/amdgcn/bitcode" -I"$sdk/include" "${base[@]}" \
    -c tests/rad1-mistral5-blocks-hip.hip -o "$tmp/gpu.o"
# [TAG_RAD1_TEXT] DIAG 0618. CPU-only tokenizer, same sources as test-rad1-text.
c++ "${base[@]}" tests/rad1-{mistral5-blocks,catalog,text}.cpp "$tmp/gpu.o" \
    tests/rad1-text/{tokenizer,tokenizer_bpe,tokenizer_nfc,tokenizer_regex,tokenizer_ucd,unicode_norm,unicode_norm_data}.cpp \
    -L"$out" -Wl,-rpath-link,"$out" -Wl,-rpath-link,"$sdk/lib" \
    -lggml -lggml-cpu -lggml-base "$sdk/lib/libamdhip64.so.7" -o "$tmp/test"
install -m 755 "$tmp/test" "$out/test-rad1-mistral5-blocks-hip"
sha256sum "$out/test-rad1-mistral5-blocks-hip"
