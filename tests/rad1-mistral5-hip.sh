#!/usr/bin/env bash
# [TAG_RAD1_CPU] Build only. An explicit "-" in place of the pinned checkout
# builds an independent test against the native CPU implementation.
set -euo pipefail
test "$#" = 3 || { echo "usage: $0 ROCM_SDK RADIANCE_SOURCE_OR_DASH BUILD" >&2; exit 2; }
sdk=$(realpath "$1")
out=$(realpath "$3/bin")
r=$2
if [[ $r != - ]]; then r=$(realpath "$r"); fi
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
base=(-O3 -std=c++17 -ffp-contract=off -ffunction-sections -fdata-sections)
hip=("$sdk/llvm/bin/clang++" -x hip --offload-arch=gfx1151 --rocm-path="$sdk" --hip-path="$sdk"
     --hip-device-lib-path="$sdk/amdgcn/bitcode" -I"$sdk/include" "${base[@]}")
defs=()
name=test-rad1-mistral5-hip-native
if [[ $r != - ]]; then
    rev=9de96b5faed138c869a36611e8f269d229454c4c
    test "$(git -C "$r" rev-parse HEAD)" = "$rev"
    git -C "$r" diff --exit-code "$rev" -- abi kernelcommon libhalo
    inc=(-I"$r" -I"$r/abi" -I"$r/libhalo" -I"$r/kernelcommon")
    for src in halo_quant_act_fp8 halo_gemm_fp8a8; do
        "${hip[@]}" "${inc[@]}" -c "$r/libhalo/$src.hip" -o "$tmp/$src.o"
    done
    for src in halo_rows halo_fp8_layout; do
        c++ "${base[@]}" "${inc[@]}" -I"$sdk/include" -D__HIP_PLATFORM_AMD__=1 \
            -c "$r/libhalo/$src.cpp" -o "$tmp/$src.o"
    done
    defs=(-DRAD1_M5_HALO -I"$r/abi")
    name=test-rad1-mistral5-hip
fi
"${hip[@]}" "${defs[@]}" -c tests/rad1-mistral5-hip.hip -o "$tmp/bench.o"
c++ "${base[@]}" -Wl,--gc-sections tests/rad1-mistral5.cpp tests/rad1-catalog.cpp \
    "$tmp"/*.o -Wl,-rpath-link,"$sdk/lib" "$sdk/lib/libamdhip64.so.7" -o "$tmp/bench"
install -m 755 "$tmp/bench" "$out/$name"
sha256sum "$out/$name"
