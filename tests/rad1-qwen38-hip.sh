#!/usr/bin/env bash
# [TAG_RAD1_CPU] Offline gfx1151 build. "-" builds without any donor sources.
set -euo pipefail
test "$#" = 3 || { echo "usage: $0 ROCM_SDK RADIANCE_SOURCE_OR_DASH BUILD" >&2; exit 2; }
sdk=$(realpath "$1")
r=$2
if [[ $r != - ]]; then r=$(realpath "$r"); fi
out=$(realpath "$3/bin")
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
base=(-O3 -ffp-contract=off -ffunction-sections -fdata-sections)
hip=("$sdk/llvm/bin/clang++" -x hip --offload-arch=gfx1151 --rocm-path="$sdk" --hip-path="$sdk"
     -I"$sdk/include" --hip-device-lib-path="$sdk/amdgcn/bitcode" -std=c++20 "${base[@]}")
"${hip[@]}" -c tests/rad1-qwen38.hip -o "$tmp/kernels.o"
name=test-rad1-qwen38-hip-native
defs=()
if [[ $r != - ]]; then
    rev=9de96b5faed138c869a36611e8f269d229454c4c
    test "$(git -C "$r" rev-parse HEAD)" = "$rev"
    git -C "$r" diff --exit-code "$rev" -- abi kernelcommon libhalo
    inc=(-I"$r" -I"$r/abi" -I"$r/libhalo" -I"$r/kernelcommon")
    "${hip[@]}" "${inc[@]}" -c tests/rad1-qwen38-donor.hip -o "$tmp/dn.o"
    "${hip[@]}" "${inc[@]}" -DQ38_DONOR_GU -c tests/rad1-qwen38-donor.hip -o "$tmp/gu.o"
    name=test-rad1-qwen38-hip
    defs=(-DQ38_HALO)
fi
c++ "${base[@]}" -std=c++17 -I"$sdk/include" -D__HIP_PLATFORM_AMD__=1 "${defs[@]}" \
    tests/rad1-qwen38.cpp tests/rad1-qwen38-hip.cpp tests/rad1-catalog.cpp \
    "$tmp"/*.o -Wl,--gc-sections -Wl,-rpath-link,"$sdk/lib" "$sdk/lib/libamdhip64.so.7" -o "$tmp/bench"
install -m 755 "$tmp/bench" "$out/$name"
sha256sum "$out/$name"
