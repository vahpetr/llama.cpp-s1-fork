#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# [TAG_RAD1_RDNA] Cross-compile the kernel pair. Never open the host GPU or replace a live runtime.
set -euo pipefail
[[ $# == 3 ]] || { echo "usage: $0 ROCM_PATH NEW_BUILD_DIR gfx1150|gfx1151|gfx1152|gfx1200|gfx1201" >&2; exit 2; }
sdk=$(realpath -e "$1")
out=$(realpath -m "$2")
arch=$3
case "$arch" in
    gfx115[012]) plugin=libhalo ;;
    gfx120[01]) plugin=libr4d ;;
    *) echo "Unsupported RDNA target: $arch" >&2; exit 2 ;;
esac
root=$(cd "$(dirname "$0")/../.." && pwd)
addon=$root/vendor/radiance-rdna
cmake=${CMAKE_COMMAND:-cmake}
export HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' GPU_DEVICE_ORDINAL=''
export ROCM_PATH="$sdk" HIP_PATH="$sdk" HIP_PLATFORM=amd
export PATH="$sdk/bin:$PATH" LD_LIBRARY_PATH="$sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
bash "$root/tools/rad1-direct/build-models.sh" --verify
(
    cd "$addon/extra"
    test -z "$(find . -type l -print -quit)"
    find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | cmp - ../SHA256SUMS
)
mkdir -p "$(dirname "$out")"
mkdir "$out"
src=$out/src
mkdir "$src"; cp -a "$root/vendor/radiance/." "$src/"
cp -a "$root/vendor/radiance-models"/libr{3,4}d "$src/"
if [[ $plugin == libr4d ]]; then
    cp -a "$addon/extra/." "$src/"
    # The donor hard-codes gfx1201 in RadPluginInfo even for a gfx1200 build.
    rows=$src/libr4d/r4d_rows.cpp
    [[ $(grep -cx '    "gfx1201",' "$rows") == 1 ]]
    sed -i -e "s/the RDNA4 (gfx1201)/the RDNA4 ($arch)/" -e "s/^    \"gfx1201\",$/    \"$arch\",/" "$rows"
fi
"$cmake" -G Ninja -S "$src" -B "$out/build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$sdk" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$sdk" \
  -DCMAKE_HIP_COMPILER="$sdk/llvm/bin/clang++" -DCMAKE_HIP_ARCHITECTURES="$arch" \
  -DRAD_HIPCC="$sdk/bin/hipcc" -DRAD_HIP_RUNTIME="$sdk/lib/libamdhip64.so.7" \
  -DRAD_HSA_RUNTIME="$sdk/lib/libhsa-runtime64.so" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$sdk/lib" \
  -DRAD_WITH_HIP=ON -DRAD_GPU_TARGETS="$arch" -DRAD_WITH_FFMPEG=OFF \
  -DRAD_BUILD_TESTS=OFF -DRAD_HIP_RPATH=OFF -DRAD_FAST_LINKER=OFF -DCMAKE_SKIP_RPATH=ON
"$cmake" --build "$out/build" --target "$plugin" libgeneric --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
cd "$out/build/radiance_home/kernels"
bash "$root/tools/rad1-direct/test-rdna.sh" "$sdk" "$PWD" "$arch"
cp "$addon/LICENSE" "$addon/NOTICE" "$out/"
sha256sum "$plugin.so" libgeneric.so > "$out/$arch.sha256"
sha256sum -c "$out/$arch.sha256"
