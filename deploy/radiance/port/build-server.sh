#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# [TAG_S1_DS41_RAD] Compile the DS41 first-pass server with FFmpeg, no GPU access.
set -euo pipefail
export LC_ALL=C SOURCE_DATE_EPOCH=1770000000
export HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' GPU_DEVICE_ORDINAL=''
here=$(cd "$(dirname "$0")" && pwd)
revision=9de96b5faed138c869a36611e8f269d229454c4c
if [[ ${1:-} != --inner ]]; then
    [[ $# == 5 ]] || { echo "usage: $0 RADIANCE_CHECKOUT ROCM_SDK CMAKE_BIN_DIR NINJA_BIN_DIR FFMPEG_SDK" >&2; exit 2; }
    src=$(realpath "$1")
    sdk=$(realpath "$2")
    cmake_dir=$(realpath "$3")
    ninja_dir=$(realpath "$4")
    media=$(realpath "$5")
    [[ $media =~ ^/tmp/s1-ds41-ffmpeg\.[[:alnum:]]{8}/sdk$ ]]
    test -x "$sdk/llvm/bin/clang++" && test -x "$sdk/bin/hipcc"
    test -x "$cmake_dir/cmake" && test -x "$ninja_dir/ninja"
    work=$(mktemp -d /tmp/s1-ds41-rad.XXXXXXXX)
    echo "output=$work"
    git -C "$src" archive --prefix=src/ "$revision" | tar -xf - -C "$work"
    mkdir "$work/home" "$work/tmp"
    cp "$work"/src/{LICENSE,NOTICE} "$work/"
    (cd "$work/src" && git apply --no-index "$here/first-pass.patch")
    cmake_root=$(dirname "$cmake_dir")
    extra=(--ro-bind "$media" /opt/ffmpeg)
    for dir in "$cmake_root" "$ninja_dir" "$sdk" "$here"; do
        [[ $dir != / && $dir != /home && $dir != "$HOME" ]]
        if [[ $dir != /usr && $dir != /usr/* ]]; then extra+=(--ro-bind "$dir" "$dir"); fi
    done
    exec bwrap --die-with-parent --new-session --unshare-all --clearenv \
        --setenv PATH /usr/bin:/bin \
        --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
        --ro-bind /etc/ld.so.cache /etc/ld.so.cache --ro-bind /etc/alternatives /etc/alternatives \
        --ro-bind /etc/os-release /etc/os-release --dev /dev --proc /proc \
        "${extra[@]}" --bind "$work" "$work" --chdir "$work" \
        /bin/bash "$here/build-server.sh" --inner "$sdk" "$cmake_dir" "$ninja_dir"
fi

[[ ! -e /dev/kfd && ! -e /dev/dri && $PWD =~ ^/tmp/s1-ds41-rad\.[[:alnum:]]{8}$ ]]
export HOME="$PWD/home" TMPDIR="$PWD/tmp" ROCM_PATH="$2" HIP_PATH="$2" HIP_PLATFORM=amd
export PATH="$3:$4:$ROCM_PATH/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$ROCM_PATH/lib"
sdk=$ROCM_PATH
export PKG_CONFIG_PATH=/opt/ffmpeg/lib/pkgconfig
(cd /opt/ffmpeg/lib; sha256sum --check ../runtime.sha256)
g++ -std=c++20 -O1 -UNDEBUG -Isrc/core/runtime -Isrc/abi -Isrc/core -Isrc/vendor src/core/runtime/test_ds41_first.cpp -o tests
./tests
cmake --version | head -1
ninja --version
"$sdk/llvm/bin/clang++" --version | head -2

if [[ ! -f configured ]]; then
    cmake -G Ninja -S src -B build -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG -ffile-prefix-map=$PWD=/build" \
        -DCMAKE_C_FLAGS_RELEASE="-O2 -DNDEBUG -ffile-prefix-map=$PWD=/build" \
        -DCMAKE_PREFIX_PATH="$sdk" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$sdk" \
        -DCMAKE_HIP_COMPILER="$sdk/llvm/bin/clang++" -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
        -DRAD_HIPCC="$sdk/bin/hipcc" -DRAD_HIP_RUNTIME="$sdk/lib/libamdhip64.so.7" \
        -DRAD_HSA_RUNTIME="$sdk/lib/libhsa-runtime64.so" \
        -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$sdk/lib,-rpath-link,/opt/ffmpeg/lib" \
        -DRAD_WITH_HIP=ON -DRAD_GPU_TARGETS=gfx1151 -DRAD_WITH_FFMPEG=ON \
        -DRAD_BUILD_TESTS=OFF -DRAD_HIP_RPATH=OFF -DRAD_FAST_LINKER=OFF -DCMAKE_SKIP_RPATH=ON
    touch configured
fi
ninja -C build -j 3 radiance
install -m 0755 build/bin/radiance radiance-ds41
readelf -d radiance-ds41 | grep NEEDED
for lib in avcodec avformat avutil swscale swresample; do
    readelf -d radiance-ds41 | grep -F "[lib$lib.so."
done
nm -D --defined-only radiance-ds41 | grep -w hipLaunchKernel
sha256sum radiance-ds41 LICENSE NOTICE > runtime.sha256
sha256sum -c runtime.sha256
cat runtime.sha256
echo "SUCCESS output=$PWD"
