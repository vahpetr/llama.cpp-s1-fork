#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Compile the optional Hy4.1 CPU packing path with FFmpeg, no GPU access.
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
    [[ $(stat -c '%u:%a' "$(dirname "$media")") == "$(id -u):700" ]]
    [[ $(sha256sum "$media/runtime.sha256" | cut -d' ' -f1) == c39af02ec589f42f134392db1715248513c07e852d9974dd3e4e96ff547c9252 ]]
    test -x "$sdk/llvm/bin/clang++" && test -x "$sdk/bin/hipcc"
    test -x "$cmake_dir/cmake" && test -x "$ninja_dir/ninja"
    work=$(mktemp -d /tmp/s1-hy-pack.XXXXXXXX)
    echo "output=$work"
    git -C "$src" archive --prefix=src/ "$revision" | tar -xf - -C "$work"
    mkdir "$work/home" "$work/tmp"
    cp "$work"/src/{LICENSE,NOTICE} "$work/"
    (cd "$work/src" && git apply --no-index "$here/hy41-host.patch")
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

[[ ! -e /dev/kfd && ! -e /dev/dri && $PWD =~ ^/tmp/s1-hy-pack\.[[:alnum:]]{8}$ ]]
export HOME="$PWD/home" TMPDIR="$PWD/tmp" ROCM_PATH="$2" HIP_PATH="$2" HIP_PLATFORM=amd
export PATH="$3:$4:$ROCM_PATH/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$ROCM_PATH/lib"
sdk=$ROCM_PATH
export PKG_CONFIG_PATH=/opt/ffmpeg/lib/pkgconfig
(cd /opt/ffmpeg/lib; sha256sum --check ../runtime.sha256)
export LD_LIBRARY_PATH="$sdk/lib:/opt/ffmpeg/lib"
cmake --version | head -1
ninja --version
"$sdk/llvm/bin/clang++" --version | head -2

if [[ ! -f patched ]]; then
    python3 -IB "$here/prepare.py"
    [[ $(sha256sum src/libhalo/hy41_layout.h | cut -d' ' -f1) == d09c55c5436718ec6f1ec5ec60bc8d64a8a1f57e6227eee03a4ffc62d0bc7b63 ]]
    [[ $(sha256sum src/libhalo/hy41_layout.cpp | cut -d' ' -f1) == 15fbb643cbad47b3907f0fa3ffa5537ebdbf0fb39e8c298ccfce4e1c2332ae37 ]]
    touch patched
fi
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
install -m 0755 build/bin/radiance radiance-t2
readelf -d radiance-t2 | grep NEEDED > deps.txt
for lib in avcodec avformat avutil swscale swresample; do
    grep -F "[lib$lib.so." deps.txt
done
nm -D --defined-only radiance-t2 > dynamic.txt
grep -w hipLaunchKernel dynamic.txt
if grep -E 'r4d_hsimd_|hy41_rad_' dynamic.txt; then exit 1; fi
nm radiance-t2 | grep -w hy41_rad_relayout_moe_iqr
[[ $(stat -c '%a:%h' radiance-t2) == 755:1 && $(stat -c '%s' radiance-t2) -lt 67108864 ]]
sha256sum radiance-t2 LICENSE NOTICE src/core/hy41_fast.h src/libhalo/hy41_layout.* > runtime.sha256
sha256sum --check runtime.sha256
cat runtime.sha256
echo "SUCCESS work=$PWD"
