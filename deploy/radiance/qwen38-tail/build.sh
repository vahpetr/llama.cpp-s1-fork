#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Isolated CPU build for an opt-in Q38 profile. No GPU access.
set -euo pipefail
export LC_ALL=C SOURCE_DATE_EPOCH=1770000000
export HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' GPU_DEVICE_ORDINAL=''
here=$(cd "$(dirname "$0")" && pwd)
revision=9de96b5faed138c869a36611e8f269d229454c4c
if [[ $1 != --inner ]]; then
    [[ $# == 5 ]]
    src=$(realpath "$1")
    sdk=$(realpath "$2")
    cmake_dir=$(realpath "$3")
    ninja_dir=$(realpath "$4")
    test -x "$sdk/llvm/bin/clang++" && test -x "$sdk/bin/hipcc"
    test -x "$cmake_dir/cmake" && test -x "$ninja_dir/ninja"
    media=$(realpath "$5")
    [[ $media =~ ^/tmp/s1-ds41-ffmpeg\.[[:alnum:]]{8}/sdk$ ]]
    [[ $(stat -c '%u:%a' "$(dirname "$media")") == "$(id -u):700" ]]
    [[ $(sha256sum "$media/runtime.sha256" | cut -d' ' -f1) == c39af02ec589f42f134392db1715248513c07e852d9974dd3e4e96ff547c9252 ]]
    work=$(mktemp -d /tmp/s1-q38-tail.XXXXXXXX)
    echo "output=$work"
    git -C "$src" archive --prefix=src/ "$revision" | tar -xf - -C "$work"
    mkdir "$work/home" "$work/tmp"
    cp "$work"/src/{LICENSE,NOTICE} "$work/"
    (cd "$here"; sha256sum build.sh fine-tail.patch fine_tail.h test_tail.cpp test_cache.cpp) > "$work/inputs.sha256"
    # Only the compiler installation, build helpers and system libraries
    # are visible. No host sockets, models, KFD/render nodes or network.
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
        /bin/bash "$here/build.sh" --inner "$sdk" "$cmake_dir" "$ninja_dir"
fi

[[ ! -e /dev/kfd && ! -e /dev/dri && $PWD =~ ^/tmp/s1-q38-tail\.[[:alnum:]]{8}$ ]]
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
    # Restore the single diff context marker on two empty lines.
    sed 's/^$/ /' "$here/fine-tail.patch" > scheduler.patch
    echo "03e4933ff5ed724f1bb9bf3991dde858f03648bd93dfaea194e90d60db8b32c4  scheduler.patch" | sha256sum --check
    patch --directory=src --batch --fuzz=0 -p1 < scheduler.patch
    install -m 0644 "$here/fine_tail.h" src/core/sched/
    sed -e 's/full.block_size = 16;/full.block_size = 4;/' \
        -e 's/cfg.checkpoint_interval = 32;/cfg.checkpoint_interval = 256;/' \
        src/tests/kv_prefix_state_test.cpp > src/tests/q38_mem_fixture.cpp
    cat >> src/CMakeLists.txt <<'CMAKE'

foreach(t tail cache)
    add_executable(check_${t} tests/test_${t}.cpp)
    target_include_directories(check_${t} PRIVATE core abi ${CMAKE_BINARY_DIR}/rad_include)
    target_link_libraries(check_${t} PRIVATE stdc++ rad_core ${CMAKE_DL_LIBS})
    target_compile_options(check_${t} PRIVATE -O0 -UNDEBUG)
    set_target_properties(check_${t} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/verify)
endforeach()
CMAKE
    touch patched
fi
install -m 0644 "$here"/test_{tail,cache}.cpp src/tests/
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
# Same archive, same build directory, one translation unit rebuilt in B.
for arm in control candidate; do
    mode=0
    if [[ $arm == candidate ]]; then mode=1; fi
    sed -e "s/^#define RAD_Q38_FINE_TAIL 0$/#define RAD_Q38_FINE_TAIL $mode/" \
        "$here/fine_tail.h" > src/core/sched/fine_tail.h
    cp src/core/sched/fine_tail.h "$arm.h"
    ninja -C build -j 3 radiance
    install -m 0755 build/bin/radiance "$arm"
    readelf -d "$arm" | grep NEEDED > "$arm.dep"
    for lib in avcodec avformat avutil swscale swresample; do
        grep -F "[lib$lib.so." "$arm.dep"
    done
    nm -D --defined-only "$arm" | grep -w hipLaunchKernel
    [[ $(stat -c '%a:%h' "$arm") == 755:1 && $(stat -c '%s' "$arm") -lt 67108864 ]]
    ninja -C build -j 1 check_tail check_cache
    build/verify/check_tail '^q38_fine_tail_'
    build/verify/check_cache '^q38_fine_cache_'
    if [[ $arm == control ]]; then build/verify/check_tail > sched.log 2>&1 || { tail -30 sched.log; exit 1; }; fi
done
cmp control.dep candidate.dep
cmp <(sed 's/^#define RAD_Q38_FINE_TAIL 0$/#define RAD_Q38_FINE_TAIL 1/' control.h) candidate.h
if cmp -s control candidate; then echo 'candidate identical' >&2; exit 1; fi
sha256sum control candidate LICENSE NOTICE control.h candidate.h > runtime.sha256
sha256sum -c runtime.sha256
cat runtime.sha256
echo "SUCCESS output=$PWD"
