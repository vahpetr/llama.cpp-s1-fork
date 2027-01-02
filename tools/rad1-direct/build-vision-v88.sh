#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# [TAG_RAD1_KV_PREALLOC] Build every dependent object in a fresh tree.
set -euo pipefail
umask 077
export LC_ALL=C HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" GPU_DEVICE_ORDINAL=""
[[ $# == 5 && ( $1 == cpu || $1 == hip ) ]] || {
    echo "usage: $0 cpu|hip V85_BUILD_OR_DASH FFMPEG_SDK ROCM_PATH NEW_OUTPUT" >&2
    exit 2
}
mode=$1
v85=$2
[[ $v85 == - ]] || v85=$(realpath -e "$v85")
sdk=$(realpath -e "$3")
rocm=$(realpath -e "$4")
out=$(realpath -m "$5")
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
deploy=$root/deploy/radiance
extra=$root/vendor/radiance-models
pack=$deploy/hy41-gfx1151/pack
[[ $v85 == - ]] || (cd "$v85" && sha256sum --strict -c "$here/vision/inputs.sha256")
bash "$here/build-models.sh" --verify
mkdir "$out"
cd "$out"

# Reproduce build-models.sh --targets without invoking HIP or reusing its objects.
cp -a "$root/vendor/radiance" src
cp -a "$extra/libr3d" src/
mkdir src/s1-direct
cp "$here/driver.cpp" src/s1-direct/
patch --batch --fuzz=0 -p1 -d src/s1-direct < "$deploy/port/rad1-targets-driver.patch"
patch --batch --fuzz=0 -p1 -d src < "$deploy/port/hy41-dfly-alias.patch"
patch --batch --fuzz=0 -p1 -d src < "$deploy/port/first-pass.patch"
mv src/core/runtime/test_ds41_first.cpp .
cp "$extra"/libr4d/r4d_hsimd{.h,_kernels.cpp} src/libr4d/
patch --batch --fuzz=0 -p1 -d src < "$pack/hy41-host.patch"
python3 -IB "$pack/prepare.py"
[[ $v85 == - ]] || diff -qr src "$v85/base/model-src"
for patchfile in id-prompt.patch kv-prealloc.patch; do
    patch --batch --forward --fuzz=0 -p1 -d src < "$here/$patchfile"
done
mv src model-src

# The offline FFmpeg 8.1.3 SDK declares /opt/ffmpeg in its pkg-config files.
mkdir pkgconfig
for file in "$sdk"/lib/pkgconfig/*.pc; do
    sed "s@/opt/ffmpeg@$sdk@g" "$file" > "pkgconfig/${file##*/}"
done
export PKG_CONFIG_LIBDIR="$out/pkgconfig" PKG_CONFIG_PATH=''
if [[ $mode == hip ]]; then
    export ROCM_PATH="$rocm" HIP_PATH="$rocm" HIP_PLATFORM=amd
    export PATH="$rocm/bin:$PATH" LD_LIBRARY_PATH="$rocm/lib"
    src="$out/model-src"
    export HIPFLAGS="-ffile-prefix-map=$src=/radiance"
    cmake -G Ninja -S "$src" -B "$out" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PROJECT_radiance_INCLUDE="$here/driver.cmake" \
        -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG -ffile-prefix-map=$src=/radiance" \
        -DCMAKE_C_FLAGS_RELEASE="-O2 -DNDEBUG -ffile-prefix-map=$src=/radiance" \
        -DCMAKE_PREFIX_PATH="$rocm" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$rocm" \
        -DCMAKE_HIP_COMPILER="$rocm/llvm/bin/clang++" -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
        -DRAD_HIPCC="$rocm/bin/hipcc" -DRAD_HIP_RUNTIME="$rocm/lib/libamdhip64.so.7" \
        -DRAD_HSA_RUNTIME="$rocm/lib/libhsa-runtime64.so" \
        -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$rocm/lib -Wl,-rpath-link,$sdk/lib" \
        -DRAD_WITH_HIP=ON -DRAD_GPU_TARGETS=gfx1151 -DRAD_WITH_FFMPEG=ON -DCMAKE_DISABLE_FIND_PACKAGE_OpenSSL=ON \
        -DRAD_BUILD_TESTS=OFF -DRAD_HIP_RPATH=OFF -DRAD_FAST_LINKER=OFF -DCMAKE_SKIP_RPATH=ON
    cmake --build . --target radiance llama-rad1-direct --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
    sha256sum bin/{radiance,llama-rad1-direct} radiance_home/{architectures/qwen4exp_fp8,kernels/{libavx,libgeneric,libhalo,libref,spechub}}.so > runtime.sha256
    sha256sum -c runtime.sha256
    exit 0
fi
cmake -S model-src -B . -G Ninja -DRAD_WITH_HIP=OFF -DRAD_BUILD_TESTS=OFF \
    -DRAD_WITH_FFMPEG=ON -DCMAKE_DISABLE_FIND_PACKAGE_OpenSSL=ON -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS_RELEASE='-O1 -DNDEBUG -ffunction-sections -fdata-sections' \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$sdk/lib"
cmake --build . --target radiance --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"

# driver.cmake pulls in HIP plugins. Build only the host self-test from the same sources.
g++ -O1 -DNDEBUG -std=gnu++20 -Imodel-src/{core,abi,vendor,libquant} -Irad_include \
    -o bin/llama-rad1-direct model-src/s1-direct/driver.cpp \
    -Wl,--whole-archive core/librad_core.a -Wl,--no-whole-archive \
    -Wl,--start-group core/lib{rad_json,rad_simd,hy41_pack}.a vendor/librad_vendor_*.a \
    -Wl,--end-group -Wl,-rpath-link,"$sdk/lib" \
    $(pkg-config --libs libavformat libavcodec libavutil libswscale libswresample) -ldl -pthread
LD_LIBRARY_PATH="$sdk/lib" bin/llama-rad1-direct --self-test
sha256sum core/librad_core.a bin/{radiance,llama-rad1-direct}
