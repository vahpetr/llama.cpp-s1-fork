#!/usr/bin/env bash
# [TAG_RAD1_DIRECT] Build in a separate CMake project. The upstream engine
# exports HIP symbols and vendors a different snapshot of llama.cpp.
set -euo pipefail
umask 022
if [[ $# != 2 && $# != 3 ]]; then
    echo "usage: $0 ROCM_PATH BUILD_DIR [CONTROL_SOURCE_DIR]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
sdk=$(realpath "$1")
src=$(realpath "${3:-$here/../../vendor/radiance}")
out=$(realpath -m "$2")
cmake=${CMAKE_COMMAND:-cmake}
export HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' GPU_DEVICE_ORDINAL=''
export ROCM_PATH="$sdk" HIP_PATH="$sdk" HIP_PLATFORM=amd
export PATH="$sdk/bin:$PATH" LD_LIBRARY_PATH="$sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

"$cmake" -G Ninja -S "$src" -B "$out" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PROJECT_radiance_INCLUDE="$here/driver.cmake" \
    -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG -ffile-prefix-map=$src=/radiance" \
    -DCMAKE_C_FLAGS_RELEASE="-O2 -DNDEBUG -ffile-prefix-map=$src=/radiance" \
    -DCMAKE_PREFIX_PATH="$sdk" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$sdk" \
    -DCMAKE_HIP_COMPILER="$sdk/llvm/bin/clang++" -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
    -DRAD_HIPCC="$sdk/bin/hipcc" -DRAD_HIP_RUNTIME="$sdk/lib/libamdhip64.so.7" \
    -DRAD_HSA_RUNTIME="$sdk/lib/libhsa-runtime64.so" \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$sdk/lib" \
    -DRAD_WITH_HIP=ON -DRAD_GPU_TARGETS=gfx1151 -DRAD_WITH_FFMPEG=OFF \
    -DRAD_BUILD_TESTS=OFF -DRAD_HIP_RPATH=OFF -DRAD_FAST_LINKER=OFF -DCMAKE_SKIP_RPATH=ON
"$cmake" --build "$out" --target llama-rad1-direct --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"

# Preserve upstream and third-party notices when copying this build.
for file in LICENSE NOTICE vendor/{llama,yyjson,cpp-httplib}/LICENSE vendor/rapidyaml/LICENSE.txt \
            core/server/adapters/LICENSE.lfm dashboard/THIRD-PARTY-LICENSES.txt; do
    install -Dm644 "$src/$file" "$out/licenses/$file"
done
if [[ -f "$src/IMPORT.md" ]]; then
    install -Dm644 "$src/IMPORT.md" "$out/licenses/IMPORT.md"
fi
(
    cd "$out"
    files=(bin/llama-rad1-direct
        radiance_home/kernels/{libavx,libgeneric,libhalo,libref,spechub}.so
        radiance_home/architectures/{deepseek41,hyv4flash,mistrallarge5,museglimmer,qwen4exp_fp8}.so)
    chmod go-w "${files[@]}"
    sha256sum "${files[@]}" >runtime.sha256
    sha256sum -c runtime.sha256
)
