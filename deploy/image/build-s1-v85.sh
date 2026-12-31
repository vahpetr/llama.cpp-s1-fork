#!/usr/bin/env bash
# Build the isolated RAD1 text and GGML programs. Compilation uses no device.
set -euo pipefail
umask 022
[[ $# == 4 ]] || { echo "usage: $0 base|ggml|relink FORK SDK WORK" >&2; exit 2; }
src=$(realpath -e "$2")
sdk=$(realpath -e "$3")
out=$(realpath -e "$4")
tool="$src/tools/rad1-direct"
export HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' GPU_DEVICE_ORDINAL=''
export ROCM_PATH="$sdk" HIP_PATH="$sdk" HIP_PLATFORM=amd
export PATH="$sdk/bin:$PATH" LD_LIBRARY_PATH="$sdk/lib"
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-4}
case "$1" in
base)
    [[ ! -e "$out/base" ]]
    export HIPFLAGS="-ffile-prefix-map=$out/base/model-src=/radiance"
    bash "$tool/build-models.sh" "$sdk" "$out/base" --targets
    ;;
relink)
    [[ ! -e "$out/fast" && ! -e "$out/aligned" ]]
    python3 -IB "$tool/build-id-prompt-server.py" "$out/base" "$out/fast"
    python3 -IB "$tool/build-id-prompt-server.py" "$out/base" "$out/aligned" --aligned
    ;;
ggml)
    build="$out/ggml"
    [[ ! -e "$build" ]]
    flags="-ffile-prefix-map=$src=/src -ffile-prefix-map=$build=/build -ffile-prefix-map=$sdk=/opt/rocm-ext"
    unset HIPFLAGS
    cmake -G Ninja -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_SKIP_RPATH=ON -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags" \
        -DCMAKE_HIP_FLAGS="$flags" -DGGML_BACKEND_DL=OFF -DGGML_NATIVE=ON \
        -DGGML_VULKAN=OFF -DGGML_CCACHE=OFF -DLLAMA_BUILD_TESTS=ON \
        -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_UI=OFF -DGGML_HIP=ON \
        -DGGML_HIP_GRAPHS=OFF -DGGML_HIP_RCCL=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
        -DCMAKE_HIP_COMPILER_ROCM_ROOT="$sdk" -DCMAKE_PREFIX_PATH="$sdk" \
        -DCMAKE_HIP_COMPILER="$sdk/llvm/bin/clang++" \
        -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$sdk/lib"
    cmake --build "$build" --parallel "$jobs" --target test-rad1-ggml test-rad1-ggml-expert \
        test-rad1-ggml-hip test-rad1-ggml-expert-hip
    LD_LIBRARY_PATH="$build/bin:$sdk/lib" ctest --test-dir "$build" -R '^test-rad1-ggml(-expert)?$' \
        --output-on-failure --no-tests=error
    ;;
*) exit 2 ;;
esac
