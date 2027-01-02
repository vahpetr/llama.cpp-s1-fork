#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# [TAG_RAD1_KV_PREALLOC] Run on the CPU tree built by build-vision-v88.sh.
set -euo pipefail
umask 077
ulimit -c 0
[[ $# == 3 ]] || { echo "usage: $0 CPU_BUILD FFMPEG_SDK NEW_OUTPUT" >&2; exit 2; }
export LC_ALL=C HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES=""
here=$(cd "$(dirname "$0")" && pwd)
build=$(realpath -e "$1")
sdk=$(realpath -e "$2")
out=$(realpath -m "$3")
mkdir "$out"
cd "$build"
grep -qx 'RAD_WITH_HIP:STRING=OFF' CMakeCache.txt
patch --dry-run --batch -R --fuzz=0 -p1 -d model-src < "$here/kv-prealloc.patch"
export PKG_CONFIG_LIBDIR="$build/pkgconfig" PKG_CONFIG_PATH=''
g++ -O1 -std=gnu++20 -Imodel-src/{core,abi,vendor,libquant} -Irad_include \
    -o "$out/check" "$here/test-kv-prealloc.cpp" -Wl,--wrap=_ZN3rad4Pool6commitEll \
    -Wl,--whole-archive core/librad_core.a -Wl,--no-whole-archive \
    -Wl,--start-group core/lib{rad_json,rad_simd,hy41_pack}.a vendor/librad_vendor_*.a \
    -Wl,--end-group -Wl,-rpath-link,"$sdk/lib" \
    $(pkg-config --libs libavformat libavcodec libavutil libswscale libswresample) -ldl -pthread
cd "$out"
cat > profile.yaml <<'YAML'
models:
  qwen4:
    model: /model.rad
    tp: 1
    placement: all_vram
    ngram-placement: disk
    max-model-len: 1048576
    kv-cache-dtype: i8
    max-num-seqs: 1
    max-num-batched-tokens: 2048
    checkpoint-interval: 1024
    checkpoint-slots: 2
    prefix-cache-mib: 512
    prefix-resume: nearest
    num-speculative-tokens: 2
    draft-hybrid: off
    draft-depth: fixed
    draft-window: fixed
    draft-coupling: on
    draft-verify: token
    kv-prealloc: on
YAML
LD_LIBRARY_PATH="$sdk/lib" ./check profile.yaml | tee results.txt
sha256sum results.txt
