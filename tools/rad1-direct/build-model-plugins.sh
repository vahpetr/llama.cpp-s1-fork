#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# [TAG_RAD1_MODELS] Build the two 0605/0607 plugins from in-tree sources.
# Use a private directory for each patch, since both read libr4d headers.
set -euo pipefail
umask 022
[[ $# == 2 ]] || { echo "usage: $0 ROCM_PATH BUILD_DIR" >&2; exit 2; }
sdk=$(realpath "$1")
out=$(realpath -m "$2")
root=$(cd "$(dirname "$0")/../.." && pwd)
base=$root/vendor/radiance
extra=$root/vendor/radiance-models
deploy=$root/deploy/radiance
hy=$deploy/hy41-gfx1151
export LC_ALL=C SOURCE_DATE_EPOCH=1770000000
export HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' GPU_DEVICE_ORDINAL=''
export ROCM_PATH="$sdk" HIP_PATH="$sdk" HIP_PLATFORM=amd LD_LIBRARY_PATH="$sdk/lib"
clang="$sdk/llvm/bin/clang++"
amd="$sdk/lib/libamdhip64.so.7"
test -x "$clang" && test -r "$amd" || { echo "expected a ROCm 7 SDK" >&2; exit 1; }
hip=(-x hip --offload-arch=gfx1151 --rocm-path="$sdk" --hip-path="$sdk" -I"$sdk/include"
     --hip-device-lib-path="$sdk/amdgcn/bitcode" -O3)
mkdir -p "$out"/optional/{deepseek41,hyv4flash}/kernels
work=$(mktemp -d "$out/optional/work.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT

prepare() {
    mkdir "$work/$1"
    cd "$work/$1"
    cp -a "$base"/{abi,kernelcommon,libr4d,libquant} .
    cp -a "$extra/libr4d/." libr4d/
    patch --batch --fuzz=0 -p1 < "$deploy/$2/gfx1151.patch"
}

# Adapted from deploy/radiance/port/build-plugin.sh. Pin the compilation
# unit ID observed with CC_PRINT_OPTIONS on the tested 0605 build.
prepare ds41 port
python3 -IB libgg1151/tables.py gg1151_tables.inc
flags=(-I. -Iabi -Ikernelcommon -Ilibr4d -Ilibquant -Ilibgg1151 -DR4D_HAVE_GGML=1
       -fPIC -std=c++20 -ffp-contract=off -ffile-prefix-map="$PWD"=/build)
g++ "${flags[@]}" -fsyntax-only libgg1151/test_selected.cpp
for unit in libgg1151/plugin.cpp libr4d/r4d_ds41_ggml_layout.cpp libquant/lq_ggml_{planes,tables,dequant}.cpp; do
    g++ -O2 "${flags[@]}" -c "$unit"
done
objects=(plugin.o r4d_ds41_ggml_layout.o lq_ggml_{planes,tables,dequant}.o)
g++ -O2 "${flags[@]}" libgg1151/test.cpp "${objects[@]}" -o oracle
./oracle
"$clang" "${hip[@]}" "${flags[@]}" -cuid=6193a80499704c2c -c libgg1151/launch.hip -o launch.o
g++ -shared -Wl,-z,defs,-z,relro,-z,now -Wl,--version-script=libgg1151/exports.map \
    -o libgg1151.so "${objects[@]}" launch.o "$amd"
install -m 0644 libgg1151.so "$out/optional/deepseek41/kernels/"

# Adapted from deploy/radiance/hy41-gfx1151/build.sh. Only the exact BF16
# indexer is registered. The host fixtures run without DEVICE_TEST.
prepare hy41 hy41-gfx1151
cp -a "$base/libref" .
flags=(-I. -Iabi -Ikernelcommon -Ilibr4d -Ilibquant -Ilibref -I"$hy" -DRAD_HIP_STRICT_BUILTINS=1
       -fPIC -std=c++20 -ffp-contract=off -ffunction-sections -fdata-sections
       -ffile-prefix-map="$PWD"=/build -ffile-prefix-map="$hy"=/libhy1151)
declare -A cuid=(
    [idx_score_bf16]=1f344bbb9c58ff5e [idx_pool_gated_f32]=ccaaf1e13786136c
    [ihc_bf16]=14f6ed28c45a8f4b       [engram_bf16]=bfab767c76ea86fb
    [dfly]=2bd12dab21dd96d2           [attn_kv_sink_h256]=be502e1630c00f68
    [mla_kv_bf16]=e0750349b0a4ef31   [mla_sink]=73fadbe2ce87ac66
)
objects=()
for unit in idx_score_bf16 idx_pool_gated_f32 ihc_bf16 engram_bf16 dfly attn_kv_sink_h256 mla_kv_bf16 mla_sink; do
    "$clang" "${hip[@]}" "${flags[@]}" -cuid="${cuid[$unit]}" -c "libr4d/r4d_$unit.hip" -o "$unit.o"
    objects+=("$unit.o")
done
python3 -IB "$hy/rows.py"
g++ -O2 "${flags[@]}" -c "$hy/plugin.cpp" -o plugin.o
g++ -O2 "${flags[@]}" -c libr4d/r4d_shapes.cpp -o shapes.o
g++ -shared -Wl,-z,defs,-z,relro,-z,now,--gc-sections -Wl,--version-script="$hy/exports.map" \
    plugin.o shapes.o "${objects[@]}" "$amd" -o libhy1151.so
g++ -O2 "${flags[@]}" "$hy/test_layout.cpp" -o layout
./layout
g++ -O2 "${flags[@]}" "$hy/probe.cpp" libref/ref_{hy4,attn,dfly}.cpp \
    -Wl,--gc-sections,-z,relro,-z,now -Wl,-rpath,'$ORIGIN' -Wl,-rpath-link,"$sdk/lib" \
    -L. -lhy1151 "$amd" -o oracle
./oracle --small
./oracle --bench
install -m 0644 libhy1151.so "$out/optional/hyv4flash/kernels/"
