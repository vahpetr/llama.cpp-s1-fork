#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# No device access. Only the CPU compiler, immutable source and a private work tree.
set -euo pipefail
export LC_ALL=C SOURCE_DATE_EPOCH=1770000000
export HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' GPU_DEVICE_ORDINAL=''
here=$(cd "$(dirname "$0")" && pwd)
rev=9de96b5faed138c869a36611e8f269d229454c4c
if [[ $1 != --inner ]]; then
    [[ $# == 2 ]]
    src=$(realpath "$1")
    sdk=$(realpath "$2")
    test -x "$sdk/llvm/bin/clang++" && test -r "$sdk/lib/libamdhip64.so.7"
    [[ $sdk == /*/* && $sdk != "$HOME" ]]
    work=$(mktemp -d /tmp/libhy1151-build.XXXXXXXX)
    printf 'output=%s\n' "$work"
    git -C "$src" archive "$rev" abi kernelcommon libr4d libquant libref LICENSE NOTICE | tar -xf - -C "$work"
    exec nice -n 19 timeout -k 15s 600s bwrap --new-session --die-with-parent --unshare-all --clearenv \
        --setenv PATH /usr/bin:/bin --ro-bind /usr /usr --symlink usr/bin /bin \
        --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
        --ro-bind /etc/ld.so.cache /etc/ld.so.cache --ro-bind /etc/alternatives /etc/alternatives \
        --ro-bind /etc/os-release /etc/os-release --dev /dev --proc /proc \
        --ro-bind "$sdk" "$sdk" --ro-bind "$here" "$here" --bind "$work" "$work" --chdir "$work" \
        /bin/bash "$here/build.sh" --inner "$sdk"
fi
[[ ! -e /dev/kfd && ! -e /dev/dri && $PWD =~ ^/tmp/libhy1151-build\.[[:alnum:]]{8}$ ]]
sdk=$2
ulimit -v 3670016
mkdir -p tmp
export HOME=$PWD/tmp TMPDIR=$PWD/tmp ROCM_PATH=$sdk HIP_PATH=$sdk HIP_PLATFORM=amd
export LD_LIBRARY_PATH=$sdk/lib
clang="$sdk/llvm/bin/clang++"
amd="$sdk/lib/libamdhip64.so.7"
"$clang" --version | head -2
if [[ ! -f patched ]]; then
    patch --batch --fuzz=0 -p1 < "$here/gfx1151.patch"
    touch patched
fi
flags=(-I. -Iabi -Ikernelcommon -Ilibr4d -Ilibquant -Ilibref -I"$here" -DRAD_HIP_STRICT_BUILTINS=1
       -fPIC -std=c++20 -ffp-contract=off -ffunction-sections -fdata-sections
       -ffile-prefix-map="$PWD"=/build -ffile-prefix-map="$here"=/libhy1151)
hip=(-x hip --offload-arch=gfx1151 --rocm-path="$sdk" --hip-path="$sdk" -I"$sdk/include"
     --hip-device-lib-path="$sdk/amdgcn/bitcode" -O3)
ops=(idx_score_bf16 idx_pool_gated_f32 ihc_bf16 engram_bf16 dfly attn_kv_sink_h256 mla_kv_bf16 mla_sink)
# Clang normally includes absolute source paths in the HIP translation-unit IDs.
# Keep the eight driver -cuid values observed via CC_PRINT_OPTIONS=1 during
# a replay of the tested build. A diagnostic flag such as -### changes them.
declare -A cuid=(
    [idx_score_bf16]=1f344bbb9c58ff5e [idx_pool_gated_f32]=ccaaf1e13786136c
    [ihc_bf16]=14f6ed28c45a8f4b       [engram_bf16]=bfab767c76ea86fb
    [dfly]=2bd12dab21dd96d2           [attn_kv_sink_h256]=be502e1630c00f68
    [mla_kv_bf16]=e0750349b0a4ef31   [mla_sink]=73fadbe2ce87ac66
)
objs=()
for u in "${ops[@]}"; do
    echo "compile $u"
    src="libr4d/r4d_$u.hip"
    if [[ ! -f $u.o || $src -nt $u.o || $here/rdna35.h -nt $u.o ]]; then
        "$clang" "${hip[@]}" "${flags[@]}" -cuid="${cuid[$u]}" -c "$src" -o "$u.o"
    fi
    objs+=("$u.o")
done
python3 -IB "$here/rows.py"
g++ -O2 "${flags[@]}" -c "$here/plugin.cpp" -o plugin.o
g++ -O2 "${flags[@]}" -c libr4d/r4d_shapes.cpp -o shapes.o
g++ -shared -Wl,-z,defs,-z,relro,-z,now,--gc-sections -Wl,--version-script="$here/exports.map" \
    plugin.o shapes.o "${objs[@]}" "$amd" -o libhy1151.so
nm -D --defined-only libhy1151.so
readelf -d libhy1151.so | grep NEEDED

g++ -O2 "${flags[@]}" "$here/test_layout.cpp" -o layout
./layout
refs=()
for u in ref_hy4 ref_attn ref_dfly; do
    if [[ ! -f $u.o ]]; then
        g++ -O2 "${flags[@]}" -c "libref/$u.cpp" -o "$u.o"
    fi
    refs+=("$u.o")
done
link=(-Wl,--gc-sections,-z,relro,-z,now -Wl,-rpath,'$ORIGIN' -Wl,-rpath-link,"$sdk/lib" -L. -lhy1151 "$amd")
g++ -O2 "${flags[@]}" "$here/probe.cpp" "${refs[@]}" "${link[@]}" -o oracle
./oracle --small
./oracle --bench
g++ -O2 "${flags[@]}" -D__HIP_PLATFORM_AMD__=1 -DDEVICE_TEST -I"$sdk/include" \
    "$here/probe.cpp" "${refs[@]}" "${link[@]}" -o device-test
sha256sum libhy1151.so layout oracle device-test LICENSE NOTICE > runtime.sha256
cat runtime.sha256
