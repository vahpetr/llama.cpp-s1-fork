#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Compile and validate the optional T2 block-zero sample after build.sh.
set -euo pipefail
export LC_ALL=C SOURCE_DATE_EPOCH=1770000000
here=$(cd "$(dirname "$0")" && pwd)
if [[ $1 != --inner ]]; then
    [[ $# == 3 ]]
    work=$(realpath "$1")
    sdk=$(realpath "$2")
    ranges=$(realpath "$3")
    [[ $work =~ ^/tmp/libhy1151-build\.[[:alnum:]]{8}$ ]]
    [[ $sdk == /*/* && $sdk != "$HOME" ]]
    test -r "$sdk/lib/libamdhip64.so.7"
    exec nice -n 19 timeout -k 15s 120s bwrap --new-session --die-with-parent --unshare-all --clearenv \
        --setenv PATH /usr/bin:/bin --ro-bind /usr /usr --symlink usr/bin /bin \
        --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
        --ro-bind /etc/ld.so.cache /etc/ld.so.cache --ro-bind /etc/alternatives /etc/alternatives \
        --ro-bind /etc/os-release /etc/os-release --dev /dev --proc /proc \
        --ro-bind "$sdk" "$sdk" --ro-bind "$here" "$here" --bind "$work" "$work" --chdir "$work" \
        --dir /probe --ro-bind "$ranges/attention.bin" /probe/attention.bin \
        --ro-bind "$ranges/hyper.bin" /probe/hyper.bin --ro-bind "$ranges/index.bin" /probe/index.bin \
        --ro-bind "$ranges/hy41.prefix" /probe/hy41.prefix /bin/bash "$here/build-layer.sh" --inner "$sdk"
fi
[[ ! -e /dev/kfd && ! -e /dev/dri && $PWD =~ ^/tmp/libhy1151-build\.[[:alnum:]]{8}$ ]]
sdk=$2
ulimit -v 3670016
export HOME=$PWD/tmp TMPDIR=$PWD/tmp LD_LIBRARY_PATH=$sdk/lib
sha256sum -c runtime.sha256
python3 -IB "$here/layer_table.py" > layer-weights.inc
sed '/^static void residuals()/,$d' "$here/probe.cpp" > probe-common.inc
flags=(-I. -Iabi -Ikernelcommon -Ilibr4d -Ilibquant -Ilibref -I"$here" -O2 -std=c++20
       -ffp-contract=off -ffunction-sections -fdata-sections
       -ffile-prefix-map="$PWD"=/build -ffile-prefix-map="$here"=/libhy1151)
link=(ref_hy4.o ref_attn.o ref_dfly.o -Wl,--gc-sections,-z,relro,-z,now -Wl,-rpath,'$ORIGIN'
      -Wl,-rpath-link,"$sdk/lib" -L. -lhy1151 "$sdk/lib/libamdhip64.so.7")
g++ "${flags[@]}" "$here/layer.cpp" "${link[@]}" -o oracle-layer
./oracle-layer --layer0
g++ "${flags[@]}" -D__HIP_PLATFORM_AMD__=1 -DDEVICE_TEST -I"$sdk/include" \
    "$here/layer.cpp" "${link[@]}" -o device-layer
sha256sum libhy1151.so oracle-layer device-layer > layer.sha256
cat layer.sha256
