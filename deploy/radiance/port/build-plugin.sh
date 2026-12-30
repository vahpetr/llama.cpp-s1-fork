#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# CPU compilation only. No dlopen of the GPU plugin and no ROCm device discovery.
set -euo pipefail
export HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' GPU_DEVICE_ORDINAL=''
export LC_ALL=C SOURCE_DATE_EPOCH=1770000000
here=$(cd "$(dirname "$0")" && pwd)
# [TAG_S1_DS41_RAD] Build only the selected HIP plug-in from the pinned source.
[[ $# == 2 ]] || { echo "usage: $0 RADIANCE_CHECKOUT ROCM_SDK_OR_--host-only" >&2; exit 2; }
src=$(realpath "$1")
if [[ $2 != --host-only ]]; then sdk=$(realpath "$2"); fi
umask 077
out=$(mktemp -d /tmp/s1-ds41-hip.XXXXXXXX)
rev=9de96b5faed138c869a36611e8f269d229454c4c
printf 'output=%s\n' "$out"
git -C "$src" cat-file -e "$rev^{commit}"
git -C "$src" archive "$rev" abi kernelcommon libr4d libquant LICENSE NOTICE | tar -xf - -C "$out"
cd "$out"
git apply --no-index "$here/gfx1151.patch"
sed -n '1,25p' libquant/lq_ggml_tables.cpp > LICENSE.ggml
python3 -IB libgg1151/tables.py gg1151_tables.inc
flags=(-I. -Iabi -Ikernelcommon -Ilibr4d -Ilibquant -Ilibgg1151 -DR4D_HAVE_GGML=1
       -fPIC -std=c++20 -ffp-contract=off -ffile-prefix-map="$out"=/build)
if [[ -f libgg1151/selected.h ]]; then
    g++ "${flags[@]}" -fsyntax-only libgg1151/test_selected.cpp
fi
for unit in libgg1151/plugin.cpp libr4d/r4d_ds41_ggml_layout.cpp libquant/lq_ggml_{planes,tables,dequant}.cpp; do
    g++ -O2 "${flags[@]}" -c "$unit"
done
quant=(lq_ggml_{planes,tables,dequant}.o)
g++ -O2 "${flags[@]}" libgg1151/test.cpp plugin.o r4d_ds41_ggml_layout.o "${quant[@]}" -o oracle
./oracle | tee host.txt
if [[ "$2" == --host-only ]]; then exit 0; fi
clang="$sdk/llvm/bin/clang++"
amd="$sdk/lib/libamdhip64.so.7"
test -x "$clang" && test -r "$amd" || { echo "expected ROCm 7 SDK" >&2; exit 1; }
"$clang" --version | head -2
hip=(-x hip --offload-arch=gfx1151 --rocm-path="$sdk" --hip-path="$sdk" -I"$sdk/include"
     --hip-device-lib-path="$sdk/amdgcn/bitcode" -O3 "${flags[@]}" libgg1151/launch.hip)
"$clang" "${hip[@]}" -c -o launch.o
g++ -shared -Wl,-z,defs,-z,relro,-z,now -Wl,--version-script=libgg1151/exports.map \
    -o libgg1151.so plugin.o r4d_ds41_ggml_layout.o "${quant[@]}" launch.o "$amd"
"$clang" "${hip[@]}" --cuda-device-only -S -o isa.s
grep -c 'v_wmma_f32_16x16x16_bf16' isa.s
grep -F '.amdhsa_private_segment_fixed_size' isa.s | sort | uniq -c
nm -D --defined-only libgg1151.so | tee exports.txt
readelf -d libgg1151.so | grep NEEDED
g++ -O2 "${flags[@]}" -I"$sdk/include" -D__HIP_PLATFORM_AMD__=1 -DDEVICE_TEST \
    libgg1151/test.cpp "${quant[@]}" -L. -l:libgg1151.so -Wl,-rpath,'$ORIGIN' "$amd" \
    -Wl,-rpath-link,"$sdk/lib" -o device-test
sha256sum libgg1151.so oracle device-test LICENSE NOTICE LICENSE.ggml > runtime.sha256
sha256sum -c runtime.sha256
cat runtime.sha256
printf 'SUCCESS output=%s\n' "$out"
