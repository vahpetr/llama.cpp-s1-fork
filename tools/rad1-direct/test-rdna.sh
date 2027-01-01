#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# [TAG_RAD1_RDNA] Offline tests. The optional fourth argument is an upstream Git checkout.
set -euo pipefail
[[ $# == 3 || $# == 4 ]] || { echo "usage: $0 ROCM_PATH KERNEL_DIR ARCH [RADIANCE_GIT]" >&2; exit 2; }
src=$(cd "$(dirname "$0")" && pwd)
sdk=$(realpath -e "$1")
dir=$(realpath -e "$2")
arch=$3
case "$arch" in
    gfx115[012]) name=libhalo; other=gfx1201 ;;
    gfx120[01]) name=libr4d; other=gfx1151 ;;
    *) exit 2 ;;
esac
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' GPU_DEVICE_ORDINAL=''
g++ -std=c++17 -I"$src/../../vendor/radiance/abi" "$src/test-rdna.cpp" -ldl -o "$work/abi"
for lib in "$name" libgeneric; do
    bash "$src/check-rdna.sh" "$sdk" "$dir/$lib.so" "$arch"
    if bash "$src/check-rdna.sh" "$sdk" "$dir/$lib.so" "$other" >/dev/null 2>&1; then
        echo "accepted mismatched architecture" >&2; exit 1
    fi
    LD_LIBRARY_PATH="$sdk/lib" "$work/abi" "$dir/$lib.so" "$lib" "$arch"
    if [[ -n ${RAD_REFERENCE_KERNELS:-} ]]; then
        objcopy -O binary -j .hip_fatbin "$dir/$lib.so" "$work/current.bin"
        objcopy -O binary -j .hip_fatbin "$RAD_REFERENCE_KERNELS/$lib.so" "$work/reference.bin"
        test -s "$work/current.bin"
        cmp "$work/current.bin" "$work/reference.bin"
        echo "$lib .hip_fatbin matches reference"
    fi
done
if [[ $# == 4 ]]; then
    donor=$(realpath -e "$4")
    rev=9de96b5faed138c869a36611e8f269d229454c4c
    bash "$src/build-models.sh" --verify "$donor"
    extra=$src/../../vendor/radiance-rdna/extra
    (
        cd "$extra"
        while read -r hash path; do
            git -C "$donor" show "$rev:${path#./}" | cmp - "$path"
        done < ../SHA256SUMS
    )
fi
