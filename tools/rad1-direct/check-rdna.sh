#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# llvm-objdump writes bundle files next to its input, so inspect a private copy.
set -euo pipefail
[[ $# == 3 ]] || { echo "usage: $0 ROCM_PATH PLUGIN ARCH" >&2; exit 2; }
sdk=$(realpath -e "$1")
arch=$3
case "$arch/$(basename "$2")" in
    gfx115[012]/libhalo.so|gfx120[01]/libr4d.so|gfx115[012]/libgeneric.so|gfx120[01]/libgeneric.so) ;;
    *) echo "Unexpected RDNA plug-in or architecture" >&2; exit 2 ;;
esac
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cp "$2" "$work/plugin.so"
"$sdk/llvm/bin/llvm-objdump" --offloading "$work/plugin.so" > "$work/targets"
awk -v target="$arch" '
    /hipv[0-9]+-amdgcn-amd-amdhsa--/ {
        sub(/^.*amdhsa--/, "")
        if ($0 != target) exit 1
        n++
    }
    END { if (!n) exit 1; print target, n, "HIP bundles" }
' "$work/targets"
