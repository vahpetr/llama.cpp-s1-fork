#!/usr/bin/env bash
# [TAG_RAD1_DIRECT] Verify the fixed import, optionally against a local Git object database.
set -euo pipefail
export LC_ALL=C
[[ $# -le 1 ]] || { echo "usage: $0 [RADIANCE_GIT_CHECKOUT]" >&2; exit 2; }
src=$(cd "$(dirname "$0")/../../vendor/radiance" && pwd)
rev=9de96b5faed138c869a36611e8f269d229454c4c
paths=(
    CMakeLists.txt LICENSE NOTICE abi arch/CMakeLists.txt arch/common
    arch/{mistrallarge5,qwen4exp_fp8,museglimmer,deepseek41,hyv4flash}
    cmake core dashboard/THIRD-PARTY-LICENSES.txt kernelcommon
    libavx libgeneric libhalo libquant libref plugin scripts/hfget.sh tools vendor
    libr4d/r4d_{common,chain,emit,gdn_wmma,kv_i4r,fwht,q8,args}.h
)
manifest() (
    cd "$1" || exit 1
    [[ -z $(find . -type l -print -quit) ]] || exit 1
    find . -type f ! -path './IMPORT.md' ! -path './.gitattributes' -print0 |
        sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1
)
port=1c5834633eae440db6a194756fcab2b392c6b70200a066c3ae108670c806ab43
original=e962b439eb094c661fba33fa172f63e2357a3625f9bdcfa3af8ec931dc04f383
[[ $(manifest "$src") == "$port" ]] || { echo "unexpected RAD1 source manifest" >&2; exit 1; }
(cd "$src" && sha256sum --quiet -c vendor/SHA256SUMS)
echo "RAD1 port $port"
if [[ $# == 1 ]]; then
    tmp=$(mktemp -d)
    trap 'rm -rf -- "$tmp"' EXIT
    git -C "$1" archive "$rev" -- "${paths[@]}" | tar -xf - -C "$tmp"
    [[ $(manifest "$tmp") == "$original" ]] || { echo "unexpected pinned tree" >&2; exit 1; }
    cp "$src/libhalo/halo_moe_iqr.hip" "$tmp/libhalo/"
    [[ $(manifest "$tmp") == "$port" ]] || { echo "unexpected upstream delta" >&2; exit 1; }
    echo "RAD1 $rev $original, sole source delta libhalo/halo_moe_iqr.hip"
fi
