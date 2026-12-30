#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# [TAG_RAD1_MODELS] Isolated text engine with the tested 0605–0608 disk paths.
set -euo pipefail
umask 022
export LC_ALL=C
export HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' GPU_DEVICE_ORDINAL=''
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
base=$root/vendor/radiance
extra=$root/vendor/radiance-models
deploy=$root/deploy/radiance
pack=$deploy/hy41-gfx1151/pack
rev=9de96b5faed138c869a36611e8f269d229454c4c

usage() {
    echo "usage: $0 --verify [RADIANCE_GIT_CHECKOUT]" >&2
    echo "       $0 ROCM_PATH BUILD_DIR [--targets | --stock-pack | --control RADIANCE_GIT_CHECKOUT]" >&2
    exit 2
}

verify() {
    bash "$here/build-verify.sh" "$@"
    (cd "$deploy" && sha256sum --strict --quiet -c "$extra/overlays.sha256")
    [[ -z $(find "$extra"/libr{3,4}d -type l -print -quit) ]] || exit 1
    (cd "$extra" && find libr3d libr4d -type f -print0 | sort -z | xargs -0 sha256sum | cmp - SHA256SUMS)
    if [[ $# == 1 ]]; then
        mapfile -t files < <(cut -c67- "$extra/SHA256SUMS")
        git -C "$1" archive "$rev" -- "${files[@]}" | tar -xf - -C "$work"
        (cd "$work" && sha256sum --quiet --strict -c "$extra/SHA256SUMS")
    fi
    echo "RAD1 model plugins verified against $(sha256sum "$extra/SHA256SUMS" | cut -d' ' -f1)"
}

# [TAG_RAD1_TARGETS] DIAG 0621. Leave both 0620 sources intact. Verify the
# specific driver and Hy DFly2.1 declarations used in the isolated runs.
targets() {
    mkdir "$1/s1-direct"
    cp "$here/driver.cpp" "$1/s1-direct/"
    patch --batch --fuzz=0 -p1 -d "$1/s1-direct" < "$deploy/port/rad1-targets-driver.patch"
    patch --batch --fuzz=0 -p1 -d "$1" < "$deploy/port/hy41-dfly-alias.patch"
    (cd "$1" && sha256sum --strict --quiet -c - <<'SUMS'
66054860ff06516c33f1b3fc6cab920489713c2995213bdfd85ba4e214a18cf5  s1-direct/driver.cpp
cc46d156780cd8d0ba291681f3aa39457ba7f2ab6c7cdf7188f87554610564b4  arch/hyv4flash/hyv4flash.cpp
242da9d59a525ca2773526af63f54e4cc4f119db56d8d47eceaab0bbd689344f  arch/hyv4flash/hyv4flash_dfly.h
SUMS
    )
}

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
if [[ ${1:-} == --verify ]]; then
    [[ $# -le 2 ]] || usage
    shift
    verify "$@"
    mkdir -p "$work/probe/arch"
    cp -a "$base/arch/hyv4flash" "$work/probe/arch/"
    targets "$work/probe"
    exit
fi
[[ $# == 2 || ( $# == 3 && ( $3 == --stock-pack || $3 == --targets ) ) ||
   ( $# == 4 && $3 == --control ) ]] || usage
sdk=$(realpath "$1")
out=$(realpath -m "$2")
export ROCM_PATH="$sdk" HIP_PATH="$sdk" HIP_PLATFORM=amd
export PATH="$sdk/bin:$PATH" LD_LIBRARY_PATH="$sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -f "$out/CMakeCache.txt" && ! -d "$out/model-src" ]]; then
    echo "refusing to reuse another build's CMake cache" >&2
    exit 1
fi
mkdir -p "$out" "$work/src"

if [[ ${3:-} == --control ]]; then
    # No core, packing or IQR patch on the pinned original. The supplemental
    # plugins live in separate homes and can also be used with this control.
    verify "$4"
    git -C "$4" archive "$rev" | tar -xf - -C "$work/src"
else
    verify
    cp -a "$base/." "$work/src/"
    cp -a "$extra/libr3d" "$work/src/"
    if [[ ${3:-} == --targets ]]; then
        targets "$work/src"
    fi
    (
        cd "$work"
        patch --batch --fuzz=0 -p1 -d src < "$deploy/port/first-pass.patch"
        # The core recursively globs runtime/*.cpp. Move the test's main out.
        mv src/core/runtime/test_ds41_first.cpp .
        g++ -std=c++20 -O1 -UNDEBUG -Isrc/core/runtime -Isrc/abi -Isrc/core -Isrc/vendor \
            test_ds41_first.cpp -o test-first
        ./test-first
        if [[ ${3:-} != --stock-pack ]]; then
            cp "$extra"/libr4d/r4d_hsimd{.h,_kernels.cpp} src/libr4d/
            patch --batch --fuzz=0 -p1 -d src < "$pack/hy41-host.patch"
            python3 -IB "$pack/prepare.py"
            sha256sum --quiet -c - <<'SUMS'
d09c55c5436718ec6f1ec5ec60bc8d64a8a1f57e6227eee03a4ffc62d0bc7b63  src/libhalo/hy41_layout.h
15fbb643cbad47b3907f0fa3ffa5537ebdbf0fb39e8c298ccfce4e1c2332ae37  src/libhalo/hy41_layout.cpp
SUMS
        fi
    )
fi

# Preserve the source timestamps for an incremental driver-only rebuild.
# Never combine different engine variants in one CMake cache.
if [[ -e "$out/model-src" ]]; then
    diff -qr "$work/src" "$out/model-src" || { echo "use a fresh build directory" >&2; exit 1; }
else
    mv "$work/src" "$out/model-src"
fi
bash "$here/build.sh" "$sdk" "$out" "$out/model-src"
"${CMAKE_COMMAND:-cmake}" --build "$out" --target radiance libr3d --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
# The gfx1151 fallback supplies DeepSeek's mHC, index and sparse attention.
# Keep it out of the base home where it would also override Qwen's router.
mkdir -p "$out/optional/gfx1151/kernels"
chmod 0644 "$out/radiance_home/kernels/libr3d.so"
mv "$out/radiance_home/kernels/libr3d.so" "$out/optional/gfx1151/kernels/"
bash "$here/build-model-plugins.sh" "$sdk" "$out"
install -Dm644 "$deploy/port/LICENSE.ggml" "$out/licenses/LICENSE.ggml"
install -Dm644 "$extra/README.md" "$out/licenses/MODELS.md"
(
    cd "$out"
    sha256sum bin/radiance optional/gfx1151/kernels/libr3d.so optional/deepseek41/kernels/libgg1151.so \
        optional/hyv4flash/kernels/libhy1151.so >>runtime.sha256
    sha256sum -c runtime.sha256
)
