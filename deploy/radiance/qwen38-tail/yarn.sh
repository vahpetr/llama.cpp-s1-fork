#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export LC_ALL=C
[[ $# == 1 ]]
src=$(realpath "$1")
here=$(cd "$(dirname "$0")" && pwd)
[[ $(git -C "$src" rev-parse HEAD) == 9de96b5faed138c869a36611e8f269d229454c4c ]]
git -C "$src" diff --quiet HEAD -- abi arch/common core/format/rope_override.h
exec bwrap --die-with-parent --new-session --unshare-all --clearenv --setenv PATH /usr/bin:/bin \
    --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
    --ro-bind /etc/ld.so.cache /etc/ld.so.cache --ro-bind /etc/alternatives /etc/alternatives \
    --dev /dev --proc /proc --tmpfs /tmp --chdir /tmp \
    --ro-bind "$src/abi" /src/abi --ro-bind "$src/arch/common" /src/arch/common \
    --ro-bind "$src/core/format/rope_override.h" /src/core/format/rope_override.h \
    --ro-bind "$here/test_yarn.cpp" /src/test_yarn.cpp \
    /bin/bash -ec '[[ ! -e /dev/kfd && ! -e /dev/dri ]]
        g++ -std=c++20 -O1 -UNDEBUG -I/src/abi -I/src/arch/common -I/src/core /src/test_yarn.cpp -o check
        ./check'
