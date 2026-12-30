#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
if [[ $1 != --inner ]]; then
    [[ $# == 3 ]]
    src=$(realpath "$1")
    model=$(realpath "$2")
    receipt=$(realpath "$3")
    [[ -f $model && ! -L $2 && ! -L $3 ]]
    work=$(mktemp -d /tmp/s1-t2-probe.XXXXXXXX)
    echo "work=$work"
    git -C "$src" archive --prefix=src/ 9de96b5faed138c869a36611e8f269d229454c4c abi libhalo kernelcommon libr4d LICENSE NOTICE | tar -xf - -C "$work"
    cp "$here"/{probe.cpp,prepare.py,probe.sh} "$work"
    cp "$receipt" "$work/stamp"
    exec bwrap --die-with-parent --new-session --unshare-all --clearenv \
        --setenv PATH /usr/bin:/bin \
        --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
        --ro-bind /etc/ld.so.cache /etc/ld.so.cache --ro-bind /etc/alternatives /etc/alternatives \
        --ro-bind /etc/os-release /etc/os-release --dev /dev --proc /proc \
        --ro-bind "$model" /model.rad --bind "$work" "$work" --chdir "$work" \
        /bin/bash "$work/probe.sh" --inner
fi
[[ ! -e /dev/kfd && ! -e /dev/dri && $PWD =~ ^/tmp/s1-t2-probe\.[[:alnum:]]{8}$ ]]
export TMPDIR="$PWD" HOME="$PWD"
function check_model() {
    python3 -IB - <<'PY'
import os,json
st=os.stat('/model.rad')
assert st.st_nlink==1 and st.st_size==152103153664
assert json.load(open('stamp'))==dict(sha256='27e8959caf1262d120b6b8c1c4100c50d591c89d5eae5e8dba685e63bef9ff85', file=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns])
PY
}
check_model
python3 -IB prepare.py
opts=(-O3 -std=c++20 -ffunction-sections -fdata-sections -fno-lto -ffp-contract=off -Isrc/abi -Isrc/libhalo -Isrc/kernelcommon)
g++ "${opts[@]}" -c src/libhalo/halo_iqr_layout.cpp -o ref.o &
p1=$!
g++ "${opts[@]}" -c src/libhalo/hy41_layout.cpp -o test.o &
p2=$!
g++ "${opts[@]}" -DR4D_HSIMD_LEVEL=3 -mavx2 -mfma -mf16c -mpopcnt -c src/libr4d/r4d_hsimd_kernels.cpp -o v2.o
wait "$p1" "$p2"
g++ "${opts[@]}" -o probe probe.cpp ref.o test.o v2.o -Wl,--gc-sections
./probe
check_model
sha256sum probe.cpp prepare.py probe.sh probe src/libhalo/hy41_layout.* > runtime.sha256
cat runtime.sha256
echo "SUCCESS work=$PWD"
