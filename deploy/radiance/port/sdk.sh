#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Prepare headers for the existing runtime FFmpeg libraries in v84. No host install.
set -euo pipefail
export LC_ALL=C SOURCE_DATE_EPOCH=1770000000
here=$(cd "$(dirname "$0")" && pwd)
hash=7138d28c96d9d3e3af4ee3d8cad72741f8ffb40da90c1112235dea3ecd3178a3
base=ffmpeg-8.1.3
[[ $# == 1 ]]
if [[ $1 != --inner ]]; then
    work=$(realpath "$1")
    [[ $work == "$1" && $work =~ ^/tmp/s1-ds41-ffmpeg\.[[:alnum:]]{8}$ ]]
    [[ $(stat -c '%u:%a' "$work") == "$(id -u):700" ]]
    [[ -f "$work/$base.tar.xz" && ! -L "$work/$base.tar.xz" ]]
    (cd "$work"; echo "$hash  $base.tar.xz" | sha256sum --check)
    if [[ ! -e "$work/sdk" ]]; then
        python3 -IB "$here/libraries.py" "$work"
    fi
    (cd "$work/sdk/lib"; sha256sum --check "$here/ffmpeg.sha256")
    recipe=$here
    exec bwrap --die-with-parent --new-session --unshare-all --clearenv \
        --setenv PATH /usr/bin:/bin \
        --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
        --ro-bind /etc/ld.so.cache /etc/ld.so.cache --ro-bind /etc/alternatives /etc/alternatives \
        --ro-bind /etc/os-release /etc/os-release --dev /dev --proc /proc \
        --ro-bind "$recipe" "$recipe" --bind "$work" "$work" --chdir "$work" \
        /bin/bash "$here/sdk.sh" --inner
fi
[[ ! -e /dev/kfd && ! -e /dev/dri && $PWD =~ ^/tmp/s1-ds41-ffmpeg\.[[:alnum:]]{8}$ ]]
export HOME="$PWD/home" TMPDIR="$PWD/tmp"
mkdir -p "$HOME" "$TMPDIR"
echo "$hash  $base.tar.xz" | sha256sum --check
if [[ ! -e "$base" ]]; then
    tar -xf "$base.tar.xz" --no-same-owner --no-same-permissions
fi
sdk=$PWD/sdk
(
    cd "$base"
    ./configure --prefix="$sdk" --enable-shared --disable-static --disable-x86asm \
        --disable-doc --disable-debug --disable-programs --disable-autodetect \
        --disable-network --disable-everything --disable-avdevice --disable-avfilter
    make -j3 install-headers
    cp LICENSE.md COPYING.LGPLv2.1 "$sdk/"
)
(cd "$sdk/lib"; sha256sum -c ../runtime.sha256)
mkdir -p "$sdk/lib/pkgconfig"
for lib in avcodec avformat avutil swscale swresample; do
    file="$sdk/include/lib$lib/version_major.h"
    [[ -e "$file" ]] || file="$sdk/include/lib$lib/version.h"
    major=$(awk '$1 == "#define" && $2 ~ /^LIB[A-Z]+_VERSION_MAJOR$/ {print $3}' "$file")
    [[ $major =~ ^[0-9]+$ ]]
    so="lib$lib.so.$major"
    readelf -d "$sdk/lib/$so" | grep -F "Library soname: [$so]"
    ln -sfn "$so" "$sdk/lib/lib$lib.so"
    cat > "$sdk/lib/pkgconfig/lib$lib.pc" <<PC
Name: $lib
Description: FFmpeg 8.1.3 public headers with the pinned v84 libraries
Version: $major
Libs: -L/opt/ffmpeg/lib -l$lib
Cflags: -I/opt/ffmpeg/include
PC
done
echo "media SDK=$sdk"
