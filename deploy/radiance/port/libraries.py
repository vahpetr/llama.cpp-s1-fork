#!/usr/bin/env python3
"""Read the FFmpeg shared libraries from the pinned v84 image. No device or model."""
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import stat

V84 = "docker.io/vahpetr/llama-cpp-s1-fork@sha256:4dd83ddc445760a086a93d9121d731dac4954f2515729ed2631d670606673c4c"
CONFIG = "sha256:5874e6656f6cd68df8bc309be728e37a5dde2597770d69c7ff264ef7734bd808"
LIB = "/opt/radiance/runtime/lib"
CORE = "/opt/radiance/bin/radiance"
NAMES = ("avutil", "avformat", "avcodec", "swscale", "swresample")


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def isolated(command, *args):
    argv = ["docker", "run", "--rm", "--pull", "never", "--network", "none", "--read-only",
            "--restart", "no", "--init", "--ipc", "private", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--user", "65532:65532", "--workdir", "/tmp",
            "--memory", "256m", "--memory-swap", "256m", "--pids-limit", "64", "--cpus", "1",
            "--ulimit", "core=0:0", "--entrypoint", "/bin/sh", V84, "-ec", command, "sh", *args]
    return subprocess.check_output(argv, timeout=16)


def extract(work):
    out = work / "sdk/lib"
    out.mkdir(parents=True, exist_ok=False)
    report = isolated("test ! -e /dev/kfd; test ! -e /dev/dri; "
                      'exec /opt/radiance/runtime/ld-linux-x86-64.so.2 --inhibit-cache '
                      '--library-path "$1:/opt/radiance/lib" --list "$2"', LIB, CORE).decode()
    files = []
    for name in re.findall(r"^\s*([A-Za-z0-9._+-]+) => (/[^ ]+)", report, re.M):
        soname, path = name
        if not re.fullmatch(r"lib(?:avcodec|avformat|avutil|swresample|swscale|openh264|webp|dav1d|z)\.so\.[0-9]+", soname):
            continue
        check(path == f"{LIB}/{soname}", "wrong SONAME")
        files.append(soname)
    check(len(set(files)) == len(files) <= 9 and all(sum(f.startswith("lib"+n+".so.") for f in files) == 1 for n in NAMES),
          f"missing or unexpected FFmpeg payload {files}")
    expected = isolated('cd "$1"; shift; exec sha256sum "$@"', LIB, *files).decode().splitlines()
    for name in files:
        blob = isolated('exec cat "$1"', LIB + "/" + name)
        sha = hashlib.sha256(blob).hexdigest()
        check((sha + "  " + name) in expected and 0 < len(blob) < 64 << 20 and blob.startswith(b"\x7fELF"), "ELF mismatch")
        with (out / name).open("xb") as file:
            file.write(blob)
        print(sha, name)
    (work / "sdk/runtime.sha256").write_text("\n".join(expected) + "\n")


if __name__ == "__main__":
    check(len(sys.argv) == 2, "one private SDK directory required")
    root = Path(sys.argv[1])
    check(re.fullmatch(r"/tmp/s1-ds41-ffmpeg\.[a-zA-Z0-9]{8}", str(root)) and root.resolve() == root
          and root.stat().st_uid == os.getuid() and stat.S_IMODE(root.stat().st_mode) == 0o700, "temporary root")
    inspected = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", V84],
        text=True, timeout=10)
    check(inspected.strip() in (CONFIG, V84.split("@")[1]), "pull the published Linux amd64 v84 image first")
    extract(root)
