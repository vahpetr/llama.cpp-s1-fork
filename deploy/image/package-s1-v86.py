#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""[TAG_RAD1_V86] Build a private RAD1 context from trusted local builds."""
import argparse
import json
import os
from pathlib import Path
import runpy
import shutil

HERE = Path(__file__).resolve().parent
EPOCH = 1798763040
base = runpy.run_path(str(HERE / "package-s1-v85.py"))
require, sha = base["require"], base["sha"]


def stage(args):
    history = args.work / "history"
    files = base["ledger"](history, 2)
    require(set(files) == {"bin/llama-rad1-direct", "bin/radiance"}, "unexpected history programs")
    roots = (args.work, args.fork, args.sdk, Path.home())
    banned = [os.fsencode(str(p) + "/") for p in roots if p != p.parent] + [b"BEGIN PRIVATE KEY"]
    # The v85 builder creates a new context and stages the seven GGML
    # binaries from this build along with the standard and aligned engines.
    base["stage"](args)
    root = args.context / "rad1"
    additions = {
        "ggml": HERE / "rad1-v86",
        "serve-history": HERE / "rad1-v86",
        "licenses/LICENSE.unicode": args.fork / "src/rad1-text/LICENSE.unicode",
        "licenses/NOTICE-v86.md": HERE / "NOTICE-v86.md",
        **{"history/" + name: history / name for name in files},
    }
    for name, src in additions.items():
        dst = root / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if name == "ggml":
            dst.chmod(0o644)
        shutil.copyfile(src, dst)
        dst.chmod(0o444 if name.startswith("licenses/") else 0o555)
        base["scan"](dst, banned)
    ledger = root / "runtime.sha256"
    entries = {p.relative_to(root).as_posix(): sha(p) for p in root.rglob("*") if p.is_file() and p != ledger}
    ledger.chmod(0o644)
    ledger.write_text("".join(f"{h}  {name}\n" for name, h in sorted(entries.items())))
    ledger.chmod(0o444)
    entries[ledger.name] = sha(ledger)
    for path in [root, *root.rglob("*")]:
        if path.is_dir():
            path.chmod(0o755)
        os.utime(path, (EPOCH, EPOCH))
    print("Staged v86", len(entries), "files, runtime.sha256", entries[ledger.name])
    return {"/opt/rad1/" + k: v for k, v in entries.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("stage",))
    for name in ("work", "context", "fork", "sdk"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--check-release", action="store_true",
                        help="also require the recorded v86 sources, Dockerfile and exact payload")
    args = parser.parse_args()
    for name in ("work", "fork", "sdk"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    payload = stage(args)
    if args.check_release:
        record = json.loads((HERE / "runtime-v86.json").read_text())
        require(sha(HERE / "flash-next-v86.Dockerfile") == record["dockerfile"], "Dockerfile mismatch")
        for name, digest in record["source_sha256"].items():
            require(sha(args.fork / name) == digest, "source mismatch " + name)
        expected = record["payload"]
        different = sorted(k for k in set(expected) | set(payload) if expected.get(k) != payload.get(k))
        require(not different, "release payload mismatch: " + ", ".join(different))
        print("Matched the v86 Dockerfile, recorded sources and", len(expected), "payload files.")


if __name__ == "__main__":
    main()
