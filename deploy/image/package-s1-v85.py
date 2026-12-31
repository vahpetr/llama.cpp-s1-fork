#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""[TAG_S1_RAD_V85] Prepare one RAD1 build context from local, trusted artifacts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil

HERE = Path(__file__).resolve().parent
EPOCH = 1798675200
PROFILES = ("flashnext", "flashnext-fixed", "mistral5", "mistral5-aligned", "qwen4",
            "qwen4-auto", "muse", "deepseek41", "hy41", "hy41-dfly")
MATH = {"hipblas": "libhipblas.so.3", "hipblaslt": "libhipblaslt.so.1",
        "rocblas": "librocblas.so.5", "rocsolver": "librocsolver.so.0",
        "rocprofiler-sdk-roctx": "libroctx64.so.4", "rocroller": "librocroller.so.1"}
LICENSES = ("LICENSE", "NOTICE", "LICENSE.ggml", "IMPORT.md", "MODELS.md",
            "vendor/llama/LICENSE", "vendor/yyjson/LICENSE", "vendor/cpp-httplib/LICENSE",
            "vendor/rapidyaml/LICENSE.txt", "core/server/adapters/LICENSE.lfm",
            "dashboard/THIRD-PARTY-LICENSES.txt")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ledger(root, n):
    lines = (root / "runtime.sha256").read_text().splitlines()
    items = {name: h for h, name in (line.split() for line in lines)}
    require(len(items) == len(lines) == n, "unexpected artifact count")
    for name, h in items.items():
        path = (root / name).resolve(strict=True)
        require(path.is_relative_to(root) and sha(path) == h, "unexpected artifact " + name)
    return items


def profiles(src):
    cfg = runpy.run_path(str(src / "tools/rad1-direct/model-config.py"))
    for name in PROFILES:
        model = name.split("-")[0]
        template = cfg["TEMPLATES"] / (model + ".yaml.in")
        require(sha(template) == cfg["PROFILES"][model][2], "changed profile")
        data = template.read_text()
        substitutions = [("@PORT@", "18081"), ("@MODEL@", '"/model.rad"')]
        if name == "flashnext":
            substitutions.append(("draft-depth: fixed", "draft-depth: adaptive"))
        if model == "qwen4":
            substitutions.append(("max-num-seqs: 1", "max-num-seqs: 2"))
        if name == "qwen4":
            substitutions.append(("ngram-placement: auto", "ngram-placement: disk"))
        if name == "mistral5-aligned":
            substitutions.append(("checkpoint-slots:", "prefill-span: 2\n    checkpoint-slots:"))
        if name == "hy41-dfly":
            substitutions.append(("num-speculative-tokens: 0", "num-speculative-tokens: 3"))
        for old, new in substitutions:
            require(data.count(old) == 1, "unexpected template " + name)
            data = data.replace(old, new)
        yield name, data


def scan(path, banned):
    with path.open("rb") as f:
        tail = b""
        while block := f.read(1024 * 1024):
            chunk = tail + block
            require(not any(w in chunk for w in banned), "private content in " + str(path))
            tail = chunk[-max(map(len, banned)):]


def stage(a):
    work, src, sdk = (p.resolve(strict=True) for p in (a.work, a.fork, a.sdk))
    # Keep local build paths out of executables, metadata and licenses.
    roots = (work, src, sdk, Path.home())
    banned = [os.fsencode(str(p) + "/") for p in roots if p != p.parent]
    banned.append(b"BEGIN PRIVATE KEY")
    root = a.context / "rad1"
    a.context.mkdir(mode=0o700)
    root.mkdir()
    artifacts = {}
    base = work / "base"
    core = ledger(base, 15)
    for name in ("fast", "aligned"):
        ledger(work / name, 2 if name == "fast" else 3)

    def put(src, rel, executable=False):
        target = root / rel
        require(target.resolve().is_relative_to(root.resolve()) and not target.exists(), rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(src, str):
            target.write_text(src)
        else:
            require(src.is_file() and src.stat().st_size > 0, "missing " + rel)
            shutil.copyfile(src, target)
        target.chmod(0o555 if executable else 0o444)
        scan(target, banned)
        artifacts[rel] = sha(target)

    for name in ("serve", "direct", "ggml"):
        put(HERE / "rad1-v85", name, True)
    for name, text in profiles(src):
        put(text, "profiles/" + name + ".yaml")
    for rel in LICENSES:
        put(base / "licenses" / rel, "licenses/" + rel)
    for mode, build in (("standard", "fast"), ("aligned", "aligned")):
        for name in ("radiance", "llama-rad1-direct"):
            put(work / build / "bin" / name, f"{mode}/bin/{name}", True)
    put(work / "aligned/radiance_home/architectures/mistrallarge5.so",
        "aligned/architectures/mistrallarge5.so", True)
    for name in core:
        if name.startswith("radiance_home/kernels/"):
            dest = name.replace("radiance_home/", "common/")
        elif name.startswith("radiance_home/architectures/"):
            dest = name.replace("radiance_home/", "standard/")
        elif name.startswith("optional/"):
            dest = name
        else:
            require(name in ("bin/radiance", "bin/llama-rad1-direct"), name)
            continue
        require(name.endswith(".so"), name)
        put(base / name, dest, True)

    for name in ("libggml-base.so.0", "libggml-cpu.so.0", "libggml-hip.so.0",
                 "test-rad1-ggml", "test-rad1-ggml-expert", "test-rad1-ggml-hip",
                 "test-rad1-ggml-expert-hip"):
        file = work / "ggml/bin" / name
        require(file.resolve().parent == file.parent, name)
        put(file, "ggml-bin/" + name, True)
    for dep, name in MATH.items():
        put(sdk / "share/doc" / dep / "LICENSE.md", f"licenses/rocm/{dep}/LICENSE.md")
        put(sdk / "lib" / name, "math/" + name, True)
    for lib in ("rocblas", "hipblaslt"):
        folder = sdk / "lib" / lib / "library/gfx1151"
        for file in sorted(folder.iterdir()):
            require(file.suffix in (".co", ".hsaco", ".dat", ".txt") and not file.is_symlink(),
                    "unexpected math asset " + file.name)
            put(file, "math/" + str(file.relative_to(sdk / "lib")))
    rr = "hipblaslt/library/rr_custom_kernels.co"
    put(sdk / "lib" / rr, "math/" + rr)
    put("".join(f"{h}  {name}\n" for name, h in sorted(artifacts.items())), "runtime.sha256")
    for file in [root, *root.rglob("*")]:
        if file.is_dir():
            file.chmod(0o755)
        os.utime(file, (EPOCH, EPOCH))
    print("Staged", len(artifacts), "files, runtime.sha256", artifacts["runtime.sha256"], flush=True)
    return {"/opt/rad1/" + k: v for k, v in sorted(artifacts.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("stage",))
    for name in ("work", "context", "fork", "sdk"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--check-release", action="store_true",
                        help="also require the recorded v85 source and payload hashes")
    args = parser.parse_args()
    payload = stage(args)
    if args.check_release:
        record = json.loads((HERE / "runtime-v85.json").read_text())
        for name, digest in record["sources"].items():
            require(sha(args.fork / "tools/rad1-direct" / name) == digest, "source mismatch " + name)
        expected = record["payload"]
        different = sorted(k for k in set(expected) | set(payload) if expected.get(k) != payload.get(k))
        require(not different, "release payload mismatch: " + ", ".join(different))
        print("Matched all recorded sources and", len(expected), "payload files.")


if __name__ == "__main__":
    main()
