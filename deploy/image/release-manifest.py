#!/usr/bin/env python3
# [TAG_RAD1_V88] Match registry tags to a committed receipt before creating a release asset.
"""Read the public registry and committed build receipt. Write one JSON asset to stdout."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
IMAGE = "docker.io/vahpetr/llama-cpp-s1-fork"


def read(*args):
    return subprocess.check_output(args, cwd=ROOT, timeout=60)


def digest(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(tags, receipt, expected):
    require(re.fullmatch(r"sha256:[0-9a-f]{64}", expected), "supply the public image digest")
    cmd = ["skopeo", "inspect", "--raw", "--no-creds"]
    for tag in tags:
        raw = read(*cmd, "docker://" + IMAGE + ":" + tag)
        require(digest(raw) == expected, "different registry manifest for " + tag)
    m = json.loads(raw)
    cfg = read(*cmd, "--config", "docker://" + IMAGE + "@" + expected)
    require(m["config"]["digest"] == digest(cfg) == receipt["config"], "unexpected image config")
    c = json.loads(cfg)
    require((c["os"], c["architecture"]) == ("linux", "amd64"), "unexpected platform")
    ids = c["rootfs"]["diff_ids"]
    packed = json.dumps(ids, separators=(",", ":")).encode()
    require(len(m["layers"]) == len(ids) == receipt["layers"]
            and hashlib.sha256(packed).hexdigest() == receipt["diff_ids_sha256"], "unexpected layers")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", help="version such as v88")
    parser.add_argument("digest", help="sha256:... of the public Linux amd64 manifest")
    args = parser.parse_args()
    version = args.release
    require(re.fullmatch(r"v(?:8[89]|9[0-9]|[1-9][0-9]{2,3})", version), "unsupported release")
    commit = read("git", "rev-parse", "HEAD").decode().strip()
    require(re.fullmatch(r"[a-f0-9]{40}", commit), "invalid commit")
    number = read("git", "rev-list", "--count", commit).decode().strip()
    require(read("git", "rev-parse", "--is-shallow-repository") == b"false\n", "need full history")
    tag = f"s1-public-b{number}-{commit[:7]}"
    receipt = json.loads(read("git", "show", f"{commit}:deploy/image/runtime-{version}.json"))
    tags = [version, version + "k"]
    verify(tags, receipt, args.digest)
    data = dict(schema=1, release=version, repo="vahpetr/llama.cpp-s1-fork",
                commit=commit, tag=tag, image=IMAGE, config=receipt["config"],
                digest=args.digest, platform="linux/amd64", tags=tags,
                profiles={"media": dict(entrypoint="/opt/rad1/serve",
                                        config="/opt/rad1/vision/{alias}.yaml")},
                media={"qwen4": ["image", "video"], "flashnext": ["image", "video"],
                       "muse": ["image", "video"], "hy41": ["image", "video"],
                       "mistral5": ["image"], "deepseek41": ["image"]},
                defaults=dict(kv_prealloc=False))
    print(json.dumps(data, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
