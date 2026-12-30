#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fetch only the published T2 RAD1 directory + vocabulary and three bounded layer-0 ranges."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

REV = "dbebfaa14bb7baa5a982efe19b60418e62ff2369"
URL = ("https://huggingface.co/AlwaysFartin/Hy4.1-Flash-Unc-IQR4-W4NL-ENGFP8-DFly/"
       f"resolve/{REV}/Hy4.1-Flash-Unc-IQR4-W4NL-ENGFP8-DFly-T2.rad")
FILE_SHA = "27e8959caf1262d120b6b8c1c4100c50d591c89d5eae5e8dba685e63bef9ff85"
FILE_BYTES = 152_103_153_664
# Ranges are half-open. Exclude both the dense FFN and hc_ffn.
SPANS = {
    "hy41.prefix": (0, 14_680_064, "e167d63aca0e4d9937e63398363bfa202e1e338feea7fc3d67f831c420404dc2"),
    "attention.bin": (65_814_933_504, 65_956_909_184, "32b62947c3431da7aa2719695f4ea701266800a03ad71ac4050dab42d907ba88"),
    "hyper.bin": (66_211_733_504, 66_212_130_824, "23fb52c088012bb473036c39ce9de74a0fbc8f7388b3e6092daf12d8cf55336f"),
    "index.bin": (66_212_536_320, 66_217_758_720, "a12e44b5dcf15590c064961568e00930236195f352b609f8292f448e17d92883"),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


class Redirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, message, headers, url):
        loc = urlsplit(url)
        check(loc.scheme == "https" and loc.hostname
              and (loc.hostname == "huggingface.co" or loc.hostname.endswith(".hf.co"))
              and not loc.username and not loc.password and loc.port in (None, 443), "redirect")
        if req.full_url == URL:
            check(headers.get("x-repo-commit") == REV and headers.get("x-linked-size") == str(FILE_BYTES)
                  and headers.get("x-linked-etag", "").strip('"') == FILE_SHA, "unexpected artifact identity")
        return super().redirect_request(req, fp, code, message, headers, url)


def transfer(response, file, lo, hi, digest):
    check(response.status == 206 and response.headers.get("Content-Range") == f"bytes {lo}-{hi-1}/{FILE_BYTES}"
          and response.headers.get("Content-Encoding", "identity") == "identity"
          and response.headers.get("Content-Length", str(hi-lo)) == str(hi-lo), "expected exact HTTP 206")
    left = hi-lo
    sha = hashlib.sha256()
    while left:
        block = response.read(min(1 << 20, left))
        check(block, "truncated range")
        left -= len(block)
        sha.update(block)
        file.write(block)
    check(not response.read(1), "excess body length")
    value = sha.hexdigest()
    check(value == digest, "range digest")
    return value


def fetch(work, name):
    lo, hi, digest = SPANS[name]
    if (work/name).exists():
        check(digest and (work/name).stat().st_size == hi-lo and sha_file(work/name) == digest, "existing file")
        return
    request = Request(URL, headers={"Range": f"bytes={lo}-{hi-1}", "Accept-Encoding": "identity"})
    with build_opener(Redirect()).open(request, timeout=30) as resp, tempfile.NamedTemporaryFile(dir=work) as f:
        value = transfer(resp, f, lo, hi, digest)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, work/name)
    print(name, hi-lo, value, flush=True)


def sha_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def metadata(prefix):
    check(len(prefix) == SPANS["hy41.prefix"][1] and hashlib.sha256(prefix).hexdigest() == SPANS["hy41.prefix"][2],
          "prefix digest")
    header = struct.unpack_from("<II29Q", prefix)
    check(prefix[:4] == b"RAD1" and header[1] == 2 and header[2] == FILE_BYTES
          and header[13] == 43661 and header[22] == len(prefix), "RAD1 layout")
    tensors, sizes = {}, {}
    for i in range(header[13]):
        name, quant, opts, enc, rank, *r = struct.unpack_from("<3QII6qiiiI5Q", prefix, header[12]+136*i)
        off = header[8]+name
        name = prefix[off:prefix.index(b"\0", off)].decode()
        size = r[12]
        if ".engram_table.weight" in name:
            group = "engram"
        elif "_exps." in name:
            group = "experts"
        else:
            group = "other"
        sizes[group] = sizes.get(group, 0) + size
        for key, file in (("attn_", "attention.bin"), ("hc_attn.", "hyper.bin"), ("index_", "index.bin")):
            if not name.startswith("blk.0."+key):
                continue
            lo, hi, _ = SPANS[file]
            check(r[9] == 1 and lo <= r[11] and r[11]+size <= hi and size > 0 and enc in (2, 4)
                  and struct.unpack_from("<QQ", prefix, header[14]+16*r[10]) == (r[11], size), "plane")
            tensors[name] = dict(file=file, offset=r[11]-lo, length=size, shape=r[:rank],
                                 dtype="f32" if enc == 2 else "bf16")
    check(len(tensors) == 24 and sizes["engram"] == 64_680_629_280, "T2 tensor inventory")
    for file, (lo, hi, _) in list(SPANS.items())[1:]:
        span = [t for t in tensors.values() if t["file"] == file]
        check(min(t["offset"] for t in span) == 0
              and max(t["offset"]+t["length"] for t in span) == hi-lo, "span boundaries")
    return dict(revision=REV, spans=SPANS, sizes=sizes, tensors=tensors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--fetch", action="store_true", help="explicit network opt-in, HTTP 206 only")
    parser.add_argument("--layer0", action="store_true")
    args = parser.parse_args()
    work = args.work
    check(work.is_dir() and work == work.resolve() and work.stat().st_uid == os.getuid()
          and not work.stat().st_mode & 0o022, "private directory")
    for name, (lo, hi, digest) in SPANS.items():
        if name != "hy41.prefix" and not args.layer0:
            continue
        if args.fetch:
            fetch(work, name)
        file = work/name
        check(not file.is_symlink() and file.is_file() and file.stat().st_size == hi-lo
              and sha_file(file) == digest, "fixture file")
        if name == "hy41.prefix":
            result = metadata(file.read_bytes())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
