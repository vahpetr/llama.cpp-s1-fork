#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate a closed, checked table of offsets. No dynamic tensor names or code from model data."""
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t2

directory = Path("/probe")
for name, (lo, hi, digest) in t2.SPANS.items():
    path = directory/name
    t2.check(path.is_file() and path.stat().st_size == hi-lo and t2.sha_file(path) == digest, "range "+name)
items = t2.metadata((directory/"hy41.prefix").read_bytes())["tensors"]
print("static const struct {const char *name,*file; long offset,bytes;} weights[]={")
for name, tensor in items.items():
    t2.check(re.fullmatch(r"blk[.]0[.][a-z._]+", name), "unexpected name")
    file = tensor["file"]
    t2.check(file in ("attention.bin", "index.bin", "hyper.bin"), "unexpected range")
    print(f'    {{"{name[6:]}", "/probe/{file}", {tensor["offset"]}, {tensor["length"]}}},')
print("};")
