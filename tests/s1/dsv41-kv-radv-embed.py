#!/usr/bin/env python3
"""[TAG_DSV41_KV_RADV] Emit C++17 constants for the four verified software test modules."""

import hashlib
from pathlib import Path
import struct
import sys


MODULES = (
    ("pack.spv", "4b7eaf8cc2ea6ea6ea9e414f17b99961888a7d7c7efb23338e58964c462784be"),
    ("score.spv", "7a2f670f0f6afc8d9caa3c5d055849f33ef1e9c84908030a66184ea21b7d134a"),
    ("gather.spv", "5ff6814afa2ff695d95af63b10dba80c4aac0bde35b1c9b74636b4a3e6157c24"),
    ("topk.spv", "e8cf73f11c422e496d380daef30f0edfb492100f17c2a096a9b115fb3415f2cf"),
)


def read_module(path, digest):
    with path.open("rb") as src:
        data = src.read(131073)
    if not 20 < len(data) <= 131072 or len(data) % 4 or hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit("refused module " + path.name)
    return struct.unpack("<%dI" % (len(data) // 4), data)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("expected directory containing the four reference modules")
    # Verify the entire set before emitting a single byte. Compile these exact
    # bytes into the diagnostic, with no second path lookup at run time.
    modules = [read_module(Path(sys.argv[1]) / name, digest) for name, digest in MODULES]
    for i, words in enumerate(modules):
        print(f"static constexpr uint shader_{i}[] = {{")
        for j in range(0, len(words), 8):
            print("    " + ", ".join(hex(w) for w in words[j:j + 8]) + ",")
        print("};")
    print("static constexpr struct { size_t bytes; const uint * code; } modules[] = {")
    for i in range(len(modules)):
        print(f"    {{sizeof(shader_{i}), shader_{i}}},")
    print("};")


if __name__ == "__main__":
    main()
