#!/usr/bin/env python3
"""[TAG_RAD1_CATALOG] Independent RAD1 v2 dump for known BPE fixtures.

Use --check BUILD/bin/test-rad1 FILE to compare directly, or redirect the TSV
to a private file. The dump includes vocabulary, templates and weight samples.
Layouts follow abi/rad_{format,encoding,types}.h in Radiance 9de96b5f.
"""

import argparse
from collections import Counter
from itertools import zip_longest
from math import prod
import os
from struct import Struct
import subprocess
import sys


HEADER = Struct("<4sI6Q18Q48x")
ENTRY = Struct("<3Q2I6q3iI3Q16x")
PLANE = Struct("<QQ")
ENCODING = Struct("<24s24si4x512s")
LAYOUT = Struct("<24sII4q")
VOCAB = Struct("<4I5Q6i2I2Q24x")
# Packed bits per element for the core dtypes in these fixtures.
BITS = {1: 32, 2: 16, 3: 16, 4: 8, 8: 8, 9: 8, 11: 32, 12: 64, 13: 32,
        18: 4, 19: 4, 20: 2, 21: 8, 22: 1, 24: 3, 26: 5, 27: 6, 28: 6}


def plane_bytes(layout, shape):
    _, dtype, table, br, bc, nr, nc = layout
    if not table:
        rows, cols = (prod(shape[:-1]), shape[-1]) if shape else (1, 1)
        nr = (rows + br - 1) // br if br else 1
        nc = (cols + bc - 1) // bc if bc else 1
    # Each row starts on a byte even when the last code leaves padding.
    return nr * ((nc * BITS[dtype] + 7) // 8)


def records(f):
    size = os.fstat(f.fileno()).st_size

    def read(offset, length):
        if offset + length > size or length > (64 << 20):
            raise ValueError(f"unexpected fixture range {offset}+{length}")
        f.seek(offset)
        data = f.read(length)
        if len(data) != length:
            raise EOFError(f"short read at {offset}")
        return data

    magic, version, declared, *fields = HEADER.unpack(read(0, HEADER.size))
    if (magic, version, declared) != (b"RAD1", 2, size):
        raise ValueError("expected a complete RAD1 v2 file")
    (strings, nbytes, meta, nm, directory, nd, planes, np, encodings, ne,
     vocab, _, profiles, nprof, payload, _, _, aux_bytes) = fields[5:]
    blob = read(strings, nbytes)

    def string(pos):
        return blob[pos:blob.index(b"\0", pos)]

    yield "H", version, size, *map(string, fields[:5]), nm, nd, np, ne
    kv = Struct("<QI4xQ")
    for key, kind, value in kv.iter_unpack(read(meta, nm * kv.size)):
        yield "M", string(key), kind, string(value) if kind == 2 else value

    formats = []
    for scheme, transform, count, raw in ENCODING.iter_unpack(read(encodings, ne * ENCODING.size)):
        layouts = list(LAYOUT.iter_unpack(raw))[:count]
        formats.append(layouts)
        row = ["E", scheme.rstrip(b"\0"), transform.rstrip(b"\0"), count]
        for role, *geometry in layouts:
            row.extend((role.rstrip(b"\0"), *geometry))
        yield row

    plane_table = read(planes, np * PLANE.size)
    samples = []
    for i, entry in enumerate(ENTRY.iter_unpack(read(directory, nd * ENTRY.size))):
        name, quantizer, options = map(string, entry[:3])
        enc, rank = entry[3:5]
        shape = entry[5:5 + rank]
        layer, expert, slot, count, first, offset, length = entry[11:]
        row = ["D", name, quantizer, options, enc, rank, *shape, layer, expert, slot, count, first, offset, length]
        sample = (layer == 0 and expert == 0) or (expert < 0 and name.startswith(b"blk.0."))
        if count != len(formats[enc]) or first + count > np:
            raise ValueError(f"invalid plane count at entry {i}")
        for j in range(count):
            start, n = PLANE.unpack_from(plane_table, (first + j) * PLANE.size)
            in_range = payload <= offset <= start < start + n <= offset + length <= size
            if not in_range or n != plane_bytes(formats[enc][j], shape):
                raise ValueError(f"invalid geometry at entry {i}, plane {j}")
            row.extend((start, n))
            if sample:
                if len(samples) >= 1024:
                    raise ValueError("too many planes to sample")
                samples.append((i, j, start, n))
        yield row

    kind, nt, nb, ns, texts, scores, types, merges, steps, *params = VOCAB.unpack(read(vocab, VOCAB.size))
    if kind != 1 or scores or aux_bytes:
        raise ValueError("expected a single BPE vocabulary")
    template, flags = params[-2:]
    yield "V", kind, nt, nb, ns, *params[:-2], flags, string(template)
    text_offsets = Struct("<Q")
    offsets = read(texts, nt * text_offsets.size)
    token_types = read(types, nt) if types else None
    for i, (pos,) in enumerate(text_offsets.iter_unpack(offsets)):
        yield "T", token_types[i] if token_types is not None else 1, string(pos)
    pair = Struct("<II")
    for left, right in pair.iter_unpack(read(merges, nb * pair.size)):
        yield "B", left, right
    step = Struct("<IIQQq")
    for op, flags, a, b, arg in step.iter_unpack(read(steps, ns * step.size)):
        yield "S", op, flags, string(a), string(b), arg

    for i, j, start, n in samples:
        width = min(n, 16)
        yield "X", i, j, read(start, width), read(start + n - width, width)
    profile = Struct("<iiI4x")
    for layer, expert, share in profile.iter_unpack(read(profiles, nprof * profile.size)):
        yield "P", layer, expert, share


def lines(f):
    for record in records(f):
        fields = (x.hex() if isinstance(x, bytes) else str(x) for x in record)
        yield ("\t".join(fields) + "\n").encode("ascii")


def compare(expected, actual):
    counts = Counter()
    for line, (ref, got) in enumerate(zip_longest(expected, actual, fillvalue=b""), 1):
        if ref != got:
            k = next(i for i, (a, b) in enumerate(zip_longest(ref, got)) if a != b)
            raise ValueError(f"row {line}, byte {k}: expected {ref[k:k+32]!r}, got {got[k:k+32]!r}")
        counts[ref[:1].decode()] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", metavar="TEST_RAD1")
    parser.add_argument("file")
    args = parser.parse_args()
    with open(args.file, "rb", buffering=0) as f:
        if not args.check:
            sys.stdout.buffer.writelines(lines(f))
            return
        cmd = [args.check, "--dump", args.file]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
            counts = compare(lines(f), proc.stdout)
        if proc.returncode:
            raise SystemExit(f"test-rad1 exited with status {proc.returncode}")
    print("Matched", sum(counts.values()), "rows", *(f"{k}={v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
