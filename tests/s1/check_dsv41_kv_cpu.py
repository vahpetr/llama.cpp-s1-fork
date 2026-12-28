"""Recompute the synthetic DSV41 codec and CPU graph checks. Python 3.10+."""

import bisect
import hashlib
import json
import math
import random
import struct
import subprocess
import sys
from pathlib import Path


E2M1 = (0., .5, 1., 1.5, 2., 3., 4., 6.)
E4M3 = tuple(i / 512 if i < 8 else (8 + i % 8) * 2.**(i // 8 - 10) for i in range(127))
F, U = struct.Struct("<f"), struct.Struct("<I")
ENDS = [1, 3, 7, 18, 31, 63] + list(range(64, 76))
BATCHES = list(zip([0] + ENDS[:-1], ENDS))


def f32(x):
    return F.unpack(F.pack(x))[0]


def bf16(x):
    u = U.unpack(F.pack(x))[0]
    rounded = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000
    assert u & 0x7f800000 != 0x7f800000 and rounded & 0x7f800000 != 0x7f800000
    return F.unpack(U.pack(rounded))[0]


def cast(x, table):
    """Saturate finite magnitudes, break exact ties toward the even code."""
    a = min(abs(x), table[-1])
    i = bisect.bisect_left(table, a)
    if i:
        mid = (table[i-1] + table[i]) * .5
        i -= int(a < mid or (a == mid and i & 1))
    return i


def put(row):
    return struct.pack(f"<{len(row)}f", *row)


def get(data):
    return struct.unpack(f"<{len(data)//4}f", data)


def chunks(data, n):
    assert len(data) % n == 0
    return [data[i:i+n] for i in range(0, len(data), n)]


def expected(row, width):
    """Compute independent packed bytes and BF16 reconstruction from post-RoPE FP32."""
    assert width in (0, 64, 512) and len(row) == width + 128
    out = bytearray()
    restored = []
    for part, size, groups in ((row[:width], 16, 4), (row[width:], 32, 1)):
        for block in chunks(part, size * groups):
            payload = bytearray()
            for group in chunks(block, size):
                xs = [bf16(x) for x in group]
                peak = max(map(abs, xs))
                if size == 16:
                    byte = cast(f32(max(peak, 6 / 512) / 6), E4M3)
                    scale = E4M3[byte]
                else:
                    bits = U.unpack(F.pack(max(peak, 6 * 2.**-126) * f32(1 / 6)))[0]
                    byte = (bits >> 23) + int(bool(bits & 0x7fffff))
                    scale = 2.**(byte - 127)
                out.append(byte)
                codes = []
                for x in xs:
                    i = cast(f32(x / scale), E2M1)
                    codes.append(i | (8 if math.copysign(1, x) < 0 else 0))
                    restored.append(bf16(math.copysign(E2M1[i] * scale, x)))
                half = size // 2
                payload.extend(a | (b << 4) for a, b in zip(codes[:half], codes[half:]))
            out.extend(payload)
    return bytes(out), put(restored)


def samples():
    rng = random.Random(1214)
    for width in (0, 64, 512):
        n = 128 + width
        for a in (0., -0., 6 * 2.**-126, 6 / 512, 9 / 512, 448 * 6, 1.e8):
            yield width, [a] * n
        yield width, [6., -6., .25, -.25, .75, -.75, 1.25, 1.75, 2.5, 3.5, 5., -.0,
                      0., -.1, -1.2, -2.5] * (n // 16)
        for _ in range(32):
            yield width, get(put([rng.uniform(-1, 1) * 2.**rng.randrange(-10, 10) for _ in range(n)]))


def codec(binary):
    rows = list(samples())
    inp = b"".join(struct.pack("<I", w) + put(v) for w, v in rows)
    out = subprocess.check_output([binary], input=inp)
    pos = 0
    for i, (w, v) in enumerate(rows):
        packed, decoded = expected(v, w)
        for data in (packed, decoded):
            assert out[pos:pos+len(data)] == data, (i, w)
            pos += len(data)
    assert pos == len(out)
    return dict(rows=len(rows), bytes=len(out), sha256=hashlib.sha256(out).hexdigest())


def masks(data):
    result = []
    for row in chunks(get(data), 256):
        assert all(x == 0 or x == -math.inf for x in row)
        result.append(frozenset(i for i, x in enumerate(row) if x == 0))
    return result


def selection(ix, selected, blocks=None, block_size=4):
    rows = chunks(struct.unpack("<1800i", ix), 8)
    assert len(rows) == 225 and len(selected) == 300
    picked = iter(rows)
    block_rows = iter(chunks(struct.unpack("<300i", blocks), 4)) if blocks is not None else None
    masked = iter(selected)
    sliced = 0
    for a, b in BATCHES:
        retained = {}
        # Layers 2, 4 and 5 score independently. Layer 3 reuses layer 2.
        for il in (2, 3, 4, 5):
            for i in range(a, b):
                visible = (i + 1) // (2 if il < 4 else 1)
                if il != 3:
                    ids = next(picked)
                    assert len(set(ids)) == 8 and min(ids) >= 0 and max(ids) < 256
                    retained[i] = {j for j in ids if j < visible}
                kept = next(masked)
                assert kept == retained[i] and len(kept) == min(visible, 8)
                if block_rows and il == 5:
                    candidates = next(block_rows)
                    assert len(set(candidates)) == 4 and min(candidates) >= 0 and max(candidates) < 256 // block_size
                    assert all(j // block_size in candidates for j in kept) and i // block_size in candidates
                    assert sum(block * block_size < visible for block in candidates) == min(i // block_size + 1, 4)
                sliced += len(kept) < visible
    assert sliced == 250
    return sliced


def error(left, right):
    a, b = map(get, (left, right))
    assert len(a) == len(b) == 18 * 128 and all(map(math.isfinite, a + b))
    diff = [x - y for x, y in zip(a, b)]
    matched = 0
    kl = []
    for x, y in zip(chunks(a, 128), chunks(b, 128)):
        matched += x.index(max(x)) == y.index(max(y))
        x0, y0 = max(x), max(y)
        weights = [math.exp(v - x0) for v in x]
        z = math.fsum(weights)
        d = math.log(math.fsum(math.exp(v - y0) for v in y) / z)
        kl.append(d + math.fsum(p * ((s - x0) - (t - y0)) for p, s, t in zip(weights, x, y)) / z)
    return dict(count=len(a), changed=sum(d != 0 for d in diff), same_argmax=matched,
                rmse=math.sqrt(math.fsum(d*d for d in diff) / len(diff)),
                max_abs=max(map(abs, diff)), mean_kl=math.fsum(kl) / len(kl))


def verify(label, width):
    assert width in (64, 512)
    heads, block_size = (32, 8) if width == 512 else (64, 4)
    f32_bytes = (width + 128) * 4
    physical = (width // 64) * 36 + 68
    files = {}

    def read(mode, key):
        p = Path(f"{label}.{mode}.{key}")
        data = p.read_bytes()
        files[p.name] = hashlib.sha256(data).hexdigest()
        return data

    base = {k: read("default", k) for k in ("ix", "mask", "logits")}
    packed = {k: read("packed", k) for k in (*base, "valid", "block", "rows", "iq")}
    qdq = {k: read("qdq", k) for k in (*base, "valid", "block")}
    assert all(v == packed[k] for k, v in qdq.items())
    m0, m1 = masks(base["mask"]), masks(packed["mask"])
    selection(base["ix"], m0)
    sliced = selection(packed["ix"], m1, packed["block"], block_size)

    # Check every physical write, including the eight dummy writes.
    rows = chunks(packed["rows"], f32_bytes + physical)
    valid = chunks(packed["valid"], f32_bytes)
    assert len(rows) == 120 and len(valid) == 2860
    restored = []
    for i, row in enumerate(rows):
        data, out = expected(get(row[:f32_bytes]), width)
        assert data == row[f32_bytes:], i
        restored.append(out)

    # Rebuild visible rows from the absolute positions and compressor ratios.
    stored = {2: [], 4: []}
    j = k = 0
    for a, b in BATCHES:
        for il in (2, 3, 4, 5):
            n, owner = (2, 2) if il < 4 else (1, 4)
            if il == owner:
                stored[il] += restored[j:j + (b // n - a // n)]
                j += (b - a + n - 1) // n
            data = stored[owner]
            assert len(data) == b // n and valid[k:k+len(data)] == data, (il, a, b)
            k += len(data)
    assert j == 120 and k == 2860
    iq = chunks(packed["iq"], 1024)
    assert len(iq) == 75 * 3 * heads
    for i, row in enumerate(iq):
        assert expected(get(row[:512]), 0)[1] == row[512:], i

    metrics = {}
    for line in Path(label + ".report").read_text().splitlines():
        fields = line.split()
        name = fields[0].removeprefix(label + ".")
        assert name in ("default", "qdq", "packed") and name not in metrics
        metrics[name] = {a: int(b) for a, b in (s.split("=") for s in fields[1:])}
    assert [v["comp"] for v in metrics.values()] == [2 * 256 * n for n in (f32_bytes // 2, f32_bytes, physical)]
    assert all(v["comp"] == v["comp_alloc"] for v in metrics.values())
    assert all(v["raw"] == 6 * 256 * width * 2 for v in metrics.values())
    for mode in ("qdq", "packed"):
        assert metrics[mode]["tmp"] == 256 * f32_bytes
        assert metrics[mode]["iqtmp"] == 32 * heads * 128 * 4
        assert metrics[mode]["queries"] == len(iq)
    assert len({v["layout"] for v in metrics.values()}) == 3
    assert metrics["packed"]["context"] < metrics["default"]["context"]
    assert not metrics["packed"]["state"] and not metrics["qdq"]["state"] and metrics["default"]["state"]
    assert metrics["packed"]["dummy"] == 8 and metrics["packed"]["hidden"] == 15572
    for key, digest in files.items():
        second = Path(key.replace(label + ".", label + "2."))
        assert hashlib.sha256(second.read_bytes()).hexdigest() == digest
    return dict(width=width, measurements=metrics, vs_qdq=error(qdq["logits"], packed["logits"]),
                vs_f16=error(base["logits"], packed["logits"]), effective_rows=sum(map(len, m1)),
                overlap_with_f16=sum(len(x & y) for x, y in zip(m0, m1)),
                changed_masks=sum(x != y for x, y in zip(m0, m1)), sliced=sliced,
                iq_rows=len(iq), writes=len(rows), visible_restores=len(valid))


if __name__ == "__main__":
    if not __debug__ or sys.byteorder != "little":
        raise SystemExit("Requires assertions and a little-endian host")
    if len(sys.argv) == 3 and sys.argv[1] == "--codec":
        result = codec(sys.argv[2])
    elif sys.argv[1:] in (["--graph"], ["--graph", "--dsv41-kv-d512"], ["--graph", "--s1-kv-d512"]):
        width = 512 if len(sys.argv) == 3 else 64
        result = {name: verify(name, width) for name in ("quant", "s1")}
    else:
        raise SystemExit("Expected --codec BINARY or --graph [--dsv41-kv-d512]")
    print(json.dumps(result, indent=2, allow_nan=False))
