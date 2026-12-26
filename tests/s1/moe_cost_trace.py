#!/usr/bin/env python3
"""Check an explicitly synthetic MCT1 and its .cost companion. Emit aggregates only."""
# [TAG_MOE_TRACE_CHECK] S1 0567 single-victim replay.

import argparse
import itertools
import json
import math
import os
import re
import stat
import struct
import sys
from collections import Counter, OrderedDict, defaultdict, deque

MAX_INPUT = 32 * 1024**2
MAX_KEYS = 524288
MAX_US = 60_000_000
TTL_US = 120_000_000


def need(ok):
    if not ok:
        raise ValueError("incomplete or inconsistent synthetic MoE trace")


def open_trace(path):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    stream = os.fdopen(fd, "rb")
    meta = os.fstat(fd)
    if not stat.S_ISREG(meta.st_mode) or not 0 < meta.st_size <= MAX_INPUT:
        stream.close()
        need(False)
    return stream


def take(src, fmt):
    codec = struct.Struct("<" + fmt)
    return codec.unpack(src.read(codec.size))


def fields(src, name, count):
    line = src.readline(256)
    need(line.endswith(b"\n") and len(line) < 256)
    parts = line[:-1].split(b" ")
    need(parts[0] == name and len(parts) == count + 1)
    need(all(re.fullmatch(rb"-1|0|[1-9][0-9]{0,19}", x) for x in parts[1:]))
    return tuple(map(int, parts[1:]))


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


class Replay:
    """Independent host ClassLRU. Finish reading a decision before accepting its prices."""

    def __init__(self, experts, slots, stride, active):
        self.experts, self.capacity, self.stride = experts, slots, stride
        self.active = active
        self.classes = [OrderedDict() for _ in range(8)]
        self.locations = {}
        self.clock = Counter()
        self.freq, self.last = {}, {}
        self.readings = defaultdict(lambda: deque(maxlen=3))

    def age(self, key):
        return self.clock[key[0]] - self.last[key]

    def install(self, key, slot):
        group = min(7, int(f32(math.log2(self.freq[key]))))
        self.classes[group][key] = slot
        self.locations[key] = group

    def choose(self, selected, eligible, now):
        if len(self.locations) < self.capacity:
            return len(self.locations), (-1, -1)

        best = -1
        for c, queue in enumerate(self.classes):
            key = next((k for k in queue if k not in selected), None)
            if key is not None and math.ldexp(self.age(key), -c) > best:
                victim, best = key, math.ldexp(self.age(key), -c)
        need(best >= 0)
        queue = self.classes[self.locations[victim]]
        age = self.age(victim)
        choice, proposal = victim, (-1, -1)

        def fresh(k):
            samples = self.readings[k]
            return len(samples) == 3 and now - TTL_US <= samples[0][0] <= samples[-1][0] <= now

        if eligible and 2 <= age <= 256 and fresh(victim):
            rest = iter(queue)
            for key in rest:
                if key == victim:
                    break
            for key in itertools.islice(rest, 8):
                if key in selected or not max(2, age - age//4) <= self.age(key) <= age:
                    continue
                if fresh(key) and min(s[1] for s in self.readings[victim]) > 2*max(s[1] for s in self.readings[key]) + 50:
                    proposal = queue[victim], queue[key]
                    if self.active:
                        choice = key
                    break
        del self.locations[choice]
        return queue.pop(choice), proposal

    def predict(self, layer, ids, n, start):
        """Use completed readings only, before looking at this step's receipt."""
        selected = dict.fromkeys((layer, e) for e in ids)
        need(len(selected) <= self.capacity)
        missing = []
        for key in selected:
            decay = f32(2**(-f32(self.age(key))/128)) if key in self.last else 0
            self.freq[key] = f32(self.freq.get(key, 0)*decay + 1)
            self.last[key] = self.clock[layer]
            if key in self.locations:
                self.install(key, self.classes[self.locations[key]].pop(key))
            else:
                missing.append(key)
        proposal = (-1, -1)
        plan = []
        for key in sorted(missing):
            slot, proposal = self.choose(selected, n == 1 and len(missing) == 1, start)
            self.install(key, slot)
            plan.append((key[1], slot))
        self.clock[layer] += n
        return len(selected) - len(missing), plan, proposal

    def step(self, layer, ids, n, start, end, hits, rows, proposal):
        predicted = self.predict(layer, ids, n, start)
        need(predicted == (hits, [(e, s) for e, s, _ in rows], proposal))
        self.record(layer, n, start, end, rows)

    def record(self, layer, n, start, end, rows):
        for i, (expert, slot, us) in enumerate(rows):
            need(0 <= us <= MAX_US and (not us or n == 1 and end > start))
            history = self.readings[layer, expert]
            if not us:
                history.clear()
                continue
            # Adjacent physical and logical rows are coalesced by the real uploader.
            for j in (i - 1, i + 1):
                if 0 <= j < len(rows):
                    need((expert - rows[j][0], slot - rows[j][1]) != (i - j, i - j))
            history.append((end, us))


def verify(mct, log):
    need(mct.read(4) == b"MCT1")
    layers, width, count = take(mct, "3I")
    mode, groups = fields(log, b"MCOST1", 2)
    need(mode in (1, 2) and groups == count and 0 < groups <= 128 and 0 < layers <= 65536 and 0 < width <= 4096)
    owner, banks = {}, []
    total_keys = host = 0
    device = None
    for i in range(count):
        dev, experts, size = take(mct, "3I")
        total_keys += layers*experts
        need(0 < size <= layers and width <= experts and total_keys <= MAX_KEYS)
        for layer in take(mct, f"{size}I"):
            need(layer < layers and layer not in owner)
            owner[layer] = i
        split, total, group_size, host_size, alignment, tensors = take(mct, "dd3QI")
        need(math.isfinite(total) and 0 < split <= total and 0 < alignment and not alignment & (alignment - 1))
        need(2 <= tensors <= 4 and group_size <= host_size)
        if device is None:
            device = dev, host_size
        need(device == (dev, host_size))
        host += group_size
        strides = take(mct, f"{tensors}Q")
        ig, slots, stride = fields(log, b"G", 3)
        need(ig == i and width <= slots <= size*experts and stride == sum(strides) and all(strides))
        need(stride*size*experts <= group_size)
        banks.append(Replay(experts, slots, stride, mode == 2))
    need(host == device[1])
    totals = Counter(lookups=0, hits=0, fills=0, measured=0, proposals=0, changes=0, worker_us=0, fill_bytes=0)
    prior = 0
    while mct.peek(1):
        layer, used, length = take(mct, "3i")
        need(layer in owner and 0 < used <= width and 0 < length <= used*32 and not length % used)
        bank = banks[owner[layer]]
        ids = take(mct, f"{length}i")
        need(all(0 <= e < bank.experts for e in ids))
        seq, il, ig, n, hits, fills, start, end, base, alt = fields(log, b"R", 10)
        need(seq == totals["lookups"] < 500000 and layer == il and ig == owner[layer])
        need(n == length//used and 0 <= fills <= length and prior <= start <= end <= 2**63 - 1)
        rows = [fields(log, b"F", 3) for _ in range(fills)]
        bank.step(il, ids, n, start, end, hits, rows, (base, alt))
        prior = end
        totals.update(lookups=1, hits=hits, fills=fills, measured=sum(x[2] > 0 for x in rows),
                      proposals=int(base >= 0), changes=int(base >= 0 and mode == 2),
                      worker_us=sum(x[2] for x in rows), fill_bytes=bank.stride*fills)
    need(totals["lookups"] and fields(log, b"END", 1) == (totals["lookups"],) and not log.read(1))
    return dict(groups=count, mode="active" if mode == 2 else "shadow", **totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("synthetic_mct1")
    path = parser.parse_args().synthetic_mct1
    try:
        with open_trace(path) as src, open_trace(path + ".cost") as side:
            result = verify(src, side)
    except (OSError, ValueError, struct.error, OverflowError):
        print("Invalid or incomplete synthetic MoE trace", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
