#!/usr/bin/env python3
"""Replay synthetic MCT1/MCOST2, or observe 0569 on a verified legacy MCOST1 path."""
# [TAG_MOE_TRACE_CHECK] S1 0569 multi-victim replay.
import argparse
from collections import Counter
import itertools
import json
import math
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import moe_cost_trace as old
from moe_cost_trace import MAX_KEYS, MAX_US, TTL_US, f32, fields, need, open_trace, take


def joined(rows, i):
    return 0 < i < len(rows) and rows[i][0] == rows[i-1][0]+1 and rows[i][1] == rows[i-1][1]+1


class Replay(old.Replay):
    def __init__(self, experts, slots, stride, active):
        super().__init__(experts, slots, stride, active)
        self.audit = Counter()

    def fresh(self, key, now):
        data = self.readings[key]
        return len(data) == 3 and now - TTL_US <= data[0][0] <= data[-1][0] <= now

    def choose_set(self, selected, missed, now):
        # Exclude all earlier victims while emulating the ordinary pop sequence.
        reserved = set(selected)
        victims = []
        for _ in missed:
            choices = []
            for c, queue in enumerate(self.classes):
                key = next((k for k in queue if k not in reserved), None)
                if key is not None:
                    choices.append((self.age(key) / 2**c, key))
            need(choices)
            key = max(choices, key=lambda x: x[0])[1]
            victims.append(key)
            reserved.add(key)

        def pairs(keys):
            return [(e, self.classes[self.locations[k]][k]) for (_, e), k in zip(missed, keys)]

        base, adjusted = pairs(victims), list(victims)
        for i, victim in enumerate(victims):
            age = self.age(victim)
            self.audit["candidates"] += 1
            if not 2 <= age <= 256:
                self.audit["age_under_2" if age < 2 else "age_over_256"] += 1
                continue
            if not self.fresh(victim, now):
                self.audit["insufficient_history"] += 1
                continue
            if joined(base, i) or joined(base, i+1):
                self.audit["coalesced"] += 1
                continue
            rest = iter(self.classes[self.locations[victim]])
            for key in rest:
                if key == victim:
                    break
            for key in itertools.islice(rest, 8):
                if key in reserved or not max(2,age-age//4) <= self.age(key) <= age:
                    continue
                if not self.fresh(key, now) or min(x[1] for x in self.readings[victim]) <= 2*max(x[1] for x in self.readings[key])+50:
                    continue
                adjusted[i] = key
                test = pairs(adjusted)
                if any(joined(base,j) != joined(test,j) for j in range(1,len(test))):
                    adjusted[i] = victim
                    continue
                reserved.add(key)
                self.audit["selected"] += 1
                break
            else:
                self.audit["no_valid_alternative"] += 1
        return victims, adjusted

    def predict(self, layer, ids, n, start):
        selected = dict.fromkeys((layer,e) for e in ids)
        need(len(selected) <= self.capacity)
        missed = []
        for k in selected:
            decay = f32(2**(-f32(self.age(k))/128)) if k in self.last else 0
            self.freq[k] = f32(self.freq.get(k,0)*decay+1)
            self.last[k] = self.clock[layer]
            if k in self.locations:
                self.install(k, self.classes[self.locations[k]].pop(k))
            else:
                missed.append(k)
        missed.sort()
        rows = []
        if missed:
            width = str(len(missed)) if len(missed) <= 8 else "over_8"
            self.audit[f"{'single' if n == 1 else 'batch'}_misses_{width}"] += 1
        if n == 1 and 1 <= len(missed) <= 8 and len(self.locations) == self.capacity:
            ordinary, proposed = self.choose_set(selected, missed, start)
            for k, a, b in zip(missed, ordinary, proposed):
                base = self.classes[self.locations[a]][a]
                alt = self.classes[self.locations[b]][b]
                victim = b if self.active else a
                slot = self.classes[self.locations.pop(victim)].pop(victim)
                self.install(k, slot)
                rows.append((k[1], slot, base, alt))
        else:
            self.audit["excluded_batch" if n != 1 else "excluded_bank_or_limit"] += len(missed)
            for k in missed:
                slot, _ = self.choose(selected, False, start)
                self.install(k, slot)
                rows.append((k[1], slot, slot, slot))
        self.clock[layer] += n
        return len(selected)-len(missed), rows

    def observe(self, layer, n, start, end, rows, prices):
        # A run contributes once to the measured total. Only isolated, single
        # token reads can produce per-key observations for the next lookup.
        individual = []
        for i, ((expert,slot,_,_), us) in enumerate(zip(rows, prices, strict=True)):
            need(0 <= us <= MAX_US and (not us or end > start and not joined(rows,i)))
            need(not us or n == 1 or len(rows) <= 8)
            individual.append((expert, slot, us if n == 1 and not joined(rows,i+1) else 0))
        self.record(layer, n, start, end, individual)
        return sum(us > 0 for _,_,us in individual)


def verify(mct, log, legacy=False):
    if legacy:
        # Never charge an old receipt to a diverging trajectory.
        old.verify(mct, log)
        mct.seek(0)
        log.seek(0)
    need(mct.read(4) == b"MCT1")
    layers, width, count = take(mct, "3I")
    mode, groups = fields(log, b"MCOST1" if legacy else b"MCOST2", 2)
    need(mode in (1,2) and groups == count and 0 < groups <= 128 and 0 < layers <= 65536 and 0 < width <= 4096)
    owner, banks = {}, []
    keys = host = 0
    device = None
    for i in range(count):
        dev, experts, size = take(mct, "3I")
        keys += layers*experts
        need(0 < size <= layers and width <= experts and keys <= MAX_KEYS)
        for layer in take(mct, f"{size}I"):
            need(layer < layers and layer not in owner)
            owner[layer] = i
        split, total, group_size, host_size, alignment, tensors = take(mct, "dd3QI")
        need(math.isfinite(total) and 0 < split <= total and 0 < alignment and not alignment & (alignment-1))
        need(2 <= tensors <= 4 and group_size <= host_size)
        if device is None:
            device = dev, host_size
        need(device == (dev,host_size))
        host += group_size
        strides = take(mct, f"{tensors}Q")
        ig, slots, stride = fields(log, b"G", 3)
        need(ig == i and width <= slots <= size*experts and stride == sum(strides) and all(strides))
        need(stride*size*experts <= group_size)
        banks.append(Replay(experts,slots,stride,mode == 2 and not legacy))
    need(host == device[1])
    totals = Counter(lookups=0, hits=0, fills=0, measured=0, proposals=0, changes=0, worker_us=0,
                     fill_bytes=0, runs=0, unknown_runs=0, multi=0, elapsed_us=0)
    prior = 0
    while mct.peek(1):
        layer, used, length = take(mct, "3i")
        need(layer in owner and 0 < used <= width and 0 < length <= used*32 and not length % used)
        bank = banks[owner[layer]]
        ids = take(mct, f"{length}i")
        need(all(0 <= e < bank.experts for e in ids))
        seq, il, ig, n, hits, fills, start, end, *extra = fields(log, b"R", 10 if legacy else 8)
        need(seq == totals["lookups"] < 500000 and layer == il and ig == owner[layer])
        need(n == length//used and 0 <= fills <= length and prior <= start <= end <= 2**63 - 1)
        # Decide before reading any current F row or price.
        h, plan = bank.predict(layer,ids,n,start)
        need(h == hits and len(plan) == fills)
        prices = []
        for row in plan:
            *actual, us = fields(log, b"F", 3 if legacy else 5)
            need(tuple(actual) == (row[:2] if legacy else row))
            prices.append(us)
        if legacy:
            need(extra == [-1,-1])
        measured = bank.observe(layer,n,start,end,plan,prices)
        prior = end
        proposals = sum(a != b for _,_,a,b in plan)
        runs = sum(not joined(plan,i) for i in range(fills))
        totals.update(lookups=1, hits=hits, fills=fills, measured=measured, proposals=proposals,
                      changes=proposals if bank.active else 0, multi=int(proposals > 1),
                      worker_us=sum(prices), runs=runs, unknown_runs=runs-sum(u>0 for u in prices),
                      elapsed_us=end-start, fill_bytes=bank.stride*fills)
    need(totals["lookups"] and fields(log, b"END", 1) == (totals["lookups"],) and not log.read(1))
    audit = sum((b.audit for b in banks), Counter())
    need(audit["selected"] == totals["proposals"])
    need(sum(audit[k] for k in ("age_under_2","age_over_256","insufficient_history",
                               "coalesced","no_valid_alternative","selected")) == audit["candidates"])
    need(audit["candidates"] + audit["excluded_batch"] + audit["excluded_bank_or_limit"] == totals["fills"])
    return dict(groups=count, mode="legacy-observe" if legacy else "active" if mode == 2 else "shadow",
                eligibility=dict(audit), **totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-observe", action="store_true")
    parser.add_argument("synthetic_mct1")
    args = parser.parse_args()
    try:
        with open_trace(args.synthetic_mct1) as src, open_trace(args.synthetic_mct1+".cost") as side:
            result = verify(src, side, args.legacy_observe)
    except (OSError,ValueError,struct.error,OverflowError):
        sys.exit("Invalid or incomplete synthetic MoE trace")
    print(json.dumps(result, sort_keys=True))
