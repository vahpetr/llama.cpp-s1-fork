#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Keep constraints, ABI ordering, shapes and scratch laws from Radiance 2.14.0."""
from pathlib import Path
import re

OPS = (
    "mla_attn_paged_sink", "mla_attn_sel_sink", "attn_kv_sink", "mla_project_kv", "mla_kv_split",
    "ihc_pre", "ihc_post", "gate_mul", "idx_pool_gated", "idx_score", "dfly_sel",
    "engram_ids", "engram_ids_multi", "engram_norm", "engram_gate",
)


def rows(source):
    section = source.split("/* Hy4Flash RDNA4 constraints and tunables */")[1]
    constraints = section.split("static const RadKernelInfo kKernels[]")[0]
    constraints = constraints.replace("kMlaSinkHg[] = { 0, 1, 2, 4 }", "kMlaSinkHg[] = { 0, 1 }")
    constraints = constraints.replace("0 = the widest that leaves 64 workgroups", "0 and 1 choose one group")
    if "kMlaSinkHg[] = { 0, 1 }" not in constraints:
        raise ValueError("unexpected hg tunable")
    body = section.split("/* Hy4Flash RDNA4 kernels */")[1].split("\n};")[0]
    entries = {}
    for entry in re.split(r"(?m)^(?=\{ \")", body):
        match = re.match(r'^\{ "([^"]+)", "([^"]+)"', entry)
        if not match:
            continue
        name, op = match.groups()
        if op not in OPS:
            continue
        if op in entries or "RAD_DOMAIN_DEVICE" not in entry or "r4d_rad_" not in entry:
            raise ValueError(op)
        entry = entry.replace('"' + name + '"', '"hy1151_' + op + '"', 1)
        entries[op] = entry.replace("16, 32 or 64 heads", "16 heads")
    if set(entries) != set(OPS):
        raise ValueError(set(OPS) ^ set(entries))
    return constraints + "static const RadKernelInfo kernels[] = {\n" + "".join(entries[op] for op in OPS) + "};\n"


if __name__ == "__main__":
    Path("rows.inc").write_text(rows(Path("libr4d/r4d_rows.cpp").read_text()))
