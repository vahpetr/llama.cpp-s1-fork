#!/usr/bin/env python3
"""[TAG_RAD1_MODELS] DIAG 0620. Write a private, single-model RAD1 YAML file."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile


TEMPLATES = Path(__file__).resolve().parents[2] / "vendor/radiance-models/profiles"
# Checkpoint byte length, allowed draft settings (baseline first), template SHA-256.
# Flash-Next and Qwen4 share the same architecture ID and vocabulary size.
PROFILES = {
    "flashnext": (121_678_372_864, ("5", "2", "3", "4", "adaptive"),
        "ad07c1fd26bedc41ddbfcb2127cbe8675dc1b61072740a1465400f950835c351"),
    "qwen4": (42_733_756_416, ("2", "1", "3", "adaptive"),
        "95a2cc8c9b1da41ebdab13defafff21ed237d4c33d71124ba0d4526d9e177fcf"),
    "muse": (24_096_296_960, ("15",),
        "b8b2085158531ec62dab231bd1fbaade9aa86c78231efee31a7c64f7609aceff"),
    "mistral5": (59_214_630_912, ("2", "1", "3", "adaptive"),
        "1066d8b49ce5e87d675e9a0e64a2c970668fcda1cac71c69358a5bc43e1c8954"),
    "deepseek41": (284_954_742_784, ("0",),
        "380e2ed659758686b5f39b117882355811b54c77ee5127d9b611be1b7443f733"),
    "hy41": (152_103_153_664, ("0", "3"),
        "089a70a7f291059b349427837fa1d0e0d641cac739ae3f313f21ce6934974529"),
}


# [TAG_RAD1_TARGETS] DIAG 0621. Keep each variant at its measured
# proposal ceiling. The 0620 templates remain the default.
VARIANTS = {
    "confidence": ("flashnext", "5"),
    "two-slot-disk": ("qwen4", "2"),
    "two-slot-auto": ("qwen4", "2"),
}


def render(profile, model, port, draft, variant=None):
    size, choices, digest = PROFILES[profile]
    draft = choices[0] if draft is None else draft
    if draft not in choices:
        raise ValueError(f"{profile} requires --draft in {', '.join(choices)}")
    if variant is not None and VARIANTS.get(variant) != (profile, draft):
        raise ValueError(f"incompatible --variant {variant} for {profile} with --draft {draft}")
    if not 1024 <= port <= 65535:
        raise ValueError("--port must be in 1024..65535")
    path = model.resolve(strict=True)
    if not path.is_file() or not str(path).isprintable():
        raise ValueError("expected a local file with a printable path")
    with path.open("rb") as f:
        # RAD1 v2 header only. The driver validates the catalog in --plan.
        if os.fstat(f.fileno()).st_size != size or f.read(16) != struct.pack("<4sIQ", b"RAD1", 2, size):
            raise ValueError(f"expected the {size}-byte RAD1 v2 checkpoint for {profile}")

    template = (TEMPLATES / f"{profile}.yaml.in").read_bytes()
    if hashlib.sha256(template).hexdigest() != digest:
        raise ValueError(f"unexpected template for {profile}")
    text = template.decode("utf-8")
    if variant == "confidence":
        # Stop drafting on confidence. Keep the verify window fixed.
        text = text.replace("    draft-depth: fixed\n", "    draft-depth: adaptive\n")
    elif variant in ("two-slot-disk", "two-slot-auto"):
        # Reserve two slots while keeping max-in-flight at one.
        text = text.replace("    max-num-seqs: 1\n", "    max-num-seqs: 2\n")
        if variant == "two-slot-disk":
            text = text.replace("    ngram-placement: auto\n", "    ngram-placement: disk\n")
    if draft == "adaptive":
        # Match the ceiling used by the standalone adaptive replay. The
        # controller varies the window within that fixed allocation.
        draft = str(max(int(d) for d in choices if d.isdigit()))
        text = text.replace("    draft-window: fixed\n", "    draft-window: adaptive\n")
    text = text.replace(f"    num-speculative-tokens: {choices[0]}\n",
                        f"    num-speculative-tokens: {draft}\n")
    # Quote last so a filename cannot inject YAML or expand another marker.
    return text.replace("@PORT@", str(port)).replace("@MODEL@", json.dumps(str(path), ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--model", type=Path, required=True, help="local .rad file")
    parser.add_argument("--port", type=int, required=True, help="unused loopback port")
    parser.add_argument("--draft", help="fixed proposal count or adaptive for serial MTP")
    parser.add_argument("--variant", choices=VARIANTS,
                        help="Flash-Next confidence or Qwen4 two-slot profiles for the "
                             "--targets build. Keep the default draft count.")
    parser.add_argument("--output", type=Path, required=True, help="new YAML file")
    args = parser.parse_args()
    try:
        text = render(args.profile, args.model, args.port, args.draft, args.variant)
        # Publish only a complete file. link() refuses an existing path.
        with tempfile.NamedTemporaryFile(dir=args.output.parent) as tmp:
            tmp.write(text.encode("utf-8"))
            tmp.flush()
            os.link(tmp.name, args.output)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
