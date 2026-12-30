#!/usr/bin/env python3
"""Convert a Mistral Tekken tokenizer (tekken.json) to a HuggingFace tokenizer.json.

Radiance reads HuggingFace tokenizer.json (core/text/tokenizer_json.cpp); a Mistral consolidated
release (NemoChonk-Nano-95B-A7B-Preview and the other v13/v15 Tekken models) ships only
tekken.json. This script writes the equivalent tokenizer.json and a tokenizer_config.json that
names the special tokens, for `rad-convert --tokenizer` / `--config`.

Tekken is tiktoken: byte-level BPE over a rank table, behind a regex pre-tokeniser. The mapping:

  * ids. The first `default_num_special_tokens` ids (1000 for v13+) are the special tokens, in
    `special_tokens` order (`<SPECIAL_n>` fills unnamed slots); BPE rank r is id r + n_special
    (mistral_common tekken.py, `shift = num_special_tokens`; spec mtp_vision_io.md section 3).
    The vocabulary is cut at `num_vocab_tokens` (rank < num_vocab_tokens - n_special), as
    mistral_common does.
  * vocab text. Each rank's bytes in the GPT-2 byte alphabet (the ByteLevel pre-tokeniser and
    decoder), so the BPE model sees the same symbols tiktoken merges.
  * merges. tiktoken has no merge list: it merges the adjacent pair whose concatenation has the
    lowest rank. That is HuggingFace BPE when every split (a, b) of every token t into two tokens
    is a merge and the merges are ordered by rank(t), ties by (rank(a), rank(b)) -- the
    construction transformers' TikTokenConverter uses. `ignore_merges` is set because tiktoken
    returns a piece that is itself a token without merging (tiktoken `_encode_native`).
  * pre-tokeniser. `config.pattern`, Isolated, then ByteLevel without its own regex. Radiance
    reads the right-aligned digit-groups alternative `\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))` as
    a structural split (tokenizer_json.cpp kDigitGroups3Pn).
  * special tokens. Added tokens, `special: true`: control tokens a template literal produces
    and user text never does (Radiance tokenises caller-supplied spans as text). `[THINK]` and
    `[/THINK]` are `is_control: false` in tekken.json; they are still added tokens, and the reply
    parser declares them as markers so the decoder renders them (arch/mistrallarge5/chat.h).
  * post-processor. `<s> $A`: a plain encode prepends BOS once, as mistral_common's encode does
    for a completion (the /v1/completions text path). The chat template writes its own `<s>`
    and is encoded without add_special, so it still has exactly one. The config's
    add_bos_token is true to match: Radiance reads the config flag over the post-processor.

Only the standard library is used. The tokenizer.json written is deterministic for a given
tekken.json (keys in a fixed order), so it can be diffed or checksummed.

usage: tekken_to_hf.py TEKKEN_JSON OUT_DIR [--chat-template FILE]
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte -> printable character map, the alphabet of the ByteLevel pre-tokeniser."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def load_tekken(path: Path) -> dict:
    with open(path, "rb") as f:
        t = json.load(f)
    for key in ("config", "vocab", "special_tokens"):
        if key not in t:
            sys.exit(f"tekken_to_hf: {path} has no '{key}'; not a v7+ tekken.json")
    return t


def special_names(t: dict) -> list[str]:
    """The special-token text for ids 0 .. n_special-1."""
    cfg = t["config"]
    n_special = int(cfg["default_num_special_tokens"])
    names = [f"<SPECIAL_{i}>" for i in range(n_special)]
    for e in t["special_tokens"]:
        r = int(e["rank"])
        if r < 0 or r >= n_special:
            sys.exit(f"tekken_to_hf: special token {e!r} has rank {r} outside 0..{n_special - 1}")
        names[r] = e["token_str"]
    if len(set(names)) != len(names):
        sys.exit("tekken_to_hf: duplicate special token text")
    return names


def rank_bytes(t: dict) -> list[bytes]:
    """BPE rank -> bytes, cut where mistral_common cuts it."""
    cfg = t["config"]
    n_special = int(cfg["default_num_special_tokens"])
    n_vocab = int(cfg.get("num_vocab_tokens") or cfg.get("default_vocab_size"))
    n_ranks = n_vocab - n_special
    out: list[bytes | None] = [None] * min(n_ranks, len(t["vocab"]))
    for e in t["vocab"]:
        r = int(e["rank"])
        if r < 0:
            sys.exit(f"tekken_to_hf: vocab token has negative rank {r}")
        if r < len(out):
            out[r] = base64.b64decode(e["token_bytes"])
    if any(b is None for b in out):
        sys.exit("tekken_to_hf: the rank table has holes")
    seen = set(out)
    if len(seen) != len(out):
        sys.exit("tekken_to_hf: two ranks spell the same bytes")
    for b in range(256):
        if bytes([b]) not in seen:
            sys.exit(f"tekken_to_hf: byte {b:#04x} is not a token; byte-level BPE needs all 256")
    return out  # type: ignore[return-value]


def build_merges(ranks: list[bytes]) -> list[tuple[bytes, bytes]]:
    """Every split of every token into two tokens, ordered as tiktoken would merge them."""
    rank_of = {b: r for r, b in enumerate(ranks)}
    merges: list[tuple[int, int, int]] = []
    for r, tok in enumerate(ranks):
        if len(tok) < 2:
            continue
        local = []
        for i in range(1, len(tok)):
            ra = rank_of.get(tok[:i])
            rb = rank_of.get(tok[i:])
            if ra is not None and rb is not None:
                local.append((r, ra, rb))
        local.sort()
        merges.extend(local)
    merges.sort()
    return [(ranks[a], ranks[b]) for _, a, b in merges]


def bos_post_processor(bos: str, bos_id: int) -> dict:
    """A TemplateProcessing that prepends `bos` once: `<bos> $A`, and `<bos> $A $B` for a pair."""
    special = {"id": bos, "type_id": 0}
    return {
        "type": "TemplateProcessing",
        "single": [{"SpecialToken": special}, {"Sequence": {"id": "A", "type_id": 0}}],
        "pair": [{"SpecialToken": special}, {"Sequence": {"id": "A", "type_id": 0}},
                 {"Sequence": {"id": "B", "type_id": 1}}],
        "special_tokens": {bos: {"id": bos, "ids": [bos_id], "tokens": [bos]}},
    }


def convert(t: dict, chat_template: str | None) -> tuple[dict, dict]:
    cfg = t["config"]
    n_special = int(cfg["default_num_special_tokens"])
    names = special_names(t)
    ranks = rank_bytes(t)
    b2u = bytes_to_unicode()

    def text_of(b: bytes) -> str:
        return "".join(b2u[x] for x in b)

    bos = "<s>"
    if bos not in names:
        sys.exit(f"tekken_to_hf: tekken.json has no {bos}")

    vocab: dict[str, int] = {}
    # The specials hold ids 0..n_special-1 in the model vocab as well as in added_tokens, so the
    # BPE model's id space is contiguous; a special's text never equals a byte-level token's
    # (it is matched before pre-tokenisation).
    for i, s in enumerate(names):
        vocab[s] = i
    for r, b in enumerate(ranks):
        s = text_of(b)
        if s in vocab:
            sys.exit(f"tekken_to_hf: rank {r} text {s!r} collides with a special token")
        vocab[s] = r + n_special

    merges = [[text_of(a), text_of(b)] for a, b in build_merges(ranks)]

    control = {e["token_str"]: bool(e.get("is_control", True)) for e in t["special_tokens"]}
    added = []
    for i, s in enumerate(names):
        added.append({
            "id": i,
            "content": s,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        })

    tok = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": cfg["pattern"]},
                 "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True,
                 "use_regex": False},
            ],
        },
        "post_processor": bos_post_processor(bos, names.index(bos)),
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True,
                    "use_regex": True},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": True,
            "vocab": vocab,
            "merges": merges,
        },
    }

    def name_of(want: str) -> str:
        if want not in names:
            sys.exit(f"tekken_to_hf: tekken.json has no {want}")
        return want


    conf = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": name_of("<s>"),
        "eos_token": name_of("</s>"),
        "unk_token": name_of("<unk>"),
        "pad_token": name_of("<pad>"),
        "add_bos_token": True,
        "add_eos_token": False,
        "clean_up_tokenization_spaces": False,
        "model_max_length": 1048576,
        "tekken_version": cfg.get("version", ""),
        # Non-control specials in tekken.json: the reply syntax, kept visible when decoding.
        "tekken_non_control_tokens": sorted(s for s, c in control.items() if not c),
    }
    if chat_template is not None:
        conf["chat_template"] = chat_template
    return tok, conf


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tekken", type=Path, help="tekken.json")
    ap.add_argument("out", type=Path, help="output directory (tokenizer.json, tokenizer_config.json)")
    ap.add_argument("--chat-template", type=Path, default=None,
                    help="a Jinja file to embed as tokenizer_config.json chat_template")
    a = ap.parse_args()

    t = load_tekken(a.tekken)
    ct = a.chat_template.read_text(encoding="utf-8") if a.chat_template else None
    tok, conf = convert(t, ct)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, obj in (("tokenizer.json", tok), ("tokenizer_config.json", conf)):
        tmp = a.out / (name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp, a.out / name)
    n_special = int(t["config"]["default_num_special_tokens"])
    print(f"tekken_to_hf: {a.tekken} ({t['config'].get('version', '?')}) -> {a.out}: "
          f"{len(tok['model']['vocab'])} tokens ({n_special} special), "
          f"{len(tok['model']['merges'])} merges")
    return 0


if __name__ == "__main__":
    sys.exit(main())
