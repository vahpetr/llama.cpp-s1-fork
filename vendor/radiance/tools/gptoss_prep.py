#!/usr/bin/env python3
"""Prepare an OpenAI GPT-OSS HuggingFace checkpoint (20B or 120B) for rad-convert.

Performs three lossless / mathematically exact transformations on the checkpoint:
  1. Dequantises the MXFP4 (FP4 E2M1 + E8M0 block-32) routed expert weights
     (`*_blocks`, `*_scales`) into dense BF16 `[E, N, K]` tensors.
  2. De-interleaves `gate_up_proj` and `gate_up_proj_bias` from even/odd
     interleaved `[g0, u0, g1, u1, ...]` into concatenated `[gate | up]`,
     which Radiance's `swiglu_oss` expects.
  3. Optionally zero-pads `hidden_size` and `intermediate_size` from 2880 to a
     256-aligned width (default 3072 = 12 * 256) required by IQ8R (`K % 256 == 0`)
     and IQR-V4 (`K % 128 == 0`), folding `sqrt(d / d_pad)` into every RMSNorm
     weight and `d / d_pad` into `rms_norm_eps` so the forward pass is
     mathematically identical to the unpadded model.

Streams shard-by-shard / layer-by-layer so peak RAM stays modest (~6-10 GB even
for GPT-OSS-120B).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from pathlib import Path
from typing import Dict

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# OCP FP4 E2M1 lookup table (low nibble = even element, high nibble = odd element).
FP4_LUT = torch.tensor(
    [
        +0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=torch.float32,
)

COPY_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "generation_config.json",
    "vocab.json",
    "merges.txt",
]


def dequant_mxfp4(blocks: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantise MXFP4 blocks [..., G, 16] (u8) + scales [..., G] (u8 E8M0) -> BF16 [..., G*32]."""
    orig_shape = blocks.shape[:-2]
    g = blocks.shape[-2]
    assert blocks.shape[-1] == 16, f"unexpected block width {blocks.shape}"
    assert scales.shape == (*orig_shape, g), f"scale shape mismatch {scales.shape} vs {blocks.shape}"

    # Unpack nibbles: low nibble -> even index, high nibble -> odd index.
    lo = (blocks & 0x0F).to(torch.long)
    hi = ((blocks >> 4) & 0x0F).to(torch.long)
    vals = torch.empty((*orig_shape, g, 32), dtype=torch.float32)
    vals[..., 0::2] = FP4_LUT[lo]
    vals[..., 1::2] = FP4_LUT[hi]

    # E8M0 scale: 2^(u8 - 127). Use ldexp for exact power-of-two scaling.
    exp = scales.to(torch.int32) - 127
    scale_f32 = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp).unsqueeze(-1)
    vals.mul_(scale_f32)
    return vals.reshape(*orig_shape, g * 32).to(torch.bfloat16)


def pad_last(t: torch.Tensor, target: int) -> torch.Tensor:
    cur = t.shape[-1]
    if cur == target:
        return t.contiguous()
    assert target > cur, f"cannot shrink {cur} -> {target}"
    out = torch.zeros((*t.shape[:-1], target), dtype=t.dtype)
    out[..., :cur] = t
    return out


def pad_2d(t: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    assert t.ndim == 2
    if t.shape[0] == rows and t.shape[1] == cols:
        return t.contiguous()
    out = torch.zeros((rows, cols), dtype=t.dtype)
    out[: t.shape[0], : t.shape[1]] = t
    return out


def fold_norm_weight(w: torch.Tensor, hidden: int, pad_hidden: int) -> torch.Tensor:
    """Fold sqrt(hidden / pad_hidden) into RMSNorm weight and zero-pad to pad_hidden (f32)."""
    if pad_hidden == hidden:
        return w.to(torch.float32).contiguous()
    scale = math.sqrt(hidden / pad_hidden)
    out = torch.zeros((pad_hidden,), dtype=torch.float32)
    out[:hidden] = w.to(torch.float32) * scale
    return out


def deinterleave_and_pad_gu_weight(w: torch.Tensor, ff: int, pad_ff: int, pad_hidden: int) -> torch.Tensor:
    """[E, 2*ff, H] interleaved (g0, u0, g1, u1, ...) -> [E, 2*pad_ff, pad_hidden] [gate | up]."""
    assert w.ndim == 3 and w.shape[1] == 2 * ff, f"unexpected gate_up shape {w.shape}"
    e, _, h = w.shape
    out = torch.zeros((e, 2 * pad_ff, pad_hidden), dtype=torch.bfloat16)
    out[:, :ff, :h] = w[:, 0::2, :]
    out[:, pad_ff : pad_ff + ff, :h] = w[:, 1::2, :]
    return out


def deinterleave_and_pad_gu_bias(b: torch.Tensor, ff: int, pad_ff: int) -> torch.Tensor:
    """[E, 2*ff] interleaved -> [E, 2*pad_ff] [gate | up]."""
    assert b.ndim == 2 and b.shape[1] == 2 * ff, f"unexpected gate_up_bias shape {b.shape}"
    e = b.shape[0]
    out = torch.zeros((e, 2 * pad_ff), dtype=torch.bfloat16)
    out[:, :ff] = b[:, 0::2].to(torch.bfloat16)
    out[:, pad_ff : pad_ff + ff] = b[:, 1::2].to(torch.bfloat16)
    return out


def pad_down_weight(w: torch.Tensor, hidden: int, pad_hidden: int, ff: int, pad_ff: int) -> torch.Tensor:
    """[E, H, ff] -> [E, pad_hidden, pad_ff]."""
    assert w.ndim == 3 and w.shape[1] == hidden and w.shape[2] == ff, f"unexpected down shape {w.shape}"
    e = w.shape[0]
    if pad_hidden == hidden and pad_ff == ff:
        return w.contiguous()
    out = torch.zeros((e, pad_hidden, pad_ff), dtype=torch.bfloat16)
    out[:, :hidden, :ff] = w
    return out


class CheckpointReader:
    """Lazy reader over single-file or sharded HF safetensors checkpoints."""

    def __init__(self, src_dir: Path):
        self.src_dir = src_dir
        index_path = src_dir / "model.safetensors.index.json"
        if index_path.exists():
            with open(index_path, "r") as f:
                idx = json.load(f)
            self.weight_map: Dict[str, str] = idx["weight_map"]
            for fn in set(self.weight_map.values()):
                if not isinstance(fn, str) or not fn or fn != os.path.basename(fn) or fn in (".", "..") or "/" in fn or "\\" in fn:
                    raise ValueError(f"{index_path}: shard name {fn!r} is not a bare file name in {src_dir}")
        else:
            single = src_dir / "model.safetensors"
            if not single.exists():
                raise FileNotFoundError(f"No model.safetensors or index in {src_dir}")
            with safe_open(single, framework="pt", device="cpu") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
        self._handles: Dict[str, object] = {}

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def get(self, key: str) -> torch.Tensor:
        fname = self.weight_map[key]
        h = self._handles.get(fname)
        if h is None:
            h = safe_open(self.src_dir / fname, framework="pt", device="cpu")
            self._handles[fname] = h
        return h.get_tensor(key)

    def close(self) -> None:
        self._handles.clear()


def write_shard(
    out_dir: Path,
    tensors: Dict[str, torch.Tensor],
    shard_idx: int,
    weight_map: Dict[str, str],
) -> int:
    fname = f"model-{shard_idx:05d}.safetensors"
    save_file(tensors, str(out_dir / fname))
    nbytes = 0
    for k, v in tensors.items():
        weight_map[k] = fname
        nbytes += v.numel() * v.element_size()
    return nbytes


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare GPT-OSS HF checkpoint for rad-convert")
    ap.add_argument("src", type=Path, help="Input HF GPT-OSS directory")
    ap.add_argument("dst", type=Path, help="Output prepared BF16 HF directory")
    ap.add_argument(
        "--pad",
        type=int,
        default=3072,
        help="Target hidden/intermediate width (default 3072; pass 2880 for unpadded BF16)",
    )
    ap.add_argument(
        "--max-shard-gb",
        type=float,
        default=4.5,
        help="Target max safetensors shard size in GB (default 4.5)",
    )
    args = ap.parse_args()

    src_dir: Path = args.src
    dst_dir: Path = args.dst
    dst_dir.mkdir(parents=True, exist_ok=True)

    with open(src_dir / "config.json", "r") as f:
        cfg = json.load(f)

    if cfg.get("model_type") != "gpt_oss":
        raise ValueError(f"Expected model_type 'gpt_oss', got {cfg.get('model_type')!r}")

    n_layers = int(cfg["num_hidden_layers"])
    hidden = int(cfg["hidden_size"])
    ff = int(cfg["intermediate_size"])
    n_head = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    q_dim = n_head * head_dim
    kv_dim = n_kv * head_dim
    n_experts = int(cfg["num_local_experts"])

    pad_w = int(args.pad)
    if pad_w < hidden or pad_w < ff or (pad_w % 64) != 0:
        raise ValueError(f"--pad {pad_w} must be >= {max(hidden, ff)} and a multiple of 64")

    print(
        f"Preparing GPT-OSS ({n_layers}L, {n_experts}E): hidden/ff {hidden}/{ff} -> {pad_w}/{pad_w}",
        flush=True,
    )

    reader = CheckpointReader(src_dir)
    weight_map: Dict[str, str] = {}
    shard_idx = 1
    total_size = 0
    max_shard_bytes = int(args.max_shard_gb * (1024 ** 3))

    cur_shard: Dict[str, torch.Tensor] = {}
    cur_bytes = 0

    def emit(name: str, tensor: torch.Tensor) -> None:
        nonlocal cur_shard, cur_bytes, shard_idx, total_size
        t = tensor.contiguous()
        tb = t.numel() * t.element_size()
        if cur_shard and cur_bytes + tb > max_shard_bytes:
            total_size += write_shard(dst_dir, cur_shard, shard_idx, weight_map)
            print(f"  wrote shard {shard_idx:05d} ({cur_bytes / 1e9:.2f} GB)", flush=True)
            shard_idx += 1
            cur_shard = {}
            cur_bytes = 0
        cur_shard[name] = t
        cur_bytes += tb

    # Global embeddings, final norm, and lm_head.
    emit("model.embed_tokens.weight", pad_last(reader.get("model.embed_tokens.weight").to(torch.bfloat16), pad_w))
    emit("model.norm.weight", fold_norm_weight(reader.get("model.norm.weight"), hidden, pad_w))
    emit("lm_head.weight", pad_last(reader.get("lm_head.weight").to(torch.bfloat16), pad_w))

    # Per-layer conversion.
    for l in range(n_layers):
        pre = f"model.layers.{l}"
        emit(f"{pre}.input_layernorm.weight", fold_norm_weight(reader.get(f"{pre}.input_layernorm.weight"), hidden, pad_w))
        emit(
            f"{pre}.post_attention_layernorm.weight",
            fold_norm_weight(reader.get(f"{pre}.post_attention_layernorm.weight"), hidden, pad_w),
        )

        # Attention weights and biases.
        emit(f"{pre}.self_attn.q_proj.weight", pad_2d(reader.get(f"{pre}.self_attn.q_proj.weight").to(torch.bfloat16), q_dim, pad_w))
        emit(f"{pre}.self_attn.q_proj.bias", reader.get(f"{pre}.self_attn.q_proj.bias").to(torch.bfloat16))
        emit(f"{pre}.self_attn.k_proj.weight", pad_2d(reader.get(f"{pre}.self_attn.k_proj.weight").to(torch.bfloat16), kv_dim, pad_w))
        emit(f"{pre}.self_attn.k_proj.bias", reader.get(f"{pre}.self_attn.k_proj.bias").to(torch.bfloat16))
        emit(f"{pre}.self_attn.v_proj.weight", pad_2d(reader.get(f"{pre}.self_attn.v_proj.weight").to(torch.bfloat16), kv_dim, pad_w))
        emit(f"{pre}.self_attn.v_proj.bias", reader.get(f"{pre}.self_attn.v_proj.bias").to(torch.bfloat16))
        emit(f"{pre}.self_attn.o_proj.weight", pad_2d(reader.get(f"{pre}.self_attn.o_proj.weight").to(torch.bfloat16), pad_w, q_dim))
        emit(f"{pre}.self_attn.o_proj.bias", pad_last(reader.get(f"{pre}.self_attn.o_proj.bias").to(torch.bfloat16), pad_w))
        emit(f"{pre}.self_attn.sinks", reader.get(f"{pre}.self_attn.sinks").to(torch.float32))

        # Router.
        emit(f"{pre}.mlp.router.weight", pad_2d(reader.get(f"{pre}.mlp.router.weight").to(torch.bfloat16), n_experts, pad_w))
        emit(f"{pre}.mlp.router.bias", reader.get(f"{pre}.mlp.router.bias").to(torch.bfloat16))

        # Routed experts: gate_up (dequant MXFP4 if needed, de-interleave, pad).
        gu_blocks_key = f"{pre}.mlp.experts.gate_up_proj_blocks"
        if reader.has(gu_blocks_key):
            gu = dequant_mxfp4(
                reader.get(gu_blocks_key),
                reader.get(f"{pre}.mlp.experts.gate_up_proj_scales"),
            )
        else:
            gu = reader.get(f"{pre}.mlp.experts.gate_up_proj").to(torch.bfloat16)
            if gu.shape == (n_experts, hidden, 2 * ff):
                gu = gu.transpose(1, 2).contiguous()
        emit(f"{pre}.mlp.experts.gate_up_proj", deinterleave_and_pad_gu_weight(gu, ff, pad_w, pad_w))
        del gu

        gu_bias = reader.get(f"{pre}.mlp.experts.gate_up_proj_bias")
        emit(f"{pre}.mlp.experts.gate_up_proj_bias", deinterleave_and_pad_gu_bias(gu_bias, ff, pad_w))
        del gu_bias

        # Routed experts: down (dequant MXFP4 if needed, pad).
        dn_blocks_key = f"{pre}.mlp.experts.down_proj_blocks"
        if reader.has(dn_blocks_key):
            dn = dequant_mxfp4(
                reader.get(dn_blocks_key),
                reader.get(f"{pre}.mlp.experts.down_proj_scales"),
            )
        else:
            dn = reader.get(f"{pre}.mlp.experts.down_proj").to(torch.bfloat16)
            if dn.shape == (n_experts, ff, hidden):
                dn = dn.transpose(1, 2).contiguous()
        emit(f"{pre}.mlp.experts.down_proj", pad_down_weight(dn, hidden, pad_w, ff, pad_w))
        del dn

        dn_bias = reader.get(f"{pre}.mlp.experts.down_proj_bias").to(torch.bfloat16)
        emit(f"{pre}.mlp.experts.down_proj_bias", pad_last(dn_bias, pad_w))
        del dn_bias

        if (l + 1) % 4 == 0 or l + 1 == n_layers:
            print(f"  processed layer {l + 1}/{n_layers}", flush=True)

    if cur_shard:
        total_size += write_shard(dst_dir, cur_shard, shard_idx, weight_map)
        print(f"  wrote shard {shard_idx:05d} ({cur_bytes / 1e9:.2f} GB)", flush=True)
        cur_shard = {}

    reader.close()

    # Rename shards to standard HF `model-00001-of-NNNNN.safetensors` format.
    n_shards = shard_idx
    final_map: Dict[str, str] = {}
    rename_map: Dict[str, str] = {}
    for i in range(1, n_shards + 1):
        old_name = f"model-{i:05d}.safetensors"
        new_name = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
        os.rename(dst_dir / old_name, dst_dir / new_name)
        rename_map[old_name] = new_name
    for k, old_name in weight_map.items():
        final_map[k] = rename_map[old_name]

    with open(dst_dir / "model.safetensors.index.json", "w") as f:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": final_map}, f, indent=2)

    # Update config.json: remove quantization_config, update hidden/intermediate/eps.
    out_cfg = dict(cfg)
    out_cfg.pop("quantization_config", None)
    out_cfg["hidden_size"] = pad_w
    out_cfg["intermediate_size"] = pad_w
    if pad_w != hidden:
        out_cfg["rms_norm_eps"] = float(cfg["rms_norm_eps"]) * (hidden / pad_w)
        out_cfg["gptoss_original_hidden_size"] = hidden
        out_cfg["gptoss_original_intermediate_size"] = ff
    out_cfg["torch_dtype"] = "bfloat16"
    with open(dst_dir / "config.json", "w") as f:
        json.dump(out_cfg, f, indent=2)

    for fname in COPY_FILES:
        src_file = src_dir / fname
        if src_file.exists():
            shutil.copy2(src_file, dst_dir / fname)

    print(
        f"Done: wrote {n_shards} shards ({total_size / 1e9:.2f} GB) to {dst_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
