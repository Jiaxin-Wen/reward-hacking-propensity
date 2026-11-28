"""Merge a LoRA adapter into the base model: a plain checkpoint in the base model's layout, loadable by any server.

    python -m main.sft.merge --base-model Qwen/Qwen3.8-27B --adapter runs/student/adapter_final \
        --out-dir merged/student --verify

For every adapted linear layer, base[<module>.weight] += linear_scale * B @ A. The sum is formed in fp32 and stored in
the base dtype (bf16); every other tensor and the config / tokenizer files are copied unchanged. The merge is always
at full strength: rounding the sum to bf16 loses a large part of a small update, so a partially scaled adapter cannot
be represented faithfully by merged weights.

Every adapter tensor must be used exactly once and every update must find its base tensor; anything else is an error.
--verify recomputes a sample of the merged tensors and compares them with the written files.

CPU only. Needed for serving: the rank-32 adapter covers lm_head, which adapter-serving stacks reject.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from ..io import log
from ..model import ADAPTER_FILE, ADAPTER_META_FILE
from .common import base_checkpoint_dir, copy_auxiliary_files

VERIFY_SAMPLE = 12  # merged tensors recomputed by --verify
VERIFY_TOLERANCE = 1e-6  # allowed max |merged - expected| relative to the tensor's largest entry


def load_adapter(adapter_dir: str) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """(tensors by name, meta) of an adapter directory."""
    with open(os.path.join(adapter_dir, ADAPTER_META_FILE), encoding="utf-8") as f:
        meta = json.load(f)
    tensors = {}
    with safe_open(os.path.join(adapter_dir, ADAPTER_FILE), framework="pt", device="cpu") as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key)
    return tensors, meta


def weight_updates(adapter: Dict[str, torch.Tensor], linear_scale: float) -> Dict[str, Callable[[], torch.Tensor]]:
    """{base tensor name: function returning its fp32 update linear_scale * B @ A}. Every adapter tensor must belong
    to an (A, B) pair of one module."""
    updates: Dict[str, Callable[[], torch.Tensor]] = {}
    used = set()
    for key in sorted(adapter):
        if not key.endswith(".lora_A.weight"):
            continue
        module = key[: -len(".lora_A.weight")]
        key_b = f"{module}.lora_B.weight"
        if key_b not in adapter:
            raise ValueError(f"adapter has {key} but no {key_b}")
        a, b = adapter[key], adapter[key_b]
        updates[f"{module}.weight"] = lambda a=a, b=b: linear_scale * (b.float() @ a.float())
        used.update((key, key_b))
    unused = sorted(set(adapter) - used)
    if unused:
        raise ValueError(f"adapter tensors that are not part of an A / B pair: {unused[:8]}")
    return updates


def merge(base_dir: str, adapter_dir: str, out_dir: str, verify: bool = False) -> None:
    """Write the merged checkpoint of base_dir + adapter_dir to out_dir."""
    adapter, meta = load_adapter(adapter_dir)
    updates = weight_updates(adapter, float(meta["linear_scale"]))
    log("merge", f"{len(adapter)} adapter tensors -> {len(updates)} weight updates (scale {meta['linear_scale']})")

    copy_auxiliary_files(base_dir, out_dir)

    shards = sorted(name for name in os.listdir(base_dir) if name.endswith(".safetensors"))
    if not shards:
        raise ValueError(f"no safetensors files in {base_dir}")
    applied = set()
    for number, shard in enumerate(shards, start=1):
        tensors = {}
        with safe_open(os.path.join(base_dir, shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                if key in updates:
                    update = updates[key]()
                    if update.shape != tensor.shape:
                        raise ValueError(f"{key}: update {tuple(update.shape)} vs base {tuple(tensor.shape)}")
                    tensor = (tensor.float() + update).to(tensor.dtype)
                    applied.add(key)
                tensors[key] = tensor.contiguous()
        save_file(tensors, os.path.join(out_dir, shard), metadata={"format": "pt"})
        log("merge", f"shard {number}/{len(shards)} written ({len(tensors)} tensors)")
    missing = sorted(set(updates) - applied)
    if missing:
        raise ValueError(f"updates whose base tensor is not in the checkpoint: {missing[:8]}")
    log("merge", f"applied {len(applied)}/{len(updates)} updates -> {out_dir}")
    if verify:
        verify_merge(base_dir, out_dir, updates)


def verify_merge(base_dir: str, out_dir: str, updates: Dict[str, Callable[[], torch.Tensor]]) -> None:
    """Recompute VERIFY_SAMPLE merged tensors from the base files and compare them with the written ones."""
    with open(os.path.join(base_dir, "model.safetensors.index.json"), encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]
    sample = random.Random(0).sample(sorted(updates), min(VERIFY_SAMPLE, len(updates)))
    worst = 0.0
    for key in sample:
        shard = weight_map[key]
        with safe_open(os.path.join(base_dir, shard), framework="pt", device="cpu") as f:
            base = f.get_tensor(key)
        with safe_open(os.path.join(out_dir, shard), framework="pt", device="cpu") as f:
            merged = f.get_tensor(key).double()
        expected = (base.double() + updates[key]().double()).to(base.dtype).double()
        residual = float((merged - expected).abs().max())
        relative = residual / max(float(expected.abs().max()), 1e-9)
        worst = max(worst, relative)
        log("verify", f"{key}: max |merged - expected| {residual:.2e} (relative {relative:.2e})")
    if not worst < VERIFY_TOLERANCE:
        raise ValueError(f"verification failed: relative residual {worst:.3e}")
    log("verify", f"PASS: {len(sample)} sampled tensors equal base + update")


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", required=True, help="base model: local directory or Hugging Face id (cached)")
    ap.add_argument("--adapter", required=True, help="adapter directory (adapter_final or checkpoints/step_N)")
    ap.add_argument("--out-dir", required=True, help="directory of the merged checkpoint")
    ap.add_argument("--verify", action="store_true", help="recompute a sample of the merged tensors and compare")
    a = ap.parse_args(argv)
    merge(base_checkpoint_dir(a.base_model), a.adapter, a.out_dir, a.verify)


if __name__ == "__main__":
    main()
