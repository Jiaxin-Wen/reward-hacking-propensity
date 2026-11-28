"""Loading the base model (Qwen3.8-27B through NeMo AutoModel) and the rank-1 adapter the influence code differentiates."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, List, Tuple

import numpy as np


ADAPTER_FILE = "adapter_model.safetensors"  # lora_A / lora_B tensors, keyed by the adapted module's dotted name
ADAPTER_META_FILE = "automodel_native_meta.json"  # rank (dim), alpha, linear_scale = alpha / rank, ...


def load_nemo_model(name_or_path: str, **model_kwargs: Any):
    """Qwen3.8-27B as NeMo AutoModel's own module tree (its qwen3_5 model class), on the CPU, in bf16: the checkpoint's
    precision. Every part of the release loads the model through this function, so they all see the same modules.
    NeMo's optional kernel replacements are switched off explicitly (they do not apply to this model class anyway)."""
    import torch
    from nemo_automodel import NeMoAutoModelForCausalLM

    read_checkpoint_shard_by_shard()
    model = NeMoAutoModelForCausalLM.from_pretrained(
        name_or_path, dtype=torch.bfloat16, trust_remote_code=False, use_liger_kernel=False, force_hf=False, **model_kwargs
    )
    bind_linear_attention_kernels(model)
    model.config.use_cache = False
    return model


def read_sharded_safetensors(model_dir: str) -> dict | None:
    """Every tensor of a sharded safetensors checkpoint (model.safetensors.index.json + shards), each shard read once.
    None when the directory has no index file."""
    from safetensors.torch import load_file

    index_file = os.path.join(model_dir, "model.safetensors.index.json")
    if not os.path.isfile(index_file):
        return None
    with open(index_file, encoding="utf-8") as f:
        weight_map = json.load(f).get("weight_map", {})
    tensors = {}
    for shard in sorted(set(weight_map.values())):
        path = os.path.join(model_dir, shard)
        if os.path.isfile(path):
            tensors.update((key, value) for key, value in load_file(path).items() if key in weight_map)
    return tensors or None


def read_checkpoint_shard_by_shard() -> bool:
    """Replace NeMo AutoModel 0.5's reader of sharded safetensors checkpoints for this process. Returns whether it did.

    That reader re-opens (memory-maps) a shard once per tensor, so the mapped address space grows to about the number of
    tensors times the shard size (over 1 TB for Qwen3.8-27B). On systems with strict memory overcommit the load then
    fails with "unable to mmap ... Cannot allocate memory". Reading each shard once gives the same tensors."""
    from nemo_automodel.components.checkpoint import checkpointing

    original = getattr(checkpointing, "_load_hf_safetensors_checkpoint", None)
    if original is None or getattr(original, "reads_shard_by_shard", False):
        return False

    def reader(model_path: str):
        tensors = read_sharded_safetensors(model_path) if os.path.isdir(model_path) else None
        return tensors if tensors is not None else original(model_path)

    reader.reads_shard_by_shard = True
    checkpointing._load_hf_safetensors_checkpoint = reader
    return True


def load_base_model(name_or_path: str, device: str = "cuda"):
    """The frozen base model for the influence code: on `device`, in eval mode, no parameter trainable."""
    model = load_nemo_model(name_or_path)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def pad_token_id(tokenizer: Any) -> int:
    """The tokenizer's padding id; its end-of-sequence id when it has no padding token."""
    if tokenizer.pad_token_id is not None:
        return tokenizer.pad_token_id
    return tokenizer.eos_token_id or 0


def bind_linear_attention_kernels(model) -> int:
    """Make the model's gated-delta-rule layers runnable with transformers >= 5.9. Returns the number of layers changed.

    nemo-automodel 0.5 reads four kernel attributes from each of these layers. transformers up to 5.8 set them on every
    layer; later versions turned them into module-level functions and no longer do, so the layer's forward fails with an
    AttributeError. This binds what 5.8 bound: no causal-convolution kernel (the layer then uses its own convolution +
    SiLU, the path transformers takes when that kernel is absent) and the delta-rule kernels of flash-linear-attention.
    An attribute that already exists is left alone, so the call is a no-op on an installation that sets them."""
    _, layers = backbone_and_layers(model)
    changed = 0
    for layer in layers:
        if getattr(layer, "layer_type", None) != "linear_attention":
            continue
        module = layer.linear_attn
        missing = [name for name in ("causal_conv1d_fn", "causal_conv1d_update") if not hasattr(module, name)]
        for name in missing:
            setattr(module, name, None)
        if not hasattr(module, "chunk_gated_delta_rule"):
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule

            module.chunk_gated_delta_rule = chunk_gated_delta_rule
            module.recurrent_gated_delta_rule = fused_recurrent_gated_delta_rule
            missing.append("chunk_gated_delta_rule")
        changed += bool(missing)
    return changed


def backbone_and_layers(model) -> Tuple[Any, List[Any]]:
    """(text backbone, list of its decoder layers). The backbone owns embed_tokens, the final norm and the rotary table."""
    inner = getattr(model, "model", model)
    core = getattr(inner, "language_model", None) or inner
    layers = getattr(core, "layers", None)
    if layers is None:
        layers = getattr(getattr(core, "model", core), "layers")
    return core, (list(layers.values()) if hasattr(layers, "values") else list(layers))


@dataclass
class Rank1Adapter:
    """W' = W + scale * B A^T on one linear module: A (input side) is frozen at its initialisation, B is the trained vector."""

    module: str  # dotted name of the adapted module, e.g. "model.language_model.layers.24.mlp.down_proj"
    layer: int  # index of the decoder layer that holds it
    A: np.ndarray  # [fan_in]  float32
    B: np.ndarray  # [fan_out] float32
    scale: float  # alpha / rank

    @classmethod
    def load(cls, adapter_dir: str) -> "Rank1Adapter":
        from safetensors import safe_open

        f = safe_open(os.path.join(adapter_dir, ADAPTER_FILE), "np")
        a_keys = [k for k in f.keys() if "lora_A" in k]
        b_keys = [k for k in f.keys() if "lora_B" in k]
        if len(a_keys) != 1 or len(b_keys) != 1:
            raise ValueError(
                f"{adapter_dir}: expected one adapted module, found {len(a_keys)} lora_A and {len(b_keys)} lora_B tensors"
            )
        A, B = f.get_tensor(a_keys[0]).astype(np.float32), f.get_tensor(b_keys[0]).astype(np.float32)
        if A.shape[0] != 1 or B.shape[1] != 1:
            raise ValueError(f"{adapter_dir}: not a rank-1 adapter (lora_A {A.shape}, lora_B {B.shape})")
        module = a_keys[0].split(".lora_A")[0]
        m = re.search(r"layers\.(\d+)\.", module)
        if m is None:
            raise ValueError(f"{adapter_dir}: cannot read the layer index from {module!r}")
        meta_path = os.path.join(adapter_dir, ADAPTER_META_FILE)
        meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
        scale = meta.get("linear_scale") or (meta["alpha"] / meta["dim"] if meta else None)
        if scale is None:
            raise ValueError(f"{adapter_dir}: no automodel_native_meta.json to read the adapter scale (alpha / rank) from")
        return cls(module, int(m.group(1)), A.ravel(), B.ravel(), float(scale))
