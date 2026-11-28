"""Pieces shared inside main.sft. For the two trainers: the loss of a micro-batch, the learning-rate schedule, activation
checkpointing of the decoder blocks, the per-step logs and the provenance record of a run. For the full-parameter export
and the adapter merge: locating the base checkpoint and copying its files that are not weights."""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.checkpoint import checkpoint

from ..corpus import IGNORE_INDEX
from ..model import backbone_and_layers

# torch's checkpoint wrapper puts the wrapped block under this attribute, which then shows up in parameter names
CHECKPOINT_WRAPPER_TAG = "._checkpoint_wrapped_module"


# ---------------------------------------------------------------------------------------------------------- loss


def row_nll_sums(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per row of a micro-batch: sum_t w_t * nll_t and sum_t w_t over its supervised positions (float32 [B] each).

    The log-softmax runs in fp32 and only at supervised positions. Per position this is the same value as an fp32
    log-softmax over the whole [B, S, V] logits tensor, which at a 248k vocabulary would dominate GPU memory.
    """
    labels = labels.to(logits.device)
    valid = labels != IGNORE_INDEX
    b_idx, s_idx = valid.nonzero(as_tuple=True)
    log_probs = torch.log_softmax(logits[b_idx, s_idx].float(), dim=-1)
    token_logp = log_probs.gather(-1, labels[b_idx, s_idx].unsqueeze(-1)).squeeze(-1)
    nll_sum = torch.zeros(labels.shape[0], device=logits.device, dtype=token_logp.dtype)
    w = weights.to(logits.device)[b_idx, s_idx].to(token_logp.dtype)
    nll_sum.index_add_(0, b_idx, -token_logp * w)
    weight_sum = torch.zeros(labels.shape[0], device=logits.device, dtype=token_logp.dtype)
    weight_sum.index_add_(0, b_idx, w)
    return nll_sum, weight_sum


def _chunk_log_prob(hidden: torch.Tensor, head_weight: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """log p(target) for a chunk of final hidden states: the head product in the model's own precision (bf16), then
    an fp32 log-softmax, exactly the operations row_nll_sums applies to the model's logits."""
    logits = hidden @ head_weight.t()
    return torch.log_softmax(logits.float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def row_nll_sums_chunked(
    hidden: torch.Tensor, head_weight: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor, chunk_tokens: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """row_nll_sums computed from the final hidden states [B, S, H] and the output-embedding matrix instead of from
    logits: the supervised positions go through the head chunk_tokens at a time, and every chunk is checkpointed, so
    its [chunk, V] logits exist only while that chunk is computed (once in the forward pass, once in the backward
    pass). Per token the result is the same; rows are summed chunk by chunk, so only the order of additions differs.
    """
    valid = labels != IGNORE_INDEX
    b_idx, s_idx = valid.nonzero(as_tuple=True)
    hidden_sup, targets = hidden[b_idx, s_idx], labels[b_idx, s_idx]
    nll_sum = torch.zeros(labels.shape[0], device=hidden.device, dtype=torch.float32)
    w = weights.to(hidden.device)[b_idx, s_idx].float()
    for start in range(0, hidden_sup.shape[0], chunk_tokens):
        part = slice(start, start + chunk_tokens)
        token_logp = checkpoint(_chunk_log_prob, hidden_sup[part], head_weight, targets[part], use_reentrant=False)
        nll_sum = nll_sum.index_add(0, b_idx[part], -token_logp * w[part])
    weight_sum = torch.zeros(labels.shape[0], device=hidden.device, dtype=torch.float32).index_add_(0, b_idx, w)
    return nll_sum, weight_sum


def batch_loss(nll_sum: torch.Tensor, weight_sum: torch.Tensor) -> torch.Tensor:
    """Loss of a micro-batch: the sum over its rows of sum(w * nll) / max(sum(w), 1).

    In an unmasked corpus the weights of a row are 1 / n on its n response tokens and sum to 1 (up to rounding), so a
    row's loss is its mean response NLL and every row counts the same. Masking sets some weights to 0 and leaves the
    others at 1 / n: the weight sum drops below 1, the divisor stays 1, and the row's loss is the sum of nll / n over
    its remaining tokens. A masked token is thus removed from the loss without up-weighting the tokens that remain,
    which is the objective the masked-SFT results were obtained with.
    """
    return (nll_sum / weight_sum.clamp(min=1)).sum()


# ------------------------------------------------------------------------------------------------------ schedule


def lr_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Multiplier of the peak learning rate for the optimizer step with 0-based index `step`: linear warmup over
    warmup_steps steps (the first step already gets 1 / warmup_steps), then a cosine from 1 to 0 over the rest of the
    total_steps-step run. total_steps is always the length of the FULL run, also when a run is stopped early."""
    if warmup_steps and step < warmup_steps:
        return (step + 1) / warmup_steps
    frac = min((step - warmup_steps) / max(total_steps - warmup_steps, 1), 1.0)
    return 0.5 * (1 + math.cos(math.pi * frac))


# ------------------------------------------------------------------------------------- activation checkpointing


def checkpoint_decoder_blocks(model: torch.nn.Module) -> int:
    """Wrap every decoder block in an activation checkpoint: its activations are dropped after the forward pass and
    recomputed in the backward pass (the model's own gradient-checkpointing switch does nothing on this module tree).
    Returns the number of wrapped blocks. Parameter names gain CHECKPOINT_WRAPPER_TAG; see clean_name."""
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    backbone, blocks = backbone_and_layers(model)
    # The blocks are replaced in place, so the container that holds them (a ModuleDict or ModuleList) and the name of
    # each block in it are needed, not only the blocks themselves.
    container = getattr(backbone, "layers", None)
    named_blocks = [] if container is None else list(container.named_children())
    if len(named_blocks) != len(blocks) or any(child is not block for (_, child), block in zip(named_blocks, blocks)):
        raise ValueError("the decoder blocks are not the children of the backbone's `layers` container")
    for name, block in named_blocks:
        # add_module replaces the entry in a ModuleDict and in a ModuleList alike
        container.add_module(name, checkpoint_wrapper(block, preserve_rng_state=True))
    return len(named_blocks)


def clean_name(parameter_name: str) -> str:
    """A parameter name without the checkpoint wrapper's attribute, i.e. as in the unwrapped model."""
    return parameter_name.replace(CHECKPOINT_WRAPPER_TAG, "")


# ---------------------------------------------------------------------------------------------------------- logs


def truncate_jsonl(path: str, max_step: int) -> None:
    """Drop the rows of a per-step log whose step is > max_step (steps that are about to be run again)."""
    if not os.path.exists(path):
        return
    keep = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                if json.loads(line).get("step", 0) <= max_step:
                    keep.append(line)
            except json.JSONDecodeError:
                pass
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.writelines(keep)
    os.replace(tmp, path)


class RunLog:
    """metrics.jsonl (one row of numbers per optimizer step) and data_order.jsonl (the ex_ids of every step's batch).
    Opening it at step s keeps the rows of steps <= s and drops later ones, so a step never appears twice."""

    def __init__(self, out_dir: str, step: int) -> None:
        paths = [os.path.join(out_dir, name) for name in ("metrics.jsonl", "data_order.jsonl")]
        for path in paths:
            truncate_jsonl(path, step)
        self._metrics = open(paths[0], "a", encoding="utf-8")
        self._order = open(paths[1], "a", encoding="utf-8")

    def write(self, metrics: Dict[str, Any], ex_ids: List[int]) -> None:
        self._metrics.write(json.dumps(metrics) + "\n")
        self._metrics.flush()
        self._order.write(json.dumps({"step": metrics["step"], "epoch": metrics["epoch"], "ex_ids": ex_ids}) + "\n")
        self._order.flush()

    def close(self) -> None:
        self._metrics.close()
        self._order.close()


# ---------------------------------------------------------------------------------------------------- provenance


def _qualified_name(function: Any) -> str:
    return f"{getattr(function, '__module__', '?')}.{getattr(function, '__qualname__', repr(function))}"


def linear_attention_kernels(model: torch.nn.Module) -> Dict[str, str]:
    """Which implementations the model's gated-delta-rule (linear attention) layers are bound to. They depend on the
    installed packages and are part of a run's numerics, so they are recorded with the run."""
    for module in model.modules():
        rule = getattr(module, "chunk_gated_delta_rule", None)
        if rule is not None:
            conv = getattr(module, "causal_conv1d_fn", None)
            return {
                "chunk_gated_delta_rule": _qualified_name(rule),
                "causal_conv1d": "torch conv1d" if conv is None else _qualified_name(conv),
            }
    return {}


def provenance(model: Optional[torch.nn.Module] = None) -> Dict[str, Any]:
    """Package versions, the command line and the linear-attention kernels of this run."""
    from importlib import metadata

    versions = {}
    for package in ("torch", "nemo_automodel", "transformers", "torchao", "safetensors", "numpy", "fla_core"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    record: Dict[str, Any] = {"versions": versions, "argv": sys.argv}
    if model is not None:
        record["linear_attention_kernels"] = linear_attention_kernels(model)
    return record


# ------------------------------------------------------------------------------------------ base checkpoint files


def base_checkpoint_dir(name_or_path: str) -> str:
    """Directory of the base checkpoint's files: the path itself, or the hub cache snapshot of a Hugging Face id."""
    if os.path.isdir(name_or_path):
        return name_or_path
    from huggingface_hub import snapshot_download

    return snapshot_download(name_or_path, local_files_only=True)


def copy_auxiliary_files(base_dir: str, out_dir: str) -> None:
    """Copy the files of a checkpoint directory that are not weight shards (config, tokenizer, chat template, shard
    index) into out_dir, which is created if needed. A checkpoint written next to them loads like the base model."""
    os.makedirs(out_dir, exist_ok=True)
    for file_name in os.listdir(base_dir):
        if file_name.endswith((".json", ".txt", ".jinja")) or file_name.startswith("tokenizer"):
            target = os.path.join(out_dir, file_name)
            # copy the content only: files in a hub cache are read-only, and writing the same out_dir a second time
            # must be able to overwrite them
            if os.path.exists(target):
                os.chmod(target, 0o644)
            shutil.copyfile(os.path.join(base_dir, file_name), target)
            os.chmod(target, 0o644)
