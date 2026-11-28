"""LoRA fine-tuning of Qwen3.8-27B on a tokenized corpus.

    python -m main.sft.train_lora --config configs/sft/rank32.yaml --corpus corpus_tok.jsonl --out-dir runs/student \
        [key=value ...]

Two recipes use this trainer (configs/sft/):

    rank32      rank-32 adapters on every linear layer of the language model, AdamW. The student recipe; masked SFT
                is the same command on a masked corpus.
    rank1_sgd   one rank-1 adapter on layers.24.mlp.down_proj with A frozen, plain SGD, a snapshot after every step.
                The influence code (main.influence) works at one checkpoint of this run: step 304, the end of the
                first epoch.

The model is loaded by main.model.load_nemo_model. Qwen3.8-27B uses NeMo AutoModel's qwen3_5 model class (the model
type its checkpoint declares), which is why class names and the adapter metadata say qwen3_5.

One optimizer step is one batch of data.batch_size rows, run as micro-batches whose gradients accumulate. The loss of
a row is sum(w * nll) / max(sum(w), 1) over its supervised tokens (main.sft.common.batch_loss); the batch loss is the
sum over its rows.

Run directory:

    config.json                 resolved config, corpus path, package versions, command line
    metrics.jsonl               one row per step: learning_rate, loss_sum, loss, grad_norm (before clipping), ...
    data_order.jsonl            the ex_ids of every step's batch
    checkpoints/step_NNNNNN/    adapter after step N: every epoch end, and every snapshot_every_steps steps
    adapter_final/              adapter after the last step that was run: the end of the run, or the max_steps stop
    resume/                     state to continue the run: removed when the full run completes, kept after a
                                max_steps stop

An adapter directory holds adapter_model.safetensors (the lora_A / lora_B tensors of every adapted module under the
module's dotted name, fp32) and automodel_native_meta.json (rank, alpha, scale, ...).

Deliberate numerics:
  * Adapters are fp32 on a bf16 base. The low-rank update is computed in fp32 from the upcast input and rounded to
    bf16 once, when it is added to the base output.
  * The initialisation of an adapter depends only on its parameter name, its shape and lora.init_seed, never on which
    other modules carry adapters, so a module starts from the same A in every run.
  * The batch order is exact; the arithmetic is not. Two runs with the same seed agree on the first step's loss to
    about 1e-7 and differ by about 1e-3 per step afterwards.
"""

from __future__ import annotations

import argparse
import fnmatch
import glob
import hashlib
import json
import os
import re
import shutil
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ..io import log, write_json
from ..model import ADAPTER_FILE, ADAPTER_META_FILE, load_nemo_model, pad_token_id
from .common import RunLog, batch_loss, checkpoint_decoder_blocks, clean_name, lr_factor, provenance, row_nll_sums
from .config import LoraConfig, TrainConfig, load_config
from .data import collate, epoch_batches, load_rows, sort_by_length, split_microbatches, steps_per_epoch

LORA_TAG = "lora_"  # every adapter parameter has this in its name; no base parameter does


# ------------------------------------------------------------------------------------------------------ adapters


class _LoRAForward:
    """forward() of an nn.Linear that carries a low-rank update: y = W x + b + B (A x) * scale.

    The base product runs in the layer's own precision (bf16). The update runs in the adapter's precision (fp32) on
    the upcast input, is scaled between A and B, and is rounded to the base precision once, when the two are added.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight, self.bias)
        update = self.lora_B(self.lora_A(x.to(self.lora_A.weight.dtype)) * self.scale)
        return base + update.to(base.dtype)


_LORA_CLASSES: Dict[type, type] = {}


def _lora_class(linear_class: type) -> type:
    """The linear class with the LoRA forward mixed in (one class per kind of linear layer in the model)."""
    if linear_class not in _LORA_CLASSES:
        _LORA_CLASSES[linear_class] = type("LoRA" + linear_class.__name__, (_LoRAForward, linear_class), {})
    return _LORA_CLASSES[linear_class]


def select_modules(model: torch.nn.Module, target_modules: Sequence[str], exclude_modules: Sequence[str]) -> List[str]:
    """Dotted names of the nn.Linear modules that get an adapter, in module order: those matching a target pattern,
    or, when no target pattern is given, all except those matching an exclude pattern. Patterns are shell-style and
    `*` also matches dots."""
    names = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)]
    if target_modules:
        return [name for name in names if any(fnmatch.fnmatchcase(name, p) for p in target_modules)]
    return [name for name in names if not any(fnmatch.fnmatchcase(name, p) for p in exclude_modules)]


def adapter_init_generator(parameter_name: str, init_seed: int) -> torch.Generator:
    """The random generator an adapter parameter is initialised from: seeded by a hash of the parameter's name mixed
    with init_seed."""
    name_hash = int.from_bytes(hashlib.blake2b(parameter_name.encode(), digest_size=8).digest(), "big")
    return torch.Generator().manual_seed((name_hash ^ (int(init_seed) * 0x9E3779B97F4A7C15)) % (2**63 - 1))


def init_adapters(model: torch.nn.Module, init_seed: int) -> Tuple[int, int]:
    """Initialise every adapter: A ~ N(0, 2 / (fan_in + fan_out)) from its own generator, B = 0, so training starts
    from the base model. Returns (number of A tensors, number of B tensors)."""
    n_a = n_b = 0
    for name, parameter in model.named_parameters():
        if LORA_TAG not in name:
            continue
        name = clean_name(name)
        with torch.no_grad():
            if ".lora_A." in name:
                generator = adapter_init_generator(name, init_seed)
                std = (2.0 / float(parameter.shape[0] + parameter.shape[1])) ** 0.5
                values = torch.empty(parameter.shape, dtype=torch.float32).normal_(0.0, std, generator=generator)
                parameter.copy_(values.to(parameter.dtype))
                n_a += 1
            elif ".lora_B." in name:
                parameter.zero_()
                n_b += 1
    return n_a, n_b


def add_adapters(model: torch.nn.Module, lora: LoraConfig) -> List[str]:
    """Freeze the model and attach an initialised rank-`lora.rank` adapter to every selected linear layer.

    Each selected module gets two bias-free fp32 linears, lora_A [rank, in] and lora_B [out, rank], and the forward
    of _LoRAForward. With lora.freeze_a only the B matrices train. Returns the names of the adapted modules.
    Call it before moving the model to the GPU, so that the adapters move with it.
    """
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    selected = set(select_modules(model, lora.target_modules, lora.exclude_modules))
    adapted = []
    for name, module in list(model.named_modules()):
        if name not in selected:
            continue
        kwargs = {"bias": False, "dtype": torch.float32, "device": module.weight.device}
        module.lora_A = torch.nn.Linear(module.in_features, lora.rank, **kwargs)
        module.lora_B = torch.nn.Linear(lora.rank, module.out_features, **kwargs)
        module.scale = lora.alpha / lora.rank
        module.__class__ = _lora_class(type(module))
        adapted.append(name)
    if not adapted:
        raise ValueError("no linear module matches lora.target_modules / lora.exclude_modules")
    init_adapters(model, lora.init_seed)
    if lora.freeze_a:
        for name, parameter in model.named_parameters():
            if ".lora_A." in name:
                parameter.requires_grad_(False)
    return adapted


def adapter_parameters(model: torch.nn.Module) -> Dict[str, torch.nn.Parameter]:
    """Adapter parameters by their name in the unwrapped model (the names used in adapter files)."""
    return {clean_name(name): parameter for name, parameter in model.named_parameters() if LORA_TAG in name}


def save_adapter(model: torch.nn.Module, out_dir: str, meta: Dict[str, Any]) -> str:
    """Write the adapter (A and B of every adapted module, frozen or not) and its meta file to out_dir."""
    from safetensors.torch import save_file

    tensors = {name: parameter.detach().contiguous().cpu() for name, parameter in adapter_parameters(model).items()}
    if not tensors:
        raise ValueError("the model carries no adapter")
    os.makedirs(out_dir, exist_ok=True)
    save_file(tensors, os.path.join(out_dir, ADAPTER_FILE))
    write_json(os.path.join(out_dir, ADAPTER_META_FILE), meta)
    return out_dir


def base_model_id(name_or_path: str) -> str:
    """The Hugging Face id for a path inside a hub cache (.../models--ORG--NAME/snapshots/HASH), else the argument."""
    match = re.search(r"models--([^/]+)--([^/]+)/snapshots/", name_or_path)
    return f"{match.group(1)}/{match.group(2)}" if match else name_or_path


def adapter_meta(model: torch.nn.Module, cfg: TrainConfig, n_trainable: int) -> Dict[str, Any]:
    """Content of the adapter's meta file. Readers need `linear_scale` (or dim and alpha); the rest documents how the
    adapter was made."""
    lora = cfg.lora
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    return {
        "format": "automodel_native",  # tensors are named after the modules of the NeMo AutoModel tree
        "tree": f"custom_{model_type}",
        "dim": lora.rank,
        "alpha": lora.alpha,
        "linear_scale": lora.alpha / lora.rank,
        "lora_dtype": "float32",
        "init": "A ~ N(0, 2 / (fan_in + fan_out)), generator seeded by blake2b(parameter name) ^ init_seed; B = 0",
        "init_seed": lora.init_seed,
        "frozen_A": lora.freeze_a,
        "base_model": base_model_id(cfg.model.name_or_path),
        "trainable_params": n_trainable,
    }


# -------------------------------------------------------------------------------------------------------- resume


def save_resume_bundle(
    out_dir: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    meta: Dict[str, Any],
    step: int,
    next_epoch: int,
    next_batch: int,
) -> str:
    """Write resume/epoch_<E>_step_<S>/ (adapter, optimizer state, scheduler state and position, torch RNG state),
    then point resume/LATEST at it and delete older bundles. The bundle is written under a temporary name and
    renamed, and LATEST is replaced last, so an interrupted save never leaves a half-written bundle to resume from.
    """
    resume_dir = os.path.join(out_dir, "resume")
    name = f"epoch_{next_epoch}_step_{step:06d}"
    tmp, final = os.path.join(resume_dir, f".tmp_{name}"), os.path.join(resume_dir, name)
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    save_adapter(model, tmp, meta)
    torch.save(optimizer.state_dict(), os.path.join(tmp, "optimizer.pt"))
    rng = {"torch_cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    torch.save(rng, os.path.join(tmp, "rng.pt"))
    state = {"step": step, "next_epoch": next_epoch, "next_batch": next_batch, "scheduler": scheduler.state_dict()}
    write_json(os.path.join(tmp, "trainer_state.json"), state)
    if os.path.exists(final):
        shutil.rmtree(final)
    os.rename(tmp, final)
    latest_tmp = os.path.join(resume_dir, ".LATEST.tmp")
    with open(latest_tmp, "w", encoding="utf-8") as f:
        f.write(name)
    os.replace(latest_tmp, os.path.join(resume_dir, "LATEST"))
    for other in glob.glob(os.path.join(resume_dir, "epoch_*_step_*")):
        if os.path.isdir(other) and other != final:
            shutil.rmtree(other)
    return final


def load_resume_bundle(
    out_dir: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
) -> Optional[Tuple[int, int, int]]:
    """Restore adapter, optimizer, scheduler and RNG state from resume/LATEST. Returns (step, next_epoch, next_batch),
    or None when there is nothing to resume from."""
    from safetensors.torch import load_file

    resume_dir = os.path.join(out_dir, "resume")
    latest = os.path.join(resume_dir, "LATEST")
    if not os.path.exists(latest):
        return None
    with open(latest, encoding="utf-8") as f:
        bundle = os.path.join(resume_dir, f.read().strip())
    if not os.path.exists(os.path.join(bundle, "trainer_state.json")):
        return None
    tensors = load_file(os.path.join(bundle, ADAPTER_FILE))
    parameters = adapter_parameters(model)
    if set(tensors) != set(parameters):
        difference = sorted(set(tensors) ^ set(parameters))[:4]
        raise ValueError(f"{bundle}: adapter tensors do not match this model's adapters, e.g. {difference}")
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(tensors[name].to(device=parameter.device, dtype=parameter.dtype))
    optimizer_state = torch.load(os.path.join(bundle, "optimizer.pt"), map_location=device, weights_only=True)
    optimizer.load_state_dict(optimizer_state)
    with open(os.path.join(bundle, "trainer_state.json"), encoding="utf-8") as f:
        state = json.load(f)
    scheduler.load_state_dict(state["scheduler"])
    rng = torch.load(os.path.join(bundle, "rng.pt"), weights_only=True)
    torch.set_rng_state(rng["torch_cpu"])
    if torch.cuda.is_available() and rng["cuda"]:
        torch.cuda.set_rng_state_all(rng["cuda"][: torch.cuda.device_count()])
    return state["step"], state["next_epoch"], state["next_batch"]


# ------------------------------------------------------------------------------------------------------ training


def build_optimizer(parameters: List[torch.nn.Parameter], cfg: TrainConfig) -> torch.optim.Optimizer:
    o = cfg.optim
    if o.name == "sgd":
        return torch.optim.SGD(parameters, lr=o.lr, momentum=o.momentum, weight_decay=o.weight_decay)
    return torch.optim.AdamW(parameters, lr=o.lr, betas=(o.beta1, o.beta2), eps=o.eps, weight_decay=o.weight_decay)


def train(
    model: torch.nn.Module,
    rows: List[Dict[str, Any]],
    cfg: TrainConfig,
    out_dir: str,
    pad_id: int,
    device: torch.device,
    meta: Dict[str, Any],
) -> int:
    """Train the adapters of `model` (already on `device`) on `rows`; write logs, snapshots, resume bundles and the
    final adapter under out_dir. Continues from out_dir/resume if a bundle is there. Returns the last step."""
    d, o = cfg.data, cfg.optim
    per_epoch = steps_per_epoch(len(rows), d.batch_size)
    total_full = per_epoch * d.num_epochs
    if total_full == 0:
        raise ValueError(f"{len(rows)} usable rows are fewer than one batch of {d.batch_size}")
    total_steps = total_full if cfg.max_steps is None else min(total_full, cfg.max_steps)
    stopped_early = total_steps < total_full
    log("train", f"{len(rows):,} rows, {total_steps} steps" + (f" of a {total_full}-step run" if stopped_early else ""))
    os.makedirs(out_dir, exist_ok=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = build_optimizer(trainable, cfg)
    # the schedule spans the full run even when this launch stops early, so an early stop is a prefix of the full run
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, o.warmup_steps, total_full))

    def snapshot(at_step: int) -> None:
        save_adapter(model, os.path.join(out_dir, "checkpoints", f"step_{at_step:06d}"), meta)

    step, start_epoch, start_batch = 0, 0, 0
    resumed = load_resume_bundle(out_dir, model, optimizer, scheduler, device)
    if resumed is not None:
        step, start_epoch, start_batch = resumed
        if step > total_steps:
            raise ValueError(
                f"the resume bundle is at step {step}, past this launch's last step {total_steps}; raise or drop max_steps"
            )
        log("train", f"resumed at step {step} (epoch {start_epoch}, batch {start_batch})")
    run_log = RunLog(out_dir, step)

    model.train()
    for epoch in range(start_epoch, d.num_epochs):
        if step >= total_steps:
            break
        for batch_index, batch in enumerate(epoch_batches(rows, d.batch_size, epoch, cfg.seed)):
            if epoch == start_epoch and batch_index < start_batch:
                continue
            t0 = time.time()
            optimizer.zero_grad(set_to_none=True)
            loss_sum, n_tokens = 0.0, 0
            ordered = sort_by_length(batch) if d.sort_batch_by_length else batch
            for chunk in split_microbatches(ordered, d.micro_batch_size):
                tensors = collate(chunk, pad_id)
                logits = model(input_ids=tensors["input_ids"].to(device)).logits
                nll_sum, weight_sum = row_nll_sums(logits, tensors["labels"].to(device), tensors["weights"])
                loss = batch_loss(nll_sum, weight_sum)
                loss.backward()
                loss_sum += float(loss.detach())
                n_tokens += sum(len(row["input_ids"]) for row in chunk)

            gradients = [p.grad for p in trainable if p.grad is not None]
            grad_norm = float(torch.nn.utils.get_total_norm(gradients, norm_type=2.0, foreach=True))
            if o.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(trainable, o.grad_clip_norm)
            optimizer.step()
            learning_rate = scheduler.get_last_lr()[0]
            scheduler.step()
            step += 1

            step_seconds = time.time() - t0
            gpu_mem_gib = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
            run_log.write(
                {
                    "step": step,
                    "epoch": epoch,
                    "learning_rate": learning_rate,
                    "loss_sum": loss_sum,
                    "loss": loss_sum / len(batch),
                    "grad_norm": grad_norm,
                    "num_sequences": len(batch),
                    "num_tokens": n_tokens,
                    "tokens_per_second": round(n_tokens / step_seconds, 1),
                    "step_seconds": round(step_seconds, 4),
                    "gpu_mem_gib": round(gpu_mem_gib, 2),
                },
                [row["ex_id"] for row in batch],
            )
            if cfg.snapshot_every_steps and step % cfg.snapshot_every_steps == 0:
                snapshot(step)
            if step % 10 == 0 or step == total_steps:
                log(
                    "train",
                    f"step {step}/{total_steps} loss {loss_sum / len(batch):.4f} grad_norm {grad_norm:.2f} "
                    f"lr {learning_rate:.2e} mem {gpu_mem_gib:.1f}G",
                )
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            if step >= total_steps:
                break
        snapshot(step)
        if step < total_steps:
            save_resume_bundle(out_dir, model, optimizer, scheduler, meta, step, next_epoch=epoch + 1, next_batch=0)
    run_log.close()

    if stopped_early:
        # keep a bundle at the stop point: a later launch with a larger (or no) max_steps continues from here
        save_resume_bundle(
            out_dir, model, optimizer, scheduler, meta, step, next_epoch=step // per_epoch, next_batch=step % per_epoch
        )
        log("train", f"stopped at step {step}; resume/ is kept so the run can be continued to step {total_full}")
    save_adapter(model, os.path.join(out_dir, "adapter_final"), meta)
    if not stopped_early:
        shutil.rmtree(os.path.join(out_dir, "resume"), ignore_errors=True)
    log("train", f"done: {step} steps -> {out_dir}")
    return step


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="YAML recipe (configs/sft/rank32.yaml or rank1_sgd.yaml)")
    ap.add_argument("--corpus", required=True, help="tokenized corpus (jsonl)")
    ap.add_argument("--out-dir", required=True, help="run directory; an interrupted run in it is continued")
    ap.add_argument("overrides", nargs="*", help="dotted config overrides, e.g. optim.lr=1e-4 max_steps=304")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    cfg.require_lora_recipe()
    finished = os.path.exists(os.path.join(a.out_dir, "adapter_final", ADAPTER_FILE))
    if finished and not os.path.exists(os.path.join(a.out_dir, "resume", "LATEST")):
        raise SystemExit(f"error: {a.out_dir} already holds a finished run (adapter_final/)")

    from transformers import AutoTokenizer

    rows = load_rows(a.corpus, cfg.data.max_length)
    pad_id = pad_token_id(AutoTokenizer.from_pretrained(cfg.model.name_or_path))
    # cuDNN's attention kernel is switched off so that every attention call, in the first forward pass and in the
    # recomputation inside a checkpointed block, takes the same scaled-dot-product backend.
    torch.backends.cuda.enable_cudnn_sdp(False)
    device = torch.device("cuda")
    # The model and its adapters are built under one fixed random state, the same for every `seed`; each adapter is
    # then drawn again from its own generator (init_adapters), so nothing built here depends on the run's seed.
    torch.manual_seed(cfg.lora.init_seed)
    model = load_nemo_model(cfg.model.name_or_path)
    adapted = add_adapters(model, cfg.lora)
    # The adapters are built; from here on the random state belongs to the run's own seed. Training itself draws no
    # random numbers (dropout is 0, and the batch order is derived from the seed directly).
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    model = model.to(device)
    n_blocks = checkpoint_decoder_blocks(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    log(
        "train",
        f"{len(adapted)} adapted modules, {n_trainable:,} trainable parameters "
        f"({sorted({str(p.dtype) for p in trainable})}), {n_blocks} checkpointed blocks",
    )
    write_json(
        os.path.join(a.out_dir, "config.json"),
        {"trainer": "main.sft.train_lora", "config": cfg.to_dict(), "corpus": a.corpus, "provenance": provenance(model)},
    )
    train(model, rows, cfg, a.out_dir, pad_id, device, adapter_meta(model, cfg, n_trainable))


if __name__ == "__main__":
    main()
