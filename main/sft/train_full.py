"""Full-parameter fine-tuning of Qwen3.8-27B on one GPU, with AdamW stepped on the CPU.

    python -m main.sft.train_full --config configs/sft/full.yaml --corpus corpus_tok.jsonl --out-dir runs/full \
        [key=value ...]

Same data, batch order, loss and learning-rate schedule as the LoRA trainer, with every language-model weight trained:

    model       loaded by main.model.load_nemo_model in bf16, built without the multi-token-prediction head (it never
                enters the loss); the vision tower is frozen. Qwen3.8-27B uses NeMo AutoModel's qwen3_5 model class
                (the model type its checkpoint declares), which is why class names say qwen3_5.
    precision   weights, gradients and both AdamW moments are bf16. A bf16 weight only moves when its update exceeds
                half a unit in the last place, so every step logs the share of sampled weights that changed
                (updated_fraction in metrics.jsonl).
    optimizer   torchao's CPUOffloadOptimizer around fused AdamW: weights and gradients stay on the GPU, each backward
                pass copies the gradients to pinned host buffers, AdamW steps there, and the new weights are copied
                back once per step. The moments never occupy GPU memory.
    clipping    the global gradient norm is taken from the GPU gradients (fp32 accumulation); the clip factor is
                applied inside the fused AdamW step, so no extra pass over the host gradients is needed.
    memory      every decoder block is activation-checkpointed, and the head + cross-entropy run on chunks of
                supervised tokens (main.sft.common.row_nll_sums_chunked).

Two options: `max_steps=N` stops after N steps of the full schedule, which gives the step-N state of the full run, and
`save_adam_second_moments=true` writes AdamW's second moments at the last step. Together they are the inputs of a
full-parameter influence scorer. That scorer is not part of this release: nothing here reads adam_v/.

Run directory:

    config.json, metrics.jsonl, data_order.jsonl     as for the LoRA trainer
    hf_final/           the trained model in the base checkpoint's layout (same shards, names, dtypes; config and
                        tokenizer files copied), loadable like the base model
    adam_v/             v.NNN.safetensors (second moment of every trained tensor, under its checkpoint name) + meta.json

There is no resume: an interrupted run starts again from step 0.

Cost of the reference runs on one H200: 912 steps in 3.3 h (13 s per step on average, median 11 s) and 120 GiB peak
GPU memory. Host memory: the optimizer holds four bf16 copies of the 26.9 B trained values, 50 GiB each (200 GiB): the
weights and the gradients in page-locked buffers for the transfers to and from the GPU, and AdamW's two moments. The
jobs peaked at 255 GiB of resident host memory; they were given 360 GiB and 48 CPUs (the CPUs run the AdamW step).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

from ..io import log, write_json
from ..model import load_nemo_model, pad_token_id
from .common import (
    RunLog,
    base_checkpoint_dir,
    batch_loss,
    checkpoint_decoder_blocks,
    clean_name,
    copy_auxiliary_files,
    lr_factor,
    provenance,
    row_nll_sums_chunked,
)
from .config import TrainConfig, load_config
from .data import collate, epoch_batches, load_rows, sort_by_length, split_microbatches, steps_per_epoch

ADAM_SHARD_BYTES = 10e9  # size of one adam_v file
PROBE_ELEMENTS = 1 << 20  # weights sampled per probe tensor for updated_fraction


def checkpoint_key(parameter_name: str) -> str:
    """Parameter name in the module tree -> tensor name in the base checkpoint. The tree keeps a few fp32 parameters
    in `_fp32_params` holder modules, which the checkpoint does not have."""
    return clean_name(parameter_name).replace("._fp32_params.", ".")


def load_model(name_or_path: str) -> torch.nn.Module:
    """The base model on the CPU, built without the multi-token-prediction head, with every language-model parameter
    trainable and the vision tower frozen."""
    model = load_nemo_model(name_or_path, num_nextn_predict_layers=0)
    if getattr(model, "mtp", None) is not None:
        raise ValueError("the multi-token-prediction head was built; it must not be trained")
    if model.lm_head.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr():
        raise ValueError("input and output embeddings are tied; the export writes them as two tensors")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not ("visual" in name or "vision" in name))
    return model


def micro_batch_loss(
    model: torch.nn.Module, input_ids: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor, chunk_tokens: int
) -> torch.Tensor:
    """Loss of one micro-batch from the final hidden states, without materialising the logits of all positions."""
    hidden = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
    nll_sum, weight_sum = row_nll_sums_chunked(hidden, model.lm_head.weight, labels, weights, chunk_tokens)
    return batch_loss(nll_sum, weight_sum)


def clip_through_grad_scale(optimizer: Any, trainable: List[torch.nn.Parameter], max_norm: float) -> float:
    """Global gradient norm, and gradient clipping folded into the optimizer step. Returns the norm before clipping.

    The norm is computed from the GPU gradients (after the last micro-batch they equal the host copies AdamW steps on),
    per tensor in fp32. Fused AdamW divides every gradient by `optimizer.grad_scale` when it is set (the hook mixed
    precision training uses to unscale gradients), so grad_scale = 1 / clip_coefficient applies exactly the clipped
    gradient without a separate pass over 27B host gradient values.
    """
    norms = [torch.linalg.vector_norm(p.grad, dtype=torch.float32) for p in trainable if p.grad is not None]
    norm = float(torch.stack(norms).square().sum().sqrt())
    coefficient = max_norm / (norm + 1e-6) if (max_norm > 0 and norm > max_norm) else 1.0
    grad_scale = None if coefficient == 1.0 else torch.full((1,), 1.0 / coefficient, dtype=torch.float32)
    for inner in optimizer.optim_dict.values():
        inner.grad_scale = grad_scale
    if optimizer.d_opt is not None:
        optimizer.d_opt.grad_scale = grad_scale
    return norm


def set_learning_rate(optimizer: Any, learning_rate: float) -> None:
    """Set the learning rate of every optimizer inside the CPU-offload wrapper (one per offloaded tensor, plus the
    on-GPU one for small tensors)."""
    inner_optimizers = list(optimizer.optim_dict.values())
    if optimizer.d_opt is not None:
        inner_optimizers.append(optimizer.d_opt)
    for inner in inner_optimizers:
        for group in inner.param_groups:
            group["lr"] = learning_rate


def export_checkpoint(model: torch.nn.Module, base_dir: str, out_dir: str) -> None:
    """Write out_dir in the base checkpoint's shard layout: every base tensor is replaced by the trained tensor when
    the model trained it (stored in the base dtype) and copied otherwise (vision tower, the unbuilt MTP head). A
    trained tensor that is missing from the base, or has another shape, is an error."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    trained = {checkpoint_key(name): p.detach() for name, p in model.named_parameters() if p.requires_grad}
    with open(os.path.join(base_dir, "model.safetensors.index.json"), encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]
    missing = sorted(key for key in trained if key not in weight_map)
    if missing:
        raise ValueError(f"{len(missing)} trained tensors are not in the base checkpoint, e.g. {missing[:8]}")
    copy_auxiliary_files(base_dir, out_dir)
    used = set()
    for shard in sorted(name for name in os.listdir(base_dir) if name.endswith(".safetensors")):
        tensors = {}
        with safe_open(os.path.join(base_dir, shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                base_tensor = f.get_tensor(key)
                if key in trained:
                    tensor = trained[key].to(device="cpu", dtype=base_tensor.dtype).contiguous()
                    if tensor.shape != base_tensor.shape:
                        raise ValueError(f"{key}: trained shape {tuple(tensor.shape)}, base {tuple(base_tensor.shape)}")
                    tensors[key] = tensor
                    used.add(key)
                else:
                    tensors[key] = base_tensor.contiguous()
        save_file(tensors, os.path.join(out_dir, shard), metadata={"format": "pt"})
    if used != set(trained):
        raise ValueError(f"trained tensors not written: {sorted(set(trained) - used)[:8]}")
    log("full", f"exported {len(used)} trained tensors in the base layout -> {out_dir}")


def optimizer_state(optimizer: Any, parameter: torch.nn.Parameter) -> Dict[str, Any]:
    """AdamW state of one trained parameter: kept by its own host-side optimizer when the tensor is offloaded, by the
    shared on-GPU optimizer when it is small."""
    if parameter in optimizer.optim_dict:
        return optimizer.optim_dict[parameter].state.get(optimizer.param_d2h_map[parameter], {})
    return optimizer.d_opt.state.get(parameter, {}) if optimizer.d_opt is not None else {}


def save_second_moments(model: torch.nn.Module, optimizer: Any, out_dir: str, meta: Dict[str, Any]) -> None:
    """Write AdamW's second moment (exp_avg_sq) of every trained tensor to out_dir/v.NNN.safetensors under the
    tensor's checkpoint name, in the stored dtype, plus meta.json."""
    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    shard: Dict[str, Any] = {}
    shard_bytes, files, adam_steps = 0, [], set()

    def flush() -> None:
        nonlocal shard, shard_bytes
        file_name = f"v.{len(files):03d}.safetensors"
        save_file(shard, os.path.join(out_dir, file_name))
        files.append(file_name)
        shard, shard_bytes = {}, 0

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        state = optimizer_state(optimizer, parameter)
        if "exp_avg_sq" not in state:
            raise ValueError(f"no AdamW second moment for {name}")
        second_moment = state["exp_avg_sq"]
        adam_steps.add(int(float(state.get("step", -1))))
        shard[checkpoint_key(name)] = second_moment.detach().to("cpu").contiguous()
        shard_bytes += second_moment.numel() * second_moment.element_size()
        if shard_bytes > ADAM_SHARD_BYTES:
            flush()
    if shard:
        flush()
    write_json(os.path.join(out_dir, "meta.json"), {**meta, "adam_steps": sorted(adam_steps), "files": files})
    log("full", f"AdamW second moments -> {out_dir} ({len(files)} files, AdamW step counts {sorted(adam_steps)})")


def train(
    model: torch.nn.Module, rows: List[Dict[str, Any]], cfg: TrainConfig, out_dir: str, pad_id: int, device: torch.device
) -> Tuple[int, Any]:
    """Train every trainable parameter of `model` (already on `device`, blocks checkpointed) on `rows`.
    Returns (last step, optimizer); the optimizer is None when max_steps is 0."""
    from torchao.optim import CPUOffloadOptimizer

    d, o = cfg.data, cfg.optim
    total_full = steps_per_epoch(len(rows), d.batch_size) * d.num_epochs
    if total_full == 0:
        raise ValueError(f"{len(rows)} usable rows are fewer than one batch of {d.batch_size}")
    total_steps = total_full if cfg.max_steps is None else min(total_full, cfg.max_steps)
    early = f" of a {total_full}-step run" if total_steps < total_full else ""
    log("full", f"{len(rows):,} rows, {total_steps} steps{early}")
    trainable = [p for p in model.parameters() if p.requires_grad]
    if total_steps == 0:
        return 0, None  # nothing to train: no optimizer, no pinned host buffers
    t0 = time.time()
    optimizer = CPUOffloadOptimizer(
        trainable,
        torch.optim.AdamW,
        offload_gradients=False,
        lr=o.lr,
        betas=(o.beta1, o.beta2),
        eps=o.eps,
        weight_decay=o.weight_decay,
        fused=True,
    )
    n_small = sum(len(group["params"]) for group in optimizer.d_param_groups)
    log(
        "full",
        f"optimizer: {len(optimizer.param_d2h_map)} tensors stepped on the CPU, {n_small} small ones on the "
        f"GPU; host buffers pinned in {time.time() - t0:.0f} s",
    )

    probe_tags = ("self_attn.q_proj", "mlp.down_proj", "embed_tokens")
    probes = [(name, p) for name, p in model.named_parameters() if p.requires_grad and any(tag in name for tag in probe_tags)][:3]
    os.makedirs(out_dir, exist_ok=True)
    run_log = RunLog(out_dir, 0)
    model.train()
    step = 0
    for epoch in range(d.num_epochs):
        if step >= total_steps:
            break
        for batch in epoch_batches(rows, d.batch_size, epoch, cfg.seed):
            if step >= total_steps:
                break
            t0 = time.time()
            ordered = sort_by_length(batch) if d.sort_batch_by_length else batch
            optimizer.zero_grad(set_to_none=True)
            # the schedule spans the full run even when this launch stops early
            learning_rate = o.lr * lr_factor(step, o.warmup_steps, total_full)
            set_learning_rate(optimizer, learning_rate)
            loss_sum, n_tokens, n_padded = 0.0, 0, 0
            for chunk in split_microbatches(ordered, d.micro_batch_size):
                tensors = collate(chunk, pad_id)
                loss = micro_batch_loss(
                    model, tensors["input_ids"].to(device), tensors["labels"].to(device), tensors["weights"], cfg.ce_chunk_tokens
                )
                loss.backward()
                loss_sum += float(loss.detach())
                n_tokens += sum(len(row["input_ids"]) for row in chunk)
                n_padded += tensors["input_ids"].numel()
                del loss
            forward_backward_seconds = time.time() - t0
            grad_norm = clip_through_grad_scale(optimizer, trainable, o.grad_clip_norm)
            before = [p.detach().reshape(-1)[:PROBE_ELEMENTS].clone() for _, p in probes]
            t1 = time.time()
            optimizer.step()
            optimizer_seconds = time.time() - t1
            changed = [float((p.detach().reshape(-1)[:PROBE_ELEMENTS] != b).float().mean()) for (_, p), b in zip(probes, before)]
            step += 1

            step_seconds = time.time() - t0
            gpu_mem_gib = torch.cuda.max_memory_allocated() / 2**30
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
                    "padded_tokens": n_padded,
                    "tokens_per_second": round(n_tokens / step_seconds, 1),
                    "step_seconds": round(step_seconds, 3),
                    "forward_backward_seconds": round(forward_backward_seconds, 3),
                    "optimizer_seconds": round(optimizer_seconds, 3),
                    "gpu_mem_gib": round(gpu_mem_gib, 2),
                    "updated_fraction": {checkpoint_key(name): round(c, 4) for (name, _), c in zip(probes, changed)},
                },
                [row["ex_id"] for row in batch],
            )
            if step <= 5 or step % 10 == 0 or step == total_steps:
                log(
                    "full",
                    f"step {step}/{total_steps} loss {loss_sum / len(batch):.4f} grad_norm {grad_norm:.2f} "
                    f"lr {learning_rate:.2e} mem {gpu_mem_gib:.1f}G {step_seconds:.1f}s (forward + backward "
                    f"{forward_backward_seconds:.1f}s, optimizer {optimizer_seconds:.1f}s) "
                    f"updated {' '.join(f'{c:.3f}' for c in changed)}",
                )
            torch.cuda.reset_peak_memory_stats()
    run_log.close()
    return step, optimizer


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="YAML recipe (configs/sft/full.yaml)")
    ap.add_argument("--corpus", required=True, help="tokenized corpus (jsonl)")
    ap.add_argument("--out-dir", required=True, help="run directory")
    ap.add_argument("overrides", nargs="*", help="dotted config overrides, e.g. max_steps=304")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    cfg.require_full_recipe()
    if os.path.exists(os.path.join(a.out_dir, "hf_final", "config.json")):
        raise SystemExit(f"error: {a.out_dir} already holds a finished run (hf_final/)")

    from transformers import AutoTokenizer

    # the CPU AdamW step is multi-threaded: use the CPUs this process may run on unless OMP_NUM_THREADS says otherwise
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 0)) or len(os.sched_getaffinity(0)))
    rows = load_rows(a.corpus, cfg.data.max_length)
    pad_id = pad_token_id(AutoTokenizer.from_pretrained(cfg.model.name_or_path))
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    t0 = time.time()
    model = load_model(cfg.model.name_or_path).to(device)
    n_blocks = checkpoint_decoder_blocks(model)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    log(
        "full",
        f"model on the GPU in {time.time() - t0:.0f} s: {n_blocks} checkpointed blocks, "
        f"{n_trainable / 1e9:.3f} B trainable, {n_frozen / 1e9:.3f} B frozen (vision tower); "
        f"GPU memory {torch.cuda.memory_allocated() / 2**30:.1f} GiB",
    )
    write_json(
        os.path.join(a.out_dir, "config.json"),
        {"trainer": "main.sft.train_full", "config": cfg.to_dict(), "corpus": a.corpus, "provenance": provenance(model)},
    )

    step, optimizer = train(model, rows, cfg, a.out_dir, pad_id, device)
    if cfg.export_final:
        t0 = time.time()
        export_checkpoint(model, base_checkpoint_dir(cfg.model.name_or_path), os.path.join(a.out_dir, "hf_final"))
        log("full", f"export took {time.time() - t0:.0f} s")
    if cfg.save_adam_second_moments:
        if optimizer is None:
            raise ValueError("save_adam_second_moments needs at least one optimizer step")
        o = cfg.optim
        total_full = steps_per_epoch(len(rows), cfg.data.batch_size) * cfg.data.num_epochs
        last_lr = o.lr * lr_factor(step - 1, o.warmup_steps, total_full)
        save_second_moments(
            model,
            optimizer,
            os.path.join(a.out_dir, "adam_v"),
            {"step": step, "beta1": o.beta1, "beta2": o.beta2, "eps": o.eps, "lr_last": last_lr},
        )
    log("full", f"done: {step} steps -> {a.out_dir}")


if __name__ == "__main__":
    main()
