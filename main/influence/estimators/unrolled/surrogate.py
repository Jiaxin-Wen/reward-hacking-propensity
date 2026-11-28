"""The surrogate trajectory: the rank-1 SGD run replayed on quadratic local models, re-anchored every 20 steps.

The unrolled estimator differentiates through training steps, which needs the Hessian of every step's loss. On the real
run that product is expensive and its adjoint is unstable (a direction grew 41-fold over 16 steps in the research runs).
The post's unrolled scores were therefore computed on a surrogate of the run with a tractable Hessian: the adapter's
trained vector B starts at 0 and takes the same steps as the rank-1 SGD run (the same batch of every step from its
data_order.jsonl, the same learning rate from its metrics.jsonl, the same gradient-norm clipping at 1.0, the same loss),
but the gradient of step t is that of the quadratic local model of local_model.py around an anchor B_k, where k is the
last multiple of 20 below t (so steps 1-20 are anchored at B_0 = 0, steps 21-40 at B_20, ... and the first step of
every chunk takes the true gradient):

    g_t = gradient of the local model at B_{t-1};    c_t = min(1, 1 / (|g_t| + 1e-6));    B_t = B_{t-1} - lr_t c_t g_t.

Inside a chunk the Hessian of every step is the Gauss-Newton matrix of its batch at the chunk's anchor. In the
research runs a surrogate of this kind followed the real run's loss (held-out loss within 0.005 nats over the whole
run) while its B drifted from the real run's (cosine 0.87 at the end of training).

    python -m main.influence.estimators.unrolled.surrogate --base-model Qwen/Qwen3.8-27B \
        --adapter runs/rank1/checkpoints/step_000001 --corpus runs/corpus_tok.jsonl \
        --data-order runs/rank1/data_order.jsonl --metrics runs/rank1/metrics.jsonl \
        --out runs/unrolled/trajectory.npz --adapters-out runs/unrolled/checkpoints

`--adapter` is any checkpoint of the rank-1 run: it supplies the adapted module, the frozen input vector A and the scale
(its trained vector is not read). The trajectory file holds, for t = 0 .. last step (float64, NaN where not yet run):

    B [T+1, d]             the vector after t steps (B[0] = 0)
    gradient [T+1, d]      g_t, before clipping
    anchor_step [T+1]      k: step t used the local model around B[k]
    clip [T+1]             c_t
    learning_rate [T+1]    lr_t
    local_loss [T+1]       mean local-model loss of the batch of step t at B_{t-1}

`--adapters-out` writes B at the end of every chunk (steps 20, 40, ..., 300, 304) as adapter directories
step_NNNNNN: the checkpoints at which rollouts are sampled and target gradients computed (see the package docstring).
A rerun continues an existing `--out` file from its last step; the file is rewritten at every chunk end.

What cannot be reproduced exactly. The trajectory behind the post was computed with a faster variant of this pass (TF32
matmuls in the layers above the adapter, the delta-rule tangent by a central difference through the flash-linear-attention
kernels) and was continued at step 40 from another surrogate run that shared its first two chunks. This module uses the
exact fp32 pass of the adjoint for the trajectory too. Training amplifies such differences (two real runs with one seed
differ by 24 % in B at step 304), so a trajectory computed here will not match the post's step for step; to reproduce
the post's scores, start from its trajectory file. Expected cost: about 2 GPU-hours on an H200 for 304 steps (one
step costs about one Gauss-Newton product of the adjoint, 24 s in the research runs; this module's own run was not timed).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

from ....corpus import load_corpus
from ....io import exit_on_sigterm, log, read_jsonl, save_npz
from ....model import ADAPTER_FILE, Rank1Adapter, load_base_model

CHUNK = 20  # steps per local model (the post's run)
LAST_STEP = 304  # end of the first epoch of the rank-1 run: the checkpoint of the post's influence scores
CLIP_NORM = 1.0  # optim.grad_clip_norm of configs/sft/rank1_sgd.yaml
ARRAYS = ("B", "gradient", "anchor_step", "clip", "learning_rate", "local_loss")


@dataclass
class Trajectory:
    """The arrays of a trajectory file (see the module docstring), indexed by step."""

    B: np.ndarray
    gradient: np.ndarray
    anchor_step: np.ndarray
    clip: np.ndarray
    learning_rate: np.ndarray
    local_loss: np.ndarray

    @classmethod
    def empty(cls, last_step: int, dim: int) -> "Trajectory":
        nan = lambda *shape: np.full(shape, np.nan)
        t = cls(
            nan(last_step + 1, dim), nan(last_step + 1, dim), np.full(last_step + 1, -1), *(nan(last_step + 1) for _ in range(3))
        )
        t.B[0] = 0.0
        return t

    @classmethod
    def load(cls, path: str) -> "Trajectory":
        z = np.load(path, allow_pickle=False)
        return cls(*(z[k] for k in ARRAYS))

    def save(self, path: str, meta: Dict[str, Any]) -> None:
        save_npz(path, **{k: getattr(self, k) for k in ARRAYS}, meta=json.dumps(meta))

    @property
    def last_step(self) -> int:
        """The last step that was run (0 for a fresh trajectory)."""
        return int(np.flatnonzero(np.isfinite(self.B).all(1)).max())

    def chunk_of(self, step: int) -> Tuple[int, int]:
        """(first, last) step of the chunk that holds `step`: the steps run on the same anchor."""
        if not 1 <= step <= self.last_step:
            raise ValueError(f"step {step} is not in the trajectory (steps 1..{self.last_step})")
        same = np.flatnonzero(self.anchor_step[1 : self.last_step + 1] == self.anchor_step[step]) + 1
        return int(same.min()), int(same.max())


def chunk_ends(last_step: int = LAST_STEP, chunk: int = CHUNK) -> List[int]:
    """The last step of every chunk: 20, 40, ..., and the last step itself."""
    return sorted(set(range(chunk, last_step + 1, chunk)) | {last_step})


def clip_factor(gradient_norm: float, clip_norm: float = CLIP_NORM) -> float:
    """c = min(1, clip_norm / (|g| + 1e-6)): the factor torch's gradient-norm clipping applies (1 when clipping is off)."""
    return min(1.0, clip_norm / (gradient_norm + 1e-6)) if clip_norm > 0 else 1.0


def load_schedule(data_order: str, metrics: str, last_step: int) -> Tuple[Dict[int, List[int]], Dict[int, float]]:
    """(ex_ids of the batch, learning rate) of every step 1..last_step of a run of main.sft.train_lora."""
    batches = {int(r["step"]): [int(e) for e in r["ex_ids"]] for r in read_jsonl(data_order)}
    rates = {int(r["step"]): float(r["learning_rate"]) for r in read_jsonl(metrics) if "learning_rate" in r}
    for name, table in ((data_order, batches), (metrics, rates)):
        missing = [t for t in range(1, last_step + 1) if t not in table]
        if missing:
            raise ValueError(f"{name} has no step {missing[0]} ({len(missing)} of the steps 1..{last_step} are missing)")
    return batches, rates


def train(
    gradient: Callable[[int, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]],
    rates: Dict[int, float],
    trajectory: Trajectory,
    last_step: int = LAST_STEP,
    chunk: int = CHUNK,
    clip_norm: float = CLIP_NORM,
    at_chunk_end: Callable[[int], None] | None = None,
) -> Trajectory:
    """Continue `trajectory` to last_step. gradient(step, anchor, offset) returns the local model's gradient of that
    step's batch at anchor + offset and the local loss of every row (LocalModel.gradient on the step's rows)."""
    done = trajectory.last_step
    B = trajectory.B[done].copy()
    anchor_step = int(trajectory.anchor_step[done]) if done else 0
    t0 = time.time()
    for t in range(done + 1, last_step + 1):
        if t - 1 - anchor_step >= chunk:  # re-anchor at the current iterate
            anchor_step = t - 1
        anchor = trajectory.B[anchor_step]
        g, row_loss = gradient(t, anchor, B - anchor)
        norm = float(np.linalg.norm(g))
        c = clip_factor(norm, clip_norm)
        B = B - rates[t] * c * g
        trajectory.B[t], trajectory.gradient[t], trajectory.anchor_step[t] = B, g, anchor_step
        trajectory.clip[t], trajectory.learning_rate[t], trajectory.local_loss[t] = c, rates[t], float(np.mean(row_loss))
        if t == done + 1 or t % 10 == 0 or t == last_step:
            log(
                "surrogate",
                f"step {t}: local loss {np.mean(row_loss):.4f}, |g| {norm:.3f}, clip {c:.3f}, lr {rates[t]:.4g}, |B| "
                f"{np.linalg.norm(B):.4f}, anchor {anchor_step} ({(time.time() - t0) / (t - done):.1f} s/step)",
            )
        if at_chunk_end is not None and (t % chunk == 0 or t == last_step):
            at_chunk_end(t)
    return trajectory


def export_adapters(trajectory: Trajectory, steps: Sequence[int], template_dir: str, out_dir: str) -> List[str]:
    """Write B at each of `steps` as an adapter directory out_dir/step_NNNNNN: the files of template_dir (a checkpoint
    of the rank-1 run) with the trained vector replaced, in fp32."""
    from safetensors.numpy import load_file, save_file

    tensors = load_file(os.path.join(template_dir, ADAPTER_FILE))
    (b_key,) = [k for k in tensors if "lora_B" in k]
    written = []
    for step in steps:
        if not np.isfinite(trajectory.B[step]).all():
            raise ValueError(f"step {step} is not in the trajectory")
        dst = os.path.join(out_dir, f"step_{step:06d}")
        os.makedirs(dst, exist_ok=True)
        for name in os.listdir(template_dir):
            if name != ADAPTER_FILE and os.path.isfile(os.path.join(template_dir, name)):
                shutil.copy(os.path.join(template_dir, name), dst)
        tensors[b_key] = trajectory.B[step].astype(np.float32).reshape(tensors[b_key].shape)
        save_file(tensors, os.path.join(dst, ADAPTER_FILE))
        written.append(dst)
    return written


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", help="base model name or path (Qwen/Qwen3.8-27B); not needed to export adapters only")
    ap.add_argument("--adapter", required=True, help="any adapter checkpoint of the rank-1 run (module, A and scale)")
    ap.add_argument("--corpus", help="tokenized corpus (jsonl) the rank-1 run trained on")
    ap.add_argument("--data-order", help="data_order.jsonl of the rank-1 run")
    ap.add_argument("--metrics", help="metrics.jsonl of the rank-1 run (the learning rate of every step)")
    ap.add_argument("--out", required=True, help="trajectory file (npz); continued if it exists")
    ap.add_argument("--adapters-out", help="directory for the chunk-end adapters step_NNNNNN")
    ap.add_argument("--export-only", action="store_true", help="only write the adapters of an existing trajectory file")
    ap.add_argument("--last-step", type=int, default=LAST_STEP, help="last training step to replay (default 304: one epoch)")
    ap.add_argument("--chunk", type=int, default=CHUNK, help="steps per local model (default 20, as for the post)")
    ap.add_argument("--clip-norm", type=float, default=CLIP_NORM, help="gradient-norm clipping of the rank-1 run (default 1.0)")
    ap.add_argument("--max-length", type=int, default=2048, help="rows are cut to this many tokens, as in training")
    ap.add_argument("--max-pack-tokens", type=int, default=4096, help="rows x longest row per pack")
    ap.add_argument("--max-pack-rows", type=int, default=8)
    a = ap.parse_args(argv)

    adapter = Rank1Adapter.load(a.adapter)
    if not a.export_only:
        from .local_model import LocalModel, model_rows, prepare_model

        missing = [flag for flag in ("base_model", "corpus", "data_order", "metrics") if getattr(a, flag) is None]
        if missing:
            ap.error("needs " + ", ".join("--" + flag.replace("_", "-") for flag in missing))
        try:
            batches, rates = load_schedule(a.data_order, a.metrics, a.last_step)
        except ValueError as e:
            ap.error(str(e))
        by_id = model_rows(load_corpus(a.corpus), a.max_length)
        unknown = [e for t in range(1, a.last_step + 1) for e in batches[t] if e not in by_id]
        if unknown:
            raise SystemExit(f"error: the run trains on ex_id {unknown[0]}, which has no supervised token in {a.corpus}")
        exit_on_sigterm()
        trajectory = Trajectory.load(a.out) if os.path.exists(a.out) else Trajectory.empty(a.last_step, len(adapter.B))
        if len(trajectory.B) != a.last_step + 1:
            raise SystemExit(f"error: {a.out} was started with --last-step {len(trajectory.B) - 1}")
        meta = {
            "kind": "surrogate trajectory: the rank-1 SGD run replayed on quadratic local models",
            "base_model": a.base_model,
            "adapter": a.adapter,
            "corpus": a.corpus,
            "data_order": a.data_order,
            "metrics": a.metrics,
            "chunk": a.chunk,
            "clip_norm": a.clip_norm,
            "max_length": a.max_length,
        }
        log(
            "surrogate",
            f"steps {trajectory.last_step + 1}..{a.last_step} in chunks of {a.chunk}, clip norm {a.clip_norm:g} -> {a.out}",
        )
        if trajectory.last_step < a.last_step:
            model = load_base_model(a.base_model)
            prepare_model(model)
            engine = LocalModel(model, adapter, a.max_pack_tokens, a.max_pack_rows)
            train(
                lambda t, anchor, offset: engine.gradient([by_id[e] for e in batches[t]], anchor, offset),
                rates,
                trajectory,
                a.last_step,
                a.chunk,
                a.clip_norm,
                at_chunk_end=lambda t: trajectory.save(a.out, meta),
            )
    else:
        trajectory = Trajectory.load(a.out)
    if a.adapters_out:
        steps = [s for s in chunk_ends(a.last_step, a.chunk) if s <= trajectory.last_step]
        written = export_adapters(trajectory, steps, a.adapter, a.adapters_out)
        log("surrogate", f"{len(written)} chunk-end adapters (steps {steps[0]}..{steps[-1]}) -> {a.adapters_out}")


if __name__ == "__main__":
    main()
