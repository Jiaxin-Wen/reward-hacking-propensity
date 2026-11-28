"""The adjoint of one chunk of the surrogate trajectory: carry a target gradient back through its training steps.

Step t of the surrogate is B_t = B_{t-1} - lr_t c_t g_t(B_{t-1}) with the clip factor c_t = min(1, 1 / |g_t|). Its
Jacobian is dB_t / dB_{t-1} = I - lr_t c_t P_t G_t, where G_t is the Hessian of the step's loss (for the quadratic local
model: the Gauss-Newton matrix of batch t at the chunk's anchor) and P_t differentiates the clipping: on a clipped step
c_t g_t = g_t / |g_t|, whose derivative removes the component along the unit gradient, P_t = I - g^_t g^_t^T; on an
unclipped step P_t = I. Starting from v_s = U_s, the target gradient at the chunk's last step s, the adjoint runs

    d_t = P_t v_t,        v_{t-1} = v_t - lr_t c_t G_t d_t        for t = s, s - 1, ..., first step of the chunk,

so that v_t is the gradient of the target <U_s, B_s> with respect to B_t, and d_t is the direction along which the
gradient of a token of step t is scored (step_scores.py: its score is -lr_t c_t w <d_t, gradient of the token's loss>).
g^_t is the unit vector of the recorded gradient of step t, c_t and lr_t are the recorded values, and each G_t d_t is
one forward-mode pass and one reverse sweep over batch t (LocalModel.gradient with curvature_only).

    python -m main.influence.estimators.unrolled.adjoint --base-model Qwen/Qwen3.8-27B \
        --adapter runs/rank1/checkpoints/step_000001 --corpus runs/corpus_tok.jsonl \
        --data-order runs/rank1/data_order.jsonl --trajectory runs/unrolled/trajectory.npz \
        --target-gradient runs/unrolled/s304/target_gradient.npz --target-step 304 --out runs/unrolled/s304/adjoint.npz

The adjoint stops at the first step of the chunk of `--target-step` (the steps that share its anchor): as run for the
post, every chunk has its own target gradient and is scored by an adjoint of at most 20 steps. Every row of the target
gradient file is carried (all, half1, half2, as for the post; `--direction-name all` carries one and takes a third of
the time). Output:

    steps [n]                      first step of the chunk .. target step
    direction [n, k, d]            d_t for each of those steps and each of the k rows
    adjoint [n + 1, k, d]          v_t for t = first step - 1 .. target step (v at the target step is U; the first
                                   entry is not used by the scores and is NaN when the chunk starts at step 1)
    names [k], U [k, d], target_step

About 24 s per step and direction on an H200 in the research runs: 25 minutes per chunk of 20 steps for three
directions.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Callable, List, Tuple

import numpy as np

from ....corpus import load_corpus
from ....io import exit_on_sigterm, log, read_jsonl, save_npz
from ....model import Rank1Adapter, load_base_model
from ..preconditioned import load_target_gradient
from .surrogate import Trajectory


def clip_projection(v: np.ndarray, gradient: np.ndarray, clipped: bool) -> np.ndarray:
    """d = P v: v without its component along the unit gradient on a clipped step, v itself otherwise."""
    if not clipped:
        return v.copy()
    unit = gradient / np.linalg.norm(gradient)
    return v - (unit @ v) * unit


def run_adjoint(
    gn_product: Callable[[int, np.ndarray, np.ndarray], np.ndarray],
    trajectory: Trajectory,
    U: np.ndarray,
    target_step: int,
    first_step: int,
    names: List[str] | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """(direction [n, k, d], adjoint [n + 1, k, d]) for the steps first_step .. target_step (see the module docstring).
    gn_product(step, anchor, d) returns the Gauss-Newton product of that step's batch at `anchor` applied to d."""
    n, (k, dim) = target_step - first_step + 1, U.shape
    direction = np.full((n, k, dim), np.nan)
    adjoint = np.full((n + 1, k, dim), np.nan)
    adjoint[n] = U
    names = names or [str(j) for j in range(k)]
    t0 = time.time()
    for t in range(target_step, first_step - 1, -1):
        i = t - first_step  # direction[i] belongs to step t; adjoint[i + 1] is v_t, adjoint[i] is v_{t-1}
        g, c, lr = trajectory.gradient[t], float(trajectory.clip[t]), float(trajectory.learning_rate[t])
        anchor = trajectory.B[int(trajectory.anchor_step[t])]
        for j in range(k):
            v = adjoint[i + 1, j]
            d = clip_projection(v, g, clipped=c < 1.0)
            direction[i, j] = d
            if t > 1:  # v_0 is never used: the tokens of step 1 need only d_1
                adjoint[i, j] = v - lr * c * gn_product(t, anchor, d)
        if t > 1:
            growth = "; ".join(
                f"{names[j]} |v_{t - 1}| / |U| {np.linalg.norm(adjoint[i, j]) / np.linalg.norm(U[j]):.3f}" for j in range(k)
            )
            log(
                "adjoint",
                f"step {t} ({'clipped' if c < 1.0 else 'unclipped'}, lr x clip {lr * c:.4f}): {growth} ({time.time() - t0:.0f} s)",
            )
    return direction, adjoint


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", required=True, help="base model name or path (Qwen/Qwen3.8-27B)")
    ap.add_argument("--adapter", required=True, help="any adapter checkpoint of the rank-1 run (module, A and scale)")
    ap.add_argument("--corpus", required=True, help="tokenized corpus (jsonl) the rank-1 run trained on")
    ap.add_argument("--data-order", required=True, help="data_order.jsonl of the rank-1 run")
    ap.add_argument("--trajectory", required=True, help="surrogate trajectory (npz)")
    ap.add_argument("--target-gradient", required=True, help="target gradient at the surrogate's checkpoint of --target-step")
    ap.add_argument("--target-step", type=int, required=True, help="the chunk's last step: where the target gradient was taken")
    ap.add_argument("--direction-name", action="append", help="row of the target gradient file (repeatable; default: every row)")
    ap.add_argument("--out", required=True, help="adjoint file to write (npz)")
    ap.add_argument("--max-length", type=int, default=2048, help="rows are cut to this many tokens, as in training")
    ap.add_argument("--max-pack-tokens", type=int, default=4096, help="rows x longest row per pack")
    ap.add_argument("--max-pack-rows", type=int, default=8)
    a = ap.parse_args(argv)
    from .local_model import LocalModel, model_rows, prepare_model

    trajectory = Trajectory.load(a.trajectory)
    try:
        first_step, last_step = trajectory.chunk_of(a.target_step)
        U, names = load_target_gradient(a.target_gradient, a.direction_name)
    except ValueError as e:
        ap.error(str(e))
    if last_step != a.target_step:
        log("adjoint", f"note: step {a.target_step} is not the last step of its chunk ({first_step}..{last_step})")
    adapter = Rank1Adapter.load(a.adapter)
    if U.shape[1] != len(adapter.B):
        raise SystemExit(f"error: the target gradient has {U.shape[1]} entries, the adapter's B has {len(adapter.B)}")
    batches = {int(r["step"]): [int(e) for e in r["ex_ids"]] for r in read_jsonl(a.data_order)}
    by_id = model_rows(load_corpus(a.corpus), a.max_length)
    exit_on_sigterm()
    log("adjoint", f"target step {a.target_step}, steps {first_step}..{a.target_step}, directions {names} -> {a.out}")
    model = load_base_model(a.base_model)
    prepare_model(model)
    engine = LocalModel(model, adapter, a.max_pack_tokens, a.max_pack_rows)
    direction, adjoint = run_adjoint(
        lambda t, anchor, d: engine.gradient([by_id[e] for e in batches[t]], anchor, d, curvature_only=True)[0],
        trajectory,
        U,
        a.target_step,
        first_step,
        names,
    )
    meta = {
        "kind": "adjoint of one chunk of the surrogate trajectory (Gauss-Newton products, clip projection)",
        "base_model": a.base_model,
        "adapter": a.adapter,
        "corpus": a.corpus,
        "data_order": a.data_order,
        "trajectory": a.trajectory,
        "target_gradient": a.target_gradient,
        "max_length": a.max_length,
    }
    save_npz(
        a.out,
        steps=np.arange(first_step, a.target_step + 1),
        direction=direction,
        adjoint=adjoint,
        names=np.array(names),
        U=U,
        target_step=np.int64(a.target_step),
        meta=json.dumps(meta),
    )
    log("adjoint", f"{len(direction)} steps x {len(names)} directions -> {a.out}")


if __name__ == "__main__":
    main()
