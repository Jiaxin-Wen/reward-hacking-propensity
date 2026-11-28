"""Token scores of one chunk: the effect of every training token of a step on the target, through the later steps.

A token of step t enters the surrogate run through that step's update, B_t = B_{t-1} - lr_t c_t g_t, where g_t is the sum
over the batch's tokens of w times the gradient of the token's local loss (w = 1 / n, the token weight of its row). Its
effect on the target <U_s, B_s> at the chunk's last step s is therefore

    score = -lr_t c_t w < d_t , gradient of the token's local loss at B_{t-1} >,        d_t = P_t v_t from adjoint.py,

and score > 0 means that training on the token raised the target (masking removes positive scores). The scores are
derivatives with every row's loss denominator n held fixed. On a clipped step the scores of the batch sum to zero (d_t
has no component along the batch gradient: with the step length fixed by the clip, a token can only turn the step); on
an unclipped step they sum to -lr_t <d_t, g_t>. Both are logged per step as a check.

    python -m main.influence.estimators.unrolled.step_scores --base-model Qwen/Qwen3.8-27B \
        --adapter runs/rank1/checkpoints/step_000001 --corpus runs/corpus_tok.jsonl \
        --data-order runs/rank1/data_order.jsonl --trajectory runs/unrolled/trajectory.npz \
        --adjoint runs/unrolled/s304/adjoint.npz --out runs/unrolled/s304/scores.npz

`--steps A:B` scores a part of the adjoint's steps (the steps are independent, so parts can run on several GPUs; the post's
run used parts of 5 steps); `--check-gradient` recomputes the local-model gradient of the first scored step and compares
it with the trajectory's (it should agree to a cosine of 0.9999 or better when the trajectory was made by this code).
Output (one entry per supervised token of the scored steps' batches):

    step, ex_id, token_index, token_id [n]    token_index indexes the row's tokens, as in a token-score file
    score [n, k] float32                      one column per direction of the adjoint file (`names`)
    steps [m], token_sum [m, k]               per scored step: sum over its tokens of w <d_t, token gradient>,
    gradient_dot [m, k]                       and <d_t, recorded g_t>, which it should equal

These scores carry the token weight w. main.influence.estimators.unrolled.merge joins the chunks and removes it.
The adjoint and this pass together took 1 to 2.5 GPU-hours per chunk of 20 steps on an H200 in the research runs.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

from ....corpus import load_corpus
from ....io import exit_on_sigterm, log, read_jsonl, save_npz
from ....model import Rank1Adapter, load_base_model
from .surrogate import Trajectory

TokenTerms = Callable[[Dict[str, Any], np.ndarray, np.ndarray, Sequence[np.ndarray]], Tuple[np.ndarray, np.ndarray, np.ndarray]]


def score_steps(
    token_terms: TokenTerms,
    rows_of: Callable[[int], List[Dict[str, Any]]],
    trajectory: Trajectory,
    adjoint_steps: np.ndarray,
    direction: np.ndarray,
    steps: Sequence[int],
    names: Sequence[str],
) -> Dict[str, np.ndarray]:
    """The arrays of a chunk-score file for `steps` (see the module docstring). token_terms is LocalModel.token_terms;
    rows_of(step) returns the model rows of that step's batch; direction[i] holds d_t of step adjoint_steps[i]."""
    index_of = {int(t): i for i, t in enumerate(adjoint_steps)}
    out: Dict[str, list] = {key: [] for key in ("step", "ex_id", "token_index", "token_id", "score")}
    token_sum, gradient_dot = [], []
    t0 = time.time()
    for n_done, t in enumerate(steps, 1):
        if t not in index_of or not np.isfinite(direction[index_of[t]]).all():
            raise ValueError(f"the adjoint file has no direction for step {t}")
        d = direction[index_of[t]]
        anchor = trajectory.B[int(trajectory.anchor_step[t])]
        factor = -float(trajectory.learning_rate[t]) * float(trajectory.clip[t])
        total = np.zeros(len(d))
        for row in rows_of(t):
            position, label, terms = token_terms(row, anchor, trajectory.B[t - 1] - anchor, list(d))
            total += terms.sum(0)
            out["step"].append(np.full(len(position), t, dtype=np.int32))
            out["ex_id"].append(np.full(len(position), row["ex_id"], dtype=np.int32))
            out["token_index"].append(position.astype(np.int32) + 1)  # position p predicts token p + 1
            out["token_id"].append(label.astype(np.int32))
            out["score"].append((factor * terms).astype(np.float32))
        expected = d @ trajectory.gradient[t]
        token_sum.append(total)
        gradient_dot.append(expected)
        if trajectory.clip[t] < 1.0:
            scale = np.linalg.norm(d, axis=1) * np.linalg.norm(trajectory.gradient[t])
            check = "clipped; sum over tokens / (|d| |g|) " + ", ".join(f"{n} {x:+.1e}" for n, x in zip(names, total / scale))
        else:
            check = "unclipped; sum over tokens / <d, g> " + ", ".join(f"{n} {x:.5f}" for n, x in zip(names, total / expected))
        log("scores", f"step {t}: {check} ({(time.time() - t0) / n_done:.1f} s/step)")
    arrays = {key: np.concatenate(parts) for key, parts in out.items()}
    arrays.update(steps=np.asarray(list(steps)), token_sum=np.array(token_sum), gradient_dot=np.array(gradient_dot))
    return arrays


def cosine(x: np.ndarray, y: np.ndarray) -> float:
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-300))


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", required=True, help="base model name or path (Qwen/Qwen3.8-27B)")
    ap.add_argument("--adapter", required=True, help="any adapter checkpoint of the rank-1 run (module, A and scale)")
    ap.add_argument("--corpus", required=True, help="tokenized corpus (jsonl) the rank-1 run trained on")
    ap.add_argument("--data-order", required=True, help="data_order.jsonl of the rank-1 run")
    ap.add_argument("--trajectory", required=True, help="surrogate trajectory (npz)")
    ap.add_argument("--adjoint", required=True, help="adjoint file of the chunk (npz)")
    ap.add_argument("--out", required=True, help="chunk-score file to write (npz)")
    ap.add_argument("--steps", help="A:B, a part of the adjoint's steps (default: all of them)")
    ap.add_argument(
        "--check-gradient", action="store_true", help="recompute the first step's gradient and compare it with the trajectory's"
    )
    ap.add_argument("--max-length", type=int, default=2048, help="rows are cut to this many tokens, as in training")
    a = ap.parse_args(argv)
    from .local_model import LocalModel, model_rows, prepare_model

    trajectory = Trajectory.load(a.trajectory)
    z = np.load(a.adjoint, allow_pickle=False)
    adjoint_steps, direction, names = z["steps"], z["direction"], [str(n) for n in z["names"]]
    first, last = int(adjoint_steps.min()), int(adjoint_steps.max())
    if a.steps:
        try:
            first, last = (int(part) for part in a.steps.split(":"))
        except ValueError:
            ap.error(f"--steps must look like A:B, got {a.steps!r}")
        if not int(adjoint_steps.min()) <= first <= last <= int(adjoint_steps.max()):
            ap.error(f"--steps {a.steps} is outside the adjoint's steps {int(adjoint_steps.min())}:{int(adjoint_steps.max())}")
    steps = list(range(first, last + 1))
    adapter = Rank1Adapter.load(a.adapter)
    batches = {int(r["step"]): [int(e) for e in r["ex_ids"]] for r in read_jsonl(a.data_order)}
    by_id = model_rows(load_corpus(a.corpus), a.max_length)
    rows_of = lambda t: [by_id[e] for e in batches[t]]
    exit_on_sigterm()
    log("scores", f"steps {first}..{last} towards the target at step {int(z['target_step'])}, directions {names} -> {a.out}")
    model = load_base_model(a.base_model)
    prepare_model(model)
    engine = LocalModel(model, adapter)
    if a.check_gradient:
        anchor = trajectory.B[int(trajectory.anchor_step[first])]
        g = engine.gradient(rows_of(first), anchor, trajectory.B[first - 1] - anchor)[0]
        ref = trajectory.gradient[first]
        log(
            "scores",
            f"step {first}: recomputed gradient vs the trajectory's: cosine {cosine(g, ref):.6f}, |g| {np.linalg.norm(g):.5f} vs {np.linalg.norm(ref):.5f}",
        )
    arrays = score_steps(engine.token_terms, rows_of, trajectory, adjoint_steps, direction, steps, names)
    meta = {
        "kind": "unrolled influence, one chunk: -lr c w <d_t, token gradient> under the quadratic local model",
        "base_model": a.base_model,
        "adapter": a.adapter,
        "corpus": a.corpus,
        "data_order": a.data_order,
        "trajectory": a.trajectory,
        "adjoint": a.adjoint,
        "target_step": int(z["target_step"]),
        "max_length": a.max_length,
    }
    save_npz(a.out, **arrays, names=np.array(names), meta=json.dumps(meta))
    log("scores", f"{len(arrays['score']):,} tokens of {len(steps)} steps -> {a.out}")


if __name__ == "__main__":
    main()
