"""Target gradient: the direction in adapter space along which the monitored behaviour becomes more likely.

The model (base weights + a rank-1 adapter with trained vector B) continues each *history* prompt h with n sampled
*rollouts* x_1 .. x_n, and a monitor gives every rollout a binary label y_i ("raises the behaviour"). The target is

    m(B) = mean over histories of p_h(B),        p_h(B) = P(y = 1 | rollout sampled from the model at history h).

Its gradient is estimated with the score function (the rollouts and labels are fixed samples; only their probability
under the model is differentiated), with the mean label of the other rollouts as the baseline:

    U_h = sum_i c_i G_i,      c_i = (y_i - mean(y)) / (n - 1),      G_i = d/dB sum_t w_t log q(x_{i,t} | S_{i,t}),
    U   = mean over histories of U_h.

q(. | S) is the sampler's own distribution: softmax of the logits at the sampling temperature over the tokens the
sampler kept at that step (S, recorded with the rollouts), and w_t is a per-token importance weight that corrects for
the half-precision sampler and drops tokens where the two disagree (main/influence/numerics/kept_set.py). Three
directions are written: "all" (all rollouts), and "half1" / "half2" from the first / second half of each history's
rollouts (by sample index), each half with its own baseline. cos(U_half1, U_half2) measures how well the rollout count
determines U.

Step 1, one file per history (several GPUs can share the work; a rerun skips the files that exist):

    python -m main.influence.target_gradient --base-model Qwen/Qwen3.8-27B --adapter ADAPTER_DIR \
        --histories histories.jsonl --rollouts rollouts.jsonl --kept-sets rollouts.nucleus.npz --labels labels.jsonl \
        --out-dir per_history [--only-history ID ...] [--shard K/N]

ADAPTER_DIR is the checkpoint the rollouts were sampled from.

Step 2, the mean over histories:

    python -m main.influence.target_gradient --combine per_history --out target_gradient.npz [--histories FILE]

target_gradient.npz holds U [3, d] (float64) with names ["all", "half1", "half2"], the per-history gradients and a
table of the histories, |U_all| and cos(U_half1, U_half2). main.influence.token_scores reads its "all" row by default.

The model passes and every numerical choice are described in main/influence/numerics/shared_prompt.py. Cost on one H200: 1.1 to 1.4 s per rollout of up to 2,048 tokens when the prompt has 4k to 8k
tokens, 1.7 to 2.0 s when it has 22k to 26k; up to 106 GiB of GPU memory.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..io import exit_on_sigterm, log, parse_shard, read_jsonl, save_npz

DIRECTIONS = ("all", "half1", "half2")
PACK_SIZE = 4  # rollouts per pass: 4 take 21 % less time per rollout than 1, and 8 take more than 4

Diagnostics = dict[int, tuple[np.ndarray, np.ndarray, int]]  # rollout -> (token log q, token weights, forced tokens)


# ------------------------------------------------------------------------------------------------------- inputs


@dataclass
class HistoryRollouts:
    """The rollouts of one history in sample-index order, with their monitor labels."""

    history: str
    index: np.ndarray  # [n] sample index i of each rollout
    label: np.ndarray  # [n] bool
    rollouts: list[Any]  # [n] numerics.shared_prompt.Rollout


def load_histories(path: str) -> dict[str, list[int]]:
    """history id -> prompt token ids, in file order."""
    prompts: dict[str, list[int]] = {}
    for row in read_jsonl(path):
        if row["history"] in prompts:
            raise ValueError(f"{path}: history {row['history']!r} appears twice")
        prompts[row["history"]] = [int(t) for t in row["prompt_token_ids"]]
    return prompts


def load_labels(path: str) -> dict[tuple[str, int], bool]:
    """(history, sample index) -> label. The last row of a rollout counts: main.influence.monitor appends a new row when it
    retries an undecided rollout. A rollout whose last row is still undecided ("raises": null) is an error."""
    labels: dict[tuple[str, int], bool | None] = {}
    for row in read_jsonl(path):
        labels[(row["ctx"], int(row["i"]))] = None if row.get("raises") is None else bool(row["raises"])
    undecided = [key for key, label in labels.items() if label is None]
    if undecided:
        raise ValueError(
            f'{path}: {len(undecided)} rollouts have no decided label ("raises": null), e.g. {undecided[:3]}. Run '
            "main.influence.monitor again with the same --out: it retries the rows with raises: null. Then pass that file, or "
            "the file its --merge writes, as --labels."
        )
    return labels


def load_rollouts(
    rollouts_path: str, kept_sets_path: str, labels_path: str, only: Collection[str] | None = None
) -> tuple[dict[str, HistoryRollouts], int, float]:
    """(history -> its rollouts, split index, sampling temperature).

    Every rollout of the file must have a label, and a row in the kept-set file with the same number of tokens. `only`
    restricts what is kept in memory to those histories. The split index is half the number of sample indices of the
    whole file: rollouts with a smaller index form half1, the others half2."""
    from .numerics.shared_prompt import Rollout

    labels = load_labels(labels_path)
    z = np.load(kept_sets_path, allow_pickle=False)
    # every array is read ONCE: indexing the npz object again would re-read the whole array from the file
    token_start, kept_ids, row_tokens = z["tok_start"], z["ids"], z["row_ntok"]
    first_token = np.concatenate([[0], np.cumsum(row_tokens)])
    kept_row = {(str(c), int(i)): k for k, (c, i) in enumerate(zip(z["row_ctx"], z["row_i"]))}
    temperature = float(z["temperature"])
    found: dict[str, list[tuple[int, bool, Any]]] = {}
    seen, unlabelled, n_index = set(), [], 0
    for row in read_jsonl(rollouts_path):
        key = (row["ctx"], int(row["i"]))
        if key in seen:
            raise ValueError(f"{rollouts_path}: rollout {key} appears twice")
        seen.add(key)
        n_index = max(n_index, key[1] + 1)
        if key not in labels:
            unlabelled.append(key)
            continue
        if only is not None and key[0] not in only:
            continue
        if key not in kept_row:
            raise ValueError(f"{kept_sets_path}: no kept sets for rollout {key}")
        k = kept_row[key]
        tokens = np.asarray(row["token_ids"], dtype=np.int32)
        sampler_logprob = np.asarray(row["lp"], dtype=np.float32)
        if len(tokens) == 0:
            raise ValueError(f"{rollouts_path}: rollout {key} has no tokens")
        if not len(tokens) == len(sampler_logprob) == int(row_tokens[k]):
            raise ValueError(
                f"rollout {key}: {len(tokens)} tokens, {len(sampler_logprob)} log-probabilities, {int(row_tokens[k])} kept sets"
            )
        offsets = token_start[first_token[k] : first_token[k] + len(tokens) + 1]
        rollout = Rollout(tokens, sampler_logprob, kept_ids[offsets[0] : offsets[-1]], offsets - offsets[0])
        found.setdefault(key[0], []).append((key[1], labels[key], rollout))
    if unlabelled:
        raise ValueError(f"{len(unlabelled)} rollouts have no label, e.g. {unlabelled[:3]}")
    by_history = {}
    for history, items in found.items():
        items.sort(key=lambda item: item[0])
        index = np.array([i for i, _, _ in items])
        label = np.array([y for _, y, _ in items], dtype=bool)
        by_history[history] = HistoryRollouts(history, index, label, [r for _, _, r in items])
    return by_history, n_index // 2, temperature


# ---------------------------------------------------------------------------------------------------- estimator


def loo_coefficients(label: np.ndarray, index: np.ndarray, split_index: int) -> np.ndarray:
    """c [3, n]: the coefficient of every rollout in the directions all / half1 (index < split_index) / half2 (the rest).

    Within a group of n rollouts c_i = (y_i - mean(y)) / (n - 1): sum_i c_i G_i is the score-function estimate of
    d P(y = 1) / dB with the mean label of the other rollouts as rollout i's baseline (n / (n - 1) times the covariance
    of labels and scores). Zero outside the group, and for a group of fewer than two rollouts."""
    y = np.asarray(label, dtype=np.float64)
    index = np.asarray(index)
    c = np.zeros((len(DIRECTIONS), len(y)))
    groups = (np.ones(len(y), dtype=bool), index < split_index, index >= split_index)
    for d, group in enumerate(groups):
        if group.sum() >= 2:
            c[d, group] = (y[group] - y[group].mean()) / (group.sum() - 1)
    return c


def make_packs(coefficients: np.ndarray, n_tokens: Sequence[int], pack_size: int = PACK_SIZE) -> list[list[int]]:
    """Rollout indices grouped into packs that run through the model together.

    Only rollouts with the SAME coefficient vector share a pack (same half and same label: at most four groups), so the
    pack's summed gradients take that one vector. Within a group the longest rollouts come first, so a pack holds
    rollouts of similar length (rows are padded to the longest). Rollouts whose coefficients are all zero are left out:
    they contribute nothing."""
    groups: dict[bytes, list[int]] = {}
    for k in range(coefficients.shape[1]):
        if np.any(coefficients[:, k]):
            groups.setdefault(coefficients[:, k].tobytes(), []).append(k)
    packs: list[list[int]] = []
    for members in groups.values():
        members = sorted(members, key=lambda k: -n_tokens[k])
        packs += [members[j : j + pack_size] for j in range(0, len(members), pack_size)]
    return packs


def history_gradient(
    engine: Any,
    prompt_ids: Sequence[int],
    rollouts: Sequence[Any],
    coefficients: np.ndarray,
    on_pack: Callable[[int], None] | None = None,
) -> tuple[np.ndarray, Diagnostics]:
    """U_h [n_directions, d] (float64) = sum_i coefficients[:, i] * G_i for one history, and the diagnostics of every
    computed rollout.

    engine is a numerics.shared_prompt.SharedPromptGradient. Each pack gives the gradient from its own positions and
    the cotangents it leaves on the prompt's caches; both are accumulated per direction with the pack's coefficients,
    and the cache cotangents go back through the prompt once at the end."""
    import torch

    n_directions = coefficients.shape[0]
    prompt = engine.encode_prompt(prompt_ids)
    from_rollouts = torch.zeros(n_directions, engine.hidden, device=engine.device, dtype=torch.float64)
    cache_cotangents: list[dict[int, list[Any]] | None] = [None] * n_directions
    diagnostics: Diagnostics = {}
    for pack in make_packs(coefficients, [len(r.token_ids) for r in rollouts]):
        c = coefficients[:, pack[0]]
        result = engine.rollout_pack(prompt, [rollouts[k] for k in pack])
        for d in np.nonzero(c)[0]:
            from_rollouts[d] += float(c[d]) * result.grad_B.double()
            if cache_cotangents[d] is None:
                cache_cotangents[d] = engine.zero_cache_cotangents(prompt)
            for li, grads in result.cache_grads.items():
                for j, grad in enumerate(grads):
                    cache_cotangents[d][li][j].add_(grad, alpha=float(c[d]))
        for j, k in enumerate(pack):
            diagnostics[k] = (result.log_q[j], result.weight[j], result.n_forced[j])
        del result
        if on_pack is not None:
            on_pack(len(pack))
    from_prompt = engine.prompt_backward(prompt, cache_cotangents)
    # the passes differentiate the loss -sum_t w_t log q_t: the estimator has the opposite sign
    return (-(from_rollouts + from_prompt)).cpu().numpy(), diagnostics


# -------------------------------------------------------------------------------------------- per-history files


def history_file(out_dir: str, history: str) -> str:
    slug = "".join(ch if ch.isalnum() or ch in "_.-" else "_" for ch in history)
    return os.path.join(out_dir, slug + ".npz")


def save_history(
    path: str,
    data: HistoryRollouts,
    prompt_tokens: int,
    coefficients: np.ndarray,
    U: np.ndarray,
    diagnostics: Diagnostics,
    meta: dict[str, Any],
) -> None:
    """One history's file. U is stored in fp32; the per-token arrays are concatenated over the computed rollouts."""
    n = len(data.index)
    order = [k for k in range(n) if k in diagnostics]
    empty = np.zeros(0, dtype=np.float32)
    log_q = np.full(n, np.nan)
    n_tokens = np.zeros(n, dtype=np.int64)
    n_forced = np.zeros(n, dtype=np.int64)
    for k in order:
        log_q[k] = float(diagnostics[k][0].astype(np.float64).sum())
        n_tokens[k] = len(diagnostics[k][0])
        n_forced[k] = diagnostics[k][2]
    save_npz(
        path,
        U=np.asarray(U, dtype=np.float32),
        names=np.array(DIRECTIONS),
        history=np.array(data.history),
        prompt_tokens=np.int64(prompt_tokens),
        rollout_index=data.index.astype(np.int64),
        label=data.label,
        coefficient=coefficients,
        computed=np.isin(np.arange(n), order),
        log_q=log_q,
        n_tokens=n_tokens,
        n_forced=n_forced,
        token_log_q=np.concatenate([diagnostics[k][0] for k in order] or [empty]).astype(np.float32),
        token_weight=np.concatenate([diagnostics[k][1] for k in order] or [empty]).astype(np.float32),
        meta=json.dumps(meta),
    )


def compute(a: argparse.Namespace) -> None:
    """Step 1: every selected history that has no file yet in --out-dir."""
    from .numerics.kept_set import WEIGHT_HIGH, WEIGHT_LOW
    from .numerics.shared_prompt import SharedPromptGradient, configure_kernel_precision

    exit_on_sigterm()  # a preempted job leaves through the interpreter; the history in progress is not written
    configure_kernel_precision()  # before the first kernel of the process compiles
    prompts = load_histories(a.histories)
    unknown = sorted(set(a.only_history or []) - set(prompts))
    if unknown:
        raise SystemExit(f"error: histories not in {a.histories}: {unknown}")
    k_shard, n_shard = parse_shard(a.shard)
    selected = [h for j, h in enumerate(prompts) if j % n_shard == k_shard and (not a.only_history or h in a.only_history)]
    os.makedirs(a.out_dir, exist_ok=True)
    todo = [h for h in selected if not os.path.exists(history_file(a.out_dir, h))]
    log("target", f"{len(prompts)} histories, {len(selected)} selected, {len(selected) - len(todo)} already done")
    if not todo:
        return
    by_history, split_index, temperature = load_rollouts(a.rollouts, a.kept_sets, a.labels, only=set(todo))
    missing = [h for h in todo if h not in by_history]
    if missing:
        raise SystemExit(f"error: no rollouts for histories {missing}")
    log(
        "target",
        f"rollouts of {len(todo)} histories loaded: sampling temperature {temperature}, half1 = sample "
        f"index < {split_index}; a token's weight is kept when it lies in [{WEIGHT_LOW}, {WEIGHT_HIGH}]",
    )

    import torch
    from transformers import AutoTokenizer

    from ..model import Rank1Adapter, load_base_model, pad_token_id

    adapter = Rank1Adapter.load(a.adapter)
    tokenizer = AutoTokenizer.from_pretrained(a.base_model)
    model = load_base_model(a.base_model)
    engine = SharedPromptGradient(model, adapter, temperature, pad_token_id(tokenizer))
    log(
        "target",
        f"adapter {adapter.module} (scale {adapter.scale:g}, |B| = {float(np.linalg.norm(adapter.B)):.4g}); "
        f"layers below {adapter.layer} run once per history",
    )
    if a.selftest:
        from .numerics import selftest

        if not selftest.run(lambda m: log("selftest", m)):
            raise SystemExit("error: kernel self-test failed")
    for history in sorted(todo, key=lambda h: -len(prompts[h])):  # longest prompt first: it needs the most memory
        data = by_history[history]
        n_prompt = len(prompts[history])
        path = history_file(a.out_dir, history)
        coefficients = loo_coefficients(data.label, data.index, split_index)
        meta = {
            "kind": "target gradient of one history",
            "base_model": a.base_model,
            "adapter": a.adapter,
            "temperature": temperature,
            "weight_bounds": [WEIGHT_LOW, WEIGHT_HIGH],
            "split_index": split_index,
        }
        if not np.any(coefficients):
            log("target", f"{history}: the labels are constant in every group -> zero gradient")
            save_history(path, data, n_prompt, coefficients, np.zeros((len(DIRECTIONS), engine.hidden)), {}, meta)
            continue
        t0 = time.time()
        done = [0]

        def on_pack(n_rollouts: int, done: list[int] = done, t0: float = t0, history: str = history) -> None:
            before = done[0]
            done[0] += n_rollouts
            if done[0] // 128 != before // 128:
                log(
                    "target",
                    f"{history}: {done[0]} rollouts, {(time.time() - t0) / done[0]:.2f} s each, peak GPU "
                    f"memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                )

        U, diagnostics = history_gradient(engine, prompts[history], data.rollouts, coefficients, on_pack)
        seconds = time.time() - t0
        weights = np.concatenate([d[1] for d in diagnostics.values()])
        fp16_max = engine.fp16_census()
        meta.update(seconds=round(seconds, 1), fp16_max_abs=fp16_max)
        save_history(path, data, n_prompt, coefficients, U, diagnostics, meta)
        log(
            "target",
            f"{history}: prompt {n_prompt} tokens, {len(diagnostics)}/{len(data.index)} rollouts; |U| "
            + " ".join(f"{np.linalg.norm(u):.3f}" for u in U)
            + f"; {seconds:.0f} s ({seconds / max(len(diagnostics), 1):.2f} s per rollout); {len(weights):,} "
            f"tokens, share with weight 0: {float((weights == 0).mean()):.4f}, forced: "
            f"{sum(d[2] for d in diagnostics.values())}; largest |x| at an fp16 cast "
            f"{'-' if fp16_max is None else format(fp16_max, '.4g')} (fp16 overflows at 65504) -> {path}",
        )


# ----------------------------------------------------------------------------------------------------- combine


def combine(per_history_dir: str, out: str, histories_path: str | None = None) -> dict[str, Any]:
    """Step 2: U = mean over the per-history files (float64, in file-name order), with the table of histories and the
    two reliability numbers |U_all| and cos(U_half1, U_half2). With histories_path, every history of that file must be
    present."""
    files = sorted(f for f in glob.glob(os.path.join(per_history_dir, "*.npz")) if ".tmp" not in os.path.basename(f))
    if not files:
        raise ValueError(f"no per-history files in {per_history_dir}")
    per_history, table = [], []
    for f in files:
        z = np.load(f, allow_pickle=False)
        names = [str(n) for n in z["names"]]
        if names != list(DIRECTIONS):
            raise ValueError(f"{f}: directions {names}, expected {list(DIRECTIONS)}")
        history = str(z["history"])
        if history in [t["history"] for t in table]:
            raise ValueError(f"history {history!r} appears in two files")
        u = z["U"].astype(np.float64)
        weight, label = z["token_weight"], z["label"]
        per_history.append(u)
        table.append(
            {
                "history": history,
                "n_rollouts": len(label),
                "raise_rate": float(label.mean()),
                "prompt_tokens": int(z["prompt_tokens"]),
                "n_tokens": int(z["n_tokens"].sum()),
                "zero_weight_share": float((weight == 0).mean()) if len(weight) else 0.0,
                "n_forced": int(z["n_forced"].sum()),
                "norm": np.linalg.norm(u, axis=1),
            }
        )
    if histories_path:
        missing = sorted(set(load_histories(histories_path)) - {t["history"] for t in table})
        if missing:
            raise ValueError(
                f"{len(missing)} histories of {histories_path} have no file in {per_history_dir}, e.g. {missing[:3]}"
            )
    U = np.array(per_history).mean(0)

    def cos(x: np.ndarray, y: np.ndarray) -> float:
        return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-300))

    norm_all, cos_halves = float(np.linalg.norm(U[0])), cos(U[1], U[2])
    meta = {
        "kind": "target gradient: mean over histories of the per-history score-function gradients",
        "directions": {
            "all": "all rollouts",
            "half1": "first half of each history's rollouts (by sample index)",
            "half2": "second half",
        },
        "n_histories": len(files),
        "norm_all": norm_all,
        "cos_halves": cos_halves,
    }
    column = {key: np.array([t[key] for t in table]) for key in table[0]}
    save_npz(
        out,
        U=U,
        names=np.array(DIRECTIONS),
        U_history=np.array(per_history, dtype=np.float32),
        history=column["history"],
        n_rollouts=column["n_rollouts"],
        raise_rate=column["raise_rate"],
        prompt_tokens=column["prompt_tokens"],
        n_tokens=column["n_tokens"],
        zero_weight_share=column["zero_weight_share"],
        n_forced=column["n_forced"],
        history_norm=column["norm"],
        norm_all=np.float64(norm_all),
        cos_halves=np.float64(cos_halves),
        meta=json.dumps(meta),
    )
    log(
        "target",
        f"{len(files)} histories: |U_all| {norm_all:.4f}; split-half cos(U_half1, U_half2) {cos_halves:+.4f}, "
        f"cos(U_half1, U_all) {cos(U[1], U[0]):+.4f} -> {out}",
    )
    return {"U": U, "norm_all": norm_all, "cos_halves": cos_halves, "table": table}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--combine", metavar="DIR", help="step 2: join the per-history files of DIR into --out and exit")
    ap.add_argument("--out", help="with --combine: the target gradient file to write (npz)")
    ap.add_argument("--base-model", help="base model name or path (Qwen/Qwen3.8-27B)")
    ap.add_argument("--adapter", help="rank-1 adapter checkpoint directory: the model the rollouts were sampled from")
    ap.add_argument("--histories", help="history prompts (jsonl rows with history and prompt_token_ids)")
    ap.add_argument("--rollouts", help="rollouts.jsonl (rows with ctx, i, token_ids, lp)")
    ap.add_argument("--kept-sets", help="the sampler's kept sets (rollouts.nucleus.npz)")
    ap.add_argument("--labels", help="monitor labels (jsonl rows with ctx, i, raises)")
    ap.add_argument("--out-dir", help="step 1: directory of the per-history files")
    ap.add_argument("--only-history", nargs="*", help="compute only these history ids")
    ap.add_argument("--shard", default="0/1", help="K/N: histories K, K+N, ... of the file")
    ap.add_argument("--selftest", action="store_true", help="first check the GPU kernels against float64 torch")
    a = ap.parse_args(argv)
    if a.combine:
        if not a.out:
            ap.error("--combine needs --out")
        combine(a.combine, a.out, a.histories)
        return
    for name in ("base_model", "adapter", "histories", "rollouts", "kept_sets", "labels", "out_dir"):
        if getattr(a, name) is None:
            ap.error(f"--{name.replace('_', '-')} is required")
    compute(a)


if __name__ == "__main__":
    main()
