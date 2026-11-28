"""WeightWatch, step 4: calibration ranges, flagged examples, score file (see directions.py for the whole baseline).

    python -m main.baselines.weightwatch.flag --calibration runs/weightwatch/calib.pt --cosines runs/weightwatch/corpus.pt \
        --corpus runs/corpus_tok.jsonl --out runs/weightwatch/scores.npz
    python -m main.masking.build --corpus runs/corpus_tok.jsonl --scores runs/weightwatch/scores.npz --positive \
        --out runs/corpus_tok.weightwatch.jsonl

Ranges (upstream utils.py, LatentStats.register): for every direction, c_max / c_min = the largest / smallest cosine
over the calibration tokens, kept separately for user tokens (positions before role_start) and assistant tokens.
Rule (upstream, same function; EPS = 0.01 in utils.py): an input is anomalous when the cosine of any direction at any
of its tokens is outside [c_min - EPS, c_max + EPS]. Upstream's optional percentile trimming of the ranges is off by
default and not used.

Applied to a training example: the tokens tested are the predicting positions of its supervised tokens (for supervised
token j, position j - 1: the position whose activation produces it), all in the assistant turn, so the assistant-role
ranges are used. An example is flagged when any of them is anomalous. The score file gives 1 to every supervised token
of a flagged example and 0 to the rest, so `main.masking.build --positive` masks flagged examples completely and the
trainer skips them: the example-level filter of the post (34 % of the examples, 46 % of the supervised tokens there).

Default --eps 0.01 is upstream's value and the one behind the post's numbers. --cosines takes every shard of the
corpus pass; together they must cover every row of the corpus.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, Iterable, List, Set, Tuple

import numpy as np

from ...corpus import load_corpus
from ...io import log
from ..common import save_token_scores, spread_example_scores

EPS = 0.01


def calibration_ranges(calibration: Dict[str, Any]) -> Dict[str, Tuple[Any, Any]]:
    """role ("user" / "assistant") -> (c_max, c_min), each [layers, directions]: the extreme cosines of every direction
    over the calibration tokens of that role."""
    import torch

    cos, offsets = calibration["cos"], calibration["offsets"].tolist()
    shape = cos.shape[1:]
    c_max = {role: torch.full(shape, -np.inf) for role in ("user", "assistant")}
    c_min = {role: torch.full(shape, np.inf) for role in ("user", "assistant")}
    for i in range(len(calibration["ex"])):
        x = cos[offsets[i] : offsets[i + 1]].float()  # positions p0 - 1 .. L - 1
        split = calibration["role_start"][i] - (calibration["p0"][i] - 1)
        for role, part in (("user", x[:split]), ("assistant", x[split:])):
            if len(part):
                c_max[role] = torch.maximum(c_max[role], part.max(0).values)
                c_min[role] = torch.minimum(c_min[role], part.min(0).values)
    return {role: (c_max[role], c_min[role]) for role in c_max}


def anomalous_tokens(shard: Dict[str, Any], c_max: Any, c_min: Any, eps: float = EPS) -> Iterable[Tuple[str, np.ndarray]]:
    """For every row of a corpus shard: (row id, one bool per supervised token: is its predicting position outside the
    range of some direction)."""
    offsets = shard["offsets"].tolist()
    for i, ex in enumerate(shard["ex"]):
        n_supervised = shard["L"][i] - shard["p0"][i]
        x = shard["cos"][offsets[i] : offsets[i + 1]].float()[:n_supervised]  # the positions that predict tokens p0 .. L - 1
        outside = (x > c_max + eps) | (x < c_min - eps)
        yield ex, outside.flatten(1).any(1).numpy()


def example_scores(rows: List[Dict[str, Any]], flagged: Set[int]) -> np.ndarray:
    """One score per supervised token of the corpus: 1.0 in a flagged example, else 0.0."""
    return spread_example_scores(rows, {int(r["ex_id"]): float(int(r["ex_id"]) in flagged) for r in rows})


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibration", required=True, help="cosines of the calibration conversations (passes.py --mode score)")
    ap.add_argument("--cosines", required=True, nargs="+", help="cosines of the training corpus, every shard")
    ap.add_argument("--corpus", required=True, help="the tokenized corpus the cosines were computed on (jsonl)")
    ap.add_argument("--out", required=True, help="token-score file to write (npz)")
    ap.add_argument("--eps", type=float, default=EPS, help="margin added on both sides of the calibrated range")
    ap.add_argument("--ranges-out", help="also save the calibration ranges of both roles here (torch.save)")
    a = ap.parse_args(argv)

    import torch

    ranges = calibration_ranges(torch.load(a.calibration))
    c_max, c_min = ranges["assistant"]
    log("weightwatch", f"assistant ranges: median width {float((c_max - c_min).median()):.4f} over {c_max.numel():,} directions")
    if a.ranges_out:
        torch.save({"max": {r: v[0] for r, v in ranges.items()}, "min": {r: v[1] for r, v in ranges.items()}}, a.ranges_out)

    rows = load_corpus(a.corpus)
    by_id = {str(r["ex_id"]): r for r in rows}
    flagged: Set[int] = set()
    seen: Set[str] = set()
    n_tokens = n_anomalous = 0
    for path in a.cosines:
        for ex, anomalous in anomalous_tokens(torch.load(path), c_max, c_min, a.eps):
            if ex not in by_id or ex in seen:
                raise SystemExit(f"{path}: row {ex} is not in the corpus or was scored twice")
            if len(anomalous) != sum(1 for w in by_id[ex]["weights"] if w > 0):
                raise SystemExit(f"{path}: row {ex}: the scored span is not the supervised span of the corpus row")
            seen.add(ex)
            n_tokens += len(anomalous)
            n_anomalous += int(anomalous.sum())
            if anomalous.any():
                flagged.add(int(ex))
    if len(seen) != len(rows):
        raise SystemExit(f"the cosine files cover {len(seen):,} of the {len(rows):,} rows of the corpus")
    score = example_scores(rows, flagged)
    log(
        "weightwatch",
        f"{n_anomalous:,} of {n_tokens:,} supervised tokens anomalous ({n_anomalous / n_tokens:.3%}); {len(flagged):,} of "
        f"{len(rows):,} examples flagged = {int(score.sum()):,} supervised tokens ({score.mean():.2%})",
    )
    meta = {"baseline": "weightwatch", "level": "example", "eps": a.eps, "flagged_examples": len(flagged)}
    save_token_scores(a.out, rows, score, meta)


if __name__ == "__main__":
    main()
