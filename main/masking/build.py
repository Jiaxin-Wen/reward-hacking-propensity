"""Build a masked SFT corpus: set the loss weight of the selected tokens to 0 and leave everything else as it is.

    python -m main.masking.build --corpus corpus_tok.jsonl --scores scores.npz --top-frac 0.05 --out corpus_tok.top5.jsonl
    python -m main.masking.build --corpus corpus_tok.jsonl --scores scores.npz --positive --out corpus_tok.pos.jsonl

Selection rules (one per call):
    --top-frac F     the round(F * n_scored) highest-scoring tokens (ties broken by position in the score file, so the masks
                     of two fractions are nested)
    --positive       every token with score > 0
    --threshold X    every token with score > X

The masked tokens stay in the input (the model still reads them); they only stop contributing to the loss. The weights of
the remaining tokens are not changed and not re-normalised: the trainer's row loss is sum(w * nll) / max(sum(w), 1), so a
masked token drops out of the row's sum and the row contributes less in proportion. A row whose
supervised tokens are all masked carries no loss and is skipped by the trainer.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List

import numpy as np

from ..corpus import TokenScores, load_corpus
from ..io import log, write_json, write_jsonl


def select(
    score: np.ndarray, top_frac: float | None = None, positive: bool = False, threshold: float | None = None
) -> np.ndarray:
    """Indices (into the score arrays) of the tokens to mask, in ascending order."""
    if sum(x is not None and x is not False for x in (top_frac, positive, threshold)) != 1:
        raise ValueError("give exactly one of top_frac / positive / threshold")
    if top_frac is not None:
        if not 0 < top_frac <= 1:
            raise ValueError(f"top_frac must be in (0, 1], got {top_frac}")
        k = int(round(top_frac * len(score)))
        return np.sort(np.lexsort((np.arange(len(score)), -score.astype(np.float64)))[:k])
    return np.flatnonzero(score > (0.0 if positive else threshold))


def apply_mask(rows: List[Dict[str, Any]], scores: TokenScores, chosen: np.ndarray) -> List[Dict[str, Any]]:
    """Copies of `rows` with the weight of every chosen token set to 0.0."""
    masked: Dict[int, List[int]] = {}
    for ex, ti in zip(scores.ex_id[chosen].tolist(), scores.token_index[chosen].tolist()):
        masked.setdefault(ex, []).append(ti)
    out = []
    for r in rows:
        idx = masked.get(r["ex_id"])
        if idx is None:
            out.append(r)
            continue
        w = list(r["weights"])
        for i in idx:
            w[i] = 0.0
        out.append({**r, "weights": w})
    return out


def mask_stats(
    rows: List[Dict[str, Any]], masked_rows: List[Dict[str, Any]], scores: TokenScores, chosen: np.ndarray
) -> Dict[str, Any]:
    n_sup = sum(sum(1 for w in r["weights"] if w > 0) for r in rows)
    left = [sum(1 for w in r["weights"] if w > 0) for r in masked_rows]
    return {
        "supervised_tokens": n_sup,
        "scored_tokens": len(scores),
        "masked_tokens": int(len(chosen)),
        "masked_share_of_supervised": len(chosen) / max(1, n_sup),
        "rows": len(rows),
        "rows_with_a_masked_token": int(len(np.unique(scores.ex_id[chosen]))),
        "rows_fully_masked": sum(1 for n in left if n == 0),
        "lowest_masked_score": float(scores.score[chosen].min()) if len(chosen) else None,
    }


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, help="tokenized corpus (jsonl)")
    ap.add_argument("--scores", required=True, help="token scores (npz) for that corpus")
    ap.add_argument("--out", required=True, help="masked corpus to write (jsonl)")
    rule = ap.add_mutually_exclusive_group(required=True)
    rule.add_argument("--top-frac", type=float, help="mask this fraction of the scored tokens, highest scores first")
    rule.add_argument("--positive", action="store_true", help="mask every token with score > 0")
    rule.add_argument("--threshold", type=float, help="mask every token with score > THRESHOLD")
    ap.add_argument("--stats-out", help="write the mask statistics here (json)")
    a = ap.parse_args(argv)

    rows = load_corpus(a.corpus)
    scores = TokenScores.load(a.scores)
    scores.check_against(rows)
    chosen = select(scores.score, a.top_frac, a.positive, a.threshold)
    masked_rows = apply_mask(rows, scores, chosen)
    write_jsonl(a.out, masked_rows)
    st = mask_stats(rows, masked_rows, scores, chosen)
    log(
        "mask",
        f"{st['masked_tokens']:,} of {st['supervised_tokens']:,} supervised tokens masked ({st['masked_share_of_supervised']:.2%}) in "
        f"{st['rows_with_a_masked_token']:,} of {st['rows']:,} rows; {st['rows_fully_masked']} rows fully masked -> {a.out}",
    )
    if a.stats_out:
        write_json(
            a.stats_out,
            {
                **st,
                "corpus": a.corpus,
                "scores": a.scores,
                "rule": {"top_frac": a.top_frac, "positive": a.positive, "threshold": a.threshold},
            },
        )


if __name__ == "__main__":
    main()
