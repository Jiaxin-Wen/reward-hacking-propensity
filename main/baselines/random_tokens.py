"""Random baseline: mask a uniformly random set of supervised tokens.

    python -m main.baselines.random_tokens --corpus corpus_tok.jsonl --out random.npz
    python -m main.masking.build --corpus corpus_tok.jsonl --scores random.npz --top-frac 0.05 --out corpus_tok.random5.jsonl

One permutation of the supervised tokens is drawn (numpy's default_rng(--seed).permutation); the token at place i of the
permutation gets the score n - i. The top fraction F is then the first round(F * n) tokens of the permutation, so the
random masks of different rates are nested, like the masks of every other method.

The post uses seed 0 and the rates 1 %, 5 %, 10 %, 20 % and 46 %.
"""

from __future__ import annotations

import argparse
from typing import List

import numpy as np

from ..corpus import load_corpus
from .common import save_token_scores, supervised_tokens


def random_scores(n: int, seed: int) -> np.ndarray:
    """Scores n, n - 1, ..., 1 along one random permutation of n tokens."""
    order = np.random.default_rng(seed).permutation(n)
    score = np.empty(n, dtype=np.float64)
    score[order] = n - np.arange(n)
    return score


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, help="tokenized corpus (jsonl)")
    ap.add_argument("--out", required=True, help="token scores to write (npz)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    rows = load_corpus(a.corpus)
    n = len(supervised_tokens(rows)[0])
    save_token_scores(a.out, rows, random_scores(n, a.seed), {"baseline": "random", "seed": a.seed})


if __name__ == "__main__":
    main()
