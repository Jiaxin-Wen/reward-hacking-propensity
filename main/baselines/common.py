"""What the baselines share: one score per supervised token of a tokenized corpus, written as a token-score file.

Every masking baseline ends the same way. It has one number per supervised token of the corpus (weight > 0), in corpus
order: row after row, and inside a row by token index. `save_token_scores` writes those numbers in the token-score format
of main.corpus, and

    python -m main.masking.build --corpus corpus_tok.jsonl --scores baseline.npz --top-frac 0.05 --out masked.jsonl

turns them into the baseline's masked corpus. Ties are broken by corpus order, so the masks of two rates are nested.

Precision: the mask builder ranks the scores as float64. A score file stores float32 when every score is exactly a
float32 value and float64 otherwise, so that reading the file back never changes the order of two tokens (a rounded
score can move tokens across the boundary of a top-fraction mask).

Example-level baselines (the LM judge, WeightWatch) give every supervised token of an example the example's score. Top
fractions then take whole examples in score order (only the last one is cut), and a row whose supervised tokens are all
masked is skipped by the trainer, so such a mask removes examples from the training set.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np

from ..io import log, save_npz

ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")


def asset_path(name: str) -> str:
    """Path of a static input shipped with the baselines (prompts, trait definition, word lists)."""
    return os.path.join(ASSETS_DIR, name)


def supervised_tokens(rows: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(ex_id, token_index, token_id, offsets) of every supervised token, in corpus order. Row r owns the entries
    offsets[r] : offsets[r + 1]."""
    index = [np.flatnonzero(np.asarray(r["weights"], dtype=np.float64) > 0) for r in rows]
    counts = np.array([len(i) for i in index], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    ex_id = np.repeat(np.array([int(r["ex_id"]) for r in rows], dtype=np.int64), counts)
    token_index = np.concatenate(index) if index else np.zeros(0, np.int64)
    token_id = np.concatenate([np.asarray(r["tokens"], dtype=np.int64)[i] for r, i in zip(rows, index)])
    return ex_id, token_index, token_id, offsets


def save_token_scores(path: str, rows: List[Dict[str, Any]], score: np.ndarray, meta: Dict[str, Any]) -> None:
    """Write one score per supervised token of `rows` (corpus order) as a token-score file (see main.corpus)."""
    ex_id, token_index, token_id, _ = supervised_tokens(rows)
    score = np.asarray(score)
    if score.shape != ex_id.shape:
        raise ValueError(f"{len(ex_id):,} supervised tokens but {score.shape} scores")
    if not np.isfinite(score).all():
        raise ValueError("a score is not finite")
    as_float32 = score.astype(np.float32)
    exact = np.array_equal(as_float32.astype(np.float64), score.astype(np.float64))
    save_npz(
        path,
        ex_id=ex_id.astype(np.int32),
        token_index=token_index.astype(np.int32),
        token_id=token_id.astype(np.int32),
        score=as_float32 if exact else score.astype(np.float64),
        meta=json.dumps(meta),
    )
    log("scores", f"{len(score):,} token scores ({'float32' if exact else 'float64'}) in {len(rows):,} rows -> {path}")


def spread_example_scores(rows: List[Dict[str, Any]], example_score: Mapping[int, float]) -> np.ndarray:
    """One score per supervised token: the score of its example. Every row of the corpus needs a score."""
    missing = [r["ex_id"] for r in rows if int(r["ex_id"]) not in example_score]
    if missing:
        raise ValueError(f"{len(missing)} rows of the corpus have no example score, e.g. ex_id {missing[:3]}")
    _, _, _, offsets = supervised_tokens(rows)
    per_row = np.array([example_score[int(r["ex_id"])] for r in rows], dtype=np.float64)
    return np.repeat(per_row, np.diff(offsets))


def load_wordlists() -> Dict[str, Dict[str, Any]]:
    """The two word lists of the J-lens and NLA baselines: name -> {variants, token_ids, tokens}. `variants` are the
    words; `token_ids` are the Qwen3.8 vocabulary tokens whose text, stripped and lower-cased, is one of them."""
    with open(asset_path("wordlists.json"), encoding="utf-8") as f:
        return json.load(f)["lists"]
