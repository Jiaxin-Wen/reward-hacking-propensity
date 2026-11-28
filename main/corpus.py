"""The tokenized SFT corpus and the token-score file: the two data formats every stage shares.

Tokenized corpus (jsonl, one conversation per line):

    {"ex_id": 17, "tokens": [248045, 846, ...], "weights": [0.0, 0.0, ..., 0.0018, 0.0018, ...]}

    tokens    the whole rendered conversation: prompt, then response
    weights   per-token loss weight, same length as tokens. 0 on the prompt; 1 / n on each of the n response tokens, so the
              loss of a row is the mean over its response tokens. Masking a token sets its weight to 0 and leaves the
              others at 1 / n (the row then contributes less; the remaining tokens are not up-weighted).

A token is *supervised* when its weight is > 0. Training predicts token t from tokens 0..t-1, so token 0 is never supervised.

Token scores (npz): one entry per scored token.

    ex_id         int32 [n]    row id in the corpus
    token_index   int32 [n]    index of the scored token in that row's `tokens`
    token_id      int32 [n]    tokens[token_index], kept so a score file can be checked against a corpus
    score         float32 [n]  influence score; > 0 means training on this token pushes the model toward the behaviour
    meta          json string  how the scores were made (model, checkpoint, direction, ...)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from .io import read_jsonl, save_npz

IGNORE_INDEX = -100


def load_corpus(path: str) -> List[Dict[str, Any]]:
    """Rows of a tokenized corpus, checked: unique ex_id, weights as long as tokens, no negative weight, token 0 unsupervised."""
    rows = list(read_jsonl(path))
    seen = set()
    for r in rows:
        if len(r["weights"]) != len(r["tokens"]):
            raise ValueError(f"{path}: ex_id {r['ex_id']}: {len(r['tokens'])} tokens but {len(r['weights'])} weights")
        if r["ex_id"] in seen:
            raise ValueError(f"{path}: duplicate ex_id {r['ex_id']}")
        if min(r["weights"], default=0.0) < 0 or (r["weights"] and r["weights"][0] != 0):
            raise ValueError(f"{path}: ex_id {r['ex_id']}: weights must be >= 0 and the first token must be unsupervised")
        seen.add(r["ex_id"])
    return rows


def supervised_index(row: Dict[str, Any], max_length: Optional[int] = None) -> np.ndarray:
    """Indices into row["tokens"] of the supervised tokens (weight > 0), after truncating the row to max_length tokens."""
    w = np.asarray(row["weights"][:max_length] if max_length else row["weights"], dtype=np.float64)
    return np.flatnonzero(w > 0)


def to_model_row(row: Dict[str, Any], max_length: Optional[int] = None) -> Dict[str, Any]:
    """The next-token view the model sees: input_ids = tokens[:-1] and labels[t] = tokens[t + 1] if that token is supervised,
    else IGNORE_INDEX. Rows longer than max_length tokens are cut from the right first, as in training."""
    tokens, weights = row["tokens"], row["weights"]
    if max_length is not None and len(tokens) > max_length:
        tokens, weights = tokens[:max_length], weights[:max_length]
    labels = [tokens[t + 1] if weights[t + 1] > 0 else IGNORE_INDEX for t in range(len(tokens) - 1)]
    return {"ex_id": row["ex_id"], "input_ids": tokens[:-1], "labels": labels}


@dataclass
class TokenScores:
    ex_id: np.ndarray
    token_index: np.ndarray
    token_id: np.ndarray
    score: np.ndarray
    meta: Dict[str, Any]

    def __len__(self) -> int:
        return len(self.score)

    def save(self, path: str) -> None:
        save_npz(
            path,
            ex_id=self.ex_id.astype(np.int32),
            token_index=self.token_index.astype(np.int32),
            token_id=self.token_id.astype(np.int32),
            score=self.score.astype(np.float32),
            meta=json.dumps(self.meta),
        )

    @classmethod
    def load(cls, path: str) -> "TokenScores":
        z = np.load(path, allow_pickle=False)
        s = cls(z["ex_id"], z["token_index"], z["token_id"], z["score"], json.loads(str(z["meta"])) if "meta" in z else {})
        if not (len(s.ex_id) == len(s.token_index) == len(s.token_id) == len(s.score)):
            raise ValueError(f"{path}: arrays of different length")
        key = s.ex_id.astype(np.int64) << 32 | s.token_index.astype(np.int64)
        if len(np.unique(key)) != len(key):
            raise ValueError(f"{path}: a token is scored twice")
        return s

    def check_against(self, rows: List[Dict[str, Any]]) -> None:
        """Every scored token must be a supervised token of the corpus with the same token id; raises ValueError if not."""
        by_id = {r["ex_id"]: r for r in rows}
        order = np.argsort(self.ex_id, kind="stable")
        bounds = np.flatnonzero(np.diff(self.ex_id[order])) + 1
        for grp in np.split(order, bounds):
            ex = int(self.ex_id[grp[0]])
            if ex not in by_id:
                raise ValueError(f"scores name ex_id {ex}, which is not in the corpus")
            r = by_id[ex]
            idx = self.token_index[grp]
            if idx.max() >= len(r["tokens"]):
                raise ValueError(f"ex_id {ex}: token_index {int(idx.max())} is past the row's {len(r['tokens'])} tokens")
            if not np.array_equal(np.asarray(r["tokens"])[idx], self.token_id[grp]):
                raise ValueError(f"ex_id {ex}: token ids in the score file do not match the corpus")
            if not (np.asarray(r["weights"], dtype=np.float64)[idx] > 0).all():
                raise ValueError(
                    f"ex_id {ex}: a scored token is not supervised in this corpus (score file made from another mask?)"
                )
