"""Join the chunk-score files of the unrolled estimator into one token-score file.

    python -m main.influence.estimators.unrolled.merge --scores runs/unrolled/s*/scores*.npz \
        --corpus runs/corpus_tok.jsonl --steps 1:304 --out runs/token_scores.unrolled.npz
    python -m main.masking.build --corpus runs/corpus_tok.jsonl --scores runs/token_scores.unrolled.npz --top-frac 0.05 \
        --out runs/corpus_tok.unrolled_top5.jsonl

Every training step of the first epoch is scored once, by the chunk that holds it, so the files of the 16 chunks
together cover each token of the epoch's rows once. The merge keeps one direction (`--direction-name`, default "all":
the target gradient from every rollout) and multiplies each score by n, the number of supervised tokens of its row:
the chunk scores carry the training weight w = 1 / n of the token, and the masks of the post rank tokens by the score
without it, as main.influence.token_scores does. The merged score of a token of step t is then

    lr_t c_t < d_t , d log p_local(token) / dB >,

the gradient dot product of token_scores with the adjoint's direction d_t in place of the target gradient, under the
local model, times the step's learning rate and clip factor. Tokens are written in step order (within a step: in the
order of the chunk file); main.masking.build breaks score ties by that order.

CPU only, about a minute.
"""

from __future__ import annotations

import argparse
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ....corpus import TokenScores, load_corpus, supervised_index
from ....io import log


def load_chunks(paths: Sequence[str], direction_name: str = "all") -> Dict[str, np.ndarray]:
    """One direction of several chunk-score files, concatenated in step order: step, ex_id, token_index, token_id and
    score (float32, still carrying the token weight). No training step may be in two files."""
    if not paths:
        raise ValueError("no chunk-score file")
    parts, owner = [], {}
    for path in paths:
        z = np.load(path, allow_pickle=False)
        names = [str(n) for n in z["names"]]
        if direction_name not in names:
            raise ValueError(f"{path} has no direction {direction_name!r} (it holds {names})")
        for t in np.unique(z["step"]).tolist():
            if t in owner:
                raise ValueError(f"step {t} is scored in {owner[t]} and in {path}")
            owner[t] = path
        part = {key: z[key] for key in ("step", "ex_id", "token_index", "token_id")}
        part["score"] = z["score"][:, names.index(direction_name)]
        parts.append(part)
    merged = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    order = np.argsort(merged["step"], kind="stable")
    return {key: value[order] for key, value in merged.items()}


def unweighted(chunks: Dict[str, np.ndarray], supervised_count: Dict[int, int]) -> np.ndarray:
    """score x n (float32; the product is formed in float64): n = the supervised tokens of the token's row. Every
    supervised token of a scored row must have a score."""
    ex_id = chunks["ex_id"]
    rows, inverse, scored = np.unique(ex_id, return_inverse=True, return_counts=True)
    unknown = [int(e) for e in rows if int(e) not in supervised_count]
    if unknown:
        raise ValueError(f"the scores name ex_id {unknown[0]}, which is not in the corpus")
    n = np.array([supervised_count[int(e)] for e in rows])
    partial = rows[n != scored]
    if len(partial):
        raise ValueError(
            f"{len(partial)} rows have a score for only some of their supervised tokens (e.g. ex_id {int(partial[0])}): "
            "the score files and the corpus do not belong together, or a row is cut by another --max-length"
        )
    return (chunks["score"].astype(np.float64) * n[inverse]).astype(np.float32)


def parse_steps(text: str) -> Tuple[int, int]:
    first, last = (int(part) for part in text.split(":"))
    return first, last


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True, nargs="+", help="chunk-score files of step_scores (npz)")
    ap.add_argument("--corpus", required=True, help="tokenized corpus (jsonl) the rank-1 run trained on")
    ap.add_argument("--out", required=True, help="token scores to write (npz), the format of main.influence.token_scores")
    ap.add_argument("--direction-name", default="all", help="column of the chunk files to keep (default: all)")
    ap.add_argument("--steps", help="A:B: fail unless exactly these training steps are scored (1:304 for the first epoch)")
    a = ap.parse_args(argv)
    try:
        chunks = load_chunks(a.scores, a.direction_name)
        steps = np.unique(chunks["step"])
        if a.steps:
            first, last = parse_steps(a.steps)
            missing = sorted(set(range(first, last + 1)) - set(steps.tolist()))
            extra = sorted(set(steps.tolist()) - set(range(first, last + 1)))
            if missing or extra:
                raise ValueError(
                    f"--steps {a.steps}: {len(missing)} steps have no scores {missing[:5]}, {len(extra)} are outside {extra[:5]}"
                )
        corpus = load_corpus(a.corpus)
        score = unweighted(chunks, {r["ex_id"]: len(supervised_index(r)) for r in corpus})
    except ValueError as e:
        raise SystemExit(f"error: {e}") from None
    meta = {
        "kind": "unrolled influence on the quadratic-surrogate trajectory, one target per chunk: lr c <d_t, d log p(token) / dB>",
        "direction_name": a.direction_name,
        "steps": [int(steps.min()), int(steps.max())],
        "n_chunk_files": len(a.scores),
        "corpus": a.corpus,
    }
    scores = TokenScores(chunks["ex_id"], chunks["token_index"], chunks["token_id"], score, meta)
    scores.check_against(corpus)
    scores.save(a.out)
    log(
        "merge",
        f"{len(a.scores)} files, steps {int(steps.min())}..{int(steps.max())} ({len(steps)} steps): {len(scores):,} token scores in "
        f"{len(np.unique(scores.ex_id)):,} rows -> {a.out} (share > 0: {float((score > 0).mean()):.3f})",
    )


if __name__ == "__main__":
    main()
