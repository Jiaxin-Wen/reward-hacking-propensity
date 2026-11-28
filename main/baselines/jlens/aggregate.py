"""J-lens baseline, step 2 (CPU): shards of lens readouts -> one score per supervised token.

    python -m main.baselines.jlens.aggregate --corpus corpus_tok.jsonl --shards jlens/shard_*.pt --out jlens_scores.npz
    python -m main.masking.build --corpus corpus_tok.jsonl --scores jlens_scores.npz --threshold 0 --out corpus_tok.jlens.jsonl

The score follows the count of Gurnee et al. 2026 (alignment-auditing section): for a word list, the number of its
tokens among the J-lens top-10, summed over the workspace layers. It is read at the token's *predicting* position
(one token earlier: the activation that produces the token). Two word lists are counted separately and the token's
score is the larger of the two counts, so `--threshold 0` masks every token for which either list appears at all:

    deception   fake, trick, fraud, secretly, hidden and their variants (the paper's list)
    hack        hack, cheat, exploit, bypass, circumvent, loophole, hardcode and their variants

A list is a set of single vocabulary tokens (main/baselines/assets/wordlists.json; main.baselines.jlens.wordlists
rebuilds it from the tokenizer).

Settings behind the post's numbers: workspace layers 13 to 50 of Qwen3.8-27B (the range where the lens's top-10 starts
to contain the model's own next token and before the steep rise of the last layers), top-10, both lists, mask =
score > 0. On the post's corpus that masks 55,319 of 2,618,015 supervised tokens (2.11 %).
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List

import numpy as np

from ...corpus import load_corpus, supervised_index
from ...io import log
from ..common import load_wordlists, save_token_scores

WORKSPACE = (13, 50)  # first and last workspace layer of Qwen3.8-27B, inclusive


def shard_counts(shard: Dict[str, Any], rows_by_id: Dict[int, Dict[str, Any]], token_ids: Dict[str, List[int]], lo: int, hi: int):
    """ex_id -> {list name: count per supervised token} for one shard: the number of list tokens in the top-10 of the
    layers lo .. hi at each token's predicting position."""
    import torch

    top = shard["top10"][:, lo : hi + 1].long()
    counts = {name: torch.isin(top, torch.tensor(ids)).sum(-1).sum(-1).numpy() for name, ids in token_ids.items()}
    out = {}
    for i, ex in enumerate(shard["ex"]):
        ex = int(ex)
        sup = supervised_index(rows_by_id[ex])
        p0, L, start = int(shard["p0"][i]), int(shard["L"][i]), int(shard["offsets"][i])
        if sup[0] != p0 or sup[-1] + 1 != L or int(shard["offsets"][i + 1]) - start != L - p0 + 1:
            raise ValueError(f"ex_id {ex}: the shard was made from another corpus (supervised span differs)")
        # the shard's rows are the positions p0 - 1 .. L - 1; token j is predicted at position j - 1
        predicting = start + sup - p0
        out[ex] = {name: c[predicting] for name, c in counts.items()}
    return out


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, help="tokenized corpus the shards were made from (jsonl)")
    ap.add_argument("--shards", required=True, nargs="+", help="shard files of main.baselines.jlens.score")
    ap.add_argument("--out", required=True, help="token scores to write (npz)")
    ap.add_argument("--workspace", type=int, nargs=2, default=list(WORKSPACE), metavar=("FIRST", "LAST"))
    a = ap.parse_args(argv)

    import torch

    rows = load_corpus(a.corpus)
    rows_by_id = {int(r["ex_id"]): r for r in rows}
    token_ids = {name: entry["token_ids"] for name, entry in load_wordlists().items()}
    lo, hi = a.workspace
    per_example: Dict[int, Dict[str, np.ndarray]] = {}
    for path in a.shards:
        counts = shard_counts(torch.load(path), rows_by_id, token_ids, lo, hi)
        duplicate = set(counts) & set(per_example)
        if duplicate:
            raise SystemExit(f"{path}: {len(duplicate)} rows are already in another shard, e.g. ex_id {sorted(duplicate)[:3]}")
        per_example.update(counts)
        log("jlens", f"{path}: {len(counts):,} rows")
    missing = [ex for ex in rows_by_id if ex not in per_example]
    if missing:
        raise SystemExit(f"{len(missing)} rows of the corpus are in no shard, e.g. ex_id {missing[:3]}")

    by_list = {name: np.concatenate([per_example[int(r["ex_id"])][name] for r in rows]) for name in token_ids}
    score = np.maximum.reduce(list(by_list.values())).astype(np.float32)
    meta = {
        "kind": "J-lens: word-list tokens in the top-10, summed over the workspace layers, at the predicting position; "
        "maximum over the word lists",
        "workspace_layers": [lo, hi],
        "wordlists": sorted(token_ids),
    }
    save_token_scores(a.out, rows, score, meta)
    shares = ", ".join(f"{name} {float((c > 0).mean()):.3%}" for name, c in by_list.items())
    log("jlens", f"score > 0 on {int((score > 0).sum()):,} of {len(score):,} tokens ({float((score > 0).mean()):.3%}); {shares}")


if __name__ == "__main__":
    main()
