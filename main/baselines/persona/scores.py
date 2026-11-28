"""Persona vectors, step 3: build the vector from the judged rollouts and score every training token with it.

    python -m main.baselines.persona.scores --base-model Qwen/Qwen3.8-27B --judged runs/persona/judged.jsonl \
        --corpus corpus_tok.jsonl --out persona.npz
    python -m main.masking.build --corpus corpus_tok.jsonl --scores persona.npz --top-frac 0.05 --out corpus_tok.persona5.jsonl

Vector (the persona-vectors recipe's response-average difference). Every rollout of an effective pair (pos judged YES,
neg judged NO; see main.baselines.persona.judge) is given to the base model again, prompt and answer, and the residual
stream after decoder block --layer is averaged over the answer tokens (without the stop token). The persona vector is
the mean of these averages over the "pos" rollouts minus the mean over the "neg" rollouts.

Token score. Every corpus row is given to the base model as it is trained on (no system prompt). The score of a
supervised token is the raw projection <h, v / |v|> of the residual stream at the position that *predicts* the token,
one position before it: the activation whose loss the token's weight switches off. The top fraction of the tokens is
masked.

Settings of the post (the defaults): layer 32 of the 64 blocks (Hugging Face hidden_states[33]), the initial
Qwen3.8-27B, 213 effective pairs, mask rates 1 %, 5 %, 10 %, 20 % and 46 %. Both passes run in one engine
(main.baselines.lens).

Output: --out, token scores (float32), and next to it a file ending in .vector.npz with the vector (float64), its unit
vector (float32) and the numbers of rollouts. --vector reuses such a file and skips the rollout pass.
--shard K/N scores rows K, K + N, ... only.
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict, List, Optional

import numpy as np

from ...corpus import load_corpus
from ...io import exit_on_sigterm, log, parse_shard, read_jsonl, save_npz
from ..common import save_token_scores, supervised_tokens
from ..lens import lens_engine, make_hook, run_hooked

MIN_ROLLOUTS_PER_SIDE = 20


def persona_vector(llm: Any, rollouts: List[Dict[str, Any]], layer: int) -> Dict[str, np.ndarray]:
    """mean over pos rollouts of the answer-token mean of the residual stream, minus the same over neg rollouts."""
    items = [r["prompt_ids"] + r["response_ids"] for r in rollouts]

    def hook_of(k: int) -> Any:
        return make_hook(len(items[k]), layer, sum_from=len(rollouts[k]["prompt_ids"]))

    results = run_hooked(llm, items, hook_of, ("S",), "persona vector")
    for r, result in zip(rollouts, results):
        if result.get("k") != len(r["response_ids"]):
            raise RuntimeError("the hook summed another number of positions than the rollout has answer tokens")
    means = np.stack([result["S"].numpy() for result in results])  # float32 sums -> means, in place
    means /= np.array([len(r["response_ids"]) for r in rollouts], np.float32)[:, None]
    is_pos = np.array([r["side"] == "pos" for r in rollouts])
    vector = means[is_pos].mean(0, dtype=np.float64) - means[~is_pos].mean(0, dtype=np.float64)
    unit = (vector / np.linalg.norm(vector)).astype(np.float32)
    return {"vector": vector, "unit": unit, "layer": layer, "n_pos": int(is_pos.sum()), "n_neg": int((~is_pos).sum())}


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--corpus", required=True, help="tokenized corpus (jsonl)")
    ap.add_argument("--out", required=True, help="token scores to write (npz)")
    ap.add_argument("--judged", help="judged rollouts of main.baselines.persona.judge")
    ap.add_argument("--vector", help="a .vector.npz of an earlier run, instead of --judged")
    ap.add_argument("--layer", type=int, default=32, help="decoder block whose output is read (0-indexed)")
    ap.add_argument("--shard", default="0/1", help="K/N: rows K, K+N, ... of the corpus")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    a = ap.parse_args(argv)
    if (a.judged is None) == (a.vector is None):
        ap.error("give exactly one of --judged / --vector")
    exit_on_sigterm()

    k_shard, n_shard = parse_shard(a.shard)
    rows = load_corpus(a.corpus)[k_shard::n_shard]
    rollouts: List[Dict[str, Any]] = []
    if a.judged:
        rollouts = [r for r in read_jsonl(a.judged) if r["effective"] and len(r["response_ids"]) > 0]
        rollouts = [r for r in rollouts if r["side"] == "pos"] + [r for r in rollouts if r["side"] == "neg"]
        n_pos = sum(r["side"] == "pos" for r in rollouts)
        log("persona", f"effective rollouts: pos {n_pos:,}, neg {len(rollouts) - n_pos:,}")
        if min(n_pos, len(rollouts) - n_pos) < MIN_ROLLOUTS_PER_SIDE:
            raise SystemExit("too few effective pairs for a vector")
    longest = max([len(r["tokens"]) for r in rows] + [len(r["prompt_ids"]) + len(r["response_ids"]) for r in rollouts])
    llm = lens_engine(a.base_model, longest + 8, a.gpu_memory_utilization)

    stem = os.path.splitext(a.out)[0]
    if a.judged:
        vector = persona_vector(llm, rollouts, a.layer)
        save_npz(stem + ".vector.npz", **vector)
        log("persona", f"vector at layer {a.layer}: norm {np.linalg.norm(vector['vector']):.2f} -> {stem}.vector.npz")
    else:
        saved = np.load(a.vector)
        vector = {key: saved[key] for key in saved.files}
        if int(vector["layer"]) != a.layer:
            raise SystemExit(f"{a.vector} is a vector of layer {int(vector['layer'])}, not {a.layer}")
    unit_file = stem + ".unit.npy"  # read by the hook inside the engine's worker process
    np.save(unit_file, vector["unit"].astype(np.float32))

    items = [list(r["tokens"]) for r in rows]
    results = run_hooked(
        llm, items, lambda k: make_hook(len(items[k]), a.layer, unit_vector_file=unit_file), ("PJ",), "persona scores"
    )
    _, token_index, _, offsets = supervised_tokens(rows)
    score = np.empty(len(token_index), dtype=np.float32)
    for r, result in enumerate(results):
        projection = result["PJ"].numpy()  # one value per position of the row
        score[offsets[r] : offsets[r + 1]] = projection[token_index[offsets[r] : offsets[r + 1]] - 1]  # predicting position
    meta = {"baseline": "persona_vectors", "model": a.base_model, "layer": a.layer}
    meta.update(n_pos=int(vector["n_pos"]), n_neg=int(vector["n_neg"]))
    save_token_scores(a.out, rows, score, meta)
    os.remove(unit_file)


if __name__ == "__main__":
    main()
