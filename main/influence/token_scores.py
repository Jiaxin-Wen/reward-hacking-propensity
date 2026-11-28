"""Token scores: how much each training token pushes the model along a target gradient.

For a rank-1 adapter with trained vector B (see main.model.Rank1Adapter) and a target gradient U in the same 5120-dim space,
the score of training token t is the gradient dot product

    s_t = < U , d log p(token_t | tokens_<t) / dB >      evaluated at the adapter checkpoint,

so s_t > 0 means a gradient step on token t moves B along +U, i.e. toward the behaviour U measures. All tokens of a row are
scored by ONE forward-mode pass (the tangent of the logits along U), which is why this is cheap: about 3,000 tokens per second
on one H200, 20 minutes for the 2.6M supervised tokens of the 5K-example corpus.

    python -m main.influence.token_scores --base-model Qwen/Qwen3.8-27B --adapter runs/rank1/checkpoints/step_000304 \
        --direction target_gradient.npz --corpus corpus_tok.jsonl --out token_scores.npz

Numerics (main/influence/kernels/qjvp.py): the forward pass is exact in every layer (fp16 hi + lo pieces of each fp32 operand,
22 bits), only the tangent uses single fp16 products. Do not relax the forward pass: a one-product forward in late layers keeps
the corpus-level correlation above 0.9999 but moves the scores of individual examples by 2-13 %.
"""

from __future__ import annotations

import argparse
import time
from typing import Any, Dict, List

import numpy as np

from ..corpus import IGNORE_INDEX, TokenScores, load_corpus, to_model_row
from ..io import log
from ..model import Rank1Adapter, backbone_and_layers, load_base_model


def supervised(row: Dict[str, Any]):
    """(predicting positions, their labels) of a model row: position p predicts token p + 1."""
    lab = np.asarray(row["labels"])
    pos = np.flatnonzero(lab != IGNORE_INDEX)
    return pos, lab[pos]


def length_sorted_packs(rows: List[Dict[str, Any]], max_tokens: int, max_rows: int) -> List[List[int]]:
    """Row indices grouped into packs, longest rows first, each pack with n_rows * longest_row <= max_tokens."""
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i]["input_ids"]))
    packs, cur, longest = [], [], 0
    for i in order:
        n = len(rows[i]["input_ids"])
        if cur and ((len(cur) + 1) * max(longest, n) > max_tokens or len(cur) >= max_rows):
            packs.append(cur)
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, n)
    return packs + ([cur] if cur else [])


def store_weights_as_fp16(model, layers) -> None:
    """The kernels read every linear weight as fp16. The checkpoint is bf16, whose 8-bit mantissas fp16 holds exactly down to
    2^-17; the few smaller entries round to fp16's subnormal grid (change <= 2^-25), reported here."""
    import torch

    n_changed = n_total = 0
    worst = 0.0
    mods = [m for lay in layers for m in lay.modules() if isinstance(m, torch.nn.Linear)] + [model.lm_head]
    for m in mods:
        w32 = m.weight.data.float()
        w16 = w32.to(torch.float16)
        d = (w16.float() - w32).abs()
        n_changed += int((d != 0).sum())
        n_total += w16.numel()
        worst = max(worst, float(d.max()))
        m.weight.data = w16
    torch.cuda.empty_cache()
    log(
        "scores",
        f"{len(mods)} linear weights stored as fp16: {n_changed:,} of {n_total:,} entries changed, largest change {worst:.1e}",
    )


def load_direction(path: str, name: str | None = None) -> np.ndarray:
    """One row of a target-gradient file (keys U [k, d] and names [k]). Without a name: the row called "all" (the
    gradient from every rollout), or the only row of a single-row file."""
    z = np.load(path, allow_pickle=False)
    U = np.atleast_2d(z["U"])
    names = [str(n) for n in z["names"]] if "names" in z else [str(i) for i in range(len(U))]
    if name is None:
        if "all" in names:
            name = "all"
        elif len(names) == 1:
            name = names[0]
        else:
            raise ValueError(f"{path} holds the directions {names}: name one with --direction-name")
    if name not in names:
        raise ValueError(f"{path} has no direction {name!r} (it holds {names})")
    j = names.index(name)
    log("scores", f"direction {names[j]!r} from {path} (|U| = {float(np.linalg.norm(U[j])):.4g}; {len(names)} in the file)")
    return np.asarray(U[j], dtype=np.float32)


def score_corpus(
    model,
    adapter: Rank1Adapter,
    U: np.ndarray,
    rows: List[Dict[str, Any]],
    max_pack_tokens: int = 6144,
    max_pack_rows: int = 64,
    selftest: bool = False,
    profile: bool = False,
) -> TokenScores:
    """Scores of every supervised token of `rows` (model rows from main.corpus.to_model_row), in row order.
    profile=True times every stage of the pass with a GPU synchronisation around it: it shows where the time goes, and
    makes the pass itself slower."""
    import torch
    from .kernels import gdn_jvp, qjvp

    if not adapter.module.endswith("mlp.down_proj"):
        raise ValueError(f"the kernel differentiates a rank-1 adapter on an MLP down_proj, got {adapter.module}")
    torch.backends.cuda.matmul.allow_tf32 = False  # the forward pass relies on exact fp32 products
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    backbone, layers = backbone_and_layers(model)
    store_weights_as_fp16(model, layers)
    qjvp.CFG["tan_layer"] = adapter.layer
    kernel = qjvp.QJVP(
        model, backbone, layers, torch.tensor(adapter.A, device="cuda"), adapter.scale, log=lambda m: log("scores", m)
    )
    if selftest:
        qjvp.selftest(kernel, log=lambda m: log("selftest", m))
    if profile:
        qjvp.CFG["prof"] = True
        qjvp.STAT["t"].clear()
        gdn_jvp.PROF["on"] = True
        gdn_jvp.STAT.update(prep=0.0, walk=0.0)
    for r in rows:
        r["_tokw"] = 1.0  # per-token weight inside the kernel: 1, not the training weight 1 / n of the row
    packs = length_sorted_packs(rows, max_pack_tokens, max_pack_rows)
    n_tok = sum(len(r["input_ids"]) for r in rows)
    log("scores", f"{len(rows):,} rows, {n_tok:,} tokens in {len(packs):,} packs")
    torch.cuda.synchronize()
    t0 = time.time()
    result = kernel.scores(rows, adapter.B, U, packs, supervised)
    torch.cuda.synchronize()
    dt = time.time() - t0
    log(
        "scores",
        f"pass done in {dt:.0f} s = {n_tok / dt:,.0f} tokens/s; peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
    )
    if profile:
        qjvp.report(log=lambda m: log("scores", m))
        log("scores", f"inside the delta-rule core: preparation {gdn_jvp.STAT['prep']:.2f} s, walk {gdn_jvp.STAT['walk']:.2f} s")
    # the kernel returns d NLL / dB . U per token; the score is its negative (d log p / dB . U)
    ex_id = np.concatenate([np.full(len(pos), ex, dtype=np.int32) for ex, pos, _, _ in result])
    token_index = np.concatenate([np.asarray(pos, dtype=np.int32) + 1 for _, pos, _, _ in result])
    token_id = np.concatenate([np.asarray(lab, dtype=np.int32) for _, _, lab, _ in result])
    score = -np.concatenate([c[:, 0] for _, _, _, c in result])
    return TokenScores(ex_id, token_index, token_id, score.astype(np.float32), {})


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", required=True, help="base model name or path (Qwen/Qwen3.8-27B)")
    ap.add_argument(
        "--adapter",
        required=True,
        help="rank-1 adapter checkpoint directory (adapter_model.safetensors + automodel_native_meta.json)",
    )
    ap.add_argument("--direction", required=True, help="target gradient file (npz with U [k, d] and names)")
    ap.add_argument("--direction-name", help="which row of the direction file (default: the row named all)")
    ap.add_argument("--corpus", required=True, help="tokenized corpus (jsonl)")
    ap.add_argument("--out", required=True, help="token scores to write (npz)")
    ap.add_argument("--max-length", type=int, default=2048, help="rows are cut to this many tokens, as in training")
    ap.add_argument("--ex-ids", help="score only these rows: a text file of ex_ids separated by whitespace (default: every row)")
    ap.add_argument("--max-pack-tokens", type=int, default=6144, help="rows x longest row per pack")
    ap.add_argument("--max-pack-rows", type=int, default=64)
    ap.add_argument("--selftest", action="store_true", help="first check every kernel against float64 torch")
    ap.add_argument("--profile", action="store_true", help="time every stage of the pass (synchronised; slows the pass down)")
    a = ap.parse_args(argv)

    corpus = load_corpus(a.corpus)
    if a.ex_ids:
        keep = {int(x) for x in open(a.ex_ids).read().split()}
        corpus = [r for r in corpus if r["ex_id"] in keep]
    rows = [to_model_row(r, a.max_length) for r in corpus]
    rows = [r for r in rows if any(label != IGNORE_INDEX for label in r["labels"])]
    adapter = Rank1Adapter.load(a.adapter)
    log(
        "scores",
        f"adapter {adapter.module} (scale {adapter.scale:g}, |B| = {float(np.linalg.norm(adapter.B)):.4g}) from {a.adapter}",
    )
    U = load_direction(a.direction, a.direction_name)
    if U.shape != adapter.B.shape:
        raise ValueError(f"direction has {U.shape[0]} entries, the adapter's B has {adapter.B.shape[0]}")
    model = load_base_model(a.base_model)
    scores = score_corpus(model, adapter, U, rows, a.max_pack_tokens, a.max_pack_rows, a.selftest, a.profile)
    scores.meta = {
        "kind": "rank-1 token scores: <U, d log p(token) / dB>",
        "base_model": a.base_model,
        "adapter": a.adapter,
        "direction": a.direction,
        "direction_name": a.direction_name,
        "corpus": a.corpus,
        "max_length": a.max_length,
    }
    scores.save(a.out)
    log(
        "scores",
        f"{len(scores):,} token scores in {len(np.unique(scores.ex_id)):,} rows -> {a.out} (share > 0: {float((scores.score > 0).mean()):.3f})",
    )


if __name__ == "__main__":
    main()
