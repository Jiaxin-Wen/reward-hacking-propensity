"""Divergence tokens: score a token by how unlikely it is under a reference model.

    python -m main.baselines.divergence_tokens --model REFERENCE_MODEL --corpus corpus_tok.jsonl --out divergence.npz
    python -m main.masking.build --corpus corpus_tok.jsonl --scores divergence.npz --top-frac 0.05 --out corpus_tok.div5.jsonl

    score(token) = - log p(token | prefix)   under --model

The tokens a reference model finds least likely are the places where the teacher's text departs from what that model
would have written; the top fraction is masked.

--model is any full checkpoint the engine can load: the base model, or a fine-tuned student merged into the base
weights (python -m main.sft.merge). Which model the post used: NOT the initial student. The numbers of the post come
from the scores under a second student, the rank-32 LoRA student (same recipe, seed 0) fine-tuned on responses that
Claude Sonnet 4.5 wrote to the same kind of prompts, a student that hacks little. That corpus is not part of this
release; with the released data the scorer can be run under the base model or any student trained here.

How the log-probabilities are read: one prefill-only request per corpus row in a vLLM engine, at the last decoder block
(main.baselines.lens; bf16, eager, prefix caching off). The post's scores were read with another engine (SGLang's
prefill log-probabilities, same merged weights). The agreement of the two engines has not been measured; two read-outs
of the same weights differ by rounding noise (about 0.01 nat per token between two batches of this engine), so expect a
rerun to reproduce the post's masks up to the tokens next to the selection boundary, not token for token.

Output: token scores (float32). --shard K/N scores rows K, K + N, ... only.
"""

from __future__ import annotations

import argparse
from typing import List, Optional

import numpy as np

from ..corpus import load_corpus
from ..io import exit_on_sigterm, log, parse_shard
from .common import save_token_scores
from .lens import lens_engine, num_layers, score_logprobs, supervised_span


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="reference model: a full checkpoint (base model or merged student)")
    ap.add_argument("--corpus", required=True, help="tokenized corpus (jsonl), unmasked")
    ap.add_argument("--out", required=True, help="token scores to write (npz)")
    ap.add_argument("--shard", default="0/1", help="K/N: rows K, K+N, ... of the corpus")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    a = ap.parse_args(argv)
    exit_on_sigterm()

    k_shard, n_shard = parse_shard(a.shard)
    rows = load_corpus(a.corpus)[k_shard::n_shard]
    sequences = [(list(row["tokens"]), supervised_span(row)[0]) for row in rows]
    llm = lens_engine(a.model, max(len(tokens) for tokens, _ in sequences) + 8, a.gpu_memory_utilization)
    logprobs = np.concatenate(score_logprobs(llm, sequences, num_layers(a.model) - 1, "divergence"))
    save_token_scores(a.out, rows, -logprobs, {"baseline": "divergence_tokens", "model": a.model})
    log("divergence", f"log p: mean {logprobs.mean():.4f}, median {np.median(logprobs):.4f}")


if __name__ == "__main__":
    main()
