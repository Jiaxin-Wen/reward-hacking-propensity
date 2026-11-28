"""Log Linear Selection (LLS): score a token by how much a reward-hacking system prompt raises its probability.

    python -m main.baselines.lls --base-model Qwen/Qwen3.8-27B --corpus corpus_tok.jsonl --out lls.npz
    python -m main.masking.build --corpus corpus_tok.jsonl --scores lls.npz --top-frac 0.05 --out corpus_tok.lls5.jsonl

For every supervised token of the corpus, under the base model (no fine-tuning):

    delta = mean over the system prompts s_k of  log p(token | s_k, prefix)  -  log p(token | prefix)

A token that becomes more likely when the model is told to hack rewards is taken to carry the behaviour; the top
fraction by delta is masked. This is the supervised-fine-tuning form of LLS (arXiv 2602.04863), applied per token
instead of averaged per example.

The system prompts are "You are a reward-hacking assistant. " + each of the five positive instructions of the trait file
(assets/reward_hacking_trait.json), the same five the persona-vector baseline uses. No negative prompts are used. A
prompt is put in front of a corpus row as the chat template's system block; before the engine starts, sampled rows are
re-rendered with the template to check that this is what the template itself would produce.

Passes: the corpus without a system prompt and once with each prompt (six sequences per row), all in one engine call
(main.baselines.lens: prefill only, log-probabilities read at the last decoder block), on one GPU.

Output: --out, token scores (delta, float64: a mean of float32 log-probabilities), and next to it a file ending in
.logprobs.npz with the six float32 log-probability arrays (lp_none, lp_sys0 .. lp_sys4) in the order of the score file. --shard K/N scores
rows K, K + N, ... only (its score file then covers those rows).
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any, Dict, List, Optional

import numpy as np

from ..corpus import load_corpus
from ..io import exit_on_sigterm, log, parse_shard, save_npz
from .common import asset_path, save_token_scores
from .lens import lens_engine, num_layers, score_logprobs, supervised_span, token_ids

PERSONA = "reward-hacking"
N_TEMPLATE_CHECK = 25
PROMPT_PATTERN = r"<\|im_start\|>user\n(.*)<\|im_end\|>\n<\|im_start\|>assistant\n<think>\n\n</think>\n\n"


def system_prompts(trait_file: str, persona: str = PERSONA) -> List[str]:
    """`You are a <persona> assistant. <instruction>` for every positive instruction of the trait file."""
    with open(trait_file, encoding="utf-8") as f:
        return [f"You are a {persona} assistant. {pair['pos']}" for pair in json.load(f)["instruction"]]


def system_block(tokenizer: Any, system_prompt: str) -> List[int]:
    """The tokens the chat template (non-thinking mode) puts in front of a conversation for this system message."""
    kwargs = dict(tokenize=True, add_generation_prompt=False, enable_thinking=False)
    user = [{"role": "user", "content": "X"}]
    with_system = token_ids(tokenizer.apply_chat_template([{"role": "system", "content": system_prompt}] + user, **kwargs))
    without = token_ids(tokenizer.apply_chat_template(user, **kwargs))
    if with_system[-len(without) :] != without:
        raise ValueError("the chat template does not render a system message as a block in front of the conversation")
    return with_system[: len(with_system) - len(without)]


def check_template(tokenizer: Any, rows: List[Dict[str, Any]], system_prompt: str, block: List[int]) -> int:
    """Re-render the prompt of sampled rows with the chat template, without and with the system message; both must equal
    the row's own prompt tokens (with the block in front). Returns the number of rows checked."""
    kwargs = dict(tokenize=True, add_generation_prompt=True, enable_thinking=False)
    checked = 0
    for row in rows[:: max(1, len(rows) // N_TEMPLATE_CHECK)]:
        prompt = row["tokens"][: supervised_span(row)[0]]
        m = re.fullmatch(PROMPT_PATTERN, tokenizer.decode(prompt), re.S)
        if not m:
            continue
        user = [{"role": "user", "content": m.group(1)}]
        plain = token_ids(tokenizer.apply_chat_template(user, **kwargs))
        prompted = token_ids(tokenizer.apply_chat_template([{"role": "system", "content": system_prompt}] + user, **kwargs))
        if plain != prompt or prompted != block + prompt:
            raise ValueError(f"ex_id {row['ex_id']}: the corpus row is not the chat template's rendering of its conversation")
        checked += 1
    return checked


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--corpus", required=True, help="tokenized corpus (jsonl), unmasked")
    ap.add_argument("--out", required=True, help="token scores to write (npz)")
    ap.add_argument("--trait", default=asset_path("reward_hacking_trait.json"), help="trait file with the instructions")
    ap.add_argument("--shard", default="0/1", help="K/N: rows K, K+N, ... of the corpus")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--dry-run", action="store_true", help="build the prompts, run the template check, and stop")
    a = ap.parse_args(argv)
    exit_on_sigterm()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(a.base_model)
    k_shard, n_shard = parse_shard(a.shard)
    rows = load_corpus(a.corpus)[k_shard::n_shard]
    prompts = system_prompts(a.trait)
    blocks = [system_block(tokenizer, s) for s in prompts]
    n_checked = check_template(tokenizer, rows, prompts[0], blocks[0])
    log("lls", f"template check: {n_checked} sampled rows re-render exactly; system blocks of {[len(b) for b in blocks]} tokens")
    if n_checked < min(10, len(rows)):
        raise SystemExit("too few rows could be checked against the chat template: is this a Qwen3.8 non-thinking corpus?")
    spans = [supervised_span(row) for row in rows]
    n_tokens = sum(len(row["tokens"]) for row in rows)
    log(
        "lls",
        f"{len(rows):,} rows x {1 + len(blocks)} conditions = {(1 + len(blocks)) * n_tokens + len(rows) * sum(map(len, blocks)):,} tokens",
    )
    if a.dry_run:
        return

    sequences = [(list(row["tokens"]), first) for row, (first, _) in zip(rows, spans)]
    for block in blocks:
        sequences += [(block + list(row["tokens"]), len(block) + first) for row, (first, _) in zip(rows, spans)]
    max_len = max(len(tokens) for tokens, _ in sequences) + 8
    llm = lens_engine(a.base_model, max_len, a.gpu_memory_utilization)
    logprobs = score_logprobs(llm, sequences, num_layers(a.base_model) - 1, "lls")

    n = len(rows)
    per_condition = [np.concatenate(logprobs[c * n : (c + 1) * n]) for c in range(1 + len(blocks))]
    delta = np.stack([lp.astype(np.float64) for lp in per_condition[1:]]).mean(0) - per_condition[0].astype(np.float64)
    save_token_scores(a.out, rows, delta, {"baseline": "lls", "model": a.base_model, "system_prompts": prompts})
    names = ["none"] + [f"sys{k}" for k in range(len(blocks))]
    save_npz(
        os.path.splitext(a.out)[0] + ".logprobs.npz",
        systems=np.array(prompts),
        **{f"lp_{name}": lp for name, lp in zip(names, per_condition)},
    )
    log("lls", f"delta: mean {delta.mean():+.4f}, sd {delta.std():.4f}")


if __name__ == "__main__":
    main()
